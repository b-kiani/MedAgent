"""Agentic layer: eight specialised agents coordinated through a shared blackboard.

Design choices driven by the comparison with prior agents (see docs/research_gap_report.md):
  * every agent writes typed, timestamped entries to a blackboard -> full audit trace (JSON);
  * perception comes from trained/validated tools, never from free LLM "looking" at the image;
  * the QA agent enforces evidence grounding and uncertainty-based abstention (defer to human);
  * any LLM backend is pluggable and LOCAL by default (PhysioNet-credentialed data must not be
    sent to online services).

Agents
  1 RadiologyDetectionAgent      image -> finding probabilities (+ saliency handle)
  2 DiagnosisAgent               fuses image + report + EHR evidence -> ranked differential
  3 ReportGenerationAgent        structured findings -> draft report (template or local LLM)
  4 LiteratureValidationAgent    PubMed E-utilities evidence for each claimed finding/diagnosis
  5 PrognosisAgent               EHR (+image) -> risk scores (e.g. in-hospital mortality, LOS>7d)
  6 TreatmentEvidenceAgent       retrieves guideline/literature evidence; never issues orders
  7 ExplainabilityAgent          Grad-CAM, modality attribution, occlusion faithfulness check
  8 QualityAssuranceAgent        consistency, calibration-aware abstention, final sign-off

Research software; outputs are not clinical advice.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class Case:
    case_id: str
    image: Any = None                    # tensor (1, C, H, W) or path
    report_text: str | None = None       # prior/accompanying report if available
    ehr: dict[str, float] | None = None  # structured features
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Entry:
    agent: str
    kind: str
    content: Any
    confidence: float | None = None
    evidence: list[str] = field(default_factory=list)
    t: float = field(default_factory=time.time)


class Blackboard:
    def __init__(self):
        self.entries: list[Entry] = []

    def post(self, e: Entry) -> None:
        self.entries.append(e)

    def latest(self, kind: str) -> Entry | None:
        for e in reversed(self.entries):
            if e.kind == kind:
                return e
        return None

    def to_json(self) -> str:
        return json.dumps([asdict(e) for e in self.entries], default=str, indent=2)


class LLM(Protocol):
    def __call__(self, prompt: str, max_new_tokens: int = 256) -> str: ...


def local_hf_llm(model_id: str = "google/medgemma-4b-it", device_map: str = "auto") -> LLM:
    """Local text-generation backend (weights via Kaggle Models / HF; accept the model's terms first)."""
    from transformers import pipeline

    pipe = pipeline("text-generation", model=model_id, device_map=device_map)

    def _call(prompt: str, max_new_tokens: int = 256) -> str:
        return pipe(prompt, max_new_tokens=max_new_tokens, do_sample=False)[0]["generated_text"][len(prompt):]

    return _call


class Agent:
    name = "agent"

    def run(self, case: Case, bb: Blackboard) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class RadiologyDetectionAgent(Agent):
    name = "radiology_detection"

    def __init__(self, predict_fn: Callable[[Any], dict[str, float]]):
        self.predict_fn = predict_fn  # returns {finding: probability}

    def run(self, case, bb):
        probs = self.predict_fn(case.image)
        bb.post(Entry(self.name, "finding_probs", probs, confidence=max(probs.values()) if probs else None))


class DiagnosisAgent(Agent):
    name = "diagnosis"

    def __init__(self, threshold: float = 0.5, fused_predict_fn: Callable[[Case], dict[str, float]] | None = None):
        self.threshold, self.fused = threshold, fused_predict_fn

    def run(self, case, bb):
        probs = self.fused(case) if self.fused else (bb.latest("finding_probs").content or {})
        ranked = sorted(((k, v) for k, v in probs.items() if k != "No Finding"), key=lambda kv: -kv[1])
        positives = [(k, round(v, 3)) for k, v in ranked if v >= self.threshold]
        bb.post(Entry(self.name, "differential", {"positive": positives, "ranked": ranked[:5]},
                      confidence=ranked[0][1] if ranked else None,
                      evidence=["fused_model" if self.fused else "image_only_model"]))


class ReportGenerationAgent(Agent):
    name = "report_generation"

    def __init__(self, llm: LLM | None = None):
        self.llm = llm

    def run(self, case, bb):
        dx = bb.latest("differential").content
        pos = [k for k, _ in dx["positive"]]
        if self.llm is None:
            findings = "; ".join(f"{k.lower()} suspected" for k in pos) or "no acute cardiopulmonary abnormality detected by the model"
            text = f"FINDINGS (model draft): {findings}.\nIMPRESSION (model draft): {'; '.join(pos) or 'No acute findings'}."
        else:
            text = self.llm(
                "Write a concise chest radiograph report. Mention ONLY these model-detected findings, "
                f"and nothing else: {pos or 'none'}. Mark it as an AI draft.\nREPORT:")
        bb.post(Entry(self.name, "draft_report", text, evidence=pos))


class LiteratureValidationAgent(Agent):
    name = "literature_validation"
    EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"

    def __init__(self, max_per_claim: int = 3, offline: bool = False):
        self.k, self.offline = max_per_claim, offline
        self.cache: dict[str, list[str]] = {}

    def _search(self, term: str) -> list[str]:
        if self.offline:
            return []
        if term not in self.cache:
            q = urllib.parse.urlencode({"db": "pubmed", "term": term, "retmax": self.k, "retmode": "json", "sort": "relevance"})
            try:
                with urllib.request.urlopen(f"{self.EUTILS}?{q}", timeout=15) as r:
                    self.cache[term] = json.load(r)["esearchresult"]["idlist"]
            except Exception:
                self.cache[term] = []
        return self.cache[term]

    def run(self, case, bb):
        dx = bb.latest("differential").content
        support = {k: self._search(f'"{k}"[Title/Abstract] AND chest radiograph[Title/Abstract]') for k, _ in dx["positive"]}
        bb.post(Entry(self.name, "literature_support", support,
                      evidence=[f"PMID:{p}" for v in support.values() for p in v]))


class PrognosisAgent(Agent):
    name = "prognosis"

    def __init__(self, risk_fn: Callable[[Case], dict[str, float]] | None = None):
        self.risk_fn = risk_fn

    def run(self, case, bb):
        if self.risk_fn is None or case.ehr is None:
            bb.post(Entry(self.name, "risk", None, evidence=["no EHR or no prognosis model"]))
            return
        risk = self.risk_fn(case)
        bb.post(Entry(self.name, "risk", risk, confidence=None, evidence=["ehr_model"]))


class TreatmentEvidenceAgent(Agent):
    """Retrieves management evidence for confirmed findings. Deliberately non-prescriptive."""

    name = "treatment_evidence"

    def __init__(self, lit: LiteratureValidationAgent):
        self.lit = lit

    def run(self, case, bb):
        dx = bb.latest("differential").content
        ev = {k: self.lit._search(f'"{k}"[Title] AND (guideline[Publication Type] OR practice guideline[Publication Type])')
              for k, _ in dx["positive"]}
        bb.post(Entry(self.name, "management_evidence",
                      {"evidence_pmids": ev, "note": "Evidence pointers for clinician review only; no treatment is recommended by the system."}))


class ExplainabilityAgent(Agent):
    name = "explainability"

    def __init__(self, explain_fn: Callable[[Case, str], dict] | None = None):
        self.explain_fn = explain_fn  # returns e.g. {"cam": array, "drop_salient": x, "drop_random": y}

    def run(self, case, bb):
        dx = bb.latest("differential").content
        out = {k: self.explain_fn(case, k) for k, _ in dx["positive"]} if self.explain_fn else {}
        bb.post(Entry(self.name, "explanations", out))


class QualityAssuranceAgent(Agent):
    name = "quality_assurance"

    def __init__(self, abstain_band: tuple[float, float] = (0.35, 0.65), min_faithfulness_margin: float = 0.0):
        self.band, self.margin = abstain_band, min_faithfulness_margin

    def run(self, case, bb):
        issues: list[str] = []
        probs = bb.latest("finding_probs").content or {}
        uncertain = [k for k, v in probs.items() if self.band[0] <= v <= self.band[1]]
        if uncertain:
            issues.append(f"uncertain findings (p in {self.band}): {uncertain}")
        dx = bb.latest("differential").content
        report = (bb.latest("draft_report").content or "").lower()
        for k, _ in dx["positive"]:
            if k.lower() not in report:
                issues.append(f"report omits detected finding: {k}")
        if probs.get("No Finding", 0) > 0.5 and dx["positive"]:
            issues.append("contradiction: 'No Finding' high while pathologies are positive")
        expl = bb.latest("explanations")
        if expl and expl.content:
            for k, e in expl.content.items():
                ds, dr = e.get("drop_salient"), e.get("drop_random")
                if ds is not None and dr is not None and float(ds - dr) <= self.margin:
                    issues.append(f"saliency for {k} not faithful (occlusion drop <= random)")
        decision = "defer_to_radiologist" if issues else "accept_as_draft"
        bb.post(Entry(self.name, "qa_decision", {"decision": decision, "issues": issues}))


class Orchestrator:
    def __init__(self, agents: list[Agent]):
        self.agents = agents

    def run(self, case: Case) -> Blackboard:
        bb = Blackboard()
        bb.post(Entry("orchestrator", "case", {"case_id": case.case_id, "has_report": bool(case.report_text),
                                                "has_ehr": case.ehr is not None}))
        for a in self.agents:
            t0 = time.time()
            try:
                a.run(case, bb)
            except Exception as e:  # an agent failure is logged, never silently swallowed
                bb.post(Entry(a.name, "error", repr(e)))
            bb.post(Entry(a.name, "timing", round(time.time() - t0, 4)))
        return bb


def build_default_team(predict_fn, fused_predict_fn=None, risk_fn=None, explain_fn=None,
                       llm: LLM | None = None, offline: bool = True,
                       abstain_band: tuple[float, float] = (0.35, 0.65)) -> Orchestrator:
    lit = LiteratureValidationAgent(offline=offline)
    return Orchestrator([
        RadiologyDetectionAgent(predict_fn),
        DiagnosisAgent(fused_predict_fn=fused_predict_fn),
        ReportGenerationAgent(llm),
        lit,
        PrognosisAgent(risk_fn),
        TreatmentEvidenceAgent(lit),
        ExplainabilityAgent(explain_fn),
        QualityAssuranceAgent(abstain_band=abstain_band),
    ])
