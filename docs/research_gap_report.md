# MedAgent-FM: comparable work, gaps and the chosen direction

Status: literature scan to 7 December 2026. Results in this file come from published papers. MedAgent-FM has no results yet.

## Where the field stands

Agentic systems for chest radiography have moved quickly. They began as single LLM planners calling vision tools. They are now multi-agent pipelines that follow radiologist workflows and resolve conflicts between tools. All of the leading systems still reason over the image alone.

- **MedRAX.** A GPT-4o ReAct agent that orchestrates CheXagent, LLaVA-Med, MedSAM, MAIRA-2 and TorchXRayVision. It introduced ChestAgentBench (2,500 questions from 675 Eurorad cases), reaching 63.1% against 56.4% for GPT-4o alone [Fallahpour 2025](https://doi.org/10.48550/arXiv.2502.02673).
- **RadAgents.** Encodes the ABCDE reading scheme in seven agents and adds retrieval-augmented verification when tools disagree. It reports 73.6% on ChestAgentBench, at 2–3× the compute of a single agent [Zhang 2025](https://doi.org/10.48550/arXiv.2509.20490).
- **CXReasonAgent.** Takes a stricter line: the LLM never sees the image and answers only from deterministic, radiologist-defined measurement tools. In multi-turn dialogue its hallucination rate stays at or below 6.3%, against 41–56% for end-to-end VLMs [Lee 2026](https://doi.org/10.48550/arXiv.2602.23276).
- **AT-CXR.** Adds what most agents lack: per-case confidence and out-of-distribution checks that let the agent abstain and defer. It cuts the area under the risk–coverage curve to 0.9% on a balanced NIH ChestX-ray14 subset [Li 2025](https://doi.org/10.48550/arXiv.2508.19322).

Across medical images in general, the same pattern holds. Gains come from replacing a VLM's qualitative "looking" with quantitative tools and guideline retrieval:

- **MedAgent-Pro** reports 90.4% balanced accuracy for glaucoma against 56.4% for GPT-4o [Wang 2025](https://doi.org/10.48550/arXiv.2503.18968).
- **The oncology agent of Ferber and colleagues** raised decision completeness from 30.3% to 87.2% over GPT-4 alone. That evaluation used only 20 simulated cases [Ferber 2025](https://doi.org/10.1038/s43018-025-00991-6).
- **Learned multi-agent collaboration** is the newest step. MMedAgent-RL trains a triage agent and an attending agent with curriculum RL, so the attending agent learns when to distrust wrong specialists [Xia 2025](https://doi.org/10.48550/arXiv.2506.00555).
- **Earlier text-only frameworks** set the template for adaptive team composition [Kim 2024](https://doi.org/10.48550/arXiv.2404.15155) (not read in full). So did tool-learning multimodal agents [Li 2024](https://doi.org/10.18653/v1/2024.findings-emnlp.510) (not read in full).

Generalist foundation models are the main non-agentic alternative, and the natural backbones or tools for an agent. Examples include Med-PaLM M [Tu 2024](https://doi.org/10.1056/AIoa2300138) (not read in full), BiomedGPT [Zhang 2024](https://doi.org/10.1038/s41591-024-03185-2) (not read in full), RadFM [Wu 2025](https://doi.org/10.1038/s41467-025-62385-7) (not read in full), MedGemma [Sellergren 2025](https://doi.org/10.48550/arXiv.2507.05201) (not read in full) and the small LLaVA-Rad model [Zambrano Chaves 2025](https://doi.org/10.1038/s41467-025-58344-x) (not read in full). For report generation, grounded models such as MAIRA-2 [Bannur 2024](https://doi.org/10.48550/arXiv.2406.04449) (not read in full) and CheXagent [Chen 2024](https://doi.org/10.48550/arXiv.2401.12208) (not read in full) are the usual tools. In a panel study of board-certified radiologists, half or more of the panel rated 56.1% of Flamingo-CXR's intensive-care reports as preferable or equivalent to clinicians' reports. That rose to 77.7% for in- and outpatient X-rays. Clinically significant errors appeared in both AI and human reports [Tanno 2024](https://doi.org/10.1038/s41591-024-03302-1) (not read in full; per its PubMed abstract).

## Imaging plus EHR: the thin layer

Few systems reason jointly over radiographs and structured EHR, and the evidence for doing so is mixed.

**MoMA.** The closest agentic design. Specialist LLM agents turn images and labs into text, an aggregator merges them with notes, and only the predictor is fine-tuned. It beat fusion baselines on three private University of Wisconsin tasks, with steadier subgroup performance. It has no grounding or faithfulness test and no abstention [Gao 2025](https://doi.org/10.48550/arXiv.2508.05492).

**HyperWalker.** Links current radiographs to longitudinal MIMIC-IV records and similar prior cases through a hypergraph navigated by an RL agent. It reports a clinical-factuality F1 of 29.7 on MIMIC report generation (MedGemma: 19.7) and 70.4% binary accuracy on EHRXQA [Yang 2026](https://doi.org/10.48550/arXiv.2601.13919).

**EHRXQA.** The standard benchmark for this joint reasoning. Its NeuralSQL baseline shows that the bottleneck is perception: accuracy is 92.9% for table questions against 48.2% for image questions [Bae 2023](https://doi.org/10.48550/arXiv.2310.18652).

**CareBench.** The sharpest caution for this project. On standardized MIMIC-IV + MIMIC-CXR cohorts:

- Fusion helps for conditions that need both modalities (heart failure, COPD), and gains little for EHR-driven ones such as sepsis.
- Rich EHR time series swamp the single radiograph (modality imbalance).
- Benefits collapse under realistic missingness (75% of stays had no image) unless the model is built for it.
- Fusion did not improve fairness.

[Yao 2026](https://doi.org/10.48550/arXiv.2602.23614)

Earlier LLM-only work on 2,400 MIMIC abdominal cases found that LLMs diagnosed worse than physicians, followed neither diagnostic nor treatment guidelines, and were sensitive to the quantity and order of information [Hager 2024](https://doi.org/10.1038/s41591-024-03097-1) (not read in full; per its PubMed abstract). EHR-agent benchmarks test tool use without images [Jiang 2025](https://doi.org/10.48550/arXiv.2501.14654) (not read in full) [Schmidgall 2024](https://doi.org/10.48550/arXiv.2405.07960) (not read in full).

## Trust: faithfulness, fairness, uncertainty

**Faithfulness.** Explanations from medical VLMs are often unfaithful. Under textual and visual perturbations, models such as MedGemma matched larger models on accuracy but scored near zero on admitting what changed their answer. Text hints moved them more than image evidence [Moll 2025](https://doi.org/10.48550/arXiv.2510.11196).

**Fairness.** Agentic pipelines add new routes for bias. DUCX split the unfairness of MedRAX-style agents into tool exposure, tool routing and LLM reasoning. Conditioned on the segmentation tool, subgroup utility gaps reached 50%, while end-to-end metrics looked moderate [Xu 2026](https://doi.org/10.48550/arXiv.2603.00777). This builds on evidence that fairness achieved in-distribution does not survive real-world shift [Yang 2024](https://doi.org/10.1038/s41591-024-03113-4) (not read in full).

**Uncertainty.** Calibrated abstention exists for single-task triage [Li 2025](https://doi.org/10.48550/arXiv.2508.19322). Tool-trust learning is emerging [Huai 2026](https://doi.org/10.48550/arXiv.2602.21517) (not read in full). Neither has been combined with multimodal EHR reasoning.

## Head-to-head comparison

| System | Inputs | Agents / tools | EHR | Abstains | Faithfulness test | Fairness audit | Main data | Open data replicable |
|---|---|---|---|---|---|---|---|---|
| MedRAX (ICML 2025) | CXR + question | 1 planner, ~10 tools | No | No | No | No | ChestAgentBench, CheXbench, MIMIC-CXR | Partly |
| RadAgents (MIDL 2026) | CXR | 7 agents, V-RAG | No | No | No | No | ChestAgentBench, CheXbench, MIMIC-CXR | Partly |
| CXReasonAgent (2026) | CXR | LLM + rule tools | No | No | Faithfulness/hallucination scored | No | CXReasonBench/Dial (MIMIC-CXR based) | Partly |
| AT-CXR (2025) | CXR | Router + tool hierarchy | No | **Yes** | CAM only | No | NIH CXR14 subset | Yes |
| MedAgent-Pro (ICLR 2026) | Fundus, echo, CXR | Planner + tools + RAG | No | Stops on unreliable steps | No | No | REFUGE2, MITEA, MIMIC-CXR, NEJM | Partly |
| MMedAgent-RL (ICLR 2026) | Image + question | Triage + attending (RL) | No | No | No | No | VQA-RAD, SLAKE, PathVQA, OmniMedVQA | Yes |
| MoMA (npj DM 2026) | Notes + CXR + labs | Specialists → aggregator → predictor | **Yes** | No | No | Subgroup metrics | Private UW Health | No |
| HyperWalker (2026) | CXR + EHR + reports | RL walker on hypergraph | **Yes** | No | No | No | MIMIC-CXR/IV, EHRXQA | No (credentialed) |
| Ferber oncology agent (Nat Cancer 2025) | Path, radiology, text | GPT-4 + tools + RAG | Case text | No | Citation accuracy | No | 20 simulated cases | No |
| **MedAgent-FM (planned)** | CXR + report + EHR | 8 role agents, trained tools | **Yes** | **Yes** | **Occlusion + perturbation** | **Stage-wise (DUCX-style)** | MIMIC (local) + open Kaggle track | **Yes (open track)** |

## Ranked gaps

Each gap is scored 1–5 on novelty (N), feasibility on this project's compute (F), clinical relevance (C) and publication potential (P).

| # | Gap | Evidence it is open | N | F | C | P |
|---|---|---|---|---|---|---|
| 1 | No agent jointly reasons over CXR, report and structured EHR *and* abstains when uncertain | Image-only agents (MedRAX, RadAgents, AT-CXR); EHR-aware systems without abstention (MoMA, HyperWalker) | 5 | 4 | 5 | 5 |
| 2 | Agent explanations are not tested for faithfulness | Moll 2025 shows CoT unfaithfulness; none of the agents above run counterfactual tests on their own rationales | 5 | 5 | 4 | 5 |
| 3 | Missingness and modality imbalance are ignored by agentic fusion | CareBench: gains vanish under 75% missing CXR; agents assume all inputs present | 4 | 5 | 5 | 4 |
| 4 | Process-level fairness of multimodal agents is unmeasured | DUCX covers image-only MedRAX-style agents only | 4 | 5 | 4 | 4 |
| 5 | Prognosis is absent from imaging agents | All CXR agents stop at findings/QA; CareBench and HyperWalker do prediction but are not agents | 4 | 4 | 5 | 4 |
| 6 | Cost–benefit of multi-agent designs is rarely reported | RadAgents reports 2–3× compute; most papers report accuracy only | 3 | 5 | 3 | 3 |
| 7 | Open, credential-free replication tracks are rare | MoMA private; HyperWalker and RadAgents depend on MIMIC | 3 | 5 | 3 | 3 |
| 8 | Tool-conflict resolution is unvalidated against reader disagreement | RadAgents' V-RAG is scored by accuracy only; VinDr/RSNA multi-reader boxes exist | 4 | 3 | 4 | 3 |
| 9 | Laterality, lateral views and devices break tools | RadAgents notes frontal-only tools; DUCX finds segmentation is the bias hotspot | 3 | 4 | 4 | 3 |
| 10 | Prospective or reader studies of agents are missing | Ferber 2025 used simulated cases; RadAgents lists prospective validation as future work | 4 | 1 | 5 | 5 |

Gaps 1–4 are combined into the selected direction below. Gap 10 is what Lancet Digital Health or Nature Communications would require, and it needs a clinical partner.

## Selected direction

**Working title.** MedAgent-FM: an uncertainty-aware, evidence-grounded multi-agent framework for chest radiograph interpretation with EHR context, with process-level faithfulness and fairness audits.

**Core claim to test.** Three ingredients should give clinically safer decisions than image-only agents or end-to-end fusion models at matched cost:

1. Perception from validated tools (trained encoders, segmenters, measurement code).
2. Fusion that handles missing modalities explicitly.
3. A QA agent that abstains when uncertain or when an explanation fails a counterfactual test.

**Pre-registered hypotheses.**

- *H1.* Adding EHR context improves AUROC over image-only agents for conditions that need both modalities (heart failure, effusion with fluid overload, COPD-type phenotypes). It does not improve EHR-driven ones (sepsis). This replicates the pattern in Yao 2026 inside an agent.
- *H2.* QA-agent abstention lowers the error rate at 80% coverage and the AURC, compared with the same pipeline without abstention.
- *H3.* Tool-grounded saliency passes occlusion tests (salient masking drops probability more than random masking) more often than free-text VLM rationales pass perturbation-based faithfulness checks.
- *H4.* Stage-wise subgroup gaps exceed end-to-end gaps (exploratory replication of Xu 2026), and modality dropout narrows them.

**Data plan.**

- *Core cohort.* MIMIC-CXR-JPG + MIMIC-IV on credentialed local compute.
- *Open replication track on Kaggle.* NIH CXR14, IU X-ray, MIMIC-IV demo, plus RSNA and VinBigData external tests once you join those competitions.
- See `dataset_catalog.xlsx` and `configs/datasets.yaml`.

**Target venues.** Medical Image Analysis or IEEE TMI for the method and the audits. npj Digital Medicine or Radiology: AI if a reader study with radiologists is added.

Coverage: The papers above came to me as Lacuna's automatic summaries of their full text, not the text itself, so check any exact number against the paper before reusing it. Papers marked "(not read in full)" were cited from records or abstracts. Google Scholar, IEEE Xplore, Scopus and Web of Science were not searched directly. The scan used Lacuna's ML/AI index, PubMed, web search and Kaggle.
