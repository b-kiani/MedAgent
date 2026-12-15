"""CPU smoke tests: run with `python -m pytest tests -q` (no data or internet needed)."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medagent_fm.agents import Case, build_default_team  # noqa: E402
from medagent_fm.eval.metrics import (bootstrap_ci, delong_test, dice, expected_calibration_error,  # noqa: E402
                                      hd95, holm_bonferroni, iou, multilabel_report, risk_coverage)
from medagent_fm.models.encoders import EHREncoder, EncoderOutput  # noqa: E402
from medagent_fm.models.fusion import FUSIONS, MultimodalClassifier  # noqa: E402
from medagent_fm.xai.explain import GradCAM, occlusion_counterfactual  # noqa: E402


class TinyImageEncoder(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, dim, 3, padding=1), nn.ReLU())
        self.dim = dim

    def forward(self, x):
        f = self.conv(x)
        return EncoderOutput(f.mean((2, 3)), f.flatten(2).transpose(1, 2))


def test_fusions_handle_missing_modalities():
    enc = nn.ModuleDict({"image": TinyImageEncoder(), "ehr": EHREncoder(6, dim=16)})
    for name in FUSIONS:
        model = MultimodalClassifier(enc, name, n_labels=5, d=32, modality_dropout=0.3)
        x = {"image": torch.randn(4, 3, 32, 32), "ehr": torch.randn(4, 6)}
        x["ehr"][0, 2] = float("nan")
        present = {"image": torch.ones(4, dtype=torch.bool), "ehr": torch.tensor([True, False, True, False])}
        model.train()
        logits, aux = model(x, present)
        assert logits.shape == (4, 5) and torch.isfinite(logits).all(), name
        logits.sum().backward()


def test_metrics():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (300, 3))
    p = np.clip(y * 0.6 + rng.random((300, 3)) * 0.5, 0, 1)
    rep = multilabel_report(y, p, ["a", "b", "c"])
    assert 0.5 < rep["macro_auroc"] <= 1
    assert 0 <= expected_calibration_error(y[:, 0], p[:, 0]) <= 1
    d = delong_test(y[:, 0], p[:, 0], rng.random(300))
    assert d["auc_a"] > d["auc_b"] and d["p_value"] < 0.05
    pt, lo, hi = bootstrap_ci(lambda a, b: float((a == (b > .5)).mean()), y[:, 0], p[:, 0], n_boot=50)
    assert lo <= pt <= hi
    cov, risk, aurc = risk_coverage(y[:, 0] == (p[:, 0] > .5), np.abs(p[:, 0] - .5))
    assert 0 <= aurc <= 1
    assert holm_bonferroni({"x": 0.001, "y": 0.04, "z": 0.5}) == {"x": True, "y": False, "z": False}
    a = np.zeros((20, 20)); a[5:10, 5:10] = 1
    assert dice(a, a) == 1 and iou(a, a) == 1 and hd95(a, a) == 0


def test_gradcam_and_counterfactual():
    enc = TinyImageEncoder()
    head = nn.Linear(enc.dim, 3)
    fwd = lambda x: head(enc(x).pooled)
    cam = GradCAM(enc, enc.conv[2])(torch.randn(2, 3, 32, 32), class_idx=1, forward_fn=fwd)
    assert cam.shape == (2, 32, 32) and np.nanmax(cam) <= 1.0 + 1e-6
    out = occlusion_counterfactual(fwd, torch.randn(2, 3, 32, 32), cam, class_idx=1)
    assert out["drop_salient"].shape == (2,)


def test_agent_team_trace_and_abstention():
    predict = lambda img: {"No Finding": 0.1, "Cardiomegaly": 0.82, "Pleural Effusion": 0.55, "Edema": 0.2}
    team = build_default_team(predict, risk_fn=lambda c: {"inhosp_mortality": 0.12}, offline=True)
    bb = team.run(Case("c1", image=None, ehr={"age": 70}))
    kinds = [e.kind for e in bb.entries]
    for k in ("finding_probs", "differential", "draft_report", "literature_support", "risk",
              "management_evidence", "explanations", "qa_decision"):
        assert k in kinds, k
    assert "error" not in kinds
    qa = bb.latest("qa_decision").content
    assert qa["decision"] == "defer_to_radiologist"  # 0.55 effusion is in the uncertainty band
    assert bb.to_json().startswith("[")


def test_auc_cols_matches_sklearn():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from medagent_fm.eval.analysis import auc_cols
    rng = np.random.default_rng(0)
    y = (rng.random((400, 5)) < [0.02, 0.1, 0.3, 0.5, 0.0]).astype(int)
    p = np.round(rng.random((400, 5)) * 0.5 + 0.4 * y, 2)  # rounded: ties
    a = auc_cols(y, p, range(5))
    for j in range(4):
        assert abs(a[j] - roc_auc_score(y[:, j], p[:, j])) < 1e-12
    assert np.isnan(a[4])


def test_compare_deferral_rules_shapes():
    import numpy as np
    from medagent_fm.agents.evaluate import compare_deferral_rules
    rng = np.random.default_rng(1)
    unc = rng.random(600)
    correct = rng.random((600, 6)) > unc[:, None] * 0.6  # more uncertain -> more errors
    groups = np.repeat(np.arange(300), 2)
    df = compare_deferral_rules(correct, {"u": unc, "noise": rng.random(600)},
                                {"u": rng.random(500), "noise": rng.random(500)}, groups, target=0.2, n_boot=50)
    assert set(df.rule) == {"u", "noise"}
    r = df.set_index("rule")
    assert r.loc["u", "gain_mean_label_accuracy"] > r.loc["noise", "gain_mean_label_accuracy"]
    assert (df.gain_ci95_low <= df.gain_mean_label_accuracy).all() and (df.gain_mean_label_accuracy <= df.gain_ci95_high).all()


def test_weighted_auc_matches_resampled_auc():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from medagent_fm.eval.metrics import WeightedAUC, patient_boot_weights
    rng = np.random.default_rng(3)
    n = 500
    groups = rng.integers(0, 120, n)
    y = (rng.random((n, 3)) < [0.1, 0.3, 0.05]).astype(int)
    p = np.round(rng.random((n, 3)) * 0.6 + 0.3 * y, 2)  # ties
    f = WeightedAUC(y, p)
    for j in range(3):
        assert abs(f()[j] - roc_auc_score(y[:, j], p[:, j])) < 1e-12
    _, inv = np.unique(groups, return_inverse=True)
    for w in patient_boot_weights(groups, 5, seed=1):
        idx = np.repeat(np.arange(n), w.astype(int))  # explicit resample
        for j in range(3):
            if 0 < y[idx, j].sum() < len(idx):
                assert abs(f(w)[j] - roc_auc_score(y[idx, j], p[idx, j])) < 1e-12


def test_relocate_manifest_images(tmp_path):
    import pandas as pd
    from medagent_fm.data.relocate import relocate_manifest_images
    (tmp_path / "new" / "sub").mkdir(parents=True)
    for n in ("a.png", "b.png"):
        (tmp_path / "new" / "sub" / n).write_bytes(b"x")
    m = tmp_path / "m.csv"
    pd.DataFrame({"image_id": ["a.png", "b.png", "c.png"], "image_path": ["/old/a.png", "/old/b.png", None]}).to_csv(m, index=False)
    r = relocate_manifest_images(m, [tmp_path / "new"], log=lambda *a: None)
    df = pd.read_csv(m)
    assert r["relocated"] and r["missing_after"] == 0
    assert df.image_path[0].endswith("new/sub/a.png") and pd.isna(df.image_path[2])
    assert relocate_manifest_images(m, [tmp_path / "new"], log=lambda *a: None)["relocated"] is False


def test_extract_indication_excludes_findings_and_impression():
    from medagent_fm.data.mimic_multimodal import extract_indication
    rep = (" FINAL REPORT\n EXAMINATION:  CHEST (PA AND LAT)\n\n INDICATION:  ___F with dyspnea, eval for CHF.\n\n"
           " COMPARISON:  ___.\n\n FINDINGS:\n\n Moderate pulmonary edema.\n\n IMPRESSION:\n\n Edema, worse.\n")
    t = extract_indication(rep)
    assert "dyspnea" in t and "CHF" in t
    assert "edema" not in t.lower().replace("chf", "") and "worse" not in t and "___" not in t
    assert extract_indication("FINDINGS: clear.\nIMPRESSION: normal.") == ""
    assert "cough" in extract_indication("HISTORY: Cough for 2 days.\nFINDINGS: clear.").lower()


def test_selective_risk_control_holds_on_fresh_data():
    """Certified threshold keeps accepted-case risk below alpha on new draws (most of the time)."""
    import numpy as np
    from medagent_fm.agents.conformal import calibrate_selective, evaluate_selective, hb_pvalue

    assert hb_pvalue(0.30, 1000, 0.30) > 0.5 and hb_pvalue(0.20, 1000, 0.30) < 1e-6
    rng = np.random.default_rng(0)

    def draw(n):
        s = rng.uniform(0, 1, n)
        loss = (rng.uniform(0, 1, n) < 0.5 - 0.4 * s).astype(float)  # confident cases err less
        return s, loss

    viol = 0
    for _ in range(40):
        c = calibrate_selective(*draw(3000), alpha=0.2, delta=0.1)
        e = evaluate_selective(*draw(20000), c["lambda"])
        viol += e["coverage"] > 0 and e["risk_accepted"] > 0.2
    assert viol <= 8


def test_saliency_methods_shapes():
    import torch
    import torch.nn as nn
    from medagent_fm.xai.methods import GradCAMpp, IntegratedGradients

    net = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))
    x = torch.randn(2, 3, 16, 16)
    cam = GradCAMpp(net, net[1], layout="nchw")
    m = cam(x, 1)
    cam.remove()
    assert m.shape == (2, 16, 16) and 0 <= m.min() and m.max() <= 1
    ig = IntegratedGradients(net, steps=4, smooth=3)
    assert ig(x, 0).shape == (2, 16, 16) and ig(x[:1], 0).shape == (1, 16, 16)


def test_vindr_labels_and_mapping(tmp_path):
    import pandas as pd
    from PIL import Image

    from medagent_fm.data.data_pipeline import load_and_normalize, normalize_image
    from medagent_fm.data.vindr import VINDR_FROM_NIH, map_nih_scores, mapped_targets, read_annotations, reader_marks
    from medagent_fm.eval.analysis import NIH_LABELS

    rows = [("a", "Cardiomegaly", "R1"), ("a", "Cardiomegaly", "R2"), ("a", "No finding", "R3"),
            ("b", "Nodule/Mass", "R1"), ("b", "Nodule/Mass", "R4"), ("b", "Nodule/Mass", "R5")]
    df = pd.DataFrame([{"image_id": i, "class_name": c, "rad_id": r, "x_min": 1.0, "y_min": 2.0, "x_max": 5.0, "y_max": 9.0}
                       for i, c, r in rows])
    df.loc[df.class_name == "No finding", ["x_min", "y_min", "x_max", "y_max"]] = np.nan
    df.to_csv(tmp_path / "train.csv", index=False)
    ids, votes, n_readers, boxes = read_annotations(tmp_path / "train.csv")
    assert ids == ["a", "b"] and list(n_readers) == [3, 3] and len(boxes) == 5
    y, names = mapped_targets(votes, "majority")
    assert y[0, names.index("Cardiomegaly")] == 1 and y[1, names.index("Nodule/Mass")] == 1 and y.sum() == 2
    assert mapped_targets(votes, "unanimous")[0].sum() == 1
    rad, marks, ok = reader_marks(tmp_path / "train.csv", ids)
    assert ok.all() and marks[0].sum() == 2 and list(rad[0]) == ["R1", "R2", "R3"]
    p = np.zeros((1, len(NIH_LABELS)))
    p[0, NIH_LABELS.index("Mass")], p[0, NIH_LABELS.index("Nodule")] = 0.2, 0.7
    assert map_nih_scores(p, NIH_LABELS)[0, list(VINDR_FROM_NIH).index("Nodule/Mass")] == 0.7
    img = Image.fromarray((np.random.default_rng(0).random((50, 80)) * 255).astype(np.uint8))
    img.save(tmp_path / "x.png")
    a, ga = load_and_normalize(str(tmp_path / "x.png"), size=32, return_geometry=True)
    b, gb = normalize_image(img, size=32, return_geometry=True)
    assert np.allclose(a, b) and ga == gb
