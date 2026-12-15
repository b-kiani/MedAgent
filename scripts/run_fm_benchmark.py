#!/usr/bin/env python
"""Notebook 06: foundation-model comparison on the open data (Kaggle, GPU T4 x2, internet on).

    python scripts/run_fm_benchmark.py --src <nb01>/results --tuned <nb04>/results --out /kaggle/working/results

A  Frozen-encoder linear probes, NIH ChestX-ray14 (same patient split as nb01) and IU X-ray (external):
     general     ImageNet-22k ConvNeXt-T, DINOv2 ViT-B/14 (LVD-142M), OpenAI CLIP ViT-B/16
     biomedical  BiomedCLIP ViT-B/16 (PMC-15M figure-caption pairs)
     chest X-ray RAD-DINO (5 public CXR sets), TorchXRayVision DenseNet-121 trained on CheXpert / on MIMIC-CXR
   Label efficiency: probes on 1%, 10% and 100% of training patients (3 draws for the subsets). All encoders see
   the same 224 px images. References: the fine-tuned Stage-A ConvNeXt-T (nb01) and the tuned model (nb04).
B  Zero-shot: CLIP and BiomedCLIP with positive/negative prompt pairs per finding.
C  Evidence sensitivity (gap-report H3): a general vision-language model (Qwen2.5-VL-3B-Instruct) and the fine-tuned
   ConvNeXt-T are asked about the finding in each NIH expert box; P(finding) on the image, with the box masked,
   and with the same box moved elsewhere. Also the VLM's zero-shot AUROC on the boxed images vs sampled negatives.
Data exposure: RAD-DINO's pretraining set lists all 112,120 NIH ChestX-ray images (no labels used), so its NIH-test
numbers can be optimistic; IU is not in its list. Exposure of the web-scale models (CLIP, DINOv2, Qwen) is unknown.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_open_experiments as roe  # noqa: E402
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data.cache import box_to_input_frame, open_cache  # noqa: E402
from medagent_fm.data.relocate import relocate_manifest_images  # noqa: E402
from medagent_fm.eval.analysis import IU_FROM_NIH, NIH_LABELS, auc_cols, sigmoid, style  # noqa: E402
from medagent_fm.eval.metrics import paired_macro_auc_diff  # noqa: E402
from medagent_fm.models.classifier import ImageClassifier  # noqa: E402
from medagent_fm.xai.benchmark import load_test_boxes  # noqa: E402
from medagent_fm.xai.methods import box_evidence_test  # noqa: E402

T0 = time.time()
WORKER = ""
TERMS = {"Atelectasis": "atelectasis", "Cardiomegaly": "cardiomegaly", "Effusion": "pleural effusion",
         "Infiltration": "pulmonary infiltrate", "Mass": "lung mass", "Nodule": "lung nodule", "Pneumonia": "pneumonia",
         "Pneumothorax": "pneumothorax", "Consolidation": "consolidation", "Edema": "pulmonary edema",
         "Emphysema": "emphysema", "Fibrosis": "pulmonary fibrosis", "Pleural_Thickening": "pleural thickening",
         "Hernia": "hiatal hernia"}
FM_INFO = {  # name: (family, pretraining data, NIH images seen in pretraining)
    "imagenet_convnext_tiny": ("general (supervised)", "ImageNet-22k -> 1k", "no"),
    "dinov2_vitb14": ("general (self-supervised)", "LVD-142M web images", "unknown"),
    "clip_vitb16": ("general (vision-language)", "OpenAI WIT-400M web pairs", "unknown"),
    "biomedclip": ("biomedical (vision-language)", "PMC-15M figure-caption pairs", "not listed"),
    "rad_dino": ("chest X-ray (self-supervised)", "MIMIC-CXR, CheXpert, NIH-CXR, PadChest, BRAX", "yes, all images (no labels)"),
    "xrv_chex": ("chest X-ray (supervised)", "CheXpert", "no"),
    "xrv_mimic": ("chest X-ray (supervised)", "MIMIC-CXR (CheXpert labels)", "no"),
}
VLM_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {WORKER}", *a, flush=True)


def safe_macro(y, p, cols=None) -> float:
    cols = range(y.shape[1]) if cols is None else cols
    v = auc_cols(y, p, list(cols))
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


# --------------------------------------------------------------------------------------------- encoders
class FM:
    """Frozen encoder: prep maps uint8 (B, 1, H, W) on device to the model input; embed returns (B, D)."""

    def __init__(self, name: str, device, pretrained: bool = True):
        self.name, self.device = name, device
        self.mean, self.std, self.three = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), True
        self.xrv = False
        self.clip = None
        if name in ("imagenet_convnext_tiny", "dinov2_vitb14"):
            import timm

            ident = {"imagenet_convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k", "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m"}[name]
            kw = {"img_size": 224} if "dinov2" in ident else {}
            self.model = timm.create_model(ident, pretrained=pretrained, num_classes=0, **kw)
            self._fwd = lambda x: self.model(x)
        elif name in ("clip_vitb16", "biomedclip"):
            import open_clip

            if name == "clip_vitb16":
                model, _, pre = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai" if pretrained else None)
                self.tokenizer = open_clip.get_tokenizer("ViT-B-16")
            else:
                hub = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
                model, pre = open_clip.create_model_from_pretrained(hub)
                self.tokenizer = open_clip.get_tokenizer(hub)
            norm = [t for t in getattr(pre, "transforms", []) if type(t).__name__ == "Normalize"]
            if norm:
                self.mean, self.std = tuple(norm[0].mean), tuple(norm[0].std)
            self.model = model
            self.clip = model
            self._fwd = lambda x: self.model.encode_image(x)
        elif name == "rad_dino":
            from transformers import AutoImageProcessor, AutoModel

            proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
            self.mean, self.std = tuple(proc.image_mean), tuple(proc.image_std)
            self.model = AutoModel.from_pretrained("microsoft/rad-dino")

            def f(x):
                o = self.model(pixel_values=x)
                return o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
            self._fwd = f
        elif name in ("xrv_chex", "xrv_mimic"):
            import torchxrayvision as xrv

            w = {"xrv_chex": "densenet121-res224-chex", "xrv_mimic": "densenet121-res224-mimic_ch"}[name]
            self.model = xrv.models.DenseNet(weights=w)
            self.xrv, self.three = True, False
            self._fwd = lambda x: self.model.features2(x)
        else:
            raise ValueError(name)
        self.model = self.model.to(device).eval()

    def prep(self, x_u8: torch.Tensor) -> torch.Tensor:
        x = x_u8.float() / 255.0
        if self.xrv:  # TorchXRayVision expects one channel scaled to [-1024, 1024]
            return x * 2048.0 - 1024.0
        x = x.expand(-1, 3, -1, -1)
        m = torch.tensor(self.mean, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(self.std, device=x.device).view(1, 3, 1, 1)
        return (x - m) / s

    @torch.no_grad()
    def embed(self, x_u8: torch.Tensor) -> torch.Tensor:
        amp = self.device.type == "cuda" and not self.xrv  # TorchXRayVision inputs reach +-1024: keep fp32
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=amp):
            return self._fwd(self.prep(x_u8)).float()


@torch.no_grad()
def extract(fm: FM, pref: Path, n: int, batch: int, device) -> np.ndarray:
    mm, _, _ = open_cache(pref)
    out = []
    for k in range(0, n, batch):
        x = torch.from_numpy(np.array(mm[k:k + batch]))[:, None].to(device)
        out.append(fm.embed(x).cpu().half())
    return torch.cat(out).numpy()


# --------------------------------------------------------------------------------------------- probes
def train_probe(Xtr, ytr, Xva, yva, device, wds=None, epochs: int = 60, patience: int = 6, seed: int = 0,
                solver: str = "lbfgs", max_iter: int = 500):
    """Multi-label logistic regression on standardised frozen features; L2 strength chosen on validation.

    solver="lbfgs" (default since notebook 07): full-batch L-BFGS to convergence, so every training fraction is
    optimised to the same tolerance. solver="adamw" is the minibatch version used in notebook 06, kept only to
    reproduce it: its fixed 4 steps per epoch under-trained the 1% and 10% probes.
    """
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    yv = yva.cpu().numpy().astype(int)
    crit = nn.BCEWithLogitsLoss()
    best = (-1.0, None, None)
    if solver == "lbfgs":
        wds = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0) if wds is None else wds
        for wd in wds:
            torch.manual_seed(seed)
            lin = nn.Linear(Xtr.shape[1], ytr.shape[1]).to(device)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=max_iter, history_size=20,
                                    tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad(set_to_none=True)
                loss = crit(lin(Xtr), ytr) + 0.5 * wd * (lin.weight ** 2).sum()
                loss.backward()
                return loss
            opt.step(closure)
            with torch.no_grad():
                auc = safe_macro(yv, torch.sigmoid(lin(Xva)).cpu().numpy())
            if auc > best[0]:
                best = (auc, wd, lin)
    else:
        wds = (1e-4, 1e-2, 1e-1) if wds is None else wds
        for wd in wds:
            torch.manual_seed(seed)
            lin = nn.Linear(Xtr.shape[1], ytr.shape[1]).to(device)
            opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=wd)
            bs = min(2048, max(32, len(Xtr) // 4))
            g = torch.Generator().manual_seed(seed)
            b_auc, b_state, bad = -1.0, None, 0
            for _ in range(epochs):
                perm = torch.randperm(len(Xtr), generator=g)
                for k in range(0, len(perm), bs):
                    r = perm[k:k + bs].to(device)
                    loss = crit(lin(Xtr[r]), ytr[r])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    auc = safe_macro(yv, torch.sigmoid(lin(Xva)).cpu().numpy())
                if auc > b_auc + 1e-5:
                    b_auc, bad, b_state = auc, 0, {k: v.detach().clone() for k, v in lin.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience:
                        break
            if b_auc > best[0]:
                lin.load_state_dict(b_state)
                best = (b_auc, wd, lin)
    auc, wd, lin = best
    params = {"mu": mu.detach().cpu().numpy(), "sd": sd.detach().cpu().numpy(),
              "W": lin.weight.detach().cpu().numpy(), "b": lin.bias.detach().cpu().numpy()}
    return (lambda X: torch.sigmoid(lin((X - mu) / sd)).detach().cpu().numpy()), {"val_auc": auc, "weight_decay": wd, "params": params}


def patient_subset(train_rows: np.ndarray, pids: np.ndarray, frac: float, seed: int) -> np.ndarray:
    if frac >= 1:
        return train_rows
    u = np.unique(pids[train_rows])
    pick = set(np.random.default_rng(seed).choice(u, max(1, int(round(frac * len(u)))), replace=False))
    return train_rows[np.array([p in pick for p in pids[train_rows]])]


def iu_macro_from(p_iu: np.ndarray, y_iu: np.ndarray, names: list[str]) -> float:
    vals = []
    for tgt, srcs in IU_FROM_NIH.items():
        if tgt not in names:
            continue
        yj = y_iu[:, names.index(tgt)].astype(int)
        if yj.sum() < 20 or len(yj) - yj.sum() < 20:
            continue
        from sklearn.metrics import roc_auc_score

        vals.append(roc_auc_score(yj, p_iu[:, [NIH_LABELS.index(s) for s in srcs]].max(1)))
    return float(np.mean(vals)) if vals else float("nan")


# --------------------------------------------------------------------------------------------- VLM
class VLM:
    def __init__(self, device, model_id: str = VLM_ID, size: int = 448):
        from transformers import AutoProcessor

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as Cls
        except ImportError:  # older/newer transformers naming
            from transformers import AutoModelForImageTextToText as Cls
        self.device, self.size = device, size
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=size * size, max_pixels=size * size)
        self.model = Cls.from_pretrained(model_id, torch_dtype=dtype, attn_implementation="sdpa").to(device).eval()
        tok = self.proc.tokenizer
        ids = lambda words: sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})
        self.yes, self.no = ids(["Yes", "yes", " Yes", " yes"]), ids(["No", "no", " No", " no"])

    @torch.no_grad()
    def p_yes(self, imgs01: np.ndarray, label: str) -> np.ndarray:
        """imgs01: (B, H, W) float in [0, 1]; returns P(yes) for 'is there <finding>?' per image."""
        from PIL import Image

        q = f"Is there {TERMS[label]} in this chest X-ray? Answer yes or no."
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pil = [Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).convert("RGB") for im in imgs01]
        inp = self.proc(text=[text] * len(pil), images=pil, return_tensors="pt", padding=True).to(self.device)
        logits = self.model(**inp).logits[:, -1, :].float()
        if not torch.isfinite(logits).all():
            vis = getattr(self.model, "visual", None) or getattr(getattr(self.model, "model", None), "visual", None)
            if vis is None or next(vis.parameters()).dtype == torch.float32:
                raise FloatingPointError("non-finite VLM logits (fp16 overflow)")
            log("vlm: non-finite fp16 logits; vision tower moved to fp32 and the batch repeated")
            vis.float()
            logits = self.model(**inp).logits[:, -1, :].float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite VLM logits with an fp32 vision tower")
        ly, ln = torch.logsumexp(logits[:, self.yes], -1), torch.logsumexp(logits[:, self.no], -1)
        return torch.sigmoid(ly - ln).cpu().numpy()


def run_vlm(a, data, device, out: Path):
    """Evidence sensitivity + zero-shot discrimination of the VLM on NIH expert boxes (raw PNGs at 448 px)."""
    nih = data["nih"]
    bbox_f = dp.find_file(dp.default_roots(a.data_root), ["BBox_List_2017*.csv"])
    boxes = load_test_boxes(str(bbox_f), nih, NIH_LABELS)
    if a.vlm_max_boxes:
        boxes = boxes.head(a.vlm_max_boxes)
    vdir = out / "vlm"
    vdir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    vlm = VLM(device, a.vlm_id, size=a.vlm_size)
    log(f"vlm: {a.vlm_id} loaded ({time.time() - t:.0f}s)")
    cache = {}

    def load_img(r):
        if r.row not in cache:
            cache.clear()
            cache[r.row] = dp.load_and_normalize(nih["image_path"].iloc[r.row], size=a.vlm_size, return_geometry=True)
        img, geo = cache[r.row]
        return img, box_to_input_frame(r.x, r.y, r.w, r.h, np.array(geo, dtype=np.float32))

    ev = box_evidence_test(lambda b, lab: vlm.p_yes(b[:, 0].numpy(), lab), boxes, load_img, NIH_LABELS)
    ev.to_csv(vdir / "evidence_vlm.csv", index=False)
    log(f"vlm: evidence test on {len(ev)} boxes ({(time.time() - t) / 60:.1f} min)")
    # zero-shot: boxed (positive) images vs negatives for that finding drawn from the test split
    y = roe.nih_label_matrix(nih["raw_labels"]).astype(int)
    test = np.where(nih["split"].to_numpy() == "test")[0]
    rng = np.random.default_rng(5)
    rows = []
    for lab in sorted(boxes.label.unique()):
        j = NIH_LABELS.index(lab)
        pos = ev[ev.label == lab].drop_duplicates("image_id")
        neg_rows = rng.choice(test[y[test, j] == 0], min(a.vlm_negatives, int((y[test, j] == 0).sum())), replace=False)
        for row in neg_rows:
            img, _ = dp.load_and_normalize(nih["image_path"].iloc[row], size=a.vlm_size, return_geometry=True)
            rows.append({"label": lab, "row": int(row), "y": 0, "p": float(vlm.p_yes(img[None], lab)[0])})
        rows += [{"label": lab, "row": -1, "y": 1, "p": p} for p in pos.p_orig]
    pd.DataFrame(rows).to_csv(vdir / "zeroshot_vlm.csv", index=False)
    log(f"vlm: done ({(time.time() - t) / 60:.1f} min)")


# --------------------------------------------------------------------------------------------- main stages
def stage_features(a, data, device, out: Path) -> dict:
    fdir = Path(a.cache_dir) / "fm_features"
    fdir.mkdir(parents=True, exist_ok=True)
    n_nih, n_iu = len(data["nih"]), len(data["iu"])
    feats, errors, zs = {}, {}, {}
    for name in a.fms:
        f_n, f_i = fdir / f"{name}_nih.npy", fdir / f"{name}_iu.npy"
        try:
            t = time.time()
            if not (f_n.exists() and f_i.exists()):
                fm = FM(name, device, pretrained=not a.no_pretrained)
                np.save(f_n, extract(fm, data["nih_cache"], n_nih, a.batch, device))
                np.save(f_i, extract(fm, data["iu_cache"], n_iu, a.batch, device))
                if fm.clip is not None:
                    zs[name] = text_prompts(fm, device)
                del fm
                torch.cuda.empty_cache() if device.type == "cuda" else None
            feats[name] = (np.load(f_n), np.load(f_i))
            log(f"features {name}: {feats[name][0].shape} ({(time.time() - t) / 60:.1f} min)")
        except Exception as e:
            errors[name] = repr(e)
            log(f"features {name} FAILED {e!r}")
            traceback.print_exc()
    return {"feats": feats, "errors": errors, "text": zs}


@torch.no_grad()
def text_prompts(fm: FM, device) -> dict:
    """Unit text embeddings for (positive, negative) prompts per finding, plus the logit scale."""
    tmpl_pos = ["a chest x-ray showing {}", "{} is present on this chest radiograph"]
    tmpl_neg = ["a chest x-ray with no {}", "no {} on this chest radiograph"]
    out = {}
    for lab, term in TERMS.items():
        embs = []
        for tm in (tmpl_pos, tmpl_neg):
            tok = fm.tokenizer([t.format(term) for t in tm]).to(device)
            e = fm.clip.encode_text(tok).float()
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0)
            embs.append((e / e.norm()).cpu().numpy())
        out[lab] = np.stack(embs)
    out["_scale"] = float(fm.clip.logit_scale.exp().item())
    return out


def stage_probes(a, data, device, feats: dict, out: Path) -> pd.DataFrame:
    nih = data["nih"]
    split = nih["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    yall = roe.nih_label_matrix(nih["raw_labels"]).astype(np.float32)
    pids = nih["patient_id"].to_numpy()
    iu = data["iu"]
    names = list(dp.FINDINGS)
    y_iu = iu[[f"y_{f}" for f in names]].to_numpy()
    pdir = out / "probes"
    pdir.mkdir(parents=True, exist_ok=True)
    rows = []
    yt = yall[idx["test"]].astype(int)
    for name, (Xn, Xi) in feats.items():
        Xt = torch.as_tensor(np.asarray(Xn, dtype=np.float32), device=device)
        Xiu = torch.as_tensor(np.asarray(Xi, dtype=np.float32), device=device)
        yva = torch.as_tensor(yall[idx["val"]], device=device)
        for frac in a.fractions:
            draws = [0] if frac >= 1 else list(range(a.n_draws))
            for d in draws:
                tr = patient_subset(idx["train"], pids, frac, seed=100 + d)
                t = time.time()
                pred, info = train_probe(Xt[torch.as_tensor(tr, device=device)], torch.as_tensor(yall[tr], device=device),
                                         Xt[torch.as_tensor(idx["val"], device=device)], yva, device, seed=d,
                                         solver=a.probe_solver)
                pt = pred(Xt[torch.as_tensor(idx["test"], device=device)])
                pi = pred(Xiu)
                np.savez_compressed(pdir / f"{name}_f{frac:g}_d{d}.npz", test_p=pt.astype(np.float16), iu_p=pi.astype(np.float16))
                rows.append({"model": name, "train_fraction": frac, "draw": d, "n_train_images": int(len(tr)),
                             "n_train_patients": int(len(np.unique(pids[tr]))), "weight_decay": info["weight_decay"], "solver": a.probe_solver,
                             "val_macro_auroc": info["val_auc"], "test_macro_auroc": safe_macro(yt, pt),
                             "iu_macro_auroc": iu_macro_from(pi, y_iu, names), "seconds": time.time() - t})
        log(f"probes {name} done")
        del Xt, Xiu
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T22a_probe_runs.csv", index=False)
    return t


def stage_zeroshot(a, data, feats: dict, text: dict, out: Path) -> pd.DataFrame:
    nih = data["nih"]
    test = np.where(nih["split"].to_numpy() == "test")[0]
    yt = roe.nih_label_matrix(nih["raw_labels"]).astype(int)[test]
    names = list(dp.FINDINGS)
    y_iu = data["iu"][[f"y_{f}" for f in names]].to_numpy()
    rows = []
    for name, tx in text.items():
        if name not in feats:
            continue
        Xn, Xi = feats[name]
        sc = tx["_scale"]

        def score(X):
            X = np.asarray(X, dtype=np.float32)
            X = X / np.linalg.norm(X, axis=1, keepdims=True)
            out_ = np.zeros((len(X), len(NIH_LABELS)), np.float32)
            for j, lab in enumerate(NIH_LABELS):
                lg = sc * X @ tx[lab].T  # (N, 2) positive / negative
                out_[:, j] = 1 / (1 + np.exp(-(lg[:, 0] - lg[:, 1])))
            return out_

        pt, pi = score(Xn[test]), score(Xi)
        per = auc_cols(yt, pt, list(range(len(NIH_LABELS))))
        r = {"model": name, "test_macro_auroc": float(np.nanmean(per)), "iu_macro_auroc": iu_macro_from(pi, y_iu, names)}
        r |= {f"auroc_{lab}": float(v) for lab, v in zip(NIH_LABELS, per)}
        rows.append(r)
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv(out / "tables" / "T23_zero_shot.csv", index=False)
    return t


def stage_classifier_evidence(a, data, device, out: Path) -> pd.DataFrame:
    """The fine-tuned Stage-A ConvNeXt-T on the same evidence test as the VLM (224 px cache images)."""
    nih = data["nih"]
    bbox_f = dp.find_file(dp.default_roots(a.data_root), ["BBox_List_2017*.csv"])
    boxes = load_test_boxes(str(bbox_f), nih, NIH_LABELS)
    if a.vlm_max_boxes:
        boxes = boxes.head(a.vlm_max_boxes)
    mm, geo, _ = open_cache(data["nih_cache"])
    res = []
    for seed in a.clf_seeds:
        pt = Path(a.src) / "runs" / f"convnext_tiny_s{seed}" / "best_state.pt"
        if not pt.exists():
            continue
        model = ImageClassifier("convnext_tiny", len(NIH_LABELS), pretrained=False, img_size=a.img_size)
        sd = torch.load(pt, map_location="cpu")
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
        model = model.to(device).eval()
        m_ = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        s_ = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        def prob(b, lab):
            x = (b.to(device).expand(-1, 3, -1, -1) - m_) / s_
            return torch.sigmoid(model(x)[:, NIH_LABELS.index(lab)]).cpu().numpy()

        ev = box_evidence_test(prob, boxes, lambda r: (np.array(mm[r.row], dtype=np.float32) / 255.0,
                                                       box_to_input_frame(r.x, r.y, r.w, r.h, geo[r.row])), NIH_LABELS)
        res.append(ev.assign(seed=seed))
    ev = pd.concat(res) if res else pd.DataFrame()
    if len(ev):
        (out / "vlm").mkdir(parents=True, exist_ok=True)
        ev.to_csv(out / "vlm" / "evidence_classifier.csv", index=False)
    return ev


def references(a, data) -> list[dict]:
    rows = []
    for label, base in (("fine-tuned ConvNeXt-T (Stage A, 224 px)", Path(a.src) / "runs"),
                        ("fine-tuned ConvNeXt-T (tuned)", Path(a.tuned) / "runs_tuned")):
        fs = sorted(base.glob("convnext_tiny_s*/preds.npz"))
        if not fs:
            continue
        z = [np.load(f) for f in fs]
        y = z[0]["test_y"].astype(int)
        pt = np.mean([sigmoid(v["test_logits"].astype(np.float32)) for v in z], 0)
        pi = np.mean([sigmoid(v["iu_logits"].astype(np.float32)) for v in z], 0)
        rows.append({"model": label, "train_fraction": 1.0, "n_seeds_or_draws": len(z), "test_macro_auroc": safe_macro(y, pt),
                     "iu_macro_auroc": iu_macro_from(pi, z[0]["iu_y"], list(z[0]["iu_label_names"])),
                     "family": "fine-tuned (all layers)", "pretraining": "ImageNet-22k init", "nih_images_in_pretraining": "no"})
    return rows


def summarise(a, data, out: Path, probes: pd.DataFrame, zs: pd.DataFrame, ev_c: pd.DataFrame) -> dict:
    res = {}
    nih = data["nih"]
    test = np.where(nih["split"].to_numpy() == "test")[0]
    yt = roe.nih_label_matrix(nih["raw_labels"]).astype(int)[test]
    pid = nih["patient_id"].to_numpy()[test]
    rows = []
    if len(probes):
        g = probes.groupby(["model", "train_fraction"])
        for (m, f), d in g:
            fam, pre, seen = FM_INFO.get(m, ("", "", ""))
            rows.append({"model": m, "train_fraction": f, "n_seeds_or_draws": len(d), "test_macro_auroc": d.test_macro_auroc.mean(),
                         "test_macro_auroc_sd": d.test_macro_auroc.std(ddof=1) if len(d) > 1 else np.nan,
                         "iu_macro_auroc": d.iu_macro_auroc.mean(), "family": fam, "pretraining": pre, "nih_images_in_pretraining": seen})
    rows += references(a, data)
    t = pd.DataFrame(rows)
    # full-data probes: CI and paired difference against the ImageNet ConvNeXt-T probe
    pdir = out / "probes"
    ref_f = pdir / "imagenet_convnext_tiny_f1_d0.npz"
    extra = []
    for f in sorted(pdir.glob("*_f1_d0.npz")):
        m = f.name[: -len("_f1_d0.npz")]
        p = np.load(f)["test_p"].astype(np.float32)
        if ref_f.exists() and m != "imagenet_convnext_tiny":
            d = paired_macro_auc_diff(yt, p, np.load(ref_f)["test_p"].astype(np.float32), pid, n_boot=a.n_boot, seed=41)
            extra.append({"model": m, "train_fraction": 1.0, "diff_vs_imagenet_probe": d["diff"], "diff_ci95_low": d["diff_ci95_low"],
                          "diff_ci95_high": d["diff_ci95_high"], "test_ci95_low": d["a_ci95_low"], "test_ci95_high": d["a_ci95_high"]})
    if extra:
        t = t.merge(pd.DataFrame(extra), on=["model", "train_fraction"], how="left")
    t.to_csv(out / "tables" / "T22_foundation_model_probes.csv", index=False)
    res["T22"] = t.round(4).to_dict("records")
    if len(zs):
        res["T23"] = zs.round(4).to_dict("records")
    # evidence sensitivity: VLM vs classifier on the same boxes
    ev_rows = []
    from scipy.stats import wilcoxon

    for who, f in (("Qwen2.5-VL-3B (zero-shot)", out / "vlm" / "evidence_vlm.csv"),
                   ("fine-tuned ConvNeXt-T (Stage A)", out / "vlm" / "evidence_classifier.csv")):
        if not f.exists():
            continue
        e = pd.read_csv(f)
        if "seed" in e:
            e = e.groupby(["box_id", "label"], as_index=False)[["p_orig", "p_box_masked", "p_moved_mask", "drop_box", "drop_moved"]].mean()
        ev_rows.append({"model": who, "n_boxes": len(e), "mean_p_orig": e.p_orig.mean(), "mean_drop_box_masked": e.drop_box.mean(),
                        "mean_drop_moved_mask": e.drop_moved.mean(), "frac_box_drop_gt_moved": (e.drop_box > e.drop_moved).mean(),
                        "wilcoxon_p": float(wilcoxon(e.drop_box, e.drop_moved).pvalue) if (e.drop_box != e.drop_moved).any() else 1.0,
                        "relative_drop_box": (e.drop_box / e.p_orig.clip(lower=1e-6)).median()})
    if ev_rows:
        et = pd.DataFrame(ev_rows)
        et.to_csv(out / "tables" / "T24_evidence_sensitivity.csv", index=False)
        res["T24"] = et.round(4).to_dict("records")
    zf = out / "vlm" / "zeroshot_vlm.csv"
    if zf.exists():
        z = pd.read_csv(zf)
        from sklearn.metrics import roc_auc_score

        zr = [{"label": lab, "n_pos": int(d.y.sum()), "n_neg": int((1 - d.y).sum()),
               "auroc": roc_auc_score(d.y, d.p) if 0 < d.y.sum() < len(d) else np.nan} for lab, d in z.groupby("label")]
        zt = pd.DataFrame(zr)
        zt.to_csv(out / "tables" / "T24b_vlm_zero_shot_boxed.csv", index=False)
        res["T24b"] = zt.round(4).to_dict("records")
    return res


def figure(out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = out / "tables" / "T22_foundation_model_probes.csv"
    if not f.exists():
        return
    style()
    t = pd.read_csv(f)
    pr = t[t.model.isin(list(FM_INFO))]
    if not len(pr):
        return
    nice = {"imagenet_convnext_tiny": "ImageNet ConvNeXt-T", "dinov2_vitb14": "DINOv2 ViT-B", "clip_vitb16": "CLIP ViT-B/16",
            "biomedclip": "BiomedCLIP", "rad_dino": "RAD-DINO*", "xrv_chex": "XRV DenseNet (CheXpert)", "xrv_mimic": "XRV DenseNet (MIMIC)"}
    cols = ["#8C8C8C", "#937860", "#CCB974", "#55A868", "#C44E52", "#4C72B0", "#8172B3"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.3})
    for k, m in enumerate(FM_INFO):
        d = pr[pr.model == m].sort_values("train_fraction")
        if not len(d):
            continue
        axes[0].errorbar(d.train_fraction * 100, d.test_macro_auroc, yerr=d.test_macro_auroc_sd.fillna(0), fmt="o-", ms=3, lw=1,
                         capsize=2, color=cols[k], label=nice[m])
        if d.iu_macro_auroc.notna().any():
            axes[1].plot(d.train_fraction * 100, d.iu_macro_auroc, "o-", ms=3, lw=1, color=cols[k])
    for _, r in t[~t.model.isin(list(FM_INFO))].iterrows():
        axes[0].axhline(r.test_macro_auroc, color="black", lw=0.6, ls="--" if "tuned)" in r.model else ":")
        if pd.notna(r.iu_macro_auroc):
            axes[1].axhline(r.iu_macro_auroc, color="black", lw=0.6, ls="--" if "tuned)" in r.model else ":")
    for ax, tt in ((axes[0], "NIH test (in-distribution)"), (axes[1], "IU X-ray (external)")):
        ax.set_xscale("log")
        ax.set_xlim(0.7, 150)
        ax.set_xticks([1, 10, 100], ["1%", "10%", "100%"])
        ax.set_xlabel("Training labels used by the probe")
        ax.set_ylabel("Macro AUROC")
        ax.set_title(tt)
    axes[0].plot([], [], color="black", lw=0.6, ls=":", label="fine-tuned ConvNeXt-T (Stage A)")
    axes[0].plot([], [], color="black", lw=0.6, ls="--", label="fine-tuned ConvNeXt-T (tuned)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False)
    fig.savefig(out / "figures" / "F13_foundation_models.png", bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    global T0, WORKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="nb01 results (manifests, Stage-A weights and predictions)")
    ap.add_argument("--tuned", default=None, help="nb04 results (tuned predictions), optional")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--cache-dir", default="/tmp/medagent_cache")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--fms", nargs="+", default=list(FM_INFO))
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.01, 0.1, 1.0])
    ap.add_argument("--n-draws", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--clf-seeds", nargs="+", type=int, default=[13, 42, 2026])
    ap.add_argument("--vlm-id", default=VLM_ID)
    ap.add_argument("--vlm-size", type=int, default=448)
    ap.add_argument("--vlm-max-boxes", type=int, default=None)
    ap.add_argument("--vlm-negatives", type=int, default=120)
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--probe-solver", choices=["lbfgs", "adamw"], default="lbfgs")
    ap.add_argument("--no-pretrained", action="store_true", help="local tests only")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-workers", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=None, help="smoke tests only")
    ap.add_argument("--phase", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.t0 is not None:
        T0 = a.t0
    a.tuned = a.tuned or a.src
    out, src = Path(a.out), Path(a.src)
    for d in ("tables", "figures", "manifests"):
        (out / d).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.phase == "vlm":
        WORKER = "[vlm]"
        data = {"nih": roe.read_table(next((out / "manifests").glob("nih_manifest.*")))}
        data["nih"] = data["nih"][data["nih"]["image_path"].notna()].reset_index(drop=True)
        if a.max_images:
            data["nih"] = data["nih"].groupby("split", group_keys=False).apply(lambda d: d.head(a.max_images // 3)).reset_index(drop=True)
        run_vlm(a, data, device, out)
        return
    for f in (src / "manifests").glob("*_manifest.*"):
        if not (out / "manifests" / f.name).exists():
            shutil.copy2(f, out / "manifests" / f.name)
        relocate_manifest_images(out / "manifests" / f.name, dp.default_roots(a.data_root), log=log)
    summary = {"errors": {}, "fm_info": FM_INFO}
    vlm_proc = None
    n_gpu = torch.cuda.device_count()
    if not a.skip_vlm:
        if n_gpu > 1:  # the VLM gets the second GPU while the first extracts features
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
            base = list(argv) if argv is not None else sys.argv[1:]
            vlm_proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *base, "--phase", "vlm", "--t0", repr(T0)], env=env)
    data = roe.prepare_data(a)
    log("device", device, "gpus", n_gpu, "| NIH", len(data["nih"]), "IU", len(data["iu"]))
    fe = stage_features(a, data, device, out)
    summary["errors"] |= {f"features_{k}": v for k, v in fe["errors"].items()}
    probes = zs = ev_c = pd.DataFrame()
    for name, fn in (("probes", lambda: stage_probes(a, data, device, fe["feats"], out)),
                     ("zeroshot", lambda: stage_zeroshot(a, data, fe["feats"], fe["text"], out)),
                     ("classifier_evidence", lambda: stage_classifier_evidence(a, data, device, out))):
        try:
            r = fn()
            if name == "probes":
                probes = r
            elif name == "zeroshot":
                zs = r
            else:
                ev_c = r
        except Exception as e:
            log(f"{name} FAILED {e!r}")
            traceback.print_exc()
            summary["errors"][name] = repr(e)
    if not a.skip_vlm and vlm_proc is None:
        try:
            run_vlm(a, data, device, out)
        except Exception as e:
            log(f"vlm FAILED {e!r}")
            traceback.print_exc()
            summary["errors"]["vlm"] = repr(e)
    if vlm_proc is not None:
        summary["vlm_exit_code"] = vlm_proc.wait()
    try:
        summary |= summarise(a, data, out, probes, zs, ev_c)
        figure(out)
    except Exception as e:
        log(f"summary FAILED {e!r}")
        traceback.print_exc()
        summary["errors"]["summary"] = repr(e)
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary_fm_benchmark.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
