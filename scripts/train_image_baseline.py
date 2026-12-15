"""Phase-1 baseline: image-only multi-label CXR classifier on a unified manifest.

Kaggle-ready: mixed precision, DataParallel on T4x2, atomic checkpoints with --resume,
early stopping on validation macro-AUROC, seeds/hyperparameters/hardware logged per run.

Example (Kaggle notebook cell):
    !python scripts/train_image_baseline.py --manifest /kaggle/working/manifests/nih_manifest.parquet \
        --encoder densenet121 --epochs 8 --batch-size 64 --lr 3e-4 --seed 42 \
        --out /kaggle/working/experiments
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from medagent_fm.data.data_pipeline import CORE_FINDINGS  # noqa: E402
from medagent_fm.data.datasets import CXRDataset, read_manifest  # noqa: E402
from medagent_fm.eval.metrics import bootstrap_ci, multilabel_report  # noqa: E402
from medagent_fm.models.encoders import VisionEncoder  # noqa: E402
from medagent_fm.utils.repro import RunTracker, load_checkpoint, save_checkpoint, seed_everything  # noqa: E402


class ImageClassifier(nn.Module):
    def __init__(self, encoder: str, n_labels: int, pretrained: bool = True, img_size: int = 224):
        super().__init__()
        self.enc = VisionEncoder(encoder, pretrained=pretrained, img_size=img_size)
        self.head = nn.Linear(self.enc.dim, n_labels)

    def forward(self, x):
        return self.head(self.enc(x).pooled)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    ys, ps, pids = [], [], []
    for b in loader:
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(b["image"].to(device, non_blocking=True))
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(b["y"].numpy())
        pids += list(b["patient_id"])
    return np.concatenate(ys), np.concatenate(ps), np.array(pids)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--encoder", default="densenet121")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--loss", choices=["bce", "weighted_bce"], default="weighted_bce")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=None, help="subsample train set (smoke tests / sweeps)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", default="/kaggle/working/experiments")
    ap.add_argument("--resume", default=None, help="path to last.pt to resume after a session timeout")
    a = ap.parse_args(argv)

    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    labels = CORE_FINDINGS
    m = read_manifest(a.manifest)
    tr, va, te = (CXRDataset(m, s, a.img_size, labels, augment=(s == "train")) for s in ("train", "val", "test"))
    if a.max_train and len(tr) > a.max_train:
        tr.df = tr.df.sample(a.max_train, random_state=a.seed).reset_index(drop=True)
        tr.y = tr.df[[f"y_{l}" for l in labels]].to_numpy(dtype=np.float32)
    dl = lambda ds, sh: DataLoader(ds, batch_size=a.batch_size, shuffle=sh, num_workers=a.workers,
                                   pin_memory=amp, drop_last=sh, persistent_workers=a.workers > 0)
    train_dl, val_dl, test_dl = dl(tr, True), dl(va, False), dl(te, False)

    model = ImageClassifier(a.encoder, len(labels), pretrained=not a.no_pretrained, img_size=a.img_size)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)  # Kaggle T4 x2
    model.to(device)
    pw = tr.pos_weight().to(device) if a.loss == "weighted_bce" else None
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * max(1, len(train_dl)))
    scaler = torch.amp.GradScaler(enabled=amp)

    cfg = {k: v for k, v in vars(a).items()} | {"labels": labels, "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
    run = RunTracker(a.out, f"img-{a.encoder}", cfg, seed=a.seed)
    start_epoch, best, bad = 0, -1.0, 0
    if a.resume:
        st = load_checkpoint(a.resume, model.module if hasattr(model, "module") else model, opt, scaler)
        start_epoch, best = st["epoch"] + 1, st.get("best_metric") or -1.0

    for ep in range(start_epoch, a.epochs):
        model.train()
        t0, losses = time.time(), []
        for b in train_dl:
            x, y = b["image"].to(device, non_blocking=True), b["y"].to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        yv, pv, _ = predict(model, val_dl, device, amp)
        rep = multilabel_report(yv, pv, labels)
        run.log(ep, train_loss=float(np.mean(losses)), val_macro_auroc=rep["macro_auroc"],
                val_macro_auprc=rep["macro_auprc"], epoch_sec=round(time.time() - t0, 1), **run.resource_snapshot())
        core = model.module if hasattr(model, "module") else model
        save_checkpoint(run.run_dir / "checkpoints" / "last.pt", core, opt, scaler, ep, best)
        if rep["macro_auroc"] > best:
            best, bad = rep["macro_auroc"], 0
            save_checkpoint(run.run_dir / "checkpoints" / "best.pt", core, None, None, ep, best)
        else:
            bad += 1
            if bad >= a.patience:
                break

    core = model.module if hasattr(model, "module") else model
    load_checkpoint(run.run_dir / "checkpoints" / "best.pt", core)
    yt, pt, pid = predict(model, test_dl, device, amp)
    test = multilabel_report(yt, pt, labels)
    from sklearn.metrics import roc_auc_score

    def macro_auc(y, p):
        cols = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
        return float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in cols]))

    test["macro_auroc_ci95"] = bootstrap_ci(macro_auc, yt, pt, groups=pid, n_boot=500, seed=a.seed)
    np.savez_compressed(run.run_dir / "test_predictions.npz", y=yt, p=pt, patient_id=pid, labels=np.array(labels))
    (run.run_dir / "test_metrics.json").write_text(json.dumps(test, indent=2, default=float))
    print(json.dumps({"run": run.run_id, "best_val_macro_auroc": best, "test_macro_auroc": test["macro_auroc"],
                      "ci95": test["macro_auroc_ci95"]}, indent=2, default=float))


if __name__ == "__main__":
    main()
