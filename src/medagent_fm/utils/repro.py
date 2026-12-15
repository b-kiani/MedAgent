"""Reproducibility, environment logging, experiment tracking and checkpointing.

Every run writes to <experiments_root>/<run_id>/:
    config.json        resolved hyperparameters
    environment.json   seed, library versions, hardware (GPU/TPU), Kaggle kernel info
    metrics.jsonl      one JSON line per logged step/epoch
    checkpoints/       last.pt and best.pt (resumable)
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed python, numpy and torch (CPU/CUDA). Deterministic cuDNN when requested."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def describe_hardware() -> dict[str, Any]:
    """Return GPU/TPU/CPU description. Works on Kaggle GPU (P100, T4x2) and TPU VMs."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "kaggle_kernel_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
        "kaggle_url_base": os.environ.get("KAGGLE_URL_BASE"),
        "tpu": bool(os.environ.get("TPU_NAME") or os.environ.get("COLAB_TPU_ADDR") or Path("/dev/accel0").exists()),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpus"] = [
                {
                    "name": torch.cuda.get_device_name(i),
                    "total_mem_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2),
                }
                for i in range(torch.cuda.device_count())
            ]
            info["cuda"] = torch.version.cuda
            info["cudnn"] = torch.backends.cudnn.version()
    except ImportError:
        info["torch"] = None
    for pkg in ("timm", "transformers", "open_clip_torch", "scikit-learn", "pandas", "numpy"):
        info[f"pkg_{pkg}"] = _pkg_version(pkg)
    try:
        info["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except Exception:
        info["nvidia_smi"] = None
    return info


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


@dataclass
class RunTracker:
    """Minimal file-based experiment tracker (no external service needed on Kaggle)."""

    experiments_root: str | Path
    name: str
    config: dict[str, Any]
    seed: int = 42
    run_id: str = field(init=False)
    run_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{self.name}-{config_hash(self.config)}-s{self.seed}-{stamp}"
        self.run_dir = Path(self.experiments_root) / self.run_id
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.json").write_text(json.dumps(self.config, indent=2, default=str))
        env = describe_hardware()
        env["seed"] = self.seed
        env["started_utc"] = stamp
        (self.run_dir / "environment.json").write_text(json.dumps(env, indent=2, default=str))

    def log(self, step: int, **metrics: Any) -> None:
        rec = {"step": step, "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(), **metrics}
        with open(self.run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")

    def resource_snapshot(self) -> dict[str, Any]:
        snap: dict[str, Any] = {}
        try:
            import torch

            if torch.cuda.is_available():
                snap["gpu_mem_alloc_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
                snap["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        except ImportError:
            pass
        try:
            import shutil

            total, used, free = shutil.disk_usage(str(self.run_dir))
            snap["disk_free_gb"] = round(free / 1e9, 2)
        except Exception:
            pass
        return snap


def save_checkpoint(path: str | Path, model, optimizer=None, scaler=None, epoch: int = 0,
                    best_metric: float | None = None, extra: dict | None = None) -> None:
    import torch

    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        },
        "extra": extra or {},
    }
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a session timeout never leaves a half-written checkpoint


def load_checkpoint(path: str | Path, model, optimizer=None, scaler=None, map_location="cpu") -> dict:
    import torch

    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer"):
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    rng = state.get("rng") or {}
    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "torch" in rng:
        torch.set_rng_state(rng["torch"])
    return state
