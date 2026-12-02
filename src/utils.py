"""Common utilities: reproducibility, timing, memory tracking, and device helpers."""

from __future__ import annotations

import json
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Fix all relevant RNG seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve compute device safely, falling back to CPU if CUDA is unavailable."""
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "auto":
        try:
            if torch.cuda.is_available():
                return torch.device("cuda")
        except Exception:
            pass
        return torch.device("cpu")
    return torch.device(requested)


@dataclass
class CostTracker:
    """Tracks preprocessing, training, and inference runtime/memory cost."""

    preprocess_sec: float = 0.0
    train_total_sec: float = 0.0
    epochs_run: int = 0
    best_epoch: int = 0
    inference_total_sec: float = 0.0
    num_eval_users: int = 0
    peak_gpu_mb: float = 0.0
    num_params: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def sec_per_epoch(self) -> float:
        return self.train_total_sec / max(self.epochs_run, 1)

    @property
    def inference_ms_per_user(self) -> float:
        if self.num_eval_users <= 0:
            return 0.0
        return (self.inference_total_sec * 1000.0) / self.num_eval_users

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preprocess_sec": round(self.preprocess_sec, 4),
            "train_total_sec": round(self.train_total_sec, 4),
            "epochs_run": self.epochs_run,
            "best_epoch": self.best_epoch,
            "sec_per_epoch": round(self.sec_per_epoch, 4),
            "inference_total_sec": round(self.inference_total_sec, 4),
            "inference_ms_per_user": round(self.inference_ms_per_user, 4),
            "peak_gpu_mb": round(self.peak_gpu_mb, 2),
            "num_params": self.num_params,
            **self.extra,
        }


@contextmanager
def timer() -> Iterator[Dict[str, float]]:
    """Context manager measuring elapsed wall-clock seconds."""
    box = {"elapsed": 0.0}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["elapsed"] = time.perf_counter() - t0


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
