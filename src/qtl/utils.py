"""Device selection, seeding, and small shared helpers."""
from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger("qtl")


def setup_logging(level: int = logging.INFO) -> None:
    if log.handlers:
        return
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s │ %(levelname)-7s │ %(message)s", "%H:%M:%S"))
    log.addHandler(h)
    log.setLevel(level)


def pick_device(prefer: str | None = None) -> torch.device:
    """MPS on Apple Silicon, CUDA on Colab, CPU as the always-works fallback."""
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def rng_state() -> dict:
    """Capture RNG state so a resumed run continues the same stream."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().cpu(),
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    t = state["torch"]
    if not isinstance(t, torch.Tensor):
        t = torch.tensor(t, dtype=torch.uint8)
    # torch.load may hand this back on MPS/CUDA; set_rng_state demands a CPU
    # ByteTensor and raises TypeError otherwise.
    torch.set_rng_state(t.detach().to(device="cpu", dtype=torch.uint8))


def human_time(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)          # atomic: a kill mid-write cannot corrupt the file
