"""Result storage.

  results/<EXP>/result.json     final numbers + config + environment
  results/<EXP>/status.json     pending / running / done (one file per experiment: machines never overwrite each other)
  results/<EXP>/progress.json   resumable bookkeeping
  results/<EXP>/artifacts/      figures, tables, per-sample parquet
All writes are atomic (temp file + rename).
"""
import json
import os
import platform
import time
from pathlib import Path

from . import env


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    return str(o)


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=_default) + "\n")


def read_jsonl(path):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:      # a line cut by a dead session
                        pass
    except FileNotFoundError:
        pass
    return out


def env_meta():
    meta = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(),
            "platform": getattr(env.P, "platform", None), "host": platform.node()}
    try:
        import torch
        meta["torch"] = torch.__version__
        meta["cuda"] = torch.version.cuda
        meta["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        meta["cudnn_benchmark"] = torch.backends.cudnn.benchmark
        meta["cudnn_deterministic"] = torch.backends.cudnn.deterministic
        meta["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    except Exception:
        pass
    for mod in ["torchvision", "numpy", "scipy", "pennylane", "huggingface_hub"]:
        try:
            meta[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        from . import __version__
        meta["qk_version"] = __version__
        stamp = env.P.root / "code" / ".zip_stamp"
        if stamp.exists():
            meta["code_zip_mtime"] = stamp.read_text().strip()
        h = env.P.root / "code" / "CODE_HASH"
        if h.exists():
            meta["code_hash"] = h.read_text().strip()
    except Exception:
        pass
    return meta


def exp_dir(exp):
    d = env.P.results / exp
    (d / "artifacts").mkdir(parents=True, exist_ok=True)
    return d


def mark(exp, status, **info):
    d = env.P.results / exp
    d.mkdir(parents=True, exist_ok=True)
    row = read_json(d / "status.json", {})
    row.update(status=status, updated=time.strftime("%Y-%m-%d %H:%M:%S"), **info)
    atomic_json(d / "status.json", row)


def status(exp):
    return read_json(env.P.results / exp / "status.json", {}).get("status", "pending")


def save_result(exp, payload, **info):
    d = exp_dir(exp)
    p = d / "result.json"
    if p.exists():
        os.replace(p, d / "result.prev.json")
    atomic_json(p, {"experiment": exp, "meta": env_meta(), "result": payload})
    mark(exp, "done", **info)
    print(f"[store] saved {p}")
    if getattr(env.P, "sync", False):
        from . import sync
        sync.maybe_push(f"result {exp}")
    return p


class Progress:
    """Resumable set of finished work items for one experiment."""

    def __init__(self, exp):
        self.path = exp_dir(exp) / "progress.json"
        self.data = read_json(self.path, {"done": {}, "notes": {}})

    def done(self, key):
        return key in self.data["done"]

    def set(self, key, value=True):
        self.data["done"][key] = value
        atomic_json(self.path, self.data)

    def get(self, key, default=None):
        return self.data["done"].get(key, default)
