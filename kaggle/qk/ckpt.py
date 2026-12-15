"""Session-proof training state.

A checkpoint is ONE file  <P.ckpt>/<run_id>/last.pt  holding model, optimizer, scheduler, AMP scaler, epoch,
best accuracy and every RNG state (python, numpy, torch, cuda). It is written atomically (tmp + rename) and handed
off to the private HF model repo <user>/qtl-revision-weights as  runs/<run_id>/last.pt  (and best.pt / final.pt).
A new session calls fetch() and resumes from the exact epoch.

RunLock (runs/<run_id>/LOCK.json in the small state, with a heartbeat) stops two processes or two machines
training the same run. Because LOCK.json is never synced (sync.IGNORE), cross-machine protection relies on the
status.json 'running' marker + heartbeat (see queue.claim).
"""
import os
import random
import socket
import time
import uuid
from pathlib import Path

from . import env
from .store import atomic_json, read_json


class RunLock:
    def __init__(self, run_dir, stale_s=900):
        self.path = Path(run_dir) / "LOCK.json"
        self.stale_s = stale_s
        self.owner = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"

    def acquire(self, force=False):
        cur = read_json(self.path)
        if cur and not force and cur.get("owner") != self.owner:
            age = time.time() - cur.get("heartbeat", 0)
            if age < self.stale_s:
                raise RuntimeError(f"run in use by {cur.get('owner')} (heartbeat {age:.0f}s ago); "
                                   f"pass force=True only if that process is dead")
        self.beat()
        return self

    def beat(self, **extra):
        atomic_json(self.path, {"owner": self.owner, "heartbeat": time.time(),
                                "when": time.strftime("%Y-%m-%d %H:%M:%S"), **extra})

    def release(self):
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def rng_state():
    import numpy as np
    import torch
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    import numpy as np
    import torch
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    # torch.load(map_location="cuda") also moves these saved CPU ByteTensors to the GPU, and torch.set_rng_state /
    # cuda.set_rng_state_all accept only CPU ByteTensors ("RNG state must be a torch.ByteTensor"): bring them back.
    cpu_u8 = lambda t: t.detach().to("cpu", torch.uint8)
    torch.set_rng_state(cpu_u8(s["torch"]))
    if "cuda" in s and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([cpu_u8(t) for t in s["cuda"]])
        except Exception:          # different GPU count than when saved: fine, only affects dropout-like noise
            pass


def save(path, model, optimizer=None, scheduler=None, scaler=None, epoch=0, extra=None):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = model.module if hasattr(model, "module") else model
    state = {"model": m.state_dict(), "epoch": epoch, "rng": rng_state(), "extra": extra or {},
             "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    return path


def load(path, model, optimizer=None, scheduler=None, scaler=None, restore_rng=True, map_location="cpu"):
    """Returns (epoch, extra). The model's weights are loaded strictly."""
    import torch
    state = torch.load(path, map_location=map_location, weights_only=False)
    m = model.module if hasattr(model, "module") else model
    m.load_state_dict(state["model"])
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and "scaler" in state:
        scaler.load_state_dict(state["scaler"])
    if restore_rng and "rng" in state:
        set_rng_state(state["rng"])
    return state.get("epoch", 0), state.get("extra", {})


# ---------------------------------------------------------------- weights repo hand-off
def _wapi():
    from huggingface_hub import HfApi
    tok = env.hf_token(prompt=True)
    if not tok:
        raise RuntimeError("HF WRITE token needed to hand off checkpoints")
    api = HfApi(token=tok)
    return api, f"{env.hf_user(api)}/{env.WEIGHTS_REPO}"


def hand_off(run_id, files=("last.pt",), note=""):
    """Upload <P.ckpt>/<run_id>/<file> to the weights repo. Returns True on success, never raises."""
    if getattr(env.P, "persistent", False) and not os.environ.get("SE_FORCE_HANDOFF"):
        return True                      # Lightning / local: the disk persists
    from .sync import retry
    try:
        from huggingface_hub import CommitOperationAdd
        api, repo = _wapi()
        retry(lambda: api.create_repo(repo, repo_type="model", private=True, exist_ok=True), "create weights repo")
        ops = []
        for f in files:
            p = env.P.ckpt / run_id / f
            if p.is_file():
                ops.append(CommitOperationAdd(path_in_repo=f"runs/{run_id}/{f}", path_or_fileobj=str(p)))
        if ops:
            retry(lambda: api.create_commit(repo_id=repo, repo_type="model", operations=ops,
                                            commit_message=note or f"{run_id}: {', '.join(files)}"), "hand off")
            print(f"[ckpt] handed off {run_id}/{', '.join(f for f in files)} to {repo}")
        return True
    except Exception as e:
        print(f"[ckpt] hand-off FAILED ({type(e).__name__}: {e}). The checkpoint is only on this disk.")
        return False


def fetch(run_id, name="last.pt"):
    """Local path of <run_id>/<name>: local copy if present, else downloaded from the weights repo, else None."""
    local = env.P.ckpt / run_id / name
    if local.is_file():
        return local
    if getattr(env.P, "persistent", False) and not os.environ.get("SE_FORCE_HANDOFF"):
        return None
    try:
        from huggingface_hub import hf_hub_download
        from .sync import retry
        api, repo = _wapi()
        p = retry(lambda: hf_hub_download(repo, f"runs/{run_id}/{name}", repo_type="model", token=api.token,
                                          local_dir=str(env.P.ckpt / "_dl")), f"fetch {run_id}/{name}")
        local.parent.mkdir(parents=True, exist_ok=True)
        os.replace(p, local)
        print(f"[ckpt] fetched {run_id}/{name} from {repo}")
        return local
    except Exception as e:
        if "404" in str(e) or "EntryNotFound" in type(e).__name__ or "RepositoryNotFound" in type(e).__name__:
            return None
        print(f"[ckpt] could not fetch {run_id}/{name}: {type(e).__name__}: {e}")
        return None
