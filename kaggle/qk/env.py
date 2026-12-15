"""Paths, platform detection, installs, tokens and seeding shared by every notebook.

Layout:
  P.root   SMALL files that must survive (splits, results, run configs, metric logs). On Kaggle this is
           /kaggle/working/QTL_Revision and is carried between sessions by qk.sync through the private HF state repo.
  P.local  BIG scratch (data cache, checkpoints). On Kaggle /kaggle/temp (lost at session end); checkpoints are handed
           off to the private HF weights repo by qk.ckpt, the preprocessed data cache lives in the private HF data repo.
"""
import importlib
import importlib.util
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

PROJECT = "QTL_Revision"
STATE_REPO = "qtl-revision-state"          # dataset repo: small state + code zip
WEIGHTS_REPO = "qtl-revision-weights"      # model repo: checkpoints
DATA_REPO = "qtl-revision-data"            # dataset repo: preprocessed BraTS / LGG caches (private: BraTS licence)
CODE_ZIP = "QTL_Revision_code.zip"
SPLIT_SEED = 2026


class _Paths:
    """Filled in by init(): P.root, P.local, P.data, P.splits, P.results, P.runs, P.ckpt, ..."""


P = _Paths()

PIP = {
    # Kaggle images already ship torch/torchvision/numpy/scipy/pandas/matplotlib; these are the extras.
    "core": ["huggingface_hub>=0.24", "scipy", "pandas", "tqdm"],
    "data": ["h5py", "pillow"],
    "pennylane": ["pennylane>=0.38"],      # only to cross-check the torch simulator (self-test)
    "eval": ["matplotlib", "scikit-learn"],
}


def detect_platform():
    """colab | kaggle | lightning | local. Override with the environment variable SE_PLATFORM."""
    if os.environ.get("SE_PLATFORM"):
        return os.environ["SE_PLATFORM"]
    if os.path.isdir("/kaggle/working"):
        return "kaggle"
    if os.path.isdir("/teamspace"):
        return "lightning"
    try:
        if importlib.util.find_spec("google.colab") is not None:
            return "colab"
    except (ImportError, ValueError):
        pass
    return "local"


def pick_scratch(candidates, need_gb=10):
    for c in candidates:
        try:
            os.makedirs(c, exist_ok=True)
            if os.access(c, os.W_OK) and shutil.disk_usage(c).free >= need_gb * 2**30:
                return str(Path(c) / "work")
        except OSError:
            continue
    return None


def init(root=None, local=None, platform=None):
    """Create the folders for this platform and put code/ on sys.path. Returns P.

    kaggle    small files in /kaggle/working/QTL_Revision (synced via HF), big files on /kaggle/temp.
    colab     small files in /content/QTL_Revision (synced via HF; Drive is not used), big files in /content/work.
    lightning everything persists under the Studio folder.
    local     everything under ~/QTL_Revision (or SE_ROOT).
    """
    plat = platform or detect_platform()
    P.platform = plat
    P.persistent, P.sync = False, False
    if plat == "kaggle":
        root = root or f"/kaggle/working/{PROJECT}"
        local = local or pick_scratch(["/kaggle/temp", "/tmp"]) or f"/kaggle/working/work"
        P.sync = True
    elif plat == "colab":
        root = root or f"/content/{PROJECT}"
        local = local or "/content/work"
        P.sync = True
    elif plat == "lightning":
        base = "/teamspace/studios/this_studio" if os.path.isdir("/teamspace/studios/this_studio") else str(Path.home())
        root = root or f"{base}/{PROJECT}"
        local = local or f"{root}/work"
        P.persistent = True
    else:
        root = root or os.environ.get("SE_ROOT") or str(Path.home() / PROJECT)
        local = local or f"{root}/work"
        P.persistent = True
    P.root = Path(root)
    P.local = Path(local)
    P.local.mkdir(parents=True, exist_ok=True)
    for name in ["code", "splits", "results", "runs", "metrics", "logs", "tmp"]:
        setattr(P, name, P.root / name)
        getattr(P, name).mkdir(parents=True, exist_ok=True)
    P.data = P.local / "data"            # torchvision downloads (re-downloaded each Kaggle session, ~170 MB for CIFAR)
    P.ckpt = P.local / "ckpt"            # checkpoints: big, handed off to the HF weights repo
    for d in (P.data, P.ckpt):
        d.mkdir(parents=True, exist_ok=True)
    if str(P.root / "code") not in sys.path:
        sys.path.insert(0, str(P.root / "code"))
    return P


def ensure(*stages):
    """pip-install the package groups once per session."""
    import hashlib
    for st in stages:
        pkgs = PIP[st]
        tag = hashlib.md5(" ".join(pkgs).encode()).hexdigest()[:8]
        marker = P.local / f".pip_{st}_{tag}"
        if marker.exists():
            continue
        print(f"[env] installing {st}: {' '.join(pkgs)}")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs])
        if r.returncode != 0:
            raise RuntimeError(f"pip install failed for stage {st}")
        importlib.invalidate_caches()
        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def hf_token(prompt=False):
    """Token lookup: env HF_TOKEN -> Kaggle secret HF_TOKEN -> Colab secret -> <root>/.hf_token or ~/.hf_token
    -> hidden prompt (only if prompt=True). Never printed or logged."""
    tok = os.environ.get("HF_TOKEN")
    if not tok and (getattr(P, "platform", "") == "kaggle" or os.path.isdir("/kaggle/working")):
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass
    if not tok and getattr(P, "platform", "") == "colab":
        try:
            from google.colab import userdata
            tok = userdata.get("HF_TOKEN")
        except Exception:
            pass
    if not tok:
        for f in (getattr(P, "root", None) and Path(P.root) / ".hf_token", Path.home() / ".hf_token"):
            if f and Path(f).is_file() and Path(f).read_text().strip():
                tok = Path(f).read_text().strip()
                break
    if not tok and prompt:
        import getpass
        tok = getpass.getpass("Hugging Face WRITE token (hidden, asked once per session): ").strip()
    if tok:
        os.environ["HF_TOKEN"] = tok
    return tok or None


def hf_user(api=None):
    """HF user name: env HF_USER, then <root>/.hf_user, then whoami() (rate-limited, so cached)."""
    if os.environ.get("HF_USER"):
        return os.environ["HF_USER"]
    f = Path(getattr(P, "root", Path.home())) / ".hf_user"
    if f.is_file() and f.read_text().strip():
        os.environ["HF_USER"] = f.read_text().strip()
        return os.environ["HF_USER"]
    from huggingface_hub import HfApi
    api = api or HfApi(token=hf_token(prompt=True))
    last = None
    for wait in (0, 30, 90, 180):
        time.sleep(wait)
        try:
            name = api.whoami()["name"]
            os.environ["HF_USER"] = name
            try:
                f.write_text(name)
            except OSError:
                pass
            return name
        except Exception as e:
            last = e
    raise RuntimeError(f"could not look up the HF user name ({last}); set the environment variable HF_USER")


def banner():
    try:
        import torch
        n = torch.cuda.device_count()
        if n:
            for i in range(n):
                p = torch.cuda.get_device_properties(i)
                print(f"[env] GPU {i}: {p.name}  {p.total_memory / 2**30:.1f} GB")
        else:
            print("[env] WARNING: no GPU (Kaggle: Settings > Accelerator > GPU T4 x2)")
    except Exception as e:
        print("[env] torch not importable:", e)
    print(f"[env] platform: {P.platform}  sync via HF: {P.sync}  persistent big files: {P.persistent}")
    for label, path in [("scratch", P.local), ("state", P.root)]:
        try:
            u = shutil.disk_usage(path)
            print(f"[env] {label}: {u.free / 2**30:.1f} GB free  [{path}]")
        except Exception:
            pass


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed, deterministic=False):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
