"""Datasets, caches, splits and a GPU-resident loader.

Caches (uint8, 128x128, built once, kept in the private HF data repo <user>/qtl-revision-data):
  brats/  images.npy (N,128,128,3)  masks.npy (N,128,128) 0/255  patients.npy (N,) int32  slices.npy (N,) int32
          Built exactly as scripts/preprocess.py built data/cache (the cache behind the submitted results):
          channels 0..2 of the h5 image = FLAIR, T1, T1ce (identified from tumour-region contrast; see
          docs/10-ijcds-revision-plan.md), joint per-slice min-max, binary whole-tumour union, nearest resize,
          slices with < 2 % brain dropped. 47,880 slices / 369 patients.
  lgg/    same layout, from the TCGA-LGG FLAIR-abnormality dataset (Buda et al. 2019; Kaggle
          mateuszbuda/lgg-mri-segmentation, 110 patients). Its tif channels are (pre-contrast T1, FLAIR,
          post-contrast T1); they are stored re-ordered to (FLAIR, T1, T1ce) so the BraTS models can be tested on it
          zero-shot with matching channel semantics.

Splits (all patient ids, saved in splits/ of the state repo so every run and the paper use the same ones):
  BraTS   a FIXED held-out test set of 20 % of patients (SPLIT_SEED). It is never trained on or used for any choice.
          The remaining pool is split per seed into train / val, by PATIENT (corrected) or by SLICE (defect A1).
          Under the slice split, val shares patients with train (the leak) but test does not, so the leak's
          inflation is measured directly as val - test.
  LGG     5-fold patient-level cross-validation (fold k = test), val = 15 % of the remaining patients.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from . import env

SIZE = 128
MIN_BRAIN = 0.02
TEST_FRAC = 0.20
VAL_FRAC = 0.15
LGG_FOLDS = 5
LGG_TO_BRATS = [1, 0, 2]          # tif (pre, FLAIR, post) -> (FLAIR, T1, T1ce)


# ------------------------------------------------------------------------------------------------ cache building
def _resize_u8(a, size=SIZE):
    idx = (np.arange(size) * (a.shape[0] / size)).astype(np.int32)
    return a[idx][:, idx]


def _norm_and_keep(rgb):
    """Joint per-slice min-max over the 3 channels, then the brain-fraction filter (as scripts/preprocess.py)."""
    lo, hi = rgb.min(), rgb.max()
    rgb = (rgb - lo) / (hi - lo + 1e-6) if hi > lo else np.zeros_like(rgb)
    brain = float((rgb.max(axis=-1) > 0.05).mean())
    return rgb, brain >= MIN_BRAIN


def _brats_one(path):
    import h5py
    try:
        with h5py.File(path, "r") as h:
            img = np.asarray(h["image"], np.float32)
            msk = np.asarray(h["mask"], np.float32)
    except Exception:
        return None
    rgb, keep = _norm_and_keep(img[..., :3])
    if not keep:
        return None
    wt = (msk.max(axis=-1) > 0).astype(np.float32)
    name = Path(path).name
    pid = int(re.search(r"volume[_-]?(\d+)", name).group(1))
    sl = int(re.search(r"slice[_-]?(\d+)", name).group(1))
    return ((_resize_u8(rgb) * 255).astype(np.uint8), (_resize_u8(wt) * 255).astype(np.uint8), pid, sl)


def _lgg_one(args):
    img_path, msk_path, pid = args
    from PIL import Image
    img = np.asarray(Image.open(img_path).convert("RGB"), np.float32)[..., LGG_TO_BRATS]
    msk = np.asarray(Image.open(msk_path).convert("L"), np.float32)
    rgb, keep = _norm_and_keep(img)
    if not keep:
        return None
    sl = int(re.search(r"_(\d+)\.tif$", img_path).group(1))
    return ((_resize_u8(rgb) * 255).astype(np.uint8), ((_resize_u8(msk) > 127) * 255).astype(np.uint8), pid, sl)


def _write(out, results, meta):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = [r for r in results if r is not None]
    np.save(out / "images.npy", np.stack([r[0] for r in res]))
    np.save(out / "masks.npy", np.stack([r[1] for r in res]))
    np.save(out / "patients.npy", np.array([r[2] for r in res], np.int32))
    np.save(out / "slices.npy", np.array([r[3] for r in res], np.int32))
    meta = dict(meta, n=len(res), patients=int(len(set(r[2] for r in res))), image_size=SIZE)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"[data] wrote {out}: {meta}")
    return meta


def find_input(pattern, roots=("/kaggle/input",)):
    """All files matching pattern under the roots. os.walk(followlinks=True): Kaggle mounts attached datasets through
    symlinks, which Path.rglob does not descend into."""
    import fnmatch
    for r in roots:
        hits = []
        for dirpath, _, files in os.walk(r, followlinks=True):
            hits += [Path(dirpath) / f for f in files if fnmatch.fnmatch(f, pattern)]
        if hits:
            return sorted(hits)
    return []


KAGGLE_SLUGS = {"brats": "awsaf49/brats2020-training-data", "lgg": "mateuszbuda/lgg-mri-segmentation"}


def find_or_download(pattern, name):
    """Files from an attached Kaggle dataset; if none is attached, download it with kagglehub (pre-installed and
    already authenticated in Kaggle notebooks; needs Internet On)."""
    hits = find_input(pattern)
    if hits:
        return hits
    slug = KAGGLE_SLUGS[name]
    print(f"[data] {slug} is not attached; downloading it with kagglehub (several minutes for BraTS, ~7 GB) ...", flush=True)
    try:
        import kagglehub
        path = kagglehub.dataset_download(slug)
    except Exception as e:
        print(f"[data] kagglehub download failed: {type(e).__name__}: {str(e)[:300]}")
        return []
    print(f"[data] downloaded to {path}")
    return find_input(pattern, (str(path),))


def input_listing(root="/kaggle/input", depth=3):
    """What is attached, for error messages."""
    out = []
    for dirpath, dirs, files in os.walk(root, followlinks=True):
        lvl = Path(dirpath).relative_to(root).parts
        if len(lvl) >= depth:
            dirs[:] = []
            continue
        out.append(f"{'  ' * len(lvl)}{Path(dirpath).name}/  ({len(files)} files, {len(dirs)} dirs)")
    return "\n".join(out[:40]) or f"{root} is empty or missing"


def build_brats(out, files=None, workers=None):
    """files: the 57,195 BraTS2020 .h5 slices (Kaggle dataset awsaf49/brats2020-training-data)."""
    from multiprocessing import Pool
    files = sorted(files or find_or_download("volume_*_slice_*.h5", "brats"), key=lambda p: str(p))
    if not files:
        raise FileNotFoundError("no volume_*_slice_*.h5: attach awsaf49/brats2020-training-data (Add Input > Datasets) "
                                "or turn Internet On for the kagglehub download. Attached now:\n" + input_listing())
    print(f"[data] BraTS: {len(files)} h5 slices")
    with Pool(workers or os.cpu_count()) as pool:
        res = pool.map(_brats_one, [str(f) for f in files], chunksize=256)
    return _write(out, res, {"dataset": "brats2020", "source_files": len(files), "channels": ["FLAIR", "T1", "T1ce"]})


def build_lgg(out, root=None, workers=None):
    """Kaggle dataset mateuszbuda/lgg-mri-segmentation (kaggle_3m/<patient>/<patient>_<k>.tif + _mask.tif)."""
    from multiprocessing import Pool
    imgs = [p for p in (find_or_download("*.tif", "lgg") if root is None else find_input("*.tif", (str(root),)))
            if not p.name.endswith("_mask.tif")]
    if not imgs:
        raise FileNotFoundError("no .tif under /kaggle/input: attach mateuszbuda/lgg-mri-segmentation "
                                "(Add Input > Datasets). Attached now:\n" + input_listing())
    by_dir = {}
    for p in imgs:                                  # the dataset ships kaggle_3m twice (nested copy): dedupe by name
        by_dir.setdefault(p.parent.name, {})[p.name] = p
    patients = sorted(by_dir)
    jobs = []
    for pid, name in enumerate(patients):
        for fn, p in sorted(by_dir[name].items()):
            m = p.with_name(p.stem + "_mask.tif")
            if m.exists():
                jobs.append((str(p), str(m), pid))
    print(f"[data] LGG: {len(jobs)} slices from {len(patients)} patients")
    with Pool(workers or os.cpu_count()) as pool:
        res = pool.map(_lgg_one, jobs, chunksize=64)
    meta = _write(out, res, {"dataset": "tcga_lgg_kaggle_3m", "channels": ["FLAIR", "T1(pre)", "T1(post)"],
                             "patient_names": patients})
    return meta


# ------------------------------------------------------------------------------------------------ HF data repo
def _api():
    from huggingface_hub import HfApi
    api = HfApi(token=env.hf_token(prompt=True))
    return api, f"{env.hf_user(api)}/{env.DATA_REPO}"


def push_cache(name, folder):
    from .sync import retry
    api, repo = _api()
    retry(lambda: api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True), "create data repo")
    retry(lambda: api.upload_folder(folder_path=str(folder), path_in_repo=name, repo_id=repo, repo_type="dataset",
                                    commit_message=f"{name} cache"), f"upload {name} cache")
    print(f"[data] pushed {name} cache to {repo} (private)")


CACHE_FILES = ("images.npy", "masks.npy", "patients.npy", "slices.npy", "manifest.json")


def _complete(d):
    return all((d / f).is_file() for f in CACHE_FILES)


def cache_dir(name):
    """Local folder of a cache: P.data/<name>, downloaded from the HF data repo if missing. None if unavailable.
    Two processes (the two T4s) start together: an exclusive file lock makes one download while the other waits,
    and the cache counts as present only when EVERY file is there (manifest.json arrives long before images.npy)."""
    import fcntl
    d = env.P.data / name
    if _complete(d):
        return d
    env.P.data.mkdir(parents=True, exist_ok=True)
    with open(env.P.data / f".{name}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)                 # blocks while the other process downloads
        try:
            if _complete(d):
                return d
            from huggingface_hub import snapshot_download
            from .sync import retry
            api, repo = _api()
            print(f"[data] downloading the {name} cache from {repo} ...", flush=True)
            retry(lambda: snapshot_download(repo, repo_type="dataset", local_dir=str(env.P.data), token=api.token,
                                            allow_patterns=[f"{name}/*"]), f"download {name} cache")
        except Exception as e:
            print(f"[data] {name} cache not available ({type(e).__name__}: {str(e)[:150]})")
            return None
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return d if _complete(d) else None


def load_cache(name):
    d = cache_dir(name)
    if d is None:
        raise FileNotFoundError(f"{name} cache missing: run NB01 (build caches) first")
    return {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("images", "masks", "patients", "slices")}


# ------------------------------------------------------------------------------------------------ splits
def _split_file(name):
    return env.P.splits / f"{name}.json"


def brats_test_patients(patients):
    """Fixed held-out test patients (20 %), identical for every run. Saved once to splits/brats_test.json."""
    f = _split_file("brats_test")
    if f.exists():
        return np.array(json.loads(f.read_text())["test_patients"])
    uniq = np.unique(np.asarray(patients))
    rng = np.random.default_rng(env.SPLIT_SEED)
    rng.shuffle(uniq)
    test = np.sort(uniq[: int(round(len(uniq) * TEST_FRAC))])
    f.write_text(json.dumps({"seed": env.SPLIT_SEED, "fraction": TEST_FRAC, "n": int(len(test)),
                             "test_patients": test.tolist()}, indent=1))
    return test


def lgg_folds(patients):
    f = _split_file("lgg_folds")
    if f.exists():
        return {int(k): np.array(v) for k, v in json.loads(f.read_text())["folds"].items()}
    uniq = np.unique(np.asarray(patients))
    rng = np.random.default_rng(env.SPLIT_SEED)
    rng.shuffle(uniq)
    folds = {k: np.sort(uniq[k::LGG_FOLDS]) for k in range(LGG_FOLDS)}
    f.write_text(json.dumps({"seed": env.SPLIT_SEED, "folds": {k: v.tolist() for k, v in folds.items()}}, indent=1))
    return folds


def make_split(dataset, patients, seed, split="patient", fold=0, subset=1.0):
    """-> dict(train=idx, val=idx, test=idx) of slice indices.

    patient: val patients are disjoint from train.  slice: val slices are drawn from the train patients (the leak).
    subset < 1 keeps that fraction of the pool's patients (same choice in both split modes, so they stay paired)."""
    patients = np.asarray(patients)
    test_p = brats_test_patients(patients) if dataset == "brats" else lgg_folds(patients)[fold]
    is_test = np.isin(patients, test_p)
    pool_p = np.unique(patients[~is_test])
    rng = np.random.default_rng(seed)
    rng.shuffle(pool_p)
    if subset < 1.0:
        pool_p = pool_p[: max(4, int(len(pool_p) * subset))]
    pool = np.nonzero(np.isin(patients, pool_p))[0]
    if split == "patient":
        n_val = max(1, int(round(len(pool_p) * VAL_FRAC)))
        is_val = np.isin(patients[pool], pool_p[:n_val])
        tr, va = pool[~is_val], pool[is_val]
    elif split == "slice":
        sh = pool.copy()
        rng.shuffle(sh)
        n_val = max(1, int(round(len(sh) * VAL_FRAC)))
        tr, va = np.sort(sh[n_val:]), np.sort(sh[:n_val])
    else:
        raise ValueError(split)
    return {"train": tr, "val": va, "test": np.nonzero(is_test)[0]}


def leak_audit(patients, split):
    p = np.asarray(patients)
    tr, va, te = (set(p[split[k]].tolist()) for k in ("train", "val", "test"))
    return {"val_patients_in_train": len(va & tr), "val_patients": len(va), "test_patients_in_train": len(te & tr),
            "test_patients": len(te), "train_slices": int(len(split["train"])), "val_slices": int(len(split["val"])),
            "test_slices": int(len(split["test"]))}


# ------------------------------------------------------------------------------------------------ GPU loader
class GPUSet:
    """The whole cache as uint8 tensors on the device (BraTS: 2.4 GB images + 0.8 GB masks), batches by index.
    Augmentation (as src/qtl/data.py: random h-flip, v-flip, rot90) is done per sample on the GPU."""

    def __init__(self, cache, device):
        import torch
        self.device = device
        self.images = torch.from_numpy(np.ascontiguousarray(cache["images"])).to(device).permute(0, 3, 1, 2)
        self.masks = torch.from_numpy(np.ascontiguousarray(cache["masks"])).to(device).unsqueeze(1)
        self.patients = np.asarray(cache["patients"])
        self.slices = np.asarray(cache["slices"])

    def batch(self, idx, augment=False, gen=None):
        import torch
        ii = torch.as_tensor(np.asarray(idx), device=self.device, dtype=torch.long)
        x = self.images.index_select(0, ii).float().div_(255)
        y = (self.masks.index_select(0, ii) > 127).float()
        if augment:
            b = len(idx)
            r = torch.rand(b, 3, generator=gen).to(self.device)
            hf, vf = r[:, 0] < 0.5, r[:, 1] < 0.5
            x = torch.where(hf[:, None, None, None], x.flip(3), x)
            y = torch.where(hf[:, None, None, None], y.flip(3), y)
            x = torch.where(vf[:, None, None, None], x.flip(2), x)
            y = torch.where(vf[:, None, None, None], y.flip(2), y)
            k = (r[:, 2] * 4).long().clamp(max=3)
            for kk in (1, 2, 3):
                sel = k == kk
                if sel.any():
                    x[sel] = torch.rot90(x[sel], kk, (2, 3))
                    y[sel] = torch.rot90(y[sel], kk, (2, 3))
        return x, y


def epoch_order(n, seed, epoch):
    """Shuffled order of an epoch as a function of (seed, epoch) only, so a resumed run sees the same batches."""
    return np.random.default_rng([seed, epoch, 7]).permutation(n)


def make_synthetic(out, n=480, n_patients=24):
    """Fake cache with the real layout, for the CPU self-test."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    imgs = np.zeros((n, SIZE, SIZE, 3), np.uint8)
    msks = np.zeros((n, SIZE, SIZE), np.uint8)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    for i in range(n):
        base = rng.normal(90, 18, (SIZE, SIZE)).clip(0, 255)
        if rng.random() < 0.6:
            cy, cx = rng.integers(40, SIZE - 40, 2)
            blob = ((yy - cy) ** 2 + (xx - cx) ** 2) < rng.integers(8, 22) ** 2
            base[blob] = rng.normal(200, 12, blob.sum()).clip(0, 255)
            msks[i] = blob * 255
        imgs[i] = np.repeat(base[:, :, None], 3, 2).astype(np.uint8)
    pats = np.repeat(np.arange(1, n_patients + 1), n // n_patients).astype(np.int32)
    np.save(out / "images.npy", imgs)
    np.save(out / "masks.npy", msks)
    np.save(out / "patients.npy", pats)
    np.save(out / "slices.npy", np.tile(np.arange(n // n_patients), n_patients).astype(np.int32))
    (out / "manifest.json").write_text(json.dumps({"synthetic": True, "n": n, "patients": n_patients}))
    return out
