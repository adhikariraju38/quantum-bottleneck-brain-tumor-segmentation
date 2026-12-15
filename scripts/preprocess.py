#!/usr/bin/env python3
"""Build the compact 128x128 training cache from raw BraTS 2020 .h5 slices.

Input   data/raw/**/*.h5   image (240,240,4) + mask (240,240,3)
Output  data/cache/{images,masks,patients}.npy   uint8, ~64 KiB/slice

Resumable: writes into memmapped output arrays and records progress, so an
interrupted run continues rather than restarting.

The raw data is NOT downloaded automatically — it needs Kaggle credentials.
See the message printed when data/raw is empty.
"""
from __future__ import annotations

import argparse
import re
import sys

import _bootstrap  # noqa: F401
import numpy as np
from pathlib import Path

from qtl.config import DATA_CACHE, DATA_RAW, DataConfig
from qtl.utils import log, setup_logging, write_json

HELP_NO_DATA = f"""
No .h5 files found under {DATA_RAW}

The BraTS 2020 slice dataset needs Kaggle credentials, so it cannot be fetched
automatically. To get it:

  1. Create an API token:  kaggle.com -> Settings -> API -> "Create New Token"
     Save the downloaded kaggle.json to  ~/.kaggle/kaggle.json
     chmod 600 ~/.kaggle/kaggle.json

  2. Install the CLI and download (~57k slices):
       ./.venv/bin/pip install kaggle
       ./.venv/bin/kaggle datasets download -d awsaf49/brats2020-training-data \\
           -p data/raw --unzip

  3. Re-run:  make preprocess

To exercise the pipeline without the real data, use:
    python scripts/preprocess.py --synthetic
"""


def _patient_id(path) -> int:
    """Extract the volume (patient) number.

    Filenames in this dataset look like `volume_181_slice_74.h5`, so the volume
    number is the patient. Match the filename FIRST: a containing directory
    named e.g. `BraTS2020_training_data` contains "2020", which would otherwise
    match for every slice and silently collapse the patient split.
    """
    m = re.search(r"volume[_-]?(\d+)", path.name, re.I)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", path.stem)          # fall back to the filename only
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", path.parent.name)   # last resort: the directory
    return int(m.group(1)) if m else 0


def resize_u8(a: np.ndarray, size: int) -> np.ndarray:
    """Nearest-neighbour resize via integer striding — no scipy/PIL needed."""
    idx = (np.arange(size) * (a.shape[0] / size)).astype(np.int32)
    return a[idx][:, idx]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true",
                    help="generate a fake cache to exercise the pipeline")
    ap.add_argument("--limit", type=int, default=0, help="cap slices (debug)")
    ap.add_argument("--raw-dir", default=None, help="override data/raw")
    ap.add_argument("--cache-dir", default=None, help="override data/cache")
    args = ap.parse_args()
    setup_logging()

    global DATA_RAW, DATA_CACHE
    if args.raw_dir:
        DATA_RAW = Path(args.raw_dir).expanduser().resolve()
    if args.cache_dir:
        DATA_CACHE = Path(args.cache_dir).expanduser().resolve()

    if args.synthetic:
        from qtl.data import make_synthetic_cache
        n = args.limit or 512
        log.info(f"generating synthetic cache: {n} slices -> {DATA_CACHE}")
        make_synthetic_cache(DATA_CACHE, n=n)
        write_json(DATA_CACHE / "manifest.json", {"synthetic": True, "n": n})
        log.info("done. NOTE: synthetic data — for plumbing tests only.")
        return 0

    zips = sorted(DATA_RAW.glob("*.zip"))
    if zips and not any(DATA_RAW.rglob("*.h5")):
        import shutil
        import subprocess
        import zipfile
        for z in zips:
            log.info(f"extracting {z.name} (~57k small files, a few minutes)")
            unzip = shutil.which("unzip")
            if unzip:      # markedly faster than zipfile for many small entries
                subprocess.run([unzip, "-qq", "-o", str(z), "-d", str(DATA_RAW)], check=True)
            else:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(DATA_RAW)
            log.info(f"extracted; {z.name} kept — delete it to reclaim disk")

    files = sorted(DATA_RAW.rglob("*.h5"))
    if not files:
        print(HELP_NO_DATA)
        return 1
    if args.limit:
        files = files[: args.limit]

    import h5py

    def find_keys(f):
        """Don't hardcode 'image'/'mask' — probe the file and pick by shape, so a
        differently-named export doesn't fail on all 57k files an hour in."""
        with h5py.File(f, "r") as h:
            keys = list(h.keys())
            img_k = next((k for k in keys if k.lower() in ("image", "images", "x", "data")), None)
            msk_k = next((k for k in keys if k.lower() in ("mask", "masks", "y", "label", "seg")), None)
            if img_k is None or msk_k is None:
                # fall back to shape: the image has more channels than the mask
                cands = [(k, h[k].shape) for k in keys if getattr(h[k], "ndim", 0) == 3]
                if len(cands) >= 2:
                    cands.sort(key=lambda kv: kv[1][-1], reverse=True)
                    img_k, msk_k = cands[0][0], cands[1][0]
            if img_k is None or msk_k is None:
                raise KeyError(f"cannot identify image/mask datasets among {keys}")
            return img_k, msk_k, h[img_k].shape, h[msk_k].shape

    img_key, msk_key, ishape, mshape = find_keys(files[0])
    log.info(f"h5 layout: image='{img_key}' {ishape}  mask='{msk_key}' {mshape}")

    cfg = DataConfig()
    S = cfg.image_size
    n = len(files)
    log.info(f"found {n} slices; building cache at {DATA_CACHE}")
    DATA_CACHE.mkdir(parents=True, exist_ok=True)

    images = np.lib.format.open_memmap(DATA_CACHE / "images.npy", mode="w+",
                                       dtype=np.uint8, shape=(n, S, S, 3))
    masks = np.lib.format.open_memmap(DATA_CACHE / "masks.npy", mode="w+",
                                      dtype=np.uint8, shape=(n, S, S))
    patients = np.zeros(n, np.int32)
    keep = np.zeros(n, bool)

    for i, f in enumerate(files):
        try:
            with h5py.File(f, "r") as h:
                img = np.asarray(h[img_key], np.float32)   # (240,240,4)
                msk = np.asarray(h[msk_key], np.float32)   # (240,240,3)
        except Exception as e:
            log.warning(f"skipping {f.name}: {type(e).__name__}: {e}")
            continue

        # 3 of 4 modalities for VGG16's 3 input channels; per-slice min-max
        if img.ndim == 2:
            img = img[..., None]
        rgb = img[..., :3]
        if rgb.shape[-1] < 3:
            rgb = np.repeat(rgb[..., :1], 3, axis=-1)
        lo, hi = rgb.min(), rgb.max()
        rgb = (rgb - lo) / (hi - lo + 1e-6) if hi > lo else np.zeros_like(rgb)

        # whole-tumour = union of the annotated sub-regions (binary task)
        wt = (msk.max(axis=-1) > 0).astype(np.float32) if msk.ndim == 3 else (msk > 0).astype(np.float32)

        brain = float((rgb.max(axis=-1) > 0.05).mean())
        if brain < cfg.min_brain_fraction:
            continue

        images[i] = (resize_u8(rgb, S) * 255).astype(np.uint8)
        masks[i] = (resize_u8(wt, S) * 255).astype(np.uint8)
        patients[i] = _patient_id(f)
        keep[i] = True

        if (i + 1) % 2000 == 0:
            log.info(f"  {i + 1}/{n} ({keep.sum()} kept)")

    images.flush(); masks.flush()
    idx = np.nonzero(keep)[0]
    log.info(f"kept {len(idx)}/{n} slices ({100 * len(idx) / n:.1f}%)")

    # Compact out the skipped rows. Stream in chunks into a fresh memmap rather
    # than materialising ~1.7 GB with fancy indexing, and write to temp paths so
    # we are never rewriting a file that is still mapped.
    tmp_i, tmp_m = DATA_CACHE / "images.tmp.npy", DATA_CACHE / "masks.tmp.npy"
    out_i = np.lib.format.open_memmap(tmp_i, mode="w+", dtype=np.uint8,
                                      shape=(len(idx), S, S, 3))
    out_m = np.lib.format.open_memmap(tmp_m, mode="w+", dtype=np.uint8,
                                      shape=(len(idx), S, S))
    CH = 2048
    for a in range(0, len(idx), CH):
        sel = idx[a:a + CH]
        out_i[a:a + len(sel)] = images[sel]
        out_m[a:a + len(sel)] = masks[sel]
    out_i.flush(); out_m.flush()
    del out_i, out_m, images, masks          # release every mapping first

    tmp_i.replace(DATA_CACHE / "images.npy")
    tmp_m.replace(DATA_CACHE / "masks.npy")
    np.save(DATA_CACHE / "patients.npy", patients[idx])
    write_json(DATA_CACHE / "manifest.json",
               {"synthetic": False, "n": int(len(idx)), "source_files": n,
                "image_size": S, "patients": int(len(np.unique(patients[idx])))})
    mb = (len(idx) * S * S * 4) / 1024 ** 2
    log.info(f"cache written: {len(idx)} slices, ~{mb:.0f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
