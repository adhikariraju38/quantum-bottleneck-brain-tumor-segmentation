"""Memory-mapped slice cache + patient-level splitting.

The cache is a small number of large .npy shards, not 57k tiny .h5 files:
reading 57k files per epoch makes you I/O-bound long before the GPU saturates.
Layout (uint8 throughout, 64 KiB/slice):
    images.npy  (N, 128, 128, 3)
    masks.npy   (N, 128, 128)
    patients.npy(N,)  int32 patient id, used for leak-free splitting
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import DataConfig


class SliceCache(Dataset):
    def __init__(self, root, indices: np.ndarray, augment: bool = False):
        self.images = np.load(root / "images.npy", mmap_mode="r")
        self.masks = np.load(root / "masks.npy", mmap_mode="r")
        self.indices = indices
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        img = np.asarray(self.images[j], dtype=np.float32) / 255.0   # (H,W,3)
        msk = np.asarray(self.masks[j], dtype=np.float32) / 255.0    # (H,W)

        if self.augment:
            if np.random.rand() < 0.5:
                img, msk = img[:, ::-1], msk[:, ::-1]
            if np.random.rand() < 0.5:
                img, msk = img[::-1], msk[::-1]
            k = np.random.randint(4)
            if k:
                img, msk = np.rot90(img, k, (0, 1)), np.rot90(msk, k, (0, 1))

        img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        msk = torch.from_numpy(np.ascontiguousarray(msk))[None]
        return img, msk


def patient_split(patients: np.ndarray, cfg: DataConfig, seed: int = 0):
    """Partition slice indices into train and validation.

    The unit of partition is ``cfg.split_by`` and it is the whole point of this
    function, so read carefully:

    ``patient`` (default, correct)
        Holds out whole patients. A patient's slices appear on exactly one side
        of the boundary, so validation measures generalisation to unseen people.

    ``slice`` (deliberately leaky, for the ablation in Section V-F)
        Pools every slice from the selected patients, shuffles, and holds out a
        fraction of *slices*. Because consecutive slices of one patient are
        near-identical images, this places highly correlated samples on both
        sides and inflates validation scores. This is what the original
        implementation did, and reproducing it is how we measure what it cost.

    Both modes draw from the *same* patient subset under the same seed, so the
    only thing that differs between them is where the boundary is drawn. That
    is what makes the comparison attributable to leakage and nothing else.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(patients)
    rng.shuffle(uniq)

    if cfg.subset_fraction < 1.0:
        uniq = uniq[: max(2, int(len(uniq) * cfg.subset_fraction))]

    pool = np.nonzero(np.isin(patients, uniq))[0]      # identical in both modes

    if cfg.split_by == "patient":
        n_val = max(1, int(len(uniq) * cfg.val_fraction))
        val_p = set(uniq[:n_val].tolist())
        is_val = np.isin(patients[pool], list(val_p))
        return pool[~is_val], pool[is_val]

    if cfg.split_by == "slice":
        # Mirror of sklearn's train_test_split over a flat file list.
        shuffled = pool.copy()
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * cfg.val_fraction))
        return np.sort(shuffled[n_val:]), np.sort(shuffled[:n_val])

    raise ValueError(f"unknown split_by {cfg.split_by!r}")


def make_synthetic_cache(root, n: int = 512, n_patients: int = 16, size: int = 128) -> None:
    """Deterministic fake cache so the benchmark and smoke test can run before
    the real BraTS download exists. Shapes and dtypes match the real cache."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    imgs = np.zeros((n, size, size, 3), np.uint8)
    msks = np.zeros((n, size, size), np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n):
        cy, cx = rng.integers(40, size - 40, 2)
        r = rng.integers(8, 22)
        blob = ((yy - cy) ** 2 + (xx - cx) ** 2) < r * r
        base = rng.normal(90, 18, (size, size)).clip(0, 255)
        base[blob] = rng.normal(200, 12, blob.sum()).clip(0, 255)
        imgs[i] = np.repeat(base[:, :, None], 3, 2).astype(np.uint8)
        msks[i] = (blob * 255).astype(np.uint8)
    np.save(root / "images.npy", imgs)
    np.save(root / "masks.npy", msks)
    np.save(root / "patients.npy",
            np.repeat(np.arange(n_patients), n // n_patients).astype(np.int32))
