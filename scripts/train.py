#!/usr/bin/env python3
"""Train a single configuration. Resumable: re-run the same command to continue.

    python scripts/train.py --variant quantum --seed 0 --epochs 30 --subset 0.5
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401
import numpy as np
import torch
from torch.utils.data import DataLoader

from qtl.config import DATA_CACHE, RUNS, Config, DataConfig, TrainConfig
from qtl.data import SliceCache, patient_split
from qtl.engine import Trainer
from qtl.models import VGG16UNet
from qtl.utils import log, pick_device, seed_everything, setup_logging


def build_loaders(cfg: Config):
    if not (DATA_CACHE / "patients.npy").exists():
        log.error(f"no cache at {DATA_CACHE}. Run `make data` (real) or "
                  f"`make synthetic` (fake) first.")
        sys.exit(1)
    patients = np.load(DATA_CACHE / "patients.npy")
    tr_idx, va_idx = patient_split(patients, cfg.data, cfg.train.seed)
    log.info(f"train {len(tr_idx)} slices / val {len(va_idx)} slices "
             f"({len(np.unique(patients))} patients, split by {cfg.data.split_by})")
    nw = cfg.train.num_workers
    tr = DataLoader(SliceCache(DATA_CACHE, tr_idx, augment=True),
                    batch_size=cfg.train.batch_size, shuffle=True,
                    num_workers=nw, persistent_workers=nw > 0, drop_last=True)
    va = DataLoader(SliceCache(DATA_CACHE, va_idx),
                    batch_size=cfg.train.batch_size, num_workers=nw,
                    persistent_workers=nw > 0)
    return tr, va


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["quantum", "classical", "none"], default="quantum")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--subset", type=float, default=1.0, help="fraction of patients")
    ap.add_argument("--split-by", choices=["patient", "slice"], default="patient",
                    help="partition unit; 'slice' is deliberately leaky (see docs/07)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--run-dir", default=None)
    args = ap.parse_args()
    setup_logging()

    cfg = Config(
        data=DataConfig(subset_fraction=args.subset, split_by=args.split_by),
        train=TrainConfig(variant=args.variant, seed=args.seed, epochs=args.epochs,
                          batch_size=args.batch_size, lr=args.lr,
                          num_workers=args.workers),
    )
    seed_everything(cfg.train.seed)
    dev = pick_device(args.device)
    run_dir = RUNS / (args.run_dir or cfg.run_name)

    model = VGG16UNet(cfg, pretrained=True)
    log.info(f"variant={cfg.train.variant} seed={cfg.train.seed} device={dev} "
             f"trainable={model.trainable_parameters() / 1e6:.2f}M -> {run_dir}")
    log.warning("hyperparameters marked PROVISIONAL in config.py are assumptions, "
                "not the original authors' values")

    tr, va = build_loaders(cfg)
    t = Trainer(model, cfg, dev, run_dir)
    t.maybe_resume()
    r = t.fit(tr, va)
    log.info(f"finished: {r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
