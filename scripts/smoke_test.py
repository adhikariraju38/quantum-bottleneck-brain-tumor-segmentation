#!/usr/bin/env python3
"""End-to-end smoke test, including a real SIGKILL to prove resume works.

A checkpoint path that has never actually survived a kill is not a checkpoint
path. This runs a short job, kills it with signal 9 mid-training, restarts it,
and asserts that it resumed from the checkpoint rather than starting over.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
from torch.utils.data import DataLoader

from qtl.config import DATA_CACHE, RUNS, Config, DataConfig, TrainConfig
from qtl.data import SliceCache, make_synthetic_cache, patient_split
from qtl.engine import Trainer
from qtl.models import VGG16UNet
from qtl.utils import log, pick_device, seed_everything, setup_logging

SMOKE_CACHE = DATA_CACHE / "_smoke"
SMOKE_RUNS = RUNS / "_smoke"


def build(variant: str, epochs: int, seed: int = 0):
    cfg = Config(
        data=DataConfig(subset_fraction=1.0, val_fraction=0.25),
        train=TrainConfig(variant=variant, epochs=epochs, batch_size=8,
                          seed=seed, num_workers=0, freeze_encoder=True),
    )
    seed_everything(seed)
    patients = np.load(SMOKE_CACHE / "patients.npy")
    tr_idx, va_idx = patient_split(patients, cfg.data, seed)
    tr = DataLoader(SliceCache(SMOKE_CACHE, tr_idx, augment=True),
                    batch_size=cfg.train.batch_size, shuffle=True, num_workers=0)
    va = DataLoader(SliceCache(SMOKE_CACHE, va_idx),
                    batch_size=cfg.train.batch_size, num_workers=0)
    dev = pick_device()
    model = VGG16UNet(cfg, pretrained=False)
    run_dir = SMOKE_RUNS / cfg.run_name
    return cfg, model, dev, run_dir, tr, va


def train_once(variant: str, epochs: int) -> dict:
    cfg, model, dev, run_dir, tr, va = build(variant, epochs)
    t = Trainer(model, cfg, dev, run_dir)
    t.maybe_resume()
    return t.fit(tr, va)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", default=None, help="internal: run as kill victim")
    ap.add_argument("--keep", action="store_true", help="keep artefacts afterwards")
    args = ap.parse_args()
    setup_logging()

    # ---- child mode: long run that the parent will kill --------------------
    if args.child:
        train_once(args.child, epochs=12)
        return 0

    ok = True
    if SMOKE_RUNS.exists():
        shutil.rmtree(SMOKE_RUNS)
    log.info("building synthetic cache (256 slices, 16 patients)")
    make_synthetic_cache(SMOKE_CACHE, n=256, n_patients=16)

    # ---- 1. all three variants train and produce finite losses -------------
    print("\n" + "=" * 72)
    print("1. ALL VARIANTS TRAIN")
    print("=" * 72)
    for v in ("none", "classical", "quantum"):
        t0 = time.time()
        try:
            r = train_once(v, epochs=2)
            csv = SMOKE_RUNS / f"{v}_seed0" / "metrics.csv"
            rows = csv.read_text().strip().splitlines()
            print(f"  ✓ {v:<10} {r['status']:<9} best_dice={r.get('best_val_dice', 0):.4f} "
                  f"│ {len(rows) - 1} epochs logged │ {time.time() - t0:.1f}s")
        except Exception as e:
            ok = False
            print(f"  ✗ {v:<10} FAILED: {type(e).__name__}: {e}")

    # ---- 2. gradients actually reach the quantum weights -------------------
    print("\n" + "=" * 72)
    print("2. QUANTUM LAYER RECEIVES GRADIENT")
    print("=" * 72)
    try:
        cfg, model, dev, *_ = build("quantum", 1)
        model = model.to(dev)
        x = torch.randn(4, 3, 128, 128, device=dev)
        model(x).sum().backward()
        qw = [p for n, p in model.named_parameters() if "qlayer" in n]
        if not qw:
            ok = False; print("  ✗ no quantum parameters found")
        for p in qw:
            g = p.grad
            good = g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
            ok &= bool(good)
            print(f"  {'✓' if good else '✗'} weights{tuple(p.shape)} "
                  f"grad_norm={0.0 if g is None else g.norm().item():.6e}")
    except Exception as e:
        ok = False; print(f"  ✗ FAILED: {type(e).__name__}: {e}")

    # ---- 3. SIGKILL mid-run, then resume -----------------------------------
    print("\n" + "=" * 72)
    print("3. FORCED KILL (SIGKILL) AND RESUME")
    print("=" * 72)
    run_dir = SMOKE_RUNS / "classical_seed0"
    shutil.rmtree(run_dir, ignore_errors=True)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    proc = subprocess.Popen(
        [sys.executable, __file__, "--child", "classical"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    print(f"  started child pid={proc.pid}, waiting for its first checkpoint…")

    ckpt = run_dir / "last.ckpt"
    deadline = time.time() + 240
    while not ckpt.exists() and time.time() < deadline and proc.poll() is None:
        time.sleep(0.5)

    if not ckpt.exists():
        ok = False
        print("  ✗ no checkpoint appeared before timeout")
        proc.kill()
    else:
        before = json.loads((run_dir / "config.json").read_text())
        time.sleep(1.5)                       # let it get further into training
        os.kill(proc.pid, signal.SIGKILL)     # hard kill — no cleanup, no flush
        proc.wait()
        print(f"  ✓ SIGKILLed pid={proc.pid} (no graceful shutdown)")

        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        killed_at = ck["epoch"]
        rows_before = len((run_dir / "metrics.csv").read_text().strip().splitlines()) - 1
        print(f"  ✓ checkpoint survived: epoch={killed_at}, {rows_before} epochs in CSV")

        print("  restarting…")
        cfg, model, dev, rd, tr, va = build("classical", 12)
        t = Trainer(model, cfg, dev, rd)
        t.maybe_resume()
        # STRICT: the resumed epoch must be exactly where the checkpoint left off.
        resumed = t.start_epoch == killed_at + 1
        ok &= bool(resumed)
        print(f"  {'✓' if resumed else '✗'} start_epoch={t.start_epoch} "
              f"(expected {killed_at + 1}) — did not silently restart from 0")
        if not resumed:
            print("      ^ resume is BROKEN; the run would have restarted from scratch")
        r = t.fit(tr, va)
        rows_after = len((run_dir / "metrics.csv").read_text().strip().splitlines()) - 1
        finished = r["status"] in ("complete", "already_complete") and rows_after > rows_before
        ok &= bool(finished)
        print(f"  {'✓' if finished else '✗'} completed to 12 epochs: "
              f"{rows_before} → {rows_after} rows logged")

        # ---- 4. corrupt `last`, ensure `best` rescues the run --------------
        print("\n" + "=" * 72)
        print("4. CORRUPT CHECKPOINT FALLBACK")
        print("=" * 72)
        ckpt.write_bytes(b"this is not a torch checkpoint")
        try:
            cfg, model, dev, rd, tr, va = build("classical", 12)
            t2 = Trainer(model, cfg, dev, rd)
            t2.maybe_resume()
            # best.ckpt must supply a real epoch; start_epoch==0 means both
            # checkpoints were rejected and we silently lost all progress.
            recovered = t2.start_epoch > 0 and t2.best_dice > 0
            ok &= bool(recovered)
            print(f"  {'✓' if recovered else '✗'} corrupt last.ckpt rejected; "
                  f"best.ckpt restored epoch={t2.start_epoch} dice={t2.best_dice:.4f}")
            if not recovered:
                print("      ^ fallback is BROKEN; progress would be lost")
        except Exception as e:
            ok = False; print(f"  ✗ FAILED: {type(e).__name__}: {e}")

    if not args.keep:
        shutil.rmtree(SMOKE_CACHE, ignore_errors=True)
        shutil.rmtree(SMOKE_RUNS, ignore_errors=True)

    print("\n" + "=" * 72)
    print("SMOKE TEST PASSED" if ok else "SMOKE TEST FAILED")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
