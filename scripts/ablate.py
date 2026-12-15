#!/usr/bin/env python3
"""Run the full ablation: variants x seeds, sequentially, resumably.

A manifest records which runs are finished, so an interrupted sweep picks up
where it left off instead of redoing completed work.

    python scripts/ablate.py --epochs 30 --subset 0.5 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from qtl.config import RUNS
from qtl.utils import human_time, log, setup_logging

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["quantum", "classical", "none"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--subset", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    setup_logging()

    jobs = [(v, s) for v in args.variants for s in args.seeds]
    todo = [(v, s) for v, s in jobs if not (RUNS / f"{v}_seed{s}" / "DONE.json").exists()]
    log.info(f"{len(jobs)} runs total, {len(jobs) - len(todo)} already complete, "
             f"{len(todo)} to go")

    t_start = time.time()
    for i, (variant, seed) in enumerate(todo, 1):
        log.info(f"[{i}/{len(todo)}] {variant} seed={seed}")
        t0 = time.time()
        r = subprocess.run([
            sys.executable, str(HERE / "train.py"),
            "--variant", variant, "--seed", str(seed),
            "--epochs", str(args.epochs), "--subset", str(args.subset),
            "--batch-size", str(args.batch_size), "--workers", str(args.workers),
        ])
        if r.returncode != 0:
            log.error(f"{variant} seed={seed} exited {r.returncode}; "
                      "re-run this command to resume from its last checkpoint")
            return r.returncode
        done = i
        elapsed = time.time() - t_start
        log.info(f"    took {human_time(time.time() - t0)} │ "
                 f"eta {human_time(elapsed / done * (len(todo) - done))}")

    log.info("ablation complete — summarise with:  python scripts/summarise.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
