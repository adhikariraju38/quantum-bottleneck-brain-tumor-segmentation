#!/usr/bin/env python3
"""Isolate the effect of slice-level vs patient-level splitting.

Compares `quantum_slice_seed*` (leaky) against `quantum_seed*` (correct).
Everything else — architecture, data, subset, epochs, seed — is identical, so
the difference is attributable to the partition boundary alone.
"""
from __future__ import annotations

import csv
import statistics as st
import sys

import _bootstrap  # noqa: F401
import numpy as np

from qtl.config import DATA_CACHE, RUNS, DataConfig
from qtl.data import patient_split

TAIL = 5
SEEDS = (0, 1, 2)


def tail_mean(run, key="val_dice"):
    f = RUNS / run / "metrics.csv"
    if not (RUNS / run / "DONE.json").exists() or not f.exists():
        return None
    rows = list(csv.DictReader(f.open()))
    return st.mean(float(r[key]) for r in rows[-TAIL:])


def main() -> int:
    pat = np.load(DATA_CACHE / "patients.npy")

    print("=" * 72)
    print("LEAKAGE BY CONSTRUCTION  (subset 0.5, identical patient pool)")
    print("=" * 72)
    for mode in ("patient", "slice"):
        tr, va = patient_split(pat, DataConfig(subset_fraction=0.5, split_by=mode), 0)
        vp, tp = set(pat[va]), set(pat[tr])
        pct = 100 * len(vp & tp) / len(vp)
        print(f"  {mode:<8} val patients {len(vp):>4} | also in train {len(vp & tp):>4} ({pct:.0f}%)")

    print()
    print("=" * 72)
    print("EFFECT ON REPORTED PERFORMANCE")
    print("=" * 72)
    print(f"  {'seed':>4} {'patient-level':>15} {'slice-level':>13} {'inflation':>11}")
    print("  " + "-" * 46)
    diffs = []
    for s in SEEDS:
        a, b = tail_mean(f"quantum_seed{s}"), tail_mean(f"quantum_slice_seed{s}")
        if a is None or b is None:
            print(f"  {s:>4} {'(incomplete)':>15}")
            continue
        diffs.append(b - a)
        print(f"  {s:>4} {a:>15.4f} {b:>13.4f} {b - a:>+11.4f}")

    if len(diffs) >= 2:
        m, sd = st.mean(diffs), st.stdev(diffs)
        se = sd / len(diffs) ** 0.5
        print("  " + "-" * 46)
        print(f"  {'mean':>4} {'':>15} {'':>13} {m:>+11.4f}")
        print()
        print(f"  Slice-level splitting inflates validation Dice by")
        print(f"  {m:+.4f} +/- {sd:.4f} (SD), SE {se:.4f}, n={len(diffs)} paired seeds.")
        consistent = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
        print(f"  Sign consistent across seeds: {'YES' if consistent else 'NO'}")
        if se > 0:
            t = m / se
            print(f"  t = {t:+.2f} on {len(diffs)-1} df (two-sided critical value 4.303)")
            print(f"  -> {'SIGNIFICANT' if abs(t) > 4.303 else 'not significant at p<0.05'}")
        print()
        print("  This is the quantity the paper previously could not separate from")
        print("  the circuit and skip-connection corrections.")
    elif diffs:
        print(f"\n  only {len(diffs)} paired seed(s) complete; no error estimate yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
