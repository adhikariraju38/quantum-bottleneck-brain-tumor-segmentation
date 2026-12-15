#!/usr/bin/env python3
"""Aggregate finished runs into the table the paper needs.

Two things this does that a naive summary would get wrong:

1. It reports the **mean over the final epochs**, not the best epoch. Picking the
   best epoch cherry-picks the top of the epoch-to-epoch noise and is biased
   upward — on this data by ~0.05 Dice, which is larger than any effect we are
   looking for.

2. It compares variants **pairwise within a seed**. The patient split is seeded,
   so each seed has a different validation set of differing difficulty; an
   unpaired comparison is swamped by that. Because `quantum_seed0` and
   `classical_seed0` share the identical split, their difference cancels split
   difficulty entirely and is far more sensitive.
"""
from __future__ import annotations

import csv
import statistics as st
import sys
from collections import defaultdict

import _bootstrap  # noqa: F401

from qtl.config import RUNS

TAIL = 5
VARIANTS = ("quantum", "classical", "none")


def load():
    """-> {variant: {seed: {metric: value}}}"""
    out = defaultdict(dict)
    for done in sorted(RUNS.glob("*/DONE.json")):
        run = done.parent
        variant, _, seed = run.name.rpartition("_seed")
        rows = list(csv.DictReader((run / "metrics.csv").open()))
        if not rows:
            continue
        tail = rows[-TAIL:] if len(rows) >= TAIL else rows
        vd = [float(r["val_dice"]) for r in rows]
        out[variant][int(seed)] = {
            "dice": st.mean(float(r["val_dice"]) for r in tail),
            "iou": st.mean(float(r["val_iou"]) for r in tail),
            "loss": st.mean(float(r["val_loss"]) for r in tail),
            "best": max(vd),
            "noise": st.stdev(vd[len(vd) // 3:]) if len(vd) >= 6 else 0.0,
            "epochs": len(rows),
        }
    return out


def fmt(vals):
    return f"{st.mean(vals):.4f} ± {st.stdev(vals):.4f}" if len(vals) > 1 else f"{vals[0]:.4f}   —   "


def main() -> int:
    data = load()
    if not data:
        print(f"no completed runs under {RUNS}")
        return 1

    done = {v: sorted(data[v]) for v in VARIANTS if v in data}
    print("\ncompleted runs: " + " | ".join(f"{v} seeds {s}" for v, s in done.items()))

    print(f"\nMean over last {TAIL} epochs, ± SD across seeds")
    print(f"\n{'variant':<11}{'n':>2}  {'val Dice':>17}  {'val IoU':>17}  {'best-epoch':>17}")
    print("-" * 70)
    for v in VARIANTS:
        if v not in data:
            continue
        r = data[v]
        seeds = sorted(r)
        print(f"{v:<11}{len(seeds):>2}  {fmt([r[s]['dice'] for s in seeds]):>17}  "
              f"{fmt([r[s]['iou'] for s in seeds]):>17}  "
              f"{fmt([r[s]['best'] for s in seeds]):>17}")

    allnoise = [m["noise"] for v in data for m in data[v].values()]
    print(f"\nwithin-run epoch-to-epoch val-Dice SD: {st.mean(allnoise):.4f}")

    # ---------------- paired comparison ----------------
    print("\n" + "=" * 70)
    print("PAIRED COMPARISON  (same seed = identical patient split)")
    print("=" * 70)
    any_pair = False
    for a, b in (("quantum", "classical"), ("quantum", "none"), ("classical", "none")):
        if a not in data or b not in data:
            continue
        shared = sorted(set(data[a]) & set(data[b]))
        if not shared:
            continue
        any_pair = True
        diffs = [data[a][s]["dice"] - data[b][s]["dice"] for s in shared]
        print(f"\n  {a} - {b}   (n={len(shared)} paired seeds)")
        for s, d in zip(shared, diffs):
            print(f"    seed {s}: {data[a][s]['dice']:.4f} - {data[b][s]['dice']:.4f} = {d:+.4f}")
        m = st.mean(diffs)
        if len(diffs) > 1:
            sd = st.stdev(diffs)
            se = sd / len(diffs) ** 0.5
            print(f"    mean {m:+.4f} ± {sd:.4f} (SD)   SE {se:.4f}")
            if se > 0:
                t = m / se
                print(f"    t = {t:+.2f} on {len(diffs) - 1} df", end="   ")
                print("→ NOT significant" if abs(t) < 4.303 else "→ significant at p<0.05")
            consistent = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
            print(f"    sign consistent across seeds: {'YES' if consistent else 'NO'}")
        else:
            print(f"    mean {m:+.4f}  (single seed — no error estimate possible)")

    if any_pair:
        print("\n" + "-" * 70)
        print("How to read this: with n=3 the two-sided t critical value is 4.303, so")
        print("only a large, sign-consistent effect can clear it. An inconsistent sign")
        print("across seeds means the difference is noise, however large the mean looks.")
    else:
        print("\n  (no variant pairs share a seed yet — run more configurations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
