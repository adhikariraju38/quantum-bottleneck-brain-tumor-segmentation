#!/usr/bin/env python3
"""Generate the ablation figure for the paper from runs/*/metrics.csv."""
from __future__ import annotations

import csv
import statistics as st
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qtl.config import RUNS

OUT = Path(__file__).resolve().parents[1] / "paper" / "figures" / "fig11_ablation.pdf"

# Validated categorical palette (dataviz skill, light mode): blue / orange / aqua.
# Line style and marker duplicate the encoding so the figure survives greyscale print.
STYLE = {
    "quantum":   ("#2a78d6", "-",  "o", "Quantum"),
    "classical": ("#eb6834", "--", "s", "Classical"),
    "none":      ("#1baf7a", ":",  "^", "None"),
}
ORDER = ["quantum", "classical", "none"]
SEEDS = [0, 1, 2]


def load():
    out = {}
    for v in ORDER:
        curves = []
        for s in SEEDS:
            f = RUNS / f"{v}_seed{s}" / "metrics.csv"
            if not f.exists():
                continue
            rows = list(csv.DictReader(f.open()))
            curves.append([float(r["val_dice"]) for r in rows])
        if curves:
            n = min(len(c) for c in curves)
            out[v] = np.array([c[:n] for c in curves])
    return out


def main() -> int:
    data = load()
    if not data:
        print("no completed runs"); return 1

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8,
        "axes.linewidth": 0.6, "axes.edgecolor": "#555555",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.labelcolor": "#1a1a1a", "text.color": "#1a1a1a",
        "figure.dpi": 300,
    })
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.0, 2.75),
                                   gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.16})

    # ---------------- left: learning curves, mean with min-max band ----------
    for v in ORDER:
        if v not in data:
            continue
        c, ls, mk, lbl = STYLE[v]
        arr = data[v]
        ep = np.arange(1, arr.shape[1] + 1)
        mean = arr.mean(axis=0)
        axL.fill_between(ep, arr.min(axis=0), arr.max(axis=0), color=c, alpha=0.13, lw=0)
        axL.plot(ep, mean, color=c, ls=ls, lw=1.6, marker=mk, ms=3.2,
                 markevery=3, markeredgewidth=0, label=lbl)
        axL.annotate(lbl, xy=(ep[-1], mean[-1]), xytext=(4, 0),
                     textcoords="offset points", color=c, fontsize=7.5,
                     va="center", fontweight="bold")

    axL.set_xlabel("Epoch"); axL.set_ylabel("Validation Dice")
    axL.set_title("(a) Mean of 3 seeds; band = min–max", fontsize=8, pad=6, loc="left")
    axL.grid(True, lw=0.4, color="#dddddd", alpha=0.9)
    axL.set_axisbelow(True)
    n_ep = data[ORDER[0]].shape[1]
    axL.set_xlim(0.5, n_ep + 3.2)
    axL.set_xticks(range(0, n_ep + 1, 3))
    for sp in ("top", "right"):
        axL.spines[sp].set_visible(False)

    # ---------------- right: paired per-seed differences --------------------
    contrasts = [("quantum", "classical"), ("quantum", "none"), ("classical", "none")]
    labels, ypos = [], []
    for i, (a, b) in enumerate(contrasts):
        if a not in data or b not in data:
            continue
        y = len(contrasts) - 1 - i
        diffs = [data[a][s][-5:].mean() - data[b][s][-5:].mean() for s in range(3)]
        m = st.mean(diffs)
        axR.plot([min(diffs), max(diffs)], [y, y], color="#bbbbbb", lw=1.0, zorder=1)
        for s, d in enumerate(diffs):
            axR.plot(d, y, marker="o", ms=5.0, color=STYLE[a][0],
                     markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        axR.plot(m, y, marker="D", ms=6.5, color="#1a1a1a",
                 markeredgecolor="white", markeredgewidth=0.9, zorder=4)
        axR.annotate(f"{m:+.4f}", xy=(m, y), xytext=(0, -14), textcoords="offset points",
                     ha="center", fontsize=7, fontweight="bold")
        axR.annotate(f"{STYLE[a][3]} − {STYLE[b][3]}", xy=(0.02, y + 0.30),
                     xycoords=("axes fraction", "data"), fontsize=7.5,
                     color="#333333", ha="left", va="bottom")
        ypos.append(y)

    axR.axvline(0, color="#1a1a1a", lw=1.0, zorder=2)
    axR.set_yticks([]); axR.set_ylim(-0.75, len(contrasts) - 0.25)
    axR.set_xlabel("Paired difference in validation Dice")
    axR.set_title("(b) Paired per-seed differences", fontsize=8, pad=6, loc="left")
    axR.grid(True, axis="x", lw=0.4, color="#dddddd", alpha=0.9)
    axR.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        axR.spines[sp].set_visible(False)
    axR.tick_params(axis="y", length=0)
    lim = max(abs(x) for x in axR.get_xlim()) * 1.05
    axR.set_xlim(-lim, lim)
    axR.annotate("← favours second", xy=(-lim * 0.95, -0.68), fontsize=6.5,
                 color="#888888", ha="left", va="bottom")
    axR.annotate("favours first →", xy=(lim * 0.95, -0.68), fontsize=6.5,
                 color="#888888", ha="right", va="bottom")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
