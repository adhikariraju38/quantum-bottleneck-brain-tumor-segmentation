"""Publication figures for the revision (300 dpi PNG + vector PDF in results/FIGURES/).

Palette = the one used for the submitted Figure 11 (validated with the dataviz skill's checker: blue / orange /
aqua, light mode). Aqua is under 3:1 contrast on white, so every variant ALSO has its own marker and a direct
label, never colour alone.

  fig_split_diagram    R2 "split diagrams"            no data needed beyond the split audit
  fig_defects          R1.5 / R2 "Dice before and after each defect fix" (waterfall + factorial effects)
  fig_paired           R1.2 / R2 "paired ablation plots" (per-seed paired differences, 95 % CI, TOST band)
  fig_scale            R1.3 larger circuits vs width-matched classical controls
  fig_examples         R1.5 / R2 segmentation examples of quantum / classical / none + representative failures (GPU/CPU)
"""
from __future__ import annotations

import numpy as np

from . import env

COL = {"quantum": "#2a78d6", "classical": "#eb6834", "none": "#1baf7a"}
MARK = {"quantum": "o", "classical": "s", "none": "^"}
NAME = {"quantum": "Quantum", "classical": "Classical", "none": "No bottleneck"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#555555",
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "figure.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    return plt


COLW, TEXTW = 3.30, 6.85      # inches: IJCDS column width 3.338 in, text width 6.925 in (US Letter template)
FS = 7.5                       # smallest text in any figure, at printed size


def _out(fig, name):
    """Saved at exactly the figure size (no tight bbox), so the manuscript can include it at natural size and the
    text prints at the size set here."""
    d = env.P.results / "FIGURES"
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(d / f"{name}.{ext}", dpi=300)
    print(f"[fig] {d / name}.pdf/.png")
    return d / f"{name}.pdf"


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------------ split diagram
def fig_split_diagram(n_patients=369, n_test=74, pool_val_frac=0.15):
    """Schematic of the two partitions (to scale by patient count), drawn at column width."""
    plt = _style()
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(2, 1, figsize=(COLW, 2.05), layout="constrained")
    n_pool = n_patients - n_test
    n_val = round(n_pool * pool_val_frac)
    for ax, mode in zip(axes, ("patient", "slice")):
        ax.set_xlim(0, n_patients); ax.set_ylim(0, 1); ax.axis("off")
        if mode == "patient":
            segs = [(0, n_pool - n_val, "#cfe0f5", f"Train: {n_pool - n_val} patients"),
                    (n_pool - n_val, n_val, "#f7d4c2", f"Val\n{n_val}"),
                    (n_pool, n_test, "#d9d9d9", f"Test\n{n_test} patients")]
            title = "(a) Patient-level split (corrected)"
        else:
            segs = [(0, n_pool, "#cfe0f5", f"Train + val: slices of the\nsame {n_pool} patients, 85/15"),
                    (n_pool, n_test, "#d9d9d9", f"Test\n{n_test} patients")]
            title = "(b) Slice-level split (defect A1)"
        for x0, w, c, lab in segs:
            ax.add_patch(Rectangle((x0, 0.12), w, 0.56, facecolor=c, edgecolor="white", lw=1.5))
            ax.text(x0 + w / 2, 0.42, lab, ha="center", va="center", fontsize=FS, color=INK, linespacing=1.05)
        if mode == "slice":
            rng = np.random.default_rng(0)
            ax.vlines(rng.uniform(2, n_pool - 2, 60), 0.13, 0.22, color="#eb6834", lw=0.6)
        ax.text(0, 0.88, title, fontsize=8, ha="left", va="center", color=INK)
    fig.text(0.01, 0.005, "Orange ticks (schematic): validation slices taken from training patients.", fontsize=FS,
             color=INK2, ha="left", va="bottom")
    return _out(fig, "fig_split_diagram")


# ------------------------------------------------------------------------------------------------ defects (E3)
def fig_defects(e3):
    """(a) waterfall from all three defects to all fixed: test (unseen patients) vs val (what would be reported);
    (b) factorial main effects and interactions on test volumetric Dice with 95 % CIs."""
    plt = _style()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(TEXTW, 3.0), gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained")
    steps = e3["waterfall"]
    labels = ["All three\ndefects", "Fix A1\n(patient split)", "+ Fix A2\n(trainable circuit)", "+ Fix A3\n(skips)"]
    for j, (key, col, mk, lab) in enumerate((("val_slice", "#eb6834", "s", "Validation Dice (reported)"),
                                             ("vol", "#2a78d6", "o", "Test Dice, unseen patients"))):
        means = [s[key].get("mean", np.nan) for s in steps]
        off = (j - 0.5) * 0.18
        for i, s in enumerate(steps):
            v = s[key].get("values", [])
            axL.scatter(np.full(len(v), i + off), v, s=9, color=col, alpha=0.35, lw=0, marker=mk)
        axL.plot(np.arange(4) + off, means, color=col, lw=1.6, marker=mk, ms=5, mec="white", mew=0.8, label=lab)
        for i, m in enumerate(means):
            if np.isfinite(m):   # test Dice sits above validation Dice at every step: label test above, val below
                axL.annotate(f"{m:.3f}", (i + off, m), xytext=(0, 8 if j else -9), textcoords="offset points",
                             fontsize=FS, color=INK, ha="center", va="center",
                             bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    axL.set_xticks(range(4)); axL.set_xticklabels(labels, fontsize=FS); axL.set_xlim(-0.45, 3.45)
    lo_y = min(min(s[k].get("values", [1]) or [1]) for s in steps for k in ("vol", "val_slice"))
    axL.set_ylim(max(0.0, lo_y - 0.06), 0.95)
    axL.set_ylabel("Dice"); _grid(axL)
    axL.set_title("(a) Dice before and after each correction", fontsize=8, loc="left")
    axL.legend(fontsize=FS, loc="upper left")
    # (b) effect of fixing each defect, on test Dice (unseen patients) and on validation Dice (what would be reported)
    names = ["A1 split", "A2 circuit", "A3 skips", "A1xA2", "A1xA3", "A2xA3", "A1xA2xA3"]
    y = np.arange(len(names))[::-1]
    n_runs = 0
    for key, col, mk, dy, lab in (("vol", "#2a78d6", "o", 0.14, "Test Dice"),
                                  ("val_slice", "#eb6834", "s", -0.14, "Validation Dice")):
        eff = e3["effects"].get(key, {})
        n_runs = max(n_runs, eff.get("n", 0))
        first = True
        for yi, n in zip(y, names):
            if n not in eff:
                continue
            e, (lo, hi) = eff[n]["effect"], eff[n]["ci95"]
            main = "x" not in n
            axR.plot([lo, hi], [yi + dy, yi + dy], color=col, lw=1.1)
            axR.plot(e, yi + dy, mk, color=col if main else "white", mec=col, ms=4.5, label=lab if first else None)
            first = False
    axR.axvline(0, color=INK2, lw=0.6, ls="--")
    axR.set_yticks(y); axR.set_yticklabels([n.replace("x", " x ") for n in names], fontsize=FS)
    axR.set_xlabel("Effect of fixing the defect (Dice)"); _grid(axR, "x")
    axR.legend(fontsize=FS, loc="lower right")
    axR.set_title(f"(b) Factorial effects, 95 % CI (n = {n_runs} runs)", fontsize=8, loc="left")
    fig.tight_layout()
    return _out(fig, "fig_defects")


# ------------------------------------------------------------------------------------------------ paired (E1/E4)
def fig_paired(block, title, name, delta=0.02, contrasts=("quantum-classical", "quantum-none", "classical-none")):
    """One row per contrast: per-unit paired differences (dots), mean with 95 % CI (bar) and the 90 % CI used by
    TOST (thick bar), against the +/- delta equivalence band. Drawn at column width; the numbers sit in the row
    labels so nothing extends past the figure."""
    plt = _style()
    fig, ax = plt.subplots(figsize=(COLW, 0.75 + 0.72 * len(contrasts)), layout="constrained")
    ax.axvspan(-delta, delta, color="#f0f0f0", lw=0)
    ax.axvline(0, color=INK2, lw=0.6, ls="--")
    labels = []
    for k, c in enumerate(contrasts):
        r = block[c]["vol"] if "vol" in block[c] else block[c]
        yi = len(contrasts) - 1 - k
        d = np.asarray(r.get("diffs", []))
        jit = np.random.default_rng(k).uniform(-0.12, 0.12, len(d))
        a = c.split("-")[0]
        ax.scatter(d, yi + 0.24 + jit * 0.5, s=10, color=COL[a], marker=MARK[a], alpha=0.75, lw=0)
        lab = c.replace("-", " − ").title()
        if "ci95" in r:
            ax.plot(r["ci95"], [yi, yi], color=INK, lw=0.9)
            ax.plot(r["ci90"], [yi, yi], color=INK, lw=2.6, solid_capstyle="butt")
            ax.plot(r["mean"], yi, "o", color="white", mec=INK, ms=4.5, mew=1)
            eq = r.get(f"tost_{delta:g}", {}).get("equivalent")
            lab += f"\n{r['mean']:+.4f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]" + ("\nequivalent" if eq else "")
        labels.append(lab.replace("-0.", "−0."))
    ax.set_yticks(range(len(contrasts))[::-1])
    ax.set_yticklabels(labels, fontsize=FS, linespacing=1.1)
    ax.tick_params(axis="x", labelsize=FS)
    ax.set_xlabel("Paired difference in test volumetric Dice", fontsize=8); _grid(ax, "x")
    ax.set_title(title, fontsize=8, loc="left")
    return _out(fig, name)


def fig_patient_scatter(V_a, V_b, unit, a="quantum", b="classical", name="fig_patient_scatter"):
    """Per-patient volumetric Dice, quantum vs classical, one seed: points on the diagonal = no difference."""
    from .stats import per_patient_paired
    plt = _style()
    x, y = per_patient_paired(V_b, V_a, unit)
    fig, ax = plt.subplots(figsize=(2.7, 2.7), layout="constrained")
    ax.tick_params(labelsize=FS)
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls="--")
    ax.scatter(x, y, s=10, color=COL[a], marker=MARK[a], alpha=0.8, lw=0)
    ax.set_xlabel(f"{NAME[b]} bottleneck: patient Dice"); ax.set_ylabel(f"{NAME[a]} bottleneck: patient Dice")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); _grid(ax, "both")
    ax.set_title(f"Seed {unit}: {len(x)} test patients", fontsize=8, loc="left")
    return _out(fig, name)


# ------------------------------------------------------------------------------------------------ scale (E2)
def fig_scale(e2):
    plt = _style()
    keys = [k for k in ("q4l2", "q4l8", "q8l4", "q12l4") if k in e2 and e2[k]["vol"].get("n")]
    fig, ax = plt.subplots(figsize=(COLW, 2.45), layout="constrained")
    ax.tick_params(labelsize=FS)
    for i, k in enumerate(keys):
        q = int(k[1:].split("l")[0])
        r = e2[k][f"minus_classical{q}"]
        d = np.asarray(r.get("diffs", []))
        ax.scatter(np.full(len(d), i) + np.random.default_rng(i).uniform(-0.08, 0.08, len(d)), d, s=10,
                   color=COL["quantum"], alpha=0.6, lw=0)
        if "ci95" in r:
            ax.plot([i, i], r["ci95"], color=INK, lw=1)
            ax.plot(i, r["mean"], "o", color="white", mec=INK, ms=4.5)
    ax.axhline(0, color=INK2, lw=0.6, ls="--")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{k[1:].split('l')[0]} qubits\n{k.split('l')[1]} layers" for k in keys], fontsize=FS)
    ax.set_ylabel("Quantum − width-matched classical\n(test volumetric Dice)"); _grid(ax)
    ax.set_title("Larger circuits, paired by seed (95 % CI)", fontsize=8, loc="left")
    return _out(fig, "fig_scale")


# ------------------------------------------------------------------------------------------------ examples
def pick_examples(summary, n_typical=3, n_fail=2):
    """Test slices for the figure from one run's test_slices.npz: typical = the largest-tumour slice of patients
    near the median patient Dice; failures = the largest-tumour slice of the worst patients."""
    from . import store
    pp = summary["test_per_patient_vol_dice"]
    order = sorted(pp, key=lambda p: pp[p])
    med = len(order) // 2
    typical = order[max(0, med - n_typical // 2): med - n_typical // 2 + n_typical]
    worst = order[:n_fail]
    z = np.load(env.P.runs / summary["run_id"] / "test_slices.npz")
    import numpy as _np
    out = []
    from . import data
    pats = _np.asarray(data.load_cache("brats")["patients"])
    for kind, plist in (("typical", typical), ("failure", worst)):
        for p in plist:
            sel = _np.nonzero(pats[z["idx"]] == int(p))[0]
            j = sel[_np.argmax(z["gt_px"][sel])]
            out.append({"kind": kind, "patient": int(p), "patient_dice": pp[p], "idx": int(z["idx"][j])})
    return out


def fig_examples(models, examples, cache_name="brats", name="fig_examples"):
    """models: {variant: model} (same seed); examples: from pick_examples. Columns: FLAIR, ground truth, then each
    variant's prediction (outline of the truth in white for reference), per-slice Dice in the corner."""
    import torch
    from . import data
    plt = _style()
    c = data.load_cache(cache_name)
    variants = [v for v in ("quantum", "classical", "none") if v in models]
    ncol = 2 + len(variants)
    fig, axes = plt.subplots(len(examples), ncol, figsize=(TEXTW, TEXTW / ncol * len(examples) * 1.02 + 0.25))
    axes = np.atleast_2d(axes)
    for r, ex in enumerate(examples):
        img = np.asarray(c["images"][ex["idx"]], np.float32) / 255
        gt = np.asarray(c["masks"][ex["idx"]]) > 127
        x = torch.from_numpy(img.transpose(2, 0, 1))[None]
        axes[r, 0].imshow(img[..., 0], cmap="gray")
        axes[r, 1].imshow(img[..., 0], cmap="gray"); axes[r, 1].imshow(np.ma.masked_where(~gt, gt), cmap="autumn", alpha=0.55)
        for k, v in enumerate(variants):
            m = models[v]
            dev = next(m.parameters()).device
            with torch.no_grad():
                pr = (torch.sigmoid(m(x.to(dev)))[0, 0].cpu().numpy() > 0.5)
            dice = (2 * (pr & gt).sum() + 1e-6) / (pr.sum() + gt.sum() + 1e-6)
            ax = axes[r, 2 + k]
            ax.imshow(img[..., 0], cmap="gray")
            ax.imshow(np.ma.masked_where(~pr, pr), cmap="winter", alpha=0.55)
            ax.contour(gt, levels=[0.5], colors="white", linewidths=0.5)
            ax.text(3, 14, f"{dice:.2f}", color="white", fontsize=FS, fontweight="bold")
        axes[r, 0].set_ylabel(f"{'Typical' if ex['kind'] == 'typical' else 'Failure'}\npt {ex['patient']} "
                              f"({ex['patient_dice']:.2f})", fontsize=FS)
    for k, t in enumerate(["FLAIR", "Ground truth"] + [NAME[v] for v in variants]):
        axes[0, k].set_title(t, fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(pad=0.3)
    return _out(fig, name)
