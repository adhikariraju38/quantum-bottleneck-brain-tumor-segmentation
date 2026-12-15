"""Statistics for the revision, computed from runs/*/summary.json (CPU, minutes).

Primary metric: final-epoch per-patient volumetric Dice on the held-out test patients ("vol"). The unit of
replication for every paired test is the SEED (BraTS) or the (fold, seed) pair (LGG): variants that share it share
the identical patient split and evaluation set, so split difficulty cancels.

Pre-specified (written here before any revision run finished):
  * equivalence margin DELTA = 0.02 Dice (about the within-run epoch-to-epoch SD of 0.018 measured in the submitted
    runs; an effect smaller than that could not change any ranking the paper discusses). TOST at alpha = 0.05,
    i.e. equivalence if the 90 % CI of the paired mean difference lies inside (-DELTA, +DELTA). Also reported at 0.01.
  * 95 % CIs: paired t over seeds, and a hierarchical bootstrap (resample seeds, then test patients, with the same
    patient draw for both arms) that also carries patient-level uncertainty.
"""
from __future__ import annotations

import numpy as np

from . import env, store, train

DELTA = 0.02
METRICS = {
    "vol": lambda s: s["final_test"]["vol_dice"],                     # primary
    "test_slice": lambda s: s["final_test"]["slice_dice"],
    "test_slice_tail5": lambda s: s["tail5"]["test_slice_dice"],
    "val_slice": lambda s: s["final_val"]["slice_dice"],              # what a train/val-only study would report
    "val_slice_tail5": lambda s: s["tail5"]["val_slice_dice"],        # = the submitted paper's metric
    "val_legacy": lambda s: s["final_val"]["legacy_dice"],            # the initial implementation's metric
    "lgg_zeroshot_vol": lambda s: s["external_lgg"]["vol_dice"] if "external_lgg" in s else np.nan,
}


def load(prefix=""):
    out = {}
    for f in sorted(env.P.runs.glob("*/summary.json")):
        rid = f.parent.name
        if rid.startswith("SMOKE_") or not rid.startswith(prefix):
            continue
        s = store.read_json(f)
        if s:
            out[rid] = s
    return out


def _match(cfg, **want):
    return all(cfg.get(k) == v for k, v in want.items())


def select(runs, **want):
    """{unit: summary} for runs whose cfg matches; unit = seed (BraTS) or (fold, seed) (LGG)."""
    out = {}
    for s in runs.values():
        c = s["cfg"]
        if _match(c, **want) and c["epochs"] == train.make_cfg(c["dataset"])["epochs"]:
            out[(c["fold"], c["seed"]) if c["dataset"] == "lgg" else c["seed"]] = s
    return out


def tcrit(df, q=0.975):
    from scipy import stats
    return float(stats.t.ppf(q, df))


def describe(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if len(v) == 0:
        return {"n": 0}
    sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
    return {"n": len(v), "mean": float(v.mean()), "sd": sd, "values": v.tolist()}


def paired(a, b, metric="vol", delta=DELTA):
    """Paired comparison of two {unit: summary} dicts on their shared units."""
    from scipy import stats
    units = sorted(set(a) & set(b), key=str)
    f = METRICS[metric]
    d = np.array([f(a[u]) - f(b[u]) for u in units], float)
    d = d[np.isfinite(d)]
    n = len(d)
    res = {"metric": metric, "n": n, "units": [str(u) for u in units], "diffs": d.tolist()}
    if n < 2:
        return res
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    t95, t90 = tcrit(n - 1), tcrit(n - 1, 0.95)
    res.update(mean=m, sd=sd, se=se, ci95=[m - t95 * se, m + t95 * se], ci90=[m - t90 * se, m + t90 * se],
               t=m / se if se > 0 else float("nan"),
               p_t=float(2 * stats.t.sf(abs(m / se), n - 1)) if se > 0 else float("nan"),
               sign_consistent=bool((d > 0).all() or (d < 0).all()),
               n_positive=int((d > 0).sum()))
    try:
        res["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue)
    except ValueError:
        res["p_wilcoxon"] = float("nan")
    for dl in sorted({delta, 0.01}):
        p_lo = float(stats.t.sf((m + dl) / se, n - 1))      # H0: diff <= -dl
        p_hi = float(stats.t.cdf((m - dl) / se, n - 1))     # H0: diff >= +dl
        res[f"tost_{dl:g}"] = {"p": max(p_lo, p_hi), "equivalent": bool(max(p_lo, p_hi) < 0.05)}
    # smallest margin for which equivalence would be declared (= max |90% CI bound|)
    res["equivalence_bound"] = float(max(abs(res["ci90"][0]), abs(res["ci90"][1])))
    # minimum detectable effect at 80 % power, two-sided alpha 0.05, given the observed SD
    res["mde80"] = float((t95 + tcrit(n - 1, 0.80)) * se)
    return res


def hier_bootstrap(a, b, B=5000, seed=0, key="test_per_patient_vol_dice"):
    """Mean paired difference with seeds AND patients resampled (same patients for both arms). 95 % percentile CI."""
    units = sorted(set(a) & set(b), key=str)
    if len(units) < 2:
        return {}
    pa = [a[u][key] for u in units]
    pb = [b[u][key] for u in units]
    pids = [sorted(set(x) & set(y)) for x, y in zip(pa, pb)]
    D = [np.array([pa[i][p] - pb[i][p] for p in pids[i]]) for i in range(len(units))]
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for k in range(B):
        us = rng.integers(0, len(units), len(units))
        out[k] = np.mean([D[u][rng.integers(0, len(D[u]), len(D[u]))].mean() for u in us])
    return {"mean": float(np.mean([d.mean() for d in D])), "ci95": [float(np.quantile(out, .025)), float(np.quantile(out, .975))],
            "B": B, "n_units": len(units), "n_patients": int(np.mean([len(x) for x in pids]))}


def per_patient_paired(a, b, unit, key="test_per_patient_vol_dice"):
    """Paired per-patient differences within ONE unit (for the paired ablation plot)."""
    x, y = a[unit][key], b[unit][key]
    ps = sorted(set(x) & set(y), key=int)
    return np.array([x[p] for p in ps]), np.array([y[p] for p in ps])


# -------------------------------------------------------------------------------------------- experiment tables
def e1(runs):
    V = {v: select(runs, dataset="brats", variant=v, n_qubits=4 if v != "none" else 0,
                   n_layers=2 if v == "quantum" else 0, skips=True, split="patient", q_trainable=True) for v in ("quantum", "classical", "none")}
    out = {"variants": {v: {m: describe([METRICS[m](s) for s in V[v].values()]) for m in METRICS} for v in V}}
    for a, b in (("quantum", "classical"), ("quantum", "none"), ("classical", "none")):
        out[f"{a}-{b}"] = {m: paired(V[a], V[b], m) for m in ("vol", "test_slice", "val_slice_tail5", "lgg_zeroshot_vol")}
        out[f"{a}-{b}"]["bootstrap_vol"] = hier_bootstrap(V[a], V[b])
    return out


E3_CELLS = [  # (label, split, q_trainable, skips) in the order the waterfall walks: all defects -> all fixed
    ("Initial: A1+A2+A3", "slice", False, False),
    ("Fix A1 (patient split)", "patient", False, False),
    ("Fix A1+A2 (trainable circuit)", "patient", True, False),
    ("Fix A1+A2+A3 (skips) = corrected", "patient", True, True),
]


def e3(runs):
    cells = {}
    for split in ("slice", "patient"):
        for tr in (False, True):
            for sk in (False, True):
                sel = select(runs, dataset="brats", variant="quantum", n_qubits=4, n_layers=2, split=split, q_trainable=tr, skips=sk)
                cells[f"{split}|{'train' if tr else 'fixed'}|{'skip' if sk else 'noskip'}"] = {
                    "units": sorted(sel), **{m: describe([METRICS[m](s) for s in sel.values()]) for m in METRICS},
                    "leak_gap_val_minus_test": describe([s["final_val"]["slice_dice"] - s["final_test"]["slice_dice"]
                                                         for s in sel.values()])}
    effects = {}
    for m in ("vol", "val_slice", "test_slice"):
        effects[m] = factorial_effects(runs, m)
    steps = []
    prev = None
    for label, split, tr, sk in E3_CELLS:
        sel = select(runs, dataset="brats", variant="quantum", n_qubits=4, n_layers=2, split=split, q_trainable=tr, skips=sk)
        row = {"label": label, "vol": describe([METRICS["vol"](s) for s in sel.values()]),
               "val_slice": describe([METRICS["val_slice"](s) for s in sel.values()])}
        if prev is not None:
            row["step_vs_previous"] = {m: paired(sel, prev, m) for m in ("vol", "val_slice")}
        steps.append(row)
        prev = sel
    return {"cells": cells, "effects": effects, "waterfall": steps}


def factorial_effects(runs, metric="vol"):
    """OLS on seed-level values: y = mu + seed + A1 + A2 + A3 + all interactions, factors coded -1 (defect) / +1 (fixed).
    Effects are reported as the change from defect to fixed (2 x coefficient), with 95 % CIs."""
    rows = []
    for s in runs.values():
        c = s["cfg"]
        if not _match(c, dataset="brats", variant="quantum", n_qubits=4, n_layers=2) or c["seed"] not in range(5):
            continue
        if c["epochs"] != train.PROTOCOL["epochs"]:
            continue
        y = METRICS[metric](s)
        a1, a2, a3 = (1 if c["split"] == "patient" else -1), (1 if c["q_trainable"] else -1), (1 if c["skips"] else -1)
        rows.append((c["seed"], a1, a2, a3, y))
    if len(rows) < 10:
        return {"n": len(rows)}
    seeds = sorted({r[0] for r in rows})
    X, Y = [], []
    names = ["A1 split", "A2 circuit", "A3 skips", "A1xA2", "A1xA3", "A2xA3", "A1xA2xA3"]
    for sd, a1, a2, a3, y in rows:
        X.append([1, a1, a2, a3, a1 * a2, a1 * a3, a2 * a3, a1 * a2 * a3] + [1.0 if sd == k else 0.0 for k in seeds[1:]])
        Y.append(y)
    X, Y = np.array(X, float), np.array(Y, float)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    dof = len(Y) - X.shape[1]
    s2 = float(resid @ resid / dof) if dof > 0 else float("nan")
    cov = s2 * np.linalg.pinv(X.T @ X)
    t = tcrit(dof) if dof > 0 else float("nan")
    out = {"n": len(rows), "dof": dof}
    for i, nm in enumerate(names, start=1):
        e, se = 2 * beta[i], 2 * np.sqrt(cov[i, i])
        out[nm] = {"effect": float(e), "ci95": [float(e - t * se), float(e + t * se)]}
    return out


def e2(runs):
    out = {}
    cls = {w: select(runs, dataset="brats", variant="classical", n_qubits=w, skips=True, split="patient") for w in (4, 8, 12)}
    for (q, L) in ((4, 2), (4, 8), (8, 4), (12, 4)):
        qs = select(runs, dataset="brats", variant="quantum", n_qubits=q, n_layers=L, q_trainable=True, skips=True,
                    split="patient")
        key = f"q{q}l{L}"
        out[key] = {"vol": describe([METRICS["vol"](s) for s in qs.values()]),
                    f"minus_classical{q}": paired(qs, cls[q], "vol"),
                    "params_bottleneck_path": next(iter(qs.values()))["params_bottleneck_path"] if qs else None}
    out["classical"] = {w: describe([METRICS["vol"](s) for s in cls[w].values()]) for w in cls}
    return out


def e4(runs):
    V = {v: select(runs, dataset="lgg", variant=v) for v in ("quantum", "classical", "none")}
    out = {"variants": {v: {"vol": describe([METRICS["vol"](s) for s in V[v].values()]),
                            "test_slice": describe([METRICS["test_slice"](s) for s in V[v].values()])} for v in V}}
    for a, b in (("quantum", "classical"), ("quantum", "none"), ("classical", "none")):
        out[f"{a}-{b}"] = {"vol": paired(V[a], V[b], "vol"), "bootstrap_vol": hier_bootstrap(V[a], V[b])}
    return out


def e5(runs):
    V = {v: select(runs, dataset="brats", variant=v, n_qubits=4 if v != "none" else 0,
                   n_layers=2 if v == "quantum" else 0, skips=False, split="patient", q_trainable=True) for v in ("quantum", "classical", "none")}
    out = {"variants": {v: describe([METRICS["vol"](s) for s in V[v].values()]) for v in V}}
    for a, b in (("quantum", "classical"), ("quantum", "none"), ("classical", "none")):
        out[f"{a}-{b}"] = paired(V[a], V[b], "vol")
    return out


def all_tables():
    runs = load()
    res = {"n_runs": len(runs), "delta": DELTA}
    for name, fn in (("E1", e1), ("E2", e2), ("E3", e3), ("E4", e4), ("E5", e5)):
        try:
            res[name] = fn(runs)
        except Exception as e:                           # partial results are fine; say what is missing
            res[name] = {"error": f"{type(e).__name__}: {e}"}
    return res
