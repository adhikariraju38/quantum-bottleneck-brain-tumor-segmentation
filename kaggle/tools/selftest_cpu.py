"""CPU self-test of the whole kit on synthetic data. Must print ALL PASSED. Runs locally and in NB00.
    python3 tools/selftest_cpu.py
"""
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ["QK_NO_PRETRAINED"] = "1"          # no 528 MB VGG download in the self-test
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from qk import data, env, quantum, stats, store, train  # noqa: E402

RESULTS = []


def check(name):
    def deco(fn):
        t = time.time()
        try:
            fn()
            RESULTS.append((name, True, ""))
            print(f"PASS  {name}  ({time.time() - t:.1f}s)", flush=True)
        except Exception as e:
            RESULTS.append((name, False, str(e)))
            print(f"FAIL  {name}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
        return fn
    return deco


tmp = Path(tempfile.mkdtemp(prefix="qk_selftest_"))
P = env.init(root=str(tmp / "root"), local=str(tmp / "local"), platform="local")
data.make_synthetic(P.data / "brats", n=480, n_patients=24)
data.make_synthetic(P.data / "lgg", n=240, n_patients=12)


@check("1 torch simulator == PennyLane (outputs and gradients, 1-6 qubits)")
def _():
    try:
        import pennylane  # noqa: F401
    except ImportError:
        raise RuntimeError("pennylane not installed (env.ensure('pennylane'))")
    g = torch.Generator().manual_seed(1)
    for n, L in [(1, 1), (2, 2), (3, 1), (4, 2), (4, 8), (6, 3)]:
        x = (torch.randn(5, n, generator=g, dtype=torch.float64) * 2)
        w = torch.rand(L, n, generator=g, dtype=torch.float64) * 6.28
        x1, w1 = x.float().requires_grad_(), w.float().requires_grad_()
        x2, w2 = x.clone().requires_grad_(), w.clone().requires_grad_()
        a, b = quantum.simulate(x1, w1), quantum.pennylane_reference(x2, w2)
        coef = torch.arange(1, n + 1)
        (a * coef).sum().backward(); (b * coef).sum().backward()
        for u, v, what in ((a, b, "out"), (x1.grad, x2.grad, "dx"), (w1.grad, w2.grad, "dw")):
            err = float((u.double() - v.double()).abs().max())
            assert err < 2e-5, f"n={n} L={L} {what} max err {err}"


@check("2 16-qubit circuit runs, outputs in [-1, 1]")
def _():
    z = quantum.simulate(torch.randn(3, 16), torch.rand(4, 16))
    assert z.shape == (3, 16) and z.abs().max() <= 1 + 1e-5


@check("3 trainable circuit gets gradient; frozen (defect A2) has no parameter")
def _():
    for trainable in (True, False):
        m = train.build_model(train.make_cfg(q_trainable=trainable), pretrained=False)
        m(torch.randn(2, 3, 128, 128)).sum().backward()
        names = [n for n, p in m.named_parameters() if n.startswith("bottleneck.") and p.requires_grad]
        if trainable:
            assert names == ["bottleneck.weights"] and m.bottleneck.weights.grad.abs().sum() > 0
        else:
            assert not names and "bottleneck.weights" in dict(m.named_buffers())


@check("4 every variant x skips: output (B,1,128,128), finite; no-skip has fewer parameters")
def _():
    from qk.models import n_params
    counts = {}
    for v in ("quantum", "classical", "none"):
        for sk in (True, False):
            m = train.build_model(train.make_cfg(variant=v, skips=sk, n_qubits=8, n_layers=3), pretrained=False)
            out = m(torch.randn(2, 3, 128, 128))
            assert out.shape == (2, 1, 128, 128) and torch.isfinite(out).all()
            counts[(v, sk)] = n_params(m)
    assert counts[("quantum", False)] < counts[("quantum", True)]
    assert counts[("quantum", True)] - counts[("none", True)] == 512 * 8 + 8 + 3 * 8 + 8 * 64 + 64 + 64  # bottleneck path + wider head


@check("5 splits: fixed test set, patient split leak-free, slice split leaks val only, pairing by seed")
def _():
    pats = np.load(P.data / "brats" / "patients.npy")
    tests = set()
    for seed in (0, 1):
        for mode in ("patient", "slice"):
            s = data.make_split("brats", pats, seed, mode)
            a = data.leak_audit(pats, s)
            assert a["test_patients_in_train"] == 0
            tests.add(tuple(np.unique(pats[s["test"]])))
            if mode == "patient":
                assert a["val_patients_in_train"] == 0
            else:
                assert a["val_patients_in_train"] == a["val_patients"] > 0
            assert len(set(s["train"]) & set(s["val"])) == 0 and len(set(s["train"]) & set(s["test"])) == 0
        sp, ss = data.make_split("brats", pats, seed, "patient"), data.make_split("brats", pats, seed, "slice")
        assert set(np.r_[sp["train"], sp["val"]]) == set(np.r_[ss["train"], ss["val"]])   # identical patient pool
    assert len(tests) == 1, "test set changed between seeds or modes"
    lp = np.load(P.data / "lgg" / "patients.npy")
    folds = [set(np.unique(lp[data.make_split("lgg", lp, 0, fold=f)["test"]])) for f in range(5)]
    assert set().union(*folds) == set(np.unique(lp)) and sum(map(len, folds)) == len(np.unique(lp))


@check("6 metrics: perfect prediction = 1, empty prediction = 0, volumetric per patient")
def _():
    gs = train.gpu_set("brats", torch.device("cpu"))

    class Oracle(torch.nn.Module):
        def __init__(self, flip=False):
            super().__init__(); self.flip = flip

        def forward(self, x):
            return torch.full((x.shape[0], 1, 128, 128), -20.0) if self.flip else self._y * 40 - 20

    idx = np.arange(64)
    _, y = gs.batch(idx)
    o = Oracle(); o._y = y
    r = train.evaluate(o, gs, idx, bs=64, amp=False)
    assert abs(r["vol_dice"] - 1) < 1e-6 and abs(r["slice_dice"] - 1) < 1e-6
    r0 = train.evaluate(Oracle(True), gs, idx, bs=64, amp=False)
    assert r0["vol_dice"] == 0.0 and r0["slice_dice_tumour_only"] < 1e-3


@check("7 end-to-end: train -> pause at deadline -> resume -> done; no duplicated epochs; stats & figures")
def _():
    cfg = train.make_cfg(variant="quantum", seed=0, epochs=3, bs=16, subset=1.0)
    cfg.update(smoke=True, smoke_n=48)
    rid = train.run_id(cfg)
    r1 = train.run(cfg, deadline=time.time() + 60)        # pauses after epoch 1 (deadline too close for another)
    assert r1 == "paused", r1
    assert train.run_status(rid)["status"] == "paused"
    r2 = train.run(cfg)
    assert r2 == "done", r2
    rows = store.read_jsonl(P.runs / rid / "metrics.jsonl")
    assert [r["epoch"] for r in rows] == [0, 1, 2], [r["epoch"] for r in rows]
    s = store.read_json(P.runs / rid / "summary.json")
    assert 0 <= s["final_test"]["vol_dice"] <= 1 and s["test_per_patient_vol_dice"]
    assert train.run(cfg) == "skipped"
    m, c = train.load_final(rid)
    assert c == cfg and m(torch.randn(1, 3, 128, 128)).shape == (1, 1, 128, 128)


@check("8 stats: paired t / TOST / bootstrap agree with scipy on synthetic summaries")
def _():
    from scipy import stats as ss
    rng = np.random.default_rng(0)

    def fake(v, seed, base):
        pp = {str(p): float(np.clip(base + rng.normal(0, .05), 0, 1)) for p in range(30)}
        return {"cfg": train.make_cfg(variant=v, seed=seed), "final_test": {"vol_dice": float(np.mean(list(pp.values())))},
                "test_per_patient_vol_dice": pp}
    A = {s: fake("quantum", s, .75) for s in range(10)}
    B = {s: fake("classical", s, .75) for s in range(10)}
    r = stats.paired(A, B, "vol")
    a = [A[s]["final_test"]["vol_dice"] for s in range(10)]
    b = [B[s]["final_test"]["vol_dice"] for s in range(10)]
    assert abs(r["p_t"] - ss.ttest_rel(a, b).pvalue) < 1e-9
    assert r["tost_0.02"]["equivalent"] == (r["ci90"][0] > -0.02 and r["ci90"][1] < 0.02)
    bs = stats.hier_bootstrap(A, B, B=300)
    assert bs["ci95"][0] <= bs["mean"] <= bs["ci95"][1]


@check("9 figures render (split diagram, paired, defects with partial data)")
def _():
    from qk import figures
    figures.fig_split_diagram()
    blk = {"quantum-classical": {"vol": {"diffs": [0.01, -0.02, 0.0], "mean": -0.003, "ci95": [-0.04, 0.03],
                                         "ci90": [-0.03, 0.02], "tost_0.02": {"equivalent": False}}}}
    figures.fig_paired(blk, "test", "selftest_paired", contrasts=("quantum-classical",))
    st = stats.all_tables()
    assert "E1" in st and "E3" in st


ok = all(r[1] for r in RESULTS)
print("\n" + ("ALL PASSED" if ok else "FAILED: " + ", ".join(r[0] for r in RESULTS if not r[1])) + f"  ({len(RESULTS)} checks)")
sys.exit(0 if ok else 1)
