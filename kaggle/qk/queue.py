"""Experiment plans for the IJCDS revision (paper #1571351673). Each plan answers named reviewer requests; see
docs/10-ijcds-revision-plan.md. A run's id is derived from its config, so a config that appears in several plans
(e.g. quantum seed 0 in E1 and in the E3 factorial) is trained ONCE and shared.

Two GPUs: each process takes runs with index % n == i (part "i/n"). Across machines, a run whose status.json says
'running' with a heartbeat younger than STALE_S is skipped.

  E1_seeds    R1.2, R2 "seeds"/"uncertainty": quantum / classical / none x 10 seeds, test set of unseen patients,
              paired differences, 95 % CIs, TOST equivalence test.                               30 runs
  E3_defects  R1.5, R2 "separate effects of each correction": 2 x 2 x 2 factorial over the three audited
              defects (slice split, frozen random circuit, no skips) x 5 seeds.               40 (5 shared with E1)
  E2_scale    R1.3: larger circuits (4q8L, 8q4L, 12q4L) against width-matched classical controls (8, 12) x 5 seeds.
                                                                                                25 runs
  E4_lgg      R2 "additional cohorts": the E1 ablation replicated on TCGA-LGG with 5-fold patient-level CV x 2 seeds
              (E1 models are also tested zero-shot on all LGG patients at the end of every BraTS run).  30 small runs
  E5_noskip   (optional) does the bottleneck matter when there are NO skips? quantum / classical / none, no-skip
              decoder, patient split x 5 seeds.                                               15 (5 shared with E3)
"""
from __future__ import annotations

import time

from . import env, store, train

STALE_S = 30 * 60
SEEDS10 = list(range(10))
SEEDS5 = list(range(5))


def _c(**kw):
    return train.make_cfg(**kw)


def plan(name):
    if name == "E1_seeds":
        return [_c(variant=v, seed=s) for s in SEEDS10 for v in ("quantum", "classical", "none")]
    if name == "E3_defects":
        out = []
        for s in SEEDS5:
            for split in ("slice", "patient"):
                for trainable in (False, True):
                    for skips in (False, True):
                        out.append(_c(variant="quantum", split=split, q_trainable=trainable, skips=skips, seed=s))
        return out
    if name == "E2_scale":
        out = []
        for s in SEEDS5:
            out += [_c(variant="quantum", n_qubits=4, n_layers=8, seed=s),
                    _c(variant="quantum", n_qubits=8, n_layers=4, seed=s),
                    _c(variant="classical", n_qubits=8, seed=s),
                    _c(variant="quantum", n_qubits=12, n_layers=4, seed=s),
                    _c(variant="classical", n_qubits=12, seed=s)]
        return out
    if name == "E4_lgg":
        return [_c(dataset="lgg", variant=v, fold=f, seed=s) for s in (0, 1) for f in range(5)
                for v in ("quantum", "classical", "none")]
    if name == "E5_noskip":
        return [_c(variant=v, skips=False, seed=s) for s in SEEDS5 for v in ("quantum", "classical", "none")]
    if name == "ALL":
        seen, out = set(), []
        for p in ORDER:
            for c in plan(p):
                if train.run_id(c) not in seen:
                    seen.add(train.run_id(c)); out.append(c)
        return out
    raise KeyError(f"unknown plan {name}; plans: {PLANS}")


ORDER = ["E1_seeds", "E3_defects", "E2_scale", "E4_lgg", "E5_noskip"]
PLANS = ORDER + ["ALL"]


def _smoke(c):
    return dict(c, epochs=2, smoke=True)


def table(name, smoke=False):
    rows = []
    for c in plan(name):
        c = _smoke(c) if smoke else c
        rid = train.run_id(c)
        st = train.run_status(rid)
        rows.append({"run_id": rid, "status": st.get("status", "pending"), "epoch": st.get("epoch", 0),
                     "epochs": c["epochs"], "test_vol_dice": st.get("test_vol_dice"),
                     "sec_per_epoch": st.get("sec_per_epoch")})
    return rows


def claimable(rid):
    st = train.run_status(rid)
    if st.get("status") == "done":
        return False
    if st.get("status") == "running" and time.time() - st.get("heartbeat", 0) < STALE_S:
        return False                       # another machine / GPU is on it
    return True


def run_plan(name, part=(0, 1), deadline=None, smoke=False, max_runs=None, device=None):
    """Train every unfinished run of the plan in this process's part. Smoke: 2 epochs on a few hundred slices."""
    cfgs = plan(name)
    if smoke:
        cfgs = [_smoke(c) for c in cfgs[:4]]
    mine = [c for i, c in enumerate(cfgs) if i % part[1] == part[0]]
    print(f"[queue] {name} part {part[0]}/{part[1]}: {len(mine)} of {len(cfgs)} runs", flush=True)
    done = 0
    for c in mine:
        rid = train.run_id(c)
        if env.P.sync:                                        # see other machines' progress before claiming
            try:
                from . import sync
                sync.pull_paths([f"runs/{rid}/status.json"])
            except Exception:
                pass
        if not claimable(rid):
            continue
        if deadline and time.time() > deadline - 15 * 60:
            print("[queue] less than 15 min to the session deadline: stopping", flush=True)
            break
        try:
            r = train.run(c, deadline=deadline, device=device)
        except RuntimeError as e:
            if "run in use" in str(e):
                print(f"[queue] {rid}: {e}")
                continue
            raise
        if r == "paused":
            break
        if r == "done":
            done += 1
            if max_runs and done >= max_runs:
                break
    if env.P.sync:
        from . import sync
        sync.maybe_push(f"{name} part {part[0]}/{part[1]}")
    return done
