"""Resumable training of one configuration.

Protocol = the corrected implementation of the submitted paper (src/qtl, Table I "Corrected" column):
VGG16 ImageNet encoder FROZEN, BCE + soft Dice (0.5/0.5), Adam 1e-4, batch 32, grad-clip 1.0, flip/rot90
augmentation, 15 epochs, no early stopping, no best-epoch selection. Changes for the revision, all reviewer-driven:
  * a fixed held-out TEST set of unseen patients (20 %) in addition to val, evaluated every epoch;
  * the primary metric is per-patient volumetric Dice on that test set (TP/FP/FN summed over a patient's slices;
    no empty-slice artefact), averaged over patients; slice-mean Dice (the submitted paper's metric) and the
    initial implementation's metric (soft, batch-pooled over 8 slices, smooth = 1) are recorded alongside;
  * all training-pool patients (subset 1.0) instead of 50 %, mixed precision on the T4 (the circuit runs in fp32).

Files per run (small state, synced): runs/<id>/{config.json, status.json, sessions.json, metrics.jsonl,
summary.json, test_slices.npz}. Weights (HF model repo): runs/<id>/last.pt (resume), runs/<id>/final.pt.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from . import ckpt, data, env, store

PROTOCOL = {"epochs": 15, "bs": 32, "lr": 1e-4, "subset": 1.0, "amp": True, "freeze_encoder": True,
            "grad_clip": 1.0, "loss": "bce_dice", "val_frac": data.VAL_FRAC, "test_frac": data.TEST_FRAC}
LGG_PROTOCOL = dict(PROTOCOL, epochs=40)          # ~3k training slices: more epochs for a comparable step count
CKPT_EVERY = 5
TAIL = 5
_GPU_CACHE = {}


def make_cfg(dataset="brats", variant="quantum", n_qubits=4, n_layers=2, q_trainable=True, skips=True,
             split="patient", seed=0, fold=0, **over):
    proto = dict(LGG_PROTOCOL if dataset == "lgg" else PROTOCOL, **over)
    cfg = {"dataset": dataset, "variant": variant, "n_qubits": n_qubits if variant != "none" else 0,
           "n_layers": n_layers if variant == "quantum" else 0, "q_trainable": bool(q_trainable) if variant == "quantum" else True,
           "skips": bool(skips), "split": split, "seed": int(seed), "fold": int(fold) if dataset == "lgg" else 0}
    cfg.update(proto)
    return cfg


def run_id(cfg):
    ds = "B" if cfg["dataset"] == "brats" else f"L{cfg['fold']}"
    if cfg["variant"] == "quantum":
        v = f"q{cfg['n_qubits']}l{cfg['n_layers']}" + ("" if cfg["q_trainable"] else "fix")
    elif cfg["variant"] == "classical":
        v = f"c{cfg['n_qubits']}"
    else:
        v = "none"
    proto = {k: cfg[k] for k in sorted(PROTOCOL)}
    h = hashlib.md5(json.dumps(proto, sort_keys=True).encode()).hexdigest()[:5]
    rid = f"{ds}_{v}_{'skip' if cfg['skips'] else 'noskip'}_{'pat' if cfg['split'] == 'patient' else 'slc'}_s{cfg['seed']}__{h}"
    return ("SMOKE_" + rid) if cfg.get("smoke") else rid


def run_dir(rid):
    d = env.P.runs / rid
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_status(rid):
    return store.read_json(env.P.runs / rid / "status.json", {}) or {}


# ------------------------------------------------------------------------------------------------ metrics
def _loss(logits, y):
    import torch
    logits = logits.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return 0.5 * bce + 0.5 * (1 - ((2 * inter + 1e-6) / (den + 1e-6)).mean())


def evaluate(model, gs, idx, bs=128, detail=False, amp=True):
    """Metrics on the slices idx (any order). Returns a dict; with detail=True also per-slice and per-patient arrays."""
    import torch
    model.eval()
    idx = np.asarray(idx)
    pats = gs.patients[idx]
    tp = np.zeros(len(idx)); fp = np.zeros(len(idx)); fn = np.zeros(len(idx))
    sd, si, acc, loss, soft_i, soft_p, soft_t = [], [], [], [], [], [], []
    dev = gs.device
    with torch.no_grad(), torch.autocast(device_type=dev.type if hasattr(dev, "type") else str(dev),
                                         dtype=torch.float16, enabled=amp and str(dev).startswith("cuda")):
        for a in range(0, len(idx), bs):
            x, y = gs.batch(idx[a:a + bs])
            out = model(x).float()
            loss.append(float(_loss(out, y)) * len(x))
            p = torch.sigmoid(out)
            b = (p > 0.5).float()
            t_ = (b * y).sum((1, 2, 3)); fp_ = (b * (1 - y)).sum((1, 2, 3)); fn_ = ((1 - b) * y).sum((1, 2, 3))
            tp[a:a + len(x)] = t_.cpu().numpy(); fp[a:a + len(x)] = fp_.cpu().numpy(); fn[a:a + len(x)] = fn_.cpu().numpy()
            soft_i.append((p * y).sum((1, 2, 3)).cpu().numpy()); soft_p.append(p.sum((1, 2, 3)).cpu().numpy())
            soft_t.append(y.sum((1, 2, 3)).cpu().numpy())
            acc.append(float((b == y).float().mean()) * len(x))
    n = len(idx)
    slice_dice = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)          # = src/qtl/engine.py dice_coefficient
    slice_iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
    si_, sp_, st_ = np.concatenate(soft_i), np.concatenate(soft_p), np.concatenate(soft_t)
    # initial implementation's metric: soft Dice, K.flatten over a batch of 8, smooth = 1 (docs/06 item C8)
    g = np.arange(n) // 8
    gi, gp, gt = (np.bincount(g, w) for w in (si_, sp_, st_))
    legacy = float(np.mean((2 * gi + 1) / (gp + gt + 1)))
    up = np.unique(pats)
    pos = np.searchsorted(up, pats)
    PT, PF, PN = (np.bincount(pos, w, minlength=len(up)) for w in (tp, fp, fn))
    vol = np.where(2 * PT + PF + PN > 0, 2 * PT / np.maximum(2 * PT + PF + PN, 1e-9), 1.0)
    has_t = np.bincount(pos, (st_ > 0).astype(float), minlength=len(up)) > 0
    res = {"loss": sum(loss) / n, "slice_dice": float(slice_dice.mean()), "slice_iou": float(slice_iou.mean()),
           "acc": sum(acc) / n, "legacy_dice": legacy, "vol_dice": float(vol[has_t].mean()),
           "slice_dice_tumour_only": float(slice_dice[st_ > 0].mean()) if (st_ > 0).any() else float("nan"),
           "n_slices": int(n), "n_patients": int(len(up)), "n_patients_with_tumour": int(has_t.sum())}
    if detail:
        res["_per_patient"] = {int(p): float(v) for p, v, h in zip(up, vol, has_t) if h}
        res["_slices"] = {"idx": idx.astype(np.int32), "dice": slice_dice.astype(np.float32),
                          "gt_px": st_.astype(np.int32), "pred_px": (tp + fp).astype(np.int32)}
    return res


# ------------------------------------------------------------------------------------------------ data on GPU
def gpu_set(name, device):
    key = (name, str(device))
    if key not in _GPU_CACHE:
        _GPU_CACHE[key] = data.GPUSet(data.load_cache(name), device)
    return _GPU_CACHE[key]


def build_model(cfg, pretrained=True):
    import os
    from .models import VGG16UNet
    pretrained = pretrained and not os.environ.get("QK_NO_PRETRAINED")
    return VGG16UNet(cfg["variant"], max(cfg["n_qubits"], 1), max(cfg["n_layers"], 1), cfg["q_trainable"],
                     cfg["skips"], cfg["freeze_encoder"], pretrained=pretrained, seed=cfg["seed"])


# ------------------------------------------------------------------------------------------------ the run
def run(cfg, deadline=None, device=None):
    """Train cfg to completion or until the deadline. Returns 'done' | 'paused' | 'skipped'."""
    import torch
    rid = run_id(cfg)
    d = run_dir(rid)
    if run_status(rid).get("status") == "done":
        return "skipped"
    device = torch.device(device or env.device())
    lock = ckpt.RunLock(d).acquire()
    try:
        return _run(cfg, rid, d, deadline, device, lock)
    finally:
        lock.release()


def _run(cfg, rid, d, deadline, device, lock):
    import torch
    t_session = time.time()
    store.atomic_json(d / "config.json", cfg)
    env.seed_all(cfg["seed"])
    gs = gpu_set(cfg["dataset"], device)
    split = data.make_split(cfg["dataset"], gs.patients, cfg["seed"], cfg["split"], cfg["fold"], cfg["subset"])
    if cfg.get("smoke"):
        n = cfg.get("smoke_n", 256)
        split = {k: v[: (n if k == "train" else n // 2)] for k, v in split.items()}
    store.atomic_json(d / "split_audit.json", data.leak_audit(gs.patients, split))

    model = build_model(cfg).to(device).to(memory_format=torch.channels_last)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    use_amp = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start = 0
    mpath = d / "metrics.jsonl"
    p = ckpt.fetch(rid, "last.pt")
    if p is not None:
        st = torch.load(p, map_location="cpu", weights_only=False)
        model.load_compact(st["model"]); opt.load_state_dict(st["optimizer"]); scaler.load_state_dict(st["scaler"])
        ckpt.set_rng_state(st["rng"])
        start = st["epoch"] + 1
        print(f"[train] {rid}: resumed at epoch {start}")
    rows = [r for r in store.read_jsonl(mpath) if r["epoch"] < start]
    if mpath.exists():
        old = store.read_jsonl(mpath)
        if len(old) > len(rows):
            print(f"[train] {rid}: dropping {len(old) - len(rows)} logged epoch(s) after the last checkpoint")
        mpath.write_text("".join(json.dumps(r) + "\n" for r in rows))

    sessions = store.read_json(d / "sessions.json", []) or []
    sess = {"start": time.strftime("%Y-%m-%d %H:%M:%S"), "from_epoch": start, "meta": store.env_meta()}
    sessions.append(sess)

    def status(s, **kw):
        store.atomic_json(d / "status.json", {"status": s, "epoch": len(rows), "epochs": cfg["epochs"],
                                              "heartbeat": time.time(), "run_id": rid, **kw})

    def save_last(epoch):
        path = env.P.ckpt / rid / "last.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name("last.pt.tmp")
        torch.save({"model": model.compact_state(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "rng": ckpt.rng_state(), "cfg": cfg}, tmp)
        tmp.replace(path)
        ckpt.hand_off(rid, ("last.pt",))

    status("running")
    tr = split["train"]
    bs = cfg["bs"]
    spe = None
    for epoch in range(start, cfg["epochs"]):
        if deadline and spe and time.time() + 1.4 * spe + 180 > deadline:
            save_last(epoch - 1)
            sess.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), stopped="deadline", sec_per_epoch=spe)
            store.atomic_json(d / "sessions.json", sessions)
            status("paused")
            _push(f"{rid} paused at epoch {epoch}", rid)
            return "paused"
        t0 = time.time()
        model.train()
        gen = torch.Generator().manual_seed(cfg["seed"] * 100_003 + epoch)
        order = tr[data.epoch_order(len(tr), cfg["seed"], epoch)]
        tl, nb = 0.0, 0
        for a in range(0, len(order) - bs + 1, bs):
            x, y = gs.batch(order[a:a + bs], augment=True, gen=gen)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
            loss = _loss(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            tl += float(loss); nb += 1
        t_train = time.time() - t0
        va = evaluate(model, gs, split["val"], amp=use_amp)
        te = evaluate(model, gs, split["test"], amp=use_amp)
        row = {"epoch": epoch, "sec": round(time.time() - t0, 1), "sec_train": round(t_train, 1),
               "train_loss": tl / max(nb, 1), **{f"val_{k}": v for k, v in va.items() if not k.startswith("n_")},
               **{f"test_{k}": v for k, v in te.items() if not k.startswith("n_")}}
        if cfg["variant"] == "quantum" and cfg["q_trainable"]:
            row["q_weight_norm"] = float(model.bottleneck.weights.detach().norm())
        rows.append(row)
        store.append_jsonl(mpath, row)
        spe = row["sec"] if spe is None else 0.7 * spe + 0.3 * row["sec"]
        status("running", test_vol_dice=te["vol_dice"], sec_per_epoch=round(spe, 1))
        print(f"[train] {rid} ep {epoch + 1}/{cfg['epochs']} {row['sec']:.0f}s loss {row['train_loss']:.4f} | "
              f"val slice-Dice {va['slice_dice']:.4f} | test vol-Dice {te['vol_dice']:.4f} slice-Dice {te['slice_dice']:.4f}",
              flush=True)
        if (epoch + 1) % CKPT_EVERY == 0 and epoch + 1 < cfg["epochs"]:
            save_last(epoch)
            _push(f"{rid} epoch {epoch + 1}")

    # ---------------------------------------------------------------- final evaluation (last epoch, no selection)
    te = evaluate(model, gs, split["test"], detail=True, amp=use_amp)
    va = evaluate(model, gs, split["val"], amp=use_amp)
    slices = te.pop("_slices")
    per_patient = te.pop("_per_patient")
    np.savez_compressed(d / "test_slices.npz", **slices)
    tail = rows[-TAIL:]
    summary = {"run_id": rid, "cfg": cfg, "final_test": te, "final_val": va, "test_per_patient_vol_dice": per_patient,
               "tail5": {k: float(np.mean([r[k] for r in tail])) for k in tail[0] if k.startswith(("val_", "test_"))},
               "best_epoch_val_slice_dice": float(max(r["val_slice_dice"] for r in rows)),
               "split": store.read_json(d / "split_audit.json"),
               "params_trainable": int(sum(p.numel() for p in params)),
               "sec_per_epoch": float(np.mean([r["sec"] for r in rows[1:]] or [rows[0]["sec"]])),
               "gpu": store.env_meta().get("gpu")}
    from .models import bottleneck_params
    summary["params_bottleneck_path"] = int(bottleneck_params(model))
    if cfg["dataset"] == "brats" and not cfg.get("smoke"):
        try:
            lg = gpu_set("lgg", device)
            ext = evaluate(model, lg, np.arange(len(lg.patients)), detail=True, amp=use_amp)
            ext.pop("_slices")
            summary["external_lgg"] = {"per_patient_vol_dice": ext.pop("_per_patient"), **ext}
        except FileNotFoundError as e:
            print(f"[train] no LGG cache, external test skipped ({e})")
    store.atomic_json(d / "summary.json", summary)
    path = env.P.ckpt / rid / "final.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.compact_state(), "cfg": cfg}, path)
    ckpt.hand_off(rid, ("final.pt",))
    sess.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), stopped="done", sec_per_epoch=spe,
                session_sec=round(time.time() - t_session))
    store.atomic_json(d / "sessions.json", sessions)
    status("done", test_vol_dice=te["vol_dice"], test_slice_dice=te["slice_dice"])
    _push(f"{rid} done", rid)
    print(f"[train] {rid} DONE  test vol-Dice {te['vol_dice']:.4f}  slice-Dice {te['slice_dice']:.4f}  "
          f"val slice-Dice {va['slice_dice']:.4f}", flush=True)
    return "done"


def _push(note, rid=None):
    if getattr(env.P, "sync", False):
        from . import sync
        if rid:
            sync.push_run(rid, note)
        sync.maybe_push(note)


def load_final(rid, device="cpu"):
    """The trained model of a finished run (weights repo final.pt), for figures."""
    import torch
    p = ckpt.fetch(rid, "final.pt")
    if p is None:
        raise FileNotFoundError(f"no final.pt for {rid}")
    st = torch.load(p, map_location="cpu", weights_only=False)
    m = build_model(st["cfg"])
    m.load_compact(st["model"])
    return m.to(device).eval(), st["cfg"]
