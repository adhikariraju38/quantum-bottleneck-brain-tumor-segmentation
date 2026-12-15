#!/usr/bin/env python3
"""Measure real throughput, and the cost of the CPU<->MPS hop for the quantum layer.

Replaces the estimates in docs/04-compute-feasibility.md with measurements, then
projects the ablation schedule from the measured numbers.
"""
from __future__ import annotations

import argparse
import sys
import time

import _bootstrap  # noqa: F401
import torch

from qtl.config import Config, QuantumConfig, TrainConfig
from qtl.engine import BCEDiceLoss
from qtl.models import VGG16UNet
from qtl.quantum import QuantumBottleneck
from qtl.utils import human_time, log, pick_device, seed_everything, setup_logging


def _sync(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def time_step(model, dev, batch, size, steps=12, warmup=4):
    x = torch.randn(batch, 3, size, size, device=dev)
    y = (torch.rand(batch, 1, size, size, device=dev) > 0.7).float()
    crit = BCEDiceLoss()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    for i in range(warmup + steps):
        if i == warmup:
            _sync(dev); t0 = time.perf_counter()
        loss = crit(model(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    _sync(dev)
    dt = (time.perf_counter() - t0) / steps
    return dt, batch / dt


def bench_quantum_hop(dev, batch, n_qubits=4, layers=2, steps=30):
    """Isolate the quantum layer: pure-CPU cost vs cost including the device hop."""
    q = QuantumBottleneck(QuantumConfig(n_qubits=n_qubits, n_layers=layers))
    x_cpu = torch.randn(batch, n_qubits)
    for _ in range(5):
        q(x_cpu).sum().backward()
    t0 = time.perf_counter()
    for _ in range(steps):
        q(x_cpu).sum().backward()
    cpu_only = (time.perf_counter() - t0) / steps

    if dev.type == "cpu":
        return cpu_only, cpu_only, 0.0
    x_dev = torch.randn(batch, n_qubits, device=dev)
    for _ in range(5):
        q(x_dev).sum().backward()
    _sync(dev); t0 = time.perf_counter()
    for _ in range(steps):
        q(x_dev).sum().backward()
    _sync(dev)
    with_hop = (time.perf_counter() - t0) / steps
    return cpu_only, with_hop, with_hop - cpu_only


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    setup_logging(); seed_everything(0)

    dev = pick_device(args.device)
    log.info(f"device={dev} │ torch={torch.__version__} │ batch={args.batch} size={args.size}")
    print()

    # ---- 1. quantum layer in isolation -------------------------------------
    print("=" * 74)
    print("1. QUANTUM BOTTLENECK — is the CPU<->device hop affordable?")
    print("=" * 74)
    cpu_only, with_hop, overhead = bench_quantum_hop(dev, args.batch)
    print(f"  fwd+bwd, tensors already on CPU : {cpu_only * 1e3:7.2f} ms/batch")
    print(f"  fwd+bwd, tensors on {str(dev):<11}  : {with_hop * 1e3:7.2f} ms/batch")
    print(f"  attributable to the hop         : {overhead * 1e3:7.2f} ms/batch")
    print()

    # ---- 2. end-to-end throughput per variant ------------------------------
    print("=" * 74)
    print("2. FULL MODEL — measured throughput")
    print("=" * 74)
    results = {}
    for variant in ("none", "classical", "quantum"):
        cfg = Config(train=TrainConfig(variant=variant, batch_size=args.batch))
        model = VGG16UNet(cfg, pretrained=False).to(dev)
        try:
            dt, ips = time_step(model, dev, args.batch, args.size, args.steps)
            results[variant] = ips
            print(f"  {variant:<10} {dt * 1e3:8.1f} ms/step │ {ips:7.1f} img/s │ "
                  f"{model.trainable_parameters() / 1e6:5.2f} M trainable")
        except RuntimeError as e:
            print(f"  {variant:<10} FAILED: {type(e).__name__}: {str(e)[:90]}")
        del model
        if dev.type == "mps":
            torch.mps.empty_cache()
    print()

    if "quantum" in results and "classical" in results:
        pen = 100 * (1 - results["quantum"] / results["classical"])
        print(f"  quantum vs classical bottleneck: {pen:+.1f}% throughput penalty")
        print()

    # ---- 3. project the schedule from measured numbers ---------------------
    if "quantum" in results:
        ips = results["quantum"]
        print("=" * 74)
        print("3. PROJECTED ABLATION SCHEDULE (from the measured rate above)")
        print("=" * 74)
        for n, nl in ((17500, "50% subset ~17.5k"), (35000, "filtered ~35k")):
            for ep in (30, 50):
                per = n / ips * ep
                print(f"  {nl:<20} {ep:>2} ep │ per run {human_time(per):>9} │ "
                      f"A,B,C x3 seeds = {human_time(per * 9):>9}")
        print()
        print("  Compare against docs/04-compute-feasibility.md, which assumed 60 img/s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
