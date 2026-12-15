"""Quantum bottleneck and its width-matched classical control.

The circuit is the one in src/qtl/quantum.py (the corrected implementation used for the submitted ablation):

    AngleEmbedding(x, rotation="Y")  ->  BasicEntanglerLayers(weights)  ->  <Z_i> on every wire

PennyLane's BasicEntanglerLayers uses RX rotations by default (not RY as the manuscript's Eq. 4 says), followed by a
ring of CNOTs (a single CNOT for two wires, none for one). This module simulates exactly that circuit with a batched
state vector in plain PyTorch, so it runs on the GPU and scales to 16 qubits without a CPU round trip.
tools/selftest_cpu.py checks outputs AND gradients against PennyLane's default.qubit + TorchLayer to 1e-5, so the
paper can still say "simulated state vector, verified against PennyLane".

Wire 0 is the most significant bit (PennyLane convention).
"""
from __future__ import annotations

import math

import torch
from torch import nn


def _apply_1q(state: torch.Tensor, gate: torch.Tensor, wire: int) -> torch.Tensor:
    """state (B, 2, ..., 2); gate (2, 2) or (B, 2, 2) acting on `wire`."""
    ax = wire + 1
    s = state.movedim(ax, -1)                                  # (B, ..., 2)
    if gate.dim() == 2:
        s = s @ gate.transpose(0, 1)
    else:                                                      # per-sample gate
        shp = s.shape
        s = torch.bmm(s.reshape(shp[0], -1, 2), gate.transpose(1, 2)).reshape(shp)
    return s.movedim(-1, ax)


def _apply_cnot(state: torch.Tensor, control: int, target: int) -> torch.Tensor:
    c_ax, t_ax = control + 1, target + 1
    s0 = state.select(c_ax, 0)
    s1 = state.select(c_ax, 1)
    t_in_s1 = t_ax if t_ax < c_ax else t_ax - 1
    s1 = s1.flip(t_in_s1)                                      # X on the target where control = 1
    return torch.stack([s0, s1], dim=c_ax)


def _rx(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta / 2).to(torch.complex64)
    s = torch.sin(theta / 2).to(torch.complex64)
    return torch.stack([torch.stack([c, -1j * s]), torch.stack([-1j * s, c])])


def simulate(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """x (B, n) angles, weights (L, n) -> (B, n) Pauli-Z expectations. Differentiable in both."""
    B, n = x.shape
    x = x.float()
    # AngleEmbedding with RY on |0...0>: a product state with real amplitudes [cos(x/2), sin(x/2)] per wire.
    amp = torch.stack([torch.cos(x / 2), torch.sin(x / 2)], dim=-1)          # (B, n, 2)
    state = amp[:, 0]
    for i in range(1, n):
        state = (state.unsqueeze(-1) * amp[:, i].reshape(B, *([1] * i), 2))
    state = state.reshape(B, *([2] * n)).to(torch.complex64)
    ring = [] if n < 2 else ([(0, 1)] if n == 2 else [(i, (i + 1) % n) for i in range(n)])
    for layer in range(weights.shape[0]):
        for i in range(n):
            state = _apply_1q(state, _rx(weights[layer, i].float()), i)
        for c, t in ring:
            state = _apply_cnot(state, c, t)
    probs = state.real ** 2 + state.imag ** 2                               # (B, 2, ..., 2)
    out = []
    for i in range(n):
        dims = [d for d in range(1, n + 1) if d != i + 1]
        p = probs.sum(dim=dims) if dims else probs                           # (B, 2)
        out.append(p[:, 0] - p[:, 1])
    return torch.stack(out, dim=-1)


class QuantumBottleneck(nn.Module):
    """n-qubit variational circuit. trainable=False reproduces defect A2 of the initial implementation: the entangler
    weights are a fixed standard-normal draw (np.random.randn in the original notebook) that never receives a gradient."""

    def __init__(self, n_qubits: int = 4, n_layers: int = 2, trainable: bool = True, seed: int = 0):
        super().__init__()
        self.n_qubits, self.n_layers, self.trainable = n_qubits, n_layers, trainable
        g = torch.Generator().manual_seed(10_000 + seed)
        if trainable:
            # qml.qnn.TorchLayer default initialisation: uniform on [0, 2*pi)
            self.weights = nn.Parameter(torch.rand(n_layers, n_qubits, generator=g) * 2 * math.pi)
        else:
            self.register_buffer("weights", torch.randn(n_layers, n_qubits, generator=g))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return simulate(x.float(), self.weights)

    def extra_repr(self) -> str:
        return f"n_qubits={self.n_qubits}, n_layers={self.n_layers}, trainable={self.trainable}"


class ClassicalBottleneck(nn.Module):
    """Control: same input and output width, no circuit (identical to src/qtl/quantum.py)."""

    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, n_features), nn.Tanh(),
                                 nn.Linear(n_features, n_features), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_bottleneck(variant: str, n_qubits: int, n_layers: int, q_trainable: bool, seed: int):
    if variant == "quantum":
        return QuantumBottleneck(n_qubits, n_layers, q_trainable, seed)
    if variant == "classical":
        return ClassicalBottleneck(n_qubits)
    if variant == "none":
        return None
    raise ValueError(f"unknown variant {variant!r}")


def pennylane_reference(x: torch.Tensor, weights: torch.Tensor):
    """The same circuit through PennyLane (CPU), for the self-test. Returns (B, n)."""
    import pennylane as qml
    n = x.shape[1]
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, w):
        qml.AngleEmbedding(inputs, wires=range(n), rotation="Y")
        qml.BasicEntanglerLayers(w, wires=range(n))
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    out = circuit(x, weights)
    if isinstance(out, (list, tuple)):
        out = torch.stack(list(out), dim=-1)
    return out
