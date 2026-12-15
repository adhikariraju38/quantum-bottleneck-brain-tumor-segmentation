"""The variational quantum bottleneck, and its matched classical control.

Design note — device placement
------------------------------
PennyLane's ``default.qubit`` holds the statevector in *complex* tensors, and
PyTorch's MPS backend does not support complex dtypes. The quantum layer
therefore runs on CPU while the CNN runs on MPS. The tensors crossing that
boundary are tiny (batch x n_qubits floats), but the hop forces a device
synchronisation once per batch. ``scripts/benchmark.py`` measures its real cost.
"""
from __future__ import annotations

import pennylane as qml
import torch
from torch import nn

from .config import QuantumConfig


class QuantumBottleneck(nn.Module):
    """Angle-encode n features, apply L entangling layers, read Pauli-Z."""

    def __init__(self, cfg: QuantumConfig):
        super().__init__()
        self.cfg = cfg
        self.n_qubits = cfg.n_qubits

        dev = qml.device(cfg.device_name, wires=cfg.n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=cfg.diff_method)
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(cfg.n_qubits), rotation="Y")
            qml.BasicEntanglerLayers(weights, wires=range(cfg.n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(cfg.n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(
            circuit, {"weights": (cfg.n_layers, cfg.n_qubits)}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, n_qubits) -> (B, n_qubits), executed on CPU."""
        src = x.device
        out = self.qlayer(x.to("cpu", dtype=torch.float32))
        if isinstance(out, (list, tuple)):
            out = torch.stack(out, dim=-1)
        return out.to(src)

    def extra_repr(self) -> str:
        return (f"n_qubits={self.n_qubits}, n_layers={self.cfg.n_layers}, "
                f"diff_method={self.cfg.diff_method}")


class ClassicalBottleneck(nn.Module):
    """Control for the ablation: same input and output width, no quantum circuit.

    Matching the output dimension is the whole point — any measured difference
    between this and QuantumBottleneck is attributable to the circuit, not to
    a change in the information budget reaching the decoder.
    """

    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, n_features),
            nn.Tanh(),                      # matches Pauli-Z range [-1, 1]
            nn.Linear(n_features, n_features),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_bottleneck(variant: str, qcfg: QuantumConfig) -> nn.Module | None:
    if variant == "quantum":
        return QuantumBottleneck(qcfg)
    if variant == "classical":
        return ClassicalBottleneck(qcfg.n_qubits)
    if variant == "none":
        return None
    raise ValueError(f"unknown variant {variant!r}")
