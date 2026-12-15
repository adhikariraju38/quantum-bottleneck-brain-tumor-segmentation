"""Central configuration.

Values marked PROVISIONAL are *assumptions* — the manuscript does not state
them. See docs/05-author-action-required.txt items B2-B9.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_CACHE = ROOT / "data" / "cache"
RUNS = ROOT / "runs"

Variant = Literal["quantum", "classical", "none"]


@dataclass(frozen=True)
class DataConfig:
    image_size: int = 128
    in_channels: int = 3          # VGG16 expects 3; we take 3 of the 4 MRI modalities
    # Keep slices whose brain mask is non-trivial. Dropping empty slices roughly
    # halves the dataset without biasing the task; dropping *tumour-free* slices
    # WOULD bias it, so we do not.
    min_brain_fraction: float = 0.02
    val_fraction: float = 0.20
    subset_fraction: float = 1.0  # <1.0 trains on a patient-stratified subset
    # Patient-level splitting. Slice-level leaks near-identical adjacent slices
    # across the train/val boundary and inflates validation scores.
    split_by: Literal["patient", "slice"] = "patient"


@dataclass(frozen=True)
class QuantumConfig:
    n_qubits: int = 4
    n_layers: int = 2                       # PROVISIONAL: paper does not state L
    # On a simulator, backprop through the statevector gives the *same* gradient
    # as the parameter-shift rule but ~40x faster. Parameter-shift is what you
    # would use on real hardware, and is what the paper cites.
    diff_method: str = "backprop"
    device_name: str = "default.qubit"


@dataclass(frozen=True)
class TrainConfig:
    variant: Variant = "quantum"
    epochs: int = 30
    batch_size: int = 32                    # PROVISIONAL
    lr: float = 1e-4                        # PROVISIONAL
    optimizer: str = "adam"                 # PROVISIONAL
    loss: str = "bce_dice"                  # PROVISIONAL — paper never names its loss
    freeze_encoder: bool = True             # PROVISIONAL; also ~35% faster
    seed: int = 0
    num_workers: int = 4
    amp: bool = False                       # MPS autocast is immature; off by default
    checkpoint_every: int = 1               # epochs
    grad_clip: float | None = 1.0


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def run_name(self) -> str:
        return f"{self.train.variant}_seed{self.train.seed}"

    def to_dict(self) -> dict:
        return asdict(self)


# Every value the paper leaves unspecified, in one place.
PROVISIONAL_KEYS = [
    "quantum.n_layers", "train.batch_size", "train.lr", "train.optimizer",
    "train.loss", "train.freeze_encoder",
]
