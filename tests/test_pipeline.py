"""Unit tests for the pieces most likely to break silently.

Run with:  make test
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qtl.config import Config, DataConfig, QuantumConfig, TrainConfig  # noqa: E402
from qtl.data import SliceCache, make_synthetic_cache, patient_split  # noqa: E402
from qtl.engine import BCEDiceLoss, Trainer, dice_coefficient, iou_metric  # noqa: E402
from qtl.models import VGG16UNet  # noqa: E402
from qtl.quantum import ClassicalBottleneck, QuantumBottleneck  # noqa: E402
from qtl.utils import restore_rng, rng_state  # noqa: E402

VARIANTS = ["none", "classical", "quantum"]


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("cache")
    make_synthetic_cache(root, n=64, n_patients=8)
    return root


# --------------------------------------------------------------- model shapes
@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_shape(variant):
    cfg = Config(train=TrainConfig(variant=variant))
    out = VGG16UNet(cfg, pretrained=False)(torch.randn(2, 3, 128, 128))
    assert out.shape == (2, 1, 128, 128)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_backward_produces_finite_grads(variant):
    cfg = Config(train=TrainConfig(variant=variant))
    m = VGG16UNet(cfg, pretrained=False)
    m(torch.randn(2, 3, 128, 128)).sum().backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads)


def test_quantum_weights_actually_train():
    """The circuit's parameters must receive non-zero gradient, or the quantum
    layer is decorative and the whole ablation is meaningless."""
    m = VGG16UNet(Config(train=TrainConfig(variant="quantum")), pretrained=False)
    m(torch.randn(2, 3, 128, 128)).sum().backward()
    qw = [p for n, p in m.named_parameters() if "qlayer" in n]
    assert qw, "no quantum parameters found"
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in qw)


def test_bottlenecks_have_matched_output_width():
    """B is only a valid control for A if the decoder receives the same width."""
    qcfg = QuantumConfig()
    x = torch.randn(3, qcfg.n_qubits)
    q = QuantumBottleneck(qcfg)(x)
    c = ClassicalBottleneck(qcfg.n_qubits)(x)
    assert q.shape == c.shape == (3, qcfg.n_qubits)


def test_quantum_output_within_pauli_z_range():
    out = QuantumBottleneck(QuantumConfig())(torch.randn(8, 4))
    assert out.min() >= -1.0 - 1e-5 and out.max() <= 1.0 + 1e-5


# ---------------------------------------------------------------- data / split
def test_split_is_patient_disjoint(cache):
    """The single most important correctness property of the data pipeline."""
    patients = np.load(cache / "patients.npy")
    tr, va = patient_split(patients, DataConfig(), seed=0)
    assert len(tr) and len(va)
    assert not (set(patients[tr]) & set(patients[va])), "patient leaked across split"
    assert not (set(tr) & set(va)), "slice appears in both splits"


def test_slice_split_leaks_patients_by_construction(cache):
    """The leaky mode must actually leak, or the Section V-F ablation measures
    nothing. This asserts the defect is present on purpose."""
    patients = np.load(cache / "patients.npy")
    tr, va = patient_split(patients, DataConfig(split_by="slice"), seed=0)
    shared = set(patients[tr]) & set(patients[va])
    assert shared, "slice split did not leak; the leaky condition is not leaky"
    assert not (set(tr) & set(va)), "a slice appears in both splits"


def test_both_splits_use_the_same_patient_pool(cache):
    """Patient and slice modes must draw on identical data, so any measured
    difference is attributable to the boundary and not to patient selection."""
    patients = np.load(cache / "patients.npy")
    kw = dict(subset_fraction=0.5)
    p_tr, p_va = patient_split(patients, DataConfig(split_by="patient", **kw), seed=1)
    s_tr, s_va = patient_split(patients, DataConfig(split_by="slice", **kw), seed=1)
    assert set(np.concatenate([p_tr, p_va])) == set(np.concatenate([s_tr, s_va]))
    assert len(p_tr) + len(p_va) == len(s_tr) + len(s_va)


def test_unknown_split_unit_rejected(cache):
    patients = np.load(cache / "patients.npy")
    with pytest.raises(ValueError):
        patient_split(patients, DataConfig(split_by="volume"), seed=0)  # type: ignore[arg-type]


def test_subset_fraction_reduces_patients(cache):
    patients = np.load(cache / "patients.npy")
    full_tr, full_va = patient_split(patients, DataConfig(), 0)
    half_tr, half_va = patient_split(patients, DataConfig(subset_fraction=0.5), 0)
    assert len(half_tr) + len(half_va) < len(full_tr) + len(full_va)


def test_cache_items_are_normalised(cache):
    ds = SliceCache(cache, np.arange(8))
    img, msk = ds[0]
    assert img.shape == (3, 128, 128) and msk.shape == (1, 128, 128)
    assert 0.0 <= img.min() and img.max() <= 1.0
    assert set(np.unique(msk.numpy())).issubset({0.0, 1.0})


# -------------------------------------------------------------------- metrics
def test_metrics_are_exact_on_perfect_and_disjoint_predictions():
    target = torch.zeros(1, 1, 8, 8)
    target[..., :4, :4] = 1
    perfect = (target - 0.5) * 40          # logits that sigmoid to ~target
    assert dice_coefficient(perfect, target).item() == pytest.approx(1.0, abs=1e-3)
    assert iou_metric(perfect, target).item() == pytest.approx(1.0, abs=1e-3)

    inverted = (1 - target - 0.5) * 40
    assert dice_coefficient(inverted, target).item() == pytest.approx(0.0, abs=1e-3)


def test_iou_never_exceeds_dice():
    torch.manual_seed(0)
    logits = torch.randn(4, 1, 16, 16)
    target = (torch.rand(4, 1, 16, 16) > 0.7).float()
    assert iou_metric(logits, target).item() <= dice_coefficient(logits, target).item() + 1e-6


def test_loss_is_finite_and_positive():
    loss = BCEDiceLoss()(torch.randn(2, 1, 16, 16), (torch.rand(2, 1, 16, 16) > 0.5).float())
    assert torch.isfinite(loss) and loss.item() > 0


# ------------------------------------------------------------ checkpoint logic
def test_rng_roundtrip_survives_device_transfer():
    """Regression: torch.load returned the RNG state on the accelerator, and
    set_rng_state rejects anything that is not a CPU ByteTensor."""
    torch.manual_seed(123)
    state = rng_state()
    a = torch.rand(4)
    state["torch"] = state["torch"].to(torch.uint8)   # simulate a reload
    restore_rng(state)
    assert torch.allclose(a, torch.rand(4))


def test_failed_resume_leaves_trainer_untouched(cache, tmp_path):
    """Regression: _load mutated start_epoch before it could fail, leaving a
    half-applied resume that still reported failure."""
    cfg = Config(train=TrainConfig(variant="none", epochs=2))
    t = Trainer(VGG16UNet(cfg, pretrained=False), cfg, torch.device("cpu"), tmp_path / "run")
    (tmp_path / "run" / "last.ckpt").write_bytes(b"not a checkpoint")
    t.start_epoch, t.best_dice = 7, 0.5
    assert t._load(tmp_path / "run" / "last.ckpt") is False
    assert (t.start_epoch, t.best_dice) == (7, 0.5), "state mutated on failed load"


def test_checkpoint_roundtrip(tmp_path):
    cfg = Config(train=TrainConfig(variant="classical", epochs=2))
    dev = torch.device("cpu")
    run = tmp_path / "run"
    t = Trainer(VGG16UNet(cfg, pretrained=False), cfg, dev, run)
    t.best_dice = 0.42
    t._save(t.ckpt_last, epoch=3)

    t2 = Trainer(VGG16UNet(cfg, pretrained=False), cfg, dev, run)
    assert t2._load(t2.ckpt_last) is True
    assert t2.start_epoch == 4 and t2.best_dice == pytest.approx(0.42)


def test_provisional_values_are_declared():
    """Guards against a PROVISIONAL assumption quietly becoming a 'fact'."""
    from qtl.config import PROVISIONAL_KEYS
    cfg = Config().to_dict()
    for dotted in PROVISIONAL_KEYS:
        section, key = dotted.split(".")
        assert key in cfg[section], f"{dotted} listed as provisional but not in config"
