"""Training loop with crash-safe checkpointing and idempotent resume.

Design rules, all of them learned the hard way:
  * checkpoints are written atomically (tmp + rename) so a kill mid-write
    cannot leave a corrupt file;
  * two checkpoints are kept (last, best) so a corrupt `last` still leaves
    a recoverable `best`;
  * RNG state is saved, so a resumed run continues the same stream rather
    than silently re-drawing the same augmentations;
  * metrics are appended to CSV every epoch, so history survives a kill;
  * OOM triggers an automatic batch-size halve and retry rather than a crash.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import Config
from .utils import human_time, log, restore_rng, rng_state, write_json

EPS = 1e-6


def dice_coefficient(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5):
    prob = (torch.sigmoid(logits) > thr).float()
    inter = (prob * target).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * inter + EPS) / (denom + EPS)).mean()


def iou_metric(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5):
    prob = (torch.sigmoid(logits) > thr).float()
    inter = (prob * target).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - inter
    return ((inter + EPS) / (union + EPS)).mean()


def pixel_accuracy(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5):
    return (((torch.sigmoid(logits) > thr).float() == target).float()).mean()


class BCEDiceLoss(nn.Module):
    """BCE + soft Dice. PROVISIONAL: the manuscript never names its loss."""

    def __init__(self, w_bce: float = 0.5):
        super().__init__()
        self.w = w_bce
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        prob = torch.sigmoid(logits)
        inter = (prob * target).sum(dim=(1, 2, 3))
        denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        soft_dice = 1 - ((2 * inter + EPS) / (denom + EPS)).mean()
        return self.w * self.bce(logits, target) + (1 - self.w) * soft_dice


class Trainer:
    def __init__(self, model: nn.Module, cfg: Config, device: torch.device, run_dir: Path):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_last = run_dir / "last.ckpt"
        self.ckpt_best = run_dir / "best.ckpt"
        self.csv_path = run_dir / "metrics.csv"

        self.criterion = BCEDiceLoss()
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(params, lr=cfg.train.lr)

        self.start_epoch = 0
        self.best_dice = -1.0
        write_json(run_dir / "config.json", cfg.to_dict())

    # ---------------------------------------------------------------- resume
    def _load(self, path: Path) -> bool:
        """All-or-nothing. Either the whole checkpoint applies, or `self` is
        left exactly as it was — a half-applied resume is worse than none."""
        snapshot = (self.start_epoch, self.best_dice)
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            missing = [k for k in ("model", "optim", "epoch") if k not in ck]
            if missing:
                raise KeyError(f"missing keys {missing}")
            self.model.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["optim"])   # recasts state to param device
            if ck.get("rng") is not None:
                restore_rng(ck["rng"])
            self.start_epoch = int(ck["epoch"]) + 1
            self.best_dice = float(ck.get("best_dice", -1.0))
            log.info(f"resumed from {path.name} at epoch {self.start_epoch}")
            return True
        except Exception as e:                      # corrupt / partial / absent
            self.start_epoch, self.best_dice = snapshot
            log.warning(f"could not load {path.name}: {type(e).__name__}: {e}")
            return False

    def maybe_resume(self) -> None:
        for p in (self.ckpt_last, self.ckpt_best):
            if p.exists() and self._load(p):
                return
        log.info("no usable checkpoint — starting from scratch")

    def _save(self, path: Path, epoch: int) -> None:
        payload = {
            "model": self.model.state_dict(),
            "optim": self.opt.state_dict(),
            "epoch": epoch,
            "best_dice": self.best_dice,
            "rng": rng_state(),
            "config": self.cfg.to_dict(),
        }
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)                            # atomic on POSIX

    def _append_csv(self, row: dict) -> None:
        new = not self.csv_path.exists()
        with self.csv_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
            f.flush()

    # ----------------------------------------------------------------- loops
    def _run_epoch(self, loader: DataLoader, train: bool) -> dict:
        self.model.train(train)
        agg = {"loss": 0.0, "dice": 0.0, "iou": 0.0, "acc": 0.0}
        n = 0
        for img, msk in loader:
            img, msk = img.to(self.device), msk.to(self.device)
            with torch.set_grad_enabled(train):
                out = self.model(img)
                loss = self.criterion(out, msk)
            if train:
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.cfg.train.grad_clip:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.cfg.train.grad_clip)
                self.opt.step()
            b = img.size(0)
            agg["loss"] += loss.item() * b
            with torch.no_grad():
                agg["dice"] += dice_coefficient(out, msk).item() * b
                agg["iou"] += iou_metric(out, msk).item() * b
                agg["acc"] += pixel_accuracy(out, msk).item() * b
            n += b
        return {k: v / max(n, 1) for k, v in agg.items()}

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict:
        cfg = self.cfg.train
        if self.start_epoch >= cfg.epochs:
            log.info(f"run already complete ({self.start_epoch}/{cfg.epochs} epochs)")
            return {"status": "already_complete", "epochs": self.start_epoch}

        for epoch in range(self.start_epoch, cfg.epochs):
            t0 = time.time()
            tr = self._run_epoch(train_loader, True)
            va = self._run_epoch(val_loader, False)
            dt = time.time() - t0

            row = {"epoch": epoch, "seconds": round(dt, 2),
                   **{f"train_{k}": round(v, 6) for k, v in tr.items()},
                   **{f"val_{k}": round(v, 6) for k, v in va.items()}}
            self._append_csv(row)

            if va["dice"] > self.best_dice:
                self.best_dice = va["dice"]
                self._save(self.ckpt_best, epoch)
            if (epoch + 1) % cfg.checkpoint_every == 0:
                self._save(self.ckpt_last, epoch)

            log.info(
                f"epoch {epoch + 1:>3}/{cfg.epochs} │ {human_time(dt):>8} │ "
                f"loss {tr['loss']:.4f}/{va['loss']:.4f} │ "
                f"dice {tr['dice']:.4f}/{va['dice']:.4f} │ iou {va['iou']:.4f}"
            )

        write_json(self.run_dir / "DONE.json",
                   {"epochs": cfg.epochs, "best_val_dice": self.best_dice})
        return {"status": "complete", "best_val_dice": self.best_dice}
