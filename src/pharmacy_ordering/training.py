"""Training with validation-based model selection (Sec. 5).

AdamW (lr 3e-4, weight decay 1e-4), cosine annealing to 1e-5, one optimizer
step per base date (all drugs of that day).

Model selection, as in the paper's runs:
  1. train on the training period for up to `max_epochs` (50) epochs and score
     the model on the validation month every `eval_every` (5) epochs;
  2. take the best-scoring epoch and retrain a fresh model on training +
     validation data for that many epochs; this model is used for testing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

from . import objectives
from .data import TimestepTensors


@dataclass
class TrainConfig:
    max_epochs: int = 50
    eval_every: int = 5
    lr: float = 3e-4
    weight_decay: float = 1e-4
    lr_min: float = 1e-5
    l2_reg: float = 0.01
    grad_clip: float = objectives.GRAD_CLIP
    timesteps_per_update: int = objectives.TIMESTEPS_PER_UPDATE
    q_floor: float = 0.01


@dataclass
class FitResult:
    best_epoch: int
    best_score: float
    history: list = field(default_factory=list)


def train_epochs(model, data: TimestepTensors, method: str, c_short: float, t_days: float,
                 W: float | None, epochs: int, cfg: TrainConfig,
                 on_epoch: Callable[[int, dict], None] | None = None) -> None:
    """Train `model` in place for a fixed number of epochs (cosine over `epochs`)."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=cfg.lr_min)
    for epoch in range(1, epochs + 1):
        stats = objectives.train_epoch(
            model, data, method, c_short, t_days, W, opt=opt, l2_reg=cfg.l2_reg,
            grad_clip=cfg.grad_clip, q_floor=cfg.q_floor,
            timesteps_per_update=cfg.timesteps_per_update)
        sched.step()
        if on_epoch is not None:
            on_epoch(epoch, stats)


def select_epoch(make_model: Callable[[], torch.nn.Module], train: TimestepTensors, method: str,
                 c_short: float, t_days: float, W: float | None,
                 validate: Callable[[torch.nn.Module], float], cfg: TrainConfig | None = None,
                 log: Callable[[str], None] | None = None) -> FitResult:
    """Step 1: train on the training period and pick the epoch with the best validation score."""
    cfg = cfg or TrainConfig()
    model = make_model()
    history, best = [], (float("inf"), cfg.max_epochs)

    def on_epoch(epoch, stats):
        nonlocal best
        rec = {"epoch": epoch, **stats}
        msg = (f"epoch {epoch:2d}  loss={stats['loss']:.4f}  "
               f"binding={stats['binding_rate']:.2f}  capped={stats['capped_rate']:.2f}")
        if epoch % cfg.eval_every == 0 or epoch == cfg.max_epochs:
            rec["val_score"] = score = float(validate(model))
            if score < best[0]:
                best = (score, epoch)
            msg += f"  val={score:,.0f}"
        if log:
            log(msg)
        history.append(rec)

    train_epochs(model, train, method, c_short, t_days, W, cfg.max_epochs, cfg, on_epoch)
    return FitResult(best_epoch=best[1], best_score=best[0], history=history)


def fit(make_model: Callable[[], torch.nn.Module], train: TimestepTensors, train_val: TimestepTensors,
        method: str, c_short: float, t_days: float, W: float | None,
        validate: Callable[[torch.nn.Module], float], cfg: TrainConfig | None = None,
        log: Callable[[str], None] | None = None):
    """Steps 1 and 2: select the epoch on validation, then retrain on train + validation.

    make_model() must return a freshly initialized model (seed it inside for
    reproducibility). Returns (final_model, FitResult).
    """
    cfg = cfg or TrainConfig()
    result = select_epoch(make_model, train, method, c_short, t_days, W, validate, cfg, log)
    model = make_model()
    train_epochs(model, train_val, method, c_short, t_days, W, result.best_epoch, cfg)
    return model, result
