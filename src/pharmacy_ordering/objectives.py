"""Training objectives (Sec. 4, Eq. 15) and one training epoch.

Methods, all on the same model and per-timestep batches (all drugs of a day):

- ``pto``            Gaussian NLL of log(1 + y) (predict-then-optimize).
- ``cost_aware``     newsvendor loss at the unconstrained quantile (lam = 0).
- ``budget_aware``   newsvendor loss at the budget-adjusted quantile q_d(lam*)
                     plus the IFT correction (third term of Eq. 15).
- ``quantile_shift`` budget_aware without the IFT correction (alpha_bar = 0),
                     the ablation of the correction.

The newsvendor terms are divided by c_short, a constant rescaling of Eq. 15
that leaves the optimum and alpha_bar unchanged.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import norm

from . import budget
from .data import TimestepTensors

METHODS = ("pto", "cost_aware", "budget_aware", "quantile_shift")
ALPHA_CLIP = 1e4        # clip on N * alpha_bar
CORRECTION_CLIP = 1e5   # clip on the correction term
GRAD_CLIP = 1e9         # max gradient norm, shared by all methods (1e9: effectively no clipping)


def _reorder_point_torch(mu, sigma, z):
    """s = max(0, expm1(mu + z sigma)) with the same cap as budget.reorder_point."""
    return torch.expm1((mu + z * sigma).clamp(max=budget.S_LOG_MAX)).clamp(min=0.0)


def newsvendor_loss(s, y, hold, c_short):
    """mean_d [ (y - s)^+ + (h_d / c) (s - y)^+ ]."""
    return (F.relu(y - s) + (hold / c_short) * F.relu(s - y)).mean()


def nll_loss(mu, sigma, y):
    """Gaussian NLL of log(1 + y), up to a constant."""
    u = torch.log1p(y)
    return (0.5 * ((u - mu) / sigma) ** 2 + torch.log(sigma)).mean()


def ift_alpha(s, sigma, y, prices, hold, q, c_short, t_days):
    """N * alpha_bar for the budget proxy g~(lam) = sum_d p_d s_d(lam) - W.

    alpha_bar = -(dL/dlam) / (dg~/dlam), with L the (c-normalized) newsvendor
    loss averaged over the N drugs and h_d(lam) = p_d (1 + lam) / T.
    Returns N * alpha_bar, so the correction (N * alpha_bar) * mean_d(p_d s_d)
    equals alpha_bar * sum_d p_d s_d. Drugs truncated at s = 0 have ds/dlam = 0.
    """
    n = len(s)
    dhold_dlam = prices / t_days
    dq_dlam = -c_short * dhold_dlam / (c_short + hold) ** 2
    z = norm.ppf(q)
    ds_dlam = (s + 1.0) * sigma * dq_dlam / np.maximum(norm.pdf(z), 1e-9)
    ds_dlam = np.where(s > 0.0, ds_dlam, 0.0)
    dg_dlam = float((prices * ds_dlam).sum())
    under = (y > s).astype(np.float64)
    over = (s > y).astype(np.float64)
    dL_ds = (-under + (hold / c_short) * over) / n
    direct = float((dhold_dlam / c_short * np.maximum(s - y, 0.0)).sum()) / n
    dL_dlam = float((dL_ds * ds_dlam).sum()) + direct
    return float(np.clip(-dL_dlam / (dg_dlam / n + 1e-10), -ALPHA_CLIP, ALPHA_CLIP))


TIMESTEPS_PER_UPDATE = 1   # base dates per optimizer step (paper: one day, all drugs)


def _timestep_loss(model, data: TimestepTensors, t: int, method: str, c_short: float,
                   t_days: float, W, l2_reg: float, q_floor: float, training: bool, device):
    """Loss for one base date (all its drugs). Returns (loss, task, lam, capped) or None."""
    vmask = data.valid[t]
    if vmask.sum() < 2:
        return None
    vm = torch.from_numpy(vmask).to(device)
    mu, sigma, d_mu, d_ls = model(
        torch.log1p(torch.from_numpy(data.x_seq[t])).to(device),
        torch.from_numpy(data.x_static[t]).to(device),
        torch.from_numpy(data.drug[t]).to(device),
        torch.from_numpy(data.mu_prior[t]).to(device),
        torch.from_numpy(data.sigma_prior[t]).to(device),
    )
    y = torch.from_numpy(data.y[t]).to(device)
    reg = (d_mu[vm] ** 2 + d_ls[vm] ** 2).mean()
    if method == "pto":
        task = nll_loss(mu[vm], sigma[vm], y[vm])
        return task + l2_reg * reg, task, 0.0, False

    uses_budget = method in ("budget_aware", "quantile_shift")
    prices = data.price[t].astype(np.float64)
    lam, capped = 0.0, False
    if uses_budget and training:
        lam, capped = budget.solve_lambda_train(
            mu.detach().cpu().numpy()[vmask], sigma.detach().cpu().numpy()[vmask],
            prices[vmask], c_short, t_days, W, q_floor=q_floor)
    hold = budget.holding_cost(prices, lam, t_days)
    q = budget.critical_ratio(prices, lam, c_short, t_days)
    z = torch.tensor(norm.ppf(q), dtype=torch.float32, device=device)
    s = _reorder_point_torch(mu, sigma, z)
    hold_t = torch.tensor(hold, dtype=torch.float32, device=device)
    task = newsvendor_loss(s[vm], y[vm], hold_t[vm], c_short)
    loss = task + l2_reg * reg

    # The IFT correction differentiates lam* as the root of g. At the q_floor cap
    # lam is not that root and does not move with the forecast, so no correction.
    if method == "budget_aware" and training and lam > 1e-12 and not capped:
        alpha_n = ift_alpha(
            s[vm].detach().cpu().numpy().astype(np.float64),
            sigma[vm].detach().cpu().numpy().astype(np.float64),
            data.y[t][vmask].astype(np.float64), prices[vmask], hold[vmask],
            q[vmask], c_short, t_days)
        p_t = torch.tensor(prices[vmask], dtype=torch.float32, device=device)
        s_ift = _reorder_point_torch(mu[vm], sigma[vm], z[vm].detach())
        correction = (alpha_n * (p_t * s_ift).mean()).clamp(-CORRECTION_CLIP, CORRECTION_CLIP)
        loss = loss + correction
    return loss, task, lam, capped


def train_epoch(model, data: TimestepTensors, method: str, c_short: float, t_days: float,
                W: float | None, opt=None, l2_reg: float = 0.01, grad_clip: float = GRAD_CLIP,
                q_floor: float = 0.01, timesteps_per_update: int = TIMESTEPS_PER_UPDATE,
                device=None) -> dict:
    """One pass over all base dates in random order (opt=None: evaluate only).

    Each optimizer step averages the loss over a mini-batch of
    `timesteps_per_update` base dates; each base date keeps its own lam*,
    since bisection needs the full cross-drug vector of that day.
    Returns the mean task loss and, for budget methods, how often lam* was
    positive and how often the q_floor cap was active.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    uses_budget = method in ("budget_aware", "quantile_shift")
    if uses_budget and W is None:
        raise ValueError(f"{method} needs a budget W")
    device = device or next(model.parameters()).device
    training = opt is not None
    model.train(training)
    order = list(range(len(data.dates)))
    if training:
        random.shuffle(order)
    batches = [order[i:i + timesteps_per_update] for i in range(0, len(order), timesteps_per_update)]

    total, steps, binding, capped = 0.0, 0, 0, 0
    with (torch.enable_grad() if training else torch.no_grad()):
        for batch in batches:
            losses = []
            for t in batch:
                out = _timestep_loss(model, data, t, method, c_short, t_days, W,
                                     l2_reg, q_floor, training, device)
                if out is None:
                    continue
                loss, task, lam, was_capped = out
                losses.append(loss)
                total += float(task.item())
                steps += 1
                binding += lam > 0
                capped += was_capped
            if training and losses:
                opt.zero_grad()
                torch.stack(losses).mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

    return {
        "loss": total / max(steps, 1),
        "binding_rate": binding / max(steps, 1) if uses_budget else 0.0,
        "capped_rate": capped / max(steps, 1) if uses_budget else 0.0,
    }
