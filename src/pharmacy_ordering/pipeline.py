"""From raw tables to the paper's evaluation: panel, splits, budget, and per-method runs.

Periods follow the paper: training base dates Mar 2025 - Feb 2026, validation
Mar 2026 (model selection), test Apr 2026 (one-month rolling simulation).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import baselines, data, prior, simulation, training
from .model import DEFAULT_STATIC, SEQ_LEN, DemandTransformer

LEARNED = ("pto", "cost_aware", "budget_aware", "quantile_shift")
ALL_METHODS = ("heuristic", "prior") + LEARNED


@dataclass(frozen=True)
class Periods:
    train_start: str = "2025-03-01"
    train_end: str = "2026-02-28"
    val_start: str = "2026-03-01"
    val_end: str = "2026-03-31"
    test_start: str = "2026-04-01"
    test_end: str = "2026-04-30"


# ── raw tables -> panel ───────────────────────────────────────────────────────

def load_raw(directory: str | Path):
    """Read prescriptions, dispensing, drugs and pharmacy settings.

    Returns (visits, drugs, pharmacy) with visits flattened to one row per
    dispensed drug (see to_visits).
    """
    d = Path(directory)
    prescriptions = pd.read_csv(d / "prescriptions.csv", parse_dates=["date"])
    dispensing = pd.read_csv(d / "dispensing.csv")
    drugs = pd.read_csv(d / "drugs.csv")
    pharmacy = json.loads((d / "pharmacy.json").read_text())
    return to_visits(prescriptions, dispensing), drugs, pharmacy


def to_visits(prescriptions: pd.DataFrame, dispensing: pd.DataFrame) -> pd.DataFrame:
    """Flatten to one row per dispensed drug, the input of the refill prior.

    prescribed_days is the prescription's longest days, as in the paper's prior.
    """
    v = dispensing.merge(prescriptions, on="prescription_id", how="inner")
    v["date"] = pd.to_datetime(v["date"])
    return v[["patient_id", "drug_id", "date", "qty", "prescribed_days", "prescription_id"]]


def daily_panel(visits: pd.DataFrame, drugs: pd.DataFrame, start, end) -> pd.DataFrame:
    """One row per drug and day (zero-demand days included), with base_date = day + 1."""
    days = pd.date_range(start, end)
    demand = visits.groupby(["drug_id", "date"])["qty"].sum()
    idx = pd.MultiIndex.from_product([drugs["drug_id"], days], names=["drug_id", "consumption_date"])
    panel = demand.rename_axis(["drug_id", "consumption_date"]).reindex(idx, fill_value=0)
    panel = panel.rename("demand").astype(float).reset_index()
    panel = panel.merge(drugs[["drug_id", "price"]], on="drug_id", how="left")
    panel["base_date"] = panel["consumption_date"] + pd.Timedelta(days=1)
    return panel


def attach_prior(panel: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    """Add mu_ref / sigma_ref / n_active of the refill prior for each row's base_date."""
    pr = prior.refill_prior(visits, panel["base_date"].unique())
    out = panel.merge(pr, on=["drug_id", "base_date"], how="left")
    out[["mu_ref", "sigma_ref", "n_active"]] = out[["mu_ref", "sigma_ref", "n_active"]].fillna(0.0)
    return out


def budget_from_data(panel: pd.DataFrame, periods: Periods, ratio: float, quantile: float = 0.9):
    """W = r * W_nat, W_nat = 90th percentile of daily prescription value over training days."""
    tr = panel[(panel["consumption_date"] >= periods.train_start)
               & (panel["consumption_date"] <= periods.train_end)]
    daily_value = (tr["demand"] * tr["price"]).groupby(tr["consumption_date"]).sum()
    w_nat = float(daily_value.quantile(quantile))
    return ratio * w_nat, w_nat


def window(panel: pd.DataFrame, first_base, last_base, extra: int = 0) -> pd.DataFrame:
    """Rows needed for base dates first_base..last_base: a SEQ_LEN-day lookback and the
    demand of each base date. `extra` adds rows before the lookback."""
    first = pd.Timestamp(first_base) - pd.Timedelta(days=SEQ_LEN + extra)
    last = pd.Timestamp(last_base)
    return panel[(panel["consumption_date"] >= first) & (panel["consumption_date"] <= last)].copy()


# ── evaluation ────────────────────────────────────────────────────────────────

def _metrics(res: dict, panel: pd.DataFrame, start, end) -> dict:
    period = panel[(panel["consumption_date"] >= start) & (panel["consumption_date"] <= end)]
    units = float(period["demand"].sum())
    value = float((period["demand"] * period["price"]).sum())
    n_days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 1
    monthly_value = value / n_days * 30.0
    return {
        "cost_M": res["total_cost"] / 1e6,
        "stockout_pct": 100.0 * res["total_shortage"] / max(units, 1e-9),
        "months_on_hand": res["avg_daily_inv_value"] / max(monthly_value, 1e-9),
        "mean_lambda": res.get("mean_lambda", float("nan")),
        "median_lambda": res.get("median_lambda", float("nan")),
        "p90_lambda": res.get("p90_lambda", float("nan")),
        "max_lambda": res.get("max_lambda", float("nan")),
        "binding_days": res.get("binding_days", float("nan")),
        "rationed_days": res.get("rationed_days", float("nan")),
    }


# ── methods ───────────────────────────────────────────────────────────────────

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str = "auto") -> torch.device:
    """'auto' picks CUDA when available and the CPU otherwise."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def run_method(method: str, panel: pd.DataFrame, periods: Periods, c_short: float, W: float,
               t_days: float = 30.0, seed: int = 42, cfg: training.TrainConfig | None = None,
               static_names=DEFAULT_STATIC, log=None, device: str | torch.device = "cpu") -> dict:
    """Train (if needed) and evaluate one method on the test month.

    The model is trained on `device`; bisection and simulation run on the CPU.
    """
    test = window(panel, periods.test_start, periods.test_end, extra=1)
    test_rows = (periods.test_start, periods.test_end)
    demand_span = (pd.Timestamp(periods.test_start), pd.Timestamp(periods.test_end))

    if method == "heuristic":
        df = window(panel, periods.test_start, periods.test_end, extra=1)
        df = df.sort_values(["drug_id", "consumption_date"])
        df["s_heuristic"] = baselines.heuristic_reorder_points(df)
        res = simulation.simulate_greedy(df, "s_heuristic", *test_rows, c_short, W)
        return {"method": method, "seed": None, **_metrics(res, panel, *demand_span)}

    if method == "prior":
        df = baselines.prior_distribution(test)
        res = simulation.simulate_lagrange(df, "mu_prior", "sigma_prior", *test_rows, c_short, t_days, W)
        return {"method": method, "seed": None, **_metrics(res, panel, *demand_span)}

    if method not in LEARNED:
        raise ValueError(f"unknown method {method!r}")
    cfg = cfg or training.TrainConfig()
    index = data.drug_index(panel)
    n_drugs = max(index.values()) + 1
    train = data.build_timestep_tensors(window(panel, periods.train_start, periods.train_end),
                                        index, static_names=static_names)
    train_val = data.build_timestep_tensors(window(panel, periods.train_start, periods.val_end),
                                            index, static_names=static_names)
    val_rows = window(panel, periods.val_start, periods.val_end, extra=1)
    train_W = W if method in ("budget_aware", "quantile_shift") else None

    def make_model():
        seed_everything(seed)   # weights are initialized on the CPU, so they match across devices
        return DemandTransformer(n_drugs=n_drugs, static_names=static_names).to(device)

    def validate(model):
        pred = data.predict(model, val_rows, index)
        res = simulation.simulate_lagrange(pred, "mu", "sigma", periods.val_start, periods.val_end,
                                           c_short, t_days, W)
        return res["total_cost"]

    model, fit = training.fit(make_model, train, train_val, method, c_short, t_days, train_W,
                              validate, cfg, log)
    pred = data.predict(model, test, index)
    res = simulation.simulate_lagrange(pred, "mu", "sigma", *test_rows, c_short, t_days, W)
    last = fit.history[-1] if fit.history else {}
    return {"method": method, "seed": seed, "best_epoch": fit.best_epoch,
            "train_binding_rate": last.get("binding_rate", float("nan")),
            "train_capped_rate": last.get("capped_rate", float("nan")),
            **_metrics(res, panel, *demand_span), "history": fit.history}
