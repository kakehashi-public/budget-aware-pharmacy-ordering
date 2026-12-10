"""Rolling simulation (Sec. 5) on actual inventory.

Each simulated day uses the row with consumption_date = T and base_date = T + 1:
the policy sets reorder points s_d for T + 1, orders (s_d - inv_d)^+ subject to the
daily budget W, then demand of day T + 1 is served from inventory. Shortages are
lost sales. Every drug starts from zero inventory on the first simulated day.

Orders never exceed W. For the Lagrangian policies, s_d(lam) tends to 0 as lam
grows, so some lam always meets W in exact arithmetic. With q_d and lam clipped
for numerical safety, a day can still exceed W at the bisection bound; on such
a day every order is scaled down by the same factor to spend exactly W, and the
day is counted in rationed_days.

Cost (paper metric): c_short * total shortage + average daily inventory value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import budget


def _prepare(df: pd.DataFrame, sim_start, sim_end):
    df = df.sort_values(["drug_id", "consumption_date"]).reset_index(drop=True)
    df["demand"] = df["demand"].astype(float)
    df["price"] = df["price"].astype(float)
    df["demand_next"] = df.groupby("drug_id")["demand"].shift(-1)
    sim_start, sim_end = pd.to_datetime(sim_start), pd.to_datetime(sim_end)
    sim = df[(df["base_date"] >= sim_start) & (df["base_date"] <= sim_end)]
    if sim["demand_next"].isna().any():
        raise ValueError("demand on base_date is missing for some simulated rows")
    n_days = (sim_end - sim_start).days + 1
    return sim.sort_values(["base_date", "drug_id"]), n_days


def _serve(inv: dict, drugs, order_qty, demand, prices, totals: dict) -> None:
    """Add orders, serve demand, and accumulate shortage and inventory value."""
    for j, d in enumerate(drugs):
        on_hand = inv[d] + float(order_qty[j])
        shortage = max(0.0, demand[j] - on_hand)
        end_inv = max(0.0, on_hand - demand[j])
        inv[d] = end_inv
        totals["shortage"] += shortage
        totals["inv_value"] += end_inv * prices[j]
        totals["lost_days"] += shortage > 1e-3


def _result(totals: dict, n_days: int, c_short: float, extra: dict) -> dict:
    avg_inv = totals["inv_value"] / n_days
    return {
        "total_cost": c_short * totals["shortage"] + avg_inv,
        "total_shortage": totals["shortage"],
        "avg_daily_inv_value": avg_inv,
        "lost_days": int(totals["lost_days"]),
        **extra,
    }


def simulate_lagrange(df: pd.DataFrame, mu_col: str, sigma_col: str, sim_start, sim_end,
                      c_short: float, t_days: float, W: float | None) -> dict:
    """Policies with a demand distribution (Prior, PtO, Cost-Aware, Budget-Aware).

    mu_col / sigma_col are in log1p space. Each day lam* is found by bisection
    on the actual order value, and s_d = s_d(lam*). If the orders still exceed W
    at the bisection bound, they are scaled down to W (see the module docstring).
    """
    sim, n_days = _prepare(df, sim_start, sim_end)
    inv = {d: 0.0 for d in df["drug_id"].unique()}
    totals = {"shortage": 0.0, "inv_value": 0.0, "lost_days": 0}
    lams, rationed = [], 0
    for _, day in sim.groupby("base_date"):
        drugs = day["drug_id"].to_numpy()
        mu = day[mu_col].to_numpy(np.float64)
        sigma = day[sigma_col].to_numpy(np.float64)
        prices = day["price"].to_numpy(np.float64)
        cur = np.array([inv[d] for d in drugs])
        lam = 0.0 if W is None else budget.solve_lambda_inventory(
            mu, sigma, cur, prices, c_short, t_days, W)
        q = budget.critical_ratio(prices, lam, c_short, t_days)
        order = np.maximum(budget.reorder_point(mu, sigma, q) - cur, 0.0)
        if W is not None:
            value = float((order * prices).sum())
            if value > W * (1.0 + 1e-6):   # beyond the bisection tolerance
                order = order * (W / value)
                rationed += 1
        _serve(inv, drugs, order, day["demand_next"].to_numpy(np.float64), prices, totals)
        lams.append(lam)
    return _result(totals, n_days, c_short, {**lambda_summary(lams), "rationed_days": rationed})


def lambda_summary(lams) -> dict:
    """Distribution of the daily multiplier over the simulated days."""
    lams = np.asarray(lams, dtype=float)
    if lams.size == 0:
        return {"mean_lambda": 0.0, "median_lambda": 0.0, "p90_lambda": 0.0,
                "max_lambda": 0.0, "binding_days": 0.0}
    return {
        "mean_lambda": float(lams.mean()),
        "median_lambda": float(np.median(lams)),
        "p90_lambda": float(np.quantile(lams, 0.9)),
        "max_lambda": float(lams.max()),
        "binding_days": float((lams > 0).mean()),   # share of days the budget binds
    }


def simulate_greedy(df: pd.DataFrame, s_col: str, sim_start, sim_end, c_short: float,
                    W: float | None) -> dict:
    """Policies with fixed reorder points (Heuristic).

    If the desired orders exceed W, the budget is allocated greedily by unit
    price, cheapest first (the most stockout cost c_short averted per yen),
    each drug up to its desired order.
    """
    sim, n_days = _prepare(df, sim_start, sim_end)
    inv = {d: 0.0 for d in df["drug_id"].unique()}
    totals = {"shortage": 0.0, "inv_value": 0.0, "lost_days": 0}
    for _, day in sim.groupby("base_date"):
        drugs = day["drug_id"].to_numpy()
        s = day[s_col].to_numpy(np.float64).clip(min=0.0)
        prices = day["price"].to_numpy(np.float64)
        cur = np.array([inv[d] for d in drugs])
        desired = np.maximum(s - cur, 0.0)
        order = desired.copy()
        if W is not None and float((desired * prices).sum()) > W:
            order = np.zeros_like(desired)
            left = float(W)
            for i in np.argsort(prices, kind="stable"):
                if desired[i] <= 1e-9:
                    continue
                if prices[i] <= 0.0:
                    order[i] = desired[i]
                    continue
                give = min(desired[i], left / prices[i])
                order[i] = give
                left -= give * prices[i]
        _serve(inv, drugs, order, day["demand_next"].to_numpy(np.float64), prices, totals)
    return _result(totals, n_days, c_short, {})
