"""Baselines that need no training (Sec. 5).

- Heuristic: reorder point = maximum daily demand over the past 60 days
  (including day T), with greedy allocation when the budget binds.
- Prior: the Scheduled Refill prior itself as the demand distribution,
  with Lagrangian bisection at inference.
"""

from __future__ import annotations

import pandas as pd

from .model import prior_to_log1p

HEURISTIC_WINDOW = 60


def heuristic_reorder_points(df: pd.DataFrame, window: int = HEURISTIC_WINDOW) -> pd.Series:
    """Rolling maximum of daily demand over the past `window` days, per drug."""
    df = df.sort_values(["drug_id", "consumption_date"])
    s = (df.groupby("drug_id")["demand"]
         .transform(lambda x: x.astype(float).rolling(window, min_periods=1).max()))
    return s.reindex(df.index)


def prior_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Add mu_prior / sigma_prior (log1p space) from the refill prior columns."""
    df = df.copy()
    mu, sigma = prior_to_log1p(df["mu_ref"].astype(float).fillna(0.0).clip(lower=0.0).to_numpy(),
                               df["sigma_ref"].astype(float).fillna(0.0).clip(lower=0.0).to_numpy())
    df["mu_prior"], df["sigma_prior"] = mu, sigma
    return df
