"""Per-pharmacy daily panel -> per-timestep tensors for training and inference.

Input frame (one row per drug and consumption day, contiguous days per drug):

    drug_id           str or int
    consumption_date  date      day T
    base_date         date      T + 1, the day the reorder point is for
    demand            float     units dispensed on day T
    price             float     unit price p_d
    mu_ref, sigma_ref float     Scheduled Refill prior for base_date (demand units)
    n_active          float     active patients behind the prior

A sample at row T uses demand on days T-59..T and the prior for T + 1,
and its label is demand on day T + 1 (the next row).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import DEFAULT_STATIC, SEQ_LEN, prior_to_log1p, static_features, static_width

REQUIRED_COLUMNS = (
    "drug_id", "consumption_date", "base_date", "demand",
    "price", "mu_ref", "sigma_ref", "n_active",
)


def clean_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Cast types, fill gaps the way the paper's runs did, sort, and validate."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df.copy()
    for col in ("demand", "price", "mu_ref", "sigma_ref", "n_active"):
        df[col] = pd.to_numeric(df[col].astype(float), errors="coerce")
    df["consumption_date"] = pd.to_datetime(df["consumption_date"])
    df["base_date"] = pd.to_datetime(df["base_date"])
    df["demand"] = df["demand"].fillna(0.0)
    df["price"] = df["price"].fillna(0.0)
    df["mu_ref"] = df["mu_ref"].fillna(0.0).clip(lower=0.0)
    df["sigma_ref"] = df["sigma_ref"].fillna(0.0).clip(lower=0.0)
    df["n_active"] = df["n_active"].fillna(0.0)
    df = df.sort_values(["drug_id", "consumption_date"]).reset_index(drop=True)
    check_panel(df)
    return df


def check_panel(df: pd.DataFrame) -> None:
    """Fail loudly on duplicated or non-contiguous days, which would break the
    60-day windows and the T -> T + 1 alignment."""
    if df.duplicated(["drug_id", "consumption_date"]).any():
        raise ValueError("duplicated (drug_id, consumption_date) rows")
    if not (df["base_date"] - df["consumption_date"] == pd.Timedelta(days=1)).all():
        raise ValueError("base_date must equal consumption_date + 1 day")
    gaps = df.groupby("drug_id")["consumption_date"].diff().dropna()
    if not (gaps == pd.Timedelta(days=1)).all():
        raise ValueError("consumption days must be contiguous per drug")


def drug_index(df: pd.DataFrame) -> dict:
    """Map drug_id to 1..n (0 is reserved for padding)."""
    return {d: i + 1 for i, d in enumerate(sorted(df["drug_id"].unique()))}


@dataclass
class TimestepTensors:
    """All drugs of one pharmacy, stacked per base date. Shapes are [T, N, ...]."""

    x_seq: np.ndarray      # [T, N, seq_len] raw demand
    x_static: np.ndarray   # [T, N, static_width]
    drug: np.ndarray       # [T, N] drug index
    mu_prior: np.ndarray   # [T, N] log1p space
    sigma_prior: np.ndarray
    price: np.ndarray
    y: np.ndarray          # [T, N] demand on base_date
    valid: np.ndarray      # [T, N] bool
    dates: list            # base dates, length T


def build_timestep_tensors(df: pd.DataFrame, index: dict[int, int], seq_len: int = SEQ_LEN,
                           static_names=DEFAULT_STATIC) -> TimestepTensors:
    """Training samples: every row with a full window and a next-day label."""
    df = clean_panel(df)
    n = max(index.values()) + 1
    records = {}
    for drug_id, sub in df.groupby("drug_id"):
        d = index.get(drug_id, 0)
        if d == 0:
            continue
        demand = sub["demand"].to_numpy(np.float32)
        price = sub["price"].to_numpy(np.float32)
        n_act = sub["n_active"].to_numpy(np.float32)
        bdates = sub["base_date"].to_numpy()
        mu_p, sig_p = prior_to_log1p(sub["mu_ref"].to_numpy(), sub["sigma_ref"].to_numpy())
        for i in range(seq_len - 1, len(demand) - 1):
            records[(pd.Timestamp(bdates[i]), d)] = (
                demand[i - seq_len + 1: i + 1],
                np.asarray(static_features({"price": price[i], "n_active": n_act[i]},
                                           bdates[i], static_names), np.float32),
                mu_p[i], sig_p[i], price[i], demand[i + 1],
            )
    dates = sorted({bd for bd, _ in records})
    t_of = {bd: t for t, bd in enumerate(dates)}
    T = len(dates)
    out = TimestepTensors(
        x_seq=np.zeros((T, n, seq_len), np.float32),
        x_static=np.zeros((T, n, static_width(static_names)), np.float32),
        drug=np.zeros((T, n), np.int64),
        mu_prior=np.zeros((T, n), np.float32),
        sigma_prior=np.ones((T, n), np.float32),
        price=np.zeros((T, n), np.float32),
        y=np.zeros((T, n), np.float32),
        valid=np.zeros((T, n), bool),
        dates=dates,
    )
    for (bd, d), (xs, xst, mu, sig, pr, y) in records.items():
        if not (np.isfinite(xs).all() and np.isfinite(xst).all()
                and np.isfinite([mu, sig, pr, y]).all()):
            continue
        t = t_of[bd]
        out.x_seq[t, d], out.x_static[t, d], out.drug[t, d] = xs, xst, d
        out.mu_prior[t, d], out.sigma_prior[t, d] = mu, sig
        out.price[t, d], out.y[t, d], out.valid[t, d] = pr, y, True
    return out


def inference_samples(df: pd.DataFrame, index: dict[int, int], seq_len: int = SEQ_LEN,
                      static_names=DEFAULT_STATIC):
    """Inputs for every row with a full window (no label needed).

    Returns (df_sorted, arrays, row_index); rows without a full window keep the prior.
    """
    df = clean_panel(df)
    xs, xst, dd, mu, sig, rows = [], [], [], [], [], []
    for drug_id, sub in df.groupby("drug_id"):
        d = index.get(drug_id, 0)
        demand = sub["demand"].to_numpy(np.float32)
        price = sub["price"].to_numpy(np.float32)
        n_act = sub["n_active"].to_numpy(np.float32)
        bdates = sub["base_date"].to_numpy()
        mu_p, sig_p = prior_to_log1p(sub["mu_ref"].to_numpy(), sub["sigma_ref"].to_numpy())
        for i in range(seq_len - 1, len(demand)):
            xs.append(demand[i - seq_len + 1: i + 1])
            xst.append(static_features({"price": price[i], "n_active": n_act[i]},
                                       bdates[i], static_names))
            dd.append(d)
            mu.append(mu_p[i])
            sig.append(sig_p[i])
            rows.append(sub.index[i])
    arrays = {
        "x_seq": np.asarray(xs, np.float32).reshape(-1, seq_len),
        "x_static": np.asarray(xst, np.float32).reshape(-1, static_width(static_names)),
        "drug": np.asarray(dd, np.int64),
        "mu_prior": np.asarray(mu, np.float32),
        "sigma_prior": np.asarray(sig, np.float32),
    }
    return df, arrays, np.asarray(rows, np.int64)


def predict(model, df: pd.DataFrame, index: dict[int, int], batch_size: int = 1024,
            mu_col: str = "mu", sigma_col: str = "sigma") -> pd.DataFrame:
    """Add the model's (mu, sigma) in log1p space for every row.

    Rows without a full window of model.seq_len days keep the prior.
    """
    import torch

    from .model import SIGMA_MIN

    df, arrays, rows = inference_samples(df, index, seq_len=model.seq_len,
                                         static_names=model.static_names)
    mu_out, sigma_out = prior_to_log1p(df["mu_ref"].to_numpy(), df["sigma_ref"].to_numpy())
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for s in range(0, len(rows), batch_size):
            e = min(s + batch_size, len(rows))
            mu, sigma, _, _ = model(
                torch.log1p(torch.from_numpy(arrays["x_seq"][s:e])).to(device),
                torch.from_numpy(arrays["x_static"][s:e]).to(device),
                torch.from_numpy(arrays["drug"][s:e]).to(device),
                torch.from_numpy(arrays["mu_prior"][s:e]).to(device),
                torch.from_numpy(arrays["sigma_prior"][s:e]).to(device),
            )
            mu_out[rows[s:e]] = mu.cpu().numpy()
            sigma_out[rows[s:e]] = sigma.cpu().numpy()
    df[mu_col] = mu_out
    df[sigma_col] = np.maximum(sigma_out, SIGMA_MIN)
    return df
