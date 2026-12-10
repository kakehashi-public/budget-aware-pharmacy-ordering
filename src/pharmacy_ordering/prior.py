"""Scheduled Refill prior (Sec. 4).

Patient i, last seen for drug d on day u_i with prescribed day count tau_i, is
expected back on u_i + tau_i + mu_delta_i, where mu_delta_i and sigma_delta_i
are the mean and std of the patient's past visit-timing offsets. For base date
t, a patient expected within +-14 days visits on t with probability

    p_i = Phi((0.5 - z_i) / sigma_delta_i) - Phi((-0.5 - z_i) / sigma_delta_i),
    z_i = (expected return) - t,

and the prior is mu_ref = sum_i p_i v_i, sigma_ref = sqrt(sum_i p_i (1 - p_i) v_i^2),
with v_i the last dispensed quantity.

Visit-timing offsets for base date t use only visits before t, so the prior
never sees future visits.

Input visits frame: patient_id, drug_id, date, qty, prescribed_days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

LOOKBACK_DAYS = 120
ACTIVE_WINDOW_DAYS = 14
DEFAULT_SIGMA_DAYS = 7.0


def _offsets(visits: pd.DataFrame) -> pd.DataFrame:
    """Per visit, the offset of the *next* visit: (next date - date) - prescribed_days.

    The offset becomes known on the next visit's date (known_from).
    """
    v = visits.sort_values(["patient_id", "drug_id", "date"]).copy()
    nxt = v.groupby(["patient_id", "drug_id"])["date"].shift(-1)
    v["offset"] = (nxt - v["date"]).dt.days - v["prescribed_days"]
    v["known_from"] = nxt
    return v.dropna(subset=["offset"])[["patient_id", "drug_id", "known_from", "offset"]]


def refill_prior(visits: pd.DataFrame, base_dates) -> pd.DataFrame:
    """Prior per (drug_id, base_date): mu_ref, sigma_ref, n_active."""
    visits = visits.copy()
    visits["date"] = pd.to_datetime(visits["date"])
    visits["prescribed_days"] = visits["prescribed_days"].astype(int)
    offsets = _offsets(visits)
    out = []
    for t in pd.to_datetime(pd.Index(base_dates)).sort_values():
        win = visits[(visits["date"] >= t - pd.Timedelta(days=LOOKBACK_DAYS)) & (visits["date"] < t)]
        if win.empty:
            continue
        last = (win.sort_values("date").groupby(["patient_id", "drug_id"])
                .agg(last_visit=("date", "max"), pdays=("prescribed_days", "last"),
                     qty=("qty", "last")).reset_index())

        past = offsets[offsets["known_from"] < t]
        stats = (past.groupby(["patient_id", "drug_id"])["offset"]
                 .agg(mu_delta="mean", sigma_delta=lambda x: float(np.std(x, ddof=0)))
                 .reset_index())
        # Patients with no past offset get mu_delta = 0 and the pharmacy's median
        # positive sigma_delta; a single offset keeps sigma_delta = 0 (floored below).
        pos = stats.loc[stats["sigma_delta"] > 0, "sigma_delta"]
        pop_sigma = float(pos.median()) if len(pos) else DEFAULT_SIGMA_DAYS

        last = last.merge(stats, on=["patient_id", "drug_id"], how="left")
        last["mu_delta"] = last["mu_delta"].fillna(0.0)
        last["sigma_delta"] = last["sigma_delta"].fillna(pop_sigma)

        # z = (expected return) - t in days, kept fractional (mu_delta is a mean)
        offset_days = (last["pdays"].astype(float) + last["mu_delta"]).clip(1, 730)
        z = (last["last_visit"] - t).dt.days.astype(float) + offset_days
        active = last[np.abs(z) <= ACTIVE_WINDOW_DAYS].copy()
        if active.empty:
            continue
        z = z[active.index].to_numpy()
        sig = np.maximum(active["sigma_delta"].to_numpy(float), 1e-6)
        p = norm.cdf((0.5 - z) / sig) - norm.cdf((-0.5 - z) / sig)
        v = active["qty"].to_numpy(float)
        active["mu_i"] = p * v
        active["var_i"] = p * (1.0 - p) * v**2
        agg = (active.groupby("drug_id")
               .agg(mu_ref=("mu_i", "sum"), var_ref=("var_i", "sum"), n_active=("patient_id", "count"))
               .reset_index())
        agg["sigma_ref"] = np.sqrt(agg["var_ref"].clip(lower=0))
        agg["base_date"] = t
        out.append(agg[["drug_id", "base_date", "mu_ref", "sigma_ref", "n_active"]])
    if not out:
        return pd.DataFrame(columns=["drug_id", "base_date", "mu_ref", "sigma_ref", "n_active"])
    return pd.concat(out, ignore_index=True)
