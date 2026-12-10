"""Synthetic pharmacy data in the same raw form as the paper's records.

Four tables per pharmacy:

    prescriptions  prescription_id (RX0000001...), patient_id (P000001...), date,
                   prescribed_days (longest days on the prescription)
    dispensing     prescription_id, drug_id (D0001...), daily_dose, days, qty = daily_dose * days
    drugs          drug_id, price
    pharmacy       c_short, budget ratio r (W is set from the data, see pipeline)

Demand comes from two sources:

- chronic patients, each on one to eight drugs, who refill all of them on one
  prescription every cycle (14-90 days) and arrive around the due date with a
  patient-specific delay. As-needed drugs are added on some visits for 7-14
  days. Some patients stop coming and new ones arrive, so the refill prior
  misses part of the demand;
- one-off acute prescriptions (one to three drugs for 3-7 days), which the
  prior cannot foresee.

The pharmacy is closed on Sundays (visits move to Monday). Prices are
heavy-tailed: most drugs are cheap and a few specialty drugs are expensive.
The settings are set by hand to imitate general tendencies of pharmacy
dispensing (mostly-zero drug-days, heavy-tailed demand); nothing is fitted to
or taken from real records.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

CYCLES = np.array([14, 28, 30, 56, 84, 90])
CYCLE_P = np.array([0.10, 0.30, 0.15, 0.20, 0.10, 0.15])
MAX_DRUGS = 8


@dataclass(frozen=True)
class Preset:
    name: str
    budget_ratio: float             # r = W / W_nat
    c_short: float                  # stockout penalty (JPY per unit)
    expensive_share: float          # share of drugs that are expensive specialty drugs
    expensive_patient_boost: float  # popularity multiplier for expensive drugs
    price_median: float = 25.0      # median unit price of regular drugs (JPY)
    price_sigma: float = 1.2        # log-scale spread of regular drug prices
    n_drugs: int = 150
    n_patients: int = 600           # chronic patients at any time
    mean_extra_drugs: float = 2.0   # drugs per chronic patient = 1 + Poisson(mean), at most 8
    as_needed_share: float = 0.15   # share of drugs used as needed (added on some visits)
    acute_per_day: float = 10.0     # one-off prescriptions per open day
    churn: float = 0.03             # probability a patient stops after a visit


PRESETS = {
    # tight budget, relatively many prescriptions for expensive drugs
    "tight_expensive": Preset("tight_expensive", budget_ratio=0.8, c_short=1000.0,
                              expensive_share=0.03, expensive_patient_boost=1.0,
                              price_sigma=1.8),
    # loose budget, few expensive drugs
    "loose": Preset("loose", budget_ratio=1.3, c_short=1000.0,
                    expensive_share=0.03, expensive_patient_boost=0.5),
}

START = "2024-12-24"   # first recorded day
END = "2026-04-30"     # last recorded day
WARMUP_DAYS = 120      # patients are simulated before START so cycles are in steady state


def _move_off_sunday(day: pd.Timestamp) -> pd.Timestamp:
    return day + pd.Timedelta(days=1) if day.dayofweek == 6 else day


def generate(preset: Preset | str, seed: int = 0, start: str = START, end: str = END):
    """Return (prescriptions, dispensing, drugs, pharmacy) for one synthetic pharmacy."""
    p = PRESETS[preset] if isinstance(preset, str) else preset
    rng = np.random.default_rng(seed)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    sim_start = start_ts - pd.Timedelta(days=WARMUP_DAYS)

    # drugs: heavy-tailed prices, a few expensive specialty drugs
    n = p.n_drugs
    expensive = rng.random(n) < p.expensive_share
    price = np.where(expensive,
                     np.exp(rng.normal(np.log(3000.0), 0.7, n)),
                     np.exp(rng.normal(np.log(p.price_median), p.price_sigma, n)))
    drug_ids = np.array([f"D{i:04d}" for i in range(1, n + 1)])
    drugs = pd.DataFrame({"drug_id": drug_ids, "price": np.round(np.maximum(price, 1.0), 1)})
    rng.integers(0, 5, n)   # keeps the random sequence in step, so seed 0 reproduces data/synthetic/
    popularity = rng.pareto(1.2, n) + 0.05
    popularity = np.where(expensive, popularity * p.expensive_patient_boost, popularity)
    popularity = popularity / popularity.sum()
    base_dose = rng.choice([1, 2, 3], n, p=[0.5, 0.35, 0.15])     # units per day
    as_needed = rng.random(n) < p.as_needed_share

    rx_rows, line_rows = [], []       # (rx, patient, date, prescribed_days), (rx, drug, dose, days)
    counter = {"rx": 0, "patient": 0}

    def add_prescription(patient, day, lines):
        counter["rx"] += 1
        rx = counter["rx"]
        rx_rows.append((rx, patient, day, max(d for _, _, d in lines)))
        for drug, dose, days in lines:
            line_rows.append((rx, drug, dose, days))

    def new_chronic_patient(first_day: pd.Timestamp):
        counter["patient"] += 1
        patient = counter["patient"]
        k = int(min(1 + rng.poisson(p.mean_extra_drugs), MAX_DRUGS))
        chosen = rng.choice(n, size=k, replace=False, p=popularity)
        dose = {d: int(base_dose[d] * rng.choice([1, 2], p=[0.8, 0.2])) for d in chosen}
        cycle = int(rng.choice(CYCLES, p=CYCLE_P))
        delay_mu = rng.normal(1.0, 1.5)
        delay_sd = rng.uniform(1.0, 4.0)
        day = first_day
        while True:
            day = _move_off_sunday(day)
            if day > end_ts:
                break
            lines = []
            for d in chosen:
                if as_needed[d]:
                    if rng.random() < 0.5:
                        lines.append((drug_ids[d], dose[d], int(min(cycle, rng.choice([7, 14])))))
                else:
                    lines.append((drug_ids[d], dose[d], cycle))
            if lines and day >= start_ts:
                add_prescription(patient, day, lines)
            if rng.random() < p.churn:
                break
            step = cycle + int(round(rng.normal(delay_mu, delay_sd)))
            day = day + pd.Timedelta(days=max(step, 1))

    # initial population, spread over their first cycle
    for _ in range(p.n_patients):
        new_chronic_patient(sim_start + pd.Timedelta(days=int(rng.integers(0, 90))))
    # arrivals that replace churned patients (none without churn)
    if p.churn > 0:
        mean_visits = 1.0 / p.churn
        arrival_rate = p.n_patients / (mean_visits * float(np.dot(CYCLES, CYCLE_P)))
    else:
        arrival_rate = 0.0
    for day in pd.date_range(sim_start, end_ts):
        for _ in range(rng.poisson(arrival_rate)):
            new_chronic_patient(day)

    # one-off acute prescriptions
    for day in pd.date_range(start_ts, end_ts):
        if day.dayofweek == 6:
            continue
        for _ in range(rng.poisson(p.acute_per_day)):
            counter["patient"] += 1
            k = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
            chosen = rng.choice(n, size=k, replace=False, p=popularity)
            days = int(rng.integers(3, 8))
            add_prescription(counter["patient"], day,
                             [(drug_ids[d], int(base_dose[d]), days) for d in chosen])

    rx = pd.DataFrame(rx_rows, columns=["rx", "patient", "date", "prescribed_days"])
    lines = pd.DataFrame(line_rows, columns=["rx", "drug_id", "daily_dose", "days"])
    lines["qty"] = lines["daily_dose"] * lines["days"]

    # generated keys in order of date: RX0000001..., P000001... (first visit)
    rx = rx.sort_values(["date", "patient", "rx"]).reset_index(drop=True)
    rx_key = {r: f"RX{i:07d}" for i, r in enumerate(rx["rx"], start=1)}
    patient_key = {q: f"P{i:06d}" for i, q in enumerate(rx["patient"].drop_duplicates(), start=1)}
    prescriptions = pd.DataFrame({
        "prescription_id": rx["rx"].map(rx_key),
        "patient_id": rx["patient"].map(patient_key),
        "date": rx["date"],
        "prescribed_days": rx["prescribed_days"],
    })
    lines["prescription_id"] = lines["rx"].map(rx_key)
    dispensing = (lines[["prescription_id", "drug_id", "daily_dose", "days", "qty"]]
                  .sort_values(["prescription_id", "drug_id"]).reset_index(drop=True))

    generator = {k: v for k, v in asdict(p).items() if k not in ("name", "budget_ratio", "c_short")}
    pharmacy = {
        "name": p.name,
        "c_short": p.c_short,
        "budget_ratio": p.budget_ratio,
        "start": start,
        "end": end,
        "generator": {"seed": seed, **generator},
    }
    return prescriptions, dispensing, drugs, pharmacy
