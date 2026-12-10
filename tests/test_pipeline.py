import numpy as np
import pandas as pd
import pytest

from pharmacy_ordering import data, pipeline, synthetic

TINY = synthetic.Preset("tiny", budget_ratio=0.5, c_short=500.0, expensive_share=0.2,
                        expensive_patient_boost=1.0, n_drugs=12, n_patients=80, acute_per_day=2.0)


@pytest.fixture(scope="module")
def raw():
    return synthetic.generate(TINY, seed=3, start="2025-10-01", end="2026-02-28")


def test_generator_is_deterministic(raw):
    again = synthetic.generate(TINY, seed=3, start="2025-10-01", end="2026-02-28")
    for a, b in zip(raw[:3], again[:3]):
        pd.testing.assert_frame_equal(a, b)


def test_generator_schema_and_keys(raw):
    rx, lines, drugs, pharmacy = raw
    assert list(rx.columns) == ["prescription_id", "patient_id", "date", "prescribed_days"]
    assert list(lines.columns) == ["prescription_id", "drug_id", "daily_dose", "days", "qty"]
    assert list(drugs.columns) == ["drug_id", "price"]
    assert rx["prescription_id"].is_unique
    assert set(lines["prescription_id"]) == set(rx["prescription_id"])
    assert set(lines["drug_id"]) <= set(drugs["drug_id"])
    assert rx["prescription_id"].str.fullmatch(r"RX\d{7}").all()
    assert rx["patient_id"].str.fullmatch(r"P\d{6}").all()
    assert drugs["drug_id"].str.fullmatch(r"D\d{4}").all()
    first = rx.drop_duplicates("patient_id")["patient_id"].tolist()
    assert first == [f"P{i:06d}" for i in range(1, len(first) + 1)]
    assert {"c_short", "budget_ratio"} <= set(pharmacy)


def test_prescription_structure(raw):
    rx, lines, drugs, _ = raw
    assert (rx["date"].dt.dayofweek != 6).all()                    # closed on Sundays
    assert (lines["qty"] == lines["daily_dose"] * lines["days"]).all()
    longest = lines.groupby("prescription_id")["days"].max()
    assert (rx.set_index("prescription_id")["prescribed_days"] == longest).all()
    assert not lines.duplicated(["prescription_id", "drug_id"]).any()
    # chronic patients receive several drugs on one prescription
    assert lines.groupby("prescription_id").size().max() > 1


def test_visits_and_panel(raw):
    rx, lines, drugs, _ = raw
    visits = pipeline.to_visits(rx, lines)
    assert len(visits) == len(lines)
    panel = pipeline.daily_panel(visits, drugs, "2025-10-01", "2026-02-28")
    assert len(panel) == len(drugs) * 151
    assert panel["demand"].sum() == lines["qty"].sum()
    panel = pipeline.attach_prior(panel, visits)
    data.clean_panel(panel)                                         # raises on gaps or duplicates


def test_windows_do_not_leak_across_periods():
    periods = pipeline.Periods()
    days = pd.date_range("2024-12-24", "2026-04-30")
    panel = pd.DataFrame({"drug_id": 1, "consumption_date": days,
                          "base_date": days + pd.Timedelta(days=1), "demand": 1.0, "price": 1.0,
                          "mu_ref": 0.0, "sigma_ref": 0.0, "n_active": 0.0})
    idx = data.drug_index(panel)
    tr = data.build_timestep_tensors(pipeline.window(panel, periods.train_start, periods.train_end), idx)
    assert min(tr.dates) == pd.Timestamp(periods.train_start)
    assert max(tr.dates) == pd.Timestamp(periods.train_end)          # last label = day before val
    tv = data.build_timestep_tensors(pipeline.window(panel, periods.train_start, periods.val_end), idx)
    assert max(tv.dates) == pd.Timestamp(periods.val_end)            # never reaches the test month


def test_budget_from_training_period_only():
    periods = pipeline.Periods()
    days = pd.date_range("2025-03-01", "2026-04-30")
    demand = np.where(days > pd.Timestamp(periods.train_end), 1e6, 1.0)   # huge test-period demand
    panel = pd.DataFrame({"drug_id": 1, "consumption_date": days, "demand": demand, "price": 2.0})
    W, w_nat = pipeline.budget_from_data(panel, periods, ratio=0.5)
    assert w_nat == pytest.approx(2.0) and W == pytest.approx(1.0)


def test_resolve_device():
    import torch

    assert pipeline.resolve_device("cpu") == torch.device("cpu")
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert pipeline.resolve_device("auto").type == expected
