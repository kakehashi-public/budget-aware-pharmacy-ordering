import numpy as np
import pandas as pd
import pytest

from pharmacy_ordering import baselines, prior, simulation


def one_drug(demands, price=10.0, start="2026-03-01"):
    dates = pd.date_range(start, periods=len(demands))
    return pd.DataFrame(dict(drug_id=1, consumption_date=dates, base_date=dates + pd.Timedelta(days=1),
                             demand=np.asarray(demands, float), price=price))


def test_greedy_hand_computed():
    # s = 5 each day; days: consumption 03-01..03-04, sim base dates 03-02..03-04 (3 days)
    df = one_drug([0, 4, 7, 2])
    df["s"] = 5.0
    r = simulation.simulate_greedy(df, "s", "2026-03-02", "2026-03-04", c_short=100.0, W=None)
    # day1: order 5, demand(03-02)=4 -> inv 1 ; day2: order 4, demand 7 -> short 2, inv 0 ;
    # day3: order 5, demand 2 -> inv 3. shortage 2, inventory value (1+0+3)*10/3
    assert r["total_shortage"] == pytest.approx(2.0)
    assert r["avg_daily_inv_value"] == pytest.approx(40.0 / 3)
    assert r["total_cost"] == pytest.approx(200.0 + 40.0 / 3)
    assert r["lost_days"] == 1


def test_greedy_respects_budget():
    df = one_drug([0, 4, 7, 2], price=10.0)
    df["s"] = 5.0
    r = simulation.simulate_greedy(df, "s", "2026-03-02", "2026-03-04", c_short=100.0, W=20.0)
    # at most 2 units/day can be ordered
    assert r["total_shortage"] >= 7.0


def test_greedy_funds_cheapest_unit_first():
    # W = 50 cannot cover both orders of 5 units. Drug 2 has the cheaper unit,
    # so it is funded first and its demand of 5 is met.
    a = one_drug([0, 0], price=20.0).assign(drug_id=1)
    b = one_drug([0, 5], price=10.0).assign(drug_id=2)
    df = pd.concat([a, b])
    df["s"] = 5.0
    r = simulation.simulate_greedy(df, "s", "2026-03-02", "2026-03-02", c_short=100.0, W=50.0)
    assert r["total_shortage"] == 0.0


def test_lagrange_unconstrained_matches_fixed_policy():
    df = one_drug([0, 4, 7, 2, 3])
    df["mu"], df["sigma"] = np.log1p(5.0), 0.1
    r = simulation.simulate_lagrange(df, "mu", "sigma", "2026-03-02", "2026-03-05", 100.0, 30.0, None)
    assert r["mean_lambda"] == 0.0
    assert r["rationed_days"] == 0


def test_lagrange_scales_orders_to_budget_when_bisection_cannot():
    # Two confident, high-demand drugs: even at the bisection bound the orders
    # cost far more than W = 1, so every order is scaled down to spend exactly W.
    df = pd.concat([one_drug([0, 0, 0], price=5.0).assign(drug_id=d) for d in (1, 2)])
    df["mu"], df["sigma"] = 4.0, 0.1
    r = simulation.simulate_lagrange(df, "mu", "sigma", "2026-03-02", "2026-03-03", 800.0, 30.0, 1.0)
    assert r["rationed_days"] == 2
    # no demand, so the inventory value is the cumulative spend: 1 then 2
    assert r["avg_daily_inv_value"] == pytest.approx(1.5)


def test_missing_next_day_demand_rejected():
    df = one_drug([0, 4, 7])
    df["s"] = 1.0
    with pytest.raises(ValueError):
        simulation.simulate_greedy(df, "s", "2026-03-02", "2026-03-05", 100.0, None)


def test_heuristic_is_rolling_max_including_today():
    dates = pd.date_range("2026-01-01", periods=5)
    df = pd.DataFrame(dict(drug_id=1, consumption_date=dates, demand=[1.0, 5.0, 2.0, 0.0, 3.0]))
    s = baselines.heuristic_reorder_points(df, window=2)
    np.testing.assert_array_equal(s.to_numpy(), [1, 5, 5, 2, 3])


def _visits():
    # one patient, 28-day prescriptions, always 2 days late, quantity 30
    rows = []
    t = pd.Timestamp("2026-01-01")
    for _ in range(6):
        rows.append(dict(patient_id=1, drug_id=7, date=t, qty=30, prescribed_days=28))
        t = t + pd.Timedelta(days=30)
    return pd.DataFrame(rows)


def test_prior_peaks_on_expected_return_day():
    v = _visits()
    last = v["date"].iloc[3]               # visits before the next one
    expected = last + pd.Timedelta(days=30)
    dates = pd.date_range(expected - pd.Timedelta(days=3), expected + pd.Timedelta(days=3))
    p = prior.refill_prior(v[v["date"] <= last], dates)
    best = p.loc[p["mu_ref"].idxmax(), "base_date"]
    assert best == expected


def test_prior_keeps_fractional_offset():
    # offsets 0 and 1 give mu_delta = 0.5: expected back 28.5 days after the last
    # visit, so days 28 and 29 are equally likely
    v = pd.DataFrame(dict(patient_id=1, drug_id=7, qty=30, prescribed_days=28,
                          date=pd.to_datetime(["2026-01-01", "2026-01-29", "2026-02-27"])))
    last = v["date"].iloc[-1]
    p = prior.refill_prior(v, [last + pd.Timedelta(days=28), last + pd.Timedelta(days=29)])
    assert p["mu_ref"].iloc[0] > 0
    assert p["mu_ref"].iloc[0] == pytest.approx(p["mu_ref"].iloc[1])


def test_prior_ignores_future_visits():
    v = _visits()
    t = v["date"].iloc[3] + pd.Timedelta(days=30)        # expected return after visit 3
    # later visits with different offsets would change the prior if they leaked
    v.loc[4, "date"] = t + pd.Timedelta(days=3)
    v.loc[5, "date"] = v.loc[4, "date"] + pd.Timedelta(days=40)
    past_only = prior.refill_prior(v[v["date"] < t], [t])
    with_future = prior.refill_prior(v, [t])
    assert len(past_only) == 1 and past_only["mu_ref"].iloc[0] > 0
    pd.testing.assert_frame_equal(past_only.reset_index(drop=True), with_future.reset_index(drop=True))
