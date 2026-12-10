import numpy as np
import pytest
from scipy.stats import norm

from pharmacy_ordering import budget

C, T = 1000.0, 30.0


def test_critical_ratio_at_zero_is_newsvendor():
    p = np.array([10.0, 300.0, 5000.0])
    np.testing.assert_allclose(budget.critical_ratio(p, 0.0, C, T), C / (C + p / T))


def test_critical_ratio_decreases_with_lambda_and_price():
    p = np.array([10.0, 300.0, 5000.0])
    q0, q1 = budget.critical_ratio(p, 0.0, C, T), budget.critical_ratio(p, 2.0, C, T)
    assert np.all(q1 < q0)
    assert np.all(np.diff(q1) < 0)


def test_reorder_point_truncates_at_zero():
    s = budget.reorder_point(np.array([-3.0, 1.0]), np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    assert s[0] == 0.0
    assert s[1] == pytest.approx(np.expm1(1.0))


@pytest.mark.parametrize("mu", [0.2, 2.0, 5.0])
@pytest.mark.parametrize("sigma", [0.3, 1.2])
@pytest.mark.parametrize("q", [0.3, 0.9, 0.999])
def test_expected_order_matches_monte_carlo(mu, sigma, q):
    """E[min(y, s)] for log(1 + y) ~ N(mu, sigma^2), as defined in the paper (y may be in (-1, 0))."""
    rng = np.random.default_rng(0)
    y = np.expm1(rng.normal(mu, sigma, 2_000_000))
    s = budget.reorder_point(np.array([mu]), np.array([sigma]), np.array([q]))
    mc = np.minimum(y, s[0]).mean()
    closed = budget.expected_order(np.array([mu]), np.array([sigma]), s, np.array([q]))[0]
    assert closed == pytest.approx(max(mc, 0.0), rel=5e-3, abs=1e-3)


def _setup(n=40, seed=1):
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.0, 4.0, n)
    sigma = rng.uniform(0.2, 1.5, n)
    prices = np.exp(rng.uniform(np.log(5), np.log(20000), n))
    return mu, sigma, prices


def _train_total(lam, mu, sigma, prices):
    q = budget.critical_ratio(prices, lam, C, T)
    s = budget.reorder_point(mu, sigma, q)
    return float((prices * budget.expected_order(mu, sigma, s, q)).sum())


def test_lambda_train_zero_when_budget_loose():
    mu, sigma, prices = _setup()
    W = _train_total(0.0, mu, sigma, prices) * 1.01
    lam, capped = budget.solve_lambda_train(mu, sigma, prices, C, T, W, q_floor=1e-6)
    assert lam == 0.0 and not capped


def test_lambda_train_meets_budget_when_binding():
    mu, sigma, prices = _setup()
    W = _train_total(0.0, mu, sigma, prices) * 0.6
    lam, capped = budget.solve_lambda_train(mu, sigma, prices, C, T, W, q_floor=1e-6)
    assert lam > 0 and not capped
    assert _train_total(lam, mu, sigma, prices) == pytest.approx(W, rel=1e-4)


def test_lambda_train_monotone_in_budget():
    mu, sigma, prices = _setup()
    base = _train_total(0.0, mu, sigma, prices)
    lams = [budget.solve_lambda_train(mu, sigma, prices, C, T, base * r, q_floor=1e-6)[0]
            for r in (0.3, 0.5, 0.7, 0.9)]
    assert all(a >= b for a, b in zip(lams, lams[1:]))


def test_lambda_train_cap_keeps_q_floor():
    mu, sigma, prices = _setup()
    lam, capped = budget.solve_lambda_train(mu, sigma, prices, C, T, 1.0, q_floor=0.01)
    assert capped
    assert budget.critical_ratio(prices, lam, C, T).min() == pytest.approx(0.01, rel=1e-6)


def test_lambda_inventory_respects_budget():
    mu, sigma, prices = _setup()
    inv = np.zeros_like(mu)

    def spend(lam):
        q = budget.critical_ratio(prices, lam, C, T)
        return float((np.maximum(budget.reorder_point(mu, sigma, q) - inv, 0) * prices).sum())

    W = spend(0.0) * 0.5
    lam = budget.solve_lambda_inventory(mu, sigma, inv, prices, C, T, W)
    assert lam > 0
    assert spend(lam) <= W * (1 + 1e-6)
    assert spend(lam * 0.99) > W


def test_lambda_cap_formula():
    prices = np.array([10.0, 2000.0])
    lam = budget.lambda_cap(prices, C, T, 0.05)
    q = C / (C + 2000.0 * (1 + lam) / T)
    assert q == pytest.approx(0.05)


def test_quantile_matches_inverse_cdf():
    q = np.array([0.2, 0.8])
    s = budget.reorder_point(np.zeros(2), np.ones(2), q)
    np.testing.assert_allclose(np.log1p(s[s > 0]), norm.ppf(q[s > 0]))
