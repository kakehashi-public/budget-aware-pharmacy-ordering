"""Budget-adjusted quantile, reorder points, and Lagrangian bisection.

Notation follows the paper. With the multiplicative surrogate
h_d(lam) = p_d (1 + lam) / T, the budget-adjusted critical ratio is

    q_d(lam) = c / (c + p_d (1 + lam) / T),

and the reorder point under log(1 + y) ~ N(mu, sigma^2) is

    s_d(lam) = max(0, expm1(mu_d + Phi^{-1}(q_d(lam)) sigma_d)).

The same lam is used at training and inference. lam* is found by bisection:

- at training, on the steady-state order value
  g(lam) = sum_d p_d E[min(y_d, s_d(lam))] - W   (no realized inventory);
- at inference, on the actual order value
  g(lam) = sum_d p_d (s_d(lam) - inv_d)^+ - W.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

Q_EPS = 1e-9          # q is clipped to [Q_EPS, 1 - Q_EPS] before Phi^{-1}
S_LOG_MAX = 13.8      # cap on mu + z sigma in log1p space (= log1p(1e6))
LAM_MAX = 1e8         # upper bound for the bisection bracket
BISECT_ITERS = 60


def holding_cost(prices, lam: float, t_days: float):
    """Effective holding cost h_d(lam) = p_d (1 + lam) / T."""
    return np.asarray(prices, dtype=np.float64) * (1.0 + lam) / t_days


def critical_ratio(prices, lam: float, c_short: float, t_days: float):
    """q_d(lam) = c / (c + h_d(lam)), clipped away from 0 and 1."""
    q = c_short / (c_short + holding_cost(prices, lam, t_days))
    return np.clip(q, Q_EPS, 1.0 - Q_EPS)


def reorder_point(mu, sigma, q):
    """s = max(0, expm1(mu + Phi^{-1}(q) sigma)), with mu, sigma in log1p space."""
    z = norm.ppf(q)
    s_log = np.minimum(np.asarray(mu, dtype=np.float64) + z * np.asarray(sigma, dtype=np.float64), S_LOG_MAX)
    return np.maximum(np.expm1(s_log), 0.0)


def expected_order(mu, sigma, s, q):
    """Steady-state expected order E[min(y, s)] for log(1 + y) ~ N(mu, sigma^2).

    Closed form: E[min(y, s)] = E[y + 1; y < s] + (s + 1) P(y >= s) - 1
                             = e^{mu + sigma^2/2} Phi(z - sigma) + (s + 1)(1 - q) - 1,
    where z = Phi^{-1}(q) is the standardized log1p reorder point.
    """
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    z = norm.ppf(q)
    e_y1 = np.exp(np.minimum(mu + 0.5 * sigma**2, 8.0))   # E[y] + 1, capped as in the paper's runs
    e_min = e_y1 * norm.cdf(z - sigma) + (s + 1.0) * (1.0 - q) - 1.0
    return np.maximum(e_min, 0.0)


def _bisect(total, budget: float) -> float:
    """Smallest lam >= 0 with total(lam) <= budget (total is non-increasing in lam)."""
    if total(0.0) <= budget:
        return 0.0
    hi = 1.0
    while total(hi) > budget and hi < LAM_MAX:
        hi *= 2.0
    lo = 0.0
    for _ in range(BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        if total(mid) > budget:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    return 0.5 * (lo + hi)


def lambda_cap(prices, c_short: float, t_days: float, q_floor: float) -> float:
    """Largest lam keeping q_d(lam) >= q_floor for the most expensive drug."""
    prices = np.asarray(prices, dtype=np.float64)
    prices = prices[prices > 0]
    if prices.size == 0:
        return np.inf
    p_max = prices.max()
    # q = c / (c + p_max (1 + lam) / T) >= q_floor  <=>  lam <= T c (1/q_floor - 1) / p_max - 1
    return max(0.0, t_days * c_short * (1.0 / q_floor - 1.0) / p_max - 1.0)


def solve_lambda_train(mu, sigma, prices, c_short: float, t_days: float, W: float,
                       q_floor: float = 0.01) -> tuple[float, bool]:
    """lam* at training time, on the steady-state order value.

    Returns (lam, capped). lam is capped so that q_d >= q_floor for the most
    expensive drug, which keeps the training signal from collapsing under a
    very tight budget; capped=True means the cap was active, so lam is not a
    root of g and the budget is not met at the cap.
    """
    prices = np.asarray(prices, dtype=np.float64)

    def total(lam: float) -> float:
        q = critical_ratio(prices, lam, c_short, t_days)
        s = reorder_point(mu, sigma, q)
        return float((prices * expected_order(mu, sigma, s, q)).sum())

    lam = _bisect(total, W)
    cap = lambda_cap(prices, c_short, t_days, q_floor)
    if lam > cap:
        return cap, True
    return lam, False


def solve_lambda_inventory(mu, sigma, inventory, prices, c_short: float, t_days: float,
                           W: float) -> float:
    """lam* at inference time, on the actual order value sum_d p_d (s_d - inv_d)^+."""
    prices = np.asarray(prices, dtype=np.float64)
    inventory = np.asarray(inventory, dtype=np.float64)

    def total(lam: float) -> float:
        q = critical_ratio(prices, lam, c_short, t_days)
        s = reorder_point(mu, sigma, q)
        return float((np.maximum(s - inventory, 0.0) * prices).sum())

    return _bisect(total, W)
