import numpy as np
import pytest
import torch

from pharmacy_ordering import budget, objectives
from pharmacy_ordering.model import DemandTransformer

C, T = 800.0, 30.0


def _problem(n=30, seed=2):
    rng = np.random.default_rng(seed)
    mu = rng.uniform(-0.5, 4.0, n)          # includes drugs truncated at s = 0
    sigma = rng.uniform(0.2, 1.2, n)
    prices = np.exp(rng.uniform(np.log(5), np.log(20000), n))
    y = np.floor(np.expm1(rng.normal(mu, sigma).clip(min=0)))
    return mu, sigma, prices, y


def _s(lam, mu, sigma, prices):
    return budget.reorder_point(mu, sigma, budget.critical_ratio(prices, lam, C, T))


def _loss(lam, s, y, prices):
    hold = budget.holding_cost(prices, lam, T)
    return float(np.mean(np.maximum(y - s, 0) + hold / C * np.maximum(s - y, 0)))


def test_ift_alpha_matches_finite_differences():
    """N * alpha_bar = -N (dL/dlam) / (dg~/dlam), both by central differences."""
    mu, sigma, prices, y = _problem()
    lam, eps = 1.5, 1e-5
    n = len(mu)
    s = _s(lam, mu, sigma, prices)
    q = budget.critical_ratio(prices, lam, C, T)
    hold = budget.holding_cost(prices, lam, T)
    got = objectives.ift_alpha(s, sigma, y, prices, hold, q, C, T)

    s_hi, s_lo = _s(lam + eps, mu, sigma, prices), _s(lam - eps, mu, sigma, prices)
    dg = float((prices * (s_hi - s_lo)).sum()) / (2 * eps)
    # dL/dlam with the kink indicators held at lam (as in the analytic form)
    under, over = (y > s).astype(float), (s > y).astype(float)
    ds = (s_hi - s_lo) / (2 * eps)
    dL = float(np.mean(-under * ds + (hold / C) * over * ds + (prices / T / C) * np.maximum(s - y, 0)))
    want = float(np.clip(-dL / (dg / n), -objectives.ALPHA_CLIP, objectives.ALPHA_CLIP))
    assert got == pytest.approx(want, rel=1e-3)


def test_truncated_drugs_have_zero_slope():
    """A drug with s = 0 at lam contributes nothing to dg~/dlam."""
    mu, sigma, prices, y = _problem()
    lam = 3.0
    s = _s(lam, mu, sigma, prices)
    assert (s == 0).any(), "test needs at least one truncated drug"
    eps = 1e-5
    ds = (_s(lam + eps, mu, sigma, prices) - _s(lam - eps, mu, sigma, prices)) / (2 * eps)
    assert np.all(ds[s == 0] == 0)


def test_alpha_sign_raises_cost_of_spend_when_budget_binds():
    """alpha_bar = -(dL/dlam)/(dg~/dlam) with dg~/dlam < 0, so sign(alpha_bar) = sign(dL/dlam)."""
    mu, sigma, prices, y = _problem()
    lam = 1.0
    s = _s(lam, mu, sigma, prices)
    q = budget.critical_ratio(prices, lam, C, T)
    hold = budget.holding_cost(prices, lam, T)
    a = objectives.ift_alpha(s, sigma, y, prices, hold, q, C, T)
    eps = 1e-4
    dL = (_loss(lam + eps, _s(lam + eps, mu, sigma, prices), y, prices)
          - _loss(lam - eps, _s(lam - eps, mu, sigma, prices), y, prices)) / (2 * eps)
    assert np.sign(a) == np.sign(dL)


def _tiny_data(n_drugs=6, n_days=8, seed=0):
    from pharmacy_ordering.data import TimestepTensors
    rng = np.random.default_rng(seed)
    n = n_drugs + 1
    valid = np.zeros((n_days, n), bool)
    valid[:, 1:] = True
    drug = np.tile(np.arange(n), (n_days, 1))
    drug[:, 0] = 0
    return TimestepTensors(
        x_seq=rng.poisson(3, (n_days, n, 60)).astype(np.float32),
        x_static=np.abs(rng.normal(size=(n_days, n, 8))).astype(np.float32),
        drug=drug,
        mu_prior=np.full((n_days, n), 1.0, np.float32),
        sigma_prior=np.full((n_days, n), 0.5, np.float32),
        price=np.exp(rng.uniform(1, 8, (n_days, n))).astype(np.float32),
        y=rng.poisson(3, (n_days, n)).astype(np.float32),
        valid=valid,
        dates=list(range(n_days)),
    )


@pytest.mark.parametrize("method", objectives.METHODS)
def test_train_epoch_runs_and_updates(method):
    torch.manual_seed(0)
    data = _tiny_data()
    model = DemandTransformer(n_drugs=data.drug.max() + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [p.detach().clone() for p in model.parameters()]
    W = 50.0 if method in ("budget_aware", "quantile_shift") else None
    out = objectives.train_epoch(model, data, method, C, T, W, opt=opt)
    assert np.isfinite(out["loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    if W is not None:
        assert out["binding_rate"] > 0


def test_no_ift_correction_at_the_lambda_cap():
    # With a tiny budget lam stops at the q_floor cap, which is not a root of g,
    # so Budget-Aware reduces to the same loss as Quantile-Shift.
    torch.manual_seed(0)
    data = _tiny_data()
    model = DemandTransformer(n_drugs=data.drug.max() + 1)
    out = {m: objectives._timestep_loss(model, data, 0, m, C, T, 1e-6, 0.01, 0.01, True, "cpu")
           for m in ("budget_aware", "quantile_shift")}
    assert out["budget_aware"][3]
    assert out["budget_aware"][0].item() == pytest.approx(out["quantile_shift"][0].item())


def test_budget_method_requires_budget():
    data = _tiny_data()
    model = DemandTransformer(n_drugs=data.drug.max() + 1)
    with pytest.raises(ValueError):
        objectives.train_epoch(model, data, "budget_aware", C, T, None)


def test_training_is_reproducible_on_cpu():
    import random

    def run():
        torch.manual_seed(1)
        random.seed(1)
        np.random.seed(1)
        data = _tiny_data()
        model = DemandTransformer(n_drugs=data.drug.max() + 1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(2):
            objectives.train_epoch(model, data, "budget_aware", C, T, 50.0, opt=opt)
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    assert torch.equal(run(), run())


def test_timestep_minibatch_of_one_matches_single_steps():
    """timesteps_per_update=1 gives one optimizer step per base date."""
    import random
    from pharmacy_ordering.objectives import train_epoch
    calls = {"n": 0}

    class CountingAdam(torch.optim.AdamW):
        def step(self, *a, **k):
            calls["n"] += 1
            return super().step(*a, **k)

    torch.manual_seed(0); random.seed(0)
    data = _tiny_data(n_days=10)
    model = DemandTransformer(n_drugs=data.drug.max() + 1)
    train_epoch(model, data, "cost_aware", C, T, None, opt=CountingAdam(model.parameters()),
                timesteps_per_update=1)
    assert calls["n"] == 10
    calls["n"] = 0
    train_epoch(model, data, "cost_aware", C, T, None, opt=CountingAdam(model.parameters()),
                timesteps_per_update=4)
    assert calls["n"] == 3


def test_select_epoch_picks_best_validation_epoch():
    from pharmacy_ordering.training import TrainConfig, select_epoch
    data = _tiny_data()
    scores = iter([5.0, 3.0, 4.0])          # evaluated at epochs 2, 4, 6

    def make():
        torch.manual_seed(0)
        return DemandTransformer(n_drugs=data.drug.max() + 1)

    res = select_epoch(make, data, "cost_aware", C, T, None, validate=lambda m: next(scores),
                       cfg=TrainConfig(max_epochs=6, eval_every=2))
    assert res.best_epoch == 4 and res.best_score == 3.0
    assert len(res.history) == 6
    assert [r["epoch"] for r in res.history if "val_score" in r] == [2, 4, 6]


def test_fit_retrains_for_best_epoch_on_train_val():
    from pharmacy_ordering import training
    data = _tiny_data()
    seen = []
    orig = training.train_epochs

    def spy(model, d, method, c, t, W, epochs, cfg, on_epoch=None):
        seen.append((d is data, epochs))
        return orig(model, d, method, c, t, W, epochs, cfg, on_epoch)

    training.train_epochs = spy
    try:
        def make():
            torch.manual_seed(0)
            return DemandTransformer(n_drugs=data.drug.max() + 1)
        scores = iter([2.0, 1.0, 1.5])
        trval = _tiny_data(seed=1)
        model, res = training.fit(make, data, trval, "cost_aware", C, T, None,
                                  validate=lambda m: next(scores),
                                  cfg=training.TrainConfig(max_epochs=3, eval_every=1))
    finally:
        training.train_epochs = orig
    assert res.best_epoch == 2
    assert seen == [(True, 3), (False, 2)]   # step 1 on train for 3 epochs, step 2 on train+val for 2
