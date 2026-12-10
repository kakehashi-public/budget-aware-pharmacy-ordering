import numpy as np
import pandas as pd
import pytest
import torch

from pharmacy_ordering import data as D
from pharmacy_ordering.model import SEQ_LEN, DemandTransformer, prior_to_log1p


def panel(n_drugs=3, n_days=70, start="2026-01-01"):
    dates = pd.date_range(start, periods=n_days)
    rows = []
    for d in range(1, n_drugs + 1):
        for k, t in enumerate(dates):
            rows.append(dict(drug_id=d * 10, consumption_date=t, base_date=t + pd.Timedelta(days=1),
                             demand=float(100 * d + k), price=50.0 * d,
                             mu_ref=2.0, sigma_ref=1.0, n_active=3.0))
    return pd.DataFrame(rows)


def test_window_ends_at_T_and_label_is_next_day():
    df = panel()
    idx = D.drug_index(df)
    tt = D.build_timestep_tensors(df, idx)
    d = idx[10]
    t = 0
    # first sample: window = days 0..59 (demand 100..159), label = day 60 (160)
    np.testing.assert_array_equal(tt.x_seq[t, d], np.arange(100, 160, dtype=np.float32))
    assert tt.y[t, d] == 160.0
    assert tt.dates[t] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=60)  # base_date of day 59
    assert len(tt.dates) == 70 - SEQ_LEN  # last row has no label


def test_labels_never_exceed_last_day():
    df = panel()
    tt = D.build_timestep_tensors(df, D.drug_index(df))
    assert tt.y.max() == 100 * 3 + 69


def test_duplicate_days_rejected():
    df = panel()
    with pytest.raises(ValueError, match="duplicated"):
        D.clean_panel(pd.concat([df, df.iloc[:5]]))


def test_gaps_rejected():
    df = panel()
    with pytest.raises(ValueError, match="contiguous"):
        D.clean_panel(df.drop(index=30))


def test_base_date_must_be_next_day():
    df = panel()
    df.loc[0, "base_date"] = df.loc[0, "consumption_date"]
    with pytest.raises(ValueError, match="base_date"):
        D.clean_panel(df)


def test_decimal_and_object_columns_are_cast():
    from decimal import Decimal
    df = panel()
    df["price"] = df["price"].map(Decimal)
    out = D.clean_panel(df)
    assert out["price"].dtype == np.float64


def test_prior_to_log1p_delta_method_and_floor():
    mu, sig = prior_to_log1p(np.array([0.0, 3.0, 3.0]), np.array([0.0, 4.0, 0.01]))
    np.testing.assert_allclose(mu, np.log1p([0.0, 3.0, 3.0]), rtol=1e-6)
    np.testing.assert_allclose(sig, [0.1, 1.0, 0.1], rtol=1e-6)


def test_zero_init_model_returns_prior():
    torch.manual_seed(0)
    m = DemandTransformer(n_drugs=5)
    mu_p, sig_p = torch.tensor([0.5, 2.0]), torch.tensor([0.3, 0.05])
    mu, sigma, dmu, dls = m(torch.rand(2, SEQ_LEN), torch.rand(2, 8), torch.tensor([1, 2]), mu_p, sig_p)
    assert torch.equal(mu, mu_p)
    assert torch.allclose(sigma, torch.tensor([0.3, 0.1]))   # floored at sigma_min
    assert torch.all(dmu == 0) and torch.all(dls == 0)


def test_predict_keeps_prior_without_full_window():
    df = panel(n_days=70)
    idx = D.drug_index(df)
    torch.manual_seed(0)
    m = DemandTransformer(n_drugs=max(idx.values()) + 1)
    out = D.predict(m, df, idx)
    assert np.allclose(out["mu"], np.log1p(2.0))   # zero-init: equals prior everywhere
    assert (out["sigma"] >= 0.1).all()


def test_predict_uses_model_window_length():
    df = panel(n_days=70)
    idx = D.drug_index(df)
    m = DemandTransformer(n_drugs=max(idx.values()) + 1, seq_len=30)
    out = D.predict(m, df, idx)
    assert np.allclose(out["mu"], np.log1p(2.0))


def test_default_static_features_match_paper():
    """Paper: 8 static features (price, cyclic dow/month/dom, patient count)."""
    from pharmacy_ordering.model import DEFAULT_STATIC, static_width
    assert static_width(DEFAULT_STATIC) == 8
    v = static_features_example()
    assert len(v) == 8


def static_features_example():
    from pharmacy_ordering.model import static_features
    return static_features({"price": 10.0, "n_active": 2.0}, "2026-04-01")


def test_static_features_selectable():
    from pharmacy_ordering.model import static_features, static_width
    names = ("price", "n_active")
    assert static_width(names) == 2
    df = panel()
    idx = D.drug_index(df)
    tt = D.build_timestep_tensors(df, idx, static_names=names)
    assert tt.x_static.shape[-1] == 2
    m = DemandTransformer(n_drugs=max(idx.values()) + 1, static_names=names)
    out = D.predict(m, df, idx)
    assert len(out) == len(df)
    with pytest.raises(KeyError):
        static_features({"price": 1.0}, "2026-01-01", ("price", "unknown"))
