"""Demand distribution model: Transformer residual on the Scheduled Refill prior.

Demand is modeled as log(1 + y) ~ N(mu, sigma^2). The network predicts a
residual (delta_mu, delta_log_sigma) around the prior, so with the
zero-initialized heads its output at epoch 0 equals the prior exactly.
All methods (PtO, Cost-Aware, Budget-Aware) share this architecture and
differ only in the training objective.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEQ_LEN = 60
SIGMA_MIN = 0.1  # floor for sigma in log1p space (prior and output)

# Static features available to the model. Each entry: (columns it reads, width,
# transform). "log1p" features are log1p-transformed inside forward(); "cyclic"
# features are sin/cos encodings of the base date.
STATIC_FEATURES = {
    "price":    ("log1p", 1),
    "dow":      ("cyclic", 2),
    "month":    ("cyclic", 2),
    "dom":      ("cyclic", 2),
    "n_active": ("log1p", 1),
}
# The paper's eight static features: unit price, cyclic day-of-week / month /
# day-of-month, and patient count. A subset can be passed as static_names.
DEFAULT_STATIC = ("price", "dow", "month", "dom", "n_active")
_PERIOD = {"dow": 7, "month": 12, "dom": 31}


def static_width(names=DEFAULT_STATIC) -> int:
    return sum(STATIC_FEATURES[n][1] for n in names)


def log1p_indices(names=DEFAULT_STATIC) -> tuple[int, ...]:
    """Positions of the log1p-transformed features in the static vector."""
    out, pos = [], 0
    for n in names:
        kind, width = STATIC_FEATURES[n]
        if kind == "log1p":
            out.append(pos)
        pos += width
    return tuple(out)


def static_features(values: dict, base_date, names=DEFAULT_STATIC) -> list[float]:
    """Static feature vector for one (drug, base date) sample, in raw units.

    values holds the raw per-row columns (price, n_active).
    """
    bd = pd.Timestamp(base_date)
    cal = {"dow": bd.dayofweek, "month": bd.month, "dom": bd.day}
    out: list[float] = []
    for n in names:
        if n not in STATIC_FEATURES:
            raise KeyError(f"unknown static feature {n!r}; choose from {list(STATIC_FEATURES)}")
        if STATIC_FEATURES[n][0] == "cyclic":
            ang = 2 * np.pi * cal[n] / _PERIOD[n]
            out += [np.sin(ang), np.cos(ang)]
        else:
            out.append(float(values[n]))
    return out


def prior_to_log1p(mu_ref: np.ndarray, sigma_ref: np.ndarray):
    """Map the prior from demand units to log1p space by the delta method.

    mu_prior = log1p(mu_ref), sigma_prior = sigma_ref / (1 + mu_ref),
    floored at SIGMA_MIN.
    """
    mu_ref = np.asarray(mu_ref, dtype=np.float64)
    sigma_ref = np.asarray(sigma_ref, dtype=np.float64)
    mu_prior = np.log1p(mu_ref)
    sigma_prior = np.where(mu_ref > 0, sigma_ref / (1.0 + mu_ref), SIGMA_MIN)
    sigma_prior = np.maximum(sigma_prior, SIGMA_MIN)
    return mu_prior.astype(np.float32), sigma_prior.astype(np.float32)


class DemandTransformer(nn.Module):
    """Prior + Transformer residual -> (mu, sigma) in log1p space."""

    def __init__(
        self,
        n_drugs: int,
        seq_len: int = SEQ_LEN,
        static_names=DEFAULT_STATIC,
        id_emb_dim: int = 16,
        d_model: int = 64,
        nhead: int = 4,
        ff: int = 128,
        num_layers: int = 2,
        sigma_min: float = SIGMA_MIN,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.sigma_min = sigma_min
        self.static_names = tuple(static_names)
        self.log_static = log1p_indices(self.static_names)
        static_dim = static_width(self.static_names)
        self.seq_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff,
            batch_first=True, dropout=0.0, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.id_emb = nn.Embedding(n_drugs, id_emb_dim)
        self.shared = nn.Sequential(nn.Linear(d_model + id_emb_dim + static_dim, ff), nn.GELU())
        self.delta_mu_head = nn.Linear(ff, 1)
        self.delta_logsig_head = nn.Linear(ff, 1)
        for head in (self.delta_mu_head, self.delta_logsig_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x_seq, x_static, x_id, mu_prior, sigma_prior):
        """
        x_seq       [B, seq_len]    log1p demand over the past seq_len days
        x_static    [B, static_dim] raw static features (see static_features)
        x_id        [B]             drug index (0 is reserved for padding)
        mu_prior    [B]             prior mean in log1p space
        sigma_prior [B]             prior std in log1p space
        Returns (mu, sigma, delta_mu, delta_log_sigma), each [B].
        """
        h = self.seq_proj(x_seq.unsqueeze(-1)) + self.pos_emb
        h = self.encoder(h).mean(dim=1)
        x_s = x_static.clone()
        for j in self.log_static:
            x_s[:, j] = torch.log1p(x_s[:, j].clamp(min=0))
        z = self.shared(torch.cat([h, self.id_emb(x_id), x_s], dim=1))
        delta_mu = self.delta_mu_head(z).squeeze(1)
        delta_logs = self.delta_logsig_head(z).squeeze(1)
        mu = mu_prior + delta_mu
        sigma = (sigma_prior * torch.exp(delta_logs)).clamp(min=self.sigma_min)
        return mu, sigma, delta_mu, delta_logs
