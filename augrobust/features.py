"""Fixed numeric encoding (signed-log, standardised on real training data,
plus one-hot discrete columns) with a differentiable torch twin."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .data import CONTINUOUS, DISCRETE


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


class FeatureSpace:
    def __init__(self, real: pd.DataFrame):
        self.cats = {c: sorted(real[c].astype(str).unique()) for c in DISCRETE}
        z = slog(real[CONTINUOUS].astype(float).values)
        self.mu, self.sd = z.mean(0), z.std(0) + 1e-9
        self.dim = len(CONTINUOUS) + sum(len(v) for v in self.cats.values())

    def __call__(self, df: pd.DataFrame) -> np.ndarray:
        z = (slog(df[CONTINUOUS].astype(float).values) - self.mu) / self.sd
        oh = [np.stack([(df[c].astype(str) == v).values for v in vs], 1).astype(float) * 0.5
              for c, vs in self.cats.items()]
        return np.hstack([z] + oh).astype(np.float32)

    def decode_continuous(self, X: np.ndarray, like: pd.DataFrame) -> pd.DataFrame:
        """Inverse map of the continuous block (for the unconstrained attack)."""
        z = X[:, :len(CONTINUOUS)].astype(float) * self.sd + self.mu
        raw = np.sign(z) * np.expm1(np.abs(z))
        out = like.copy()
        out[CONTINUOUS] = raw
        return out

    # torch: continuous columns only, raw -> standardised
    def t_cont(self, raw: torch.Tensor) -> torch.Tensor:
        mu = torch.as_tensor(self.mu, dtype=raw.dtype, device=raw.device)
        sd = torch.as_tensor(self.sd, dtype=raw.dtype, device=raw.device)
        return (torch.sign(raw) * torch.log1p(torch.abs(raw)) - mu) / sd
