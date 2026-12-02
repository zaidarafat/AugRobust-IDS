"""Generative augmenters, each fitted on the minority-class rows only and
sampled per class.

CTGANGen  CTGAN (Xu et al., NeurIPS 2019) with the class as a discrete
          conditional column (ctgan package).
CWGANGen  conditional WGAN-GP on the encoded flows (signed-log standardised
          continuous columns, Gumbel-softmax discrete columns), one-hot class
          as the condition; the design of the BJAI 2026 minority augmenter
          (Aljubouri et al.).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import CONTINUOUS, DISCRETE

COLS = CONTINUOUS + DISCRETE


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _sexp(y):
    return np.sign(y) * np.expm1(np.abs(y))


class CTGANGen:
    def __init__(self, epochs=300, seed=0, cuda=False):
        self.epochs, self.seed, self.cuda = epochs, seed, cuda

    def fit(self, df: pd.DataFrame):
        from ctgan import CTGAN
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        d = df[COLS + ["label"]].copy()
        for c in CONTINUOUS:  # signed log makes the heavy tails learnable
            d[c] = _slog(d[c].astype(float))
        for c in DISCRETE + ["label"]:
            d[c] = d[c].astype(str)
        self.m = CTGAN(epochs=self.epochs, batch_size=500, pac=10, enable_gpu=self.cuda, verbose=False)
        self.m.fit(d, discrete_columns=DISCRETE + ["label"])
        return self

    def sample(self, label, n):
        out = self.m.sample(n, condition_column="label", condition_value=str(label))
        for c in CONTINUOUS:
            out[c] = _sexp(out[c].astype(float))
        return out[COLS].reset_index(drop=True)


class _G(nn.Module):
    def __init__(self, z, c, d, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z + c, h), nn.BatchNorm1d(h), nn.ReLU(),
                                 nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, z, c):
        return self.net(torch.cat([z, c], 1))


class _D(nn.Module):
    def __init__(self, d, c, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + c, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2),
                                 nn.Linear(h, 1))

    def forward(self, x, c):
        return self.net(torch.cat([x, c], 1))


class CWGANGen:
    def __init__(self, iters=4000, batch=256, zdim=64, n_critic=5, gp=10.0, seed=0, device="cpu"):
        self.iters, self.batch, self.zdim, self.n_critic, self.gp = iters, batch, zdim, n_critic, gp
        self.seed, self.device = seed, device

    def _enc(self, df):
        z = (_slog(df[CONTINUOUS].astype(float).values) - self.mu) / self.sd
        oh = [np.stack([(df[c].astype(str) == v).values for v in vs], 1).astype(float) for c, vs in self.cats.items()]
        return np.hstack([z] + oh).astype(np.float32)

    def _gen_out(self, h, hard=False):
        k = len(CONTINUOUS)
        parts, i = [h[:, :k]], k
        for vs in self.cats.values():
            logits = h[:, i:i + len(vs)]
            parts.append(nn.functional.gumbel_softmax(logits, tau=0.2, hard=hard))
            i += len(vs)
        return torch.cat(parts, 1)

    def fit(self, df: pd.DataFrame):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.cats = {c: sorted(df[c].astype(str).unique()) for c in DISCRETE}
        z = _slog(df[CONTINUOUS].astype(float).values)
        self.mu, self.sd = z.mean(0), z.std(0) + 1e-6
        self.labels = sorted(df["label"].unique())
        X = torch.as_tensor(self._enc(df), device=self.device)
        y = df["label"].map({c: i for i, c in enumerate(self.labels)}).values
        C = torch.eye(len(self.labels), device=self.device)[torch.as_tensor(y, device=self.device)]
        # class-balanced batches: every class equally often, as rare as it is
        w = 1.0 / pd.Series(y).map(pd.Series(y).value_counts()).values
        w = w / w.sum()
        d = X.shape[1]
        self.G = _G(self.zdim, len(self.labels), d).to(self.device)
        D = _D(d, len(self.labels)).to(self.device)
        og = torch.optim.Adam(self.G.parameters(), 1e-4, betas=(0.5, 0.9))
        od = torch.optim.Adam(D.parameters(), 1e-4, betas=(0.5, 0.9))
        for it in range(self.iters):
            for _ in range(self.n_critic):
                idx = torch.as_tensor(rng.choice(len(X), self.batch, p=w), device=self.device)
                xr, c = X[idx], C[idx]
                xf = self._gen_out(self.G(torch.randn(self.batch, self.zdim, device=self.device), c)).detach()
                e = torch.rand(self.batch, 1, device=self.device)
                xi = (e * xr + (1 - e) * xf).requires_grad_(True)
                g, = torch.autograd.grad(D(xi, c).sum(), xi, create_graph=True)
                loss_d = D(xf, c).mean() - D(xr, c).mean() + self.gp * ((g.norm(2, 1) - 1) ** 2).mean()
                od.zero_grad()
                loss_d.backward()
                od.step()
            idx = torch.as_tensor(rng.choice(len(X), self.batch, p=w), device=self.device)
            c = C[idx]
            loss_g = -D(self._gen_out(self.G(torch.randn(self.batch, self.zdim, device=self.device), c)), c).mean()
            og.zero_grad()
            loss_g.backward()
            og.step()
        self.G.eval()
        return self

    @torch.no_grad()
    def sample(self, label, n):
        c = torch.zeros(n, len(self.labels), device=self.device)
        c[:, self.labels.index(label)] = 1
        h = self._gen_out(self.G(torch.randn(n, self.zdim, device=self.device), c), hard=True).cpu().numpy()
        k = len(CONTINUOUS)
        out = pd.DataFrame(_sexp(h[:, :k] * self.sd + self.mu), columns=CONTINUOUS)
        i = k
        for col, vs in self.cats.items():
            out[col] = np.array(vs)[h[:, i:i + len(vs)].argmax(1)]
            i += len(vs)
        return out[COLS]
