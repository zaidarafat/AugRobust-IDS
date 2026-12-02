"""Adversarial training against the constrained threat model.

MLP: in every batch after a warm-up, the malicious rows are attacked with a
short constrained attack in control space (torch twin of the feasible map)
against the current network, and the adversarial rows are added with their
true labels (Madry et al. 2018, with the domain constraints of this study).

Trees: one round of adversarial data augmentation. Hard-label black-box
adversarial versions of malicious training flows are generated against the
first model and the model is refitted on real + adversarial rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .attacks import _t, _t_apply, blackbox
from .constraints import N_CTRL, attackable, budget_caps
from .data import CONTINUOUS


def make_at_hook(train: pd.DataFrame, fs, y: np.ndarray, benign_id: int, rho: float, steps: int = 10,
                 warmup: int = 2, lr: float = 0.3, seed: int = 0, device: str = "cpu"):
    raw = _t(train[CONTINUOUS].to_numpy(float), device)
    tcp = _t((train["protocol"].astype(str) == "6").to_numpy(float), device)
    caps = _t(budget_caps(train, rho), device)
    disc = torch.as_tensor(fs(train)[:, len(CONTINUOUS):], device=device)
    ok = (y != benign_id) & attackable(train)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def hook(clf, idx, ep):
        if ep < warmup:
            return None, None
        sel = idx[ok[idx]]
        if len(sel) == 0:
            return None, None
        net = clf.model
        net.eval()
        s = torch.as_tensor(sel, device=device)
        z = (torch.rand(len(sel), N_CTRL, generator=gen) * 4 - 2).to(device).requires_grad_(True)
        for _ in range(steps):
            xs = torch.cat([fs.t_cont(_t_apply(raw[s], tcp[s], caps[s], torch.sigmoid(z))), disc[s]], 1)
            logits = net(xs)
            other = logits.clone()
            other[:, benign_id] = -1e9
            loss = torch.clamp(other.max(1).values - logits[:, benign_id], min=-2.0).sum()
            g, = torch.autograd.grad(loss, z)
            z = (z - lr * g.sign()).detach().requires_grad_(True)
        with torch.no_grad():
            xa = torch.cat([fs.t_cont(_t_apply(raw[s], tcp[s], caps[s], torch.sigmoid(z))), disc[s]], 1)
        net.train()
        return xa, yt[s]

    return hook


def tree_adv_round(model_factory, train: pd.DataFrame, fs, y: np.ndarray, benign_id: int, rho: float,
                   n_adv: int = 3000, queries: int = 100, seed: int = 0):
    """Fit, attack malicious training flows with the black-box search, refit
    on train + adversarial flows (true labels). Returns the refitted model."""
    m = model_factory().fit(fs(train), y)
    rng = np.random.default_rng(seed)
    cand = np.where((y != benign_id) & attackable(train))[0]
    pick = rng.choice(cand, min(n_adv, len(cand)), replace=False)
    x0 = train.iloc[pick].reset_index(drop=True)
    xa = blackbox(m.predict, fs, x0, benign_id, rho, queries=queries, seed=seed)
    X2 = np.vstack([fs(train), fs(xa)])
    y2 = np.r_[y, y[pick]]
    return model_factory().fit(X2, y2)
