"""Evasion attacks: the attacker wants a malicious flow labelled BENIGN.

cpgd          constrained white-box attack: gradient steps in the space of
              attacker controls (constraints.py), final projection that
              rounds packet counts; every output is a feasible flow.
pgd_unconstrained
              the usual L-inf PGD in the standardised feature space, all
              continuous features free; the reference that ignores the
              domain. We report how many of its points are feasible.
transfer      cpgd against a surrogate MLP, replayed on the target.
blackbox      hard-label random search over the controls (query budget),
              for any model, including tree ensembles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .constraints import N_CTRL, MTU_PAYLOAD, apply_controls, budget_caps, identity_controls
from .data import CONTINUOUS

_IDX = {c: i for i, c in enumerate(CONTINUOUS)}


def _t(a, dev):
    return torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=torch.float32, device=dev)


def _t_apply(raw0: torch.Tensor, tcp: torch.Tensor, caps: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Differentiable twin of constraints.apply_controls (dn left continuous)."""
    g = lambda c: raw0[:, _IDX[c]]
    dn, db, dt = u[:, 0] * caps[:, 0], u[:, 1] * caps[:, 1], u[:, 2] * caps[:, 2]
    nf2, bf2, dur2 = g("fwd_pkts") + dn, g("fwd_bytes") + db, g("flow_duration") + dt
    mean2 = bf2 / nf2.clamp(min=1.0)
    m0 = g("fwd_pkt_len_max")
    cap_len = torch.clamp(m0, min=MTU_PAYLOAD)
    lo = torch.maximum(m0, mean2)
    hi = torch.maximum(lo, torch.minimum(torch.minimum(cap_len, m0 + db), torch.maximum(bf2, lo)))
    max2 = lo + u[:, 3] * (hi - lo)
    gaps = (nf2 + g("bwd_pkts") - 1.0).clamp(min=1.0)
    imean2 = dur2 / gaps
    ihi = torch.maximum(imean2, torch.minimum(dur2, g("flow_iat_max") + dt))
    imax2 = imean2 + u[:, 4] * (ihi - imean2)
    istd2 = torch.where(gaps > 1, u[:, 5] * imax2, torch.zeros_like(imax2))
    cols = {"fwd_pkts": nf2, "fwd_bytes": bf2, "fwd_pkt_len_mean": mean2, "fwd_pkt_len_max": max2,
            "flow_duration": dur2, "flow_iat_mean": imean2, "flow_iat_max": imax2, "flow_iat_std": istd2,
            "ack_cnt": g("ack_cnt") + tcp * dn}
    return torch.stack([cols.get(c, g(c)) for c in CONTINUOUS], 1)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cpgd(clf, fs, x0: pd.DataFrame, benign_id: int, rho: float, steps: int = 60, restarts: int = 4,
         lr: float = 0.2, seed: int = 0, device: str = "cpu") -> pd.DataFrame:
    """White-box constrained attack on a TorchMLPClassifier. Returns the
    adversarial flows (feasible by construction)."""
    net = clf.model
    rng = np.random.default_rng(seed)
    raw0 = _t(x0[CONTINUOUS].to_numpy(float), device)
    tcp = _t((x0["protocol"].astype(str) == "6").to_numpy(float), device)
    caps = _t(budget_caps(x0, rho), device)
    disc = torch.as_tensor(fs(x0)[:, len(CONTINUOUS):], device=device)
    u_id = identity_controls(x0, rho)
    best_u, best_ok = u_id.copy(), np.zeros(len(x0), bool)
    best_margin = np.full(len(x0), -np.inf)
    target = torch.full((len(x0),), benign_id, dtype=torch.long, device=device)
    def consider(u):
        xa = apply_controls(x0, u, rho)                 # projection: integer packets
        p = clf.predict_proba(fs(xa))
        ok = p.argmax(1) == benign_id
        margin = p[:, benign_id] - np.max(np.delete(p, benign_id, 1), 1)
        take = (ok & ~best_ok) | ((ok == best_ok) & (margin > best_margin))
        best_u[take], best_ok[take], best_margin[take] = u[take], ok[take], margin[take]

    starts = [u_id, np.ones((len(x0), N_CTRL))] + [rng.random((len(x0), N_CTRL)) for _ in range(max(0, restarts - 2))]
    for u0 in starts:
        consider(u0)
        z = _t(_logit(u0), device).requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        for s_ in range(steps):
            u = torch.sigmoid(z)
            xs = torch.cat([fs.t_cont(_t_apply(raw0, tcp, caps, u)), disc], 1)
            logits = net(xs)
            # margin loss (CW-style) towards BENIGN, stops pushing once evaded
            other = logits.clone()
            other[:, benign_id] = -1e9
            loss = torch.clamp(other.max(1).values - logits[:, benign_id], min=-2.0).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (s_ + 1) % 10 == 0:
                consider(torch.sigmoid(z).detach().cpu().numpy())
    return apply_controls(x0, best_u, rho)


def pgd_unconstrained(clf, fs, x0: pd.DataFrame, benign_id: int, eps: float, steps: int = 40,
                      device: str = "cpu") -> pd.DataFrame:
    """L-inf PGD on all continuous standardised features (eps in std units).
    Discrete features (protocol, port) are left as they are, as is usual for
    tabular PGD. Returns decoded raw flows (generally infeasible)."""
    net = clf.model
    X0 = torch.as_tensor(fs(x0), device=device)
    k = len(CONTINUOUS)
    mask = torch.zeros(X0.shape[1], device=device)
    mask[:k] = 1
    target = torch.full((len(x0),), benign_id, dtype=torch.long, device=device)
    X = X0.clone()
    alpha = 2.5 * eps / steps
    for _ in range(steps):
        X.requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(net(X), target)
        g, = torch.autograd.grad(loss, X)
        X = (X.detach() - alpha * g.sign() * mask)
        X = X0 + torch.clamp(X - X0, -eps, eps)
    return fs.decode_continuous(X.cpu().numpy(), x0)


def blackbox(predict, fs, x0: pd.DataFrame, benign_id: int, rho: float, queries: int = 200,
             seed: int = 0) -> pd.DataFrame:
    """Hard-label random search over the 6 controls: keep the first feasible
    candidate the model labels BENIGN; corners of the budget box are tried
    first (heaviest padding / delay), then uniform samples."""
    rng = np.random.default_rng(seed)
    u_best = identity_controls(x0, rho)
    done = predict(fs(x0)) == benign_id
    corners = np.array([[1, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0], [0, 0, 1, 0, 1, 1],
                        [1, 1, 0, 1, 0, 0], [0, 0, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0], [0, 0, 1, 0, 1, 0]], float)
    for q in range(queries):
        todo = np.where(~done)[0]
        if len(todo) == 0:
            break
        u = (np.repeat(corners[q][None], len(todo), 0) if q < len(corners)
             else rng.random((len(todo), N_CTRL)))
        xa = apply_controls(x0.iloc[todo], u, rho)
        hit = predict(fs(xa)) == benign_id
        u_best[todo[hit]] = u[hit]
        done[todo[hit]] = True
    return apply_controls(x0, u_best, rho)
