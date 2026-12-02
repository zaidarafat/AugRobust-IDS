"""Checks of the feasible space on real flows (run: python -m pytest -q tests)."""
import numpy as np, pandas as pd, pytest
from augrobust.data import load_flows
from augrobust.constraints import (attackable, apply_controls, identity_controls, project, check, feasible,
                                   budget_caps, N_CTRL, MUTABLE, IMMUTABLE)

@pytest.fixture(scope="module", params=["data/cicids2018", "data/cicids2017"])
def x0(request):
    d = load_flows(request.param)
    d = d.sample(min(40000, len(d)), random_state=0).reset_index(drop=True)
    ok = attackable(d)
    assert ok.mean() > 0.999
    return d[ok].reset_index(drop=True)

def test_real_flows_feasible_at_rho0(x0):
    c = check(x0, x0, 0.0)
    bad = (~c).mean()
    assert c.all(1).mean() > 0.999, bad[bad > 0]

def test_identity_controls_reproduce(x0):
    x = apply_controls(x0, identity_controls(x0, 0.5), 0.5)
    for col in MUTABLE:
        assert np.allclose(x[col], x0[col], rtol=1e-6, atol=1.0), col

@pytest.mark.parametrize("rho", [0.1, 0.5, 1.0])
def test_random_controls_always_feasible(x0, rho):
    u = np.random.default_rng(1).random((len(x0), N_CTRL))
    assert feasible(x0, apply_controls(x0, u, rho), rho).all()

@pytest.mark.parametrize("rho", [0.1, 1.0])
def test_projection_feasible_and_idempotent(x0, rho):
    rng = np.random.default_rng(2)
    x = x0.copy()
    for c in IMMUTABLE[2:] + MUTABLE:            # wild, unconstrained noise
        x[c] = x0[c].astype(float) * np.exp(rng.normal(0, 1, len(x0)))
    p1 = project(x0, x, rho)
    assert feasible(x0, p1, rho).all()
    p2 = project(x0, p1, rho)
    for c in MUTABLE:
        assert np.allclose(p1[c], p2[c], rtol=1e-6, atol=1e-3), c

def test_unconstrained_noise_is_mostly_infeasible(x0):
    rng = np.random.default_rng(3)
    x = x0.copy()
    for c in IMMUTABLE[2:] + MUTABLE:
        x[c] = x0[c].astype(float) * np.exp(rng.normal(0, 0.1, len(x0)))
    assert feasible(x0, x, 1.0).mean() < 0.05

def test_torch_twin_matches_numpy(x0):
    import torch
    from augrobust.attacks import _t_apply, _t
    from augrobust.data import CONTINUOUS
    rho = 0.5
    u = np.random.default_rng(4).random((len(x0), N_CTRL))
    caps = budget_caps(x0, rho)
    u[:, 0] = np.floor(u[:, 0] * caps[:, 0] + 0.5) / np.maximum(caps[:, 0], 1)  # integer dn
    a = apply_controls(x0, u, rho)[CONTINUOUS].to_numpy(float)
    b = _t_apply(_t(x0[CONTINUOUS].to_numpy(float), "cpu"),
                 _t((x0["protocol"].astype(str) == "6").to_numpy(float), "cpu"),
                 _t(caps, "cpu"), _t(u, "cpu")).double().numpy()
    assert np.allclose(a, b, rtol=1e-4, atol=1e-2)
