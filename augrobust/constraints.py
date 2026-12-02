"""Threat model, feasible perturbation space and projection for flow-level
adversarial attacks on intrusion detectors.

Threat model
------------
The attacker controls the client side of a malicious flow and wants it to be
classified as BENIGN while the attack still works. It can therefore only
*add* to what it sends; it cannot remove packets or bytes the attack needs,
and it cannot control what the victim sends back.

Attacker controls (per flow, all non-negative):
  dn    extra forward packets (dummy, zero-payload TCP ACK / empty UDP)
  db    extra forward payload bytes (padding)
  dt    extra delay spread over the flow (microseconds)
  alpha where the new forward max packet length sits inside its feasible range
  beta  where the new max inter-arrival time sits inside its feasible range
  gamma where the new inter-arrival std sits inside its feasible range

Every other feature is either IMMUTABLE (protocol, destination port, backward
direction, SYN/FIN/RST counts, initial windows) or DERIVED from the controls
through identities that hold exactly in CICFlowMeter output (checked on both
CSE-CIC-IDS2018 and CIC-IDS2017: 100% of flows):
  fwd_pkt_len_mean = fwd_bytes / fwd_pkts
  flow_iat_mean    = flow_duration / (fwd_pkts + bwd_pkts - 1)
So any point produced here is a flow that the attacker could actually send.

Budget rho bounds each additive control relative to the original flow:
  dn <= max(1, floor(rho * fwd_pkts)),  db <= rho * max(fwd_bytes, 64 * fwd_pkts),
  dt <= rho * max(flow_duration, 1000 us).
rho = 0 means no change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CONTINUOUS

IMMUTABLE = ["protocol", "dst_port_bucket", "bwd_pkts", "bwd_bytes", "bwd_pkt_len_max",
             "bwd_pkt_len_mean", "syn_cnt", "fin_cnt", "rst_cnt", "psh_cnt",
             "init_fwd_win", "init_bwd_win"]
MUTABLE = ["fwd_pkts", "fwd_bytes", "fwd_pkt_len_max", "fwd_pkt_len_mean", "flow_duration",
           "flow_iat_mean", "flow_iat_std", "flow_iat_max", "ack_cnt"]
assert set(IMMUTABLE[2:] + MUTABLE) == set(CONTINUOUS)

MTU_PAYLOAD = 1500.0
N_CTRL = 6  # dn, db, dt, alpha, beta, gamma


def _arr(df, c):
    return df[c].to_numpy(dtype=float)


def budget_caps(x0: pd.DataFrame, rho: float) -> np.ndarray:
    """Upper bounds of (dn, db, dt) for each flow, shape (n, 3)."""
    nf, bf, dur = _arr(x0, "fwd_pkts"), _arr(x0, "fwd_bytes"), _arr(x0, "flow_duration")
    if rho <= 0:
        return np.zeros((len(x0), 3))
    dn = np.maximum(1.0, np.floor(rho * nf))
    db = rho * np.maximum(bf, 64.0 * nf)
    # never let padding push the mean packet above the length cap
    cap_len = np.maximum(MTU_PAYLOAD, _arr(x0, "fwd_pkt_len_max"))
    db = np.minimum(db, np.maximum(0.0, cap_len * (nf + dn) - bf))
    dt = rho * np.maximum(dur, 1000.0)
    return np.stack([dn, db, dt], 1)


def apply_controls(x0: pd.DataFrame, u: np.ndarray, rho: float) -> pd.DataFrame:
    """Map controls u in [0,1]^6 (fractions of each flow's caps / ranges) to
    the adversarial flow. dn is rounded to an integer here, so the output is
    always feasible; this is also the projection used after a gradient step."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    caps = budget_caps(x0, rho)
    dn = np.floor(u[:, 0] * caps[:, 0] + 0.5)
    db, dt = u[:, 1] * caps[:, 1], u[:, 2] * caps[:, 2]
    nf, bf, m0 = _arr(x0, "fwd_pkts"), _arr(x0, "fwd_bytes"), _arr(x0, "fwd_pkt_len_max")
    nb, dur = _arr(x0, "bwd_pkts"), _arr(x0, "flow_duration")
    imax0, tcp = _arr(x0, "flow_iat_max"), x0["protocol"].astype(str).to_numpy() == "6"

    nf2, bf2, dur2 = nf + dn, bf + db, dur + dt
    mean2 = np.where(nf2 > 0, bf2 / np.maximum(nf2, 1.0), 0.0)
    cap_len = np.maximum(MTU_PAYLOAD, m0)
    lo = np.maximum(m0, mean2)
    hi = np.maximum(lo, np.minimum.reduce([cap_len, m0 + db, np.maximum(bf2, lo)]))
    max2 = lo + u[:, 3] * (hi - lo)
    gaps = np.maximum(nf2 + nb - 1.0, 1.0)
    imean2 = dur2 / gaps
    ilo = imean2
    ihi = np.maximum(ilo, np.minimum(dur2, imax0 + dt))
    imax2 = ilo + u[:, 4] * (ihi - ilo)
    istd2 = np.where(gaps > 1, u[:, 5] * imax2, 0.0)

    out = x0.copy()
    out["fwd_pkts"], out["fwd_bytes"], out["fwd_pkt_len_mean"] = nf2, bf2, mean2
    out["fwd_pkt_len_max"], out["flow_duration"] = max2, dur2
    out["flow_iat_mean"], out["flow_iat_max"], out["flow_iat_std"] = imean2, imax2, istd2
    out["ack_cnt"] = _arr(x0, "ack_cnt") + np.where(tcp, dn, 0.0)
    return out


def identity_controls(x0: pd.DataFrame, rho: float) -> np.ndarray:
    """Controls that reproduce x0 exactly (dn=db=dt=0 and alpha/beta/gamma at
    the flow's own position). Starting point of every attack."""
    u = np.zeros((len(x0), N_CTRL))
    imax = _arr(x0, "flow_iat_max")
    imean = _arr(x0, "flow_iat_mean")
    # with dt=0 the max range is [imean, min(dur, imax0)] = [imean, imax0]
    rng = np.maximum(imax - imean, 1e-12)
    u[:, 4] = np.where(imax - imean > 1e-9, (imax - imean) / rng, 0.0)
    u[:, 5] = np.where(imax > 0, _arr(x0, "flow_iat_std") / np.maximum(imax, 1e-12), 0.0)
    # alpha: with db=0 the range is [m0, m0] so any value reproduces m0
    return np.clip(u, 0, 1)


def project(x0: pd.DataFrame, x: pd.DataFrame, rho: float) -> pd.DataFrame:
    """Nearest-feasible repair of an arbitrary candidate x (e.g. a point from
    an attack that ignored the constraints): read the additive controls off
    x, clip them to the budget, recompute every derived feature. Immutable
    features are reset to x0. Idempotent: project(x0, project(x0, x)) ==
    project(x0, x)."""
    caps = budget_caps(x0, rho)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = lambda d, c: np.where(c > 0, np.clip(d / c, 0, 1), 0.0)
        dn = f(np.round(_arr(x, "fwd_pkts") - _arr(x0, "fwd_pkts")), caps[:, 0])
        db = f(_arr(x, "fwd_bytes") - _arr(x0, "fwd_bytes"), caps[:, 1])
        dt = f(_arr(x, "flow_duration") - _arr(x0, "flow_duration"), caps[:, 2])
    u = np.stack([dn, db, dt, np.zeros(len(x0)), np.zeros(len(x0)), np.zeros(len(x0))], 1)
    tmp = apply_controls(x0, u, rho)          # gives the feasible ranges for alpha/beta/gamma
    m0, mean2 = _arr(x0, "fwd_pkt_len_max"), _arr(tmp, "fwd_pkt_len_mean")
    cap_len = np.maximum(MTU_PAYLOAD, m0)
    lo = np.maximum(m0, mean2)
    hi = np.maximum(lo, np.minimum.reduce([cap_len, m0 + u[:, 1] * caps[:, 1], np.maximum(_arr(tmp, "fwd_bytes"), lo)]))
    u[:, 3] = np.where(hi > lo, np.clip((_arr(x, "fwd_pkt_len_max") - lo) / np.maximum(hi - lo, 1e-12), 0, 1), 0)
    ilo, imax0 = _arr(tmp, "flow_iat_mean"), _arr(x0, "flow_iat_max")
    ihi = np.maximum(ilo, np.minimum(_arr(tmp, "flow_duration"), imax0 + u[:, 2] * caps[:, 2]))
    u[:, 4] = np.where(ihi > ilo, np.clip((_arr(x, "flow_iat_max") - ilo) / np.maximum(ihi - ilo, 1e-12), 0, 1), 0)
    imax2 = ilo + u[:, 4] * (ihi - ilo)
    u[:, 5] = np.where(imax2 > 0, np.clip(_arr(x, "flow_iat_std") / np.maximum(imax2, 1e-12), 0, 1), 0)
    return apply_controls(x0, u, rho)


# ---------------------------------------------------------------- checking
def check(x0: pd.DataFrame, x: pd.DataFrame, rho: float, tol: float = 1e-6) -> pd.DataFrame:
    """Per-flow truth table of every constraint. A flow is feasible iff all
    columns are True."""
    tot = _arr(x, "fwd_pkts") + _arr(x, "bwd_pkts")
    tcpf = x[["syn_cnt", "fin_cnt", "rst_cnt", "psh_cnt", "ack_cnt"]].to_numpy(float)
    rel = lambda a, b: np.abs(a - b) <= tol + 1e-6 * np.abs(b)
    caps = budget_caps(x0, rho)
    r = {
        # protocol validity (the 8 rules of the HostDP paper)
        "udp_no_tcp_flags": ~((x["protocol"].astype(str) == "17").to_numpy() & (tcpf.sum(1) > 0)),
        "fwd_pkts_ge_1": _arr(x, "fwd_pkts") >= 1,
        "fwd_mean_le_max": _arr(x, "fwd_pkt_len_mean") <= _arr(x, "fwd_pkt_len_max") + tol,
        "bwd_mean_le_max": _arr(x, "bwd_pkt_len_mean") <= _arr(x, "bwd_pkt_len_max") + tol,
        "fwd_bytes_le_max_x_pkts": _arr(x, "fwd_bytes") <= _arr(x, "fwd_pkt_len_max") * _arr(x, "fwd_pkts") + tol,
        "bwd_bytes_le_max_x_pkts": _arr(x, "bwd_bytes") <= _arr(x, "bwd_pkt_len_max") * _arr(x, "bwd_pkts") + tol,
        "iat_max_le_duration": _arr(x, "flow_iat_max") <= _arr(x, "flow_duration") + 1.0,
        "no_bwd_bytes_without_pkts": ~((_arr(x, "bwd_pkts") == 0) & (_arr(x, "bwd_bytes") > 0)),
        # CICFlowMeter identities and integrality
        "id_fwd_mean": rel(_arr(x, "fwd_pkt_len_mean"), _arr(x, "fwd_bytes") / np.maximum(_arr(x, "fwd_pkts"), 1)),
        "id_iat_mean": np.abs(_arr(x, "flow_iat_mean") - _arr(x, "flow_duration") / np.maximum(tot - 1, 1))
                       <= 1.0 + 1e-3 * np.abs(_arr(x, "flow_iat_mean")),
        "iat_std_le_max": _arr(x, "flow_iat_std") <= _arr(x, "flow_iat_max") + 1.0,
        "counts_integer": np.all(np.abs(x[["fwd_pkts", "ack_cnt"]].to_numpy(float)
                                        - np.round(x[["fwd_pkts", "ack_cnt"]].to_numpy(float))) < 1e-9, 1),
        "flags_le_pkts": tcpf.max(1) <= tot,
        # threat model: immutables, monotonicity, budget
        "immutable_unchanged": np.all([(x[c].astype(str).to_numpy() == x0[c].astype(str).to_numpy())
                                       if x[c].dtype == object else rel(_arr(x, c), _arr(x0, c))
                                       for c in IMMUTABLE], 0),
        "additive_only": (_arr(x, "fwd_pkts") >= _arr(x0, "fwd_pkts")) & (_arr(x, "fwd_bytes") >= _arr(x0, "fwd_bytes") - tol)
                         & (_arr(x, "flow_duration") >= _arr(x0, "flow_duration") - tol),
        "within_budget": (_arr(x, "fwd_pkts") - _arr(x0, "fwd_pkts") <= caps[:, 0] + tol)
                         & (_arr(x, "fwd_bytes") - _arr(x0, "fwd_bytes") <= caps[:, 1] * (1 + 1e-9) + tol)
                         & (_arr(x, "flow_duration") - _arr(x0, "flow_duration") <= caps[:, 2] * (1 + 1e-9) + tol),
    }
    return pd.DataFrame(r, index=x.index)


def feasible(x0, x, rho) -> np.ndarray:
    return check(x0, x, rho).all(1).to_numpy()


def attackable(x0: pd.DataFrame) -> np.ndarray:
    """Flows that are themselves valid (all rules hold with no change). The
    rest (0.04% in CSE-CIC-IDS2018: CICFlowMeter flows with zero forward
    packets) cannot be the starting point of a feasible attack."""
    return feasible(x0, x0, 0.0)
