"""Minority augmentation methods. Each returns real training data plus
synthetic rows for the minority classes, raised to `target` rows per class.
Synthetic rows pass through the fixed protocol repair (repair.py), as in
common practice; their constraint validity is recorded separately (RQ4)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CONTINUOUS, DISCRETE
from .repair import repair

COLS = CONTINUOUS + DISCRETE


def _need(train, minority, target):
    cnt = train["label"].value_counts()
    return {c: max(0, target - int(cnt.get(c, 0))) for c in minority}


def ros(train, minority, target, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for c, k in _need(train, minority, target).items():
        g = train[train["label"] == c]
        if k and len(g):
            parts.append(g.iloc[rng.integers(len(g), size=k)])
    return pd.concat(parts, ignore_index=True) if parts else train.iloc[:0]


def smotenc(train, minority, target, seed=0):
    from imblearn.over_sampling import SMOTENC
    need = _need(train, minority, target)
    parts = []
    rest = train[~train["label"].isin(minority)]
    anchor = rest.sample(min(5000, len(rest)), random_state=seed)  # SMOTENC needs >1 class
    for c, k in need.items():
        g = train[train["label"] == c]
        if k == 0 or len(g) < 2:
            continue
        d = pd.concat([g, anchor])
        X = d[COLS].copy()
        for col in DISCRETE:
            X[col] = X[col].astype(str)
        sm = SMOTENC(categorical_features=[COLS.index(col) for col in DISCRETE],
                     sampling_strategy={c: len(g) + k}, k_neighbors=min(5, len(g) - 1), random_state=seed)
        Xr, yr = sm.fit_resample(X, d["label"].values)
        new = Xr.iloc[len(d):].copy()
        new["label"] = yr[len(d):]
        parts.append(new)
    if not parts:
        return train.iloc[:0]
    out = pd.concat(parts, ignore_index=True)
    for col in CONTINUOUS:
        out[col] = out[col].astype(float)
    return out


METHODS = {"ros": ros, "smotenc": smotenc}


def augment(train, method, minority, target, seed=0, generator=None):
    """method in none | ros | smotenc | <name of a fitted generator>. A
    generator object must expose sample(label, n) -> DataFrame[COLS]."""
    if method == "none":
        return train.reset_index(drop=True)
    if method in METHODS:
        syn = METHODS[method](train, minority, target, seed)
    else:
        parts = [generator.sample(c, k).assign(label=c) for c, k in _need(train, minority, target).items() if k]
        syn = pd.concat(parts, ignore_index=True)
    syn = repair(syn) if method != "ros" else syn
    return pd.concat([train, syn.assign(synthetic=True)], ignore_index=True).reset_index(drop=True)
