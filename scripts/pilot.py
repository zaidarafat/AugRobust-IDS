"""CPU pilot: one seed, CSE-CIC-IDS2018 sample, NONE / ROS / SMOTE-NC,
MLP (white-box) and XGBoost (transfer + black-box), two budgets.
Checks that the pipeline runs end to end and that the effects are large
enough to be worth the full Kaggle run.

usage: python scripts/pilot.py --data data/cicids2018 --out results/pilot
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from augrobust.attacks import blackbox, cpgd, pgd_unconstrained          # noqa: E402
from augrobust.augment import augment                                      # noqa: E402
from augrobust.constraints import attackable, feasible                     # noqa: E402
from augrobust.data import load_flows, time_split                          # noqa: E402
from augrobust.features import FeatureSpace                                # noqa: E402
from augrobust.models import make_model                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/cicids2018")
ap.add_argument("--out", default="results/pilot")
ap.add_argument("--methods", default="none,ros,smotenc")
ap.add_argument("--rhos", default="0.1,1.0")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--benign_cap", type=int, default=50000)
ap.add_argument("--major_cap", type=int, default=5000)
ap.add_argument("--minority_lt", type=int, default=2000)
ap.add_argument("--test_per_class", type=int, default=400)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()

df = load_flows(a.data)
df = df[attackable(df)].reset_index(drop=True)
tr, te = time_split(df, test_frac=0.3)
benign = "BENIGN"
cnt = tr["label"].value_counts()
minority = sorted(c for c in cnt.index if c != benign and cnt[c] < a.minority_lt)
caps = {c: (a.benign_cap if c == benign else a.major_cap) for c in cnt.index}
sh = tr.sample(frac=1, random_state=a.seed)
tr = pd.concat([sh[sh["label"] == c].head(k) for c, k in caps.items()], ignore_index=True)
classes = sorted(tr["label"].unique())
cid = {c: i for i, c in enumerate(classes)}
bid = cid[benign]
fs = FeatureSpace(tr)
# attack set: malicious test flows of every class seen in training
at = te[te["label"].isin(classes) & (te["label"] != benign)]
at = (at.sample(frac=1, random_state=a.seed).groupby("label", group_keys=False)
        .head(a.test_per_class).reset_index(drop=True))
Xte_ben = fs(te[te["label"] == benign].sample(min(20000, (te["label"] == benign).sum()), random_state=a.seed))
print(f"train {len(tr)}  attack set {len(at)}  minority {minority}", flush=True)


def per_class_detect(pred, labels):
    det = pred != bid
    s = pd.Series(det, index=labels.values).groupby(level=0).mean()
    return {k: float(v) for k, v in s.items()}


def summary(det):
    mino = [det[c] for c in minority if c in det]
    majo = [det[c] for c in det if c not in minority]
    return {"minority": float(np.mean(mino)), "majority": float(np.mean(majo)), "per_class": det}


res = {"minority": minority, "classes": classes, "runs": {}}
for m in a.methods.split(","):
    aug = augment(tr, m, minority, target=a.minority_lt, seed=a.seed)
    X, y = fs(aug), aug["label"].map(cid).values
    mlp = make_model("mlp", len(classes), seed=a.seed).fit(X, y)
    xgb = make_model("xgb", len(classes), seed=a.seed).fit(X, y)
    Xa = fs(at)
    r = {"n_train": len(aug)}
    for name, mdl in (("mlp", mlp), ("xgb", xgb)):
        r[name] = {"clean": summary(per_class_detect(mdl.predict(Xa), at["label"])),
                   "benign_fpr": float((mdl.predict(Xte_ben) != bid).mean())}
    for rho in map(float, a.rhos.split(",")):
        xa = cpgd(mlp, fs, at, bid, rho, seed=a.seed)
        assert feasible(at, xa, rho).all()
        r["mlp"][f"cpgd_rho{rho}"] = summary(per_class_detect(mlp.predict(fs(xa)), at["label"]))
        r["xgb"][f"transfer_rho{rho}"] = summary(per_class_detect(xgb.predict(fs(xa)), at["label"]))
        xb = blackbox(xgb.predict, fs, at, bid, rho, seed=a.seed)
        assert feasible(at, xb, rho).all()
        r["xgb"][f"blackbox_rho{rho}"] = summary(per_class_detect(xgb.predict(fs(xb)), at["label"]))
        xbm = blackbox(mlp.predict, fs, at, bid, rho, seed=a.seed)
        r["mlp"][f"blackbox_rho{rho}"] = summary(per_class_detect(mlp.predict(fs(xbm)), at["label"]))
        # headline: per-flow worst case over every attack run on that model
        for mn, mdl, cands in (("mlp", mlp, (xa, xbm)), ("xgb", xgb, (xa, xb))):
            still = np.logical_and.reduce([mdl.predict(fs(c)) != bid for c in cands])
            r[mn][f"worst_rho{rho}"] = summary(per_class_detect(np.where(still, -1, bid), at["label"]))
    for eps in (0.1, 0.3):
        xu = pgd_unconstrained(mlp, fs, at, bid, eps)
        r["mlp"][f"pgd_free_eps{eps}"] = summary(per_class_detect(mlp.predict(fs(xu)), at["label"]))
        r["mlp"][f"pgd_free_eps{eps}"]["feasible_frac"] = float(feasible(at, xu, 1e9).mean())
    res["runs"][m] = r
    print(f"[{m}] {time.time()-t0:.0f}s  " + "  ".join(
        f"{mn}:{k}={v['minority']:.3f}/{v['majority']:.3f}" for mn in ("mlp", "xgb")
        for k, v in r[mn].items() if isinstance(v, dict) and "minority" in v), flush=True)

res["seconds"] = time.time() - t0
json.dump(res, open(os.path.join(a.out, f"pilot_seed{a.seed}.json"), "w"), indent=1)
print("done", res["seconds"])
