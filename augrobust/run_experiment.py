"""Main experiment. One JSON line per (dataset, seed, augmentation method).

python -m augrobust.run_experiment --config configs/main.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance
from sklearn.metrics import f1_score

from .advtrain import make_at_hook, tree_adv_round
from .attacks import blackbox, cpgd, pgd_unconstrained
from .augment import augment
from .constraints import attackable, check, feasible

RULES = ["udp_no_tcp_flags", "fwd_pkts_ge_1", "fwd_mean_le_max", "bwd_mean_le_max", "fwd_bytes_le_max_x_pkts",
         "bwd_bytes_le_max_x_pkts", "iat_max_le_duration", "no_bwd_bytes_without_pkts"]
from .data import CONTINUOUS, load_flows, time_split
from .features import FeatureSpace, slog
from .generators import CTGANGen, CWGANGen
from .models import make_model

DEFAULT = dict(data="data/cicids2018", dataset="cse-cic-ids2018", out="results/main.jsonl", seeds=[0],
               methods=["none", "ros", "smotenc", "ctgan", "cwgan", "at", "at+cwgan"],
               models=["mlp", "xgb", "rf"], rhos=[0.1, 0.5, 1.0], eps=[0.1, 0.3], at_rho=0.5,
               benign_cap=50000, major_cap=5000, minority_lt=2000, test_per_class=400, benign_test=20000,
               ctgan_epochs=300, cwgan_iters=4000, bb_queries=200, device="auto")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def per_class(pred_detect, labels):
    s = pd.Series(pred_detect, index=labels.values).groupby(level=0).mean()
    return {k: float(v) for k, v in s.items()}


def synth_quality(aug, train, minority, fs):
    """Per minority class: mean W1 (standardised slog space) between synthetic
    and real rows, and the share of synthetic rows that satisfy every
    constraint of the feasible space (validity + CICFlowMeter identities)."""
    out = {}
    if "synthetic" not in aug:
        return out
    syn = aug[aug["synthetic"] == True]  # noqa: E712
    for c in minority:
        s, r = syn[syn["label"] == c], train[train["label"] == c]
        if len(s) == 0 or len(r) == 0:
            continue
        chk = check(s, s, 0.0)
        zs = (slog(s[CONTINUOUS].astype(float).values) - fs.mu) / fs.sd
        zr = (slog(r[CONTINUOUS].astype(float).values) - fs.mu) / fs.sd
        out[c] = {"w1": float(np.mean([wasserstein_distance(zr[:, i], zs[:, i]) for i in range(zr.shape[1])])),
                  "valid_rules": float(chk[RULES].all(1).mean()), "identities": float(chk.all(1).mean()),
                  "n": int(len(s))}
    return out


def run(cfg):
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if cfg["device"] == "auto" else cfg["device"]
    done = set()
    if os.path.exists(cfg["out"]):
        for l in open(cfg["out"]):
            r = json.loads(l)
            done.add((r["seed"], r["method"]))
    df = load_flows(cfg["data"])
    df = df[attackable(df)].reset_index(drop=True)
    tr_all, te_all = time_split(df, test_frac=0.3)
    benign = "BENIGN"
    for seed in cfg["seeds"]:
        t_seed = time.time()
        torch.manual_seed(seed)
        cnt = tr_all["label"].value_counts()
        minority = sorted(c for c in cnt.index if c != benign and cnt[c] < cfg["minority_lt"])
        caps = {c: (cfg["benign_cap"] if c == benign else cfg["major_cap"]) for c in cnt.index}
        sh = tr_all.sample(frac=1, random_state=seed)
        tr = pd.concat([sh[sh["label"] == c].head(k) for c, k in caps.items()], ignore_index=True)
        classes = sorted(tr["label"].unique())
        cid = {c: i for i, c in enumerate(classes)}
        bid = cid[benign]
        fs = FeatureSpace(tr)
        te = te_all[te_all["label"].isin(classes)]
        at = te[te["label"] != benign].sample(frac=1, random_state=seed)
        at = at.groupby("label", group_keys=False).head(cfg["test_per_class"]).reset_index(drop=True)
        tb = te[te["label"] == benign]
        tb = tb.sample(min(cfg["benign_test"], len(tb)), random_state=seed).reset_index(drop=True)
        clean = pd.concat([tb, at], ignore_index=True)
        Xa, Xc, yc = fs(at), fs(clean), clean["label"].map(cid).values
        log(f"seed {seed}: train {len(tr)}, attack set {len(at)}, minority {minority}")

        # attacker's surrogate: an independent MLP on the un-augmented data
        sur = make_model("mlp", len(classes), seed=seed + 1000, device=dev).fit(fs(tr), tr["label"].map(cid).values)
        transfer = {rho: cpgd(sur, fs, at, bid, rho, seed=seed, device=dev) for rho in cfg["rhos"]}

        gens = {}
        mino_rows = tr[tr["label"].isin(minority)]
        need_gen = {m.split("+")[-1] for m in cfg["methods"]} & {"ctgan", "cwgan"}
        for g in sorted(need_gen):
            t0 = time.time()
            gens[g] = (CTGANGen(epochs=cfg["ctgan_epochs"], seed=seed, cuda=dev == "cuda") if g == "ctgan"
                       else CWGANGen(iters=cfg["cwgan_iters"], seed=seed, device=dev)).fit(mino_rows)
            log(f"  {g} fitted in {time.time()-t0:.0f}s")

        for method in cfg["methods"]:
            if (seed, method) in done:
                continue
            t0 = time.time()
            base = {"at": "none"}.get(method, method[3:] if method.startswith("at+") else method)
            aug = augment(tr, base, minority, cfg["minority_lt"], seed=seed, generator=gens.get(base))
            X, y = fs(aug), aug["label"].map(cid).values
            is_at = method.startswith("at")
            row = {"dataset": cfg["dataset"], "seed": seed, "method": method, "n_train": int(len(aug)),
                   "minority": minority, "synth_quality": synth_quality(aug, tr, minority, fs), "models": {}}
            for mn in cfg["models"]:
                fac = lambda: make_model(mn, len(classes), seed=seed, device=dev)  # noqa: E731
                if mn == "mlp":
                    hook = make_at_hook(aug, fs, y, bid, cfg["at_rho"], seed=seed, device=dev) if is_at else None
                    mdl = fac().fit(X, y, adv_hook=hook)
                else:
                    mdl = tree_adv_round(fac, aug, fs, y, bid, cfg["at_rho"], seed=seed) if is_at else fac().fit(X, y)
                pc = mdl.predict(Xc)
                r = {"macro_f1": float(f1_score(yc, pc, average="macro")),
                     "benign_fpr": float((pc[yc == bid] != bid).mean()),
                     "clean": per_class(mdl.predict(Xa) != bid, at["label"])}
                for rho in cfg["rhos"]:
                    det = {}
                    xb = blackbox(mdl.predict, fs, at, bid, rho, queries=cfg["bb_queries"], seed=seed)
                    det["blackbox"] = mdl.predict(fs(xb)) != bid
                    det["transfer"] = mdl.predict(fs(transfer[rho])) != bid
                    if mn == "mlp":
                        xw = cpgd(mdl, fs, at, bid, rho, seed=seed, device=dev)
                        assert feasible(at, xw, rho).all()
                        det["cpgd"] = mdl.predict(fs(xw)) != bid
                    det["worst"] = np.logical_and.reduce(list(det.values()))
                    for k, v in det.items():
                        r[f"{k}_rho{rho}"] = per_class(v, at["label"])
                if mn == "mlp":
                    for eps in cfg["eps"]:
                        xu = pgd_unconstrained(mdl, fs, at, bid, eps, device=dev)
                        r[f"free_eps{eps}"] = per_class(mdl.predict(fs(xu)) != bid, at["label"])
                        r[f"free_eps{eps}_feasible"] = float(feasible(at, xu, 1e9).mean())
                row["models"][mn] = r
            row["seconds"] = time.time() - t0
            with open(cfg["out"], "a") as f:
                f.write(json.dumps(row) + "\n")
            mm = row["models"].get("mlp", {})
            wk = "worst_rho" + str(cfg["rhos"][-1])
            mino = lambda d: np.mean([d[c] for c in minority if c in d])  # noqa: E731
            log(f"  seed {seed} {method:9s} {row['seconds']:.0f}s  mlp clean-min {mino(mm.get('clean', {})):.3f} "
                f"{wk}-min {mino(mm.get(wk, {})):.3f}")
        log(f"seed {seed} done in {time.time()-t_seed:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[], help="key=json overrides")
    a = ap.parse_args()
    cfg = dict(DEFAULT)
    if a.config:
        cfg.update(json.load(open(a.config)))
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    os.makedirs(os.path.dirname(cfg["out"]) or ".", exist_ok=True)
    run(cfg)
