"""Statistics and tables of the paper from the per-seed results in results/kaggle/.

python analysis/analyze.py   (writes results/analysis/*.csv and prints the RQ1-RQ4 numbers)
"""
import glob, json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "analysis"); os.makedirs(OUT, exist_ok=True)
rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(ROOT, "results", "kaggle", "*.jsonl"))) for l in open(f) if l.strip()]
rec = [(r["dataset"], r["seed"], r["method"], mn, k, c, c in r["minority"], val)
       for r in rows for mn, v in r["models"].items() for k, x in v.items() if isinstance(x, dict) for c, val in x.items()]
L = pd.DataFrame(rec, columns=["ds", "seed", "method", "model", "metric", "cls", "minority", "det"])
M = L[L.minority]
METHODS = ["none", "ros", "smotenc", "ctgan", "cwgan", "at", "at+cwgan"]
conds = ["clean", "worst_rho0.1", "worst_rho0.5", "worst_rho1.0"]

# Table 3: minority detection, mean +- sd over seeds
seedmean = M[M.metric.isin(conds)].groupby(["ds", "model", "metric", "method", "seed"]).det.mean().reset_index()
t1 = seedmean.groupby(["ds", "model", "metric", "method"]).det.agg(["mean", "std"]).reset_index()
t1.to_csv(os.path.join(OUT, "minority_detection_mean_sd.csv"), index=False)

# paired Wilcoxon on (seed, class) pairs vs none, Holm within dataset x model x condition
tests = []
for (ds, mdl, cond), g in M[M.metric.isin(conds)].groupby(["ds", "model", "metric"]):
    base = g[g.method == "none"].set_index(["seed", "cls"]).det
    for m in METHODS[1:]:
        d = (g[g.method == m].set_index(["seed", "cls"]).det - base).dropna()
        p = wilcoxon(d, zero_method="zsplit").pvalue if (d != 0).any() else 1.0
        tests.append(dict(ds=ds, model=mdl, cond=cond, method=m, n_pairs=len(d), delta=d.mean(),
                          wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=p))
T = pd.DataFrame(tests)
T["p_holm"] = T.groupby(["ds", "model", "cond"]).p.transform(lambda p: multipletests(p, method="holm")[1])
T.to_csv(os.path.join(OUT, "tests_vs_none.csv"), index=False)

# RQ1: clean gain vs robust gain
sm = seedmean.groupby(["ds", "model", "metric", "method"]).det.mean().unstack("metric").reset_index()
base = sm[sm.method == "none"].set_index(["ds", "model"])
sm["d_clean"] = [r.clean - base.loc[(r.ds, r.model), "clean"] for r in sm.itertuples()]
sm["d_rob"] = [r._7 - base.loc[(r.ds, r.model), "worst_rho1.0"] for r in sm.itertuples()]
aug = sm[sm.method.isin(["ros", "smotenc", "ctgan", "cwgan"])]
print("RQ1 Spearman(clean gain, robust gain):", spearmanr(aug.d_clean, aug.d_rob), "n =", len(aug))

# RQ2: unconstrained PGD feasibility and ranking (MLP, all attack classes)
print("RQ2 max feasible fraction of unconstrained points:",
      max(r["models"]["mlp"][k] for r in rows for k in ("free_eps0.1_feasible", "free_eps0.3_feasible")))
A = L[(L.model == "mlp") & L.metric.isin(["clean", "worst_rho1.0", "free_eps0.1", "free_eps0.3"])]
allc = A.groupby(["ds", "method", "metric", "seed"]).det.mean().groupby(["ds", "method", "metric"]).mean().unstack()
for ds in allc.index.levels[0]:
    a = allc.loc[ds]
    print("RQ2", ds, "rank corr eps0.1:", round(spearmanr(a["free_eps0.1"], a["worst_rho1.0"]).statistic, 2),
          "eps0.3:", round(spearmanr(a["free_eps0.3"], a["worst_rho1.0"]).statistic, 2))

# clean cost
pd.DataFrame([(r["dataset"], r["method"], mn, r["seed"], v["benign_fpr"], v["macro_f1"]) for r in rows for mn, v in r["models"].items()],
             columns=["ds", "method", "model", "seed", "fpr", "f1"]).groupby(["ds", "model", "method"])[["fpr", "f1"]].mean() \
    .to_csv(os.path.join(OUT, "table_cost.csv"))

# RQ4: robust gain vs synthetic-data quality (mixed model, random intercept per dataset x class)
Q = pd.DataFrame([(r["dataset"], r["seed"], r["method"], c, v["w1"], v["identities"]) for r in rows for c, v in r["synth_quality"].items()],
                 columns=["ds", "seed", "method", "cls", "w1", "ident"])
Q = Q[Q.method.isin(["ros", "smotenc", "ctgan", "cwgan"])]
W = M[M.metric == "worst_rho1.0"]
b = W[W.method == "none"].set_index(["ds", "model", "seed", "cls"]).det.rename("b")
D = W[W.method.isin(Q.method.unique())].join(b, on=["ds", "model", "seed", "cls"])
D = D.assign(gain=D.det - D.b).merge(Q, on=["ds", "seed", "method", "cls"])
D.to_csv(os.path.join(OUT, "rq4_gain_vs_quality.csv"), index=False)
grp = D["ds"] + "|" + D["cls"]
fit = smf.mixedlm("gain ~ w1 + ident + C(model)", D, groups=grp).fit()
print("RQ4 mixed model, n =", int(fit.nobs), "groups =", grp.nunique()); print(fit.summary().tables[1])
res = fit.resid
from scipy import stats
print("residuals: sd %.3f skew %.2f excess kurtosis %.2f, Shapiro W %.3f p %.2g" % ((res.std(), stats.skew(res), stats.kurtosis(res)) + tuple(stats.shapiro(res))))
print("share of zero gains", round((D.gain == 0).mean(), 3))
ols = smf.ols("gain ~ w1 + ident + C(model)", D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(grp)[0]})
print("OLS with clustered s.e. (Appendix A):"); print(ols.summary().tables[1])
for m, g in D.groupby("model"):
    print("RQ4", m, "Spearman(identity share, gain):", round(stats.spearmanr(g.ident, g.gain).statistic, 3))
