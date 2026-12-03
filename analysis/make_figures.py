"""Figures 1 and 2 of the paper from results/kaggle/*.jsonl (plain matplotlib).

python analysis/make_figures.py   -> figures/fig_clean_vs_robust.png, figures/fig_budget_curves.png
"""
import glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(ROOT, "results", "kaggle", "*.jsonl"))) for l in open(f) if l.strip()]
rec = [(r["dataset"], r["seed"], r["method"], mn, k, np.mean([x[c] for c in r["minority"] if c in x]))
       for r in rows for mn, v in r["models"].items() for k, x in v.items() if isinstance(x, dict)]
S = pd.DataFrame(rec, columns=["ds", "seed", "method", "model", "metric", "det"]).groupby(["ds", "model", "method", "metric"]).det.mean()
METHODS = ["none", "ros", "smotenc", "ctgan", "cwgan", "at", "at+cwgan"]
LAB = {"none": "None", "ros": "ROS", "smotenc": "SMOTE-NC", "ctgan": "CTGAN", "cwgan": "CWGAN", "at": "AT", "at+cwgan": "AT+CWGAN"}
DS = {"cse-cic-ids2018": "CSE-CIC-IDS2018", "cic-ids2017": "CIC-IDS2017"}
MD = {"mlp": "MLP", "xgb": "XGBoost", "rf": "Random forest"}

# Figure 1: clean vs worst case at rho = 1.0
fig, axes = plt.subplots(3, 2, figsize=(7.2, 6.4), sharex=True, sharey=True)
x = np.arange(len(METHODS))
for j, ds in enumerate(DS):
    for i, m in enumerate(MD):
        ax = axes[i, j]
        c = np.array([S[ds, m, me, "clean"] for me in METHODS]); w = np.array([S[ds, m, me, "worst_rho1.0"] for me in METHODS])
        ax.vlines(x, w, c, color="0.75", lw=1.2, zorder=1)
        ax.scatter(x, c, s=22, facecolor="white", edgecolor="0.35", zorder=2, label="Clean")
        ax.scatter(x, w, s=22, color="#c0392b", zorder=3, label="Under constrained attack")
        ax.axhline(w[0], color="#c0392b", lw=0.6, ls=":"); ax.set_ylim(0.3, 1.04)
        if i == 0: ax.set_title(DS[ds], loc="left")
        if j == 0: ax.set_ylabel(f"{MD[m]}\nminority detection")
for ax in axes[-1]: ax.set_xticks(x, [LAB[me] for me in METHODS], rotation=45, ha="right")
axes[0, 1].legend(loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_clean_vs_robust.png")); plt.close(fig)

# Figure 2: detection vs budget
COL = {"none": "0.2", "ros": "0.55", "smotenc": "0.75", "ctgan": "#1f77b4", "cwgan": "#2ca02c", "at": "#9467bd", "at+cwgan": "#d62728"}
LS = {"ros": "--", "smotenc": ":"}
xs, keys = [0, 0.1, 0.5, 1.0], ["clean", "worst_rho0.1", "worst_rho0.5", "worst_rho1.0"]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey=True)
for j, ds in enumerate(DS):
    for i, m in enumerate(["mlp", "rf"]):
        ax = axes[i, j]
        for me in METHODS:
            ax.plot(xs, [S[ds, m, me, k] for k in keys], ls=LS.get(me, "-"), color=COL[me], marker="o", ms=3, label=LAB[me])
        if i == 0: ax.set_title(DS[ds], loc="left")
        if j == 0: ax.set_ylabel(f"{MD[m]}\nminority detection")
        if i == 1: ax.set_xlabel("Attack budget ρ")
        ax.set_xticks(xs, ["clean", "0.1", "0.5", "1.0"]); ax.set_ylim(0.3, 1.0)
axes[0, 1].legend(loc="lower left", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_budget_curves.png")); plt.close(fig)
print("written", os.listdir(FIG))
