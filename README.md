# AugRobust-IDS

Code and results for the paper
**"Does Synthetic Minority Augmentation Buy Adversarial Robustness? A Feasible-Attack Evaluation of Network Intrusion Detectors"**
(Z. Arafat, M. Ronkin).

The study asks whether synthetic minority augmentation (ROS, SMOTE-NC, CTGAN, a conditional WGAN-GP) makes
network intrusion detectors harder to evade, when the attacker can only make changes it could actually send:
add packets, pad payloads and delay transmission. All other flow features follow from identities that hold exactly
in CICFlowMeter output, so every adversarial example is a feasible flow.

## Main findings

* Clean and robust gains from augmentation are unrelated (Spearman 0.10, p = 0.64, 24 settings).
* Oversampling (ROS, SMOTE-NC) raises clean minority recall a lot but buys little or no robustness.
* Generative augmenters give significant robust gains for random forests on both datasets.
* No unconstrained PGD example was a valid flow; at small budgets unconstrained attacks misrank defences.
* Constrained adversarial training + conditional-GAN augmentation gives the MLP the highest minority detection
  under attack (0.46 -> 0.87 on CSE-CIC-IDS2018, 0.66 -> 0.87 on CIC-IDS2017).

## Layout

| Path | Content |
|---|---|
| `augrobust/constraints.py` | threat model, budget, attacker controls, projection, feasibility checker |
| `augrobust/attacks.py` | constrained PGD in control space, transfer, hard-label black-box search, unconstrained PGD |
| `augrobust/augment.py`, `generators.py` | NONE, ROS, SMOTE-NC, CTGAN, conditional WGAN-GP |
| `augrobust/advtrain.py` | constrained adversarial training (MLP in-loop, one round for trees) |
| `augrobust/models.py`, `features.py` | MLP (torch), XGBoost, random forest; feature encoding |
| `augrobust/run_experiment.py` | full experiment, one JSON line per (dataset, seed, method) |
| `configs/` | configurations of the paper's runs |
| `scripts/kaggle/kaggle_run.py` | Kaggle runner used for the paper (2 x T4) |
| `scripts/pilot.py` | one-seed CPU pilot |
| `tests/` | feasibility tests on real flows (`python -m pytest -q tests`) |
| `results/kaggle/` | per-seed results of all 70 runs |
| `analysis/analyze.py` | statistics and tables of the paper (`results/analysis/`) |
| `figures/` | figures of the paper |

## Data

Corrected CSE-CIC-IDS2018 and CIC-IDS2017 flows (Engelen et al., 2021; Liu et al., 2022) are expected under
`data/cicids2018/` and `data/cicids2017/`; they are not redistributed here. The stratified samples were produced with
the sampling script of the HostDP repository (https://github.com/zaidarafat/HostDP).

## Reproduce

```
pip install torch xgboost scikit-learn pandas scipy statsmodels ctgan imbalanced-learn pytest
python -m pytest -q tests
python -m augrobust.run_experiment --config configs/main_2018.json
python -m augrobust.run_experiment --config configs/main_2017.json
python analysis/analyze.py
```

The conditional WGAN-GP follows the minority augmenter of R.M. Aljubouri, E.M. Abdulhussein, Z.A. Abdulazeez,
*Babylonian Journal of Artificial Intelligence* 2026, 24–45, doi:10.58496/BJAI/2026/011.

License: MIT.
