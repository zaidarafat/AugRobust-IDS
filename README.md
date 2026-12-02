# AugRobust-IDS

Does synthetic minority augmentation buy adversarial robustness in network intrusion detection?

This repository holds the code for the study: a threat model in which the attacker can only *add* to a malicious
flow (extra packets, padding, delay), a feasible perturbation space built on identities that hold exactly in
CICFlowMeter output, constrained white-box / transfer / black-box evasion attacks, the unconstrained reference
attack, and the augmentation methods compared.

* `augrobust/constraints.py` — threat model, budget, feasible controls, projection, constraint checker
* `augrobust/attacks.py` — constrained PGD in control space, unconstrained PGD, black-box search
* `augrobust/augment.py` — NONE, ROS, SMOTE-NC (generators plug in through `augment(..., generator=)`)
* `augrobust/models.py` — torch MLP, XGBoost, random forest
* `tests/` — constraint tests on real flows of both datasets (`python -m pytest -q tests`)
* `scripts/pilot.py` — one-seed CPU pilot

Data: flow samples of corrected CSE-CIC-IDS2018 and CIC-IDS2017 are expected under `data/` (not distributed here;
see the HostDP repository for the sampling script).

License: MIT.

## Full run

`python -m augrobust.run_experiment --config configs/main_2018.json` (and `main_2017.json`); on Kaggle use
`scripts/kaggle/kaggle_run.py`. Methods: none, ros, smotenc, ctgan, cwgan, at, at+cwgan; models: MLP, XGBoost,
random forest; attacks per budget rho in {0.1, 0.5, 1.0}: constrained PGD (MLP), transfer from an independent
surrogate MLP, hard-label black-box search, and their per-flow worst case; unconstrained PGD as the reference.
