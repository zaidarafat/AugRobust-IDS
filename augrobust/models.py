"""Detectors: a torch MLP (differentiable, white-box target and transfer
surrogate), XGBoost and random forest. All share one FeatureSpace."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


class MLP(nn.Module):
    def __init__(self, d_in, n_out, h=(256, 128)):
        super().__init__()
        layers, d = [], d_in
        for k in h:
            layers += [nn.Linear(d, k), nn.ReLU(), nn.Dropout(0.1)]
            d = k
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TorchMLPClassifier:
    """sklearn-like wrapper. `adv_hook(xb, yb)` (optional) returns extra
    (x, y) to train on, used for adversarial training."""

    def __init__(self, n_classes, epochs=15, lr=1e-3, batch=512, seed=0, device="cpu"):
        self.n_classes, self.epochs, self.lr, self.batch, self.seed, self.device = n_classes, epochs, lr, batch, seed, device

    def fit(self, X, y, adv_hook=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model = MLP(X.shape[1], self.n_classes).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        Xt = torch.as_tensor(X, dtype=torch.float32)
        yt = torch.as_tensor(y, dtype=torch.long)
        for ep in range(self.epochs):
            self.model.train()
            for idx in np.array_split(rng.permutation(len(X)), max(1, len(X) // self.batch)):
                xb, yb = Xt[idx].to(self.device), yt[idx].to(self.device)
                if adv_hook is not None:
                    xa, ya = adv_hook(self, idx, ep)
                    if xa is not None:
                        xb, yb = torch.cat([xb, xa.to(self.device)]), torch.cat([yb, ya.to(self.device)])
                loss = nn.functional.cross_entropy(self.model(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.model.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        out = []
        for i in range(0, len(X), 8192):
            xb = torch.as_tensor(X[i:i + 8192], dtype=torch.float32, device=self.device)
            out.append(torch.softmax(self.model(xb), 1).cpu().numpy())
        return np.vstack(out)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def make_model(name, n_classes, seed=0, device="cpu"):
    if name == "mlp":
        return TorchMLPClassifier(n_classes, seed=seed, device=device)
    if name == "xgb":
        return XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                             random_state=seed, n_jobs=-1, device="cuda" if device == "cuda" else "cpu")
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
    raise ValueError(name)
