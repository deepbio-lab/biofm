"""Linear and gradient-boosted probes on frozen embeddings.

Stage 2 of the roadmap and the right first model for almost every question: a
probe over a frozen backbone is cheap, reproducible, and sets the bar that
fine-tuning has to clear before it is worth the GPU hours.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass
class Probe:
    model: object
    scaler: StandardScaler | None
    kind: str

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.model.predict_proba(X)[:, 1]  # type: ignore[attr-defined]


def train_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    kind: str = "logistic",
    seed: int = 0,
) -> Probe:
    """Fit a probe. ``logistic`` for a calibrated linear baseline, ``gbm`` for
    tabular-style non-linearity."""
    if kind == "logistic":
        scaler = StandardScaler().fit(X_train)
        model = LogisticRegression(max_iter=5000, random_state=seed)
        model.fit(scaler.transform(X_train), y_train)
        return Probe(model=model, scaler=scaler, kind=kind)
    if kind == "gbm":
        model = HistGradientBoostingClassifier(random_state=seed)
        model.fit(X_train, y_train)
        return Probe(model=model, scaler=None, kind=kind)
    raise ValueError(f"unknown probe kind {kind!r}; use 'logistic' or 'gbm'")
