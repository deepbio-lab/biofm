"""Baselines reported alongside every model score.

A model is only interesting relative to something cheap. These are deliberately
trivial: if a protein language model cannot beat amino-acid composition, that
is the finding.
"""

from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

AA = "ACDEFGHIKLMNPQRSTVWY"


def composition_features(sequences: list[str]) -> np.ndarray:
    """Amino-acid frequency vector -- the cheapest honest baseline."""
    out = np.zeros((len(sequences), len(AA)), dtype=np.float32)
    for i, s in enumerate(sequences):
        if not s:
            continue
        for j, aa in enumerate(AA):
            out[i, j] = s.count(aa) / len(s)
    return out


def majority_class(y_train: np.ndarray, y_test: np.ndarray) -> float:
    clf = DummyClassifier(strategy="prior").fit(
        np.zeros((len(y_train), 1)), y_train
    )
    proba = clf.predict_proba(np.zeros((len(y_test), 1)))[:, 1]
    return float(roc_auc_score(y_test, proba)) if len(set(y_test)) > 1 else float("nan")


def composition_baseline(
    seq_train: list[str], y_train: np.ndarray,
    seq_test: list[str], y_test: np.ndarray,
) -> float:
    clf = LogisticRegression(max_iter=2000).fit(composition_features(seq_train), y_train)
    proba = clf.predict_proba(composition_features(seq_test))[:, 1]
    return float(roc_auc_score(y_test, proba)) if len(set(y_test)) > 1 else float("nan")
