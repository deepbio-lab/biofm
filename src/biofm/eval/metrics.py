"""Scoring, with the split manifest as a hard precondition."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from biofm.errors import SplitManifestRequired
from biofm.eval.baselines import composition_baseline, majority_class
from biofm.split.manifest import SplitManifest


@dataclass
class EvaluationResult:
    """A metric is never returned on its own -- it travels with its provenance."""

    auroc: float
    auprc: float
    accuracy: float
    f1: float
    n_train: int
    n_test: int
    split_method: str
    identity_threshold: float
    homology_controlled: bool
    baselines: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"AUROC {self.auroc:.3f} | AUPRC {self.auprc:.3f} | "
            f"acc {self.accuracy:.3f} | F1 {self.f1:.3f}",
            f"split: {self.split_method} at {self.identity_threshold:.0%} identity "
            f"({self.n_train} train / {self.n_test} test)",
        ]
        for name, value in self.baselines.items():
            delta = self.auroc - value
            lines.append(f"baseline {name}: AUROC {value:.3f}  (model {delta:+.3f})")
        lines.extend(f"WARNING: {w}" for w in self.warnings)
        return "\n".join(lines)


def evaluate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    manifest: SplitManifest | None,
    *,
    sequences_train: list[str] | None = None,
    y_train: np.ndarray | None = None,
    sequences_test: list[str] | None = None,
) -> EvaluationResult:
    """Score a prediction. Raises without a manifest -- that is the point.

    The refusal is not configurable. An agent driving this from a chat window
    will otherwise produce a confident number from a random split, and nothing
    downstream will catch it.
    """
    if manifest is None:
        raise SplitManifestRequired()

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= 0.5).astype(int)
    single_class = len(set(y_true.tolist())) < 2

    warnings: list[str] = []
    if not manifest.is_homology_controlled:
        warnings.append(
            f"split method {manifest.method!r} is not homology-controlled; "
            "scores are very likely inflated by sequence similarity."
        )
    if manifest.method == "kmer-minhash":
        warnings.append(
            "k-mer MinHash fallback was used; install MMseqs2 before publishing."
        )
    if manifest.n_clusters < 10:
        warnings.append(
            f"only {manifest.n_clusters} clusters; the split is coarse and the "
            "variance of these estimates is high."
        )
    if single_class:
        warnings.append("test set has a single class; ranking metrics are undefined.")

    baselines: dict[str, float] = {}
    if y_train is not None and not single_class:
        baselines["majority-class"] = majority_class(np.asarray(y_train), y_true)
        if sequences_train and sequences_test:
            baselines["aa-composition"] = composition_baseline(
                sequences_train, np.asarray(y_train), sequences_test, y_true
            )

    return EvaluationResult(
        auroc=float("nan") if single_class else float(roc_auc_score(y_true, y_score)),
        auprc=float("nan") if single_class else float(average_precision_score(y_true, y_score)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        n_train=len(manifest.train_ids),
        n_test=len(manifest.test_ids),
        split_method=manifest.method,
        identity_threshold=manifest.identity_threshold,
        homology_controlled=manifest.is_homology_controlled,
        baselines=baselines,
        warnings=warnings,
    )
