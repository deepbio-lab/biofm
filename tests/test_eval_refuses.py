"""The central guarantee: no metric without a declared split."""

import numpy as np
import pytest

from biofm.errors import SplitManifestRequired
from biofm.eval.metrics import evaluate
from biofm.split.manifest import SplitManifest


def _manifest(method="mmseqs2"):
    return SplitManifest(
        method=method, identity_threshold=0.3, seed=0, input_path="x.fasta",
        input_sha256="0" * 64, n_sequences=100, n_clusters=40,
        train_ids=[f"t{i}" for i in range(80)],
        test_ids=[f"e{i}" for i in range(20)],
    )


def test_evaluate_refuses_without_manifest():
    y = np.array([0, 1, 0, 1])
    with pytest.raises(SplitManifestRequired):
        evaluate(y, np.array([0.1, 0.9, 0.2, 0.8]), None)


def test_evaluate_warns_on_random_split():
    y = np.array([0, 1, 0, 1])
    res = evaluate(y, np.array([0.1, 0.9, 0.2, 0.8]), _manifest("random"))
    assert res.homology_controlled is False
    assert any("not homology-controlled" in w for w in res.warnings)


def test_baseline_is_reported_alongside_the_score():
    rng = np.random.default_rng(0)
    y_train = rng.integers(0, 2, 40)
    y_test = np.array([0, 1] * 10)
    score = rng.random(20)
    res = evaluate(y_test, score, _manifest(), y_train=y_train)
    assert "majority-class" in res.baselines
    assert "baseline majority-class" in res.summary()


def test_fallback_split_is_flagged():
    y = np.array([0, 1, 0, 1])
    res = evaluate(y, np.array([0.1, 0.9, 0.2, 0.8]), _manifest("kmer-minhash"))
    assert any("MMseqs2" in w for w in res.warnings)
