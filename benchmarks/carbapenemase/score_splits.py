"""Step 4 -- score the same embeddings under five split strategies.

AMR benchmark: does homology control change what you conclude?

Task: carbapenemase vs cephalosporinase, from protein sequence alone.
Labels are NCBI's curated AMRFinderPlus subclass assignments.

The same embeddings are scored under five split strategies -- random, then
MMseqs2 cluster splits at 90/70/50/30% identity. Everything except the split
is held constant, so any difference in AUROC is attributable to homology
leakage and nothing else.

Five seeds per strategy, because a cluster split over 39 clusters is coarse
and a single draw would be noise.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from biofm.eval.baselines import composition_features
from biofm.eval.metrics import evaluate
from biofm.probe.linear import train_probe
from biofm.seqio.fasta import read_fasta
from biofm.split.manifest import SplitManifest

TEST_FRACTION = 0.30
SEEDS = [0, 1, 2, 3, 4]
THRESHOLDS = ["0.9", "0.7", "0.5", "0.3"]
HERE = os.path.dirname(os.path.abspath(__file__))


def load_clusters(path: str) -> dict[str, str]:
    """MMseqs2 easy-cluster TSV: representative <tab> member."""
    member_to_rep = {}
    with open(path) as fh:
        for line in fh:
            rep, member = line.rstrip("\n").split("\t")
            member_to_rep[member] = rep
    return member_to_rep


def cluster_split(ids: list[str], groups: dict[str, str], seed: int
                  ) -> tuple[list[str], list[str]]:
    """Assign whole groups to one side until the test target is reached."""
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[str]] = {}
    for sid in ids:
        by_group.setdefault(groups.get(sid, sid), []).append(sid)
    keys = list(by_group)
    rng.shuffle(keys)
    target = TEST_FRACTION * len(ids)
    test: list[str] = []
    train: list[str] = []
    for k in keys:
        (test if len(test) < target else train).extend(by_group[k])
    return train, test


def run(tag: str) -> pd.DataFrame:
    npz = np.load(os.path.join(HERE, "data", f"emb_{tag}.npz"), allow_pickle=True)
    ids = [str(x) for x in npz["ids"]]
    emb = npz["embeddings"]
    recs = read_fasta(os.path.join(HERE, "data", "blactamase.fasta"))
    meta = pd.read_csv(os.path.join(HERE, "data", "labels.csv")).set_index("sid")
    y = meta.loc[ids, "label"].to_numpy()
    fam = meta.loc[ids, "gene_family"].to_numpy()
    index = {sid: i for i, sid in enumerate(ids)}

    # gene families containing both labels -- where the task is genuinely hard
    fam_mean = pd.Series(y).groupby(fam).transform("mean").to_numpy()
    is_mixed = (fam_mean > 0.05) & (fam_mean < 0.95)

    comp = composition_features([recs[i] for i in ids])
    rows = []

    strategies = [("random", None)] + [(f"mmseqs-{t}", t) for t in THRESHOLDS]
    for name, thr in strategies:
        groups = {} if thr is None else load_clusters(os.path.join(HERE, "data", f"res_{thr}_cluster.tsv"))
        n_groups = len(set(groups.values())) if groups else len(ids)
        for seed in SEEDS:
            if thr is None:
                rng = np.random.default_rng(seed)
                order = rng.permutation(len(ids))
                cut = int((1 - TEST_FRACTION) * len(ids))
                train = [ids[i] for i in order[:cut]]
                test = [ids[i] for i in order[cut:]]
            else:
                train, test = cluster_split(ids, groups, seed)

            tr = [index[s] for s in train]
            te = [index[s] for s in test]
            if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                continue

            probe = train_probe(emb[tr], y[tr], kind="logistic", seed=seed)
            score = probe.predict_proba(emb[te])

            manifest = SplitManifest(
                method="random" if thr is None else "mmseqs2",
                identity_threshold=0.0 if thr is None else float(thr),
                seed=seed, input_path=os.path.join(HERE, "data", "blactamase.fasta"),
                input_sha256="0" * 64, n_sequences=len(ids), n_clusters=n_groups,
                train_ids=train, test_ids=test,
            )
            res = evaluate(
                y[te], score, manifest,
                sequences_train=[recs[s] for s in train], y_train=y[tr],
                sequences_test=[recs[s] for s in test],
            )

            # the same probe, scored only on mixed-label families
            mixed_te = [i for i in te if is_mixed[i]]
            auroc_mixed = np.nan
            if len(mixed_te) > 10 and len(set(y[mixed_te])) > 1:
                from sklearn.metrics import roc_auc_score
                auroc_mixed = roc_auc_score(y[mixed_te], probe.predict_proba(emb[mixed_te]))

            rows.append(dict(
                model=tag, split=name, seed=seed, n_clusters=n_groups,
                n_train=len(train), n_test=len(test),
                auroc=res.auroc, auprc=res.auprc, f1=res.f1,
                baseline_composition=res.baselines.get("aa-composition", np.nan),
                auroc_mixed_families=auroc_mixed, n_mixed_test=len(mixed_te),
            ))
    return pd.DataFrame(rows)


def main() -> None:
    frames = [run(t) for t in ("150M", "650M") if os.path.exists(os.path.join(HERE, "data", f"emb_{t}.npz"))]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(HERE, "results", "raw.csv"), index=False)

    summary = (df.groupby(["model", "split"])
                 .agg(n_clusters=("n_clusters", "first"),
                      auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                      comp_mean=("baseline_composition", "mean"),
                      mixed_mean=("auroc_mixed_families", "mean"),
                      n_test=("n_test", "mean"))
                 .reset_index())
    order = {"random": 0, "mmseqs-0.9": 1, "mmseqs-0.7": 2, "mmseqs-0.5": 3, "mmseqs-0.3": 4}
    summary = summary.sort_values(["model", "split"], key=lambda c: c.map(order).fillna(-1))
    summary.to_csv(os.path.join(HERE, "results", "summary.csv"), index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    for m in summary.model.unique():
        s = summary[summary.model == m].set_index("split")
        if "random" in s.index and "mmseqs-0.3" in s.index:
            drop = s.loc["random", "auroc_mean"] - s.loc["mmseqs-0.3", "auroc_mean"]
            print(f"\n{m}: random minus homology-controlled(30%) AUROC = {drop:+.3f}")


if __name__ == "__main__":
    main()
