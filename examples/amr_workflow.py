"""Worked example: which resistance mechanism does this protein confer?

Fetches reviewed beta-lactamases and aminoglycoside-modifying enzymes from
UniProt, embeds them with ESM-2, and trains a probe to tell the two mechanism
families apart -- the shape of the question you ask of an unannotated ORF from
a clinical isolate.

Runs on CPU in about a minute. No GPU, no cloud account.

    pip install 'biofm[protein]'
    python amr_workflow.py
"""

from __future__ import annotations

import numpy as np
import requests

from biofm.backends import load_backend
from biofm.eval.metrics import evaluate
from biofm.probe.linear import train_probe
from biofm.seqio.fasta import read_fasta, write_fasta
from biofm.split.homology import cluster_split

UNIPROT = "https://rest.uniprot.org/uniprotkb/search"


def fetch(query: str, size: int = 300) -> dict[str, str]:
    r = requests.get(UNIPROT, params={"query": query, "format": "fasta", "size": size},
                     timeout=120)
    r.raise_for_status()
    recs, cur, buf = {}, None, []
    for line in r.text.splitlines():
        if line.startswith(">"):
            if cur:
                recs[cur] = "".join(buf)
            cur, buf = line[1:].split()[0].replace("|", "_"), []
        elif line:
            buf.append(line.strip())
    if cur:
        recs[cur] = "".join(buf)
    return recs


def main() -> None:
    # 1. assemble a labelled set -------------------------------------------------
    bla = fetch('(protein_name:"beta-lactamase") AND (reviewed:true) AND (length:[200 TO 400])')
    ami = fetch('(protein_name:"aminoglycoside") AND (reviewed:true) AND (length:[200 TO 400])')
    ami = {k: v for k, v in ami.items() if k not in bla}

    labels = {**{k: 0 for k in bla}, **{k: 1 for k in ami}}
    seqs = {k: v for k, v in {**bla, **ami}.items()
            if set(v) <= set("ACDEFGHIKLMNPQRSTVWY")}
    labels = {k: labels[k] for k in seqs}
    write_fasta(seqs, "amr_enzymes.fasta")
    print(f"{len(seqs)} sequences "
          f"({sum(v == 0 for v in labels.values())} beta-lactamase / "
          f"{sum(v == 1 for v in labels.values())} aminoglycoside)")

    # 2. split on clusters, never at random --------------------------------------
    recs = read_fasta("amr_enzymes.fasta")
    manifest = cluster_split(recs, "amr_enzymes.fasta",
                             test_fraction=0.3, identity_threshold=0.3, seed=0)
    manifest.to_json("split.json")
    print(f"{manifest.n_clusters} clusters -> "
          f"{len(manifest.train_ids)} train / {len(manifest.test_ids)} test")

    # 3. embed with a frozen foundation model ------------------------------------
    backend = load_backend("esm2-150m")
    ids = list(recs)
    emb = backend.embed(backend.process_data([recs[i] for i in ids]))
    print(f"embeddings: {emb.shape}")

    # 4. probe, then evaluate against the manifest -------------------------------
    index = {sid: k for k, sid in enumerate(ids)}
    take = lambda names: emb[[index[n] for n in names]]
    y_train = np.array([labels[i] for i in manifest.train_ids])
    y_test = np.array([labels[i] for i in manifest.test_ids])

    probe = train_probe(take(manifest.train_ids), y_train, kind="logistic")
    result = evaluate(
        y_test, probe.predict_proba(take(manifest.test_ids)), manifest,
        sequences_train=[recs[i] for i in manifest.train_ids], y_train=y_train,
        sequences_test=[recs[i] for i in manifest.test_ids],
    )
    print()
    print(result.summary())


if __name__ == "__main__":
    main()
