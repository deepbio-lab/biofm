"""Homology-controlled splitting.

Sequences are clustered first and whole clusters are assigned to one side, so a
protein cannot appear in training with a 95%-identical relative in test. This
is the single most common way a bio-ML paper reports a score that does not hold
up, and it is why this function exists before any model code.

MMseqs2 is used when the binary is on PATH. It is a C++ program, not a Python
package, so a k-mer MinHash fallback keeps ``pip install biofm`` honest on a
machine where the binary will not install -- at some cost in cluster quality,
which the manifest records.
"""

from __future__ import annotations

import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from biofm.split.manifest import SplitManifest, sha256_file


def mmseqs2_available() -> bool:
    return shutil.which("mmseqs") is not None


def _kmer_signature(seq: str, k: int = 5, n_hashes: int = 64) -> frozenset[int]:
    """Cheap MinHash sketch, used only when MMseqs2 is unavailable."""
    kmers = {seq[i : i + k] for i in range(max(0, len(seq) - k + 1))}
    if not kmers:
        return frozenset()
    hashed = sorted(hash(km) & 0xFFFFFFFF for km in kmers)
    return frozenset(hashed[:n_hashes])


def _greedy_cluster(seqs: dict[str, str], threshold: float) -> list[list[str]]:
    """Single-linkage greedy clustering on MinHash Jaccard similarity."""
    sigs = {sid: _kmer_signature(s) for sid, s in seqs.items()}
    clusters: list[list[str]] = []
    reps: list[frozenset[int]] = []
    for sid, sig in sigs.items():
        placed = False
        for i, rep in enumerate(reps):
            union = len(sig | rep)
            if union and len(sig & rep) / union >= threshold:
                clusters[i].append(sid)
                placed = True
                break
        if not placed:
            clusters.append([sid])
            reps.append(sig)
    return clusters


def _mmseqs_cluster(seqs: dict[str, str], threshold: float) -> list[list[str]]:
    """Cluster with MMseqs2 easy-cluster and parse the TSV mapping."""
    with tempfile.TemporaryDirectory() as tmp:
        tmpd = Path(tmp)
        fasta = tmpd / "in.fasta"
        fasta.write_text("".join(f">{sid}\n{s}\n" for sid, s in seqs.items()))
        subprocess.run(
            ["mmseqs", "easy-cluster", str(fasta), str(tmpd / "res"), str(tmpd / "tmp"),
             "--min-seq-id", str(threshold), "-c", "0.8", "--cov-mode", "1", "-v", "1"],
            check=True, capture_output=True,
        )
        groups: dict[str, list[str]] = {}
        for line in (tmpd / "res_cluster.tsv").read_text().splitlines():
            rep, member = line.split("\t")
            groups.setdefault(rep, []).append(member)
        return list(groups.values())


def cluster_split(
    sequences: dict[str, str],
    input_path: str,
    *,
    test_fraction: float = 0.2,
    identity_threshold: float = 0.3,
    seed: int = 0,
    force_fallback: bool = False,
) -> SplitManifest:
    """Partition sequences so that no cluster spans the train/test boundary."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be strictly between 0 and 1")

    use_mmseqs = mmseqs2_available() and not force_fallback
    clusters = (_mmseqs_cluster if use_mmseqs else _greedy_cluster)(
        sequences, identity_threshold
    )

    rng = random.Random(seed)
    rng.shuffle(clusters)

    target = test_fraction * len(sequences)
    test_ids: list[str] = []
    train_ids: list[str] = []
    for cluster in clusters:
        if len(test_ids) < target:
            test_ids.extend(cluster)
        else:
            train_ids.extend(cluster)

    from biofm import __version__

    return SplitManifest(
        method="mmseqs2" if use_mmseqs else "kmer-minhash",
        identity_threshold=identity_threshold,
        seed=seed,
        input_path=str(input_path),
        input_sha256=sha256_file(input_path) if Path(input_path).exists() else "",
        n_sequences=len(sequences),
        n_clusters=len(clusters),
        train_ids=sorted(train_ids),
        test_ids=sorted(test_ids),
        biofm_version=__version__,
        notes="" if use_mmseqs else
              "MMseqs2 not found; used k-mer MinHash fallback. Cluster quality is "
              "lower than MMseqs2 -- install it before publishing a benchmark.",
    )
