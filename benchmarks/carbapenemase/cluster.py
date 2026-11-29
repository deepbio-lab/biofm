"""Step 3 -- cluster the sequences with MMseqs2 at four identity thresholds.

MMseqs2 is a C++ binary, not a Python package. Install it with
``conda install -c bioconda mmseqs2``, or download a static build from
https://github.com/soedinglab/MMseqs2/releases and put it on PATH.

    python cluster.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data")
THRESHOLDS = ["0.9", "0.7", "0.5", "0.3"]


def main() -> None:
    if shutil.which("mmseqs") is None:
        sys.exit("mmseqs not found on PATH. This benchmark requires real "
                 "clustering; the biofm MinHash fallback is not accurate "
                 "enough to define a published split.")

    fasta = os.path.join(DATA, "blactamase.fasta")
    for thr in THRESHOLDS:
        prefix = os.path.join(DATA, f"res_{thr}")
        tmp = os.path.join(DATA, f"tmp_{thr}")
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(
            ["mmseqs", "easy-cluster", fasta, prefix, tmp,
             "--min-seq-id", thr, "-c", "0.8", "--cov-mode", "1", "-v", "0"],
            check=True, capture_output=True,
        )
        with open(f"{prefix}_cluster.tsv") as fh:
            reps = {line.split("\t")[0] for line in fh}
        print(f"identity {thr} -> {len(reps)} clusters")
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
