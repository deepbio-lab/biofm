# biofm

A Python toolkit for biological foundation models. Homology-controlled splits and
baselines are built into every reported number. Runs on your laptop; your data
never leaves it.

Built by [DeepBio Limited](https://deepbioltd.com), Dhaka.

## Why another one

Most bio-ML tooling makes it easy to get a number and hard to get a trustworthy
one. Split a protein dataset at random, let homologues straddle the boundary,
and almost any model reports an impressive score. `biofm` makes that failure
mode difficult on purpose:

- **`biofm evaluate` refuses to report a metric without a split manifest.** Not
  a warning — a non-zero exit. The enforcement is in the executable, so an
  agent driving the CLI from Claude Code or Codex cannot route around it.
- **Every score travels with a baseline.** If a 650M-parameter protein language
  model cannot beat amino-acid composition, that is the finding.
- **The registry reports licences.** Several widely used genomic models are
  non-commercial or carry no licence at all. `biofm list-models` says so before
  you build a product on one.

## Install

```bash
pip install biofm                 # core: no torch, no GPU, installs anywhere
pip install 'biofm[protein]'      # ESM-2 backend
pip install 'biofm[dna]'          # nucleotide models
```

The core deliberately depends only on numpy, pandas and scikit-learn. Model
backends are extras because their dependency pins are mutually unsatisfiable —
see [docs/architecture.md](docs/architecture.md).

MMseqs2 is a C++ binary and is not pip-installable. Install it via conda
(`conda install -c bioconda mmseqs2`) for publication-quality clustering; without
it `biofm split` falls back to k-mer MinHash and records that fact in the manifest.

## Use

```bash
biofm list-models --commercial-only
biofm split    --input isolates.fasta --out split.json --identity 0.3
biofm embed    --input isolates.fasta --model esm2-650m --out emb.npz
biofm evaluate --predictions preds.json --manifest split.json
```

```python
import biofm
from biofm.backends import load_backend
from biofm.seqio.fasta import read_fasta
from biofm.split.homology import cluster_split

seqs = read_fasta("isolates.fasta")
manifest = cluster_split(seqs, "isolates.fasta", identity_threshold=0.3)

backend = load_backend("esm2-650m")
emb = backend.embed(backend.process_data(list(seqs.values())))
```

## Hardware

No GPU is required for the protein workflow. Measured on 14 CPU cores with no
graphics card:

| | peak RAM | throughput |
|---|---|---|
| ESM-2 150M | 1.01 GiB | 0.21 s/seq (~16,800 seq/h) |
| ESM-2 650M | 2.96 GiB | 0.52 s/seq (~7,000 seq/h) |
| LoRA on 150M (r=8, batch 8) | 5.53 GiB | 1.78 s/step |

A bacterial proteome embeds in under an hour. A GPU becomes necessary only for
proteome-scale collections, Evo 2, and hyperparameter sweeps.

## Status

Pre-alpha. Stages 0–2 (contract, registry, splitting, probes, evaluation) are
the current focus; nucleotide backends and LoRA post-training follow. See
[docs/architecture.md](docs/architecture.md) for the roadmap.

## Licence

Apache-2.0. Model weights carry their own licences — `biofm list-models` reports them.
# biofm
