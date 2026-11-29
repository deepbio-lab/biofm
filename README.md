# biofm

A Python toolkit for biological foundation models. Homology-controlled splits and
baselines are built into every reported number. Runs on your laptop; your data
never leaves it.

Built by [DeepBio Limited](https://deepbioltd.com), Dhaka.

## Why this exists

**A random split reports AUROC 0.993. The same model, same data, same probe,
split on 30%-identity clusters, reports 0.737.**

That is a measured result, not an argument — ESM-2 650M classifying
carbapenemases against cephalosporinases over 4,502 curated β-lactamases from
NCBI's AMR reference catalogue. The full benchmark, with code and per-seed
numbers, is in [`benchmarks/carbapenemase/`](benchmarks/carbapenemase/).

![Homology leakage on a real AMR task](benchmarks/carbapenemase/results/leakage_curve.png)

Proteins come in families. Split a dataset at random and near-identical
sequences land on both sides of the train/test line; the model memorises the
family and reports a number that will not survive contact with a new isolate.
The failure is invisible — the metric looks identical either way. Only the
split tells you whether to believe it.

So `biofm` makes the correct path the default one:

- **`biofm evaluate` refuses to report a metric without a split manifest.** Not
  a warning — a non-zero exit. The enforcement lives in the executable, so an
  agent driving the CLI from Claude Code or Codex cannot route around it.
- **Every score travels with a baseline.** In the benchmark above, amino-acid
  composition scores 0.811 under random splitting and 0.503 — chance — under
  homology control. Without the baseline beside it, a residue-counting model
  looked respectable.
- **The registry reports licences.** Several widely used genomic models are
  non-commercial or carry none at all. `biofm list-models` says so before you
  build a product on one.

## Install

```bash
pip install biofm                 # core: no torch, no GPU, installs anywhere
pip install 'biofm[protein]'      # ESM-2 backend
pip install 'biofm[dna]'          # nucleotide models
```

The core depends only on numpy, pandas and scikit-learn. Model backends are
extras because their dependency pins are mutually unsatisfiable — see
[docs/architecture.md](docs/architecture.md).

MMseqs2 is a C++ binary and is not pip-installable. Install it with
`conda install -c bioconda mmseqs2` for publication-quality clustering; without
it `biofm split` falls back to k-mer MinHash and records that fact in the
manifest.

## Use

```bash
biofm list-models --commercial-only
biofm split    --input isolates.fasta --out split.json --identity 0.3
biofm embed    --input isolates.fasta --model esm2-650m --out emb.npz
biofm evaluate --predictions preds.json --manifest split.json
```

```python
from biofm.backends import load_backend
from biofm.seqio.fasta import read_fasta
from biofm.split.homology import cluster_split

seqs = read_fasta("isolates.fasta")
manifest = cluster_split(seqs, "isolates.fasta", identity_threshold=0.3)

backend = load_backend("esm2-650m")
emb = backend.embed(backend.process_data(list(seqs.values())))
```

A runnable end-to-end example is in
[`examples/amr_workflow.py`](examples/amr_workflow.py).

## Hardware

No GPU is required. Measured on 14 CPU cores with no graphics card:

| | peak RAM | throughput |
|---|---|---|
| ESM-2 150M | 1.01 GiB | 0.21 s/seq (~16,800 seq/h) |
| ESM-2 650M | 2.96 GiB | 0.52 s/seq (~7,000 seq/h) |
| LoRA on 150M (r=8, batch 8) | 5.53 GiB | 1.78 s/step |

Embedding the full 4,502-sequence benchmark took 12 minutes with the 150M model
and 34 minutes with 650M — and 650M was not measurably more accurate.

## Status

Pre-alpha. Stages 0–2 — the model contract, licence-aware registry, homology
splitting, probes and evaluation — are implemented and exercised by the
benchmark. Nucleotide backends and LoRA post-training raise
`NotImplementedError`; see [docs/architecture.md](docs/architecture.md) for the
roadmap and [docs/releasing.md](docs/releasing.md) for the release checklist.

## Licence

Apache-2.0. Model weights carry their own licences — `biofm list-models`
reports them.
