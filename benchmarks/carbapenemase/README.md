# Benchmark: carbapenemase vs cephalosporinase

**A random split reports AUROC 0.993. The same model, same data, same probe,
split on 30%-identity clusters, reports 0.737.**

This benchmark exists to test the claim `biofm` is built around — that
homology leakage changes not just the precision of a result but its
conclusion — on real, curated antimicrobial-resistance data.

## The question

Given a β-lactamase protein sequence, does it hydrolyse carbapenems
(carbapenemase) or only cephalosporins? In Gram-negative infection this is the
distinction that decides whether a last-line drug still works.

The task is deliberately **within-family**. An easier task — β-lactamases
versus aminoglycoside-modifying enzymes, say — cannot leak, because the folds
are grossly different and family identity is the correct answer. Here, 28% of
the sequences belong to gene families containing *both* labels (blaOXA 886,
blaKPC 295, blaGES 69), and members can differ by a handful of residues while
carrying opposite labels.

## Data

NCBI AMRFinderPlus reference gene catalogue, `db_version 2026-10-29.1`.
Sequences from `AMRProt.fa`, labels from the curated `subclass` column.

| | |
|---|---|
| sequences | 4,502 unique |
| carbapenemase | 1,787 |
| cephalosporinase | 2,715 |
| median length | 292 aa (range 188–992) |
| gene families | 236, of which 5 carry both labels |

One trap worth recording: every sequence in `AMRProt.fa` ends in a `*` stop
codon. Strip it, or an alphabet check silently rejects the entire dataset.

## Method

Everything except the split is held constant — same sequences, same
embeddings, same logistic probe, five seeds per configuration — so any
difference in AUROC is attributable to the split and nothing else.

1. `build_dataset.py` — download the catalogue, join, clean, label
2. `embed.py` — ESM-2 150M and 650M, frozen, mean-pooled, on CPU
3. `cluster.py` — MMseqs2 `easy-cluster` at 90/70/50/30% identity
4. `score_splits.py` — probe and score under five split strategies

Cluster splits assign **whole clusters** to one side, so no sequence can
appear in training with a near-identical relative in test.

## Results

![AUROC against clustering identity](results/leakage_curve.png)

| split | ESM-2 650M | ESM-2 150M | AA composition | groups |
|---|---|---|---|---|
| random | **0.993 ± 0.001** | 0.994 ± 0.002 | 0.811 | 4,502 |
| MMseqs2 90% | 0.977 ± 0.019 | 0.977 ± 0.020 | 0.796 | 360 |
| MMseqs2 70% | 0.957 ± 0.071 | 0.952 ± 0.039 | 0.651 | 222 |
| MMseqs2 50% | 0.916 ± 0.065 | 0.803 ± 0.118 | 0.390 | 116 |
| MMseqs2 30% | **0.737 ± 0.223** | 0.697 ± 0.216 | 0.503 | 39 |

Mean ± SD over 5 seeds. Full per-seed values in `results/raw.csv`.

### What the numbers say

**The headline drop is 0.256 AUROC** for ESM-2 650M, 0.297 for 150M, produced
entirely by how the test set was drawn.

**The variance matters as much as the mean.** SD rises from 0.001 to 0.223. The
random split was precise because it was precisely measuring the wrong thing —
memorisation of sequence families, which is highly reproducible. Remove it and
the genuine signal is both weaker and far less certain.

**Bigger is not better here.** 650M and 150M are indistinguishable on the random
split, and their gap under strict splitting sits well inside one SD — for 2.8×
the compute (2,015 s versus 717 s on 14 CPU cores).

**The trivial baseline collapses to chance.** Amino-acid composition scores
0.811 under random splitting and 0.503 at 30% identity. Reported without
homology control, a residue-counting baseline would have looked respectable.

## Limits

- 30% identity leaves only **39 clusters**, so the test set is effectively ~39
  independent units. The ±0.22 SD is real and should not be averaged away. The
  defensible claim is the direction and magnitude of the collapse, not the
  precise value 0.737.
- Labels are curated annotations, not measured MICs. They inherit whatever
  assumptions the NCBI curators made.
- This says nothing yet about geographic generalisation. Whether these models
  degrade further on South Asian strain backgrounds needs local isolates with
  metadata, and is the next experiment.
- Probes are logistic regression on frozen embeddings. Fine-tuning might close
  part of the gap; that is untested here.

## Reproducing

```bash
pip install -e '.[dev,protein]'
conda install -c bioconda mmseqs2        # or a static build on PATH

cd benchmarks/carbapenemase
python build_dataset.py                   # ~30 s, downloads ~7 MB
python embed.py                           # ~45 min on 14 CPU cores, no GPU
python cluster.py                         # ~1 min
python score_splits.py                        # ~1 min
```

Total about an hour on a laptop. No GPU, no cloud account.
