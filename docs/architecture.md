# Architecture

## The contract

Every backend implements four methods:

| method | purpose |
|---|---|
| `capabilities()` | static metadata; must not load weights |
| `process_data(seqs)` | validate and tokenise; raises before any GPU time |
| `embed(batch)` | `(n, d)` float32 per-sequence embeddings |
| `score(batch)` | per-sequence log-likelihoods |

`score` is what variant-effect and resistance-mutation work needs. `capabilities()`
carries the licence, the VRAM floor, the context limit and a CPU-runnable flag, so
a caller can choose a model without downloading it.

## Why backends are extras, not dependencies

This is the central engineering constraint, and it is not a matter of taste.

- The `esm` package (ESM-C) requires `torch>=2.11` and Python `>=3.12`.
- Caduceus needs `mamba-ssm` and `causal-conv1d`, whose prebuilt wheels reach
  only torch 2.10, and only as CUDA 13 / CPython 3.12 builds.
- Evo 2 additionally needs `vortex`/StripedHyena2 and `transformer-engine`,
  whose extras are CUDA-only.

Those constraints have no common solution. A single environment holding all of
them does not exist today. `biofm` therefore ships a unified **interface** with
per-backend extras and, for the heavy models, containers. The core imports no
model at module scope, so `import biofm` works on a machine with nothing
installed.

## Data never enters the agent's context

Tools and CLI commands pass **references** — file paths, manifest paths, run ids —
never sequences or embedding matrices. Two reasons: a 50,000 × 1280 float array
destroys an agent's context window, and clinical isolate data must stay on the
machine that owns it.

## The refusal

`evaluate()` raises `SplitManifestRequired` when no manifest is supplied. This is
not configurable. A metric computed on an undeclared split carries no information
about whether homologues crossed the boundary, and an agent under instruction to
"report the AUROC" will otherwise produce one.

Manifests record the clustering method, identity threshold, seed, input SHA-256,
sequence and cluster counts, and the member ids. A random split is recorded
faithfully and flagged as not homology-controlled.

## Weight cache

Checkpoints are large — ESM-2 650M is 2.6 GB, ESM-2 150M is 595 MB. The cache
location must be overridable by environment variable so that a first call never
silently pulls gigabytes over a slow connection, and so a shared machine can
point every user at one copy.

## Roadmap

| stage | content | status |
|---|---|---|
| 0 | contract, registry with licence metadata | in progress |
| 1 | ESM-2 protein backend, local, CPU | in progress |
| 2 | MMseqs2 splitting, probes, evaluation with baselines | in progress |
| 3 | nucleotide backends (HyenaDNA, DNABERT-2), Evo 2 containerised | planned |
| 4 | LoRA post-training behind a quote → approve → poll → download gate | planned |
| 5 | further modalities, one container each | planned |

Single-cell is lowest priority: it is well covered by existing tools.

## Agent surfaces

The package is the asset. A thin skill over the CLI carries the methodology, and
an MCP server arrives only at Stage 4, when remote GPU dispatch and metering give
it something to broker. Skills persuade; tool schemas and exit codes constrain —
which is why enforcement lives in the executable rather than in documentation.
