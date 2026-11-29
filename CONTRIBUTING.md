# Contributing

## Setup

```bash
git clone https://github.com/deepbio-lab/biofm
cd biofm
pip install -e '.[dev,protein]'
pytest
```

## Ground rules

1. **The core imports no model.** `import biofm` must work with only numpy,
   pandas and scikit-learn installed. Backend imports belong inside functions.
2. **Never weaken the evaluation refusal.** A pull request that adds a flag to
   skip the split manifest will be declined. If a workflow genuinely needs an
   undeclared split, it needs a different tool.
3. **One environment per model family.** Do not add a backend dependency to the
   core; add an extra, or a container.
4. **Record licences accurately.** Every registry entry needs a licence checked
   against the model card, not assumed. When in doubt use `none-declared`.
5. **Validate before loading weights.** Alphabet and length checks run in
   `process_data`, so a malformed input costs microseconds rather than a 2.6 GB
   download.

## Adding a model

Add a `Capabilities` entry to `registry.py`, implement the four-method contract
in `backends/<modality>/`, declare the dependency group in `pyproject.toml`, and
add a registry test asserting the licence and the CPU-runnable flag.
