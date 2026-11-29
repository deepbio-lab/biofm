# Releasing biofm

## Before the first public push

1. `LICENSE` holds the full Apache-2.0 text. Confirm it is 11,345 bytes and
   contains the appendix, not the short boilerplate notice.
2. `pyproject.toml`, `.gitignore` and `src/biofm/py.typed` are present.
3. `pytest -q` passes and `ruff check src tests` is clean.
4. `python -c "import biofm"` works in an environment with **no torch**. If it
   fails, a backend import has leaked into the core.
5. Remove the empty `src/biofm/io/` directory left by the seqio rename.

## GitHub

The repository is `github.com/deepbio-lab/biofm`.

```bash
git add -A
git commit -m "feat: carbapenemase leakage benchmark, full Apache-2.0 licence"
git push origin main
```

Then in repository settings: add a description and topics
(`bioinformatics`, `foundation-models`, `antimicrobial-resistance`,
`protein-language-model`), and enable Issues and Discussions.

## PyPI

Claim the name early, even with a placeholder, because `biofm` is short and
descriptive and will not stay free.

```bash
pip install build twine
python -m build
twine check dist/*

# Rehearse on TestPyPI first -- a bad upload to PyPI cannot be replaced,
# only yanked, and that version number is burned forever.
twine upload --repository testpypi dist/*
pip install --index-url https://test.pypi.org/simple/ --no-deps biofm

twine upload dist/*
```

Afterwards configure **trusted publishing** so releases happen from CI with no
stored token: PyPI → project settings → publishing → add
`deepbio-lab/biofm`, workflow `release.yml`, environment `pypi`.

## Version discipline

`0.1.0.dev0` says pre-alpha honestly. Keep the `0.x` prefix until the model
contract stops changing — every backend written against it breaks when it
moves, and a `1.0` implies a stability promise this project cannot yet keep.

## What to say in the announcement

Lead with the refusal, not the model list. "A toolkit that will not report a
metric without a declared, homology-controlled split" is a claim people
remember; "wraps ESM-2 and Evo 2" is one they have read before.

Mention the measured CPU numbers. The fact that ESM-2 650M embeds a bacterial
proteome in 47 minutes with no GPU is the detail that makes the tool relevant
to the people it is built for.

## Before announcing widely

- A CITATION.cff file so the tool can be cited.
- A preprint or at least a worked result. A tool with no finding attached is
  hard to justify adopting; the public-data AMR benchmark is that finding.
- Install MMseqs2 in CI so at least one test exercises the real clustering path
  rather than the MinHash fallback.
