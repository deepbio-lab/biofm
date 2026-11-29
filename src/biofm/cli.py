"""Command-line interface.

Enforcement lives here, not in documentation. ``biofm evaluate`` exits non-zero
without a split manifest, so an agent driving the CLI cannot report a number
that has no provenance -- whatever its instructions say.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from biofm import __version__
from biofm.errors import BiofmError


def _cmd_list_models(args: argparse.Namespace) -> int:
    from biofm.registry import list_models

    rows = list_models(modality=args.modality, commercial_only=args.commercial_only)
    print(f"{'name':16s} {'modality':12s} {'params(M)':>10s} {'licence':16s} "
          f"{'commercial':11s} {'cpu':4s}")
    print("-" * 76)
    for c in rows:
        print(f"{c.name:16s} {c.modality:12s} {c.params_m:10.1f} {c.licence:16s} "
              f"{c.licence_status:11s} {'yes' if c.cpu_runnable else 'no':4s}")
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    from biofm.seqio.fasta import read_fasta
    from biofm.split.homology import cluster_split, mmseqs2_available

    if not mmseqs2_available():
        print("note: MMseqs2 not on PATH -- falling back to k-mer MinHash clustering.",
              file=sys.stderr)
    seqs = read_fasta(args.input)
    manifest = cluster_split(
        seqs,
        input_path=args.input,
        test_fraction=args.test_fraction,
        identity_threshold=args.identity,
        seed=args.seed,
    )
    manifest.to_json(args.out)
    print(f"{manifest.n_sequences} sequences -> {manifest.n_clusters} clusters "
          f"({manifest.method}, {manifest.identity_threshold:.0%} identity)")
    print(f"train {len(manifest.train_ids)} / test {len(manifest.test_ids)}")
    print(f"manifest written to {args.out}")
    if manifest.notes:
        print(f"note: {manifest.notes}", file=sys.stderr)
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    import numpy as np

    from biofm.backends import load_backend
    from biofm.seqio.fasta import read_fasta

    seqs = read_fasta(args.input)
    backend = load_backend(args.model)
    batch = backend.process_data(list(seqs.values()))
    emb = backend.embed(batch)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, ids=np.array(list(seqs)), embeddings=emb)
    print(f"embedded {len(seqs)} sequences with {args.model} -> {emb.shape} "
          f"written to {args.out}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    import numpy as np

    from biofm.eval.metrics import evaluate
    from biofm.split.manifest import load_manifest

    manifest = load_manifest(args.manifest) if args.manifest else None
    payload = json.loads(Path(args.predictions).read_text())
    result = evaluate(
        np.asarray(payload["y_true"]),
        np.asarray(payload["y_score"]),
        manifest,
        y_train=np.asarray(payload["y_train"]) if "y_train" in payload else None,
    )
    print(result.summary())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="biofm",
        description="Biological foundation models with leakage-controlled evaluation.",
    )
    p.add_argument("--version", action="version", version=f"biofm {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    lm = sub.add_parser("list-models", help="show registered models and their licences")
    lm.add_argument("--modality", choices=["protein", "dna", "rna", "singlecell"])
    lm.add_argument("--commercial-only", action="store_true",
                    help="hide models whose licence forbids commercial use")
    lm.set_defaults(func=_cmd_list_models)

    sp = sub.add_parser("split", help="build a homology-controlled split manifest")
    sp.add_argument("--input", required=True, help="input FASTA")
    sp.add_argument("--out", required=True, help="manifest path (.json)")
    sp.add_argument("--test-fraction", type=float, default=0.2)
    sp.add_argument("--identity", type=float, default=0.3,
                    help="clustering identity threshold (default 0.3)")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=_cmd_split)

    em = sub.add_parser("embed", help="embed sequences with a registered model")
    em.add_argument("--input", required=True, help="input FASTA")
    em.add_argument("--model", required=True)
    em.add_argument("--out", required=True, help="output .npz")
    em.set_defaults(func=_cmd_embed)

    ev = sub.add_parser("evaluate", help="score predictions against a split manifest")
    ev.add_argument("--predictions", required=True,
                    help="JSON with y_true, y_score and optionally y_train")
    ev.add_argument("--manifest", help="split manifest; REQUIRED -- omitting it fails")
    ev.set_defaults(func=_cmd_evaluate)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except BiofmError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
