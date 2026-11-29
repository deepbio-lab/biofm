"""The split manifest.

A manifest is the record that makes a metric interpretable: which method drew
the boundary, at what identity threshold, over which input, with which seed.
``biofm evaluate`` will not report a number without one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class SplitManifest:
    """Provenance for one train/test partition."""

    method: str                      # "mmseqs2" | "kmer-minhash" | "random"
    identity_threshold: float        # clustering identity, e.g. 0.3
    seed: int
    input_path: str
    input_sha256: str
    n_sequences: int
    n_clusters: int
    train_ids: list[str] = field(default_factory=list)
    test_ids: list[str] = field(default_factory=list)
    biofm_version: str = ""
    notes: str = ""

    @property
    def is_homology_controlled(self) -> bool:
        """A random split is recorded faithfully and still fails this test."""
        return self.method in ("mmseqs2", "kmer-minhash")

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))
        return path


def load_manifest(path: str | Path) -> SplitManifest:
    data: dict[str, Any] = json.loads(Path(path).read_text())
    return SplitManifest(**data)
