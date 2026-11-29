"""Minimal FASTA reader and writer.

Deliberately dependency-free: reading a FASTA must work before anything else
is installed.
"""

from __future__ import annotations

from pathlib import Path


def read_fasta(path: str | Path) -> dict[str, str]:
    """Return an ordered mapping of record id to sequence.

    The id is the first whitespace-delimited token of the header, which is the
    convention MMseqs2 and most downstream tools assume.
    """
    records: dict[str, str] = {}
    current: str | None = None
    chunks: list[str] = []
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current is not None:
                    records[current] = "".join(chunks)
                current = line[1:].split()[0]
                if current in records:
                    raise ValueError(f"duplicate record id in FASTA: {current!r}")
                chunks = []
            else:
                chunks.append(line)
    if current is not None:
        records[current] = "".join(chunks)
    if not records:
        raise ValueError(f"no FASTA records found in {path}")
    return records


def write_fasta(records: dict[str, str], path: str | Path, width: int = 60) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for rid, seq in records.items():
            fh.write(f">{rid}\n")
            for i in range(0, len(seq), width):
                fh.write(seq[i : i + width] + "\n")
    return path
