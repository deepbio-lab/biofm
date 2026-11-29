"""Step 1 -- assemble the carbapenemase vs cephalosporinase dataset.

Source: NCBI AMRFinderPlus reference gene catalogue (curated, versioned).
Writes blactamase.fasta and labels.csv into data/.

    python build_dataset.py
"""

from __future__ import annotations

import hashlib
import os
import sys

import pandas as pd
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from biofm.seqio.fasta import write_fasta  # noqa: E402

BASE = ("https://ftp.ncbi.nlm.nih.gov/pathogen/Antimicrobial_resistance/"
        "AMRFinderPlus/database/latest")
DATA = os.path.join(os.path.dirname(__file__), "data")
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def fetch(name: str) -> str:
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        r = requests.get(f"{BASE}/{name}", timeout=600)
        r.raise_for_status()
        with open(path, "wb") as fh:
            fh.write(r.content)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(f"{name}: {os.path.getsize(path):,} bytes  sha256 {digest[:16]}")
    return path


def read_amrprot(path: str) -> dict[str, str]:
    """Map every pipe-delimited header field to its sequence.

    AMRProt headers look like ACC|...|gene|...; indexing on all fields lets the
    catalogue join on either its RefSeq or its GenBank accession column.
    """
    seqs, cur, buf = {}, None, []
    for line in open(path):
        line = line.rstrip()
        if line.startswith(">"):
            if cur:
                seqs[cur] = "".join(buf)
            cur, buf = line[1:], []
        elif line:
            buf.append(line)
    if cur:
        seqs[cur] = "".join(buf)

    acc2seq: dict[str, str] = {}
    for header, seq in seqs.items():
        for token in header.split("|"):
            token = token.strip()
            if token:
                acc2seq.setdefault(token, seq)
    return acc2seq


def main() -> None:
    cat_path, prot_path = fetch("ReferenceGeneCatalog.txt"), fetch("AMRProt.fa")
    cat = pd.read_csv(cat_path, sep="\t", low_memory=False)
    print("catalogue db_version:", cat["db_version"].dropna().unique()[:1])

    bl = cat[cat["class"].astype(str).str.contains("BETA-LACTAM", na=False)]
    t = bl[bl["subclass"].isin(["CARBAPENEM", "CEPHALOSPORIN"])].copy()

    acc2seq = read_amrprot(prot_path)
    refseq = t["refseq_protein_accession"].map(
        lambda a: acc2seq.get(a) if isinstance(a, str) else None)
    genbank = t["genbank_protein_accession"].map(
        lambda a: acc2seq.get(a) if isinstance(a, str) else None)
    t["seq"] = refseq.where(refseq.notna(), genbank)
    t = t[t["seq"].notna()].copy()

    # Every AMRProt sequence ends in a '*' stop codon -- strip it or the
    # alphabet check below rejects the entire dataset.
    t["seq"] = t["seq"].str.replace("*", "", regex=False).str.upper()

    keep = (t["seq"].map(lambda s: set(s) <= STANDARD_AA)
            & t["seq"].str.len().between(150, 1024))
    t = t[keep].drop_duplicates(subset=["seq"]).reset_index(drop=True)
    t["label"] = (t["subclass"] == "CARBAPENEM").astype(int)
    t["sid"] = [f"s{i:04d}" for i in range(len(t))]

    write_fasta(dict(zip(t.sid, t.seq)), os.path.join(DATA, "blactamase.fasta"))
    t[["sid", "allele", "gene_family", "subclass", "label"]].to_csv(
        os.path.join(DATA, "labels.csv"), index=False)

    fam = t.groupby("gene_family")["label"].agg(["count", "mean"])
    mixed = fam[(fam["mean"] > 0.05) & (fam["mean"] < 0.95)]
    print(f"\n{len(t)} sequences: {int(t.label.sum())} carbapenemase, "
          f"{int((1 - t.label).sum())} cephalosporinase")
    print(f"mixed-label gene families: {len(mixed)}, covering "
          f"{int(mixed['count'].sum())} sequences "
          f"({100 * mixed['count'].sum() / len(t):.0f}%)")


if __name__ == "__main__":
    main()
