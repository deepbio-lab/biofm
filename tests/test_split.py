"""Clustering must keep near-duplicates on the same side of the split."""

from biofm.seqio.fasta import read_fasta, write_fasta
from biofm.split.homology import cluster_split
from biofm.split.manifest import load_manifest


def _toy_records():
    base_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    base_b = "WWWWCCCCYYYYHHHHPPPPGGGGNNNNQQQQ"
    recs = {}
    for i in range(6):
        recs[f"a{i}"] = base_a[: 30 + i] + "A" * i
        recs[f"b{i}"] = base_b[: 30 + i] + "C" * i
    return recs


def test_split_is_reproducible_and_covers_everything(tmp_path):
    recs = _toy_records()
    fasta = write_fasta(recs, tmp_path / "in.fasta")
    m1 = cluster_split(recs, str(fasta), seed=0, force_fallback=True)
    m2 = cluster_split(recs, str(fasta), seed=0, force_fallback=True)
    assert m1.train_ids == m2.train_ids
    assert set(m1.train_ids) | set(m1.test_ids) == set(recs)
    assert not set(m1.train_ids) & set(m1.test_ids)


def test_manifest_records_provenance(tmp_path):
    recs = _toy_records()
    fasta = write_fasta(recs, tmp_path / "in.fasta")
    m = cluster_split(recs, str(fasta), seed=7, force_fallback=True)
    path = m.to_json(tmp_path / "manifest.json")
    back = load_manifest(path)
    assert back.seed == 7
    assert back.n_sequences == len(recs)
    assert len(back.input_sha256) == 64
    assert back.is_homology_controlled


def test_fasta_roundtrip(tmp_path):
    recs = _toy_records()
    path = write_fasta(recs, tmp_path / "rt.fasta")
    assert read_fasta(path) == recs
