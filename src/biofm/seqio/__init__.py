"""Sequence input and output helpers.

Named seqio rather than io so it never shadows the standard library module."""

from biofm.seqio.fasta import read_fasta, write_fasta

__all__ = ["read_fasta", "write_fasta"]
