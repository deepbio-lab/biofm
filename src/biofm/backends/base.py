"""Backend loading and the shared validation helpers."""

from __future__ import annotations

from typing import Sequence

from biofm.contract import BioFMBackend, Capabilities
from biofm.errors import BackendUnavailable
from biofm.registry import get_model

PROTEIN_ALPHABET = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")
DNA_ALPHABET = set("ACGTN")


def validate_alphabet(sequences: Sequence[str], modality: str) -> None:
    """Reject malformed input before any weight is loaded.

    Catching a stray '*' here costs microseconds; catching it after a 2.6 GB
    download and a model load costs minutes.
    """
    allowed = PROTEIN_ALPHABET if modality == "protein" else DNA_ALPHABET
    for i, seq in enumerate(sequences):
        if not seq:
            raise ValueError(f"sequence {i} is empty")
        bad = set(seq.upper()) - allowed
        if bad:
            raise ValueError(
                f"sequence {i} contains characters invalid for {modality}: "
                f"{''.join(sorted(bad))}"
            )


def load_backend(name: str, **kwargs: object) -> BioFMBackend:
    """Resolve a registry name to a live backend, with a clear error if the
    optional dependency group is missing."""
    cap: Capabilities = get_model(name)
    if cap.modality == "protein":
        try:
            from biofm.backends.protein.esm2 import ESM2Backend
        except ImportError as exc:
            raise BackendUnavailable(name, cap.extra, str(exc)) from exc
        return ESM2Backend(cap, **kwargs)  # type: ignore[arg-type]
    raise NotImplementedError(
        f"No backend wired for modality {cap.modality!r} yet. "
        f"{cap.name} is registered but Stage 3 has not landed."
    )
