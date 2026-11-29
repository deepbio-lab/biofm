"""The model contract.

Four methods, not two. Helical's framework exposes ``process_data`` and
``get_embeddings``; that is enough for representation learning and not enough
for variant effect work, which needs per-token likelihoods, nor for honest
model selection, which needs machine-readable capability metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, Sequence, runtime_checkable

import numpy as np

Modality = Literal["protein", "dna", "rna", "singlecell"]

# Licences under which a commercial service may be offered. Anything else is
# research-only until a lawyer says otherwise.
COMMERCIAL_OK = frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause"})


@dataclass(frozen=True)
class Capabilities:
    """Everything needed to choose a model without downloading it.

    ``licence`` is a first-class field. No other toolkit in this space reports
    it, and a researcher who fine-tunes a CC-BY-NC model for a service they
    intend to sell has a problem no accuracy metric will reveal.
    """

    name: str
    modality: Modality
    hf_repo: str
    params_m: float
    licence: str
    vram_floor_gib: float | None
    cpu_runnable: bool
    max_context: int
    extra: str
    notes: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def commercial_use(self) -> bool:
        """True only when the licence is unambiguously permissive."""
        return self.licence in COMMERCIAL_OK

    @property
    def licence_status(self) -> str:
        if self.commercial_use:
            return "permissive"
        if "NC" in self.licence.upper():
            return "non-commercial"
        if self.licence in ("", "unknown", "none-declared"):
            return "undeclared"
        return "review-required"


@runtime_checkable
class BioFMBackend(Protocol):
    """What every model backend must implement."""

    def capabilities(self) -> Capabilities:
        """Static metadata. Must not load weights."""
        ...

    def process_data(self, sequences: Sequence[str]) -> object:
        """Validate and tokenise. Raises before any weight is touched."""
        ...

    def embed(self, batch: object) -> np.ndarray:
        """Return a (n, d) float32 array of per-sequence embeddings."""
        ...

    def score(self, batch: object) -> np.ndarray:
        """Return per-sequence log-likelihoods under the model.

        This is what variant-effect and resistance-mutation work needs, and it
        is the method Helical's contract omits.
        """
        ...
