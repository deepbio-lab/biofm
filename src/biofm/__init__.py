"""biofm -- a Python toolkit for biological foundation models.

Homology-controlled splits and baselines are built into every reported number.
Runs on your laptop; your data never leaves it.

The package core imports no model and no deep-learning framework. Backends live
behind extras (``biofm[protein]``, ``biofm[dna]``, ...) because their dependency
pins cannot be satisfied simultaneously -- see ``docs/architecture.md``.
"""

from biofm.contract import Capabilities, BioFMBackend, Modality
from biofm.errors import (
    BiofmError,
    BackendUnavailable,
    LicenceRestricted,
    SplitManifestRequired,
    UnknownModel,
)
from biofm.registry import get_model, list_models, register

__version__ = "0.1.0.dev0"

__all__ = [
    "Capabilities",
    "BioFMBackend",
    "Modality",
    "BiofmError",
    "BackendUnavailable",
    "LicenceRestricted",
    "SplitManifestRequired",
    "UnknownModel",
    "get_model",
    "list_models",
    "register",
    "__version__",
]
