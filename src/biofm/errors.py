"""Exception hierarchy.

Every refusal the toolkit makes is a named exception, not a warning. A warning
can be ignored by an agent driving the CLI; a non-zero exit cannot.
"""

from __future__ import annotations


class BiofmError(Exception):
    """Base class for every error raised by biofm."""


class UnknownModel(BiofmError):
    """The requested model is not in the registry."""


class BackendUnavailable(BiofmError):
    """The backend exists but its optional dependencies are not installed."""

    def __init__(self, model: str, extra: str, missing: str) -> None:
        super().__init__(
            f"Backend for {model!r} needs the {extra!r} extra; {missing} is not importable. "
            f"Install it with: pip install 'biofm[{extra}]'"
        )
        self.model = model
        self.extra = extra


class LicenceRestricted(BiofmError):
    """The model's licence does not permit the declared use."""

    def __init__(self, model: str, licence: str, use: str) -> None:
        super().__init__(
            f"{model!r} is released under {licence!r}, which does not permit {use} use. "
            f"Pass allow_restricted=True to override for internal research only, "
            f"and record that decision."
        )
        self.model = model
        self.licence = licence


class SplitManifestRequired(BiofmError):
    """An evaluation was requested without a declared split.

    This is the central refusal in biofm. A metric computed on an undeclared
    split is not a result, because nothing records whether homologous sequences
    crossed the train/test boundary. Build one with ``biofm split``.
    """

    def __init__(self) -> None:
        super().__init__(
            "Refusing to report a metric without a split manifest. "
            "A random split of homologous sequences inflates every score. "
            "Create one with: biofm split --input <fasta> --out <manifest.json>"
        )
