"""Model registry.

Licence and compute metadata for every supported model, verified against the
Hugging Face model cards. Loading this module imports no model and no torch, so
``biofm list-models`` works on a machine with nothing installed.

Licences recorded here are a convenience, not legal advice. Verify at source
before shipping anything commercial.
"""

from __future__ import annotations

from biofm.contract import Capabilities
from biofm.errors import LicenceRestricted, UnknownModel

_REGISTRY: dict[str, Capabilities] = {}


def register(cap: Capabilities) -> Capabilities:
    """Add a model to the registry. Later registration wins, so a user can
    override a built-in entry with a local fine-tune of their own."""
    _REGISTRY[cap.name] = cap
    for alias in cap.aliases:
        _REGISTRY[alias] = cap
    return cap


def list_models(modality: str | None = None, commercial_only: bool = False
                ) -> list[Capabilities]:
    seen: dict[str, Capabilities] = {}
    for cap in _REGISTRY.values():
        seen[cap.name] = cap
    out = sorted(seen.values(), key=lambda c: (c.modality, c.name))
    if modality:
        out = [c for c in out if c.modality == modality]
    if commercial_only:
        out = [c for c in out if c.commercial_use]
    return out


def get_model(name: str, *, for_commercial_use: bool = False,
              allow_restricted: bool = False) -> Capabilities:
    """Look up a model, refusing a licence mismatch unless explicitly overridden."""
    try:
        cap = _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted({c.name for c in _REGISTRY.values()}))
        raise UnknownModel(f"{name!r} is not registered. Known models: {known}") from None
    if for_commercial_use and not cap.commercial_use and not allow_restricted:
        raise LicenceRestricted(cap.name, cap.licence, "commercial")
    return cap


# --------------------------------------------------------------------------
# Built-in models. Licences checked against Hugging Face model cards.
# --------------------------------------------------------------------------

register(Capabilities(
    name="esm2-150m", modality="protein", hf_repo="facebook/esm2_t30_150M_UR50D",
    params_m=148.1, licence="MIT", vram_floor_gib=None, cpu_runnable=True,
    max_context=1024, extra="protein",
    notes="Measured 0.21 s/seq and 1.01 GiB peak RSS on 14 CPU cores. Default for laptops.",
    aliases=("esm2_t30_150M_UR50D",),
))

register(Capabilities(
    name="esm2-650m", modality="protein", hf_repo="facebook/esm2_t33_650M_UR50D",
    params_m=651.0, licence="MIT", vram_floor_gib=None, cpu_runnable=True,
    max_context=1024, extra="protein",
    notes="Measured 0.52 s/seq and 2.96 GiB peak RSS on 14 CPU cores. Default backbone.",
    aliases=("esm2_t33_650M_UR50D",),
))

register(Capabilities(
    name="esmc-300m", modality="protein", hf_repo="biohub/ESMC-300M",
    params_m=300.0, licence="MIT+other", vram_floor_gib=None, cpu_runnable=True,
    max_context=2048, extra="protein",
    notes="Model card carries a supplementary licence. Legal review before commercial use. "
          "Needs torch>=2.11, which conflicts with the mamba-ssm wheel line used by caduceus.",
))

register(Capabilities(
    name="dnabert2-117m", modality="dna", hf_repo="zhihan1996/DNABERT-2-117M",
    params_m=117.0, licence="none-declared", vram_floor_gib=None, cpu_runnable=True,
    max_context=512, extra="dna",
    notes="No licence declared on the model card despite heavy use. Verify at source.",
))

register(Capabilities(
    name="nt-v2-250m", modality="dna",
    hf_repo="InstaDeepAI/nucleotide-transformer-v2-250m-multi-species",
    params_m=250.0, licence="CC-BY-NC-SA-4.0", vram_floor_gib=None, cpu_runnable=True,
    max_context=2048, extra="dna",
    notes="NON-COMMERCIAL and share-alike. Research use only.",
))

register(Capabilities(
    name="hyenadna-450k", modality="dna", hf_repo="LongSafari/hyenadna-medium-450k-seqlen-hf",
    params_m=6.6, licence="BSD-3-Clause", vram_floor_gib=None, cpu_runnable=True,
    max_context=450_000, extra="dna",
    notes="Long context, permissive licence, small. Good first nucleotide backbone.",
))

register(Capabilities(
    name="caduceus-131k", modality="dna",
    hf_repo="kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16",
    params_m=7.9, licence="Apache-2.0", vram_floor_gib=8.0, cpu_runnable=False,
    max_context=131_072, extra="dna",
    notes="Needs mamba-ssm and causal-conv1d CUDA kernels. Own container.",
))

register(Capabilities(
    name="evo2-7b", modality="dna", hf_repo="arcinstitute/evo2_7b",
    params_m=7000.0, licence="Apache-2.0", vram_floor_gib=16.8, cpu_runnable=False,
    max_context=1_048_576, extra="dna",
    notes="Measured elsewhere at 16.8 GiB VRAM for 8 kb context, 30.4 GiB at 33 kb. "
          "Needs vortex and transformer-engine. Specialist tool, own container.",
))

register(Capabilities(
    name="geneformer", modality="singlecell", hf_repo="ctheodoris/Geneformer",
    params_m=10.0, licence="Apache-2.0", vram_floor_gib=None, cpu_runnable=True,
    max_context=4096, extra="singlecell",
    notes="Single-cell. Lowest priority: well covered by existing tools.",
))
