"""The registry must be importable with nothing installed, and must not lie
about licences."""

import pytest

from biofm import list_models, get_model
from biofm.errors import LicenceRestricted, UnknownModel


def test_registry_imports_without_torch():
    assert len(list_models()) >= 8


def test_esm2_is_permissive_and_cpu_runnable():
    cap = get_model("esm2-650m")
    assert cap.licence == "MIT"
    assert cap.commercial_use is True
    assert cap.cpu_runnable is True


def test_non_commercial_model_is_refused_for_commercial_use():
    with pytest.raises(LicenceRestricted):
        get_model("nt-v2-250m", for_commercial_use=True)


def test_non_commercial_model_allowed_with_explicit_override():
    cap = get_model("nt-v2-250m", for_commercial_use=True, allow_restricted=True)
    assert cap.licence_status == "non-commercial"


def test_undeclared_licence_is_flagged():
    assert get_model("dnabert2-117m").licence_status == "undeclared"


def test_unknown_model_raises():
    with pytest.raises(UnknownModel):
        get_model("no-such-model")


def test_gpu_only_models_are_marked():
    assert get_model("evo2-7b").cpu_runnable is False
    assert get_model("evo2-7b").vram_floor_gib == 16.8
