"""Unit checks for the synthetic outlet and platform settings."""
from dataclasses import replace

import pytest

from tests import test_audit_a1135 as phantom
from ImplantVNLib.logic import sinus_step
from ivn import sinus


@pytest.mark.parametrize("fraction", [None, 0, 1, -0.1, True, float("nan"), float("inf")])
def test_invalid_chamber_fraction(fraction):
    preset = sinus_step.load_sinus_preset()
    assert preset.outlet_preset_source == "ivn_synthetic_check"
    with pytest.raises(sinus.SinusError):
        replace(preset, min_chamber_core_fraction=fraction)


@pytest.mark.parametrize("gv", [phantom.AIR, phantom.SOFT, 101, 400, 599])
@pytest.mark.parametrize("lift", [None, phantom.PLAIN])
def test_subthreshold_platform_never_certifies_bone(gv, lift, monkeypatch):
    volume = phantom._phantom()
    ijk = volume.lps_to_index(phantom.PLATFORM)[0].astype(int)
    volume.data[tuple(ijk[::-1])] = gv
    measure = sinus.residual_bone_height

    def bounded(*args, **kwargs):
        return replace(measure(*args, **kwargs), rbh_lower_bound_mm=4, rbh_lower_bound_after_budget_mm=3)

    monkeypatch.setattr(sinus, "residual_bone_height", bounded)
    monkeypatch.setattr(sinus_step.sinus_lift, "residual_bone_height", bounded)
    result = phantom._run(volume, lift)
    assert result.rbh_lower_bound_mm is result.rbh_lower_bound_after_budget_mm is None
    if result.lift:
        assert result.lift.rbh_lower_bound_mm is result.lift.rbh_lower_bound_after_budget_mm is None
    text = phantom._text(result)
    assert ("khoảng rỗng" in text) == (gv <= phantom.SOFT)
    assert ("Cần kiểm tra ổ nhổ răng" in text) == (gv <= phantom.SOFT)
    assert ("có thể là xương xốp" in text) == (gv > phantom.SOFT)
