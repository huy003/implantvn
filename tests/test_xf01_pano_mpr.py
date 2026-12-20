from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "slicer" / "ImplantVN"
for path in (ROOT, EXT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ImplantVNLib.logic.pano_step import load_pano_bsr_preset  # noqa: E402
from ImplantVNLib.logic.reslice_measure_step import (  # noqa: E402
    ResliceMeasureError,
    implant_mpr,
    wrap_signed_angle_deg,
)


@pytest.mark.parametrize(
    "angle, expected",
    [(-540, -180), (-180.1, 179.9), (-180, -180), (0, 0),
     (180, 180), (180.1, -179.9), (360, 0), (540, 180)],
)
def test_bsr_signed_angle_wrap_analytic(angle: float, expected: float) -> None:
    assert wrap_signed_angle_deg(angle) == pytest.approx(expected, abs=1e-12)


def test_bsr_signed_angle_wrap_rejects_nonfinite() -> None:
    with pytest.raises(ResliceMeasureError):
        wrap_signed_angle_deg(math.nan)


def test_pano_preset_is_observed_bsr_value() -> None:
    preset = load_pano_bsr_preset()
    assert preset["preset_source"] == "bsr_observed"
    assert preset["bsr_va"] == "BP!140de23a0"
    assert preset["slab_thickness_mm"] == 15.0
    assert preset["requires_doctor_confirmation"] is True


def test_mpr_rotation_is_periodic_with_signed_bsr_wrap() -> None:
    platform = (10.0, 20.0, 30.0)
    axis = (0.0, 0.0, 1.0)
    bl = (1.0, 0.0, 0.0)
    a = implant_mpr(platform, axis, bl, angle_deg=-180.1)
    b = implant_mpr(platform, axis, bl, angle_deg=179.9)
    assert a.Slice_BL == pytest.approx(b.Slice_BL, abs=1e-10)
    assert a.Slice_MD == pytest.approx(b.Slice_MD, abs=1e-10)
