from __future__ import annotations

import math
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "slicer" / "ImplantVN"
for path in (ROOT, EXT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ImplantVNLib.logic.pano_step import PanoStepError, _preview_config, load_pano_bsr_preset  # noqa: E402
from ImplantVNLib.logic.reslice_measure_step import (  # noqa: E402
    ResliceMeasureError,
    implant_mpr,
    mpr_angle_from_handle_deg,
    wrap_signed_angle_deg,
)
from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn.pano import ArchCurve, render_panoramic  # noqa: E402
from ImplantVNLib.ui.reslice_measure_panel import ResliceMeasurePanel  # noqa: E402


@pytest.mark.parametrize(
    "angle, expected",
    [(-540, -180), (-180.1, 179.9), (-180, -180), (0, 0),
     (180, 180), (180.1, -179.9), (360, 0), (540, 180)],
)
def test_bsr_signed_angle_wrap_analytic(angle: float, expected: float) -> None:
    assert wrap_signed_angle_deg(angle) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True, False, np.bool_(True), None, "30"])
def test_bsr_signed_angle_wrap_rejects_nonfinite(value) -> None:
    with pytest.raises(ResliceMeasureError):
        wrap_signed_angle_deg(value)
    with pytest.raises(ResliceMeasureError):
        implant_mpr((0, 0, 0), (0, 0, 1), angle_deg=value)


@pytest.mark.parametrize("current, start, end, expected", [
    (170, 150, 170, -170),
    (-170, -150, -170, 170),
    (30, -150, -130, 50),
    (-180, -180, -180, -180),
    (180, -180, -180, 180),
])
def test_bsr_handle_delta(current, start, end, expected):
    assert mpr_angle_from_handle_deg(end, current - start) == pytest.approx(expected)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True, None, "invalid"])
def test_invalid_angle_restores_mpr_views(value):
    panel = object.__new__(ResliceMeasurePanel)
    panel.angle = SimpleNamespace(value=value)
    panel.angle_slider = Mock()
    panel.follow = SimpleNamespace(checked=True)
    panel._edit_block_reason = Mock(return_value=None)
    panel._restore_views = Mock()
    panel.mpr_status = Mock()
    panel._sync_mpr()
    panel._restore_views.assert_called_once()
    panel.mpr_status.setText.assert_called_once()
    panel.angle_slider.setValue.assert_not_called()


def test_slider_ignores_changes_when_editing_is_blocked():
    panel = object.__new__(ResliceMeasurePanel)
    panel._disposed = False
    panel.angle = Mock()
    panel.angle_slider = Mock()
    panel._edit_block_reason = Mock(return_value="BLOCKED")
    panel._sync_mpr = Mock()
    panel._angle_slider_changed(1200)
    panel.angle.setValue.assert_not_called()
    panel._sync_mpr.assert_not_called()


def test_pano_preset_is_observed_bsr_value() -> None:
    preset = load_pano_bsr_preset()
    assert preset["preset_source"] == "bsr_observed"
    assert preset["bsr_va"] == "BP!140de23a0"
    assert preset["slab_thickness_mm"] == 15.0
    assert preset["requires_doctor_confirmation"] is True


@pytest.mark.parametrize("changes", [
    {"preset_source": "unknown"}, {"bsr_va": "unknown"},
    {"requires_doctor_confirmation": False}, {"requires_doctor_confirmation": 1},
    {"status_label": "approved"}, {"slab_thickness_mm": True},
    {"slab_thickness_mm": 0}, {"slab_thickness_mm": 41},
    {"slab_thickness_mm": math.nan}, {"slab_thickness_mm": math.inf},
])
def test_pano_preset_rejects_invalid_fields(tmp_path, changes):
    path = tmp_path / "preset.json"
    path.write_text(json.dumps({**load_pano_bsr_preset(), **changes}), encoding="utf-8")
    with pytest.raises(PanoStepError):
        load_pano_bsr_preset(path)


@pytest.mark.parametrize("content", [None, "{", "[]", "null"])
def test_pano_preset_rejects_missing_or_malformed_file(tmp_path, content):
    path = tmp_path / "preset.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(PanoStepError):
        load_pano_bsr_preset(path)


@pytest.mark.parametrize("axis, sign", [(0, 1), (0, -1), (1, 1), (1, -1)])
def test_pano_slab_physical_thickness_on_anisotropic_circle(axis, sign):
    """An analytic linear GV ramp gives the exact MIP boundary (no marker interpolation ambiguity)."""
    radius = 25.0
    theta = np.linspace(-np.pi / 2, np.pi / 2, 257)
    s = radius * (theta - theta[0])
    points = radius * np.column_stack((np.sin(theta), -np.cos(theta), np.zeros_like(theta)))
    tangents = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    arch = ArchCurve(points[::32], s, points, tangents, points / radius,
                     float(s[-1]), float(s[128]), "combined")
    spacing = (0.3, 0.6, 0.3)
    affine = np.diag((*spacing, 1.0))
    affine[:3, 3] = (-39.0, -39.0, -1.5)
    k, j, i = np.ogrid[:11, :131, :261]
    coord = (i * spacing[0] + affine[0, 3], j * spacing[1] + affine[1, 3])[axis]
    data = np.broadcast_to(100 + sign * coord, (11, 131, 261)).copy()
    volume = Volume(data, affine, spacing, "synthetic")
    slab = load_pano_bsr_preset()["slab_thickness_mm"]
    cfg = replace(_preview_config(volume, points, slab),
                  pixel_spacing_s_mm=float(s[-1] / 128), pixel_spacing_z_mm=0.3)
    pano = render_panoramic(volume, arch, config=cfg)
    # At the termini the normals are parallel to X; at the apex parallel to Y.
    cols = (0, 128) if axis == 0 else (64,)
    for col in cols:
        center = points[2 * col, axis]
        expected = 100 + sign * center + 7.5
        np.testing.assert_allclose(pano.image[:, col], expected, atol=1e-5, rtol=0)


def test_mpr_rotation_is_periodic_with_signed_bsr_wrap() -> None:
    platform = (10.0, 20.0, 30.0)
    axis = (0.0, 0.0, 1.0)
    bl = (1.0, 0.0, 0.0)
    a = implant_mpr(platform, axis, bl, angle_deg=-180.1)
    b = implant_mpr(platform, axis, bl, angle_deg=179.9)
    assert a.Slice_BL == pytest.approx(b.Slice_BL, abs=1e-10)
    assert a.Slice_MD == pytest.approx(b.Slice_MD, abs=1e-10)
