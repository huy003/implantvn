"""Unit probes for Step 2. Real Qt/MRML runs in scripts/slicer_pano_cpr_check.py."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic.pano_step import PanoStepPresenter, cpr_section
from ImplantVNLib.ui.main_shell import ImplantVNShellView
from ImplantVNLib.ui.pano_panel import PanoPanel
from ivn.frames import lps_to_ras_points
from ivn.geom.dicom_io import Volume
from ivn.pano import PanoError


class _Curve:
    def __init__(self):
        self.points = lps_to_ras_points([[-16, 10, 0], [-12, -3, 0], [0, -10, 0],
                                         [12, -3, 0], [16, 10, 0]])
        self.defined = len(self.points)

    def GetNumberOfDefinedControlPoints(self):
        return self.defined

    def GetNumberOfControlPoints(self):
        return len(self.points)

    def GetNthControlPointPositionWorld(self, i, pos):
        pos[:] = self.points[i]


def _linear_volume(angle=0):
    """Anisotropic grid with the exact field 500 + x + 2y + 3z in LPS."""
    c, s = np.cos(angle), np.sin(angle)
    spacing = (1.0, 1.1, 1.2)
    affine = np.eye(4)
    affine[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.diag(spacing)
    affine[:3, 3] = -affine[:3, :3] @ np.full(3, 40)
    a, b, d, intercept = np.array([1, 2, 3, 500]) @ affine
    k, j, i = np.ogrid[:81, :81, :81]
    return Volume(a * i + b * j + d * k + intercept, affine, spacing, "synthetic")


@pytest.mark.parametrize("angle", [0, np.pi / 6, np.pi])
def test_section_linear_field_and_orientation(angle):
    vol, curve = _linear_volume(angle), _Curve()
    curve.points = curve.points[::-1]
    presenter = PanoStepPresenter()
    state = presenter.preview_from_markups(curve, vol, 16)
    assert state.review_status == "draft_ai" and state.pano_metadata["label"] == "ESTIMATED"
    assert state.pano_metadata["requires_doctor_confirmation"] is True
    assert state.suggested_target_fdi is state.selected_target_fdi is state.confirmed_target_fdi is None
    assert state.requires_manual_selection and not state.can_proceed
    arch, pano = state.arch_curve, state.panoramic
    assert arch.sample_points_lps[0, 0] == pytest.approx(-16)
    for idx in (0, len(arch.sample_s_mm) // 2, len(arch.sample_s_mm) - 1):
        image = cpr_section(vol, pano, idx)
        x, y, _ = arch.sample_points_lps[idx]
        nx, ny, _ = arch.sample_buccal_normals_lps[idx]
        expected = (500 + x + 2 * y + 3 * pano.z_mm_coords[:, None]
                    + (nx + 2 * ny) * np.linspace(-8, 8, 41))
        np.testing.assert_allclose(image, expected, atol=4e-5, rtol=0)
        assert image[0, 20] > image[-1, 20]
    for bad in (-1, len(arch.sample_s_mm), 1.5, True):
        with pytest.raises(PanoError):
            cpr_section(vol, pano, bad)


def test_failed_edit_clears_draft_then_rebuilds():
    presenter, curve, volume = PanoStepPresenter(), _Curve(), _linear_volume()
    first = presenter.preview_from_markups(curve, volume, 16)
    curve.defined -= 1
    with pytest.raises(PanoError):
        presenter.preview_from_markups(curve, volume, 16)
    assert presenter.state.panoramic is None
    curve.defined += 1
    old = curve.points[2].copy()
    for invalid in (curve.points[1], [0, 200, 0], [0, np.nan, 0]):
        curve.points[2] = invalid
        with pytest.raises(PanoError):
            presenter.preview_from_markups(curve, volume, 16)
        assert presenter.state.pano_image is None
    curve.points[2] = old + [0, 2, 0]
    second = presenter.preview_from_markups(curve, volume, 16)
    assert not np.array_equal(first.pano_image, second.pano_image)
    assert not np.array_equal(cpr_section(volume, first.panoramic, 128),
                              cpr_section(volume, second.panoramic, 128))
    volume.affine[0, 3] += 100
    with pytest.raises(PanoError, match="FOV"):
        cpr_section(volume, second.panoramic, 128)


@pytest.mark.parametrize("change", ["closed", "advanced", "step", "patient", "case", "scene", "audit"])
def test_shell_discards_stale_panel_once(change):
    shell = ImplantVNShellView.__new__(ImplantVNShellView)
    volume = Mock()
    session = NS(demo_scene=NS(volume_node=volume), demo_bundle=object(), current_step=2,
                 layers=NS(mode="clinician"), step_available=Mock(return_value=True),
                 gate=NS(is_intake_blocked=False))
    shell.session = session
    shell._closing = shell._loading = False
    shell.chairside = NS(advanced=NS(checked=True))
    shell.pano_box = Mock(collapsed=False)
    panel = PanoPanel.__new__(PanoPanel)
    panel._disposed = False
    panel.session, panel.bundle = session, session.demo_bundle
    panel.volume_node, panel.display_node = volume, volume.GetDisplayNode()
    panel.dispose, panel.refresh, panel.widget = Mock(), Mock(), Mock()
    shell.pano_panel = panel
    shell._refresh_pano()
    panel.refresh.assert_called_once()
    if change == "closed":
        shell.pano_box.collapsed = True
    elif change == "advanced":
        shell.chairside.advanced.checked = False
    elif change == "step":
        session.current_step = 3
    elif change == "patient":
        session.layers.mode = "patient_consultation"
    elif change == "case":
        session.demo_bundle = object()
    elif change == "scene":
        shell._closing = True
    else:
        session.step_available.return_value = False
    shell._refresh_pano()
    shell._refresh_pano()
    assert shell.pano_panel is None and shell.pano_box.collapsed
    panel.dispose.assert_called_once()
