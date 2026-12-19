"""Unit tests with analytic coordinates and synthetic voxel values."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_EXT = Path(__file__).resolve().parents[1]
for _root in (_EXT, _EXT.parents[1]):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from ivn import frames
from ivn.bone_quality import BoneQualityAssessment, BoneQualityError, reject_quantitative_density
from ImplantVNLib.logic.reslice_measure_step import (
    RAW_INTENSITY_LABEL,
    ResliceMeasureError,
    defined_markup_points_lps,
    implant_mpr,
    measure_angle_deg,
    measure_distance_mm,
    register_reslice_measure_step,
    sample_raw_intensity,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError
from ImplantVNLib.ui.reslice_measure_panel import attach_reslice_measure_panel


@pytest.mark.parametrize("angle, depth", [(0.0, 0.0), (90.0, 4.0), (28.0, 1.25), (-123.0, 7.0)])
def test_oblique_mpr_rotates_and_only_axial_center_moves(angle, depth):
    p = np.array([4.0, 6.0, 8.0])
    axis = np.array([1.0, 0.0, 1.0]) / math.sqrt(2)
    bl = np.array([0.0, 1.0, 0.0])
    md = np.array([-1.0, 0.0, 1.0]) / math.sqrt(2)
    planes = implant_mpr(p, 3 * axis, bl, angle_deg=angle, depth_mm=depth)
    theta = math.radians(angle)
    expected_bl = math.cos(theta) * bl + math.sin(theta) * md
    expected_md = -math.sin(theta) * bl + math.cos(theta) * md
    # axis[2] > 0 (maxillary-pointing): longitudinal slices enforce Superior (+Z) Y-up
    # with negated normal to preserve det(R) = +1 and horizontal X direction.
    expected = (
        (planes.Slice_BL, [expected_bl, axis, -expected_md], p),
        (planes.Slice_MD, [expected_md, axis, expected_bl], p),
        (planes.Slice_AxialImplant, [expected_bl, expected_md, axis], p + depth * axis),
    )
    for matrix, basis_lps, center_lps in expected:
        r = matrix[:3, :3]
        np.testing.assert_allclose(r, frames.lps_to_ras_points(basis_lps).T, atol=1e-12)
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(matrix[:3, 3], frames.lps_to_ras_points(center_lps)[0])
        assert np.linalg.det(r) == pytest.approx(1.0)


def test_mpr_preserves_fallback_warning_after_rotation():
    result = implant_mpr((0, 0, 0), (0, 0, 1), (0, 0, 9), angle_deg=90.0)
    assert result.frame.fallback_used
    assert result.frame.warning
    assert result.frame.u_bl_lps == pytest.approx((-1, 0, 0), abs=1e-12)


def test_analytic_distance_and_angles():
    assert measure_distance_mm((1, 2, 3), (3, 5, 9)) == pytest.approx(7.0)
    assert measure_angle_deg((4, 4, 1), (5, 4, 1), (-1, 2, 1), (0, 3, 1)) == pytest.approx(45.0)
    assert measure_angle_deg((0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 1, 2)) == pytest.approx(90.0)
    assert measure_angle_deg((0, 0, 0), (1, 0, 0), (0, 0, 0), (-5, 0, 0)) == pytest.approx(180.0)
    assert measure_angle_deg((0, 0, 0), (1, 0, 0), (1, 1, 1), (2, 1, 1)) == pytest.approx(0.0)


@pytest.mark.parametrize("invalid", [(0, 0, 0), (0, np.nan, 0), (1, 0)])
def test_invalid_axis_fails_closed(invalid):
    with pytest.raises(frames.FrameError):
        implant_mpr((0, 0, 0), invalid)
    with pytest.raises(frames.FrameError):
        sample_raw_intensity(np.zeros((3, 3, 3)), np.eye(4), (0, 0, 0), invalid, [0, 1])


def test_invalid_rulers_and_reslice_controls_fail_closed():
    with pytest.raises(ResliceMeasureError):
        measure_distance_mm((0, 0, 0), (0, 0, 0))
    with pytest.raises(ResliceMeasureError):
        measure_angle_deg((0, 0, 0), (1, 0, 0), (2, 2, 2), (2, 2, 2))
    with pytest.raises(ResliceMeasureError):
        measure_distance_mm((0, 0, 0), (np.nan, 0, 0))
    with pytest.raises(ResliceMeasureError):
        implant_mpr((0, 0, 0), (0, 0, 1), angle_deg=np.inf)
    with pytest.raises(frames.FrameError):
        implant_mpr((0, 0, 0), (0, 0, 1), depth_mm=np.nan)


def test_raw_samples_in_rotated_anisotropic_volume():
    k, j, i = np.indices((5, 4, 3))
    data = 100 * k + 10 * j + i
    affine = np.array([[0.0, -2.0, 0.0, 20.0], [0.5, 0.0, 0.0, -4.0],
                       [0.0, 0.0, 3.0, 10.0], [0.0, 0.0, 0.0, 1.0]])
    profile = sample_raw_intensity(data, affine, (16.0, -3.5, 10.0), (0, 0, 3), [0, 2, 6, 12])
    assert profile.raw_intensity == (21.0, 121.0, 221.0, 421.0)
    assert profile.depths_mm == (0.0, 2.0, 6.0, 12.0)
    assert profile.label == RAW_INTENSITY_LABEL


@pytest.mark.parametrize("data, affine, depths", [
    (None, np.eye(4), [0]),
    (np.zeros((3, 3, 3)), None, [0]),
    (np.zeros((3, 3, 3)), np.diag([0.0, 1.0, 1.0, 1.0]), [0]),
    (np.zeros((3, 3, 3)), np.eye(4), [0, 3]),
    (np.full((3, 3, 3), np.nan), np.eye(4), [0]),
])
def test_missing_data_or_out_of_bounds_sample_fails_closed(data, affine, depths):
    with pytest.raises(ResliceMeasureError):
        sample_raw_intensity(data, affine, (0, 0, 0), (0, 0, 1), depths)


def test_markup_world_points_convert_once_and_preview_is_not_measurable():
    class Markup:
        PositionDefined = 2
        statuses = [2, 2]

        def GetNumberOfControlPoints(self):
            return 2

        def GetNthControlPointPositionStatus(self, index):
            return self.statuses[index]

        def GetNthControlPointPositionWorld(self, index, point):
            point[:] = [(3, -5, 8), (4, -2, 8)][index]
            return 1

    node = Markup()
    np.testing.assert_array_equal(defined_markup_points_lps(node, 2), [(-3, 5, 8), (-4, 2, 8)])
    node.statuses[1] = 1
    with pytest.raises(ResliceMeasureError):
        defined_markup_points_lps(node, 2)


def _step():
    session = SimpleNamespace(
        demo_bundle=SimpleNamespace(is_real=True),
        demo_scene=None,
        gate=WorkflowGate(pathway="mandible"),
        plan_edit=None,
        step_available=lambda number: number == 5,
    )
    return register_reslice_measure_step(session)


def test_doctor_signed_form_is_separate_from_review_and_raw_values():
    step = _step()
    payload = {"cortical": "thin", "trabecular": "sparse_visual", "defect": "none_observed", "notes": ""}
    for invalid in ({"notes": "650 HU"}, {"notes": "Misch D3"}, {"gray_value": 365}):
        with pytest.raises(BoneQualityError):
            step.save_assessment(dict(payload, **invalid), actor="SYNTHETIC-CLINICIAN")
        assert step.assessment is None
        assert step.session.gate.graph.a["bone_quality_form"].state == "draft_ai"
    with pytest.raises(WorkflowGateError):
        step.save_assessment(payload, actor="AI")
    record = step.save_assessment(payload, actor="SYNTHETIC-CLINICIAN")
    assert isinstance(record.assessment, BoneQualityAssessment)
    assert record.assessment.assessor == "SYNTHETIC-CLINICIAN"
    assert record.user_edited and record.requires_doctor_confirmation
    reject_quantitative_density(record.to_dict())
    assert step.session.gate.graph.a["bone_quality_form"].state == "edited_by_clinician"
    edited = step.save_assessment(dict(payload, cortical="moderate"), actor="SYNTHETIC-CLINICIAN")
    assert edited.assessment.cortical == "moderate"
    assert step.session.gate.graph.a["bone_quality_form"].version == 2
    assert step.session.gate.graph.a["implant_candidates"].state == "draft_ai"
    step.session.demo_bundle = SimpleNamespace(is_real=True)
    assert step.sync_case()
    assert step.assessment is None


def test_panel_hook_imports_offline_and_missing_pose_or_volume_fails_closed():
    assert callable(attach_reslice_measure_panel)
    step = _step()
    with pytest.raises(ResliceMeasureError, match="trục implant"):
        step.pose()
    planes = implant_mpr((0, 0, 0), (0, 0, 1))
    with pytest.raises(ResliceMeasureError, match="volume CBCT"):
        step.apply_mpr(planes, {})
