"""Offline unit tests on a synthetic plate and disconnected chambers."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic import sinus_step
from ImplantVNLib.ui.sinus_panel import attach_sinus_panel, register_sinus_step
from ivn.geom.dicom_io import Volume
from ivn.sinus import SinusError
from ivn.sinus_lift import RidgeLiftPlanSpec, SinusLiftPlanSpec

SEED = (22.5, -12.5, 8.0)
AXIS = (0.0, 0.0, 1.0)
PLATFORM = (22.5, -12.5, 1.5)


@pytest.fixture
def phantom():
    k, j, i = np.ogrid[:81, :81, :81]
    x = (i - 40) * 0.5
    y = (j - 40) * 0.5
    z = k * 0.5 - 16
    bone = ((z >= 0) & (z <= 5)) | ((z >= 12.5) & (z <= 14))
    air_z = (z >= 5.5) & (z <= 12)
    picked = air_z & (abs(x) <= 3) & (abs(y) <= 3)
    neighbour = air_z & (x >= 5) & (x <= 10) & (abs(y) <= 8)
    data = np.where(picked | neighbour, -850, np.where(bone, 950, 100)).astype(np.int16)
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    affine[:3, 3] = (SEED[0] - 20, SEED[1] - 20, -16)
    volume = Volume(data, affine, (0.5,) * 3, "SYNTHETIC")
    preset = replace(sinus_step.load_sinus_preset(), roi_size_mm=(24.0, 24.0, 28.0))
    implant = SimpleNamespace(platform_lps=PLATFORM, axis_lps=AXIS, length_mm=7.0, diameter_mm=2.0)
    return volume, preset, implant, picked


def test_seeded_sinus_with_implant(phantom):
    volume, preset, implant, picked = phantom
    lift_spec = SinusLiftPlanSpec(PLATFORM, AXIS, 1.0, 1.5, "lateral")
    result = sinus_step.run_sinus_step(
        volume, seed_lps=SEED, preset=preset, implant=implant, lift_spec=lift_spec,
    )
    seg = result.segmentation
    assert np.array_equal(seg.air_mask, picked)
    assert seg.provenance["air_seed_lps"] == SEED
    assert seg.provenance["air_voxel_count"] == 13 * 13 * 14
    assert seg.provenance["review_status"] == "draft_ai"
    assert seg.provenance["status"] == "ESTIMATED"
    assert seg.provenance["preset_source"] == "ivn_synthetic_check"
    assert seg.provenance["user_edited"] is seg.provenance["requires_doctor_confirmation"] is True

    # Plate interfaces lie halfway between centers at z=-0.25 and z=5.25.
    # The leading mixed cell requires UNKNOWN in the actual K11h calculation.
    assert result.rbh_display_uncertified_mm == pytest.approx(5.5)
    assert result.rbh_lower_bound_mm is None
    assert result.rbh_lower_bound_after_budget_mm is None
    assert result.rbh_status == "UNKNOWN"
    assert sinus_step.UNKNOWN_RBH in result.display_lines()
    assert "RBH tham khảo (ESTIMATED) 5.50 mm" in result.display_lines()

    # K11's bounding-sphere pad starts at the center of the first mixed floor
    # cell minus half the cell diagonal. The platform starts in pure bone.
    true_protrusion = 7.0 - (5.25 - PLATFORM[2])
    expected_bound = true_protrusion + np.sqrt(3) * 0.25
    assert result.protrusion_upper_bound_mm == pytest.approx(expected_bound)
    assert result.protrusion_upper_bound_mm >= true_protrusion
    assert result.lift is not None, result.lift_error
    assert result.lift.rbh_lower_bound_mm is None
    assert result.lift.planned_volume_mm3 == pytest.approx(np.pi * 1.5**2 / 2, abs=0.3)
    assert result.lift.note in result.display_lines()
    assert "Chưa khảo sát vỏ mào và ổ nhổ răng" in result.lift.note


def test_connected_air_reaching_scan_face_refuses_lift_in_vietnamese(phantom):
    volume, preset, implant, _ = phantom
    # Connect the picked chamber to the final slice away from the measurement axis.
    volume.data[44:, 40, 45] = -850
    result = sinus_step.run_sinus_step(
        volume, seed_lps=SEED, preset=replace(preset, roi_size_mm=(24, 24, 32)),
        implant=implant, lift_spec=SinusLiftPlanSpec(PLATFORM, AXIS, 1, 1.5, "lateral"),
    )
    assert result.rbh_status == "UNKNOWN" and result.lift is None
    lines = "\n".join(result.display_lines())
    assert "chạm biên ảnh CBCT" in lines and "scan boundary" not in lines


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("side", [0, -1])
def test_follow_air_beyond_roi_only_if_connected(phantom, axis, side):
    volume, preset, implant, picked = phantom
    # A one-voxel tunnel from the selected chamber extends beyond the ROI.
    channel = [48, 45, 35]
    channel[axis] = slice(None, channel[axis] + 1) if side == 0 else slice(channel[axis], None)
    volume.data[tuple(channel)] = preset.air_threshold
    plan = SinusLiftPlanSpec(PLATFORM, AXIS, 1, 1.5, "lateral")
    args = dict(seed_lps=SEED, preset=preset, implant=implant, lift_spec=plan)
    cut = sinus_step.run_sinus_step(volume, **args)
    assert cut.lift is None and "chạm biên ảnh CBCT" in cut.lift_error
    assert cut.rbh_status == "UNKNOWN"
    # Break the tunnel outside the ROI. Neither the detached boundary voxel
    # nor a different chamber may veto a lift. The previews must be identical.
    channel[axis] = 1 if side == 0 else -2
    volume.data[tuple(channel)] = preset.air_threshold + 1
    closed = sinus_step.run_sinus_step(volume, **args)
    assert closed.lift is not None, closed.lift_error
    assert np.array_equal(closed.segmentation.air_mask, cut.segmentation.air_mask)
    assert np.all(closed.segmentation.air_mask[picked])


@pytest.mark.parametrize("socket", [False, True])
@pytest.mark.parametrize("height", [1, 50])
def test_crest_review_uses_the_measured_recess_even_if_lift_fails(phantom, socket, height):
    volume, preset, implant, _ = phantom
    if socket:
        j, i = np.ogrid[:81, :81]
        volume.data[32:35, np.hypot(j - 40, i - 40) <= 2] = 100
    spec = sinus_step.with_ridge_probe(
        SinusLiftPlanSpec(PLATFORM, AXIS, height, 1.5, "lateral"), preset.ridge_config,
        coronal_offset_mm=3, air_gv=-850, cancellous_gv=400,
    )
    result = sinus_step.run_sinus_step(volume, seed_lps=SEED, preset=preset, implant=implant, lift_spec=spec)
    text = "\n".join(result.display_lines())
    assert (result.lift is None) == (height == 50)
    assert "-1.50 mm so với platform" in text and "Chưa khảo sát" not in text
    assert ("Cần kiểm tra ổ nhổ răng" in text) is socket
    assert "Nghi thiếu vỏ mào" not in text


@pytest.mark.parametrize("bone_threshold", [599, 600, 650])
def test_uninformative_cortical_threshold_includes_equality(phantom, bone_threshold):
    volume, preset, implant, _ = phantom
    preset = replace(preset, bone_threshold=bone_threshold)
    spec = sinus_step.with_ridge_probe(
        SinusLiftPlanSpec(PLATFORM, AXIS, 1, 1.5, "lateral"), preset.ridge_config,
        coronal_offset_mm=3, air_gv=-750, cancellous_gv=250,  # cutoff = 600
    )
    result = sinus_step.run_sinus_step(volume, seed_lps=SEED, preset=preset, implant=implant, lift_spec=spec)
    assert result.lift is not None, result.lift_error
    assert ("Không đánh giá được vỏ mào" in result.lift.note) is (bone_threshold >= 600)


def test_remote_crest_reports_signed_depth_and_refuses_lift(phantom):
    volume, preset, implant, _ = phantom
    volume.data[22:25] = 950  # z = -5 .. -4, entry 6.5 mm coronal to platform
    preset = replace(preset, roi_size_mm=(24, 24, 32))
    spec = sinus_step.with_ridge_probe(
        SinusLiftPlanSpec(PLATFORM, AXIS, 1, 1.5, "lateral"), preset.ridge_config,
        coronal_offset_mm=7, air_gv=-850, cancellous_gv=400,
    )
    result = sinus_step.run_sinus_step(volume, seed_lps=SEED, preset=preset, implant=implant, lift_spec=spec)
    assert result.lift is None and result.rbh_status == "UNKNOWN"
    assert "-6.50 mm" in result.lift_error and "mào RBH (-1.75 mm)" in result.lift_error


def test_coronal_probe_does_not_move_platform_or_hide_socket_warning(phantom):
    volume, preset, implant, _ = phantom
    spec = sinus_step.with_ridge_probe(
        SinusLiftPlanSpec(PLATFORM, AXIS, 1.0, 1.5, "lateral"), preset.ridge_config,
        coronal_offset_mm=3, air_gv=-850, cancellous_gv=950,
    )
    assert spec.ridge_site_lps == (22.5, -12.5, -1.5)
    assert spec.site_lps == PLATFORM
    args = dict(seed_lps=SEED, preset=preset, implant=implant)
    plain = sinus_step.run_sinus_step(volume, **args, lift_spec=SinusLiftPlanSpec(PLATFORM, AXIS, 1, 1.5, "lateral"))
    legacy = RidgeLiftPlanSpec(spec.ridge_site_lps, AXIS, 1, 1.5, "lateral", ridge=spec.ridge)
    for plan in (spec, legacy):
        result = sinus_step.run_sinus_step(volume, **args, lift_spec=plan)
        assert result.lift is not None, result.lift_error
        assert result.lift.note in result.display_lines()
        assert "Nghi thiếu vỏ mào" in result.lift.note and "kiểm tra ổ nhổ răng" in result.lift.note
        assert result.rbh_status == "UNKNOWN" and result.rbh_lower_bound_after_budget_mm is None
        assert result.lift.planned_volume_mm3 == plain.lift.planned_volume_mm3
        assert result.protrusion_upper_bound_mm == plain.protrusion_upper_bound_mm


@pytest.mark.parametrize("origin", [PLATFORM, (22.5, -12.5, -5), (23, -12.5, -1.5)])
def test_invalid_ridge_origin_never_silently_skips_audit(phantom, origin):
    volume, preset, implant, _ = phantom
    spec = sinus_step.with_ridge_probe(
        SinusLiftPlanSpec(PLATFORM, AXIS, 1, 1.5, "lateral"), preset.ridge_config,
        coronal_offset_mm=3, air_gv=-850, cancellous_gv=950,
    )
    result = sinus_step.run_sinus_step(
        volume, seed_lps=SEED, preset=preset, implant=implant, lift_spec=replace(spec, ridge_site_lps=origin),
    )
    assert result.lift is None and result.lift_error
    assert result.rbh_status == "UNKNOWN"
    assert "Chưa khảo sát" in "\n".join(result.display_lines())


@pytest.mark.parametrize(
    ("seed", "size", "error"),
    [
        (None, (24.0, 24.0, 28.0), "hạt giống"),
        ((22.72, -12.28, 8.23), (0.1, 0.1, 0.1), "no voxel centers"),
        (SEED, (6.0, 6.0, 2.0), "bone mask"),
        ((22.5, -12.5, 4.0), (24.0, 24.0, 28.0), "Voxel tại hạt giống"),
        (SEED, (24.0, 24.0, 60.0), "outside volume FOV"),
    ],
)
def test_missing_invalid_or_empty_roi_fails_closed(phantom, seed, size, error):
    volume, preset, _, _ = phantom
    with pytest.raises(SinusError, match=error):
        sinus_step.run_sinus_step(volume, seed_lps=seed, preset=replace(preset, roi_size_mm=size))


def test_no_pose_keeps_preview_with_unknown_rbh(phantom):
    assert callable(attach_sinus_panel) and callable(register_sinus_step)
    volume, preset, _, _ = phantom
    result = sinus_step.run_sinus_step(volume, seed_lps=SEED, preset=preset)
    assert result.segmentation.air_mask.any()
    assert result.rbh_lower_bound_mm is None
    assert result.rbh_display_uncertified_mm is None
    assert result.protrusion_upper_bound_mm is None
    assert sinus_step.UNKNOWN_RBH in result.display_lines()


def test_truncated_crest_is_not_reported_as_rbh(phantom):
    volume, preset, implant, _ = phantom
    tight_preset = replace(preset, roi_size_mm=(24.0, 24.0, 15.0))
    result = sinus_step.run_sinus_step(volume, seed_lps=SEED, preset=tight_preset, implant=implant)
    assert result.segmentation.air_mask.any()
    assert result.rbh_lower_bound_mm is None
    assert result.rbh_display_uncertified_mm is None
    assert result.protrusion_upper_bound_mm is None
    assert "biên ROI" in result.rbh_reason


def test_numeric_rbh_bound_is_preserved_when_core_supplies_it(phantom, monkeypatch):
    volume, preset, _, _ = phantom
    real_measure = sinus_step.sinus.residual_bone_height

    def fixed_certified_interval(*args, **kwargs):
        # Exercise the UI adapter's numeric branch using the exact 0..5 mm
        # all-bone interval. K11h itself rejects the mixed leading cell above.
        rbh = real_measure(*args, **kwargs)
        return replace(rbh, rbh_lower_bound_mm=5.0, rbh_lower_bound_after_budget_mm=4.5, provenance={})

    monkeypatch.setattr(sinus_step.sinus, "residual_bone_height", fixed_certified_interval)
    result = sinus_step.run_sinus_step(volume, seed_lps=SEED, preset=preset, site_lps=PLATFORM)
    assert result.rbh_lower_bound_mm == 5.0
    assert result.rbh_lower_bound_after_budget_mm == 4.5
    assert result.rbh_display_uncertified_mm == pytest.approx(5.5)
    assert result.rbh_status == "CERTIFIED"
    assert sinus_step.UNKNOWN_RBH not in result.display_lines()
