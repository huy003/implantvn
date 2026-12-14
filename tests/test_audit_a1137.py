"""AUDIT-37: independent hostile probes for A11-37 (``3f0d814``).

Regression cases from docs/audit/AUDIT_A11_37.md. All data is
synthetic and reuses the AUDIT-35 phantom.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_audit_a1135 as base  # noqa: E402
from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn.graft_region import GraftRegionError, RidgeProbe  # noqa: E402
from ivn.sinus_lift import SinusLiftError, SinusLiftPlanSpec, require_connected_air_in_fov  # noqa: E402

sinus_step = base.sinus_step
PLAIN = base.PLAIN


def _zyx():
    return np.meshgrid(base.Z, base.X, base.X, indexing="ij")


# --- B1: the connectivity walk itself ----------------------------------------

@pytest.mark.parametrize("reaches_face", [True, False])
def test_air_walk_follows_a_path_that_leaves_and_reenters_the_roi(reaches_face):
    # Out through ROI x_max, along y, back across the ROI in -x, up to the k_max face.
    air = np.zeros((40, 40, 40), dtype=bool)
    air[10, 10, 10:31] = True
    air[10, 10:31, 30] = True
    air[10, 30, 3:31] = True
    air[10:(40 if reaches_face else 39), 30, 3] = True
    volume = Volume(np.where(air, -850, 100).astype(np.int16), np.eye(4), (1.0,) * 3, "SYNTHETIC")
    seed = np.zeros_like(air)
    seed[10, 10, 10:13] = True
    seg = SimpleNamespace(air_mask=seed, air_threshold=-400.0,
                          provenance={"roi_voxel_bounds_kji": ((8, 13), (8, 13), (8, 13))})
    if reaches_face:
        with pytest.raises(SinusLiftError, match="chạm biên"):
            require_connected_air_in_fov(volume, seg)
    else:
        require_connected_air_in_fov(volume, seg)


# --- B2: depth window --------------------------------------------------------

@pytest.mark.parametrize("delta,accepted", [(2.4, True), (2.5, True), (2.6, False)])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("offset", [1.0, 6.0])
def test_crest_depth_window_is_2p5_mm_whatever_the_pull_back(delta, accepted, sign, offset):
    probe = RidgeProbe(sinus_step.load_sinus_preset().ridge_config, -850, 400)
    crest = -0.25
    audit = SimpleNamespace(peripheral_bone_depth_mm=offset + crest + sign * delta)
    if accepted:
        assert probe.crest_depth_mm(audit, offset, crest) == pytest.approx(crest + sign * delta)
    else:
        with pytest.raises(GraftRegionError, match="Kiểm tra lại khoảng lùi"):
            probe.crest_depth_mm(audit, offset, crest)


@pytest.mark.parametrize("plate", [(-2.0, -1.0), (-2.5, -1.5), (-3.5, -2.5)])
def test_opposing_bone_never_replaces_the_socket_crest_in_silence(plate):
    volume = base._phantom(socket=True)
    z = _zyx()[0]
    volume.data[(z >= plate[0]) & (z <= plate[1])] = base.BONE
    result = base._run(volume, base._survey(6.0))
    assert result.lift is None and result.rbh_status == "UNKNOWN"
    assert "Kiểm tra lại khoảng lùi" in result.lift_error


# --- B3: cut-off 599 / 600 / 601 around the bone threshold -------------------

@pytest.mark.parametrize("cancellous,assessable", [(249, False), (250, False), (251, True)])
def test_cut_off_around_the_bone_threshold(cancellous, assessable):
    # air -750: cut-off = 598.65, 600.00, 601.35 against the preset threshold 600.
    result = base._run(base._phantom(), base._survey(3.0, air=-750, cancellous=cancellous))
    assert result.lift is not None, result.lift_error
    assert ("Không đánh giá được vỏ mào" not in result.lift.note) is assessable
    assert assessable or result.rbh_status == "UNKNOWN"


@pytest.mark.parametrize("threshold,assessable", [(599, True), (600, False), (601, False)])
def test_bone_threshold_599_600_601_at_cut_off_600(threshold, assessable):
    probe = RidgeProbe(sinus_step.load_sinus_preset().ridge_config, -750, 250)
    assert probe.can_assess_cap(threshold) is assessable


def test_unassessable_cap_is_still_reported_when_the_lift_fails_later():
    tall = SinusLiftPlanSpec(base.PLATFORM, base.AXIS, 50.0, 1.5, "lateral")
    result = base._run(base._phantom(), base._survey(3.0, cancellous=200, spec=tall))
    assert result.lift is None and result.rbh_status == "UNKNOWN"
    assert "Không đánh giá được vỏ mào" in base._text(result)


# --- E1–E3 ------------------------------------------------------------------

def test_enabling_the_lift_keeps_the_implant_measurements():
    volume = base._phantom(tunnel=("x", 1))
    off = base._run(volume, None, base.FULL_FOV)
    assert off.protrusion_upper_bound_mm is not None
    on = base._run(volume, PLAIN, base.FULL_FOV)
    assert on.lift is None
    assert on.protrusion_upper_bound_mm == off.protrusion_upper_bound_mm
    assert on.rbh_display_uncertified_mm == off.rbh_display_uncertified_mm
    assert on.rbh_reason == off.rbh_reason and on.rbh_status == "UNKNOWN"
    assert on.protrusion_error == off.protrusion_error


def test_clipped_mask_keeps_the_ridge_survey():
    result = base._run(base._phantom(socket=True, tunnel=("x", 1)), base._survey(3.0), base.FULL_FOV)
    assert result.lift is None and "Mặt nạ xoang chạm biên" in result.lift_error
    assert "Cần kiểm tra ổ nhổ răng" in result.ridge_note
    assert "Mào khảo sát" in result.ridge_note


def test_missing_floor_and_boundary_are_both_reported():
    volume = base._phantom(tunnel=("x", 1))
    volume.data[(base.Z >= 0) & (base.Z <= 5)] = base.SOFT
    result = base._run(volume, PLAIN, base.FULL_FOV)
    assert result.rbh_reason and result.protrusion_error
    assert result.lift is None and "Mặt nạ xoang chạm biên" in result.lift_error


def test_complete_sinus_with_an_ostium_is_not_called_clipped():
    volume = base._phantom()
    z, y, x = _zyx()
    volume.data[(z == 10) & (y == 0) & (x >= 3) & (x <= 7)] = base.AIR  # ostium
    volume.data[(z >= 6) & (z <= 11) & (abs(y) <= 2) & (x >= 7)] = base.AIR  # nose, open at x_max
    result = base._run(volume, base._survey(3.0), (16.0, 16.0, 32.0))
    assert not result.segmentation.air_mask[:, :, -1].any()
    assert "Mặt nạ xoang chạm biên" not in base._text(result)
    assert result.lift is not None, result.lift_error
    assert "Khí liên thông tới biên ảnh CBCT" in result.lift.note
    assert "ESTIMATED" in result.lift.note
    assert result.rbh_status == result.lift.rbh_status == "UNKNOWN"
    assert result.lift.residual_bone_height_mm is result.lift.rbh_after_budget_mm is None


@pytest.mark.parametrize("depth", [3.0, 4.0])
def test_deep_extraction_socket_is_named(depth):
    volume = base._phantom()
    z, y, x = _zyx()
    volume.data[(z >= 0) & (z < depth) & (np.hypot(x, y) <= 1.0)] = base.SOFT
    result = base._run(volume, base._survey(3.0))
    assert "Cần kiểm tra ổ nhổ răng" in base._text(result)
    assert "platform có thể nằm trong khoảng rỗng" in result.ridge_note
    assert result.lift is None and result.rbh_status == "UNKNOWN"
