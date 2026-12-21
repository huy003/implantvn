"""XF-03 analytic geometry on synthetic grids. No scan or patient data."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames
from ivn.bone_limits import (
    _crossings, _differences, _direction, _peaks, detect_bone_limits_bsr,
)
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import Implant, width_profile
from ivn.geom.grid import GeometryError, LabelMap


def _phantom(angle, spacing=(0.25, 0.25, 0.5), *, half=4.0, cylinder=False):
    # Normal to an infinitely long slab in local physical coordinates.
    sx, sy, sz = spacing
    n, m, l = (int(16 / sx), int(16 / sy), int(8 / sz))
    y, x = np.mgrid[-m:m+1, -n:n+1]
    x, y = x * sx, y * sy
    a = np.radians(angle)
    normal = np.array([np.cos(a), np.sin(a), 0.0])
    radius = np.hypot(x, y) if cylinder else abs(normal[0] * x + normal[1] * y)
    mask = np.broadcast_to(radius <= half + 1e-12, (2*l+1, 2*m+1, 2*n+1))
    aff = np.diag([sx, sy, sz, 1.0])
    aff[:3, 3] = [-n*sx, -m*sy, -l*sz]
    data = np.where(mask, -20, -200).astype(np.int16)
    return Volume(data, aff, spacing, "phantom"), mask, normal


@pytest.mark.parametrize("angle", [0, 30, 90, 121, 165])
@pytest.mark.parametrize("jaw", [0, 1])
def test_slab_width_and_axis(angle, jaw):
    vol, mask, normal = _phantom(angle)
    result = detect_bone_limits_bsr(vol, [0, 0, 0], jaw)
    assert result is not None
    assert result.draft_ai and result.requires_doctor_confirmation
    assert result.status_label == "ESTIMATED"
    assert np.linalg.norm(result.bl_dir_lps) == pytest.approx(1)
    assert abs(result.bl_dir_lps @ normal) > np.cos(np.radians(2))
    # BP truncates the line coordinates and keeps the first tied gradient.
    np.testing.assert_allclose(result.limits_mm, [-4, 4], atol=2*vol.spacing[0])
    if angle == 0:
        assert abs(result.bl_dir_lps[1]) < 1e-12
    imp = Implant((0, 0, 0), (0, 0, 5), 3.0)
    profile = width_profile(LabelMap.from_volume(mask, vol), vol, imp, result.bl_dir_lps, [0])
    assert profile[0]["width_mm"] == pytest.approx(8, abs=0.5)


@pytest.mark.parametrize("seed", [7, 113, 456])
def test_rigid_equivariance_anisotropic_and_gain(seed):
    vol, mask, normal = _phantom(30, (0.2, 0.3, 0.5))
    base = detect_bone_limits_bsr(vol, [0, 0, 0], "lower", bone_mask=mask)
    assert base is not None
    assert abs(base.bl_dir_lps @ normal) > np.cos(np.radians(3))
    np.testing.assert_allclose(base.limits_mm, [-4, 4], atol=0.5)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    pose[:3, 3] = [1000, -1000, 1000]
    frames.assert_rigid(pose)
    moved = replace(vol, affine=pose @ vol.affine)
    for gain in (0.5, 1., 1.5, 2.):
        b = detect_bone_limits_bsr(replace(moved, data=moved.data * gain + 73), pose[:3, 3], 1)
        assert b is not None
        np.testing.assert_allclose(b.bl_dir_lps, pose[:3, :3] @ base.bl_dir_lps, atol=1e-10)
        np.testing.assert_allclose(b.limits_mm, base.limits_mm, atol=1e-10)
    # Supplied segmentation takes precedence over conflicting intensity.
    blank = replace(moved, data=np.zeros_like(vol.data))
    assert detect_bone_limits_bsr(blank, pose[:3, 3], 1) is None
    assert detect_bone_limits_bsr(blank, pose[:3, 3], 1, bone_mask=LabelMap.from_volume(mask, moved)) == b


@pytest.mark.parametrize("jaw,sign", [("lower", -1), ("upper", 1)])
def test_signed_column_max_includes_last_depth(jaw, sign):
    vol, mask, _ = _phantom(0)
    # Equal column sums, all negative. Only the endpoint at 7 mm distinguishes
    # bone by algebraic maximum. A sum or absolute maximum loses the signal.
    data = np.full_like(vol.data, -80)
    mid = len(data)//2
    data[mid + sign*14, mask[mid]] = -30
    data[mid + sign*13, mask[mid]] = -130
    vol = replace(vol, data=data)
    b = detect_bone_limits_bsr(vol, [0, 0, 0], jaw)
    assert b is not None and b.limits_mm == pytest.approx((-4.25, 4.0))
    assert detect_bone_limits_bsr(vol, [0, 0, 0], int(sign < 0)) is None


@pytest.mark.parametrize("jaw,flag,sign", [("lower", 0, -1), ("upper", 1, 1)])
@pytest.mark.parametrize("reverse", [False, True])
def test_crest_half_space_and_slice_order(jaw, flag, sign, reverse):
    vol, mask, normal = _phantom(30)
    z = np.arange(len(mask)) * vol.spacing[2] + vol.affine[2, 3]
    # The first bone voxel is just inside the crest. The shared z=0
    # slice must not reveal the ridge to a scan toward the oral cavity.
    bone = mask & (sign * z[:, None, None] > 0)
    vol = replace(vol, data=np.where(bone, -20, -1000))
    if reverse:
        # Same physical anatomy, both i and k reversed to keep det(R)=1.
        reindex = np.diag([-1., 1., -1., 1.])
        reindex[:3, 3] = (bone.shape[2] - 1, 0, bone.shape[0] - 1)
        frames.assert_rigid(reindex)
        vol = replace(vol, affine=vol.affine @ reindex, data=vol.data[::-1, :, ::-1])
        bone = bone[::-1, :, ::-1]
    result = detect_bone_limits_bsr(vol, (0, 0, 0), jaw)
    assert result is not None
    assert abs(result.bl_dir_lps @ normal) > np.cos(np.radians(2))
    np.testing.assert_allclose(result.limits_mm, [-4, 4], atol=0.5)
    assert detect_bone_limits_bsr(vol, (0, 0, 0), flag, bone_mask=bone) == result
    assert detect_bone_limits_bsr(vol, (0, 0, 0), 1 - flag) is None

    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("x", 135, degrees=True).as_matrix()
    pose[:3, 3] = [1000, -1000, 1000]
    frames.assert_rigid(pose)
    moved = replace(vol, affine=pose @ vol.affine)
    b = detect_bone_limits_bsr(moved, pose[:3, 3], jaw, apical_dir_lps=sign * pose[:3, 2])
    assert b is not None
    np.testing.assert_allclose(b.bl_dir_lps, pose[:3, :3] @ result.bl_dir_lps, atol=1e-10)
    np.testing.assert_allclose(b.limits_mm, result.limits_mm, atol=1e-10)


def test_bool_inputs_and_ambiguous_apical_projection():
    vol, mask, _ = _phantom(0)
    for flag in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError):
            detect_bone_limits_bsr(vol, (0, 0, 0), flag)
    with pytest.raises(ValueError):
        detect_bone_limits_bsr(replace(vol, data=mask), (0, 0, 0), 0)
    assert detect_bone_limits_bsr(vol, (0, 0, 0), 0, apical_dir_lps=(1, 0, 0)) is None
    with pytest.raises(ValueError):
        detect_bone_limits_bsr(vol, (0, 0, 0), 0, apical_dir_lps=(0, 0, 0))


@pytest.mark.parametrize("angle,spacing", [(0, (0.2, 0.6, 0.5)), (90, (0.6, 0.2, 0.5))])
def test_fine_axis_step_on_anisotropic_grid(angle, spacing):
    vol, _, normal = _phantom(angle, spacing)
    b = detect_bone_limits_bsr(vol, (0, 0, 0), "lower")
    assert b is not None
    assert abs(b.bl_dir_lps @ normal) == pytest.approx(1.)
    assert b.limits_mm == pytest.approx((-4.2, 4.0))


def test_unknown_for_flat_cylinder_missing_edges_or_truncated_fov():
    vol, mask, _ = _phantom(0, cylinder=True, half=8.0)
    assert detect_bone_limits_bsr(vol, [0, 0, 0], 1, bone_mask=mask) is None
    vol, _, _ = _phantom(0, half=2.0)
    assert detect_bone_limits_bsr(vol, [0, 0, 0], 1) is None  # both peaks in one group
    vol, mask, _ = _phantom(0)
    assert detect_bone_limits_bsr(vol, [0, 0, 2], 1) is None
    assert detect_bone_limits_bsr(vol, [3, 0, 0], 1) is None
    assert detect_bone_limits_bsr(vol, [0, 0, 50], 0) is None
    bad = vol.affine.copy()
    bad[0, 3] += 0.5
    with pytest.raises(GeometryError):
        detect_bone_limits_bsr(vol, [0, 0, 0], 0, bone_mask=LabelMap(mask, bad))
    with pytest.raises(ValueError):
        detect_bone_limits_bsr(vol, [0, 0, 0], 2)


def test_exact_threshold_low_side_and_chord_seam():
    theta = np.arange(8) * (np.pi / 4)
    h = np.array([1., 0., 0., 10., 10., 0., 0., 1.])
    a, rising = _crossings(h, theta)
    np.testing.assert_array_equal(a, theta[[1, 2, 5, 6]])
    assert not rising
    assert _peaks(np.array([1., -3., 0., 2.]), np.array([0., 5., 6., 10.01])) == [1, 3]
    # A 90 degree chord on a 10 mm radius exceeds 5 mm despite angle < 5.
    assert _peaks(np.ones(4), theta[::2], 10.) == [0, 1, 2, 3]
    assert _peaks(np.array([1., 3., -2.]), np.array([0., np.pi, 6.2]), 10.) == [1, 2]


def test_difference_boundaries_and_four_edge_fallback():
    ramp = np.arange(12, dtype=float)
    assert _differences(ramp, circular=False)[[0, 5, 11]].tolist() == [15, 30, 15]
    assert _differences(ramp, circular=True)[0] == -30
    # Three high arcs defeat the threshold branch. Two nearby edges
    # merge by chord distance, leaving four stable derivative groups.
    theta = np.arange(360) * (np.pi / 180)
    h = np.zeros(360)
    h[60:120] = h[240:300] = 10.
    h[75:77] = 0.
    assert _crossings(h, theta) is None
    v = _direction([(10., theta, h), (10.25, theta, h)])
    assert v is not None and abs(v[0]) > np.cos(np.radians(2))


@pytest.mark.parametrize("shift", [-61, -121, -241, -301])
def test_fallback_tracks_across_seam_after_single_sample_notches(shift):
    theta = np.deg2rad(np.arange(360))
    notches = np.ones(360)
    notches[[30, 210]] = 0.
    assert _crossings(notches, theta) is None
    h = np.zeros(360)
    h[60:120] = h[240:300] = 10.
    h[75:77] = 0.
    rings = [(10., theta, np.roll(h, shift)), (10.25, theta, np.roll(h, shift + 2))]
    v = _direction([(9., theta, notches), *rings])
    assert v is not None
    a = np.deg2rad(shift + 2)
    assert abs(v @ [np.cos(a), np.sin(a)]) > np.cos(np.radians(2))
    # A tied derivative plateau straddling zero must retain its leading
    # sample. Choosing 0° instead of 359° makes a 2° shift look like 3°.
    tied = [(10., theta, np.roll(h, shift - 1)), (10.25, theta, np.roll(h, shift + 1))]
    assert _direction(tied) is not None
    # A four-degree drift still exceeds BP's 0.05 rad tolerance.
    assert _direction([rings[0], (10.25, theta, np.roll(h, shift + 4))]) is None
