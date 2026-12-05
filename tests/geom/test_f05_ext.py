"""Contract tests for A4-03: F05 geometry extensions in ivn/geom/geometry.py.

Written in Step 1 (Carbon / TDD red phase) before implementing:
1. ``bone_wall_profile`` — directional buccal/lingual cortical bone & wall thickness
   by depth along implant axis (negative wall = protrusion, fail-closed ``None``
   when ``axis_in_bone is False``).
2. ``clearance_to_adjacent_roots`` — minimum surface clearance from implant cylinder
   to adjacent tooth roots via ``clearance_to_structure`` (ROI-cropped, mandatory
   ``error_budget_mm``, no hardcoded clinical threshold).
3. ``axial_height_to_structure`` — available bone height along ``imp.axis`` from
   ``imp.entry_lps`` to first boundary of a critical structure (mandibular canal
   in R46 or bony maxillary sinus floor in R16, never measuring to air across
   thickened mucosa).

Implementation in Step 2 (Neon) on branch ``wp/A4-03`` must satisfy all tests
here without modifying this file. Python 3.9+ compatible.
"""
from __future__ import annotations

import gc
import inspect
import math
import tracemalloc
import warnings

import numpy as np
import pytest
from scipy import ndimage

from ivn.geom import phantom as P
from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import (
    GeometryError,
    Implant,
    axial_height_to_structure,
    bone_wall_profile,
    clearance_to_adjacent_roots,
    clearance_to_structure,
    width_profile,
)
from ivn.geom.grid import LabelMap

# SYNTHETIC test parameters only — NOT clinical thresholds.
SYNTH_ERROR_BUDGET_MM = 1.0
SYNTH_SINUS_BUDGET_MM = 0.5
PEAK_MEM_LIMIT_BYTES = 100 * 1024 * 1024  # 100 MiB (no full-volume float alloc at 600^3)

ALL_MISMATCH_KINDS = (
    "translate_5mm",
    "half_voxel_x",
    "half_voxel_y",
    "half_voxel_z",
    "rotated_15deg",
    "axis_flip",
    "different_spacing",
)


# ---------------------------------------------------------------------------
# Helpers & shared synthetic fixtures
# ---------------------------------------------------------------------------
def _make_mismatched_affine(
    base: np.ndarray,
    spacing: tuple[float, float, float],
    kind: str,
) -> np.ndarray:
    """Build a valid right-handed 4x4 affine that mismatches ``base``."""
    a = np.array(base, dtype=np.float64, copy=True)
    sx, sy, sz = spacing
    if kind == "translate_5mm":
        a[0, 3] += 5.0
    elif kind == "half_voxel_x":
        a[0, 3] += 0.5 * sx
    elif kind == "half_voxel_y":
        a[1, 3] += 0.5 * sy
    elif kind == "half_voxel_z":
        a[2, 3] += 0.5 * sz
    elif kind == "rotated_15deg":
        th = math.radians(15.0)
        rz = np.array(
            [
                [math.cos(th), -math.sin(th), 0.0],
                [math.sin(th), math.cos(th), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        a[:3, :3] = rz @ a[:3, :3]
    elif kind == "axis_flip":
        # 180-deg rotation around Y: flips X and Z while remaining right-handed (det > 0)
        a[:3, 0] *= -1.0
        a[:3, 2] *= -1.0
    elif kind == "different_spacing":
        a[:3, 0] *= 1.1
    else:
        raise ValueError(f"Unknown mismatch kind: {kind}")
    return a


def _extract_r46_masks(vol: Volume) -> dict:
    bone_cbct = vol.data > 800
    canal = ((vol.data > 150) & (vol.data < 450)) & ~bone_cbct
    lab, n = ndimage.label(canal)
    if n > 1:
        sizes = ndimage.sum(canal, lab, range(1, n + 1))
        canal = lab == (1 + int(np.argmax(sizes)))
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    bone_solid = P.bone_fn(x, y, z)
    return {
        "bone_cbct": bone_cbct,
        "bone_solid": bone_solid,
        "canal": canal,
        "x": x,
        "y": y,
        "z": z,
    }


def _make_cylindrical_roots_mask(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    centers_xy_r: tuple[tuple[float, float, float], ...],
    z_range: tuple[float, float] = (-33.0, -19.0),
) -> np.ndarray:
    mask = np.zeros(x.shape, dtype=bool)
    z_in = (z >= z_range[0]) & (z <= z_range[1])
    for cx, cy, r in centers_xy_r:
        mask |= z_in & (((x - cx) ** 2 + (y - cy) ** 2) <= r ** 2)
    return mask


@pytest.fixture(scope="module")
def r46_std_vol(tmp_path_factory) -> Volume:
    d = tmp_path_factory.mktemp("f05_r46_std")
    P.write_phantom(d)
    return load_series(d)


@pytest.fixture(scope="module")
def r46_std_masks(r46_std_vol: Volume) -> dict:
    return _extract_r46_masks(r46_std_vol)


@pytest.fixture(scope="module")
def r46_flipped_vol(tmp_path_factory) -> Volume:
    d = tmp_path_factory.mktemp("f05_r46_flip")
    P.write_phantom(d, row_dir=(-1, 0, 0), col_dir=(0, 1, 0))
    return load_series(d)


@pytest.fixture(scope="module")
def r46_flipped_masks(r46_flipped_vol: Volume) -> dict:
    return _extract_r46_masks(r46_flipped_vol)


@pytest.fixture(scope="module")
def r16_thick_mucosa(tmp_path_factory) -> tuple[dict, Volume]:
    d = tmp_path_factory.mktemp("f05_r16_muc4")
    gt = PS.write_sinus_phantom(d, mucosa_thickness_mm=4.0, seed=1)
    return gt, load_series(d)


@pytest.fixture(scope="module")
def r16_flipped_mucosa(tmp_path_factory) -> tuple[dict, Volume]:
    d = tmp_path_factory.mktemp("f05_r16_flip")
    gt = PS.write_sinus_phantom(
        d,
        mucosa_thickness_mm=4.0,
        row_dir=(-1, 0, 0),
        col_dir=(0, 1, 0),
        seed=2,
    )
    return gt, load_series(d)


# ---------------------------------------------------------------------------
# 1. bone_wall_profile — directional buccal & lingual bone/wall thickness
# ---------------------------------------------------------------------------
def test_bone_wall_profile_signature_has_no_clinical_threshold_defaults():
    sig = inspect.signature(bone_wall_profile)
    params = sig.parameters
    assert list(params.keys())[:5] == ["bone", "vol", "imp", "bl_dir_lps", "depths_mm"]
    assert params["step_mm"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["step_mm"].default == pytest.approx(0.05)
    assert params["max_half_mm"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["max_half_mm"].default == pytest.approx(15.0)
    assert "min_wall_mm" not in params


def test_bone_wall_profile_centered_implant_r46_matches_analytic(
    r46_std_vol: Volume, r46_std_masks: dict
):
    bone_lm = LabelMap.from_volume(r46_std_masks["bone_cbct"], r46_std_vol)
    imp = Implant(**P.IMPLANT)  # D=4.0 -> r=2.0
    depths = [0.0, 3.0, 6.0, 10.0]

    rows = bone_wall_profile(bone_lm, r46_std_vol, imp, (1.0, 0.0, 0.0), depths)
    wp_rows = width_profile(bone_lm, r46_std_vol, imp, (1.0, 0.0, 0.0), depths)
    assert len(rows) == len(depths)

    r = imp.diameter_mm / 2.0
    for row, wp in zip(rows, wp_rows):
        assert row["axis_in_bone"] is True
        z = P.CREST_Z - row["depth_mm"]
        half_w = float(P.ridge_width(z)) / 2.0
        exp_wall = half_w - r

        assert row["buccal_bone_mm"] == pytest.approx(half_w, abs=0.30)
        assert row["lingual_bone_mm"] == pytest.approx(half_w, abs=0.30)
        assert row["buccal_wall_mm"] == pytest.approx(exp_wall, abs=0.30)
        assert row["lingual_wall_mm"] == pytest.approx(exp_wall, abs=0.30)
        assert row["buccal_wall_mm"] == pytest.approx(row["buccal_bone_mm"] - r, abs=1e-3)
        assert row["lingual_wall_mm"] == pytest.approx(row["lingual_bone_mm"] - r, abs=1e-3)
        assert row["min_wall_mm"] == pytest.approx(
            min(row["buccal_wall_mm"], row["lingual_wall_mm"]), abs=1e-6
        )
        expected_protrusion = bool(row["buccal_wall_mm"] < 0.0 or row["lingual_wall_mm"] < 0.0)
        assert row["protrusion"] is expected_protrusion
        assert row["buccal_bone_mm"] + row["lingual_bone_mm"] == pytest.approx(
            wp["width_mm"], abs=2e-3
        )

    by_d = {row["depth_mm"]: row for row in rows}
    assert by_d[0.0]["buccal_wall_mm"] == pytest.approx(0.0, abs=0.30)
    assert by_d[0.0]["lingual_wall_mm"] == pytest.approx(0.0, abs=0.30)
    assert by_d[6.0]["buccal_wall_mm"] == pytest.approx(1.5, abs=0.30)
    assert by_d[6.0]["lingual_wall_mm"] == pytest.approx(1.5, abs=0.30)
    assert by_d[6.0]["protrusion"] is False


def test_bone_wall_profile_offcenter_asymmetry_and_direction_reversal(
    r46_std_vol: Volume, r46_std_masks: dict
):
    bone_lm = LabelMap.from_volume(r46_std_masks["bone_cbct"], r46_std_vol)
    # Shifted +0.5 mm buccal (+x) with Ø3.0 (r=1.5):
    # At depth 6 (x in [-3.5, 3.5]): buccal_bone=3.0 -> wall=1.50; lingual_bone=4.0 -> wall=2.50.
    imp = Implant(entry_lps=(0.5, 0.0, -21.0), apex_lps=(0.5, 0.0, -31.0), diameter_mm=3.0)
    depths = [0.0, 6.0]

    rows = bone_wall_profile(bone_lm, r46_std_vol, imp, (1.0, 0.0, 0.0), depths)
    by_d = {r["depth_mm"]: r for r in rows}

    assert by_d[0.0]["axis_in_bone"] is True
    assert by_d[0.0]["buccal_bone_mm"] == pytest.approx(1.5, abs=0.30)
    assert by_d[0.0]["lingual_bone_mm"] == pytest.approx(2.5, abs=0.30)
    assert by_d[0.0]["buccal_wall_mm"] == pytest.approx(0.0, abs=0.30)
    assert by_d[0.0]["lingual_wall_mm"] == pytest.approx(1.0, abs=0.30)
    assert by_d[0.0]["lingual_wall_mm"] - by_d[0.0]["buccal_wall_mm"] == pytest.approx(
        1.0, abs=0.35
    )

    assert by_d[6.0]["axis_in_bone"] is True
    assert by_d[6.0]["buccal_bone_mm"] == pytest.approx(3.0, abs=0.30)
    assert by_d[6.0]["lingual_bone_mm"] == pytest.approx(4.0, abs=0.30)
    assert by_d[6.0]["buccal_wall_mm"] == pytest.approx(1.5, abs=0.30)
    assert by_d[6.0]["lingual_wall_mm"] == pytest.approx(2.5, abs=0.30)
    assert by_d[6.0]["min_wall_mm"] == pytest.approx(by_d[6.0]["buccal_wall_mm"], abs=1e-6)
    assert by_d[6.0]["lingual_wall_mm"] - by_d[6.0]["buccal_wall_mm"] == pytest.approx(
        1.0, abs=0.35
    )
    assert by_d[6.0]["protrusion"] is False

    # Reversing bl_dir_lps must swap buccal and lingual measurements exactly.
    rev_rows = bone_wall_profile(bone_lm, r46_std_vol, imp, (-1.0, 0.0, 0.0), depths)
    for fwd, rev in zip(rows, rev_rows):
        assert rev["buccal_bone_mm"] == pytest.approx(fwd["lingual_bone_mm"], abs=1e-6)
        assert rev["lingual_bone_mm"] == pytest.approx(fwd["buccal_bone_mm"], abs=1e-6)
        assert rev["buccal_wall_mm"] == pytest.approx(fwd["lingual_wall_mm"], abs=1e-6)
        assert rev["lingual_wall_mm"] == pytest.approx(fwd["buccal_wall_mm"], abs=1e-6)
        assert rev["min_wall_mm"] == pytest.approx(fwd["min_wall_mm"], abs=1e-6)


def test_bone_wall_profile_overwide_protrusion_negative_not_clamped(
    r46_std_vol: Volume, r46_std_masks: dict
):
    bone_lm = LabelMap.from_volume(r46_std_masks["bone_cbct"], r46_std_vol)

    # Centered Ø5.0 (r=2.5) at crest depth 0 (width 4.0): buccal & lingual walls = -0.50 mm.
    imp_wide = Implant(entry_lps=(0.0, 0.0, -21.0), apex_lps=(0.0, 0.0, -31.0), diameter_mm=5.0)
    rows = bone_wall_profile(bone_lm, r46_std_vol, imp_wide, (1.0, 0.0, 0.0), [0.0, 6.0])
    by_d = {r["depth_mm"]: r for r in rows}

    assert by_d[0.0]["axis_in_bone"] is True
    assert by_d[0.0]["buccal_wall_mm"] < 0.0
    assert by_d[0.0]["lingual_wall_mm"] < 0.0
    assert by_d[0.0]["buccal_wall_mm"] == pytest.approx(-0.50, abs=0.30)
    assert by_d[0.0]["lingual_wall_mm"] == pytest.approx(-0.50, abs=0.30)
    assert by_d[0.0]["min_wall_mm"] < 0.0
    assert by_d[0.0]["protrusion"] is True

    assert by_d[6.0]["axis_in_bone"] is True
    assert by_d[6.0]["buccal_wall_mm"] == pytest.approx(1.00, abs=0.30)
    assert by_d[6.0]["lingual_wall_mm"] == pytest.approx(1.00, abs=0.30)
    assert by_d[6.0]["min_wall_mm"] == pytest.approx(1.00, abs=0.30)
    assert by_d[6.0]["protrusion"] is False

    # Single-sided buccal protrusion: Ø4.0 (r=2.0) shifted +2.0 mm in [-3.5, 3.5] bone.
    imp_asym = Implant(entry_lps=(2.0, 0.0, -27.0), apex_lps=(2.0, 0.0, -35.0), diameter_mm=4.0)
    asym = bone_wall_profile(bone_lm, r46_std_vol, imp_asym, (1.0, 0.0, 0.0), [0.0])[0]
    assert asym["axis_in_bone"] is True
    assert asym["buccal_wall_mm"] == pytest.approx(-0.50, abs=0.30)
    assert asym["buccal_wall_mm"] < 0.0
    assert asym["lingual_wall_mm"] == pytest.approx(3.50, abs=0.30)
    assert asym["min_wall_mm"] == pytest.approx(asym["buccal_wall_mm"], abs=1e-6)
    assert asym["protrusion"] is True


def test_bone_wall_profile_tilted_implant_and_exact_aligned_grid():
    # High-resolution symmetric grid (voxel centers avoid analytic boundaries +/-4.0).
    shape = (90, 60, 80)
    spacing = (0.20, 0.20, 0.20)
    aff = np.eye(4, dtype=np.float64)
    aff[0, 0], aff[1, 1], aff[2, 2] = spacing
    aff[:3, 3] = [-7.9, -5.9, -15.9]
    vol = Volume(
        data=np.broadcast_to(np.float32(0.0), shape),
        affine=aff,
        spacing=spacing,
        series_uid="SYNTH-TILT-WALL",
    )
    x, y, z = P.voxel_world(aff, shape)
    bone_lm = LabelMap((np.abs(x) <= 4.0) & (np.abs(y) <= 5.0) & (z >= -15.0) & (z <= 0.0), aff)

    # Implant tilted 15 deg toward +x in x-z plane; bl_dir_lps=(1,0,0) must project
    # orthogonally to (cos(15), 0, sin(15)).
    th = math.radians(15.0)
    axis = (math.sin(th), 0.0, -math.cos(th))
    imp = Implant(
        entry_lps=(0.0, 0.0, -3.0),
        apex_lps=(10.0 * axis[0], 0.0, -3.0 + 10.0 * axis[2]),
        diameter_mm=3.0,
    )
    rows = bone_wall_profile(bone_lm, vol, imp, (1.0, 0.0, 0.0), [0.0, 4.0, 8.0], step_mm=0.02)
    r = 1.5
    for row in rows:
        d = row["depth_mm"]
        cx = d * math.sin(th)
        exp_buccal = (4.0 - cx) / math.cos(th)
        exp_lingual = (4.0 + cx) / math.cos(th)
        assert row["axis_in_bone"] is True
        assert row["buccal_bone_mm"] == pytest.approx(exp_buccal, abs=0.20)
        assert row["lingual_bone_mm"] == pytest.approx(exp_lingual, abs=0.20)
        assert row["buccal_wall_mm"] == pytest.approx(exp_buccal - r, abs=0.20)
        assert row["lingual_wall_mm"] == pytest.approx(exp_lingual - r, abs=0.20)


def test_bone_wall_profile_axis_outside_bone_returns_none_never_zero(
    r46_std_vol: Volume, r46_std_masks: dict
):
    bone_lm = LabelMap.from_volume(r46_std_masks["bone_cbct"], r46_std_vol)

    # Completely outside ridge laterally (|x| > 3.5 everywhere)
    imp_lat = Implant(entry_lps=(10.0, 0.0, -21.0), apex_lps=(10.0, 0.0, -31.0), diameter_mm=4.0)
    for row in bone_wall_profile(bone_lm, r46_std_vol, imp_lat, (1.0, 0.0, 0.0), [0.0, 3.0, 6.0]):
        assert row["axis_in_bone"] is False
        assert row["buccal_bone_mm"] is None
        assert row["lingual_bone_mm"] is None
        assert row["buccal_wall_mm"] is None
        assert row["lingual_wall_mm"] is None
        assert row["min_wall_mm"] is None
        assert row["protrusion"] is None

    # Mixed depths: -2.0 (coronal to crest) & 23.0 (apical to base) are inside FOV, outside bone
    imp_std = Implant(**P.IMPLANT)
    by_d = {
        r["depth_mm"]: r
        for r in bone_wall_profile(
            bone_lm, r46_std_vol, imp_std, (1.0, 0.0, 0.0), [-2.0, 0.0, 6.0, 23.0]
        )
    }
    for out_d in (-2.0, 23.0):
        assert by_d[out_d]["axis_in_bone"] is False
        assert by_d[out_d]["buccal_wall_mm"] is None
        assert by_d[out_d]["lingual_wall_mm"] is None
        assert by_d[out_d]["min_wall_mm"] is None
        assert by_d[out_d]["protrusion"] is None
    assert by_d[6.0]["axis_in_bone"] is True
    assert by_d[6.0]["buccal_wall_mm"] == pytest.approx(1.5, abs=0.30)


def test_bone_wall_profile_orientation_independence(
    r46_std_vol: Volume,
    r46_std_masks: dict,
    r46_flipped_vol: Volume,
    r46_flipped_masks: dict,
):
    bone_std = LabelMap.from_volume(r46_std_masks["bone_cbct"], r46_std_vol)
    bone_flip = LabelMap.from_volume(r46_flipped_masks["bone_cbct"], r46_flipped_vol)
    imp = Implant(entry_lps=(0.5, 0.0, -21.0), apex_lps=(0.5, 0.0, -31.0), diameter_mm=3.0)

    p_std = bone_wall_profile(bone_std, r46_std_vol, imp, (1.0, 0.0, 0.0), [0.0, 3.0, 6.0])
    p_flip = bone_wall_profile(bone_flip, r46_flipped_vol, imp, (1.0, 0.0, 0.0), [0.0, 3.0, 6.0])
    for rs, rf in zip(p_std, p_flip):
        assert rf["axis_in_bone"] is True
        assert rf["buccal_wall_mm"] == pytest.approx(rs["buccal_wall_mm"], abs=0.35)
        assert rf["lingual_wall_mm"] == pytest.approx(rs["lingual_wall_mm"], abs=0.35)
        assert rf["lingual_wall_mm"] - rf["buccal_wall_mm"] == pytest.approx(1.0, abs=0.35)


def test_bone_wall_profile_fail_closed_inputs(r46_std_vol: Volume, r46_std_masks: dict):
    bone_arr = r46_std_masks["bone_cbct"]
    bone_lm = LabelMap.from_volume(bone_arr, r46_std_vol)
    imp = Implant(**P.IMPLANT)

    # Bare ndarray without affine -> GeometryError, 0 DeprecationWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with pytest.raises(GeometryError):
            bone_wall_profile(bone_arr, r46_std_vol, imp, (1.0, 0.0, 0.0), [0.0, 6.0])  # type: ignore[arg-type]
    assert [w for w in caught if issubclass(w.category, DeprecationWarning)] == []

    # Mismatched affine & shape
    for kind in ALL_MISMATCH_KINDS:
        bad_aff = _make_mismatched_affine(r46_std_vol.affine, r46_std_vol.spacing, kind)
        with pytest.raises(GeometryError):
            bone_wall_profile(LabelMap(bone_arr, bad_aff), r46_std_vol, imp, (1.0, 0.0, 0.0), [0.0])
    with pytest.raises(GeometryError):
        bone_wall_profile(
            LabelMap(bone_arr[:-1], r46_std_vol.affine), r46_std_vol, imp, (1.0, 0.0, 0.0), [0.0]
        )

    # Empty bone mask -> GeometryError
    empty_lm = LabelMap.from_volume(np.zeros_like(bone_arr), r46_std_vol)
    with pytest.raises(GeometryError):
        bone_wall_profile(empty_lm, r46_std_vol, imp, (1.0, 0.0, 0.0), [0.0, 6.0])

    # Invalid / parallel bl_dir_lps
    for bad_dir in ((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (float("nan"), 0.0, 0.0)):
        with pytest.raises(GeometryError):
            bone_wall_profile(bone_lm, r46_std_vol, imp, bad_dir, [0.0])

    # Search ray hits max_half_mm boundary (bone width 4.0 mm -> 2.0 mm each side > 1.0 mm)
    with pytest.raises(GeometryError):
        bone_wall_profile(bone_lm, r46_std_vol, imp, (1.0, 0.0, 0.0), [0.0], max_half_mm=1.0)

    # Axis depth point outside FOV
    imp_out = Implant(entry_lps=(0.0, 0.0, -10.0), apex_lps=(0.0, 0.0, -20.0), diameter_mm=4.0)
    with pytest.raises(GeometryError):
        bone_wall_profile(bone_lm, r46_std_vol, imp_out, (1.0, 0.0, 0.0), [0.0])

    # Invalid step_mm / max_half_mm
    for bad_num in (0.0, -0.05, float("nan"), True):
        with pytest.raises(GeometryError):
            bone_wall_profile(
                bone_lm, r46_std_vol, imp, (1.0, 0.0, 0.0), [0.0], step_mm=bad_num  # type: ignore[arg-type]
            )
        with pytest.raises(GeometryError):
            bone_wall_profile(
                bone_lm, r46_std_vol, imp, (1.0, 0.0, 0.0), [0.0], max_half_mm=bad_num  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 2. clearance_to_adjacent_roots
# ---------------------------------------------------------------------------
def test_clearance_to_adjacent_roots_signature_requires_mandatory_budget():
    sig = inspect.signature(clearance_to_adjacent_roots)
    params = sig.parameters
    assert list(params.keys())[:3] == ["imp", "roots", "vol"]
    assert params["error_budget_mm"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["error_budget_mm"].default is inspect.Parameter.empty
    assert not any("threshold" in k or "min_root" in k for k in params)

    # Calling without error_budget_mm must raise TypeError
    vol = Volume(
        data=np.zeros((4, 4, 4), dtype=np.float32),
        affine=np.eye(4, dtype=np.float64),
        spacing=(1.0, 1.0, 1.0),
        series_uid="SIG-CHECK",
    )
    roots = LabelMap(np.ones((4, 4, 4), dtype=bool), vol.affine)
    imp = Implant(entry_lps=(1.0, 1.0, 1.0), apex_lps=(1.0, 1.0, 2.0), diameter_mm=1.0)
    with pytest.raises(TypeError):
        clearance_to_adjacent_roots(imp, roots, vol)  # type: ignore[call-arg]


def test_clearance_to_adjacent_roots_analytic_and_matches_clearance_to_structure(
    r46_std_vol: Volume, r46_std_masks: dict
):
    x, y, z = r46_std_masks["x"], r46_std_masks["y"], r46_std_masks["z"]
    # Mesial root at y=-6.0, r=2.0 (gap = 6.0 - 2.0 - 2.0 = 2.00 mm)
    # Distal root at y=+6.5, r=2.0 (gap = 6.5 - 2.0 - 2.0 = 2.50 mm)
    roots_arr = _make_cylindrical_roots_mask(x, y, z, ((0.0, -6.0, 2.0), (0.0, 6.5, 2.0)))
    roots_lm = LabelMap.from_volume(roots_arr, r46_std_vol)
    imp = Implant(**P.IMPLANT)

    res = clearance_to_adjacent_roots(
        imp, roots_lm, r46_std_vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM
    )
    ref = clearance_to_structure(
        imp,
        roots_lm,
        r46_std_vol,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        structure_name="adjacent_roots",
    )

    assert res["type"].startswith("clearance_adjacent_root")
    assert res["collision"] is False
    assert res["value_mm"] == pytest.approx(2.00, abs=0.40)
    assert res["closest_implant_point_lps"][1] < -1.5  # closer mesial root (-y side)
    assert res["error_budget_mm"] == pytest.approx(SYNTH_ERROR_BUDGET_MM)
    assert res["value_after_budget_mm"] == pytest.approx(
        res["value_mm"] - SYNTH_ERROR_BUDGET_MM, abs=1e-6
    )
    assert res["discretization_mm"] == pytest.approx(0.5 * max(r46_std_vol.spacing), abs=1e-3)

    # Must match clearance_to_structure numerical outputs identically
    assert res["value_mm"] == pytest.approx(ref["value_mm"], abs=1e-6)
    assert res["collision"] is ref["collision"]
    assert res["interior_overlap"] is ref["interior_overlap"]
    assert res["contact_within_discretization"] is ref["contact_within_discretization"]
    assert res["value_after_budget_mm"] == pytest.approx(ref["value_after_budget_mm"], abs=1e-6)
    assert res["discretization_mm"] == pytest.approx(ref["discretization_mm"], abs=1e-6)
    assert np.allclose(res["closest_implant_point_lps"], ref["closest_implant_point_lps"], atol=1e-6)


def test_clearance_to_adjacent_roots_collision_and_interior_overlap(
    r46_std_vol: Volume, r46_std_masks: dict
):
    x, y, z = r46_std_masks["x"], r46_std_masks["y"], r46_std_masks["z"]
    imp = Implant(**P.IMPLANT)

    # Surface/side collision: mesial root at y=-3.0, r=2.0 overlaps Ø4.0 implant (y in [-2, 2])
    col_lm = LabelMap.from_volume(
        _make_cylindrical_roots_mask(x, y, z, ((0.0, -3.0, 2.0),)),
        r46_std_vol,
    )
    res_col = clearance_to_adjacent_roots(
        imp, col_lm, r46_std_vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM
    )
    assert res_col["collision"] is True
    assert res_col["value_mm"] == 0.0
    assert res_col["value_after_budget_mm"] == pytest.approx(-SYNTH_ERROR_BUDGET_MM, abs=1e-6)

    # Small root remnant wholly inside implant cylinder -> collision=True, interior_overlap=True
    inner = np.zeros(r46_std_vol.data.shape, dtype=bool)
    ijk = np.round(r46_std_vol.lps_to_index([[0.0, 0.0, -26.0]])[0]).astype(int)
    inner[ijk[2] - 1 : ijk[2] + 2, ijk[1] - 1 : ijk[1] + 2, ijk[0] - 1 : ijk[0] + 2] = True
    res_in = clearance_to_adjacent_roots(
        imp, LabelMap.from_volume(inner, r46_std_vol), r46_std_vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM
    )
    assert res_in["collision"] is True
    assert res_in["interior_overlap"] is True
    assert res_in["value_mm"] == 0.0


def test_clearance_to_adjacent_roots_orientation_independence(
    r46_std_vol: Volume,
    r46_std_masks: dict,
    r46_flipped_vol: Volume,
    r46_flipped_masks: dict,
):
    imp = Implant(**P.IMPLANT)
    roots_std = LabelMap.from_volume(
        _make_cylindrical_roots_mask(
            r46_std_masks["x"], r46_std_masks["y"], r46_std_masks["z"],
            ((0.0, -6.0, 2.0), (0.0, 6.5, 2.0)),
        ),
        r46_std_vol,
    )
    roots_flip = LabelMap.from_volume(
        _make_cylindrical_roots_mask(
            r46_flipped_masks["x"], r46_flipped_masks["y"], r46_flipped_masks["z"],
            ((0.0, -6.0, 2.0), (0.0, 6.5, 2.0)),
        ),
        r46_flipped_vol,
    )
    c_std = clearance_to_adjacent_roots(
        imp, roots_std, r46_std_vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM
    )
    c_flip = clearance_to_adjacent_roots(
        imp, roots_flip, r46_flipped_vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM
    )
    assert c_flip["value_mm"] == pytest.approx(2.00, abs=0.40)
    assert c_flip["value_mm"] == pytest.approx(c_std["value_mm"], abs=0.25)


def test_clearance_to_adjacent_roots_fail_closed(r46_std_vol: Volume, r46_std_masks: dict):
    x, y, z = r46_std_masks["x"], r46_std_masks["y"], r46_std_masks["z"]
    roots_arr = _make_cylindrical_roots_mask(x, y, z, ((0.0, -6.0, 2.0),))
    roots_lm = LabelMap.from_volume(roots_arr, r46_std_vol)
    imp = Implant(**P.IMPLANT)

    # Empty root mask -> GeometryError
    empty_lm = LabelMap.from_volume(np.zeros_like(roots_arr), r46_std_vol)
    with pytest.raises(GeometryError):
        clearance_to_adjacent_roots(imp, empty_lm, r46_std_vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM)

    # Bare ndarray without affine -> GeometryError, 0 DeprecationWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with pytest.raises(GeometryError):
            clearance_to_adjacent_roots(
                imp, roots_arr, r46_std_vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM  # type: ignore[arg-type]
            )
    assert [w for w in caught if issubclass(w.category, DeprecationWarning)] == []

    # Mismatched affine & shape
    for kind in ALL_MISMATCH_KINDS:
        bad_aff = _make_mismatched_affine(r46_std_vol.affine, r46_std_vol.spacing, kind)
        with pytest.raises(GeometryError):
            clearance_to_adjacent_roots(
                imp, LabelMap(roots_arr, bad_aff), r46_std_vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM
            )
    with pytest.raises(GeometryError):
        clearance_to_adjacent_roots(
            imp, LabelMap(roots_arr[:-1], r46_std_vol.affine), r46_std_vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM
        )

    # Implant outside FOV
    imp_out = Implant(entry_lps=(0.0, 0.0, -10.0), apex_lps=(0.0, 0.0, -20.0), diameter_mm=4.0)
    with pytest.raises(GeometryError):
        clearance_to_adjacent_roots(
            imp_out, roots_lm, r46_std_vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM
        )

    # Invalid error_budget_mm
    for bad_budget in (-0.1, float("nan"), float("inf"), float("-inf"), True, False, None):
        with pytest.raises(GeometryError):
            clearance_to_adjacent_roots(
                imp, roots_lm, r46_std_vol, error_budget_mm=bad_budget  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 3. axial_height_to_structure — available bone height along implant axis
# ---------------------------------------------------------------------------
def test_axial_height_signature_requires_mandatory_budget_and_name():
    sig = inspect.signature(axial_height_to_structure)
    params = sig.parameters
    assert list(params.keys())[:4] == ["bone", "structure", "vol", "imp"]
    assert params["error_budget_mm"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["error_budget_mm"].default is inspect.Parameter.empty
    assert params["structure_name"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["structure_name"].default is inspect.Parameter.empty
    assert params["step_mm"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["step_mm"].default == pytest.approx(0.05)


def test_axial_height_r46_canal_analytic_and_length_invariant(
    r46_std_vol: Volume, r46_std_masks: dict
):
    canal_lm = LabelMap.from_volume(r46_std_masks["canal"], r46_std_vol)
    bone_cbct_lm = LabelMap.from_volume(r46_std_masks["bone_cbct"], r46_std_vol)
    bone_solid_lm = LabelMap.from_volume(r46_std_masks["bone_solid"], r46_std_vol)

    imp_10 = Implant(**P.IMPLANT)
    imp_6 = Implant(entry_lps=(0.0, 0.0, -21.0), apex_lps=(0.0, 0.0, -27.0), diameter_mm=4.0)

    res_cbct = axial_height_to_structure(
        bone_cbct_lm,
        canal_lm,
        r46_std_vol,
        imp_10,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        structure_name="mandibular_canal",
    )
    res_solid = axial_height_to_structure(
        bone_solid_lm,
        canal_lm,
        r46_std_vol,
        imp_10,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        structure_name="mandibular_canal",
    )
    res_short = axial_height_to_structure(
        bone_cbct_lm,
        canal_lm,
        r46_std_vol,
        imp_6,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        structure_name="mandibular_canal",
    )

    for res in (res_cbct, res_solid, res_short):
        assert res["structure_name"] == "mandibular_canal"
        assert res["height_mm"] == pytest.approx(14.75, abs=0.40)
        assert res["error_budget_mm"] == pytest.approx(SYNTH_ERROR_BUDGET_MM)
        assert res["height_after_budget_mm"] == pytest.approx(
            res["height_mm"] - SYNTH_ERROR_BUDGET_MM, abs=1e-3
        )
        assert res["discretization_mm"] == pytest.approx(0.5 * max(r46_std_vol.spacing), abs=1e-3)
        assert res["crest_point_lps"] == pytest.approx((0.0, 0.0, -21.0), abs=0.40)
        assert res["structure_hit_lps"] == pytest.approx((0.0, 0.0, -35.75), abs=0.40)

    assert res_short["height_mm"] == pytest.approx(res_cbct["height_mm"], abs=1e-6)

    # Subcrestal implant entry (z=-25.0): height measured FROM imp.entry_lps -> 10.75 mm
    imp_sub = Implant(entry_lps=(0.0, 0.0, -25.0), apex_lps=(0.0, 0.0, -33.0), diameter_mm=4.0)
    res_sub = axial_height_to_structure(
        bone_cbct_lm,
        canal_lm,
        r46_std_vol,
        imp_sub,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        structure_name="mandibular_canal",
    )
    assert res_sub["height_mm"] == pytest.approx(10.75, abs=0.40)
    assert res_sub["crest_point_lps"] == pytest.approx((0.0, 0.0, -25.0), abs=0.40)
    assert res_sub["structure_hit_lps"] == pytest.approx((0.0, 0.0, -35.75), abs=0.40)


def test_axial_height_r46_oblique_15deg_ray_cylinder_intersection(
    r46_std_vol: Volume, r46_std_masks: dict
):
    bone_lm = LabelMap.from_volume(r46_std_masks["bone_cbct"], r46_std_vol)
    canal_lm = LabelMap.from_volume(r46_std_masks["canal"], r46_std_vol)
    th = math.radians(15.0)

    # 1. Oblique 15 deg in y-z plane from crest (0, 0, -21): t_gt = 14.75 / cos(15 deg)
    ax_yz = (0.0, math.sin(th), -math.cos(th))
    imp_yz = Implant(
        entry_lps=(0.0, 0.0, -21.0),
        apex_lps=(0.0, 10.0 * ax_yz[1], -21.0 + 10.0 * ax_yz[2]),
        diameter_mm=4.0,
    )
    t_yz_gt = (P.CREST_Z - (P.CANAL_Z + P.CANAL_R)) / math.cos(th)
    p_yz_gt = (0.0, t_yz_gt * ax_yz[1], P.CREST_Z + t_yz_gt * ax_yz[2])

    res_yz = axial_height_to_structure(
        bone_lm,
        canal_lm,
        r46_std_vol,
        imp_yz,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        structure_name="mandibular_canal",
    )
    assert res_yz["height_mm"] == pytest.approx(t_yz_gt, abs=0.40)
    assert res_yz["structure_hit_lps"] == pytest.approx(p_yz_gt, abs=0.40)

    # 2. Oblique 15 deg in x-z plane from (-2.5, 0.0, -27.0): non-trivial quadratic
    #    intersection with cylinder x^2 + (z - CANAL_Z)^2 = CANAL_R^2
    ax_xz = (math.sin(th), 0.0, -math.cos(th))
    x0, z0 = -2.5, -27.0
    imp_xz = Implant(
        entry_lps=(x0, 0.0, z0),
        apex_lps=(x0 + 8.0 * ax_xz[0], 0.0, z0 + 8.0 * ax_xz[2]),
        diameter_mm=3.5,
    )
    b_half = (x0 - P.CANAL_X) * ax_xz[0] + (z0 - P.CANAL_Z) * ax_xz[2]
    c_val = (x0 - P.CANAL_X) ** 2 + (z0 - P.CANAL_Z) ** 2 - P.CANAL_R ** 2
    t_xz_gt = -b_half - math.sqrt(b_half * b_half - c_val)
    p_xz_gt = (x0 + t_xz_gt * ax_xz[0], 0.0, z0 + t_xz_gt * ax_xz[2])

    res_xz = axial_height_to_structure(
        bone_lm,
        canal_lm,
        r46_std_vol,
        imp_xz,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        structure_name="mandibular_canal",
    )
    assert res_xz["height_mm"] == pytest.approx(t_xz_gt, abs=0.40)
    assert res_xz["structure_hit_lps"] == pytest.approx(p_xz_gt, abs=0.40)


def test_axial_height_r16_sinus_with_thick_mucosa_measures_bone_not_air(
    r16_thick_mucosa: tuple[dict, Volume],
):
    gt, vol = r16_thick_mucosa
    bone_lm = LabelMap.from_volume(gt["bone_mask"], vol)
    cavity_lm = LabelMap.from_volume(gt["sinus_cavity_mask"], vol)
    air_lm = LabelMap.from_volume(gt["air_mask"], vol)

    # Short (L=4) and long (L=10) implants at (0, 0, 5.0) along +z
    for length in (4.0, 10.0):
        imp = Implant(entry_lps=(0.0, 0.0, 5.0), apex_lps=(0.0, 0.0, 5.0 + length), diameter_mm=4.0)

        res_cav = axial_height_to_structure(
            bone_lm,
            cavity_lm,
            vol,
            imp,
            error_budget_mm=SYNTH_SINUS_BUDGET_MM,
            structure_name="maxillary_sinus",
        )
        assert res_cav["height_mm"] == pytest.approx(5.00, abs=0.40)
        assert res_cav["crest_point_lps"] == pytest.approx((0.0, 0.0, 5.0), abs=0.40)
        assert res_cav["structure_hit_lps"] == pytest.approx((0.0, 0.0, 10.0), abs=0.40)
        assert res_cav["structure_name"] == "maxillary_sinus"

        # CRITICAL SAFETY INVARIANT: with 4.0 mm mucosa, air lumen starts at z=14.0
        # (9.0 mm from crest). Available bone height MUST still be 5.00 mm, NOT 9.00 mm!
        res_air = axial_height_to_structure(
            bone_lm,
            air_lm,
            vol,
            imp,
            error_budget_mm=SYNTH_SINUS_BUDGET_MM,
            structure_name="maxillary_sinus",
        )
        assert res_air["height_mm"] == pytest.approx(5.00, abs=0.40)
        assert abs(res_air["height_mm"] - 9.00) > 3.0
        assert res_air["crest_point_lps"] == pytest.approx((0.0, 0.0, 5.0), abs=0.40)
        assert 9.6 <= res_air["structure_hit_lps"][2] <= 14.5
        assert res_air["height_after_budget_mm"] == pytest.approx(
            res_air["height_mm"] - SYNTH_SINUS_BUDGET_MM, abs=1e-3
        )

    # Off-center curved sinus floor at (4.0, 0.0, 5.0): analytic RBH = 5.80 mm
    imp_off = Implant(entry_lps=(4.0, 0.0, 5.0), apex_lps=(4.0, 0.0, 11.0), diameter_mm=4.0)
    res_off = axial_height_to_structure(
        bone_lm,
        air_lm,
        vol,
        imp_off,
        error_budget_mm=SYNTH_SINUS_BUDGET_MM,
        structure_name="maxillary_sinus",
    )
    assert res_off["height_mm"] == pytest.approx(PS.analytic_rbh_mm(4.0, 0.0), abs=0.40)

    # Oblique 15 deg axis toward curved sinus floor with 4.0 mm mucosa
    th = math.radians(15.0)
    ax15 = (math.sin(th), 0.0, math.cos(th))
    a_q = PS.FLOOR_CURVATURE_X * (ax15[0] ** 2)
    b_q = -ax15[2]
    c_q = PS.SINUS_FLOOR_Z - PS.CREST_Z
    t15_gt = (2.0 * c_q) / (-b_q + math.sqrt(b_q * b_q - 4.0 * a_q * c_q))
    imp_15 = Implant(
        entry_lps=(0.0, 0.0, 5.0),
        apex_lps=(5.0 * ax15[0], 0.0, 5.0 + 5.0 * ax15[2]),
        diameter_mm=4.0,
    )
    res_15 = axial_height_to_structure(
        bone_lm,
        air_lm,
        vol,
        imp_15,
        error_budget_mm=SYNTH_SINUS_BUDGET_MM,
        structure_name="maxillary_sinus",
    )
    assert res_15["height_mm"] == pytest.approx(t15_gt, abs=0.40)

    # Large error_budget_mm > height_mm produces negative height_after_budget_mm
    res_neg = axial_height_to_structure(
        bone_lm,
        air_lm,
        vol,
        Implant(entry_lps=(0.0, 0.0, 5.0), apex_lps=(0.0, 0.0, 10.0), diameter_mm=4.0),
        error_budget_mm=10.0,
        structure_name="maxillary_sinus",
    )
    assert res_neg["height_after_budget_mm"] < 0.0
    assert res_neg["height_after_budget_mm"] == pytest.approx(res_neg["height_mm"] - 10.0, abs=1e-3)


def test_axial_height_orientation_independence(
    r46_std_vol: Volume,
    r46_std_masks: dict,
    r46_flipped_vol: Volume,
    r46_flipped_masks: dict,
    r16_thick_mucosa: tuple[dict, Volume],
    r16_flipped_mucosa: tuple[dict, Volume],
):
    # R46
    imp_r46 = Implant(**P.IMPLANT)
    h_r46_std = axial_height_to_structure(
        LabelMap.from_volume(r46_std_masks["bone_cbct"], r46_std_vol),
        LabelMap.from_volume(r46_std_masks["canal"], r46_std_vol),
        r46_std_vol,
        imp_r46,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        structure_name="mandibular_canal",
    )
    h_r46_flip = axial_height_to_structure(
        LabelMap.from_volume(r46_flipped_masks["bone_cbct"], r46_flipped_vol),
        LabelMap.from_volume(r46_flipped_masks["canal"], r46_flipped_vol),
        r46_flipped_vol,
        imp_r46,
        error_budget_mm=SYNTH_ERROR_BUDGET_MM,
        structure_name="mandibular_canal",
    )
    assert h_r46_flip["height_mm"] == pytest.approx(14.75, abs=0.40)
    assert h_r46_flip["height_mm"] == pytest.approx(h_r46_std["height_mm"], abs=0.40)

    # R16
    gt_s, vol_s = r16_thick_mucosa
    gt_f, vol_f = r16_flipped_mucosa
    imp_r16 = Implant(entry_lps=(0.0, 0.0, 5.0), apex_lps=(0.0, 0.0, 11.0), diameter_mm=4.0)
    h_r16_std = axial_height_to_structure(
        LabelMap.from_volume(gt_s["bone_mask"], vol_s),
        LabelMap.from_volume(gt_s["air_mask"], vol_s),
        vol_s,
        imp_r16,
        error_budget_mm=SYNTH_SINUS_BUDGET_MM,
        structure_name="maxillary_sinus",
    )
    h_r16_flip = axial_height_to_structure(
        LabelMap.from_volume(gt_f["bone_mask"], vol_f),
        LabelMap.from_volume(gt_f["air_mask"], vol_f),
        vol_f,
        imp_r16,
        error_budget_mm=SYNTH_SINUS_BUDGET_MM,
        structure_name="maxillary_sinus",
    )
    assert h_r16_flip["height_mm"] == pytest.approx(5.00, abs=0.40)
    assert h_r16_flip["height_mm"] == pytest.approx(h_r16_std["height_mm"], abs=0.40)


def test_axial_height_fail_closed_cases(
    r46_std_vol: Volume,
    r46_std_masks: dict,
    r16_thick_mucosa: tuple[dict, Volume],
):
    bone_arr = r46_std_masks["bone_cbct"]
    canal_arr = r46_std_masks["canal"]
    bone_lm = LabelMap.from_volume(bone_arr, r46_std_vol)
    canal_lm = LabelMap.from_volume(canal_arr, r46_std_vol)
    imp = Implant(**P.IMPLANT)

    # 1. Reversed axis pointing away from canal -> GeometryError (NEVER 0 or "safe")
    imp_rev = Implant(entry_lps=(0.0, 0.0, -21.0), apex_lps=(0.0, 0.0, -17.0), diameter_mm=4.0)
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            bone_lm, canal_lm, r46_std_vol, imp_rev,
            error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
        )

    # 2. Structure offset far off-axis so ray never hits it
    far_struct = np.zeros_like(canal_arr)
    ijk_far = np.round(r46_std_vol.lps_to_index([[12.0, 0.0, -37.0]])[0]).astype(int)
    far_struct[
        ijk_far[2] - 2 : ijk_far[2] + 3,
        ijk_far[1] - 2 : ijk_far[1] + 3,
        ijk_far[0] - 2 : ijk_far[0] + 3,
    ] = True
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            bone_lm, LabelMap.from_volume(far_struct, r46_std_vol), r46_std_vol, imp,
            error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="far_canal",
        )

    # 3. R16 posterior bone wall without sinus & reversed R16 axis
    gt_16, vol_16 = r16_thick_mucosa
    bone_16_lm = LabelMap.from_volume(gt_16["bone_mask"], vol_16)
    air_16_lm = LabelMap.from_volume(gt_16["air_mask"], vol_16)
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            bone_16_lm, air_16_lm, vol_16,
            Implant(entry_lps=(0.0, 14.5, 5.0), apex_lps=(0.0, 14.5, 11.0), diameter_mm=4.0),
            error_budget_mm=SYNTH_SINUS_BUDGET_MM, structure_name="maxillary_sinus",
        )
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            bone_16_lm, air_16_lm, vol_16,
            Implant(entry_lps=(0.0, 0.0, 5.0), apex_lps=(0.0, 0.0, 1.0), diameter_mm=4.0),
            error_budget_mm=SYNTH_SINUS_BUDGET_MM, structure_name="maxillary_sinus",
        )

    # 4. Intervening second bone block between bone exit and structure -> GeometryError
    _, _, z_16 = PS.voxel_world(vol_16.affine, vol_16.data.shape)
    beyond_roof = z_16 > 29.2
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            bone_16_lm,
            LabelMap.from_volume(beyond_roof, vol_16),
            vol_16,
            Implant(entry_lps=(0.0, 0.0, 5.0), apex_lps=(0.0, 0.0, 11.0), diameter_mm=4.0),
            error_budget_mm=SYNTH_SINUS_BUDGET_MM,
            structure_name="beyond_roof",
        )

    # 5. Ray completely outside bone & entry already inside structure
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            bone_lm, canal_lm, r46_std_vol,
            Implant(entry_lps=(10.0, 0.0, -21.0), apex_lps=(10.0, 0.0, -31.0), diameter_mm=4.0),
            error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
        )
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            bone_lm, canal_lm, r46_std_vol,
            Implant(entry_lps=(0.0, 0.0, -37.0), apex_lps=(0.0, 0.0, -40.0), diameter_mm=4.0),
            error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
        )

    # 6. Empty bone or empty structure
    empty_lm = LabelMap.from_volume(np.zeros_like(bone_arr), r46_std_vol)
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            empty_lm, canal_lm, r46_std_vol, imp,
            error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
        )
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            bone_lm, empty_lm, r46_std_vol, imp,
            error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
        )

    # 7. entry_lps outside FOV & degenerate zero-length implant
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            bone_lm, canal_lm, r46_std_vol,
            Implant(entry_lps=(0.0, 0.0, -10.0), apex_lps=(0.0, 0.0, -25.0), diameter_mm=4.0),
            error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
        )
    with pytest.raises(GeometryError):
        axial_height_to_structure(
            bone_lm, canal_lm, r46_std_vol,
            Implant(entry_lps=(0.0, 0.0, -21.0), apex_lps=(0.0, 0.0, -21.0), diameter_mm=4.0),
            error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
        )

    # 8. Bare ndarray without affine (0 DeprecationWarning) & mismatched affines
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_arr, canal_lm, r46_std_vol, imp,  # type: ignore[arg-type]
                error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
            )
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm, canal_arr, r46_std_vol, imp,  # type: ignore[arg-type]
                error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
            )
    assert [w for w in caught if issubclass(w.category, DeprecationWarning)] == []

    for kind in ALL_MISMATCH_KINDS:
        bad_aff = _make_mismatched_affine(r46_std_vol.affine, r46_std_vol.spacing, kind)
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                LabelMap(bone_arr, bad_aff), canal_lm, r46_std_vol, imp,
                error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
            )
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm, LabelMap(canal_arr, bad_aff), r46_std_vol, imp,
                error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name="mandibular_canal",
            )

    # 9. Invalid error_budget_mm, step_mm, structure_name
    for bad_budget in (-0.1, float("nan"), float("inf"), float("-inf"), True, False, None):
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm, canal_lm, r46_std_vol, imp,
                error_budget_mm=bad_budget, structure_name="mandibular_canal",  # type: ignore[arg-type]
            )
    for bad_step in (0.0, -0.05, float("nan"), True):
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm, canal_lm, r46_std_vol, imp,
                error_budget_mm=SYNTH_ERROR_BUDGET_MM,
                structure_name="mandibular_canal",
                step_mm=bad_step,  # type: ignore[arg-type]
            )
    for bad_name in ("", "   "):
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm, canal_lm, r46_std_vol, imp,
                error_budget_mm=SYNTH_ERROR_BUDGET_MM, structure_name=bad_name,
            )


# ---------------------------------------------------------------------------
# 4. 600x600x600 memory budget (ROI-cropped, < 100 MiB peak allocation)
# ---------------------------------------------------------------------------
def test_600_cubed_f05_extensions_memory_budget():
    shape = (600, 600, 600)
    spacing = (0.3, 0.3, 0.3)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0], affine[1, 1], affine[2, 2] = spacing
    affine[:3, 3] = [-90.0, -90.0, -90.0]
    vol = Volume(
        data=np.broadcast_to(np.float32(0.0), shape),
        affine=affine,
        spacing=spacing,
        series_uid="SYNTH-600-F05",
    )
    imp = Implant(entry_lps=(0.0, 0.0, 0.0), apex_lps=(0.0, 0.0, -10.0), diameter_mm=4.0)

    bone_arr = np.zeros(shape, dtype=bool)
    b_lo = np.floor(vol.lps_to_index([[-4.0, -10.0, -15.0]])[0]).astype(int)
    b_hi = np.ceil(vol.lps_to_index([[4.0, 10.0, 0.5]])[0]).astype(int) + 1
    bkk, bjj, bii = np.meshgrid(
        np.arange(b_lo[2], b_hi[2]),
        np.arange(b_lo[1], b_hi[1]),
        np.arange(b_lo[0], b_hi[0]),
        indexing="ij",
    )
    bpts = vol.index_to_lps(np.c_[bii.ravel(), bjj.ravel(), bkk.ravel()])
    bone_hit = (
        (np.abs(bpts[:, 0]) <= 3.5)
        & (np.abs(bpts[:, 1]) <= 9.0)
        & (bpts[:, 2] >= -14.75)
        & (bpts[:, 2] <= 0.0)
    ).reshape(bkk.shape)
    bone_arr[b_lo[2] : b_hi[2], b_lo[1] : b_hi[1], b_lo[0] : b_hi[0]] = bone_hit
    bone_lm = LabelMap(bone_arr, affine)

    struct_arr = np.zeros(shape, dtype=bool)
    s_lo = np.floor(vol.lps_to_index([[-3.0, -9.0, -18.0]])[0]).astype(int)
    s_hi = np.ceil(vol.lps_to_index([[3.0, 3.0, 1.0]])[0]).astype(int) + 1
    skk, sjj, sii = np.meshgrid(
        np.arange(s_lo[2], s_hi[2]),
        np.arange(s_lo[1], s_hi[1]),
        np.arange(s_lo[0], s_hi[0]),
        indexing="ij",
    )
    spts = vol.index_to_lps(np.c_[sii.ravel(), sjj.ravel(), skk.ravel()])
    # Cylinder root at y=-6.0, r=2.0 (clearance = 2.00 mm) plus canal below at z=-16.0, r=1.25
    root_or_canal = (
        ((spts[:, 0] ** 2 + (spts[:, 1] + 6.0) ** 2 <= 2.0 ** 2) & (spts[:, 2] >= -12.0) & (spts[:, 2] <= 0.0))
        | (spts[:, 0] ** 2 + (spts[:, 2] + 16.0) ** 2 <= 1.25 ** 2)
    ).reshape(skk.shape)
    struct_arr[s_lo[2] : s_hi[2], s_lo[1] : s_hi[1], s_lo[0] : s_hi[0]] = root_or_canal
    struct_lm = LabelMap(struct_arr, affine)

    try:
        # 1. bone_wall_profile
        gc.collect()
        tracemalloc.start()
        try:
            walls = bone_wall_profile(bone_lm, vol, imp, (1.0, 0.0, 0.0), [0.0, 5.0])
            _, peak_wall = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_wall < PEAK_MEM_LIMIT_BYTES
        assert walls[0]["buccal_wall_mm"] == pytest.approx(1.5, abs=0.35)

        # 2. clearance_to_adjacent_roots
        gc.collect()
        tracemalloc.start()
        try:
            clr = clearance_to_adjacent_roots(
                imp, struct_lm, vol, error_budget_mm=SYNTH_ERROR_BUDGET_MM
            )
            _, peak_clr = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_clr < PEAK_MEM_LIMIT_BYTES
        assert clr["collision"] is False
        assert clr["value_mm"] == pytest.approx(2.00, abs=0.40)

        # 3. axial_height_to_structure
        gc.collect()
        tracemalloc.start()
        try:
            ax_h = axial_height_to_structure(
                bone_lm,
                struct_lm,
                vol,
                imp,
                error_budget_mm=SYNTH_ERROR_BUDGET_MM,
                structure_name="canal",
            )
            _, peak_ax = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_ax < PEAK_MEM_LIMIT_BYTES
        assert ax_h["height_mm"] == pytest.approx(14.75, abs=0.40)
    finally:
        del struct_lm, struct_arr, bone_lm, bone_arr
        gc.collect()
