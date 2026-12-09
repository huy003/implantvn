"""Contract tests for A4-01: LabelMap grid enforcement and fail-closed width_profile.

Written in Step 1 (Carbon / TDD red phase) before implementing ivn/geom/grid.py.
Implementation in Step 2 (Neon) must satisfy all tests here without altering the
contract expectations, while keeping all 85 existing tests passing.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from ivn.geom import phantom as P
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import (
    conservative_clearance_bound_mm,
    GeometryError,
    Implant,
    clearance_to_structure,
    planned_augmentation,
    rasterize_occupancy,
    width_deficit,
    width_profile,
)
from ivn.geom.grid import LabelMap
from ivn.geom.pipeline import run_case

CFG = dict(min_wall_mm=1.5, error_budget_mm=1.0)  # SYNTHETIC test params, not clinical


def _k7_bound(imp, spacing):
    """K7 (Lead duyệt phương án A, 2026-12-09): value_mm là cận dưới bảo thủ = EDT − ‖spacing‖ − cận lấy mẫu ⇒ một chiều: GT − (‖spacing‖ + s_c) − tol ≤ v ≤ GT + 1e-9."""
    return conservative_clearance_bound_mm(imp, spacing, 0.1)


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def std_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("grid_std")
    P.write_phantom(d)
    return d


@pytest.fixture(scope="module")
def std_vol(std_dir) -> Volume:
    return load_series(std_dir)


@pytest.fixture(scope="module")
def std_masks(std_vol: Volume) -> dict:
    bone = std_vol.data > 800
    canal = ((std_vol.data > 150) & (std_vol.data < 450)) & ~bone
    lab, n = ndimage.label(canal)
    if n > 1:
        sizes = ndimage.sum(canal, lab, range(1, n + 1))
        canal = lab == (1 + int(np.argmax(sizes)))
    occ = rasterize_occupancy(P.graft_region_fn, std_vol, P.GRAFT_BBOX, supersample=5)
    target_occ = np.maximum(bone.astype(np.float32), occ)
    target_bool = bone | (occ >= 0.5)
    _, y, _ = P.voxel_world(std_vol.affine, std_vol.data.shape)
    half_roi = y >= 0.0
    return {
        "bone": bone,
        "canal": canal,
        "occ": occ,
        "target_occ": target_occ,
        "target_bool": target_bool,
        "half_roi": half_roi,
    }


def _make_mismatched_affine(base: np.ndarray, spacing: tuple[float, float, float], kind: str) -> np.ndarray:
    """Return a valid right-handed 4x4 affine that differs from `base` while keeping array shape."""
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
        th = np.deg2rad(15.0)
        rz = np.array(
            [
                [np.cos(th), -np.sin(th), 0.0],
                [np.sin(th), np.cos(th), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        a[:3, :3] = rz @ a[:3, :3]
    elif kind == "axis_flip":
        # 180-deg rotation around Y: flips x and z axes while staying right-handed (det > 0)
        a[:3, 0] *= -1.0
        a[:3, 2] *= -1.0
    elif kind == "different_spacing":
        a[:3, 0] *= 1.1
    else:
        raise ValueError(f"Unknown mismatch kind: {kind}")
    return a


ALL_MISMATCH_KINDS = [
    "translate_5mm",
    "half_voxel_x",
    "half_voxel_y",
    "half_voxel_z",
    "rotated_15deg",
    "axis_flip",
    "different_spacing",
]

CORE_MISMATCH_KINDS = [
    "translate_5mm",
    "half_voxel_x",
    "rotated_15deg",
    "different_spacing",
]


# ---------------------------------------------------------------------------
# 1. LabelMap validation & helpers
# ---------------------------------------------------------------------------
def test_labelmap_valid_creation_and_copy_semantics():
    data = np.zeros((4, 5, 6), dtype=bool)
    data[1:3, 2:4, 3:5] = True
    src_aff = np.diag([0.3, 0.25, 0.4, 1.0]).astype(np.float32)

    lm = LabelMap(data, src_aff)
    assert lm.data.shape == (4, 5, 6)
    assert lm.data.dtype == bool
    assert lm.affine.shape == (4, 4)
    assert lm.affine.dtype == np.float64
    assert np.allclose(lm.affine, src_aff)

    # Mutating source affine must not mutate stored LabelMap affine
    src_aff[0, 3] = 99.0
    assert lm.affine[0, 3] == pytest.approx(0.0)


def test_labelmap_accepts_rotated_right_handed_affine_and_all_false_mask():
    data = np.zeros((4, 4, 4), dtype=bool)
    th = np.deg2rad(30.0)
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = np.array(
        [
            [np.cos(th), -np.sin(th), 0.0],
            [np.sin(th), np.cos(th), 0.0],
            [0.0, 0.0, 1.0],
        ]
    ) @ np.diag([0.3, 0.25, 0.4])
    aff[:3, 3] = [-10.0, 5.0, -20.0]

    lm = LabelMap(data, aff)
    assert lm.data.shape == (4, 4, 4)
    assert np.allclose(lm.affine, aff)


def test_labelmap_from_volume_copies_affine(std_vol: Volume, std_masks: dict):
    lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    assert lm.data.dtype == bool
    assert lm.data.shape == std_vol.data.shape
    assert np.array_equal(lm.data, std_masks["bone"])
    assert lm.affine.dtype == np.float64
    assert np.allclose(lm.affine, std_vol.affine)
    assert lm.affine is not std_vol.affine


@pytest.mark.parametrize(
    "bad_data",
    [
        np.ones((6,), dtype=bool),
        np.ones((4, 4), dtype=bool),
        np.ones((2, 3, 4, 5), dtype=bool),
        np.zeros((0, 4, 4), dtype=bool),
        np.ones((4, 4, 4), dtype=np.uint8),
        np.ones((4, 4, 4), dtype=np.int32),
        np.ones((4, 4, 4), dtype=np.float32),
        [[[True, False], [False, True]]],
    ],
)
def test_labelmap_rejects_invalid_data(bad_data):
    aff = np.eye(4, dtype=np.float64)
    with pytest.raises(GeometryError) as exc_info:
        LabelMap(bad_data, aff)
    assert str(exc_info.value).strip()


def _invalid_affines() -> list[np.ndarray]:
    nan_aff = np.eye(4, dtype=np.float64)
    nan_aff[0, 3] = np.nan

    inf_aff = np.eye(4, dtype=np.float64)
    inf_aff[1, 1] = np.inf

    bad_row_zero = np.eye(4, dtype=np.float64)
    bad_row_zero[3, 3] = 0.0

    bad_row_nonhom = np.eye(4, dtype=np.float64)
    bad_row_nonhom[3, 0] = 1.0

    zero_linear = np.eye(4, dtype=np.float64)
    zero_linear[:3, :3] = 0.0

    singular = np.eye(4, dtype=np.float64)
    singular[:3, 1] = singular[:3, 0]

    sheared = np.diag([0.3, 0.25, 0.4, 1.0])
    sheared[0, 1] = 0.2

    left_handed = np.diag([-0.3, 0.25, 0.4, 1.0])

    return [
        np.eye(3, dtype=np.float64),
        np.zeros((3, 4), dtype=np.float64),
        np.zeros((16,), dtype=np.float64),
        nan_aff,
        inf_aff,
        bad_row_zero,
        bad_row_nonhom,
        zero_linear,
        singular,
        sheared,
        left_handed,
    ]


@pytest.mark.parametrize("bad_aff", _invalid_affines())
def test_labelmap_rejects_invalid_affine(bad_aff):
    data = np.ones((4, 4, 4), dtype=bool)
    with pytest.raises(GeometryError) as exc_info:
        LabelMap(data, bad_aff)
    assert str(exc_info.value).strip()


# ---------------------------------------------------------------------------
# 2 & 3. Grid affine mismatch rejected across ALL THREE geometry functions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ALL_MISMATCH_KINDS)
def test_clearance_rejects_mismatched_labelmap_affine(std_vol: Volume, std_masks: dict, kind: str):
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, kind)
    bad_canal = LabelMap(std_masks["canal"], bad_aff)
    imp = Implant(**P.IMPLANT)
    with pytest.raises(GeometryError) as exc_info:
        clearance_to_structure(imp, bad_canal, std_vol, error_budget_mm=1.0, structure_name="canal")
    assert str(exc_info.value).strip()


@pytest.mark.parametrize("kind", CORE_MISMATCH_KINDS)
def test_clearance_rejects_mismatched_mask_affine_kwarg(std_vol: Volume, std_masks: dict, kind: str):
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, kind)
    imp = Implant(**P.IMPLANT)
    with pytest.raises(GeometryError):
        clearance_to_structure(
            imp,
            std_masks["canal"],
            std_vol,
            error_budget_mm=1.0,
            structure_name="canal",
            mask_affine=bad_aff,
        )


def test_clearance_rejects_invalid_or_conflicting_mask_affine(std_vol: Volume, std_masks: dict):
    imp = Implant(**P.IMPLANT)
    with pytest.raises(GeometryError):
        clearance_to_structure(
            imp,
            std_masks["canal"],
            std_vol,
            error_budget_mm=1.0,
            structure_name="canal",
            mask_affine=np.eye(3),
        )
    good_lm = LabelMap.from_volume(std_masks["canal"], std_vol)
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, "half_voxel_x")
    with pytest.raises(GeometryError):
        clearance_to_structure(
            imp,
            good_lm,
            std_vol,
            error_budget_mm=1.0,
            structure_name="canal",
            mask_affine=bad_aff,
        )


@pytest.mark.parametrize("kind", ALL_MISMATCH_KINDS)
def test_width_profile_rejects_mismatched_labelmap_affine(std_vol: Volume, std_masks: dict, kind: str):
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, kind)
    bad_bone = LabelMap(std_masks["bone"], bad_aff)
    imp = Implant(**P.IMPLANT)
    with pytest.raises(GeometryError) as exc_info:
        width_profile(bad_bone, std_vol, imp, bl_dir_lps=(1, 0, 0), depths_mm=[0, 3])
    assert str(exc_info.value).strip()


@pytest.mark.parametrize("kind", CORE_MISMATCH_KINDS)
def test_width_profile_rejects_mismatched_mask_affine_kwarg(std_vol: Volume, std_masks: dict, kind: str):
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, kind)
    imp = Implant(**P.IMPLANT)
    with pytest.raises(GeometryError):
        width_profile(
            std_masks["bone"],
            std_vol,
            imp,
            bl_dir_lps=(1, 0, 0),
            depths_mm=[0, 3],
            mask_affine=bad_aff,
        )


def test_width_profile_rejects_invalid_or_conflicting_mask_affine(std_vol: Volume, std_masks: dict):
    imp = Implant(**P.IMPLANT)
    with pytest.raises(GeometryError):
        width_profile(
            std_masks["bone"],
            std_vol,
            imp,
            bl_dir_lps=(1, 0, 0),
            depths_mm=[0, 3],
            mask_affine=np.diag([-0.3, 0.25, 0.4, 1.0]),
        )
    good_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, "half_voxel_y")
    with pytest.raises(GeometryError):
        width_profile(
            good_lm,
            std_vol,
            imp,
            bl_dir_lps=(1, 0, 0),
            depths_mm=[0, 3],
            mask_affine=bad_aff,
        )


@pytest.mark.parametrize("kind", ALL_MISMATCH_KINDS)
def test_planned_augmentation_rejects_mismatched_current_bone_labelmap(std_vol: Volume, std_masks: dict, kind: str):
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, kind)
    target_lm = LabelMap.from_volume(std_masks["target_bool"], std_vol)
    bad_current = LabelMap(std_masks["bone"], bad_aff)
    with pytest.raises(GeometryError):
        planned_augmentation(target_lm, bad_current, std_vol)


@pytest.mark.parametrize("kind", CORE_MISMATCH_KINDS)
def test_planned_augmentation_rejects_mismatched_current_affine_kwarg(std_vol: Volume, std_masks: dict, kind: str):
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, kind)
    target_lm = LabelMap.from_volume(std_masks["target_bool"], std_vol)
    with pytest.raises(GeometryError):
        planned_augmentation(target_lm, std_masks["bone"], std_vol, current_affine=bad_aff)


@pytest.mark.parametrize("kind", ALL_MISMATCH_KINDS)
def test_planned_augmentation_rejects_mismatched_target_bone_labelmap(std_vol: Volume, std_masks: dict, kind: str):
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, kind)
    bad_target = LabelMap(std_masks["target_bool"], bad_aff)
    current_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    with pytest.raises(GeometryError):
        planned_augmentation(bad_target, current_lm, std_vol)


@pytest.mark.parametrize("kind", ALL_MISMATCH_KINDS)
def test_planned_augmentation_rejects_mismatched_target_occupancy_affine(std_vol: Volume, std_masks: dict, kind: str):
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, kind)
    current_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    with pytest.raises(GeometryError):
        planned_augmentation(
            std_masks["target_occ"],
            current_lm,
            std_vol,
            target_affine=bad_aff,
        )


@pytest.mark.parametrize("kind", ALL_MISMATCH_KINDS)
def test_planned_augmentation_rejects_mismatched_roi_labelmap(std_vol: Volume, std_masks: dict, kind: str):
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, kind)
    target_lm = LabelMap.from_volume(std_masks["target_bool"], std_vol)
    current_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    bad_roi = LabelMap(std_masks["half_roi"], bad_aff)
    with pytest.raises(GeometryError):
        planned_augmentation(target_lm, current_lm, std_vol, roi=bad_roi)


@pytest.mark.parametrize("kind", CORE_MISMATCH_KINDS)
def test_planned_augmentation_rejects_mismatched_roi_affine_kwarg(std_vol: Volume, std_masks: dict, kind: str):
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, kind)
    current_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    with pytest.raises(GeometryError):
        planned_augmentation(
            std_masks["target_occ"],
            current_lm,
            std_vol,
            roi=std_masks["half_roi"],
            target_affine=std_vol.affine,
            roi_affine=bad_aff,
        )


def test_planned_augmentation_rejects_invalid_or_conflicting_affine_kwargs(std_vol: Volume, std_masks: dict):
    bone_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    target_lm = LabelMap.from_volume(std_masks["target_bool"], std_vol)
    roi_lm = LabelMap.from_volume(std_masks["half_roi"], std_vol)
    bad_aff = _make_mismatched_affine(std_vol.affine, std_vol.spacing, "half_voxel_z")

    with pytest.raises(GeometryError):
        planned_augmentation(std_masks["target_occ"], bone_lm, std_vol, target_affine=np.eye(3))
    with pytest.raises(GeometryError):
        planned_augmentation(target_lm, std_masks["bone"], std_vol, current_affine=np.eye(3))
    with pytest.raises(GeometryError):
        planned_augmentation(target_lm, bone_lm, std_vol, roi=std_masks["half_roi"], roi_affine=np.eye(3))

    with pytest.raises(GeometryError):
        planned_augmentation(target_lm, bone_lm, std_vol, target_affine=bad_aff)
    with pytest.raises(GeometryError):
        planned_augmentation(target_lm, bone_lm, std_vol, current_affine=bad_aff)
    with pytest.raises(GeometryError):
        planned_augmentation(target_lm, bone_lm, std_vol, roi=roi_lm, roi_affine=bad_aff)


def test_labelmap_shape_mismatch_refused_across_all_three(std_vol: Volume, std_masks: dict):
    imp = Implant(**P.IMPLANT)
    canal_short = LabelMap(std_masks["canal"][:-1], std_vol.affine)
    bone_short = LabelMap(std_masks["bone"][:-1], std_vol.affine)
    target_short = LabelMap(std_masks["target_bool"][:-1], std_vol.affine)
    roi_short = LabelMap(std_masks["half_roi"][:-1], std_vol.affine)

    canal_ok = LabelMap.from_volume(std_masks["canal"], std_vol)
    bone_ok = LabelMap.from_volume(std_masks["bone"], std_vol)
    target_ok = LabelMap.from_volume(std_masks["target_bool"], std_vol)

    with pytest.raises(GeometryError):
        clearance_to_structure(imp, canal_short, std_vol, error_budget_mm=1.0, structure_name="canal")
    with pytest.raises(GeometryError):
        width_profile(bone_short, std_vol, imp, bl_dir_lps=(1, 0, 0), depths_mm=[0, 3])
    with pytest.raises(GeometryError):
        planned_augmentation(target_short, bone_ok, std_vol)
    with pytest.raises(GeometryError):
        planned_augmentation(target_ok, bone_short, std_vol)
    with pytest.raises(GeometryError):
        planned_augmentation(target_ok, bone_ok, std_vol, roi=roi_short)
    # Keep canal_ok referenced cleanly
    assert canal_ok.data.shape == std_vol.data.shape


# ---------------------------------------------------------------------------
# 4. width_profile outside bone & width_deficit fail-closed (None, never 0.0)
# ---------------------------------------------------------------------------
def test_width_profile_outside_bone_returns_none_never_zero(std_vol: Volume, std_masks: dict):
    bone_lm = LabelMap.from_volume(std_masks["bone"], std_vol)

    # Case A: implant laterally outside the ridge (|x| > 3.5 everywhere)
    imp_lateral = Implant(entry_lps=(10.0, 0.0, -21.0), apex_lps=(10.0, 0.0, -31.0), diameter_mm=4.0)
    prof_lat = width_profile(bone_lm, std_vol, imp_lateral, bl_dir_lps=(1, 0, 0), depths_mm=[0.0, 3.0, 6.0])
    assert len(prof_lat) == 3
    for row in prof_lat:
        assert row["axis_in_bone"] is False
        assert row["width_mm"] is None
        assert row["width_mm"] != 0.0

    # Case B: mixed depths on standard implant — above crest (-2 mm -> z=-19) and below base (23 mm -> z=-44)
    imp_std = Implant(**P.IMPLANT)
    prof_mixed = width_profile(
        bone_lm,
        std_vol,
        imp_std,
        bl_dir_lps=(1, 0, 0),
        depths_mm=[-2.0, 0.0, 3.0, 23.0],
    )
    by_depth = {r["depth_mm"]: r for r in prof_mixed}

    for out_dep in (-2.0, 23.0):
        assert by_depth[out_dep]["axis_in_bone"] is False
        assert by_depth[out_dep]["width_mm"] is None

    for in_dep in (0.0, 3.0):
        assert by_depth[in_dep]["axis_in_bone"] is True
        assert by_depth[in_dep]["width_mm"] == pytest.approx(float(P.ridge_width(P.CREST_Z - in_dep)), abs=0.35)


def test_width_deficit_fails_closed_on_none(std_vol: Volume, std_masks: dict):
    bone_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    imp = Implant(**P.IMPLANT)
    prof = width_profile(bone_lm, std_vol, imp, bl_dir_lps=(1, 0, 0), depths_mm=[-2.0, 0.0, 3.0, 23.0])

    # Must not raise TypeError when profile contains width_mm=None
    deficits = width_deficit(prof, implant_diameter_mm=4.0, min_wall_mm=1.5)
    by_depth = {r["depth_mm"]: r for r in deficits}

    for out_dep in (-2.0, 23.0):
        assert by_depth[out_dep]["axis_in_bone"] is False
        assert by_depth[out_dep]["width_mm"] is None
        assert by_depth[out_dep]["required_mm"] == pytest.approx(7.0)
        assert by_depth[out_dep]["deficit_mm"] is None

    for in_dep in (0.0, 3.0):
        row = by_depth[in_dep]
        assert row["axis_in_bone"] is True
        assert row["width_mm"] is not None
        assert row["deficit_mm"] == pytest.approx(max(0.0, 7.0 - row["width_mm"]), abs=1e-3)

    # Direct synthetic profile containing None
    synth_res = width_deficit(
        [{"depth_mm": 1.0, "width_mm": None, "axis_in_bone": False}],
        implant_diameter_mm=4.0,
        min_wall_mm=1.5,
    )
    assert synth_res == [
        {
            "depth_mm": 1.0,
            "width_mm": None,
            "axis_in_bone": False,
            "required_mm": 7.0,
            "deficit_mm": None,
        }
    ]


# ---------------------------------------------------------------------------
# 5. Matching LabelMap & matching *_affine= pass & match analytic ground truth
# ---------------------------------------------------------------------------
def test_matching_labelmap_and_affine_kwargs_match_analytic_ground_truth(std_vol: Volume, std_masks: dict):
    imp = Implant(**P.IMPLANT)
    canal_lm = LabelMap.from_volume(std_masks["canal"], std_vol)
    bone_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    target_bool_lm = LabelMap.from_volume(std_masks["target_bool"], std_vol)
    roi_lm = LabelMap.from_volume(std_masks["half_roi"], std_vol)

    # Clearance
    clr = clearance_to_structure(imp, canal_lm, std_vol, error_budget_mm=1.0, structure_name="mandibular_canal")
    assert not clr["collision"]
    assert P.GT_CLEARANCE_MM - _k7_bound(imp, std_vol.spacing) - 0.4 <= clr["value_mm"] <= P.GT_CLEARANCE_MM + 1e-9
    assert clr["value_after_budget_mm"] == pytest.approx(clr["value_mm"] - 1.0)

    clr_kw = clearance_to_structure(
        imp,
        std_masks["canal"],
        std_vol,
        error_budget_mm=1.0,
        structure_name="mandibular_canal",
        mask_affine=std_vol.affine.copy(),
    )
    assert clr_kw["value_mm"] == pytest.approx(clr["value_mm"])

    # Width profile
    depths = [0, 1.5, 3, 4.5, 6, 8, 10]
    prof = width_profile(bone_lm, std_vol, imp, bl_dir_lps=(1, 0, 0), depths_mm=depths)
    for row in prof:
        assert row["axis_in_bone"] is True
        z = P.CREST_Z - row["depth_mm"]
        assert row["width_mm"] == pytest.approx(float(P.ridge_width(z)), abs=0.35)

    prof_kw = width_profile(
        std_masks["bone"],
        std_vol,
        imp,
        bl_dir_lps=(1, 0, 0),
        depths_mm=depths,
        mask_affine=std_vol.affine.copy(),
    )
    assert [r["width_mm"] for r in prof_kw] == [r["width_mm"] for r in prof]

    # Planned augmentation: float occupancy + target_affine= + LabelMap current_bone
    _, aug = planned_augmentation(
        std_masks["target_occ"],
        bone_lm,
        std_vol,
        target_affine=std_vol.affine.copy(),
    )
    assert aug["planned_volume_mm3"] == pytest.approx(P.GT_AUG_MM3, rel=0.05)

    # Planned augmentation with half-ROI LabelMap (y >= 0 -> half of 72 mm^3)
    _, aug_half = planned_augmentation(
        std_masks["target_occ"],
        bone_lm,
        std_vol,
        roi=roi_lm,
        target_affine=std_vol.affine.copy(),
    )
    assert aug_half["planned_volume_mm3"] == pytest.approx(P.GT_AUG_MM3 / 2.0, rel=0.08)

    # Planned augmentation with bool LabelMap target & explicit matching *_affine kwargs
    _, aug_bool = planned_augmentation(target_bool_lm, bone_lm, std_vol)
    assert aug_bool["voxel_count"] > 0

    _, aug_kw = planned_augmentation(
        std_masks["target_occ"],
        std_masks["bone"],
        std_vol,
        roi=std_masks["half_roi"],
        target_affine=std_vol.affine.copy(),
        current_affine=std_vol.affine.copy(),
        roi_affine=std_vol.affine.copy(),
    )
    assert aug_kw["planned_volume_mm3"] == pytest.approx(aug_half["planned_volume_mm3"])


def test_matching_flipped_acquisition_labelmap_passes(tmp_path, std_vol: Volume, std_masks: dict):
    P.write_phantom(tmp_path, row_dir=(-1, 0, 0), col_dir=(0, 1, 0))
    flipped_vol = load_series(tmp_path)
    bone = flipped_vol.data > 800
    canal = ((flipped_vol.data > 150) & (flipped_vol.data < 450)) & ~bone
    lab, n = ndimage.label(canal)
    if n > 1:
        sizes = ndimage.sum(canal, lab, range(1, n + 1))
        canal = lab == (1 + int(np.argmax(sizes)))

    imp = Implant(**P.IMPLANT)
    canal_lm = LabelMap.from_volume(canal, flipped_vol)
    bone_lm = LabelMap.from_volume(bone, flipped_vol)

    clr = clearance_to_structure(imp, canal_lm, flipped_vol, error_budget_mm=1.0, structure_name="canal")
    assert P.GT_CLEARANCE_MM - _k7_bound(imp, flipped_vol.spacing) - 0.4 <= clr["value_mm"] <= P.GT_CLEARANCE_MM + 1e-9
    prof = width_profile(bone_lm, flipped_vol, imp, bl_dir_lps=(1, 0, 0), depths_mm=[0, 3, 6])
    for row in prof:
        assert row["axis_in_bone"] is True
        assert row["width_mm"] == pytest.approx(float(P.ridge_width(P.CREST_Z - row["depth_mm"])), abs=0.35)

    # Cross-using a LabelMap from std_vol against flipped_vol (same shape, different affine) must fail
    std_canal_lm = LabelMap.from_volume(std_masks["canal"], std_vol)
    assert std_canal_lm.data.shape == flipped_vol.data.shape
    with pytest.raises(GeometryError):
        clearance_to_structure(imp, std_canal_lm, flipped_vol, error_budget_mm=1.0, structure_name="canal")


# ---------------------------------------------------------------------------
# 6. pipeline.run_case regression check
# ---------------------------------------------------------------------------
def test_pipeline_run_case_regression_and_analytic_check(std_dir):
    res = run_case(std_dir, **CFG)
    assert res["case_id"] == "IVN-SYNTH-001"
    assert res["data_kind"] == "SYNTHETIC_PHANTOM"
    assert len(res["measurements"]) == 1
    assert (
        P.GT_CLEARANCE_MM - _k7_bound(Implant(**P.IMPLANT), load_series(std_dir).spacing) - 0.4
        <= res["measurements"][0]["value_mm"]
        <= P.GT_CLEARANCE_MM + 1e-9
    )
    assert res["augmentation"]["planned_volume_mm3"] == pytest.approx(P.GT_AUG_MM3, rel=0.05)
    assert all(r["axis_in_bone"] is True and r["width_mm"] is not None for r in res["width_before"])
    assert all(r["deficit_mm"] is not None for r in res["width_before"])
    assert all(r["axis_in_bone"] is True and r["width_mm"] is not None for r in res["width_after_target"])
    assert all(r["deficit_mm"] is not None for r in res["width_after_target"])
