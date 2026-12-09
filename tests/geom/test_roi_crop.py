"""Contract tests for A4-02: ROI-cropped geometry, 600^3 memory budget, and strict affine checks.

Written in Step 1 (Carbon / TDD red phase) before implementing ROI cropping and
strict bare-ndarray rejection in ivn/geom/geometry.py and ivn/geom/pipeline.py.
Implementation in Step 2 (Neon) must satisfy all tests here without modifying this file.
"""
from __future__ import annotations

import gc
import tracemalloc
import warnings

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
    implant_surface_points,
    planned_augmentation,
    rasterize_occupancy,
    width_profile,
)
from ivn.geom.grid import LabelMap
from ivn.geom.pipeline import run_case

CFG = dict(min_wall_mm=1.5, error_budget_mm=1.0)  # SYNTHETIC params, not clinical thresholds
PEAK_MEM_LIMIT_BYTES = 100 * 1024 * 1024  # 100 MiB (vs 824 MiB float32 / 1648 MiB float64 at 600^3)
EQUIV_TOL = 1e-6


# ---------------------------------------------------------------------------
# Independent full-volume reference implementations (for small phantoms only)
# ---------------------------------------------------------------------------
def _reference_clearance(
    imp: Implant,
    struct_mask: np.ndarray,
    vol: Volume,
    *,
    error_budget_mm: float,
    structure_name: str,
) -> dict:
    sx, sy, sz = vol.spacing
    dist = ndimage.distance_transform_edt(~struct_mask, sampling=(sz, sy, sx))
    pts = implant_surface_points(imp)
    ijk = vol.lps_to_index(pts)
    shape = np.array(vol.data.shape)[::-1]
    if np.any(ijk < 0) or np.any(ijk > shape - 1):
        raise GeometryError("Implant outside FOV")
    d = ndimage.map_coordinates(dist, ijk[:, ::-1].T, order=1)
    surface_hit = bool(
        ndimage.map_coordinates(struct_mask.astype(np.uint8), ijk[:, ::-1].T, order=0).any()
    )

    # Independent full-volume check for any structure voxel inside implant cylinder
    kk, jj, ii = np.nonzero(struct_mask)
    if kk.size == 0:
        interior_hit = False
    else:
        s_pts = vol.index_to_lps(np.c_[ii, jj, kk])
        e = np.array(imp.entry_lps, dtype=float)
        ax = imp.axis
        t = (s_pts - e) @ ax
        radial = np.linalg.norm((s_pts - e) - np.outer(t, ax), axis=1)
        interior_hit = bool(
            np.any((t >= 0) & (t <= imp.length_mm) & (radial <= imp.diameter_mm / 2.0))
        )

    collision = bool(surface_hit or interior_hit)
    half_voxel = 0.5 * max(vol.spacing)
    # K7 (Lead duyệt phương án A): phần trừ là cận bảo thủ đã chứng minh (‖spacing‖ + cận lấy mẫu).
    bound = conservative_clearance_bound_mm(imp, vol.spacing, 0.1)
    measured = 0.0 if collision else max(0.0, float(d.min() - bound))
    k = int(np.argmin(d))
    return {
        "type": f"clearance_{structure_name}",
        "value_mm": round(measured, 3),
        "collision": collision,
        "interior_overlap": bool(interior_hit),
        "contact_within_discretization": (not collision) and measured < half_voxel,
        "value_after_budget_mm": round(measured - error_budget_mm, 3),
        "discretization_mm": round(half_voxel, 3),
        "closest_implant_point_lps": [round(float(x), 3) for x in pts[k]],
    }


def _reference_occupancy_full_volume(
    region_fn,
    vol: Volume,
    supersample: int = 5,
) -> np.ndarray:
    """Evaluate supersampled occupancy over every voxel of the volume (slice by slice)."""
    nk, nj, ni = vol.data.shape
    ref = np.zeros((nk, nj, ni), dtype=np.float32)
    A = vol.affine
    offs = (np.arange(supersample) + 0.5) / supersample - 0.5
    jj, ii = np.meshgrid(np.arange(nj, dtype=float), np.arange(ni, dtype=float), indexing="ij")
    denom = float(supersample ** 3)
    for k_idx in range(nk):
        acc = np.zeros((nj, ni), dtype=np.float32)
        kk_base = float(k_idx)
        for oi in offs:
            for oj in offs:
                for ok in offs:
                    iii = ii + oi
                    jjj = jj + oj
                    kkk = kk_base + ok
                    x = A[0, 0] * iii + A[0, 1] * jjj + A[0, 2] * kkk + A[0, 3]
                    y = A[1, 0] * iii + A[1, 1] * jjj + A[1, 2] * kkk + A[1, 3]
                    z = A[2, 0] * iii + A[2, 1] * jjj + A[2, 2] * kkk + A[2, 3]
                    acc += region_fn(x, y, z)
        ref[k_idx] = acc / denom
    return ref


def _reference_planned_augmentation(
    target_arr: np.ndarray,
    curr_mask: np.ndarray,
    vol: Volume,
    roi_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    tgt = target_arr.astype(np.float32)
    frac = tgt * (~curr_mask)
    if roi_mask is not None:
        frac = frac * roi_mask
    removed = curr_mask & (tgt < 0.5)
    if roi_mask is not None:
        removed &= roi_mask
    sx, sy, sz = vol.spacing
    vv = sx * sy * sz
    aug = frac >= 0.5
    mm3 = float(frac.sum()) * vv
    edge = aug & ndimage.binary_dilation(curr_mask)
    unc = 0.5 * float(edge.sum()) * vv
    return aug, {
        "voxel_count": int(aug.sum()),
        "voxel_volume_mm3": vv,
        "planned_volume_mm3": round(mm3, 3),
        "planned_volume_cm3": round(mm3 / 1000.0, 6),
        "discretization_uncertainty_mm3": round(unc, 3),
        "target_removes_existing_bone_voxels": int(removed.sum()),
    }


def _assert_clearance_equiv(got: dict, ref: dict) -> None:
    assert got["type"] == ref["type"]
    assert got["collision"] is ref["collision"]
    assert got["interior_overlap"] is ref["interior_overlap"]
    assert got["contact_within_discretization"] is ref["contact_within_discretization"]
    assert got["value_mm"] == pytest.approx(ref["value_mm"], abs=EQUIV_TOL, rel=0.0)
    assert got["value_after_budget_mm"] == pytest.approx(
        ref["value_after_budget_mm"], abs=EQUIV_TOL, rel=0.0
    )
    assert got["discretization_mm"] == pytest.approx(
        ref["discretization_mm"], abs=EQUIV_TOL, rel=0.0
    )
    assert np.allclose(
        got["closest_implant_point_lps"],
        ref["closest_implant_point_lps"],
        atol=EQUIV_TOL,
        rtol=0.0,
    )


def _assert_aug_equiv(got_mask, got_info: dict, ref_mask: np.ndarray, ref_info: dict) -> None:
    assert got_info["voxel_count"] == ref_info["voxel_count"]
    assert got_info["target_removes_existing_bone_voxels"] == ref_info[
        "target_removes_existing_bone_voxels"
    ]
    assert got_info["voxel_volume_mm3"] == pytest.approx(
        ref_info["voxel_volume_mm3"], abs=EQUIV_TOL, rel=0.0
    )
    assert got_info["planned_volume_mm3"] == pytest.approx(
        ref_info["planned_volume_mm3"], abs=EQUIV_TOL, rel=0.0
    )
    assert got_info["planned_volume_cm3"] == pytest.approx(
        ref_info["planned_volume_cm3"], abs=EQUIV_TOL, rel=0.0
    )
    assert got_info["discretization_uncertainty_mm3"] == pytest.approx(
        ref_info["discretization_uncertainty_mm3"], abs=EQUIV_TOL, rel=0.0
    )
    got_dense = np.asarray(got_mask, dtype=bool)
    assert got_dense.shape == ref_mask.shape
    assert np.array_equal(got_dense, ref_mask)


def _extract_masks(vol: Volume) -> dict:
    bone = vol.data > 800
    canal = ((vol.data > 150) & (vol.data < 450)) & ~bone
    lab, n = ndimage.label(canal)
    if n > 1:
        sizes = ndimage.sum(canal, lab, range(1, n + 1))
        canal = lab == (1 + int(np.argmax(sizes)))
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    graft_bool = P.graft_region_fn(x, y, z)
    half_roi = y >= 0.0
    tight_graft_roi = (np.abs(x) <= 4.2) & (np.abs(y) <= 4.5) & (z >= P.KNEE_Z - 0.6) & (z <= P.CREST_Z + 0.6)
    return {
        "bone": bone,
        "canal": canal,
        "graft_bool": graft_bool,
        "target_bool": bone | graft_bool,
        "half_roi": half_roi,
        "tight_graft_roi": tight_graft_roi,
    }


def _mark_lps_point(mask: np.ndarray, vol: Volume, lps: tuple[float, float, float], radius_vox: int = 0) -> None:
    ijk = np.round(vol.lps_to_index([lps])[0]).astype(int)
    nk, nj, ni = mask.shape
    k0 = max(0, ijk[2] - radius_vox)
    k1 = min(nk, ijk[2] + radius_vox + 1)
    j0 = max(0, ijk[1] - radius_vox)
    j1 = min(nj, ijk[1] + radius_vox + 1)
    i0 = max(0, ijk[0] - radius_vox)
    i1 = min(ni, ijk[0] + radius_vox + 1)
    assert k1 > k0 and j1 > j0 and i1 > i0
    mask[k0:k1, j0:j1, i0:i1] = True


# ---------------------------------------------------------------------------
# Fixtures (small synthetic phantoms)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def std_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("roi_std")
    P.write_phantom(d)
    return d


@pytest.fixture(scope="module")
def std_vol(std_dir) -> Volume:
    return load_series(std_dir)


@pytest.fixture(scope="module")
def std_masks(std_vol: Volume) -> dict:
    return _extract_masks(std_vol)


@pytest.fixture(scope="module")
def std_ref_occ(std_vol: Volume) -> np.ndarray:
    return _reference_occupancy_full_volume(P.graft_region_fn, std_vol, supersample=5)


@pytest.fixture(scope="module")
def flipped_vol(tmp_path_factory) -> Volume:
    d = tmp_path_factory.mktemp("roi_flipped")
    P.write_phantom(d, row_dir=(-1, 0, 0), col_dir=(0, 1, 0))
    return load_series(d)


@pytest.fixture(scope="module")
def flipped_masks(flipped_vol: Volume) -> dict:
    return _extract_masks(flipped_vol)


# ---------------------------------------------------------------------------
# 1. Exact numerical equivalence (±1e-6) between ROI-cropped and full-volume
# ---------------------------------------------------------------------------
def test_equivalence_clearance_standard_collision_and_near_contact(
    std_vol: Volume, std_masks: dict
):
    canal_lm = LabelMap.from_volume(std_masks["canal"], std_vol)

    # Standard safe clearance
    imp_std = Implant(**P.IMPLANT)
    got_std = clearance_to_structure(
        imp_std, canal_lm, std_vol, error_budget_mm=1.0, structure_name="mandibular_canal"
    )
    ref_std = _reference_clearance(
        imp_std, std_masks["canal"], std_vol, error_budget_mm=1.0, structure_name="mandibular_canal"
    )
    _assert_clearance_equiv(got_std, ref_std)

    # Direct surface collision
    imp_deep = Implant(entry_lps=(0.0, 0.0, -21.0), apex_lps=(0.0, 0.0, -37.0), diameter_mm=4.0)
    got_deep = clearance_to_structure(
        imp_deep, canal_lm, std_vol, error_budget_mm=1.0, structure_name="canal"
    )
    ref_deep = _reference_clearance(
        imp_deep, std_masks["canal"], std_vol, error_budget_mm=1.0, structure_name="canal"
    )
    _assert_clearance_equiv(got_deep, ref_deep)
    assert got_deep["collision"] is True and got_deep["value_mm"] == 0.0

    # Small structure wholly inside implant cylinder
    inner = np.zeros_like(std_masks["canal"])
    _mark_lps_point(inner, std_vol, (0.0, 0.0, -26.0), radius_vox=1)
    inner_lm = LabelMap.from_volume(inner, std_vol)
    got_inner = clearance_to_structure(
        imp_std, inner_lm, std_vol, error_budget_mm=1.0, structure_name="inner"
    )
    ref_inner = _reference_clearance(
        imp_std, inner, std_vol, error_budget_mm=1.0, structure_name="inner"
    )
    _assert_clearance_equiv(got_inner, ref_inner)
    assert got_inner["collision"] is True and got_inner["interior_overlap"] is True

    # Near contact (< half voxel)
    imp_near = Implant(entry_lps=(0.0, 0.0, -21.0), apex_lps=(0.0, 0.0, -35.6), diameter_mm=4.0)
    got_near = clearance_to_structure(
        imp_near, canal_lm, std_vol, error_budget_mm=1.0, structure_name="canal"
    )
    ref_near = _reference_clearance(
        imp_near, std_masks["canal"], std_vol, error_budget_mm=1.0, structure_name="canal"
    )
    _assert_clearance_equiv(got_near, ref_near)


@pytest.mark.parametrize(
    "target_lps,radius_vox",
    [
        ((16.0, 16.0, -42.0), 1),    # far diagonal corner (~25 mm from implant)
        ((-17.0, -17.0, -17.0), 0),  # single isolated voxel at opposite corner
        ((17.0, 0.0, -26.0), 0),     # far along +x only (15 mm lateral from surface)
    ],
)
def test_equivalence_clearance_far_structure_expands_safely(
    std_vol: Volume, target_lps: tuple[float, float, float], radius_vox: int
):
    """When no structure voxel lies inside the initial tight ROI around the implant,
    ROI crop must expand safely and NEVER return false-safe, 0.0, or truncated distance.
    """
    imp = Implant(**P.IMPLANT)
    far_mask = np.zeros(std_vol.data.shape, dtype=bool)
    _mark_lps_point(far_mask, std_vol, target_lps, radius_vox=radius_vox)
    far_lm = LabelMap.from_volume(far_mask, std_vol)

    got = clearance_to_structure(
        imp, far_lm, std_vol, error_budget_mm=1.0, structure_name="far_struct"
    )
    ref = _reference_clearance(
        imp, far_mask, std_vol, error_budget_mm=1.0, structure_name="far_struct"
    )
    assert got["collision"] is False
    assert got["value_mm"] > 10.0
    _assert_clearance_equiv(got, ref)


@pytest.mark.parametrize(
    "corner_lps,face_lps",
    [
        # Diagonal corner voxel (~7.2 mm from cylinder) inside a tight pad,
        # while closer voxel (~5.5 mm below apex) lies beyond a 5 mm face pad.
        ((6.5, 6.5, -21.0), (0.0, 0.0, -36.5)),
        # Larger scale (~13.5 mm corner vs ~9.0 mm below apex)
        ((11.0, 11.0, -21.0), (0.0, 0.0, -40.0)),
    ],
)
def test_equivalence_clearance_corner_vs_face_roi_wall_trap(
    std_vol: Volume,
    corner_lps: tuple[float, float, float],
    face_lps: tuple[float, float, float],
):
    """Ensure EDT ROI checks wall distance vs computed EDT so a distant voxel inside
    the ROI corner never masks a closer voxel just outside a face of the initial ROI.
    """
    imp = Implant(**P.IMPLANT)
    mask = np.zeros(std_vol.data.shape, dtype=bool)
    _mark_lps_point(mask, std_vol, corner_lps, radius_vox=0)
    _mark_lps_point(mask, std_vol, face_lps, radius_vox=0)
    lm = LabelMap.from_volume(mask, std_vol)

    got = clearance_to_structure(
        imp, lm, std_vol, error_budget_mm=1.0, structure_name="wall_trap"
    )
    ref = _reference_clearance(
        imp, mask, std_vol, error_budget_mm=1.0, structure_name="wall_trap"
    )
    _assert_clearance_equiv(got, ref)


def test_equivalence_rasterize_occupancy_and_planned_augmentation(
    std_vol: Volume, std_masks: dict, std_ref_occ: np.ndarray
):
    occ = rasterize_occupancy(P.graft_region_fn, std_vol, P.GRAFT_BBOX, supersample=5)
    assert float(occ.sum(dtype=np.float64)) == pytest.approx(
        float(std_ref_occ.sum(dtype=np.float64)), abs=EQUIV_TOL, rel=0.0
    )
    occ_dense = np.asarray(occ, dtype=np.float32)
    assert occ_dense.shape == std_vol.data.shape
    assert np.allclose(occ_dense, std_ref_occ, atol=EQUIV_TOL, rtol=0.0)

    bone = std_masks["bone"]
    bone_lm = LabelMap.from_volume(bone, std_vol)
    target_lm = LabelMap.from_volume(std_masks["target_bool"], std_vol)
    half_roi_lm = LabelMap.from_volume(std_masks["half_roi"], std_vol)
    tight_roi_lm = LabelMap.from_volume(std_masks["tight_graft_roi"], std_vol)
    target_occ = np.maximum(bone.astype(np.float32), occ_dense)

    # 1. Bool LabelMap target, roi=None
    got_m, got_i = planned_augmentation(target_lm, bone_lm, std_vol)
    ref_m, ref_i = _reference_planned_augmentation(std_masks["target_bool"], bone, std_vol)
    _assert_aug_equiv(got_m, got_i, ref_m, ref_i)

    # 2. Bool LabelMap target with half-ROI
    got_m, got_i = planned_augmentation(target_lm, bone_lm, std_vol, roi=half_roi_lm)
    ref_m, ref_i = _reference_planned_augmentation(
        std_masks["target_bool"], bone, std_vol, roi_mask=std_masks["half_roi"]
    )
    _assert_aug_equiv(got_m, got_i, ref_m, ref_i)

    # 3. Bool LabelMap target with tight graft ROI touching bone (checks 1-voxel dilation halo)
    got_m, got_i = planned_augmentation(target_lm, bone_lm, std_vol, roi=tight_roi_lm)
    ref_m, ref_i = _reference_planned_augmentation(
        std_masks["target_bool"], bone, std_vol, roi_mask=std_masks["tight_graft_roi"]
    )
    _assert_aug_equiv(got_m, got_i, ref_m, ref_i)

    # 4. Float occupancy array + explicit target_affine, roi=None and roi=half_roi_lm
    got_m, got_i = planned_augmentation(
        target_occ, bone_lm, std_vol, target_affine=std_vol.affine.copy()
    )
    ref_m, ref_i = _reference_planned_augmentation(target_occ, bone, std_vol)
    _assert_aug_equiv(got_m, got_i, ref_m, ref_i)

    got_m, got_i = planned_augmentation(
        target_occ, bone_lm, std_vol, roi=half_roi_lm, target_affine=std_vol.affine.copy()
    )
    ref_m, ref_i = _reference_planned_augmentation(
        target_occ, bone, std_vol, roi_mask=std_masks["half_roi"]
    )
    _assert_aug_equiv(got_m, got_i, ref_m, ref_i)

    # 5. Direct cropped occupancy from rasterize_occupancy with tight ROI
    got_m, got_i = planned_augmentation(occ, bone_lm, std_vol, roi=tight_roi_lm)
    ref_m, ref_i = _reference_planned_augmentation(
        std_ref_occ, bone, std_vol, roi_mask=std_masks["tight_graft_roi"]
    )
    _assert_aug_equiv(got_m, got_i, ref_m, ref_i)

    # 6. Case where target removes existing bone inside ROI
    eroded_target_lm = LabelMap.from_volume(bone & std_masks["half_roi"], std_vol)
    got_m, got_i = planned_augmentation(eroded_target_lm, bone_lm, std_vol, roi=tight_roi_lm)
    ref_m, ref_i = _reference_planned_augmentation(
        bone & std_masks["half_roi"], bone, std_vol, roi_mask=std_masks["tight_graft_roi"]
    )
    assert got_i["target_removes_existing_bone_voxels"] > 0
    _assert_aug_equiv(got_m, got_i, ref_m, ref_i)

    # 7. Zero augmentation case
    got_m, got_i = planned_augmentation(bone_lm, bone_lm, std_vol)
    ref_m, ref_i = _reference_planned_augmentation(bone, bone, std_vol)
    assert got_i["voxel_count"] == 0 and got_i["planned_volume_mm3"] == 0.0
    _assert_aug_equiv(got_m, got_i, ref_m, ref_i)


def test_equivalence_flipped_acquisition_matches_full_volume(
    flipped_vol: Volume, flipped_masks: dict
):
    imp = Implant(**P.IMPLANT)
    canal_lm = LabelMap.from_volume(flipped_masks["canal"], flipped_vol)
    bone_lm = LabelMap.from_volume(flipped_masks["bone"], flipped_vol)
    target_lm = LabelMap.from_volume(flipped_masks["target_bool"], flipped_vol)
    tight_roi_lm = LabelMap.from_volume(flipped_masks["tight_graft_roi"], flipped_vol)

    # Clearance (standard + far structure)
    got_clr = clearance_to_structure(
        imp, canal_lm, flipped_vol, error_budget_mm=1.0, structure_name="canal"
    )
    ref_clr = _reference_clearance(
        imp, flipped_masks["canal"], flipped_vol, error_budget_mm=1.0, structure_name="canal"
    )
    _assert_clearance_equiv(got_clr, ref_clr)

    far_mask = np.zeros(flipped_vol.data.shape, dtype=bool)
    _mark_lps_point(far_mask, flipped_vol, (16.0, -16.0, -42.0), radius_vox=1)
    got_far = clearance_to_structure(
        imp, LabelMap.from_volume(far_mask, flipped_vol), flipped_vol,
        error_budget_mm=1.0, structure_name="far",
    )
    ref_far = _reference_clearance(
        imp, far_mask, flipped_vol, error_budget_mm=1.0, structure_name="far"
    )
    _assert_clearance_equiv(got_far, ref_far)

    # Occupancy + planned augmentation
    ref_occ = _reference_occupancy_full_volume(P.graft_region_fn, flipped_vol, supersample=5)
    occ = rasterize_occupancy(P.graft_region_fn, flipped_vol, P.GRAFT_BBOX, supersample=5)
    assert float(occ.sum(dtype=np.float64)) == pytest.approx(
        float(ref_occ.sum(dtype=np.float64)), abs=EQUIV_TOL, rel=0.0
    )
    assert np.allclose(np.asarray(occ, dtype=np.float32), ref_occ, atol=EQUIV_TOL, rtol=0.0)

    got_m, got_i = planned_augmentation(target_lm, bone_lm, flipped_vol, roi=tight_roi_lm)
    ref_m, ref_i = _reference_planned_augmentation(
        flipped_masks["target_bool"],
        flipped_masks["bone"],
        flipped_vol,
        roi_mask=flipped_masks["tight_graft_roi"],
    )
    _assert_aug_equiv(got_m, got_i, ref_m, ref_i)

    got_m2, got_i2 = planned_augmentation(occ, bone_lm, flipped_vol, roi=tight_roi_lm)
    ref_m2, ref_i2 = _reference_planned_augmentation(
        ref_occ,
        flipped_masks["bone"],
        flipped_vol,
        roi_mask=flipped_masks["tight_graft_roi"],
    )
    _assert_aug_equiv(got_m2, got_i2, ref_m2, ref_i2)


def test_equivalence_rotated_grid_matches_full_volume():
    """Verify ROI bbox projection on an oblique (25-deg Z-rotated) right-handed grid."""
    th = np.deg2rad(25.0)
    rot = np.array(
        [
            [np.cos(th), -np.sin(th), 0.0],
            [np.sin(th), np.cos(th), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    spacing = (0.4, 0.4, 0.45)
    shape = (50, 80, 80)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot @ np.diag(spacing)
    affine[:3, 3] = rot @ np.array([-16.0, -16.0, -39.25])

    vol = Volume(
        data=np.broadcast_to(np.float32(0.0), shape),
        affine=affine,
        spacing=spacing,
        series_uid="SYNTH-ROT-25",
    )
    x, y, z = P.voxel_world(vol.affine, shape)
    bone = P.bone_fn(x, y, z)
    canal = P.canal_fn(x, y, z) & bone
    tight_roi = (
        (np.abs(x) <= 4.2) & (np.abs(y) <= 4.5) & (z >= P.KNEE_Z - 0.6) & (z <= P.CREST_Z + 0.6)
    )

    imp = Implant(**P.IMPLANT)
    got_clr = clearance_to_structure(
        imp, LabelMap.from_volume(canal, vol), vol, error_budget_mm=1.0, structure_name="canal"
    )
    ref_clr = _reference_clearance(
        imp, canal, vol, error_budget_mm=1.0, structure_name="canal"
    )
    _assert_clearance_equiv(got_clr, ref_clr)

    ref_occ = _reference_occupancy_full_volume(P.graft_region_fn, vol, supersample=3)
    occ = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=3)
    assert float(occ.sum(dtype=np.float64)) == pytest.approx(
        float(ref_occ.sum(dtype=np.float64)), abs=EQUIV_TOL, rel=0.0
    )
    assert np.allclose(np.asarray(occ, dtype=np.float32), ref_occ, atol=EQUIV_TOL, rtol=0.0)

    got_m, got_i = planned_augmentation(
        occ, LabelMap.from_volume(bone, vol), vol, roi=LabelMap.from_volume(tight_roi, vol)
    )
    ref_m, ref_i = _reference_planned_augmentation(ref_occ, bone, vol, roi_mask=tight_roi)
    _assert_aug_equiv(got_m, got_i, ref_m, ref_i)


# ---------------------------------------------------------------------------
# 2. 600x600x600 memory benchmark via tracemalloc (< 100 MiB peak allocation)
# ---------------------------------------------------------------------------
def _make_600_cubed_volume() -> Volume:
    shape = (600, 600, 600)
    spacing = (0.3, 0.3, 0.3)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0], affine[1, 1], affine[2, 2] = spacing
    affine[:3, 3] = [-90.0, -90.0, -90.0]
    return Volume(
        data=np.broadcast_to(np.float32(0.0), shape),
        affine=affine,
        spacing=spacing,
        series_uid="SYNTH-600-BENCH",
    )


def test_600_cubed_clearance_memory_budget():
    vol = _make_600_cubed_volume()
    imp = Implant(entry_lps=(0.0, 0.0, 0.0), apex_lps=(0.0, 0.0, -10.0), diameter_mm=4.0)

    # Build sparse canal at z=-16.0 (radius 1.25 mm -> analytic clearance = 4.75 mm)
    struct_arr = np.zeros(vol.data.shape, dtype=bool)
    lo = np.floor(vol.lps_to_index([[-2.0, -10.0, -18.0]])[0]).astype(int)
    hi = np.ceil(vol.lps_to_index([[2.0, 10.0, -14.0]])[0]).astype(int) + 1
    kk, jj, ii = np.meshgrid(
        np.arange(lo[2], hi[2]), np.arange(lo[1], hi[1]), np.arange(lo[0], hi[0]), indexing="ij"
    )
    pts = vol.index_to_lps(np.c_[ii.ravel(), jj.ravel(), kk.ravel()])
    canal_hit = (pts[:, 0] ** 2 + (pts[:, 2] + 16.0) ** 2 <= 1.25 ** 2).reshape(kk.shape)
    struct_arr[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] = canal_hit
    struct_lm = LabelMap(struct_arr, vol.affine)

    gc.collect()
    tracemalloc.start()
    try:
        clr = clearance_to_structure(
            imp, struct_lm, vol, error_budget_mm=1.0, structure_name="canal"
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        del struct_lm, struct_arr
        gc.collect()

    assert peak_bytes < PEAK_MEM_LIMIT_BYTES, (
        f"clearance_to_structure peak memory {peak_bytes / (1024 * 1024):.1f} MiB "
        f"exceeded {PEAK_MEM_LIMIT_BYTES / (1024 * 1024):.0f} MiB limit"
    )
    assert clr["collision"] is False
    assert clr["value_mm"] == pytest.approx(4.75, abs=0.45)


def test_600_cubed_occupancy_and_planned_augmentation_memory_budget():
    vol = _make_600_cubed_volume()
    bbox_lps = ((-3.5, -4.0, -6.0), (3.5, 4.0, 0.0))  # 7 x 8 x 6 mm = 336 mm^3

    def graft_fn(x, y, z):
        return (np.abs(x) <= 3.5) & (np.abs(y) <= 4.0) & (z >= -6.0) & (z <= 0.0)

    # 1. rasterize_occupancy must NOT allocate full-volume float32 (~824 MiB)
    gc.collect()
    tracemalloc.start()
    try:
        occ = rasterize_occupancy(graft_fn, vol, bbox_lps, supersample=5)
        _, peak_occ_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_occ_bytes < PEAK_MEM_LIMIT_BYTES, (
        f"rasterize_occupancy peak memory {peak_occ_bytes / (1024 * 1024):.1f} MiB "
        f"exceeded {PEAK_MEM_LIMIT_BYTES / (1024 * 1024):.0f} MiB limit"
    )
    vv = 0.3 * 0.3 * 0.3
    assert float(occ.sum()) * vv == pytest.approx(336.0, rel=0.05)

    # 2. planned_augmentation(occ, current_bone_lm, vol, roi=roi_lm) must NOT allocate
    #    full-volume float32/float64/bool arrays
    bone_arr = np.zeros(vol.data.shape, dtype=bool)
    b_lo = np.floor(vol.lps_to_index([[-2.5, -10.5, -15.5]])[0]).astype(int)
    b_hi = np.ceil(vol.lps_to_index([[2.5, 10.5, 0.5]])[0]).astype(int) + 1
    bkk, bjj, bii = np.meshgrid(
        np.arange(b_lo[2], b_hi[2]),
        np.arange(b_lo[1], b_hi[1]),
        np.arange(b_lo[0], b_hi[0]),
        indexing="ij",
    )
    bpts = vol.index_to_lps(np.c_[bii.ravel(), bjj.ravel(), bkk.ravel()])
    bone_hit = (
        (np.abs(bpts[:, 0]) <= 2.0)
        & (np.abs(bpts[:, 1]) <= 10.0)
        & (bpts[:, 2] >= -15.0)
        & (bpts[:, 2] <= 0.0)
    ).reshape(bkk.shape)
    bone_arr[b_lo[2]:b_hi[2], b_lo[1]:b_hi[1], b_lo[0]:b_hi[0]] = bone_hit
    bone_lm = LabelMap(bone_arr, vol.affine)

    roi_arr = np.zeros(vol.data.shape, dtype=bool)
    r_lo = np.floor(vol.lps_to_index([[-4.5, -5.0, -7.0]])[0]).astype(int)
    r_hi = np.ceil(vol.lps_to_index([[4.5, 5.0, 1.0]])[0]).astype(int) + 1
    roi_arr[r_lo[2]:r_hi[2], r_lo[1]:r_hi[1], r_lo[0]:r_hi[0]] = True
    roi_lm = LabelMap(roi_arr, vol.affine)

    # Expected augmentation volume outside bone |x| <= 2.0 is ~2 * 1.5 * 8 * 6 = 144 mm^3
    gc.collect()
    tracemalloc.start()
    try:
        aug_mask, aug_info = planned_augmentation(occ, bone_lm, vol, roi=roi_lm)
        _, peak_aug_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_aug_bytes < PEAK_MEM_LIMIT_BYTES, (
        f"planned_augmentation(occ) peak memory {peak_aug_bytes / (1024 * 1024):.1f} MiB "
        f"exceeded {PEAK_MEM_LIMIT_BYTES / (1024 * 1024):.0f} MiB limit"
    )
    assert aug_info["voxel_count"] > 0
    assert aug_info["planned_volume_mm3"] == pytest.approx(144.0, rel=0.10)
    del aug_mask, occ

    # 3. planned_augmentation(target_lm, bone_lm, vol, roi=roi_lm) with bool LabelMap target
    target_arr = bone_arr.copy()
    g_lo = np.floor(vol.lps_to_index([[-3.5, -4.0, -6.0]])[0]).astype(int)
    g_hi = np.ceil(vol.lps_to_index([[3.5, 4.0, 0.0]])[0]).astype(int) + 1
    target_arr[g_lo[2]:g_hi[2], g_lo[1]:g_hi[1], g_lo[0]:g_hi[0]] = True
    target_lm = LabelMap(target_arr, vol.affine)

    gc.collect()
    tracemalloc.start()
    try:
        aug_mask_lm, aug_info_lm = planned_augmentation(target_lm, bone_lm, vol, roi=roi_lm)
        _, peak_aug_lm_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        del target_lm, target_arr, roi_lm, roi_arr, bone_lm, bone_arr
        gc.collect()

    assert peak_aug_lm_bytes < PEAK_MEM_LIMIT_BYTES, (
        f"planned_augmentation(LabelMap) peak memory {peak_aug_lm_bytes / (1024 * 1024):.1f} MiB "
        f"exceeded {PEAK_MEM_LIMIT_BYTES / (1024 * 1024):.0f} MiB limit"
    )
    assert aug_info_lm["voxel_count"] > 0
    assert aug_info_lm["target_removes_existing_bone_voxels"] == 0
    del aug_mask_lm


# ---------------------------------------------------------------------------
# 3. Bare np.ndarray without affine MUST raise GeometryError (0 DeprecationWarning)
# ---------------------------------------------------------------------------
def test_bare_ndarray_raises_geometry_error_clearance(std_vol: Volume, std_masks: dict):
    imp = Implant(**P.IMPLANT)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with pytest.raises(GeometryError):
            clearance_to_structure(
                imp,
                std_masks["canal"],
                std_vol,
                error_budget_mm=1.0,
                structure_name="canal",
            )
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 0


def test_bare_ndarray_raises_geometry_error_width_profile(std_vol: Volume, std_masks: dict):
    imp = Implant(**P.IMPLANT)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with pytest.raises(GeometryError):
            width_profile(
                std_masks["bone"],
                std_vol,
                imp,
                bl_dir_lps=(1, 0, 0),
                depths_mm=[0, 3],
            )
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 0


def test_bare_ndarray_raises_geometry_error_planned_augmentation(
    std_vol: Volume, std_masks: dict, std_ref_occ: np.ndarray
):
    bone_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    target_lm = LabelMap.from_volume(std_masks["target_bool"], std_vol)
    target_occ = np.maximum(std_masks["bone"].astype(np.float32), std_ref_occ)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with pytest.raises(GeometryError):
            planned_augmentation(std_masks["target_bool"], bone_lm, std_vol)
        with pytest.raises(GeometryError):
            planned_augmentation(target_occ, bone_lm, std_vol)
        with pytest.raises(GeometryError):
            planned_augmentation(target_lm, std_masks["bone"], std_vol)
        with pytest.raises(GeometryError):
            planned_augmentation(target_lm, bone_lm, std_vol, roi=std_masks["half_roi"])
        with pytest.raises(GeometryError):
            planned_augmentation(
                target_occ,
                bone_lm,
                std_vol,
                roi=std_masks["half_roi"],
                target_affine=std_vol.affine,
            )
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 0


def test_cropped_occupancy_mismatched_affine_rejected(
    std_vol: Volume, std_masks: dict, flipped_vol: Volume
):
    """Cropped occupancy from flipped_vol (same shape, different affine) must be rejected on std_vol."""
    assert flipped_vol.data.shape == std_vol.data.shape
    occ_flipped = rasterize_occupancy(P.graft_region_fn, flipped_vol, P.GRAFT_BBOX, supersample=3)
    bone_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    tight_roi_lm = LabelMap.from_volume(std_masks["tight_graft_roi"], std_vol)

    with pytest.raises(GeometryError):
        planned_augmentation(occ_flipped, bone_lm, std_vol, roi=tight_roi_lm)

    occ_std = rasterize_occupancy(P.graft_region_fn, std_vol, P.GRAFT_BBOX, supersample=3)
    bad_aff = std_vol.affine.copy()
    bad_aff[0, 3] += 1.0
    with pytest.raises(GeometryError):
        planned_augmentation(occ_std, bone_lm, std_vol, roi=tight_roi_lm, target_affine=bad_aff)


def test_explicit_affines_labelmap_and_occupancy_emit_zero_deprecation_warnings(
    std_dir, std_vol: Volume, std_masks: dict, std_ref_occ: np.ndarray
):
    imp = Implant(**P.IMPLANT)
    canal_lm = LabelMap.from_volume(std_masks["canal"], std_vol)
    bone_lm = LabelMap.from_volume(std_masks["bone"], std_vol)
    target_lm = LabelMap.from_volume(std_masks["target_bool"], std_vol)
    roi_lm = LabelMap.from_volume(std_masks["half_roi"], std_vol)
    target_occ = np.maximum(std_masks["bone"].astype(np.float32), std_ref_occ)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)

        c1 = clearance_to_structure(
            imp, canal_lm, std_vol, error_budget_mm=1.0, structure_name="canal"
        )
        c2 = clearance_to_structure(
            imp,
            std_masks["canal"],
            std_vol,
            error_budget_mm=1.0,
            structure_name="canal",
            mask_affine=std_vol.affine,
        )
        assert c1["value_mm"] == pytest.approx(c2["value_mm"], abs=EQUIV_TOL)

        p1 = width_profile(bone_lm, std_vol, imp, bl_dir_lps=(1, 0, 0), depths_mm=[0, 3])
        p2 = width_profile(
            std_masks["bone"],
            std_vol,
            imp,
            bl_dir_lps=(1, 0, 0),
            depths_mm=[0, 3],
            mask_affine=std_vol.affine,
        )
        assert [r["width_mm"] for r in p1] == [r["width_mm"] for r in p2]

        occ = rasterize_occupancy(P.graft_region_fn, std_vol, P.GRAFT_BBOX, supersample=5)
        _, a1 = planned_augmentation(target_lm, bone_lm, std_vol, roi=roi_lm)
        _, a2 = planned_augmentation(
            target_occ,
            std_masks["bone"],
            std_vol,
            roi=std_masks["half_roi"],
            target_affine=std_vol.affine,
            current_affine=std_vol.affine,
            roi_affine=std_vol.affine,
        )
        _, a3 = planned_augmentation(occ, bone_lm, std_vol, roi=roi_lm)
        assert a1["voxel_count"] > 0
        assert a2["planned_volume_mm3"] == pytest.approx(P.GT_AUG_MM3 / 2.0, rel=0.08)
        assert a3["planned_volume_mm3"] == pytest.approx(a2["planned_volume_mm3"], abs=EQUIV_TOL)

        res = run_case(std_dir, **CFG)
        assert res["case_id"] == "IVN-SYNTH-001"

    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 0, [str(w.message) for w in dep]
