"""A4-02 memory budget (400^3 CBCT), <=1e-9 exact equivalence, and fail-closed tests.

Verifies across every geometry core & batch function in ``ivn.geom``:
1. On a 400x400x400 (6.4e7 voxel) volume, ``tracemalloc`` peak allocation stays
   strictly below 1/4 of a full-volume float32 array (64,000,000 B ~= 61.04 MiB).
2. Exact numerical equivalence (<= 1e-9) against independent full-volume SciPy/NumPy
   references under FOV-edge structures, empty/disjoint ROIs & bboxes, anisotropic
   spacing, oblique 3D rotated affines, wall-gap traps, and interior overlaps.
3. Fail-closed ``GeometryError`` (with zero ``DeprecationWarning``) whenever a bare
   ``np.ndarray`` without affine is passed to any public ``ivn.geom`` function.

100% SYNTHETIC — no patient data; all budgets/parameters are synthetic test values.
Python 3.9+ compatible.
"""
from __future__ import annotations

import gc
import math
import tracemalloc
import warnings

import numpy as np
import pytest
from scipy import ndimage

from ivn.geom.batch import BatchClearanceEvaluator, surface_containment_ratio
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import (
    conservative_clearance_bound_mm,
    CroppedOccupancy,
    Implant,
    _edt_3d_low_mem,
    axial_height_to_structure,
    bone_wall_profile,
    clearance_to_adjacent_roots,
    clearance_to_structure,
    implant_surface_points,
    planned_augmentation,
    rasterize_occupancy,
    width_profile,
)
from ivn.geom.grid import GeometryError, LabelMap

SHAPE_400 = (400, 400, 400)
FULL_F32_BYTES_400 = SHAPE_400[0] * SHAPE_400[1] * SHAPE_400[2] * 4  # 256,000,000 B (~244.14 MiB)
PEAK_BUDGET_BYTES_400 = FULL_F32_BYTES_400 // 4                      #  64,000,000 B (~61.04 MiB)
EXACT_TOL = 1e-9


# ---------------------------------------------------------------------------
# Helpers: synthetic volumes & independent full-volume references
# ---------------------------------------------------------------------------
def _euler_rot(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def _make_volume(
    shape: tuple[int, int, int],
    spacing: tuple[float, float, float] = (0.3, 0.3, 0.3),
    rot: np.ndarray | None = None,
    origin_local: tuple[float, float, float] | None = None,
    series_uid: str = "SYNTH-MEM-400",
) -> Volume:
    sx, sy, sz = spacing
    r = np.eye(3, dtype=np.float64) if rot is None else np.asarray(rot, dtype=np.float64)
    if origin_local is None:
        nk, nj, ni = shape
        origin_local = (-0.5 * (ni - 1) * sx, -0.5 * (nj - 1) * sy, -0.5 * (nk - 1) * sz)
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = r @ np.diag([sx, sy, sz])
    aff[:3, 3] = r @ np.array(origin_local, dtype=np.float64)
    return Volume(
        data=np.broadcast_to(np.float32(0.0), shape),
        affine=aff,
        spacing=spacing,
        series_uid=series_uid,
    )


def _measure_peak(fn):
    gc.collect()
    tracemalloc.start()
    try:
        res = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return res, peak_bytes


def _assert_under_budget(label: str, peak_bytes: int) -> None:
    assert peak_bytes < PEAK_BUDGET_BYTES_400, (
        f"{label}: tracemalloc peak {peak_bytes / (1024 * 1024):.2f} MiB "
        f"({peak_bytes:,} B) >= 1/4 of 400^3 float32 budget "
        f"{PEAK_BUDGET_BYTES_400 / (1024 * 1024):.2f} MiB ({PEAK_BUDGET_BYTES_400:,} B)"
    )


def _reference_full_clearance(
    imp: Implant,
    struct_mask: np.ndarray,
    vol: Volume,
    *,
    error_budget_mm: float,
    structure_name: str,
) -> dict:
    """Independent full-volume SciPy EDT reference (for medium volumes only)."""
    sx, sy, sz = vol.spacing
    dist = ndimage.distance_transform_edt(~struct_mask, sampling=(sz, sy, sx))
    pts = implant_surface_points(imp)
    ijk = vol.lps_to_index(pts)
    nk, nj, ni = vol.data.shape
    shape = np.array([ni, nj, nk])
    if np.any(ijk < 0) or np.any(ijk > shape - 1):
        raise GeometryError("Implant outside FOV")
    d = ndimage.map_coordinates(dist, ijk[:, ::-1].T, order=1)
    surface_hit = bool(
        ndimage.map_coordinates(struct_mask.astype(np.uint8), ijk[:, ::-1].T, order=0).any()
    )
    kk, jj, ii = np.nonzero(struct_mask)
    if kk.size == 0:
        interior_hit = False
    else:
        s_pts = vol.index_to_lps(np.c_[ii, jj, kk])
        e = np.array(imp.entry_lps, dtype=np.float64)
        ax = imp.axis
        t = (s_pts - e) @ ax
        radial = np.linalg.norm((s_pts - e) - np.outer(t, ax), axis=1)
        interior_hit = bool(
            np.any((t >= 0.0) & (t <= imp.length_mm) & (radial <= imp.diameter_mm / 2.0))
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
        "error_budget_mm": error_budget_mm,
        "value_after_budget_mm": round(measured - error_budget_mm, 3),
        "discretization_mm": round(half_voxel, 3),
        "closest_implant_point_lps": [round(float(x), 3) for x in pts[k]],
    }


def _reference_full_planned_aug(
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
    mm3 = float(frac.sum(dtype=np.float64)) * vv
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


def _assert_clearance_exact(got: dict, ref: dict, label: str = "") -> None:
    prefix = f"{label}: " if label else ""
    assert got["type"] == ref["type"], prefix
    assert got["collision"] is ref["collision"], prefix
    assert got["interior_overlap"] is ref["interior_overlap"], prefix
    assert got["contact_within_discretization"] is ref["contact_within_discretization"], prefix
    assert got["value_mm"] == pytest.approx(ref["value_mm"], abs=EXACT_TOL, rel=0.0), prefix
    assert got["value_after_budget_mm"] == pytest.approx(
        ref["value_after_budget_mm"], abs=EXACT_TOL, rel=0.0
    ), prefix
    assert got["discretization_mm"] == pytest.approx(
        ref["discretization_mm"], abs=EXACT_TOL, rel=0.0
    ), prefix
    assert np.allclose(
        got["closest_implant_point_lps"],
        ref["closest_implant_point_lps"],
        atol=EXACT_TOL,
        rtol=0.0,
    ), prefix


# ---------------------------------------------------------------------------
# 1. 400x400x400 (6.4e7 voxel) tracemalloc memory budget (< 1/4 full float32)
# ---------------------------------------------------------------------------
def test_400_cubed_rasterize_occupancy_and_planned_augmentation_budget():
    """rasterize_occupancy, union_with, and planned_augmentation (all modes) stay << 1/4 full f32."""
    vol = _make_volume(SHAPE_400, spacing=(0.3, 0.3, 0.3), series_uid="SYNTH-400-AUG")
    bbox_lps = ((-3.5, -4.0, -6.0), (3.5, 4.0, 0.0))

    def graft_fn(x, y, z):
        return (np.abs(x) <= 3.5) & (np.abs(y) <= 4.0) & (z >= -6.0) & (z <= 0.0)

    occ, peak_occ = _measure_peak(
        lambda: rasterize_occupancy(graft_fn, vol, bbox_lps, supersample=5)
    )
    _assert_under_budget("rasterize_occupancy", peak_occ)
    assert isinstance(occ, CroppedOccupancy)
    assert float(occ.sum(dtype=np.float64)) * (0.3 ** 3) == pytest.approx(336.0, rel=0.05)

    bone_arr = np.zeros(SHAPE_400, dtype=bool)
    bone_arr[150:201, 166:235, 193:208] = True
    bone_lm = LabelMap(bone_arr, vol.affine)

    roi_arr = np.zeros(SHAPE_400, dtype=bool)
    roi_arr[175:205, 180:220, 182:218] = True
    roi_lm = LabelMap(roi_arr, vol.affine)

    try:
        # CroppedOccupancy.union_with + sum
        occ_u, peak_u = _measure_peak(lambda: occ.union_with(bone_lm))
        _assert_under_budget("CroppedOccupancy.union_with", peak_u)
        _, peak_sum = _measure_peak(lambda: occ_u.sum(dtype=np.float64))
        _assert_under_budget("CroppedOccupancy.sum", peak_sum)

        # planned_augmentation(CroppedOccupancy, roi=None & roi=roi_lm)
        (m1, i1), peak_p1 = _measure_peak(lambda: planned_augmentation(occ, bone_lm, vol))
        _assert_under_budget("planned_augmentation(occ, roi=None)", peak_p1)
        assert i1["voxel_count"] > 0
        del m1

        (m2, i2), peak_p2 = _measure_peak(lambda: planned_augmentation(occ_u, bone_lm, vol))
        _assert_under_budget("planned_augmentation(occ_union, roi=None)", peak_p2)
        assert i2["voxel_count"] == i1["voxel_count"]
        assert i2["target_removes_existing_bone_voxels"] == 0
        del m2

        (m3, i3), peak_p3 = _measure_peak(
            lambda: planned_augmentation(occ, bone_lm, vol, roi=roi_lm)
        )
        _assert_under_budget("planned_augmentation(occ, roi=roi_lm)", peak_p3)
        assert i3["voxel_count"] > 0
        del m3, occ_u

        # planned_augmentation(LabelMap bool, roi=None & roi=roi_lm)
        target_arr = bone_arr.copy()
        target_arr[180:201, 186:215, 188:213] = True
        target_lm = LabelMap(target_arr, vol.affine)
        try:
            (m4, i4), peak_p4 = _measure_peak(
                lambda: planned_augmentation(target_lm, bone_lm, vol)
            )
            _assert_under_budget("planned_augmentation(LabelMap, roi=None)", peak_p4)
            assert i4["voxel_count"] > 0 and i4["target_removes_existing_bone_voxels"] == 0
            del m4

            (m5, i5), peak_p5 = _measure_peak(
                lambda: planned_augmentation(target_lm, bone_lm, vol, roi=roi_lm)
            )
            _assert_under_budget("planned_augmentation(LabelMap, roi=roi_lm)", peak_p5)
            assert i5["voxel_count"] > 0
            del m5

            # CroppedOccupancy with a DIFFERENT base_mask (exercises overlay slab loop)
            occ_diff_base = occ.union_with(target_lm)
            (m6, i6), peak_p6 = _measure_peak(
                lambda: planned_augmentation(occ_diff_base, bone_lm, vol)
            )
            _assert_under_budget("planned_augmentation(occ_other_base, roi=None)", peak_p6)
            assert i6["voxel_count"] >= i4["voxel_count"]
            del m6, occ_diff_base
        finally:
            del target_lm, target_arr
            gc.collect()
    finally:
        del occ, roi_lm, roi_arr, bone_lm, bone_arr
        gc.collect()


def test_400_cubed_clearance_and_adjacent_roots_budget_all_regimes():
    """clearance_to_structure & clearance_to_adjacent_roots stay << 1/4 f32 across Tier-1, expand, Tier-2, FOV-edge, oblique."""
    # 1. Isotropic 400^3: near (Tier-1), wall-trap expansion (Tier-1 expand), far FOV-edge (Tier-2), near FOV-edge
    vol = _make_volume(SHAPE_400, spacing=(0.3, 0.3, 0.3), series_uid="SYNTH-400-CLR")
    imp_center = Implant(entry_lps=(0.0, 0.0, 0.0), apex_lps=(0.0, 0.0, -10.0), diameter_mm=4.0)

    struct_arr = np.zeros(SHAPE_400, dtype=bool)
    try:
        # Near canal below apex (z ~ -15..-18 -> ~5 mm clearance, Tier-1)
        struct_arr[140:150, 170:231, 195:206] = True
        canal_lm = LabelMap(struct_arr, vol.affine)
        res_near, peak_near = _measure_peak(
            lambda: clearance_to_structure(
                imp_center, canal_lm, vol, error_budget_mm=1.0, structure_name="canal"
            )
        )
        _assert_under_budget("clearance_to_structure(near)", peak_near)
        assert res_near["collision"] is False and 3.5 <= res_near["value_mm"] <= 6.5

        res_roots, peak_roots = _measure_peak(
            lambda: clearance_to_adjacent_roots(imp_center, canal_lm, vol, error_budget_mm=1.0)
        )
        _assert_under_budget("clearance_to_adjacent_roots", peak_roots)
        assert res_roots["value_mm"] == pytest.approx(res_near["value_mm"], abs=EXACT_TOL)

        # Mid-distance corner triggering Tier-1 single-step expansion (~720k voxels)
        struct_arr[:] = False
        struct_arr[200, 225, 225] = True
        exp_lm = LabelMap(struct_arr, vol.affine)
        res_exp, peak_exp = _measure_peak(
            lambda: clearance_to_structure(
                imp_center, exp_lm, vol, error_budget_mm=1.0, structure_name="expand"
            )
        )
        _assert_under_budget("clearance_to_structure(Tier-1 expand)", peak_exp)
        assert res_exp["collision"] is False and res_exp["value_mm"] > 6.0

        # Far FOV-edge corner (0, 0, 0) triggering Tier-2 slice-separable EDT
        struct_arr[:] = False
        struct_arr[0:4, 0:4, 0:4] = True
        far_lm = LabelMap(struct_arr, vol.affine)
        res_far, peak_far = _measure_peak(
            lambda: clearance_to_structure(
                imp_center, far_lm, vol, error_budget_mm=1.0, structure_name="far_fov_edge"
            )
        )
        _assert_under_budget("clearance_to_structure(Tier-2 far FOV-edge)", peak_far)
        assert res_far["collision"] is False and res_far["value_mm"] > 80.0

        # Implant right next to FOV-edge structure at k=0..3
        imp_edge = Implant(
            entry_lps=tuple(vol.index_to_lps([[15, 15, 35]])[0]),
            apex_lps=tuple(vol.index_to_lps([[15, 15, 12]])[0]),
            diameter_mm=3.0,
        )
        res_edge, peak_edge = _measure_peak(
            lambda: clearance_to_structure(
                imp_edge, far_lm, vol, error_budget_mm=1.0, structure_name="near_fov_edge"
            )
        )
        _assert_under_budget("clearance_to_structure(near FOV-edge)", peak_edge)
        assert res_edge["collision"] is False and res_edge["value_mm"] > 2.0
    finally:
        del struct_arr
        gc.collect()

    # 2. Anisotropic + oblique 3D rotated 400^3 grid
    rot = _euler_rot(17.0, -23.0, 31.0)
    vol_ob = _make_volume(
        SHAPE_400, spacing=(0.25, 0.35, 0.45), rot=rot, series_uid="SYNTH-400-OBLIQUE"
    )
    axis_ob = rot @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    entry_ob = vol_ob.index_to_lps([[200, 200, 210]])[0]
    apex_ob = entry_ob + 10.0 * axis_ob
    imp_ob = Implant(entry_lps=tuple(entry_ob), apex_lps=tuple(apex_ob), diameter_mm=4.0)

    ob_arr = np.zeros(SHAPE_400, dtype=bool)
    try:
        ob_arr[165:175, 190:211, 190:211] = True
        ob_lm = LabelMap(ob_arr, vol_ob.affine)
        res_ob, peak_ob = _measure_peak(
            lambda: clearance_to_structure(
                imp_ob, ob_lm, vol_ob, error_budget_mm=1.0, structure_name="oblique_canal"
            )
        )
        _assert_under_budget("clearance_to_structure(anisotropic oblique 400^3)", peak_ob)
        assert res_ob["collision"] is False and res_ob["value_mm"] > 1.0
    finally:
        del ob_arr
        gc.collect()


def test_400_cubed_batch_clearance_evaluator_budget_and_exact_parity():
    """BatchClearanceEvaluator stays << 1/4 f32 for both ~2M precomputed ROI and full 400^3 ROI, matching <= 1e-9."""
    vol = _make_volume(SHAPE_400, spacing=(0.3, 0.3, 0.3), series_uid="SYNTH-400-BATCH")
    struct_arr = np.zeros(SHAPE_400, dtype=bool)
    # Two clusters: site A near center (z in [-18, -15]) and site B near (30, 30, -18)
    struct_arr[140:150, 170:231, 195:206] = True
    struct_arr[140:150, 290:315, 295:306] = True
    struct_lm = LabelMap(struct_arr, vol.affine)

    poses_site_a = [
        Implant((dx, dy, 0.0), (dx, dy, -10.0), 4.0)
        for dx in (-1.0, 0.0, 1.0)
        for dy in (-2.0, 0.0, 2.0)
    ]
    poses_site_b = [
        Implant((30.0 + dx, 30.0, 0.0), (30.0 + dx, 30.0, -10.0), 4.0)
        for dx in (-0.5, 0.5)
    ]
    pose_far = Implant((-40.0, -40.0, 30.0), (-40.0, -40.0, 20.0), 4.0)
    all_poses = poses_site_a + poses_site_b + [pose_far]

    try:
        # 1. Precomputed ROI right near _MAX_BATCH_EDT_VOXELS (125^3 = 1,953,125 voxels):
        #    Previously peaked at ~91 MiB (> 61 MiB budget); must now stay strictly < 61 MiB!
        roi_195m = ((138, 138, 138), (263, 263, 263))

        def _run_precomputed():
            ev = BatchClearanceEvaluator(
                struct_lm, vol, roi_195m, structure_name="canal"
            )
            assert ev.uses_batch_edt is True
            return [ev.measure(imp, error_budget_mm=1.0) for imp in all_poses]

        res_pre, peak_pre = _measure_peak(_run_precomputed)
        _assert_under_budget("BatchClearanceEvaluator(1.95M ROI + fallback)", peak_pre)

        # 2. Full 400^3 ROI (> _MAX_BATCH_EDT_VOXELS): exercises lazy local cache + site switch + Tier-2 fallback
        roi_full = ((0, 0, 0), (400, 400, 400))

        def _run_full_roi():
            ev = BatchClearanceEvaluator(
                struct_lm, vol, roi_full, structure_name="canal"
            )
            out = [ev.measure(imp, error_budget_mm=1.0) for imp in all_poses]
            assert ev.uses_batch_edt is True
            return out

        res_full, peak_full = _measure_peak(_run_full_roi)
        _assert_under_budget("BatchClearanceEvaluator(full 400^3 ROI, multi-site)", peak_full)

        # 3. Verify <= 1e-9 exact equivalence vs clearance_to_structure on EVERY pose
        for idx, imp in enumerate(all_poses):
            ref = clearance_to_structure(
                imp, struct_lm, vol, error_budget_mm=1.0, structure_name="canal"
            )
            _assert_clearance_exact(res_pre[idx], ref, f"precomputed[{idx}]")
            _assert_clearance_exact(res_full[idx], ref, f"full_roi[{idx}]")
    finally:
        del struct_lm, struct_arr
        gc.collect()


def test_400_cubed_profiles_axial_height_and_containment_budget():
    """width_profile (incl. 3D oblique long ray), bone_wall_profile, axial_height_to_structure, surface_containment_ratio stay << 1/4 f32."""
    vol = _make_volume(SHAPE_400, spacing=(0.3, 0.3, 0.3), series_uid="SYNTH-400-PROF")
    bone_arr = np.zeros(SHAPE_400, dtype=bool)
    bone_arr[150:201, 170:231, 185:216] = True
    bone_lm = LabelMap(bone_arr, vol.affine)

    canal_arr = np.zeros(SHAPE_400, dtype=bool)
    canal_arr[140:150, 170:231, 195:206] = True
    canal_lm = LabelMap(canal_arr, vol.affine)

    imp = Implant(entry_lps=(0.0, 0.0, -0.3), apex_lps=(0.0, 0.0, -10.3), diameter_mm=4.0)
    th = math.radians(35.0)
    ax_ob = np.array([math.sin(th), math.sin(th), -math.cos(th)], dtype=np.float64)
    ax_ob /= float(np.linalg.norm(ax_ob))
    imp_ob = Implant(
        entry_lps=(0.0, 0.0, -0.3),
        apex_lps=tuple(np.array([0.0, 0.0, -0.3]) + 10.0 * ax_ob),
        diameter_mm=4.0,
    )

    try:
        wp, peak_wp = _measure_peak(
            lambda: width_profile(bone_lm, vol, imp, (1.0, 0.0, 0.0), [0.0, 3.0, 6.0])
        )
        _assert_under_budget("width_profile(axis-aligned)", peak_wp)
        assert all(r["axis_in_bone"] and r["width_mm"] is not None for r in wp)

        wp_ob, peak_wp_ob = _measure_peak(
            lambda: width_profile(
                bone_lm, vol, imp_ob, (1.0, 1.0, 1.0), [0.0, 3.0], max_half_mm=50.0
            )
        )
        _assert_under_budget("width_profile(3D oblique 50mm ray)", peak_wp_ob)
        assert peak_wp_ob < 4 * 1024 * 1024  # O(N) direct sampling: < 4 MiB even for 100mm diagonal ray
        assert wp_ob[0]["axis_in_bone"] is True

        bwp, peak_bwp = _measure_peak(
            lambda: bone_wall_profile(bone_lm, vol, imp, (1.0, 0.0, 0.0), [0.0, 3.0, 6.0])
        )
        _assert_under_budget("bone_wall_profile", peak_bwp)
        assert all(r["axis_in_bone"] and r["buccal_wall_mm"] is not None for r in bwp)

        axh, peak_axh = _measure_peak(
            lambda: axial_height_to_structure(
                bone_lm, canal_lm, vol, imp, error_budget_mm=1.0, structure_name="canal"
            )
        )
        _assert_under_budget("axial_height_to_structure", peak_axh)
        assert axh["height_mm"] > 10.0

        ratio, peak_sc = _measure_peak(lambda: surface_containment_ratio(bone_lm, vol, imp))
        _assert_under_budget("surface_containment_ratio", peak_sc)
        assert 0.5 <= ratio <= 1.0
    finally:
        del canal_lm, canal_arr, bone_lm, bone_arr
        gc.collect()


# ---------------------------------------------------------------------------
# 2. Exact <= 1e-9 equivalence vs full-volume references on adversarial grids
# ---------------------------------------------------------------------------
def test_edt_3d_low_mem_bit_exact_with_scipy_anisotropic():
    """_edt_3d_low_mem matches scipy.ndimage.distance_transform_edt to 0.0 (<= 1e-12)."""
    rng = np.random.default_rng(20261206)
    sub = rng.random((45, 53, 61)) < 0.002
    sub[0, 0, 0] = True
    sub[-1, -1, -1] = True
    spacing = (0.18, 0.31, 0.55)
    got = _edt_3d_low_mem(sub, spacing)
    ref = ndimage.distance_transform_edt(~sub, sampling=(spacing[2], spacing[1], spacing[0]))
    assert np.array_equal(got, ref)


def test_exact_equivalence_fov_edge_anisotropic_oblique_and_wall_traps():
    """<= 1e-9 parity for clearance_to_structure and BatchClearanceEvaluator on oblique anisotropic grid."""
    rot = _euler_rot(17.0, -23.0, 31.0)
    spacing = (0.20, 0.35, 0.50)
    shape = (52, 58, 64)
    vol = _make_volume(shape, spacing=spacing, rot=rot, series_uid="SYNTH-ADV-OBLIQUE")
    nk, nj, ni = shape

    def _imp_from_ijk(e_ijk, a_ijk, diam=3.2):
        e = tuple(vol.index_to_lps([e_ijk])[0])
        a = tuple(vol.index_to_lps([a_ijk])[0])
        return Implant(entry_lps=e, apex_lps=a, diameter_mm=diam)

    # Multiple adversarial structures:
    # (a) FOV low corner (0,0,0) & high corner (nk-1, nj-1, ni-1)
    # (b) Corner-vs-face wall trap
    # (c) Interior overlap speck inside implant body
    m_low_corner = np.zeros(shape, dtype=bool)
    m_low_corner[0:2, 0:2, 0:2] = True

    m_high_corner = np.zeros(shape, dtype=bool)
    m_high_corner[nk - 2 : nk, nj - 2 : nj, ni - 2 : ni] = True

    m_wall_trap = np.zeros(shape, dtype=bool)
    # Center implant around ijk (32, 29, 20..36); place corner inside 6mm pad & closer voxel outside face
    m_wall_trap[28, 48, 56] = True
    m_wall_trap[6, 29, 32] = True

    m_interior = np.zeros(shape, dtype=bool)
    m_interior[27:29, 28:30, 31:33] = True

    implants = [
        _imp_from_ijk((32, 29, 36), (32, 29, 20), 3.2),
        _imp_from_ijk((16, 14, 18), (16, 14, 8), 2.8),         # near low FOV corner
        _imp_from_ijk((ni - 16, nj - 14, nk - 8), (ni - 16, nj - 14, nk - 18), 2.8),  # near high FOV corner
        _imp_from_ijk((28, 25, 34), (36, 33, 22), 3.0),        # tilted in index space
    ]

    full_roi = ((0, 0, 0), (ni, nj, nk))
    tight_roi = ((20, 18, 12), (44, 40, 42))
    empty_roi = ((25, 25, 25), (25, 25, 25))

    for tag, mask in (
        ("low_fov_corner", m_low_corner),
        ("high_fov_corner", m_high_corner),
        ("wall_trap", m_wall_trap),
        ("interior_speck", m_interior),
    ):
        lm = LabelMap(mask, vol.affine)
        ev_full = BatchClearanceEvaluator(lm, vol, full_roi, structure_name=tag)
        ev_tight = BatchClearanceEvaluator(lm, vol, tight_roi, structure_name=tag)
        ev_lazy = BatchClearanceEvaluator(lm, vol, full_roi, structure_name=tag, max_edt_voxels=80_000)
        ev_empty_roi = BatchClearanceEvaluator(lm, vol, empty_roi, structure_name=tag)
        ev_nofast = BatchClearanceEvaluator(lm, vol, full_roi, structure_name=tag, max_edt_voxels=0)

        for idx, imp in enumerate(implants):
            ref = _reference_full_clearance(
                imp, mask, vol, error_budget_mm=1.0, structure_name=tag
            )
            got_core = clearance_to_structure(
                imp, lm, vol, error_budget_mm=1.0, structure_name=tag
            )
            _assert_clearance_exact(got_core, ref, f"{tag}[{idx}].core")

            for mode_name, ev in (
                ("full", ev_full),
                ("tight", ev_tight),
                ("lazy", ev_lazy),
                ("empty_roi", ev_empty_roi),
                ("nofast", ev_nofast),
            ):
                got_b = ev.measure(imp, error_budget_mm=1.0)
                _assert_clearance_exact(got_b, ref, f"{tag}[{idx}].{mode_name}")


def test_exact_equivalence_planned_augmentation_empty_disjoint_and_oblique():
    """<= 1e-9 parity for planned_augmentation on empty ROI, disjoint ROI, empty CroppedOccupancy, and oblique grid."""
    rot = _euler_rot(15.0, -10.0, 25.0)
    spacing = (0.25, 0.35, 0.45)
    shape = (40, 44, 48)
    vol = _make_volume(shape, spacing=spacing, rot=rot, series_uid="SYNTH-AUG-ADV")

    bone = np.zeros(shape, dtype=bool)
    bone[10:30, 12:32, 14:34] = True
    bone_lm = LabelMap(bone, vol.affine)

    # Oblique graft region
    bbox_lps = ((-3.0, -3.0, -3.0), (3.0, 3.0, 3.0))

    def sphere_fn(x, y, z):
        return (x * x + y * y + z * z) <= 2.8 ** 2

    occ = rasterize_occupancy(sphere_fn, vol, bbox_lps, supersample=3)
    occ_dense = occ.to_dense()

    # 1. Standard oblique occupancy + union_with
    m_got, i_got = planned_augmentation(occ.union_with(bone_lm), bone_lm, vol)
    tgt_union_dense = np.maximum(bone.astype(np.float32), occ_dense)
    m_ref, i_ref = _reference_full_planned_aug(tgt_union_dense, bone, vol)
    assert np.array_equal(m_got.to_dense(), m_ref)
    assert i_got["planned_volume_mm3"] == pytest.approx(i_ref["planned_volume_mm3"], abs=EXACT_TOL)
    assert i_got["discretization_uncertainty_mm3"] == pytest.approx(
        i_ref["discretization_uncertainty_mm3"], abs=EXACT_TOL
    )
    assert i_got["target_removes_existing_bone_voxels"] == i_ref["target_removes_existing_bone_voxels"]

    # 2. Empty ROI (all False)
    empty_roi = LabelMap(np.zeros(shape, dtype=bool), vol.affine)
    for tgt in (occ, occ.union_with(bone_lm), LabelMap(bone | (occ_dense >= 0.5), vol.affine)):
        m_e, i_e = planned_augmentation(tgt, bone_lm, vol, roi=empty_roi)
        assert i_e["voxel_count"] == 0
        assert i_e["planned_volume_mm3"] == 0.0
        assert i_e["target_removes_existing_bone_voxels"] == 0
        assert not m_e.any()

    # 3. Disjoint ROI (only at corner [0:4, 0:4, 0:4] where occ is outside)
    disjoint_arr = np.zeros(shape, dtype=bool)
    disjoint_arr[0:4, 0:4, 0:4] = True
    disjoint_roi = LabelMap(disjoint_arr, vol.affine)
    m_d, i_d = planned_augmentation(occ, bone_lm, vol, roi=disjoint_roi)
    m_d_ref, i_d_ref = _reference_full_planned_aug(occ_dense, bone, vol, roi_mask=disjoint_arr)
    assert np.array_equal(m_d.to_dense(), m_d_ref)
    assert i_d["planned_volume_mm3"] == pytest.approx(i_d_ref["planned_volume_mm3"], abs=EXACT_TOL)
    assert i_d["target_removes_existing_bone_voxels"] == i_d_ref["target_removes_existing_bone_voxels"]

    # 4. Empty CroppedOccupancy (0x0x0 data)
    empty_occ = CroppedOccupancy(
        data=np.zeros((0, 0, 0), dtype=np.float32),
        offset_kji=(0, 0, 0),
        full_shape=shape,
        affine=vol.affine,
    )
    m_eo, i_eo = planned_augmentation(empty_occ, bone_lm, vol)
    assert i_eo["voxel_count"] == 0
    assert i_eo["planned_volume_mm3"] == 0.0
    assert i_eo["target_removes_existing_bone_voxels"] == int(bone.sum())
    assert not m_eo.any()


# ---------------------------------------------------------------------------
# 3. Fail-closed bare ndarray without affine & invalid bbox_lps across ivn.geom
# ---------------------------------------------------------------------------
def test_all_geom_functions_reject_bare_ndarray_without_affine_zero_warnings():
    """Every public ivn.geom function fails closed with GeometryError (0 DeprecationWarning) on bare ndarray."""
    shape = (24, 24, 24)
    vol = _make_volume(shape, spacing=(0.5, 0.5, 0.5), series_uid="SYNTH-BARE")
    bone_arr = np.zeros(shape, dtype=bool)
    bone_arr[6:18, 6:18, 6:18] = True
    canal_arr = np.zeros(shape, dtype=bool)
    canal_arr[2:5, 10:14, 10:14] = True
    occ_arr = bone_arr.astype(np.float32)

    bone_lm = LabelMap(bone_arr, vol.affine)
    canal_lm = LabelMap(canal_arr, vol.affine)
    imp = Implant(entry_lps=(0.0, 0.0, 2.0), apex_lps=(0.0, 0.0, -2.0), diameter_mm=2.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)

        with pytest.raises(GeometryError):
            clearance_to_structure(imp, canal_arr, vol, error_budget_mm=1.0, structure_name="canal")
        with pytest.raises(GeometryError):
            clearance_to_adjacent_roots(imp, canal_arr, vol, error_budget_mm=1.0)  # type: ignore[arg-type]
        with pytest.raises(GeometryError):
            width_profile(bone_arr, vol, imp, (1.0, 0.0, 0.0), [0.0])
        with pytest.raises(GeometryError):
            bone_wall_profile(bone_arr, vol, imp, (1.0, 0.0, 0.0), [0.0])  # type: ignore[arg-type]
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_arr, canal_lm, vol, imp, error_budget_mm=1.0, structure_name="canal"  # type: ignore[arg-type]
            )
        with pytest.raises(GeometryError):
            axial_height_to_structure(
                bone_lm, canal_arr, vol, imp, error_budget_mm=1.0, structure_name="canal"  # type: ignore[arg-type]
            )
        with pytest.raises(GeometryError):
            planned_augmentation(bone_arr, bone_lm, vol)
        with pytest.raises(GeometryError):
            planned_augmentation(occ_arr, bone_lm, vol)
        with pytest.raises(GeometryError):
            planned_augmentation(bone_lm, bone_arr, vol)
        with pytest.raises(GeometryError):
            planned_augmentation(bone_lm, bone_lm, vol, roi=bone_arr)
        with pytest.raises(GeometryError):
            BatchClearanceEvaluator(canal_arr, vol, ((0, 0, 0), (24, 24, 24)), structure_name="canal")
        with pytest.raises(GeometryError):
            surface_containment_ratio(bone_arr, vol, imp)

        # Invalid bbox_lps in rasterize_occupancy fails closed
        with pytest.raises(GeometryError):
            rasterize_occupancy(lambda x, y, z: x >= 0, vol, ((float("nan"), 0.0, 0.0), (1.0, 1.0, 1.0)))
        with pytest.raises(GeometryError):
            rasterize_occupancy(lambda x, y, z: x >= 0, vol, ((50.0, 50.0, 50.0), (60.0, 60.0, 60.0)))

    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep == []
