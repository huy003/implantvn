"""S3-PERF-7: parity, fail-closed stepped-seat equivalence, SE(3), signature & speed tests.

Verifies:
1. Vectorized ivn.guide_export_package_qc._check_bore_slice_2d matches a reference scalar
   implementation to <= 1e-12 mm (exact wall_fids, bore_cid, and identical fail-closed rejections).
2. Stepped-seat skip path in guide_export_package_step.py matches the full V2-156 evaluator
   bit-for-bit across coronal/apical/2-sleeve/mixed/defective guides, skips _evaluate_sleeve_bore
   only for stepped-unsupported sleeves, and resists post-import monkeypatching.
3. ivn.sleeve_fit_qc._try_isolated_bore_fast_sweep & vectorized polar helpers match the exact
   _z_event_prune=False oracle to <= 1e-12 mm across isolated arch-merged collars, 2-sleeve merged
   arches, defects, detached concentric shells, and SE(3) 1000 mm rigid transforms.
4. Synthetic speed guardrails, public signature purity, and Python 3.9 AST compliance on all 4 files.
"""
from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple
from unittest import mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "slicer" / "ImplantVN"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ivn import guide_export_package_qc as pkg_qc
from ivn.guide_body import SleeveSeatSpec, bore_diameter_mm
from ivn.guide_export_package_qc import (
    _check_bore_slice_2d,
    _dist_origin_to_seg_2d,
    evaluate_guide_export_package_qc,
)
from ivn.sleeve_fit_qc import (
    _evaluate_bore_and_wall_geometry,
    evaluate_guide_sleeve_bore_fit_qc,
)
from ImplantVNLib.logic import guide_export_package_step as pkg_step
from tests.test_v2_107_sleeve_bore_fit_and_guide_wall_qc import (
    _apply_se3,
    _default_spec,
    _make_annular_ring,
    _make_slotted_c_ring,
    _merge_meshes,
    _transform_spec,
)
from tests.test_v2_196_fast_sleeve_fit_qc import (
    _make_arch_merged_collar,
    _make_dogleg_slot_ring,
)
from tests.test_v2_204_adapter_guide_export_pkg_qc import (
    _make_annular_cylinder_mesh,
    _make_stepped_bore_cylinder_mesh,
    _make_synthetic_guide_result,
    _merge_disjoint_meshes,
)


# ---------------------------------------------------------------------------
# Reference scalar _check_bore_slice_2d matching pre-S3-PERF-7 semantics
# ---------------------------------------------------------------------------


def _scalar_check_bore_slice_2d_ref(
    z_s: float,
    *,
    cand_fids: np.ndarray,
    f_weld: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    fn_nx: np.ndarray,
    fn_ny: np.ndarray,
    comp_labels: Optional[np.ndarray],
    r_capture: float,
) -> Optional[Tuple[set, Optional[int], float, float]]:
    if cand_fids.size < 3:
        return None
    fc = f_weld[cand_fids]
    fz_c = vz[fc]
    above = fz_c > z_s
    n_ab = above.sum(axis=1)
    straddle_idx = np.flatnonzero((n_ab == 1) | (n_ab == 2))
    if straddle_idx.size < 3:
        return None

    seg_list: List[Tuple[float, float, float, float, float, float, float, float, float, int, int]] = []
    end_angles: List[float] = []
    seg_len_min = 1e-13 * max(1.0, r_capture)
    for local_i in straddle_idx.tolist():
        fi = int(cand_fids[local_i])
        tri_idx = (int(fc[local_i, 0]), int(fc[local_i, 1]), int(fc[local_i, 2]))
        ab_t = (bool(above[local_i, 0]), bool(above[local_i, 1]), bool(above[local_i, 2]))
        if int(n_ab[local_i]) == 1:
            lone_k = 0 if ab_t[0] else (1 if ab_t[1] else 2)
        else:
            lone_k = 0 if (not ab_t[0]) else (1 if (not ab_t[1]) else 2)
        i_l, i_1, i_2 = tri_idx[lone_k], tri_idx[(lone_k + 1) % 3], tri_idx[(lone_k + 2) % 3]
        pts_e: List[Tuple[float, float]] = []
        for u_i, v_i in ((i_l, i_1), (i_l, i_2)):
            if u_i > v_i:
                u_i, v_i = v_i, u_i
            zu, zv = float(vz[u_i]), float(vz[v_i])
            dz_e = zv - zu
            t_e = 0.0 if dz_e == 0.0 else max(0.0, min(1.0, (z_s - zu) / dz_e))
            pts_e.append(
                (
                    float(vx[u_i]) + t_e * (float(vx[v_i]) - float(vx[u_i])),
                    float(vy[u_i]) + t_e * (float(vy[v_i]) - float(vy[u_i])),
                )
            )
        ax, ay = pts_e[0]
        bx, by = pts_e[1]
        ex, ey = bx - ax, by - ay
        if math.hypot(ex, ey) <= seg_len_min:
            continue
        r_seg = _dist_origin_to_seg_2d(ax, ay, bx, by)
        if r_seg <= 1e-6:
            return None
        if r_seg > r_capture:
            continue
        cid = int(comp_labels[fi]) if comp_labels is not None else 0
        seg_list.append((ax, ay, bx, by, ex, ey, r_seg, float(fn_nx[fi]), float(fn_ny[fi]), fi, cid))
        end_angles.append(math.atan2(ay, ax))
        end_angles.append(math.atan2(by, bx))

    if len(seg_list) < 3:
        return None
    end_angles.sort()
    ang_eps = 1e-10
    dedup_th: List[float] = [end_angles[0]]
    for th_v in end_angles[1:]:
        if th_v - dedup_th[-1] > ang_eps:
            dedup_th.append(th_v)
    while len(dedup_th) > 1 and (dedup_th[0] + 2.0 * math.pi) - dedup_th[-1] <= ang_eps:
        dedup_th.pop()
    n_w = len(dedup_th)
    if n_w < 3:
        return None

    chosen: List[Tuple[int, float, float, float, float, float, float, float]] = []
    slice_bore_cid: Optional[int] = None
    other_inward_ang: Dict[int, float] = {}
    for w_i in range(n_w):
        th0 = dedup_th[w_i]
        th1 = dedup_th[w_i + 1] if w_i + 1 < n_w else dedup_th[0] + 2.0 * math.pi
        d_w = th1 - th0
        th_m = 0.5 * (th0 + th1)
        dx, dy = math.cos(th_m), math.sin(th_m)
        best_t = math.inf
        best_s = -1
        for s_i, (ax, ay, bx, by, ex, ey, _rs, _nx_f, _ny_f, _fi, _cid) in enumerate(seg_list):
            cA = ax * dy - ay * dx
            cB = bx * dy - by * dx
            if (cA > 0.0) == (cB > 0.0):
                continue
            s_val = cA / (cA - cB)
            px, py = ax + s_val * ex, ay + s_val * ey
            t_hit = px * dx + py * dy
            if t_hit <= 0.0 or t_hit > r_capture:
                continue
            if t_hit < best_t:
                best_t = t_hit
                best_s = s_i
        if best_s < 0:
            return None
        ax_b, ay_b, bx_b, by_b, ex_b, ey_b, r_seg_b, nx_b, ny_b, fi_b, cid_b = seg_list[best_s]
        nxy_b = math.hypot(nx_b, ny_b)
        if nxy_b <= 1e-12 or -(nx_b * dx + ny_b * dy) / nxy_b <= 1e-6:
            return None
        if slice_bore_cid is None:
            slice_bore_cid = cid_b
        elif cid_b != slice_bore_cid:
            return None
        if comp_labels is not None:
            hit_cids = set()
            for ax_o, ay_o, bx_o, by_o, ex_o, ey_o, _rs, nx_o, ny_o, _fi, cid_o in seg_list:
                if cid_o == slice_bore_cid:
                    continue
                cA = ax_o * dy - ay_o * dx
                cB = bx_o * dy - by_o * dx
                if (cA > 0.0) == (cB > 0.0):
                    continue
                s_val = cA / (cA - cB)
                t_hit = (ax_o + s_val * ex_o) * dx + (ay_o + s_val * ey_o) * dy
                if best_t + 1e-9 < t_hit <= r_capture and -(nx_o * dx + ny_o * dy) > 0.0:
                    hit_cids.add(cid_o)
            for cid_o in hit_cids:
                other_inward_ang[cid_o] = other_inward_ang.get(cid_o, 0.0) + d_w
        chosen.append((fi_b, ax_b, ay_b, bx_b, by_b, ex_b, ey_b, r_seg_b))

    if comp_labels is not None and any(a >= math.pi - 1e-6 for a in other_inward_ang.values()):
        return None

    r_starts: List[float] = []
    r_ends: List[float] = []
    r_slice_min = math.inf
    wall_fids: set = set()
    for w_i, (fi_b, ax, ay, bx, by, ex, ey, r_seg_b) in enumerate(chosen):
        wall_fids.add(fi_b)
        if r_seg_b < r_slice_min:
            r_slice_min = r_seg_b
        for th_e, out_list in ((dedup_th[w_i], r_starts), (dedup_th[(w_i + 1) % n_w], r_ends)):
            edx, edy = math.cos(th_e), math.sin(th_e)
            cA = ax * edy - ay * edx
            cB = bx * edy - by * edx
            den = cA - cB
            if abs(den) <= 1e-18:
                s_val = 0.0 if abs(cA) <= abs(cB) else 1.0
            else:
                s_val = max(0.0, min(1.0, cA / den))
            out_list.append(math.hypot(ax + s_val * ex, ay + s_val * ey))

    for w_i in range(n_w):
        rp = r_ends[w_i - 1]
        rs = r_starts[w_i]
        if abs(rs - rp) > max(1e-4, 1e-4 * max(rs, rp)):
            return None
    r_slice_max = max(max(r_starts), max(r_ends))
    return wall_fids, slice_bore_cid, r_slice_min, r_slice_max


def _prep_slice_inputs(
    verts: np.ndarray, faces: np.ndarray, comp_labels: Optional[np.ndarray] = None
) -> dict:
    vw = np.ascontiguousarray(verts, dtype=np.float64)
    fw = np.ascontiguousarray(faces, dtype=np.int64)
    p0 = vw[fw[:, 0]]
    fn = np.cross(vw[fw[:, 1]] - p0, vw[fw[:, 2]] - p0)
    return {
        "cand_fids": np.arange(fw.shape[0], dtype=np.int64),
        "f_weld": fw,
        "vx": np.ascontiguousarray(vw[:, 0], dtype=np.float64),
        "vy": np.ascontiguousarray(vw[:, 1], dtype=np.float64),
        "vz": np.ascontiguousarray(vw[:, 2], dtype=np.float64),
        "fn_nx": np.ascontiguousarray(fn[:, 0], dtype=np.float64),
        "fn_ny": np.ascontiguousarray(fn[:, 1], dtype=np.float64),
        "comp_labels": comp_labels,
    }


# ---------------------------------------------------------------------------
# 1. Direct _check_bore_slice_2d vectorized vs scalar reference parity
# ---------------------------------------------------------------------------


def test_check_bore_slice_2d_exact_parity_and_rejections():
    # (a) Annular bore across multiple z slices and SO(2) rotation
    v_ann, f_ann = _make_annular_cylinder_mesh(r_in=2.55, r_out=4.55, height=6.0, n_seg=96)
    rot_z = Rotation.from_euler("z", 37.0, degrees=True).as_matrix()
    v_rot = np.ascontiguousarray(v_ann @ rot_z.T, dtype=np.float64)
    inp = _prep_slice_inputs(v_rot, f_ann)
    for z_s in (0.5, 2.37, 3.0, 5.42):
        got = _check_bore_slice_2d(z_s, r_capture=6.0, **inp)
        ref = _scalar_check_bore_slice_2d_ref(z_s, r_capture=6.0, **inp)
        assert got is not None and ref is not None
        assert got[0] == ref[0]
        assert got[1] == ref[1]
        assert abs(got[2] - ref[2]) <= 1e-12
        assert abs(got[3] - ref[3]) <= 1e-12

    # (b) Sloped/beveled inner wall (tilted 6 deg) with clustered endpoint angles
    rot_tilt = Rotation.from_euler("x", 6.0, degrees=True).as_matrix()
    v_bevel, f_bevel = _make_annular_cylinder_mesh(r_in=2.60, r_out=4.80, height=8.0, n_seg=72, z_base=-1.0)
    v_bevel = np.ascontiguousarray(v_bevel @ rot_tilt.T, dtype=np.float64)
    inp_b = _prep_slice_inputs(v_bevel, f_bevel)
    got_b = _check_bore_slice_2d(3.0, r_capture=6.5, **inp_b)
    ref_b = _scalar_check_bore_slice_2d_ref(3.0, r_capture=6.5, **inp_b)
    assert got_b is not None and ref_b is not None
    assert got_b[0] == ref_b[0] and got_b[1] == ref_b[1]
    assert abs(got_b[2] - ref_b[2]) <= 1e-12
    assert abs(got_b[3] - ref_b[3]) <= 1e-12

    # (c) Open angular wedge (slotted C-ring) -> both return None
    v_slot, f_slot = _make_slotted_c_ring(2.55, 4.55, 6.0, slot_width_mm=0.15, n_seg=64)
    inp_s = _prep_slice_inputs(v_slot, f_slot)
    assert _check_bore_slice_2d(3.0, r_capture=6.0, **inp_s) is None
    assert _scalar_check_bore_slice_2d_ref(3.0, r_capture=6.0, **inp_s) is None

    # (d) Inverted (outward-facing) inner wall -> both return None
    f_flip = f_ann[:, [0, 2, 1]].copy()
    inp_fl = _prep_slice_inputs(v_ann, f_flip)
    assert _check_bore_slice_2d(3.0, r_capture=6.0, **inp_fl) is None
    assert _scalar_check_bore_slice_2d_ref(3.0, r_capture=6.0, **inp_fl) is None

    # (e) Detached concentric outer shell enclosing origin behind bore wall -> both return None
    v_sh2, f_sh2 = _make_annular_cylinder_mesh(r_in=5.2, r_out=6.0, height=6.0, n_seg=48)
    v_conc, f_conc = _merge_disjoint_meshes([(v_ann, f_ann), (v_sh2, f_sh2)])
    c_lbl = np.concatenate((np.zeros(len(f_ann), dtype=np.int64), np.ones(len(f_sh2), dtype=np.int64)))
    inp_c = _prep_slice_inputs(v_conc, f_conc, comp_labels=c_lbl)
    assert _check_bore_slice_2d(3.0, r_capture=7.5, **inp_c) is None
    assert _scalar_check_bore_slice_2d_ref(3.0, r_capture=7.5, **inp_c) is None

    # (f) Mixed connected components forming the visible bore wall -> both return None
    f_mix_lbl = np.zeros(len(f_ann), dtype=np.int64)
    f_mix_lbl[len(f_ann) // 2 :] = 1
    inp_m = _prep_slice_inputs(v_ann, f_ann, comp_labels=f_mix_lbl)
    assert _check_bore_slice_2d(3.0, r_capture=6.0, **inp_m) is None
    assert _scalar_check_bore_slice_2d_ref(3.0, r_capture=6.0, **inp_m) is None

    # (g) Radial silhouette jump discontinuity (two staggered half-cylinders) -> both return None
    v_r1, f_r1 = _make_annular_cylinder_mesh(r_in=2.55, r_out=3.55, height=6.0, n_seg=64)
    v_r2, f_r2 = _make_annular_cylinder_mesh(r_in=2.75, r_out=3.75, height=6.0, n_seg=64)
    v_jump = np.vstack((v_r1, v_r2))
    # Keep halves from distinct radii around x=0 so closest visible radius jumps by 0.20 mm
    mid1 = v_r1[f_r1].mean(axis=1)
    mid2 = v_r2[f_r2].mean(axis=1)
    f_jump = np.vstack((f_r1[mid1[:, 0] >= 0.0], f_r2[mid2[:, 0] < 0.0] + len(v_r1)))
    inp_j = _prep_slice_inputs(v_jump, f_jump)
    assert _check_bore_slice_2d(3.0, r_capture=5.0, **inp_j) is None
    assert _scalar_check_bore_slice_2d_ref(3.0, r_capture=5.0, **inp_j) is None


# ---------------------------------------------------------------------------
# 2. Stepped-seat skip equivalence in guide_export_package_step.py
# ---------------------------------------------------------------------------


def _assert_pkg_bundles_identical(b_skip: dict, b_full: dict) -> None:
    assert b_skip["overall_status"] == b_full["overall_status"]
    assert b_skip["adapter_reasons"] == b_full["adapter_reasons"]
    assert b_skip["effective_failure_reasons"] == b_full["effective_failure_reasons"]
    assert b_skip["has_stepped_seat_engine_unsupported"] == b_full["has_stepped_seat_engine_unsupported"]
    assert (
        b_skip["stepped_seat_engine_unsupported_sleeves"]
        == b_full["stepped_seat_engine_unsupported_sleeves"]
    )
    assert b_skip["manifest_sha256"] == b_full["manifest_sha256"]
    assert b_skip["mesh_sha256"] == b_full["mesh_sha256"]
    assert b_skip["qc"].status == b_full["qc"].status
    assert b_skip["qc"].failure_reasons == b_full["qc"].failure_reasons
    assert b_skip["qc"].is_watertight_manifold == b_full["qc"].is_watertight_manifold
    assert b_skip["qc"].n_self_intersections == b_full["qc"].n_self_intersections
    assert b_skip["qc"].stl_float32_safe == b_full["qc"].stl_float32_safe
    assert b_skip["qc"].mesh_volume_mm3 == b_full["qc"].mesh_volume_mm3
    assert b_skip["qc"].max_extent_mm == b_full["qc"].max_extent_mm
    assert b_skip["qc"].per_sleeve == b_full["qc"].per_sleeve
    assert pkg_step.format_guide_export_package_qc_status(b_skip) == pkg_step.format_guide_export_package_qc_status(
        b_full
    )


@pytest.mark.parametrize("opening_side", ["coronal", "apical"])
def test_stepped_seat_skip_equivalence_single_sleeve(opening_side: str, tmp_path: Path):
    r_seat = 3.55
    r_ch = 2.65
    r_low, r_hi = (r_ch, r_seat) if opening_side == "coronal" else (r_seat, r_ch)
    v, f = _make_stepped_bore_cylinder_mesh(
        r_lower=r_low, r_upper=r_hi, r_out=5.5, z_shoulder=3.5, height=8.0, n_seg=72
    )
    seat = SleeveSeatSpec(
        seat_diameter_mm=2.0 * r_seat,
        channel_diameter_mm=2.0 * r_ch,
        opening_side=opening_side,
        shoulder_from_bottom_mm=3.5,
    )
    slv_cfg = [
        {
            "inner_diameter_mm": 3.0,
            "outer_diameter_mm": 8.0,
            "height_mm": 8.0,
            "offset_mm": 4.0,
            "bottom_center_lps": [0.0, 0.0, 0.0],
            "platform_lps": [0.0, 0.0, -4.0],
            "axis_lps": [0.0, 0.0, -1.0],
            "seat": seat,
        }
    ]
    res = _make_synthetic_guide_result(v, f, sleeves_cfg=slv_cfg, tmp_path=tmp_path)

    with mock.patch.object(pkg_qc, "_evaluate_sleeve_bore", wraps=pkg_qc._evaluate_sleeve_bore) as spy_bore:
        b_skip = pkg_step.evaluate_guide_result_export_package_qc(res, case_tag="S3P7-STEP")
        assert spy_bore.call_count == 0
    assert b_skip["overall_status"] == "UNKNOWN"
    assert b_skip["adapter_reasons"] == ("STEPPED_SEAT_ENGINE_UNSUPPORTED",)

    orig_impl = pkg_step._EVAL_EXPORT_PKG_QC_IMPL

    def _no_skip(*args, **kwargs):
        kwargs["_skip_bore_indices"] = frozenset()
        return orig_impl(*args, **kwargs)

    with mock.patch.object(pkg_step, "_EVAL_EXPORT_PKG_QC_IMPL", side_effect=_no_skip):
        b_full = pkg_step.evaluate_guide_result_export_package_qc(res, case_tag="S3P7-STEP")
    _assert_pkg_bundles_identical(b_skip, b_full)


def test_stepped_seat_skip_equivalence_two_sleeve_and_mixed_and_monkeypatch(tmp_path: Path):
    # 1) Mixed: sleeve 0 stepped-unsupported, sleeve 1 plain bore (must evaluate sleeve 1 only!)
    v0, f0 = _make_stepped_bore_cylinder_mesh(
        r_lower=2.65, r_upper=3.55, r_out=5.5, z_shoulder=3.5, height=8.0, n_seg=72
    )
    r_plain = 0.5 * bore_diameter_mm(3.0, 0.20)
    v1, f1 = _make_annular_cylinder_mesh(
        r_in=r_plain, r_out=5.5, height=8.0, n_seg=72, center_xy=(20.0, 0.0)
    )
    vm, fm = _merge_disjoint_meshes([(v0, f0), (v1, f1)])
    seat0 = SleeveSeatSpec(
        seat_diameter_mm=7.1,
        channel_diameter_mm=5.3,
        opening_side="coronal",
        shoulder_from_bottom_mm=3.5,
    )
    sleeves_mixed = [
        {
            "inner_diameter_mm": 3.0,
            "outer_diameter_mm": 8.0,
            "height_mm": 8.0,
            "offset_mm": 4.0,
            "bottom_center_lps": [0.0, 0.0, 0.0],
            "platform_lps": [0.0, 0.0, -4.0],
            "axis_lps": [0.0, 0.0, -1.0],
            "seat": seat0,
        },
        {
            "inner_diameter_mm": 3.0,
            "outer_diameter_mm": 6.95,
            "height_mm": 8.0,
            "offset_mm": 4.0,
            "bottom_center_lps": [20.0, 0.0, 0.0],
            "platform_lps": [20.0, 0.0, -4.0],
            "axis_lps": [0.0, 0.0, -1.0],
            "seat": None,
        },
    ]
    res_mix = _make_synthetic_guide_result(vm, fm, sleeves_cfg=sleeves_mixed, tmp_path=tmp_path)

    with mock.patch.object(pkg_qc, "_evaluate_sleeve_bore", wraps=pkg_qc._evaluate_sleeve_bore) as spy_bore:
        b_skip = pkg_step.evaluate_guide_result_export_package_qc(res_mix, case_tag="S3P7-MIX")
        # SLV-1 (stepped-unsupported) is skipped completely; SLV-2 (plain bore) runs float64 + float32 recheck.
        assert [c.args[0]["site_id"] for c in spy_bore.call_args_list] == ["SLV-2", "SLV-2"]
    assert b_skip["stepped_seat_engine_unsupported_sleeves"] == (True, False)
    assert b_skip["qc"].per_sleeve[0].bore_open_and_unobstructed is False
    assert b_skip["qc"].per_sleeve[1].bore_open_and_unobstructed is True
    assert b_skip["qc"].per_sleeve[1].bore_radius_within_tolerance is True

    orig_impl = pkg_step._EVAL_EXPORT_PKG_QC_IMPL

    def _no_skip(*args, **kwargs):
        kwargs["_skip_bore_indices"] = frozenset()
        return orig_impl(*args, **kwargs)

    with mock.patch.object(pkg_step, "_EVAL_EXPORT_PKG_QC_IMPL", side_effect=_no_skip):
        b_full = pkg_step.evaluate_guide_result_export_package_qc(res_mix, case_tag="S3P7-MIX")
    _assert_pkg_bundles_identical(b_skip, b_full)

    # 2) Stepped + real non-bore defect (non-watertight mesh with dropped triangle): FAIL must win!
    res_bad = _make_synthetic_guide_result(vm, fm[:-1], sleeves_cfg=sleeves_mixed, tmp_path=tmp_path)
    b_bad_skip = pkg_step.evaluate_guide_result_export_package_qc(res_bad, case_tag="S3P7-BAD")
    with mock.patch.object(pkg_step, "_EVAL_EXPORT_PKG_QC_IMPL", side_effect=_no_skip):
        b_bad_full = pkg_step.evaluate_guide_result_export_package_qc(res_bad, case_tag="S3P7-BAD")
    assert b_bad_skip["overall_status"] == "FAIL"
    assert "MESH_TOPOLOGY_INVALID" in b_bad_skip["effective_failure_reasons"]
    _assert_pkg_bundles_identical(b_bad_skip, b_bad_full)

    # 3) Monkeypatching public core symbol cannot hijack either stepped-skip or plain path
    with mock.patch.object(
        pkg_qc, "evaluate_guide_export_package_qc", side_effect=RuntimeError("HIJACKED")
    ):
        b_mp = pkg_step.evaluate_guide_result_export_package_qc(res_mix, case_tag="S3P7-MIX")
        assert b_mp["manifest_sha256"] == b_skip["manifest_sha256"]

        v_plain, f_plain = _make_annular_cylinder_mesh(r_in=r_plain, r_out=5.5, height=8.0, n_seg=72)
        res_plain = _make_synthetic_guide_result(
            v_plain,
            f_plain,
            sleeves_cfg=[
                {
                    "inner_diameter_mm": 3.0,
                    "outer_diameter_mm": 6.95,
                    "height_mm": 8.0,
                    "offset_mm": 4.0,
                    "bottom_center_lps": [0.0, 0.0, 0.0],
                    "platform_lps": [0.0, 0.0, -4.0],
                    "axis_lps": [0.0, 0.0, -1.0],
                    "seat": None,
                }
            ],
            tmp_path=tmp_path,
        )
        b_plain = pkg_step.evaluate_guide_result_export_package_qc(res_plain, case_tag="S3P7-PLN")
        assert b_plain["overall_status"] == "PASS"


# ---------------------------------------------------------------------------
# 3. ivn/sleeve_fit_qc.py fast-path vs exact oracle parity (<= 1e-12 mm)
# ---------------------------------------------------------------------------


def _assert_slv_fast_eq_oracle(verts: np.ndarray, faces: np.ndarray, spec, tol_mm: float = 1e-12) -> None:
    v_rel = np.ascontiguousarray(verts - np.asarray(spec.center_lps, dtype=np.float64), dtype=np.float64)
    st_fast: dict = {}
    st_leg: dict = {}
    g_fast = _evaluate_bore_and_wall_geometry(v_rel, faces, spec, _z_event_prune=True, _stats=st_fast)
    g_leg = _evaluate_bore_and_wall_geometry(v_rel, faces, spec, _z_event_prune=False, _stats=st_leg)
    for key in (
        "measured_min_bore_radius_mm",
        "measured_max_bore_radius_mm",
        "measured_min_radial_clearance_mm",
        "measured_max_radial_clearance_mm",
        "azimuthal_enclosure_deg",
        "measured_min_surrounding_wall_mm",
    ):
        vf, vl = g_fast[key], g_leg[key]
        assert (vf is None) == (vl is None), f"None mismatch on {key}: {vf} vs {vl}"
        if vf is not None and vl is not None:
            assert abs(vf - vl) <= tol_mm, f"Drift on {key}: fast={vf} vs oracle={vl} (tol={tol_mm})"


def test_sleeve_fit_qc_isolated_bore_and_defects_parity_le_1e12():
    spec = _default_spec()

    # Dense arch-merged collar (exercises _try_isolated_bore_fast_sweep)
    v_arch, f_arch = _make_arch_merged_collar(2.55, 4.55, 4.0, arch_extent_mm=32.0, n_seg=96, n_z_layers=20)
    _assert_slv_fast_eq_oracle(v_arch, f_arch, spec, tol_mm=1e-12)

    # 2-sleeve merged arch
    v_a1, f_a1 = _make_arch_merged_collar(2.55, 4.55, 4.0, arch_extent_mm=24.0, n_seg=64, n_z_layers=12)
    v_a2 = v_a1.copy()
    v_a2[:, 0] += 60.0
    v_2s, f_2s = _merge_meshes((v_a1, f_a1), (v_a2, f_a1))
    _assert_slv_fast_eq_oracle(v_2s, f_2s, spec, tol_mm=1e-12)
    spec_2 = _transform_spec(spec, np.eye(3), np.array([60.0, 0.0, 0.0]))
    _assert_slv_fast_eq_oracle(v_2s, f_2s, spec_2, tol_mm=1e-12)

    # Outer dimple, vertical slot, dog-leg slot, sloped base, tilted bore, conical bore
    def _dimple(iz, ia, th, zv):
        return 3.70 if (iz == 2 and ia == 11) else 4.55

    v_dimp, f_dimp = _make_annular_ring(
        2.55, 4.55, 4.0, n_seg=64, z_levels=(0.0, 1.875, 2.0, 2.125, 4.0), outer_r_fn=_dimple
    )
    _assert_slv_fast_eq_oracle(v_dimp, f_dimp, spec, tol_mm=1e-12)

    v_slot, f_slot = _make_slotted_c_ring(2.55, 4.55, 4.0, slot_width_mm=0.1, n_seg=72)
    _assert_slv_fast_eq_oracle(v_slot, f_slot, spec, tol_mm=1e-12)

    v_dl, f_dl = _make_dogleg_slot_ring(2.55, 4.55, 4.0, step_width_rad=0.05, n_seg=64)
    _assert_slv_fast_eq_oracle(v_dl, f_dl, spec, tol_mm=1e-12)

    v_slp, f_slp = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64)
    v_slp = v_slp.copy()
    bot = np.abs(v_slp[:, 2]) < 1e-9
    v_slp[bot, 2] += v_slp[bot, 0] * math.tan(math.radians(8.5))
    _assert_slv_fast_eq_oracle(v_slp, f_slp, spec, tol_mm=1e-12)

    rot_2 = Rotation.from_euler("y", 2.0, degrees=True).as_matrix()
    v_tilt, f_tilt = _make_annular_ring(2.58, 4.65, 4.6, n_seg=64, z_levels=(-0.3, 4.3))
    _assert_slv_fast_eq_oracle(v_tilt @ rot_2.T, f_tilt, spec, tol_mm=1e-12)

    v_cone, f_cone = _make_annular_ring(
        2.56, 4.92, 4.0, n_seg=64, z_levels=(0.0, 4.0), inner_r_fn=lambda iz, ia, th, zv: 2.56 + 0.36 * (zv / 4.0)
    )
    _assert_slv_fast_eq_oracle(v_cone, f_cone, spec, tol_mm=1e-12)

    # Detached concentric outer shell enclosing origin (must safely fall back to full sweep & match)
    v_in, f_in = _make_annular_ring(2.55, 3.80, 4.0, n_seg=48)
    v_out, f_out = _make_annular_ring(4.80, 5.50, 4.0, n_seg=48)
    v_det, f_det = _merge_meshes((v_in, f_in), (v_out, f_out))
    _assert_slv_fast_eq_oracle(v_det, f_det, spec, tol_mm=1e-12)

    # SE(3) 1000 mm invariance on dense arch-merged collar
    R = Rotation.from_euler("zyx", [41.0, -19.0, 27.0], degrees=True).as_matrix()
    t = np.array([750.0, -600.0, 450.0], dtype=np.float64)
    v_t = _apply_se3(v_arch, R, t)
    spec_t = _transform_spec(spec, R, t)
    q0 = evaluate_guide_sleeve_bore_fit_qc(v_arch, f_arch, spec, check_self_intersections=False)
    qt = evaluate_guide_sleeve_bore_fit_qc(v_t, f_arch, spec_t, check_self_intersections=False)
    assert qt.status == q0.status
    assert qt.failure_reasons == q0.failure_reasons
    assert abs(qt.measured_min_bore_radius_mm - q0.measured_min_bore_radius_mm) <= 1e-11
    assert abs(qt.measured_max_bore_radius_mm - q0.measured_max_bore_radius_mm) <= 1e-11
    assert abs(qt.measured_min_surrounding_wall_mm - q0.measured_min_surrounding_wall_mm) <= 1e-11


# ---------------------------------------------------------------------------
# 4. Signature purity, Python 3.9 AST & synthetic speedup guardrails
# ---------------------------------------------------------------------------


def test_public_signatures_and_py39_ast_and_speed():
    sig_pkg = inspect.signature(evaluate_guide_export_package_qc)
    assert "_skip_bore_indices" not in sig_pkg.parameters
    sig_slv = inspect.signature(evaluate_guide_sleeve_bore_fit_qc)
    assert "_z_event_prune" not in sig_slv.parameters
    assert "_stats" not in sig_slv.parameters

    owned = (
        ROOT / "ivn" / "guide_export_package_qc.py",
        ROOT / "ivn" / "sleeve_fit_qc.py",
        ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_export_package_step.py",
        Path(__file__).resolve(),
    )
    for path in owned:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))

    import time

    # Vectorized _check_bore_slice_2d completes 20 dense slices well under generous CI bound
    v_ann, f_ann = _make_annular_cylinder_mesh(r_in=2.55, r_out=4.55, height=6.0, n_seg=96)
    inp = _prep_slice_inputs(v_ann, f_ann)
    t0 = time.perf_counter()
    for z_s in np.linspace(0.3, 5.7, 20):
        assert _check_bore_slice_2d(float(z_s), r_capture=6.0, **inp) is not None
    assert (time.perf_counter() - t0) < 5.0

    # Dense 2-sleeve arch-merged collar sleeve_fit_qc completes well under generous CI bound
    v_a1, f_a1 = _make_arch_merged_collar(2.55, 4.55, 4.0, arch_extent_mm=24.0, n_seg=64, n_z_layers=16)
    v_a2 = v_a1.copy()
    v_a2[:, 0] += 60.0
    v_2s, f_2s = _merge_meshes((v_a1, f_a1), (v_a2, f_a1))
    spec1 = _default_spec()
    spec2 = _transform_spec(spec1, np.eye(3), np.array([60.0, 0.0, 0.0]))
    t1 = time.perf_counter()
    assert evaluate_guide_sleeve_bore_fit_qc(v_2s, f_2s, spec1, check_self_intersections=False).status == "PASS"
    assert evaluate_guide_sleeve_bore_fit_qc(v_2s, f_2s, spec2, check_self_intersections=False).status == "PASS"
    assert (time.perf_counter() - t1) < 10.0


# ---------------------------------------------------------------------------
# 5. Adversarial safety & parity regressions from pre-audit
# ---------------------------------------------------------------------------


def _make_open_tube(
    r: float,
    z_levels: Tuple[float, ...],
    *,
    n_seg: int = 24,
    inward: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    verts = [
        [r * math.cos(2.0 * math.pi * i / n_seg), r * math.sin(2.0 * math.pi * i / n_seg), zv]
        for zv in z_levels
        for i in range(n_seg)
    ]
    faces: List[List[int]] = []
    for iz in range(len(z_levels) - 1):
        b0, b1 = iz * n_seg, (iz + 1) * n_seg
        for i in range(n_seg):
            j = (i + 1) % n_seg
            if inward:
                faces.append([b0 + i, b1 + j, b0 + j])
                faces.append([b0 + i, b1 + i, b1 + j])
            else:
                faces.append([b0 + i, b0 + j, b1 + j])
                faces.append([b0 + i, b1 + j, b1 + i])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_stepped_seat_skip_never_masks_defective_or_unstepped_bores(tmp_path: Path):
    orig_impl = pkg_step._EVAL_EXPORT_PKG_QC_IMPL

    def _no_skip(*args, **kwargs):
        kwargs["_skip_bore_indices"] = frozenset()
        return orig_impl(*args, **kwargs)

    seat = SleeveSeatSpec(
        seat_diameter_mm=7.1,
        channel_diameter_mm=5.3,
        opening_side="coronal",
        shoulder_from_bottom_mm=3.5,
    )
    slv_cfg = [
        {
            "inner_diameter_mm": 3.0,
            "outer_diameter_mm": 8.0,
            "height_mm": 8.0,
            "offset_mm": 4.0,
            "bottom_center_lps": [0.0, 0.0, 0.0],
            "platform_lps": [0.0, 0.0, -4.0],
            "axis_lps": [0.0, 0.0, -1.0],
            "seat": seat,
        }
    ]

    # (a) Oversized plain bore (r=4.5) on stepped-seat metadata must FAIL with SLEEVE_BORE_RADIUS_MISMATCH
    v_over, f_over = _make_annular_cylinder_mesh(r_in=4.5, r_out=6.0, height=8.0, n_seg=72)
    res_over = _make_synthetic_guide_result(v_over, f_over, sleeves_cfg=slv_cfg, tmp_path=tmp_path)
    b_over = pkg_step.evaluate_guide_result_export_package_qc(res_over, case_tag="S3P7-OVR")
    with mock.patch.object(pkg_step, "_EVAL_EXPORT_PKG_QC_IMPL", side_effect=_no_skip):
        b_over_full = pkg_step.evaluate_guide_result_export_package_qc(res_over, case_tag="S3P7-OVR")
    assert b_over["overall_status"] == "FAIL"
    assert "SLEEVE_BORE_RADIUS_MISMATCH" in b_over["effective_failure_reasons"]
    _assert_pkg_bundles_identical(b_over, b_over_full)

    # (b) Un-stepped bore at seat radius (r=3.55 straight through) matches full evaluator bit-for-bit
    v_str, f_str = _make_annular_cylinder_mesh(r_in=3.55, r_out=5.5, height=8.0, n_seg=72)
    res_str = _make_synthetic_guide_result(v_str, f_str, sleeves_cfg=slv_cfg, tmp_path=tmp_path)
    b_str = pkg_step.evaluate_guide_result_export_package_qc(res_str, case_tag="S3P7-STR")
    with mock.patch.object(pkg_step, "_EVAL_EXPORT_PKG_QC_IMPL", side_effect=_no_skip):
        b_str_full = pkg_step.evaluate_guide_result_export_package_qc(res_str, case_tag="S3P7-STR")
    _assert_pkg_bundles_identical(b_str, b_str_full)

    # (c) Mixed overlapping stepped-seat metadata + plain bore matches full evaluator bit-for-bit
    v_dup, f_dup = _make_annular_cylinder_mesh(r_in=3.55, r_out=6.5, height=8.0, n_seg=72)
    slv_dup = [
        slv_cfg[0],
        {
            "inner_diameter_mm": 3.0,
            "outer_diameter_mm": 8.0,
            "height_mm": 8.0,
            "offset_mm": 4.0,
            "bottom_center_lps": [0.5, 0.0, 0.0],
            "platform_lps": [0.5, 0.0, -4.0],
            "axis_lps": [0.0, 0.0, -1.0],
            "seat": None,
        },
    ]
    res_dup = _make_synthetic_guide_result(v_dup, f_dup, sleeves_cfg=slv_dup, tmp_path=tmp_path)
    b_dup = pkg_step.evaluate_guide_result_export_package_qc(res_dup, case_tag="S3P7-DUP")
    with mock.patch.object(pkg_step, "_EVAL_EXPORT_PKG_QC_IMPL", side_effect=_no_skip):
        b_dup_full = pkg_step.evaluate_guide_result_export_package_qc(res_dup, case_tag="S3P7-DUP")
    _assert_pkg_bundles_identical(b_dup, b_dup_full)

    # (d) Boundary 0.5 * chan_d == expected_bore_r - max_bore_radius_error_mm must NOT skip
    thr = pkg_step.load_guide_export_package_qc_preset().profile("export")
    chan_d_eq = 2.0 * (3.55 - thr.max_bore_radius_error_mm)
    seat_eq = SleeveSeatSpec(
        seat_diameter_mm=7.1,
        channel_diameter_mm=chan_d_eq,
        opening_side="coronal",
        shoulder_from_bottom_mm=3.5,
    )
    v_eq, f_eq = _make_stepped_bore_cylinder_mesh(
        r_lower=0.5 * chan_d_eq, r_upper=3.55, r_out=5.5, z_shoulder=3.5, height=8.0, n_seg=72
    )
    res_eq = _make_synthetic_guide_result(
        v_eq, f_eq, sleeves_cfg=[dict(slv_cfg[0], seat=seat_eq)], tmp_path=tmp_path
    )
    with mock.patch.object(pkg_qc, "_evaluate_sleeve_bore", wraps=pkg_qc._evaluate_sleeve_bore) as spy_b:
        pkg_step.evaluate_guide_result_export_package_qc(res_eq, case_tag="S3P7-BEQ")
        assert spy_b.call_count >= 1

    # (e) Monkeypatching pkg_qc._evaluate_guide_export_package_qc_impl cannot hijack public API
    with mock.patch.object(
        pkg_qc, "_evaluate_guide_export_package_qc_impl", side_effect=RuntimeError("HIJACKED")
    ):
        got_pub = pkg_qc.evaluate_guide_export_package_qc(
            v_str,
            f_str,
            embossed_label=b_str["qc"].embossed_label,
            sleeve_bom=b_str["qc"].sleeve_bom,
            thresholds=b_str["qc"].thresholds,
            case_id="S3P7-STR",
        )
        assert got_pub.manifest_sha256 == b_str["manifest_sha256"]

    # (f) Invalid _skip_bore_indices raises GuideExportPackageError (fail-closed)
    for bad_skip in ("0", {0}, frozenset({True}), frozenset({1})):
        with pytest.raises(pkg_qc.GuideExportPackageError):
            pkg_qc._evaluate_guide_export_package_qc_impl(
                v_str,
                f_str,
                embossed_label=b_str["qc"].embossed_label,
                sleeve_bom=b_str["qc"].sleeve_bom,
                thresholds=b_str["qc"].thresholds,
                case_id="S3P7-BAD",
                _skip_bore_indices=bad_skip,  # type: ignore[arg-type]
            )


def test_check_bore_slice_2d_dense_and_partial_multicomponent():
    v_d, f_d = _make_annular_cylinder_mesh(r_in=2.55, r_out=4.55, height=6.0, n_seg=600)
    v_d2, f_d2 = _make_annular_cylinder_mesh(r_in=5.0, r_out=5.5, height=6.0, n_seg=400)
    f_part = f_d2[: len(f_d2) // 4]
    vm, fm = _merge_disjoint_meshes([(v_d, f_d), (v_d2, f_part)])
    cl = np.concatenate((np.zeros(len(f_d), dtype=np.int64), np.ones(len(f_part), dtype=np.int64)))
    inp = _prep_slice_inputs(vm, fm, comp_labels=cl)
    got = _check_bore_slice_2d(2.31, r_capture=8.0, **inp)
    ref = _scalar_check_bore_slice_2d_ref(2.31, r_capture=8.0, **inp)
    assert got is not None and ref is not None
    assert got[0] == ref[0] and got[1] == ref[1]
    assert abs(got[2] - ref[2]) <= 1e-12
    assert abs(got[3] - ref[3]) <= 1e-12


def test_sleeve_fit_qc_adversarial_fast_split_jordan_subnormal_and_topocache():
    import gc
    from ivn import sleeve_fit_qc as slv_qc

    spec = _default_spec()
    z_sneaky = (-1.0, 0.04, 0.3, 0.5, 0.7, 1.0, 2.0, 3.0, 3.96, 5.0)
    v_in, f_in = _make_open_tube(2.55, z_sneaky, n_seg=24, inward=True)
    v_out, f_out = _make_open_tube(5.20, z_sneaky, n_seg=24, inward=False)

    # 1. Outer defects strictly between the 5 probe heights must NEVER bypass full sweep
    keep_band = np.array([not (0.49 < v_out[tri, 2].mean() < 0.71) for tri in f_out])
    keep_win = np.array(
        [not (0.49 < v_out[tri, 2].mean() < 0.71 and v_out[tri, 0].mean() > 4.0) for tri in f_out]
    )
    v_cw53, f_cw53 = _make_open_tube(5.30, (0.5, 0.7), n_seg=24, inward=True)
    drop_idx = next(i for i, tri in enumerate(f_out) if 0.49 < v_out[tri, 2].mean() < 0.71)
    f_out_miss1 = np.delete(f_out, drop_idx, axis=0)
    f_out_flip1 = f_out.copy()
    f_out_flip1[drop_idx] = f_out_flip1[drop_idx, [0, 2, 1]]

    for v_pair, f_pair in (
        _merge_meshes((v_in, f_in), (v_out, f_out[keep_band])),
        _merge_meshes((v_in, f_in), (v_out, f_out[keep_win])),
        _merge_meshes((v_in, f_in), (v_out, f_out_miss1)),
        _merge_meshes((v_in, f_in), (v_out, f_out_flip1)),
    ):
        _assert_slv_fast_eq_oracle(v_pair, f_pair, spec, tol_mm=1e-12)

    v_tmp, f_tmp = _merge_meshes((v_in, f_in), (v_out, f_out))
    v_3, f_3 = _merge_meshes((v_tmp, f_tmp), (v_cw53, f_cw53))
    _assert_slv_fast_eq_oracle(v_3, f_3, spec, tol_mm=1e-12)

    # 2. Inverted-normal CCW outer loop must NOT trigger jordan_ok / all_exit_covered=True
    v_icw, f_icw = _make_open_tube(2.55, (-1.0, 5.0), n_seg=32, inward=True)
    v_occw, f_occw = _make_open_tube(4.55, (-1.0, 5.0), n_seg=32, inward=False)
    vm_inv, fm_inv = _merge_meshes((v_icw, f_icw), (v_occw, f_occw))
    pa, pb, pc = vm_inv[fm_inv[:, 0]], vm_inv[fm_inv[:, 1]], vm_inv[fm_inv[:, 2]]
    fn = np.cross(pb - pa, pc - pa)
    n2_hack = (fn / np.linalg.norm(fn, axis=1, keepdims=True))[:, :2].copy()
    n2_hack[len(f_icw) :] *= -1.0
    r_enc = (spec.outer_diameter_mm / 2.0 + spec.max_radial_fit_clearance_mm) + max(
        2.0 * spec.min_surrounding_wall_mm, spec.outer_diameter_mm / 2.0
    )
    res_inv = slv_qc._slice_plane_polar_analysis(
        vm_inv[:, :2], vm_inv[:, 2], fm_inv, n2_hack, np.arange(len(fm_inv), dtype=np.int64),
        2.0, _compact=True, _r_enc_lb=r_enc, _r_wall_ub=2.5,
    )
    assert not res_inv.get("all_exit_covered", False)
    assert res_inv.get("wall_params") is None

    # 3. Subnormal dz produces zero NaNs in compact single-slice and slab-shared paths
    v_sub, f_sub = _make_annular_ring(2.55, 4.55, 4.0, n_seg=16, z_levels=(0.0, 1e-312, 4.0))
    pa_s, pb_s, pc_s = v_sub[f_sub[:, 0]], v_sub[f_sub[:, 1]], v_sub[f_sub[:, 2]]
    fn_s = np.cross(pb_s - pa_s, pc_s - pa_s)
    l_s = np.linalg.norm(fn_s, axis=1, keepdims=True)
    n2_sub = np.where(l_s > 0.0, fn_s / np.where(l_s > 0.0, l_s, 1.0), 0.0)[:, :2]
    act_sub = np.arange(len(f_sub), dtype=np.int64)
    rc = slv_qc._slice_plane_polar_analysis(
        v_sub[:, :2], v_sub[:, 2], f_sub, n2_sub, act_sub, 0.0, _compact=True
    )
    rl = slv_qc._slice_plane_polar_analysis_legacy(v_sub[:, :2], v_sub[:, 2], f_sub, n2_sub, act_sub, 0.0)
    assert len(rc["loops"]) == len(rl["loops"])
    for lc, ll in zip(rc["loops"], rl["loops"]):
        assert math.isfinite(lc["r_min"]) and math.isfinite(lc["area"])
        assert lc["winding"] == ll["winding"]
        assert abs(lc["r_min"] - ll["r_min"]) <= 1e-12
    rs = slv_qc._slice_slab_shared_compact(
        v_sub[:, :2], v_sub[:, 2], f_sub, n2_sub, act_sub, 0.5e-312, 0.2e-312, 0.8e-312
    )
    assert rs is not None
    for rh in rs:
        assert all(math.isfinite(lp["r_min"]) and math.isfinite(lp["area"]) for lp in rh["loops"])

    # 4. _topo_cache immune to in-place mutation and distinct-mesh GC reuse
    v1, f1 = _make_annular_ring(2.55, 4.55, 4.0, n_seg=24)
    v2, f2 = _make_annular_ring(3.10, 5.20, 4.0, n_seg=24)
    z1, q1 = v1[:, 2].copy(), v1[:, :2].copy()
    fn1 = np.cross(v1[f1[:, 1]] - v1[f1[:, 0]], v1[f1[:, 2]] - v1[f1[:, 0]])
    n2_1 = (fn1 / np.linalg.norm(fn1, axis=1, keepdims=True))[:, :2].copy()
    act1 = np.arange(len(f1), dtype=np.int64)
    tc: List = [None]
    slv_qc._slice_plane_polar_analysis(q1, z1, f1, n2_1, act1, 2.0, _compact=True, _topo_cache=tc)
    q1[:] = v2[:, :2]
    rb = slv_qc._slice_plane_polar_analysis(q1, z1, f1, n2_1, act1, 2.0, _compact=True, _topo_cache=tc)
    rb_ref = slv_qc._slice_plane_polar_analysis(q1, z1, f1, n2_1, act1, 2.0, _compact=True, _topo_cache=None)
    assert abs(rb["loops"][0]["r_min"] - rb_ref["loops"][0]["r_min"]) <= 1e-12
    del v1, f1, q1, z1, n2_1
    gc.collect()
    z2, q2 = v2[:, 2].copy(), v2[:, :2].copy()
    fn2 = np.cross(v2[f2[:, 1]] - v2[f2[:, 0]], v2[f2[:, 2]] - v2[f2[:, 0]])
    n2_2 = (fn2 / np.linalg.norm(fn2, axis=1, keepdims=True))[:, :2].copy()
    rc2 = slv_qc._slice_plane_polar_analysis(q2, z2, f2, n2_2, act1, 2.0, _compact=True, _topo_cache=tc)
    rc2_ref = slv_qc._slice_plane_polar_analysis(q2, z2, f2, n2_2, act1, 2.0, _compact=True, _topo_cache=None)
    assert abs(rc2["loops"][0]["r_min"] - rc2_ref["loops"][0]["r_min"]) <= 1e-12

    # 5. _wall_pairs_for_inner_vs_outer handles non-monotonic v_in from sub-1e-11 overlap
    u_ov = np.array([-math.pi, -0.5, 0.0, -4e-12, 0.5], dtype=np.float64)
    v_ov = np.array([-0.5, 2e-11, 1e-11, 0.5, math.pi], dtype=np.float64)
    d1_ov = np.array([2.5, 1.5, 2.5, 2.5, 2.5], dtype=np.float64)
    p1_ov = np.array([-1.5, -0.25, 0.0, 0.25, 1.5], dtype=np.float64)
    o_ov = (
        np.array([5e-12]), np.array([0.4]), np.array([4.5]), np.array([0.2]),
        np.array([4.5]), np.array([0.0]), np.array([4.5]), np.array([2.0]), np.array([9.0]),
    )
    r_ov = slv_qc._wall_pairs_for_inner_vs_outer(u_ov, v_ov, d1_ov, p1_ov, o_ov)
    assert r_ov is not None
    assert 1.5 in r_ov[0].tolist()


# ---------------------------------------------------------------------------
# 6. S3-PERF-7 R2 regressions: Opus P1-1 (missing counterbore / undersized seat),
#    P3-2 (coronal & apical never-mask coverage), and P3-1 (independent analytic ground truth)
# ---------------------------------------------------------------------------


def _make_necked_stepped_bore_mesh(
    *,
    r_ch: float,
    r_neck: float,
    r_seat: float,
    r_out: float,
    z_levels: Tuple[float, ...],
    inner_radii: Tuple[float, ...],
    n_seg: int = 72,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a watertight stepped bore mesh with arbitrary inner radius profile across z_levels."""
    assert len(z_levels) == len(inner_radii) >= 2
    n_z = len(z_levels)
    verts: List[List[float]] = []
    # Inner rings [0 .. n_z - 1], then outer rings [0 .. n_z - 1]
    for iz, zv in enumerate(z_levels):
        ri = inner_radii[iz]
        for k in range(n_seg):
            th = 2.0 * math.pi * k / n_seg
            verts.append([ri * math.cos(th), ri * math.sin(th), zv])
    off_out = n_z * n_seg
    for zv in z_levels:
        for k in range(n_seg):
            th = 2.0 * math.pi * k / n_seg
            verts.append([r_out * math.cos(th), r_out * math.sin(th), zv])

    faces: List[List[int]] = []
    for iz in range(n_z - 1):
        b0 = iz * n_seg
        b1 = (iz + 1) * n_seg
        o0 = off_out + b0
        o1 = off_out + b1
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            # Inner wall (inward-facing toward axis)
            faces.append([b0 + k, b1 + kn, b0 + kn])
            faces.append([b0 + k, b1 + k, b1 + kn])
            # Outer wall (outward-facing away from axis)
            faces.append([o0 + k, o0 + kn, o1 + kn])
            faces.append([o0 + k, o1 + kn, o1 + k])

    # Bottom cap (normal -z) and top cap (normal +z)
    top_i = (n_z - 1) * n_seg
    top_o = off_out + top_i
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        faces.append([k, kn, off_out + kn])
        faces.append([k, off_out + kn, off_out + k])
        faces.append([top_i + k, top_o + kn, top_i + kn])
        faces.append([top_i + k, top_o + k, top_o + kn])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


@pytest.mark.parametrize("opening_side", ["coronal", "apical"])
@pytest.mark.parametrize(
    "case_name,mesh_kind",
    [
        ("straight_channel_r_2_65_missing_counterbore", "straight_265"),
        ("straight_narrow_r_2_0", "straight_200"),
        ("stepped_undersized_seat_2_0_lt_channel_2_65", "stepped_200_265"),
    ],
)
def test_stepped_seat_skip_never_skips_missing_counterbore_or_undersized_seat(
    opening_side: str, case_name: str, mesh_kind: str, tmp_path: Path
):
    """Opus P1-1 / P3-2 regression: missing counterbore and undersized seat (r <= channel r)
    MUST NOT skip _evaluate_sleeve_bore and MUST keep exact FAIL + SLEEVE_BORE_RADIUS_MISMATCH
    + identical manifest_sha256 vs the full evaluator."""
    r_seat_meta = 3.55
    r_ch_meta = 2.65
    if mesh_kind == "straight_265":
        v, f = _make_annular_cylinder_mesh(r_in=2.65, r_out=5.5, height=8.0, n_seg=72)
    elif mesh_kind == "straight_200":
        v, f = _make_annular_cylinder_mesh(r_in=2.0, r_out=5.5, height=8.0, n_seg=72)
    else:
        r_low, r_hi = (r_ch_meta, 2.0) if opening_side == "coronal" else (2.0, r_ch_meta)
        v, f = _make_stepped_bore_cylinder_mesh(
            r_lower=r_low, r_upper=r_hi, r_out=5.5, z_shoulder=3.5, height=8.0, n_seg=72
        )

    seat = SleeveSeatSpec(
        seat_diameter_mm=2.0 * r_seat_meta,
        channel_diameter_mm=2.0 * r_ch_meta,
        opening_side=opening_side,
        shoulder_from_bottom_mm=3.5,
    )
    slv_cfg = [
        {
            "inner_diameter_mm": 3.0,
            "outer_diameter_mm": 8.0,
            "height_mm": 8.0,
            "offset_mm": 4.0,
            "bottom_center_lps": [0.0, 0.0, 0.0],
            "platform_lps": [0.0, 0.0, -4.0],
            "axis_lps": [0.0, 0.0, -1.0],
            "seat": seat,
        }
    ]
    res = _make_synthetic_guide_result(v, f, sleeves_cfg=slv_cfg, tmp_path=tmp_path)

    with mock.patch.object(pkg_qc, "_evaluate_sleeve_bore", wraps=pkg_qc._evaluate_sleeve_bore) as spy_bore:
        b_skip = pkg_step.evaluate_guide_result_export_package_qc(res, case_tag="S3P7-R2")
        assert spy_bore.call_count >= 1, f"{case_name} ({opening_side}) must NOT skip _evaluate_sleeve_bore"

    orig_impl = pkg_step._EVAL_EXPORT_PKG_QC_IMPL

    def _no_skip(*args, **kwargs):
        kwargs["_skip_bore_indices"] = frozenset()
        return orig_impl(*args, **kwargs)

    with mock.patch.object(pkg_step, "_EVAL_EXPORT_PKG_QC_IMPL", side_effect=_no_skip):
        b_full = pkg_step.evaluate_guide_result_export_package_qc(res, case_tag="S3P7-R2")

    assert b_skip["overall_status"] == "FAIL"
    assert "SLEEVE_BORE_RADIUS_MISMATCH" in b_skip["effective_failure_reasons"]
    _assert_pkg_bundles_identical(b_skip, b_full)


@pytest.mark.parametrize("opening_side", ["coronal", "apical"])
def test_stepped_seat_skip_catches_off_midplane_neck_and_duplicate_bore_and_se3_valid_skip(
    opening_side: str, tmp_path: Path
):
    """Covers (1) an off-midplane undersized neck inside the seat slab while the seat midplane
    is nominal (proves slab lower bound blocks skip), (2) duplicate-bore interaction with missing
    counterbore, and (3) valid stepped bore under SE(3) 1000 mm transform STILL skips cleanly."""
    r_seat = 3.55
    r_ch = 2.65
    seat = SleeveSeatSpec(
        seat_diameter_mm=2.0 * r_seat,
        channel_diameter_mm=2.0 * r_ch,
        opening_side=opening_side,
        shoulder_from_bottom_mm=3.5,
    )
    slv_base = {
        "inner_diameter_mm": 3.0,
        "outer_diameter_mm": 8.0,
        "height_mm": 8.0,
        "offset_mm": 4.0,
        "bottom_center_lps": [0.0, 0.0, 0.0],
        "platform_lps": [0.0, 0.0, -4.0],
        "axis_lps": [0.0, 0.0, -1.0],
        "seat": seat,
    }
    orig_impl = pkg_step._EVAL_EXPORT_PKG_QC_IMPL

    def _no_skip(*args, **kwargs):
        kwargs["_skip_bore_indices"] = frozenset()
        return orig_impl(*args, **kwargs)

    # (1) Nominal seat at midplane, but narrow neck (r=2.40 < r_ch=2.65) inside seat slab away from midplane
    if opening_side == "coronal":
        z_lvls = (0.0, 3.5, 4.1, 4.4, 4.7, 8.0)
        r_prof = (2.65, 2.65, 3.55, 2.40, 3.55, 3.55)
    else:
        z_lvls = (0.0, 2.3, 2.6, 2.9, 3.5, 8.0)
        r_prof = (3.55, 3.55, 2.40, 3.55, 2.65, 2.65)
    v_nk, f_nk = _make_necked_stepped_bore_mesh(
        r_ch=r_ch, r_neck=2.40, r_seat=r_seat, r_out=5.5, z_levels=z_lvls, inner_radii=r_prof, n_seg=72
    )
    res_nk = _make_synthetic_guide_result(v_nk, f_nk, sleeves_cfg=[slv_base], tmp_path=tmp_path)
    with mock.patch.object(pkg_qc, "_evaluate_sleeve_bore", wraps=pkg_qc._evaluate_sleeve_bore) as spy_nk:
        b_nk = pkg_step.evaluate_guide_result_export_package_qc(res_nk, case_tag="S3P7-NECK")
        assert spy_nk.call_count >= 1
    with mock.patch.object(pkg_step, "_EVAL_EXPORT_PKG_QC_IMPL", side_effect=_no_skip):
        b_nk_full = pkg_step.evaluate_guide_result_export_package_qc(res_nk, case_tag="S3P7-NECK")
    _assert_pkg_bundles_identical(b_nk, b_nk_full)

    # (2) Missing-counterbore straight r=2.65 bore overlapping a plain sleeve -> must NOT alter 1-to-1 assignment
    v_mc, f_mc = _make_annular_cylinder_mesh(r_in=2.65, r_out=6.5, height=8.0, n_seg=72)
    slv_dup = [
        slv_base,
        {
            "inner_diameter_mm": 3.0,
            "outer_diameter_mm": 8.0,
            "height_mm": 8.0,
            "offset_mm": 4.0,
            "bottom_center_lps": [0.2, 0.0, 0.0],
            "platform_lps": [0.2, 0.0, -4.0],
            "axis_lps": [0.0, 0.0, -1.0],
            "seat": None,
        },
    ]
    res_dup = _make_synthetic_guide_result(v_mc, f_mc, sleeves_cfg=slv_dup, tmp_path=tmp_path)
    with mock.patch.object(pkg_qc, "_evaluate_sleeve_bore", wraps=pkg_qc._evaluate_sleeve_bore) as spy_dup:
        b_dup = pkg_step.evaluate_guide_result_export_package_qc(res_dup, case_tag="S3P7-DUP2")
        assert any(c.args[0]["site_id"] == "SLV-1" for c in spy_dup.call_args_list)
    with mock.patch.object(pkg_step, "_EVAL_EXPORT_PKG_QC_IMPL", side_effect=_no_skip):
        b_dup_full = pkg_step.evaluate_guide_result_export_package_qc(res_dup, case_tag="S3P7-DUP2")
    _assert_pkg_bundles_identical(b_dup, b_dup_full)

    # (3) Valid stepped bore under 1000 mm SE(3) rigid transform STILL skips cleanly and matches full path
    r_low, r_hi = (r_ch, r_seat) if opening_side == "coronal" else (r_seat, r_ch)
    v_ok, f_ok = _make_stepped_bore_cylinder_mesh(
        r_lower=r_low, r_upper=r_hi, r_out=5.5, z_shoulder=3.5, height=8.0, n_seg=72
    )
    R = Rotation.from_euler("zyx", [29.0, -17.0, 31.0], degrees=True).as_matrix()
    t = np.array([700.0, -550.0, 480.0], dtype=np.float64)
    v_ok_t = np.ascontiguousarray(v_ok @ R.T + t[None, :], dtype=np.float64)
    bot_t = (R @ np.array([0.0, 0.0, 0.0]) + t).tolist()
    plt_t = (R @ np.array([0.0, 0.0, -4.0]) + t).tolist()
    ax_t = (R @ np.array([0.0, 0.0, -1.0])).tolist()
    slv_t = [dict(slv_base, bottom_center_lps=bot_t, platform_lps=plt_t, axis_lps=ax_t)]
    res_ok_t = _make_synthetic_guide_result(v_ok_t, f_ok, sleeves_cfg=slv_t, tmp_path=tmp_path)
    with mock.patch.object(pkg_qc, "_evaluate_sleeve_bore", wraps=pkg_qc._evaluate_sleeve_bore) as spy_ok:
        b_ok = pkg_step.evaluate_guide_result_export_package_qc(res_ok_t, case_tag="S3P7-SE3")
        assert spy_ok.call_count == 0
    with mock.patch.object(pkg_step, "_EVAL_EXPORT_PKG_QC_IMPL", side_effect=_no_skip):
        b_ok_full = pkg_step.evaluate_guide_result_export_package_qc(res_ok_t, case_tag="S3P7-SE3")
    assert b_ok["overall_status"] == "UNKNOWN"
    assert b_ok["adapter_reasons"] == ("STEPPED_SEAT_ENGINE_UNSUPPORTED",)
    _assert_pkg_bundles_identical(b_ok, b_ok_full)


def test_min_dist_origin_to_clipped_tris_2d_analytic():
    # (a) Horizontal triangle piercing z-axis inside [1.0, 3.0] -> exact 0.0
    v_p = np.array([[-1.0, -1.0, 2.0], [2.0, -1.0, 2.0], [0.0, 2.0, 2.0]], dtype=np.float64)
    f_p = np.array([[0, 1, 2]], dtype=np.int64)
    assert pkg_step._min_dist_origin_to_clipped_tris_2d(v_p[:, 0], v_p[:, 1], v_p[:, 2], f_p, 1.0, 3.0) == 0.0
    # Same triangle strictly outside [1.0, 3.0] -> inf
    v_out = v_p.copy()
    v_out[:, 2] = 4.0
    f_empty = np.zeros((0, 3), dtype=np.int64)
    assert math.isinf(
        pkg_step._min_dist_origin_to_clipped_tris_2d(v_out[:, 0], v_out[:, 1], v_out[:, 2], f_empty, 1.0, 3.0)
    )
    # (b) Slanted triangle approaching x=0 along z: (2, -1, 0), (2, 1, 0), (5, 0, 6)
    # At z=2.0 (t=1/3 on edges to apex), x = 2 + (1/3)*(5-2) = 3.0; closest point in [2.0, 4.0] is (3, 0, 2) -> 3.0
    v_s = np.array([[2.0, -1.0, 0.0], [2.0, 1.0, 0.0], [5.0, 0.0, 6.0]], dtype=np.float64)
    d_s = pkg_step._min_dist_origin_to_clipped_tris_2d(v_s[:, 0], v_s[:, 1], v_s[:, 2], f_p, 2.0, 4.0)
    assert abs(d_s - 3.0) <= 1e-12
    # (c) Vertical triangle at x=2.5 spanning y=[-1, 1], z=[0, 5] -> exact 2.5
    v_v = np.array([[2.5, -1.0, 0.0], [2.5, 1.0, 0.0], [2.5, 0.0, 5.0]], dtype=np.float64)
    d_v = pkg_step._min_dist_origin_to_clipped_tris_2d(v_v[:, 0], v_v[:, 1], v_v[:, 2], f_p, 1.0, 3.0)
    assert abs(d_v - 2.5) <= 1e-12


def _independent_exact_tri_axis_min_radius(verts: np.ndarray, faces: np.ndarray, z_lo: float, z_hi: float) -> float:
    """Pure-Python Sutherland-Hodgman slab clip + origin-to-convex-edge distance (independent of QC modules)."""
    best = math.inf
    for tri in faces:
        poly = [(float(verts[i, 0]), float(verts[i, 1]), float(verts[i, 2])) for i in tri]
        for bound, keep_ge in ((z_lo, True), (z_hi, False)):
            nxt: List[Tuple[float, float, float]] = []
            n_p = len(poly)
            for k in range(n_p):
                a, b = poly[k], poly[(k + 1) % n_p]
                in_a = (a[2] >= bound) if keep_ge else (a[2] <= bound)
                in_b = (b[2] >= bound) if keep_ge else (b[2] <= bound)
                if in_a:
                    nxt.append(a)
                if in_a != in_b:
                    t = (bound - a[2]) / (b[2] - a[2])
                    nxt.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), bound))
            poly = nxt
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        for k in range(len(poly)):
            ax, ay = poly[k][0], poly[k][1]
            bx, by = poly[(k + 1) % len(poly)][0], poly[(k + 1) % len(poly)][1]
            ex, ey = bx - ax, by - ay
            e2 = ex * ex + ey * ey
            t = 0.0 if e2 == 0.0 else max(0.0, min(1.0, -(ax * ex + ay * ey) / e2))
            d = math.hypot(ax + t * ex, ay + t * ey)
            if d < best:
                best = d
    return best


def test_sleeve_fit_qc_independent_analytic_ground_truth():
    """Opus P3-1: compare evaluate_guide_sleeve_bore_fit_qc directly against closed-form
    analytic polygon formulas and an independent Sutherland-Hodgman triangle-to-axis reference,
    without relying on _z_event_prune=False."""
    spec = _default_spec()
    r_sleeve_out = 0.5 * spec.outer_diameter_mm
    r_in = 2.55
    r_out = 4.55
    n_seg = 64

    # 1. Exact closed-form regular n-gon annular ring (identity + 1000 mm SE(3) rigid transform)
    v_ring, f_ring = _make_annular_ring(r_in, r_out, 4.0, n_seg=n_seg)
    cos_half = math.cos(math.pi / n_seg)
    exp_r_min = r_in * cos_half
    exp_r_max = r_in
    exp_wall_min = (r_out - r_in) * cos_half

    R = Rotation.from_euler("zyx", [33.0, -21.0, 17.0], degrees=True).as_matrix()
    t = np.array([720.0, -610.0, 490.0], dtype=np.float64)
    for vv, ss in ((v_ring, spec), (_apply_se3(v_ring, R, t), _transform_spec(spec, R, t))):
        q = evaluate_guide_sleeve_bore_fit_qc(vv, f_ring, ss, check_self_intersections=False)
        assert q.status == "PASS"
        assert abs(q.measured_min_bore_radius_mm - exp_r_min) <= 1e-12
        assert abs(q.measured_max_bore_radius_mm - exp_r_max) <= 1e-12
        assert abs(q.measured_min_radial_clearance_mm - (exp_r_min - r_sleeve_out)) <= 1e-12
        assert abs(q.measured_max_radial_clearance_mm - (exp_r_max - r_sleeve_out)) <= 1e-12
        assert abs(q.measured_min_surrounding_wall_mm - exp_wall_min) <= 1e-12

    # 2. Arch-merged collar with deterministic inward vertex bulge + independent triangle-to-axis oracle
    v_arch, f_arch = _make_arch_merged_collar(
        r_in, r_out, 4.0, arch_extent_mm=28.0, n_seg=64, n_z_layers=10
    )
    v_arch = v_arch.copy()
    radii = np.hypot(v_arch[:, 0], v_arch[:, 1])
    inner_mid = np.flatnonzero((np.abs(radii - r_in) < 1e-6) & (v_arch[:, 2] > 1.0) & (v_arch[:, 2] < 3.0))
    bulge_idx = int(inner_mid[len(inner_mid) // 3])
    v_arch[bulge_idx, :2] *= 2.515 / float(radii[bulge_idx])
    q_arch = evaluate_guide_sleeve_bore_fit_qc(v_arch, f_arch, spec, check_self_intersections=False)
    ind_r_min = _independent_exact_tri_axis_min_radius(v_arch, f_arch, 0.0, 4.0)
    assert abs(q_arch.measured_min_bore_radius_mm - ind_r_min) <= 1e-12
    assert abs(q_arch.measured_max_bore_radius_mm - r_in) <= 1e-12
    assert abs(q_arch.measured_min_radial_clearance_mm - (ind_r_min - r_sleeve_out)) <= 1e-12
