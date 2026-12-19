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
        ax, ay, bx, by, ex, ey, r_seg_b, nx_b, ny_b, fi_b, cid_b = seg_list[best_s]
        nxy_b = math.hypot(nx_b, ny_b)
        if nxy_b <= 1e-12 or -(nx_b * dx + ny_b * dy) / nxy_b <= 1e-6:
            return None
        if slice_bore_cid is None:
            slice_bore_cid = cid_b
        elif cid_b != slice_bore_cid:
            return None
        if comp_labels is not None:
            hit_cids = set()
            for ax, ay, bx, by, ex, ey, _rs, nx_o, ny_o, _fi, cid_o in seg_list:
                if cid_o == slice_bore_cid:
                    continue
                cA = ax * dy - ay * dx
                cB = bx * dy - by * dx
                if (cA > 0.0) == (cB > 0.0):
                    continue
                s_val = cA / (cA - cB)
                t_hit = (ax + s_val * ex) * dx + (ay + s_val * ey) * dy
                if best_t + 1e-9 < t_hit <= r_capture and -(nx_o * dx + ny_o * dy) > 0.0:
                    hit_cids.add(cid_o)
            for cid_o in hit_cids:
                other_inward_ang[cid_o] = other_inward_ang.get(cid_o, 0.0) + d_w
        chosen.append((fi_b, ax, ay, bx, by, ex, ey, r_seg_b))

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
