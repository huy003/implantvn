"""Wave 22 Slice A (#192 REAL-CASE-PRINT-PERF + #191 P2-1) exactness & regression tests.

Verifies bitwise `==` equivalence between frozen pre-Wave22 baseline implementations
and the accelerated exact implementations in `ivn/print_model.py`:
- A-1 (A4): batched `-n_hat` BVH with `pad = 1e-6 mm` on flat-base slabs with > 5 mm edges
- A-2 (A1): 2-level AABB super-box prefilter (`group_size=32`, `batch_size=256`) on axis-aligned `±0.0` rays
- A-3 (A2): per-leaf scalar-`r` KD + CSR `sample -> leaves` candidate generator
- A-4 (A3): in-batch `csgraph.dijkstra` detour prefilter with zero-length edge preservation & `±1e-9` tie fallback
- SE(3) + 1000 mm translation invariance
- A-5 (#191 P2-1): `\\A...\\Z` anchoring in `multi_implant_step._BRIDGE_PRESET_TOKEN_RE` (zero-echo rejection of trailing `\\n`)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))

from ImplantVNLib.logic import multi_implant_step as multi  # noqa: E402
from ivn import mesh_offset  # noqa: E402
from ivn import print_model as pm  # noqa: E402


# ---------------------------------------------------------------------------
# Frozen pre-Wave22 baseline copies (verbatim from main @ 4b9836ff)
# ---------------------------------------------------------------------------

def _old_opposing_sheet_min_distance(
    v_rel: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    upper_bound_mm: float,
) -> float:
    """Frozen pre-Wave22 `_opposing_sheet_min_distance` (main @ 4b9836ff)."""
    m = len(faces)
    if m < 4 or not math.isfinite(upper_bound_mm) or upper_bound_mm <= 1e-6:
        return upper_bound_mm

    v0 = v_rel[faces[:, 0]]
    v1 = v_rel[faces[:, 1]]
    v2 = v_rel[faces[:, 2]]
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)
    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    cross_2a = np.cross(v1 - v0, v2 - v0)
    v_norms = pm._vertex_area_normals(v_rel, faces, cross_2a)

    nv64 = np.int64(len(v_rel))
    uniq_v = np.unique(faces)
    e_u = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2])).astype(np.int64, copy=False)
    e_w = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0])).astype(np.int64, copy=False)
    e_f = np.tile(np.arange(m, dtype=np.int64), 3)
    e_lo = np.minimum(e_u, e_w)
    e_hi = np.maximum(e_u, e_w)
    e_key = e_lo * nv64 + e_hi
    e_ord = np.argsort(e_key, kind="mergesort")
    ek_s = e_key[e_ord]
    ef_s = e_f[e_ord]
    eu_s = e_lo[e_ord]
    ew_s = e_hi[e_ord]
    first_mask = np.empty(len(ek_s), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = ek_s[1:] != ek_s[:-1]
    first_idx = np.flatnonzero(first_mask)
    next_idx = np.minimum(first_idx + 1, len(ek_s) - 1)
    has_second = (first_idx + 1 < len(ek_s)) & (ek_s[next_idx] == ek_s[first_idx])
    ue_u = eu_s[first_idx]
    ue_w = ew_s[first_idx]
    ue_fa = ef_s[first_idx]
    ue_fb = np.where(has_second, ef_s[next_idx], ue_fa)
    ue_diff = v_rel[ue_w] - v_rel[ue_u]
    ue_len = np.linalg.norm(ue_diff, axis=1)

    n_v = len(uniq_v)
    n_e = len(ue_u)
    subdiv_thresh = max(0.5 * upper_bound_mm, 1.0)
    long_e_idx = np.flatnonzero(ue_len > subdiv_thresh)
    extra_pts_list: List[np.ndarray] = []
    extra_v_list: List[np.ndarray] = []
    extra_na_list: List[np.ndarray] = []
    extra_nb_list: List[np.ndarray] = []
    for ei in long_e_idx:
        elen = float(ue_len[ei])
        n_steps = min(8, max(2, int(math.ceil(elen / subdiv_thresh))))
        fracs = np.arange(1, n_steps + 1, dtype=np.float64) / float(n_steps + 1)
        fracs = fracs[np.abs(fracs - 0.5) > 1e-12]
        if len(fracs) == 0:
            continue
        u_i = int(ue_u[ei])
        w_i = int(ue_w[ei])
        extra_pts_list.append(v_rel[u_i][None, :] + fracs[:, None] * ue_diff[ei][None, :])
        extra_v_list.append(np.broadcast_to(np.array([[u_i, w_i, -1]], dtype=np.int64), (len(fracs), 3)).copy())
        extra_na_list.append(np.broadcast_to(face_normals[int(ue_fa[ei])][None, :], (len(fracs), 3)).copy())
        extra_nb_list.append(np.broadcast_to(face_normals[int(ue_fb[ei])][None, :], (len(fracs), 3)).copy())

    pts_parts = [v_rel[uniq_v], 0.5 * (v_rel[ue_u] + v_rel[ue_w]), centroids]
    v_parts = [
        np.column_stack((uniq_v, np.full(n_v, -1, dtype=np.int64), np.full(n_v, -1, dtype=np.int64))),
        np.column_stack((ue_u, ue_w, np.full(n_e, -1, dtype=np.int64))),
        faces.astype(np.int64, copy=False),
    ]
    na_parts = [v_norms[uniq_v], face_normals[ue_fa], face_normals]
    nb_parts = [v_norms[uniq_v], face_normals[ue_fb], face_normals]
    isv_parts = [
        np.ones(n_v, dtype=bool),
        np.zeros(n_e, dtype=bool),
        np.zeros(m, dtype=bool),
    ]
    if extra_pts_list:
        ex_p = np.vstack(extra_pts_list)
        pts_parts.append(ex_p)
        v_parts.append(np.vstack(extra_v_list))
        na_parts.append(np.vstack(extra_na_list))
        nb_parts.append(np.vstack(extra_nb_list))
        isv_parts.append(np.zeros(len(ex_p), dtype=bool))

    sample_pts = np.vstack(pts_parts)
    sample_v = np.vstack(v_parts)
    sample_na = np.vstack(na_parts)
    sample_nb = np.vstack(nb_parts)
    sample_is_vert = np.concatenate(isv_parts)

    adj: Optional[Dict[int, List[Tuple[int, float]]]] = None
    vert_to_faces: Optional[Dict[int, List[int]]] = None

    use_bvh = m > 128
    leaf_tree: Optional[cKDTree] = None
    leaf_r_max = 0.0
    if use_bvh:
        order, leaf_bounds, leaf_min, leaf_max = pm._build_leaf_clusters(tri_min, tri_max, centroids, leaf_size=64)
        v0_o = v0[order]
        v1_o = v1[order]
        v2_o = v2[order]
        tmin_o = tri_min[order]
        tmax_o = tri_max[order]
        n_o = face_normals[order]
        f_o = faces[order]
        leaf_sizes = leaf_bounds[:, 1] - leaf_bounds[:, 0]
        leaf_centers = 0.5 * (leaf_min + leaf_max)
        leaf_radii = 0.5 * np.linalg.norm(leaf_max - leaf_min, axis=1)
        leaf_r_max = float(leaf_radii.max())
        leaf_tree = cKDTree(leaf_centers)
    else:
        v0_o = v0
        v1_o = v1
        v2_o = v2
        tmin_o = tri_min
        tmax_o = tri_max
        n_o = face_normals
        f_o = faces
        leaf_bounds = np.empty((0, 2), dtype=np.int64)
        leaf_min = np.empty((0, 3), dtype=np.float64)
        leaf_max = np.empty((0, 3), dtype=np.float64)
        leaf_sizes = np.empty(0, dtype=np.int64)

    best_d = upper_bound_mm
    n_samples = len(sample_pts)
    batch_size = 512 if use_bvh else n_samples

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for s_start in range(0, n_samples, batch_size):
            s_end = min(s_start + batch_size, n_samples)
            nb_pts = s_end - s_start
            p_b = sample_pts[s_start:s_end]
            sv_b = sample_v[s_start:s_end]
            na_b = sample_na[s_start:s_end]
            nb_b = sample_nb[s_start:s_end]
            isv_b = sample_is_vert[s_start:s_end]
            r2 = best_d * best_d

            if use_bvh and leaf_tree is not None:
                cand_lists = leaf_tree.query_ball_point(p_b, best_d + leaf_r_max + 1e-6)
                lens = np.fromiter((len(cl) for cl in cand_lists), dtype=np.int64, count=nb_pts)
                total_pl = int(lens.sum())
                if total_pl == 0:
                    continue
                hit_p_raw = np.repeat(np.arange(nb_pts, dtype=np.int64), lens)
                hit_l_raw = np.fromiter((li for cl in cand_lists for li in cl), dtype=np.int64, count=total_pl)
                p_sel = p_b[hit_p_raw]
                dx_l = np.maximum(np.maximum(leaf_min[hit_l_raw] - p_sel, 0.0), p_sel - leaf_max[hit_l_raw])
                d2_l = np.sum(dx_l * dx_l, axis=1)
                ok_l = d2_l < r2
                if not np.any(ok_l):
                    continue
                hit_p = hit_p_raw[ok_l]
                hit_l = hit_l_raw[ok_l]
                counts = leaf_sizes[hit_l]
                total_pairs = int(counts.sum())
                if total_pairs == 0:
                    continue
                p_local = np.repeat(hit_p, counts)
                starts_rep = np.repeat(leaf_bounds[hit_l, 0], counts)
                offsets = np.arange(total_pairs, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
                tri_ord = starts_rep + offsets
            else:
                p_local = np.repeat(np.arange(nb_pts, dtype=np.int64), m)
                tri_ord = np.tile(np.arange(m, dtype=np.int64), nb_pts)

            t0 = f_o[tri_ord, 0]
            t1 = f_o[tri_ord, 1]
            t2 = f_o[tri_ord, 2]
            sv0 = sv_b[p_local, 0]
            sv1 = sv_b[p_local, 1]
            sv2 = sv_b[p_local, 2]
            non_adj = ~(
                (t0 == sv0) | (t0 == sv1) | (t0 == sv2)
                | (t1 == sv0) | (t1 == sv1) | (t1 == sv2)
                | (t2 == sv0) | (t2 == sv1) | (t2 == sv2)
            )
            if not np.any(non_adj):
                continue
            p_local = p_local[non_adj]
            tri_ord = tri_ord[non_adj]

            nt_pair = n_o[tri_ord]
            nd_a = np.einsum("ij,ij->i", na_b[p_local], nt_pair)
            nd_b = np.einsum("ij,ij->i", nb_b[p_local], nt_pair)
            opp_n = np.where(isv_b[p_local], nd_a < 0.5, np.minimum(nd_a, nd_b) < -1e-3)
            if not np.any(opp_n):
                continue
            p_local = p_local[opp_n]
            tri_ord = tri_ord[opp_n]

            p_pair = p_b[p_local]
            dx_t = np.maximum(np.maximum(tmin_o[tri_ord] - p_pair, 0.0), p_pair - tmax_o[tri_ord])
            d2_t = np.sum(dx_t * dx_t, axis=1)
            signed_tgt = np.einsum("ij,ij->i", v0_o[tri_ord] - p_pair, n_o[tri_ord])
            cand_mask = (d2_t < r2) & (signed_tgt > 1e-6)
            if not np.any(cand_mask):
                continue
            p_local = p_local[cand_mask]
            tri_ord = tri_ord[cand_mask]
            p_pair = p_pair[cand_mask]

            q_pair = mesh_offset.closest_point_on_triangles(p_pair, v0_o[tri_ord], v1_o[tri_ord], v2_o[tri_ord])
            vec = q_pair - p_pair
            d_arr = np.linalg.norm(vec, axis=1)
            ok_d = np.isfinite(d_arr) & (d_arr > pm._RAY_HIT_EPS_MM) & (d_arr < best_d - 1e-9)
            if not np.any(ok_d):
                continue
            p_local = p_local[ok_d]
            tri_ord = tri_ord[ok_d]
            p_pair = p_pair[ok_d]
            q_pair = q_pair[ok_d]
            vec = vec[ok_d]
            d_arr = d_arr[ok_d]

            u_pq = vec / d_arr[:, None]
            dot_tgt = np.einsum("ij,ij->i", u_pq, n_o[tri_ord])
            isv_pair = isv_b[p_local]
            dot_na = np.einsum("ij,ij->i", u_pq, na_b[p_local])
            dot_nb = np.einsum("ij,ij->i", u_pq, nb_b[p_local])
            inward_ok = isv_pair | (np.minimum(dot_na, dot_nb) < -1e-3)
            ok_dir = (dot_tgt > 1e-3) & inward_ok
            if not np.any(ok_dir):
                continue
            p_local = p_local[ok_dir]
            tri_ord = tri_ord[ok_dir]
            p_pair = p_pair[ok_dir]
            q_pair = q_pair[ok_dir]
            u_pq = u_pq[ok_dir]
            d_arr = d_arr[ok_dir]

            if adj is None or vert_to_faces is None:
                adj = {}
                for ei in range(n_e):
                    u_i = int(ue_u[ei])
                    w_i = int(ue_w[ei])
                    el = float(ue_len[ei])
                    adj.setdefault(u_i, []).append((w_i, el))
                    adj.setdefault(w_i, []).append((u_i, el))
                vert_to_faces = {}
                for fi in range(m):
                    vert_to_faces.setdefault(int(faces[fi, 0]), []).append(fi)
                    vert_to_faces.setdefault(int(faces[fi, 1]), []).append(fi)
                    vert_to_faces.setdefault(int(faces[fi, 2]), []).append(fi)

            order_c = np.argsort(d_arr)
            for idx_c in order_c:
                d_val = float(d_arr[idx_c])
                if d_val >= best_d - 1e-9:
                    break
                pl = int(p_local[idx_c])
                to = int(tri_ord[idx_c])
                u_dir = u_pq[idx_c]
                if bool(isv_b[pl]):
                    vid = int(sv_b[pl, 0])
                    nt_vec = n_o[to]
                    if not any(
                        float(nt_vec @ face_normals[fi_inc]) < -1e-3 and float(u_dir @ face_normals[fi_inc]) < -1e-3
                        for fi_inc in vert_to_faces[vid]
                    ):
                        continue
                src_v_tuple = tuple(int(v_i) for v_i in sv_b[pl] if int(v_i) >= 0)
                tgt_v_tuple = (int(f_o[to, 0]), int(f_o[to, 1]), int(f_o[to, 2]))
                if pm._surface_within_detour_cutoff(src_v_tuple, tgt_v_tuple, v_rel, adj, 3.0 * d_val):
                    continue
                p_pt = p_pair[idx_c]
                q_pt = q_pair[idx_c]
                mid_pt = 0.5 * (p_pt + q_pt)
                if pm._winding_number_point(mid_pt, v_rel, faces) <= 0.5:
                    continue
                if pm._winding_number_point(p_pt + 0.25 * (q_pt - p_pt), v_rel, faces) <= 0.5:
                    continue
                if pm._winding_number_point(p_pt + 0.75 * (q_pt - p_pt), v_rel, faces) <= 0.5:
                    continue
                seg_hits = pm._ray_hits_mesh_all(p_pt + 1e-5 * u_dir, u_dir, v_rel, faces, face_normals, t_min=1e-5)
                if seg_hits and seg_hits[0][0] < d_val - 1e-4:
                    continue
                best_d = d_val
                break

    return best_d


def _old_single_component_min_wall_thickness(
    v_rel: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    cross_2a: np.ndarray,
    *,
    run_sheet_stage: bool = True,
) -> float:
    """Frozen pre-Wave22 `_single_component_min_wall_thickness` (main @ 4b9836ff)."""
    v0 = v_rel[faces[:, 0]]
    v1 = v_rel[faces[:, 1]]
    v2 = v_rel[faces[:, 2]]
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)
    m = len(faces)
    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    e1 = v1 - v0
    e2 = v2 - v0

    use_bvh = m > 128
    if use_bvh:
        order, leaf_bounds, leaf_min, leaf_max = pm._build_leaf_clusters(tri_min, tri_max, centroids, leaf_size=64)
        v0_o = v0[order]
        e1_o = e1[order]
        e2_o = e2[order]
        n_o = face_normals[order]
        f_o = faces[order]
        leaf_sizes = leaf_bounds[:, 1] - leaf_bounds[:, 0]
    else:
        order = np.arange(m, dtype=np.int64)
        leaf_bounds = np.empty((0, 2), dtype=np.int64)
        leaf_min = np.empty((0, 3), dtype=np.float64)
        leaf_max = np.empty((0, 3), dtype=np.float64)
        v0_o = v0
        e1_o = e1
        e2_o = e2
        n_o = face_normals
        f_o = faces
        leaf_sizes = np.empty(0, dtype=np.int64)

    v_norms = pm._vertex_area_normals(v_rel, faces, cross_2a)
    valid_v = np.flatnonzero(np.linalg.norm(v_norms, axis=1) > 0.5)
    ray_origins = np.vstack([centroids, v_rel[valid_v]])
    ray_normals = np.vstack([face_normals, v_norms[valid_v]])
    ray_skip_id = np.concatenate([np.arange(m, dtype=np.int64), -(valid_v + 1)])

    n_total_rays = len(ray_origins)
    global_min_t = math.inf
    batch_size = 256 if use_bvh else n_total_rays

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for r_start in range(0, n_total_rays, batch_size):
            r_end = min(r_start + batch_size, n_total_rays)
            n_rays = r_end - r_start
            ro = ray_origins[r_start:r_end]
            rn = ray_normals[r_start:r_end]
            rd = -rn
            rskip = ray_skip_id[r_start:r_end]

            if use_bvh:
                inv_d = np.where(np.abs(rd) > 1e-15, 1.0 / np.where(np.abs(rd) > 1e-15, rd, 1.0), np.inf)
                t1 = (leaf_min[None, :, :] - ro[:, None, :]) * inv_d[:, None, :]
                t2 = (leaf_max[None, :, :] - ro[:, None, :]) * inv_d[:, None, :]
                parallel = np.abs(rd)[:, None, :] <= 1e-15
                inside_par = (ro[:, None, :] >= leaf_min[None, :, :]) & (ro[:, None, :] <= leaf_max[None, :, :])
                tmin_c = np.where(parallel, np.where(inside_par, -np.inf, np.inf), np.minimum(t1, t2))
                tmax_c = np.where(parallel, np.where(inside_par, np.inf, -np.inf), np.maximum(t1, t2))
                t_enter = np.max(tmin_c, axis=2)
                t_exit = np.min(tmax_c, axis=2)
                hit_leaf = (t_exit >= np.maximum(t_enter, pm._RAY_HIT_EPS_MM)) & (t_enter < global_min_t + 1e-6)
                hit_r, hit_l = np.nonzero(hit_leaf)
                if len(hit_r) == 0:
                    continue
                counts = leaf_sizes[hit_l]
                total_pairs = int(counts.sum())
                if total_pairs == 0:
                    continue
                ray_local = np.repeat(hit_r, counts)
                starts_rep = np.repeat(leaf_bounds[hit_l, 0], counts)
                offsets = np.arange(total_pairs, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
                tri_ord = starts_rep + offsets
            else:
                ray_local = np.repeat(np.arange(n_rays, dtype=np.int64), m)
                tri_ord = np.tile(np.arange(m, dtype=np.int64), n_rays)

            skip_r = rskip[ray_local]
            is_face_ray = skip_r >= 0
            tri_v = f_o[tri_ord]
            src_v = faces[np.where(is_face_ray, skip_r, 0)]
            s0 = src_v[:, 0]
            s1 = src_v[:, 1]
            s2 = src_v[:, 2]
            t0 = tri_v[:, 0]
            t1 = tri_v[:, 1]
            t2 = tri_v[:, 2]
            shares_face_v = (
                (t0 == s0) | (t0 == s1) | (t0 == s2)
                | (t1 == s0) | (t1 == s1) | (t1 == s2)
                | (t2 == s0) | (t2 == s1) | (t2 == s2)
            )
            v_id = -skip_r - 1
            not_self = np.where(
                is_face_ray,
                ~shares_face_v,
                (t0 != v_id) & (t1 != v_id) & (t2 != v_id),
            )
            if not np.any(not_self):
                continue
            ray_local = ray_local[not_self]
            tri_ord = tri_ord[not_self]

            d_p = rd[ray_local]
            o_p = ro[ray_local]
            v0_p = v0_o[tri_ord]
            e1_p = e1_o[tri_ord]
            e2_p = e2_o[tri_ord]

            pvec = np.cross(d_p, e2_p)
            det = np.einsum("ij,ij->i", e1_p, pvec)
            non_par = np.abs(det) > 1e-15
            if not np.any(non_par):
                continue
            ray_local = ray_local[non_par]
            tri_ord = tri_ord[non_par]
            d_p = d_p[non_par]
            o_p = o_p[non_par]
            v0_p = v0_p[non_par]
            e1_p = e1_p[non_par]
            e2_p = e2_p[non_par]
            pvec = pvec[non_par]
            inv_det = 1.0 / det[non_par]

            tvec = o_p - v0_p
            u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
            in_u = (u >= -pm._BARY_EPS) & (u <= 1.0 + pm._BARY_EPS)
            if not np.any(in_u):
                continue
            ray_local = ray_local[in_u]
            tri_ord = tri_ord[in_u]
            d_p = d_p[in_u]
            e1_p = e1_p[in_u]
            e2_p = e2_p[in_u]
            tvec = tvec[in_u]
            inv_det = inv_det[in_u]
            u = u[in_u]

            qvec = np.cross(tvec, e1_p)
            v_bary = np.einsum("ij,ij->i", d_p, qvec) * inv_det
            in_v = (v_bary >= -pm._BARY_EPS) & (u + v_bary <= 1.0 + pm._BARY_EPS)
            if not np.any(in_v):
                continue
            ray_local = ray_local[in_v]
            tri_ord = tri_ord[in_v]
            e2_p = e2_p[in_v]
            qvec = qvec[in_v]
            inv_det = inv_det[in_v]

            t_hit = np.einsum("ij,ij->i", e2_p, qvec) * inv_det
            valid_t = np.isfinite(t_hit) & (t_hit > pm._RAY_HIT_EPS_MM)
            if not np.any(valid_t):
                continue
            ray_local = ray_local[valid_t]
            tri_ord = tri_ord[valid_t]
            t_hit = t_hit[valid_t]

            best_t = np.full(n_rays, np.inf, dtype=np.float64)
            np.minimum.at(best_t, ray_local, t_hit)
            is_first = t_hit <= best_t[ray_local] * (1.0 + 1e-12) + 1e-12
            if not np.any(is_first):
                continue
            first_rl = ray_local[is_first]
            first_tri = tri_ord[is_first]
            first_t = t_hit[is_first]
            ndot = np.einsum("ij,ij->i", rn[first_rl], n_o[first_tri])
            opp = ndot < pm._OPPOSING_WALL_DOT_MAX
            if np.any(opp):
                cand_min = float(first_t[opp].min())
                if cand_min < global_min_t:
                    global_min_t = cand_min

    if not math.isfinite(global_min_t) or global_min_t <= 0.0:
        raise pm.PrintModelError("Unable to measure valid opposing-wall thickness on mesh")

    if run_sheet_stage:
        sheet_min_t = _old_opposing_sheet_min_distance(v_rel, faces, face_normals, global_min_t)
        if math.isfinite(sheet_min_t) and 0.0 < sheet_min_t < global_min_t:
            global_min_t = sheet_min_t
    return global_min_t


def _old_a4_downward_hits(
    origins: np.ndarray,
    direction: np.ndarray,
    v_rel: np.ndarray,
    f_outer: np.ndarray,
    n_outer: np.ndarray,
) -> np.ndarray:
    """Frozen pre-Wave22 per-face `_ray_hits_mesh_all` boolean loop (main @ 4b9836ff)."""
    out = np.zeros(len(origins), dtype=bool)
    for i in range(len(origins)):
        out[i] = bool(pm._ray_hits_mesh_all(origins[i], direction, v_rel, f_outer, n_outer))
    return out


# ---------------------------------------------------------------------------
# Synthetic mesh builders
# ---------------------------------------------------------------------------

def _mesh_normals_and_cross(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        face_normals = np.where(norms > 1e-15, cross / np.where(norms > 1e-15, norms, 1.0), 0.0)
    return face_normals, cross


def _make_subdivided_box(
    lx: float,
    ly: float,
    lz: float,
    nx: int = 14,
    ny: int = 14,
    nz: int = 14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight outward-oriented axis-aligned box with 2*(nx*ny + ny*nz + nz*nx)*2 faces."""
    v_map: Dict[Tuple[int, int, int], int] = {}
    verts: List[Tuple[float, float, float]] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        idx = v_map.get(key)
        if idx is None:
            idx = len(verts)
            v_map[key] = idx
            verts.append((lx * ix / nx, ly * iy / ny, lz * iz / nz))
        return idx

    faces: List[Tuple[int, int, int]] = []

    # z = 0 (outward -Z) and z = nz (outward +Z)
    for ix in range(nx):
        for iy in range(ny):
            a = _vid(ix, iy, 0)
            b = _vid(ix + 1, iy, 0)
            c = _vid(ix + 1, iy + 1, 0)
            d = _vid(ix, iy + 1, 0)
            faces.append((a, c, b))
            faces.append((a, d, c))

            a = _vid(ix, iy, nz)
            b = _vid(ix + 1, iy, nz)
            c = _vid(ix + 1, iy + 1, nz)
            d = _vid(ix, iy + 1, nz)
            faces.append((a, b, c))
            faces.append((a, c, d))

    # y = 0 (outward -Y) and y = ny (outward +Y)
    for ix in range(nx):
        for iz in range(nz):
            a = _vid(ix, 0, iz)
            b = _vid(ix + 1, 0, iz)
            c = _vid(ix + 1, 0, iz + 1)
            d = _vid(ix, 0, iz + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))

            a = _vid(ix, ny, iz)
            b = _vid(ix + 1, ny, iz)
            c = _vid(ix + 1, ny, iz + 1)
            d = _vid(ix, ny, iz + 1)
            faces.append((a, c, b))
            faces.append((a, d, c))

    # x = 0 (outward -X) and x = nx (outward +X)
    for iy in range(ny):
        for iz in range(nz):
            a = _vid(0, iy, iz)
            b = _vid(0, iy + 1, iz)
            c = _vid(0, iy + 1, iz + 1)
            d = _vid(0, iy, iz + 1)
            faces.append((a, c, b))
            faces.append((a, d, c))

            a = _vid(nx, iy, iz)
            b = _vid(nx, iy + 1, iz)
            c = _vid(nx, iy + 1, iz + 1)
            d = _vid(nx, iy, iz + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    assert pm._signed_volume_faces(v_arr, f_arr) > 0.0
    return v_arr, f_arr


def _make_v_notch_slab(
    *,
    nx: int = 24,
    ny: int = 24,
    nz: int = 8,
    jitter_seed: int = 19204,
    jitter_amp: float = 0.012,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed manifold slab with a sharp thin V-notch indented from top + seeded jitter.

    Top profile dips sharply near x = 5.0 down to z = 0.65 mm while slab nominal height is 4.0 mm,
    creating angled V-notch walls (slope ~60 deg) whose non-local opposing-sheet distance (~0.65 mm)
    lies inside the Stage-1 inward-ray blind cone and requires `_opposing_sheet_min_distance`.
    """
    v_arr, f_arr = _make_subdivided_box(10.0, 10.0, 4.0, nx=nx, ny=ny, nz=nz)
    # Indent top vertices (z > 0) along a narrow V-trough centered at x = 5.0, y in [1.5, 8.5]
    x = v_arr[:, 0]
    y = v_arr[:, 1]
    z = v_arr[:, 2]
    top_mask = z > 1e-6
    # Smoothly tapered in y so boundary walls at y=0 and y=10 remain clean
    y_env = np.clip(1.0 - np.maximum(np.abs(y - 5.0) - 2.0, 0.0) / 2.0, 0.0, 1.0)
    # Sharp V-trough of half-width 1.6 mm reaching down to z_min = 0.65 mm
    dx = np.abs(x - 5.0)
    v_profile = np.clip(1.0 - dx / 1.6, 0.0, 1.0)
    target_top_z = 4.0 - 3.35 * v_profile * y_env
    # Scale z proportionally for vertices above z=0 so side rings never invert
    v_arr[top_mask, 2] = (z[top_mask] / 4.0) * target_top_z[top_mask]

    if jitter_amp > 0.0:
        rng = np.random.default_rng(jitter_seed)
        # Keep base plane z==0 flat; jitter interior/upper vertices
        j = rng.uniform(-jitter_amp, jitter_amp, size=v_arr.shape)
        j[~top_mask, 2] = 0.0
        v_arr = v_arr + j

    assert pm._signed_volume_faces(v_arr, f_arr) > 0.0
    return v_arr, f_arr


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_a1_a2_a3_axis_aligned_cube_exact_pm_zero_rays():
    """Fixture (a): Axis-aligned box (`±0.0` ray components) at both small and 2-level BVH (`n_super > 1`) scales."""
    for dims, divs in [((10.0, 10.0, 4.0), (1, 1, 1)), ((10.0, 10.0, 4.0), (14, 14, 14))]:
        v, f = _make_subdivided_box(*dims, nx=divs[0], ny=divs[1], nz=divs[2])
        if divs[0] > 1:
            assert len(f) > 2048  # forces leaf_size=64, group_size=32 => n_super >= 2
        n_f, cross = _mesh_normals_and_cross(v, f)
        # Confirm rays have exact 0.0 components
        assert np.any(n_f == 0.0)

        t_old = _old_single_component_min_wall_thickness(v, f, n_f, cross)
        t_new = pm._single_component_min_wall_thickness(v, f, n_f, cross)
        assert t_new == t_old  # bitwise exact
        assert t_new == 4.0

        s_old = _old_opposing_sheet_min_distance(v, f, n_f, 4.5)
        s_new = pm._opposing_sheet_min_distance(v, f, n_f, 4.5)
        assert s_new == s_old  # bitwise exact


def test_a3_coincident_vertices_zero_length_edge_bitwise_exact():
    """Fixture (b): Mesh with coincident vertices (explicit zero-length edge) stays bitwise exact under CSR + Dijkstra."""
    # Build a thin V-notch slab (m > 2048 so BVH + CSR + Dijkstra all run), then collapse
    # one ridge edge's endpoints to exact identical coordinates (`ue_len == 0.0` with `u != w`).
    v, f = _make_v_notch_slab(nx=18, ny=18, nz=6, jitter_seed=77, jitter_amp=0.008)
    assert len(f) > 2048

    # Find an edge on the upper ridge away from z=0 and collapse its two distinct vertices to be coincident
    top_faces = np.flatnonzero(np.all(v[f, 2] > 0.5, axis=1))
    assert len(top_faces) > 0
    f_pick = int(top_faces[len(top_faces) // 2])
    va, vb = int(f[f_pick, 0]), int(f[f_pick, 1])
    assert va != vb
    v[vb] = v[va].copy()

    # Verify at least one unique edge has exact length 0.0
    e_u = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    e_w = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    e_len = np.linalg.norm(v[e_w] - v[e_u], axis=1)
    assert np.any((e_u != e_w) & (e_len == 0.0))

    n_f, cross = _mesh_normals_and_cross(v, f)
    t_old = _old_single_component_min_wall_thickness(v, f, n_f, cross)
    t_new = pm._single_component_min_wall_thickness(v, f, n_f, cross)
    assert t_new == t_old  # bitwise exact

    s_old = _old_opposing_sheet_min_distance(v, f, n_f, t_old + 0.5)
    s_new = pm._opposing_sheet_min_distance(v, f, n_f, t_old + 0.5)
    assert s_new == s_old  # bitwise exact


def test_a1_regression_flat_base_slab_long_triangles_pad_1e6():
    """Fixture (c): Flat-base slab with triangles > 5 mm (Opus A-1 regression on `_BARY_EPS` overshoot)."""
    # Subdivided upper/side shell (m > 2200 -> n_super >= 2) plus a single 10 mm x 10 mm flat-base quad
    # (2 triangles with edge lengths 10 mm and 14.14 mm > 5 mm) at z = 0.
    v_box, f_box = _make_subdivided_box(10.0, 10.0, 4.0, nx=15, ny=15, nz=15)
    # Remove the subdivided z==0 base faces and replace with 2 large 10 mm triangles at z==0
    v_z = v_box[f_box, 2]
    is_base = np.all(v_z == 0.0, axis=1)
    f_rest = f_box[~is_base]
    # Add 4 explicit corner vertices at z=0 for the 10 mm x 10 mm base triangles
    base_idx0 = len(v_box)
    v_corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
        ],
        dtype=np.float64,
    )
    v_all = np.vstack([v_box, v_corners])
    f_big_base = np.array(
        [
            [base_idx0 + 0, base_idx0 + 2, base_idx0 + 1],
            [base_idx0 + 0, base_idx0 + 3, base_idx0 + 2],
        ],
        dtype=np.int64,
    )
    f_outer = np.vstack([f_rest, f_big_base])
    assert len(f_outer) > 2048  # forces 2-level BVH (n_super >= 2)
    n_outer, _ = _mesh_normals_and_cross(v_all, f_outer)

    # Construct origins at z=2.0 shooting along -Z:
    # Ray 0 sits at x = -5e-9, y = 5.0: strictly outside [0, 10] by 5e-9 mm (> old pad 1e-9),
    # yet for the 10 mm triangle (v0=(0,0,0), v3=(0,10,0), v2=(10,10,0)) its barycentric coordinate
    # u = -5e-10 >= -_BARY_EPS (-1e-9), so brute-force `_ray_hits_mesh_all` COUNTS it as a hit!
    # Also include rays on interior, boundary, and exterior misses.
    origins = np.array(
        [
            [-5e-9, 5.0, 2.0],     # A-1 overshoot ray (misses if pad=1e-9, hits with brute-force & pad=1e-6)
            [10.0 + 5e-9, 5.0, 2.0],
            [5.0, -5e-9, 2.0],
            [5.0, 10.0 + 5e-9, 2.0],
            [5.0, 5.0, 2.0],       # clear interior hit
            [0.0, 0.0, 2.0],       # corner hit
            [-1e-4, 5.0, 2.0],     # clear exterior miss
            [12.0, 5.0, 2.0],      # clear exterior miss
            [5.0, 5.0, -1.0],      # below base -> miss along -Z
        ],
        dtype=np.float64,
    )
    direction = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    expected = _old_a4_downward_hits(origins, direction, v_all, f_outer, n_outer)
    assert bool(expected[0]) is True  # proves brute-force hits the 5e-9 mm overshoot ray

    # Verify why Opus A-1 was a real blocker: raw leaf_pad=1e-9 box fails to enclose ray 0 at x=-5e-9
    v0_b = v_all[f_outer[:, 0]]
    v1_b = v_all[f_outer[:, 1]]
    v2_b = v_all[f_outer[:, 2]]
    _, _, lmin_old, _ = pm._build_leaf_clusters(
        np.minimum(np.minimum(v0_b, v1_b), v2_b),
        np.maximum(np.maximum(v0_b, v1_b), v2_b),
        (v0_b + v1_b + v2_b) / 3.0,
        leaf_size=64,
        pad=1e-9,
    )
    assert float(lmin_old[:, 0].min()) > float(origins[0, 0])  # proves pad=1e-9 excludes ray 0

    actual = pm._rays_hit_mesh_any_bvh(origins, direction, v_all, f_outer, leaf_pad=1e-6)
    assert np.array_equal(actual, expected)

    # Also test end-to-end `evaluate_hollow_print_readiness` on a clean watertight slab with > 5 mm base edges
    v_slab, f_slab = _make_subdivided_box(12.0, 12.0, 4.0, nx=2, ny=2, nz=2)  # 6 mm triangles > 5 mm
    qc = pm.evaluate_hollow_print_readiness(
        v_slab,
        f_slab,
        is_hollow=False,
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=100.0,
        max_base_planarity_tol_mm=0.25,
        min_drain_radius_mm=1.0,
        min_mount_edge_margin_mm=2.0,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
    )
    assert qc.overall_status == "PASS"
    assert abs(qc.base_contact_area_mm2 - 144.0) < 1e-9
    assert qc.measured_min_wall_thickness_mm == 4.0


def test_a2_a3_thin_v_notch_seeded_jitter_bitwise_exact_and_vreach():
    """Fixture (d): Thin V-notch with seeded random jitter — bitwise `==` across A1, A2, A3, and `V_reach`."""
    # Case 1: ~2500 faces (exercises n_super > 1, A2 CSR, A3 csgraph.dijkstra without V_reach)
    v1, f1 = _make_v_notch_slab(nx=18, ny=18, nz=6, jitter_seed=19204, jitter_amp=0.012)
    assert len(f1) > 2048
    n1, c1 = _mesh_normals_and_cross(v1, f1)

    t_ray_only = _old_single_component_min_wall_thickness(v1, f1, n1, c1, run_sheet_stage=False)
    t_old = _old_single_component_min_wall_thickness(v1, f1, n1, c1, run_sheet_stage=True)
    t_new = pm._single_component_min_wall_thickness(v1, f1, n1, c1)
    assert t_new == t_old  # bitwise exact
    assert t_new < 1.0  # confirms thin V-notch thickness (~0.65 mm) is captured

    s_old = _old_opposing_sheet_min_distance(v1, f1, n1, max(t_ray_only, 1.2))
    s_new = pm._opposing_sheet_min_distance(v1, f1, n1, max(t_ray_only, 1.2))
    assert s_new == s_old  # bitwise exact

    # Case 2: > 4096 vertices (specifically exercises the `vert_tree` / `V_reach` induced subgraph branch!)
    v2, f2 = _make_v_notch_slab(nx=36, ny=36, nz=12, jitter_seed=19209, jitter_amp=0.01)
    assert len(v2) > 4096
    n2, c2 = _mesh_normals_and_cross(v2, f2)
    t_old2 = _old_single_component_min_wall_thickness(v2, f2, n2, c2, run_sheet_stage=True)
    t_new2 = pm._single_component_min_wall_thickness(v2, f2, n2, c2)
    assert t_new2 == t_old2  # bitwise exact


def test_se3_1000mm_translation_and_rotation_invariance():
    """SE(3) invariance under nontrivial rotation + ~1000 mm translation."""
    v, f = _make_v_notch_slab(nx=16, ny=16, nz=6, jitter_seed=2026, jitter_amp=0.01)
    n_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    rot = Rotation.from_euler("xyz", [37.0, -52.0, 118.0], degrees=True).as_matrix()
    shift = np.array([1023.5, -987.25, 1041.75], dtype=np.float64)
    v_rot = v @ rot.T + shift[None, :]
    n_rot = tuple(float(c) for c in (rot @ n_hat))

    qc_base = pm.evaluate_hollow_print_readiness(
        v,
        f,
        is_hollow=False,
        min_wall_thickness_mm=0.5,
        min_base_contact_area_mm2=50.0,
        max_base_planarity_tol_mm=0.25,
        min_drain_radius_mm=1.0,
        min_mount_edge_margin_mm=2.0,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
    )
    qc_rot = pm.evaluate_hollow_print_readiness(
        v_rot,
        f,
        is_hollow=False,
        min_wall_thickness_mm=0.5,
        min_base_contact_area_mm2=50.0,
        max_base_planarity_tol_mm=0.25,
        min_drain_radius_mm=1.0,
        min_mount_edge_margin_mm=2.0,
        build_plate_normal_lps=n_rot,
        base_plane_point_lps=tuple(float(c) for c in shift),
    )
    assert qc_rot.overall_status == qc_base.overall_status
    assert qc_rot.base_face_count == qc_base.base_face_count
    assert abs(qc_rot.base_contact_area_mm2 - qc_base.base_contact_area_mm2) < 1e-8
    assert abs(qc_rot.base_planarity_error_mm - qc_base.base_planarity_error_mm) < 1e-8
    assert abs(qc_rot.measured_min_wall_thickness_mm - qc_base.measured_min_wall_thickness_mm) < 1e-8


@pytest.mark.parametrize(
    ("field", "bad_token"),
    [
        ("preset_source", "bsr_observed\n"),
        ("preset_id", "bridge_biomechanics_ivn\n"),
        ("preset_source", "SECRET_TRAILING_NEWLINE\n"),
    ],
)
def test_191_p2_1_bridge_preset_rejects_trailing_newline_zero_echo(
    tmp_path: Path, field: str, bad_token: str
):
    """#191 P2-1: `_BRIDGE_PRESET_TOKEN_RE` uses `\\A...\\Z`, rejecting trailing `\\n` fail-closed with zero echo."""
    data = json.loads(multi.DEFAULT_BRIDGE_BIOMECHANICS_PRESET.read_text(encoding="utf-8"))
    data[field] = bad_token
    p = tmp_path / "bad_newline_preset.json"
    p.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        multi.load_bridge_biomechanics_preset(p)

    msg = str(exc_info.value)
    assert bad_token.strip() not in msg
    assert "\n" not in msg
    assert field in msg
