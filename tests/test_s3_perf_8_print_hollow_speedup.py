"""Tests for S3-PERF-8: exact acceleration of ivn/print_model.py hollowing & print readiness QC.

Verifies:
- Python 3.9 AST compatibility & no bare except handlers.
- Exact parity (counts + canonical pair sets / <= 1e-12 mm) for `_self_intersections_fast`,
  `_min_unsigned_distance_fast` (both optional C++17 `ivn._bvh_native` and exact NumPy fallback),
  `_RayAndSliceIndex` (2D XY BVH ray hits, certified non-grazing ray-parity winding number,
  height-bucketed 2D closed-loop cavity check), and CSR `_face_components_for_subset`.
- SE(3) invariance under nontrivial rotation + ~1000 mm translation.
- Adversarial fail-closed rejection (thin wall / V-notch / non-manifold / open / inverted /
  self-intersecting / solid-claiming-hollow / thin inter-cavity septum).
- Wall-clock speedup vs reference implementations on realistic subdivided hollow meshes.
"""
from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Set, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import _bvh_native, mesh_offset, mesh_selfint, print_model as pm

REPO_ROOT = Path(__file__).resolve().parents[1]
PRINT_MODEL_PATH = REPO_ROOT / "ivn" / "print_model.py"
BUILD_BVH_SCRIPT = REPO_ROOT / "native" / "ivn_bvh" / "build_bvh.py"


def _has_cxx_compiler() -> bool:
    if sys.platform == "win32":
        return any(shutil.which(c) is not None for c in ("cl", "cl.exe", "g++", "clang++"))
    return any(shutil.which(c) is not None for c in ("clang++", "g++"))


@pytest.fixture(scope="module")
def native_bvh_lib(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not _has_cxx_compiler():
        pytest.skip("No C++17 compiler available on host")
    spec = importlib.util.spec_from_file_location("ivn_build_bvh_s3p8", str(BUILD_BVH_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out_dir = tmp_path_factory.mktemp("ivn_bvh_s3p8")
    lib_path = mod.build_bvh(out_dir=out_dir, arch="native")
    assert lib_path.is_file() and lib_path.stat().st_size > 0
    return lib_path


def _make_subdivided_box(
    lx: float,
    ly: float,
    lz: float,
    nx: int = 10,
    ny: int = 10,
    nz: int = 6,
    *,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    invert: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    ox, oy, oz = origin
    v_map: Dict[Tuple[int, int, int], int] = {}
    verts: List[Tuple[float, float, float]] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        idx = v_map.get(key)
        if idx is None:
            idx = len(verts)
            v_map[key] = idx
            verts.append((ox + lx * ix / nx, oy + ly * iy / ny, oz + lz * iz / nz))
        return idx

    faces: List[Tuple[int, int, int]] = []
    for ix in range(nx):
        for iy in range(ny):
            a, b, c, d = _vid(ix, iy, 0), _vid(ix + 1, iy, 0), _vid(ix + 1, iy + 1, 0), _vid(ix, iy + 1, 0)
            faces.extend([(a, c, b), (a, d, c)])
            a, b, c, d = _vid(ix, iy, nz), _vid(ix + 1, iy, nz), _vid(ix + 1, iy + 1, nz), _vid(ix, iy + 1, nz)
            faces.extend([(a, b, c), (a, c, d)])
    for ix in range(nx):
        for iz in range(nz):
            a, b, c, d = _vid(ix, 0, iz), _vid(ix + 1, 0, iz), _vid(ix + 1, 0, iz + 1), _vid(ix, 0, iz + 1)
            faces.extend([(a, b, c), (a, c, d)])
            a, b, c, d = _vid(ix, ny, iz), _vid(ix + 1, ny, iz), _vid(ix + 1, ny, iz + 1), _vid(ix, ny, iz + 1)
            faces.extend([(a, c, b), (a, d, c)])
    for iy in range(ny):
        for iz in range(nz):
            a, b, c, d = _vid(0, iy, iz), _vid(0, iy + 1, iz), _vid(0, iy + 1, iz + 1), _vid(0, iy, iz + 1)
            faces.extend([(a, c, b), (a, d, c)])
            a, b, c, d = _vid(nx, iy, iz), _vid(nx, iy + 1, iz), _vid(nx, iy + 1, iz + 1), _vid(nx, iy, iz + 1)
            faces.extend([(a, b, c), (a, c, d)])

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if invert:
        f_arr = f_arr[:, [0, 2, 1]].copy()
    return v_arr, f_arr


def _make_v_notch_slab(
    *,
    nx: int = 16,
    ny: int = 16,
    nz: int = 6,
    notch_min_z: float = 0.65,
    jitter_seed: int = 38001,
    jitter_amp: float = 0.008,
) -> Tuple[np.ndarray, np.ndarray]:
    v_arr, f_arr = _make_subdivided_box(10.0, 10.0, 4.0, nx=nx, ny=ny, nz=nz)
    x, y, z = v_arr[:, 0], v_arr[:, 1], v_arr[:, 2]
    top_mask = z > 1e-6
    y_env = np.clip(1.0 - np.maximum(np.abs(y - 5.0) - 2.0, 0.0) / 2.0, 0.0, 1.0)
    dx = np.abs(x - 5.0)
    v_profile = np.clip(1.0 - dx / 1.6, 0.0, 1.0)
    target_top_z = 4.0 - (4.0 - notch_min_z) * v_profile * y_env
    v_arr[top_mask, 2] = (z[top_mask] / 4.0) * target_top_z[top_mask]
    if jitter_amp > 0.0:
        rng = np.random.default_rng(jitter_seed)
        j = rng.uniform(-jitter_amp, jitter_amp, size=v_arr.shape)
        j[~top_mask, 2] = 0.0
        v_arr = v_arr + j
    return v_arr, f_arr


def _make_flat_grid(nx: int = 24, ny: int = 24, size: float = 12.0) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, size, nx + 1)
    ys = np.linspace(0.0, size, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    v = np.column_stack((gx.ravel(), gy.ravel(), np.zeros((nx + 1) * (ny + 1), dtype=np.float64)))
    faces = []
    stride = ny + 1
    for i in range(nx):
        for j in range(ny):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))
    return v, np.asarray(faces, dtype=np.int64)


def _canonical_pair_set(pairs: np.ndarray) -> Set[Tuple[int, int]]:
    if len(pairs) == 0:
        return set()
    return {(int(min(a, b)), int(max(a, b))) for a, b in pairs}


def _face_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    lens = np.linalg.norm(cross, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(lens > 1e-15, cross / np.where(lens > 1e-15, lens, 1.0), 0.0)


def _ref_dfs_components(sub_faces: np.ndarray) -> Set[Tuple[int, ...]]:
    n_sub = len(sub_faces)
    if n_sub == 0:
        return set()
    v2f: Dict[int, List[int]] = {}
    for fi in range(n_sub):
        for vi in (int(sub_faces[fi, 0]), int(sub_faces[fi, 1]), int(sub_faces[fi, 2])):
            v2f.setdefault(vi, []).append(fi)
    seen = [False] * n_sub
    comps: Set[Tuple[int, ...]] = set()
    for start in range(n_sub):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        comp: List[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for vi in (int(sub_faces[cur, 0]), int(sub_faces[cur, 1]), int(sub_faces[cur, 2])):
                for nb in v2f[vi]:
                    if not seen[nb]:
                        seen[nb] = True
                        stack.append(nb)
        comps.add(tuple(sorted(comp)))
    return comps


def test_python39_ast_and_no_bare_except() -> None:
    for path in (PRINT_MODEL_PATH, Path(__file__).resolve()):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {path}:{node.lineno}"


def test_self_intersections_fast_exact_parity_and_edge_cases() -> None:
    cases: List[Tuple[str, np.ndarray, np.ndarray]] = []

    # 1. Clean subdivided closed box (flat coplanar faces, shared==1 and shared==2).
    vb, fb = _make_subdivided_box(12.0, 10.0, 6.0, nx=10, ny=10, nz=6)
    assert len(fb) >= 512
    cases.append(("clean_box", vb, fb))

    # 2. Flat grid with folded edge-sharing triangle (shared==2 coplanar overlap).
    vf, ff = _make_flat_grid(nx=20, ny=20, size=10.0)
    assert len(ff) >= 512
    cases.append(("clean_flat_grid", vf, ff))

    vf_fold = vf.copy()
    idx_fold = 10 * 21 + 10
    vf_fold[idx_fold + 1] = vf_fold[idx_fold] + np.array([0.2, 0.2, 0.0])
    cases.append(("folded_flat_grid", vf_fold, ff))

    # 3. Transverse dent producing genuine self-intersections in closed mesh.
    vd = vb.copy()
    top_center = np.argmin(np.sum((vd - np.array([6.0, 5.0, 6.0])) ** 2, axis=1))
    vd[top_center, 2] = -1.0
    cases.append(("transverse_dent", vd, fb))

    # 4. Near-coplanar 1-ULP lifted double sheet (disjoint vertices, shared==0).
    vs = vf.copy()
    vs2 = vs.copy()
    vs2[:, 2] = np.spacing(10.0) * 0.5
    v_dbl = np.vstack([vs, vs2])
    f_dbl = np.vstack([ff, ff + len(vs)])
    cases.append(("near_coplanar_double_sheet", v_dbl, f_dbl))

    # 5. Degenerate zero-area triangle + coincident distinct vertex IDs.
    v_deg = vb.copy()
    extra_v = np.array([[6.0, 5.0, 6.0], [6.5, 5.0, 6.0], [6.25, 5.0, 6.0]], dtype=np.float64)
    b0 = len(v_deg)
    v_deg = np.vstack([v_deg, extra_v])
    f_deg = np.vstack([fb, np.array([[b0, b0 + 1, b0 + 2], [0, 0, 1]], dtype=np.int64)])
    cases.append(("degenerate_and_dup_idx", v_deg, f_deg))

    # 6. Bimodal mesh with giant flat-base quad (>5 mm) alongside fine upper triangles.
    is_base = np.all(vb[fb, 2] == 0.0, axis=1)
    v_bi = np.vstack(
        [vb, np.array([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0], [12.0, 10.0, 0.0], [0.0, 10.0, 0.0]])]
    )
    q0 = len(vb)
    f_bi = np.vstack([fb[~is_base], np.array([[q0, q0 + 2, q0 + 1], [q0, q0 + 3, q0 + 2]], dtype=np.int64)])
    cases.append(("bimodal_big_base", v_bi, f_bi))

    # 7. SE(3) rotation + ~1000 mm translation on subdivided V-notch slab.
    vv, fv = _make_v_notch_slab(nx=12, ny=12, nz=5, jitter_seed=42, jitter_amp=0.01)
    rot = Rotation.from_euler("xyz", [29.0, -47.0, 131.0], degrees=True).as_matrix()
    shift = np.array([1012.25, -994.5, 1031.75], dtype=np.float64)
    cases.append(("se3_v_notch", vv @ rot.T + shift[None, :], fv))

    for label, v, f in cases:
        cnt_ref, _, p_ref = mesh_selfint.self_intersections(v, f, check_patch=True, return_pairs=True)
        cnt_fast, _, p_fast = pm._self_intersections_fast(v, f, check_patch=True, return_pairs=True)
        assert cnt_fast == cnt_ref, f"{label}: count mismatch {cnt_fast} != {cnt_ref}"
        assert _canonical_pair_set(p_fast) == _canonical_pair_set(p_ref), f"{label}: pair set mismatch"


def test_min_unsigned_distance_fast_bvh_native_and_numpy_fallback(
    native_bvh_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vo, fo = _make_subdivided_box(20.0, 16.0, 10.0, nx=8, ny=6, nz=4)
    rng = np.random.default_rng(8801)
    pts = rng.uniform(-3.0, 23.0, size=(1200, 3))
    pts = np.vstack([pts, vo[0], 0.5 * (vo[0] + vo[1]), np.array([[10.0, 8.0, 10.0]])])

    # Include an unused vertex far away to verify vertex compaction.
    v_pad = np.vstack([vo, np.array([[1000.0, 1000.0, 1000.0]], dtype=np.float64)])
    ref = float(mesh_offset.min_unsigned_distance_to_mesh(v_pad, fo, pts))
    assert ref == 0.0

    # Strictly positive query cloud (outside the box by >= 0.75 mm).
    pts_far = rng.uniform([22.0, 18.0, 12.0], [28.0, 24.0, 18.0], size=(800, 3))
    pts_far = np.vstack([pts_far, np.array([[10.0, 8.0, 11.375]])])
    ref_far = float(mesh_offset.min_unsigned_distance_to_mesh(v_pad, fo, pts_far))
    assert abs(ref_far - 1.375) <= 1e-12

    # Native C++17 BVH path.
    monkeypatch.setenv("IVN_BVH_LIB", str(native_bvh_lib))
    _bvh_native._LIB_CACHE.clear()
    assert _bvh_native.bvh_available()
    d_nat_zero = pm._min_unsigned_distance_fast(v_pad, fo, pts)
    d_nat_far = pm._min_unsigned_distance_fast(v_pad, fo, pts_far)
    d_nat_bnd = pm._min_unsigned_distance_fast(v_pad, fo, pts_far, max_bound_mm=0.5)
    assert d_nat_zero == 0.0
    assert abs(d_nat_far - ref_far) <= 1e-12
    assert abs(d_nat_bnd - 0.5) <= 1e-12

    # Automatic exact NumPy fallback path.
    monkeypatch.setattr(_bvh_native, "bvh_available", lambda *a, **kw: False)
    d_np_zero = pm._min_unsigned_distance_fast(v_pad, fo, pts)
    d_np_far = pm._min_unsigned_distance_fast(v_pad, fo, pts_far)
    d_np_bnd = pm._min_unsigned_distance_fast(v_pad, fo, pts_far, max_bound_mm=0.5)
    assert d_np_zero == 0.0
    assert abs(d_np_far - ref_far) <= 1e-12
    assert abs(d_np_bnd - 0.5) <= 1e-12

    # Empty query cloud returns +inf; malformed inputs fail closed identically.
    assert math.isinf(pm._min_unsigned_distance_fast(vo, fo, np.empty((0, 3), dtype=np.float64)))
    with pytest.raises(mesh_offset.MeshOffsetError):
        pm._min_unsigned_distance_fast(vo, np.empty((0, 3), dtype=np.int64), pts_far)


def test_ray_and_slice_index_exact_parity_se3() -> None:
    vo, fo = _make_subdivided_box(16.0, 14.0, 10.0, nx=8, ny=8, nz=6)
    vi, fi = _make_subdivided_box(10.0, 8.0, 5.0, nx=6, ny=6, nz=4, origin=(3.0, 3.0, 2.5), invert=True)
    # Build a single-component box with a hollow cavity via outer shell check + multi-comp shell test.
    v_hollow = np.vstack([vo, vi])
    f_hollow = np.vstack([fo, fi + len(vo)])
    n_hollow = _face_normals(v_hollow, f_hollow)

    rot = Rotation.from_euler("xyz", [33.0, -58.0, 112.0], degrees=True).as_matrix()
    shift = np.array([987.5, -1042.25, 1009.75], dtype=np.float64)
    n_hat_base = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for label, v_cur, n_hat in (
        ("identity", v_hollow, n_hat_base),
        ("se3_1000mm", v_hollow @ rot.T + shift[None, :], rot @ n_hat_base),
    ):
        v_rel = v_cur - v_cur[0:1]
        accel = pm._RayAndSliceIndex(v_rel, f_hollow, n_hollow @ (np.eye(3) if label == "identity" else rot.T), n_hat, is_closed_manifold=True)
        assert accel.use_xy_bvh and accel.use_z_buckets

        # Sample points: cavity center, solid walls, exterior, grazing edges/vertices, exact face plane.
        local_pts = np.array(
            [
                [8.0, 7.0, 5.0],    # cavity air
                [1.5, 7.0, 5.0],    # solid wall
                [8.0, 7.0, 1.0],    # bottom solid wall
                [8.0, 7.0, 12.0],   # exterior above
                [8.0, 7.0, -2.0],   # exterior below
                [4.0, 4.0, 5.0],    # grid line grazing ray (falls back safely)
                [8.0, 7.0, 0.0],    # exact on base face (falls back safely)
                [3.0, 3.0, 2.5],    # exact inner corner
            ],
            dtype=np.float64,
        )
        pts = local_pts if label == "identity" else (local_pts @ rot.T + shift[None, :])
        pts_rel = pts - v_cur[0:1]

        n_cur = n_hollow if label == "identity" else (n_hollow @ rot.T)
        for q in pts_rel:
            for sgn in (1.0, -1.0):
                d_vec = n_hat if sgn >= 0.0 else -n_hat
                ref_h = pm._ray_hits_mesh_all(q, d_vec, v_rel, f_hollow, n_cur)
                got_h = accel.ray_hits_axis(q, sgn)
                assert len(got_h) == len(ref_h), f"{label} sgn={sgn}: {got_h} vs {ref_h}"
                for (tr, fr, dr), (tg, fg, dg) in zip(ref_h, got_h):
                    assert fg == fr and abs(tg - tr) <= 1e-12 and abs(dg - dr) <= 1e-12

            w_ref = pm._winding_number_point(q, v_rel, f_hollow)
            w_got = accel.winding_number_point(q)
            assert abs(w_got - w_ref) <= 1e-6, f"{label}: winding mismatch {w_got} vs {w_ref}"

            c_ref = pm._point_in_closed_2d_cavity_loop(q, n_hat, v_rel, f_hollow)
            c_got = accel.point_in_closed_2d_cavity_loop(q)
            assert c_got is c_ref, f"{label}: cavity loop mismatch {c_got} vs {c_ref}"

        neg_ref = pm._rays_hit_mesh_any_bvh(pts_rel, -n_hat, v_rel, f_hollow, t_min=pm._RAY_HIT_EPS_MM, leaf_pad=1e-6)
        neg_got = accel.rays_hit_any_neg_n(pts_rel, t_min=pm._RAY_HIT_EPS_MM)
        assert np.array_equal(neg_got, neg_ref), f"{label}: rays_hit_any_neg_n mismatch"


def test_face_components_for_subset_exact_parity() -> None:
    assert pm._face_components_for_subset(np.empty((0, 3), dtype=np.int64)) == []
    one = np.array([[5, 6, 7]], dtype=np.int64)
    assert [c.tolist() for c in pm._face_components_for_subset(one)] == [[0]]

    # 3 components including a bowtie vertex-sharing pair (0 and 1 share vertex 2).
    sub = np.array(
        [
            [0, 1, 2],
            [2, 3, 4],
            [10, 11, 12],
            [12, 13, 14],
            [20, 21, 22],
        ],
        dtype=np.int64,
    )
    got = {tuple(sorted(c.tolist())) for c in pm._face_components_for_subset(sub)}
    assert got == _ref_dfs_components(sub)


def test_evaluate_hollow_print_readiness_se3_and_adversarial() -> None:
    vo, fo = _make_subdivided_box(20.0, 16.0, 10.0, nx=8, ny=6, nz=4)
    vi, fi = _make_subdivided_box(14.0, 10.0, 5.0, nx=6, ny=4, nz=3, origin=(3.0, 3.0, 2.5), invert=True)
    vh = np.vstack([vo, vi])
    fh = np.vstack([fo, fi + len(vo)])

    drain = pm.DrainHoleSpec(hole_id="DRAIN_1", center_lps=(10.0, 8.0, 0.0), radius_mm=1.2, axis_lps=(0.0, 0.0, 1.0))
    mounts = (
        pm.ArticulatorMountSpec(mount_id="MNT_L", center_lps=(4.0, 8.0, 0.0), radius_mm=1.5),
        pm.ArticulatorMountSpec(mount_id="MNT_R", center_lps=(16.0, 8.0, 0.0), radius_mm=1.5),
    )
    kw = dict(
        min_wall_thickness_mm=2.0,
        min_base_contact_area_mm2=200.0,
        max_base_planarity_tol_mm=0.25,
        min_drain_radius_mm=0.75,
        min_mount_edge_margin_mm=1.0,
        is_hollow=True,
    )
    qc_ref = pm.evaluate_hollow_print_readiness(
        vh, fh, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        drain_holes=(drain,), articulator_mounts=mounts, **kw,
    )
    assert qc_ref.overall_status == "PASS"
    assert abs(qc_ref.measured_min_wall_thickness_mm - 2.5) <= 1e-9

    # SE(3) rotation + ~1000 mm translation invariance.
    rot = Rotation.from_euler("xyz", [41.0, -33.0, 127.0], degrees=True).as_matrix()
    shift = np.array([1034.5, -978.25, 1021.0], dtype=np.float64)
    vh_se3 = vh @ rot.T + shift[None, :]
    n_se3 = tuple(float(c) for c in (rot @ np.array([0.0, 0.0, 1.0])))
    d_se3 = pm.DrainHoleSpec(
        hole_id="DRAIN_1",
        center_lps=tuple(float(c) for c in (rot @ np.array([10.0, 8.0, 0.0]) + shift)),
        radius_mm=1.2,
        axis_lps=n_se3,
    )
    m_se3 = tuple(
        pm.ArticulatorMountSpec(
            mount_id=ms.mount_id,
            center_lps=tuple(float(c) for c in (rot @ np.asarray(ms.center_lps) + shift)),
            radius_mm=ms.radius_mm,
        )
        for ms in mounts
    )
    qc_se3 = pm.evaluate_hollow_print_readiness(
        vh_se3, fh, build_plate_normal_lps=n_se3, base_plane_point_lps=tuple(float(c) for c in shift),
        drain_holes=(d_se3,), articulator_mounts=m_se3, **kw,
    )
    assert qc_se3.overall_status == qc_ref.overall_status
    assert qc_se3.base_face_count == qc_ref.base_face_count
    assert abs(qc_se3.base_contact_area_mm2 - qc_ref.base_contact_area_mm2) <= 1e-9
    assert abs(qc_se3.base_planarity_error_mm - qc_ref.base_planarity_error_mm) <= 1e-9
    assert abs(qc_se3.measured_min_wall_thickness_mm - qc_ref.measured_min_wall_thickness_mm) <= 1e-9

    # Thin V-notch slab fails wall_thickness.
    vn, fn_ = _make_v_notch_slab(nx=16, ny=16, nz=5, notch_min_z=0.65, jitter_amp=0.006)
    qc_thin = pm.evaluate_hollow_print_readiness(
        vn, fn_, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.2, min_base_contact_area_mm2=50.0, max_base_planarity_tol_mm=0.25,
        min_drain_radius_mm=0.75, min_mount_edge_margin_mm=1.0, is_hollow=False,
    )
    assert qc_thin.overall_status == "FAIL" and "wall_thickness" in qc_thin.failed_checks
    assert qc_thin.measured_min_wall_thickness_mm < 1.0

    # Thin inter-cavity septum fails wall_thickness (exercises max_bound_mm path).
    vc1, fc1 = _make_subdivided_box(5.0, 8.0, 5.0, nx=3, ny=3, nz=2, origin=(3.0, 4.0, 2.5), invert=True)
    vc2, fc2 = _make_subdivided_box(5.0, 8.0, 5.0, nx=3, ny=3, nz=2, origin=(8.4, 4.0, 2.5), invert=True)
    v_sep = np.vstack([vo, vc1, vc2])
    f_sep = np.vstack([fo, fc1 + len(vo), fc2 + len(vo) + len(vc1)])
    qc_sep = pm.evaluate_hollow_print_readiness(
        v_sep, f_sep, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.0, min_base_contact_area_mm2=100.0, max_base_planarity_tol_mm=0.25,
        min_drain_radius_mm=0.75, min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_sep.overall_status == "FAIL" and "wall_thickness" in qc_sep.failed_checks
    assert abs(qc_sep.measured_min_wall_thickness_mm - 0.4) <= 1e-9

    # Fail-closed rejections: open/non-manifold, inverted, self-intersecting, solid-claiming-hollow.
    for bad_v, bad_f, bad_hollow in (
        (vh, fh[1:], True),
        (vo, fo[:, [0, 2, 1]], False),
        (vo, fo, True),
    ):
        with pytest.raises(pm.PrintModelError):
            pm.evaluate_hollow_print_readiness(
                bad_v, bad_f, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
                min_wall_thickness_mm=1.0, min_base_contact_area_mm2=50.0, max_base_planarity_tol_mm=0.25,
                min_drain_radius_mm=0.75, min_mount_edge_margin_mm=1.0, is_hollow=bad_hollow,
            )

    vo_dent = vo.copy()
    top_c = int(np.argmin(np.sum((vo_dent - np.array([10.0, 8.0, 10.0])) ** 2, axis=1)))
    vo_dent[top_c, 2] = -2.0
    with pytest.raises(pm.PrintModelError):
        pm.evaluate_hollow_print_readiness(
            vo_dent, fo, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
            min_wall_thickness_mm=1.0, min_base_contact_area_mm2=50.0, max_base_planarity_tol_mm=0.25,
            min_drain_radius_mm=0.75, min_mount_edge_margin_mm=1.0, is_hollow=False,
        )


def test_wall_clock_speedup_vs_reference() -> None:
    vo, fo = _make_subdivided_box(20.0, 16.0, 10.0, nx=22, ny=20, nz=12)
    assert len(fo) >= 3500
    n_vo = _face_normals(vo, fo)
    n_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # 1. _self_intersections_fast vs mesh_selfint.self_intersections (use best-of-2 to reduce CPU jitter)
    vo_s, fo_s = _make_subdivided_box(20.0, 16.0, 10.0, nx=28, ny=26, nz=14)
    dt_si_ref = math.inf
    dt_si_fast = math.inf
    c_ref = -1
    c_fast = -1
    for _ in range(2):
        t0 = time.perf_counter()
        c_ref = mesh_selfint.self_intersections(vo_s, fo_s, check_patch=True)[0]
        dt_si_ref = min(dt_si_ref, time.perf_counter() - t0)
        t1 = time.perf_counter()
        c_fast = pm._self_intersections_fast(vo_s, fo_s, check_patch=True)[0]
        dt_si_fast = min(dt_si_fast, time.perf_counter() - t1)
    assert c_fast == c_ref == 0
    assert dt_si_fast < dt_si_ref

    # 2. _RayAndSliceIndex vs brute-force per-query reference across 40 probes
    rng = np.random.default_rng(9081)
    qs = rng.uniform([1.0, 1.0, 0.5], [19.0, 15.0, 9.5], size=(40, 3))
    t2 = time.perf_counter()
    ref_hits = [pm._ray_hits_mesh_all(q, n_hat, vo, fo, n_vo) for q in qs]
    ref_w = [pm._winding_number_point(q, vo, fo) for q in qs]
    ref_c = [pm._point_in_closed_2d_cavity_loop(q, n_hat, vo, fo) for q in qs]
    dt_idx_ref = time.perf_counter() - t2

    t3 = time.perf_counter()
    accel = pm._RayAndSliceIndex(vo, fo, n_vo, n_hat, is_closed_manifold=True)
    got_hits = [accel.ray_hits_axis(q, 1.0) for q in qs]
    got_w = [accel.winding_number_point(q) for q in qs]
    got_c = [accel.point_in_closed_2d_cavity_loop(q) for q in qs]
    dt_idx_fast = time.perf_counter() - t3

    assert [len(x) for x in got_hits] == [len(x) for x in ref_hits]
    assert all(abs(a - b) <= 1e-6 for a, b in zip(got_w, ref_w))
    assert got_c == ref_c
    assert dt_idx_ref >= 2.0 * dt_idx_fast


def test_adversarial_pre_audit_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(20261219)

    # 1. _self_intersections_fast: 1500 mm SE(3) slivers, 45-deg near-tie drop axis, 1e155 no warning.
    vf, ff = _make_flat_grid(nx=20, ny=20, size=10.0)
    rot45 = Rotation.from_euler("xyz", [45.0, 0.0, 0.0], degrees=True).as_matrix()
    vf45 = vf @ rot45.T + np.array([1500.0, -1500.0, 1500.0], dtype=np.float64)
    vf45_ulp = vf45 + rng.integers(-2, 3, size=vf45.shape) * np.spacing(1500.0)
    vf45_fold = vf45_ulp.copy()
    vf45_fold[10 * 21 + 11] = vf45_fold[10 * 21 + 10] + (rot45 @ np.array([0.2, 0.2, 0.0]))
    for arr_v in (vf45_ulp, vf45_fold):
        cr, _, pr = mesh_selfint.self_intersections(arr_v, ff, check_patch=True, return_pairs=True)
        cf, _, pf = pm._self_intersections_fast(arr_v, ff, check_patch=True, return_pairs=True)
        assert cf == cr and _canonical_pair_set(pf) == _canonical_pair_set(pr)

    vb, fb = _make_subdivided_box(12.0, 10.0, 6.0, nx=10, ny=10, nz=6)
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        cr_hi, _, pr_hi = mesh_selfint.self_intersections(vb * 1e155, fb, check_patch=True, return_pairs=True)
        cf_hi, _, pf_hi = pm._self_intersections_fast(vb * 1e155, fb, check_patch=True, return_pairs=True)
    assert cf_hi == cr_hi and _canonical_pair_set(pf_hi) == _canonical_pair_set(pr_hi)
    assert not [w for w in caught if "print_model.py" in str(w.filename)]

    # 2. _min_unsigned_distance_fast: knn validation, BVH error/NaN/clamp fallbacks, 1e6 shift NumPy fallback.
    v_tri = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]], dtype=np.float64)
    f_tri = np.array([[0, 1, 2]], dtype=np.int64)
    q_tri = np.array([[6.0, 6.0, 1e-4]], dtype=np.float64)
    for bad_knn in (0, -1, True):
        with pytest.raises(mesh_offset.MeshOffsetError):
            pm._min_unsigned_distance_fast(v_tri, f_tri, q_tri, knn=bad_knn)

    monkeypatch.setattr(_bvh_native, "bvh_available", lambda *a, **kw: True)
    for exc_cls in (_bvh_native.BVHUnavailableError, OSError):
        def _fail(*_a, _exc=exc_cls, **_kw):
            raise _exc("unavailable")

        monkeypatch.setattr(_bvh_native, "batch_unsigned_distance", _fail)
        assert abs(pm._min_unsigned_distance_fast(v_tri, f_tri, q_tri) - 1e-4) <= 1e-12

    monkeypatch.setattr(_bvh_native, "batch_unsigned_distance", lambda *_a, **_kw: np.array([999.0]))
    assert abs(pm._min_unsigned_distance_fast(v_tri, f_tri, q_tri, max_bound_mm=0.25) - 0.25) <= 1e-12
    monkeypatch.setattr(_bvh_native, "batch_unsigned_distance", lambda *_a, **_kw: np.array([float("nan")]))
    assert abs(pm._min_unsigned_distance_fast(v_tri, f_tri, q_tri) - 1e-4) <= 1e-12

    monkeypatch.setattr(_bvh_native, "bvh_available", lambda *a, **kw: False)
    v_sh = v_tri + 1e6
    q_sh = q_tri + 1e6
    d_ref_sh = float(mesh_offset.min_unsigned_distance_to_mesh(v_sh, f_tri, q_sh))
    d_fast_sh = pm._min_unsigned_distance_fast(v_sh, f_tri, q_sh)
    assert d_fast_sh <= d_ref_sh + 1e-12 and abs(d_fast_sh - d_ref_sh) <= 1e-10

    # 3. _RayAndSliceIndex: exact tilted cavity ceiling/floor plane parity at 1500 mm SE(3).
    vo, fo = _make_subdivided_box(16.0, 14.0, 10.0, nx=8, ny=8, nz=6)
    vi, fi = _make_subdivided_box(10.0, 8.0, 5.0, nx=6, ny=6, nz=4, origin=(3.0, 3.0, 2.5), invert=True)
    vh = np.vstack([vo, vi])
    fh = np.vstack([fo, fi + len(vo)])
    nh = _face_normals(vh, fh)
    n_base = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    local_planes = np.array(
        [[8.0, 7.0, 2.5], [8.0, 7.0, 7.5], [8.0, 7.0, 5.0], [8.0, 7.0, 0.0], [8.0, 7.0, 10.0]],
        dtype=np.float64,
    )
    for _ in range(10):
        rot = Rotation.random(random_state=rng).as_matrix()
        shift = rng.uniform(-1500.0, 1500.0, size=3)
        vc = vh @ rot.T + shift[None, :]
        nc = nh @ rot.T
        n_hat = rot @ n_base
        accel = pm._RayAndSliceIndex(vc, fh, nc, n_hat, is_closed_manifold=True)
        assert accel.use_xy_bvh and accel.use_z_buckets
        for q in local_planes @ rot.T + shift[None, :]:
            assert accel.point_in_closed_2d_cavity_loop(q) is pm._point_in_closed_2d_cavity_loop(q, n_hat, vc, fh)
            assert abs(accel.winding_number_point(q) - pm._winding_number_point(q, vc, fh)) <= 1e-6
