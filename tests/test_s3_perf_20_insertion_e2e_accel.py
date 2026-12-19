"""S3-PERF-20: End-to-end exact acceleration tests for ivn/insertion.py.

Verifies zero false negatives, exact bit-identical / <= 1e-12 parity vs clean-room
baseline invariants across backends, hierarchical _Grid2D subgrids, halfedge
manifold disk/triangle certificates, outer-polygon footprint fast path, 16-angle
probe reject soundness, SE(3) +1000 mm / SO(3) invariance, Python 3.9+ AST
compatibility, and fail-closed safety guards.
"""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import shutil
import subprocess
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import _bvh_native as bvh, frames, insertion as ins
from ivn.guide_body import FootprintSpec
from tests.test_insertion import revolve
from tests.test_mesh_offset import box, icosphere

REPO = Path(__file__).resolve().parents[1]
DOWN = np.array([0.0, 0.0, -1.0])


@pytest.fixture(scope="module")
def native_lib(tmp_path_factory):
    path = os.environ.get("IVN_BVH_LIB")
    if path:
        bvh.load_bvh_library(lib_path=path)
        return Path(path)
    if not any(shutil.which(name) for name in ("clang++", "g++", "cl")):
        pytest.skip("No C++17 compiler or IVN_BVH_LIB")
    from native.ivn_bvh.build_bvh import build_bvh

    return build_bvh(out_dir=tmp_path_factory.mktemp("s3_perf_20_bvh"))


@pytest.fixture
def native(native_lib, monkeypatch):
    monkeypatch.setenv("IVN_BVH_LIB", str(native_lib))
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
    monkeypatch.delenv("IVN_USE_NATIVE_CPP", raising=False)
    return native_lib


def _assert_same_undercut_map(a: ins.UndercutMap, b: ins.UndercutMap) -> None:
    assert int(np.logical_xor(a.is_undercut, b.is_undercut).sum()) == 0
    np.testing.assert_array_equal(a.undercut_angle_deg, b.undercut_angle_deg)
    np.testing.assert_array_equal(a.signed_draft_deg, b.signed_draft_deg)
    if a.depth_mm is not None:
        assert int(np.logical_xor(np.isnan(a.depth_mm), np.isnan(b.depth_mm)).sum()) == 0
        fin = np.isfinite(a.depth_mm)
        if np.any(fin):
            np.testing.assert_allclose(a.depth_mm[fin], b.depth_mm[fin], rtol=0.0, atol=1e-12)
    if a.above_limit is not None:
        assert int(np.logical_xor(a.above_limit, b.above_limit).sum()) == 0
    if a.face_is_undercut is not None:
        assert int(np.logical_xor(a.face_is_undercut, b.face_is_undercut).sum()) == 0


def _assert_same_check(a: ins.InsertionCheck, b: ins.InsertionCheck) -> None:
    assert a.status == b.status
    assert a.passed == b.passed
    assert a.sign_status == b.sign_status
    assert a.ratio_passed == b.ratio_passed
    assert a.n_region_faces == b.n_region_faces
    assert abs(a.fraction - b.fraction) <= 1e-12
    assert abs(a.undercut_area_mm2 - b.undercut_area_mm2) <= 1e-11
    assert abs(a.region_area_mm2 - b.region_area_mm2) <= 1e-11


def _load_disk_covered_oracle(sh: ins._ShadowMesh2D, P: np.ndarray) -> np.ndarray:
    """Reference exact disk_covered bypassing halfedge/probe accelerators."""
    n = len(P)
    out = np.zeros(n, dtype=bool)
    if n == 0 or sh.K == 0:
        return out
    Pc = P - sh.origin
    pu = (Pc @ sh.u).tolist()
    pv = (Pc @ sh.v).tolist()
    pz = (Pc @ sh.r).tolist()
    eps = sh.eps
    tol_z = sh.tol_z
    eff_r = eps - 1e-11 * eps
    eff_r2 = eff_r * eff_r
    tol_pt = max(1e-12 * max(sh.scale, 1.0), 1e-11 * eps)
    pad = eps + 1e-11 * max(sh.scale, eps, 1.0)
    edge_tol = max(1e-12 * max(sh.scale, 1.0), 1e-11 * eps)
    min_seg_eps = 1e-11 * eps
    tu_l, tv_l, tz_l, bu0_l, bu1_l, bv0_l, bv1_l, zmax_l, *_ = sh._ensure_py_cache()
    for i in range(n):
        px, py, z_thr = pu[i], pv[i], pz[i] + eps
        z_req = z_thr + tol_z
        polys_data = []
        u_lo = v_lo = float("inf")
        u_hi = v_hi = float("-inf")
        center_in = False
        single_full = False
        for j in range(sh.K):
            if zmax_l[j] <= z_req:
                continue
            if bu1_l[j] < px - pad or bu0_l[j] > px + pad or bv1_l[j] < py - pad or bv0_l[j] > py + pad:
                continue
            tz_j = tz_l[j]
            tu_j, tv_j = tu_l[j], tv_l[j]
            poly = ins._clip_tri_linear_ge_zero(
                (tu_j[0], tv_j[0]), (tu_j[1], tv_j[1]), (tu_j[2], tv_j[2]),
                tz_j[0] - z_thr, tz_j[1] - z_thr, tz_j[2] - z_thr, tol_z,
            )
            if poly is None:
                continue
            bx0, bx1, by0, by1 = ins._poly2d_bbox(poly)
            if bx1 < px - pad or bx0 > px + pad or by1 < py - pad or by0 > py + pad:
                continue
            edges_k = []
            min_in = float("inf")
            for k in range(len(poly)):
                ax, ay = poly[k]
                bx, by = poly[(k + 1) % len(poly)]
                ex, ey = bx - ax, by - ay
                el = math.hypot(ex, ey)
                if el <= 1e-14:
                    continue
                tx, ty = ex / el, ey / el
                inx, iny = -ty, tx
                cd = ax * inx + ay * iny
                sd = px * inx + py * iny - cd
                if sd < min_in:
                    min_in = sd
                edges_k.append((ax, ay, tx, ty, el, inx, iny, cd))
            if len(edges_k) < 3 or min_in <= -eff_r:
                continue
            if min_in >= eff_r:
                single_full = True
                break
            if min_in >= -tol_pt:
                center_in = True
            u_lo, u_hi = min(u_lo, bx0), max(u_hi, bx1)
            v_lo, v_hi = min(v_lo, by0), max(v_hi, by1)
            polys_data.append((min_in, edges_k))
        if single_full:
            out[i] = True
            continue
        if (not center_in) or len(polys_data) < 2:
            continue
        if u_lo > px - eff_r or u_hi < px + eff_r or v_lo > py - eff_r or v_hi < py + eff_r:
            continue
        polys_data.sort(key=lambda item: item[0], reverse=True)
        pe = [it[1] for it in polys_data]
        pc = [[(e[5], e[6], e[7]) for e in ek] for ek in pe]
        cov_all = True
        for k in range(len(pe)):
            for ax, ay, tx, ty, el, inx, iny, cdk in pe[k]:
                dp = px * inx + py * iny - cdk
                if dp * dp >= eff_r2:
                    continue
                hc = math.sqrt(eff_r2 - dp * dp)
                sc = (px - ax) * tx + (py - ay) * ty
                s0, s1 = max(0.0, sc - hc), min(el, sc + hc)
                if s1 - s0 <= min_seg_eps:
                    continue
                gap_tol = 1e-9 * max(eps, s1 - s0)
                ivs = []
                for kp in range(len(pe)):
                    if kp == k:
                        continue
                    u0, u1, ok = s0, s1, True
                    for cinx, ciny, cd in pc[kp]:
                        g0 = ax * cinx + ay * ciny - cd
                        g1 = tx * cinx + ty * ciny
                        v0, v1 = g0 + u0 * g1, g0 + u1 * g1
                        if -edge_tol <= v0 <= edge_tol and -edge_tol <= v1 <= edge_tol:
                            if (-inx) * cinx + (-iny) * ciny <= 1e-9:
                                ok = False
                                break
                        elif v0 < -edge_tol and v1 < -edge_tol:
                            ok = False
                            break
                        elif v0 >= -edge_tol and v1 >= -edge_tol:
                            continue
                        elif abs(g1) <= 1e-30:
                            ok = False
                            break
                        else:
                            sc_cut = -g0 / g1
                            if g1 > 0.0:
                                u0 = max(u0, sc_cut)
                            else:
                                u1 = min(u1, sc_cut)
                            if u1 - u0 <= min_seg_eps:
                                ok = False
                                break
                    if ok and u1 - u0 > min_seg_eps:
                        ivs.append((u0, u1))
                ivs.sort()
                reach = s0
                for lo, hi in ivs:
                    if lo > reach + gap_tol:
                        break
                    reach = max(reach, hi)
                if reach < s1 - gap_tol:
                    cov_all = False
                    break
            if not cov_all:
                break
        out[i] = cov_all
    return out


def _make_grid_with_many_large_boxes(seed: int = 11):
    rng = np.random.default_rng(seed)
    n_small = 20000
    n_med = 250
    n_huge = 20
    k = n_small + n_med + n_huge
    x0 = rng.uniform(-20.0, 20.0, k)
    y0 = rng.uniform(-20.0, 20.0, k)
    w = np.empty(k)
    h = np.empty(k)
    w[:n_small] = rng.uniform(0.05, 0.3, n_small)
    h[:n_small] = rng.uniform(0.05, 0.3, n_small)
    w[n_small:n_small + n_med] = rng.uniform(6.0, 9.0, n_med)
    h[n_small:n_small + n_med] = rng.uniform(6.0, 9.0, n_med)
    w[n_small + n_med:] = rng.uniform(35.0, 50.0, n_huge)
    h[n_small + n_med:] = rng.uniform(35.0, 50.0, n_huge)
    zmax = rng.uniform(-10.0, 20.0, k)
    return x0, x0 + w, y0, y0 + h, zmax


def test_grid2d_large_subgrid_and_huge_exact_superset():
    x0, x1, y0, y1, zmax = _make_grid_with_many_large_boxes(11)
    g = ins._Grid2D(x0, x1, y0, y1, sort_zmax=zmax)
    assert g._large_subgrid is not None
    assert len(g.large_arr) > 100
    assert g._huge_arr.size < g.large_arr.size

    rng = np.random.default_rng(22)
    zmax_l = zmax.tolist()
    for _ in range(100):
        qx0 = float(rng.uniform(-25.0, 25.0))
        qy0 = float(rng.uniform(-25.0, 25.0))
        qx1 = qx0 + float(rng.uniform(0.0, 3.0))
        qy1 = qy0 + float(rng.uniform(0.0, 3.0))
        zt = float(rng.uniform(-12.0, 22.0))
        bf = set(np.nonzero((x1 >= qx0) & (x0 <= qx1) & (y1 >= qy0) & (y0 <= qy1))[0].tolist())
        bf_z = set(np.nonzero((x1 >= qx0) & (x0 <= qx1) & (y1 >= qy0) & (y0 <= qy1) & (zmax > zt))[0].tolist())
        got = set(g.query_box(qx0, qx1, qy0, qy1))
        got_z = set(g.query_box_above_z(qx0, qx1, qy0, qy1, zt, zmax_l))
        assert bf.issubset(got)
        assert bf_z.issubset(got_z)
        assert all(zmax_l[idx] > zt for idx in got_z)

    # Also test queries completely outside the domain
    assert g.query_box(1000.0, 1001.0, 1000.0, 1001.0) == []
    assert g.query_box_above_z(1000.0, 1001.0, 1000.0, 1001.0, -100.0, zmax_l) == []


def test_narrow_slit_between_two_occluders_never_false_positive():
    # Two coplanar roof triangles above z=1.0 separated by a narrow gap of width 1e-4 mm
    # oriented at an odd angle between the 16 circle probe rays -> MUST return False.
    gap = 1e-4
    ang = 0.193  # intentionally between 0, pi/8, pi/4...
    ca, sa = math.cos(ang), math.sin(ang)

    def rot(x, y):
        return (ca * x - sa * y, sa * x + ca * y)

    p0 = rot(-2.0, gap * 0.5)
    p1 = rot(2.0, gap * 0.5)
    p2 = rot(2.0, 2.0)
    p3 = rot(-2.0, 2.0)
    q0 = rot(-2.0, -2.0)
    q1 = rot(2.0, -2.0)
    q2 = rot(2.0, -gap * 0.5)
    q3 = rot(-2.0, -gap * 0.5)
    V = np.array([
        [p0[0], p0[1], 1.0], [p1[0], p1[1], 1.0], [p2[0], p2[1], 1.0], [p3[0], p3[1], 1.0],
        [q0[0], q0[1], 1.0], [q1[0], q1[1], 1.0], [q2[0], q2[1], 1.0], [q3[0], q3[1], 1.0],
    ], dtype=np.float64)
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
    sh = ins._ShadowMesh2D(V, F, np.array([0.0, 0.0, 1.0]), 0.05)
    # 32 points along the slit and shifted offsets (forces vectorized probe path >= 16)
    pts = np.array([[0.01 * i, 0.0, 0.0] for i in range(-10, 10)], dtype=np.float64)
    got = sh.disk_covered(pts)
    ref = _load_disk_covered_oracle(sh, pts)
    assert not got.any()
    np.testing.assert_array_equal(got, ref)


def test_secondary_sheet_halfedge_and_nonmanifold_fallback():
    # Two-layer overhang: front triangle at z=1.0 has a silhouette edge along x=0;
    # back sheet (4 triangles covering [-2, 2]^2) at z=2.0 cleanly covers disk D(p, 0.05).
    V = np.array([
        # Front half-plane (z=1.0, x in [-2, 0])
        [-2.0, -2.0, 1.0], [0.0, -2.0, 1.0], [0.0, 2.0, 1.0], [-2.0, 2.0, 1.0],
        # Back full square (z=2.0, split into 4 triangles meeting at (0,0))
        [-2.0, -2.0, 2.0], [2.0, -2.0, 2.0], [2.0, 2.0, 2.0], [-2.0, 2.0, 2.0], [0.0, 0.0, 2.0],
        # Extra non-manifold fin attached to shared edge (4, 8)
        [0.0, -1.0, 3.0],
    ], dtype=np.float64)
    F = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8],
        [4, 8, 9],  # non-manifold third face on edge (4, 8)
    ], dtype=np.int64)
    sh = ins._ShadowMesh2D(V, F, np.array([0.0, 0.0, 1.0]), 0.05)
    # Verify non-manifold edge twin is marked -1
    sh._ensure_halfedge()
    tw = np.asarray(sh._twin_list, dtype=np.int64).reshape(-1, 3)
    assert np.any(tw == -1)
    # Points right under the front silhouette edge x=0 AND near the non-manifold edge
    pts = np.array([
        [-0.01, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [-0.5, -0.5, 0.0],
        [-0.5, -0.49, 0.0],
        [1.99, 0.0, 0.0],  # sticks out past back sheet -> False!
    ] * 4, dtype=np.float64)
    first = np.zeros(len(pts), dtype=np.int64)  # force front silhouette face as first hit
    got = sh.disk_covered(pts, first_faces=first)
    ref = _load_disk_covered_oracle(sh, pts)
    np.testing.assert_array_equal(got, ref)
    assert got[0] and got[1] and got[2] and not got[4]


def test_disk_covered_matches_oracle_clipped_and_grazing_se3():
    v, f = revolve([(0, 0), (1.0, 0), (1.0, 2.0), (2.2, 2.5), (2.2, 4.0), (0, 4.0)], nseg=24)
    rng = np.random.default_rng(77)
    for seed in (0, 13, 91):
        R = Rotation.random(random_state=seed).as_matrix()
        t = np.array([1000.0, -1000.0, 1000.0])
        Vt = v @ R.T + t
        d = R @ np.array([0.21, -0.34, -1.0])
        d /= np.linalg.norm(d)
        eps = 0.08
        occ = ins._Occluder(Vt, f, -d, eps)
        pts = np.vstack([Vt, Vt + rng.uniform(-0.1, 0.1, Vt.shape)])
        hit_faces = np.full(len(pts), -1, dtype=np.int64)
        hit = occ._shadow.point_hit(pts, out_faces=hit_faces)
        idx = np.nonzero(hit)[0]
        got = occ._shadow.disk_covered(pts[idx], first_faces=hit_faces[idx])
        ref = _load_disk_covered_oracle(occ._shadow, pts[idx])
        assert int(np.logical_xor(got, ref).sum()) == 0, f"seed={seed}"


@pytest.mark.parametrize("seed", [0, 31, 67])
def test_concave_arch_footprint_outer_whole_in_and_se3_parity(native, seed):
    v, f = icosphere(3.0, 3)
    # Build a concave horseshoe polygon (similar to real dental arch footprints)
    th = np.linspace(-0.75 * math.pi, 0.75 * math.pi, 24)
    outer = np.column_stack([3.2 * np.cos(th), 3.2 * np.sin(th)])
    inner = np.column_stack([1.2 * np.cos(th[::-1]), 1.2 * np.sin(th[::-1])])
    poly = np.vstack([outer, inner])

    pose = np.eye(4)
    pose[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    pose[:3, 3] = [1000.0, -1000.0, 1000.0]
    frames.assert_rigid(pose)
    vt = v @ pose[:3, :3].T + pose[:3, 3]
    d_loc = np.array([0.19, -0.27, -1.0])
    d_loc /= np.linalg.norm(d_loc)
    d_w = pose[:3, :3] @ d_loc
    fp_loc = FootprintSpec(poly.tolist(), (0.0, 0.0, 0.0), d_loc, -2.5, 2.5)
    fp_w = FootprintSpec(poly.tolist(), tuple(pose[:3, 3].tolist()), d_w, -2.5, 2.5)
    # Align footprint rotation with pose so local & world footprints match geometrically
    jaw = "upper" if d_w[2] > 0 else "lower"

    c_np = ins.insertion_direction_check((vt, f), d_w, eps=0.05, max_undercut_fraction=0.9, jaw=jaw, footprint=fp_w, backend="numpy")
    c_bv = ins.insertion_direction_check((vt, f), d_w, eps=0.05, max_undercut_fraction=0.9, jaw=jaw, footprint=fp_w, backend="native_bvh")
    _assert_same_check(c_np, c_bv)
    assert c_bv.n_region_faces > 100

    # Verify outer_whole_in produced whole-face entries (None) in interior of concave polygon
    items_a = ins._clip_region_to_footprint(vt, f, fp_w, batch_filter=False)
    items_b = ins._clip_region_to_footprint(vt, f, fp_w, batch_filter=True)
    assert len(items_a) == len(items_b)
    assert any(sub is None for _, sub in items_a)
    for (fa, sa), (fb, sb) in zip(items_a, items_b):
        assert fa == fb
        if sa is None:
            assert sb is None
        else:
            np.testing.assert_array_equal(sa, sb)

    # Also test full scalar + depth map parity across native_bvh vs numpy under SE(3)
    um_np = ins.undercut_map(
        (vt, f), d_w, 0.05,
        depth_cap_mm=1.2, depth_resolution_mm=0.04, depth_steps=12, depth_limit_mm=0.2,
        footprint=fp_w, include_faces=True, backend="numpy",
    )
    um_bv = ins.undercut_map(
        (vt, f), d_w, 0.05,
        depth_cap_mm=1.2, depth_resolution_mm=0.04, depth_steps=12, depth_limit_mm=0.2,
        footprint=fp_w, include_faces=True, backend="native_bvh",
    )
    _assert_same_undercut_map(um_np, um_bv)
    _ = fp_loc


def test_python39_ast_compatibility():
    src = (REPO / "ivn" / "insertion.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="ivn/insertion.py", feature_version=(3, 9))
    assert "from __future__ import annotations" in src[:3000]
    match_cls = getattr(ast, "Match", None)
    if match_cls is not None:
        for node in ast.walk(tree):
            assert not isinstance(node, match_cls), "match/case requires Python 3.10+"


def test_fail_closed_kill_switches_and_nan(native, monkeypatch):
    v, f = box((1.0, 1.0, 1.0))
    p_bad = np.array([[0.0, 0.0, math.nan]])
    sh = ins._ShadowMesh2D(v, f, np.array([0.0, 0.0, 1.0]), 0.05)
    with pytest.raises(ins.InsertionError):
        sh.point_hit(p_bad)
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    with pytest.raises(ins.InsertionError):
        ins.undercut_map((v, f), DOWN, 0.05, backend="native_bvh")
    assert ins.undercut_map((v, f), DOWN, 0.05, backend="auto").backend in ("vtk", "numpy")


def test_real_upper_and_lower_parity_vs_baseline(native):
    bundle_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not bundle_dir or not all(
        (Path(bundle_dir) / k / "manifest.json").is_file() for k in ("real_lower", "real_upper")
    ):
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR missing real_lower/real_upper")
    import importlib.util
    import sys

    sys.path.insert(0, str(REPO / "slicer" / "ImplantVN"))
    from ivn import guide_pipeline as gp

    spec = importlib.util.spec_from_file_location("bench_a11_18", REPO / "scripts" / "bench_a11_18_real_guide.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    class _Args:
        crop_depth = 10.0
        polygon_half_width = 10.0
        big = 0.0
        undercut = "block"
        full_upper = False

    # Load clean baseline 4cb87b32 if reachable in git
    env = dict(os.environ, GIT_CONFIG_GLOBAL="/dev/null")
    proc = subprocess.run(
        ["git", "-C", str(REPO), "show", "4cb87b32:ivn/insertion.py"],
        capture_output=True, text=True, encoding="utf-8", env=env, check=False,
    )
    if proc.returncode != 0:
        pytest.skip("Baseline ref 4cb87b32 unavailable in git history")
    base_mod = types.ModuleType("ivn_insertion_4cb87b32")
    base_mod.__package__ = "ivn"
    sys.modules[base_mod.__name__] = base_mod
    exec(compile(proc.stdout, "ivn_insertion_4cb87b32.py", "exec"), base_mod.__dict__)

    c_u = bench.prepare("real_upper", _Args)
    v_u, f_u, _, _ = bench._closed_mesh(c_u, True, check_si=False)
    d_u = -c_u["site"].up_lps / np.linalg.norm(c_u["site"].up_lps)
    fp_u = gp._footprint(c_u["fpts"], tuple(d_u), c_u["ext"])

    um_base = base_mod.undercut_map(
        (v_u, f_u), d_u, 0.05, depth_cap_mm=2.0, depth_resolution_mm=0.05, depth_limit_mm=0.2,
        footprint=fp_u, include_faces=True, backend="native_bvh",
    )
    um_new = ins.undercut_map(
        (v_u, f_u), d_u, 0.05, depth_cap_mm=2.0, depth_resolution_mm=0.05, depth_limit_mm=0.2,
        footprint=fp_u, include_faces=True, backend="native_bvh",
    )
    _assert_same_undercut_map(um_base, um_new)

    ck_base = base_mod.insertion_direction_check(
        (v_u, f_u), d_u, eps=0.05, max_undercut_fraction=0.5, jaw="upper", footprint=fp_u, backend="native_bvh",
    )
    ck_new = ins.insertion_direction_check(
        (v_u, f_u), d_u, eps=0.05, max_undercut_fraction=0.5, jaw="upper", footprint=fp_u, backend="native_bvh",
    )
    _assert_same_check(ck_base, ck_new)

    c_l = bench.prepare("real_lower", _Args)
    v_l, f_l = c_l["V"], c_l["F"]
    d_l = -c_l["site"].up_lps / np.linalg.norm(c_l["site"].up_lps)
    occ_b, _ = base_mod._make_occluder(v_l, f_l, -d_l, 0.05, "native_bvh")
    occ_n, _ = ins._make_occluder(v_l, f_l, -d_l, 0.05, "native_bvh")
    assert int(np.logical_xor(occ_b.occluded(v_l[::10]), occ_n.occluded(v_l[::10])).sum()) == 0
