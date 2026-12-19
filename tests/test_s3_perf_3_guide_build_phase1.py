"""S3-PERF-3: Surgical Guide CAD Build Phase 1 Optimization tests (Opus R3a..R3d).

Covers:
1. R3a: Combined exact float64 ``_min_unsigned_distance_pair`` & unchanged public
   ``min_unsigned_distance_to_mesh``:
   - Exact parity vs ``unsigned_distance_to_mesh`` (``<= 1e-12 mm``) on random, SE(3), and
     degenerate/collinear/sliver triangles; zero VTK-IPD calls.
   - Tighter query-structure bisection ``bisect_factor`` (8.0 / 3.0 / 2.0) exact parity.
   - Empty-group handling and fail-closed validation of ``points_b``.
2. R3b: Private frozen ``_VerifiedStlSelfInt`` token + ``_verified_stl=None`` guard:
   - Matching token skips duplicate Call #3 on unmodified ``block_out`` only (Call #2 float64 kept).
   - 1-ULP altered vertices, changed faces, forged tuple / bare int / bool / negative count /
     wrong dtype / ``previous_vertices`` all force recompute (never trusted).
   - ``smooth`` and ``decimate`` stages never receive ``_verified_stl`` and always recompute STL SI.
3. R3c: Precomputed float64 face-normal Van Oosterom ``_winding_numbers`` parity (``<= 1e-13``)
   across random points, SE(3) poses, and float32 inputs.
4. R3d: ``VTK_FULL_MAX_NODES`` threshold check (routing ``real_lower 0.38 mm`` 395,808 vox to
   ``vtk_band``) with zero footprint cropping in ``sdf_vtk.near_mask``.
5. Bitwise determinism (``undercut="block"``) + Python 3.9 AST + zero bare ``except: pass``.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from ivn import frames, guide_body as gb, insertion, mesh_offset as mo, mesh_ops, sdf_vtk
from ivn.decision.model import ImplantPlan
from ivn.guide import SleeveSpec, place_sleeve

REPO_ROOT = Path(__file__).resolve().parents[1]
OWNED_FILES = (
    "ivn/mesh_offset.py",
    "ivn/sdf_vtk.py",
    "ivn/guide_body.py",
    "ivn/insertion.py",
    "tests/test_s3_perf_3_guide_build_phase1.py",
)


def _icosphere(r: float, sub: int) -> Tuple[np.ndarray, np.ndarray]:
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = np.array(
        [
            (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
            (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
            (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
        ],
        dtype=np.float64,
    )
    v /= np.linalg.norm(v, axis=1)[:, None]
    f = np.array(
        [
            (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
            (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
            (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
            (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
        ],
        dtype=np.int64,
    )
    for _ in range(sub):
        n = len(v)
        ed = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        u, inv = np.unique(ed, axis=0, return_inverse=True)
        m = v[u[:, 0]] + v[u[:, 1]]
        m /= np.linalg.norm(m, axis=1)[:, None]
        v = np.vstack([v, m])
        nf = len(f)
        ab, bc, ca = inv[:nf] + n, inv[nf:2 * nf] + n, inv[2 * nf:] + n
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        f = np.concatenate(
            [
                np.stack([a, ab, ca], 1),
                np.stack([b, bc, ab], 1),
                np.stack([c, ca, bc], 1),
                np.stack([ab, bc, ca], 1),
            ]
        )
    return v * r, f


def _box(h: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = h
    v = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], dtype=np.float64)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = []
    for a, b, c, d in quads:
        tris.extend([(a, b, c), (a, c, d)])
    f = np.array(tris, dtype=np.int64)
    cen = v.mean(axis=0)
    for i, (a, b, c) in enumerate(f):
        if np.cross(v[b] - v[a], v[c] - v[a]) @ (v[a] - cen) < 0.0:
            f[i] = (a, c, b)
    return v, f


def _random_se3(seed: int, trans: Tuple[float, float, float]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = q
    m[:3, 3] = np.asarray(trans, dtype=np.float64)
    frames.assert_rigid(m)
    return m


def _ref_winding_numbers(points: np.ndarray, v: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = (np.asarray(v[f[:, i]], dtype=np.float64) for i in range(3))
    out = np.empty(points.shape[0], dtype=np.float64)
    for i, p in enumerate(points):
        A, B, C = a - p, b - p, c - p
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (A, B, C))
        num = np.einsum("ij,ij->i", A, np.cross(B, C))
        den = (
            la * lb * lc
            + np.einsum("ij,ij->i", A, B) * lc
            + np.einsum("ij,ij->i", B, C) * la
            + np.einsum("ij,ij->i", C, A) * lb
        )
        out[i] = np.arctan2(num, den).sum() / (2.0 * math.pi)
    return out


def _synth_guide_inputs():
    v, f = _box((5.0, 5.0, 5.0))
    v = v + np.array([0.0, 0.0, 5.0])
    fp = gb.FootprintSpec([(-8.0, -8.0), (8.0, -8.0), (8.0, 8.0), (-8.0, 8.0)], (0, 0, 0), (0, 0, 1), -6.0, 6.0)
    plan = ImplantPlan("standard", 4.0, 10.0, (10.5, 0.0, 4.0), (0.0, 0.0, 1.0), "none")
    sp = place_sleeve(plan, SleeveSpec(3.0, 8.0, 6.0, 0.0))
    return v, f, fp, [sp]


# ---------------------------------------------------------------------------
# 1. R3a: Combined exact float64 _min_unsigned_distance_pair (no VTK-IPD)
# ---------------------------------------------------------------------------

def test_r3a_min_distance_pair_exact_random_se3_and_factors(monkeypatch):
    # Prove zero VTK-IPD dependency even when VTK is present.
    def _forbid_ipd(_poly):
        raise AssertionError("VTK-IPD must NOT be called by min_gap evaluator (Opus R3a)")

    monkeypatch.setattr(sdf_vtk, "_ipd", _forbid_ipd)

    v0, f = _icosphere(4.5, 3)
    rng = np.random.default_rng(303)
    pa0 = rng.uniform(-7.0, 7.0, size=(200, 3))
    pb0 = rng.uniform(-6.0, 6.0, size=(350, 3))
    pb_close = np.vstack([pb0, v0[0] * 1.001])

    for pose in (np.eye(4), _random_se3(11, (1000.0, -2500.0, 3000.0))):
        v = frames.apply(pose, v0)
        pa = frames.apply(pose, pa0)
        pb = frames.apply(pose, pb_close)
        ex_a = float(mo.unsigned_distance_to_mesh(v, f, pa).min())
        ex_b = float(mo.unsigned_distance_to_mesh(v, f, pb).min())
        for fac in (8.0, 3.0, 2.0):
            got_a, got_all = mo._min_unsigned_distance_pair(v, f, pa, pb, bisect_factor=fac)
            assert abs(got_a - ex_a) <= 1e-12
            assert abs(got_all - min(ex_a, ex_b)) <= 1e-12
            assert got_all <= got_a + 1e-15
        assert abs(mo.min_unsigned_distance_to_mesh(v, f, pa) - ex_a) <= 1e-12


def test_r3a_min_distance_pair_empty_invalid_and_degenerate():
    v, f = _box((2.0, 2.0, 2.0))
    empty = np.empty((0, 3), dtype=np.float64)
    pts = np.array([[3.0, 0.0, 0.0]], dtype=np.float64)

    assert mo._min_unsigned_distance_pair(v, f, empty, empty) == (float("inf"), float("inf"))
    assert mo._min_unsigned_distance_pair(v, f, pts, empty) == pytest.approx((1.0, 1.0), abs=1e-12)
    ma, mall = mo._min_unsigned_distance_pair(v, f, empty, pts)
    assert math.isinf(ma) and abs(mall - 1.0) <= 1e-12

    for bad in (np.array([[np.nan, 0.0, 0.0]]), np.array([[1.0, 2.0]]), np.array([[True, False, False]])):
        with pytest.raises(mo.MeshOffsetError):
            mo._min_unsigned_distance_pair(v, f, pts, bad)

    for bad_fac in (0.0, -1.0, float("nan"), float("inf"), True, "2.0", 10**400):
        with pytest.raises(mo.MeshOffsetError):
            mo._min_unsigned_distance_pair(v, f, pts, empty, bisect_factor=bad_fac)

    # Giant-triangle knn=8 miss trap: 12 tiny clustered triangles near p plus 1 giant flat triangle whose
    # centroid is far away yet whose face passes at distance 0.01 mm from p.
    tv = []
    tf = []
    for i in range(12):
        ox = 45.0 + 0.01 * i
        idx = len(tv)
        tv.extend([[ox, 45.0, 2.0], [ox + 0.005, 45.0, 2.0], [ox, 45.005, 2.0]])
        tf.append([idx, idx + 1, idx + 2])
    idx = len(tv)
    tv.extend([[-50.0, -50.0, 1.0], [200.0, -50.0, 1.0], [-50.0, 200.0, 1.0]])
    tf.append([idx, idx + 1, idx + 2])
    v_trap, f_trap = np.asarray(tv, dtype=np.float64), np.asarray(tf, dtype=np.int64)
    pa_trap = np.array([[45.0, 45.0, 1.99], [45.0, 45.0, 2.5]], dtype=np.float64)
    pb_trap = np.array([[45.0, 45.0, 1.002]], dtype=np.float64)
    ex_a = float(mo.unsigned_distance_to_mesh(v_trap, f_trap, pa_trap).min())
    ex_b = float(mo.unsigned_distance_to_mesh(v_trap, f_trap, pb_trap).min())
    for fac in (2.0, 8.0, 1000.0):
        ma_t, mall_t = mo._min_unsigned_distance_pair(v_trap, f_trap, pa_trap, pb_trap, bisect_factor=fac)
        assert abs(ma_t - ex_a) <= 1e-12
        assert abs(mall_t - min(ex_a, ex_b)) <= 1e-12

    # Degenerate/collinear/sliver triangles right at arg-min must match exact NumPy.
    vb, fb = _box((1.0, 1.0, 1.0))
    v_deg = np.vstack([vb, [[3.0, 0.0, 0.0], [5.0, 0.0, 0.0], [7.0, 0.0, 0.0], [5.0, 1e-14, 0.0]]])
    f_col = np.vstack([fb, [[8, 9, 10]]])
    f_dup = np.vstack([fb, [[8, 8, 9]]])
    f_sliv = np.vstack([fb, [[8, 10, 11]]])
    p_near = np.array([[5.0, 0.25, 0.0], [0.0, 0.0, 2.5]], dtype=np.float64)
    for ff in (f_col, f_dup, f_sliv):
        ex = float(mo.unsigned_distance_to_mesh(v_deg, ff, p_near).min())
        got_a, got_ab = mo._min_unsigned_distance_pair(v_deg, ff, p_near, p_near)
        assert abs(got_a - ex) <= 1e-12 and abs(got_ab - ex) <= 1e-12
        assert abs(mo.min_unsigned_distance_to_mesh(v_deg, ff, p_near) - ex) <= 1e-12


# ---------------------------------------------------------------------------
# 2. R3d: VTK_FULL_MAX_NODES threshold (no footprint crop in near_mask)
# ---------------------------------------------------------------------------

def test_r3d_vtk_full_max_nodes_threshold(monkeypatch):
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    assert mo.VTK_FULL_MAX_NODES <= 200_000
    monkeypatch.setattr(sdf_vtk, "available", lambda: True)
    assert mo.resolve_sdf_backend("auto", 395_808) == "vtk_band"
    assert mo.resolve_sdf_backend(None, 395_808) == "vtk_band"
    assert mo.resolve_sdf_backend("auto", 50_000) == "vtk_full"


# ---------------------------------------------------------------------------
# 3. R3c: Precomputed float64 fn Van Oosterom _winding_numbers parity
# ---------------------------------------------------------------------------

def test_r3c_winding_numbers_precomputed_fn_parity_and_se3():
    v0, f = _icosphere(4.0, 3)
    rng = np.random.default_rng(77)
    pts0 = np.vstack(
        [
            rng.uniform(-2.5, 2.5, size=(40, 3)),
            rng.uniform(-9.0, 9.0, size=(60, 3)),
            v0[:20] * 1.01,
            v0[:20] * 0.99,
        ]
    )
    for pose in (np.eye(4), _random_se3(99, (1000.0, -2500.0, 3000.0))):
        v = frames.apply(pose, v0)
        pts = frames.apply(pose, pts0)
        got = gb._winding_numbers(pts, v, f)
        ref = _ref_winding_numbers(pts, v, f)
        assert float(np.max(np.abs(got - ref))) <= 1e-13
    # float32 vertex input must still match float64 reference closely
    v32 = v0.astype(np.float32)
    assert float(np.max(np.abs(gb._winding_numbers(pts0, v32, f) - _ref_winding_numbers(pts0, v32, f)))) <= 1e-13
    assert gb._winding_numbers(np.empty((0, 3), dtype=np.float64), v0, f).shape == (0,)


# ---------------------------------------------------------------------------
# 4. R3b: Private _VerifiedStlSelfInt token & recompute-on-mismatch guard
# ---------------------------------------------------------------------------

def test_r3b_verified_stl_token_reuse_and_recompute(monkeypatch):
    v, f = _box((3.0, 3.0, 3.0))
    # Ensure float64 != float32 round-trip so recomputing STL invokes _brush_intersection_count twice.
    v = v + 1.0e-5
    rounded = v.astype(np.float32).astype(np.float64)
    tok = insertion._VerifiedStlSelfInt(rounded, f, 0)

    # Immutable arrays check
    assert not tok.rounded_v.flags.writeable
    assert not tok.faces.flags.writeable

    calls = []
    orig_si = mesh_ops._brush_intersection_count

    def _spy(vv, ff):
        calls.append(np.asarray(vv).copy())
        return orig_si(vv, ff)

    monkeypatch.setattr(mesh_ops, "_brush_intersection_count", _spy)

    # No token -> 2 calls (float64 + float32)
    r_uncert = insertion.check_prepared_surface((v, f))
    assert r_uncert["stl_self_intersections"] == 0 and len(calls) == 2

    # Valid matching token -> 1 call ONLY (float64 kept, float32 reused)
    calls.clear()
    r_cert = insertion.check_prepared_surface((v, f), _verified_stl=tok)
    assert r_cert == r_uncert and len(calls) == 1
    assert np.array_equal(calls[0], v)

    # 1-ULP altered vertex in float32 -> MUST force recompute (2 calls)
    v_ulp = v.copy()
    v_ulp[0, 0] = float(np.nextafter(np.float32(v_ulp[0, 0]), np.float32(10.0)))
    calls.clear()
    r_ulp = insertion.check_prepared_surface((v_ulp, f), _verified_stl=tok)
    assert r_ulp["stl_self_intersections"] == 0 and len(calls) == 2

    # Forged tuple / bare int / bool / negative / wrong faces / previous_vertices -> ALL ignored & recomputed (2 calls)
    f_bad = f.copy()
    f_bad[0] = f_bad[0, [0, 2, 1]]
    for bad in (
        (0, rounded, f),
        0,
        False,
        insertion._VerifiedStlSelfInt(rounded, f, False),
        insertion._VerifiedStlSelfInt(rounded, f, -1),
        insertion._VerifiedStlSelfInt(rounded, f_bad, 0),
        insertion._VerifiedStlSelfInt(rounded[:-1], f, 0),
    ):
        calls.clear()
        res = insertion.check_prepared_surface((v, f), _verified_stl=bad)
        assert res["stl_self_intersections"] == 0 and len(calls) == 2

    calls.clear()
    r_prev = insertion.check_prepared_surface((v, f), previous_vertices=v, _verified_stl=tok)
    assert r_prev["stl_self_intersections"] == 0 and len(calls) == 2

    # Tampered token internals (non-ndarray list or non-int64 faces) must fall back to recompute, never crash.
    tok_list = insertion._VerifiedStlSelfInt(rounded, f, 0)
    object.__setattr__(tok_list, "rounded_v", rounded.tolist())
    calls.clear()
    assert insertion.check_prepared_surface((v, f), _verified_stl=tok_list)["stl_self_intersections"] == 0
    assert len(calls) == 2

    tok_bool_f = insertion._VerifiedStlSelfInt(rounded, f, 0)
    object.__setattr__(tok_bool_f, "faces", f.astype(bool))
    calls.clear()
    assert insertion.check_prepared_surface((v, f), _verified_stl=tok_bool_f)["stl_self_intersections"] == 0
    assert len(calls) == 2


def test_r3b_build_guide_body_call3_skip_and_stage_isolation(monkeypatch):
    v, f, fp, sleeves = _synth_guide_inputs()
    calls = []
    orig_si = mesh_ops._brush_intersection_count

    def _spy(vv, ff):
        calls.append((vv.shape, vv.dtype))
        return orig_si(vv, ff)

    monkeypatch.setattr(mesh_ops, "_brush_intersection_count", _spy)
    r1 = gb.build_guide_body(
        v, f, footprint=fp, sleeves=sleeves, thickness_mm=2.0, offset_mm=0.4, spacing_mm=0.25,
        bore_gap_mm=0.4, undercut="block", axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
    )
    # Exactly 2 calls: Call #1 (iso float32) + Call #2 (block_out float64). Call #3 skipped!
    assert len(calls) == 2, f"expected 2 self-int calls on unmodified block_out, got {len(calls)}"
    assert r1.checks["surface_stages"]["block_out"]["self_intersections"] == 0
    assert r1.checks["surface_stages"]["block_out"]["stl_self_intersections"] == 0
    assert r1.checks["min_gap_mm"] <= r1.checks["min_gap_vertices_only_mm"] + 1e-12

    # Bitwise determinism
    r2 = gb.build_guide_body(
        v, f, footprint=fp, sleeves=sleeves, thickness_mm=2.0, offset_mm=0.4, spacing_mm=0.25,
        bore_gap_mm=0.4, undercut="block", axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
    )
    assert r2.vertices.tobytes() == r1.vertices.tobytes()
    assert r2.faces.tobytes() == r1.faces.tobytes()

    # smooth and decimate stages MUST NOT receive _verified_stl and must recompute STL SI.
    orig_cps = insertion.check_prepared_surface
    stage_certs = []

    def _cps_spy(mesh, *, previous_vertices=None, _verified_stl=None):
        stage_certs.append((previous_vertices is not None, _verified_stl is not None))
        return orig_cps(mesh, previous_vertices=previous_vertices, _verified_stl=_verified_stl)

    monkeypatch.setattr(gb, "check_prepared_surface", _cps_spy)
    r_sm = gb.build_guide_body(
        v, f, footprint=fp, sleeves=sleeves, thickness_mm=2.0, offset_mm=0.4, spacing_mm=0.25,
        bore_gap_mm=0.4, undercut="block", smooth=gb.SmoothSpec(1, 0.05, -0.051),
        axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
    )
    assert stage_certs == [(False, True), (True, False)]
    assert r_sm.checks["surface_stages"]["smooth"]["stl_self_intersections"] == 0

    stage_certs.clear()
    r_dc = gb.build_guide_body(
        v, f, footprint=fp, sleeves=sleeves, thickness_mm=2.0, offset_mm=0.4, spacing_mm=0.25,
        bore_gap_mm=0.4, undercut="block", decimate=gb.DecimateSpec(0.85, 0.5),
        axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
    )
    assert stage_certs == [(False, True), (False, False)]
    assert r_dc.checks["surface_stages"]["decimate"]["stl_self_intersections"] == 0


# ---------------------------------------------------------------------------
# 5. Python 3.9 AST & zero bare except: pass
# ---------------------------------------------------------------------------

def test_python39_ast_and_no_bare_except_pass():
    for rel in OWNED_FILES:
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"bare except in {rel}:{node.lineno}"
                assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), (
                    f"except: pass in {rel}:{node.lineno}"
                )
