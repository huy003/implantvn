"""S3-PERF-5b-SUBSET-SELFINT-CPP: Subset-query C++17 kernel & dispatch parity tests.

Covers:
1. C ABI contract for ``ivn_selfint_detect_subset`` (int32 query indices, all error codes
   0..6, empty/singleton/duplicate/unsorted/full queries, Python wrapper input validation).
2. Exact bit-identical parity between ``ivn_selfint_detect_subset``, ``ivn_selfint_detect``
   (filtered to pairs touching ``query``), and pure Python ``backend="numpy"`` / ``"bvh"``
   across ``check_patch in (False, True)``, ``return_pairs in (False, True)``,
   ``eps in (0.0, default, padded)``, small (<= 25%, single-tree DFS), large (> 25%,
   dual-tree with ``node_has_q``), and full (100%) query subsets.
3. Adversarial geometry (proper transverse, exact coplanar overlap/touch, 1..4 ulp
   near-coplanar vs separated double sheets, shared vertex/edge, duplicate faces,
   degenerate faces, slivers, SE(3) rigid poses at 0/1000/5000 mm, >256-hit retry).
4. Multi-threaded determinism across ``n_threads in (0, 1, 2, 4, 8)`` on both the
   single-tree subset path (|Q| >= 256, <= 25%) and dual-tree subset path (> 25%).
5. Dispatch, isolation, fallback (missing subset symbol at default path vs fail-closed
   explicit ``IVN_SELFINT_LIB`` / ``backend="cpp"``), truncation retry, and DEBUG logging.
6. Real-case subset parity & timing on ``real_lower`` / ``real_upper`` when demo bundles
   are present.
7. Python 3.9 AST cleanliness and zero bare ``except: pass`` across the 4 core files.
"""
from __future__ import annotations

import ast
import ctypes
import importlib.util
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from ivn import _selfint_native, frames, mesh_selfint as ms

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SELFINT = REPO_ROOT / "native" / "ivn_selfint" / "build_selfint.py"
PY_FILES_IN_SCOPE = (
    "ivn/_selfint_native.py",
    "ivn/mesh_selfint.py",
    "tests/test_s3_perf_5b_subset_selfint_cpp.py",
    "tests/test_s3_perf_4b_5b_cpp_wiring.py",
)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_cxx_compiler() -> bool:
    if sys.platform == "win32":
        return any(shutil.which(c) is not None for c in ("cl", "cl.exe", "g++", "clang++"))
    return any(shutil.which(c) is not None for c in ("clang++", "g++"))


@pytest.fixture(scope="module")
def selfint_lib(tmp_path_factory: pytest.TempPathFactory) -> Path:
    env_si = os.environ.get("IVN_SELFINT_LIB")
    if env_si:
        lib = _selfint_native.load_selfint_library(lib_path=env_si)
        if getattr(lib, "ivn_selfint_detect_subset", None) is not None:
            return Path(env_si)
        if not _has_cxx_compiler():
            pytest.skip("IVN_SELFINT_LIB lacks ivn_selfint_detect_subset and no compiler available")
    if not _has_cxx_compiler():
        pytest.skip("No C++17 compiler available on host")
    out_dir = tmp_path_factory.mktemp("ivn_selfint_subset")
    mod = _load_mod("ivn_build_selfint_subset", BUILD_SELFINT)
    out = mod.build_selfint(out_dir=out_dir, arch="native")
    assert out.is_file() and out.stat().st_size > 0
    return out


def _clear_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ms, "_SELFINT_PROBE_CACHE", {})
    monkeypatch.setattr(ms, "_LOGGED_SELFINT_BACKENDS", set())
    monkeypatch.setattr(ms, "_WARNED_SELFINT_DEFAULT_ERRORS", set())


def _sort_pairs(pairs: np.ndarray) -> np.ndarray:
    arr = np.asarray(pairs, dtype=np.int64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    arr = arr.reshape(-1, 2)
    a = np.minimum(arr[:, 0], arr[:, 1])
    b = np.maximum(arr[:, 0], arr[:, 1])
    order = np.lexsort((b, a))
    return np.ascontiguousarray(np.column_stack((a[order], b[order])), dtype=np.int64)


def _filter_full_witnesses(
    full_res: _selfint_native.SelfIntResult,
    query: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if full_res.witness_pairs.shape[0] == 0 or query.size == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty((0,), dtype=np.int32)
    qset = set(int(x) for x in query.tolist())
    keep = [
        k
        for k, (i, j) in enumerate(full_res.witness_pairs.tolist())
        if i in qset or j in qset
    ]
    if not keep:
        return np.empty((0, 2), dtype=np.int64), np.empty((0,), dtype=np.int32)
    idx = np.asarray(keep, dtype=np.int64)
    return full_res.witness_pairs[idx], full_res.witness_kinds[idx]


def _icosphere(radius: float, sub: int) -> Tuple[np.ndarray, np.ndarray]:
    t = (1.0 + math.sqrt(5.0)) * 0.5
    verts = [
        (-1.0, t, 0.0), (1.0, t, 0.0), (-1.0, -t, 0.0), (1.0, -t, 0.0),
        (0.0, -1.0, t), (0.0, 1.0, t), (0.0, -1.0, -t), (0.0, 1.0, -t),
        (t, 0.0, -1.0), (t, 0.0, 1.0), (-t, 0.0, -1.0), (-t, 0.0, 1.0),
    ]
    v = np.asarray(verts, dtype=np.float64)
    v /= np.linalg.norm(v, axis=1)[:, None]
    f = np.asarray(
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
    return np.ascontiguousarray(v * radius, dtype=np.float64), np.ascontiguousarray(f, dtype=np.int64)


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


def _mixed_adversarial_scene() -> Tuple[np.ndarray, np.ndarray]:
    """Scene combining transverse, exact coplanar, near-coplanar (2 ulp & 8 ulp),
    shared-vertex, shared-edge, duplicate, degenerate, and separated faces."""
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []

    def add_tri(p0, p1, p2) -> int:
        base = len(verts)
        verts.extend([p0, p1, p2])
        faces.append((base, base + 1, base + 2))
        return len(faces) - 1

    # 1) Proper transverse crossing (0, 1)
    add_tri((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0))
    add_tri((0.4, 0.4, -1.0), (0.4, 0.4, 1.0), (1.4, 0.4, 0.0))
    # 2) Exact coplanar overlapping pair (2, 3)
    add_tri((5.0, 0.0, 0.0), (7.0, 0.0, 0.0), (5.0, 2.0, 0.0))
    add_tri((5.2, 0.2, 0.0), (7.2, 0.2, 0.0), (5.2, 2.2, 0.0))
    # 3) Exact coplanar edge-touching pair (zero area overlap) (4, 5)
    add_tri((10.0, 0.0, 0.0), (12.0, 0.0, 0.0), (10.0, 2.0, 0.0))
    add_tri((12.0, 0.0, 0.0), (12.0, 2.0, 0.0), (10.0, 2.0, 0.0))
    # 4) Near-coplanar double sheet: 2 ulps apart (hit under check_patch=True) (6, 7)
    u2 = 2.0 * float(np.spacing(16.0))
    add_tri((15.0, 0.0, 0.0), (17.0, 0.0, 0.0), (15.0, 2.0, 0.0))
    add_tri((15.2, 0.2, u2), (17.2, 0.2, u2), (15.2, 2.2, u2))
    # 5) Clearly separated parallel sheet: 16 ulps apart (no hit) (8, 9)
    u16 = 16.0 * float(np.spacing(20.0))
    add_tri((20.0, 0.0, 0.0), (22.0, 0.0, 0.0), (20.0, 2.0, 0.0))
    add_tri((20.2, 0.2, u16), (22.2, 0.2, u16), (20.2, 2.2, u16))
    # 6) Shared edge transverse (suppressed under check_patch=True, skipped under False) (10, 11)
    b = len(verts)
    verts.extend([(25.0, 0.0, 0.0), (27.0, 0.0, 0.0), (26.0, 2.0, 0.0), (26.0, 0.0, 2.0)])
    faces.append((b, b + 1, b + 2))
    faces.append((b, b + 1, b + 3))
    # 7) Shared edge coplanar fold (hit under check_patch=True) (12, 13)
    b = len(verts)
    verts.extend([(30.0, 0.0, 0.0), (32.0, 0.0, 0.0), (31.0, 2.0, 0.0), (31.0, 1.5, 0.0)])
    faces.append((b, b + 1, b + 2))
    faces.append((b, b + 1, b + 3))
    # 8) Shared vertex crossing non-shared edge (14, 15)
    b = len(verts)
    verts.extend([
        (35.0, 0.0, 0.0), (37.0, 0.0, 0.0), (35.0, 2.0, 0.0),
        (36.0, 0.5, -1.0), (36.0, 0.5, 1.0),
    ])
    faces.append((b, b + 1, b + 2))
    faces.append((b, b + 3, b + 4))
    # 9) Duplicate face index (shared == 3) (16, 17)
    b = len(verts)
    verts.extend([(40.0, 0.0, 0.0), (42.0, 0.0, 0.0), (40.0, 2.0, 0.0)])
    faces.append((b, b + 1, b + 2))
    faces.append((b, b + 1, b + 2))
    # 10) Degenerate collinear triangle (18)
    add_tri((45.0, 0.0, 0.0), (46.0, 0.0, 0.0), (47.0, 0.0, 0.0))
    # 11) Far isolated triangle (19)
    add_tri((80.0, 0.0, 0.0), (81.0, 0.0, 0.0), (80.0, 1.0, 0.0))

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _many_coplanar_scene(n: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """n overlapping coplanar triangles -> n*(n-1)/2 = 435 hits (>256)."""
    verts = []
    faces = []
    for i in range(n):
        off = 0.01 * i
        b = len(verts)
        verts.extend([(off, off, 0.0), (off + 2.0, off, 0.0), (off, off + 2.0, 0.0)])
        faces.append((b, b + 1, b + 2))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _resolve_demo_bundle_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for p in candidates:
        if (p / "real_lower" / "manifest.json").is_file() and (p / "real_upper" / "manifest.json").is_file():
            return p
    return None


def _load_real_ios(key: str) -> Tuple[np.ndarray, np.ndarray]:
    slicer_mod = str(REPO_ROOT / "slicer" / "ImplantVN")
    if slicer_mod not in sys.path:
        sys.path.insert(0, slicer_mod)
    from ImplantVNLib.logic import real_sample

    bundle = real_sample.get_real_bundle(key)
    mesh = bundle.meshes[0]
    return np.asarray(mesh.vertices_lps, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. C ABI contract & validation
# ---------------------------------------------------------------------------

def test_subset_c_abi_error_codes_and_wrapper_validation(selfint_lib: Path) -> None:
    assert _selfint_native.selfint_subset_available(lib_path=selfint_lib)
    lib = _selfint_native.load_selfint_library(lib_path=selfint_lib)
    fn = lib.ivn_selfint_detect_subset

    dbl_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    v = np.ascontiguousarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    f = np.ascontiguousarray([[0, 1, 2]], dtype=np.int64)
    q_ok = np.ascontiguousarray([0], dtype=np.int32)
    q_oob = np.ascontiguousarray([1], dtype=np.int32)
    q_neg = np.ascontiguousarray([-1], dtype=np.int32)

    hits = ctypes.c_int64(-1)
    cops = ctypes.c_int64(-1)
    wit = ctypes.c_int64(-1)
    wp = np.zeros((4, 2), dtype=np.int64)
    wk = np.zeros((4,), dtype=np.int32)

    def call(vp, nv, fp, nf, qp, nq, eps=1e-9, cp=1, mw=4, nt=0, hp=None, cp_p=None, wpp=None, wkp=None, witp=None):
        return int(
            fn(
                vp, ctypes.c_int64(nv),
                fp, ctypes.c_int64(nf),
                qp, ctypes.c_int64(nq),
                ctypes.c_double(eps),
                ctypes.c_int32(cp),
                ctypes.c_int64(mw),
                ctypes.byref(hits) if hp is None else hp,
                ctypes.byref(cops) if cp_p is None else cp_p,
                wp.ctypes.data_as(i64_p) if wpp is None else wpp,
                wk.ctypes.data_as(i32_p) if wkp is None else wkp,
                ctypes.byref(wit) if witp is None else witp,
                ctypes.c_int32(nt),
            )
        )

    vp = v.ctypes.data_as(dbl_p)
    fp = f.ctypes.data_as(i64_p)
    qp_ok = q_ok.ctypes.data_as(i32_p)
    null_d = ctypes.cast(None, dbl_p)
    null_i64 = ctypes.cast(None, i64_p)
    null_i32 = ctypes.cast(None, i32_p)

    # rc=0 valid empty query (NULL query ptr) & valid singleton
    assert call(vp, 3, fp, 1, null_i32, 0) == 0 and (hits.value, cops.value, wit.value) == (0, 0, 0)
    assert call(vp, 3, fp, 1, qp_ok, 1) == 0 and (hits.value, cops.value, wit.value) == (0, 0, 0)
    # rc=1 null buffers
    assert call(vp, 3, fp, 1, null_i32, 1) == 1
    assert call(null_d, 3, fp, 1, qp_ok, 1) == 1
    assert call(vp, 3, null_i64, 1, qp_ok, 1) == 1
    assert call(vp, 3, fp, 1, qp_ok, 1, hp=null_i64) == 1
    assert call(vp, 3, fp, 1, qp_ok, 1, wpp=null_i64) == 1
    assert call(vp, 3, fp, 1, qp_ok, 1, wkp=null_i32) == 1
    # rc=2 invalid dims / flags
    assert call(vp, 3, fp, 1, null_i32, -1) == 2
    assert call(vp, 0, fp, 1, null_i32, 0) == 2
    assert call(vp, 3, fp, -1, null_i32, 0) == 2
    assert call(vp, 3, fp, 1, qp_ok, 1, cp=2) == 2
    assert call(vp, 3, fp, 1, qp_ok, 1, nt=-1) == 2
    assert call(vp, 3, fp, 1, qp_ok, 1, mw=-1) == 2
    # rc=3 invalid eps
    assert call(vp, 3, fp, 1, null_i32, 0, eps=-1e-6) == 3
    assert call(vp, 3, fp, 1, null_i32, 0, eps=math.nan) == 3
    assert call(vp, 3, fp, 1, null_i32, 0, eps=math.inf) == 3
    # rc=4 non-finite vertices (even when n_query == 0)
    v_nan = v.copy()
    v_nan[0, 1] = math.nan
    assert call(v_nan.ctypes.data_as(dbl_p), 3, fp, 1, null_i32, 0) == 4
    # rc=5 out-of-range face or query index
    assert call(vp, 3, fp, 1, q_oob.ctypes.data_as(i32_p), 1) == 5
    assert call(vp, 3, fp, 1, q_neg.ctypes.data_as(i32_p), 1) == 5
    assert call(vp, 3, null_i64, 0, qp_ok, 1) == 5
    # rc=6 exceeds kMaxFaces
    assert call(vp, 3, fp, (1 << 30) + 1, null_i32, 0) == 6

    # Python wrapper validation
    for bad_q in (
        np.array([[0]], dtype=np.int32),
        np.array([True], dtype=bool),
        np.array([0.0], dtype=np.float64),
        np.array([-1], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([1 << 32], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            _selfint_native.detect_self_intersections_subset(v, f, bad_q, lib_path=selfint_lib)
    # Valid integer dtypes accepted (including Python list and int16/uint32/int64)
    for good_q in ([0], np.array([0], dtype=np.int16), np.array([0], dtype=np.uint32), np.array([0], dtype=np.int64)):
        res = _selfint_native.detect_self_intersections_subset(v, f, good_q, lib_path=selfint_lib)
        assert (res.n_hits, res.n_coplanar, res.witness_pairs.shape) == (0, 0, (0, 2))


# ---------------------------------------------------------------------------
# 2. Exact parity across adversarial geometry, subset sizes, SE(3), duplicates
# ---------------------------------------------------------------------------

def test_subset_exact_parity_adversarial_and_se3(selfint_lib: Path) -> None:
    v_adv, f_adv = _mixed_adversarial_scene()
    n_f = len(f_adv)
    rng = np.random.default_rng(20261219)

    queries = [
        ("empty", np.empty(0, dtype=np.int32)),
        ("single_cross", np.array([0], dtype=np.int32)),
        ("single_coplanar", np.array([2], dtype=np.int32)),
        ("single_near_cop", np.array([6], dtype=np.int32)),
        ("single_far_sheet", np.array([8], dtype=np.int32)),
        ("single_shared_edge_fold", np.array([12], dtype=np.int32)),
        ("single_dup", np.array([16], dtype=np.int32)),
        ("single_degen", np.array([18], dtype=np.int32)),
        ("single_iso", np.array([19], dtype=np.int32)),
        ("small_dups_unsorted", np.array([12, 0, 12, 6, 0, 19], dtype=np.int32)),
        ("medium_35pct", np.array([1, 3, 5, 7, 10, 13, 15], dtype=np.int32)),
        ("large_75pct_dups", np.concatenate([rng.permutation(n_f)[:15], np.array([0, 2, 6, 12])]).astype(np.int32)),
        ("full_shuffled_dups", np.concatenate([rng.permutation(n_f), np.array([0, 5, 19])]).astype(np.int32)),
    ]

    for cp in (False, True):
        full_nat = _selfint_native.detect_self_intersections(
            v_adv, f_adv, check_patch=cp, max_witnesses=4096, n_threads=1, lib_path=selfint_lib
        )
        for eps in (0.0, None, 1e-3):
            full_e = _selfint_native.detect_self_intersections(
                v_adv, f_adv, eps=eps, check_patch=cp, max_witnesses=4096, n_threads=1, lib_path=selfint_lib
            )
            for label, q in queries:
                ref_h, ref_c, ref_p = ms.self_intersections(
                    v_adv, f_adv, query=q, eps=eps, check_patch=cp, return_pairs=True, backend="numpy"
                )
                ref_bvh = ms.self_intersections(
                    v_adv, f_adv, query=q, eps=eps, check_patch=cp, return_pairs=True, backend="bvh"
                )
                got = _selfint_native.detect_self_intersections_subset(
                    v_adv, f_adv, q, eps=eps, check_patch=cp, max_witnesses=4096, n_threads=1, lib_path=selfint_lib
                )
                assert (got.n_hits, got.n_coplanar) == (ref_h, ref_c), f"{label} cp={cp} eps={eps}"
                assert (got.n_hits, got.n_coplanar) == ref_bvh[:2]
                assert np.array_equal(got.witness_pairs, _sort_pairs(ref_p)), f"{label} cp={cp} eps={eps}"
                exp_p, exp_k = _filter_full_witnesses(full_e, q)
                assert np.array_equal(got.witness_pairs, exp_p)
                assert np.array_equal(got.witness_kinds, exp_k)
        # Full query matches ivn_selfint_detect bit-identically (pairs & kinds)
        got_full = _selfint_native.detect_self_intersections_subset(
            v_adv, f_adv, np.arange(n_f, dtype=np.int32), check_patch=cp, max_witnesses=4096, n_threads=1, lib_path=selfint_lib
        )
        assert (got_full.n_hits, got_full.n_coplanar) == (full_nat.n_hits, full_nat.n_coplanar)
        assert np.array_equal(got_full.witness_pairs, full_nat.witness_pairs)
        assert np.array_equal(got_full.witness_kinds, full_nat.witness_kinds)

    # Verify all 3 witness kinds were actually exercised
    full_cp = _selfint_native.detect_self_intersections(
        v_adv, f_adv, check_patch=True, max_witnesses=4096, lib_path=selfint_lib
    )
    assert set(full_cp.witness_kinds.tolist()) == {
        _selfint_native.KIND_PROPER,
        _selfint_native.KIND_COPLANAR_OVERLAP,
        _selfint_native.KIND_NEAR_COPLANAR_OVERLAP,
    }

    # SE(3) rigid poses at 0 / 1000 / 5000 mm
    for idx, trans in enumerate(((0.0, 0.0, 0.0), (1000.0, -500.0, 250.0), (-5000.0, 3000.0, -2000.0))):
        m = _random_se3(100 + idx, trans)
        vt = v_adv @ m[:3, :3].T + m[:3, 3]
        for cp in (False, True):
            for q in (np.array([0, 2, 6, 12, 16], dtype=np.int32), np.arange(0, n_f, 2, dtype=np.int32)):
                ref_h, ref_c, ref_p = ms.self_intersections(
                    vt, f_adv, query=q, check_patch=cp, return_pairs=True, backend="numpy"
                )
                got = _selfint_native.detect_self_intersections_subset(
                    vt, f_adv, q, check_patch=cp, max_witnesses=4096, lib_path=selfint_lib
                )
                assert (got.n_hits, got.n_coplanar) == (ref_h, ref_c)
                assert np.array_equal(got.witness_pairs, _sort_pairs(ref_p))


# ---------------------------------------------------------------------------
# 3. >256-hit witness truncation/retry & multi-threaded determinism
# ---------------------------------------------------------------------------

def test_subset_gt256_witnesses_and_thread_determinism(selfint_lib: Path) -> None:
    v_many, f_many = _many_coplanar_scene(30)  # 435 pairs
    q_sub = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 5], dtype=np.int32)  # 10 unique -> 10*9/2 + 10*20 = 245 pairs
    q_big = np.arange(20, dtype=np.int32)  # 20*19/2 + 20*10 = 390 pairs (>256!)

    for q, expected_hits in ((q_sub, 245), (q_big, 390)):
        ref_h, ref_c, ref_p = ms.self_intersections(
            v_many, f_many, query=q, check_patch=True, return_pairs=True, backend="numpy"
        )
        assert ref_h == expected_hits and ref_c == expected_hits
        res0 = _selfint_native.detect_self_intersections_subset(
            v_many, f_many, q, check_patch=True, max_witnesses=500, n_threads=1, lib_path=selfint_lib
        )
        assert (res0.n_hits, res0.n_coplanar) == (expected_hits, expected_hits)
        assert np.array_equal(res0.witness_pairs, _sort_pairs(ref_p))

        # Truncation checks: max_witnesses=0, 1, 5, 256
        for mw in (0, 1, 5, 256):
            rm = _selfint_native.detect_self_intersections_subset(
                v_many, f_many, q, check_patch=True, max_witnesses=mw, n_threads=0, lib_path=selfint_lib
            )
            assert (rm.n_hits, rm.n_coplanar) == (expected_hits, expected_hits)
            assert rm.witness_pairs.shape == (min(mw, expected_hits), 2)
            assert np.array_equal(rm.witness_pairs, res0.witness_pairs[:mw])
            assert np.array_equal(rm.witness_kinds, res0.witness_kinds[:mw])

    # Thread determinism on large mesh (>2048 faces) for BOTH <=25% (single-tree) and >25% (dual-tree)
    va, fa = _icosphere(5.0, 3)  # 1280 faces
    vb, fb = _icosphere(5.0, 3)
    vb = vb + np.array([6.0, 0.0, 0.0])  # intersects va along a ring
    v_all = np.vstack([va, vb])
    f_all = np.vstack([fa, fb + len(va)])  # 2560 faces
    rng = np.random.default_rng(77)
    q_small_par = rng.choice(len(f_all), size=400, replace=False).astype(np.int32)  # 15.6% (>=256, <=25%)
    q_large_par = rng.choice(len(f_all), size=1400, replace=False).astype(np.int32)  # 54.7% (>25%)

    for q in (q_small_par, q_large_par):
        ref = _selfint_native.detect_self_intersections_subset(
            v_all, f_all, q, check_patch=True, max_witnesses=2048, n_threads=1, lib_path=selfint_lib
        )
        ref_py = ms.self_intersections(
            v_all, f_all, query=q, check_patch=True, return_pairs=True, backend="numpy"
        )
        assert (ref.n_hits, ref.n_coplanar) == ref_py[:2]
        assert ref.n_hits > 0
        assert np.array_equal(ref.witness_pairs, _sort_pairs(ref_py[2]))
        q_dup = np.concatenate([q[::-1], q[:50]])
        for nt in (0, 2, 4, 8):
            got = _selfint_native.detect_self_intersections_subset(
                v_all, f_all, q_dup, check_patch=True, max_witnesses=2048, n_threads=nt, lib_path=selfint_lib
            )
            assert (got.n_hits, got.n_coplanar) == (ref.n_hits, ref.n_coplanar)
            assert np.array_equal(got.witness_pairs, ref.witness_pairs)
            assert np.array_equal(got.witness_kinds, ref.witness_kinds)


# ---------------------------------------------------------------------------
# 4. Dispatch, fallback, isolation, retry & DEBUG logging
# ---------------------------------------------------------------------------

def test_subset_dispatch_fallback_and_logging(
    selfint_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    v_many, f_many = _many_coplanar_scene(30)
    q_big = np.arange(20, dtype=np.int64)  # 390 hits (>256 -> triggers retry)

    # 1) backend="auto" & "cpp" dispatch to native subset and retry cleanly past 256
    _clear_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    monkeypatch.setenv("IVN_SELFINT_LIB", str(selfint_lib))
    retry_mw: List[int] = []
    orig_sub = _selfint_native.detect_self_intersections_subset

    def _spy_sub(*args, **kwargs):
        retry_mw.append(int(kwargs.get("max_witnesses", -1)))
        return orig_sub(*args, **kwargs)

    monkeypatch.setattr(_selfint_native, "detect_self_intersections_subset", _spy_sub)
    with caplog.at_level(logging.DEBUG, logger="ivn.mesh_selfint"):
        h_a, c_a, p_a = ms.self_intersections(v_many, f_many, query=q_big, check_patch=True, return_pairs=True, backend="auto")
        h_c, c_c, p_c = ms.self_intersections(v_many, f_many, query=q_big, check_patch=True, return_pairs=True, backend="cpp")
    assert (h_a, c_a) == (390, 390) and p_a.shape == (390, 2)
    assert (h_c, c_c) == (390, 390) and np.array_equal(_sort_pairs(p_a), _sort_pairs(p_c))
    assert retry_mw == [256, 390, 256, 390]
    assert [r.message for r in caplog.records if "cpp_selfint_subset" in r.message] == [
        "self-intersection backend: cpp_selfint_subset"
    ]

    # 2) Truncated retry raises RuntimeError; > cap raises on cpp and falls back on auto
    fake_trunc = _selfint_native.SelfIntResult(
        n_hits=300, n_coplanar=0,
        witness_pairs=np.zeros((256, 2), dtype=np.int64),
        witness_kinds=np.ones((256,), dtype=np.int32),
    )
    monkeypatch.setattr(_selfint_native, "detect_self_intersections_subset", lambda *a, **kw: fake_trunc)
    with pytest.raises(RuntimeError, match="truncated"):
        ms.self_intersections(v_many, f_many, query=q_big, return_pairs=True, backend="cpp")
    fake_big = _selfint_native.SelfIntResult(
        n_hits=_selfint_native._MAX_WITNESSES_CAP + 1, n_coplanar=0,
        witness_pairs=np.zeros((256, 2), dtype=np.int64),
        witness_kinds=np.ones((256,), dtype=np.int32),
    )
    monkeypatch.setattr(_selfint_native, "detect_self_intersections_subset", lambda *a, **kw: fake_big)
    with pytest.raises(ValueError, match="witness"):
        ms.self_intersections(v_many, f_many, query=q_big, return_pairs=True, backend="cpp")
    assert ms.self_intersections(v_many, f_many, query=q_big, check_patch=True, return_pairs=True, backend="auto")[:2] == (390, 390)

    # 3) Explicit missing subset symbol: fails closed for cpp or explicit IVN_SELFINT_LIB;
    #    warns once and falls back cleanly for backend="auto" on default path
    monkeypatch.setattr(_selfint_native, "detect_self_intersections_subset", orig_sub)
    monkeypatch.setattr(_selfint_native, "selfint_subset_available", lambda lib_path=None: False)
    with pytest.raises(_selfint_native.SelfIntUnavailableError, match="ivn_selfint_detect_subset"):
        ms.self_intersections(v_many, f_many, query=q_big[:2], backend="cpp", check_patch=True)
    with pytest.raises(_selfint_native.SelfIntUnavailableError, match="ivn_selfint_detect_subset"):
        ms.self_intersections(v_many, f_many, query=q_big[:2], backend="auto", check_patch=True)
    _clear_caches(monkeypatch)
    monkeypatch.delenv("IVN_SELFINT_LIB", raising=False)
    monkeypatch.setattr(ms, "_probe_selfint_backend", lambda strict=False: (True, None))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ivn.mesh_selfint"):
        assert ms.self_intersections(v_many, f_many, query=np.array([0]), backend="auto", check_patch=True) == (29, 29)
        assert ms.self_intersections(v_many, f_many, query=np.array([1]), backend="auto", check_patch=True) == (29, 29)
    warns = [r.message for r in caplog.records if "ivn_selfint_detect_subset" in r.message]
    assert len(warns) == 1

    # 4) IVN_USE_NATIVE_CPP disabled & explicit numpy/bvh stay strictly off native subset
    monkeypatch.undo()
    _clear_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
    monkeypatch.setenv("IVN_SELFINT_LIB", str(selfint_lib))

    def _forbid(*_a, **_kw):
        raise AssertionError("native subset must not be called")

    monkeypatch.setattr(_selfint_native, "detect_self_intersections_subset", _forbid)
    assert ms.self_intersections(v_many, f_many, query=np.array([0]), backend="auto", check_patch=True) == (29, 29)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    assert ms.self_intersections(v_many, f_many, query=np.array([0]), backend="numpy", check_patch=True) == (29, 29)
    assert ms.self_intersections(v_many, f_many, query=np.array([0]), backend="bvh", check_patch=True) == (29, 29)


# ---------------------------------------------------------------------------
# 5. Real-case subset parity & speedup (real_lower, real_upper)
# ---------------------------------------------------------------------------

def test_real_cases_subset_parity_and_benchmark(
    selfint_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = _resolve_demo_bundle_dir()
    if bundle_dir is None:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not available in this environment")
    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_dir))
    rng = np.random.default_rng(91)

    for key in ("real_lower", "real_upper"):
        V, F = _load_real_ios(key)
        n_f = len(F)
        for frac, label in ((0.02, "2pct"), (0.35, "35pct")):
            q = np.sort(rng.choice(n_f, size=max(1, int(n_f * frac)), replace=False)).astype(np.int32)
            _clear_caches(monkeypatch)
            monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
            t0 = time.perf_counter()
            ref_h, ref_c, ref_p = ms.self_intersections(V, F, query=q, check_patch=True, return_pairs=True)
            dt_py = time.perf_counter() - t0

            _clear_caches(monkeypatch)
            monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
            monkeypatch.setenv("IVN_SELFINT_LIB", str(selfint_lib))
            t0 = time.perf_counter()
            got_h, got_c, got_p = ms.self_intersections(V, F, query=q, check_patch=True, return_pairs=True)
            dt_cpp = time.perf_counter() - t0

            assert (got_h, got_c) == (ref_h, ref_c), f"{key} {label} count mismatch"
            assert np.array_equal(_sort_pairs(got_p), _sort_pairs(ref_p)), f"{key} {label} pairs mismatch"
            print(
                f"\n[S3-PERF-5b REAL] {key} (F={n_f}) query={label} ({len(q)}): "
                f"Python={dt_py:.3f}s | C++17={dt_cpp:.3f}s ({dt_py / max(dt_cpp, 1e-9):.1f}x) "
                f"| hits={got_h}, cops={got_c}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# 6. Python 3.9 AST cleanliness & zero bare except: pass
# ---------------------------------------------------------------------------

def test_python39_ast_and_no_bare_except_pass() -> None:
    for rel in PY_FILES_IN_SCOPE:
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"bare except in {rel}:{node.lineno}"
                assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), (
                    f"except: pass in {rel}:{node.lineno}"
                )
