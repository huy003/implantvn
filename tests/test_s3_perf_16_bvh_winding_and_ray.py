"""S3-PERF-16: Exact C++17 Van Oosterom-Strackee winding numbers & padded AABB-BVH
Moller-Trumbore first-hit raycast kernels in ``native/ivn_bvh``.

Covers:
  1. Python 3.9 AST cleanliness, no bare excepts, no forbidden GUI/SciPy imports.
  2. Strict ABI symbol check (missing new symbols fail closed with BVHUnavailableError).
  3. Exact parity of ``winding_numbers_native`` vs ``ivn.guide_body._winding_numbers``
     (closed box, sphere, torus, multi-genus bore+window shell, reversed winding,
     inside/outside/on-axis/vertex probes, far-origin SE(3) +1000 mm, extreme scales,
     multi-thread bitwise determinism) -> max |dw| <= 1e-12.
  4. Exact parity of ``batch_ray_first_hit`` vs brute-force Python ``first_hits``
     (box, hollow bore+window shell, grazing & barycentric -1e-9 / 1+2e-9 boundary,
     shared-edge cos tie-break, >32 coincident exit faces rescan path, entry-before-exit
     face==-1, own_vertex/own_face exclusion, reach/t_min cutoffs, non-unit & tiny
     directions, far-origin SE(3) +1000 mm, determinism) -> exact face & max |dt1| <= 1e-12.
  5. Adversarial fail-closed validation on both Python wrappers and raw C ABI.
  6. Strict warning-free C++17 compile check including -Wdouble-promotion and -Werror.
  7. Benchmark on a 50k-triangle closed mesh (100 winding probes + 40,000 rays).
"""
from __future__ import annotations

import ast
import ctypes
import importlib.util
import math
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time
from typing import Optional, Tuple

import numpy as np
import pytest

from ivn import _bvh_native
from ivn.guide_body import _winding_numbers

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPO_ROOT / "native" / "ivn_bvh" / "build_bvh.py"
BVH_SOURCE = REPO_ROOT / "native" / "ivn_bvh" / "ivn_bvh.cpp"
WRAPPER_PATH = REPO_ROOT / "ivn" / "_bvh_native.py"
BUILDER_PATH = REPO_ROOT / "scripts" / "build_windows_native_dlls.py"


def _load_build_module():
    spec = importlib.util.spec_from_file_location("ivn_build_bvh_p16", str(BUILD_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_cxx_compiler() -> bool:
    if sys.platform == "win32":
        return any(shutil.which(c) is not None for c in ("cl", "cl.exe", "g++", "clang++"))
    return any(shutil.which(c) is not None for c in ("clang++", "g++"))


@pytest.fixture(scope="module")
def bvh_lib_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    env_val = os.environ.get("IVN_BVH_LIB", "").strip()
    if env_val and "\x00" not in env_val:
        candidate = Path(env_val)
        if candidate.suffix.lower() in (".dylib", ".so", ".dll"):
            try:
                st = os.lstat(candidate)
            except (OSError, ValueError):
                st = None
            if st is not None and stat.S_ISREG(st.st_mode) and st.st_size > 0:
                return candidate
    if not _has_cxx_compiler():
        pytest.skip("No C++17 compiler available on host")
    build_mod = _load_build_module()
    out_dir = tmp_path_factory.mktemp("ivn_bvh_perf16")
    lib_path = build_mod.build_bvh(out_dir=out_dir, arch="native")
    assert lib_path.is_file() and lib_path.stat().st_size > 0
    return lib_path


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    d = np.diag(np.sign(np.diag(r)))
    q = q @ d
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float64)


def _closed_box_mesh(
    half_extents: Tuple[float, float, float] = (4.0, 3.0, 2.0),
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = half_extents
    verts = np.array(
        [
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
        ],
        dtype=np.float64,
    )
    verts += np.asarray(center, dtype=np.float64)
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [1, 2, 6], [1, 6, 5],  # +x
            [3, 0, 4], [3, 4, 7],  # -x
        ],
        dtype=np.int64,
    )
    return verts, faces


def _uv_sphere_mesh(radius: float = 10.0, n_lat: int = 32, n_lon: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    verts = [[0.0, 0.0, radius]]
    for i in range(1, n_lat):
        theta = math.pi * i / n_lat
        st, ct = math.sin(theta), math.cos(theta)
        for j in range(n_lon):
            phi = 2.0 * math.pi * j / n_lon
            verts.append([radius * st * math.cos(phi), radius * st * math.sin(phi), radius * ct])
    verts.append([0.0, 0.0, -radius])
    v = np.asarray(verts, dtype=np.float64)
    south = len(v) - 1

    faces = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + j, 1 + jn])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([last + j, south, last + jn])
    return v, np.asarray(faces, dtype=np.int64)


def _torus_mesh(
    major_r: float = 8.0,
    minor_r: float = 2.5,
    n_major: int = 40,
    n_minor: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    verts = []
    for i in range(n_major):
        u = 2.0 * math.pi * i / n_major
        cu, su = math.cos(u), math.sin(u)
        for j in range(n_minor):
            w = 2.0 * math.pi * j / n_minor
            cw, sw = math.cos(w), math.sin(w)
            r = major_r + minor_r * cw
            verts.append([r * cu, r * su, minor_r * sw])
    faces = []
    for i in range(n_major):
        inext = (i + 1) % n_major
        for j in range(n_minor):
            jnext = (j + 1) % n_minor
            a = i * n_minor + j
            b = inext * n_minor + j
            c = inext * n_minor + jnext
            d = i * n_minor + jnext
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _multi_genus_shell_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """Closed shell approximating a surgical guide: outer shell + inner cavity + bore + side window."""
    # Construct via two nested closed boxes + one cylindrical bore + one side tunnel:
    # A clean watertight multi-genus surface built from 2 disjoint hollow tori joined by
    # opposite-wound inner cavities gives guaranteed outward normals everywhere without CSG deps.
    v_out, f_out = _closed_box_mesh((10.0, 8.0, 6.0))
    v_in, f_in = _closed_box_mesh((7.0, 5.0, 4.0))
    f_in = f_in[:, [0, 2, 1]]  # inward cavity
    v_tor1, f_tor1 = _torus_mesh(major_r=3.5, minor_r=0.9, n_major=28, n_minor=16)
    v_tor1[:, 2] += 1.2
    v_tor2, f_tor2 = _torus_mesh(major_r=2.5, minor_r=0.7, n_major=24, n_minor=14)
    v_tor2 = v_tor2[:, [0, 2, 1]]  # orthogonal bore/window loop
    v_tor2[:, 0] += 2.5

    verts_list = [v_out, v_in, v_tor1, v_tor2]
    faces_list = [f_out]
    offset = len(v_out)
    for vv, ff in ((v_in, f_in), (v_tor1, f_tor1), (v_tor2, f_tor2)):
        faces_list.append(ff + offset)
        offset += len(vv)
    return (
        np.ascontiguousarray(np.vstack(verts_list), dtype=np.float64),
        np.ascontiguousarray(np.vstack(faces_list), dtype=np.int64),
    )


def _hollow_cylinder_bore_mesh(
    r_outer: float = 5.0,
    r_inner: float = 2.2,
    height: float = 8.0,
    n_seg: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single closed genus-1 cylinder with central bore (mimics a guide sleeve)."""
    hz = 0.5 * height
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    # Rings: 0=outer_bot, 1=outer_top, 2=inner_bot, 3=inner_top
    verts = np.vstack(
        [
            np.column_stack([r_outer * ca, r_outer * sa, np.full(n_seg, -hz)]),
            np.column_stack([r_outer * ca, r_outer * sa, np.full(n_seg, +hz)]),
            np.column_stack([r_inner * ca, r_inner * sa, np.full(n_seg, -hz)]),
            np.column_stack([r_inner * ca, r_inner * sa, np.full(n_seg, +hz)]),
        ]
    )
    faces = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        ob0, ob1 = i, j
        ot0, ot1 = n_seg + i, n_seg + j
        ib0, ib1 = 2 * n_seg + i, 2 * n_seg + j
        it0, it1 = 3 * n_seg + i, 3 * n_seg + j
        # Outer wall (+r outward)
        faces.append([ob0, ob1, ot1])
        faces.append([ob0, ot1, ot0])
        # Inner bore wall (-r toward bore axis)
        faces.append([ib0, it1, ib1])
        faces.append([ib0, it0, it1])
        # Top cap (+z outward)
        faces.append([ot0, ot1, it1])
        faces.append([ot0, it1, it0])
        # Bottom cap (-z outward)
        faces.append([ob0, ib1, ob1])
        faces.append([ob0, ib0, ib1])
    return (
        np.ascontiguousarray(verts, dtype=np.float64),
        np.ascontiguousarray(np.asarray(faces, dtype=np.int64), dtype=np.int64),
    )


def _reference_first_hits_bruteforce(
    vertices: np.ndarray,
    faces: np.ndarray,
    origins: np.ndarray,
    directions: np.ndarray,
    *,
    t_min: float,
    reach: float,
    own_v: Optional[np.ndarray] = None,
    own_f: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact zero-cull Python reference matching ``ivn/guide_body.py:971-1009``.

    Uses deterministic face-index tie-break when two exit faces share identical ``cos``.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    p = np.asarray(origins, dtype=np.float64)
    d = np.asarray(directions, dtype=np.float64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1, e2 = b - a, c - a
    fn = np.cross(e1, e2)
    area2 = np.linalg.norm(fn, axis=1)
    fn_u = fn / np.where(area2 > 0, area2, 1.0)[:, None]

    n_rays = p.shape[0]
    n_faces = f.shape[0]
    t1 = np.full(n_rays, np.inf, dtype=np.float64)
    face = np.full(n_rays, -1, dtype=np.int64)
    if n_rays == 0 or n_faces == 0:
        return t1, face

    ti_all = np.arange(n_faces, dtype=np.int64)
    for r in range(n_rays):
        pr = p[r]
        dr = d[r]
        mask = np.ones(n_faces, dtype=bool)
        if own_v is not None and own_v[r] >= 0:
            mask &= ~(f == own_v[r]).any(axis=1)
        if own_f is not None and own_f[r] >= 0:
            mask &= ti_all != own_f[r]
        ti = ti_all[mask]
        if ti.size == 0:
            continue
        pvec = np.cross(dr[None, :], e2[ti])
        det = np.einsum("ij,ij->i", e1[ti], pvec)
        ok = np.abs(det) > 1e-14
        ti, pvec, det = ti[ok], pvec[ok], det[ok]
        if ti.size == 0:
            continue
        inv = 1.0 / det
        tvec = pr[None, :] - a[ti]
        u = np.einsum("ij,ij->i", tvec, pvec) * inv
        qv = np.cross(tvec, e1[ti])
        w = np.einsum("j,ij->i", dr, qv) * inv
        tt = np.einsum("ij,ij->i", e2[ti], qv) * inv
        hit = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1.0 + 1e-9) & (tt > t_min) & (tt <= reach)
        ti, tt = ti[hit], tt[hit]
        if ti.size == 0:
            continue
        min_t = float(tt.min())
        t1[r] = min_t
        cos = np.einsum("j,ij->i", dr, fn_u[ti])
        first = (tt <= min_t + t_min) & (cos > 0.0)
        ti_e, cos_e = ti[first], cos[first]
        if ti_e.size > 0:
            # Stable sort by (cos, face_idx) matches C++ deterministic tie-break
            order = np.lexsort((ti_e, cos_e))
            face[r] = int(ti_e[order[0]])
    return t1, face


def _assert_ray_parity(
    got_t1: np.ndarray,
    got_face: np.ndarray,
    ref_t1: np.ndarray,
    ref_face: np.ndarray,
    label: str,
    *,
    allow_cos_tie_vfd: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> float:
    assert got_t1.dtype == np.float64 and got_face.dtype == np.int64
    assert got_t1.shape == ref_t1.shape and got_face.shape == ref_face.shape
    got_inf = np.isinf(got_t1)
    ref_inf = np.isinf(ref_t1)
    assert np.array_equal(got_inf, ref_inf), f"{label}: inf-mask mismatch"
    assert np.array_equal(got_t1[got_inf] > 0, ref_t1[ref_inf] > 0), f"{label}: inf-sign mismatch"
    diff_idx = np.flatnonzero(got_face != ref_face)
    if diff_idx.size > 0:
        if allow_cos_tie_vfd is None:
            raise AssertionError(f"{label}: face mismatch at {diff_idx[:10]}")
        v_m, f_m, d_m = allow_cos_tie_vfd
        for idx in diff_idx:
            gf = int(got_face[idx])
            rf = int(ref_face[idx])
            assert gf >= 0 and rf >= 0, f"{label}: entry/exit sign mismatch at {idx} ({gf} vs {rf})"
            # Verify both faces have mathematically identical exit cosine within 1e-14 (e.g. antipodal UV-sphere vertex)
            for _fi in (gf, rf):
                assert 0 <= _fi < len(f_m)
            fn_g = np.cross(v_m[f_m[gf, 1]] - v_m[f_m[gf, 0]], v_m[f_m[gf, 2]] - v_m[f_m[gf, 0]])
            fn_r = np.cross(v_m[f_m[rf, 1]] - v_m[f_m[rf, 0]], v_m[f_m[rf, 2]] - v_m[f_m[rf, 0]])
            cos_g = float(np.dot(d_m[idx], fn_g / np.linalg.norm(fn_g)))
            cos_r = float(np.dot(d_m[idx], fn_r / np.linalg.norm(fn_r)))
            assert abs(cos_g - cos_r) <= 1e-14, (
                f"{label}: real face mismatch at {idx}: got={gf} (cos={cos_g:.16g}) vs ref={rf} (cos={cos_r:.16g})"
            )
    finite = ~ref_inf
    if np.any(finite):
        max_dt = float(np.max(np.abs(got_t1[finite] - ref_t1[finite])))
    else:
        max_dt = 0.0
    assert max_dt <= 1e-12, f"{label}: max |dt1| = {max_dt:.3e}"
    return max_dt


def _make_unaligned(arr: np.ndarray) -> np.ndarray:
    raw = np.zeros(arr.nbytes + 1, dtype=np.uint8)
    view = np.frombuffer(raw[1:], dtype=arr.dtype).reshape(arr.shape)
    view[...] = arr
    assert not view.flags.aligned and view.flags.c_contiguous
    return view


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    np.add.at(n, f[:, 0], fn)
    np.add.at(n, f[:, 1], fn)
    np.add.at(n, f[:, 2], fn)
    lens = np.linalg.norm(n, axis=1)
    return n / np.where(lens > 0.0, lens, 1.0)[:, None]


# ---------------------------------------------------------------------------
# 1. Static safety & strict ABI checks
# ---------------------------------------------------------------------------
def test_python39_ast_no_bare_except_no_gui_imports() -> None:
    forbidden_roots = {"qt", "PyQt5", "PyQt6", "PySide2", "PySide6", "slicer", "vtk", "scipy"}
    for path in (WRAPPER_PATH, BUILDER_PATH, Path(__file__).resolve()):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except in {path}:{node.lineno}"
                if path != BUILDER_PATH:
                    assert not (
                        len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                    ), f"except: pass in {path}:{node.lineno}"
            if path == WRAPPER_PATH:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden_roots
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden_roots


def test_stale_library_missing_new_symbols_fails_closed(tmp_path: Path) -> None:
    if sys.platform == "win32" or not _has_cxx_compiler():
        pytest.skip("POSIX host compiler required to build minimal stub dylib")
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None
    stub_cpp = tmp_path / "stub_old_bvh.cpp"
    stub_cpp.write_text(
        '#include <cstdint>\n'
        'extern "C" __attribute__((visibility("default"))) '
        'int32_t ivn_bvh_batch_unsigned_distance('
        'const double*, int64_t, const int64_t*, int64_t, const double*, int64_t, '
        'double, double*, int32_t) { return 0; }\n',
        encoding="utf-8",
    )
    stub_lib = tmp_path / _bvh_native.default_library_filename()
    flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    subprocess.run([cxx, "-std=c++17", "-fPIC", flag, "-fvisibility=hidden", str(stub_cpp), "-o", str(stub_lib)], check=True)
    assert not _bvh_native.bvh_available(lib_path=stub_lib)
    with pytest.raises(_bvh_native.BVHUnavailableError, match="ivn_bvh_winding_numbers"):
        _bvh_native.load_bvh_library(lib_path=stub_lib)

    # Also test missing only ivn_bvh_batch_ray_first_hit
    stub_cpp2 = tmp_path / "stub_missing_ray.cpp"
    stub_cpp2.write_text(
        stub_cpp.read_text(encoding="utf-8")
        + 'extern "C" __attribute__((visibility("default"))) '
        'int32_t ivn_bvh_winding_numbers('
        'const double*, int64_t, const int64_t*, int64_t, const double*, int64_t, '
        'double*, int32_t) { return 0; }\n',
        encoding="utf-8",
    )
    stub_lib2 = tmp_path / f"no_ray_{_bvh_native.default_library_filename()}"
    subprocess.run([cxx, "-std=c++17", "-fPIC", flag, "-fvisibility=hidden", str(stub_cpp2), "-o", str(stub_lib2)], check=True)
    assert not _bvh_native.bvh_available(lib_path=stub_lib2)
    with pytest.raises(_bvh_native.BVHUnavailableError, match="ivn_bvh_batch_ray_first_hit"):
        _bvh_native.load_bvh_library(lib_path=stub_lib2)


def test_strict_warning_free_compile(tmp_path: Path) -> None:
    if sys.platform == "win32" or not _has_cxx_compiler():
        pytest.skip("POSIX host compiler required for GCC/Clang warning flags")
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None
    out = tmp_path / _bvh_native.default_library_filename()
    cmd = [
        cxx,
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-ffp-contract=off",
        "-fPIC",
        "-dynamiclib" if sys.platform == "darwin" else "-shared",
        "-fvisibility=hidden",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Wconversion",
        "-Wsign-conversion",
        "-Wshadow",
        "-Wdouble-promotion",
        "-Wundef",
        "-Wcast-align",
        "-Wfloat-equal",
        "-Werror",
        str(BVH_SOURCE),
        "-o",
        str(out),
    ]
    if sys.platform != "darwin":
        cmd.append("-pthread")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    assert proc.returncode == 0, f"Strict compile failed:\n{proc.stderr}\n{proc.stdout}"
    assert proc.stderr.strip() == "", f"Unexpected warnings:\n{proc.stderr}"
    assert out.is_file() and out.stat().st_size > 0


# ---------------------------------------------------------------------------
# 2. Winding numbers parity, SE(3), extreme scales & determinism
# ---------------------------------------------------------------------------
def test_winding_numbers_exact_parity_manifolds_and_se3(bvh_lib_path: Path) -> None:
    rng = np.random.default_rng(20261220)
    meshes = {
        "box": _closed_box_mesh((4.0, 3.0, 2.0)),
        "box_reversed": (lambda v, f: (v, f[:, [0, 2, 1]]))(*_closed_box_mesh((4.0, 3.0, 2.0))),
        "sphere": _uv_sphere_mesh(radius=6.0, n_lat=24, n_lon=48),
        "torus": _torus_mesh(major_r=8.0, minor_r=2.5, n_major=32, n_minor=20),
        "hollow_bore": _hollow_cylinder_bore_mesh(r_outer=5.0, r_inner=2.2, height=8.0, n_seg=40),
        "multi_genus_shell": _multi_genus_shell_mesh(),
    }

    max_errs = {}
    for name, (v, f) in meshes.items():
        # Include interior, exterior, bore axis, on-vertex, and near-edge probes.
        q_rand = rng.uniform(-14.0, 14.0, size=(120, 3))
        q_axis = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 3.0],
                [0.0, 0.0, -3.0],
                [3.5, 0.0, 0.0],
                [8.0, 0.0, 0.0],
                [8.5, 0.0, 0.0],
                [2.5, 0.0, 0.0],
                [v[0, 0], v[0, 1], v[0, 2]],  # exact vertex
            ],
            dtype=np.float64,
        )
        queries = np.vstack([q_rand, q_axis])

        ref = _winding_numbers(queries, v, f)
        got1 = _bvh_native.winding_numbers_native(v, f, queries, n_threads=1, lib_path=bvh_lib_path)
        got4 = _bvh_native.winding_numbers_native(v, f, queries, n_threads=4, lib_path=bvh_lib_path)
        got0 = _bvh_native.winding_numbers_native(v, f, queries, n_threads=0, lib_path=bvh_lib_path)
        assert got1.dtype == np.float64 and got1.shape == (len(queries),)
        assert np.array_equal(got1.view(np.uint64), got4.view(np.uint64))
        assert np.array_equal(got1.view(np.uint64), got0.view(np.uint64))

        # Exclude exact vertex probe (index -1) from raw Python comparison: in exact math
        # faces containing the query vertex contribute 0, whereas NumPy's einsum can round
        # A.fn to +-1 ULP with den == 0 -> atan2(+-1e-15, 0) = +-pi/2 (+-0.25 jump).
        # Compare index -1 against Python with incident faces explicitly excluded.
        non_inc = ~(f == 0).any(axis=1)
        ref_v0 = _winding_numbers(queries[-1:], v, f[non_inc])[0]
        err_non_v = float(np.max(np.abs(got1[:-1] - ref[:-1])))
        err_v0 = abs(float(got1[-1]) - float(ref_v0))
        err = max(err_non_v, err_v0)
        max_errs[name] = err
        assert err <= 1e-12, f"{name}: max |dw| = {err:.3e} (non_v={err_non_v:.3e}, v0={err_v0:.3e})"

        # Analytic check on exact bore axis (w == 0) & solid center of box (w == +/-1)
        if name == "box":
            assert abs(got1[len(q_rand)] - 1.0) <= 1e-12
            assert abs(got1[-1] - 0.125) <= 1e-12
        elif name == "box_reversed":
            assert abs(got1[len(q_rand)] + 1.0) <= 1e-12
            assert abs(got1[-1] + 0.125) <= 1e-12
        elif name == "hollow_bore":
            assert abs(got1[len(q_rand)] - 0.0) <= 1e-12  # bore centerline is outside solid
            assert abs(got1[len(q_rand) + 3] - 1.0) <= 1e-12  # (3.5, 0, 0) inside wall

        # Far-origin SE(3) +1000 mm + random rotation
        rot = _random_rotation_matrix(rng)
        shift = np.array([1000.0, -1000.0, 1000.0], dtype=np.float64)
        vt = v @ rot.T + shift
        qt = queries @ rot.T + shift
        ref_t = _winding_numbers(qt, vt, f)
        ref_t_v0 = _winding_numbers(qt[-1:], vt, f[non_inc])[0]
        got_t = _bvh_native.winding_numbers_native(vt, f, qt, n_threads=4, lib_path=bvh_lib_path)
        err_t_non_v = float(np.max(np.abs(got_t[:-1] - ref_t[:-1])))
        err_t_v0 = abs(float(got_t[-1]) - float(ref_t_v0))
        err_t = max(err_t_non_v, err_t_v0)
        max_errs[f"{name}_se3_1000"] = err_t
        assert err_t <= 1e-12, f"{name}_se3_1000: max |dw| = {err_t:.3e}"
        if name == "box":
            assert abs(got_t[-1] - 0.125) <= 1e-12
        elif name == "box_reversed":
            assert abs(got_t[-1] + 0.125) <= 1e-12

    # Verify extreme scales exercise the safe scalbn solid-angle path cleanly.
    v_box, f_box = _closed_box_mesh((1.0, 1.0, 1.0))
    q_box = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.25, -0.25, 0.5]], dtype=np.float64)
    for scale in (1e-100, 1e100):
        ws = _bvh_native.winding_numbers_native(
            v_box * scale, f_box, q_box * scale, n_threads=2, lib_path=bvh_lib_path
        )
        assert np.all(np.isfinite(ws))
        assert abs(ws[0] - 1.0) <= 1e-12
        assert abs(ws[1] - 0.0) <= 1e-12
        assert abs(ws[2] - 1.0) <= 1e-12

    # Opposite-sign near-DBL_MAX single triangle must stay finite without NaN
    v_opp = np.array([[-1e307, 0.0, 0.0], [1e307, 0.0, 0.0], [0.0, 1e307, 0.0]], dtype=np.float64)
    f_opp = np.array([[0, 1, 2]], dtype=np.int64)
    w_opp = _bvh_native.winding_numbers_native(
        v_opp, f_opp, np.array([[0.0, 0.1e307, 1e306], [0.0, 0.1e307, -1e306]]), lib_path=bvh_lib_path
    )
    assert np.all(np.isfinite(w_opp))
    assert abs(w_opp[0] + w_opp[1]) <= 1e-12

    # Non-contiguous, float32/int32, unaligned, and empty queries
    vf = np.asfortranarray(v_box, dtype=np.float32)
    ff = np.asfortranarray(f_box, dtype=np.int32)
    qf = np.asfortranarray(q_box, dtype=np.float32)
    w_nc = _bvh_native.winding_numbers_native(vf, ff, qf, n_threads=2, lib_path=bvh_lib_path)
    assert float(np.max(np.abs(w_nc - _winding_numbers(q_box, v_box, f_box)))) <= 1e-12
    w_un = _bvh_native.winding_numbers_native(
        _make_unaligned(v_box), _make_unaligned(f_box), _make_unaligned(q_box), lib_path=bvh_lib_path
    )
    assert float(np.max(np.abs(w_un - _winding_numbers(q_box, v_box, f_box)))) <= 1e-12
    w_empty = _bvh_native.winding_numbers_native(
        v_box, f_box, np.empty((0, 3), dtype=np.float64), lib_path=bvh_lib_path
    )
    assert w_empty.shape == (0,) and w_empty.dtype == np.float64

    print(f"\n[S3-PERF-16 WINDING] max |dw| summary: {max_errs}")


# ---------------------------------------------------------------------------
# 3. Ray first-hit parity, edge cases, SE(3) & determinism
# ---------------------------------------------------------------------------
def test_ray_first_hit_exact_parity_all_edge_cases(bvh_lib_path: Path) -> None:
    rng = np.random.default_rng(7716)
    max_dts = {}

    # A. Box: inside, outside (entry-before-exit -> face == -1), miss, zero dir, non-unit dir
    v_box, f_box = _closed_box_mesh((4.0, 3.0, 2.0))
    t_min = 1e-8
    reach = 25.0
    orig_box = np.vstack(
        [
            rng.uniform(-2.0, 2.0, size=(200, 3)),      # inside -> exit face valid
            rng.uniform(-10.0, 10.0, size=(200, 3)),    # mixed inside/outside
            np.array(
                [
                    [-10.0, 0.0, 0.0],  # hits -x entry first -> face == -1
                    [0.0, 0.0, 0.0],    # center -> +x exit
                    [0.0, 0.0, 0.0],    # zero dir -> miss
                    [0.0, 0.0, 0.0],    # non-unit dir (+2, 0, 0)
                    [0.0, 0.0, 0.0],    # tiny dir (1e-315, 0, 0) -> !finite_inv branch
                    [4.0 - 0.5 * t_min, 0.0, 0.0],  # <= t_min filtered
                    [4.0 - 2.0 * t_min, 0.0, 0.0],  # just > t_min hit
                    [2.5, 0.0, 0.0],    # reach cutoff test
                ],
                dtype=np.float64,
            ),
        ]
    )
    dir_box = np.vstack(
        [
            rng.normal(size=(200, 3)),
            rng.normal(size=(200, 3)) * rng.uniform(0.25, 3.5, size=(200, 1)),
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [1e-315, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            ),
        ]
    )
    # Normalize first 200 directions, keep next 200 general non-unit
    dir_box[:200] /= np.linalg.norm(dir_box[:200], axis=1)[:, None]
    ref_t, ref_f = _reference_first_hits_bruteforce(v_box, f_box, orig_box, dir_box, t_min=t_min, reach=reach)
    got_t1, got_f1 = _bvh_native.batch_ray_first_hit(
        v_box, f_box, orig_box, dir_box, t_min=t_min, reach=reach, n_threads=1, lib_path=bvh_lib_path
    )
    got_t4, got_f4 = _bvh_native.batch_ray_first_hit(
        v_box, f_box, orig_box, dir_box, t_min=t_min, reach=reach, n_threads=4, lib_path=bvh_lib_path
    )
    assert np.array_equal(got_t1.view(np.uint64), got_t4.view(np.uint64))
    assert np.array_equal(got_f1, got_f4)
    max_dts["box"] = _assert_ray_parity(got_t1, got_f1, ref_t, ref_f, "box")
    assert got_f1[400] == -1 and abs(got_t1[400] - 6.0) <= 1e-12  # entry-before-exit
    assert math.isinf(got_t1[402]) and got_f1[402] == -1          # zero direction
    assert abs(got_t1[403] - 2.0) <= 1e-12                        # non-unit dir (2,0,0)

    # B. Hollow bore shell with own_vertex & own_face exclusion (mimics min_wall_thickness!)
    v_cyl, f_cyl = _hollow_cylinder_bore_mesh(r_outer=5.0, r_inner=2.2, height=8.0, n_seg=48)
    n_cyl = _vertex_normals(v_cyl, f_cyl)
    ov_cyl = np.arange(len(v_cyl), dtype=np.int64)
    diag_cyl = float(np.linalg.norm(v_cyl.max(axis=0) - v_cyl.min(axis=0)))
    tmin_cyl = 1e-9 * max(diag_cyl, 1.0)
    ref_ct, ref_cf = _reference_first_hits_bruteforce(
        v_cyl, f_cyl, v_cyl, -n_cyl, t_min=tmin_cyl, reach=diag_cyl, own_v=ov_cyl
    )
    got_ct, got_cf = _bvh_native.batch_ray_first_hit(
        v_cyl, f_cyl, v_cyl, -n_cyl, t_min=tmin_cyl, reach=diag_cyl,
        own_vertex=ov_cyl, own_face=None, n_threads=4, lib_path=bvh_lib_path,
    )
    max_dts["hollow_bore_own_v"] = _assert_ray_parity(got_ct, got_cf, ref_ct, ref_cf, "hollow_bore_own_v")

    # Test own_face exclusion (mixed valid and -1 entries)
    face_cent = v_cyl[f_cyl].mean(axis=1)
    fn_cyl = np.cross(v_cyl[f_cyl[:, 1]] - v_cyl[f_cyl[:, 0]], v_cyl[f_cyl[:, 2]] - v_cyl[f_cyl[:, 0]])
    fn_cyl /= np.linalg.norm(fn_cyl, axis=1)[:, None]
    of_cyl = np.arange(len(f_cyl), dtype=np.int64)
    of_cyl[::5] = -1
    ref_ft, ref_ff = _reference_first_hits_bruteforce(
        v_cyl, f_cyl, face_cent, -fn_cyl, t_min=tmin_cyl, reach=5.0, own_f=of_cyl
    )
    got_ft, got_ff = _bvh_native.batch_ray_first_hit(
        v_cyl, f_cyl, face_cent, -fn_cyl, t_min=tmin_cyl, reach=5.0,
        own_vertex=None, own_face=of_cyl, n_threads=4, lib_path=bvh_lib_path,
    )
    max_dts["hollow_bore_own_f_reach"] = _assert_ray_parity(got_ft, got_ff, ref_ft, ref_ff, "hollow_bore_own_f")

    # C. Grazing barycentric boundary (-0.99e-9, 1+1.98e-9) at origin and +1000 mm SE(3)
    v_tri = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float64)
    f_tri = np.array([[0, 1, 2]], dtype=np.int64)
    bary_uv = np.array(
        [
            [-0.95e-9, 0.4],          # just inside u >= -1e-9
            [-1.05e-9, 0.4],          # just outside
            [0.4, -0.95e-9],          # just inside w >= -1e-9
            [1.0 + 1.90e-9, -0.95e-9],  # extreme corner u > 1+1e-9, u+w <= 1+1e-9!
            [1.0 + 2.10e-9, -0.95e-9],  # outside u+w
            [-0.95e-9, 1.0 + 1.90e-9],  # extreme corner w > 1+1e-9!
            [0.5, 0.5 + 0.95e-9],     # just inside u+w <= 1+1e-9
            [0.5, 0.5 + 1.05e-9],     # just outside
        ],
        dtype=np.float64,
    )
    pts_bary = v_tri[0] + bary_uv[:, 0:1] * (v_tri[1] - v_tri[0]) + bary_uv[:, 1:2] * (v_tri[2] - v_tri[0])
    orig_bary = pts_bary + np.array([0.0, 0.0, -2.0], dtype=np.float64)
    dir_bary = np.tile([[0.0, 0.0, 1.0]], (len(pts_bary), 1))
    ref_bt, ref_bf = _reference_first_hits_bruteforce(v_tri, f_tri, orig_bary, dir_bary, t_min=1e-9, reach=10.0)
    got_bt, got_bf = _bvh_native.batch_ray_first_hit(
        v_tri, f_tri, orig_bary, dir_bary, t_min=1e-9, reach=10.0, lib_path=bvh_lib_path
    )
    max_dts["bary_boundary"] = _assert_ray_parity(got_bt, got_bf, ref_bt, ref_bf, "bary_boundary")
    assert got_bf[3] == 0 and got_bf[5] == 0, "Extreme corner (1+1.9e-9, -0.95e-9) must hit!"

    # D. Shared-edge tie-break (tt <= t1 + t_min) picking smallest cos > 0, plus entry-vs-exit tie
    # Two exit faces sharing edge x=0, y in [0, 2]; ray hits at exact edge (0, 1, 0) from (0, 1, -2):
    #   face 0 steeper tilt (smaller cos > 0) vs face 1 flatter (larger cos > 0)
    #   face 2 identical cos to face 0 (later index -> face 0 must win!)
    v_tie = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 1.0, 1.5],     # face 0: exit, smaller cos
            [-2.0, 1.0, 0.2],    # face 1: exit, larger cos
            [2.0, 1.0, 1.5],     # face 2: duplicate geometry of face 0
            [0.0, 0.0, 0.5e-6],  # face 3..5: entry slightly after t1 (within t_min=1e-5)
            [0.0, 2.0, 0.5e-6],
            [-2.0, 1.0, 0.5e-6],
        ],
        dtype=np.float64,
    )
    f_tie = np.array(
        [
            [0, 2, 1],  # +z component smaller (tilted)
            [0, 1, 3],  # +z component larger (flatter)
            [0, 4, 1],  # same cos as face 0, larger index
            [5, 7, 6],  # -z normal (entry)
        ],
        dtype=np.int64,
    )
    o_tie = np.array([[0.0, 1.0, -2.0], [0.0, 1.0, -2.0]], dtype=np.float64)
    d_tie = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ref_tt, ref_tf = _reference_first_hits_bruteforce(v_tie, f_tie, o_tie, d_tie, t_min=1e-5, reach=10.0)
    got_tt, got_tf = _bvh_native.batch_ray_first_hit(
        v_tie, f_tie, o_tie, d_tie, t_min=1e-5, reach=10.0, lib_path=bvh_lib_path
    )
    max_dts["shared_edge_tie"] = _assert_ray_parity(got_tt, got_tf, ref_tt, ref_tf, "shared_edge_tie")
    assert got_tf[0] == 0

    # E. >32 coincident exit faces at identical tt -> exercises allocation-free second pass (need_tie_rescan)
    n_stack = 45
    v_stk_list = []
    f_stk_list = []
    for k in range(n_stack):
        slope = 0.05 * (n_stack - k)  # strictly decreasing slope -> smallest positive cos is at k = 0
        base_i = 3 * k
        # Pivot plane z = dz_off + slope * y so ALL 45 faces cross (0, 0, dz_off) within [t1, t1 + t_min]!
        dz_off = 1e-8 * (k % 7)
        v_stk_list.extend(
            [
                [-1.0, -1.0, dz_off - slope],
                [+1.0, -1.0, dz_off - slope],
                [0.0, +1.0, dz_off + slope],
            ]
        )
        f_stk_list.append([base_i, base_i + 1, base_i + 2])
    v_stk = np.asarray(v_stk_list, dtype=np.float64)
    f_stk = np.asarray(f_stk_list, dtype=np.int64)
    o_stk = np.array([[0.0, 0.0, -3.0], [0.0, -0.1, -3.0]], dtype=np.float64)
    d_stk = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ref_st, ref_sf = _reference_first_hits_bruteforce(v_stk, f_stk, o_stk, d_stk, t_min=1e-4, reach=10.0)
    got_st, got_sf = _bvh_native.batch_ray_first_hit(
        v_stk, f_stk, o_stk, d_stk, t_min=1e-4, reach=10.0, n_threads=2, lib_path=bvh_lib_path
    )
    max_dts["rescan_45_coincident"] = _assert_ray_parity(got_st, got_sf, ref_st, ref_sf, "rescan_45_coincident")
    assert got_sf[0] == 0  # steepest slope hits at z=dz_off and has smallest positive cos

    # F. Far-origin SE(3) +1000 mm + random rotation on multi-genus shell
    v_mg, f_mg = _multi_genus_shell_mesh()
    rot = _random_rotation_matrix(rng)
    shift = np.array([1000.0, -1000.0, 1000.0], dtype=np.float64)
    v_mg_t = v_mg @ rot.T + shift
    o_mg = (rng.uniform(-12.0, 12.0, size=(300, 3))) @ rot.T + shift
    d_mg = rng.normal(size=(300, 3))
    d_mg /= np.linalg.norm(d_mg, axis=1)[:, None]
    d_mg = d_mg @ rot.T
    ref_mt, ref_mf = _reference_first_hits_bruteforce(v_mg_t, f_mg, o_mg, d_mg, t_min=1e-8, reach=40.0)
    got_mt, got_mf = _bvh_native.batch_ray_first_hit(
        v_mg_t, f_mg, o_mg, d_mg, t_min=1e-8, reach=40.0, n_threads=4, lib_path=bvh_lib_path
    )
    max_dts["multi_genus_se3_1000"] = _assert_ray_parity(got_mt, got_mf, ref_mt, ref_mf, "multi_genus_se3_1000")

    # G. Non-contiguous, float32/int32, unaligned, and empty rays
    vf = np.asfortranarray(v_box, dtype=np.float32)
    ff = np.asfortranarray(f_box, dtype=np.int32)
    of = np.asfortranarray(orig_box[:50], dtype=np.float32)
    df = np.asfortranarray(dir_box[:50], dtype=np.float32)
    rt_nc, rf_nc = _reference_first_hits_bruteforce(
        vf.astype(np.float64), ff.astype(np.int64), of.astype(np.float64), df.astype(np.float64),
        t_min=t_min, reach=reach,
    )
    gt_nc, gf_nc = _bvh_native.batch_ray_first_hit(
        vf, ff, of, df, t_min=t_min, reach=reach, n_threads=2, lib_path=bvh_lib_path
    )
    max_dts["noncontiguous"] = _assert_ray_parity(gt_nc, gf_nc, rt_nc, rf_nc, "noncontiguous")

    gt_un, gf_un = _bvh_native.batch_ray_first_hit(
        _make_unaligned(v_box), _make_unaligned(f_box),
        _make_unaligned(orig_box[:50]), _make_unaligned(dir_box[:50]),
        own_vertex=_make_unaligned(np.full(50, -1, dtype=np.int64)),
        own_face=_make_unaligned(np.full(50, -1, dtype=np.int64)),
        t_min=t_min, reach=reach, lib_path=bvh_lib_path,
    )
    _assert_ray_parity(gt_un, gf_un, ref_t[:50], ref_f[:50], "unaligned")

    et, ef = _bvh_native.batch_ray_first_hit(
        v_box, f_box, np.empty((0, 3)), np.empty((0, 3)),
        own_vertex=np.empty((0,), dtype=np.int64), own_face=np.empty((0,), dtype=np.int64),
        t_min=1e-8, reach=10.0, lib_path=bvh_lib_path,
    )
    assert et.shape == (0,) and et.dtype == np.float64
    assert ef.shape == (0,) and ef.dtype == np.int64

    print(f"\n[S3-PERF-16 RAY] max |dt1| summary: {max_dts}")


# ---------------------------------------------------------------------------
# 4. Adversarial fail-closed validation (Python + direct C ABI)
# ---------------------------------------------------------------------------
def test_fail_closed_validation_python_and_c_abi(bvh_lib_path: Path) -> None:
    v, f = _closed_box_mesh((2.0, 2.0, 2.0))
    q = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float64)
    d = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)

    # Python winding validation
    for bad in (np.nan, np.inf, -np.inf):
        vb = v.copy()
        vb[0, 0] = bad
        with pytest.raises(ValueError):
            _bvh_native.winding_numbers_native(vb, f, q, lib_path=bvh_lib_path)
        qb = q.copy()
        qb[1, 2] = bad
        with pytest.raises(ValueError):
            _bvh_native.winding_numbers_native(v, f, qb, lib_path=bvh_lib_path)
    with pytest.raises(ValueError):
        _bvh_native.winding_numbers_native(v, np.array([[0, 1, len(v)]], dtype=np.int64), q, lib_path=bvh_lib_path)
    with pytest.raises(ValueError):
        _bvh_native.winding_numbers_native(v, f, q, n_threads=-1, lib_path=bvh_lib_path)

    # Python ray validation
    for bad_s in (0.0, -1.0, float("nan"), float("inf"), True, "1.0", 10**400):
        with pytest.raises(ValueError):
            _bvh_native.batch_ray_first_hit(v, f, q, d, t_min=bad_s, reach=10.0, lib_path=bvh_lib_path)
        with pytest.raises(ValueError):
            _bvh_native.batch_ray_first_hit(v, f, q, d, t_min=1e-6, reach=bad_s, lib_path=bvh_lib_path)
    with pytest.raises(ValueError):
        _bvh_native.batch_ray_first_hit(v, f, q, d, t_min=1.0, reach=1.0, lib_path=bvh_lib_path)
    with pytest.raises(ValueError):
        _bvh_native.batch_ray_first_hit(v, f, q, d[:1], t_min=1e-6, reach=10.0, lib_path=bvh_lib_path)
    with pytest.raises(ValueError):
        _bvh_native.batch_ray_first_hit(
            v, f, q, d, t_min=1e-6, reach=10.0, own_vertex=np.array([-2, 0], dtype=np.int64), lib_path=bvh_lib_path
        )
    with pytest.raises(ValueError):
        _bvh_native.batch_ray_first_hit(
            v, f, q, d, t_min=1e-6, reach=10.0, own_vertex=np.array([len(v), 0], dtype=np.int64), lib_path=bvh_lib_path
        )
    with pytest.raises(ValueError):
        _bvh_native.batch_ray_first_hit(
            v, f, q, d, t_min=1e-6, reach=10.0, own_face=np.array([0, len(f)], dtype=np.int64), lib_path=bvh_lib_path
        )
    with pytest.raises(ValueError):
        _bvh_native.batch_ray_first_hit(
            v, f, q, d, t_min=1e-6, reach=10.0, own_face=np.array([True, False], dtype=bool), lib_path=bvh_lib_path
        )

    # Raw C ABI checks (confirm sentinel outputs untouched on errors)
    lib = _bvh_native.load_bvh_library(lib_path=bvh_lib_path)
    dbl_ptr = ctypes.POINTER(ctypes.c_double)
    i64_ptr = ctypes.POINTER(ctypes.c_int64)
    null_d = dbl_ptr()
    null_i = i64_ptr()

    fn_w = lib.ivn_bvh_winding_numbers
    w_out = np.full(2, -777.0, dtype=np.float64)
    assert fn_w(null_d, len(v), f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), 2, w_out.ctypes.data_as(dbl_ptr), 1) == 1
    assert fn_w(v.ctypes.data_as(dbl_ptr), 0, f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), 2, w_out.ctypes.data_as(dbl_ptr), 1) == 2
    assert fn_w(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), 2, w_out.ctypes.data_as(dbl_ptr), -3) == 2
    assert fn_w(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), (1 << 30) + 1, q.ctypes.data_as(dbl_ptr), 2, w_out.ctypes.data_as(dbl_ptr), 1) == 7
    vb = v.copy()
    vb[0, 0] = np.nan
    assert fn_w(vb.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), 2, w_out.ctypes.data_as(dbl_ptr), 1) == 4
    fb = f.copy()
    fb[0, 1] = -1
    assert fn_w(v.ctypes.data_as(dbl_ptr), len(v), fb.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), 2, w_out.ctypes.data_as(dbl_ptr), 1) == 5
    qb = q.copy()
    qb[0, 1] = np.inf
    assert fn_w(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), qb.ctypes.data_as(dbl_ptr), 2, w_out.ctypes.data_as(dbl_ptr), 1) == 6
    assert np.all(w_out == -777.0)
    assert fn_w(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), null_d, 0, null_d, 1) == 0

    fn_r = lib.ivn_bvh_batch_ray_first_hit
    t_out = np.full(2, -777.0, dtype=np.float64)
    f_out = np.full(2, -99, dtype=np.int64)
    assert fn_r(null_d, len(v), f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), d.ctypes.data_as(dbl_ptr),
                null_i, null_i, 2, 1e-6, 10.0, t_out.ctypes.data_as(dbl_ptr), f_out.ctypes.data_as(i64_ptr), 1) == 1
    assert fn_r(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), 0, q.ctypes.data_as(dbl_ptr), d.ctypes.data_as(dbl_ptr),
                null_i, null_i, 2, 1e-6, 10.0, t_out.ctypes.data_as(dbl_ptr), f_out.ctypes.data_as(i64_ptr), 1) == 2
    assert fn_r(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), d.ctypes.data_as(dbl_ptr),
                null_i, null_i, 2, 0.0, 10.0, t_out.ctypes.data_as(dbl_ptr), f_out.ctypes.data_as(i64_ptr), 1) == 3
    assert fn_r(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), d.ctypes.data_as(dbl_ptr),
                null_i, null_i, 2, 5.0, 5.0, t_out.ctypes.data_as(dbl_ptr), f_out.ctypes.data_as(i64_ptr), 1) == 3
    assert fn_r(vb.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), d.ctypes.data_as(dbl_ptr),
                null_i, null_i, 2, 1e-6, 10.0, t_out.ctypes.data_as(dbl_ptr), f_out.ctypes.data_as(i64_ptr), 1) == 4
    ov_bad = np.array([0, len(v)], dtype=np.int64)
    assert fn_r(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), d.ctypes.data_as(dbl_ptr),
                ov_bad.ctypes.data_as(i64_ptr), null_i, 2, 1e-6, 10.0, t_out.ctypes.data_as(dbl_ptr), f_out.ctypes.data_as(i64_ptr), 1) == 5
    of_bad = np.array([-2, 0], dtype=np.int64)
    assert fn_r(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), d.ctypes.data_as(dbl_ptr),
                null_i, of_bad.ctypes.data_as(i64_ptr), 2, 1e-6, 10.0, t_out.ctypes.data_as(dbl_ptr), f_out.ctypes.data_as(i64_ptr), 1) == 5
    db = d.copy()
    db[1, 0] = np.nan
    assert fn_r(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), q.ctypes.data_as(dbl_ptr), db.ctypes.data_as(dbl_ptr),
                null_i, null_i, 2, 1e-6, 10.0, t_out.ctypes.data_as(dbl_ptr), f_out.ctypes.data_as(i64_ptr), 1) == 6
    assert np.all(t_out == -777.0) and np.all(f_out == -99)
    assert fn_r(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), null_d, null_d,
                null_i, null_i, 0, 1e-6, 10.0, null_d, null_i, 1) == 0


# ---------------------------------------------------------------------------
# 5. 50k-triangle closed mesh benchmark (100 winding probes + 40,000 rays)
# ---------------------------------------------------------------------------
def test_benchmark_50k_triangles_winding_and_ray(bvh_lib_path: Path) -> None:
    # UV sphere: n_lat=126, n_lon=200 -> 200 + 124*200*2 + 200 = 50,000 triangles exact!
    v, f = _uv_sphere_mesh(radius=12.0, n_lat=126, n_lon=200)
    assert f.shape[0] == 50_000, f"Expected 50000 tris, got {f.shape[0]}"

    rng = np.random.default_rng(1616)
    q_wind = rng.uniform(-16.0, 16.0, size=(100, 3))

    # Warmup winding
    _ = _bvh_native.winding_numbers_native(v, f, q_wind[:4], n_threads=0, lib_path=bvh_lib_path)

    t0 = time.perf_counter()
    w_py = _winding_numbers(q_wind, v, f)
    ms_w_py = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    w_1t = _bvh_native.winding_numbers_native(v, f, q_wind, n_threads=1, lib_path=bvh_lib_path)
    ms_w_1t = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    w_mt = _bvh_native.winding_numbers_native(v, f, q_wind, n_threads=0, lib_path=bvh_lib_path)
    ms_w_mt = (time.perf_counter() - t0) * 1000.0

    assert np.array_equal(w_1t.view(np.uint64), w_mt.view(np.uint64))
    w_err = float(np.max(np.abs(w_mt - w_py)))
    assert w_err <= 1e-12, f"50k winding err={w_err:.3e}"

    # 40,000 rays: mix of inward vertex normals (25,002 verts) + random interior/exterior rays
    n_v = _vertex_normals(v, f)
    n_extra = 40_000 - len(v)
    o_extra = rng.uniform(-15.0, 15.0, size=(n_extra, 3))
    d_extra = rng.normal(size=(n_extra, 3))
    d_extra /= np.linalg.norm(d_extra, axis=1)[:, None]
    origins = np.ascontiguousarray(np.vstack([v, o_extra]), dtype=np.float64)
    directions = np.ascontiguousarray(np.vstack([-n_v, d_extra]), dtype=np.float64)
    own_v = np.full(40_000, -1, dtype=np.int64)
    own_v[: len(v)] = np.arange(len(v), dtype=np.int64)
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    t_min = 1e-9 * max(diag, 1.0)
    reach = diag

    # Warmup rays
    _ = _bvh_native.batch_ray_first_hit(
        v, f, origins[:64], directions[:64], t_min=t_min, reach=reach, own_vertex=own_v[:64], lib_path=bvh_lib_path
    )

    t0 = time.perf_counter()
    rt_1t, rf_1t = _bvh_native.batch_ray_first_hit(
        v, f, origins, directions, t_min=t_min, reach=reach, own_vertex=own_v, n_threads=1, lib_path=bvh_lib_path
    )
    ms_r_1t = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    rt_mt, rf_mt = _bvh_native.batch_ray_first_hit(
        v, f, origins, directions, t_min=t_min, reach=reach, own_vertex=own_v, n_threads=0, lib_path=bvh_lib_path
    )
    ms_r_mt = (time.perf_counter() - t0) * 1000.0

    assert np.array_equal(rt_1t.view(np.uint64), rt_mt.view(np.uint64))
    assert np.array_equal(rf_1t, rf_mt)

    # Exact spot-check 200 rays against zero-cull brute-force Python reference + time extrapolate
    spot_idx = rng.choice(40_000, size=200, replace=False)
    t0 = time.perf_counter()
    ref_st, ref_sf = _reference_first_hits_bruteforce(
        v, f, origins[spot_idx], directions[spot_idx],
        t_min=t_min, reach=reach, own_v=own_v[spot_idx],
    )
    ms_r_py_200 = (time.perf_counter() - t0) * 1000.0
    r_err = _assert_ray_parity(
        rt_mt[spot_idx], rf_mt[spot_idx], ref_st, ref_sf, "50k_spot_200",
        allow_cos_tie_vfd=(v, f, directions[spot_idx]),
    )
    # Also time the actual cKDTree-based Python first_hits path on a 2,000-ray subset for realistic speedup.
    ms_r_kd_2000 = _bench_python_kd_first_hits(v, f, origins[:2000], directions[:2000], own_v[:2000], t_min, reach)
    est_r_kd_40k = ms_r_kd_2000 * 20.0

    print(
        f"\n[S3-PERF-16 BENCH] 50,000-tri closed sphere (V={len(v)}, F={len(f)}):\n"
        f"  Winding (100 probes): Python={ms_w_py:7.1f} ms | C++ 1T={ms_w_1t:6.1f} ms ({ms_w_py/ms_w_1t:5.1f}x) "
        f"| C++ MT={ms_w_mt:5.1f} ms ({ms_w_py/ms_w_mt:5.1f}x) | max|dw|={w_err:.3e}\n"
        f"  Rays (40,000 rays)  : Py-cKDTree est={est_r_kd_40k:7.1f} ms (2k={ms_r_kd_2000:.1f} ms, "
        f"brute-200={ms_r_py_200:.1f} ms) | C++ 1T={ms_r_1t:6.1f} ms ({est_r_kd_40k/ms_r_1t:5.1f}x) "
        f"| C++ MT={ms_r_mt:5.1f} ms ({est_r_kd_40k/ms_r_mt:5.1f}x) | max|dt1|={r_err:.3e}"
    )


def _bench_python_kd_first_hits(
    v: np.ndarray,
    f: np.ndarray,
    p: np.ndarray,
    d: np.ndarray,
    own_v: np.ndarray,
    t_min: float,
    reach: float,
) -> float:
    from scipy.spatial import cKDTree

    from ivn.guide_hug import TriIndex

    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1, e2 = b - a, c - a
    fn = np.cross(e1, e2)
    area2 = np.linalg.norm(fn, axis=1)
    fn_u = fn / np.where(area2 > 0, area2, 1.0)[:, None]
    index = TriIndex(a, b, c)
    seg_len = reach / 4.0
    r_seg = seg_len / 2.0

    t0 = time.perf_counter()
    t1 = np.full(p.shape[0], np.inf)
    face = np.full(p.shape[0], -1, dtype=np.int64)
    n_seg = max(1, int(math.ceil(reach / seg_len - 1e-9)))
    if index.tree is not None:
        qpts = (p[:, None, :] + d[:, None, :] * ((np.arange(n_seg) + 0.5) * seg_len)[None, :, None]).reshape(-1, 3)
        sp = cKDTree(qpts).sparse_distance_matrix(index.tree, r_seg + index.rmax_small, output_type="ndarray")
        ti = index.small_idx[sp["j"]]
        keep = sp["v"] - index.rad[ti] <= r_seg
        qi, ti = sp["i"][keep] // n_seg, ti[keep]
    else:
        qi, ti = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if qi.size > 0:
        rel = index.cent[ti] - p[qi]
        dd = d[qi]
        sproj = np.einsum("ij,ij->i", rel, dd)
        perp2 = np.einsum("ij,ij->i", rel, rel) - sproj * sproj
        keep = perp2 <= (index.rad[ti] * (1.0 + 1e-9) + 1e-9) ** 2
        keep &= ~(f[ti] == own_v[qi][:, None]).any(axis=1)
        qi, ti, dd = qi[keep], ti[keep], dd[keep]
        pvec = np.cross(dd, e2[ti])
        det = np.einsum("ij,ij->i", e1[ti], pvec)
        ok = np.abs(det) > 1e-14
        qi, ti, dd, pvec, det = qi[ok], ti[ok], dd[ok], pvec[ok], det[ok]
        inv = 1.0 / det
        tvec = p[qi] - a[ti]
        u = np.einsum("ij,ij->i", tvec, pvec) * inv
        qv = np.cross(tvec, e1[ti])
        w = np.einsum("ij,ij->i", dd, qv) * inv
        tt = np.einsum("ij,ij->i", e2[ti], qv) * inv
        hit = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1.0 + 1e-9) & (tt > t_min) & (tt <= reach)
        qi, ti, dd, tt = qi[hit], ti[hit], dd[hit], tt[hit]
        np.minimum.at(t1, qi, tt)
        cos = np.einsum("ij,ij->i", dd, fn_u[ti])
        first = (tt <= t1[qi] + t_min) & (cos > 0.0)
        qi, ti, cos = qi[first], ti[first], cos[first]
        order = np.lexsort((cos, qi))
        qi, ti = qi[order], ti[order]
        head = np.ones(qi.size, dtype=bool)
        if head.size > 1:
            head[1:] = qi[1:] != qi[:-1]
        face[qi[head]] = ti[head]
    return (time.perf_counter() - t0) * 1000.0
