"""Tests, exact parity proof vs ivn.mesh_selfint, ASan/UBSan check, bitwise
thread determinism, and real-case benchmark for S3-PERF-5:
zero-dependency C++17 ctypes exact AABB-BVH self-intersection kernel.
"""
from __future__ import annotations

import ast
import ctypes
import importlib.util
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Optional, Tuple
from unittest import mock

import numpy as np
import pytest

from ivn import _selfint_native
from ivn.mesh_selfint import self_intersections

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPO_ROOT / "native" / "ivn_selfint" / "build_selfint.py"
SELFINT_SOURCE = REPO_ROOT / "native" / "ivn_selfint" / "ivn_selfint.cpp"
WRAPPER_PATH = REPO_ROOT / "ivn" / "_selfint_native.py"


def _load_build_module():
    spec = importlib.util.spec_from_file_location("ivn_build_selfint", str(BUILD_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_cxx_compiler() -> bool:
    if sys.platform == "win32":
        return any(shutil.which(c) is not None for c in ("cl", "cl.exe", "g++", "clang++"))
    return any(shutil.which(c) is not None for c in ("clang++", "g++"))


def _sort_pairs(pairs: np.ndarray) -> np.ndarray:
    arr = np.asarray(pairs, dtype=np.int64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    arr = arr.reshape(-1, 2)
    a = np.minimum(arr[:, 0], arr[:, 1])
    b = np.maximum(arr[:, 0], arr[:, 1])
    order = np.lexsort((b, a))
    return np.ascontiguousarray(np.column_stack((a[order], b[order])), dtype=np.int64)


def _assert_parity(
    verts: np.ndarray,
    faces: np.ndarray,
    lib_path: Path,
    *,
    eps: Optional[float] = None,
    check_patch: bool = True,
    n_threads: int = 1,
    backend: str = "bvh",
    label: str = "",
) -> _selfint_native.SelfIntResult:
    n_si_ref, n_cop_ref, pairs_ref = self_intersections(
        verts, faces, eps=eps, check_patch=check_patch, return_pairs=True, backend=backend
    )
    max_w = max(int(n_si_ref) + 16, 64)
    res = _selfint_native.detect_self_intersections(
        verts,
        faces,
        eps=eps,
        check_patch=check_patch,
        max_witnesses=max_w,
        n_threads=n_threads,
        lib_path=lib_path,
    )
    ref_sorted = _sort_pairs(pairs_ref)
    assert res.n_hits == n_si_ref, (
        f"[{label}] cp={check_patch} n_hits mismatch: native={res.n_hits} vs ref={n_si_ref}"
    )
    assert res.n_coplanar == n_cop_ref, (
        f"[{label}] cp={check_patch} n_coplanar mismatch: native={res.n_coplanar} vs ref={n_cop_ref}"
    )
    assert np.array_equal(res.witness_pairs, ref_sorted), (
        f"[{label}] cp={check_patch} witness pairs mismatch:\n"
        f"  native={res.witness_pairs.tolist()}\n  ref   ={ref_sorted.tolist()}"
    )
    assert res.witness_kinds.shape == (res.witness_pairs.shape[0],)
    if res.witness_kinds.size:
        assert np.all(np.isin(res.witness_kinds, [1, 2, 3]))
    return res


@pytest.fixture(scope="module")
def selfint_lib_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not _has_cxx_compiler():
        pytest.skip("No C++17 compiler available on host")
    build_mod = _load_build_module()
    out_dir = tmp_path_factory.mktemp("ivn_selfint_native")
    lib_path = build_mod.build_selfint(out_dir=out_dir, arch="native")
    assert lib_path.is_file() and lib_path.stat().st_size > 0
    return lib_path


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    d = np.diag(np.sign(np.diag(r)))
    q = q @ d
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float64)


def _closed_box_mesh(half_extents: Tuple[float, float, float] = (3.0, 2.0, 1.5)):
    hx, hy, hz = half_extents
    verts = np.array(
        [
            [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
            [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _icosphere_mesh(radius: float = 5.0, subdivisions: int = 2):
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts = [
        [-1.0, phi, 0.0], [1.0, phi, 0.0], [-1.0, -phi, 0.0], [1.0, -phi, 0.0],
        [0.0, -1.0, phi], [0.0, 1.0, phi], [0.0, -1.0, -phi], [0.0, 1.0, -phi],
        [phi, 0.0, -1.0], [phi, 0.0, 1.0], [-phi, 0.0, -1.0], [-phi, 0.0, 1.0],
    ]
    verts = [
        [c / math.sqrt(1.0 + phi * phi) for c in row] for row in verts
    ]
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    for _ in range(subdivisions):
        edge_mid = {}
        new_faces = []

        def midpoint(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in edge_mid:
                mx = 0.5 * (verts[i][0] + verts[j][0])
                my = 0.5 * (verts[i][1] + verts[j][1])
                mz = 0.5 * (verts[i][2] + verts[j][2])
                norm = math.sqrt(mx * mx + my * my + mz * mz)
                edge_mid[key] = len(verts)
                verts.append([mx / norm, my / norm, mz / norm])
            return edge_mid[key]

        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        faces = new_faces
    v = np.asarray(verts, dtype=np.float64) * radius
    return v, np.asarray(faces, dtype=np.int64)


def _find_demo_bundle_npz(case_name: str) -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / case_name / "arrays.npz")
    candidates.append(REPO_ROOT / "outputs" / "demo_bundles" / case_name / "arrays.npz")
    candidates.append(
        REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles" / case_name / "arrays.npz"
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _crop_mesh_to_target_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    target_faces: int = 90_234,
) -> Tuple[np.ndarray, np.ndarray]:
    centroids = verts[faces].mean(axis=1)
    order = np.argsort(centroids[:, 0], kind="mergesort")
    sel_faces = faces[order[: min(target_faces, faces.shape[0])]]
    used, inv = np.unique(sel_faces, return_inverse=True)
    return (
        np.ascontiguousarray(verts[used], dtype=np.float64),
        np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int64),
    )


def test_python39_ast_and_no_bare_except_or_gui_imports() -> None:
    forbidden_roots = {"qt", "PyQt5", "PyQt6", "PySide2", "PySide6", "slicer", "vtk", "scipy"}
    for path in (BUILD_SCRIPT, WRAPPER_PATH, Path(__file__).resolve()):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {path}:{node.lineno}"
                assert not (
                    len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                ), f"except: pass found in {path}:{node.lineno}"
            if path == WRAPPER_PATH:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        assert root not in forbidden_roots, f"Forbidden import {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    assert root not in forbidden_roots, f"Forbidden import from {node.module}"


@pytest.mark.skipif(sys.platform != "darwin", reason="Universal lipo build is macOS-specific")
def test_macos_universal_lipo_build(tmp_path: Path) -> None:
    if not (_has_cxx_compiler() and shutil.which("lipo")):
        pytest.skip("clang++ or lipo unavailable")
    build_mod = _load_build_module()
    out_lib = build_mod.build_selfint(out_dir=tmp_path, arch="universal")
    assert out_lib.is_file() and out_lib.stat().st_size > 0
    proc = subprocess.run(
        ["lipo", "-archs", str(out_lib)],
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    archs = set(proc.stdout.strip().split())
    assert {"arm64", "x86_64"}.issubset(archs), f"Expected arm64+x86_64, got {archs}"


def test_windows_build_command_flags_and_strict_compile(tmp_path: Path) -> None:
    build_mod = _load_build_module()
    src = SELFINT_SOURCE
    out = tmp_path / "ivn_selfint.dll"

    # MSVC cl.exe command flags
    captured = []
    with mock.patch.object(
        build_mod.shutil, "which", side_effect=lambda c: "cl.exe" if c == "cl" else None
    ), mock.patch.object(
        build_mod, "_run_cmd", side_effect=lambda cmd, cwd=None: captured.append(list(cmd))
    ):
        build_mod._build_windows(src, out, "x86_64")
    msvc_cmd = captured[0]
    for flag in ("/std:c++17", "/permissive-", "/fp:precise", "/MT", "/W4", "/LD", "/link"):
        assert flag in msvc_cmd, f"Missing MSVC flag {flag} in {msvc_cmd}"
    assert any(a.startswith("/IMPLIB:") for a in msvc_cmd)

    # MinGW g++ command flags
    captured.clear()
    with mock.patch.object(
        build_mod.shutil, "which", side_effect=lambda c: "g++" if c == "g++" else None
    ), mock.patch.object(
        build_mod, "_probe_target_machine", return_value="x86_64-w64-mingw32"
    ), mock.patch.object(
        build_mod, "_run_cmd", side_effect=lambda cmd, cwd=None: captured.append(list(cmd))
    ):
        build_mod._build_windows(src, out, "native")
    mingw_cmd = captured[0]
    for flag in (
        "-std=c++17", "-ffp-contract=off", "-pthread", "-static",
        "-static-libgcc", "-static-libstdc++", "-Wpedantic",
    ):
        assert flag in mingw_cmd, f"Missing MinGW flag {flag} in {mingw_cmd}"

    # Windows clang++ targeting MSVC must NOT pass GCC-only static-libgcc flags
    captured.clear()
    with mock.patch.object(
        build_mod.shutil, "which", side_effect=lambda c: "clang++" if c == "clang++" else None
    ), mock.patch.object(
        build_mod, "_probe_target_machine", return_value="x86_64-pc-windows-msvc"
    ), mock.patch.object(
        build_mod, "_run_cmd", side_effect=lambda cmd, cwd=None: captured.append(list(cmd))
    ):
        build_mod._build_windows(src, out, "x86_64")
    cm_cmd = captured[0]
    assert "-ffp-contract=off" in cm_cmd
    assert "-static-libgcc" not in cm_cmd and "-static-libstdc++" not in cm_cmd
    assert any(a.startswith("-Wl,/IMPLIB:") for a in cm_cmd)

    # Strict warning-free C++17 compile on host (POSIX)
    if sys.platform != "win32" and _has_cxx_compiler():
        cxx = shutil.which("clang++") or shutil.which("g++")
        assert cxx is not None
        strict_out = tmp_path / _selfint_native.default_library_filename()
        cmd = [
            cxx, "-std=c++17", "-O3", "-DNDEBUG", "-ffp-contract=off", "-fPIC",
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            "-fvisibility=hidden",
            "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wsign-conversion",
            "-Wshadow", "-Wdouble-promotion", "-Wundef", "-Wcast-align", "-Werror",
            str(src), "-o", str(strict_out),
        ]
        if sys.platform != "darwin":
            cmd.append("-pthread")
        subprocess.run(
            cmd,
            env={**os.environ, "PYTHONUTF8": "1"},
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert strict_out.is_file() and strict_out.stat().st_size > 0


@pytest.mark.skipif(sys.platform == "win32", reason="ASan/UBSan test driver uses POSIX compiler")
def test_asan_ubsan_clean(tmp_path: Path) -> None:
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++17 compiler available")

    driver = tmp_path / "san_driver.cpp"
    driver.write_text(
        r'''
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" int32_t ivn_selfint_detect(
    const double* vertices, int64_t n_vertices,
    const int64_t* faces, int64_t n_faces,
    double eps, int32_t check_patch, int64_t max_witnesses,
    int64_t* out_n_hits, int64_t* out_n_coplanar,
    int64_t* out_witness_pairs, int32_t* out_witness_kinds,
    int64_t* out_n_witnesses, int32_t n_threads
);

static void check_case(const std::vector<double>& v, const std::vector<int64_t>& f,
                       double eps, int32_t cp, int64_t max_w, int32_t nt,
                       int64_t exp_hits, int64_t exp_cop) {
    int64_t nh = -1, nc = -1, nw = -1;
    std::vector<int64_t> wp(static_cast<size_t>(max_w > 0 ? max_w * 2 : 2), -1);
    std::vector<int32_t> wk(static_cast<size_t>(max_w > 0 ? max_w : 1), -1);
    int32_t rc = ivn_selfint_detect(
        v.data(), static_cast<int64_t>(v.size() / 3),
        f.empty() ? nullptr : f.data(), static_cast<int64_t>(f.size() / 3),
        eps, cp, max_w, &nh, &nc,
        max_w > 0 ? wp.data() : nullptr,
        max_w > 0 ? wk.data() : nullptr,
        &nw, nt
    );
    assert(rc == 0);
    assert(nh == exp_hits);
    assert(nc == exp_cop);
    assert(nw == (exp_hits < max_w ? exp_hits : max_w));
}

int main() {
    // 1. Folded shared-edge coplanar triangles
    std::vector<double> vf = {0,0,0, 2,0,0, 0,2,0, 0.5,0.5,0};
    std::vector<int64_t> ff = {0,1,2, 0,1,3};
    check_case(vf, ff, 1e-9, 1, 8, 1, 1, 1);
    check_case(vf, ff, 1e-9, 0, 8, 1, 0, 0);

    // 2. Duplicate face (shared == 3)
    std::vector<int64_t> fd = {0,1,2, 0,2,1};
    check_case(vf, fd, 1e-9, 1, 8, 1, 1, 1);

    // 3. Piercing triangles
    std::vector<double> vp = {0,0,0, 2,0,0, 0,2,0, 0.5,0.5,-1, 0.5,0.5,1, 1.5,0.5,0};
    std::vector<int64_t> fp = {0,1,2, 3,4,5};
    check_case(vp, fp, 1e-9, 1, 8, 4, 1, 0);
    check_case(vp, fp, 1e-9, 0, 8, 4, 1, 0);

    // 4. Degenerate / collapsed / collinear + normal
    std::vector<double> vd = {
        0,0,0, 0,0,0, 0,0,0,
        0,0,0, 1,0,0, 2,0,0,
        0,0,0, 2,0,0, 0,2,0,
        1e-12,0,0, 2,1e-12,0, 0.5,0.5,0
    };
    std::vector<int64_t> fdeg = {0,1,2, 3,4,5, 6,7,8, 9,10,11};
    check_case(vd, fdeg, 1e-9, 1, 8, 2, 1, 1);

    // 5. Extreme scales triggering Stage C & Stage D dyadic BigInt
    const double dmax = std::numeric_limits<double>::max();
    const double dmin = std::numeric_limits<double>::denorm_min();
    std::vector<double> vext = {
        -1e307, 0, 0, 1e307, 0, 0, 0, 1e307, 0,
        0, 0.5e307, -1e306, 0, 0.5e307, 1e306, 1e306, 0.5e307, 0
    };
    check_case(vext, fp, 0.0, 1, 8, 1, 1, 0);

    std::vector<double> vsub = {
        0,0,0, 100*dmin,0,0, 0,100*dmin,0,
        20*dmin,20*dmin,-50*dmin, 20*dmin,20*dmin,50*dmin, 60*dmin,20*dmin,0
    };
    check_case(vsub, fp, 0.0, 1, 8, 1, 1, 0);

    std::vector<double> vhi = {
        dmax,0,0, dmax,1,0, dmax,0,1,
        dmax,0.2,0.2, dmax,0.8,0.1, dmax,0.1,0.8
    };
    check_case(vhi, fp, 0.0, 1, 8, 1, 1, 1);

    // 6. Many overlapping faces across 8 threads + witness truncation
    std::vector<double> vm;
    std::vector<int64_t> fm;
    for (int i = 0; i < 40; ++i) {
        double z = static_cast<double>(i) * 1e-4;
        vm.push_back(0.0); vm.push_back(0.0); vm.push_back(z);
        vm.push_back(2.0); vm.push_back(0.0); vm.push_back(z);
        vm.push_back(0.0); vm.push_back(2.0); vm.push_back(z);
        int64_t b = static_cast<int64_t>(i * 3);
        fm.push_back(b); fm.push_back(b+1); fm.push_back(b+2);
    }
    // Add one piercing face through all 40 planes
    int64_t pb = static_cast<int64_t>(vm.size() / 3);
    vm.insert(vm.end(), {0.3, 0.3, -1.0, 0.3, 0.3, 1.0, 1.0, 0.3, 0.0});
    fm.insert(fm.end(), {pb, pb+1, pb+2});
    check_case(vm, fm, 0.0, 1, 5, 8, 40, 0);
    check_case(vm, fm, 0.0, 1, 0, 4, 40, 0);

    // 8. Disjoint-AABB 1..4 ulp near-coplanar double sheets with eps > 0 (P0-1 regression)
    {
        const double eps64 = std::numeric_limits<double>::epsilon();
        std::vector<double> v_sheet_sep = {
            0.0, 0.0, 1.0,  2.0, 0.0, 1.0,  0.0, 2.0, 1.0,
            0.2, 0.2, 1.0 + eps64,  1.8, 0.2, 1.0 + eps64,  0.2, 1.8, 1.0 + eps64
        };
        check_case(v_sheet_sep, fp, 1e-9, 1, 8, 1, 1, 0);
        check_case(v_sheet_sep, fp, 0.0, 1, 8, 1, 0, 0);
        check_case(v_sheet_sep, fp, 1e-9, 0, 8, 1, 0, 0);
    }

    // 9. Canonical face_id ordering on near-coplanar drop-axis mismatch (P0-2 regression)
    {
        std::vector<double> v_ord = {
            -4.440892098500626e-22, -9.999999999999997e-07, -1.999999999999999e-06,
            -2.0000000000000003e-06, 2.0000000000000008e-06, 1.999999999999999e-06,
            -1.9999999999999995e-06, 1.000000000000001e-06, 2.0000000000000008e-06,
            1.1102230246251564e-21, 1.0e-06, -2.0e-06,
            -1.9999999999999995e-06, 2.0000000000000003e-06, 1.999999999999999e-06
        };
        std::vector<int64_t> f_fwd = {4, 3, 1,  2, 3, 0};
        std::vector<int64_t> f_rev = {2, 3, 0,  4, 3, 1};
        check_case(v_ord, f_fwd, 0.0, 1, 8, 1, 1, 0);
        check_case(v_ord, f_rev, 0.0, 1, 8, 1, 0, 0);
    }

    // 10. Repeated vertex IDs inside faces, -0.0, DBL_MAX eps, and subnormal interval bound (P1)
    {
        std::vector<double> v_rep = {0,0,0, 1,0,0, 0,1,0, 0.5,0.5,-0.0};
        std::vector<int64_t> f_rep = {0,0,1, 0,1,1, 0,0,0, 0,1,2};
        check_case(v_rep, f_rep, dmax, 1, 8, 2, 0, 0);
        check_case(v_rep, f_rep, -0.0, 0, 8, 1, 0, 0);

        std::vector<double> v_sub_int = {
            -1.0, 0.0, 1.0,  0.0, 0.0, -1.0,  5.0 * dmin, 0.0, 1.0,
            0.0, -1.0, 0.0,  3.0 * dmin, 1.0, 0.0,  1.0, 1.0, 0.0
        };
        check_case(v_sub_int, fp, 0.0, 0, 8, 1, 1, 0);
        check_case(v_sub_int, fp, 0.0, 1, 8, 1, 1, 0);
    }

    // 11. Stage D dyadic BigInt: mixed 2^405 + 2^360 near-coplanar & huge coplanar overlap
    {
        const double s_near = std::ldexp(1.0, 405);
        const double e_big = std::ldexp(1.0, 360);
        std::vector<double> v_nb = {
            s_near, s_near, s_near,
            s_near + 2.0 * e_big, s_near, s_near,
            s_near, s_near + 2.0 * e_big, s_near,
            s_near + 0.5 * e_big, s_near + 0.5 * e_big, s_near
        };
        check_case(v_nb, ff, 0.0, 1, 8, 1, 1, 1);

        std::vector<double> v_nb_sep = {
            s_near, s_near, s_near,
            s_near + 2.0 * e_big, s_near, s_near,
            s_near, s_near + 2.0 * e_big, s_near,
            s_near + 0.5 * e_big, s_near + 0.5 * e_big, s_near + std::ldexp(1.0, 353),
            s_near + 1.5 * e_big, s_near + 0.5 * e_big, s_near + std::ldexp(1.0, 353),
            s_near + 0.5 * e_big, s_near + 1.5 * e_big, s_near + std::ldexp(1.0, 353)
        };
        check_case(v_nb_sep, fp, std::ldexp(1.0, 365), 1, 8, 1, 1, 0);
    }

    // 7. Fail-closed ABI error checks
    int64_t nh = 0, nc = 0, nw = 0;
    assert(ivn_selfint_detect(nullptr, 3, fp.data(), 2, 0.0, 1, 0, &nh, &nc, nullptr, nullptr, &nw, 1) == 1);
    assert(ivn_selfint_detect(vf.data(), 0, fp.data(), 2, 0.0, 1, 0, &nh, &nc, nullptr, nullptr, &nw, 1) == 2);
    assert(ivn_selfint_detect(vf.data(), 4, fp.data(), 2, 0.0, 2, 0, &nh, &nc, nullptr, nullptr, &nw, 1) == 2);
    assert(ivn_selfint_detect(vf.data(), 4, fp.data(), 2, -1.0, 1, 0, &nh, &nc, nullptr, nullptr, &nw, 1) == 3);
    std::vector<double> vnan = vf;
    vnan[0] = std::numeric_limits<double>::quiet_NaN();
    assert(ivn_selfint_detect(vnan.data(), 4, ff.data(), 2, 0.0, 1, 0, &nh, &nc, nullptr, nullptr, &nw, 1) == 4);
    std::vector<int64_t> foob = {0, 1, 99};
    assert(ivn_selfint_detect(vf.data(), 4, foob.data(), 1, 0.0, 1, 0, &nh, &nc, nullptr, nullptr, &nw, 1) == 5);
    assert(ivn_selfint_detect(vf.data(), 4, ff.data(), (int64_t{1} << 30) + 1, 0.0, 1, 0, &nh, &nc, nullptr, nullptr, &nw, 1) == 6);
    assert(ivn_selfint_detect(vf.data(), 4, nullptr, 0, 0.0, 1, 0, &nh, &nc, nullptr, nullptr, &nw, 1) == 0);
    return 0;
}
''',
        encoding="utf-8",
    )
    san_bin = tmp_path / "san_driver"
    cmd = [
        cxx, "-std=c++17", "-O1", "-g", "-fno-omit-frame-pointer", "-ffp-contract=off",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wsign-conversion",
        "-Wshadow", "-Wdouble-promotion", "-Wundef", "-Wcast-align", "-Werror",
        str(SELFINT_SOURCE), str(driver), "-o", str(san_bin),
    ]
    if sys.platform != "darwin":
        cmd.append("-pthread")
    build_proc = subprocess.run(
        cmd,
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert build_proc.returncode == 0, f"ASan/UBSan build failed:\n{build_proc.stderr}\n{build_proc.stdout}"

    run_proc = subprocess.run(
        [str(san_bin)],
        env={**os.environ, "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1", "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert run_proc.returncode == 0, f"ASan/UBSan run failed:\n{run_proc.stderr}\n{run_proc.stdout}"


def test_parity_manifolds_piercing_coplanar_and_folded(selfint_lib_path: Path) -> None:
    # 1. Clean closed manifold meshes: box (6 coplanar face pairs) & icosphere (0, 0)
    v_box, f_box = _closed_box_mesh()
    r_b0 = _assert_parity(v_box, f_box, selfint_lib_path, check_patch=False, label="box")
    assert (r_b0.n_hits, r_b0.n_coplanar) == (0, 0)
    r_b1 = _assert_parity(v_box, f_box, selfint_lib_path, check_patch=True, label="box")
    assert (r_b1.n_hits, r_b1.n_coplanar) == (0, 6)

    v_ico, f_ico = _icosphere_mesh(radius=5.0, subdivisions=2)
    r_i0 = _assert_parity(v_ico, f_ico, selfint_lib_path, check_patch=False, label="icosphere")
    r_i1 = _assert_parity(v_ico, f_ico, selfint_lib_path, check_patch=True, label="icosphere")
    assert (r_i0.n_hits, r_i0.n_coplanar) == (0, 0)
    assert (r_i1.n_hits, r_i1.n_coplanar) == (0, 0)

    # 2. Piercing triangles (shared=0)
    v_pierce = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
         [0.4, 0.4, -1.0], [0.4, 0.4, 1.0], [1.4, 0.4, 0.0]],
        dtype=np.float64,
    )
    f_pair = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    rp0 = _assert_parity(v_pierce, f_pair, selfint_lib_path, check_patch=False, label="pierce")
    rp1 = _assert_parity(v_pierce, f_pair, selfint_lib_path, check_patch=True, label="pierce")
    assert (rp0.n_hits, rp0.n_coplanar) == (1, 0)
    assert int(rp1.witness_kinds[0]) == _selfint_native.KIND_PROPER

    # 3. Single-point and single-edge transverse touches (must NOT count as hit)
    v_touch = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
         [0.5, 0.5, 0.0], [0.5, 0.5, 1.0], [1.5, 1.5, 1.0]],
        dtype=np.float64,
    )
    rt = _assert_parity(v_touch, f_pair, selfint_lib_path, check_patch=True, label="point_touch")
    assert (rt.n_hits, rt.n_coplanar) == (0, 0)

    # Transverse positive-length segment overlap along edge (shared == 0 -> hit = 1)
    v_eoverlap = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
         [0.2, 0.0, 0.0], [1.2, 0.0, 0.0], [0.5, 0.0, 1.0]],
        dtype=np.float64,
    )
    reo = _assert_parity(v_eoverlap, f_pair, selfint_lib_path, check_patch=True, label="edge_seg_overlap")
    assert (reo.n_hits, reo.n_coplanar) == (1, 0)
    assert int(reo.witness_kinds[0]) == _selfint_native.KIND_PROPER

    # Single-point touch on interior of edge (zero-length intersection -> hit = 0)
    v_etouch = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
         [0.5, 0.0, 0.0], [0.5, -1.0, 1.0], [0.5, 1.0, 1.0]],
        dtype=np.float64,
    )
    ret = _assert_parity(v_etouch, f_pair, selfint_lib_path, check_patch=True, label="edge_point_touch")
    assert (ret.n_hits, ret.n_coplanar) == (0, 0)

    # 4. Coplanar overlapping triangles (shared=0)
    v_cop_ov = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
         [0.3, 0.3, 0.0], [1.8, 0.2, 0.0], [0.2, 1.8, 0.0]],
        dtype=np.float64,
    )
    rc0 = _assert_parity(v_cop_ov, f_pair, selfint_lib_path, check_patch=False, label="cop_ov")
    rc1 = _assert_parity(v_cop_ov, f_pair, selfint_lib_path, check_patch=True, label="cop_ov")
    assert (rc0.n_hits, rc0.n_coplanar) == (0, 1)
    assert (rc1.n_hits, rc1.n_coplanar) == (1, 1)
    assert int(rc1.witness_kinds[0]) == _selfint_native.KIND_COPLANAR_OVERLAP

    # 5. Coplanar disjoint within eps vs outside eps (preserves cop on disjoint AABBs)
    v_cop_sep = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
         [1.0 + 1e-10, 0.0, 0.0], [2.0 + 1e-10, 0.0, 0.0], [1.0 + 1e-10, 1.0, 0.0]],
        dtype=np.float64,
    )
    rcs_in = _assert_parity(v_cop_sep, f_pair, selfint_lib_path, eps=1e-9, check_patch=True, label="cop_sep_in")
    rcs_out = _assert_parity(v_cop_sep, f_pair, selfint_lib_path, eps=0.0, check_patch=True, label="cop_sep_out")
    assert (rcs_in.n_hits, rcs_in.n_coplanar) == (0, 1)
    assert (rcs_out.n_hits, rcs_out.n_coplanar) == (0, 0)

    # 6. Folded shared-edge coplanar triangles (0 deg dihedral fold back!)
    v_fold = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.5, 0.0]],
        dtype=np.float64,
    )
    f_fold = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    rf0 = _assert_parity(v_fold, f_fold, selfint_lib_path, check_patch=False, label="fold_edge")
    rf1 = _assert_parity(v_fold, f_fold, selfint_lib_path, check_patch=True, label="fold_edge")
    assert (rf0.n_hits, rf0.n_coplanar) == (0, 0)
    assert (rf1.n_hits, rf1.n_coplanar) == (1, 1)
    assert int(rf1.witness_kinds[0]) == _selfint_native.KIND_COPLANAR_OVERLAP

    # 7. Duplicate face (shared == 3)
    f_dup = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int64)
    rdup = _assert_parity(v_fold, f_dup, selfint_lib_path, check_patch=True, label="dup_face")
    assert (rdup.n_hits, rdup.n_coplanar) == (1, 1)
    assert int(rdup.witness_kinds[0]) == _selfint_native.KIND_COPLANAR_OVERLAP

    # 8. Flat quad (shared == 2 non-overlapping) and flat fan (shared == 1 non-overlapping)
    v_quad = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    f_quad = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    rq = _assert_parity(v_quad, f_quad, selfint_lib_path, check_patch=True, label="flat_quad")
    assert (rq.n_hits, rq.n_coplanar) == (0, 1)

    v_fan = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 0.0], [-1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    f_fan = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    rfan = _assert_parity(v_fan, f_fan, selfint_lib_path, check_patch=True, label="flat_fan")
    assert (rfan.n_hits, rfan.n_coplanar) == (0, 1)

    # 9. Shared-vertex folded overlap AND shared-vertex transverse piercing
    v_vfold = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
         [1.5, 0.2, 0.0], [0.2, 1.5, 0.0]],
        dtype=np.float64,
    )
    f_vfold = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    rvf = _assert_parity(v_vfold, f_vfold, selfint_lib_path, check_patch=True, label="fold_vert")
    assert (rvf.n_hits, rvf.n_coplanar) == (1, 1)
    assert int(rvf.witness_kinds[0]) == _selfint_native.KIND_COPLANAR_OVERLAP

    v_vtrans = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
         [0.5, 0.5, -1.0], [0.5, 0.5, 1.0]],
        dtype=np.float64,
    )
    f_vtrans = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    rvt = _assert_parity(v_vtrans, f_vtrans, selfint_lib_path, check_patch=True, label="vert_trans")
    assert (rvt.n_hits, rvt.n_coplanar) == (1, 0)
    assert int(rvt.witness_kinds[0]) == _selfint_native.KIND_PROPER


def test_parity_near_coplanar_grazing_se3_scales_and_degenerate(selfint_lib_path: Path) -> None:
    rng = np.random.default_rng(20261219)

    # 1. Near-coplanar 1e-9 mm grazing separated parallel sheets (must stay 0 hits!)
    v_graze = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
         [0.2, 0.2, 1e-9], [1.8, 0.2, 1e-9], [0.2, 1.8, 1e-9]],
        dtype=np.float64,
    )
    f_pair = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    rg0 = _assert_parity(v_graze, f_pair, selfint_lib_path, check_patch=False, label="graze_1e-9")
    rg1 = _assert_parity(v_graze, f_pair, selfint_lib_path, check_patch=True, label="graze_1e-9")
    assert (rg0.n_hits, rg0.n_coplanar) == (0, 0)
    assert (rg1.n_hits, rg1.n_coplanar) == (0, 0)

    # 2. Lifted 5e-5 mm shared-edge wedge (must stay 0 hits!)
    v_wedge = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.5, 5e-5]],
        dtype=np.float64,
    )
    f_fold = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    rw = _assert_parity(v_wedge, f_fold, selfint_lib_path, check_patch=True, label="wedge_5e-5")
    assert (rw.n_hits, rw.n_coplanar) == (0, 0)

    # 3. Rotated + 1000mm translated folded shared-edge & double-sheet pairs (near-coplanar <= 4 ulps)
    v_fold = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.5, 0.0]],
        dtype=np.float64,
    )
    v_sheet = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
         [0.3, 0.3, 0.0], [1.8, 0.2, 0.0], [0.2, 1.8, 0.0]],
        dtype=np.float64,
    )
    near_cop_seen = 0
    for idx in range(25):
        rot = _random_rotation_matrix(rng)
        trans = rng.uniform(-1000.0, 1000.0, size=(3,))
        rf = _assert_parity(
            v_fold @ rot.T + trans, f_fold, selfint_lib_path,
            check_patch=True, label=f"rot_fold_{idx}",
        )
        assert rf.n_hits == 1
        if int(rf.witness_kinds[0]) == _selfint_native.KIND_NEAR_COPLANAR_OVERLAP:
            near_cop_seen += 1
        _assert_parity(
            v_sheet @ rot.T + trans, f_pair, selfint_lib_path,
            check_patch=True, label=f"rot_sheet_{idx}",
        )
        _assert_parity(
            v_sheet @ rot.T + trans, f_pair, selfint_lib_path,
            check_patch=False, label=f"rot_sheet_ncp_{idx}",
        )
    assert near_cop_seen > 0, "Expected rotated folds to trigger KIND_NEAR_COPLANAR_OVERLAP"

    # 4. Dental & extreme scale sweep (1e-6 .. 1e4 mm) with SE(3) transforms
    v_box, f_box = _closed_box_mesh((1.0, 1.2, 0.8))
    v_base = np.vstack([v_box, np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])])
    f_base = np.vstack([f_box, np.array([[8, 9, 10]], dtype=np.int64)])
    for scale in (1e-6, 1e-3, 1.0, 100.0, 1e4):
        rot = _random_rotation_matrix(rng)
        shift = np.array([1000.0, -750.0, 500.0], dtype=np.float64) * (1.0 if scale <= 10.0 else scale)
        vt = (v_base * scale) @ rot.T + shift
        _assert_parity(vt, f_base, selfint_lib_path, check_patch=True, label=f"scale_{scale}")
        _assert_parity(vt, f_base, selfint_lib_path, check_patch=False, label=f"scale_{scale}")

    # 5. Degenerate / collinear / collapsed / near-collinear sliver triangles
    tris = [
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 1e-15, 0.0]],
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        [[0.2, 0.2, -1.0], [0.2, 0.2, 1.0], [1.2, 0.2, 0.0]],
        [[0.1, 0.1, 0.0], [1.5, 0.1, 0.0], [0.1, 1.5, 0.0]],
    ]
    v_deg = np.asarray(tris, dtype=np.float64).reshape(-1, 3)
    f_deg = np.arange(v_deg.shape[0], dtype=np.int64).reshape(-1, 3)
    _assert_parity(v_deg, f_deg, selfint_lib_path, check_patch=True, label="degenerate")
    _assert_parity(v_deg, f_deg, selfint_lib_path, check_patch=False, label="degenerate")

    # Shared-edge collinear triangle paired with non-degenerate triangle
    v_sc = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    f_sc = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    rsc = _assert_parity(v_sc, f_sc, selfint_lib_path, check_patch=True, label="shared_collinear")
    assert (rsc.n_hits, rsc.n_coplanar) == (0, 0)

    # 6. Exact Stage-C / Stage-D dyadic BigInt cancellation & tie-break probes
    # Shifted 1e8 plane with 1e-7 tilt and 1-ulp offset
    base_shift = np.array([1e8, -1e8, 1e8], dtype=np.float64)
    v_cancel = base_shift + np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
         [0.2, 0.2, 0.0], [0.8, 0.2, 0.0], [0.2, 0.8, 0.0]],
        dtype=np.float64,
    )
    _assert_parity(v_cancel, f_pair, selfint_lib_path, check_patch=True, label="cancel_1e8")

    # Exact normal component tie (|nx| == |ny| == |nz|)
    v_tie = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0],
         [0.2, 0.2, -0.4], [0.8, 0.1, -0.9], [0.1, 0.8, -0.9]],
        dtype=np.float64,
    )
    _assert_parity(v_tie, f_pair, selfint_lib_path, check_patch=True, label="normal_tie")

    # Extreme scales outside double-double product gates (1e-100, 1e100, -1e307..+1e307)
    for sc in (1e-100, 1e100):
        v_ex = np.array(
            [[0.0, 0.0, 0.0], [2.0 * sc, 0.0, 0.0], [0.0, 2.0 * sc, 0.0],
             [0.4 * sc, 0.4 * sc, -sc], [0.4 * sc, 0.4 * sc, sc], [1.4 * sc, 0.4 * sc, 0.0]],
            dtype=np.float64,
        )
        rex = _assert_parity(v_ex, f_pair, selfint_lib_path, eps=0.0, check_patch=True, label=f"ext_{sc}")
        assert (rex.n_hits, rex.n_coplanar) == (1, 0)

    v_opp = np.array(
        [[-1e307, 0.0, 0.0], [1e307, 0.0, 0.0], [0.0, 1e307, 0.0],
         [0.0, 0.5e307, -1e306], [0.0, 0.5e307, 1e306], [1e306, 0.5e307, 0.0]],
        dtype=np.float64,
    )
    ropp = _assert_parity(v_opp, f_pair, selfint_lib_path, eps=0.0, check_patch=True, label="opp_1e307")
    assert (ropp.n_hits, ropp.n_coplanar) == (1, 0)

    # Explicit Stage-D BigInt cases: coord > 2^400 and exponent spread > 9 (bypasses Stage B & C)
    s_big = float(2.0 ** 410)
    v_sbig = np.array(
        [[0.0, 0.0, 0.0], [s_big, 0.0, 0.0], [0.0, s_big, 0.0],
         [0.25 * s_big, 0.25 * s_big, -s_big], [0.25 * s_big, 0.25 * s_big, s_big],
         [0.75 * s_big, 0.25 * s_big, 0.0]],
        dtype=np.float64,
    )
    rsb = _assert_parity(v_sbig, f_pair, selfint_lib_path, eps=0.0, check_patch=True, label="stage_d_2p410")
    assert (rsb.n_hits, rsb.n_coplanar) == (1, 0)

    # Mixed exponent spread > 9 on a near-coplanar pair (forces Stage D exact_coplanar_overlap_pair)
    v_spread = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1e-12, 0.0],
         [0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [1.0, 2e-12, 0.0]],
        dtype=np.float64,
    )
    _assert_parity(v_spread, f_pair, selfint_lib_path, eps=0.0, check_patch=True, label="stage_d_spread_cop")

    # Near-coplanar folded pair shifted to 2^405 with edges > ulp(2^405) (forces Stage D exact_tip_near_plane)
    s_near = float(2.0 ** 405)
    e_big = float(2.0 ** 360)
    v_near_big = np.array(
        [[s_near, s_near, s_near], [s_near + 2.0 * e_big, s_near, s_near], [s_near, s_near + 2.0 * e_big, s_near],
         [s_near + 0.5 * e_big, s_near + 0.5 * e_big, s_near]],
        dtype=np.float64,
    )
    rnb = _assert_parity(v_near_big, f_fold, selfint_lib_path, eps=0.0, check_patch=True, label="stage_d_near_big")
    assert (rnb.n_hits, rnb.n_coplanar) == (1, 1)

    # P0-1 regression: disjoint unpadded AABBs with 1..4 ulp separation along x, y, z and eps > 0
    eps64 = float(np.finfo(np.float64).eps)
    for axis in range(3):
        for k_ulp in (1, 2, 3, 4, 5):
            base = np.array(
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
                 [0.2, 0.2, 0.0], [1.8, 0.2, 0.0], [0.2, 1.8, 0.0]],
                dtype=np.float64,
            )
            p = np.roll(base, axis + 1, axis=1)
            p[:, axis] = 1.0
            p[3:, axis] = 1.0 + k_ulp * eps64
            r_def = _assert_parity(
                p, f_pair, selfint_lib_path, eps=None, check_patch=True,
                label=f"disjoint_aabb_ax{axis}_u{k_ulp}_def",
            )
            r_zero = _assert_parity(
                p, f_pair, selfint_lib_path, eps=0.0, check_patch=True,
                label=f"disjoint_aabb_ax{axis}_u{k_ulp}_0",
            )
            _assert_parity(
                p, f_pair, selfint_lib_path, eps=None, check_patch=False,
                label=f"disjoint_aabb_ax{axis}_u{k_ulp}_ncp",
            )
            assert (r_def.n_hits, r_def.n_coplanar) == (1, 0)
            assert int(r_def.witness_kinds[0]) == _selfint_native.KIND_NEAR_COPLANAR_OVERLAP
            assert (r_zero.n_hits, r_zero.n_coplanar) == (0, 0)

    # Disjoint in both 3D AABB and 2D projection (must stay 0 hits even within 1 ulp)
    v_disj_xy = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0],
         [2.0, 0.0, 1.0 + eps64], [3.0, 0.0, 1.0 + eps64], [2.0, 1.0, 1.0 + eps64]],
        dtype=np.float64,
    )
    r_dxy = _assert_parity(v_disj_xy, f_pair, selfint_lib_path, eps=10.0, check_patch=True, label="disjoint_xy_u1")
    assert (r_dxy.n_hits, r_dxy.n_coplanar) == (0, 0)

    # P0-2 regression: canonical ascending face_id order for near-coplanar drop-axis mismatch
    v_ord = np.array(
        [[-4.440892098500626e-22, -9.999999999999997e-07, -1.999999999999999e-06],
         [-2.0000000000000003e-06, 2.0000000000000008e-06, 1.999999999999999e-06],
         [-1.9999999999999995e-06, 1.000000000000001e-06, 2.0000000000000008e-06],
         [1.1102230246251564e-21, 1.0e-06, -2.0e-06],
         [-1.9999999999999995e-06, 2.0000000000000003e-06, 1.999999999999999e-06]],
        dtype=np.float64,
    )
    f_ord_fwd = np.array([[4, 3, 1], [2, 3, 0]], dtype=np.int64)
    f_ord_rev = np.array([[2, 3, 0], [4, 3, 1]], dtype=np.int64)
    assert _assert_parity(v_ord, f_ord_fwd, selfint_lib_path, eps=0.0, check_patch=True, label="ord_fwd").n_hits == 1
    assert _assert_parity(v_ord, f_ord_rev, selfint_lib_path, eps=0.0, check_patch=True, label="ord_rev").n_hits == 0

    # Repeated vertex IDs inside faces, -0.0, and quantized-grid differential fuzz
    v_rep = np.array(
        [[0.0, 0.0, -0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.5, 1.0]],
        dtype=np.float64,
    )
    f_rep = np.array([[0, 0, 1], [0, 1, 1], [0, 0, 0], [0, 1, 2], [3, 4, 4]], dtype=np.int64)
    _assert_parity(v_rep, f_rep, selfint_lib_path, eps=-0.0, check_patch=True, label="rep_ids_cp1")
    _assert_parity(v_rep, f_rep, selfint_lib_path, eps=0.0, check_patch=False, label="rep_ids_cp0")

    rng_grid = np.random.default_rng(123456)
    for trial in range(40):
        grid_n = int(rng_grid.choice([2, 3, 4]))
        nv = int(rng_grid.integers(5, 20))
        nf = int(rng_grid.integers(6, 35))
        vg = rng_grid.integers(-grid_n, grid_n + 1, size=(nv, 3)).astype(np.float64)
        if trial % 3 == 0:
            vg = vg + rng_grid.integers(-5, 6, size=(nv, 3)).astype(np.float64) * eps64
        if trial % 5 == 0:
            vg = vg * (10.0 ** float(rng_grid.choice([-12, -6, 0, 6, 12, 120, -120])))
        fg = rng_grid.integers(0, nv, size=(nf, 3), dtype=np.int64)
        ev = 0.0 if trial % 2 == 0 else None
        r1 = _assert_parity(vg, fg, selfint_lib_path, eps=ev, check_patch=True, n_threads=1, label=f"grid_{trial}")
        r4 = _assert_parity(vg, fg, selfint_lib_path, eps=ev, check_patch=True, n_threads=4, label=f"grid_{trial}_4t")
        assert np.array_equal(r1.witness_pairs, r4.witness_pairs)
        assert np.array_equal(r1.witness_kinds, r4.witness_kinds)
        _assert_parity(vg, fg, selfint_lib_path, eps=ev, check_patch=False, label=f"grid_{trial}_ncp")


def test_parity_random_soup_and_bitwise_thread_determinism(selfint_lib_path: Path) -> None:
    rng = np.random.default_rng(777)

    # Random overlapping triangle soup (300 faces -> dense intersections)
    n_tris = 300
    v_soup = rng.uniform(-3.0, 3.0, size=(n_tris * 3, 3))
    f_soup = np.arange(n_tris * 3, dtype=np.int64).reshape(n_tris, 3)
    # Include 10 shared-edge folded pairs & 20 coincident-centroid faces
    v_extra = v_soup[:30].copy()
    v_soup = np.vstack([v_soup, v_extra])
    f_extra = np.arange(n_tris * 3, n_tris * 3 + 30, dtype=np.int64).reshape(10, 3)
    f_dup = f_soup[:10].copy()
    f_all = np.vstack([f_soup, f_extra, f_dup])

    r_cp1 = _assert_parity(v_soup, f_all, selfint_lib_path, check_patch=True, label="soup_cp1")
    _assert_parity(v_soup, f_all, selfint_lib_path, check_patch=False, label="soup_cp0")
    assert r_cp1.n_hits > 100

    # Bitwise determinism across thread counts WITH witness truncation (max_witnesses < n_hits)
    trunc_k = 37
    ref_res = _selfint_native.detect_self_intersections(
        v_soup, f_all, check_patch=True, max_witnesses=trunc_k, n_threads=1, lib_path=selfint_lib_path
    )
    assert ref_res.witness_pairs.shape == (trunc_k, 2)
    # Strictly sorted lexicographically
    for idx in range(trunc_k - 1):
        p0 = (int(ref_res.witness_pairs[idx, 0]), int(ref_res.witness_pairs[idx, 1]))
        p1 = (int(ref_res.witness_pairs[idx + 1, 0]), int(ref_res.witness_pairs[idx + 1, 1]))
        assert p0 < p1

    for nt in (2, 4, 8, 0, 100000):
        res_t = _selfint_native.detect_self_intersections(
            v_soup, f_all, check_patch=True, max_witnesses=trunc_k, n_threads=nt, lib_path=selfint_lib_path
        )
        assert res_t.n_hits == ref_res.n_hits
        assert res_t.n_coplanar == ref_res.n_coplanar
        assert np.array_equal(res_t.witness_pairs.view(np.uint64), ref_res.witness_pairs.view(np.uint64))
        assert np.array_equal(res_t.witness_kinds.view(np.uint32), ref_res.witness_kinds.view(np.uint32))

    # Coincident identical-centroid stress (60 identical faces > kLeafSize=4)
    v_c = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    f_c = np.tile([[0, 1, 2]], (60, 1)).astype(np.int64)
    rc = _assert_parity(v_c, f_c, selfint_lib_path, check_patch=True, n_threads=4, label="coincident_60")
    assert rc.n_hits == 60 * 59 // 2
    assert rc.n_coplanar == 60 * 59 // 2


def test_adversarial_fail_closed_and_symlinks(
    selfint_lib_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v, f = _closed_box_mesh()

    # Missing library & symlink rejection
    missing = tmp_path / "does_not_exist.dylib"
    assert not _selfint_native.selfint_available(lib_path=missing)
    with pytest.raises(_selfint_native.SelfIntUnavailableError):
        _selfint_native.load_selfint_library(lib_path=missing)
    assert _selfint_native.selfint_available(lib_path=selfint_lib_path)

    link = tmp_path / "symlink_selfint.dylib"
    link.symlink_to(selfint_lib_path)
    dangling = tmp_path / "dangling_selfint.dylib"
    dangling.symlink_to(tmp_path / "missing_target.dylib")

    for target in (link, dangling):
        assert not _selfint_native.selfint_available(lib_path=target)
        with pytest.raises(_selfint_native.SelfIntUnavailableError, match="symlink"):
            _selfint_native.load_selfint_library(lib_path=target)

    monkeypatch.setenv("IVN_SELFINT_LIB", str(link))
    with pytest.raises(_selfint_native.SelfIntUnavailableError, match="symlink"):
        _selfint_native.load_selfint_library()

    monkeypatch.setenv("IVN_SELFINT_LIB", str(selfint_lib_path))
    assert _selfint_native.load_selfint_library() is not None

    build_mod = _load_build_module()
    with pytest.raises(build_mod.SelfIntBuildError, match="symlink"):
        build_mod.build_selfint(out_path=link)
    sym_src = tmp_path / "sym_selfint.cpp"
    sym_src.symlink_to(SELFINT_SOURCE)
    with pytest.raises(build_mod.SelfIntBuildError, match="symlink"):
        build_mod.build_selfint(out_dir=tmp_path / "out_ok", source=sym_src)
    real_out_dir = tmp_path / "real_out_dir"
    real_out_dir.mkdir()
    sym_out_dir = tmp_path / "sym_out_dir"
    sym_out_dir.symlink_to(real_out_dir)
    with pytest.raises(build_mod.SelfIntBuildError, match="symlink"):
        build_mod.build_selfint(out_dir=sym_out_dir)
    with pytest.raises(build_mod.SelfIntBuildError):
        build_mod.build_selfint(out_path=real_out_dir)
    for bad_build_path in ("", "   ", f"{tmp_path}\x00evil"):
        with pytest.raises(build_mod.SelfIntBuildError):
            build_mod.build_selfint(out_path=bad_build_path)
        with pytest.raises(build_mod.SelfIntBuildError):
            build_mod.build_selfint(out_dir=bad_build_path)
        with pytest.raises(build_mod.SelfIntBuildError):
            build_mod.build_selfint(source=bad_build_path)

    # Non-regular library path (directory) and Windows reparse attribute check
    assert not _selfint_native.selfint_available(lib_path=real_out_dir)
    with pytest.raises(_selfint_native.SelfIntUnavailableError):
        _selfint_native.load_selfint_library(lib_path=real_out_dir)
    fake_stat = mock.MagicMock(st_mode=0o100644, st_file_attributes=0x0400)
    with mock.patch.object(_selfint_native.sys, "platform", "win32"):
        assert _selfint_native._is_symlink_or_reparse(fake_stat) is True

    # Empty/whitespace/NUL/non-pathlib inputs (explicit & env)
    for bad_path in ("", "   ", f"{selfint_lib_path}\x00evil", 123):
        with pytest.raises(_selfint_native.SelfIntUnavailableError):
            _selfint_native.load_selfint_library(lib_path=bad_path)
    monkeypatch.setenv("IVN_SELFINT_LIB", "   ")
    with pytest.raises(_selfint_native.SelfIntUnavailableError):
        _selfint_native.load_selfint_library()
    monkeypatch.setenv("IVN_SELFINT_LIB", str(dangling))
    with pytest.raises(_selfint_native.SelfIntUnavailableError, match="symlink"):
        _selfint_native.load_selfint_library()

    # Invalid Python arguments
    for bad in (np.nan, np.inf, -np.inf):
        vb = v.copy()
        vb[0, 0] = bad
        with pytest.raises(ValueError):
            _selfint_native.detect_self_intersections(vb, f, lib_path=selfint_lib_path)
        with pytest.raises(ValueError):
            _selfint_native.detect_self_intersections(v, f, eps=bad, lib_path=selfint_lib_path)

    for bad_eps in (-1e-9, True, "0.0", 10**400):
        with pytest.raises(ValueError):
            _selfint_native.detect_self_intersections(v, f, eps=bad_eps, lib_path=selfint_lib_path)
    for bad_cp in (1, 0, "true", None):
        with pytest.raises(ValueError):
            _selfint_native.detect_self_intersections(v, f, check_patch=bad_cp, lib_path=selfint_lib_path)
    for bad_int in (-1, True, 1.5):
        with pytest.raises(ValueError):
            _selfint_native.detect_self_intersections(v, f, n_threads=bad_int, lib_path=selfint_lib_path)
        with pytest.raises(ValueError):
            _selfint_native.detect_self_intersections(v, f, max_witnesses=bad_int, lib_path=selfint_lib_path)

    for bad_f in (
        np.array([[-1, 0, 1]], dtype=np.int64),
        np.array([[0, 1, len(v)]], dtype=np.int64),
        np.array([[0, 1, (1 << 63)]], dtype=np.uint64),
        np.array([[0.0, 1.0, 2.0]], dtype=np.float64),
        np.array([[True, False, True]], dtype=bool),
        np.array([[0, 1]], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            _selfint_native.detect_self_intersections(v, bad_f, lib_path=selfint_lib_path)

    with pytest.raises(ValueError):
        _selfint_native.detect_self_intersections(np.empty((0, 3)), f, lib_path=selfint_lib_path)
    with pytest.raises(ValueError):
        _selfint_native.detect_self_intersections(v[:, :2], f, lib_path=selfint_lib_path)

    # Empty faces, single face, max_witnesses=0, non-contiguous/unaligned arrays
    r_empty = _selfint_native.detect_self_intersections(
        v, np.empty((0, 3), dtype=np.int64), lib_path=selfint_lib_path
    )
    assert r_empty.n_hits == 0 and r_empty.n_coplanar == 0 and r_empty.witness_pairs.shape == (0, 2)

    r_one = _selfint_native.detect_self_intersections(v, f[:1], lib_path=selfint_lib_path)
    assert r_one.n_hits == 0 and r_one.n_coplanar == 0

    def _unaligned(arr: np.ndarray) -> np.ndarray:
        raw = np.zeros(arr.nbytes + 1, dtype=np.uint8)
        view = np.frombuffer(raw[1:], dtype=arr.dtype).reshape(arr.shape)
        view[...] = arr
        assert not view.flags.aligned and view.flags.c_contiguous
        return view

    r_un = _selfint_native.detect_self_intersections(
        _unaligned(v), _unaligned(f), max_witnesses=0, lib_path=selfint_lib_path
    )
    assert r_un.n_hits == 0 and r_un.n_coplanar == 6 and r_un.witness_pairs.shape == (0, 2)

    r_fort = _selfint_native.detect_self_intersections(
        np.asfortranarray(v, dtype=np.float32),
        np.asfortranarray(f, dtype=np.int32),
        check_patch=True,
        lib_path=selfint_lib_path,
    )
    assert r_fort.n_hits == 0 and r_fort.n_coplanar == 6

    # Byte-swapped & read-only arrays
    v_be = v.astype(">f8").copy()
    f_be = f.astype(">i8").copy()
    v_be.setflags(write=False)
    f_be.setflags(write=False)
    r_be = _selfint_native.detect_self_intersections(
        v_be, f_be, eps=-0.0, check_patch=True, lib_path=selfint_lib_path
    )
    assert r_be.n_hits == 0 and r_be.n_coplanar == 6

    # Fail-closed guard if native library returns impossible counts
    def _bad_native(_v, _nv, _f, _nf, _e, _cp, _mw, p_nh, p_nc, _wp, _wk, p_nw, _nt):
        p_nh._obj.value = 1
        p_nc._obj.value = 0
        p_nw._obj.value = 99
        return 0

    fake_lib = mock.MagicMock()
    fake_lib.ivn_selfint_detect.side_effect = _bad_native
    with mock.patch.object(_selfint_native, "load_selfint_library", return_value=fake_lib):
        with pytest.raises(RuntimeError, match="invalid counts"):
            _selfint_native.detect_self_intersections(v, f, max_witnesses=4, lib_path=selfint_lib_path)

    # Direct C ABI fail-closed checks (bypassing Python validation)
    lib = _selfint_native.load_selfint_library(lib_path=selfint_lib_path)
    fn = lib.ivn_selfint_detect
    dbl_ptr = ctypes.POINTER(ctypes.c_double)
    i64_ptr = ctypes.POINTER(ctypes.c_int64)
    nh = ctypes.c_int64(-99)
    nc = ctypes.c_int64(-99)
    nw = ctypes.c_int64(-99)
    assert fn(None, len(v), f.ctypes.data_as(i64_ptr), len(f), 0.0, 1, 0,
              ctypes.byref(nh), ctypes.byref(nc), None, None, ctypes.byref(nw), 1) == 1
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), 0.0, 2, 0,
              ctypes.byref(nh), ctypes.byref(nc), None, None, ctypes.byref(nw), 1) == 2
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f), -1.0, 1, 0,
              ctypes.byref(nh), ctypes.byref(nc), None, None, ctypes.byref(nw), 1) == 3
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), (1 << 30) + 1, 0.0, 1, 0,
              ctypes.byref(nh), ctypes.byref(nc), None, None, ctypes.byref(nw), 1) == 6
    assert fn(v.ctypes.data_as(dbl_ptr), (1 << 63) - 1, f.ctypes.data_as(i64_ptr), len(f), 0.0, 1, 0,
              ctypes.byref(nh), ctypes.byref(nc), None, None, ctypes.byref(nw), 1) == 6
    assert nh.value == -99 and nc.value == -99 and nw.value == -99


def test_real_clinical_meshes_parity_and_benchmark(selfint_lib_path: Path) -> None:
    found_any = False
    for case_name in ("real_upper", "real_lower"):
        npz_path = _find_demo_bundle_npz(case_name)
        if npz_path is None:
            continue
        found_any = True
        data = np.load(str(npz_path))
        v_full = np.ascontiguousarray(data["mesh1_vertices"], dtype=np.float64)
        f_full = np.ascontiguousarray(data["mesh1_faces"], dtype=np.int64)
        v_90k, f_90k = _crop_mesh_to_target_faces(v_full, f_full, target_faces=90_234)

        for cp in (True, False):
            # Reference timing (numpy backend matches exact production path in callers)
            t0 = time.perf_counter()
            n_si_ref, n_cop_ref, hp_ref = self_intersections(
                v_90k, f_90k, check_patch=cp, return_pairs=True, backend="numpy"
            )
            py_ms = (time.perf_counter() - t0) * 1000.0

            # Warmup
            _ = _selfint_native.detect_self_intersections(
                v_90k[:1000], np.empty((0, 3), dtype=np.int64),
                check_patch=cp, lib_path=selfint_lib_path,
            )

            t1 = time.perf_counter()
            r1 = _selfint_native.detect_self_intersections(
                v_90k, f_90k, check_patch=cp, max_witnesses=4096,
                n_threads=1, lib_path=selfint_lib_path,
            )
            c1_ms = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            rmt = _selfint_native.detect_self_intersections(
                v_90k, f_90k, check_patch=cp, max_witnesses=4096,
                n_threads=0, lib_path=selfint_lib_path,
            )
            cmt_ms = (time.perf_counter() - t2) * 1000.0

            ref_sorted = _sort_pairs(hp_ref)
            assert r1.n_hits == n_si_ref and r1.n_coplanar == n_cop_ref
            assert rmt.n_hits == n_si_ref and rmt.n_coplanar == n_cop_ref
            assert np.array_equal(r1.witness_pairs, ref_sorted)
            assert np.array_equal(rmt.witness_pairs, ref_sorted)
            assert np.array_equal(r1.witness_kinds, rmt.witness_kinds)

            print(
                f"\n[S3-PERF-5 BENCH] {case_name} 90k ROI (V={len(v_90k)}, F={len(f_90k)}) check_patch={cp}:\n"
                f"  counts   : n_si={rmt.n_hits}, n_cop={rmt.n_coplanar}\n"
                f"  Python   : {py_ms:7.1f} ms\n"
                f"  C++ 1T   : {c1_ms:7.1f} ms ({py_ms / c1_ms:5.1f}x)\n"
                f"  C++ MT   : {cmt_ms:7.1f} ms ({py_ms / cmt_ms:5.1f}x)"
            )

        # Also run full clinical mesh in native C++ MT and check determinism vs 1T
        t3 = time.perf_counter()
        rf_mt = _selfint_native.detect_self_intersections(
            v_full, f_full, check_patch=True, max_witnesses=256,
            n_threads=0, lib_path=selfint_lib_path,
        )
        full_mt_ms = (time.perf_counter() - t3) * 1000.0
        rf_1t = _selfint_native.detect_self_intersections(
            v_full, f_full, check_patch=True, max_witnesses=256,
            n_threads=1, lib_path=selfint_lib_path,
        )
        assert rf_mt.n_hits == rf_1t.n_hits and rf_mt.n_coplanar == rf_1t.n_coplanar
        assert np.array_equal(rf_mt.witness_pairs.view(np.uint64), rf_1t.witness_pairs.view(np.uint64))
        assert np.array_equal(rf_mt.witness_kinds.view(np.uint32), rf_1t.witness_kinds.view(np.uint32))
        print(
            f"[S3-PERF-5 FULL] {case_name} full (V={len(v_full)}, F={len(f_full)}) check_patch=True: "
            f"n_si={rf_mt.n_hits}, n_cop={rf_mt.n_coplanar}, {full_mt_ms:.1f} ms"
        )

    if not found_any:
        pytest.skip("No real_upper/real_lower demo bundles available on host")
