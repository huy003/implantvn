"""Tests, topology/watertight proofs, ASan+UBSan verification, determinism checks,
and 800K-voxel benchmark for S3-PERF-6: zero-dependency C++17 ctypes watertight
Kuhn Marching Tetrahedra & multi-sleeve CSG voxel engine.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time
from typing import Dict, Tuple
from unittest import mock

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ivn import _guide_vox_native as gv
from ivn.guide import LipSpec, SleevePlacement, SleeveSpec, _signed_distance
from ivn.guide_body import _box_sd, _seat_sd
from ivn.mesh_offset import _has_pinch, _signed_volume_closed, iso_surface
from ivn.mesh_selfint import self_intersections

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPO_ROOT / "native" / "ivn_guide_vox" / "build_guide_vox.py"
SOURCE_CPP = REPO_ROOT / "native" / "ivn_guide_vox" / "ivn_guide_vox.cpp"
WRAPPER_PY = REPO_ROOT / "ivn" / "_guide_vox_native.py"


def _load_build_module():
    spec = importlib.util.spec_from_file_location("ivn_build_guide_vox", str(BUILD_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_cxx_compiler() -> bool:
    if sys.platform == "win32":
        return any(shutil.which(c) is not None for c in ("cl", "cl.exe", "g++", "clang++"))
    return any(shutil.which(c) is not None for c in ("clang++", "g++"))


@pytest.fixture(scope="module")
def vox_lib_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    env_val = os.environ.get("IVN_GUIDE_VOX_LIB", "").strip()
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
    out_dir = tmp_path_factory.mktemp("ivn_guide_vox_native")
    lib_path = build_mod.build_guide_vox(out_dir=out_dir, arch="native")
    assert lib_path.is_file() and lib_path.stat().st_size > 0
    return lib_path


def _topology_report(verts: np.ndarray, faces: np.ndarray, s_min: float) -> Dict[str, object]:
    """Verify closed 2-manifold topology, Euler characteristic, pinch-free, and non-degeneracy."""
    nv = int(verts.shape[0])
    nf = int(faces.shape[0])
    assert nf > 0 and nv > 0
    assert np.all(np.isfinite(verts))
    assert int(faces.min()) >= 0 and int(faces.max()) < nv

    # Distinct vertex indices per triangle
    distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    assert bool(np.all(distinct)), "triangle with repeated vertex index"

    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n_degen = int(np.count_nonzero(area2 <= 1e-12 * s_min * s_min))

    # Directed & undirected edges
    dir_edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    d_key = dir_edges[:, 0].astype(np.int64) * nv + dir_edges[:, 1].astype(np.int64)
    _, d_counts = np.unique(d_key, return_counts=True)
    dup_directed = int(np.count_nonzero(d_counts > 1))

    lo = np.minimum(dir_edges[:, 0], dir_edges[:, 1]).astype(np.int64)
    hi = np.maximum(dir_edges[:, 0], dir_edges[:, 1]).astype(np.int64)
    u_key = lo * nv + hi
    _, u_counts = np.unique(u_key, return_counts=True)
    n_boundary = int(np.count_nonzero(u_counts == 1))
    n_nonmanifold = int(np.count_nonzero(u_counts > 2))

    # Connected components & Euler per component
    g = coo_matrix((np.ones(dir_edges.shape[0], dtype=np.int8), (dir_edges[:, 0], dir_edges[:, 1])), shape=(nv, nv))
    ncomp, lab = connected_components(g, directed=False)
    comp_eulers = []
    for cid in range(ncomp):
        f_mask = lab[faces[:, 0]] == cid
        if not np.any(f_mask):
            continue
        fc = faces[f_mask]
        v_c = int(np.unique(fc).shape[0])
        f_c = int(fc.shape[0])
        e_c_raw = np.concatenate([fc[:, [0, 1]], fc[:, [1, 2]], fc[:, [2, 0]]], axis=0)
        eu_c = np.minimum(e_c_raw[:, 0], e_c_raw[:, 1]).astype(np.int64) * nv + np.maximum(e_c_raw[:, 0], e_c_raw[:, 1]).astype(np.int64)
        e_c = int(np.unique(eu_c).shape[0])
        comp_eulers.append(v_c - e_c + f_c)

    used_v = int(np.unique(faces).shape[0])
    n_edges = int(u_counts.shape[0])
    euler = used_v - n_edges + nf
    pinch = bool(_has_pinch(faces, nv))
    vol = float(_signed_volume_closed(verts, faces))

    return {
        "n_vertices": used_v,
        "n_edges": n_edges,
        "n_faces": nf,
        "n_boundary_edges": n_boundary,
        "n_nonmanifold_edges": n_nonmanifold,
        "n_dup_directed_edges": dup_directed,
        "n_degenerate_faces": n_degen,
        "has_pinch": pinch,
        "euler": euler,
        "n_components": len(comp_eulers),
        "component_eulers": comp_eulers,
        "signed_volume": vol,
    }


def _assert_watertight(report: Dict[str, object], expected_euler: int, expected_components: int = 1) -> None:
    assert report["n_boundary_edges"] == 0, report
    assert report["n_nonmanifold_edges"] == 0, report
    assert report["n_dup_directed_edges"] == 0, report
    assert report["n_degenerate_faces"] == 0, report
    assert report["has_pinch"] is False, report
    assert report["n_components"] == expected_components, report
    assert report["euler"] == expected_euler, report
    for chi in report["component_eulers"]:  # type: ignore[union-attr]
        assert chi % 2 == 0 and chi <= 2, report
    assert float(report["signed_volume"]) > 0.0, report


def _make_grid_axes(origin: Tuple[float, float, float], spacing: Tuple[float, float, float], shape: Tuple[int, int, int]):
    xs = origin[0] + np.arange(shape[0], dtype=np.float64) * spacing[0]
    ys = origin[1] + np.arange(shape[1], dtype=np.float64) * spacing[1]
    zs = origin[2] + np.arange(shape[2], dtype=np.float64) * spacing[2]
    return np.meshgrid(xs, ys, zs, indexing="ij")


def _rotation_matrix(axis: Tuple[float, float, float], angle_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    ux, uy, uz = u
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3) * c + s * k + (1.0 - c) * np.outer(u, u)


def _python_reference_csg(
    shell_sdf: np.ndarray,
    origin: Tuple[float, float, float],
    spacing: Tuple[float, float, float],
    sleeves,
    windows,
) -> np.ndarray:
    X, Y, Z = _make_grid_axes(origin, spacing, shell_sdf.shape)
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    f_shell = shell_sdf.astype(np.float64).ravel()
    f_tube = np.full(pts.shape[0], np.inf, dtype=np.float64)
    f_hard = np.full(pts.shape[0], -np.inf, dtype=np.float64)

    for sp in sleeves:
        ax = np.asarray(sp.coronal_axis, dtype=np.float64)
        ax = ax / np.linalg.norm(ax)
        bc = np.asarray(sp.bottom_center, dtype=np.float64)
        lip = LipSpec(2.0 * sp.lip_radius, sp.lip_height) if sp.lip_radius > 0.0 else None
        spec = SleeveSpec(
            inner_diameter_mm=max(2.0 * sp.bore_radius, 0.1 * sp.outer_radius),
            outer_diameter_mm=2.0 * sp.outer_radius,
            height_mm=sp.height,
            offset_mm=0.0,
            lip=lip,
        )
        # SleevePlacement.axis_lps is -coronal_axis.
        placement = SleevePlacement(
            sleeve=spec,
            axis_lps=tuple((-ax).tolist()),
            platform_lps=tuple(bc.tolist()),
            bottom_center_lps=tuple(bc.tolist()),
            top_center_lps=tuple((bc + sp.height * ax).tolist()),
            reference_point_lps=tuple((bc + (sp.height + sp.lip_height) * ax).tolist()),
        )
        f_tube = np.minimum(f_tube, _signed_distance(pts, placement))
        w = pts - bc
        t = w @ ax
        rho = np.linalg.norm(w - t[:, None] * ax, axis=1)
        if sp.bore_radius > 0.0:
            f_hard = np.maximum(f_hard, sp.bore_radius - rho)
        if sp.seat_radius > 0.0:
            sd_seat = _seat_sd(rho, t, sp.seat_radius, sp.seat_shoulder, sp.seat_opening_side)
            f_hard = np.maximum(f_hard, -sd_seat)

    f_out = np.minimum(f_shell, f_tube)
    for wp in windows:
        c = np.asarray(wp.center, dtype=np.float64)
        r = pts - c
        ez = np.asarray(wp.axis_z, dtype=np.float64)
        ez /= np.linalg.norm(ez)
        if wp.kind == "cuboid":
            ex = np.asarray(wp.axis_x, dtype=np.float64)
            ex /= np.linalg.norm(ex)
            ey = np.asarray(wp.axis_y, dtype=np.float64)
            ey /= np.linalg.norm(ey)
            rot = np.stack([ex, ey, ez], axis=1)
            q = r @ rot
            sd_w = _box_sd(q, np.asarray(wp.half_extents, dtype=np.float64))
        else:
            t = r @ ez
            rho = np.linalg.norm(r - t[:, None] * ez, axis=1)
            dr = rho - wp.half_extents[0]
            dz = np.abs(t) - wp.half_extents[1]
            sd_w = np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0)) + np.minimum(np.maximum(dr, dz), 0.0)
        f_out = np.maximum(f_out, -sd_w)
    f_out = np.maximum(f_out, f_hard)
    return f_out.reshape(shell_sdf.shape).astype(shell_sdf.dtype)


# ---------------------------------------------------------------------------- AST & build checks


def test_python39_ast_and_zero_heavy_deps():
    for path in (WRAPPER_PY, BUILD_SCRIPT):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in ("PyQt5", "qt", "vtk", "vtkmodules", "slicer", "scipy", "trimesh"), top
            if isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in ("PyQt5", "qt", "vtk", "vtkmodules", "slicer", "scipy", "trimesh"), top


def test_builder_cli_default_tmpdir_and_symlink_rejection(tmp_path: Path):
    if not _has_cxx_compiler():
        pytest.skip("No C++17 compiler available on host")
    build_mod = _load_build_module()

    # CLI builds into --out-dir cleanly
    out_dir = tmp_path / "cli_out"
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, str(BUILD_SCRIPT), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    built = Path(proc.stdout.strip())
    assert built.is_file() and built.parent == out_dir.resolve()

    # Refuse symlink output target
    if sys.platform != "win32":
        real_dst = tmp_path / "real_target.dylib"
        real_dst.write_bytes(b"placeholder")
        link_dst = tmp_path / "link_target.dylib"
        link_dst.symlink_to(real_dst)
        with pytest.raises(build_mod.GuideVoxBuildError, match="symlink"):
            build_mod.build_guide_vox(out_path=link_dst)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS lipo universal check")
def test_builder_macos_universal(tmp_path: Path):
    if shutil.which("lipo") is None or shutil.which("clang++") is None:
        pytest.skip("clang++/lipo unavailable")
    build_mod = _load_build_module()
    out = build_mod.build_guide_vox(out_dir=tmp_path / "uni", arch="universal")
    assert out.is_file()
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        ["lipo", "-archs", str(out)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    archs = set(proc.stdout.split())
    assert {"arm64", "x86_64"}.issubset(archs)


# ---------------------------------------------------------------------------- Standalone ASan + UBSan driver


def test_asan_ubsan_clean_driver(tmp_path: Path):
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None or sys.platform == "win32":
        pytest.skip("clang++/g++ ASan+UBSan check requires POSIX host")

    driver = tmp_path / "asan_driver.cpp"
    driver.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {
struct IvnSleeveSpec {
    double bottom_center[3];
    double coronal_axis[3];
    double outer_radius;
    double height;
    double lip_radius;
    double lip_height;
    double bore_radius;
    double seat_radius;
    double seat_shoulder;
    int32_t seat_opening_side;
    int32_t reserved;
};
struct IvnWindowSpec {
    double center[3];
    double axis_x[3];
    double axis_y[3];
    double axis_z[3];
    double half_extents[3];
    int32_t kind;
    int32_t reserved;
};
int32_t ivn_vox_sleeve_struct_size(void);
int32_t ivn_vox_window_struct_size(void);
int32_t ivn_vox_marching_tets(
    const void* sdf, int32_t dtype, int64_t nx, int64_t ny, int64_t nz,
    const double* origin_mm, const double* spacing_mm, double iso_level, int32_t pad_boundary,
    double* out_vertices, int64_t max_vertices, int64_t* out_n_vertices,
    int64_t* out_faces, int64_t max_faces, int64_t* out_n_faces);
int32_t ivn_vox_mt_extract(
    const void* sdf, int32_t dtype, int64_t nx, int64_t ny, int64_t nz,
    const double* origin_mm, const double* spacing_mm, double iso_level, int32_t pad_boundary,
    void** out_handle, int64_t* out_n_vertices, int64_t* out_n_faces);
int32_t ivn_vox_mesh_copy(
    const void* handle, double* out_vertices, int64_t max_vertices,
    int64_t* out_faces, int64_t max_faces);
void ivn_vox_mesh_free(void* handle);
int32_t ivn_vox_eval_sleeve_csg(
    void* sdf, int32_t dtype, int64_t nx, int64_t ny, int64_t nz,
    const double* origin_mm, const double* spacing_mm,
    const IvnSleeveSpec* sleeves, int64_t n_sleeves,
    const IvnWindowSpec* windows, int64_t n_windows, int32_t n_threads);
}

int main() {
    assert(ivn_vox_sleeve_struct_size() == 112);
    assert(ivn_vox_window_struct_size() == 128);
    ivn_vox_mesh_free(nullptr);

    const int64_t nx = 24, ny = 24, nz = 24;
    const double origin[3] = {-6.0, -6.0, -6.0};
    const double spacing[3] = {0.5, 0.5, 0.5};
    std::vector<float> f32(static_cast<size_t>(nx * ny * nz), 10.0f);
    std::vector<double> f64(static_cast<size_t>(nx * ny * nz), 10.0);

    IvnSleeveSpec sleeves[2] = {};
    sleeves[0].bottom_center[0] = 0.0; sleeves[0].bottom_center[1] = 0.0; sleeves[0].bottom_center[2] = -3.0;
    sleeves[0].coronal_axis[2] = 1.0;
    sleeves[0].outer_radius = 3.2; sleeves[0].height = 4.0;
    sleeves[0].lip_radius = 4.0; sleeves[0].lip_height = 1.0;
    sleeves[0].bore_radius = 1.5; sleeves[0].seat_radius = 2.2;
    sleeves[0].seat_shoulder = 2.5; sleeves[0].seat_opening_side = 0;

    sleeves[1].bottom_center[0] = 2.0; sleeves[1].bottom_center[1] = 1.0; sleeves[1].bottom_center[2] = -2.0;
    sleeves[1].coronal_axis[0] = 0.6; sleeves[1].coronal_axis[2] = 0.8;
    sleeves[1].outer_radius = 2.0; sleeves[1].height = 3.0;
    sleeves[1].bore_radius = 0.8; sleeves[1].seat_radius = 1.2;
    sleeves[1].seat_shoulder = 1.5; sleeves[1].seat_opening_side = 1;

    IvnWindowSpec windows[2] = {};
    windows[0].center[0] = 0.0; windows[0].center[1] = 2.6; windows[0].center[2] = -1.0;
    windows[0].axis_x[0] = 1.0; windows[0].axis_y[1] = 1.0; windows[0].axis_z[2] = 1.0;
    windows[0].half_extents[0] = 1.0; windows[0].half_extents[1] = 1.5; windows[0].half_extents[2] = 0.8;
    windows[0].kind = 0;
    windows[1].center[0] = -2.5; windows[1].center[1] = 0.0; windows[1].center[2] = 0.0;
    windows[1].axis_z[0] = 1.0;
    windows[1].half_extents[0] = 1.0; windows[1].half_extents[1] = 2.0; windows[1].half_extents[2] = 0.0;
    windows[1].kind = 1;

    for (int32_t nt : {1, 2, 4, 8}) {
        std::fill(f32.begin(), f32.end(), 10.0f);
        assert(ivn_vox_eval_sleeve_csg(f32.data(), 0, nx, ny, nz, origin, spacing, sleeves, 2, windows, 2, nt) == 0);
        std::fill(f64.begin(), f64.end(), 10.0);
        assert(ivn_vox_eval_sleeve_csg(f64.data(), 1, nx, ny, nz, origin, spacing, sleeves, 2, windows, 2, nt) == 0);
    }

    // Extract via handle ABI and two-pass ABI
    void* h = nullptr;
    int64_t nv = 0, nf = 0;
    assert(ivn_vox_mt_extract(f32.data(), 0, nx, ny, nz, origin, spacing, 0.0, 1, &h, &nv, &nf) == 0);
    assert(h != nullptr && nv > 0 && nf > 0);
    std::vector<double> verts(static_cast<size_t>(nv) * 3);
    std::vector<int64_t> faces(static_cast<size_t>(nf) * 3);
    assert(ivn_vox_mesh_copy(h, verts.data(), nv - 1, faces.data(), nf) == 6);
    assert(ivn_vox_mesh_copy(h, verts.data(), nv, faces.data(), nf) == 0);
    ivn_vox_mesh_free(h);

    int64_t nv2 = 0, nf2 = 0;
    assert(ivn_vox_marching_tets(f64.data(), 1, nx, ny, nz, origin, spacing, 0.0, 0, nullptr, 0, &nv2, nullptr, 0, &nf2) == 0);
    assert(nv2 > 0 && nf2 > 0);
    assert(ivn_vox_marching_tets(f64.data(), 1, nx, ny, nz, origin, spacing, 0.0, 0, verts.data(), nv2 - 1, &nv2, faces.data(), nf2, &nf2) == 6);

    // Boundary touch error code 8 and padding success on 1x1x1
    float one = -1.0f;
    assert(ivn_vox_marching_tets(&one, 0, 1, 1, 1, origin, spacing, 0.0, 0, nullptr, 0, &nv2, nullptr, 0, &nf2) == 2);
    assert(ivn_vox_mt_extract(&one, 0, 1, 1, 1, origin, spacing, 0.0, 1, &h, &nv2, &nf2) == 0);
    assert(nv2 > 0 && nf2 > 0 && h != nullptr);
    ivn_vox_mesh_free(h);

    float bnd[8] = {-1, 1, 1, 1, 1, 1, 1, 1};
    assert(ivn_vox_marching_tets(bnd, 0, 2, 2, 2, origin, spacing, 0.0, 0, nullptr, 0, &nv2, nullptr, 0, &nf2) == 8);

    // Extreme scale safe norm fallback (no overflow/UB) + exact projection accuracy
    {
        std::vector<double> big(8, 1e200);
        double big_origin[3] = {1e100, -1e100, 0.0};
        double big_spacing[3] = {1e99, 1e99, 1e99};
        IvnSleeveSpec sbig = sleeves[0];
        sbig.bottom_center[0] = 1e100; sbig.bottom_center[1] = -1e100; sbig.bottom_center[2] = 0.0;
        sbig.outer_radius = 1e99; sbig.height = 1e99; sbig.lip_radius = 0.0; sbig.lip_height = 0.0;
        sbig.bore_radius = 5e98; sbig.seat_radius = 0.0;
        assert(ivn_vox_eval_sleeve_csg(big.data(), 1, 2, 2, 2, big_origin, big_spacing, &sbig, 1, nullptr, 0, 2) == 0);
        for (double val : big) {
            assert(std::isfinite(val));
        }
    }
    for (double sc : {1e200, 1e-200}) {
        const double o_sc[3] = {0.0, 0.0, 0.0};
        const double s_sc[3] = {sc, sc, sc};
        std::vector<double> g_sc(27, sc * 1e10);
        IvnSleeveSpec sp_sc = {};
        sp_sc.coronal_axis[2] = 1.0;
        sp_sc.outer_radius = sc;
        sp_sc.height = 2.0 * sc;
        assert(ivn_vox_eval_sleeve_csg(g_sc.data(), 1, 3, 3, 3, o_sc, s_sc, &sp_sc, 1, nullptr, 0, 2) == 0);
        assert(std::abs(g_sc[2 * 9 + 0 * 3 + 1] - sc) / sc < 1e-12);
        assert(std::abs(g_sc[0 * 9 + 0 * 3 + 1] + sc) / sc < 1e-12);
    }
    // Grid endpoint overflow rejected fail-closed (code 3)
    {
        std::vector<double> g_ov(8, 1.0);
        const double o_ov[3] = {1e308, 0.0, 0.0};
        const double s_ov[3] = {1e308, 1.0, 1.0};
        assert(ivn_vox_eval_sleeve_csg(g_ov.data(), 1, 2, 2, 2, o_ov, s_ov, sleeves, 1, nullptr, 0, 1) == 3);
    }
    // ABI error-code contract: null origin/spacing -> 1, grid overflow -> 5, shoulder > total_h -> 4
    {
        const int64_t huge = (1LL << 20);
        assert(ivn_vox_marching_tets(f32.data(), 0, nx, ny, nz, nullptr, spacing, 0.0, 0, nullptr, 0, &nv2, nullptr, 0, &nf2) == 1);
        assert(ivn_vox_eval_sleeve_csg(f32.data(), 0, nx, ny, nz, origin, nullptr, nullptr, 0, nullptr, 0, 1) == 1);
        assert(ivn_vox_marching_tets(f32.data(), 0, huge, huge, huge, origin, spacing, 0.0, 0, nullptr, 0, &nv2, nullptr, 0, &nf2) == 5);
        assert(ivn_vox_eval_sleeve_csg(f32.data(), 0, huge, huge, huge, origin, spacing, nullptr, 0, nullptr, 0, 1) == 5);
        IvnSleeveSpec bad_sh = sleeves[0];
        bad_sh.seat_shoulder = bad_sh.height + bad_sh.lip_height + 0.1;
        assert(ivn_vox_eval_sleeve_csg(f32.data(), 0, nx, ny, nz, origin, spacing, &bad_sh, 1, nullptr, 0, 1) == 4);
    }
    // Aliasing origin_mm/spacing_mm inside sdf under multithreading (no TSan race, bitwise match)
    {
        std::vector<double> alias_buf(static_cast<size_t>(16 * 16 * 16), 5.0);
        alias_buf[0] = -2.0; alias_buf[1] = -2.0; alias_buf[2] = -2.0;
        alias_buf[3] = 0.5;  alias_buf[4] = 0.5;  alias_buf[5] = 0.5;
        std::vector<double> alias_ref(alias_buf);
        const double ao[3] = {-2.0, -2.0, -2.0};
        const double as[3] = {0.5, 0.5, 0.5};
        assert(ivn_vox_eval_sleeve_csg(alias_ref.data(), 1, 16, 16, 16, ao, as, sleeves, 1, nullptr, 0, 1) == 0);
        assert(ivn_vox_eval_sleeve_csg(alias_buf.data(), 1, 16, 16, 16, &alias_buf[0], &alias_buf[3], sleeves, 1, nullptr, 0, 8) == 0);
        assert(std::memcmp(alias_buf.data(), alias_ref.data(), alias_buf.size() * sizeof(double)) == 0);
    }

    // NaN fail-closed without mutating sdf
    f32[10] = std::numeric_limits<float>::quiet_NaN();
    float keep0 = f32[0];
    assert(ivn_vox_eval_sleeve_csg(f32.data(), 0, nx, ny, nz, origin, spacing, sleeves, 1, nullptr, 0, 2) == 3);
    assert(f32[0] == keep0);
    assert(ivn_vox_marching_tets(f32.data(), 0, nx, ny, nz, origin, spacing, 0.0, 1, nullptr, 0, &nv2, nullptr, 0, &nf2) == 3);

    // Empty all-positive field
    std::vector<float> pos(27, 5.0f);
    assert(ivn_vox_mt_extract(pos.data(), 0, 3, 3, 3, origin, spacing, 0.0, 0, &h, &nv2, &nf2) == 0);
    assert(h == nullptr && nv2 == 0 && nf2 == 0);

    // Invalid args
    assert(ivn_vox_eval_sleeve_csg(nullptr, 0, 3, 3, 3, origin, spacing, nullptr, 0, nullptr, 0, 1) == 1);
    assert(ivn_vox_eval_sleeve_csg(pos.data(), 99, 3, 3, 3, origin, spacing, nullptr, 0, nullptr, 0, 1) == 2);
    assert(ivn_vox_eval_sleeve_csg(pos.data(), 0, 3, 3, 3, origin, spacing, nullptr, 0, nullptr, 0, -1) == 2);
    return 0;
}
""",
        encoding="utf-8",
    )

    exe = tmp_path / "asan_driver"
    cmd = [
        cxx,
        "-std=c++17",
        "-O1",
        "-g",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all",
        "-fno-omit-frame-pointer",
        "-pthread",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Wconversion",
        "-Wsign-conversion",
        "-Wshadow",
        "-Wdouble-promotion",
        "-Werror",
        str(SOURCE_CPP),
        str(driver),
        "-o",
        str(exe),
    ]
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    comp = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", check=False)
    if comp.returncode != 0:
        raise AssertionError(f"ASan+UBSan compile failed:\n{comp.stderr}")

    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    env["ASAN_OPTIONS"] = "halt_on_error=1:strict_string_checks=1"
    run = subprocess.run([str(exe)], capture_output=True, text=True, encoding="utf-8", env=env, check=False)
    assert run.returncode == 0, f"ASan+UBSan runtime failure:\nstdout={run.stdout}\nstderr={run.stderr}"


# ---------------------------------------------------------------------------- Wrapper loading & fail-closed checks


def test_loader_symlink_and_abi_checks(vox_lib_path: Path, tmp_path: Path):
    assert ctypes.sizeof(gv.CSleeveSpec) == 112
    assert ctypes.sizeof(gv.CWindowSpec) == 128
    assert gv.guide_vox_available(lib_path=vox_lib_path)

    with pytest.raises(gv.GuideVoxUnavailableError):
        gv.load_guide_vox_library(lib_path=tmp_path / "missing.dylib")

    if sys.platform != "win32":
        sym = tmp_path / "sym_guide_vox.dylib"
        sym.symlink_to(vox_lib_path)
        with pytest.raises(gv.GuideVoxUnavailableError, match="symlink"):
            gv.load_guide_vox_library(lib_path=sym)
        with mock.patch.dict(os.environ, {"IVN_GUIDE_VOX_LIB": str(sym)}):
            with pytest.raises(gv.GuideVoxUnavailableError, match="symlink"):
                gv.load_guide_vox_library()
        with mock.patch.dict(os.environ, {"IVN_GUIDE_VOX_LIB": str(tmp_path / "no_such.dylib")}):
            with pytest.raises(gv.GuideVoxUnavailableError, match="not found"):
                gv.load_guide_vox_library()

    # Wrong library (e.g. missing symbols) fails closed
    bad_cpp = tmp_path / "bad.cpp"
    bad_cpp.write_text("extern \"C\" int dummy() { return 1; }\n", encoding="utf-8")
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is not None and sys.platform != "win32":
        bad_lib = tmp_path / gv.default_library_filename()
        flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        proc = subprocess.run(
            [cxx, "-std=c++17", "-fPIC", flag, str(bad_cpp), "-o", str(bad_lib)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            # Rosetta x86_64 PythonSlicer cannot invoke arm64-only libxcrun.dylib;
            # reuse another prebuilt non-guide_vox dylib (e.g. IVN_BVH_LIB) if provided.
            fallback_wrong = os.environ.get("IVN_BVH_LIB", "").strip()
            if (
                sys.platform == "darwin"
                and "libxcrun" in (proc.stderr or "")
                and fallback_wrong
                and Path(fallback_wrong).is_file()
                and not Path(fallback_wrong).is_symlink()
            ):
                bad_lib = Path(fallback_wrong)
            elif sys.platform == "darwin" and "libxcrun" in (proc.stderr or ""):
                bad_lib = None
            else:
                raise subprocess.CalledProcessError(
                    proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr
                )
        if bad_lib is not None:
            with pytest.raises(gv.GuideVoxUnavailableError, match="does not export"):
                gv.load_guide_vox_library(lib_path=bad_lib)
            with mock.patch.dict(os.environ, {"IVN_GUIDE_VOX_LIB": str(bad_lib)}):
                with pytest.raises(gv.GuideVoxUnavailableError, match="does not export"):
                    gv.load_guide_vox_library()


def test_fail_closed_validation(vox_lib_path: Path):
    arr = np.full((6, 6, 6), 2.0, dtype=np.float32)

    # Bad SDF dtype / shape / non-finite
    with pytest.raises(ValueError):
        gv.marching_tets(np.ones((6, 6, 6), dtype=np.int32), (0, 0, 0), (1, 1, 1), lib_path=vox_lib_path)
    with pytest.raises(ValueError):
        gv.marching_tets(np.ones((6, 6), dtype=np.float32), (0, 0, 0), (1, 1, 1), lib_path=vox_lib_path)
    bad = arr.copy()
    bad[2, 2, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        gv.marching_tets(bad, (0, 0, 0), (1, 1, 1), lib_path=vox_lib_path)
    bad[2, 2, 2] = np.inf
    with pytest.raises(ValueError, match="NaN"):
        gv.eval_sleeve_csg(bad, (0, 0, 0), (1, 1, 1), lib_path=vox_lib_path)

    # Bad spacing / iso / pad_boundary / threads
    with pytest.raises(ValueError):
        gv.marching_tets(arr, (0, 0, 0), (1.0, 0.0, 1.0), lib_path=vox_lib_path)
    with pytest.raises(ValueError):
        gv.marching_tets(arr, (0, 0, 0), (1.0, 1.0, 1.0), iso_level=float("nan"), lib_path=vox_lib_path)
    with pytest.raises(ValueError):
        gv.marching_tets(arr, (0, 0, 0), (1.0, 1.0, 1.0), pad_boundary=1, lib_path=vox_lib_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gv.eval_sleeve_csg(arr, (0, 0, 0), (1, 1, 1), n_threads=-1, lib_path=vox_lib_path)
    with pytest.raises(ValueError):
        gv.eval_sleeve_csg(arr, (0, 0, 0), (1, 1, 1), n_threads=True, lib_path=vox_lib_path)  # type: ignore[arg-type]

    # Boundary touch rejected when pad_boundary=False
    bnd = arr.copy()
    bnd[0, 3, 3] = -0.5
    with pytest.raises(ValueError, match="boundary"):
        gv.marching_tets(bnd, (0, 0, 0), (1, 1, 1), pad_boundary=False, lib_path=vox_lib_path)

    # Read-only / non-contiguous rejected when inplace=True
    ro = arr.copy()
    ro.setflags(write=False)
    with pytest.raises(ValueError, match="writeable"):
        gv.eval_sleeve_csg(ro, (0, 0, 0), (1, 1, 1), inplace=True, lib_path=vox_lib_path)
    f_ord = np.asfortranarray(arr)
    with pytest.raises(ValueError, match="C-contiguous"):
        gv.eval_sleeve_csg(f_ord, (0, 0, 0), (1, 1, 1), inplace=True, lib_path=vox_lib_path)

    # Invalid SleeveCSGSpec & WindowCSGSpec
    with pytest.raises(ValueError):
        gv.SleeveCSGSpec((0, 0, 0), (0, 0, 2), 3.0, 4.0)  # non-unit axis
    with pytest.raises(ValueError):
        gv.SleeveCSGSpec((0, 0, 0), (0, 0, 1), 3.0, 4.0, lip_radius=2.5, lip_height=1.0)  # lip <= outer
    with pytest.raises(ValueError):
        gv.SleeveCSGSpec((0, 0, 0), (0, 0, 1), 3.0, 4.0, bore_radius=3.0)  # bore >= outer
    with pytest.raises(ValueError):
        gv.SleeveCSGSpec((0, 0, 0), (0, 0, 1), 3.0, 4.0, bore_radius=1.5, seat_radius=1.2)  # seat <= bore
    with pytest.raises(ValueError, match="seat_shoulder"):
        gv.SleeveCSGSpec((0, 0, 0), (0, 0, 1), 3.0, 4.0, bore_radius=1.0, seat_radius=2.0, seat_shoulder=4.1)  # shoulder > total_h
    with pytest.raises(ValueError):
        gv.WindowCSGSpec((0, 0, 0), (0, 0, 1), (1, 1, 1), axis_x=(1, 0, 0), axis_y=(0.5, 0.5, 0))  # non-ortho
    with pytest.raises(ValueError):
        gv.WindowCSGSpec((0, 0, 0), (0, 0, 1), (1, 1, 1), axis_x=(1, 0, 0), axis_y=(0, -1, 0))  # left-handed
    with pytest.raises(ValueError):
        gv.WindowCSGSpec((0, 0, 0), (0, 0, 1), (1.0, 2.0, 0.5), kind="cylinder")  # non-zero hz

    # Swapped-endian float32 fails closed on inplace=True, converts cleanly on inplace=False
    swapped_dtype = ">f4" if sys.byteorder == "little" else "<f4"
    sw_arr = arr.astype(swapped_dtype)
    with pytest.raises(ValueError, match="native-endian"):
        gv.eval_sleeve_csg(sw_arr, (0, 0, 0), (1, 1, 1), inplace=True, lib_path=vox_lib_path)
    sw_out = gv.eval_sleeve_csg(sw_arr, (0, 0, 0), (1, 1, 1), inplace=False, lib_path=vox_lib_path)
    assert np.array_equal(sw_out, arr)


# ---------------------------------------------------------------------------- Topology & analytical geometry


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_analytic_sphere_watertight_volume_and_parity(vox_lib_path: Path, dtype):
    r = 6.0
    origin = (-8.2, -7.7, -8.5)
    spacing = (0.4, 0.4, 0.4)
    shape = (43, 42, 44)
    X, Y, Z = _make_grid_axes(origin, spacing, shape)
    phi = (np.sqrt(X * X + Y * Y + Z * Z) - r).astype(dtype)

    verts, faces = gv.marching_tets(phi, origin, spacing, lib_path=vox_lib_path)
    rep = _topology_report(verts, faces, min(spacing))
    _assert_watertight(rep, expected_euler=2, expected_components=1)

    v_true = (4.0 / 3.0) * math.pi * r ** 3
    rel_err = abs(float(rep["signed_volume"]) - v_true) / v_true
    assert rel_err < 0.005, f"sphere rel_err={rel_err:.5f}"

    rad_err = float(np.max(np.abs(np.linalg.norm(verts, axis=1) - r)))
    assert rad_err <= math.sqrt(3.0) / 2.0 * max(spacing) + 2e-4 * max(spacing)

    si = self_intersections(verts, faces, backend="numpy")
    py_iso = iso_surface(phi.copy(), spacing[0], origin, method="marching_tets")
    py_si = self_intersections(py_iso.vertices, py_iso.faces, backend="numpy")
    assert si[0] == 0 and py_si[0] == 0, (si, py_si)
    # On axis-symmetric sphere grids, 1 ULP between arm64/x86_64 float64 can shift a single
    # near-coplanar broadphase pair across the 1e-12 coplanar threshold (si[1]), while true
    # self-intersections remain 0 and the off-axis sphere below asserts exact (0, 0).
    assert abs(si[1] - py_si[1]) <= 2, f"C++ si={si} vs Python marching_tets si={py_si}"
    si_patch = self_intersections(verts, faces, backend="numpy", check_patch=True)
    assert si_patch[0] == 0, si_patch

    # Off-axis shifted sphere has zero coplanar candidates too -> exact (0, 0)
    origin_off = (-8.13, -7.77, -8.41)
    Xo, Yo, Zo = _make_grid_axes(origin_off, spacing, shape)
    phi_off = (np.sqrt(Xo * Xo + Yo * Yo + Zo * Zo) - r).astype(dtype)
    vo, fo = gv.marching_tets(phi_off, origin_off, spacing, lib_path=vox_lib_path)
    _assert_watertight(_topology_report(vo, fo, min(spacing)), expected_euler=2)
    assert self_intersections(vo, fo, backend="numpy") == (0, 0)

    # Parity vs Python ivn.mesh_offset.iso_surface(..., method="marching_tets")
    assert py_iso.is_closed and py_iso.euler == rep["euler"]
    py_vol = float(_signed_volume_closed(py_iso.vertices, py_iso.faces))
    assert abs(float(rep["signed_volume"]) - py_vol) / py_vol < 1e-4


def test_analytic_box_anisotropic_and_boundary_padding(vox_lib_path: Path):
    # Rotated & axis-aligned box with anisotropic spacing (fine enough for sharp-edge rounding < 0.5%)
    origin = (-6.0, -5.0, -4.6)
    spacing = (0.2, 0.25, 0.2)
    shape = (61, 41, 47)
    X, Y, Z = _make_grid_axes(origin, spacing, shape)
    half = np.array([3.6, 2.8, 2.2], dtype=np.float64)
    rot = _rotation_matrix((1.0, 2.0, -1.0), 0.45)
    q = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1) @ rot
    phi = _box_sd(q, half).reshape(shape).astype(np.float64)

    verts, faces = gv.marching_tets(phi, origin, spacing, lib_path=vox_lib_path)
    rep = _topology_report(verts, faces, min(spacing))
    _assert_watertight(rep, expected_euler=2)
    v_box = 8.0 * float(np.prod(half))
    rel_err = abs(float(rep["signed_volume"]) - v_box) / v_box
    assert rel_err < 0.005, f"rotated box rel_err={rel_err:.5f}"
    assert self_intersections(verts, faces, backend="numpy", check_patch=True)[0] == 0

    # Box sampled inside its own interior (cuts all 6 faces of the grid): pad_boundary closes it cleanly!
    origin_c = (-4.75, -3.75, -2.75)
    spacing_c = (0.5, 0.5, 0.5)
    shape_c = (20, 16, 12)
    Xc, Yc, Zc = _make_grid_axes(origin_c, spacing_c, shape_c)
    half_c = np.array([5.0, 4.0, 3.0], dtype=np.float64)
    phi_c = _box_sd(np.stack([Xc.ravel(), Yc.ravel(), Zc.ravel()], axis=1), half_c).reshape(shape_c).astype(np.float32)

    with pytest.raises(ValueError, match="boundary"):
        gv.marching_tets(phi_c, origin_c, spacing_c, pad_boundary=False, lib_path=vox_lib_path)
    vc, fc = gv.marching_tets(phi_c, origin_c, spacing_c, pad_boundary=True, lib_path=vox_lib_path)
    rep_c = _topology_report(vc, fc, min(spacing_c))
    _assert_watertight(rep_c, expected_euler=2)
    # Constant exterior pad_val == max_neg_bnd == 0.25 places face interiors exactly at ±half_c;
    # the 8 padded outer corner cubes chamfer slightly (1.46875 mm^3 = 0.306% < 0.5%).
    v_c_true = 8.0 * float(np.prod(half_c))
    assert abs(float(rep_c["signed_volume"]) - v_c_true) / v_c_true < 0.005
    assert self_intersections(vc, fc, backend="numpy", check_patch=True)[0] == 0


def test_analytic_hollow_cylinder_and_torus_genus_1(vox_lib_path: Path):
    # Hollow cylinder via C++ eval_sleeve_csg + marching_tets
    origin = (-6.0, -6.0, -2.0)
    spacing = (0.25, 0.25, 0.25)
    shape = (49, 49, 41)
    shell = np.full(shape, 100.0, dtype=np.float64)
    sleeve = gv.SleeveCSGSpec(
        bottom_center=(0.0, 0.0, 0.0),
        coronal_axis=(0.0, 0.0, 1.0),
        outer_radius=4.0,
        height=6.0,
        bore_radius=2.0,
    )
    fused = gv.eval_sleeve_csg(shell, origin, spacing, [sleeve], n_threads=4, inplace=False, lib_path=vox_lib_path)
    assert np.all(shell == 100.0), "inplace=False must not mutate caller array"

    verts, faces = gv.marching_tets(fused, origin, spacing, lib_path=vox_lib_path)
    rep = _topology_report(verts, faces, min(spacing))
    _assert_watertight(rep, expected_euler=0, expected_components=1)
    v_true = math.pi * (4.0 ** 2 - 2.0 ** 2) * 6.0
    rel_err = abs(float(rep["signed_volume"]) - v_true) / v_true
    assert rel_err < 0.005, f"hollow cylinder rel_err={rel_err:.5f}"
    assert self_intersections(verts, faces, backend="numpy")[0] == 0
    assert self_intersections(verts, faces, backend="numpy", check_patch=True)[0] == 0

    # Torus (genus 1) with non-zero iso_level
    R, r = 5.0, 1.8
    origin_t = (-8.5, -8.5, -3.5)
    spacing_t = (0.35, 0.35, 0.35)
    shape_t = (50, 50, 21)
    Xt, Yt, Zt = _make_grid_axes(origin_t, spacing_t, shape_t)
    q = np.sqrt(Xt * Xt + Yt * Yt) - R
    iso_lvl = 1.25
    phi_t = (np.sqrt(q * q + Zt * Zt) - r + iso_lvl).astype(np.float32)
    vt, ft = gv.marching_tets(phi_t, origin_t, spacing_t, iso_level=iso_lvl, lib_path=vox_lib_path)
    rep_t = _topology_report(vt, ft, min(spacing_t))
    _assert_watertight(rep_t, expected_euler=0, expected_components=1)
    v_torus = 2.0 * (math.pi ** 2) * R * (r ** 2)
    assert abs(float(rep_t["signed_volume"]) - v_torus) / v_torus < 0.01
    assert self_intersections(vt, ft, backend="numpy")[0] == 0
    assert self_intersections(vt, ft, backend="numpy", check_patch=True)[0] == 0


def test_disjoint_components_and_all_kuhn_masks(vox_lib_path: Path):
    # Two disjoint spheres => 2 components, total chi = 4
    origin = (-10.0, -5.0, -5.0)
    spacing = (0.5, 0.5, 0.5)
    shape = (41, 21, 21)
    X, Y, Z = _make_grid_axes(origin, spacing, shape)
    s1 = np.sqrt((X + 5.0) ** 2 + Y ** 2 + Z ** 2) - 2.5
    s2 = np.sqrt((X - 5.0) ** 2 + Y ** 2 + Z ** 2) - 2.5
    phi = np.minimum(s1, s2).astype(np.float32)
    v, f = gv.marching_tets(phi, origin, spacing, lib_path=vox_lib_path)
    rep = _topology_report(v, f, min(spacing))
    _assert_watertight(rep, expected_euler=4, expected_components=2)
    assert rep["component_eulers"] == [2, 2]
    assert self_intersections(v, f, backend="numpy") == (0, 0)

    # All 254 non-trivial 8-corner sign masks on a single padded 2x2x2 cell cover all
    # 6 Kuhn tetrahedra x 14 non-empty sign masks. Note mask=126 (ring around hollow main diagonal)
    # is legitimately genus-1 (chi=0), and diagonally disjoint corners yield multiple spheres.
    origin1 = (0.0, 0.0, 0.0)
    spacing1 = (1.0, 1.0, 1.0)
    seen_genus1 = False
    for mask in range(1, 255):
        cell = np.empty((2, 2, 2), dtype=np.float64)
        for ci in range(2):
            for cj in range(2):
                for ck in range(2):
                    bit = (ci << 2) | (cj << 1) | ck
                    cell[ci, cj, ck] = -1.0 if ((mask >> bit) & 1) else 1.0
        vm, fm = gv.marching_tets(cell, origin1, spacing1, pad_boundary=True, lib_path=vox_lib_path)
        repm = _topology_report(vm, fm, 1.0)
        eulers = repm["component_eulers"]
        _assert_watertight(
            repm,
            expected_euler=sum(eulers),  # type: ignore[arg-type]
            expected_components=int(repm["n_components"]),  # type: ignore[arg-type]
        )
        if mask == 126:
            assert repm["euler"] == 0 and repm["n_components"] == 1
            seen_genus1 = True
        # Verify every triangle strictly inside cell [0,1]^3 points toward increasing field value
        # along the owning Kuhn tetrahedron's exact affine gradient!
        kuhn_tets = (
            ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
            ((0, 0, 0), (1, 0, 1), (1, 0, 0), (1, 1, 1)),
            ((0, 0, 0), (1, 1, 0), (0, 1, 0), (1, 1, 1)),
            ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
            ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
            ((0, 0, 0), (0, 1, 1), (0, 0, 1), (1, 1, 1)),
        )
        tri = vm[fm]
        cent = tri.mean(axis=1)
        inside_box = np.all((cent > 1e-6) & (cent < 1.0 - 1e-6), axis=1)
        for idx in np.flatnonzero(inside_box):
            pt = cent[idx]
            fn = np.cross(tri[idx, 1] - tri[idx, 0], tri[idx, 2] - tri[idx, 0])
            # Find containing Kuhn tet (barycentric coords >= -1e-6)
            matched = False
            for tet in kuhn_tets:
                tpts = np.asarray(tet, dtype=np.float64)
                mat = (tpts[1:] - tpts[0]).T
                bary_tail = np.linalg.solve(mat, pt - tpts[0])
                b0 = 1.0 - float(bary_tail.sum())
                if b0 >= -1e-5 and np.all(bary_tail >= -1e-5):
                    vals = np.array([cell[c] for c in tet], dtype=np.float64)
                    grad = np.linalg.solve(mat.T, vals[1:] - vals[0])
                    if float(np.linalg.norm(grad)) > 0.0:
                        assert float(fn @ grad) > 0.0, f"mask={mask}, tet={tet}, fn={fn}, grad={grad}"
                        matched = True
                    break
            assert matched, f"mask={mask}: interior centroid {pt} did not match any Kuhn tet"
    assert seen_genus1

    # 4x4x4 worst-case 3D checkerboard (face + edge + corner saddles) and hollow sphere cavity
    cb = np.ones((4, 4, 4), dtype=np.float64)
    for ci in range(4):
        for cj in range(4):
            for ck in range(4):
                cb[ci, cj, ck] = -1.0 if ((ci + cj + ck) % 2 == 0) else 1.0
    v_cb, f_cb = gv.marching_tets(cb, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), pad_boundary=True, lib_path=vox_lib_path)
    _assert_watertight(_topology_report(v_cb, f_cb, 1.0), expected_euler=-44, expected_components=1)
    assert self_intersections(v_cb, f_cb, backend="numpy", check_patch=True)[0] == 0

    xs_h = np.linspace(-6.0, 6.0, 25)
    Xh, Yh, Zh = np.meshgrid(xs_h, xs_h, xs_h, indexing="ij")
    rh = np.sqrt(Xh * Xh + Yh * Yh + Zh * Zh)
    hollow = np.maximum(rh - 4.5, 2.2 - rh).astype(np.float32)
    vh, fh = gv.marching_tets(hollow, (-6.0, -6.0, -6.0), (0.5, 0.5, 0.5), lib_path=vox_lib_path)
    rep_h = _topology_report(vh, fh, 0.5)
    _assert_watertight(rep_h, expected_euler=4, expected_components=2)
    assert rep_h["component_eulers"] == [2, 2]
    assert self_intersections(vh, fh, backend="numpy", check_patch=True)[0] == 0
    v_hollow_true = (4.0 / 3.0) * math.pi * (4.5 ** 3 - 2.2 ** 3)
    assert abs(float(rep_h["signed_volume"]) - v_hollow_true) / v_hollow_true < 0.01


def test_direct_two_pass_abi_and_edge_cases(vox_lib_path: Path):
    lib = gv.load_guide_vox_library(lib_path=vox_lib_path)
    origin = np.array([-4.0, -4.0, -4.0], dtype=np.float64)
    spacing = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    X, Y, Z = _make_grid_axes(tuple(origin), tuple(spacing), (17, 17, 17))
    # Include exact 0.0 tie nodes on grid lattice (R = 2.0 is multiple of 0.5)
    phi = (np.sqrt(X * X + Y * Y + Z * Z) - 2.0).astype(np.float64)
    assert np.any(phi == 0.0)

    dbl_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    nv = ctypes.c_int64(0)
    nf = ctypes.c_int64(0)

    rc_q = int(
        lib.ivn_vox_marching_tets(
            phi.ctypes.data_as(ctypes.c_void_p), 1, 17, 17, 17,
            origin.ctypes.data_as(dbl_p), spacing.ctypes.data_as(dbl_p), 0.0, 0,
            None, 0, ctypes.byref(nv), None, 0, ctypes.byref(nf),
        )
    )
    assert rc_q == 0 and nv.value > 0 and nf.value > 0

    verts = np.empty((int(nv.value), 3), dtype=np.float64)
    faces = np.empty((int(nf.value), 3), dtype=np.int64)
    rc_small = int(
        lib.ivn_vox_marching_tets(
            phi.ctypes.data_as(ctypes.c_void_p), 1, 17, 17, 17,
            origin.ctypes.data_as(dbl_p), spacing.ctypes.data_as(dbl_p), 0.0, 0,
            verts.ctypes.data_as(dbl_p), int(nv.value) - 1, ctypes.byref(nv),
            faces.ctypes.data_as(i64_p), int(nf.value), ctypes.byref(nf),
        )
    )
    assert rc_small == 6

    rc_ok = int(
        lib.ivn_vox_marching_tets(
            phi.ctypes.data_as(ctypes.c_void_p), 1, 17, 17, 17,
            origin.ctypes.data_as(dbl_p), spacing.ctypes.data_as(dbl_p), 0.0, 0,
            verts.ctypes.data_as(dbl_p), int(nv.value), ctypes.byref(nv),
            faces.ctypes.data_as(i64_p), int(nf.value), ctypes.byref(nf),
        )
    )
    assert rc_ok == 0

    vw, fw = gv.marching_tets(phi, origin, spacing, lib_path=vox_lib_path)
    assert np.array_equal(verts, vw) and np.array_equal(faces, fw)
    rep = _topology_report(vw, fw, 0.5)
    _assert_watertight(rep, expected_euler=2)

    # All-positive empty grid returns empty (0, 3) arrays
    ve, fe = gv.marching_tets(np.full((5, 5, 5), 3.0, dtype=np.float32), (0, 0, 0), (1, 1, 1), lib_path=vox_lib_path)
    assert ve.shape == (0, 3) and fe.shape == (0, 3)

    # Fortran-order input & extreme opposite edge values (±1e20)
    f_phi = np.asfortranarray(phi)
    vf, ff = gv.marching_tets(f_phi, origin, spacing, lib_path=vox_lib_path)
    assert np.array_equal(vf, vw) and np.array_equal(ff, fw)

    ext = np.full((5, 5, 5), 1e20, dtype=np.float64)
    ext[2, 2, 2] = -1e-12
    vext, fext = gv.marching_tets(ext, (0, 0, 0), (1, 1, 1), lib_path=vox_lib_path)
    _assert_watertight(_topology_report(vext, fext, 1.0), expected_euler=2)
    assert self_intersections(vext, fext, backend="numpy") == (0, 0)

    # 1x1x1 padded cube closes cleanly
    v1, f1 = gv.marching_tets(np.array([[[-2.0]]], dtype=np.float32), (0, 0, 0), (1, 1, 1), pad_boundary=True, lib_path=vox_lib_path)
    _assert_watertight(_topology_report(v1, f1, 1.0), expected_euler=2)


# ---------------------------------------------------------------------------- Multi-sleeve CSG parity & determinism


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multi_sleeve_csg_exact_parity_and_priority(vox_lib_path: Path, dtype):
    origin = (-10.0, -8.0, -6.0)
    spacing = (0.8, 0.7, 0.9)
    shape = (26, 24, 18)
    X, Y, Z = _make_grid_axes(origin, spacing, shape)
    # Curved shell SDF slab
    shell = (_box_sd(np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1), np.array([8.0, 6.0, 3.0])).reshape(shape)).astype(dtype)

    ax1 = tuple((np.array([0.1, -0.2, 1.0]) / np.linalg.norm([0.1, -0.2, 1.0])).tolist())
    ax2 = tuple((np.array([-0.3, 0.15, 0.94]) / np.linalg.norm([-0.3, 0.15, 0.94])).tolist())
    sleeves = [
        gv.SleeveCSGSpec(
            bottom_center=(-2.0, 0.0, -1.5),
            coronal_axis=ax1,
            outer_radius=3.5,
            height=4.5,
            lip_radius=4.4,
            lip_height=1.2,
            bore_radius=1.8,
            seat_radius=2.5,
            seat_shoulder=2.2,
            seat_opening_side="coronal",
        ),
        gv.SleeveCSGSpec(
            bottom_center=(3.5, 1.0, -2.0),
            coronal_axis=ax2,
            outer_radius=3.0,
            height=5.0,
            bore_radius=1.4,
            seat_radius=2.1,
            seat_shoulder=2.8,
            seat_opening_side="apical",
        ),
        gv.SleeveCSGSpec(
            bottom_center=(0.0, -3.5, 0.0),
            coronal_axis=(0.0, 1.0, 0.0),
            outer_radius=2.2,
            height=3.0,
        ),
    ]
    r_win = _rotation_matrix((0.0, 0.0, 1.0), 0.35)
    windows = [
        gv.WindowCSGSpec(
            center=(-2.0, 2.8, 1.0),
            axis_x=tuple(r_win[:, 0].tolist()),
            axis_y=tuple(r_win[:, 1].tolist()),
            axis_z=tuple(r_win[:, 2].tolist()),
            half_extents=(1.8, 1.4, 1.5),
            kind="cuboid",
        ),
        gv.WindowCSGSpec(
            center=(3.5, -1.8, 1.0),
            axis_z=(0.0, 1.0, 0.0),
            half_extents=(1.2, 2.0, 0.0),
            kind="cylinder",
        ),
    ]

    ref = _python_reference_csg(shell, origin, spacing, sleeves, windows)
    out = gv.eval_sleeve_csg(shell, origin, spacing, sleeves, windows=windows, n_threads=4, inplace=False, lib_path=vox_lib_path)

    max_diff = float(np.max(np.abs(out.astype(np.float64) - ref.astype(np.float64))))
    tol = 1e-5 if dtype == np.float32 else 1e-12
    assert max_diff <= tol, f"CSG parity mismatch ({dtype}): max_diff={max_diff}"

    # Bitwise determinism across n_threads=1, 2, 4, 8
    digests = []
    for nt in (1, 2, 4, 8):
        buf = shell.copy()
        res = gv.eval_sleeve_csg(buf, origin, spacing, sleeves, windows=windows, n_threads=nt, inplace=True, lib_path=vox_lib_path)
        assert res is buf
        digests.append(hashlib.sha256(res.tobytes()).hexdigest())
    assert len(set(digests)) == 1, f"Non-deterministic output across thread counts: {digests}"


# ---------------------------------------------------------------------------- 800,000-voxel Benchmark


def test_benchmark_800k_csg_and_marching_tets(vox_lib_path: Path):
    shape = (100, 100, 80)  # 800,000 voxels
    origin = (-15.0, -15.0, -12.0)
    spacing = (0.30, 0.30, 0.30)  # isotropic for exact apples-to-apples comparison with Python marching_tets
    X, Y, Z = _make_grid_axes(origin, spacing, shape)
    # Closed dental-arch-like shell (box slab within grid margin so pad_boundary=False stays closed)
    base_shell = _box_sd(
        np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1),
        np.array([11.5, 10.0, 3.0], dtype=np.float64),
    ).reshape(shape).astype(np.float32)

    sleeves = [
        gv.SleeveCSGSpec(
            bottom_center=(-6.0, 0.0, -2.5),
            coronal_axis=(0.0, 0.0, 1.0),
            outer_radius=3.5,
            height=6.5,
            lip_radius=4.3,
            lip_height=1.2,
            bore_radius=1.8,
            seat_radius=2.5,
            seat_shoulder=3.0,
            seat_opening_side="coronal",
        ),
        gv.SleeveCSGSpec(
            bottom_center=(0.0, 3.5, -2.5),
            coronal_axis=(0.0, 0.0, 1.0),
            outer_radius=3.2,
            height=6.0,
            bore_radius=1.6,
        ),
        gv.SleeveCSGSpec(
            bottom_center=(6.0, -1.0, -2.5),
            coronal_axis=(0.0, 0.0, 1.0),
            outer_radius=3.4,
            height=6.2,
            bore_radius=1.7,
        ),
    ]
    windows = [
        gv.WindowCSGSpec(
            center=(-6.0, -5.5, 0.0),
            axis_z=(0.0, 0.0, 1.0),
            half_extents=(2.0, 1.8, 4.5),
            kind="cuboid",
        ),
        gv.WindowCSGSpec(
            center=(6.0, 4.5, 0.0),
            axis_z=(0.0, 0.0, 1.0),
            half_extents=(1.8, 4.5, 0.0),
            kind="cylinder",
        ),
    ]

    # Warm-up
    _ = gv.eval_sleeve_csg(base_shell, origin, spacing, sleeves[:1], n_threads=0, inplace=False, lib_path=vox_lib_path)

    # C++ CSG (best of 3)
    csg_times = []
    fused = base_shell.copy()
    for _ in range(3):
        buf = base_shell.copy()
        t0 = time.perf_counter()
        gv.eval_sleeve_csg(buf, origin, spacing, sleeves, windows=windows, n_threads=0, inplace=True, lib_path=vox_lib_path)
        csg_times.append((time.perf_counter() - t0) * 1000.0)
        fused = buf
    cpp_csg_ms = min(csg_times)

    # C++ Marching Tetrahedra (best of 3)
    mt_times = []
    verts = np.empty((0, 3), dtype=np.float64)
    faces = np.empty((0, 3), dtype=np.int64)
    for _ in range(3):
        t0 = time.perf_counter()
        verts, faces = gv.marching_tets(fused, origin, spacing, pad_boundary=False, lib_path=vox_lib_path)
        mt_times.append((time.perf_counter() - t0) * 1000.0)
    cpp_mt_ms = min(mt_times)

    # Python CSG reference timing (single pass)
    t0 = time.perf_counter()
    _ = _python_reference_csg(base_shell, origin, spacing, sleeves, windows)
    py_csg_ms = (time.perf_counter() - t0) * 1000.0

    # Python raw _extract_isosurface (apples-to-apples, without _weld / topology checks)
    from ivn.mesh_offset import _TIE_EPS, _extract_isosurface

    py_raw_in = fused.copy()
    py_raw_in[py_raw_in == 0] = np.float32(_TIE_EPS * spacing[0])
    t0 = time.perf_counter()
    v_raw, f_raw = _extract_isosurface(py_raw_in, spacing[0], np.asarray(origin, dtype=np.float64))
    py_raw_mt_ms = (time.perf_counter() - t0) * 1000.0

    # Python Marching Tetrahedra (full iso_surface with weld + manifold/Euler checks)
    py_input = fused.copy()
    t0 = time.perf_counter()
    py_iso = iso_surface(py_input, spacing[0], origin, method="marching_tets")
    py_mt_ms = (time.perf_counter() - t0) * 1000.0

    speedup_csg = py_csg_ms / max(cpp_csg_ms, 1e-6)
    speedup_mt_raw = py_raw_mt_ms / max(cpp_mt_ms, 1e-6)
    speedup_mt = py_mt_ms / max(cpp_mt_ms, 1e-6)
    speedup_total = (py_csg_ms + py_mt_ms) / max(cpp_csg_ms + cpp_mt_ms, 1e-6)
    rep = _topology_report(verts, faces, min(spacing))
    py_vol = float(_signed_volume_closed(py_iso.vertices, py_iso.faces))
    vol_rel_diff = abs(float(rep["signed_volume"]) - py_vol) / py_vol
    print(
        f"\n[S3-PERF-6 BENCH 100x100x80=800,000 vox] "
        f"cpp_csg={cpp_csg_ms:.2f} ms (py={py_csg_ms:.2f} ms, {speedup_csg:.1f}x), "
        f"cpp_mt={cpp_mt_ms:.2f} ms (py_raw={py_raw_mt_ms:.2f} ms, {speedup_mt_raw:.1f}x; "
        f"py_full={py_mt_ms:.2f} ms, {speedup_mt:.1f}x), "
        f"cpp_total={cpp_csg_ms + cpp_mt_ms:.2f} ms (py_total={py_csg_ms + py_mt_ms:.2f} ms, {speedup_total:.1f}x), "
        f"V={verts.shape[0]} (py_raw={v_raw.shape[0]}, py_full={py_iso.vertices.shape[0]}), "
        f"F={faces.shape[0]} (py_raw={f_raw.shape[0]}, py_full={py_iso.faces.shape[0]}), "
        f"vol_diff={vol_rel_diff:.2e}"
    )

    # 3 through bores + 2 through windows => genus 5 => Euler = 2 - 2*5 = -8
    _assert_watertight(rep, expected_euler=-8, expected_components=1)
    assert py_iso.is_closed and py_iso.euler == rep["euler"]
    assert vol_rel_diff < 1e-4
    assert self_intersections(verts, faces, backend="numpy")[0] == 0
    assert speedup_mt > 5.0, f"Expected >5x speedup, got {speedup_mt:.2f}x"


# ---------------------------------------------------------------------------- Canonical MT Triangle Parity (S3-PERF-14a)


def _canonical_oriented_triangle_diff(
    vn: np.ndarray,
    fn: np.ndarray,
    vp: np.ndarray,
    fp: np.ndarray,
    *,
    v_tol: float = 1e-12,
) -> Tuple[int, float]:
    """Return ``(symmetric_diff_count, max_vertex_dist)`` of oriented triangle sets."""
    from scipy.spatial import cKDTree

    assert vn.shape == vp.shape, f"vertex shape mismatch: native={vn.shape} vs py={vp.shape}"
    assert fn.shape == fp.shape, f"face shape mismatch: native={fn.shape} vs py={fp.shape}"
    if vn.shape[0] == 0 and fn.shape[0] == 0:
        return 0, 0.0
    dists, idx = cKDTree(vp).query(vn)
    assert int(np.unique(idx).shape[0]) == int(vp.shape[0]), "vertex match is not a 1-to-1 bijection"
    max_v_diff = float(np.max(dists))
    assert max_v_diff <= v_tol, f"max vertex mismatch {max_v_diff:.3e} > {v_tol:.3e}"

    def _canon_set(faces: np.ndarray) -> set:
        out = set()
        for a, b, c in faces:
            ia, ib, ic = int(a), int(b), int(c)
            if ib <= ia and ib <= ic:
                out.add((ib, ic, ia))
            elif ic <= ia and ic <= ib:
                out.add((ic, ia, ib))
            else:
                out.add((ia, ib, ic))
        return out

    sn = _canon_set(idx[fn])
    sp = _canon_set(fp)
    assert len(sn) == int(fn.shape[0]), "duplicate oriented triangles in native mesh"
    assert len(sp) == int(fp.shape[0]), "duplicate oriented triangles in Python mesh"
    return len(sn.symmetric_difference(sp)), max_v_diff


def test_mt_canonical_oriented_triangle_parity_vs_python(vox_lib_path: Path):
    """Bit-exact Kuhn MT oriented triangle parity vs ivn.mesh_offset._extract_isosurface (P2-1)."""
    from ivn.mesh_offset import _KUHN, _TIE_EPS, _extract_isosurface

    def _py_extract(phi: np.ndarray, origin: Tuple[float, float, float], spacing: float):
        arr = phi.copy()
        tie = arr == 0
        if np.any(tie):
            eps_tie = np.float32(_TIE_EPS * spacing) if arr.dtype == np.float32 else float(_TIE_EPS * spacing)
            arr[tie] = eps_tie
        return _extract_isosurface(arr, spacing, np.asarray(origin, dtype=np.float64))

    # 1. Exhaustive 2x2x2 corner-sign masks (0..255) cover all 6 Kuhn tets x all 16 sign masks (96 pairs).
    hit_pairs = set()
    for mask in range(256):
        cell = np.empty((2, 2, 2), dtype=np.float64)
        for ci in range(2):
            for cj in range(2):
                for ck in range(2):
                    bit = (ci << 2) | (cj << 1) | ck
                    cell[ci, cj, ck] = -1.0 if ((mask >> bit) & 1) else 1.0
        for ti, tet in enumerate(_KUHN):
            tmask = 0
            for c_idx, (dx, dy, dz) in enumerate(tet):
                if cell[int(dx), int(dy), int(dz)] < 0.0:
                    tmask |= 1 << c_idx
            hit_pairs.add((ti, tmask))

        padded = np.pad(cell, 1, mode="constant", constant_values=1.0)
        vp, fp = _py_extract(padded, (-1.0, -1.0, -1.0), 1.0)
        vn, fn = gv.marching_tets(cell, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), pad_boundary=True, lib_path=vox_lib_path)
        tri_diff, v_diff = _canonical_oriented_triangle_diff(vn, fn, vp, fp, v_tol=1e-12)
        assert tri_diff == 0, f"cube mask={mask}: {tri_diff} differing oriented triangles (v_diff={v_diff:.3e})"
        if mask != 0:
            repm = _topology_report(vn, fn, 1.0)
            eulers = repm["component_eulers"]
            _assert_watertight(
                repm,
                expected_euler=sum(eulers),  # type: ignore[arg-type]
                expected_components=int(repm["n_components"]),  # type: ignore[arg-type]
            )
    assert len(hit_pairs) == 6 * 16, f"expected all 96 (tet, mask) pairs, hit {len(hit_pairs)}"

    # 2. Multi-cell curved SDFs (including exact zero tie nodes, float32/float64, genus-1, checkerboard, random).
    s = 0.5
    origin = (-6.0, -6.0, -6.0)
    shape = (25, 25, 25)
    X, Y, Z = _make_grid_axes(origin, (s, s, s), shape)
    rng = np.random.default_rng(42)
    rand_core = rng.choice([-1.0, 1.0], size=(8, 8, 8)) * rng.uniform(0.1, 2.0, size=(8, 8, 8))
    checker_core = np.fromfunction(lambda i, j, k: np.where((i + j + k) % 2 == 0, -1.0, 1.0), (4, 4, 4))
    cases = [
        ("sphere_f64", (np.sqrt(X * X + Y * Y + Z * Z) - 4.3).astype(np.float64), origin, s, 2),
        ("sphere_f32", (np.sqrt(X * X + Y * Y + Z * Z) - 4.3).astype(np.float32), origin, s, 2),
        ("sphere_tie_f64", (np.sqrt(X * X + Y * Y + Z * Z) - 4.0).astype(np.float64), origin, s, 2),
        ("torus_f32", (np.sqrt((np.sqrt(X * X + Y * Y) - 3.2) ** 2 + Z * Z) - 1.35).astype(np.float32), origin, s, 0),
        ("checker_f64", np.pad(checker_core.astype(np.float64), 1, mode="constant", constant_values=1.0), (0.0, 0.0, 0.0), 1.0, -44),
        ("random_f64", np.pad(rand_core.astype(np.float64), 1, mode="constant", constant_values=1.0), (-2.0, -2.0, -2.0), 0.5, None),
    ]
    assert np.any(cases[2][1] == 0.0), "sphere_tie_f64 must include exact zero nodes"
    def _assert_edgekey_parity(
        name: str,
        phi: np.ndarray,
        vn: np.ndarray,
        fn: np.ndarray,
        vp: np.ndarray,
        fp: np.ndarray,
        org: Tuple[float, float, float],
        sp: float,
    ) -> None:
        # Exact-zero nodes trigger native kMinEdgeT=1e-4 edge clamping (no _weld needed),
        # so match vertices by canonical grid edge key ((u, w)) and assert 0 oriented tri diffs.
        org_arr = np.asarray(org, dtype=np.float64)

        def _edge_keys(verts: np.ndarray):
            g = (verts - org_arr) / sp
            u = np.floor(g + 1e-12).astype(np.int64)
            w = np.ceil(g - 1e-12).astype(np.int64)
            return [
                (int(u[i, 0]), int(u[i, 1]), int(u[i, 2]), int(w[i, 0]), int(w[i, 1]), int(w[i, 2]))
                for i in range(verts.shape[0])
            ]

        def _canon_key_set(keys, faces: np.ndarray) -> set:
            out = set()
            for a, b, c in faces:
                ka, kb, kc = keys[int(a)], keys[int(b)], keys[int(c)]
                if kb <= ka and kb <= kc:
                    out.add((kb, kc, ka))
                elif kc <= ka and kc <= kb:
                    out.add((kc, ka, kb))
                else:
                    out.add((ka, kb, kc))
            return out

        kp = _edge_keys(vp)
        kn = _edge_keys(vn)
        assert len(set(kp)) == vp.shape[0] and set(kp) == set(kn), f"{name}: edge key set mismatch"
        assert len(_canon_key_set(kn, fn).symmetric_difference(_canon_key_set(kp, fp))) == 0, (
            f"{name}: oriented edge-key triangle diff != 0"
        )
        vp_by_key = {k: vp[i] for i, k in enumerate(kp)}
        vn_by_key = {k: vn[i] for i, k in enumerate(kn)}
        edge_errs = [float(np.linalg.norm(vn_by_key[k] - vp_by_key[k])) for k in kp]
        assert max(edge_errs) <= 1e-4 * sp * math.sqrt(3.0) + 1e-12
        # Non-tie edges (far from kMinEdgeT clamp) still agree to floating-point roundoff.
        non_tie_errs = [
            float(np.linalg.norm(vn_by_key[k] - vp_by_key[k]))
            for k in kp
            if phi[k[0], k[1], k[2]] != 0.0 and phi[k[3], k[4], k[5]] != 0.0
        ]
        if non_tie_errs:
            assert max(non_tie_errs) <= 1e-12

    for name, phi, org, sp, exp_euler in cases:
        vp, fp = _py_extract(phi, org, sp)
        vn, fn = gv.marching_tets(phi, org, (sp, sp, sp), pad_boundary=False, lib_path=vox_lib_path)
        if np.any(phi == 0.0):
            _assert_edgekey_parity(name, phi, vn, fn, vp, fp, org, sp)
        else:
            tri_diff, v_diff = _canonical_oriented_triangle_diff(vn, fn, vp, fp, v_tol=1e-12)
            assert tri_diff == 0, f"{name}: {tri_diff} differing oriented triangles (v_diff={v_diff:.3e})"
        rep = _topology_report(vn, fn, sp)
        if exp_euler is not None:
            _assert_watertight(rep, expected_euler=exp_euler, expected_components=1)
        else:
            eulers = rep["component_eulers"]
            _assert_watertight(
                rep,
                expected_euler=sum(eulers),  # type: ignore[arg-type]
                expected_components=int(rep["n_components"]),  # type: ignore[arg-type]
            )

    # 3. Synthetic guide shell SDF (2 sleeves w/ lip + opposite stepped seats + cuboid & cylinder windows).
    #    - guide_on_lattice_conditioned: mirrors guide_body._condition_iso_nodes (no kMinEdgeT clamp) -> coordinate bijection <= 1e-12, tri_diff == 0
    #    - guide_off_lattice: raw unconditioned SDF with no zero nodes -> coordinate bijection <= 1e-12, tri_diff == 0
    from ivn.guide_body import _condition_iso_nodes

    g_s = 0.5
    g_sh = (41, 33, 25)
    sleeves = [
        gv.SleeveCSGSpec(
            bottom_center=(-4.0, 0.0, -2.5), coronal_axis=(0.0, 0.0, 1.0),
            outer_radius=3.2, height=4.5, lip_radius=3.9, lip_height=1.0,
            bore_radius=1.5, seat_radius=2.2, seat_shoulder=2.5, seat_opening_side="coronal",
        ),
        gv.SleeveCSGSpec(
            bottom_center=(4.0, 0.0, -2.5), coronal_axis=(0.0, 0.0, 1.0),
            outer_radius=3.0, height=5.0, bore_radius=1.4,
            seat_radius=2.0, seat_shoulder=2.5, seat_opening_side="apical",
        ),
    ]
    windows = [
        gv.WindowCSGSpec(center=(0.0, 3.2, 0.0), axis_z=(0.0, 0.0, 1.0), half_extents=(1.5, 1.5, 4.0), kind="cuboid"),
        gv.WindowCSGSpec(center=(0.0, -3.2, 0.0), axis_z=(0.0, 0.0, 1.0), half_extents=(1.4, 4.0, 0.0), kind="cylinder"),
    ]
    for g_name, g_org, condition in (
        ("guide_on_lattice_conditioned", (-10.0, -8.0, -6.0), True),
        ("guide_off_lattice", (-10.13, -8.07, -6.11), False),
    ):
        Xg, Yg, Zg = _make_grid_axes(g_org, (g_s, g_s, g_s), g_sh)
        base = _box_sd(np.stack([Xg.ravel(), Yg.ravel(), Zg.ravel()], axis=1), np.array([8.0, 5.5, 2.5])).reshape(g_sh).astype(np.float32)
        fused = gv.eval_sleeve_csg(base, g_org, (g_s, g_s, g_s), sleeves, windows=windows, n_threads=4, inplace=False, lib_path=vox_lib_path)
        if condition:
            _condition_iso_nodes(fused, g_s)
        vp_g, fp_g = _py_extract(fused, g_org, g_s)
        vn_g, fn_g = gv.marching_tets(fused, g_org, (g_s, g_s, g_s), pad_boundary=False, lib_path=vox_lib_path)
        tri_diff_g, v_diff_g = _canonical_oriented_triangle_diff(vn_g, fn_g, vp_g, fp_g, v_tol=1e-12)
        assert tri_diff_g == 0, f"{g_name}: {tri_diff_g} differing oriented triangles (v_diff={v_diff_g:.3e})"
        # 2 through bores + 2 through windows => genus 4 => Euler = 2 - 2*4 = -6
        _assert_watertight(_topology_report(vn_g, fn_g, g_s), expected_euler=-6, expected_components=1)
