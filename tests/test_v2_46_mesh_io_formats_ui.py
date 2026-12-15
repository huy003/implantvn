"""V2-46 (BSP-M8-01): Analytic, adversarial & headless UI tests for multi-format STL/PLY/OBJ Mesh IO + QC.

100% synthetic / analytic ground truth (no patient data, no dependency on sample bundles).
"""
from __future__ import annotations

import copy
import math
import os
import struct
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_PKG) not in sys.path:
    sys.path.insert(0, str(SLICER_PKG))

from ImplantVNLib.logic.demo_case import MeshData  # noqa: E402
from ImplantVNLib.logic.mesh_io_step import (  # noqa: E402
    RESEARCH_LABEL,
    SUPPORTED_FORMATS,
    MeshIOStep,
    MeshIOStepError,
    compare_roundtrip,
    validate_mesh_extension,
)
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui.mesh_io_panel import MeshIOPanel  # noqa: E402
from ivn import frames  # noqa: E402
from ivn.mesh_io import (  # noqa: E402
    STL_RESEARCH_LABEL,
    MeshIOError,
    load_and_qc_mesh,
    load_mesh,
    write_mesh,
    write_stl_binary,
)
from ivn.mesh_qc import MeshError, check_mesh, summarize_mesh_qc  # noqa: E402


# ---------------------------------------------------------------------------
# Analytic phantom generators (known exact Euler, area, volume, boundary)
# ---------------------------------------------------------------------------
def _analytic_box(
    dx: float = 40.0,
    dy: float = 30.0,
    dz: float = 20.0,
    origin: tuple[float, float, float] = (-20.0, -15.0, -10.0),
) -> tuple[np.ndarray, np.ndarray]:
    ox, oy, oz = origin
    v = np.array(
        [
            [ox, oy, oz],
            [ox + dx, oy, oz],
            [ox + dx, oy + dy, oz],
            [ox, oy + dy, oz],
            [ox, oy, oz + dz],
            [ox + dx, oy, oz + dz],
            [ox + dx, oy + dy, oz + dz],
            [ox, oy + dy, oz + dz],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def _analytic_torus(major_r: float = 18.0, minor_r: float = 5.0, nu: int = 24, nv: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Closed genus-1 torus (Euler = 0, watertight, exact outward normals)."""
    u = np.linspace(0.0, 2.0 * np.pi, nu, endpoint=False)
    v_ang = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
    uu, vv = np.meshgrid(u, v_ang, indexing="ij")
    x = (major_r + minor_r * np.cos(vv)) * np.cos(uu)
    y = (major_r + minor_r * np.cos(vv)) * np.sin(uu)
    z = minor_r * np.sin(vv)
    verts = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(np.float64)
    tris = []
    for i in range(nu):
        ni = (i + 1) % nu
        for j in range(nv):
            nj = (j + 1) % nv
            p00 = i * nv + j
            p10 = ni * nv + j
            p11 = ni * nv + nj
            p01 = i * nv + nj
            tris.append((p00, p10, p11))
            tris.append((p00, p11, p01))
    return verts, np.asarray(tris, dtype=np.int64)


def _analytic_open_patch(nx: int = 6, ny: int = 5, width: float = 36.0, height: float = 28.0) -> tuple[np.ndarray, np.ndarray]:
    """Open rectangular curved sheet (Euler = 1, known boundary edges, signed_volume = None)."""
    xs = np.linspace(-width / 2.0, width / 2.0, nx)
    ys = np.linspace(-height / 2.0, height / 2.0, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zz = 2.0 * np.sin(xx / 10.0) + 1.5 * np.cos(yy / 10.0)
    verts = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel())).astype(np.float64)
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + (j + 1)
            d = i * ny + (j + 1)
            tris.append((a, b, c))
            tris.append((a, c, d))
    return verts, np.asarray(tris, dtype=np.int64)


def _rigid_transform_mesh(v: np.ndarray, seed: int, translation: tuple[float, float, float]) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    m[:3, 3] = np.asarray(translation, dtype=np.float64)
    frames.assert_rigid(m, name=f"pose_{seed}")
    return frames.apply(m, v)


# ---------------------------------------------------------------------------
# 1. Analytic QC & multi-format write_mesh / load_mesh roundtrip
# ---------------------------------------------------------------------------
def test_analytic_box_torus_and_open_patch_qc() -> None:
    bv, bf = _analytic_box(40.0, 30.0, 20.0)
    qc_box = summarize_mesh_qc(bv, bf)
    assert qc_box["ok"] is True
    assert qc_box["strict_cad_ok"] is True
    assert qc_box["n_vertices"] == 8 and qc_box["n_faces"] == 12
    assert qc_box["euler_characteristic"] == 2
    assert qc_box["genus"] == 0
    assert qc_box["n_boundary_edges"] == 0
    assert qc_box["n_components"] == 1
    assert qc_box["self_intersections"] == 0
    assert qc_box["is_watertight"] is True
    assert qc_box["surface_area_mm2"] == pytest.approx(5200.0, abs=1e-9)
    assert qc_box["signed_volume_mm3"] == pytest.approx(24000.0, abs=1e-9)

    tv, tf = _analytic_torus(major_r=18.0, minor_r=5.0, nu=24, nv=16)
    qc_torus = summarize_mesh_qc(tv, tf)
    assert qc_torus["ok"] is True
    assert qc_torus["euler_characteristic"] == 0
    assert qc_torus["genus"] == 1
    assert qc_torus["n_boundary_edges"] == 0
    assert qc_torus["n_components"] == 1
    assert qc_torus["self_intersections"] == 0
    # Discrete polyhedral torus approaches 2*pi^2*R*r^2 = 8882.64 mm^3
    analytic_vol = 2.0 * (math.pi ** 2) * 18.0 * (5.0 ** 2)
    assert qc_torus["signed_volume_mm3"] == pytest.approx(analytic_vol, rel=0.05)

    pv, pf = _analytic_open_patch(nx=6, ny=5)
    qc_patch = summarize_mesh_qc(pv, pf)
    assert qc_patch["ok"] is True
    assert qc_patch["euler_characteristic"] == 1
    assert qc_patch["n_boundary_edges"] == 2 * (6 - 1 + 5 - 1)
    assert qc_patch["n_boundary_loops"] == 1
    assert qc_patch["n_components"] == 1
    assert qc_patch["is_watertight"] is False
    assert qc_patch["signed_volume_mm3"] is None
    assert qc_patch["self_intersections"] == 0

    # When check_self_intersections=False, NEVER return fake 0.
    qc_no_si = summarize_mesh_qc(bv, bf, check_self_intersections=False)
    assert qc_no_si["self_intersections"] is None
    assert qc_no_si["strict_cad_ok"] is False


@pytest.mark.parametrize("seed,offset", [(7, (12.345, -24.68, 9.111)), (42, (-80.1234567, 45.9876543, -33.25))])
def test_three_format_roundtrip_multi_pose_and_cross_format_equivalence(
    tmp_path: Path,
    seed: int,
    offset: tuple[float, float, float],
) -> None:
    bv, bf = _analytic_box(40.0, 30.0, 20.0)
    moved_v = _rigid_transform_mesh(bv, seed=seed, translation=offset)
    step = MeshIOStep()

    cmp_res = step.compare_formats(moved_v, bf, tmp_path, stem=f"pose_{seed}", source_name=f"box_{seed}")
    assert cmp_res.all_equivalent is True
    assert cmp_res.ply_obj_bit_exact is True
    assert cmp_res.status == "ESTIMATED"
    assert cmp_res.research_label == RESEARCH_LABEL
    assert cmp_res.requires_doctor_confirmation is True

    for ext in SUPPORTED_FORMATS:
        res = cmp_res.results_by_format[ext]
        assert res.output_path.is_file()
        assert res.triangles_written == 12
        assert res.equivalence.passed is True
        assert res.reloaded.qc["n_vertices"] == 8
        assert res.reloaded.qc["n_faces"] == 12
        assert res.reloaded.qc["euler_characteristic"] == 2
        assert res.reloaded.qc["n_boundary_edges"] == 0
        assert res.reloaded.qc["n_components"] == 1
        assert res.reloaded.qc["self_intersections"] == 0
        assert res.reloaded.qc["surface_area_mm2"] == pytest.approx(5200.0, rel=1e-5)
        assert res.reloaded.qc["signed_volume_mm3"] == pytest.approx(24000.0, rel=1e-5)
        if ext in (".ply", ".obj"):
            assert res.equivalence.max_vertex_diff_mm == 0.0
            np.testing.assert_array_equal(res.reloaded.vertices_lps, moved_v)
            np.testing.assert_array_equal(res.reloaded.faces, bf)

    # Verify STL research header label is always present
    stl_header = (tmp_path / f"pose_{seed}.stl").read_bytes()[:80]
    assert stl_header.startswith(STL_RESEARCH_LABEL.encode("ascii"))
    # Verify PLY and OBJ carry research label comments
    ply_bytes = (tmp_path / f"pose_{seed}.ply").read_bytes()
    assert STL_RESEARCH_LABEL.encode("ascii") in ply_bytes[:300]
    obj_text = (tmp_path / f"pose_{seed}.obj").read_text(encoding="utf-8")
    assert STL_RESEARCH_LABEL in obj_text.splitlines()[0]
    # Verify exact float32 encoding check on STL
    assert cmp_res.results_by_format[".stl"].equivalence.encoding_preserved is True
    assert cmp_res.results_by_format[".stl"].equivalence.encoding_diff_mm == 0.0


def test_two_component_and_open_mesh_roundtrip_all_formats(tmp_path: Path) -> None:
    v1, f1 = _analytic_box(20.0, 20.0, 20.0, origin=(0.0, 0.0, 0.0))
    v2, f2 = _analytic_box(10.0, 10.0, 10.0, origin=(35.0, 0.0, 0.0))
    v_two = np.vstack([v1, v2])
    f_two = np.vstack([f1, f2 + len(v1)])
    step = MeshIOStep()
    res_two = step.compare_formats(v_two, f_two, tmp_path, stem="two_comp")
    assert res_two.all_equivalent is True
    for ext in SUPPORTED_FORMATS:
        q = res_two.results_by_format[ext].reloaded.qc
        assert q["n_components"] == 2
        assert q["euler_characteristic"] == 4
        assert q["surface_area_mm2"] == pytest.approx(2400.0 + 600.0, rel=1e-5)
        assert q["signed_volume_mm3"] == pytest.approx(8000.0 + 1000.0, rel=1e-5)

    # Open mesh with unreferenced & duplicate vertices (like raw IOS scans)
    pv, pf = _analytic_open_patch(nx=5, ny=4)
    pv_extra = np.vstack([pv, pv[0], [100.0, 200.0, 300.0]])  # 1 duplicate + 1 unreferenced
    res_open = step.compare_formats(pv_extra, pf, tmp_path, stem="open_patch")
    assert res_open.all_equivalent is True
    assert res_open.results_by_format[".ply"].reloaded.qc["n_vertices"] == len(pv_extra)
    assert res_open.results_by_format[".obj"].reloaded.qc["n_vertices"] == len(pv_extra)
    # STL drops unreferenced & welds duplicates, matching referenced unique count
    assert res_open.results_by_format[".stl"].reloaded.qc["n_vertices"] == len(pv)
    for ext in SUPPORTED_FORMATS:
        q = res_open.results_by_format[ext].reloaded.qc
        assert q["n_faces"] == len(pf)
        assert q["euler_characteristic"] == 1
        assert q["signed_volume_mm3"] is None


def test_lps_ras_frame_roundtrip_and_float64_precision(tmp_path: Path) -> None:
    """Verify LPS <-> RAS conversion via ivn.frames preserves exact float64 coordinates."""
    bv, bf = _analytic_box(30.0, 25.0, 15.0)
    precise_v = bv + np.array([1.0 / 3.0, -2.5e-7, math.pi * 1e-4], dtype=np.float64)
    ras = frames.lps_to_ras_points(precise_v)
    back_lps = frames.ras_to_lps_points(ras)
    np.testing.assert_array_equal(back_lps, precise_v)

    # Rigid transform in RAS -> apply -> convert to LPS must match equivalent LPS transform
    tf_lps = np.eye(4, dtype=np.float64)
    tf_lps[:3, :3] = Rotation.from_rotvec([0.2, -0.35, 0.5]).as_matrix()
    tf_lps[:3, 3] = [15.5, -22.25, 8.75]
    frames.assert_rigid(tf_lps)
    tf_ras = frames.lps_to_ras_matrix(tf_lps)
    frames.assert_rigid(tf_ras)

    moved_lps_direct = frames.apply(tf_lps, precise_v)
    moved_lps_via_ras = frames.ras_to_lps_points(frames.apply(tf_ras, ras))
    np.testing.assert_allclose(moved_lps_via_ras, moved_lps_direct, atol=1e-12, rtol=0.0)

    # Near-degenerate triangle that survives float64 (PLY/OBJ) but collapses in float32 (STL strict)
    tiny_v = np.array(
        [
            [100.0, 100.0, 100.0],
            [100.0 + 1e-10, 100.0, 100.0],
            [100.0, 100.0 + 1e-10, 100.0],
        ],
        dtype=np.float64,
    )
    tiny_f = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(MeshIOError, match="degenerate"):
        write_mesh(tmp_path / "collapse.stl", tiny_v, tiny_f, strict=True)


# ---------------------------------------------------------------------------
# 2. Fail-closed adversarial probes (corrupt, empty, degenerate, bad ext, NaN)
# ---------------------------------------------------------------------------
def test_fail_closed_invalid_extensions_paths_corrupt_and_degenerate(tmp_path: Path) -> None:
    bv, bf = _analytic_box()
    step = MeshIOStep()

    # Unsupported extensions & empty paths
    for bad_path in ("", "   ", tmp_path, tmp_path / "mesh.off", tmp_path / "mesh.vtk", tmp_path / "noext"):
        with pytest.raises(MeshIOStepError):
            validate_mesh_extension(bad_path)
        with pytest.raises(MeshIOStepError):
            step.import_mesh(bad_path)
        with pytest.raises(MeshIOStepError):
            step.export_mesh(bv, bf, bad_path)

    # Missing file & missing parent directory
    with pytest.raises(MeshIOStepError):
        step.import_mesh(tmp_path / "missing.stl")
    with pytest.raises(MeshIOStepError):
        step.export_mesh(bv, bf, tmp_path / "no_such_dir" / "out.ply")

    # Empty & corrupt files across all 3 formats
    for ext in SUPPORTED_FORMATS:
        empty = tmp_path / f"empty{ext}"
        empty.write_bytes(b"")
        with pytest.raises(MeshIOStepError):
            step.import_mesh(empty)

        corrupt = tmp_path / f"corrupt{ext}"
        corrupt.write_bytes(b"\x00\x01\x02not_a_mesh\xff")
        with pytest.raises(MeshIOStepError):
            step.import_mesh(corrupt)

    # Non-finite coordinates & bool arrays
    for bad_val in (np.nan, np.inf, -np.inf):
        bad_v = bv.copy()
        bad_v[0, 2] = bad_val
        with pytest.raises(MeshIOStepError):
            step.inspect_mesh(bad_v, bf)
        with pytest.raises(MeshIOStepError):
            step.export_mesh(bad_v, bf, tmp_path / "nan.ply")
    with pytest.raises(MeshIOStepError):
        step.inspect_mesh(np.ones((3, 3), dtype=bool), np.array([[0, 1, 2]]))
    with pytest.raises(MeshIOError):
        write_stl_binary(tmp_path / "bool.stl", np.ones((3, 3), dtype=bool), np.array([[0, 1, 2]]))

    # Single degenerate face: MUST fail closed in strict=True across import/inspect/export
    deg_f = np.vstack([bf, [0, 0, 1]])
    with pytest.raises(MeshIOStepError, match="suy biến"):
        step.inspect_mesh(bv, deg_f, strict=True)
    for ext in SUPPORTED_FORMATS:
        out_strict = tmp_path / f"deg_strict{ext}"
        with pytest.raises(MeshIOStepError, match="suy biến"):
            step.export_mesh(bv, deg_f, out_strict, strict=True)
        assert not out_strict.exists()

    # Raw archival mode (strict=False) retains mixed degenerate faces for QC, NEVER claims ok=True
    for ext in SUPPORTED_FORMATS:
        out_raw = tmp_path / f"deg_raw{ext}"
        exp_raw = step.export_mesh(bv, deg_f, out_raw, strict=False)
        assert exp_raw.reloaded.qc["ok"] is False
        assert exp_raw.reloaded.qc["degenerate_faces"] == 1
        assert exp_raw.equivalence.passed is True
        # Re-importing that file with strict=True MUST fail closed
        with pytest.raises(MeshIOStepError):
            step.import_mesh(out_raw, strict=True)

    # All-degenerate mesh MUST fail closed even when strict=False
    all_deg_v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    all_deg_f = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(MeshIOStepError):
        step.inspect_mesh(all_deg_v, all_deg_f, strict=False)
    with pytest.raises(MeshIOStepError):
        step.export_mesh(all_deg_v, all_deg_f, tmp_path / "all_deg.ply", strict=False)

    # Non-manifold edge (3 faces sharing edge 0-1): MUST fail closed in strict=True
    nm_v = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 10.0, 0.0], [5.0, -10.0, 0.0], [5.0, 0.0, 10.0]],
        dtype=np.float64,
    )
    nm_f = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int64)
    with pytest.raises(MeshIOStepError, match="non-manifold"):
        step.inspect_mesh(nm_v, nm_f, strict=True)
    raw_nm = step.inspect_mesh(nm_v, nm_f, strict=False)
    assert raw_nm.qc["non_manifold_edges"] == 1 and raw_nm.qc["ok"] is False

    # Self-intersecting pair of triangles detected accurately
    si_v = np.array(
        [
            [-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 10.0, 0.0],
            [0.0, 0.0, -10.0], [0.0, 0.0, 10.0], [10.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    si_f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    si_res = step.inspect_mesh(si_v, si_f, strict=True, check_self_intersections=True)
    assert si_res.qc["self_intersections"] >= 1
    assert si_res.qc["strict_cad_ok"] is False


def test_compare_roundtrip_detects_coordinate_flip_and_truncation() -> None:
    bv, bf = _analytic_box(40.0, 30.0, 20.0, origin=(10.0, 20.0, 30.0))
    step = MeshIOStep()
    src = step.inspect_mesh(bv, bf, source_name="src")
    # Simulate an accidental RAS/LPS sign flip on reload
    flipped = step.inspect_mesh(frames.lps_to_ras_points(bv), bf, source_name="flipped")
    for ext in SUPPORTED_FORMATS:
        eq = compare_roundtrip(src, flipped, ext)
        assert eq.passed is False
        assert eq.vertices_preserved is False


def test_unicode_and_windows_style_paths(tmp_path: Path) -> None:
    bv, bf = _analytic_box(30.0, 25.0, 20.0)
    step = MeshIOStep()
    for ext in SUPPORTED_FORMATS:
        target = tmp_path / f"lưới_mẫu_hàm{ext}"
        exp = step.export_mesh(bv, bf, target)
        assert exp.equivalence.passed is True
        imp = step.import_mesh(PureWindowsPath(target))
        assert imp.qc["n_faces"] == 12
        _, _, qc = load_and_qc_mesh(target, strict=True)
        assert qc["ok"] is True


# ---------------------------------------------------------------------------
# 3. Headless MeshIOPanel + ReviewGraph immutability
# ---------------------------------------------------------------------------
def test_mesh_io_panel_headless_roundtrip_fail_closed_and_review_graph_immutable(tmp_path: Path) -> None:
    session = ShellSession(case_id="V246-TEST", site_fdi=46, pathway="mandible", workflow_mode="audit")
    bv, bf = _analytic_box(40.0, 30.0, 20.0)
    session.demo_bundle = type(
        "FakeBundle",
        (),
        {"meshes": [MeshData(name="Synthetic_IOS_Lower", vertices_lps=bv, faces=bf)]},
    )()

    graph = session.gate.graph
    before_graph = copy.deepcopy(vars(graph))

    refresh_calls = []
    panel = MeshIOPanel(session=session, shell_refresh=lambda: refresh_calls.append(1))
    assert panel.strict_mode is True
    assert panel.check_self_intersections is True

    # Inspect current bundle mesh
    inspected = panel.on_inspect_clicked()
    assert inspected is not None
    assert panel.last_error is None
    rows_dict = dict(panel.qc_rows())
    assert rows_dict["Đặc trưng Euler (χ)"] == "2"
    assert rows_dict["Số thành phần (components)"] == "1"
    assert rows_dict["Cạnh biên (boundary edges)"].startswith("0")
    assert rows_dict["Tự giao (self-intersections)"] == "0"
    assert "5200.000" in rows_dict["Diện tích bề mặt"]
    assert "24000.000" in rows_dict["Thể tích có dấu"]
    assert RESEARCH_LABEL in rows_dict["Nhãn"]

    # Export & re-import all 3 formats through panel
    for ext in SUPPORTED_FORMATS:
        out_path = tmp_path / f"panel_box{ext}"
        exp = panel.on_export_clicked(out_path)
        assert exp is not None and exp.equivalence.passed is True
        assert panel.last_error is None
        imp = panel.on_import_clicked(out_path)
        assert imp is not None and imp.qc["euler_characteristic"] == 2
        assert imp.qc["n_faces"] == 12
        assert panel.last_error is None

    # Fail-closed checks via panel (bad extension, missing path, degenerate mesh)
    assert panel.on_import_clicked(tmp_path / "bad.off") is None
    assert panel.last_error is not None and "CHẶN NHẬP" in panel.last_error

    assert panel.on_export_clicked(tmp_path / "bad.vtk") is None
    assert panel.last_error is not None and "CHẶN XUẤT" in panel.last_error

    assert panel.on_export_clicked(tmp_path) is None
    assert panel.last_error is not None

    deg_f = np.vstack([bf, [0, 0, 1]])
    assert panel.on_export_clicked(tmp_path / "deg.ply", vertices_lps=bv, faces=deg_f) is None
    assert panel.last_error is not None and "suy biến" in panel.last_error
    assert not (tmp_path / "deg.ply").exists()

    # ReviewGraph MUST be completely untouched after all operations
    assert session.gate.graph is graph
    assert vars(graph) == before_graph
    assert len(refresh_calls) == 6
    panel.dispose()


# ---------------------------------------------------------------------------
# 4. AUDIT-V246 Regression Tests (6 P1 + 3 P2)
# ---------------------------------------------------------------------------
def _tetrahedron(origin: tuple[float, float, float], scale: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    ox, oy, oz = origin
    v = np.array(
        [
            [ox, oy, oz],
            [ox + scale, oy, oz],
            [ox, oy + scale, oz],
            [ox, oy, oz + scale],
        ],
        dtype=np.float64,
    )
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int64)
    return v, f


def test_p1_1_mesh_io_panel_available_and_shell_lifecycle_hooks() -> None:
    session = ShellSession(case_id="CASE-A", site_fdi=46, pathway="mandible", workflow_mode="audit")
    assert MeshIOPanel.available(session) is False  # no bundle yet
    bv, bf = _analytic_box(30.0, 25.0, 20.0)
    session.demo_bundle = type("B", (), {"case_key": "k1", "case_id": "CASE-A", "meshes": [MeshData("m1", bv, bf)]})()
    assert MeshIOPanel.available(session) is True

    # Read-only patient consultation mode must disable MeshIOPanel
    session.layers.set_mode("patient_consultation")
    assert MeshIOPanel.available(session) is False
    session.layers.set_mode("clinician")
    assert MeshIOPanel.available(session) is True

    # Intake-blocked case must disable MeshIOPanel
    session.gate.set_intake_blocked(["bad intake"])
    assert MeshIOPanel.available(session) is False

    # Verify main_shell.py wires mesh_io_box + _drop_mesh_io into all lifecycle hooks
    shell_src = (REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    for hook in ("self.mesh_io_box", "def _drop_mesh_io", "def _refresh_mesh_io"):
        assert hook in shell_src
    assert shell_src.count("self._drop_mesh_io()") >= 4


def test_p1_2_no_cross_case_leak_after_failed_import_close_or_switch(tmp_path: Path) -> None:
    """AUDIT-V246 P1-2: A.obj -> B.obj corrupt -> close_case() -> refresh() -> export MUST fail closed."""
    bv, bf = _analytic_box(30.0, 25.0, 20.0)
    a_path = tmp_path / "A.obj"
    b_path = tmp_path / "B.obj"
    out_path = tmp_path / "leaked.ply"
    write_mesh(a_path, bv, bf)
    b_path.write_text("v 0 0 0\nf 1 999 3\n", encoding="utf-8")

    session = ShellSession(case_id="CASE-A", site_fdi=46, pathway="mandible", workflow_mode="audit")
    session.demo_bundle = type("B", (), {"case_key": "case_a", "case_id": "CASE-A", "meshes": []})()
    panel = MeshIOPanel(session=session)

    assert panel.on_import_clicked(a_path) is not None
    assert panel.last_import is not None
    assert panel.on_import_clicked(b_path) is None
    assert panel.last_import is None and panel.last_qc is None and panel.qc_rows() == []

    # Even if A.obj was still imported before closing case, close_case() + refresh() MUST purge it
    assert panel.on_import_clicked(a_path) is not None
    session.close_case()
    panel.refresh()
    assert panel.last_import is None and panel.last_qc is None and panel.qc_rows() == []
    assert panel.on_export_clicked(out_path) is None
    assert not out_path.exists()

    # Switching from case A to case B without calling refresh() first MUST also block stale A.obj
    session.demo_bundle = type("B", (), {"case_key": "case_a", "case_id": "CASE-A", "meshes": []})()
    panel.refresh()
    assert panel.on_import_clicked(a_path) is not None
    session.demo_bundle = type("B", (), {"case_key": "case_b", "case_id": "CASE-B", "meshes": []})()
    assert panel.on_export_clicked(out_path) is None
    assert not out_path.exists()
    assert panel.last_import is None


def test_p1_3_stl_new_self_intersections_and_1_over_1024_shift_blocked(tmp_path: Path) -> None:
    """AUDIT-V246 P1-3: block STL float32 rounding that creates new self-intersections or 1/1024 mm shift."""
    v1, f1 = _analytic_box(20.0, 20.0, 20.0, origin=(50.0, 0.0, 0.0))
    v2, f2 = _analytic_box(20.0, 20.0, 20.0, origin=(70.000002, 3.0, 4.0))
    v = np.vstack([v1, v2])
    f = np.vstack([f1, f2 + len(v1)])
    step = MeshIOStep()

    src = step.inspect_mesh(v, f, source_name="two_cubes")
    assert src.qc["self_intersections"] == 0 and src.qc["strict_cad_ok"] is True

    stl_target = tmp_path / "grazing.stl"
    with pytest.raises(MeshIOStepError, match="tự giao|roundtrip|CAD"):
        step.export_mesh(v, f, stl_target, strict=True, verify_roundtrip=True)
    # Atomic publish must NOT leave the rejected STL at target!
    assert not stl_target.exists()

    # Direct compare_roundtrip check on the 1/1024 mm fake shift at x=100
    cv, cf = _analytic_box(20.0, 20.0, 20.0, origin=(100.0, 0.0, 0.0))
    src_c = step.inspect_mesh(cv, cf, source_name="orig")
    shifted = cv.copy()
    shifted[:, 0] += 1.0 / 1024.0
    rel_c = step.inspect_mesh(shifted, cf, source_name="shifted")
    eq = compare_roundtrip(src_c, rel_c, ".stl")
    assert eq.encoding_preserved is False
    assert eq.passed is False
    assert eq.encoding_diff_mm == pytest.approx(1.0 / 1024.0, abs=1e-12)


def test_p1_4_atomic_export_preserves_existing_file_rejects_symlink_and_bad_stem(tmp_path: Path) -> None:
    """AUDIT-V246 P1-4: failed export keeps prior file intact; symlink target & ../outside stem rejected."""
    v1, f1 = _analytic_box(20.0, 20.0, 20.0, origin=(50.0, 0.0, 0.0))
    v2, f2 = _analytic_box(20.0, 20.0, 20.0, origin=(70.000002, 0.0, 0.0))
    v_touch = np.vstack([v1, v2])
    f_touch = np.vstack([f1, f2 + len(v1)])

    existing = tmp_path / "existing.stl"
    existing.write_bytes(b"previous")
    step = MeshIOStep()
    with pytest.raises(MeshIOStepError):
        step.export_mesh(v_touch, f_touch, existing, strict=True)
    assert existing.read_bytes() == b"previous"

    # Symlink destination MUST be rejected and sentinel target MUST stay untouched
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("DO_NOT_MODIFY", encoding="utf-8")
    alias = tmp_path / "alias.obj"
    alias.symlink_to(sentinel)
    bv, bf = _analytic_box(20.0, 20.0, 20.0)
    with pytest.raises(MeshIOError, match="symbolic link"):
        write_mesh(alias, bv, bf)
    with pytest.raises(MeshIOStepError, match="symbolic link|không hợp lệ"):
        step.export_mesh(bv, bf, alias)
    assert sentinel.read_text(encoding="utf-8") == "DO_NOT_MODIFY"

    # Symlink parent directory MUST be rejected
    real_sub = tmp_path / "real_sub"
    real_sub.mkdir()
    link_sub = tmp_path / "link_sub"
    link_sub.symlink_to(real_sub)
    with pytest.raises(MeshIOError, match="symbolic link"):
        write_mesh(link_sub / "out.ply", bv, bf)
    assert not (real_sub / "out.ply").exists()

    # Path-escaping stem in compare_formats MUST be rejected
    out_dir = tmp_path / "exports"
    out_dir.mkdir()
    for bad_stem in ("../outside", "sub/name", r"sub\name", "..", ".", "CON", "a:b"):
        with pytest.raises(MeshIOStepError):
            step.compare_formats(bv, bf, out_dir, stem=bad_stem)
    assert not (tmp_path / "outside.stl").exists()
    assert not (tmp_path / "outside.ply").exists()
    assert not (tmp_path / "outside.obj").exists()


def test_p1_5_pinch_vertex_strict_blocked_and_selfint_warnings_preserved(tmp_path: Path) -> None:
    """AUDIT-V246 P1-5: pinch vertex (nmV=1) blocked in strict mode; self-int warning preserved on PLY/OBJ."""
    # Two tetrahedra sharing ONLY vertex 0 -> nmV=1, pinch=1, nmE=0
    t1_v, t1_f = _tetrahedron((0.0, 0.0, 0.0), scale=20.0)
    t2_v = np.array([[-20.0, 0.0, 0.0], [0.0, -20.0, 0.0], [0.0, 0.0, -20.0]], dtype=np.float64)
    pinch_v = np.vstack([t1_v, t2_v])
    pinch_f = np.vstack([t1_f, [[0, 4, 5], [0, 6, 4], [4, 6, 5], [0, 5, 6]]])
    step = MeshIOStep()

    with pytest.raises(MeshIOStepError, match="đỉnh non-manifold"):
        step.inspect_mesh(pinch_v, pinch_f, strict=True)

    raw_pinch = step.inspect_mesh(pinch_v, pinch_f, strict=False)
    assert raw_pinch.qc["non_manifold_vertices"] == 1
    assert raw_pinch.qc["pinch_vertices"] == 1
    assert raw_pinch.qc["strict_cad_ok"] is False
    rows = dict(raw_pinch.qc_table_rows())
    assert "1 (đỉnh thắt: 1)" == rows["Đỉnh non-manifold / đỉnh thắt (nmV)"]
    assert "CHƯA ĐẠT" in rows["Kết luận CAD (strict_cad_ok)"]

    # Crossing tetrahedra: self-intersection warning MUST survive lossless PLY/OBJ reload
    c1_v, c1_f = _tetrahedron((0.0, 0.0, 0.0), scale=20.0)
    c2_v, c2_f = _tetrahedron((4.0, 4.0, 4.0), scale=20.0)
    cross_v = np.vstack([c1_v, c2_v])
    cross_f = np.vstack([c1_f, c2_f + len(c1_v)])
    for ext in (".ply", ".obj"):
        exp = step.export_mesh(cross_v, cross_f, tmp_path / f"cross{ext}", strict=True)
        assert exp.source.qc["self_intersections"] > 0
        assert exp.reloaded.qc["self_intersections"] == exp.source.qc["self_intersections"]
        assert any("tự giao" in w for w in exp.source.warnings)
        assert any("tự giao" in w for w in exp.reloaded.warnings)
        assert exp.reloaded.qc["strict_cad_ok"] is False

    # Unchecked self-intersections MUST display CHƯA KIỂM (si=None) and strict_cad_ok=False
    bv, bf = _analytic_box(30.0, 25.0, 20.0)
    no_si = step.inspect_mesh(bv, bf, check_self_intersections=False)
    no_si_rows = dict(no_si.qc_table_rows())
    assert "si=None" in no_si_rows["Tự giao (self-intersections)"]
    assert no_si.qc["strict_cad_ok"] is False


def test_p1_6_concave_u_polygon_obj_and_ply_exact_area_and_zero_selfint(tmp_path: Path) -> None:
    """AUDIT-V246 P1-6: concave U-shape polygon yields exact area=1000.0 mm^2 and si=0 in OBJ and PLY."""
    u_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [40.0, 0.0, 0.0],
            [40.0, 40.0, 0.0],
            [30.0, 40.0, 0.0],
            [30.0, 10.0, 0.0],
            [10.0, 10.0, 0.0],
            [10.0, 40.0, 0.0],
            [0.0, 40.0, 0.0],
        ],
        dtype=np.float64,
    )
    rot_pts = _rigid_transform_mesh(u_pts, seed=246, translation=(15.0, -25.0, 10.0))

    for tag, pts in (("flat", u_pts), ("rotated3d", rot_pts)):
        # OBJ concave 8-gon
        obj_p = tmp_path / f"u_{tag}.obj"
        obj_lines = [f"v {x:.17g} {y:.17g} {z:.17g}" for x, y, z in pts]
        obj_lines.append("f 1 2 3 4 5 6 7 8")
        obj_p.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")

        # PLY ASCII concave 8-gon
        ply_a = tmp_path / f"u_{tag}_ascii.ply"
        ply_hdr = [
            "ply", "format ascii 1.0", f"element vertex {len(pts)}",
            "property double x", "property double y", "property double z",
            "element face 1", "property list uchar int vertex_indices", "end_header",
        ]
        ply_body = [f"{x:.17g} {y:.17g} {z:.17g}" for x, y, z in pts] + ["8 0 1 2 3 4 5 6 7"]
        ply_a.write_text("\n".join(ply_hdr + ply_body) + "\n", encoding="utf-8")

        # PLY binary LE concave 8-gon
        ply_b = tmp_path / f"u_{tag}_bin.ply"
        bhdr = (
            f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
            "property double x\nproperty double y\nproperty double z\n"
            "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        ).encode("ascii")
        bverts = b"".join(struct.pack("<3d", *p) for p in pts)
        bface = struct.pack("<B8i", 8, 0, 1, 2, 3, 4, 5, 6, 7)
        ply_b.write_bytes(bhdr + bverts + bface)

        for path in (obj_p, ply_a, ply_b):
            lv, lf = load_mesh(path, strict=True)
            qc = summarize_mesh_qc(lv, lf, check_self_intersections=True)
            assert qc["n_faces"] == 6
            assert qc["surface_area_mm2"] == pytest.approx(1000.0, abs=1e-9)
            assert qc["self_intersections"] == 0
            assert qc["euler_characteristic"] == 1
            assert qc["n_boundary_edges"] == 8
            assert qc["ok"] is True

    # Self-intersecting bowtie quad MUST fail closed
    bowtie = tmp_path / "bowtie.obj"
    bowtie.write_text("v 0 0 0\nv 10 10 0\nv 10 0 0\nv 0 10 0\nf 1 2 3 4\n", encoding="utf-8")
    with pytest.raises(MeshIOError, match="Self-intersecting|Degenerate"):
        load_mesh(bowtie)


def test_p2_1_units_orientation_and_cad_verdict_distinguished() -> None:
    """AUDIT-V246 P2-1: separate unverified units and inverted orientation from strict_cad_ok."""
    bv, bf = _analytic_box(20.0, 20.0, 20.0, origin=(0.0, 0.0, 0.0))
    for scale in (0.001, 1000.0):
        qc_u = summarize_mesh_qc(bv * scale, bf)
        assert qc_u["units_mm_status"] == "WARNING_OUT_OF_ARCH_RANGE"
        assert qc_u["units_verified_mm"] is False
        assert qc_u["geometry_manifold_ok"] is True
        assert qc_u["strict_cad_ok"] is False
        assert any("đơn vị" in b for b in qc_u["cad_blockers"])

    # Inverted face orientation (signed volume = -8000 mm^3)
    qc_inv = summarize_mesh_qc(bv, bf[:, ::-1])
    assert qc_inv["signed_volume_mm3"] == pytest.approx(-8000.0, abs=1e-9)
    assert qc_inv["positive_signed_volume"] is False
    assert qc_inv["orientation_status"] == "INVERTED_NEGATIVE_VOLUME"
    assert qc_inv["geometry_manifold_ok"] is False
    assert qc_inv["strict_cad_ok"] is False


def test_p2_2_internal_names_and_no_path_or_marker_echo(tmp_path: Path) -> None:
    """AUDIT-V246 P2-2: synthetic filename marker never leaks into summary_dict, export, or copyable errors."""
    marker = "SYNTH_MARKER_XYZ_777"
    bv, bf = _analytic_box(30.0, 25.0, 20.0)
    src_obj = tmp_path / f"{marker}.obj"
    write_mesh(src_obj, bv, bf)

    panel = MeshIOPanel()
    imp = panel.on_import_clicked(src_obj)
    assert imp is not None
    assert marker not in str(imp.summary_dict())
    assert marker not in str(panel.qc_rows())

    out_ply = tmp_path / "exported_out.ply"
    exp = panel.on_export_clicked(out_ply)
    assert exp is not None
    assert marker.encode("ascii") not in out_ply.read_bytes()

    # Missing file with marker MUST NOT echo path/marker in last_error and MUST clear prior QC rows
    missing = tmp_path / f"MISSING_{marker}.obj"
    assert panel.on_import_clicked(missing) is None
    assert panel.last_error is not None
    assert marker not in panel.last_error
    assert str(tmp_path) not in panel.last_error
    assert panel.qc_rows() == []


def test_p2_3_obj_geometry_only_and_posix_backslash_write_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AUDIT-V246 P2-3: OBJ vt/vn tokens ignored (geometry-only); raw backslash output path rejected on POSIX."""
    obj = tmp_path / "geom_only.obj"
    obj.write_text(
        "v 0 0 0\nv 20 0 0\nv 20 20 0\nv 0 20 0\n"
        "f 1/999/99 2/0/0 3/42/34 4/-99/0\n",
        encoding="utf-8",
    )
    v, f = load_mesh(obj, strict=True)
    assert f.shape == (2, 3)
    assert summarize_mesh_qc(v, f)["surface_area_mm2"] == pytest.approx(400.0, abs=1e-9)

    if os.name != "nt":
        cwd_dir = tmp_path / "cwd_sandbox"
        cwd_dir.mkdir()
        monkeypatch.chdir(cwd_dir)
        bv, bf = _analytic_box(20.0, 20.0, 20.0)
        for ext in SUPPORTED_FORMATS:
            win_str = str(PureWindowsPath(tmp_path / f"target{ext}"))
            with pytest.raises(MeshIOError, match="backslashes"):
                write_mesh(win_str, bv, bf)
            with pytest.raises(MeshIOError, match="backslashes"):
                write_mesh(Path(win_str), bv, bf)
        assert list(cwd_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 5. AUDIT-V246R Regression Tests (4 P1 + 2 P2)
# ---------------------------------------------------------------------------
def _si_swap_four_triangles() -> tuple[np.ndarray, np.ndarray]:
    """AUDIT-V246R P1-3 counterexample: source SI=[(0,1)], STL float32 SI=[(2,3)] (delta=0, gained=(2,3))."""
    u = 1e-6
    a = np.array([[0.0, 0.0, 100.0], [20.0, 0.0, 120.0], [0.0, 20.0, 100.0]], dtype=np.float64)
    b = np.array(
        [
            [4.0 + 6.0 * u, 3.0, 104.0 + 4.2 * u],
            [10.0 + 6.0 * u, 3.0, 110.0 + 10.0 * u],
            [4.0 + 6.0 * u, 8.0, 104.0 + 10.0 * u],
        ],
        dtype=np.float64,
    )
    a2 = a + np.array([0.0, 30.0, 0.0], dtype=np.float64)
    b2 = np.array(
        [
            [4.0 + 1.5 * u, 33.0, 104.0 + 2.8 * u],
            [10.0 + 1.5 * u, 33.0, 110.0 + 9.0 * u],
            [4.0 + 1.5 * u, 38.0, 104.0 + 9.0 * u],
        ],
        dtype=np.float64,
    )
    v = np.vstack([a, b, a2, b2])
    f = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=np.int64)
    return v, f


def test_r246_p1_3_stl_si_pair_swap_and_no_si_strict_blocked(tmp_path: Path) -> None:
    """AUDIT-V246R P1-3: block SI pair swap (0,1)->(2,3) even with delta=0, and require SI for strict STL."""
    v, f = _si_swap_four_triangles()
    step = MeshIOStep()
    src = step.inspect_mesh(v, f, strict=True, check_self_intersections=True)
    assert src.qc["self_intersections"] == 1
    assert src.qc["self_intersection_pairs"] == [[0, 1]]

    # Strict STL export MUST fail closed and preserve any existing destination file.
    swap_stl = tmp_path / "swap.stl"
    swap_stl.write_bytes(b"KEEP_PREV")
    with pytest.raises(MeshIOStepError, match="tự giao|roundtrip"):
        step.export_mesh(v, f, swap_stl, strict=True, check_self_intersections=True)
    assert swap_stl.read_bytes() == b"KEEP_PREV"

    # Direct compare_roundtrip proves delta==0, gained==((2,3),), lost==((0,1),), passed==False.
    raw_stl = tmp_path / "raw_swap.stl"
    write_mesh(raw_stl, v, f, strict=True)
    rv, rf = load_mesh(raw_stl, strict=True)
    rel = step.inspect_mesh(rv, rf, strict=True, check_self_intersections=True)
    assert rel.qc["self_intersection_pairs"] == [[2, 3]]
    eq = compare_roundtrip(src, rel, ".stl")
    assert eq.self_intersections_checked is True
    assert eq.self_intersections_delta == 0
    assert eq.self_intersections_gained == ((2, 3),)
    assert eq.self_intersections_lost == ((0, 1),)
    assert eq.self_intersections_preserved is False
    assert eq.passed is False

    # UI / Panel: strict STL with SI unchecked MUST be blocked (never report ĐẠT · Δsi=None for 11 new pairs).
    v1, f1 = _analytic_box(20.0, 20.0, 20.0, origin=(50.0, 0.0, 0.0))
    v2, f2 = _analytic_box(20.0, 20.0, 20.0, origin=(70.000002, 3.0, 4.0))
    vg = np.vstack([v1, v2])
    fg = np.vstack([f1, f2 + len(v1)])
    panel = MeshIOPanel()
    panel.strict_mode = True
    panel.check_self_intersections = False
    strict_no_si = tmp_path / "strict_no_si.stl"
    assert panel.on_export_clicked(strict_no_si, vertices_lps=vg, faces=fg) is None
    assert not strict_no_si.exists()
    assert panel.last_error is not None and "tự giao" in panel.last_error

    # Raw archival STL with SI unchecked MUST NOT report ĐẠT in roundtrip QC row.
    panel.strict_mode = False
    panel.check_self_intersections = False
    raw_no_si = tmp_path / "raw_no_si.stl"
    exp_raw = panel.on_export_clicked(raw_no_si, vertices_lps=vg, faces=fg)
    assert exp_raw is not None
    assert exp_raw.equivalence.self_intersections_checked is False
    assert exp_raw.equivalence.geometry_qc_preserved is False
    rows = dict(panel.qc_rows())
    assert "CHƯA KIỂM TỰ GIAO (si=None)" in rows["Roundtrip QC hình học"]
    assert not rows["Roundtrip QC hình học"].startswith("ĐẠT")


def test_r246_p1_2_failed_import_isolates_source_and_blocks_disposed_closed_switch(tmp_path: Path) -> None:
    """AUDIT-V246R P1-2: failed import cannot fall back to bundle; disposed/closed/unrefreshed switch blocked."""
    bv_a, bf_a = _analytic_box(20.0, 20.0, 20.0, origin=(0.0, 0.0, 0.0))
    bv_m1, bf_m1 = _analytic_box(30.0, 25.0, 20.0, origin=(0.0, 0.0, 0.0))
    bv_m2, bf_m2 = _analytic_box(40.0, 35.0, 25.0, origin=(10.0, 0.0, 0.0))
    # Two-component mesh for MeshA so its face count (24) differs clearly from A.obj (12).
    bv_m1b, bf_m1b = _analytic_box(15.0, 15.0, 15.0, origin=(50.0, 0.0, 0.0))
    mesh_a = MeshData(name="MeshA", vertices_lps=np.vstack([bv_m1, bv_m1b]), faces=np.vstack([bf_m1, bf_m1b + len(bv_m1)]))
    mesh_b = MeshData(name="MeshB", vertices_lps=bv_m2, faces=bf_m2)

    a_obj = tmp_path / "A.obj"
    a_ply = tmp_path / "A.ply"
    write_mesh(a_obj, bv_a, bf_a)

    session = ShellSession(case_id="CASE-A", site_fdi=46, pathway="mandible", workflow_mode="audit")
    session.demo_bundle = type("B", (), {"case_key": "case_a", "case_id": "CASE-A", "meshes": [mesh_a, mesh_b]})()
    panel = MeshIOPanel(session=session)

    # Import A.obj -> export A.ply (must export A.obj's 12 faces, not MeshA's 24 faces).
    assert panel.on_import_clicked(a_obj) is not None
    exp_a = panel.on_export_clicked(a_ply)
    assert exp_a is not None and exp_a.triangles_written == 12
    a_ply_bytes = a_ply.read_bytes()

    # Failed import MUST purge last_import, last_export, qc_rows, and block Export without falling back to bundle!
    assert panel.on_import_clicked(tmp_path / "B_missing.obj") is None
    assert panel.last_import is None
    assert panel.last_export is None
    assert panel.last_qc is None
    assert panel.step.last_import is None
    assert panel.step.last_export is None
    assert panel.qc_rows() == []
    assert panel._source_invalidated is True
    assert panel._has_valid_source() is False
    assert panel.on_export_clicked(a_ply) is None
    assert a_ply.read_bytes() == a_ply_bytes

    # Explicit user re-selection of bundle mesh restores inspect/export.
    panel.select_bundle_mesh(1)
    assert panel._has_valid_source() is True
    assert panel.on_inspect_clicked() is not None

    # Switching demo_bundle from Case A -> Case B without refresh() MUST block BOTH export AND import.
    session.demo_bundle = type("B", (), {"case_key": "case_b", "case_id": "CASE-B", "meshes": [mesh_b]})()
    out_b = tmp_path / "unrefreshed.ply"
    assert panel.on_export_clicked(out_b) is None and not out_b.exists()
    assert panel.on_import_clicked(a_obj) is None and panel.qc_rows() == []

    # After refresh() then close_case(), BOTH export AND import MUST be blocked.
    panel.refresh()
    assert panel.on_import_clicked(a_obj) is not None
    session.close_case()
    assert panel.on_export_clicked(tmp_path / "closed.ply") is None
    assert panel.on_import_clicked(a_obj) is None
    assert panel.qc_rows() == []

    # After dispose(), ALL callbacks MUST be blocked even if a bundle is attached again.
    session.demo_bundle = type("B", (), {"case_key": "case_c", "case_id": "CASE-C", "meshes": [mesh_b]})()
    panel.dispose()
    assert panel.active() is False
    assert panel.on_import_clicked(a_obj) is None
    assert panel.on_export_clicked(tmp_path / "disposed.ply") is None
    assert panel.on_inspect_clicked() is None

    # Direct MeshIOStep clears last_import / last_export on failed calls.
    step = MeshIOStep()
    assert step.import_mesh(a_obj) is not None
    assert step.export_mesh(bv_a, bf_a, tmp_path / "direct_ok.ply") is not None
    with pytest.raises(MeshIOStepError):
        step.import_mesh(tmp_path / "missing_direct.obj")
    assert step.last_import is None
    with pytest.raises(MeshIOStepError):
        step.export_mesh(bv_a, bf_a, tmp_path / "bad_direct.vtk")
    assert step.last_export is None


def test_r246_p1_4_relative_parent_symlink_and_compare_formats_precheck(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V246R P1-4: block relative parent symlinks in write_mesh & MeshIOStep; precheck compare_formats."""
    bv, bf = _analytic_box(20.0, 20.0, 20.0)
    real_dir = tmp_path / "real_target_dir"
    real_dir.mkdir()
    rel_link = tmp_path / "rel_link"
    rel_link.symlink_to(real_dir)
    monkeypatch.chdir(tmp_path)

    step = MeshIOStep()
    for ext in SUPPORTED_FORMATS:
        with pytest.raises(MeshIOError, match="symbolic link"):
            write_mesh(f"rel_link/direct{ext}", bv, bf)
        with pytest.raises(MeshIOError, match="symbolic link"):
            write_mesh(Path("rel_link") / f"direct_p{ext}", bv, bf)
        with pytest.raises(MeshIOStepError, match="symbolic link"):
            step.export_mesh(bv, bf, f"rel_link/step{ext}")
    assert list(real_dir.iterdir()) == []

    # compare_formats pre-validates all 3 destinations before writing STL.
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("SENTINEL_UNTOUCHED", encoding="utf-8")
    out_dir = tmp_path / "cmp_out"
    out_dir.mkdir()
    old_stl = out_dir / "t.stl"
    old_stl.write_bytes(b"KEEP_OLD_STL")
    (out_dir / "t.ply").symlink_to(sentinel)
    with pytest.raises(MeshIOStepError, match="symbolic link"):
        step.compare_formats(bv, bf, out_dir, stem="t")
    assert old_stl.read_bytes() == b"KEEP_OLD_STL"
    assert not (out_dir / "t.obj").exists()
    assert sentinel.read_text(encoding="utf-8") == "SENTINEL_UNTOUCHED"

    # When no prior STL exists and PLY is a symlink, zero files are created.
    out_dir2 = tmp_path / "cmp_out2"
    out_dir2.mkdir()
    (out_dir2 / "fresh.ply").symlink_to(sentinel)
    with pytest.raises(MeshIOStepError, match="symbolic link"):
        step.compare_formats(bv, bf, out_dir2, stem="fresh")
    assert not (out_dir2 / "fresh.stl").exists()
    assert not (out_dir2 / "fresh.obj").exists()
    assert sentinel.read_text(encoding="utf-8") == "SENTINEL_UNTOUCHED"


def test_r246_p1_5_si_backend_failure_purges_stale_qc_and_multi_shell_orientation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V246R P1-5: SI ValueError/TypeError clears stale QC; inverted sub-shell detected despite +total vol."""
    import ivn.mesh_selfint as mesh_selfint

    bv, bf = _analytic_box(30.0, 25.0, 20.0)
    session = ShellSession(case_id="CASE-SI", site_fdi=46, pathway="mandible", workflow_mode="audit")
    session.demo_bundle = type("B", (), {"case_key": "k_si", "case_id": "CASE-SI", "meshes": [MeshData("Box", bv, bf)]})()
    panel = MeshIOPanel(session=session)

    # First establish a passing QC & existing file.
    out_ply = tmp_path / "existing.ply"
    ok_exp = panel.on_export_clicked(out_ply)
    assert ok_exp is not None and ok_exp.reloaded.qc["strict_cad_ok"] is True
    assert len(panel.qc_rows()) > 0
    old_bytes = out_ply.read_bytes()

    # Inject ValueError and malformed (None, 0) into SI backend -> stale QC/table MUST be purged!
    def _raise_val(*_a, **_k):
        raise ValueError("synthetic SI backend error")

    def _bad_ret(*_a, **_k):
        return (None, 0)

    for bad_fn in (_raise_val, _bad_ret):
        monkeypatch.setattr(mesh_selfint, "self_intersections", bad_fn)
        assert panel.on_export_clicked(out_ply) is None
        assert out_ply.read_bytes() == old_bytes
        assert panel.last_error is not None
        assert panel.last_qc is None
        assert panel.qc_rows() == []
        assert panel.on_inspect_clicked() is None
        assert panel.last_error is not None
        assert panel.last_qc is None
        assert panel.qc_rows() == []

    monkeypatch.undo()

    # Two disjoint closed shells: +8000 mm^3 outward at origin, -1000 mm^3 INVERTED at (30, 0, 0) -> total +7000!
    v_big, f_big = _analytic_box(20.0, 20.0, 20.0, origin=(0.0, 0.0, 0.0))
    v_small, f_small = _analytic_box(10.0, 10.0, 10.0, origin=(30.0, 0.0, 0.0))
    mix_v = np.vstack([v_big, v_small])
    mix_f = np.vstack([f_big, f_small[:, ::-1] + len(v_big)])
    qc_mix = summarize_mesh_qc(mix_v, mix_f, check_self_intersections=True)
    assert qc_mix["signed_volume_mm3"] == pytest.approx(7000.0, abs=1e-9)
    assert qc_mix["orientation_status"] == "MIXED_COMPONENT_ORIENTATION"
    assert qc_mix["n_inverted_components"] == 1
    assert qc_mix["positive_signed_volume"] is False
    assert qc_mix["geometry_manifold_ok"] is False
    assert qc_mix["strict_cad_ok"] is False

    step = MeshIOStep()
    with pytest.raises(MeshIOStepError, match="MIXED_COMPONENT_ORIENTATION|đảo"):
        step.inspect_mesh(mix_v, mix_f, strict=True)
    with pytest.raises(MeshIOStepError, match="MIXED_COMPONENT_ORIENTATION|đảo"):
        step.export_mesh(mix_v, mix_f, tmp_path / "mix.ply", strict=True)
    assert not (tmp_path / "mix.ply").exists()

    # Nested shells (40 mm outer +64000, 20 mm inner -8000): orientation MUST be NESTED_OR_UNDETERMINED & cad=False.
    v_out, f_out = _analytic_box(40.0, 40.0, 40.0, origin=(0.0, 0.0, 0.0))
    v_in, f_in = _analytic_box(20.0, 20.0, 20.0, origin=(10.0, 10.0, 10.0))
    nest_v = np.vstack([v_out, v_in])
    nest_f = np.vstack([f_out, f_in[:, ::-1] + len(v_out)])
    qc_nest = summarize_mesh_qc(nest_v, nest_f, check_self_intersections=True)
    assert qc_nest["orientation_status"] == "NESTED_OR_UNDETERMINED"
    assert qc_nest["positive_signed_volume"] is False
    assert qc_nest["strict_cad_ok"] is False


def test_r246_p2_2_spaces_and_source_name_sanitized(tmp_path: Path) -> None:
    """AUDIT-V246R P2-2: filenames with spaces and arbitrary source_name never leak markers."""
    marker = "SYNTH_MARK_246"
    bv, bf = _analytic_box(25.0, 20.0, 15.0)
    panel = MeshIOPanel()

    missing_spaces = tmp_path / f"file {marker} missing.obj"
    assert panel.on_import_clicked(missing_spaces) is None
    assert panel.last_error is not None
    assert marker not in panel.last_error
    assert str(tmp_path) not in panel.last_error

    step = MeshIOStep()
    res = step.inspect_mesh(bv, bf, source_name=f"{marker}.obj")
    assert marker not in str(res.summary_dict())
    assert marker not in str(res.qc_table_rows())
    assert res.source_name == "Mesh_Internal"

    # Prefixed spoofing labels MUST also be sanitized back to Mesh_Internal
    for spoof in (f"ImplantVN_{marker}", f"ImportedMesh_{marker}"):
        r2 = step.inspect_mesh(bv, bf, source_name=spoof)
        assert marker not in str(r2.summary_dict())
        assert marker not in str(r2.qc_table_rows())
        assert r2.source_name == "Mesh_Internal"


# ---------------------------------------------------------------------------
# 6. AUDIT-V246R2 Regression Tests (3 P1 + 1 P2)
# ---------------------------------------------------------------------------
def test_r246r2_p1_2_oserror_long_filename_and_headless_bundle_selection(tmp_path: Path) -> None:
    """AUDIT-V246R2 P1-2: Errno 63 long path cleans state/blocks export; no-Qt select_bundle_mesh validates index."""
    bv_a, bf_a = _analytic_box(20.0, 20.0, 20.0, origin=(0.0, 0.0, 0.0))
    bv_0, bf_0 = _analytic_box(30.0, 30.0, 30.0, origin=(0.0, 0.0, 0.0))
    bv_1, bf_1 = _analytic_box(40.0, 40.0, 40.0, origin=(50.0, 0.0, 0.0))

    a_obj = tmp_path / "A.obj"
    a_ply = tmp_path / "A.ply"
    write_mesh(a_obj, bv_a, bf_a)

    session = ShellSession(case_id="CASE-R2", site_fdi=46, pathway="mandible", workflow_mode="audit")
    session.demo_bundle = type(
        "B",
        (),
        {
            "case_key": "case_r2",
            "case_id": "CASE-R2",
            "meshes": [
                MeshData(name="Mesh0", vertices_lps=bv_0, faces=bf_0),
                MeshData(name="Mesh1", vertices_lps=bv_1, faces=bf_1),
            ],
        },
    )()
    panel = MeshIOPanel(session=session)

    # Establish valid export from A.obj
    assert panel.on_import_clicked(a_obj) is not None
    assert panel.on_export_clicked(a_ply) is not None
    a_ply_bytes = a_ply.read_bytes()

    # Overlong filename (256 * 'a' + '.obj') triggers OSError Errno 63 -> MUST convert to MeshIOError & purge state!
    long_import = tmp_path / ("a" * 256 + ".obj")
    assert panel.on_import_clicked(long_import) is None
    assert panel.last_error is not None
    assert panel.last_import is None and panel.last_export is None and panel.last_qc is None
    assert panel.step.last_import is None and panel.step.last_export is None
    assert panel.qc_rows() == []
    assert panel._source_invalidated is True
    assert panel._has_valid_source() is False
    assert panel.on_export_clicked(a_ply) is None
    assert a_ply.read_bytes() == a_ply_bytes

    # Overlong output filename on export MUST also fail closed & clear stale QC!
    assert panel.select_bundle_mesh(1) is True
    assert panel.on_inspect_clicked() is not None and len(panel.qc_rows()) > 0
    long_export = tmp_path / ("b" * 256 + ".stl")
    assert panel.on_export_clicked(long_export) is None
    assert panel.last_error is not None and panel.last_qc is None and panel.qc_rows() == []

    # Out-of-range headless select_bundle_mesh(-1 / 2) MUST fail closed & NOT fall back to index 0!
    assert panel.on_import_clicked(tmp_path / "missing.obj") is None
    for bad_idx in (-1, 2, 99, True):
        assert panel.select_bundle_mesh(bad_idx) is False  # type: ignore[arg-type]
        assert panel._source_invalidated is True
        assert panel._has_valid_source() is False
        assert panel.on_export_clicked(a_ply) is None
        assert a_ply.read_bytes() == a_ply_bytes

    # Valid headless select_bundle_mesh(1) MUST export Mesh1 (40x40x40), NOT Mesh0 (30x30x30)!
    assert panel.select_bundle_mesh(1) is True
    out_m1 = tmp_path / "mesh1.ply"
    exp_m1 = panel.on_export_clicked(out_m1)
    assert exp_m1 is not None
    assert exp_m1.reloaded.qc["signed_volume_mm3"] == pytest.approx(64000.0, abs=1e-6)
    np.testing.assert_array_equal(exp_m1.reloaded.vertices_lps, bv_1)


def test_r246r2_p1_3_strict_stl_requires_verify_roundtrip_and_check_patch(tmp_path: Path) -> None:
    """AUDIT-V246R2 P1-3: strict=True STL rejects verify_roundtrip=False and self_intersection_check_patch=False."""
    step = MeshIOStep()
    v_swap, f_swap = _si_swap_four_triangles()
    stl_noverify = tmp_path / "strict_no_verify.stl"
    stl_noverify.write_bytes(b"KEEP_ORIG")
    with pytest.raises(MeshIOStepError, match="verify_roundtrip"):
        step.export_mesh(
            v_swap,
            f_swap,
            stl_noverify,
            strict=True,
            verify_roundtrip=False,
            check_self_intersections=True,
        )
    assert stl_noverify.read_bytes() == b"KEEP_ORIG"

    # Coplanar overlap after float32 rounding (outer z=100, inner z=100.000001 -> 15 mm^2 overlap in float32).
    v_cop = np.array(
        [
            [0.0, 0.0, 100.0],
            [20.0, 0.0, 100.0],
            [0.0, 20.0, 100.0],
            [4.0, 3.0, 100.000001],
            [10.0, 3.0, 100.000001],
            [4.0, 8.0, 100.000001],
        ],
        dtype=np.float64,
    )
    f_cop = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    stl_nopatch = tmp_path / "strict_no_patch.stl"
    with pytest.raises(MeshIOStepError, match="self_intersection_check_patch"):
        step.export_mesh(
            v_cop,
            f_cop,
            stl_nopatch,
            strict=True,
            verify_roundtrip=True,
            check_self_intersections=True,
            self_intersection_check_patch=False,
        )
    assert not stl_nopatch.exists()

    # With strict=True defaults (check_patch=True), coplanar float32 overlap is detected and blocked!
    stl_patch = tmp_path / "strict_patch.stl"
    with pytest.raises(MeshIOStepError, match="tự giao|roundtrip"):
        step.export_mesh(v_cop, f_cop, stl_patch, strict=True)
    assert not stl_patch.exists()


def test_r246r2_p1_5_nested_bbox_inverted_shell_strict_blocked_and_si_consistency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V246R2 P1-5: strict=True blocks unresolved negative shell in all 3 formats; reject inconsistent SI."""
    import ivn.mesh_selfint as mesh_selfint

    # Exact AUDIT-V246R2 counterexample: rotated 20mm cube (R = 2/3 J - I) + disjoint inverted 10mm cube inside its AABB!
    v_big, f_big = _analytic_box(20.0, 20.0, 20.0, origin=(-10.0, -10.0, -10.0))
    rot = (2.0 / 3.0) * np.ones((3, 3), dtype=np.float64) - np.eye(3, dtype=np.float64)
    v_big_rot = (rot @ v_big.T).T
    v_small, f_small = _analytic_box(10.0, 10.0, 10.0, origin=(-16.5, 6.5, 6.5))
    v_two = np.vstack([v_big_rot, v_small])
    f_two = np.vstack([f_big, f_small[:, ::-1] + len(v_big_rot)])

    qc = summarize_mesh_qc(v_two, f_two, check_self_intersections=True)
    assert qc["orientation_status"] == "NESTED_OR_UNDETERMINED"
    assert qc["n_inverted_components"] == 1
    assert qc["strict_cad_ok"] is False

    step = MeshIOStep()
    for ext in SUPPORTED_FORMATS:
        out = tmp_path / f"nested_inv{ext}"
        out.write_bytes(b"KEEP_PRIOR")
        with pytest.raises(MeshIOStepError, match="vỏ thể tích âm|NESTED_OR_UNDETERMINED"):
            step.export_mesh(v_two, f_two, out, strict=True)
        assert out.read_bytes() == b"KEEP_PRIOR"
        # Raw archival (strict=False) still succeeds with warning and cad=False
        raw_out = tmp_path / f"nested_inv_raw{ext}"
        raw_res = step.export_mesh(v_two, f_two, raw_out, strict=False)
        assert raw_res.reloaded.qc["strict_cad_ok"] is False

    # Strict validation of SI backend tuple consistency + catching OSError/OverflowError in panel
    bv, bf = _analytic_box(25.0, 20.0, 15.0)
    session = ShellSession(case_id="CASE-SI2", site_fdi=46, pathway="mandible", workflow_mode="audit")
    session.demo_bundle = type("B", (), {"case_key": "k_si2", "case_id": "CASE-SI2", "meshes": [MeshData("Box", bv, bf)]})()
    panel = MeshIOPanel(session=session)
    out_ok = tmp_path / "ok.ply"
    assert panel.on_export_clicked(out_ok) is not None and len(panel.qc_rows()) > 0
    ok_bytes = out_ok.read_bytes()

    inconsistent_probes = [
        lambda *_a, **_k: (0, 0, np.array([[0, 1]], dtype=np.int64)),
        lambda *_a, **_k: (1, 0, np.empty((0, 2), dtype=np.int64)),
        lambda *_a, **_k: (1, 0, np.array([[0, 0]], dtype=np.int64)),
        lambda *_a, **_k: (1, 0, np.array([[0, 999]], dtype=np.int64)),
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("synthetic OS error")),
        lambda *_a, **_k: (_ for _ in ()).throw(OverflowError("synthetic overflow")),
    ]
    for bad_fn in inconsistent_probes:
        monkeypatch.setattr(mesh_selfint, "self_intersections", bad_fn)
        with pytest.raises(MeshError):
            summarize_mesh_qc(bv, bf, check_self_intersections=True)
        assert panel.on_export_clicked(out_ok) is None
        assert out_ok.read_bytes() == ok_bytes
        assert panel.last_error is not None and panel.last_qc is None and panel.qc_rows() == []
        assert panel.on_inspect_clicked() is None
        assert panel.last_error is not None and panel.last_qc is None and panel.qc_rows() == []


def test_r246r2_p2_3_pure_posix_path_backslashes_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AUDIT-V246R2 P2-3: PurePosixPath containing Windows backslashes MUST fail closed on POSIX."""
    if os.name == "nt":
        pytest.skip("POSIX-only backslash rejection check")
    cwd_dir = tmp_path / "pure_posix_cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    bv, bf = _analytic_box(20.0, 20.0, 20.0)
    step = MeshIOStep()
    for ext in SUPPORTED_FORMATS:
        bad_pp = PurePosixPath(rf"C:\Windows\out_pure{ext}")
        with pytest.raises(MeshIOError, match="backslashes"):
            write_mesh(bad_pp, bv, bf)
        with pytest.raises(MeshIOStepError):
            step.export_mesh(bv, bf, bad_pp)
    assert list(cwd_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 7. AUDIT-V246R3 Regression Tests (P1-5a, P1-5b, P1-2, P2-2)
# ---------------------------------------------------------------------------
def test_r246r3_p1_5a_inverted_closed_shell_plus_open_triangle_blocked_strict(tmp_path: Path) -> None:
    """AUDIT-V246R3 P1-5a: open triangle MUST NOT hide inverted closed shell(s) in strict mode."""
    tri_v = np.array([[50.0, 0.0, 0.0], [55.0, 0.0, 0.0], [50.0, 5.0, 0.0]], dtype=np.float64)
    tri_f = np.array([[0, 1, 2]], dtype=np.int64)

    # Case 1: rotated 20mm outward cube (+8000) + inverted 10mm cube (-1000, nested AABB) + detached open triangle
    v_big, f_big = _analytic_box(20.0, 20.0, 20.0, origin=(-10.0, -10.0, -10.0))
    rot = (2.0 / 3.0) * np.ones((3, 3), dtype=np.float64) - np.eye(3, dtype=np.float64)
    v_big_rot = (rot @ v_big.T).T
    v_small, f_small = _analytic_box(10.0, 10.0, 10.0, origin=(-16.5, 6.5, 6.5))
    v_mix_open = np.vstack([v_big_rot, v_small, tri_v])
    f_mix_open = np.vstack([f_big, f_small[:, ::-1] + len(v_big_rot), tri_f + len(v_big_rot) + len(v_small)])

    # Case 2: single inverted 20mm cube (-8000) + detached open triangle
    v_inv, f_inv = _analytic_box(20.0, 20.0, 20.0, origin=(0.0, 0.0, 0.0))
    v_inv_open = np.vstack([v_inv, tri_v])
    f_inv_open = np.vstack([f_inv[:, ::-1], tri_f + len(v_inv)])

    panel = MeshIOPanel()
    step = MeshIOStep()
    for tag, (mv, mf) in (("two_plus_tri", (v_mix_open, f_mix_open)), ("inv_plus_tri", (v_inv_open, f_inv_open))):
        qc = summarize_mesh_qc(mv, mf, check_self_intersections=True)
        assert qc["orientation_status"] == "OPEN_WITH_INVERTED_CLOSED_COMPONENT"
        assert qc["n_inverted_components"] == 1
        assert qc["strict_cad_ok"] is False
        for ext in SUPPORTED_FORMATS:
            out = tmp_path / f"{tag}{ext}"
            out.write_bytes(b"KEEP_EXISTING")
            assert panel.on_export_clicked(out, vertices_lps=mv, faces=mf) is None
            assert out.read_bytes() == b"KEEP_EXISTING"
            with pytest.raises(MeshIOStepError):
                step.export_mesh(mv, mf, out, strict=True)
            assert out.read_bytes() == b"KEEP_EXISTING"
        # Raw archival (strict=False) still succeeds with cad=False and warning
        raw_res = step.export_mesh(mv, mf, tmp_path / f"{tag}_raw.ply", strict=False)
        assert raw_res.reloaded.qc["strict_cad_ok"] is False
        assert raw_res.reloaded.qc["n_inverted_components"] == 1

    # Positive control: outward 20mm cube (+8000) + detached open triangle has 0 inverted closed shells -> allowed
    v_pos_open = np.vstack([v_inv, tri_v])
    f_pos_open = np.vstack([f_inv, tri_f + len(v_inv)])
    qc_pos = summarize_mesh_qc(v_pos_open, f_pos_open, check_self_intersections=True)
    assert qc_pos["orientation_status"] == "OPEN_UNVERIFIED"
    assert qc_pos["n_inverted_components"] == 0
    ok_res = step.export_mesh(v_pos_open, f_pos_open, tmp_path / "pos_open.ply", strict=True)
    assert ok_res.reloaded.qc["n_inverted_components"] == 0


def test_r246r3_p1_5b_selfint_tuple_length_coplanar_and_bool_pairs_strictly_validated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V246R3 P1-5b: enforce exact 3-tuple, non-neg int coplanar <= C(F,2), and no bool in pairs."""
    import ivn.mesh_selfint as mesh_selfint

    bv, bf = _analytic_box(20.0, 20.0, 20.0, origin=(0.0, 0.0, 0.0))
    empty_pairs = np.empty((0, 2), dtype=np.int64)

    # All 6 malformed return values from AUDIT-V246R3 (12 faces -> C(12,2)=66, so 67 exceeds max)
    bad_returns = [
        (0, -1, empty_pairs),
        (0, None, empty_pairs),
        (0, False, empty_pairs),
        (0, 1.5, empty_pairs),
        (0, 67, empty_pairs),
        (0, 0, empty_pairs, False),
        (False, 0, empty_pairs),
        (1, 0, [[False, 1]]),
        (1, 0, [[True, 2]]),
        (1, 0, np.array([[False, 1]], dtype=object)),
    ]
    for ret in bad_returns:
        monkeypatch.setattr(mesh_selfint, "self_intersections", lambda *_a, _r=ret, **_k: _r)
        with pytest.raises(MeshError):
            summarize_mesh_qc(bv, bf, check_self_intersections=True)

    # Valid coplanar candidate count (0, 6, E) on 12-face cube MUST still pass!
    monkeypatch.setattr(mesh_selfint, "self_intersections", lambda *_a, **_k: (0, 6, empty_pairs))
    qc_ok = summarize_mesh_qc(bv, bf, check_self_intersections=True)
    assert qc_ok["self_intersections"] == 0 and qc_ok["strict_cad_ok"] is True

    # Reload-only fault (0, -1, E) on grazing cubes MUST block STL overwrite & clear stale QC
    v1, f1 = _analytic_box(20.0, 20.0, 20.0, origin=(50.0, 0.0, 0.0))
    v2, f2 = _analytic_box(20.0, 20.0, 20.0, origin=(70.000002, 3.0, 4.0))
    vg = np.vstack([v1, v2])
    fg = np.vstack([f1, f2 + len(v1)])
    call_iter = iter([(0, 0, empty_pairs), (0, -1, empty_pairs)])
    monkeypatch.setattr(mesh_selfint, "self_intersections", lambda *_a, **_k: next(call_iter))
    panel = MeshIOPanel()
    stl_target = tmp_path / "grazing_reload_fault.stl"
    stl_target.write_bytes(b"PRIOR_STL")
    assert panel.on_export_clicked(stl_target, vertices_lps=vg, faces=fg) is None
    assert stl_target.read_bytes() == b"PRIOR_STL"
    assert panel.last_error is not None and panel.last_qc is None and panel.qc_rows() == []

    # Bool inside list [[False, 1]] at source on coplanar pair MUST NOT coerce to [[0, 1]]!
    v_cop = np.array(
        [
            [0.0, 0.0, 100.0], [20.0, 0.0, 100.0], [0.0, 20.0, 100.0],
            [4.0, 3.0, 100.000001], [10.0, 3.0, 100.000001], [4.0, 8.0, 100.000001],
        ],
        dtype=np.float64,
    )
    f_cop = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    monkeypatch.setattr(mesh_selfint, "self_intersections", lambda *_a, **_k: (1, 0, [[False, 1]]))
    cop_target = tmp_path / "bool_pair.stl"
    assert panel.on_export_clicked(cop_target, vertices_lps=v_cop, faces=f_cop) is None
    assert not cop_target.exists()


def test_r246r3_p1_2_direct_step_import_clears_all_and_panel_export_error_clears_export_path(tmp_path: Path) -> None:
    """AUDIT-V246R3 P1-2: direct step.import_mesh clears last_export/last_qc; panel export error clears export_path_edit."""
    bv, bf = _analytic_box(20.0, 20.0, 20.0, origin=(0.0, 0.0, 0.0))
    a_obj = tmp_path / "A.obj"
    b_ply = tmp_path / "B.ply"
    write_mesh(a_obj, bv, bf)

    step = MeshIOStep()
    assert step.import_mesh(a_obj) is not None
    old_exp = step.export_mesh(bv, bf, b_ply)
    assert step.last_export is old_exp and step.last_qc is not None

    # Failed direct import (Errno 63 long path) MUST clear last_import, last_export AND last_qc!
    with pytest.raises(MeshIOStepError):
        step.import_mesh(tmp_path / ("a" * 256 + ".obj"))
    assert step.last_import is None
    assert step.last_export is None
    assert step.last_qc is None

    # Panel export failure (overlong export path) MUST clear export_path_edit, last_export, last_qc & qc_rows!
    class _FakeLineEdit:
        def __init__(self, text: str = "") -> None:
            self.text = text

        def setText(self, val: str) -> None:
            self.text = str(val)

        def clear(self) -> None:
            self.text = ""

    panel = MeshIOPanel()
    panel.export_path_edit = _FakeLineEdit(str(tmp_path / ("b" * 256 + ".stl")))
    assert panel.on_import_clicked(a_obj) is not None and len(panel.qc_rows()) > 0
    assert panel.on_export_clicked() is None
    assert panel.last_error is not None
    assert panel.last_export is None
    assert panel.last_qc is None
    assert panel.qc_rows() == []
    assert panel.export_path_edit.text == ""


def test_r246r3_p2_2_spoofed_zero_unicode_and_unissued_source_names_blocked(tmp_path: Path) -> None:
    """AUDIT-V246R3 P2-2: reject 000, fullwidth Unicode digits, and unissued dynamic labels."""
    bv, bf = _analytic_box(25.0, 20.0, 15.0)
    step = MeshIOStep()

    for spoof in (
        "ImplantVN_ImportedMesh_PLY_000_ESTIMATED",
        "ImportedMesh_STL_１２３",
        "ImportedMesh_STL_000",
        "ImportedMesh_STL_001",  # never issued by this step instance!
    ):
        res = step.inspect_mesh(bv, bf, source_name=spoof)
        assert res.source_name == "Mesh_Internal"
        assert spoof not in str(res.summary_dict())
        assert spoof not in str(res.qc_table_rows())

    # Real import issues ASCII label >= 001 that IS trusted by the same step instance.
    a_obj = tmp_path / "real_import.obj"
    write_mesh(a_obj, bv, bf)
    imp = step.import_mesh(a_obj)
    assert imp.source_name == "ImportedMesh_OBJ_001"
    exp = step.export_mesh(bv, bf, tmp_path / "reexport.ply", source_name=imp.source_name)
    assert exp.source.source_name == "ImportedMesh_OBJ_001"
    assert exp.reloaded.source_name == "ImportedMesh_OBJ_001_PLY"
