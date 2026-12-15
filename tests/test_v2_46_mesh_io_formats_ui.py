"""V2-46 (BSP-M8-01): Analytic, adversarial & headless UI tests for multi-format STL/PLY/OBJ Mesh IO + QC.

100% synthetic / analytic ground truth (no patient data, no dependency on sample bundles).
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path, PureWindowsPath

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
