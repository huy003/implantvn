"""Comprehensive synthetic/analytical tests for ivn/mesh_io.py (A1-04). 100% SYNTHETIC."""
from __future__ import annotations

import struct
from pathlib import Path, PureWindowsPath

import numpy as np
import pytest

from ivn.mesh_io import MeshIOError, load_and_qc_mesh, load_mesh
from ivn.mesh_qc import check_mesh, check_units


def _analytic_box(
    dx: float = 40.0,
    dy: float = 30.0,
    dz: float = 20.0,
    origin: tuple[float, float, float] = (-20.0, -15.0, -10.0),
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """Return closed box (vertices[8,3], tri_faces[12,3], quad_faces[6,4]) in mm."""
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
    quads = [
        (0, 3, 2, 1),  # bottom z = oz
        (4, 5, 6, 7),  # top z = oz + dz
        (0, 1, 5, 4),  # y = oy
        (2, 3, 7, 6),  # y = oy + dy
        (0, 4, 7, 3),  # x = ox
        (1, 2, 6, 5),  # x = ox + dx
    ]
    tris = []
    for a, b, c, d in quads:
        tris.append((a, b, c))
        tris.append((a, c, d))
    return v, np.asarray(tris, dtype=np.int64), quads


def _surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())


def _write_stl_ascii(path: Path, vertices: np.ndarray, faces: np.ndarray, name: str = "box") -> None:
    lines = [f"solid {name}"]
    for i0, i1, i2 in faces:
        p0, p1, p2 = vertices[i0], vertices[i1], vertices[i2]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm > 0:
            n = n / norm
        lines.append(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        lines.append("    outer loop")
        for p in (p0, p1, p2):
            lines.append(f"      vertex {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_stl_binary(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    header_prefix: bytes = b"BINARY STL",
) -> None:
    header = header_prefix.ljust(80, b"\x00")[:80]
    chunks = [header, struct.pack("<I", len(faces))]
    for i0, i1, i2 in faces:
        p0, p1, p2 = vertices[i0], vertices[i1], vertices[i2]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm > 0:
            n = n / norm
        chunks.append(struct.pack("<3f", *n.astype(np.float32)))
        for p in (p0, p1, p2):
            chunks.append(struct.pack("<3f", *p.astype(np.float32)))
        chunks.append(struct.pack("<H", 0))
    path.write_bytes(b"".join(chunks))


def _write_ply_ascii(
    path: Path,
    vertices: np.ndarray,
    faces: list[tuple[int, ...]] | np.ndarray,
) -> None:
    header = [
        "ply",
        "format ascii 1.0",
        "comment synthetic analytic box",
        f"element vertex {len(vertices)}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    body = [f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in vertices]
    for f in faces:
        body.append(f"{len(f)} " + " ".join(str(int(idx)) for idx in f))
    path.write_text("\n".join(header + body) + "\n", encoding="utf-8")


def _write_ply_binary(
    path: Path,
    vertices: np.ndarray,
    faces: list[tuple[int, ...]] | np.ndarray,
    endian: str = "<",
    with_extra_vertex_props: bool = False,
) -> None:
    fmt = "binary_little_endian" if endian == "<" else "binary_big_endian"
    header = [
        "ply",
        f"format {fmt} 1.0",
        f"element vertex {len(vertices)}",
        "property double x",
        "property double y",
        "property double z",
    ]
    if with_extra_vertex_props:
        header.extend(["property uchar red", "property uchar green", "property uchar blue"])
    header.extend(
        [
            f"element face {len(faces)}",
            "property list uchar int vertex_indices",
            "end_header",
        ]
    )
    chunks = [("\n".join(header) + "\n").encode("utf-8")]
    for idx, v in enumerate(vertices):
        chunks.append(struct.pack(f"{endian}3d", float(v[0]), float(v[1]), float(v[2])))
        if with_extra_vertex_props:
            chunks.append(struct.pack("3B", idx * 10, 128, 255))
    for f in faces:
        chunks.append(struct.pack(f"{endian}B{len(f)}i", len(f), *(int(i) for i in f)))
    path.write_bytes(b"".join(chunks))


def _assert_box_matches(
    v: np.ndarray,
    f: np.ndarray,
    expected_v: np.ndarray,
    *,
    expected_area: float = 5200.0,
    exact_vertex_order: bool = True,
) -> None:
    assert isinstance(v, np.ndarray) and isinstance(f, np.ndarray)
    assert v.dtype == np.float64 and f.dtype == np.int64
    assert v.shape == (8, 3) and f.shape == (12, 3)
    assert np.all(np.isfinite(v))
    assert int(f.min()) == 0 and int(f.max()) == 7

    if exact_vertex_order:
        np.testing.assert_allclose(v, expected_v, atol=1e-6)
    else:
        np.testing.assert_allclose(
            np.sort(v.view([("", float)] * 3), axis=0).view(float).reshape(-1, 3),
            np.sort(expected_v.view([("", float)] * 3), axis=0).view(float).reshape(-1, 3),
            atol=1e-6,
        )

    assert _surface_area(v, f) == pytest.approx(expected_area, rel=1e-6, abs=1e-6)
    assert check_units(v) == "mm"
    qc = check_mesh(v, f)
    assert qc["n_vertices"] == 8
    assert qc["n_faces"] == 12
    assert qc["degenerate_faces"] == 0
    assert qc["non_manifold_edges"] == 0
    assert qc["bbox_mm"]["min"] == pytest.approx([-20.0, -15.0, -10.0])
    assert qc["bbox_mm"]["max"] == pytest.approx([20.0, 15.0, 10.0])
    assert qc["bbox_mm"]["size"] == pytest.approx([40.0, 30.0, 20.0])
    assert qc["ok"] is True


def test_roundtrip_stl_ascii_and_binary_including_solid_header_trap(tmp_path: Path) -> None:
    expected_v, expected_f, _ = _analytic_box(40.0, 30.0, 20.0)

    ascii_path = tmp_path / "box_ascii.stl"
    _write_stl_ascii(ascii_path, expected_v, expected_f)
    v_a, f_a = load_mesh(ascii_path)
    _assert_box_matches(v_a, f_a, expected_v, exact_vertex_order=False)

    bin_path = tmp_path / "box_bin.stl"
    _write_stl_binary(bin_path, expected_v, expected_f)
    v_b, f_b = load_mesh(bin_path)
    _assert_box_matches(v_b, f_b, expected_v, exact_vertex_order=False)

    # Classic trap: binary STL whose 80-byte header starts with b"solid "
    trap_path = tmp_path / "box_solid_trap.stl"
    _write_stl_binary(trap_path, expected_v, expected_f, header_prefix=b"solid binary trap exported")
    v_t, f_t = load_mesh(trap_path)
    _assert_box_matches(v_t, f_t, expected_v, exact_vertex_order=False)


def test_roundtrip_ply_ascii_and_binary_both_endiannesses(tmp_path: Path) -> None:
    expected_v, expected_f, quads = _analytic_box(40.0, 30.0, 20.0)

    ply_ascii = tmp_path / "box_ascii.ply"
    _write_ply_ascii(ply_ascii, expected_v, expected_f)
    v_a, f_a = load_mesh(ply_ascii)
    _assert_box_matches(v_a, f_a, expected_v)

    # Quad fan triangulation in PLY
    ply_quad = tmp_path / "box_quads.ply"
    _write_ply_ascii(ply_quad, expected_v, quads)
    v_q, f_q = load_mesh(ply_quad)
    _assert_box_matches(v_q, f_q, expected_v)

    ply_le = tmp_path / "box_le.ply"
    _write_ply_binary(ply_le, expected_v, expected_f, endian="<", with_extra_vertex_props=True)
    v_le, f_le = load_mesh(ply_le)
    _assert_box_matches(v_le, f_le, expected_v)

    ply_be = tmp_path / "box_be.ply"
    _write_ply_binary(ply_be, expected_v, expected_f, endian=">", with_extra_vertex_props=False)
    v_be, f_be = load_mesh(ply_be)
    _assert_box_matches(v_be, f_be, expected_v)


def test_roundtrip_obj_variants_and_quad_triangulation(tmp_path: Path) -> None:
    expected_v, _, quads = _analytic_box(40.0, 30.0, 20.0)

    # OBJ with comments, mtllib, vt/vn, v/vt/vn, v//vn, negative indices, and quads
    lines = [
        "# synthetic box",
        "mtllib box.mtl",
        "o AnalyticBox",
    ]
    for vx, vy, vz in expected_v:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    lines.extend(["vt 0.0 0.0", "vn 0.0 0.0 1.0", "usemtl default", "s off"])
    for idx, (a, b, c, d) in enumerate(quads):
        if idx == 0:
            # v/vt/vn
            lines.append(f"f {a + 1}/1/1 {b + 1}/1/1 {c + 1}/1/1 {d + 1}/1/1")
        elif idx == 1:
            # v//vn
            lines.append(f"f {a + 1}//1 {b + 1}//1 {c + 1}//1 {d + 1}//1")
        elif idx == 2:
            # negative 1-based indices
            n = len(expected_v)
            lines.append(f"f {a - n} {b - n} {c - n} {d - n}")
        else:
            lines.append(f"f {a + 1} {b + 1} {c + 1} {d + 1}")

    obj_path = tmp_path / "box.obj"
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    v, f = load_mesh(obj_path)
    _assert_box_matches(v, f, expected_v)


def test_load_and_qc_mesh_integration_and_no_unit_scaling(tmp_path: Path) -> None:
    expected_v, expected_f, _ = _analytic_box(40.0, 30.0, 20.0)
    stl_path = tmp_path / "BOX_UPPER.STL"
    _write_stl_binary(stl_path, expected_v, expected_f)

    v, f, qc = load_and_qc_mesh(stl_path)
    assert v.shape == (8, 3) and v.dtype == np.float64
    assert f.shape == (12, 3) and f.dtype == np.int64
    assert qc["ok"] is True
    assert qc["n_vertices"] == 8
    assert qc["n_faces"] == 12
    assert qc["bbox_mm"]["size"] == pytest.approx([40.0, 30.0, 20.0])

    # Verify NEVER auto-converts units (0.04 x 0.03 x 0.02 stays 0.04 x 0.03 x 0.02)
    meter_v, meter_f, _ = _analytic_box(0.04, 0.03, 0.02, origin=(0.0, 0.0, 0.0))
    meter_ply = tmp_path / "meter_box.ply"
    _write_ply_ascii(meter_ply, meter_v, meter_f)
    loaded_v, _ = load_mesh(meter_ply)
    assert loaded_v.max(axis=0) == pytest.approx([0.04, 0.03, 0.02])


def test_windows_style_paths_and_pure_windows_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_v, expected_f, _ = _analytic_box(40.0, 30.0, 20.0)
    sub = tmp_path / "patient_dir"
    sub.mkdir()
    obj_file = sub / "scan.OBJ"
    _write_ply_ascii(sub / "scan.PLY", expected_v, expected_f)
    lines = [f"v {x} {y} {z}" for x, y, z in expected_v]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in expected_f]
    obj_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # PureWindowsPath wrapping tmp_path
    wp = PureWindowsPath(sub / "scan.PLY")
    v1, f1 = load_mesh(wp)
    _assert_box_matches(v1, f1, expected_v)

    # Backslash string path (relative under cwd)
    monkeypatch.chdir(tmp_path)
    v2, f2 = load_mesh(r"patient_dir\scan.OBJ")
    _assert_box_matches(v2, f2, expected_v)

    # Non-existent Windows drive path fails closed with MeshIOError (not TypeError)
    with pytest.raises(MeshIOError):
        load_mesh(PureWindowsPath(r"C:\nonexistent\clinic\mesh.stl"))


def test_fail_closed_on_invalid_and_corrupt_files(tmp_path: Path) -> None:
    expected_v, expected_f, _ = _analytic_box()

    # Missing, directory, empty string, unsupported extension
    with pytest.raises(MeshIOError):
        load_mesh(tmp_path / "missing.stl")
    with pytest.raises(MeshIOError):
        load_mesh(tmp_path)
    with pytest.raises(MeshIOError):
        load_mesh("   ")
    bad_ext = tmp_path / "mesh.off"
    bad_ext.write_text("OFF\n", encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(bad_ext)

    # Empty files
    for ext in (".stl", ".ply", ".obj"):
        empty = tmp_path / f"empty{ext}"
        empty.write_bytes(b"")
        with pytest.raises(MeshIOError):
            load_mesh(empty)

    # STL: truncated binary, 0-triangle binary, NaN vertex, truncated ASCII
    bin_stl = tmp_path / "trunc.stl"
    _write_stl_binary(bin_stl, expected_v, expected_f)
    raw = bin_stl.read_bytes()
    bin_stl.write_bytes(raw[:-10])
    with pytest.raises(MeshIOError):
        load_mesh(bin_stl)

    zero_stl = tmp_path / "zero.stl"
    zero_stl.write_bytes(b"zero" + b"\x00" * 76 + struct.pack("<I", 0))
    with pytest.raises(MeshIOError):
        load_mesh(zero_stl)

    nan_v = expected_v.copy()
    nan_v[0, 1] = np.nan
    nan_stl = tmp_path / "nan.stl"
    _write_stl_binary(nan_stl, nan_v, expected_f, header_prefix=b"solid nan trap")
    with pytest.raises(MeshIOError):
        load_mesh(nan_stl)

    trunc_ascii_stl = tmp_path / "trunc_ascii.stl"
    trunc_ascii_stl.write_text(
        "solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n",
        encoding="utf-8",
    )
    with pytest.raises(MeshIOError):
        load_mesh(trunc_ascii_stl)

    # PLY: missing end_header, truncated binary, out-of-bounds index, NaN
    no_end_ply = tmp_path / "no_end.ply"
    no_end_ply.write_text("ply\nformat ascii 1.0\nelement vertex 3\n", encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(no_end_ply)

    trunc_bin_ply = tmp_path / "trunc_bin.ply"
    _write_ply_binary(trunc_bin_ply, expected_v, expected_f, endian="<")
    trunc_bin_ply.write_bytes(trunc_bin_ply.read_bytes()[:-5])
    with pytest.raises(MeshIOError):
        load_mesh(trunc_bin_ply)

    oob_ply = tmp_path / "oob.ply"
    _write_ply_ascii(oob_ply, expected_v, [(0, 1, 99)])
    with pytest.raises(MeshIOError):
        load_mesh(oob_ply)

    nan_ply = tmp_path / "nan.ply"
    _write_ply_ascii(nan_ply, nan_v, expected_f)
    with pytest.raises(MeshIOError):
        load_mesh(nan_ply)

    # OBJ: zero faces, zero-index, out-of-bounds negative index, Inf coord, malformed face
    no_face_obj = tmp_path / "no_face.obj"
    no_face_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n", encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(no_face_obj)

    zero_idx_obj = tmp_path / "zero_idx.obj"
    zero_idx_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n", encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(zero_idx_obj)

    neg_oob_obj = tmp_path / "neg_oob.obj"
    neg_oob_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -1 -2 -4\n", encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(neg_oob_obj)

    inf_obj = tmp_path / "inf.obj"
    inf_obj.write_text("v 0 0 0\nv inf 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(inf_obj)

    bad_face_obj = tmp_path / "bad_face.obj"
    bad_face_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/bad/1 2 3\n", encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(bad_face_obj)
