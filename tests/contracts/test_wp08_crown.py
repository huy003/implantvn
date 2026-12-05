"""Contract WP-08 / A5-03 (virtual crown & static contact analysis) + phantom unit tests.

100% SYNTHETIC — NOT patient data.

Contract tests for ``ivn.crown`` are marked ``@pytest.mark.xfail(strict=True)``
until WP A5-03b implements ``ivn/crown.py``. When A5-03b is complete, remove the
``xfail`` markers (``strict=True`` converts XPASS into a reminder failure).

All thresholds and tolerances below marked ``THAM_SO_MO`` are SYNTHETIC test
parameters ONLY — NOT clinical thresholds. Final clinical tolerances and size
bounds must be reviewed and approved by Technical Lead / clinician.
"""
from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn.crown import (
    ContactResult,
    CrownAnalysisResult,
    CrownError,
    VirtualCrownSpec,
    analyze_crown_contacts,
    generate_virtual_crown,
    signed_distance_mesh_to_mesh,
)
from ivn.frames import apply, assert_rigid
from ivn.geom import phantom_crown as PC
from ivn.mesh_io import load_mesh
from ivn.mesh_qc import check_mesh, check_units

# THAM_SO_MO: synthetic test parameters ONLY (NOT clinical thresholds).
THAM_SO_MO_SIGNED_DISTANCE_TOL_MM = 0.05
THAM_SO_MO_CONTACT_TOL_MM = 0.10
THAM_SO_MO_MIN_CROWN_SIZE_MM = 3.0
THAM_SO_MO_MAX_CROWN_SIZE_MM = 50.0

_XFAIL_A5_03B = pytest.mark.xfail(
    strict=True,
    reason="WP A5-03b (ivn/crown.py) not implemented yet",
    raises=NotImplementedError,
)


def _signed_mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _edge_stats(faces: np.ndarray) -> tuple[int, int, int]:
    """Return (boundary_edges, non_manifold_edges, inconsistent_directed_edges)."""
    directed: dict[tuple[int, int], int] = {}
    undirected: dict[tuple[int, int], int] = {}
    for f in faces:
        i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            directed[(a, b)] = directed.get((a, b), 0) + 1
            key = (a, b) if a < b else (b, a)
            undirected[key] = undirected.get(key, 0) + 1
    bnd = sum(1 for c in undirected.values() if c == 1)
    nm = sum(1 for c in undirected.values() if c > 2)
    inconsistent = sum(1 for (a, b), c in directed.items() if c != 1 or directed.get((b, a), 0) != 1)
    return bnd, nm, inconsistent


def _assert_closed_watertight_outward(vertices: np.ndarray, faces: np.ndarray) -> None:
    """Assert 2-manifold closed watertight mesh with outward orientation and chi=2."""
    bnd, nm, inconsistent = _edge_stats(faces)
    assert bnd == 0, f"Mesh has {bnd} boundary edges"
    assert nm == 0, f"Mesh has {nm} non-manifold edges"
    assert inconsistent == 0, f"Mesh has {inconsistent} inconsistent half-edges"

    undirected_edges = len(
        {
            (int(a), int(b)) if int(a) < int(b) else (int(b), int(a))
            for f in faces
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))
        }
    )
    assert len(vertices) - undirected_edges + len(faces) == 2
    assert _signed_mesh_volume(vertices, faces) > 0.0


def _closed_box(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return a minimal 8-vertex, 12-triangle closed watertight box with outward normals."""
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    z0, z1 = float(z_bounds[0]), float(z_bounds[1])
    v = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 3, 2], [0, 2, 1],  # z0 (-Z)
            [4, 5, 6], [4, 6, 7],  # z1 (+Z)
            [0, 1, 5], [0, 5, 4],  # y0 (-Y)
            [2, 3, 7], [2, 7, 6],  # y1 (+Y)
            [0, 4, 7], [0, 7, 3],  # x0 (-X)
            [1, 2, 6], [1, 6, 5],  # x1 (+X)
        ],
        dtype=np.int64,
    )
    return v, f


def _closed_degenerate_box() -> tuple[np.ndarray, np.ndarray]:
    """Closed 2-manifold box (bnd=0, nm=0, vol>0) containing 1 collinear zero-area face."""
    v, f = _closed_box((-4.5, 4.5), (-5.5, 5.5), (-20.0, -12.0))
    mid = 0.5 * (v[4] + v[5])
    v_deg = np.vstack([v, mid])
    # Replace face index 2 ([4, 5, 6]) with degenerate [4, 5, 8] plus [4, 8, 6], [8, 5, 6].
    f_deg = np.vstack(
        [
            f[:2],
            np.array([[4, 5, 8], [4, 8, 6], [8, 5, 6]], dtype=np.int64),
            f[3:],
        ]
    )
    return v_deg, f_deg


def _closed_non_manifold_boxes() -> tuple[np.ndarray, np.ndarray]:
    """Two closed boxes meeting along one shared edge: bnd=0, deg=0, non_manifold=1."""
    v1, f1 = _closed_box((-4.5, 0.0), (-5.5, 5.5), (-20.0, -12.0))
    v2, f2 = _closed_box((0.0, 4.5), (-5.5, 5.5), (-12.0, -4.0))
    # Box1 vertices 5=(0,-5.5,-12), 6=(0,5.5,-12) match Box2 vertices 0=(0,-5.5,-12), 3=(0,5.5,-12).
    remap = {0: 5, 3: 6}
    next_idx = len(v1)
    extra_verts = []
    for old_idx in range(len(v2)):
        if old_idx not in remap:
            remap[old_idx] = next_idx
            extra_verts.append(v2[old_idx])
            next_idx += 1
    f2_remapped = np.vectorize(remap.__getitem__)(f2).astype(np.int64)
    return np.vstack([v1, np.asarray(extra_verts, dtype=np.float64)]), np.vstack([f1, f2_remapped])


def _inverted_square_pyramid(
    *,
    base_half_mm: float = 1.5,
    base_z_mm: float = -8.0,
    apex_z_mm: float = -12.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed watertight inverted pyramid pointing -Z with outward normals (5 verts, 6 tris)."""
    h = float(base_half_mm)
    bz = float(base_z_mm)
    az = float(apex_z_mm)
    v = np.array(
        [
            [-h, -h, bz],
            [h, -h, bz],
            [h, h, bz],
            [-h, h, bz],
            [0.0, 0.0, az],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [0, 4, 1],
            [1, 4, 2],
            [2, 4, 3],
            [3, 4, 0],
        ],
        dtype=np.int64,
    )
    return v, f


def _crossed_ridge_pair(gap_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two closed watertight rotated prisms whose closest points are orthogonal edge midpoints."""
    v_a, f_a = _closed_box((-5.0, 5.0), (-1.0, 1.0), (-1.0, 1.0))
    rx = Rotation.from_euler("x", 45.0, degrees=True).as_matrix()
    v_a = v_a @ rx.T + np.array([0.0, 0.0, -12.0 - np.sqrt(2.0)], dtype=np.float64)

    v_b, f_b = _closed_box((-1.0, 1.0), (-5.0, 5.0), (-1.0, 1.0))
    ry = Rotation.from_euler("y", 45.0, degrees=True).as_matrix()
    v_b = v_b @ ry.T + np.array([0.0, 0.0, -12.0 + gap_mm + np.sqrt(2.0)], dtype=np.float64)
    return v_a, f_a, v_b, f_b


def _local_crown_basis(
    axis_lps: tuple[float, float, float],
    buccolingual_dir_lps: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute canonical orthonormal (b_hat, m_hat, a_hat) matching VirtualCrownSpec contract."""
    a_hat = np.asarray(axis_lps, dtype=np.float64)
    a_hat = a_hat / np.linalg.norm(a_hat)
    if buccolingual_dir_lps is None:
        b_ref = np.array([1.0, 0.0, 0.0]) if abs(a_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    else:
        b_ref = np.asarray(buccolingual_dir_lps, dtype=np.float64)
    b_perp = b_ref - float(np.dot(b_ref, a_hat)) * a_hat
    b_hat = b_perp / np.linalg.norm(b_perp)
    m_hat = np.cross(a_hat, b_hat)
    m_hat = m_hat / np.linalg.norm(m_hat)
    return b_hat, m_hat, a_hat


def _write_ply_ascii(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(vertices)}",
        "property double x",
        "property double y",
        "property double z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    for v in vertices:
        lines.append(f"{float(v[0]):.9f} {float(v[1]):.9f} {float(v[2]):.9f}")
    for f in faces:
        lines.append(f"3 {int(f[0])} {int(f[1])} {int(f[2])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ===========================================================================
# Part 1: Non-xfail unit tests for phantom_crown.py & ivn.crown contract shape
# ===========================================================================


@pytest.mark.parametrize("fmt", ["stl", "ply", "obj"])
def test_phantom_writes_and_loads_valid_watertight_meshes_all_formats(tmp_path: Path, fmt: str) -> None:
    gt = PC.write_crown_phantom_meshes(
        tmp_path / f"phantom_{fmt}",
        occlusal_gap_mm=1.50,
        proximal_gap_mm=0.50,
        fmt=fmt,
    )
    assert gt["format"] == fmt
    assert gt["frame"] == "CBCT_LPS"

    for key in ("crown_path", "opposing_path", "mesial_path", "distal_path"):
        mesh_path = gt[key]
        assert isinstance(mesh_path, Path) and mesh_path.is_file()
        verts, faces = load_mesh(mesh_path)
        qc = check_mesh(verts, faces)
        assert qc["ok"] is True
        assert qc["degenerate_faces"] == 0
        assert qc["non_manifold_edges"] == 0
        assert (
            check_units(
                verts,
                min_extent_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
                max_extent_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
            )
            == "mm"
        )
        _assert_closed_watertight_outward(verts, faces)

    crown_v, crown_f = load_mesh(gt["crown_path"])
    crown_qc = check_mesh(crown_v, crown_f)
    assert crown_qc["bbox_mm"]["min"] == pytest.approx(
        [PC.CROWN_X_MIN, PC.CROWN_Y_MIN, PC.Z_CERVICAL_MM], abs=1e-7
    )
    assert crown_qc["bbox_mm"]["max"] == pytest.approx(
        [PC.CROWN_X_MAX, PC.CROWN_Y_MAX, PC.Z_OCCLUSAL_MM], abs=1e-7
    )

    opp_v, opp_f = load_mesh(gt["opposing_path"])
    opp_qc = check_mesh(opp_v, opp_f)
    assert opp_qc["bbox_mm"]["min"] == pytest.approx(
        [PC.OPPOSING_X_MIN, PC.OPPOSING_Y_MIN, PC.Z_OCCLUSAL_MM + 1.50], abs=1e-7
    )
    assert opp_qc["bbox_mm"]["max"] == pytest.approx(
        [PC.OPPOSING_X_MAX, PC.OPPOSING_Y_MAX, PC.Z_OCCLUSAL_MM + 1.50 + PC.OPPOSING_HEIGHT_MM],
        abs=1e-7,
    )


@pytest.mark.parametrize("gap_mm", [1.50, 0.0, -0.80])
def test_phantom_analytic_ground_truth_positive_zero_and_negative_gaps(
    tmp_path: Path, gap_mm: float
) -> None:
    gt = PC.write_crown_phantom_meshes(
        tmp_path / f"gap_{gap_mm:+.2f}",
        occlusal_gap_mm=gap_mm,
        proximal_gap_mm=0.50,
        fmt="stl",
    )
    assert gt["site_fdi"] == 46
    assert gt["gt_occlusal_signed_distance_mm"] == pytest.approx(gap_mm)
    assert gt["gt_mesial_signed_distance_mm"] == pytest.approx(0.50)
    assert gt["gt_distal_signed_distance_mm"] == pytest.approx(0.50)
    assert gt["gt_occlusal_penetrating"] is (gap_mm < 0.0)
    assert gt["gt_occlusal_max_penetration_mm"] == pytest.approx(max(0.0, -gap_mm))
    assert gt["z_opposing_mm"] - gt["z_occlusal_mm"] == pytest.approx(gap_mm)
    assert gt["ideal_prosthetic_axis_lps"] == (0.0, 0.0, -1.0)
    assert gt["crown_center_lps"] == (0.0, 0.0, -16.0)
    assert gt["crown_height_mm"] == pytest.approx(8.0)
    assert gt["occlusal_contact_point_lps"] == (0.0, 0.0, -12.0)

    crown_v, _ = load_mesh(gt["crown_path"])
    opp_v, _ = load_mesh(gt["opposing_path"])
    mes_v, _ = load_mesh(gt["mesial_path"])
    dist_v, _ = load_mesh(gt["distal_path"])

    assert float(opp_v[:, 2].min() - crown_v[:, 2].max()) == pytest.approx(gap_mm, abs=1e-7)
    assert float(crown_v[:, 1].min() - mes_v[:, 1].max()) == pytest.approx(0.50, abs=1e-7)
    assert float(dist_v[:, 1].min() - crown_v[:, 1].max()) == pytest.approx(0.50, abs=1e-7)

    # Opposing and adjacent meshes are coarse boxes whose vertex-to-vertex distances
    # strictly exceed true surface distance, preventing vertex-only shortcuts.
    opp_v2v = float(cKDTree(opp_v).query(crown_v)[0].min())
    mes_v2v = float(cKDTree(mes_v).query(crown_v)[0].min())
    dist_v2v = float(cKDTree(dist_v).query(crown_v)[0].min())
    assert opp_v2v > 2.0
    assert mes_v2v > 0.85
    assert dist_v2v > 0.85

    top_idx = int(np.argmax(crown_v[:, 2]))
    assert crown_v[top_idx] == pytest.approx(gt["occlusal_contact_point_lps"], abs=1e-7)


def test_adversarial_test_geometries_have_expected_topology() -> None:
    """Verify closed degenerate, closed non-manifold, pyramid, and crossed-ridge fixtures."""
    v_deg, f_deg = _closed_degenerate_box()
    bnd, nm, inc = _edge_stats(f_deg)
    assert bnd == 0 and nm == 0 and inc == 0
    assert _signed_mesh_volume(v_deg, f_deg) > 0.0
    qc_deg = check_mesh(v_deg, f_deg)
    assert qc_deg["degenerate_faces"] == 1 and qc_deg["non_manifold_edges"] == 0 and qc_deg["ok"] is False

    v_nm, f_nm = _closed_non_manifold_boxes()
    bnd_nm, nm_cnt, _ = _edge_stats(f_nm)
    assert bnd_nm == 0 and nm_cnt == 1
    assert _signed_mesh_volume(v_nm, f_nm) > 0.0
    qc_nm = check_mesh(v_nm, f_nm)
    assert qc_nm["degenerate_faces"] == 0 and qc_nm["non_manifold_edges"] == 1 and qc_nm["ok"] is False

    v_pyr, f_pyr = _inverted_square_pyramid()
    _assert_closed_watertight_outward(v_pyr, f_pyr)
    assert check_mesh(v_pyr, f_pyr)["ok"] is True

    v_a, f_a, v_b, f_b = _crossed_ridge_pair(1.50)
    _assert_closed_watertight_outward(v_a, f_a)
    _assert_closed_watertight_outward(v_b, f_b)
    assert float(cKDTree(v_b).query(v_a)[0].min()) > 5.0


def test_phantom_optional_adjacent_and_validation(tmp_path: Path) -> None:
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "no_adj",
        occlusal_gap_mm=1.20,
        include_adjacent=False,
        fmt="ply",
    )
    assert gt["mesial_path"] is None
    assert gt["distal_path"] is None
    assert gt["gt_mesial_signed_distance_mm"] is None
    assert gt["gt_distal_signed_distance_mm"] is None

    for bad_kw in (
        {"fmt": "gltf"},
        {"occlusal_gap_mm": float("nan")},
        {"occlusal_gap_mm": True},
        {"occlusal_gap_mm": -4.5},
        {"proximal_gap_mm": float("inf")},
        {"proximal_gap_mm": -1.5},
    ):
        with pytest.raises(ValueError):
            PC.write_crown_phantom_meshes(tmp_path / "bad", **bad_kw)  # type: ignore[arg-type]


def test_crown_api_has_zero_default_clinical_thresholds_and_py39_dataclasses() -> None:
    import ivn.crown as crown_mod

    assert issubclass(CrownError, Exception)

    for cls in (VirtualCrownSpec, ContactResult, CrownAnalysisResult):
        assert dataclasses.is_dataclass(cls)
        for field in dataclasses.fields(cls):
            if field.name == "frame":
                assert field.default == "CBCT_LPS"
            elif cls is VirtualCrownSpec and field.name == "buccolingual_dir_lps":
                assert field.default is None
            else:
                assert field.default is dataclasses.MISSING
                assert field.default_factory is dataclasses.MISSING

    with pytest.raises(TypeError):
        VirtualCrownSpec(site_fdi=46)  # type: ignore[call-arg]

    spec = VirtualCrownSpec(
        site_fdi=46,
        center_lps=PC.CROWN_CENTER_LPS,
        axis_lps=PC.IDEAL_PROSTHETIC_AXIS_LPS,
        buccolingual_mm=PC.CROWN_BUCCOLINGUAL_MM,
        mesiodistal_mm=PC.CROWN_MESIODISTAL_MM,
        height_mm=PC.CROWN_HEIGHT_MM,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.height_mm = 10.0  # type: ignore[misc]

    sig_sd = inspect.signature(signed_distance_mesh_to_mesh)
    tol_param = sig_sd.parameters["contact_tolerance_mm"]
    assert tol_param.kind is inspect.Parameter.KEYWORD_ONLY
    assert tol_param.default is inspect.Parameter.empty

    sig_an = inspect.signature(analyze_crown_contacts)
    for req_kw in ("contact_tolerance_mm", "min_size_mm", "max_size_mm"):
        p = sig_an.parameters[req_kw]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        assert p.default is inspect.Parameter.empty

    dummy_v = np.zeros((3, 3), dtype=np.float64)
    dummy_f = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(TypeError):
        signed_distance_mesh_to_mesh(dummy_v, dummy_f, dummy_v, dummy_f)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        analyze_crown_contacts("crown.stl", "opp.stl")  # type: ignore[call-arg]

    numeric_consts = [
        name
        for name, val in vars(crown_mod).items()
        if not name.startswith("_") and isinstance(val, (int, float))
    ]
    assert numeric_consts == []


# ===========================================================================
# Part 2: Contract tests (XFAIL STRICT) for ivn.crown (WP A5-03b)
# ===========================================================================


@_XFAIL_A5_03B
def test_contract_positive_occlusal_clearance(tmp_path: Path) -> None:
    """Contract 1: Positive occlusal clearance (+1.50 mm) on coarse-face opposing -> non-penetrating."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "pos", occlusal_gap_mm=1.50, proximal_gap_mm=0.50, fmt="stl"
    )
    crown_v, crown_f = load_mesh(gt["crown_path"])
    opp_v, opp_f = load_mesh(gt["opposing_path"])

    res = signed_distance_mesh_to_mesh(
        crown_v,
        crown_f,
        opp_v,
        opp_f,
        contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
    )
    assert isinstance(res, ContactResult)
    assert res.frame == "CBCT_LPS"
    assert res.min_signed_distance_mm == pytest.approx(
        1.50, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )
    assert res.penetrating is False
    assert res.max_penetration_mm == 0.0
    assert np.allclose(
        res.closest_crown_point_lps,
        gt["occlusal_contact_point_lps"],
        atol=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM,
    )
    assert np.allclose(
        res.closest_other_point_lps,
        gt["opposing_contact_point_lps"],
        atol=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM,
    )


@_XFAIL_A5_03B
def test_contract_exact_touching_zero_signed_distance(tmp_path: Path) -> None:
    """Contract 2: Exact occlusal contact (0.00 mm) -> signed distance ~ 0.00, non-penetrating."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "zero", occlusal_gap_mm=0.0, proximal_gap_mm=0.50, fmt="stl"
    )
    crown_v, crown_f = load_mesh(gt["crown_path"])
    opp_v, opp_f = load_mesh(gt["opposing_path"])

    res = signed_distance_mesh_to_mesh(
        crown_v,
        crown_f,
        opp_v,
        opp_f,
        contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
    )
    assert isinstance(res, ContactResult)
    assert res.frame == "CBCT_LPS"
    assert res.min_signed_distance_mm == pytest.approx(
        0.0, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )
    assert res.penetrating is False
    assert res.max_penetration_mm == pytest.approx(
        0.0, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )
    assert np.allclose(
        res.closest_crown_point_lps,
        gt["occlusal_contact_point_lps"],
        atol=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM,
    )
    assert np.allclose(
        res.closest_other_point_lps,
        gt["opposing_contact_point_lps"],
        atol=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM,
    )


@_XFAIL_A5_03B
def test_contract_negative_occlusal_interpenetration(tmp_path: Path) -> None:
    """Contract 3: Occlusal interference (-0.80 mm) on coarse-face opposing -> penetrating=True."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "neg", occlusal_gap_mm=-0.80, proximal_gap_mm=0.50, fmt="stl"
    )
    crown_v, crown_f = load_mesh(gt["crown_path"])
    opp_v, opp_f = load_mesh(gt["opposing_path"])

    res = signed_distance_mesh_to_mesh(
        crown_v,
        crown_f,
        opp_v,
        opp_f,
        contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
    )
    assert isinstance(res, ContactResult)
    assert res.frame == "CBCT_LPS"
    assert res.min_signed_distance_mm == pytest.approx(
        -0.80, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )
    assert res.penetrating is True
    assert res.max_penetration_mm == pytest.approx(
        0.80, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )
    assert np.allclose(
        res.closest_crown_point_lps,
        gt["occlusal_contact_point_lps"],
        atol=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM,
    )
    assert np.allclose(
        res.closest_other_point_lps,
        gt["opposing_contact_point_lps"],
        atol=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM,
    )


@_XFAIL_A5_03B
def test_contract_two_sided_penetration_and_edge_to_edge_proximity() -> None:
    """Contract 3b: Two-sided SDF (other apex inside flat crown face) + edge-to-edge proximity."""
    # 1) Narrow opposing pyramid piercing flat 8-vertex crown:
    #    ZERO crown vertices inside pyramid; one-sided crown->other depth is only ~0.239 mm,
    #    whereas true two-sided SDF at pyramid apex (0, 0, -12.8) is exact -0.80 mm!
    crown_v, crown_f = _closed_box((-4.5, 4.5), (-5.5, 5.5), (-20.0, -12.0))
    pyr_v, pyr_f = _inverted_square_pyramid(base_half_mm=1.5, base_z_mm=-8.0, apex_z_mm=-12.8)

    res_pyr = signed_distance_mesh_to_mesh(
        crown_v, crown_f, pyr_v, pyr_f, contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM
    )
    assert res_pyr.penetrating is True
    assert res_pyr.min_signed_distance_mm == pytest.approx(-0.80, abs=1e-3)
    assert res_pyr.max_penetration_mm == pytest.approx(0.80, abs=1e-3)
    assert np.allclose(res_pyr.closest_crown_point_lps, (0.0, 0.0, -12.0), atol=1e-3)
    assert np.allclose(res_pyr.closest_other_point_lps, (0.0, 0.0, -12.8), atol=1e-3)

    # 2) Skew orthogonal ridge edges separated by 1.50 mm (vertex-to-face distance > 5.0 mm):
    va, fa, vb, fb = _crossed_ridge_pair(1.50)
    res_edge = signed_distance_mesh_to_mesh(
        va, fa, vb, fb, contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM
    )
    assert res_edge.penetrating is False
    assert res_edge.max_penetration_mm == 0.0
    assert res_edge.min_signed_distance_mm == pytest.approx(1.50, abs=1e-3)
    assert np.allclose(res_edge.closest_crown_point_lps, (0.0, 0.0, -12.0), atol=1e-3)
    assert np.allclose(res_edge.closest_other_point_lps, (0.0, 0.0, -10.5), atol=1e-3)


@_XFAIL_A5_03B
def test_contract_contact_tolerance_controls_contact_area() -> None:
    """Contract 3c: contact_tolerance_mm controls contact_area_mm2 on flat occlusal gap (+0.15 mm)."""
    crown_v, crown_f = _closed_box((-4.5, 4.5), (-5.5, 5.5), (-20.0, -12.0))
    opp_v, opp_f = _closed_box((-6.0, 6.0), (-7.0, 7.0), (-11.85, -3.85))  # gap = +0.15 mm

    res_tight = signed_distance_mesh_to_mesh(
        crown_v, crown_f, opp_v, opp_f, contact_tolerance_mm=0.05
    )
    res_wide = signed_distance_mesh_to_mesh(
        crown_v, crown_f, opp_v, opp_f, contact_tolerance_mm=0.25
    )
    assert res_tight.min_signed_distance_mm == pytest.approx(0.15, abs=1e-4)
    assert res_wide.min_signed_distance_mm == pytest.approx(0.15, abs=1e-4)
    assert res_tight.contact_area_mm2 is not None
    assert res_wide.contact_area_mm2 is not None
    assert res_tight.contact_area_mm2 == pytest.approx(0.0, abs=1e-4)
    assert res_wide.contact_area_mm2 > 50.0
    # 99.0 mm^2 top face + 4.0 mm^2 side-wall band (40.0 mm perimeter * 0.10 mm rim) = 103.0 mm^2
    assert res_wide.contact_area_mm2 <= 103.0 + 1e-3


@_XFAIL_A5_03B
@pytest.mark.parametrize("gap_mm", [1.50, 0.0, -0.80])
def test_contract_rigid_se3_invariance(tmp_path: Path, gap_mm: float) -> None:
    """Contract 4: Identical signed distance under arbitrary rigid SE(3) verified via assert_rigid."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / f"se3_{gap_mm:+.2f}", occlusal_gap_mm=gap_mm, fmt="stl"
    )
    crown_v, crown_f = load_mesh(gt["crown_path"])
    opp_v, opp_f = load_mesh(gt["opposing_path"])

    se3 = np.eye(4, dtype=np.float64)
    se3[:3, :3] = Rotation.from_euler("xyz", (23.0, -17.0, 41.0), degrees=True).as_matrix()
    se3[:3, 3] = np.array([18.5, -12.3, 9.7], dtype=np.float64)
    assert_rigid(se3, name="se3_invariance_test")

    crown_v_xf = apply(se3, crown_v)
    opp_v_xf = apply(se3, opp_v)

    res_base = signed_distance_mesh_to_mesh(
        crown_v, crown_f, opp_v, opp_f, contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM
    )
    res_xf = signed_distance_mesh_to_mesh(
        crown_v_xf, crown_f, opp_v_xf, opp_f, contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM
    )

    assert res_xf.min_signed_distance_mm == pytest.approx(res_base.min_signed_distance_mm, abs=1e-4)
    assert res_xf.max_penetration_mm == pytest.approx(res_base.max_penetration_mm, abs=1e-4)
    assert res_xf.penetrating is res_base.penetrating
    assert np.allclose(
        res_xf.closest_crown_point_lps,
        apply(se3, [res_base.closest_crown_point_lps])[0],
        atol=1e-3,
    )
    assert np.allclose(
        res_xf.closest_other_point_lps,
        apply(se3, [res_base.closest_other_point_lps])[0],
        atol=1e-3,
    )


@_XFAIL_A5_03B
@pytest.mark.parametrize("fmt", ["stl", "ply", "obj"])
def test_contract_analyze_crown_contacts_end_to_end_formats(tmp_path: Path, fmt: str) -> None:
    """Contract 5: End-to-end analyze_crown_contacts over STL/PLY/OBJ + qc_reports + None when omitted."""
    gt_full = PC.write_crown_phantom_meshes(
        tmp_path / f"e2e_{fmt}",
        occlusal_gap_mm=1.50,
        proximal_gap_mm=0.50,
        fmt=fmt,
    )
    res = analyze_crown_contacts(
        gt_full["crown_path"],
        gt_full["opposing_path"],
        mesial_mesh_path=gt_full["mesial_path"],
        distal_mesh_path=gt_full["distal_path"],
        contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
        min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
    )
    assert isinstance(res, CrownAnalysisResult)
    assert res.frame == "CBCT_LPS"
    assert res.occlusal_contact is not None
    assert res.occlusal_contact.min_signed_distance_mm == pytest.approx(
        1.50, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )
    assert res.occlusal_contact.penetrating is False
    assert res.mesial_contact is not None
    assert res.mesial_contact.min_signed_distance_mm == pytest.approx(
        0.50, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )
    assert res.mesial_contact.penetrating is False
    assert res.distal_contact is not None
    assert res.distal_contact.min_signed_distance_mm == pytest.approx(
        0.50, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )
    assert res.distal_contact.penetrating is False

    # qc_reports must contain real check_mesh results for ALL loaded meshes
    assert set(res.qc_reports.keys()) == {"crown", "opposing", "mesial", "distal"}
    for role, path_key in (
        ("crown", "crown_path"),
        ("opposing", "opposing_path"),
        ("mesial", "mesial_path"),
        ("distal", "distal_path"),
    ):
        v_exp, f_exp = load_mesh(gt_full[path_key])
        qc_exp = check_mesh(v_exp, f_exp)
        assert res.qc_reports[role]["ok"] is True
        assert res.qc_reports[role]["n_vertices"] == qc_exp["n_vertices"]
        assert res.qc_reports[role]["n_faces"] == qc_exp["n_faces"]
        assert res.qc_reports[role]["degenerate_faces"] == 0
        assert res.qc_reports[role]["non_manifold_edges"] == 0

    # Missing mesial/distal must remain None, never 0.0
    res_occ_only = analyze_crown_contacts(
        gt_full["crown_path"],
        gt_full["opposing_path"],
        mesial_mesh_path=None,
        distal_mesh_path=None,
        contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
        min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
    )
    assert res_occ_only.mesial_contact is None
    assert res_occ_only.distal_contact is None
    assert set(res_occ_only.qc_reports.keys()) == {"crown", "opposing"}
    assert res_occ_only.occlusal_contact is not None
    assert res_occ_only.occlusal_contact.min_signed_distance_mm == pytest.approx(
        1.50, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )

    # Penetration case through analyze_crown_contacts
    gt_pen = PC.write_crown_phantom_meshes(
        tmp_path / f"e2e_pen_{fmt}",
        occlusal_gap_mm=-0.80,
        include_adjacent=False,
        fmt=fmt,
    )
    res_pen = analyze_crown_contacts(
        gt_pen["crown_path"],
        gt_pen["opposing_path"],
        contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
        min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
        max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
    )
    assert res_pen.occlusal_contact is not None
    assert res_pen.occlusal_contact.penetrating is True
    assert res_pen.occlusal_contact.min_signed_distance_mm == pytest.approx(
        -0.80, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )
    assert res_pen.occlusal_contact.max_penetration_mm == pytest.approx(
        0.80, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )
    assert res_pen.mesial_contact is None
    assert res_pen.distal_contact is None


@_XFAIL_A5_03B
@pytest.mark.parametrize(
    ("center_lps", "axis_lps", "buccolingual_dir_lps", "bl_mm", "md_mm", "h_mm"),
    [
        (
            PC.CROWN_CENTER_LPS,
            PC.IDEAL_PROSTHETIC_AXIS_LPS,
            (1.0, 0.0, 0.0),
            9.0,
            11.0,
            8.0,
        ),
        (
            (12.0, -7.0, -15.0),
            (float(np.sin(np.deg2rad(20.0))), 0.0, -float(np.cos(np.deg2rad(20.0)))),
            (1.0, 0.0, 0.0),
            8.5,
            10.5,
            7.5,
        ),
    ],
)
def test_contract_generate_virtual_crown_watertight_and_matches_spec(
    center_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    buccolingual_dir_lps: tuple[float, float, float],
    bl_mm: float,
    md_mm: float,
    h_mm: float,
) -> None:
    """Contract: generate_virtual_crown matches exact oriented extents, center, and outward watertightness."""
    spec = VirtualCrownSpec(
        site_fdi=46,
        center_lps=center_lps,
        axis_lps=axis_lps,
        buccolingual_mm=bl_mm,
        mesiodistal_mm=md_mm,
        height_mm=h_mm,
        buccolingual_dir_lps=buccolingual_dir_lps,
    )
    verts, faces = generate_virtual_crown(spec)
    assert isinstance(verts, np.ndarray) and verts.dtype == np.float64 and verts.ndim == 2
    assert isinstance(faces, np.ndarray) and np.issubdtype(faces.dtype, np.integer) and faces.ndim == 2
    qc = check_mesh(verts, faces)
    assert qc["ok"] is True
    assert (
        check_units(
            verts,
            min_extent_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_extent_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )
        == "mm"
    )
    _assert_closed_watertight_outward(verts, faces)

    b_hat, m_hat, a_hat = _local_crown_basis(axis_lps, buccolingual_dir_lps)
    rel = verts - np.asarray(center_lps, dtype=np.float64)
    for proj_axis, expected_ext in ((b_hat, bl_mm), (m_hat, md_mm), (a_hat, h_mm)):
        coords = rel @ proj_axis
        assert float(coords.max() - coords.min()) == pytest.approx(expected_ext, abs=1e-3)
        assert float(0.5 * (coords.max() + coords.min())) == pytest.approx(0.0, abs=1e-3)


@_XFAIL_A5_03B
def test_contract_fail_closed_corrupt_empty_nan_degenerate_and_inverted_meshes(
    tmp_path: Path,
) -> None:
    """Contract 6a: Empty, corrupt, missing, NaN, open, closed-degenerate, non-manifold, and inverted -> CrownError."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "valid", occlusal_gap_mm=1.50, include_adjacent=False, fmt="ply"
    )
    crown_v, crown_f = load_mesh(gt["crown_path"])
    opp_v, opp_f = load_mesh(gt["opposing_path"])

    # Empty, corrupt, missing files
    empty_stl = tmp_path / "empty.stl"
    empty_stl.write_bytes(b"")
    corrupt_stl = tmp_path / "corrupt.stl"
    corrupt_stl.write_bytes(b"not a valid mesh payload")
    for bad_path in (empty_stl, corrupt_stl, tmp_path / "missing.stl"):
        with pytest.raises(CrownError):
            analyze_crown_contacts(
                bad_path,
                gt["opposing_path"],
                contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
                min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
                max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
            )

    # NaN vertex in PLY
    nan_ply = tmp_path / "nan.ply"
    nan_ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty double x\nproperty double y\n"
        "property double z\nelement face 1\nproperty list uchar int vertex_indices\n"
        "end_header\nnan 0.0 0.0\n10.0 0.0 0.0\n0.0 10.0 0.0\n3 0 1 2\n",
        encoding="utf-8",
    )
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            nan_ply,
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )

    # Open non-watertight mesh
    open_faces = crown_f[:-1]
    open_ply = tmp_path / "open_crown.ply"
    _write_ply_ascii(open_ply, crown_v, open_faces)
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            open_ply,
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )
    with pytest.raises(CrownError):
        signed_distance_mesh_to_mesh(
            crown_v, open_faces, opp_v, opp_f, contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM
        )

    # Closed watertight degenerate mesh (bnd=0, nm=0, deg=1) — proves mesh_qc is enforced!
    deg_v, deg_f = _closed_degenerate_box()
    deg_ply = tmp_path / "closed_deg.ply"
    _write_ply_ascii(deg_ply, deg_v, deg_f)
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            deg_ply,
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )
    with pytest.raises(CrownError):
        signed_distance_mesh_to_mesh(
            deg_v, deg_f, opp_v, opp_f, contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM
        )

    # Closed non-manifold mesh (bnd=0, nm=1, deg=0)
    nm_v, nm_f = _closed_non_manifold_boxes()
    nm_ply = tmp_path / "closed_nm.ply"
    _write_ply_ascii(nm_ply, nm_v, nm_f)
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            nm_ply,
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )
    with pytest.raises(CrownError):
        signed_distance_mesh_to_mesh(
            nm_v, nm_f, opp_v, opp_f, contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM
        )

    # Inverted-normal closed mesh (signed volume < 0)
    inv_faces = crown_f[:, [0, 2, 1]]
    inv_ply = tmp_path / "inverted.ply"
    _write_ply_ascii(inv_ply, crown_v, inv_faces)
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            inv_ply,
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )
    with pytest.raises(CrownError):
        signed_distance_mesh_to_mesh(
            crown_v, inv_faces, opp_v, opp_f, contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM
        )

    # Empty and NaN array inputs directly to signed_distance_mesh_to_mesh
    with pytest.raises(CrownError):
        signed_distance_mesh_to_mesh(
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.int64),
            opp_v,
            opp_f,
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
        )
    bad_v = crown_v.copy()
    bad_v[0, 0] = np.nan
    with pytest.raises(CrownError):
        signed_distance_mesh_to_mesh(
            bad_v, crown_f, opp_v, opp_f, contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM
        )


@_XFAIL_A5_03B
@pytest.mark.parametrize("role", ["opposing", "mesial", "distal"])
@pytest.mark.parametrize("defect", ["open", "wrong_unit", "inverted", "closed_degenerate", "corrupt"])
def test_contract_fail_closed_qc_on_opposing_mesial_and_distal(
    tmp_path: Path, role: str, defect: str
) -> None:
    """Contract 6b: Opposing, mesial, and distal meshes are ALL QC-validated and fail closed."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "base", occlusal_gap_mm=1.50, proximal_gap_mm=0.50, fmt="ply"
    )
    target_path = gt[f"{role}_path"]
    v, f = load_mesh(target_path)

    bad_path = tmp_path / f"bad_{role}_{defect}.ply"
    if defect == "open":
        _write_ply_ascii(bad_path, v, f[:-1])
    elif defect == "wrong_unit":
        _write_ply_ascii(bad_path, v * 1000.0, f)
    elif defect == "inverted":
        _write_ply_ascii(bad_path, v, f[:, [0, 2, 1]])
    elif defect == "closed_degenerate":
        vd, fd = _closed_degenerate_box()
        _write_ply_ascii(bad_path, vd, fd)
    else:
        bad_path.write_bytes(b"corrupt")

    kwargs = {
        "mesial_mesh_path": gt["mesial_path"],
        "distal_mesh_path": gt["distal_path"],
        "contact_tolerance_mm": THAM_SO_MO_CONTACT_TOL_MM,
        "min_size_mm": THAM_SO_MO_MIN_CROWN_SIZE_MM,
        "max_size_mm": THAM_SO_MO_MAX_CROWN_SIZE_MM,
    }
    opp_path = gt["opposing_path"]
    if role == "opposing":
        opp_path = bad_path
    else:
        kwargs[f"{role}_mesh_path"] = bad_path

    with pytest.raises(CrownError):
        analyze_crown_contacts(gt["crown_path"], opp_path, **kwargs)  # type: ignore[arg-type]


@_XFAIL_A5_03B
@pytest.mark.parametrize("bad_scale", [1000.0, 0.001])
def test_contract_fail_closed_wrong_unit_crown_mesh(tmp_path: Path, bad_scale: float) -> None:
    """Contract 6c: Wrong-unit crown mesh (scaled x1000 or x0.001) fails mesh_qc -> CrownError."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "base", occlusal_gap_mm=1.50, include_adjacent=False, fmt="ply"
    )
    crown_v, crown_f = load_mesh(gt["crown_path"])
    bad_ply = tmp_path / f"scaled_{bad_scale}.ply"
    _write_ply_ascii(bad_ply, crown_v * bad_scale, crown_f)

    with pytest.raises(CrownError):
        analyze_crown_contacts(
            bad_ply,
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )


@_XFAIL_A5_03B
@pytest.mark.parametrize("bad_tol", [-0.1, float("nan"), float("inf"), True, False])
def test_contract_fail_closed_invalid_contact_tolerance(tmp_path: Path, bad_tol) -> None:
    """Contract 6d: Negative, NaN, Inf, or bool contact_tolerance_mm raises CrownError."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "tol", occlusal_gap_mm=1.50, include_adjacent=False, fmt="ply"
    )
    crown_v, crown_f = load_mesh(gt["crown_path"])
    opp_v, opp_f = load_mesh(gt["opposing_path"])

    with pytest.raises(CrownError):
        signed_distance_mesh_to_mesh(
            crown_v, crown_f, opp_v, opp_f, contact_tolerance_mm=bad_tol
        )
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            gt["crown_path"],
            gt["opposing_path"],
            contact_tolerance_mm=bad_tol,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )


@_XFAIL_A5_03B
@pytest.mark.parametrize(
    ("min_sz", "max_sz"),
    [
        (-1.0, 50.0),
        (0.0, 50.0),
        (50.0, 50.0),
        (60.0, 50.0),
        (float("nan"), 50.0),
        (3.0, float("inf")),
        (True, 50.0),
    ],
)
def test_contract_fail_closed_invalid_size_bounds(
    tmp_path: Path, min_sz: float, max_sz: float
) -> None:
    """Contract 6e: Invalid min_size_mm / max_size_mm bounds raise CrownError."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "bounds", occlusal_gap_mm=1.50, include_adjacent=False, fmt="ply"
    )
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            gt["crown_path"],
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=min_sz,
            max_size_mm=max_sz,
        )


@_XFAIL_A5_03B
@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"buccolingual_mm": 0.0},
        {"mesiodistal_mm": -5.0},
        {"height_mm": 0.0},
        {"height_mm": True},
        {"height_mm": float("nan")},
        {"axis_lps": (0.0, 0.0, 2.0)},
        {"axis_lps": (0.0, 0.0, 0.0)},
        {"axis_lps": (float("nan"), 0.0, -1.0)},
        {"buccolingual_dir_lps": (0.0, 0.0, -1.0)},
        {"buccolingual_dir_lps": (0.0, 0.0, 0.0)},
        {"buccolingual_dir_lps": (float("nan"), 0.0, 0.0)},
        {"center_lps": (0.0, float("inf"), -16.0)},
        {"site_fdi": 99},
        {"site_fdi": True},
        {"site_fdi": False},
        {"frame": "RAS"},
    ],
)
def test_contract_fail_closed_invalid_virtual_crown_spec(tmp_path: Path, bad_overrides: dict) -> None:
    """Contract 6f: Invalid VirtualCrownSpec raises CrownError in generate_virtual_crown and analyze_crown_contacts."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "spec_invalid", occlusal_gap_mm=1.50, include_adjacent=False, fmt="ply"
    )
    base_kwargs = {
        "site_fdi": 46,
        "center_lps": PC.CROWN_CENTER_LPS,
        "axis_lps": PC.IDEAL_PROSTHETIC_AXIS_LPS,
        "buccolingual_mm": PC.CROWN_BUCCOLINGUAL_MM,
        "mesiodistal_mm": PC.CROWN_MESIODISTAL_MM,
        "height_mm": PC.CROWN_HEIGHT_MM,
        "frame": "CBCT_LPS",
    }
    base_kwargs.update(bad_overrides)
    with pytest.raises(CrownError):
        spec = VirtualCrownSpec(**base_kwargs)
        generate_virtual_crown(spec)

    with pytest.raises(CrownError):
        spec = VirtualCrownSpec(**base_kwargs)
        analyze_crown_contacts(
            gt["crown_path"],
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
            spec=spec,
        )
