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


def _assert_closed_watertight_outward(vertices: np.ndarray, faces: np.ndarray) -> None:
    """Assert 2-manifold closed watertight mesh with outward orientation and chi=2."""
    directed_edges: dict[tuple[int, int], int] = {}
    undirected_counts: dict[tuple[int, int], int] = {}
    for f in faces:
        i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            directed_edges[(a, b)] = directed_edges.get((a, b), 0) + 1
            key = (a, b) if a < b else (b, a)
            undirected_counts[key] = undirected_counts.get(key, 0) + 1

    assert all(cnt == 2 for cnt in undirected_counts.values()), "Mesh has boundary or non-manifold edges"
    assert all(cnt == 1 for cnt in directed_edges.values()), "Mesh has duplicate directed half-edges"
    for a, b in directed_edges:
        assert (b, a) in directed_edges, f"Inconsistent face orientation across edge ({a}, {b})"

    n_v = len(vertices)
    n_e = len(undirected_counts)
    n_f = len(faces)
    assert n_v - n_e + n_f == 2
    assert _signed_mesh_volume(vertices, faces) > 0.0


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

    # Peak vertex (0, 0, Z_OCCLUSAL_MM) is uniquely at maximum Z on the crown
    top_idx = int(np.argmax(crown_v[:, 2]))
    assert crown_v[top_idx] == pytest.approx(gt["occlusal_contact_point_lps"], abs=1e-7)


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

    # No hidden module-level numeric clinical threshold constants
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
    """Contract 1: Positive occlusal clearance (+1.50 mm) -> non-penetrating."""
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
    """Contract 2: Exact occlusal contact (0.00 mm) -> signed distance ~ 0.00 mm."""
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
    assert res.max_penetration_mm == pytest.approx(
        0.0, abs=THAM_SO_MO_SIGNED_DISTANCE_TOL_MM
    )


@_XFAIL_A5_03B
def test_contract_negative_occlusal_interpenetration(tmp_path: Path) -> None:
    """Contract 3: Occlusal interference (-0.80 mm) -> penetrating=True, depth=+0.80 mm."""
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
    """Contract 5: End-to-end analyze_crown_contacts over STL/PLY/OBJ + None when adjacent omitted."""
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
    assert res.qc_reports["crown"]["ok"] is True
    assert res.qc_reports["opposing"]["ok"] is True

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
def test_contract_generate_virtual_crown_watertight_and_matches_spec() -> None:
    """Contract: generate_virtual_crown returns a closed watertight mesh matching spec in CBCT_LPS."""
    spec = VirtualCrownSpec(
        site_fdi=46,
        center_lps=PC.CROWN_CENTER_LPS,
        axis_lps=PC.IDEAL_PROSTHETIC_AXIS_LPS,
        buccolingual_mm=PC.CROWN_BUCCOLINGUAL_MM,
        mesiodistal_mm=PC.CROWN_MESIODISTAL_MM,
        height_mm=PC.CROWN_HEIGHT_MM,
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
    bbox_center = 0.5 * (np.asarray(qc["bbox_mm"]["min"]) + np.asarray(qc["bbox_mm"]["max"]))
    assert np.allclose(bbox_center, spec.center_lps, atol=1e-3)


@_XFAIL_A5_03B
def test_contract_fail_closed_corrupt_empty_nan_and_non_watertight_meshes(tmp_path: Path) -> None:
    """Contract 6a: Empty, corrupt, missing, NaN, and non-watertight meshes raise CrownError."""
    gt = PC.write_crown_phantom_meshes(
        tmp_path / "valid", occlusal_gap_mm=1.50, include_adjacent=False, fmt="ply"
    )
    crown_v, crown_f = load_mesh(gt["crown_path"])
    opp_v, opp_f = load_mesh(gt["opposing_path"])

    # Empty mesh file
    empty_stl = tmp_path / "empty.stl"
    empty_stl.write_bytes(b"")
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            empty_stl,
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )

    # Corrupt STL file
    corrupt_stl = tmp_path / "corrupt.stl"
    corrupt_stl.write_bytes(b"not a valid mesh payload")
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            corrupt_stl,
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )

    # Missing file
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            tmp_path / "does_not_exist.stl",
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
            min_size_mm=THAM_SO_MO_MIN_CROWN_SIZE_MM,
            max_size_mm=THAM_SO_MO_MAX_CROWN_SIZE_MM,
        )

    # PLY containing NaN vertex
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

    # Non-watertight mesh (remove 1 triangle -> open hole with boundary edges)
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

    # Degenerate zero-area triangle fails mesh_qc -> CrownError
    deg_v = crown_v.copy()
    deg_v = np.vstack([deg_v, [0.0, 0.0, -12.0], [1.0, 0.0, -12.0], [2.0, 0.0, -12.0]])
    n0 = len(crown_v)
    deg_f = np.vstack([crown_f, [[n0, n0 + 1, n0 + 2]]])
    deg_ply = tmp_path / "degenerate.ply"
    _write_ply_ascii(deg_ply, deg_v, deg_f)
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            deg_ply,
            gt["opposing_path"],
            contact_tolerance_mm=THAM_SO_MO_CONTACT_TOL_MM,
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
@pytest.mark.parametrize("bad_scale", [1000.0, 0.001])
def test_contract_fail_closed_wrong_unit_mesh(tmp_path: Path, bad_scale: float) -> None:
    """Contract 6b: Wrong-unit mesh (scaled x1000 or x0.001) fails mesh_qc -> CrownError."""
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
    """Contract 6c: Negative, NaN, Inf, or bool contact_tolerance_mm raises CrownError."""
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
        {"center_lps": (0.0, float("inf"), -16.0)},
        {"site_fdi": 99},
        {"frame": "RAS"},
    ],
)
def test_contract_fail_closed_invalid_virtual_crown_spec(bad_overrides: dict) -> None:
    """Contract 6d: Invalid VirtualCrownSpec (bad dimensions, non-unit axis, bad FDI/frame) -> CrownError."""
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
