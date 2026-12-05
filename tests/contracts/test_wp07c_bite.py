"""Contract WP-07c / A3-04 (bite-scan upper-lower jaw rigid alignment) + phantom unit tests.

100% SYNTHETIC — NOT patient data.

Contract behavioral tests invoking ``ivn.bite.align_bite`` or
``ivn.bite.evaluate_bite_gates`` are marked ``@pytest.mark.xfail(strict=True)``
until WP A3-05 implements ``ivn/bite.py``. When A3-05 is complete, remove the
``xfail`` markers (``strict=True`` turns any XPASS into a reminder failure).

All thresholds and tolerances marked ``THAM_SO_MO`` below are SYNTHETIC test
parameters ONLY — NOT clinical acceptance thresholds (to be finalized by
clinician & Technical Lead).
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn.bite import (
    BiteAlignmentResult,
    BiteConfig,
    BiteError,
    align_bite,
    evaluate_bite_gates,
)
from ivn.crown import _MeshQueryAccel, signed_distance_mesh_to_mesh
from ivn.frames import apply, assert_rigid
from ivn.geom import phantom_bite as PB
from ivn.mesh_io import load_mesh
from ivn.mesh_qc import MeshError, check_mesh, check_units

# ---------------------------------------------------------------------------
# THAM_SO_MO: synthetic test parameters ONLY (NOT clinical thresholds).
# ---------------------------------------------------------------------------
THAM_SO_MO_MAX_UPPER_RESIDUAL_MM = 0.35
THAM_SO_MO_MAX_LOWER_RESIDUAL_MM = 0.35
THAM_SO_MO_MAX_UPPER_P95_MM = 0.65
THAM_SO_MO_MAX_LOWER_P95_MM = 0.65
THAM_SO_MO_MIN_OVERLAP_UPPER = 0.12
THAM_SO_MO_MIN_OVERLAP_LOWER = 0.12
THAM_SO_MO_INLIER_DIST_MM = 0.80
THAM_SO_MO_MAX_SCALE_DEV = 0.03
THAM_SO_MO_MAX_INTERPENETRATION_MM = 0.50
THAM_SO_MO_MIN_UNIT_EXTENT_MM = 15.0
THAM_SO_MO_MAX_UNIT_EXTENT_MM = 200.0

THAM_SO_MO_CLEAN_TRE_MM = 0.25
THAM_SO_MO_NOISY_TRE_MM = 0.40
THAM_SO_MO_ROT_ERR_DEG = 0.60
THAM_SO_MO_TRANS_ERR_MM = 0.30

SYNTH_BITE_CONFIG = BiteConfig(
    max_upper_residual_mm=THAM_SO_MO_MAX_UPPER_RESIDUAL_MM,
    max_lower_residual_mm=THAM_SO_MO_MAX_LOWER_RESIDUAL_MM,
    max_upper_p95_residual_mm=THAM_SO_MO_MAX_UPPER_P95_MM,
    max_lower_p95_residual_mm=THAM_SO_MO_MAX_LOWER_P95_MM,
    min_overlap_ratio_upper=THAM_SO_MO_MIN_OVERLAP_UPPER,
    min_overlap_ratio_lower=THAM_SO_MO_MIN_OVERLAP_LOWER,
    inlier_distance_mm=THAM_SO_MO_INLIER_DIST_MM,
    max_scale_deviation=THAM_SO_MO_MAX_SCALE_DEV,
    max_interpenetration_mm=THAM_SO_MO_MAX_INTERPENETRATION_MM,
    min_unit_extent_mm=THAM_SO_MO_MIN_UNIT_EXTENT_MM,
    max_unit_extent_mm=THAM_SO_MO_MAX_UNIT_EXTENT_MM,
)

NOISY_BITE_CONFIG = dataclasses.replace(
    SYNTH_BITE_CONFIG,
    max_upper_residual_mm=0.45,
    max_lower_residual_mm=0.45,
    max_upper_p95_residual_mm=0.80,
    max_lower_p95_residual_mm=0.80,
)

UNILATERAL_BITE_CONFIG = dataclasses.replace(
    NOISY_BITE_CONFIG,
    min_overlap_ratio_upper=0.08,
    min_overlap_ratio_lower=0.08,
)

_XFAIL_A3_05 = pytest.mark.xfail(
    strict=True,
    reason="WP A3-05 bite alignment not implemented yet",
    raises=NotImplementedError,
)


def _signed_mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    origin = vertices[int(faces[0, 0])]
    v0 = vertices[faces[:, 0]] - origin
    v1 = vertices[faces[:, 1]] - origin
    v2 = vertices[faces[:, 2]] - origin
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _edge_stats(faces: np.ndarray) -> tuple[int, int, int]:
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


def _assert_closed_watertight_outward_multi(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    expected_components: int,
) -> None:
    bnd, nm, inconsistent = _edge_stats(faces)
    assert bnd == 0, f"Expected 0 boundary edges, got {bnd}"
    assert nm == 0, f"Expected 0 non-manifold edges, got {nm}"
    assert inconsistent == 0, f"Expected 0 inconsistent half-edges, got {inconsistent}"
    undirected_edges = len(
        {
            (int(a), int(b)) if int(a) < int(b) else (int(b), int(a))
            for f in faces
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))
        }
    )
    assert len(vertices) - undirected_edges + len(faces) == 2 * expected_components
    assert _signed_mesh_volume(vertices, faces) > 0.0


def _rms_tre(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((pred - target) ** 2, axis=1))))


def _rotation_error_deg(r_est: np.ndarray, r_gt: np.ndarray) -> float:
    rel = Rotation.from_matrix(r_est @ r_gt.T)
    return float(np.degrees(rel.magnitude()))


def _unconstrained_orthogonal_det(src: np.ndarray, dst: np.ndarray) -> float:
    sc = src - src.mean(axis=0, keepdims=True)
    dc = dst - dst.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(sc.T @ dc)
    return float(np.linalg.det(vt.T @ u.T))


def _passing_gate_kwargs() -> dict[str, Any]:
    return dict(
        config=SYNTH_BITE_CONFIG,
        upper_residual_mm=0.08,
        lower_residual_mm=0.09,
        upper_p95_residual_mm=0.16,
        lower_p95_residual_mm=0.18,
        upper_overlap_ratio=0.25,
        lower_overlap_ratio=0.24,
        estimated_scale_upper=1.00,
        estimated_scale_lower=1.00,
        det_rotation_lower=1.0,
        det_rotation_bite=1.0,
        interpenetration_mm=0.0,
    )


# ===========================================================================
# Part 1: NON-XFAIL Unit Tests (Phantom Ground Truth, Asymmetry, QC, Types)
# ===========================================================================


def test_phantom_clean_and_noisy_meshes_valid_watertight_and_distinct() -> None:
    """Verify watertight 2-manifold arches, valid bite surface, QC, and zero vertex-copy shortcuts."""
    p_clean = PB.make_clean_bite_phantom(occlusal_gap_mm=0.25, seed=0)
    p_noisy = PB.make_noisy_bite_phantom(bite_noise_sd_mm=0.15, arch_noise_sd_mm=0.03, seed=1)

    assert p_clean["frame"] == "CBCT_LPS"
    assert p_clean["upper_tooth_count"] == 12
    assert p_clean["lower_tooth_count"] == 11

    for p in (p_clean, p_noisy):
        for v_key, f_key in (
            ("upper_cbct_vertices", "upper_cbct_faces"),
            ("lower_ios_vertices", "lower_ios_faces"),
            ("bite_ios_vertices", "bite_ios_faces"),
        ):
            qc = check_mesh(p[v_key], p[f_key])
            assert qc["ok"] is True
            assert qc["degenerate_faces"] == 0
            assert qc["non_manifold_edges"] == 0
            assert (
                check_units(
                    p[v_key],
                    min_extent_mm=THAM_SO_MO_MIN_UNIT_EXTENT_MM,
                    max_extent_mm=THAM_SO_MO_MAX_UNIT_EXTENT_MM,
                )
                == "mm"
            )

        _assert_closed_watertight_outward_multi(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            expected_components=p["upper_tooth_count"],
        )
        _assert_closed_watertight_outward_multi(
            p["lower_cbct_vertices_gt"],
            p["lower_cbct_faces"],
            expected_components=p["lower_tooth_count"],
        )

        # Open buccal patches must still be 2-manifold (0 non-manifold edges, 0 inconsistent half-edges)
        _, nm_b, _ = _edge_stats(p["bite_cbct_faces"])
        assert nm_b == 0

    # Zero intra-arch tooth-to-tooth intersections
    for v_key, n_teeth in (
        ("upper_cbct_vertices", p_clean["upper_tooth_count"]),
        ("lower_cbct_vertices_gt", p_clean["lower_tooth_count"]),
    ):
        vv = p_clean[v_key]
        n_per = len(vv) // n_teeth
        min_inter = float("inf")
        for i in range(n_teeth):
            vi = vv[i * n_per : (i + 1) * n_per]
            for j in range(i + 1, n_teeth):
                vj = vv[j * n_per : (j + 1) * n_per]
                min_inter = min(min_inter, float(cKDTree(vj).query(vi)[0].min()))
        assert min_inter > 1.0

    # Bite vertices must NOT be copied from upper/lower arch vertices (independent surface sampling),
    # yet clean buccal vertices must lie strictly on the triangulated arch surface (zero chordal bias).
    du = cKDTree(p_clean["upper_cbct_vertices"]).query(p_clean["bite_cbct_vertices_gt"])[0]
    dl = cKDTree(p_clean["lower_cbct_vertices_gt"]).query(p_clean["bite_cbct_vertices_gt"])[0]
    d_min = np.minimum(du, dl)
    assert float(d_min.min()) > 0.01
    assert float(np.median(d_min)) < 1.20

    du_surf, _ = _MeshQueryAccel(p_clean["upper_cbct_vertices"], p_clean["upper_cbct_faces"]).closest_points(
        p_clean["bite_cbct_vertices_gt"]
    )
    dl_surf, _ = _MeshQueryAccel(p_clean["lower_cbct_vertices_gt"], p_clean["lower_cbct_faces"]).closest_points(
        p_clean["bite_cbct_vertices_gt"]
    )
    d_surf = np.minimum(du_surf, dl_surf)
    assert float(d_surf.max()) < 1e-11

    # Verify subdivisions parameter threads consistently through arch & bite construction
    p_sub3 = PB.make_bite_phantom(subdivisions=3, seed=0)
    assert len(p_sub3["upper_cbct_vertices"]) == p_sub3["upper_tooth_count"] * 258
    du3, _ = _MeshQueryAccel(p_sub3["upper_cbct_vertices"], p_sub3["upper_cbct_faces"]).closest_points(
        p_sub3["bite_cbct_vertices_gt"]
    )
    dl3, _ = _MeshQueryAccel(p_sub3["lower_cbct_vertices_gt"], p_sub3["lower_cbct_faces"]).closest_points(
        p_sub3["bite_cbct_vertices_gt"]
    )
    assert float(np.minimum(du3, dl3).max()) < 1e-11


def test_phantom_asymmetry_uniqueness_across_mirrors_and_flips() -> None:
    """Prove upper, lower, and bite meshes have NO bilateral, AP, or 180-deg flip symmetry."""
    p = PB.make_clean_bite_phantom(occlusal_gap_mm=0.25, seed=0)
    flips = (
        ("mirror_x", np.array([-1.0, 1.0, 1.0])),
        ("mirror_y", np.array([1.0, -1.0, 1.0])),
        ("mirror_z", np.array([1.0, 1.0, -1.0])),
        ("rot180_z", np.array([-1.0, -1.0, 1.0])),
        ("rot180_x", np.array([1.0, -1.0, -1.0])),
        ("rot180_y", np.array([-1.0, 1.0, -1.0])),
    )
    p_uni = PB.make_noisy_bite_phantom(bite_noise_sd_mm=0.10, bite_crop_mode="unilateral", seed=16)
    for name, verts in (
        ("upper", p["upper_cbct_vertices"]),
        ("lower", p["lower_cbct_vertices_gt"]),
        ("bite", p["bite_cbct_vertices_gt"]),
        ("bite_unilateral", p_uni["bite_cbct_vertices_gt"]),
    ):
        centered = verts - verts.mean(axis=0, keepdims=True)
        tree = cKDTree(centered)
        for flip_name, diag in flips:
            dists, _ = tree.query(centered * diag[None, :])
            p90 = float(np.percentile(dists, 90))
            assert p90 > 1.5, f"{name} is insufficiently asymmetric under {flip_name}: p90={p90:.3f} mm"


@pytest.mark.parametrize("gap_mm", [1.50, 0.25, 0.0])
def test_phantom_analytic_ground_truth_rigidity_clearance_and_mesh_io(
    tmp_path: Path, gap_mm: float
) -> None:
    """Verify exact SE(3) GT, exact occlusal SDF clearance via ivn.crown, and mesh_io round-trip."""
    p = PB.make_clean_bite_phantom(
        out_dir=tmp_path / f"gap_{gap_mm:.2f}",
        upper_rotation_deg=(11.0, -7.0, 23.0),
        upper_translation_mm=(-9.0, 14.0, 6.0),
        lower_rotation_deg=(48.0, -33.0, 131.0),
        lower_translation_mm=(32.0, -24.0, 18.0),
        bite_rotation_deg=(-52.0, 27.0, -104.0),
        bite_translation_mm=(-19.0, 29.0, -21.0),
        occlusal_gap_mm=gap_mm,
        fmt="ply",
        seed=4,
    )

    assert_rigid(p["gt_T_upper_to_cbct"], name="gt_T_upper_to_cbct")
    assert_rigid(p["gt_T_lower_to_cbct"], name="gt_T_lower_to_cbct")
    assert_rigid(p["gt_T_bite_to_cbct"], name="gt_T_bite_to_cbct")

    assert _rms_tre(apply(p["gt_T_lower_to_cbct"], p["eval_points_lower_ios"]), p["eval_points_lower_cbct"]) < 1e-9
    assert _rms_tre(apply(p["gt_T_bite_to_cbct"], p["eval_points_bite_ios"]), p["eval_points_bite_cbct"]) < 1e-9

    assert p["gt_occlusal_gap_mm"] == pytest.approx(gap_mm)
    assert p["gt_interpenetration_mm"] == pytest.approx(0.0)
    assert (p["gt_occlusal_stop_upper_lps"][2] - p["gt_occlusal_stop_lower_lps"][2]) == pytest.approx(
        gap_mm, abs=1e-9
    )

    # Verify exact two-sided surface signed distance using canonical ivn.crown
    contact = signed_distance_mesh_to_mesh(
        p["lower_cbct_vertices_gt"],
        p["lower_cbct_faces"],
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        contact_tolerance_mm=0.10,
    )
    assert contact.min_signed_distance_mm == pytest.approx(gap_mm, abs=1e-4)
    assert contact.max_penetration_mm == pytest.approx(0.0, abs=1e-4)

    # Verify mesh_io round-trip on exported PLY files
    for key in ("upper_path", "lower_path", "bite_path"):
        v_loaded, f_loaded = load_mesh(p[key])
        assert check_mesh(v_loaded, f_loaded)["ok"] is True


@pytest.mark.parametrize("fmt", ["ply", "stl", "obj"])
def test_phantom_writes_and_loads_all_mesh_formats(tmp_path: Path, fmt: str) -> None:
    """Verify phantom exports load cleanly via ivn.mesh_io across PLY, STL, and OBJ."""
    p = PB.make_clean_bite_phantom(out_dir=tmp_path / f"fmt_{fmt}", fmt=fmt, seed=5)
    for key in ("upper_path", "lower_path", "bite_path"):
        v_loaded, f_loaded = load_mesh(p[key])
        qc = check_mesh(v_loaded, f_loaded)
        assert qc["ok"] is True
        assert qc["degenerate_faces"] == 0
        assert qc["non_manifold_edges"] == 0


def test_phantom_adversarial_scenarios_have_expected_structural_truth() -> None:
    """Verify all 6 adversarial phantom categories match their intended geometric failure modes."""
    # 1. Single-arch-only bite scans
    p_u_only = PB.make_adversarial_bite_phantom("upper_only_bite", seed=1)
    du_u = cKDTree(p_u_only["bite_cbct_vertices_gt"]).query(p_u_only["upper_cbct_vertices"])[0]
    dl_u = cKDTree(p_u_only["bite_cbct_vertices_gt"]).query(p_u_only["lower_cbct_vertices_gt"])[0]
    assert float((du_u <= 0.8).mean()) > 0.20
    assert float((dl_u <= 0.8).mean()) == 0.0

    p_l_only = PB.make_adversarial_bite_phantom("lower_only_bite", seed=2)
    du_l = cKDTree(p_l_only["bite_cbct_vertices_gt"]).query(p_l_only["upper_cbct_vertices"])[0]
    dl_l = cKDTree(p_l_only["bite_cbct_vertices_gt"]).query(p_l_only["lower_cbct_vertices_gt"])[0]
    assert float((du_l <= 0.8).mean()) == 0.0
    assert float((dl_l <= 0.8).mean()) > 0.20

    # 2. Scale / unit distortion
    for scenario, key_ios, key_cbct, factor in (
        ("scale_lower_1.15", "eval_points_lower_ios", "eval_points_lower_cbct", 1.15),
        ("scale_lower_0.85", "eval_points_lower_ios", "eval_points_lower_cbct", 0.85),
        ("unit_lower_meters", "eval_points_lower_ios", "eval_points_lower_cbct", 0.001),
        ("scale_bite_1.15", "eval_points_bite_ios", "eval_points_bite_cbct", 1.15),
        ("unit_bite_meters", "eval_points_bite_ios", "eval_points_bite_cbct", 0.001),
    ):
        ps = PB.make_adversarial_bite_phantom(scenario, seed=3)
        a = ps[key_ios]
        b = ps[key_cbct]
        da = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=-1)
        db = np.linalg.norm(b[:, None, :] - b[None, :, :], axis=-1)
        mask = np.triu(np.ones_like(db, dtype=bool), k=1)
        assert np.allclose(da[mask] / db[mask], factor, rtol=1e-9, atol=1e-12)

    # 3. Chiral reflection (det == -1) while preserving outward positive enclosed volume on lower
    p_ref_l = PB.make_adversarial_bite_phantom("reflect_lower", seed=4)
    assert _unconstrained_orthogonal_det(p_ref_l["eval_points_lower_ios"], p_ref_l["eval_points_lower_cbct"]) < -0.999
    assert _signed_mesh_volume(p_ref_l["lower_ios_vertices"], p_ref_l["lower_ios_faces"]) > 0.0

    p_ref_b = PB.make_adversarial_bite_phantom("reflect_bite", seed=5)
    assert _unconstrained_orthogonal_det(p_ref_b["eval_points_bite_ios"], p_ref_b["eval_points_bite_cbct"]) < -0.999

    # 4. Insufficient overlap tiny strip (still passes unit bounds [15, 200] mm)
    p_tiny = PB.make_adversarial_bite_phantom("insufficient_overlap", seed=6)
    assert check_units(p_tiny["bite_ios_vertices"], min_extent_mm=15.0, max_extent_mm=200.0) == "mm"
    du_t = cKDTree(p_tiny["bite_cbct_vertices_gt"]).query(p_tiny["upper_cbct_vertices"])[0]
    dl_t = cKDTree(p_tiny["bite_cbct_vertices_gt"]).query(p_tiny["lower_cbct_vertices_gt"])[0]
    assert float((du_t <= 0.8).mean()) < 0.02
    assert float((dl_t <= 0.8).mean()) < 0.02

    # 5a. Severe interpenetration: bite fits BOTH arches cleanly, yet lower penetrates upper by 4 mm vertically
    p_pen = PB.make_adversarial_bite_phantom("severe_interpenetration", seed=7)
    du_p = cKDTree(p_pen["bite_cbct_vertices_gt"]).query(p_pen["upper_cbct_vertices"])[0]
    dl_p = cKDTree(p_pen["bite_cbct_vertices_gt"]).query(p_pen["lower_cbct_vertices_gt"])[0]
    assert float((du_p <= 0.8).mean()) > 0.20
    assert float((dl_p <= 0.8).mean()) > 0.20
    assert (p_pen["gt_occlusal_stop_upper_lps"][2] - p_pen["gt_occlusal_stop_lower_lps"][2]) == pytest.approx(-4.0)

    # 5b. Swapped patient bite: mismatched geometry
    p_swap = PB.make_adversarial_bite_phantom("swapped_bite", seed=8)
    du_s = cKDTree(p_swap["bite_cbct_vertices_gt"]).query(p_swap["upper_cbct_vertices"])[0]
    dl_s = cKDTree(p_swap["bite_cbct_vertices_gt"]).query(p_swap["lower_cbct_vertices_gt"])[0]
    assert float((du_s <= 0.8).mean()) == 0.0
    assert float((dl_s <= 0.8).mean()) == 0.0

    # 6. Corrupt meshes (both open bite and closed arch)
    for mode in ("corrupt_nan", "corrupt_inf", "corrupt_empty", "corrupt_bad_face_index"):
        pc = PB.make_adversarial_bite_phantom(mode, seed=9)
        with pytest.raises(MeshError):
            check_mesh(pc["bite_ios_vertices"], pc["bite_ios_faces"])
    for mode in ("corrupt_degenerate", "corrupt_non_manifold"):
        pc = PB.make_adversarial_bite_phantom(mode, seed=9)
        assert check_mesh(pc["bite_ios_vertices"], pc["bite_ios_faces"])["ok"] is False
        raw_mode = mode[len("corrupt_"):]
        bu_v, bu_f = PB.make_corrupt_mesh_variant(pc["upper_cbct_vertices"], pc["upper_cbct_faces"], raw_mode)
        assert check_mesh(bu_v, bu_f)["ok"] is False


def test_bite_stub_contract_zero_clinical_defaults_and_py39_compatibility() -> None:
    """Verify BiteConfig has zero clinical defaults, zero public numeric constants, and Py3.9 AST."""
    import ivn.bite as bite_mod

    assert issubclass(BiteError, Exception)
    assert dataclasses.is_dataclass(BiteConfig)
    cfg_fields = dataclasses.fields(BiteConfig)
    assert len(cfg_fields) == 11
    for f in cfg_fields:
        assert f.default is dataclasses.MISSING
        assert f.default_factory is dataclasses.MISSING

    with pytest.raises(TypeError):
        BiteConfig(max_upper_residual_mm=0.35)  # type: ignore[call-arg]

    with pytest.raises(dataclasses.FrozenInstanceError):
        SYNTH_BITE_CONFIG.max_upper_residual_mm = 1.0  # type: ignore[misc]

    assert dataclasses.is_dataclass(BiteAlignmentResult)
    res_fields = {f.name: f for f in dataclasses.fields(BiteAlignmentResult)}
    assert res_fields["frame"].default == "CBCT_LPS"
    assert res_fields["review_status"].default == "draft_ai"
    assert res_fields["review_status"].default != "approved"

    sig_align = inspect.signature(align_bite)
    cfg_param = sig_align.parameters["config"]
    assert cfg_param.kind is inspect.Parameter.KEYWORD_ONLY
    assert cfg_param.default is inspect.Parameter.empty

    sig_gate = inspect.signature(evaluate_bite_gates)
    gate_cfg = sig_gate.parameters["config"]
    assert gate_cfg.kind is inspect.Parameter.KEYWORD_ONLY
    assert gate_cfg.default is inspect.Parameter.empty

    # Zero hardcoded public numeric constants in ivn.bite
    numeric_consts = [
        name
        for name, val in vars(bite_mod).items()
        if not name.startswith("_") and isinstance(val, (int, float))
    ]
    assert numeric_consts == []

    # Verify Python 3.9 AST compatibility on both ivn/bite.py and ivn/geom/phantom_bite.py
    for mod in (bite_mod, PB):
        src_path = Path(mod.__file__)  # type: ignore[arg-type]
        source = src_path.read_text(encoding="utf-8")
        if sys.version_info >= (3, 9):
            ast.parse(source, filename=str(src_path), feature_version=(3, 9))


# ===========================================================================
# Part 2: Contract Behavioral Tests (XFAIL STRICT until WP A3-05)
# ===========================================================================


@_XFAIL_A3_05
@pytest.mark.parametrize(
    ("lower_rot", "lower_trans", "bite_rot", "bite_trans"),
    [
        ((37.5, -52.3, 128.4), (24.0, -18.5, 12.2), (-44.0, 31.2, -73.8), (-19.5, 28.0, -14.0)),
        ((-115.0, 44.2, -73.8), (-31.0, 42.5, -27.0), (63.4, -28.9, 141.5), (35.0, -29.0, 22.5)),
        ((82.1, 61.7, -145.6), (17.5, 53.0, -33.0), (-92.3, -47.6, 58.9), (-41.0, -16.5, 31.0)),
        ((-28.4, -77.9, 162.3), (-45.0, -21.0, 38.0), (118.2, -19.4, -121.7), (14.0, 48.5, -28.0)),
        ((143.0, -31.5, 49.2), (39.0, -37.0, -19.5), (-67.8, 54.1, 167.3), (-27.0, 19.0, 44.0)),
    ],
)
def test_contract_clean_se3_recovery_across_multiple_non_trivial_poses(
    lower_rot: tuple[float, float, float],
    lower_trans: tuple[float, float, float],
    bite_rot: tuple[float, float, float],
    bite_trans: tuple[float, float, float],
) -> None:
    """Contract 1: Exact SE(3) recovery across multiple randomized non-axis-aligned 3D poses."""
    p = PB.make_clean_bite_phantom(
        lower_rotation_deg=lower_rot,
        lower_translation_mm=lower_trans,
        bite_rotation_deg=bite_rot,
        bite_translation_mm=bite_trans,
        occlusal_gap_mm=0.25,
        seed=10,
    )

    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=SYNTH_BITE_CONFIG,
    )

    assert isinstance(res, BiteAlignmentResult)
    assert res.frame == "CBCT_LPS"
    assert res.review_status == "draft_ai"
    assert res.review_status != "approved"
    assert_rigid(res.T_lower_to_cbct, tol=1e-6, name="T_lower_to_cbct")
    assert_rigid(res.T_bite_to_cbct, tol=1e-6, name="T_bite_to_cbct")
    assert float(np.linalg.det(res.T_lower_to_cbct[:3, :3])) == pytest.approx(1.0, abs=1e-6)
    assert float(np.linalg.det(res.T_bite_to_cbct[:3, :3])) == pytest.approx(1.0, abs=1e-6)

    assert res.passed is True
    assert res.reasons == ()

    # Held-out lower TRE + pose accuracy (anti-dummy/anti-identity check)
    lower_tre = _rms_tre(apply(res.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"])
    assert lower_tre <= THAM_SO_MO_CLEAN_TRE_MM
    assert _rotation_error_deg(res.T_lower_to_cbct[:3, :3], p["gt_T_lower_to_cbct"][:3, :3]) <= THAM_SO_MO_ROT_ERR_DEG
    assert float(np.linalg.norm(res.T_lower_to_cbct[:3, 3] - p["gt_T_lower_to_cbct"][:3, 3])) <= THAM_SO_MO_TRANS_ERR_MM

    # Held-out bite TRE
    bite_tre = _rms_tre(apply(res.T_bite_to_cbct, p["eval_points_bite_ios"]), p["eval_points_bite_cbct"])
    assert bite_tre <= THAM_SO_MO_CLEAN_TRE_MM

    # Residuals, overlaps, scale, chirality det, occlusal clearance, provenance
    assert res.upper_residual_mm is not None and res.upper_residual_mm <= THAM_SO_MO_MAX_UPPER_RESIDUAL_MM
    assert res.lower_residual_mm is not None and res.lower_residual_mm <= THAM_SO_MO_MAX_LOWER_RESIDUAL_MM
    assert res.upper_p95_residual_mm is not None and res.upper_p95_residual_mm <= THAM_SO_MO_MAX_UPPER_P95_MM
    assert res.lower_p95_residual_mm is not None and res.lower_p95_residual_mm <= THAM_SO_MO_MAX_LOWER_P95_MM
    assert res.upper_overlap_ratio is not None and res.upper_overlap_ratio >= THAM_SO_MO_MIN_OVERLAP_UPPER
    assert res.lower_overlap_ratio is not None and res.lower_overlap_ratio >= THAM_SO_MO_MIN_OVERLAP_LOWER
    assert res.estimated_scale_upper is not None
    assert res.estimated_scale_upper == pytest.approx(1.0, abs=THAM_SO_MO_MAX_SCALE_DEV)
    assert res.estimated_scale_lower is not None
    assert res.estimated_scale_lower == pytest.approx(1.0, abs=THAM_SO_MO_MAX_SCALE_DEV)
    assert res.det_rotation_lower == pytest.approx(1.0, abs=1e-4)
    assert res.det_rotation_bite == pytest.approx(1.0, abs=1e-4)
    assert res.interpenetration_mm is not None and res.interpenetration_mm <= 0.05
    assert res.occlusal_clearance_mm is not None and res.occlusal_clearance_mm == pytest.approx(0.25, abs=0.10)
    assert isinstance(res.provenance, dict) and len(res.provenance) >= 1


@_XFAIL_A3_05
def test_contract_independent_upper_frame_transform_equivalence() -> None:
    """Contract 2: Passing upper_ios + verified T_upper_to_cbct matches CBCT_LPS upper input."""
    p = PB.make_clean_bite_phantom(
        upper_rotation_deg=(21.5, -16.0, 47.0),
        upper_translation_mm=(13.0, -22.5, 11.0),
        lower_rotation_deg=(-49.0, 38.0, 112.0),
        lower_translation_mm=(-26.0, 33.0, -15.0),
        bite_rotation_deg=(71.0, -29.0, -83.0),
        bite_translation_mm=(18.0, -27.0, 29.0),
        occlusal_gap_mm=0.25,
        seed=11,
    )

    res_cbct = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=SYNTH_BITE_CONFIG,
    )
    res_ios = align_bite(
        p["upper_ios_vertices"],
        p["upper_ios_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        T_upper_to_cbct=p["gt_T_upper_to_cbct"],
        config=SYNTH_BITE_CONFIG,
    )

    assert res_cbct.passed is True and res_ios.passed is True
    assert res_ios.frame == "CBCT_LPS"
    assert res_ios.review_status == "draft_ai"
    assert_rigid(res_cbct.T_lower_to_cbct, name="cbct_T_lower")
    assert_rigid(res_cbct.T_bite_to_cbct, name="cbct_T_bite")
    assert_rigid(res_ios.T_lower_to_cbct, name="ios_T_lower")
    assert_rigid(res_ios.T_bite_to_cbct, name="ios_T_bite")
    assert _rms_tre(apply(res_cbct.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"]) <= THAM_SO_MO_CLEAN_TRE_MM
    assert _rms_tre(apply(res_ios.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"]) <= THAM_SO_MO_CLEAN_TRE_MM
    assert _rms_tre(apply(res_ios.T_bite_to_cbct, p["eval_points_bite_ios"]), p["eval_points_bite_cbct"]) <= THAM_SO_MO_CLEAN_TRE_MM
    assert np.allclose(res_ios.T_lower_to_cbct, res_cbct.T_lower_to_cbct, atol=1e-4)
    assert np.allclose(res_ios.T_bite_to_cbct, res_cbct.T_bite_to_cbct, atol=1e-4)
    assert res_ios.occlusal_clearance_mm == pytest.approx(res_cbct.occlusal_clearance_mm, abs=1e-4)


@_XFAIL_A3_05
def test_contract_se3_composition_and_frame_equivariance() -> None:
    """Contract 3: Premultiplying lower by rigid M shifts T_lower_to_cbct to T_lower_to_cbct @ inv(M)."""
    p = PB.make_clean_bite_phantom(occlusal_gap_mm=0.25, seed=12)

    res1 = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=SYNTH_BITE_CONFIG,
    )
    assert res1.passed is True

    m_mat = np.eye(4, dtype=np.float64)
    m_mat[:3, :3] = Rotation.from_euler("xyz", (58.0, -41.0, 95.0), degrees=True).as_matrix()
    m_mat[:3, 3] = np.array([31.4, -27.2, 48.9], dtype=np.float64)
    assert_rigid(m_mat, name="equivariance_M")
    m_inv = np.linalg.inv(m_mat)

    lower_v_m = apply(m_mat, p["lower_ios_vertices"])
    res2 = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        lower_v_m,
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=SYNTH_BITE_CONFIG,
    )
    assert res2.passed is True
    assert_rigid(res2.T_lower_to_cbct, name="T_lower_equiv")

    expected_t_lower = res1.T_lower_to_cbct @ m_inv
    assert _rotation_error_deg(res2.T_lower_to_cbct[:3, :3], expected_t_lower[:3, :3]) <= 0.25
    assert float(np.linalg.norm(res2.T_lower_to_cbct[:3, 3] - expected_t_lower[:3, 3])) <= 0.15

    pts1 = apply(res1.T_lower_to_cbct, p["lower_ios_vertices"])
    pts2 = apply(res2.T_lower_to_cbct, lower_v_m)
    assert _rms_tre(pts1, pts2) <= 0.15
    assert np.allclose(res2.T_bite_to_cbct, res1.T_bite_to_cbct, atol=0.10)

    # Premultiplying bite by rigid B shifts T_bite_to_cbct to T_bite_to_cbct @ inv(B)
    b_mat = np.eye(4, dtype=np.float64)
    b_mat[:3, :3] = Rotation.from_euler("xyz", (-73.0, 29.0, -112.0), degrees=True).as_matrix()
    b_mat[:3, 3] = np.array([-18.0, 41.0, -23.0], dtype=np.float64)
    assert_rigid(b_mat, name="equivariance_B")
    b_inv = np.linalg.inv(b_mat)

    bite_v_b = apply(b_mat, p["bite_ios_vertices"])
    res3 = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        bite_v_b,
        p["bite_ios_faces"],
        config=SYNTH_BITE_CONFIG,
    )
    assert res3.passed is True
    expected_t_bite = res1.T_bite_to_cbct @ b_inv
    assert _rotation_error_deg(res3.T_bite_to_cbct[:3, :3], expected_t_bite[:3, :3]) <= 0.25
    assert _rms_tre(apply(res3.T_bite_to_cbct, bite_v_b), apply(res1.T_bite_to_cbct, p["bite_ios_vertices"])) <= 0.15
    assert _rms_tre(apply(res3.T_lower_to_cbct, p["lower_ios_vertices"]), pts1) <= 0.15


@_XFAIL_A3_05
@pytest.mark.parametrize("occlusal_gap_mm", [1.50, 0.25, 0.0])
def test_contract_occlusal_clearance_consistency(occlusal_gap_mm: float) -> None:
    """Contract 4: Aligned lower arch reproduces ground-truth occlusal clearance/contact and matches SDF."""
    p = PB.make_clean_bite_phantom(occlusal_gap_mm=occlusal_gap_mm, seed=13)
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=SYNTH_BITE_CONFIG,
    )
    assert_rigid(res.T_lower_to_cbct, name="occ_T_lower")
    assert_rigid(res.T_bite_to_cbct, name="occ_T_bite")
    assert res.passed is True
    assert _rms_tre(apply(res.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"]) <= THAM_SO_MO_CLEAN_TRE_MM
    assert _rms_tre(apply(res.T_bite_to_cbct, p["eval_points_bite_ios"]), p["eval_points_bite_cbct"]) <= THAM_SO_MO_CLEAN_TRE_MM
    assert res.interpenetration_mm is not None and res.interpenetration_mm <= 0.05
    assert res.occlusal_clearance_mm is not None
    assert res.occlusal_clearance_mm == pytest.approx(occlusal_gap_mm, abs=0.10)

    aligned_lower_v = apply(res.T_lower_to_cbct, p["lower_ios_vertices"])
    sdf_check = signed_distance_mesh_to_mesh(
        aligned_lower_v,
        p["lower_ios_faces"],
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        contact_tolerance_mm=0.10,
    )
    assert res.occlusal_clearance_mm == pytest.approx(sdf_check.min_signed_distance_mm, abs=0.02)
    assert res.interpenetration_mm == pytest.approx(sdf_check.max_penetration_mm, abs=0.02)


@_XFAIL_A3_05
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_contract_noisy_bite_scan_recovery_and_determinism(seed: int) -> None:
    """Contract 5: Realistic 0.15 mm surface noise recovers accurate pose deterministically."""
    p = PB.make_noisy_bite_phantom(
        bite_noise_sd_mm=0.15,
        arch_noise_sd_mm=0.03,
        bite_crop_mode="bilateral",
        occlusal_gap_mm=0.25,
        seed=seed,
    )
    res1 = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=NOISY_BITE_CONFIG,
    )
    res2 = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=NOISY_BITE_CONFIG,
    )

    assert_rigid(res1.T_lower_to_cbct, name="noisy_T_lower")
    assert_rigid(res1.T_bite_to_cbct, name="noisy_T_bite")
    assert res1.passed is True
    assert res1.reasons == ()
    assert res1.review_status == "draft_ai"

    # Bit-for-bit deterministic repeatability
    assert np.array_equal(res1.T_lower_to_cbct, res2.T_lower_to_cbct)
    assert np.array_equal(res1.T_bite_to_cbct, res2.T_bite_to_cbct)
    assert res1.reasons == res2.reasons

    tre = _rms_tre(apply(res1.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"])
    assert tre <= THAM_SO_MO_NOISY_TRE_MM
    assert res1.occlusal_clearance_mm is not None and res1.occlusal_clearance_mm == pytest.approx(0.25, abs=0.20)


@_XFAIL_A3_05
@pytest.mark.parametrize("seed", [16, 0, 1, 2])
def test_contract_unilateral_noisy_buccal_crop_recovery(seed: int) -> None:
    """Contract 5b: Realistic ipsilateral unilateral buccal crop (teeth 7..11) aligns accurately."""
    p = PB.make_noisy_bite_phantom(
        bite_noise_sd_mm=0.10,
        arch_noise_sd_mm=0.02,
        bite_crop_mode="unilateral",
        occlusal_gap_mm=0.25,
        seed=seed,
    )
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=UNILATERAL_BITE_CONFIG,
    )
    assert_rigid(res.T_lower_to_cbct, name="unilateral_T_lower")
    assert_rigid(res.T_bite_to_cbct, name="unilateral_T_bite")
    assert res.passed is True
    assert res.reasons == ()
    assert res.review_status == "draft_ai"
    tre = _rms_tre(apply(res.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"])
    assert tre <= THAM_SO_MO_NOISY_TRE_MM
    assert res.occlusal_clearance_mm is not None and res.occlusal_clearance_mm == pytest.approx(0.25, abs=0.20)


@_XFAIL_A3_05
def test_contract_optional_anchors_positive_recovery_with_upper_transform() -> None:
    """Contract 5c: Valid (bite_ios, arch_input) anchor pairs + T_upper_to_cbct recover accurate pose."""
    p = PB.make_bite_phantom(
        upper_rotation_deg=(19.0, -14.0, 38.0),
        upper_translation_mm=(11.0, -17.0, 9.0),
        lower_rotation_deg=(-43.0, 29.0, 121.0),
        lower_translation_mm=(-24.0, 31.0, -13.0),
        bite_rotation_deg=(64.0, -35.0, -91.0),
        bite_translation_mm=(16.0, -25.0, 24.0),
        bite_noise_sd_mm=0.10,
        arch_noise_sd_mm=0.02,
        occlusal_gap_mm=0.25,
        seed=17,
    )
    bv_cbct = p["bite_cbct_vertices_gt"]
    du = cKDTree(p["upper_cbct_vertices"]).query(bv_cbct)[0]
    dl = cKDTree(p["lower_cbct_vertices_gt"]).query(bv_cbct)[0]
    u_idxs = np.flatnonzero(du <= 0.6)
    l_idxs = np.flatnonzero(dl <= 0.6)
    sel_u = u_idxs[np.linspace(0, len(u_idxs) - 1, 4, dtype=int)]
    sel_l = l_idxs[np.linspace(0, len(l_idxs) - 1, 4, dtype=int)]

    rng = np.random.default_rng(170)
    inv_u = np.linalg.inv(p["gt_T_upper_to_cbct"])
    inv_l = np.linalg.inv(p["gt_T_lower_to_cbct"])
    inv_b = np.linalg.inv(p["gt_T_bite_to_cbct"])

    pts_u_cbct = bv_cbct[sel_u]
    pts_l_cbct = bv_cbct[sel_l]
    anchors_upper = (
        apply(inv_b, pts_u_cbct) + rng.normal(0.0, 0.35, size=(4, 3)),
        apply(inv_u, pts_u_cbct) + rng.normal(0.0, 0.35, size=(4, 3)),
    )
    anchors_lower = (
        apply(inv_b, pts_l_cbct) + rng.normal(0.0, 0.35, size=(4, 3)),
        apply(inv_l, pts_l_cbct) + rng.normal(0.0, 0.35, size=(4, 3)),
    )

    res = align_bite(
        p["upper_ios_vertices"],
        p["upper_ios_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        T_upper_to_cbct=p["gt_T_upper_to_cbct"],
        bite_anchors_upper=anchors_upper,
        bite_anchors_lower=anchors_lower,
        config=NOISY_BITE_CONFIG,
    )

    assert_rigid(res.T_lower_to_cbct, name="anchor_T_lower")
    assert_rigid(res.T_bite_to_cbct, name="anchor_T_bite")
    assert res.frame == "CBCT_LPS"
    assert res.review_status == "draft_ai"
    assert res.passed is True
    assert res.reasons == ()
    assert _rms_tre(apply(res.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"]) <= THAM_SO_MO_NOISY_TRE_MM
    assert _rms_tre(apply(res.T_bite_to_cbct, p["eval_points_bite_ios"]), p["eval_points_bite_cbct"]) <= THAM_SO_MO_NOISY_TRE_MM
    assert res.occlusal_clearance_mm is not None and res.occlusal_clearance_mm == pytest.approx(0.25, abs=0.20)


@_XFAIL_A3_05
def test_contract_mesh_io_roundtrip_end_to_end(tmp_path: Path) -> None:
    """Contract 6: End-to-end loading via ivn.mesh_io.load_mesh produces exact bite alignment."""
    p = PB.make_clean_bite_phantom(
        out_dir=tmp_path / "ply_roundtrip",
        upper_rotation_deg=(0.0, 0.0, 0.0),
        upper_translation_mm=(0.0, 0.0, 0.0),
        fmt="ply",
        seed=15,
    )
    u_v, u_f = load_mesh(p["upper_path"])
    l_v, l_f = load_mesh(p["lower_path"])
    b_v, b_f = load_mesh(p["bite_path"])

    res = align_bite(u_v, u_f, l_v, l_f, b_v, b_f, config=SYNTH_BITE_CONFIG)
    assert res.passed is True
    assert _rms_tre(apply(res.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"]) <= THAM_SO_MO_CLEAN_TRE_MM


@_XFAIL_A3_05
@pytest.mark.parametrize("scenario", ["upper_only_bite", "lower_only_bite"])
def test_contract_adversarial_single_arch_bite_must_fail_closed(scenario: str) -> None:
    """Adversarial 1: Single-arch-only bite scan MUST fail closed (never passed=True)."""
    p = PB.make_adversarial_bite_phantom(scenario, seed=21)
    try:
        res = align_bite(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            p["lower_ios_vertices"],
            p["lower_ios_faces"],
            p["bite_ios_vertices"],
            p["bite_ios_faces"],
            config=SYNTH_BITE_CONFIG,
        )
    except BiteError:
        return

    assert_rigid(res.T_lower_to_cbct, name=f"{scenario}_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"{scenario}_T_bite")
    assert res.passed is False
    assert len(res.reasons) >= 1
    assert res.review_status == "draft_ai"


@_XFAIL_A3_05
@pytest.mark.parametrize(
    "scenario",
    [
        "unit_lower_meters",
        "unit_lower_microns",
        "unit_bite_meters",
    ],
)
def test_contract_adversarial_wrong_unit_meshes_raise_bite_error(scenario: str) -> None:
    """Adversarial 2a: Out-of-bounds unit mismatches (m/µm) MUST fail closed in check_units -> BiteError."""
    p = PB.make_adversarial_bite_phantom(scenario, seed=22)
    with pytest.raises(BiteError):
        align_bite(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            p["lower_ios_vertices"],
            p["lower_ios_faces"],
            p["bite_ios_vertices"],
            p["bite_ios_faces"],
            config=SYNTH_BITE_CONFIG,
        )


@_XFAIL_A3_05
@pytest.mark.parametrize(
    "scenario",
    [
        "scale_lower_1.15",
        "scale_lower_0.85",
        "scale_bite_1.15",
        "scale_bite_0.85",
    ],
)
def test_contract_adversarial_scale_distortion_must_fail_closed(scenario: str) -> None:
    """Adversarial 2b: Isotropic scale distortion within [15, 200] mm MUST fail closed (SE(3) only)."""
    p = PB.make_adversarial_bite_phantom(scenario, seed=22)
    try:
        res = align_bite(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            p["lower_ios_vertices"],
            p["lower_ios_faces"],
            p["bite_ios_vertices"],
            p["bite_ios_faces"],
            config=SYNTH_BITE_CONFIG,
        )
    except BiteError:
        return

    assert_rigid(res.T_lower_to_cbct, name=f"{scenario}_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"{scenario}_T_bite")
    assert res.passed is False
    assert len(res.reasons) >= 1


@_XFAIL_A3_05
@pytest.mark.parametrize("scenario", ["reflect_lower", "reflect_bite"])
def test_contract_adversarial_mirror_reflection_must_fail_closed(scenario: str) -> None:
    """Adversarial 3: Left-handed chiral mirror mesh (det=-1) MUST fail closed."""
    p = PB.make_adversarial_bite_phantom(scenario, seed=23)
    try:
        res = align_bite(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            p["lower_ios_vertices"],
            p["lower_ios_faces"],
            p["bite_ios_vertices"],
            p["bite_ios_faces"],
            config=SYNTH_BITE_CONFIG,
        )
    except BiteError:
        return

    assert_rigid(res.T_lower_to_cbct, name=f"{scenario}_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"{scenario}_T_bite")
    assert res.passed is False
    assert len(res.reasons) >= 1


@_XFAIL_A3_05
def test_contract_adversarial_insufficient_overlap_must_fail_closed() -> None:
    """Adversarial 4: Too-small buccal bite patch MUST fail closed."""
    p = PB.make_adversarial_bite_phantom("insufficient_overlap", seed=24)
    try:
        res = align_bite(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            p["lower_ios_vertices"],
            p["lower_ios_faces"],
            p["bite_ios_vertices"],
            p["bite_ios_faces"],
            config=SYNTH_BITE_CONFIG,
        )
    except BiteError:
        return

    assert_rigid(res.T_lower_to_cbct, name="tiny_T_lower")
    assert_rigid(res.T_bite_to_cbct, name="tiny_T_bite")
    assert res.passed is False
    assert len(res.reasons) >= 1


@_XFAIL_A3_05
def test_contract_adversarial_severe_interpenetration_must_fail_closed() -> None:
    """Adversarial 5a: Lower jaw shifted 4 mm into upper jaw MUST fail closed on interpenetration gate."""
    p = PB.make_adversarial_bite_phantom("severe_interpenetration", seed=25)
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=SYNTH_BITE_CONFIG,
    )
    assert_rigid(res.T_lower_to_cbct, name="collision_T_lower")
    assert_rigid(res.T_bite_to_cbct, name="collision_T_bite")
    assert res.passed is False
    assert len(res.reasons) >= 1
    assert res.interpenetration_mm is not None and res.interpenetration_mm >= 2.0


@_XFAIL_A3_05
def test_contract_adversarial_swapped_patient_bite_must_fail_closed() -> None:
    """Adversarial 5b: Detached / swapped-patient bite scan MUST fail closed."""
    p = PB.make_adversarial_bite_phantom("swapped_bite", seed=26)
    try:
        res = align_bite(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            p["lower_ios_vertices"],
            p["lower_ios_faces"],
            p["bite_ios_vertices"],
            p["bite_ios_faces"],
            config=SYNTH_BITE_CONFIG,
        )
    except BiteError:
        return

    assert_rigid(res.T_lower_to_cbct, name="swapped_T_lower")
    assert_rigid(res.T_bite_to_cbct, name="swapped_T_bite")
    assert res.passed is False
    assert len(res.reasons) >= 1


@_XFAIL_A3_05
def test_contract_adversarial_corrupt_meshes_and_invalid_transforms_raise_bite_error() -> None:
    """Adversarial 6: Corrupt meshes (NaN/Inf/empty/degenerate/non-manifold/bool) & bad transforms -> BiteError."""
    p = PB.make_clean_bite_phantom(seed=27)
    u_v, u_f = p["upper_cbct_vertices"], p["upper_cbct_faces"]
    l_v, l_f = p["lower_ios_vertices"], p["lower_ios_faces"]
    b_v, b_f = p["bite_ios_vertices"], p["bite_ios_faces"]

    # Corrupt mesh injected into each of upper, lower, and bite
    for mode in ("nan", "inf", "empty", "bad_face_index", "degenerate", "non_manifold"):
        bu_v, bu_f = PB.make_corrupt_mesh_variant(u_v, u_f, mode)
        with pytest.raises(BiteError):
            align_bite(bu_v, bu_f, l_v, l_f, b_v, b_f, config=SYNTH_BITE_CONFIG)

        bl_v, bl_f = PB.make_corrupt_mesh_variant(l_v, l_f, mode)
        with pytest.raises(BiteError):
            align_bite(u_v, u_f, bl_v, bl_f, b_v, b_f, config=SYNTH_BITE_CONFIG)

        bb_v, bb_f = PB.make_corrupt_mesh_variant(b_v, b_f, mode)
        with pytest.raises(BiteError):
            align_bite(u_v, u_f, l_v, l_f, bb_v, bb_f, config=SYNTH_BITE_CONFIG)

    # Boolean dtype arrays rejected
    with pytest.raises(BiteError):
        align_bite(u_v.astype(bool), u_f, l_v, l_f, b_v, b_f, config=SYNTH_BITE_CONFIG)
    with pytest.raises(BiteError):
        align_bite(u_v, u_f, l_v, l_f, b_v, b_f.astype(bool), config=SYNTH_BITE_CONFIG)

    # Invalid / non-rigid T_upper_to_cbct rejected
    reflect_mat = np.diag([-1.0, 1.0, 1.0, 1.0])
    scale_mat = np.diag([1.5, 1.5, 1.5, 1.0])
    nan_mat = np.eye(4, dtype=np.float64)
    nan_mat[0, 3] = float("nan")
    for bad_t in (reflect_mat, scale_mat, nan_mat, np.eye(3, dtype=np.float64)):
        with pytest.raises(BiteError):
            align_bite(
                u_v,
                u_f,
                l_v,
                l_f,
                b_v,
                b_f,
                T_upper_to_cbct=bad_t,
                config=SYNTH_BITE_CONFIG,
            )

    # Invalid optional bite_anchors_* pairs (wrong count, shape, NaN, bool, non-2-tuple) rejected fail-closed
    pts3 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    pts2 = pts3[:2]
    pts_nan = pts3.copy()
    pts_nan[0, 0] = float("nan")
    for bad_anchors in (
        (pts2, pts2),
        (pts3, pts2),
        (pts3, pts_nan),
        (pts3.astype(bool), pts3),
        (pts3, pts3.astype(bool)),
        (pts3,),
        (pts3, None),
    ):
        with pytest.raises(BiteError):
            align_bite(
                u_v,
                u_f,
                l_v,
                l_f,
                b_v,
                b_f,
                bite_anchors_upper=bad_anchors,  # type: ignore[arg-type]
                config=SYNTH_BITE_CONFIG,
            )
        with pytest.raises(BiteError):
            align_bite(
                u_v,
                u_f,
                l_v,
                l_f,
                b_v,
                b_f,
                bite_anchors_lower=bad_anchors,  # type: ignore[arg-type]
                config=SYNTH_BITE_CONFIG,
            )


@_XFAIL_A3_05
def test_contract_invalid_config_raises_bite_error() -> None:
    """Contract 7: Invalid, negative, NaN, Inf, or bool thresholds in BiteConfig raise BiteError."""
    p = PB.make_clean_bite_phantom(seed=28)
    u_v, u_f = p["upper_cbct_vertices"], p["upper_cbct_faces"]
    l_v, l_f = p["lower_ios_vertices"], p["lower_ios_faces"]
    b_v, b_f = p["bite_ios_vertices"], p["bite_ios_faces"]

    with pytest.raises(BiteError):
        align_bite(u_v, u_f, l_v, l_f, b_v, b_f, config=None)  # type: ignore[arg-type]

    bad_overrides: list[dict[str, Any]] = [
        {"max_upper_residual_mm": -0.1},
        {"max_lower_residual_mm": float("nan")},
        {"max_upper_p95_residual_mm": float("inf")},
        {"max_lower_p95_residual_mm": True},
        {"min_overlap_ratio_upper": 0.0},
        {"min_overlap_ratio_upper": 1.2},
        {"min_overlap_ratio_lower": -0.1},
        {"inlier_distance_mm": 0.0},
        {"inlier_distance_mm": -0.5},
        {"max_scale_deviation": -0.01},
        {"max_interpenetration_mm": -0.1},
        {"max_interpenetration_mm": False},
        {"min_unit_extent_mm": 0.0},
        {"min_unit_extent_mm": 200.0, "max_unit_extent_mm": 200.0},
        {"min_unit_extent_mm": 250.0, "max_unit_extent_mm": 200.0},
    ]
    for ov in bad_overrides:
        bad_cfg = dataclasses.replace(SYNTH_BITE_CONFIG, **ov)
        with pytest.raises(BiteError):
            align_bite(u_v, u_f, l_v, l_f, b_v, b_f, config=bad_cfg)


@_XFAIL_A3_05
def test_contract_evaluate_bite_gates_isolated_failures_and_missing_metrics() -> None:
    """Contract 8: Every gate in evaluate_bite_gates fails closed independently, on invalid config, and on None/NaN/Inf/bool."""
    passed, reasons = evaluate_bite_gates(**_passing_gate_kwargs())
    assert passed is True
    assert reasons == ()

    # Invalid config passed directly to evaluate_bite_gates MUST raise BiteError
    for bad_cfg in (
        None,
        dataclasses.replace(SYNTH_BITE_CONFIG, max_upper_residual_mm=-0.1),
        dataclasses.replace(SYNTH_BITE_CONFIG, max_interpenetration_mm=True),  # type: ignore[arg-type]
        dataclasses.replace(SYNTH_BITE_CONFIG, min_unit_extent_mm=200.0, max_unit_extent_mm=200.0),
    ):
        kw_bad_cfg = _passing_gate_kwargs()
        kw_bad_cfg["config"] = bad_cfg
        with pytest.raises(BiteError):
            evaluate_bite_gates(**kw_bad_cfg)

    single_failures = [
        ("upper_residual_mm", THAM_SO_MO_MAX_UPPER_RESIDUAL_MM + 0.15),
        ("lower_residual_mm", THAM_SO_MO_MAX_LOWER_RESIDUAL_MM + 0.15),
        ("upper_p95_residual_mm", THAM_SO_MO_MAX_UPPER_P95_MM + 0.25),
        ("lower_p95_residual_mm", THAM_SO_MO_MAX_LOWER_P95_MM + 0.25),
        ("upper_overlap_ratio", THAM_SO_MO_MIN_OVERLAP_UPPER - 0.05),
        ("lower_overlap_ratio", THAM_SO_MO_MIN_OVERLAP_LOWER - 0.05),
        ("estimated_scale_upper", 1.15),
        ("estimated_scale_lower", 0.85),
        ("det_rotation_lower", -1.0),
        ("det_rotation_bite", -1.0),
        ("det_rotation_lower", 0.5),
        ("det_rotation_bite", 0.0),
        ("interpenetration_mm", THAM_SO_MO_MAX_INTERPENETRATION_MM + 0.50),
        # Out-of-domain / negative / >1 / <=0 / bool values MUST fail closed
        ("upper_residual_mm", -0.01),
        ("lower_residual_mm", -0.01),
        ("upper_p95_residual_mm", -0.01),
        ("lower_p95_residual_mm", -0.01),
        ("upper_overlap_ratio", -0.05),
        ("upper_overlap_ratio", 1.05),
        ("lower_overlap_ratio", -0.05),
        ("lower_overlap_ratio", 1.05),
        ("estimated_scale_upper", 0.0),
        ("estimated_scale_upper", -1.0),
        ("estimated_scale_lower", 0.0),
        ("estimated_scale_lower", -1.0),
        ("interpenetration_mm", -0.01),
        ("upper_residual_mm", True),
        ("lower_overlap_ratio", True),
        ("estimated_scale_upper", False),
        ("interpenetration_mm", True),
        # Missing / non-finite values MUST fail closed
        ("upper_residual_mm", None),
        ("lower_residual_mm", float("nan")),
        ("upper_p95_residual_mm", float("inf")),
        ("lower_p95_residual_mm", None),
        ("upper_overlap_ratio", None),
        ("lower_overlap_ratio", float("nan")),
        ("estimated_scale_upper", None),
        ("estimated_scale_lower", float("inf")),
        ("det_rotation_lower", float("nan")),
        ("det_rotation_bite", float("inf")),
        ("interpenetration_mm", None),
        ("interpenetration_mm", float("nan")),
    ]
    for field_name, bad_val in single_failures:
        kw = _passing_gate_kwargs()
        kw[field_name] = bad_val
        p_out, r_out = evaluate_bite_gates(**kw)
        assert p_out is False, f"Gate unexpectedly passed for {field_name}={bad_val!r}"
        assert len(r_out) >= 1
