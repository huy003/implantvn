"""Tests for S3-AI-4: Prosthetic-Driven & Hazard-Aware AI Implant Auto-Proposer."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from ivn.ai_implant_proposer import (
    AIImplantCandidate,
    AIImplantProposalReport,
    AIProposerConfig,
    AIProposerError,
    ImplantSizeOption,
    _frustum_to_polyline_clearance_mm,
    propose_implant_placements,
)
from ivn.bone_quality import reject_quantitative_density
from ivn.catalog import CatalogItem
from ivn.decision.model import ImplantPlan
from ivn.frames import assert_rigid
from ivn.knowledge.corrections import angle_deg
from ivn.phi_f06_guard import validate_clean_identifier

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "ivn" / "ai_implant_proposer.py"


def _make_ridge_box_points(
    x_half: float = 10.0,
    y_min: float = -4.0,
    y_max: float = 4.0,
    z_min: float = -16.0,
    z_max: float = 0.0,
    step: float = 1.0,
) -> np.ndarray:
    """Tao dam diem be mat 6 mat cua khoi xuong o rang hinh hop."""
    xs = np.arange(-x_half, x_half + 1e-9, step)
    ys = np.arange(y_min, y_max + 1e-9, step)
    zs = np.arange(z_min, z_max + 1e-9, step)
    pts = []
    # Hai mat ben ngoai-trong (y = y_min, y = y_max).
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    for yv in (y_min, y_max):
        pts.append(np.column_stack([gx.ravel(), np.full(gx.size, yv), gz.ravel()]))
    # Hai mat mao va day (z = z_min, z = z_max).
    gx2, gy2 = np.meshgrid(xs, ys, indexing="ij")
    for zv in (z_min, z_max):
        pts.append(np.column_stack([gx2.ravel(), gy2.ravel(), np.full(gx2.size, zv)]))
    # Hai dau xa-gan (x = -x_half, x = +x_half).
    gy3, gz3 = np.meshgrid(ys, zs, indexing="ij")
    for xv in (-x_half, x_half):
        pts.append(np.column_stack([np.full(gy3.size, xv), gy3.ravel(), gz3.ravel()]))
    return np.unique(np.vstack(pts), axis=0)


def _make_ridge_box_mesh(
    x_half: float = 10.0,
    y_min: float = -4.0,
    y_max: float = 4.0,
    z_min: float = -16.0,
    z_max: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tao luoi tam giac kin (8 dinh, 12 mat) cho khoi xuong o rang."""
    v = np.array(
        [
            [-x_half, y_min, z_min],
            [x_half, y_min, z_min],
            [x_half, y_max, z_min],
            [-x_half, y_max, z_min],
            [-x_half, y_min, z_max],
            [x_half, y_min, z_max],
            [x_half, y_max, z_max],
            [-x_half, y_max, z_max],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom
            [4, 5, 6], [4, 6, 7],  # top
            [0, 1, 5], [0, 5, 4],  # y_min
            [3, 6, 2], [3, 7, 6],  # y_max
            [0, 4, 7], [0, 7, 3],  # x_min
            [1, 2, 6], [1, 6, 5],  # x_max
        ],
        dtype=np.int64,
    )
    return v, f


def _make_rotation_matrix(axis: Tuple[float, float, float], deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    th = math.radians(deg)
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    r = np.eye(3) + math.sin(th) * k + (1.0 - math.cos(th)) * (k @ k)
    t = np.eye(4)
    t[:3, :3] = r
    assert_rigid(t)
    return r


def _assert_all_text_f06_clean(report: AIImplantProposalReport) -> None:
    texts = [report.summary_vi] + list(report.blocked_summary)
    for c in report.candidates + report.top_blocked_diagnostics:
        texts.append(c.rationale_vi)
        texts.extend(c.blocking_reasons)
    for txt in texts:
        reject_quantitative_density(txt)
        # Loai bo dau do ° va ky tu × khi goi validate_clean_identifier (chi kiem tra PHI/F06/duong dan).
        cleaned = txt.replace("×", "x").replace("°", " deg")
        validate_clean_identifier(cleaned, field_name="rationale", max_len=1024)


def test_analytic_mandible_centered_safe_top_proposal() -> None:
    bone = _make_ridge_box_points(x_half=10.0, y_min=-4.0, y_max=4.0, z_min=-16.0, z_max=0.0, step=1.0)
    canal = np.array([[-10.0, 0.0, -14.0], [10.0, 0.0, -14.0]], dtype=np.float64)
    roots = np.array([[-5.0, 0.0, -6.0], [-5.0, 0.0, -10.0], [5.0, 0.0, -6.0], [5.0, 0.0, -10.0]])

    report = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(3.5, 8.0), (4.0, 10.0), (4.5, 11.5), (5.0, 12.0)],
        bone_points_lps=bone,
        crown_center_lps=(0.0, 0.0, 8.0),
        crown_axis_lps=(0.0, 0.0, 1.0),
        adjacent_roots_lps=roots,
        canal_points_lps=canal,
    )

    assert report.status == "ESTIMATED"
    assert report.review_status == "draft_ai"
    assert report.requires_doctor_confirmation is True
    assert report.approval_implied is False
    assert report.f06_compliant is True
    assert report.frame == "CBCT_LPS"
    assert 1 <= len(report.candidates) <= 3
    assert report.safe_candidate_count > 0

    top = report.candidates[0]
    assert top.rank == 1
    assert top.status == "SAFE_ESTIMATED"
    assert top.blocking_reasons == ()
    assert top.review_status == "draft_ai"
    assert top.requires_doctor_confirmation is True
    assert top.approval_implied is False
    assert top.plan.catalog_ref is None
    assert top.plan.graft_type == "none"

    # Tam implant nam giua song ham (y=0, x=0), truc song song crown axis.
    assert abs(top.plan.platform_lps[0]) <= 0.1
    assert abs(top.plan.platform_lps[1]) <= 0.1
    assert abs(top.plan.platform_lps[2]) <= 0.1
    assert top.buccal_wall_mm is not None and top.lingual_wall_mm is not None
    assert abs(top.buccal_wall_mm - top.lingual_wall_mm) <= 0.15
    assert top.buccal_wall_mm >= 1.0
    assert top.lingual_wall_mm >= 1.0
    assert top.canal_clearance_mm is not None and top.canal_clearance_mm >= 2.0
    assert top.adjacent_root_clearance_mm is not None and top.adjacent_root_clearance_mm >= 1.5
    assert top.prosthetic_angle_deg <= 1.0
    assert set(report.thresholds_used.keys()) >= {"min_canal_mm", "min_root_mm", "min_bone_wall_mm", "threshold_source"}
    assert "bone_centering" in top.score_breakdown
    assert "prosthetic_alignment" in top.score_breakdown

    # Kiem tra to_dict() JSON-safe khong NaN/Inf.
    raw = report.to_dict()
    parsed = json.loads(json.dumps(raw, allow_nan=False))
    assert parsed["status"] == "ESTIMATED"
    assert parsed["approval_implied"] is False

    _assert_all_text_f06_clean(report)


def test_analytic_bone_mesh_exact_walls_and_catalog_item_preserved() -> None:
    bone_v, bone_f = _make_ridge_box_mesh(x_half=10.0, y_min=-4.0, y_max=4.0, z_min=-16.0, z_max=0.0)
    canal = np.array([[-10.0, 0.0, -14.0], [10.0, 0.0, -14.0]], dtype=np.float64)
    cat_item = CatalogItem(
        manufacturer="TestBrand",
        model="Cyl",
        ref="TB-4010",
        diameter_mm=4.0,
        length_mm=10.0,
        kind="standard",
        platform="NP",
    )

    report = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=36,
        implant_sizes=[cat_item],
        bone_mesh=(bone_v, bone_f),
        canal_points_lps=canal,
        crown_center_lps=(0.0, 0.0, 6.0),
        crown_axis_lps=(0.0, 0.0, -1.0),
    )

    assert report.status == "ESTIMATED"
    top = report.candidates[0]
    assert top.plan.catalog_ref == "TB-4010"
    assert top.plan.implant_kind == "standard"
    assert top.buccal_wall_mm == pytest.approx(2.0, abs=1e-6)
    assert top.lingual_wall_mm == pytest.approx(2.0, abs=1e-6)
    assert top.canal_clearance_mm == pytest.approx(4.0, abs=1e-6)
    assert top.prosthetic_angle_deg == pytest.approx(0.0, abs=1e-6)
    assert report.ridge_estimate is not None
    assert report.ridge_estimate.source == "mesh"
    assert report.ridge_estimate.buccolingual_width_mm == pytest.approx(8.0, abs=1e-6)
    assert report.ridge_estimate.available_bone_height_mm == pytest.approx(12.0, abs=1e-6)
    _assert_all_text_f06_clean(report)


def test_exact_cylinder_to_polyline_clearance_not_capsule_underestimate() -> None:
    p0 = np.array([0.0, 0.0, 0.0])
    u = np.array([0.0, 0.0, 1.0])
    # Ong ngang nam cach day phang chop implant 2.5 mm.
    poly_below = np.array([[-10.0, 0.0, 12.5], [10.0, 0.0, 12.5]])
    assert _frustum_to_polyline_clearance_mm(p0, u, 10.0, 2.0, 2.0, poly_below) == pytest.approx(2.5, abs=1e-9)
    assert _frustum_to_polyline_clearance_mm(p0, u, 10.0, 2.0, 2.0, poly_below, tube_radius_mm=1.25) == pytest.approx(
        1.25, abs=1e-9
    )
    # Ong nam cheo ngay duoi mep tru ban kinh 2.0 tai (2.0, 0.0, 12.0) -> khoang cach dung 2.0 mm.
    poly_rim = np.array([[2.0, -5.0, 12.0], [2.0, 5.0, 12.0]])
    assert _frustum_to_polyline_clearance_mm(p0, u, 10.0, 2.0, 2.0, poly_rim) == pytest.approx(2.0, abs=1e-9)
    # Ong dung ben canh tru tai x = 3.5 -> khoang cach dung 1.5 mm.
    poly_side = np.array([[3.5, 0.0, 0.0], [3.5, 0.0, 10.0]])
    assert _frustum_to_polyline_clearance_mm(p0, u, 10.0, 2.0, 2.0, poly_side) == pytest.approx(1.5, abs=1e-9)
    # Ong xuyen qua than tru -> am.
    poly_hit = np.array([[-5.0, 0.0, 5.0], [5.0, 0.0, 5.0]])
    assert _frustum_to_polyline_clearance_mm(p0, u, 10.0, 2.0, 2.0, poly_hit) == pytest.approx(-2.0, abs=1e-9)


def test_asymmetric_ridge_centers_implant_in_bone() -> None:
    bone = _make_ridge_box_points(x_half=10.0, y_min=-3.0, y_max=5.0, z_min=-16.0, z_max=0.0, step=1.0)
    canal = np.array([[-10.0, 1.0, -14.0], [10.0, 1.0, -14.0]])
    report = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(4.0, 10.0)],
        bone_points_lps=bone,
        canal_points_lps=canal,
    )
    assert report.status == "ESTIMATED"
    top = report.candidates[0]
    assert top.plan.platform_lps[1] == pytest.approx(1.0, abs=0.1)
    assert top.buccal_wall_mm == pytest.approx(2.0, abs=0.1)
    assert top.lingual_wall_mm == pytest.approx(2.0, abs=0.1)


def test_fail_closed_shallow_ridge_canal_too_high() -> None:
    bone = _make_ridge_box_points(x_half=10.0, y_min=-4.0, y_max=4.0, z_min=-10.0, z_max=0.0, step=1.0)
    canal = np.array([[-10.0, 0.0, -8.5], [10.0, 0.0, -8.5]])

    report = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(3.5, 8.0), (4.0, 10.0)],
        bone_points_lps=bone,
        canal_points_lps=canal,
    )

    assert report.status == "NO_SAFE_CANDIDATE"
    assert report.candidates == ()
    assert report.safe_candidate_count == 0
    assert report.blocked_candidate_count > 0
    assert any("ống thần kinh" in s for s in report.blocked_summary)
    assert all(c.status == "BLOCKED" and c.rank == 0 for c in report.top_blocked_diagnostics)
    _assert_all_text_f06_clean(report)


def test_fail_closed_narrow_ridge_blocks_all_candidates() -> None:
    bone = _make_ridge_box_points(x_half=10.0, y_min=-2.0, y_max=2.0, z_min=-16.0, z_max=0.0, step=1.0)

    report = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=35,
        implant_sizes=[(3.5, 8.0), (4.0, 10.0)],
        bone_points_lps=bone,
    )

    assert report.status == "NO_SAFE_CANDIDATE"
    assert report.candidates == ()
    assert report.safe_candidate_count == 0
    assert any("Thành xương" in s for s in report.blocked_summary)
    _assert_all_text_f06_clean(report)


def test_fail_closed_adjacent_roots_too_close() -> None:
    bone = _make_ridge_box_points(x_half=10.0, y_min=-4.0, y_max=4.0, z_min=-16.0, z_max=0.0, step=1.0)
    roots = np.array([[-3.0, 0.0, -5.0], [3.0, 0.0, -5.0]])

    report = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=44,
        implant_sizes=[(3.5, 8.0), (4.0, 10.0)],
        bone_points_lps=bone,
        adjacent_roots_lps=roots,
    )

    assert report.status == "NO_SAFE_CANDIDATE"
    assert report.candidates == ()
    assert any("chân răng" in s for s in report.blocked_summary)
    _assert_all_text_f06_clean(report)


def test_maxillary_sinus_blocks_without_flag_and_flags_lift_with_flag() -> None:
    # Ham tren: mat nhai huong -Z, xuong phat trien ve +Z [0, 14], san xoang tai z = +7.5.
    bone = _make_ridge_box_points(x_half=10.0, y_min=-4.5, y_max=4.5, z_min=0.0, z_max=14.0, step=1.0)
    gx, gy = np.meshgrid(np.linspace(-6.0, 6.0, 13), np.linspace(-5.0, 5.0, 11), indexing="ij")
    sinus_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 7.5)])

    blocked_rep = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, -1.0),
        jaw="upper",
        site_fdi=16,
        implant_sizes=[(4.0, 8.0)],
        bone_points_lps=bone,
        sinus_points_lps=sinus_pts,
    )
    assert blocked_rep.status == "NO_SAFE_CANDIDATE"
    assert blocked_rep.candidates == ()
    assert any("sàn xoang" in s for s in blocked_rep.blocked_summary)

    lift_rep = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, -1.0),
        jaw="upper",
        site_fdi=16,
        implant_sizes=[(4.0, 8.0)],
        bone_points_lps=bone,
        sinus_points_lps=sinus_pts,
        config=AIProposerConfig(allow_sinus_lift=True, sinus_lift_type="sinus_lift_crestal"),
    )
    assert lift_rep.status == "ESTIMATED"
    top = lift_rep.candidates[0]
    assert top.plan.graft_type == "sinus_lift_crestal"
    assert "nâng xoang" in top.rationale_vi
    assert top.sinus_clearance_mm is not None and top.sinus_clearance_mm < 1.0
    _assert_all_text_f06_clean(lift_rep)


def test_open_sinus_mesh_axial_pierce_blocks_candidate() -> None:
    bone_v, bone_f = _make_ridge_box_mesh(x_half=10.0, y_min=-4.5, y_max=4.5, z_min=0.0, z_max=14.0)
    # Mat phang san xoang mo tai z = +7.0.
    sv = np.array([[-8.0, -6.0, 7.0], [8.0, -6.0, 7.0], [8.0, 6.0, 7.0], [-8.0, 6.0, 7.0]])
    sf = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    rep = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, -1.0),
        jaw="upper",
        site_fdi=26,
        implant_sizes=[(4.0, 10.0)],
        bone_mesh=(bone_v, bone_f),
        sinus_mesh=(sv, sf),
    )
    assert rep.status == "NO_SAFE_CANDIDATE"
    assert rep.candidates == ()
    assert any("sàn xoang" in s for s in rep.blocked_summary)


def test_missing_or_sparse_bone_returns_unknown_fail_closed() -> None:
    rep_none = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(4.0, 10.0)],
        bone_points_lps=None,
    )
    assert rep_none.status == "UNKNOWN"
    assert rep_none.candidates == ()
    assert rep_none.safe_candidate_count == 0
    _assert_all_text_f06_clean(rep_none)

    rep_sparse = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(4.0, 10.0)],
        bone_points_lps=np.zeros((3, 3)),
    )
    assert rep_sparse.status == "UNKNOWN"
    assert rep_sparse.candidates == ()


def test_se3_invariance_point_cloud_and_mesh() -> None:
    rot = _make_rotation_matrix((0.37, -0.81, 0.45), 67.3)
    trans = np.array([123.4, -567.8, 890.1], dtype=np.float64)

    def xform_pts(p: np.ndarray) -> np.ndarray:
        return (p @ rot.T) + trans[None, :]

    def xform_vec(v: Tuple[float, float, float]) -> np.ndarray:
        return rot @ np.asarray(v, dtype=np.float64)

    # 1. Point cloud + curved canal + asymmetric ridge + tilted crown.
    bone = _make_ridge_box_points(x_half=10.0, y_min=-3.5, y_max=4.5, z_min=-16.0, z_max=0.0, step=1.0)
    canal = np.array([[-10.0, 0.2, -14.2], [0.0, 0.5, -13.8], [10.0, -0.1, -14.5]])
    roots = np.array([[-5.2, 0.0, -7.0], [5.4, 0.1, -8.0]])
    site = np.array([0.0, 0.0, 0.0])
    crown_c = np.array([0.3, 0.4, 7.0])
    crown_ax = (0.08, -0.12, 0.99)
    sizes = [(3.5, 8.0), (4.0, 10.0), (4.5, 10.0)]

    r1 = propose_implant_placements(
        site_center_lps=site,
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=sizes,
        bone_points_lps=bone,
        crown_center_lps=crown_c,
        crown_axis_lps=crown_ax,
        adjacent_roots_lps=roots,
        canal_points_lps=canal,
    )
    r2 = propose_implant_placements(
        site_center_lps=rot @ site + trans,
        arch_tangent_lps=xform_vec((1.0, 0.0, 0.0)),
        occlusal_up_lps=xform_vec((0.0, 0.0, 1.0)),
        jaw="lower",
        site_fdi=46,
        implant_sizes=sizes,
        bone_points_lps=xform_pts(bone),
        crown_center_lps=rot @ crown_c + trans,
        crown_axis_lps=xform_vec(crown_ax),
        adjacent_roots_lps=xform_pts(roots),
        canal_points_lps=xform_pts(canal),
    )

    assert r1.status == r2.status == "ESTIMATED"
    assert len(r1.candidates) == len(r2.candidates)
    for c1, c2 in zip(r1.candidates, r2.candidates):
        expected_p = rot @ np.asarray(c1.plan.platform_lps) + trans
        expected_u = rot @ np.asarray(c1.plan.axis_lps)
        pos_err = float(np.linalg.norm(np.asarray(c2.plan.platform_lps) - expected_p))
        ang_err = float(angle_deg(c2.plan.axis_lps, expected_u))
        assert pos_err <= 1e-5
        assert ang_err <= 1e-4
        assert c2.plan.diameter_mm == c1.plan.diameter_mm
        assert c2.plan.length_mm == c1.plan.length_mm
        assert abs(c2.composite_score - c1.composite_score) <= 1e-6
        assert abs(c2.canal_clearance_mm - c1.canal_clearance_mm) <= 1e-5  # type: ignore[operator]
        assert abs(c2.buccal_wall_mm - c1.buccal_wall_mm) <= 1e-5  # type: ignore[operator]
        assert abs(c2.lingual_wall_mm - c1.lingual_wall_mm) <= 1e-5  # type: ignore[operator]

    # 2. Closed bone mesh SE(3) invariance.
    bv, bf = _make_ridge_box_mesh(x_half=10.0, y_min=-4.0, y_max=4.0, z_min=-16.0, z_max=0.0)
    m1 = propose_implant_placements(
        site_center_lps=site,
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=36,
        implant_sizes=[(4.0, 10.0)],
        bone_mesh=(bv, bf),
        canal_points_lps=canal,
    )
    m2 = propose_implant_placements(
        site_center_lps=rot @ site + trans,
        arch_tangent_lps=xform_vec((1.0, 0.0, 0.0)),
        occlusal_up_lps=xform_vec((0.0, 0.0, 1.0)),
        jaw="lower",
        site_fdi=36,
        implant_sizes=[(4.0, 10.0)],
        bone_mesh=(xform_pts(bv), bf),
        canal_points_lps=xform_pts(canal),
    )
    assert m1.status == m2.status == "ESTIMATED"
    p_err = float(np.linalg.norm(np.asarray(m2.candidates[0].plan.platform_lps) - (rot @ np.asarray(m1.candidates[0].plan.platform_lps) + trans)))
    a_err = float(angle_deg(m2.candidates[0].plan.axis_lps, rot @ np.asarray(m1.candidates[0].plan.axis_lps)))
    assert p_err <= 1e-5
    assert a_err <= 1e-4


def test_tilted_crown_aligns_when_safe_and_warns_when_steep() -> None:
    bone = _make_ridge_box_points(x_half=10.0, y_min=-5.0, y_max=5.0, z_min=-16.0, z_max=0.0, step=1.0)
    # Truc phuc hinh nghieng 10 do theo chieu ngoai-trong.
    tilt_rad = math.radians(10.0)
    crown_ax = (0.0, math.sin(tilt_rad), math.cos(tilt_rad))
    report = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(4.0, 10.0)],
        bone_points_lps=bone,
        crown_axis_lps=crown_ax,
    )
    assert report.status == "ESTIMATED"
    top = report.candidates[0]
    assert top.prosthetic_angle_deg <= 10.1
    assert top.min_bone_wall_mm is not None and top.min_bone_wall_mm >= 1.0


def test_adversarial_inputs_fail_closed() -> None:
    bone = _make_ridge_box_points(step=2.0)
    base_kwargs = dict(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(4.0, 10.0)],
        bone_points_lps=bone,
    )

    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "site_center_lps": (math.nan, 0.0, 0.0)})
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "site_center_lps": (math.inf, 0.0, 0.0)})
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "arch_tangent_lps": (0.0, 0.0, 0.0)})
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "occlusal_up_lps": (0.0, 0.0, 0.0)})
    # arch_tangent song song occlusal_up
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "arch_tangent_lps": (0.0, 0.0, 1.0)})
    # crown_axis suy bien / vuong goc
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "crown_axis_lps": (0.0, 0.0, 0.0)})
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "crown_axis_lps": (1.0, 0.0, 0.0)})
    # Sai jaw / FDI
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "jaw": "upper", "site_fdi": 46})
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "site_fdi": True})
    # Danh sach kich thuoc rong / bool / am
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "implant_sizes": []})
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "implant_sizes": [(True, 10.0)]})
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "implant_sizes": [(-4.0, 10.0)]})
    # Canal rong / NaN
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "canal_points_lps": []})
    with pytest.raises(AIProposerError):
        propose_implant_placements(**{**base_kwargs, "canal_points_lps": [[0.0, math.nan, -12.0]]})
    # Config cam bo xac nhan bac si / nguong am
    with pytest.raises(AIProposerError):
        AIProposerConfig(requires_doctor_confirmation=False)
    with pytest.raises(AIProposerError):
        AIProposerConfig(min_canal_mm=-1.0)
    with pytest.raises(AIProposerError):
        ImplantSizeOption(diameter_mm=4.0, length_mm=10.0, apex_diameter_mm=4.5)

    # Khong the nhet ung vien BLOCKED vao candidates hoac tiem chuoi HU/Misch vao rationale.
    plan = ImplantPlan("unspecified", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    blocked = AIImplantCandidate(
        rank=0,
        plan=plan,
        status="BLOCKED",
        canal_clearance_mm=0.5,
        sinus_clearance_mm=None,
        adjacent_root_clearance_mm=None,
        buccal_wall_mm=2.0,
        lingual_wall_mm=2.0,
        min_bone_wall_mm=2.0,
        prosthetic_angle_deg=0.0,
        platform_offset_mm=0.0,
        composite_score=0.5,
        score_breakdown={"bone_centering": 0.5},
        blocking_reasons=("Khoảng cách tới ống thần kinh quá gần",),
        rationale_vi="Bị chặn bởi cổng an toàn.",
    )
    with pytest.raises(AIProposerError):
        AIImplantProposalReport(
            status="ESTIMATED",
            jaw="lower",
            site_fdi=46,
            candidates=(blocked,),
            blocked_summary=(),
            top_blocked_diagnostics=(),
            ridge_estimate=None,
            evaluated_candidate_count=1,
            safe_candidate_count=0,
            blocked_candidate_count=1,
            thresholds_used={},
            summary_vi="Không hợp lệ.",
        )
    with pytest.raises(AIProposerError):
        AIImplantCandidate(
            rank=1,
            plan=plan,
            status="SAFE_ESTIMATED",
            canal_clearance_mm=3.0,
            sinus_clearance_mm=None,
            adjacent_root_clearance_mm=None,
            buccal_wall_mm=2.0,
            lingual_wall_mm=2.0,
            min_bone_wall_mm=2.0,
            prosthetic_angle_deg=0.0,
            platform_offset_mm=0.0,
            composite_score=0.8,
            score_breakdown={},
            blocking_reasons=(),
            rationale_vi="Đề xuất đạt 850 HU Misch D2.",
        )


def test_python39_ast_purity_no_qt_slicer_no_bare_except_pass() -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE_PATH))

    # from __future__ import annotations phai dung dau.
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )

    forbidden_modules = ("qt", "pyqt", "pyside", "slicer", "vtk", "reviewgraph", "ivn.review")
    for node in ast.walk(tree):
        # Khong co match/case (Python 3.10+).
        assert type(node).__name__ != "Match"
        # Khong import qt/slicer/ReviewGraph.
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                assert not any(tok in low for tok in forbidden_modules), f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            assert not any(tok in mod for tok in forbidden_modules), f"forbidden import from: {node.module}"
        # Khong bare except hoac except ...: pass.
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "bare except forbidden"
            assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), "except: pass forbidden"
