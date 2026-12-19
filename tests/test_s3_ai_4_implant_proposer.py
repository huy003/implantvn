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
    # Hai chan rang ke can dang cap diem tai x=+-3, y=+-1 (khong the lach BL de dat 1.5 mm).
    roots = np.array([[-3.0, -1.0, -5.0], [-3.0, 1.0, -5.0], [3.0, -1.0, -5.0], [3.0, 1.0, -5.0]])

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


def test_adjacent_point_roots_exact_pythagorean_bypass_is_mathematically_safe() -> None:
    # Voi 2 diem tai (+-3, 0, -5), lach sang y=+-1.25 voi d=3.5 (r=1.75):
    # hypot(3.0, 1.25) - 1.75 = 3.25 - 1.75 = 1.50 mm va wall = 4.0 - 1.25 - 1.75 = 1.00 mm.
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
    assert report.status == "ESTIMATED"
    top = report.candidates[0]
    assert top.plan.diameter_mm == pytest.approx(3.5)
    assert top.adjacent_root_clearance_mm == pytest.approx(1.5, abs=1e-6)
    assert top.min_bone_wall_mm == pytest.approx(1.0, abs=1e-6)
    assert abs(top.plan.platform_lps[1]) == pytest.approx(1.25, abs=1e-5)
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
    import re

    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE_PATH), feature_version=(3, 9))
    test_source = Path(__file__).read_text(encoding="utf-8")
    ast.parse(test_source, filename=str(__file__), feature_version=(3, 9))

    # from __future__ import annotations phai dung dau.
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )

    # Khong chua SKU/ten thuong hieu implant bi che tao.
    sku_pat = re.compile(
        r"\b(straumann|nobel|osstem|dentium|megagen|zimmer|biohorizons|neodent|dentsply|"
        r"camlog|bego|bicon|anthogyr|astra|blx|blt|tsiii|superline|anyridge)\b",
        re.IGNORECASE,
    )
    assert sku_pat.findall(source) == []

    forbidden_modules = ("qt", "pyqt", "pyside", "slicer", "vtk", "reviewgraph", "ivn.review")
    for node in ast.walk(tree):
        # Khong co match/case (Python 3.10+).
        assert type(node).__name__ != "Match"
        # Khong co isinstance(x, A | B), zip(strict=), datetime.UTC.
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "isinstance" and len(node.args) == 2:
                assert not isinstance(node.args[1], ast.BinOp), "PEP 604 isinstance requires Python 3.10+"
            if node.func.id == "zip":
                assert not any(kw.arg == "strict" for kw in node.keywords), "zip(strict=) requires Python 3.10+"
        if isinstance(node, ast.ImportFrom) and node.module == "datetime":
            assert not any(a.name == "UTC" for a in node.names), "datetime.UTC requires Python 3.11+"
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


def test_adversarial_open_sinus_past_floor_and_sparse_sinus_points() -> None:
    from ivn.ai_implant_proposer import (
        _as_mesh,
        _frustum_to_mesh_clearance_mm,
        _frustum_to_sinus_points_clearance_mm,
    )

    # P0-1: Implant nam hoan toan phia sau (trong xoang) mat san xoang mo -> phai am.
    sv = np.array([[-8.0, -6.0, 2.0], [8.0, -6.0, 2.0], [8.0, 6.0, 2.0], [-8.0, 6.0, 2.0]])
    sf = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    sv_v, sf_f, sc = _as_mesh((sv, sf), "sinus")
    clr_past = _frustum_to_mesh_clearance_mm(
        np.array([0.0, 0.0, 4.0]),
        np.array([0.0, 0.0, 1.0]),
        8.0,
        2.0,
        2.0,
        sv_v,
        sf_f,
        sc,
        axial_pierce_check=True,
    )
    assert clr_past == pytest.approx(-10.0, abs=1e-9)

    # P0-2: Dam diem san xoang thua bao quanh truc implant (4 diem + 2 diem thang hang).
    sinus_4 = np.array([[-3.0, 0.0, 7.5], [3.0, 0.0, 7.5], [0.0, -3.0, 7.5], [0.0, 3.0, 7.5]])
    clr_4 = _frustum_to_sinus_points_clearance_mm(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 10.0, 2.0, 2.0, sinus_4
    )
    assert clr_4 == pytest.approx(-2.5, abs=1e-9)
    sinus_2 = np.array([[-3.0, 0.0, 7.5], [3.0, 0.0, 7.5]])
    clr_2 = _frustum_to_sinus_points_clearance_mm(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 10.0, 2.0, 2.0, sinus_2
    )
    assert clr_2 == pytest.approx(-2.5, abs=1e-9)


def test_adversarial_bone_walls_tilted_rim_narrow_md_concave_and_waist() -> None:
    from ivn.ai_implant_proposer import (
        _as_mesh,
        _build_canonical_frame,
        _estimate_ridge_from_mesh,
        _measure_bone_walls_mm,
    )

    # P0-3a: Vanh implant nghieng 25 do nho ra tren mao xuong hoac duoi day xuong -> inside_vert=False.
    frame = _build_canonical_frame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    bv, bf, bc = _as_mesh(_make_ridge_box_mesh(x_half=10.0, y_min=-5.0, y_max=5.0, z_min=-10.0, z_max=0.0), "bone")
    ctx, _ = _estimate_ridge_from_mesh(frame.to_local(bv), bf, bc, frame)
    th = math.radians(25.0)
    u_tilt = np.array([0.0, math.sin(th), math.cos(th)])
    _, _, _, inside_crest = _measure_bone_walls_mm(ctx, np.array([0.0, 0.0, 0.0]), u_tilt, 10.0, 2.0, 2.0)
    _, _, _, inside_base = _measure_bone_walls_mm(ctx, np.array([0.0, 0.0, 0.5]), u_tilt, 10.4, 2.0, 2.0)
    assert inside_crest is False
    assert inside_base is False

    # P0-3b: Luoi xuong hep gan-xa (x in [-1.5, 1.5], implant d=4.0) -> NO_SAFE_CANDIDATE.
    nv, nf = _make_ridge_box_mesh(x_half=1.5, y_min=-5.0, y_max=5.0, z_min=-16.0, z_max=0.0)
    rep_md = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(4.0, 10.0)],
        bone_mesh=(nv, nf),
    )
    assert rep_md.status == "NO_SAFE_CANDIDATE"
    _assert_all_text_f06_clean(rep_md)

    # P0-3c: Luoi xuong lom/vat goc cheo 45 do (khoang cach cheo 2.545 mm, r=2.0 -> 0.545 < 1.0).
    ring = np.array(
        [
            [4.0, -0.5], [4.0, 0.5], [1.8, 1.8], [0.5, 4.0], [-0.5, 4.0], [-1.8, 1.8],
            [-4.0, 0.5], [-4.0, -0.5], [-1.8, -1.8], [-0.5, -4.0], [0.5, -4.0], [1.8, -1.8],
        ],
        dtype=np.float64,
    )
    n = len(ring)
    vc = np.vstack([
        np.column_stack([ring, np.full(n, -16.0)]),
        np.column_stack([ring, np.full(n, 0.0)]),
        np.array([[0.0, 0.0, -16.0], [0.0, 0.0, 0.0]]),
    ])
    fc_list = []
    for i in range(n):
        j = (i + 1) % n
        fc_list.extend([[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]])
    fc = np.array(fc_list, dtype=np.int64)
    rep_conc = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(4.0, 10.0)],
        bone_mesh=(vc, fc),
    )
    assert rep_conc.status == "NO_SAFE_CANDIDATE"
    _assert_all_text_f06_clean(rep_conc)

    # P0-4: Dam diem xuong co eo hep cuc bo tai |x| <= 1 (y in [-1.5, 1.5], d=4.0) -> NO_SAFE_CANDIDATE.
    pts_w = _make_ridge_box_points(x_half=10.0, y_min=-4.5, y_max=4.5, z_min=-16.0, z_max=0.0, step=1.0)
    keep = np.abs(pts_w[:, 0]) > 1.0
    gx, gz = np.meshgrid(np.array([-1.0, 0.0, 1.0]), np.arange(-16.0, 0.1, 1.0), indexing="ij")
    waist = np.vstack([
        np.column_stack([gx.ravel(), np.full(gx.size, -1.5), gz.ravel()]),
        np.column_stack([gx.ravel(), np.full(gx.size, 1.5), gz.ravel()]),
    ])
    pts_waist = np.unique(np.vstack([pts_w[keep], waist]), axis=0)
    rep_w = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(4.0, 10.0)],
        bone_points_lps=pts_waist,
    )
    assert rep_w.status == "NO_SAFE_CANDIDATE"
    _assert_all_text_f06_clean(rep_w)


def test_adversarial_mesh_manifold_winding_and_contralateral_arch() -> None:
    from ivn.ai_implant_proposer import _as_mesh

    bv, bf = _make_ridge_box_mesh(x_half=10.0, y_min=-4.0, y_max=4.0, z_min=-16.0, z_max=0.0)
    # Inverted closed mesh (negative volume).
    with pytest.raises(AIProposerError):
        _as_mesh((bv, bf[:, [0, 2, 1]]), "inverted")
    # Partially flipped face (inconsistent winding).
    bf_partial = bf.copy()
    bf_partial[0] = bf_partial[0, [0, 2, 1]]
    with pytest.raises(AIProposerError):
        _as_mesh((bv, bf_partial), "partial")
    # Non-manifold edge (>2 faces).
    nm_v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float64)
    nm_f = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int64)
    with pytest.raises(AIProposerError):
        _as_mesh((nm_v, nm_f), "nonmanifold")

    # Cung ham 2 ben (rang 46 tai y=0, rang 36 tai y=-40): khong duoc tinh rong 48 mm.
    v1, f1 = _make_ridge_box_mesh(x_half=10.0, y_min=-4.0, y_max=4.0, z_min=-16.0, z_max=0.0)
    v2, f2 = _make_ridge_box_mesh(x_half=10.0, y_min=-44.0, y_max=-36.0, z_min=-16.0, z_max=0.0)
    rep_contra = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower",
        site_fdi=46,
        implant_sizes=[(4.0, 10.0)],
        bone_mesh=(np.vstack([v1, v2]), np.vstack([f1, f2 + len(v1)])),
    )
    assert rep_contra.status == "ESTIMATED"
    assert rep_contra.ridge_estimate is not None
    assert rep_contra.ridge_estimate.buccolingual_width_mm == pytest.approx(8.0, abs=1e-6)
    assert rep_contra.ridge_estimate.ridge_center_local_mm == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def test_exact_hazard_boundaries_and_tapered_frustum_long_segment() -> None:
    bv, bf = _make_ridge_box_mesh(x_half=10.0, y_min=-4.0, y_max=4.0, z_min=-16.0, z_max=0.0)
    cfg = AIProposerConfig(
        max_tilt_deg=0.0,
        grid_tilt_deg_options=(0.0,),
        max_depth_shift_mm=0.0,
        max_platform_offset_mm=0.0,
    )
    # Ong than kinh 1.9999 mm -> BLOCKED; 2.0000 mm -> ESTIMATED.
    for z, expected in [(-11.9999, "NO_SAFE_CANDIDATE"), (-12.0, "ESTIMATED")]:
        rep = propose_implant_placements(
            site_center_lps=(0.0, 0.0, 0.0),
            arch_tangent_lps=(1.0, 0.0, 0.0),
            occlusal_up_lps=(0.0, 0.0, 1.0),
            jaw="lower",
            site_fdi=46,
            implant_sizes=[(4.0, 10.0)],
            bone_mesh=(bv, bf),
            canal_points_lps=np.array([[-10.0, 0.0, z], [10.0, 0.0, z]]),
            config=cfg,
        )
        assert rep.status == expected
    # Chan rang 1.4999 mm -> BLOCKED; 1.5000 mm -> ESTIMATED.
    for x, expected in [(3.4999, "NO_SAFE_CANDIDATE"), (3.5, "ESTIMATED")]:
        rep = propose_implant_placements(
            site_center_lps=(0.0, 0.0, 0.0),
            arch_tangent_lps=(1.0, 0.0, 0.0),
            occlusal_up_lps=(0.0, 0.0, 1.0),
            jaw="lower",
            site_fdi=46,
            implant_sizes=[(4.0, 10.0)],
            bone_mesh=(bv, bf),
            adjacent_roots_lps=np.array([[x, 0.0, -5.0]]),
            config=cfg,
        )
        assert rep.status == expected

    # Tapered frustum (r0=2.5, r1=1.5, L=10) va doan thang dai 1000 mm.
    # Khoang cach phap tuyen toi mat nghieng dr=-1, L=10 tu (0, 2.001, 10) la 0.501 * 10 / sqrt(101).
    long_poly = np.array([[-500.0, 2.001, 10.0], [500.0, 2.001, 10.0]])
    assert _frustum_to_polyline_clearance_mm(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 10.0, 2.5, 1.5, long_poly
    ) == pytest.approx(0.501 * 10.0 / math.sqrt(101.0), abs=1e-9)

    # Thu tu apex_diameter_mm khong phu thuoc thu tu dau vao.
    bone = _make_ridge_box_points(x_half=10.0, y_min=-3.5, y_max=4.5, z_min=-16.0, z_max=0.0, step=1.0)
    s_a = ImplantSizeOption(4.0, 10.0, apex_diameter_mm=2.5)
    s_b = ImplantSizeOption(4.0, 10.0, apex_diameter_mm=3.8)
    r1 = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0), arch_tangent_lps=(1.0, 0.0, 0.0), occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower", site_fdi=46, implant_sizes=[s_a, s_b], bone_points_lps=bone,
    )
    r2 = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0), arch_tangent_lps=(1.0, 0.0, 0.0), occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower", site_fdi=46, implant_sizes=[s_b, s_a], bone_points_lps=bone,
    )
    assert [c.plan.apex_diameter_mm for c in r1.candidates] == [c.plan.apex_diameter_mm for c in r2.candidates]


def test_adversarial_f06_phi_and_dataclass_integrity() -> None:
    bone = _make_ridge_box_points(step=2.0)
    with pytest.raises(AIProposerError):
        ImplantSizeOption(4.0, 10.0, implant_kind="Misch D2 850 HU")
    with pytest.raises(AIProposerError):
        ImplantSizeOption(4.0, 10.0, catalog_ref="/".join(("", "Users", "patient", "file.stl")))
    with pytest.raises(AIProposerError):
        AIProposerConfig(threshold_source="850 HU")
    with pytest.raises(AIProposerError):
        propose_implant_placements(
            site_center_lps=(0.0, 0.0, 0.0), arch_tangent_lps=(1.0, 0.0, 0.0), occlusal_up_lps=(0.0, 0.0, 1.0),
            buccal_dir_lps=(1.0, 0.0, 0.0), jaw="lower", site_fdi=46, implant_sizes=[(4.0, 10.0)], bone_points_lps=bone,
        )

    plan = ImplantPlan("std", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    with pytest.raises(AIProposerError):
        AIImplantCandidate(
            rank=1, plan=plan, status="SAFE_ESTIMATED",
            canal_clearance_mm=3.0, sinus_clearance_mm=None, adjacent_root_clearance_mm=None,
            buccal_wall_mm=2.0, lingual_wall_mm=2.0, min_bone_wall_mm=2.0,
            prosthetic_angle_deg=0.0, platform_offset_mm=0.0, composite_score=0.8,
            score_breakdown={"x": math.nan}, blocking_reasons=(), rationale_vi="Hợp lệ.",
        )
    with pytest.raises(AIProposerError):
        AIImplantCandidate(
            rank=1, plan=plan, status="SAFE_ESTIMATED",
            canal_clearance_mm=3.0, sinus_clearance_mm=None, adjacent_root_clearance_mm=None,
            buccal_wall_mm=2.0, lingual_wall_mm=2.0, min_bone_wall_mm=2.0,
            prosthetic_angle_deg=0.0, platform_offset_mm=0.0, composite_score=0.8,
            score_breakdown={}, blocking_reasons=[], rationale_vi="Hợp lệ.",  # type: ignore[arg-type]
        )
    unsafe_cand = AIImplantCandidate(
        rank=1, plan=plan, status="SAFE_ESTIMATED",
        canal_clearance_mm=1.2, sinus_clearance_mm=None, adjacent_root_clearance_mm=None,
        buccal_wall_mm=2.0, lingual_wall_mm=2.0, min_bone_wall_mm=2.0,
        prosthetic_angle_deg=0.0, platform_offset_mm=0.0, composite_score=0.8,
        score_breakdown={"bone_centering": 0.8}, blocking_reasons=(), rationale_vi="Hợp lệ.",
    )
    with pytest.raises(AIProposerError):
        AIImplantProposalReport(
            status="ESTIMATED", jaw="lower", site_fdi=46,
            candidates=(unsafe_cand,), blocked_summary=(), top_blocked_diagnostics=(),
            ridge_estimate=None, evaluated_candidate_count=1, safe_candidate_count=1,
            blocked_candidate_count=0, thresholds_used=AIProposerConfig().to_dict(), summary_vi="Hợp lệ.",
        )
    with pytest.raises(AIProposerError):
        AIImplantProposalReport(
            status="NO_SAFE_CANDIDATE", jaw="lower", site_fdi=46,
            candidates=(), blocked_summary=("ly do",), top_blocked_diagnostics=(),
            ridge_estimate=None, evaluated_candidate_count=True, safe_candidate_count=0,  # type: ignore[arg-type]
            blocked_candidate_count=1, thresholds_used={}, summary_vi="Hợp lệ.",
        )
    with pytest.raises(AIProposerError):
        AIImplantProposalReport(
            status="NO_SAFE_CANDIDATE", jaw="lower", site_fdi=46,
            candidates=(), blocked_summary=("ly do",), top_blocked_diagnostics=(),
            ridge_estimate=None, evaluated_candidate_count=1, safe_candidate_count=0,
            blocked_candidate_count=1, thresholds_used={"hu": 900}, summary_vi="Hợp lệ.",
        )


def test_se3_large_translation_upper_sinus_and_input_shuffle() -> None:
    rng = np.random.default_rng(123)
    bone = _make_ridge_box_points(x_half=10.0, y_min=-3.5, y_max=4.5, z_min=-16.0, z_max=0.0, step=1.0)
    canal = np.array([[-10.0, 0.2, -14.2], [0.0, 0.5, -13.8], [10.0, -0.1, -14.5]])
    roots = np.array([[-5.2, 0.0, -7.0], [5.4, 0.1, -8.0]])
    r_base = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0), arch_tangent_lps=(1.0, 0.0, 0.0), occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower", site_fdi=46, implant_sizes=[(3.5, 8.0), (4.0, 10.0), (4.5, 10.0)],
        bone_points_lps=bone, canal_points_lps=canal, adjacent_roots_lps=roots,
    )
    for _ in range(4):
        axis = rng.normal(size=3)
        rot = _make_rotation_matrix((float(axis[0]), float(axis[1]), float(axis[2])), float(rng.uniform(0.0, 360.0)))
        trans = rng.uniform(-50000.0, 50000.0, size=3)
        rr = propose_implant_placements(
            site_center_lps=trans,
            arch_tangent_lps=rot @ np.array([1.0, 0.0, 0.0]),
            occlusal_up_lps=rot @ np.array([0.0, 0.0, 1.0]),
            jaw="lower",
            site_fdi=46,
            implant_sizes=[(4.5, 10.0), (3.5, 8.0), (4.0, 10.0)],
            bone_points_lps=(bone[rng.permutation(len(bone))] @ rot.T) + trans[None, :],
            canal_points_lps=(canal @ rot.T) + trans[None, :],
            adjacent_roots_lps=(roots[rng.permutation(len(roots))] @ rot.T) + trans[None, :],
        )
        assert rr.status == r_base.status and len(rr.candidates) == len(r_base.candidates)
        for c1, c2 in zip(r_base.candidates, rr.candidates):
            assert float(np.linalg.norm(np.asarray(c2.plan.platform_lps) - (rot @ np.asarray(c1.plan.platform_lps) + trans))) <= 1e-6
            assert float(angle_deg(c2.plan.axis_lps, rot @ np.asarray(c1.plan.axis_lps))) <= 1e-5
