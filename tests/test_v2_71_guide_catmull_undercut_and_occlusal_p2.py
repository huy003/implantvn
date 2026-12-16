"""Wave 9 — V2-71: Catmull-Rom IOS Curve, Per-Vertex Undercut Heatmap, Sleeve Offset Check & AUDIT-V266 P2-1.

Covers all 4 work-package items with analytic ground truth, SE(3) invariance (||t|| = 1000 mm),
adversarial fail-closed inputs, and Step 7 CS-2 / V2-61 / V2-68 gate invariants:
1. AUDIT-V266 P2-1: ``guide_pipeline.occlusal_axis`` fails closed on partial curved dental-arch point
   clouds (``is_valid_curved``) tilted > 35 deg from ``reference_up_lps`` (e.g. ``p50`` / ``kennedy2``
   rolled ``Rx(90 deg)`` with ``reference_up_lps=(0, 0, +-1)``), while keeping V2-66 ``pair_rel_sep > 0.15``.
2. ``guide_pipeline.catmull_rom_closed_curve`` (BSR ``CModelCurve`` ``BSP!0x140a6c110`` / ``0x140a73690``)
   & ``project_curve_to_mesh``: exact control-point interpolation, ``C_4`` square symmetry, 3 collinear
   points free of overshoot/cusps/self-loops under centripetal ``alpha=0.5``, exact point-to-triangle
   mesh projection, ``SE(3)`` invariance at ``||t|| = 1000 mm``, and fail-closed on ``< 3`` / duplicates /
   ``NaN`` / ``Inf`` / ``bool``.
3. ``insertion.undercut_map`` / ``undercut_scalar_map`` per-vertex & per-face ``undercut_angle_deg``,
   ``depth_mm``, ``above_limit``, ``excess_depth_mm`` (analytic sphere ground truth + ``SE(3)`` at 1000 mm).
4. Step 7 ``guide_export_step`` & ``guide_export_panel``: VTK 3D undercut scalar heatmap lifecycle,
   direct ``sleeve offset_mm`` / ``sleeve_clearance_mm`` diagnostic check, and 100% preservation of
   ``CS-2``, ``V2-61``, and ``V2-68`` gates (0 bypass).
"""
from __future__ import annotations

from concurrent.futures import Future
from copy import deepcopy
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock
import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import frames, guide_pipeline as gp, insertion  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.guide_body import FootprintSpec  # noqa: E402
from ivn.mesh_offset import closest_point_on_triangles  # noqa: E402
from ImplantVNLib.logic import guide_export_step as step  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.real_sample import CLINIC_DATA_KIND  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGateError  # noqa: E402
from ImplantVNLib.ui import guide_export_panel as panel_mod  # noqa: E402
from ImplantVNLib.ui.guide_export_panel import GuideExportPanel  # noqa: E402
from tests.test_audit_v214 import _bare_s7_panel  # noqa: E402
from tests.test_v2_60_clinical_gates_and_multi_canal import (  # noqa: E402
    DOCTOR,
    _guide_panel_for,
    _synthetic_real_bundle,
)


# =============================================================================
# Helpers: synthetic dental arches & subdivided icosphere
# =============================================================================


def _partial_curved_arch(kind: str, jaw: str = "lower", seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    """Build realistic partial curved 3D tooth clouds (p50 anterior arc & kennedy2 asymmetric arc)
    that satisfy ``_curved_arch_plane`` ``is_valid_curved=True`` while ``_is_hollow_dental_arch=False``.
    """
    rng = np.random.default_rng(seed)
    if kind == "p50":
        # Anterior half-arch: phi in [-58, +58] deg, radius 24 mm, height 18 mm, BL 7 mm
        phi = np.radians(rng.uniform(-58.0, 58.0, 2400))
    elif kind == "kennedy2":
        # Unilateral posterior loss: left posterior to right premolar [-82, +42] deg
        phi = np.radians(rng.uniform(-82.0, 42.0, 2600))
    else:
        raise ValueError(kind)
    rad = 24.0 + rng.uniform(-3.4, 3.4, len(phi))
    z = rng.uniform(-9.0, 9.0, len(phi))
    pts = np.column_stack([rad * np.sin(phi), -rad * np.cos(phi), z])
    up = np.array([0.0, 0.0, 1.0 if jaw == "lower" else -1.0], dtype=np.float64)
    return pts, up


def _icosphere(radius: float = 5.0, subdivisions: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented triangulated icosphere with exact analytic normals."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int64,
    )
    for _ in range(subdivisions):
        v_list = verts.tolist()
        cache: dict[tuple[int, int], int] = {}

        def mid(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            idx = cache.get(key)
            if idx is None:
                p = 0.5 * (np.asarray(v_list[i]) + np.asarray(v_list[j]))
                p /= np.linalg.norm(p)
                idx = len(v_list)
                v_list.append(p.tolist())
                cache[key] = idx
            return idx

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = mid(int(a), int(b)), mid(int(b), int(c)), mid(int(c), int(a))
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts = np.asarray(v_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)
    return verts * float(radius), faces


def _closed_box(hx: float, hy: float, hz: float, center: tuple[float, float, float] = (0.0, 0.0, 0.0)):
    cx, cy, cz = center
    v = np.array(
        [
            [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


# =============================================================================
# 1. AUDIT-V266 P2-1: occlusal_axis on partial curved point clouds
# =============================================================================


@pytest.mark.parametrize("kind", ["p50", "kennedy2"])
@pytest.mark.parametrize("jaw,ref_z", [("lower", 1.0), ("upper", -1.0)])
@pytest.mark.parametrize("roll_deg", [38.0, 60.0, 90.0, 120.0, 142.0])
def test_v271_p2_1_rolled_partial_curved_arch_with_reference_up_fails_closed(kind, jaw, ref_z, roll_deg):
    pts, _ = _partial_curved_arch(kind, jaw=jaw)
    # Confirm synthetic cloud exercises the exact partial curved branch (is_valid_curved & not hollow).
    q = pts - pts.mean(axis=0)
    q = q - q.mean(axis=0)
    _, eigvecs = np.linalg.eigh((q.T @ q) / (len(q) - 1))
    assert not gp._is_hollow_dental_arch(q, eigvecs[:, 0], eigvecs[:, 1], eigvecs[:, 2])
    is_curved, is_valid, _ = gp._curved_arch_plane(q, eigvecs)
    assert is_curved and is_valid

    rot = Rotation.from_euler("x", roll_deg, degrees=True).as_matrix()
    pts_rolled = pts @ rot.T
    ref_pole = (0.0, 0.0, ref_z)
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(pts_rolled, jaw, reference_up_lps=ref_pole)


@pytest.mark.parametrize("kind", ["p50", "kennedy2"])
@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_v271_p2_1_upright_and_corotated_se3_partial_curved_arch_preserved(kind, jaw):
    pts, up_true = _partial_curved_arch(kind, jaw=jaw)
    est_no_ref = gp.occlusal_axis(pts, jaw)
    est_with_ref = gp.occlusal_axis(pts, jaw, reference_up_lps=up_true)
    assert math.degrees(math.acos(np.clip(float(est_no_ref @ up_true), -1.0, 1.0))) < 3.0
    np.testing.assert_allclose(est_no_ref, est_with_ref, atol=1e-12)

    # SE(3) covariance with co-rotated reference_up_lps at ||t|| = 1000 mm
    rot = Rotation.from_euler("xyz", [73.0, -48.0, 115.0], degrees=True).as_matrix()
    t1000 = np.array([600.0, -500.0, math.sqrt(1000.0**2 - 600.0**2 - 500.0**2)], dtype=np.float64)
    assert np.linalg.norm(t1000) == pytest.approx(1000.0, rel=1e-12)
    est_se3 = gp.occlusal_axis(pts @ rot.T + t1000, jaw, reference_up_lps=rot @ up_true)
    np.testing.assert_allclose(est_se3, rot @ est_with_ref, atol=1e-11)

    # V2-66 pair_rel_sep > 0.15 invariant preserved on degenerate 25x8x8 prism vs 52x12x9 hemi-arch
    rng = np.random.default_rng(11)
    deg_prism = np.column_stack([rng.uniform(-12.5, 12.5, 2500), rng.uniform(-4.0, 4.0, 2500), rng.uniform(-4.0, 4.0, 2500)])
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(deg_prism, jaw, reference_up_lps=up_true)
    hemi_bar = np.column_stack([rng.uniform(-26.0, 26.0, 2500), rng.uniform(-6.0, 6.0, 2500), rng.uniform(-4.5, 4.5, 2500)])
    est_hemi = gp.occlusal_axis(hemi_bar, jaw, reference_up_lps=up_true)
    assert abs(float(est_hemi @ up_true)) > math.cos(math.radians(3.0))


# =============================================================================
# 2. Catmull-Rom closed curve & exact point-to-triangle mesh projection
# =============================================================================


def test_v271_catmull_rom_exact_control_points_and_c4_square_symmetry():
    square = np.array(
        [[6.0, 6.0, 2.5], [-6.0, 6.0, 2.5], [-6.0, -6.0, 2.5], [6.0, -6.0, 2.5]],
        dtype=np.float64,
    )
    m = 20
    curve = gp.catmull_rom_closed_curve(square, samples_per_segment=m, alpha=0.5)
    assert curve.shape == (4 * m, 3)

    # Passes through every control point with 0.0 error
    for idx in range(4):
        np.testing.assert_allclose(curve[idx * m], square[idx], atol=0.0, rtol=0.0)

    # Exact C_4 rotational symmetry around Z (+90 deg maps segment i -> i+1)
    rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rotated = curve @ rz90.T
    shifted = np.roll(curve, -m, axis=0)
    np.testing.assert_allclose(rotated, shifted, atol=1e-13, rtol=0.0)

    # Equal arc length across all 4 quadrants and smooth rounded bulge (no inward collapse or cusp)
    quad_lengths = []
    for q_idx in range(4):
        seg = np.vstack([curve[q_idx * m:(q_idx + 1) * m], curve[((q_idx + 1) * m) % (4 * m)]])
        quad_lengths.append(float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()))
    np.testing.assert_allclose(quad_lengths, quad_lengths[0], rtol=1e-13, atol=1e-13)


def test_v271_catmull_rom_three_collinear_points_no_overshoot_or_cusp():
    # Extreme 24:1 chord ratio on 3 collinear 3D points along an oblique line
    origin = np.array([3.0, -4.0, 5.0], dtype=np.float64)
    axis = np.array([2.0, -1.0, 2.0], dtype=np.float64) / 3.0
    scalars = np.array([0.0, 0.5, 12.5], dtype=np.float64)
    ctrl_3 = origin + scalars[:, None] * axis

    m = 32
    curve_3 = gp.catmull_rom_closed_curve(ctrl_3, samples_per_segment=m, alpha=0.5)
    rel = curve_3 - origin
    along = rel @ axis
    lateral = np.linalg.norm(rel - along[:, None] * axis, axis=1)

    # Zero lateral deviation off the line and zero overshoot beyond [0.0, 12.5]
    assert float(lateral.max()) < 1e-13
    assert float(along.min()) >= scalars[0] - 1e-13
    assert float(along.max()) <= scalars[2] + 1e-13
    # Monotonic along each of the 3 closed segments (0->0.5, 0.5->12.5, 12.5->0): zero reversals/loops!
    seg0 = np.append(along[0:m], along[m])
    seg1 = np.append(along[m:2 * m], along[2 * m])
    seg2 = np.append(along[2 * m:3 * m], along[0])
    assert np.all(np.diff(seg0) >= -1e-13)
    assert np.all(np.diff(seg1) >= -1e-13)
    assert np.all(np.diff(seg2) <= 1e-13)

    # Also check sharp hairpin polygon where uniform (alpha=0) creates self-loop/overshoot while centripetal (0.5) doesn't
    hairpin = np.array(
        [[0.0, 0.0, 0.0], [0.2, 0.15, 0.0], [15.0, 0.15, 0.0], [15.0, -4.0, 0.0], [0.0, -4.0, 0.0]],
        dtype=np.float64,
    )
    c_cent = gp.catmull_rom_closed_curve(hairpin, samples_per_segment=24, alpha=0.5)
    # No cusp reversal on long top edge (x increases strictly from P1=0.2 to P2=15.0)
    top_edge_x = np.append(c_cent[24:48, 0], c_cent[48, 0])
    assert np.all(np.diff(top_edge_x) > 0.0)


def test_v271_catmull_rom_and_mesh_projection_se3_invariance_1000mm():
    sphere_v, sphere_f = _icosphere(radius=8.0, subdivisions=2)
    # 6 control points hovering ~0.5..1.2 mm outside the sphere
    ang = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    ctrl = np.column_stack(
        [
            8.7 * np.cos(ang),
            8.5 * np.sin(ang),
            1.4 * np.sin(2.0 * ang) + 1.0,
        ]
    )

    curve_free = gp.catmull_rom_closed_curve(ctrl, samples_per_segment=16, alpha=0.5)
    curve_proj, dists = gp.project_curve_to_mesh(curve_free, sphere_v, sphere_f, return_distances=True)
    curve_direct = gp.catmull_rom_closed_curve(
        ctrl, samples_per_segment=16, alpha=0.5, mesh_lps=(sphere_v, sphere_f),
    )
    np.testing.assert_allclose(curve_proj, curve_direct, atol=1e-13, rtol=0.0)

    # Exact verification against brute-force closest_point_on_triangles across all faces
    a, b, c = sphere_v[sphere_f[:, 0]], sphere_v[sphere_f[:, 1]], sphere_v[sphere_f[:, 2]]
    for idx in range(0, len(curve_free), 7):
        p_rep = np.broadcast_to(curve_free[idx], a.shape)
        all_q = closest_point_on_triangles(p_rep, a, b, c)
        all_d = np.linalg.norm(all_q - curve_free[idx], axis=1)
        win = int(np.argmin(all_d))
        assert dists[idx] == pytest.approx(float(all_d[win]), abs=1e-12)
        np.testing.assert_allclose(curve_proj[idx], all_q[win], atol=1e-12)

    # On-surface control points stay invariant (0.0 distance) after mesh projection
    on_mesh_ctrl = curve_proj[::16]
    reproj, reproj_d = gp.project_curve_to_mesh(on_mesh_ctrl, sphere_v, sphere_f, return_distances=True)
    assert float(reproj_d.max()) < 1e-12
    np.testing.assert_allclose(reproj, on_mesh_ctrl, atol=1e-12)

    # SE(3) invariance across 8 random rotations + ||t|| = 1000 mm translations
    rng = np.random.default_rng(71)
    for _ in range(8):
        rot = Rotation.random(random_state=rng).as_matrix()
        t = rng.normal(size=3)
        t = t / np.linalg.norm(t) * 1000.0

        ctrl_t = ctrl @ rot.T + t
        v_t = sphere_v @ rot.T + t

        free_t = gp.catmull_rom_closed_curve(ctrl_t, samples_per_segment=16, alpha=0.5)
        np.testing.assert_allclose(free_t, curve_free @ rot.T + t, atol=1e-11, rtol=0.0)

        proj_t = gp.catmull_rom_closed_curve(
            ctrl_t, samples_per_segment=16, alpha=0.5, mesh_lps=(v_t, sphere_f),
        )
        np.testing.assert_allclose(proj_t, curve_proj @ rot.T + t, atol=1e-11, rtol=0.0)


def test_v271_catmull_rom_and_projection_fail_closed_on_invalid_inputs():
    valid = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 3.0, 0.0]], dtype=np.float64)
    box_v, box_f = _closed_box(5.0, 5.0, 2.0)

    for bad_pts in (
        None,
        [],
        [[0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],                         # < 3 points
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]],         # adjacent duplicate
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 0.0]],  # repeated endpoint
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1e-12], [1.0, 2.0, 0.0]],  # near-coincident pinch
        [[0.0, float("nan"), 0.0], [2.0, 0.0, 0.0], [1.0, 2.0, 0.0]],
        [[0.0, float("inf"), 0.0], [2.0, 0.0, 0.0], [1.0, 2.0, 0.0]],
        [[True, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 2.0, 0.0]],
        np.ones((3, 3), dtype=bool),
    ):
        with pytest.raises(gp.GuidePipelineError):
            gp.catmull_rom_closed_curve(bad_pts)

    for bad_kw in (
        {"samples_per_segment": 0},
        {"samples_per_segment": -2},
        {"samples_per_segment": True},
        {"samples_per_segment": 2.5},
        {"alpha": -0.01},
        {"alpha": 1.01},
        {"alpha": True},
        {"alpha": float("nan")},
        {"max_projection_distance_mm": 1.0},  # missing mesh_lps
        {"mesh_lps": (box_v,)},
    ):
        with pytest.raises(gp.GuidePipelineError):
            gp.catmull_rom_closed_curve(valid, **bad_kw)

    # max_distance_mm fail-closed when point is 3.0 mm off box surface (z=5 vs box top z=2)
    far_pts = np.array([[0.0, 0.0, 5.0]], dtype=np.float64)
    with pytest.raises(gp.GuidePipelineError):
        gp.project_curve_to_mesh(far_pts, box_v, box_f, max_distance_mm=2.5)
    proj_ok, d_ok = gp.project_curve_to_mesh(far_pts, box_v, box_f, max_distance_mm=3.1, return_distances=True)
    np.testing.assert_allclose(proj_ok[0], [0.0, 0.0, 2.0], atol=1e-12)
    assert d_ok[0] == pytest.approx(3.0, abs=1e-12)

    # Degenerate zero-area mesh rejected fail-closed
    deg_v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    deg_f = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(gp.GuidePipelineError):
        gp.project_curve_to_mesh(far_pts, deg_v, deg_f)


# =============================================================================
# 3. Per-vertex / per-face undercut angle & depth scalars (analytic + SE(3))
# =============================================================================


def test_v271_undercut_scalars_analytic_sphere_and_se3_invariance_1000mm():
    radius = 5.0
    v, f = _icosphere(radius=radius, subdivisions=3)
    direction = np.array([0.0, 0.0, -1.0], dtype=np.float64)  # lower jaw: mouth (+z) -> tissue (-z)

    umap = insertion.undercut_scalar_map(
        (v, f),
        direction,
        eps=0.002,
        depth_cap_mm=3.5,
        depth_resolution_mm=0.002,
        depth_limit_mm=0.2,
        backend="numpy",
    )
    assert umap.undercut_angle_deg is not None
    assert umap.signed_draft_deg is not None
    assert umap.depth_mm is not None
    assert umap.above_limit is not None
    assert umap.excess_depth_mm is not None
    assert umap.face_undercut_angle_deg is not None

    # Upper hemisphere (z > 0.25 mm): zero undercut angle, zero depth, above_limit False
    upper = v[:, 2] > 0.25
    assert not np.any(umap.is_undercut[upper])
    np.testing.assert_allclose(umap.undercut_angle_deg[upper], 0.0, atol=0.0)
    np.testing.assert_allclose(umap.depth_mm[upper], 0.0, atol=0.0)
    assert not np.any(umap.above_limit[upper])

    # Lower cervical band (-4.2 mm < z < -0.5 mm):
    # 1) Exact match (1e-12 deg) to discrete outward vertex/face normal formula arcsin(max(n . d, 0));
    # 2) Convergence (< 0.75 deg on subdivisions=3) to continuous sphere analytic latitude asin(-z / R),
    #    and (< 0.025 mm) to continuous horizontal block-out depth R - sqrt(x^2 + y^2).
    band = (v[:, 2] < -0.5) & (v[:, 2] > -4.2)
    assert np.all(umap.is_undercut[band])
    vn_exact = insertion._vertex_normals(v, f)
    np.testing.assert_allclose(
        umap.undercut_angle_deg[band],
        np.degrees(np.arcsin(np.clip(vn_exact[band] @ direction, 0.0, 1.0))),
        atol=1e-12,
    )
    expected_angle = np.degrees(np.arcsin(np.clip(-v[band, 2] / radius, 0.0, 1.0)))
    expected_depth = radius - np.hypot(v[band, 0], v[band, 1])
    np.testing.assert_allclose(umap.undercut_angle_deg[band], expected_angle, atol=0.75)
    # Within depth_cap_mm = 3.5 mm (r > 1.5 mm <=> |z| < sqrt(25 - 2.25) = 4.77 mm), all depths are finite!
    np.testing.assert_allclose(umap.depth_mm[band], expected_depth, atol=0.025)
    np.testing.assert_array_equal(umap.above_limit[band], umap.depth_mm[band] > 0.2)
    np.testing.assert_allclose(umap.excess_depth_mm[band], np.maximum(umap.depth_mm[band] - 0.2, 0.0), atol=1e-12)

    # South pole (z < -4.9 mm, horizontal depth ~ 5.0 mm > cap 3.5 mm): depth is NaN, above_limit MUST be True (fail-closed!)
    pole = v[:, 2] < -4.9
    assert np.all(umap.is_undercut[pole])
    assert np.all(np.isnan(umap.depth_mm[pole]))
    assert np.all(umap.above_limit[pole])
    assert np.all(np.isnan(umap.excess_depth_mm[pole]))

    # Support-region footprint mask excludes bottom crop-cap / deep pole while preserving crown band
    poly_uv = np.array([[-6.0, -6.0], [6.0, -6.0], [6.0, 6.0], [-6.0, 6.0]], dtype=np.float64)
    fp = FootprintSpec(
        polygon_uv_mm=poly_uv,
        origin_lps=np.zeros(3, dtype=np.float64),
        insertion_axis_lps=direction,
        w_min_mm=-5.5,   # along d=(0,0,-1), w = -z, so z in [-2.0, +5.5] <=> w in [-5.5, +2.0]
        w_max_mm=2.0,
        u_axis_lps=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    umap_fp = insertion.undercut_scalar_map(
        (v, f), direction, eps=0.002, depth_cap_mm=3.5, depth_resolution_mm=0.002,
        depth_limit_mm=0.2, footprint=fp, backend="numpy",
    )
    outside_pole = v[:, 2] < -3.0
    assert not np.any(umap_fp.region_vertices[outside_pole])
    assert not np.any(umap_fp.is_undercut[outside_pole])
    np.testing.assert_allclose(umap_fp.undercut_angle_deg[outside_pole], 0.0, atol=0.0)

    # Pure translation invariance at ||t|| = 1000 mm (bit-near-exact on all fields including depth_mm)
    t1000 = np.array([-700.0, 500.0, math.sqrt(1000.0**2 - 700.0**2 - 500.0**2)], dtype=np.float64)
    fp_shift = FootprintSpec(
        polygon_uv_mm=poly_uv,
        origin_lps=t1000,
        insertion_axis_lps=direction,
        w_min_mm=-5.5,
        w_max_mm=2.0,
        u_axis_lps=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    umap_shift = insertion.undercut_scalar_map(
        (v + t1000, f), direction, eps=0.002, depth_cap_mm=3.5, depth_resolution_mm=0.002,
        depth_limit_mm=0.2, footprint=fp_shift, backend="numpy",
    )
    np.testing.assert_allclose(umap_shift.depth_mm, umap_fp.depth_mm, atol=1e-12, equal_nan=True)

    # Full SE(3) (SO(3) + ||t|| = 1000 mm) invariance: exact angles (< 1e-11 deg), depth within <= eps + res
    rot = Rotation.from_euler("xyz", [38.0, -54.0, 127.0], degrees=True).as_matrix()
    v_se3 = v @ rot.T + t1000
    d_se3 = direction @ rot.T
    fp_se3 = FootprintSpec(
        polygon_uv_mm=poly_uv,
        origin_lps=t1000,
        insertion_axis_lps=d_se3,
        w_min_mm=-5.5,
        w_max_mm=2.0,
        u_axis_lps=np.array([1.0, 0.0, 0.0], dtype=np.float64) @ rot.T,
    )
    umap_se3 = insertion.undercut_scalar_map(
        (v_se3, f), d_se3, eps=0.002, depth_cap_mm=3.5, depth_resolution_mm=0.002,
        depth_limit_mm=0.2, footprint=fp_se3, backend="numpy",
    )
    np.testing.assert_array_equal(umap_se3.region_vertices, umap_fp.region_vertices)
    np.testing.assert_array_equal(umap_se3.is_undercut, umap_fp.is_undercut)
    np.testing.assert_allclose(umap_se3.undercut_angle_deg, umap_fp.undercut_angle_deg, atol=1e-11)
    np.testing.assert_allclose(umap_se3.signed_draft_deg, umap_fp.signed_draft_deg, atol=1e-11)
    np.testing.assert_allclose(umap_se3.depth_mm, umap_fp.depth_mm, atol=0.0025, equal_nan=True)
    np.testing.assert_array_equal(umap_se3.above_limit, umap_fp.above_limit)
    np.testing.assert_allclose(umap_se3.face_undercut_angle_deg, umap_fp.face_undercut_angle_deg, atol=1e-11)


# =============================================================================
# 4. Step 7 sleeve offset check, VTK heatmap lifecycle & CS-2 / V2-68 0-bypass
# =============================================================================


def test_v271_step7_inspect_pose_sleeve_offset_clear_collision_and_fail_closed():
    # Closed ridge box [-4, 4] x [-4, 4] x [-6, 2] mm (corners at r=5.66 mm <= occlusal_radius 6.2 mm);
    # implant platform at z = 0, axis = (0, 0, -1) -> exact tissue thickness along axis = 2.0 mm.
    v, f = _closed_box(4.0, 4.0, 4.0, center=(0.0, 0.0, -2.0))
    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")

    auto_diag = step.inspect_pose_sleeve_offset((v, f), plan, strict=True)
    assert auto_diag.requires_doctor_confirmation
    assert auto_diag.source == "auto_pose_bsr_observed"
    assert auto_diag.tissue_thickness_along_axis_mm == pytest.approx(2.0, abs=1e-9)
    assert auto_diag.sleeve_offset_mm == pytest.approx(2.5, abs=1e-9)
    assert auto_diag.min_signed_mm == pytest.approx(0.5, abs=1e-9)
    assert auto_diag.clearance_status == "CLEAR"
    assert auto_diag.sleeve_clearance_mm is not None and 0.2 <= auto_diag.sleeve_clearance_mm <= 0.5
    text_clear = step.format_sleeve_diagnostic(auto_diag)
    assert "ESTIMATED" in text_clear and "sleeve_clearance_mm" in text_clear and "CLEAR" in text_clear

    # Increasing manual offset by +1.5 mm lifts sleeve 1.5 mm higher above z=2 -> min_signed_mm = 2.0 mm
    high_diag = step.inspect_pose_sleeve_offset(
        (v, f), plan, offset_override_mm=auto_diag.sleeve_offset_mm + 1.5, strict=True,
    )
    assert high_diag.source == "manual_offset_override"
    assert high_diag.clearance_status == "CLEAR"
    assert high_diag.min_signed_mm == pytest.approx(2.0, abs=1e-9)
    assert high_diag.sleeve_clearance_mm is not None and high_diag.sleeve_clearance_mm == pytest.approx(1.0, abs=1e-9)
    assert high_diag.sleeve_clearance_mm > auto_diag.sleeve_clearance_mm

    # Lowering sleeve offset to 0.5 mm sinks sleeve bottom (z=0.5) inside ridge top (z=2.0) -> COLLISION (< 0 mm)
    col_diag = step.inspect_pose_sleeve_offset((v, f), plan, offset_override_mm=0.5, strict=True)
    assert col_diag.clearance_status == "COLLISION"
    assert col_diag.sleeve_clearance_mm is not None and col_diag.sleeve_clearance_mm < -1.0
    assert "COLLISION" in step.format_sleeve_diagnostic(col_diag)

    # Fail-closed on invalid inputs: strict=True raises, strict=False returns UNKNOWN with None (never 0.0!)
    with pytest.raises(step.GuidePipelineError):
        step.inspect_pose_sleeve_offset((v, f), plan, offset_override_mm=-1.0, strict=True)
    unk = step.inspect_pose_sleeve_offset((v, f), "not-a-plan", strict=False)
    assert unk.clearance_status == "UNKNOWN"
    assert unk.sleeve_clearance_mm is None


def test_v271_panel_heatmap_lifecycle_and_zero_cs2_v261_v268_gate_bypass(monkeypatch, tmp_path):
    # 1. V2-68 invariant: missing registered IOS at Step 4 locks BOTH insertion_button and sleeve_check_button
    panel = _bare_s7_panel()
    panel.ios_provider = lambda: None
    panel.insertion_mode = NS(currentIndex=0)
    panel.insertion_box, panel.insertion_status, panel.insertion_button = Mock(), Mock(), Mock()
    panel.undercut_heatmap_check = Mock(checked=True)
    panel.sleeve_check_button, panel.sleeve_check_status = Mock(), Mock()
    panel.direction.setEnabled = Mock()
    panel.direction_spins = [Mock(value=v) for v in (0.0, 0.0, 1.0)]
    panel.drill_box = Mock()
    panel._context = None
    panel.session.select_step(7)
    panel.refresh()

    assert panel._context[3] is None
    panel.insertion_button.setEnabled.assert_called_with(False)
    panel.sleeve_check_button.setEnabled.assert_called_with(False)
    assert "Bước 4" in panel.insertion_status.setText.call_args.args[0]
    assert "Bước 4" in panel.sleeve_check_status.setText.call_args.args[0]
    assert panel._insertion_error is None

    # 2. Heatmap node publish, toggle off/on, and scene removal on input change / block / clear_scene
    v_box, f_box = _closed_box(4.0, 4.0, 4.0, center=(0.0, 0.0, -2.0))
    fake_scene = Mock()
    created_nodes: list = []

    def make_heatmap_node(verts, faces, scalars):
        node = Mock(verts=verts, faces=faces, scalars=scalars)
        node.GetScene.return_value = fake_scene
        created_nodes.append(node)
        return node

    monkeypatch.setitem(sys.modules, "slicer", NS(mrmlScene=fake_scene))
    monkeypatch.setattr(panel_mod, "publish_undercut_heatmap_node", make_heatmap_node)
    monkeypatch.setattr(panel_mod, "registered_ios_key", lambda m: ("ios", 1) if m is not None else None)
    reg_ios = Mock()
    panel.ios_provider = lambda: reg_ios
    panel.refresh()
    panel.insertion_button.setEnabled.assert_called_with(True)
    panel.sleeve_check_button.setEnabled.assert_called_with(True)

    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    umap = insertion.undercut_scalar_map(
        (v_box, f_box), (0.0, 0.0, 1.0), eps=0.002, depth_cap_mm=1.0, depth_limit_mm=0.2, backend="numpy",
    )
    chk = insertion.InsertionCheck(
        1.2, 40.0, 0.03, 0.5, True, 4, (0.0, 0.0, 1.0), "PASS", "upper", 1.0, "PASS", True, "numpy",
    )
    diag = step.inspect_pose_sleeve_offset((v_box, f_box), plan, strict=True)
    est = step.InsertionEstimate(
        chk, True, undercut_scalars=umap, closed_vertices_lps=v_box, closed_faces=f_box, sleeve_diagnostic=diag,
    )
    fut: Future = Future()
    fut.set_result(est)
    panel._insertion_timer = Mock()
    panel._insertion_job = (fut, panel._revision, panel._export_key())
    panel._finish_insertion()

    assert len(created_nodes) == 1
    assert panel.undercut_heatmap_node is created_nodes[0]
    assert panel.last_sleeve_check is diag
    assert "Góc lẹm đỉnh tối đa" in panel.insertion_status.setText.call_args.args[0]
    assert "sleeve_clearance_mm" in panel.sleeve_check_status.setText.call_args.args[0]

    # Toggling checkbox off removes heatmap node from MRML scene without clearing last_insertion
    panel.undercut_heatmap_check.checked = False
    panel._sync_undercut_heatmap()
    fake_scene.RemoveNode.assert_called_once_with(created_nodes[0])
    assert panel.undercut_heatmap_node is None
    assert panel.last_insertion is est

    # Toggling back on republishes; pose change clears both heatmap and stale sleeve diagnostic
    panel.undercut_heatmap_check.checked = True
    panel._sync_undercut_heatmap()
    assert panel.undercut_heatmap_node is created_nodes[1]
    panel.session.draft_implant_pose = EditPose((1.5, 0.0, 2.0), (0.0, 0.0, 1.0), 4.0, 10.0)
    panel.refresh()
    fake_scene.RemoveNode.assert_called_with(created_nodes[1])
    assert panel.undercut_heatmap_node is None
    assert panel.last_insertion is None
    assert panel.last_sleeve_check is None

    # 3. CS-2 / V2-61 / V2-68 0-bypass check on unapproved CLINIC_DATA_KIND session
    monkeypatch.setitem(sys.modules, "qt", NS())
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))
    clinic_session = ShellSession(workflow_mode="demo")
    bundle = _synthetic_real_bundle("lower", data_kind=CLINIC_DATA_KIND)
    clinic_session.load_real_bundle(bundle)
    pose = EditPose((24.0, 24.0, 24.0), (0.0, 0.0, -1.0), 4.0, 6.0)
    clinic_session.draft_implant_pose = pose
    clinic_session.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)
    graph_before = deepcopy((clinic_session.gate.graph.a, clinic_session.gate.graph.log))

    c_panel = _guide_panel_for(clinic_session, tmp_path, manual=False)
    c_panel._registered_mesh = lambda: (v_box, f_box)
    c_panel.sleeve_check_status = Mock()

    # Running diagnostic sleeve check must NOT mutate ReviewGraph or unlock CS-2 preview/export/package
    c_diag = c_panel._on_check_sleeve_offset()
    assert (clinic_session.gate.graph.a, clinic_session.gate.graph.log) == graph_before
    assert c_diag is None or c_diag.requires_doctor_confirmation
    assert c_panel._preview_key() is None
    with pytest.raises(WorkflowGateError):
        c_panel._on_preview()
    with pytest.raises(WorkflowGateError):
        c_panel._on_export()
    with pytest.raises(WorkflowGateError):
        c_panel.start_package(DOCTOR)
    assert c_panel._package_plan is None


# =============================================================================
# 5. AUDIT-V271 R2 regressions: P1-1 (open IOS veto), P2-1 (heatmap types), P2-2 (0 RuntimeWarning)
# =============================================================================


def _open_flat_sheet(z_mm: float, half_xy: float = 12.0, n_grid: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Triangulated open planar IOS patch at z = z_mm (non-closed, has boundary loop)."""
    xs = np.linspace(-half_xy, half_xy, n_grid, dtype=np.float64)
    ys = np.linspace(-half_xy, half_xy, n_grid, dtype=np.float64)
    xv, yv = np.meshgrid(xs, ys, indexing="ij")
    verts = np.column_stack([xv.ravel(), yv.ravel(), np.full(xv.size, float(z_mm), dtype=np.float64)])
    faces = []
    for i in range(n_grid - 1):
        for j in range(n_grid - 1):
            a = i * n_grid + j
            b = (i + 1) * n_grid + j
            c = (i + 1) * n_grid + (j + 1)
            d = i * n_grid + (j + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
    return verts, np.asarray(faces, dtype=np.int64)


def _open_annular_sheet(z_mm: float, r_in: float, r_out: float, n_theta: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Open flat ring with a central scan hole of radius r_in at z = z_mm."""
    ang = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    inner = np.column_stack([r_in * np.cos(ang), r_in * np.sin(ang), np.full(n_theta, z_mm)])
    outer = np.column_stack([r_out * np.cos(ang), r_out * np.sin(ang), np.full(n_theta, z_mm)])
    verts = np.vstack([inner, outer])
    faces = []
    for k in range(n_theta):
        k2 = (k + 1) % n_theta
        faces.append([k, n_theta + k, n_theta + k2])
        faces.append([k, n_theta + k2, k2])
    return verts, np.asarray(faces, dtype=np.int64)


def _open_cup_with_top_hole(r_wall: float = 6.35, z_floor: float = 1.0, z_top: float = 16.0, n_theta: int = 24):
    """Open cylindrical cup (missing top lid at z_top) whose side walls sit outside occlusal_radius_mm=6.2."""
    ang = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    center = np.array([[0.0, 0.0, z_floor]], dtype=np.float64)
    bot_ring = np.column_stack([r_wall * np.cos(ang), r_wall * np.sin(ang), np.full(n_theta, z_floor)])
    top_ring = np.column_stack([r_wall * np.cos(ang), r_wall * np.sin(ang), np.full(n_theta, z_top)])
    verts = np.vstack([center, bot_ring, top_ring])
    faces = []
    for k in range(n_theta):
        k2 = (k + 1) % n_theta
        b0, b1 = 1 + k, 1 + k2
        t0, t1 = 1 + n_theta + k, 1 + n_theta + k2
        faces.append([0, b0, b1])
        faces.append([b0, t0, t1])
        faces.append([b0, t1, b1])
    return verts, np.asarray(faces, dtype=np.int64)


def test_v271_r2_p1_1_open_ios_submerged_intersecting_floating_and_closed_solid(monkeypatch):
    plan = ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")

    # 1. Exact AUDIT-V271 P1-1 counterexamples: flat open IOS at z=10 and z=12, offset_override_mm=0.5
    #    (sleeve [0.5, 8.5] mm submerged 1.5 mm / 3.5 mm beneath open IOS surface -> MUST return COLLISION < 0!)
    for z_sheet, expected_center_depth in ((10.0, -5.5), (12.0, -7.5)):
        open_v, open_f = _open_flat_sheet(z_sheet)
        with pytest.raises(step.MeshError):
            step.validate_closed_mesh(open_v, open_f)
        for strict_flag in (True, False):
            diag = step.inspect_pose_sleeve_offset(
                (open_v, open_f), plan, offset_override_mm=0.5, strict=strict_flag,
            )
            assert diag.clearance_status == "COLLISION"
            assert diag.sleeve_clearance_mm == pytest.approx(expected_center_depth, abs=1e-9)
            assert diag.min_signed_mm == pytest.approx(expected_center_depth, abs=1e-9)
            assert diag.lower_bound_mm is None
            assert diag.requires_doctor_confirmation
            msg = step.format_sleeve_diagnostic(diag)
            assert "WARNING" in msg and "COLLISION" in msg and "CLEAR" not in msg

    # 2. Open IOS direct surface intersection & boundary touch still veto (COLLISION / CONTACT)
    open10_v, open10_f = _open_flat_sheet(10.0)
    cut_diag = step.inspect_pose_sleeve_offset((open10_v, open10_f), plan, offset_override_mm=6.0, strict=True)
    assert cut_diag.clearance_status == "COLLISION"
    assert cut_diag.sleeve_clearance_mm is not None and cut_diag.sleeve_clearance_mm < -1.0

    touch_diag = step.inspect_pose_sleeve_offset((open10_v, open10_f), plan, offset_override_mm=10.0, strict=True)
    assert touch_diag.clearance_status in ("CONTACT", "COLLISION")
    assert touch_diag.sleeve_clearance_mm is not None and touch_diag.sleeve_clearance_mm <= 0.0

    # 3a. Outer sleeve rim partially overhanging an annular scan hole (r_in=4.2 < r_sleeve) -> COLLISION!
    partial_ring_v, partial_ring_f = _open_annular_sheet(10.0, r_in=4.2, r_out=6.0)
    partial_hole_diag = step.inspect_pose_sleeve_offset(
        (partial_ring_v, partial_ring_f), plan, offset_override_mm=0.5, strict=True,
    )
    assert partial_hole_diag.clearance_status == "COLLISION"
    assert partial_hole_diag.sleeve_clearance_mm is not None and partial_hole_diag.sleeve_clearance_mm < 0.0

    # 3b. Submerged under a wider central scan hole (r_in=6.0 > r_sleeve=5.8, inner vertices still within
    #     occlusal_radius_mm=6.2 so tissue=10.0, no triangle & no -axis ray hit, offset < tissue) -> UNKNOWN!
    ring_v, ring_f = _open_annular_sheet(10.0, r_in=6.0, r_out=7.5)
    hole_diag = step.inspect_pose_sleeve_offset((ring_v, ring_f), plan, offset_override_mm=0.5, strict=True)
    assert hole_diag.clearance_status == "UNKNOWN"
    assert hole_diag.sleeve_clearance_mm is None
    assert hole_diag.min_signed_mm is None and hole_diag.lower_bound_mm is None

    # 4. Open cup missing top lid (offset > tissue, sleeve buried inside open cavity) -> UNKNOWN (never CLEAR!)
    cup_v, cup_f = _open_cup_with_top_hole(r_wall=6.35, z_floor=1.0, z_top=16.0)
    cup_diag = step.inspect_pose_sleeve_offset((cup_v, cup_f), plan, offset_override_mm=2.0, strict=True)
    assert cup_diag.clearance_status == "UNKNOWN"
    assert cup_diag.sleeve_clearance_mm is None

    # 5. Floating above open IOS without closed_mesh -> fail-closed UNKNOWN (sleeve_offset_mm still reported);
    #    same floating pose WITH validated closed_mesh -> CLEAR!
    open2_v, open2_f = _open_flat_sheet(2.0)
    float_open = step.inspect_pose_sleeve_offset((open2_v, open2_f), plan, strict=True)
    assert float_open.clearance_status == "UNKNOWN"
    assert float_open.sleeve_clearance_mm is None
    assert float_open.sleeve_offset_mm == pytest.approx(2.5, abs=1e-9)
    assert float_open.tissue_thickness_along_axis_mm == pytest.approx(2.0, abs=1e-9)
    msg_open = step.format_sleeve_diagnostic(float_open)
    assert msg_open.startswith("UNKNOWN · ") and "2.50 mm" in msg_open and "CLEAR" not in msg_open

    closed2_v, closed2_f = _closed_box(12.0, 12.0, 4.0, center=(0.0, 0.0, -2.0))
    float_closed = step.inspect_pose_sleeve_offset(
        (open2_v, open2_f), plan, closed_mesh=(closed2_v, closed2_f), strict=True,
    )
    assert float_closed.clearance_status == "CLEAR"
    assert float_closed.sleeve_clearance_mm is not None and float_closed.sleeve_clearance_mm > 0.2

    # 6. Real-upper-style deep bone pose below a cropped ROI cap: even when closed_mesh only covers z in [13, 25],
    #    a sleeve at [0.5, 8.5] mm below the crop cap is vetoed by oral -axis rays against open IOS at z=25!
    open25_v, open25_f = _open_flat_sheet(25.0)
    cropped_roi_v, cropped_roi_f = _closed_box(12.0, 12.0, 6.0, center=(0.0, 0.0, 19.0))  # z in [13, 25]
    deep_below_cap = step.inspect_pose_sleeve_offset(
        (open25_v, open25_f), plan, offset_override_mm=0.5, closed_mesh=(cropped_roi_v, cropped_roi_f), strict=True,
    )
    assert deep_below_cap.clearance_status == "COLLISION"
    assert deep_below_cap.sleeve_clearance_mm is not None and deep_below_cap.sleeve_clearance_mm < -10.0

    # Smuggling an open mesh into closed_mesh must fail closed
    with pytest.raises(step.GuidePipelineError):
        step.inspect_pose_sleeve_offset((open2_v, open2_f), plan, closed_mesh=(open2_v, open2_f), strict=True)
    bad_cm = step.inspect_pose_sleeve_offset((open2_v, open2_f), plan, closed_mesh=(open2_v, open2_f), strict=False)
    assert bad_cm.clearance_status == "UNKNOWN" and bad_cm.sleeve_clearance_mm is None

    # 7. Step 7 panel _on_check_sleeve_offset (guide_export_panel.py:434): open IOS vetoes COLLISION,
    #    fail-closes UNKNOWN before insertion closure, and certifies CLEAR once last_insertion supplies closed_mesh.
    panel = _bare_s7_panel()
    monkeypatch.setattr(panel_mod, "registered_ios_key", lambda m: ("ios", 1) if m is not None else None)
    panel.ios_provider = lambda: Mock()
    panel.insertion_mode = NS(currentIndex=0)
    panel.insertion_box, panel.insertion_status, panel.insertion_button = Mock(), Mock(), Mock()
    panel.undercut_heatmap_check = Mock(checked=False)
    panel.sleeve_check_button, panel.sleeve_check_status = Mock(), Mock()
    panel.direction.setEnabled = Mock()
    panel.direction_spins = [Mock(value=v) for v in (0.0, 0.0, 1.0)]
    panel.drill_box = Mock()
    panel.session.select_step(7)
    panel.session.draft_implant_pose = EditPose((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0)

    panel._registered_mesh = lambda: (open10_v, open10_f)
    panel.fields["offset"] = (NS(text="0.5"), "Offset từ platform đến đáy sleeve (mm)")
    p_sub = panel._on_check_sleeve_offset()
    assert p_sub is not None and p_sub.clearance_status == "COLLISION" and p_sub.sleeve_clearance_mm < 0.0
    assert "COLLISION" in panel.sleeve_check_status.setText.call_args.args[0]

    panel._registered_mesh = lambda: (open2_v, open2_f)
    panel.fields["offset"][0].text = ""
    panel.refresh()
    p_open = panel._on_check_sleeve_offset()
    assert p_open is not None and p_open.clearance_status == "UNKNOWN" and p_open.sleeve_clearance_mm is None

    chk = insertion.InsertionCheck(
        1.0, 40.0, 0.025, 0.5, True, 4, (0.0, 0.0, -1.0), "PASS", "lower", 1.0, "PASS", True, "numpy",
    )
    panel.last_insertion = step.InsertionEstimate(
        chk, True, closed_vertices_lps=closed2_v, closed_faces=closed2_f,
    )
    p_closed = panel._on_check_sleeve_offset()
    assert p_closed is not None and p_closed.clearance_status == "CLEAR" and p_closed.sleeve_clearance_mm > 0.2


def test_v271_r2_p2_1_heatmap_strict_input_types_and_missing_depth_mm():
    v, f = _closed_box(4.0, 4.0, 2.0)
    umap_no_depth = insertion.undercut_map((v, f), (0.0, 0.0, -1.0), 0.002, backend="numpy")
    assert umap_no_depth.depth_mm is None
    umap_with_depth = insertion.undercut_scalar_map(
        (v, f), (0.0, 0.0, -1.0), eps=0.002, depth_cap_mm=2.0, depth_resolution_mm=0.01,
        depth_limit_mm=0.2, backend="numpy",
    )
    assert umap_with_depth.depth_mm is not None

    # scalar_mode="depth_mm" with depth_mm is None MUST raise GuidePipelineError (no silent fallback)
    with pytest.raises(step.GuidePipelineError):
        step.build_undercut_heatmap_polydata_ras(v, f, umap_no_depth, scalar_mode="depth_mm")

    for bad_mode in ("invalid", "", None, True, 0):
        with pytest.raises(step.GuidePipelineError):
            step.build_undercut_heatmap_polydata_ras(v, f, umap_with_depth, scalar_mode=bad_mode)  # type: ignore[arg-type]

    # Strict faces validation: reject bool, float, negative, out-of-bounds, empty, wrong rank/cols
    for bad_faces in (
        None,
        True,
        "0 1 2",
        np.ones((len(f), 3), dtype=bool),
        f.astype(np.float64),
        f.astype(np.float32),
        [[True, 1, 2], [0, 2, 3]],
        [[0, 1, 2.0], [0, 2, 3]],
        [[0, 1, 2.5], [0, 2, 3]],
        [[-1, 1, 2]],
        [[0, 1, len(v)]],
        np.empty((0, 3), dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
        np.zeros((2, 4), dtype=np.int64),
    ):
        with pytest.raises(step.GuidePipelineError):
            step.build_undercut_heatmap_polydata_ras(v, bad_faces, umap_with_depth)

    # Strict vertices_lps validation: reject bool, NaN, Inf, >1e150, <3 points, wrong shape
    v_nan = v.copy()
    v_nan[0, 0] = float("nan")
    v_inf = v.copy()
    v_inf[0, 1] = float("inf")
    v_huge = v.copy()
    v_huge[0, 2] = 1e200
    v_list_bool = v.tolist()
    v_list_bool[0][0] = True
    for bad_verts in (
        None,
        True,
        np.ones_like(v, dtype=bool),
        v_list_bool,
        v_nan,
        v_inf,
        v_huge,
        v[:2],
        v[:, :2],
    ):
        with pytest.raises(step.GuidePipelineError):
            step.build_undercut_heatmap_polydata_ras(bad_verts, [[0, 1, 2]], umap_with_depth)

    # Malformed scalar arrays inside UndercutMap rejected fail-closed
    bad_inf_dep = replace_umap = insertion.UndercutMap(
        is_undercut=umap_with_depth.is_undercut,
        depth_mm=np.full(len(v), float("inf")),
        direction=umap_with_depth.direction,
        eps=umap_with_depth.eps,
    )
    with pytest.raises(step.GuidePipelineError):
        step.build_undercut_heatmap_polydata_ras(v, f, replace_umap, scalar_mode="depth_mm")
    assert bad_inf_dep is replace_umap


def test_v271_r2_p2_2_catmull_rom_and_projection_extreme_coords_zero_runtime_warning():
    box_v, box_f = _closed_box(5.0, 5.0, 2.0)
    valid_ctrl = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 3.0, 0.0]], dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for mag in (1e151, 1e200, -1e200, 1e300, 1e308, -1e308):
            pts_huge = np.array([[0.0, 0.0, 0.0], [mag, 0.0, 0.0], [0.0, mag, 0.0]], dtype=np.float64)
            for alpha_val in (0.5, 0.0, 1.0):
                with pytest.raises(gp.GuidePipelineError):
                    gp.catmull_rom_closed_curve(pts_huge, alpha=alpha_val)
            with pytest.raises(gp.GuidePipelineError):
                gp.project_curve_to_mesh(pts_huge, box_v, box_f)
            unit_box_v = box_v / 5.0
            with pytest.raises(gp.GuidePipelineError):
                gp.project_curve_to_mesh(valid_ctrl, unit_box_v * abs(mag), box_f)
        # Degree-4 cross-product norm scale (1e140 <= 1e150 bound, overflows area2^2 without errstate)
        with pytest.raises(gp.GuidePipelineError):
            gp.project_curve_to_mesh(valid_ctrl, box_v * 1e140, box_f)
        with pytest.raises(gp.GuidePipelineError):
            gp.project_curve_to_mesh(valid_ctrl, box_v, box_f, max_distance_mm=1e200)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == [], [str(w.message) for w in runtime_warnings]
