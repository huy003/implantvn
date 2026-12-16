"""Wave 13 — V2-92 (BSP-M6-02/03): Surgical Guide Tripod Seating Stability,
Support-Polygon Margin & Axial-Wall Retention/Undercut Balance QC.

Verifies:
1. Worktree import hygiene & 0 legacy ortho branding across all touched files.
2. Exact analytical tripod seating stability (``ivn/guide_hug.py``):
   - Equilateral tripod triangle inradius margin, polygon area, AP/cross-arch spans, 3D contact area.
   - Rectangular support polygon interior/boundary/edge-outside/corner-outside exact signed distances.
   - Distal-extension cantilever sleeve outside support polygon -> FAIL with negative margin.
   - Rotating-calipers large-hull path (> 512 hull vertices) parity vs brute-force O(h^2).
   - Zero hardcoded clinical defaults, exact threshold boundaries, fail-closed on degenerate/collinear inputs.
3. Exact analytical axial-wall retention vs undercut & bilateral symmetry QC (``ivn/insertion.py``):
   - Pure vertical arch prism, analytic icosphere zone integrals, bilateral symmetric undercuts PASS,
     unilateral undercut FAIL, steeply tapered non-retentive walls FAIL, excessive undercut FAIL.
   - Zero hardcoded clinical defaults & fail-closed on horizontal plate / degenerate meshes.
4. SE(3) invariance at ||t|| = 1000 mm across random SO(3) rotations for BOTH functions.
5. Adversarial hardening: recursive bool/np.bool_ in UserList/deque/generators/object arrays,
   10**400, 1e200, NaN/Inf, >1024 sleeve cap, EvilStr subclasses, 20+ PHI/path/F06 payloads (0 echo).
6. Tamper-proof, PHI-free ``guide_seating_stability_diagnostics`` (``guide_window_step.py``):
   - Rejects forged subclasses, object.__setattr__ extra attrs/shadowed validate/child-vs-parent mismatch,
     PHI/path injections in failure_reasons, governance flag tampering, NaN/Inf/bool.
   - CS-2 export lock & ReviewGraph 100% immutable.
7. Real anonymized IOS cases (``real_lower`` & ``real_upper``) end-to-end + SE(3) 1000 mm smoke.
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
import itertools
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.guide_hug import (  # noqa: E402
    GuideTripodStabilityReport,
    HuggingError,
    SleeveStabilityMarginItem,
    evaluate_guide_seating_tripod_stability,
)
from ivn.insertion import (  # noqa: E402
    InsertionError,
    RetentionUndercutBalanceQC,
    evaluate_insertion_retention_undercut_balance,
)
import ImplantVNLib  # noqa: E402
from ImplantVNLib.logic import chairside_export  # noqa: E402
from ImplantVNLib.logic.guide_window_step import (  # noqa: E402
    GuideWindowStep,
    GuideWindowStepError,
    guide_seating_stability_diagnostics,
)
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.real_sample import load_real_bundle  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError  # noqa: E402


# =============================================================================
# Helpers: synthetic meshes, adversarial types, SE(3), demo bundles
# =============================================================================


class _EvilStr(str):
    def __new__(cls, base: str, rendered: str) -> "_EvilStr":
        obj = super().__new__(cls, base)
        obj._rendered = rendered
        return obj

    def __str__(self) -> str:
        return self._rendered


class _NestedEvilStr(str):
    def __new__(cls, base: str, mid: str, leaf: str) -> "_NestedEvilStr":
        obj = super().__new__(cls, base)
        obj._mid = mid
        obj._leaf = leaf
        return obj

    def __str__(self) -> str:
        return _EvilStr(self._mid, self._leaf)


class _RaisingEvilStr(str):
    def __str__(self) -> str:
        raise RuntimeError("boom")


class _FlipFlopEvilStr(str):
    def __new__(cls, base: str, payload: str) -> "_FlipFlopEvilStr":
        obj = super().__new__(cls, base)
        obj._payload = payload
        obj._calls = 0
        return obj

    def __str__(self) -> str:
        self._calls += 1
        return super().__str__() if self._calls == 1 else self._payload


class _BenignStrSubclass(str):
    pass


def _equilateral_tripod(side: float = 30.0, z: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Equilateral triangle in z=const plane with exact analytic inradius = side / (2*sqrt(3))."""
    h = side * math.sqrt(3.0) / 2.0
    v = np.array(
        [
            [0.0, 0.0, z],
            [side, 0.0, z],
            [0.5 * side, h, z],
        ],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2]], dtype=np.int64)
    return v, f


def _rect_contact_patch(width: float = 40.0, height: float = 20.0, z: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    hx, hy = 0.5 * width, 0.5 * height
    v = np.array(
        [
            [-hx, -hy, z],
            [hx, -hy, z],
            [hx, hy, z],
            [-hx, hy, z],
        ],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return v, f


def _closed_box_mesh(hx: float, hy: float, hz: float) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented box [-hx, hx] x [-hy, hy] x [-hz, hz]."""
    v = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (-z)
            [4, 5, 6], [4, 6, 7],  # top (+z)
            [0, 1, 5], [0, 5, 4],  # -y wall
            [2, 3, 7], [2, 7, 6],  # +y wall
            [0, 4, 7], [0, 7, 3],  # -x wall
            [1, 2, 6], [1, 6, 5],  # +x wall
        ],
        dtype=np.int64,
    )
    return v, f


def _arch_wall_mesh(
    *,
    left_undercut_deg: float = 0.0,
    right_undercut_deg: float = 0.0,
    wall_draft_deg: float = 0.0,
    x_span: float = 20.0,
    y_half: float = 6.0,
    height: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build an elongated open dental-arch wall phantom spanning [-x_span, +x_span] along X.

    Insertion axis is d = (0, 0, -1) (mouth -> tissue), so occlusal up is +Z.
    - Each quadrant (left x < 0, right x > 0) has buccal (+Y) and lingual (-Y) axial walls
      plus an occlusal top strip (+Z normal, excluded from axial walls).
    - Positive ``*_undercut_deg`` tilts that side's buccal/lingual outward normals downward
      toward d = (0, 0, -1) (undercut).
    - Positive ``wall_draft_deg`` tilts non-undercut walls upward toward -d = (0, 0, +1).
    """
    verts: List[List[float]] = []
    faces: List[List[int]] = []

    def _add_quad(p0, p1, p2, p3, outward_hint):
        base = len(verts)
        verts.extend([list(p0), list(p1), list(p2), list(p3)])
        n = np.cross(np.asarray(p1) - np.asarray(p0), np.asarray(p2) - np.asarray(p0))
        if float(np.dot(n, outward_hint)) >= 0.0:
            faces.append([base, base + 1, base + 2])
            faces.append([base, base + 2, base + 3])
        else:
            faces.append([base, base + 2, base + 1])
            faces.append([base, base + 3, base + 2])

    # Build left half [-x_span, -2] and right half [+2, +x_span] so PCA major axis is strictly X.
    for sign_x, u_deg in ((-1.0, left_undercut_deg), (1.0, right_undercut_deg)):
        x0, x1 = (min(sign_x * 2.0, sign_x * x_span), max(sign_x * 2.0, sign_x * x_span))
        # Split each side's buccal/lingual wall into 2 horizontal bands:
        # upper half (z in [h/2, h]) with wall_draft_deg, lower cervical half (z in [0, h/2]) with u_deg.
        half_h = 0.5 * height
        shift_top = half_h * math.tan(math.radians(wall_draft_deg))
        shift_cerv = half_h * math.tan(math.radians(u_deg))
        for sign_y in (-1.0, 1.0):
            y_mid = sign_y * y_half
            y_top = sign_y * (y_half - shift_top)
            y_bot = sign_y * (y_half - shift_cerv)
            # Upper band (mid -> top)
            _add_quad(
                (x0, y_mid, half_h),
                (x1, y_mid, half_h),
                (x1, y_top, height),
                (x0, y_top, height),
                np.array([0.0, sign_y, 0.0]),
            )
            # Lower cervical band (bot -> mid); if u_deg > 0, y_bot is inset -> outward normal tilts -Z (undercut!)
            _add_quad(
                (x0, y_bot, 0.0),
                (x1, y_bot, 0.0),
                (x1, y_mid, half_h),
                (x0, y_mid, half_h),
                np.array([0.0, sign_y, 0.0]),
            )
        # Flat occlusal roof (+Z normal -> excluded from axial walls)
        y_top_abs = y_half - shift_top
        _add_quad(
            (x0, -y_top_abs, height),
            (x1, -y_top_abs, height),
            (x1, y_top_abs, height),
            (x0, y_top_abs, height),
            np.array([0.0, 0.0, 1.0]),
        )

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _icosphere(radius: float = 10.0, subdivisions: int = 3) -> Tuple[np.ndarray, np.ndarray]:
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
        cache = {}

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


def _se3_transform(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    t = rng.normal(size=3)
    t = t / float(np.linalg.norm(t)) * t_norm
    return rot, t


def _assert_all_plain_strings(obj: Any) -> None:
    if isinstance(obj, str):
        assert type(obj) is str
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert type(k) is str
            _assert_all_plain_strings(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_all_plain_strings(item)


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


def _graph_snapshot(gate: WorkflowGate) -> dict:
    return {
        "artifacts": {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        "log": deepcopy(gate.graph.log),
        "intake_blocked": gate.is_intake_blocked,
        "can_export": gate.can_export_report(),
    }


def _make_unapproved_real_session(pathway: str) -> Any:
    gate = WorkflowGate(pathway)
    pose = EditPose((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0, None, "none")
    return SimpleNamespace(
        layers=SimpleNamespace(mode="clinician"),
        gate=gate,
        demo_mode=False,
        real_decision_pose=None,
        is_real_case=lambda: True,
        is_clinic_case=lambda: False,
        current_real_pose=lambda: pose,
        real_missing=lambda step: ["step_8", "step_9"] if step >= 9 else [],
    )


# =============================================================================
# 1. Worktree import hygiene & zero legacy ortho branding
# =============================================================================


def test_01_worktree_imports_resolve_inside_repo_root() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(_REPO_ROOT)


def test_02_zero_legacy_ortho_branding_across_v292_files() -> None:
    forbidden = "".join(["ce", "ph", "vn"])
    targets = [
        _REPO_ROOT / "ivn" / "guide_hug.py",
        _REPO_ROOT / "ivn" / "insertion.py",
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_window_step.py",
        Path(__file__).resolve(),
    ]
    for path in targets:
        assert forbidden not in path.read_text(encoding="utf-8").lower()


# =============================================================================
# 2. Analytical Tripod Seating Stability & Support-Polygon Margin
# =============================================================================


def test_03_equilateral_tripod_centered_sleeve_exact_inradius_pass() -> None:
    side = 30.0
    v, f = _equilateral_tripod(side=side, z=4.0)
    incenter = np.array([[0.5 * side, side * math.sqrt(3.0) / 6.0, 12.0]], dtype=np.float64)
    expected_inradius = side / (2.0 * math.sqrt(3.0))
    expected_area = (math.sqrt(3.0) / 4.0) * side * side
    expected_ap = side * math.sqrt(3.0) / 2.0

    rep = evaluate_guide_seating_tripod_stability(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=incenter,
        min_support_margin_mm=5.0,
        min_support_polygon_area_mm2=200.0,
        min_ap_spread_mm=20.0,
        min_active_contact_area_mm2=200.0,
        sleeve_ids=("SLV-46",),
    )
    assert type(rep) is GuideTripodStabilityReport
    assert rep.status == "PASS" and rep.passed is True
    assert rep.n_hull_vertices == 3
    assert rep.support_polygon_area_mm2 == pytest.approx(expected_area, rel=1e-12, abs=1e-12)
    assert rep.active_contact_area_mm2 == pytest.approx(expected_area, rel=1e-12, abs=1e-12)
    assert rep.ap_spread_mm == pytest.approx(expected_ap, rel=1e-12, abs=1e-12)
    assert rep.cross_arch_spread_mm == pytest.approx(side, rel=1e-12, abs=1e-12)
    assert rep.min_sleeve_margin_mm == pytest.approx(expected_inradius, rel=1e-12, abs=1e-12)
    assert rep.n_cantilever_sleeves == 0
    assert len(rep.sleeve_margins) == 1
    item = rep.sleeve_margins[0]
    assert item.sleeve_id == "SLV-46"
    assert item.signed_margin_mm == pytest.approx(expected_inradius, rel=1e-12, abs=1e-12)
    assert item.is_inside_support_polygon is True
    assert item.cantilever_risk is False
    assert item.status == "PASS" and item.passed is True
    assert rep.failure_reasons == ()
    assert rep.measurement_label == "ESTIMATED"
    assert rep.review_status == "draft_ai"
    assert rep.requires_doctor_confirmation is True


def test_04_rectangle_interior_boundary_edge_and_corner_exact_signed_distances() -> None:
    v, f = _rect_contact_patch(width=40.0, height=20.0, z=0.0)
    sleeves = np.array(
        [
            [0.0, 0.0, 5.0],       # center: +10.0 mm inside
            [17.0, 6.0, 5.0],      # near right edge: +3.0 mm inside
            [20.0, 0.0, 5.0],      # on right edge: 0.0 mm
            [25.0, 0.0, 5.0],      # outside right edge: -5.0 mm (cantilever)
            [23.0, 14.0, 5.0],     # outside top-right corner (+3, +4): -5.0 mm (cantilever)
        ],
        dtype=np.float64,
    )
    rep = evaluate_guide_seating_tripod_stability(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=sleeves,
        min_support_margin_mm=2.0,
        min_support_polygon_area_mm2=500.0,
        min_ap_spread_mm=15.0,
        min_active_contact_area_mm2=500.0,
        sleeve_ids=("CENTER", "NEAR-EDGE", "ON-EDGE", "DISTAL-EDGE", "DISTAL-CORNER"),
    )
    assert rep.support_polygon_area_mm2 == pytest.approx(800.0, abs=1e-12)
    assert rep.ap_spread_mm == pytest.approx(20.0, abs=1e-12)
    assert rep.cross_arch_spread_mm == pytest.approx(math.hypot(40.0, 20.0), abs=1e-12)
    expected = [10.0, 3.0, 0.0, -5.0, -5.0]
    for item, exp_m in zip(rep.sleeve_margins, expected):
        assert item.signed_margin_mm == pytest.approx(exp_m, abs=1e-12)
    assert [it.is_inside_support_polygon for it in rep.sleeve_margins] == [True, True, False, False, False]
    assert [it.cantilever_risk for it in rep.sleeve_margins] == [False, False, False, True, True]
    assert [it.status for it in rep.sleeve_margins] == ["PASS", "PASS", "FAIL", "FAIL", "FAIL"]
    assert rep.n_cantilever_sleeves == 2
    assert rep.min_sleeve_margin_mm == pytest.approx(-5.0, abs=1e-12)
    assert rep.status == "FAIL" and rep.passed is False


def test_05_distal_extension_cantilever_sleeve_fails_with_negative_margin() -> None:
    v, f = _equilateral_tripod(side=30.0)
    cantilever_sleeve = np.array([[42.0, -4.0, 3.0]], dtype=np.float64)
    rep = evaluate_guide_seating_tripod_stability(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=cantilever_sleeve,
        min_support_margin_mm=0.0,
        min_support_polygon_area_mm2=100.0,
        min_ap_spread_mm=10.0,
        min_active_contact_area_mm2=100.0,
    )
    assert rep.status == "FAIL" and rep.passed is False
    assert rep.sleeve_margins_passed is False
    assert rep.n_cantilever_sleeves == 1
    assert rep.min_sleeve_margin_mm == pytest.approx(-math.hypot(12.0, 4.0), abs=1e-12)
    assert rep.sleeve_margins[0].cantilever_risk is True
    assert any("cantilever" in r.lower() for r in rep.failure_reasons)


def test_06_tilted_3d_contact_surface_area_exceeds_projected_polygon_area() -> None:
    # 45-degree sloped triangle: projected XY area = 0.5*20*20 = 200, 3D surface area = 200*sqrt(2).
    v = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 20.0]], dtype=np.float64)
    f = np.array([[0, 1, 2]], dtype=np.int64)
    rep = evaluate_guide_seating_tripod_stability(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[5.0, 5.0, 10.0]],
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=199.0,
        min_ap_spread_mm=10.0,
        min_active_contact_area_mm2=280.0,
    )
    assert rep.support_polygon_area_mm2 == pytest.approx(200.0, abs=1e-12)
    assert rep.active_contact_area_mm2 == pytest.approx(200.0 * math.sqrt(2.0), rel=1e-12)
    assert rep.status == "PASS"


def test_07_tripod_zero_hardcoded_defaults_and_exact_threshold_boundaries() -> None:
    v, f = _rect_contact_patch(40.0, 20.0)
    with pytest.raises(TypeError):
        evaluate_guide_seating_tripod_stability(
            v,
            f,
            insertion_axis_lps=(0, 0, -1),
            sleeve_centers_lps=[[0, 0, 0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=100.0,
            min_ap_spread_mm=10.0,
        )  # missing min_active_contact_area_mm2

    # Exact pass at threshold, fail at threshold + 1e-9 for each of the 4 thresholds.
    eps = 1e-9
    base = dict(
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[0.0, 0.0, 0.0]],
        min_support_margin_mm=10.0,
        min_support_polygon_area_mm2=800.0,
        min_ap_spread_mm=20.0,
        min_active_contact_area_mm2=800.0,
    )
    assert evaluate_guide_seating_tripod_stability(v, f, **base).status == "PASS"
    for key in (
        "min_support_margin_mm",
        "min_support_polygon_area_mm2",
        "min_ap_spread_mm",
        "min_active_contact_area_mm2",
    ):
        strict = dict(base)
        strict[key] = float(base[key]) + eps
        res = evaluate_guide_seating_tripod_stability(v, f, **strict)
        assert res.status == "FAIL" and res.passed is False


def test_08_tripod_collinear_two_tooth_and_degenerate_contacts_fail_closed() -> None:
    # Collinear 2-tooth contact strip along X (triangles are collinear -> zero area)
    v_col = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64)
    f_col = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(
            v_col,
            f_col,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[10.0, 0.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=2.0,
            min_active_contact_area_mm2=10.0,
        )

    # Non-degenerate 3D vertical wall whose 2D projection along insertion_axis is strictly collinear!
    v_vert = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [10.0, 0.0, 15.0]], dtype=np.float64)
    f_vert = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(
            v_vert,
            f_vert,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[10.0, 0.0, 5.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=2.0,
            min_active_contact_area_mm2=10.0,
        )

    # Empty sleeves -> fail closed
    v, f = _equilateral_tripod()
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(
            v,
            f,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=2.0,
            min_active_contact_area_mm2=10.0,
        )


def test_09_tripod_large_convex_hull_rotating_calipers_matches_analytic_circle() -> None:
    # 600-gon (> 512) triggers exact O(h) rotating calipers branch.
    n = 600
    r = 25.0
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ring = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros(n)])
    v = np.vstack([[[0.0, 0.0, 0.0]], ring])
    f = np.column_stack([np.zeros(n, dtype=np.int64), np.arange(1, n + 1), np.roll(np.arange(1, n + 1), -1)])
    rep = evaluate_guide_seating_tripod_stability(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[0.0, 0.0, 2.0]],
        min_support_margin_mm=20.0,
        min_support_polygon_area_mm2=1500.0,
        min_ap_spread_mm=45.0,
        min_active_contact_area_mm2=1500.0,
    )
    assert rep.n_hull_vertices == n
    expected_area = 0.5 * n * r * r * math.sin(2.0 * math.pi / n)
    expected_width = 2.0 * r * math.cos(math.pi / n)
    assert rep.support_polygon_area_mm2 == pytest.approx(expected_area, rel=1e-11)
    assert rep.ap_spread_mm == pytest.approx(expected_width, rel=1e-11)
    assert rep.cross_arch_spread_mm == pytest.approx(2.0 * r, rel=1e-11)
    assert rep.min_sleeve_margin_mm == pytest.approx(r * math.cos(math.pi / n), rel=1e-11)


def test_10_tripod_se3_1000mm_invariance_across_12_random_rotations() -> None:
    v, f = _rect_contact_patch(42.0, 18.0, z=2.0)
    sleeves = np.array([[0.0, 0.0, 8.0], [16.0, -5.0, 8.0], [26.0, 12.0, 8.0]], dtype=np.float64)
    axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    kw = dict(
        min_support_margin_mm=2.0,
        min_support_polygon_area_mm2=500.0,
        min_ap_spread_mm=15.0,
        min_active_contact_area_mm2=500.0,
        sleeve_ids=("S1", "S2", "S3"),
    )
    ref = evaluate_guide_seating_tripod_stability(v, f, insertion_axis_lps=axis, sleeve_centers_lps=sleeves, **kw)
    for seed in range(12):
        rot, t = _se3_transform(100 + seed, t_norm=1000.0)
        assert float(np.linalg.norm(t)) == pytest.approx(1000.0, rel=1e-12)
        got = evaluate_guide_seating_tripod_stability(
            v @ rot.T + t,
            f,
            insertion_axis_lps=rot @ axis,
            sleeve_centers_lps=sleeves @ rot.T + t,
            **kw,
        )
        assert got.status == ref.status
        assert got.n_hull_vertices == ref.n_hull_vertices
        assert got.n_cantilever_sleeves == ref.n_cantilever_sleeves
        assert got.support_polygon_area_mm2 == pytest.approx(ref.support_polygon_area_mm2, abs=1e-9)
        assert got.active_contact_area_mm2 == pytest.approx(ref.active_contact_area_mm2, abs=1e-9)
        assert got.ap_spread_mm == pytest.approx(ref.ap_spread_mm, abs=1e-10)
        assert got.cross_arch_spread_mm == pytest.approx(ref.cross_arch_spread_mm, abs=1e-10)
        assert got.min_sleeve_margin_mm == pytest.approx(ref.min_sleeve_margin_mm, abs=1e-10)
        for a_it, b_it in zip(got.sleeve_margins, ref.sleeve_margins):
            assert a_it.signed_margin_mm == pytest.approx(b_it.signed_margin_mm, abs=1e-10)
            assert a_it.status == b_it.status


# =============================================================================
# 3. Analytical Axial-Wall Retention & Bilateral Undercut Balance QC
# =============================================================================


def test_11_vertical_closed_box_pure_retention_zero_undercut_pass() -> None:
    v, f = _closed_box_mesh(hx=20.0, hy=8.0, hz=5.0)
    qc = evaluate_insertion_retention_undercut_balance(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.8,
        max_undercut_area_fraction=0.1,
        max_bilateral_asymmetry=0.1,
    )
    assert type(qc) is RetentionUndercutBalanceQC
    assert qc.status == "PASS" and qc.passed is True
    assert qc.undercut_area_fraction == pytest.approx(0.0, abs=1e-12)
    assert qc.retention_area_fraction == pytest.approx(1.0, abs=1e-12)
    assert qc.undercut_bilateral_asymmetry == pytest.approx(0.0, abs=1e-12)
    assert qc.retention_bilateral_asymmetry == pytest.approx(0.0, abs=1e-12)
    assert qc.bilateral_asymmetry == pytest.approx(0.0, abs=1e-12)
    # 4 vertical side walls: perimeter = 2*(40+16) = 112, height = 10 -> axial wall area = 1120 mm^2
    assert qc.axial_wall_area_mm2 == pytest.approx(1120.0, abs=1e-12)
    assert qc.failure_reasons == ()


def test_12_icosphere_analytic_spherical_zone_fractions() -> None:
    v, f = _icosphere(radius=10.0, subdivisions=3)
    qc = evaluate_insertion_retention_undercut_balance(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.10,
        max_undercut_area_fraction=0.60,
        max_bilateral_asymmetry=0.15,
    )
    expected_ret = math.sin(math.radians(15.0)) / (2.0 * math.sin(math.radians(60.0)))
    assert qc.undercut_area_fraction == pytest.approx(0.5, abs=0.03)
    assert qc.retention_area_fraction == pytest.approx(expected_ret, abs=0.03)
    assert qc.bilateral_asymmetry < 0.10
    assert qc.status == "PASS"


def test_13_bilateral_symmetric_undercut_passes_while_unilateral_undercut_fails() -> None:
    # Symmetric bilateral 20 deg cervical undercut on BOTH left & right quadrants:
    # Upper band (vertical 0 deg) = retention, lower band (20 deg undercut) = undercut.
    v_sym, f_sym = _arch_wall_mesh(left_undercut_deg=20.0, right_undercut_deg=20.0)
    qc_sym = evaluate_insertion_retention_undercut_balance(
        v_sym,
        f_sym,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.40,
        max_undercut_area_fraction=0.60,
        max_bilateral_asymmetry=0.20,
    )
    assert qc_sym.status == "PASS" and qc_sym.passed is True
    assert qc_sym.undercut_bilateral_asymmetry == pytest.approx(0.0, abs=1e-12)
    assert qc_sym.retention_bilateral_asymmetry == pytest.approx(0.0, abs=1e-12)
    assert qc_sym.bilateral_asymmetry == pytest.approx(0.0, abs=1e-12)
    assert qc_sym.undercut_area_fraction > 0.45

    # Unilateral 20 deg undercut on LEFT side only (right side purely vertical):
    v_uni, f_uni = _arch_wall_mesh(left_undercut_deg=20.0, right_undercut_deg=0.0)
    qc_uni = evaluate_insertion_retention_undercut_balance(
        v_uni,
        f_uni,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.40,
        max_undercut_area_fraction=0.60,
        max_bilateral_asymmetry=0.20,
    )
    assert qc_uni.retention_passed is True
    assert qc_uni.undercut_passed is True
    assert qc_uni.bilateral_symmetry_passed is False
    assert qc_uni.undercut_bilateral_asymmetry == pytest.approx(1.0, abs=1e-12)
    assert qc_uni.bilateral_asymmetry == pytest.approx(1.0, abs=1e-12)
    assert qc_uni.status == "FAIL" and qc_uni.passed is False


def test_14_steeply_tapered_non_retentive_walls_fail_retention_threshold() -> None:
    # 35 deg positive draft on upper walls and -35 deg (wait: positive 35 deg on both bands -> 0 undercut, 0 retention)
    v, f = _arch_wall_mesh(left_undercut_deg=-35.0, right_undercut_deg=-35.0, wall_draft_deg=35.0)
    qc = evaluate_insertion_retention_undercut_balance(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.25,
        max_undercut_area_fraction=0.30,
        max_bilateral_asymmetry=0.20,
    )
    assert qc.undercut_area_fraction == pytest.approx(0.0, abs=1e-12)
    assert qc.retention_area_fraction == pytest.approx(0.0, abs=1e-12)
    assert qc.retention_passed is False
    assert qc.undercut_passed is True
    assert qc.status == "FAIL"


def test_15_excessive_bilateral_undercut_fails_undercut_threshold() -> None:
    v, f = _arch_wall_mesh(left_undercut_deg=25.0, right_undercut_deg=25.0)
    qc = evaluate_insertion_retention_undercut_balance(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.20,
        max_undercut_area_fraction=0.20,
        max_bilateral_asymmetry=0.20,
    )
    assert qc.undercut_area_fraction > 0.45
    assert qc.undercut_passed is False
    assert qc.bilateral_symmetry_passed is True
    assert qc.status == "FAIL"


def test_16_retention_zero_defaults_and_flat_plate_fail_closed() -> None:
    v, f = _closed_box_mesh(20.0, 8.0, 5.0)
    with pytest.raises(TypeError):
        evaluate_insertion_retention_undercut_balance(
            v,
            f,
            insertion_axis_lps=(0, 0, -1),
            min_retention_area_fraction=0.3,
            max_undercut_area_fraction=0.3,
        )  # missing max_bilateral_asymmetry

    # Purely flat horizontal plate has 0 axial wall faces -> fail closed
    v_flat, f_flat = _rect_contact_patch(40.0, 20.0)
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(
            v_flat,
            f_flat,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            min_retention_area_fraction=0.2,
            max_undercut_area_fraction=0.3,
            max_bilateral_asymmetry=0.2,
        )

    # Invalid fraction > 1 or < 0 -> fail closed
    for bad_kw in (
        dict(min_retention_area_fraction=-0.01, max_undercut_area_fraction=0.3, max_bilateral_asymmetry=0.2),
        dict(min_retention_area_fraction=1.01, max_undercut_area_fraction=0.3, max_bilateral_asymmetry=0.2),
        dict(min_retention_area_fraction=0.2, max_undercut_area_fraction=-0.1, max_bilateral_asymmetry=0.2),
        dict(min_retention_area_fraction=0.2, max_undercut_area_fraction=0.3, max_bilateral_asymmetry=1.5),
        dict(min_retention_area_fraction=0.2, max_undercut_area_fraction=0.3, max_bilateral_asymmetry=0.2, axial_wall_max_draft_deg=90.0),
        dict(min_retention_area_fraction=0.2, max_undercut_area_fraction=0.3, max_bilateral_asymmetry=0.2, retention_max_draft_deg=70.0),
    ):
        with pytest.raises(InsertionError):
            evaluate_insertion_retention_undercut_balance(v, f, insertion_axis_lps=(0, 0, -1), **bad_kw)


def test_17_retention_se3_1000mm_invariance_symmetric_and_unilateral() -> None:
    axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    kw = dict(min_retention_area_fraction=0.40, max_undercut_area_fraction=0.60, max_bilateral_asymmetry=0.25)
    for left_deg, right_deg in ((20.0, 20.0), (20.0, 0.0)):
        v, f = _arch_wall_mesh(left_undercut_deg=left_deg, right_undercut_deg=right_deg)
        ref = evaluate_insertion_retention_undercut_balance(v, f, insertion_axis_lps=axis, **kw)
        for seed in range(12):
            rot, t = _se3_transform(300 + seed, t_norm=1000.0)
            assert float(np.linalg.norm(t)) == pytest.approx(1000.0, rel=1e-12)
            got = evaluate_insertion_retention_undercut_balance(
                v @ rot.T + t, f, insertion_axis_lps=rot @ axis, **kw
            )
            assert got.status == ref.status
            assert got.undercut_area_fraction == pytest.approx(ref.undercut_area_fraction, abs=1e-11)
            assert got.retention_area_fraction == pytest.approx(ref.retention_area_fraction, abs=1e-11)
            assert got.undercut_bilateral_asymmetry == pytest.approx(ref.undercut_bilateral_asymmetry, abs=1e-11)
            assert got.retention_bilateral_asymmetry == pytest.approx(ref.retention_bilateral_asymmetry, abs=1e-11)
            assert got.bilateral_asymmetry == pytest.approx(ref.bilateral_asymmetry, abs=1e-11)
            assert got.left_undercut_area_mm2 == pytest.approx(ref.left_undercut_area_mm2, abs=1e-9)
            assert got.right_undercut_area_mm2 == pytest.approx(ref.right_undercut_area_mm2, abs=1e-9)


# =============================================================================
# 4. Adversarial Numeric / Container / Overflow / Bool Rejection
# =============================================================================


def test_18_tripod_rejects_bool_and_np_bool_in_userlist_deque_and_arrays() -> None:
    v, f = _equilateral_tripod()
    base = dict(
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[15.0, 8.0, 0.0]],
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=10.0,
        min_ap_spread_mm=5.0,
        min_active_contact_area_mm2=10.0,
    )
    # Bool inside UserList / deque vertices, faces, axis, sleeves
    bad_verts = [
        UserList([[True, 0.0, 0.0], [30.0, 0.0, 0.0], [15.0, 26.0, 0.0]]),
        deque([deque([0.0, np.bool_(False), 0.0]), [30.0, 0.0, 0.0], [15.0, 26.0, 0.0]]),
        np.array([[True, False, False], [False, True, False], [False, False, True]], dtype=bool),
        np.array([[True, 0.0, 0.0], [30.0, 0.0, 0.0], [15.0, 26.0, 0.0]], dtype=object),
    ]
    for bv in bad_verts:
        with pytest.raises(HuggingError):
            evaluate_guide_seating_tripod_stability(bv, f, **base)

    for bf in (UserList([[0, True, 2]]), deque([deque([0, np.bool_(True), 2])]), np.array([[False, True, True]], dtype=bool)):
        with pytest.raises(HuggingError):
            evaluate_guide_seating_tripod_stability(v, bf, **base)

    for bax in (UserList([0.0, 0.0, True]), deque([0.0, np.bool_(True), 0.0]), np.array([False, False, True])):
        with pytest.raises(HuggingError):
            evaluate_guide_seating_tripod_stability(v, f, **{**base, "insertion_axis_lps": bax})

    for bslv in (UserList([deque([15.0, True, 0.0])]), np.array([[True, False, False]])):
        with pytest.raises(HuggingError):
            evaluate_guide_seating_tripod_stability(v, f, **{**base, "sleeve_centers_lps": bslv})

    for key in ("min_support_margin_mm", "min_support_polygon_area_mm2", "min_ap_spread_mm", "min_active_contact_area_mm2"):
        for bval in (True, False, np.bool_(True)):
            with pytest.raises(HuggingError):
                evaluate_guide_seating_tripod_stability(v, f, **{**base, key: bval})


def test_19_retention_rejects_bool_and_np_bool_in_userlist_deque_and_arrays() -> None:
    v, f = _closed_box_mesh(20.0, 8.0, 5.0)
    base = dict(
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.2,
        max_undercut_area_fraction=0.3,
        max_bilateral_asymmetry=0.3,
    )
    vl = v.tolist()
    vl[0] = deque([True, vl[0][1], vl[0][2]])
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(UserList(vl), f, **base)

    fl = f.tolist()
    fl[0] = [0, np.bool_(True), 1]
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(v, UserList(fl), **base)

    for bax in (UserList([0.0, 0.0, True]), deque([0.0, np.bool_(False), 1.0])):
        with pytest.raises(InsertionError):
            evaluate_insertion_retention_undercut_balance(v, f, **{**base, "insertion_axis_lps": bax})

    for key in ("min_retention_area_fraction", "max_undercut_area_fraction", "max_bilateral_asymmetry"):
        for bval in (True, False, np.bool_(True)):
            with pytest.raises(InsertionError):
                evaluate_insertion_retention_undercut_balance(v, f, **{**base, key: bval})


def test_20_tripod_and_retention_reject_huge_overflow_10_pow_400_1e200_nan_inf() -> None:
    v_tri, f_tri = _equilateral_tripod()
    base_tri = dict(
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[15.0, 8.0, 0.0]],
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=10.0,
        min_ap_spread_mm=5.0,
        min_active_contact_area_mm2=10.0,
    )
    for bad_scalar in (10**400, -10**400, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(HuggingError):
            evaluate_guide_seating_tripod_stability(v_tri, f_tri, **{**base_tri, "min_support_margin_mm": bad_scalar})
        with pytest.raises(HuggingError):
            evaluate_guide_seating_tripod_stability(
                [[bad_scalar, 0.0, 0.0], [30.0, 0.0, 0.0], [15.0, 26.0, 0.0]], f_tri, **base_tri
            )
    # 1e200 overflows cross product / distance norm -> fails closed cleanly
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(
            [[0.0, 0.0, 0.0], [1e200, 0.0, 0.0], [0.0, 1e200, 0.0]], f_tri, **base_tri
        )
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(
            v_tri, f_tri, **{**base_tri, "sleeve_centers_lps": [[1e200, 0.0, 0.0]]}
        )
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(
            v_tri, f_tri, **{**base_tri, "insertion_axis_lps": [1e200, 0.0, 0.0]}
        )
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(v_tri, [[0, 1, 10**400]], **base_tri)

    v_box, f_box = _closed_box_mesh(20.0, 8.0, 5.0)
    base_ret = dict(
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.2,
        max_undercut_area_fraction=0.3,
        max_bilateral_asymmetry=0.3,
    )
    for bad_scalar in (10**400, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(InsertionError):
            evaluate_insertion_retention_undercut_balance(
                v_box, f_box, **{**base_ret, "max_undercut_area_fraction": bad_scalar}
            )
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(v_box * 1e200, f_box, **base_ret)
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(
            v_box, f_box, **{**base_ret, "insertion_axis_lps": [1e200, 0.0, 0.0]}
        )
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(v_box, [[0, 1, 10**400]], **base_ret)


def test_21_tripod_loop_bound_caps_sleeves_and_rejects_infinite_generators() -> None:
    v, f = _equilateral_tripod()
    base = dict(
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=10.0,
        min_ap_spread_mm=5.0,
        min_active_contact_area_mm2=10.0,
    )
    # > 1024 sleeves fails closed
    too_many = np.tile(np.array([[15.0, 8.0, 0.0]]), (1025, 1))
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(v, f, sleeve_centers_lps=too_many, **base)

    # Infinite generator fails closed within bound (never hangs)
    inf_gen = ([15.0, 8.0, 0.0] for _ in itertools.count())
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(v, f, sleeve_centers_lps=inf_gen, **base)

    # Unordered set / string sleeve_ids rejected
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(
            v, f, sleeve_centers_lps=[[15.0, 8.0, 0.0]], sleeve_ids="S", **base
        )
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(
            v, f, sleeve_centers_lps=[[15.0, 8.0, 0.0]], sleeve_ids={"S1"}, **base
        )


# =============================================================================
# 5. PHI / Path / EvilStr / F06 Rejection with ZERO PHI Echo
# =============================================================================


@pytest.mark.parametrize(
    ("bad_id", "secret_tokens"),
    [
        ("PatientName: Nguyen Van A", ("Nguyen", "Van A")),
        ("PatientName=Nguyen^Van^A", ("Nguyen", "Van")),
        ("PatientID: PT-12345", ("PT-12345",)),
        ("Bệnh nhân: Trần Văn B", ("Trần", "Văn B")),
        ("Be\u0323\u0302nh nha\u0302n: Le Thi C", ("Le Thi C",)),
        ("Họ tên: Lê Thị C", ("Lê Thị",)),
        ("MRN: 88991", ("88991",)),
        ("BN: 44556", ("44556",)),
        ("Patient\u200bName: SecretPerson", ("SecretPerson",)),
        ("\uff30\uff41\uff54\uff49\uff45\uff4e\uff54\uff2e\uff41\uff4d\uff45\uff1aAlice", ("Alice",)),
        ("/Users/NguyenVanA/cbct.dcm", ("NguyenVanA", "cbct.dcm")),
        ("/var/patients/NguyenVanA/scan.stl", ("NguyenVanA", "scan.stl")),
        ("C:\\Patients\\NguyenVanA\\cbct.dcm", ("NguyenVanA", "cbct.dcm")),
        ("D:/Desktop/NguyenVanA/scan.nrrd", ("NguyenVanA", "scan.nrrd")),
        ("~/Desktop/NguyenVanA/cbct.dcm", ("NguyenVanA", "cbct.dcm")),
        ("\\\\clinic-nas\\patients\\NguyenVanA\\cbct.dcm", ("clinic-nas", "NguyenVanA")),
        ("file:///tmp/NguyenVanA/cbct.dcm", ("NguyenVanA", "cbct.dcm")),
        ("patients/NguyenVanA", ("NguyenVanA",)),
        ("benhnhan@clinic.vn", ("benhnhan", "clinic.vn")),
        ("0912345678", ("0912345678",)),
        ("+84 912 345 678", ("912", "678")),
        ("079091001234", ("079091001234",)),
        ("NaN", ("NaN",)),
        ("850 HU", ("850",)),
        ("Misch D2", ("Misch",)),
    ],
)
def test_22_sleeve_id_blocks_phi_paths_and_f06_with_zero_echo(
    bad_id: str, secret_tokens: Tuple[str, ...]
) -> None:
    v, f = _equilateral_tripod()
    with pytest.raises(HuggingError) as exc_info:
        evaluate_guide_seating_tripod_stability(
            v,
            f,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[15.0, 8.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=5.0,
            min_active_contact_area_mm2=10.0,
            sleeve_ids=(bad_id,),
        )
    msg = str(exc_info.value)
    for tok in secret_tokens:
        assert tok not in msg, f"PHI token echoed in error: {msg!r}"


def test_23_sleeve_id_rejects_all_evil_str_subclasses_with_zero_echo() -> None:
    v, f = _equilateral_tripod()
    evils = [
        _EvilStr("SLV-46", "PatientName: Nguyen Van A"),
        _EvilStr("0912345678", "SLV-46"),
        _NestedEvilStr("SLV-46", "SLV-46", "C:\\Patients\\Secret\\a.dcm"),
        _RaisingEvilStr("SLV-46"),
        _FlipFlopEvilStr("SLV-46", "benhnhan@clinic.vn"),
        _BenignStrSubclass("SLV-46"),
    ]
    for ev in evils:
        with pytest.raises(HuggingError) as exc_info:
            evaluate_guide_seating_tripod_stability(
                v,
                f,
                insertion_axis_lps=(0.0, 0.0, -1.0),
                sleeve_centers_lps=[[15.0, 8.0, 0.0]],
                min_support_margin_mm=1.0,
                min_support_polygon_area_mm2=10.0,
                min_ap_spread_mm=5.0,
                min_active_contact_area_mm2=10.0,
                sleeve_ids=(ev,),
            )
        msg = str(exc_info.value)
        assert "Nguyen" not in msg and "0912345678" not in msg and "Secret" not in msg


# =============================================================================
# 6. Tamper-Proof Diagnostics, Forged Dataclasses & CS-2 / ReviewGraph Immutability
# =============================================================================


def _valid_pass_tripod() -> GuideTripodStabilityReport:
    v, f = _equilateral_tripod(30.0)
    return evaluate_guide_seating_tripod_stability(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[15.0, 30.0 * math.sqrt(3.0) / 6.0, 5.0]],
        min_support_margin_mm=4.0,
        min_support_polygon_area_mm2=200.0,
        min_ap_spread_mm=20.0,
        min_active_contact_area_mm2=200.0,
        sleeve_ids=("SLV-46",),
    )


def _valid_fail_tripod() -> GuideTripodStabilityReport:
    v, f = _equilateral_tripod(30.0)
    return evaluate_guide_seating_tripod_stability(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[40.0, -5.0, 5.0]],
        min_support_margin_mm=2.0,
        min_support_polygon_area_mm2=200.0,
        min_ap_spread_mm=20.0,
        min_active_contact_area_mm2=200.0,
        sleeve_ids=("SLV-47",),
    )


def _valid_pass_retention() -> RetentionUndercutBalanceQC:
    v, f = _arch_wall_mesh(left_undercut_deg=15.0, right_undercut_deg=15.0)
    return evaluate_insertion_retention_undercut_balance(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.40,
        max_undercut_area_fraction=0.60,
        max_bilateral_asymmetry=0.20,
    )


def _valid_fail_retention() -> RetentionUndercutBalanceQC:
    v, f = _arch_wall_mesh(left_undercut_deg=20.0, right_undercut_deg=0.0)
    return evaluate_insertion_retention_undercut_balance(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.40,
        max_undercut_area_fraction=0.60,
        max_bilateral_asymmetry=0.20,
    )


def test_24_diagnostics_none_none_is_unknown_and_status_matrix_is_exact() -> None:
    d_empty = guide_seating_stability_diagnostics()
    assert d_empty["overall_status"] == "UNKNOWN"
    assert d_empty["status"] == "UNKNOWN"
    assert d_empty["passed"] is False
    assert d_empty["label"] == "ESTIMATED"
    assert d_empty["measurement_label"] == "ESTIMATED"
    assert d_empty["review_status"] == "draft_ai"
    assert d_empty["requires_doctor_confirmation"] is True
    assert d_empty["phi_free"] is True
    assert d_empty["evaluated_checks"] == []
    json.dumps(d_empty, allow_nan=False)

    t_pass, t_fail = _valid_pass_tripod(), _valid_fail_tripod()
    r_pass, r_fail = _valid_pass_retention(), _valid_fail_retention()

    cases = [
        (t_pass, None, "PASS", True),
        (t_fail, None, "FAIL", False),
        (None, r_pass, "PASS", True),
        (None, r_fail, "FAIL", False),
        (t_pass, r_pass, "PASS", True),
        (t_pass, r_fail, "FAIL", False),
        (t_fail, r_pass, "FAIL", False),
        (t_fail, r_fail, "FAIL", False),
    ]
    for tr, rq, exp_status, exp_passed in cases:
        diag = guide_seating_stability_diagnostics(tripod_report=tr, retention_qc=rq)
        assert diag["overall_status"] == exp_status
        assert diag["passed"] is exp_passed
        assert diag["label"] == "ESTIMATED"
        assert diag["review_status"] == "draft_ai"
        assert diag["requires_doctor_confirmation"] is True
        assert diag["phi_free"] is True
        _assert_all_plain_strings(diag)
        json.dumps(diag, allow_nan=False)


def test_25_diagnostics_rejects_forged_subclasses_and_extra_attrs() -> None:
    class _FakeTripod(GuideTripodStabilityReport):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    class _FakeRetention(RetentionUndercutBalanceQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    class _FakeSleeve(SleeveStabilityMarginItem):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    t_pass = _valid_pass_tripod()
    r_pass = _valid_pass_retention()

    fake_t = _FakeTripod(**t_pass.__dict__)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(tripod_report=fake_t)

    fake_r = _FakeRetention(**r_pass.__dict__)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(retention_qc=fake_r)

    fake_item = _FakeSleeve(**t_pass.sleeve_margins[0].__dict__)
    t_sub_child = _valid_pass_tripod()
    object.__setattr__(t_sub_child, "sleeve_margins", (fake_item,))
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(tripod_report=t_sub_child)

    # Extra attr & shadowed validate() on real dataclass instances
    t_shadow = _valid_fail_tripod()
    object.__setattr__(t_shadow, "status", "PASS")
    object.__setattr__(t_shadow, "passed", True)
    object.__setattr__(t_shadow, "validate", lambda: None)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(tripod_report=t_shadow)

    t_extra = _valid_pass_tripod()
    object.__setattr__(t_extra, "injected", True)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(tripod_report=t_extra)

    r_shadow = _valid_fail_retention()
    object.__setattr__(r_shadow, "status", "PASS")
    object.__setattr__(r_shadow, "passed", True)
    object.__setattr__(r_shadow, "validate", lambda: None)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(retention_qc=r_shadow)


def test_26_diagnostics_rejects_child_vs_aggregate_tampering_on_tripod() -> None:
    # Mutate child signed_margin_mm to cantilever -5.0 while keeping top-level PASS
    t1 = _valid_pass_tripod()
    object.__setattr__(t1.sleeve_margins[0], "signed_margin_mm", -5.0)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(tripod_report=t1)

    # Mutate child to consistent FAIL item while leaving top-level PASS
    t2 = _valid_pass_tripod()
    bad_child = SleeveStabilityMarginItem(
        sleeve_id="SLV-46",
        sleeve_center_lps=(15.0, 8.0, 5.0),
        signed_margin_mm=-5.0,
        min_support_margin_mm=4.0,
        is_inside_support_polygon=False,
        cantilever_risk=True,
        status="FAIL",
        passed=False,
    )
    object.__setattr__(t2, "sleeve_margins", (bad_child,))
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(tripod_report=t2)

    # Mutate child sleeve_id to EvilStr or PHI
    t3 = _valid_pass_tripod()
    object.__setattr__(t3.sleeve_margins[0], "sleeve_id", _EvilStr("SLV-46", "PatientName: Alice"))
    with pytest.raises(GuideWindowStepError) as exc_info:
        guide_seating_stability_diagnostics(tripod_report=t3)
    assert "Alice" not in str(exc_info.value)

    t4 = _valid_pass_tripod()
    object.__setattr__(t4.sleeve_margins[0], "sleeve_id", "C:\\Patients\\NguyenVanA\\cbct.dcm")
    with pytest.raises(GuideWindowStepError) as exc_info2:
        guide_seating_stability_diagnostics(tripod_report=t4)
    assert "NguyenVanA" not in str(exc_info2.value)


def test_27_diagnostics_rejects_tampered_governance_nan_bool_and_phi_reasons() -> None:
    for field_name, bad_val in (
        ("review_status", "approved"),
        ("requires_doctor_confirmation", False),
        ("measurement_label", "CLINICAL"),
        ("support_polygon_area_mm2", float("nan")),
        ("ap_spread_mm", float("inf")),
        ("min_sleeve_margin_mm", True),
        ("n_hull_vertices", True),
    ):
        rep = _valid_pass_tripod()
        object.__setattr__(rep, field_name, bad_val)
        with pytest.raises(GuideWindowStepError):
            guide_seating_stability_diagnostics(tripod_report=rep)

    # Inject PHI path into failure_reasons of a real FAIL report -> rejected with 0 echo
    rep_fail = _valid_fail_tripod()
    object.__setattr__(rep_fail, "failure_reasons", ("C:\\Patients\\NguyenVanA\\cbct.dcm",))
    with pytest.raises(GuideWindowStepError) as exc_info:
        guide_seating_stability_diagnostics(tripod_report=rep_fail)
    assert "NguyenVanA" not in str(exc_info.value)

    for field_name, bad_val in (
        ("review_status", "approved"),
        ("requires_doctor_confirmation", False),
        ("measurement_label", "VERIFIED"),
        ("undercut_area_fraction", float("nan")),
        ("bilateral_asymmetry", float("inf")),
        ("bilateral_asymmetry", 0.0),
        ("left_undercut_area_mm2", 999.0),
        ("passed", "yes"),
    ):
        qc = _valid_fail_retention() if field_name == "bilateral_asymmetry" and bad_val == 0.0 else _valid_pass_retention()
        object.__setattr__(qc, field_name, bad_val)
        with pytest.raises(GuideWindowStepError):
            guide_seating_stability_diagnostics(retention_qc=qc)

    qc_fail = _valid_fail_retention()
    object.__setattr__(qc_fail, "failure_reasons", ("PatientName: Tran Van B",))
    with pytest.raises(GuideWindowStepError) as exc_info2:
        guide_seating_stability_diagnostics(retention_qc=qc_fail)
    assert "Tran Van B" not in str(exc_info2.value)


def test_28_diagnostics_rejects_wrong_types_and_dict_spoofing() -> None:
    for bogus in ({}, [], "PASS", True, False, 123, object()):
        with pytest.raises(GuideWindowStepError):
            guide_seating_stability_diagnostics(tripod_report=bogus)  # type: ignore[arg-type]
        with pytest.raises(GuideWindowStepError):
            guide_seating_stability_diagnostics(retention_qc=bogus)  # type: ignore[arg-type]


def test_29_cs2_export_lock_and_review_graph_100_percent_immutable() -> None:
    step = GuideWindowStep()
    assert step.review_status == "draft"
    with pytest.raises(GuideWindowStepError):
        step.mark_approved("Dr. Test")

    session = _make_unapproved_real_session("mandible")
    before = _graph_snapshot(session.gate)
    with pytest.raises(WorkflowGateError):
        chairside_export.require_export(session, "Dr. Test")

    diag = guide_seating_stability_diagnostics(
        tripod_report=_valid_pass_tripod(), retention_qc=_valid_pass_retention()
    )
    assert diag["overall_status"] == "PASS"
    assert diag["review_status"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True

    # ReviewGraph & CS-2 remain 100% untouched
    assert _graph_snapshot(session.gate) == before
    with pytest.raises(WorkflowGateError):
        chairside_export.require_export(session, "Dr. Test")


def test_30_tripod_and_retention_accept_valid_userlist_and_deque_numeric_inputs() -> None:
    v, f = _equilateral_tripod(30.0)
    rep = evaluate_guide_seating_tripod_stability(
        UserList([deque(row.tolist()) for row in v]),
        UserList([deque(row.tolist()) for row in f]),
        insertion_axis_lps=deque([0.0, 0.0, -1.0]),
        sleeve_centers_lps=UserList([deque([15.0, 30.0 * math.sqrt(3.0) / 6.0, 2.0])]),
        min_support_margin_mm=4.0,
        min_support_polygon_area_mm2=200.0,
        min_ap_spread_mm=20.0,
        min_active_contact_area_mm2=200.0,
        sleeve_ids=deque(["SLV-1"]),
    )
    assert rep.status == "PASS"

    vb, fb = _closed_box_mesh(20.0, 8.0, 5.0)
    qc = evaluate_insertion_retention_undercut_balance(
        UserList([deque(row.tolist()) for row in vb]),
        UserList([deque(row.tolist()) for row in fb]),
        insertion_axis_lps=UserList([0.0, 0.0, -1.0]),
        min_retention_area_fraction=0.8,
        max_undercut_area_fraction=0.1,
        max_bilateral_asymmetry=0.1,
    )
    assert qc.status == "PASS"


# =============================================================================
# 7. Real Cases (real_lower & real_upper) End-to-End & SE(3) 1000 mm Smoke
# =============================================================================


@pytest.mark.parametrize(
    ("case_key", "insertion_axis"),
    [
        ("real_lower", (0.0, 0.0, -1.0)),
        ("real_upper", (0.0, 0.0, 1.0)),
    ],
)
def test_31_real_lower_and_real_upper_tripod_retention_and_diagnostics_se3(
    case_key: str, insertion_axis: Tuple[float, float, float]
) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    bundle = load_real_bundle(bundle_root / case_key)
    assert bundle.case_key == case_key
    assert bundle.meshes, f"{case_key}: expected at least one IOS mesh"

    # Pick the largest real IOS mesh in the bundle
    ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    faces = np.asarray(ios_mesh.faces, dtype=np.int64)
    assert len(verts) >= 100 and len(faces) >= 100

    centroid = verts.mean(axis=0)
    bbox_max = verts.max(axis=0)
    cantilever_pt = bbox_max + np.array([25.0, 25.0, 0.0], dtype=np.float64)

    rep_in = evaluate_guide_seating_tripod_stability(
        verts,
        faces,
        insertion_axis_lps=insertion_axis,
        sleeve_centers_lps=[centroid],
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=100.0,
        min_ap_spread_mm=10.0,
        min_active_contact_area_mm2=100.0,
        sleeve_ids=(f"{case_key.upper()}-CENTER",),
    )
    assert rep_in.min_sleeve_margin_mm > 1.0
    assert rep_in.n_cantilever_sleeves == 0
    assert rep_in.status == "PASS"

    rep_out = evaluate_guide_seating_tripod_stability(
        verts,
        faces,
        insertion_axis_lps=insertion_axis,
        sleeve_centers_lps=[cantilever_pt],
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=100.0,
        min_ap_spread_mm=10.0,
        min_active_contact_area_mm2=100.0,
        sleeve_ids=(f"{case_key.upper()}-CANT",),
    )
    assert rep_out.min_sleeve_margin_mm < 0.0
    assert rep_out.n_cantilever_sleeves == 1
    assert rep_out.status == "FAIL"

    qc = evaluate_insertion_retention_undercut_balance(
        verts,
        faces,
        insertion_axis_lps=insertion_axis,
        min_retention_area_fraction=0.05,
        max_undercut_area_fraction=0.95,
        max_bilateral_asymmetry=0.95,
    )
    assert qc.axial_wall_area_mm2 > 0.0
    assert 0.0 <= qc.undercut_area_fraction <= 1.0
    assert 0.0 <= qc.retention_area_fraction <= 1.0
    assert 0.0 <= qc.bilateral_asymmetry <= 1.0

    # SE(3) 1000 mm invariance on the REAL IOS mesh
    rot, t = _se3_transform(902 if case_key == "real_lower" else 903, t_norm=1000.0)
    v_se3 = verts @ rot.T + t
    d_se3 = rot @ np.asarray(insertion_axis, dtype=np.float64)
    c_se3 = rot @ centroid + t

    rep_se3 = evaluate_guide_seating_tripod_stability(
        v_se3,
        faces,
        insertion_axis_lps=d_se3,
        sleeve_centers_lps=[c_se3],
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=100.0,
        min_ap_spread_mm=10.0,
        min_active_contact_area_mm2=100.0,
        sleeve_ids=(f"{case_key.upper()}-CENTER",),
    )
    assert rep_se3.support_polygon_area_mm2 == pytest.approx(rep_in.support_polygon_area_mm2, rel=1e-9, abs=1e-6)
    assert rep_se3.ap_spread_mm == pytest.approx(rep_in.ap_spread_mm, rel=1e-9, abs=1e-6)
    assert rep_se3.cross_arch_spread_mm == pytest.approx(rep_in.cross_arch_spread_mm, rel=1e-9, abs=1e-6)
    assert rep_se3.min_sleeve_margin_mm == pytest.approx(rep_in.min_sleeve_margin_mm, rel=1e-9, abs=1e-6)

    qc_se3 = evaluate_insertion_retention_undercut_balance(
        v_se3,
        faces,
        insertion_axis_lps=d_se3,
        min_retention_area_fraction=0.05,
        max_undercut_area_fraction=0.95,
        max_bilateral_asymmetry=0.95,
    )
    assert qc_se3.undercut_area_fraction == pytest.approx(qc.undercut_area_fraction, abs=1e-8)
    assert qc_se3.retention_area_fraction == pytest.approx(qc.retention_area_fraction, abs=1e-8)
    assert qc_se3.bilateral_asymmetry == pytest.approx(qc.bilateral_asymmetry, abs=1e-8)

    diag_ok = guide_seating_stability_diagnostics(tripod_report=rep_in, retention_qc=qc)
    diag_fail = guide_seating_stability_diagnostics(tripod_report=rep_out, retention_qc=qc)
    assert diag_ok["phi_free"] is True and diag_ok["requires_doctor_confirmation"] is True
    assert diag_fail["overall_status"] == "FAIL"
    _assert_all_plain_strings(diag_ok)
    _assert_all_plain_strings(diag_fail)
    json.dumps(diag_ok, allow_nan=False)
    json.dumps(diag_fail, allow_nan=False)


# =============================================================================
# 8. Extra Adversarial & Edge-Case Coverage
# =============================================================================


def test_32_direct_dataclass_validation_rejects_inconsistent_and_duplicate_ids() -> None:
    v, f = _equilateral_tripod(30.0)
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(
            v,
            f,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[15.0, 8.0, 0.0], [14.0, 9.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=100.0,
            min_ap_spread_mm=10.0,
            min_active_contact_area_mm2=100.0,
            sleeve_ids=("DUP", "DUP"),
        )

    # Inconsistent SleeveStabilityMarginItem direct construction fails closed
    with pytest.raises(HuggingError):
        SleeveStabilityMarginItem(
            sleeve_id="SLV-1",
            sleeve_center_lps=(0.0, 0.0, 0.0),
            signed_margin_mm=-3.0,
            min_support_margin_mm=1.0,
            is_inside_support_polygon=True,  # forged!
            cantilever_risk=False,           # forged!
            status="PASS",                   # forged!
            passed=True,                     # forged!
        )


def test_33_overhanging_cube_with_unilateral_undercut_caught_with_se3_invariance() -> None:
    # Square footprint [-10, 10] x [-10, 10], height 10: ONLY +X wall overhangs outward at top by +shift
    # (creating a 20-deg unilateral undercut on +X while keeping PCA major axis along X).
    shift = 10.0 * math.tan(math.radians(20.0))
    v = np.array(
        [
            [-10.0, -10.0, 0.0],
            [10.0, -10.0, 0.0],
            [10.0, 10.0, 0.0],
            [-10.0, 10.0, 0.0],
            [-10.0, -10.0, 10.0],
            [10.0 + shift, -10.0, 10.0],
            [10.0 + shift, 10.0, 10.0],
            [-10.0, 10.0, 10.0],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom
            [4, 5, 6], [4, 6, 7],  # top
            [0, 1, 5], [0, 5, 4],  # -y vertical
            [2, 3, 7], [2, 7, 6],  # +y vertical
            [0, 4, 7], [0, 7, 3],  # -x vertical
            [1, 2, 6], [1, 6, 5],  # +x undercut
        ],
        dtype=np.int64,
    )
    axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    kw = dict(min_retention_area_fraction=0.50, max_undercut_area_fraction=0.40, max_bilateral_asymmetry=0.30)
    ref = evaluate_insertion_retention_undercut_balance(v, f, insertion_axis_lps=axis, **kw)
    assert ref.undercut_bilateral_asymmetry == pytest.approx(1.0, abs=1e-12)
    assert ref.bilateral_symmetry_passed is False
    assert ref.status == "FAIL"
    for seed in range(5):
        rot, t = _se3_transform(700 + seed, t_norm=1000.0)
        got = evaluate_insertion_retention_undercut_balance(v @ rot.T + t, f, insertion_axis_lps=rot @ axis, **kw)
        assert got.undercut_bilateral_asymmetry == pytest.approx(ref.undercut_bilateral_asymmetry, abs=1e-10)
        assert got.status == "FAIL"


def test_34_non_unit_insertion_axis_scaling_invariance_and_zero_axis_rejected() -> None:
    v, f = _equilateral_tripod(30.0)
    sleeves = [[15.0, 30.0 * math.sqrt(3.0) / 6.0, 4.0]]
    kw = dict(
        sleeve_centers_lps=sleeves,
        min_support_margin_mm=4.0,
        min_support_polygon_area_mm2=200.0,
        min_ap_spread_mm=20.0,
        min_active_contact_area_mm2=200.0,
    )
    r1 = evaluate_guide_seating_tripod_stability(v, f, insertion_axis_lps=(0.0, 0.0, -1.0), **kw)
    r2 = evaluate_guide_seating_tripod_stability(v, f, insertion_axis_lps=(0.0, 0.0, -7.5), **kw)
    assert r1.min_sleeve_margin_mm == pytest.approx(r2.min_sleeve_margin_mm, abs=1e-12)
    assert r1.support_polygon_area_mm2 == pytest.approx(r2.support_polygon_area_mm2, abs=1e-12)
    with pytest.raises(HuggingError):
        evaluate_guide_seating_tripod_stability(v, f, insertion_axis_lps=(0.0, 0.0, 0.0), **kw)

    vb, fb = _closed_box_mesh(20.0, 8.0, 5.0)
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(
            vb,
            fb,
            insertion_axis_lps=(0.0, 0.0, 0.0),
            min_retention_area_fraction=0.5,
            max_undercut_area_fraction=0.3,
            max_bilateral_asymmetry=0.3,
        )


def test_35_tripod_ignores_degenerate_zero_area_faces_and_unreferenced_outlier_vertices() -> None:
    # Real triangle [0,1,2] + an unreferenced outlier vertex at (1000,1000,0) + a degenerate sliver [0,1,3] on edge 0-1
    v = np.array(
        [
            [0.0, 0.0, 0.0],
            [30.0, 0.0, 0.0],
            [15.0, 30.0 * math.sqrt(3.0) / 2.0, 0.0],
            [15.0, 0.0, 0.0],         # collinear midpoint on edge 0-1 -> degenerate triangle [0,1,3]
            [1000.0, 1000.0, 0.0],    # unreferenced outlier vertex MUST NOT expand support hull!
        ],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    rep = evaluate_guide_seating_tripod_stability(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[15.0, 30.0 * math.sqrt(3.0) / 6.0, 2.0]],
        min_support_margin_mm=5.0,
        min_support_polygon_area_mm2=200.0,
        min_ap_spread_mm=20.0,
        min_active_contact_area_mm2=200.0,
    )
    assert rep.n_active_contact_faces == 1
    assert rep.n_active_contact_vertices == 3
    assert rep.n_hull_vertices == 3
    assert rep.support_polygon_area_mm2 == pytest.approx((math.sqrt(3.0) / 4.0) * 900.0, rel=1e-12)
    assert rep.min_sleeve_margin_mm == pytest.approx(30.0 / (2.0 * math.sqrt(3.0)), rel=1e-12)


# =============================================================================
# 9. AUDIT-V292 R2 Regression Tests (P1-1..P1-4, P2-1..P2-3, P3-1..P3-3)
# =============================================================================


def _regular_prism_walls(
    n_sides: int,
    *,
    radius: float = 12.0,
    height: float = 10.0,
    undercut_sides: Tuple[int, ...] = (),
    undercut_deg: float = 15.0,
    single_tri_per_side: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Regular n-sided open prism around Z (insertion d=(0,0,-1))."""
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    shift = height * math.tan(math.radians(undercut_deg))
    for k in range(n_sides):
        a0 = 2.0 * math.pi * k / n_sides
        a1 = 2.0 * math.pi * ((k + 1) % n_sides) / n_sides
        mid_a = 0.5 * (a0 + a1) if (k + 1) < n_sides else 0.5 * (a0 + 2.0 * math.pi)
        out_hint = np.array([math.cos(mid_a), math.sin(mid_a), 0.0], dtype=np.float64)
        r_top = radius + (shift if k in undercut_sides else 0.0)
        p0 = [radius * math.cos(a0), radius * math.sin(a0), 0.0]
        p1 = [radius * math.cos(a1), radius * math.sin(a1), 0.0]
        p2 = [r_top * math.cos(a1), r_top * math.sin(a1), height]
        p3 = [r_top * math.cos(a0), r_top * math.sin(a0), height]
        base = len(verts)
        if single_tri_per_side:
            p_top_mid = [0.5 * (p2[0] + p3[0]), 0.5 * (p2[1] + p3[1]), height]
            verts.extend([p0, p1, p_top_mid])
            n_vec = np.cross(np.asarray(p1) - np.asarray(p0), np.asarray(p_top_mid) - np.asarray(p0))
            if float(np.dot(n_vec, out_hint)) >= 0.0:
                faces.append([base, base + 1, base + 2])
            else:
                faces.append([base, base + 2, base + 1])
        else:
            verts.extend([p0, p1, p2, p3])
            n_vec = np.cross(np.asarray(p1) - np.asarray(p0), np.asarray(p2) - np.asarray(p0))
            if float(np.dot(n_vec, out_hint)) >= 0.0:
                faces.append([base, base + 1, base + 2])
                faces.append([base, base + 2, base + 3])
            else:
                faces.append([base, base + 2, base + 1])
                faces.append([base, base + 3, base + 2])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_36_r2_p1_1_convex_hull_near_duplicate_seam_corner_and_box_axis_noise() -> None:
    # Repro (a): 40x20 mm rect with one 1e-13 mm seam corner must NOT drop the corner!
    v_seam = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, -20.0, 0.0],
            [1e-13, 1e-14, 0.0],
            [40.0, 0.0, 0.0],
            [40.0, -20.0, 0.0],
        ],
        dtype=np.float64,
    )
    f_seam = np.array([[0, 1, 4], [2, 4, 3], [0, 4, 3]], dtype=np.int64)
    rep_a = evaluate_guide_seating_tripod_stability(
        v_seam,
        f_seam,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[5.0, -5.0, 0.0]],
        min_support_margin_mm=2.0,
        min_support_polygon_area_mm2=700.0,
        min_ap_spread_mm=18.0,
        min_active_contact_area_mm2=700.0,
    )
    assert rep_a.n_hull_vertices == 4
    assert rep_a.support_polygon_area_mm2 == pytest.approx(800.0, abs=1e-9)
    assert rep_a.min_sleeve_margin_mm == pytest.approx(5.0, abs=1e-9)
    assert rep_a.status == "PASS" and rep_a.passed is True

    # Repro (b): Clean watertight 40x20x10 mm box under +/-5e-14 rad axis noise must NOT erase corners!
    v_box, f_box = _closed_box_mesh(hx=20.0, hy=10.0, hz=5.0)
    for sx in (-5e-14, 5e-14):
        for sy in (-5e-14, 5e-14):
            rep_b = evaluate_guide_seating_tripod_stability(
                v_box,
                f_box,
                insertion_axis_lps=(sx, sy, -1.0),
                sleeve_centers_lps=[[5.0, -5.0, 0.0]],
                min_support_margin_mm=2.0,
                min_support_polygon_area_mm2=700.0,
                min_ap_spread_mm=18.0,
                min_active_contact_area_mm2=700.0,
            )
            assert rep_b.n_hull_vertices == 4
            assert rep_b.support_polygon_area_mm2 == pytest.approx(800.0, abs=1e-9)
            assert rep_b.min_sleeve_margin_mm == pytest.approx(5.0, abs=1e-9)
            assert rep_b.status == "PASS"


@pytest.mark.parametrize(
    ("label", "mesh_kwargs"),
    [
        ("pentagon_1tri", dict(n_sides=5, single_tri_per_side=True)),
        ("pentagon_2tri", dict(n_sides=5, single_tri_per_side=False)),
        ("triangle_1tri", dict(n_sides=3, single_tri_per_side=True)),
        ("triangle_2tri", dict(n_sides=3, single_tri_per_side=False)),
        ("cyl12_3undercut_1tri", dict(n_sides=12, undercut_sides=(0, 4, 8), undercut_deg=15.0, single_tri_per_side=True)),
        ("cyl12_3undercut_2tri", dict(n_sides=12, undercut_sides=(0, 4, 8), undercut_deg=15.0, single_tri_per_side=False)),
        ("cyl64_uniform", dict(n_sides=64, single_tri_per_side=True)),
    ],
)
def test_37_r2_p1_2_isotropic_prisms_and_undercut_cylinder_so3_invariant(
    label: str, mesh_kwargs: dict
) -> None:
    v, f = _regular_prism_walls(**mesh_kwargs)
    axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    kw = dict(min_retention_area_fraction=0.50, max_undercut_area_fraction=0.50, max_bilateral_asymmetry=0.10)
    ref = evaluate_insertion_retention_undercut_balance(v, f, insertion_axis_lps=axis, **kw)
    if label == "cyl64_uniform":
        assert ref.bilateral_asymmetry == pytest.approx(0.0, abs=1e-12)
        assert ref.status == "PASS"

    # Explicit Z-rotation angles from AUDIT-V292 + 6 random 3D SO(3) rotations at ||t|| = 1000 mm
    for deg in (0.0, 15.0, 18.0, 30.0, 36.0, 54.0, 60.0, 75.0, 90.0):
        rot = Rotation.from_euler("z", deg, degrees=True).as_matrix()
        got = evaluate_insertion_retention_undercut_balance(v @ rot.T, f, insertion_axis_lps=rot @ axis, **kw)
        assert got.status == ref.status
        assert got.bilateral_asymmetry == pytest.approx(ref.bilateral_asymmetry, abs=1e-12)
        assert got.undercut_bilateral_asymmetry == pytest.approx(ref.undercut_bilateral_asymmetry, abs=1e-12)
        assert got.retention_bilateral_asymmetry == pytest.approx(ref.retention_bilateral_asymmetry, abs=1e-12)

    for seed in range(6):
        rot, t = _se3_transform(820 + seed, t_norm=1000.0)
        got = evaluate_insertion_retention_undercut_balance(
            v @ rot.T + t, f, insertion_axis_lps=rot @ axis, **kw
        )
        assert got.status == ref.status
        assert got.bilateral_asymmetry == pytest.approx(ref.bilateral_asymmetry, abs=1e-11)


def test_38_r2_p1_3_inverted_closed_manifold_rejected_while_open_shells_allowed() -> None:
    # Closed 12-face 10-deg overhanging box (all 4 axial walls undercut outward -> und=1.0, ret=0.0, FAIL)
    shift = 10.0 * math.tan(math.radians(10.0))
    v = np.array(
        [
            [-10.0, -8.0, 0.0],
            [10.0, -8.0, 0.0],
            [10.0, 8.0, 0.0],
            [-10.0, 8.0, 0.0],
            [-10.0 - shift, -8.0 - shift, 10.0],
            [10.0 + shift, -8.0 - shift, 10.0],
            [10.0 + shift, 8.0 + shift, 10.0],
            [-10.0 - shift, 8.0 + shift, 10.0],
        ],
        dtype=np.float64,
    )
    f_out = np.array(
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
    kw = dict(
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.50,
        max_undercut_area_fraction=0.20,
        max_bilateral_asymmetry=0.20,
    )
    qc_out = evaluate_insertion_retention_undercut_balance(v, f_out, **kw)
    assert qc_out.undercut_area_fraction == pytest.approx(1.0, abs=1e-12)
    assert qc_out.retention_area_fraction == pytest.approx(0.0, abs=1e-12)
    assert qc_out.status == "FAIL"

    # Inverted closed manifold MUST raise InsertionError (NEVER flip to 100% retention PASS!)
    f_inv = f_out[:, [0, 2, 1]]
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(v, f_inv, **kw)

    # Inverted closed manifold + appended degenerate face MUST STILL fail closed!
    f_inv_degen = np.vstack([f_inv, [[0, 0, 1]]])
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(v, f_inv_degen, **kw)

    # Open shell (boundary edges with count == 1) continues to work normally
    v_open, f_open = _arch_wall_mesh(left_undercut_deg=15.0, right_undercut_deg=15.0)
    qc_open = evaluate_insertion_retention_undercut_balance(
        v_open,
        f_open,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.40,
        max_undercut_area_fraction=0.60,
        max_bilateral_asymmetry=0.20,
    )
    assert qc_open.status == "PASS"


@pytest.mark.parametrize(
    ("phi_payload", "secret_tokens"),
    [
        ("SLV-PatientName:NguyenVanA", ("NguyenVanA",)),
        ("SLV_PatientName=NguyenVanA", ("NguyenVanA",)),
        ("SLV.PatientID:PT-12345", ("PT-12345",)),
        ("SLV:PatientName=NguyenVanA", ("NguyenVanA",)),
        ("{PatientName:NguyenVanA}", ("NguyenVanA",)),
        ("SLV-MRN:88991", ("88991",)),
        ("SLV_BN:TranVanB", ("TranVanB",)),
        ("DOB: 1985-04-12", ("1985-04-12",)),
        ("Ngày sinh: 1985-04-12", ("1985-04-12",)),
        ("SLV-Bệnh_nhân:LeThiC", ("LeThiC",)),
        ("SLV_Họ_tên=PhamVanD", ("PhamVanD",)),
    ],
)
def test_39_r2_p1_4_and_p3_3_phi_prefix_dob_ngay_sinh_and_vietnamese_colon(
    phi_payload: str, secret_tokens: Tuple[str, ...]
) -> None:
    v, f = _equilateral_tripod()
    with pytest.raises(HuggingError) as exc1:
        evaluate_guide_seating_tripod_stability(
            v,
            f,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[15.0, 8.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=5.0,
            min_active_contact_area_mm2=10.0,
            sleeve_ids=(phi_payload,),
        )
    for tok in secret_tokens:
        assert tok not in str(exc1.value)

    # Tampered sleeve_id & failure_reasons into diagnostics -> rejected with 0 echo
    rep_fail = _valid_fail_tripod()
    object.__setattr__(rep_fail, "failure_reasons", (phi_payload,))
    with pytest.raises(GuideWindowStepError) as exc2:
        guide_seating_stability_diagnostics(tripod_report=rep_fail)
    for tok in secret_tokens:
        assert tok not in str(exc2.value)

    qc_fail = _valid_fail_retention()
    object.__setattr__(qc_fail, "failure_reasons", (phi_payload,))
    with pytest.raises(InsertionError) as exc3:
        RetentionUndercutBalanceQC.validate(qc_fail)
    for tok in secret_tokens:
        assert tok not in str(exc3.value)
    with pytest.raises(GuideWindowStepError) as exc4:
        guide_seating_stability_diagnostics(retention_qc=qc_fail)
    for tok in secret_tokens:
        assert tok not in str(exc4.value)


def test_40_r2_p3_3_vietnamese_diacritic_colon_not_false_positive_drive_letter() -> None:
    # P3-3 / V2-102: Vietnamese diacritic+letter+colon ("vùng bên:1", "nguyên nhân:1") must NOT trigger
    # drive-letter path filter on sleeve_id, while forged non-allowlisted free-text failure_reasons fail closed.
    v, f = _equilateral_tripod()
    for clean_vn_id in ("vùng bên:1", "nguyên nhân:1"):
        rep = evaluate_guide_seating_tripod_stability(
            v,
            f,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[15.0, 8.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=5.0,
            min_active_contact_area_mm2=10.0,
            sleeve_ids=(clean_vn_id,),
        )
        diag = guide_seating_stability_diagnostics(tripod_report=rep)
        assert diag["overall_status"] == "PASS"

    qc_fail = _valid_fail_retention()
    forged_reason = "Ghi chú hai bên: mất cân đối."
    object.__setattr__(qc_fail, "failure_reasons", (forged_reason,))
    with pytest.raises(InsertionError) as exc_ins:
        RetentionUndercutBalanceQC.validate(qc_fail)
    assert forged_reason not in str(exc_ins.value)
    with pytest.raises(GuideWindowStepError) as exc_diag:
        guide_seating_stability_diagnostics(retention_qc=qc_fail)
    assert forged_reason not in str(exc_diag.value)


def test_41_r2_p2_1_p2_2_p2_3_and_p3_1_p3_2_overflow_float_max_and_count_checks() -> None:
    # P2-1: Forged (1e200, 0.0, 0.0) axis -> domain error (NEVER raw OverflowError)
    rep = _valid_pass_tripod()
    object.__setattr__(rep, "insertion_axis_lps", (1e200, 0.0, 0.0))
    with pytest.raises(HuggingError):
        GuideTripodStabilityReport.validate(rep)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(tripod_report=rep)

    qc = _valid_pass_retention()
    object.__setattr__(qc, "insertion_axis_lps", (1e200, 0.0, 0.0))
    with pytest.raises(InsertionError):
        RetentionUndercutBalanceQC.validate(qc)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(retention_qc=qc)

    # P2-2: Huge finite coordinates that overflow w_area*pu*pv and w_area*(s**3) -> InsertionError (NEVER ValueError)
    for dx, dy, edge in ((1e130, 1e84, 1e70), (1e95, 1e40, 1e50)):
        v_big = np.array(
            [
                [-dx, -dy, 0.0], [-dx + edge, -dy, 0.0], [-dx + edge, -dy, edge], [-dx, -dy, edge],
                [dx, dy, 0.0], [dx + edge, dy, 0.0], [dx + edge, dy, edge], [dx, dy, edge],
            ],
            dtype=np.float64,
        )
        f_big = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
        with pytest.raises(InsertionError):
            evaluate_insertion_retention_undercut_balance(
                v_big,
                f_big,
                insertion_axis_lps=(0.0, 0.0, -1.0),
                min_retention_area_fraction=0.1,
                max_undercut_area_fraction=0.5,
                max_bilateral_asymmetry=0.5,
            )

    # P2-3: sys.float_info.max overflow attempting und_frac + ret_frac = 1.1125 > 1.0 -> rejected
    fmax = sys.float_info.max
    big = 1e308
    with pytest.raises(InsertionError):
        RetentionUndercutBalanceQC(
            insertion_axis_lps=(0.0, 0.0, -1.0),
            major_arch_axis_lps=(1.0, 0.0, 0.0),
            n_total_faces=4,
            n_axial_wall_faces=4,
            n_undercut_wall_faces=2,
            n_retention_wall_faces=2,
            axial_wall_area_mm2=fmax,
            undercut_area_mm2=big,
            retention_area_mm2=big,
            undercut_area_fraction=big / fmax,
            retention_area_fraction=big / fmax,
            left_undercut_area_mm2=0.5 * big,
            right_undercut_area_mm2=0.5 * big,
            left_retention_area_mm2=0.5 * big,
            right_retention_area_mm2=0.5 * big,
            undercut_bilateral_asymmetry=0.0,
            retention_bilateral_asymmetry=0.0,
            bilateral_asymmetry=0.0,
            min_retention_area_fraction=0.1,
            max_undercut_area_fraction=0.9,
            max_bilateral_asymmetry=0.5,
            axial_wall_max_draft_deg=60.0,
            retention_max_draft_deg=15.0,
            retention_passed=True,
            undercut_passed=True,
            bilateral_symmetry_passed=True,
            status="PASS",
            passed=True,
            failure_reasons=(),
        )

    # P3-2: Contradictory face counts vs areas (0 faces with >0 area, or >0 faces with 0 area)
    qc_base = _valid_pass_retention()
    qc_zero_u = _valid_pass_retention()
    object.__setattr__(qc_zero_u, "n_undercut_wall_faces", 0)
    with pytest.raises(InsertionError):
        RetentionUndercutBalanceQC.validate(qc_zero_u)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(retention_qc=qc_zero_u)

    qc_zero_r = _valid_pass_retention()
    object.__setattr__(qc_zero_r, "n_retention_wall_faces", 0)
    with pytest.raises(InsertionError):
        RetentionUndercutBalanceQC.validate(qc_zero_r)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(retention_qc=qc_zero_r)

    # Positive count with 0.0 area
    v_box, f_box = _closed_box_mesh(20.0, 8.0, 5.0)
    qc_pure_ret = evaluate_insertion_retention_undercut_balance(
        v_box,
        f_box,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.8,
        max_undercut_area_fraction=0.1,
        max_bilateral_asymmetry=0.1,
    )
    assert qc_pure_ret.n_undercut_wall_faces == 0 and qc_pure_ret.undercut_area_mm2 == 0.0
    object.__setattr__(qc_pure_ret, "n_undercut_wall_faces", 2)
    with pytest.raises(InsertionError):
        RetentionUndercutBalanceQC.validate(qc_pure_ret)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(retention_qc=qc_pure_ret)
    assert qc_base.status == "PASS"


# =============================================================================
# 10. AUDIT-V292R R3 Regression Tests (P1-1R, P2-1R, P2-2R, P3-1R, P3-2R)
# =============================================================================


@pytest.mark.parametrize(
    ("phi_payload", "secret_tokens"),
    [
        ('{"PatientName": "NguyenVanA"}', ("NguyenVanA",)),
        ('"PatientName:NguyenVanA"', ("NguyenVanA",)),
        ("'PatientName:NguyenVanA'", ("NguyenVanA",)),
        ("<PatientName:NguyenVanA>", ("NguyenVanA",)),
        ('"DOB: 1985-04-12"', ("1985-04-12",)),
        ("SLV#DOB:1985-04-12", ("1985-04-12",)),
        ("SLV#PatientName:NguyenVanA", ("NguyenVanA",)),
        ("SLV+PatientName:NguyenVanA", ("NguyenVanA",)),
        ("SLV=PatientName:NguyenVanA", ("NguyenVanA",)),
        ("SLV&PatientName=NguyenVanA", ("NguyenVanA",)),
        ("SLV?MRN=88991", ("88991",)),
    ],
)
def test_42_r3_p1_1r_blocks_all_11_quoted_and_punctuation_phi_payloads_zero_echo(
    phi_payload: str, secret_tokens: Tuple[str, ...]
) -> None:
    v, f = _equilateral_tripod()
    with pytest.raises(HuggingError) as exc1:
        evaluate_guide_seating_tripod_stability(
            v,
            f,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[15.0, 8.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=5.0,
            min_active_contact_area_mm2=10.0,
            sleeve_ids=(phi_payload,),
        )
    for tok in secret_tokens:
        assert tok not in str(exc1.value)

    rep_fail = _valid_fail_tripod()
    object.__setattr__(rep_fail, "failure_reasons", (phi_payload,))
    with pytest.raises(GuideWindowStepError) as exc2:
        guide_seating_stability_diagnostics(tripod_report=rep_fail)
    for tok in secret_tokens:
        assert tok not in str(exc2.value)

    qc_fail = _valid_fail_retention()
    object.__setattr__(qc_fail, "failure_reasons", (phi_payload,))
    with pytest.raises(InsertionError) as exc3:
        RetentionUndercutBalanceQC.validate(qc_fail)
    for tok in secret_tokens:
        assert tok not in str(exc3.value)
    with pytest.raises(GuideWindowStepError) as exc4:
        guide_seating_stability_diagnostics(retention_qc=qc_fail)
    for tok in secret_tokens:
        assert tok not in str(exc4.value)


def test_43_r3_p2_1r_guards_scalar_max_r_cubed_overflow_cleanly() -> None:
    # Exact AUDIT-V292R 4-wall symmetric mesh: 2 walls at x=+-1e60 (edge=1e50) & 2 walls at y=+-7e102 (edge=1.0)
    # where s==0 on the y-walls keeps m3_terms finite while max_r=7e102 would overflow Python scalar max_r**3.
    verts: List[List[float]] = []
    faces: List[List[int]] = []

    def _add_wall(x0: float, y0: float, dx: float, dy: float, h: float) -> None:
        b = len(verts)
        hz = 0.5 * h
        verts.extend([
            [x0, y0, -hz],
            [x0 + dx, y0 + dy, -hz],
            [x0 + dx, y0 + dy, hz],
            [x0, y0, hz],
        ])
        faces.append([b, b + 1, b + 2])
        faces.append([b, b + 2, b + 3])

    _add_wall(-1e60, -0.5e50, 0.0, 1e50, 1e50)
    _add_wall(1e60, -0.5e50, 0.0, 1e50, 1e50)
    _add_wall(-0.5, -7e102, 1.0, 0.0, 1.0)
    _add_wall(-0.5, 7e102, 1.0, 0.0, 1.0)

    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(
            np.asarray(verts, dtype=np.float64),
            np.asarray(faces, dtype=np.int64),
            insertion_axis_lps=(0.0, 0.0, -1.0),
            min_retention_area_fraction=0.1,
            max_undercut_area_fraction=0.5,
            max_bilateral_asymmetry=0.5,
        )


@pytest.mark.parametrize(
    ("f06_payload", "secret_tokens"),
    [
        ("SLV_850HU", ("850HU",)),
        ("SLV_Hounsfield", ("Hounsfield",)),
        ("Misch_D2", ("Misch",)),
        ("Misch-D2", ("Misch",)),
        ("Lekholm-Zarb", ("Lekholm", "Zarb")),
        ("gray-values", ("gray-values",)),
    ],
)
def test_44_r3_p2_2r_blocks_all_6_underscore_hyphen_f06_density_labels_zero_echo(
    f06_payload: str, secret_tokens: Tuple[str, ...]
) -> None:
    v, f = _equilateral_tripod()
    with pytest.raises(HuggingError) as exc1:
        evaluate_guide_seating_tripod_stability(
            v,
            f,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[15.0, 8.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=5.0,
            min_active_contact_area_mm2=10.0,
            sleeve_ids=(f06_payload,),
        )
    for tok in secret_tokens:
        assert tok not in str(exc1.value)

    rep_fail = _valid_fail_tripod()
    object.__setattr__(rep_fail, "failure_reasons", (f06_payload,))
    with pytest.raises(GuideWindowStepError) as exc2:
        guide_seating_stability_diagnostics(tripod_report=rep_fail)
    for tok in secret_tokens:
        assert tok not in str(exc2.value)

    qc_fail = _valid_fail_retention()
    object.__setattr__(qc_fail, "failure_reasons", (f06_payload,))
    with pytest.raises(InsertionError) as exc3:
        RetentionUndercutBalanceQC.validate(qc_fail)
    for tok in secret_tokens:
        assert tok not in str(exc3.value)
    with pytest.raises(GuideWindowStepError) as exc4:
        guide_seating_stability_diagnostics(retention_qc=qc_fail)
    for tok in secret_tokens:
        assert tok not in str(exc4.value)


def test_45_r3_p3_1r_asymmetric_isotropic_cov_no_left_right_swap_across_atan2_cut() -> None:
    # Build C_1 asymmetric 12-wall cylinder: 3 symmetric undercut walls at 0, 120, 240 deg (equal areas)
    # and 9 vertical retention walls where one 120-deg sector is taller than the other two (still isotropic cov?
    # Use opposing weights so C_2 cov is isotropic while left_r/right_r differ across the 3 tied m=3 axes).
    # Construct 12 equal-width vertical walls + 3 symmetric 15-deg undercut walls at 0, 120, 240 deg,
    # with walls at 30, 60, 210, 240+30=270 adjusted symmetrically in antipodal pairs (preserving cov isotropy
    # and zero m=1 centroid while breaking C_3 symmetry of retention across the 3 m=3 axes).
    n = 12
    radius = 12.0
    undercut_sides = {0, 4, 8}
    # Antipodal pairs (1, 7) at 30/210 deg get height 14, pairs (2, 8) -> keep 8=undercut, so give (1,7)=13, (5,11)=10, (3,9)=10, (2,6)=10?
    # Wait: (1, 7) and (5, 11) and (3, 9) form 3 antipodal pairs at 60-deg intervals -> equal sum gives isotropic cov!
    # Give side 1=14, side 7=14 (antipodal pair at 30/210), side 5=14, side 11=14? No: to break C_3 while keeping cov isotropic
    # and m=1=0, give sides (1, 2, 7) vs (5, 6, 11) different heights on a 12-gon:
    # Wait: for ANY antipodal pair (k, k+6), m=1 vanishes; for 3 pairs separated by 60 deg (e.g. +h on (1,5,9)??):
    # Actually simplest C_1 isotropic-cov: 3 symmetric undercut walls at 0, 120, 240 deg + 3 symmetric retention walls
    # at 60, 180, 300 deg + 3 symmetric retention walls at 20, 140, 260 deg with DIFFERENT heights? No, C_3 is symmetric.
    # For C_1 with exact isotropic cov + zero m=1: put 3 undercut walls at 0, 120, 240 deg (r=12, h=10),
    # 5 retention walls at 36*k + 15 deg (r=12, h=10, C_5 -> isotropic cov & zero m=1!) -> total cov = C_3 + C_5 = isotropic,
    # total m=1 = 0 + 0 = 0, undercut m=3 != 0, and retention has NO C_3 symmetry -> asymmetric across the 3 m=3 axes!
    verts: List[List[float]] = []
    faces: List[List[int]] = []

    def _add_sector_wall(angle_rad: float, *, r: float, half_w: float, h: float, tilt_deg: float) -> None:
        ca, sa = math.cos(angle_rad), math.sin(angle_rad)
        tx, ty = -sa, ca
        sh = h * math.tan(math.radians(tilt_deg))
        p0 = [r * ca - half_w * tx, r * sa - half_w * ty, 0.0]
        p1 = [r * ca + half_w * tx, r * sa + half_w * ty, 0.0]
        p2 = [(r + sh) * ca + half_w * tx, (r + sh) * sa + half_w * ty, h]
        p3 = [(r + sh) * ca - half_w * tx, (r + sh) * sa - half_w * ty, h]
        b = len(verts)
        verts.extend([p0, p1, p2, p3])
        faces.append([b, b + 1, b + 2])
        faces.append([b, b + 2, b + 3])

    for k in range(3):
        _add_sector_wall(math.radians(120.0 * k), r=radius, half_w=2.0, h=10.0, tilt_deg=15.0)
    for k in range(5):
        _add_sector_wall(math.radians(72.0 * k + 17.0), r=radius, half_w=2.0, h=10.0, tilt_deg=0.0)

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    kw = dict(min_retention_area_fraction=0.3, max_undercut_area_fraction=0.5, max_bilateral_asymmetry=0.5)
    ref = evaluate_insertion_retention_undercut_balance(v, f, insertion_axis_lps=axis, **kw)

    # Sweep dense Z angles crossing atan2 +/-pi branch cuts (including 180/3 +- eps) + 3D SO(3)
    for deg in (0.0, 15.0, 59.9, 60.0, 60.1, 119.9, 120.0, 120.1, 179.9, 180.0, 180.1, 240.0, 300.0):
        rot = Rotation.from_euler("z", deg, degrees=True).as_matrix()
        got = evaluate_insertion_retention_undercut_balance(v @ rot.T, f, insertion_axis_lps=rot @ axis, **kw)
        assert got.bilateral_asymmetry == pytest.approx(ref.bilateral_asymmetry, abs=1e-11)
        assert got.left_retention_area_mm2 == pytest.approx(ref.left_retention_area_mm2, abs=1e-9)
        assert got.right_retention_area_mm2 == pytest.approx(ref.right_retention_area_mm2, abs=1e-9)
        assert got.left_undercut_area_mm2 == pytest.approx(ref.left_undercut_area_mm2, abs=1e-9)
        assert got.right_undercut_area_mm2 == pytest.approx(ref.right_undercut_area_mm2, abs=1e-9)
        # major_arch_axis_lps rotates strictly covariantly with R (no 120-deg jump!)
        exp_axis = rot @ np.asarray(ref.major_arch_axis_lps, dtype=np.float64)
        np.testing.assert_allclose(got.major_arch_axis_lps, exp_axis, atol=1e-9)


def test_46_r3_p3_2r_rejects_forged_zero_left_right_when_wall_area_huge() -> None:
    # P3-2R: wall_area=1e12, und_area=1000.0, forged left_u=right_u=0.0 MUST be rejected!
    wall_a = 1e12
    und_a = 1000.0
    ret_a = wall_a - und_a
    with pytest.raises(InsertionError):
        RetentionUndercutBalanceQC(
            insertion_axis_lps=(0.0, 0.0, -1.0),
            major_arch_axis_lps=(1.0, 0.0, 0.0),
            n_total_faces=10,
            n_axial_wall_faces=10,
            n_undercut_wall_faces=2,
            n_retention_wall_faces=8,
            axial_wall_area_mm2=wall_a,
            undercut_area_mm2=und_a,
            retention_area_mm2=ret_a,
            undercut_area_fraction=und_a / wall_a,
            retention_area_fraction=ret_a / wall_a,
            left_undercut_area_mm2=0.0,
            right_undercut_area_mm2=0.0,
            left_retention_area_mm2=0.5 * ret_a,
            right_retention_area_mm2=0.5 * ret_a,
            undercut_bilateral_asymmetry=0.0,
            retention_bilateral_asymmetry=0.0,
            bilateral_asymmetry=0.0,
            min_retention_area_fraction=0.1,
            max_undercut_area_fraction=0.5,
            max_bilateral_asymmetry=0.2,
            axial_wall_max_draft_deg=60.0,
            retention_max_draft_deg=15.0,
            retention_passed=True,
            undercut_passed=True,
            bilateral_symmetry_passed=True,
            status="PASS",
            passed=True,
            failure_reasons=(),
        )

    # Also test bypassed dataclass into guide_seating_stability_diagnostics
    qc_valid = _valid_pass_retention()
    object.__setattr__(qc_valid, "axial_wall_area_mm2", wall_a)
    object.__setattr__(qc_valid, "undercut_area_mm2", und_a)
    object.__setattr__(qc_valid, "retention_area_mm2", ret_a)
    object.__setattr__(qc_valid, "undercut_area_fraction", und_a / wall_a)
    object.__setattr__(qc_valid, "retention_area_fraction", ret_a / wall_a)
    object.__setattr__(qc_valid, "left_undercut_area_mm2", 0.0)
    object.__setattr__(qc_valid, "right_undercut_area_mm2", 0.0)
    object.__setattr__(qc_valid, "left_retention_area_mm2", 0.5 * ret_a)
    object.__setattr__(qc_valid, "right_retention_area_mm2", 0.5 * ret_a)
    with pytest.raises(GuideWindowStepError):
        guide_seating_stability_diagnostics(retention_qc=qc_valid)



