"""Wave 15 — V2-115 (BSP-M6-02 / BSP-M6-03): Edentulous Bone-/Mucosa-Supported Guide
Seating Relief, Soft-Tissue Buffer & Lateral Flange Undercut QC.

Covers:
1. Worktree import hygiene, canonical ``ivn.phi_f06_guard`` reuse (0 duplicated regexes),
   0 legacy ortho branding, and Python 3.9 AST compliance.
2. Analytical flat-bearing PASS across ``mucosa``/``bone``/``tooth`` (closed + open meshes).
3. Continuous exact signed clearance with ZERO ray-grid blind spots:
   - 0.4 mm ridge compression peak strictly between guide vertices -> FAIL.
   - 0.4 mm crossed-edge peak strictly interior to edges of BOTH meshes -> FAIL.
   - Multi-layer mushroom support upper-envelope occlusion (ignores occluded lower skirt).
4. Excessive relief gap FAIL, insufficient bearing contact area FAIL, insufficient bearing
   support span FAIL, sloped partial-band analytical area & span, and >600-gon rotating-calipers.
5. Lateral flange undercut overhang:
   - Sloped inward ridge + vertical flange -> exact 1.5 mm FAIL (0.0 mm compression).
   - Partial-depth flange clipped between ridge vertices -> exact 0.75 mm.
   - Stepped 90-deg mushroom undercut + between-vertex protruding spike -> exact 2.5 mm FAIL.
   - Non-undercut flat guide / closed box with deep flange / flared ridge / U-arch tongue gap -> 0.0 mm PASS.
6. Non-overlapping guide fail-closed (status="UNKNOWN", NO_OPPOSING_INTAGLIO_OVERLAP, None metrics).
7. Mesh topology & orientation fail-closed (non-manifold edge, degenerate face, inconsistent
   winding, pinch vertex, inverted closed component -> MESH_TOPOLOGY_INVALID, None metrics).
8. Exact SE(3) 1000 mm invariance (< 1e-11 drift across random SO(3) + ||t|| = 1000 mm).
9. Adversarial scalar/container hardening (NaN/Inf/bool/1e200/10**400/UserList/deque/generators/EvilFloat).
10. Tamper-proof, monkeypatch-proof diagnostics wrapper (forged PASS, EvilStr, @property subclass,
    class-level .validate() & json.dumps monkeypatches, allow_nan=False JSON).
11. Zero-echo PHI / DICOM PS3.15 / F06 blocking + clean Vietnamese/technical allowlist.
12. ReviewGraph 100% immutability + real_lower / real_upper smoke entrypoint.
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import importlib.util  # noqa: E402
import ivn  # noqa: E402
import ivn.mucosa_guide_qc as qc_mod  # noqa: E402
from ivn.mucosa_guide_qc import (  # noqa: E402
    MUCOSA_GUIDE_ALLOWED_FAILURE_REASONS,
    MUCOSA_GUIDE_FAILURE_REASONS,
    MucosaGuideQCError,
    MucosaGuideSeatingQC,
    MucosaGuideSeatingThresholds,
    evaluate_mucosa_guide_seating_qc,
)
from ivn.review import Artifact, ReviewGraph  # noqa: E402
import ImplantVNLib  # noqa: E402

try:
    import ImplantVNLib.logic.mucosa_guide_step as step_mod  # noqa: E402
except ModuleNotFoundError as _imp_exc:
    if _imp_exc.name != "pydicom":
        raise
    _step_path = _EXT_DIR / "ImplantVNLib" / "logic" / "mucosa_guide_step.py"
    _step_spec = importlib.util.spec_from_file_location("ImplantVNLib.logic.mucosa_guide_step", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    step_mod = importlib.util.module_from_spec(_step_spec)
    sys.modules["ImplantVNLib.logic.mucosa_guide_step"] = step_mod
    _step_spec.loader.exec_module(step_mod)

MucosaGuideStepError = step_mod.MucosaGuideStepError
mucosa_guide_seating_diagnostics = step_mod.mucosa_guide_seating_diagnostics


# =============================================================================
# Analytical mesh & adversarial helpers
# =============================================================================


class _EvilStr(str):
    def __new__(cls, base: str, rendered: str = "PatientName=NguyenVanA") -> "_EvilStr":
        obj = super().__new__(cls, base)
        obj._rendered = rendered
        return obj

    def __str__(self) -> str:
        return self._rendered


class _EvilFloat(float):
    pass


class _EvilInt(int):
    pass


def _default_thresholds(**overrides: float) -> MucosaGuideSeatingThresholds:
    params: Dict[str, float] = {
        "min_relief_clearance_mm": 0.05,
        "max_relief_clearance_mm": 0.35,
        "max_mucosal_compression_mm": 0.05,
        "min_bearing_contact_area_mm2": 100.0,
        "max_flange_undercut_depth_mm": 0.50,
        "min_bearing_support_span_mm": 15.0,
    }
    params.update(overrides)
    return MucosaGuideSeatingThresholds(**params)


def _closed_box_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Right-handed closed box mesh with strictly outward normals (positive volume)."""
    verts = np.array(
        [
            [x0, y0, z0],  # 0
            [x1, y0, z0],  # 1
            [x1, y1, z0],  # 2
            [x0, y1, z0],  # 3
            [x0, y0, z1],  # 4
            [x1, y0, z1],  # 5
            [x1, y1, z1],  # 6
            [x0, y1, z1],  # 7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # Bottom (z0, normal -z)
            [0, 2, 1],
            [0, 3, 2],
            # Top (z1, normal +z)
            [4, 5, 6],
            [4, 6, 7],
            # Front (y0, normal -y)
            [0, 1, 5],
            [0, 5, 4],
            # Back (y1, normal +y)
            [2, 3, 7],
            [2, 7, 6],
            # Left (x0, normal -x)
            [0, 4, 7],
            [0, 7, 3],
            # Right (x1, normal +x)
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _open_quad_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z: float,
    *,
    normal_up: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [x0, y0, z],
            [x1, y0, z],
            [x1, y1, z],
            [x0, y1, z],
        ],
        dtype=np.float64,
    )
    if normal_up:
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    else:
        faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
    return verts, faces


def _flat_support_with_center_peak(
    half_x: float = 15.0,
    half_y: float = 10.0,
    base_z: float = 0.0,
    peak_x: float = 0.0,
    peak_y: float = 0.0,
    peak_z: float = 0.6,
    peak_radius: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Open flat support sheet at ``base_z`` with a small localized pyramid peak inside."""
    verts = np.array(
        [
            [-half_x, -half_y, base_z],  # 0
            [half_x, -half_y, base_z],  # 1
            [half_x, half_y, base_z],  # 2
            [-half_x, half_y, base_z],  # 3
            [peak_x - peak_radius, peak_y - peak_radius, base_z],  # 4
            [peak_x + peak_radius, peak_y - peak_radius, base_z],  # 5
            [peak_x + peak_radius, peak_y + peak_radius, base_z],  # 6
            [peak_x - peak_radius, peak_y + peak_radius, base_z],  # 7
            [peak_x, peak_y, peak_z],  # 8 (peak apex strictly between outer vertices)
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # Outer ring (4 quads -> 8 triangles, all upward normal +z)
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
            # Inner pyramid (4 triangles sloping up to vertex 8, all upward normal +z)
            [4, 5, 8],
            [5, 6, 8],
            [6, 7, 8],
            [7, 4, 8],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _trapezoid_ridge_mesh(
    top_half_x: float,
    bot_half_x: float,
    half_y: float,
    z_top: float,
    z_bot: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed trapezoidal alveolar ridge along Y.

    ``bot_half_x < top_half_x`` creates an inward undercut wall of depth ``top_half_x - bot_half_x``;
    ``bot_half_x > top_half_x`` creates a positively drafted (non-undercut) flared wall.
    """
    verts = np.array(
        [
            [-bot_half_x, -half_y, z_bot],  # 0
            [bot_half_x, -half_y, z_bot],  # 1
            [bot_half_x, half_y, z_bot],  # 2
            [-bot_half_x, half_y, z_bot],  # 3
            [-top_half_x, -half_y, z_top],  # 4
            [top_half_x, -half_y, z_top],  # 5
            [top_half_x, half_y, z_top],  # 6
            [-top_half_x, half_y, z_top],  # 7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _saddle_guide_mesh(
    inner_half_x: float,
    outer_half_x: float,
    half_y: float,
    z_roof_in: float,
    z_roof_out: float,
    z_flange_left: float,
    z_flange_right: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed inverted-U saddle guide with independent left/right lateral flange depths."""
    # Cross-section in (x, z) extruded along y in [-half_y, +half_y], CCW in (x, z)
    # viewed from -y so outer normal points outward cleanly.
    prof = [
        (-outer_half_x, z_flange_left),  # 0
        (-inner_half_x, z_flange_left),  # 1
        (-inner_half_x, z_roof_in),  # 2
        (inner_half_x, z_roof_in),  # 3
        (inner_half_x, z_flange_right),  # 4
        (outer_half_x, z_flange_right),  # 5
        (outer_half_x, z_roof_out),  # 6
        (-outer_half_x, z_roof_out),  # 7
    ]
    n = len(prof)
    verts: List[List[float]] = []
    for x, z in prof:
        verts.append([x, -half_y, z])
    for x, z in prof:
        verts.append([x, half_y, z])

    faces: List[List[int]] = []
    # Side quads along extrusion (-y to +y):
    # Profile is CCW in (x, z) looking from -y (i.e. +x right, +z up -> e_prof x (+y) points OUTWARD!).
    # Wait: check (p_{k+1} - p_k) x (+y):
    # For bottom left rim 0->1 (+x, 0, 0) x (0, +1, 0) = (0, 0, +1) -> inward!
    # So outward winding is (k, k+1, n+k+1) reversed -> (k, n+k+1, k+1) and (k, n+k, n+k+1)!
    for k in range(n):
        kn = (k + 1) % n
        faces.append([k, n + kn, kn])
        faces.append([k, n + k, n + kn])

    # End caps (non-convex U-polygon triangulated cleanly into 6 exact non-overlapping triangles):
    cap_tris = [
        (0, 1, 2),
        (0, 2, 7),
        (2, 3, 6),
        (2, 6, 7),
        (3, 4, 5),
        (3, 5, 6),
    ]
    # At y = -half_y, outward normal is -y: in (x, z), (a, b, c) CCW gives (x, z) cross -> -y!
    # Check (0, 1, 2): (1-0) = (+dx, 0, 0), (2-0) = (+dx, 0, +dz) -> cross = (0, -dx*dz, 0) -> -y!
    for a, b, c in cap_tris:
        faces.append([a, b, c])
        faces.append([n + a, n + c, n + b])

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _stepped_mushroom_ridge_mesh(
    cap_half_x: float = 12.0,
    stem_half_x: float = 9.5,
    half_y: float = 15.0,
    z_top: float = 0.0,
    z_shelf: float = -1.0,
    z_bot: float = -5.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed T-shaped stepped mushroom ridge extruded along Y (exact 90-deg overhang)."""
    prof = [
        (-stem_half_x, z_bot),  # 0
        (stem_half_x, z_bot),  # 1
        (stem_half_x, z_shelf),  # 2
        (cap_half_x, z_shelf),  # 3
        (cap_half_x, z_top),  # 4
        (-cap_half_x, z_top),  # 5
        (-cap_half_x, z_shelf),  # 6
        (-stem_half_x, z_shelf),  # 7
    ]
    n = len(prof)
    verts: List[List[float]] = [[x, -half_y, z] for x, z in prof] + [[x, half_y, z] for x, z in prof]
    faces: List[List[int]] = []
    for k in range(n):
        kn = (k + 1) % n
        faces.append([k, n + kn, kn])
        faces.append([k, n + k, n + kn])
    cap_tris = [
        (0, 1, 2),
        (0, 2, 7),
        (6, 7, 5),
        (7, 2, 5),
        (2, 4, 5),
        (2, 3, 4),
    ]
    for a, b, c in cap_tris:
        faces.append([a, b, c])
        faces.append([n + a, n + c, n + b])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _se3_transform(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    t = rng.normal(size=3)
    t = t / float(np.linalg.norm(t)) * t_norm
    return rot, t


def _snapshot_review_graph(rg: ReviewGraph) -> Tuple[Dict[str, Tuple[str, int, str, Tuple[str, ...]]], List[Dict[str, Any]]]:
    arts = {k: (v.kind, v.version, v.state, tuple(v.depends_on)) for k, v in rg.a.items()}
    return arts, deepcopy(rg.log)


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


def _assert_zero_echo(msg: str, payload: str, secret_tokens: Tuple[str, ...] = ()) -> None:
    assert payload not in msg
    for tok in secret_tokens:
        assert tok not in msg


# =============================================================================
# 1. Worktree hygiene, canonical guard reuse & Python 3.9 AST cleanliness
# =============================================================================


def test_01_worktree_imports_canonical_guard_reuse_and_py39_ast() -> None:
    import ast

    assert Path(ivn.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(qc_mod.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(step_mod.__file__).resolve().is_relative_to(_REPO_ROOT)

    for rel in (
        "ivn/mucosa_guide_qc.py",
        "slicer/ImplantVN/ImplantVNLib/logic/mucosa_guide_step.py",
        "tests/test_v2_115_mucosa_guide_seating_and_flange_undercut_qc.py",
    ):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 9))

    # Production modules MUST reuse ivn.phi_f06_guard directly with ZERO duplicated regexes.
    for rel in ("ivn/mucosa_guide_qc.py", "slicer/ImplantVN/ImplantVNLib/logic/mucosa_guide_step.py"):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "from ivn.phi_f06_guard import" in src
        assert "re.compile" not in src
        assert "import re" not in src

    assert MUCOSA_GUIDE_FAILURE_REASONS == (
        "MESH_TOPOLOGY_INVALID",
        "MUCOSAL_COMPRESSION_EXCEEDED",
        "RELIEF_GAP_EXCESSIVE",
        "BEARING_CONTACT_AREA_INSUFFICIENT",
        "BEARING_SPAN_INSUFFICIENT",
        "FLANGE_UNDERCUT_EXCEEDED",
        "NO_OPPOSING_INTAGLIO_OVERLAP",
    )
    assert MUCOSA_GUIDE_ALLOWED_FAILURE_REASONS == frozenset(MUCOSA_GUIDE_FAILURE_REASONS)


# =============================================================================
# 2. Analytical flat-bearing PASS (closed + open, mucosa / bone / tooth)
# =============================================================================


@pytest.mark.parametrize("support_type", ["mucosa", "bone", "tooth"])
def test_02_analytical_flat_bearing_closed_meshes_pass(support_type: str) -> None:
    vg, fg = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, 0.20, 2.70)
    vs, fs = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, -8.0, 0.0)
    thr = _default_thresholds()

    qc = evaluate_mucosa_guide_seating_qc(
        vg, fg, vs, fs, (0.0, 0.0, 1.0), support_type=support_type, thresholds=thr, guide_id="GDE-46"
    )
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.mesh_topology_valid is True
    assert qc.has_opposing_overlap is True
    assert qc.support_type == support_type
    assert qc.max_mucosal_compression_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.min_relief_clearance_mm == pytest.approx(0.20, abs=1e-12)
    assert qc.max_relief_clearance_mm == pytest.approx(0.20, abs=1e-12)
    assert qc.total_overlap_area_mm2 == pytest.approx(600.0, abs=1e-10)
    assert qc.bearing_contact_area_mm2 == pytest.approx(600.0, abs=1e-10)
    assert qc.bearing_support_span_mm == pytest.approx(math.hypot(30.0, 20.0), abs=1e-10)
    assert qc.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.phi_free is True

    diag = mucosa_guide_seating_diagnostics(qc, case_tag="CA-FLAT-01")
    assert diag["status"] == "PASS"
    assert diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["failure_reasons"] == []
    json.dumps(diag, allow_nan=False)


def test_03_analytical_flat_bearing_open_intaglio_and_support_pass() -> None:
    vg, fg = _open_quad_mesh(-12.0, 12.0, -8.0, 8.0, 0.15, normal_up=False)
    vs, fs = _open_quad_mesh(-15.0, 15.0, -10.0, 10.0, 0.0, normal_up=True)
    thr = _default_thresholds()

    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.min_relief_clearance_mm == pytest.approx(0.15, abs=1e-12)
    assert qc.max_relief_clearance_mm == pytest.approx(0.15, abs=1e-12)
    assert qc.bearing_contact_area_mm2 == pytest.approx(24.0 * 16.0, abs=1e-10)
    assert qc.bearing_support_span_mm == pytest.approx(math.hypot(24.0, 16.0), abs=1e-10)
    assert qc.max_mucosal_compression_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)


# =============================================================================
# 3. 0.4 mm ridge compression peak BETWEEN VERTICES (no ray-grid blind spots!)
# =============================================================================


def test_04_between_vertices_04mm_ridge_compression_peak_fails() -> None:
    # Guide intaglio is a single giant quad (only 4 corner vertices at (+-15, +-10, 0.20)).
    # Support has a sharp narrow ridge peak at (0, 0, +0.60) strictly between guide vertices
    # -> exact continuous penetration = 0.60 - 0.20 = 0.40 mm!
    vg, fg = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, 0.20, 2.70)
    vs, fs = _flat_support_with_center_peak(
        half_x=15.0, half_y=10.0, base_z=0.0, peak_x=0.37, peak_y=-0.29, peak_z=0.60, peak_radius=0.8
    )
    thr = _default_thresholds(max_mucosal_compression_mm=0.10)

    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.max_mucosal_compression_mm == pytest.approx(0.40, abs=1e-12)
    assert qc.min_relief_clearance_mm == pytest.approx(-0.40, abs=1e-12)
    assert qc.max_relief_clearance_mm == pytest.approx(0.20, abs=1e-12)
    assert qc.failure_reasons == ("MUCOSAL_COMPRESSION_EXCEEDED",)

    # Exact analytical area where pyramid rises above 0.15 mm (clearance < min_relief=0.05):
    # Pyramid slopes linearly from z=0 at radius 0.8 to z=0.6 at center: z > 0.15 on square of half-width 0.8*(0.45/0.60)=0.6 -> area = (1.2)^2 = 1.44 mm^2.
    expected_bearing_area = 600.0 - (2.0 * 0.8 * (0.45 / 0.60)) ** 2
    assert qc.bearing_contact_area_mm2 == pytest.approx(expected_bearing_area, abs=1e-9)


def test_05_crossed_edges_04mm_peak_strictly_interior_to_both_meshes_edges_fails() -> None:
    # Support: sharp roof ridge along x=0 at z=+0.60 (vertices ONLY at y=+-10, x=0 and y=+-10, x=+-15 at z=0).
    vs = np.array(
        [
            [-15.0, -10.0, 0.0],
            [0.0, -10.0, 0.60],
            [15.0, -10.0, 0.0],
            [-15.0, 10.0, 0.0],
            [0.0, 10.0, 0.60],
            [15.0, 10.0, 0.0],
        ],
        dtype=np.float64,
    )
    fs = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]], dtype=np.int64)

    # Guide intaglio: V-shaped valley along y=0 at z=+0.20 (vertices ONLY at x=+-15, y=0 and x=+-15, y=+-10 at z=0.80).
    # Note: At EVERY vertex of BOTH meshes, clearance >= +0.20 mm!
    # ONLY at the 2D edge-edge intersection (x=0, y=0) does clearance hit 0.20 - 0.60 = -0.40 mm!
    vg = np.array(
        [
            [-15.0, -10.0, 0.80],
            [15.0, -10.0, 0.80],
            [-15.0, 0.0, 0.20],
            [15.0, 0.0, 0.20],
            [-15.0, 10.0, 0.80],
            [15.0, 10.0, 0.80],
        ],
        dtype=np.float64,
    )
    fg = np.array([[0, 3, 1], [0, 2, 3], [2, 5, 3], [2, 4, 5]], dtype=np.int64)
    thr = _default_thresholds(max_relief_clearance_mm=1.0, max_mucosal_compression_mm=0.10, min_bearing_contact_area_mm2=10.0)

    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc.status == "FAIL"
    assert qc.max_mucosal_compression_mm == pytest.approx(0.40, abs=1e-12)
    assert qc.min_relief_clearance_mm == pytest.approx(-0.40, abs=1e-12)
    assert "MUCOSAL_COMPRESSION_EXCEEDED" in qc.failure_reasons


def test_06_multi_layer_support_upper_envelope_occludes_lower_skirt() -> None:
    # Two-layer support: top plate at z=0 (x in [-12, 12], y in [-10, 10]) PLUS a wider lower skirt at z=-5
    # (x in [-15, 15], y in [-10, 10]). Guide sits over [-12, 12] at z=+0.20 -> lower skirt is 100% occluded
    # underneath the top plate, so max_relief_clearance_mm MUST be 0.20 mm (NOT 5.20 mm)!
    v_top, f_top = _open_quad_mesh(-12.0, 12.0, -10.0, 10.0, 0.0, normal_up=True)
    v_bot, f_bot = _open_quad_mesh(-15.0, 15.0, -10.0, 10.0, -5.0, normal_up=True)
    vs = np.vstack([v_top, v_bot])
    fs = np.vstack([f_top, f_bot + len(v_top)])
    vg, fg = _closed_box_mesh(-12.0, 12.0, -10.0, 10.0, 0.20, 2.50)

    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=_default_thresholds())
    assert qc.status == "PASS"
    assert qc.min_relief_clearance_mm == pytest.approx(0.20, abs=1e-12)
    assert qc.max_relief_clearance_mm == pytest.approx(0.20, abs=1e-12)
    assert qc.total_overlap_area_mm2 == pytest.approx(24.0 * 20.0, abs=1e-10)
    assert qc.bearing_contact_area_mm2 == pytest.approx(24.0 * 20.0, abs=1e-10)


# =============================================================================
# 4. Excessive relief gap, insufficient bearing area/span, partial band & calipers
# =============================================================================


def test_07_excessive_relief_gap_fails() -> None:
    vg, fg = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, 0.80, 3.00)
    vs, fs = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, -5.0, 0.0)
    thr = _default_thresholds(max_relief_clearance_mm=0.35)

    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.min_relief_clearance_mm == pytest.approx(0.80, abs=1e-12)
    assert qc.max_relief_clearance_mm == pytest.approx(0.80, abs=1e-12)
    assert qc.bearing_contact_area_mm2 == pytest.approx(0.0, abs=1e-12)
    assert qc.bearing_support_span_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.failure_reasons == (
        "RELIEF_GAP_EXCESSIVE",
        "BEARING_CONTACT_AREA_INSUFFICIENT",
        "BEARING_SPAN_INSUFFICIENT",
    )


def test_08_insufficient_bearing_area_only_and_span_only_failures() -> None:
    vs, fs = _open_quad_mesh(-25.0, 25.0, -25.0, 25.0, 0.0, normal_up=True)

    # Case A: Long narrow strip 30 x 2 mm -> area = 60 (< 100 FAIL), span = hypot(30, 2) = 30.0666 (>= 20 PASS).
    vg_strip, fg_strip = _open_quad_mesh(-15.0, 15.0, -1.0, 1.0, 0.20, normal_up=False)
    thr = _default_thresholds(min_bearing_contact_area_mm2=100.0, min_bearing_support_span_mm=20.0)
    qc_strip = evaluate_mucosa_guide_seating_qc(vg_strip, fg_strip, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_strip.bearing_contact_area_mm2 == pytest.approx(60.0, abs=1e-10)
    assert qc_strip.bearing_support_span_mm == pytest.approx(math.hypot(30.0, 2.0), abs=1e-10)
    assert qc_strip.failure_reasons == ("BEARING_CONTACT_AREA_INSUFFICIENT",)
    assert qc_strip.status == "FAIL"

    # Case B: Compact 12 x 12 mm pad -> area = 144 (>= 100 PASS), span = 12*sqrt(2) = 16.9706 (< 20 FAIL).
    vg_pad, fg_pad = _open_quad_mesh(-6.0, 6.0, -6.0, 6.0, 0.20, normal_up=False)
    qc_pad = evaluate_mucosa_guide_seating_qc(vg_pad, fg_pad, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_pad.bearing_contact_area_mm2 == pytest.approx(144.0, abs=1e-10)
    assert qc_pad.bearing_support_span_mm == pytest.approx(12.0 * math.sqrt(2.0), abs=1e-10)
    assert qc_pad.failure_reasons == ("BEARING_SPAN_INSUFFICIENT",)
    assert qc_pad.status == "FAIL"


def test_09_sloped_ramp_exact_partial_bearing_band_area_and_span() -> None:
    # Support flat at z=0 on x in [0, 20], y in [0, 10].
    # Guide intaglio tilted linearly: z(x) = 0.0 + 0.025 * x -> clearance goes linearly from 0.0 to 0.50 mm!
    # Relief band [0.10, 0.35] corresponds to exact x in [4.0, 14.0] (width 10, height 10 -> area = 100, span = 10*sqrt(2)).
    vs, fs = _open_quad_mesh(0.0, 20.0, 0.0, 10.0, 0.0, normal_up=True)
    vg = np.array(
        [[0.0, 0.0, 0.0], [20.0, 0.0, 0.50], [20.0, 10.0, 0.50], [0.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    fg = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
    thr = _default_thresholds(
        min_relief_clearance_mm=0.10,
        max_relief_clearance_mm=0.35,
        min_bearing_contact_area_mm2=99.0,
        min_bearing_support_span_mm=14.0,
    )
    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc.min_relief_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.max_relief_clearance_mm == pytest.approx(0.50, abs=1e-12)
    assert qc.total_overlap_area_mm2 == pytest.approx(200.0, abs=1e-10)
    assert qc.bearing_contact_area_mm2 == pytest.approx(100.0, abs=1e-9)
    assert qc.bearing_support_span_mm == pytest.approx(10.0 * math.sqrt(2.0), abs=1e-9)
    assert qc.failure_reasons == ("RELIEF_GAP_EXCESSIVE",)


def test_10_large_hull_rotating_calipers_matches_analytic_ellipse() -> None:
    # 640-gon elliptical fan (h > 512) triggers the O(h) rotating calipers branch directly.
    n = 640
    a_semi, b_semi = 25.0, 15.0
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ring = np.column_stack([a_semi * np.cos(angles), b_semi * np.sin(angles)])
    pts = [(float(p[0]), float(p[1])) for p in ring]
    span = qc_mod._max_2d_span_mm(pts, scale=50.0)
    assert span == pytest.approx(2.0 * a_semi, abs=1e-11)


# =============================================================================
# 5. Lateral flange undercut overhang (FAIL & PASS analytical phantoms)
# =============================================================================


def test_11_lateral_undercut_flange_sloped_ridge_exact_15mm_fail() -> None:
    # Alveolar ridge crest at x=+-10 (z=0), undercutting inward to x=+-8.5 at z=-4 (exact 1.5 mm overhang).
    # Saddle guide sits at z_roof_in=+0.20 (0.0 mm compression!) with vertical flanges down to z=-4 at x=+-10.2.
    vs, fs = _trapezoid_ridge_mesh(top_half_x=10.0, bot_half_x=8.5, half_y=15.0, z_top=0.0, z_bot=-4.0)
    vg, fg = _saddle_guide_mesh(
        inner_half_x=10.2,
        outer_half_x=12.2,
        half_y=15.0,
        z_roof_in=0.20,
        z_roof_out=2.50,
        z_flange_left=-4.0,
        z_flange_right=-4.0,
    )
    thr = _default_thresholds(max_flange_undercut_depth_mm=0.50)

    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.max_mucosal_compression_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.min_relief_clearance_mm == pytest.approx(0.20, abs=1e-12)
    assert qc.max_relief_clearance_mm == pytest.approx(0.20, abs=1e-12)
    assert qc.max_flange_undercut_depth_mm == pytest.approx(1.50, abs=1e-10)
    assert qc.failure_reasons == ("FLANGE_UNDERCUT_EXCEEDED",)


def test_12_partial_depth_flange_clips_undercut_between_vertices_exact_075mm() -> None:
    # Ridge undercut wall spans a single long face from z=0 (x=10) to z=-4 (x=8.5).
    # Guide flange stops halfway at z=-2.0 -> exact undercut at z=-2.0 is 0.75 mm!
    vs, fs = _trapezoid_ridge_mesh(top_half_x=10.0, bot_half_x=8.5, half_y=15.0, z_top=0.0, z_bot=-4.0)
    vg, fg = _saddle_guide_mesh(
        inner_half_x=10.2,
        outer_half_x=12.2,
        half_y=15.0,
        z_roof_in=0.20,
        z_roof_out=2.50,
        z_flange_left=-2.0,
        z_flange_right=-2.0,
    )
    thr = _default_thresholds(max_flange_undercut_depth_mm=0.50)
    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc.max_flange_undercut_depth_mm == pytest.approx(0.75, abs=1e-10)
    assert qc.failure_reasons == ("FLANGE_UNDERCUT_EXCEEDED",)


def test_13_stepped_90deg_mushroom_undercut_exact_25mm_fail() -> None:
    vs, fs = _stepped_mushroom_ridge_mesh(cap_half_x=12.0, stem_half_x=9.5, half_y=15.0, z_top=0.0, z_shelf=-1.0, z_bot=-5.0)
    vg, fg = _saddle_guide_mesh(
        inner_half_x=12.2,
        outer_half_x=14.2,
        half_y=15.0,
        z_roof_in=0.20,
        z_roof_out=2.50,
        z_flange_left=-3.5,
        z_flange_right=-3.5,
    )
    thr = _default_thresholds(max_flange_undercut_depth_mm=0.50)
    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc.max_mucosal_compression_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.max_flange_undercut_depth_mm == pytest.approx(2.50, abs=1e-10)
    assert qc.failure_reasons == ("FLANGE_UNDERCUT_EXCEEDED",)


def test_14_non_undercut_flanges_closed_box_deep_flange_and_flared_ridge_give_zero_undercut() -> None:
    thr = _default_thresholds(max_flange_undercut_depth_mm=0.01)

    # A) Flat guide with NO lateral flange over a deep 1.5 mm undercut ridge -> 0.0 mm undercut!
    vs_und, fs_und = _trapezoid_ridge_mesh(top_half_x=10.0, bot_half_x=8.5, half_y=15.0, z_top=0.0, z_bot=-4.0)
    vg_flat, fg_flat = _closed_box_mesh(-10.0, 10.0, -15.0, 15.0, 0.20, 2.50)
    qc_flat = evaluate_mucosa_guide_seating_qc(vg_flat, fg_flat, vs_und, fs_und, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_flat.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_flat.status == "PASS"

    # B) Closed box support (z in [-4, 0], vertical walls) + saddle guide flange descending BELOW box bottom (z=-5)
    # -> flat bottom closing cap of box MUST NEVER be falsely flagged as an undercut!
    vs_box, fs_box = _closed_box_mesh(-10.0, 10.0, -15.0, 15.0, -4.0, 0.0)
    vg_deep, fg_deep = _saddle_guide_mesh(
        inner_half_x=10.2, outer_half_x=12.2, half_y=15.0, z_roof_in=0.20, z_roof_out=2.50, z_flange_left=-5.0, z_flange_right=-5.0
    )
    qc_box = evaluate_mucosa_guide_seating_qc(vg_deep, fg_deep, vs_box, fs_box, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_box.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_box.status == "PASS"

    # C) Positively drafted (flared) ridge (top=10, bot=12) + vertical flange at 12.2 -> 0.0 mm undercut!
    vs_flared, fs_flared = _trapezoid_ridge_mesh(top_half_x=10.0, bot_half_x=12.0, half_y=15.0, z_top=0.0, z_bot=-4.0)
    vg_flared, fg_flared = _saddle_guide_mesh(
        inner_half_x=12.2, outer_half_x=14.2, half_y=15.0, z_roof_in=0.20, z_roof_out=2.50, z_flange_left=-4.0, z_flange_right=-4.0
    )
    qc_flared = evaluate_mucosa_guide_seating_qc(
        vg_flared, fg_flared, vs_flared, fs_flared, (0.0, 0.0, 1.0), thresholds=_default_thresholds(max_relief_clearance_mm=5.0, max_flange_undercut_depth_mm=0.01)
    )
    assert qc_flared.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_flared.status == "PASS"


def test_15_bilateral_arch_never_jumps_across_tongue_gap_to_opposite_flange() -> None:
    # Two separate bilateral posterior ridges separated by 30 mm of empty tongue space (x in [-25,-15] and [+15,+25]).
    # Right ridge (+x) has a 1.5 mm lingual undercut on its inner wall (x=15 -> 16.5 at z=-4),
    # while guide on the RIGHT has NO lingual flange (stops at z=+0.20), and guide on the LEFT has a flange down to z=-4.
    # Ray from Right lingual undercut pointing -x MUST NOT cross empty tongue space to hit Left flange!
    v_left_s, f_left_s = _closed_box_mesh(-25.0, -15.0, -10.0, 10.0, -4.0, 0.0)
    # Right ridge: buccal wall vertical at x=+25, lingual wall undercuts from x=15 (z=0) to x=16.5 (z=-4).
    v_right_s = np.array(
        [
            [16.5, -10.0, -4.0], [25.0, -10.0, -4.0], [25.0, 10.0, -4.0], [16.5, 10.0, -4.0],
            [15.0, -10.0, 0.0], [25.0, -10.0, 0.0], [25.0, 10.0, 0.0], [15.0, 10.0, 0.0],
        ],
        dtype=np.float64,
    )
    f_right_s = f_left_s.copy()
    vs = np.vstack([v_left_s, v_right_s])
    fs = np.vstack([f_left_s, f_right_s + len(v_left_s)])

    # Left guide: saddle with flange down to z=-4; Right guide: flat box with NO lingual flange.
    v_lg, f_lg = _saddle_guide_mesh(
        inner_half_x=5.2, outer_half_x=7.2, half_y=10.0, z_roof_in=0.20, z_roof_out=2.20, z_flange_left=-4.0, z_flange_right=-4.0
    )
    v_lg[:, 0] -= 20.0
    v_rg, f_rg = _closed_box_mesh(15.0, 25.0, -10.0, 10.0, 0.20, 2.20)
    vg = np.vstack([v_lg, v_rg])
    fg = np.vstack([f_lg, f_rg + len(v_lg)])

    thr = _default_thresholds(max_flange_undercut_depth_mm=0.50)
    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.status == "PASS"

    # Now add a lingual flange on the RIGHT guide too -> immediately detects exact 1.5 mm lingual undercut!
    v_rg_fl, f_rg_fl = _saddle_guide_mesh(
        inner_half_x=5.2, outer_half_x=7.2, half_y=10.0, z_roof_in=0.20, z_roof_out=2.20, z_flange_left=-4.0, z_flange_right=-4.0
    )
    v_rg_fl[:, 0] += 20.0
    vg2 = np.vstack([v_lg, v_rg_fl])
    fg2 = np.vstack([f_lg, f_rg_fl + len(v_lg)])
    qc2 = evaluate_mucosa_guide_seating_qc(vg2, fg2, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc2.max_flange_undercut_depth_mm == pytest.approx(1.50, abs=1e-10)
    assert qc2.failure_reasons == ("FLANGE_UNDERCUT_EXCEEDED",)


# =============================================================================
# 6. Non-overlapping guide & mesh topology/orientation fail-closed
# =============================================================================


def test_16_non_overlapping_guide_fails_closed_unknown_with_null_metrics() -> None:
    thr = _default_thresholds()
    vs, fs = _closed_box_mesh(-10.0, 10.0, -10.0, 10.0, -5.0, 0.0)

    # A) Horizontally shifted guide (disjoint in XY).
    vg_far, fg_far = _closed_box_mesh(30.0, 50.0, -10.0, 10.0, 0.20, 2.20)
    qc_far = evaluate_mucosa_guide_seating_qc(vg_far, fg_far, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_far.status == "UNKNOWN"
    assert qc_far.passed is False
    assert qc_far.mesh_topology_valid is True
    assert qc_far.has_opposing_overlap is False
    assert qc_far.failure_reasons == ("NO_OPPOSING_INTAGLIO_OVERLAP",)
    assert qc_far.max_mucosal_compression_mm is None
    assert qc_far.min_relief_clearance_mm is None
    assert qc_far.max_relief_clearance_mm is None
    assert qc_far.bearing_contact_area_mm2 is None
    assert qc_far.bearing_support_span_mm is None
    assert qc_far.max_flange_undercut_depth_mm is None

    diag = mucosa_guide_seating_diagnostics(qc_far, case_tag="CA-NOOV")
    assert diag["status"] == "UNKNOWN"
    assert diag["passed"] is False
    assert diag["failure_reasons"] == ["NO_OPPOSING_INTAGLIO_OVERLAP"]
    assert diag["metrics"]["max_mucosal_compression_mm"] is None

    # B) Guide with ONLY upward-facing open sheet (0 downward-facing intaglio triangles).
    vg_up, fg_up = _open_quad_mesh(-10.0, 10.0, -10.0, 10.0, 0.20, normal_up=True)
    qc_up = evaluate_mucosa_guide_seating_qc(vg_up, fg_up, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_up.status == "UNKNOWN"
    assert qc_up.n_guide_intaglio_faces == 0
    assert qc_up.failure_reasons == ("NO_OPPOSING_INTAGLIO_OVERLAP",)


def test_17_mesh_topology_and_orientation_defects_fail_closed_mesh_topology_invalid() -> None:
    thr = _default_thresholds()
    vg_ok, fg_ok = _closed_box_mesh(-10.0, 10.0, -10.0, 10.0, 0.20, 2.20)
    vs_ok, fs_ok = _closed_box_mesh(-10.0, 10.0, -10.0, 10.0, -5.0, 0.0)

    # 1. Inverted closed guide (negative signed volume).
    fg_inv = fg_ok[:, [0, 2, 1]]
    qc_inv = evaluate_mucosa_guide_seating_qc(vg_ok, fg_inv, vs_ok, fs_ok, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_inv.status == "FAIL"
    assert qc_inv.passed is False
    assert qc_inv.mesh_topology_valid is False
    assert qc_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert qc_inv.max_mucosal_compression_mm is None

    # 2. Inverted closed support component hidden alongside a valid open sheet.
    v_open, f_open = _open_quad_mesh(-10.0, 10.0, -10.0, 10.0, 0.0, normal_up=True)
    v_bad_box, f_bad_box = _closed_box_mesh(20.0, 25.0, 0.0, 5.0, -5.0, 0.0)
    vs_mix = np.vstack([v_open, v_bad_box])
    fs_mix = np.vstack([f_open, f_bad_box[:, [0, 2, 1]] + len(v_open)])
    qc_mix = evaluate_mucosa_guide_seating_qc(vg_ok, fg_ok, vs_mix, fs_mix, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_mix.mesh_topology_valid is False
    assert qc_mix.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 3. Non-manifold edge (3 triangles sharing edge (0, 1)).
    v_nm = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 10.0, 0.0], [5.0, -10.0, 0.0], [5.0, 0.0, 5.0]])
    f_nm = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)
    qc_nm = evaluate_mucosa_guide_seating_qc(vg_ok, fg_ok, v_nm, f_nm, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_nm.mesh_topology_valid is False
    assert qc_nm.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 4. Degenerate collinear zero-area face.
    v_deg = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
    f_deg = np.array([[0, 1, 2]], dtype=np.int64)
    qc_deg = evaluate_mucosa_guide_seating_qc(vg_ok, fg_ok, v_deg, f_deg, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_deg.mesh_topology_valid is False
    assert qc_deg.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 5. Inconsistent winding across a shared interior edge.
    v_inc = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float64)
    f_inc = np.array([[0, 1, 2], [0, 2, 3]][0:1] + [[0, 3, 2]], dtype=np.int64)  # shared edge (0,2) same dir
    qc_inc = evaluate_mucosa_guide_seating_qc(vg_ok, fg_ok, v_inc, f_inc, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_inc.mesh_topology_valid is False
    assert qc_inc.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 6. Pinch non-manifold vertex (bowtie sharing vertex 0).
    v_pin = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [2.5, 5.0, 0.0], [-5.0, 0.0, 0.0], [-2.5, -5.0, 0.0]])
    f_pin = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    qc_pin = evaluate_mucosa_guide_seating_qc(vg_ok, fg_ok, v_pin, f_pin, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_pin.mesh_topology_valid is False
    assert qc_pin.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Diagnostics wrapper cleanly serializes MESH_TOPOLOGY_INVALID with None metrics.
    diag = mucosa_guide_seating_diagnostics(qc_inv, case_tag="CA-TOPO")
    assert diag["status"] == "FAIL"
    assert diag["mesh_topology_valid"] is False
    assert diag["failure_reasons"] == ["MESH_TOPOLOGY_INVALID"]
    assert diag["metrics"]["bearing_contact_area_mm2"] is None


# =============================================================================
# 7. Exact SE(3) 1000 mm invariance (< 1e-11 drift)
# =============================================================================


@pytest.mark.parametrize("seed", [101, 202, 303, 404, 505])
def test_18_se3_1000mm_invariance_flat_peak_and_flange_undercut(seed: int) -> None:
    rot, t = _se3_transform(seed, t_norm=1000.0)
    axis0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    axis_r = rot @ axis0

    # 1) Between-vertex 0.4 mm ridge compression peak
    vg1, fg1 = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, 0.20, 2.70)
    vs1, fs1 = _flat_support_with_center_peak(peak_x=0.37, peak_y=-0.29, peak_z=0.60, peak_radius=0.8)
    thr1 = _default_thresholds(max_mucosal_compression_mm=0.10)
    ref1 = evaluate_mucosa_guide_seating_qc(vg1, fg1, vs1, fs1, axis0, thresholds=thr1)
    got1 = evaluate_mucosa_guide_seating_qc(vg1 @ rot.T + t, fg1, vs1 @ rot.T + t, fs1, axis_r, thresholds=thr1)
    assert got1.status == ref1.status == "FAIL"
    assert got1.failure_reasons == ref1.failure_reasons
    assert abs(got1.max_mucosal_compression_mm - ref1.max_mucosal_compression_mm) < 1e-11
    assert abs(got1.min_relief_clearance_mm - ref1.min_relief_clearance_mm) < 1e-11
    assert abs(got1.max_relief_clearance_mm - ref1.max_relief_clearance_mm) < 1e-11
    assert got1.bearing_contact_area_mm2 == pytest.approx(ref1.bearing_contact_area_mm2, rel=1e-11, abs=1e-11)
    assert abs(got1.bearing_support_span_mm - ref1.bearing_support_span_mm) < 1e-11
    assert abs(got1.max_flange_undercut_depth_mm - ref1.max_flange_undercut_depth_mm) < 1e-11

    # 2) Lateral flange undercut 1.5 mm
    vs2, fs2 = _trapezoid_ridge_mesh(top_half_x=10.0, bot_half_x=8.5, half_y=15.0, z_top=0.0, z_bot=-4.0)
    vg2, fg2 = _saddle_guide_mesh(
        inner_half_x=10.2, outer_half_x=12.2, half_y=15.0, z_roof_in=0.20, z_roof_out=2.50, z_flange_left=-4.0, z_flange_right=-4.0
    )
    thr2 = _default_thresholds(max_flange_undercut_depth_mm=0.50)
    ref2 = evaluate_mucosa_guide_seating_qc(vg2, fg2, vs2, fs2, axis0, thresholds=thr2)
    got2 = evaluate_mucosa_guide_seating_qc(vg2 @ rot.T + t, fg2, vs2 @ rot.T + t, fs2, axis_r, thresholds=thr2)
    assert got2.status == ref2.status == "FAIL"
    assert got2.failure_reasons == ref2.failure_reasons == ("FLANGE_UNDERCUT_EXCEEDED",)
    assert abs(got2.max_flange_undercut_depth_mm - ref2.max_flange_undercut_depth_mm) < 1e-11
    assert got2.bearing_contact_area_mm2 == pytest.approx(ref2.bearing_contact_area_mm2, rel=1e-11, abs=1e-11)
    assert abs(got2.bearing_support_span_mm - ref2.bearing_support_span_mm) < 1e-11


# =============================================================================
# 8. Adversarial input hardening (NaN / Inf / bool / 1e200 / 10**400 / containers)
# =============================================================================


def test_19_adversarial_scalars_containers_and_threshold_validation() -> None:
    vg, fg = _open_quad_mesh(-10.0, 10.0, -10.0, 10.0, 0.20, normal_up=False)
    vs, fs = _open_quad_mesh(-10.0, 10.0, -10.0, 10.0, 0.0, normal_up=True)
    thr = _default_thresholds()

    # Zero hardcoded thresholds -> missing field raises TypeError.
    with pytest.raises(TypeError):
        MucosaGuideSeatingThresholds(min_relief_clearance_mm=0.05)  # type: ignore[call-arg]

    # Inverted or invalid thresholds.
    with pytest.raises(MucosaGuideQCError):
        _default_thresholds(min_relief_clearance_mm=0.40, max_relief_clearance_mm=0.20)
    for bad_val in (float("nan"), float("inf"), -0.1, True, False, np.bool_(True), 1e200, 10**400, _EvilFloat(0.2)):
        with pytest.raises(MucosaGuideQCError):
            _default_thresholds(max_mucosal_compression_mm=bad_val)  # type: ignore[arg-type]

    # Invalid support_type (including EvilStr masquerading as "mucosa").
    for bad_st in ("gingiva", "MUCOSA", "", None, 1, _EvilStr("mucosa", "mucosa")):
        with pytest.raises(MucosaGuideQCError):
            evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), support_type=bad_st, thresholds=thr)  # type: ignore[arg-type]

    # Bad insertion axes.
    for bad_ax in ((0.0, 0.0, 0.0), (float("nan"), 0.0, 1.0), (1e200, 0.0, 0.0), (10**400, 0, 1), (True, 0, 1), (0, 0)):
        with pytest.raises(MucosaGuideQCError):
            evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, bad_ax, thresholds=thr)

    # Bool / NaN / Inf / 1e200 / 10**400 / EvilFloat inside vertices & faces (including UserList / deque / object array).
    for bad_v in (
        np.array([[True, 0.0, 0.2], [1.0, 0.0, 0.2], [0.0, 1.0, 0.2]], dtype=object),
        UserList([[0.0, 0.0, float("nan")], [1.0, 0.0, 0.2], [0.0, 1.0, 0.2]]),
        deque([[0.0, 0.0, 1e200], [1.0, 0.0, 0.2], [0.0, 1.0, 0.2]]),
        [[0, 0, 10**400], [1, 0, 0], [0, 1, 0]],
        [[_EvilFloat(0.0), 0.0, 0.2], [1.0, 0.0, 0.2], [0.0, 1.0, 0.2]],
        itertools.repeat([0.0, 0.0, 0.2]),
    ):
        with pytest.raises(MucosaGuideQCError):
            evaluate_mucosa_guide_seating_qc(bad_v, [[0, 1, 2]], vs, fs, (0.0, 0.0, 1.0), thresholds=thr)

    for bad_f in (
        np.array([[True, 1, 2]], dtype=object),
        np.array([[0, 1, 2]], dtype=bool),
        [[_EvilInt(0), 1, 2]],
        [[0, 1, 999]],
        [[-1, 1, 2]],
    ):
        with pytest.raises(MucosaGuideQCError):
            evaluate_mucosa_guide_seating_qc(vg, bad_f, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)


# =============================================================================
# 9. Forged PASS, EvilStr, @property subclass & monkeypatch rejection
# =============================================================================


def _make_valid_pass_and_fail_qc() -> Tuple[MucosaGuideSeatingQC, MucosaGuideSeatingQC]:
    vg, fg = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, 0.20, 2.70)
    vs_ok, fs_ok = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, -5.0, 0.0)
    vs_pk, fs_pk = _flat_support_with_center_peak(peak_z=0.60)
    thr = _default_thresholds()
    return (
        evaluate_mucosa_guide_seating_qc(vg, fg, vs_ok, fs_ok, (0.0, 0.0, 1.0), thresholds=thr),
        evaluate_mucosa_guide_seating_qc(vg, fg, vs_pk, fs_pk, (0.0, 0.0, 1.0), thresholds=thr),
    )


def test_20_rejects_forged_pass_inconsistent_metrics_extra_attrs_and_evil_dict_keys() -> None:
    qc_pass, qc_fail = _make_valid_pass_and_fail_qc()
    assert qc_pass.status == "PASS" and qc_fail.status == "FAIL"

    # 1. Forged PASS on failing compression metrics via object.__setattr__.
    forged = deepcopy(qc_fail)
    object.__setattr__(forged, "status", "PASS")
    object.__setattr__(forged, "passed", True)
    object.__setattr__(forged, "failure_reasons", ())
    with pytest.raises(MucosaGuideQCError):
        MucosaGuideSeatingQC.validate(forged)
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(forged)

    # 2. Forged max_mucosal_compression_mm contradicting min_relief_clearance_mm.
    bad_comp = deepcopy(qc_fail)
    object.__setattr__(bad_comp, "max_mucosal_compression_mm", 0.0)
    with pytest.raises(MucosaGuideQCError):
        MucosaGuideSeatingQC.validate(bad_comp)
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(bad_comp)

    # 3. Forged 2D isodiametric violation (area 1000 mm^2 with span 10 mm -> max circle area is 78.54 mm^2!).
    bad_iso = deepcopy(qc_pass)
    object.__setattr__(bad_iso, "total_overlap_area_mm2", 1000.0)
    object.__setattr__(bad_iso, "bearing_contact_area_mm2", 1000.0)
    object.__setattr__(bad_iso, "bearing_support_span_mm", 10.0)
    with pytest.raises(MucosaGuideQCError):
        MucosaGuideSeatingQC.validate(bad_iso)
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(bad_iso)

    # 4. Extra attribute / shadowed validate in __dict__.
    extra_attr = deepcopy(qc_pass)
    object.__setattr__(extra_attr, "validate", lambda: None)
    with pytest.raises(MucosaGuideQCError):
        MucosaGuideSeatingQC.validate(extra_attr)
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(extra_attr)

    # 5. EvilStr key in __dict__.
    evil_key_qc = deepcopy(qc_pass)
    raw_d = object.__getattribute__(evil_key_qc, "__dict__")
    val_status = raw_d.pop("status")
    raw_d[_EvilStr("status", "status")] = val_status
    with pytest.raises(MucosaGuideQCError):
        MucosaGuideSeatingQC.validate(evil_key_qc)
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(evil_key_qc)

    # 6. Forged governance flags.
    for field_name, bad_val in (
        ("evidence_tier", "VERIFIED"),
        ("review_mode", "approved"),
        ("requires_doctor_confirmation", False),
        ("phi_free", False),
    ):
        bad_gov = deepcopy(qc_pass)
        object.__setattr__(bad_gov, field_name, bad_val)
        with pytest.raises(MucosaGuideQCError):
            MucosaGuideSeatingQC.validate(bad_gov)
        with pytest.raises(MucosaGuideStepError):
            mucosa_guide_seating_diagnostics(bad_gov)


def test_21_rejects_property_subclasses_and_survives_class_validate_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qc_pass, qc_fail = _make_valid_pass_and_fail_qc()

    # Subclass with @property shadowing status & passed.
    class _ForgedQCSubclass(MucosaGuideSeatingQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

        @property
        def passed(self) -> bool:  # type: ignore[override]
            return True

    sub_inst = object.__new__(_ForgedQCSubclass)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(qc_fail, "__dict__"))
    with pytest.raises(MucosaGuideQCError):
        MucosaGuideSeatingQC.validate(sub_inst)
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(sub_inst)

    # Monkeypatch MucosaGuideSeatingQC.validate, MucosaGuideSeatingThresholds.validate, AND json.dumps!
    monkeypatch.setattr(MucosaGuideSeatingQC, "validate", lambda self: None)
    monkeypatch.setattr(MucosaGuideSeatingThresholds, "validate", lambda self: None)
    monkeypatch.setattr(json, "dumps", lambda *a, **kw: "{}")

    forged = deepcopy(qc_fail)
    object.__setattr__(forged, "status", "PASS")
    object.__setattr__(forged, "passed", True)
    object.__setattr__(forged, "failure_reasons", ())
    # MUST STILL REJECT via independent verification in mucosa_guide_step.py!
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(forged)

    # Forged NaN threshold under monkeypatched .validate() MUST STILL REJECT!
    bad_thr_qc = deepcopy(qc_pass)
    bad_thr = deepcopy(qc_pass.thresholds)
    object.__setattr__(bad_thr, "max_mucosal_compression_mm", float("nan"))
    object.__setattr__(bad_thr_qc, "thresholds", bad_thr)
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(bad_thr_qc)


# =============================================================================
# 10. PHI / DICOM PS3.15 / F06 zero-echo blocking + clean Vietnamese allowlist
# =============================================================================


@pytest.mark.parametrize(
    ("bad_payload", "secret_tokens"),
    [
        ("PatientName=NguyenVanA", ("NguyenVanA",)),
        ("PatientID_998877", ("998877",)),
        ("AccessionNumber:ACC-551", ("ACC-551",)),
        ("StudyDate_20260412", ("20260412",)),
        ("ReferringPhysicianName=DrTran", ("DrTran",)),
        ("InstitutionName=ClinicABC", ("ClinicABC",)),
        ("benh_nhan_le_thi_b", ("le_thi_b",)),
        ("ho_va_ten:PhamVanC", ("PhamVanC",)),
        ("so_dien_thoai_0912345678", ("0912345678",)),
        ("can_cuoc_079201001234", ("079201001234",)),
        ("patient@hospital.org", ("hospital.org",)),
        ("123-45-6789", ("6789",)),
        ("1,2,3,4,5,6,7,8,9", ("1,2,3,4,5,6,7,8,9",)),
        ("D.O.B=1985-04-12", ("1985-04-12",)),
        ("M.R.N=88991", ("88991",)),
        ("C:\\Clinic\\scan.stl", ("Clinic",)),
        ("/Users/alice/case.stl", ("alice",)),
        ("GDE_850HU", ("850HU",)),
        ("Hounsfield_900", ("Hounsfield",)),
        ("Misch_D2", ("Misch",)),
        ("SITEd5", ("SITEd5",)),
        ("Lekholm-Zarb", ("Lekholm",)),
        ("mat_do_xuong_cao", ("mat_do_xuong",)),
        ("d.e.n.s.i.t.y_ok", ("d.e.n.s.i.t.y",)),
        ("pa\u03c4ient_01", ("pa\u03c4ient",)),
        ("GDE\u202e46", ("GDE\u202e46",)),
        ("GDE\u20dd46", ("GDE\u20dd46",)),
        (_EvilStr("GDE-46", "PatientName=Secret"), ("Secret",)),
    ],
)
def test_22_phi_dicom_f06_blocked_with_zero_echo(
    bad_payload: Any, secret_tokens: Tuple[str, ...]
) -> None:
    vg, fg = _open_quad_mesh(-10.0, 10.0, -10.0, 10.0, 0.20, normal_up=False)
    vs, fs = _open_quad_mesh(-10.0, 10.0, -10.0, 10.0, 0.0, normal_up=True)
    thr = _default_thresholds()

    with pytest.raises(MucosaGuideQCError) as exc_qc:
        evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr, guide_id=bad_payload)
    assert exc_qc.value.__cause__ is None
    if type(bad_payload) is str:
        _assert_zero_echo(str(exc_qc.value), bad_payload, secret_tokens)

    qc_ok = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr, guide_id="GDE-46")
    with pytest.raises(MucosaGuideStepError) as exc_tag:
        mucosa_guide_seating_diagnostics(qc_ok, case_tag=bad_payload)
    assert exc_tag.value.__cause__ is None
    if type(bad_payload) is str:
        _assert_zero_echo(str(exc_tag.value), bad_payload, secret_tokens)

    # Also test forged PHI inside failure_reasons.
    forged_reason = deepcopy(qc_ok)
    object.__setattr__(forged_reason, "failure_reasons", (bad_payload,))
    with pytest.raises(MucosaGuideStepError) as exc_fr:
        mucosa_guide_seating_diagnostics(forged_reason)
    assert exc_fr.value.__cause__ is None
    if type(bad_payload) is str:
        _assert_zero_echo(str(exc_fr.value), bad_payload, secret_tokens)


@pytest.mark.parametrize(
    "clean_label",
    [
        "GDE-46",
        "ARCH-U1",
        "QUAD_1",
        "ID_1",
        "CAD_2",
        "SITE_ID_4",
        "MOD_1",
        "thu_nghiem_1",
        "chu_vi_1",
        "huấn_luyện_mô_hình",
        "vùng bên:1",
    ],
)
def test_23_clean_technical_and_vietnamese_allowlist_pass(clean_label: str) -> None:
    vg, fg = _open_quad_mesh(-10.0, 10.0, -10.0, 10.0, 0.20, normal_up=False)
    vs, fs = _open_quad_mesh(-10.0, 10.0, -10.0, 10.0, 0.0, normal_up=True)
    thr = _default_thresholds()

    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr, guide_id=clean_label)
    assert qc.status == "PASS"
    diag = mucosa_guide_seating_diagnostics(qc, case_tag=clean_label)
    assert diag["status"] == "PASS"
    assert diag["guide_id"] == clean_label
    assert diag["case_tag"] == clean_label
    assert diag["phi_free"] is True


# =============================================================================
# 11. ReviewGraph 100% immutability
# =============================================================================


def test_24_review_graph_100_percent_immutable() -> None:
    rg = ReviewGraph()
    rg.add(Artifact("cbct", "volume", version=1, state="draft_ai"))
    rg.transition("cbct", "under_review", by="dr_linh")
    rg.transition("cbct", "approved", by="dr_linh")
    rg.add(Artifact("guide_mucosa", "guide", version=1, state="draft_ai", depends_on=["cbct"]))
    snap_before = _snapshot_review_graph(rg)

    qc_pass, qc_fail = _make_valid_pass_and_fail_qc()
    d_pass = mucosa_guide_seating_diagnostics(qc_pass, case_tag="RG-PASS", review_graph=rg)
    d_fail = mucosa_guide_seating_diagnostics(qc_fail, case_tag="RG-FAIL", review_graph=rg)
    assert d_pass["review_graph_mutated"] is False
    assert d_pass["review_graph_attached"] is True
    assert d_fail["review_graph_mutated"] is False
    assert _snapshot_review_graph(rg) == snap_before

    # Even after a rejected call, ReviewGraph remains untouched.
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(qc_pass, case_tag="PatientName=Bad", review_graph=rg)
    assert _snapshot_review_graph(rg) == snap_before

    # Invalid non-ReviewGraph object fails closed.
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(qc_pass, review_graph={"a": {}})


# =============================================================================
# 12. Real anonymized BlueSky IOS cases (real_lower & real_upper) smoke entrypoint
# =============================================================================


def _extract_clean_real_ios_roi(
    verts: np.ndarray,
    faces: np.ndarray,
    axis: np.ndarray,
    *,
    radius_mm: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a clean single-valued manifold upward-facing crest ROI patch from a real IOS scan."""
    from ivn.mesh_ops import _build_edge_table, _face_labels, _pinch_vertices

    # Pick highest occlusal crest point along axis as ROI center.
    crest_idx = int(np.argmax(verts @ axis))
    center = verts[crest_idx]
    rel = verts - center
    horiz = rel - np.outer(rel @ axis, axis)
    in_roi = np.linalg.norm(horiz, axis=1) <= radius_mm
    f_mask = in_roi[faces[:, 0]] & in_roi[faces[:, 1]] & in_roi[faces[:, 2]]
    f_sub = faces[f_mask]

    # Drop degenerate/duplicate-index triangles & keep strictly upward-facing triangles.
    distinct = (f_sub[:, 0] != f_sub[:, 1]) & (f_sub[:, 1] != f_sub[:, 2]) & (f_sub[:, 0] != f_sub[:, 2])
    f_sub = f_sub[distinct]
    p0, p1, p2 = verts[f_sub[:, 0]], verts[f_sub[:, 1]], verts[f_sub[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(cross, axis=1)
    keep = (norms > 1e-8) & ((cross @ axis) > 0.25 * norms)
    f_sub = f_sub[keep]

    used = np.unique(f_sub)
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    v_roi = np.ascontiguousarray(verts[used], dtype=np.float64)
    f_roi = np.ascontiguousarray(remap[f_sub], dtype=np.int64)

    # Filter occluded lower-layer vertical self-overlap triangles so the upper-envelope ROI is
    # genuinely single-valued along axis (no folded multi-layer overhang self-collisions).
    e1, e2 = qc_mod._ortho_basis(axis)
    basis = np.column_stack((e1, e2, axis))
    uvh = (v_roi - v_roi.mean(axis=0)) @ basis
    scale = max(1.0, float(np.linalg.norm(uvh.max(axis=0) - uvh.min(axis=0))))
    area_eps = 1e-12 * scale * scale
    poly_tol = 1e-11 * scale
    tp0 = uvh[f_roi[:, 0]]
    tp1 = uvh[f_roi[:, 1]]
    tp2 = uvh[f_roi[:, 2]]
    umin = np.minimum(np.minimum(tp0[:, 0], tp1[:, 0]), tp2[:, 0])
    umax = np.maximum(np.maximum(tp0[:, 0], tp1[:, 0]), tp2[:, 0])
    vmin = np.minimum(np.minimum(tp0[:, 1], tp1[:, 1]), tp2[:, 1])
    vmax = np.maximum(np.maximum(tp0[:, 1], tp1[:, 1]), tp2[:, 1])
    n_f = len(f_roi)
    tris2: List[Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]] = [None] * n_f
    heights: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * n_f
    inv_det: List[float] = [0.0] * n_f
    for i in range(n_f):
        a = (float(tp0[i, 0]), float(tp0[i, 1]))
        b = (float(tp1[i, 0]), float(tp1[i, 1]))
        c = (float(tp2[i, 0]), float(tp2[i, 1]))
        det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if det <= 2.0 * area_eps:
            continue
        tris2[i] = (a, b, c)
        heights[i] = (float(tp0[i, 2]), float(tp1[i, 2]), float(tp2[i, 2]))
        inv_det[i] = 1.0 / det

    grid = qc_mod._Grid2D(umin, vmin, umax, vmax, scale)
    occluded = np.zeros(n_f, dtype=bool)
    for i in range(n_f):
        ti = tris2[i]
        if ti is None:
            occluded[i] = True
            continue
        ti_list = [ti[0], ti[1], ti[2]]
        cands = grid.query_aabb(float(umin[i]), float(vmin[i]), float(umax[i]), float(vmax[i]))
        for j in cands:
            if j <= i:
                continue
            tj = tris2[j]
            if tj is None:
                continue
            inter = qc_mod._intersect_convex_with_ccw_poly(ti_list, [tj[0], tj[1], tj[2]], poly_tol)
            if not inter or qc_mod._poly_area_2d(inter) <= area_eps:
                continue
            hi = sum(qc_mod._eval_tri_height_bary(q, ti, heights[i], inv_det[i]) for q in inter) / float(len(inter))
            hj = sum(qc_mod._eval_tri_height_bary(q, tj, heights[j], inv_det[j]) for q in inter) / float(len(inter))
            if hi < hj:
                occluded[i] = True
            else:
                occluded[j] = True
    f_roi = f_roi[~occluded]

    # Iterate manifold, winding, pinch-vertex, and largest-component cleanup to fixpoint.
    for _ in range(16):
        used_c = np.unique(f_roi)
        remap_c = np.full(len(v_roi), -1, dtype=np.int64)
        remap_c[used_c] = np.arange(len(used_c), dtype=np.int64)
        v_roi = np.ascontiguousarray(v_roi[used_c], dtype=np.float64)
        f_roi = np.ascontiguousarray(remap_c[f_roi], dtype=np.int64)

        et = _build_edge_table(f_roi, len(v_roi))
        bad_face = np.zeros(len(f_roi), dtype=bool)
        nm_half = et.half_count > 2
        if bool(np.any(nm_half)):
            bad_face[np.flatnonzero(nm_half) // 3] = True
        is_two = et.group_count == 2
        if bool(np.any(is_two)):
            starts = et.group_start[is_two]
            h0 = et.order[starts]
            h1 = et.order[starts + 1]
            inc = et.a[h0] == et.a[h1]
            if bool(np.any(inc)):
                bad_face[h0[inc] // 3] = True
                bad_face[h1[inc] // 3] = True
        pinch = _pinch_vertices(f_roi, et, len(v_roi))
        if bool(np.any(pinch)):
            bad_face |= pinch[f_roi].any(axis=1)

        if bool(np.any(bad_face)):
            f_roi = f_roi[~bad_face]
            continue

        n_comp, lab = _face_labels(et)
        if n_comp > 1:
            sizes = np.bincount(lab, minlength=n_comp)
            best = int(np.argmax(sizes))
            f_roi = f_roi[lab == best]
            continue
        break

    return v_roi, f_roi


@pytest.mark.parametrize(
    ("case_key", "insertion_axis"),
    [
        ("real_lower", (0.0, 0.0, 1.0)),
        ("real_upper", (0.0, 0.0, -1.0)),
    ],
)
def test_25_real_lower_and_real_upper_smoke_se3_and_diagnostics(
    case_key: str, insertion_axis: Tuple[float, float, float]
) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in sandbox environment")

    from ImplantVNLib.logic.real_sample import load_real_bundle

    bundle = load_real_bundle(bundle_root / case_key)
    ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
    v_raw = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    f_raw = np.asarray(ios_mesh.faces, dtype=np.int64)
    ax = np.asarray(insertion_axis, dtype=np.float64)

    v_sup, f_sup = _extract_clean_real_ios_roi(v_raw, f_raw, ax, radius_mm=8.0)
    assert len(v_sup) >= 20 and len(f_sup) >= 20

    # Offset clean guide intaglio patch by +0.20 mm along insertion_axis (flipped winding facing -axis).
    v_g_ok = v_sup + 0.20 * ax[None, :]
    f_g_ok = f_sup[:, [0, 2, 1]]
    thr = _default_thresholds(min_bearing_contact_area_mm2=10.0, min_bearing_support_span_mm=5.0)

    qc_ok = evaluate_mucosa_guide_seating_qc(
        v_g_ok, f_g_ok, v_sup, f_sup, insertion_axis, support_type="mucosa", thresholds=thr, guide_id=f"GDE-{case_key}"
    )
    assert qc_ok.status == "PASS"
    assert qc_ok.min_relief_clearance_mm == pytest.approx(0.20, abs=1e-10)
    assert qc_ok.max_relief_clearance_mm == pytest.approx(0.20, abs=1e-10)
    assert qc_ok.max_mucosal_compression_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_ok.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)

    # Compression test: shift intaglio -0.35 mm into mucosa -> exact 0.35 mm compression FAIL.
    v_g_comp = v_sup - 0.35 * ax[None, :]
    qc_comp = evaluate_mucosa_guide_seating_qc(
        v_g_comp, f_g_ok, v_sup, f_sup, insertion_axis, support_type="mucosa", thresholds=thr, guide_id=f"GDE-{case_key}"
    )
    assert qc_comp.status == "FAIL"
    assert qc_comp.max_mucosal_compression_mm == pytest.approx(0.35, abs=1e-10)
    assert "MUCOSAL_COMPRESSION_EXCEEDED" in qc_comp.failure_reasons

    # SE(3) 1000 mm invariance on real IOS geometry.
    rot, t = _se3_transform(115 if case_key == "real_lower" else 116, t_norm=1000.0)
    qc_se3 = evaluate_mucosa_guide_seating_qc(
        v_g_ok @ rot.T + t,
        f_g_ok,
        v_sup @ rot.T + t,
        f_sup,
        rot @ ax,
        support_type="mucosa",
        thresholds=thr,
        guide_id=f"GDE-{case_key}",
    )
    assert qc_se3.status == "PASS"
    assert abs(qc_se3.min_relief_clearance_mm - qc_ok.min_relief_clearance_mm) < 1e-9
    assert abs(qc_se3.max_relief_clearance_mm - qc_ok.max_relief_clearance_mm) < 1e-9
    assert qc_se3.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-11)
    assert abs(qc_se3.bearing_contact_area_mm2 - qc_ok.bearing_contact_area_mm2) < 1e-9
    assert abs(qc_se3.bearing_support_span_mm - qc_ok.bearing_support_span_mm) < 1e-9

    rg = ReviewGraph()
    rg.add(Artifact("ios", "mesh", version=1, state="draft_ai"))
    snap = _snapshot_review_graph(rg)
    diag = mucosa_guide_seating_diagnostics(qc_ok, case_tag=f"SMOKE-{case_key}", review_graph=rg)
    assert diag["status"] == "PASS"
    assert diag["phi_free"] is True
    assert _snapshot_review_graph(rg) == snap


# =============================================================================
# 13. Extra red-team probes: multi-layer guide, partial overlap, between-vertex
#     overhang spike, open hugging flange, stray vertices, thresholds @property,
#     uint64 index overflow, forged 1e200 axis
# =============================================================================


def test_26_multi_layer_guide_intaglio_lower_envelope_and_partial_overlap() -> None:
    # A) Guide with two stacked downward-facing layers at z=0.20 and z=3.00 over support at z=0.0:
    # Lower intaglio envelope (z=0.20) MUST occlude upper layer (z=3.00) -> max_relief=0.20, area=600!
    vs, fs = _open_quad_mesh(-15.0, 15.0, -10.0, 10.0, 0.0, normal_up=True)
    vg_lo, fg_lo = _open_quad_mesh(-15.0, 15.0, -10.0, 10.0, 0.20, normal_up=False)
    vg_hi, fg_hi = _open_quad_mesh(-15.0, 15.0, -10.0, 10.0, 3.00, normal_up=False)
    vg = np.vstack([vg_lo, vg_hi])
    fg = np.vstack([fg_lo, fg_hi + len(vg_lo)])
    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=_default_thresholds())
    assert qc.status == "PASS"
    assert qc.max_relief_clearance_mm == pytest.approx(0.20, abs=1e-12)
    assert qc.total_overlap_area_mm2 == pytest.approx(600.0, abs=1e-10)
    assert qc.bearing_contact_area_mm2 == pytest.approx(600.0, abs=1e-10)

    # B) Partial horizontal overlap: guide x in [0, 30] over support x in [-15, 15] -> overlap x in [0, 15] (area 300, span 25).
    vg_p, fg_p = _open_quad_mesh(0.0, 30.0, -10.0, 10.0, 0.20, normal_up=False)
    qc_p = evaluate_mucosa_guide_seating_qc(vg_p, fg_p, vs, fs, (0.0, 0.0, 1.0), thresholds=_default_thresholds())
    assert qc_p.status == "PASS"
    assert qc_p.total_overlap_area_mm2 == pytest.approx(300.0, abs=1e-10)
    assert qc_p.bearing_contact_area_mm2 == pytest.approx(300.0, abs=1e-10)
    assert qc_p.bearing_support_span_mm == pytest.approx(25.0, abs=1e-10)


def test_27_between_vertex_overhang_spike_open_hugging_flange_and_stray_vertex_immunity() -> None:
    # A) Open coarse vertical stem wall at x=9.5 (y in [-15, 15], z in [-4, -0.5]) under a manifold flat top roof at z=0
    # that has a sharp triangular cap protrusion jutting out to x=12.0 ONLY at y=0 (between stem vertices y=+-15!).
    vs = np.array(
        [
            [-9.5, -15.0, 0.0],  # 0
            [9.5, -15.0, 0.0],  # 1
            [9.5, -2.0, 0.0],  # 2
            [12.0, 0.0, 0.0],  # 3 (sharp protruding cap spike strictly between y=-15 and y=+15!)
            [9.5, 2.0, 0.0],  # 4
            [9.5, 15.0, 0.0],  # 5
            [-9.5, 15.0, 0.0],  # 6
            [9.5, -15.0, -4.0],  # 7 (stem bottom)
            [9.5, 15.0, -4.0],  # 8 (stem bottom)
            [9.5, -15.0, -0.5],  # 9 (stem top)
            [9.5, 15.0, -0.5],  # 10 (stem top)
        ],
        dtype=np.float64,
    )
    fs = np.array(
        [
            # Top roof (normal +z)
            [0, 1, 2],
            [0, 2, 4],
            [0, 4, 5],
            [0, 5, 6],
            [2, 3, 4],
            # Coarse vertical stem wall (normal +x, only 2 vertices along y at +-15!)
            [7, 10, 9],
            [7, 8, 10],
        ],
        dtype=np.int64,
    )
    vg, fg = _saddle_guide_mesh(
        inner_half_x=12.2, outer_half_x=14.2, half_y=15.0, z_roof_in=0.20, z_roof_out=2.20, z_flange_left=-4.0, z_flange_right=-4.0
    )
    thr = _default_thresholds(max_flange_undercut_depth_mm=0.50)
    qc_spike = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_spike.max_flange_undercut_depth_mm == pytest.approx(2.50, abs=1e-10)
    assert qc_spike.failure_reasons == ("FLANGE_UNDERCUT_EXCEEDED",)

    # B) Unreferenced stray vertices far below support MUST NOT alter undercut depth or bounds!
    vs_und, fs_und = _trapezoid_ridge_mesh(top_half_x=10.0, bot_half_x=8.5, half_y=15.0, z_top=0.0, z_bot=-4.0)
    vg_flat, fg_flat = _closed_box_mesh(-10.0, 10.0, -15.0, 15.0, 0.20, 2.50)
    vg_with_stray = np.vstack([vg_flat, np.array([[0.0, 0.0, -100.0]], dtype=np.float64)])
    qc_stray = evaluate_mucosa_guide_seating_qc(
        vg_with_stray, fg_flat, vs_und, fs_und, (0.0, 0.0, 1.0), thresholds=_default_thresholds(max_flange_undercut_depth_mm=0.01)
    )
    assert qc_stray.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_stray.status == "PASS"


def test_28_thresholds_property_subclass_forged_1e200_axis_and_uint64_face_overflow() -> None:
    qc_pass, _ = _make_valid_pass_and_fail_qc()

    # A) Subclass of MucosaGuideSeatingThresholds with @property shadowing field.
    class _ForgedThresholds(MucosaGuideSeatingThresholds):
        @property
        def max_mucosal_compression_mm(self) -> float:  # type: ignore[override]
            return 99.0

    bad_thr = object.__new__(_ForgedThresholds)
    object.__getattribute__(bad_thr, "__dict__").update(object.__getattribute__(qc_pass.thresholds, "__dict__"))
    with pytest.raises(MucosaGuideQCError):
        MucosaGuideSeatingThresholds.validate(bad_thr)

    forged_qc = deepcopy(qc_pass)
    object.__setattr__(forged_qc, "thresholds", bad_thr)
    with pytest.raises(MucosaGuideQCError):
        MucosaGuideSeatingQC.validate(forged_qc)
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(forged_qc)

    # B) Forged (1e200, 0.0, 0.0) insertion_axis_lps raises domain error (NEVER raw OverflowError).
    bad_ax_qc = deepcopy(qc_pass)
    object.__setattr__(bad_ax_qc, "insertion_axis_lps", (1e200, 0.0, 0.0))
    with pytest.raises(MucosaGuideQCError):
        MucosaGuideSeatingQC.validate(bad_ax_qc)
    with pytest.raises(MucosaGuideStepError):
        mucosa_guide_seating_diagnostics(bad_ax_qc)

    # C) uint64 >= 2**63 face index overflow & float face indices fail closed.
    vg, _ = _open_quad_mesh(-10.0, 10.0, -10.0, 10.0, 0.20, normal_up=False)
    vs, fs = _open_quad_mesh(-10.0, 10.0, -10.0, 10.0, 0.0, normal_up=True)
    f_u64 = np.array([[0, 1, (1 << 63) + 5]], dtype=np.uint64)
    f_flt = np.array([[0.0, 1.0, 2.0]], dtype=np.float64)
    for bad_f in (f_u64, f_flt):
        with pytest.raises(MucosaGuideQCError):
            evaluate_mucosa_guide_seating_qc(vg, bad_f, vs, fs, (0.0, 0.0, 1.0), thresholds=_default_thresholds())


# =============================================================================
# 14. AUDIT-V2115 R2 Closure Regression Tests (P1-1..P1-4, P2-1)
# =============================================================================


def _disjoint_vertical_skirt_300_faces() -> Tuple[np.ndarray, np.ndarray]:
    """Disjoint 15x10 (300-face) vertical wall at x in [-60, -45] (> 256 lateral faces)."""
    nx, nz = 15, 10
    xs = np.linspace(-60.0, -45.0, nx + 1)
    zs = np.linspace(-4.0, 0.0, nz + 1)
    verts = []
    for k in range(nz + 1):
        for i in range(nx + 1):
            verts.append([float(xs[i]), -10.0, float(zs[k])])
    faces = []
    stride = nx + 1
    for k in range(nz):
        for i in range(nx):
            a = k * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_29_r2_p1_1_smooth_upward_fossa_zero_phantom_undercut_pass() -> None:
    # Analytical strictly single-valued upward-facing fossa:
    # z(x, y) = 2 * (1 - exp(-0.2 * (x^2 + y^2))) + 0.3 * sin(0.5*x) * cos(0.5*y), min(n·z) > 0.74!
    n = 28
    xs = np.linspace(-8.0, 8.0, n + 1)
    ys = np.linspace(-8.0, 8.0, n + 1)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    zz = 2.0 * (1.0 - np.exp(-0.2 * (xx * xx + yy * yy))) + 0.3 * np.sin(0.5 * xx) * np.cos(0.5 * yy)
    vs = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    faces = []
    stride = n + 1
    for j in range(n):
        for i in range(n):
            a = j * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            faces.append([a, b, c])
            faces.append([a, c, d])
    fs = np.asarray(faces, dtype=np.int64)

    # Confirm strictly upward-facing everywhere (min n·z > 0.70).
    cross = np.cross(vs[fs[:, 1]] - vs[fs[:, 0]], vs[fs[:, 2]] - vs[fs[:, 0]])
    nz = cross[:, 2] / np.linalg.norm(cross, axis=1)
    assert float(nz.min()) > 0.70

    vg = vs + np.array([[0.0, 0.0, 0.20]], dtype=np.float64)
    fg = fs[:, [0, 2, 1]]
    thr = _default_thresholds(max_flange_undercut_depth_mm=0.05)

    qc = evaluate_mucosa_guide_seating_qc(vg, fg, vs, fs, (0.0, 0.0, 1.0), thresholds=thr, guide_id="GDE-FOSSA")
    assert qc.status == "PASS" and qc.passed is True
    assert qc.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.min_relief_clearance_mm == pytest.approx(0.20, abs=1e-11)
    assert qc.max_relief_clearance_mm == pytest.approx(0.20, abs=1e-11)
    assert qc.max_mucosal_compression_mm == pytest.approx(0.0, abs=1e-12)

    rot, t = _se3_transform(2901, t_norm=1000.0)
    qc_se3 = evaluate_mucosa_guide_seating_qc(
        vg @ rot.T + t, fg, vs @ rot.T + t, fs, rot @ np.array([0.0, 0.0, 1.0]), thresholds=thr, guide_id="GDE-FOSSA"
    )
    assert qc_se3.status == "PASS" and qc_se3.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-11)


def test_30_r2_p1_2_dense_300_face_disjoint_skirt_preserves_spike_and_partial_flange_undercuts() -> None:
    v_sk, f_sk = _disjoint_vertical_skirt_300_faces()
    assert len(f_sk) == 300

    # (a) Between-vertex 2.50 mm cap spike + 300-face disjoint skirt -> MUST remain 2.50 mm FAIL (never 0.0 PASS)!
    vs_sp = np.array(
        [
            [-9.5, -15.0, 0.0], [9.5, -15.0, 0.0], [9.5, -2.0, 0.0], [12.0, 0.0, 0.0],
            [9.5, 2.0, 0.0], [9.5, 15.0, 0.0], [-9.5, 15.0, 0.0],
            [9.5, -15.0, -4.0], [9.5, 15.0, -4.0], [9.5, -15.0, -0.5], [9.5, 15.0, -0.5],
        ],
        dtype=np.float64,
    )
    fs_sp = np.array(
        [[0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 6], [2, 3, 4], [7, 10, 9], [7, 8, 10]],
        dtype=np.int64,
    )
    vs_a = np.vstack([vs_sp, v_sk])
    fs_a = np.vstack([fs_sp, f_sk + len(vs_sp)])
    vg_a, fg_a = _saddle_guide_mesh(
        inner_half_x=12.2, outer_half_x=14.2, half_y=15.0, z_roof_in=0.20, z_roof_out=2.20, z_flange_left=-4.0, z_flange_right=-4.0
    )
    thr = _default_thresholds(max_flange_undercut_depth_mm=0.50)
    qc_a = evaluate_mucosa_guide_seating_qc(vg_a, fg_a, vs_a, fs_a, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_a.status == "FAIL"
    assert qc_a.max_flange_undercut_depth_mm == pytest.approx(2.50, abs=1e-10)
    assert "FLANGE_UNDERCUT_EXCEEDED" in qc_a.failure_reasons

    # (b) Asymmetric partial-depth flange (left wall vertical non-undercut with z_L=-4.0, right wall 1.5 mm undercut
    # with z_R=-2.0 -> true 0.75 mm > 0.50) + 300-face disjoint skirt -> MUST remain 0.75 mm FAIL!
    vs_asym = np.array(
        [
            [-10.0, -15.0, -4.0], [8.5, -15.0, -4.0], [8.5, 15.0, -4.0], [-10.0, 15.0, -4.0],
            [-10.0, -15.0, 0.0], [10.0, -15.0, 0.0], [10.0, 15.0, 0.0], [-10.0, 15.0, 0.0],
        ],
        dtype=np.float64,
    )
    _, f_box = _closed_box_mesh(-10.0, 10.0, -15.0, 15.0, -4.0, 0.0)
    vs_b = np.vstack([vs_asym, v_sk])
    fs_b = np.vstack([f_box, f_sk + len(vs_asym)])
    vg_b, fg_b = _saddle_guide_mesh(
        inner_half_x=10.2, outer_half_x=12.2, half_y=15.0, z_roof_in=0.20, z_roof_out=2.50, z_flange_left=-4.0, z_flange_right=-2.0
    )
    qc_b = evaluate_mucosa_guide_seating_qc(vg_b, fg_b, vs_b, fs_b, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_b.status == "FAIL"
    assert qc_b.max_flange_undercut_depth_mm == pytest.approx(0.75, abs=1e-10)
    assert "FLANGE_UNDERCUT_EXCEEDED" in qc_b.failure_reasons


def test_31_r2_p1_3_se3_1000mm_exact_boundary_thresholds_20_of_20_pass_and_1e4_fail() -> None:
    ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # (a) Exact flat boundary: min=max=0.20, area=600, span=hypot(30, 20)
    vg_f, fg_f = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, 0.20, 2.50)
    vs_f, fs_f = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, -5.0, 0.0)
    thr_f = MucosaGuideSeatingThresholds(
        min_relief_clearance_mm=0.20,
        max_relief_clearance_mm=0.20,
        max_mucosal_compression_mm=0.0,
        min_bearing_contact_area_mm2=600.0,
        max_flange_undercut_depth_mm=0.0,
        min_bearing_support_span_mm=math.hypot(30.0, 20.0),
    )
    qc_f0 = evaluate_mucosa_guide_seating_qc(vg_f, fg_f, vs_f, fs_f, ax, thresholds=thr_f)
    assert qc_f0.status == "PASS" and mucosa_guide_seating_diagnostics(qc_f0)["status"] == "PASS"

    # (b) Exact peak boundary: comp=0.10, max_rel=0.20
    vs_p = np.array(
        [[-15.0, -10.0, 0.0], [15.0, -10.0, 0.0], [15.0, 10.0, 0.0], [-15.0, 10.0, 0.0], [0.0, 0.0, 0.30]],
        dtype=np.float64,
    )
    fs_p = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int64)
    vg_p, fg_p = _open_quad_mesh(-15.0, 15.0, -10.0, 10.0, 0.20, normal_up=False)
    thr_p = MucosaGuideSeatingThresholds(
        min_relief_clearance_mm=0.0,
        max_relief_clearance_mm=0.20,
        max_mucosal_compression_mm=0.10,
        min_bearing_contact_area_mm2=100.0,
        max_flange_undercut_depth_mm=0.0,
        min_bearing_support_span_mm=10.0,
    )
    qc_p0 = evaluate_mucosa_guide_seating_qc(vg_p, fg_p, vs_p, fs_p, ax, thresholds=thr_p)
    assert qc_p0.status == "PASS" and mucosa_guide_seating_diagnostics(qc_p0)["status"] == "PASS"

    # (c) Exact undercut boundary: 1.50 mm
    vs_u, fs_u = _trapezoid_ridge_mesh(top_half_x=10.0, bot_half_x=8.5, half_y=15.0, z_top=0.0, z_bot=-4.0)
    vg_u, fg_u = _saddle_guide_mesh(
        inner_half_x=10.2, outer_half_x=12.2, half_y=15.0, z_roof_in=0.20, z_roof_out=2.50, z_flange_left=-4.0, z_flange_right=-4.0
    )
    thr_u = _default_thresholds(max_flange_undercut_depth_mm=1.50)
    qc_u0 = evaluate_mucosa_guide_seating_qc(vg_u, fg_u, vs_u, fs_u, ax, thresholds=thr_u)
    assert qc_u0.status == "PASS" and mucosa_guide_seating_diagnostics(qc_u0)["status"] == "PASS"

    # 20/20 SE(3) 1000 mm poses MUST stay PASS on all three exact-boundary fixtures!
    for trial in range(20):
        rot, t = _se3_transform(3100 + trial, t_norm=1000.0)
        ax_t = rot @ ax
        for (vg_i, fg_i, vs_i, fs_i, thr_i) in (
            (vg_f, fg_f, vs_f, fs_f, thr_f),
            (vg_p, fg_p, vs_p, fs_p, thr_p),
            (vg_u, fg_u, vs_u, fs_u, thr_u),
        ):
            qc_t = evaluate_mucosa_guide_seating_qc(
                vg_i @ rot.T + t, fg_i, vs_i @ rot.T + t, fs_i, ax_t, thresholds=thr_i
            )
            assert qc_t.status == "PASS" and qc_t.passed is True
            assert mucosa_guide_seating_diagnostics(qc_t)["status"] == "PASS"

    # (d) Genuine 1e-4 mm violations MUST still FAIL!
    thr_fail_rel = MucosaGuideSeatingThresholds(0.0, 0.20 - 1e-4, 0.0, 600.0, 0.0, math.hypot(30.0, 20.0))
    assert "RELIEF_GAP_EXCESSIVE" in evaluate_mucosa_guide_seating_qc(vg_f, fg_f, vs_f, fs_f, ax, thresholds=thr_fail_rel).failure_reasons
    thr_fail_comp = MucosaGuideSeatingThresholds(0.0, 0.20, 0.10 - 1e-4, 100.0, 0.0, 10.0)
    assert "MUCOSAL_COMPRESSION_EXCEEDED" in evaluate_mucosa_guide_seating_qc(vg_p, fg_p, vs_p, fs_p, ax, thresholds=thr_fail_comp).failure_reasons
    thr_fail_und = _default_thresholds(max_flange_undercut_depth_mm=1.50 - 1e-4)
    assert "FLANGE_UNDERCUT_EXCEEDED" in evaluate_mucosa_guide_seating_qc(vg_u, fg_u, vs_u, fs_u, ax, thresholds=thr_fail_und).failure_reasons


def test_32_r2_p1_4_unwelded_36_vertex_stl_soup_inverted_buried_box_fails_topology() -> None:
    vs, fs = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, -5.0, 0.0)
    vg_box, fg_box = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, -4.80, 0.20)
    # Invert winding AND unweld into a 36-vertex STL soup (each triangle has 3 unshared vertices)!
    fg_inv = fg_box[:, [0, 2, 1]]
    vg_soup_inv = vg_box[fg_inv.ravel()]
    fg_soup = np.arange(len(vg_soup_inv), dtype=np.int64).reshape(-1, 3)
    assert len(vg_soup_inv) == 36 and len(fg_soup) == 12

    thr = _default_thresholds()
    qc_inv = evaluate_mucosa_guide_seating_qc(vg_soup_inv, fg_soup, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_inv.mesh_topology_valid is False
    assert qc_inv.status == "FAIL" and qc_inv.passed is False
    assert qc_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Also under SE(3) 1000 mm!
    rot, t = _se3_transform(3201, t_norm=1000.0)
    qc_inv_se3 = evaluate_mucosa_guide_seating_qc(
        vg_soup_inv @ rot.T + t, fg_soup, vs @ rot.T + t, fs, rot @ np.array([0.0, 0.0, 1.0]), thresholds=thr
    )
    assert qc_inv_se3.mesh_topology_valid is False and qc_inv_se3.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Positive control: valid outward-oriented unwelded 36-vertex STL soup at z in [0.20, 2.20] welds cleanly & PASSES!
    vg_ok_box, fg_ok_box = _closed_box_mesh(-15.0, 15.0, -10.0, 10.0, 0.20, 2.20)
    vg_soup_ok = vg_ok_box[fg_ok_box.ravel()]
    qc_ok = evaluate_mucosa_guide_seating_qc(vg_soup_ok, fg_soup, vs, fs, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_ok.mesh_topology_valid is True and qc_ok.status == "PASS"
    assert qc_ok.min_relief_clearance_mm == pytest.approx(0.20, abs=1e-11)

