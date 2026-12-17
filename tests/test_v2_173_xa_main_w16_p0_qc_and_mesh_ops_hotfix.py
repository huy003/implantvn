"""Wave 16 Hotfix — V2-173: Mandatory Regression Suite for All Assigned QC & Mesh-Ops Findings
in ``docs/audit/XA_VERIFY_MAIN_W16.md`` (``P0-01``, ``P0-02``, ``P1-03``, ``P0-03``, ``P0-04``,
``P1-06``, ``P2-01``).

Covers:
1. Worktree import hygiene, Python 3.9 AST compliance, zero legacy ortho branding, and zero
   duplicated PHI / DICOM / F06 regexes across all 10 hotfixed production modules.
2. ``P0-01`` (``ivn/drill_key_qc.py`` & ``drill_key_step.py``):
   - Exact Van Oosterom-Strackee solid-angle winding containment for closed components whenever
     adjacent-tooth surfaces and drill-key/handpiece cylinders have disjoint boundaries.
   - Enclosed drill key inside outward box ``[-4, 4]^2 x [8, 12]`` reports ``-1.0 mm`` collision &
     ``FAIL`` across all 9/9 W16 ``SE(3) 1000 mm`` poses while keeping clear head ``+3.0 mm``
     distinct; enclosed key+head ``[-6, 6]^2 x [8, 45]`` reports ``-1.0 mm`` / ``-5.0 mm`` ``FAIL``;
     keyless ``drill_key_height_mm=0.0`` enclosed disk also fails closed; open-surface scope
     (``open_surface_only`` vs ``closed_solid`` vs ``mixed_closed_and_open``) and solid-overlap
     tamper checks are enforced in both ``.validate()`` and Slicer diagnostics.
3. ``P0-02`` & ``P1-03`` (``ivn/crestal_depth_qc.py`` & ``crestal_depth_step.py``):
   - ``P0-02``: Circumferential arc coverage tested separately from triangle hit count — vertical
     quad intersecting ``r = 2.0 mm`` at two zero-arc azimuths (``coverage = 0.0``) returns
     ``UNKNOWN`` with ``mean_subcrestal_depth_mm = None`` across all 9/9 ``SE(3) 1000 mm`` poses,
     while local witnessed violations on zero-arc walls still return ``FAIL`` with ``None`` mean,
     mirrored in ``.validate()`` and ``crestal_platform_depth_diagnostics``.
   - ``P1-03``: Single canonical ``case_id`` enforced across all aggregated rows in
     ``crestal_platform_depth_diagnostics`` (rejecting mixed ``CASE-A/R46`` + ``CASE-B/R47`` and
     NFKC-spoofed ``case_id`` with zero echo, keeping display ``case_tag`` distinct from ``case_id``).
4. ``P0-03`` (``ivn/drill_sequence_qc.py`` & ``drill_sequence_qc_step.py``):
   - Sequence required to reach planned body target depth (or explicit ``min_target_depth_mm``)
     and include that apical station in the slab non-countersink diameter grid; single ``0.5 mm``
     step (``Ø3.8``) on ``4 x 10 mm`` plan fails closed in both core and Slicer diagnostics.
5. ``P0-04`` (``ivn/mucosa_guide_qc.py`` & ``mucosa_guide_step.py``):
   - Exact ``SO(3)``-covariant 2D ``(s, h)`` lateral support x guide footprint clipping with zero
     16-height truncation and zero single-ray midpoint miss: short guide ``y in [-4, 4]`` detects
     exact ``1.6 mm`` (``z = -4``) and ``2.0 mm`` (``z = -5``, 0 pose-7 flips!) across all 9/9
     W16 ``SE(3) 1000 mm`` poses, plus >16-step scalloped flange and off-center spike checks.
6. ``P1-06`` (``ivn/mesh_ops.py``):
   - Per-closed-component signed volume tracked at EVERY ``taubin_smooth`` iteration (even when
     other components are larger closed solids or open patches), rejecting unit-tet + 2 mm cube
     sign reversal (``lam=0.8, mu=-0.85``, 1 & 2 iterations) across all 9/9 ``SE(3) 1000 mm`` poses.
7. ``P2-01`` (``ivn/mesh_io.py``):
   - Strict ``_validate_and_quantize_stl_float32`` verifies welded float32 topology introduces no
     new vertex identifications, collapsed/coincident faces, or non-manifold/inconsistent edges,
     catching two 2 mm cubes ``0.00002 mm`` apart at ``(600, 0, 800)`` (indexed and STL-soup).
"""
from __future__ import annotations

import ast
import copy
import importlib.machinery
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import types
from typing import Iterator, List, Optional, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_EXT = REPO_ROOT / "slicer" / "ImplantVN"
for _path_str in (str(SLICER_EXT), str(REPO_ROOT)):
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

# Minimal scoped in-memory pydicom stub ONLY during ImplantVNLib.logic.*_step import when running
# in bare Python without pydicom installed (cleaned up immediately so find_spec("pydicom") stays
# exact across multi-file pytest collection; full .venv & PythonSlicer use real pydicom).
_INJECTED_PYDICOM_STUBS: List[str] = []
if importlib.util.find_spec("pydicom") is None and "pydicom" not in sys.modules:
    for _mod_name in ("pydicom", "pydicom.errors", "pydicom.multival"):
        _stub = types.ModuleType(_mod_name)
        _stub.__path__ = []  # type: ignore[attr-defined]
        _stub.__spec__ = importlib.machinery.ModuleSpec(_mod_name, loader=None, is_package=True)
        sys.modules[_mod_name] = _stub
        _INJECTED_PYDICOM_STUBS.append(_mod_name)
    sys.modules["pydicom.errors"].InvalidDicomError = Exception  # type: ignore[attr-defined]
    sys.modules["pydicom.multival"].MultiValue = list  # type: ignore[attr-defined]

try:
    import ImplantVNLib  # noqa: E402
    from ImplantVNLib.logic.crestal_depth_step import (  # noqa: E402
        CrestalDepthStepError,
        crestal_platform_depth_diagnostics,
    )
    from ImplantVNLib.logic.drill_key_step import (  # noqa: E402
        DrillKeyStepError,
        guided_mouth_opening_and_key_diagnostics,
    )
    from ImplantVNLib.logic.drill_sequence_qc_step import (  # noqa: E402
        DrillSequenceQCStepError,
        guided_osteotomy_sequence_diagnostics,
    )
    from ImplantVNLib.logic.mucosa_guide_step import (  # noqa: E402
        MucosaGuideStepError,
        mucosa_guide_seating_diagnostics,
    )
finally:
    for _mod_name in _INJECTED_PYDICOM_STUBS:
        sys.modules.pop(_mod_name, None)
import ivn  # noqa: E402
from ivn.crestal_depth_qc import (  # noqa: E402
    CrestalDepthQCError,
    CrestalDepthThresholds,
    CrestalPlatformDepthQC,
    CrestalPlatformSpec,
    evaluate_crestal_platform_depth_qc,
)
from ivn.drill_key_qc import (  # noqa: E402
    DrillKeyQCError,
    GuidedHandpieceStackSpec,
    GuidedMouthOpeningAndKeyQC,
    MouthOpeningClearanceThresholds,
    evaluate_guided_mouth_opening_and_key_qc,
)
from ivn.drill_sequence_qc import (  # noqa: E402
    DrillSequenceQCError,
    OsteotomyDrillStep,
    OsteotomySequenceQC,
    OsteotomySequenceThresholds,
    evaluate_guided_osteotomy_sequence_qc,
)
import ivn.frames as fr  # noqa: E402
from ivn.mesh_io import (  # noqa: E402
    MeshIOError,
    _validate_and_quantize_stl_float32,
    load_mesh,
    write_mesh,
    write_stl_binary,
)
from ivn.mesh_ops import (  # noqa: E402
    MeshOpsError,
    mesh_topology_report,
    taubin_smooth,
)
from ivn.mucosa_guide_qc import (  # noqa: E402
    MucosaGuideSeatingThresholds,
    evaluate_mucosa_guide_seating_qc,
)


# =============================================================================
# Shared Analytical Fixtures & W16 9-Pose SE(3) 1000 mm Generator
# =============================================================================

_BOX_FACES = np.array(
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

_QUAD_FACES = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)


def _w16_poses() -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """Exact 9 rigid SE(3) 1000 mm poses (||[600, 0, 800]|| == 1000 mm) from XA_VERIFY_MAIN_W16.md."""
    for idx in range(9):
        mat = np.eye(4, dtype=np.float64)
        if idx > 0:
            mat[:3, :3] = Rotation.from_rotvec(
                np.array([0.19, -0.36, 0.27], dtype=np.float64) * float(idx)
            ).as_matrix()
            mat[:3, 3] = np.array([600.0, 0.0, 800.0], dtype=np.float64)
        fr.assert_rigid(mat)
        yield idx, mat[:3, :3], mat[:3, 3]


def _box_verts(hx: float, hy: float, z_lo: float, z_hi: float) -> np.ndarray:
    return np.array(
        [[a, b, z] for z in (z_lo, z_hi) for a, b in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))],
        dtype=np.float64,
    )


def _unit_tet() -> Tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    return verts, faces


def _trapezoid_ridge_mesh(
    top_half_x: float,
    bot_half_x: float,
    half_y: float,
    z_top: float,
    z_bot: float,
) -> Tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [-bot_half_x, -half_y, z_bot],
            [bot_half_x, -half_y, z_bot],
            [bot_half_x, half_y, z_bot],
            [-bot_half_x, half_y, z_bot],
            [-top_half_x, -half_y, z_top],
            [top_half_x, -half_y, z_top],
            [top_half_x, half_y, z_top],
            [-top_half_x, half_y, z_top],
        ],
        dtype=np.float64,
    )
    return verts, _BOX_FACES.copy()


def _saddle_guide_mesh(
    inner_half_x: float,
    outer_half_x: float,
    half_y: float,
    z_roof_in: float,
    z_roof_out: float,
    z_flange_left: float,
    z_flange_right: float,
    y_center: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    prof = [
        (-outer_half_x, z_flange_left),
        (-inner_half_x, z_flange_left),
        (-inner_half_x, z_roof_in),
        (inner_half_x, z_roof_in),
        (inner_half_x, z_flange_right),
        (outer_half_x, z_flange_right),
        (outer_half_x, z_roof_out),
        (-outer_half_x, z_roof_out),
    ]
    n = len(prof)
    verts = [[x, y_center - half_y, z] for x, z in prof] + [[x, y_center + half_y, z] for x, z in prof]
    faces: List[List[int]] = []
    for k in range(n):
        kn = (k + 1) % n
        faces.append([k, n + kn, kn])
        faces.append([k, n + k, n + kn])
    for a, b, c in ((0, 1, 2), (0, 2, 7), (2, 3, 6), (2, 6, 7), (3, 4, 5), (3, 5, 6)):
        faces.append([a, b, c])
        faces.append([n + a, n + c, n + b])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _guide_thresholds(**overrides: float) -> MucosaGuideSeatingThresholds:
    params = {
        "min_relief_clearance_mm": 0.05,
        "max_relief_clearance_mm": 0.35,
        "max_mucosal_compression_mm": 0.05,
        "min_bearing_contact_area_mm2": 100.0,
        "max_flange_undercut_depth_mm": 0.50,
        "min_bearing_support_span_mm": 15.0,
    }
    params.update(overrides)
    return MucosaGuideSeatingThresholds(**params)


# =============================================================================
# 0. Worktree Hygiene, Python 3.9 AST, Zero Legacy Branding & Zero Regex Dupes
# =============================================================================


def test_00_worktree_hygiene_python39_ast_zero_branding_and_zero_regex_dupes() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(REPO_ROOT)

    prod_rel_paths = (
        "ivn/drill_key_qc.py",
        "slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py",
        "ivn/crestal_depth_qc.py",
        "slicer/ImplantVN/ImplantVNLib/logic/crestal_depth_step.py",
        "ivn/drill_sequence_qc.py",
        "slicer/ImplantVN/ImplantVNLib/logic/drill_sequence_qc_step.py",
        "ivn/mucosa_guide_qc.py",
        "slicer/ImplantVN/ImplantVNLib/logic/mucosa_guide_step.py",
        "ivn/mesh_ops.py",
        "ivn/mesh_io.py",
    )
    qc_no_re_paths = set(prod_rel_paths[:8])
    banned_tokens = (
        "ortho" + "planner",
        "aligner" + "studio",
        "clear" + "aligner",
        "invisa" + "lign",
    )

    all_checked = list(prod_rel_paths) + [
        "tests/test_v2_173_xa_main_w16_p0_qc_and_mesh_ops_hotfix.py",
    ]
    for rel in all_checked:
        fpath = REPO_ROOT / rel
        src = fpath.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 9))
        low = src.lower()
        for tok in banned_tokens:
            assert tok not in low, f"forbidden legacy branding in {rel}"
        if rel in qc_no_re_paths:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(alias.name != "re" for alias in node.names), rel
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "re", rel


# =============================================================================
# 1. P0-01: Drill-Key / Handpiece Solid Interior Containment & Open-Surface Scope
# =============================================================================


def test_01_p0_01_enclosed_drill_key_and_head_9_of_9_se3_1000mm_poses() -> None:
    thr = MouthOpeningClearanceThresholds(48.0, 2.0, 0.5, 15.0)
    cases = (
        ("key_only", 4.0, _box_verts(4.0, 4.0, 8.0, 12.0), -1.0, 3.0, True, False),
        ("key_and_head", 0.0, _box_verts(6.0, 6.0, 8.0, 45.0), -1.0, -5.0, True, True),
        (
            "shifted_enclosing_axis",
            0.0,
            _box_verts(6.0, 6.0, 8.0, 45.0) + np.array([5.0, 0.0, 0.0]),
            -1.0,
            -5.0,
            True,
            True,
        ),
        (
            "disjoint_clear_box",
            4.0,
            _box_verts(2.0, 2.0, 8.0, 12.0) + np.array([10.0, 0.0, 0.0]),
            5.0,
            5.0,
            False,
            False,
        ),
    )

    for pose_idx, rot, trans in _w16_poses():
        ax = tuple((-rot[:, 2]).tolist())
        plat = tuple(trans.tolist())
        for tag, stop_mm, v_local, exp_key, exp_hp, exp_key_ov, exp_hp_ov in cases:
            v_pose = v_local @ rot.T + trans
            spec = GuidedHandpieceStackSpec("R46", plat, ax, 9.0, 4.0, 2.0, 3.0, 20.0, 13.0, 5.0, stop_mm)
            qc = evaluate_guided_mouth_opening_and_key_qc(
                spec,
                thresholds=thr,
                adjacent_teeth_vertices_lps=v_pose,
                adjacent_teeth_faces=_BOX_FACES,
                key_approach_dir_lps=ax,
            )
            diag = guided_mouth_opening_and_key_diagnostics([qc], case_tag="W16-P0-01")

            assert qc.adjacent_mesh_scope == "closed_solid", (pose_idx, tag)
            assert qc.drill_key_solid_overlap is exp_key_ov, (pose_idx, tag)
            assert qc.handpiece_solid_overlap is exp_hp_ov, (pose_idx, tag)
            assert diag["any_drill_key_solid_overlap"] is exp_key_ov
            assert diag["any_handpiece_solid_overlap"] is exp_hp_ov
            assert diag["open_surface_only_site_ids"] == []

            if tag == "disjoint_clear_box":
                assert qc.status == "PASS" and qc.passed is True
                assert diag["passed"] is True and diag["overall_status"] == "PASS"
                assert qc.drill_key_min_clearance_mm == pytest.approx(5.0, abs=1e-11)
                assert qc.handpiece_min_clearance_mm == pytest.approx(math.hypot(3.0, 3.0), abs=1e-11)
            else:
                assert qc.status == "FAIL" and qc.passed is False, (pose_idx, tag)
                assert diag["passed"] is False and diag["overall_status"] == "FAIL"
                assert qc.drill_key_min_clearance_mm == pytest.approx(exp_key, abs=1e-11)
                assert qc.handpiece_min_clearance_mm == pytest.approx(exp_hp, abs=1e-11)
                assert "DRILL_KEY_ADJACENT_COLLISION" in qc.failure_reasons
                if exp_hp_ov:
                    assert "HANDPIECE_ADJACENT_COLLISION" in qc.failure_reasons
                else:
                    assert "HANDPIECE_ADJACENT_COLLISION" not in qc.failure_reasons


def test_02_p0_01_keyless_disk_containment_open_surface_scope_and_tamper_guards() -> None:
    # 1. Keyless sleeve top disk (drill_key_height_mm=0.0) enclosed inside solid tooth box
    #    MUST fail closed with DRILL_KEY_ADJACENT_COLLISION even when min_adjacent_tooth_clearance_mm=0.0!
    thr_zero = MouthOpeningClearanceThresholds(48.0, 2.0, 0.0, 15.0)
    spec_keyless = GuidedHandpieceStackSpec(
        "R46", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 9.0, 4.0, 0.0, 3.0, 20.0, 13.0, 5.0, 6.0
    )
    qc_keyless = evaluate_guided_mouth_opening_and_key_qc(
        spec_keyless,
        thresholds=thr_zero,
        adjacent_teeth_vertices_lps=_box_verts(4.0, 4.0, 8.0, 12.0),
        adjacent_teeth_faces=_BOX_FACES,
    )
    assert qc_keyless.status == "FAIL" and qc_keyless.passed is False
    assert qc_keyless.drill_key_solid_overlap is True
    assert qc_keyless.handpiece_solid_overlap is False
    assert "DRILL_KEY_ADJACENT_COLLISION" in qc_keyless.failure_reasons
    assert guided_mouth_opening_and_key_diagnostics([qc_keyless])["passed"] is False

    # 2. Open-surface-only adjacent mesh explicitly records open_surface_only scope;
    #    closed + open hybrid records mixed_closed_and_open AND still catches enclosed key!
    open_v = np.array([[6.0, -2.0, 9.0], [8.0, -2.0, 9.0], [8.0, 2.0, 9.0], [6.0, 2.0, 9.0]], dtype=np.float64)
    spec_std = GuidedHandpieceStackSpec(
        "R46", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 9.0, 4.0, 2.0, 3.0, 20.0, 13.0, 5.0, 4.0
    )
    qc_open = evaluate_guided_mouth_opening_and_key_qc(
        spec_std,
        thresholds=thr_zero,
        adjacent_teeth_vertices_lps=open_v,
        adjacent_teeth_faces=_QUAD_FACES,
    )
    assert qc_open.status == "PASS" and qc_open.adjacent_mesh_scope == "open_surface_only"
    diag_open = guided_mouth_opening_and_key_diagnostics([qc_open])
    assert diag_open["open_surface_only_site_ids"] == ["R46"]

    v_box = _box_verts(4.0, 4.0, 8.0, 12.0)
    v_hybrid = np.vstack([v_box, open_v + np.array([10.0, 0.0, 0.0])])
    f_hybrid = np.vstack([_BOX_FACES, _QUAD_FACES + len(v_box)])
    qc_hybrid = evaluate_guided_mouth_opening_and_key_qc(
        spec_std,
        thresholds=thr_zero,
        adjacent_teeth_vertices_lps=v_hybrid,
        adjacent_teeth_faces=f_hybrid,
    )
    assert qc_hybrid.status == "FAIL"
    assert qc_hybrid.adjacent_mesh_scope == "mixed_closed_and_open"
    assert qc_hybrid.drill_key_solid_overlap is True

    # 3. Forging drill_key_solid_overlap or adjacent_mesh_scope is rejected by .validate() and step diagnostics.
    forged_ov = copy.copy(qc_hybrid)
    object.__setattr__(forged_ov, "drill_key_solid_overlap", False)
    object.__setattr__(forged_ov, "drill_key_min_clearance_mm", 1.0)
    object.__setattr__(forged_ov, "passed", True)
    object.__setattr__(forged_ov, "status", "PASS")
    object.__setattr__(forged_ov, "failure_reasons", ())
    # Forging invalid scope or positive clearance with solid_overlap=True must fail closed!
    forged_bad_ov = copy.copy(qc_hybrid)
    object.__setattr__(forged_bad_ov, "drill_key_min_clearance_mm", 1.0)
    with pytest.raises(DrillKeyQCError):
        GuidedMouthOpeningAndKeyQC.validate(forged_bad_ov)
    with pytest.raises(DrillKeyStepError):
        guided_mouth_opening_and_key_diagnostics([forged_bad_ov])

    forged_scope = copy.copy(qc_open)
    object.__setattr__(forged_scope, "adjacent_mesh_scope", "not_evaluated")
    with pytest.raises(DrillKeyQCError):
        GuidedMouthOpeningAndKeyQC.validate(forged_scope)
    with pytest.raises(DrillKeyStepError):
        guided_mouth_opening_and_key_diagnostics([forged_scope])


# =============================================================================
# 2. P0-02 & P1-03: Crestal Zero-Arc Coverage UNKNOWN & Canonical Single case_id
# =============================================================================


def test_03_p0_02_and_p1_03_zero_arc_vertical_quad_unknown_and_mixed_case_id_rejected_9_of_9_poses() -> None:
    thr = CrestalDepthThresholds(0.0, 2.5, 0.0, 1.5, 2.5, 1.8)
    wall_safe_local = np.array(
        [[-10.0, 0.0, 0.5], [10.0, 0.0, 0.5], [10.0, 0.0, 1.5], [-10.0, 0.0, 1.5]],
        dtype=np.float64,
    )
    wall_viol_local = np.array(
        [[-10.0, 0.0, -0.8], [10.0, 0.0, -0.8], [10.0, 0.0, 1.2], [-10.0, 0.0, 1.2]],
        dtype=np.float64,
    )
    flat_quad = _box_verts(5.0, 5.0, 1.0, 2.0)[:4]

    for pose_idx, rot, trans in _w16_poses():
        ax = tuple((-rot[:, 2]).tolist())
        plat = tuple(trans.tolist())
        spec_46 = CrestalPlatformSpec("R46", plat, ax, 2.0)
        spec_47 = CrestalPlatformSpec("R47", plat, ax, 2.0)

        # P0-02(a): Vertical quad with 2 triangle hits but 0.0 circumferential arc coverage -> UNKNOWN + None mean!
        qc_wall = evaluate_crestal_platform_depth_qc(
            spec_46, wall_safe_local @ rot.T + trans, _QUAD_FACES, thresholds=thr, case_id="CASE-A"
        )
        assert qc_wall.status == "UNKNOWN" and qc_wall.passed is False, pose_idx
        assert qc_wall.n_crest_triangles_hit == 2
        assert qc_wall.perimeter_coverage_fraction == 0.0
        assert qc_wall.mean_subcrestal_depth_mm is None
        assert qc_wall.min_subcrestal_depth_mm == pytest.approx(0.5, abs=1e-10)
        assert qc_wall.max_subcrestal_depth_mm == pytest.approx(1.5, abs=1e-10)
        assert qc_wall.failure_reasons == ("NO_CRESTAL_SURFACE_COVERAGE",)

        diag_wall = crestal_platform_depth_diagnostics([qc_wall], case_tag="TAG-A")
        assert diag_wall["passed"] is False and diag_wall["overall_status"] == "UNKNOWN"
        assert diag_wall["sites"][0]["mean_subcrestal_depth_mm"] is None

        # P0-02(b): Zero-arc vertical wall WITH witnessed local exposure violation -> FAIL + None mean!
        qc_viol = evaluate_crestal_platform_depth_qc(
            spec_46, wall_viol_local @ rot.T + trans, _QUAD_FACES, thresholds=thr, case_id="CASE-A"
        )
        assert qc_viol.status == "FAIL" and qc_viol.passed is False
        assert qc_viol.perimeter_coverage_fraction == 0.0
        assert qc_viol.mean_subcrestal_depth_mm is None
        assert "CRESTAL_EXPOSURE_EXCEEDED" in qc_viol.failure_reasons
        assert "NO_CRESTAL_SURFACE_COVERAGE" in qc_viol.failure_reasons
        assert crestal_platform_depth_diagnostics([qc_viol])["overall_status"] == "FAIL"

        # P1-03: Same canonical case_id across sites with distinct display case_tag -> PASS;
        #        mixed CASE-A + CASE-B (or NFKC fullwidth spoof) -> CrestalDepthStepError (0 echo)!
        qc_a46 = evaluate_crestal_platform_depth_qc(
            spec_46, flat_quad @ rot.T + trans, _QUAD_FACES, thresholds=thr, case_id="CASE-A"
        )
        qc_a47 = evaluate_crestal_platform_depth_qc(
            spec_47, flat_quad @ rot.T + trans, _QUAD_FACES, thresholds=thr, case_id="CASE-A"
        )
        qc_b47 = evaluate_crestal_platform_depth_qc(
            spec_47, flat_quad @ rot.T + trans, _QUAD_FACES, thresholds=thr, case_id="CASE-B"
        )
        qc_fw47 = evaluate_crestal_platform_depth_qc(
            spec_47, flat_quad @ rot.T + trans, _QUAD_FACES, thresholds=thr, case_id="\uff23\uff21\uff33\uff25-\uff21"
        )

        diag_same = crestal_platform_depth_diagnostics([qc_a46, qc_a47], case_tag="DISPLAY-TAG")
        assert diag_same["passed"] is True
        assert diag_same["case_id"] == "CASE-A"
        assert diag_same["case_tag"] == "DISPLAY-TAG"
        assert diag_same["n_passed"] == 2

        for bad_second in (qc_b47, qc_fw47):
            with pytest.raises(CrestalDepthStepError) as exc_mix:
                crestal_platform_depth_diagnostics([qc_a46, bad_second], case_tag="CASE-A")
            msg = str(exc_mix.value)
            assert "CASE-A" not in msg and "CASE-B" not in msg and "\uff23" not in msg

    # Tamper checks on P0-02 invariants: forging mean_subcrestal_depth_mm or PASS with 0.0 coverage fails closed.
    forged_mean = copy.copy(qc_wall)
    object.__setattr__(forged_mean, "mean_subcrestal_depth_mm", 1.0)
    object.__setattr__(forged_mean, "status", "PASS")
    object.__setattr__(forged_mean, "passed", True)
    object.__setattr__(forged_mean, "failure_reasons", ())
    with pytest.raises(CrestalDepthQCError):
        CrestalPlatformDepthQC.validate(forged_mean)
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics([forged_mean])


# =============================================================================
# 3. P0-03: Drill Sequence Required Apical Reach & Apical Non-CS Diameter Grid
# =============================================================================


def test_04_p0_03_incomplete_depth_short_sequence_csk_apical_spoof_and_min_target_depth() -> None:
    thr = OsteotomySequenceThresholds(0.8, 0.5, 0.2, 0.05, 0.25, 0.1, 1200.0, True)

    # 1. Exact W16 repro: single 0.5 mm step (Ø3.8) on 4 x 10 mm plan MUST FAIL;
    #    10.0 mm PASSES; 10.01 mm FAILS (exceeds ceiling).
    qc_short = evaluate_guided_osteotomy_sequence_qc(
        [OsteotomyDrillStep(1, "FINAL-38", 3.8, 0.5, 4.0, 500.0, True, 0.12)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=thr,
    )
    assert qc_short.status == "FAIL" and qc_short.passed is False
    assert qc_short.target_depth_passed is False
    assert qc_short.target_depth_reach_passed is False
    assert qc_short.target_depth_ceiling_passed is True
    assert qc_short.final_diameter_passed is False
    assert qc_short.final_diameter_mm is None
    assert qc_short.min_required_depth_mm == 10.0
    assert qc_short.failure_reasons == ("FINAL_DIAMETER_OUT_OF_RANGE",)
    diag_short = guided_osteotomy_sequence_diagnostics([qc_short])
    assert diag_short["passed"] is False and diag_short["overall_status"] == "FAIL"

    qc_exact = evaluate_guided_osteotomy_sequence_qc(
        [OsteotomyDrillStep(1, "FINAL-38", 3.8, 10.0, 4.0, 500.0, True, 0.12)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=thr,
    )
    assert qc_exact.status == "PASS" and qc_exact.passed is True
    assert qc_exact.target_depth_passed is True and qc_exact.final_diameter_mm == 3.8
    assert guided_osteotomy_sequence_diagnostics([qc_exact])["passed"] is True

    qc_over = evaluate_guided_osteotomy_sequence_qc(
        [OsteotomyDrillStep(1, "FINAL-38", 3.8, 10.01, 4.0, 500.0, True, 0.12)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=thr,
    )
    assert qc_over.status == "FAIL" and qc_over.passed is False
    assert qc_over.target_depth_ceiling_passed is False and qc_over.target_depth_reach_passed is True
    assert qc_over.target_depth_passed is False
    assert qc_over.failure_reasons == ("TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET",)
    assert guided_osteotomy_sequence_diagnostics([qc_over])["passed"] is False

    # 2. Full-depth countersink after pilot CANNOT certify apical non-countersink diameter!
    qc_csk_spoof = evaluate_guided_osteotomy_sequence_qc(
        [
            OsteotomyDrillStep(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.12),
            OsteotomyDrillStep(2, "CSK-38", 3.8, 10.0, 4.0, 500.0, True, 0.12, is_countersink=True),
        ],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=OsteotomySequenceThresholds(2.0, 0.5, 0.2, 0.05, 0.25, 0.1, 1200.0, True),
    )
    assert qc_csk_spoof.passed is False
    assert qc_csk_spoof.final_diameter_passed is False
    assert "FINAL_DIAMETER_OUT_OF_RANGE" in qc_csk_spoof.failure_reasons

    # 3. Valid pilot overdrill (10.5 mm) + body final drill at planned implant length (10.0 mm) PASSES,
    #    whereas explicit min_target_depth_mm=10.5 FAILS when final drill stops at 10.0 mm!
    steps_pilot_over = [
        OsteotomyDrillStep(1, "PILOT-20", 2.0, 10.5, 2.2, 800.0, True, 0.12),
        OsteotomyDrillStep(2, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.12),
        OsteotomyDrillStep(3, "FINAL-36", 3.6, 10.0, 3.8, 600.0, True, 0.12),
    ]
    qc_pilot_over = evaluate_guided_osteotomy_sequence_qc(
        steps_pilot_over,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=thr,
    )
    assert qc_pilot_over.passed is True and qc_pilot_over.final_diameter_mm == 3.6
    assert guided_osteotomy_sequence_diagnostics([qc_pilot_over])["passed"] is True

    qc_explicit_miss = evaluate_guided_osteotomy_sequence_qc(
        steps_pilot_over,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=thr,
        min_target_depth_mm=10.5,
    )
    assert qc_explicit_miss.passed is False
    assert qc_explicit_miss.final_diameter_mm == 2.0
    assert qc_explicit_miss.final_diameter_passed is False
    assert guided_osteotomy_sequence_diagnostics([qc_explicit_miss])["passed"] is False

    for bad_min_d in (0.0, -1.0, 10.6, True, float("nan"), float("inf")):
        with pytest.raises(DrillSequenceQCError):
            evaluate_guided_osteotomy_sequence_qc(
                steps_pilot_over,
                planned_implant_diameter_mm=4.0,
                planned_implant_length_mm=10.0,
                max_apical_overdrill_allowance_mm=0.5,
                thresholds=thr,
                min_target_depth_mm=bad_min_d,  # type: ignore[arg-type]
            )

    # 4. Tampering min_required_depth_mm on qc_short to 0.5 mm fails closed in .validate() & diagnostics.
    forged_req = copy.copy(qc_short)
    object.__setattr__(forged_req, "min_required_depth_mm", 0.5)
    with pytest.raises(DrillSequenceQCError):
        OsteotomySequenceQC.validate(forged_req)
    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics([forged_req])


# =============================================================================
# 4. P0-04: Mucosa Guide Lateral Flange Footprint Clipping & Zero 16-Height Cap
# =============================================================================


def test_05_p0_04_short_flange_16mm_and_bottom_20mm_across_9_of_9_se3_1000mm_poses() -> None:
    v_sup, f_sup = _trapezoid_ridge_mesh(10.0, 8.0, 20.0, 0.0, -5.0)
    thr = _guide_thresholds()

    for pose_idx, rot, trans in _w16_poses():
        ax = rot[:, 2]
        vs_pose = v_sup @ rot.T + trans
        for half_y, z_flange, exp_depth in (
            (4.0, -4.0, 1.6),
            (4.0, -5.0, 2.0),
            (21.0, -4.0, 1.6),
        ):
            v_g, f_g = _saddle_guide_mesh(10.3, 11.0, half_y, 0.2, 2.0, z_flange, z_flange)
            qc = evaluate_mucosa_guide_seating_qc(
                v_g @ rot.T + trans, f_g, vs_pose, f_sup, ax, thresholds=thr
            )
            diag = mucosa_guide_seating_diagnostics(qc, case_tag="W16-P0-04")
            assert qc.status == "FAIL" and qc.passed is False, (pose_idx, half_y, z_flange)
            assert diag["passed"] is False and diag["status"] == "FAIL"
            assert qc.max_flange_undercut_depth_mm == pytest.approx(exp_depth, abs=1e-10), (
                pose_idx,
                half_y,
                z_flange,
                qc.max_flange_undercut_depth_mm,
            )
            assert diag["metrics"]["max_flange_undercut_depth_mm"] == pytest.approx(exp_depth, abs=1e-10)
            assert "FLANGE_UNDERCUT_EXCEEDED" in qc.failure_reasons


def test_06_p0_04_off_center_short_flange_and_over_16_distinct_flange_heights() -> None:
    v_sup, f_sup = _trapezoid_ridge_mesh(10.0, 8.0, 20.0, 0.0, -5.0)
    thr = _guide_thresholds(min_bearing_contact_area_mm2=50.0, min_bearing_support_span_mm=5.0)

    # 1. Off-center short guide y in [7.0, 13.0] (support midpoint y=0 ray completely misses guide!)
    v_off, f_off = _saddle_guide_mesh(10.3, 11.0, 3.0, 0.2, 2.0, -3.5, -3.5, y_center=10.0)
    for pose_idx, rot, trans in _w16_poses():
        qc_off = evaluate_mucosa_guide_seating_qc(
            v_off @ rot.T + trans, f_off, v_sup @ rot.T + trans, f_sup, rot[:, 2], thresholds=thr
        )
        # At z = -3.5 on 5 mm wall of 2.0 mm total undercut: 2.0 * (3.5 / 5.0) = 1.40 mm exact!
        assert qc_off.status == "FAIL", pose_idx
        assert qc_off.max_flange_undercut_depth_mm == pytest.approx(1.40, abs=1e-10)

    # 2. Guide with 22 distinct disjoint flange tabs along Y (depths -0.2 .. -4.4 mm), where the
    #    deepest tab (#22 at z = -4.4 mm -> 1.76 mm undercut) exceeds the old 16-height truncation!
    vg_parts: List[np.ndarray] = []
    fg_parts: List[np.ndarray] = []
    for k in range(22):
        yc = -18.0 + 1.6 * float(k)
        zf = -0.2 * float(k + 1)  # k=21 -> zf = -4.4 -> undercut = 0.4 * 4.4 = 1.76 mm
        vk, fk = _saddle_guide_mesh(10.3, 11.0, 0.5, 0.2, 2.0, zf, zf, y_center=yc)
        fg_parts.append(fk + sum(len(p) for p in vg_parts))
        vg_parts.append(vk)
    v_22 = np.vstack(vg_parts)
    f_22 = np.vstack(fg_parts)
    qc_22 = evaluate_mucosa_guide_seating_qc(v_22, f_22, v_sup, f_sup, (0.0, 0.0, 1.0), thresholds=thr)
    assert qc_22.status == "FAIL"
    assert qc_22.max_flange_undercut_depth_mm == pytest.approx(1.76, abs=1e-10)


# =============================================================================
# 5. P1-06: Per-Component Taubin Smoothing Signed-Volume Tracking Across Iterations
# =============================================================================


def test_07_p1_06_taubin_smooth_per_component_volume_collapse_rejected_9_of_9_poses() -> None:
    tv, tf = _unit_tet()
    cube_v = _box_verts(1.0, 1.0, 0.0, 2.0)  # volume = +8.0 mm^3 >> unit tet (+1/6 mm^3)
    open_v = np.array([[10.0, 0.0, 0.0], [14.0, 0.0, 0.0], [14.0, 4.0, 0.0], [10.0, 4.0, 0.0]], dtype=np.float64)

    v_closed_mix = np.vstack([cube_v, tv + np.array([5.0, 0.0, 0.0])])
    f_closed_mix = np.vstack([_BOX_FACES, tf + len(cube_v)])

    v_open_mix = np.vstack([open_v, tv + np.array([5.0, 0.0, 0.0])])
    f_open_mix = np.vstack([_QUAD_FACES, tf + len(open_v)])

    for pose_idx, rot, trans in _w16_poses():
        vc_pose = v_closed_mix @ rot.T + trans
        vo_pose = v_open_mix @ rot.T + trans

        # 1 iteration (inverts tet negative while global sum stays ~+7.999 > 0) AND
        # 2 iterations (even-iteration bounce-back after iter-1 inversion) MUST both raise MeshOpsError!
        for iters in (1, 2):
            with pytest.raises(MeshOpsError):
                taubin_smooth(
                    vc_pose,
                    f_closed_mix,
                    iterations=iters,
                    lam=0.8,
                    mu=-0.85,
                    fixed_vertices=list(range(8)),
                )
            with pytest.raises(MeshOpsError):
                taubin_smooth(
                    vo_pose,
                    f_open_mix,
                    iterations=iters,
                    lam=0.8,
                    mu=-0.85,
                    fixed_vertices=list(range(4)),
                )

        # Positive control: gentle Taubin passband (lam=0.1, mu=-0.105) preserves positive volume on both solids.
        res_ok = taubin_smooth(vc_pose, f_closed_mix, iterations=2, lam=0.1, mu=-0.105)
        assert res_ok.volume_after is not None and res_ok.volume_after > 0.0, pose_idx
        tet_rep = mesh_topology_report(res_ok.vertices[8:], tf)
        assert tet_rep.signed_volume is not None and tet_rep.signed_volume > 0.0


# =============================================================================
# 6. P2-01: Strict STL Float32 Quantization Welded-Topology Verification
# =============================================================================


def test_08_p2_01_stl_float32_sub_ulp_vertex_merge_and_nonmanifold_weld_rejected(tmp_path: Path) -> None:
    v_pair = np.vstack(
        [
            _box_verts(1.0, 1.0, 0.0, 2.0) + np.array([-1.0, 0.0, 0.0]),
            _box_verts(1.0, 1.0, 0.0, 2.0) + np.array([1.00002, 0.0, 0.0]),
        ]
    )
    f_pair = np.vstack([_BOX_FACES, _BOX_FACES + 8])

    # 1. At origin, 0.0 and 0.00002 remain distinct in float32 -> 16 welded vertices, 0 non-manifold edges!
    tri0, _ = _validate_and_quantize_stl_float32(v_pair, f_pair, strict=True)
    u0, idx0 = np.unique(tri0.reshape(-1, 3), axis=0, return_inverse=True)
    rep0 = mesh_topology_report(u0, idx0.reshape(-1, 3))
    assert len(u0) == 16
    assert rep0.n_nonmanifold_edges == 0
    assert rep0.is_closed_manifold is True

    stl_origin = tmp_path / "pair_origin.stl"
    assert write_mesh(stl_origin, v_pair, f_pair, strict=True) == 24
    lv0, lf0 = load_mesh(stl_origin, strict=True)
    assert len(lv0) == 16 and mesh_topology_report(lv0, lf0).is_closed_manifold is True

    # 2. Shifted to (600, 0, 800), float32 ULP (~6.1e-5 mm) welds 600.0 and 600.00002 together ->
    #    MUST fail closed in _validate_and_quantize_stl_float32, write_mesh(.stl, strict=True), and write_stl_binary!
    far_shift = np.array([600.0, 0.0, 800.0], dtype=np.float64)
    v_far = v_pair + far_shift
    with pytest.raises(MeshIOError):
        _validate_and_quantize_stl_float32(v_far, f_pair, strict=True)

    stl_far = tmp_path / "pair_far.stl"
    with pytest.raises(MeshIOError):
        write_mesh(stl_far, v_far, f_pair, strict=True)
    assert not stl_far.exists()

    with pytest.raises(MeshIOError):
        write_stl_binary(stl_far, v_far, f_pair, strict=True)
    assert not stl_far.exists()

    # Unwelded 72-vertex STL-soup representation at (600, 0, 800) ALSO fails closed under strict=True!
    v_soup_far = v_far[f_pair.ravel()]
    f_soup = np.arange(len(v_soup_far), dtype=np.int64).reshape(-1, 3)
    with pytest.raises(MeshIOError):
        _validate_and_quantize_stl_float32(v_soup_far, f_soup, strict=True)

    # 3. Exact float64 formats (PLY / OBJ) preserve all 16 distinct vertices & closed manifold topology at (600, 0, 800)!
    for ext in (".ply", ".obj"):
        exact_out = tmp_path / f"pair_far{ext}"
        assert write_mesh(exact_out, v_far, f_pair, strict=True) == 24
        lv, lf = load_mesh(exact_out, strict=True)
        rep = mesh_topology_report(lv, lf)
        assert len(lv) == 16 and rep.n_nonmanifold_edges == 0 and rep.is_closed_manifold is True


# =============================================================================
# 7. Real Anonymized Demo Bundles (`real_lower` & `real_upper`) Smoke Entry
# =============================================================================


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (
            cand / "real_upper" / "manifest.json"
        ).is_file():
            return cand
    return None


@pytest.mark.parametrize(("case_key", "site_id"), [("real_lower", "R46"), ("real_upper", "R16")])
def test_09_real_lower_and_real_upper_hotfix_smoke(case_key: str, site_id: str) -> None:
    bundles_dir = _find_demo_bundles_dir()
    if bundles_dir is None:
        pytest.skip("real_lower/real_upper demo bundles not available in isolated sandbox")

    from ImplantVNLib.logic.real_sample import load_real_bundle

    bundle = load_real_bundle(bundles_dir / case_key)
    ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
    v_ios = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    f_ios = np.asarray(ios_mesh.faces, dtype=np.int64)
    assert len(v_ios) > 100 and len(f_ios) > 100

    # Verify strict/non-strict mesh topology & drill-sequence reach QC on real clinical bundle metadata.
    rep = mesh_topology_report(v_ios, f_ios)
    assert rep.n_faces == len(f_ios)

    thr_seq = OsteotomySequenceThresholds(0.8, 0.5, 0.2, 0.05, 0.25, 0.1, 1200.0, True)
    qc_seq_ok = evaluate_guided_osteotomy_sequence_qc(
        [
            OsteotomyDrillStep(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            OsteotomyDrillStep(2, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
            OsteotomyDrillStep(3, "FINAL-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
        ],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=thr_seq,
        site_id=f"{case_key}_{site_id}",
    )
    diag_seq = guided_osteotomy_sequence_diagnostics([qc_seq_ok], case_tag=case_key)
    assert diag_seq["passed"] is True
    json.dumps(diag_seq, allow_nan=False)


# =============================================================================
# 8. AUDIT_V2173 R2 Mandatory Closures (P0-1, P0-2, P0-3, P1-1, P1-2, P2-1)
# =============================================================================


def _rect_box_verts(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> np.ndarray:
    return np.array(
        [[a, b, z] for z in (z0, z1) for a, b in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))],
        dtype=np.float64,
    )


def test_10_audit_v2173_p0_1_keyless_disk_solid_penetration_9_of_9_poses() -> None:
    """AUDIT_V2173 P0-1: Keyless disk (k_h == 0.0 and ultra-thin <= 2e-12 mm) penetrating closed tooth
    solids (enclosed, rim-tangent inside, bisecting, center-edge, piercing, horizontal-crease diamond)
    MUST fail closed with drill_key_solid_overlap=True across 9/9 SE(3) 1000 mm poses, while outside
    tangencies remain drill_key_solid_overlap=False."""
    thr_zero = MouthOpeningClearanceThresholds(48.0, 2.0, 0.0, 15.0)
    thr_half = MouthOpeningClearanceThresholds(48.0, 2.0, 0.5, 15.0)

    pen_solids = {
        "enclosed": (_rect_box_verts(-4.0, 4.0, -4.0, 4.0, 8.0, 12.0), _BOX_FACES),
        "rim_tangent_inside": (_rect_box_verts(-3.0, 5.0, -4.0, 4.0, 8.0, 12.0), _BOX_FACES),
        "bisecting": (_rect_box_verts(-2.0, 6.0, -4.0, 4.0, 8.0, 12.0), _BOX_FACES),
        "center_boundary": (_rect_box_verts(0.0, 5.0, -4.0, 4.0, 8.0, 12.0), _BOX_FACES),
        "piercing": (_rect_box_verts(1.0, 5.0, -4.0, 4.0, 8.0, 12.0), _BOX_FACES),
    }

    # Horizontal-crease diamond prism whose faces meet strictly along z = 9.0 (no face strictly straddles z = 9.0).
    prof_dia = [(1.0, 9.0), (3.0, 8.0), (5.0, 9.0), (3.0, 10.0)]
    v_dia = np.array(
        [[x, -4.0, z] for x, z in prof_dia] + [[x, 4.0, z] for x, z in prof_dia],
        dtype=np.float64,
    )
    f_dia = np.array(
        [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]
        + [[k, 4 + (k + 1) % 4, (k + 1) % 4] for k in range(4)]
        + [[k, 4 + k, 4 + (k + 1) % 4] for k in range(4)],
        dtype=np.int64,
    )
    pen_solids["horizontal_crease_diamond"] = (v_dia, f_dia)

    for key_h in (0.0, 1e-13, 2e-12):
        for label, (v_solid, f_solid) in pen_solids.items():
            for pose_idx, rot, trans in _w16_poses():
                spec = GuidedHandpieceStackSpec(
                    "R46",
                    tuple(float(x) for x in trans),
                    tuple(float(x) for x in (rot @ np.array([0.0, 0.0, -1.0]))),
                    9.0,
                    4.0,
                    key_h,
                    3.0,
                    20.0,
                    13.0,
                    5.0,
                    6.0,
                )
                v_pose = v_solid @ rot.T + trans
                qc0 = evaluate_guided_mouth_opening_and_key_qc(
                    spec,
                    thresholds=thr_zero,
                    adjacent_teeth_vertices_lps=v_pose,
                    adjacent_teeth_faces=f_solid,
                )
                assert qc0.status == "FAIL" and qc0.passed is False, (key_h, label, pose_idx)
                assert qc0.drill_key_solid_overlap is True, (key_h, label, pose_idx)
                assert "DRILL_KEY_ADJACENT_COLLISION" in qc0.failure_reasons
                diag0 = guided_mouth_opening_and_key_diagnostics([qc0])
                assert diag0["passed"] is False and diag0["any_drill_key_solid_overlap"] is True

                qc5 = evaluate_guided_mouth_opening_and_key_qc(
                    spec,
                    thresholds=thr_half,
                    adjacent_teeth_vertices_lps=v_pose,
                    adjacent_teeth_faces=f_solid,
                )
                assert qc5.drill_key_solid_overlap is True
                assert guided_mouth_opening_and_key_diagnostics([qc5])["any_drill_key_solid_overlap"] is True

    # Outside-touching controls (rim-tangent exterior & resting coplanar on top) must NOT claim solid overlap.
    outside_controls = (
        ("rim_tangent_outside", _rect_box_verts(3.0, 5.0, -4.0, 4.0, 8.0, 12.0)),
        ("top_plane_touch", _rect_box_verts(-4.0, 4.0, -4.0, 4.0, 9.0, 12.0)),
    )
    for label, v_out in outside_controls:
        for pose_idx, rot, trans in _w16_poses():
            spec = GuidedHandpieceStackSpec(
                "R46",
                tuple(float(x) for x in trans),
                tuple(float(x) for x in (rot @ np.array([0.0, 0.0, -1.0]))),
                9.0,
                4.0,
                0.0,
                3.0,
                20.0,
                13.0,
                5.0,
                6.0,
            )
            qc_out = evaluate_guided_mouth_opening_and_key_qc(
                spec,
                thresholds=thr_zero,
                adjacent_teeth_vertices_lps=v_out @ rot.T + trans,
                adjacent_teeth_faces=_BOX_FACES,
            )
            assert qc_out.drill_key_solid_overlap is False and qc_out.status == "PASS", (label, pose_idx)


def test_11_audit_v2173_p0_2_hugging_guide_outer_cusp_swath_9_of_9_poses() -> None:
    """AUDIT_V2173 P0-2: Support forward strip must be bounded by support mesh extent (never guide AABB),
    catching 4.000 mm protruding outer cusp overhang across ALL 9/9 SE(3) 1000 mm poses including Pose 0."""
    v_sup = np.array(
        [
            [8.0, -20.0, -5.0],
            [8.0, 20.0, -5.0],
            [8.0, 20.0, -1.0],
            [8.0, -20.0, -1.0],
            [10.0, -20.0, -1.0],
            [10.0, 2.1, -1.0],
            [10.0, 2.6, -1.0],
            [10.0, 20.0, -1.0],
            [12.0, 2.37, -0.5],
            [10.0, -20.0, 0.0],
            [10.0, 2.1, 0.0],
            [10.0, 2.6, 0.0],
            [10.0, 20.0, 0.0],
            [-10.0, -20.0, 0.0],
            [-10.0, 20.0, 0.0],
        ],
        dtype=np.float64,
    )
    f_sup = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [3, 2, 7],
            [3, 7, 6],
            [3, 6, 5],
            [3, 5, 4],
            [4, 5, 10],
            [4, 10, 9],
            [6, 7, 12],
            [6, 12, 11],
            [5, 6, 8],
            [6, 11, 8],
            [11, 10, 8],
            [10, 5, 8],
            [13, 9, 10],
            [13, 10, 11],
            [13, 11, 12],
            [13, 12, 14],
        ],
        dtype=np.int64,
    )
    v_guide = np.array(
        [
            [-9.5, -4.0, 0.2],
            [9.5, -4.0, 0.2],
            [9.5, 4.0, 0.2],
            [-9.5, 4.0, 0.2],
            [9.0, -4.0, -4.0],
            [9.0, 4.0, -4.0],
            [9.0, 4.0, -1.2],
            [9.0, -4.0, -1.2],
        ],
        dtype=np.float64,
    )
    f_guide = np.array([[0, 2, 1], [0, 3, 2], [4, 6, 5], [4, 7, 6]], dtype=np.int64)
    thr = MucosaGuideSeatingThresholds(0.05, 0.35, 0.05, 50.0, 3.0, 5.0)

    for pose_idx, rot, trans in _w16_poses():
        qc = evaluate_mucosa_guide_seating_qc(
            v_guide @ rot.T + trans,
            f_guide,
            v_sup @ rot.T + trans,
            f_sup,
            rot[:, 2],
            thresholds=thr,
            guide_id=f"GDE-P02-{pose_idx}",
        )
        assert qc.status == "FAIL" and qc.passed is False, (pose_idx, qc)
        assert qc.max_flange_undercut_depth_mm == pytest.approx(4.0, abs=1e-6), (pose_idx, qc)
        assert "FLANGE_UNDERCUT_EXCEEDED" in qc.failure_reasons
        diag = mucosa_guide_seating_diagnostics(qc, case_tag=f"P02-{pose_idx}")
        assert diag["passed"] is False and diag["status"] == "FAIL"


def test_12_audit_v2173_p0_3_closed_hourglass_exostosis_ridge_9_of_9_poses() -> None:
    """AUDIT_V2173 P0-3: Closed 2-manifold hourglass/exostosis ridge (horizontal undercut step meeting a
    gently flared lower wall with n_z > 1e-6) MUST fail with exact ~2.0 mm overhang across 9/9 SE(3) poses,
    while non-overhung flared ridges remain 0.0 mm PASS."""
    prof = [
        (-8.05, -5.0),
        (8.05, -5.0),
        (8.0, -1.0),
        (10.0, -1.0),
        (10.0, 0.0),
        (-10.0, 0.0),
        (-10.0, -1.0),
        (-8.0, -1.0),
    ]
    n = len(prof)
    v_hg = np.array([[x, -20.0, z] for x, z in prof] + [[x, 20.0, z] for x, z in prof], dtype=np.float64)
    cap = [(0, 1, 2), (0, 2, 7), (7, 2, 4), (7, 4, 5), (7, 5, 6), (2, 3, 4)]
    f_hg = np.array(
        cap
        + [[k, n + (k + 1) % n, (k + 1) % n] for k in range(n)]
        + [[k, n + k, n + (k + 1) % n] for k in range(n)]
        + [[n + a, n + c, n + b] for a, b, c in cap],
        dtype=np.int64,
    )
    vg_s, fg_s = _saddle_guide_mesh(10.3, 11.0, 4.0, 0.2, 2.0, -4.0, -4.0)
    thr = MucosaGuideSeatingThresholds(0.05, 0.35, 0.05, 50.0, 0.5, 5.0)

    for pose_idx, rot, trans in _w16_poses():
        qc = evaluate_mucosa_guide_seating_qc(
            vg_s @ rot.T + trans,
            fg_s,
            v_hg @ rot.T + trans,
            f_hg,
            rot[:, 2],
            thresholds=thr,
            guide_id=f"GDE-P03-{pose_idx}",
        )
        assert qc.status == "FAIL" and qc.passed is False, (pose_idx, qc)
        assert qc.max_flange_undercut_depth_mm == pytest.approx(2.0, abs=1e-6), (pose_idx, qc)
        assert "FLANGE_UNDERCUT_EXCEEDED" in qc.failure_reasons
        diag = mucosa_guide_seating_diagnostics(qc, case_tag=f"P03-{pose_idx}")
        assert diag["passed"] is False and diag["status"] == "FAIL"

    # Non-overhung positively flared ridge control must stay 0.0 mm PASS.
    v_flared, f_flared = _trapezoid_ridge_mesh(10.0, 10.5, 20.0, 0.0, -4.0)
    vg_fl, fg_fl = _saddle_guide_mesh(10.8, 11.5, 4.0, 0.2, 2.0, -4.0, -4.0)
    qc_ok = evaluate_mucosa_guide_seating_qc(
        vg_fl,
        fg_fl,
        v_flared,
        f_flared,
        (0.0, 0.0, 1.0),
        thresholds=MucosaGuideSeatingThresholds(0.05, 5.0, 0.05, 50.0, 0.01, 5.0),
    )
    assert qc_ok.status == "PASS" and qc_ok.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)


def test_13_audit_v2173_p1_1_stl_float32_vertex_permutation_alignment(tmp_path: Path) -> None:
    """AUDIT_V2173 P1-1: Welded closed-component volume check must use index-aligned v64_u.astype(float32),
    accepting 20/20 clean small-angle rotated STL-soup cubes, split-normal-seam cubes, and indexed-cube +
    open-patch meshes at (600, 0, 800) while still rejecting two 0.00002 mm-apart colliding cubes."""
    bv = _box_verts(1.0, 1.0, 0.0, 2.0)
    far_shift = np.array([600.0, 0.0, 800.0], dtype=np.float64)

    # 1. All 20/20 clean small-angle (5e-5..1e-3 deg) rotated 2 mm STL-soup cubes at (600, 0, 800) PASS.
    for k in range(20):
        ang_deg = 5e-5 + (1e-3 - 5e-5) * (float(k) / 19.0)
        rot = Rotation.from_euler("z", ang_deg, degrees=True).as_matrix()
        vc = bv @ rot.T + far_shift
        v_soup = vc[_BOX_FACES.ravel()]
        f_soup = np.arange(len(v_soup), dtype=np.int64).reshape(-1, 3)
        _validate_and_quantize_stl_float32(v_soup, f_soup, strict=True)
        if k in (0, 5, 19):
            out_stl = tmp_path / f"clean_rot_{k}.stl"
            assert write_mesh(out_stl, v_soup, f_soup, strict=True) == 12
            lv, lf = load_mesh(out_stl, strict=True)
            assert len(lv) == 8 and mesh_topology_report(lv, lf).is_closed_manifold is True

    # 2. Clean closed cube with a single split-normal/UV-seam edge at (600, 0, 800) PASSES.
    vc1 = bv @ Rotation.from_euler("z", 1e-4, degrees=True).as_matrix().T + far_shift
    v_seam = np.vstack([vc1, vc1[0:1], vc1[4:5]])
    f_seam = _BOX_FACES.copy()
    f_seam[8, 0] = 8
    f_seam[8, 1] = 9
    f_seam[9, 0] = 8
    _validate_and_quantize_stl_float32(v_seam, f_seam, strict=True)
    seam_stl = tmp_path / "seam_cube.stl"
    assert write_stl_binary(seam_stl, v_seam, f_seam, strict=True) == 12

    # 3. Clean indexed closed cube paired with a separate 4-face open patch at (600, 0, 800) PASSES.
    v_patch = np.array(
        [[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [12.0, 2.0, 0.0], [10.0, 2.0, 0.0], [11.0, 1.0, 0.5]],
        dtype=np.float64,
    ) + far_shift
    f_patch = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int64)
    v_mix = np.vstack([vc1, v_patch])
    f_mix = np.vstack([_BOX_FACES, f_patch + len(vc1)])
    _validate_and_quantize_stl_float32(v_mix, f_mix, strict=True)

    # 4. Two 0.00002 mm-apart colliding cubes at (600, 0, 800) MUST still fail closed!
    v_pair = np.vstack([bv + np.array([-1.0, 0.0, 0.0]), bv + np.array([1.00002, 0.0, 0.0])]) + far_shift
    f_pair = np.vstack([_BOX_FACES, _BOX_FACES + 8])
    with pytest.raises(MeshIOError):
        _validate_and_quantize_stl_float32(v_pair, f_pair, strict=True)


def test_14_audit_v2173_p1_2_crestal_near_vertical_coverage_floor_9_of_9_poses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT_V2173 P1-2: Near-vertical walls (dy = 1e-9, 1e-8, 1e-6, 1e-5 mm) must never falsely PASS
    or flip PASS/UNKNOWN across 9/9 SE(3) 1000 mm poses, and tampered sub-floor coverage is rejected."""
    thr = CrestalDepthThresholds(0.0, 2.5, 0.0, 1.5, 2.5, 1.8)

    for dy in (0.0, 1e-9, 1e-8, 1e-6, 1e-5):
        v_wall = np.array(
            [[-10.0, 0.0, 0.5], [10.0, 0.0, 0.5], [10.0, dy, 1.5], [-10.0, dy, 1.5]],
            dtype=np.float64,
        )
        for pose_idx, rot, trans in _w16_poses():
            spec = CrestalPlatformSpec(
                "R46",
                tuple(float(x) for x in trans),
                tuple(float(x) for x in (-rot[:, 2])),
                2.0,
            )
            qc = evaluate_crestal_platform_depth_qc(
                spec,
                v_wall @ rot.T + trans,
                _QUAD_FACES,
                thresholds=thr,
                case_id="CASE-P12",
            )
            assert qc.status == "UNKNOWN" and qc.passed is False, (dy, pose_idx, qc)
            assert qc.perimeter_coverage_fraction == 0.0, (dy, pose_idx, qc)
            assert qc.mean_subcrestal_depth_mm is None, (dy, pose_idx, qc)
            assert qc.failure_reasons == ("NO_CRESTAL_SURFACE_COVERAGE",), (dy, pose_idx, qc)
            diag = crestal_platform_depth_diagnostics([qc], case_tag="P12")
            assert diag["overall_status"] == "UNKNOWN" and diag["passed"] is False

    # Witnessed violation on near-vertical wall (dy=1e-8, z in [-0.5, 1.5]) still returns FAIL + None mean.
    v_viol = np.array(
        [[-10.0, 0.0, -0.5], [10.0, 0.0, -0.5], [10.0, 1e-8, 1.5], [-10.0, 1e-8, 1.5]],
        dtype=np.float64,
    )
    qc_viol = evaluate_crestal_platform_depth_qc(
        CrestalPlatformSpec("R46", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 2.0),
        v_viol,
        _QUAD_FACES,
        thresholds=thr,
        case_id="CASE-P12",
    )
    assert qc_viol.status == "FAIL" and qc_viol.mean_subcrestal_depth_mm is None
    assert "CRESTAL_EXPOSURE_EXCEEDED" in qc_viol.failure_reasons
    assert "NO_CRESTAL_SURFACE_COVERAGE" in qc_viol.failure_reasons

    # Positive control: genuine narrow 1-deg horizontal crestal bone strip passes cleanly across 9/9 poses.
    half_w = 2.0 * math.sin(math.radians(0.5))
    v_strip = np.array(
        [[0.0, -half_w, 1.0], [4.0, -half_w, 1.0], [4.0, half_w, 1.0], [0.0, half_w, 1.0]],
        dtype=np.float64,
    )
    for pose_idx, rot, trans in _w16_poses():
        spec = CrestalPlatformSpec(
            "R46",
            tuple(float(x) for x in trans),
            tuple(float(x) for x in (-rot[:, 2])),
            2.0,
        )
        qc_ok = evaluate_crestal_platform_depth_qc(
            spec,
            v_strip @ rot.T + trans,
            _QUAD_FACES,
            thresholds=thr,
            case_id="CASE-P12",
        )
        assert qc_ok.status == "PASS" and qc_ok.passed is True, (pose_idx, qc_ok)
        assert qc_ok.perimeter_coverage_fraction > 1e-3

    # Tampered sub-floor coverage (1e-7) claiming PASS or non-None mean MUST be rejected by core & step mirror.
    forged = copy.copy(qc_ok)
    object.__setattr__(forged, "perimeter_coverage_fraction", 1e-7)
    with pytest.raises(CrestalDepthQCError):
        CrestalPlatformDepthQC.validate(forged)
    monkeypatch.setattr(CrestalPlatformDepthQC, "validate", lambda self: None)
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics([forged], case_tag="P12-TAMPER")


def test_15_audit_v2173_p2_1_mucosa_guide_lateral_wall_perf_and_real_lower() -> None:
    """AUDIT_V2173 P2-1: O(K) spatial-hash dedup + forward-strip + branch-and-bound keeps dense lateral
    tooth-wall undercut evaluation fast (< 5s on real_lower lateral patches and < 2s on dense synthetic wall)."""
    # 1. Dense synthetic tessellated undercut ridge (400+ lateral faces, 1.50 mm true undercut) < 2.0s.
    ny, nz = 24, 10
    ys = np.linspace(-10.0, 10.0, ny + 1)
    zs = np.linspace(-4.0, 0.0, nz + 1)
    xs_right = 8.5 + 1.5 * ((zs + 4.0) / 4.0)
    verts_list: List[List[float]] = []
    faces_list: List[List[int]] = []
    # Right undercut wall grid
    for j in range(nz + 1):
        for i in range(ny + 1):
            verts_list.append([float(xs_right[j]), float(ys[i]), float(zs[j])])
    stride = ny + 1
    for j in range(nz):
        for i in range(ny):
            a = j * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            faces_list.append([a, b, c])
            faces_list.append([a, c, d])
    # Top occlusal roof at z = 0 connecting to x = -10
    top_left_0 = len(verts_list)
    for i in range(ny + 1):
        verts_list.append([-10.0, float(ys[i]), 0.0])
    top_right_row = nz * stride
    for i in range(ny):
        a = top_right_row + i
        b = a + 1
        c = top_left_0 + i + 1
        d = top_left_0 + i
        faces_list.append([a, b, c])
        faces_list.append([a, c, d])
    v_dense = np.asarray(verts_list, dtype=np.float64)
    f_dense = np.asarray(faces_list, dtype=np.int64)
    vg_d, fg_d = _saddle_guide_mesh(10.2, 11.2, 8.0, 0.2, 2.0, -4.0, -4.0)
    thr_d = MucosaGuideSeatingThresholds(0.05, 0.35, 0.05, 50.0, 0.5, 5.0)
    t0 = time.perf_counter()
    qc_d = evaluate_mucosa_guide_seating_qc(vg_d, fg_d, v_dense, f_dense, (0.0, 0.0, 1.0), thresholds=thr_d)
    dt_synth = time.perf_counter() - t0
    assert qc_d.status == "FAIL" and qc_d.max_flange_undercut_depth_mm == pytest.approx(1.5, abs=1e-6)
    assert dt_synth < 2.0, f"dense synthetic lateral wall took {dt_synth:.3f}s (>= 2.0s)"

    # 2. Real clinical IOS (`real_lower`) unfiltered lateral tooth-wall patches (1.5 mm & 2.0 mm) < 5.0s each.
    bundles_dir = _find_demo_bundles_dir()
    if bundles_dir is None:
        return
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from ImplantVNLib.logic.real_sample import load_real_bundle

    bundle = load_real_bundle(bundles_dir / "real_lower")
    ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
    v_raw = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    f_raw = np.asarray(ios_mesh.faces, dtype=np.int64)
    z_top = float(np.percentile(v_raw[:, 2], 85))
    cand_v = v_raw[v_raw[:, 2] >= z_top]
    patch_ctr = cand_v[len(cand_v) // 2]
    fc_raw = v_raw[f_raw].mean(axis=1)
    dists = np.linalg.norm(fc_raw - patch_ctr, axis=1)
    thr_real = MucosaGuideSeatingThresholds(0.05, 0.35, 0.05, 1.0, 2.0, 1.0)

    for rad in (1.5, 2.0):
        f_sub = f_raw[dists <= rad]
        used, inv = np.unique(f_sub, return_inverse=True)
        vs = v_raw[used]
        fs = inv.reshape(-1, 3)
        edges = np.vstack([fs[:, [0, 1]], fs[:, [1, 2]], fs[:, [2, 0]]])
        ekey = np.minimum(edges[:, 0], edges[:, 1]) * len(vs) + np.maximum(edges[:, 0], edges[:, 1])
        u_e, cnts = np.unique(ekey, return_counts=True)
        bad_e = set(u_e[cnts > 2].tolist())
        if bad_e:
            keep = np.array(
                [all(int(ekey[k * len(fs) + i]) not in bad_e for k in range(3)) for i in range(len(fs))],
                dtype=bool,
            )
            fs = fs[keep]
            edges = np.vstack([fs[:, [0, 1]], fs[:, [1, 2]], fs[:, [2, 0]]])
            ekey = np.minimum(edges[:, 0], edges[:, 1]) * len(vs) + np.maximum(edges[:, 0], edges[:, 1])
        fids = np.tile(np.arange(len(fs)), 3)
        order = np.argsort(ekey, kind="mergesort")
        ks = ekey[order]
        fs_o = fids[order]
        new = np.ones(len(ks), dtype=bool)
        new[1:] = ks[1:] != ks[:-1]
        starts = np.flatnonzero(new)
        counts = np.diff(np.append(starts, len(ks)))
        two = starts[counts == 2]
        fa = fs_o[two]
        fb = fs_o[two + 1]
        adj = csr_matrix(
            (np.ones(2 * len(fa)), (np.concatenate([fa, fb]), np.concatenate([fb, fa]))),
            shape=(len(fs), len(fs)),
        )
        _, labels = connected_components(adj, directed=False)
        vals, lcnt = np.unique(labels, return_counts=True)
        fs = fs[labels == vals[int(np.argmax(lcnt))]]
        used2, inv2 = np.unique(fs, return_inverse=True)
        vp = vs[used2]
        fp = inv2.reshape(-1, 3)
        vg_p = vp + np.array([[0.0, 0.0, 0.2]], dtype=np.float64)
        fg_p = fp[:, [0, 2, 1]]

        t_r0 = time.perf_counter()
        qc_r = evaluate_mucosa_guide_seating_qc(vg_p, fg_p, vp, fp, (0.0, 0.0, 1.0), thresholds=thr_real)
        dt_real = time.perf_counter() - t_r0
        assert qc_r.mesh_topology_valid is True
        assert dt_real < 5.0, f"real_lower rad={rad}mm took {dt_real:.3f}s (>= 5.0s)"


# =============================================================================
# 9. AUDIT_V2173R R3 Mandatory Closures (P0-1, P0-2, P2-1)
# =============================================================================


def _crossing_strips_z_solid() -> Tuple[np.ndarray, np.ndarray]:
    """Closed 2-manifold solid whose z=9 upper section is [-4,4]x[1.0,1.2] and lower section is
    [1.0,1.2]x[-4,4], overlapping strictly in [1.0,1.2]^2 inside disk r=3 while EVERY clipped edge
    midpoint of both sections lies outside the other section (proves exact 2D slab arrangement)."""
    # Build two overlapping rectangular bars joined cleanly across their shared neck [1.0, 1.2]^2 at z=9:
    # Lower bar: [1.0, 1.2] x [-4.0, 4.0] x [7.0, 9.0]
    # Upper bar: [-4.0, 4.0] x [1.0, 1.2] x [9.0, 11.0]
    # Grid x in {-4, 1.0, 1.2, 4}, y in {-4, 1.0, 1.2, 4}, z in {7, 9, 11}
    pts: List[Tuple[float, float, float]] = []
    idx_map = {}

    def _vid(x: float, y: float, z: float) -> int:
        key = (x, y, z)
        if key not in idx_map:
            idx_map[key] = len(pts)
            pts.append(key)
        return idx_map[key]

    faces: List[Tuple[int, int, int]] = []

    def _quad(
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        p2: Tuple[float, float, float],
        p3: Tuple[float, float, float],
    ) -> None:
        i0, i1, i2, i3 = _vid(*p0), _vid(*p1), _vid(*p2), _vid(*p3)
        faces.append((i0, i1, i2))
        faces.append((i0, i2, i3))

    # Lower bar [1.0, 1.2] x [-4.0, 4.0] x [7.0, 9.0] split along y = -4, 1.0, 1.2, 4
    ys_l = (-4.0, 1.0, 1.2, 4.0)
    for k in range(3):
        ya, yb = ys_l[k], ys_l[k + 1]
        # Bottom z=7 (-z)
        _quad((1.0, ya, 7.0), (1.0, yb, 7.0), (1.2, yb, 7.0), (1.2, ya, 7.0))
        # Left x=1.0 (-x)
        _quad((1.0, ya, 7.0), (1.0, ya, 9.0), (1.0, yb, 9.0), (1.0, yb, 7.0))
        # Right x=1.2 (+x)
        _quad((1.2, ya, 7.0), (1.2, yb, 7.0), (1.2, yb, 9.0), (1.2, ya, 9.0))
        # Top z=9 (+z) ONLY outside the neck y in [1.0, 1.2]
        if k != 1:
            _quad((1.0, ya, 9.0), (1.2, ya, 9.0), (1.2, yb, 9.0), (1.0, yb, 9.0))
    # Lower end caps y=-4 (-y) and y=+4 (+y)
    _quad((1.0, -4.0, 7.0), (1.2, -4.0, 7.0), (1.2, -4.0, 9.0), (1.0, -4.0, 9.0))
    _quad((1.0, 4.0, 7.0), (1.0, 4.0, 9.0), (1.2, 4.0, 9.0), (1.2, 4.0, 7.0))

    # Upper bar [-4.0, 4.0] x [1.0, 1.2] x [9.0, 11.0] split along x = -4, 1.0, 1.2, 4
    xs_u = (-4.0, 1.0, 1.2, 4.0)
    for k in range(3):
        xa, xb = xs_u[k], xs_u[k + 1]
        # Top z=11 (+z)
        _quad((xa, 1.0, 11.0), (xb, 1.0, 11.0), (xb, 1.2, 11.0), (xa, 1.2, 11.0))
        # Front y=1.0 (-y)
        _quad((xa, 1.0, 9.0), (xb, 1.0, 9.0), (xb, 1.0, 11.0), (xa, 1.0, 11.0))
        # Back y=1.2 (+y)
        _quad((xa, 1.2, 9.0), (xa, 1.2, 11.0), (xb, 1.2, 11.0), (xb, 1.2, 9.0))
        # Bottom z=9 (-z) ONLY outside the neck x in [1.0, 1.2]
        if k != 1:
            _quad((xa, 1.0, 9.0), (xa, 1.2, 9.0), (xb, 1.2, 9.0), (xb, 1.0, 9.0))
    # Upper end caps x=-4 (-x) and x=+4 (+x)
    _quad((-4.0, 1.0, 9.0), (-4.0, 1.0, 11.0), (-4.0, 1.2, 11.0), (-4.0, 1.2, 9.0))
    _quad((4.0, 1.0, 9.0), (4.0, 1.2, 9.0), (4.0, 1.2, 11.0), (4.0, 1.0, 11.0))

    return np.asarray(pts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_16_audit_v2173r_p0_1_keyless_disk_horizontal_crease_bipyramid_and_controls() -> None:
    """AUDIT_V2173R P0-1: Keyless disk penetrating a closed solid along an acute horizontal crease
    (exact codex8 bipyramid + crossing-strips Z-solid) MUST fail with drill_key_solid_overlap=True
    across all 9/9 SE(3) 1000 mm poses at both k_h=0.0 and 1e-13 mm, while exterior tangencies
    (rim-tangent bipyramid, flat-resting half-pyramid, and coplanar-touching Z-solid with exterior
    neck) remain PASS with drill_key_solid_overlap=False."""
    thr_zero = MouthOpeningClearanceThresholds(48.0, 2.0, 0.0, 15.0)
    v_bp = np.array(
        [[1.0, 0.0, 9.0], [4.0, 1.0, 9.0], [4.0, 4.0, 9.0], [3.0, 1.5, 11.0], [3.0, 1.5, 7.0]],
        dtype=np.float64,
    )
    f_bp = np.array(
        [[0, 1, 3], [1, 2, 3], [2, 0, 3], [1, 0, 4], [2, 1, 4], [0, 2, 4]],
        dtype=np.int64,
    )
    rep_bp = mesh_topology_report(v_bp, f_bp)
    assert rep_bp.is_closed_manifold is True
    assert rep_bp.signed_volume == pytest.approx(6.0, abs=1e-12)

    # 1. Exact codex8 bipyramid across k_h in {0.0, 1e-13, 2e-12, 0.5} and dz in {0.0, +0.01, -0.01}.
    for key_h, dz in ((0.0, 0.0), (1e-13, 0.0), (2e-12, 0.0), (0.0, 0.01), (0.0, -0.01), (0.5, 0.0)):
        for pose_idx, rot, trans in _w16_poses():
            spec = GuidedHandpieceStackSpec(
                "R46",
                tuple(float(x) for x in trans),
                tuple(float(x) for x in (-rot[:, 2])),
                9.0,
                4.0,
                key_h,
                3.0,
                20.0,
                13.0,
                5.0,
                6.0,
            )
            qc = evaluate_guided_mouth_opening_and_key_qc(
                spec,
                thresholds=thr_zero,
                adjacent_teeth_vertices_lps=(v_bp + np.array([0.0, 0.0, dz])) @ rot.T + trans,
                adjacent_teeth_faces=f_bp,
            )
            diag = guided_mouth_opening_and_key_diagnostics([qc], case_tag=f"R3-P01-{pose_idx}")
            assert qc.status == "FAIL" and qc.passed is False, (key_h, dz, pose_idx, qc)
            assert qc.drill_key_solid_overlap is True, (key_h, dz, pose_idx)
            assert "DRILL_KEY_ADJACENT_COLLISION" in qc.failure_reasons
            assert diag["passed"] is False and diag["any_drill_key_solid_overlap"] is True

    # 2. Crossing-strips Z-solid (overlap [1.0, 1.2]^2 strictly inside r=3; misses every edge midpoint).
    v_cross, f_cross = _crossing_strips_z_solid()
    rep_cross = mesh_topology_report(v_cross, f_cross)
    assert rep_cross.is_closed_manifold is True and (rep_cross.signed_volume or 0.0) > 0.0
    for key_h in (0.0, 1e-13):
        for pose_idx, rot, trans in _w16_poses():
            spec = GuidedHandpieceStackSpec(
                "R46",
                tuple(float(x) for x in trans),
                tuple(float(x) for x in (-rot[:, 2])),
                9.0,
                4.0,
                key_h,
                3.0,
                20.0,
                13.0,
                5.0,
                6.0,
            )
            qc_cr = evaluate_guided_mouth_opening_and_key_qc(
                spec,
                thresholds=thr_zero,
                adjacent_teeth_vertices_lps=v_cross @ rot.T + trans,
                adjacent_teeth_faces=f_cross,
            )
            assert qc_cr.status == "FAIL" and qc_cr.drill_key_solid_overlap is True, (key_h, pose_idx)
            assert guided_mouth_opening_and_key_diagnostics([qc_cr])["passed"] is False

    # 3. Exterior tangency controls MUST remain PASS with drill_key_solid_overlap=False across 9/9 poses.
    v_half = np.array(
        [[1.0, 0.0, 9.0], [4.0, 1.0, 9.0], [4.0, 4.0, 9.0], [3.0, 1.5, 11.0]],
        dtype=np.float64,
    )
    f_half = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    assert mesh_topology_report(v_half, f_half).is_closed_manifold is True

    # Z-solid with coplanar bottom face [1, 3.5]x[-1, 1] at z=9 inside r<3, interior neck [3.5, 4] outside r=3.
    v_zext = np.array(
        [
            [3.5, -1.0, 7.0], [4.0, -1.0, 7.0], [4.0, 1.0, 7.0], [3.5, 1.0, 7.0],
            [1.0, -1.0, 9.0], [3.5, -1.0, 9.0], [4.0, -1.0, 9.0], [4.0, 1.0, 9.0], [3.5, 1.0, 9.0], [1.0, 1.0, 9.0],
            [1.0, -1.0, 11.0], [4.0, -1.0, 11.0], [4.0, 1.0, 11.0], [1.0, 1.0, 11.0],
        ],
        dtype=np.float64,
    )
    f_zext = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [0, 1, 6], [0, 6, 5], [1, 2, 7], [1, 7, 6], [2, 3, 8], [2, 8, 7], [3, 0, 5], [3, 5, 8],
            [4, 8, 5], [4, 9, 8],
            [4, 5, 11], [4, 11, 10], [5, 6, 11], [6, 7, 12], [6, 12, 11],
            [7, 8, 12], [8, 9, 13], [8, 13, 12], [9, 4, 10], [9, 10, 13],
            [10, 11, 12], [10, 12, 13],
        ],
        dtype=np.int64,
    )
    assert mesh_topology_report(v_zext, f_zext).is_closed_manifold is True

    ext_controls = (
        ("rim_tangent_bipyramid", v_bp + np.array([2.0, 0.0, 0.0]), f_bp),
        ("resting_half_pyramid", v_half, f_half),
        ("coplanar_z_solid_exterior_neck", v_zext, f_zext),
    )
    for label, v_ext, f_ext in ext_controls:
        for key_h in (0.0, 1e-13):
            for pose_idx, rot, trans in _w16_poses():
                spec = GuidedHandpieceStackSpec(
                    "R46",
                    tuple(float(x) for x in trans),
                    tuple(float(x) for x in (-rot[:, 2])),
                    9.0,
                    4.0,
                    key_h,
                    3.0,
                    20.0,
                    13.0,
                    5.0,
                    6.0,
                )
                qc_e = evaluate_guided_mouth_opening_and_key_qc(
                    spec,
                    thresholds=thr_zero,
                    adjacent_teeth_vertices_lps=v_ext @ rot.T + trans,
                    adjacent_teeth_faces=f_ext,
                )
                assert qc_e.status == "PASS" and qc_e.drill_key_solid_overlap is False, (
                    label,
                    key_h,
                    pose_idx,
                    qc_e,
                )
                assert guided_mouth_opening_and_key_diagnostics([qc_e])["passed"] is True


def test_17_audit_v2173r_p0_2_rotated_328_face_hourglass_oversized_upward_faces() -> None:
    """AUDIT_V2173R P0-2: 328-face 26-strip retriangulated closed hourglass with lower walls fanning
    from y=-20 and saddle at y in [8, 16] MUST report ~2.0 mm FAIL at 0°, 45°, and across all 9/9
    SE(3) 1000 mm poses even when all lower upward-wall faces exceed _GRID_OVERSIZE_CELLS."""
    prof = [
        (-8.05, -5.0),
        (8.05, -5.0),
        (8.0, -1.0),
        (10.0, -1.0),
        (10.0, 0.0),
        (-10.0, 0.0),
        (-10.0, -1.0),
        (-8.0, -1.0),
    ]
    cap = [(0, 1, 2), (0, 2, 7), (7, 2, 4), (7, 4, 5), (7, 5, 6), (2, 3, 4)]
    m = 26
    e = 8 * m
    v_raw = np.array(
        [[x, -20.0 + 40.0 * j / m, z] for j in range(m + 1) for x, z in prof],
        dtype=np.float64,
    )
    a_list = (
        list(cap)
        + [(e + i, e + k, e + j) for i, j, k in cap]
        + [(0, e + 1, 1), (0, e, e + 1), (1, e + 1, e + 2), (0, e + 7, e)]
    )
    for j in range(0, e, 8):
        a_list.extend([(1, j + 10, j + 2), (j + 7, j + 15, 0)])
        for k in range(j + 2, j + 7):
            a_list.extend([(k, k + 9, k + 1), (k, k + 8, k + 9)])
    ids, inv = np.unique(a_list, return_inverse=True)
    u_hr = v_raw[ids]
    f_hr = inv.reshape(-1, 3).astype(np.int64)
    assert len(f_hr) == 328
    assert mesh_topology_report(u_hr, f_hr).is_closed_manifold is True

    vg_s, fg_s = _saddle_guide_mesh(10.3, 11.0, 4.0, 0.2, 2.0, -4.0, -4.0, y_center=12.0)
    thr = MucosaGuideSeatingThresholds(0.05, 0.35, 0.05, 50.0, 0.5, 5.0)

    # Exact 0°, 30°, 45°, 60°, 90° z-rotations.
    for deg in (0, 30, 45, 60, 90):
        rz = Rotation.from_euler("z", deg, degrees=True).as_matrix()
        qc = evaluate_mucosa_guide_seating_qc(
            vg_s @ rz.T,
            fg_s,
            u_hr @ rz.T,
            f_hr,
            rz[:, 2],
            thresholds=thr,
            guide_id=f"GDE-R3-P02-Z{deg}",
        )
        diag = mucosa_guide_seating_diagnostics(qc, case_tag=f"R3-P02-Z{deg}")
        assert qc.status == "FAIL" and qc.passed is False, (deg, qc)
        assert qc.max_flange_undercut_depth_mm == pytest.approx(2.0, abs=1e-6), (deg, qc)
        assert qc.bearing_contact_area_mm2 == pytest.approx(160.0, abs=1e-4)
        assert "FLANGE_UNDERCUT_EXCEEDED" in qc.failure_reasons
        assert diag["passed"] is False and diag["status"] == "FAIL"

    # Full 9/9 SE(3) 1000 mm sweep composed with the 45° z-rotation.
    rz45 = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    for pose_idx, rot, trans in _w16_poses():
        r_tot = rot @ rz45
        qc_p = evaluate_mucosa_guide_seating_qc(
            vg_s @ r_tot.T + trans,
            fg_s,
            u_hr @ r_tot.T + trans,
            f_hr,
            r_tot[:, 2],
            thresholds=thr,
            guide_id=f"GDE-R3-P02-P{pose_idx}",
        )
        assert qc_p.status == "FAIL" and qc_p.passed is False, (pose_idx, qc_p)
        assert qc_p.max_flange_undercut_depth_mm == pytest.approx(2.0, abs=1e-6), (pose_idx, qc_p)
        assert mucosa_guide_seating_diagnostics(qc_p)["passed"] is False

    # Positive control: non-overhung flared ridge rotated 45° stays 0.0 mm PASS.
    v_flared, f_flared = _trapezoid_ridge_mesh(10.0, 10.5, 20.0, 0.0, -4.0)
    vg_fl, fg_fl = _saddle_guide_mesh(10.8, 11.5, 4.0, 0.2, 2.0, -4.0, -4.0, y_center=12.0)
    qc_ok = evaluate_mucosa_guide_seating_qc(
        vg_fl @ rz45.T,
        fg_fl,
        v_flared @ rz45.T,
        f_flared,
        rz45[:, 2],
        thresholds=MucosaGuideSeatingThresholds(0.05, 5.0, 0.05, 50.0, 0.01, 5.0),
    )
    assert qc_ok.status == "PASS" and qc_ok.max_flange_undercut_depth_mm == pytest.approx(0.0, abs=1e-12)


def test_18_audit_v2173r_p2_1_crestal_coverage_floor_roundoff_band_9_of_9_poses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT_V2173R P2-1: Conservative SE(3)-invariant equality roundoff band at the 1e-4 coverage
    floor eliminates PUUUPPPPU flips across all 9/9 SE(3) 1000 mm poses: 0.999999*delta -> 9/9 UNKNOWN,
    1.0*delta -> 9/9 UNKNOWN, 1.000001*delta -> 9/9 PASS; mirrored in .validate() and step diagnostics."""
    thr = CrestalDepthThresholds(0.0, 2.5, 0.0, 1.5, 2.5, 1.8)
    delta = 2.0 * math.sin(math.pi * 1e-4)

    for scale_k, exp_status in ((0.999999, "UNKNOWN"), (1.0, "UNKNOWN"), (1.000001, "PASS")):
        dy = delta * scale_k
        v_wall = np.array(
            [[-10.0, 0.0, 0.5], [10.0, 0.0, 0.5], [10.0, dy, 1.5], [-10.0, dy, 1.5]],
            dtype=np.float64,
        )
        for pose_idx, rot, trans in _w16_poses():
            spec = CrestalPlatformSpec(
                "R46",
                tuple(float(x) for x in trans),
                tuple(float(x) for x in (-rot[:, 2])),
                2.0,
            )
            qc = evaluate_crestal_platform_depth_qc(
                spec,
                v_wall @ rot.T + trans,
                _QUAD_FACES,
                thresholds=thr,
                case_id="CASE-R3-P21",
            )
            diag = crestal_platform_depth_diagnostics([qc], case_tag="R3-P21")
            assert qc.status == exp_status and diag["status"] == exp_status, (scale_k, pose_idx, qc)
            if exp_status == "UNKNOWN":
                assert qc.passed is False and diag["passed"] is False
                assert qc.perimeter_coverage_fraction == 0.0
                assert qc.mean_subcrestal_depth_mm is None
                assert qc.failure_reasons == ("NO_CRESTAL_SURFACE_COVERAGE",)
            else:
                assert qc.passed is True and diag["passed"] is True
                assert qc.perimeter_coverage_fraction > 1e-4
                alpha = math.asin(0.5 * dy)
                exact_mean = 0.5 + math.tan(0.5 * alpha) / alpha
                assert qc.mean_subcrestal_depth_mm == pytest.approx(exact_mean, abs=1e-10)

    # Local exposure violation at exact 1.0*delta still FAILS with mean=None across 9/9 poses.
    v_viol = np.array(
        [[-10.0, 0.0, -0.5], [10.0, 0.0, -0.5], [10.0, delta, 1.5], [-10.0, delta, 1.5]],
        dtype=np.float64,
    )
    for pose_idx, rot, trans in _w16_poses():
        spec = CrestalPlatformSpec(
            "R46",
            tuple(float(x) for x in trans),
            tuple(float(x) for x in (-rot[:, 2])),
            2.0,
        )
        qc_v = evaluate_crestal_platform_depth_qc(
            spec, v_viol @ rot.T + trans, _QUAD_FACES, thresholds=thr, case_id="CASE-R3-P21"
        )
        assert qc_v.status == "FAIL" and qc_v.mean_subcrestal_depth_mm is None, pose_idx
        assert "CRESTAL_EXPOSURE_EXCEEDED" in qc_v.failure_reasons
        assert "NO_CRESTAL_SURFACE_COVERAGE" in qc_v.failure_reasons
        assert crestal_platform_depth_diagnostics([qc_v])["status"] == "FAIL"

    # Mirror tamper guard: forged PASS with coverage inside the [0, 1e-4 + 1e-11] equality band is rejected
    # identically by CrestalPlatformDepthQC.validate() and crestal_platform_depth_diagnostics (even monkeypatched).
    v_pass = np.array(
        [[-10.0, 0.0, 0.5], [10.0, 0.0, 0.5], [10.0, delta * 1.000001, 1.5], [-10.0, delta * 1.000001, 1.5]],
        dtype=np.float64,
    )
    qc_pass = evaluate_crestal_platform_depth_qc(
        CrestalPlatformSpec("R46", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 2.0),
        v_pass,
        _QUAD_FACES,
        thresholds=thr,
        case_id="CASE-R3-P21",
    )
    for forged_cov in (1e-4, 1e-4 + 5e-12, 1e-4 + 1e-11):
        forged = copy.copy(qc_pass)
        object.__setattr__(forged, "perimeter_coverage_fraction", forged_cov)
        with pytest.raises(CrestalDepthQCError):
            CrestalPlatformDepthQC.validate(forged)

    monkeypatch.setattr(CrestalPlatformDepthQC, "validate", lambda self: None)
    for forged_cov in (1e-4, 1e-4 + 5e-12, 1e-4 + 1e-11):
        forged = copy.copy(qc_pass)
        object.__setattr__(forged, "perimeter_coverage_fraction", forged_cov)
        with pytest.raises(CrestalDepthStepError):
            crestal_platform_depth_diagnostics([forged], case_tag="R3-P21-TAMPER")


# =============================================================================
# 10. AUDIT_V2173R2 R4 Mandatory Closures (P0-1, P2-1)
# =============================================================================


def _three_pit_box_mesh(pit_spacing: float, z_roof: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 34-face closed box spanning [-4,4]^2 x [7, z_roof] with 3 inverted pyramidal pits
    whose tips touch z = 9.0 at (0, -pit_spacing, 9), (0, 0, 9), and (0, +pit_spacing, 9)."""
    verts = [
        (x, y, h)
        for h in (7.0, z_roof)
        for y in (-4.0, -0.75, 0.75, 4.0)
        for x in (-4.0, 4.0)
    ]
    faces: List[Tuple[int, int, int]] = []
    for j in range(3):
        i = 2 * j
        a, b, c, e = i, i + 1, i + 3, i + 2
        p = len(verts)
        verts.append((0.0, float(j - 1) * pit_spacing, 9.0))
        faces.extend([(a, c, b), (a, e, c)])
        for l_idx, r_idx in ((a, b), (b, c), (c, e), (e, a)):
            faces.append((l_idx + 8, r_idx + 8, p))
            if abs(l_idx - r_idx) == 2 or (l_idx, r_idx) in ((0, 1), (7, 6)):
                faces.extend([(l_idx, r_idx, r_idx + 8), (l_idx, r_idx + 8, l_idx + 8)])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _grid_pit_box_mesh(
    xs_grid: Tuple[float, ...],
    ys_grid: Tuple[float, ...],
    z_roof: float = 9.02,
    z_bot: float = 7.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed box with inverted pyramidal depressions touching z=9.0 in every cell of xs_grid x ys_grid."""
    pts: List[Tuple[float, float, float]] = []
    idx_map = {}

    def _vid(x: float, y: float, z: float) -> int:
        key = (x, y, z)
        if key not in idx_map:
            idx_map[key] = len(pts)
            pts.append(key)
        return idx_map[key]

    faces: List[Tuple[int, int, int]] = []
    nx, ny = len(xs_grid) - 1, len(ys_grid) - 1
    for ix in range(nx):
        for iy in range(ny):
            x0, x1 = xs_grid[ix], xs_grid[ix + 1]
            y0, y1 = ys_grid[iy], ys_grid[iy + 1]
            b00, b10, b11, b01 = (
                _vid(x0, y0, z_bot),
                _vid(x1, y0, z_bot),
                _vid(x1, y1, z_bot),
                _vid(x0, y1, z_bot),
            )
            t00, t10, t11, t01 = (
                _vid(x0, y0, z_roof),
                _vid(x1, y0, z_roof),
                _vid(x1, y1, z_roof),
                _vid(x0, y1, z_roof),
            )
            p = _vid(0.5 * (x0 + x1), 0.5 * (y0 + y1), 9.0)
            faces.extend([(b00, b11, b10), (b00, b01, b11)])
            faces.extend([(t00, t10, p), (t10, t11, p), (t11, t01, p), (t01, t00, p)])
            if ix == 0:
                faces.extend([(b00, t00, t01), (b00, t01, b01)])
            if ix == nx - 1:
                faces.extend([(b10, b11, t11), (b10, t11, t10)])
            if iy == 0:
                faces.extend([(b00, b10, t10), (b00, t10, t00)])
            if iy == ny - 1:
                faces.extend([(b01, t01, t11), (b01, t11, b11)])
    return np.asarray(pts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _flat_roof_depression_box_mesh(
    inner_half: float = 3.5,
    outer_half: float = 4.0,
    z_bot: float = 7.0,
    z_dep: float = 9.0,
    z_rim: float = 9.02,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed box whose entire [-inner_half, inner_half]^2 roof sits flat at z=z_dep (exterior tangency)."""
    pts: List[Tuple[float, float, float]] = []
    idx_map = {}

    def _vid(x: float, y: float, z: float) -> int:
        key = (x, y, z)
        if key not in idx_map:
            idx_map[key] = len(pts)
            pts.append(key)
        return idx_map[key]

    faces: List[Tuple[int, int, int]] = []

    def _quad(
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        p2: Tuple[float, float, float],
        p3: Tuple[float, float, float],
    ) -> None:
        a, b, c, e = _vid(*p0), _vid(*p1), _vid(*p2), _vid(*p3)
        faces.extend([(a, b, c), (a, c, e)])

    o, ih = outer_half, inner_half
    _quad((-o, -o, z_bot), (-o, o, z_bot), (o, o, z_bot), (o, -o, z_bot))
    _quad((-o, -o, z_bot), (o, -o, z_bot), (o, -o, z_rim), (-o, -o, z_rim))
    _quad((o, -o, z_bot), (o, o, z_bot), (o, o, z_rim), (o, -o, z_rim))
    _quad((o, o, z_bot), (-o, o, z_bot), (-o, o, z_rim), (o, o, z_rim))
    _quad((-o, o, z_bot), (-o, -o, z_bot), (-o, -o, z_rim), (-o, o, z_rim))
    _quad((-o, -o, z_rim), (o, -o, z_rim), (ih, -ih, z_rim), (-ih, -ih, z_rim))
    _quad((o, -o, z_rim), (o, o, z_rim), (ih, ih, z_rim), (ih, -ih, z_rim))
    _quad((o, o, z_rim), (-o, o, z_rim), (-ih, ih, z_rim), (ih, ih, z_rim))
    _quad((-o, o, z_rim), (-o, -o, z_rim), (-ih, -ih, z_rim), (-ih, ih, z_rim))
    _quad((-ih, -ih, z_rim), (ih, -ih, z_rim), (ih, -ih, z_dep), (-ih, -ih, z_dep))
    _quad((ih, -ih, z_rim), (ih, ih, z_rim), (ih, ih, z_dep), (ih, -ih, z_dep))
    _quad((ih, ih, z_rim), (-ih, ih, z_rim), (-ih, ih, z_dep), (ih, ih, z_dep))
    _quad((-ih, ih, z_rim), (-ih, -ih, z_rim), (-ih, -ih, z_dep), (-ih, ih, z_dep))
    _quad((-ih, -ih, z_dep), (ih, -ih, z_dep), (ih, ih, z_dep), (-ih, ih, z_dep))
    return np.asarray(pts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_19_audit_v2173r2_p0_1_three_pit_enclosed_disk_and_tangency_controls() -> None:
    """AUDIT_V2173R2 P0-1: Enclosed keyless disk inside a closed solid with isolated surface contacts
    (exact 34-face 3-pit box at d=1.5, d=1.5*(1-1e-10), d=1.4, shallow roof z=9+1e-6, and 9-pit grid)
    MUST return FAIL (drill_key_solid_overlap=True) in 9/9 SE(3) 1000 mm poses at both k_h=0.0 and
    1e-13 mm, while rim, resting-face, and full-disk flat-depression tangencies remain 9/9 PASS."""
    thr_zero = MouthOpeningClearanceThresholds(48.0, 2.0, 0.0, 15.0)

    # 1. Penetrating enclosed-disk pit meshes (9/9 FAIL at both k_h=0.0 and 1e-13 mm).
    pen_cases: List[Tuple[str, np.ndarray, np.ndarray]] = [
        ("3pit_1.5_9.02", *_three_pit_box_mesh(1.5, 9.02)),
        ("3pit_reff_11", *_three_pit_box_mesh(1.5 * (1.0 - 1e-10), 11.0)),
        ("3pit_1.4_9.02", *_three_pit_box_mesh(1.4, 9.02)),
        ("3pit_shallow_1e-6", *_three_pit_box_mesh(1.5, 9.0 + 1e-6)),
        ("9pit_grid", *_grid_pit_box_mesh((-4.0, -0.75, 0.75, 4.0), (-4.0, -0.75, 0.75, 4.0), 9.02)),
    ]
    assert len(pen_cases[0][2]) == 34

    for label, v_solid, f_solid in pen_cases:
        rep = mesh_topology_report(v_solid, f_solid)
        assert rep.is_closed_manifold is True and (rep.signed_volume or 0.0) > 0.0, label
        for key_h in (0.0, 1e-13):
            for pose_idx, rot, trans in _w16_poses():
                spec = GuidedHandpieceStackSpec(
                    "R46",
                    tuple(float(x) for x in trans),
                    tuple(float(x) for x in (-rot[:, 2])),
                    9.0,
                    4.0,
                    key_h,
                    3.0,
                    20.0,
                    13.0,
                    5.0,
                    6.0,
                )
                qc = evaluate_guided_mouth_opening_and_key_qc(
                    spec,
                    thresholds=thr_zero,
                    adjacent_teeth_vertices_lps=v_solid @ rot.T + trans,
                    adjacent_teeth_faces=f_solid,
                )
                diag = guided_mouth_opening_and_key_diagnostics([qc], case_tag=f"R4-P01-{pose_idx}")
                assert qc.mesh_topology_valid is True and qc.handpiece_solid_overlap is False
                assert qc.status == "FAIL" and qc.passed is False, (label, key_h, pose_idx, qc)
                assert qc.drill_key_solid_overlap is True, (label, key_h, pose_idx)
                assert diag["passed"] is False and diag["any_drill_key_solid_overlap"] is True
                assert "DRILL_KEY_ADJACENT_COLLISION" in qc.failure_reasons

    # 2. Exterior tangency controls (rim-tangent, resting-face, and full-disk flat-roof depression)
    #    MUST remain 9/9 PASS with drill_key_solid_overlap=False at both k_h=0.0 and 1e-13 mm.
    v_bp = np.array(
        [[1.0, 0.0, 9.0], [4.0, 1.0, 9.0], [4.0, 4.0, 9.0], [3.0, 1.5, 11.0], [3.0, 1.5, 7.0]],
        dtype=np.float64,
    )
    f_bp = np.array(
        [[0, 1, 3], [1, 2, 3], [2, 0, 3], [1, 0, 4], [2, 1, 4], [0, 2, 4]],
        dtype=np.int64,
    )
    v_cap = v_bp[:4]
    f_cap = np.vstack([f_bp[:3], [0, 2, 1]]).astype(np.int64)
    v_dep, f_dep = _flat_roof_depression_box_mesh()
    assert mesh_topology_report(v_dep, f_dep).is_closed_manifold is True

    for label, v_ext, f_ext in (
        ("rim_tangent_bipyramid", v_bp + np.array([2.0, 0.0, 0.0]), f_bp),
        ("resting_face_cap", v_cap, f_cap),
        ("flat_roof_depression_full_disk", v_dep, f_dep),
    ):
        for key_h in (0.0, 1e-13):
            for pose_idx, rot, trans in _w16_poses():
                spec = GuidedHandpieceStackSpec(
                    "R46",
                    tuple(float(x) for x in trans),
                    tuple(float(x) for x in (-rot[:, 2])),
                    9.0,
                    4.0,
                    key_h,
                    3.0,
                    20.0,
                    13.0,
                    5.0,
                    6.0,
                )
                qc_e = evaluate_guided_mouth_opening_and_key_qc(
                    spec,
                    thresholds=thr_zero,
                    adjacent_teeth_vertices_lps=v_ext @ rot.T + trans,
                    adjacent_teeth_faces=f_ext,
                )
                diag_e = guided_mouth_opening_and_key_diagnostics([qc_e], case_tag=f"R4-P01-EXT-{pose_idx}")
                assert qc_e.status == "PASS" and qc_e.passed is True, (label, key_h, pose_idx, qc_e)
                assert qc_e.drill_key_solid_overlap is False
                assert diag_e["passed"] is True and diag_e["any_drill_key_solid_overlap"] is False


def test_20_audit_v2173r2_p2_1_near_tangent_arc_uncertainty_floor_9_of_9_poses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT_V2173R2 P2-1: Geometric angular uncertainty near circle tangency fails closed when
    the coverage interval straddles the 1e-4 floor (eliminating Pose-8 PASS flip at a=2*cos(pi*1e-4)),
    keeps ±1 ppm controls 9/9 deterministic (0.999999 -> UNKNOWN, 1.000001 -> PASS), handles multi-chord
    grazing & seam splits, and mirrors identically in CrestalPlatformDepthQC.validate() & step diagnostics."""
    thr = CrestalDepthThresholds(0.0, 2.5, 0.0, 1.5, 2.5, 1.8)
    alpha = math.pi * 1e-4

    # 1. Exact AUDIT_V2173R2 near-tangent cap a = 2*cos(pi*1e-4*k) across k in {0.999999, 1.0, 1.000001},
    #    plus seam-crossing (+x) and subdivided-seam variants.
    for scale_k, exp_status in ((0.999999, "UNKNOWN"), (1.0, "UNKNOWN"), (1.000001, "PASS")):
        a_val = 2.0 * math.cos(alpha * scale_k)
        variants = (
            (
                "cap_y",
                np.array(
                    [[-10.0, a_val, 0.5], [10.0, a_val, 0.5], [10.0, a_val + 1.0, 1.5], [-10.0, a_val + 1.0, 1.5]],
                    dtype=np.float64,
                ),
                _QUAD_FACES,
            ),
            (
                "cap_seam_x",
                np.array(
                    [[a_val, -10.0, 0.5], [a_val, 10.0, 0.5], [a_val + 1.0, 10.0, 1.5], [a_val + 1.0, -10.0, 1.5]],
                    dtype=np.float64,
                ),
                _QUAD_FACES,
            ),
            (
                "cap_split_x0",
                np.array(
                    [
                        [-10.0, a_val, 0.5],
                        [0.0, a_val, 0.5],
                        [10.0, a_val, 0.5],
                        [-10.0, a_val + 1.0, 1.5],
                        [0.0, a_val + 1.0, 1.5],
                        [10.0, a_val + 1.0, 1.5],
                    ],
                    dtype=np.float64,
                ),
                np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]], dtype=np.int64),
            ),
        )
        for v_label, v_loc, f_loc in variants:
            for pose_idx, rot, trans in _w16_poses():
                spec = CrestalPlatformSpec(
                    "R46",
                    tuple(float(x) for x in trans),
                    tuple(float(x) for x in (-rot[:, 2])),
                    2.0,
                )
                qc = evaluate_crestal_platform_depth_qc(
                    spec,
                    v_loc @ rot.T + trans,
                    f_loc,
                    thresholds=thr,
                    case_id="CASE-R4-P21",
                )
                diag = crestal_platform_depth_diagnostics([qc], case_tag="R4-P21")
                assert qc.status == exp_status and diag["status"] == exp_status, (
                    v_label,
                    scale_k,
                    pose_idx,
                    qc,
                )
                assert qc.perimeter_coverage_uncertainty_fraction > 0.0
                assert (
                    diag["sites"][0]["perimeter_coverage_uncertainty_fraction"]
                    == qc.perimeter_coverage_uncertainty_fraction
                )
                if exp_status == "UNKNOWN":
                    assert qc.passed is False and diag["passed"] is False
                    assert qc.perimeter_coverage_fraction == 0.0
                    assert qc.mean_subcrestal_depth_mm is None
                    assert qc.failure_reasons == ("NO_CRESTAL_SURFACE_COVERAGE",)
                else:
                    assert qc.passed is True and diag["passed"] is True
                    assert qc.perimeter_coverage_fraction > 1e-4 + qc.perimeter_coverage_uncertainty_fraction
                    assert qc.mean_subcrestal_depth_mm is not None
                    assert 0.5 <= qc.mean_subcrestal_depth_mm <= 1.5

    # 2. Multi-chord near-tangent ring (4 grazing chords each covering 0.25e-4, total 1e-4) -> 9/9 UNKNOWN.
    a4 = 2.0 * math.cos(alpha * 0.25)
    v4_parts: List[np.ndarray] = []
    f4_parts: List[np.ndarray] = []
    for k4, ang4 in enumerate((0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)):
        c4, s4 = math.cos(ang4), math.sin(ang4)
        rot_z = np.array([[c4, -s4, 0.0], [s4, c4, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        vq = np.array(
            [[-1.5, a4, 0.5], [1.5, a4, 0.5], [1.5, a4 + 0.5, 1.5], [-1.5, a4 + 0.5, 1.5]],
            dtype=np.float64,
        ) @ rot_z.T
        v4_parts.append(vq)
        f4_parts.append(_QUAD_FACES + 4 * k4)
    v4_all, f4_all = np.vstack(v4_parts), np.vstack(f4_parts)
    for pose_idx, rot, trans in _w16_poses():
        spec = CrestalPlatformSpec(
            "R46",
            tuple(float(x) for x in trans),
            tuple(float(x) for x in (-rot[:, 2])),
            2.0,
        )
        qc4 = evaluate_crestal_platform_depth_qc(
            spec, v4_all @ rot.T + trans, f4_all, thresholds=thr, case_id="CASE-R4-P21"
        )
        assert qc4.status == "UNKNOWN" and qc4.mean_subcrestal_depth_mm is None, (pose_idx, qc4)
        assert crestal_platform_depth_diagnostics([qc4])["status"] == "UNKNOWN"

    # 3. Witnessed local exposure violation on exact near-tangent cap (k=1.0) -> 9/9 FAIL with mean=None.
    a_exact = 2.0 * math.cos(alpha)
    v_cap_viol = np.array(
        [[-10.0, a_exact, -0.5], [10.0, a_exact, -0.5], [10.0, a_exact + 1.0, 1.5], [-10.0, a_exact + 1.0, 1.5]],
        dtype=np.float64,
    )
    for pose_idx, rot, trans in _w16_poses():
        spec = CrestalPlatformSpec(
            "R46",
            tuple(float(x) for x in trans),
            tuple(float(x) for x in (-rot[:, 2])),
            2.0,
        )
        qc_v = evaluate_crestal_platform_depth_qc(
            spec, v_cap_viol @ rot.T + trans, _QUAD_FACES, thresholds=thr, case_id="CASE-R4-P21"
        )
        assert qc_v.status == "FAIL" and qc_v.mean_subcrestal_depth_mm is None, pose_idx
        assert "CRESTAL_EXPOSURE_EXCEEDED" in qc_v.failure_reasons
        assert "NO_CRESTAL_SURFACE_COVERAGE" in qc_v.failure_reasons
        assert crestal_platform_depth_diagnostics([qc_v])["status"] == "FAIL"

    # 4. Mirror tamper guards: forged PASS with cov inside [1e-4, 1e-4 + cov_unc], or invalid cov_unc,
    #    MUST be rejected identically by CrestalPlatformDepthQC.validate() and crestal_depth_step.py
    #    (even when CrestalPlatformDepthQC.validate is monkeypatched to a no-op).
    a_pass = 2.0 * math.cos(alpha * 1.000001)
    v_cap_pass = np.array(
        [[-10.0, a_pass, 0.5], [10.0, a_pass, 0.5], [10.0, a_pass + 1.0, 1.5], [-10.0, a_pass + 1.0, 1.5]],
        dtype=np.float64,
    )
    _, rot8, trans8 = list(_w16_poses())[8]
    qc_p8 = evaluate_crestal_platform_depth_qc(
        CrestalPlatformSpec("R46", tuple(float(x) for x in trans8), tuple(float(x) for x in (-rot8[:, 2])), 2.0),
        v_cap_pass @ rot8.T + trans8,
        _QUAD_FACES,
        thresholds=thr,
        case_id="CASE-R4-P21",
    )
    assert qc_p8.status == "PASS" and qc_p8.perimeter_coverage_uncertainty_fraction > 2e-11
    forged_payloads = []
    # (a) Coverage strictly above 1e-4 + 1e-11 yet inside 1e-4 + cov_unc -> MUST fail closed!
    f_band = copy.copy(qc_p8)
    object.__setattr__(f_band, "perimeter_coverage_fraction", 1e-4 + 1.5e-11)
    forged_payloads.append(f_band)
    # (b) Inflated uncertainty straddling floor while claiming PASS -> MUST fail closed!
    f_infl = copy.copy(qc_p8)
    object.__setattr__(f_infl, "perimeter_coverage_uncertainty_fraction", 1e-9)
    forged_payloads.append(f_infl)
    # (c) Out-of-domain / non-exact uncertainty values -> MUST fail closed!
    for bad_unc in (-1e-12, 1.01, float("nan"), float("inf"), True):
        f_bad = copy.copy(qc_p8)
        object.__setattr__(f_bad, "perimeter_coverage_uncertainty_fraction", bad_unc)
        forged_payloads.append(f_bad)
    # (d) Non-zero uncertainty on 0-hit UNKNOWN record -> MUST fail closed!
    qc_empty = evaluate_crestal_platform_depth_qc(
        CrestalPlatformSpec("R46", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 2.0),
        np.array([[20.0, 0.0, 1.0], [22.0, 0.0, 1.0], [22.0, 2.0, 1.0], [20.0, 2.0, 1.0]], dtype=np.float64),
        _QUAD_FACES,
        thresholds=thr,
        case_id="CASE-R4-P21",
    )
    f_zero_hit = copy.copy(qc_empty)
    object.__setattr__(f_zero_hit, "perimeter_coverage_uncertainty_fraction", 1e-8)
    forged_payloads.append(f_zero_hit)

    for fp in forged_payloads:
        with pytest.raises(CrestalDepthQCError):
            CrestalPlatformDepthQC.validate(fp)

    monkeypatch.setattr(CrestalPlatformDepthQC, "validate", lambda self: None)
    for fp in forged_payloads:
        with pytest.raises(CrestalDepthStepError):
            crestal_platform_depth_diagnostics([fp], case_tag="R4-P21-TAMPER")


@pytest.mark.parametrize("ppm, expected", [(-1, "UNKNOWN"), (0, "UNKNOWN"), (1, "PASS")])
def test_21_audit_v2173r3_translated_crestal_coverage_floor(ppm: int, expected: str) -> None:
    """The edge and platform round in opposite directions after the same translation."""
    thr = CrestalDepthThresholds(0.0, 2.5, 0.0, 1.5, 2.5, 1.8)
    b = -2.4
    a = 2.0 * math.cos(math.pi * 1e-4 * (1.0 + ppm * 1e-6))
    center = np.array([0.0, b, 0.0])
    quad = np.array([
        [-10.0, b + a, 0.5], [10.0, b + a, 0.5],
        [10.0, b + a + 1.0, 1.5], [-10.0, b + a + 1.0, 1.5],
    ])
    for shift in (0.0, 300.0, 500.0):
        transform = np.eye(4)
        transform[1, 3] = shift
        fr.assert_rigid(transform)
        translation = transform[:3, 3]
        spec = CrestalPlatformSpec(
            "R46", tuple(float(x) for x in center + translation), (0.0, 0.0, -1.0), 2.0
        )
        qc = evaluate_crestal_platform_depth_qc(spec, quad + translation, _QUAD_FACES, thresholds=thr)
        diag = crestal_platform_depth_diagnostics([qc])
        site = diag["sites"][0]
        assert qc.status == diag["status"] == site["status"] == expected, shift
        assert qc.mean_subcrestal_depth_mm == site["mean_subcrestal_depth_mm"]
        if expected == "UNKNOWN":
            assert qc.mean_subcrestal_depth_mm is None
            assert qc.failure_reasons == ("NO_CRESTAL_SURFACE_COVERAGE",)
        else:
            assert qc.mean_subcrestal_depth_mm is not None
            assert qc.perimeter_coverage_fraction > 1e-4 + qc.perimeter_coverage_uncertainty_fraction
