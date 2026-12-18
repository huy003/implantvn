"""V2-116 pytest suite: Guided Drill-Key / Spoon-Handle Collision & Mouth-Opening Clearance QC.

Covers:
1. Exact rational vertical stack kinematics (engagement_height_mm, seated_height_mm,
   required_entry_height_mm, stack_minimum_drill_length_mm, opening_margin_mm) for posterior molar
   PASS/FAIL, drill-stop collars, keyless guides, and short drills < stack minimum.
2. ULP-safe exact boundary equality under SE(3) 1000 mm (never flips PASS -> FAIL across 16+ random
   SO(3) rotations + 1000 mm translations) while catching 1-ULP stack deficits and 1-nm 3D clearance deficits.
3. Continuous exact 3D cylinder-to-mesh clearance via Sutherland-Hodgman axial slab clipping:
   - 0.1 mm narrow adjacent cusp colliding with drill_key vs handpiece_head (including slab-straddling
     triangles with zero vertices inside [s_lo, s_hi], oblique rim-interior minima, and cap penetration).
4. Drill-key approach insertion tilt PASS/FAIL and SE(3) invariance.
5. Open/closed 2-manifold topology validation (MESH_TOPOLOGY_INVALID on empty, out-of-bounds,
   degenerate, non-manifold, inconsistent winding, and inverted closed components even beside open patches).
6. Forged PASS, sub-epsilon (-5e-13) tampering, EvilStr, @property descriptors, extra __dict__ keys,
   and full monkeypatch resistance in GuidedMouthOpeningAndKeyQC.validate() and drill_key_step.py.
7. Canonical ivn.phi_f06_guard reuse (zero duplicated regexes), zero-echo PHI/DICOM PS3.15/F06 blocking,
   clean Vietnamese & clinical allowlist, and 100% ReviewGraph immutability.
8. Real anonymized BlueSky demo bundles (real_lower & real_upper) pytest + __main__ smoke entrypoint.
"""
from __future__ import annotations

import ast
from collections import UserList, deque
from copy import deepcopy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
try:
    import pytest
except ModuleNotFoundError:  # standalone PythonSlicer 3.9.10 CLI execution without pytest
    class _NoPytestMark:
        def parametrize(self, *args: Any, **kwargs: Any):
            return lambda fn: fn

    class _NoPytest:
        mark = _NoPytestMark()
        MonkeyPatch = Any  # type: ignore[assignment]

    pytest = _NoPytest()  # type: ignore[assignment]
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn  # noqa: E402
import ivn.drill_key_qc as dk_mod  # noqa: E402
from ivn.drill_key_qc import (  # noqa: E402
    ALLOWED_FAILURE_REASONS,
    FAILURE_REASON_ORDER,
    DrillKeyQCError,
    GuidedHandpieceStackSpec,
    GuidedMouthOpeningAndKeyQC,
    MouthOpeningClearanceThresholds,
    PhiF06GuardError,
    evaluate_guided_mouth_opening_and_key_qc,
)
import ivn.phi_f06_guard as guard_mod  # noqa: E402
from ivn.phi_f06_guard import DICOM_FORBIDDEN_IDENTIFIER_TAGS  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402

try:
    import ImplantVNLib.logic.drill_key_step as step_mod  # noqa: E402
except ModuleNotFoundError as _imp_exc:
    if _imp_exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _step_path = _EXT_DIR / "ImplantVNLib" / "logic" / "drill_key_step.py"
    _spec = _ilu.spec_from_file_location("ImplantVNLib.logic.drill_key_step", _step_path)
    assert _spec is not None and _spec.loader is not None
    step_mod = _ilu.module_from_spec(_spec)
    sys.modules["ImplantVNLib.logic.drill_key_step"] = step_mod
    _spec.loader.exec_module(step_mod)

DrillKeyStepError = step_mod.DrillKeyStepError
guided_mouth_opening_and_key_diagnostics = step_mod.guided_mouth_opening_and_key_diagnostics


# =============================================================================
# Adversarial Subclasses & Geometry Builders
# =============================================================================


class _EvilStr(str):
    def __new__(cls, base: str, spoof: str = "PatientName=Leak") -> "_EvilStr":
        obj = super().__new__(cls, base)
        obj._spoof = spoof
        return obj

    def __str__(self) -> str:
        return self._spoof


class _EvilFloat(float):
    pass


class _EvilInt(int):
    pass


class _EvilList(list):
    pass


class _EvilTuple(tuple):
    pass


def _make_stack(
    *,
    site_id: str = "R46",
    platform_lps: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis_lps: Tuple[float, float, float] = (0.0, 0.0, -1.0),
    sleeve_offset_mm: float = 9.0,
    sleeve_height_mm: float = 4.0,
    drill_key_height_mm: float = 2.0,
    drill_key_outer_radius_mm: float = 3.0,
    drill_total_length_mm: float = 20.0,
    handpiece_head_height_mm: float = 13.0,
    handpiece_head_radius_mm: float = 5.0,
    drill_stop_thickness_mm: float = 0.0,
) -> GuidedHandpieceStackSpec:
    return GuidedHandpieceStackSpec(
        site_id=site_id,
        platform_lps=platform_lps,
        axis_lps=axis_lps,
        sleeve_offset_mm=sleeve_offset_mm,
        sleeve_height_mm=sleeve_height_mm,
        drill_key_height_mm=drill_key_height_mm,
        drill_key_outer_radius_mm=drill_key_outer_radius_mm,
        drill_total_length_mm=drill_total_length_mm,
        handpiece_head_height_mm=handpiece_head_height_mm,
        handpiece_head_radius_mm=handpiece_head_radius_mm,
        drill_stop_thickness_mm=drill_stop_thickness_mm,
    )


def _make_thresholds(
    *,
    available_inter_arch_opening_mm: float = 48.0,
    min_opening_margin_mm: float = 2.0,
    min_adjacent_tooth_clearance_mm: float = 0.5,
    max_insertion_tilt_for_key_deg: float = 15.0,
) -> MouthOpeningClearanceThresholds:
    return MouthOpeningClearanceThresholds(
        available_inter_arch_opening_mm=available_inter_arch_opening_mm,
        min_opening_margin_mm=min_opening_margin_mm,
        min_adjacent_tooth_clearance_mm=min_adjacent_tooth_clearance_mm,
        max_insertion_tilt_for_key_deg=max_insertion_tilt_for_key_deg,
    )


def _closed_box_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Outward-oriented closed box [x0, x1] x [y0, y1] x [z0, z1] (signed_volume > 0)."""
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
    return v, f


def _narrow_cusp_tetra_mesh(
    tip_xyz: Tuple[float, float, float],
    *,
    base_x: float,
    half_width_y: float = 0.05,
    z_lo: float,
    z_hi: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented 0.1 mm narrow cusp tetrahedron pointing in -X toward the stack axis."""
    tx, ty, tz = tip_xyz
    # Ensure outward positive signed volume: base at x = base_x > tx in YZ plane, tip at (tx, ty, tz).
    v = np.array(
        [
            [tx, ty, tz],
            [base_x, ty - half_width_y, z_lo],
            [base_x, ty + half_width_y, z_lo],
            [base_x, ty, z_hi],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [1, 2, 3],  # +X outer base
            [0, 3, 2],
            [0, 1, 3],
            [0, 2, 1],
        ],
        dtype=np.int64,
    )
    # Flip if signed volume is negative so tetrahedron is strictly outward-oriented.
    vol6 = float(np.dot(v[f[:, 0]].mean(axis=0), np.zeros(3)))
    c = v.mean(axis=0)
    vol6 = float(np.sum(np.einsum("ij,ij->i", v[f[:, 0]] - c, np.cross(v[f[:, 1]] - c, v[f[:, 2]] - c))))
    if vol6 < 0.0:
        f = f[:, [0, 2, 1]]
    return v, f


def _se3_1000mm(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    vec = rng.normal(size=3)
    t = (vec / float(np.linalg.norm(vec))) * 1000.0
    return rot, t


def _assert_zero_echo(exc_msg: str, payload: str, secret_tokens: Tuple[str, ...] = ()) -> None:
    assert payload not in exc_msg
    for tok in secret_tokens:
        assert tok not in exc_msg
    chunks = [
        c
        for c in (
            payload.replace("_", " ")
            .replace("-", " ")
            .replace(".", " ")
            .replace(":", " ")
            .replace("=", " ")
            .replace("/", " ")
            .replace("\\", " ")
            .replace("|", " ")
            .replace(";", " ")
            .split()
        )
        if len(c) >= 4 and c.lower() not in {"site", "case", "code", "field", "payload"}
    ]
    for ch in chunks:
        assert ch not in exc_msg


def _assert_all_plain_json_types(obj: Any) -> None:
    if obj is None:
        return
    t = type(obj)
    if t is bool or t is int:
        return
    if t is float:
        assert math.isfinite(obj)
        return
    if t is str:
        return
    if t is list:
        for item in obj:
            _assert_all_plain_json_types(item)
        return
    if t is dict:
        for k, v in obj.items():
            assert type(k) is str
            _assert_all_plain_json_types(v)
        return
    raise AssertionError(f"Non-plain JSON type leaked: {t}")


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (
            cand / "real_upper" / "manifest.json"
        ).is_file():
            return cand
    return None


# =============================================================================
# 1. API Surface, Canonical Guard Reuse & Zero Duplicated Regex Verification
# =============================================================================


def test_01_canonical_phi_f06_guard_reuse_and_closed_enum_surface() -> None:
    assert FAILURE_REASON_ORDER == (
        "MOUTH_OPENING_INSUFFICIENT",
        "OPENING_MARGIN_BELOW_MIN",
        "DRILL_KEY_ADJACENT_COLLISION",
        "HANDPIECE_ADJACENT_COLLISION",
        "DRILL_LENGTH_BELOW_STACK_MINIMUM",
        "KEY_INSERTION_TILT_EXCEEDED",
        "MESH_TOPOLOGY_INVALID",
    )
    assert ALLOWED_FAILURE_REASONS == frozenset(FAILURE_REASON_ORDER)
    assert dk_mod.PhiF06GuardError is guard_mod.PhiF06GuardError
    assert step_mod.PhiF06GuardError is guard_mod.PhiF06GuardError

    # Mechanically verify ZERO regex imports / duplicated regexes in BOTH new modules!
    for mod_path in (
        _REPO_ROOT / "ivn" / "drill_key_qc.py",
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "drill_key_step.py",
    ):
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(mod_path), feature_version=(3, 9))
        assert "re.compile" not in src
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "re" for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "re"


# =============================================================================
# 2. Analytical Posterior Molar Mouth-Opening Kinematics (PASS / FAIL / Stop / Keyless)
# =============================================================================


def test_02_analytical_posterior_molar_opening_pass_and_fail_modes() -> None:
    # Engagement = 9.0 + 2.0 + 20.0 + 13.0 = 44.0 mm
    # Seated (stop=1.5) = 9.0 + 2.0 + 1.5 + 13.0 = 25.5 mm
    # Stack minimum drill length = 9.0 + 2.0 + 1.5 = 12.5 mm
    spec = _make_stack(
        site_id="R47",
        sleeve_offset_mm=9.0,
        sleeve_height_mm=4.0,
        drill_key_height_mm=2.0,
        drill_total_length_mm=20.0,
        handpiece_head_height_mm=13.0,
        drill_stop_thickness_mm=1.5,
    )

    # (a) Adequate posterior opening: 47.5 mm -> margin = +3.5 mm >= 2.0 mm -> PASS
    qc_pass = evaluate_guided_mouth_opening_and_key_qc(
        spec,
        thresholds=_make_thresholds(available_inter_arch_opening_mm=47.5, min_opening_margin_mm=2.0),
    )
    assert qc_pass.passed is True and qc_pass.status == "PASS"
    assert qc_pass.failure_reasons == ()
    assert qc_pass.engagement_height_mm == pytest.approx(44.0, abs=1e-15)
    assert qc_pass.seated_height_mm == pytest.approx(25.5, abs=1e-15)
    assert qc_pass.required_entry_height_mm == pytest.approx(44.0, abs=1e-15)
    assert qc_pass.stack_minimum_drill_length_mm == pytest.approx(12.5, abs=1e-15)
    assert qc_pass.opening_margin_mm == pytest.approx(3.5, abs=1e-15)
    assert qc_pass.adjacent_mesh_evaluated is False and qc_pass.mesh_topology_valid is True
    assert qc_pass.drill_key_min_clearance_mm is None and qc_pass.handpiece_min_clearance_mm is None
    assert qc_pass.evidence_tier == "ESTIMATED"
    assert qc_pass.review_mode == "draft_ai"
    assert qc_pass.requires_doctor_confirmation is True
    assert qc_pass.phi_free is True

    # (b) Opening clears stack (+1.2 mm >= 0) but below safety margin (1.2 < 2.0) -> OPENING_MARGIN_BELOW_MIN only
    qc_low_margin = evaluate_guided_mouth_opening_and_key_qc(
        spec,
        thresholds=_make_thresholds(available_inter_arch_opening_mm=45.2, min_opening_margin_mm=2.0),
    )
    assert qc_low_margin.passed is False and qc_low_margin.status == "FAIL"
    assert qc_low_margin.opening_margin_mm == pytest.approx(1.2, abs=1e-15)
    assert qc_low_margin.failure_reasons == ("OPENING_MARGIN_BELOW_MIN",)

    # (c) Opening smaller than required entry stack (41.0 < 44.0 -> margin = -3.0 < 0) -> MOUTH_OPENING_INSUFFICIENT
    qc_insuff = evaluate_guided_mouth_opening_and_key_qc(
        spec,
        thresholds=_make_thresholds(available_inter_arch_opening_mm=41.0, min_opening_margin_mm=2.0),
    )
    assert qc_insuff.passed is False and qc_insuff.status == "FAIL"
    assert qc_insuff.opening_margin_mm == pytest.approx(-3.0, abs=1e-15)
    assert "MOUTH_OPENING_INSUFFICIENT" in qc_insuff.failure_reasons
    assert "OPENING_MARGIN_BELOW_MIN" in qc_insuff.failure_reasons

    # (d) Keyless system (drill_key_height_mm == 0.0, min_opening_margin_mm == 0.0)
    spec_keyless = _make_stack(drill_key_height_mm=0.0, drill_stop_thickness_mm=0.0)
    qc_keyless = evaluate_guided_mouth_opening_and_key_qc(
        spec_keyless,
        thresholds=_make_thresholds(available_inter_arch_opening_mm=42.0, min_opening_margin_mm=0.0),
    )
    assert qc_keyless.engagement_height_mm == pytest.approx(42.0, abs=1e-15)
    assert qc_keyless.seated_height_mm == pytest.approx(22.0, abs=1e-15)
    assert qc_keyless.opening_margin_mm == 0.0
    assert qc_keyless.passed is True


# =============================================================================
# 3. Exact Decimal/Fraction Boundary Equality & SE(3) 1000 mm Invariance
# =============================================================================


def test_03_exact_boundary_equality_ulp_safety_and_se3_1000mm_invariance() -> None:
    # Classic IEEE-754 decimal trap: in raw float64, 42.8 - (8.1 + 1.1 + 19.2 + 12.3) = 2.0999999999999943 < 2.1!
    assert (42.8 - (8.1 + 1.1 + 19.2 + 12.3)) < 2.1  # confirm raw float64 would falsely FAIL!

    spec0 = _make_stack(
        site_id="R37",
        platform_lps=(3.2, -7.4, 1.5),
        axis_lps=(0.0, 0.0, -1.0),
        sleeve_offset_mm=8.1,
        sleeve_height_mm=4.0,
        drill_key_height_mm=1.1,
        drill_key_outer_radius_mm=3.0,
        drill_total_length_mm=19.2,
        handpiece_head_height_mm=12.3,
        handpiece_head_radius_mm=5.0,
        drill_stop_thickness_mm=0.0,
    )
    thr_exact = _make_thresholds(
        available_inter_arch_opening_mm=42.8,  # exact 40.7 + 2.1
        min_opening_margin_mm=2.1,
        min_adjacent_tooth_clearance_mm=0.5,
        max_insertion_tilt_for_key_deg=15.0,
    )

    # Adjacent tooth box placed at exact x = 3.2 + (3.0 + 0.5) = 6.7 for key z in [1.5+8.1, 1.5+9.2] = [9.6, 10.7]
    # and a second box at exact x = 3.2 + (5.0 + 0.5) = 8.7 for handpiece z in [12.0, 18.0].
    v_key, f_key = _closed_box_mesh(6.7, 9.0, -8.4, -6.4, 9.6, 10.1)
    v_hp, f_hp = _closed_box_mesh(8.7, 11.0, -8.4, -6.4, 13.0, 18.0)
    v0 = np.vstack((v_key, v_hp))
    f0 = np.vstack((f_key, f_hp + len(v_key)))

    rad15 = math.radians(15.0)
    approach0 = np.array([math.sin(rad15), 0.0, -math.cos(rad15)], dtype=np.float64)

    ref = evaluate_guided_mouth_opening_and_key_qc(
        spec0,
        thresholds=thr_exact,
        adjacent_teeth_vertices_lps=v0,
        adjacent_teeth_faces=f0,
        key_approach_dir_lps=approach0,
    )
    assert ref.passed is True and ref.status == "PASS"
    assert ref.opening_margin_mm == 2.1
    assert ref.drill_key_min_clearance_mm == pytest.approx(0.5, abs=1e-12)
    assert ref.handpiece_min_clearance_mm == pytest.approx(0.5, abs=1e-12)
    assert ref.key_insertion_tilt_deg == pytest.approx(15.0, abs=1e-12)

    # Transform under 16 random SO(3) rotations + ||t|| = 1000 mm translations: NEVER flips!
    p0 = np.asarray(spec0.platform_lps, dtype=np.float64)
    a0 = np.asarray(spec0.axis_lps, dtype=np.float64)
    for seed in range(16):
        rot, t = _se3_1000mm(11600 + seed)
        p_t = rot @ p0 + t
        a_t = rot @ a0
        v_t = v0 @ rot.T + t
        d_t = rot @ approach0
        spec_t = _make_stack(
            site_id="R37",
            platform_lps=(float(p_t[0]), float(p_t[1]), float(p_t[2])),
            axis_lps=(float(a_t[0]), float(a_t[1]), float(a_t[2])),
            sleeve_offset_mm=8.1,
            sleeve_height_mm=4.0,
            drill_key_height_mm=1.1,
            drill_key_outer_radius_mm=3.0,
            drill_total_length_mm=19.2,
            handpiece_head_height_mm=12.3,
            handpiece_head_radius_mm=5.0,
            drill_stop_thickness_mm=0.0,
        )
        qc_t = evaluate_guided_mouth_opening_and_key_qc(
            spec_t,
            thresholds=thr_exact,
            adjacent_teeth_vertices_lps=v_t,
            adjacent_teeth_faces=f0,
            key_approach_dir_lps=d_t,
        )
        assert qc_t.passed is True and qc_t.status == "PASS", f"Boundary flipped at seed {seed}"
        assert abs(qc_t.engagement_height_mm - ref.engagement_height_mm) == 0.0
        assert abs(qc_t.opening_margin_mm - ref.opening_margin_mm) == 0.0
        assert abs(qc_t.drill_key_min_clearance_mm - ref.drill_key_min_clearance_mm) < 1e-11
        assert abs(qc_t.handpiece_min_clearance_mm - ref.handpiece_min_clearance_mm) < 1e-11
        assert abs(qc_t.key_insertion_tilt_deg - ref.key_insertion_tilt_deg) < 1e-11

    # Confirm ZERO boundary loosening: -1 ULP on available_inter_arch_opening_mm MUST FAIL!
    thr_minus_1ulp = _make_thresholds(
        available_inter_arch_opening_mm=math.nextafter(42.8, -math.inf),
        min_opening_margin_mm=2.1,
    )
    qc_1ulp = evaluate_guided_mouth_opening_and_key_qc(spec0, thresholds=thr_minus_1ulp)
    assert qc_1ulp.passed is False
    assert qc_1ulp.failure_reasons == ("OPENING_MARGIN_BELOW_MIN",)

    # Confirm 1 nm (1e-6 mm) 3D cusp deficit MUST FAIL across SE(3) 1000 mm!
    v_key_def, f_key_def = _closed_box_mesh(6.7 - 1e-6, 9.0, -8.4, -6.4, 9.6, 10.1)
    rot, t = _se3_1000mm(999)
    qc_def = evaluate_guided_mouth_opening_and_key_qc(
        _make_stack(
            site_id="R37",
            platform_lps=tuple((rot @ p0 + t).tolist()),  # type: ignore[arg-type]
            axis_lps=tuple((rot @ a0).tolist()),  # type: ignore[arg-type]
            sleeve_offset_mm=8.1,
            sleeve_height_mm=4.0,
            drill_key_height_mm=1.1,
            drill_key_outer_radius_mm=3.0,
            drill_total_length_mm=19.2,
            handpiece_head_height_mm=12.3,
            handpiece_head_radius_mm=5.0,
        ),
        thresholds=thr_exact,
        adjacent_teeth_vertices_lps=v_key_def @ rot.T + t,
        adjacent_teeth_faces=f_key_def,
    )
    assert qc_def.passed is False
    assert qc_def.failure_reasons == ("DRILL_KEY_ADJACENT_COLLISION",)


# =============================================================================
# 4. Continuous 3D 0.1 mm Narrow Adjacent Cusp Collisions (Drill Key vs Handpiece Head)
# =============================================================================


def test_04_narrow_01mm_adjacent_cusp_colliding_with_drill_key_vs_handpiece_head() -> None:
    # Stack at origin, axis=(0,0,-1) -> coronal +Z:
    # drill_key spans z in [9.0, 11.0], R_key = 3.0 mm
    # handpiece_head spans z in [11.0, 44.0], R_hp = 5.0 mm
    spec = _make_stack(
        site_id="R46",
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, -1.0),
        sleeve_offset_mm=9.0,
        sleeve_height_mm=4.0,
        drill_key_height_mm=2.0,
        drill_key_outer_radius_mm=3.0,
        drill_total_length_mm=20.0,
        handpiece_head_height_mm=13.0,
        handpiece_head_radius_mm=5.0,
    )
    thr = _make_thresholds(
        available_inter_arch_opening_mm=50.0,
        min_opening_margin_mm=2.0,
        min_adjacent_tooth_clearance_mm=0.5,
    )

    # (a) 0.1 mm wide narrow cusp poking 0.15 mm INSIDE drill_key at z=10.0 (tip x=2.85 < R_key=3.0),
    # while remaining below handpiece_head (z_hi=10.2 -> axial gap to z=11.0 is >= 0.8 mm > 0.5 mm)!
    v_cusp_key, f_cusp_key = _narrow_cusp_tetra_mesh(
        (2.85, 0.0, 10.0),
        base_x=7.0,
        half_width_y=0.05,  # total Y width = 0.10 mm!
        z_lo=8.5,
        z_hi=10.2,
    )
    qc_key = evaluate_guided_mouth_opening_and_key_qc(
        spec,
        thresholds=thr,
        adjacent_teeth_vertices_lps=v_cusp_key,
        adjacent_teeth_faces=f_cusp_key,
    )
    assert qc_key.passed is False and qc_key.status == "FAIL"
    assert qc_key.failure_reasons == ("DRILL_KEY_ADJACENT_COLLISION",)
    assert qc_key.drill_key_min_clearance_mm == pytest.approx(-0.15, abs=1e-9)
    assert qc_key.handpiece_min_clearance_mm is not None and qc_key.handpiece_min_clearance_mm >= 0.8 - 1e-9

    # (b) 0.1 mm wide tall adjacent molar cusp at z=14.0, tip x=4.80 (poking 0.20 mm INSIDE R_hp=5.0),
    # while clearing drill_key completely (radial 4.80 - 3.0 = 1.80 mm, axial 13.5 - 11.0 = 2.50 mm)!
    v_cusp_hp, f_cusp_hp = _narrow_cusp_tetra_mesh(
        (4.80, 0.0, 14.0),
        base_x=8.5,
        half_width_y=0.05,  # total Y width = 0.10 mm!
        z_lo=13.5,
        z_hi=15.0,
    )
    qc_hp = evaluate_guided_mouth_opening_and_key_qc(
        spec,
        thresholds=thr,
        adjacent_teeth_vertices_lps=v_cusp_hp,
        adjacent_teeth_faces=f_cusp_hp,
    )
    assert qc_hp.passed is False and qc_hp.status == "FAIL"
    assert qc_hp.failure_reasons == ("HANDPIECE_ADJACENT_COLLISION",)
    assert qc_hp.handpiece_min_clearance_mm == pytest.approx(-0.20, abs=1e-9)
    assert qc_hp.drill_key_min_clearance_mm is not None and qc_hp.drill_key_min_clearance_mm > 2.5

    # (c) Slab-straddling 0.1 mm vertical ridge spanning z=5.0 to z=16.0 with ZERO vertices inside
    # drill_key slab [9.0, 11.0]: ridge edge at x=2.90 (< R_key=3.0, < R_hp=5.0) -> collides with BOTH!
    v_straddle = np.array(
        [
            [2.90, 0.0, 5.0],
            [2.90, 0.0, 16.0],
            [7.0, -0.05, 5.0],
            [7.0, 0.05, 5.0],
            [7.0, -0.05, 16.0],
            [7.0, 0.05, 16.0],
        ],
        dtype=np.float64,
    )
    # Closed triangular prism (all vertices at z=5.0 or z=16.0, zero vertices in [9.0, 11.0]!)
    f_straddle = np.array(
        [
            [0, 3, 2],
            [1, 4, 5],
            [0, 1, 5],
            [0, 5, 3],
            [0, 2, 4],
            [0, 4, 1],
            [2, 3, 5],
            [2, 5, 4],
        ],
        dtype=np.int64,
    )
    qc_both = evaluate_guided_mouth_opening_and_key_qc(
        spec,
        thresholds=thr,
        adjacent_teeth_vertices_lps=v_straddle,
        adjacent_teeth_faces=f_straddle,
    )
    assert qc_both.passed is False
    assert qc_both.failure_reasons == (
        "DRILL_KEY_ADJACENT_COLLISION",
        "HANDPIECE_ADJACENT_COLLISION",
    )
    assert qc_both.drill_key_min_clearance_mm == pytest.approx(-0.10, abs=1e-9)
    assert qc_both.handpiece_min_clearance_mm == pytest.approx(-2.10, abs=1e-9)

    # Verify SE(3) 1000 mm invariance (< 1e-11 mm) on the 0.1 mm narrow cusp collision!
    for seed in range(10):
        rot, t = _se3_1000mm(4400 + seed)
        spec_rot = _make_stack(
            site_id="R46",
            platform_lps=tuple(t.tolist()),  # type: ignore[arg-type]
            axis_lps=tuple((rot @ np.array([0.0, 0.0, -1.0])).tolist()),  # type: ignore[arg-type]
        )
        qc_rot = evaluate_guided_mouth_opening_and_key_qc(
            spec_rot,
            thresholds=thr,
            adjacent_teeth_vertices_lps=v_cusp_key @ rot.T + t,
            adjacent_teeth_faces=f_cusp_key,
        )
        assert qc_rot.failure_reasons == ("DRILL_KEY_ADJACENT_COLLISION",)
        assert abs(qc_rot.drill_key_min_clearance_mm - qc_key.drill_key_min_clearance_mm) < 1e-11
        assert abs(qc_rot.handpiece_min_clearance_mm - qc_key.handpiece_min_clearance_mm) < 1e-11


def test_05_oblique_face_rim_interior_minimum_and_cap_penetration_exact() -> None:
    spec = _make_stack(
        sleeve_offset_mm=9.0,
        sleeve_height_mm=4.0,
        drill_key_height_mm=2.0,  # key cylinder z in [9.0, 11.0], R=3.0, top rim at (r=3.0, z=11.0)
        drill_key_outer_radius_mm=3.0,
        drill_total_length_mm=20.0,
        handpiece_head_height_mm=13.0,
        handpiece_head_radius_mm=2.0,
    )
    thr = _make_thresholds(
        available_inter_arch_opening_mm=50.0,
        min_opening_margin_mm=1.0,
        min_adjacent_tooth_clearance_mm=0.5,
    )

    # Open 2-manifold oblique triangle whose closest point to key BOTTOM rim (3.0, 0.0, 9.0) is strictly
    # in the triangle's INTERIOR at (3.3, 0.0, 8.6) -> exact Euclidean distance = hypot(0.3, 0.4) = 0.50 mm!
    # All vertices remain at z <= 9.2 and x >= 2.82 > R_hp = 2.0 (so handpiece clearance > 2.0 mm).
    q_star = np.array([3.3, 0.0, 8.6])
    u_tan = np.array([0.8, 0.0, 0.6])  # normal = (0.6, 0.0, -0.8) pointing from rim (3.0,0,9.0) to (3.3,0,8.6)
    v_tan = np.array([0.0, 1.0, 0.0])
    v_obl = np.array(
        [
            q_star - 0.6 * u_tan - 2.0 * v_tan,
            q_star - 0.6 * u_tan + 2.0 * v_tan,
            q_star + 1.5 * u_tan,
        ],
        dtype=np.float64,
    )
    f_obl = np.array([[0, 1, 2]], dtype=np.int64)
    # Note: all 3 vertices have distance > 1.5 mm from the key cylinder; ONLY the interior hits 0.500000 mm!
    qc_obl = evaluate_guided_mouth_opening_and_key_qc(
        spec,
        thresholds=thr,
        adjacent_teeth_vertices_lps=v_obl,
        adjacent_teeth_faces=f_obl,
    )
    assert qc_obl.drill_key_min_clearance_mm == pytest.approx(0.5, abs=1e-11)
    assert qc_obl.passed is True

    # Shift triangle inward by 0.10 mm toward key rim -> exact interior clearance = 0.40 mm < 0.50 mm -> FAIL!
    n_hat = np.array([0.6, 0.0, -0.8])
    qc_obl_fail = evaluate_guided_mouth_opening_and_key_qc(
        spec,
        thresholds=thr,
        adjacent_teeth_vertices_lps=v_obl - 0.10 * n_hat[None, :],
        adjacent_teeth_faces=f_obl,
    )
    assert qc_obl_fail.drill_key_min_clearance_mm == pytest.approx(0.4, abs=1e-11)
    assert qc_obl_fail.passed is False
    assert "DRILL_KEY_ADJACENT_COLLISION" in qc_obl_fail.failure_reasons


# =============================================================================
# 5. Short Drill < Stack Minimum & Key Insertion Tilt Checks
# =============================================================================


def test_06_short_drill_below_stack_minimum_and_key_approach_tilt() -> None:
    # Stack minimum = sleeve_offset (9.0) + drill_key_height (2.0) + drill_stop (1.5) = 12.5 mm.
    spec_exact_min = _make_stack(
        sleeve_offset_mm=9.0,
        sleeve_height_mm=4.0,
        drill_key_height_mm=2.0,
        drill_total_length_mm=12.5,
        handpiece_head_height_mm=13.0,
        drill_stop_thickness_mm=1.5,
    )
    qc_exact = evaluate_guided_mouth_opening_and_key_qc(
        spec_exact_min,
        thresholds=_make_thresholds(available_inter_arch_opening_mm=40.0, min_opening_margin_mm=1.0),
    )
    assert qc_exact.passed is True
    assert qc_exact.stack_minimum_drill_length_mm == 12.5

    # Short drill 12.499999 mm (< 12.5 mm) -> DRILL_LENGTH_BELOW_STACK_MINIMUM
    spec_short = _make_stack(
        sleeve_offset_mm=9.0,
        sleeve_height_mm=4.0,
        drill_key_height_mm=2.0,
        drill_total_length_mm=math.nextafter(12.5, -math.inf),
        handpiece_head_height_mm=13.0,
        drill_stop_thickness_mm=1.5,
    )
    qc_short = evaluate_guided_mouth_opening_and_key_qc(
        spec_short,
        thresholds=_make_thresholds(available_inter_arch_opening_mm=40.0, min_opening_margin_mm=1.0),
    )
    assert qc_short.passed is False and qc_short.status == "FAIL"
    assert qc_short.failure_reasons == ("DRILL_LENGTH_BELOW_STACK_MINIMUM",)

    # Key approach tilt > max_insertion_tilt_for_key_deg (22 deg > 15 deg) -> KEY_INSERTION_TILT_EXCEEDED
    rad22 = math.radians(22.0)
    qc_tilt = evaluate_guided_mouth_opening_and_key_qc(
        _make_stack(axis_lps=(0.0, 0.0, -1.0)),
        thresholds=_make_thresholds(
            available_inter_arch_opening_mm=50.0,
            max_insertion_tilt_for_key_deg=15.0,
        ),
        key_approach_dir_lps=(0.0, math.sin(rad22), -math.cos(rad22)),
    )
    assert qc_tilt.passed is False and qc_tilt.status == "FAIL"
    assert qc_tilt.key_insertion_tilt_deg == pytest.approx(22.0, abs=1e-11)
    assert qc_tilt.failure_reasons == ("KEY_INSERTION_TILT_EXCEEDED",)


# =============================================================================
# 6. Mesh Topology Invalidity & Strict Input Type / Bounds Hardening
# =============================================================================


def test_07_mesh_topology_invalid_cases_and_malformed_input_rejection() -> None:
    spec = _make_stack()
    thr = _make_thresholds(available_inter_arch_opening_mm=50.0)
    v_box, f_box = _closed_box_mesh(6.0, 8.0, -1.0, 1.0, 9.0, 11.0)

    invalid_meshes: List[Tuple[str, Any, Any]] = [
        ("empty_faces", v_box, np.empty((0, 3), dtype=np.int64)),
        ("too_few_verts", np.array([[6.0, 0.0, 10.0], [7.0, 0.0, 10.0]]), np.array([[0, 1, 0]])),
        ("neg_face_idx", v_box, np.vstack((f_box, [[-1, 0, 1]]))),
        ("oob_face_idx", v_box, np.vstack((f_box, [[0, 1, 99]]))),
        ("index_degen_face", v_box, np.vstack((f_box, [[0, 0, 1]]))),
        (
            "collinear_zero_area",
            np.array([[6.0, 0.0, 9.0], [7.0, 0.0, 10.0], [8.0, 0.0, 11.0]]),
            np.array([[0, 1, 2]], dtype=np.int64),
        ),
        (
            "nonmanifold_3faces_on_edge",
            np.vstack((v_box, [[9.5, 0.0, 9.5]])),
            np.vstack((f_box, [[0, 1, len(v_box)]])),
        ),
        ("inconsistent_winding", v_box, np.vstack((f_box[:1, [0, 2, 1]], f_box[1:]))),
        ("inverted_closed_box", v_box, f_box[:, [0, 2, 1]]),
        (
            "open_patch_plus_inverted_closed_box",
            np.vstack((v_box, [[12.0, 0.0, 9.0], [13.0, 0.0, 9.0], [12.0, 1.0, 10.0]])),
            np.vstack((f_box[:, [0, 2, 1]], [[8, 9, 10]])),
        ),
    ]

    for case_name, bad_v, bad_f in invalid_meshes:
        qc_bad = evaluate_guided_mouth_opening_and_key_qc(
            spec,
            thresholds=thr,
            adjacent_teeth_vertices_lps=bad_v,
            adjacent_teeth_faces=bad_f,
        )
        assert qc_bad.passed is False and qc_bad.status == "FAIL", case_name
        assert qc_bad.adjacent_mesh_evaluated is True, case_name
        assert qc_bad.mesh_topology_valid is False, case_name
        assert qc_bad.drill_key_min_clearance_mm is None, case_name
        assert qc_bad.handpiece_min_clearance_mm is None, case_name
        assert qc_bad.failure_reasons == ("MESH_TOPOLOGY_INVALID",), case_name

    # Malformed programming inputs MUST fail closed with DrillKeyQCError
    with pytest.raises(DrillKeyQCError):
        evaluate_guided_mouth_opening_and_key_qc(spec, thresholds=thr, adjacent_teeth_vertices_lps=v_box)
    with pytest.raises(DrillKeyQCError):
        evaluate_guided_mouth_opening_and_key_qc(spec, thresholds=thr, adjacent_teeth_faces=f_box)
    with pytest.raises(DrillKeyQCError):
        _make_stack(sleeve_offset_mm=4.0, sleeve_height_mm=5.0)
    with pytest.raises(DrillKeyQCError):
        _make_stack(drill_key_height_mm=-0.1)
    with pytest.raises(DrillKeyQCError):
        _make_stack(drill_stop_thickness_mm=-0.1)
    with pytest.raises(DrillKeyQCError):
        _make_thresholds(max_insertion_tilt_for_key_deg=95.0)
    with pytest.raises(DrillKeyQCError):
        _make_stack(axis_lps=(0.0, 0.0, 0.0))

    for bad_scalar in (True, False, np.bool_(True), float("nan"), float("inf"), -float("inf"), 10**400, 1e200, _EvilFloat(5.0), _EvilInt(5)):
        with pytest.raises(DrillKeyQCError):
            _make_stack(sleeve_offset_mm=bad_scalar)  # type: ignore[arg-type]
        with pytest.raises(DrillKeyQCError):
            _make_thresholds(available_inter_arch_opening_mm=bad_scalar)  # type: ignore[arg-type]

    for bad_seq in (UserList([0.0, 0.0, -1.0]), deque([0.0, 0.0, -1.0]), (x for x in (0.0, 0.0, -1.0)), _EvilTuple((0.0, 0.0, -1.0))):
        with pytest.raises(DrillKeyQCError):
            _make_stack(axis_lps=bad_seq)  # type: ignore[arg-type]
        with pytest.raises(DrillKeyQCError):
            evaluate_guided_mouth_opening_and_key_qc(spec, thresholds=thr, key_approach_dir_lps=bad_seq)


# =============================================================================
# 7. Forged PASS, Sub-Epsilon Tampering, @property, EvilStr & Monkeypatch Defense
# =============================================================================


def test_08_tamper_proof_and_monkeypatch_proof_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    v_cusp, f_cusp = _narrow_cusp_tetra_mesh((2.80, 0.0, 10.0), base_x=7.0, z_lo=9.2, z_hi=10.5)
    qc_fail = evaluate_guided_mouth_opening_and_key_qc(
        _make_stack(site_id="R46"),
        thresholds=_make_thresholds(available_inter_arch_opening_mm=50.0, min_adjacent_tooth_clearance_mm=0.5),
        adjacent_teeth_vertices_lps=v_cusp,
        adjacent_teeth_faces=f_cusp,
    )
    assert qc_fail.passed is False

    v_safe, f_safe = _closed_box_mesh(7.0, 9.0, -1.0, 1.0, 9.2, 10.5)
    qc_ok = evaluate_guided_mouth_opening_and_key_qc(
        _make_stack(site_id="R46"),
        thresholds=_make_thresholds(available_inter_arch_opening_mm=50.0, min_adjacent_tooth_clearance_mm=0.5),
        adjacent_teeth_vertices_lps=v_safe,
        adjacent_teeth_faces=f_safe,
    )
    assert qc_ok.passed is True

    # 1. Forging passed=True / status="PASS" / failure_reasons=() via object.__setattr__
    forged1 = deepcopy(qc_fail)
    object.__setattr__(forged1, "passed", True)
    object.__setattr__(forged1, "status", "PASS")
    object.__setattr__(forged1, "failure_reasons", ())
    with pytest.raises(DrillKeyQCError):
        forged1.validate()
    with pytest.raises((DrillKeyStepError, PhiF06GuardError)):
        guided_mouth_opening_and_key_diagnostics([forged1])

    # 2. Sub-threshold (-2e-9 mm beyond 1e-9 ULP tol) forged drill_key_min_clearance_mm below 0.5 claiming PASS
    forged_sub = deepcopy(qc_ok)
    object.__setattr__(forged_sub, "drill_key_min_clearance_mm", 0.5 - 2e-9)
    with pytest.raises(DrillKeyQCError):
        forged_sub.validate()
    with pytest.raises(DrillKeyStepError):
        guided_mouth_opening_and_key_diagnostics([forged_sub])

    # 3. Governance tampering (requires_doctor_confirmation=False, review_mode="approved", evidence_tier="CLINICAL")
    for field_name, bad_val in (
        ("requires_doctor_confirmation", False),
        ("review_mode", "approved"),
        ("evidence_tier", "CLINICAL"),
        ("phi_free", False),
        ("frame", "RAS"),
        ("opening_margin_mm", qc_ok.opening_margin_mm + 1e-12),
    ):
        forged_gov = deepcopy(qc_ok)
        object.__setattr__(forged_gov, field_name, bad_val)
        with pytest.raises(DrillKeyQCError):
            forged_gov.validate()
        with pytest.raises(DrillKeyStepError):
            guided_mouth_opening_and_key_diagnostics([forged_gov])

    # 4. Instance-level validate shadowing & extra __dict__ attribute injection
    forged_shadow = deepcopy(qc_fail)
    object.__setattr__(forged_shadow, "validate", lambda: None)
    with pytest.raises(PhiF06GuardError):
        GuidedMouthOpeningAndKeyQC.validate(forged_shadow)
    with pytest.raises(PhiF06GuardError):
        guided_mouth_opening_and_key_diagnostics([forged_shadow])

    # 5. Subclass with @property spoofing passed=True
    class _SubQC(GuidedMouthOpeningAndKeyQC):
        @property
        def passed(self) -> bool:  # type: ignore[override]
            return True

    sub_inst = object.__new__(_SubQC)
    for k, val in object.__getattribute__(qc_fail, "__dict__").items():
        if k != "passed":
            object.__setattr__(sub_inst, k, val)
    with pytest.raises(PhiF06GuardError):
        GuidedMouthOpeningAndKeyQC.validate(sub_inst)
    with pytest.raises(PhiF06GuardError):
        guided_mouth_opening_and_key_diagnostics([sub_inst])

    # 6. EvilStr key injection in __dict__
    forged_evil_key = deepcopy(qc_ok)
    raw_d = object.__getattribute__(forged_evil_key, "__dict__")
    val_site = raw_d.pop("site_id")
    raw_d[_EvilStr("site_id")] = val_site
    with pytest.raises(PhiF06GuardError):
        forged_evil_key.validate()
    with pytest.raises(PhiF06GuardError):
        guided_mouth_opening_and_key_diagnostics([forged_evil_key])

    # 7. Full monkeypatch of GuidedMouthOpeningAndKeyQC.validate + module symbols + json.dumps:
    # drill_key_step.guided_mouth_opening_and_key_diagnostics MUST STILL catch forged1!
    monkeypatch.setattr(GuidedMouthOpeningAndKeyQC, "validate", lambda self: None)
    monkeypatch.setattr(GuidedHandpieceStackSpec, "validate", lambda self: None)
    monkeypatch.setattr(MouthOpeningClearanceThresholds, "validate", lambda self: None)
    monkeypatch.setattr(dk_mod, "GuidedMouthOpeningAndKeyQC", object)
    monkeypatch.setattr(guard_mod, "validate_clean_identifier", lambda v, **kw: str(v))
    monkeypatch.setattr(json, "dumps", lambda *a, **kw: "{}")

    with pytest.raises(DrillKeyStepError):
        guided_mouth_opening_and_key_diagnostics([forged1])
    assert guided_mouth_opening_and_key_diagnostics([qc_ok])["overall_status"] == "PASS"
    with pytest.raises(PhiF06GuardError) as exc_phi:
        guided_mouth_opening_and_key_diagnostics([qc_ok], case_tag="PatientName=NguyenVanA")
    _assert_zero_echo(str(exc_phi.value), "PatientName=NguyenVanA", ("NguyenVanA",))


# =============================================================================
# 8. Zero-Echo PHI / DICOM PS3.15 / F06 Blocking & Clean Vietnamese Allowlist
# =============================================================================


@pytest.mark.parametrize(
    ("bad_id", "secret"),
    [
        ("PatientName=NguyenVanA", "NguyenVanA"),
        ("SITEPatientID_9912", "9912"),
        ("AccessionNumber-SYN88", "SYN88"),
        ("StudyID=ABCD123", "ABCD123"),
        ("MRN12345", "12345"),
        ("SITEDOB19850412", "19850412"),
        ("CCCD07909912", "07909912"),
        ("BHYT-GD479", "GD479"),
        ("Benh_Nhan_TranB", "TranB"),
        ("Ho_Va_Ten:LeVanC", "LeVanC"),
        ("bs.huy@clinic.vn", "clinic"),
        ("+84 912 345 678", "345"),
        ("123-45-6789", "6789"),
        ("123:456:7890", "7890"),
        ("/".join(("", "Users", "alice", "scan.dcm")), "alice"),
        ("C" + ":\\temp\\scan.dcm", "temp"),
        ("rel/path", "path"),
        ("Hounsfield_850", "850"),
        ("Hòunsfield 850", "850"),
        ("mật độ xương 900", "900"),
        ("SITEHU850", "850"),
        ("SITEGV500", "500"),
        ("D/2", "D/2"),
        ("SITED2", "SITED2"),
        ("Misch_Bone", "Misch"),
        ("cortical_bone", "cortical"),
        ("trabecular_1", "trabecular"),
        ("BMD_085", "085"),
        ("IMP\u202e46", "IMP"),
        ("\u0410BC-46", "46"),  # Cyrillic homoglyph 'А'
    ],
)
def test_09_phi_dicom_f06_zero_echo_rejection(bad_id: str, secret: str) -> None:
    with pytest.raises(PhiF06GuardError) as exc_s:
        _make_stack(site_id=bad_id)
    _assert_zero_echo(str(exc_s.value), bad_id, (secret,))
    assert exc_s.value.__cause__ is None

    qc_ok = evaluate_guided_mouth_opening_and_key_qc(_make_stack(), thresholds=_make_thresholds())
    with pytest.raises(PhiF06GuardError) as exc_d:
        guided_mouth_opening_and_key_diagnostics([qc_ok], case_tag=bad_id)
    _assert_zero_echo(str(exc_d.value), bad_id, (secret,))
    assert exc_d.value.__cause__ is None


def test_10_all_48_dicom_ps315_tags_and_evil_str_blocked_and_clean_vietnamese_allowed() -> None:
    qc_ok = evaluate_guided_mouth_opening_and_key_qc(_make_stack(), thresholds=_make_thresholds())

    for tag in sorted(DICOM_FORBIDDEN_IDENTIFIER_TAGS):
        with pytest.raises(PhiF06GuardError) as e1:
            _make_stack(site_id=tag)
        assert tag not in str(e1.value)
        with pytest.raises(PhiF06GuardError) as e2:
            guided_mouth_opening_and_key_diagnostics([qc_ok], case_tag=tag)
        assert tag not in str(e2.value)

    with pytest.raises(PhiF06GuardError):
        _make_stack(site_id=_EvilStr("R46"))  # type: ignore[arg-type]
    with pytest.raises(PhiF06GuardError):
        guided_mouth_opening_and_key_diagnostics([qc_ok], case_tag=_EvilStr("case"))  # type: ignore[arg-type]
    with pytest.raises(DrillKeyStepError):
        guided_mouth_opening_and_key_diagnostics(_EvilList([qc_ok]))

    # Clean clinical, Vietnamese UTF-8, edge-case "site_name", and 120-char IDs MUST PASS!
    long_clean_id = "R46_" + ("M" * 116)
    for clean_id in (
        "IMP-46",
        "R36",
        "Guide-16",
        "ARCH-U1",
        "QUAD-1",
        "3D",
        "site_name",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "vùng_răng_hàm_46",
        long_clean_id,
    ):
        qc_pass = evaluate_guided_mouth_opening_and_key_qc(
            _make_stack(site_id=clean_id),
            thresholds=_make_thresholds(available_inter_arch_opening_mm=50.0),
        )
        qc_fail = evaluate_guided_mouth_opening_and_key_qc(
            _make_stack(site_id=clean_id),
            thresholds=_make_thresholds(available_inter_arch_opening_mm=30.0),
        )
        diag_p = guided_mouth_opening_and_key_diagnostics([qc_pass], case_tag=clean_id)
        diag_f = guided_mouth_opening_and_key_diagnostics([qc_fail], case_tag=clean_id)
        assert diag_p["overall_status"] == "PASS" and diag_p["passed"] is True
        assert diag_f["overall_status"] == "FAIL" and diag_f["passed"] is False
        assert diag_f["failed_site_ids"] == [clean_id]
        _assert_all_plain_json_types(diag_p)
        _assert_all_plain_json_types(diag_f)
        json.dumps(diag_p, allow_nan=False, ensure_ascii=False)
        json.dumps(diag_f, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 9. ReviewGraph 100% Immutability & Multi-Site / Empty Diagnostics Summary
# =============================================================================


def test_11_review_graph_immutability_and_summary_aggregation() -> None:
    rg = ReviewGraph()
    rg.add(Artifact(id="seg", kind="segmentation"))
    rg.add(Artifact(id="plan", kind="implant_plan", depends_on=["seg"]))
    rg.transition("seg", "under_review", by="dr.minh", note="check")
    rg.transition("seg", "approved", by="dr.minh", note="ok")

    a_before = deepcopy(rg.a)
    log_before = deepcopy(rg.log)

    qc_p = evaluate_guided_mouth_opening_and_key_qc(
        _make_stack(site_id="R36"),
        thresholds=_make_thresholds(available_inter_arch_opening_mm=50.0),
    )
    qc_f = evaluate_guided_mouth_opening_and_key_qc(
        _make_stack(site_id="R47", drill_total_length_mm=24.0),
        thresholds=_make_thresholds(available_inter_arch_opening_mm=46.0),  # req=48 -> margin=-2
    )

    s_single = guided_mouth_opening_and_key_diagnostics(qc_p, case_tag="arch_lower", review_graph=rg)
    assert s_single["overall_status"] == "PASS" and s_single["site_count"] == 1
    assert s_single["evidence_tier"] == "ESTIMATED"
    assert s_single["review_mode"] == "draft_ai"
    assert s_single["requires_doctor_confirmation"] is True
    assert s_single["phi_free"] is True
    assert s_single["review_graph_provided"] is True
    assert s_single["review_graph_artifact_count"] == 2
    assert s_single["review_graph_mutated"] is False

    s_multi = guided_mouth_opening_and_key_diagnostics([qc_p, qc_f], case_tag="arch_lower", review_graph=rg)
    assert s_multi["overall_status"] == "FAIL" and s_multi["passed"] is False
    assert s_multi["site_count"] == 2 and s_multi["n_passed"] == 1 and s_multi["n_failed"] == 1
    assert s_multi["min_opening_margin_mm"] == pytest.approx(-2.0, abs=1e-15)
    assert s_multi["max_required_entry_height_mm"] == pytest.approx(48.0, abs=1e-15)
    assert "MOUTH_OPENING_INSUFFICIENT" in s_multi["failure_reasons"]

    s_empty = guided_mouth_opening_and_key_diagnostics([], case_tag="arch_empty", review_graph=rg)
    assert s_empty["overall_status"] == "UNKNOWN" and s_empty["passed"] is False
    assert s_empty["min_opening_margin_mm"] is None
    assert s_empty["failure_reasons"] == ["NO_QC_RESULTS_PROVIDED"]

    # Confirm ZERO mutation of ReviewGraph across all 3 calls!
    assert rg.a == a_before
    assert rg.log == log_before
    assert rg.a["plan"].state == "draft_ai"

    # Forged ReviewGraph subclass must fail closed
    class _FakeGraph(ReviewGraph):
        pass

    with pytest.raises(DrillKeyStepError):
        guided_mouth_opening_and_key_diagnostics([qc_p], review_graph=_FakeGraph())


# =============================================================================
# 10. Real Anonymized BlueSky Demo Bundles (real_lower & real_upper) Smoke
# =============================================================================


def _extract_clean_posterior_tooth_roi(
    verts_lps: np.ndarray,
    faces: np.ndarray,
    *,
    upper: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract a clean open 2-manifold posterior crown ROI directly from a real full-arch IOS mesh."""
    from ivn.mesh_ops import _build_edge_table, _face_labels, _pinch_vertices, mesh_topology_report

    up_tuple = (0.0, 0.0, -1.0) if upper else (0.0, 0.0, 1.0)
    occlusal = np.asarray(up_tuple, dtype=np.float64)
    cusp = verts_lps[int(np.argmax(verts_lps @ occlusal))]

    rel = verts_lps - cusp[None, :]
    rel_occ = rel @ occlusal
    rel_lat = np.linalg.norm(rel - rel_occ[:, None] * occlusal[None, :], axis=1)
    v_in_roi = (rel_occ >= -8.0) & (rel_lat <= 10.0)
    f_cur = faces[np.all(v_in_roi[faces], axis=1)]
    v_base = verts_lps

    for _ in range(8):
        u_idx, inv = np.unique(f_cur, return_inverse=True)
        v_cur = np.ascontiguousarray(v_base[u_idx], dtype=np.float64)
        f_cur = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int64)
        p0, p1, p2 = v_cur[f_cur[:, 0]], v_cur[f_cur[:, 1]], v_cur[f_cur[:, 2]]
        ab, ac, bc = p1 - p0, p2 - p0, p2 - p1
        twice_a = np.linalg.norm(np.cross(ab, ac), axis=1)
        max_e = np.maximum(
            np.maximum(np.linalg.norm(ab, axis=1), np.linalg.norm(ac, axis=1)),
            np.linalg.norm(bc, axis=1),
        )
        deg_f = (
            (f_cur[:, 0] == f_cur[:, 1])
            | (f_cur[:, 1] == f_cur[:, 2])
            | (f_cur[:, 0] == f_cur[:, 2])
            | (twice_a <= 1e-12 * max_e * max_e)
            | (0.5 * twice_a <= 1e-12)
        )
        if bool(np.any(deg_f)):
            f_cur = f_cur[~deg_f]
            v_base = v_cur
            continue
        et = _build_edge_table(f_cur, len(v_cur))
        bad_face = np.zeros(len(f_cur), dtype=bool)
        if bool(np.any(et.group_count > 2)):
            for st, cnt in zip(
                et.group_start[et.group_count > 2].tolist(),
                et.group_count[et.group_count > 2].tolist(),
            ):
                bad_face[et.order[st : st + cnt] // 3] = True
        two_m = et.group_count == 2
        if bool(np.any(two_m)):
            st2 = et.group_start[two_m]
            h0, h1 = et.order[st2], et.order[st2 + 1]
            inc = et.a[h0] == et.a[h1]
            if bool(np.any(inc)):
                bad_face[h0[inc] // 3] = True
                bad_face[h1[inc] // 3] = True
        pinch_v = _pinch_vertices(f_cur, et, len(v_cur))
        if bool(pinch_v.any()):
            bad_face |= pinch_v[f_cur].any(axis=1)
        if bool(bad_face.any()):
            f_cur = f_cur[~bad_face]
            v_base = v_cur
            continue
        ncomp, comp_lab = _face_labels(et)
        if ncomp > 1:
            counts = np.bincount(comp_lab)
            f_cur = f_cur[comp_lab == int(np.argmax(counts))]
            v_base = v_cur
            continue
        v_base = v_cur
        break

    u_idx, inv = np.unique(f_cur, return_inverse=True)
    roi_v = np.ascontiguousarray(v_base[u_idx], dtype=np.float64)
    roi_f = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int64)
    rep = mesh_topology_report(roi_v, roi_f, area_tol_mm2=1e-12)
    assert (
        rep.n_index_degenerate_faces == 0
        and rep.n_zero_area_faces == 0
        and rep.n_nonmanifold_edges == 0
        and rep.n_inconsistent_edges == 0
        and rep.n_pinch_vertices == 0
        and rep.n_nonmanifold_vertices == 0
    )
    cusp_roi = roi_v[int(np.argmax(roi_v @ occlusal))]
    return roi_v, roi_f, cusp_roi, occlusal


def run_single_real_case_smoke(case_key: str, *, bundle_root: Path) -> Dict[str, Any]:
    """Run PASS + collision FAIL + SE(3) 1000 mm invariance + diagnostics smoke on one real bundle."""
    from ImplantVNLib.logic.real_sample import get_real_bundle, real_bundle_dir

    t0 = time.perf_counter()
    upper = case_key == "real_upper"
    if (real_bundle_dir(case_key) / "manifest.json").is_file() and real_bundle_dir(case_key).resolve() == (
        bundle_root / case_key
    ).resolve():
        bundle = get_real_bundle(case_key)
    else:
        prev_env = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
        os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = str(bundle_root)
        try:
            bundle = get_real_bundle(case_key)
        finally:
            if prev_env is None:
                os.environ.pop("IMPLANTVN_DEMO_BUNDLE_DIR", None)
            else:
                os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = prev_env
    ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
    v_full = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    f_full = np.asarray(ios_mesh.faces, dtype=np.int64)

    roi_v, roi_f, cusp_lps, occlusal = _extract_clean_posterior_tooth_roi(v_full, f_full, upper=upper)
    apical_axis = -occlusal  # platform -> apex

    # Lateral edentulous offset direction orthogonal to occlusal axis, away from the cropped adjacent tooth ROI.
    roi_center = roi_v.mean(axis=0)
    horiz = np.array([1.0 if roi_center[0] >= 0.0 else -1.0, 0.0, 0.0], dtype=np.float64)
    horiz = horiz - float(np.dot(horiz, occlusal)) * occlusal
    horiz /= float(np.linalg.norm(horiz))

    # Place platform 10.0 mm apical to cusp_lps so the drill key [9.0, 11.0] straddles the adjacent cusp height!
    roi_rel_h = np.linalg.norm(
        (roi_v - roi_center[None, :]) - ((roi_v - roi_center[None, :]) @ occlusal)[:, None] * occlusal[None, :],
        axis=1,
    )
    r_tooth_max = float(np.max(roi_rel_h))
    platform_safe = roi_center - 10.0 * occlusal + (r_tooth_max + 6.5) * horiz
    platform_collide = cusp_lps - 10.0 * occlusal + 1.5 * horiz

    site_label = "R16" if upper else "R46"
    spec_safe = _make_stack(
        site_id=site_label,
        platform_lps=(float(platform_safe[0]), float(platform_safe[1]), float(platform_safe[2])),
        axis_lps=(float(apical_axis[0]), float(apical_axis[1]), float(apical_axis[2])),
        sleeve_offset_mm=9.0,
        sleeve_height_mm=4.0,
        drill_key_height_mm=2.0,
        drill_key_outer_radius_mm=2.8,
        drill_total_length_mm=20.0,
        handpiece_head_height_mm=13.0,
        handpiece_head_radius_mm=4.8,
        drill_stop_thickness_mm=0.0,
    )
    thr_ok = _make_thresholds(
        available_inter_arch_opening_mm=48.0,
        min_opening_margin_mm=2.0,
        min_adjacent_tooth_clearance_mm=0.5,
        max_insertion_tilt_for_key_deg=15.0,
    )

    qc_safe = evaluate_guided_mouth_opening_and_key_qc(
        spec_safe,
        thresholds=thr_ok,
        adjacent_teeth_vertices_lps=roi_v,
        adjacent_teeth_faces=roi_f,
        key_approach_dir_lps=apical_axis,
    )
    assert qc_safe.mesh_topology_valid is True
    assert qc_safe.passed is True and qc_safe.status == "PASS"
    assert qc_safe.drill_key_min_clearance_mm is not None and qc_safe.drill_key_min_clearance_mm >= 0.5
    assert qc_safe.handpiece_min_clearance_mm is not None and qc_safe.handpiece_min_clearance_mm >= 0.5

    # Colliding posterior placement right next to the real adjacent molar cusp -> FAIL!
    spec_col = replace(
        spec_safe,
        site_id=f"{site_label}_col",
        platform_lps=(float(platform_collide[0]), float(platform_collide[1]), float(platform_collide[2])),
    )
    qc_col = evaluate_guided_mouth_opening_and_key_qc(
        spec_col,
        thresholds=thr_ok,
        adjacent_teeth_vertices_lps=roi_v,
        adjacent_teeth_faces=roi_f,
        key_approach_dir_lps=apical_axis,
    )
    assert qc_col.mesh_topology_valid is True
    assert qc_col.passed is False and qc_col.status == "FAIL"
    assert bool(
        set(qc_col.failure_reasons) & {"DRILL_KEY_ADJACENT_COLLISION", "HANDPIECE_ADJACENT_COLLISION"}
    )

    # SE(3) 1000 mm invariance directly on the real clinical tooth ROI mesh!
    rot, t_vec = _se3_1000mm(1161 if upper else 1160)
    p_rot = rot @ platform_safe + t_vec
    a_rot = rot @ apical_axis
    v_rot = roi_v @ rot.T + t_vec
    qc_se3 = evaluate_guided_mouth_opening_and_key_qc(
        replace(
            spec_safe,
            platform_lps=(float(p_rot[0]), float(p_rot[1]), float(p_rot[2])),
            axis_lps=(float(a_rot[0]), float(a_rot[1]), float(a_rot[2])),
        ),
        thresholds=thr_ok,
        adjacent_teeth_vertices_lps=v_rot,
        adjacent_teeth_faces=roi_f,
        key_approach_dir_lps=a_rot,
    )
    se3_key_err = abs(float(qc_se3.drill_key_min_clearance_mm) - float(qc_safe.drill_key_min_clearance_mm))
    se3_hp_err = abs(float(qc_se3.handpiece_min_clearance_mm) - float(qc_safe.handpiece_min_clearance_mm))
    assert se3_key_err < 1e-11 and se3_hp_err < 1e-11

    rg = ReviewGraph()
    rg.add(Artifact(id="guide_qc", kind="guide"))
    snap = (deepcopy(rg.a), deepcopy(rg.log))
    diag = guided_mouth_opening_and_key_diagnostics([qc_safe, qc_col], case_tag=case_key, review_graph=rg)
    assert (rg.a, rg.log) == snap
    assert diag["overall_status"] == "FAIL" and diag["n_passed"] == 1 and diag["n_failed"] == 1
    assert diag["phi_free"] is True and diag["requires_doctor_confirmation"] is True
    json.dumps(diag, allow_nan=False, ensure_ascii=False)

    elapsed = time.perf_counter() - t0
    return {
        "case_key": case_key,
        "roi_verts": int(len(roi_v)),
        "roi_faces": int(len(roi_f)),
        "safe_key_clr_mm": float(qc_safe.drill_key_min_clearance_mm),
        "safe_hp_clr_mm": float(qc_safe.handpiece_min_clearance_mm),
        "collide_key_clr_mm": float(qc_col.drill_key_min_clearance_mm),
        "collide_hp_clr_mm": float(qc_col.handpiece_min_clearance_mm),
        "se3_1000mm_max_err_mm": max(se3_key_err, se3_hp_err),
        "elapsed_s": elapsed,
    }


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_12_real_lower_and_real_upper_guided_mouth_opening_and_drill_key_qc(case_key: str) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in sandbox environment")
    metrics = run_single_real_case_smoke(case_key, bundle_root=bundle_root)
    assert metrics["roi_faces"] >= 50
    assert metrics["se3_1000mm_max_err_mm"] < 1e-11


# =============================================================================
# 11. AUDIT-V2116 R2 Mandatory Regression Proof (P1-2, P1-3, P1-4, P2-1..P2-3)
# =============================================================================


def test_13_r2_p1_2_keyless_1lipschitz_disk_distance_and_16x_se3_invariance() -> None:
    """P1-2: Keyless mode (drill_key_height_mm==0.0) uses continuous 1-Lipschitz 3D disk distance >= 0 across 16x SE(3)."""
    spec0 = _make_stack(
        site_id="R46",
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, -1.0),
        sleeve_offset_mm=10.0,
        sleeve_height_mm=4.0,
        drill_key_height_mm=0.0,
        drill_key_outer_radius_mm=3.0,
        drill_total_length_mm=20.0,
        handpiece_head_height_mm=12.0,
        handpiece_head_radius_mm=5.0,
        drill_stop_thickness_mm=2.0,
    )
    thr = _make_thresholds(
        available_inter_arch_opening_mm=48.0,
        min_opening_margin_mm=2.0,
        min_adjacent_tooth_clearance_mm=0.5,
        max_insertion_tilt_for_key_deg=15.0,
    )

    # 1. Flat triangle on s=10.0 inside R=3.0 + second triangle at rho=2.5 (prior bug jumped -2.667 -> 0.0 in 15/16 SE(3))
    v_flat = np.array(
        [
            [0.0, 0.0, 10.0],
            [1.0, 0.0, 10.0],
            [0.0, 1.0, 10.0],
            [2.5, 0.0, 10.0],
            [2.8, 0.5, 10.0],
            [2.8, -0.5, 10.0],
        ],
        dtype=np.float64,
    )
    f_flat = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    q0 = evaluate_guided_mouth_opening_and_key_qc(
        spec0, thresholds=thr, adjacent_teeth_vertices_lps=v_flat, adjacent_teeth_faces=f_flat
    )
    assert q0.drill_key_min_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert q0.passed is False and "DRILL_KEY_ADJACENT_COLLISION" in q0.failure_reasons

    # 2. Positive keyless distance triangle at (3.3, 0, 10.4) -> hypot(0.3, 0.4) = 0.5 mm exact boundary PASS
    v_out = np.array([[3.3, 0.0, 10.4], [5.3, 0.0, 10.4], [3.3, 2.0, 10.4]], dtype=np.float64)
    f_out = np.array([[0, 1, 2]], dtype=np.int64)
    q_out0 = evaluate_guided_mouth_opening_and_key_qc(
        spec0, thresholds=thr, adjacent_teeth_vertices_lps=v_out, adjacent_teeth_faces=f_out
    )
    assert q_out0.drill_key_min_clearance_mm == pytest.approx(0.5, abs=1e-12)
    assert q_out0.passed is True

    # Verify BOTH meshes across 16x SE(3) 1000 mm poses: zero verdict flips, < 1e-11 mm drift!
    p0 = np.asarray(spec0.platform_lps, dtype=np.float64)
    a0 = np.asarray(spec0.axis_lps, dtype=np.float64)
    for seed in range(16):
        rot, t = _se3_1000mm(11620 + seed)
        sp_t = replace(
            spec0,
            platform_lps=tuple((rot @ p0 + t).tolist()),  # type: ignore[arg-type]
            axis_lps=tuple((rot @ a0).tolist()),  # type: ignore[arg-type]
        )
        qt = evaluate_guided_mouth_opening_and_key_qc(
            sp_t, thresholds=thr, adjacent_teeth_vertices_lps=v_flat @ rot.T + t, adjacent_teeth_faces=f_flat
        )
        assert qt.passed is False and qt.failure_reasons == q0.failure_reasons
        assert qt.drill_key_min_clearance_mm is not None and qt.drill_key_min_clearance_mm >= -1e-15
        assert abs(qt.drill_key_min_clearance_mm - q0.drill_key_min_clearance_mm) < 1e-11

        qot = evaluate_guided_mouth_opening_and_key_qc(
            sp_t, thresholds=thr, adjacent_teeth_vertices_lps=v_out @ rot.T + t, adjacent_teeth_faces=f_out
        )
        assert qot.passed is True
        assert abs(qot.drill_key_min_clearance_mm - q_out0.drill_key_min_clearance_mm) < 1e-11


def test_14_r2_p1_3_unwelded_stl_soup_topology_welding() -> None:
    """P1-3: Unwelded STL-soup inverted closed mesh & duplicate faces fail closed; valid unwelded soup passes."""
    spec = _make_stack(site_id="R46")
    thr = _make_thresholds(available_inter_arch_opening_mm=50.0, min_adjacent_tooth_clearance_mm=0.5)
    v_box, f_box = _closed_box_mesh(6.0, 8.0, -1.0, 1.0, 9.0, 11.0)

    # Build unwelded STL soup (36 distinct vertices for 12 triangles)
    v_soup_ok = v_box[f_box].reshape(-1, 3)
    f_soup_ok = np.arange(len(v_soup_ok), dtype=np.int64).reshape(-1, 3)

    # 1. Valid unwelded STL soup outward box MUST PASS (including at SE(3) 1000 mm)
    q_ok = evaluate_guided_mouth_opening_and_key_qc(
        spec, thresholds=thr, adjacent_teeth_vertices_lps=v_soup_ok, adjacent_teeth_faces=f_soup_ok
    )
    assert q_ok.mesh_topology_valid is True and q_ok.passed is True

    rot, t = _se3_1000mm(11630)
    sp_t = replace(
        spec,
        platform_lps=tuple((rot @ np.asarray(spec.platform_lps) + t).tolist()),  # type: ignore[arg-type]
        axis_lps=tuple((rot @ np.asarray(spec.axis_lps)).tolist()),  # type: ignore[arg-type]
    )
    q_ok_t = evaluate_guided_mouth_opening_and_key_qc(
        sp_t, thresholds=thr, adjacent_teeth_vertices_lps=v_soup_ok @ rot.T + t, adjacent_teeth_faces=f_soup_ok
    )
    assert q_ok_t.mesh_topology_valid is True and q_ok_t.passed is True

    # 2. Unwelded STL soup inverted box (36v/12f) MUST FAIL MESH_TOPOLOGY_INVALID
    f_inv = f_box[:, [0, 2, 1]]
    v_soup_inv = v_box[f_inv].reshape(-1, 3)
    f_soup_inv = np.arange(len(v_soup_inv), dtype=np.int64).reshape(-1, 3)
    q_inv = evaluate_guided_mouth_opening_and_key_qc(
        spec, thresholds=thr, adjacent_teeth_vertices_lps=v_soup_inv, adjacent_teeth_faces=f_soup_inv
    )
    assert q_inv.mesh_topology_valid is False and q_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 3. Unwelded duplicate face (same or opposite winding) MUST FAIL MESH_TOPOLOGY_INVALID
    v_dup = np.vstack((v_soup_ok, v_soup_ok[:3]))
    f_dup = np.arange(len(v_dup), dtype=np.int64).reshape(-1, 3)
    q_dup = evaluate_guided_mouth_opening_and_key_qc(
        spec, thresholds=thr, adjacent_teeth_vertices_lps=v_dup, adjacent_teeth_faces=f_dup
    )
    assert q_dup.mesh_topology_valid is False and q_dup.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 4. Unwelded 2-face zero-volume pancake (opposite winding) MUST FAIL MESH_TOPOLOGY_INVALID
    tri = np.array([[6.0, 0.0, 9.0], [7.0, 0.0, 9.0], [6.0, 1.0, 10.0]], dtype=np.float64)
    v_pan = np.vstack((tri, tri[[0, 2, 1]]))
    f_pan = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    q_pan = evaluate_guided_mouth_opening_and_key_qc(
        spec, thresholds=thr, adjacent_teeth_vertices_lps=v_pan, adjacent_teeth_faces=f_pan
    )
    assert q_pan.mesh_topology_valid is False and q_pan.failure_reasons == ("MESH_TOPOLOGY_INVALID",)


def test_15_r2_p1_4_duplicate_site_id_exact_and_nfc_nfd_rejected() -> None:
    """P1-4: Reject duplicate site_id (exact and NFC/NFD equivalent) in guided_mouth_opening_and_key_diagnostics."""
    thr = _make_thresholds(available_inter_arch_opening_mm=50.0)
    qc_nfc = evaluate_guided_mouth_opening_and_key_qc(_make_stack(site_id="v\u00f9ng_46"), thresholds=thr)
    qc_nfd = evaluate_guided_mouth_opening_and_key_qc(_make_stack(site_id="vu\u0300ng_46"), thresholds=thr)
    with pytest.raises(DrillKeyStepError, match="DUPLICATE_SITE_ID"):
        guided_mouth_opening_and_key_diagnostics([qc_nfc, qc_nfc])
    with pytest.raises(DrillKeyStepError, match="DUPLICATE_SITE_ID"):
        guided_mouth_opening_and_key_diagnostics([qc_nfc, qc_nfd])


def test_16_r2_p2_1_half_step_se3_stability_p2_2_monkeypatch_and_p2_3_tight_cylinder_lb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-1 half-step SE(3) stability, P2-2 import-bound validation, and P2-3 tight cylinder lower bound."""
    # P2-1: Half-step quantization traps (x = 3.5 + 0.5e-12 and tilt = 15.0 + 0.5e-12) NEVER flip across 16x SE(3)!
    spec0 = _make_stack(site_id="R46", drill_key_outer_radius_mm=3.0, handpiece_head_radius_mm=5.0)
    thr0 = _make_thresholds(
        available_inter_arch_opening_mm=50.0,
        min_adjacent_tooth_clearance_mm=0.5,
        max_insertion_tilt_for_key_deg=15.0,
    )
    v_half, f_half = _closed_box_mesh(3.5 + 0.5e-12, 6.0, -1.0, 1.0, 9.2, 10.5)
    rad_half = math.radians(15.0 + 0.5e-12)
    app_half = np.array([math.sin(rad_half), 0.0, -math.cos(rad_half)], dtype=np.float64)
    p0 = np.asarray(spec0.platform_lps, dtype=np.float64)
    a0 = np.asarray(spec0.axis_lps, dtype=np.float64)
    ref = evaluate_guided_mouth_opening_and_key_qc(
        spec0,
        thresholds=thr0,
        adjacent_teeth_vertices_lps=v_half,
        adjacent_teeth_faces=f_half,
        key_approach_dir_lps=app_half,
    )
    assert ref.passed is True
    for seed in range(16):
        rot, t = _se3_1000mm(11640 + seed)
        sp_t = replace(
            spec0,
            platform_lps=tuple((rot @ p0 + t).tolist()),  # type: ignore[arg-type]
            axis_lps=tuple((rot @ a0).tolist()),  # type: ignore[arg-type]
        )
        qt = evaluate_guided_mouth_opening_and_key_qc(
            sp_t,
            thresholds=thr0,
            adjacent_teeth_vertices_lps=v_half @ rot.T + t,
            adjacent_teeth_faces=f_half,
            key_approach_dir_lps=rot @ app_half,
        )
        assert qt.passed is True and qt.status == "PASS", f"Half-step flipped at seed {seed}"
        assert abs(qt.drill_key_min_clearance_mm - ref.drill_key_min_clearance_mm) < 1e-11
        assert abs(qt.key_insertion_tilt_deg - ref.key_insertion_tilt_deg) < 1e-11
        diag = guided_mouth_opening_and_key_diagnostics([qt])
        assert diag["overall_status"] == "PASS"

    # P2-3: Tight physical cylinder lower bound (-min(R, 0.5*H) - 1e-9, and >= -1e-9 when H == 0) in BOTH layers
    spec_short_key = _make_stack(site_id="R46", drill_key_height_mm=1.0, drill_key_outer_radius_mm=3.0)
    v_safe, f_safe = _closed_box_mesh(7.0, 9.0, -1.0, 1.0, 9.2, 10.5)
    qc_short = evaluate_guided_mouth_opening_and_key_qc(
        spec_short_key, thresholds=thr0, adjacent_teeth_vertices_lps=v_safe, adjacent_teeth_faces=f_safe
    )
    forged_h1 = deepcopy(qc_short)
    object.__setattr__(forged_h1, "drill_key_min_clearance_mm", -2.5)
    object.__setattr__(forged_h1, "passed", False)
    object.__setattr__(forged_h1, "status", "FAIL")
    object.__setattr__(forged_h1, "failure_reasons", ("DRILL_KEY_ADJACENT_COLLISION",))
    with pytest.raises(DrillKeyQCError):
        forged_h1.validate()
    with pytest.raises(DrillKeyStepError):
        guided_mouth_opening_and_key_diagnostics([forged_h1])

    spec_h0 = _make_stack(site_id="R46", drill_key_height_mm=0.0, drill_key_outer_radius_mm=3.0)
    qc_h0 = evaluate_guided_mouth_opening_and_key_qc(
        spec_h0, thresholds=thr0, adjacent_teeth_vertices_lps=v_safe, adjacent_teeth_faces=f_safe
    )
    forged_h0 = deepcopy(qc_h0)
    object.__setattr__(forged_h0, "drill_key_min_clearance_mm", -0.01)
    object.__setattr__(forged_h0, "passed", False)
    object.__setattr__(forged_h0, "status", "FAIL")
    object.__setattr__(forged_h0, "failure_reasons", ("DRILL_KEY_ADJACENT_COLLISION",))
    with pytest.raises(DrillKeyQCError):
        forged_h0.validate()
    with pytest.raises(DrillKeyStepError):
        guided_mouth_opening_and_key_diagnostics([forged_h0])

    # P2-2: Monkeypatching StackSpec.validate / Thresholds.validate / QC.validate CANNOT bypass evaluate() or QC.validate()!
    bad_spec = deepcopy(spec0)
    object.__setattr__(bad_spec, "sleeve_height_mm", 99.0)
    bad_axis_spec = deepcopy(spec0)
    object.__setattr__(bad_axis_spec, "axis_lps", (10.0, 0.0, 0.0))
    bad_r_spec = deepcopy(spec0)
    object.__setattr__(bad_r_spec, "drill_key_outer_radius_mm", -3.0)
    bad_thr = deepcopy(thr0)
    object.__setattr__(bad_thr, "max_insertion_tilt_for_key_deg", 999.0)

    monkeypatch.setattr(GuidedHandpieceStackSpec, "validate", lambda self: None)
    monkeypatch.setattr(MouthOpeningClearanceThresholds, "validate", lambda self: None)
    for sp_bad, th_bad in (
        (bad_spec, thr0),
        (bad_axis_spec, thr0),
        (bad_r_spec, thr0),
        (spec0, bad_thr),
    ):
        with pytest.raises(DrillKeyQCError):
            evaluate_guided_mouth_opening_and_key_qc(sp_bad, thresholds=th_bad)
    forged_qc = deepcopy(qc_short)
    object.__setattr__(forged_qc, "stack_spec", bad_spec)
    with pytest.raises(DrillKeyQCError):
        GuidedMouthOpeningAndKeyQC.validate(forged_qc)
    monkeypatch.setattr(GuidedMouthOpeningAndKeyQC, "validate", lambda self: None)
    with pytest.raises(DrillKeyQCError):
        forged_qc.to_clean_dict()


# =============================================================================
# 12. AUDIT-V2116R R3 Mandatory Regression Proof (P1-1, P1-2, P2-1, P2-2, P3-1)
# =============================================================================


def test_17_r3_p1_1_plane_touching_boxes_64x_se3_and_recentered_convex_poly_distance() -> None:
    """P1-1: Closed 2x2x2 mm boxes touching s_lo, s_hi, hp_s_hi, and keyless hp_s_lo yield 0/64 flips across SE(3) 1000 mm."""
    thr = _make_thresholds(
        available_inter_arch_opening_mm=50.0,
        min_opening_margin_mm=2.0,
        min_adjacent_tooth_clearance_mm=0.5,
        max_insertion_tilt_for_key_deg=15.0,
    )
    spec_std = _make_stack(
        site_id="R46",
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, -1.0),
        sleeve_offset_mm=9.0,
        sleeve_height_mm=4.0,
        drill_key_height_mm=2.0,
        drill_key_outer_radius_mm=3.0,
        drill_total_length_mm=20.0,
        handpiece_head_height_mm=13.0,
        handpiece_head_radius_mm=5.0,
        drill_stop_thickness_mm=0.0,
    )
    spec_keyless = _make_stack(
        site_id="R46",
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, -1.0),
        sleeve_offset_mm=10.0,
        sleeve_height_mm=4.0,
        drill_key_height_mm=0.0,
        drill_key_outer_radius_mm=3.0,
        drill_total_length_mm=20.0,
        handpiece_head_height_mm=13.0,
        handpiece_head_radius_mm=5.0,
        drill_stop_thickness_mm=0.0,
    )

    plane_touching_cases = (
        ("touch_s_lo", spec_std, _closed_box_mesh(8.0, 10.0, -1.0, 1.0, 7.0, 9.0), 5.0, None),
        ("touch_s_hi", spec_std, _closed_box_mesh(8.0, 10.0, -1.0, 1.0, 11.0, 13.0), 5.0, 3.0),
        ("touch_hp_s_hi", spec_std, _closed_box_mesh(8.0, 10.0, -1.0, 1.0, 44.0, 46.0), None, 3.0),
        ("touch_keyless_hp_s_lo", spec_keyless, _closed_box_mesh(8.0, 10.0, -1.0, 1.0, 8.0, 10.0), 5.0, 3.0),
    )

    for label, spec0, (v0, f0), exp_key_mm, exp_hp_mm in plane_touching_cases:
        ref = evaluate_guided_mouth_opening_and_key_qc(
            spec0,
            thresholds=thr,
            adjacent_teeth_vertices_lps=v0,
            adjacent_teeth_faces=f0,
        )
        assert ref.mesh_topology_valid is True, label
        assert ref.passed is True and ref.status == "PASS" and ref.failure_reasons == (), label
        if exp_key_mm is not None:
            assert ref.drill_key_min_clearance_mm == pytest.approx(exp_key_mm, abs=1e-13), label
        if exp_hp_mm is not None:
            assert ref.handpiece_min_clearance_mm == pytest.approx(exp_hp_mm, abs=1e-13), label

        p0 = np.asarray(spec0.platform_lps, dtype=np.float64)
        a0 = np.asarray(spec0.axis_lps, dtype=np.float64)
        max_se3_err = 0.0
        for seed in range(4000, 4064):
            rot, t_vec = _se3_1000mm(seed)
            sp_t = replace(
                spec0,
                platform_lps=tuple((rot @ p0 + t_vec).tolist()),  # type: ignore[arg-type]
                axis_lps=tuple((rot @ a0).tolist()),  # type: ignore[arg-type]
            )
            qt = evaluate_guided_mouth_opening_and_key_qc(
                sp_t,
                thresholds=thr,
                adjacent_teeth_vertices_lps=v0 @ rot.T + t_vec,
                adjacent_teeth_faces=f0,
            )
            assert qt.passed is True and qt.status == "PASS" and qt.failure_reasons == (), f"{label}@seed={seed}"
            err = max(
                abs(float(qt.drill_key_min_clearance_mm) - float(ref.drill_key_min_clearance_mm)),
                abs(float(qt.handpiece_min_clearance_mm) - float(ref.handpiece_min_clearance_mm)),
            )
            if err > max_se3_err:
                max_se3_err = err
        assert max_se3_err <= 1e-12, f"{label} max_SE3_err={max_se3_err}"

    # Identity sub-ULP slab-grazing tetrahedron at y=20 mm, z_top=9.0+5e-14 (expected key_clr == +17.0 mm)
    v_tet = np.array(
        [
            [0.0, 20.0, 9.0 + 5e-14],
            [-2.5, 24.0, 5.0],
            [2.5, 24.0, 5.0],
            [0.0, 21.0, 4.0],
        ],
        dtype=np.float64,
    )
    f_tet = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]], dtype=np.int64)
    c_tet = v_tet.mean(axis=0)
    vol6 = float(
        np.sum(np.einsum("ij,ij->i", v_tet[f_tet[:, 0]] - c_tet, np.cross(v_tet[f_tet[:, 1]] - c_tet, v_tet[f_tet[:, 2]] - c_tet)))
    )
    if vol6 < 0.0:
        f_tet = f_tet[:, [0, 2, 1]]
    qc_tet = evaluate_guided_mouth_opening_and_key_qc(
        spec_std,
        thresholds=thr,
        adjacent_teeth_vertices_lps=v_tet,
        adjacent_teeth_faces=f_tet,
    )
    assert qc_tet.passed is True and qc_tet.drill_key_min_clearance_mm == pytest.approx(17.0, abs=1e-12)

    # Far tiny valid horizontal triangle at y=50,000 mm (expected +49,997.0 mm in both normal & keyless modes)
    v_far = np.array([[-2e-9, 50000.0, 10.0], [2e-9, 50000.0, 10.0], [0.0, 50005.0, 10.0]], dtype=np.float64)
    f_far = np.array([[0, 1, 2]], dtype=np.int64)
    for sp_far in (spec_std, spec_keyless):
        qc_far = evaluate_guided_mouth_opening_and_key_qc(
            sp_far,
            thresholds=thr,
            adjacent_teeth_vertices_lps=v_far,
            adjacent_teeth_faces=f_far,
        )
        assert qc_far.passed is True
        assert qc_far.drill_key_min_clearance_mm == pytest.approx(49997.0, abs=1e-9)

    # Direct unit checks on _min_dist_origin_convex_poly_3d (inside, on-edge, just-outside, duplicate verts)
    u_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    assert dk_mod._min_dist_origin_convex_poly_3d(
        [np.array([-1.0, -1.0, 0.0]), np.array([2.0, -1.0, 0.0]), np.array([-1.0, 2.0, 0.0])],
        u_z,
    ) == 0.0
    assert dk_mod._min_dist_origin_convex_poly_3d(
        [np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([2.0, 0.0, 0.0])],
        u_z,
    ) == pytest.approx(0.0, abs=1e-15)
    assert dk_mod._min_dist_origin_convex_poly_3d(
        [
            np.array([1e-12, -1.0, 0.0]),
            np.array([1e-12, -1.0 + 1e-15, 0.0]),
            np.array([1e-12, 1.0, 0.0]),
            np.array([2.0, 0.0, 0.0]),
            np.array([1e-12, -1.0, 0.0]),
        ],
        u_z,
    ) == pytest.approx(1e-12, abs=1e-15)


@pytest.mark.parametrize(
    ("sid_a", "sid_b", "guard_rejects_early"),
    [
        ("R46", "\uff32\uff14\uff16", True),
        ("fi_46", "\ufb01_46", False),
        ("R46_2", "R46_\u00b2", False),
        ("IV_46", "\u2163_46", False),
    ],
)
def test_18_r3_p1_2_nfkc_compatibility_duplicate_site_ids_rejected(
    sid_a: str,
    sid_b: str,
    guard_rejects_early: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2 (V2-105 aligned): NFKC compatibility twins (fullwidth, ligature, superscript, Roman numeral) never
    succeed. Fullwidth digits are rejected IMMEDIATELY at spec construction with FORBIDDEN_UNICODE_CATEGORY
    (zero echo) by the hardened canonical guard; guard-clean compatibility twins (ligature / superscript /
    Roman numeral) still hit the multi-site DUPLICATE_SITE_ID path, and an identity-normalize monkeypatch
    can only make them fail closed (never pass)."""
    import unicodedata as _ud

    assert _ud.normalize("NFC", sid_a) != _ud.normalize("NFC", sid_b)
    assert _ud.normalize("NFKC", sid_a) == _ud.normalize("NFKC", sid_b)

    thr = _make_thresholds(available_inter_arch_opening_mm=50.0)
    qa = evaluate_guided_mouth_opening_and_key_qc(_make_stack(site_id=sid_a), thresholds=thr)

    if guard_rejects_early:
        # Rejected IMMEDIATELY at construction, before any multi-site duplicate check; zero echo.
        with pytest.raises(PhiF06GuardError) as exc_info:
            _make_stack(site_id=sid_b)
        assert "FORBIDDEN_UNICODE_CATEGORY" in str(exc_info.value)
        assert sid_b not in str(exc_info.value) and sid_a not in str(exc_info.value)
        return

    qb = evaluate_guided_mouth_opening_and_key_qc(_make_stack(site_id=sid_b), thresholds=thr)
    for pair in ([qa, qb], [qb, qa]):
        with pytest.raises(DrillKeyStepError, match="DUPLICATE_SITE_ID") as exc_dup:
            guided_mouth_opening_and_key_diagnostics(pair)
        assert sid_b not in str(exc_dup.value)

    # Monkeypatching unicodedata.normalize after import cannot make the compatibility twin succeed
    # (hardened guard fails closed with FORBIDDEN_UNICODE_CATEGORY or the duplicate path fires).
    monkeypatch.setattr(_ud, "normalize", lambda form, s: s)
    with pytest.raises((DrillKeyStepError, PhiF06GuardError)):
        guided_mouth_opening_and_key_diagnostics([qa, qb])


def test_18b_r3_p1_2_nfc_nfd_duplicate_site_ids_still_rejected_in_multisite_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2 (V2-105 aligned): canonically-equivalent NFC/NFD site_ids pass the guard individually but MUST be
    rejected by the multi-site duplicate path (both orders, zero echo, even with normalize monkeypatched)."""
    import unicodedata as _ud

    sid_a = _ud.normalize("NFC", "R\u0103ng_46")
    sid_b = "Ra\u0306ng_46"
    assert sid_a != sid_b and _ud.normalize("NFC", sid_b) == sid_a
    thr = _make_thresholds(available_inter_arch_opening_mm=50.0)
    qa = evaluate_guided_mouth_opening_and_key_qc(_make_stack(site_id=sid_a), thresholds=thr)
    qb = evaluate_guided_mouth_opening_and_key_qc(_make_stack(site_id=sid_b), thresholds=thr)

    for pair in ([qa, qb], [qb, qa]):
        with pytest.raises(DrillKeyStepError, match="DUPLICATE_SITE_ID") as exc_info:
            guided_mouth_opening_and_key_diagnostics(pair)
        assert sid_a not in str(exc_info.value) and sid_b not in str(exc_info.value)

    # Monkeypatching unicodedata.normalize after import cannot bypass duplicate detection (fail closed).
    monkeypatch.setattr(_ud, "normalize", lambda form, s: s)
    with pytest.raises((DrillKeyStepError, PhiF06GuardError)):
        guided_mouth_opening_and_key_diagnostics([qa, qb])


def test_19_r3_p2_1_max_batch_6reason_failing_sites_and_p2_2_uninitialized_review_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-1: Full 256-site failing batch (6 reasons each) succeeds without MAX_NODES_EXCEEDED; P2-2: object.__new__(ReviewGraph) fails closed."""
    v_both, f_both = _closed_box_mesh(2.5, 4.0, -1.0, 1.0, 9.0, 15.0)
    thr_fail = _make_thresholds(
        available_inter_arch_opening_mm=30.0,
        min_opening_margin_mm=2.0,
        min_adjacent_tooth_clearance_mm=0.5,
        max_insertion_tilt_for_key_deg=15.0,
    )
    rad30 = math.radians(30.0)
    app_tilt = (math.sin(rad30), 0.0, -math.cos(rad30))

    qc_proto = evaluate_guided_mouth_opening_and_key_qc(
        _make_stack(
            site_id="S000",
            sleeve_offset_mm=9.0,
            sleeve_height_mm=4.0,
            drill_key_height_mm=2.0,
            drill_total_length_mm=12.0,
            handpiece_head_height_mm=13.0,
            drill_stop_thickness_mm=2.0,
        ),
        thresholds=thr_fail,
        adjacent_teeth_vertices_lps=v_both,
        adjacent_teeth_faces=f_both,
        key_approach_dir_lps=app_tilt,
    )
    assert len(qc_proto.failure_reasons) == 6

    max_items = step_mod._MAX_QC_ITEMS
    assert max_items == 256
    failing_batch: List[GuidedMouthOpeningAndKeyQC] = []
    for idx in range(max_items):
        sid = f"S{idx:03d}"
        sp_i = replace(qc_proto.stack_spec, site_id=sid)
        failing_batch.append(replace(qc_proto, site_id=sid, stack_spec=sp_i))

    diag_256 = guided_mouth_opening_and_key_diagnostics(failing_batch, case_tag="max_fail_batch")
    assert diag_256["overall_status"] == "FAIL" and diag_256["passed"] is False
    assert diag_256["site_count"] == 256 and diag_256["n_failed"] == 256 and diag_256["n_passed"] == 0
    assert len(diag_256["blocking_reasons"]) == 256 * 6
    json.dumps(diag_256, allow_nan=False, ensure_ascii=False)

    # 257 items still strictly rejected with MAX_ITEMS_EXCEEDED
    sp_extra = replace(qc_proto.stack_spec, site_id="S256")
    failing_257 = failing_batch + [replace(qc_proto, site_id="S256", stack_spec=sp_extra)]
    with pytest.raises(DrillKeyStepError, match="MAX_ITEMS_EXCEEDED"):
        guided_mouth_opening_and_key_diagnostics(failing_257)

    # P2-2: Uninitialized object.__new__(ReviewGraph) and missing attributes raise DrillKeyStepError (never AttributeError)
    qc_ok = evaluate_guided_mouth_opening_and_key_qc(_make_stack(site_id="R46"), thresholds=_make_thresholds())
    uninit_rg = object.__new__(ReviewGraph)
    with pytest.raises(DrillKeyStepError, match="INVALID_INTERNAL_CONTAINERS") as exc_uninit:
        guided_mouth_opening_and_key_diagnostics([qc_ok], review_graph=uninit_rg)
    assert exc_uninit.value.__cause__ is None

    rg_no_a = ReviewGraph()
    del rg_no_a.a
    with pytest.raises(DrillKeyStepError, match="INVALID_INTERNAL_CONTAINERS"):
        guided_mouth_opening_and_key_diagnostics([qc_ok], review_graph=rg_no_a)

    rg_no_log = ReviewGraph()
    del rg_no_log._log_entries
    with pytest.raises(DrillKeyStepError, match="INVALID_INTERNAL_CONTAINERS"):
        guided_mouth_opening_and_key_diagnostics([qc_ok], review_graph=rg_no_log)

    # Even if ReviewGraph.a and ReviewGraph.log are monkeypatched on the class, object.__new__(ReviewGraph) fails closed!
    monkeypatch.setattr(ReviewGraph, "a", {}, raising=False)
    monkeypatch.setattr(ReviewGraph, "log", [], raising=False)
    with pytest.raises(DrillKeyStepError, match="INVALID_INTERNAL_CONTAINERS"):
        guided_mouth_opening_and_key_diagnostics([qc_ok], review_graph=object.__new__(ReviewGraph))


def test_20_r3_p3_1_so3_invariant_l2_vertex_welding_scale() -> None:
    """P3-1: Vertex-welding scale uses SO(3)-invariant L_2 norm (zero topology flips across 16x SE(3) 1000 mm)."""
    spec0 = _make_stack(site_id="R46")
    thr = _make_thresholds(available_inter_arch_opening_mm=50.0, min_adjacent_tooth_clearance_mm=0.5)
    p0 = np.asarray(spec0.platform_lps, dtype=np.float64)
    a0 = np.asarray(spec0.axis_lps, dtype=np.float64)

    # 1. Two disjoint open triangles inside L_2 radius <= 1.0 (around (8, 0, 10)) separated by a 1.3e-9 mm gap
    # at a shared corner: L_2 scale = 1.0 -> weld_tol = 1.0e-9 mm < 1.3e-9 mm invariant under all SO(3) rotations
    # (whereas L_inf rotated up to sqrt(3) or changed weld_tol across orientations, causing pinch-vertex flips).
    s = 1.0 / math.sqrt(3.0)
    cx, cy, cz = 8.0, 0.0, 10.0
    gap = 1.3e-9
    v_gap = np.array(
        [
            [cx, cy, cz],
            [cx + s, cy + s, cz + s],
            [cx + s, cy - s, cz + s],
            [cx + gap, cy, cz],
            [cx - s, cy - s, cz - s],
            [cx - s, cy + s, cz - s],
        ],
        dtype=np.float64,
    )
    f_gap = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)

    ref_gap = evaluate_guided_mouth_opening_and_key_qc(
        spec0,
        thresholds=thr,
        adjacent_teeth_vertices_lps=v_gap,
        adjacent_teeth_faces=f_gap,
    )
    assert ref_gap.mesh_topology_valid is True and ref_gap.passed is True

    # 2. Unwelded inverted box [7,9]x[-1,1]x[9,11] (corners at L_2 radius sqrt(3) -> L_2 weld_tol = 1.732e-9 mm)
    # with 1.3e-9 mm corner jitter: L_2 welds & rejects inverted box at identity AND across all 16 rotations!
    v_box, f_box = _closed_box_mesh(7.0, 9.0, -1.0, 1.0, 9.0, 11.0)
    f_inv = f_box[:, [0, 2, 1]]
    v_soup_inv = v_box[f_inv].reshape(-1, 3).copy()
    rng_j = np.random.default_rng(6600)
    dirs = rng_j.normal(size=(len(v_soup_inv), 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    v_soup_inv += (0.62e-9) * dirs  # pairwise distance <= 1.24e-9 < sqrt(3)*1e-9 (missed by L_inf=1e-9 at identity!)
    f_soup_inv = np.arange(len(v_soup_inv), dtype=np.int64).reshape(-1, 3)

    ref_inv = evaluate_guided_mouth_opening_and_key_qc(
        spec0,
        thresholds=thr,
        adjacent_teeth_vertices_lps=v_soup_inv,
        adjacent_teeth_faces=f_soup_inv,
    )
    assert ref_inv.mesh_topology_valid is False and ref_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    for seed in range(6600, 6616):
        rot, t_vec = _se3_1000mm(seed)
        sp_t = replace(
            spec0,
            platform_lps=tuple((rot @ p0 + t_vec).tolist()),  # type: ignore[arg-type]
            axis_lps=tuple((rot @ a0).tolist()),  # type: ignore[arg-type]
        )
        q_gap_t = evaluate_guided_mouth_opening_and_key_qc(
            sp_t,
            thresholds=thr,
            adjacent_teeth_vertices_lps=v_gap @ rot.T + t_vec,
            adjacent_teeth_faces=f_gap,
        )
        assert q_gap_t.mesh_topology_valid is True and q_gap_t.passed is True, f"gap flipped at seed={seed}"

        q_inv_t = evaluate_guided_mouth_opening_and_key_qc(
            sp_t,
            thresholds=thr,
            adjacent_teeth_vertices_lps=v_soup_inv @ rot.T + t_vec,
            adjacent_teeth_faces=f_soup_inv,
        )
        assert q_inv_t.mesh_topology_valid is False and q_inv_t.failure_reasons == (
            "MESH_TOPOLOGY_INVALID",
        ), f"inv box flipped at seed={seed}"


def run_real_cases_smoke_cli() -> int:
    """Standalone smoke entrypoint for headless PythonSlicer 3.9.10 verification on real_lower & real_upper."""
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        raise RuntimeError("IMPLANTVN_DEMO_BUNDLE_DIR with real_lower and real_upper not found")
    print(f"ivn={Path(ivn.__file__).resolve()}")
    print(f"drill_key_qc={Path(dk_mod.__file__).resolve()}")
    print(f"drill_key_step={Path(step_mod.__file__).resolve()}")
    for case_key in ("real_lower", "real_upper"):
        res = run_single_real_case_smoke(case_key, bundle_root=bundle_root)
        print(f"REAL_CASE_OK {json.dumps(res, allow_nan=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_real_cases_smoke_cli())
