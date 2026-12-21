"""V2-89 tests: Guided drill-stack kinematics, sleeve-play apical deviation & pre-op safety checklist.

Covers:
1. Exact analytical derivation of guided drill-stack depth, free drilling distance,
   worst-case sleeve-play angular tilt, apical lateral deviation, and critical clearance verdict.
2. Strict fail-closed validation on NaN/Inf/bool/np.bool_/non-numeric/negative dimensions,
   under-drilling, over-drilling, sleeve-platform collision, sleeve-crest collision,
   non-rigid/reflection poses, and forged GuidedStackKinematics instances.
3. SE(3) 1000 mm pose invariance of scalar kinematics and equivariance of apex deviation vector.
4. PHI-free, F06-safe, allow_nan=False, EvilStr-hardened build_guided_kinematics_report_block.
5. Read-only guided_kinematics_preop_checklist preserving CS-2 export locks and ReviewGraph immutability.
6. Real-case (real_lower & real_upper) drill protocol + guided kinematics + checklist smoke.
"""
from __future__ import annotations

from collections.abc import Mapping as _AbcMapping
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, Dict, Optional

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn  # noqa: E402
import ImplantVNLib  # noqa: E402
from ImplantVNLib.logic import chairside_export  # noqa: E402
from ImplantVNLib.logic.chairside_export import (  # noqa: E402
    guided_kinematics_preop_checklist,
    require_export,
)
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.real_sample import (  # noqa: E402
    CLINIC_DATA_KIND,
    REAL_DATA_KIND,
    load_real_bundle,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError  # noqa: E402
from ivn import frames  # noqa: E402
from ivn.bone_quality import BoneQualityError  # noqa: E402
from ivn.catalog import HandpiecePreset, review_catalog  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.drill_protocol import (  # noqa: E402
    DrillProtocolError,
    DrillSpec,
    DrillStopSpec,
    GuidedStackKinematics,
    ProtocolKitSpec,
    build_drilling_sequence,
    verify_guided_stack_kinematics,
)
from ivn.guide import GuideError, LipSpec, SleeveSpec  # noqa: E402
from ivn.report_data import (  # noqa: E402
    DRILL_PROTOCOL_RESEARCH_LABEL,
    UNMEASURED_TEXT,
    build_guided_kinematics_report_block,
)


DOCTOR = "BAC-SI-KIEM-DINH"


def _base_dims(**overrides: Any) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "implant_length_mm": 10.0,
        "sleeve_offset_mm": 9.0,
        "sleeve_guide_length_mm": 4.0,
        "stop_collar_mm": 1.0,
        "drill_active_length_mm": 20.0,
        "radial_clearance_mm": 0.05,
        "required_critical_clearance_mm": 2.0,
        "stack_tolerance_mm": 0.25,
        "measured_critical_clearance_mm": 3.0,
        "crest_to_sleeve_bottom_mm": 2.5,
        "implant_id": "IMP-46",
        "site_fdi": 46,
    }
    params.update(overrides)
    return params


class _BenignSubStr(str):
    """Benign str subclass that agrees with str.__str__."""


class _EvilStr(str):
    """Adversarial str subclass whose __str__ returns a different payload."""

    def __new__(cls, base: str, rendered: str) -> "_EvilStr":
        obj = super().__new__(cls, base)
        obj._rendered = rendered
        return obj

    def __str__(self) -> str:
        return self._rendered


class _NestedEvilStr(str):
    """Nested adversarial str subclass returning another _EvilStr."""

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
    def __new__(cls, base: str, payload: str, *, clean_calls: int = 1) -> "_FlipFlopEvilStr":
        obj = super().__new__(cls, base)
        obj._payload = payload
        obj._remaining = clean_calls
        return obj

    def __str__(self) -> str:
        if self._remaining > 0:
            self._remaining -= 1
            return str.__str__(self)
        return self._payload


def _assert_all_plain_strings(obj: Any, path: str = "root") -> None:
    if isinstance(obj, str):
        assert type(obj) is str, f"Non-plain str subclass leaked at {path}: {type(obj)}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert type(k) is str, f"Non-plain dict key at {path}: {type(k)}"
            _assert_all_plain_strings(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_all_plain_strings(item, f"{path}[{i}]")


def _graph_snapshot(gate: WorkflowGate):
    return (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        deepcopy(gate.graph.log),
    )


def _make_session(
    *,
    pathway: str = "mandible",
    approved: bool = False,
    demo_mode: bool = False,
    clinic: bool = True,
    mode: str = "clinician",
    intake_blocked: bool = False,
    pose: Optional[EditPose] = None,
    decision_pose: Optional[EditPose] = None,
    missing_step9: Optional[list] = None,
    extra_case_id: str = "SYNTH-V289-001",
) -> Any:
    gate = WorkflowGate(pathway)
    if intake_blocked:
        gate.set_intake_blocked(["QC blocked"])
    if approved:
        for aid in list(gate.graph.a.keys()):
            gate.graph.transition(aid, "under_review", by=DOCTOR)
            gate.graph.transition(aid, "approved", by=DOCTOR)
    cur_pose = pose if pose is not None else EditPose(
        (10.0, 20.0, 30.0), (0.0, 0.0, 1.0), 4.0, 10.0, "VEND-4010", "none", implant_kind="standard"
    )
    dec_pose = decision_pose if decision_pose is not None else (cur_pose if approved else None)
    data_kind = CLINIC_DATA_KIND if clinic else REAL_DATA_KIND
    miss = list(missing_step9) if missing_step9 is not None else ([] if approved else ["Chưa duyệt Bước 9"])

    return NS(
        demo_mode=demo_mode,
        layers=NS(mode=mode),
        gate=gate,
        demo_bundle=NS(case_id=extra_case_id, data_kind=data_kind, pathway=pathway),
        real_decision_pose=dec_pose,
        is_real_case=lambda: True,
        is_clinic_case=lambda: clinic,
        current_real_pose=lambda: cur_pose,
        real_missing=lambda step: list(miss) if step >= 9 else [],
    )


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


# =============================================================================
# 1. Worktree import hygiene & zero legacy ortho branding
# =============================================================================


def test_01_worktree_imports_resolve_inside_repo_root() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(_REPO_ROOT)


def test_02_zero_legacy_ortho_branding_across_v289_files() -> None:
    forbidden = "".join(["ce", "ph", "vn"])
    targets = [
        _REPO_ROOT / "ivn" / "drill_protocol.py",
        _REPO_ROOT / "ivn" / "report_data.py",
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "chairside_export.py",
        Path(__file__).resolve(),
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8").lower()
        assert forbidden not in text, f"Legacy ortho branding detected in {path}"


# =============================================================================
# 2. Exact analytical kinematics & sleeve-play deviation derivation
# =============================================================================


def test_03_exact_analytical_kinematics_and_sleeve_play_derivation() -> None:
    kin = verify_guided_stack_kinematics(**_base_dims())
    assert isinstance(kin, GuidedStackKinematics)
    assert kin.required_guided_depth_mm == pytest.approx(20.0, abs=1e-15)
    assert kin.stack_delta_mm == pytest.approx(0.0, abs=1e-15)
    # free = sleeve_offset (9) - sleeve_guide_length (4) + implant_length (10) = 15.0 mm
    assert kin.free_drilling_distance_mm == pytest.approx(15.0, abs=1e-15)
    expected_rad = math.atan((2.0 * 0.05) / 4.0)
    expected_deg = math.degrees(expected_rad)
    expected_dev = 0.05 + 15.0 * math.tan(expected_rad)
    assert kin.max_angular_play_rad == pytest.approx(expected_rad, abs=1e-15)
    assert kin.max_angular_play_deg == pytest.approx(expected_deg, abs=1e-15)
    assert kin.apical_lateral_deviation_mm == pytest.approx(expected_dev, abs=1e-15)
    assert kin.apical_lateral_deviation_mm == pytest.approx(0.425, abs=1e-15)
    assert kin.effective_worst_case_clearance_mm == pytest.approx(3.0 - expected_dev, abs=1e-15)
    assert kin.safety_status == "PASS"
    assert kin.status == "ESTIMATED"
    assert kin.review_status == "draft_ai"
    assert kin.requires_doctor_confirmation is True
    assert kin.pose_verified is False
    assert kin.apex_lps is None
    assert kin.apex_deviation_vector_lps is None


def test_04_zero_radial_clearance_zero_collar_and_flush_sleeve_boundary() -> None:
    kin = verify_guided_stack_kinematics(
        **_base_dims(
            sleeve_offset_mm=4.0,
            sleeve_guide_length_mm=4.0,
            stop_collar_mm=0.0,
            drill_active_length_mm=14.0,
            radial_clearance_mm=0.0,
            crest_to_sleeve_bottom_mm=0.0,
            required_critical_clearance_mm=2.0,
            measured_critical_clearance_mm=2.0,
        )
    )
    assert kin.required_guided_depth_mm == 14.0
    assert kin.free_drilling_distance_mm == 10.0
    assert kin.max_angular_play_rad == 0.0
    assert kin.max_angular_play_deg == 0.0
    assert kin.apical_lateral_deviation_mm == 0.0
    assert kin.effective_worst_case_clearance_mm == 2.0
    assert kin.safety_status == "PASS"


def test_05_exact_decimal_stack_tolerance_boundary_and_one_ulp_rejection() -> None:
    # 19.2 - (10.0 + 9.0 + 0.1) == 0.1 exact decimal (float64 diff is 0.10000000000000142)
    kin_hi = verify_guided_stack_kinematics(
        **_base_dims(
            implant_length_mm=10.0,
            sleeve_offset_mm=9.0,
            stop_collar_mm=0.1,
            drill_active_length_mm=19.2,
            stack_tolerance_mm=0.1,
        )
    )
    assert kin_hi.stack_delta_mm == pytest.approx(0.1, abs=1e-15)

    kin_lo = verify_guided_stack_kinematics(
        **_base_dims(
            implant_length_mm=10.0,
            sleeve_offset_mm=9.0,
            stop_collar_mm=0.1,
            drill_active_length_mm=19.0,
            stack_tolerance_mm=0.1,
        )
    )
    assert kin_lo.stack_delta_mm == pytest.approx(-0.1, abs=1e-15)

    with pytest.raises(DrillProtocolError):
        verify_guided_stack_kinematics(
            **_base_dims(
                implant_length_mm=10.0,
                sleeve_offset_mm=9.0,
                stop_collar_mm=0.1,
                drill_active_length_mm=float(np.nextafter(19.2, 20.0)),
                stack_tolerance_mm=0.1,
            )
        )
    with pytest.raises(DrillProtocolError):
        verify_guided_stack_kinematics(
            **_base_dims(
                implant_length_mm=10.0,
                sleeve_offset_mm=9.0,
                stop_collar_mm=0.1,
                drill_active_length_mm=float(np.nextafter(19.0, 0.0)),
                stack_tolerance_mm=0.1,
            )
        )


def test_06_safety_margin_verdict_pass_fail_and_negative_measured_clearance() -> None:
    # Exact deviation = 0.425 mm; required = 2.0 mm -> threshold measured = 2.425 mm
    dev = 0.05 + 15.0 * math.tan(math.atan(0.1 / 4.0))
    kin_pass = verify_guided_stack_kinematics(
        **_base_dims(measured_critical_clearance_mm=2.0 + dev + 1e-9, required_critical_clearance_mm=2.0)
    )
    assert kin_pass.safety_status == "PASS"

    kin_fail = verify_guided_stack_kinematics(
        **_base_dims(measured_critical_clearance_mm=2.0 + dev - 1e-5, required_critical_clearance_mm=2.0)
    )
    assert kin_fail.safety_status == "FAIL"
    assert kin_fail.effective_worst_case_clearance_mm < 2.0

    # Existing anatomical collision (negative measured clearance) -> even more negative effective -> FAIL
    kin_neg = verify_guided_stack_kinematics(
        **_base_dims(measured_critical_clearance_mm=-0.4, required_critical_clearance_mm=2.0)
    )
    assert kin_neg.effective_worst_case_clearance_mm == pytest.approx(-0.4 - dev, abs=1e-15)
    assert kin_neg.safety_status == "FAIL"


def test_07_measured_critical_clearance_none_yields_unknown() -> None:
    kin = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=None))
    assert kin.measured_critical_clearance_mm is None
    assert kin.effective_worst_case_clearance_mm is None
    assert kin.safety_status == "UNKNOWN"
    assert kin.requires_doctor_confirmation is True
    assert kin.review_status == "draft_ai"


def test_08_all_mandatory_dimensions_required_with_zero_hidden_defaults() -> None:
    mandatory = (
        "implant_length_mm",
        "sleeve_offset_mm",
        "sleeve_guide_length_mm",
        "stop_collar_mm",
        "drill_active_length_mm",
        "radial_clearance_mm",
        "required_critical_clearance_mm",
        "stack_tolerance_mm",
    )
    for missing_key in mandatory:
        kwargs = _base_dims()
        kwargs.pop(missing_key)
        with pytest.raises(TypeError):
            verify_guided_stack_kinematics(**kwargs)


def test_09_apical_deviation_monotonicity_across_geometry_parameters() -> None:
    k_tight = verify_guided_stack_kinematics(**_base_dims(radial_clearance_mm=0.02))
    k_loose = verify_guided_stack_kinematics(**_base_dims(radial_clearance_mm=0.10))
    assert k_loose.apical_lateral_deviation_mm > k_tight.apical_lateral_deviation_mm
    assert k_loose.max_angular_play_deg > k_tight.max_angular_play_deg

    k_short_guide = verify_guided_stack_kinematics(**_base_dims(sleeve_guide_length_mm=3.0))
    k_tall_guide = verify_guided_stack_kinematics(**_base_dims(sleeve_guide_length_mm=6.0))
    assert k_tall_guide.apical_lateral_deviation_mm < k_short_guide.apical_lateral_deviation_mm
    assert k_tall_guide.max_angular_play_rad < k_short_guide.max_angular_play_rad

    k_low_off = verify_guided_stack_kinematics(
        **_base_dims(sleeve_offset_mm=6.0, drill_active_length_mm=17.0)
    )
    k_high_off = verify_guided_stack_kinematics(
        **_base_dims(sleeve_offset_mm=11.0, drill_active_length_mm=22.0)
    )
    assert k_high_off.apical_lateral_deviation_mm > k_low_off.apical_lateral_deviation_mm


# =============================================================================
# 3. Fail-closed errors: under-/over-drilling, collisions, NaN/Inf/bool/forged
# =============================================================================


def test_10_under_drilling_unreachable_depth_fails_closed() -> None:
    with pytest.raises(DrillProtocolError, match="under-drilling|ngắn hơn"):
        verify_guided_stack_kinematics(
            **_base_dims(drill_active_length_mm=19.5, stack_tolerance_mm=0.25)
        )


def test_11_over_drilling_exceeding_stack_tolerance_fails_closed() -> None:
    with pytest.raises(DrillProtocolError, match="stack_tolerance_mm"):
        verify_guided_stack_kinematics(
            **_base_dims(drill_active_length_mm=20.5, stack_tolerance_mm=0.25)
        )


def test_12_sleeve_guide_length_nonpositive_or_past_platform_fails_closed() -> None:
    for bad_h in (0.0, -1.0, 9.01, 12.0):
        with pytest.raises(DrillProtocolError):
            verify_guided_stack_kinematics(**_base_dims(sleeve_offset_mm=9.0, sleeve_guide_length_mm=bad_h))


def test_13_sleeve_crest_collision_negative_gap_fails_closed() -> None:
    for bad_gap in (-1e-6, -0.1, -2.5):
        with pytest.raises(DrillProtocolError, match="mào xương|crest_to_sleeve_bottom_mm"):
            verify_guided_stack_kinematics(**_base_dims(crest_to_sleeve_bottom_mm=bad_gap))


@pytest.mark.parametrize(
    "field_name",
    [
        "implant_length_mm",
        "sleeve_offset_mm",
        "sleeve_guide_length_mm",
        "stop_collar_mm",
        "drill_active_length_mm",
        "radial_clearance_mm",
        "required_critical_clearance_mm",
        "stack_tolerance_mm",
        "measured_critical_clearance_mm",
        "crest_to_sleeve_bottom_mm",
    ],
)
@pytest.mark.parametrize(
    "bad_val",
    [math.nan, math.inf, -math.inf, True, False, np.bool_(True), np.bool_(False), "10.0", object()],
)
def test_14_nan_inf_bool_np_bool_and_non_numeric_fail_closed(field_name: str, bad_val: Any) -> None:
    with pytest.raises(DrillProtocolError):
        verify_guided_stack_kinematics(**_base_dims(**{field_name: bad_val}))


@pytest.mark.parametrize(
    ("field_name", "bad_val"),
    [
        ("implant_length_mm", 0.0),
        ("implant_length_mm", -5.0),
        ("sleeve_offset_mm", 0.0),
        ("sleeve_offset_mm", -3.0),
        ("stop_collar_mm", -0.01),
        ("drill_active_length_mm", 0.0),
        ("drill_active_length_mm", -10.0),
        ("radial_clearance_mm", -0.001),
        ("required_critical_clearance_mm", -0.5),
        ("stack_tolerance_mm", 0.0),
        ("stack_tolerance_mm", -0.1),
        ("implant_length_mm", 1e308),
    ],
)
def test_15_nonpositive_negative_and_overflow_dimensions_fail_closed(field_name: str, bad_val: float) -> None:
    with pytest.raises(DrillProtocolError):
        verify_guided_stack_kinematics(**_base_dims(**{field_name: bad_val}))


def test_16_invalid_site_fdi_and_forged_kinematics_dataclass_fail_closed() -> None:
    for bad_fdi in (0, 19, 49, True, False, np.bool_(True), 46.0, "46"):
        with pytest.raises(DrillProtocolError):
            verify_guided_stack_kinematics(**_base_dims(site_fdi=bad_fdi))

    valid = verify_guided_stack_kinematics(**_base_dims())
    with pytest.raises(FrozenInstanceError):
        valid.safety_status = "FAIL"  # type: ignore[misc]

    for tamper in (
        dict(review_status="approved"),
        dict(requires_doctor_confirmation=False),
        dict(status="APPROVED"),
        dict(safety_status="FAIL"),
        dict(apical_lateral_deviation_mm=0.0),
        dict(effective_worst_case_clearance_mm=99.0),
        dict(pose_verified=True),
        dict(apex_lps=(1.0, 2.0, 3.0)),
    ):
        with pytest.raises(DrillProtocolError):
            replace(valid, **tamper)

    # Forged non-orthogonal apex_deviation_vector_lps rejected by validate()
    pose = np.eye(4)
    k_pose = verify_guided_stack_kinematics(**_base_dims(implant_pose_lps=pose))
    with pytest.raises(DrillProtocolError):
        replace(k_pose, apex_deviation_vector_lps=(0.0, 0.0, k_pose.apical_lateral_deviation_mm))


def test_17_drill_protocol_error_is_guide_error_and_value_error() -> None:
    assert issubclass(DrillProtocolError, GuideError)
    assert issubclass(DrillProtocolError, ValueError)


# =============================================================================
# 4. SE(3) 1000 mm pose invariance & non-rigid / reflection pose rejection
# =============================================================================


def test_18_se3_1000mm_pose_invariance_scalars_and_vector_equivariance() -> None:
    base_pose = np.eye(4, dtype=np.float64)
    base = verify_guided_stack_kinematics(**_base_dims(implant_pose_lps=base_pose))
    assert base.pose_verified is True
    assert base.apex_lps == pytest.approx((0.0, 0.0, 10.0), abs=1e-12)
    assert base.sleeve_top_lps == pytest.approx((0.0, 0.0, -9.0), abs=1e-12)
    assert base.sleeve_bottom_lps == pytest.approx((0.0, 0.0, -5.0), abs=1e-12)
    assert base.apex_deviation_vector_lps == pytest.approx(
        (base.apical_lateral_deviation_mm, 0.0, 0.0), abs=1e-12
    )

    translations = [
        np.array([1000.0, 0.0, 0.0]),
        np.array([-1000.0, 1000.0, -1000.0]),
        np.array([623.5, -811.25, 999.75]),
        np.array([0.0, -1000.0, 1000.0]),
        np.array([1000.0, 1000.0, 1000.0]),
        np.array([-987.6, -543.2, 1234.5]),
        np.array([42.0, -17.0, 1000.0]),
        np.array([-1200.0, 350.0, -800.0]),
    ]
    rotations = Rotation.random(len(translations), random_state=89).as_matrix()

    for rot, trans in zip(rotations, translations):
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rot
        transform[:3, 3] = trans
        frames.assert_rigid(transform)
        moved = verify_guided_stack_kinematics(**_base_dims(implant_pose_lps=transform))

        # Bit-exact invariance on every scalar metric
        assert moved.required_guided_depth_mm == base.required_guided_depth_mm
        assert moved.stack_delta_mm == base.stack_delta_mm
        assert moved.free_drilling_distance_mm == base.free_drilling_distance_mm
        assert moved.max_angular_play_rad == base.max_angular_play_rad
        assert moved.max_angular_play_deg == base.max_angular_play_deg
        assert moved.apical_lateral_deviation_mm == base.apical_lateral_deviation_mm
        assert moved.effective_worst_case_clearance_mm == base.effective_worst_case_clearance_mm
        assert moved.safety_status == base.safety_status

        # Exact SE(3) equivariance on points and pure SO(3) rotation on deviation vector
        expected_apex = frames.apply(transform, np.asarray(base.apex_lps))[0]
        expected_top = frames.apply(transform, np.asarray(base.sleeve_top_lps))[0]
        expected_bot = frames.apply(transform, np.asarray(base.sleeve_bottom_lps))[0]
        expected_dev = rot @ np.asarray(base.apex_deviation_vector_lps)

        np.testing.assert_allclose(moved.apex_lps, expected_apex, atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(moved.sleeve_top_lps, expected_top, atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(moved.sleeve_bottom_lps, expected_bot, atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(moved.apex_deviation_vector_lps, expected_dev, atol=1e-12, rtol=0.0)
        assert float(np.linalg.norm(moved.apex_deviation_vector_lps)) == pytest.approx(
            base.apical_lateral_deviation_mm, abs=1e-12
        )
        axis_moved = rot[:, 2]
        assert abs(float(np.dot(moved.apex_deviation_vector_lps, axis_moved))) < 1e-12
        assert float(np.linalg.norm(np.asarray(moved.apex_lps) - np.asarray(moved.sleeve_bottom_lps))) == pytest.approx(
            base.free_drilling_distance_mm, abs=1e-11
        )


def test_19_non_rigid_reflection_scale_shear_bool_and_nan_poses_fail_closed() -> None:
    refl = np.diag([-1.0, 1.0, 1.0, 1.0])
    scaled = np.diag([1.05, 1.05, 1.05, 1.0])
    sheared = np.eye(4)
    sheared[0, 1] = 0.05
    bad_bottom = np.eye(4)
    bad_bottom[3, 3] = 2.0
    nan_pose = np.eye(4)
    nan_pose[0, 3] = math.nan
    inf_pose = np.eye(4)
    inf_pose[2, 3] = math.inf
    bool_arr = np.eye(4, dtype=bool)
    bool_list = [[True, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    for bad_pose in (
        refl,
        scaled,
        sheared,
        bad_bottom,
        nan_pose,
        inf_pose,
        bool_arr,
        bool_list,
        np.eye(3),
        "not_a_matrix",
    ):
        with pytest.raises(DrillProtocolError):
            verify_guided_stack_kinematics(**_base_dims(implant_pose_lps=bad_pose))


# =============================================================================
# 5. ivn/report_data.py — build_guided_kinematics_report_block
# =============================================================================


def test_20_report_block_multi_implant_deterministic_and_json_allow_nan_false() -> None:
    k1 = verify_guided_stack_kinematics(
        **_base_dims(implant_id="IMP-46", site_fdi=46, radial_clearance_mm=0.05, measured_critical_clearance_mm=3.5)
    )
    k2 = verify_guided_stack_kinematics(
        **_base_dims(implant_id="IMP-45", site_fdi=45, radial_clearance_mm=0.08, measured_critical_clearance_mm=3.2)
    )
    b1 = build_guided_kinematics_report_block([k1, k2])
    b2 = build_guided_kinematics_report_block((k1, k2))
    assert b1 == b2
    assert b1["block_kind"] == "guided_drill_kinematics"
    assert b1["implant_count"] == 2
    assert b1["overall_status"] == "PASS"
    assert b1["status"] == "ESTIMATED"
    assert b1["review_status"] == "draft_ai"
    assert b1["requires_doctor_confirmation"] is True
    assert b1["phi_free"] is True
    assert b1["disclaimer"] == DRILL_PROTOCOL_RESEARCH_LABEL
    assert b1["max_apical_lateral_deviation_mm"] == pytest.approx(k2.apical_lateral_deviation_mm, abs=1e-15)
    assert b1["status_counts"] == {"PASS": 2, "FAIL": 0, "UNKNOWN": 0}
    _assert_all_plain_strings(b1)

    encoded = json.dumps(b1, allow_nan=False, ensure_ascii=False)
    assert json.loads(encoded) == b1


def test_21_report_block_overall_status_priority_and_empty_unknown() -> None:
    k_pass = verify_guided_stack_kinematics(**_base_dims(implant_id="P1", measured_critical_clearance_mm=3.5))
    k_unk = verify_guided_stack_kinematics(**_base_dims(implant_id="U1", measured_critical_clearance_mm=None))
    k_fail = verify_guided_stack_kinematics(**_base_dims(implant_id="F1", measured_critical_clearance_mm=2.1))

    b_empty = build_guided_kinematics_report_block([])
    assert b_empty["implant_count"] == 0
    assert b_empty["overall_status"] == "UNKNOWN"
    assert b_empty["max_apical_lateral_deviation_mm"] is None
    assert b_empty["min_effective_worst_case_clearance_mm"] is None
    assert b_empty["review_status"] == "draft_ai"
    assert b_empty["requires_doctor_confirmation"] is True
    json.dumps(b_empty, allow_nan=False)

    assert build_guided_kinematics_report_block([k_pass, k_unk])["overall_status"] == "UNKNOWN"
    assert build_guided_kinematics_report_block([k_pass, k_fail])["overall_status"] == "FAIL"
    assert build_guided_kinematics_report_block([k_unk, k_fail])["overall_status"] == "FAIL"


def test_22_report_block_conservative_display_rounding_and_unmeasured_text() -> None:
    k_meas = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=3.0))
    k_unk = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=None))
    block = build_guided_kinematics_report_block([k_meas, k_unk])

    # apical_lateral_deviation_mm = 0.425 -> ceil to 2 digits = "0.43 mm"
    assert block["items"][0]["display"]["apical_lateral_deviation"] == "0.43 mm"
    # effective = 3.0 - 0.425 = 2.575 -> floor to 2 digits = "2.57 mm"
    assert block["items"][0]["display"]["effective_worst_case_clearance"] == "2.57 mm"
    assert block["items"][1]["display"]["effective_worst_case_clearance"] == UNMEASURED_TEXT


def test_23_report_block_accepts_valid_mapping_and_rejects_tampered_mapping() -> None:
    raw = _base_dims()
    block = build_guided_kinematics_report_block([raw])
    assert block["implant_count"] == 1
    assert block["overall_status"] == "PASS"

    for bad_patch in (
        {"patient_name": "Nguyen Van A"},
        {"review_status": "approved"},
        {"status": "CLINICAL"},
        {"requires_doctor_confirmation": False},
        {"safety_status": "FAIL"},
        {"apical_lateral_deviation_mm": 0.0},
    ):
        tampered = dict(raw, **bad_patch)
        with pytest.raises(ValueError):
            build_guided_kinematics_report_block([tampered])


def test_24_report_block_benign_str_subclass_normalized_to_plain_str() -> None:
    k_sub = verify_guided_stack_kinematics(**_base_dims(implant_id=_BenignSubStr("IMP-SUB-46")))
    assert type(k_sub.implant_id) is str
    block_dc = build_guided_kinematics_report_block([k_sub])
    _assert_all_plain_strings(block_dc)
    assert block_dc["items"][0]["implant_id"] == "IMP-SUB-46"

    raw_map = _base_dims(implant_id=_BenignSubStr("IMP-MAP-46"))
    block_map = build_guided_kinematics_report_block([raw_map])
    _assert_all_plain_strings(block_map)
    assert block_map["items"][0]["implant_id"] == "IMP-MAP-46"


@pytest.mark.parametrize(
    "evil_id",
    [
        "0912345678",
        "+84 912 345 678",
        "benhnhan@clinic.vn",
        "079091001234",
        "/" + "Users" + "/alice/patient.dcm",
        "NaN",
        "-Infinity",
        "True",
        _EvilStr("IMP-46", "0912345678"),
        _EvilStr("0912345678", "IMP-46"),
        _EvilStr("IMP-46", "benhnhan@clinic.vn"),
        _EvilStr("IMP-46", "079091001234"),
        _EvilStr("IMP-46", "NaN"),
        _EvilStr("IMP-46", "False"),
        _EvilStr("IMP-46", "IMP-99"),
        _NestedEvilStr("IMP-46", "IMP-46", "0912345678"),
        _RaisingEvilStr("IMP-46"),
        _FlipFlopEvilStr("IMP-46", "0912345678", clean_calls=1),
    ],
)
def test_25_report_block_blocks_phi_and_evil_str_with_zero_echo(evil_id: Any) -> None:
    raw = _base_dims(implant_id=evil_id)
    with pytest.raises(ValueError) as exc_info:
        build_guided_kinematics_report_block([raw])
    msg = str(exc_info.value)
    for secret in ("0912345678", "benhnhan@clinic.vn", "079091001234", "alice"):
        assert secret not in msg


def test_26_report_block_blocks_f06_density_terms_and_keys() -> None:
    for bad_text in ("850 HU", "Misch D2", "Hounsfield 600", _EvilStr("IMP-46", "850 HU")):
        with pytest.raises(BoneQualityError):
            build_guided_kinematics_report_block([_base_dims(implant_id=bad_text)])

    for bad_key in ("gray_values", "hounsfield", _EvilStr("implant_id", "850 HU"), _EvilStr("extra_key", "Misch D2")):
        raw = _base_dims()
        if bad_key == "implant_id":
            raw.pop("implant_id", None)
        raw[bad_key] = "IMP-46"
        with pytest.raises(BoneQualityError):
            build_guided_kinematics_report_block([raw])


def test_27_report_block_rejects_non_sequences_and_generators() -> None:
    k = verify_guided_stack_kinematics(**_base_dims())
    for bad in (None, "IMP", b"IMP", 42, {"a": 1}, (x for x in [k]), [None], [123]):
        with pytest.raises(ValueError):
            build_guided_kinematics_report_block(bad)  # type: ignore[arg-type]


# =============================================================================
# 6. chairside_export.py — guided_kinematics_preop_checklist & CS-2 lock
# =============================================================================


def test_28_preop_checklist_pass_fail_unknown_and_empty_without_session() -> None:
    k_pass = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=3.5))
    k_fail = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=2.1))
    k_unk = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=None))

    c_pass = guided_kinematics_preop_checklist([k_pass])
    assert c_pass["status"] == "PASS"
    assert c_pass["blocking_reasons"] == []
    assert c_pass["session_checked"] is False
    assert c_pass["cs2_export_lock_active"] is False
    assert c_pass["review_status"] == "draft_ai"
    assert c_pass["requires_doctor_confirmation"] is True
    assert c_pass["phi_free"] is True
    _assert_all_plain_strings(c_pass)
    json.dumps(c_pass, allow_nan=False)

    c_fail = guided_kinematics_preop_checklist([k_fail])
    assert c_fail["status"] == "FAIL"
    assert len(c_fail["blocking_reasons"]) >= 1
    json.dumps(c_fail, allow_nan=False)

    c_unk = guided_kinematics_preop_checklist([k_unk])
    assert c_unk["status"] == "UNKNOWN"
    assert len(c_unk["blocking_reasons"]) >= 1
    json.dumps(c_unk, allow_nan=False)

    c_empty = guided_kinematics_preop_checklist([])
    assert c_empty["status"] == "UNKNOWN"
    assert len(c_empty["blocking_reasons"]) >= 1
    assert c_empty["max_apical_lateral_deviation_mm"] is None
    json.dumps(c_empty, allow_nan=False)


def test_29_preop_checklist_preserves_cs2_lock_and_review_graph_on_unapproved_clinic_session() -> None:
    session = _make_session(approved=False, clinic=True, demo_mode=False)
    before = _graph_snapshot(session.gate)
    k_pass = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=4.0))

    chk = guided_kinematics_preop_checklist([k_pass], session=session)
    assert chk["status"] == "BLOCKED"
    assert chk["cs2_export_lock_active"] is True
    assert chk["session_checked"] is True
    assert any("CS-2" in r for r in chk["blocking_reasons"])
    assert chk["review_status"] == "draft_ai"
    assert chk["requires_doctor_confirmation"] is True
    assert _graph_snapshot(session.gate) == before

    # CS-2 export lock MUST remain strictly enforced — never weakened or bypassed!
    with pytest.raises(WorkflowGateError):
        require_export(session, DOCTOR, plan=session.current_real_pose().to_plan())
    assert _graph_snapshot(session.gate) == before


def test_30_preop_checklist_detects_pose_and_implant_kind_drift_and_clinic_demo_flag() -> None:
    pose_std = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, 1.0), 4.0, 10.0, "VEND-4010", "none", implant_kind="standard")
    pose_tapered = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, 1.0), 4.0, 10.0, "VEND-4010", "none", implant_kind="tapered")
    k_pass = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=4.0))

    # Approved graph, but implant_kind drifted between Step 8 decision and current pose -> BLOCKED
    sess_drift = _make_session(approved=True, clinic=True, pose=pose_tapered, decision_pose=pose_std)
    before = _graph_snapshot(sess_drift.gate)
    chk_drift = guided_kinematics_preop_checklist([k_pass], session=sess_drift)
    assert chk_drift["status"] == "BLOCKED"
    assert chk_drift["cs2_export_lock_active"] is True
    assert _graph_snapshot(sess_drift.gate) == before

    # Even if demo_mode=True is set on a LOCAL_CLINIC_CBCT case, CS-2 approval is still mandatory!
    sess_clinic_demo = _make_session(approved=False, clinic=True, demo_mode=True)
    chk_cd = guided_kinematics_preop_checklist([k_pass], session=sess_clinic_demo)
    assert chk_cd["status"] == "BLOCKED"
    assert chk_cd["cs2_export_lock_active"] is True


def test_31_preop_checklist_with_approved_session_respects_pass_fail_unknown_and_immutable_graph() -> None:
    session = _make_session(approved=True, clinic=True, demo_mode=False)
    before = _graph_snapshot(session.gate)
    k_pass = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=4.0))
    k_fail = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=1.8))
    k_unk = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=None))

    c_pass = guided_kinematics_preop_checklist([k_pass], session=session)
    assert c_pass["status"] == "PASS"
    assert c_pass["blocking_reasons"] == []
    assert c_pass["cs2_export_lock_active"] is False

    c_fail = guided_kinematics_preop_checklist([k_fail], session=session)
    assert c_fail["status"] == "FAIL"
    assert len(c_fail["blocking_reasons"]) >= 1

    c_unk = guided_kinematics_preop_checklist([k_unk], session=session)
    assert c_unk["status"] == "UNKNOWN"
    assert len(c_unk["blocking_reasons"]) >= 1

    assert _graph_snapshot(session.gate) == before


def test_32_preop_checklist_zero_phi_echo_from_adversarial_session() -> None:
    secret_phone = "0912345678"
    secret_email = "patient@clinic.vn"
    secret_cccd = "079091001234"
    session = _make_session(
        approved=False,
        clinic=True,
        intake_blocked=True,
        missing_step9=[f"Missing {secret_phone} {secret_email} {secret_cccd}"],
        extra_case_id=f"CASE-{secret_phone}-{secret_email}",
    )
    session.gate.set_intake_blocked([f"PHI {secret_phone} {secret_cccd}"])
    k_pass = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=3.5))

    chk = guided_kinematics_preop_checklist([k_pass], session=session)
    assert chk["status"] == "BLOCKED"
    dumped = json.dumps(chk, allow_nan=False, ensure_ascii=False)
    for secret in (secret_phone, secret_email, secret_cccd):
        assert secret not in dumped


def test_33_preop_checklist_demo_non_clinic_and_intake_or_mode_block() -> None:
    k_pass = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=3.5))

    sess_demo = _make_session(approved=False, clinic=False, demo_mode=True, mode="clinician", intake_blocked=False)
    chk_demo = guided_kinematics_preop_checklist([k_pass], session=sess_demo)
    assert chk_demo["status"] == "PASS"
    assert chk_demo["cs2_export_lock_active"] is False

    sess_patient = _make_session(approved=False, clinic=False, demo_mode=True, mode="patient_consultation")
    chk_pat = guided_kinematics_preop_checklist([k_pass], session=sess_patient)
    assert chk_pat["status"] == "BLOCKED"
    assert chk_pat["cs2_export_lock_active"] is True

    sess_intake = _make_session(approved=False, clinic=False, demo_mode=True, intake_blocked=True)
    chk_in = guided_kinematics_preop_checklist([k_pass], session=sess_intake)
    assert chk_in["status"] == "BLOCKED"
    assert chk_in["cs2_export_lock_active"] is True


def test_34_preop_checklist_rejects_evil_str_f06_and_does_not_mutate_graph() -> None:
    session = _make_session(approved=False, clinic=True)
    before = _graph_snapshot(session.gate)
    with pytest.raises(ValueError):
        guided_kinematics_preop_checklist(
            [_base_dims(implant_id=_EvilStr("IMP-46", "0912345678"))],
            session=session,
        )
    with pytest.raises(BoneQualityError):
        guided_kinematics_preop_checklist(
            [_base_dims(implant_id="850 HU")],
            session=session,
        )
    assert _graph_snapshot(session.gate) == before


# =============================================================================
# 7. Real cases (real_lower & real_upper) drill protocol + kinematics + checklist
# =============================================================================


@pytest.mark.parametrize(
    ("case_key", "fdi", "axis_z", "measured_clearance"),
    [
        ("real_lower", 46, -1.0, 3.2),
        ("real_upper", 16, 1.0, None),
    ],
)
def test_35_real_lower_and_real_upper_drill_protocol_kinematics_and_checklist_smoke(
    case_key: str,
    fdi: int,
    axis_z: float,
    measured_clearance: Optional[float],
) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    bundle = load_real_bundle(bundle_root / case_key)
    assert bundle.case_key == case_key
    shape = bundle.volume_data.shape
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    center_ijk = np.array([shape[2] / 2.0, shape[1] / 2.0, shape[0] / 2.0, 1.0], dtype=np.float64)
    center_lps = (affine @ center_ijk)[:3]

    # Build a rigid SE(3) implant pose at CBCT FOV center
    pose_lps = np.eye(4, dtype=np.float64)
    if axis_z < 0.0:
        pose_lps[:3, :3] = np.diag([1.0, -1.0, -1.0])  # det = +1, +Z points along (0, 0, -1)
    pose_lps[:3, 3] = center_lps
    frames.assert_rigid(pose_lps)

    # Verify backward-compatible drilling sequence alongside new guided stack kinematics
    plan = ImplantPlan(
        "standard",
        4.0,
        10.0,
        (float(center_lps[0]), float(center_lps[1]), float(center_lps[2])),
        (0.0, 0.0, axis_z),
        "none",
        catalog_ref="SIM-4010",
    )
    sleeve = SleeveSpec(5.0, 7.0, 4.0, 5.0, LipSpec(9.0, 1.0))
    hp = HandpiecePreset("HP-1", "KIT-1", 19.0, 31.0, "synthetic")
    stop = DrillStopSpec(5.0, 9.0, 2.0, 90.0)
    kit = ProtocolKitSpec(
        0.5,
        (21.0, 22.0, 24.0),
        "KIT-1",
        ("SIM-4010",),
        hp,
        implant_ref="SIM-4010",
        sleeve_ref="SLV-1",
        source="real-case smoke fixture",
        catalog_version="smoke-v1",
        drills=(
            DrillSpec("D1", "pilot", 2.0, 21.0),
            DrillSpec("D2", "twist", 2.5, 22.0),
            DrillSpec("D3", "final", 3.0, 24.0),
        ),
        guidance_type="c_stop",
        drill_stop=stop,
    )
    saved = dict(
        schema_version=11,
        catalog_version="smoke-v1",
        units="mm",
        kit_ref="KIT-1",
        handpiece=asdict(hp),
        components=[
            dict(catalog_ref="SIM-4010", component="implant", diameter_mm=4.0, length_mm=10.0, apex_diameter_mm=3.0),
            dict(catalog_ref="SLV-1", component="sleeve", **asdict(sleeve)),
        ],
    )
    current = dict(
        units="mm",
        catalog_version="smoke-v1",
        items=[dict(saved["components"][0], ref="SIM-4010")],
        components=[dict(saved["components"][1], ref="SLV-1")],
    )
    seq = build_drilling_sequence(plan, sleeve, kit, review_catalog(saved, current))
    assert len(seq.steps) == 3 and seq.steps[0].drill_stop_depth_mm == 20.0

    # New V2-89 guided stack kinematics on the same real case pose
    # Platform-to-sleeve-top offset = sleeve.offset_mm (5) + sleeve.height_mm (4) = 9.0 mm
    kin = verify_guided_stack_kinematics(
        implant_length_mm=plan.length_mm,
        sleeve_offset_mm=sleeve.offset_mm + sleeve.height_mm,
        sleeve_guide_length_mm=sleeve.height_mm,
        stop_collar_mm=sleeve.lip_height_mm,
        drill_active_length_mm=20.0,
        radial_clearance_mm=0.05,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.25,
        measured_critical_clearance_mm=measured_clearance,
        crest_to_sleeve_bottom_mm=2.0,
        implant_pose_lps=pose_lps,
        implant_id=f"{case_key.upper()}-FDI{fdi}",
        site_fdi=fdi,
    )
    assert kin.pose_verified is True
    assert kin.apical_lateral_deviation_mm == pytest.approx(0.425, abs=1e-12)
    expected_status = "PASS" if measured_clearance is not None else "UNKNOWN"
    assert kin.safety_status == expected_status

    block = build_guided_kinematics_report_block([kin])
    assert block["overall_status"] == expected_status
    assert block["review_status"] == "draft_ai"
    assert block["requires_doctor_confirmation"] is True
    _assert_all_plain_strings(block)
    json.dumps(block, allow_nan=False)

    # Unapproved real session keeps CS-2 locked & ReviewGraph untouched
    session = _make_session(
        pathway=bundle.pathway,
        approved=False,
        clinic=False,
        demo_mode=False,
        pose=EditPose(plan.platform_lps, plan.axis_lps, plan.diameter_mm, plan.length_mm, plan.catalog_ref, "none"),
    )
    before = _graph_snapshot(session.gate)
    chk = guided_kinematics_preop_checklist([kin], session=session)
    assert chk["status"] == "BLOCKED"
    assert chk["cs2_export_lock_active"] is True
    assert _graph_snapshot(session.gate) == before
    json.dumps(chk, allow_nan=False)


# =============================================================================
# 8. AUDIT-V289 R2 regression tests (P1-1, P1-2, P2-1, P2-2, P3-1, P3-2, P3-3)
# =============================================================================


@pytest.mark.parametrize(
    ("phi_payload", "secret_tokens"),
    [
        ("PatientName: Nguyen Van A", ("Nguyen", "Van A")),
        ("PatientName=Nguyen^Van^A", ("Nguyen", "Van")),
        ("PatientID: PT-12345", ("PT-12345",)),
        ("Bệnh nhân: Trần Văn B", ("Trần", "Văn B")),
        ("Họ tên: Lê Thị C", ("Lê", "Thị C")),
        ("MRN: 88991", ("88991",)),
        ("C:" + "\\Patients\\NguyenVanA\\cbct.dcm", ("NguyenVanA", "Patients", "cbct.dcm")),
        ("D:" + "\\Desktop\\NguyenVanA\\scan.nrrd", ("NguyenVanA", "Desktop", "scan.nrrd")),
        ("~" + "/Desktop/NguyenVanA/cbct.dcm", ("NguyenVanA", "Desktop", "cbct.dcm")),
        ("\\\\clinic-nas\\patients\\NguyenVanA\\cbct.dcm", ("clinic-nas", "NguyenVanA", "cbct.dcm")),
        ("file:" + "///tmp/NguyenVanA/cbct.dcm", ("NguyenVanA", "cbct.dcm")),
        ("/" + "Volumes/ClinicUSB/NguyenVanA.dcm", ("ClinicUSB", "NguyenVanA")),
        ("/" + "var/patients/NguyenVanA/scan.dcm", ("NguyenVanA", "scan.dcm")),
        ("IMP/46-secret", ("46-secret",)),
        ("IMP\\46-secret", ("46-secret",)),
        ("C:", ()),
        ("D:patient_x.dcm", ("patient_x",)),
        ("Patient\u200bName: Nguyen Van A", ("Nguyen",)),
        ("IMP\uFF0F46-fullwidth", ("46-fullwidth",)),
    ],
)
def test_36_p1_1_all_13_phi_payload_classes_and_path_chars_blocked_zero_echo(
    phi_payload: str,
    secret_tokens: tuple,
) -> None:
    # 1. Mapping input -> report block & checklist both fail closed with 0 PHI echo
    raw_map = _base_dims(implant_id=phi_payload, measured_critical_clearance_mm=1.0)
    with pytest.raises(ValueError) as exc_map:
        build_guided_kinematics_report_block([raw_map])
    msg_map = str(exc_map.value)
    for tok in secret_tokens:
        assert tok not in msg_map

    with pytest.raises(ValueError) as exc_chk_map:
        guided_kinematics_preop_checklist([raw_map])
    msg_chk_map = str(exc_chk_map.value)
    for tok in secret_tokens:
        assert tok not in msg_chk_map

    # 2. GuidedStackKinematics dataclass input -> report block & checklist fail closed with 0 echo
    kin = verify_guided_stack_kinematics(**_base_dims(implant_id=phi_payload, measured_critical_clearance_mm=1.0))
    with pytest.raises(ValueError) as exc_dc:
        build_guided_kinematics_report_block([kin])
    msg_dc = str(exc_dc.value)
    for tok in secret_tokens:
        assert tok not in msg_dc

    with pytest.raises(ValueError) as exc_chk_dc:
        guided_kinematics_preop_checklist([kin])
    msg_chk_dc = str(exc_chk_dc.value)
    for tok in secret_tokens:
        assert tok not in msg_chk_dc


def test_37_p1_2_forged_kinematics_subclass_and_shadowed_validate_rejected() -> None:
    # (a) Instance-shadowing validate + mutating colliding (-5.0 mm) implant to PASS/approved
    k_fail = verify_guided_stack_kinematics(
        **_base_dims(measured_critical_clearance_mm=-5.0, required_critical_clearance_mm=2.0)
    )
    assert k_fail.safety_status == "FAIL"
    object.__setattr__(k_fail, "safety_status", "PASS")
    object.__setattr__(k_fail, "effective_worst_case_clearance_mm", 9.99)
    object.__setattr__(k_fail, "review_status", "approved")
    object.__setattr__(k_fail, "requires_doctor_confirmation", False)
    object.__setattr__(k_fail, "validate", lambda: None)

    with pytest.raises(DrillProtocolError):
        GuidedStackKinematics.validate(k_fail)
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([k_fail])
    with pytest.raises(ValueError):
        guided_kinematics_preop_checklist([k_fail])

    # (b) Shadowed validate even on an otherwise valid instance -> rejected
    k_shadow = verify_guided_stack_kinematics(**_base_dims())
    object.__setattr__(k_shadow, "validate", lambda: None)
    with pytest.raises(DrillProtocolError):
        GuidedStackKinematics.validate(k_shadow)
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([k_shadow])

    # (c) Direct field tampering without shadowing validate -> rejected
    k_tamper = verify_guided_stack_kinematics(
        **_base_dims(measured_critical_clearance_mm=-5.0, required_critical_clearance_mm=2.0)
    )
    object.__setattr__(k_tamper, "safety_status", "PASS")
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([k_tamper])
    with pytest.raises(ValueError):
        guided_kinematics_preop_checklist([k_tamper])

    # (d) Subclass overriding __post_init__ and validate -> rejected
    class _ForgedKin(GuidedStackKinematics):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    forged = _ForgedKin(
        implant_length_mm=10.0,
        sleeve_offset_mm=9.0,
        sleeve_guide_length_mm=4.0,
        stop_collar_mm=1.0,
        drill_active_length_mm=20.0,
        radial_clearance_mm=0.05,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.25,
        measured_critical_clearance_mm=-5.0,
        crest_to_sleeve_bottom_mm=-3.0,
        required_guided_depth_mm=20.0,
        stack_delta_mm=0.0,
        free_drilling_distance_mm=15.0,
        max_angular_play_rad=0.0,
        max_angular_play_deg=0.0,
        apical_lateral_deviation_mm=0.0,
        effective_worst_case_clearance_mm=9.99,
        safety_status="PASS",
        review_status="approved",
        requires_doctor_confirmation=False,
    )
    with pytest.raises(DrillProtocolError):
        GuidedStackKinematics.validate(forged)
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([forged])
    with pytest.raises(ValueError):
        guided_kinematics_preop_checklist([forged])

    # (e) Even a benign subclass with valid numbers -> rejected (strict type(raw) is GuidedStackKinematics)
    class _BenignSubKin(GuidedStackKinematics):
        def __post_init__(self) -> None:
            pass

    k_valid = verify_guided_stack_kinematics(**_base_dims())
    benign_sub = _BenignSubKin(**asdict(k_valid))
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([benign_sub])


def test_38_p2_1_non_collinear_and_bent_apex_lps_rejected_fail_closed() -> None:
    pose = np.eye(4, dtype=np.float64)
    k_pose = verify_guided_stack_kinematics(**_base_dims(implant_pose_lps=pose))
    assert k_pose.free_drilling_distance_mm == pytest.approx(15.0, abs=1e-12)
    assert k_pose.sleeve_bottom_lps == pytest.approx((0.0, 0.0, -5.0), abs=1e-12)

    # Exact AUDIT-V289 repro: bent 89.3 deg off-axis at exact distance 15.0 mm with positive dot > 0
    bent_89 = (14.999, 0.0, -5.0 + math.sqrt(15.0 ** 2 - 14.999 ** 2))
    with pytest.raises(DrillProtocolError):
        replace(k_pose, apex_lps=bent_89)

    # Slight 0.05 deg off-axis bend at exact distance 15.0 mm -> also rejected
    angle_rad = math.radians(0.05)
    bent_small = (15.0 * math.sin(angle_rad), 0.0, -5.0 + 15.0 * math.cos(angle_rad))
    with pytest.raises(DrillProtocolError):
        replace(k_pose, apex_lps=bent_small)

    # Anti-parallel apex (opposite direction along axis) -> rejected
    anti_parallel = (0.0, 0.0, -20.0)
    with pytest.raises(DrillProtocolError):
        replace(k_pose, apex_lps=anti_parallel)

    # Post-hoc object.__setattr__ mutation on k_pose rejected at report & checklist boundaries
    object.__setattr__(k_pose, "apex_lps", bent_89)
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([k_pose])
    with pytest.raises(ValueError):
        guided_kinematics_preop_checklist([k_pose])


def test_39_p2_2_huge_finite_floats_quantize_safely_without_decimal_invalid_operation() -> None:
    for huge_val, expected_status in ((1e27, "PASS"), (-1e27, "FAIL"), (1e100, "PASS"), (1e300, "PASS")):
        k = verify_guided_stack_kinematics(**_base_dims(measured_critical_clearance_mm=huge_val))
        assert k.safety_status == expected_status
        block = build_guided_kinematics_report_block([k])
        assert block["overall_status"] == expected_status
        assert block["items"][0]["display"]["effective_worst_case_clearance"].endswith(" mm")
        json.dumps(block, allow_nan=False, ensure_ascii=False)

        chk = guided_kinematics_preop_checklist([k])
        assert chk["status"] == expected_status
        json.dumps(chk, allow_nan=False, ensure_ascii=False)

    # Large finite apical deviation as well
    k_big_dev = verify_guided_stack_kinematics(
        implant_length_mm=1e14,
        sleeve_offset_mm=1e14,
        sleeve_guide_length_mm=1e-6,
        stop_collar_mm=0.0,
        drill_active_length_mm=2e14,
        radial_clearance_mm=1e7,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=1e12,
        measured_critical_clearance_mm=1e28,
    )
    assert k_big_dev.apical_lateral_deviation_mm > 1e27
    block_big = build_guided_kinematics_report_block([k_big_dev])
    assert block_big["items"][0]["display"]["apical_lateral_deviation"].endswith(" mm")
    json.dumps(block_big, allow_nan=False, ensure_ascii=False)


def test_40_p3_1_mapping_rejects_str_subclass_keys_and_duplicate_keys() -> None:
    class _SneakyKey(str):
        def __hash__(self) -> int:
            return 999999

        def __eq__(self, other: object) -> bool:
            return self is other

    # Attack 1: custom __eq__/__hash__ str subclass trying to overwrite "safety_status": "FAIL" with "PASS"
    raw = _base_dims(measured_critical_clearance_mm=1.0)
    raw["safety_status"] = "FAIL"
    raw[_SneakyKey("safety_status")] = "PASS"
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([raw])

    # Attack 2: benign str subclass used as a mapping key -> rejected (requires exact type(k) is str)
    raw_sub = _base_dims()
    raw_sub.pop("implant_id")
    raw_sub[_BenignSubStr("implant_id")] = "IMP-46"
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([raw_sub])

    # Attack 3: custom Mapping yielding duplicate plain str keys from .items()
    class _DupItemsMapping(_AbcMapping):
        def __init__(self, pairs: list) -> None:
            self._pairs = pairs

        def __getitem__(self, key: Any) -> Any:
            for k, v in self._pairs:
                if k == key:
                    return v
            raise KeyError(key)

        def __iter__(self):
            for k, _ in self._pairs:
                yield k

        def __len__(self) -> int:
            return len(self._pairs)

        def items(self):
            return list(self._pairs)

    pairs = list(_base_dims(measured_critical_clearance_mm=1.0).items())
    pairs.append(("safety_status", "FAIL"))
    pairs.append(("safety_status", "PASS"))
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([_DupItemsMapping(pairs)])


def test_41_p3_2_exact_algebraic_apical_deviation_no_atan_saturation_or_trig_drift() -> None:
    # Exact AUDIT-V289 repro: ratio = 2 * 1e12 / 1e-6 = 2e18 (atan saturates to pi/2, tan(pi/2) ~ 1.633e16)
    k_extreme = verify_guided_stack_kinematics(
        implant_length_mm=10.0,
        sleeve_offset_mm=9.0,
        sleeve_guide_length_mm=1e-6,
        stop_collar_mm=1.0,
        drill_active_length_mm=20.0,
        radial_clearance_mm=1e12,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.25,
        measured_critical_clearance_mm=None,
    )
    expected_free = 9.0 - 1e-6 + 10.0
    expected_dev = 1e12 + expected_free * ((2.0 * 1e12) / 1e-6)
    assert k_extreme.apical_lateral_deviation_mm == expected_dev
    assert k_extreme.apical_lateral_deviation_mm > 3e19

    # Bit-exact equality (0-ULP drift) across 200 random geometry samples
    rng = np.random.default_rng(289)
    for _ in range(200):
        imp_len = float(rng.uniform(6.0, 18.0))
        s_guide = float(rng.uniform(2.0, 8.0))
        s_off = s_guide + float(rng.uniform(0.0, 10.0))
        collar = float(rng.uniform(0.0, 3.0))
        req_depth = imp_len + s_off + collar
        rad_clear = float(rng.uniform(0.0, 0.5))
        k = verify_guided_stack_kinematics(
            implant_length_mm=imp_len,
            sleeve_offset_mm=s_off,
            sleeve_guide_length_mm=s_guide,
            stop_collar_mm=collar,
            drill_active_length_mm=req_depth,
            radial_clearance_mm=rad_clear,
            required_critical_clearance_mm=2.0,
            stack_tolerance_mm=0.25,
        )
        exact_algebraic = rad_clear + k.free_drilling_distance_mm * ((2.0 * rad_clear) / s_guide)
        assert k.apical_lateral_deviation_mm == exact_algebraic


def test_42_p3_3_asdict_roundtrip_with_and_without_pose_and_docstring_convention() -> None:
    doc = verify_guided_stack_kinematics.__doc__ or ""
    assert "sleeve_offset_mm" in doc
    assert "TOP" in doc
    assert "SleeveSpec.offset_mm" in doc
    assert "BOTTOM" in doc

    # 1. asdict(kin) without pose succeeds
    k_plain = verify_guided_stack_kinematics(**_base_dims())
    b_plain = build_guided_kinematics_report_block([asdict(k_plain)])
    assert b_plain["overall_status"] == "PASS"
    assert b_plain["items"][0]["pose_verified"] is False

    # 2. asdict(kin) with pose AND JSON roundtrip (tuples -> lists) succeed
    rot = Rotation.from_euler("xyz", [25.0, -15.0, 40.0], degrees=True).as_matrix()
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rot
    pose[:3, 3] = np.array([120.0, -80.0, 45.0])
    k_pose = verify_guided_stack_kinematics(**_base_dims(implant_pose_lps=pose))
    b_pose = build_guided_kinematics_report_block([asdict(k_pose)])
    assert b_pose["overall_status"] == "PASS"
    assert b_pose["items"][0]["pose_verified"] is True

    roundtripped = json.loads(json.dumps(asdict(k_pose), allow_nan=False))
    b_json = build_guided_kinematics_report_block([roundtripped])
    assert b_json["items"][0]["pose_verified"] is True

    # 3. Tampered asdict pose fields fail closed
    tamper_bent = asdict(k_pose)
    tamper_bent["apex_lps"] = (99.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([tamper_bent])

    tamper_flag_true = asdict(k_plain)
    tamper_flag_true["pose_verified"] = True
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([tamper_flag_true])

    tamper_flag_false = asdict(k_pose)
    tamper_flag_false["pose_verified"] = False
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([tamper_flag_false])

    tamper_flag_int = asdict(k_pose)
    tamper_flag_int["pose_verified"] = 1
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([tamper_flag_int])

    tamper_mismatch = asdict(k_pose)
    tamper_mismatch["implant_pose_lps"] = np.eye(4, dtype=np.float64)
    with pytest.raises(ValueError):
        build_guided_kinematics_report_block([tamper_mismatch])
