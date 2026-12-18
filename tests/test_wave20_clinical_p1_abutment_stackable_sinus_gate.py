"""Wave20 CLINICAL-P1 regression suite (synthetic / analytic oracles only — RESEARCH ONLY).

1. ``custom_abutment_qc`` P1-3: the fabricated ``indexing_radial_clearance_mm = 0.02`` default is gone;
   an engaging abutment without a measured clearance fails closed (``UNKNOWN`` /
   ``INDEXING_CLEARANCE_UNVERIFIED``) in the core AND in the Slicer diagnostics mirror.
2. ``stackable_guide_qc`` SG-1: a 30 deg tilted platform (r = 2.05 mm, centre clearance 1.0 mm) whose
   highest rim pierces the reduction plane (oracle rim clearance -0.025 mm) FAILs when the per-platform
   axis + radius are supplied, identically under identity + 10 random ``SE(3)`` 1000 mm poses.
3. ``implant_edit`` maxilla sinus gate (OPUS-E2E-SAFETY-AUDIT-1 P2-1): a negative effective sinus
   clearance (``collision_sinus=False``, raw 0.0, effective -0.2 mm) now blocks, and the clinician-run
   Step 3 sinus segmentation flows through ``edit_context_for_session`` into
   ``EditContext.masks["maxillary_sinus"]``.

Verification tier: synthetic phantoms / closed-form oracles; NOT real_lower/real_upper, NOT Windows,
NOT clinically validated.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_SLICER_LIB_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.custom_abutment_qc import (  # noqa: E402
    CUSTOM_ABUTMENT_FAILURE_REASONS,
    CustomAbutmentError,
    CustomAbutmentQC,
    CustomAbutmentSpec,
    CustomAbutmentThresholds,
    evaluate_custom_abutment_qc,
)
from ivn.geom.grid import LabelMap  # noqa: E402
from ivn.stackable_guide_qc import (  # noqa: E402
    BoneReductionPlaneSpec,
    IndexingAnchorSpec,
    StackableGuideAssemblyQC,
    StackableGuideError,
    StackableGuideThresholds,
    evaluate_stackable_guide_assembly_qc,
)
from ImplantVNLib.logic.custom_abutment_step import (  # noqa: E402
    CustomAbutmentStepError,
    custom_abutment_diagnostics,
)
from ImplantVNLib.logic.stackable_guide_step import (  # noqa: E402
    StackableGuideStepError,
    stackable_guide_assembly_diagnostics,
)
from ImplantVNLib.logic import implant_edit as ie  # noqa: E402
from ImplantVNLib.logic import sinus_step  # noqa: E402
from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    CLINICIAN_SINUS_INPUT,
    PASS,
    UNKNOWN,
    CheckRow,
    EditContext,
    EditPose,
    SafetyReport,
    edit_context_for_session,
    evaluate_pose,
    safety_report_blocker,
)
from ImplantVNLib.logic.real_unlock import ApprovedValues  # noqa: E402
from ImplantVNLib.ui import sinus_panel  # noqa: E402


# =============================================================================
# Shared SE(3) helpers
# =============================================================================


def _random_se3(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q * d
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] = -rot[:, 0]
    t_dir = rng.standard_normal(3)
    t_dir /= np.linalg.norm(t_dir)
    return rot, t_dir * float(t_norm)


_POSES: List[Tuple[np.ndarray, np.ndarray]] = [(np.eye(3), np.zeros(3))] + [
    _random_se3(2000 + s) for s in range(10)
]


def _pt(rot: np.ndarray, trans: np.ndarray, p: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(p, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _vec(rot: np.ndarray, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(v, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


# =============================================================================
# 1. custom_abutment_qc P1-3 — no fabricated indexing clearance
# =============================================================================


def _abt_thresholds() -> CustomAbutmentThresholds:
    return CustomAbutmentThresholds(
        max_subgingival_cement_depth_mm=1.50,
        max_supragingival_margin_exposure_mm=0.0,
        min_chimney_retention_height_mm=4.0,
        max_emergence_flare_angle_deg=45.0,
        min_indexing_clearance_mm=0.01,
        max_indexing_clearance_mm=0.04,
        max_soft_tissue_blanching_mm=0.50,
    )


def _abt_spec(rot: np.ndarray = np.eye(3), trans: np.ndarray = np.zeros(3), **overrides: Any) -> CustomAbutmentSpec:
    base: Dict[str, Any] = dict(
        site_id="Site-11",
        platform_center_lps=_pt(rot, trans, (0.0, 0.0, 0.0)),
        axis_apical_to_coronal_lps=_vec(rot, (0.0, 0.0, 1.0)),
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.2,
        chimney_height_mm=4.5,
        chimney_radius_mm=1.8,
        indexing_geometry="internal_hex",
        margin_curve_lps=(),
    )
    base.update(overrides)
    return CustomAbutmentSpec(**base)


def _flat_gingiva(z_level: float, rot: np.ndarray = np.eye(3), trans: np.ndarray = np.zeros(3),
                  half: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    local = np.array([[-half, -half, z_level], [half, -half, z_level], [half, half, z_level], [-half, half, z_level]])
    verts = local @ rot.T + trans[None, :]
    return verts.astype(np.float64), np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)


def test_abutment_default_is_none_never_fabricated_002() -> None:
    fld = {f.name: f for f in dataclasses.fields(CustomAbutmentSpec)}["indexing_radial_clearance_mm"]
    assert fld.default is None
    spec = _abt_spec()
    assert spec.indexing_radial_clearance_mm is None
    assert "INDEXING_CLEARANCE_UNVERIFIED" in CUSTOM_ABUTMENT_FAILURE_REASONS


@pytest.mark.parametrize("pose_idx", range(len(_POSES)))
def test_abutment_omitted_clearance_fails_closed_unknown_se3(pose_idx: int) -> None:
    rot, trans = _POSES[pose_idx]
    v, f = _flat_gingiva(3.0, rot, trans)
    qc = evaluate_custom_abutment_qc(_abt_spec(rot, trans), v, f, thresholds=_abt_thresholds())
    # Old bug: status=PASS, reasons=(), indexing_radial_clearance_mm=0.02 echoed as if measured.
    assert qc.status == "UNKNOWN" and qc.passed is False
    assert qc.failure_reasons == ("INDEXING_CLEARANCE_UNVERIFIED",)
    assert qc.indexing_radial_clearance_mm is None
    assert qc.margin_coverage_fraction == pytest.approx(1.0, abs=1e-9)
    assert qc.max_subgingival_cement_depth_mm == pytest.approx(0.8, abs=1e-9)
    diag = custom_abutment_diagnostics([qc])
    assert diag["overall_status"] == "UNKNOWN" and diag["passed"] is False and diag["n_unknown"] == 1
    assert diag["sites"][0]["indexing_radial_clearance_mm"] is None
    assert diag["blocking_reasons"] == ["INDEXING_CLEARANCE_UNVERIFIED"]


@pytest.mark.parametrize("pose_idx", [0, 3, 7])
def test_abutment_explicit_clearance_pass_and_fail(pose_idx: int) -> None:
    rot, trans = _POSES[pose_idx]
    v, f = _flat_gingiva(3.0, rot, trans)
    ok = evaluate_custom_abutment_qc(
        _abt_spec(rot, trans, indexing_radial_clearance_mm=0.02), v, f, thresholds=_abt_thresholds()
    )
    assert ok.status == "PASS" and ok.passed is True and ok.failure_reasons == ()
    assert ok.indexing_radial_clearance_mm == 0.02
    bad = evaluate_custom_abutment_qc(
        _abt_spec(rot, trans, indexing_radial_clearance_mm=0.08), v, f, thresholds=_abt_thresholds()
    )
    assert bad.status == "FAIL" and bad.failure_reasons == ("INDEXING_CLEARANCE_OUT_OF_RANGE",)
    assert custom_abutment_diagnostics([ok])["overall_status"] == "PASS"
    assert custom_abutment_diagnostics([bad])["overall_status"] == "FAIL"


def test_abutment_non_engaging_needs_no_clearance() -> None:
    v, f = _flat_gingiva(3.0)
    qc = evaluate_custom_abutment_qc(_abt_spec(indexing_geometry="non_engaging"), v, f, thresholds=_abt_thresholds())
    assert qc.status == "PASS" and qc.failure_reasons == () and qc.indexing_radial_clearance_mm is None


def test_abutment_unverified_plus_measured_failure_is_fail_with_both_reasons() -> None:
    v, f = _flat_gingiva(3.0)
    qc = evaluate_custom_abutment_qc(_abt_spec(chimney_height_mm=3.0), v, f, thresholds=_abt_thresholds())
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.failure_reasons == ("CHIMNEY_RETENTION_TOO_SHORT", "INDEXING_CLEARANCE_UNVERIFIED")
    assert custom_abutment_diagnostics([qc])["overall_status"] == "FAIL"


def test_abutment_unverified_with_no_coverage_keeps_both_unknown_reasons() -> None:
    v, f = _flat_gingiva(3.0)
    v = v + np.array([100.0, 0.0, 0.0])  # gingiva far from the cuff -> coverage 0
    qc = evaluate_custom_abutment_qc(_abt_spec(), v, f, thresholds=_abt_thresholds())
    assert qc.status == "UNKNOWN"
    assert qc.failure_reasons == ("NO_GINGIVAL_SURFACE_OVERLAP", "INDEXING_CLEARANCE_UNVERIFIED")
    assert custom_abutment_diagnostics([qc])["overall_status"] == "UNKNOWN"


def test_abutment_forged_pass_or_echo_rejected_by_core_and_mirror() -> None:
    v, f = _flat_gingiva(3.0)
    qc = evaluate_custom_abutment_qc(_abt_spec(), v, f, thresholds=_abt_thresholds())
    kw = dict(object.__getattribute__(qc, "__dict__"))
    forged_pass = dict(kw, status="PASS", passed=True, failure_reasons=())
    with pytest.raises(CustomAbutmentError):
        CustomAbutmentQC(**forged_pass)
    forged_echo = dict(kw, indexing_radial_clearance_mm=0.02, status="PASS", passed=True, failure_reasons=())
    with pytest.raises(CustomAbutmentError):
        CustomAbutmentQC(**forged_echo)
    # Monkeypatch-proof mirror: forge __dict__ directly past validate().
    fake = object.__new__(CustomAbutmentQC)
    object.__getattribute__(fake, "__dict__").update(forged_pass)
    with pytest.raises(CustomAbutmentStepError):
        custom_abutment_diagnostics([fake])


# =============================================================================
# 2. stackable_guide_qc SG-1 — tilted platform rim vs. reduction plane
# =============================================================================

_TILT = math.radians(30.0)
_RADIUS = 2.05
_ORACLE_RIM = 1.0 - _RADIUS * math.sin(_TILT)  # = -0.025 mm


def _sg_thresholds(min_clr: float = 1.0) -> StackableGuideThresholds:
    return StackableGuideThresholds(
        min_indexing_anchors=3,
        max_anchor_position_mismatch_mm=0.15,
        max_anchor_axis_divergence_deg=2.0,
        min_anchor_tripod_span_mm=25.0,
        min_anchor_tripod_area_mm2=250.0,
        min_reduction_plane_clearance_mm=min_clr,
        max_total_stack_height_mm=22.0,
        max_seating_gap_mm=0.10,
    )


def _sg_inputs(rot: np.ndarray, trans: np.ndarray) -> Dict[str, Any]:
    side = 30.0
    h = 0.5 * math.sqrt(3.0) * side
    pts = [(-0.5 * side, -h / 3.0, 5.0), (0.5 * side, -h / 3.0, 5.0), (0.0, 2.0 * h / 3.0, 5.0)]
    kinds = ("vertical_pin", "magnet_socket", "dovetail_slot")
    anchors = [
        IndexingAnchorSpec(
            anchor_id=f"ANC_{i + 1}",
            base_point_lps=_pt(rot, trans, p),
            carrier_point_lps=_pt(rot, trans, p),
            axis_lps=_vec(rot, (0.0, 0.0, 1.0)),
            nominal_radius_mm=1.5,
            coupling_kind=kinds[i],
        )
        for i, p in enumerate(pts)
    ]
    plane = BoneReductionPlaneSpec(
        plane_point_lps=_pt(rot, trans, (0.0, 0.0, 10.0)),
        occlusal_normal_lps=_vec(rot, (0.0, 0.0, 1.0)),
        target_restorative_space_mm=15.0,
    )
    return dict(
        anchors=anchors,
        reduction_plane=plane,
        implant_platforms_lps=[_pt(rot, trans, (0.0, 0.0, 9.0))],  # centre clearance 1.0 mm
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        axis=_vec(rot, (math.sin(_TILT), 0.0, math.cos(_TILT))),
    )


@pytest.mark.parametrize("pose_idx", range(len(_POSES)))
@pytest.mark.parametrize("min_clr", [1.0, 0.0])
def test_stackable_tilted_rim_pierces_plane_fails_se3(pose_idx: int, min_clr: float) -> None:
    rot, trans = _POSES[pose_idx]
    inp = _sg_inputs(rot, trans)
    axis = inp.pop("axis")
    anchors = inp.pop("anchors")
    # Legacy point model (old bug path): centre clearance +1.000 mm, rim not checked.
    legacy = evaluate_stackable_guide_assembly_qc(anchors, thresholds=_sg_thresholds(min_clr), **inp)
    assert legacy.platform_rim_clearance_checked is False
    assert legacy.per_platform_reduction_clearance_mm[0] == pytest.approx(1.0, abs=1e-9)
    assert legacy.status == "PASS"
    # Rim model: exact highest-rim clearance -0.025 mm -> FAIL.
    qc = evaluate_stackable_guide_assembly_qc(
        anchors,
        thresholds=_sg_thresholds(min_clr),
        implant_platform_axes_lps=[axis],
        implant_platform_radii_mm=[_RADIUS],
        **inp,
    )
    assert _ORACLE_RIM == pytest.approx(-0.025, abs=1e-15)
    assert qc.platform_rim_clearance_checked is True
    assert qc.per_platform_reduction_clearance_mm[0] == pytest.approx(_ORACLE_RIM, abs=1e-9)
    assert qc.min_reduction_plane_clearance_mm == pytest.approx(_ORACLE_RIM, abs=1e-9)
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.failure_reasons == ("BONE_REDUCTION_CLEARANCE_VIOLATION",)
    diag = stackable_guide_assembly_diagnostics(qc)
    assert diag["status"] == "FAIL" and diag["platform_rim_clearance_checked"] is True
    assert diag["per_platform_reduction_clearance_mm"][0] == pytest.approx(_ORACLE_RIM, abs=1e-9)
    assert diag["implant_platform_radii_mm"] == [_RADIUS]


def test_stackable_axis_sign_and_scale_invariant_radius_zero_matches_point() -> None:
    inp = _sg_inputs(np.eye(3), np.zeros(3))
    axis = inp.pop("axis")
    anchors = inp.pop("anchors")
    flipped = tuple(-5.0 * c for c in axis)
    qc = evaluate_stackable_guide_assembly_qc(
        anchors, thresholds=_sg_thresholds(), implant_platform_axes_lps=[flipped],
        implant_platform_radii_mm=[_RADIUS], **inp,
    )
    assert qc.per_platform_reduction_clearance_mm[0] == pytest.approx(_ORACLE_RIM, abs=1e-12)
    zero = evaluate_stackable_guide_assembly_qc(
        anchors, thresholds=_sg_thresholds(), implant_platform_axes_lps=np.array([axis]),
        implant_platform_radii_mm=np.array([0.0]), **inp,
    )
    assert zero.platform_rim_clearance_checked is True
    assert zero.per_platform_reduction_clearance_mm[0] == pytest.approx(1.0, abs=1e-12)
    assert zero.status == "PASS"
    stackable_guide_assembly_diagnostics(zero)


@pytest.mark.parametrize(
    "axes,radii",
    [
        ("AXIS", None),
        (None, [2.05]),
        ("AXIS", [2.05, 2.05]),
        ("AXIS", []),
        ([(0.0, 0.0, 0.0)], [2.05]),
        ("AXIS", [-0.1]),
        ("AXIS", [float("nan")]),
        ("AXIS", [float("inf")]),
        ("AXIS", [True]),
    ],
)
def test_stackable_rim_inputs_fail_closed(axes: Any, radii: Any) -> None:
    inp = _sg_inputs(np.eye(3), np.zeros(3))
    axis = inp.pop("axis")
    anchors = inp.pop("anchors")
    axes_val = [axis] if axes == "AXIS" else axes
    with pytest.raises(StackableGuideError):
        evaluate_stackable_guide_assembly_qc(
            anchors, thresholds=_sg_thresholds(), implant_platform_axes_lps=axes_val,
            implant_platform_radii_mm=radii, **inp,
        )


def test_stackable_forged_rim_fields_rejected_by_core_and_mirror() -> None:
    inp = _sg_inputs(np.eye(3), np.zeros(3))
    axis = inp.pop("axis")
    anchors = inp.pop("anchors")
    qc = evaluate_stackable_guide_assembly_qc(
        anchors, thresholds=_sg_thresholds(), implant_platform_axes_lps=[axis],
        implant_platform_radii_mm=[_RADIUS], **inp,
    )
    kw = dict(object.__getattribute__(qc, "__dict__"))
    forged_variants = [
        # Drop the rim inputs but keep claiming they were checked.
        dict(kw, implant_platform_axes_lps=None, implant_platform_radii_mm=None),
        # Keep rim inputs but claim legacy centre clearance + PASS.
        dict(kw, per_platform_reduction_clearance_mm=(1.0,), min_reduction_plane_clearance_mm=1.0,
             min_prosthetic_conversion_space_mm=16.0, status="PASS", passed=True, failure_reasons=()),
        # Only one of the two rim inputs.
        dict(kw, implant_platform_radii_mm=None),
        dict(kw, platform_rim_clearance_checked=False),
    ]
    for forged in forged_variants:
        with pytest.raises(StackableGuideError):
            StackableGuideAssemblyQC(**forged)
        fake = object.__new__(StackableGuideAssemblyQC)
        object.__getattribute__(fake, "__dict__").update(forged)
        with pytest.raises(StackableGuideStepError):
            stackable_guide_assembly_diagnostics(fake)


# =============================================================================
# 3. implant_edit maxilla sinus gate (OPUS-E2E-SAFETY-AUDIT-1 P2-1)
# =============================================================================

_N = 40
_AFF = np.eye(4)
_AFF[:3, 3] = (-20.0, -20.0, -20.0)  # LPS = index - 20, 1 mm voxels
_Z = np.arange(_N)[:, None, None] - 20.0
_Y = np.arange(_N)[None, :, None] - 20.0
_X = np.arange(_N)[None, None, :] - 20.0
_BONE = (np.abs(_X) <= 12) & (np.abs(_Y) <= 12) & (_Z <= 5) & (_Z >= -20)
_SINUS = (np.abs(_X) <= 12) & (np.abs(_Y) <= 12) & (_Z >= 6) & (_Z <= 18)
_TEETH = (np.abs(_X - 15) <= 2) & (np.abs(_Y) <= 2) & (_Z <= -12)
_PROV = {"approved_by": "SYNTHETIC-REVIEWER-1", "approved_at": "2026-12-18T00:00:00Z"}
_VALS = {
    "safety.min_adjacent_tooth_distance_mm": 1.5,
    "decision.min_bone_wall_effective_mm": 0.5,
    "decision.bone_containment_ratio_min": 0.85,
    "measurement.error_budget_mm": 0.2,
    "measurement.min_wall_mm": 0.5,
}
_APPROVED = ApprovedValues(values=_VALS, provenance={k: dict(_PROV) for k in _VALS})
# Apex at z = +5.0 (platform z = -5, axis +z, L = 10): audit repro -> collision False, raw 0.0, eff -0.2.
_POSE_TOUCH = EditPose((0.0, 0.0, -5.0), (0.0, 0.0, 1.0), 4.0, 10.0)


def _phantom_bundle(with_sinus: bool) -> Any:
    m = {"maxilla_skull": _BONE, "upper_teeth": _TEETH}  # == real_upper seg.npz key set (no sinus)
    if with_sinus:
        m["maxillary_sinus"] = _SINUS
    return NS(
        pathway="maxilla",
        is_real=True,
        volume_data=np.zeros((_N, _N, _N), np.float32),
        volume_affine_lps=_AFF,
        masks={k: NS(data=v, affine_ijk_to_lps=_AFF) for k, v in m.items()},
        measurement_params={"bl_dir_lps": [1.0, 0.0, 0.0]},
        meta={},
    )


def test_sinus_gate_blocks_negative_effective_clearance_synthetic_report() -> None:
    rows = (
        CheckRow("bone_containment_ratio", "containment", 1.0, PASS, ">= 0.85", "", True),
        CheckRow("clearance_sinus_effective_mm", "sinus eff", -0.2, UNKNOWN, "", "chỉ hiển thị số", False),
    )
    metrics = {
        "bone_containment_ratio": 1.0,
        "collision_sinus": False,
        "clearance_sinus_mm": 0.0,
        "clearance_sinus_effective_mm": -0.2,
    }
    report = SafetyReport(rows, PASS, metrics, {})
    ctx = NS(masks={"bone": object(), "maxillary_sinus": object()}, clinician_canal=None,
             clinician_canal_error=None, bl_dir_error=None)
    blocker = safety_report_blocker(report, ctx)
    assert blocker is not None and "xoang" in blocker  # previously None
    ok_metrics = dict(metrics, clearance_sinus_mm=0.5, clearance_sinus_effective_mm=0.3)
    ok_rows = (rows[0], CheckRow("clearance_sinus_effective_mm", "sinus eff", 0.3, UNKNOWN, "", "", False))
    assert safety_report_blocker(SafetyReport(ok_rows, PASS, ok_metrics, {}), ctx) is None
    # Exactly zero effective clearance is not negative -> not blocked by this rule.
    zero_metrics = dict(metrics, clearance_sinus_effective_mm=0.0)
    zero_rows = (rows[0], CheckRow("clearance_sinus_effective_mm", "sinus eff", 0.0, UNKNOWN, "", "", False))
    assert safety_report_blocker(SafetyReport(zero_rows, PASS, zero_metrics, {}), ctx) is None


def test_sinus_gate_blocks_audit_phantom_pose_with_ai_mask() -> None:
    ctx = EditContext._from_real_bundle(_phantom_bundle(True), approved=_APPROVED)
    rep = evaluate_pose(ctx, _POSE_TOUCH)
    m = rep.metrics
    assert m["collision_sinus"] is False or m["collision_sinus"] == np.False_
    assert m["clearance_sinus_mm"] == pytest.approx(0.0, abs=1e-9)
    assert m["clearance_sinus_effective_mm"] == pytest.approx(-0.2, abs=1e-9)
    assert m["bone_containment_ratio"] == pytest.approx(1.0, abs=1e-12)
    blocker = safety_report_blocker(rep, ctx)
    assert blocker is not None and "xoang" in blocker


class _Session:
    def __init__(self, bundle: Any, inputs: Dict[str, Any]) -> None:
        self.demo_bundle = bundle
        self.real_seed = NS(platform_lps=(0.0, 0.0, -5.0), axis_lps=(0.0, 0.0, 1.0))
        self.real_inputs = inputs
        self.demo_mode = False

    def approved_values(self) -> ApprovedValues:
        return _APPROVED


def test_clinician_sinus_mask_flows_into_edit_context_and_blocks() -> None:
    bundle = _phantom_bundle(False)
    masks_before = dict(bundle.masks)
    calls: List[int] = []

    def provider() -> LabelMap:
        calls.append(1)
        return LabelMap(_SINUS.copy(), _AFF)

    session = _Session(bundle, {CLINICIAN_SINUS_INPUT: provider})
    ctx = edit_context_for_session(session, preview_only=False)
    assert calls == [1]
    assert "maxillary_sinus" in ctx.masks and ctx.clinician_sinus_error is None
    assert np.array_equal(ctx.masks["maxillary_sinus"].data, _SINUS)
    # bundle.masks untouched (no new key, same objects).
    assert bundle.masks == masks_before and "maxillary_sinus" not in bundle.masks
    rep = evaluate_pose(ctx, _POSE_TOUCH)
    assert rep.metrics["clearance_sinus_effective_mm"] == pytest.approx(-0.2, abs=1e-9)
    blocker = safety_report_blocker(rep, ctx)
    assert blocker is not None and "xoang" in blocker

    # Without the Step 3 provider nothing is invented (demo/real_upper compatible).
    ctx_none = edit_context_for_session(_Session(bundle, {}), preview_only=False)
    assert "maxillary_sinus" not in ctx_none.masks and ctx_none.clinician_sinus_error is None
    ctx_unrun = edit_context_for_session(_Session(bundle, {CLINICIAN_SINUS_INPUT: lambda: None}), preview_only=False)
    assert "maxillary_sinus" not in ctx_unrun.masks and ctx_unrun.clinician_sinus_error is None
    # Preview contexts never read the provider.
    ctx_prev = edit_context_for_session(session, preview_only=True)
    assert calls == [1] and "maxillary_sinus" not in ctx_prev.masks


@pytest.mark.parametrize(
    "provider",
    [
        lambda: (_ for _ in ()).throw(RuntimeError("panel lỗi")),
        lambda: LabelMap(np.zeros((_N, _N, _N), dtype=bool), _AFF),
        lambda: NS(data=np.ones((2, 2), dtype=bool), affine=_AFF),
        lambda: "not-a-mask",
    ],
)
def test_clinician_sinus_provider_errors_fail_closed(provider: Any) -> None:
    bundle = _phantom_bundle(False)
    ctx = edit_context_for_session(_Session(bundle, {CLINICIAN_SINUS_INPUT: provider}), preview_only=False)
    assert ctx.clinician_sinus_error
    assert "maxillary_sinus" not in ctx.masks
    far = EditPose((0.0, 0.0, -15.0), (0.0, 0.0, 1.0), 4.0, 10.0)
    blocker = safety_report_blocker(evaluate_pose(ctx, far), ctx)
    assert blocker is not None and "xoang" in blocker


def test_sinus_step_accepted_labelmap_and_panel_provider() -> None:
    assert sinus_step.accepted_sinus_labelmap(None) is None
    seg = NS(air_mask=_SINUS, affine=_AFF)
    lm = sinus_step.accepted_sinus_labelmap(NS(segmentation=seg))
    assert isinstance(lm, LabelMap) and np.array_equal(lm.data, _SINUS)
    assert lm.data is not _SINUS
    with pytest.raises(Exception):
        sinus_step.accepted_sinus_labelmap(NS(segmentation=NS(air_mask=np.zeros((3, 3, 3), bool), affine=_AFF)))

    volume = object()
    seed = (1.0, 2.0, 3.0)
    panel = object.__new__(sinus_panel.SinusPanel)
    panel._disposed = False
    panel._get_volume = lambda: volume
    panel._points = {"seed": "SEED_NODE"}
    panel._accepted_sinus = (lm, seed, volume)
    current = {"seed": seed}
    orig = sinus_step.point_node_to_lps
    sinus_step.point_node_to_lps = lambda node: current["seed"] if node == "SEED_NODE" else None
    try:
        got = panel.clinician_sinus_mask()
        # Wave20 R2 (P2-2): defensive copy — equal content, never the cached object/arrays.
        assert got is not lm and isinstance(got, LabelMap)
        assert np.array_equal(got.data, lm.data) and np.array_equal(got.affine, lm.affine)
        assert not np.shares_memory(got.data, lm.data) and not np.shares_memory(got.affine, lm.affine)
        current["seed"] = (1.0, 2.0, 3.5)  # seed moved after segmentation -> fail closed (raise)
        with pytest.raises(Exception):
            panel.clinician_sinus_mask()
        current["seed"] = None
        with pytest.raises(Exception):
            panel.clinician_sinus_mask()
        current["seed"] = seed
        panel._get_volume = lambda: object()  # another case's volume -> no source
        assert panel.clinician_sinus_mask() is None
        panel._get_volume = lambda: volume
        panel._disposed = True
        assert panel.clinician_sinus_mask() is None
    finally:
        sinus_step.point_node_to_lps = orig


def test_register_sinus_step_registers_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_panel = NS(clinician_sinus_mask=lambda: None)
    monkeypatch.setattr(sinus_panel, "attach_sinus_panel", lambda *_a, **_k: fake_panel)
    session = NS(real_inputs={}, demo_bundle=None, current_step=3)
    assert sinus_panel.register_sinus_step(session, object()) is fake_panel
    assert session.real_inputs[CLINICIAN_SINUS_INPUT] is fake_panel.clinician_sinus_mask
    # A panel stub without the provider (legacy fakes) is tolerated and registers nothing.
    monkeypatch.setattr(sinus_panel, "attach_sinus_panel", lambda *_a, **_k: NS())
    session2 = NS(real_inputs={}, demo_bundle=None, current_step=3)
    sinus_panel.register_sinus_step(session2, object())
    assert CLINICIAN_SINUS_INPUT not in session2.real_inputs
    assert ie.CLINICIAN_SINUS_INPUT == "clinician_sinus"


# =============================================================================
# 4. Wave20 R2 (AUDIT_WAVE20_CLINICAL_P1): live sync, stale cache, defensive copy, errored metrics
# =============================================================================

from ImplantVNLib.logic.demo_case import MeshData  # noqa: E402
from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    build_editor_for_session,
    sync_clinician_sinus,
    sync_clinician_sinus_checked,
)
from ImplantVNLib.logic.real_sample import REAL_DATA_KIND, RealSampleBundle  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import STEPS  # noqa: E402

_DOCTOR = "BAC-SI-TAI-MAY"
# Apex z = 0 (platform z = -10): sinus floor > 5 mm away -> safe.
_POSE_SAFE = EditPose((0.0, 0.0, -10.0), (0.0, 0.0, 1.0), 4.0, 10.0)
_R2_VALS = dict(
    _VALS,
    **{
        "safety.min_implant_nerve_distance_mm": 2.0,
        "plan_tolerance.position_mm": 0.5,
        "plan_tolerance.angle_deg": 2.0,
        "registration.min_landmark_pairs": 4.0,
        "registration.max_tre_mm": 1.0,
        "registration.max_rms_mm": 0.5,
    },
)
_R2_APPROVED = ApprovedValues(values=_R2_VALS, provenance={k: dict(_PROV) for k in _R2_VALS})


class _SinusSource:
    """Stand-in for the Step 3 SinusPanel provider: None (not run) | LabelMap | raise (seed moved)."""

    def __init__(self) -> None:
        self.state: Any = None

    def __call__(self) -> Any:
        if isinstance(self.state, Exception):
            raise self.state
        return self.state


def _r2_bundle(tmp_path: Path, *, with_ai_sinus: bool = False) -> RealSampleBundle:
    masks: Dict[str, Any] = {"maxilla_skull": _BONE.copy(), "upper_teeth": _TEETH.copy()}
    if with_ai_sinus:
        masks["maxillary_sinus"] = _SINUS.copy()
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    return RealSampleBundle(
        case_key="real_upper",
        case_id="SYNTH-WAVE20-R2-UPPER",
        pathway="maxilla",
        data_kind=REAL_DATA_KIND,
        disclaimer_vi="NGHIÊN CỨU — CHƯA DUYỆT",
        volume_data=np.zeros((_N, _N, _N), np.float32),
        volume_affine_lps=_AFF.copy(),
        meshes=[MeshData(name="ios_maxilla", vertices_lps=v, faces=f)],
        meta={"spacing_mm": [1.0, 1.0, 1.0], "frame": "CBCT_LPS", "bl_dir_lps": [1.0, 0.0, 0.0]},
        locks={},
        masks=masks,
        out_dir=tmp_path,
        fdi_suggestion={"fdi": 16},
    )


def _r2_session(tmp_path: Path, pose: EditPose, *, with_ai_sinus: bool = False) -> Tuple[ShellSession, _SinusSource]:
    sess = ShellSession(pathway="maxilla", workflow_mode="audit")
    sess.load_real_bundle(_r2_bundle(tmp_path, with_ai_sinus=with_ai_sinus))
    sess.approved_values = lambda: _R2_APPROVED  # type: ignore[method-assign]
    sess.real_fdi_confirmed = sess.site_fdi = 16
    sess.real_seed = pose.to_plan()
    sess.real_missing = lambda _s: []  # type: ignore[method-assign]
    source = _SinusSource()
    sess.real_inputs[CLINICIAN_SINUS_INPUT] = source
    return sess, source


def _open_step7(sess: ShellSession) -> Any:
    sess.plan_edit = build_editor_for_session(sess, actor_provider=lambda: _DOCTOR)
    assert sess.plan_edit is not None and sess.plan_edit.preview_only is False
    return sess.plan_edit


def _blockers(sess: ShellSession) -> Dict[str, Any]:
    return {
        "plan_safety": sess.plan_safety_blocker(),
        **{f"step{i}": sess.approval_blocker(i) for i in (7, 8, 9)},
    }


def test_r2_p1_editor_opened_before_sinus_run_is_live_synced(tmp_path: Path) -> None:
    sess, source = _r2_session(tmp_path, _POSE_TOUCH)
    editor = _open_step7(sess)
    assert "maxillary_sinus" not in editor.ctx.masks
    # Before the Step 3 sinus run nothing is invented (real_upper has no AI sinus mask).
    assert all(v is None for v in _blockers(sess).values())
    v0 = editor.sinus_version
    # Clinician now runs Step 3 sinus segmentation revealing the colliding floor (eff -0.2 mm).
    source.state = LabelMap(_SINUS.copy(), _AFF)
    out = _blockers(sess)  # OLD BUG: all None on the stale editor ctx/report
    for key, val in out.items():
        assert val is not None and "xoang" in val, key
    assert editor.sinus_version == v0 + 1 and editor.report_is_current
    assert "maxillary_sinus" in editor.ctx.masks
    assert editor.last_report.metrics["clearance_sinus_effective_mm"] == pytest.approx(-0.2, abs=1e-9)
    # Re-syncing the same content does not bump the version (content comparison, fresh copies).
    assert sync_clinician_sinus_checked(sess) == (False, None)
    assert editor.sinus_version == v0 + 1


def test_r2_p1_seed_move_after_run_fails_closed_in_open_editor(tmp_path: Path) -> None:
    sess, source = _r2_session(tmp_path, _POSE_SAFE)
    source.state = LabelMap(_SINUS.copy(), _AFF)
    editor = _open_step7(sess)
    assert "maxillary_sinus" in editor.ctx.masks
    assert editor.last_report.metrics["clearance_sinus_effective_mm"] > 0.0
    assert all(v is None for v in _blockers(sess).values())
    # Clinician moves/removes the sinus seed after the run -> provider raises (SinusPanel behaviour).
    source.state = RuntimeError("seed moved")
    out = _blockers(sess)  # OLD BUG: plan_safety None from the cached safe report
    for key, val in out.items():
        assert val is not None and "xoang" in val, key
    assert editor.ctx.clinician_sinus_error is not None
    assert "maxillary_sinus" not in editor.ctx.masks  # no AI mask to fall back on
    # P3: errored source never leaves numeric sinus metrics in the editor report.
    assert editor.last_report.metrics.get("clearance_sinus_effective_mm") is None
    # Re-run (valid mask again) re-enables approval.
    source.state = LabelMap(_SINUS.copy(), _AFF)
    assert all(v is None for v in _blockers(sess).values())


def test_r2_p1_revert_restores_original_ai_mask_and_versions(tmp_path: Path) -> None:
    sess, source = _r2_session(tmp_path, _POSE_SAFE, with_ai_sinus=True)
    editor = _open_step7(sess)
    ai_mask = editor.ctx.masks["maxillary_sinus"]
    assert np.array_equal(ai_mask.data, _SINUS)
    bundle_masks = dict(sess.demo_bundle.masks)
    clin = np.zeros_like(_SINUS)
    clin[_SINUS] = True
    clin[:, :, :18] = False  # smaller clinician cavity
    source.state = LabelMap(clin, _AFF)
    assert sync_clinician_sinus(sess) is True
    assert np.array_equal(editor.ctx.masks["maxillary_sinus"].data, clin)
    source.state = None  # Step 3 result cleared -> back to the bundle AI mask (not dropped!)
    assert sync_clinician_sinus(sess) is True
    assert editor.ctx.masks["maxillary_sinus"] is ai_mask
    assert editor.ctx.clinician_sinus is None and editor.ctx.clinician_sinus_error is None
    assert sess.demo_bundle.masks.keys() == bundle_masks.keys()
    assert all(sess.demo_bundle.masks[k] is bundle_masks[k] for k in bundle_masks)


def test_r2_p1_report_stale_while_dragging_until_remeasured(tmp_path: Path) -> None:
    sess, source = _r2_session(tmp_path, _POSE_TOUCH)
    editor = _open_step7(sess)
    editor._dragging = True
    source.state = LabelMap(_SINUS.copy(), _AFF)
    sync_clinician_sinus(sess)
    assert editor.report_is_current is False
    assert editor.approval_blocker() is not None
    editor._dragging = False
    editor._refresh_report(editor.current_pose)
    assert editor.report_is_current and "xoang" in (editor.approval_blocker() or "")


def test_r2_p1_decision_guard_rebinds_sinus(tmp_path: Path) -> None:
    sess, source = _r2_session(tmp_path, _POSE_SAFE)
    source.state = LabelMap(_SINUS.copy(), _AFF)
    for spec in STEPS:
        sess.gate.approve_step(spec.index, _DOCTOR)
    guard = sess._decision_approval_guard(sess.decision_inputs(), (None, None))  # binds current sinus
    assert guard() is None
    # A new Step 3 sinus run with different content invalidates the bound Step 8 approval.
    moved = np.roll(_SINUS, 1, axis=0)
    source.state = LabelMap(moved, _AFF)
    msg = guard()
    assert msg is not None and "xoang" in msg
    # Seed moved (provider raises) -> fail closed as well.
    source.state = RuntimeError("seed moved")
    msg2 = guard()
    assert msg2 is not None and "xoang" in msg2
    # Explicit binding (bind_demo_decision_panel path) with the live source.
    source.state = LabelMap(_SINUS.copy(), _AFF)
    from ImplantVNLib.logic.implant_edit import clinician_canal_for, clinician_sinus_for

    guard2 = sess._decision_approval_guard(sess.decision_inputs(), clinician_canal_for(sess), clinician_sinus_for(sess))
    assert guard2() is None
    source.state = None
    assert "xoang" in (guard2() or "")


def test_r2_p1_require_export_and_evaluate_current_sync_editor(tmp_path: Path) -> None:
    from ImplantVNLib.logic import real_plan

    sess, source = _r2_session(tmp_path, _POSE_SAFE)
    source.state = LabelMap(_SINUS.copy(), _AFF)
    editor = _open_step7(sess)
    v0 = editor.sinus_version
    source.state = RuntimeError("seed moved")
    ctx, _pose, report = real_plan.evaluate_current(sess)
    assert editor.sinus_version == v0 + 1 and editor.ctx.clinician_sinus_error is not None
    assert ctx.clinician_sinus_error is not None
    assert report.metrics.get("clearance_sinus_effective_mm") is None
    with pytest.raises(Exception) as exc:
        real_plan._require_export(sess, _DOCTOR, "PDF")
    assert "xoang" in str(exc.value)


def _r2_panel(volume: Any, seed: Tuple[float, float, float], lm: LabelMap) -> Any:
    panel = object.__new__(sinus_panel.SinusPanel)
    panel._disposed = False
    panel._get_volume = lambda: volume
    panel._points = {"seed": "SEED_NODE"}
    panel._accepted_sinus = (lm, seed, volume)
    panel._sinus_stale = None
    panel._scene = None
    panel._preview = panel._lift_preview = panel._graft_preview = None
    panel.result = panel.graft_result = None
    panel._status = NS(setText=lambda _t: None)
    calls: List[int] = []
    panel._on_sinus_change = lambda: calls.append(1)
    return panel, calls


class _Vol:
    def __init__(self, scene: Any) -> None:
        self.scene = scene

    def GetScene(self) -> Any:
        return self.scene


def test_r2_p2_1_stale_cache_failed_rerun_volume_modified_detached(monkeypatch: pytest.MonkeyPatch) -> None:
    lm = LabelMap(_SINUS.copy(), _AFF)
    seed = (1.0, 2.0, 3.0)
    monkeypatch.setattr(sinus_step, "point_node_to_lps", lambda node: seed if node == "SEED_NODE" else None)
    scene = object()

    # (a) In-place volume modification (ImageData/Transform event) -> stale, fail closed.
    vol = _Vol(scene)
    panel, calls = _r2_panel(vol, seed, lm)
    panel._scene = scene
    assert isinstance(panel.clinician_sinus_mask(), LabelMap)
    panel._on_volume_modified()
    assert panel._accepted_sinus is None and calls  # editor notified
    with pytest.raises(Exception):
        panel.clinician_sinus_mask()

    # (b) Failed re-run after an accepted run -> stale, fail closed (no silent previous mask).
    panel, calls = _r2_panel(vol, seed, lm)
    panel._scene = scene
    panel._active = True
    panel.refresh = lambda: None
    panel._preset = NS()
    panel._roi = ()
    def _bad_number(_field: Any) -> float:
        raise ValueError("bad ROI")  # e.g. clinician edited the ROI/threshold fields to an invalid value

    for p in (panel,):
        p._number = _bad_number
        p._air = p._bone = p._budget = None
    panel.run()
    assert panel._accepted_sinus is None and calls
    with pytest.raises(Exception):
        panel.clinician_sinus_mask()
    # ... but a failed FIRST run (nothing accepted yet) does not invent a blocker.
    panel2, _c = _r2_panel(vol, seed, lm)
    panel2._accepted_sinus = None
    panel2._active = True
    panel2.refresh = lambda: None
    panel2._preset = NS()
    panel2._roi = ()
    panel2._number = _bad_number
    panel2._air = panel2._bone = panel2._budget = None
    panel2.run()
    assert panel2.clinician_sinus_mask() is None

    # (c) Detached volume node (GetScene() None or foreign scene) -> rejected (fail closed).
    detached = _Vol(None)
    panel, _calls = _r2_panel(detached, seed, lm)
    panel._scene = scene
    with pytest.raises(Exception):
        panel.clinician_sinus_mask()
    foreign = _Vol(object())
    panel, _calls = _r2_panel(foreign, seed, lm)
    panel._scene = scene
    with pytest.raises(Exception):
        panel.clinician_sinus_mask()

    # Volume change / scene close clears the stale sentinel (new case -> no source).
    panel, _calls = _r2_panel(vol, seed, lm)
    panel._scene = scene
    panel._on_volume_modified()
    panel._clear_sinus_cache()
    assert panel.clinician_sinus_mask() is None


def test_r2_p2_2_defensive_copy_mutation_does_not_corrupt_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    lm = LabelMap(_SINUS.copy(), _AFF)
    seed = (1.0, 2.0, 3.0)
    monkeypatch.setattr(sinus_step, "point_node_to_lps", lambda node: seed)
    panel, _calls = _r2_panel(object(), seed, lm)
    first = panel.clinician_sinus_mask()
    assert first is not lm and not np.shares_memory(first.data, lm.data)
    if first.data.flags.writeable:
        first.data[...] = False
    second = panel.clinician_sinus_mask()
    assert np.array_equal(second.data, _SINUS) and np.array_equal(second.affine, _AFF)


def test_r2_p3_errored_clinician_sinus_blanks_stale_ai_metrics() -> None:
    ctx = EditContext._from_real_bundle(_phantom_bundle(True), approved=_APPROVED)
    rep_ok = evaluate_pose(ctx, _POSE_SAFE)
    assert rep_ok.metrics["clearance_sinus_effective_mm"] is not None
    ctx.clinician_sinus_error = "hạt giống xoang đã đổi"
    rep = evaluate_pose(ctx, _POSE_SAFE)
    for key in ("clearance_sinus_mm", "clearance_sinus_effective_mm", "collision_sinus"):
        assert rep.metrics[key] is None, key
        assert rep.reasons[key] == "hạt giống xoang đã đổi"
    row = rep.row("clearance_sinus_effective_mm")
    assert row is not None and row.value is None and row.status != PASS
    blocker = safety_report_blocker(rep, ctx)
    assert blocker is not None and "xoang" in blocker


def test_r2_register_sinus_step_wires_live_sync_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    real_panel = object.__new__(sinus_panel.SinusPanel)
    real_panel._disposed = False
    real_panel._accepted_sinus = None
    real_panel._get_volume = lambda: None
    monkeypatch.setattr(sinus_panel, "attach_sinus_panel", lambda *_a, **_k: real_panel)
    synced: List[Any] = []
    monkeypatch.setattr(ie, "sync_clinician_sinus", lambda s: synced.append(s))
    session = NS(real_inputs={}, demo_bundle=None, current_step=3)
    sinus_panel.register_sinus_step(session, object())
    assert session.real_inputs[CLINICIAN_SINUS_INPUT] == real_panel.clinician_sinus_mask
    assert synced == [session]
    real_panel._notify_sinus_change()
    assert synced == [session, session]
