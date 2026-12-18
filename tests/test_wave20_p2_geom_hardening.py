"""#189 WAVE20-P2-GEOM-HARDENING regression tests (3 scoped P2 geometry fixes).

1. print_model: scale-aware flat-slab rejection identical across SE(3) 1000 mm poses.
2. irrigation/drill stack-up: boundary-tolerance parity + physical upper bound on
   ``sleeve_wall_remaining_mm`` (core module and Slicer step mirror).
3. provisional pick-up QC: eccentric cylinder base offset in the acrylic wall bound
   (core module and Slicer step recomputation, immune to monkeypatched validate()).
"""
from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = str(_ROOT / "slicer" / "ImplantVN")
if _SLICER_PKG not in sys.path:
    sys.path.insert(0, _SLICER_PKG)

from ivn import irrigation_drill_stackup_qc as irr_core
from ivn import print_model as pm
from ivn import provisional_pickup_qc as pp_core
from ivn.irrigation_drill_stackup_qc import (
    DrillStackupToleranceSpec,
    IrrigationDrillStackupError,
    IrrigationDrillStackupQC,
    IrrigationStackupThresholds,
    SleeveIrrigationVentSpec,
    evaluate_irrigation_drill_stackup_qc,
)
from ivn.provisional_pickup_qc import (
    ConversionProsthesisEnvelopeSpec,
    PickupCylinderSpec,
    ProvisionalPickupQC,
    ProvisionalPickupQCError,
    ProvisionalPickupThresholds,
    evaluate_provisional_pickup_qc,
)
from ImplantVNLib.logic import irrigation_drill_stackup_step as irr_step
from ImplantVNLib.logic.irrigation_drill_stackup_step import (
    IrrigationDrillStackupStepError,
    irrigation_drill_stackup_diagnostics,
)
from ImplantVNLib.logic.provisional_pickup_step import (
    ProvisionalPickupStepError,
    provisional_pickup_diagnostics,
)


def _random_se3(count: int, *, radius_mm: float = 1000.0, seed: int = 189) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        q, r_mat = np.linalg.qr(rng.normal(size=(3, 3)))
        signs = np.sign(np.diag(r_mat))
        signs[signs == 0.0] = 1.0
        q = q * signs[None, :]
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        t = rng.normal(size=3)
        out.append((q, t / np.linalg.norm(t) * radius_mm))
    return out


# --------------------------------------------------------------------------- #
# Fix 1: print_model flat-slab rejection is SE(3) equivariant
# --------------------------------------------------------------------------- #

def _flat_slab(n: int = 9, size: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-size / 2.0, size / 2.0, n)
    verts = np.array([[x, y, 0.0] for y in xs for x in xs])
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b, c = a + 1, a + n
            faces += [[a, b, c + 1], [a, c + 1, c]]
    return verts, np.array(faces)


def _hollow_error(v: np.ndarray, f: np.ndarray) -> str:
    with pytest.raises(pm.MeshError) as ei:
        pm.hollow_print_model(v, f, wall_mm=2.0, base_offset_mm=4.0)
    return str(ei.value)


def test_flat_slab_same_error_identity_and_se3_1000mm() -> None:
    v, f = _flat_slab()
    ref = _hollow_error(v, f)
    assert "Không đủ chỗ cho hai thành và khoang rỗng" in ref
    for r_mat, t_vec in _random_se3(8):
        assert _hollow_error(v @ r_mat.T + t_vec, f) == ref


# --------------------------------------------------------------------------- #
# Fix 2: irrigation / drill stack-up
# --------------------------------------------------------------------------- #

def _thresholds(**kw: float) -> IrrigationStackupThresholds:
    base = dict(
        min_vent_height_mm=2.0,
        min_vent_width_mm=2.0,
        min_vent_open_area_mm2=6.0,
        max_vent_axial_offset_from_crest_mm=2.5,
        min_sleeve_wall_around_vent_mm=1.0,
        min_worst_case_vital_clearance_mm=1.0,
        max_cumulative_axial_overshoot_mm=1.25,
        max_angular_play_deg=3.0,
        max_apical_lateral_play_mm=0.75,
    )
    base.update(kw)
    return IrrigationStackupThresholds(**base)


def _vent(**kw: object) -> SleeveIrrigationVentSpec:
    spec = SleeveIrrigationVentSpec(
        site_id="P2-46",
        sleeve_coronal_lps=(0.0, 0.0, 9.0),
        sleeve_apical_lps=(0.0, 0.0, 4.0),
        bone_crest_entry_lps=(0.0, 0.0, 0.0),
        sleeve_inner_radius_mm=2.0,
        sleeve_outer_radius_mm=3.0,
        has_irrigation_vent=True,
        vent_clear_radial_span_mm=4.0,
        vent_center_lps=(3.5, 0.0, 2.0),
        vent_width_mm=3.0,
        vent_height_mm=3.0,
        sleeve_wall_remaining_mm=1.5,
    )
    return dataclasses.replace(spec, **kw) if kw else spec


def _stack() -> DrillStackupToleranceSpec:
    return DrillStackupToleranceSpec(
        planned_osteotomy_depth_mm=10.0,
        drill_tip_bevel_mm=0.5,
        drill_stop_to_tip_mm=21.5,
        drill_key_height_mm=2.0,
        guide_seating_axial_tol_mm=0.25,
        sleeve_bonding_axial_tol_mm=0.15,
        key_and_stop_machining_tol_mm=0.10,
        sleeve_radial_play_mm=0.05,
        guided_sleeve_height_mm=5.0,
        planned_apical_vital_clearance_mm=2.5,
    )


def test_irrigation_step_boundary_tol_is_identical_to_core() -> None:
    for x in (0.0, 0.5, 1.0, 1.25, 7.0, 1000.0, 1.0e6):
        assert irr_step._boundary_tol(x) == irr_core._boundary_tol(x)


@pytest.mark.parametrize(
    "field, delta_sign",
    [
        ("min_sleeve_wall_around_vent_mm", +1.0),
        ("min_worst_case_vital_clearance_mm", +1.0),
        ("max_cumulative_axial_overshoot_mm", -1.0),
    ],
)
def test_irrigation_roundoff_at_boundary_passes_but_real_violation_fails(field: str, delta_sign: float) -> None:
    vent, stack = _vent(), _stack()
    ref = evaluate_irrigation_drill_stackup_qc(vent, stack, thresholds=_thresholds(), case_id="REF")
    assert ref.status == "PASS"
    measured = {
        "min_sleeve_wall_around_vent_mm": vent.sleeve_wall_remaining_mm,
        "min_worst_case_vital_clearance_mm": ref.worst_case_vital_clearance_mm,
        "max_cumulative_axial_overshoot_mm": ref.cumulative_axial_overshoot_linear_mm,
    }[field]
    # 5e-13 mm beyond the measured value is float roundoff (tol is 1e-12): must PASS.
    near = evaluate_irrigation_drill_stackup_qc(
        vent, stack, thresholds=_thresholds(**{field: measured + delta_sign * 5.0e-13}), case_id="NEAR"
    )
    assert near.status == "PASS", near.failure_reasons
    diag = irrigation_drill_stackup_diagnostics(near)  # Slicer mirror agrees
    assert diag["all_failure_reasons"] == []
    # A real 1e-6 mm violation still fails closed, in both core and step.
    far = evaluate_irrigation_drill_stackup_qc(
        vent, stack, thresholds=_thresholds(**{field: measured + delta_sign * 1.0e-6}), case_id="FAR"
    )
    assert far.status == "FAIL"
    assert len(far.failure_reasons) == 1
    assert irrigation_drill_stackup_diagnostics(far)["all_failure_reasons"] == list(far.failure_reasons)


def test_irrigation_boundary_tol_se3_1000mm_immune() -> None:
    vent, stack = _vent(), _stack()
    ref = evaluate_irrigation_drill_stackup_qc(vent, stack, thresholds=_thresholds(), case_id="REF")
    exact = _thresholds(
        min_worst_case_vital_clearance_mm=ref.worst_case_vital_clearance_mm,
        max_cumulative_axial_overshoot_mm=ref.cumulative_axial_overshoot_linear_mm,
        min_sleeve_wall_around_vent_mm=vent.sleeve_wall_remaining_mm,
    )
    for r_mat, t_vec in _random_se3(8):
        def _mv(p):
            a = r_mat @ np.asarray(p, dtype=float) + t_vec
            return (float(a[0]), float(a[1]), float(a[2]))

        moved = dataclasses.replace(
            vent,
            sleeve_coronal_lps=_mv(vent.sleeve_coronal_lps),
            sleeve_apical_lps=_mv(vent.sleeve_apical_lps),
            bone_crest_entry_lps=_mv(vent.bone_crest_entry_lps),
            vent_center_lps=_mv(vent.vent_center_lps),
        )
        got = evaluate_irrigation_drill_stackup_qc(moved, stack, thresholds=exact, case_id="MOV")
        assert got.status == "PASS", got.failure_reasons
        assert irrigation_drill_stackup_diagnostics(got)["all_failure_reasons"] == []


def test_irrigation_wall_remaining_physical_upper_bound_fail_closed() -> None:
    vent = _vent()
    # Legitimate collar ligament modelled by the existing specs (1.5 > outer-inner == 1.0, <= sleeve length 5) stays valid.
    assert evaluate_irrigation_drill_stackup_qc(vent, _stack(), thresholds=_thresholds(), case_id="OK").status == "PASS"
    # Exactly at the bound (sleeve length 5.0) is still allowed.
    at_bound = _vent(sleeve_wall_remaining_mm=5.0)
    assert at_bound.sleeve_wall_remaining_mm == 5.0
    # Impossible claim: more remaining wall than the sleeve body itself.
    with pytest.raises(IrrigationDrillStackupError):
        _vent(sleeve_wall_remaining_mm=5.0 + 1.0e-6)
    with pytest.raises(IrrigationDrillStackupError):
        _vent(sleeve_wall_remaining_mm=50.0)


def test_irrigation_wall_remaining_forgery_rejected_by_step_even_with_validate_patched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vent = _vent()
    qc = evaluate_irrigation_drill_stackup_qc(vent, _stack(), thresholds=_thresholds(), case_id="FORGE")
    assert qc.status == "PASS"
    object.__setattr__(qc.vent_spec, "sleeve_wall_remaining_mm", 50.0)
    monkeypatch.setattr(SleeveIrrigationVentSpec, "validate", lambda self: None)
    monkeypatch.setattr(IrrigationDrillStackupQC, "validate", lambda self: None)
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics(qc)
    # Core engine itself also refuses to compute from the impossible claim.
    with pytest.raises(IrrigationDrillStackupError):
        irr_core._compute_irrigation_drill_stackup(qc.vent_spec, _stack(), _thresholds())


# --------------------------------------------------------------------------- #
# Fix 3: eccentric pick-up cylinder base offset in acrylic wall lower bound
# --------------------------------------------------------------------------- #

def _pp_thresholds() -> ProvisionalPickupThresholds:
    return ProvisionalPickupThresholds(
        min_trimmed_retention_height_mm=4.0,
        min_retention_grooves=2,
        min_opposing_occlusal_clearance_mm=2.0,
        min_surrounding_acrylic_wall_mm=1.5,
        min_inter_cylinder_clearance_mm=2.0,
        max_labial_flare_component_cos=0.35,
    )


def _pp_envelope() -> ConversionProsthesisEnvelopeSpec:
    return ConversionProsthesisEnvelopeSpec(
        opposing_plane_point_lps=(0.0, 0.0, 9.0),
        occlusal_up_normal_lps=(0.0, 0.0, 1.0),
        provisional_buccolingual_half_width_mm=4.5,
        labial_emergence_margin_deg=15.0,
    )


def _pp_cyl(**kw: object) -> PickupCylinderSpec:
    spec = PickupCylinderSpec(
        site_id="MUA-35",
        base_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        outer_radius_mm=1.8,
        trimmed_height_mm=5.5,
        retention_groove_count=3,
        labial_dir_lps=(0.0, -1.0, 0.0),
    )
    return dataclasses.replace(spec, **kw) if kw else spec


def _pp_eval(cyl: PickupCylinderSpec, env: ConversionProsthesisEnvelopeSpec = None, case_id: str = "PKP-189"):
    return evaluate_provisional_pickup_qc(
        (cyl,), envelope=env or _pp_envelope(), thresholds=_pp_thresholds(), case_id=case_id
    )


def test_pickup_offset_default_zero_is_backwards_compatible() -> None:
    cyl = _pp_cyl()
    assert cyl.base_buccolingual_offset_mm == 0.0
    qc = _pp_eval(cyl)
    assert qc.status == "PASS"
    assert abs(qc.min_acrylic_wall_mm - (4.5 - 1.8)) < 1.0e-12  # vertical axis: no coronal projection


def test_pickup_eccentric_offset_lowers_wall_and_flips_to_fail() -> None:
    wall0 = _pp_eval(_pp_cyl()).min_acrylic_wall_mm  # 2.7
    ok = _pp_eval(_pp_cyl(base_buccolingual_offset_mm=1.0))
    assert ok.status == "PASS"
    assert abs(ok.min_acrylic_wall_mm - (wall0 - 1.0)) < 1.0e-12
    bad = _pp_eval(_pp_cyl(base_buccolingual_offset_mm=1.3))  # wall 1.4 < 1.5
    assert bad.status == "FAIL"
    assert "PROVISIONAL_ACRYLIC_WALL_TOO_THIN" in bad.failure_reasons
    diag = provisional_pickup_diagnostics(bad)  # Slicer mirror recomputes the same FAIL
    assert "PROVISIONAL_ACRYLIC_WALL_TOO_THIN" in diag["cases"][0]["failure_reasons"]
    assert abs(diag["cases"][0]["min_acrylic_wall_mm"] - bad.min_acrylic_wall_mm) < 1.0e-12


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), 2.0e6])
def test_pickup_offset_rejects_invalid_values(bad: float) -> None:
    with pytest.raises(ProvisionalPickupQCError):
        _pp_cyl(base_buccolingual_offset_mm=bad)


def test_pickup_offset_se3_1000mm_invariance() -> None:
    cyl = _pp_cyl(
        axis_apical_to_coronal_lps=(math.sin(0.2), 0.0, math.cos(0.2)),
        base_buccolingual_offset_mm=0.8,
    )
    ref = _pp_eval(cyl)
    for r_mat, t_vec in _random_se3(8):
        def _rp(p):
            a = r_mat @ np.asarray(p, dtype=float) + t_vec
            return (float(a[0]), float(a[1]), float(a[2]))

        def _rv(d):
            a = r_mat @ np.asarray(d, dtype=float)
            return (float(a[0]), float(a[1]), float(a[2]))

        env = _pp_envelope()
        env_m = dataclasses.replace(
            env,
            opposing_plane_point_lps=_rp(env.opposing_plane_point_lps),
            occlusal_up_normal_lps=_rv(env.occlusal_up_normal_lps),
        )
        cyl_m = dataclasses.replace(
            cyl,
            base_center_lps=_rp(cyl.base_center_lps),
            axis_apical_to_coronal_lps=_rv(cyl.axis_apical_to_coronal_lps),
            labial_dir_lps=_rv(cyl.labial_dir_lps),
        )
        got = _pp_eval(cyl_m, env_m)
        assert got.status == ref.status
        assert abs(got.min_acrylic_wall_mm - ref.min_acrylic_wall_mm) < 1.0e-12
        diag = provisional_pickup_diagnostics(got)
        assert abs(diag["cases"][0]["min_acrylic_wall_mm"] - ref.min_acrylic_wall_mm) < 1.0e-12


def test_pickup_offset_forgery_rejected_by_step_even_with_validate_patched(monkeypatch: pytest.MonkeyPatch) -> None:
    cyl = _pp_cyl()
    qc = _pp_eval(cyl)
    assert qc.status == "PASS"
    # Forge: PASS verdict / wall stored for offset 0, but the cylinder claims a 1.3 mm eccentric base.
    object.__setattr__(qc.cylinders[0], "base_buccolingual_offset_mm", 1.3)
    monkeypatch.setattr(ProvisionalPickupQC, "validate", lambda self: None)
    monkeypatch.setattr(PickupCylinderSpec, "validate", lambda self: None)
    with pytest.raises(ProvisionalPickupStepError):
        provisional_pickup_diagnostics(qc)
    # Same for a forged negative / non-finite offset.
    for bad in (-0.5, float("nan")):
        object.__setattr__(qc.cylinders[0], "base_buccolingual_offset_mm", bad)
        with pytest.raises(ProvisionalPickupStepError):
            provisional_pickup_diagnostics(qc)
