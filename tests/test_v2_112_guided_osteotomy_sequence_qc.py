"""V2-112 exhaustive analytical, ULP-boundary, and adversarial test suite.

Covers ``ivn.drill_sequence_qc`` and
``slicer.ImplantVN.ImplantVNLib.logic.drill_sequence_qc_step``:
- Worktree hygiene, Python 3.9 AST cleanliness, zero duplicated PHI/F06 regexes,
  and zero hardcoded clinical thresholds.
- Exact analytical step-up jumps, ``d_i^2 - d_{i-1}^2`` increments, cross-sectional area
  removal ratios, stepped-cavity incremental & cumulative removed volumes, kinematic
  step-energy indices, countersink exceptions, and radial sleeve clearances.
- All 10 closed failure reason codes individually and in combined canonical order.
- Exact 1-ULP & IEEE-754 decimal-boundary proofs (``3.1 - 2.8 == 0.3``,
  ``0.5 * (2.3 - 2.0) == 0.15``, ``4.2 - 0.3 == 3.9``, ``10.1 + 0.2 == 10.3``).
- Adversarial types (``bool``, ``np.bool_``, ``NaN``, ``Inf``, ``1e200``, ``10**400``,
  ``EvilFloat``, ``EvilInt``, ``EvilStr``, non-list/tuple containers).
- Zero-echo PHI / DICOM PS3.15 / Vietnamese PII / F06 / homoglyph rejection across
  ``site_id``, ``drill_id``, and ``case_tag`` + clean Vietnamese allowlist.
- Forged PASS/FAIL, subclass/``@property``/``__dict__`` shadowing, monkeypatch-proofing,
  ``allow_nan=False`` JSON compliance, and strict ``ReviewGraph`` immutability.
"""
from __future__ import annotations

import ast
from collections import UserList, deque
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

import ivn.drill_sequence_qc as dsq_mod
import ivn.phi_f06_guard as guard_mod
from ivn.drill_sequence_qc import (
    DrillSequenceQCError,
    OSTEOTOMY_SEQUENCE_ALLOWED_FAILURE_REASONS,
    OSTEOTOMY_SEQUENCE_FAILURE_REASONS,
    OsteotomyDrillStep,
    OsteotomySequenceQC,
    OsteotomySequenceThresholds,
    evaluate_guided_osteotomy_sequence_qc,
)
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_nested_payload
from ivn.review import Artifact, ReviewGraph

_STEP_PATH = (
    Path(__file__).resolve().parents[1]
    / "slicer"
    / "ImplantVN"
    / "ImplantVNLib"
    / "logic"
    / "drill_sequence_qc_step.py"
)
_HAS_PYDICOM = importlib.util.find_spec("pydicom") is not None
if _HAS_PYDICOM:
    from slicer.ImplantVN.ImplantVNLib.logic.drill_sequence_qc_step import (
        DrillSequenceQCStepError,
        guided_osteotomy_sequence_diagnostics,
    )
else:
    # Minimal stdlib/pytest environment without pydicom: logic/__init__.py eagerly imports layers->dicom_io.
    _spec = importlib.util.spec_from_file_location("drill_sequence_qc_step", _STEP_PATH)
    assert _spec is not None and _spec.loader is not None
    _step_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_step_mod)
    DrillSequenceQCStepError = _step_mod.DrillSequenceQCStepError
    guided_osteotomy_sequence_diagnostics = _step_mod.guided_osteotomy_sequence_diagnostics


class _EvilStr(str):
    def __str__(self) -> str:
        return "PatientName=NguyenVanA"

    def __repr__(self) -> str:
        return "'PatientName=NguyenVanA'"


class _EvilFloat(float):
    pass


class _EvilInt(int):
    pass


class _EvilList(list):
    pass


class _EvilTuple(tuple):
    pass


def _default_thresholds(**overrides: Any) -> OsteotomySequenceThresholds:
    params: Dict[str, Any] = {
        "max_diameter_step_jump_mm": 0.8,
        "min_final_underprep_mm": 0.5,
        "max_final_overprep_mm": 0.2,
        "min_sleeve_radial_clearance_mm": 0.05,
        "max_sleeve_radial_play_mm": 0.25,
        "min_irrigation_clearance_mm": 0.10,
        "max_rpm": 1200.0,
        "require_irrigation": True,
    }
    params.update(overrides)
    return OsteotomySequenceThresholds(**params)


def _make_step(
    step_index: int = 1,
    drill_id: str = "DR-20",
    diameter_mm: float = 2.0,
    target_depth_mm: float = 10.0,
    sleeve_inner_diameter_mm: float = 2.2,
    rpm: float = 800.0,
    has_internal_or_external_irrigation: bool = True,
    irrigation_clearance_radial_mm: float = 0.15,
    is_countersink: bool = False,
) -> OsteotomyDrillStep:
    return OsteotomyDrillStep(
        step_index=step_index,
        drill_id=drill_id,
        diameter_mm=diameter_mm,
        target_depth_mm=target_depth_mm,
        sleeve_inner_diameter_mm=sleeve_inner_diameter_mm,
        rpm=rpm,
        has_internal_or_external_irrigation=has_internal_or_external_irrigation,
        irrigation_clearance_radial_mm=irrigation_clearance_radial_mm,
        is_countersink=is_countersink,
    )


def _valid_4_step_sequence() -> Tuple[OsteotomyDrillStep, ...]:
    return (
        _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
        _make_step(2, "TWIST-28", 2.8, 10.0, 3.0, 800.0, True, 0.15),
        _make_step(3, "TWIST-35", 3.5, 10.0, 3.7, 600.0, True, 0.12),
        _make_step(4, "FINAL-38", 3.8, 10.0, 4.0, 500.0, True, 0.12),
    )


def _assert_zero_echo(exc_msg: str, payload: str, secret_tokens: Tuple[str, ...] = ()) -> None:
    assert payload not in exc_msg
    for tok in secret_tokens:
        assert tok not in exc_msg
    chunks = [
        ch
        for ch in (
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
        if len(ch) >= 4 and ch.lower() not in {"site", "step", "drill", "case", "field", "code"}
    ]
    for ch in chunks:
        assert ch not in exc_msg


# =============================================================================
# 1. Hygiene, API surface, Python 3.9 AST, zero duplicated regexes & zero defaults
# =============================================================================


def test_01_worktree_hygiene_ast39_and_zero_duplicated_regexes() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert Path(dsq_mod.__file__).resolve().is_relative_to(repo_root)
    assert Path(guard_mod.__file__).resolve().is_relative_to(repo_root)

    # Exact closed 10-code failure enum required by spec.
    assert OSTEOTOMY_SEQUENCE_FAILURE_REASONS == (
        "EMPTY_SEQUENCE",
        "NON_MONOTONIC_DIAMETER",
        "DIAMETER_STEP_JUMP_EXCEEDED",
        "FINAL_DIAMETER_OUT_OF_RANGE",
        "TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET",
        "SLEEVE_INTERFERENCE",
        "SLEEVE_EXCESSIVE_PLAY",
        "IRRIGATION_MISSING_OR_BLOCKED",
        "RPM_EXCEEDED",
        "DUPLICATE_STEP_INDEX",
    )
    assert OSTEOTOMY_SEQUENCE_ALLOWED_FAILURE_REASONS == frozenset(OSTEOTOMY_SEQUENCE_FAILURE_REASONS)

    files = [
        repo_root / "ivn" / "drill_sequence_qc.py",
        repo_root / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "drill_sequence_qc_step.py",
        Path(__file__).resolve(),
    ]
    for fpath in files:
        src = fpath.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fpath), feature_version=(3, 9))
        assert tree is not None

    # Both production modules must NOT import re or duplicate PHI/F06 regexes.
    for prod_path in files[:2]:
        tree = ast.parse(prod_path.read_text(encoding="utf-8"), feature_version=(3, 9))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        assert "re" not in imported
        assert "ivn.phi_f06_guard" in imported

    # Verify Slicer alias import path resolves cleanly when both pydicom & ImplantVNLib are on sys.path.
    if _HAS_PYDICOM and importlib.util.find_spec("ImplantVNLib") is not None:
        from ImplantVNLib.logic.drill_sequence_qc_step import (  # type: ignore[import-not-found]
            guided_osteotomy_sequence_diagnostics as slicer_alias_fn,
        )

        assert callable(slicer_alias_fn)


def test_02_zero_hardcoded_clinical_thresholds_required_arguments() -> None:
    with pytest.raises(TypeError):
        OsteotomySequenceThresholds()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        OsteotomySequenceThresholds(max_diameter_step_jump_mm=0.8)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        evaluate_guided_osteotomy_sequence_qc(_valid_4_step_sequence())  # type: ignore[call-arg]


# =============================================================================
# 2. Exact analytical derivations (jumps, area ratios, volumes, step energy)
# =============================================================================


def test_03_analytical_4_step_progression_exact_metrics() -> None:
    steps = _valid_4_step_sequence()
    thresholds = _default_thresholds()
    qc = evaluate_guided_osteotomy_sequence_qc(
        steps,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=thresholds,
        site_id="IMP-46",
    )
    qc.validate()

    assert qc.passed is True
    assert qc.status == "PASS"
    assert qc.failure_reasons == ()
    assert qc.n_steps == 4
    assert qc.site_id == "IMP-46"
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.phi_free is True

    # Exact consecutive jumps: 2.8-2.0=0.8, 3.5-2.8=0.7, 3.8-3.5=0.3
    assert qc.step_diameter_jumps_mm == (0.8, 0.7, 0.3)
    assert qc.max_diameter_step_jump_mm_measured == 0.8

    # Exact d_i^2 - d_{i-1}^2: 7.84-4.0=3.84, 12.25-7.84=4.41, 14.44-12.25=2.19
    assert qc.step_diameter_sq_increments_mm2 == (3.84, 4.41, 2.19)
    expected_ratios = (3.84 / 7.84, 4.41 / 12.25, 2.19 / 14.44)
    for act, exp in zip(qc.step_area_removal_ratios, expected_ratios):
        assert math.isclose(act, exp, rel_tol=1e-15, abs_tol=1e-15)
    assert math.isclose(qc.max_area_removal_ratio_measured or 0.0, 3.84 / 7.84, rel_tol=1e-15)

    # Exact annular areas & telescoping sum == (pi/4) * 3.8^2
    exp_ann = (
        (math.pi / 4.0) * 4.0,
        (math.pi / 4.0) * 3.84,
        (math.pi / 4.0) * 4.41,
        (math.pi / 4.0) * 2.19,
    )
    for act, exp in zip(qc.step_annular_areas_mm2, exp_ann):
        assert math.isclose(act, exp, rel_tol=1e-14, abs_tol=1e-14)
    assert math.isclose(sum(qc.step_annular_areas_mm2), (math.pi / 4.0) * (3.8 ** 2), rel_tol=1e-14)

    # Exact incremental & cumulative volumes (all depth = 10.0 mm)
    exp_vols = tuple(a * 10.0 for a in exp_ann)
    for act, exp in zip(qc.step_removed_volumes_mm3, exp_vols):
        assert math.isclose(act, exp, rel_tol=1e-14, abs_tol=1e-14)
    assert math.isclose(
        qc.cumulative_removed_volume_mm3,
        (math.pi / 4.0) * (3.8 ** 2) * 10.0,
        rel_tol=1e-14,
    )

    # Exact kinematic step energy indices (vol_i * rpm_i)
    rpms = (800.0, 800.0, 600.0, 500.0)
    exp_en = tuple(v * r for v, r in zip(exp_vols, rpms))
    for act, exp in zip(qc.step_energy_indices_mm3_rpm, exp_en):
        assert math.isclose(act, exp, rel_tol=1e-13, abs_tol=1e-13)
    assert math.isclose(qc.cumulative_step_energy_index_mm3_rpm, sum(exp_en), rel_tol=1e-13)

    # Exact radial sleeve clearances: 0.5 * (sleeve_id - d) == 0.10 for all 4 steps
    assert qc.sleeve_radial_clearances_mm == (0.1, 0.1, 0.1, 0.1)
    assert qc.min_sleeve_radial_clearance_mm_measured == 0.1
    assert qc.max_sleeve_radial_clearance_mm_measured == 0.1
    assert qc.final_diameter_mm == 3.8
    assert qc.min_allowed_final_diameter_mm == 3.5
    assert qc.max_allowed_final_diameter_mm == 4.2
    assert qc.max_target_depth_mm_measured == 10.0
    assert qc.max_allowed_depth_mm == 10.5
    assert qc.min_irrigation_clearance_mm_measured == 0.12
    assert qc.all_steps_irrigated is True
    assert qc.max_rpm_measured == 800.0


def test_04_single_step_and_variable_depth_stepped_cavity_volume() -> None:
    # Single step sequence (accepts int numeric inputs too, normalized to float)
    s1 = OsteotomyDrillStep(1, "SINGLE-36", 3.6, 10, 3.8, 800, True, 0.15)
    assert type(s1.target_depth_mm) is float
    assert type(s1.rpm) is float
    qc1 = evaluate_guided_osteotomy_sequence_qc(
        [s1],
        planned_implant_diameter_mm=4,
        planned_implant_length_mm=10,
        max_apical_overdrill_allowance_mm=0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=0.0),
    )
    assert qc1.passed is True
    assert qc1.step_diameter_jumps_mm == ()
    assert qc1.step_area_removal_ratios == ()
    assert qc1.max_diameter_step_jump_mm_measured == 0.0
    assert qc1.max_area_removal_ratio_measured == 0.0
    assert math.isclose(qc1.cumulative_removed_volume_mm3, (math.pi / 4.0) * (3.6 ** 2) * 10.0, rel_tol=1e-14)

    # Variable-depth stepped osteotomy: same-diameter deeper drill + wider full-depth drill
    steps_var = (
        _make_step(1, "PILOT-20", 2.0, 6.0, 2.2, 800.0, True, 0.15),
        _make_step(2, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
        _make_step(3, "TWIST-30", 3.0, 10.0, 3.2, 700.0, True, 0.15),
        _make_step(4, "FINAL-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
    )
    qc_var = evaluate_guided_osteotomy_sequence_qc(
        steps_var,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=1.0),
    )
    assert qc_var.passed is True
    assert qc_var.step_diameter_jumps_mm == (0.0, 1.0, 0.6)
    assert math.isclose(qc_var.step_removed_volumes_mm3[0], (math.pi / 4.0) * 4.0 * 6.0, rel_tol=1e-14)
    assert math.isclose(qc_var.step_removed_volumes_mm3[1], (math.pi / 4.0) * 4.0 * 4.0, rel_tol=1e-14)
    assert math.isclose(qc_var.step_removed_volumes_mm3[2], (math.pi / 4.0) * 5.0 * 10.0, rel_tol=1e-14)
    assert math.isclose(qc_var.step_removed_volumes_mm3[3], (math.pi / 4.0) * (12.96 - 9.0) * 10.0, rel_tol=1e-14)
    assert math.isclose(
        qc_var.cumulative_removed_volume_mm3,
        (math.pi / 4.0) * (3.6 ** 2) * 10.0,
        rel_tol=1e-14,
    )


def test_05_explicit_countersink_exception_and_anti_bypass() -> None:
    # 1) Mid-sequence shallow countersink (3.8mm to 3.0mm) followed by 3.5mm full-depth final drill -> PASS
    steps_cs_mid = (
        _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
        _make_step(2, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
        _make_step(3, "CSK-38", 3.8, 3.0, 4.0, 500.0, True, 0.15, is_countersink=True),
        _make_step(4, "FINAL-35", 3.5, 10.0, 3.7, 500.0, True, 0.15),
    )
    qc_mid = evaluate_guided_osteotomy_sequence_qc(
        steps_cs_mid,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=1.0),
    )
    assert qc_mid.passed is True
    assert qc_mid.monotonic_diameter_passed is True
    assert qc_mid.diameter_step_jump_passed is True
    assert qc_mid.final_diameter_mm == 3.5
    assert all(a >= 0.0 for a in qc_mid.step_annular_areas_mm2)
    # Exact stepped cavity volume: 3.8mm across [0,3] + 3.5mm across [3,10]
    exp_vol = (math.pi / 4.0) * ((3.8 ** 2) * 3.0 + (3.5 ** 2) * 7.0)
    assert math.isclose(qc_mid.cumulative_removed_volume_mm3, exp_vol, rel_tol=1e-14)

    # 2) Valid terminal coronal countersink after full-depth body drills -> PASS
    steps_cs_term = (
        _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
        _make_step(2, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
        _make_step(3, "FINAL-35", 3.5, 10.0, 3.7, 600.0, True, 0.15),
        _make_step(4, "CSK-42", 4.2, 2.5, 4.4, 500.0, True, 0.15, is_countersink=True),
    )
    qc_term = evaluate_guided_osteotomy_sequence_qc(
        steps_cs_term,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=0.8),
    )
    assert qc_term.passed is True
    assert qc_term.final_diameter_mm == 3.5
    assert all(a >= 0.0 for a in qc_term.step_annular_areas_mm2)

    # 2b) Opening countersink before any non-countersink pilot drill -> FAIL (strictly coronal rule)
    steps_cs_open = (
        _make_step(1, "CSK-36", 3.6, 2.5, 3.8, 500.0, True, 0.15, is_countersink=True),
        _make_step(2, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
        _make_step(3, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
        _make_step(4, "FINAL-35", 3.5, 10.0, 3.7, 500.0, True, 0.15),
    )
    qc_open = evaluate_guided_osteotomy_sequence_qc(
        steps_cs_open,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=0.8),
    )
    assert qc_open.passed is False
    assert qc_open.failure_reasons == ("NON_MONOTONIC_DIAMETER",)

    # 3) Anti-bypass: cannot hide a non-countersink diameter jump > max_jump behind a shallow countersink!
    steps_bypass_jump = (
        _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
        _make_step(2, "CSK-30", 3.0, 2.0, 3.2, 600.0, True, 0.15, is_countersink=True),
        _make_step(3, "FINAL-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
    )
    qc_bj = evaluate_guided_osteotomy_sequence_qc(
        steps_bypass_jump,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=1.0),
    )
    assert qc_bj.passed is False
    assert qc_bj.failure_reasons == ("DIAMETER_STEP_JUMP_EXCEEDED",)

    # 4) Anti-bypass: cannot hide a non-countersink diameter drop behind a countersink!
    steps_bypass_drop = (
        _make_step(1, "TWIST-32", 3.2, 10.0, 3.4, 700.0, True, 0.15),
        _make_step(2, "CSK-40", 4.0, 2.0, 4.2, 500.0, True, 0.15, is_countersink=True),
        _make_step(3, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
        _make_step(4, "FINAL-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
    )
    qc_bd = evaluate_guided_osteotomy_sequence_qc(
        steps_bypass_drop,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=1.0),
    )
    assert qc_bd.passed is False
    assert "NON_MONOTONIC_DIAMETER" in qc_bd.failure_reasons

    # 5) Consecutive countersinks without any non-countersink body drill fail closed.
    steps_two_cs = (
        _make_step(1, "CSK-40", 4.0, 2.5, 4.2, 500.0, True, 0.15, is_countersink=True),
        _make_step(2, "CSK-36", 3.6, 2.5, 3.8, 500.0, True, 0.15, is_countersink=True),
    )
    qc_2cs = evaluate_guided_osteotomy_sequence_qc(
        steps_two_cs,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=1.0),
    )
    assert qc_2cs.final_diameter_mm is None
    assert qc_2cs.failure_reasons == ("NON_MONOTONIC_DIAMETER", "FINAL_DIAMETER_OUT_OF_RANGE")


# =============================================================================
# 3. All 10 closed failure reason codes + multi-failure canonical ordering
# =============================================================================


@pytest.mark.parametrize("empty_container", [[], ()])
def test_06_empty_sequence_fail_closed(empty_container: Any) -> None:
    qc = evaluate_guided_osteotomy_sequence_qc(
        empty_container,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
    )
    qc.validate()
    assert qc.passed is False
    assert qc.status == "FAIL"
    assert qc.n_steps == 0
    assert qc.failure_reasons == ("EMPTY_SEQUENCE",)
    assert qc.final_diameter_mm is None
    assert qc.max_diameter_step_jump_mm_measured is None
    assert qc.max_area_removal_ratio_measured is None
    assert qc.max_target_depth_mm_measured is None
    assert qc.min_sleeve_radial_clearance_mm_measured is None
    assert qc.max_sleeve_radial_clearance_mm_measured is None
    assert qc.min_irrigation_clearance_mm_measured is None
    assert qc.max_rpm_measured is None
    assert qc.all_steps_irrigated is False
    assert qc.cumulative_removed_volume_mm3 == 0.0
    assert qc.cumulative_step_energy_index_mm3_rpm == 0.0
    assert qc.monotonic_diameter_passed is False
    assert qc.final_diameter_passed is False


def test_07_individual_failure_codes_and_require_irrigation_toggle() -> None:
    base_t = _default_thresholds()

    # NON_MONOTONIC_DIAMETER
    qc_mono = evaluate_guided_osteotomy_sequence_qc(
        [
            _make_step(1, "DR-38", 3.8, 10.0, 4.0, 600.0, True, 0.15),
            _make_step(2, "DR-35", 3.5, 10.0, 3.7, 600.0, True, 0.15),
        ],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=base_t,
    )
    assert qc_mono.failure_reasons == ("NON_MONOTONIC_DIAMETER",)
    assert qc_mono.step_removed_volumes_mm3[1] == 0.0
    assert qc_mono.step_energy_indices_mm3_rpm[1] == 0.0

    # DIAMETER_STEP_JUMP_EXCEEDED
    qc_jump = evaluate_guided_osteotomy_sequence_qc(
        [
            _make_step(1, "DR-20", 2.0, 10.0, 2.2, 600.0, True, 0.15),
            _make_step(2, "DR-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
        ],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=base_t,
    )
    assert qc_jump.failure_reasons == ("DIAMETER_STEP_JUMP_EXCEEDED",)

    # FINAL_DIAMETER_OUT_OF_RANGE (underprep exceeded & overprep exceeded)
    qc_under = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-34", 3.4, 10.0, 3.6, 600.0, True, 0.15)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=base_t,
    )
    assert qc_under.failure_reasons == ("FINAL_DIAMETER_OUT_OF_RANGE",)

    qc_over = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-43", 4.3, 10.0, 4.5, 600.0, True, 0.15)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=base_t,
    )
    assert qc_over.failure_reasons == ("FINAL_DIAMETER_OUT_OF_RANGE",)

    # TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET
    qc_depth = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.6, 4.0, 600.0, True, 0.15)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=base_t,
    )
    assert qc_depth.failure_reasons == ("TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET",)

    # SLEEVE_INTERFERENCE (negative clearance, zero clearance, tight positive clearance)
    for bad_sleeve in (3.7, 3.8, 3.88):
        qc_int = evaluate_guided_osteotomy_sequence_qc(
            [_make_step(1, "DR-38", 3.8, 10.0, bad_sleeve, 600.0, True, 0.15)],
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=10.0,
            max_apical_overdrill_allowance_mm=0.5,
            thresholds=base_t,
        )
        assert qc_int.failure_reasons == ("SLEEVE_INTERFERENCE",)
        assert qc_int.sleeve_interference_passed is False

    # SLEEVE_EXCESSIVE_PLAY
    qc_play = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.0, 4.4, 600.0, True, 0.15)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=base_t,
    )
    assert qc_play.failure_reasons == ("SLEEVE_EXCESSIVE_PLAY",)
    assert qc_play.sleeve_radial_clearances_mm == (0.3,)

    # IRRIGATION_MISSING_OR_BLOCKED (missing flag & blocked clearance)
    qc_no_irr = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.0, 4.0, 600.0, False, 0.20)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=base_t,
    )
    assert qc_no_irr.failure_reasons == ("IRRIGATION_MISSING_OR_BLOCKED",)

    qc_blk_irr = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.0, 4.0, 600.0, True, 0.05)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=base_t,
    )
    assert qc_blk_irr.failure_reasons == ("IRRIGATION_MISSING_OR_BLOCKED",)

    # require_irrigation=False allows un-irrigated manual tap step
    qc_opt_irr = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "TAP-38", 3.8, 10.0, 4.0, 30.0, False, 0.0)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(require_irrigation=False),
    )
    assert qc_opt_irr.passed is True
    assert qc_opt_irr.all_steps_irrigated is False
    assert qc_opt_irr.irrigation_passed is True

    # RPM_EXCEEDED
    qc_rpm = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.0, 4.0, 1500.0, True, 0.15)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=base_t,
    )
    assert qc_rpm.failure_reasons == ("RPM_EXCEEDED",)

    # DUPLICATE_STEP_INDEX
    qc_dup = evaluate_guided_osteotomy_sequence_qc(
        [
            _make_step(1, "DR-30", 3.0, 10.0, 3.2, 600.0, True, 0.15),
            _make_step(1, "DR-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
        ],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=base_t,
    )
    assert qc_dup.failure_reasons == ("DUPLICATE_STEP_INDEX",)
    assert qc_dup.step_index_unique_passed is False

    # Strictly decreasing distinct step_index fails closed with DrillSequenceQCError
    with pytest.raises(DrillSequenceQCError):
        evaluate_guided_osteotomy_sequence_qc(
            [
                _make_step(2, "DR-30", 3.0, 10.0, 3.2, 600.0, True, 0.15),
                _make_step(1, "DR-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
            ],
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=10.0,
            max_apical_overdrill_allowance_mm=0.5,
            thresholds=base_t,
        )


def test_08_all_nine_non_empty_failures_in_canonical_order() -> None:
    steps = (
        _make_step(1, "DR-20", 2.0, 12.0, 1.9, 1500.0, False, 0.02),  # depth, sleeve int, irr, rpm
        _make_step(1, "DR-45", 4.5, 10.0, 5.5, 800.0, True, 0.15),    # dup index, jump=2.5, sleeve play
        _make_step(2, "DR-30", 3.0, 10.0, 3.2, 800.0, True, 0.15),    # non-mono, final 3.0 < 3.5
    )
    qc = evaluate_guided_osteotomy_sequence_qc(
        steps,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
    )
    qc.validate()
    assert qc.passed is False
    assert qc.status == "FAIL"
    assert qc.failure_reasons == (
        "NON_MONOTONIC_DIAMETER",
        "DIAMETER_STEP_JUMP_EXCEEDED",
        "FINAL_DIAMETER_OUT_OF_RANGE",
        "TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET",
        "SLEEVE_INTERFERENCE",
        "SLEEVE_EXCESSIVE_PLAY",
        "IRRIGATION_MISSING_OR_BLOCKED",
        "RPM_EXCEEDED",
        "DUPLICATE_STEP_INDEX",
    )


# =============================================================================
# 4. Exact 1-ULP & IEEE-754 decimal boundary proofs (Fraction exactness)
# =============================================================================


def test_09_exact_fraction_ulp_boundaries_no_1e16_roundoff_flip() -> None:
    # 1) Diameter jump: float64(3.1) - float64(2.8) == 0.30000000000000027 > 0.3,
    #    yet exact decimal 3.1 - 2.8 == 0.3 MUST PASS, and nextafter(3.1, +inf) MUST FAIL!
    assert (3.1 - 2.8) > 0.3  # confirm classic IEEE-754 pitfall
    t_jump = _default_thresholds(max_diameter_step_jump_mm=0.3, min_final_underprep_mm=1.0)
    qc_exact = evaluate_guided_osteotomy_sequence_qc(
        [
            _make_step(1, "DR-28", 2.8, 10.0, 3.0, 800.0, True, 0.15),
            _make_step(2, "DR-31", 3.1, 10.0, 3.3, 800.0, True, 0.15),
        ],
        planned_implant_diameter_mm=3.5,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_jump,
    )
    assert qc_exact.passed is True
    assert qc_exact.step_diameter_jumps_mm == (0.3,)

    qc_plus_1ulp = evaluate_guided_osteotomy_sequence_qc(
        [
            _make_step(1, "DR-28", 2.8, 10.0, 3.0, 800.0, True, 0.15),
            _make_step(2, "DR-31P", math.nextafter(3.1, math.inf), 10.0, 3.3, 800.0, True, 0.15),
        ],
        planned_implant_diameter_mm=3.5,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_jump,
    )
    assert qc_plus_1ulp.failure_reasons == ("DIAMETER_STEP_JUMP_EXCEEDED",)

    # 2) Radial sleeve clearance: float64 0.5*(2.3 - 2.0) == 0.1499999999999999 < 0.15,
    #    yet exact decimal 0.5*(2.3 - 2.0) == 0.15 MUST PASS at [0.15, 0.15]!
    assert 0.5 * (2.3 - 2.0) < 0.15  # confirm IEEE-754 pitfall
    t_slv = _default_thresholds(
        min_sleeve_radial_clearance_mm=0.15,
        max_sleeve_radial_play_mm=0.15,
        min_final_underprep_mm=0.5,
    )
    qc_slv_eq = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-20", 2.0, 10.0, 2.3, 800.0, True, 0.15)],
        planned_implant_diameter_mm=2.2,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_slv,
    )
    assert qc_slv_eq.passed is True
    assert qc_slv_eq.sleeve_radial_clearances_mm == (0.15,)

    qc_slv_lo = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-20", 2.0, 10.0, math.nextafter(2.3, -math.inf), 800.0, True, 0.15)],
        planned_implant_diameter_mm=2.2,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_slv,
    )
    assert qc_slv_lo.failure_reasons == ("SLEEVE_INTERFERENCE",)

    qc_slv_hi = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-20", 2.0, 10.0, math.nextafter(2.3, math.inf), 800.0, True, 0.15)],
        planned_implant_diameter_mm=2.2,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_slv,
    )
    assert qc_slv_hi.failure_reasons == ("SLEEVE_EXCESSIVE_PLAY",)

    # 3) Final diameter lower bound: float64 4.2 - 0.3 == 3.9000000000000004 > 3.9!
    assert (4.2 - 0.3) > 3.9  # confirm IEEE-754 pitfall
    t_fin = _default_thresholds(min_final_underprep_mm=0.3, max_final_overprep_mm=0.2)
    qc_fin_lo_eq = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-39", 3.9, 10.0, 4.1, 800.0, True, 0.15)],
        planned_implant_diameter_mm=4.2,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_fin,
    )
    assert qc_fin_lo_eq.passed is True
    assert qc_fin_lo_eq.min_allowed_final_diameter_mm == 3.9

    qc_fin_lo_1ulp = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-39M", math.nextafter(3.9, -math.inf), 10.0, 4.1, 800.0, True, 0.15)],
        planned_implant_diameter_mm=4.2,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_fin,
    )
    assert qc_fin_lo_1ulp.failure_reasons == ("FINAL_DIAMETER_OUT_OF_RANGE",)

    # 4) Final diameter upper bound: 4.1 + 0.2 == 4.3
    qc_fin_hi_eq = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-43", 4.3, 10.0, 4.5, 800.0, True, 0.15)],
        planned_implant_diameter_mm=4.1,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_fin,
    )
    assert qc_fin_hi_eq.passed is True
    qc_fin_hi_1ulp = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-43P", math.nextafter(4.3, math.inf), 10.0, 4.5, 800.0, True, 0.15)],
        planned_implant_diameter_mm=4.1,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_fin,
    )
    assert qc_fin_hi_1ulp.failure_reasons == ("FINAL_DIAMETER_OUT_OF_RANGE",)

    # 5) Depth budget: float64 10.1 + 0.2 == 10.299999999999999 < 10.3!
    assert (10.1 + 0.2) < 10.3  # confirm IEEE-754 pitfall
    qc_dep_eq = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.3, 4.0, 800.0, True, 0.15)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.1,
        max_apical_overdrill_allowance_mm=0.2,
        thresholds=_default_thresholds(),
    )
    assert qc_dep_eq.passed is True
    assert qc_dep_eq.max_allowed_depth_mm == 10.3

    qc_dep_1ulp = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, math.nextafter(10.3, math.inf), 4.0, 800.0, True, 0.15)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.1,
        max_apical_overdrill_allowance_mm=0.2,
        thresholds=_default_thresholds(),
    )
    assert qc_dep_1ulp.failure_reasons == ("TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET",)

    # 6) Irrigation clearance & RPM exact boundary vs 1-ULP exceedance
    qc_irr_rpm_eq = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.0, 4.0, 1200.0, True, 0.10)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(min_irrigation_clearance_mm=0.10, max_rpm=1200.0),
    )
    assert qc_irr_rpm_eq.passed is True

    qc_irr_1ulp = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.0, 4.0, 1200.0, True, math.nextafter(0.10, -math.inf))],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(min_irrigation_clearance_mm=0.10, max_rpm=1200.0),
    )
    assert qc_irr_1ulp.failure_reasons == ("IRRIGATION_MISSING_OR_BLOCKED",)

    qc_rpm_1ulp = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.0, 4.0, math.nextafter(1200.0, math.inf), True, 0.10)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(min_irrigation_clearance_mm=0.10, max_rpm=1200.0),
    )
    assert qc_rpm_1ulp.failure_reasons == ("RPM_EXCEEDED",)


# =============================================================================
# 5. Adversarial numeric, container, overflow & threshold validation
# =============================================================================


@pytest.mark.parametrize(
    "bad_num",
    [
        True,
        False,
        np.bool_(True),
        float("nan"),
        float("inf"),
        float("-inf"),
        1e200,
        -1e200,
        10 ** 400,
        -(10 ** 400),
        _EvilFloat(2.0),
        _EvilInt(2),
        0.0,
        -1.0,
        "2.0",
        None,
        complex(2.0, 0.0),
    ],
)
def test_10_reject_bad_positive_numbers_everywhere(bad_num: Any) -> None:
    with pytest.raises(DrillSequenceQCError):
        _make_step(diameter_mm=bad_num)
    with pytest.raises(DrillSequenceQCError):
        _make_step(target_depth_mm=bad_num)
    with pytest.raises(DrillSequenceQCError):
        _make_step(sleeve_inner_diameter_mm=bad_num)
    with pytest.raises(DrillSequenceQCError):
        _make_step(rpm=bad_num)
    with pytest.raises(DrillSequenceQCError):
        _default_thresholds(max_rpm=bad_num)
    with pytest.raises(DrillSequenceQCError):
        evaluate_guided_osteotomy_sequence_qc(
            _valid_4_step_sequence(),
            planned_implant_diameter_mm=bad_num,
            planned_implant_length_mm=10.0,
            max_apical_overdrill_allowance_mm=0.5,
            thresholds=_default_thresholds(),
        )
    with pytest.raises(DrillSequenceQCError):
        evaluate_guided_osteotomy_sequence_qc(
            _valid_4_step_sequence(),
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=bad_num,
            max_apical_overdrill_allowance_mm=0.5,
            thresholds=_default_thresholds(),
        )


@pytest.mark.parametrize(
    "bad_idx",
    [True, False, np.bool_(True), -1, 1.0, _EvilInt(1), 10 ** 400, "1", None],
)
def test_11_reject_bad_step_index_and_bool_fields(bad_idx: Any) -> None:
    with pytest.raises(DrillSequenceQCError):
        _make_step(step_index=bad_idx)
    with pytest.raises(DrillSequenceQCError):
        _make_step(has_internal_or_external_irrigation=1)  # type: ignore[arg-type]
    with pytest.raises(DrillSequenceQCError):
        _make_step(has_internal_or_external_irrigation=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(DrillSequenceQCError):
        _make_step(is_countersink=1)  # type: ignore[arg-type]
    with pytest.raises(DrillSequenceQCError):
        _default_thresholds(require_irrigation=1)  # type: ignore[arg-type]


def test_12_reject_inverted_thresholds_and_bad_containers() -> None:
    with pytest.raises(DrillSequenceQCError):
        _default_thresholds(min_sleeve_radial_clearance_mm=0.3, max_sleeve_radial_play_mm=0.2)
    with pytest.raises(DrillSequenceQCError):
        evaluate_guided_osteotomy_sequence_qc(
            _valid_4_step_sequence(),
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=10.0,
            max_apical_overdrill_allowance_mm=0.5,
            thresholds=_default_thresholds(min_final_underprep_mm=4.0),
        )
    with pytest.raises(DrillSequenceQCError):
        evaluate_guided_osteotomy_sequence_qc(
            _valid_4_step_sequence(),
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=10.0,
            max_apical_overdrill_allowance_mm=-0.1,
            thresholds=_default_thresholds(),
        )

    steps = _valid_4_step_sequence()
    bad_containers: List[Any] = [
        UserList(steps),
        deque(steps),
        _EvilList(steps),
        _EvilTuple(steps),
        (s for s in steps),
        set(steps),
        {0: steps[0]},
        "steps",
        None,
        steps[0],
    ]
    for bad_c in bad_containers:
        with pytest.raises(DrillSequenceQCError):
            evaluate_guided_osteotomy_sequence_qc(
                bad_c,
                planned_implant_diameter_mm=4.0,
                planned_implant_length_mm=10.0,
                max_apical_overdrill_allowance_mm=0.5,
                thresholds=_default_thresholds(),
            )

    # Oversized steps list (> 256) rejected
    too_many = [_make_step(i + 1, f"DR-{i + 1}", 3.8, 10.0, 4.0, 800.0, True, 0.15) for i in range(257)]
    with pytest.raises(DrillSequenceQCError):
        evaluate_guided_osteotomy_sequence_qc(
            too_many,
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=10.0,
            max_apical_overdrill_allowance_mm=0.5,
            thresholds=_default_thresholds(),
        )


# =============================================================================
# 6. Zero-echo PHI / DICOM PS3.15 / Vietnamese PII / F06 / EvilStr + clean Vietnamese
# =============================================================================


_PHI_DICOM_F06_ATTACKS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("PatientName=NguyenVanA", ("NguyenVanA", "PatientName")),
    ("MRN-987654", ("987654",)),
    ("DOB:1984-07-19", ("1984-07-19",)),
    ("alice@clinic.org", ("alice", "clinic.org")),
    ("0912-345-678", ("0912", "345-678")),
    ("123-45-6789", ("123-45-6789",)),
    ("1,2,3,4,5,6,7,8,9", ("1,2,3,4",)),
    ("Bệnh nhân Nguyễn Văn A", ("Nguyễn", "Bệnh")),
    ("họ tên Trần B", ("Trần",)),
    ("số điện thoại 0901", ("thoại", "0901")),
    ("căn cước 012345678901", ("012345678901",)),
    ("AccessionNumber_99", ("AccessionNumber",)),
    ("StudyDate_2026", ("StudyDate",)),
    ("ReferringPhysicianName", ("ReferringPhysicianName",)),
    ("InstitutionName_ABC", ("InstitutionName",)),
    ("OperatorsName_XYZ", ("OperatorsName",)),
    ("/".join(["", "Users", "alice", "case.dcm"]), ("alice", "case.dcm")),
    ("C:" + chr(92) + "Patients" + chr(92) + "001", ("Patients",)),
    ("850_HU", ("850_HU",)),
    ("Hounsfield_900", ("Hounsfield", "900")),
    ("Misch_D2", ("Misch",)),
    ("D2", ("D2",)),
    ("D-5", ("D-5",)),
    ("Lekholm_Zarb", ("Lekholm", "Zarb")),
    ("GV_750", ("GV_750",)),
    ("bone_density", ("density",)),
    ("mật độ xương", ("xương",)),
    ("H\u03bfu\u03b7sfield_850", ("850",)),
    ("850g\u03bd", ("850",)),
    ("pa\u03c4ient", ("pa\u03c4ient",)),
    ("IMP-46\u200b", ("\u200b",)),
)


@pytest.mark.parametrize("payload,secrets", _PHI_DICOM_F06_ATTACKS)
def test_13_zero_echo_phi_dicom_f06_rejection(payload: str, secrets: Tuple[str, ...]) -> None:
    # 1) drill_id on OsteotomyDrillStep
    with pytest.raises(PhiF06GuardError) as exc1:
        _make_step(drill_id=payload)
    _assert_zero_echo(str(exc1.value), payload, secrets)

    # 2) site_id on evaluate_guided_osteotomy_sequence_qc
    with pytest.raises(PhiF06GuardError) as exc2:
        evaluate_guided_osteotomy_sequence_qc(
            _valid_4_step_sequence(),
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=10.0,
            max_apical_overdrill_allowance_mm=0.5,
            thresholds=_default_thresholds(),
            site_id=payload,
        )
    _assert_zero_echo(str(exc2.value), payload, secrets)

    # 3) case_tag on guided_osteotomy_sequence_diagnostics
    qc = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
    )
    with pytest.raises(PhiF06GuardError) as exc3:
        guided_osteotomy_sequence_diagnostics(qc, case_tag=payload)
    _assert_zero_echo(str(exc3.value), payload, secrets)


def test_14_evilstr_rejected_and_clean_vietnamese_labels_accepted() -> None:
    evil = _EvilStr("IMP-46")
    with pytest.raises(PhiF06GuardError) as exc1:
        _make_step(drill_id=evil)
    assert "NguyenVanA" not in str(exc1.value)

    with pytest.raises(PhiF06GuardError) as exc2:
        evaluate_guided_osteotomy_sequence_qc(
            _valid_4_step_sequence(),
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=10.0,
            max_apical_overdrill_allowance_mm=0.5,
            thresholds=_default_thresholds(),
            site_id=evil,
        )
    assert "NguyenVanA" not in str(exc2.value)

    qc = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
    )
    with pytest.raises(PhiF06GuardError) as exc3:
        guided_osteotomy_sequence_diagnostics(qc, case_tag=evil)
    assert "NguyenVanA" not in str(exc3.value)

    # Clean clinical/technical + Vietnamese labels must PASS without false positives!
    clean_labels = (
        "IMP-46",
        "QUAD_1",
        "SITE_ID_4",
        "CAD_2",
        "thu_nghiem_1",
        "chu_vi_1",
        "huấn_luyện_mô_hình",
        "máng_hướng_dẫn_răng_46",
        "ca_mẫu_hàm_dưới",
    )
    for lbl in clean_labels:
        step = _make_step(1, lbl, 3.8, 10.0, 4.0, 800.0, True, 0.15)
        qc_ok = evaluate_guided_osteotomy_sequence_qc(
            [step],
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=10.0,
            max_apical_overdrill_allowance_mm=0.5,
            thresholds=_default_thresholds(),
            site_id=lbl,
        )
        diag = guided_osteotomy_sequence_diagnostics(qc_ok, case_tag=lbl)
        assert diag["overall_status"] == "PASS"
        assert diag["case_tag"] == lbl
        validate_clean_nested_payload(diag)


# =============================================================================
# 7. Adversarial tamper, subclass, @property, forged PASS & monkeypatch-proofing
# =============================================================================


def test_15_subclass_and_property_descriptor_shadowing_rejected() -> None:
    class _SubStep(OsteotomyDrillStep):
        pass

    class _SubThresh(OsteotomySequenceThresholds):
        pass

    class _SubQC(OsteotomySequenceQC):
        @property
        def passed(self) -> bool:  # type: ignore[override]
            return True

        def validate(self) -> None:
            return None

    with pytest.raises(PhiF06GuardError):
        _SubStep(1, "DR-20", 2.0, 10.0, 2.2, 800.0, True, 0.15)
    with pytest.raises(PhiF06GuardError):
        _SubThresh(0.8, 0.5, 0.2, 0.05, 0.25, 0.1, 1200.0)

    # Bypass __init__ with object.__new__ on _SubQC and populate __dict__ directly
    # while @property shadows `passed` and validate() is overridden to a no-op.
    real_qc = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
    )
    forged_sub = object.__new__(_SubQC)
    object.__getattribute__(forged_sub, "__dict__").update(
        object.__getattribute__(real_qc, "__dict__")
    )
    with pytest.raises(PhiF06GuardError):
        OsteotomySequenceQC.validate(forged_sub)
    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics(forged_sub)
    with pytest.raises(PhiF06GuardError):
        guided_osteotomy_sequence_diagnostics([forged_sub])


def test_16_forged_pass_governance_tamper_and_dict_injection_rejected() -> None:
    # Start from a genuine FAIL QC (RPM exceeded)
    fail_qc = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.0, 4.0, 1500.0, True, 0.15)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
    )
    assert fail_qc.passed is False

    # Forge PASS on FAIL QC
    forged_pass = copy.copy(fail_qc)
    object.__setattr__(forged_pass, "passed", True)
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "rpm_passed", True)
    object.__setattr__(forged_pass, "failure_reasons", ())
    with pytest.raises(DrillSequenceQCError):
        OsteotomySequenceQC.validate(forged_pass)
    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics(forged_pass)

    # Forge governance flags (attempt AI approval!)
    valid_qc = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
    )
    for field_name, bad_val in (
        ("evidence_tier", "CLINICAL_VALIDATED"),
        ("review_mode", "approved"),
        ("requires_doctor_confirmation", False),
        ("phi_free", False),
    ):
        tampered = copy.copy(valid_qc)
        object.__setattr__(tampered, field_name, bad_val)
        with pytest.raises(DrillSequenceQCError):
            OsteotomySequenceQC.validate(tampered)
        with pytest.raises(DrillSequenceQCStepError):
            guided_osteotomy_sequence_diagnostics(tampered)

    # Inject extra attribute or shadow validate() in __dict__
    forged_extra = copy.copy(valid_qc)
    object.__setattr__(forged_extra, "validate", lambda: None)
    with pytest.raises(PhiF06GuardError):
        OsteotomySequenceQC.validate(forged_extra)
    with pytest.raises(PhiF06GuardError):
        guided_osteotomy_sequence_diagnostics(forged_extra)

    # Inject EvilStr key into __dict__
    forged_evil_key = copy.copy(valid_qc)
    d = object.__getattribute__(forged_evil_key, "__dict__")
    d.pop("status")
    d[_EvilStr("status")] = "PASS"
    with pytest.raises(PhiF06GuardError):
        OsteotomySequenceQC.validate(forged_evil_key)
    with pytest.raises(PhiF06GuardError):
        guided_osteotomy_sequence_diagnostics(forged_evil_key)

    # Tamper a scalar metric by 1 ULP or -0.0 or NaN
    forged_ulp = copy.copy(valid_qc)
    object.__setattr__(
        forged_ulp,
        "max_diameter_step_jump_mm_measured",
        math.nextafter(valid_qc.max_diameter_step_jump_mm_measured or 0.0, math.inf),
    )
    with pytest.raises(DrillSequenceQCError):
        OsteotomySequenceQC.validate(forged_ulp)
    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics(forged_ulp)

    forged_nan = copy.copy(valid_qc)
    object.__setattr__(forged_nan, "cumulative_removed_volume_mm3", float("nan"))
    with pytest.raises(DrillSequenceQCError):
        OsteotomySequenceQC.validate(forged_nan)
    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics(forged_nan)

    # Tamper failure_reasons with free-text / unknown / duplicate / EvilStr
    for bad_reasons in (
        ("UNKNOWN_CODE",),
        ("RPM_EXCEEDED", "RPM_EXCEEDED"),
        (_EvilStr("RPM_EXCEEDED"),),
        ["RPM_EXCEEDED"],
    ):
        forged_r = copy.copy(fail_qc)
        object.__setattr__(forged_r, "failure_reasons", bad_reasons)
        with pytest.raises(PhiF06GuardError):
            OsteotomySequenceQC.validate(forged_r)
        with pytest.raises(PhiF06GuardError):
            guided_osteotomy_sequence_diagnostics(forged_r)

    # Tamper child OsteotomyDrillStep / OsteotomySequenceThresholds inside a valid QC
    mut_step = copy.copy(valid_qc.steps[0])
    object.__setattr__(mut_step, "rpm", 5000.0)
    forged_child_step = copy.copy(valid_qc)
    object.__setattr__(forged_child_step, "steps", (mut_step,) + valid_qc.steps[1:])
    with pytest.raises(DrillSequenceQCError):
        OsteotomySequenceQC.validate(forged_child_step)
    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics(forged_child_step)

    mut_step_phi = copy.copy(valid_qc.steps[0])
    object.__setattr__(mut_step_phi, "drill_id", "PatientName=Leak")
    forged_child_phi = copy.copy(valid_qc)
    object.__setattr__(forged_child_phi, "steps", (mut_step_phi,) + valid_qc.steps[1:])
    with pytest.raises(PhiF06GuardError) as exc_cp:
        guided_osteotomy_sequence_diagnostics(forged_child_phi)
    assert "Leak" not in str(exc_cp.value)

    mut_step_neg0 = copy.copy(valid_qc.steps[0])
    object.__setattr__(mut_step_neg0, "irrigation_clearance_radial_mm", -0.0)
    forged_neg0 = copy.copy(valid_qc)
    object.__setattr__(forged_neg0, "steps", (mut_step_neg0,) + valid_qc.steps[1:])
    with pytest.raises(DrillSequenceQCError):
        OsteotomySequenceQC.validate(forged_neg0)
    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics(forged_neg0)

    mut_thresh = copy.copy(valid_qc.thresholds)
    object.__setattr__(mut_thresh, "max_rpm", 100.0)
    forged_child_t = copy.copy(valid_qc)
    object.__setattr__(forged_child_t, "thresholds", mut_thresh)
    with pytest.raises(DrillSequenceQCError):
        OsteotomySequenceQC.validate(forged_child_t)
    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics(forged_child_t)


def test_17_monkeypatch_proof_chairside_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    valid_qc = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
    )
    fail_qc = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.0, 4.0, 1500.0, True, 0.15)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
    )
    forged_pass = copy.copy(fail_qc)
    object.__setattr__(forged_pass, "passed", True)
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "rpm_passed", True)
    object.__setattr__(forged_pass, "failure_reasons", ())

    # Phase 1: Monkeypatch class validate() methods & phi_f06_guard exports (genuine QC still works;
    # forged PASS and PHI case_tag are STILL rejected!).
    monkeypatch.setattr(OsteotomySequenceQC, "validate", lambda self: None)
    monkeypatch.setattr(OsteotomyDrillStep, "validate", lambda self: None)
    monkeypatch.setattr(OsteotomySequenceThresholds, "validate", lambda self: None)
    monkeypatch.setattr(dsq_mod, "evaluate_guided_osteotomy_sequence_qc", lambda *a, **kw: forged_pass)
    monkeypatch.setattr(guard_mod, "validate_clean_identifier", lambda v, **kw: v)
    monkeypatch.setattr(guard_mod, "validate_clean_nested_payload", lambda *a, **kw: None)
    monkeypatch.setattr(guard_mod, "validate_strict_dataclass_dict", lambda inst, *a, **kw: dict(inst.__dict__))
    monkeypatch.setattr(guard_mod, "validate_closed_failure_reasons", lambda r, *a, **kw: r)

    diag_genuine = guided_osteotomy_sequence_diagnostics(valid_qc, case_tag="clean_tag")
    assert diag_genuine["overall_status"] == "PASS"

    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics(forged_pass)

    with pytest.raises(PhiF06GuardError) as exc_phi:
        guided_osteotomy_sequence_diagnostics(valid_qc, case_tag="PatientName=Secret")
    assert "Secret" not in str(exc_phi.value)

    # Phase 2: ALSO poison ivn.drill_sequence_qc._compute_sequence_metrics to return fake PASS!
    # The independent exact-rational mirror inside drill_sequence_qc_step STILL rejects forged_pass!
    monkeypatch.setattr(
        dsq_mod,
        "_compute_sequence_metrics",
        lambda *a, **kw: {
            "status": "PASS",
            "passed": True,
            "n_steps": 1,
            "step_diameter_jumps_mm": (),
            "step_diameter_sq_increments_mm2": (),
            "step_area_removal_ratios": (),
            "step_annular_areas_mm2": (fail_qc.step_annular_areas_mm2[0],),
            "step_removed_volumes_mm3": (fail_qc.step_removed_volumes_mm3[0],),
            "step_energy_indices_mm3_rpm": (fail_qc.step_energy_indices_mm3_rpm[0],),
            "sleeve_radial_clearances_mm": (0.1,),
            "final_diameter_mm": 3.8,
            "min_allowed_final_diameter_mm": 3.5,
            "max_allowed_final_diameter_mm": 4.2,
            "max_diameter_step_jump_mm_measured": 0.0,
            "max_area_removal_ratio_measured": 0.0,
            "max_target_depth_mm_measured": 10.0,
            "max_allowed_depth_mm": 10.5,
            "min_sleeve_radial_clearance_mm_measured": 0.1,
            "max_sleeve_radial_clearance_mm_measured": 0.1,
            "min_irrigation_clearance_mm_measured": 0.15,
            "all_steps_irrigated": True,
            "max_rpm_measured": 1500.0,
            "cumulative_removed_volume_mm3": fail_qc.cumulative_removed_volume_mm3,
            "cumulative_step_energy_index_mm3_rpm": fail_qc.cumulative_step_energy_index_mm3_rpm,
            "step_index_unique_passed": True,
            "monotonic_diameter_passed": True,
            "diameter_step_jump_passed": True,
            "final_diameter_passed": True,
            "target_depth_passed": True,
            "sleeve_interference_passed": True,
            "sleeve_play_passed": True,
            "irrigation_passed": True,
            "rpm_passed": True,
            "failure_reasons": (),
        },
    )
    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics(forged_pass)


# =============================================================================
# 8. Chairside diagnostics summary, multi-site aggregation & ReviewGraph immutability
# =============================================================================


def test_18_chairside_diagnostics_multi_site_empty_and_review_graph_immutability() -> None:
    qc_pass_46 = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
        site_id="IMP-46",
    )
    qc_fail_47 = evaluate_guided_osteotomy_sequence_qc(
        [_make_step(1, "DR-38", 3.8, 10.0, 4.0, 1500.0, False, 0.0)],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
        site_id="IMP-47",
    )

    # Build a realistic ReviewGraph with mixed and approved states.
    rg = ReviewGraph()
    rg.add(Artifact(id="cbct", kind="volume"))
    rg.transition("cbct", "under_review", by="dr.minh")
    rg.transition("cbct", "approved", by="dr.minh")
    rg.add(Artifact(id="plan_46", kind="implant_plan", depends_on=["cbct"]))
    rg.transition("plan_46", "under_review", by="dr.minh")

    snap_a = copy.deepcopy(rg.a)
    snap_log = copy.deepcopy(rg.log)

    # 1) Single PASS site
    diag_pass = guided_osteotomy_sequence_diagnostics(qc_pass_46, case_tag="case_lower_46", review_graph=rg)
    assert diag_pass["overall_status"] == "PASS"
    assert diag_pass["status"] == "PASS"
    assert diag_pass["passed"] is True
    assert diag_pass["evidence_tier"] == "ESTIMATED"
    assert diag_pass["review_mode"] == "draft_ai"
    assert diag_pass["requires_doctor_confirmation"] is True
    assert diag_pass["phi_free"] is True
    assert diag_pass["review_graph_checked"] is True
    assert diag_pass["review_graph_mutated"] is False
    assert diag_pass["review_graph_summary"]["artifact_count"] == 2
    assert diag_pass["review_graph_summary"]["state_counts"]["approved"] == 1
    assert diag_pass["review_graph_summary"]["state_counts"]["under_review"] == 1
    assert diag_pass["review_graph_summary"]["all_artifacts_approved"] is False
    assert diag_pass["site_count"] == 1
    assert diag_pass["passed_site_count"] == 1
    assert diag_pass["failed_site_count"] == 0
    assert diag_pass["blocking_reasons"] == []
    json.dumps(diag_pass, allow_nan=False, ensure_ascii=False)
    validate_clean_nested_payload(diag_pass)

    # 2) Multi-site PASS + FAIL -> overall FAIL with canonical blocking_reasons
    diag_mixed = guided_osteotomy_sequence_diagnostics(
        [qc_pass_46, qc_fail_47], case_tag="case_multi_46_47", review_graph=rg
    )
    assert diag_mixed["overall_status"] == "FAIL"
    assert diag_mixed["passed"] is False
    assert diag_mixed["site_count"] == 2
    assert diag_mixed["passed_site_count"] == 1
    assert diag_mixed["failed_site_count"] == 1
    assert diag_mixed["total_step_count"] == 5
    assert diag_mixed["blocking_reasons"] == ["IRRIGATION_MISSING_OR_BLOCKED", "RPM_EXCEEDED"]
    assert diag_mixed["max_rpm_measured"] == 1500.0
    assert diag_mixed["min_irrigation_clearance_mm_measured"] == 0.0
    assert math.isclose(
        diag_mixed["cumulative_removed_volume_mm3"],
        qc_pass_46.cumulative_removed_volume_mm3 + qc_fail_47.cumulative_removed_volume_mm3,
        rel_tol=1e-14,
    )
    json.dumps(diag_mixed, allow_nan=False, ensure_ascii=False)
    validate_clean_nested_payload(diag_mixed)

    # 3) Empty list -> UNKNOWN (never PASS!)
    diag_empty = guided_osteotomy_sequence_diagnostics([], case_tag="case_empty", review_graph=rg)
    assert diag_empty["overall_status"] == "UNKNOWN"
    assert diag_empty["passed"] is False
    assert diag_empty["site_count"] == 0
    assert diag_empty["blocking_reasons"] == ["NO_OSTEOTOMY_SEQUENCES_EVALUATED"]
    assert diag_empty["evidence_tier"] == "ESTIMATED"
    assert diag_empty["review_mode"] == "draft_ai"
    assert diag_empty["requires_doctor_confirmation"] is True
    json.dumps(diag_empty, allow_nan=False, ensure_ascii=False)
    validate_clean_nested_payload(diag_empty)

    # ReviewGraph must be 100% untouched across all calls!
    assert rg.a == snap_a
    assert rg.log == snap_log

    # Even when ALL ReviewGraph artifacts are approved, diagnostics stays draft_ai / ESTIMATED!
    rg.transition("plan_46", "approved", by="dr.minh")
    snap_a2 = copy.deepcopy(rg.a)
    snap_log2 = copy.deepcopy(rg.log)
    diag_all_app = guided_osteotomy_sequence_diagnostics(qc_pass_46, review_graph=rg)
    assert diag_all_app["review_graph_summary"]["all_artifacts_approved"] is True
    assert diag_all_app["review_mode"] == "draft_ai"
    assert diag_all_app["evidence_tier"] == "ESTIMATED"
    assert diag_all_app["requires_doctor_confirmation"] is True
    assert rg.a == snap_a2
    assert rg.log == snap_log2

    # Empty ReviewGraph + ReviewGraph containing arbitrary log notes never leak or mutate
    rg_empty = ReviewGraph()
    diag_rg_empty = guided_osteotomy_sequence_diagnostics(qc_pass_46, review_graph=rg_empty)
    assert diag_rg_empty["review_graph_summary"]["artifact_count"] == 0
    assert diag_rg_empty["review_graph_summary"]["all_artifacts_approved"] is False
    assert rg_empty.a == {} and rg_empty.log == []

    # Invalid / subclassed / tampered review_graph fails closed
    class _SubRG(ReviewGraph):
        pass

    for bad_rg in (_SubRG(), "approved", {}, 123):
        with pytest.raises(DrillSequenceQCStepError):
            guided_osteotomy_sequence_diagnostics(qc_pass_46, review_graph=bad_rg)


def test_19_zero_based_gap_indices_caller_list_mutation_and_dup_non_ordered() -> None:
    # 0-based and gap-numbered strictly increasing step indices work cleanly;
    # mutating the caller's list after evaluation cannot mutate qc.steps.
    mutable_steps = [
        _make_step(0, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
        _make_step(10, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
        _make_step(25, "FINAL-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
    ]
    qc = evaluate_guided_osteotomy_sequence_qc(
        mutable_steps,
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(),
    )
    mutable_steps.clear()
    assert qc.n_steps == 3
    assert len(qc.steps) == 3
    qc.validate()
    diag = guided_osteotomy_sequence_diagnostics(qc)
    assert diag["overall_status"] == "PASS"

    # Duplicate non-monotone step_index [2, 1, 2] -> DUPLICATE_STEP_INDEX round-trips cleanly
    qc_dup = evaluate_guided_osteotomy_sequence_qc(
        [
            _make_step(2, "DR-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            _make_step(1, "DR-28", 2.8, 10.0, 3.0, 800.0, True, 0.15),
            _make_step(2, "DR-36", 3.6, 10.0, 3.8, 800.0, True, 0.15),
        ],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(),
    )
    assert qc_dup.failure_reasons == ("DUPLICATE_STEP_INDEX",)
    diag_dup = guided_osteotomy_sequence_diagnostics(qc_dup)
    assert diag_dup["overall_status"] == "FAIL"
    assert diag_dup["blocking_reasons"] == ["DUPLICATE_STEP_INDEX"]

    # Bad qc_results containers rejected by chairside wrapper
    for bad_qc_arg in (None, "qc", {}, {qc}, _EvilList([qc]), _EvilTuple((qc,)), UserList([qc]), deque([qc])):
        with pytest.raises(DrillSequenceQCStepError):
            guided_osteotomy_sequence_diagnostics(bad_qc_arg)  # type: ignore[arg-type]

    # Empty sequence QC round-trips cleanly through chairside diagnostics
    qc_empty = evaluate_guided_osteotomy_sequence_qc(
        [],
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(),
    )
    diag_e = guided_osteotomy_sequence_diagnostics(qc_empty)
    assert diag_e["overall_status"] == "FAIL"
    assert diag_e["blocking_reasons"] == ["EMPTY_SEQUENCE"]
    validate_clean_nested_payload(diag_e)
    json.dumps(diag_e, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 9. AUDIT-V2112 R2 regression proofs (P1-1, P1-2, P2-1, P2-2, P3-1, P3-2)
# =============================================================================


def _find_demo_bundles_dir() -> Optional[Path]:
    repo_root = Path(__file__).resolve().parents[1]
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(repo_root / "outputs" / "demo_bundles")
    candidates.append(repo_root.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (
            cand / "real_upper" / "manifest.json"
        ).is_file():
            return cand
    return None


def test_20_r2_p1_1_countersink_full_depth_stacked_opening_and_re_stacked_rejected() -> None:
    t_10 = _default_thresholds(max_diameter_step_jump_mm=1.0)
    t_08 = _default_thresholds(max_diameter_step_jump_mm=0.8)

    # P1-1(a): Full-depth CSK 4.8(10mm) sandwiched between 3.8(10) and 3.8(10)
    qc_a = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "BODY-38A", 3.8, 10.0, 4.0, 600.0, True, 0.15),
            _make_step(2, "CSK-48", 4.8, 10.0, 5.0, 500.0, True, 0.15, is_countersink=True),
            _make_step(3, "BODY-38B", 3.8, 10.0, 4.0, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_10,
        site_id="IMP-P11A",
    )
    assert qc_a.passed is False
    assert qc_a.final_diameter_mm == 4.8
    assert "NON_MONOTONIC_DIAMETER" in qc_a.failure_reasons
    assert "FINAL_DIAMETER_OUT_OF_RANGE" in qc_a.failure_reasons
    diag_a = guided_osteotomy_sequence_diagnostics(qc_a, case_tag="r2_p11a")
    assert diag_a["overall_status"] == "FAIL"

    # P1-1(b): Stacked full-depth CSK 4.8(10)->5.8(10)->6.8(10)->3.8(10)
    qc_b = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "BODY-38A", 3.8, 10.0, 4.0, 600.0, True, 0.15),
            _make_step(2, "CSK-48", 4.8, 10.0, 5.0, 500.0, True, 0.15, is_countersink=True),
            _make_step(3, "CSK-58", 5.8, 10.0, 6.0, 500.0, True, 0.15, is_countersink=True),
            _make_step(4, "CSK-68", 6.8, 10.0, 7.0, 500.0, True, 0.15, is_countersink=True),
            _make_step(5, "BODY-38B", 3.8, 10.0, 4.0, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_10,
        site_id="IMP-P11B",
    )
    assert qc_b.passed is False
    assert qc_b.final_diameter_mm == 6.8
    assert qc_b.max_diameter_step_jump_mm_measured == 3.0
    assert qc_b.failure_reasons == (
        "NON_MONOTONIC_DIAMETER",
        "DIAMETER_STEP_JUMP_EXCEEDED",
        "FINAL_DIAMETER_OUT_OF_RANGE",
    )
    diag_b = guided_osteotomy_sequence_diagnostics(qc_b, case_tag="r2_p11b")
    assert diag_b["overall_status"] == "FAIL"

    # P1-1(c): Opening full-depth CSK 12.0(10)->2.0(10)->2.8(10)->3.6(10)
    qc_c = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "CSK-120", 12.0, 10.0, 12.2, 400.0, True, 0.15, is_countersink=True),
            _make_step(2, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            _make_step(3, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
            _make_step(4, "FINAL-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_08,
        site_id="IMP-P11C",
    )
    assert qc_c.passed is False
    assert qc_c.final_diameter_mm == 12.0
    assert "NON_MONOTONIC_DIAMETER" in qc_c.failure_reasons
    assert "FINAL_DIAMETER_OUT_OF_RANGE" in qc_c.failure_reasons
    diag_c = guided_osteotomy_sequence_diagnostics(qc_c, case_tag="r2_p11c")
    assert diag_c["overall_status"] == "FAIL"

    # Near-full-depth & beyond-coronal-half countersinks (9.99 mm and 5.01 mm on 10 mm implant) -> FAIL
    for deep_cs_mm in (9.99, 5.01):
        qc_deep = evaluate_guided_osteotomy_sequence_qc(
            (
                _make_step(1, "BODY-38A", 3.8, 10.0, 4.0, 600.0, True, 0.15),
                _make_step(2, "CSK-48", 4.8, deep_cs_mm, 5.0, 500.0, True, 0.15, is_countersink=True),
                _make_step(3, "BODY-38B", 3.8, 10.0, 4.0, 600.0, True, 0.15),
            ),
            planned_implant_diameter_mm=4.0,
            planned_implant_length_mm=10.0,
            max_apical_overdrill_allowance_mm=0.0,
            thresholds=t_10,
        )
        assert qc_deep.passed is False
        assert qc_deep.final_diameter_mm == 4.8
        assert "NON_MONOTONIC_DIAMETER" in qc_deep.failure_reasons
        assert "FINAL_DIAMETER_OUT_OF_RANGE" in qc_deep.failure_reasons
        assert guided_osteotomy_sequence_diagnostics(qc_deep)["overall_status"] == "FAIL"

    # Stacked shallow countersinks & interleaved re-stacked countersinks -> FAIL
    qc_stack_shallow = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "BODY-38A", 3.8, 10.0, 4.0, 600.0, True, 0.15),
            _make_step(2, "CSK-48", 4.8, 3.0, 5.0, 500.0, True, 0.15, is_countersink=True),
            _make_step(3, "CSK-58", 5.8, 3.0, 6.0, 500.0, True, 0.15, is_countersink=True),
            _make_step(4, "BODY-38B", 3.8, 10.0, 4.0, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_10,
    )
    assert qc_stack_shallow.passed is False
    assert qc_stack_shallow.failure_reasons == ("NON_MONOTONIC_DIAMETER", "DIAMETER_STEP_JUMP_EXCEEDED")

    qc_interleaved = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "BODY-38A", 3.8, 10.0, 4.0, 600.0, True, 0.15),
            _make_step(2, "CSK-48", 4.8, 3.0, 5.0, 500.0, True, 0.15, is_countersink=True),
            _make_step(3, "BODY-38B", 3.8, 10.0, 4.0, 600.0, True, 0.15),
            _make_step(4, "CSK-58", 5.8, 3.0, 6.0, 500.0, True, 0.15, is_countersink=True),
            _make_step(5, "BODY-38C", 3.8, 10.0, 4.0, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_10,
    )
    assert qc_interleaved.passed is False
    assert qc_interleaved.max_diameter_step_jump_mm_measured == 2.0
    assert qc_interleaved.failure_reasons == ("DIAMETER_STEP_JUMP_EXCEEDED",)
    assert guided_osteotomy_sequence_diagnostics(qc_interleaved)["overall_status"] == "FAIL"


def test_21_r2_p1_2_shallow_terminal_countersink_and_shallow_final_drill_rejected() -> None:
    t_10 = _default_thresholds(max_diameter_step_jump_mm=1.0)

    # P1-2(a): 2.0(10)->2.8(10)->CSK 3.8(1.0) -> apical body only 2.8 mm < 3.5 mm!
    qc_a = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            _make_step(2, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
            _make_step(3, "CSK-38", 3.8, 1.0, 4.0, 500.0, True, 0.15, is_countersink=True),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_10,
        site_id="IMP-P12A",
    )
    assert qc_a.passed is False
    assert qc_a.final_diameter_mm == 2.8
    assert qc_a.final_diameter_passed is False
    assert qc_a.failure_reasons == ("FINAL_DIAMETER_OUT_OF_RANGE",)
    assert guided_osteotomy_sequence_diagnostics(qc_a)["overall_status"] == "FAIL"

    # P1-2(b): Single-step [CSK 3.8(1.0)] -> no non-countersink body drill at all!
    qc_b = evaluate_guided_osteotomy_sequence_qc(
        (_make_step(1, "CSK-38", 3.8, 1.0, 4.0, 500.0, True, 0.15, is_countersink=True),),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_10,
        site_id="IMP-P12B",
    )
    assert qc_b.passed is False
    assert qc_b.final_diameter_mm is None
    assert qc_b.final_diameter_passed is False
    assert qc_b.failure_reasons == ("NON_MONOTONIC_DIAMETER", "FINAL_DIAMETER_OUT_OF_RANGE")
    diag_b = guided_osteotomy_sequence_diagnostics(qc_b)
    assert diag_b["overall_status"] == "FAIL"
    assert diag_b["sites"][0]["final_diameter_mm"] is None

    # P1-2(c): 2.0(10)->2.8(10)->FINAL 3.8(0.5) (non-countersink shallow final drill!)
    qc_c = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            _make_step(2, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
            _make_step(3, "FINAL-38", 3.8, 0.5, 4.0, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_10,
        site_id="IMP-P12C",
    )
    assert qc_c.passed is False
    assert qc_c.final_diameter_mm == 2.8
    assert qc_c.final_diameter_passed is False
    assert qc_c.failure_reasons == ("FINAL_DIAMETER_OUT_OF_RANGE",)
    assert guided_osteotomy_sequence_diagnostics(qc_c)["overall_status"] == "FAIL"

    # Bonus: Non-countersink shallow over-prep 4.8(4.0) after 3.8(10.0) -> FAIL
    qc_d = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            _make_step(2, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
            _make_step(3, "BODY-38", 3.8, 10.0, 4.0, 600.0, True, 0.15),
            _make_step(4, "OVER-48", 4.8, 4.0, 5.0, 500.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=t_10,
        site_id="IMP-P12D",
    )
    assert qc_d.passed is False
    assert qc_d.final_diameter_mm == 4.8
    assert qc_d.failure_reasons == ("FINAL_DIAMETER_OUT_OF_RANGE",)
    assert guided_osteotomy_sequence_diagnostics(qc_d)["overall_status"] == "FAIL"


def test_22_r2_p2_1_intervening_countersink_area_ratio_and_non_negative_annular_area() -> None:
    # 1) 2.0(10)->CSK 2.5(2.0)->3.5(10): body ratio (3.5^2 - 2.0^2)/3.5^2 = 8.25/12.25 = 33/49
    qc_ratio = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            _make_step(2, "CSK-25", 2.5, 2.0, 2.7, 600.0, True, 0.15, is_countersink=True),
            _make_step(3, "FINAL-35", 3.5, 10.0, 3.7, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=1.5),
        site_id="IMP-P21A",
    )
    assert qc_ratio.passed is True
    assert qc_ratio.max_diameter_step_jump_mm_measured == 1.5
    assert math.isclose(qc_ratio.max_area_removal_ratio_measured or 0.0, 33.0 / 49.0, rel_tol=1e-15)
    assert all(a >= 0.0 for a in qc_ratio.step_annular_areas_mm2)
    diag_r = guided_osteotomy_sequence_diagnostics(qc_ratio)
    assert diag_r["overall_status"] == "PASS"
    assert math.isclose(diag_r["max_area_removal_ratio_measured"], 33.0 / 49.0, rel_tol=1e-15)

    # 2) Valid mid-countersink 2.0->2.8->CSK 3.8(3)->3.5(10): step 3 annular area MUST be positive!
    qc_mid = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            _make_step(2, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
            _make_step(3, "CSK-38", 3.8, 3.0, 4.0, 500.0, True, 0.15, is_countersink=True),
            _make_step(4, "FINAL-35", 3.5, 10.0, 3.7, 500.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=1.0),
        site_id="IMP-P21B",
    )
    assert qc_mid.passed is True
    assert all(a >= 0.0 for a in qc_mid.step_annular_areas_mm2)
    exp_ann_3 = (math.pi / 4.0) * (3.5 ** 2 - 2.8 ** 2)
    assert math.isclose(qc_mid.step_annular_areas_mm2[3], exp_ann_3, rel_tol=1e-14)
    assert math.isclose(qc_mid.step_annular_areas_mm2[3] * 7.0, qc_mid.step_removed_volumes_mm3[3], rel_tol=1e-14)
    diag_m = guided_osteotomy_sequence_diagnostics(qc_mid)
    assert diag_m["overall_status"] == "PASS"
    assert all(a >= 0.0 for a in diag_m["sites"][0]["step_annular_areas_mm2"])


def test_23_r2_p2_2_review_graph_evil_str_keys_and_p3_1_duplicate_site_id() -> None:
    qc_46 = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
        site_id="IMP-46",
    )
    qc_46_copy = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
        site_id="IMP-46",
    )
    qc_47 = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
        site_id="IMP-47",
    )

    # P2-2: EvilStr keys in ReviewGraph.__dict__ ("a" or "_log_entries") rejected cleanly with 0 echo
    for evil_key_name in ("a", "_log_entries"):
        rg_bad = ReviewGraph()
        rg_bad.add(Artifact("implant", "plan"))
        d = object.__getattribute__(rg_bad, "__dict__")
        val = d.pop(evil_key_name)
        d[_EvilStr(evil_key_name)] = val
        with pytest.raises(DrillSequenceQCStepError) as exc_rg:
            guided_osteotomy_sequence_diagnostics(qc_46, review_graph=rg_bad)
        assert "NguyenVanA" not in str(exc_rg.value)

    # P2-2: EvilStr keys in Artifact.__dict__ ("state" or extra key) rejected cleanly with 0 echo
    rg_art_state = ReviewGraph()
    art1 = Artifact("implant", "plan")
    rg_art_state.add(art1)
    ad1 = object.__getattribute__(art1, "__dict__")
    st_val = ad1.pop("state")
    ad1[_EvilStr("state")] = st_val
    with pytest.raises(DrillSequenceQCStepError) as exc_as:
        guided_osteotomy_sequence_diagnostics(qc_46, review_graph=rg_art_state)
    assert "NguyenVanA" not in str(exc_as.value)

    rg_art_extra = ReviewGraph()
    art2 = Artifact("implant", "plan")
    rg_art_extra.add(art2)
    object.__getattribute__(art2, "__dict__")[_EvilStr("extra")] = 1
    with pytest.raises(DrillSequenceQCStepError) as exc_ae:
        guided_osteotomy_sequence_diagnostics(qc_46, review_graph=rg_art_extra)
    assert "NguyenVanA" not in str(exc_ae.value)

    # P3-1: Duplicate site_id rejected in multi-site diagnostics (same object & distinct objects)
    for dup_batch in ([qc_46, qc_46], (qc_46, qc_46_copy)):
        with pytest.raises(DrillSequenceQCStepError):
            guided_osteotomy_sequence_diagnostics(dup_batch)

    # Distinct site_ids PASS cleanly
    diag_pair = guided_osteotomy_sequence_diagnostics([qc_46, qc_47], case_tag="multi_distinct")
    assert diag_pair["overall_status"] == "PASS"
    assert diag_pair["site_count"] == 2


@pytest.mark.parametrize(("case_key", "fdi"), [("real_lower", 46), ("real_upper", 16)])
def test_24_r2_p3_2_real_lower_and_real_upper_bundle_qc_and_review_graph(
    case_key: str,
    fdi: int,
) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in environment")
    if not _HAS_PYDICOM:
        pytest.skip("pydicom not installed in minimal test runtime")

    from slicer.ImplantVN.ImplantVNLib.logic.real_sample import load_real_bundle

    bundle = load_real_bundle(bundle_root / case_key)
    assert bundle.case_key == case_key
    assert bundle.volume_data.ndim == 3
    assert all(dim > 0 for dim in bundle.volume_data.shape)
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    assert affine.shape == (4, 4)
    voxel_z_mm = float(np.linalg.norm(affine[:3, 2]))
    fov_z_mm = voxel_z_mm * float(bundle.volume_data.shape[0])
    assert math.isfinite(fov_z_mm) and fov_z_mm > 15.0

    # Standard 4-step progression + valid terminal coronal countersink site on real clinical bundle
    qc_std = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
        site_id=f"{case_key}_IMP_{fdi}",
    )
    qc_csk = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            _make_step(2, "TWIST-28", 2.8, 10.0, 3.0, 700.0, True, 0.15),
            _make_step(3, "FINAL-35", 3.5, 10.0, 3.7, 600.0, True, 0.15),
            _make_step(4, "CSK-42", 4.2, 2.5, 4.4, 500.0, True, 0.15, is_countersink=True),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
        site_id=f"{case_key}_IMP_{fdi}_CSK",
    )
    assert qc_std.passed is True
    assert qc_csk.passed is True
    assert qc_csk.final_diameter_mm == 3.5

    # ReviewGraph remains 100% immutable across chairside diagnostics
    rg = ReviewGraph()
    rg.add(Artifact("implant_plan", f"site_{fdi}"))
    snap_a = copy.deepcopy(rg.a)
    snap_log = copy.deepcopy(rg.log)

    diag = guided_osteotomy_sequence_diagnostics(
        [qc_std, qc_csk],
        case_tag=f"{case_key}_osteotomy_qc",
        review_graph=rg,
    )
    assert diag["overall_status"] == "PASS"
    assert diag["site_count"] == 2
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["review_graph_mutated"] is False
    assert rg.a == snap_a
    assert rg.log == snap_log
    validate_clean_nested_payload(diag)
    json.dumps(diag, allow_nan=False, ensure_ascii=False)

    # Adversarial full-depth CSK bypass fails closed on the same real case
    qc_bad = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "BODY-38A", 3.8, 10.0, 4.0, 600.0, True, 0.15),
            _make_step(2, "CSK-48", 4.8, 10.0, 5.0, 500.0, True, 0.15, is_countersink=True),
            _make_step(3, "BODY-38B", 3.8, 10.0, 4.0, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=1.0),
        site_id=f"{case_key}_IMP_{fdi}_BAD",
    )
    assert qc_bad.passed is False
    assert "NON_MONOTONIC_DIAMETER" in qc_bad.failure_reasons
    assert "FINAL_DIAMETER_OUT_OF_RANGE" in qc_bad.failure_reasons
    assert guided_osteotomy_sequence_diagnostics(qc_bad, review_graph=rg)["overall_status"] == "FAIL"
    assert rg.a == snap_a
    assert rg.log == snap_log


# =============================================================================
# 10. AUDIT-V2112R R3 regression proofs (per-slab jump/ratio & NFC/NFD site_id)
# =============================================================================


def test_25_r3_per_slab_jump_unpiloted_plunge_and_nfc_nfd_duplicate_site_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import unicodedata

    # 1) 1-bit flip of test_05 #3: shallow non-CS intermediate drill cannot hide 1.6 mm body jump!
    qc_flip = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            _make_step(2, "MID-30", 3.0, 2.0, 3.2, 600.0, True, 0.15, is_countersink=False),
            _make_step(3, "FINAL-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=1.0),
        site_id="IMP-R3A",
    )
    assert qc_flip.passed is False
    assert qc_flip.failure_reasons == ("DIAMETER_STEP_JUMP_EXCEEDED",)
    assert qc_flip.max_diameter_step_jump_mm_measured == 1.6
    assert math.isclose(qc_flip.max_area_removal_ratio_measured or 0.0, 8.96 / 12.96, rel_tol=1e-15)
    diag_flip = guided_osteotomy_sequence_diagnostics(qc_flip, case_tag="r3_flip")
    assert diag_flip["overall_status"] == "FAIL"
    assert diag_flip["blocking_reasons"] == ["DIAMETER_STEP_JUMP_EXCEEDED"]

    # 2) 6x jump bypass via five 0.1 mm dummy steps -> FAIL (max_jump=3.0, max_ratio=15/16=0.9375)
    qc_6x = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "PILOT-10", 1.0, 10.0, 1.2, 800.0, True, 0.15),
            _make_step(2, "SH-15", 1.5, 0.1, 1.7, 700.0, True, 0.15),
            _make_step(3, "SH-20", 2.0, 0.1, 2.2, 700.0, True, 0.15),
            _make_step(4, "SH-25", 2.5, 0.1, 2.7, 700.0, True, 0.15),
            _make_step(5, "SH-30", 3.0, 0.1, 3.2, 700.0, True, 0.15),
            _make_step(6, "SH-35", 3.5, 0.1, 3.7, 700.0, True, 0.15),
            _make_step(7, "FINAL-40", 4.0, 10.0, 4.2, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=0.5),
        site_id="IMP-R3B",
    )
    assert qc_6x.passed is False
    assert qc_6x.failure_reasons == ("DIAMETER_STEP_JUMP_EXCEEDED",)
    assert qc_6x.max_diameter_step_jump_mm_measured == 3.0
    assert qc_6x.max_area_removal_ratio_measured == 0.9375
    assert guided_osteotomy_sequence_diagnostics(qc_6x)["overall_status"] == "FAIL"

    # 3) Unpiloted bone plunge: 2.0(1.0)->2.8(1.0)->3.6(10.0) (max_jump=0.8) -> FAIL
    qc_plunge = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "PILOT-20", 2.0, 1.0, 2.2, 800.0, True, 0.15),
            _make_step(2, "SH-28", 2.8, 1.0, 3.0, 700.0, True, 0.15),
            _make_step(3, "FINAL-36", 3.6, 10.0, 3.8, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=0.8),
        site_id="IMP-R3C",
    )
    assert qc_plunge.passed is False
    assert qc_plunge.failure_reasons == ("DIAMETER_STEP_JUMP_EXCEEDED",)
    assert qc_plunge.max_diameter_step_jump_mm_measured == 3.6
    assert qc_plunge.max_area_removal_ratio_measured == 1.0
    assert guided_osteotomy_sequence_diagnostics(qc_plunge)["overall_status"] == "FAIL"

    # 4) P2-1 flip: shallow non-CS 2.5(2.0) between 2.0(10) and 3.5(10) reports exact body ratio 33/49
    qc_ratio = evaluate_guided_osteotomy_sequence_qc(
        (
            _make_step(1, "PILOT-20", 2.0, 10.0, 2.2, 800.0, True, 0.15),
            _make_step(2, "MID-25", 2.5, 2.0, 2.7, 600.0, True, 0.15, is_countersink=False),
            _make_step(3, "FINAL-35", 3.5, 10.0, 3.7, 600.0, True, 0.15),
        ),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.0,
        thresholds=_default_thresholds(max_diameter_step_jump_mm=1.5),
        site_id="IMP-R3D",
    )
    assert qc_ratio.passed is True
    assert qc_ratio.max_diameter_step_jump_mm_measured == 1.5
    assert math.isclose(qc_ratio.max_area_removal_ratio_measured or 0.0, 33.0 / 49.0, rel_tol=1e-15)
    diag_r = guided_osteotomy_sequence_diagnostics(qc_ratio)
    assert diag_r["overall_status"] == "PASS"
    assert math.isclose(diag_r["max_area_removal_ratio_measured"], 33.0 / 49.0, rel_tol=1e-15)

    # 5) P3-1: Unicode NFC vs NFD visually identical Vietnamese site_id rejected (even if monkeypatched)
    s_nfc = unicodedata.normalize("NFC", "răng_46")
    s_nfd = unicodedata.normalize("NFD", "răng_46")
    assert s_nfc != s_nfd
    qc_nfc = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
        site_id=s_nfc,
    )
    qc_nfd = evaluate_guided_osteotomy_sequence_qc(
        _valid_4_step_sequence(),
        planned_implant_diameter_mm=4.0,
        planned_implant_length_mm=10.0,
        max_apical_overdrill_allowance_mm=0.5,
        thresholds=_default_thresholds(),
        site_id=s_nfd,
    )
    with pytest.raises(DrillSequenceQCStepError):
        guided_osteotomy_sequence_diagnostics([qc_nfc, qc_nfd])

    # Under an identity-normalize monkeypatch the NFD twin is no longer a guard-clean identifier
    # (V2-105 hardened guard rejects early with FORBIDDEN_UNICODE_CATEGORY); either fail-closed path is
    # acceptable but it must NEVER succeed and never echo the site_id.
    monkeypatch.setattr(unicodedata, "normalize", lambda form, s: s)
    with pytest.raises((DrillSequenceQCStepError, PhiF06GuardError)) as exc_mp:
        guided_osteotomy_sequence_diagnostics([qc_nfc, qc_nfd])
    assert s_nfc not in str(exc_mp.value) and s_nfd not in str(exc_mp.value)
