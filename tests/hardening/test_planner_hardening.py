"""Adversarial hardening test suite for ivn.planner + ivn.decision.adapter + ivn.decision.decide (WP A5-05H).

100% SYNTHETIC — NO patient data.
All numeric clinical parameters below (``THAM_SO_MO``) are synthetic test values ONLY.

Adversarial axes covered:
1. Strongly anisotropic spacing ((0.15, 0.25, 1.0) mm and (1.0, 0.2, 0.3) mm) on R46 & R16.
2. Oblique 3D rotated right-handed affines (Euler (28 deg, -35 deg, 52 deg) + shifted origin) & SE(3) invariance.
3. Implant near / flush inside / breaching FOV boundary by 0.1 mm (fail-closed None & decide rejection).
4. Touching / overlapping critical structures (sinus + canal overlap, interior_overlap inside implant).
5. Catalog & price-catalog edge cases (len==1, duplicate/invalid/non-catalog refs, expired catalog, duplicate graft billing).
6. All candidates infeasible in ``decide`` (hard constraints, None required metrics, None/NaN objective metrics).
7. Hostile config / input fuzzing (NaN, Inf, -Inf, bool, np.bool_, np.array(True), str, negative/zero thresholds,
   empty/duplicate metric_names, mandibular FDI + sinus_lift_*, AI reviewer names, None/empty/bare/shifted masks).
8. Direct planner <-> adapter equivalence matrix across diverse R46 & R16 poses + identical ``decide`` outcomes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ivn.catalog import CatalogError, load_catalog
from ivn.cost import CostError, GRAFT_ITEM_KEY, graft_units
from ivn.decision import (
    Candidate,
    Constraint,
    DecisionConfig,
    DecisionError,
    ImplantPlan,
    Objective,
    decide,
)
from ivn.decision.adapter import (
    AdapterError,
    AdapterMeasurementConfig,
    build_candidate,
)
from ivn.geom import phantom as P
from ivn.geom import phantom_sinus as PS
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.geometry import (
    Implant,
    clearance_to_structure,
    rasterize_occupancy,
    width_profile,
)
from ivn.geom.grid import GeometryError, LabelMap
from ivn.planner import (
    AnatomyMasks,
    CatalogMetadata,
    CostInputs,
    GraftScenario,
    MeasurementConfig,
    PlannerConfig,
    PlannerError,
    PlannerInput,
    ProstheticTarget,
    SearchGridConfig,
    plan_candidates,
    plan_with_diagnostics,
)

# THAM_SO_MO — synthetic test parameters ONLY (NOT clinical thresholds).
SYNTH_REVIEWER = "SYNTHETIC-REVIEWER-1"
SYNTH_MIN_WALL_MM = 1.5
SYNTH_ERROR_BUDGET_MM = 1.0
SYNTH_TODAY_ISO = "2026-12-05"
PARITY_TOL = 1e-6

SYNTH_PRICE_CATALOG: dict[str, Any] = {
    "version": "SYNTH-HARDEN-2026-12",
    "currency": "VND",
    "valid_from": "2026-12-01",
    "valid_to": "2026-12-31",
    "items": {
        "fixture_std": 12_000_000,
        "fixture_short": 14_000_000,
        "fixture_narrow": 11_000_000,
        "abutment": 3_000_000,
        "crown_zirconia": 5_000_000,
        GRAFT_ITEM_KEY: 2_500_000,
        "membrane": 3_500_000,
        "sinus_lift_closed": 6_000_000,
        "sinus_lift_open": 10_000_000,
    },
}

SHARED_PARITY_METRICS: tuple[str, ...] = (
    "clearance_canal_mm",
    "clearance_canal_effective_mm",
    "collision_canal",
    "clearance_sinus_mm",
    "clearance_sinus_effective_mm",
    "collision_sinus",
    "clearance_root_mm",
    "clearance_root_effective_mm",
    "collision_root",
    "residual_bone_height_mm",
    "min_ridge_width_mm",
    "max_width_deficit_mm",
    "planned_graft_volume_mm3",
    "sinus_lift_mm",
    "prosthetic_angle_deg",
    "platform_offset_mm",
    "intervention_level",
    "estimated_cost_vnd",
    "cost_has_uncertain_components",
    "in_catalog",
    "discretization_uncertainty_mm",
)


# ---------------------------------------------------------------------------
# Deterministic synthetic geometry & test-harness helpers
# ---------------------------------------------------------------------------


def _euler_zyx_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Right-handed 3D rotation matrix R = Rz(rz) @ Ry(ry) @ Rx(rx) with det(R) == +1."""
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = rz_m @ ry_m @ rx_m
    assert abs(float(np.linalg.det(rot)) - 1.0) < 1e-12
    return rot


def _sampling_depths(length_mm: float, step_mm: float = 1.0) -> tuple[float, ...]:
    n_depth = int(math.floor(length_mm / step_mm))
    depths = [i * step_mm for i in range(n_depth + 1) if i * step_mm < length_mm - 1e-9]
    depths.append(float(length_mm))
    return tuple(depths)


def _make_catalog_item(
    ref: str = "SYNTH-4.0x10.0",
    *,
    diameter_mm: float = 4.0,
    length_mm: float = 10.0,
    kind: str = "standard",
    price_item_key: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        manufacturer="SYNTHETIC_MFG",
        model="SYNTH-Hardening",
        ref=ref,
        diameter_mm=diameter_mm,
        length_mm=length_mm,
        kind=kind,
        price_item_key=price_item_key,
    )


def _make_catalog_meta(catalog_id: str = "SYNTH-HARDEN-CAT") -> CatalogMetadata:
    return CatalogMetadata(
        catalog_id=catalog_id,
        version="2026.1-synth",
        approved_by=SYNTH_REVIEWER,
        source="synthetic-hardening",
    )


def _make_meas_cfg(
    *,
    min_wall_mm: float = SYNTH_MIN_WALL_MM,
    error_budget_mm: float = SYNTH_ERROR_BUDGET_MM,
    roi_padding_mm: float = 15.0,
) -> MeasurementConfig:
    return MeasurementConfig(
        config_version="MEAS-HARDEN-1",
        approved_by=SYNTH_REVIEWER,
        min_wall_mm=min_wall_mm,
        error_budget_mm=error_budget_mm,
        roi_padding_mm=roi_padding_mm,
    )


def _assert_metric_parity(actual: object, expected: object, label: str, *, tol: float = PARITY_TOL) -> None:
    assert not isinstance(actual, np.generic), f"{label}: adapter leaked numpy scalar {type(actual)}"
    assert not isinstance(expected, np.generic), f"{label}: planner leaked numpy scalar {type(expected)}"
    if expected is None:
        assert actual is None, f"{label}: expected None, got {actual!r}"
    elif isinstance(expected, bool):
        assert type(actual) is bool and actual is expected, f"{label}: adapter={actual!r} != planner={expected!r}"
    elif isinstance(expected, int):
        assert type(actual) is int and actual == expected, f"{label}: adapter={actual!r} != planner={expected!r}"
    else:
        assert isinstance(actual, float) and math.isfinite(actual), f"{label}: expected finite float, got {actual!r}"
        assert actual == pytest.approx(expected, abs=tol), f"{label}: adapter={actual!r} != planner={expected!r}"


def _assert_decide_parity(res_planner, res_adapter) -> None:
    assert res_adapter.pareto == res_planner.pareto
    assert res_adapter.fronts == res_planner.fronts
    assert res_adapter.presented == res_planner.presented
    assert res_adapter.no_feasible == res_planner.no_feasible
    assert set(res_adapter.rejected.keys()) == set(res_planner.rejected.keys())
    assert res_adapter.dominated_by == res_planner.dominated_by


def _build_r46_analytic_volume(
    spacing: tuple[float, float, float],
    *,
    rot: np.ndarray | None = None,
    shift_lps: tuple[float, float, float] = (0.0, 0.0, 0.0),
    box_lo: tuple[float, float, float] = (-16.0, -16.0, -44.0),
    box_hi: tuple[float, float, float] = (16.0, 16.0, -16.0),
) -> dict[str, Any]:
    """Build synthetic R46 mandible volume with arbitrary anisotropic spacing & SE(3) rigid affine."""
    r_mat = np.eye(3, dtype=np.float64) if rot is None else np.asarray(rot, dtype=np.float64)
    shift = np.asarray(shift_lps, dtype=np.float64)
    lo = np.asarray(box_lo, dtype=np.float64)
    hi = np.asarray(box_hi, dtype=np.float64)
    sx, sy, sz = (float(s) for s in spacing)

    ni = int(round((hi[0] - lo[0]) / sx)) + 1
    nj = int(round((hi[1] - lo[1]) / sy)) + 1
    nk = int(round((hi[2] - lo[2]) / sz)) + 1
    shape = (nk, nj, ni)

    aff = np.eye(4, dtype=np.float64)
    aff[:3, 0] = r_mat[:, 0] * sx
    aff[:3, 1] = r_mat[:, 1] * sy
    aff[:3, 2] = r_mat[:, 2] * sz
    aff[:3, 3] = r_mat @ lo + shift

    # Evaluate analytic R46 geometry in the phantom's local frame (exact rigid transform under SE(3)).
    k_g, j_g, i_g = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    x_loc = lo[0] + i_g * sx
    y_loc = lo[1] + j_g * sy
    z_loc = lo[2] + k_g * sz

    bone_arr = P.bone_fn(x_loc, y_loc, z_loc)
    canal_arr = P.canal_fn(x_loc, y_loc, z_loc)
    roots_arr = (
        (((x_loc ** 2) + ((y_loc - 7.0) ** 2) <= 2.0 ** 2) | ((x_loc ** 2) + ((y_loc + 7.0) ** 2) <= 2.0 ** 2))
        & (z_loc >= -35.0)
        & (z_loc <= P.CREST_Z)
    )
    graft_arr = P.graft_region_fn(x_loc, y_loc, z_loc)
    target_bool = bone_arr | graft_arr

    vol = Volume(
        data=np.zeros(shape, dtype=np.float32),
        affine=aff,
        spacing=(sx, sy, sz),
        series_uid=f"SYNTH-R46-{sx:.2f}-{sy:.2f}-{sz:.2f}",
        provenance={"frame": "CBCT_LPS"},
    )

    def _xform_pt(pt: tuple[float, float, float]) -> tuple[float, float, float]:
        out = r_mat @ np.asarray(pt, dtype=np.float64) + shift
        return (float(out[0]), float(out[1]), float(out[2]))

    def _xform_vec(vec: tuple[float, float, float]) -> tuple[float, float, float]:
        out = r_mat @ np.asarray(vec, dtype=np.float64)
        return (float(out[0]), float(out[1]), float(out[2]))

    return {
        "vol": vol,
        "bone_lm": LabelMap.from_volume(bone_arr, vol),
        "canal_lm": LabelMap.from_volume(canal_arr, vol),
        "roots_lm": LabelMap.from_volume(roots_arr, vol),
        "target_lm": LabelMap.from_volume(target_bool, vol),
        "platform_lps": _xform_pt((0.0, 0.0, P.CREST_Z)),
        "axis_lps": _xform_vec((0.0, 0.0, -1.0)),
        "bl_dir_lps": _xform_vec((1.0, 0.0, 0.0)),
        "rot": r_mat,
        "shift": shift,
    }


def _build_r16_analytic_volume(
    spacing: tuple[float, float, float],
    *,
    mucosa_thickness_mm: float = 4.0,
    rot: np.ndarray | None = None,
    shift_lps: tuple[float, float, float] = (0.0, 0.0, 0.0),
    box_lo: tuple[float, float, float] = (-16.0, -16.0, -2.1),
    box_hi: tuple[float, float, float] = (16.0, 16.0, 30.9),
) -> dict[str, Any]:
    """Build synthetic R16 maxillary sinus volume with arbitrary anisotropic spacing & SE(3) rigid affine."""
    r_mat = np.eye(3, dtype=np.float64) if rot is None else np.asarray(rot, dtype=np.float64)
    shift = np.asarray(shift_lps, dtype=np.float64)
    lo = np.asarray(box_lo, dtype=np.float64)
    hi = np.asarray(box_hi, dtype=np.float64)
    sx, sy, sz = (float(s) for s in spacing)

    ni = int(round((hi[0] - lo[0]) / sx)) + 1
    nj = int(round((hi[1] - lo[1]) / sy)) + 1
    nk = int(round((hi[2] - lo[2]) / sz)) + 1
    shape = (nk, nj, ni)

    aff = np.eye(4, dtype=np.float64)
    aff[:3, 0] = r_mat[:, 0] * sx
    aff[:3, 1] = r_mat[:, 1] * sy
    aff[:3, 2] = r_mat[:, 2] * sz
    aff[:3, 3] = r_mat @ lo + shift

    k_g, j_g, i_g = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    x_loc = lo[0] + i_g * sx
    y_loc = lo[1] + j_g * sy
    z_loc = lo[2] + k_g * sz

    bone_arr = PS.bone_fn(x_loc, y_loc, z_loc)
    air_arr = PS.air_fn(x_loc, y_loc, z_loc, mucosa_thickness_mm=mucosa_thickness_mm)
    mucosa_arr = PS.mucosa_fn(x_loc, y_loc, z_loc, mucosa_thickness_mm=mucosa_thickness_mm)
    lift_box = (
        (np.abs(x_loc) <= 4.0)
        & (np.abs(y_loc) <= 4.0)
        & (z_loc >= PS.SINUS_FLOOR_Z)
        & (z_loc <= PS.SINUS_FLOOR_Z + 4.0)
    )
    target_lift = bone_arr | lift_box

    vol = Volume(
        data=np.zeros(shape, dtype=np.float32),
        affine=aff,
        spacing=(sx, sy, sz),
        series_uid=f"SYNTH-R16-{sx:.2f}-{sy:.2f}-{sz:.2f}",
        provenance={"frame": "CBCT_LPS"},
    )

    def _xform_pt(pt: tuple[float, float, float]) -> tuple[float, float, float]:
        out = r_mat @ np.asarray(pt, dtype=np.float64) + shift
        return (float(out[0]), float(out[1]), float(out[2]))

    def _xform_vec(vec: tuple[float, float, float]) -> tuple[float, float, float]:
        out = r_mat @ np.asarray(vec, dtype=np.float64)
        return (float(out[0]), float(out[1]), float(out[2]))

    return {
        "vol": vol,
        "bone_lm": LabelMap.from_volume(bone_arr, vol),
        "air_lm": LabelMap.from_volume(air_arr, vol),
        "mucosa_lm": LabelMap.from_volume(mucosa_arr, vol),
        "target_lift_lm": LabelMap.from_volume(target_lift, vol),
        "platform_lps": _xform_pt((0.0, 0.0, PS.CREST_Z + 0.3)),
        "crest_lps": _xform_pt(PS.SITE_LPS),
        "axis_lps": _xform_vec(PS.AXIS_LPS),
        "bl_dir_lps": _xform_vec((1.0, 0.0, 0.0)),
        "rot": r_mat,
        "shift": shift,
    }


def _adapter_mirror_candidates(
    planner_cands: list[Candidate],
    *,
    vol: Volume,
    masks_base: dict[str, Any],
    prosthetic: ProstheticTarget,
    meas: MeasurementConfig,
    metric_names: tuple[str, ...] = SHARED_PARITY_METRICS,
    target_bone_by_graft: dict[str, Any] | None = None,
    graft_roi: LabelMap | None = None,
    adapter_cost_inputs: dict[str, Any] | None = None,
) -> list[Candidate]:
    """Re-measure every planner candidate through ``ivn.decision.adapter.build_candidate``."""
    out: list[Candidate] = []
    target_map = target_bone_by_graft or {}
    for pc in planner_cands:
        acfg = AdapterMeasurementConfig(
            error_budget_mm=meas.error_budget_mm,
            min_wall_mm=meas.min_wall_mm,
            bl_dir_lps=prosthetic.buccolingual_dir_lps,
            depths_mm=_sampling_depths(pc.plan.length_mm, meas.depth_sample_step_mm),
        )
        m_arg = dict(masks_base)
        if pc.plan.graft_type != "none" and pc.plan.graft_type in target_map:
            m_arg["target_bone"] = target_map[pc.plan.graft_type]
        if pc.plan.graft_type != "none" and graft_roi is not None:
            m_arg["graft_roi"] = graft_roi
        ac = build_candidate(
            pc.id,
            pc.plan,
            vol,
            m_arg,
            metric_names=metric_names,
            config=acfg,
            cost_inputs=adapter_cost_inputs,
            ideal_axis_lps=prosthetic.ideal_axis_lps,
            ideal_entry_lps=prosthetic.ideal_platform_lps,
            site_fdi=prosthetic.site_fdi,
        )
        out.append(ac)
    return out


# ---------------------------------------------------------------------------
# Compact reusable module-scoped fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def compact_r46() -> dict[str, Any]:
    return _build_r46_analytic_volume((0.5, 0.5, 0.5))


@pytest.fixture(scope="module")
def compact_r16() -> dict[str, Any]:
    return _build_r16_analytic_volume((0.5, 0.5, 0.5), mucosa_thickness_mm=4.0)


# ===========================================================================
# AXIS 1: Strongly Anisotropic Spacing on R46 & R16
# ===========================================================================


@pytest.mark.parametrize("spacing", [(0.15, 0.25, 1.0), (1.0, 0.2, 0.3)], ids=["0.15x0.25x1.0", "1.0x0.2x0.3"])
def test_anisotropic_r46_planner_adapter_full_metric_parity(spacing: tuple[float, float, float]) -> None:
    """R46 under strongly anisotropic spacing: planner <-> adapter <= 1e-6 parity & exact discretization."""
    env = _build_r46_analytic_volume(spacing)
    vol = env["vol"]
    prosthetic = ProstheticTarget(
        site_fdi=46,
        ideal_platform_lps=env["platform_lps"],
        ideal_axis_lps=env["axis_lps"],
        buccolingual_dir_lps=env["bl_dir_lps"],
    )
    meas = _make_meas_cfg()
    grid = SearchGridConfig(
        apical_offsets_mm=(0.0, 1.0, 6.5),
        buccolingual_offsets_mm=(0.0, 0.6),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0, 12.0),
        tilt_azimuths_deg=(35.0,),
        max_candidates=100,
    )
    items = [_make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0, kind="standard")]
    planner_cost = CostInputs(
        price_catalog=SYNTH_PRICE_CATALOG,
        today_iso=SYNTH_TODAY_ISO,
        base_items=("abutment", "crown_zirconia"),
        graft_items_by_type={"gbr": ("membrane",)},
        implant_item_key_by_ref={"SYNTH-4.0x10.0": "fixture_std"},
    )
    adapter_cost = {
        "price_catalog": SYNTH_PRICE_CATALOG,
        "today_iso": SYNTH_TODAY_ISO,
        "base_items": ("abutment", "crown_zirconia"),
        "items_by_catalog_ref": {"SYNTH-4.0x10.0": ("fixture_std",)},
        "graft_items_by_type": {"gbr": ("membrane",)},
    }
    pin = PlannerInput(
        case_ref="ANISO-R46",
        volume=vol,
        masks=AnatomyMasks(bone=env["bone_lm"], mandibular_canal=env["canal_lm"], adjacent_roots=env["roots_lm"]),
        prosthetic=prosthetic,
        catalog=items,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid, measurement=meas, cost_inputs=planner_cost),
        graft_scenarios=(GraftScenario("gbr", SYNTH_REVIEWER, target_bone=env["target_lm"]),),
    )
    pcands = plan_candidates(pin)
    acands = _adapter_mirror_candidates(
        pcands,
        vol=vol,
        masks_base={"bone": env["bone_lm"], "mandibular_canal": env["canal_lm"], "adjacent_roots": env["roots_lm"]},
        prosthetic=prosthetic,
        meas=meas,
        target_bone_by_graft={"gbr": env["target_lm"]},
        adapter_cost_inputs=adapter_cost,
    )
    assert len(pcands) == 24
    expected_disc = 0.5 * max(spacing)
    for pc, ac in zip(pcands, acands):
        for key in SHARED_PARITY_METRICS:
            if pc.plan.graft_type == "gbr" and key in ("min_ridge_width_mm", "max_width_deficit_mm"):
                continue
            _assert_metric_parity(ac.metrics[key], pc.metrics[key], f"{pc.id}.{key}")
        _assert_metric_parity(ac.plan.graft_volume_mm3, pc.plan.graft_volume_mm3, f"{pc.id}.plan.gv")
        assert pc.metrics["discretization_uncertainty_mm"] == pytest.approx(expected_disc, abs=1e-6)
        assert ac.metrics["discretization_uncertainty_mm"] == pytest.approx(expected_disc, abs=1e-6)

    # Analytic sanity check on canonical vertical crestal pose (p0000, non-graft).
    p0 = pcands[0]
    assert p0.metrics["clearance_canal_mm"] == pytest.approx(P.GT_CLEARANCE_MM, abs=expected_disc + 0.15)
    assert p0.metrics["collision_canal"] is False


@pytest.mark.parametrize("spacing", [(0.15, 0.25, 1.0), (1.0, 0.2, 0.3)], ids=["0.15x0.25x1.0", "1.0x0.2x0.3"])
def test_anisotropic_r16_planner_adapter_full_metric_parity(spacing: tuple[float, float, float]) -> None:
    """R16 with 4 mm thickened mucosa under strongly anisotropic spacing: exact parity & mucosa exclusion."""
    env = _build_r16_analytic_volume(spacing, mucosa_thickness_mm=4.0)
    vol = env["vol"]
    prosthetic = ProstheticTarget(
        site_fdi=16,
        ideal_platform_lps=env["platform_lps"],
        ideal_axis_lps=env["axis_lps"],
        buccolingual_dir_lps=env["bl_dir_lps"],
    )
    meas = _make_meas_cfg()
    grid = SearchGridConfig(
        apical_offsets_mm=(0.0, 1.0),
        buccolingual_offsets_mm=(0.0,),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0, 12.0),
        tilt_azimuths_deg=(30.0,),
        max_candidates=60,
    )
    items = [
        _make_catalog_item("SYNTH-4.0x4.0-SHORT", diameter_mm=4.0, length_mm=4.0, kind="short"),
        _make_catalog_item("SYNTH-4.0x8.0-STD", diameter_mm=4.0, length_mm=8.0, kind="standard"),
    ]
    planner_cost = CostInputs(
        price_catalog=SYNTH_PRICE_CATALOG,
        today_iso=SYNTH_TODAY_ISO,
        base_items=("abutment", "crown_zirconia"),
        graft_items_by_type={"sinus_lift_crestal": ("sinus_lift_closed",)},
        implant_item_key_by_ref={
            "SYNTH-4.0x4.0-SHORT": "fixture_short",
            "SYNTH-4.0x8.0-STD": "fixture_std",
        },
    )
    adapter_cost = {
        "price_catalog": SYNTH_PRICE_CATALOG,
        "today_iso": SYNTH_TODAY_ISO,
        "base_items": ("abutment", "crown_zirconia"),
        "items_by_catalog_ref": {
            "SYNTH-4.0x4.0-SHORT": ("fixture_short",),
            "SYNTH-4.0x8.0-STD": ("fixture_std",),
        },
        "graft_items_by_type": {"sinus_lift_crestal": ("sinus_lift_closed",)},
    }
    pin = PlannerInput(
        case_ref="ANISO-R16",
        volume=vol,
        masks=AnatomyMasks(
            bone=env["bone_lm"],
            maxillary_sinus=env["air_lm"],
            sinus_mucosa=env["mucosa_lm"],
        ),
        prosthetic=prosthetic,
        catalog=items,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid, measurement=meas, cost_inputs=planner_cost),
        graft_scenarios=(GraftScenario("sinus_lift_crestal", SYNTH_REVIEWER, target_bone=env["target_lift_lm"]),),
    )
    pcands = plan_candidates(pin)
    acands = _adapter_mirror_candidates(
        pcands,
        vol=vol,
        masks_base={"bone": env["bone_lm"], "maxillary_sinus": env["air_lm"]},
        prosthetic=prosthetic,
        meas=meas,
        target_bone_by_graft={"sinus_lift_crestal": env["target_lift_lm"]},
        adapter_cost_inputs=adapter_cost,
    )
    assert len(pcands) == 16
    expected_disc = 0.5 * max(spacing)
    for pc, ac in zip(pcands, acands):
        for key in SHARED_PARITY_METRICS:
            if pc.plan.graft_type != "none" and key in ("min_ridge_width_mm", "max_width_deficit_mm"):
                continue
            _assert_metric_parity(ac.metrics[key], pc.metrics[key], f"{pc.id}.{key}")
        assert pc.metrics["discretization_uncertainty_mm"] == pytest.approx(expected_disc, abs=1e-6)
        rbh = pc.metrics["residual_bone_height_mm"]
        assert rbh is not None
        # RBH must stay near bony floor (5.0 mm), NEVER including 4.0 mm mucosa (~9.0 mm).
        assert abs(rbh - PS.GT_RBH_MM) <= expected_disc + 0.65
        assert abs(rbh - (PS.GT_RBH_MM + 4.0)) > 2.5


def test_anisotropic_far_structure_small_roi_padding_matches_exact_edt() -> None:
    """Strongly anisotropic (0.15, 0.25, 1.0) with tiny roi_padding_mm forces EDT fallback with 0 drift."""
    env = _build_r46_analytic_volume((0.15, 0.25, 1.0))
    vol = env["vol"]
    prosthetic = ProstheticTarget(46, env["platform_lps"], env["axis_lps"], env["bl_dir_lps"])
    # Small roi_padding_mm=1.0 puts canal (4.75 mm below apex) & roots outside initial ROI padding.
    meas = _make_meas_cfg(roi_padding_mm=1.0)
    grid = SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10)
    pin = PlannerInput(
        case_ref="ANISO-FAR-ROI",
        volume=vol,
        masks=AnatomyMasks(bone=env["bone_lm"], mandibular_canal=env["canal_lm"], adjacent_roots=env["roots_lm"]),
        prosthetic=prosthetic,
        catalog=[_make_catalog_item("SYNTH-4.0x8.5", diameter_mm=4.0, length_mm=8.5)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid, measurement=meas),
    )
    pc = plan_candidates(pin)[0]
    ac = _adapter_mirror_candidates(
        [pc],
        vol=vol,
        masks_base={"bone": env["bone_lm"], "mandibular_canal": env["canal_lm"], "adjacent_roots": env["roots_lm"]},
        prosthetic=prosthetic,
        meas=meas,
    )[0]
    imp = Implant(pc.plan.platform_lps, pc.plan.apex_lps, pc.plan.diameter_mm, pc.plan.catalog_ref)
    gt_canal = clearance_to_structure(
        imp, env["canal_lm"], vol, error_budget_mm=meas.error_budget_mm, structure_name="mandibular_canal"
    )
    _assert_metric_parity(pc.metrics["clearance_canal_mm"], float(gt_canal["value_mm"]), "planner vs core")
    _assert_metric_parity(ac.metrics["clearance_canal_mm"], pc.metrics["clearance_canal_mm"], "adapter vs planner")
    _assert_metric_parity(ac.metrics["clearance_root_mm"], pc.metrics["clearance_root_mm"], "root adapter vs planner")


def test_anisotropic_decide_parity_r46_and_r16() -> None:
    """Decision Engine yields identical Pareto & rejection outcomes from planner and adapter on anisotropic grids."""
    env46 = _build_r46_analytic_volume((0.15, 0.25, 1.0))
    prost46 = ProstheticTarget(46, env46["platform_lps"], env46["axis_lps"], env46["bl_dir_lps"])
    meas = _make_meas_cfg()
    grid46 = SearchGridConfig((0.0, 2.0, 6.5), (0.0,), (0.0,), (0.0, 10.0), (0.0,), max_candidates=50)
    pin46 = PlannerInput(
        case_ref="ANISO-DECIDE-46",
        volume=env46["vol"],
        masks=AnatomyMasks(bone=env46["bone_lm"], mandibular_canal=env46["canal_lm"]),
        prosthetic=prost46,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid46, measurement=meas),
    )
    pc46 = plan_candidates(pin46)
    ac46 = _adapter_mirror_candidates(
        pc46,
        vol=env46["vol"],
        masks_base={"bone": env46["bone_lm"], "mandibular_canal": env46["canal_lm"]},
        prosthetic=prost46,
        meas=meas,
    )
    dcfg46 = DecisionConfig(
        version="ANISO-DE-46",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-CANAL", "clearance_canal_effective_mm", ">=", 1.0, "synthetic-test"),
            Constraint("C-COL", "collision_canal", "==", False, "synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, "synthetic-test"),
        ),
        objectives=(
            Objective("clearance_canal_mm", "max"),
            Objective("prosthetic_angle_deg", "min"),
            Objective("platform_offset_mm", "min"),
        ),
    )
    res_p46 = decide(pc46, dcfg46)
    res_a46 = decide(ac46, dcfg46)
    _assert_decide_parity(res_p46, res_a46)
    assert len(res_p46.pareto) >= 1 and len(res_p46.rejected) >= 1


# ===========================================================================
# AXIS 2: Oblique 3D Rotated Right-Handed Affines & SE(3) Invariance
# ===========================================================================


def test_oblique_se3_r46_planner_adapter_parity_and_invariance() -> None:
    """Euler (28 deg, -35 deg, 52 deg) + shift (+150, -90, +45) mm: <= 1e-6 parity & SE(3) metric invariance."""
    spacing = (0.4, 0.3, 0.5)
    rot = _euler_zyx_matrix(28.0, -35.0, 52.0)
    shift = (150.0, -90.0, 45.0)
    ref = _build_r46_analytic_volume(spacing)
    obq = _build_r46_analytic_volume(spacing, rot=rot, shift_lps=shift)

    meas = _make_meas_cfg()
    grid = SearchGridConfig((0.0, 1.0, 6.5), (0.0, 0.5), (0.0,), (0.0, 12.0), (40.0,), max_candidates=80)
    items = [_make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0)]

    def _run(env: dict[str, Any], tag: str):
        prost = ProstheticTarget(46, env["platform_lps"], env["axis_lps"], env["bl_dir_lps"])
        pin = PlannerInput(
            case_ref=tag,
            volume=env["vol"],
            masks=AnatomyMasks(bone=env["bone_lm"], mandibular_canal=env["canal_lm"], adjacent_roots=env["roots_lm"]),
            prosthetic=prost,
            catalog=items,
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid, measurement=meas),
            graft_scenarios=(GraftScenario("gbr", SYNTH_REVIEWER, target_bone=env["target_lm"]),),
        )
        pc = plan_candidates(pin)
        ac = _adapter_mirror_candidates(
            pc,
            vol=env["vol"],
            masks_base={"bone": env["bone_lm"], "mandibular_canal": env["canal_lm"], "adjacent_roots": env["roots_lm"]},
            prosthetic=prost,
            meas=meas,
            target_bone_by_graft={"gbr": env["target_lm"]},
        )
        return pc, ac

    pc_ref, ac_ref = _run(ref, "SE3-R46-REF")
    pc_obq, ac_obq = _run(obq, "SE3-R46-OBQ")
    assert len(pc_obq) == 24

    # 1. Exact planner <-> adapter parity on oblique volume.
    for pc, ac in zip(pc_obq, ac_obq):
        for key in SHARED_PARITY_METRICS:
            if pc.plan.graft_type == "gbr" and key in ("min_ridge_width_mm", "max_width_deficit_mm"):
                continue
            _assert_metric_parity(ac.metrics[key], pc.metrics[key], f"obq.{pc.id}.{key}")

    # 2. SE(3) metric invariance between canonical frame and rotated+shifted frame.
    for c_ref, c_obq in zip(pc_ref, pc_obq):
        assert c_obq.metrics["collision_canal"] is c_ref.metrics["collision_canal"]
        assert c_obq.metrics["collision_root"] is c_ref.metrics["collision_root"]
        # Surface ring discretization chord error <= 0.01 mm; ray step discretization <= 0.06 mm.
        assert c_obq.metrics["clearance_canal_mm"] == pytest.approx(c_ref.metrics["clearance_canal_mm"], abs=0.01)
        assert c_obq.metrics["clearance_canal_effective_mm"] == pytest.approx(
            c_ref.metrics["clearance_canal_effective_mm"], abs=0.01
        )
        assert c_obq.metrics["clearance_root_mm"] == pytest.approx(c_ref.metrics["clearance_root_mm"], abs=0.01)
        assert c_obq.metrics["planned_graft_volume_mm3"] == pytest.approx(
            c_ref.metrics["planned_graft_volume_mm3"], abs=1e-3
        )
        assert c_obq.metrics["prosthetic_angle_deg"] == pytest.approx(c_ref.metrics["prosthetic_angle_deg"], abs=1e-5)
        assert c_obq.metrics["platform_offset_mm"] == pytest.approx(c_ref.metrics["platform_offset_mm"], abs=1e-5)
        assert c_obq.metrics["discretization_uncertainty_mm"] == pytest.approx(
            c_ref.metrics["discretization_uncertainty_mm"], abs=1e-6
        )
        if c_ref.metrics["min_ridge_width_mm"] is None:
            assert c_obq.metrics["min_ridge_width_mm"] is None
        else:
            assert c_obq.metrics["min_ridge_width_mm"] == pytest.approx(
                c_ref.metrics["min_ridge_width_mm"], abs=0.06
            )


def test_oblique_se3_r16_thick_mucosa_planner_adapter_parity_and_rbh_invariance() -> None:
    """Euler (28 deg, -35 deg, 52 deg) + shift (+150, -90, +45) mm on R16 thick mucosa: parity & RBH invariance."""
    spacing = (0.4, 0.3, 0.5)
    rot = _euler_zyx_matrix(28.0, -35.0, 52.0)
    shift = (150.0, -90.0, 45.0)
    ref = _build_r16_analytic_volume(spacing, mucosa_thickness_mm=4.0)
    obq = _build_r16_analytic_volume(spacing, mucosa_thickness_mm=4.0, rot=rot, shift_lps=shift)

    meas = _make_meas_cfg()
    grid = SearchGridConfig((0.0, 1.0), (0.0,), (0.0,), (0.0, 15.0), (25.0,), max_candidates=40)
    items = [_make_catalog_item("SYNTH-4.0x8.0", diameter_mm=4.0, length_mm=8.0)]

    def _run(env: dict[str, Any], tag: str):
        prost = ProstheticTarget(16, env["platform_lps"], env["axis_lps"], env["bl_dir_lps"])
        pin = PlannerInput(
            case_ref=tag,
            volume=env["vol"],
            masks=AnatomyMasks(bone=env["bone_lm"], maxillary_sinus=env["air_lm"], sinus_mucosa=env["mucosa_lm"]),
            prosthetic=prost,
            catalog=items,
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(search_grid=grid, measurement=meas),
            graft_scenarios=(GraftScenario("sinus_lift_crestal", SYNTH_REVIEWER, target_bone=env["target_lift_lm"]),),
        )
        pc = plan_candidates(pin)
        ac = _adapter_mirror_candidates(
            pc,
            vol=env["vol"],
            masks_base={"bone": env["bone_lm"], "maxillary_sinus": env["air_lm"]},
            prosthetic=prost,
            meas=meas,
            target_bone_by_graft={"sinus_lift_crestal": env["target_lift_lm"]},
        )
        return pc, ac

    pc_ref, _ = _run(ref, "SE3-R16-REF")
    pc_obq, ac_obq = _run(obq, "SE3-R16-OBQ")

    for pc, ac in zip(pc_obq, ac_obq):
        for key in SHARED_PARITY_METRICS:
            if pc.plan.graft_type != "none" and key in ("min_ridge_width_mm", "max_width_deficit_mm"):
                continue
            _assert_metric_parity(ac.metrics[key], pc.metrics[key], f"obq16.{pc.id}.{key}")

    for c_ref, c_obq in zip(pc_ref, pc_obq):
        assert c_obq.metrics["residual_bone_height_mm"] == pytest.approx(
            c_ref.metrics["residual_bone_height_mm"], abs=1e-4
        )
        assert c_obq.metrics["sinus_lift_mm"] == pytest.approx(c_ref.metrics["sinus_lift_mm"], abs=1e-4)
        assert c_obq.metrics["clearance_sinus_mm"] == pytest.approx(c_ref.metrics["clearance_sinus_mm"], abs=0.01)
        assert c_obq.metrics["collision_sinus"] is c_ref.metrics["collision_sinus"]


def test_oblique_se3_negative_origin_and_decide_invariance() -> None:
    """Second Euler (-41 deg, 63 deg, -127 deg) + negative shift (-220, +185, -310): parity & decide invariance."""
    spacing = (0.4, 0.4, 0.4)
    rot = _euler_zyx_matrix(-41.0, 63.0, -127.0)
    shift = (-220.0, 185.0, -310.0)
    obq = _build_r46_analytic_volume(spacing, rot=rot, shift_lps=shift)
    prost = ProstheticTarget(46, obq["platform_lps"], obq["axis_lps"], obq["bl_dir_lps"])
    meas = _make_meas_cfg()
    grid = SearchGridConfig((0.0, 1.5, 7.0), (0.0,), (0.0,), (0.0, 10.0), (60.0,), max_candidates=40)
    pin = PlannerInput(
        case_ref="SE3-NEG",
        volume=obq["vol"],
        masks=AnatomyMasks(bone=obq["bone_lm"], mandibular_canal=obq["canal_lm"], adjacent_roots=obq["roots_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid, measurement=meas),
    )
    pc = plan_candidates(pin)
    ac = _adapter_mirror_candidates(
        pc,
        vol=obq["vol"],
        masks_base={"bone": obq["bone_lm"], "mandibular_canal": obq["canal_lm"], "adjacent_roots": obq["roots_lm"]},
        prosthetic=prost,
        meas=meas,
    )
    for c_p, c_a in zip(pc, ac):
        for key in SHARED_PARITY_METRICS:
            _assert_metric_parity(c_a.metrics[key], c_p.metrics[key], f"neg.{c_p.id}.{key}")

    dcfg = DecisionConfig(
        version="SE3-DEC",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-CAN", "clearance_canal_effective_mm", ">=", 1.5, "synthetic-test"),
            Constraint("C-COL", "collision_canal", "==", False, "synthetic-test"),
        ),
        objectives=(
            Objective("clearance_canal_mm", "max"),
            Objective("prosthetic_angle_deg", "min"),
        ),
    )
    _assert_decide_parity(decide(pc, dcfg), decide(ac, dcfg))


def test_left_handed_and_sheared_oblique_affines_fail_closed(compact_r46: dict[str, Any]) -> None:
    """Left-handed reflected (det < 0) and sheared non-orthogonal affines fail closed in planner and adapter."""
    base_vol = compact_r46["vol"]
    bad_aff_lh = base_vol.affine.copy()
    bad_aff_lh[:3, 0] = -bad_aff_lh[:3, 0]  # det(R) == -1
    bad_aff_shear = base_vol.affine.copy()
    bad_aff_shear[0, 1] = 0.25  # non-orthogonal columns

    plan = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="SYN-1"
    )
    acfg = AdapterMeasurementConfig(SYNTH_ERROR_BUDGET_MM, SYNTH_MIN_WALL_MM, compact_r46["bl_dir_lps"], (0.0, 5.0))
    for bad_aff in (bad_aff_lh, bad_aff_shear):
        bad_vol = Volume(
            data=base_vol.data,
            affine=bad_aff,
            spacing=tuple(float(x) for x in np.linalg.norm(bad_aff[:3, :3], axis=0)),
            series_uid="BAD-AFF",
            provenance={"frame": "CBCT_LPS"},
        )
        with pytest.raises(AdapterError):
            build_candidate(
                "BAD-AFF",
                plan,
                bad_vol,
                {"bone": compact_r46["bone_lm"]},
                metric_names=("clearance_canal_mm",),
                config=acfg,
            )
        pin = PlannerInput(
            case_ref="BAD-AFF",
            volume=bad_vol,
            masks=AnatomyMasks(bone=compact_r46["bone_lm"]),
            prosthetic=ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"]),
            catalog=[_make_catalog_item("SYN-1")],
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10),
                _make_meas_cfg(),
            ),
        )
        with pytest.raises((GeometryError, PlannerError)):
            plan_candidates(pin)


# ===========================================================================
# AXIS 3: Implant Near / Flush Inside / Breaching FOV Boundary
# ===========================================================================


def test_fov_boundary_r46_flush_inside_vs_protruding_0_1mm_fail_closed() -> None:
    """Flush-inside R46 implant yields valid metrics; protruding 0.1 mm outside FOV yields None & decide rejects."""
    # FOV z spans [-31.0, -17.0] at spacing 0.5 mm (29 slices).
    env = _build_r46_analytic_volume((0.5, 0.5, 0.5), box_lo=(-14.0, -14.0, -31.0), box_hi=(14.0, 14.0, -17.0))
    vol = env["vol"]
    # Place canal inside FOV at z=-29.5..-30.5 so flush implant at z=-21..-31 is testable.
    k_g, j_g, i_g = np.meshgrid(
        np.arange(vol.data.shape[0]), np.arange(vol.data.shape[1]), np.arange(vol.data.shape[2]), indexing="ij"
    )
    x_w = -14.0 + i_g * 0.5
    y_w = -14.0 + j_g * 0.5
    z_w = -31.0 + k_g * 0.5
    bone_lm = LabelMap.from_volume((np.abs(x_w) <= 5.0) & (np.abs(y_w) <= 10.0) & (z_w >= -31.0) & (z_w <= -20.0), vol)
    canal_lm = LabelMap.from_volume(((x_w - 6.0) ** 2 + (z_w + 26.0) ** 2) <= 1.0 ** 2, vol)

    # Platform at z=-21.0, L=10.0 -> apex z=-31.00 (flush inside FOV z_min=-31.0)
    # Offset +0.1 mm apical -> apex z=-31.10 (breaches FOV by 0.1 mm!)
    prost = ProstheticTarget(46, (0.0, 0.0, -21.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    meas = _make_meas_cfg()
    grid = SearchGridConfig((0.0, 0.1), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10)
    pin = PlannerInput(
        case_ref="FOV-R46",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid, measurement=meas),
    )
    pcands = plan_candidates(pin)
    acands = _adapter_mirror_candidates(
        pcands, vol=vol, masks_base={"bone": bone_lm, "mandibular_canal": canal_lm}, prosthetic=prost, meas=meas
    )
    p_flush, p_breach = pcands
    a_flush, a_breach = acands

    # Flush inside FOV: finite valid measurements on both planner & adapter.
    for cand in (p_flush, a_flush):
        assert cand.metrics["clearance_canal_mm"] is not None and cand.metrics["clearance_canal_mm"] > 0.0
        assert cand.metrics["collision_canal"] is False
        assert cand.metrics["min_ridge_width_mm"] is not None and cand.metrics["min_ridge_width_mm"] > 0.0
    assert p_flush.metrics["bone_containment_ratio"] is not None
    _assert_metric_parity(a_flush.metrics["clearance_canal_mm"], p_flush.metrics["clearance_canal_mm"], "flush.clr")

    # Protruding 0.1 mm outside FOV: strictly None (NEVER 0.0 or False).
    for cand in (p_breach, a_breach):
        for k in (
            "clearance_canal_mm",
            "clearance_canal_effective_mm",
            "collision_canal",
            "min_ridge_width_mm",
            "max_width_deficit_mm",
            "discretization_uncertainty_mm",
        ):
            assert cand.metrics[k] is None, f"0.1 mm OOF breach must yield None for {k}, got {cand.metrics[k]!r}"
    for wk in ("buccal_wall_mm", "lingual_wall_mm", "min_bone_wall_mm", "bone_containment_ratio"):
        assert p_breach.metrics[wk] is None

    # Decision Engine accepts flush, rejects 0.1 mm breach fail-closed.
    dcfg = DecisionConfig(
        version="FOV-DEC",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-CAN", "clearance_canal_mm", ">=", 1.0, "synthetic-test"),
            Constraint("C-COL", "collision_canal", "==", False, "synthetic-test"),
            Constraint("C-W", "min_ridge_width_mm", ">=", 5.0, "synthetic-test"),
        ),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    res_p = decide(pcands, dcfg)
    res_a = decide(acands, dcfg)
    _assert_decide_parity(res_p, res_a)
    assert res_p.pareto == [p_flush.id]
    assert p_breach.id in res_p.rejected and len(res_p.rejected[p_breach.id]) == 3


def test_fov_boundary_radial_sidewall_breach_0_1mm_fail_closed() -> None:
    """Platform & apex centers inside FOV, but larger diameter sidewall breaches FOV by 0.1 mm -> fail-closed."""
    # FOV x spans [-10.0, 10.0] at spacing 0.5 mm; implant center at x = +7.6 mm:
    # - D=4.0 (r=2.0): x_max = 9.6 <= 10.0 -> INSIDE FOV.
    # - D=5.0 (r=2.5): x_max = 10.1 > 10.0 -> BREACHES FOV BY 0.1 mm!
    shape = (31, 31, 41)  # k:0..30 (z:-15..0), j:0..30 (y:-7.5..7.5), i:0..40 (x:-10..10)
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    aff[:3, 3] = [-10.0, -7.5, -15.0]
    vol = Volume(np.zeros(shape, np.float32), aff, (0.5, 0.5, 0.5), "FOV-RADIAL", {"frame": "CBCT_LPS"})
    k_g, j_g, i_g = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    x_w = -10.0 + i_g * 0.5
    y_w = -7.5 + j_g * 0.5
    z_w = -15.0 + k_g * 0.5
    # Keep bone strictly inside FOV (x <= 9.5) so width rays don't hit FOV wall.
    bone_lm = LabelMap.from_volume((x_w >= 4.0) & (x_w <= 9.5) & (np.abs(y_w) <= 5.0) & (z_w >= -14.0) & (z_w <= -1.0), vol)
    canal_lm = LabelMap.from_volume(((x_w - 7.6) ** 2 + (z_w + 13.0) ** 2) <= 0.8 ** 2, vol)

    prost = ProstheticTarget(46, (7.6, 0.0, -2.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    meas = _make_meas_cfg()
    items = [
        _make_catalog_item("SYNTH-4.0x8.0", diameter_mm=4.0, length_mm=8.0),
        _make_catalog_item("SYNTH-5.0x8.0", diameter_mm=5.0, length_mm=8.0),
    ]
    pin = PlannerInput(
        case_ref="FOV-SIDEWALL",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm),
        prosthetic=prost,
        catalog=items,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10), meas),
    )
    pc_in, pc_out = plan_candidates(pin)
    ac_in, ac_out = _adapter_mirror_candidates(
        [pc_in, pc_out], vol=vol, masks_base={"bone": bone_lm, "mandibular_canal": canal_lm}, prosthetic=prost, meas=meas
    )
    assert pc_in.metrics["clearance_canal_mm"] is not None
    assert ac_in.metrics["clearance_canal_mm"] == pytest.approx(pc_in.metrics["clearance_canal_mm"], abs=PARITY_TOL)
    for cand in (pc_out, ac_out):
        assert cand.metrics["clearance_canal_mm"] is None
        assert cand.metrics["collision_canal"] is None
        assert cand.metrics["min_ridge_width_mm"] is None
        assert cand.metrics["max_width_deficit_mm"] is None


def test_fov_boundary_r16_platform_protruding_0_1mm_fail_closed() -> None:
    """R16 platform protruding 0.1 mm below inferior FOV face -> ALL metrics including RBH & sinus_lift are None."""
    # Inferior FOV starts at z = 5.0 mm; platform at z = 4.9 mm breaches FOV by 0.1 mm!
    env = _build_r16_analytic_volume((0.5, 0.5, 0.5), mucosa_thickness_mm=0.0, box_lo=(-12.0, -12.0, 5.0), box_hi=(12.0, 12.0, 26.0))
    vol = env["vol"]
    prost = ProstheticTarget(16, (0.0, 0.0, 4.9), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    meas = _make_meas_cfg()
    pin = PlannerInput(
        case_ref="FOV-R16-PLAT",
        volume=vol,
        masks=AnatomyMasks(bone=env["bone_lm"], maxillary_sinus=env["air_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x8.0", diameter_mm=4.0, length_mm=8.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10),
            meas,
            include_non_graft_baseline=False,
        ),
        graft_scenarios=(GraftScenario("sinus_lift_crestal", SYNTH_REVIEWER, target_bone=None),),
    )
    pc = plan_candidates(pin)[0]
    ac = _adapter_mirror_candidates(
        [pc], vol=vol, masks_base={"bone": env["bone_lm"], "maxillary_sinus": env["air_lm"]}, prosthetic=prost, meas=meas
    )[0]
    for cand in (pc, ac):
        for k in (
            "clearance_sinus_mm",
            "clearance_sinus_effective_mm",
            "collision_sinus",
            "residual_bone_height_mm",
            "sinus_lift_mm",
            "min_ridge_width_mm",
            "max_width_deficit_mm",
            "discretization_uncertainty_mm",
        ):
            assert cand.metrics[k] is None, f"R16 platform OOF breach must yield None for {k}, got {cand.metrics[k]!r}"

    dcfg = DecisionConfig(
        version="FOV-R16-DEC",
        approved_by=SYNTH_REVIEWER,
        constraints=(Constraint("C-RBH", "residual_bone_height_mm", ">=", 3.0, "synthetic-test"),),
        objectives=(Objective("sinus_lift_mm", "min"),),
    )
    for res in (decide([pc], dcfg), decide([ac], dcfg)):
        assert res.no_feasible is True and res.pareto == []
        assert pc.id in res.rejected


def test_fov_boundary_r16_apex_protruding_0_1mm_clearance_and_decide_fail_closed() -> None:
    """R16 platform inside FOV while apex protrudes 0.1 mm past superior FOV -> clearance/width None & decide rejects."""
    env = _build_r16_analytic_volume((0.4, 0.4, 0.4), mucosa_thickness_mm=0.0, box_lo=(-12.0, -12.0, 0.0), box_hi=(12.0, 12.0, 13.2))
    vol = env["vol"]
    # Flush: z_plat=5.2, L=8.0 -> z_apex=13.2 (exact z_max); Breach: z_plat=5.3 -> z_apex=13.3 (+0.1 mm OOF!)
    prost = ProstheticTarget(16, (0.0, 0.0, 5.2), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    meas = _make_meas_cfg()
    pin = PlannerInput(
        case_ref="FOV-R16-APEX",
        volume=vol,
        masks=AnatomyMasks(bone=env["bone_lm"], maxillary_sinus=env["air_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x8.0", diameter_mm=4.0, length_mm=8.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(SearchGridConfig((0.0, 0.1), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10), meas),
    )
    p_flush, p_breach = plan_candidates(pin)
    a_flush, a_breach = _adapter_mirror_candidates(
        [p_flush, p_breach], vol=vol, masks_base={"bone": env["bone_lm"], "maxillary_sinus": env["air_lm"]}, prosthetic=prost, meas=meas
    )
    assert p_flush.metrics["clearance_sinus_mm"] is not None
    assert a_flush.metrics["clearance_sinus_mm"] == pytest.approx(p_flush.metrics["clearance_sinus_mm"], abs=PARITY_TOL)
    for cand in (p_breach, a_breach):
        assert cand.metrics["clearance_sinus_mm"] is None
        assert cand.metrics["clearance_sinus_effective_mm"] is None
        assert cand.metrics["collision_sinus"] is None
        assert cand.metrics["min_ridge_width_mm"] is None

    dcfg = DecisionConfig(
        version="FOV-R16-APEX-DEC",
        approved_by=SYNTH_REVIEWER,
        constraints=(Constraint("C-SIN", "clearance_sinus_mm", ">=", 0.0, "synthetic-test"),),
        objectives=(Objective("prosthetic_angle_deg", "min"),),
    )
    assert p_breach.id in decide([p_breach], dcfg).rejected
    assert a_breach.id in decide([a_breach], dcfg).rejected


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.geom.geometry.width_profile only checks lo==0/hi==len-1 and omits FOV-edge inb checks "
        "(unlike bone_wall_profile), so adapter returns truncated width_mm instead of fail-closed None when bone reaches FOV edge"
    ),
)
def test_fov_boundary_bone_clipped_at_fov_edge_width_profile_fail_closed_bug() -> None:
    """When bone extends to the FOV boundary (< max_half_mm), width_profile & adapter must fail closed (matching planner)."""
    shape = (20, 20, 20)
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    vol = Volume(np.zeros(shape, np.float32), aff, (1.0, 1.0, 1.0), "FOV-BONE-EDGE", {"frame": "CBCT_LPS"})
    bone_edge = np.zeros(shape, dtype=bool)
    bone_edge[2:18, 4:16, 0:16] = True  # bone reaches i=0 FOV face (10 mm < default max_half_mm=15 mm)
    bone_lm = LabelMap.from_volume(bone_edge, vol)

    plan = ImplantPlan("standard", 3.0, 8.0, (10.0, 10.0, 16.0), (0.0, 0.0, -1.0), "none", None, catalog_ref="SYN-1")
    imp = Implant(plan.platform_lps, plan.apex_lps, plan.diameter_mm)
    # Direct width_profile should raise GeometryError just like bone_wall_profile does.
    with pytest.raises(GeometryError):
        width_profile(bone_lm, vol, imp, (1.0, 0.0, 0.0), (0.0, 4.0, 8.0))
    ac = build_candidate(
        "EDGE-ADAPTER",
        plan,
        vol,
        {"bone": bone_lm},
        metric_names=("min_ridge_width_mm", "max_width_deficit_mm"),
        config=AdapterMeasurementConfig(0.5, 1.0, (1.0, 0.0, 0.0), (0.0, 4.0, 8.0)),
    )
    assert ac.metrics["min_ridge_width_mm"] is None
    assert ac.metrics["max_width_deficit_mm"] is None


# ===========================================================================
# AXIS 4: Touching / Overlapping Critical Structures
# ===========================================================================


@pytest.mark.parametrize("overlap_mode", ["touching", "overlapping"])
def test_touching_and_overlapping_sinus_and_canal_both_measured_with_parity(overlap_mode: str) -> None:
    """Maxillary sinus and mandibular canal touching or overlapping each other: independent exact parity."""
    shape = (28, 28, 28)
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    vol = Volume(np.zeros(shape, np.float32), aff, (0.5, 0.5, 0.5), f"STRUCT-{overlap_mode}", {"frame": "CBCT_LPS"})
    bone = np.zeros(shape, dtype=bool)
    bone[6:24, 6:22, 6:22] = True
    canal = np.zeros(shape, dtype=bool)
    sinus = np.zeros(shape, dtype=bool)
    if overlap_mode == "touching":
        canal[2:6, 10:18, 10:18] = True   # k = 2..5 (z = 1.0..2.5)
        sinus[6:9, 10:18, 10:18] = True   # k = 6..8 (z = 3.0..4.0), directly adjacent to canal!
    else:
        canal[2:8, 10:18, 10:18] = True   # k = 2..7
        sinus[5:10, 10:18, 10:18] = True  # k = 5..9, overlaps canal on k=5..7!
    bone_lm = LabelMap.from_volume(bone, vol)
    canal_lm = LabelMap.from_volume(canal, vol)
    sinus_lm = LabelMap.from_volume(sinus, vol)

    # Implant platform at (7.0, 7.0, 11.5) going -z for L=5.0 -> apex at z=6.5 (k=13), clear of both structures.
    prost = ProstheticTarget(16, (7.0, 7.0, 11.5), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    meas = _make_meas_cfg(error_budget_mm=0.5, min_wall_mm=1.0)
    pin = PlannerInput(
        case_ref=f"OV-{overlap_mode}",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm, maxillary_sinus=sinus_lm),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-3.0x5.0", diameter_mm=3.0, length_mm=5.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10), meas),
    )
    pc = plan_candidates(pin)[0]
    ac = _adapter_mirror_candidates(
        [pc],
        vol=vol,
        masks_base={"bone": bone_lm, "mandibular_canal": canal_lm, "maxillary_sinus": sinus_lm},
        prosthetic=prost,
        meas=meas,
    )[0]
    for k in (
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
        "clearance_sinus_mm",
        "clearance_sinus_effective_mm",
        "collision_sinus",
    ):
        _assert_metric_parity(ac.metrics[k], pc.metrics[k], f"{overlap_mode}.{k}")
    assert pc.metrics["collision_canal"] is False
    assert pc.metrics["collision_sinus"] is False
    assert pc.metrics["clearance_canal_mm"] > pc.metrics["clearance_sinus_mm"] > 0.0


@pytest.mark.parametrize(
    "mask_attr,mask_key,prefix",
    [
        ("mandibular_canal", "mandibular_canal", "canal"),
        ("adjacent_roots", "adjacent_roots", "root"),
        ("maxillary_sinus", "maxillary_sinus", "sinus"),
    ],
)
def test_structure_strictly_inside_implant_interior_overlap_rejected(
    mask_attr: str, mask_key: str, prefix: str
) -> None:
    """Single-voxel critical structure strictly inside implant body (interior_overlap) -> col=True, clr=0, eff=-eb, decide rejects."""
    shape = (24, 24, 24)
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    vol = Volume(np.zeros(shape, np.float32), aff, (0.5, 0.5, 0.5), f"INT-{prefix}", {"frame": "CBCT_LPS"})
    bone = np.zeros(shape, dtype=bool)
    bone[4:20, 4:20, 4:20] = True
    struct = np.zeros(shape, dtype=bool)
    # Implant: entry (6.0, 6.0, 9.5) -> apex (6.0, 6.0, 4.5), D=4.0 (r=2.0 mm).
    # Single voxel at (6.0, 6.0, 7.0) = [k=14, j=12, i=12] sits 2.0 mm inside surface!
    struct[14, 12, 12] = True
    bone_lm = LabelMap.from_volume(bone, vol)
    struct_lm = LabelMap.from_volume(struct, vol)

    eb = 1.25
    fdi = 16 if prefix == "sinus" else 46
    prost = ProstheticTarget(fdi, (6.0, 6.0, 9.5), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    meas = _make_meas_cfg(error_budget_mm=eb, min_wall_mm=1.0)
    mask_kwargs = {"bone": bone_lm, mask_attr: struct_lm}
    pin = PlannerInput(
        case_ref=f"INT-{prefix}",
        volume=vol,
        masks=AnatomyMasks(**mask_kwargs),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x5.0", diameter_mm=4.0, length_mm=5.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10), meas),
    )
    pc = plan_candidates(pin)[0]
    ac = _adapter_mirror_candidates(
        [pc], vol=vol, masks_base={"bone": bone_lm, mask_key: struct_lm}, prosthetic=prost, meas=meas
    )[0]

    # Verify direct clearance_to_structure confirms interior_overlap=True.
    imp = Implant(pc.plan.platform_lps, pc.plan.apex_lps, pc.plan.diameter_mm)
    gt = clearance_to_structure(imp, struct_lm, vol, error_budget_mm=eb, structure_name=mask_key)
    assert gt["interior_overlap"] is True
    assert gt["collision"] is True

    for cand in (pc, ac):
        assert cand.metrics[f"collision_{prefix}"] is True
        assert cand.metrics[f"clearance_{prefix}_mm"] == 0.0
        assert cand.metrics[f"clearance_{prefix}_effective_mm"] == pytest.approx(-eb, abs=1e-6)

    dcfg = DecisionConfig(
        version=f"INT-DEC-{prefix}",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-COL", f"collision_{prefix}", "==", False, "synthetic-test"),
            Constraint("C-CLR", f"clearance_{prefix}_effective_mm", ">=", 0.5, "synthetic-test"),
        ),
        objectives=(Objective("prosthetic_angle_deg", "min"),),
    )
    res_p, res_a = decide([pc], dcfg), decide([ac], dcfg)
    _assert_decide_parity(res_p, res_a)
    assert res_p.no_feasible is True and res_p.pareto == []
    assert len(res_p.rejected[pc.id]) == 2


def test_overlapping_canal_and_root_simultaneous_double_collision_rejected() -> None:
    """Canal and adjacent roots overlapping each other AND touching implant -> both collide & decide logs both violations."""
    shape = (24, 24, 24)
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    vol = Volume(np.zeros(shape, np.float32), aff, (0.5, 0.5, 0.5), "DOUBLE-COL", {"frame": "CBCT_LPS"})
    bone = np.zeros(shape, dtype=bool)
    bone[4:20, 4:20, 4:20] = True
    canal = np.zeros(shape, dtype=bool)
    roots = np.zeros(shape, dtype=bool)
    # Implant entry (6.0, 6.0, 9.5) -> apex (6.0, 6.0, 4.5), D=4.0 -> surface touches k=9 (z=4.5) and i=16 (x=8.0).
    canal[8:11, 10:15, 10:15] = True  # touches apex at k=9..10
    roots[9:15, 10:15, 14:18] = True  # overlaps canal at k=9..10, i=14 and touches implant sidewall!
    bone_lm = LabelMap.from_volume(bone, vol)
    canal_lm = LabelMap.from_volume(canal, vol)
    roots_lm = LabelMap.from_volume(roots, vol)

    eb = 1.0
    prost = ProstheticTarget(46, (6.0, 6.0, 9.5), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    meas = _make_meas_cfg(error_budget_mm=eb, min_wall_mm=1.0)
    pin = PlannerInput(
        case_ref="DOUBLE-COL",
        volume=vol,
        masks=AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm, adjacent_roots=roots_lm),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x5.0", diameter_mm=4.0, length_mm=5.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10), meas),
    )
    pc = plan_candidates(pin)[0]
    ac = _adapter_mirror_candidates(
        [pc],
        vol=vol,
        masks_base={"bone": bone_lm, "mandibular_canal": canal_lm, "adjacent_roots": roots_lm},
        prosthetic=prost,
        meas=meas,
    )[0]
    for cand in (pc, ac):
        assert cand.metrics["collision_canal"] is True
        assert cand.metrics["clearance_canal_mm"] == 0.0
        assert cand.metrics["clearance_canal_effective_mm"] == pytest.approx(-eb, abs=1e-6)
        assert cand.metrics["collision_root"] is True
        assert cand.metrics["clearance_root_mm"] == 0.0
        assert cand.metrics["clearance_root_effective_mm"] == pytest.approx(-eb, abs=1e-6)

    dcfg = DecisionConfig(
        version="DBL-DEC",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-CAN", "collision_canal", "==", False, "synthetic-test"),
            Constraint("C-ROOT", "collision_root", "==", False, "synthetic-test"),
        ),
        objectives=(Objective("prosthetic_angle_deg", "min"),),
    )
    res_p, res_a = decide([pc], dcfg), decide([ac], dcfg)
    _assert_decide_parity(res_p, res_a)
    assert res_p.no_feasible is True
    assert len(res_p.rejected[pc.id]) == 2


# ===========================================================================
# AXIS 5: Catalog & Price-Catalog Edge Cases
# ===========================================================================


def test_single_item_catalog_len_1_planner_adapter_decide_pipeline(tmp_path: Path, compact_r46: dict[str, Any]) -> None:
    """1-item catalog (len == 1) loaded from JSON executes cleanly through planner -> adapter -> decide."""
    cat_path = tmp_path / "single_item_catalog.json"
    cat_payload = {
        "units": "mm",
        "items": [
            {
                "manufacturer": "SYNTHETIC_MFG",
                "model": "SYNTH-Solo",
                "ref": "SYNTH-SOLO-4.0x10.0",
                "diameter_mm": 4.0,
                "length_mm": 10.0,
                "kind": "standard",
                "platform": "SYNTH-RP",
            }
        ],
    }
    cat_path.write_text(json.dumps(cat_payload, ensure_ascii=False), encoding="utf-8")
    catalog = load_catalog(cat_path)
    assert len(catalog) == 1

    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    meas = _make_meas_cfg()
    pin = PlannerInput(
        case_ref="SOLO-CAT",
        volume=compact_r46["vol"],
        masks=AnatomyMasks(bone=compact_r46["bone_lm"], mandibular_canal=compact_r46["canal_lm"]),
        prosthetic=prost,
        catalog=catalog,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10),
            meas,
        ),
    )
    out = plan_with_diagnostics(pin)
    assert out.catalog_count == 1
    assert len(out.candidates) == 1
    pc = out.candidates[0]
    ac = _adapter_mirror_candidates(
        [pc],
        vol=compact_r46["vol"],
        masks_base={"bone": compact_r46["bone_lm"], "mandibular_canal": compact_r46["canal_lm"]},
        prosthetic=prost,
        meas=meas,
    )[0]
    for key in SHARED_PARITY_METRICS:
        _assert_metric_parity(ac.metrics[key], pc.metrics[key], f"solo.{key}")

    dcfg = DecisionConfig(
        version="SOLO-DEC",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-CAN", "clearance_canal_effective_mm", ">=", 1.0, "synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, "synthetic-test"),
        ),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    res_p, res_a = decide([pc], dcfg), decide([ac], dcfg)
    _assert_decide_parity(res_p, res_a)
    assert res_p.pareto == [pc.id]


def test_catalog_duplicate_ref_and_colliding_safe_ref_rejected(tmp_path: Path, compact_r46: dict[str, Any]) -> None:
    """Duplicate catalog ref (JSON & in-memory) and colliding normalized safe_ref raise CatalogError / PlannerError."""
    dup_path = tmp_path / "dup_cat.json"
    dup_item = {
        "manufacturer": "M",
        "model": "Mod",
        "ref": "DUP-4x10",
        "diameter_mm": 4.0,
        "length_mm": 10.0,
        "kind": "standard",
        "platform": "RP",
    }
    dup_path.write_text(json.dumps({"units": "mm", "items": [dup_item, dup_item]}), encoding="utf-8")
    with pytest.raises(CatalogError):
        load_catalog(dup_path)

    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    base_cfg = PlannerConfig(SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10), _make_meas_cfg())

    for bad_catalog in (
        [_make_catalog_item("DUP-1"), _make_catalog_item("DUP-1")],
        [_make_catalog_item("SYN/4.0"), _make_catalog_item("SYN_4.0")],  # collide after _SAFE_REF_RE!
    ):
        pin = PlannerInput(
            case_ref="DUP-CAT",
            volume=compact_r46["vol"],
            masks=AnatomyMasks(bone=compact_r46["bone_lm"]),
            prosthetic=prost,
            catalog=bad_catalog,
            catalog_meta=_make_catalog_meta(),
            config=base_cfg,
        )
        with pytest.raises(PlannerError):
            plan_candidates(pin)


def test_catalog_invalid_ref_dimensions_and_empty_subset_rejected(compact_r46: dict[str, Any]) -> None:
    """Invalid catalog refs, conflicting attributes, bad dimensions, empty catalog, and empty filter raise PlannerError."""
    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    base_cfg = PlannerConfig(SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10), _make_meas_cfg())

    bad_catalogs: list[list[Any]] = [
        [],
        [_make_catalog_item("   ")],
        [_make_catalog_item("///")],
        [SimpleNamespace(manufacturer="M", model="Mod", diameter_mm=4.0, length_mm=10.0, kind="std")],  # missing ref
        [SimpleNamespace(manufacturer="M", model="Mod", ref="A", catalog_ref="B", diameter_mm=4.0, length_mm=10.0, kind="std")],
        [SimpleNamespace(manufacturer="M", model="Mod", ref="A", diameter_mm=4.0, length_mm=10.0, kind="std", implant_kind="short")],
        [_make_catalog_item("BAD-D0", diameter_mm=0.0)],
        [_make_catalog_item("BAD-DNAN", diameter_mm=float("nan"))],
        [_make_catalog_item("BAD-DBOOL", diameter_mm=True)],  # type: ignore[arg-type]
        [_make_catalog_item("BAD-LNEG", length_mm=-8.0)],
    ]
    for idx, bad_cat in enumerate(bad_catalogs):
        pin = PlannerInput(
            case_ref=f"BAD-CAT-{idx}",
            volume=compact_r46["vol"],
            masks=AnatomyMasks(bone=compact_r46["bone_lm"]),
            prosthetic=prost,
            catalog=bad_cat,
            catalog_meta=_make_catalog_meta(),
            config=base_cfg,
        )
        with pytest.raises(PlannerError):
            plan_candidates(pin)

    # Filter that matches no item in catalog -> PlannerError
    filter_cfg = PlannerConfig(
        SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10, catalog_subset_refs=("NON-EXISTENT",)),
        _make_meas_cfg(),
    )
    pin_empty_filter = PlannerInput(
        case_ref="EMPTY-FILTER",
        volume=compact_r46["vol"],
        masks=AnatomyMasks(bone=compact_r46["bone_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0")],
        catalog_meta=_make_catalog_meta(),
        config=filter_cfg,
    )
    with pytest.raises(PlannerError):
        plan_candidates(pin_empty_filter)


def test_non_catalog_implant_plan_rejected_by_decide(compact_r46: dict[str, Any]) -> None:
    """ImplantPlan with catalog_ref=None sets in_catalog=False and is rejected by decide; blank ref raises DecisionError."""
    with pytest.raises(DecisionError):
        ImplantPlan("standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="   ")

    plan_noncat = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref=None
    )
    ac = build_candidate(
        "NON-CAT-1",
        plan_noncat,
        compact_r46["vol"],
        {"bone": compact_r46["bone_lm"], "mandibular_canal": compact_r46["canal_lm"]},
        metric_names=("clearance_canal_mm", "in_catalog"),
        config=AdapterMeasurementConfig(SYNTH_ERROR_BUDGET_MM, SYNTH_MIN_WALL_MM, compact_r46["bl_dir_lps"], (0.0, 5.0, 10.0)),
    )
    assert ac.metrics["in_catalog"] is False
    dcfg = DecisionConfig(
        version="CAT-REQ",
        approved_by=SYNTH_REVIEWER,
        constraints=(Constraint("C-CAT", "in_catalog", "==", True, "synthetic-test"),),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    res = decide([ac], dcfg)
    assert res.no_feasible is True and res.pareto == []
    assert "NON-CAT-1" in res.rejected


@pytest.mark.parametrize(
    "bad_catalog,today",
    [
        (SYNTH_PRICE_CATALOG, "2027-01-01"),  # expired
        (SYNTH_PRICE_CATALOG, "2026-11-30"),  # not yet valid
        ({**SYNTH_PRICE_CATALOG, "valid_from": "2026-12-31", "valid_to": "2026-12-01"}, SYNTH_TODAY_ISO),
        ({**SYNTH_PRICE_CATALOG, "currency": "USD"}, SYNTH_TODAY_ISO),
        ({**SYNTH_PRICE_CATALOG, "items": {}}, SYNTH_TODAY_ISO),
        ({**SYNTH_PRICE_CATALOG, "items": {"fixture_std": 0}}, SYNTH_TODAY_ISO),
        ({**SYNTH_PRICE_CATALOG, "items": {"fixture_std": True}}, SYNTH_TODAY_ISO),
        ({**SYNTH_PRICE_CATALOG, "items": {"fixture_std": 12_000_000.5}}, SYNTH_TODAY_ISO),
    ],
)
def test_expired_and_malformed_price_catalog_propagates_cost_error(
    compact_r46: dict[str, Any], bad_catalog: dict[str, Any], today: str
) -> None:
    """Expired, not-yet-valid, wrong-currency, and malformed price catalogs propagate CostError in planner & adapter."""
    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    pin = PlannerInput(
        case_ref="BAD-PRICE",
        volume=compact_r46["vol"],
        masks=AnatomyMasks(bone=compact_r46["bone_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0")],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10),
            _make_meas_cfg(),
            cost_inputs=CostInputs(
                price_catalog=bad_catalog,
                today_iso=today,
                base_items=("abutment",),
                implant_item_key_by_ref={"SYNTH-4.0x10.0": "fixture_std"},
            ),
        ),
    )
    with pytest.raises(CostError):
        plan_candidates(pin)

    plan = ImplantPlan("standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="SYNTH-4.0x10.0")
    with pytest.raises(CostError):
        build_candidate(
            "BAD-PRICE-AD",
            plan,
            compact_r46["vol"],
            {"bone": compact_r46["bone_lm"]},
            metric_names=("estimated_cost_vnd",),
            config=AdapterMeasurementConfig(SYNTH_ERROR_BUDGET_MM, SYNTH_MIN_WALL_MM, compact_r46["bl_dir_lps"], (0.0, 5.0)),
            cost_inputs={"price_catalog": bad_catalog, "today_iso": today, "base_items": ("fixture_std",)},
        )


def test_duplicate_graft_billing_propagates_cost_error(compact_r46: dict[str, Any]) -> None:
    """Putting GRAFT_ITEM_KEY in fixed items when positive graft volume exists raises CostError in planner & adapter."""
    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    pin = PlannerInput(
        case_ref="DUP-GRAFT-COST",
        volume=compact_r46["vol"],
        masks=AnatomyMasks(bone=compact_r46["bone_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0")],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10),
            _make_meas_cfg(),
            cost_inputs=CostInputs(
                price_catalog=SYNTH_PRICE_CATALOG,
                today_iso=SYNTH_TODAY_ISO,
                base_items=("abutment",),
                graft_items_by_type={"gbr": (GRAFT_ITEM_KEY,)},
                implant_item_key_by_ref={"SYNTH-4.0x10.0": "fixture_std"},
            ),
            include_non_graft_baseline=False,
        ),
        graft_scenarios=(GraftScenario("gbr", SYNTH_REVIEWER, target_bone=compact_r46["target_lm"]),),
    )
    with pytest.raises(CostError):
        plan_candidates(pin)

    plan_gbr = ImplantPlan("standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "gbr", None, catalog_ref="SYNTH-4.0x10.0")
    with pytest.raises(CostError):
        build_candidate(
            "DUP-GRAFT-AD",
            plan_gbr,
            compact_r46["vol"],
            {"bone": compact_r46["bone_lm"], "target_bone": compact_r46["target_lm"]},
            metric_names=("estimated_cost_vnd",),
            config=AdapterMeasurementConfig(SYNTH_ERROR_BUDGET_MM, SYNTH_MIN_WALL_MM, compact_r46["bl_dir_lps"], (0.0, 5.0)),
            cost_inputs={
                "price_catalog": SYNTH_PRICE_CATALOG,
                "today_iso": SYNTH_TODAY_ISO,
                "base_items": ("fixture_std", "abutment"),
                "graft_items_by_type": {"gbr": (GRAFT_ITEM_KEY,)},
            },
        )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.decision.adapter._estimate_unapproved_cost silently omits fixture cost when items_by_catalog_ref "
        "is non-empty and plan.catalog_ref is unmapped or None, returning partial base_items sum instead of fail-closed None"
    ),
)
def test_adapter_unmapped_catalog_ref_cost_fail_closed_bug(compact_r46: dict[str, Any]) -> None:
    """When items_by_catalog_ref maps fixture prices, an unmapped or None catalog_ref must yield None cost (like planner)."""
    plan_unknown = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="UNKNOWN-REF"
    )
    ac = build_candidate(
        "UNK-REF",
        plan_unknown,
        compact_r46["vol"],
        {"bone": compact_r46["bone_lm"]},
        metric_names=("estimated_cost_vnd", "cost_has_uncertain_components"),
        config=AdapterMeasurementConfig(SYNTH_ERROR_BUDGET_MM, SYNTH_MIN_WALL_MM, compact_r46["bl_dir_lps"], (0.0, 5.0)),
        cost_inputs={
            "price_catalog": SYNTH_PRICE_CATALOG,
            "today_iso": SYNTH_TODAY_ISO,
            "base_items": ("abutment", "crown_zirconia"),
            "items_by_catalog_ref": {"SYNTH-4.0x10.0": ("fixture_std",)},
        },
    )
    assert ac.metrics["estimated_cost_vnd"] is None
    assert ac.metrics["cost_has_uncertain_components"] is None


# ===========================================================================
# AXIS 6: All Candidates Infeasible in decide() — Zero Silent Fallback
# ===========================================================================


def test_decide_all_candidates_infeasible_hard_constraints_no_fallback(compact_r46: dict[str, Any]) -> None:
    """When every candidate violates hard constraints, decide returns empty pareto_front with reasons for all."""
    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    meas = _make_meas_cfg(error_budget_mm=1.0)
    # Place 4 poses that all either collide with canal or exceed angle / clearance limits.
    grid = SearchGridConfig(
        apical_offsets_mm=(0.0, 6.5),
        buccolingual_offsets_mm=(0.0,),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0, 15.0),
        tilt_azimuths_deg=(0.0,),
        max_candidates=20,
    )
    pin = PlannerInput(
        case_ref="ALL-INFEAS-HARD",
        volume=compact_r46["vol"],
        masks=AnatomyMasks(bone=compact_r46["bone_lm"], mandibular_canal=compact_r46["canal_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid, measurement=meas),
    )
    pcands = plan_candidates(pin)
    acands = _adapter_mirror_candidates(
        pcands,
        vol=compact_r46["vol"],
        masks_base={"bone": compact_r46["bone_lm"], "mandibular_canal": compact_r46["canal_lm"]},
        prosthetic=prost,
        meas=meas,
    )
    assert len(pcands) == 4

    # Impossibly tight synthetic clearance threshold (12.0 mm) fails every candidate.
    dcfg = DecisionConfig(
        version="ALL-INFEAS-1",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-CAN-STRICT", "clearance_canal_effective_mm", ">=", 12.0, "synthetic-test"),
            Constraint("C-COL", "collision_canal", "==", False, "synthetic-test"),
        ),
        objectives=(
            Objective("clearance_canal_mm", "max"),
            Objective("prosthetic_angle_deg", "min"),
        ),
    )
    res_p = decide(pcands, dcfg)
    res_a = decide(acands, dcfg)
    _assert_decide_parity(res_p, res_a)

    for res, cands in ((res_p, pcands), (res_a, acands)):
        assert res.pareto == []
        assert res.fronts == []
        assert res.presented == []
        assert res.no_feasible is True
        assert res.dominated_by == {}
        assert set(res.rejected.keys()) == {c.id for c in cands}
        for cid, reasons in res.rejected.items():
            assert isinstance(reasons, list) and len(reasons) >= 1, f"{cid}: missing structured rejection reasons"
            assert all(isinstance(r, str) and r.strip() for r in reasons)


def test_decide_all_candidates_infeasible_due_to_none_required_metric(compact_r46: dict[str, Any]) -> None:
    """When every candidate has None for a required constraint metric (missing risk mask), decide rejects all."""
    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    meas = _make_meas_cfg()
    pin = PlannerInput(
        case_ref="ALL-INFEAS-NONE",
        volume=compact_r46["vol"],
        masks=AnatomyMasks(bone=compact_r46["bone_lm"], mandibular_canal=None),
        prosthetic=prost,
        catalog=[
            _make_catalog_item("SYNTH-3.5x8.5", diameter_mm=3.5, length_mm=8.5, kind="narrow"),
            _make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0, kind="standard"),
        ],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(SearchGridConfig((0.0, 1.0), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=20), meas),
    )
    pcands = plan_candidates(pin)
    acands = _adapter_mirror_candidates(
        pcands,
        vol=compact_r46["vol"],
        masks_base={"bone": compact_r46["bone_lm"]},
        prosthetic=prost,
        meas=meas,
    )
    assert all(c.metrics["clearance_canal_mm"] is None for c in pcands)
    assert all(c.metrics["clearance_canal_mm"] is None for c in acands)

    dcfg = DecisionConfig(
        version="REQ-CANAL",
        approved_by=SYNTH_REVIEWER,
        constraints=(Constraint("C-CAN", "clearance_canal_mm", ">=", 2.0, "synthetic-test"),),
        objectives=(Objective("prosthetic_angle_deg", "min"),),
    )
    res_p, res_a = decide(pcands, dcfg), decide(acands, dcfg)
    _assert_decide_parity(res_p, res_a)
    assert res_p.no_feasible is True and res_p.pareto == [] and res_p.presented == []
    assert set(res_p.rejected.keys()) == {c.id for c in pcands}
    for reasons in res_p.rejected.values():
        assert any("clearance_canal_mm" in r for r in reasons)


def test_decide_all_candidates_infeasible_due_to_none_or_nonfinite_objective_metric(compact_r46: dict[str, Any]) -> None:
    """Candidates passing hard constraints but missing/NaN/Inf on an objective are all rejected with empty pareto."""
    base_plan = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="SYN-1"
    )
    cands = [
        Candidate("OBJ-NONE", base_plan, {"clearance_canal_mm": 4.0, "estimated_cost_vnd": None}),
        Candidate("OBJ-NAN", base_plan, {"clearance_canal_mm": 4.0, "estimated_cost_vnd": float("nan")}),
        Candidate("OBJ-PINF", base_plan, {"clearance_canal_mm": 4.0, "estimated_cost_vnd": float("inf")}),
        Candidate("OBJ-NINF", base_plan, {"clearance_canal_mm": 4.0, "estimated_cost_vnd": float("-inf")}),
        Candidate("OBJ-BOOL", base_plan, {"clearance_canal_mm": 4.0, "estimated_cost_vnd": True}),
    ]
    dcfg = DecisionConfig(
        version="OBJ-FAIL",
        approved_by=SYNTH_REVIEWER,
        constraints=(Constraint("C-CAN", "clearance_canal_mm", ">=", 2.0, "synthetic-test"),),
        objectives=(Objective("estimated_cost_vnd", "min"),),
    )
    res = decide(cands, dcfg)
    assert res.no_feasible is True
    assert res.pareto == []
    assert res.fronts == []
    assert res.presented == []
    assert set(res.rejected.keys()) == {c.id for c in cands}
    for reasons in res.rejected.values():
        assert len(reasons) >= 1 and all(r.strip() for r in reasons)


def test_decide_empty_list_duplicate_id_and_invalid_config(compact_r46: dict[str, Any]) -> None:
    """Empty candidate list returns no_feasible; duplicate Candidate.id or non-DecisionConfig raises DecisionError."""
    dcfg = DecisionConfig(
        version="EDGE-DE",
        approved_by=SYNTH_REVIEWER,
        constraints=(Constraint("C-CAN", "clearance_canal_mm", ">=", 2.0, "synthetic-test"),),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    res_empty = decide([], dcfg)
    assert res_empty.no_feasible is True
    assert res_empty.pareto == []
    assert res_empty.fronts == []
    assert res_empty.presented == []
    assert res_empty.rejected == {}

    plan = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="SYN-1"
    )
    c1 = Candidate("DUP-ID", plan, {"clearance_canal_mm": 3.0})
    c2 = Candidate("DUP-ID", plan, {"clearance_canal_mm": 4.0})
    with pytest.raises(DecisionError):
        decide([c1, c2], dcfg)
    with pytest.raises(DecisionError):
        decide([c1], {"version": "not-a-config"})  # type: ignore[arg-type]


# ===========================================================================
# AXIS 7: Hostile Config / Input Fuzzing
# ===========================================================================


@pytest.mark.parametrize(
    "bad_val",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        np.array(True),
        np.array(1.5),
        "1.5",
        None,
        -1.0,
    ],
    ids=["nan", "pos_inf", "neg_inf", "True", "False", "np_true", "np_false", "arr_true", "arr_float", "str", "None", "neg"],
)
def test_fuzz_planner_measurement_and_grid_hostile_scalars(bad_val: object) -> None:
    """Hostile scalars in MeasurementConfig, SearchGridConfig, and ProstheticTarget fail closed with PlannerError."""
    with pytest.raises(PlannerError):
        MeasurementConfig(
            config_version="FUZZ-M",
            approved_by=SYNTH_REVIEWER,
            min_wall_mm=bad_val,  # type: ignore[arg-type]
            error_budget_mm=1.0,
        )
    with pytest.raises(PlannerError):
        MeasurementConfig(
            config_version="FUZZ-M",
            approved_by=SYNTH_REVIEWER,
            min_wall_mm=1.5,
            error_budget_mm=bad_val,  # type: ignore[arg-type]
        )
    with pytest.raises(PlannerError):
        SearchGridConfig(
            apical_offsets_mm=(0.0,),
            buccolingual_offsets_mm=(0.0,),
            mesiodistal_offsets_mm=(0.0,),
            tilt_angles_deg=(bad_val,),  # type: ignore[arg-type]
            tilt_azimuths_deg=(0.0,),
            max_candidates=10,
        )
    with pytest.raises(PlannerError):
        SearchGridConfig(
            apical_offsets_mm=(0.0,),
            buccolingual_offsets_mm=(0.0,),
            mesiodistal_offsets_mm=(0.0,),
            tilt_angles_deg=(0.0,),
            tilt_azimuths_deg=(0.0,),
            max_candidates=bad_val,  # type: ignore[arg-type]
        )
    with pytest.raises(PlannerError):
        ProstheticTarget(
            site_fdi=46,
            ideal_platform_lps=(0.0, 0.0, 0.0),
            ideal_axis_lps=(bad_val, 0.0, -1.0),  # type: ignore[arg-type]
            buccolingual_dir_lps=(1.0, 0.0, 0.0),
        )


def test_fuzz_planner_zero_strictly_positive_thresholds() -> None:
    """Zero thresholds on strictly-positive MeasurementConfig & SearchGridConfig fields raise PlannerError."""
    for kw in (
        {"min_wall_mm": 0.0},
        {"depth_sample_step_mm": 0.0},
        {"surface_step_mm": 0.0},
        {"width_step_mm": 0.0},
        {"width_max_half_mm": 0.0},
    ):
        params: dict[str, Any] = {
            "config_version": "ZERO-CHK",
            "approved_by": SYNTH_REVIEWER,
            "min_wall_mm": 1.5,
            "error_budget_mm": 1.0,
        }
        params.update(kw)
        with pytest.raises(PlannerError):
            MeasurementConfig(**params)

    with pytest.raises(PlannerError):
        SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=0)
    with pytest.raises(PlannerError):
        SearchGridConfig((), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10)


@pytest.mark.parametrize(
    "bad_val",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
        np.array(True),
        np.array(1.0),
        "1.0",
        None,
        -0.5,
    ],
    ids=["nan", "pos_inf", "neg_inf", "True", "False", "np_true", "arr_true", "arr_float", "str", "None", "neg"],
)
def test_fuzz_adapter_config_hostile_scalars_and_vectors(compact_r46: dict[str, Any], bad_val: object) -> None:
    """Hostile scalars in AdapterMeasurementConfig, ideal vectors, and site_fdi fail closed with AdapterError."""
    vol = compact_r46["vol"]
    plan = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="SYN-1"
    )
    masks = {"bone": compact_r46["bone_lm"], "mandibular_canal": compact_r46["canal_lm"]}

    bad_cfgs = [
        AdapterMeasurementConfig(bad_val, 1.5, (1.0, 0.0, 0.0), (0.0, 5.0)),  # type: ignore[arg-type]
        AdapterMeasurementConfig(1.0, bad_val, (1.0, 0.0, 0.0), (0.0, 5.0)),  # type: ignore[arg-type]
        AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0, 0.0), (0.0, bad_val)),  # type: ignore[arg-type]
    ]
    # Negative finite component (-0.5) is a valid direction vector coordinate, whereas non-finite/bool/str/None are not.
    if not (isinstance(bad_val, float) and math.isfinite(bad_val)):
        bad_cfgs.append(AdapterMeasurementConfig(1.0, 1.5, (bad_val, 0.0, 0.0), (0.0, 5.0)))  # type: ignore[arg-type]
    for bcfg in bad_cfgs:
        with pytest.raises(AdapterError):
            build_candidate("FUZZ-AD", plan, vol, masks, metric_names=("in_catalog",), config=bcfg)

    valid_cfg = AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0, 0.0), (0.0, 5.0))
    if bad_val is not None:
        with pytest.raises(AdapterError):
            build_candidate(
                "FUZZ-FDI",
                plan,
                vol,
                masks,
                metric_names=("in_catalog",),
                config=valid_cfg,
                site_fdi=bad_val,  # type: ignore[arg-type]
            )
    if not (isinstance(bad_val, float) and math.isfinite(bad_val)):
        with pytest.raises(AdapterError):
            build_candidate(
                "FUZZ-IDEAL-AX",
                plan,
                vol,
                masks,
                metric_names=("prosthetic_angle_deg",),
                config=valid_cfg,
                ideal_axis_lps=(bad_val, 0.0, -1.0),  # type: ignore[arg-type]
            )
        with pytest.raises(AdapterError):
            build_candidate(
                "FUZZ-IDEAL-ENT",
                plan,
                vol,
                masks,
                metric_names=("platform_offset_mm",),
                config=valid_cfg,
                ideal_entry_lps=(bad_val, 0.0, -21.0),  # type: ignore[arg-type]
            )


def test_fuzz_adapter_zero_min_wall_collinear_bl_and_empty_depths(compact_r46: dict[str, Any]) -> None:
    """Zero min_wall_mm, zero/collinear bl_dir_lps, and empty depths_mm raise AdapterError."""
    vol = compact_r46["vol"]
    plan = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="SYN-1"
    )
    masks = {"bone": compact_r46["bone_lm"]}
    for bcfg in (
        AdapterMeasurementConfig(1.0, 0.0, (1.0, 0.0, 0.0), (0.0, 5.0)),
        AdapterMeasurementConfig(1.0, 1.5, (0.0, 0.0, 0.0), (0.0, 5.0)),
        AdapterMeasurementConfig(1.0, 1.5, (0.0, 0.0, -1.0), (0.0, 5.0)),  # collinear with plan.axis_lps
        AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0, 0.0), ()),
    ):
        with pytest.raises(AdapterError):
            build_candidate("BAD-AD-EDGE", plan, vol, masks, metric_names=("min_ridge_width_mm",), config=bcfg)


def test_fuzz_adapter_empty_unknown_and_non_seq_metric_names(compact_r46: dict[str, Any]) -> None:
    """Empty, unknown, bare-str, bool, or non-sequence metric_names raise AdapterError."""
    vol = compact_r46["vol"]
    plan = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="SYN-1"
    )
    masks = {"bone": compact_r46["bone_lm"]}
    cfg = AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0, 0.0), (0.0, 5.0))

    for bad_metrics in (
        (),
        [],
        "",
        "clearance_canal_mm",
        None,
        42,
        ("clearance_ian_mm",),
        ("nonexistent_metric",),
        (None,),
        (True,),
        (np.bool_(True),),
    ):
        with pytest.raises(AdapterError):
            build_candidate("BAD-MN", plan, vol, masks, metric_names=bad_metrics, config=cfg)  # type: ignore[arg-type]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.decision.adapter._require_metric_names does not check for duplicates, "
        "silently accepting duplicate metric_names instead of raising AdapterError fail-closed"
    ),
)
def test_fuzz_adapter_duplicate_metric_names_fail_closed_bug(compact_r46: dict[str, Any]) -> None:
    """Duplicate metric_names must raise AdapterError fail-closed (consistent with DecisionConfig duplicate checks)."""
    vol = compact_r46["vol"]
    plan = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="SYN-1"
    )
    cfg = AdapterMeasurementConfig(1.0, 1.5, (1.0, 0.0, 0.0), (0.0, 5.0))
    with pytest.raises(AdapterError):
        build_candidate(
            "DUP-MN",
            plan,
            vol,
            {"bone": compact_r46["bone_lm"], "mandibular_canal": compact_r46["canal_lm"]},
            metric_names=("clearance_canal_mm", "clearance_canal_mm"),
            config=cfg,
        )


@pytest.mark.parametrize("fdi", [31, 36, 46, 48])
@pytest.mark.parametrize("sinus_graft", ["sinus_lift_crestal", "sinus_lift_lateral"])
def test_fuzz_mandibular_fdi_with_sinus_lift_rejected_planner_and_adapter(
    compact_r46: dict[str, Any], fdi: int, sinus_graft: str
) -> None:
    """Anatomical contradiction: mandibular FDI paired with sinus_lift_* raises PlannerError / AdapterError."""
    vol = compact_r46["vol"]
    prost = ProstheticTarget(fdi, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    pin = PlannerInput(
        case_ref=f"MAND-SINUS-{fdi}",
        volume=vol,
        masks=AnatomyMasks(bone=compact_r46["bone_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0")],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10),
            _make_meas_cfg(),
            include_non_graft_baseline=False,
        ),
        graft_scenarios=(GraftScenario(sinus_graft, SYNTH_REVIEWER, target_bone=None),),  # type: ignore[arg-type]
    )
    with pytest.raises(PlannerError):
        plan_candidates(pin)

    plan_bad = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], sinus_graft, None, catalog_ref="SYN-1"
    )
    with pytest.raises(AdapterError):
        build_candidate(
            "MAND-SINUS-AD",
            plan_bad,
            vol,
            {"bone": compact_r46["bone_lm"]},
            metric_names=("in_catalog",),
            config=AdapterMeasurementConfig(1.0, 1.5, compact_r46["bl_dir_lps"], (0.0, 5.0)),
            site_fdi=fdi,
        )


@pytest.mark.parametrize(
    "ai_actor",
    [
        "ai",
        "AI_Doctor",
        "claude-3.5",
        "Gemini-Pro",
        "GPT4o",
        "neon",
        "Carbon",
        "hydrogen",
        "antigravity",
        "subagent",
        "Dr. Bot",
        "ai01",
        "None",
        "null",
        "",
        "   ",
        "SYNTHETIC-REVIEWER-1 ",
        " SYNTHETIC-REVIEWER-1",
        "unlisted-clinician",
        None,
        True,
        np.bool_(True),
    ],
)
def test_fuzz_ai_and_unlisted_reviewer_names_rejected_everywhere(ai_actor: object) -> None:
    """AI/agent/unlisted/whitespace/non-str reviewer names are blocked across DecisionConfig and Planner configs."""
    with pytest.raises(DecisionError):
        DecisionConfig(
            version="AI-CHK",
            approved_by=ai_actor,  # type: ignore[arg-type]
            constraints=(),
            objectives=(Objective("clearance_canal_mm", "max"),),
        )
    with pytest.raises(DecisionError):
        DecisionConfig.from_dict(
            {
                "version": "AI-CHK",
                "approved_by": ai_actor,
                "constraints": [],
                "objectives": [{"metric": "clearance_canal_mm", "sense": "max"}],
            }
        )
    with pytest.raises(PlannerError):
        MeasurementConfig(
            config_version="AI-MEAS",
            approved_by=ai_actor,  # type: ignore[arg-type]
            min_wall_mm=1.5,
            error_budget_mm=1.0,
        )
    with pytest.raises(PlannerError):
        CatalogMetadata(
            catalog_id="AI-CAT",
            version="1.0",
            approved_by=ai_actor,  # type: ignore[arg-type]
            source="synthetic",
        )
    with pytest.raises(PlannerError):
        GraftScenario(
            graft_type="gbr",
            indicated_by=ai_actor,  # type: ignore[arg-type]
            target_bone=None,
        )


def test_fuzz_decision_constraints_and_candidate_hostile_metrics(compact_r46: dict[str, Any]) -> None:
    """Hostile values in Constraint thresholds raise DecisionError; in Candidate.metrics isolate & reject cleanly."""
    for bad_thr in (
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
        np.array(True),
        np.array(2.0),
        "2.0",
        None,
    ):
        with pytest.raises(DecisionError):
            Constraint("C-BAD", "clearance_canal_mm", ">=", bad_thr, source="synthetic-test")

    for bad_eq in (float("nan"), float("inf"), float("-inf"), np.array(True), np.array(1.0), None):
        with pytest.raises(DecisionError):
            Constraint("C-BAD-EQ", "in_catalog", "==", bad_eq, source="synthetic-test")

    plan = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="SYN-1"
    )
    dcfg = DecisionConfig(
        version="FUZZ-DE",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-CAN", "clearance_canal_mm", ">=", 2.0, "synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, "synthetic-test"),
        ),
        objectives=(Objective("prosthetic_angle_deg", "min"),),
    )
    hostile_vals = [
        ("NAN", float("nan")),
        ("PINF", float("inf")),
        ("NINF", float("-inf")),
        ("BOOL", True),
        ("NPBOOL", np.bool_(True)),
        ("ARRBOOL", np.array(True)),
        ("ARRNUM", np.array(5.0)),
        ("STR", "5.0"),
        ("NONE", None),
    ]
    cands = [
        Candidate(f"BAD-C-{tag}", plan, {"clearance_canal_mm": val, "in_catalog": True, "prosthetic_angle_deg": 0.0})
        for tag, val in hostile_vals
    ]
    cands.append(Candidate("BAD-CAT-ARR", plan, {"clearance_canal_mm": 4.0, "in_catalog": np.array(True), "prosthetic_angle_deg": 0.0}))
    cands.append(Candidate("BAD-CAT-INT", plan, {"clearance_canal_mm": 4.0, "in_catalog": 1, "prosthetic_angle_deg": 0.0}))
    cands.append(Candidate("BAD-OBJ-ARR", plan, {"clearance_canal_mm": 4.0, "in_catalog": True, "prosthetic_angle_deg": np.array(0.0)}))
    cands.append(Candidate("GOOD-1", plan, {"clearance_canal_mm": 4.0, "in_catalog": True, "prosthetic_angle_deg": 0.0}))

    res = decide(cands, dcfg)
    assert res.pareto == ["GOOD-1"]
    assert res.presented == ["GOOD-1"]
    for c in cands:
        if c.id != "GOOD-1":
            assert c.id in res.rejected and len(res.rejected[c.id]) >= 1


def test_fuzz_planner_masks_none_empty_bare_ndarray_and_half_voxel_shifted_affine(compact_r46: dict[str, Any]) -> None:
    """Planner fails closed on None bone, empty bone, bare ndarray, and 0.5-voxel shifted affine; empty risk mask -> None."""
    vol = compact_r46["vol"]
    bone_lm = compact_r46["bone_lm"]
    canal_lm = compact_r46["canal_lm"]
    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    base_cfg = PlannerConfig(SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10), _make_meas_cfg())
    items = [_make_catalog_item("SYNTH-4.0x10.0")]

    # 1. bone=None -> PlannerError
    with pytest.raises(PlannerError):
        AnatomyMasks(bone=None)  # type: ignore[arg-type]

    # 2. empty bone -> PlannerError
    empty_lm = LabelMap.from_volume(np.zeros_like(bone_lm.data), vol)
    with pytest.raises(PlannerError):
        plan_candidates(
            PlannerInput("EMP-B", vol, AnatomyMasks(bone=empty_lm), prost, items, _make_catalog_meta(), base_cfg)
        )

    # 3. bare ndarray without affine on bone, canal, or target_bone -> PlannerError
    with pytest.raises(PlannerError):
        plan_candidates(
            PlannerInput("BARE-B", vol, AnatomyMasks(bone=bone_lm.data), prost, items, _make_catalog_meta(), base_cfg)  # type: ignore[arg-type]
        )
    with pytest.raises(PlannerError):
        plan_candidates(
            PlannerInput(
                "BARE-C",
                vol,
                AnatomyMasks(bone=bone_lm, mandibular_canal=canal_lm.data),  # type: ignore[arg-type]
                prost,
                items,
                _make_catalog_meta(),
                base_cfg,
            )
        )
    with pytest.raises(PlannerError):
        plan_candidates(
            PlannerInput(
                "BARE-T",
                vol,
                AnatomyMasks(bone=bone_lm),
                prost,
                items,
                _make_catalog_meta(),
                base_cfg,
                graft_scenarios=(GraftScenario("gbr", SYNTH_REVIEWER, target_bone=bone_lm.data),),
            )
        )

    # 4. Half-voxel shifted affine on bone, canal, or target_bone -> GeometryError
    shifted_aff = vol.affine.copy()
    shifted_aff[0, 3] += 0.5 * vol.spacing[0]
    shifted_bone = LabelMap(bone_lm.data, shifted_aff)
    shifted_canal = LabelMap(canal_lm.data, shifted_aff)
    with pytest.raises(GeometryError):
        plan_candidates(
            PlannerInput("SH-B", vol, AnatomyMasks(bone=shifted_bone), prost, items, _make_catalog_meta(), base_cfg)
        )
    with pytest.raises(GeometryError):
        plan_candidates(
            PlannerInput(
                "SH-C",
                vol,
                AnatomyMasks(bone=bone_lm, mandibular_canal=shifted_canal),
                prost,
                items,
                _make_catalog_meta(),
                base_cfg,
            )
        )
    with pytest.raises(GeometryError):
        plan_candidates(
            PlannerInput(
                "SH-T",
                vol,
                AnatomyMasks(bone=bone_lm),
                prost,
                items,
                _make_catalog_meta(),
                base_cfg,
                graft_scenarios=(GraftScenario("gbr", SYNTH_REVIEWER, target_bone=shifted_bone),),
            )
        )

    # 5. Empty optional risk masks -> strictly None metrics (NEVER 0.0 or False!)
    c_emp_risk = plan_candidates(
        PlannerInput(
            "EMP-RISK",
            vol,
            AnatomyMasks(bone=bone_lm, mandibular_canal=empty_lm, adjacent_roots=empty_lm),
            prost,
            items,
            _make_catalog_meta(),
            base_cfg,
        )
    )[0]
    for k in (
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
        "clearance_root_mm",
        "clearance_root_effective_mm",
        "collision_root",
    ):
        assert c_emp_risk.metrics[k] is None


def test_fuzz_adapter_masks_none_empty_bare_ndarray_and_half_voxel_shifted_affine(compact_r46: dict[str, Any]) -> None:
    """Adapter fails closed to None metrics on None/empty/bare/half-voxel-shifted masks, and decide rejects."""
    vol = compact_r46["vol"]
    bone_lm = compact_r46["bone_lm"]
    canal_lm = compact_r46["canal_lm"]
    empty_lm = LabelMap.from_volume(np.zeros_like(bone_lm.data), vol)
    shifted_aff = vol.affine.copy()
    shifted_aff[2, 3] += 0.5 * vol.spacing[2]
    shifted_bone = LabelMap(bone_lm.data, shifted_aff)
    shifted_canal = LabelMap(canal_lm.data, shifted_aff)

    plan_gbr = ImplantPlan(
        "standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "gbr", None, catalog_ref="SYN-1"
    )
    cfg = AdapterMeasurementConfig(SYNTH_ERROR_BUDGET_MM, SYNTH_MIN_WALL_MM, compact_r46["bl_dir_lps"], (0.0, 5.0, 10.0))
    mnames = (
        "clearance_canal_mm",
        "clearance_canal_effective_mm",
        "collision_canal",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
        "planned_graft_volume_mm3",
    )
    corrupt_mask_sets = [
        ("NONE", {"bone": None, "mandibular_canal": None, "target_bone": None}),
        ("EMPTY", {"bone": empty_lm, "mandibular_canal": empty_lm, "target_bone": empty_lm}),
        ("BARE", {"bone": bone_lm.data, "mandibular_canal": canal_lm.data, "target_bone": compact_r46["target_lm"].data}),
        ("SHIFTED", {"bone": shifted_bone, "mandibular_canal": shifted_canal, "target_bone": shifted_bone}),
    ]
    dcfg = DecisionConfig(
        version="MASK-FUZZ-DE",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-CAN", "clearance_canal_mm", ">=", 2.0, "synthetic-test"),
            Constraint("C-W", "min_ridge_width_mm", ">=", 4.0, "synthetic-test"),
        ),
        objectives=(Objective("planned_graft_volume_mm3", "min"),),
    )
    for tag, mdict in corrupt_mask_sets:
        cand = build_candidate(f"AD-{tag}", plan_gbr, vol, mdict, metric_names=mnames, config=cfg)
        for k in mnames:
            assert cand.metrics[k] is None, f"{tag}.{k} must be None, got {cand.metrics[k]!r}"
        res = decide([cand], dcfg)
        assert res.no_feasible is True and res.pareto == []
        assert cand.id in res.rejected


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.planner.plan_with_diagnostics accepts an all-False empty LabelMap as GraftScenario.target_bone "
        "and reports planned_graft_volume_mm3=0.0 instead of failing closed (None or PlannerError), "
        "violating AGENTS.md Rule 5 and diverging from ivn.decision.adapter (which returns None)"
    ),
)
def test_fuzz_planner_empty_target_bone_gbr_fail_closed_bug(compact_r46: dict[str, Any]) -> None:
    """Empty all-False target_bone in a GBR GraftScenario must fail closed (None or PlannerError), never 0.0."""
    vol = compact_r46["vol"]
    empty_lm = LabelMap.from_volume(np.zeros_like(compact_r46["bone_lm"].data), vol)
    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    pin = PlannerInput(
        case_ref="EMPTY-TGT-GBR",
        volume=vol,
        masks=AnatomyMasks(bone=compact_r46["bone_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0")],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(
            SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10),
            _make_meas_cfg(),
            include_non_graft_baseline=False,
        ),
        graft_scenarios=(GraftScenario("gbr", SYNTH_REVIEWER, target_bone=empty_lm),),
    )
    try:
        cands = plan_candidates(pin)
    except PlannerError:
        return
    assert cands[0].metrics["planned_graft_volume_mm3"] is None
    assert cands[0].plan.graft_volume_mm3 is None


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.geom.geometry.clearance_to_structure does not validate error_budget_mm "
        "(unlike clearance_to_adjacent_roots), silently accepting bool/np.bool_/NaN/Inf/negative budgets "
        "and inflating value_after_budget_mm on negative budgets"
    ),
)
def test_fuzz_clearance_to_structure_unvalidated_error_budget_bug(compact_r46: dict[str, Any]) -> None:
    """Direct clearance_to_structure must reject bool, np.bool_, NaN, Inf, negative, and str error_budget_mm with GeometryError."""
    imp = Implant(compact_r46["platform_lps"], (0.0, 0.0, -31.0), 4.0, "SYN-1")
    for bad_eb in (True, np.bool_(True), float("nan"), float("inf"), float("-inf"), -1.0, "1.0"):
        with pytest.raises(GeometryError):
            clearance_to_structure(
                imp,
                compact_r46["canal_lm"],
                compact_r46["vol"],
                error_budget_mm=bad_eb,  # type: ignore[arg-type]
                structure_name="mandibular_canal",
            )


@pytest.mark.parametrize(
    "bad_vol",
    [None, True, False, np.bool_(True), np.array(True), np.array(0.5), float("nan"), float("inf"), float("-inf"), -0.01, "0.5"],
)
def test_fuzz_cost_graft_units_hostile_inputs(bad_vol: object) -> None:
    """ivn.cost.graft_units rejects bool, np.bool_, ndarray, NaN, Inf, negative, str, and None with CostError."""
    with pytest.raises(CostError):
        graft_units(bad_vol)  # type: ignore[arg-type]


def test_fuzz_non_lps_frame_mismatched_spacing_and_combinatorial_guard(compact_r46: dict[str, Any]) -> None:
    """Non-LPS frames, spacing/affine mismatch, max_candidates overflow, and empty scenarios fail closed."""
    vol = compact_r46["vol"]
    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    items = [_make_catalog_item("SYNTH-4.0x10.0")]

    with pytest.raises(PlannerError):
        ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"], frame="RAS")

    ras_vol = Volume(vol.data, vol.affine.copy(), vol.spacing, vol.series_uid, provenance={"frame": "RAS"})
    bad_sp_vol = Volume(vol.data, vol.affine.copy(), (1.0, 1.0, 1.0), vol.series_uid, provenance={"frame": "CBCT_LPS"})
    base_cfg = PlannerConfig(SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10), _make_meas_cfg())

    for bad_vol in (ras_vol, bad_sp_vol):
        with pytest.raises(PlannerError):
            plan_candidates(PlannerInput("BAD-VOL", bad_vol, AnatomyMasks(bone=compact_r46["bone_lm"]), prost, items, _make_catalog_meta(), base_cfg))
        with pytest.raises(AdapterError):
            build_candidate(
                "BAD-VOL-AD",
                ImplantPlan("standard", 4.0, 10.0, compact_r46["platform_lps"], compact_r46["axis_lps"], "none", None, catalog_ref="SYN-1"),
                bad_vol,
                {"bone": compact_r46["bone_lm"]},
                metric_names=("in_catalog",),
                config=AdapterMeasurementConfig(1.0, 1.5, compact_r46["bl_dir_lps"], (0.0, 5.0)),
            )

    # Combinatorial guard: 4 poses > max_candidates=3 -> PlannerError
    overflow_cfg = PlannerConfig(SearchGridConfig((0.0, 1.0), (0.0, 0.5), (0.0,), (0.0,), (0.0,), max_candidates=3), _make_meas_cfg())
    with pytest.raises(PlannerError):
        plan_candidates(PlannerInput("OVERFLOW", vol, AnatomyMasks(bone=compact_r46["bone_lm"]), prost, items, _make_catalog_meta(), overflow_cfg))

    # Zero scenarios (include_non_graft_baseline=False and graft_scenarios=()) -> PlannerError
    no_sc_cfg = PlannerConfig(
        SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10),
        _make_meas_cfg(),
        include_non_graft_baseline=False,
    )
    with pytest.raises(PlannerError):
        plan_candidates(PlannerInput("NO-SC", vol, AnatomyMasks(bone=compact_r46["bone_lm"]), prost, items, _make_catalog_meta(), no_sc_cfg))

    # Non-zero tilt with empty azimuths -> PlannerError
    with pytest.raises(PlannerError):
        SearchGridConfig((0.0,), (0.0,), (0.0,), (15.0,), (), max_candidates=10)


# ===========================================================================
# AXIS 8: Direct Planner <-> Adapter Equivalence Matrix + Identical decide()
# ===========================================================================


@pytest.fixture(scope="module")
def dicom_r46_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    d = tmp_path_factory.mktemp("harden_dicom_r46")
    P.write_phantom(d, noise_sd=0.0, seed=0)
    vol = load_series(d)
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    bone_arr = P.bone_fn(x, y, z)
    canal_arr = P.canal_fn(x, y, z)
    roots_arr = (
        (((x ** 2) + ((y - 7.0) ** 2) <= 2.0 ** 2) | ((x ** 2) + ((y + 7.0) ** 2) <= 2.0 ** 2))
        & (z >= -35.0)
        & (z <= P.CREST_Z)
    )
    bone_lm = LabelMap.from_volume(bone_arr, vol)
    canal_lm = LabelMap.from_volume(canal_arr, vol)
    roots_lm = LabelMap.from_volume(roots_arr, vol)
    occ = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=5)
    target_occ = occ.union_with(bone_lm)
    return {
        "vol": vol,
        "bone_lm": bone_lm,
        "canal_lm": canal_lm,
        "roots_lm": roots_lm,
        "target_occ": target_occ,
    }


@pytest.fixture(scope="module")
def dicom_r16_pair(tmp_path_factory: pytest.TempPathFactory) -> dict[float, dict[str, Any]]:
    envs: dict[float, dict[str, Any]] = {}
    for idx, muc in enumerate((0.0, 4.0)):
        d = tmp_path_factory.mktemp(f"harden_dicom_r16_m{int(muc)}")
        meta = PS.write_sinus_phantom(d, mucosa_thickness_mm=muc, noise_sd=0.0, seed=idx)
        vol = load_series(d)
        bone_lm = LabelMap.from_volume(meta["bone_mask"], vol)
        air_lm = LabelMap.from_volume(meta["air_mask"], vol)
        mucosa_lm = LabelMap.from_volume(meta["mucosa_mask"], vol)
        x, y, z = P.voxel_world(vol.affine, vol.data.shape)
        lift_box = (
            (np.abs(x) <= 4.0)
            & (np.abs(y) <= 4.0)
            & (z >= PS.SINUS_FLOOR_Z)
            & (z <= PS.SINUS_FLOOR_Z + 4.0)
        )
        target_lift_lm = LabelMap.from_volume(bone_lm.data | lift_box, vol)
        envs[muc] = {
            "vol": vol,
            "bone_lm": bone_lm,
            "air_lm": air_lm,
            "mucosa_lm": mucosa_lm,
            "target_lift_lm": target_lift_lm,
        }
    return envs


def test_equivalence_matrix_r46_dicom_crestal_subcrestal_oblique_gbr_and_non_graft_with_decide(
    dicom_r46_env: dict[str, Any],
) -> None:
    """DICOM R46 matrix (crestal, 1 mm subcrestal, 15 deg oblique, non-graft & GBR): <= 1e-6 parity & identical decide."""
    vol = dicom_r46_env["vol"]
    prost = ProstheticTarget(46, (0.0, 0.0, P.CREST_Z), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    meas = _make_meas_cfg()
    grid = SearchGridConfig(
        apical_offsets_mm=(0.0, 1.0, 6.5),  # crestal, 1 mm subcrestal, deep canal collision
        buccolingual_offsets_mm=(0.0, 0.5),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0, 15.0),
        tilt_azimuths_deg=(30.0,),
        max_candidates=120,
    )
    items = [
        _make_catalog_item("SYNTH-3.0x10.0", diameter_mm=3.0, length_mm=10.0, kind="narrow"),
        _make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0, kind="standard"),
    ]
    planner_cost = CostInputs(
        price_catalog=SYNTH_PRICE_CATALOG,
        today_iso=SYNTH_TODAY_ISO,
        base_items=("abutment", "crown_zirconia"),
        graft_items_by_type={"gbr": ("membrane",)},
        implant_item_key_by_ref={"SYNTH-3.0x10.0": "fixture_narrow", "SYNTH-4.0x10.0": "fixture_std"},
    )
    adapter_cost = {
        "price_catalog": SYNTH_PRICE_CATALOG,
        "today_iso": SYNTH_TODAY_ISO,
        "base_items": ("abutment", "crown_zirconia"),
        "items_by_catalog_ref": {
            "SYNTH-3.0x10.0": ("fixture_narrow",),
            "SYNTH-4.0x10.0": ("fixture_std",),
        },
        "graft_items_by_type": {"gbr": ("membrane",)},
    }
    pin = PlannerInput(
        case_ref="EQUIV-MAT-R46",
        volume=vol,
        masks=AnatomyMasks(
            bone=dicom_r46_env["bone_lm"],
            mandibular_canal=dicom_r46_env["canal_lm"],
            adjacent_roots=dicom_r46_env["roots_lm"],
        ),
        prosthetic=prost,
        catalog=items,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid, measurement=meas, cost_inputs=planner_cost),
        graft_scenarios=(GraftScenario("gbr", SYNTH_REVIEWER, target_bone=dicom_r46_env["target_occ"]),),
    )
    pcands = plan_candidates(pin)
    acands = _adapter_mirror_candidates(
        pcands,
        vol=vol,
        masks_base={
            "bone": dicom_r46_env["bone_lm"],
            "mandibular_canal": dicom_r46_env["canal_lm"],
            "adjacent_roots": dicom_r46_env["roots_lm"],
        },
        prosthetic=prost,
        meas=meas,
        target_bone_by_graft={"gbr": dicom_r46_env["target_occ"]},
        adapter_cost_inputs=adapter_cost,
    )
    assert len(pcands) == 48

    for pc, ac in zip(pcands, acands):
        for key in SHARED_PARITY_METRICS:
            if pc.plan.graft_type == "gbr" and key in ("min_ridge_width_mm", "max_width_deficit_mm"):
                continue
            _assert_metric_parity(ac.metrics[key], pc.metrics[key], f"r46.{pc.id}.{key}")

    dcfg = DecisionConfig(
        version="MAT-R46-DE",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-CAN", "clearance_canal_effective_mm", ">=", 1.5, "synthetic-test"),
            Constraint("C-COL-C", "collision_canal", "==", False, "synthetic-test"),
            Constraint("C-COL-R", "collision_root", "==", False, "synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, "synthetic-test"),
        ),
        objectives=(
            Objective("estimated_cost_vnd", "min"),
            Objective("intervention_level", "min"),
            Objective("prosthetic_angle_deg", "min"),
            Objective("clearance_canal_mm", "max"),
        ),
    )
    res_p = decide(pcands, dcfg)
    res_a = decide(acands, dcfg)
    _assert_decide_parity(res_p, res_a)
    assert len(res_p.pareto) >= 1 and len(res_p.rejected) >= 1


@pytest.mark.parametrize("mucosa_mm", [0.0, 4.0], ids=["mucosa_0mm", "mucosa_4mm"])
def test_equivalence_matrix_r16_dicom_crestal_subcrestal_oblique_lift_with_decide(
    dicom_r16_pair: dict[float, dict[str, Any]], mucosa_mm: float
) -> None:
    """DICOM R16 matrix (0 & 4 mm mucosa; crestal, 1 mm subcrestal, 15 deg oblique; non-graft & lifts): <= 1e-6 parity & identical decide."""
    env = dicom_r16_pair[mucosa_mm]
    vol = env["vol"]
    prost = ProstheticTarget(16, (0.0, 0.0, PS.CREST_Z + 0.3), PS.AXIS_LPS, (1.0, 0.0, 0.0))
    meas = _make_meas_cfg()
    grid = SearchGridConfig(
        apical_offsets_mm=(0.0, 1.0),  # crestal vs 1 mm subcrestal
        buccolingual_offsets_mm=(0.0,),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0, 15.0),
        tilt_azimuths_deg=(30.0,),
        max_candidates=100,
    )
    items = [
        _make_catalog_item("SYNTH-4.0x4.0-SHORT", diameter_mm=4.0, length_mm=4.0, kind="short"),
        _make_catalog_item("SYNTH-4.0x8.0-STD", diameter_mm=4.0, length_mm=8.0, kind="standard"),
    ]
    planner_cost = CostInputs(
        price_catalog=SYNTH_PRICE_CATALOG,
        today_iso=SYNTH_TODAY_ISO,
        base_items=("abutment", "crown_zirconia"),
        graft_items_by_type={
            "sinus_lift_crestal": ("sinus_lift_closed",),
            "sinus_lift_lateral": ("sinus_lift_open",),
        },
        implant_item_key_by_ref={
            "SYNTH-4.0x4.0-SHORT": "fixture_short",
            "SYNTH-4.0x8.0-STD": "fixture_std",
        },
    )
    adapter_cost = {
        "price_catalog": SYNTH_PRICE_CATALOG,
        "today_iso": SYNTH_TODAY_ISO,
        "base_items": ("abutment", "crown_zirconia"),
        "items_by_catalog_ref": {
            "SYNTH-4.0x4.0-SHORT": ("fixture_short",),
            "SYNTH-4.0x8.0-STD": ("fixture_std",),
        },
        "graft_items_by_type": {
            "sinus_lift_crestal": ("sinus_lift_closed",),
            "sinus_lift_lateral": ("sinus_lift_open",),
        },
    }
    pin = PlannerInput(
        case_ref=f"EQUIV-MAT-R16-M{int(mucosa_mm)}",
        volume=vol,
        masks=AnatomyMasks(
            bone=env["bone_lm"],
            maxillary_sinus=env["air_lm"],
            sinus_mucosa=env["mucosa_lm"] if mucosa_mm > 0.0 else None,
        ),
        prosthetic=prost,
        catalog=items,
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(search_grid=grid, measurement=meas, cost_inputs=planner_cost),
        graft_scenarios=(
            GraftScenario("sinus_lift_crestal", SYNTH_REVIEWER, target_bone=env["target_lift_lm"]),
            GraftScenario("sinus_lift_lateral", SYNTH_REVIEWER, target_bone=env["target_lift_lm"]),
        ),
    )
    pcands = plan_candidates(pin)
    acands = _adapter_mirror_candidates(
        pcands,
        vol=vol,
        masks_base={"bone": env["bone_lm"], "maxillary_sinus": env["air_lm"]},
        prosthetic=prost,
        meas=meas,
        target_bone_by_graft={
            "sinus_lift_crestal": env["target_lift_lm"],
            "sinus_lift_lateral": env["target_lift_lm"],
        },
        adapter_cost_inputs=adapter_cost,
    )
    assert len(pcands) == 24

    for pc, ac in zip(pcands, acands):
        for key in SHARED_PARITY_METRICS:
            if pc.plan.graft_type != "none" and key in ("min_ridge_width_mm", "max_width_deficit_mm"):
                continue
            _assert_metric_parity(ac.metrics[key], pc.metrics[key], f"r16_m{int(mucosa_mm)}.{pc.id}.{key}")

    # Verify subcrestal (+1.0 mm) increases sinus_lift_mm by ~1.0 mm while RBH remains unchanged.
    crestal_lift = next(
        c for c in pcands if c.plan.graft_type == "sinus_lift_crestal" and c.plan.length_mm == 8.0 and c.metrics["platform_offset_mm"] == 0.0 and c.metrics["prosthetic_angle_deg"] == 0.0
    )
    subcrestal_lift = next(
        c for c in pcands if c.plan.graft_type == "sinus_lift_crestal" and c.plan.length_mm == 8.0 and abs(c.metrics["platform_offset_mm"] - 1.0) < 1e-4 and c.metrics["prosthetic_angle_deg"] == 0.0
    )
    assert crestal_lift.metrics["residual_bone_height_mm"] == pytest.approx(
        subcrestal_lift.metrics["residual_bone_height_mm"], abs=1e-4
    )
    assert subcrestal_lift.metrics["sinus_lift_mm"] - crestal_lift.metrics["sinus_lift_mm"] == pytest.approx(1.0, abs=1e-4)
    # RBH must stay near 5.0 mm (never inflated by 4.0 mm mucosa).
    assert abs(crestal_lift.metrics["residual_bone_height_mm"] - PS.GT_RBH_MM) < 0.35

    dcfg = DecisionConfig(
        version=f"MAT-R16-DE-M{int(mucosa_mm)}",
        approved_by=SYNTH_REVIEWER,
        constraints=(
            Constraint("C-RBH", "residual_bone_height_mm", ">=", 4.0, "synthetic-test"),
            Constraint("C-SIN-LIFT", "sinus_lift_mm", "<=", 5.0, "synthetic-test"),
            Constraint("C-CAT", "in_catalog", "==", True, "synthetic-test"),
        ),
        objectives=(
            Objective("estimated_cost_vnd", "min"),
            Objective("intervention_level", "min"),
            Objective("sinus_lift_mm", "min"),
            Objective("prosthetic_angle_deg", "min"),
        ),
    )
    res_p = decide(pcands, dcfg)
    res_a = decide(acands, dcfg)
    _assert_decide_parity(res_p, res_a)
    assert len(res_p.pareto) >= 1


@pytest.mark.parametrize("error_budget_mm", [0.0, 5.0], ids=["budget_0mm", "budget_5mm"])
def test_equivalence_matrix_zero_and_large_error_budget_parity(
    compact_r46: dict[str, Any], error_budget_mm: float
) -> None:
    """Zero and large error budgets (forcing negative effective clearances) preserve <= 1e-6 planner <-> adapter parity."""
    vol = compact_r46["vol"]
    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    meas = _make_meas_cfg(error_budget_mm=error_budget_mm)
    pin = PlannerInput(
        case_ref=f"BUDGET-{int(error_budget_mm)}",
        volume=vol,
        masks=AnatomyMasks(bone=compact_r46["bone_lm"], mandibular_canal=compact_r46["canal_lm"], adjacent_roots=compact_r46["roots_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(SearchGridConfig((0.0, 1.0), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10), meas),
    )
    pcands = plan_candidates(pin)
    acands = _adapter_mirror_candidates(
        pcands,
        vol=vol,
        masks_base={"bone": compact_r46["bone_lm"], "mandibular_canal": compact_r46["canal_lm"], "adjacent_roots": compact_r46["roots_lm"]},
        prosthetic=prost,
        meas=meas,
    )
    for pc, ac in zip(pcands, acands):
        for key in SHARED_PARITY_METRICS:
            _assert_metric_parity(ac.metrics[key], pc.metrics[key], f"eb{error_budget_mm}.{pc.id}.{key}")
        if error_budget_mm == 0.0:
            assert pc.metrics["clearance_canal_effective_mm"] == pc.metrics["clearance_canal_mm"]
        else:
            assert pc.metrics["clearance_canal_effective_mm"] < 0.0


def test_equivalence_matrix_cost_graft_unit_boundaries_0_5cc(dicom_r46_env: dict[str, Any]) -> None:
    """0 cc (0 units), ~0.07 cc (1 unit), and >0.5 cc (2 units): exact planner <-> adapter cost & uncertainty parity."""
    vol = dicom_r46_env["vol"]
    bone_lm = dicom_r46_env["bone_lm"]
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    big_graft = (np.abs(x) <= 7.0) & (np.abs(y) <= 7.0) & (z >= -27.0) & (z <= -21.0)
    big_target_lm = LabelMap.from_volume(bone_lm.data | big_graft, vol)

    prost = ProstheticTarget(46, (0.0, 0.0, P.CREST_Z), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    meas = _make_meas_cfg()
    items = [_make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0)]
    planner_cost = CostInputs(
        price_catalog=SYNTH_PRICE_CATALOG,
        today_iso=SYNTH_TODAY_ISO,
        base_items=("abutment", "crown_zirconia"),
        graft_items_by_type={"gbr": ("membrane",)},
        implant_item_key_by_ref={"SYNTH-4.0x10.0": "fixture_std"},
    )
    adapter_cost = {
        "price_catalog": SYNTH_PRICE_CATALOG,
        "today_iso": SYNTH_TODAY_ISO,
        "base_items": ("abutment", "crown_zirconia"),
        "items_by_catalog_ref": {"SYNTH-4.0x10.0": ("fixture_std",)},
        "graft_items_by_type": {"gbr": ("membrane",)},
    }
    cases = [
        ("zero_cc", bone_lm, 23_500_000, False),           # 12M + 3M + 5M + 3.5M + 0*2.5M
        ("one_unit", dicom_r46_env["target_occ"], 26_000_000, True),  # + 1*2.5M
        ("two_units", big_target_lm, 28_500_000, True),    # + 2*2.5M
    ]
    for tag, tgt, exp_cost, exp_unc in cases:
        pin = PlannerInput(
            case_ref=f"COST-{tag}",
            volume=vol,
            masks=AnatomyMasks(bone=bone_lm, mandibular_canal=dicom_r46_env["canal_lm"]),
            prosthetic=prost,
            catalog=items,
            catalog_meta=_make_catalog_meta(),
            config=PlannerConfig(
                SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), max_candidates=10),
                meas,
                cost_inputs=planner_cost,
                include_non_graft_baseline=False,
            ),
            graft_scenarios=(GraftScenario("gbr", SYNTH_REVIEWER, target_bone=tgt),),
        )
        pc = plan_candidates(pin)[0]
        ac = _adapter_mirror_candidates(
            [pc],
            vol=vol,
            masks_base={"bone": bone_lm, "mandibular_canal": dicom_r46_env["canal_lm"]},
            prosthetic=prost,
            meas=meas,
            target_bone_by_graft={"gbr": tgt},
            adapter_cost_inputs=adapter_cost,
        )[0]
        assert pc.metrics["estimated_cost_vnd"] == exp_cost
        assert ac.metrics["estimated_cost_vnd"] == exp_cost
        assert pc.metrics["cost_has_uncertain_components"] is exp_unc
        assert ac.metrics["cost_has_uncertain_components"] is exp_unc
        _assert_metric_parity(ac.metrics["planned_graft_volume_mm3"], pc.metrics["planned_graft_volume_mm3"], f"{tag}.gv")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: ivn.planner rounds prosthetic_angle_deg and platform_offset_mm with round(..., 6) "
        "(violating R1 unrounded policy) while ivn.decision.adapter leaves them unrounded; on boundary "
        "angles like 17.0 deg (atan2=17.000000000000004) or multi-azimuth 1-ULP ties in Py3.9, decide() "
        "produces divergent feasible/Pareto decisions between planner and adapter"
    ),
)
def test_equivalence_planner_round6_vs_adapter_unrounded_angle_breaks_decide_parity_bug(
    compact_r46: dict[str, Any],
) -> None:
    """Planner round(prosthetic_angle_deg, 6) vs adapter unrounded angle_deg must not cause decide() disagreement."""
    vol = compact_r46["vol"]
    prost = ProstheticTarget(46, compact_r46["platform_lps"], compact_r46["axis_lps"], compact_r46["bl_dir_lps"])
    meas = _make_meas_cfg()
    pin = PlannerInput(
        case_ref="ANGLE-ROUND-PARITY",
        volume=vol,
        masks=AnatomyMasks(bone=compact_r46["bone_lm"], mandibular_canal=compact_r46["canal_lm"]),
        prosthetic=prost,
        catalog=[_make_catalog_item("SYNTH-4.0x10.0", diameter_mm=4.0, length_mm=10.0)],
        catalog_meta=_make_catalog_meta(),
        config=PlannerConfig(SearchGridConfig((0.0,), (0.0,), (0.0,), (17.0,), (0.0,), max_candidates=10), meas),
    )
    pcands = plan_candidates(pin)
    acands = _adapter_mirror_candidates(
        pcands,
        vol=vol,
        masks_base={"bone": compact_r46["bone_lm"], "mandibular_canal": compact_r46["canal_lm"]},
        prosthetic=prost,
        meas=meas,
    )
    dcfg = DecisionConfig(
        version="ANGLE-BOUND-17",
        approved_by=SYNTH_REVIEWER,
        constraints=(Constraint("C-ANG", "prosthetic_angle_deg", "<=", 17.0, "synthetic-test"),),
        objectives=(Objective("clearance_canal_mm", "max"),),
    )
    _assert_decide_parity(decide(pcands, dcfg), decide(acands, dcfg))
