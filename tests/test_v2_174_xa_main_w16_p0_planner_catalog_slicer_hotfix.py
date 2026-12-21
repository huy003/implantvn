"""V2-174-P0-W16-PLANNER-SLICER: Regression suite closing all 8 assigned Wave-16
Planner/Catalog & Slicer findings from docs/audit/XA_VERIFY_MAIN_W16.md across
9/9 rigid SE(3) poses at ~1000 mm translation.

100% SYNTHETIC — zero patient data, zero legacy branding, Python 3.9 AST clean.

Covers:
  - P0-05 (ivn/planner.py, ivn/catalog_select.py): Collar + offset body pair-testing
    solids built for EVERY nonzero collar_height_mm > 0 (wider, equal platform == body,
    narrower platform < body, and apical_dome_height_mm > 0).
  - P0-06 (ivn/catalog.py, ivn/catalog_select.py, ivn/planner.py): Persist & compare
    platform_diameter_mm, collar_height_mm, and apical_dome_height_mm (with normalized
    aliases) across ReviewedImplant, ParametricImplantSpec.from_entry, and review_catalog.
  - P1-02 (ivn/catalog.py): Canonical ivn.phi_f06_guard PHI markers AND F06 quantitative
    bone density checks enforced across source_note and all commercial catalog strings/keys
    with zero echo.
  - P0-07 (ivn/planner.py): Resolved full implant profile bound onto returned Candidate.plan
    and ReviewedImplant so collar canal rejections are preserved and downstream replay
    receives complete collar geometry.
  - P0-08 (slicer/ImplantVN/ImplantVNLib/logic/ios_close_step.py): Cached IOS closure &
    report bound to mesh content SHA-256, case/frame/transform context, and closure params,
    revalidating and rebuilding on replacement or mutation across 1000 mm poses.
  - P1-01 (slicer/ImplantVN/ImplantVNLib/logic/real_fdi.py): Gaps spanning the midline or
    unresolved within angular bin uncertainty return ok=False, ambiguous=True,
    suggested_fdi=None across poses while preserving unambiguous unilateral gaps.
  - P1-04 (slicer/ImplantVN/ImplantVNLib/logic/mrml_bridge.py): Canonical
    ivn.geom.grid.validate_voxel_affine enforced in both IJK directions so sheared
    non-orthogonal voxel grids raise MRMLBridgeError (FrameError & GeometryError).
  - P1-05 (slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py): Recursive duplicate
    JSON keys and non-finite JSON floats/constants (1e999, NaN, Infinity) rejected across
    all segmentation metadata & manifests, with allow_nan=False verified.
  - P2-02 (ivn/planner.py): Collar/body surface sampling ring basis anchored to the
    SE(3)-covariant voxel orientation frame with ULP-stabilized apex distance so rigid
    motion preserves identical clearance decisions across all 9/9 poses.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_MODULE_DIR = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(SLICER_MODULE_DIR))

from ImplantVNLib.logic import (  # noqa: E402
    ios_close_step as st,
    mrml_bridge as mb,
    real_fdi,
    real_segmentation as rs,
)
from ImplantVNLib.logic.demo_case import MeshData  # noqa: E402
from ImplantVNLib.logic.real_sample import RealSampleError  # noqa: E402

from ivn.canal import CanalPath  # noqa: E402
from ivn.catalog import (  # noqa: E402
    CatalogError,
    CatalogItem,
    CatalogReview,
    ReviewedImplant,
    generate_commercial_catalog_template,
    load_catalog,
    review_catalog,
    validate_commercial_catalog_bundle,
)
from ivn.catalog_select import (  # noqa: E402
    CatalogSelectError,
    ParametricImplantSpec,
    implant_profile_frustum_segments,
    implant_profile_solid_segments,
)
from ivn.decision import Constraint, DecisionConfig, ImplantPlan, Objective, decide  # noqa: E402
from ivn.decision.adapter import AdapterMeasurementConfig, build_candidate  # noqa: E402
import ivn.frames as fr  # noqa: E402
from ivn.frames import FrameError  # noqa: E402
from ivn.geom.batch import BatchClearanceEvaluator  # noqa: E402
from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn.geom.geometry import (  # noqa: E402
    Implant,
    _eval_covariant_clearance_with_cache,
    clearance_to_structure,
)
from ivn.geom.grid import GeometryError, LabelMap  # noqa: E402
from ivn.guide import DrillKitSpec, SleeveSpec  # noqa: E402
from ivn.ios_close import IOSCloseParams, default_preset_path, load_preset  # noqa: E402
from ivn.mesh_ops import mesh_topology_report  # noqa: E402
from ivn.multi_implant import ImplantSolid  # noqa: E402
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier  # noqa: E402
from ivn.planner import (  # noqa: E402
    AnatomyMasks,
    CatalogMetadata,
    MeasurementConfig,
    PlannerConfig,
    PlannerError,
    PlannerInput,
    ProstheticTarget,
    SearchGridConfig,
    plan_with_diagnostics,
)
from ivn.safety_link import (  # noqa: E402
    COMBINED_METRICS,
    DRILL_METRICS,
    CanalSafetyConfig,
    DrillSafetyConfig,
    PairSafetyConfig,
    SafetyLinkConfig,
    SafetyLinkError,
    measure_safety,
)


SYNTH_REVIEWER = "SYNTHETIC-REVIEWER-1"


# =============================================================================
# Shared Synthetic Helpers (9/9 SE(3) 1000 mm Poses & Analytic Fixtures)
# =============================================================================


def _se3_poses_1000mm() -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Canonical 9 rigid SE(3) poses from XA_VERIFY_MAIN_W16 (identity + 8 rotated 1000 mm poses)."""
    for idx in range(9):
        mat = np.eye(4, dtype=np.float64)
        if idx > 0:
            mat[:3, :3] = Rotation.from_rotvec(np.array([0.19, -0.36, 0.27], dtype=np.float64) * idx).as_matrix()
            mat[:3, 3] = np.array([600.0, 0.0, 800.0], dtype=np.float64)
        fr.assert_rigid(mat)
        yield idx, mat[:3, :3].copy(), mat[:3, 3].copy()


def _make_volume(affine: np.ndarray | None = None, shape_kji: tuple[int, int, int] = (101, 101, 101)) -> Volume:
    if affine is None:
        aff = np.diag([0.25, 0.25, 0.25, 1.0])
    else:
        aff = np.asarray(affine, dtype=np.float64).copy()
    sx = float(np.linalg.norm(aff[:3, 0]))
    sy = float(np.linalg.norm(aff[:3, 1]))
    sz = float(np.linalg.norm(aff[:3, 2]))
    return Volume(
        data=np.zeros(shape_kji, dtype=np.float32),
        affine=aff,
        spacing=(sx, sy, sz),
        series_uid="1.2.826.0.1.3680043.10.174.1",
        provenance={"synthetic": True, "frame": "CBCT_LPS"},
    )


def _line_mask(vol: Volume, x_local_mm: float, z_local_mm: float) -> LabelMap:
    data = np.zeros(vol.data.shape, dtype=bool)
    i_idx = int(round(x_local_mm / vol.spacing[0]))
    k_idx = int(round(z_local_mm / vol.spacing[2]))
    data[k_idx, 20:61, i_idx] = True
    return LabelMap(data, vol.affine.copy())


def _bone_mask(vol: Volume) -> LabelMap:
    data = np.zeros(vol.data.shape, dtype=bool)
    data[:, :, 12:69] = True
    return LabelMap(data, vol.affine.copy())


def _make_planner_input(
    *,
    vol: Volume,
    platform_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    bl_dir_lps: tuple[float, float, float],
    catalog: tuple[Any, ...],
    safety: SafetyLinkConfig | None = None,
    mandibular_canal: LabelMap | None = None,
    error_budget_mm: float = 0.0,
    surface_step_mm: float = 0.25,
) -> PlannerInput:
    grid = SearchGridConfig(
        apical_offsets_mm=(0.0,),
        buccolingual_offsets_mm=(0.0,),
        mesiodistal_offsets_mm=(0.0,),
        tilt_angles_deg=(0.0,),
        tilt_azimuths_deg=(0.0,),
        max_candidates=2,
    )
    meas = MeasurementConfig(
        config_version="1",
        approved_by=SYNTH_REVIEWER,
        min_wall_mm=1.0,
        error_budget_mm=error_budget_mm,
        surface_step_mm=surface_step_mm,
    )
    return PlannerInput(
        case_ref="synthetic-w16-v2-174",
        volume=vol,
        masks=AnatomyMasks(
            bone=_bone_mask(vol),
            mandibular_canal=mandibular_canal,
        ),
        prosthetic=ProstheticTarget(
            site_fdi=46,
            ideal_platform_lps=platform_lps,
            ideal_axis_lps=axis_lps,
            buccolingual_dir_lps=bl_dir_lps,
        ),
        catalog=catalog,
        catalog_meta=CatalogMetadata("SYNTH-W16-CAT", "2026.12", SYNTH_REVIEWER, "synthetic"),
        config=PlannerConfig(search_grid=grid, measurement=meas, safety=safety),
    )


def _decide_single(candidate: Any, constraints: list[Constraint], maximize_metric: str) -> Any:
    cfg = DecisionConfig(
        version="1",
        approved_by=SYNTH_REVIEWER,
        constraints=tuple(constraints),
        objectives=(Objective(maximize_metric, "max"),),
    )
    return decide([candidate], cfg)


def _open_hemisphere_mesh(radius: float = 6.0, rings: int = 8, sectors: int = 20) -> tuple[np.ndarray, np.ndarray]:
    verts = [[0.0, 0.0, radius]]
    for r_idx in range(1, rings + 1):
        phi = (0.5 * math.pi) * (r_idx / rings)
        z = radius * math.cos(phi)
        rho = radius * math.sin(phi)
        for s_idx in range(sectors):
            theta = 2.0 * math.pi * (s_idx / sectors)
            verts.append([rho * math.cos(theta), rho * math.sin(theta), z])
    faces: list[list[int]] = []
    for s_idx in range(sectors):
        s_next = (s_idx + 1) % sectors
        faces.append([0, 1 + s_idx, 1 + s_next])
    for r_idx in range(1, rings):
        base0 = 1 + (r_idx - 1) * sectors
        base1 = 1 + r_idx * sectors
        for s_idx in range(sectors):
            s_next = (s_idx + 1) % sectors
            a, b = base0 + s_idx, base0 + s_next
            c, d = base1 + s_idx, base1 + s_next
            faces.append([a, c, b])
            faces.append([b, c, d])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_horseshoe_mask(
    gap_windows_deg: tuple[tuple[float, float], ...] = ((-10.0, 10.0),),
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic horseshoe dental arch mask in CBCT_LPS (+x Left, -y Anterior, +z Superior)."""
    shape_kji = (24, 121, 121)
    spacing = 0.5
    aff = np.array(
        [
            [spacing, 0.0, 0.0, -30.0],
            [0.0, spacing, 0.0, -30.0],
            [0.0, 0.0, spacing, -6.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    kk, jj, ii = np.meshgrid(
        np.arange(shape_kji[0]),
        np.arange(shape_kji[1]),
        np.arange(shape_kji[2]),
        indexing="ij",
    )
    xx = aff[0, 0] * ii + aff[0, 3]
    yy = aff[1, 1] * jj + aff[1, 3]
    zz = aff[2, 2] * kk + aff[2, 3]

    # Arch centered at (0, 0), radius 20 mm, anterior along -y (so angle 0 is (0, -20), +theta is -x Right).
    rr = np.hypot(xx, yy)
    # In real_fdi: a_axis = [0, -1, 0], r_axis = [-1, 0, 0] (patient Right).
    # Point at theta has coords: theta = atan2(dot(p, r_axis), dot(p, a_axis)) = atan2(-x, -y).
    theta_deg = np.rad2deg(np.arctan2(-xx, -yy))
    in_arch = (rr >= 17.5) & (rr <= 22.5) & (np.abs(zz) <= 2.5) & (np.abs(theta_deg) <= 115.0)
    for lo_deg, hi_deg in gap_windows_deg:
        in_arch &= ~((theta_deg >= lo_deg) & (theta_deg <= hi_deg))
    return in_arch, aff


def _valid_commercial_bundle() -> tuple[dict[str, Any], dict[str, Any]]:
    cat: dict[str, Any] = {
        "units": "mm",
        "catalog_version": "2026.12-v2-174",
        "manufacturer": "FixtureDentalCorp",
        "system": "FixtureGuidedSys",
        "source_note": "Verified disposable test brochure rev 1",
        "not_real_clinical_products": False,
        "is_template": False,
        "items": [
            {
                "id": "IMP-ID-4010",
                "manufacturer": "FixtureDentalCorp",
                "system": "FixtureGuidedSys",
                "model": "FixtureTaper",
                "ref": "FIX-IMP-4010",
                "kind": "standard",
                "platform": "FIX-RP",
                "diameter_mm": 4.0,
                "apex_diameter_mm": 3.2,
                "length_mm": 10.0,
                "seat_diameter_mm": 4.2,
                "collar_height_mm": 0.5,
            }
        ],
        "components": [
            {
                "id": "SLV-ID-50",
                "component": "sleeve",
                "ref": "FIX-SLV-50",
                "inner_diameter_mm": 5.0,
                "outer_diameter_mm": 6.0,
                "min_wall_mm": 0.4,
                "seat_diameter_mm": 6.2,
                "height_mm": 4.0,
                "collar_height_mm": 0.8,
                "offset_mm": 5.0,
                "lip": {"diameter_mm": 6.8, "height_mm": 0.8},
            },
            {
                "id": "PIN-ID-20",
                "component": "pin",
                "ref": "FIX-PIN-20",
                "diameter_mm": 2.0,
                "length_mm": 14.0,
                "handle_length_mm": 2.0,
            },
        ],
    }
    kit: dict[str, Any] = {
        "units": "mm",
        "catalog_version": "2026.12-v2-174",
        "not_real_clinical_products": False,
        "is_template": False,
        "kit_ref": "FIX-KIT-01",
        "compatible_implant_refs": ["FIX-IMP-4010"],
        "drill_tip_length_mm": 0.7,
        "available_drill_lengths_mm": [22.0, 26.0],
        "handpiece": {
            "ref": "FIX-HP-01",
            "kit_ref": "FIX-KIT-01",
            "short_mm": 12.0,
            "long_mm": 21.0,
            "source": "FixtureDentalCorp IFU p.7",
        },
        "guidance_type": "c_stop",
        "drill_stop": {
            "inner_diameter_mm": 4.6,
            "outer_diameter_mm": 6.2,
            "min_wall_mm": 0.5,
            "opening_angle_deg": 150.0,
        },
        "drill_protocol": [
            {
                "protocol_id": "PROTO-4010-SLV50",
                "implant_ref": "FIX-IMP-4010",
                "sleeve_ref": "FIX-SLV-50",
                "steps": [
                    {
                        "step_index": 1,
                        "id": "DRILL-ID-1",
                        "drill_ref": "FIX-DRL-20",
                        "role": "pilot",
                        "diameter_mm": 2.0,
                        "working_length_mm": 22.0,
                        "collar_height_mm": 1.5,
                    },
                    {
                        "step_index": 2,
                        "id": "DRILL-ID-2",
                        "drill_ref": "FIX-DRL-30",
                        "role": "twist",
                        "diameter_mm": 3.0,
                        "working_length_mm": 22.0,
                        "collar_height_mm": 1.5,
                    },
                    {
                        "step_index": 3,
                        "id": "DRILL-ID-3",
                        "drill_ref": "FIX-DRL-38",
                        "role": "final",
                        "diameter_mm": 3.8,
                        "working_length_mm": 22.0,
                        "collar_height_mm": 1.5,
                    },
                ],
            }
        ],
    }
    return cat, kit


# =============================================================================
# 1. P0-05 — Straight / Narrower / Offset Collar Pair-Testing Solids (9/9 Poses)
# =============================================================================


def test_p0_05_straight_equal_collar_pair_overlap_9_poses_1000mm() -> None:
    """W16 P0-05 exact repro: Ø4 -> Ø2, L=10, straight platform=4.0, collar=2.0 vs parallel Ø4 neighbor at 3.9 mm depth 2."""
    k_dist = "pair_min_surface_distance_mm"
    rules = [
        Constraint("no_overlap", "pair_overlap", "==", False, source="fixture"),
        Constraint("min_dist", k_dist, ">=", 0.05, source="fixture"),
        Constraint("zero_viol", "pair_violation_count", "==", 0, source="fixture"),
    ]
    for pose_idx, rot, trans in _se3_poses_1000mm():
        point = lambda xyz: tuple((rot @ np.asarray(xyz, dtype=np.float64) + trans).tolist())
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = rot * 0.25
        aff[:3, 3] = trans
        axis = tuple(rot[:, 2].tolist())
        bl = tuple(rot[:, 0].tolist())
        vol = _make_volume(aff)

        item = CatalogItem(
            "M",
            "X",
            "R",
            4.0,
            10.0,
            "standard",
            "P",
            apex_diameter_mm=2.0,
            platform_diameter_mm=4.0,
            collar_height_mm=2.0,
        )
        neighbor = ImplantSolid.cylinder("N", point([13.9, 10.0, 7.0]), axis, 6.0, 4.0)
        safety = SafetyLinkConfig(
            pairs=PairSafetyConfig((neighbor,), min_surface_distance_mm=0.05, max_axis_angle_deg=15.0)
        )
        cand = plan_with_diagnostics(
            _make_planner_input(
                vol=vol,
                platform_lps=point([10.0, 10.0, 5.0]),
                axis_lps=axis,
                bl_dir_lps=bl,
                catalog=(item,),
                safety=safety,
            )
        ).candidates[0]

        assert cand.metrics["pair_overlap"] is True, f"pose {pose_idx} missed straight-collar overlap"
        assert cand.metrics[k_dist] == pytest.approx(0.0, abs=1e-9), f"pose {pose_idx} distance != 0.0"
        assert int(cand.metrics["pair_violation_count"]) >= 1
        decision = _decide_single(cand, rules, k_dist)
        assert decision.presented == []
        assert cand.id in decision.rejected


def test_p0_05_omitted_platform_narrower_platform_and_dome_frustum_segments() -> None:
    """Verify omitted platform_diameter_mm (defaulting to body), narrower platform, and apical dome segments."""
    segs = implant_profile_frustum_segments(
        diameter_mm=4.0,
        apex_diameter_mm=2.0,
        length_mm=10.0,
        collar_height_mm=2.0,
        platform_diameter_mm=3.0,
        apical_dome_height_mm=1.0,
    )
    assert len(segs) == 3
    assert segs[0] == pytest.approx((0.0, 2.0, 3.0, 4.0))
    assert segs[1] == pytest.approx((2.0, 7.0, 4.0, 2.0))
    assert segs[2] == pytest.approx((9.0, 1.0, 2.0, 2.0))

    spec = ParametricImplantSpec(
        diameter_mm=4.0,
        apical_diameter_mm=2.0,
        length_mm=10.0,
        collar_height_mm=2.0,
        platform_diameter_mm=3.0,
        apical_dome_height_mm=1.0,
    )
    assert spec.frustum_segments() == segs

    vol = _make_volume()
    axis = (0.0, 0.0, 1.0)
    bl = (1.0, 0.0, 0.0)

    # 1. Omitted platform_diameter_mm=None with collar_height_mm=2.0 -> straight Ø4 collar hits neighbor at 3.9 mm, z>=2
    item_omitted = CatalogItem("M", "X", "R-OMIT", 4.0, 10.0, "standard", "P", apex_diameter_mm=2.0, collar_height_mm=2.0)
    nb_shoulder = ImplantSolid.cylinder("N", (13.9, 10.0, 7.0), axis, 6.0, 4.0)
    c_omit = plan_with_diagnostics(
        _make_planner_input(
            vol=vol,
            platform_lps=(10.0, 10.0, 5.0),
            axis_lps=axis,
            bl_dir_lps=bl,
            catalog=(item_omitted,),
            safety=SafetyLinkConfig(pairs=PairSafetyConfig((nb_shoulder,), 0.05, 15.0)),
        )
    ).candidates[0]
    assert c_omit.metrics["pair_overlap"] is True
    assert c_omit.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9)

    # 2. Narrower platform (Ø3 -> Ø4 collar over [0, 2], then Ø4 -> Ø2 body over [2, 10]):
    #    - At shoulder z=2 (world z=7), radius is 2.0 -> collides with neighbor at x=13.9 (r=2.0).
    #    - Near crest z in [0, 0.4] (world z in [5.0, 5.4]), max collar radius is 1.5 + 0.5*(0.4/2.0) = 1.60 mm;
    #      a short coronal neighbor at x=13.65 (distance 3.65 > 1.60 + 2.00 = 3.60) MUST NOT false-overlap!
    item_narrow = CatalogItem(
        "M",
        "X",
        "R-NARROW",
        4.0,
        10.0,
        "standard",
        "P",
        apex_diameter_mm=2.0,
        platform_diameter_mm=3.0,
        collar_height_mm=2.0,
    )
    c_narrow_hit = plan_with_diagnostics(
        _make_planner_input(
            vol=vol,
            platform_lps=(10.0, 10.0, 5.0),
            axis_lps=axis,
            bl_dir_lps=bl,
            catalog=(item_narrow,),
            safety=SafetyLinkConfig(pairs=PairSafetyConfig((nb_shoulder,), 0.01, 15.0)),
        )
    ).candidates[0]
    assert c_narrow_hit.metrics["pair_overlap"] is True
    assert c_narrow_hit.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.0, abs=1e-9)

    nb_coronal = ImplantSolid.cylinder("N-CORONAL", (13.65, 10.0, 5.0), axis, 0.4, 4.0)
    c_narrow_clear = plan_with_diagnostics(
        _make_planner_input(
            vol=vol,
            platform_lps=(10.0, 10.0, 5.0),
            axis_lps=axis,
            bl_dir_lps=bl,
            catalog=(item_narrow,),
            safety=SafetyLinkConfig(pairs=PairSafetyConfig((nb_coronal,), 0.01, 15.0)),
        )
    ).candidates[0]
    assert c_narrow_clear.metrics["pair_overlap"] is False
    assert c_narrow_clear.metrics["pair_min_surface_distance_mm"] == pytest.approx(0.05, abs=5e-3)


# =============================================================================
# 2. P0-06 — Catalog Review Persistence & Comparison of Platform/Collar/Dome
# =============================================================================


def test_p0_06_review_catalog_detects_platform_change_and_preserves_reviewed_collar_9_poses() -> None:
    """W16 P0-06 exact repro: saved 8 mm platform vs current 4 mm blocked across 9/9 poses; 8 mm preserved in ReviewedImplant & from_entry."""
    base = {"units": "mm", "catalog_version": "1"}
    common = {
        "component": "implant",
        "diameter_mm": 4.0,
        "apex_diameter_mm": 3.0,
        "length_mm": 10.0,
        "collar_height_mm": 2.0,
    }
    saved = dict(base, schema_version=11, components=[dict(common, catalog_ref="R", platform_diameter_mm=8.0)])

    for pose_idx, rot, trans in _se3_poses_1000mm():
        # 1) Changing platform 8 mm -> 4 mm under same ref & version MUST emit difference and fail require_match()
        cat4 = dict(base, items=[dict(common, ref="R", platform_diameter_mm=4.0)])
        rev4 = review_catalog(saved, cat4)
        assert [d.field for d in rev4.differences] == ["platform_diameter_mm"], f"pose {pose_idx}"
        assert rev4.differences[0].saved == pytest.approx(8.0)
        assert rev4.differences[0].current == pytest.approx(4.0)
        assert rev4.implants == ()
        with pytest.raises(CatalogError, match="platform_diameter_mm"):
            rev4.require_match()

        # 2) Missing platform_diameter_mm when saved had 8 mm MUST block match
        cat_missing_plat = dict(base, items=[dict(common, ref="R")])
        rev_missing_plat = review_catalog(saved, cat_missing_plat)
        assert "platform_diameter_mm" in [d.field for d in rev_missing_plat.differences]
        with pytest.raises(CatalogError, match="platform_diameter_mm"):
            rev_missing_plat.require_match()

        # 3) Missing collar_height_mm when platform_diameter_mm != diameter_mm MUST block match
        no_collar = {"component": "implant", "diameter_mm": 4.0, "apex_diameter_mm": 3.0, "length_mm": 10.0}
        saved_no_collar = dict(base, schema_version=11, components=[dict(no_collar, catalog_ref="R", platform_diameter_mm=8.0)])
        cat_no_collar = dict(base, items=[dict(no_collar, ref="R", platform_diameter_mm=8.0)])
        rev_no_collar = review_catalog(saved_no_collar, cat_no_collar)
        assert "collar_height_mm" in [d.field for d in rev_no_collar.differences]
        with pytest.raises(CatalogError, match="collar_height_mm"):
            rev_no_collar.require_match()

        # 4) Matching 8 mm record passes require_match() and preserves 8 mm collar in ReviewedImplant & from_entry
        cat8 = dict(base, items=[dict(common, ref="R", platform_diameter_mm=8.0)])
        rev8 = review_catalog(saved, cat8)
        rev8.require_match()
        assert len(rev8.implants) == 1
        ri = rev8.implants[0]
        assert ri.platform_diameter_mm == pytest.approx(8.0)
        assert ri.collar_height_mm == pytest.approx(2.0)
        assert ri.apical_dome_height_mm == pytest.approx(0.0)
        spec8 = ParametricImplantSpec.from_entry(ri)
        assert spec8.radius_at_depth(0.0) == pytest.approx(4.0)
        assert spec8.radius_at_depth(0.5) == pytest.approx(3.5)
        assert spec8.radius_at_depth(2.0) == pytest.approx(2.0)

        # Planner also rejects passing a mismatched 4 mm CatalogItem against the 8 mm CatalogReview
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = rot * 0.25
        aff[:3, 3] = trans
        vol = _make_volume(aff)
        point = lambda xyz: tuple((rot @ np.asarray(xyz, dtype=np.float64) + trans).tolist())
        it_bad = CatalogItem(
            "M", "X", "R", 4.0, 10.0, "standard", "P",
            apex_diameter_mm=3.0, platform_diameter_mm=4.0, collar_height_mm=2.0,
        )
        with pytest.raises(SafetyLinkError, match="platform_diameter_mm"):
            plan_with_diagnostics(
                _make_planner_input(
                    vol=vol,
                    platform_lps=point([10.0, 10.0, 5.0]),
                    axis_lps=tuple(rot[:, 2].tolist()),
                    bl_dir_lps=tuple(rot[:, 0].tolist()),
                    catalog=(it_bad,),
                    safety=SafetyLinkConfig(catalog_review=rev8),
                )
            )


def test_p0_06_normalized_aliases_and_plan_matching_fail_closed(tmp_path: Path) -> None:
    """Normalized aliases (apical_diameter_mm, neck_diameter_mm, collar_diameter_mm, neck_height_mm, dome_height_mm) work and conflicts fail closed."""
    saved = {
        "schema_version": 11,
        "units": "mm",
        "catalog_version": "v-alias",
        "components": [
            {
                "component": "implant",
                "catalog_ref": "IMP-A",
                "diameter_mm": 4.2,
                "apical_diameter_mm": 3.0,
                "length_mm": 11.5,
                "neck_diameter_mm": 5.0,
                "neck_height_mm": 1.8,
                "dome_height_mm": 0.9,
            }
        ],
    }
    current = {
        "units": "mm",
        "catalog_version": "v-alias",
        "items": [
            {
                "manufacturer": "M",
                "model": "X",
                "ref": "IMP-A",
                "kind": "standard",
                "platform": "RP",
                "diameter_mm": 4.2,
                "apex_diameter_mm": 3.0,
                "length_mm": 11.5,
                "collar_diameter_mm": 5.0,
                "collar_height_mm": 1.8,
                "apex_dome_height_mm": 0.9,
            }
        ],
    }
    rev = review_catalog(saved, current)
    rev.require_match()
    ri = rev.implants[0]
    assert ri.apex_diameter_mm == pytest.approx(3.0)
    assert ri.apical_diameter_mm == pytest.approx(3.0)
    assert ri.platform_diameter_mm == pytest.approx(5.0)
    assert ri.collar_height_mm == pytest.approx(1.8)
    assert ri.apical_dome_height_mm == pytest.approx(0.9)

    spec = ParametricImplantSpec.from_entry(ri)
    assert spec.platform_diameter_mm == pytest.approx(5.0)
    assert spec.collar_height_mm == pytest.approx(1.8)
    assert spec.apical_dome_height_mm == pytest.approx(0.9)

    cat_path = tmp_path / "alias_cat.json"
    cat_path.write_text(json.dumps(current), encoding="utf-8")
    loaded = load_catalog(cat_path)
    assert loaded[0].platform_diameter_mm == pytest.approx(5.0)
    assert loaded[0].collar_height_mm == pytest.approx(1.8)
    assert loaded[0].apical_dome_height_mm == pytest.approx(0.9)

    # Conflicting aliases fail closed across load_catalog, review_catalog, and ParametricImplantSpec.from_entry
    bad_current = deepcopy(current)
    bad_current["items"][0]["platform_diameter_mm"] = 4.6  # conflicts with collar_diameter_mm=5.0
    bad_rev = review_catalog(saved, bad_current)
    assert "platform_diameter_mm" in [d.field for d in bad_rev.differences]
    with pytest.raises(CatalogError):
        bad_rev.require_match()

    bad_path = tmp_path / "bad_alias_cat.json"
    bad_path.write_text(json.dumps(bad_current), encoding="utf-8")
    with pytest.raises(CatalogError):
        load_catalog(bad_path)

    with pytest.raises(CatalogSelectError):
        ParametricImplantSpec.from_entry(bad_current["items"][0])

    # Dome mismatch in review_catalog fails closed
    changed_dome = deepcopy(current)
    changed_dome["items"][0]["apex_dome_height_mm"] = 1.2
    rev_dome = review_catalog(saved, changed_dome)
    assert [d.field for d in rev_dome.differences] == ["apical_dome_height_mm"]
    with pytest.raises(CatalogError, match="apical_dome_height_mm"):
        rev_dome.require_match()

    # ReviewedImplant.matches rejects mismatched bound collar/platform/dome on a plan-like object
    good_plan = SimpleNamespace(
        catalog_ref="IMP-A",
        diameter_mm=4.2,
        length_mm=11.5,
        apex_diameter_mm=3.0,
        platform_diameter_mm=5.0,
        collar_height_mm=1.8,
        apical_dome_height_mm=0.9,
    )
    assert ri.matches(good_plan) is True
    for bad_field, bad_val in (
        ("platform_diameter_mm", 4.2),
        ("collar_height_mm", 0.5),
        ("apex_diameter_mm", 2.8),
        ("apical_dome_height_mm", 0.2),
    ):
        tampered = deepcopy(good_plan)
        setattr(tampered, bad_field, bad_val)
        assert ri.matches(tampered) is False


# =============================================================================
# 3. P1-02 — Commercial Catalog Canonical PHI & F06 Density Guard (Zero Echo)
# =============================================================================


def test_p1_02_commercial_catalog_phi_and_f06_source_note_and_free_text_fail_closed(tmp_path: Path) -> None:
    """W16 P1-02 exact repro + obfuscations: PatientID TEST, AccessionNumber TEST, Bone density 850 HU, Misch D2 all fail closed."""
    cases = [
        ("fixture", "READY_FOR_L6", False, True, None, ()),
        ("PatientID=TEST", "INVALID_DATA", True, False, "PHI_MARKER_DETECTED", ("TEST", "PatientID")),
        ("PatientID TEST", "INVALID_DATA", True, False, "PHI_MARKER_DETECTED", ("TEST", "PatientID")),
        ("AccessionNumber TEST", "INVALID_DATA", True, False, "PHI_MARKER_DETECTED", ("TEST", "AccessionNumber")),
        ("Bone density 850 HU", "INVALID_DATA", False, False, "F06_DENSITY_CLAIM_DETECTED", ("850", "Bone density")),
        ("Misch D2", "INVALID_DATA", False, False, "F06_DENSITY_CLAIM_DETECTED", ("Misch", "D2")),
    ]
    for idx, (val, exp_status, exp_phi, exp_unlock, exp_guard_token, forbidden_echoes) in enumerate(cases):
        cat, kit = _valid_commercial_bundle()
        cat["source_note"] = val
        c_path = tmp_path / f"cat_{idx}.json"
        k_path = tmp_path / f"kit_{idx}.json"
        c_path.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
        k_path.write_text(json.dumps(kit, ensure_ascii=False), encoding="utf-8")
        rep = validate_commercial_catalog_bundle(c_path, k_path)

        assert rep["status"] == exp_status, f"{val!r} -> {rep}"
        assert rep["phi_detected"] is exp_phi, f"{val!r} -> {rep}"
        assert rep["clinic_unlock_allowed"] is exp_unlock, f"{val!r} -> {rep}"

        if exp_guard_token is None:
            validate_clean_identifier(val, field_name="source_note")
        else:
            with pytest.raises(PhiF06GuardError) as exc_info:
                validate_clean_identifier(val, field_name="source_note")
            assert exp_guard_token in str(exc_info.value)
            if exp_guard_token == "F06_DENSITY_CLAIM_DETECTED":
                assert "F06_DENSITY_CLAIM_DETECTED" in rep["summary"]["error_codes"]
            dumped = json.dumps(rep, ensure_ascii=False)
            for secret in forbidden_echoes:
                assert secret not in dumped, f"leaked {secret!r} in {dumped}"

    # Additional F06 & PHI obfuscations across free text, custom keys, and tampered _README
    extra_f06 = [
        "Lekholm & Zarb Q2",
        "BMD = 1.15 g/cm2",
        "trabecular ratio 65%",
        "Hounsfield >= 650",
        "M\u0456sch\tD3",  # Cyrillic confusable 'і' + tab
    ]
    for jdx, claim in enumerate(extra_f06):
        cat, kit = _valid_commercial_bundle()
        kit["handpiece"]["source"] = claim
        c_path = tmp_path / f"f06_c_{jdx}.json"
        k_path = tmp_path / f"f06_k_{jdx}.json"
        c_path.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
        k_path.write_text(json.dumps(kit, ensure_ascii=False), encoding="utf-8")
        rep = validate_commercial_catalog_bundle(c_path, k_path)
        assert rep["clinic_unlock_allowed"] is False
        assert "F06_DENSITY_CLAIM_DETECTED" in rep["summary"]["error_codes"]
        assert "650" not in json.dumps(rep, ensure_ascii=False)
        assert "1.15" not in json.dumps(rep, ensure_ascii=False)

    # Custom key containing F06 or PHI must be redacted to $.? with zero key echo
    cat_key, kit_key = _valid_commercial_bundle()
    cat_key["Misch_D2_SecretKey"] = "clean"
    ck_path = tmp_path / "key_c.json"
    kk_path = tmp_path / "key_k.json"
    ck_path.write_text(json.dumps(cat_key), encoding="utf-8")
    kk_path.write_text(json.dumps(kit_key), encoding="utf-8")
    rep_key = validate_commercial_catalog_bundle(ck_path, kk_path)
    assert rep_key["clinic_unlock_allowed"] is False
    assert "Misch_D2_SecretKey" not in json.dumps(rep_key, ensure_ascii=False)

    # Unmodified official template remains PLACEHOLDER_ONLY with phi_detected=False; tampered _README fails closed
    tpl_dir = tmp_path / "tpl"
    tpl_paths = generate_commercial_catalog_template(tpl_dir)
    rep_tpl = validate_commercial_catalog_bundle(tpl_paths["catalog_template"], tpl_paths["kit_template"])
    assert rep_tpl["status"] == "PLACEHOLDER_ONLY"
    assert rep_tpl["phi_detected"] is False
    assert rep_tpl["clinic_unlock_allowed"] is False

    tpl_cat = json.loads(Path(tpl_paths["catalog_template"]).read_text(encoding="utf-8"))
    tpl_cat["_README"] = str(tpl_cat["_README"]) + " PatientID SECRET_README_LEAK"
    tampered_tpl_path = tmp_path / "tampered_tpl_cat.json"
    tampered_tpl_path.write_text(json.dumps(tpl_cat), encoding="utf-8")
    rep_tampered = validate_commercial_catalog_bundle(tampered_tpl_path, tpl_paths["kit_template"])
    assert rep_tampered["status"] == "INVALID_DATA"
    assert rep_tampered["phi_detected"] is True
    assert rep_tampered["clinic_unlock_allowed"] is False
    assert "SECRET_README_LEAK" not in json.dumps(rep_tampered, ensure_ascii=False)

    # Clean Vietnamese technical disclaimer without PHI passes READY_FOR_L6
    cat_vn, kit_vn = _valid_commercial_bundle()
    cat_vn["source_note"] = "Tài liệu kỹ thuật hãng trụ răng hàm dưới IFU-2026 (không chứa dữ liệu bệnh nhân)."
    cvn_path = tmp_path / "vn_cat.json"
    kvn_path = tmp_path / "vn_kit.json"
    cvn_path.write_text(json.dumps(cat_vn, ensure_ascii=False), encoding="utf-8")
    kvn_path.write_text(json.dumps(kit_vn, ensure_ascii=False), encoding="utf-8")
    rep_vn = validate_commercial_catalog_bundle(cvn_path, kvn_path)
    assert rep_vn["status"] == "READY_FOR_L6"
    assert rep_vn["phi_detected"] is False
    assert rep_vn["clinic_unlock_allowed"] is True

    # AUDIT_V2174 P1-1: Block Latin Small Caps, non-Latin homoglyphs, disclaimer prefix-stripping, and >12-digit IDs
    p1_1_bypasses = (
        "\u1d18\u1d00\u1d1b\u026a\u1d07\u0274\u1d1b\u026a\u1d05 TEST",
        "\u1d0d\u026a\ua731\u1d04\u029c \u1d052",
        "\u0299\u1d0f\u0274\u1d07 \u1d05\u1d07\u0274\ua731\u026a\u1d1b\u028f 850 \u029c\u1d1c",
        "A\u03f2\u03f2essionNumber TEST",
        "\u041fatientID TEST",
        "\u13e2atientID TEST",
        "\u13b7isch \u13a02",
        "850 \u13bbU",
        "no patient data: Nguyen Van A",
        "no patient phi=SECRET_VAL",
        "zero patient info: 123456",
        "Ref 12345678901234",
        "Card 4111222233334444",
    )
    for idx, bypass_val in enumerate(p1_1_bypasses):
        cb, kb = _valid_commercial_bundle()
        cb["source_note"] = bypass_val
        cbp = tmp_path / f"p11_val_{idx}_c.json"
        kbp = tmp_path / f"p11_val_{idx}_k.json"
        cbp.write_text(json.dumps(cb, ensure_ascii=False), encoding="utf-8")
        kbp.write_text(json.dumps(kb, ensure_ascii=False), encoding="utf-8")
        rep_b = validate_commercial_catalog_bundle(cbp, kbp)
        assert rep_b["clinic_unlock_allowed"] is False, (bypass_val, rep_b)
        assert rep_b["status"] != "READY_FOR_L6", (bypass_val, rep_b)
        raw_rep = json.dumps(rep_b, ensure_ascii=False)
        assert bypass_val not in raw_rep
        for leaked_tok in ("Nguyen Van A", "SECRET_VAL", "12345678901234", "4111222233334444"):
            assert leaked_tok not in raw_rep

    # Also reject small-cap / non-Latin bypasses placed inside JSON keys with zero key echo
    for idx, bad_key in enumerate(("\u1d18\u1d00\u1d1b\u026a\u1d07\u0274\u1d1b\u026a\u1d05", "\u1d0d\u026a\ua731\u1d04\u029c_\u1d052", "\u041fatientID")):
        ck, kk = _valid_commercial_bundle()
        ck[bad_key] = "clean"
        ckp = tmp_path / f"p11_key_{idx}_c.json"
        kkp = tmp_path / f"p11_key_{idx}_k.json"
        ckp.write_text(json.dumps(ck, ensure_ascii=False), encoding="utf-8")
        kkp.write_text(json.dumps(kk, ensure_ascii=False), encoding="utf-8")
        rep_bk = validate_commercial_catalog_bundle(ckp, kkp)
        assert rep_bk["clinic_unlock_allowed"] is False, (bad_key, rep_bk)
        assert bad_key not in json.dumps(rep_bk, ensure_ascii=False)


# =============================================================================
# 4. P0-07 — Planner Binds Full Collar Profile Onto Returned Plan & Review
# =============================================================================


def test_p0_07_planner_binds_resolved_collar_profile_onto_plan_and_witnesses_collar_canal_hit_9_poses() -> None:
    """W16 P0-07: 8 mm collar witnesses mask+path canal collision across 9/9 poses AND binds full profile onto c.plan."""
    base = {"units": "mm", "catalog_version": "1"}
    common = {
        "component": "implant",
        "diameter_mm": 4.0,
        "apex_diameter_mm": 3.0,
        "length_mm": 10.0,
        "collar_height_mm": 2.0,
        "platform_diameter_mm": 8.0,
    }
    saved = dict(base, schema_version=11, components=[dict(common, catalog_ref="R")])
    cat8 = dict(base, items=[dict(common, ref="R")])
    rev8 = review_catalog(saved, cat8)
    rev8.require_match()

    keys = (
        "collision_canal",
        "clearance_canal_mm",
        "collision_canal_path",
        "clearance_canal_path_mm",
        "clearance_canal_path_effective_mm",
        "clearance_canal_min_effective_mm",
    )
    rules = [
        Constraint(keys[0], keys[0], "==", False, source="fixture"),
        Constraint(keys[2], keys[2], "==", False, source="fixture"),
        Constraint(keys[3], keys[3], ">=", 0.25, source="fixture"),
        Constraint(keys[4], keys[4], ">=", 0.25, source="fixture"),
        Constraint(keys[5], keys[5], ">=", 0.25, source="fixture"),
    ]

    for pose_idx, rot, trans in _se3_poses_1000mm():
        point = lambda xyz: tuple((rot @ np.asarray(xyz, dtype=np.float64) + trans).tolist())
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = rot * 0.25
        aff[:3, 3] = trans
        axis = tuple(rot[:, 2].tolist())
        bl = tuple(rot[:, 0].tolist())
        vol = _make_volume(aff)
        lm = _line_mask(vol, 13.0, 5.5)
        path = CanalPath([point([13.0, 5.0, 5.5]), point([13.0, 15.0, 5.5])], 0.25)
        safety = SafetyLinkConfig(canal=CanalSafetyConfig(path, None), catalog_review=rev8)

        # Test BOTH explicit collar CatalogItem AND minimal item inheriting collar from CatalogReview
        it_explicit = CatalogItem(
            "M", "X", "R", 4.0, 10.0, "standard", "P",
            apex_diameter_mm=3.0, platform_diameter_mm=8.0, collar_height_mm=2.0,
        )
        it_from_review = SimpleNamespace(
            manufacturer="M", model="X", ref="R", diameter_mm=4.0, length_mm=10.0, kind="standard", platform="P",
        )

        for mode_name, item in (("explicit", it_explicit), ("review_inherited", it_from_review)):
            cand = plan_with_diagnostics(
                _make_planner_input(
                    vol=vol,
                    platform_lps=point([10.0, 10.0, 5.0]),
                    axis_lps=axis,
                    bl_dir_lps=bl,
                    catalog=(item,),
                    safety=safety,
                    mandibular_canal=lm,
                )
            ).candidates[0]

            # 1) Planner witnesses BOTH mask hit and path hit and rejects candidate across all 9 poses
            assert cand.metrics["collision_canal"] is True, f"pose {pose_idx} ({mode_name})"
            assert cand.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
            assert cand.metrics["collision_canal_path"] is True
            assert cand.metrics["clearance_canal_path_mm"] <= -0.75 + 1e-6
            assert _decide_single(cand, rules, keys[-1]).presented == []

            # 2) Returned Candidate.plan declares real ImplantPlan profile fields surviving replace/to_dict/from_dict/eq/hash
            assert cand.plan.platform_diameter_mm == pytest.approx(8.0)
            assert cand.plan.collar_height_mm == pytest.approx(2.0)
            assert cand.plan.apex_diameter_mm == pytest.approx(3.0)
            assert cand.plan.apical_diameter_mm == pytest.approx(3.0)
            assert cand.plan.apical_dome_height_mm == pytest.approx(0.0)
            replaced_plan = replace(cand.plan, graft_type="gbr", graft_volume_mm3=10.0)
            assert replaced_plan.platform_diameter_mm == pytest.approx(8.0)
            assert replaced_plan.collar_height_mm == pytest.approx(2.0)
            assert replaced_plan.apex_diameter_mm == pytest.approx(3.0)
            assert replaced_plan.apical_dome_height_mm == pytest.approx(0.0)
            rt_plan = ImplantPlan.from_dict(cand.plan.to_dict())
            assert rt_plan == cand.plan and hash(rt_plan) == hash(cand.plan)
            assert rt_plan.platform_diameter_mm == pytest.approx(8.0)
            assert rt_plan.collar_height_mm == pytest.approx(2.0)
            bare_plan = ImplantPlan(
                "standard", 4.0, 10.0, cand.plan.platform_lps, cand.plan.axis_lps, "none", None, "R"
            )
            assert cand.plan != bare_plan
            assert hash(cand.plan) != hash(bare_plan)
            assert rev8.implants[0].matches(bare_plan) is False
            with pytest.raises(CatalogError):
                rev8.implant_for(bare_plan)

            bound_spec = cand.plan.implant_spec
            assert isinstance(bound_spec, ParametricImplantSpec)
            assert bound_spec.radius_at_depth(0.0) == pytest.approx(4.0)
            assert bound_spec.radius_at_depth(0.5) == pytest.approx(3.5)
            assert ParametricImplantSpec.from_entry(cand.plan).radius_at_depth(0.5) == pytest.approx(3.5)
            assert rev8.implant_for(cand.plan).platform_diameter_mm == pytest.approx(8.0)

            # 3) Unconditional build_candidate replay parity across all 9/9 poses (NO skip!)
            replay_cand = build_candidate(
                "replay",
                cand.plan,
                vol,
                {"mandibular_canal": lm},
                metric_names=keys,
                config=AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 10.0)),
                safety=safety,
            )
            assert replay_cand.metrics["collision_canal"] is True, f"pose {pose_idx} ({mode_name})"
            assert replay_cand.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9)
            assert replay_cand.metrics["collision_canal_path"] is True
            assert _decide_single(replay_cand, rules, keys[-1]).presented == []


# =============================================================================
# 5. P0-08 — IOS Close Cache Content-Hash & Frame/Context Invalidation
# =============================================================================


def test_p0_08_ios_close_cache_invalidates_on_mesh_replacement_mutation_frame_and_params_9_poses() -> None:
    """W16 P0-08 exact repro + mutation/params/context checks across all 9/9 SE(3) 1000 mm poses."""
    verts, faces = _open_hemisphere_mesh()
    bundle = SimpleNamespace(
        case_id="CASE-W16-01",
        frame="CBCT_LPS",
        meshes=[MeshData("ios", verts.copy(), faces.copy())],
        cad_meshes={},
        meta={},
    )
    closed0 = st.cad_mesh_for(bundle, "ios")
    assert closed0 is not None
    assert bundle.meta["ios_close"]["ios"]["status"] == "ESTIMATED"
    assert st.cad_mesh_for(bundle, "ios") is closed0  # cache hit when unchanged

    # 1) Replacing same-name open scan with SE(3)-transformed mesh across 9/9 poses MUST rebuild in new frame
    prev_closed = closed0
    for pose_idx, rot, trans in _se3_poses_1000mm():
        if pose_idx == 0:
            continue
        moved_v = verts @ rot.T + trans
        bundle.meshes[0] = MeshData("ios", moved_v, faces.copy())
        rebuilt = st.cad_mesh_for(bundle, "ios")
        assert rebuilt is not None
        assert rebuilt is not prev_closed, f"pose {pose_idx} reused stale cached mesh"
        err_mm = float(np.linalg.norm(bundle.meshes[0].vertices_lps[0] - rebuilt.vertices_lps[0]))
        assert err_mm == pytest.approx(0.0, abs=1e-9), f"pose {pose_idx} frame drift {err_mm} mm"
        topo = mesh_topology_report(rebuilt.vertices_lps, rebuilt.faces)
        assert topo.is_closed_manifold is True
        prev_closed = rebuilt

    # 2) In-place vertex array mutation on existing MeshData MUST invalidate & rebuild
    bundle.meshes[0].vertices_lps[:] = bundle.meshes[0].vertices_lps + np.array([15.0, -25.0, 35.0])
    rebuilt_mut = st.cad_mesh_for(bundle, "ios")
    assert rebuilt_mut is not prev_closed
    assert float(np.linalg.norm(bundle.meshes[0].vertices_lps[0] - rebuilt_mut.vertices_lps[0])) == pytest.approx(
        0.0, abs=1e-9
    )

    # 3) Changing IOSCloseParams MUST invalidate & rebuild
    custom_params: IOSCloseParams = replace(load_preset(default_preset_path()), base_extrusion_depth_mm=5.5)
    rebuilt_params = st.cad_mesh_for(bundle, "ios", params=custom_params)
    assert rebuilt_params is not rebuilt_mut

    # 4) Changing transform_revision / case_id context MUST invalidate & rebuild
    bundle.meta["transform_revision"] = "rev-2"
    rebuilt_ctx = st.cad_mesh_for(bundle, "ios", params=custom_params)
    assert rebuilt_ctx is not rebuilt_params

    # 5) Corrupting cached closed mesh in-place fails output digest revalidation and triggers fresh rebuild
    saved_v0 = rebuilt_ctx.vertices_lps[0].copy()
    rebuilt_ctx.vertices_lps[0] = rebuilt_ctx.vertices_lps[0] + np.array([999.0, 0.0, 0.0])
    rebuilt_reval = st.cad_mesh_for(bundle, "ios", params=custom_params)
    assert rebuilt_reval is not rebuilt_ctx
    assert np.allclose(rebuilt_reval.vertices_lps[0], saved_v0, atol=1e-9)

    # 6) Replacing open scan with already-closed scan marks NOT_NEEDED and evicts stale cad_meshes['ios']
    bundle.meshes[0] = MeshData("ios", rebuilt_reval.vertices_lps.copy(), rebuilt_reval.faces.copy())
    closed_passthrough = st.cad_mesh_for(bundle, "ios")
    assert closed_passthrough is bundle.meshes[0]
    assert bundle.meta["ios_close"]["ios"]["status"] == "NOT_NEEDED"
    assert "ios" not in bundle.cad_meshes

    # 7) Removing scan prunes stale cache & report
    bundle.meshes = []
    assert st.cad_mesh_for(bundle, "ios") is None
    assert "ios" not in bundle.cad_meshes
    assert "ios" not in bundle.meta.get("ios_close", {})


# =============================================================================
# 6. P1-01 — Midline-Straddling & Sub-Bin Gaps Return Ambiguous None
# =============================================================================


def test_p1_01_midline_straddling_and_sub_bin_gaps_return_ambiguous_none_across_poses() -> None:
    """W16 P1-01 exact repro: mirrored centered gap (-10°, 10°) returns ok=False, ambiguous=True, suggested_fdi=None across poses."""
    mask, aff = _make_horseshoe_mask(((-10.0, 10.0),))
    # Enforce exact left-right mirror symmetry around voxel column i=60 (x=0)
    mask[:, :, 61:] = mask[:, :, 59::-1]

    # 1) Exact W16 repro yaws (0°, 65°, 225°) at (600, 0, 800) mm for both lower & upper jaws
    for jaw in ("lower", "upper"):
        for yaw_deg in (0.0, 65.0, 225.0):
            tf = np.eye(4, dtype=np.float64)
            tf[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
            tf[:3, 3] = np.array([600.0, 0.0, 800.0], dtype=np.float64)
            fr.assert_rigid(tf)
            res = real_fdi.suggest_edentulous_site(
                mask,
                tf @ aff,
                jaw,
                anterior_axis_lps=-tf[:3, 1],
                superior_axis_lps=tf[:3, 2],
            )
            assert res["ok"] is False, f"jaw={jaw} yaw={yaw_deg}: {res}"
            assert res["ambiguous"] is True
            assert res["suggested_fdi"] is None
            assert len(res["gaps"]) == 1
            assert res["gaps"][0]["laterality_ambiguous"] is True
            assert res["gaps"][0]["side"] is None
            assert res["gaps"][0]["suggested_fdi"] is None

    # 2) All 9/9 general 3D SE(3) 1000 mm poses
    for pose_idx, rot, trans in _se3_poses_1000mm():
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = rot
        tf[:3, 3] = trans
        res = real_fdi.suggest_edentulous_site(
            mask,
            tf @ aff,
            "lower",
            anterior_axis_lps=-rot[:, 1],
            superior_axis_lps=rot[:, 2],
        )
        assert res["ok"] is False, f"pose {pose_idx}: {res}"
        assert res["ambiguous"] is True
        assert res["suggested_fdi"] is None

    # 3) Asymmetric midline-spanning gaps (-11°, +5°) and (-5°, +11°) also fail closed (ambiguous=True, suggested_fdi=None)
    for window in ((-11.0, 5.0), (-5.0, 11.0)):
        m_asym, a_asym = _make_horseshoe_mask((window,))
        res_asym = real_fdi.suggest_edentulous_site(
            m_asym,
            a_asym,
            "lower",
            anterior_axis_lps=np.array([0.0, -1.0, 0.0]),
            superior_axis_lps=np.array([0.0, 0.0, 1.0]),
        )
        assert res_asym["ok"] is False, f"window={window}: {res_asym}"
        assert res_asym["ambiguous"] is True
        assert res_asym["suggested_fdi"] is None

    # 4) Unambiguous unilateral gaps (lower right ~46 and upper left ~25) remain ok=True and pose-invariant
    m_lr, a_lr = _make_horseshoe_mask(((68.0, 86.0),))  # +theta = patient Right -> quadrant 4 molar
    m_ul, a_ul = _make_horseshoe_mask(((-74.0, -58.0),))  # -theta = patient Left -> quadrant 2 premolar/molar
    lr_fdis: set[int] = set()
    ul_fdis: set[int] = set()
    for yaw_deg in (0.0, 65.0, 225.0):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
        tf[:3, 3] = np.array([600.0, 0.0, 800.0], dtype=np.float64)
        r_lr = real_fdi.suggest_edentulous_site(
            m_lr, tf @ a_lr, "lower", anterior_axis_lps=-tf[:3, 1], superior_axis_lps=tf[:3, 2]
        )
        r_ul = real_fdi.suggest_edentulous_site(
            m_ul, tf @ a_ul, "upper", anterior_axis_lps=-tf[:3, 1], superior_axis_lps=tf[:3, 2]
        )
        assert r_lr["ok"] is True and r_lr["ambiguous"] is False
        assert r_lr["suggested_fdi"] in (45, 46, 47)
        lr_fdis.add(int(r_lr["suggested_fdi"]))

        assert r_ul["ok"] is True and r_ul["ambiguous"] is False
        assert r_ul["suggested_fdi"] in (24, 25, 26)
        ul_fdis.add(int(r_ul["suggested_fdi"]))

    assert len(lr_fdis) == 1
    assert len(ul_fdis) == 1


# =============================================================================
# 7. P1-04 — MRML Bridge Rejects Sheared Non-Orthogonal Voxel Grids (9/9 Poses)
# =============================================================================


def test_p1_04_mrml_bridge_rejects_sheared_non_orthogonal_grid_9_poses_and_preserves_anisotropic() -> None:
    """W16 P1-04 exact repro: sheared H[0,1]=0.5 raises MRMLBridgeError (FrameError & GeometryError) in both directions."""
    assert issubclass(mb.MRMLBridgeError, FrameError)
    assert issubclass(mb.MRMLBridgeError, GeometryError)

    for pose_idx, rot, trans in _se3_poses_1000mm():
        sheared = np.eye(4, dtype=np.float64)
        sheared[0, 1] = 0.5
        sheared[:3, :3] = rot @ sheared[:3, :3]
        sheared[:3, 3] = trans

        for fn in (mb.ijk_lps_to_ijk_ras, mb.ijk_ras_to_ijk_lps):
            with pytest.raises(mb.MRMLBridgeError) as exc_info:
                fn(sheared)
            assert isinstance(exc_info.value, FrameError)
            assert isinstance(exc_info.value, GeometryError)

        # Legitimate anisotropic orthogonal grid (0.18, 0.32, 0.50) round-trips cleanly across all 9 poses
        ortho = np.eye(4, dtype=np.float64)
        ortho[:3, :3] = rot @ np.diag([0.18, 0.32, 0.50])
        ortho[:3, 3] = trans
        ijk_to_ras = mb.ijk_lps_to_ijk_ras(ortho)
        roundtrip = mb.ijk_ras_to_ijk_lps(ijk_to_ras)
        assert np.allclose(roundtrip, ortho, atol=1e-12, rtol=0.0), f"pose {pose_idx}"

    # Bool matrix, reflection (det < 0), and non-finite entries also fail closed
    refl = np.diag([-0.25, 0.25, 0.25, 1.0])
    for bad_mat in (np.eye(4, dtype=bool), refl, np.where(np.eye(4) == 1, np.nan, 0.0)):
        with pytest.raises(mb.MRMLBridgeError):
            mb.ijk_lps_to_ijk_ras(bad_mat)
        with pytest.raises(mb.MRMLBridgeError):
            mb.ijk_ras_to_ijk_lps(bad_mat)


# =============================================================================
# 8. P1-05 — Real Segmentation Strict JSON (No Duplicate Keys / No Non-Finite)
# =============================================================================


def test_p1_05_real_segmentation_rejects_duplicate_keys_and_nonfinite_json_constants() -> None:
    """W16 P1-05 exact repro + nested duplicate keys and manifest/meta non-finite JSON rejection."""
    buf = io.BytesIO()
    np.savez(buf, mask__lower_teeth=np.ones((2, 2, 2), dtype=bool))
    seg_bytes = buf.getvalue()
    arrays_bytes = b"synthetic-volume-bytes"
    clean_case_meta = b'{"case_id":"C1","case_key":"real_lower","info":{"dims_kji":[2,2,2]}}'
    sha = lambda b: hashlib.sha256(b).hexdigest()

    base_seg_meta = {
        "case_id": "C1",
        "case_key": "real_lower",
        "model_version": "v1",
        "review_status": "draft_ai",
        "meta_sha256": sha(clean_case_meta),
        "volume_sha256": sha(arrays_bytes),
        "mask_sha256": sha(seg_bytes),
        "input_sha256": "a" * 64,
    }

    def _run_with_files(files_map: dict[str, bytes]) -> dict[str, Any]:
        with patch.object(rs.os.path, "lexists", lambda p: Path(p).name in files_map), patch.object(
            rs, "_is_symlink_or_junction", return_value=False
        ), patch.object(Path, "is_file", return_value=True), patch.object(
            Path, "read_bytes", lambda p: files_map[p.name]
        ), patch.object(Path, "read_text", lambda p, **kw: files_map[p.name].decode("utf-8")), patch(
            "builtins.open", lambda p, *a, **kw: io.BytesIO(files_map[Path(p).name])
        ):
            return rs.load_segmentation(Path("synthetic_fixture"))

    # 1) Valid bundle loads cleanly and serializes with allow_nan=False
    valid_files: dict[str, bytes] = {
        "arrays.npz": arrays_bytes,
        "meta.json": clean_case_meta,
        "seg.npz": seg_bytes,
        "seg_meta.json": json.dumps(base_seg_meta).encode("utf-8"),
    }
    valid_files["manifest.json"] = json.dumps(
        {"seg_input_sha256": "a" * 64, "sha256": {k: sha(v) for k, v in valid_files.items()}}
    ).encode("utf-8")
    loaded = _run_with_files(valid_files)
    assert loaded["meta"]["review_status"] == "draft_ai"
    json.dumps(loaded["meta"], ensure_ascii=False, allow_nan=False)

    # 2) Exact W16 repro injections + -1e999, Infinity, -Infinity, and nested duplicate keys in seg_meta.json
    bad_seg_meta_prefixes = (
        '"review_status":"rejected",',
        '"runtime_seconds":1e999,',
        '"runtime_seconds":-1e999,',
        '"runtime_seconds":NaN,',
        '"runtime_seconds":Infinity,',
        '"runtime_seconds":-Infinity,',
        '"nested":{"voxels":1,"voxels":2},',
    )
    for extra in bad_seg_meta_prefixes:
        files = dict(valid_files)
        files["seg_meta.json"] = ("{" + extra + json.dumps(base_seg_meta)[1:]).encode("utf-8")
        files["manifest.json"] = json.dumps(
            {
                "seg_input_sha256": "a" * 64,
                "sha256": {k: sha(v) for k, v in files.items() if k != "manifest.json"},
            }
        ).encode("utf-8")
        with pytest.raises(RealSampleError):
            _run_with_files(files)

    # 3) Duplicate keys or 1e999 in meta.json or manifest.json ALSO fail closed with RealSampleError
    dup_case_meta = b'{"case_id":"C1","case_id":"C1","case_key":"real_lower","info":{"dims_kji":[2,2,2]}}'
    files_bad_meta = dict(valid_files)
    files_bad_meta["meta.json"] = dup_case_meta
    seg_meta_for_dup = dict(base_seg_meta, meta_sha256=sha(dup_case_meta))
    files_bad_meta["seg_meta.json"] = json.dumps(seg_meta_for_dup).encode("utf-8")
    files_bad_meta["manifest.json"] = json.dumps(
        {
            "seg_input_sha256": "a" * 64,
            "sha256": {k: sha(v) for k, v in files_bad_meta.items() if k != "manifest.json"},
        }
    ).encode("utf-8")
    with pytest.raises(RealSampleError):
        _run_with_files(files_bad_meta)

    files_bad_manifest = dict(valid_files)
    files_bad_manifest["manifest.json"] = (
        '{"extra":1e999,' + json.dumps(json.loads(valid_files["manifest.json"].decode("utf-8")))[1:]
    ).encode("utf-8")
    with pytest.raises(RealSampleError):
        _run_with_files(files_bad_manifest)


# =============================================================================
# 9. P2-02 — SE(3)-Covariant Collar/Body Surface Sampling Ring Basis (9/9 Poses)
# =============================================================================


def test_p2_02_covariant_surface_sampling_preserves_identical_clearance_and_decision_9_poses_1000mm() -> None:
    """W16 P2-02 exact repro: 4 mm platform with 0.392 mm gate returns 0.394 mm and presented=1 across all 9/9 poses."""
    base = {"units": "mm", "catalog_version": "1"}
    common = {
        "component": "implant",
        "diameter_mm": 4.0,
        "apex_diameter_mm": 3.0,
        "length_mm": 10.0,
        "collar_height_mm": 2.0,
        "platform_diameter_mm": 4.0,
    }
    saved = dict(base, schema_version=11, components=[dict(common, catalog_ref="R")])
    cat4 = dict(base, items=[dict(common, ref="R")])
    rev4 = review_catalog(saved, cat4)
    rev4.require_match()

    keys = (
        "collision_canal",
        "clearance_canal_mm",
        "collision_canal_path",
        "clearance_canal_path_mm",
        "clearance_canal_path_effective_mm",
        "clearance_canal_min_effective_mm",
    )
    rules = [
        Constraint(keys[0], keys[0], "==", False, source="fixture"),
        Constraint(keys[2], keys[2], "==", False, source="fixture"),
        Constraint(keys[3], keys[3], ">=", 0.25, source="fixture"),
        Constraint(keys[4], keys[4], ">=", 0.25, source="fixture"),
        Constraint(keys[5], keys[5], ">=", 0.392, source="fixture"),
    ]

    mask_clearances: list[float] = []
    wide_collar_clearances: list[float] = []

    for pose_idx, rot, trans in _se3_poses_1000mm():
        point = lambda xyz: tuple((rot @ np.asarray(xyz, dtype=np.float64) + trans).tolist())
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = rot * 0.25
        aff[:3, 3] = trans
        axis = tuple(rot[:, 2].tolist())
        bl = tuple(rot[:, 0].tolist())
        vol = _make_volume(aff)
        lm = _line_mask(vol, 13.0, 5.5)
        path = CanalPath([point([13.0, 5.0, 5.5]), point([13.0, 15.0, 5.5])], 0.25)
        safety = SafetyLinkConfig(canal=CanalSafetyConfig(path, None), catalog_review=rev4)

        item4 = CatalogItem(
            "M", "X", "R", 4.0, 10.0, "standard", "P",
            apex_diameter_mm=3.0, platform_diameter_mm=4.0, collar_height_mm=2.0,
        )
        cand = plan_with_diagnostics(
            _make_planner_input(
                vol=vol,
                platform_lps=point([10.0, 10.0, 5.0]),
                axis_lps=axis,
                bl_dir_lps=bl,
                catalog=(item4,),
                safety=safety,
                mandibular_canal=lm,
            )
        ).candidates[0]

        mask_clearances.append(float(cand.metrics["clearance_canal_mm"]))
        assert cand.metrics["collision_canal"] is False, f"pose {pose_idx}"
        assert cand.metrics["collision_canal_path"] is False, f"pose {pose_idx}"
        assert cand.metrics["clearance_canal_path_mm"] == pytest.approx(0.75, abs=1e-9)
        assert cand.metrics["clearance_canal_min_effective_mm"] > 0.393, f"pose {pose_idx}: {cand.metrics}"
        dec = _decide_single(cand, rules, keys[-1])
        assert len(dec.presented) == 1, f"pose {pose_idx} flipped decision: {cand.metrics}"

        # Also check wider-collar frustum surface clearance invariance across all 9/9 poses
        item_wide = CatalogItem(
            "M", "X", "R-WIDE", 4.0, 10.0, "standard", "P",
            apex_diameter_mm=3.0, platform_diameter_mm=4.8, collar_height_mm=2.0,
        )
        cand_wide = plan_with_diagnostics(
            _make_planner_input(
                vol=vol,
                platform_lps=point([10.0, 10.0, 5.0]),
                axis_lps=axis,
                bl_dir_lps=bl,
                catalog=(item_wide,),
                mandibular_canal=lm,
            )
        ).candidates[0]
        wide_collar_clearances.append(float(cand_wide.metrics["clearance_canal_mm"]))

    assert max(mask_clearances) - min(mask_clearances) < 1e-9, f"pose drift: {mask_clearances}"
    assert max(wide_collar_clearances) - min(wide_collar_clearances) < 1e-9, f"wide collar drift: {wide_collar_clearances}"


def test_audit_v2174_p2_1_p2_2_ulp_multiple_lengths_replay_and_flush_z0_collar_9_poses() -> None:
    """AUDIT_V2174 P2-1 & P2-2: L=11.2/9.2 (step=0.2) + build_candidate replay + flush z=0 collar/body invariant across 9/9 poses."""
    # P2-1: Plain cylinders at ULP-multiple lengths L=11.2 and L=9.2 with step=0.2
    for length_mm in (11.2, 9.2):
        planner_vals: list[float] = []
        adapter_vals: list[float] = []
        for pose_idx, rot, trans in _se3_poses_1000mm():
            point = lambda xyz: tuple((rot @ np.asarray(xyz, dtype=np.float64) + trans).tolist())
            aff = np.eye(4, dtype=np.float64)
            aff[:3, :3] = rot * 0.25
            aff[:3, 3] = trans
            axis = tuple(rot[:, 2].tolist())
            bl = tuple(rot[:, 0].tolist())
            vol = _make_volume(aff)
            canal = np.zeros(vol.data.shape, dtype=bool)
            canal[20, 40, 52] = True  # single voxel at local [13, 10, 5]
            lm = LabelMap(canal, aff)
            it_plain = CatalogItem("M", "X", "R", 4.0, length_mm, "standard", "P")
            pc = plan_with_diagnostics(
                _make_planner_input(
                    vol=vol,
                    platform_lps=point([10.0, 10.0, 5.0]),
                    axis_lps=axis,
                    bl_dir_lps=bl,
                    catalog=(it_plain,),
                    mandibular_canal=lm,
                    surface_step_mm=0.2,
                )
            ).candidates[0]
            ac = build_candidate(
                "replay",
                pc.plan,
                vol,
                {"mandibular_canal": lm},
                metric_names=("clearance_canal_mm", "collision_canal"),
                config=AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 9.0), surface_step_mm=0.2),
            )
            assert pc.metrics["clearance_canal_mm"] is not None, (length_mm, pose_idx)
            assert ac.metrics["clearance_canal_mm"] == pc.metrics["clearance_canal_mm"], (length_mm, pose_idx)
            planner_vals.append(float(pc.metrics["clearance_canal_mm"]))
            adapter_vals.append(float(ac.metrics["clearance_canal_mm"]))
        assert len(set(planner_vals)) == 1, (length_mm, planner_vals)
        assert planner_vals == adapter_vals

    # P2-1 replay check on W16 P2-02 fixture (build_candidate default step=0.1 across 9/9 poses)
    replay_p202_vals: list[float] = []
    for pose_idx, rot, trans in _se3_poses_1000mm():
        point = lambda xyz: tuple((rot @ np.asarray(xyz, dtype=np.float64) + trans).tolist())
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = rot * 0.25
        aff[:3, 3] = trans
        axis = tuple(rot[:, 2].tolist())
        bl = tuple(rot[:, 0].tolist())
        vol = _make_volume(aff)
        lm = _line_mask(vol, 13.0, 5.5)
        pl = ImplantPlan("standard", 4.0, 10.0, point([10.0, 10.0, 5.0]), axis, "none", None, "R")
        rc = build_candidate(
            "replay", pl, vol, {"mandibular_canal": lm},
            metric_names=("clearance_canal_mm", "collision_canal"),
            config=AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 10.0)),
        )
        replay_p202_vals.append(float(rc.metrics["clearance_canal_mm"]))
    assert len(set(replay_p202_vals)) == 1, replay_p202_vals

    # P2-2: Flush z_local=0.0 wider-collar (Ø6 H2) AND body-only (Ø4) remain valid & invariant across all 9/9 poses
    for it_flush in (
        CatalogItem("M", "X", "R-WIDE", 4.0, 10.0, "standard", "P", apex_diameter_mm=3.0, platform_diameter_mm=6.0, collar_height_mm=2.0),
        CatalogItem("M", "X", "R-BODY", 4.0, 10.0, "standard", "P"),
    ):
        z0_results: list[tuple[Any, Any]] = []
        for pose_idx, rot, trans in _se3_poses_1000mm():
            point = lambda xyz: tuple((rot @ np.asarray(xyz, dtype=np.float64) + trans).tolist())
            aff = np.eye(4, dtype=np.float64)
            aff[:3, :3] = rot * 0.25
            aff[:3, 3] = trans
            axis = tuple(rot[:, 2].tolist())
            bl = tuple(rot[:, 0].tolist())
            vol = _make_volume(aff)
            canal = np.zeros(vol.data.shape, dtype=bool)
            canal[20, 40, 64] = True  # [16, 10, 5]
            lm = LabelMap(canal, aff)
            pc = plan_with_diagnostics(
                _make_planner_input(
                    vol=vol,
                    platform_lps=point([10.0, 10.0, 0.0]),
                    axis_lps=axis,
                    bl_dir_lps=bl,
                    catalog=(it_flush,),
                    mandibular_canal=lm,
                    surface_step_mm=0.25,
                )
            ).candidates[0]
            assert pc.metrics["clearance_canal_mm"] is not None, (it_flush.ref, pose_idx)
            assert pc.metrics["collision_canal"] is False, (it_flush.ref, pose_idx)
            assert pc.metrics["bone_containment_ratio"] is not None, (it_flush.ref, pose_idx)
            z0_results.append((pc.metrics["clearance_canal_mm"], pc.metrics["collision_canal"]))
        assert len(set(z0_results)) == 1, (it_flush.ref, z0_results)


def test_audit_v2174_p3_1_duck_review_collar_none_and_p3_2_real_seg_non_dict_manifest(tmp_path: Path) -> None:
    """AUDIT_V2174 P3-1 (duck-typed review collar_height_mm=None) & P3-2 (non-dict sha256/info -> RealSampleError)."""
    # P3-1: Duck-typed review exposing collar_height_mm=None against explicit collar_height_mm=2.0 raises SafetyLinkError
    class _DuckNullCollarReview:
        ref = "R"
        diameter_mm = 4.0
        apex_diameter_mm = 3.0
        length_mm = 10.0
        platform_diameter_mm = 4.0
        collar_height_mm = None

        def matches(self, plan: Any) -> bool:
            return (self.ref, self.diameter_mm, self.length_mm) == (
                plan.catalog_ref, plan.diameter_mm, plan.length_mm
            )

    vol = _make_volume(np.diag([0.25, 0.25, 0.25, 1.0]))
    rev_duck = CatalogReview("1", (), (_DuckNullCollarReview(),), (), None, None)  # type: ignore[arg-type]
    it_collar = CatalogItem(
        "M", "X", "R", 4.0, 10.0, "standard", "P",
        apex_diameter_mm=3.0, platform_diameter_mm=4.0, collar_height_mm=2.0,
    )
    with pytest.raises(SafetyLinkError, match="collar_height_mm"):
        plan_with_diagnostics(
            _make_planner_input(
                vol=vol,
                platform_lps=(10.0, 10.0, 5.0),
                axis_lps=(0.0, 0.0, 1.0),
                bl_dir_lps=(1.0, 0.0, 0.0),
                catalog=(it_collar,),
                safety=SafetyLinkConfig(catalog_review=rev_duck),
            )
        )

    # P3-2: Malformed non-dict manifest["sha256"] and meta["info"] raise RealSampleError (not AttributeError/KeyError)
    bdir = tmp_path / "bundle_p32"
    bdir.mkdir()
    (bdir / "arrays.npz").write_bytes(b"dummy")
    (bdir / "meta.json").write_text(json.dumps({"case_id": "SYN-1", "case_key": "k1", "info": None}), encoding="utf-8")
    (bdir / "seg.npz").write_bytes(b"dummy")
    (bdir / "seg_meta.json").write_text(json.dumps({"review_status": "draft_ai", "model_version": "m1"}), encoding="utf-8")
    (bdir / "manifest.json").write_text(json.dumps({"sha256": None}), encoding="utf-8")
    with pytest.raises(RealSampleError, match="sha256"):
        rs.load_segmentation(bdir)

    # Valid sha256 dict, but meta["info"] is null -> RealSampleError
    meta_bytes = (bdir / "meta.json").read_bytes()
    arr_bytes = (bdir / "arrays.npz").read_bytes()
    seg_bytes = (bdir / "seg.npz").read_bytes()
    seg_meta_dict = {
        "case_id": "SYN-1",
        "case_key": "k1",
        "volume_sha256": hashlib.sha256(arr_bytes).hexdigest(),
        "meta_sha256": hashlib.sha256(meta_bytes).hexdigest(),
        "input_sha256": "abc123",
        "mask_sha256": hashlib.sha256(seg_bytes).hexdigest(),
        "review_status": "draft_ai",
        "model_version": "m1",
    }
    seg_meta_bytes = json.dumps(seg_meta_dict).encode("utf-8")
    (bdir / "seg_meta.json").write_bytes(seg_meta_bytes)
    (bdir / "manifest.json").write_text(
        json.dumps({
            "seg_input_sha256": "abc123",
            "sha256": {
                "meta.json": hashlib.sha256(meta_bytes).hexdigest(),
                "arrays.npz": hashlib.sha256(arr_bytes).hexdigest(),
                "seg.npz": hashlib.sha256(seg_bytes).hexdigest(),
                "seg_meta.json": hashlib.sha256(seg_meta_bytes).hexdigest(),
            },
        }),
        encoding="utf-8",
    )
    with pytest.raises(RealSampleError, match="info"):
        rs.load_segmentation(bdir)


# =============================================================================
# 10. AUDIT_V2174R Closure (2 P0 · 1 P1 · 3 P2 · 1 P3 across 9/9 SE(3) Poses)
# =============================================================================


def test_audit_v2174r_p0_1_wider_apical_dome_start_and_short_segments_parity_9_poses() -> None:
    """AUDIT_V2174R P0-1: Ø4->6 L10 dome 2 vs parallel Ø4 neighbor at 4.9/5.25 agrees across planner & adapter (9/9 poses)."""
    k_dist = "pair_min_surface_distance_mm"
    rules = [
        Constraint("o", "pair_overlap", "==", False, source="fixture"),
        Constraint("d", k_dist, ">=", 0.05, source="fixture"),
        Constraint("v", "pair_violation_count", "==", 0, source="fixture"),
    ]
    base = {"units": "mm", "catalog_version": "1"}
    geom = {
        "component": "implant",
        "diameter_mm": 4.0,
        "length_mm": 10.0,
        "apex_diameter_mm": 6.0,
        "apical_dome_height_mm": 2.0,
    }
    rev = review_catalog(
        dict(base, schema_version=11, components=[dict(geom, catalog_ref="R")]),
        dict(base, items=[dict(geom, ref="R")]),
    )
    rev.require_match()
    cat = CatalogItem("M", "X", "R", 4.0, 10.0, "standard", "P")

    for pose_idx, rot, trans in _se3_poses_1000mm():
        pt = lambda x, y, z: tuple((rot @ np.array([x, y, z], dtype=np.float64) + trans).tolist())
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = 0.25 * rot
        aff[:3, 3] = trans
        vol = _make_volume(aff)
        entry = pt(10.0, 10.0, 5.0)
        axis = tuple(rot[:, 2].tolist())
        bl = tuple(rot[:, 1].tolist())
        cfg = AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 10.0), surface_step_mm=0.1)

        for sep_x, exp_tuple in ((14.9, (0.0, True, 2, 0)), (15.25, (0.25, False, 0, 1))):
            adj = ImplantSolid.cylinder("N", pt(sep_x, 10.0, 7.0), axis, 6.0, 4.0)
            safety = SafetyLinkConfig(pairs=PairSafetyConfig((adj,), 0.05, 15.0), catalog_review=rev)
            pc = plan_with_diagnostics(
                _make_planner_input(
                    vol=vol,
                    platform_lps=entry,
                    axis_lps=axis,
                    bl_dir_lps=bl,
                    catalog=(cat,),
                    safety=safety,
                    surface_step_mm=0.1,
                )
            ).candidates[0]
            assert (pc.plan.apex_diameter_mm, pc.plan.apical_dome_height_mm) == (6.0, 2.0)
            ac = build_candidate(
                "replay",
                ImplantPlan.from_dict(pc.plan.to_dict()),
                vol,
                {},
                metric_names=safety.enabled_metric_names(),
                config=cfg,
                safety=safety,
            )
            for cand in (pc, ac):
                got = (
                    round(float(cand.metrics[k_dist]), 6),
                    bool(cand.metrics["pair_overlap"]),
                    int(cand.metrics["pair_violation_count"]),
                    len(_decide_single(cand, rules, k_dist).presented),
                )
                assert got == exp_tuple, (pose_idx, sep_x, got, exp_tuple)

    # Short apical dome & short middle body segments share exact conservative solid enclosure
    short_dome_segs = implant_profile_solid_segments(
        diameter_mm=4.0,
        length_mm=10.0,
        apex_diameter_mm=6.0,
        apical_dome_height_mm=0.0005,
        allow_wider_apex=True,
    )
    assert len(short_dome_segs) == 2
    assert short_dome_segs[0] == pytest.approx((0.0, 9.9995, 4.0, 6.0))
    assert short_dome_segs[1][1] == pytest.approx(1.001e-3)
    assert short_dome_segs[1][2:] == (6.0, 6.0)

    short_mid_segs = implant_profile_solid_segments(
        diameter_mm=4.0,
        length_mm=10.0,
        apex_diameter_mm=6.0,
        platform_diameter_mm=8.0,
        collar_height_mm=4.99975,
        apical_dome_height_mm=4.99975,
        allow_wider_apex=True,
    )
    assert len(short_mid_segs) == 3
    assert all(seg_len > 1e-3 for _, seg_len, _, _ in short_mid_segs)
    assert short_mid_segs[1][0] <= 4.99975 and short_mid_segs[1][0] + short_mid_segs[1][1] >= 5.00025

    # Bare plan with adapter-only apex + dome kwargs persists onto returned plan and replays identically
    vol0 = _make_volume()
    bare_p = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", None, "R")
    adj_hit = ImplantSolid.cylinder("N", (14.9, 10.0, 7.0), (0.0, 0.0, 1.0), 6.0, 4.0)
    s_pairs = SafetyLinkConfig(pairs=PairSafetyConfig((adj_hit,), 0.05, 15.0))
    c_kw = build_candidate(
        "kw",
        bare_p,
        vol0,
        {},
        metric_names=s_pairs.enabled_metric_names(),
        config=AdapterMeasurementConfig(0.0, 1.0, (0.0, 1.0, 0.0), (0.0, 5.0, 10.0), surface_step_mm=0.1),
        safety=s_pairs,
        apex_diameter_mm=6.0,
        apical_dome_height_mm=2.0,
    )
    assert c_kw.plan.apex_diameter_mm == pytest.approx(6.0)
    assert c_kw.plan.apical_dome_height_mm == pytest.approx(2.0)
    assert c_kw.metrics["pair_overlap"] is True
    c_rt = build_candidate(
        "rt",
        ImplantPlan.from_dict(c_kw.plan.to_dict()),
        vol0,
        {},
        metric_names=s_pairs.enabled_metric_names(),
        config=AdapterMeasurementConfig(0.0, 1.0, (0.0, 1.0, 0.0), (0.0, 5.0, 10.0), surface_step_mm=0.1),
        safety=s_pairs,
    )
    assert c_rt.metrics == c_kw.metrics


def test_audit_v2174r_p0_2_and_p2_2_adapter_plan_profile_persistence_and_local_collar_frustum_9_poses() -> None:
    """AUDIT_V2174R P0-2 (persist adapter-only kwargs onto returned plan) & P2-2 (body + local frustum mask replay) across 9/9 poses."""
    base = {"units": "mm", "catalog_version": "1"}
    kw = {"platform_diameter_mm": 8.0, "collar_height_mm": 2.0, "apex_diameter_mm": 3.0}
    geom = {"component": "implant", "diameter_mm": 4.0, "length_mm": 10.0, **kw}
    rev = review_catalog(
        dict(base, schema_version=11, components=[dict(geom, catalog_ref="R")]),
        dict(base, items=[dict(geom, ref="R")]),
    )
    rev.require_match()
    cat = CatalogItem("M", "X", "R", 4.0, 10.0, "standard", "P")
    k_canal = "clearance_canal_mm"

    for pose_idx, rot, trans in _se3_poses_1000mm():
        pt = lambda x, y, z: tuple((rot @ np.array([x, y, z], dtype=np.float64) + trans).tolist())
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = 0.25 * rot
        aff[:3, 3] = trans
        vol = _make_volume(aff)
        entry = pt(10.0, 10.0, 5.0)
        axis = tuple(rot[:, 2].tolist())
        bl = tuple(rot[:, 1].tolist())
        bare = ImplantPlan("standard", 4.0, 10.0, entry, axis, "none", None, "R")
        cfg = AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 10.0), surface_step_mm=0.1)

        for z_local, expect_present in ((5.5, 0), (12.0, 1)):
            lm = _line_mask(vol, 13.0, z_local)
            s_path = SafetyLinkConfig(canal=CanalSafetyConfig(CanalPath([pt(13.0, 5.0, z_local), pt(13.0, 15.0, z_local)], 0.25)))
            ks = (k_canal, "clearance_canal_effective_mm", "collision_canal") + s_path.enabled_metric_names()
            rules = [
                Constraint(
                    f"c_{k}", k, ">=" if k.startswith("clearance") else "==",
                    0.25 if k.startswith("clearance") else False, source="fixture",
                )
                for k in ks
            ]
            sr = replace(s_path, catalog_review=rev)
            pc = plan_with_diagnostics(
                _make_planner_input(
                    vol=vol, platform_lps=entry, axis_lps=axis, bl_dir_lps=bl,
                    catalog=(cat,), safety=sr, mandibular_canal=lm, surface_step_mm=0.1,
                )
            ).candidates[0]
            ac = build_candidate(
                "q", ImplantPlan.from_dict(pc.plan.to_dict()), vol, {"mandibular_canal": lm},
                metric_names=ks, config=cfg, safety=sr,
            )
            for key in (k_canal, "collision_canal", "clearance_canal_path_mm", "collision_canal_path", "clearance_canal_min_effective_mm"):
                pv, av = pc.metrics[key], ac.metrics[key]
                if isinstance(pv, float):
                    assert av == pytest.approx(pv, abs=1e-6), (pose_idx, z_local, key, pv, av)
                else:
                    assert av == pv, (pose_idx, z_local, key, pv, av)
            assert len(_decide_single(pc, rules, k_canal).presented) == expect_present, (pose_idx, z_local)
            assert len(_decide_single(ac, rules, k_canal).presented) == expect_present, (pose_idx, z_local)

            # P0-2: Adapter-only kwargs MUST persist onto c_kw.plan so serialized replay keeps exact rejection
            if z_local == 5.5:
                c_kw = build_candidate(
                    "kw", bare, vol, {"mandibular_canal": lm}, metric_names=ks, config=cfg, safety=s_path, **kw
                )
                assert c_kw.plan != bare, pose_idx
                assert c_kw.plan.platform_diameter_mm == pytest.approx(8.0)
                assert c_kw.plan.collar_height_mm == pytest.approx(2.0)
                assert c_kw.plan.apex_diameter_mm == pytest.approx(3.0)
                c_rep = build_candidate(
                    "rep", ImplantPlan.from_dict(c_kw.plan.to_dict()), vol, {"mandibular_canal": lm},
                    metric_names=ks, config=cfg, safety=s_path,
                )
                assert c_rep.metrics == c_kw.metrics, (pose_idx, c_kw.metrics, c_rep.metrics)
                assert len(_decide_single(c_kw, rules, k_canal).presented) == 0
                assert len(_decide_single(c_rep, rules, k_canal).presented) == 0

    # Collar sticking outside FOV while body fits MUST still fail closed to None in adapter
    vol0 = _make_volume()
    lm0 = _line_mask(vol0, 13.0, 12.0)
    plan_edge = ImplantPlan("standard", 4.0, 10.0, (3.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", None, "R", 8.0, 2.0, 3.0, 0.0)
    c_edge = build_candidate(
        "edge", plan_edge, vol0, {"mandibular_canal": lm0},
        metric_names=(k_canal, "collision_canal"),
        config=AdapterMeasurementConfig(0.0, 1.0, (0.0, 1.0, 0.0), (0.0, 5.0, 10.0), surface_step_mm=0.1),
    )
    assert c_edge.metrics[k_canal] is None and c_edge.metrics["collision_canal"] is None

    # GBR graft_volume_mm3 update in adapter must not drop persisted profile fields
    plan_gbr = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "gbr", None, "R")
    c_gbr = build_candidate(
        "gbr", plan_gbr, vol0, {"bone": _bone_mask(vol0), "mandibular_canal": lm0},
        metric_names=(k_canal, "planned_graft_volume_mm3"),
        config=AdapterMeasurementConfig(0.0, 1.0, (0.0, 1.0, 0.0), (0.0, 5.0, 10.0), surface_step_mm=0.1),
        **kw,
    )
    assert c_gbr.plan.platform_diameter_mm == pytest.approx(8.0)
    assert c_gbr.plan.collar_height_mm == pytest.approx(2.0)
    assert c_gbr.plan.apex_diameter_mm == pytest.approx(3.0)


def test_audit_v2174r_p1_1_commercial_validation_grouped_digits_decimal_suffix_and_parenthesized_phone(
    tmp_path: Path,
) -> None:
    """AUDIT_V2174R P1-1: Block grouped digits, decimal suffix, parenthesized phone in text & keys; keep ISO timestamps & mm dims."""
    blocked_values = (
        ("Card 4111 2222 3333 4444", ("4111", "4444")),
        ("Card 4111-2222-3333-4444", ("4111", "4444")),
        ("Card 4111.2222.3333.4444", ("4111", "4444")),
        ("Card 4111 2222 3333 4444 mm", ("4111", "4444")),
        ("Tel (212) 555-0100", ("212", "0100")),
        ("Tel +1 (212) 555-0100", ("212", "0100")),
        ("(212)555-0100", ("212", "0100")),
        ("REF 12345678901234.0", ("12345678901234",)),
        ("REF 12345678901234.0 mm", ("12345678901234",)),
        ("Card 4\u0301111 2222 3333 4444", ("4444",)),
        ("2026-02-30T09:13:32Z", ("2026-02-30",)),
    )
    for idx, (val, secrets) in enumerate(blocked_values):
        cat, kit = _valid_commercial_bundle()
        cat["source_note"] = val
        cp, kp = tmp_path / f"p11_b_{idx}_c.json", tmp_path / f"p11_b_{idx}_k.json"
        cp.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
        kp.write_text(json.dumps(kit, ensure_ascii=False), encoding="utf-8")
        rep = validate_commercial_catalog_bundle(cp, kp)
        assert rep["status"] == "INVALID_DATA", (val, rep)
        assert rep["phi_detected"] is True, (val, rep)
        assert rep["clinic_unlock_allowed"] is False, (val, rep)
        dumped = json.dumps(rep, ensure_ascii=False)
        for sec in secrets:
            assert sec not in dumped, (val, sec)

        # Same payload placed in a JSON key must also fail closed with zero key echo
        cat_k, kit_k = _valid_commercial_bundle()
        cat_k[val] = "clean"
        ckp, kkp = tmp_path / f"p11_bk_{idx}_c.json", tmp_path / f"p11_bk_{idx}_k.json"
        ckp.write_text(json.dumps(cat_k, ensure_ascii=False), encoding="utf-8")
        kkp.write_text(json.dumps(kit_k, ensure_ascii=False), encoding="utf-8")
        rep_k = validate_commercial_catalog_bundle(ckp, kkp)
        assert rep_k["status"] == "INVALID_DATA", (val, rep_k)
        assert rep_k["phi_detected"] is True, (val, rep_k)
        assert rep_k["clinic_unlock_allowed"] is False, (val, rep_k)
        dumped_k = json.dumps(rep_k, ensure_ascii=False)
        for sec in secrets:
            assert sec not in dumped_k, (val, sec)

    # Large float numeric identifier also fails closed
    cat_f, kit_f = _valid_commercial_bundle()
    cat_f["extra_float_id"] = 12345678901234.0
    cfp, kfp = tmp_path / "p11_flt_c.json", tmp_path / "p11_flt_k.json"
    cfp.write_text(json.dumps(cat_f), encoding="utf-8")
    kfp.write_text(json.dumps(kit_f), encoding="utf-8")
    rep_f = validate_commercial_catalog_bundle(cfp, kfp)
    assert rep_f["status"] == "INVALID_DATA" and rep_f["phi_detected"] is True and rep_f["clinic_unlock_allowed"] is False

    # Valid ISO-8601 timestamps and explicit decimal technical dimensions pass READY_FOR_L6
    clean_notes = (
        "2026-12-17T09:13:32Z",
        "2026-12-17T09:13:32.123456+00:00",
        "Published 2026-12-17T09:13:32Z; Sizes: 3.5, 4.0, 4.5, 5.0, 6.0 mm",
        "IFU rev 2026.12: Ø3.5/4.0/4.5/5.0/6.0 mm; lengths 8.0, 10.0, 11.5, 13.0, 15.0 mm",
    )
    for idx, note in enumerate(clean_notes):
        cat_ok, kit_ok = _valid_commercial_bundle()
        cat_ok["source_note"] = note
        cop, kop = tmp_path / f"p11_ok_{idx}_c.json", tmp_path / f"p11_ok_{idx}_k.json"
        cop.write_text(json.dumps(cat_ok, ensure_ascii=False), encoding="utf-8")
        kop.write_text(json.dumps(kit_ok, ensure_ascii=False), encoding="utf-8")
        rep_ok = validate_commercial_catalog_bundle(cop, kop)
        assert rep_ok["status"] == "READY_FOR_L6", (note, rep_ok)
        assert rep_ok["phi_detected"] is False
        assert rep_ok["clinic_unlock_allowed"] is True


def test_audit_v2174r_p2_1_direct_measure_safety_requires_drill_envelope_provenance_on_reuse() -> None:
    """AUDIT_V2174R P2-1: Direct measure_safety rejects omitted-diameter drill-mask reuse after switching Ø4 -> default Ø8."""
    plan = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", None, "R", 8.0, 2.0, 4.0, 0.0)
    vol = _make_volume()
    lm = _line_mask(vol, 13.0, 17.5)
    path = CanalPath([(10.0, 5.0, 24.0), (10.0, 15.0, 24.0)], 0.25)

    def _sc(d: float | None) -> SafetyLinkConfig:
        return SafetyLinkConfig(canal=CanalSafetyConfig(path, DrillSafetyConfig(SleeveSpec(9.0, 10.0, 5.0, 2.0), DrillKitSpec(3.0), d)))

    def _drill(d: float | None) -> dict[str, Any]:
        s = _sc(d)
        return build_candidate(
            "q", plan, vol, {"mandibular_canal": lm},
            metric_names=("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal") + s.enabled_metric_names(),
            config=AdapterMeasurementConfig(0.0, 1.0, (1.0, 0.0, 0.0), (0.0, 5.0, 10.0)),
            safety=s,
        ).metrics

    m4 = _drill(4.0)
    m8 = _drill(None)
    assert tuple(m4[k] for k in DRILL_METRICS + COMBINED_METRICS) == (0.496, 0.496, False, 0.496)
    assert tuple(m8[k] for k in DRILL_METRICS + COMBINED_METRICS) == (0.0, 0.0, True, 0.0)

    reused_args = dict(
        error_budget_mm=0.0,
        mask_canal_supplied=True,
        mask_canal_mm=m4["clearance_canal_mm"],
        mask_canal_effective_mm=m4["clearance_canal_effective_mm"],
        mask_canal_collision=m4["collision_canal"],
        drill_mask_canal_supplied=True,
        drill_mask_canal_mm=m4["clearance_drill_canal_mm"],
        drill_mask_canal_effective_mm=m4["clearance_drill_canal_effective_mm"],
        drill_mask_canal_collision=m4["collision_drill_canal"],
    )
    # Omitting drill_mask_envelope_diameter_mm on default Ø8 MUST raise SafetyLinkError (never reuse Ø4!)
    with pytest.raises(SafetyLinkError, match="drill_mask_envelope_diameter_mm"):
        measure_safety(plan, _sc(None), **reused_args)
    # Explicit mismatch (4.0 != 8.0) MUST raise SafetyLinkError
    with pytest.raises(SafetyLinkError, match="drill_mask_envelope_diameter_mm"):
        measure_safety(plan, _sc(None), drill_mask_envelope_diameter_mm=4.0, **reused_args)
    # Explicit drill override (4.0) omitting diameter provenance MUST also raise SafetyLinkError
    with pytest.raises(SafetyLinkError, match="drill_mask_envelope_diameter_mm"):
        measure_safety(plan, _sc(4.0), **reused_args)
    # Supplying matching measured diameter provenance (8.0) with Ø8 measurements succeeds cleanly
    sm_ok = measure_safety(
        plan,
        _sc(None),
        error_budget_mm=0.0,
        mask_canal_supplied=True,
        mask_canal_mm=m8["clearance_canal_mm"],
        mask_canal_effective_mm=m8["clearance_canal_effective_mm"],
        mask_canal_collision=m8["collision_canal"],
        drill_mask_canal_supplied=True,
        drill_mask_canal_mm=m8["clearance_drill_canal_mm"],
        drill_mask_canal_effective_mm=m8["clearance_drill_canal_effective_mm"],
        drill_mask_canal_collision=m8["collision_drill_canal"],
        drill_mask_envelope_diameter_mm=8.0,
    )
    assert tuple(sm_ok.metrics[k] for k in DRILL_METRICS + COMBINED_METRICS) == (0.0, 0.0, True, 0.0)


def test_audit_v2174r_p2_3_ring_basis_stability_at_x09_tie_and_shared_axis_9_poses() -> None:
    """AUDIT_V2174R P2-3: Local axis |x|==0.9 (and +-0.9 / +-1.0) yields identical clearance & gate in planner & adapter (9/9 poses)."""
    k_canal = "clearance_canal_mm"
    cat = CatalogItem("M", "X", "R", 4.0, 10.0, "standard", "P")
    rules = [Constraint("canal", k_canal, ">=", 0.392, source="fixture")]

    for local_axis, expect_val, expect_pres in (
        (np.array([0.9, 0.0, math.sqrt(0.19)], dtype=np.float64), 0.39, 0),
        (np.array([-0.9, 0.0, math.sqrt(0.19)], dtype=np.float64), None, None),
        (np.array([1.0, 0.0, 0.0], dtype=np.float64), None, None),
        (np.array([-1.0, 0.0, 0.0], dtype=np.float64), None, None),
    ):
        planner_vals: list[float] = []
        adapter_vals: list[float] = []
        for pose_idx, rot, trans in _se3_poses_1000mm():
            pt = lambda x, y, z: tuple((rot @ np.array([x, y, z], dtype=np.float64) + trans).tolist())
            aff = np.eye(4, dtype=np.float64)
            aff[:3, :3] = 0.25 * rot
            aff[:3, 3] = trans
            vol = _make_volume(aff)
            mask = np.zeros(vol.data.shape, dtype=bool)
            mask[20, 52, 40] = True
            lm = LabelMap(mask, aff)
            axis = tuple((rot @ local_axis).tolist())
            bl = tuple(rot[:, 1].tolist())
            entry = pt(10.0, 10.0, 5.0)
            if local_axis[0] < 0.0:
                entry = pt(15.0, 10.0, 5.0)
                mask = np.zeros(vol.data.shape, dtype=bool)
                mask[20, 52, 60] = True
                lm = LabelMap(mask, aff)

            pc = plan_with_diagnostics(
                _make_planner_input(
                    vol=vol, platform_lps=entry, axis_lps=axis, bl_dir_lps=bl,
                    catalog=(cat,), mandibular_canal=lm, surface_step_mm=0.25,
                )
            ).candidates[0]
            ac = build_candidate(
                "q", pc.plan, vol, {"mandibular_canal": lm},
                metric_names=(k_canal, "clearance_canal_effective_mm", "collision_canal"),
                config=AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 10.0), surface_step_mm=0.25),
            )
            assert pc.metrics[k_canal] == ac.metrics[k_canal], (local_axis.tolist(), pose_idx)
            planner_vals.append(float(pc.metrics[k_canal]))
            adapter_vals.append(float(ac.metrics[k_canal]))
            if expect_val is not None:
                assert pc.metrics[k_canal] == pytest.approx(expect_val, abs=1e-9), pose_idx
                assert len(_decide_single(pc, rules, k_canal).presented) == expect_pres
                assert len(_decide_single(ac, rules, k_canal).presented) == expect_pres
        assert len(set(planner_vals)) == 1, (local_axis.tolist(), planner_vals)
        assert planner_vals == adapter_vals


def test_audit_v2174r_p3_1_ios_close_step_rejects_ambiguous_duplicate_mesh_names_warm_and_cold_9_poses() -> None:
    """AUDIT_V2174R P3-1: Duplicate mesh names rejected before cache lookup on both warm & cold caches across 9/9 SE(3) poses."""
    verts, faces = _open_hemisphere_mesh()
    for pose_idx, rot, trans in _se3_poses_1000mm():
        v1 = verts @ rot.T + trans
        v2 = (verts + np.array([15.0, 0.0, 0.0])) @ rot.T + trans
        v_other = (verts + np.array([0.0, 25.0, 0.0])) @ rot.T + trans
        bundle = SimpleNamespace(
            case_id=f"DUP-{pose_idx}",
            frame="CBCT_LPS",
            meshes=[MeshData("ios", v1.copy(), faces.copy()), MeshData("antagonist", v_other.copy(), faces.copy())],
            cad_meshes={},
            meta={},
        )
        old = st.cad_mesh_for(bundle, "ios")
        assert old is not None, pose_idx
        assert "ios" in bundle.cad_meshes

        # Append a second same-name scan 15 mm away -> warm cache MUST be evicted and rejected (None)
        bundle.meshes.append(MeshData("ios", v2.copy(), faces.copy()))
        assert st.cad_mesh_for(bundle, "ios") is None, f"pose {pose_idx}: warm cache returned stale duplicate"
        assert "ios" not in bundle.cad_meshes
        assert bundle.meta["ios_close"]["ios"]["status"] == "UNKNOWN"

        # Cold cache also returns None
        bundle.cad_meshes.clear()
        assert st.cad_mesh_for(bundle, "ios") is None, f"pose {pose_idx}: cold cache failed"

        # close_bundle_meshes rejects ambiguous 'ios' while still closing unambiguous 'antagonist'
        info = st.close_bundle_meshes(bundle)
        assert info["ios"]["status"] == "UNKNOWN"
        assert "ios" not in bundle.cad_meshes
        assert info["antagonist"]["status"] == "ESTIMATED"
        assert st.cad_mesh_for(bundle, "antagonist") is not None

        # Even two already-closed same-name meshes are rejected
        closed_dup = SimpleNamespace(
            case_id=f"DUP-CLOSED-{pose_idx}",
            frame="CBCT_LPS",
            meshes=[
                MeshData("ios", old.vertices_lps.copy(), old.faces.copy()),
                MeshData("ios", old.vertices_lps.copy() + np.array([15.0, 0.0, 0.0]), old.faces.copy()),
            ],
            cad_meshes={},
            meta={},
        )
        assert st.cad_mesh_for(closed_dup, "ios") is None
        assert closed_dup.meta["ios_close"]["ios"]["status"] == "UNKNOWN"

        # Removing the duplicate restores normal closure
        bundle.meshes = [m for m in bundle.meshes if m.name != "ios"] + [MeshData("ios", v2.copy(), faces.copy())]
        recovered = st.cad_mesh_for(bundle, "ios")
        assert recovered is not None
        assert float(np.linalg.norm(v2[0] - recovered.vertices_lps[0])) == pytest.approx(0.0, abs=1e-9)


# =============================================================================
# 11. AUDIT_V2174R2 Final Polish Closure (3 P2 · 1 P3 across 9/9 SE(3) Poses)
# =============================================================================


def test_audit_v2174r2_p2_1_plain_body_default_drill_requires_envelope_provenance() -> None:
    """AUDIT_V2174R2 P2-1: Plain Ø4 L10 default drill (== body Ø4) MUST require drill_mask_envelope_diameter_mm."""
    plan = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", None, "R")
    vol = _make_volume()
    lm = _line_mask(vol, 11.75, 17.5)
    path = CanalPath([(10.0, 5.0, 24.0), (10.0, 15.0, 24.0)], 0.25)

    def _sc(d: float | None) -> SafetyLinkConfig:
        return SafetyLinkConfig(
            canal=CanalSafetyConfig(path, DrillSafetyConfig(SleeveSpec(9.0, 10.0, 5.0, 2.0), DrillKitSpec(3.0), d))
        )

    def _drill(d: float | None) -> dict[str, Any]:
        s = _sc(d)
        return build_candidate(
            "q",
            plan,
            vol,
            {"mandibular_canal": lm},
            metric_names=("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal") + s.enabled_metric_names(),
            config=AdapterMeasurementConfig(0.0, 1.0, (1.0, 0.0, 0.0), (0.0, 5.0, 10.0)),
            safety=s,
        ).metrics

    m2 = _drill(2.0)
    m4 = _drill(None)
    assert m2["clearance_canal_min_effective_mm"] == pytest.approx(0.247, abs=1e-3)
    assert m2["collision_drill_canal"] is False
    assert tuple(m4[k] for k in DRILL_METRICS + COMBINED_METRICS) == (0.0, 0.0, True, 0.0)

    replayed_m2 = dict(
        error_budget_mm=0.0,
        mask_canal_supplied=True,
        mask_canal_mm=m2["clearance_canal_mm"],
        mask_canal_effective_mm=m2["clearance_canal_effective_mm"],
        mask_canal_collision=m2["collision_canal"],
        drill_mask_canal_supplied=True,
        drill_mask_canal_mm=m2["clearance_drill_canal_mm"],
        drill_mask_canal_effective_mm=m2["clearance_drill_canal_effective_mm"],
        drill_mask_canal_collision=m2["collision_drill_canal"],
    )
    # Omitting diameter provenance on default Ø4 (== body Ø4) MUST raise SafetyLinkError (no exemption!)
    with pytest.raises(SafetyLinkError, match="drill_mask_envelope_diameter_mm"):
        measure_safety(plan, _sc(None), **replayed_m2)
    # Stating the stale Ø2 diameter against default Ø4 MUST raise SafetyLinkError
    with pytest.raises(SafetyLinkError, match="drill_mask_envelope_diameter_mm"):
        measure_safety(plan, _sc(None), drill_mask_envelope_diameter_mm=2.0, **replayed_m2)
    # Also raises when mask_canal_supplied=False and external drill_mask_canal_supplied=True omits provenance
    with pytest.raises(SafetyLinkError, match="drill_mask_envelope_diameter_mm"):
        measure_safety(
            plan,
            _sc(None),
            error_budget_mm=0.0,
            drill_mask_canal_supplied=True,
            drill_mask_canal_mm=m2["clearance_drill_canal_mm"],
            drill_mask_canal_effective_mm=m2["clearance_drill_canal_effective_mm"],
            drill_mask_canal_collision=m2["collision_drill_canal"],
        )
    # Supplying matching measured diameter provenance (4.0) with Ø4 measurements succeeds cleanly
    sm_ok = measure_safety(
        plan,
        _sc(None),
        error_budget_mm=0.0,
        mask_canal_supplied=True,
        mask_canal_mm=m4["clearance_canal_mm"],
        mask_canal_effective_mm=m4["clearance_canal_effective_mm"],
        mask_canal_collision=m4["collision_canal"],
        drill_mask_canal_supplied=True,
        drill_mask_canal_mm=m4["clearance_drill_canal_mm"],
        drill_mask_canal_effective_mm=m4["clearance_drill_canal_effective_mm"],
        drill_mask_canal_collision=m4["collision_drill_canal"],
        drill_mask_envelope_diameter_mm=4.0,
    )
    assert tuple(sm_ok.metrics[k] for k in DRILL_METRICS + COMBINED_METRICS) == (0.0, 0.0, True, 0.0)


def test_audit_v2174r2_p2_2_truncated_sinus_preserves_witnessed_collar_hit_on_adapter_replay_9_poses() -> None:
    """AUDIT_V2174R2 P2-2: V2-168 truncated sinus fixture preserves witnessed collar hit (0, True) & no-hit (None, None) in planner & adapter across 9/9 poses."""
    it = CatalogItem(
        "M",
        "X",
        "COL_SIN",
        4.0,
        10.0,
        "standard",
        "P",
        apex_diameter_mm=3.0,
        platform_diameter_mm=8.0,
        collar_height_mm=2.0,
    )
    sinus_keys = ("clearance_sinus_mm", "clearance_sinus_effective_mm", "collision_sinus")

    for pose_idx, rot, trans in _se3_poses_1000mm():
        pt = lambda x, y, z: tuple((rot @ np.array([x, y, z], dtype=np.float64) + trans).tolist())
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = 0.5 * rot
        aff[:3, 3] = trans
        vol = _make_volume(aff, shape_kji=(41, 41, 41))
        bone = LabelMap(np.ones(vol.data.shape, dtype=bool), aff)
        entry = pt(10.0, 10.0, 5.0)
        axis = tuple(rot[:, 2].tolist())
        bl = tuple(rot[:, 0].tolist())
        cfg = AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 10.0))

        def _check_case(sinus_arr: np.ndarray, expect_val: float | None, expect_col: bool | None) -> None:
            sinus_lm = LabelMap(sinus_arr, aff)
            inp = PlannerInput(
                case_ref=f"trunc-sinus-r2-{pose_idx}",
                volume=vol,
                masks=AnatomyMasks(bone=bone, maxillary_sinus=sinus_lm),
                prosthetic=ProstheticTarget(16, entry, axis, bl),
                catalog=(it,),
                catalog_meta=CatalogMetadata("T", "1", SYNTH_REVIEWER, "synth"),
                config=PlannerConfig(
                    SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (0.0,), 2),
                    MeasurementConfig("1", SYNTH_REVIEWER, 1.0, 0.0),
                ),
            )
            pc = plan_with_diagnostics(inp).candidates[0]
            ac = build_candidate(
                "replay",
                ImplantPlan.from_dict(pc.plan.to_dict()),
                vol,
                {"bone": bone, "maxillary_sinus": sinus_lm},
                metric_names=sinus_keys,
                config=cfg,
            )
            for cand in (pc, ac):
                if expect_val is None:
                    assert cand.metrics["clearance_sinus_mm"] is None, pose_idx
                    assert cand.metrics["clearance_sinus_effective_mm"] is None, pose_idx
                    assert cand.metrics["collision_sinus"] is None, pose_idx
                else:
                    assert cand.metrics["clearance_sinus_mm"] == pytest.approx(expect_val, abs=1e-9), pose_idx
                    assert cand.metrics["clearance_sinus_effective_mm"] == pytest.approx(expect_val, abs=1e-9), pose_idx
                    assert cand.metrics["collision_sinus"] is expect_col, pose_idx

        # 1. Collar-only hit ([0,0,0] triggers truncation; [11,20,26] = (13,10,5.5) radius 3 inside 3.5 mm collar)
        sinus_collar = np.zeros(vol.data.shape, dtype=bool)
        sinus_collar[0, 0, 0] = True
        sinus_collar[11, 20, 26] = True
        _check_case(sinus_collar, 0.0, True)

        # 2. Body hit ([0,0,0] + [20,20,20])
        sinus_body = np.zeros(vol.data.shape, dtype=bool)
        sinus_body[0, 0, 0] = True
        sinus_body[20, 20, 20] = True
        _check_case(sinus_body, 0.0, True)

        # 3. No-hit control ([0,0,0] only) -> fail closed (None, None)
        sinus_none = np.zeros(vol.data.shape, dtype=bool)
        sinus_none[0, 0, 0] = True
        _check_case(sinus_none, None, None)

        # 4. Non-zero error_budget_mm + adapter-only kwargs on collar hit (pose 0 & 8)
        if pose_idx in (0, 8):
            bare = ImplantPlan("standard", 4.0, 10.0, entry, axis, "none", None, "COL_SIN")
            ac_eb = build_candidate(
                "eb",
                bare,
                vol,
                {"bone": bone, "maxillary_sinus": LabelMap(sinus_collar, aff)},
                metric_names=sinus_keys,
                config=AdapterMeasurementConfig(0.1234, 1.0, bl, (0.0, 5.0, 10.0)),
                platform_diameter_mm=8.0,
                collar_height_mm=2.0,
                apex_diameter_mm=3.0,
            )
            assert ac_eb.metrics["clearance_sinus_mm"] == pytest.approx(0.0, abs=1e-9)
            assert ac_eb.metrics["clearance_sinus_effective_mm"] == pytest.approx(-0.1234, abs=1e-12)
            assert ac_eb.metrics["collision_sinus"] is True


def test_audit_v2174r2_p2_3_continuous_azimuth_eliminates_ring_discontinuity_across_s2_9_poses() -> None:
    """AUDIT_V2174R2 P2-3: Local axis (sqrt(1-1e-6), 0, 0.001) + all boundary/diagonal S^2 axes are 9/9 pose-invariant in planner & adapter."""
    k_canal = "clearance_canal_mm"
    cat = CatalogItem("M", "X", "R", 4.0, 10.0, "standard", "P")
    rules = [Constraint("canal", k_canal, ">=", 0.392, source="fixture")]

    test_axes = (
        ("yz2=1e-6_exact", np.array([math.sqrt(1.0 - 1e-6), 0.0, 0.001], dtype=np.float64), 0.39, 0),
        ("yz2=1e-6_neg", np.array([-math.sqrt(1.0 - 1e-6), 0.0, 0.001], dtype=np.float64), 0.39, 0),
        ("yz2=1e-6_diag", np.array([math.sqrt(1.0 - 1e-6), 0.0006, 0.0008], dtype=np.float64), 0.39, 0),
        ("yz2=1e-12_pole_edge", np.array([math.sqrt(1.0 - 1e-12), 0.0, 1e-6], dtype=np.float64), 0.39, 0),
        ("yz2=0.05_blend_lo", np.array([math.sqrt(0.95), 0.0, math.sqrt(0.05)], dtype=np.float64), 0.39, 0),
        ("yz2=0.15_blend_mid", np.array([math.sqrt(0.85), 0.0, math.sqrt(0.15)], dtype=np.float64), 0.39, 0),
        ("yz2=0.19_x09", np.array([0.9, 0.0, math.sqrt(0.19)], dtype=np.float64), 0.39, 0),
        ("yz2=0.25_blend_hi", np.array([math.sqrt(0.75), 0.0, 0.5], dtype=np.float64), 0.39, 0),
        ("yz2=0.25_diag", np.array([math.sqrt(0.75), 0.3, 0.4], dtype=np.float64), None, None),
        ("yz2=0_pos_x", np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.39, 0),
    )

    for label, local_axis, expect_val, expect_pres in test_axes:
        local_axis = local_axis / float(np.linalg.norm(local_axis))
        planner_vals: list[float] = []
        adapter_vals: list[float] = []
        for pose_idx, rot, trans in _se3_poses_1000mm():
            pt = lambda x, y, z: tuple((rot @ np.array([x, y, z], dtype=np.float64) + trans).tolist())
            aff = np.eye(4, dtype=np.float64)
            aff[:3, :3] = 0.25 * rot
            aff[:3, 3] = trans
            vol = _make_volume(aff)
            mask = np.zeros(vol.data.shape, dtype=bool)
            if local_axis[0] < 0.0:
                entry = pt(15.0, 10.0, 5.0)
                mask[20, 52, 60] = True
            else:
                entry = pt(10.0, 10.0, 5.0)
                mask[20, 52, 40] = True
            lm = LabelMap(mask, aff)
            axis = tuple((rot @ local_axis).tolist())
            bl = tuple(rot[:, 1].tolist())

            pc = plan_with_diagnostics(
                _make_planner_input(
                    vol=vol,
                    platform_lps=entry,
                    axis_lps=axis,
                    bl_dir_lps=bl,
                    catalog=(cat,),
                    mandibular_canal=lm,
                    surface_step_mm=0.25,
                )
            ).candidates[0]
            ac = build_candidate(
                "q",
                pc.plan,
                vol,
                {"mandibular_canal": lm},
                metric_names=(k_canal, "clearance_canal_effective_mm", "collision_canal"),
                config=AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 10.0), surface_step_mm=0.25),
            )
            assert pc.metrics[k_canal] == ac.metrics[k_canal], (label, pose_idx, pc.metrics[k_canal], ac.metrics[k_canal])
            planner_vals.append(float(pc.metrics[k_canal]))
            adapter_vals.append(float(ac.metrics[k_canal]))
            if expect_val is not None:
                assert pc.metrics[k_canal] == pytest.approx(expect_val, abs=1e-9), (label, pose_idx, pc.metrics[k_canal])
                assert len(_decide_single(pc, rules, k_canal).presented) == expect_pres, (label, pose_idx)
                assert len(_decide_single(ac, rules, k_canal).presented) == expect_pres, (label, pose_idx)
        assert len(set(planner_vals)) == 1, (label, planner_vals)
        assert planner_vals == adapter_vals


def test_audit_v2174r2_p3_1_bounded_unit_qualified_dimension_lists_pass_while_blocking_ids(
    tmp_path: Path,
) -> None:
    """AUDIT_V2174R2 P3-1: Valid unit-qualified bounded dimension lists pass READY_FOR_L6 while identifier/card/phone payloads remain blocked."""
    valid_notes = (
        "Lengths 8, 10, 12, 14, 16 mm",
        "3.25 3.75 4.25 4.75 mm",
        "Lengths 8, 10, 12, 14, 16 mm.",
        "Lengths 6, 8, 10, 11.5, 13, 15, 18 mm",
        "Diameters 3.5, 4.0, 4.5, 5.0 mm; Lengths 8, 10, 12, 14, 16 mm",
        "Angles 0, 15, 30, 45 deg",
        "Torques 15, 25, 35, 45, 50 Ncm",
        "Speeds 800, 1000, 1200, 1500 rpm",
    )
    for idx, note in enumerate(valid_notes):
        cat, kit = _valid_commercial_bundle()
        cat["source_note"] = note
        cp, kp = tmp_path / f"r2_p31_ok_{idx}_c.json", tmp_path / f"r2_p31_ok_{idx}_k.json"
        cp.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
        kp.write_text(json.dumps(kit, ensure_ascii=False), encoding="utf-8")
        rep = validate_commercial_catalog_bundle(cp, kp)
        assert rep["status"] == "READY_FOR_L6", (note, rep)
        assert rep["phi_detected"] is False, (note, rep)
        assert rep["clinic_unlock_allowed"] is True, (note, rep)

    blocked_notes = (
        ("Lengths 8, 10, 12, 14, 16", ("14", "16")),
        ("3.25 3.75 4.25 4.75", ("3.25", "4.75")),
        ("Card 4111 2222 3333 4444 mm", ("4111", "4444")),
        ("Card 4111, 2222, 3333, 4444 mm", ("4111", "4444")),
        ("Card 41 11 22 22 33 33 44 44 mm", ("41", "44")),
        ("Card 4111 2222 33.44 mm", ("4111", "33.44")),
        ("ID 123, 456, 789 mm", ("123", "789")),
        ("ID 01, 02, 03, 04, 05 mm", ("05",)),
        ("REF 12345678901234.0 mm", ("12345678901234",)),
        ("12.3456789 mm", ("12.3456789",)),
        ("Tel (212) 555-0100 mm", ("212", "0100")),
        ("Card 4111 2222 3333 4444; Lengths 8, 10, 12, 14, 16 mm", ("4111", "4444")),
    )
    for idx, (note, secrets) in enumerate(blocked_notes):
        cat, kit = _valid_commercial_bundle()
        cat["source_note"] = note
        cp, kp = tmp_path / f"r2_p31_bad_{idx}_c.json", tmp_path / f"r2_p31_bad_{idx}_k.json"
        cp.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
        kp.write_text(json.dumps(kit, ensure_ascii=False), encoding="utf-8")
        rep = validate_commercial_catalog_bundle(cp, kp)
        assert rep["status"] == "INVALID_DATA", (note, rep)
        assert rep["phi_detected"] is True, (note, rep)
        assert rep["clinic_unlock_allowed"] is False, (note, rep)
        dumped = json.dumps(rep, ensure_ascii=False)
        for sec in secrets:
            assert sec not in dumped, (note, sec)


# =============================================================================
# 12. AUDIT_V2174R3 Surgical Closure (1 P1 · 2 P2 · 1 P3 across 9/9 SE(3) Poses)
# =============================================================================


def test_audit_v2174r3_p1_1_grouped_identifiers_and_id_card_contexts_blocked_with_units(
    tmp_path: Path,
) -> None:
    """AUDIT_V2174R3 P1-1: Grouped identifiers and explicit ID/card contexts with trailing units fail closed with zero echo."""
    blocked_notes = (
        ("ID 98-12-78-34-56 mm", ("98", "56")),
        ("Card 1111 2222 3333 4444 rpm", ("1111", "4444")),
        ("98-12-78-34-56 mm", ("98", "56")),
        ("98 - 12 - 78 - 34 - 56 mm", ("98", "56")),
        ("98-12-78-34-56.0 mm", ("98", "56")),
        ("12-34-56-78 90 mm", ("12", "90")),
        ("98_12_78_34_56 mm", ("98", "56")),
        ("98:12:78:34:56 mm", ("98", "56")),
        ("98.12.78.34 56 mm", ("98", "56")),
        ("12345678; 90 mm", ("12345678",)),
        ("1111 2222 3333 4444 rpm", ("1111", "4444")),
        ("1111-2222-3333-4444 rpm", ("1111", "4444")),
        ("1111/2222/3333/4444 rpm", ("1111", "4444")),
        ("Card 1111, 2222, 3333, 4444 rpm", ("1111", "4444")),
        ("Card (backup) 1111, 2222, 3333, 4444 rpm", ("1111", "4444")),
        ("ID 10, 20, 30, 40, 50 mm", ("40", "50")),
        ("ID: 600, 800, 1000 um", ("600", "1000")),
        ("Account 1000, 2000, 3000, 4000 rpm", ("1000", "4000")),
        ("SSN 10, 20, 30, 40, 50 mm", ("40", "50")),
        ("C\u0301ard 1111 2222 3333 4444 rpm", ("1111", "4444")),
        ("ID 98\u201312\u201378\u201334\u201356 mm", ("98", "56")),
    )
    for idx, (note, secrets) in enumerate(blocked_notes):
        cat, kit = _valid_commercial_bundle()
        cat["source_note"] = note
        cp, kp = tmp_path / f"r3_p11_b_{idx}_c.json", tmp_path / f"r3_p11_b_{idx}_k.json"
        cp.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
        kp.write_text(json.dumps(kit, ensure_ascii=False), encoding="utf-8")
        rep = validate_commercial_catalog_bundle(cp, kp)
        assert rep["status"] == "INVALID_DATA", (note, rep)
        assert rep["phi_detected"] is True, (note, rep)
        assert rep["clinic_unlock_allowed"] is False, (note, rep)
        dumped = json.dumps(rep, ensure_ascii=False)
        for sec in secrets:
            assert sec not in dumped, (note, sec)

        # Same payload placed in a JSON key must also fail closed with zero echo
        cat_k, kit_k = _valid_commercial_bundle()
        cat_k[note] = "clean"
        ckp, kkp = tmp_path / f"r3_p11_bk_{idx}_c.json", tmp_path / f"r3_p11_bk_{idx}_k.json"
        ckp.write_text(json.dumps(cat_k, ensure_ascii=False), encoding="utf-8")
        kkp.write_text(json.dumps(kit_k, ensure_ascii=False), encoding="utf-8")
        rep_k = validate_commercial_catalog_bundle(ckp, kkp)
        assert rep_k["status"] == "INVALID_DATA", (note, rep_k)
        assert rep_k["phi_detected"] is True, (note, rep_k)
        assert rep_k["clinic_unlock_allowed"] is False, (note, rep_k)
        dumped_k = json.dumps(rep_k, ensure_ascii=False)
        for sec in secrets:
            assert sec not in dumped_k, (note, sec)

    valid_notes = (
        "Lengths 8, 10, 12, 14, 16 mm",
        "3.25 3.75 4.25 4.75 mm",
        "Speeds 800, 1000, 1200, 1500 rpm",
        "Speeds 1000, 1500, 2000, 3000 rpm",
        "Sleeve ID 5.0 mm; Lengths 8, 10, 12, 14, 16 mm",
        "Item ID FIX-4010; Sizes 600, 800, 1000 um",
    )
    for idx, note in enumerate(valid_notes):
        cat, kit = _valid_commercial_bundle()
        cat["source_note"] = note
        cp, kp = tmp_path / f"r3_p11_ok_{idx}_c.json", tmp_path / f"r3_p11_ok_{idx}_k.json"
        cp.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
        kp.write_text(json.dumps(kit, ensure_ascii=False), encoding="utf-8")
        rep = validate_commercial_catalog_bundle(cp, kp)
        assert rep["status"] == "READY_FOR_L6", (note, rep)
        assert rep["phi_detected"] is False, (note, rep)
        assert rep["clinic_unlock_allowed"] is True, (note, rep)


def test_audit_v2174r3_p3_1_declared_micrometre_inclusive_1000_um_limit(tmp_path: Path) -> None:
    """AUDIT_V2174R3 P3-1: Inclusive 1000 um limit passes READY_FOR_L6 while >1000 um and ID contexts fail closed."""
    valid_notes = (
        "Sizes 600, 800, 999 um",
        "Sizes 600, 800, 1000 um",
        "Sizes 100, 250, 500, 750, 1000 um",
        "Sizes 1000, 800, 600 um",
        "Sizes 600, 800, 1000.0 um",
        "Speeds 500, 1000, 2500, 5000 rpm",
        "Angles 0, 90, 180, 270, 360 deg",
    )
    for idx, note in enumerate(valid_notes):
        cat, kit = _valid_commercial_bundle()
        cat["source_note"] = note
        cp, kp = tmp_path / f"r3_p31_ok_{idx}_c.json", tmp_path / f"r3_p31_ok_{idx}_k.json"
        cp.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
        kp.write_text(json.dumps(kit, ensure_ascii=False), encoding="utf-8")
        rep = validate_commercial_catalog_bundle(cp, kp)
        assert rep["status"] == "READY_FOR_L6", (note, rep)
        assert rep["phi_detected"] is False, (note, rep)
        assert rep["clinic_unlock_allowed"] is True, (note, rep)

    blocked_notes = (
        ("Sizes 600, 800, 1001 um", ("1001",)),
        ("Sizes 600, 800, 1000.1 um", ("1000.1",)),
        ("Sizes 1000, 2000, 3000 um", ("2000", "3000")),
        ("Speeds 1000, 2000, 3000, 5001 rpm", ("5001",)),
        ("Angles 0, 90, 180, 270, 361 deg", ("361",)),
        ("ID 600, 800, 1000 um", ("600", "1000")),
    )
    for idx, (note, secrets) in enumerate(blocked_notes):
        cat, kit = _valid_commercial_bundle()
        cat["source_note"] = note
        cp, kp = tmp_path / f"r3_p31_bad_{idx}_c.json", tmp_path / f"r3_p31_bad_{idx}_k.json"
        cp.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
        kp.write_text(json.dumps(kit, ensure_ascii=False), encoding="utf-8")
        rep = validate_commercial_catalog_bundle(cp, kp)
        assert rep["status"] == "INVALID_DATA", (note, rep)
        assert rep["phi_detected"] is True, (note, rep)
        assert rep["clinic_unlock_allowed"] is False, (note, rep)
        dumped = json.dumps(rep, ensure_ascii=False)
        for sec in secrets:
            assert sec not in dumped, (note, sec)


def test_audit_v2174r3_p2_1_collision_and_presentation_invariant_at_yz2_025_and_boundaries_9_poses() -> None:
    """AUDIT_V2174R3 P2-1: Grazing voxel collision & presentation are 9/9 pose-invariant at yz2=0.25, 0.05, 1e-12, 0."""
    cat = CatalogItem("M", "X", "R", 4.0, 10.0, "standard", "P")
    rules = [Constraint("no_col", "collision_canal", "==", False, source="fixture")]
    cases = (
        (
            "yz2=0.25_exact_hit",
            np.array([math.sqrt(0.75), 0.0, 0.5], dtype=np.float64),
            np.array([-0.5, 0.0, math.sqrt(0.75)], dtype=np.float64),
            2.05,
            True,
            0,
        ),
        (
            "yz2=0.25_clear_ctrl",
            np.array([math.sqrt(0.75), 0.0, 0.5], dtype=np.float64),
            np.array([-0.5, 0.0, math.sqrt(0.75)], dtype=np.float64),
            2.25,
            False,
            1,
        ),
        (
            "yz2=0.05_blend_lo_hit",
            np.array([math.sqrt(0.95), 0.0, math.sqrt(0.05)], dtype=np.float64),
            np.array([-math.sqrt(0.05), 0.0, math.sqrt(0.95)], dtype=np.float64),
            2.05,
            True,
            0,
        ),
        (
            "yz2=1e-12_pole_hit",
            np.array([math.sqrt(1.0 - 1e-12), 0.0, 1e-6], dtype=np.float64),
            np.array([-1e-6, 0.0, math.sqrt(1.0 - 1e-12)], dtype=np.float64),
            2.05,
            True,
            0,
        ),
        (
            "yz2=0_pos_x_hit",
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            2.05,
            True,
            0,
        ),
    )
    center_loc = np.array([12.5, 12.5, 12.5], dtype=np.float64)
    for label, a_loc, w_loc, offset_w, exp_col, exp_pres in cases:
        a_loc = a_loc / float(np.linalg.norm(a_loc))
        w_loc = w_loc / float(np.linalg.norm(w_loc))
        e_loc = center_loc - 5.0 * a_loc - offset_w * w_loc
        for pose_idx, rot, trans in _se3_poses_1000mm():
            aff = np.eye(4, dtype=np.float64)
            aff[:3, :3] = 0.25 * rot
            aff[:3, 3] = trans
            vol = _make_volume(aff)
            mask = np.zeros(vol.data.shape, dtype=bool)
            mask[50, 50, 50] = True
            lm = LabelMap(mask, aff)
            entry = tuple((rot @ e_loc + trans).tolist())
            axis = tuple((rot @ a_loc).tolist())
            apex = tuple((rot @ (e_loc + 10.0 * a_loc) + trans).tolist())
            bl = tuple(rot[:, 1].tolist())

            pc = plan_with_diagnostics(
                _make_planner_input(
                    vol=vol,
                    platform_lps=entry,
                    axis_lps=axis,
                    bl_dir_lps=bl,
                    catalog=(cat,),
                    mandibular_canal=lm,
                    surface_step_mm=0.25,
                )
            ).candidates[0]
            ac = build_candidate(
                "replay",
                ImplantPlan.from_dict(pc.plan.to_dict()),
                vol,
                {"mandibular_canal": lm},
                metric_names=("clearance_canal_mm", "collision_canal"),
                config=AdapterMeasurementConfig(0.0, 1.0, bl, (0.0, 5.0, 10.0), surface_step_mm=0.25),
            )
            imp = Implant(entry, apex, 4.0)
            r_dir = clearance_to_structure(
                imp,
                lm,
                vol,
                error_budget_mm=0.0,
                structure_name="mandibular_canal",
                surface_step_mm=0.25,
                covariant=True,
                exact_axis_lps=axis,
                exact_length_mm=10.0,
            )
            ev = BatchClearanceEvaluator(lm, vol, ((0, 0, 0), (101, 101, 101)), structure_name="mandibular_canal")
            r_cache = _eval_covariant_clearance_with_cache(
                ev,
                imp,
                error_budget_mm=0.0,
                surface_step_mm=0.25,
                exact_axis_lps=axis,
                exact_length_mm=10.0,
            )
            assert pc.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9), (label, pose_idx)
            assert ac.metrics["clearance_canal_mm"] == pytest.approx(0.0, abs=1e-9), (label, pose_idx)
            assert pc.metrics["collision_canal"] is exp_col, (label, pose_idx, pc.metrics)
            assert ac.metrics["collision_canal"] is exp_col, (label, pose_idx, ac.metrics)
            assert r_dir["collision"] is exp_col and r_cache["collision"] is exp_col, (label, pose_idx, r_dir, r_cache)
            assert len(_decide_single(pc, rules, "clearance_canal_mm").presented) == exp_pres, (label, pose_idx)
            assert len(_decide_single(ac, rules, "clearance_canal_mm").presented) == exp_pres, (label, pose_idx)


def test_audit_v2174r3_p2_2_direct_and_cached_covariant_fov_analytic_extents_9_poses() -> None:
    """AUDIT_V2174R3 P2-2: Analytic cylinder extents enforce consistent 9/9 FOV rejection before refinement clipping."""
    pole_axis = np.array([math.sqrt(1.0 - 1e-12), 0.0, 1e-6], dtype=np.float64)
    tilt_axis = np.array([math.sqrt(0.75), 0.0, 0.5], dtype=np.float64)

    out_of_fov_cases = (
        ("exact_p22_lo_y_-0.002", np.array([10.0, 1.998, 5.0], dtype=np.float64), pole_axis),
        ("hi_y_+0.002_over", np.array([10.0, 23.002, 5.0], dtype=np.float64), pole_axis),
        ("tilted_yz2_025_lo_z_-0.002", np.array([10.0, 10.0, 2.0 * math.sqrt(0.75) - 0.002], dtype=np.float64), tilt_axis),
    )
    for label, e_loc, a_loc in out_of_fov_cases:
        for pose_idx, rot, trans in _se3_poses_1000mm():
            aff = np.eye(4, dtype=np.float64)
            aff[:3, :3] = 0.25 * rot
            aff[:3, 3] = trans
            vol = _make_volume(aff)
            mask = np.zeros(vol.data.shape, dtype=bool)
            mask[20, 20, 40] = True
            lm = LabelMap(mask, aff)
            entry = tuple((rot @ e_loc + trans).tolist())
            axis = tuple((rot @ a_loc).tolist())
            apex = tuple((rot @ (e_loc + 10.0 * a_loc) + trans).tolist())
            imp = Implant(entry, apex, 4.0)
            ev = BatchClearanceEvaluator(lm, vol, ((0, 0, 0), (101, 101, 101)), structure_name="mandibular_canal")
            for exact_kw in (
                {"exact_axis_lps": axis, "exact_length_mm": 10.0},
                {"exact_axis_lps": None, "exact_length_mm": None},
            ):
                with pytest.raises(GeometryError, match="FOV"):
                    clearance_to_structure(
                        imp,
                        lm,
                        vol,
                        error_budget_mm=0.0,
                        structure_name="mandibular_canal",
                        surface_step_mm=0.25,
                        covariant=True,
                        **exact_kw,
                    )
                with pytest.raises(GeometryError, match="FOV"):
                    _eval_covariant_clearance_with_cache(
                        ev,
                        imp,
                        error_budget_mm=0.0,
                        surface_step_mm=0.25,
                        **exact_kw,
                    )

    # Flush (min y == 0.0) and strictly-inside (min y == +0.002 mm) controls succeed consistently 9/9 poses
    for label, y0, exp_val in (("flush_y_0.0", 2.0, 0.39), ("inside_y_+0.002", 2.002, 0.388)):
        e_loc = np.array([10.0, y0, 5.0], dtype=np.float64)
        for pose_idx, rot, trans in _se3_poses_1000mm():
            aff = np.eye(4, dtype=np.float64)
            aff[:3, :3] = 0.25 * rot
            aff[:3, 3] = trans
            vol = _make_volume(aff)
            mask = np.zeros(vol.data.shape, dtype=bool)
            mask[20, 20, 40] = True
            lm = LabelMap(mask, aff)
            entry = tuple((rot @ e_loc + trans).tolist())
            axis = tuple((rot @ pole_axis).tolist())
            apex = tuple((rot @ (e_loc + 10.0 * pole_axis) + trans).tolist())
            imp = Implant(entry, apex, 4.0)
            ev = BatchClearanceEvaluator(lm, vol, ((0, 0, 0), (101, 101, 101)), structure_name="mandibular_canal")
            r_dir = clearance_to_structure(
                imp,
                lm,
                vol,
                error_budget_mm=0.0,
                structure_name="mandibular_canal",
                surface_step_mm=0.25,
                covariant=True,
                exact_axis_lps=axis,
                exact_length_mm=10.0,
            )
            r_cache = _eval_covariant_clearance_with_cache(
                ev,
                imp,
                error_budget_mm=0.0,
                surface_step_mm=0.25,
                exact_axis_lps=axis,
                exact_length_mm=10.0,
            )
            assert r_dir["value_mm"] == pytest.approx(exp_val, abs=1e-9), (label, pose_idx, r_dir)
            assert r_cache["value_mm"] == pytest.approx(exp_val, abs=1e-9), (label, pose_idx, r_cache)
            assert r_dir["collision"] is False and r_cache["collision"] is False, (label, pose_idx)
