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
)
from ivn.decision import Constraint, DecisionConfig, ImplantPlan, Objective, decide  # noqa: E402
from ivn.decision.adapter import AdapterMeasurementConfig, build_candidate  # noqa: E402
import ivn.frames as fr  # noqa: E402
from ivn.frames import FrameError  # noqa: E402
from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn.geom.grid import GeometryError, LabelMap  # noqa: E402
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
    CanalSafetyConfig,
    PairSafetyConfig,
    SafetyLinkConfig,
    SafetyLinkError,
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
                        "role": "cortical",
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
        with patch.object(Path, "is_file", return_value=True), patch.object(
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
