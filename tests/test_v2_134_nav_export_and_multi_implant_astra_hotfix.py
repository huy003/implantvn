"""V2-134 regression suite closing all 7 XA-CORE-GEO4 findings (P1-1..P1-6, P2-1)
in ``ivn/nav_export.py`` and ``ivn/multi_implant.py``.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.catalog import CatalogReview, HandpiecePreset, ReviewedImplant, ReviewedSleeve
from ivn.decision.model import ImplantPlan
from ivn.guide import DrillKitSpec, SleeveSpec
from ivn.multi_implant import (
    EXACT,
    LOWER_BOUND,
    PAIR_SPACING_STATUS_COLLISION,
    PARALLELISM_STATUS_FAIL,
    PARALLELISM_STATUS_PASS_STRAIGHT,
    CommonPathCheck,
    GuidePair,
    ImplantParallelismInput,
    ImplantSite,
    ImplantSolid,
    MultiImplantError,
    PairCheckResult,
    SurfaceDistanceResult,
    check_common_insertion_path,
    check_implant_pairs,
    evaluate_multi_implant_parallelism_and_crestal_spacing,
    implant_surface_distance_mm,
    inter_axis_angle_deg,
)
from ivn.nav_export import (
    XNAV_AXIS_SWAP_B,
    NavExportError,
    NavTolerances,
    axis_angle_deg,
    dumps,
    gpi_dumps,
    implant_matrix,
    loads,
    make_image,
    make_implant,
    make_plan,
    navident_collar_apex,
    navident_research_dict,
    validate_se3,
    verify_nav_fiducial_lever_arm_tre,
    volume_sha256,
    xnav_decode_matrix,
    xnav_export_dict,
    xnav_implant_matrix,
    xnav_roundtrip_report,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SHA64 = "a" * 64
_HP = HandpiecePreset("H", "K", 18.0, 23.0, "synthetic")
_KIT = DrillKitSpec(0.5, (18.0, 25.0), "K", ("I",), _HP)


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


def _closed_box(lo: Sequence[float], hi: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = (float(c) for c in lo)
    x1, y1, z1 = (float(c) for c in hi)
    verts = np.array(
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
    # Outward-oriented closed box (signed volume > 0).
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
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _sample_nav_plan() -> Tuple[Any, Any, Any]:
    img = make_image(volume_sha256=_SHA64, modality="CBCT")
    im = make_implant(
        id="IMP-46",
        fdi=46,
        platform_lps=(1.0, 2.0, 3.0),
        apex_lps=(1.0, 2.0, 13.0),
        diameter_mm=4.0,
    )
    plan = make_plan(img, [im], source="ImplantVN-Synthetic", created_utc="2026-04-12T10:00:00Z")
    return img, im, plan


def _tre_fiducials() -> Tuple[Tuple[float, float, float], ...]:
    return (
        (-25.0, -20.0, 0.0),
        (25.0, -20.0, 5.0),
        (-20.0, 25.0, -5.0),
        (20.0, 25.0, 10.0),
    )


def _make_bridge_review(sites: Sequence[ImplantSite]) -> CatalogReview:
    sleeves = tuple(
        ReviewedSleeve(
            "S",
            (
                s.sleeve.inner_diameter_mm,
                s.sleeve.outer_diameter_mm,
                s.sleeve.height_mm,
                s.sleeve.offset_mm,
            ),
            None
            if s.sleeve.lip is None
            else (s.sleeve.lip.diameter_mm, s.sleeve.lip.height_mm),
        )
        for s in sites
    )
    return CatalogReview(
        "1",
        (),
        (ReviewedImplant("I", 4.0, 4.0, 10.0),) * len(sites),
        sleeves,
        "K",
        _HP,
    )


# ---------------------------------------------------------------------------
# P1-1: xnav_roundtrip_report Navident unit tampering & 180-deg axial roll flip
# ---------------------------------------------------------------------------


def test_p1_1_xnav_roundtrip_rejects_navident_cm_unit_and_non_mm() -> None:
    _, _, plan = _sample_nav_plan()
    xr = xnav_export_dict(plan, image_position=(0.0, 0.0, 0.0))
    nr = navident_research_dict(plan)

    rep = xnav_roundtrip_report(plan, xr, nr, image_position=(0.0, 0.0, 0.0))
    assert rep["passed"] is True

    for bad_unit in ("cm", "in", "MM", "", None, 10, True):
        bad_nr = copy.deepcopy(nr)
        bad_nr["unit"] = bad_unit
        with pytest.raises(NavExportError):
            xnav_roundtrip_report(plan, xr, bad_nr, image_position=(0.0, 0.0, 0.0))


def test_p1_1_xnav_roundtrip_rejects_180_deg_and_small_axial_roll_flips() -> None:
    _, _, plan = _sample_nav_plan()
    xr = xnav_export_dict(plan, image_position=(0.0, 0.0, 0.0))
    nr = navident_research_dict(plan)

    c_orig = np.asarray(xr["implants"][0]["transform"]["data"], dtype=np.float64).reshape(4, 4)

    # Exact XA-CORE-GEO4 counterexample: 180-deg roll around Z axis (anti-rotation hex flip).
    c_flip = c_orig @ np.diag([-1.0, -1.0, 1.0, 1.0])
    xr_flip = copy.deepcopy(xr)
    xr_flip["implants"][0]["transform"]["data"] = c_flip.reshape(-1).tolist()
    with pytest.raises(NavExportError):
        xnav_roundtrip_report(plan, xr_flip, nr, image_position=(0.0, 0.0, 0.0))

    # Small 1.0-deg roll around Z axis must also fail (tol_deg = 1e-6).
    rad = math.radians(1.0)
    rz = np.array(
        [
            [math.cos(rad), -math.sin(rad), 0.0, 0.0],
            [math.sin(rad), math.cos(rad), 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    xr_roll = copy.deepcopy(xr)
    xr_roll["implants"][0]["transform"]["data"] = (c_orig @ rz).reshape(-1).tolist()
    with pytest.raises(NavExportError):
        xnav_roundtrip_report(plan, xr_roll, image_position=(0.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# P1-2: Canonical ivn.phi_f06_guard across TRE QC & neutral/XNav exports
# ---------------------------------------------------------------------------


_P1_2_ADVERSARIAL_PAYLOADS = (
    "(0010,0020)=DEMO",
    "StudyInstanceUID=1.2.3.4",
    "RequestedProcedureID-Q7",
    "AdmissionID-Q7",
    "D.O.B=20000101",
    "1,2,3,4,5,6,7,8,9",
    "HUvalue850",
    "c.o.r.t",
    "b.m.d",
    "PatientID=DEMO",
    "/tmp/DEMO.dcm",
    "H\u20ddU_850",
    "P\u20ddatientName",
    "GVraw_850",
    "HUmean",
)

_P1_2_CLEAN_DENTAL_IDS = (
    "QUAD_1",
    "ID_1",
    "CAD_2",
    "SITE_ID_4",
    "GUIDED2",
    "mand_1",
    "IMP-46",
    "Guide-16",
    "DRILLED3",
)


@pytest.mark.parametrize("payload", _P1_2_ADVERSARIAL_PAYLOADS)
def test_p1_2_tre_qc_blocks_all_adversarial_phi_dicom_f06_zero_echo(payload: str) -> None:
    with pytest.raises(NavExportError) as excinfo:
        verify_nav_fiducial_lever_arm_tre(
            _tre_fiducials(),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 10.0),
            fle_rms_mm=0.3,
            max_allowed_apex_tre_mm=1.5,
            min_principal_radius_mm=5.0,
            implant_id=payload,
        )
    msg = str(excinfo.value)
    assert payload not in msg
    for marker in ("DEMO", "1.2.3.4", "20000101", "850", "Q7", "PatientName", "0010"):
        assert marker not in msg


@pytest.mark.parametrize("clean_id", _P1_2_CLEAN_DENTAL_IDS)
def test_p1_2_tre_qc_accepts_all_clean_dental_ids(clean_id: str) -> None:
    qc = verify_nav_fiducial_lever_arm_tre(
        _tre_fiducials(),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 10.0),
        fle_rms_mm=0.3,
        max_allowed_apex_tre_mm=1.5,
        min_principal_radius_mm=5.0,
        implant_id=clean_id,
    )
    assert qc["status"] == "PASS"
    assert qc["phi_free"] is True
    assert qc["implant_id"] == clean_id


def test_p1_2_neutral_and_xnav_exports_block_phi_dicom_paths_zero_echo() -> None:
    with pytest.raises(NavExportError) as e_mod:
        make_image(volume_sha256=_SHA64, modality="PatientID=DEMO")
    assert "PatientID" not in str(e_mod.value) and "DEMO" not in str(e_mod.value)

    with pytest.raises(NavExportError) as e_id:
        make_implant(
            id="(0010,0020)=DEMO",
            fdi=46,
            platform_lps=(0.0, 0.0, 0.0),
            apex_lps=(0.0, 0.0, 10.0),
            diameter_mm=4.0,
        )
    assert "0010" not in str(e_id.value) and "DEMO" not in str(e_id.value)

    with pytest.raises(NavExportError) as e_mfg:
        make_implant(
            id="IMP-46",
            fdi=46,
            platform_lps=(0.0, 0.0, 0.0),
            apex_lps=(0.0, 0.0, 10.0),
            diameter_mm=4.0,
            manufacturer="StudyInstanceUID=1.2.3.4",
        )
    assert "StudyInstanceUID" not in str(e_mfg.value)

    with pytest.raises(NavExportError) as e_model:
        make_implant(
            id="IMP-46",
            fdi=46,
            platform_lps=(0.0, 0.0, 0.0),
            apex_lps=(0.0, 0.0, 10.0),
            diameter_mm=4.0,
            model="HUvalue850",
        )
    assert "HUvalue850" not in str(e_model.value)

    img, im, plan = _sample_nav_plan()
    with pytest.raises(NavExportError) as e_src:
        make_plan(img, [im], source="/tmp/DEMO.dcm")
    assert "DEMO" not in str(e_src.value) and "/tmp" not in str(e_src.value)

    # Post-construction dataclass tampering must also fail closed in dumps/xnav/navident.
    forged_im = dataclasses.replace(im, id="(0010,0020)=DEMO")
    forged_plan_id = dataclasses.replace(plan, implants=(forged_im,))
    for fn in (
        lambda p: dumps(p),
        lambda p: xnav_export_dict(p, image_position=(0.0, 0.0, 0.0)),
        lambda p: navident_research_dict(p),
    ):
        with pytest.raises(NavExportError) as exc:
            fn(forged_plan_id)
        assert "DEMO" not in str(exc.value) and "0010" not in str(exc.value)

    forged_img = dataclasses.replace(img, modality="PatientID=DEMO")
    with pytest.raises(NavExportError) as exc_img:
        dumps(dataclasses.replace(plan, image=forged_img))
    assert "DEMO" not in str(exc_img.value)

    forged_prov = dict(plan.provenance)
    forged_prov["source"] = "/tmp/DEMO.dcm"
    with pytest.raises(NavExportError) as exc_prov:
        dumps(dataclasses.replace(plan, provenance=forged_prov))
    assert "DEMO" not in str(exc_prov.value)

    # Clean dental IDs survive neutral & XNav/Navident roundtrip.
    clean_im = make_implant(
        id="GUIDED2",
        fdi=46,
        platform_lps=(1.0, 2.0, 3.0),
        apex_lps=(1.0, 2.0, 13.0),
        diameter_mm=4.0,
        manufacturer="QUAD_1",
        model="CAD_2",
    )
    clean_plan = make_plan(img, [clean_im], source="SITE_ID_4", created_utc="2026-04-12T10:00:00Z")
    assert loads(dumps(clean_plan)).implants[0].id == "GUIDED2"
    xr = xnav_export_dict(clean_plan, image_position=(0.0, 0.0, 0.0))
    nr = navident_research_dict(clean_plan)
    assert xnav_roundtrip_report(clean_plan, xr, nr, image_position=(0.0, 0.0, 0.0))["passed"] is True


# ---------------------------------------------------------------------------
# P1-3: NaN/Inf/bool tolerances, reflection rejection, 1e200/1e308 overflow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_tol", (math.nan, math.inf, -math.inf, True, False, -1e-6, 1.0))
def test_p1_3_validate_se3_rejects_invalid_tolerances(bad_tol: Any) -> None:
    scaled = np.diag([2.0, 1.0, 1.0, 1.0])
    with pytest.raises(NavExportError):
        validate_se3(scaled, tol=bad_tol)


def test_p1_3_nav_tolerances_rejects_nan_inf_bool_and_post_init_tamper() -> None:
    for kwargs in (
        {"axis": math.nan},
        {"length_mm": math.inf},
        {"ortho": True},
        {"translation_mm": -1e-6},
        {"axis": 1.0},
    ):
        with pytest.raises(NavExportError):
            NavTolerances(**kwargs)

    img, im, plan = _sample_nav_plan()
    bad_apex_im = dataclasses.replace(im, apex_lps=(1.0, 2.0, -7.0))
    bad_plan = dataclasses.replace(plan, implants=(bad_apex_im,))
    tampered_tol = NavTolerances()
    object.__setattr__(tampered_tol, "axis", math.nan)
    with pytest.raises(NavExportError):
        dumps(bad_plan, tol=tampered_tol)


def test_p1_3_xnav_implant_matrix_rejects_reflection_and_keeps_valid_se3() -> None:
    _, im, _ = _sample_nav_plan()
    im_refl = dataclasses.replace(
        im,
        matrix_4x4=tuple(tuple(float(v) for v in row) for row in np.diag([-1.0, 1.0, 1.0, 1.0])),
    )
    with pytest.raises(NavExportError):
        xnav_implant_matrix(im_refl, image_position=(0.0, 0.0, 0.0))

    # Control: valid orthogonal det=+1 matrix_4x4 matching platform_lps remains accepted.
    m_ok = np.eye(4, dtype=np.float64)
    m_ok[:3, 3] = np.asarray(im.platform_lps, dtype=np.float64)
    im_eye = dataclasses.replace(
        im,
        matrix_4x4=tuple(tuple(float(v) for v in row) for row in m_ok),
    )
    c_mat = xnav_implant_matrix(im_eye, image_position=(0.0, 0.0, 0.0))
    assert c_mat.shape == (4, 4) and np.all(np.isfinite(c_mat))


def test_p1_3_extreme_1e200_1e308_overflow_safety() -> None:
    mat = implant_matrix((0.0, 0.0, 0.0), (0.0, 0.0, 1e200))
    validate_se3(mat)
    assert np.allclose(mat[:3, 2], [0.0, 0.0, 1.0], atol=1e-12)

    ang = axis_angle_deg((1e200, 0.0, 0.0), (1.0, 2.0, 0.0))
    assert ang == pytest.approx(math.degrees(math.atan2(2.0, 1.0)), abs=1e-12)

    # xnav_decode_matrix & navident_collar_apex must reject 1e308 overflow to Inf.
    m_bsp = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 1e308],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    b_swap = np.asarray(XNAV_AXIS_SWAP_B, dtype=np.float64)
    c_huge = (m_bsp @ b_swap).reshape(-1).tolist()
    with pytest.raises(NavExportError):
        xnav_decode_matrix(c_huge, image_position=(0.0, 0.0, 0.0), length_mm=1e308)
    with pytest.raises(NavExportError):
        navident_collar_apex(m_bsp, 1e308)


# ---------------------------------------------------------------------------
# P1-4: Buried implant inside closed tooth box + unrelated open triangle
# ---------------------------------------------------------------------------


def test_p1_4_buried_implant_caught_despite_unrelated_open_triangle() -> None:
    slv = SleeveSpec(3.0, 6.0, 4.0, 3.0, None)
    s45 = ImplantSite(45, ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref="I"), slv, 8.0)
    s46 = ImplantSite(46, ImplantPlan("standard", 4.0, 10.0, (12.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref="I"), slv, 8.0)
    review = _make_bridge_review([s45, s46])

    v_box, f_box = _closed_box((-5.0, -5.0, -2.0), (5.0, 5.0, 12.0))
    v_open = np.array([[30.0, 0.0, 0.0], [31.0, 0.0, 0.0], [30.0, 1.0, 0.0]], dtype=np.float64)
    f_open = np.array([[8, 9, 10]], dtype=np.int64)
    v_mix = np.vstack([v_box, v_open])
    f_mix = np.vstack([f_box, f_open])

    res = check_common_insertion_path(
        [s45, s46],
        insertion_pose_lps=np.eye(4),
        catalog_review=review,
        kit=_KIT,
        min_surface_distance_mm=2.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.2,
        adjacent_meshes=[(v_mix, f_mix)],
        min_adjacent_clearance_mm=1.0,
    )
    assert res.compatible is False
    assert "R45:adjacent_collision" in res.violations
    assert res.adjacent_clearances_mm == (0.0,)
    assert res.site_adjacent_clearances_mm[0] == 0.0

    # Inverted closed box + unrelated open triangle must fail closed (negative component volume).
    f_inv_mix = np.vstack([f_box[:, [0, 2, 1]], f_open])
    with pytest.raises(MultiImplantError):
        check_common_insertion_path(
            [s45, s46],
            insertion_pose_lps=np.eye(4),
            catalog_review=review,
            kit=_KIT,
            min_surface_distance_mm=2.0,
            max_axis_angle_deg=15.0,
            min_sleeve_gap_mm=0.2,
            adjacent_meshes=[(v_mix, f_inv_mix)],
            min_adjacent_clearance_mm=1.0,
        )

    # Control: closed box clearly outside both implants + unrelated open triangle stays compatible.
    v_far, f_far = _closed_box((20.0, -5.0, -2.0), (25.0, 5.0, 12.0))
    res_ok = check_common_insertion_path(
        [s45, s46],
        insertion_pose_lps=np.eye(4),
        catalog_review=review,
        kit=_KIT,
        min_surface_distance_mm=2.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.2,
        adjacent_meshes=[(np.vstack([v_far, v_open]), np.vstack([f_far, f_open]))],
        min_adjacent_clearance_mm=1.0,
    )
    assert res_ok.compatible is True
    assert res_ok.adjacent_clearances_mm[0] == pytest.approx(math.hypot(5.0, 1.0), abs=1e-6)


# ---------------------------------------------------------------------------
# P1-5: Cross-site implant-vs-sleeve collision & clearance
# ---------------------------------------------------------------------------


def test_p1_5_cross_site_implant_vs_sleeve_collision_and_clearance_caught() -> None:
    # Exact XA-CORE-GEO4 repro: Site 45 (0,0,0)->(0,0,10) D=4, Site 46 (3,0,12)->(3,0,22) D=4,
    # sleeve OD=6, height=4, offset=4 => Sleeve 46 occupies z in [4, 8] around x=3,
    # overlapping Implant 45 (radius 2 + radius 3 - dx 3 = 2.0 mm, actual ~1.90-2.0 mm).
    slv = SleeveSpec(3.0, 6.0, 4.0, 4.0, None)
    s45 = ImplantSite(45, ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref="I"), slv, 8.0)
    s46 = ImplantSite(46, ImplantPlan("standard", 4.0, 10.0, (3.0, 0.0, 12.0), (0.0, 0.0, 1.0), "none", catalog_ref="I"), slv, 8.0)
    review = _make_bridge_review([s45, s46])

    res = check_common_insertion_path(
        [s45, s46],
        insertion_pose_lps=np.eye(4),
        catalog_review=review,
        kit=_KIT,
        min_surface_distance_mm=1.5,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.5,
    )
    assert res.compatible is False
    assert "R45/R46:implant_sleeve_collision" in res.violations
    assert res.pairs[0].implant.passed is True
    assert res.pairs[0].sleeve.overlap is False
    assert res.pairs[0].implant_sleeve is not None
    assert res.pairs[0].implant_sleeve.overlap is True
    assert res.pairs[0].implant_sleeve.penetration_depth_mm is not None
    assert res.pairs[0].implant_sleeve.penetration_depth_mm > 1.5
    assert res.min_clearance_mm == 0.0

    # Non-overlapping cross-site implant-sleeve clearance below min_sleeve_gap_mm (dx=5.4 => gap=0.4 < 1.0).
    s46_near = ImplantSite(
        46, ImplantPlan("standard", 4.0, 10.0, (5.4, 0.0, 12.0), (0.0, 0.0, 1.0), "none", catalog_ref="I"), slv, 8.0
    )
    res_near = check_common_insertion_path(
        [s45, s46_near],
        insertion_pose_lps=np.eye(4),
        catalog_review=_make_bridge_review([s45, s46_near]),
        kit=_KIT,
        min_surface_distance_mm=1.5,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=1.0,
    )
    assert res_near.compatible is False
    assert "R45/R46:implant_sleeve_clearance" in res_near.violations
    assert res_near.pairs[0].implant_sleeve is not None
    assert res_near.pairs[0].implant_sleeve.distance_mm == pytest.approx(0.4, abs=1e-6)


# ---------------------------------------------------------------------------
# P1-6: SE(3) 1000 mm exact-boundary invariance, strict bool, skew GJK
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("delta", "exact_gap"),
    (
        ((3.6, 4.8, 0.0), 2.0),
        ((3.0, 4.0, 0.0), 1.0),
        ((6.0, 8.0, 0.0), 6.0),
    ),
)
def test_p1_6_se3_1000mm_exact_boundary_invariance(delta: Tuple[float, float, float], exact_gap: float) -> None:
    rot = Rotation.from_euler("xyz", [23.0, -37.0, 51.0], degrees=True).as_matrix()
    shifts = (
        (np.eye(3), np.zeros(3)),
        (np.eye(3), np.array([1000.0, 1000.0, 1000.0])),
        (rot, np.array([1000.0, -1000.0, 1000.0])),
    )
    for rmat, trans in shifts:
        p0 = trans
        p1 = trans + rmat @ np.asarray(delta, dtype=np.float64)
        u = rmat @ np.array([0.0, 0.0, 1.0])

        sa = ImplantSolid("IMP-45", p0, u, 10.0, 4.0, 4.0)
        sb = ImplantSolid("IMP-46", p1, u, 10.0, 4.0, 4.0)
        pair_res = check_implant_pairs([sa, sb], min_surface_distance_mm=exact_gap, max_axis_angle_deg=15.0)[0]
        assert pair_res.passed is True
        assert pair_res.violations == ()

        par_rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
            [
                ImplantParallelismInput("IMP-45", p0, u, 4.0),
                ImplantParallelismInput("IMP-46", p1, u, 4.0),
            ],
            max_straight_half_angle_deg=8.0,
            max_angled_half_angle_deg=17.0,
            min_inter_implant_edge_mm=exact_gap,
        )
        assert par_rep.status == PARALLELISM_STATUS_PASS_STRAIGHT
        assert par_rep.pairs[0].passed is True

        # Strictly below threshold by 1e-4 mm MUST still fail at both origin and 1000 mm.
        p1_short = trans + rmat @ (np.asarray(delta, dtype=np.float64) * ((4.0 + exact_gap - 1e-4) / (4.0 + exact_gap)))
        sb_short = ImplantSolid("IMP-46", p1_short, u, 10.0, 4.0, 4.0)
        assert (
            check_implant_pairs([sa, sb_short], min_surface_distance_mm=exact_gap, max_axis_angle_deg=15.0)[0].passed
            is False
        )


def test_p1_6_undirected_axes_strict_bool() -> None:
    sa = ImplantSolid("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0, 4.0)
    sb = ImplantSolid("IMP-46", (10.0, 0.0, 0.0), (0.0, 0.0, -1.0), 10.0, 4.0, 4.0)

    # Antiparallel pair fails with undirected_axes=False.
    res = check_implant_pairs([sa, sb], min_surface_distance_mm=1.0, max_axis_angle_deg=20.0, undirected_axes=False)[0]
    assert res.passed is False and res.axis_angle_deg == pytest.approx(180.0, abs=1e-9)

    for bad_flag in ("false", "true", "", 1, 0, None, np.bool_(False)):
        with pytest.raises(MultiImplantError):
            check_implant_pairs(
                [sa, sb], min_surface_distance_mm=1.0, max_axis_angle_deg=20.0, undirected_axes=bad_flag  # type: ignore[arg-type]
            )
        with pytest.raises(MultiImplantError):
            inter_axis_angle_deg(sa, sb, undirected=bad_flag)  # type: ignore[arg-type]


@pytest.mark.parametrize("y_off", (-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0))
def test_p1_6_skew_gjk_never_overestimates_sub_tol_gap(y_off: float) -> None:
    sa = ImplantSolid("A", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0, 4.0)

    # Gap = 2.0 - 1e-11 must NEVER false-pass min_surface_distance_mm=2.0.
    gap_below_2 = 2.0 - 1e-11
    sb_sub2 = ImplantSolid("B", (4.0 + gap_below_2, y_off, 0.0), (0.0, 3.0, 4.0), 10.0, 4.0, 4.0)
    sd_sub2 = implant_surface_distance_mm(sa, sb_sub2)
    assert sd_sub2.distance_mm <= gap_below_2 + 1e-15
    pair_sub2 = check_implant_pairs([sa, sb_sub2], min_surface_distance_mm=2.0, max_axis_angle_deg=60.0)[0]
    assert pair_sub2.passed is False
    assert "too_close" in pair_sub2.violations

    # Gap = 1e-6 - 1e-11 (inside CONTACT_TOL_MM = 1e-6) must report overlap=True.
    gap_contact = 1e-6 - 1e-11
    sb_contact = ImplantSolid("B", (4.0 + gap_contact, y_off, 0.0), (0.0, 3.0, 4.0), 10.0, 4.0, 4.0)
    sd_contact = implant_surface_distance_mm(sa, sb_contact)
    assert sd_contact.overlap is True
    assert sd_contact.distance_mm == 0.0
    pair_contact = check_implant_pairs([sa, sb_contact], min_surface_distance_mm=0.0, max_axis_angle_deg=60.0)[0]
    assert pair_contact.passed is False and "overlap" in pair_contact.violations

    # Control: gap clearly above 2.0 passes cleanly with certified exact/lower-bound distance.
    sb_ok = ImplantSolid("B", (4.0 + 2.0 + 1e-4, y_off, 0.0), (0.0, 3.0, 4.0), 10.0, 4.0, 4.0)
    pair_ok = check_implant_pairs([sa, sb_ok], min_surface_distance_mm=2.0, max_axis_angle_deg=60.0)[0]
    assert pair_ok.passed is True
    assert pair_ok.surface_distance_mm == pytest.approx(2.0 + 1e-4, abs=1e-9)
    assert pair_ok.exactness in (EXACT, LOWER_BOUND)


# ---------------------------------------------------------------------------
# P2-1: PairCheckResult / GuidePair / CommonPathCheck invariants + 3D apex collision
# ---------------------------------------------------------------------------


def test_p2_1_pair_and_common_path_dataclass_forgeries_blocked() -> None:
    sa = ImplantSolid("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0, 4.0)
    sb = ImplantSolid("IMP-46", (2.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0, 4.0)
    pair_fail = check_implant_pairs([sa, sb], min_surface_distance_mm=2.0, max_axis_angle_deg=15.0)[0]
    assert pair_fail.overlap is True and pair_fail.passed is False

    with pytest.raises(MultiImplantError):
        dataclasses.replace(pair_fail, passed=True)
    with pytest.raises(MultiImplantError):
        dataclasses.replace(pair_fail, violations=(), passed=True)
    with pytest.raises(MultiImplantError):
        PairCheckResult("A", "B", 0.0, True, 2.0, 0.0, (), True)

    slv = SleeveSpec(3.0, 6.0, 4.0, 3.0, None)
    s45 = ImplantSite(45, ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref="I"), slv, 8.0)
    s46 = ImplantSite(46, ImplantPlan("standard", 4.0, 10.0, (2.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref="I"), slv, 8.0)
    path_fail = check_common_insertion_path(
        [s45, s46],
        insertion_pose_lps=np.eye(4),
        catalog_review=_make_bridge_review([s45, s46]),
        kit=_KIT,
        min_surface_distance_mm=2.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.2,
    )
    assert path_fail.compatible is False

    with pytest.raises(MultiImplantError):
        dataclasses.replace(path_fail, violations=())
    with pytest.raises(MultiImplantError):
        dataclasses.replace(path_fail.pairs[0], violations=())


def test_p2_1_parallelism_detects_3d_converging_apex_and_staggered_shaft_collisions() -> None:
    # Exact XA-CORE-GEO4 repro: platforms separated by 7.0 mm (edge clearance 3.0 mm > 0),
    # while converging axes (15 deg each -> 30 deg pairwise) cause apices to overlap (~0.91 mm).
    th = math.radians(15.0)
    sa = ImplantSolid("IMP-45", (0.0, 0.0, 0.0), (math.sin(th), 0.0, math.cos(th)), 12.0, 4.0, 4.0)
    sb = ImplantSolid("IMP-46", (7.0, 0.0, 0.0), (-math.sin(th), 0.0, math.cos(th)), 12.0, 4.0, 4.0)
    assert implant_surface_distance_mm(sa, sb).overlap is True

    rep_solid = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput.from_solid(sa, site_fdi=45),
            ImplantParallelismInput.from_solid(sb, site_fdi=46),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=1.5,
    )
    assert rep_solid.status == PARALLELISM_STATUS_FAIL
    assert rep_solid.has_collision is True
    assert rep_solid.spacing_status == PAIR_SPACING_STATUS_COLLISION
    assert rep_solid.pairs[0].collision is True
    assert "COLLISION[IMP-45,IMP-46]" in rep_solid.failure_reasons

    # Same check via ImplantParallelismInput.from_plan.
    pa = ImplantPlan("standard", 4.0, 12.0, (0.0, 0.0, 0.0), (math.sin(th), 0.0, math.cos(th)), "none", catalog_ref="I")
    pb = ImplantPlan("standard", 4.0, 12.0, (7.0, 0.0, 0.0), (-math.sin(th), 0.0, math.cos(th)), "none", catalog_ref="I")
    rep_plan = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput.from_plan(pa, "IMP-45", site_fdi=45),
            ImplantParallelismInput.from_plan(pb, "IMP-46", site_fdi=46),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=1.5,
    )
    assert rep_plan.status == PARALLELISM_STATUS_FAIL
    assert rep_plan.has_collision is True

    # Staggered parallel overlapping shafts (coronal platforms separated vertically by 5 mm => edge=2.10 mm > 0,
    # while parallel cylindrical shafts overlap radially by 0.50 mm).
    sc = ImplantSolid("IMP-35", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 12.0, 4.0, 4.0)
    sd = ImplantSolid("IMP-36", (3.5, 0.0, 5.0), (0.0, 0.0, 1.0), 10.0, 4.0, 4.0)
    rep_stagger = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [ImplantParallelismInput.from_solid(sc), ImplantParallelismInput.from_solid(sd)],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=1.5,
    )
    assert rep_stagger.status == PARALLELISM_STATUS_FAIL
    assert rep_stagger.has_collision is True
    assert rep_stagger.spacing_status == PAIR_SPACING_STATUS_COLLISION

    # Control: clean non-overlapping from_solid pair still passes cleanly.
    se = ImplantSolid("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0, 4.0)
    sf = ImplantSolid("IMP-46", (8.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0, 4.0)
    rep_ok = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [ImplantParallelismInput.from_solid(se), ImplantParallelismInput.from_solid(sf)],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=1.5,
    )
    assert rep_ok.status == PARALLELISM_STATUS_PASS_STRAIGHT
    assert rep_ok.has_collision is False


# ---------------------------------------------------------------------------
# Real-case smoke on anonymized BlueSky demo bundles (real_lower / real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("case_key", "fdis", "axis_z"), (("real_lower", (45, 46), -1.0), ("real_upper", (15, 16), 1.0)))
def test_real_demo_bundle_nav_export_and_multi_implant_smoke(
    case_key: str, fdis: Tuple[int, int], axis_z: float
) -> None:
    bundles = _find_demo_bundles_dir()
    if bundles is None:
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    seg = np.load(bundles / case_key / "seg.npz")
    vol_keys = [k for k in seg.files if np.asarray(seg[k]).ndim == 3]
    assert vol_keys, f"No 3D array in {case_key}/seg.npz: {seg.files}"
    arr = np.asarray(seg[vol_keys[0]], dtype=np.uint8)
    vhash = volume_sha256(arr)
    img = make_image(volume_sha256=vhash, modality="CBCT")

    im1 = make_implant(
        id=f"QUAD_{fdis[0]}",
        fdi=fdis[0],
        platform_lps=(10.0, 5.0, 0.0),
        apex_lps=(10.0, 5.0, 10.0 * axis_z),
        diameter_mm=4.0,
    )
    im2 = make_implant(
        id=f"QUAD_{fdis[1]}",
        fdi=fdis[1],
        platform_lps=(18.0, 5.0, 0.0),
        apex_lps=(18.0, 5.0, 10.0 * axis_z),
        diameter_mm=4.0,
    )
    plan = make_plan(img, [im1, im2], source=case_key, created_utc="2026-04-12T10:00:00Z")
    assert loads(dumps(plan)).implants[0].id == im1.id

    xr = xnav_export_dict(plan, image_position=(0.0, 0.0, 0.0))
    nr = navident_research_dict(plan)
    assert xnav_roundtrip_report(plan, xr, nr, image_position=(0.0, 0.0, 0.0))["passed"] is True

    s1 = ImplantSolid(im1.id, im1.platform_lps, im1.axis_lps, im1.length_mm, im1.diameter_mm, im1.diameter_mm)
    s2 = ImplantSolid(im2.id, im2.platform_lps, im2.axis_lps, im2.length_mm, im2.diameter_mm, im2.diameter_mm)
    pair = check_implant_pairs([s1, s2], min_surface_distance_mm=2.0, max_axis_angle_deg=15.0)[0]
    assert pair.passed is True and pair.surface_distance_mm == pytest.approx(4.0, abs=1e-9)

    par = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [ImplantParallelismInput.from_solid(s1, site_fdi=fdis[0]), ImplantParallelismInput.from_solid(s2, site_fdi=fdis[1])],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=1.5,
    )
    assert par.status == PARALLELISM_STATUS_PASS_STRAIGHT and par.has_collision is False


# ---------------------------------------------------------------------------
# V2-134 R2 regressions closing AUDIT-V2134 (P1-1, P1-2, P2-1, P2-2, P2-3, P3-1)
# ---------------------------------------------------------------------------


def test_r2_p1_1_provenance_generator_extra_keys_drill_sleeve_and_gpi_blocked() -> None:
    img = make_image(volume_sha256=_SHA64, modality="CBCT")
    im = make_implant(
        id="IMP-46",
        fdi=46,
        platform_lps=(10.0, 20.0, 30.0),
        apex_lps=(10.0, 20.0, 20.0),
        diameter_mm=4.0,
        drill={"diameter_mm": 3.5},
        sleeve={"inner_diameter_mm": 4.2, "outer_diameter_mm": 5.2, "height_mm": 5.0},
    )
    plan = make_plan(img, [im], source="SITE_LOWER_46")
    ip = (100.0, -50.0, 25.0)

    # 1. Post-construction provenance['generator'] mutation blocked across dumps/loads/xnav/navident.
    pl_gen = copy.deepcopy(plan)
    pl_gen.provenance["generator"] = "PatientID=DEMO"
    for fn in (
        lambda p: dumps(p),
        lambda p: xnav_export_dict(p, image_position=ip),
        lambda p: navident_research_dict(p),
    ):
        with pytest.raises(NavExportError) as exc:
            fn(pl_gen)
        assert "PatientID" not in str(exc.value) and "DEMO" not in str(exc.value)
    tampered_json = dumps(plan).replace('"ivn.nav_export"', '"PatientID=DEMO"')
    with pytest.raises(NavExportError) as exc_ld:
        loads(tampered_json)
    assert "PatientID" not in str(exc_ld.value) and "DEMO" not in str(exc_ld.value)

    # 2. Post-construction extra provenance key blocked across dumps/xnav/navident.
    pl_extra = copy.deepcopy(plan)
    pl_extra.provenance["patient_name"] = "Nguyen Van A"
    for fn in (
        lambda p: dumps(p),
        lambda p: xnav_export_dict(p, image_position=ip),
        lambda p: navident_research_dict(p),
    ):
        with pytest.raises(NavExportError):
            fn(pl_extra)

    # 3. Post-construction drill/sleeve dict mutation (extra PHI key or NaN) blocked everywhere.
    pl_drill_phi = copy.deepcopy(plan)
    pl_drill_phi.implants[0].drill["PatientID"] = "DEMO"  # type: ignore[index]
    pl_drill_nan = copy.deepcopy(plan)
    pl_drill_nan.implants[0].drill["diameter_mm"] = float("nan")  # type: ignore[index]
    pl_slv_extra = copy.deepcopy(plan)
    pl_slv_extra.implants[0].sleeve["PatientName"] = "X"  # type: ignore[index]
    for bad_pl in (pl_drill_phi, pl_drill_nan, pl_slv_extra):
        for fn in (
            lambda p: dumps(p),
            lambda p: xnav_export_dict(p, image_position=ip),
            lambda p: navident_research_dict(p),
        ):
            with pytest.raises(NavExportError):
                fn(bad_pl)

    # 4. GPI marker_ids PHI/DICOM/F06 blocked with 0 echo.
    bad_ids = ["PatientID=DEMO", "(0010,0010)", "650 HU"]
    gpi_frame = {
        "source": "CBCT_LPS",
        "target": "GPI_MARKER",
        "unit": "mm",
        "matrix_4x4": np.eye(4).tolist(),
        "marker_ids": bad_ids,
    }
    gpi_markers = [
        {"id": bad_ids[0], "lps_mm": [0.0, 0.0, 0.0], "gpi_mm": [0.0, 0.0, 0.0]},
        {"id": bad_ids[1], "lps_mm": [10.0, 0.0, 0.0], "gpi_mm": [10.0, 0.0, 0.0]},
        {"id": bad_ids[2], "lps_mm": [0.0, 10.0, 0.0], "gpi_mm": [0.0, 10.0, 0.0]},
    ]
    with pytest.raises(NavExportError) as exc_gpi:
        gpi_dumps(plan, frame=gpi_frame, markers=gpi_markers)
    for tok in ("PatientID", "DEMO", "0010", "650"):
        assert tok not in str(exc_gpi.value)


_R2_P1_2_ASCII_BYPASSES = (
    "00100010",
    "00100020",
    "0010,0010",
    "(0020,000D)",
    "(0020,000E)",
    "(0040,1001)",
    "H=U",
    "H+U",
    "H*U",
    "G=V",
    "gia_tri_xam",
    "C:\\Users\\pt\\scan.dcm",
    "D:/scan.dcm",
    "C:secret.dcm",
    "C:",
)

_R2_P1_2_UNICODE_BYPASSES = (
    "H\u22c5U",
    "H\u00b7U",
    "\u029c\u1d1c",
    "gi\u00e1 tr\u1ecb x\u00e1m",
    "\u0111\u1eadm \u0111\u1ed9 x\u01b0\u01a1ng",
)


@pytest.mark.parametrize("payload", _R2_P1_2_ASCII_BYPASSES)
def test_r2_p1_2_ascii_dicom_f06_and_drive_bypasses_blocked_zero_echo(payload: str) -> None:
    with pytest.raises(NavExportError) as exc_tre:
        verify_nav_fiducial_lever_arm_tre(
            _tre_fiducials(),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 10.0),
            fle_rms_mm=0.3,
            max_allowed_apex_tre_mm=1.5,
            min_principal_radius_mm=5.0,
            implant_id=payload,
        )
    assert payload not in str(exc_tre.value)
    img, im, _ = _sample_nav_plan()
    with pytest.raises(NavExportError) as exc_src:
        make_plan(img, [im], source=payload)
    assert payload not in str(exc_src.value)


@pytest.mark.parametrize("payload", _R2_P1_2_UNICODE_BYPASSES)
def test_r2_p1_2_unicode_f06_and_vn_gray_bypasses_blocked_zero_echo(payload: str) -> None:
    img, im, _ = _sample_nav_plan()
    with pytest.raises(NavExportError) as exc_src:
        make_plan(img, [im], source=payload)
    assert payload not in str(exc_src.value)


@pytest.mark.parametrize(
    "clean_label",
    (
        "H\u00e0m d\u01b0\u1edbi: r\u0103ng 46",
        "Site A: tooth 46",
        "H\u00e0m tr\u00ean r\u0103ng 16",
        "V\u00f9ng c\u1eafm gh\u00e9p 46",
        "K\u1ebf ho\u1ea1ch 46",
    ),
)
def test_r2_p1_2_clean_vietnamese_and_colon_labels_pass_roundtrip(clean_label: str) -> None:
    img, im, _ = _sample_nav_plan()
    pl = make_plan(img, [im], source=clean_label, created_utc="2026-04-12T10:00:00Z")
    assert loads(dumps(pl)).provenance["source"] == clean_label


def test_r2_p2_1_xnav_implant_matrix_rejects_contradictory_z_and_translation() -> None:
    img, im, plan = _sample_nav_plan()

    # Contradictory diag(-1, 1, -1, 1) (mismatched translation & inverted Z) rejected in xnav_implant_matrix & export.
    im_flipz = dataclasses.replace(
        im,
        matrix_4x4=tuple(tuple(float(v) for v in r) for r in np.diag([-1.0, 1.0, -1.0, 1.0])),
    )
    with pytest.raises(NavExportError):
        xnav_implant_matrix(im_flipz, image_position=(0.0, 0.0, 0.0))
    with pytest.raises(NavExportError):
        xnav_export_dict(dataclasses.replace(plan, implants=(im_flipz,)), image_position=(0.0, 0.0, 0.0))

    # Tilted 45-deg around Y at matching platform: valid SE(3) & y_col perp axis, yet Z-col contradicts axis_lps.
    th = math.radians(45.0)
    m_tilt = np.array(
        [
            [math.cos(th), 0.0, math.sin(th), im.platform_lps[0]],
            [0.0, 1.0, 0.0, im.platform_lps[1]],
            [-math.sin(th), 0.0, math.cos(th), im.platform_lps[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    im_tilt = dataclasses.replace(im, matrix_4x4=tuple(tuple(float(v) for v in r) for r in m_tilt))
    with pytest.raises(NavExportError):
        xnav_implant_matrix(im_tilt, image_position=(0.0, 0.0, 0.0))

    # Even at origin platform=(0,0,0), plan export rejects Z == -axis_lps.
    im_orig = make_implant(id="IMP-46", fdi=46, platform_lps=(0.0, 0.0, 0.0), apex_lps=(0.0, 0.0, 10.0), diameter_mm=4.0)
    im_orig_flip = dataclasses.replace(
        im_orig,
        matrix_4x4=tuple(tuple(float(v) for v in r) for r in np.diag([-1.0, 1.0, -1.0, 1.0])),
    )
    with pytest.raises(NavExportError):
        xnav_export_dict(dataclasses.replace(plan, implants=(im_orig_flip,)), image_position=(0.0, 0.0, 0.0))


def test_r2_p2_2_adjacent_clearance_exact_boundary_se3_1000mm_invariant() -> None:
    from ivn import frames

    slv = SleeveSpec(3.0, 6.0, 4.0, 3.0, None)
    s1 = ImplantSite(45, ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref="I"), slv, 20.0)
    s2 = ImplantSite(46, ImplantPlan("standard", 4.0, 10.0, (25.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref="I"), slv, 20.0)
    rev = _make_bridge_review([s1, s2])
    v_box, f_box = _closed_box((4.0, -5.0, -2.0), (10.0, 5.0, 12.0))  # exact gap to s1 (r=2) is 2.0 mm

    ref = check_common_insertion_path(
        [s1, s2],
        insertion_pose_lps=np.eye(4),
        catalog_review=rev,
        kit=_KIT,
        min_surface_distance_mm=1.0,
        max_axis_angle_deg=20.0,
        min_sleeve_gap_mm=0.5,
        adjacent_meshes=[(v_box, f_box)],
        min_adjacent_clearance_mm=2.0,
    )
    assert ref.compatible is True

    rng = np.random.default_rng(134)
    for _ in range(16):
        p = np.eye(4, dtype=np.float64)
        p[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        p[:3, 3] = rng.choice([-1000.0, 1000.0], size=3)
        u_r = tuple(float(x) for x in (p[:3, :3] @ np.array([0.0, 0.0, 1.0])))
        s1_r = ImplantSite(
            45, ImplantPlan("standard", 4.0, 10.0, tuple(float(x) for x in frames.apply(p, [(0.0, 0.0, 0.0)])[0]), u_r, "none", catalog_ref="I"), slv, 20.0
        )
        s2_r = ImplantSite(
            46, ImplantPlan("standard", 4.0, 10.0, tuple(float(x) for x in frames.apply(p, [(25.0, 0.0, 0.0)])[0]), u_r, "none", catalog_ref="I"), slv, 20.0
        )
        res_r = check_common_insertion_path(
            [s1_r, s2_r],
            insertion_pose_lps=p,
            catalog_review=rev,
            kit=_KIT,
            min_surface_distance_mm=1.0,
            max_axis_angle_deg=20.0,
            min_sleeve_gap_mm=0.5,
            adjacent_meshes=[(frames.apply(p, v_box), f_box)],
            min_adjacent_clearance_mm=2.0,
        )
        assert res_r.compatible is True, res_r.violations

    # Strictly below threshold (1.9999 mm) must still fail.
    v_close, f_close = _closed_box((3.9999, -5.0, -2.0), (10.0, 5.0, 12.0))
    res_fail = check_common_insertion_path(
        [s1, s2],
        insertion_pose_lps=np.eye(4),
        catalog_review=rev,
        kit=_KIT,
        min_surface_distance_mm=1.0,
        max_axis_angle_deg=20.0,
        min_sleeve_gap_mm=0.5,
        adjacent_meshes=[(v_close, f_close)],
        min_adjacent_clearance_mm=2.0,
    )
    assert res_fail.compatible is False and "R45:adjacent_clearance" in res_fail.violations


def test_r2_p2_3_surface_distance_result_and_common_path_lengths_validated() -> None:
    # SurfaceDistanceResult rejects NaN, negative, inconsistent (0.0, False), (1.0, True), non-None pen on non-overlap.
    for kwargs in (
        dict(distance_mm=math.nan, overlap=False, penetration_depth_mm=None, penetration_note=""),
        dict(distance_mm=-5.0, overlap=False, penetration_depth_mm=None, penetration_note=""),
        dict(distance_mm=0.0, overlap=False, penetration_depth_mm=None, penetration_note=""),
        dict(distance_mm=1.0, overlap=True, penetration_depth_mm=0.5, penetration_note=""),
        dict(distance_mm=1.0, overlap=False, penetration_depth_mm=0.2, penetration_note=""),
        dict(distance_mm=1.0, overlap=False, penetration_depth_mm=None, penetration_note="", exactness="bogus"),
    ):
        with pytest.raises(MultiImplantError):
            SurfaceDistanceResult(**kwargs)  # type: ignore[arg-type]

    # Bypassing __post_init__ via object.__new__ still caught inside GuidePair.__post_init__.
    clean_pair = check_implant_pairs(
        [ImplantSolid.cylinder("45", (0, 0, 0), (0, 0, 1), 10.0, 4.0), ImplantSolid.cylinder("46", (10, 0, 0), (0, 0, 1), 10.0, 4.0)],
        min_surface_distance_mm=2.0,
        max_axis_angle_deg=20.0,
    )[0]
    forged_sd = object.__new__(SurfaceDistanceResult)
    object.__setattr__(forged_sd, "distance_mm", math.nan)
    object.__setattr__(forged_sd, "overlap", False)
    object.__setattr__(forged_sd, "penetration_depth_mm", None)
    object.__setattr__(forged_sd, "penetration_note", "")
    object.__setattr__(forged_sd, "exactness", EXACT)
    object.__setattr__(forged_sd, "exactness_note", "")
    with pytest.raises(MultiImplantError):
        GuidePair(clean_pair, 10.0, 10.0, forged_sd, ())
    ok_sd = SurfaceDistanceResult(4.0, False, None, "ok")
    with pytest.raises(MultiImplantError):
        GuidePair(clean_pair, 10.0, 10.0, ok_sd, (), implant_sleeve=forged_sd)

    # CommonPathCheck rejects mismatched deviations_deg length and empty drill_depths.
    gp_ok = GuidePair(clean_pair, 10.0, 10.0, ok_sd, (), implant_sleeve=ok_sd)
    with pytest.raises(MultiImplantError):
        CommonPathCheck("lower", (0.0, 0.0, 1.0), (0.0,), (), (gp_ok,), ())
    with pytest.raises(MultiImplantError):
        CommonPathCheck("lower", (0.0, 0.0, 1.0), (0.0, 0.0), (), (gp_ok,), ())


def test_r2_p3_1_roundtrip_nan_worst_metric_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    import ivn.nav_export as ne_mod

    _, _, plan = _sample_nav_plan()
    xr = xnav_export_dict(plan, image_position=(0.0, 0.0, 0.0))
    nr = navident_research_dict(plan)
    monkeypatch.setattr(ne_mod, "axis_angle_deg", lambda a, b: float("nan"))
    with pytest.raises(NavExportError):
        xnav_roundtrip_report(plan, xr, nr, image_position=(0.0, 0.0, 0.0))
