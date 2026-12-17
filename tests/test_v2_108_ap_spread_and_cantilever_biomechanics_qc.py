"""Wave 15 Work Package V2-108 tests:
Full-Arch All-on-X A-P Spread, Cantilever Ratio & Prosthetic Support Polygon QC (`BSP-M5 / BSP-M7`).
"""
from __future__ import annotations

import collections
import copy
import itertools
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG_DIR = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(SLICER_PKG_DIR))

from ivn.ap_spread_qc import (  # noqa: E402
    ApSpreadQCError,
    ApSpreadThresholds,
    ArchImplantSite,
    FAILURE_REASONS_ENUM,
    FullArchApSpreadQC,
    evaluate_full_arch_ap_spread_qc,
)
from ivn.case_store import _CASE_ID_MATCH_TAGS, _FORBIDDEN_IDENTIFIER_TAGS  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic.ap_spread_step import (  # noqa: E402
    ApSpreadStepError,
    full_arch_ap_spread_diagnostics,
)


# ---------------------------------------------------------------------------
# Helpers & synthetic phantoms
# ---------------------------------------------------------------------------


class _EvilInt(int):
    pass


class _EvilFloat(float):
    pass


class _EvilStr(str):
    def __new__(cls, clean: str, secret: str) -> "_EvilStr":
        obj = super().__new__(cls, clean)
        obj._secret = secret
        return obj

    def __str__(self) -> str:
        return self._secret


def _default_thresholds() -> ApSpreadThresholds:
    return ApSpreadThresholds(
        min_ap_spread_mm=10.0,
        max_cantilever_to_ap_ratio=1.0,
        max_cantilever_length_mm=15.0,
        min_support_polygon_area_mm2=120.0,
        max_distal_tilt_deg=45.0,
        min_inter_implant_span_mm=3.0,
    )


def _all_on_4_sites(
    *,
    jaw: str = "lower",
    distal_tilt_deg: float = 30.0,
    flag_distal: bool = True,
    apical_axis: bool = True,
) -> Tuple[ArchImplantSite, ...]:
    """Symmetric analytic All-on-4 in CBCT_LPS: anterior at y=-10, posterior at y=+5 (A-P=15mm, Area=390mm^2).

    In CBCT_LPS, -Y is patient-anterior and -X is patient-right.
    """
    z_sign = (-1.0 if jaw == "lower" else 1.0) if apical_axis else (1.0 if jaw == "lower" else -1.0)
    rad = math.radians(distal_tilt_deg)
    # Tilted distal implant leaning mesiodistally along +/-Y in occlusal-apical plane
    distal_ax = (0.0, math.sin(rad), z_sign * math.cos(rad))
    straight_ax = (0.0, 0.0, z_sign)
    return (
        ArchImplantSite("IMP-R-ANT", (-8.0, -10.0, 0.0), straight_ax, is_distal_tilted=False),
        ArchImplantSite("IMP-L-ANT", (8.0, -10.0, 0.0), straight_ax, is_distal_tilted=False),
        ArchImplantSite("IMP-R-DIST", (-18.0, 5.0, 0.0), distal_ax, is_distal_tilted=flag_distal),
        ArchImplantSite("IMP-L-DIST", (18.0, 5.0, 0.0), distal_ax, is_distal_tilted=flag_distal),
    )


def _all_on_6_sites(*, jaw: str = "lower", distal_tilt_deg: float = 20.0) -> Tuple[ArchImplantSite, ...]:
    """Symmetric analytic All-on-6 in CBCT_LPS: anterior y=-12, mid y=-4, posterior y=+8 (A-P=20mm, Area=568mm^2)."""
    z_sign = -1.0 if jaw == "lower" else 1.0
    rad = math.radians(distal_tilt_deg)
    straight_ax = (0.0, 0.0, z_sign)
    distal_ax = (0.0, math.sin(rad), z_sign * math.cos(rad))
    return (
        ArchImplantSite("Site-11.A", (-6.0, -12.0, 0.0), straight_ax, is_distal_tilted=False),
        ArchImplantSite("Site-21.A", (6.0, -12.0, 0.0), straight_ax, is_distal_tilted=False),
        ArchImplantSite("Site-14.A", (-14.0, -4.0, 0.0), straight_ax, is_distal_tilted=False),
        ArchImplantSite("Site-24.A", (14.0, -4.0, 0.0), straight_ax, is_distal_tilted=False),
        ArchImplantSite("Site-16.A", (-20.0, 8.0, 0.0), distal_ax, is_distal_tilted=True),
        ArchImplantSite("Site-26.A", (20.0, 8.0, 0.0), distal_ax, is_distal_tilted=True),
    )


def _random_se3_1000mm(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    t = rng.normal(size=3)
    t = t / np.linalg.norm(t) * 1000.0
    return q, t


def _transform_site(site: ArchImplantSite, rot: np.ndarray, trans: np.ndarray) -> ArchImplantSite:
    p = rot @ np.array(site.platform_lps, dtype=np.float64) + trans
    ax = rot @ np.array(site.axis_lps, dtype=np.float64)
    return ArchImplantSite(
        site_id=site.site_id,
        platform_lps=(float(p[0]), float(p[1]), float(p[2])),
        axis_lps=(float(ax[0]), float(ax[1]), float(ax[2])),
        is_distal_tilted=site.is_distal_tilted,
    )


def _snapshot_review_graph(g: ReviewGraph) -> Tuple[Dict[str, Tuple[str, int, str]], List[Dict[str, Any]]]:
    return (
        {k: (v.state, v.version, v.kind) for k, v in g.a.items()},
        copy.deepcopy(g.log),
    )


def _find_demo_bundles_dir() -> Path | None:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            REPO_ROOT / "outputs" / "demo_bundles",
            REPO_ROOT.parents[1] / "implantvn" / "outputs" / "demo_bundles",
        ]
    )
    for c in candidates:
        if (c / "real_lower" / "seg.npz").is_file() and (c / "real_upper" / "seg.npz").is_file():
            return c
    return None


# ---------------------------------------------------------------------------
# 1. Exact Analytical All-on-4 & All-on-6 Geometry Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("jaw", ["lower", "upper"])
@pytest.mark.parametrize("apical_axis", [True, False])
def test_01_all_on_4_analytic_pass_both_jaws_and_axis_signs(jaw: str, apical_axis: bool) -> None:
    occ = (0.0, 0.0, 1.0) if jaw == "lower" else (0.0, 0.0, -1.0)
    sites = _all_on_4_sites(jaw=jaw, distal_tilt_deg=30.0, apical_axis=apical_axis)
    # Distal molar cantilevers 12.0 mm posterior to fulcrum (y = +5 -> +17 in LPS where -Y is anterior)
    cantilevers = ((-22.0, 17.0, 0.0), (22.0, 17.0, 0.0))
    qc = evaluate_full_arch_ap_spread_qc(
        sites,
        occlusal_axis_lps=occ,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=cantilevers,
        thresholds=_default_thresholds(),
        jaw=jaw,
        case_tag="QUAD-1",
    )
    assert type(qc) is FullArchApSpreadQC
    assert qc.status == "PASS"
    assert qc.failure_reasons == ()
    assert qc.n_implants == 4
    assert qc.n_hull_vertices == 4
    assert qc.ap_spread_mm == pytest.approx(15.0, abs=1e-12)
    assert qc.support_polygon_area_mm2 == pytest.approx(390.0, abs=1e-11)
    assert qc.max_cantilever_mm == pytest.approx(12.0, abs=1e-12)
    assert qc.cantilever_to_ap_ratio == pytest.approx(0.8, abs=1e-12)
    assert qc.max_distal_tilt_deg == pytest.approx(30.0, abs=1e-11)
    assert qc.min_inter_implant_mm == pytest.approx(16.0, abs=1e-12)
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.phi_free is True


def test_02_all_on_6_analytic_spread_area_and_interior_implant() -> None:
    sites = _all_on_6_sites(jaw="lower", distal_tilt_deg=20.0)
    qc = evaluate_full_arch_ap_spread_qc(
        sites,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((-22.0, 18.0, 0.0), (22.0, 16.0, 0.0)),
        thresholds=_default_thresholds(),
        jaw="lower",
        case_tag="IMP-46",
    )
    assert qc.status == "PASS"
    assert qc.n_implants == 6
    assert qc.n_hull_vertices == 6
    assert qc.ap_spread_mm == pytest.approx(20.0, abs=1e-12)
    assert qc.support_polygon_area_mm2 == pytest.approx(568.0, abs=1e-11)
    assert qc.max_cantilever_mm == pytest.approx(10.0, abs=1e-12)
    assert qc.cantilever_to_ap_ratio == pytest.approx(0.5, abs=1e-12)
    assert qc.max_distal_tilt_deg == pytest.approx(20.0, abs=1e-11)

    # Adding an interior implant inside the hull keeps hull area & A-P spread invariant
    sites_7 = sites + (ArchImplantSite("Site-MID", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=False),)
    qc7 = evaluate_full_arch_ap_spread_qc(
        sites_7,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((-22.0, 18.0, 0.0),),
        thresholds=_default_thresholds(),
        jaw="lower",
    )
    assert qc7.n_implants == 7 and qc7.n_hull_vertices == 6
    assert qc7.ap_spread_mm == pytest.approx(20.0, abs=1e-12)
    assert qc7.support_polygon_area_mm2 == pytest.approx(568.0, abs=1e-11)


def test_03_asymmetric_tilted_fulcrum_exact_perpendicular_ap_spread_and_cantilever() -> None:
    # Right posterior at (-18, +3), Left posterior at (+18, +7) in LPS (-Y anterior => a=-3 on right, a=-7 on left)
    # Anterior implants at (-7, -10) and (+7, -10) (a = +10)
    # Fulcrum vector in (r, a) with r=-x, a=-y: P_L=(-18,-7) -> P_R=(+18,-3), e=(36, 4), L=sqrt(1312)
    # Inward anterior normal u_in = (-4, 36)/sqrt(1312); outward posterior normal n_post = (4, -36)/sqrt(1312)
    # Distance from Q=(-7,+10) to fulcrum = ((-7+18)*(-4) + (10+7)*36) / sqrt(1312) = 568 / sqrt(1312)
    # Distance from Q=(+7,+10) to fulcrum = ((7+18)*(-4) + (10+7)*36) / sqrt(1312) = 512 / sqrt(1312)
    # Max A-P spread = 568 / sqrt(1312)
    sites = (
        ArchImplantSite("R-ANT", (-7.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("L-ANT", (7.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("R-DIST", (-18.0, 3.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=True),
        ArchImplantSite("L-DIST", (18.0, 7.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=True),
    )
    # Endpoint in LPS (-22, +15, 0) -> (r=+22, a=-15) behind R-DIST (+18, -3): clamped overhang = 12.0 mm
    # Midline posterior endpoint (0, +15, 0) -> (r=0, a=-15) behind fulcrum segment: perpendicular overhang = 10 * 36 / sqrt(1312)
    qc = evaluate_full_arch_ap_spread_qc(
        sites,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((-22.0, 15.0, 0.0),),
        thresholds=_default_thresholds(),
        jaw="lower",
    )
    exp_ap = 568.0 / math.sqrt(1312.0)
    assert qc.status == "PASS"
    assert qc.ap_spread_mm == pytest.approx(exp_ap, abs=1e-11)
    assert qc.max_cantilever_mm == pytest.approx(12.0, abs=1e-11)
    assert qc.cantilever_to_ap_ratio == pytest.approx(12.0 / exp_ap, abs=1e-11)

    qc_mid = evaluate_full_arch_ap_spread_qc(
        sites,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((0.0, 15.0, 0.0),),
        thresholds=_default_thresholds(),
        jaw="lower",
    )
    assert qc_mid.max_cantilever_mm == pytest.approx(360.0 / math.sqrt(1312.0), abs=1e-11)


# ---------------------------------------------------------------------------
# 2. Failure Modes: Cantilever Ratio/Length, Tilt, A-P Spread, Area, Span
# ---------------------------------------------------------------------------


def test_04_cantilever_ratio_and_length_fail_and_anterior_pontic_zero_overhang() -> None:
    sites = _all_on_4_sites(jaw="lower", distal_tilt_deg=30.0)
    # 1. Ratio exceeded (16.5 mm / 15.0 mm = 1.10 > 1.0) AND length exceeded (16.5 > 15.0)
    qc_both = evaluate_full_arch_ap_spread_qc(
        sites,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((-22.0, 21.5, 0.0),),
        thresholds=_default_thresholds(),
        jaw="lower",
    )
    assert qc_both.status == "FAIL"
    assert "CANTILEVER_RATIO_EXCEEDED" in qc_both.failure_reasons
    assert "CANTILEVER_LENGTH_EXCEEDED" in qc_both.failure_reasons

    # 2. Ratio exceeded ONLY (16.5 mm / 15.0 mm = 1.10 > 1.0, while max_cantilever_length_mm = 20.0)
    thr_ratio_only = ApSpreadThresholds(10.0, 1.0, 20.0, 120.0, 45.0, 3.0)
    qc_ratio = evaluate_full_arch_ap_spread_qc(
        sites,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((-22.0, 21.5, 0.0),),
        thresholds=thr_ratio_only,
        jaw="lower",
    )
    assert qc_ratio.status == "FAIL"
    assert qc_ratio.failure_reasons == ("CANTILEVER_RATIO_EXCEEDED",)

    # 3. Anterior-only pontic inside support polygon produces 0.0 mm distal cantilever
    qc_ant = evaluate_full_arch_ap_spread_qc(
        sites,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((0.0, -12.0, 0.0),),
        thresholds=_default_thresholds(),
        jaw="lower",
    )
    assert qc_ant.status == "PASS"
    assert qc_ant.max_cantilever_mm == 0.0
    assert qc_ant.cantilever_to_ap_ratio == 0.0


def test_05_distal_tilt_30_45_46_and_unflagged_posterior_fulcrum_tilt_caught() -> None:
    # 45.0 deg passes at max_distal_tilt_deg=45.0; 45.5 deg fails
    qc_45 = evaluate_full_arch_ap_spread_qc(
        _all_on_4_sites(distal_tilt_deg=45.0, flag_distal=True),
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        thresholds=_default_thresholds(),
    )
    assert qc_45.status == "PASS"
    assert qc_45.max_distal_tilt_deg == pytest.approx(45.0, abs=1e-11)

    qc_46 = evaluate_full_arch_ap_spread_qc(
        _all_on_4_sites(distal_tilt_deg=46.0, flag_distal=True),
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        thresholds=_default_thresholds(),
    )
    assert qc_46.status == "FAIL"
    assert qc_46.failure_reasons == ("DISTAL_TILT_EXCEEDED",)

    # Anti-bypass: even if caller omits is_distal_tilted=True on posterior fulcrum implants, 50 deg is STILL caught!
    qc_unflagged = evaluate_full_arch_ap_spread_qc(
        _all_on_4_sites(distal_tilt_deg=50.0, flag_distal=False),
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        thresholds=_default_thresholds(),
    )
    assert qc_unflagged.status == "FAIL"
    assert qc_unflagged.max_distal_tilt_deg == pytest.approx(50.0, abs=1e-11)
    assert qc_unflagged.failure_reasons == ("DISTAL_TILT_EXCEEDED",)


def test_06_degenerate_1_2_implants_collinear_coincident_unilateral_and_crowding() -> None:
    thr = _default_thresholds()

    # 1. Two implants without other violations -> UNKNOWN (insufficient implants for A-P spread)
    sites_2 = (
        ArchImplantSite("S1", (-10.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("S2", (10.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    )
    qc_2 = evaluate_full_arch_ap_spread_qc(
        sites_2, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
    )
    assert qc_2.status == "UNKNOWN"
    assert qc_2.ap_spread_mm == 0.0
    assert qc_2.support_polygon_area_mm2 == 0.0
    assert qc_2.cantilever_to_ap_ratio is None
    assert qc_2.failure_reasons == ("INSUFFICIENT_IMPLANTS_FOR_AP_SPREAD",)
    assert qc_2.min_inter_implant_mm == pytest.approx(20.0, abs=1e-12)

    # 2. One implant -> UNKNOWN, min_inter_implant_mm is None
    qc_1 = evaluate_full_arch_ap_spread_qc(
        (sites_2[0],), occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
    )
    assert qc_1.status == "UNKNOWN"
    assert qc_1.min_inter_implant_mm is None
    assert qc_1.failure_reasons == ("INSUFFICIENT_IMPLANTS_FOR_AP_SPREAD",)

    # 3. Two implants with crowded span 2.0 mm < 3.0 mm -> FAIL
    sites_2_crowd = (
        ArchImplantSite("S1", (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("S2", (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    )
    qc_2c = evaluate_full_arch_ap_spread_qc(
        sites_2_crowd, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
    )
    assert qc_2c.status == "FAIL"
    assert "INSUFFICIENT_IMPLANTS_FOR_AP_SPREAD" in qc_2c.failure_reasons
    assert "INTER_IMPLANT_SPAN_TOO_SMALL" in qc_2c.failure_reasons

    # 4. Three collinear implants with distal cantilever -> FAIL with COINCIDENT_OR_COLLINEAR_PLATFORMS + CANTILEVER_RATIO_EXCEEDED
    sites_col = (
        ArchImplantSite("S1", (-15.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("S2", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("S3", (15.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    )
    qc_col = evaluate_full_arch_ap_spread_qc(
        sites_col,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((15.0, 10.0, 0.0),),
        thresholds=thr,
    )
    assert qc_col.status == "FAIL"
    assert qc_col.n_hull_vertices == 0
    assert qc_col.ap_spread_mm == 0.0
    assert qc_col.support_polygon_area_mm2 == 0.0
    assert qc_col.cantilever_to_ap_ratio is None
    assert "COINCIDENT_OR_COLLINEAR_PLATFORMS" in qc_col.failure_reasons
    assert "AP_SPREAD_BELOW_MIN" in qc_col.failure_reasons
    assert "CANTILEVER_RATIO_EXCEEDED" in qc_col.failure_reasons
    assert "SUPPORT_POLYGON_AREA_BELOW_MIN" in qc_col.failure_reasons

    # 5. Coincident platforms in 4-site set -> FAIL
    s4 = _all_on_4_sites()
    sites_coinc = s4[:3] + (ArchImplantSite("DUP-POS", s4[0].platform_lps, (0.0, 0.0, -1.0)),)
    qc_coinc = evaluate_full_arch_ap_spread_qc(
        sites_coinc, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
    )
    assert qc_coinc.status == "FAIL"
    assert "COINCIDENT_OR_COLLINEAR_PLATFORMS" in qc_coinc.failure_reasons
    assert "INTER_IMPLANT_SPAN_TOO_SMALL" in qc_coinc.failure_reasons

    # 6. Degenerate unilateral curved strip (all on right quadrant) -> tiny A-P spread & area -> FAIL
    sites_uni = (
        ArchImplantSite("U1", (-18.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("U2", (-20.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("U3", (-20.0, 10.0, 0.0), (0.0, 0.0, -1.0)),
    )
    qc_uni = evaluate_full_arch_ap_spread_qc(
        sites_uni, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
    )
    assert qc_uni.status == "FAIL"
    assert qc_uni.ap_spread_mm == 0.0
    assert qc_uni.support_polygon_area_mm2 == pytest.approx(10.0, abs=1e-9)
    assert "COINCIDENT_OR_COLLINEAR_PLATFORMS" in qc_uni.failure_reasons
    assert "AP_SPREAD_BELOW_MIN" in qc_uni.failure_reasons
    assert "SUPPORT_POLYGON_AREA_BELOW_MIN" in qc_uni.failure_reasons


# ---------------------------------------------------------------------------
# 3. Site-Permutation & SE(3) 1000 mm Invariance (< 1e-11)
# ---------------------------------------------------------------------------


def test_07_site_permutation_invariance_all_24_permutations() -> None:
    base_sites = _all_on_4_sites(distal_tilt_deg=32.5)
    cants = ((-21.0, 16.0, 0.0), (20.0, 14.0, 0.0))
    thr = _default_thresholds()
    ref = evaluate_full_arch_ap_spread_qc(
        base_sites,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=cants,
        thresholds=thr,
    )
    for perm in itertools.permutations(base_sites):
        got = evaluate_full_arch_ap_spread_qc(
            perm,
            occlusal_axis_lps=(0.0, 0.0, 1.0),
            anterior_dir_lps=(0.0, -1.0, 0.0),
            cantilever_endpoints_lps=cants,
            thresholds=thr,
        )
        assert got == ref


def test_08_se3_1000mm_invariance_10_random_poses() -> None:
    sites = _all_on_6_sites(jaw="upper", distal_tilt_deg=28.0)
    occ0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    ant0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    cants0 = np.array([[-22.0, 19.0, 0.0], [21.0, 17.5, 0.0]], dtype=np.float64)
    thr = _default_thresholds()

    ref = evaluate_full_arch_ap_spread_qc(
        sites, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=cants0, thresholds=thr, jaw="upper"
    )
    assert ref.status == "PASS"

    for seed in range(10801, 10811):
        rot, trans = _random_se3_1000mm(seed)
        sites_t = tuple(_transform_site(s, rot, trans) for s in sites)
        occ_t = rot @ occ0
        ant_t = rot @ ant0
        cants_t = (cants0 @ rot.T) + trans[None, :]
        got = evaluate_full_arch_ap_spread_qc(
            sites_t,
            occlusal_axis_lps=occ_t,
            anterior_dir_lps=ant_t,
            cantilever_endpoints_lps=cants_t,
            thresholds=thr,
            jaw="upper",
        )
        assert got.status == ref.status
        assert got.n_hull_vertices == ref.n_hull_vertices
        assert abs(got.ap_spread_mm - ref.ap_spread_mm) < 1e-11
        assert abs(got.max_cantilever_mm - ref.max_cantilever_mm) < 1e-11
        assert got.cantilever_to_ap_ratio is not None and ref.cantilever_to_ap_ratio is not None
        assert abs(got.cantilever_to_ap_ratio - ref.cantilever_to_ap_ratio) < 1e-11
        assert abs(got.support_polygon_area_mm2 - ref.support_polygon_area_mm2) < 1e-10
        assert abs(got.max_distal_tilt_deg - ref.max_distal_tilt_deg) < 1e-11
        assert got.min_inter_implant_mm is not None and ref.min_inter_implant_mm is not None
        assert abs(got.min_inter_implant_mm - ref.min_inter_implant_mm) < 1e-11


# ---------------------------------------------------------------------------
# 4. Adversarial Input Hardening (bool, UserList/deque, 10**400, 1e200, NaN)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_num",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        1e200,
        -1.0,
        _EvilInt(5),
        _EvilFloat(5.0),
        "10.0",
        None,
    ],
)
def test_09_thresholds_and_sites_reject_bad_scalars(bad_num: Any) -> None:
    with pytest.raises(ApSpreadQCError):
        ApSpreadThresholds(bad_num, 1.0, 15.0, 100.0, 45.0, 3.0)
    if not (type(bad_num) is float and bad_num < 0.0):
        with pytest.raises(ApSpreadQCError):
            ArchImplantSite("S1", (bad_num, 0.0, 0.0), (0.0, 0.0, -1.0))  # type: ignore[arg-type]


def test_10_rejects_userlist_deque_bools_parallel_axes_duplicates_and_infinite_gen() -> None:
    with pytest.raises(ApSpreadQCError):
        ArchImplantSite("S1", collections.UserList([True, 0.0, 0.0]), (0.0, 0.0, -1.0))  # type: ignore[arg-type]
    with pytest.raises(ApSpreadQCError):
        ArchImplantSite("S1", collections.deque([0.0, np.bool_(False), 0.0]), (0.0, 0.0, -1.0))  # type: ignore[arg-type]
    with pytest.raises(ApSpreadQCError):
        ArchImplantSite("S1", np.array([True, False, True], dtype=bool), (0.0, 0.0, -1.0))  # type: ignore[arg-type]
    with pytest.raises(ApSpreadQCError):
        ArchImplantSite("S1", np.array([1.0, True, 0.0], dtype=object), (0.0, 0.0, -1.0))  # type: ignore[arg-type]
    with pytest.raises(ApSpreadQCError):
        ArchImplantSite("S1", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    sites = _all_on_4_sites()
    thr = _default_thresholds()

    # Parallel anterior_dir_lps and occlusal_axis_lps
    with pytest.raises(ApSpreadQCError):
        evaluate_full_arch_ap_spread_qc(
            sites, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, 0.0, -1.0), thresholds=thr
        )

    # Duplicate site_id
    with pytest.raises(ApSpreadQCError):
        evaluate_full_arch_ap_spread_qc(
            (sites[0], sites[0]), occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
        )

    # Infinite generator capped fail-closed
    def _inf_sites():
        i = 0
        while True:
            yield ArchImplantSite(f"S{i}", (float(i), 0.0, 0.0), (0.0, 0.0, -1.0))
            i += 1

    with pytest.raises(ApSpreadQCError):
        evaluate_full_arch_ap_spread_qc(
            _inf_sites(),  # type: ignore[arg-type]
            occlusal_axis_lps=(0.0, 0.0, 1.0),
            anterior_dir_lps=(0.0, -1.0, 0.0),
            thresholds=thr,
        )

    # Zero hardcoded thresholds: omitting thresholds raises TypeError
    with pytest.raises(TypeError):
        evaluate_full_arch_ap_spread_qc(  # type: ignore[call-arg]
            sites, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0)
        )


# ---------------------------------------------------------------------------
# 5. Tamper, Forgery, EvilStr __dict__ & Monkeypatch Defenses
# ---------------------------------------------------------------------------


def test_11_forged_subclasses_object_setattr_and_monkeypatch_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    sites = _all_on_4_sites(distal_tilt_deg=50.0)
    qc_fail = evaluate_full_arch_ap_spread_qc(
        sites, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=_default_thresholds()
    )
    assert qc_fail.status == "FAIL"

    # 1. Subclass forgery rejected
    class _SubQC(FullArchApSpreadQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    sub_qc = _SubQC(**qc_fail.__dict__)
    with pytest.raises(ApSpreadQCError):
        FullArchApSpreadQC.validate(sub_qc)
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(sub_qc)

    # 2. object.__setattr__ forging FAIL -> PASS + shadowed validate rejected
    forged = copy.copy(qc_fail)
    object.__setattr__(forged, "status", "PASS")
    object.__setattr__(forged, "failure_reasons", ())
    object.__setattr__(forged, "validate", lambda: None)
    with pytest.raises(ApSpreadQCError):
        FullArchApSpreadQC.validate(forged)
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(forged)

    # 3. EvilStr key injected into __dict__ rejected
    evil_key_qc = copy.copy(qc_fail)
    d_raw = object.__getattribute__(evil_key_qc, "__dict__")
    d_raw.pop("status")
    d_raw[_EvilStr("status", "PWNED")] = "FAIL"
    with pytest.raises(ApSpreadQCError):
        FullArchApSpreadQC.validate(evil_key_qc)
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(evil_key_qc)

    # 4. EvilStr inside failure_reasons rejected
    evil_reason_qc = copy.copy(qc_fail)
    object.__setattr__(evil_reason_qc, "failure_reasons", (_EvilStr("DISTAL_TILT_EXCEEDED", "PWNED"),))
    with pytest.raises(ApSpreadQCError):
        FullArchApSpreadQC.validate(evil_reason_qc)
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(evil_reason_qc)

    # 5. Monkeypatching class-level FullArchApSpreadQC.validate & ApSpreadThresholds.validate STILL blocked by step!
    tampered_pass = copy.copy(qc_fail)
    object.__setattr__(tampered_pass, "status", "PASS")
    object.__setattr__(tampered_pass, "failure_reasons", ())
    monkeypatch.setattr(FullArchApSpreadQC, "validate", lambda self: None)
    monkeypatch.setattr(ApSpreadThresholds, "validate", lambda self: None)
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(tampered_pass)


# ---------------------------------------------------------------------------
# 6. 45+ PHI / DICOM PS3.15 / F06 Zero-Echo Guard + Clean Vietnamese Allowlist
# ---------------------------------------------------------------------------


_SAFE_PATH_UNIX = "/" + "Users" + "/alice/case.stl"
_SAFE_PATH_WIN = "C" + ":" + "\\" + "clinic" + "\\p.dcm"
_SAFE_PATH_HOME = "~" + "/Desktop/cbct"

_PHI_DICOM_F06_PAYLOADS: Tuple[str, ...] = tuple(
    sorted(_FORBIDDEN_IDENTIFIER_TAGS | _CASE_ID_MATCH_TAGS)
    + [
        "AccessionNumber-TEST",
        "StudyID-SYN",
        "OtherPatientNames=SYN",
        "StudyDate=20260101",
        "InstitutionName=ClinicA",
        "ReferringPhysicianName=DrX",
        "MRN_99999",
        "DOB_1990",
        "20000101DOB",
        "SITEDOB19850412",
        "123-45-6789",
        "123/45/6789",
        "(415) 555-1234",
        "123:456:7890",
        "123;456;7890",
        "123|456|7890",
        "CCCD012345678901",
        "CMND123456789",
        "SDT_09123456",
        "Be\u0323nh nha\u0302n: Tran A",
        "B\u1ec7nh nh\u00e2n Nguyen",
        "Nga\u0300y sinh 1990",
        "Ho\u0323 va\u0300 te\u0302n Tran B",
        "doctor@clinic.org",
        _SAFE_PATH_UNIX,
        _SAFE_PATH_WIN,
        _SAFE_PATH_HOME,
        "/" + "clinic/scan.dcm",
        "../secret_case",
        "HU400",
        "H_U",
        "H:U",
        "H|U",
        "SITE_H_U",
        "SITEhu_850",
        "GV_850",
        "D2",
        "D__2",
        "D - 2",
        "D/2",
        "D:2",
        "D|2",
        "D=2",
        "SITEd2",
        "Misch_D3",
        "Lekholm",
        "Zarb",
        "Hounsfield",
        "H\u00f2unsfield 850",
        "bone_density",
        "b\u00f4ne_d\u00e9nsity_850",
        "m\u1eadt \u0111\u1ed9 x\u01b0\u01a1ng 850",
        "case\u202ehidden",
        "case\u200bhidden",
    ]
)


def test_12_all_dicom_ps315_phi_and_f06_blocked_zero_echo() -> None:
    sites = _all_on_4_sites()
    thr = _default_thresholds()
    qc_ok = evaluate_full_arch_ap_spread_qc(
        sites, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
    )
    assert len(_PHI_DICOM_F06_PAYLOADS) >= 90

    for bad in _PHI_DICOM_F06_PAYLOADS:
        with pytest.raises(ApSpreadQCError) as e1:
            ArchImplantSite(bad, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        assert bad not in str(e1.value) and e1.value.__cause__ is None

        with pytest.raises(ApSpreadQCError) as e2:
            evaluate_full_arch_ap_spread_qc(
                sites,
                occlusal_axis_lps=(0.0, 0.0, 1.0),
                anterior_dir_lps=(0.0, -1.0, 0.0),
                thresholds=thr,
                case_tag=bad,
            )
        assert bad not in str(e2.value) and e2.value.__cause__ is None

        with pytest.raises(ApSpreadStepError) as e3:
            full_arch_ap_spread_diagnostics(qc_ok, case_tag=bad)
        assert bad not in str(e3.value) and e3.value.__cause__ is None


@pytest.mark.parametrize(
    "clean_label",
    ["IMP-46", "Site-11.A", "QUAD-1", "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh", "thu_nghiem_1", "chu_vi_1", "adobe"],
)
def test_13_clean_vietnamese_and_technical_allowlist_passes(clean_label: str) -> None:
    s_custom = (
        ArchImplantSite(clean_label, (-8.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("IMP-21", (8.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("IMP-15", (-18.0, 5.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=True),
        ArchImplantSite("IMP-25", (18.0, 5.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=True),
    )
    qc = evaluate_full_arch_ap_spread_qc(
        s_custom,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        thresholds=_default_thresholds(),
        case_tag=clean_label,
    )
    assert qc.status == "PASS"
    diag = full_arch_ap_spread_diagnostics(qc, case_tag=clean_label)
    assert diag["status"] == "PASS"
    assert diag["case_tag"] == clean_label
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    json.dumps(diag, allow_nan=False)


# ---------------------------------------------------------------------------
# 7. ReviewGraph 100% Immutability & Real-Case Smoke (real_lower / real_upper)
# ---------------------------------------------------------------------------


def test_14_review_graph_immutable_and_real_lower_real_upper_smoke() -> None:
    g = ReviewGraph()
    g.add(Artifact(id="seg", kind="segmentation"))
    g.add(Artifact(id="plan", kind="implant_plan", depends_on=["seg"]))
    snap_before = _snapshot_review_graph(g)

    # Synthetic diagnostics check with ReviewGraph
    qc_syn = evaluate_full_arch_ap_spread_qc(
        _all_on_4_sites(),
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((-22.0, 15.0, 0.0), (22.0, 15.0, 0.0)),
        thresholds=_default_thresholds(),
    )
    diag_syn = full_arch_ap_spread_diagnostics(qc_syn, case_tag="QUAD-1", review_graph=g)
    assert diag_syn["passed"] is True
    assert _snapshot_review_graph(g) == snap_before

    # Reject non-ReviewGraph object and ReviewGraph subclass
    class _SubGraph(ReviewGraph):
        pass

    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(qc_syn, review_graph={"not": "a_graph"})
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(qc_syn, review_graph=_SubGraph())

    bundle_dir = _find_demo_bundles_dir()
    if bundle_dir is None:
        pytest.skip("real_lower/real_upper demo bundles not available")

    from ivn.guide_pipeline import occlusal_axis
    from ImplantVNLib.logic.real_sample import get_real_bundle

    for case_name, jaw in (("real_lower", "lower"), ("real_upper", "upper")):
        bundle = get_real_bundle(case_name)
        aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
        teeth_layer = bundle.masks[f"{jaw}_teeth"]
        teeth = np.asarray(teeth_layer.data, dtype=bool)
        tk, tj, ti = np.nonzero(teeth)
        step = max(1, len(tk) // 5000)
        ijk = np.column_stack((ti[::step], tj[::step], tk[::step])).astype(np.float64)
        pts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
        occ_real = occlusal_axis(pts, jaw)
        mid = np.median(pts, axis=0)
        sup = occ_real if jaw == "lower" else -occ_real
        right_hat = np.cross(np.array([0.0, -1.0, 0.0]), sup)
        right_hat /= np.linalg.norm(right_hat)
        ant_hat = np.cross(sup, right_hat)
        ant_hat /= np.linalg.norm(ant_hat)

        # Anchor realistic bilateral All-on-4 sites in the real case's anatomical CBCT_LPS frame
        apical_hat = -occ_real
        rad = math.radians(30.0)
        distal_ax = math.cos(rad) * apical_hat - math.sin(rad) * ant_hat
        real_sites = (
            ArchImplantSite(
                "ANT-R",
                tuple(float(c) for c in (mid + 8.0 * right_hat + 10.0 * ant_hat)),
                tuple(float(c) for c in apical_hat),
                is_distal_tilted=False,
            ),
            ArchImplantSite(
                "ANT-L",
                tuple(float(c) for c in (mid - 8.0 * right_hat + 10.0 * ant_hat)),
                tuple(float(c) for c in apical_hat),
                is_distal_tilted=False,
            ),
            ArchImplantSite(
                "DIST-R",
                tuple(float(c) for c in (mid + 18.0 * right_hat - 5.0 * ant_hat)),
                tuple(float(c) for c in distal_ax),
                is_distal_tilted=True,
            ),
            ArchImplantSite(
                "DIST-L",
                tuple(float(c) for c in (mid - 18.0 * right_hat - 5.0 * ant_hat)),
                tuple(float(c) for c in distal_ax),
                is_distal_tilted=True,
            ),
        )
        cants_real = (
            tuple(float(c) for c in (mid + 21.0 * right_hat - 17.0 * ant_hat)),
            tuple(float(c) for c in (mid - 21.0 * right_hat - 17.0 * ant_hat)),
        )
        qc_real = evaluate_full_arch_ap_spread_qc(
            real_sites,
            occlusal_axis_lps=occ_real,
            anterior_dir_lps=ant_hat,
            cantilever_endpoints_lps=cants_real,
            thresholds=_default_thresholds(),
            jaw=jaw,
            case_tag=f"REAL-{jaw.upper()}",
        )
        assert qc_real.status == "PASS"
        assert qc_real.ap_spread_mm == pytest.approx(15.0, abs=1e-10)
        assert qc_real.max_cantilever_mm == pytest.approx(12.0, abs=1e-10)
        assert qc_real.cantilever_to_ap_ratio == pytest.approx(0.8, abs=1e-10)
        assert qc_real.max_distal_tilt_deg == pytest.approx(30.0, abs=1e-10)

        # SE(3) 1000 mm invariance on the real case frame
        rot, trans = _random_se3_1000mm(10850 if jaw == "lower" else 10851)
        qc_se3 = evaluate_full_arch_ap_spread_qc(
            tuple(_transform_site(s, rot, trans) for s in real_sites),
            occlusal_axis_lps=rot @ occ_real,
            anterior_dir_lps=rot @ ant_hat,
            cantilever_endpoints_lps=tuple(
                tuple(float(c) for c in (rot @ np.array(ep) + trans)) for ep in cants_real
            ),
            thresholds=_default_thresholds(),
            jaw=jaw,
            case_tag=f"REAL-{jaw.upper()}",
        )
        assert abs(qc_se3.ap_spread_mm - qc_real.ap_spread_mm) < 1e-11
        assert abs(qc_se3.max_cantilever_mm - qc_real.max_cantilever_mm) < 1e-11
        assert abs(qc_se3.support_polygon_area_mm2 - qc_real.support_polygon_area_mm2) < 1e-10

        diag_real = full_arch_ap_spread_diagnostics(qc_real, case_tag=f"REAL-{jaw.upper()}", review_graph=g)
        assert diag_real["status"] == "PASS"
        assert _snapshot_review_graph(g) == snap_before


def test_15_algebraic_forgery_and_governance_tampering_rejected() -> None:
    qc_ok = evaluate_full_arch_ap_spread_qc(
        _all_on_4_sites(distal_tilt_deg=30.0),
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((-22.0, 17.0, 0.0),),
        thresholds=_default_thresholds(),
    )
    assert qc_ok.status == "PASS"

    # 1. Forged cantilever_to_ap_ratio mismatch
    f1 = copy.copy(qc_ok)
    object.__setattr__(f1, "cantilever_to_ap_ratio", 0.1)
    with pytest.raises(ApSpreadQCError):
        FullArchApSpreadQC.validate(f1)
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(f1)

    # 2. Forged governance flags (evidence_tier / review_mode / requires_doctor_confirmation / phi_free)
    for field_name, bad_val in (
        ("evidence_tier", "VERIFIED"),
        ("review_mode", "approved"),
        ("requires_doctor_confirmation", False),
        ("phi_free", False),
    ):
        fg = copy.copy(qc_ok)
        object.__setattr__(fg, field_name, bad_val)
        with pytest.raises(ApSpreadQCError):
            FullArchApSpreadQC.validate(fg)
        with pytest.raises(ApSpreadStepError):
            full_arch_ap_spread_diagnostics(fg)

    # 3. Forged max_cantilever_mm > 0 when n_cantilever_endpoints == 0
    f3 = copy.copy(qc_ok)
    object.__setattr__(f3, "n_cantilever_endpoints", 0)
    with pytest.raises(ApSpreadQCError):
        FullArchApSpreadQC.validate(f3)
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(f3)

    # 4. Fabricated non-enum failure_reasons
    f4 = copy.copy(qc_ok)
    object.__setattr__(f4, "status", "FAIL")
    object.__setattr__(f4, "failure_reasons", ("TRUST_ME_DOCTOR",))
    with pytest.raises(ApSpreadQCError):
        FullArchApSpreadQC.validate(f4)
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(f4)

    # 5. EvilStr rejected in ArchImplantSite.site_id and case_tag
    with pytest.raises(ApSpreadQCError):
        ArchImplantSite(_EvilStr("IMP-1", "PatientName"), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(qc_ok, case_tag=_EvilStr("IMP-1", "PatientName"))

    # 6. Threshold bounds: max_distal_tilt_deg > 90 or min_ap_spread_mm == 0 rejected
    with pytest.raises(ApSpreadQCError):
        ApSpreadThresholds(10.0, 1.0, 15.0, 100.0, 91.0, 3.0)
    with pytest.raises(ApSpreadQCError):
        ApSpreadThresholds(0.0, 1.0, 15.0, 100.0, 45.0, 3.0)
    with pytest.raises(ApSpreadQCError):
        ArchImplantSite("S1", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=1)  # type: ignore[arg-type]


def test_16_symmetric_inverted_v_tie_perturbation_continuity_and_shallow_v() -> None:
    # Single posterior implant at (0, +10), two anterior implants at (-15, -5) and (+15, -5) in LPS
    sites_v = (
        ArchImplantSite("POST-MID", (0.0, 10.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=True),
        ArchImplantSite("ANT-R", (-15.0, -5.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("ANT-L", (15.0, -5.0, 0.0), (0.0, 0.0, -1.0)),
    )
    # Bilateral cantilevers 2 mm posterior (y=+12) and midline cantilever 10 mm posterior (y=+20)
    cants = ((-18.0, 12.0, 0.0), (18.0, 12.0, 0.0), (0.0, 20.0, 0.0))
    thr = _default_thresholds()
    ref = evaluate_full_arch_ap_spread_qc(
        sites_v,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=cants,
        thresholds=thr,
    )
    assert ref.n_hull_vertices == 3
    assert ref.support_polygon_area_mm2 == pytest.approx(225.0, abs=1e-11)
    # Exact A-P spread equals true A-P depth (15.0 mm), never inflated by 45-deg lateral edge (21.21 mm)
    assert ref.ap_spread_mm == pytest.approx(15.0, abs=1e-11)
    assert ref.max_cantilever_mm == pytest.approx(10.0, abs=1e-11)
    assert ref.cantilever_to_ap_ratio == pytest.approx(10.0 / 15.0, abs=1e-11)

    # 1-micrometer perturbation to ANT-L preserves exact A-P spread & cantilever continuity (no jump to 0!)
    sites_v_eps = (
        ArchImplantSite("POST-MID", (0.0, 10.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=True),
        ArchImplantSite("ANT-R", (-15.0, -5.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("ANT-L", (15.001, -5.0, 0.0), (0.0, 0.0, -1.0)),
    )
    qc_eps = evaluate_full_arch_ap_spread_qc(
        sites_v_eps,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((-18.0, 12.0, 0.0),),
        thresholds=thr,
    )
    assert qc_eps.ap_spread_mm == pytest.approx(15.0, abs=1e-9)
    assert qc_eps.max_cantilever_mm == pytest.approx(2.0, abs=1e-9)

    # Shallow V-arch (total A-P depth = 2.0 mm) reports exact 2.0 mm -> FAIL (never doubled to ~3.98 mm)
    sites_shallow = (
        ArchImplantSite("POST-MID", (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("ANT-R", (-20.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("ANT-L", (20.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
    )
    qc_sh = evaluate_full_arch_ap_spread_qc(
        sites_shallow,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        thresholds=thr,
    )
    assert qc_sh.status == "FAIL"
    assert qc_sh.ap_spread_mm == pytest.approx(2.0, abs=1e-11)
    assert "AP_SPREAD_BELOW_MIN" in qc_sh.failure_reasons

    # Verify exact L/R symmetry & SE(3) 1000 mm invariance
    rot, trans = _random_se3_1000mm(10899)
    got = evaluate_full_arch_ap_spread_qc(
        tuple(_transform_site(s, rot, trans) for s in reversed(sites_v)),
        occlusal_axis_lps=rot @ np.array([0.0, 0.0, 1.0]),
        anterior_dir_lps=rot @ np.array([0.0, -1.0, 0.0]),
        cantilever_endpoints_lps=tuple(tuple(float(c) for c in (rot @ np.array(ep) + trans)) for ep in reversed(cants)),
        thresholds=thr,
    )
    assert abs(got.ap_spread_mm - ref.ap_spread_mm) < 1e-11
    assert abs(got.max_cantilever_mm - ref.max_cantilever_mm) < 1e-11
    assert abs(got.support_polygon_area_mm2 - ref.support_polygon_area_mm2) < 1e-10


# ---------------------------------------------------------------------------
# 8. R2 Regression Suite — Closing AUDIT-V2108 (P1-1..P1-4, P2-1)
# ---------------------------------------------------------------------------


def test_17_r2_p1_1_continuous_v_arch_no_cliff_and_shallow_v() -> None:
    thr_v = ApSpreadThresholds(15.5, 1.0, 2.0, 100.0, 45.0, 3.0)
    # Sweep POST smoothly across old r_frac=0.75 boundary (-7.4 -> -7.6) and across full width
    prev_ap: float | None = None
    for x_post in (-14.5, -7.6, -7.4, 0.0, 7.4, 7.6, 14.5):
        sites_v = (
            ArchImplantSite("ANT-R", (-15.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
            ArchImplantSite("ANT-L", (15.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
            ArchImplantSite("POST", (x_post, 5.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=True),
        )
        qc = evaluate_full_arch_ap_spread_qc(
            sites_v,
            occlusal_axis_lps=(0.0, 0.0, 1.0),
            anterior_dir_lps=(0.0, -1.0, 0.0),
            cantilever_endpoints_lps=((-15.0, 8.0, 0.0),),
            thresholds=thr_v,
        )
        assert qc.ap_spread_mm <= 15.0 + 1e-11
        assert qc.max_cantilever_mm >= 3.0 - 1e-11
        if abs(x_post) <= 7.4:
            assert qc.ap_spread_mm == pytest.approx(15.0, abs=1e-11)
            assert qc.max_cantilever_mm == pytest.approx(3.0, abs=1e-11)
        if x_post == -7.4 and prev_ap is not None:
            # No cliff across -7.6 -> -7.4 (diff ~0.12 mm, both FAIL)
            assert abs(qc.ap_spread_mm - prev_ap) < 0.2
        prev_ap = qc.ap_spread_mm
        assert qc.status == "FAIL"
        assert "AP_SPREAD_BELOW_MIN" in qc.failure_reasons
        assert "CANTILEVER_LENGTH_EXCEEDED" in qc.failure_reasons
        diag = full_arch_ap_spread_diagnostics(qc)
        assert diag["status"] == "FAIL"
        assert diag["metrics"]["ap_spread_mm"] == pytest.approx(qc.ap_spread_mm, abs=1e-11)
        assert diag["metrics"]["max_cantilever_mm"] == pytest.approx(qc.max_cantilever_mm, abs=1e-11)

    # Shallow-V POST=(-10.2, +1) (true depth 2.0 mm, min_ap=2.5 mm) must stay <= 2.0 mm FAIL
    sites_sh = (
        ArchImplantSite("ANT-R", (-20.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("ANT-L", (20.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("POST", (-10.2, 1.0, 0.0), (0.0, 0.0, -1.0)),
    )
    qc_sh = evaluate_full_arch_ap_spread_qc(
        sites_sh,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        thresholds=ApSpreadThresholds(2.5, 1.0, 15.0, 10.0, 45.0, 3.0),
    )
    assert qc_sh.ap_spread_mm == pytest.approx(2.0, abs=1e-11)
    assert qc_sh.status == "FAIL"
    assert "AP_SPREAD_BELOW_MIN" in qc_sh.failure_reasons


def test_18_r2_p1_2_unilateral_and_asymmetric_distal_cantilever_gating() -> None:
    thr = _default_thresholds()
    # 1. Unilateral arch U1/U2/U3 (both bow-right and bow-left)
    for u_sites in (
        (
            ArchImplantSite("U1", (-18.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
            ArchImplantSite("U2", (-20.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
            ArchImplantSite("U3", (-20.0, 10.0, 0.0), (0.0, 0.0, -1.0)),
        ),
        (
            ArchImplantSite("U1", (-20.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
            ArchImplantSite("U2", (-18.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
            ArchImplantSite("U3", (-20.0, 10.0, 0.0), (0.0, 0.0, -1.0)),
        ),
    ):
        # Anterior incisor pontic (0, -10, 0) must score 0.0 mm (NOT 17.911 mm)
        qc_ant = evaluate_full_arch_ap_spread_qc(
            u_sites,
            occlusal_axis_lps=(0.0, 0.0, 1.0),
            anterior_dir_lps=(0.0, -1.0, 0.0),
            cantilever_endpoints_lps=((0.0, -10.0, 0.0),),
            thresholds=thr,
        )
        assert qc_ant.status == "FAIL"
        assert qc_ant.ap_spread_mm == 0.0
        assert qc_ant.max_cantilever_mm == 0.0
        assert "COINCIDENT_OR_COLLINEAR_PLATFORMS" in qc_ant.failure_reasons
        assert full_arch_ap_spread_diagnostics(qc_ant)["status"] == "FAIL"

        # True 15.0 mm distal cantilever (-20, +25, 0) must score exact 15.0 mm (NOT 1.493 mm)
        qc_dist = evaluate_full_arch_ap_spread_qc(
            u_sites,
            occlusal_axis_lps=(0.0, 0.0, 1.0),
            anterior_dir_lps=(0.0, -1.0, 0.0),
            cantilever_endpoints_lps=((-20.0, 25.0, 0.0),),
            thresholds=thr,
        )
        assert qc_dist.status == "FAIL"
        assert qc_dist.max_cantilever_mm == pytest.approx(15.0, abs=1e-11)

    # 2. Asymmetric 5 mm bilateral All-on-4: anterior-buccal (-26, +2.5) ahead of R-DIST=(-18, +3) scores 0.0 mm
    asym_sites = (
        ArchImplantSite("R-ANT", (-7.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("L-ANT", (7.0, -10.0, 0.0), (0.0, 0.0, -1.0)),
        ArchImplantSite("R-DIST", (-18.0, 3.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=True),
        ArchImplantSite("L-DIST", (18.0, 8.0, 0.0), (0.0, 0.0, -1.0), is_distal_tilted=True),
    )
    qc_asym = evaluate_full_arch_ap_spread_qc(
        asym_sites,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        cantilever_endpoints_lps=((-26.0, 2.5, 0.0),),
        thresholds=thr,
    )
    assert qc_asym.status == "PASS"
    assert qc_asym.max_cantilever_mm == 0.0
    assert qc_asym.cantilever_to_ap_ratio == 0.0


def test_19_r2_p1_3_all_25_phi_15_f06_bypasses_and_26_clean_labels() -> None:
    sites = _all_on_4_sites()
    thr = _default_thresholds()
    qc_ok = evaluate_full_arch_ap_spread_qc(
        sites, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
    )
    r2_blocked = (
        # All 25 PHI/DICOM bypasses from AUDIT-V2108
        "RequestedProcedureID-Q7",
        "AdmissionID-Q7",
        "Accession=Number",
        "Study|ID",
        "D.O.B",
        "D.O.B=20000101",
        "D_O_B=20000101",
        "M.R.N=88991",
        "C.C.C.D=12345678",
        "S.S.N=12345678",
        "S.D.T=0912345",
        "B.N=Nguyen",
        "MYFULLNAME=NGUYEN",
        "MYNAME=NGUYEN",
        "S\u1ed1 \u0111i\u1ec7n tho\u1ea1i",
        "So\u0302\u0301 die\u0323\u0302n thoa\u0323i",
        "So_dien_thoai=555",
        "a@b.c",
        "1,2,3,4,5,6,7,8,9",
        "1\u20dd23456789",
        "1\u090323456789",
        "D\u20ddO\u20ddB=20000101",
        "pa\u03c4ient",
        "patie\u03b7t",
        "\u0420atientName",
        # All 15 F06 bypasses from AUDIT-V2108
        "HUvalue850",
        "D5",
        "D-5",
        "D_5",
        "d.e.n.s.i.t.y",
        "c.o.r.t",
        "b.m.d",
        "SITE_BMD",
        "H\u20ddU",
        "D\u20dd2",
        "G\u20ddV_850",
        "H\u03bfu\u03b7sfield_850",
        "850g\u03bd",
        "850\u0261v",
        "\u05012",
    )
    for bad in r2_blocked:
        with pytest.raises(ApSpreadQCError) as e1:
            ArchImplantSite(bad, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        assert bad not in str(e1.value) and e1.value.__cause__ is None

        with pytest.raises(ApSpreadStepError) as e2:
            full_arch_ap_spread_diagnostics(qc_ok, case_tag=bad)
        assert bad not in str(e2.value) and e2.value.__cause__ is None

    # All 26 clean clinical & Vietnamese labels MUST PASS (incl. thu_1, chu_1)
    clean_26 = (
        "IMP-46",
        "Site-11.A",
        "QUAD-1",
        "QUAD_1",
        "ID_1",
        "CAD_2",
        "SITE_ID_4",
        "MOD_1",
        "END_4",
        "SEED_2",
        "BUILD_1",
        "GRID_3",
        "FIELD_1",
        "record",
        "coord",
        "accord",
        "thu_1",
        "chu_1",
        "thu_nghiem_1",
        "chu_vi_1",
        "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh",
        "adobe",
        "3D",
        "ARCH-U1",
        "REAL-LOWER",
        "REAL-UPPER",
    )
    assert len(clean_26) == 26
    for ok_lbl in clean_26:
        s = ArchImplantSite(ok_lbl, (-8.0, -10.0, 0.0), (0.0, 0.0, -1.0))
        assert s.site_id == ok_lbl
        diag = full_arch_ap_spread_diagnostics(qc_ok, case_tag=ok_lbl)
        assert diag["case_tag"] == ok_lbl


def test_20_r2_p1_4_exact_boundary_se3_1000mm_20_poses_and_sublimit_fail() -> None:
    sites = _all_on_4_sites(jaw="lower", distal_tilt_deg=45.0, flag_distal=True)
    occ0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ant0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    # Exact boundary: ap=15, cant=15, ratio=1.0, area=390, tilt=45, span=16
    cants0 = np.array([[-22.0, 20.0, 0.0], [22.0, 20.0, 0.0]], dtype=np.float64)
    exact_thr = ApSpreadThresholds(15.0, 1.0, 15.0, 390.0, 45.0, 16.0)

    ref = evaluate_full_arch_ap_spread_qc(
        sites, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=cants0, thresholds=exact_thr
    )
    assert ref.status == "PASS"
    assert full_arch_ap_spread_diagnostics(ref)["status"] == "PASS"

    for seed in range(20801, 20821):
        rot, trans = _random_se3_1000mm(seed)
        got = evaluate_full_arch_ap_spread_qc(
            tuple(_transform_site(s, rot, trans) for s in sites),
            occlusal_axis_lps=rot @ occ0,
            anterior_dir_lps=rot @ ant0,
            cantilever_endpoints_lps=(cants0 @ rot.T) + trans[None, :],
            thresholds=exact_thr,
        )
        assert got.status == "PASS", f"Seed {seed} flipped: {got.failure_reasons}"
        assert got.failure_reasons == ()
        assert full_arch_ap_spread_diagnostics(got)["status"] == "PASS"

    # Genuinely sub-limit thresholds (1e-4 violation) MUST STILL FAIL!
    for sub_thr, exp_reason in (
        (ApSpreadThresholds(15.0001, 1.0, 15.0, 390.0, 45.0, 16.0), "AP_SPREAD_BELOW_MIN"),
        (ApSpreadThresholds(15.0, 0.9999, 15.0, 390.0, 45.0, 16.0), "CANTILEVER_RATIO_EXCEEDED"),
        (ApSpreadThresholds(15.0, 1.0, 14.9999, 390.0, 45.0, 16.0), "CANTILEVER_LENGTH_EXCEEDED"),
        (ApSpreadThresholds(15.0, 1.0, 15.0, 390.001, 45.0, 16.0), "SUPPORT_POLYGON_AREA_BELOW_MIN"),
        (ApSpreadThresholds(15.0, 1.0, 15.0, 390.0, 44.9999, 16.0), "DISTAL_TILT_EXCEEDED"),
        (ApSpreadThresholds(15.0, 1.0, 15.0, 390.0, 45.0, 16.0001), "INTER_IMPLANT_SPAN_TOO_SMALL"),
    ):
        got_fail = evaluate_full_arch_ap_spread_qc(
            sites, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=cants0, thresholds=sub_thr
        )
        assert got_fail.status == "FAIL"
        assert exp_reason in got_fail.failure_reasons


def test_21_r2_p2_1_post_nfkc_unicode_mro_descriptor_and_verdict_monkeypatch(monkeypatch: pytest.MonkeyPatch) -> None:
    qc_fail = evaluate_full_arch_ap_spread_qc(
        _all_on_4_sites(distal_tilt_deg=50.0),
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        thresholds=_default_thresholds(),
    )
    assert qc_fail.status == "FAIL"

    # 1. Post-NFKC forbidden Unicode (U+1E9E/U+00A8/U+3099/U+1100 or U+FDFD / U+0675 -> wait: U+00B2 ok, U+1F200/U+20DD/U+0903 blocked)
    # U+FEFF (Cf) and U+0384/U+20DD (Me) and U+0903 (Mc) rejected zero-echo
    for bad_u in ("SITE\u20dd1", "SITE\u09031", "SITE\ufeff1"):
        with pytest.raises(ApSpreadQCError) as exc:
            ArchImplantSite(bad_u, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        assert bad_u not in str(exc.value)

    # 2. Class-level MRO @property descriptor shadowing expected field on FullArchApSpreadQC rejected!
    monkeypatch.setattr(FullArchApSpreadQC, "status", property(lambda self: "PASS"), raising=False)
    with pytest.raises(ApSpreadQCError):
        FullArchApSpreadQC.validate(qc_fail)
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(qc_fail)
    monkeypatch.undo()

    # 3. Monkeypatching ivn.ap_spread_qc._derive_verdict + validate STILL blocked by ap_spread_step!
    import ivn.ap_spread_qc as apq_mod

    tampered = copy.copy(qc_fail)
    object.__setattr__(tampered, "status", "PASS")
    object.__setattr__(tampered, "failure_reasons", ())
    monkeypatch.setattr(FullArchApSpreadQC, "validate", lambda self: None)
    monkeypatch.setattr(ApSpreadThresholds, "validate", lambda self: None)
    monkeypatch.setattr(apq_mod, "_derive_verdict", lambda **kw: ((), "PASS"))
    with pytest.raises(ApSpreadStepError):
        full_arch_ap_spread_diagnostics(tampered)


# ---------------------------------------------------------------------------
# 9. R3 Regression Suite — Closing AUDIT-V2108R (P1-1 & P1-3 residuals)
# ---------------------------------------------------------------------------


def test_22_r3_p1_1_zero_fulcrum_cliffs_across_45deg_60pct_and_1000_random_perturbations() -> None:
    # Helper: convert (r, a) arch coords directly to CBCT_LPS (x=-r, y=-a, z=0) with occ=(0,0,1), ant=(0,-1,0)
    def _ra_site(sid: str, r: float, a: float) -> ArchImplantSite:
        return ArchImplantSite(sid, (-r, -a, 0.0), (0.0, 0.0, -1.0))

    def _ra_end(r: float, a: float) -> Tuple[float, float, float]:
        return (-r, -a, 0.0)

    # 1. Opus 5.5 counterexample #1: All-on-4 across 45 deg (t=29.9 vs t=30.1, plus 39.9/40.0)
    thr_o1 = ApSpreadThresholds(30.0, 1.0, 2.0, 100.0, 45.0, 3.0)
    o1_results = []
    for t in (29.9, 30.0, 30.1, 39.9, 40.0):
        sites = (_ra_site("R", -15.0, 0.0), _ra_site("L", 15.0, t), _ra_site("AR", -5.0, 40.0), _ra_site("AL", 5.0, 40.0))
        qc = evaluate_full_arch_ap_spread_qc(
            sites,
            occlusal_axis_lps=(0.0, 0.0, 1.0),
            anterior_dir_lps=(0.0, -1.0, 0.0),
            cantilever_endpoints_lps=(_ra_end(20.0, t - 5.0),),
            thresholds=thr_o1,
        )
        assert qc.status == "FAIL"
        assert qc.max_cantilever_mm == pytest.approx(5.0, abs=1e-11)
        assert "AP_SPREAD_BELOW_MIN" in qc.failure_reasons
        assert "CANTILEVER_LENGTH_EXCEEDED" in qc.failure_reasons
        o1_results.append(qc)
    # Continuous across 29.9 -> 30.1 (no jump from 21.27 to 40.0!)
    assert abs(o1_results[2].ap_spread_mm - o1_results[0].ap_spread_mm) < 0.25

    # 2. Opus 5.5 counterexample #2: V-apex across 45 deg (h=9.99 vs h=10.01)
    thr_o2 = ApSpreadThresholds(18.0, 1.0, 2.0, 100.0, 45.0, 3.0)
    o2_results = []
    for h in (9.99, 10.0, 10.01):
        sites = (
            _ra_site("P", 0.0, 0.0),
            _ra_site("RL", -10.0, h),
            _ra_site("RR", 10.0, h),
            _ra_site("AL", -5.0, 20.0),
            _ra_site("AR", 5.0, 20.0),
        )
        qc = evaluate_full_arch_ap_spread_qc(
            sites,
            occlusal_axis_lps=(0.0, 0.0, 1.0),
            anterior_dir_lps=(0.0, -1.0, 0.0),
            cantilever_endpoints_lps=(_ra_end(-15.0, h - 5.0),),
            thresholds=thr_o2,
        )
        assert qc.status == "FAIL"
        assert qc.max_cantilever_mm == pytest.approx(5.0, abs=1e-11)
        assert "CANTILEVER_LENGTH_EXCEEDED" in qc.failure_reasons
        o2_results.append(qc)
    assert abs(o2_results[2].ap_spread_mm - o2_results[0].ap_spread_mm) < 0.05

    # 3. Opus 5.5 counterexample #3: 60% V-apex gate (h=11.9 vs h=12.1)
    o3_results = []
    for h in (11.9, 12.0, 12.1):
        sites = (
            _ra_site("P", 0.0, 0.0),
            _ra_site("RL", -14.0, h),
            _ra_site("RR", 14.0, h),
            _ra_site("AL", -5.0, 20.0),
            _ra_site("AR", 5.0, 20.0),
        )
        qc = evaluate_full_arch_ap_spread_qc(
            sites,
            occlusal_axis_lps=(0.0, 0.0, 1.0),
            anterior_dir_lps=(0.0, -1.0, 0.0),
            cantilever_endpoints_lps=(_ra_end(-15.0, h - 5.0),),
            thresholds=thr_o2,
        )
        assert qc.status == "FAIL"
        assert qc.max_cantilever_mm > 4.0
        assert "CANTILEVER_LENGTH_EXCEEDED" in qc.failure_reasons
        o3_results.append(qc)
    assert abs(o3_results[2].ap_spread_mm - o3_results[0].ap_spread_mm) < 0.25
    assert abs(o3_results[2].max_cantilever_mm - o3_results[0].max_cantilever_mm) < 0.1

    # 4. 1000 random 0.05 mm perturbations across 4/5/6-implant bilateral layouts: ZERO jumps > 1.0 mm!
    rng = np.random.default_rng(21083)
    thr_rand = _default_thresholds()
    for trial in range(1000):
        n = int(rng.choice([4, 5, 6]))
        rs = rng.uniform(-22.0, 22.0, size=n)
        as_ = rng.uniform(0.0, 30.0, size=n)
        rs[0] = -float(rng.uniform(10.0, 22.0))
        rs[1] = float(rng.uniform(10.0, 22.0))
        s1 = tuple(_ra_site(f"S{k}", float(rs[k]), float(as_[k])) for k in range(n))
        ends = (
            _ra_end(float(np.min(rs)) - 5.0, float(as_[int(np.argmin(rs))]) - 5.0),
            _ra_end(float(np.max(rs)) + 5.0, float(as_[int(np.argmax(rs))]) - 5.0),
        )
        q1 = evaluate_full_arch_ap_spread_qc(
            s1, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0),
            cantilever_endpoints_lps=ends, thresholds=thr_rand,
        )
        assert q1.ap_spread_mm <= float(np.max(as_) - np.min(as_)) + 1e-9
        delta = rng.normal(size=(n, 2))
        delta = delta / np.linalg.norm(delta) * 0.05
        s2 = tuple(_ra_site(f"S{k}", float(rs[k] + delta[k, 0]), float(as_[k] + delta[k, 1])) for k in range(n))
        q2 = evaluate_full_arch_ap_spread_qc(
            s2, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0),
            cantilever_endpoints_lps=ends, thresholds=thr_rand,
        )
        assert abs(q2.ap_spread_mm - q1.ap_spread_mm) < 1.0, f"trial={trial} ap jump {q1.ap_spread_mm}->{q2.ap_spread_mm}"
        assert abs(q2.max_cantilever_mm - q1.max_cantilever_mm) < 1.0, f"trial={trial} cant jump {q1.max_cantilever_mm}->{q2.max_cantilever_mm}"


def test_23_r3_p1_3_middle_dot_hu_vietnamese_gray_value_blocked_and_34_clean_labels_pass() -> None:
    sites = _all_on_4_sites()
    thr = _default_thresholds()
    qc_ok = evaluate_full_arch_ap_spread_qc(
        sites, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
    )
    r3_blocked = (
        "850 H\u00b7U",
        "H\u00b7U",
        "H\u2027U",
        "H\u30fbU",
        "850 G\u00b7V",
        "D\u00b72",
        "\u0110\u1ed9 x\u00e1m: 850",
        "\u0111\u1ed9 x\u00e1m",
        "\u0110\u00f4 xam 850",
        "do_xam_850",
        "do.xam",
        "xam 850",
        "x\u00e1m: 850",
        "850 xam",
        "gi\u00e1 tr\u1ecb x\u00e1m",
    )
    for bad in r3_blocked:
        with pytest.raises(ApSpreadQCError) as e1:
            ArchImplantSite(bad, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        assert bad not in str(e1.value) and e1.value.__cause__ is None
        with pytest.raises(ApSpreadStepError) as e2:
            full_arch_ap_spread_diagnostics(qc_ok, case_tag=bad)
        assert bad not in str(e2.value) and e2.value.__cause__ is None

    clean_34 = (
        "IMP-46", "Site-11.A", "QUAD-1", "QUAD_1", "ID_1", "CAD_2", "SITE_ID_4", "MOD_1", "END_4",
        "SEED_2", "BUILD_1", "GRID_3", "FIELD_1", "record", "coord", "accord", "thu_1", "chu_1",
        "thu_nghiem_1", "chu_vi_1", "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh", "adobe", "3D",
        "ARCH-U1", "REAL-LOWER", "REAL-UPPER", "r\u0103ng_46", "h\u00e0m_d\u01b0\u1edbi",
        "h\u00e0m_tr\u00ean", "m\u00e1ng_h\u01b0\u1edbng_d\u1eabn", "ca_m\u1eabu_1",
        "\u0111\u1ed9_nghi\u00eang_30", "v\u1ecb_tr\u00ed_36", "exam_1",
    )
    assert len(clean_34) == 34
    for ok_lbl in clean_34:
        s = ArchImplantSite(ok_lbl, (-8.0, -10.0, 0.0), (0.0, 0.0, -1.0))
        assert s.site_id == ok_lbl
        diag = full_arch_ap_spread_diagnostics(qc_ok, case_tag=ok_lbl)
        assert diag["case_tag"] == ok_lbl


# ---------------------------------------------------------------------------
# 10. R4 Regression Suite — Closing AUDIT-V2108R2 (P1-1R2, P1-2R2, P2-1R2)
# ---------------------------------------------------------------------------


def test_24_r4_p1_1r2_parallel_wall_se3_invariance_and_fulcrum_tilt() -> None:
    def _ra_site(
        sid: str, r: float, a: float, *, tilt_deg: float = 0.0, flagged: bool = False
    ) -> ArchImplantSite:
        rad = math.radians(tilt_deg)
        axis = (0.0, math.sin(rad), -math.cos(rad))
        return ArchImplantSite(sid, (-r, -a, 0.0), axis, is_distal_tilted=flagged)

    def _ra_end(r: float, a: float) -> Tuple[float, float, float]:
        return (-r, -a, 0.0)

    occ0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ant0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    # (a) Standard All-on-6 U-arch with parallel r=±18 walls: 50/50 SE(3) 1000 mm PASS (<1e-11 drift)
    u_arch_6 = (
        _ra_site("M-R", -18.0, 0.0),
        _ra_site("PM-R", -18.0, 10.0),
        _ra_site("ANT-R", -8.0, 20.0),
        _ra_site("ANT-L", 8.0, 20.0),
        _ra_site("PM-L", 18.0, 10.0),
        _ra_site("M-L", 18.0, 0.0),
    )
    ends_a = (_ra_end(-20.0, -4.0), _ra_end(20.0, -4.0))
    thr_a = _default_thresholds()
    ref_a = evaluate_full_arch_ap_spread_qc(
        u_arch_6, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=ends_a, thresholds=thr_a
    )
    assert ref_a.status == "PASS"
    assert ref_a.ap_spread_mm == pytest.approx(20.0, abs=1e-11)
    assert ref_a.max_cantilever_mm == pytest.approx(4.0, abs=1e-11)
    for seed in range(24001, 24051):
        rot, trans = _random_se3_1000mm(seed)
        got = evaluate_full_arch_ap_spread_qc(
            tuple(_transform_site(s, rot, trans) for s in u_arch_6),
            occlusal_axis_lps=rot @ occ0,
            anterior_dir_lps=rot @ ant0,
            cantilever_endpoints_lps=tuple(tuple(float(c) for c in (rot @ np.array(e) + trans)) for e in ends_a),
            thresholds=thr_a,
        )
        assert got.status == "PASS", f"All-on-6 U-arch flipped on seed={seed}: {got}"
        assert abs(got.ap_spread_mm - ref_a.ap_spread_mm) < 1e-11
        assert abs(got.max_cantilever_mm - ref_a.max_cantilever_mm) < 1e-11
        assert full_arch_ap_spread_diagnostics(got)["status"] == "PASS"

    # (b) Asymmetric 4-implant (-18,0),(-18,15),(0,15.1),(18,15), ep=(20,10): MUST stay FAIL under
    #     ±5e-13 mm shift AND 50/50 SE(3) 1000 mm poses (never false-PASS!)
    thr_b = ApSpreadThresholds(14.5, 1.0, 2.0, 100.0, 45.0, 3.0)
    ends_b = (_ra_end(20.0, 10.0),)
    asym_4 = (
        _ra_site("M-R", -18.0, 0.0),
        _ra_site("PM-R", -18.0, 15.0),
        _ra_site("ANT", 0.0, 15.1),
        _ra_site("M-L", 18.0, 15.0),
    )
    ref_b = evaluate_full_arch_ap_spread_qc(
        asym_4, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=ends_b, thresholds=thr_b
    )
    assert ref_b.status == "FAIL"
    assert ref_b.ap_spread_mm == pytest.approx(13.846153846153847, abs=1e-9)
    assert ref_b.max_cantilever_mm == pytest.approx(5.0, abs=1e-11)
    assert "AP_SPREAD_BELOW_MIN" in ref_b.failure_reasons
    assert "CANTILEVER_LENGTH_EXCEEDED" in ref_b.failure_reasons

    for dr_shift in (-5e-13, 5e-13):
        shifted_b = (
            _ra_site("M-R", -18.0, 0.0),
            _ra_site("PM-R", -18.0 + dr_shift, 15.0),
            _ra_site("ANT", 0.0, 15.1),
            _ra_site("M-L", 18.0, 15.0),
        )
        got_sh = evaluate_full_arch_ap_spread_qc(
            shifted_b, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=ends_b, thresholds=thr_b
        )
        assert got_sh.status == "FAIL"
        assert abs(got_sh.ap_spread_mm - ref_b.ap_spread_mm) < 1e-11
        assert abs(got_sh.max_cantilever_mm - ref_b.max_cantilever_mm) < 1e-11
        assert full_arch_ap_spread_diagnostics(got_sh)["status"] == "FAIL"

    for seed in range(24101, 24151):
        rot, trans = _random_se3_1000mm(seed)
        got = evaluate_full_arch_ap_spread_qc(
            tuple(_transform_site(s, rot, trans) for s in asym_4),
            occlusal_axis_lps=rot @ occ0,
            anterior_dir_lps=rot @ ant0,
            cantilever_endpoints_lps=tuple(tuple(float(c) for c in (rot @ np.array(e) + trans)) for e in ends_b),
            thresholds=thr_b,
        )
        assert got.status == "FAIL", f"Asym 4-imp false-PASSED on seed={seed}: {got}"
        assert abs(got.ap_spread_mm - ref_b.ap_spread_mm) < 1e-11
        assert abs(got.max_cantilever_mm - ref_b.max_cantilever_mm) < 1e-11
        assert full_arch_ap_spread_diagnostics(got)["status"] == "FAIL"

    # (c) Unflagged 60 deg distal tilt on posterior (-18,2) vs vertical (-18,10): MUST stay 60 deg FAIL 50/50 SE(3)
    tilt_sites = (
        _ra_site("M-R", -18.0, 2.0, tilt_deg=60.0, flagged=False),
        _ra_site("PM-R", -18.0, 10.0, tilt_deg=0.0, flagged=False),
        _ra_site("ANT-R", -8.0, 20.0),
        _ra_site("ANT-L", 8.0, 20.0),
        _ra_site("PM-L", 18.0, 10.0),
        _ra_site("M-L", 18.0, 0.0),
    )
    ref_c = evaluate_full_arch_ap_spread_qc(
        tilt_sites, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, thresholds=thr_a
    )
    assert ref_c.status == "FAIL" and "DISTAL_TILT_EXCEEDED" in ref_c.failure_reasons
    assert ref_c.max_distal_tilt_deg == pytest.approx(60.0, abs=1e-11)
    for seed in range(24201, 24251):
        rot, trans = _random_se3_1000mm(seed)
        got = evaluate_full_arch_ap_spread_qc(
            tuple(_transform_site(s, rot, trans) for s in tilt_sites),
            occlusal_axis_lps=rot @ occ0,
            anterior_dir_lps=rot @ ant0,
            thresholds=thr_a,
        )
        assert got.status == "FAIL" and "DISTAL_TILT_EXCEEDED" in got.failure_reasons
        assert abs(got.max_distal_tilt_deg - 60.0) < 1e-11

    # Inversely: unflagged 60 deg tilt on NON-fulcrum premolar (-18,10) with vertical posterior (-18,0)
    # must NOT be falsely pulled into fulcrum_site_indices when jittered by -1e-13!
    non_fulcrum_tilt = (
        _ra_site("M-R", -18.0 + 1e-13, 0.0, tilt_deg=0.0, flagged=False),
        _ra_site("PM-R", -18.0 - 1e-13, 10.0, tilt_deg=60.0, flagged=False),
        _ra_site("ANT-R", -8.0, 20.0),
        _ra_site("ANT-L", 8.0, 20.0),
        _ra_site("M-L", 18.0, 0.0),
    )
    qc_nf = evaluate_full_arch_ap_spread_qc(
        non_fulcrum_tilt, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, thresholds=thr_a
    )
    assert qc_nf.status == "PASS" and qc_nf.max_distal_tilt_deg == pytest.approx(0.0, abs=1e-11)

    # (d) Triple-collinear left wall with 1e-14 jitter must NEVER pop posterior molar (-18, 0)
    triple_wall = (
        _ra_site("PM-R", -18.0, 10.0),
        _ra_site("M-R", -18.0 + 1e-14, 0.0),
        _ra_site("ANT-R", -18.0 + 2e-14, 20.0),
        _ra_site("ANT-L", 18.0, 20.0),
        _ra_site("M-L", 18.0, 0.0),
    )
    qc_tw = evaluate_full_arch_ap_spread_qc(
        triple_wall, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, thresholds=thr_a
    )
    assert qc_tw.status == "PASS" and qc_tw.ap_spread_mm == pytest.approx(20.0, abs=1e-11)


def test_25_r4_p1_2r2_smooth_c1_unilateral_ramp_zero_cliff_and_se3_stability() -> None:
    def _ra_site(sid: str, r: float, a: float) -> ArchImplantSite:
        return ArchImplantSite(sid, (-r, -a, 0.0), (0.0, 0.0, -1.0))

    def _ra_end(r: float, a: float) -> Tuple[float, float, float]:
        return (-r, -a, 0.0)

    occ0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ant0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    thr_t = ApSpreadThresholds(10.0, 1.0, 10.0, 10.0, 45.0, 1.0)

    # (a) Exact AUDIT-V2108R2 trapezoid [(-half_w,0),(half_w,0),(-2,20),(2,20)], ep=(0,-5):
    #     shifting half_w from 2.49 -> 2.51 must be C^1 smooth (NOT 0.0 -> 20.0 cliff!)
    aps_trap = []
    for hw in (2.49, 2.50, 2.51):
        sites = (_ra_site("R", -hw, 0.0), _ra_site("L", hw, 0.0), _ra_site("AR", -2.0, 20.0), _ra_site("AL", 2.0, 20.0))
        qc = evaluate_full_arch_ap_spread_qc(
            sites, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=(_ra_end(0.0, -5.0),), thresholds=thr_t
        )
        aps_trap.append(qc.ap_spread_mm)
        assert qc.max_cantilever_mm == pytest.approx(5.0, abs=1e-11)
        assert full_arch_ap_spread_diagnostics(qc)["metrics"]["ap_spread_mm"] == pytest.approx(qc.ap_spread_mm, abs=1e-11)
    assert aps_trap[0] <= aps_trap[1] <= aps_trap[2]
    assert aps_trap[1] == pytest.approx(20.0, abs=1e-11)
    assert abs(aps_trap[2] - aps_trap[0]) < 0.02

    # (b) SE(3) 1000 mm at exact half_w=2.50 (30/30 identical, zero status flip) AND mid-ramp half_w=1.80
    for hw, seed_base in ((2.50, 25001), (1.80, 25101)):
        sites = (_ra_site("R", -hw, 0.0), _ra_site("L", hw, 0.0), _ra_site("AR", -hw, 20.0), _ra_site("AL", hw, 20.0))
        ends = (_ra_end(0.0, -5.0),)
        ref = evaluate_full_arch_ap_spread_qc(
            sites, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=ends, thresholds=thr_t
        )
        for seed in range(seed_base, seed_base + 30):
            rot, trans = _random_se3_1000mm(seed)
            got = evaluate_full_arch_ap_spread_qc(
                tuple(_transform_site(s, rot, trans) for s in sites),
                occlusal_axis_lps=rot @ occ0,
                anterior_dir_lps=rot @ ant0,
                cantilever_endpoints_lps=tuple(tuple(float(c) for c in (rot @ np.array(e) + trans)) for e in ends),
                thresholds=thr_t,
            )
            assert got.status == ref.status
            assert abs(got.ap_spread_mm - ref.ap_spread_mm) < 1e-11
            assert abs(got.max_cantilever_mm - ref.max_cantilever_mm) < 1e-11

    # (c) Dense monotonic C^1 sweep across width_ratio in [0.10, 0.28] (half_w in [1.0, 2.8] for a_span=20)
    prev_ap = -1.0
    for step_i in range(181):
        hw = 1.0 + 0.01 * step_i  # width_ratio = hw / 10.0 in [0.10, 0.28]
        sites = (_ra_site("R", -hw, 0.0), _ra_site("L", hw, 0.0), _ra_site("AR", -hw, 20.0), _ra_site("AL", hw, 20.0))
        qc = evaluate_full_arch_ap_spread_qc(
            sites, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=(_ra_end(0.0, -5.0),), thresholds=thr_t
        )
        if hw <= 1.20 + 1e-12:
            assert qc.ap_spread_mm == 0.0
            assert qc.cantilever_to_ap_ratio is None
            assert qc.support_polygon_area_mm2 == pytest.approx(40.0 * hw, abs=1e-9)
        if hw >= 2.50 - 1e-12:
            assert qc.ap_spread_mm == pytest.approx(20.0, abs=1e-11)
        if prev_ap >= 0.0:
            assert qc.ap_spread_mm >= prev_ap - 1e-12
            assert qc.ap_spread_mm - prev_ap < 0.25
        prev_ap = qc.ap_spread_mm

    # (d) 2000 random 0.05 mm perturbations including narrow arches crossing r/a = 0.25: ZERO jumps > 1.0 mm!
    rng = np.random.default_rng(21084)
    thr_rand = _default_thresholds()
    for trial in range(2000):
        n = int(rng.choice([4, 5, 6]))
        half_span = float(rng.uniform(1.5, 22.0))
        rs = rng.uniform(-half_span, half_span, size=n)
        as_ = rng.uniform(0.0, 30.0, size=n)
        s1 = tuple(_ra_site(f"S{k}", float(rs[k]), float(as_[k])) for k in range(n))
        ends = (
            _ra_end(float(np.min(rs)) - 5.0, float(as_[int(np.argmin(rs))]) - 5.0),
            _ra_end(float(np.max(rs)) + 5.0, float(as_[int(np.argmax(rs))]) - 5.0),
        )
        q1 = evaluate_full_arch_ap_spread_qc(
            s1, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=ends, thresholds=thr_rand
        )
        delta = rng.normal(size=(n, 2))
        delta = delta / np.linalg.norm(delta) * 0.05
        s2 = tuple(_ra_site(f"S{k}", float(rs[k] + delta[k, 0]), float(as_[k] + delta[k, 1])) for k in range(n))
        q2 = evaluate_full_arch_ap_spread_qc(
            s2, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, cantilever_endpoints_lps=ends, thresholds=thr_rand
        )
        assert abs(q2.ap_spread_mm - q1.ap_spread_mm) < 1.0, (
            f"trial={trial} ap jump {q1.ap_spread_mm}->{q2.ap_spread_mm}"
        )
        assert abs(q2.max_cantilever_mm - q1.max_cantilever_mm) < 1.0, (
            f"trial={trial} cant jump {q1.max_cantilever_mm}->{q2.max_cantilever_mm}"
        )


def test_26_r4_p2_1r2_standalone_guard_dicom_hex_dates_ipa_smallcaps_vn_and_clean_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sites = _all_on_4_sites()
    thr = _default_thresholds()
    qc_ok = evaluate_full_arch_ap_spread_qc(
        sites, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
    )
    # Force standalone guard path (verify parity even when ivn.phi_f06_guard is absent).
    monkeypatch.setitem(sys.modules, "ivn.phi_f06_guard", None)

    r4_blocked = (
        # 8-hex DICOM tags
        "00100010",
        "(0010,0010)",
        "00401001",
        "00380010",
        "TAG_0008_0050",
        "(0020,000D)",
        # ISO / DMY / MDY calendar dates
        "SITE-1980-05-12",
        "12.05.1980",
        "05/28/1980",
        "1980_05_12",
        # Vietnamese PHI & F06
        "SoBenhAn_99",
        "so_ho_so_12",
        "S\u1ed5 b\u1ec7nh \u00e1n 99",
        "ty_trong_xuong",
        "t\u1ef7 tr\u1ecdng x\u01b0\u01a1ng",
        "t\u1ec9 tr\u1ecdng x\u01b0\u01a1ng",
        "m\u1ee9c x\u00e1m 850",
        # Interpunct / math dot / bullet / equals F06 & PHI
        "850 H\u22c5U",
        "850 H\u2022U",
        "850 H=U",
        "850 G\u22c5V",
        "G=V",
        "D\u22c52",
        "D=2",
        "D\u20222",
        "D\u22c5O\u22c5B",
        # GV score/value parity
        "GVscore4",
        "GV_score_4",
        "GVvalue850",
        # IPA / Phonetic small-caps spoofs
        "\u029c\u1d1c 850",
        "\u0262\u1d20 850",
        "\u1d052",
        "\u1d18\u1d00\u1d1b\u026a\u1d07\u0274\u1d1b",
        "\u1d05.\u1d0f.\u0299",
    )
    for bad in r4_blocked:
        with pytest.raises(ApSpreadQCError) as e1:
            ArchImplantSite(bad, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        assert bad not in str(e1.value) and e1.value.__cause__ is None

        with pytest.raises(ApSpreadStepError) as e2:
            full_arch_ap_spread_diagnostics(qc_ok, case_tag=bad)
        assert bad not in str(e2.value) and e2.value.__cause__ is None

    # Clean Vietnamese & technical allowlist MUST STILL PASS (incl. "Hàm dưới: răng 46")
    clean_r4 = (
        "H\u00e0m d\u01b0\u1edbi: r\u0103ng 46",
        "H\u00e0m tr\u00ean: r\u0103ng 16",
        "IMP-46",
        "Site-11.A",
        "QUAD-1",
        "thu_1",
        "chu_1",
        "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh",
        "\u0111\u1ed9_nghi\u00eang_30",
        "v\u1ecb_tr\u00ed_36",
        "m\u00e1ng_h\u01b0\u1edbng_d\u1eabn",
        "ca_m\u1eabu_1",
        "exam_1",
        "3D",
        "adobe",
    )
    for ok_lbl in clean_r4:
        s = ArchImplantSite(ok_lbl, (-8.0, -10.0, 0.0), (0.0, 0.0, -1.0))
        assert s.site_id == ok_lbl
        diag = full_arch_ap_spread_diagnostics(qc_ok, case_tag=ok_lbl)
        assert diag["case_tag"] == ok_lbl


# ---------------------------------------------------------------------------
# 11. R5 Regression Suite — Closing AUDIT-V2108R3 (P1-1R3 & P2-1R3)
# ---------------------------------------------------------------------------


def test_27_r5_p1_1r3_oblique_and_horizontal_collinear_fulcrum_tilt_50x_se3_invariance() -> None:
    def _ra_site(
        sid: str, r: float, a: float, *, tilt_deg: float = 0.0, flagged: bool = False
    ) -> ArchImplantSite:
        rad = math.radians(tilt_deg)
        axis = (0.0, math.sin(rad), -math.cos(rad))
        return ArchImplantSite(sid, (-r, -a, 0.0), axis, is_distal_tilted=flagged)

    def _ra_end(r: float, a: float) -> Tuple[float, float, float]:
        return (-r, -a, 0.0)

    occ0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ant0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    thr = _default_thresholds()

    # (a) Exact AUDIT-V2108R3 [P1-1R3] repro: 4-imp [(-18,0), (0,3), (18,6), (0,20)], tilts [0, 60, 0, 0],
    #     endpoints [(-20,-4), (20,2)], max_distal_tilt_deg=45.0 -> origin & 50/50 SE(3) 1000 mm MUST FAIL (60.0 deg)
    oblique_4 = (
        _ra_site("M-R", -18.0, 0.0, tilt_deg=0.0),
        _ra_site("M-MID", 0.0, 3.0, tilt_deg=60.0),
        _ra_site("M-L", 18.0, 6.0, tilt_deg=0.0),
        _ra_site("ANT", 0.0, 20.0, tilt_deg=0.0),
    )
    ends_oblique = (_ra_end(-20.0, -4.0), _ra_end(20.0, 2.0))
    ref = evaluate_full_arch_ap_spread_qc(
        oblique_4,
        occlusal_axis_lps=occ0,
        anterior_dir_lps=ant0,
        cantilever_endpoints_lps=ends_oblique,
        thresholds=thr,
    )
    assert ref.status == "FAIL"
    assert "DISTAL_TILT_EXCEEDED" in ref.failure_reasons
    assert ref.max_distal_tilt_deg == pytest.approx(60.0, abs=1e-11)
    assert full_arch_ap_spread_diagnostics(ref)["status"] == "FAIL"

    for perm in itertools.permutations(oblique_4):
        got_perm = evaluate_full_arch_ap_spread_qc(
            perm,
            occlusal_axis_lps=occ0,
            anterior_dir_lps=ant0,
            cantilever_endpoints_lps=ends_oblique,
            thresholds=thr,
        )
        assert got_perm == ref

    for seed in range(27001, 27051):
        rot, trans = _random_se3_1000mm(seed)
        got = evaluate_full_arch_ap_spread_qc(
            tuple(_transform_site(s, rot, trans) for s in oblique_4),
            occlusal_axis_lps=rot @ occ0,
            anterior_dir_lps=rot @ ant0,
            cantilever_endpoints_lps=tuple(tuple(float(c) for c in (rot @ np.array(e) + trans)) for e in ends_oblique),
            thresholds=thr,
        )
        assert got.status == "FAIL", f"Oblique collinear fulcrum false-PASSED on seed={seed}: {got}"
        assert "DISTAL_TILT_EXCEEDED" in got.failure_reasons
        assert abs(got.max_distal_tilt_deg - 60.0) < 1e-11
        assert abs(got.ap_spread_mm - ref.ap_spread_mm) < 1e-11
        assert abs(got.max_cantilever_mm - ref.max_cantilever_mm) < 1e-11
        assert full_arch_ap_spread_diagnostics(got)["status"] == "FAIL"

    # (b) 5-point oblique posterior chord + horizontal collinear posterior chord (bilateral & narrow unilateral)
    multi_chords = (
        (
            (
                _ra_site("S1", -18.0, 0.0),
                _ra_site("S2", -9.0, 2.5),
                _ra_site("S3", 0.0, 5.0, tilt_deg=60.0),
                _ra_site("S4", 9.0, 7.5),
                _ra_site("S5", 18.0, 10.0),
                _ra_site("ANT", 0.0, 24.0),
            ),
            thr,
        ),
        (
            (
                _ra_site("S1", -18.0, 0.0),
                _ra_site("S2", 0.0, 0.0, tilt_deg=60.0),
                _ra_site("S3", 18.0, 0.0),
                _ra_site("ANT", 0.0, 20.0),
            ),
            thr,
        ),
        (
            (
                _ra_site("S1", -2.0, 0.0),
                _ra_site("S2", 0.0, 0.0, tilt_deg=60.0),
                _ra_site("S3", 2.0, 0.0),
                _ra_site("ANT", 0.0, 40.0),
            ),
            ApSpreadThresholds(10.0, 1.0, 15.0, 10.0, 45.0, 1.0),
        ),
    )
    for idx_case, (sites_c, thr_c) in enumerate(multi_chords):
        ref_c = evaluate_full_arch_ap_spread_qc(
            sites_c, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, thresholds=thr_c
        )
        assert ref_c.status == "FAIL" and "DISTAL_TILT_EXCEEDED" in ref_c.failure_reasons
        assert ref_c.max_distal_tilt_deg == pytest.approx(60.0, abs=1e-11)
        for seed in range(27101 + 50 * idx_case, 27151 + 50 * idx_case):
            rot, trans = _random_se3_1000mm(seed)
            got_c = evaluate_full_arch_ap_spread_qc(
                tuple(_transform_site(s, rot, trans) for s in sites_c),
                occlusal_axis_lps=rot @ occ0,
                anterior_dir_lps=rot @ ant0,
                thresholds=thr_c,
            )
            assert got_c.status == "FAIL" and "DISTAL_TILT_EXCEEDED" in got_c.failure_reasons
            assert abs(got_c.max_distal_tilt_deg - 60.0) < 1e-11
            assert full_arch_ap_spread_diagnostics(got_c)["status"] == "FAIL"

    # (c) Inverse non-fulcrum checks stay 50/50 PASS (0.0 deg) across SE(3) 1000 mm
    non_fulcrum_cases = (
        (
            _ra_site("M-R", -18.0, 0.0, tilt_deg=0.0),
            _ra_site("PM-R", -18.0, 10.0, tilt_deg=60.0),
            _ra_site("ANT-R", -8.0, 20.0),
            _ra_site("ANT-L", 8.0, 20.0),
            _ra_site("M-L", 18.0, 0.0),
        ),
        (
            _ra_site("ANT-L", -15.0, 4.9, tilt_deg=60.0),
            _ra_site("POST", 0.0, -10.0, tilt_deg=0.0),
            _ra_site("ANT-R", 15.0, 5.0, tilt_deg=0.0),
        ),
    )
    thr_nf = ApSpreadThresholds(10.0, 1.0, 15.0, 100.0, 45.0, 3.0)
    for idx_nf, sites_nf in enumerate(non_fulcrum_cases):
        ref_nf = evaluate_full_arch_ap_spread_qc(
            sites_nf, occlusal_axis_lps=occ0, anterior_dir_lps=ant0, thresholds=thr_nf
        )
        assert ref_nf.status == "PASS" and ref_nf.max_distal_tilt_deg == pytest.approx(0.0, abs=1e-11)
        for seed in range(27301 + 50 * idx_nf, 27351 + 50 * idx_nf):
            rot, trans = _random_se3_1000mm(seed)
            got_nf = evaluate_full_arch_ap_spread_qc(
                tuple(_transform_site(s, rot, trans) for s in sites_nf),
                occlusal_axis_lps=rot @ occ0,
                anterior_dir_lps=rot @ ant0,
                thresholds=thr_nf,
            )
            assert got_nf.status == "PASS"
            assert got_nf.max_distal_tilt_deg == pytest.approx(0.0, abs=1e-11)


def test_28_r5_p2_1r3_standalone_guard_compact_raw_and_stat_prefix_f06_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sites = _all_on_4_sites()
    thr = _default_thresholds()
    qc_ok = evaluate_full_arch_ap_spread_qc(
        sites, occlusal_axis_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), thresholds=thr
    )
    monkeypatch.setitem(sys.modules, "ivn.phi_f06_guard", None)

    r5_blocked = (
        "HUraw",
        "GVraw",
        "huraw",
        "gvraw",
        "HU_raw",
        "GV_raw",
        "SITEhuraw",
        "SITEgvraw",
        "850HUraw",
        "GVraw850",
        "rawhu",
        "rawgv",
        "meanhu",
        "meangv",
        "minhu",
        "mingv",
        "maxhu",
        "maxgv",
        "avghu",
        "avggv",
        "stdhu",
        "stdgv",
        "medhu",
        "medgv",
        "medianhu",
        "mediangv",
        "valhu",
        "valgv",
        "valuehu",
        "valuegv",
        "calhu",
        "calgv",
        "bonehu",
        "bonegv",
        "scorehu",
        "scoregv",
        "\u029c\u1d1craw",
        "\u0262\u1d20raw",
        "mean\u029c\u1d1c",
        "max\u0262\u1d20",
    )
    for bad in r5_blocked:
        with pytest.raises(ApSpreadQCError) as e1:
            ArchImplantSite(bad, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        assert bad not in str(e1.value) and e1.value.__cause__ is None

        with pytest.raises(ApSpreadQCError) as e2:
            evaluate_full_arch_ap_spread_qc(
                sites,
                occlusal_axis_lps=(0.0, 0.0, 1.0),
                anterior_dir_lps=(0.0, -1.0, 0.0),
                thresholds=thr,
                case_tag=bad,
            )
        assert bad not in str(e2.value) and e2.value.__cause__ is None

        with pytest.raises(ApSpreadStepError) as e3:
            full_arch_ap_spread_diagnostics(qc_ok, case_tag=bad)
        assert bad not in str(e3.value) and e3.value.__cause__ is None

    clean_r5 = (
        "H\u00e0m d\u01b0\u1edbi: r\u0103ng 46",
        "H\u00e0m tr\u00ean: r\u0103ng 16",
        "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh",
        "thu_1",
        "chu_1",
        "thu_nghiem_1",
        "chu_vi_1",
        "\u0111\u1ed9_nghi\u00eang_30",
        "v\u1ecb_tr\u00ed_36",
        "m\u00e1ng_h\u01b0\u1edbng_d\u1eabn",
        "ca_m\u1eabu_1",
        "exam_1",
        "record",
        "coord",
        "accord",
        "adobe",
        "3D",
        "IMP-46",
        "Site-11.A",
        "QUAD-1",
    )
    for ok_lbl in clean_r5:
        s = ArchImplantSite(ok_lbl, (-8.0, -10.0, 0.0), (0.0, 0.0, -1.0))
        assert s.site_id == ok_lbl
        diag = full_arch_ap_spread_diagnostics(qc_ok, case_tag=ok_lbl)
        assert diag["case_tag"] == ok_lbl



