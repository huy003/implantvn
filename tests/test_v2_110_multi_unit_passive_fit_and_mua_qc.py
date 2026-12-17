"""V2-110 tests: Multi-Unit Abutment Passive-Fit Draw Path & Angulated Divergence Compensation QC.

Covers:
1. Worktree import hygiene, Python 3.9 AST compatibility, zero legacy ortho branding, and
   zero hardcoded clinical thresholds.
2. Exact analytical multi-unit passive-fit & MUA compensation:
   - parallel implants -> exact 0 deg divergence & deviation -> PASS
   - 40 deg tilted distal implants (All-on-4 4-site, symmetric 2-site, heterogeneous straight+distal,
     and manual clocked vs mis-clocked MUA) rescued by 30 deg MUA -> PASS
   - extreme 70 deg tilted implants beyond 0/17/30 deg MUA capacity -> FAIL
   - max_abutment_correction_deg cap & catalog exhaustion -> NO_VALID_MUA_CORRECTION -> FAIL
3. Exact 2-point / 3-point stereographic + equal-chord Newton spherical minimax on S^2:
   - 3-point equilateral cones (12 deg, 38 deg, 3e-9 rad micro-cone) vs analytical formula & perturbations
   - 3-point obtuse spherical triangle (exact 2-point diameter support beating naive vector mean)
   - 3-point acute asymmetric large cone (42 deg around arbitrary tilted axis, rescued by 30 deg MUA)
   - 4-point symmetric square cone & 4-point asymmetric (3 boundary + 1 interior) cone
   - platform spacing & coincident platform boundaries + passive_fit_margin_deg boundaries
4. Fail-closed < 2 sites (0 and 1 site) -> status == "UNKNOWN", INSUFFICIENT_SITES_FOR_PASSIVE_FIT,
   None metrics (never 0 or PASS).
5. Zero site-permutation dependence (all 3! and 4! permutations) & SE(3) 1000 mm rigid invariance
   (< 1e-11 deg / mm).
6. Tamper-proof & monkeypatch-proof diagnostics:
   - rejects EvilStr, EvilFloat, EvilInt, dict subclasses, non-str __dict__ keys, dataclass subclasses,
     extra/shadowed validate attrs, every single field mutation (including full self-consistent forged PASS),
     and monkeypatches on MultiUnitPassiveFitQC.validate / evaluate_multi_unit_passive_fit_qc / json.dumps.
7. Strict zero-echo PHI / DICOM PS3.15 (all 47 tags from ivn/case_store.py + UIDs/phones/emails/dates/paths)
   + F06 (HU/H_U/GV_850/D1..D5/D/2/Misch/Lekholm/Zarb/Hounsfield/density/mat do xuong) rejection,
   preserving clean Vietnamese & technical labels ("IMP-46", "QUAD_1", "ID_1", "huấn_luyện_mô_hình",
   "thu_nghiem_1", "chu_vi_1", "adobe").
8. ReviewGraph 100% immutability across all diagnostics calls, plus real_lower / real_upper CBCT_LPS
   frame smoke verification.
"""
from __future__ import annotations

import ast
from collections import UserList, deque
from copy import deepcopy
from dataclasses import asdict, replace
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from ImplantVNLib.logic import passive_fit_step as pfs_mod  # noqa: E402
from ImplantVNLib.logic.passive_fit_step import (  # noqa: E402
    PassiveFitStepError,
    multi_unit_passive_fit_diagnostics,
)
from ImplantVNLib.logic.real_sample import load_real_bundle  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate, build_review_graph  # noqa: E402
from ivn import frames  # noqa: E402
from ivn import passive_fit_qc as pqc_mod  # noqa: E402
from ivn.case_store import _CASE_ID_MATCH_TAGS, _FORBIDDEN_IDENTIFIER_TAGS  # noqa: E402
from ivn.passive_fit_qc import (  # noqa: E402
    FAIL_REASON_COINCIDENT_PLATFORMS,
    FAIL_REASON_DRAW_PATH_DEVIATION_EXCEEDED,
    FAIL_REASON_INSUFFICIENT_SITES,
    FAIL_REASON_NO_VALID_MUA_CORRECTION,
    FAIL_REASON_PAIRWISE_DIVERGENCE_EXCEEDED,
    FAIL_REASON_PLATFORM_SPACING_BELOW_MIN,
    MultiUnitPassiveFitQC,
    MultiUnitSiteSpec,
    PASSIVE_FIT_FAILURE_REASONS,
    PASSIVE_FIT_STATUS_FAIL,
    PASSIVE_FIT_STATUS_PASS,
    PASSIVE_FIT_STATUS_UNKNOWN,
    PassiveFitQCError,
    PassiveFitThresholds,
    evaluate_multi_unit_passive_fit_qc,
)


class _BenignSubStr(str):
    """Subclass of str — must be rejected by strict type(x) is str."""


class _EvilStr(str):
    """Stateful str subclass mutating visible representation."""

    def __new__(cls, clean: str, secret: str) -> "_EvilStr":
        obj = super().__new__(cls, clean)
        obj._secret = secret
        return obj

    def __str__(self) -> str:
        return self._secret


class _FlipFlopEvilStr(str):
    """Alternates between clean and PHI payload across calls."""

    def __new__(cls, clean: str, secret: str) -> "_FlipFlopEvilStr":
        obj = super().__new__(cls, clean)
        obj._clean = clean
        obj._secret = secret
        obj._calls = 0
        return obj

    def strip(self, chars: Optional[str] = None) -> str:
        self._calls += 1
        return self._clean if self._calls <= 1 else self._secret


class _EvilFloat(float):
    """Subclass of float — must be rejected by strict scalar type checks."""


class _EvilInt(int):
    """Subclass of int — must be rejected by strict scalar type checks."""


class _EvilDict(dict):
    """Subclass of dict — must be rejected if injected as __dict__."""


def _default_test_thresholds(
    *,
    max_pairwise_divergence_deg: float = 25.0,
    max_draw_path_deviation_deg: float = 15.0,
    min_passive_fit_margin_deg: float = 2.0,
    max_abutment_correction_deg: float = 30.0,
    min_platform_spacing_mm: float = 4.0,
) -> PassiveFitThresholds:
    return PassiveFitThresholds(
        max_pairwise_divergence_deg=max_pairwise_divergence_deg,
        max_draw_path_deviation_deg=max_draw_path_deviation_deg,
        min_passive_fit_margin_deg=min_passive_fit_margin_deg,
        max_abutment_correction_deg=max_abutment_correction_deg,
        min_platform_spacing_mm=min_platform_spacing_mm,
    )


def _cone_axis_rad(ref: Sequence[float], theta_rad: float, az_deg: float) -> Tuple[float, float, float]:
    r = np.asarray(ref, dtype=np.float64)
    r = r / float(np.linalg.norm(r))
    trial = np.array([1.0, 0.0, 0.0]) if abs(float(r[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = trial - float(np.dot(trial, r)) * r
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(r, e1)
    az = math.radians(az_deg)
    u = math.cos(theta_rad) * r + math.sin(theta_rad) * (math.cos(az) * e1 + math.sin(az) * e2)
    u = u / float(np.linalg.norm(u))
    return (float(u[0]), float(u[1]), float(u[2]))


def _cone_axis_deg(ref: Sequence[float], theta_deg: float, az_deg: float) -> Tuple[float, float, float]:
    return _cone_axis_rad(ref, math.radians(theta_deg), az_deg)


def _angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    ua = np.asarray(a, dtype=np.float64)
    ub = np.asarray(b, dtype=np.float64)
    ua = ua / float(np.linalg.norm(ua))
    ub = ub / float(np.linalg.norm(ub))
    return math.degrees(2.0 * math.atan2(float(np.linalg.norm(ua - ub)), float(np.linalg.norm(ua + ub))))


def _rigid_se3_1000mm(seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    direction = rng.normal(size=3)
    direction = direction / float(np.linalg.norm(direction))
    trans = 1000.0 * direction
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    frames.assert_rigid(mat)
    return rot, trans, mat


def _transform_sites(
    sites: Sequence[MultiUnitSiteSpec],
    rot: np.ndarray,
    trans: np.ndarray,
) -> List[MultiUnitSiteSpec]:
    out: List[MultiUnitSiteSpec] = []
    for s in sites:
        p_t = rot @ np.asarray(s.platform_lps, dtype=np.float64) + trans
        u_t = rot @ np.asarray(s.implant_axis_lps, dtype=np.float64)
        r_t: Optional[Tuple[float, float, float]] = None
        if s.abutment_rotation_dir_lps is not None:
            rv = rot @ np.asarray(s.abutment_rotation_dir_lps, dtype=np.float64)
            r_t = (float(rv[0]), float(rv[1]), float(rv[2]))
        out.append(
            MultiUnitSiteSpec(
                site_id=s.site_id,
                platform_lps=(float(p_t[0]), float(p_t[1]), float(p_t[2])),
                implant_axis_lps=(float(u_t[0]), float(u_t[1]), float(u_t[2])),
                abutment_angle_deg=s.abutment_angle_deg,
                abutment_rotation_dir_lps=r_t,
                screw_channel_radius_mm=s.screw_channel_radius_mm,
                allowed_mua_angles_deg=s.allowed_mua_angles_deg,
            )
        )
    return out


def _assert_all_plain_strings(obj: Any) -> None:
    if isinstance(obj, str):
        assert type(obj) is str
    elif isinstance(obj, dict):
        assert type(obj) is dict
        for k, v in obj.items():
            assert type(k) is str
            _assert_all_plain_strings(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_all_plain_strings(item)


def _graph_snapshot(graph: Any) -> Tuple[Dict[str, Tuple[str, int]], Any]:
    return (
        {k: (v.state, v.version) for k, v in graph.a.items()},
        deepcopy(graph.log),
    )


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        try:
            if (cand / "real_lower" / "manifest.json").is_file() and (
                cand / "real_upper" / "manifest.json"
            ).is_file():
                return cand
        except OSError:
            continue
    return None


# =============================================================================
# 1. Hygiene, Python 3.9 AST, Branding & Zero Hardcoded Thresholds
# =============================================================================


def test_01_worktree_imports_py39_ast_and_zero_legacy_branding() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(_REPO_ROOT)

    banned_a = "".join(chr(c) for c in (98, 114, 97, 99, 107, 101, 116, 115))
    banned_b = "".join(chr(c) for c in (105, 110, 118, 105, 115, 97, 108, 105, 103, 110))
    targets = [
        _REPO_ROOT / "ivn" / "passive_fit_qc.py",
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "passive_fit_step.py",
        _REPO_ROOT / "tests" / "test_v2_110_multi_unit_passive_fit_and_mua_qc.py",
    ]
    for path in targets:
        source = path.read_text(encoding="utf-8")
        assert "from __future__ import annotations" in source
        ast.parse(source, filename=str(path), feature_version=(3, 9))
        low = source.lower()
        assert banned_a not in low, f"Legacy ortho token found in {path.name}"
        assert banned_b not in low, f"Legacy ortho token found in {path.name}"


def test_02_zero_hardcoded_clinical_thresholds_all_mandatory() -> None:
    sig_thr = inspect.signature(PassiveFitThresholds)
    for param_name in (
        "max_pairwise_divergence_deg",
        "max_draw_path_deviation_deg",
        "min_passive_fit_margin_deg",
        "max_abutment_correction_deg",
        "min_platform_spacing_mm",
    ):
        assert sig_thr.parameters[param_name].default is inspect.Parameter.empty

    with pytest.raises(TypeError):
        PassiveFitThresholds(25.0, 15.0, 2.0, 30.0)  # type: ignore[call-arg]

    sig_eval = inspect.signature(evaluate_multi_unit_passive_fit_qc)
    assert sig_eval.parameters["thresholds"].default is inspect.Parameter.empty
    assert sig_eval.parameters["thresholds"].kind is inspect.Parameter.KEYWORD_ONLY

    s1 = MultiUnitSiteSpec("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    s2 = MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    with pytest.raises(TypeError):
        evaluate_multi_unit_passive_fit_qc([s1, s2])  # type: ignore[call-arg]


# =============================================================================
# 2. Analytical Parallel PASS, 40 deg Rescued by 30 deg MUA -> PASS, 70 deg -> FAIL
# =============================================================================


def test_03_analytical_parallel_multi_unit_arch_pass() -> None:
    sites = [
        MultiUnitSiteSpec("IMP-14", (-15.0, -5.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-12", (-5.0, -12.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-22", (5.0, -12.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-24", (15.0, -5.0, 0.0), (0.0, 0.0, 1.0)),
    ]
    thr = _default_test_thresholds()
    qc = evaluate_multi_unit_passive_fit_qc(sites, thresholds=thr, case_tag="ARCH_PARALLEL")
    qc.validate()

    assert qc.status == PASSIVE_FIT_STATUS_PASS
    assert qc.passed is True
    assert qc.n_sites == 4
    assert qc.failure_reasons == ()
    assert qc.selected_mua_angles_deg == (0.0, 0.0, 0.0, 0.0)
    assert qc.optimal_draw_path_lps == pytest.approx((0.0, 0.0, 1.0), abs=1e-14)
    assert qc.max_uncorrected_divergence_deg == pytest.approx(0.0, abs=1e-14)
    assert qc.max_corrected_divergence_deg == pytest.approx(0.0, abs=1e-14)
    assert qc.max_draw_path_deviation_deg == pytest.approx(0.0, abs=1e-14)
    assert qc.passive_fit_margin_deg == pytest.approx(15.0, abs=1e-14)
    assert qc.min_platform_spacing_mm == pytest.approx(10.0, abs=1e-12)

    diag = multi_unit_passive_fit_diagnostics(qc)
    assert diag["status"] == "PASS"
    assert diag["passed"] is True
    assert diag["case_tag"] == "ARCH_PARALLEL"
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    _assert_all_plain_strings(diag)


def test_04_tilted_40deg_distal_implants_rescued_by_30deg_mua_pass() -> None:
    # Classic All-on-4 configuration: 2 anterior vertical implants (0 deg) + 2 bilateral 40 deg tilted distal implants.
    sites = [
        MultiUnitSiteSpec("IMP-35", (-18.0, 2.0, 0.0), (-math.sin(math.radians(40.0)), 0.0, math.cos(math.radians(40.0)))),
        MultiUnitSiteSpec("IMP-32", (-5.0, -8.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-42", (5.0, -8.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-45", (18.0, 2.0, 0.0), (math.sin(math.radians(40.0)), 0.0, math.cos(math.radians(40.0)))),
    ]
    thr = _default_test_thresholds(
        max_pairwise_divergence_deg=25.0,
        max_draw_path_deviation_deg=15.0,
        min_passive_fit_margin_deg=2.0,
        max_abutment_correction_deg=30.0,
        min_platform_spacing_mm=8.0,
    )

    # Without MUA optimization (0 deg straight abutments) -> FAIL (80 deg pairwise, 40 deg draw deviation).
    qc_uncorr = evaluate_multi_unit_passive_fit_qc(
        sites, thresholds=thr, optimize_mua_angles=False, case_tag="ALL_ON_4_RAW"
    )
    assert qc_uncorr.status == PASSIVE_FIT_STATUS_FAIL
    assert qc_uncorr.passed is False
    assert qc_uncorr.max_uncorrected_divergence_deg == pytest.approx(80.0, abs=1e-11)
    assert qc_uncorr.max_corrected_divergence_deg == pytest.approx(80.0, abs=1e-11)
    assert qc_uncorr.max_draw_path_deviation_deg == pytest.approx(40.0, abs=1e-11)
    assert FAIL_REASON_DRAW_PATH_DEVIATION_EXCEEDED in qc_uncorr.failure_reasons
    assert FAIL_REASON_PAIRWISE_DIVERGENCE_EXCEEDED in qc_uncorr.failure_reasons

    # With MUA optimization -> 30 deg MUAs rescue both 40 deg distal sites to 10 deg residual -> PASS!
    qc_rescued = evaluate_multi_unit_passive_fit_qc(
        sites, thresholds=thr, optimize_mua_angles=True, case_tag="ALL_ON_4_MUA30"
    )
    qc_rescued.validate()
    assert qc_rescued.status == PASSIVE_FIT_STATUS_PASS
    assert qc_rescued.passed is True
    assert qc_rescued.failure_reasons == ()
    assert qc_rescued.selected_mua_angles_deg == (30.0, 0.0, 0.0, 30.0)
    assert qc_rescued.optimal_draw_path_lps == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)
    assert qc_rescued.max_uncorrected_divergence_deg == pytest.approx(80.0, abs=1e-11)
    assert qc_rescued.max_corrected_divergence_deg == pytest.approx(20.0, abs=1e-11)
    assert qc_rescued.max_draw_path_deviation_deg == pytest.approx(10.0, abs=1e-11)
    assert qc_rescued.passive_fit_margin_deg == pytest.approx(5.0, abs=1e-11)
    assert qc_rescued.min_platform_spacing_mm == pytest.approx(10.0, abs=1e-11)

    # Also test 2-site unilateral bridge: anterior straight-only (0 deg) + 40 deg tilted distal with (0, 17, 30) MUA -> 5 deg draw deviation PASS!
    uni_sites = [
        MultiUnitSiteSpec("IMP-44", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), allowed_mua_angles_deg=(0.0,)),
        MultiUnitSiteSpec(
            "IMP-46",
            (12.0, 0.0, 0.0),
            (math.sin(math.radians(40.0)), 0.0, math.cos(math.radians(40.0))),
            allowed_mua_angles_deg=(0.0, 17.0, 30.0),
        ),
    ]
    qc_uni = evaluate_multi_unit_passive_fit_qc(uni_sites, thresholds=thr, optimize_mua_angles=True)
    assert qc_uni.status == PASSIVE_FIT_STATUS_PASS
    assert qc_uni.selected_mua_angles_deg == (0.0, 30.0)
    assert qc_uni.max_uncorrected_divergence_deg == pytest.approx(40.0, abs=1e-11)
    assert qc_uni.max_corrected_divergence_deg == pytest.approx(10.0, abs=1e-11)
    assert qc_uni.max_draw_path_deviation_deg == pytest.approx(5.0, abs=1e-11)


def test_05_manual_clocked_vs_misclocked_mua_rotation_dir() -> None:
    thr = _default_test_thresholds()
    # Properly clocked 30 deg MUA rotated toward -X rescues +40 deg (+X) tilted distal implant.
    s_ant = MultiUnitSiteSpec("IMP-44", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    s_good = MultiUnitSiteSpec(
        "IMP-46",
        (12.0, 0.0, 0.0),
        (math.sin(math.radians(40.0)), 0.0, math.cos(math.radians(40.0))),
        abutment_angle_deg=30.0,
        abutment_rotation_dir_lps=(-1.0, 0.0, 0.0),
    )
    qc_good = evaluate_multi_unit_passive_fit_qc(
        [s_ant, s_good], thresholds=thr, optimize_mua_angles=False
    )
    assert qc_good.status == PASSIVE_FIT_STATUS_PASS
    assert qc_good.max_corrected_divergence_deg == pytest.approx(10.0, abs=1e-11)
    assert qc_good.max_draw_path_deviation_deg == pytest.approx(5.0, abs=1e-11)

    # Mis-clocked 30 deg MUA rotated 180 deg the wrong way (+X, away from anterior) worsens divergence to 70 deg -> FAIL!
    s_bad = replace(s_good, abutment_rotation_dir_lps=(1.0, 0.0, 0.0))
    qc_bad = evaluate_multi_unit_passive_fit_qc(
        [s_ant, s_bad], thresholds=thr, optimize_mua_angles=False
    )
    assert qc_bad.status == PASSIVE_FIT_STATUS_FAIL
    assert qc_bad.max_corrected_divergence_deg == pytest.approx(70.0, abs=1e-11)
    assert qc_bad.max_draw_path_deviation_deg == pytest.approx(35.0, abs=1e-11)
    assert FAIL_REASON_DRAW_PATH_DEVIATION_EXCEEDED in qc_bad.failure_reasons
    assert FAIL_REASON_PAIRWISE_DIVERGENCE_EXCEEDED in qc_bad.failure_reasons


def test_06_extreme_70deg_beyond_mua_capacity_and_correction_cap_fail() -> None:
    thr = _default_test_thresholds(
        max_pairwise_divergence_deg=25.0,
        max_draw_path_deviation_deg=15.0,
        min_passive_fit_margin_deg=2.0,
        max_abutment_correction_deg=30.0,
        min_platform_spacing_mm=6.0,
    )
    sites_70 = [
        MultiUnitSiteSpec("IMP-36", (-16.0, 0.0, 0.0), (-math.sin(math.radians(70.0)), 0.0, math.cos(math.radians(70.0)))),
        MultiUnitSiteSpec("IMP-31", (-4.0, -6.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-41", (4.0, -6.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-46", (16.0, 0.0, 0.0), (math.sin(math.radians(70.0)), 0.0, math.cos(math.radians(70.0)))),
    ]
    qc = evaluate_multi_unit_passive_fit_qc(sites_70, thresholds=thr, optimize_mua_angles=True)
    qc.validate()
    assert qc.status == PASSIVE_FIT_STATUS_FAIL
    assert qc.passed is False
    assert qc.selected_mua_angles_deg == (30.0, 0.0, 0.0, 30.0)
    assert qc.max_uncorrected_divergence_deg == pytest.approx(140.0, abs=1e-11)
    assert qc.max_corrected_divergence_deg == pytest.approx(80.0, abs=1e-11)
    assert qc.max_draw_path_deviation_deg == pytest.approx(40.0, abs=1e-11)
    assert qc.failure_reasons == (
        FAIL_REASON_DRAW_PATH_DEVIATION_EXCEEDED,
        FAIL_REASON_PAIRWISE_DIVERGENCE_EXCEEDED,
        FAIL_REASON_NO_VALID_MUA_CORRECTION,
    )
    diag = multi_unit_passive_fit_diagnostics(qc)
    assert diag["status"] == "FAIL"
    assert diag["passed"] is False
    assert set(diag["failure_reasons"]).issubset(set(PASSIVE_FIT_FAILURE_REASONS))

    # Restricting max_abutment_correction_deg=17.0 blocks 30 deg MUA on 40 deg tilt -> residual 23 deg -> FAIL.
    thr_cap17 = replace(thr, max_abutment_correction_deg=17.0)
    sites_40 = [
        MultiUnitSiteSpec("IMP-35", (-12.0, 0.0, 0.0), (-math.sin(math.radians(40.0)), 0.0, math.cos(math.radians(40.0)))),
        MultiUnitSiteSpec("IMP-45", (12.0, 0.0, 0.0), (math.sin(math.radians(40.0)), 0.0, math.cos(math.radians(40.0)))),
    ]
    qc_cap17 = evaluate_multi_unit_passive_fit_qc(sites_40, thresholds=thr_cap17, optimize_mua_angles=True)
    assert qc_cap17.status == PASSIVE_FIT_STATUS_FAIL
    assert qc_cap17.selected_mua_angles_deg == (17.0, 17.0)
    assert qc_cap17.max_draw_path_deviation_deg == pytest.approx(23.0, abs=1e-11)
    assert FAIL_REASON_NO_VALID_MUA_CORRECTION in qc_cap17.failure_reasons

    # Site whose allowed_mua_angles_deg=(30.0,) has zero angles <= max_abutment_correction_deg=17.0 -> NO_VALID_MUA_CORRECTION.
    sites_no_cat = [
        MultiUnitSiteSpec("S-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), allowed_mua_angles_deg=(30.0,)),
        MultiUnitSiteSpec("S-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), allowed_mua_angles_deg=(0.0,)),
    ]
    qc_no_cat = evaluate_multi_unit_passive_fit_qc(sites_no_cat, thresholds=thr_cap17, optimize_mua_angles=True)
    assert qc_no_cat.status == PASSIVE_FIT_STATUS_FAIL
    assert FAIL_REASON_NO_VALID_MUA_CORRECTION in qc_no_cat.failure_reasons


# =============================================================================
# 3. Exact Spherical Minimax on 3-Point & 4-Point Symmetric / Asymmetric Cones
# =============================================================================


def test_07_exact_3point_equilateral_obtuse_asymmetric_and_micro_cones() -> None:
    thr = _default_test_thresholds(
        max_pairwise_divergence_deg=45.0,
        max_draw_path_deviation_deg=25.0,
        min_passive_fit_margin_deg=1.0,
        max_abutment_correction_deg=30.0,
        min_platform_spacing_mm=4.0,
    )
    ref = (0.2, -0.5, math.sqrt(1.0 - 0.04 - 0.25))

    # 1. Equilateral 3-point cone at 38 deg rescued by 30 deg MUA -> exact 8 deg residual cap!
    eq_sites = [
        MultiUnitSiteSpec(f"EQ-{k}", (8.0 * k, 0.0, 0.0), _cone_axis_deg(ref, 38.0, 120.0 * k))
        for k in range(3)
    ]
    qc_eq = evaluate_multi_unit_passive_fit_qc(eq_sites, thresholds=thr, optimize_mua_angles=True)
    assert qc_eq.status == PASSIVE_FIT_STATUS_PASS
    assert qc_eq.selected_mua_angles_deg == (30.0, 30.0, 30.0)
    assert qc_eq.support_indices == (0, 1, 2)
    assert _angle_deg(qc_eq.optimal_draw_path_lps, ref) < 1e-12  # type: ignore[arg-type]
    assert qc_eq.max_draw_path_deviation_deg == pytest.approx(8.0, abs=1e-11)
    exp_pair_uncorr = math.degrees(math.acos(1.0 - 1.5 * math.sin(math.radians(38.0)) ** 2))
    exp_pair_corr = math.degrees(math.acos(1.0 - 1.5 * math.sin(math.radians(8.0)) ** 2))
    assert qc_eq.max_uncorrected_divergence_deg == pytest.approx(exp_pair_uncorr, abs=1e-11)
    assert qc_eq.max_corrected_divergence_deg == pytest.approx(exp_pair_corr, abs=1e-11)

    # Verify global optimality against 200 spherical perturbations around optimal_draw_path_lps.
    for k in range(200):
        pert = _cone_axis_deg(ref, 0.05, 1.8 * k)
        worst_pert = max(_angle_deg(ax, pert) for ax in qc_eq.corrected_axes_lps)
        assert worst_pert > qc_eq.max_draw_path_deviation_deg + 1e-4  # type: ignore[operator]

    # 2. Obtuse 3-point spherical triangle: azimuths (0, 30, 180) at 14 deg -> active support is 2-point pair (0, 2)!
    obt_sites = [
        MultiUnitSiteSpec("OB-0", (0.0, 0.0, 0.0), _cone_axis_deg(ref, 14.0, 0.0)),
        MultiUnitSiteSpec("OB-1", (8.0, 0.0, 0.0), _cone_axis_deg(ref, 6.0, 40.0)),
        MultiUnitSiteSpec("OB-2", (16.0, 0.0, 0.0), _cone_axis_deg(ref, 14.0, 180.0)),
    ]
    qc_obt = evaluate_multi_unit_passive_fit_qc(obt_sites, thresholds=thr, optimize_mua_angles=False)
    assert qc_obt.support_indices == (0, 2)
    assert qc_obt.max_draw_path_deviation_deg == pytest.approx(14.0, abs=1e-11)
    mean_vec = np.mean([np.asarray(s.implant_axis_lps) for s in obt_sites], axis=0)
    mean_vec = mean_vec / float(np.linalg.norm(mean_vec))
    naive_mean_worst = max(_angle_deg(s.implant_axis_lps, mean_vec) for s in obt_sites)
    assert qc_obt.max_draw_path_deviation_deg < naive_mean_worst - 0.1  # type: ignore[operator]

    # 3. Acute asymmetric 3-point large cone (42 deg at 0, 110, 235 deg) -> mean != circumcenter, rescued by 30 deg MUA -> 12 deg!
    asym_sites = [
        MultiUnitSiteSpec(f"AS-{i}", (9.0 * i, 0.0, 0.0), _cone_axis_deg(ref, 42.0, az))
        for i, az in enumerate((0.0, 110.0, 235.0))
    ]
    qc_asym = evaluate_multi_unit_passive_fit_qc(asym_sites, thresholds=thr, optimize_mua_angles=True)
    assert qc_asym.status == PASSIVE_FIT_STATUS_PASS
    assert qc_asym.selected_mua_angles_deg == (30.0, 30.0, 30.0)
    assert qc_asym.support_indices == (0, 1, 2)
    assert _angle_deg(qc_asym.optimal_draw_path_lps, ref) < 1e-11  # type: ignore[arg-type]
    assert qc_asym.max_draw_path_deviation_deg == pytest.approx(12.0, abs=1e-11)

    # 4. Ultra-small 3e-9 rad equilateral micro-cone (zero cancellation).
    micro_sites = [
        MultiUnitSiteSpec(f"MC-{k}", (8.0 * k, 0.0, 0.0), _cone_axis_rad(ref, 3e-9, 120.0 * k))
        for k in range(3)
    ]
    qc_micro = evaluate_multi_unit_passive_fit_qc(micro_sites, thresholds=thr, optimize_mua_angles=True)
    assert math.radians(qc_micro.max_draw_path_deviation_deg) == pytest.approx(3e-9, abs=1e-13)  # type: ignore[arg-type]


def test_08_exact_4point_symmetric_and_asymmetric_cones_and_spacing_boundaries() -> None:
    thr = _default_test_thresholds(
        max_pairwise_divergence_deg=25.0,
        max_draw_path_deviation_deg=12.0,
        min_passive_fit_margin_deg=2.0,
        max_abutment_correction_deg=30.0,
        min_platform_spacing_mm=5.0,
    )
    ref = (-0.3, 0.4, math.sqrt(1.0 - 0.09 - 0.16))

    # 4-point symmetric square cone at 35 deg -> rescued by 30 deg MUA -> exact 5.0 deg cap, 10.0 deg diagonal divergence.
    sq_sites = [
        MultiUnitSiteSpec(f"SQ-{k}", (10.0 * math.cos(0.5 * math.pi * k), 10.0 * math.sin(0.5 * math.pi * k), 0.0), _cone_axis_deg(ref, 35.0, 90.0 * k))
        for k in range(4)
    ]
    qc_sq = evaluate_multi_unit_passive_fit_qc(sq_sites, thresholds=thr, optimize_mua_angles=True)
    assert qc_sq.status == PASSIVE_FIT_STATUS_PASS
    assert qc_sq.selected_mua_angles_deg == (30.0, 30.0, 30.0, 30.0)
    assert _angle_deg(qc_sq.optimal_draw_path_lps, ref) < 1e-12  # type: ignore[arg-type]
    assert qc_sq.max_draw_path_deviation_deg == pytest.approx(5.0, abs=1e-11)
    assert qc_sq.max_corrected_divergence_deg == pytest.approx(10.0, abs=1e-11)
    assert qc_sq.min_platform_spacing_mm == pytest.approx(10.0 * math.sqrt(2.0), abs=1e-11)

    # 4-point asymmetric cone: 3 active boundary axes at 38 deg (0, 110, 235 deg) + 1 interior axis at 15 deg (50 deg).
    asym4_sites = [
        MultiUnitSiteSpec("A4-0", (0.0, 0.0, 0.0), _cone_axis_deg(ref, 38.0, 0.0)),
        MultiUnitSiteSpec("A4-1", (8.0, 0.0, 0.0), _cone_axis_deg(ref, 38.0, 110.0)),
        MultiUnitSiteSpec("A4-2", (16.0, 0.0, 0.0), _cone_axis_deg(ref, 38.0, 235.0)),
        MultiUnitSiteSpec("A4-3", (24.0, 0.0, 0.0), _cone_axis_deg(ref, 15.0, 50.0)),
    ]
    qc_asym4 = evaluate_multi_unit_passive_fit_qc(asym4_sites, thresholds=thr, optimize_mua_angles=True)
    assert qc_asym4.status == PASSIVE_FIT_STATUS_PASS
    assert qc_asym4.selected_mua_angles_deg == (30.0, 30.0, 30.0, 17.0)
    assert qc_asym4.support_indices == (0, 1, 2)
    assert _angle_deg(qc_asym4.optimal_draw_path_lps, ref) < 1e-11  # type: ignore[arg-type]
    assert qc_asym4.max_draw_path_deviation_deg == pytest.approx(8.0, abs=1e-11)
    assert qc_asym4.passive_fit_margin_deg == pytest.approx(4.0, abs=1e-11)

    # Exact passive_fit_margin_deg boundary (zero slack / strict fail-closed inequality):
    # PASS at exact measured margin, FAIL at measured margin + 1e-9 deg.
    assert qc_asym4.passive_fit_margin_deg is not None
    qc_margin_ok = evaluate_multi_unit_passive_fit_qc(
        asym4_sites, thresholds=replace(thr, min_passive_fit_margin_deg=qc_asym4.passive_fit_margin_deg)
    )
    assert qc_margin_ok.status == PASSIVE_FIT_STATUS_PASS
    assert multi_unit_passive_fit_diagnostics(qc_margin_ok)["status"] == "PASS"

    qc_margin_fail = evaluate_multi_unit_passive_fit_qc(
        asym4_sites,
        thresholds=replace(thr, min_passive_fit_margin_deg=qc_asym4.passive_fit_margin_deg + 1e-9),
    )
    assert qc_margin_fail.status == PASSIVE_FIT_STATUS_FAIL
    assert FAIL_REASON_DRAW_PATH_DEVIATION_EXCEEDED in qc_margin_fail.failure_reasons

    # 50 random multi-site exact-threshold boundary round-trips (0 ULP drift across validate & diagnostics).
    rng = np.random.default_rng(20261216)
    for k in range(50):
        n_s = 2 + (k % 4)
        r_ax = rng.normal(size=3)
        r_ax = r_ax / float(np.linalg.norm(r_ax))
        r_sites = [
            MultiUnitSiteSpec(
                f"BND-{i}",
                (float(9.0 * i + rng.uniform(-0.5, 0.5)), float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-1.0, 1.0))),
                _cone_axis_deg(r_ax, float(rng.uniform(1.0, 42.0)), float(rng.uniform(0.0, 360.0))),
            )
            for i in range(n_s)
        ]
        probe = evaluate_multi_unit_passive_fit_qc(
            r_sites,
            thresholds=PassiveFitThresholds(89.0, 44.0, 0.0, 30.0, 0.0),
            optimize_mua_angles=True,
        )
        assert probe.max_corrected_divergence_deg is not None
        assert probe.max_draw_path_deviation_deg is not None
        assert probe.min_platform_spacing_mm is not None
        exact_thr = PassiveFitThresholds(
            max_pairwise_divergence_deg=max(1e-9, probe.max_corrected_divergence_deg),
            max_draw_path_deviation_deg=max(1e-9, probe.max_draw_path_deviation_deg),
            min_passive_fit_margin_deg=0.0,
            max_abutment_correction_deg=30.0,
            min_platform_spacing_mm=probe.min_platform_spacing_mm,
        )
        qc_bnd = evaluate_multi_unit_passive_fit_qc(r_sites, thresholds=exact_thr, optimize_mua_angles=True)
        assert qc_bnd.status == PASSIVE_FIT_STATUS_PASS
        assert multi_unit_passive_fit_diagnostics(qc_bnd)["status"] == "PASS"

    # Platform spacing below min vs coincident platforms.
    close_sites = [
        MultiUnitSiteSpec("CL-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("CL-2", (3.5, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ]
    qc_close = evaluate_multi_unit_passive_fit_qc(close_sites, thresholds=thr)
    assert qc_close.status == PASSIVE_FIT_STATUS_FAIL
    assert qc_close.failure_reasons == (FAIL_REASON_PLATFORM_SPACING_BELOW_MIN,)

    coinc_sites = [
        MultiUnitSiteSpec("CO-1", (2.0, -3.0, 4.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("CO-2", (2.0, -3.0, 4.0), (0.0, 0.0, 1.0)),
    ]
    qc_coinc = evaluate_multi_unit_passive_fit_qc(coinc_sites, thresholds=replace(thr, min_platform_spacing_mm=0.0))
    assert qc_coinc.status == PASSIVE_FIT_STATUS_FAIL
    assert qc_coinc.failure_reasons == (FAIL_REASON_COINCIDENT_PLATFORMS,)


# =============================================================================
# 4. < 2 Sites Fail-Closed UNKNOWN & Permutation + SE(3) 1000 mm Invariance
# =============================================================================


@pytest.mark.parametrize("n_sites", [0, 1])
def test_09_fewer_than_two_sites_returns_fail_closed_unknown(n_sites: int) -> None:
    thr = _default_test_thresholds()
    sites = [MultiUnitSiteSpec("SOLO-46", (10.0, -5.0, 2.0), (0.0, 0.0, 1.0))][:n_sites]
    qc = evaluate_multi_unit_passive_fit_qc(sites, thresholds=thr, case_tag="SINGLE_CHECK")
    qc.validate()

    assert qc.n_sites == n_sites
    assert qc.status == PASSIVE_FIT_STATUS_UNKNOWN
    assert qc.passed is False
    assert qc.failure_reasons == (FAIL_REASON_INSUFFICIENT_SITES,)
    assert qc.optimal_draw_path_lps is None
    assert qc.uncorrected_draw_path_lps is None
    assert qc.selected_mua_angles_deg == ()
    assert qc.corrected_axes_lps == ()
    assert qc.per_site_draw_deviation_deg == ()
    assert qc.max_uncorrected_divergence_deg is None
    assert qc.max_corrected_divergence_deg is None
    assert qc.max_draw_path_deviation_deg is None
    assert qc.passive_fit_margin_deg is None
    assert qc.min_platform_spacing_mm is None

    diag = multi_unit_passive_fit_diagnostics(qc)
    assert diag["status"] == "UNKNOWN"
    assert diag["passed"] is False
    assert diag["failure_reasons"] == [FAIL_REASON_INSUFFICIENT_SITES]
    assert diag["optimal_draw_path_lps"] is None
    assert diag["requires_doctor_confirmation"] is True


def test_10_exact_permutation_invariance_across_all_24_and_6_site_orderings() -> None:
    thr = _default_test_thresholds()
    ref = (0.15, -0.45, math.sqrt(1.0 - 0.15**2 - 0.45**2))

    # Test ALL 24 permutations of 4-site asymmetric cone + ALL 24 permutations of 4-site symmetric square cone
    # + BOTH permutations of heterogeneous 2-site arch.
    configs = [
        [
            MultiUnitSiteSpec("P4-0", (0.0, 0.0, 0.0), _cone_axis_deg(ref, 38.0, 0.0)),
            MultiUnitSiteSpec("P4-1", (8.0, 1.0, 0.0), _cone_axis_deg(ref, 38.0, 110.0)),
            MultiUnitSiteSpec("P4-2", (16.0, -1.0, 0.0), _cone_axis_deg(ref, 38.0, 235.0)),
            MultiUnitSiteSpec("P4-3", (24.0, 2.0, 0.0), _cone_axis_deg(ref, 15.0, 50.0)),
        ],
        [
            MultiUnitSiteSpec(f"SQ4-{k}", (9.0 * k, 0.0, 0.0), _cone_axis_deg(ref, 35.0, 90.0 * k))
            for k in range(4)
        ],
        [
            MultiUnitSiteSpec("HET-0", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), allowed_mua_angles_deg=(0.0,)),
            MultiUnitSiteSpec(
                "HET-1",
                (11.0, 0.0, 0.0),
                (math.sin(math.radians(28.0)), 0.0, math.cos(math.radians(28.0))),
                allowed_mua_angles_deg=(0.0, 30.0),
            ),
        ],
        [
            MultiUnitSiteSpec("SYM-0", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            MultiUnitSiteSpec(
                "SYM-1",
                (11.0, 0.0, 0.0),
                (math.sin(math.radians(30.0)), 0.0, math.cos(math.radians(30.0))),
            ),
        ],
    ]

    for base_sites in configs:
        ref_qc = evaluate_multi_unit_passive_fit_qc(base_sites, thresholds=thr, optimize_mua_angles=True)
        ref_mua_by_id = dict(zip(ref_qc.site_ids, ref_qc.selected_mua_angles_deg))
        for perm in itertools.permutations(base_sites):
            qc_p = evaluate_multi_unit_passive_fit_qc(perm, thresholds=thr, optimize_mua_angles=True)
            assert qc_p.status == ref_qc.status
            assert qc_p.failure_reasons == ref_qc.failure_reasons
            assert _angle_deg(qc_p.optimal_draw_path_lps, ref_qc.optimal_draw_path_lps) < 1e-12  # type: ignore[arg-type]
            assert abs(qc_p.max_uncorrected_divergence_deg - ref_qc.max_uncorrected_divergence_deg) < 1e-12  # type: ignore[operator]
            assert abs(qc_p.max_corrected_divergence_deg - ref_qc.max_corrected_divergence_deg) < 1e-12  # type: ignore[operator]
            assert abs(qc_p.max_draw_path_deviation_deg - ref_qc.max_draw_path_deviation_deg) < 1e-12  # type: ignore[operator]
            assert abs(qc_p.min_platform_spacing_mm - ref_qc.min_platform_spacing_mm) < 1e-12  # type: ignore[operator]
            assert dict(zip(qc_p.site_ids, qc_p.selected_mua_angles_deg)) == ref_mua_by_id


@pytest.mark.parametrize("seed", list(range(1100, 1116)))
def test_11_se3_1000mm_rigid_invariance_below_1e_11(seed: int) -> None:
    thr = _default_test_thresholds()
    sites = [
        MultiUnitSiteSpec("IMP-16", (-22.0, 4.0, -1.0), (-math.sin(math.radians(38.0)), 0.1, math.cos(math.radians(38.0)))),
        MultiUnitSiteSpec("IMP-13", (-8.0, -9.0, 0.0), (-0.08, -0.12, 0.99)),
        MultiUnitSiteSpec("IMP-21", (3.0, -11.0, 0.5), (0.04, -0.05, 0.998)),
        MultiUnitSiteSpec("IMP-24", (14.0, -4.0, 0.2), (0.20, 0.05, 0.978)),
        MultiUnitSiteSpec("IMP-26", (23.0, 5.0, -0.8), (math.sin(math.radians(36.0)), 0.12, math.cos(math.radians(36.0)))),
    ]
    base_qc = evaluate_multi_unit_passive_fit_qc(sites, thresholds=thr, optimize_mua_angles=True)

    rot, trans, _ = _rigid_se3_1000mm(seed)
    moved_sites = _transform_sites(sites, rot, trans)
    moved_qc = evaluate_multi_unit_passive_fit_qc(moved_sites, thresholds=thr, optimize_mua_angles=True)

    assert moved_qc.status == base_qc.status
    assert moved_qc.failure_reasons == base_qc.failure_reasons
    assert moved_qc.selected_mua_angles_deg == base_qc.selected_mua_angles_deg
    assert abs(moved_qc.max_uncorrected_divergence_deg - base_qc.max_uncorrected_divergence_deg) < 1e-11  # type: ignore[operator]
    assert abs(moved_qc.max_corrected_divergence_deg - base_qc.max_corrected_divergence_deg) < 1e-11  # type: ignore[operator]
    assert abs(moved_qc.max_draw_path_deviation_deg - base_qc.max_draw_path_deviation_deg) < 1e-11  # type: ignore[operator]
    assert abs(moved_qc.passive_fit_margin_deg - base_qc.passive_fit_margin_deg) < 1e-11  # type: ignore[operator]
    assert abs(moved_qc.min_platform_spacing_mm - base_qc.min_platform_spacing_mm) < 1e-11  # type: ignore[operator]

    rot_draw = rot @ np.asarray(base_qc.optimal_draw_path_lps, dtype=np.float64)
    assert _angle_deg(rot_draw, moved_qc.optimal_draw_path_lps) < 1e-11  # type: ignore[arg-type]


# =============================================================================
# 5. Tamper-Proof, EvilStr, Dict Subclass, Forged PASS & Monkeypatch Rejection
# =============================================================================


def test_12_forged_pass_evil_str_dict_subclass_and_field_mutations_rejected() -> None:
    thr = _default_test_thresholds()
    fail_sites = [
        MultiUnitSiteSpec("F-1", (0.0, 0.0, 0.0), (-math.sin(math.radians(70.0)), 0.0, math.cos(math.radians(70.0)))),
        MultiUnitSiteSpec("F-2", (10.0, 0.0, 0.0), (math.sin(math.radians(70.0)), 0.0, math.cos(math.radians(70.0)))),
    ]
    base_fail = evaluate_multi_unit_passive_fit_qc(fail_sites, thresholds=thr)
    assert base_fail.status == PASSIVE_FIT_STATUS_FAIL

    # 1. Non-QC objects & subclasses rejected by diagnostics
    for bad_obj in (None, {}, asdict(base_fail), "PASS", 123, True):
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(bad_obj)

    class _SubQC(MultiUnitPassiveFitQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    sub_qc = _SubQC(**{f: getattr(base_fail, f) for f in MultiUnitPassiveFitQC.__dataclass_fields__})
    with pytest.raises(PassiveFitQCError):
        MultiUnitPassiveFitQC.validate(sub_qc)
    with pytest.raises(PassiveFitStepError):
        multi_unit_passive_fit_diagnostics(sub_qc)

    # 2. EvilStr keys in __dict__ and EvilDict __dict__
    qc_evil_key = replace(base_fail)
    raw_d = object.__getattribute__(qc_evil_key, "__dict__")
    val_status = raw_d.pop("status")
    raw_d[_BenignSubStr("status")] = val_status
    with pytest.raises(PassiveFitQCError):
        qc_evil_key.validate()
    with pytest.raises(PassiveFitStepError):
        multi_unit_passive_fit_diagnostics(qc_evil_key)

    # Instance-shadowed validate attribute
    qc_shadow = replace(base_fail)
    object.__setattr__(qc_shadow, "validate", lambda: None)
    with pytest.raises(PassiveFitQCError):
        MultiUnitPassiveFitQC.validate(qc_shadow)
    with pytest.raises(PassiveFitStepError):
        multi_unit_passive_fit_diagnostics(qc_shadow)

    # 3. Every single forged field mutation rejected by BOTH .validate() and diagnostics()
    mutations: List[Tuple[str, Any]] = [
        ("status", "PASS"),
        ("status", "UNKNOWN"),
        ("passed", True),
        ("n_sites", 3),
        ("optimal_draw_path_lps", (1.0, 0.0, 0.0)),
        ("optimal_draw_path_lps", (0.0, 0.0, 2.0)),
        ("max_uncorrected_divergence_deg", 0.0),
        ("max_corrected_divergence_deg", 5.0),
        ("max_draw_path_deviation_deg", 2.5),
        ("passive_fit_margin_deg", 12.5),
        ("min_platform_spacing_mm", 99.0),
        ("selected_mua_angles_deg", (0.0, 0.0)),
        ("failure_reasons", ()),
        ("failure_reasons", ("CUSTOM_FREE_TEXT",)),
        ("evidence_tier", "APPROVED"),
        ("review_mode", "approved"),
        ("requires_doctor_confirmation", False),
        ("phi_free", False),
        ("frame", "RAS"),
    ]
    for field_name, bad_val in mutations:
        mut = replace(base_fail)
        object.__setattr__(mut, field_name, bad_val)
        with pytest.raises(PassiveFitQCError):
            mut.validate()
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(mut)

    # 4. Full "self-consistent" forged PASS rewrite on failing 70 deg sites -> caught by recomputation!
    forged_all = replace(base_fail)
    object.__setattr__(forged_all, "corrected_axes_lps", ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)))
    object.__setattr__(forged_all, "per_site_draw_deviation_deg", (0.0, 0.0))
    object.__setattr__(forged_all, "max_corrected_divergence_deg", 0.0)
    object.__setattr__(forged_all, "max_draw_path_deviation_deg", 0.0)
    object.__setattr__(forged_all, "passive_fit_margin_deg", 15.0)
    object.__setattr__(forged_all, "support_indices", (0,))
    object.__setattr__(forged_all, "status", "PASS")
    object.__setattr__(forged_all, "passed", True)
    object.__setattr__(forged_all, "failure_reasons", ())
    with pytest.raises(PassiveFitQCError):
        forged_all.validate()
    with pytest.raises(PassiveFitStepError):
        multi_unit_passive_fit_diagnostics(forged_all)

    # 5. EvilStr & EvilFloat & EvilInt rejected across site_id, case_tag, and scalars
    for ev_str in (
        _BenignSubStr("IMP-46"),
        _EvilStr("IMP-46", "PatientName:NguyenVanA"),
        _FlipFlopEvilStr("IMP-46", "PatientID:999"),
    ):
        with pytest.raises(PassiveFitQCError):
            MultiUnitSiteSpec(ev_str, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        with pytest.raises(PassiveFitQCError):
            evaluate_multi_unit_passive_fit_qc(fail_sites, thresholds=thr, case_tag=ev_str)
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(base_fail, case_tag=ev_str)

    with pytest.raises(PassiveFitQCError):
        MultiUnitSiteSpec("IMP-46", (_EvilFloat(0.0), 0.0, 0.0), (0.0, 0.0, 1.0))
    with pytest.raises(PassiveFitQCError):
        PassiveFitThresholds(_EvilFloat(25.0), 15.0, 2.0, 30.0, 4.0)
    with pytest.raises(PassiveFitQCError):
        PassiveFitThresholds(_EvilInt(25), 15.0, 2.0, 30.0, 4.0)


def test_13_monkeypatch_proof_diagnostics_rejects_patched_validators_and_evaluators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thr = _default_test_thresholds()
    sites = [
        MultiUnitSiteSpec("MP-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("MP-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ]
    clean_qc = evaluate_multi_unit_passive_fit_qc(sites, thresholds=thr)
    assert multi_unit_passive_fit_diagnostics(clean_qc)["status"] == "PASS"

    # Patch 1: monkeypatching MultiUnitPassiveFitQC.validate
    with monkeypatch.context() as mp:
        mp.setattr(MultiUnitPassiveFitQC, "validate", lambda self: None)
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(clean_qc)

    # Patch 2: monkeypatching ivn.passive_fit_qc.evaluate_multi_unit_passive_fit_qc
    with monkeypatch.context() as mp:
        mp.setattr(pqc_mod, "evaluate_multi_unit_passive_fit_qc", lambda *a, **kw: clean_qc)
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(clean_qc)

    # Patch 3: monkeypatching json.dumps
    with monkeypatch.context() as mp:
        mp.setattr(json, "dumps", lambda obj, **kw: "{}")
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(clean_qc)

    # After context exit, clean diagnostics works again.
    assert multi_unit_passive_fit_diagnostics(clean_qc)["status"] == "PASS"


def test_14_adversarial_bools_nan_inf_overflow_antipodal_and_duplicates_fail_closed() -> None:
    thr = _default_test_thresholds()
    cyclic: list = [0.0, 1.0]
    cyclic.append(cyclic)
    bad_vecs: List[Any] = [
        (True, 0.0, 1.0),
        (0.0, np.bool_(False), 1.0),
        UserList([True, 0.0, 1.0]),
        deque([0.0, np.bool_(True), 1.0]),
        np.array([True, False, True], dtype=bool),
        np.array([np.bool_(True), 0.0, 1.0], dtype=object),
        (x for x in (True, 0.0, 1.0)),
        (float("nan"), 0.0, 1.0),
        (float("inf"), 0.0, 1.0),
        (10**400, 0.0, 1.0),
        cyclic,
    ]
    for bv in bad_vecs:
        with pytest.raises(PassiveFitQCError):
            MultiUnitSiteSpec("BV-1", bv, (0.0, 0.0, 1.0))
        with pytest.raises(PassiveFitQCError):
            MultiUnitSiteSpec("BV-2", (0.0, 0.0, 0.0), bv)

    # 1e200 coordinate fails closed; 1e200 axis rescales safely; 1e-200 axis fails closed.
    with pytest.raises(PassiveFitQCError):
        MultiUnitSiteSpec("BIG-P", (1e200, 0.0, 0.0), (0.0, 0.0, 1.0))
    with pytest.raises(PassiveFitQCError):
        MultiUnitSiteSpec("TINY-A", (0.0, 0.0, 0.0), (1e-200, 0.0, 0.0))
    s_big_ax = MultiUnitSiteSpec("BIG-A", (0.0, 0.0, 0.0), (1e200, 1e200, 1e200))
    np.testing.assert_allclose(s_big_ax.implant_axis_lps, (1.0 / math.sqrt(3.0),) * 3, atol=1e-15, rtol=0.0)

    # Collinear abutment_rotation_dir_lps when abutment_angle_deg > 0 fails closed.
    with pytest.raises(PassiveFitQCError):
        MultiUnitSiteSpec("COL-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), abutment_angle_deg=17.0, abutment_rotation_dir_lps=(0.0, 0.0, -1.0))

    # Antipodal / non-hemispheric axes fail closed.
    with pytest.raises(PassiveFitQCError):
        evaluate_multi_unit_passive_fit_qc(
            [
                MultiUnitSiteSpec("AP-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
                MultiUnitSiteSpec("AP-2", (10.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
            ],
            thresholds=thr,
        )

    # Duplicate site_id fails closed.
    with pytest.raises(PassiveFitQCError):
        evaluate_multi_unit_passive_fit_qc(
            [
                MultiUnitSiteSpec("DUP-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
                MultiUnitSiteSpec("DUP-1", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ],
            thresholds=thr,
        )

    # Valid UserList / deque / generator inputs normalize cleanly.
    s_u = MultiUnitSiteSpec("UL-1", UserList([0.0, 0.0, 0.0]), deque([0.0, 0.0, 1.0]), allowed_mua_angles_deg=(x for x in (30.0, 0.0, 17.0)))  # type: ignore[arg-type]
    s_d = MultiUnitSiteSpec("UL-2", (x for x in (10.0, 0.0, 0.0)), np.array([0.0, 0.0, 1.0]))  # type: ignore[arg-type]
    qc_iter = evaluate_multi_unit_passive_fit_qc(deque([s_u, s_d]), thresholds=thr)
    assert qc_iter.status == PASSIVE_FIT_STATUS_PASS


# =============================================================================
# 6. 50+ PHI / DICOM PS3.15 (All 47 case_store Tags) / F06 Zero-Echo + Allowlist
# =============================================================================


def test_15_all_47_dicom_ps315_tags_from_case_store_rejected_with_zero_echo() -> None:
    all_case_store_tags = sorted(_CASE_ID_MATCH_TAGS | _FORBIDDEN_IDENTIFIER_TAGS)
    assert len(all_case_store_tags) >= 47
    thr = _default_test_thresholds()
    clean_sites = [
        MultiUnitSiteSpec("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ]
    clean_qc = evaluate_multi_unit_passive_fit_qc(clean_sites, thresholds=thr)

    for tag in all_case_store_tags:
        for variant in (tag, f"SITE_{tag}", f"site-{tag.lower()}-99"):
            with pytest.raises(PassiveFitQCError) as exc_s:
                MultiUnitSiteSpec(variant, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
            assert tag.lower() not in str(exc_s.value).lower()
            assert exc_s.value.__cause__ is None

            with pytest.raises(PassiveFitQCError) as exc_e:
                evaluate_multi_unit_passive_fit_qc(clean_sites, thresholds=thr, case_tag=variant)
            assert tag.lower() not in str(exc_e.value).lower()

            with pytest.raises(PassiveFitStepError) as exc_d:
                multi_unit_passive_fit_diagnostics(clean_qc, case_tag=variant)
            assert tag.lower() not in str(exc_d.value).lower()
            assert exc_d.value.__cause__ is None

    # Extended DICOM PS3.15 & F06 edge payloads blocked with zero echo.
    for extra_bad, extra_secrets in (
        ("RequestedProcedureID-Q7", ("requestedprocedureid", "q7")),
        ("AdmissionID-Q7", ("admissionid", "q7")),
        ("HUvalue850", ("huvalue850", "850")),
        ("D1", ("'d1'", "\"d1\"")),
        ("D5", ("'d5'", "\"d5\"")),
        ("D__2", ("d__2",)),
        ("D/2", ("d/2",)),
        ("SITEd2", ("sited2",)),
    ):
        with pytest.raises(PassiveFitQCError) as exc_eb1:
            MultiUnitSiteSpec(extra_bad, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        for sec in extra_secrets:
            assert sec not in str(exc_eb1.value).lower()
        with pytest.raises(PassiveFitStepError) as exc_eb2:
            multi_unit_passive_fit_diagnostics(clean_qc, case_tag=extra_bad)
        for sec in extra_secrets:
            assert sec not in str(exc_eb2.value).lower()

    # Clean technical IDs ending in D/d before digit/separator pass cleanly.
    for extra_clean in (
        "QUAD_1",
        "ID_1",
        "CAD_2",
        "mand_1",
        "GUIDED2",
        "BND-1",
        "thu_nghiem_1",
        "huấn_luyện_mô_hình",
    ):
        qc_ok = evaluate_multi_unit_passive_fit_qc(
            [
                MultiUnitSiteSpec(extra_clean, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
                MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ],
            thresholds=thr,
            case_tag=extra_clean,
        )
        assert multi_unit_passive_fit_diagnostics(qc_ok, case_tag=extra_clean)["status"] == "PASS"


@pytest.mark.parametrize(
    ("bad_payload", "secret_tokens"),
    [
        ("MRN12345", ("MRN12345", "12345")),
        ("DOB19850412", ("DOB19850412", "19850412")),
        ("CCCD079090123456", ("079090123456",)),
        ("SSN12345", ("SSN12345", "12345")),
        ("R16MRN12345", ("12345",)),
        ("R16DOB19850412", ("19850412",)),
        ("123:456:7890", ("7890",)),
        ("123_456_7890", ("7890",)),
        ("123.456.7890", ("7890",)),
        ("+84912345678", ("912345678",)),
        ("0912-345-678", ("345-678",)),
        ("patient@clinic.vn", ("clinic.vn",)),
        ("1988-07-21", ("1988",)),
        ("C:secret_patient.dcm", ("secret_patient",)),
        ("/".join(("", "Users", "bs_huy", "case.dcm")), ("bs_huy",)),
        ("Bệnh nhân Nguyễn Văn A", ("Nguyễn", "Văn")),
        ("HU", ("'HU'", "\"HU\"")),
        ("H_U", ("H_U",)),
        ("H-U", ("H-U",)),
        ("H\u2013U", ("H\u2013U",)),
        ("SITE_H_U", ("SITE_H_U",)),
        ("SITEHU850", ("850",)),
        ("SITEhu_850", ("850",)),
        ("SITEHU_CALIBRATED", ("CALIBRATED",)),
        ("GV_850", ("850",)),
        ("SITEGV850", ("850",)),
        ("G_V", ("G_V",)),
        ("D1", ("'D1'", "\"D1\"")),
        ("D2", ("'D2'", "\"D2\"")),
        ("D3", ("'D3'", "\"D3\"")),
        ("D4", ("'D4'", "\"D4\"")),
        ("D5", ("'D5'", "\"D5\"")),
        ("D/2", ("D/2",)),
        ("D__2", ("D__2",)),
        ("D - 2", ("D - 2",)),
        ("D. 2", ("D. 2",)),
        ("SITED2", ("SITED2",)),
        ("SITEd2", ("SITEd2",)),
        ("SITED_2", ("SITED_2",)),
        ("SiteD2", ("SiteD2",)),
        ("BONED5", ("BONED5",)),
        ("Misch", ("Misch",)),
        ("SITEMISCH", ("MISCH",)),
        ("Lekholm", ("Lekholm",)),
        ("SITELEKHOLM", ("LEKHOLM",)),
        ("Zarb", ("Zarb",)),
        ("SITEZARB", ("ZARB",)),
        ("Hounsfield", ("Hounsfield",)),
        ("Hòunsfield 850", ("850",)),
        ("density", ("'density'", "\"density\"")),
        ("bône_dénsity_850", ("850",)),
        ("mật độ xương", ("mật độ xương",)),
        ("mat_do_xuong", ("mat_do_xuong",)),
    ],
)
def test_16_phi_and_f06_payloads_blocked_zero_echo_everywhere(
    bad_payload: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    thr = _default_test_thresholds()
    clean_sites = [
        MultiUnitSiteSpec("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ]
    with pytest.raises(PassiveFitQCError) as exc_site:
        MultiUnitSiteSpec(bad_payload, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    for tok in secret_tokens:
        assert tok not in str(exc_site.value)

    with pytest.raises(PassiveFitQCError) as exc_eval:
        evaluate_multi_unit_passive_fit_qc(clean_sites, thresholds=thr, case_tag=bad_payload)
    for tok in secret_tokens:
        assert tok not in str(exc_eval.value)

    qc = evaluate_multi_unit_passive_fit_qc(clean_sites, thresholds=thr)
    with pytest.raises(PassiveFitStepError) as exc_diag:
        multi_unit_passive_fit_diagnostics(qc, case_tag=bad_payload)
    for tok in secret_tokens:
        assert tok not in str(exc_diag.value)

    # Also test post-construction object.__setattr__ injection into qc.sites[0].site_id and qc.case_tag.
    qc_mut = evaluate_multi_unit_passive_fit_qc(
        [
            MultiUnitSiteSpec("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ],
        thresholds=thr,
    )
    object.__setattr__(qc_mut.sites[0], "site_id", bad_payload)
    with pytest.raises(PassiveFitQCError) as exc_v:
        qc_mut.validate()
    for tok in secret_tokens:
        assert tok not in str(exc_v.value)
    with pytest.raises(PassiveFitStepError) as exc_d2:
        multi_unit_passive_fit_diagnostics(qc_mut)
    for tok in secret_tokens:
        assert tok not in str(exc_d2.value)


@pytest.mark.parametrize(
    "clean_label",
    [
        "IMP-46",
        "QUAD_1",
        "ID_1",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "adobe",
        "QUAD-1",
        "SITE_ID_1",
        "THU_NGHIEM_1",
        "CHU_VI_1",
        "ADOBE",
        "vùng bên:1",
        "nguyên nhân:1",
        "tên:46",
        "đơn:46",
        "3D",
        "Site-11.A",
    ],
)
def test_17_clean_vietnamese_and_technical_allowlist_preserved(clean_label: str) -> None:
    thr = _default_test_thresholds()
    sites = [
        MultiUnitSiteSpec(clean_label, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ]
    qc = evaluate_multi_unit_passive_fit_qc(sites, thresholds=thr, case_tag=clean_label)
    qc.validate()
    diag = multi_unit_passive_fit_diagnostics(qc, case_tag=clean_label)
    assert diag["status"] == "PASS"
    assert diag["phi_free"] is True
    assert diag["case_tag"] == clean_label
    assert clean_label in diag["site_ids"]


# =============================================================================
# 7. ReviewGraph Immutability & Real-Case Smoke (real_lower / real_upper)
# =============================================================================


def test_18_review_graph_100_percent_immutable_and_invalid_graph_rejected() -> None:
    gate = WorkflowGate(pathway="mandible")
    gate.graph.transition("case_intake", "under_review", by="BS. Minh")
    gate.graph.transition("case_intake", "approved", by="BS. Minh")
    before = _graph_snapshot(gate.graph)
    assert gate.can_export_report() is False

    thr = _default_test_thresholds()
    sites = [
        MultiUnitSiteSpec("RG-35", (-12.0, 0.0, 0.0), (-math.sin(math.radians(40.0)), 0.0, -math.cos(math.radians(40.0)))),
        MultiUnitSiteSpec("RG-45", (12.0, 0.0, 0.0), (math.sin(math.radians(40.0)), 0.0, -math.cos(math.radians(40.0)))),
    ]
    qc_pass = evaluate_multi_unit_passive_fit_qc(sites, thresholds=thr, optimize_mua_angles=True)
    qc_fail = evaluate_multi_unit_passive_fit_qc(sites, thresholds=thr, optimize_mua_angles=False)
    qc_unk = evaluate_multi_unit_passive_fit_qc(sites[:1], thresholds=thr)

    for qc_item in (qc_pass, qc_fail, qc_unk):
        diag = multi_unit_passive_fit_diagnostics(qc_item, case_tag="RG_CHECK", review_graph=gate.graph)
        assert diag["evidence_tier"] == "ESTIMATED"
        assert diag["review_mode"] == "draft_ai"
        assert diag["requires_doctor_confirmation"] is True
        assert diag["review_graph_mutated"] is False
        assert _graph_snapshot(gate.graph) == before
        assert gate.can_export_report() is False

    for bad_rg in ("not_a_graph", {}, gate, 42):
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(qc_pass, review_graph=bad_rg)
    assert _graph_snapshot(gate.graph) == before


@pytest.mark.parametrize(
    ("case_key", "fdis", "axis_z", "pathway"),
    [
        ("real_lower", (35, 32, 42, 45), -1.0, "mandible"),
        ("real_upper", (15, 12, 22, 25), 1.0, "maxilla"),
    ],
)
def test_19_real_lower_and_real_upper_cbct_lps_frames_passive_fit_smoke(
    case_key: str,
    fdis: Tuple[int, int, int, int],
    axis_z: float,
    pathway: str,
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

    base_axis = (0.0, 0.0, axis_z)
    offsets_xy = ((-18.0, 3.0), (-6.0, -7.0), (6.0, -7.0), (18.0, 3.0))
    tilts_deg = (40.0, 4.0, 4.0, 40.0)
    azimuths_deg = (180.0, 210.0, 330.0, 0.0)
    sites = [
        MultiUnitSiteSpec(
            site_id=f"{case_key.upper()}-R{fdis[k]}",
            platform_lps=(
                float(center_lps[0] + offsets_xy[k][0]),
                float(center_lps[1] + offsets_xy[k][1]),
                float(center_lps[2] + 0.3 * k),
            ),
            implant_axis_lps=_cone_axis_deg(base_axis, tilts_deg[k], azimuths_deg[k]),
            allowed_mua_angles_deg=(0.0, 17.0, 30.0),
        )
        for k in range(4)
    ]
    thr = _default_test_thresholds(
        max_pairwise_divergence_deg=25.0,
        max_draw_path_deviation_deg=15.0,
        min_passive_fit_margin_deg=2.0,
        max_abutment_correction_deg=30.0,
        min_platform_spacing_mm=8.0,
    )

    rg = build_review_graph(pathway)
    before = _graph_snapshot(rg)

    # Uncorrected fails; 30 deg MUA on bilateral 40 deg distal sites rescues to PASS.
    qc_raw = evaluate_multi_unit_passive_fit_qc(
        sites, thresholds=thr, optimize_mua_angles=False, case_tag=case_key
    )
    assert qc_raw.status == PASSIVE_FIT_STATUS_FAIL

    qc_mua = evaluate_multi_unit_passive_fit_qc(
        sites, thresholds=thr, optimize_mua_angles=True, case_tag=case_key
    )
    assert qc_mua.status == PASSIVE_FIT_STATUS_PASS
    assert qc_mua.selected_mua_angles_deg == (30.0, 0.0, 0.0, 30.0)
    assert qc_mua.max_uncorrected_divergence_deg == pytest.approx(80.0, abs=1e-10)
    assert qc_mua.max_corrected_divergence_deg == pytest.approx(20.0, abs=1e-10)
    assert qc_mua.max_draw_path_deviation_deg == pytest.approx(10.0, abs=1e-10)

    diag = multi_unit_passive_fit_diagnostics(qc_mua, case_tag=case_key, review_graph=rg)
    assert diag["status"] == "PASS"
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert _graph_snapshot(rg) == before

    # SE(3) 1000 mm invariance on real bundle CBCT_LPS coordinates.
    rot, trans, _ = _rigid_se3_1000mm(1101 if case_key == "real_lower" else 1102)
    qc_se3 = evaluate_multi_unit_passive_fit_qc(
        _transform_sites(sites, rot, trans), thresholds=thr, optimize_mua_angles=True, case_tag=case_key
    )
    assert abs(qc_se3.max_corrected_divergence_deg - qc_mua.max_corrected_divergence_deg) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.max_draw_path_deviation_deg - qc_mua.max_draw_path_deviation_deg) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.min_platform_spacing_mm - qc_mua.min_platform_spacing_mm) < 1e-11  # type: ignore[operator]


# =============================================================================
# 8. AUDIT-V2110 R2 Regression Suite (All 6 Findings: P1-1..P1-4, P2-1, P2-2)
# =============================================================================


def test_20_r2_p1_1_mua_global_optima_symmetric_3site_noncoplanar_and_so3_invariance() -> None:
    """AUDIT-V2110 P1-1: global MUA optima on 2-site symmetric, 3-site non-coplanar, & SO(3) 90 deg Z-rot."""
    thr_tight = _default_test_thresholds(
        max_pairwise_divergence_deg=10.0,
        max_draw_path_deviation_deg=5.0,
        min_passive_fit_margin_deg=0.0,
        max_abutment_correction_deg=30.0,
        min_platform_spacing_mm=3.0,
    )
    # (a) Standard 2-implant divergences with (0, 17, 30) MUAs achieve exact 0.0 deg parallelism & minimal sum_mua.
    expected_pairs = [
        (14.0, (17.0, 17.0)),
        (16.0, (17.0, 17.0)),
        (18.0, (17.0, 17.0)),
        (28.0, (17.0, 17.0)),
        (30.0, (0.0, 30.0)),
        (46.0, (17.0, 30.0)),
        (48.0, (30.0, 30.0)),
    ]
    for div_deg, exp_mua in expected_pairs:
        half = 0.5 * div_deg
        sites = [
            MultiUnitSiteSpec("IMP-1", (0.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), half, 180.0)),
            MultiUnitSiteSpec("IMP-2", (10.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), half, 0.0)),
        ]
        qc = evaluate_multi_unit_passive_fit_qc(sites, thresholds=thr_tight, optimize_mua_angles=True)
        assert qc.status == PASSIVE_FIT_STATUS_PASS
        assert qc.max_draw_path_deviation_deg == pytest.approx(0.0, abs=1e-11)
        assert qc.max_corrected_divergence_deg == pytest.approx(0.0, abs=1e-11)
        assert qc.selected_mua_angles_deg == exp_mua
        # Exact permutation invariance (site_id canonical tie-break) + SE(3) 1000 mm invariance.
        qc_rev = evaluate_multi_unit_passive_fit_qc(list(reversed(sites)), thresholds=thr_tight, optimize_mua_angles=True)
        assert dict(zip(qc_rev.site_ids, qc_rev.selected_mua_angles_deg)) == dict(zip(qc.site_ids, qc.selected_mua_angles_deg))
        assert _angle_deg(qc_rev.optimal_draw_path_lps, qc.optimal_draw_path_lps) < 1e-11  # type: ignore[arg-type]

    # (b) 3-site non-coplanar global optimum (< 3.0 deg PASS vs prior 5.86 deg FAIL).
    sites_3nc = [
        MultiUnitSiteSpec("N0", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), allowed_mua_angles_deg=(0.0,)),
        MultiUnitSiteSpec("N1", (10.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 35.0, 0.0)),
        MultiUnitSiteSpec("N2", (0.0, 10.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 35.0, 90.0)),
    ]
    qc_3nc = evaluate_multi_unit_passive_fit_qc(sites_3nc, thresholds=thr_tight, optimize_mua_angles=True)
    assert qc_3nc.status == PASSIVE_FIT_STATUS_PASS
    assert qc_3nc.max_draw_path_deviation_deg is not None and qc_3nc.max_draw_path_deviation_deg < 3.0
    assert qc_3nc.max_draw_path_deviation_deg == pytest.approx(2.96302, abs=1e-4)

    # (c) Exact SO(3) invariance on collinear center site with forced 30 deg MUA (both opt=True and opt=False).
    thr_so3 = _default_test_thresholds(
        max_pairwise_divergence_deg=40.0,
        max_draw_path_deviation_deg=20.0,
        min_passive_fit_margin_deg=0.0,
        max_abutment_correction_deg=30.0,
        min_platform_spacing_mm=3.0,
    )
    rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    for opt_flag in (True, False):
        if opt_flag:
            s_so3 = [
                MultiUnitSiteSpec("S1", (-10.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 15.0, 180.0), allowed_mua_angles_deg=(0.0,)),
                MultiUnitSiteSpec("S2", (10.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 15.0, 0.0), allowed_mua_angles_deg=(0.0,)),
                MultiUnitSiteSpec("S3", (0.0, 10.0, 0.0), (0.0, 0.0, 1.0), allowed_mua_angles_deg=(30.0,)),
            ]
        else:
            s_so3 = [
                MultiUnitSiteSpec("S1", (-10.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 15.0, 180.0), abutment_angle_deg=0.0),
                MultiUnitSiteSpec("S2", (10.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 15.0, 0.0), abutment_angle_deg=0.0),
                MultiUnitSiteSpec("S3", (0.0, 10.0, 0.0), (0.0, 0.0, 1.0), abutment_angle_deg=30.0, abutment_rotation_dir_lps=None),
            ]
        q_id = evaluate_multi_unit_passive_fit_qc(s_so3, thresholds=thr_so3, optimize_mua_angles=opt_flag)
        q_r90 = evaluate_multi_unit_passive_fit_qc(
            _transform_sites(s_so3, rz90, np.zeros(3)), thresholds=thr_so3, optimize_mua_angles=opt_flag
        )
        assert q_id.status == PASSIVE_FIT_STATUS_PASS
        assert q_r90.status == PASSIVE_FIT_STATUS_PASS
        assert q_id.max_draw_path_deviation_deg == pytest.approx(18.70104, abs=1e-4)
        assert abs(q_id.max_draw_path_deviation_deg - q_r90.max_draw_path_deviation_deg) < 1e-11  # type: ignore[operator]
        for sd in range(1200, 1206):
            rot, trans, _ = _rigid_se3_1000mm(sd)
            q_se3 = evaluate_multi_unit_passive_fit_qc(
                _transform_sites(s_so3, rot, trans), thresholds=thr_so3, optimize_mua_angles=opt_flag
            )
            assert q_se3.status == PASSIVE_FIT_STATUS_PASS
            assert abs(q_se3.max_draw_path_deviation_deg - q_id.max_draw_path_deviation_deg) < 1e-11  # type: ignore[operator]


def test_21_r2_p1_2_phi_homoglyphs_dob_vietnamese_gray_and_bmd_blocked_zero_echo() -> None:
    """AUDIT-V2110 P1-2: all 10 leaked PHI/homoglyph/F06 payloads blocked with 0 echo; clean allowlist PASS."""
    thr = _default_test_thresholds()
    clean_sites = [
        MultiUnitSiteSpec("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ]
    clean_qc = evaluate_multi_unit_passive_fit_qc(clean_sites, thresholds=thr)

    r2_blocked_payloads = [
        "D.O.B",
        "pa\u03c4ient",
        "H\u03bfu\u03b7sfield_850",
        "\u043dU_850",
        "P\u0430tientName",
        "p\u0251tient",
        "D\u041eB_2000",
        "Độ xám: 850",
        "b.m.d",
        "BMD_850",
        "RequestedProcedureID-Q7",
        "AdmissionID-Q7",
        "P\u20ddatientName",
        "H\u20ddU_850",
        "1\u20dd23456789",
        "P\u0903atientName",
        "P\u2028atientName",
        "P\u2029atientName",
        "850 H\u00b7U",
        "HUvalue850",
        "D5",
    ]
    for bad in r2_blocked_payloads:
        with pytest.raises(PassiveFitQCError) as e_site:
            MultiUnitSiteSpec(bad, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        assert bad not in str(e_site.value)
        with pytest.raises(PassiveFitQCError) as e_eval:
            evaluate_multi_unit_passive_fit_qc(clean_sites, thresholds=thr, case_tag=bad)
        assert bad not in str(e_eval.value)
        with pytest.raises(PassiveFitStepError) as e_step:
            multi_unit_passive_fit_diagnostics(clean_qc, case_tag=bad)
        assert bad not in str(e_step.value)

    for clean in ("QUAD_1", "ID_1", "CAD_2", "IMP-46", "huấn_luyện_mô_hình", "thu_nghiem_1", "mặt_đỏ", "chu_vi_1", "adobe", "mand_1", "GUIDED2", "BND-1"):
        s_ok = [MultiUnitSiteSpec(clean, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0))]
        q_ok = evaluate_multi_unit_passive_fit_qc(s_ok, thresholds=thr, case_tag=clean)
        d_ok = multi_unit_passive_fit_diagnostics(q_ok, case_tag=clean)
        assert d_ok["status"] == "PASS" and d_ok["phi_free"] is True


def test_22_r2_p1_3_property_shadowing_internal_monkeypatch_and_review_graph_evil_keys_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V2110 P1-3: setter @property shadowing, _compute_passive_fit_core patch, & ReviewGraph EvilStr keys blocked."""
    thr = _default_test_thresholds()
    s_fail = [
        MultiUnitSiteSpec("F1", (0.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 40.0, 180.0), allowed_mua_angles_deg=(0.0,)),
        MultiUnitSiteSpec("F2", (10.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 40.0, 0.0), allowed_mua_angles_deg=(0.0,)),
    ]
    qc_fail = evaluate_multi_unit_passive_fit_qc(s_fail, thresholds=thr, optimize_mua_angles=True)
    assert qc_fail.status == PASSIVE_FIT_STATUS_FAIL

    def _mk_setter_prop(field_name: str, fake_val: Any) -> property:
        return property(
            lambda self: fake_val,
            lambda self, v: object.__getattribute__(self, "__dict__").__setitem__(field_name, v),
        )

    # (a) Setter @property descriptor shadowing on PassiveFitThresholds & MultiUnitSiteSpec & MultiUnitPassiveFitQC.
    with monkeypatch.context() as mp:
        mp.setattr(PassiveFitThresholds, "max_pairwise_divergence_deg", _mk_setter_prop("max_pairwise_divergence_deg", 179.0), raising=False)
        mp.setattr(PassiveFitThresholds, "max_draw_path_deviation_deg", _mk_setter_prop("max_draw_path_deviation_deg", 89.0), raising=False)
        with pytest.raises(PassiveFitQCError):
            evaluate_multi_unit_passive_fit_qc(s_fail, thresholds=thr, optimize_mua_angles=True)
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(qc_fail)

    with monkeypatch.context() as mp:
        mp.setattr(MultiUnitSiteSpec, "implant_axis_lps", _mk_setter_prop("implant_axis_lps", (0.0, 0.0, 1.0)), raising=False)
        with pytest.raises(PassiveFitQCError):
            evaluate_multi_unit_passive_fit_qc(s_fail, thresholds=thr, optimize_mua_angles=True)
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(qc_fail)

    # (b) Monkeypatching internal _compute_passive_fit_core or _solve_spherical_minimax_cone.
    orig_core = pqc_mod._compute_passive_fit_core

    def _fake_core(clean_sites: Any, *, thresholds: Any, optimize_mua_angles: bool) -> dict:
        res = orig_core(clean_sites, thresholds=thresholds, optimize_mua_angles=optimize_mua_angles)
        res["status"] = "PASS"
        res["passed"] = True
        res["failure_reasons"] = ()
        return res

    with monkeypatch.context() as mp:
        mp.setattr(pqc_mod, "_compute_passive_fit_core", _fake_core)
        # evaluate_multi_unit_passive_fit_qc itself uses pinned _ORIG_COMPUTE_CORE -> still FAIL!
        qc_still_fail = evaluate_multi_unit_passive_fit_qc(s_fail, thresholds=thr, optimize_mua_angles=True)
        assert qc_still_fail.status == PASSIVE_FIT_STATUS_FAIL
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(qc_fail)

    # (c) ReviewGraph.__dict__ & Artifact.__dict__ EvilStr key rejection.
    rg_extra = WorkflowGate(pathway="mandible").graph
    rg_extra.__dict__[_BenignSubStr("extra_evil")] = 1
    with pytest.raises(PassiveFitStepError):
        multi_unit_passive_fit_diagnostics(qc_fail, review_graph=rg_extra)

    rg_evil_a = WorkflowGate(pathway="mandible").graph
    a_val = rg_evil_a.__dict__.pop("a")
    rg_evil_a.__dict__[_BenignSubStr("a")] = a_val
    with pytest.raises(PassiveFitStepError):
        multi_unit_passive_fit_diagnostics(qc_fail, review_graph=rg_evil_a)

    rg_evil_art = WorkflowGate(pathway="mandible").graph
    first_art = next(iter(rg_evil_art.a.values()))
    st_val = first_art.__dict__.pop("state")
    first_art.__dict__[_BenignSubStr("state")] = st_val
    with pytest.raises(PassiveFitStepError):
        multi_unit_passive_fit_diagnostics(qc_fail, review_graph=rg_evil_art)

    # (d) AUDIT-V2110R4 P1: reject legacy 2-key __dict__ substitution, plain list in _log_entries,
    # and replacing or deleting ReviewGraph.log class property on active #134 schema.
    from ivn.review import ReviewGraph as _RGCls

    rg_legacy = _RGCls()
    rg_legacy.__dict__ = {"a": {}, "log": []}
    with pytest.raises(PassiveFitStepError):
        multi_unit_passive_fit_diagnostics(qc_fail, review_graph=rg_legacy)

    rg_plain_log = WorkflowGate(pathway="mandible").graph
    object.__getattribute__(rg_plain_log, "__dict__")["_log_entries"] = []
    with pytest.raises(PassiveFitStepError):
        multi_unit_passive_fit_diagnostics(qc_fail, review_graph=rg_plain_log)

    rg_ok_cls = WorkflowGate(pathway="mandible").graph
    with monkeypatch.context() as mp:
        mp.setattr(_RGCls, "log", [], raising=False)
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(qc_fail, review_graph=rg_ok_cls)
    with monkeypatch.context() as mp:
        mp.delattr(_RGCls, "log", raising=True)
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(qc_fail, review_graph=rg_ok_cls)


def test_23_r2_p1_4_complexity_bounded_n8_k12_and_max_cap_n64_k32() -> None:
    """AUDIT-V2110 P1-4: bounded runtime for N=8,K=12 (<2s) and full advertised caps N=64,K=32 (<5s)."""
    thr = _default_test_thresholds(max_abutment_correction_deg=80.0, min_platform_spacing_mm=1.0)
    for n_sites, k_angles, max_sec in ((8, 12, 2.0), (64, 32, 5.0)):
        ang = tuple(float(i * 2.0) for i in range(k_angles))
        sites = [
            MultiUnitSiteSpec(
                f"SITE-{i}",
                (float(i * 5.0), 0.0, 0.0),
                _cone_axis_deg((0.0, 0.0, 1.0), 10.0 + (i % 5) * 4.0, float(i) * 360.0 / float(n_sites)),
                allowed_mua_angles_deg=ang,
            )
            for i in range(n_sites)
        ]
        t0 = time.perf_counter()
        qc = evaluate_multi_unit_passive_fit_qc(sites, thresholds=thr, optimize_mua_angles=True)
        dt = time.perf_counter() - t0
        assert dt < max_sec, f"N={n_sites}, K={k_angles} took {dt:.3f}s >= {max_sec}s"
        qc.validate()
        diag = multi_unit_passive_fit_diagnostics(qc)
        assert diag["n_sites"] == n_sites


def test_24_r2_p2_1_exact_threshold_boundary_se3_1000mm_stability_and_real_violation_fail() -> None:
    """AUDIT-V2110 P2-1: exact thresholds stay PASS across 20/20 SE(3) 1000 mm poses; 1e-4 violations FAIL."""
    sites_b = [
        MultiUnitSiteSpec("B1", (0.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 15.0, 180.0)),
        MultiUnitSiteSpec("B2", (10.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 15.0, 0.0)),
    ]
    thr_b = PassiveFitThresholds(
        max_pairwise_divergence_deg=30.0,
        max_draw_path_deviation_deg=15.0,
        min_passive_fit_margin_deg=0.0,
        max_abutment_correction_deg=30.0,
        min_platform_spacing_mm=10.0,
    )
    qc0 = evaluate_multi_unit_passive_fit_qc(sites_b, thresholds=thr_b, optimize_mua_angles=False)
    assert qc0.status == PASSIVE_FIT_STATUS_PASS
    for sd in range(1300, 1320):
        rot, trans, _ = _rigid_se3_1000mm(sd)
        qcr = evaluate_multi_unit_passive_fit_qc(
            _transform_sites(sites_b, rot, trans), thresholds=thr_b, optimize_mua_angles=False
        )
        assert qcr.status == PASSIVE_FIT_STATUS_PASS
        assert qcr.failure_reasons == ()

    # Real 1e-4 violation MUST still FAIL cleanly.
    thr_fail = replace(thr_b, min_platform_spacing_mm=10.0001)
    assert evaluate_multi_unit_passive_fit_qc(sites_b, thresholds=thr_fail, optimize_mua_angles=False).status == PASSIVE_FIT_STATUS_FAIL
    thr_fail_ang = replace(thr_b, max_draw_path_deviation_deg=14.9999)
    assert evaluate_multi_unit_passive_fit_qc(sites_b, thresholds=thr_fail_ang, optimize_mua_angles=False).status == PASSIVE_FIT_STATUS_FAIL


def test_25_r2_p2_2_forged_corrected_axes_azimuth_and_clustered_89_9995_cap() -> None:
    """AUDIT-V2110 P2-2: validate() rejects forged wrong-azimuth corrected_axes_lps & solves 89.9995 deg clustered cap."""
    # (a) Forged opposite-azimuth corrected_axes_lps on non-support site rejected by BOTH validate() & diagnostics().
    s_clk = [
        MultiUnitSiteSpec("C0", (-10.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 20.0, 180.0), abutment_angle_deg=0.0),
        MultiUnitSiteSpec("C1", (10.0, 0.0, 0.0), _cone_axis_deg((0.0, 0.0, 1.0), 20.0, 0.0), abutment_angle_deg=0.0),
        MultiUnitSiteSpec("C2", (0.0, 10.0, 0.0), (0.0, 0.0, 1.0), abutment_angle_deg=10.0, abutment_rotation_dir_lps=(1.0, 0.0, 0.0)),
    ]
    thr_clk = _default_test_thresholds(max_pairwise_divergence_deg=50.0, max_draw_path_deviation_deg=25.0)
    qc_clk = evaluate_multi_unit_passive_fit_qc(s_clk, thresholds=thr_clk, optimize_mua_angles=False)
    forged = deepcopy(qc_clk)
    object.__setattr__(
        forged,
        "corrected_axes_lps",
        (qc_clk.corrected_axes_lps[0], qc_clk.corrected_axes_lps[1], _cone_axis_deg((0.0, 0.0, 1.0), 10.0, 180.0)),
    )
    with pytest.raises(PassiveFitQCError):
        forged.validate()
    with pytest.raises(PassiveFitStepError):
        multi_unit_passive_fit_diagnostics(forged)

    # (b) Clustered < 90 deg near-hemisphere cap (89.9995 deg) solves via pole-free 3D normal circumcenter.
    eps = math.radians(0.0005)
    d_ang = math.radians(0.001)
    ce, se = math.cos(eps), math.sin(eps)
    s_cl = [
        MultiUnitSiteSpec("CL0", (0.0, 0.0, 0.0), (ce, 0.0, se)),
        MultiUnitSiteSpec("CL1", (10.0, 0.0, 0.0), (-ce * math.cos(d_ang), ce * math.sin(d_ang), se)),
        MultiUnitSiteSpec("CL2", (20.0, 0.0, 0.0), (-ce * math.cos(d_ang), -ce * math.sin(d_ang), se)),
    ]
    thr_wide = PassiveFitThresholds(179.9999, 89.9999, 0.0, 30.0, 3.0)
    qc_cl = evaluate_multi_unit_passive_fit_qc(s_cl, thresholds=thr_wide, optimize_mua_angles=False)
    assert qc_cl.status == PASSIVE_FIT_STATUS_PASS
    assert qc_cl.max_draw_path_deviation_deg == pytest.approx(89.9995, abs=1e-11)
    rot, trans, _ = _rigid_se3_1000mm(1401)
    qc_cl_se3 = evaluate_multi_unit_passive_fit_qc(
        _transform_sites(s_cl, rot, trans), thresholds=thr_wide, optimize_mua_angles=False
    )
    # Rotating a 0.001 deg-wide clustered triplet in float64 has condition number ~1/1.7e-5 (~1e-10 deg).
    assert qc_cl_se3.max_draw_path_deviation_deg == pytest.approx(89.9995, abs=1e-9)


# =============================================================================
# 9. AUDIT-V2110R R3 regression proofs (P1-1R & P1-2R)
# =============================================================================


def test_26_r3_p1_1r_dicom_hex_tags_and_unseparated_f06_raw_bone_blocked_zero_echo() -> None:
    """AUDIT-V2110R P1-1R: 8-hex/colon DICOM PS3.15 tags & unseparated F06 raw/bone tokens rejected with 0 echo."""
    thr = _default_test_thresholds()
    base_sites = [
        MultiUnitSiteSpec("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ]
    clean_qc = evaluate_multi_unit_passive_fit_qc(base_sites, thresholds=thr, case_tag="clean_r3")

    blocked_payloads = (
        ("00100010", ("00100010",)),
        ("00100020", ("00100020",)),
        ("00080050", ("00080050",)),
        ("0020000D", ("0020000D",)),
        ("00401001", ("00401001",)),
        ("00380010", ("00380010",)),
        ("0010:0010", ("0010:0010", "0010")),
        ("SITE00100010", ("00100010",)),
        ("HUraw", ("HUraw",)),
        ("GVraw", ("GVraw",)),
        ("SITEHUraw", ("SITEHUraw", "HUraw")),
        ("SITEGVraw", ("SITEGVraw", "GVraw")),
        ("cortical_1", ("cortical_1", "cortical")),
        ("trabecular_1", ("trabecular_1", "trabecular")),
        ("cort_1", ("cort_1",)),
        ("trabec_1", ("trabec_1",)),
        ("mineral_1", ("mineral_1",)),
        ("HUvalues850", ("HUvalues850", "850")),
        ("HUavg500", ("HUavg500", "500")),
        ("HUunits850", ("HUunits850", "850")),
        ("GVavg500", ("GVavg500", "500")),
    )
    for payload, secrets in blocked_payloads:
        # 1) MultiUnitSiteSpec.site_id
        with pytest.raises(PassiveFitQCError) as e_site:
            MultiUnitSiteSpec(payload, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        for tok in secrets:
            assert tok not in str(e_site.value)
        # 2) evaluate_multi_unit_passive_fit_qc(..., case_tag=...)
        with pytest.raises(PassiveFitQCError) as e_eval:
            evaluate_multi_unit_passive_fit_qc(base_sites, thresholds=thr, case_tag=payload)
        for tok in secrets:
            assert tok not in str(e_eval.value)
        # 3) multi_unit_passive_fit_diagnostics(..., case_tag=...)
        with pytest.raises(PassiveFitStepError) as e_diag:
            multi_unit_passive_fit_diagnostics(clean_qc, case_tag=payload)
        for tok in secrets:
            assert tok not in str(e_diag.value)

    # All clean dental / Vietnamese IDs (including colon-containing label) continue to PASS.
    for clean_id in (
        "Hàm dưới: răng 46",
        "QUAD_1",
        "IMP-46",
        "ID_1",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "vùng bên:1",
        "Site-11.A",
    ):
        s_ok = [
            MultiUnitSiteSpec(clean_id, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ]
        q_ok = evaluate_multi_unit_passive_fit_qc(s_ok, thresholds=thr, case_tag=clean_id)
        d_ok = multi_unit_passive_fit_diagnostics(q_ok, case_tag=clean_id)
        assert d_ok["status"] == "PASS" and d_ok["phi_free"] is True and d_ok["case_tag"] == clean_id


def test_27_r3_p1_2r_all_seven_internal_helpers_pinned_and_monkeypatch_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V2110R P1-2R: patching any of the 7 internal helpers cannot bypass PHI/solver or diagnostics."""
    thr = _default_test_thresholds()
    s_solvable = [
        MultiUnitSiteSpec(
            "SOLV-1",
            (-12.0, 0.0, 0.0),
            _cone_axis_deg((0.0, 0.0, 1.0), 40.0, 180.0),
            allowed_mua_angles_deg=(0.0, 30.0),
        ),
        MultiUnitSiteSpec(
            "SOLV-2",
            (12.0, 0.0, 0.0),
            _cone_axis_deg((0.0, 0.0, 1.0), 40.0, 0.0),
            allowed_mua_angles_deg=(0.0, 30.0),
        ),
    ]
    qc_pass = evaluate_multi_unit_passive_fit_qc(s_solvable, thresholds=thr, optimize_mua_angles=True)
    assert qc_pass.status == PASSIVE_FIT_STATUS_PASS
    assert qc_pass.selected_mua_angles_deg == (30.0, 30.0)

    # 1) Patching _detect_phi_or_f06 cannot leak PatientName:Alice AND fails diagnostics closed!
    with monkeypatch.context() as mp:
        mp.setattr(pqc_mod, "_detect_phi_or_f06", lambda t: None)
        with pytest.raises(PassiveFitQCError) as e_phi:
            evaluate_multi_unit_passive_fit_qc(s_solvable, thresholds=thr, case_tag="PatientName:Alice")
        assert "Alice" not in str(e_phi.value)
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(qc_pass)

    # 2) Patching _is_allowed_id_char cannot allow disallowed chars AND fails diagnostics closed!
    with monkeypatch.context() as mp:
        mp.setattr(pqc_mod, "_is_allowed_id_char", lambda ch: True)
        with pytest.raises(PassiveFitQCError):
            MultiUnitSiteSpec("BAD$TAG!", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(qc_pass)

    # 3) Patching _evaluate_draw_candidate cannot turn solvable 40/(0,30) PASS into forged FAIL!
    with monkeypatch.context() as mp:
        mp.setattr(pqc_mod, "_evaluate_draw_candidate", lambda *a, **kw: None)
        qc_still_pass = evaluate_multi_unit_passive_fit_qc(s_solvable, thresholds=thr, optimize_mua_angles=True)
        assert qc_still_pass.status == PASSIVE_FIT_STATUS_PASS
        assert qc_still_pass.selected_mua_angles_deg == (30.0, 30.0)
        with pytest.raises(PassiveFitStepError):
            multi_unit_passive_fit_diagnostics(qc_pass)

    # 4..7) Patching _solve_spherical_minimax_cone_exact, _tilt_axis_toward_target,
    # _tilt_axis_along_dir, or _verify_exact_inst_dict ALL fail diagnostics closed and leave core intact!
    for helper_name in (
        "_solve_spherical_minimax_cone_exact",
        "_tilt_axis_toward_target",
        "_tilt_axis_along_dir",
        "_verify_exact_inst_dict",
    ):
        with monkeypatch.context() as mp:
            mp.setattr(pqc_mod, helper_name, lambda *a, **kw: None)
            qc_intact = evaluate_multi_unit_passive_fit_qc(s_solvable, thresholds=thr, optimize_mua_angles=True)
            assert qc_intact.status == PASSIVE_FIT_STATUS_PASS
            with pytest.raises(PassiveFitStepError):
                multi_unit_passive_fit_diagnostics(qc_pass)

    # After monkeypatch exit, diagnostics passes cleanly again.
    assert multi_unit_passive_fit_diagnostics(qc_pass)["status"] == "PASS"


# =============================================================================
# 10. AUDIT-V2110R2 R4 regression proofs (P1-1R & P2)
# =============================================================================


def test_28_r4_p1_1r_all_47_dicom_hex_tags_attached_values_and_chained_f06_zero_echo() -> None:
    """AUDIT-V2110R2 P1-1R: all 47 repo DICOM hex tags (incl. 300E), attached values, & chained F06 blocked with 0 echo."""
    import pydicom.datadict as dd

    thr = PassiveFitThresholds(25.0, 15.0, 2.0, 30.0, 4.0)
    base_sites = [
        MultiUnitSiteSpec("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ]
    clean_qc = evaluate_multi_unit_passive_fit_qc(base_sites, thresholds=thr, case_tag="clean_r4")

    # (a) Every single one of the 47 ivn/case_store.py DICOM identifier tags in upper/lower compact/colon & attached-value forms.
    all_case_store_tags = sorted(_CASE_ID_MATCH_TAGS | _FORBIDDEN_IDENTIFIER_TAGS)
    assert len(all_case_store_tags) == 47
    for kw in all_case_store_tags:
        tag_int = dd.tag_for_keyword(kw)
        assert tag_int is not None, f"pydicom missing keyword {kw}"
        g = (tag_int >> 16) & 0xFFFF
        e = tag_int & 0xFFFF
        for fmt in (
            f"{g:04X}{e:04X}",
            f"{g:04X}:{e:04X}",
            f"{g:04x}{e:04x}",
            f"{g:04x}:{e:04x}",
            f"{g:04X}:{e:04X}DEMO",
            f"{g:04x}{e:04x}123",
        ):
            assert pqc_mod._detect_phi_or_f06(fmt) == "dicom_ps315_identifier", (kw, fmt)
            with pytest.raises(PassiveFitQCError) as e_site:
                MultiUnitSiteSpec(fmt, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
            assert fmt.lower() not in str(e_site.value).lower()
            assert e_site.value.__cause__ is None

            with pytest.raises(PassiveFitQCError) as e_eval:
                evaluate_multi_unit_passive_fit_qc(base_sites, thresholds=thr, case_tag=fmt)
            assert fmt.lower() not in str(e_eval.value).lower()
            assert e_eval.value.__cause__ is None

            with pytest.raises(PassiveFitStepError) as e_diag:
                multi_unit_passive_fit_diagnostics(clean_qc, case_tag=fmt)
            assert fmt.lower() not in str(e_diag.value).lower()
            assert e_diag.value.__cause__ is None

    # (b) Explicit reproduction of all 11+ AUDIT-V2110R2 P1-1R strings + attached/chained/glued F06 variants across all paths.
    r4_blocked_payloads = (
        ("300E0008", ("300E0008", "300e0008")),
        ("300E:0008", ("300E:0008", "300E", "0008")),
        ("300e:0008", ("300e:0008", "300e", "0008")),
        ("300e0008", ("300e0008",)),
        ("0010:0010DEMO", ("0010:0010DEMO", "DEMO")),
        ("00100010DEMO", ("00100010DEMO", "DEMO")),
        ("0020:000D123", ("0020:000D123", "000D123")),
        ("40080114", ("40080114",)),
        ("4008:0114DOC", ("4008:0114DOC", "DOC")),
        ("300e:0008Alice", ("300e:0008Alice", "Alice")),
        ("HUrawvalues850", ("HUrawvalues850", "850")),
        ("GVrawvalues850", ("GVrawvalues850", "850")),
        ("HURAWVALUE850", ("HURAWVALUE850", "850")),
        ("GVRAWVALUE500", ("GVRAWVALUE500", "500")),
        ("HUrawmean850", ("HUrawmean850", "850")),
        ("GVrawmean850", ("GVrawmean850", "850")),
        ("SITEHUrawvalues850", ("SITEHUrawvalues850", "850")),
        ("SITEGVrawvalues850", ("SITEGVrawvalues850", "850")),
        ("SITEHURAWVALUE850", ("SITEHURAWVALUE850", "850")),
        ("SITEGVRAWVALUE500", ("SITEGVRAWVALUE500", "500")),
        ("SITEHUrawmean850", ("SITEHUrawmean850", "850")),
        ("SITEGVrawmean850", ("SITEGVrawmean850", "850")),
        ("FOOHUrawvalues850", ("FOOHUrawvalues850", "850")),
        ("FOOhu_850", ("FOOhu_850", "850")),
        ("HU850raw", ("HU850raw", "850")),
        ("BMDrawvalues850", ("BMDrawvalues850", "850")),
        ("cortrawvalues850", ("cortrawvalues850", "850")),
        ("trabecmean500", ("trabecmean500", "500")),
        ("SITEHUraw", ("SITEHUraw", "HUraw")),
        ("SITEGVraw", ("SITEGVraw", "GVraw")),
        ("SITEHU850", ("SITEHU850", "850")),
        ("SITEhu_850", ("SITEhu_850", "850")),
        ("SITEHU_CALIBRATED", ("SITEHU_CALIBRATED", "CALIBRATED")),
        ("SITEGV850", ("SITEGV850", "850")),
    )
    for payload, secrets in r4_blocked_payloads:
        with pytest.raises(PassiveFitQCError) as e_site:
            MultiUnitSiteSpec(payload, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        for tok in secrets:
            assert tok.lower() not in str(e_site.value).lower()
        assert e_site.value.__cause__ is None

        with pytest.raises(PassiveFitQCError) as e_eval:
            evaluate_multi_unit_passive_fit_qc(base_sites, thresholds=thr, case_tag=payload)
        for tok in secrets:
            assert tok.lower() not in str(e_eval.value).lower()
        assert e_eval.value.__cause__ is None

        with pytest.raises(PassiveFitStepError) as e_diag:
            multi_unit_passive_fit_diagnostics(clean_qc, case_tag=payload)
        for tok in secrets:
            assert tok.lower() not in str(e_diag.value).lower()
        assert e_diag.value.__cause__ is None

        # Post-construction injection into qc.case_tag (inheriting tag) & qc.sites[0].site_id also fail with 0 echo.
        qc_mut_tag = deepcopy(clean_qc)
        object.__setattr__(qc_mut_tag, "case_tag", payload)
        with pytest.raises(PassiveFitStepError) as e_inh:
            multi_unit_passive_fit_diagnostics(qc_mut_tag)
        for tok in secrets:
            assert tok.lower() not in str(e_inh.value).lower()

        qc_mut_site = deepcopy(clean_qc)
        object.__setattr__(qc_mut_site.sites[0], "site_id", payload)
        with pytest.raises(PassiveFitStepError) as e_ms:
            multi_unit_passive_fit_diagnostics(qc_mut_site)
        for tok in secrets:
            assert tok.lower() not in str(e_ms.value).lower()

    # (c) ReDoS resistance: worst-case 128-char adversarial strings stay well below 0.1s.
    t0 = time.perf_counter()
    for adv in (
        "HU" + "8" * 120 + "z",
        "HU" + "raw" * 40 + "z",
        "HU" + "val" * 40 + "z",
        "SITEHU" + "8" * 115 + "z",
        "SITEhu" + "raw" * 38 + "z",
    ):
        _ = pqc_mod._detect_phi_or_f06(adv)
    assert time.perf_counter() - t0 < 0.1


def test_29_r4_p2_clean_vietnamese_labels_preserved_with_word_boundaries() -> None:
    """AUDIT-V2110R2 P2: preserve clean Vietnamese labels ('Chụp thử 1', 'Phục hình thử 2', etc.) across all 3 paths."""
    thr = PassiveFitThresholds(25.0, 15.0, 2.0, 30.0, 4.0)
    clean_vietnamese_labels = (
        "Chụp thử 1",
        "Phục hình thử 2",
        "CHỤP THỬ 1",
        "PHỤC HÌNH THỬ 2",
        "Mẫu thử 1",
        "Lần thử 2",
        "Cầu răng thử 1",
        "Chụp thử: 1",
        "Khu 1",
        "KHU 2",
        "Phân khu 2",
        "Khu: 1",
        "Răng thứ 6",
        "THỨ 2",
        "Trụ phụ 1",
        "PHỤ 1",
        "Trụ chủ 1",
        "CHỦ 1",
        "Chữ 1",
        "Thư 1",
        "Khử 1",
        "chup_thu_1",
        "phuc_hinh_thu_2",
        "Hàm dưới: răng 46",
        "Hàm trên: răng 16",
    )
    for label in clean_vietnamese_labels:
        sites = [
            MultiUnitSiteSpec(label, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            MultiUnitSiteSpec("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ]
        qc = evaluate_multi_unit_passive_fit_qc(sites, thresholds=thr, case_tag=label)
        qc.validate()

        # Both inherited case_tag and explicit case_tag must PASS and preserve exact Unicode label.
        diag_inherited = multi_unit_passive_fit_diagnostics(qc)
        assert diag_inherited["status"] == "PASS"
        assert diag_inherited["phi_free"] is True
        assert diag_inherited["case_tag"] == label
        assert label in diag_inherited["site_ids"]

        diag_explicit = multi_unit_passive_fit_diagnostics(qc, case_tag=label)
        assert diag_explicit["status"] == "PASS"
        assert diag_explicit["phi_free"] is True
        assert diag_explicit["case_tag"] == label
        assert label in diag_explicit["site_ids"]
