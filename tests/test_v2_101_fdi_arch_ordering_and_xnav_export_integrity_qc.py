"""Wave 14 Work Package V2-101 tests:
- BSP-M5: SE(3)-invariant FDI arch-order anatomical consistency QC (`ivn.fdi_assign`)
- BSP-M9: Deep recursive X-Nav dynamic navigation export schema & SO(3) integrity QC (`ivn.xnav_case_export`)
- Read-only tamper-proof PHI-free integrity summary (`ImplantVNLib.logic.real_fdi`)
"""
from __future__ import annotations

import collections
import copy
import dataclasses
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

from ivn.fdi_assign import (  # noqa: E402
    ArchFdiConsistencyQC,
    FdiAssignError,
    evaluate_arch_fdi_anatomical_ordering,
)
from ivn.nav_export import NavExportError  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ivn.xnav_case_export import (  # noqa: E402
    NAV_PLAN_NAME,
    XNAV_JSON_NAME,
    XNavExportIntegrityQC,
    export_xnav_research,
    verify_xnav_case_export_integrity,
)
from ImplantVNLib.logic.real_fdi import (  # noqa: E402
    FdiNavIntegrityError,
    fdi_and_xnav_integrity_summary,
    suggest_edentulous_site,
)


# ---------------------------------------------------------------------------
# Helpers & synthetic analytic phantoms
# ---------------------------------------------------------------------------

class _EvilInt(int):
    pass


class _EvilFloat(float):
    pass


class _EvilNPFloat(np.float64):
    pass


class _EvilNPInt(np.int64):
    pass


class _EvilStr(str):
    def __new__(cls, clean: str, secret: str) -> "_EvilStr":
        obj = super().__new__(cls, clean)
        obj._secret = secret
        return obj

    def __str__(self) -> str:
        return self._secret


class _EvilDict(dict):
    pass


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    q = q @ np.diag(d)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def _make_symmetric_arch_lps(
    jaw: str,
    *,
    skip: Tuple[int, ...] = (),
    z_plane_mm: float = 0.0,
) -> Dict[int, Tuple[float, float, float]]:
    """Analytic horseshoe arch in canonical CBCT_LPS:
    -X = Patient Right (Q1/Q4), +X = Patient Left (Q2/Q3), -Y = Anterior, +Z = Superior.
    Half-arch angles run strictly from 10 deg (slot 1) to 115 deg (slot 8) on an ellipse (a_x=28, b_y=32).
    """
    r_quad, l_quad = (1, 2) if jaw == "upper" else (4, 3)
    angles_deg = (10.0, 23.0, 37.0, 52.0, 67.0, 83.0, 99.0, 115.0)
    rx, ry = 28.0, 32.0
    pts: Dict[int, Tuple[float, float, float]] = {}
    for slot_idx, ang_deg in enumerate(angles_deg, start=1):
        th = math.radians(ang_deg)
        r_lat = rx * math.sin(th)      # > 0
        a_ant = ry * math.cos(th)      # > 0 anterior, < 0 posterior
        # Canonical CBCT_LPS: patient right = -X, patient left = +X, anterior = -Y
        fdi_r = r_quad * 10 + slot_idx
        fdi_l = l_quad * 10 + slot_idx
        if fdi_r not in skip:
            pts[fdi_r] = (-r_lat, -a_ant, z_plane_mm)
        if fdi_l not in skip:
            pts[fdi_l] = (+r_lat, -a_ant, z_plane_mm)
    return pts


def _make_valid_xnav_dict(
    *,
    length_mm: float = 10.0,
    diameter_mm: float = 4.0,
    matrix_4x4: Any = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    mat = (
        [[1.0, 0.0, 0.0, 12.5], [0.0, 1.0, 0.0, -8.0], [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0]]
        if matrix_4x4 is None
        else matrix_4x4
    )
    payload: Dict[str, Any] = {
        "schema": "implantvn.xnav_fixture",
        "label": "RESEARCH ONLY - NOT FOR CLINICAL USE",
        "approval": "not_approved",
        "coordinate_system": "CBCT_LPS",
        "unit": "mm",
        "implants": [
            {
                "id": "IMP-46",
                "fdi": 46,
                "identifier": 30,
                "length_mm": length_mm,
                "diameter_mm": diameter_mm,
                "matrix_4x4": mat,
            }
        ],
    }
    if extra:
        payload.update(extra)
    return payload


def _snapshot_review_graph(g: ReviewGraph) -> Tuple[Dict[str, Tuple[str, int, str]], List[Dict[str, Any]]]:
    arts = {k: (v.state, v.version, v.kind) for k, v in g.a.items()}
    return arts, copy.deepcopy(g.log)


# ---------------------------------------------------------------------------
# Section A: FDI Arch-Order Anatomical Consistency QC (`ivn/fdi_assign.py`)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("jaw", ["upper", "lower"])
def test_01_valid_full_arch_upper_and_lower_pass_with_analytic_metrics(jaw: str) -> None:
    pts = _make_symmetric_arch_lps(jaw, z_plane_mm=12.0 if jaw == "upper" else -8.0)
    occ = (0.0, 0.0, 1.0 if jaw == "lower" else -1.0)
    qc = evaluate_arch_fdi_anatomical_ordering(
        pts,
        jaw=jaw,
        occlusal_axis_lps=occ,
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=5.0,
        max_bilateral_asymmetry_mm=0.0,
    )
    assert qc.status == "PASS" and qc.passed is True
    assert qc.jaw == jaw
    assert qc.n_teeth == 16 and qc.n_adjacent_pairs == 15 and qc.n_bilateral_pairs == 8
    assert qc.quadrant_side_passed is True and qc.quadrant_side_violations == ()
    assert qc.monotonic_order_passed is True and qc.monotonic_order_violations == ()
    assert qc.adjacent_spacing_passed is True
    assert qc.bilateral_symmetry_passed is True
    assert qc.failure_reasons == ()
    assert qc.measurement_label == "ESTIMATED"
    assert qc.review_status == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.right_axis_lps == pytest.approx((-1.0, 0.0, 0.0), abs=1e-12)
    assert qc.anterior_axis_lps == pytest.approx((0.0, -1.0, 0.0), abs=1e-12)
    assert qc.occlusal_axis_lps == pytest.approx(occ, abs=1e-12)
    # Analytic bilateral symmetry = exact 0.0 mm
    assert qc.max_bilateral_asymmetry_mm_measured == pytest.approx(0.0, abs=1e-12)
    # Analytic minimum adjacent distance across consecutive arch-order teeth
    exp_dists = [
        math.hypot(
            pts[b][0] - pts[a][0],
            pts[b][1] - pts[a][1],
            pts[b][2] - pts[a][2],
        )
        for a, b in zip(qc.ordered_fdis[:-1], qc.ordered_fdis[1:])
    ]
    assert qc.min_adjacent_spacing_mm_measured == pytest.approx(min(exp_dists), abs=1e-12)


@pytest.mark.parametrize(
    "jaw,skip,exp_n,exp_bilat",
    [
        ("lower", (46, 38, 48), 13, 6),
        ("upper", (16, 17, 22), 13, 5),
        ("lower", (31, 32, 33, 34, 35, 36, 37, 38), 8, 0),  # unilateral Q4 only
        ("upper", (11, 12, 13, 14, 15, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28), 1, 0),  # single site 16
    ],
)
def test_02_valid_partial_and_single_site_arches_pass(
    jaw: str, skip: Tuple[int, ...], exp_n: int, exp_bilat: int
) -> None:
    pts = _make_symmetric_arch_lps(jaw, skip=skip)
    qc = evaluate_arch_fdi_anatomical_ordering(
        pts,
        jaw=jaw,
        occlusal_axis_lps=(0.0, 0.0, 1.0 if jaw == "lower" else -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=1.0,
    )
    assert qc.status == "PASS" and qc.passed is True
    assert qc.n_teeth == exp_n
    assert qc.n_bilateral_pairs == exp_bilat
    if exp_n == 1:
        assert qc.min_adjacent_spacing_mm_measured is None
        assert qc.min_adjacent_pair_fdi is None
    if exp_bilat == 0:
        assert qc.max_bilateral_asymmetry_mm_measured is None
        assert qc.max_bilateral_pair_fdi is None


def test_03_flat_anterior_inward_molar_and_shifted_ap_midline_pass() -> None:
    # Flat anterior incisors (11, 12 at identical y=-30), parallel posterior, inward-curving 18,
    # and midline shifted far anteriorly (at incisor line) or posteriorly (at condyles).
    pts = {
        11: (-4.0, -30.0, 0.0),
        12: (-11.0, -30.0, 0.0),
        16: (-26.0, 0.0, 0.0),
        17: (-26.0, 10.0, 0.0),
        18: (-23.0, 19.0, 0.0),
        21: (4.0, -30.0, 0.0),
        22: (11.0, -30.0, 0.0),
        26: (26.0, 0.0, 0.0),
        27: (26.0, 10.0, 0.0),
        28: (23.0, 19.0, 0.0),
    }
    for mid_y in (-35.0, -30.0, 0.0, 50.0):
        qc = evaluate_arch_fdi_anatomical_ordering(
            pts,
            jaw="upper",
            occlusal_axis_lps=(0.0, 0.0, -1.0),
            midline_lps=(0.0, mid_y, 5.0),
            anterior_dir_lps=(0.0, -1.0, 0.0),
            min_adjacent_spacing_mm=5.0,
            max_bilateral_asymmetry_mm=1e-12,
        )
        assert qc.status == "PASS"
        assert qc.monotonic_order_passed is True
        assert qc.max_bilateral_asymmetry_mm_measured == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("jaw", ["upper", "lower"])
def test_04_swapped_left_right_quadrants_fail(jaw: str) -> None:
    pts = _make_symmetric_arch_lps(jaw)
    # Mirror X (patient-left <-> patient-right swapped) while keeping FDI labels unchanged!
    swapped = {fdi: (-p[0], p[1], p[2]) for fdi, p in pts.items()}
    qc = evaluate_arch_fdi_anatomical_ordering(
        swapped,
        jaw=jaw,
        occlusal_axis_lps=(0.0, 0.0, 1.0 if jaw == "lower" else -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=5.0,
    )
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.quadrant_side_passed is False
    assert set(qc.quadrant_side_violations) == set(pts.keys())
    assert "quadrant_left_right_side_violation" in qc.failure_reasons


def test_05_single_tooth_on_midline_or_wrong_side_fails() -> None:
    pts = _make_symmetric_arch_lps("lower")
    # Place 41 right on sagittal midline r == 0.0 -> must FAIL
    pts_mid = dict(pts)
    pts_mid[41] = (0.0, pts[41][1], pts[41][2])
    qc_mid = evaluate_arch_fdi_anatomical_ordering(
        pts_mid,
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=1.0,
        max_bilateral_asymmetry_mm=10.0,
    )
    assert qc_mid.status == "FAIL"
    assert qc_mid.quadrant_side_violations == (41,)

    # Swap just 36 <-> 46 contralateral labels -> both violate quadrant side!
    pts_swap_pair = dict(pts)
    pts_swap_pair[36], pts_swap_pair[46] = pts[46], pts[36]
    qc_pair = evaluate_arch_fdi_anatomical_ordering(
        pts_swap_pair,
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=1.0,
        max_bilateral_asymmetry_mm=100.0,
    )
    assert qc_pair.status == "FAIL"
    assert set(qc_pair.quadrant_side_violations) == {36, 46}


@pytest.mark.parametrize(
    "jaw,fdi_a,fdi_b",
    [
        ("lower", 45, 46),
        ("lower", 31, 32),
        ("upper", 15, 16),
        ("upper", 23, 24),
    ],
)
def test_06_transposed_tooth_numbering_fails_monotonic_order(jaw: str, fdi_a: int, fdi_b: int) -> None:
    pts = _make_symmetric_arch_lps(jaw)
    pts[fdi_a], pts[fdi_b] = pts[fdi_b], pts[fdi_a]
    qc = evaluate_arch_fdi_anatomical_ordering(
        pts,
        jaw=jaw,
        occlusal_axis_lps=(0.0, 0.0, 1.0 if jaw == "lower" else -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=1.0,
        max_bilateral_asymmetry_mm=50.0,
    )
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.quadrant_side_passed is True
    assert qc.monotonic_order_passed is False
    assert (fdi_a, fdi_b) in qc.monotonic_order_violations
    assert "quadrant_mesial_distal_order_violation" in qc.failure_reasons


def test_07_contralateral_asymmetry_analytic_distance_and_fail() -> None:
    pts = _make_symmetric_arch_lps("upper")
    # Shift 26 by (dx=3.0, dy=4.0, dz=0.0) -> exact 5.0 mm mirror asymmetry against 16!
    x26, y26, z26 = pts[26]
    pts[26] = (x26 + 3.0, y26 + 4.0, z26)
    qc_fail = evaluate_arch_fdi_anatomical_ordering(
        pts,
        jaw="upper",
        occlusal_axis_lps=(0.0, 0.0, -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=3.0,
        max_bilateral_asymmetry_mm=4.999,
    )
    assert qc_fail.status == "FAIL"
    assert qc_fail.bilateral_symmetry_passed is False
    assert qc_fail.max_bilateral_asymmetry_mm_measured == pytest.approx(5.0, abs=1e-12)
    assert qc_fail.max_bilateral_pair_fdi == (16, 26)
    assert "bilateral_mirror_asymmetry_exceeds_maximum" in qc_fail.failure_reasons

    # Exact threshold == 5.0 -> PASS
    qc_pass = evaluate_arch_fdi_anatomical_ordering(
        pts,
        jaw="upper",
        occlusal_axis_lps=(0.0, 0.0, -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=3.0,
        max_bilateral_asymmetry_mm=5.0,
    )
    assert qc_pass.status == "PASS" and qc_pass.bilateral_symmetry_passed is True


def test_08_adjacent_crowding_analytic_distance_and_fail() -> None:
    pts = {
        44: (-20.0, -12.0, 0.0),
        45: (-24.0, -4.0, 0.0),
        46: (-24.0, -1.5, 0.0),  # exact 2.5 mm posterior to 45
        34: (20.0, -12.0, 0.0),
        35: (24.0, -4.0, 0.0),
        36: (24.0, -1.5, 0.0),
    }
    qc_fail = evaluate_arch_fdi_anatomical_ordering(
        pts,
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=3.0,
        max_bilateral_asymmetry_mm=1.0,
    )
    assert qc_fail.status == "FAIL"
    assert qc_fail.adjacent_spacing_passed is False
    assert qc_fail.min_adjacent_spacing_mm_measured == pytest.approx(2.5, abs=1e-12)
    assert qc_fail.min_adjacent_pair_fdi in ((46, 45), (35, 36))
    assert "adjacent_site_spacing_below_minimum" in qc_fail.failure_reasons

    # Exact boundary == 2.5 -> PASS
    qc_eq = evaluate_arch_fdi_anatomical_ordering(
        pts,
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=2.5,
        max_bilateral_asymmetry_mm=1.0,
    )
    assert qc_eq.status == "PASS"


@pytest.mark.parametrize("jaw", ["upper", "lower"])
def test_09_se3_1000mm_and_permutation_invariance_arch_fdi(jaw: str) -> None:
    base_pts = _make_symmetric_arch_lps(jaw, skip=(46,) if jaw == "lower" else (16,))
    # Introduce controlled 2.25 mm asymmetry on one tooth so both metrics are non-zero.
    t_key = 35 if jaw == "lower" else 25
    x0, y0, z0 = base_pts[t_key]
    base_pts[t_key] = (x0 + 1.5, y0 - 1.0, z0 + 1.3228756555322954)

    mid0 = np.array([2.0, -3.5, 4.25], dtype=np.float64)
    occ0 = np.array([0.0, 0.0, 1.0 if jaw == "lower" else -1.0], dtype=np.float64)
    ant0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    pts0 = {k: tuple(float(v) for v in (np.array(p) + mid0)) for k, p in base_pts.items()}

    ref = evaluate_arch_fdi_anatomical_ordering(
        pts0,
        jaw=jaw,
        occlusal_axis_lps=occ0,
        midline_lps=mid0,
        anterior_dir_lps=ant0,
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=5.0,
    )
    assert ref.status == "PASS"

    rng = np.random.default_rng(101 if jaw == "lower" else 202)
    for trial in range(12):
        R = _random_so3(1000 + trial)
        t = rng.normal(size=3)
        t = (t / np.linalg.norm(t)) * 1000.0
        keys = list(pts0.keys())
        rng.shuffle(keys)
        pts_t = {k: tuple(float(v) for v in (R @ np.array(pts0[k]) + t)) for k in keys}
        qc_t = evaluate_arch_fdi_anatomical_ordering(
            pts_t,
            jaw=jaw,
            occlusal_axis_lps=R @ occ0,
            midline_lps=R @ mid0 + t,
            anterior_dir_lps=R @ ant0,
            min_adjacent_spacing_mm=4.0,
            max_bilateral_asymmetry_mm=5.0,
        )
        assert qc_t.status == ref.status
        assert qc_t.ordered_fdis == ref.ordered_fdis
        assert qc_t.quadrant_side_violations == ref.quadrant_side_violations
        assert qc_t.monotonic_order_violations == ref.monotonic_order_violations
        assert abs(qc_t.min_adjacent_spacing_mm_measured - ref.min_adjacent_spacing_mm_measured) < 1e-11
        assert abs(qc_t.max_bilateral_asymmetry_mm_measured - ref.max_bilateral_asymmetry_mm_measured) < 1e-11


def test_10_arch_fdi_zero_hardcoded_defaults_and_strict_fdi_validation() -> None:
    pts = _make_symmetric_arch_lps("lower")
    # Every clinical / anatomical kwarg is mandatory (no hidden defaults).
    with pytest.raises(TypeError):
        evaluate_arch_fdi_anatomical_ordering(pts)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        evaluate_arch_fdi_anatomical_ordering(
            pts,
            jaw="lower",
            occlusal_axis_lps=(0, 0, 1),
            midline_lps=(0, 0, 0),
            anterior_dir_lps=(0, -1, 0),
            min_adjacent_spacing_mm=4.0,
        )  # type: ignore[call-arg]

    base_kw = dict(
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=5.0,
    )
    # Invalid FDI codes: wrong jaw, out of range, bool, float, EvilInt, EvilNPInt, duplicates, empty
    bad_inputs: List[Any] = [
        {},
        [],
        {16: (-25.0, 0.0, 0.0)},                  # upper FDI in lower jaw
        {0: (-25.0, 0.0, 0.0)},
        {30: (-25.0, 0.0, 0.0)},
        {39: (-25.0, 0.0, 0.0)},
        {51: (-25.0, 0.0, 0.0)},
        {True: (-25.0, 0.0, 0.0)},
        {np.bool_(True): (-25.0, 0.0, 0.0)},
        {46.0: (-25.0, 0.0, 0.0)},
        {_EvilInt(46): (-25.0, 0.0, 0.0)},
        {_EvilNPInt(46): (-25.0, 0.0, 0.0)},
        [(46, (-25.0, 0.0, 0.0)), (46, (-26.0, 1.0, 0.0))],
        [(46, (-25.0, 0.0, 0.0)), (np.int64(46), (-26.0, 1.0, 0.0))],
        "46",
        None,
    ]
    for bad in bad_inputs:
        with pytest.raises(FdiAssignError):
            evaluate_arch_fdi_anatomical_ordering(bad, **base_kw)

    # Wrong jaw string / EvilStr / collinear axes / bad thresholds
    for bad_kw in (
        {**base_kw, "jaw": "both"},
        {**base_kw, "jaw": _EvilStr("lower", "lower")},
        {**base_kw, "anterior_dir_lps": (0.0, 0.0, 1.0)},          # collinear with occlusal
        {**base_kw, "anterior_dir_lps": (0.0, 0.0, -1.0)},         # anti-parallel
        {**base_kw, "occlusal_axis_lps": (0.0, 0.0, 0.0)},
        {**base_kw, "min_adjacent_spacing_mm": 0.0},
        {**base_kw, "min_adjacent_spacing_mm": -1.0},
        {**base_kw, "max_bilateral_asymmetry_mm": -0.01},
        {**base_kw, "min_adjacent_spacing_mm": True},
        {**base_kw, "max_bilateral_asymmetry_mm": False},
        {**base_kw, "min_adjacent_spacing_mm": _EvilFloat(4.0)},
        {**base_kw, "min_adjacent_spacing_mm": _EvilNPFloat(4.0)},
        {**base_kw, "min_adjacent_spacing_mm": 10**400},
        {**base_kw, "min_adjacent_spacing_mm": 1e200},
        {**base_kw, "min_adjacent_spacing_mm": float("nan")},
        {**base_kw, "min_adjacent_spacing_mm": float("inf")},
    ):
        with pytest.raises(FdiAssignError):
            evaluate_arch_fdi_anatomical_ordering(pts, **bad_kw)


def test_11_arch_fdi_adversarial_containers_bools_overflow_and_numpy_scalars() -> None:
    # Standard NumPy scalars + clean UserList/deque ARE accepted.
    clean_pts = {
        np.int64(46): collections.UserList([np.float64(-25.0), np.float32(-1.0), np.int32(0)]),
        np.int32(36): collections.deque([np.float64(25.0), np.float64(-1.0), 0.0]),
    }
    qc = evaluate_arch_fdi_anatomical_ordering(
        clean_pts,
        jaw="lower",
        occlusal_axis_lps=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        midline_lps=collections.deque([0.0, 0.0, 0.0]),
        anterior_dir_lps=collections.UserList([0.0, -1.0, 0.0]),
        min_adjacent_spacing_mm=np.float64(5.0),
        max_bilateral_asymmetry_mm=np.float32(0.5),
    )
    assert qc.status == "PASS"

    def _inf_gen():
        while True:
            yield 1.0

    bad_coords: List[Any] = [
        collections.UserList([-25.0, True, 0.0]),
        collections.deque([-25.0, np.bool_(False), 0.0]),
        np.array([-25.0, True, 0.0], dtype=object),
        np.array([True, False, True], dtype=bool),
        [-25.0, 10**400, 0.0],
        [-25.0, 1e200, 0.0],
        [-25.0, float("nan"), 0.0],
        [-25.0, float("-inf"), 0.0],
        [-25.0, _EvilFloat(0.0), 0.0],
        [-25.0, _EvilNPFloat(0.0), 0.0],
        [-25.0, _EvilInt(0), 0.0],
        _inf_gen(),
        [-25.0, 0.0],
        [-25.0, 0.0, 0.0, 1.0],
    ]
    for bad in bad_coords:
        with pytest.raises(FdiAssignError):
            evaluate_arch_fdi_anatomical_ordering(
                {46: bad},
                jaw="lower",
                occlusal_axis_lps=(0.0, 0.0, 1.0),
                midline_lps=(0.0, 0.0, 0.0),
                anterior_dir_lps=(0.0, -1.0, 0.0),
                min_adjacent_spacing_mm=3.0,
                max_bilateral_asymmetry_mm=1.0,
            )

    # Extreme 1e200 axis vector must raise FdiAssignError (never raw OverflowError).
    with pytest.raises(FdiAssignError):
        evaluate_arch_fdi_anatomical_ordering(
            {46: (-25.0, 0.0, 0.0)},
            jaw="lower",
            occlusal_axis_lps=(1e200, 0.0, 0.0),
            midline_lps=(0.0, 0.0, 0.0),
            anterior_dir_lps=(0.0, -1.0, 0.0),
            min_adjacent_spacing_mm=3.0,
            max_bilateral_asymmetry_mm=1.0,
        )


# ---------------------------------------------------------------------------
# Section B: X-Nav Dynamic Navigation Export Integrity QC (`ivn/xnav_case_export.py`)
# ---------------------------------------------------------------------------

def test_12_xnav_integrity_pass_on_real_export_xnav_research_outputs(tmp_path: Path) -> None:
    vol = np.arange(8 * 8 * 8, dtype=np.int16).reshape((8, 8, 8))
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    files = export_xnav_research(
        tmp_path / "xnav_out",
        case_id="SYNTH-V2101-01",
        site_fdi=46,
        volume=vol,
        implant_id="IMP-46",
        platform_lps=(2.0, 2.0, 3.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.1,
        length_mm=10.5,
        catalog_ref="SYNTH-4.1x10.5",
        image_affine_lps=aff,
    )
    # Check both xnav_research_RESEARCH_ONLY.json and nav_plan_RESEARCH_ONLY.json (str AND dict)
    for fname, exp_ntf, exp_has_dia in ((XNAV_JSON_NAME, 2, False), (NAV_PLAN_NAME, 1, True)):
        raw_text = files[fname].read_text(encoding="utf-8")
        for inp in (raw_text, json.loads(raw_text)):
            qc = verify_xnav_case_export_integrity(
                inp,
                min_implant_length_mm=6.0,
                max_implant_length_mm=18.0,
                min_implant_diameter_mm=3.0,
                max_implant_diameter_mm=6.0,
            )
            assert qc.status == "PASS" and qc.passed is True
            assert qc.n_implants == 1
            assert qc.n_transforms_checked == exp_ntf
            assert qc.n_failed_transforms == 0
            assert qc.max_orthogonality_err <= 1e-12
            assert qc.min_matrix_det == pytest.approx(1.0, abs=1e-12)
            assert qc.max_bottom_row_err == pytest.approx(0.0, abs=1e-12)
            assert qc.min_length_mm_measured == pytest.approx(10.5, abs=1e-12)
            if exp_has_dia:
                assert qc.min_diameter_mm_measured == pytest.approx(4.1, abs=1e-12)
            else:
                assert qc.min_diameter_mm_measured is None
            assert qc.phi_free is True and qc.n_phi_findings == 0
            assert qc.failure_reasons == ()


def test_13_xnav_integrity_pass_on_explicit_fixtures_and_3x3_and_pb_transforms() -> None:
    R = _random_so3(33)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = [15.0, -22.0, 8.5]
    payload = {
        "label": "RESEARCH ONLY - NOT FOR CLINICAL USE",
        "approval": "not_approved",
        "implants": [
            {
                "id": "IMP-16",
                "fdi": 16,
                "length_mm": 11.5,
                "diameter_mm": 4.2,
                "transform": {"row": 4, "col": 4, "data": [float(v) for v in M.reshape(-1)]},
                "rotation_3x3": R.tolist(),
            },
            {
                "id": "IMP-26",
                "fdi": 26,
                "length_mm": 9.0,
                "apicalDiam": 3.4,
                "occlusalDiam": 4.5,
                "matrix_4x4": M.tolist(),
            },
        ],
    }
    qc = verify_xnav_case_export_integrity(
        payload,
        min_implant_length_mm=6.0,
        max_implant_length_mm=16.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=5.5,
    )
    assert qc.status == "PASS" and qc.passed is True
    assert qc.n_implants == 2
    assert qc.n_transforms_checked == 3
    assert qc.n_failed_transforms == 0
    assert qc.min_length_mm_measured == pytest.approx(9.0, abs=1e-12)
    assert qc.max_length_mm_measured == pytest.approx(11.5, abs=1e-12)
    assert qc.min_diameter_mm_measured == pytest.approx(3.4, abs=1e-12)
    assert qc.max_diameter_mm_measured == pytest.approx(4.5, abs=1e-12)


def test_14_xnav_se3_1000mm_invariance_of_matrix_metrics() -> None:
    R0 = _random_so3(44)
    M0 = np.eye(4, dtype=np.float64)
    M0[:3, :3] = R0
    M0[:3, 3] = [5.0, -6.0, 7.0]
    ref = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(matrix_4x4=M0.tolist()),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    assert ref.status == "PASS"

    rng = np.random.default_rng(1414)
    for k in range(10):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _random_so3(2000 + k)
        v = rng.normal(size=3)
        T[:3, 3] = (v / np.linalg.norm(v)) * 1000.0
        Mt = T @ M0
        qc_t = verify_xnav_case_export_integrity(
            _make_valid_xnav_dict(matrix_4x4=Mt.tolist()),
            min_implant_length_mm=6.0,
            max_implant_length_mm=18.0,
            min_implant_diameter_mm=3.0,
            max_implant_diameter_mm=6.0,
        )
        assert qc_t.status == "PASS"
        assert qc_t.max_orthogonality_err < 1e-12
        assert abs(qc_t.min_matrix_det - ref.min_matrix_det) < 1e-12
        assert qc_t.max_bottom_row_err == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "case_name,bad_mat,exp_reason",
    [
        (
            "mirrored_det_neg1",
            [[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            "transform_non_right_handed_or_scaled_det",
        ),
        (
            "sheared_det_1",
            [[1.0, 0.01, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            "transform_orthogonality_error_exceeds_tolerance",
        ),
        (
            "scaled_up_1_05",
            [[1.05, 0.0, 0.0, 0.0], [0.0, 1.05, 0.0, 0.0], [0.0, 0.0, 1.05, 0.0], [0.0, 0.0, 0.0, 1.0]],
            "transform_orthogonality_error_exceeds_tolerance",
        ),
        (
            "scaled_down_0_95",
            [[0.95, 0.0, 0.0, 0.0], [0.0, 0.95, 0.0, 0.0], [0.0, 0.0, 0.95, 0.0], [0.0, 0.0, 0.0, 1.0]],
            "transform_non_right_handed_or_scaled_det",
        ),
        (
            "bad_bottom_row_w2",
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 2.0]],
            "transform_bottom_row_invalid",
        ),
        (
            "bad_bottom_row_proj",
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.05, 0.0, 0.0, 1.0]],
            "transform_bottom_row_invalid",
        ),
    ],
)
def test_15_xnav_mirrored_sheared_scaled_and_bad_bottom_row_matrices_fail(
    case_name: str, bad_mat: List[List[float]], exp_reason: str
) -> None:
    qc = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(matrix_4x4=bad_mat),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    assert qc.status == "FAIL", case_name
    assert qc.passed is False and qc.frames_passed is False
    assert qc.n_failed_transforms == 1
    assert exp_reason in qc.failure_reasons
    if case_name == "mirrored_det_neg1":
        assert qc.min_matrix_det == pytest.approx(-1.0, abs=1e-12)
        assert qc.max_orthogonality_err == pytest.approx(0.0, abs=1e-12)


def test_16_xnav_nested_3x3_mirrored_or_sheared_rotation_fails() -> None:
    # Top-level implant matrix is valid SO(3), but a deeply nested 3x3 rotation is mirrored!
    payload = _make_valid_xnav_dict(
        extra={
            "nested": {
                "calibration": {
                    "rotation_3x3": [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                }
            }
        }
    )
    qc = verify_xnav_case_export_integrity(
        payload,
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    assert qc.status == "FAIL" and qc.frames_passed is False
    assert qc.n_transforms_checked == 2 and qc.n_failed_transforms == 1
    assert qc.min_matrix_det == pytest.approx(-1.0, abs=1e-12)
    assert qc.max_matrix_det == pytest.approx(1.0, abs=1e-12)


def test_17_xnav_geometry_out_of_range_and_schema_governance_failures() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=16.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=5.5,
    )
    for bad_len in (5.99, 16.01):
        qc = verify_xnav_case_export_integrity(_make_valid_xnav_dict(length_mm=bad_len), **kw)
        assert qc.status == "FAIL" and qc.geometry_passed is False
        assert "implant_length_out_of_range" in qc.failure_reasons

    for bad_dia in (2.99, 5.51):
        qc = verify_xnav_case_export_integrity(_make_valid_xnav_dict(diameter_mm=bad_dia), **kw)
        assert qc.status == "FAIL" and qc.geometry_passed is False
        assert "implant_diameter_out_of_range" in qc.failure_reasons

    # Governance: AI/export payload claiming approval="approved" must FAIL
    qc_app = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"approval": "approved"}), **kw)
    assert qc_app.status == "FAIL" and qc_app.schema_passed is False
    assert "approval_must_be_not_approved" in qc_app.failure_reasons

    # Missing label / missing implants / empty implants / missing diameter / partial missing length -> FAIL
    p_no_label = _make_valid_xnav_dict()
    del p_no_label["label"]
    assert verify_xnav_case_export_integrity(p_no_label, **kw).status == "FAIL"

    p_no_imp = _make_valid_xnav_dict()
    del p_no_imp["implants"]
    qc_ni = verify_xnav_case_export_integrity(p_no_imp, **kw)
    assert qc_ni.status == "FAIL" and qc_ni.n_implants == 0 and qc_ni.schema_passed is False

    p_empty_imp = _make_valid_xnav_dict()
    p_empty_imp["implants"] = []
    assert verify_xnav_case_export_integrity(p_empty_imp, **kw).status == "FAIL"

    p_partial_len = _make_valid_xnav_dict()
    p_partial_len["implants"].append(
        {"id": "IMP-36", "fdi": 36, "diameter_mm": 4.0, "matrix_4x4": p_partial_len["implants"][0]["matrix_4x4"]}
    )
    qc_pl = verify_xnav_case_export_integrity(p_partial_len, **kw)
    assert qc_pl.status == "FAIL" and qc_pl.schema_passed is False and qc_pl.min_length_mm_measured is None

    # Non-positive length/diameter fails closed with NavExportError
    for bad_val in (0.0, -4.0):
        with pytest.raises(NavExportError):
            verify_xnav_case_export_integrity(_make_valid_xnav_dict(length_mm=bad_val), **kw)
        with pytest.raises(NavExportError):
            verify_xnav_case_export_integrity(_make_valid_xnav_dict(diameter_mm=bad_val), **kw)


def test_18_xnav_depth_limit_circular_refs_dag_json_nan_and_adversarial_types() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    # Zero hardcoded defaults
    with pytest.raises(TypeError):
        verify_xnav_case_export_integrity(_make_valid_xnav_dict())  # type: ignore[call-arg]

    # Shared non-circular DAG reference is allowed (not a false cycle!)
    shared_meta = {"tag": "clean_dag_node"}
    p_dag = _make_valid_xnav_dict(extra={"a": shared_meta, "b": shared_meta})
    assert verify_xnav_case_export_integrity(p_dag, **kw).status == "PASS"

    # Depth 30 passes; depth 33 fails closed
    deep_ok: Any = "leaf"
    for _ in range(28):
        deep_ok = {"n": deep_ok}
    qc_d = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"deep": deep_ok}), **kw)
    assert qc_d.status == "PASS" and qc_d.max_depth_observed <= 32

    deep_bad: Any = "leaf"
    for _ in range(34):
        deep_bad = {"n": deep_bad}
    with pytest.raises(NavExportError):
        verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"deep": deep_bad}), **kw)

    # Circular dict & circular list rejected
    p_cyc = _make_valid_xnav_dict()
    p_cyc["self"] = p_cyc
    with pytest.raises(NavExportError):
        verify_xnav_case_export_integrity(p_cyc, **kw)

    lst_cyc: List[Any] = []
    lst_cyc.append(lst_cyc)
    with pytest.raises(NavExportError):
        verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"cyc": lst_cyc}), **kw)

    # EvilStr keys/values, EvilDict, EvilFloat, EvilInt, bool in numeric, UserList/deque, NaN/Inf, 10**400, 1e200
    bad_payloads: List[Any] = [
        _EvilDict(_make_valid_xnav_dict()),
        _EvilStr(json.dumps(_make_valid_xnav_dict()), "evil"),
        _make_valid_xnav_dict(extra={_EvilStr("note", "PatientName:A"): "ok"}),
        _make_valid_xnav_dict(extra={"note": _EvilStr("clean", "PatientName:A")}),
        _make_valid_xnav_dict(length_mm=_EvilFloat(10.0)),
        _make_valid_xnav_dict(extra={"count": _EvilInt(1)}),
        _make_valid_xnav_dict(length_mm=True),
        _make_valid_xnav_dict(diameter_mm=False),
        _make_valid_xnav_dict(
            matrix_4x4=[[True, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        ),
        _make_valid_xnav_dict(extra={"coords": [1.0, True, 3.0]}),
        _make_valid_xnav_dict(extra={"vec": collections.UserList([1.0, 2.0, 3.0])}),
        _make_valid_xnav_dict(extra={"vec": collections.deque([1.0, 2.0, 3.0])}),
        _make_valid_xnav_dict(extra={"bad_nan": float("nan")}),
        _make_valid_xnav_dict(extra={"bad_inf": float("inf")}),
        _make_valid_xnav_dict(extra={"huge_int": 10**400}),
        _make_valid_xnav_dict(extra={"huge_flt": 1e200}),
        '{"label":"RESEARCH ONLY","approval":"not_approved","x":NaN,"implants":[]}',
        '{"label":"RESEARCH ONLY","approval":"not_approved","x":1e400,"implants":[]}',
        '{"label":"RESEARCH ONLY","label":"RESEARCH ONLY","approval":"not_approved","implants":[]}',
    ]
    for bp in bad_payloads:
        with pytest.raises(NavExportError):
            verify_xnav_case_export_integrity(bp, **kw)

    # Duplicate PHI key in raw JSON string must reject with ZERO echo!
    dup_phi_json = '{"PatientName":"NguyenVanA","PatientName":"TranVanB"}'
    with pytest.raises(NavExportError) as exc_info:
        verify_xnav_case_export_integrity(dup_phi_json, **kw)
    assert "PatientName" not in str(exc_info.value)
    assert "NguyenVanA" not in str(exc_info.value)


@pytest.mark.parametrize(
    "attack_text,forbidden_tokens",
    [
        ("PatientName", ("PatientName",)),
        ("myPatientName", ("myPatientName",)),
        ("PatientBirthDate", ("PatientBirthDate",)),
        ("xnavPatientBirthDate", ("xnavPatientBirthDate",)),
        ("SLV-PatientName:NguyenVanA", ("NguyenVanA", "PatientName")),
        ('{"PatientName": "NguyenVanA"}', ("NguyenVanA", "PatientName")),
        ("'DOB':'1985-04-12'", ("1985-04-12", "DOB")),
        ("SLV#DOB:1985-04-12", ("1985-04-12",)),
        ("caseMRN88991", ("88991", "MRN")),
        ("CCCD:079090012345", ("079090012345", "CCCD")),
        ("SLV_BN:TranVanB", ("TranVanB",)),
        ("BN", ("BN",)),
        ("123_456_789_0123", ("123_456_789_0123", "456")),
        ("079-090-012-345", ("079-090", "345")),
        ("0912.345.678", ("0912", "678")),
        ("1234567890123", ("1234567890123",)),
        ("patient.secret@clinic.vn", ("patient.secret", "clinic.vn")),
        ("C:\\Patients\\Nguyen\\scan.dcm", ("Nguyen", "scan.dcm")),
        ("HU:850", ("850",)),
        ("850 H.U.", ("850", "H.U.")),
        ("meanHUValue", ("meanHUValue",)),
        ("bone_D2", ("bone_D2",)),
        ("D2Bone", ("D2Bone",)),
        ("Misch_D2", ("Misch",)),
        ("Lekholm-Zarb", ("Lekholm", "Zarb")),
        ("850GV", ("850GV",)),
        ("gray_value", ("gray_value",)),
        ("IMP\u202e46", ("\u202e",)),
        ("IMP\u200b46", ("\u200b",)),
    ],
)
def test_19_xnav_deep_nested_phi_and_f06_zero_echo_in_keys_and_values(
    attack_text: str, forbidden_tokens: Tuple[str, ...]
) -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
        require_phi_free=True,
    )
    # Test both deeply nested VALUE and deeply nested KEY!
    p_val = _make_valid_xnav_dict(extra={"lvl1": {"lvl2": [{"lvl3": attack_text}]}})
    p_key = _make_valid_xnav_dict(extra={"lvl1": {"lvl2": {attack_text: "clean"}}})
    for payload in (p_val, p_key):
        with pytest.raises(NavExportError) as exc_info:
            verify_xnav_case_export_integrity(payload, **kw)
        msg = str(exc_info.value)
        cause_msg = str(exc_info.value.__cause__ or "")
        for tok in forbidden_tokens:
            assert tok not in msg, f"Leaked {tok!r} in error {msg!r}"
            assert tok not in cause_msg, f"Leaked {tok!r} in __cause__ {cause_msg!r}"

    # With require_phi_free=False: does not raise, reports phi_free=False & n_phi_findings >= 1 with 0 echo!
    qc_no_req = verify_xnav_case_export_integrity(
        p_val,
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
        require_phi_free=False,
    )
    assert qc_no_req.phi_free is False and qc_no_req.n_phi_findings >= 1
    assert qc_no_req.require_phi_free is False
    for tok in forbidden_tokens:
        assert tok not in repr(qc_no_req)


# ---------------------------------------------------------------------------
# Section C: Self-Verifying Dataclasses & Tamper-Proof Summary (`real_fdi.py`)
# ---------------------------------------------------------------------------

def test_20_forged_arch_and_xnav_dataclasses_and_validate_shadowing_rejected() -> None:
    pts = _make_symmetric_arch_lps("lower")
    arch_pass = evaluate_arch_fdi_anatomical_ordering(
        pts,
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=1.0,
    )
    pts_bad = dict(pts)
    pts_bad[45], pts_bad[46] = pts[46], pts[45]
    arch_fail = evaluate_arch_fdi_anatomical_ordering(
        pts_bad,
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=50.0,
    )
    assert arch_pass.status == "PASS" and arch_fail.status == "FAIL"

    # Direct dataclass forgery via dataclasses.replace -> FdiAssignError
    for overrides in (
        {"status": "FAIL", "passed": False, "failure_reasons": ("forged",)},
        {"review_status": "approved"},
        {"measurement_label": "CLINICAL"},
        {"requires_doctor_confirmation": False},
        {"n_teeth": 15},
        {"n_bilateral_pairs": 7},
        {"right_axis_lps": (1.0, 0.0, 0.0)},  # left-handed det = -1
        {"failure_reasons": ("PatientName: NguyenVanA",)},
    ):
        with pytest.raises(FdiAssignError):
            dataclasses.replace(arch_pass, **overrides)

    # Forged FAIL -> PASS on arch_fail
    with pytest.raises(FdiAssignError):
        dataclasses.replace(arch_fail, status="PASS", passed=True, failure_reasons=())

    # Subclass & validate-shadowing attack on arch_pass
    class _ForgedArch(ArchFdiConsistencyQC):
        def validate(self) -> None:
            pass

    with pytest.raises(FdiAssignError):
        _ForgedArch(**{f.name: getattr(arch_pass, f.name) for f in dataclasses.fields(ArchFdiConsistencyQC)})

    arch_shadowed = copy.copy(arch_fail)
    object.__setattr__(arch_shadowed, "validate", lambda: None)
    object.__setattr__(arch_shadowed, "status", "PASS")
    object.__setattr__(arch_shadowed, "passed", True)
    object.__setattr__(arch_shadowed, "failure_reasons", ())
    with pytest.raises(FdiAssignError):
        ArchFdiConsistencyQC.validate(arch_shadowed)
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(arch_qc=arch_shadowed)

    # Same forgery & validate-shadowing tests on XNavExportIntegrityQC
    xnav_pass = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    xnav_fail = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(
            matrix_4x4=[[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        ),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    for overrides in (
        {"status": "FAIL", "passed": False, "failure_reasons": ("forged",)},
        {"review_status": "approved"},
        {"requires_doctor_confirmation": False},
        {"min_matrix_det": -1.0},
        {"n_failed_transforms": 1},
        {"phi_free": False},
        {"failure_reasons": ("PatientName: NguyenVanA",)},
    ):
        with pytest.raises(NavExportError):
            dataclasses.replace(xnav_pass, **overrides)

    with pytest.raises(NavExportError):
        dataclasses.replace(xnav_fail, status="PASS", passed=True, frames_passed=True, failure_reasons=())

    xnav_shadowed = copy.copy(xnav_fail)
    object.__setattr__(xnav_shadowed, "validate", lambda: None)
    object.__setattr__(xnav_shadowed, "status", "PASS")
    object.__setattr__(xnav_shadowed, "passed", True)
    object.__setattr__(xnav_shadowed, "frames_passed", True)
    object.__setattr__(xnav_shadowed, "failure_reasons", ())
    with pytest.raises(NavExportError):
        XNavExportIntegrityQC.validate(xnav_shadowed)
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(xnav_qc=xnav_shadowed)


def test_21_fdi_and_xnav_integrity_summary_governance_phi_and_review_graph_immutability() -> None:
    # Build ReviewGraphs for mandible & maxilla and verify 100% immutability across all calls.
    graphs = []
    for pathway in ("mandible", "maxilla"):
        g = ReviewGraph()
        g.add(Artifact(id=f"{pathway}_seg", kind="segmentation"))
        g.add(Artifact(id=f"{pathway}_plan", kind="implant_plan", depends_on=[f"{pathway}_seg"]))
        graphs.append((g, _snapshot_review_graph(g)))

    # 1. Both None -> UNKNOWN (fail-closed)
    s_empty = fdi_and_xnav_integrity_summary(case_tag="CASE-SYNTH-001")
    assert s_empty["overall_status"] == "UNKNOWN" and s_empty["passed"] is False
    assert s_empty["label"] == "ESTIMATED" and s_empty["review_status"] == "draft_ai"
    assert s_empty["requires_doctor_confirmation"] is True and s_empty["approval"] == "not_approved"
    assert s_empty["phi_free"] is True
    json.dumps(s_empty, allow_nan=False)

    # 2. Both PASS -> PASS
    arch_ok = evaluate_arch_fdi_anatomical_ordering(
        _make_symmetric_arch_lps("lower"),
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=1.0,
    )
    xnav_ok = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    s_pass = fdi_and_xnav_integrity_summary(arch_ok, xnav_ok, case_tag="SYNTH-LOWER-01")
    assert s_pass["overall_status"] == "PASS" and s_pass["passed"] is True
    assert s_pass["evaluated_checks"] == ["fdi_arch_ordering_consistency", "xnav_export_schema_integrity"]
    assert s_pass["blocking_reasons"] == []
    json.dumps(s_pass, allow_nan=False)

    # 3. One FAIL -> overall FAIL
    xnav_bad = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(length_mm=25.0),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    s_fail = fdi_and_xnav_integrity_summary(arch_ok, xnav_bad, case_tag="SYNTH-LOWER-02")
    assert s_fail["overall_status"] == "FAIL" and s_fail["passed"] is False
    assert "implant_length_out_of_range" in s_fail["blocking_reasons"]

    # 4. PHI-contaminated xnav_qc (require_phi_free=False) rejected by summary!
    xnav_phi = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(extra={"meta": "PatientName: NguyenVanA"}),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
        require_phi_free=False,
    )
    with pytest.raises(FdiNavIntegrityError) as exc_phi:
        fdi_and_xnav_integrity_summary(xnav_qc=xnav_phi)
    assert "NguyenVanA" not in str(exc_phi.value)

    # 5. case_tag PHI / F06 / EvilStr / path / 13-digit attacks rejected with 0 echo!
    for bad_tag, secrets in (
        ("PatientName:NguyenVanA", ("NguyenVanA",)),
        ("myPatientBirthDate", ("myPatientBirthDate",)),
        ('{"MRN":"88991"}', ("88991",)),
        ("CASE_DOB_1985", ("DOB",)),
        ("CCCD-079090012345", ("079090012345",)),
        ("BN_TranVanB", ("TranVanB",)),
        ("123_456_789_0123", ("123_456",)),
        ("case_850HU", ("850HU",)),
        ("case_Misch_D2", ("Misch",)),
        ("case_Lekholm_Zarb", ("Lekholm", "Zarb")),
        ("case_850GV", ("850GV",)),
        ("C:\\Patients\\Nguyen.dcm", ("Nguyen",)),
        ("CASE\u202e01", ("\u202e",)),
        (_EvilStr("CLEAN-01", "PatientName:NguyenVanA"), ("NguyenVanA",)),
    ):
        with pytest.raises(FdiNavIntegrityError) as exc_t:
            fdi_and_xnav_integrity_summary(arch_ok, xnav_ok, case_tag=bad_tag)  # type: ignore[arg-type]
        msg = str(exc_t.value)
        cause_msg = str(exc_t.value.__cause__ or "")
        for s in secrets:
            assert s not in msg and s not in cause_msg

    # Verify ReviewGraphs are 100% immutable
    for g, snap_before in graphs:
        assert _snapshot_review_graph(g) == snap_before


# ---------------------------------------------------------------------------
# Section D: Real Anonymized BlueSky Demo Bundles (`real_lower` & `real_upper`)
# ---------------------------------------------------------------------------

def test_22_real_lower_and_real_upper_end_to_end_qc_and_se3_invariance(tmp_path: Path) -> None:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    default_dir = REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
    bundles_dir = Path(env_dir) if env_dir else default_dir
    if not (bundles_dir / "real_lower" / "seg.npz").is_file() or not (bundles_dir / "real_upper" / "seg.npz").is_file():
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    g = ReviewGraph()
    g.add(Artifact(id="real_seg", kind="segmentation"))
    g.add(Artifact(id="real_plan", kind="implant_plan", depends_on=["real_seg"]))
    snap_before = _snapshot_review_graph(g)

    for case_key, jaw, site_fdi in (("real_lower", "lower", 46), ("real_upper", "upper", 16)):
        cdir = bundles_dir / case_key
        meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
        with np.load(cdir / "arrays.npz", allow_pickle=False) as az:
            vol = np.asarray(az["volume_data"])
            aff = np.asarray(az["volume_affine_lps"], dtype=np.float64)
        with np.load(cdir / "seg.npz", allow_pickle=False) as sz:
            teeth = np.asarray(sz[f"mask__{jaw}_teeth"], dtype=bool)

        # Existing suggest_edentulous_site remains intact on real bundles.
        sug = suggest_edentulous_site(teeth, aff, jaw)
        assert sug["jaw"] == jaw and sug["voxels"] > 10000

        # Sample real anatomical bilateral arch centroids directly from the DentalSegmentator teeth mask.
        tk, tj, ti = np.nonzero(teeth)
        step = max(1, len(tk) // 5000)
        ijk = np.column_stack((ti[::step], tj[::step], tk[::step])).astype(np.float64)
        pts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
        x_mid = float(np.median(pts[:, 0]))
        y_mid = float(np.median(pts[:, 1]))
        z_mid = float(np.median(pts[:, 2]))
        midline = (x_mid, y_mid, z_mid)
        dx = pts[:, 0] - x_mid
        rq, lq = (4, 3) if jaw == "lower" else (1, 2)
        fdi_pts: Dict[int, Tuple[float, float, float]] = {}
        for side_q, sign_x in ((rq, -1.0), (lq, 1.0)):
            sp = pts[(dx * sign_x) > 2.0]
            ang = np.arctan2(np.abs(sp[:, 0] - x_mid), -(sp[:, 1] - y_mid))
            for slot, q_val in zip((1, 4, 6), np.quantile(ang, [0.15, 0.45, 0.75])):
                band = sp[np.abs(ang - q_val) <= 0.12]
                c = band.mean(axis=0) if len(band) else sp[int(np.argmin(np.abs(ang - q_val)))]
                fdi_pts[side_q * 10 + slot] = (float(c[0]), float(c[1]), float(c[2]))

        from ivn.guide_pipeline import occlusal_axis as _gp_occlusal_axis

        occ_real = _gp_occlusal_axis(pts, jaw)
        if jaw == "lower":
            assert occ_real[2] > 0.9
        else:
            assert occ_real[2] < -0.9

        arch_qc = evaluate_arch_fdi_anatomical_ordering(
            fdi_pts,
            jaw=jaw,
            occlusal_axis_lps=occ_real,
            midline_lps=midline,
            anterior_dir_lps=(0.0, -1.0, 0.0),
            min_adjacent_spacing_mm=2.0,
            max_bilateral_asymmetry_mm=25.0,
        )
        assert arch_qc.status == "PASS" and arch_qc.n_teeth == 6 and arch_qc.n_bilateral_pairs == 3

        # SE(3) 1000 mm invariance on real case arch points
        R = _random_so3(500 if jaw == "lower" else 600)
        t_shift = np.array([600.0, -700.0, 387.2983346207417], dtype=np.float64)
        fdi_pts_se3 = {k: tuple(float(v) for v in (R @ np.array(p) + t_shift)) for k, p in fdi_pts.items()}
        arch_qc_se3 = evaluate_arch_fdi_anatomical_ordering(
            fdi_pts_se3,
            jaw=jaw,
            occlusal_axis_lps=R @ occ_real,
            midline_lps=R @ np.array(midline) + t_shift,
            anterior_dir_lps=R @ np.array([0.0, -1.0, 0.0]),
            min_adjacent_spacing_mm=2.0,
            max_bilateral_asymmetry_mm=25.0,
        )
        assert arch_qc_se3.status == arch_qc.status
        assert abs(arch_qc_se3.min_adjacent_spacing_mm_measured - arch_qc.min_adjacent_spacing_mm_measured) < 1e-11
        assert abs(arch_qc_se3.max_bilateral_asymmetry_mm_measured - arch_qc.max_bilateral_asymmetry_mm_measured) < 1e-11

        # Swapped L/R on real case fails cleanly
        swapped_real = {
            (lq * 10 + (k % 10) if (k // 10) == rq else rq * 10 + (k % 10)): p for k, p in fdi_pts.items()
        }
        arch_qc_swapped = evaluate_arch_fdi_anatomical_ordering(
            swapped_real,
            jaw=jaw,
            occlusal_axis_lps=occ_real,
            midline_lps=midline,
            anterior_dir_lps=(0.0, -1.0, 0.0),
            min_adjacent_spacing_mm=2.0,
            max_bilateral_asymmetry_mm=25.0,
        )
        assert arch_qc_swapped.status == "FAIL" and arch_qc_swapped.quadrant_side_passed is False

        # Real X-Nav export + integrity QC + summary on real CBCT subvolume
        vol_sub = vol[::8, ::8, ::8]
        aff_sub = aff.copy()
        aff_sub[:3, :3] *= 8.0
        plat = tuple(float(v) for v in pts.mean(axis=0))
        axis = (0.0, 0.0, -1.0 if jaw == "lower" else 1.0)
        files = export_xnav_research(
            tmp_path / case_key,
            case_id=meta["case_id"],
            site_fdi=site_fdi,
            volume=vol_sub,
            implant_id=f"IMP-{site_fdi}",
            platform_lps=plat,
            axis_lps=axis,
            diameter_mm=4.0,
            length_mm=10.0,
            catalog_ref="REAL-DEMO-4.0x10.0",
            image_affine_lps=aff_sub,
        )
        for fname in (XNAV_JSON_NAME, NAV_PLAN_NAME):
            raw = files[fname].read_text(encoding="utf-8")
            xnav_qc = verify_xnav_case_export_integrity(
                raw,
                min_implant_length_mm=6.0,
                max_implant_length_mm=18.0,
                min_implant_diameter_mm=3.0,
                max_implant_diameter_mm=6.0,
            )
            assert xnav_qc.status == "PASS" and xnav_qc.phi_free is True
            summ = fdi_and_xnav_integrity_summary(arch_qc, xnav_qc, case_tag=meta["case_id"])
            assert summ["overall_status"] == "PASS" and summ["phi_free"] is True
            assert summ["requires_doctor_confirmation"] is True and summ["review_status"] == "draft_ai"
            json.dumps(summ, allow_nan=False)

            # Corrupt transform det -> -1 on real export JSON -> FAIL
            corrupted = json.loads(raw)
            if fname == XNAV_JSON_NAME:
                corrupted["implants"][0]["transform"]["data"][0] *= -1.0
                corrupted["implants"][0]["transform"]["data"][4] *= -1.0
                corrupted["implants"][0]["transform"]["data"][8] *= -1.0
            else:
                corrupted["implants"][0]["matrix_4x4"][0][0] *= -1.0
                corrupted["implants"][0]["matrix_4x4"][1][0] *= -1.0
                corrupted["implants"][0]["matrix_4x4"][2][0] *= -1.0
            xnav_corrupt = verify_xnav_case_export_integrity(
                corrupted,
                min_implant_length_mm=6.0,
                max_implant_length_mm=18.0,
                min_implant_diameter_mm=3.0,
                max_implant_diameter_mm=6.0,
            )
            assert xnav_corrupt.status == "FAIL" and xnav_corrupt.frames_passed is False
            summ_fail = fdi_and_xnav_integrity_summary(arch_qc, xnav_corrupt, case_tag=meta["case_id"])
            assert summ_fail["overall_status"] == "FAIL"

    assert _snapshot_review_graph(g) == snap_before


# ---------------------------------------------------------------------------
# Section E: Additional Granular Edge-Case & Boundary Tests (30+ total tests)
# ---------------------------------------------------------------------------

def test_23_arch_fdi_non_orthogonal_anterior_dir_gram_schmidt_projected() -> None:
    # Tilted anterior direction (30 deg superior component) is cleanly projected orthogonal to occlusal axis.
    pts = _make_symmetric_arch_lps("upper")
    qc = evaluate_arch_fdi_anatomical_ordering(
        pts,
        jaw="upper",
        occlusal_axis_lps=(0.0, 0.0, -2.5),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -math.sqrt(3.0), 1.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=1e-11,
    )
    assert qc.status == "PASS"
    assert qc.right_axis_lps == pytest.approx((-1.0, 0.0, 0.0), abs=1e-12)
    assert qc.anterior_axis_lps == pytest.approx((0.0, -1.0, 0.0), abs=1e-12)
    assert qc.occlusal_axis_lps == pytest.approx((0.0, 0.0, -1.0), abs=1e-12)


def test_24_arch_fdi_colocated_same_quadrant_teeth_fail_both_order_and_spacing() -> None:
    pts = _make_symmetric_arch_lps("lower")
    pts[46] = pts[45]
    qc = evaluate_arch_fdi_anatomical_ordering(
        pts,
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=3.0,
        max_bilateral_asymmetry_mm=50.0,
    )
    assert qc.status == "FAIL"
    assert qc.monotonic_order_passed is False and (45, 46) in qc.monotonic_order_violations
    assert qc.adjacent_spacing_passed is False and qc.min_adjacent_spacing_mm_measured == pytest.approx(0.0, abs=1e-12)


def test_25_arch_fdi_sequence_of_pairs_input_order_independent() -> None:
    pts = _make_symmetric_arch_lps("upper")
    pairs_fwd = list(pts.items())
    pairs_rev = list(reversed(pairs_fwd))
    kw = dict(
        jaw="upper",
        occlusal_axis_lps=(0.0, 0.0, -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=1e-12,
    )
    q1 = evaluate_arch_fdi_anatomical_ordering(pairs_fwd, **kw)
    q2 = evaluate_arch_fdi_anatomical_ordering(pairs_rev, **kw)
    assert q1 == q2 and q1.status == "PASS"


def test_26_xnav_conflicting_length_or_diameter_aliases_raise() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    p_len = _make_valid_xnav_dict()
    p_len["implants"][0]["length"] = 12.0  # conflicts with length_mm=10.0
    with pytest.raises(NavExportError):
        verify_xnav_case_export_integrity(p_len, **kw)

    p_dia = _make_valid_xnav_dict()
    p_dia["implants"][0]["diameter"] = 5.0  # conflicts with diameter_mm=4.0
    with pytest.raises(NavExportError):
        verify_xnav_case_export_integrity(p_dia, **kw)


def test_27_xnav_invalid_fdi_and_universal_identifier_rejected() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    for bad_fdi in (0, 19, 55, True, 46.0):
        p = _make_valid_xnav_dict()
        p["implants"][0]["fdi"] = bad_fdi
        with pytest.raises(NavExportError):
            verify_xnav_case_export_integrity(p, **kw)

    for bad_uni in (0, 33, -1, True, 16.5):
        p = _make_valid_xnav_dict()
        p["implants"][0]["identifier"] = bad_uni
        with pytest.raises(NavExportError):
            verify_xnav_case_export_integrity(p, **kw)


def test_28_xnav_malformed_matrix_shapes_and_pb_row_col_bools_rejected() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    for bad_tf in (
        {"row": True, "col": 4, "data": [1.0] * 16},
        {"row": 4, "col": 3, "data": [1.0] * 12},
        {"row": 4, "col": 4, "data": [1.0] * 15},
        {"row": 4, "col": 4, "data": [1.0] * 15 + [True]},
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "identity",
        None,
    ):
        p = _make_valid_xnav_dict()
        p["implants"][0]["matrix_4x4"] = bad_tf
        with pytest.raises(NavExportError):
            verify_xnav_case_export_integrity(p, **kw)


def test_29_xnav_missing_implant_transform_fails_closed() -> None:
    p = {
        "label": "RESEARCH ONLY - NOT FOR CLINICAL USE",
        "approval": "not_approved",
        "implants": [{"id": "IMP-46", "fdi": 46, "length_mm": 10.0, "diameter_mm": 4.0}],
    }
    qc = verify_xnav_case_export_integrity(
        p,
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    assert qc.status == "FAIL" and qc.schema_passed is False and qc.frames_passed is False
    assert "missing_implant_transform" in qc.failure_reasons
    assert "no_transforms_found" in qc.failure_reasons


def test_30_xnav_invalid_threshold_parameters_rejected() -> None:
    p = _make_valid_xnav_dict()
    for bad_kw in (
        dict(min_implant_length_mm=0.0, max_implant_length_mm=18.0, min_implant_diameter_mm=3.0, max_implant_diameter_mm=6.0),
        dict(min_implant_length_mm=20.0, max_implant_length_mm=18.0, min_implant_diameter_mm=3.0, max_implant_diameter_mm=6.0),
        dict(min_implant_length_mm=6.0, max_implant_length_mm=18.0, min_implant_diameter_mm=-1.0, max_implant_diameter_mm=6.0),
        dict(min_implant_length_mm=6.0, max_implant_length_mm=18.0, min_implant_diameter_mm=7.0, max_implant_diameter_mm=6.0),
        dict(min_implant_length_mm=6.0, max_implant_length_mm=18.0, min_implant_diameter_mm=3.0, max_implant_diameter_mm=6.0, max_frame_orthogonality_err=-1e-6),
        dict(min_implant_length_mm=6.0, max_implant_length_mm=18.0, min_implant_diameter_mm=3.0, max_implant_diameter_mm=6.0, require_phi_free=1),  # type: ignore[arg-type]
        dict(min_implant_length_mm=True, max_implant_length_mm=18.0, min_implant_diameter_mm=3.0, max_implant_diameter_mm=6.0),
        dict(min_implant_length_mm=_EvilFloat(6.0), max_implant_length_mm=18.0, min_implant_diameter_mm=3.0, max_implant_diameter_mm=6.0),
    ):
        with pytest.raises(NavExportError):
            verify_xnav_case_export_integrity(p, **bad_kw)


def test_31_summary_rejects_non_dataclass_subclasses_and_extra_attributes() -> None:
    arch_ok = evaluate_arch_fdi_anatomical_ordering(
        _make_symmetric_arch_lps("upper"),
        jaw="upper",
        occlusal_axis_lps=(0.0, 0.0, -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=1.0,
    )
    xnav_ok = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(arch_qc={"status": "PASS"})
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(xnav_qc={"status": "PASS"})

    arch_extra = copy.copy(arch_ok)
    object.__setattr__(arch_extra, "extra_attr", 123)
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(arch_qc=arch_extra)

    xnav_extra = copy.copy(xnav_ok)
    object.__setattr__(xnav_extra, "extra_attr", 123)
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(xnav_qc=xnav_extra)


def test_32_summary_only_arch_or_only_xnav_and_vietnamese_clean_tag() -> None:
    arch_ok = evaluate_arch_fdi_anatomical_ordering(
        _make_symmetric_arch_lps("lower"),
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=1.0,
    )
    xnav_ok = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    s_arch = fdi_and_xnav_integrity_summary(arch_qc=arch_ok, case_tag="Ca mẫu hàm dưới")
    assert s_arch["overall_status"] == "PASS"
    assert s_arch["xnav_export_qc"]["status"] == "NOT_EVALUATED"

    s_xnav = fdi_and_xnav_integrity_summary(xnav_qc=xnav_ok, case_tag="Gói X-Nav nghiên cứu")
    assert s_xnav["overall_status"] == "PASS"
    assert s_xnav["arch_fdi_qc"]["status"] == "NOT_EVALUATED"

    # Vietnamese diacritic + letter + colon ("bên:") must NOT false-positive as Windows drive letter
    s_vn = fdi_and_xnav_integrity_summary(arch_ok, xnav_ok, case_tag="Kiểm đối xứng hai bên: đạt")
    assert s_vn["overall_status"] == "PASS" and s_vn["phi_free"] is True


# ---------------------------------------------------------------------------
# Section F: AUDIT-V2101 R2 Regression Suite (P1-1..P1-4, P2-1..P2-2, P3-1..P3-2)
# ---------------------------------------------------------------------------

def test_33_p1_1_upper_jaw_root_to_occlusal_handedness_and_lr_swap() -> None:
    pts_upper = _make_symmetric_arch_lps("upper")
    # Root-to-occlusal for upper jaw is -Z (matches ivn.guide_pipeline.occlusal_axis(pts, "upper")).
    qc_ok = evaluate_arch_fdi_anatomical_ordering(
        pts_upper,
        jaw="upper",
        occlusal_axis_lps=(0.0, 0.0, -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=1e-9,
    )
    assert qc_ok.status == "PASS" and qc_ok.quadrant_side_violations == ()
    assert qc_ok.right_axis_lps == pytest.approx((-1.0, 0.0, 0.0), abs=1e-12)

    # L/R-swapped Q1 <-> Q2 upper arch MUST FAIL all teeth!
    swapped = {(20 + (k % 10) if (k // 10) == 1 else 10 + (k % 10)): v for k, v in pts_upper.items()}
    qc_swap = evaluate_arch_fdi_anatomical_ordering(
        swapped,
        jaw="upper",
        occlusal_axis_lps=(0.0, 0.0, -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=1e-9,
    )
    assert qc_swap.status == "FAIL" and set(qc_swap.quadrant_side_violations) == set(swapped.keys())

    # Forged flipped right_axis_lps on upper ArchFdiConsistencyQC MUST fail validation & summary.
    with pytest.raises(FdiAssignError):
        dataclasses.replace(qc_ok, right_axis_lps=(1.0, 0.0, 0.0))


def test_34_p1_2_decoupled_per_quadrant_mesial_distal_ordering_all_five_audit_repros() -> None:
    lo_kw = dict(
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=1.0,
        max_bilateral_asymmetry_mm=100.0,
    )
    up_kw = dict(
        jaw="upper",
        occlusal_axis_lps=(0.0, 0.0, -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=1.0,
        max_bilateral_asymmetry_mm=100.0,
    )

    # 1. Concave-forward M-arch: 41=(-3,-32)->44=(-24,-39) (+7 mm anterior) -> FAIL
    qc_m = evaluate_arch_fdi_anatomical_ordering(
        {41: (-3.0, -32.0, 0.0), 44: (-24.0, -39.0, 0.0), 46: (-28.0, -10.0, 0.0)},
        **lo_kw,
    )
    assert qc_m.status == "FAIL" and qc_m.monotonic_order_passed is False
    assert (41, 44) in qc_m.monotonic_order_violations

    # 2. Buccal-anterior swap: 45=(-18,-14), 46=(-25,-18) (+4 mm anterior) -> FAIL
    qc_ba = evaluate_arch_fdi_anatomical_ordering(
        {41: (-3.0, -32.0, 0.0), 45: (-18.0, -14.0, 0.0), 46: (-25.0, -18.0, 0.0)},
        **lo_kw,
    )
    assert qc_ba.status == "FAIL" and qc_ba.monotonic_order_passed is False
    assert (45, 46) in qc_ba.monotonic_order_violations

    # 3. Partial anterior inversion: {11:(-4,0), 12:(-12,-2)} (+2 mm anterior) -> FAIL
    qc_part = evaluate_arch_fdi_anatomical_ordering(
        {11: (-4.0, 0.0, 0.0), 12: (-12.0, -2.0, 0.0)},
        **up_kw,
    )
    assert qc_part.status == "FAIL" and qc_part.monotonic_order_passed is False
    assert (11, 12) in qc_part.monotonic_order_violations

    # 4. Valid inward-tapering 17=(-29,0)->18=(-23,+3) passes regardless of contralateral 28=(+24,+12)
    qc_inward_solo = evaluate_arch_fdi_anatomical_ordering(
        {17: (-29.0, 0.0, 0.0), 18: (-23.0, 3.0, 0.0)},
        **up_kw,
    )
    qc_inward_contra = evaluate_arch_fdi_anatomical_ordering(
        {17: (-29.0, 0.0, 0.0), 18: (-23.0, 3.0, 0.0), 28: (24.0, 12.0, 0.0)},
        **up_kw,
    )
    assert qc_inward_solo.status == "PASS" and qc_inward_solo.monotonic_order_passed is True
    assert qc_inward_contra.status == "PASS" and qc_inward_contra.monotonic_order_passed is True

    # 5. Single-quadrant strictly posterior 16=(-28,-8)->17=(-22,-5)->18=(-22,+5) -> PASS
    qc_sq = evaluate_arch_fdi_anatomical_ordering(
        {16: (-28.0, -8.0, 0.0), 17: (-22.0, -5.0, 0.0), 18: (-22.0, 5.0, 0.0)},
        **up_kw,
    )
    assert qc_sq.status == "PASS" and qc_sq.monotonic_order_passed is True

    # Reversed flat anterior pair (same y, 12 more medial than 11) -> FAIL
    qc_flat_rev = evaluate_arch_fdi_anatomical_ordering(
        {11: (-11.0, -30.0, 0.0), 12: (-4.0, -30.0, 0.0)},
        **up_kw,
    )
    assert qc_flat_rev.status == "FAIL" and (11, 12) in qc_flat_rev.monotonic_order_violations


@pytest.mark.parametrize(
    "bypass_str",
    [
        "SITEPATIENTID",
        "SITEPATIENTNAME",
        "SITEPATIENTBIRTHDATE",
        "SITEBIRTHDATE",
        "SITEMRN12345",
        "SITEDOB19850412",
        "SITECCCD012345",
        "SITECMND012345",
        "SITESDT0912345",
        "SITESSN12345",
        "sitepatientname",
        "Patient John Doe",
        "(415) 555-1234",
        "123/45/6789",
        "H_U",
        "H-U",
        "SITE_H_U",
        "SITE-H-U",
        "SITEHU_CALIBRATED",
        "SITEHU850",
        "SITED2",
        "SITEMISCH",
        "SITELEKHOLM",
        "SITEZARB",
        "SITEGV850",
        "SITE_G_V_850",
        "SITE-G-V-850",
        "SITEHOUNSFIELD",
    ],
)
def test_35_p1_3_all_28_phi_f06_bypasses_blocked_with_zero_echo(bypass_str: str) -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
        require_phi_free=True,
    )
    for payload in (
        _make_valid_xnav_dict(extra={"nested": {"val": bypass_str}}),
        _make_valid_xnav_dict(extra={"nested": {bypass_str: "clean"}}),
        _make_valid_xnav_dict(extra={"nested": {"items": [bypass_str]}}),
    ):
        with pytest.raises(NavExportError) as exc_info:
            verify_xnav_case_export_integrity(payload, **kw)
        assert bypass_str not in str(exc_info.value)
        assert exc_info.value.__cause__ is None

    with pytest.raises(FdiNavIntegrityError) as exc_tag:
        fdi_and_xnav_integrity_summary(case_tag=bypass_str)
    assert bypass_str not in str(exc_tag.value)
    assert exc_tag.value.__cause__ is None


def test_35b_p1_3_malformed_phi_json_never_leaks_via_cause_doc() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    malformed = '{"PatientName": "NguyenVanSecret_123456789", "broken": '
    with pytest.raises(NavExportError) as exc_info:
        verify_xnav_case_export_integrity(malformed, **kw)
    assert exc_info.value.__cause__ is None
    assert "NguyenVanSecret" not in str(exc_info.value)
    assert "PatientName" not in str(exc_info.value)


def test_36_p1_4_matrix_discovery_fiducials_notes_flat16_3x4_plural_and_governance() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    # 1. Three 3D fiducial points MUST NOT be misidentified as a 3x3 rotation matrix!
    p_fid = _make_valid_xnav_dict(
        extra={"fiducials_lps": [[10.0, -20.0, 5.0], [-10.0, -20.0, 5.0], [0.0, -35.0, 5.0]]}
    )
    qc_fid = verify_xnav_case_export_integrity(p_fid, **kw)
    assert qc_fid.status == "PASS" and qc_fid.n_transforms_checked == 1

    # 2. Arbitrary 3x3 "notes_pts" MUST NOT spoof a missing implant transform!
    p_spoof = {
        "label": "RESEARCH ONLY - NOT FOR CLINICAL USE",
        "approval": "not_approved",
        "implants": [
            {
                "id": "IMP-46",
                "fdi": 46,
                "length_mm": 10.0,
                "diameter_mm": 4.0,
                "notes_pts": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            }
        ],
    }
    qc_spoof = verify_xnav_case_export_integrity(p_spoof, **kw)
    assert qc_spoof.status == "FAIL" and qc_spoof.schema_passed is False and qc_spoof.frames_passed is False
    assert "missing_implant_transform" in qc_spoof.failure_reasons
    assert "no_transforms_found" in qc_spoof.failure_reasons

    # 3. Reflected flat-16 under custom_pose, plural implant_transforms, and reflected 3x4 affine MUST FAIL!
    reflected_flat16 = [
        -1.0, 0.0, 0.0, 5.0,
        0.0, 1.0, 0.0, -3.0,
        0.0, 0.0, 1.0, 2.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    valid_flat16 = [
        1.0, 0.0, 0.0, 5.0,
        0.0, 1.0, 0.0, -3.0,
        0.0, 0.0, 1.0, 2.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    reflected_3x4 = [[-1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, -3.0], [0.0, 0.0, 1.0, 2.0]]
    valid_3x4 = [[1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, -3.0], [0.0, 0.0, 1.0, 2.0]]

    for extra_bad in (
        {"custom_pose": reflected_flat16},
        {"implant_transforms": [reflected_flat16]},
        {"affine": reflected_3x4},
    ):
        qc_bad = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra=extra_bad), **kw)
        assert qc_bad.status == "FAIL" and qc_bad.frames_passed is False
        assert qc_bad.min_matrix_det == pytest.approx(-1.0, abs=1e-12)

    for extra_ok in (
        {"custom_pose": valid_flat16},
        {"implant_transforms": [valid_flat16]},
        {"affine": valid_3x4},
    ):
        qc_ok = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra=extra_ok), **kw)
        assert qc_ok.status == "PASS" and qc_ok.n_transforms_checked == 2

    # 4. Governance: dual nested approval & clinical-approval label MUST FAIL!
    qc_dual_app = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(extra={"provenance": {"approval": "approved"}}), **kw
    )
    assert qc_dual_app.status == "FAIL" and qc_dual_app.schema_passed is False
    assert "approval_must_be_not_approved" in qc_dual_app.failure_reasons

    for bad_lbl in (
        "APPROVED FOR CLINICAL SURGERY",
        "RESEARCH ONLY - APPROVED FOR CLINICAL SURGERY",
        "CLINICAL USE READY",
    ):
        qc_lbl = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"label": bad_lbl}), **kw)
        assert qc_lbl.status == "FAIL" and qc_lbl.schema_passed is False
        assert "invalid_clinical_label" in qc_lbl.failure_reasons


def test_37_p2_1_tight_det_bounds_n_tf_1_and_frobenius_consistency() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    # Relaxed max_frame_orthogonality_err=0.05 MUST STILL reject scaled det=1.030301!
    scaled_1_01 = [[1.01, 0.0, 0.0, 0.0], [0.0, 1.01, 0.0, 0.0], [0.0, 0.0, 1.01, 0.0], [0.0, 0.0, 0.0, 1.0]]
    qc_scaled = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(matrix_4x4=scaled_1_01),
        **kw,
        max_frame_orthogonality_err=0.05,
    )
    assert qc_scaled.status == "FAIL" and qc_scaled.frames_passed is False
    assert "transform_non_right_handed_or_scaled_det" in qc_scaled.failure_reasons

    # Forged XNavExportIntegrityQC with max_det=1e50 or impossible det vs max_ortho=0.0 -> REJECTED!
    xnav_ok = verify_xnav_case_export_integrity(_make_valid_xnav_dict(), **kw)
    with pytest.raises(NavExportError):
        dataclasses.replace(xnav_ok, max_matrix_det=1e50)
    with pytest.raises(NavExportError):
        dataclasses.replace(xnav_ok, n_transforms_checked=2, max_matrix_det=1e50)
    with pytest.raises(NavExportError):
        dataclasses.replace(xnav_ok, n_transforms_checked=2, max_matrix_det=1.0005)


def test_38_p2_2_evil_str_dict_keys_and_monkeypatched_validate_summary_defenses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arch_ok = evaluate_arch_fdi_anatomical_ordering(
        _make_symmetric_arch_lps("lower"),
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=4.0,
        max_bilateral_asymmetry_mm=1.0,
    )
    xnav_ok = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )

    # 1. EvilStr key inside __dict__ rejected by validate() AND summary!
    arch_evil_k = copy.copy(arch_ok)
    d_arch = object.__getattribute__(arch_evil_k, "__dict__")
    val_s = d_arch.pop("status")
    d_arch[_EvilStr("status", "status")] = val_s
    with pytest.raises(FdiAssignError):
        ArchFdiConsistencyQC.validate(arch_evil_k)
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(arch_qc=arch_evil_k)

    xnav_evil_k = copy.copy(xnav_ok)
    d_xnav = object.__getattribute__(xnav_evil_k, "__dict__")
    val_xs = d_xnav.pop("status")
    d_xnav[_EvilStr("status", "status")] = val_xs
    with pytest.raises(NavExportError):
        XNavExportIntegrityQC.validate(xnav_evil_k)
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(xnav_qc=xnav_evil_k)

    # 2. Under monkeypatched validate(), real_fdi.py STILL enforces exact int pairs, n_imp==0, n_tf==0, and det!
    monkeypatch.setattr(ArchFdiConsistencyQC, "validate", lambda self: None)
    monkeypatch.setattr(XNavExportIntegrityQC, "validate", lambda self: None)

    arch_evil_adj = copy.copy(arch_ok)
    p0, p1 = arch_ok.min_adjacent_pair_fdi
    object.__setattr__(arch_evil_adj, "min_adjacent_pair_fdi", (_EvilInt(p0), p1))
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(arch_qc=arch_evil_adj)

    arch_evil_bilat = copy.copy(arch_ok)
    b0, b1 = arch_ok.max_bilateral_pair_fdi
    object.__setattr__(arch_evil_bilat, "max_bilateral_pair_fdi", (b0, _EvilInt(b1)))
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(arch_qc=arch_evil_bilat)

    xnav_n0 = copy.copy(xnav_ok)
    object.__setattr__(xnav_n0, "n_implants", 0)
    object.__setattr__(xnav_n0, "geometry_passed", False)
    object.__setattr__(xnav_n0, "passed", False)
    object.__setattr__(xnav_n0, "status", "FAIL")
    object.__setattr__(xnav_n0, "failure_reasons", ("empty_implants_list",))
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(xnav_qc=xnav_n0)

    xnav_tf0 = copy.copy(xnav_ok)
    object.__setattr__(xnav_tf0, "n_transforms_checked", 0)
    object.__setattr__(xnav_tf0, "n_failed_transforms", 0)
    object.__setattr__(xnav_tf0, "frames_passed", False)
    object.__setattr__(xnav_tf0, "passed", False)
    object.__setattr__(xnav_tf0, "status", "FAIL")
    object.__setattr__(xnav_tf0, "failure_reasons", ("no_transforms_found",))
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(xnav_qc=xnav_tf0)

    xnav_det_forge = copy.copy(xnav_ok)
    object.__setattr__(xnav_det_forge, "max_matrix_det", 1e50)
    with pytest.raises(FdiNavIntegrityError):
        fdi_and_xnav_integrity_summary(xnav_qc=xnav_det_forge)


def test_39_p3_1_canonical_failure_reasons_allowlist_blocks_fabricated_reasons() -> None:
    pts_bad = _make_symmetric_arch_lps("lower")
    pts_bad[45], pts_bad[46] = pts_bad[46], pts_bad[45]
    arch_fail = evaluate_arch_fdi_anatomical_ordering(
        pts_bad,
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=1.0,
        max_bilateral_asymmetry_mm=100.0,
    )
    assert arch_fail.failure_reasons == ("quadrant_mesial_distal_order_violation",)
    with pytest.raises(FdiAssignError):
        dataclasses.replace(arch_fail, failure_reasons=("all_looks_great_doctor_trust_me",))
    with pytest.raises(FdiAssignError):
        dataclasses.replace(arch_fail, failure_reasons=("quadrant_left_right_side_violation",))

    xnav_fail = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(
            matrix_4x4=[[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        ),
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    assert xnav_fail.failure_reasons == ("transform_non_right_handed_or_scaled_det",)
    with pytest.raises(NavExportError):
        dataclasses.replace(xnav_fail, failure_reasons=("all_looks_great_doctor_trust_me",))
    with pytest.raises(NavExportError):
        dataclasses.replace(xnav_fail, failure_reasons=("missing_required_label",))


def test_40_p3_2_exact_depth_32_parity_between_dict_and_json_string() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    # Depth 32 with empty dict leaf (root=0, extra key=1, ..., innermost {}=32)
    d32_empty: Any = {}
    for _ in range(31):
        d32_empty = {"n": d32_empty}
    p32_empty = _make_valid_xnav_dict(extra={"deep": d32_empty})
    qc_dict_e = verify_xnav_case_export_integrity(p32_empty, **kw)
    qc_str_e = verify_xnav_case_export_integrity(json.dumps(p32_empty), **kw)
    assert qc_dict_e.status == "PASS" and qc_dict_e.max_depth_observed == 32
    assert qc_str_e == qc_dict_e

    # Depth 32 with scalar leaf (root=0, deep=1, ..., scalar leaf=32)
    d32_leaf: Any = "leaf"
    for _ in range(31):
        d32_leaf = {"n": d32_leaf}
    p32_leaf = _make_valid_xnav_dict(extra={"deep": d32_leaf})
    qc_dict_l = verify_xnav_case_export_integrity(p32_leaf, **kw)
    qc_str_l = verify_xnav_case_export_integrity(json.dumps(p32_leaf), **kw)
    assert qc_dict_l.status == "PASS" and qc_dict_l.max_depth_observed == 32
    assert qc_str_l == qc_dict_l

    # Depth 33 (both empty dict leaf and scalar leaf) MUST raise identically for dict and JSON str!
    p33_empty = _make_valid_xnav_dict(extra={"deep": {"n": d32_empty}})
    p33_leaf = _make_valid_xnav_dict(extra={"deep": {"n": d32_leaf}})
    for p33 in (p33_empty, p33_leaf):
        with pytest.raises(NavExportError):
            verify_xnav_case_export_integrity(p33, **kw)
        with pytest.raises(NavExportError):
            verify_xnav_case_export_integrity(json.dumps(p33), **kw)


# ---------------------------------------------------------------------------
# Section G: AUDIT-V2101R R3 Regression Suite (P1-1, P1-2, P2-1, P2-2, P3-1)
# ---------------------------------------------------------------------------

def test_41_r3_p1_1_anterior_sextant_lateral_monotonicity_all_four_quadrants() -> None:
    up_kw = dict(
        jaw="upper",
        occlusal_axis_lps=(0.0, 0.0, -1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=1.0,
        max_bilateral_asymmetry_mm=100.0,
    )
    lo_kw = dict(
        jaw="lower",
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        midline_lps=(0.0, 0.0, 0.0),
        anterior_dir_lps=(0.0, -1.0, 0.0),
        min_adjacent_spacing_mm=1.0,
        max_bilateral_asymmetry_mm=100.0,
    )

    # 1. Reversed anterior sextant moving 12 mm medially while slightly posterior -> MUST FAIL!
    qc_rev_q1 = evaluate_arch_fdi_anatomical_ordering(
        {11: (-15.0, -20.0, 0.0), 12: (-9.0, -19.8, 0.0), 13: (-3.0, -19.5, 0.0)},
        **up_kw,
    )
    assert qc_rev_q1.status == "FAIL" and qc_rev_q1.monotonic_order_passed is False
    assert qc_rev_q1.monotonic_order_violations == ((11, 12), (12, 13))

    # 2. Swapped incisors {11, 12} with tiny posterior drift (-20.01 -> -20.00) -> MUST FAIL!
    qc_swap_inc = evaluate_arch_fdi_anatomical_ordering(
        {11: (-10.0, -20.01, 0.0), 12: (-4.0, -20.00, 0.0)},
        **up_kw,
    )
    assert qc_swap_inc.status == "FAIL" and qc_swap_inc.monotonic_order_violations == ((11, 12),)

    # 3. Same anterior medial-reversal in Q2, Q3, Q4 MUST ALSO FAIL!
    qc_rev_q2 = evaluate_arch_fdi_anatomical_ordering(
        {21: (15.0, -20.0, 0.0), 22: (9.0, -19.8, 0.0), 23: (3.0, -19.5, 0.0)},
        **up_kw,
    )
    qc_rev_q3 = evaluate_arch_fdi_anatomical_ordering(
        {31: (15.0, -20.0, 0.0), 32: (9.0, -19.8, 0.0), 33: (3.0, -19.5, 0.0)},
        **lo_kw,
    )
    qc_rev_q4 = evaluate_arch_fdi_anatomical_ordering(
        {41: (-15.0, -20.0, 0.0), 42: (-9.0, -19.8, 0.0), 43: (-3.0, -19.5, 0.0)},
        **lo_kw,
    )
    assert qc_rev_q2.status == "FAIL" and qc_rev_q2.monotonic_order_violations == ((21, 22), (22, 23))
    assert qc_rev_q3.status == "FAIL" and qc_rev_q3.monotonic_order_violations == ((31, 32), (32, 33))
    assert qc_rev_q4.status == "FAIL" and qc_rev_q4.monotonic_order_violations == ((41, 42), (42, 43))

    # 4. Partial anterior inversion {11:(-4,0), 12:(-12,-2)} (dr > 0 but da = +2 > 0) MUST STILL FAIL!
    qc_ant_inv = evaluate_arch_fdi_anatomical_ordering(
        {11: (-4.0, 0.0, 0.0), 12: (-12.0, -2.0, 0.0)},
        **up_kw,
    )
    assert qc_ant_inv.status == "FAIL" and qc_ant_inv.monotonic_order_violations == ((11, 12),)

    # 5. Valid lateral-and-posterior anterior sextant + inward-tapering posterior molars MUST PASS!
    qc_ok = evaluate_arch_fdi_anatomical_ordering(
        {
            11: (-3.5, -20.0, 0.0),
            12: (-9.5, -19.5, 0.0),
            13: (-15.0, -17.5, 0.0),
            16: (-28.0, -8.0, 0.0),
            17: (-29.0, 0.0, 0.0),
            18: (-23.0, 3.0, 0.0),
        },
        **up_kw,
    )
    assert qc_ok.status == "PASS" and qc_ok.monotonic_order_passed is True


@pytest.mark.parametrize(
    "leak_str",
    [
        "123:456:7890",
        "123;456;7890",
        "123|456|7890",
        "D__2",
        "D - 2",
        "BONE_DENSITY_850",
        "site_density_850",
        "bone_density",
        "Be\u0323nh nha\u0302n: Tran A",
    ],
)
def test_42_r3_p1_2_all_9_live_phi_f06_leaks_closed_with_zero_echo(leak_str: str) -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
        require_phi_free=True,
    )
    for payload in (
        _make_valid_xnav_dict(extra={"nested": {"val": leak_str}}),
        _make_valid_xnav_dict(extra={"nested": {leak_str: "clean"}}),
        _make_valid_xnav_dict(extra={"nested": {"items": [leak_str]}}),
    ):
        with pytest.raises(NavExportError) as exc_info:
            verify_xnav_case_export_integrity(payload, **kw)
        assert leak_str not in str(exc_info.value)
        assert exc_info.value.__cause__ is None

    with pytest.raises(FdiNavIntegrityError) as exc_tag:
        fdi_and_xnav_integrity_summary(case_tag=leak_str)
    assert leak_str not in str(exc_tag.value)
    assert exc_tag.value.__cause__ is None

    # Direct clean-str check in fdi_assign also rejects all 9 with 0 echo.
    from ivn.fdi_assign import _arch_check_clean_str

    with pytest.raises(FdiAssignError) as exc_arch:
        _arch_check_clean_str(leak_str, "probe")
    assert leak_str not in str(exc_arch.value)
    assert exc_arch.value.__cause__ is None


def test_43_r3_p2_1_nested_label_approved_flags_and_unnamed_3x4_affine() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    # 1. Nested provenance label claiming clinical use -> FAIL
    qc_nested_lbl = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(extra={"provenance": {"label": "CLINICAL USE ONLY"}}), **kw
    )
    assert qc_nested_lbl.status == "FAIL" and qc_nested_lbl.schema_passed is False
    assert "invalid_clinical_label" in qc_nested_lbl.failure_reasons

    # 2. Contradictory clinical clearance phrase alongside RESEARCH ONLY -> FAIL
    qc_cleared = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(extra={"label": "RESEARCH ONLY - CLEARED CLINICAL USE"}), **kw
    )
    assert qc_cleared.status == "FAIL" and qc_cleared.schema_passed is False
    assert "invalid_clinical_label" in qc_cleared.failure_reasons

    # 3. approved=True and approval_status="approved" -> FAIL
    for bad_gov in (
        {"approved": True},
        {"provenance": {"approved": True}},
        {"approval_status": "approved"},
        {"provenance": {"approval_status": "approved"}},
    ):
        qc_gov = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra=bad_gov), **kw)
        assert qc_gov.status == "FAIL" and qc_gov.schema_passed is False
        assert "approval_must_be_not_approved" in qc_gov.failure_reasons

    # 4. Unnamed 3x4 reflected affine matrix caught -> FAIL (while 3-pt fiducials_lps still PASS!)
    p_unnamed_3x4 = _make_valid_xnav_dict(
        extra={"xform_data": [[-1.0, 0.0, 0.0, 10.0], [0.0, 1.0, 0.0, 20.0], [0.0, 0.0, 1.0, 30.0]]}
    )
    qc_3x4 = verify_xnav_case_export_integrity(p_unnamed_3x4, **kw)
    assert qc_3x4.status == "FAIL" and qc_3x4.frames_passed is False
    assert qc_3x4.min_matrix_det == pytest.approx(-1.0, abs=1e-12)

    p_fid = _make_valid_xnav_dict(
        extra={"fiducials_lps": [[10.0, -20.0, 5.0], [-10.0, -20.0, 5.0], [0.0, -35.0, 5.0]]}
    )
    qc_fid = verify_xnav_case_export_integrity(p_fid, **kw)
    assert qc_fid.status == "PASS" and qc_fid.n_transforms_checked == 1


def test_44_r3_p2_2_unicode_vietnamese_huan_luyen_no_f06_false_positive() -> None:
    clean_vn = "huấn_luyện_mô_hình"
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    qc_x = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"note": clean_vn}), **kw)
    assert qc_x.status == "PASS" and qc_x.phi_free is True

    s_vn = fdi_and_xnav_integrity_summary(xnav_qc=qc_x, case_tag=clean_vn)
    assert s_vn["overall_status"] == "PASS" and s_vn["phi_free"] is True

    from ivn.fdi_assign import _arch_check_clean_str

    assert _arch_check_clean_str(clean_vn, "probe") == clean_vn


def test_45_r3_p3_1_label_whitespace_collapsed_not_double_space_clinical_use_passes() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    for ok_lbl in (
        "NOT  FOR CLINICAL USE",
        "NOT   FOR   CLINICAL   USE",
        "RESEARCH   ONLY",
    ):
        qc = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"label": ok_lbl}), **kw)
        assert qc.status == "PASS" and qc.schema_passed is True, ok_lbl


# ---------------------------------------------------------------------------
# Section H: AUDIT-V2101R2 R4 Regression Suite (P1-1, P2-1, P2-2)
# ---------------------------------------------------------------------------

def test_46_r4_p1_1_all_dicom_ps315_forbidden_identifier_tags_blocked_zero_echo() -> None:
    from ivn.case_store import _FORBIDDEN_IDENTIFIER_TAGS
    from ivn.fdi_assign import _arch_check_clean_str

    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
        require_phi_free=True,
    )
    # Every single tag in ivn.case_store._FORBIDDEN_IDENTIFIER_TAGS plus separator/suffix variants.
    probes = sorted(_FORBIDDEN_IDENTIFIER_TAGS) + [
        "AccessionNumber-TEST",
        "StudyID-SYN",
        "StudyDate=20260101",
        "InstitutionName=ClinicA",
        "ReferringPhysicianName=DrX",
        "Performing_Physician_Name",
        "Operators-Name",
        "Series_Date",
        "Acquisition_Date",
        "Content_Date",
        "Patient_Address",
        "Patient_Telephone_Numbers",
    ]
    for tag in probes:
        for payload in (
            _make_valid_xnav_dict(extra={"nested": {"val": tag}}),
            _make_valid_xnav_dict(extra={"nested": {tag: "VAL123"}}),
        ):
            with pytest.raises(NavExportError) as exc_x:
                verify_xnav_case_export_integrity(payload, **kw)
            assert tag not in str(exc_x.value)
            assert exc_x.value.__cause__ is None

        with pytest.raises(FdiNavIntegrityError) as exc_s:
            fdi_and_xnav_integrity_summary(case_tag=tag)
        assert tag not in str(exc_s.value)
        assert exc_s.value.__cause__ is None

        with pytest.raises(FdiAssignError) as exc_a:
            _arch_check_clean_str(tag, "probe")
        assert tag not in str(exc_a.value)
        assert exc_a.value.__cause__ is None


@pytest.mark.parametrize(
    "f06_str",
    [
        "Hòunsfield 850",
        "bône_dénsity_850",
        "mật độ xương 850",
        "mật độ xương",
        "mat do xuong",
        "D/2",
    ],
)
def test_47_r4_p2_1_diacritic_folded_f06_and_d_slash_2_blocked_clean_vn_preserved(f06_str: str) -> None:
    from ivn.fdi_assign import _arch_check_clean_str

    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
        require_phi_free=True,
    )
    for payload in (
        _make_valid_xnav_dict(extra={"nested": {"val": f06_str}}),
        _make_valid_xnav_dict(extra={"nested": {f06_str: "clean"}}),
    ):
        with pytest.raises(NavExportError) as exc_x:
            verify_xnav_case_export_integrity(payload, **kw)
        assert f06_str not in str(exc_x.value)
        assert exc_x.value.__cause__ is None

    with pytest.raises(FdiNavIntegrityError) as exc_s:
        fdi_and_xnav_integrity_summary(case_tag=f06_str)
    assert f06_str not in str(exc_s.value)
    assert exc_s.value.__cause__ is None

    with pytest.raises(FdiAssignError) as exc_a:
        _arch_check_clean_str(f06_str, "probe")
    assert f06_str not in str(exc_a.value)
    assert exc_a.value.__cause__ is None

    # Clean Vietnamese & technical tags MUST continue passing across all 3 modules!
    for clean_ok in ("huấn_luyện_mô_hình", "thu_nghiem_1", "chu_vi_1", "IMP-46"):
        qc_ok = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra={"note": clean_ok}), **kw)
        assert qc_ok.status == "PASS" and qc_ok.phi_free is True
        s_ok = fdi_and_xnav_integrity_summary(xnav_qc=qc_ok, case_tag=clean_ok)
        assert s_ok["overall_status"] == "PASS" and s_ok["phi_free"] is True
        assert _arch_check_clean_str(clean_ok, "probe") == clean_ok


def test_48_r4_p2_2_sibling_clinical_governance_keys_rejected() -> None:
    kw = dict(
        min_implant_length_mm=6.0,
        max_implant_length_mm=18.0,
        min_implant_diameter_mm=3.0,
        max_implant_diameter_mm=6.0,
    )
    for bad_approval in (
        {"review_status": "approved"},
        {"status": "cleared"},
        {"approval_state": "approved"},
        {"provenance": {"review_status": "approved"}},
        {"requires_doctor_confirmation": False},
        {"provenance": {"requires_doctor_confirmation": False}},
    ):
        qc = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra=bad_approval), **kw)
        assert qc.status == "FAIL" and qc.schema_passed is False, bad_approval
        assert "approval_must_be_not_approved" in qc.failure_reasons

    for bad_clinical_text in (
        {"provenance": {"clinical_label": "CLINICAL USE ONLY"}},
        {"provenance": {"disclaimer": "APPROVED FOR CLINICAL SURGERY"}},
        {"note": "APPROVED FOR CLINICAL SURGERY"},
        {"notice": "CLINICAL USE ONLY"},
        {"warning": "FOR CLINICAL USE"},
        {"banner": "CLEARED CLINICAL USE"},
        {"notes": ["APPROVED FOR CLINICAL SURGERY"]},
    ):
        qc = verify_xnav_case_export_integrity(_make_valid_xnav_dict(extra=bad_clinical_text), **kw)
        assert qc.status == "FAIL" and qc.schema_passed is False, bad_clinical_text
        assert "invalid_clinical_label" in qc.failure_reasons

    # Clean sibling governance values MUST PASS!
    qc_clean = verify_xnav_case_export_integrity(
        _make_valid_xnav_dict(
            extra={
                "review_status": "draft_ai",
                "requires_doctor_confirmation": True,
                "provenance": {"disclaimer": "RESEARCH ONLY - NOT FOR CLINICAL USE"},
            }
        ),
        **kw,
    )
    assert qc_clean.status == "PASS" and qc_clean.schema_passed is True
