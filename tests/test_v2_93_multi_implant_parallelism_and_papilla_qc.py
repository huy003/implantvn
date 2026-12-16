"""V2-93 tests: Multi-implant spherical minimax prosthetic parallelism, common draw axis & papilla QC.

Covers:
1. Exact analytical spherical minimax enclosing cone on S^2:
   - 2-vector exact midpoint & half-angle derivation
   - identical parallel vectors (0 deg)
   - equilateral 3-vector cone exact circumcenter & KKT perturbation optimality
   - obtuse spherical triangle selecting exact 2-point support
   - 6-implant full-arch minimax cone strictly beating naive mean axis & 300 spherical perturbations
   - permutation invariance & SE(3) 1000 mm rigid invariance across 2-, 3-, and 6-implant arches
2. Classification & crestal bone-peak / papilla QC:
   - PASS_STRAIGHT vs PASS_ANGLED_TIBASE vs FAIL exact boundaries
   - coronal platform edge-to-edge clearance ||p_i - p_j|| - (r_i + r_j)
   - colocated & overlapping platforms (< 0 edge clearance -> COLLISION / FAIL)
   - optional & enforced vertical platform step along common_draw_axis_lps
   - zero hardcoded clinical thresholds (all thresholds mandatory)
3. Opt-in VNS parallelism penalty helper (ivn.vns_refine.score_axis_parallelism_penalty):
   - exact 0.0 within limit, smooth quadratic excess penalty outside, SE(3) & permutation invariance
   - zero changes to existing default VNS behavior
4. Tamper-proof, PHI-free Slicer logic summary (real_plan.multi_implant_parallelism_summary):
   - allow_nan=False JSON, ESTIMATED / draft_ai / requires_doctor_confirmation=True
   - exact runtime types (rejecting subclasses & object.__setattr__ extra attrs/method shadowing)
   - independent recomputation & cross-verification rejecting every forged top-level/child mutation
   - EvilStr & 20+ PHI / path / F06 attack classes rejected with 0 PHI echo
   - ReviewGraph 100% immutable
5. Recursive bool/np.bool_ rejection across UserList/deque/ndarray/generators, NaN/Inf/10**400/1e200,
   anti-parallel / hemisphere-exceeding (>= 90 deg) axes, < 2 implants, duplicate IDs, and
   real_lower / real_upper anonymized BlueSky demo bundles smoke.
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
from dataclasses import asdict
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
from ImplantVNLib.logic.real_plan import multi_implant_parallelism_summary  # noqa: E402
from ImplantVNLib.logic.real_sample import load_real_bundle  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate  # noqa: E402
from ivn import frames  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.multi_implant import (  # noqa: E402
    ImplantPairParallelismItem,
    ImplantParallelismInput,
    ImplantSolid,
    MultiImplantError,
    MultiImplantParallelismReport,
    PAIR_SPACING_STATUS_COLLISION,
    PAIR_SPACING_STATUS_PASS,
    PAIR_SPACING_STATUS_TOO_CLOSE,
    PARALLELISM_STATUS_FAIL,
    PARALLELISM_STATUS_PASS_ANGLED_TIBASE,
    PARALLELISM_STATUS_PASS_STRAIGHT,
    _par_phi_or_path_kind,
    _par_unit3_tuple,
    evaluate_multi_implant_parallelism_and_crestal_spacing,
)
from ivn.plan_default import build_bsr_vns_config, build_refine_config, load_planning_presets  # noqa: E402
from ivn.plan_refine import RefineError  # noqa: E402
from ivn.vns_refine import (  # noqa: E402
    BsrVnsConfig,
    bsr_neighborhoods,
    score_axis_parallelism_penalty,
    vns_bsr_maximize,
)


class _BenignSubStr(str):
    """Benign str subclass (must still be rejected by strict type(s) is str)."""


class _EvilStr(str):
    """Adversarial str subclass whose __str__ returns a different payload."""

    def __new__(cls, base: str, rendered: str) -> "_EvilStr":
        obj = super().__new__(cls, base)
        obj._rendered = rendered
        return obj

    def __str__(self) -> str:
        return self._rendered


class _NestedEvilStr(str):
    """Nested adversarial str subclass returning another _EvilStr."""

    def __new__(cls, base: str, mid: str, leaf: str) -> "_NestedEvilStr":
        obj = super().__new__(cls, base)
        obj._mid = mid
        obj._leaf = leaf
        return obj

    def __str__(self) -> str:
        return _EvilStr(self._mid, self._leaf)


class _RaisingEvilStr(str):
    """str subclass whose __str__ raises if ever called."""

    def __str__(self) -> str:
        raise RuntimeError("EvilStr.__str__ must never be called")


class _FlipFlopEvilStr(str):
    """Stateful str subclass switching output on later __str__ calls."""

    def __new__(cls, base: str, payload: str) -> "_FlipFlopEvilStr":
        obj = super().__new__(cls, base)
        obj._payload = payload
        obj._calls = 0
        return obj

    def __str__(self) -> str:
        self._calls += 1
        return super().__str__() if self._calls <= 1 else self._payload


def _cone_axis(axis: np.ndarray, theta_deg: float, phi_deg: float) -> Tuple[float, float, float]:
    """Construct unit vector at polar angle theta_deg and azimuth phi_deg around unit axis."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(a, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    v = math.cos(th) * a + math.sin(th) * (math.cos(ph) * e1 + math.sin(ph) * e2)
    v = v / np.linalg.norm(v)
    return (float(v[0]), float(v[1]), float(v[2]))


def _rigid_transform_1000mm(seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=seed).as_matrix()
    d = rng.normal(size=3)
    d = d / np.linalg.norm(d)
    t = d * 1000.0
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = t
    frames.assert_rigid(mat)
    return rot, t, mat


def _transform_inputs(
    inputs: Sequence[ImplantParallelismInput],
    rot: np.ndarray,
    trans: np.ndarray,
) -> List[ImplantParallelismInput]:
    out: List[ImplantParallelismInput] = []
    for imp in inputs:
        p_t = rot @ np.asarray(imp.platform_lps, dtype=np.float64) + trans
        u_t = rot @ np.asarray(imp.axis_lps, dtype=np.float64)
        out.append(
            ImplantParallelismInput(
                implant_id=imp.implant_id,
                platform_lps=(float(p_t[0]), float(p_t[1]), float(p_t[2])),
                axis_lps=(float(u_t[0]), float(u_t[1]), float(u_t[2])),
                platform_diameter_mm=imp.platform_diameter_mm,
                site_fdi=imp.site_fdi,
            )
        )
    return out


def _assert_all_plain_strings(obj: Any) -> None:
    if isinstance(obj, str):
        assert type(obj) is str
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert type(k) is str
            _assert_all_plain_strings(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_all_plain_strings(item)


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


def _graph_snapshot(gate: WorkflowGate) -> Tuple[Dict[str, Tuple[Any, Any]], Any]:
    return (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        deepcopy(gate.graph.log),
    )


# =============================================================================
# 1. Worktree import hygiene & zero legacy ortho branding
# =============================================================================


def test_01_worktree_imports_resolve_inside_repo_root() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(_REPO_ROOT)


def test_02_zero_legacy_ortho_branding_across_v293_files() -> None:
    banned = "".join(chr(c) for c in (98, 114, 97, 99, 107, 101, 116, 115))
    banned_alt = "".join(chr(c) for c in (105, 110, 118, 105, 115, 97, 108, 105, 103, 110))
    targets = [
        _REPO_ROOT / "ivn" / "multi_implant.py",
        _REPO_ROOT / "ivn" / "vns_refine.py",
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "real_plan.py",
        _REPO_ROOT / "tests" / "test_v2_93_multi_implant_parallelism_and_papilla_qc.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8").lower()
        assert banned not in text, f"Unexpected legacy branding in {path.name}"
        assert banned_alt not in text, f"Unexpected legacy ortho branding in {path.name}"


# =============================================================================
# 2. Exact Spherical Minimax Enclosing Cone on S^2 & Analytical Optimality
# =============================================================================


@pytest.mark.parametrize("half_deg", [0.5, 5.0, 10.0, 24.0, 45.0, 89.5])
def test_03_exact_two_vector_minimax_cone_and_half_angle(half_deg: float) -> None:
    axis_ref = np.array([0.0, 0.0, -1.0])
    u1 = _cone_axis(axis_ref, half_deg, 0.0)
    u2 = _cone_axis(axis_ref, half_deg, 180.0)
    implants = [
        ImplantParallelismInput("IMP-45", (0.0, 0.0, 0.0), u1, 4.0, site_fdi=45),
        ImplantParallelismInput("IMP-47", (10.0, 0.0, 0.0), u2, 4.0, site_fdi=47),
    ]
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=25.0,
        min_inter_implant_edge_mm=3.0,
    )
    np.testing.assert_allclose(rep.common_draw_axis_lps, axis_ref, atol=1e-12, rtol=0.0)
    assert rep.max_half_angle_deg == pytest.approx(half_deg, abs=1e-11)
    assert rep.per_implant_divergence_deg == pytest.approx((half_deg, half_deg), abs=1e-11)
    assert rep.max_pairwise_divergence_deg == pytest.approx(2.0 * half_deg, abs=1e-11)
    assert rep.support_indices == (0, 1)
    assert rep.min_platform_edge_clearance_mm == pytest.approx(6.0, abs=1e-12)
    assert rep.max_vertical_step_mm_measured == pytest.approx(0.0, abs=1e-12)
    if half_deg <= 8.0:
        assert rep.status == PARALLELISM_STATUS_PASS_STRAIGHT
    elif half_deg <= 25.0:
        assert rep.status == PARALLELISM_STATUS_PASS_ANGLED_TIBASE
    else:
        assert rep.status == PARALLELISM_STATUS_FAIL


@pytest.mark.parametrize("n_imp", [2, 3, 6])
def test_04_identical_parallel_vectors_zero_divergence_and_zero_threshold(n_imp: int) -> None:
    axis = (0.3, -0.4, math.sqrt(1.0 - 0.09 - 0.16))
    implants = [
        ImplantParallelismInput(f"IMP-{i + 1}", (8.0 * i, 0.0, 0.0), axis, 4.0)
        for i in range(n_imp)
    ]
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=0.0,
        max_angled_half_angle_deg=0.0,
        min_inter_implant_edge_mm=3.0,
    )
    np.testing.assert_allclose(rep.common_draw_axis_lps, axis, atol=1e-12, rtol=0.0)
    assert rep.max_half_angle_deg == pytest.approx(0.0, abs=1e-12)
    assert rep.max_pairwise_divergence_deg == pytest.approx(0.0, abs=1e-12)
    assert rep.support_indices == (0,)
    assert rep.status == PARALLELISM_STATUS_PASS_STRAIGHT
    assert rep.failure_reasons == ()


@pytest.mark.parametrize("theta_deg", [5.0, 12.0, 18.0, 40.0])
def test_05_equilateral_three_vector_cone_exact_circumcenter_and_optimality(theta_deg: float) -> None:
    true_axis = np.array([0.25, -0.55, 0.80], dtype=np.float64)
    true_axis /= np.linalg.norm(true_axis)
    implants = [
        ImplantParallelismInput(
            f"EQ-{k}",
            (9.0 * k, 1.5 * k, 0.0),
            _cone_axis(true_axis, theta_deg, 120.0 * k),
            4.0,
        )
        for k in range(3)
    ]
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
    )
    np.testing.assert_allclose(rep.common_draw_axis_lps, true_axis, atol=1e-12, rtol=0.0)
    assert rep.max_half_angle_deg == pytest.approx(theta_deg, abs=1e-11)
    assert rep.per_implant_divergence_deg == pytest.approx((theta_deg, theta_deg, theta_deg), abs=1e-11)
    assert rep.support_indices == (0, 1, 2)

    # Analytical pairwise angle on equilateral cone: cos(psi) = 1 - 1.5 * sin^2(theta)
    expected_pair = math.degrees(math.acos(1.0 - 1.5 * (math.sin(math.radians(theta_deg)) ** 2)))
    assert rep.max_pairwise_divergence_deg == pytest.approx(expected_pair, abs=1e-10)

    # Verify strict global minimax optimality against 200 spherical perturbations around c*
    units = np.asarray([imp.axis_lps for imp in implants], dtype=np.float64)
    c_star = np.asarray(rep.common_draw_axis_lps, dtype=np.float64)
    rng = np.random.default_rng(9305 + int(theta_deg))
    for _ in range(200):
        delta = rng.normal(size=3)
        delta -= float(np.dot(delta, c_star)) * c_star
        dn = float(np.linalg.norm(delta))
        if dn < 1e-9:
            continue
        c_pert = c_star + 1e-3 * (delta / dn)
        c_pert /= np.linalg.norm(c_pert)
        pert_max = max(
            math.degrees(math.atan2(float(np.linalg.norm(np.cross(u, c_pert))), float(np.dot(u, c_pert))))
            for u in units
        )
        assert pert_max > rep.max_half_angle_deg + 1e-6


def test_06_obtuse_spherical_triangle_selects_exact_two_point_support() -> None:
    axis_ref = np.array([0.0, 0.0, 1.0])
    implants = [
        ImplantParallelismInput("OBT-1", (0.0, 0.0, 0.0), _cone_axis(axis_ref, 12.0, 0.0), 4.0),
        ImplantParallelismInput("OBT-2", (10.0, 0.0, 0.0), _cone_axis(axis_ref, 12.0, 180.0), 4.0),
        ImplantParallelismInput("OBT-3", (20.0, 0.0, 0.0), _cone_axis(axis_ref, 3.0, 90.0), 4.0),
    ]
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=15.0,
        max_angled_half_angle_deg=25.0,
        min_inter_implant_edge_mm=3.0,
    )
    np.testing.assert_allclose(rep.common_draw_axis_lps, axis_ref, atol=1e-12, rtol=0.0)
    assert rep.max_half_angle_deg == pytest.approx(12.0, abs=1e-11)
    assert rep.per_implant_divergence_deg == pytest.approx((12.0, 12.0, 3.0), abs=1e-11)
    assert rep.support_indices == (0, 1)


def test_07_six_implant_full_arch_minimax_cone_beats_mean_axis_and_perturbation_optimal() -> None:
    """6-implant full-arch: 3 acute boundary vectors at 14 deg + 3 clustered interior vectors."""
    true_axis = np.array([-0.15, 0.25, -0.95655632], dtype=np.float64)
    true_axis /= np.linalg.norm(true_axis)
    # Place 3 boundary implants on 14 deg cone (acute triangle) + 3 interior implants pulled toward phi=0
    specs = [
        ("FA-16", (-22.0, 12.0, 0.0), 14.0, 10.0, 4.2, 16),
        ("FA-14", (-14.0, 4.0, 0.5), 14.0, 130.0, 4.0, 14),
        ("FA-12", (-6.0, -2.0, 0.8), 10.0, 15.0, 3.5, 12),
        ("FA-22", (6.0, -2.0, 0.7), 11.0, 20.0, 3.5, 22),
        ("FA-24", (14.0, 4.0, 0.4), 12.0, 5.0, 4.0, 24),
        ("FA-26", (22.0, 12.0, 0.1), 14.0, 250.0, 4.2, 26),
    ]
    implants = [
        ImplantParallelismInput(iid, pos, _cone_axis(true_axis, th, ph), diam, site_fdi=fdi)
        for iid, pos, th, ph, diam, fdi in specs
    ]
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=15.0,
        min_inter_implant_edge_mm=3.0,
    )
    assert len(rep.pairs) == 15
    np.testing.assert_allclose(rep.common_draw_axis_lps, true_axis, atol=1e-11, rtol=0.0)
    assert rep.max_half_angle_deg == pytest.approx(14.0, abs=1e-10)
    assert rep.support_indices == (0, 1, 5)
    assert rep.status == PARALLELISM_STATUS_PASS_ANGLED_TIBASE

    # Verify exact minimax cone strictly beats the naive mean axis (which is pulled toward interior cluster)
    units = np.asarray([imp.axis_lps for imp in implants], dtype=np.float64)
    mean_axis = np.sum(units, axis=0)
    mean_axis /= np.linalg.norm(mean_axis)
    mean_max_deg = max(
        math.degrees(math.atan2(float(np.linalg.norm(np.cross(u, mean_axis))), float(np.dot(u, mean_axis))))
        for u in units
    )
    assert mean_max_deg > rep.max_half_angle_deg + 1.0  # Naive mean would falsely exceed 15 deg!

    # Verify 300 spherical perturbations strictly worsen max half-angle
    c_star = np.asarray(rep.common_draw_axis_lps, dtype=np.float64)
    rng = np.random.default_rng(9307)
    for _ in range(300):
        delta = rng.normal(size=3)
        delta -= float(np.dot(delta, c_star)) * c_star
        dn = float(np.linalg.norm(delta))
        if dn < 1e-9:
            continue
        c_pert = c_star + 5e-4 * (delta / dn)
        c_pert /= np.linalg.norm(c_pert)
        pert_max = max(
            math.degrees(math.atan2(float(np.linalg.norm(np.cross(u, c_pert))), float(np.dot(u, c_pert))))
            for u in units
        )
        assert pert_max > rep.max_half_angle_deg + 1e-7


def test_08_permutation_invariance_across_six_implants() -> None:
    true_axis = np.array([0.1, -0.2, -0.974679434], dtype=np.float64)
    true_axis /= np.linalg.norm(true_axis)
    base = [
        ImplantParallelismInput(f"ARCH-{k}", (8.5 * k, 1.2 * (k % 3), 0.4 * k), _cone_axis(true_axis, 6.0 + 1.5 * k, 55.0 * k), 4.0)
        for k in range(6)
    ]
    ref = evaluate_multi_implant_parallelism_and_crestal_spacing(
        base,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
        max_vertical_step_mm=5.0,
    )
    rng = np.random.default_rng(9308)
    for _ in range(10):
        perm = [base[int(i)] for i in rng.permutation(len(base))]
        got = evaluate_multi_implant_parallelism_and_crestal_spacing(
            perm,
            max_straight_half_angle_deg=8.0,
            max_angled_half_angle_deg=20.0,
            min_inter_implant_edge_mm=3.0,
            max_vertical_step_mm=5.0,
        )
        np.testing.assert_allclose(got.common_draw_axis_lps, ref.common_draw_axis_lps, atol=1e-12, rtol=0.0)
        assert got.max_half_angle_deg == pytest.approx(ref.max_half_angle_deg, abs=1e-11)
        assert got.max_pairwise_divergence_deg == pytest.approx(ref.max_pairwise_divergence_deg, abs=1e-11)
        assert got.min_platform_edge_clearance_mm == pytest.approx(ref.min_platform_edge_clearance_mm, abs=1e-11)
        assert got.max_vertical_step_mm_measured == pytest.approx(ref.max_vertical_step_mm_measured, abs=1e-11)
        assert got.status == ref.status


@pytest.mark.parametrize("n_imp", [2, 3, 6])
@pytest.mark.parametrize("seed", [13, 47, 93])
def test_09_se3_1000mm_invariance_2_3_and_6_implants(n_imp: int, seed: int) -> None:
    axis_ref = np.array([0.05, -0.1, -0.993730345], dtype=np.float64)
    axis_ref /= np.linalg.norm(axis_ref)
    base = [
        ImplantParallelismInput(
            f"SE3-{k}",
            (9.0 * k, 2.0 * math.sin(k), 0.7 * k),
            _cone_axis(axis_ref, 5.0 + 2.0 * (k % 3), 120.0 * k + 15.0),
            3.8 + 0.2 * (k % 3),
        )
        for k in range(n_imp)
    ]
    ref = evaluate_multi_implant_parallelism_and_crestal_spacing(
        base,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
        max_vertical_step_mm=5.0,
    )
    rot, trans, _ = _rigid_transform_1000mm(seed * 10 + n_imp)
    transformed = _transform_inputs(base, rot, trans)
    got = evaluate_multi_implant_parallelism_and_crestal_spacing(
        transformed,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
        max_vertical_step_mm=5.0,
    )
    np.testing.assert_allclose(
        got.common_draw_axis_lps,
        rot @ np.asarray(ref.common_draw_axis_lps, dtype=np.float64),
        atol=1e-11,
        rtol=0.0,
    )
    assert got.per_implant_divergence_deg == pytest.approx(ref.per_implant_divergence_deg, abs=1e-10)
    assert got.max_half_angle_deg == pytest.approx(ref.max_half_angle_deg, abs=1e-10)
    assert got.max_pairwise_divergence_deg == pytest.approx(ref.max_pairwise_divergence_deg, abs=1e-10)
    assert got.min_platform_edge_clearance_mm == pytest.approx(ref.min_platform_edge_clearance_mm, abs=1e-10)
    assert got.max_vertical_step_mm_measured == pytest.approx(ref.max_vertical_step_mm_measured, abs=1e-10)
    assert got.status == ref.status
    assert got.angle_status == ref.angle_status
    assert got.spacing_status == ref.spacing_status
    assert got.vertical_step_passed is ref.vertical_step_passed
    assert got.has_collision is ref.has_collision


# =============================================================================
# 3. Thresholds, Spacing, Collision, Vertical Step & Zero Hidden Defaults
# =============================================================================


@pytest.mark.parametrize(
    ("half_deg", "max_straight", "max_angled", "expected_status", "expected_angle"),
    [
        (8.0, 8.0, 17.0, PARALLELISM_STATUS_PASS_STRAIGHT, PARALLELISM_STATUS_PASS_STRAIGHT),
        (8.01, 8.0, 17.0, PARALLELISM_STATUS_PASS_ANGLED_TIBASE, PARALLELISM_STATUS_PASS_ANGLED_TIBASE),
        (17.0, 8.0, 17.0, PARALLELISM_STATUS_PASS_ANGLED_TIBASE, PARALLELISM_STATUS_PASS_ANGLED_TIBASE),
        (17.01, 8.0, 17.0, PARALLELISM_STATUS_FAIL, PARALLELISM_STATUS_FAIL),
        (10.0, 10.0, 10.0, PARALLELISM_STATUS_PASS_STRAIGHT, PARALLELISM_STATUS_PASS_STRAIGHT),
        (10.01, 10.0, 10.0, PARALLELISM_STATUS_FAIL, PARALLELISM_STATUS_FAIL),
    ],
)
def test_10_classification_boundaries_straight_vs_angled_tibase_vs_fail(
    half_deg: float,
    max_straight: float,
    max_angled: float,
    expected_status: str,
    expected_angle: str,
) -> None:
    z = np.array([0.0, 0.0, 1.0])
    implants = [
        ImplantParallelismInput("A-1", (0.0, 0.0, 0.0), _cone_axis(z, half_deg, 0.0), 4.0),
        ImplantParallelismInput("A-2", (10.0, 0.0, 0.0), _cone_axis(z, half_deg, 180.0), 4.0),
    ]
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=max_straight,
        max_angled_half_angle_deg=max_angled,
        min_inter_implant_edge_mm=3.0,
    )
    assert rep.status == expected_status
    assert rep.angle_status == expected_angle
    assert rep.spacing_status == PAIR_SPACING_STATUS_PASS
    if expected_status == PARALLELISM_STATUS_FAIL:
        assert "ANGLE_EXCEEDED" in rep.failure_reasons
    else:
        assert rep.failure_reasons == ()


def test_11_crestal_papilla_edge_clearance_tarnow_spacing_pass_and_too_close() -> None:
    # Mixed diameters: r1 = 1.75 mm (D=3.5), r2 = 2.25 mm (D=4.5) => r1 + r2 = 4.0 mm
    # Center distance 7.0 mm => exact edge clearance 3.0 mm (PASS at min_edge=3.0)
    imp_pass = [
        ImplantParallelismInput("P-35", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.5),
        ImplantParallelismInput("P-36", (7.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.5),
    ]
    rep_ok = evaluate_multi_implant_parallelism_and_crestal_spacing(
        imp_pass,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    assert rep_ok.min_platform_edge_clearance_mm == pytest.approx(3.0, abs=1e-12)
    assert rep_ok.spacing_status == PAIR_SPACING_STATUS_PASS
    assert rep_ok.status == PARALLELISM_STATUS_PASS_STRAIGHT
    assert rep_ok.pairs[0].passed is True

    # Center distance 6.9999 mm => edge clearance 2.9999 mm < 3.0 => TOO_CLOSE / FAIL
    imp_close = [
        ImplantParallelismInput("P-35", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.5),
        ImplantParallelismInput("P-36", (6.9999, 0.0, 0.0), (0.0, 0.0, 1.0), 4.5),
    ]
    rep_fail = evaluate_multi_implant_parallelism_and_crestal_spacing(
        imp_close,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    assert rep_fail.min_platform_edge_clearance_mm == pytest.approx(2.9999, abs=1e-12)
    assert rep_fail.spacing_status == PAIR_SPACING_STATUS_TOO_CLOSE
    assert rep_fail.has_collision is False
    assert rep_fail.angle_status == PARALLELISM_STATUS_PASS_STRAIGHT
    assert rep_fail.status == PARALLELISM_STATUS_FAIL
    assert rep_fail.pairs[0].spacing_status == PAIR_SPACING_STATUS_TOO_CLOSE
    assert rep_fail.pairs[0].passed is False
    assert "TOO_CLOSE[P-35,P-36]" in rep_fail.failure_reasons


@pytest.mark.parametrize("center_dist", [0.0, 1.5, 3.999])
def test_12_colocated_and_overlapping_platforms_classify_as_collision_fail(center_dist: float) -> None:
    implants = [
        ImplantParallelismInput("COL-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ImplantParallelismInput("COL-2", (center_dist, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
    ]
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=10.0,
        max_angled_half_angle_deg=25.0,
        min_inter_implant_edge_mm=3.0,
    )
    assert rep.min_platform_edge_clearance_mm == pytest.approx(center_dist - 4.0, abs=1e-12)
    assert rep.min_platform_edge_clearance_mm < 0.0
    assert rep.has_collision is True
    assert rep.spacing_status == PAIR_SPACING_STATUS_COLLISION
    assert rep.status == PARALLELISM_STATUS_FAIL
    assert rep.pairs[0].collision is True
    assert rep.pairs[0].spacing_status == PAIR_SPACING_STATUS_COLLISION
    assert rep.pairs[0].passed is False
    assert "COLLISION[COL-1,COL-2]" in rep.failure_reasons


def test_13_vertical_platform_step_optional_and_enforced_threshold() -> None:
    # Draw axis = (0, 0, 1); platforms differ by dx=8, dz=2.5 => center=sqrt(70.25), vertical_step=2.5
    implants = [
        ImplantParallelismInput("VS-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ImplantParallelismInput("VS-2", (8.0, 0.0, 2.5), (0.0, 0.0, 1.0), 4.0),
    ]
    rep_none = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
        max_vertical_step_mm=None,
    )
    assert rep_none.max_vertical_step_mm_measured == pytest.approx(2.5, abs=1e-12)
    assert rep_none.vertical_step_passed is True
    assert rep_none.status == PARALLELISM_STATUS_PASS_STRAIGHT

    rep_exact = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
        max_vertical_step_mm=2.5,
    )
    assert rep_exact.vertical_step_passed is True
    assert rep_exact.status == PARALLELISM_STATUS_PASS_STRAIGHT

    rep_exceed = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
        max_vertical_step_mm=2.0,
    )
    assert rep_exceed.vertical_step_passed is False
    assert rep_exceed.status == PARALLELISM_STATUS_FAIL
    assert "VERTICAL_STEP_EXCEEDED[VS-1,VS-2]" in rep_exceed.failure_reasons


def test_14_zero_hardcoded_clinical_thresholds_all_mandatory() -> None:
    implants = [
        ImplantParallelismInput("M-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ImplantParallelismInput("M-2", (5.5, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),  # edge=1.5 mm
    ]
    with pytest.raises(TypeError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(implants)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(
            implants, max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=20.0
        )  # type: ignore[call-arg]
    # Caller controls threshold: 1.5 mm passes when min_edge=1.0, fails when min_edge=3.0 (no hardcoded 3.0!)
    assert evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=1.0,
    ).status == PARALLELISM_STATUS_PASS_STRAIGHT
    assert evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
    ).status == PARALLELISM_STATUS_FAIL


# =============================================================================
# 4. Fail-Closed Structural, Geometric & Numeric Adversarial Tests
# =============================================================================


def test_15_fail_closed_fewer_than_two_implants_and_duplicate_ids() -> None:
    imp1 = ImplantParallelismInput("DUP-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
    imp2 = ImplantParallelismInput("DUP-1", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
    kw = dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=20.0, min_inter_implant_edge_mm=3.0)
    for bad in ([], [imp1], [imp1, imp2], None, "ab", b"ab", {"a": imp1, "b": imp2}, {imp1}, True):
        with pytest.raises(MultiImplantError):
            evaluate_multi_implant_parallelism_and_crestal_spacing(bad, **kw)  # type: ignore[arg-type]
    # Infinite generator fails closed via bounded cap
    inf_gen = (
        ImplantParallelismInput(f"G-{i}", (10.0 * i, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
        for i in itertools.count()
    )
    with pytest.raises(MultiImplantError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(inf_gen, **kw)  # type: ignore[arg-type]


def test_16_fail_closed_antiparallel_and_hemisphere_exceeding_axes() -> None:
    kw = dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=30.0, min_inter_implant_edge_mm=3.0)
    # 1. Exact anti-parallel (180 deg, half-angle 90 deg)
    with pytest.raises(MultiImplantError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(
            [
                ImplantParallelismInput("AP-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
                ImplantParallelismInput("AP-2", (10.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0),
            ],
            **kw,
        )
    # 2. 3 coplanar 120 deg equatorial vectors (half-angle = 90 deg, no open hemisphere)
    eq3 = [
        ImplantParallelismInput(
            f"EQ90-{k}",
            (10.0 * k, 0.0, 0.0),
            (math.cos(math.radians(120.0 * k)), math.sin(math.radians(120.0 * k)), 0.0),
            4.0,
        )
        for k in range(3)
    ]
    with pytest.raises(MultiImplantError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(eq3, **kw)
    # 3. 4 regular tetrahedron vectors (half-angle ~109.47 deg > 90 deg)
    tet = [
        ImplantParallelismInput("T-1", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 4.0),
        ImplantParallelismInput("T-2", (10.0, 0.0, 0.0), (1.0, -1.0, -1.0), 4.0),
        ImplantParallelismInput("T-3", (20.0, 0.0, 0.0), (-1.0, 1.0, -1.0), 4.0),
        ImplantParallelismInput("T-4", (30.0, 0.0, 0.0), (-1.0, -1.0, 1.0), 4.0),
    ]
    with pytest.raises(MultiImplantError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(tet, **kw)
    # 4. 2 anti-parallel + 1 orthogonal (half-angle = 90 deg)
    with pytest.raises(MultiImplantError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(
            [
                ImplantParallelismInput("M-1", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 4.0),
                ImplantParallelismInput("M-2", (10.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 4.0),
                ImplantParallelismInput("M-3", (20.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ],
            **kw,
        )
    # 5. Rotated anti-parallel & rotated equatorial triplet under SE(3) 1000 mm still fail closed
    rot, trans, _ = _rigid_transform_1000mm(9316)
    with pytest.raises(MultiImplantError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(_transform_inputs(eq3, rot, trans), **kw)
    with pytest.raises(MultiImplantError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(
            _transform_inputs(
                [
                    ImplantParallelismInput("AP-R1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
                    ImplantParallelismInput("AP-R2", (10.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0),
                ],
                rot,
                trans,
            ),
            **kw,
        )


def test_17_recursive_bool_and_np_bool_rejected_across_userlist_deque_ndarray() -> None:
    cyclic: list = [0.0, 1.0]
    cyclic.append(cyclic)
    bad_vecs: List[Any] = [
        (True, 0.0, 1.0),
        (0.0, np.bool_(False), 1.0),
        UserList([True, 0.0, 1.0]),
        UserList([0.0, np.bool_(True), 1.0]),
        deque([False, 0.0, 1.0]),
        deque([0.0, 0.0, np.bool_(True)]),
        UserList([deque([True]), 0.0, 1.0]),
        np.array([True, False, True], dtype=bool),
        np.array([np.bool_(True), 0.0, 1.0], dtype=object),
        (x for x in (True, 0.0, 1.0)),
        cyclic,
    ]
    for bv in bad_vecs:
        with pytest.raises(MultiImplantError):
            ImplantParallelismInput("B-1", bv, (0.0, 0.0, 1.0), 4.0)
        with pytest.raises(MultiImplantError):
            ImplantParallelismInput("B-2", (0.0, 0.0, 0.0), bv, 4.0)
    for bad_num in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(MultiImplantError):
            ImplantParallelismInput("B-3", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), bad_num)  # type: ignore[arg-type]
        valid = [
            ImplantParallelismInput("V-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("V-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ]
        for key in ("max_straight_half_angle_deg", "max_angled_half_angle_deg", "min_inter_implant_edge_mm", "max_vertical_step_mm"):
            kw: Dict[str, Any] = dict(
                max_straight_half_angle_deg=8.0,
                max_angled_half_angle_deg=20.0,
                min_inter_implant_edge_mm=3.0,
                max_vertical_step_mm=2.0,
            )
            kw[key] = bad_num
            with pytest.raises(MultiImplantError):
                evaluate_multi_implant_parallelism_and_crestal_spacing(valid, **kw)


def test_18_nan_inf_overflow_10_400_and_1e200_fail_closed() -> None:
    for bad in (float("nan"), float("inf"), float("-inf"), 10**400, -(10**400), complex(1.0, 0.0), "4.0", None):
        with pytest.raises(MultiImplantError):
            ImplantParallelismInput("N-1", (bad, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)  # type: ignore[arg-type]
        with pytest.raises(MultiImplantError):
            ImplantParallelismInput("N-2", (0.0, 0.0, 0.0), (bad, 0.0, 1.0), 4.0)  # type: ignore[arg-type]
        with pytest.raises(MultiImplantError):
            ImplantParallelismInput("N-3", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), bad)  # type: ignore[arg-type]

    # 1e200 coordinate & diameter fail closed; 1e200 axis rescales safely without overflow/NaN; 1e-200 axis fails
    with pytest.raises(MultiImplantError):
        ImplantParallelismInput("BIG-P", (1e200, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
    with pytest.raises(MultiImplantError):
        ImplantParallelismInput("BIG-D", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e200)
    with pytest.raises(MultiImplantError):
        ImplantParallelismInput("TINY-A", (0.0, 0.0, 0.0), (1e-200, 0.0, 0.0), 4.0)
    imp_big_ax = ImplantParallelismInput("BIG-A", (0.0, 0.0, 0.0), (1e200, 1e200, 1e200), 4.0)
    np.testing.assert_allclose(imp_big_ax.axis_lps, (1.0 / math.sqrt(3.0),) * 3, atol=1e-15, rtol=0.0)

    valid = [
        ImplantParallelismInput("V-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ImplantParallelismInput("V-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
    ]
    bad_thresholds = [
        dict(max_straight_half_angle_deg=float("nan"), max_angled_half_angle_deg=20.0, min_inter_implant_edge_mm=3.0),
        dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=float("nan"), min_inter_implant_edge_mm=3.0),
        dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=20.0, min_inter_implant_edge_mm=float("nan")),
        dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=20.0, min_inter_implant_edge_mm=3.0, max_vertical_step_mm=float("nan")),
        dict(max_straight_half_angle_deg=10**400, max_angled_half_angle_deg=20.0, min_inter_implant_edge_mm=3.0),
        dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=1e200, min_inter_implant_edge_mm=3.0),
        dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=20.0, min_inter_implant_edge_mm=1e200),
        dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=20.0, min_inter_implant_edge_mm=3.0, max_vertical_step_mm=1e200),
        dict(max_straight_half_angle_deg=15.0, max_angled_half_angle_deg=10.0, min_inter_implant_edge_mm=3.0),
        dict(max_straight_half_angle_deg=-1.0, max_angled_half_angle_deg=10.0, min_inter_implant_edge_mm=3.0),
        dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=90.0, min_inter_implant_edge_mm=3.0),
        dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=20.0, min_inter_implant_edge_mm=-0.1),
        dict(max_straight_half_angle_deg=8.0, max_angled_half_angle_deg=20.0, min_inter_implant_edge_mm=3.0, max_vertical_step_mm=-0.1),
    ]
    for kw in bad_thresholds:
        with pytest.raises(MultiImplantError):
            evaluate_multi_implant_parallelism_and_crestal_spacing(valid, **kw)


def test_19_valid_userlist_deque_and_generator_inputs_and_from_solid_from_plan() -> None:
    a = ImplantParallelismInput("A", UserList([0.0, 0.0, 0.0]), deque([0.0, 0.0, 1.0]), 4.0)
    b = ImplantParallelismInput("B", (x for x in (1.0, 0.0, 0.0)), np.array([0.0, 0.0, 1.0]), 4.0)
    # Single-letter IDs A & B colliding must NOT false-positive trigger drive-letter PHI regex
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        deque([a, b]),
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
    )
    assert rep.status == PARALLELISM_STATUS_FAIL
    assert rep.spacing_status == PAIR_SPACING_STATUS_COLLISION
    assert rep.failure_reasons == ("COLLISION[A,B]",)
    summ = multi_implant_parallelism_summary(rep)
    assert summ["status"] == PARALLELISM_STATUS_FAIL
    assert summ["has_collision"] is True

    solid = ImplantSolid.cylinder("SOL-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.1)
    plan = ImplantPlan("standard", 4.1, 10.0, (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none", catalog_ref="CAT-1")
    i1 = ImplantParallelismInput.from_solid(solid, site_fdi=45)
    i2 = ImplantParallelismInput.from_plan(plan, "PLN-2", site_fdi=47)
    rep2 = evaluate_multi_implant_parallelism_and_crestal_spacing(
        UserList([i1, i2]),
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
    )
    assert rep2.status == PARALLELISM_STATUS_PASS_STRAIGHT
    assert rep2.min_platform_edge_clearance_mm == pytest.approx(5.9, abs=1e-12)


def test_20_invalid_site_fdi_rejected_with_multi_implant_error() -> None:
    for bad_fdi in (0, 9, 19, 51, 99, -11, True, np.bool_(True), 46.0, "46"):
        with pytest.raises(MultiImplantError):
            ImplantParallelismInput("FDI-X", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, site_fdi=bad_fdi)  # type: ignore[arg-type]
    for ok_fdi in (11, 26, 36, 48):
        inp = ImplantParallelismInput(f"FDI-{ok_fdi}", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, site_fdi=ok_fdi)
        assert inp.site_fdi == ok_fdi


# =============================================================================
# 5. VNS Opt-In Parallelism Penalty Helper & Default VNS Regression Check
# =============================================================================


def test_21_vns_score_axis_parallelism_penalty_analytical_and_smooth_quadratic() -> None:
    z = np.array([0.0, 0.0, 1.0])
    r1 = _cone_axis(z, 0.0, 0.0)
    r2 = _cone_axis(z, 5.0, 90.0)
    # Within limit (exact boundary 10.0 deg) -> 0.0
    cand_in = _cone_axis(z, 10.0, 0.0)
    assert score_axis_parallelism_penalty(cand_in, [r1], max_allowed_divergence_deg=10.0, weight=2.5) == 0.0
    # Empty reference axes -> 0.0
    assert score_axis_parallelism_penalty(cand_in, [], max_allowed_divergence_deg=5.0, weight=10.0) == 0.0
    # Weight 0 -> 0.0
    assert score_axis_parallelism_penalty(_cone_axis(z, 30.0, 0.0), [r1], max_allowed_divergence_deg=5.0, weight=0.0) == 0.0

    # Outside limit: 20 deg from r1 with limit 15 deg, weight 2.0 => 2.0 * (20 - 15)^2 = 50.0
    cand_out = _cone_axis(z, 20.0, 0.0)
    pen = score_axis_parallelism_penalty(cand_out, [r1], max_allowed_divergence_deg=15.0, weight=2.0)
    assert pen == pytest.approx(50.0, abs=1e-11)

    # Multiple references: exact sum of squared excesses & permutation bit-exact invariance
    refs = [r1, r2, _cone_axis(z, 12.0, 180.0)]
    p_a = score_axis_parallelism_penalty(cand_out, refs, max_allowed_divergence_deg=10.0, weight=1.5)
    p_b = score_axis_parallelism_penalty(cand_out, list(reversed(refs)), max_allowed_divergence_deg=10.0, weight=1.5)
    assert p_a == p_b
    assert p_a > 0.0

    # Strict monotonicity as divergence increases beyond limit
    p_22 = score_axis_parallelism_penalty(_cone_axis(z, 22.0, 0.0), [r1], max_allowed_divergence_deg=15.0, weight=2.0)
    assert p_22 > pen

    # SE(3) invariance across 10 random SO(3) rotations
    for seed in range(10):
        rot = Rotation.random(random_state=9321 + seed).as_matrix()
        cand_rot = rot @ np.asarray(cand_out)
        refs_rot = [rot @ np.asarray(r) for r in refs]
        p_rot = score_axis_parallelism_penalty(cand_rot, refs_rot, max_allowed_divergence_deg=10.0, weight=1.5)
        assert p_rot == pytest.approx(p_a, abs=1e-10)


def test_22_vns_score_axis_parallelism_penalty_fail_closed_adversarial() -> None:
    z = (0.0, 0.0, 1.0)
    cyclic: list = [0.0, 1.0]
    cyclic.append(cyclic)
    bad_vecs: List[Any] = [
        (True, 0.0, 1.0),
        UserList([True, 0.0, 1.0]),
        deque([0.0, np.bool_(False), 1.0]),
        UserList([deque([np.bool_(True)]), 0.0, 1.0]),
        np.array([True, False, True], dtype=bool),
        np.array([np.bool_(True), 0.0, 1.0], dtype=object),
        (float("nan"), 0.0, 1.0),
        (float("inf"), 0.0, 1.0),
        (10**400, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (1e-200, 0.0, 0.0),
        "001",
        cyclic,
    ]
    for bv in bad_vecs:
        with pytest.raises(RefineError):
            score_axis_parallelism_penalty(bv, [z], max_allowed_divergence_deg=10.0, weight=1.0)
        with pytest.raises(RefineError):
            score_axis_parallelism_penalty(z, [bv], max_allowed_divergence_deg=10.0, weight=1.0)

    # Overflow penalty (weight=1e308, excess=10 => inf) fails closed
    with pytest.raises(RefineError):
        score_axis_parallelism_penalty((1.0, 0.0, 0.0), [z], max_allowed_divergence_deg=10.0, weight=1e308)
    # Invalid weight or max_allowed_divergence_deg
    for bad_w in (-0.1, float("nan"), float("inf"), True, np.bool_(True), 10**400):
        with pytest.raises(RefineError):
            score_axis_parallelism_penalty(z, [z], max_allowed_divergence_deg=10.0, weight=bad_w)  # type: ignore[arg-type]
    for bad_deg in (-1.0, 180.1, 1e200, float("nan"), float("inf"), True, np.bool_(False), 10**400):
        with pytest.raises(RefineError):
            score_axis_parallelism_penalty(z, [z], max_allowed_divergence_deg=bad_deg, weight=1.0)  # type: ignore[arg-type]
    # Exceeding reference axis cap (>256) or infinite generator fails closed
    with pytest.raises(RefineError):
        score_axis_parallelism_penalty(z, [z] * 257, max_allowed_divergence_deg=10.0, weight=1.0)
    with pytest.raises(RefineError):
        score_axis_parallelism_penalty(z, (z for _ in itertools.count()), max_allowed_divergence_deg=10.0, weight=1.0)


def test_23_vns_default_behavior_bit_identical_unchanged() -> None:
    cfg = BsrVnsConfig(rng_seed=42, kmax=3, max_stall_rounds=2)
    nbs = bsr_neighborhoods(cfg, with_radius=False)
    res1 = vns_bsr_maximize(
        lambda q: (-sum((x - 1.0) ** 2 for x in q), None),
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (-5.0,) * 5,
        (5.0,) * 5,
        nbs,
        (cfg.shake_pos_mm,) * 3 + (cfg.shake_ang_deg,) * 2,
        kmax=cfg.kmax,
        max_stall_rounds=cfg.max_stall_rounds,
        epsilon=cfg.epsilon,
        max_evaluations=80,
        rng_seed=42,
    )
    res2 = vns_bsr_maximize(
        lambda q: (-sum((x - 1.0) ** 2 for x in q), None),
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (-5.0,) * 5,
        (5.0,) * 5,
        nbs,
        (cfg.shake_pos_mm,) * 3 + (cfg.shake_ang_deg,) * 2,
        kmax=cfg.kmax,
        max_stall_rounds=cfg.max_stall_rounds,
        epsilon=cfg.epsilon,
        max_evaluations=80,
        rng_seed=42,
    )
    assert res1["q"] == res2["q"]
    assert res1["value"] == res2["value"]
    assert res1["value"] > -0.5


# =============================================================================
# 6. Tamper-Proof, PHI-Free Slicer Summary (real_plan.py) & ReviewGraph Lock
# =============================================================================


def test_24_real_plan_summary_valid_straight_angled_and_fail_allow_nan_false() -> None:
    z = np.array([0.0, 0.0, 1.0])
    cases = [
        (4.0, 10.0, PARALLELISM_STATUS_PASS_STRAIGHT),
        (14.0, 10.0, PARALLELISM_STATUS_PASS_ANGLED_TIBASE),
        (25.0, 10.0, PARALLELISM_STATUS_FAIL),
        (2.0, 2.0, PARALLELISM_STATUS_FAIL),  # collision
    ]
    for half_deg, dist_mm, expected_st in cases:
        rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
            [
                ImplantParallelismInput("IMP-45", (0.0, 0.0, 0.0), _cone_axis(z, half_deg, 0.0), 4.0, site_fdi=45),
                ImplantParallelismInput("IMP-47", (dist_mm, 0.0, 0.0), _cone_axis(z, half_deg, 180.0), 4.0, site_fdi=47),
            ],
            max_straight_half_angle_deg=8.0,
            max_angled_half_angle_deg=17.0,
            min_inter_implant_edge_mm=3.0,
            max_vertical_step_mm=2.0,
        )
        summ = multi_implant_parallelism_summary(rep)
        assert summ["label"] == "ESTIMATED"
        assert summ["review_status"] == "draft_ai"
        assert summ["requires_doctor_confirmation"] is True
        assert summ["phi_free"] is True
        assert summ["frame"] == "CBCT_LPS"
        assert summ["status"] == expected_st
        assert summ["implant_count"] == 2
        assert summ["pair_count"] == 1
        assert summ["max_half_angle_deg"] == pytest.approx(rep.max_half_angle_deg, abs=1e-12)
        assert summ["min_platform_edge_clearance_mm"] == pytest.approx(rep.min_platform_edge_clearance_mm, abs=1e-12)
        _assert_all_plain_strings(summ)
        raw_json = json.dumps(summ, allow_nan=False, ensure_ascii=False)
        assert "NaN" not in raw_json and "Infinity" not in raw_json


def test_25_real_plan_summary_rejects_subclasses_and_extra_attrs() -> None:
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("S-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("S-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    # 1. Non-report objects rejected
    for non_rep in (None, {}, asdict(rep), "PASS_STRAIGHT", 42, True):
        with pytest.raises(ValueError):
            multi_implant_parallelism_summary(non_rep)

    # 2. Subclass of MultiImplantParallelismReport overriding __post_init__ & validate -> rejected
    class _ForgedReport(MultiImplantParallelismReport):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    forged_sub = _ForgedReport(**{f.name: getattr(rep, f.name) for f in MultiImplantParallelismReport.__dataclass_fields__.values()})
    with pytest.raises(ValueError):
        multi_implant_parallelism_summary(forged_sub)

    # 3. Subclass of ImplantParallelismInput injected into report -> rejected
    class _ForgedInput(ImplantParallelismInput):
        def __post_init__(self) -> None:
            pass

    sub_inp = _ForgedInput("S-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, None)
    with pytest.raises(MultiImplantError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(
            [sub_inp, rep.implants[1]],
            max_straight_half_angle_deg=8.0,
            max_angled_half_angle_deg=17.0,
            min_inter_implant_edge_mm=3.0,
        )

    # 4. Extra attr / shadowed validate on report, pair, or input via object.__setattr__ -> rejected
    rep_shadow = evaluate_multi_implant_parallelism_and_crestal_spacing(
        list(rep.implants),
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(rep_shadow, "validate", lambda: None)
    with pytest.raises(ValueError):
        multi_implant_parallelism_summary(rep_shadow)

    rep_extra_pair = evaluate_multi_implant_parallelism_and_crestal_spacing(
        list(rep.implants),
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(rep_extra_pair.pairs[0], "injected", True)
    with pytest.raises(ValueError):
        multi_implant_parallelism_summary(rep_extra_pair)

    rep_extra_inp = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("S-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("S-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(rep_extra_inp.implants[0], "injected", 123)
    with pytest.raises(ValueError):
        multi_implant_parallelism_summary(rep_extra_inp)


def test_26_real_plan_summary_rejects_every_forged_field_mutation() -> None:
    def _make_failing() -> MultiImplantParallelismReport:
        return evaluate_multi_implant_parallelism_and_crestal_spacing(
            [
                ImplantParallelismInput("F-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
                ImplantParallelismInput("F-2", (2.0, 0.0, 0.0), _cone_axis(np.array([0, 0, 1]), 22.0, 0.0), 4.0),
            ],
            max_straight_half_angle_deg=8.0,
            max_angled_half_angle_deg=10.0,
            min_inter_implant_edge_mm=3.0,
        )

    mutations: List[Tuple[str, Any]] = [
        ("status", PARALLELISM_STATUS_PASS_STRAIGHT),
        ("angle_status", PARALLELISM_STATUS_PASS_STRAIGHT),
        ("spacing_status", PAIR_SPACING_STATUS_PASS),
        ("has_collision", False),
        ("max_half_angle_deg", 0.0),
        ("max_half_angle_deg", float("nan")),
        ("max_half_angle_deg", True),
        ("min_platform_edge_clearance_mm", 9.9),
        ("max_pairwise_divergence_deg", 0.0),
        ("max_vertical_step_mm_measured", 99.0),
        ("common_draw_axis_lps", (0.0, 0.0, 1.0)),
        ("per_implant_divergence_deg", (0.0, 0.0)),
        ("support_indices", (0,)),
        ("failure_reasons", ()),
        ("label", "FINAL"),
        ("review_status", "approved"),
        ("requires_doctor_confirmation", False),
        ("has_collision", 1),
    ]
    for field_name, bad_val in mutations:
        r = _make_failing()
        object.__setattr__(r, field_name, bad_val)
        with pytest.raises(ValueError):
            multi_implant_parallelism_summary(r)

    # Full forged rewrite attempting to turn colliding/failing report into a self-consistent PASS
    r_full = _make_failing()
    fake_pair = ImplantPairParallelismItem("F-1", "F-2", 0.0, 10.0, 6.0, 0.0, False, PAIR_SPACING_STATUS_PASS, True, True)
    object.__setattr__(r_full, "pairs", (fake_pair,))
    object.__setattr__(r_full, "common_draw_axis_lps", (0.0, 0.0, 1.0))
    object.__setattr__(r_full, "per_implant_divergence_deg", (0.0, 0.0))
    object.__setattr__(r_full, "max_half_angle_deg", 0.0)
    object.__setattr__(r_full, "max_pairwise_divergence_deg", 0.0)
    object.__setattr__(r_full, "min_platform_edge_clearance_mm", 6.0)
    object.__setattr__(r_full, "max_vertical_step_mm_measured", 0.0)
    object.__setattr__(r_full, "support_indices", (0,))
    object.__setattr__(r_full, "status", PARALLELISM_STATUS_PASS_STRAIGHT)
    object.__setattr__(r_full, "angle_status", PARALLELISM_STATUS_PASS_STRAIGHT)
    object.__setattr__(r_full, "spacing_status", PAIR_SPACING_STATUS_PASS)
    object.__setattr__(r_full, "has_collision", False)
    object.__setattr__(r_full, "failure_reasons", ())
    # Even though self-consistent on top-level fields, independent recomputation from r_full.implants catches it!
    with pytest.raises(ValueError):
        multi_implant_parallelism_summary(r_full)

    # Child pair field tampering (e.g. NaN or flipped collision) & tampered site_fdi / non-unit axis
    r_pair = _make_failing()
    object.__setattr__(r_pair.pairs[0], "platform_edge_clearance_mm", float("nan"))
    with pytest.raises(ValueError):
        multi_implant_parallelism_summary(r_pair)

    r_fdi = _make_failing()
    object.__setattr__(r_fdi.implants[0], "site_fdi", 99)
    with pytest.raises(ValueError):
        multi_implant_parallelism_summary(r_fdi)

    r_nonunit = _make_failing()
    object.__setattr__(r_nonunit.implants[0], "axis_lps", (0.0, 0.0, 2.0))
    with pytest.raises(ValueError):
        multi_implant_parallelism_summary(r_nonunit)


def test_27_evil_str_subclasses_rejected_everywhere() -> None:
    evil_values: List[Any] = [
        _BenignSubStr("IMP-45"),
        _EvilStr("IMP-45", "PatientName: Nguyen Van A"),
        _EvilStr("PatientName: Nguyen Van A", "IMP-45"),
        _NestedEvilStr("IMP-45", "MID", "0912345678"),
        _RaisingEvilStr("IMP-45"),
        _FlipFlopEvilStr("IMP-45", "benhnhan@clinic.vn"),
    ]
    for ev in evil_values:
        with pytest.raises(MultiImplantError):
            ImplantParallelismInput(ev, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)

        # Also test EvilStr injected via object.__setattr__ into an already constructed report
        rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
            [
                ImplantParallelismInput("E-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
                ImplantParallelismInput("E-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ],
            max_straight_half_angle_deg=8.0,
            max_angled_half_angle_deg=17.0,
            min_inter_implant_edge_mm=3.0,
        )
        object.__setattr__(rep.implants[0], "implant_id", ev)
        with pytest.raises(ValueError):
            multi_implant_parallelism_summary(rep)

    # EvilStr in status / review_status / label rejected
    rep_st = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("E-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("E-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(rep_st, "status", _BenignSubStr(PARALLELISM_STATUS_PASS_STRAIGHT))
    with pytest.raises(ValueError):
        multi_implant_parallelism_summary(rep_st)


@pytest.mark.parametrize(
    ("phi_payload", "secret_tokens"),
    [
        ("PatientName: Nguyen Van A", ("Nguyen", "Van A")),
        ("PatientName=Nguyen^Van^A", ("Nguyen", "Van")),
        ("PatientID: PT-12345", ("PT-12345",)),
        ("Bệnh nhân: Trần Văn B", ("Trần", "Văn B")),
        ("Be\u0323\u0302nh nha\u0302n: Tra\u0302\u0300n Va\u0306n B", ("Tra",)),
        ("Họ tên: Lê Thị C", ("Lê", "Thị C")),
        ("MRN: 88991", ("88991",)),
        ("BN: 77441", ("77441",)),
        ("Pat\u200bientName: SecretX", ("SecretX",)),
        ("\uff30\uff41\uff54\uff49\uff45\uff4e\uff54\uff29\uff24\uff1aZX99", ("ZX99",)),
        ("benhnhan@clinic.vn", ("benhnhan", "clinic.vn")),
        ("0912345678", ("0912345678",)),
        ("+84 912 345 678", ("912", "678")),
        ("079090123456", ("079090123456",)),
        ("/".join(["", "Users", "NguyenVanA", "cbct.dcm"]), ("NguyenVanA", "cbct.dcm")),
        ("/".join(["", "Volumes", "ClinicUSB", "NguyenVanA.dcm"]), ("ClinicUSB", "NguyenVanA")),
        ("/".join(["", "var", "patients", "NguyenVanA", "scan.dcm"]), ("NguyenVanA", "scan.dcm")),
        ("~" + "/Desktop/NguyenVanA/cbct.dcm", ("NguyenVanA", "Desktop")),
        ("C:" + chr(92) + "Patients" + chr(92) + "NguyenVanA" + chr(92) + "cbct.dcm", ("NguyenVanA", "Patients")),
        ("D:" + chr(92) + "Desktop" + chr(92) + "NguyenVanA.nrrd", ("NguyenVanA", "Desktop")),
        ("C:patient_secret.dcm", ("patient_secret",)),
        (chr(92) * 2 + "clinic-nas" + chr(92) + "patients" + chr(92) + "NguyenVanA.dcm", ("clinic-nas", "NguyenVanA")),
        ("file:" + "///tmp/NguyenVanA/cbct.dcm", ("NguyenVanA", "cbct.dcm")),
        ("IMP/46-secret", ("46-secret",)),
        ("IMP" + chr(92) + "46-secret", ("46-secret",)),
        ("IMP-850 HU", ("850",)),
        ("IMP-Misch-D2", ("Misch",)),
        ("IMP\nSECRET", ("SECRET",)),
    ],
)
def test_28_phi_markers_and_paths_rejected_with_zero_phi_echo(
    phi_payload: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    # 1. Rejected at ImplantParallelismInput construction with 0 PHI echo
    with pytest.raises(MultiImplantError) as exc_inp:
        ImplantParallelismInput(phi_payload, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
    msg_inp = str(exc_inp.value)
    assert phi_payload not in msg_inp
    for tok in secret_tokens:
        assert tok not in msg_inp

    # 2. Rejected at real_plan.multi_implant_parallelism_summary via object.__setattr__ injection with 0 PHI echo
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("CLEAN-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("CLEAN-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(rep.implants[0], "implant_id", phi_payload)
    with pytest.raises(ValueError) as exc_sum:
        multi_implant_parallelism_summary(rep)
    msg_sum = str(exc_sum.value)
    assert phi_payload not in msg_sum
    for tok in secret_tokens:
        assert tok not in msg_sum


def test_29_review_graph_100_percent_immutable_across_all_calls() -> None:
    gate = WorkflowGate(pathway="mandible")
    before = _graph_snapshot(gate)
    assert gate.can_export_report() is False

    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("RG-45", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, site_fdi=45),
            ImplantParallelismInput("RG-47", (10.0, 0.0, 0.0), _cone_axis(np.array([0, 0, -1]), 6.0, 0.0), 4.0, site_fdi=47),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    pen = score_axis_parallelism_penalty(
        rep.implants[1].axis_lps,
        [rep.implants[0].axis_lps],
        max_allowed_divergence_deg=5.0,
        weight=1.0,
    )
    summ = multi_implant_parallelism_summary(rep)

    assert pen == pytest.approx(1.0, abs=1e-11)
    assert summ["review_status"] == "draft_ai"
    assert summ["requires_doctor_confirmation"] is True
    assert gate.can_export_report() is False
    assert _graph_snapshot(gate) == before


def test_30_stress_boundary_n_implants_cap_and_performance() -> None:
    axis_ref = np.array([0.0, 0.0, 1.0])
    implants_32 = [
        ImplantParallelismInput(
            f"ST-{k:02d}",
            (10.0 * (k % 8), 10.0 * (k // 8), 0.0),
            _cone_axis(axis_ref, 3.0 + (k % 5) * 2.0, (k * 37.0) % 360.0),
            4.0,
        )
        for k in range(32)
    ]
    t0 = time.perf_counter()
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        implants_32,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=15.0,
        min_inter_implant_edge_mm=3.0,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert len(rep.pairs) == 32 * 31 // 2
    assert rep.max_half_angle_deg == pytest.approx(11.0, abs=0.25)
    assert rep.status == PARALLELISM_STATUS_PASS_ANGLED_TIBASE

    # Exceeding _MAX_PARALLELISM_IMPLANTS (64) -> fails closed
    implants_65 = [
        ImplantParallelismInput(f"CAP-{k}", (10.0 * k, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
        for k in range(65)
    ]
    with pytest.raises(MultiImplantError):
        evaluate_multi_implant_parallelism_and_crestal_spacing(
            implants_65,
            max_straight_half_angle_deg=8.0,
            max_angled_half_angle_deg=15.0,
            min_inter_implant_edge_mm=3.0,
        )


# =============================================================================
# 7. Real-Case Smoke on Anonymized BlueSky Demo Bundles (real_lower / real_upper)
# =============================================================================


@pytest.mark.parametrize(
    ("case_key", "fdis", "axis_z", "pathway"),
    [
        ("real_lower", (45, 46, 47), -1.0, "mandible"),
        ("real_upper", (14, 15, 16), 1.0, "maxilla"),
    ],
)
def test_31_real_lower_and_real_upper_bundles_parallelism_and_summary_smoke(
    case_key: str,
    fdis: Tuple[int, int, int],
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

    base_axis = np.array([0.0, 0.0, axis_z], dtype=np.float64)
    # Place 3 multi-implant sites along the real CBCT LPS FOV center (8 mm mesiodistal pitch, 4.0 mm platform)
    # Equilateral 10 deg cone => PASS_ANGLED_TIBASE for straight=8 deg, angled=17 deg; edge=4.0 mm >= 3.0 mm
    inputs = [
        ImplantParallelismInput(
            implant_id=f"{case_key.upper()}-R{fdis[k]}",
            platform_lps=(
                float(center_lps[0] + (k - 1) * 8.0),
                float(center_lps[1]),
                float(center_lps[2] + 0.5 * k),
            ),
            axis_lps=_cone_axis(base_axis, 10.0, 120.0 * k),
            platform_diameter_mm=4.0,
            site_fdi=fdis[k],
        )
        for k in range(3)
    ]

    gate = WorkflowGate(pathway=pathway)
    before = _graph_snapshot(gate)

    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        inputs,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
        max_vertical_step_mm=2.0,
    )
    assert rep.status == PARALLELISM_STATUS_PASS_ANGLED_TIBASE
    assert rep.max_half_angle_deg == pytest.approx(10.0, abs=1e-10)
    assert rep.min_platform_edge_clearance_mm == pytest.approx(math.hypot(8.0, 0.5) - 4.0, abs=1e-10)
    assert rep.max_vertical_step_mm_measured == pytest.approx(1.0, abs=1e-10)
    assert rep.support_indices == (0, 1, 2)

    pen = score_axis_parallelism_penalty(
        inputs[0].axis_lps,
        [inputs[1].axis_lps, inputs[2].axis_lps],
        max_allowed_divergence_deg=15.0,
        weight=1.0,
    )
    assert math.isfinite(pen) and pen > 0.0

    summ = multi_implant_parallelism_summary(rep)
    assert summ["status"] == PARALLELISM_STATUS_PASS_ANGLED_TIBASE
    assert summ["label"] == "ESTIMATED"
    assert summ["review_status"] == "draft_ai"
    assert summ["requires_doctor_confirmation"] is True
    assert summ["phi_free"] is True
    _assert_all_plain_strings(summ)
    json.dumps(summ, allow_nan=False, ensure_ascii=False)

    # SE(3) 1000 mm invariance on real-case coordinates
    rot, trans, _ = _rigid_transform_1000mm(9331 if case_key == "real_lower" else 9332)
    rep_se3 = evaluate_multi_implant_parallelism_and_crestal_spacing(
        _transform_inputs(inputs, rot, trans),
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
        max_vertical_step_mm=2.0,
    )
    assert rep_se3.max_half_angle_deg == pytest.approx(rep.max_half_angle_deg, abs=1e-10)
    assert rep_se3.min_platform_edge_clearance_mm == pytest.approx(rep.min_platform_edge_clearance_mm, abs=1e-10)
    assert rep_se3.max_vertical_step_mm_measured == pytest.approx(rep.max_vertical_step_mm_measured, abs=1e-10)
    assert rep_se3.status == rep.status
    assert _graph_snapshot(gate) == before


# =============================================================================
# 8. R2 Audit Closure Regression Tests (AUDIT-V293: P1-1, P1-2, P2-1, P2-2, P3-1, P3-2)
# =============================================================================


def _cone_axis_rad(ref: np.ndarray, theta_rad: float, az_deg: float) -> np.ndarray:
    r = np.asarray(ref, dtype=np.float64)
    r = r / np.linalg.norm(r)
    trial = np.array([1.0, 0.0, 0.0]) if abs(r[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = trial - float(np.dot(trial, r)) * r
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(r, e1)
    az = math.radians(az_deg)
    u = math.cos(theta_rad) * r + math.sin(theta_rad) * (math.cos(az) * e1 + math.sin(az) * e2)
    return u / np.linalg.norm(u)


@pytest.mark.parametrize(
    ("phi_payload", "secret_tokens"),
    [
        ("IMP-PatientName:NguyenVanA", ("NguyenVanA",)),
        ("IMP_PatientID:PT-12345", ("PT-12345",)),
        ("IMP_PatientID=PT-12345", ("PT-12345",)),
        ("R46-MRN:88991", ("88991",)),
        ("R46-BN:NguyenVanA", ("NguyenVanA",)),
        ("IMP.PatientName=NguyenVanA", ("NguyenVanA",)),
        ("IMP:PatientName:NguyenVanA", ("NguyenVanA",)),
        ("R46-dob:1990", ("1990",)),
        ("R46-ssn:1234", ("1234",)),
        ("R46-phone:91234", ("91234",)),
        ("R46-address:LeLoi", ("LeLoi",)),
        ("IMP-CCCD:079090", ("079090",)),
        ("IMP-SDT:0912", ("0912",)),
        ("IMP\u2013Pat\u200bientName\uff1aSecretX", ("SecretX",)),
        ("IMP_Họ tên:LeThiC", ("LeThiC",)),
    ],
)
def test_32_p1_1_delimited_phi_patient_markers_rejected_zero_echo_and_clean_ids_pass(
    phi_payload: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    with pytest.raises(MultiImplantError) as exc_inp:
        ImplantParallelismInput(phi_payload, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
    msg_inp = str(exc_inp.value)
    assert phi_payload not in msg_inp
    for tok in secret_tokens:
        assert tok not in msg_inp

    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("CLEAN-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("CLEAN-2", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(rep.implants[0], "implant_id", phi_payload)
    with pytest.raises(ValueError) as exc_sum:
        multi_implant_parallelism_summary(rep)
    msg_sum = str(exc_sum.value)
    assert phi_payload not in msg_sum
    for tok in secret_tokens:
        assert tok not in msg_sum

    # Clean technical IDs continue to pass end-to-end.
    clean_rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("IMP-46", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("R46", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("IMP:46", (20.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("REAL_LOWER-R45", (30.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    summ = multi_implant_parallelism_summary(clean_rep)
    assert summ["implant_ids"] == ["IMP-46", "R46", "IMP:46", "REAL_LOWER-R45"]
    assert summ["phi_free"] is True


def test_33_p1_2_stereographic_circumcenter_small_angles_and_float32_parallel_zero_crashes() -> None:
    rng = np.random.default_rng(20261216)

    # Exact AUDIT-V293 reproducer at theta=3e-9 rad
    ref_repro = np.array([0.3, -0.5, 0.8124038404635961], dtype=np.float64)
    ref_repro /= np.linalg.norm(ref_repro)
    rep_repro = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput(f"RP-{i}", (10.0 * i, 0.0, 0.0), _cone_axis_rad(ref_repro, 3e-9, 120.0 * i), 4.0)
            for i in range(3)
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    assert math.radians(rep_repro.max_half_angle_deg) == pytest.approx(3e-9, abs=1e-13)
    multi_implant_parallelism_summary(rep_repro)

    # 30/30 at theta=3e-9 rad & 30/30 at theta=1e-8 rad
    for theta_rad in (3e-9, 1e-8):
        for _ in range(30):
            ref = rng.normal(size=3)
            ref /= np.linalg.norm(ref)
            az0 = float(rng.uniform(0.0, 360.0))
            imps = [
                ImplantParallelismInput(
                    f"SA-{i}", (10.0 * i, 0.0, 0.0), _cone_axis_rad(ref, theta_rad, az0 + 120.0 * i), 4.0
                )
                for i in range(3)
            ]
            rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
                imps,
                max_straight_half_angle_deg=8.0,
                max_angled_half_angle_deg=17.0,
                min_inter_implant_edge_mm=3.0,
            )
            assert math.radians(rep.max_half_angle_deg) == pytest.approx(theta_rad, abs=1e-13)
            summ = multi_implant_parallelism_summary(rep)
            assert summ["status"] == PARALLELISM_STATUS_PASS_STRAIGHT

    # 120/120 untampered summary round-trips across 3e-8..1e-6 rad
    for _ in range(120):
        th = 10.0 ** float(rng.uniform(math.log10(3e-8), math.log10(1e-6)))
        ref = rng.normal(size=3)
        ref /= np.linalg.norm(ref)
        az0 = float(rng.uniform(0.0, 360.0))
        imps = [
            ImplantParallelismInput(f"MD-{i}", (10.0 * i, 0.0, 0.0), _cone_axis_rad(ref, th, az0 + 120.0 * i), 4.0)
            for i in range(3)
        ]
        rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
            imps,
            max_straight_half_angle_deg=8.0,
            max_angled_half_angle_deg=17.0,
            min_inter_implant_edge_mm=3.0,
        )
        assert math.radians(rep.max_half_angle_deg) == pytest.approx(th, abs=1e-12)
        multi_implant_parallelism_summary(rep)

    # 100/100 float32-jittered parallel implants (N=3, N=6)
    for k in range(100):
        n_imp = 3 if k < 50 else 6
        ref = rng.normal(size=3)
        ref /= np.linalg.norm(ref)
        imps = [
            ImplantParallelismInput(
                f"F32-{i}",
                (10.0 * i, 0.0, 0.0),
                np.asarray(ref + rng.normal(scale=1e-7, size=3), dtype=np.float32).astype(np.float64),
                4.0,
            )
            for i in range(n_imp)
        ]
        rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
            imps,
            max_straight_half_angle_deg=8.0,
            max_angled_half_angle_deg=17.0,
            min_inter_implant_edge_mm=3.0,
        )
        multi_implant_parallelism_summary(rep)

    # Asymmetric acute large cones (20..85 deg): exact spherical circumcenter (mean != center)
    ref_lg = np.array([0.2, -0.6, 0.7745966692414834], dtype=np.float64)
    ref_lg /= np.linalg.norm(ref_lg)
    for alpha_deg in (20.0, 50.0, 75.0, 85.0):
        imps_lg = [
            ImplantParallelismInput(
                f"LG-{i}", (10.0 * i, 0.0, 0.0), _cone_axis_rad(ref_lg, math.radians(alpha_deg), az), 4.0
            )
            for i, az in enumerate((0.0, 110.0, 235.0))
        ]
        rep_lg = evaluate_multi_implant_parallelism_and_crestal_spacing(
            imps_lg,
            max_straight_half_angle_deg=8.0,
            max_angled_half_angle_deg=88.0,
            min_inter_implant_edge_mm=3.0,
        )
        assert rep_lg.max_half_angle_deg == pytest.approx(alpha_deg, abs=1e-11)
        np.testing.assert_allclose(rep_lg.common_draw_axis_lps, ref_lg, atol=1e-12, rtol=0.0)
        multi_implant_parallelism_summary(rep_lg)


def test_34_p2_1_unit3_idempotency_and_300_exact_boundary_summary_roundtrips() -> None:
    rng = np.random.default_rng(20261217)
    # Exact example from AUDIT-V293 + 1000 random unit vectors must be bit-for-bit idempotent
    u_ex = _par_unit3_tuple((4.29, -0.37, 0.73), "ex")
    assert _par_unit3_tuple(u_ex, "ex") == u_ex
    assert _par_unit3_tuple(_par_unit3_tuple(u_ex, "ex"), "ex") == u_ex
    for _ in range(1000):
        v = tuple(float(x) for x in rng.normal(size=3))
        u1 = _par_unit3_tuple(v, "v")
        u2 = _par_unit3_tuple(u1, "v")
        assert u1 == u2

    # 300/300 untampered reports at exact threshold boundaries pass multi_implant_parallelism_summary
    for k in range(300):
        n_imp = 2 + (k % 4)
        ref = rng.normal(size=3)
        ref /= np.linalg.norm(ref)
        imps = [
            ImplantParallelismInput(
                f"BND-{i}",
                (float(10.0 * i + rng.uniform(-0.5, 0.5)), float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-1.0, 1.0))),
                _cone_axis_rad(ref, math.radians(float(rng.uniform(0.5, 18.0))), float(rng.uniform(0.0, 360.0))),
                4.0,
            )
            for i in range(n_imp)
        ]
        probe = evaluate_multi_implant_parallelism_and_crestal_spacing(
            imps,
            max_straight_half_angle_deg=25.0,
            max_angled_half_angle_deg=40.0,
            min_inter_implant_edge_mm=0.0,
            max_vertical_step_mm=50.0,
        )
        rep_exact = evaluate_multi_implant_parallelism_and_crestal_spacing(
            imps,
            max_straight_half_angle_deg=probe.max_half_angle_deg,
            max_angled_half_angle_deg=min(89.0, probe.max_half_angle_deg + 5.0),
            min_inter_implant_edge_mm=max(0.0, probe.min_platform_edge_clearance_mm),
            max_vertical_step_mm=probe.max_vertical_step_mm_measured,
        )
        summ = multi_implant_parallelism_summary(rep_exact)
        assert summ["status"] == rep_exact.status
        assert summ["vertical_step_passed"] is rep_exact.vertical_step_passed


def test_35_p2_2_report_validate_rejects_forged_pairs_kkt_and_colliding_pass_straight() -> None:
    colliding_imps = (
        ImplantParallelismInput("C-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ImplantParallelismInput("C-2", (1.0, 0.0, 0.0), _cone_axis(np.array([0.0, 0.0, 1.0]), 60.0, 0.0), 4.0),
    )

    # 1. Forged unrelated pair IDs ("FAKE-A", "FAKE-B") & PASS_STRAIGHT on colliding 60-deg implants
    for bad_pair in (
        ImplantPairParallelismItem("FAKE-A", "FAKE-B", 0.0, 10.0, 6.0, 0.0, False, PAIR_SPACING_STATUS_PASS, True, True),
        ImplantPairParallelismItem("C-1", "C-2", 0.0, 10.0, 6.0, 0.0, False, PAIR_SPACING_STATUS_PASS, True, True),
        ImplantPairParallelismItem("C-2", "C-1", 60.0, 1.0, -3.0, 0.0, True, PAIR_SPACING_STATUS_COLLISION, True, False),
    ):
        with pytest.raises(MultiImplantError):
            MultiImplantParallelismReport(
                implants=colliding_imps,
                implant_ids=("C-1", "C-2"),
                common_draw_axis_lps=(0.0, 0.0, 1.0),
                per_implant_divergence_deg=(0.0, 0.0),
                max_half_angle_deg=0.0,
                max_pairwise_divergence_deg=0.0,
                min_platform_edge_clearance_mm=6.0,
                max_vertical_step_mm_measured=0.0,
                pairs=(bad_pair,),
                support_indices=(0,),
                max_straight_half_angle_deg=8.0,
                max_angled_half_angle_deg=17.0,
                min_inter_implant_edge_mm=3.0,
                max_vertical_step_mm=None,
                status=PARALLELISM_STATUS_PASS_STRAIGHT,
                angle_status=PARALLELISM_STATUS_PASS_STRAIGHT,
                spacing_status=PAIR_SPACING_STATUS_PASS,
                vertical_step_passed=True,
                has_collision=False,
                failure_reasons=(),
            )

    # 2. Mutating a valid FAIL report's failure_reasons or draw axis fails directly in .validate()
    real_fail = evaluate_multi_implant_parallelism_and_crestal_spacing(
        list(colliding_imps),
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(real_fail, "failure_reasons", ("COLLISION[C-1,C-2]",))
    with pytest.raises(MultiImplantError):
        real_fail.validate()

    # 3. Non-minimax draw axis inside a 3-implant triangle fails KKT complementary slackness in validate()
    tri_imps = [
        ImplantParallelismInput(f"T-{k}", (10.0 * k, 0.0, 0.0), _cone_axis(np.array([0, 0, 1]), 20.0, 120.0 * k), 4.0)
        for k in range(3)
    ]
    tri_rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        tri_imps,
        max_straight_half_angle_deg=25.0,
        max_angled_half_angle_deg=40.0,
        min_inter_implant_edge_mm=3.0,
    )
    off_axis = tuple(float(c) for c in _cone_axis(np.array([0, 0, 1]), 5.0, 0.0))
    off_divs = tuple(
        math.degrees(2.0 * math.asin(min(1.0, 0.5 * float(np.linalg.norm(np.array(i.axis_lps) - np.array(off_axis))))))
        for i in tri_rep.implants
    )
    object.__setattr__(tri_rep, "common_draw_axis_lps", off_axis)
    object.__setattr__(tri_rep, "per_implant_divergence_deg", off_divs)
    object.__setattr__(tri_rep, "max_half_angle_deg", max(off_divs))
    with pytest.raises(MultiImplantError):
        tri_rep.validate()


def test_36_p3_1_vns_penalty_accepts_oneshot_generator_elements_and_rejects_bool_generators() -> None:
    pen = score_axis_parallelism_penalty(
        (1.0, 0.0, 0.0),
        [(c for c in (0, 0, 1))],
        max_allowed_divergence_deg=10.0,
        weight=1.0,
    )
    assert pen == pytest.approx(80.0 * 80.0, abs=1e-10)

    # Generator of generators also succeeds cleanly.
    pen_nested_gen = score_axis_parallelism_penalty(
        (1.0, 0.0, 0.0),
        ((c for c in (0, 0, 1)) for _ in range(2)),
        max_allowed_divergence_deg=10.0,
        weight=0.5,
    )
    assert pen_nested_gen == pytest.approx(0.5 * 2.0 * 80.0 * 80.0, abs=1e-10)

    # Nested bool / np.bool_ inside one-shot generators is still strictly rejected.
    with pytest.raises(RefineError):
        score_axis_parallelism_penalty(
            (1.0, 0.0, 0.0),
            [(c for c in (0, True, 1))],
            max_allowed_divergence_deg=10.0,
            weight=1.0,
        )
    with pytest.raises(RefineError):
        score_axis_parallelism_penalty(
            (1.0, 0.0, 0.0),
            [(c for c in (0, np.bool_(False), 1))],
            max_allowed_divergence_deg=10.0,
            weight=1.0,
        )


def test_37_p3_2_accented_colon_not_drive_letter_and_uneven_duplicate_cluster_minimax() -> None:
    # Accented letter + ASCII + ':' must NOT be misclassified as a Windows drive-letter path.
    assert _par_phi_or_path_kind("tên:") is None
    assert _par_phi_or_path_kind("tên:123") is None
    assert _par_phi_or_path_kind("đơn:46") is None
    inp_acc = ImplantParallelismInput("tên:46", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
    assert inp_acc.implant_id == "tên:46"

    # True drive-letter tokens remain rejected.
    assert _par_phi_or_path_kind("C:patient_secret.dcm") is not None
    assert _par_phi_or_path_kind("IMP-C:secret") is not None

    # Uneven duplicate cluster (9 identical + 1 tilted by 5e-12 rad) must solve exact minimax (2.5e-12 rad),
    # NOT return the non-minimax mean axis (4.5e-12 rad).
    u0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    theta_tiny = 5e-12
    u1 = np.array([math.sin(theta_tiny), 0.0, math.cos(theta_tiny)], dtype=np.float64)
    cluster_imps = [ImplantParallelismInput(f"CL-{i}", (10.0 * i, 0.0, 0.0), u0, 4.0) for i in range(9)]
    cluster_imps.append(ImplantParallelismInput("CL-9", (90.0, 0.0, 0.0), u1, 4.0))
    rep_cl = evaluate_multi_implant_parallelism_and_crestal_spacing(
        cluster_imps,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    assert math.radians(rep_cl.max_half_angle_deg) == pytest.approx(0.5 * theta_tiny, abs=1e-15)
    assert len(rep_cl.support_indices) == 2
    summ_cl = multi_implant_parallelism_summary(rep_cl)
    assert summ_cl["status"] == PARALLELISM_STATUS_PASS_STRAIGHT

