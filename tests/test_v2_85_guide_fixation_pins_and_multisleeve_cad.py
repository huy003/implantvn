"""WP V2-85 (BSP-M6): Surgical Guide Fixation/Anchor Pins & Multi-Sleeve Collision CAD tests.

Covers:
1. Exact analytical 3D segment-to-segment clearances & collisions (pin-implant, pin-pin,
   pin-sleeve including coronal lip, pin-canal polyline tube, parallel/antiparallel/skew).
2. Mandatory explicit clinical clearance thresholds (zero hardcoded clinical defaults) &
   fail-closed ``GuideError`` on ``NaN``/``Inf``/``bool``/``np.bool_``/degenerate/duplicate IDs.
3. Exact ``SE(3)`` invariance under random ``SO(3)`` + ``||t|| = 1000 mm`` translation for both
   all pairwise clearances + bone engagement and ``build_fixation_pin_boss_mesh``.
4. Watertight annular cylinder CAD boss mesh (``Euler == 0``, genus 1, positive signed
   tetrahedral volume, 0 boundary/non-manifold edges, 0 zero-area faces, axial alignment,
   STL binary round-trip).
5. Bone engagement measurement along pin axis on isotropic & anisotropic CBCT grids +
   fail-closed ``UNKNOWN`` on FOV exit.
6. Step 7 Slicer logic adapter (``evaluate_guide_fixation_pins`` & PHI-free
   ``fixation_pin_diagnostics``): ``allow_nan=False``, ``ESTIMATED``/``draft_ai``,
   ``requires_doctor_confirmation=True``, ``EvilStr``/``bool``/``np.bool_`` blocking,
   and 100% ``ReviewGraph`` & ``CS-2`` immutability.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_EXT = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(REPO_ROOT), str(SLICER_EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn  # noqa: E402
from ivn.canal import CanalPath  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.geom.grid import LabelMap  # noqa: E402
from ivn.guide import (  # noqa: E402
    FixationPinClearanceItem,
    FixationPinClearanceReport,
    FixationPinSpec,
    GuideError,
    LipSpec,
    SleevePlacement,
    SleeveSpec,
    evaluate_fixation_pin_clearances,
    mesh_volume_mm3,
    place_sleeve,
)
from ivn.guide_body import GuideBodyError, build_fixation_pin_boss_mesh  # noqa: E402
from ivn.guide_pipeline import GuidePipelineError, SleeveInput  # noqa: E402
from ivn.mesh_io import load_mesh, write_stl_binary  # noqa: E402
from ivn.mesh_offset import validate_closed_mesh  # noqa: E402
from ivn.mesh_ops import mesh_topology_report  # noqa: E402
from ivn.mesh_qc import check_mesh  # noqa: E402

import ImplantVNLib  # noqa: E402
from ImplantVNLib.logic.guide_export_step import (  # noqa: E402
    GuideExportStep,
    evaluate_guide_fixation_pins,
    fixation_pin_diagnostics,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError  # noqa: E402


# ---------------------------------------------------------------------------
# Adversarial str subclasses & geometry helpers
# ---------------------------------------------------------------------------


class EvilStr(str):
    """str subclass whose C buffer looks benign while ``__str__`` returns an adversarial payload."""

    def __new__(cls, base: str, rendered: str) -> "EvilStr":
        obj = super().__new__(cls, base)
        obj._rendered = rendered
        return obj

    def __str__(self) -> str:
        return self._rendered


class NestedEvilStr(str):
    def __new__(cls, base: str, inner_base: str, inner_rendered: str) -> "NestedEvilStr":
        obj = super().__new__(cls, base)
        obj._inner = EvilStr(inner_base, inner_rendered)
        return obj

    def __str__(self) -> str:
        return self._inner


class RaisingEvilStr(str):
    def __str__(self) -> str:
        raise RuntimeError("boom-evil-str")


class FlipFlopEvilStr(str):
    def __new__(cls, base: str, payload: str, *, clean_calls: int = 1) -> "FlipFlopEvilStr":
        obj = super().__new__(cls, base)
        obj._payload = payload
        obj._clean_calls = clean_calls
        obj._count = 0
        return obj

    def __str__(self) -> str:
        self._count += 1
        return str.__str__(self) if self._count <= self._clean_calls else self._payload


def _random_se3(seed: int, trans_norm_mm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q * d
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] = -rot[:, 0]
    t_dir = rng.normal(size=3)
    t_dir /= float(np.linalg.norm(t_dir))
    return rot, t_dir * float(trans_norm_mm)


def _xform_pt(rot: np.ndarray, trans: np.ndarray, pt: Any) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _xform_vec(rot: np.ndarray, vec: Any) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _xform_affine(rot: np.ndarray, trans: np.ndarray, affine: np.ndarray) -> np.ndarray:
    t4 = np.eye(4, dtype=np.float64)
    t4[:3, :3] = rot
    t4[:3, 3] = trans
    return t4 @ affine


def _plan(
    plat: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    diameter_mm: float = 4.0,
    length_mm: float = 10.0,
) -> ImplantPlan:
    return ImplantPlan("standard", diameter_mm, length_mm, plat, axis, "none")


def _pin(
    pin_id: str = "PIN-1",
    entry: Tuple[float, float, float] = (10.0, 0.0, 0.0),
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    diameter_mm: float = 2.0,
    length_mm: float = 10.0,
    sleeve_offset_mm: float = 0.0,
    u_axis_lps: Any = None,
    catalog_ref: Any = None,
) -> FixationPinSpec:
    return FixationPinSpec(
        pin_id=pin_id,
        entry_lps=entry,
        axis_lps=axis,
        diameter_mm=diameter_mm,
        length_mm=length_mm,
        sleeve_offset_mm=sleeve_offset_mm,
        u_axis_lps=u_axis_lps,
        catalog_ref=catalog_ref,
    )


def _std_thresholds(
    imp: float = 1.5,
    pin: float = 2.0,
    canal: float = 2.0,
    sleeve: float = 1.0,
) -> dict:
    return {
        "min_pin_to_implant_mm": imp,
        "min_pin_to_pin_mm": pin,
        "min_pin_to_canal_mm": canal,
        "min_pin_to_sleeve_mm": sleeve,
    }


def _snapshot_review_graph(graph: Any) -> dict:
    return {
        "artifacts": {
            aid: (art.kind, art.version, art.state, tuple(art.depends_on))
            for aid, art in graph.a.items()
        },
        "log": copy.deepcopy(graph.log),
    }


# ===========================================================================
# 1. Worktree import hygiene & FixationPinSpec validation
# ===========================================================================


def test_01_worktree_imports_point_inside_v2_85() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(REPO_ROOT)


def test_02_fixation_pin_spec_valid_normalization_and_from_endpoints() -> None:
    p = _pin(
        pin_id="PIN-A",
        entry=(1.0, 2.0, 3.0),
        axis=(0.0, 3.0, 4.0),
        diameter_mm=2.0,
        length_mm=10.0,
        sleeve_offset_mm=1.5,
        u_axis_lps=(2.0, 3.0, 4.0),
        catalog_ref="PIN-CAT-20",
    )
    assert p.axis_lps == pytest.approx((0.0, 0.6, 0.8), abs=1e-12)
    assert p.radius_mm == pytest.approx(1.0)
    assert p.tip_lps == pytest.approx((1.0, 8.0, 11.0), abs=1e-12)
    assert p.u_axis_lps is not None
    assert np.dot(p.axis_lps, p.u_axis_lps) == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.norm(p.u_axis_lps) == pytest.approx(1.0, abs=1e-12)

    p2 = FixationPinSpec.from_endpoints(
        "PIN-B", (1.0, 2.0, 3.0), (1.0, 8.0, 11.0), diameter_mm=2.0, sleeve_offset_mm=1.5
    )
    assert p2.axis_lps == pytest.approx((0.0, 0.6, 0.8), abs=1e-12)
    assert p2.length_mm == pytest.approx(10.0, abs=1e-12)
    assert p2.tip_lps == pytest.approx((1.0, 8.0, 11.0), abs=1e-12)

    with pytest.raises(dataclasses.FrozenInstanceError):
        p.diameter_mm = 3.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_val",
    [0.0, -1.5, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), np.bool_(False), "2.0", None],
)
def test_03_fixation_pin_spec_rejects_bad_diameter_and_length(bad_val: Any) -> None:
    with pytest.raises(GuideError):
        _pin(diameter_mm=bad_val)
    with pytest.raises(GuideError):
        _pin(length_mm=bad_val)


@pytest.mark.parametrize(
    "bad_off",
    [-0.01, -5.0, float("nan"), float("inf"), True, np.bool_(False), "0.0"],
)
def test_04_fixation_pin_spec_rejects_bad_sleeve_offset(bad_off: Any) -> None:
    with pytest.raises(GuideError):
        _pin(sleeve_offset_mm=bad_off)


def test_05_fixation_pin_spec_rejects_zero_collinear_bool_and_nonfinite_vectors() -> None:
    for bad_axis in (
        (0.0, 0.0, 0.0),
        (1e-12, 0.0, 0.0),
        (float("nan"), 0.0, 1.0),
        (float("inf"), 0.0, 0.0),
        (True, 0.0, 1.0),
        [np.bool_(True), 0.0, 1.0],
        np.array([True, False, False]),
        (1.0, 0.0),
    ):
        with pytest.raises(GuideError):
            _pin(axis=bad_axis)  # type: ignore[arg-type]

    for bad_entry in (
        (float("nan"), 0.0, 0.0),
        (0.0, float("-inf"), 0.0),
        [True, 1.0, 2.0],
        [np.bool_(False), 1.0, 2.0],
        np.array([True, True, False]),
    ):
        with pytest.raises(GuideError):
            _pin(entry=bad_entry)  # type: ignore[arg-type]

    # Collinear u_axis_lps (parallel and antiparallel) and zero u_axis_lps
    for bad_u in ((0.0, 0.0, 1.0), (0.0, 0.0, -5.0), (0.0, 0.0, 0.0), [True, 0.0, 0.0]):
        with pytest.raises(GuideError):
            _pin(axis=(0.0, 0.0, 1.0), u_axis_lps=bad_u)

    # Identical endpoints in from_endpoints
    with pytest.raises(GuideError):
        FixationPinSpec.from_endpoints("PIN-DEG", (5.0, 5.0, 5.0), (5.0, 5.0, 5.0), diameter_mm=2.0)


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "   ",
        " PIN-1",
        "PIN-1 ",
        "PIN\n1",
        "PIN\x001",
        EvilStr("PIN-1", "Nguyen Van A"),
        NestedEvilStr("PIN-1", "PIN-1", "0912345678"),
        RaisingEvilStr("PIN-1"),
        FlipFlopEvilStr("PIN-1", "approved"),
        123,
        True,
        None,
    ],
)
def test_06_fixation_pin_spec_rejects_evil_and_invalid_strings(bad_id: Any) -> None:
    with pytest.raises(GuideError):
        _pin(pin_id=bad_id)
    if bad_id is not None:
        with pytest.raises(GuideError):
            _pin(catalog_ref=bad_id)


# ===========================================================================
# 2. Exact analytical 3D distances & collisions (implant, pin, sleeve, canal)
# ===========================================================================


def test_07_pin_to_implant_parallel_subtracts_both_radii_exact() -> None:
    """Beats BSP 0x140b2e640 near-parallel bug: parallel overlapping cylinders subtract BOTH radii."""
    imp = _plan(plat=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), diameter_mm=4.0, length_mm=10.0)  # r=2.0
    # Centerlines 5.0 mm apart -> surface clearance = 5.0 - 2.0 - 1.0 = 2.0 mm (NOT 5.0 mm!)
    pin = _pin("PIN-PAR", entry=(5.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    rep = evaluate_fixation_pin_clearances([pin], implants=[imp], **_std_thresholds(imp=1.5))
    assert rep.passed is True
    assert rep.overall_status == "PASS"
    assert len(rep.items) == 1
    it = rep.items[0]
    assert it.centerline_distance_mm == pytest.approx(5.0, abs=1e-12)
    assert it.clearance_mm == pytest.approx(2.0, abs=1e-12)
    assert it.margin_mm == pytest.approx(0.5, abs=1e-12)
    assert it.status == "PASS"
    assert rep.min_implant_clearance_mm == pytest.approx(2.0, abs=1e-12)


def test_08_pin_to_implant_skew_pythagorean_collision_and_below_threshold() -> None:
    imp = _plan(plat=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), diameter_mm=4.0, length_mm=10.0)  # r=2.0
    # Skew pin along Y at x=3, z=5 (crosses x=0..3, z=5): centerline dist = 3.0? Wait: x=3, y in [-5,5], z=5 -> dist=3.0!
    # Put pin at x=3, y in [-5,5], z=14 -> closest point to (0,0,10) is (3,0,14), dist = sqrt(3^2 + 4^2) = 5.0 mm!
    pin_clear = _pin("PIN-SKEW", entry=(3.0, -5.0, 14.0), axis=(0.0, 1.0, 0.0), diameter_mm=2.0, length_mm=10.0)
    # Below threshold: clearance = 5.0 - 2.0 - 1.0 = 2.0 mm, threshold = 2.5 mm -> BELOW_THRESHOLD
    rep_low = evaluate_fixation_pin_clearances([pin_clear], implants=[imp], **_std_thresholds(imp=2.5))
    assert rep_low.passed is False
    assert rep_low.has_collision is False
    assert rep_low.overall_status == "FAIL"
    assert rep_low.items[0].centerline_distance_mm == pytest.approx(5.0, abs=1e-12)
    assert rep_low.items[0].clearance_mm == pytest.approx(2.0, abs=1e-12)
    assert rep_low.items[0].status == "BELOW_THRESHOLD"

    # Collision: skew pin passing at x=2.5, z=5.0 -> centerline dist = 2.5, clearance = 2.5 - 2.0 - 1.0 = -0.5 mm
    pin_hit = _pin("PIN-HIT", entry=(2.5, -5.0, 5.0), axis=(0.0, 1.0, 0.0), diameter_mm=2.0, length_mm=10.0)
    rep_hit = evaluate_fixation_pin_clearances([pin_hit], implants=[imp], **_std_thresholds(imp=1.5))
    assert rep_hit.passed is False
    assert rep_hit.has_collision is True
    assert rep_hit.overall_status == "COLLISION"
    assert rep_hit.items[0].clearance_mm == pytest.approx(-0.5, abs=1e-12)
    assert rep_hit.items[0].status == "COLLISION"


def test_09_pin_to_pin_multi_anchor_exact_pairs_no_duplicates() -> None:
    p1 = _pin("P1", entry=(0.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), diameter_mm=2.0, length_mm=10.0)
    p2 = _pin("P2", entry=(0.0, 5.0, 0.0), axis=(1.0, 0.0, 0.0), diameter_mm=2.0, length_mm=10.0)  # d=5, clr=3
    p3 = _pin("P3", entry=(5.0, 1.0, -5.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)  # intersects P1? d=1 -> clr=-1!
    rep = evaluate_fixation_pin_clearances([p1, p2, p3], **_std_thresholds(pin=2.0))
    pin_items = rep.items_by_kind("pin")
    assert len(pin_items) == 3  # (P1,P2), (P1,P3), (P2,P3)
    by_pair = {(it.pin_id, it.target_id): it for it in pin_items}
    assert by_pair[("P1", "P2")].clearance_mm == pytest.approx(3.0, abs=1e-12)
    assert by_pair[("P1", "P2")].status == "PASS"
    assert by_pair[("P1", "P3")].clearance_mm == pytest.approx(-1.0, abs=1e-12)
    assert by_pair[("P1", "P3")].status == "COLLISION"
    # P2 at y=5, P3 at y=1, x=5, z in [-5,5] -> dist=4.0, clr=2.0 -> PASS at threshold=2.0
    assert by_pair[("P2", "P3")].clearance_mm == pytest.approx(2.0, abs=1e-12)
    assert by_pair[("P2", "P3")].status == "PASS"
    assert rep.min_pin_clearance_mm == pytest.approx(-1.0, abs=1e-12)
    assert rep.has_collision is True
    assert rep.overall_status == "COLLISION"
    assert len(rep.items_for_pin("P2")) == 2


def test_10_pin_to_multisleeve_body_and_wider_coronal_lip_collision() -> None:
    imp1 = _plan(plat=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), diameter_mm=4.0, length_mm=10.0)
    imp2 = _plan(plat=(20.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), diameter_mm=4.0, length_mm=10.0)
    # Sleeve 1: body z in [-7, -3] (outer R=3.5), lip z in [-9, -7] (lip R=5.0)
    sl1 = place_sleeve(imp1, SleeveSpec(5.0, 7.0, 4.0, 3.0, LipSpec(10.0, 2.0)))
    # Sleeve 2: body z in [-7, -3] (outer R=3.5), no lip
    sl2 = place_sleeve(imp2, SleeveSpec(5.0, 7.0, 4.0, 3.0))

    # Pin at x=5.5, y in [-5,5], z=-8.0 (r=1.0): clears body (R=3.5 -> dist>2.0) but hits lip (R=5.0 -> 5.5-1.0-5.0 = -0.5)!
    pin = _pin("PIN-LIP", entry=(5.5, -5.0, -8.0), axis=(0.0, 1.0, 0.0), diameter_mm=2.0, length_mm=10.0)
    rep = evaluate_fixation_pin_clearances([pin], sleeves=[sl1, sl2], **_std_thresholds(sleeve=1.0))
    sl_items = rep.items_by_kind("sleeve")
    assert len(sl_items) == 2
    assert sl_items[0].clearance_mm == pytest.approx(-0.5, abs=1e-12)
    assert sl_items[0].status == "COLLISION"
    # Distance to sl2: x=20, z in [-7,-3], pin at x=5.5, z=-8 -> dx=14.5, dz=1.0 -> center=sqrt(14.5^2+1), clr = center - 1.0 - 3.5
    want_sl2 = math.hypot(14.5, 1.0) - 1.0 - 3.5
    assert sl_items[1].clearance_mm == pytest.approx(want_sl2, abs=1e-12)
    assert sl_items[1].status == "PASS"
    assert rep.min_sleeve_clearance_mm == pytest.approx(-0.5, abs=1e-12)
    assert rep.has_collision is True


def test_11_pin_to_canal_polyline_tube_all_input_forms() -> None:
    pts = np.array([[0.0, 0.0, 20.0], [10.0, 0.0, 20.0], [10.0, 10.0, 20.0]], dtype=np.float64)
    pin = _pin("PIN-CANAL", entry=(5.0, 0.0, 5.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    # Tip at (5,0,15); nearest canal point is (5,0,20) -> center_dist=5.0, r_pin=1.0, r_canal=1.5 -> clearance = 2.5 mm
    straight_canal = np.array([[0.0, 0.0, 24.0], [10.0, 0.0, 24.0]], dtype=np.float64)
    canals = [
        {"points": pts, "radius_mm": 1.5, "canal_id": "IAN-L"},
        {"points_lps": pts + np.array([0.0, 0.0, 1.0]), "radius_mm": 1.5, "id": "IAN-L2"},
        (pts + np.array([0.0, 0.0, 2.0]), 1.5),
        SimpleNamespace(points=pts + np.array([0.0, 0.0, 3.0]), radius_mm=1.5, canal_id="IAN-NS"),
        CanalPath(straight_canal, radii_mm=1.5),
    ]
    rep = evaluate_fixation_pin_clearances([pin], canal_polylines=canals, **_std_thresholds(canal=2.0))
    c_items = rep.items_by_kind("canal")
    assert len(c_items) == 5
    for k, expected in enumerate((2.5, 3.5, 4.5, 5.5)):
        assert c_items[k].clearance_mm == pytest.approx(expected, abs=1e-12)
        assert c_items[k].status == "PASS"
    assert c_items[4].clearance_mm == pytest.approx(6.5, abs=1e-9)
    assert c_items[4].status == "PASS"
    assert rep.min_canal_clearance_mm == pytest.approx(2.5, abs=1e-12)
    assert rep.passed is True

    # Collision with IAN canal: tip extends to z=18.0 -> dist=2.0, clearance = 2.0 - 1.0 - 1.5 = -0.5 mm
    pin_hit = _pin("PIN-IAN-HIT", entry=(5.0, 0.0, 8.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    rep_hit = evaluate_fixation_pin_clearances(
        [pin_hit], canal_polylines=[{"points": pts, "radius_mm": 1.5}], **_std_thresholds(canal=2.0)
    )
    assert rep_hit.items[0].clearance_mm == pytest.approx(-0.5, abs=1e-12)
    assert rep_hit.items[0].status == "COLLISION"
    assert rep_hit.has_collision is True


def test_12_near_parallel_and_antiparallel_segments_exact_and_stable() -> None:
    # Angle = 1e-7 rad between pin and implant, separated by 4.0 mm along X -> clearance = 4.0 - 1.0 - 1.5 = 1.5 mm
    eps_ang = 1e-7
    imp = _plan(plat=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), diameter_mm=3.0, length_mm=10.0)
    p_near = _pin("P-NEAR", entry=(4.0, 0.0, 0.0), axis=(0.0, math.sin(eps_ang), math.cos(eps_ang)), diameter_mm=2.0, length_mm=10.0)
    p_anti = _pin("P-ANTI", entry=(4.0, 0.0, 10.0), axis=(0.0, 0.0, -1.0), diameter_mm=2.0, length_mm=10.0)
    rep = evaluate_fixation_pin_clearances([p_near, p_anti], implants=[imp], **_std_thresholds(imp=1.0, pin=0.0))
    imp_items = rep.items_by_kind("implant")
    assert imp_items[0].clearance_mm == pytest.approx(1.5, abs=1e-9)
    assert imp_items[1].clearance_mm == pytest.approx(1.5, abs=1e-12)
    # p_near and p_anti overlap in space -> collision around -2.0 mm
    pin_item = rep.items_by_kind("pin")[0]
    assert pin_item.clearance_mm == pytest.approx(-2.0, abs=1e-6)
    assert pin_item.status == "COLLISION"


def test_13_mandatory_thresholds_zero_hardcoded_defaults_and_negative_rejected() -> None:
    pin = _pin()
    # Missing any mandatory threshold raises TypeError
    for omit in ("min_pin_to_implant_mm", "min_pin_to_pin_mm", "min_pin_to_canal_mm", "min_pin_to_sleeve_mm"):
        kw = _std_thresholds()
        del kw[omit]
        with pytest.raises(TypeError):
            evaluate_fixation_pin_clearances([pin], **kw)

    # Negative / NaN / Inf / bool / np.bool_ thresholds rejected EVEN WHEN target lists are empty
    for key in ("min_pin_to_implant_mm", "min_pin_to_pin_mm", "min_pin_to_canal_mm", "min_pin_to_sleeve_mm"):
        for bad in (-0.001, -2.0, float("nan"), float("inf"), True, False, np.bool_(True), "1.0", None):
            kw = _std_thresholds()
            kw[key] = bad
            with pytest.raises(GuideError):
                evaluate_fixation_pin_clearances([pin], **kw)

    # Threshold sensitivity without altering geometry
    imp = _plan(plat=(0.0, 0.0, 0.0), diameter_mm=4.0, length_mm=10.0)
    pin_at_6 = _pin(entry=(6.0, 0.0, 0.0), diameter_mm=2.0, length_mm=10.0)  # clearance = 3.0 mm
    assert evaluate_fixation_pin_clearances([pin_at_6], implants=[imp], **_std_thresholds(imp=3.0)).passed is True
    assert evaluate_fixation_pin_clearances([pin_at_6], implants=[imp], **_std_thresholds(imp=3.01)).passed is False


def test_14_rejects_duplicate_pin_ids_empty_pins_and_degenerate_targets() -> None:
    p1 = _pin("DUP", entry=(0.0, 0.0, 0.0))
    p2 = _pin("DUP", entry=(10.0, 0.0, 0.0))
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([p1, p2], **_std_thresholds())
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([], **_std_thresholds())
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances("PIN-1", **_std_thresholds())  # type: ignore[arg-type]
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([p1], implants=["bad"], **_std_thresholds())  # type: ignore[list-item]
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([p1], sleeves=["bad"], **_std_thresholds())  # type: ignore[list-item]

    # Empty, 1-point, zero-segment, non-positive radius, bool-point, EvilStr-id canal polylines
    for bad_canal in (
        {"points": [], "radius_mm": 1.5},
        {"points": [[0.0, 0.0, 0.0]], "radius_mm": 1.5},
        {"points": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], "radius_mm": 1.5},
        {"points": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], "radius_mm": 0.0},
        {"points": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], "radius_mm": -1.0},
        {"points": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], "radius_mm": True},
        {"points": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], "radius_mm": np.bool_(True)},
        {"points": [[0.0, 0.0, 0.0], [10.0, 0.0, float("nan")]], "radius_mm": 1.5},
        {"points": [[True, 0.0, 0.0], [10.0, 0.0, 0.0]], "radius_mm": 1.5},
        {"points": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], "radius_mm": 1.5, "canal_id": EvilStr("C1", "PHI")},
        {"points": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]},  # missing radius_mm
        "bad-canal",
    ):
        with pytest.raises(GuideError):
            evaluate_fixation_pin_clearances([p1], canal_polylines=[bad_canal], **_std_thresholds())


def test_15_tampered_implant_and_sleeve_fail_closed() -> None:
    p1 = _pin("P1")
    imp_bad = _plan()
    object.__setattr__(imp_bad, "diameter_mm", float("nan"))
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([p1], implants=[imp_bad], **_std_thresholds())

    sl_bad = place_sleeve(_plan(), SleeveSpec(5.0, 7.0, 4.0, 3.0))
    object.__setattr__(sl_bad, "top_center_lps", (999.0, 999.0, 999.0))
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([p1], sleeves=[sl_bad], **_std_thresholds())

    pin_bad = _pin("P-BAD")
    object.__setattr__(pin_bad, "u_axis_lps", (0.0, 0.0, 1.0))
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([pin_bad], **_std_thresholds())


def test_16_combined_multisite_report_and_governance_tags() -> None:
    imp1 = _plan(plat=(0.0, 0.0, 0.0), diameter_mm=4.0, length_mm=10.0)
    imp2 = _plan(plat=(16.0, 0.0, 0.0), diameter_mm=4.0, length_mm=10.0)
    sl1 = place_sleeve(imp1, SleeveSpec(5.0, 7.0, 4.0, 3.0))
    sl2 = place_sleeve(imp2, SleeveSpec(5.0, 7.0, 4.0, 3.0))
    p1 = _pin("PIN-M", entry=(8.0, 6.0, 0.0), diameter_mm=2.0, length_mm=8.0)
    p2 = _pin("PIN-D", entry=(-8.0, 6.0, 0.0), diameter_mm=2.0, length_mm=8.0)
    canal = {"points": [[-15.0, 0.0, 18.0], [25.0, 0.0, 18.0]], "radius_mm": 1.5, "canal_id": "IAN-R"}
    rep = evaluate_fixation_pin_clearances(
        [p1, p2], implants=[imp1, imp2], sleeves=[sl1, sl2], canal_polylines=[canal], **_std_thresholds()
    )
    assert rep.passed is True
    assert rep.overall_status == "PASS"
    assert rep.frame == "CBCT_LPS"
    assert rep.provenance_status == "ESTIMATED"
    assert rep.review_status == "draft_ai"
    assert rep.requires_doctor_confirmation is True
    assert rep.violations == ()
    # 2*2 implants + 1 pin-pin + 2*2 sleeves + 2*1 canals = 11 items
    assert len(rep.items) == 11
    assert rep.min_implant_clearance_mm is not None and rep.min_implant_clearance_mm > 1.5
    assert rep.min_pin_clearance_mm == pytest.approx(14.0, abs=1e-12)
    assert rep.min_sleeve_clearance_mm is not None and rep.min_sleeve_clearance_mm > 1.0
    assert rep.min_canal_clearance_mm is not None and rep.min_canal_clearance_mm > 2.0


# ===========================================================================
# 3. Bone engagement & FOV truncation -> fail-closed UNKNOWN
# ===========================================================================


def test_17_bone_engagement_exact_isotropic_and_anisotropic() -> None:
    # Anisotropic grid: spacing (sx=0.5, sy=0.5, sz=1.0), shape (nk=20, nj=20, ni=20)
    # Bone slab at k in [5, 11] (7 voxels -> physical z in [4.5, 11.5], thickness 7.0 mm)
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[5:12, :, :] = True
    affine = np.diag([0.5, 0.5, 1.0, 1.0])

    pin_pass = _pin("P-ENG", entry=(4.0, 4.0, 2.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=12.0)
    rep = evaluate_fixation_pin_clearances(
        [pin_pass],
        **_std_thresholds(),
        min_bone_engagement_mm=6.0,
        bone_mask=mask,
        bone_affine=affine,
    )
    assert rep.passed is True
    assert rep.overall_status == "PASS"
    assert rep.bone_engagement_for_pin("P-ENG") == pytest.approx(7.0, abs=1e-12)
    assert rep.min_measured_bone_engagement_mm == pytest.approx(7.0, abs=1e-12)

    # Insufficient bone (threshold 8.0 > measured 7.0)
    rep_ins = evaluate_fixation_pin_clearances(
        [pin_pass],
        **_std_thresholds(),
        min_bone_engagement_mm=8.0,
        bone_mask=mask,
        bone_affine=affine,
    )
    assert rep_ins.passed is False
    assert rep_ins.has_unknown is False
    assert rep_ins.overall_status == "FAIL"
    be_item = rep_ins.items_by_kind("bone_engagement")[0]
    assert be_item.status == "INSUFFICIENT_BONE"
    assert be_item.margin_mm == pytest.approx(-1.0, abs=1e-12)

    # Pin entirely in air within FOV -> 0.0 mm engagement
    pin_air = _pin("P-AIR", entry=(4.0, 4.0, 13.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=4.0)
    rep_air = evaluate_fixation_pin_clearances(
        [pin_air], **_std_thresholds(), min_bone_engagement_mm=3.0, bone_mask=mask, bone_affine=affine
    )
    assert rep_air.bone_engagement_for_pin("P-AIR") == pytest.approx(0.0, abs=1e-12)
    assert rep_air.items_by_kind("bone_engagement")[0].status == "INSUFFICIENT_BONE"


def test_18_bone_engagement_labelmap_and_affine_mismatch_rejected() -> None:
    mask = np.ones((16, 16, 16), dtype=bool)
    affine = np.eye(4, dtype=np.float64)
    lm = LabelMap(mask, affine)
    pin = _pin("P-LM", entry=(5.0, 5.0, 2.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=8.0)
    rep = evaluate_fixation_pin_clearances(
        [pin], **_std_thresholds(), min_bone_engagement_mm=5.0, bone_mask=lm, bone_affine=affine
    )
    assert rep.passed is True
    assert rep.bone_engagement_for_pin("P-LM") == pytest.approx(8.0, abs=1e-12)

    shifted = affine.copy()
    shifted[0, 3] = 0.5
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances(
            [pin], **_std_thresholds(), min_bone_engagement_mm=5.0, bone_mask=lm, bone_affine=shifted
        )


def test_19_bone_engagement_fov_truncation_returns_unknown_fail_closed() -> None:
    mask = np.ones((15, 15, 15), dtype=bool)
    affine = np.eye(4, dtype=np.float64)  # FOV [0, 14]^3

    # Tip exits FOV (z = 14.2 > 14.0)
    p_tip_out = _pin("P-TIP-OUT", entry=(7.0, 7.0, 6.2), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=8.0)
    rep_tip = evaluate_fixation_pin_clearances(
        [p_tip_out], **_std_thresholds(), min_bone_engagement_mm=4.0, bone_mask=mask, bone_affine=affine
    )
    assert rep_tip.has_unknown is True
    assert rep_tip.passed is False
    assert rep_tip.overall_status == "UNKNOWN"
    assert rep_tip.min_measured_bone_engagement_mm is None
    assert rep_tip.bone_engagement_for_pin("P-TIP-OUT") is None
    assert rep_tip.items[0].status == "UNKNOWN"
    assert rep_tip.items[0].clearance_mm is None
    assert rep_tip.items[0].margin_mm is None

    # Entry exits FOV (x = -0.5 < 0)
    p_entry_out = _pin("P-ENTRY-OUT", entry=(-0.5, 7.0, 7.0), axis=(1.0, 0.0, 0.0), diameter_mm=2.0, length_mm=8.0)
    rep_entry = evaluate_fixation_pin_clearances(
        [p_entry_out], **_std_thresholds(), min_bone_engagement_mm=4.0, bone_mask=mask, bone_affine=affine
    )
    assert rep_entry.overall_status == "UNKNOWN" and rep_entry.passed is False

    # Mixed 2-pin: P-IN passes inside FOV, P-OUT exits FOV -> aggregate must fail closed UNKNOWN!
    p_in = _pin("P-IN", entry=(3.0, 3.0, 2.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=8.0)
    rep_mix = evaluate_fixation_pin_clearances(
        [p_in, p_tip_out], **_std_thresholds(pin=1.0), min_bone_engagement_mm=4.0, bone_mask=mask, bone_affine=affine
    )
    assert rep_mix.has_unknown is True
    assert rep_mix.passed is False
    assert rep_mix.overall_status == "UNKNOWN"
    assert rep_mix.bone_engagement_for_pin("P-IN") == pytest.approx(8.0, abs=1e-12)
    assert rep_mix.bone_engagement_for_pin("P-TIP-OUT") is None
    assert rep_mix.min_measured_bone_engagement_mm is None


def test_20_collision_veto_never_hidden_by_fov_unknown() -> None:
    mask = np.ones((15, 15, 15), dtype=bool)
    affine = np.eye(4, dtype=np.float64)
    imp = _plan(plat=(7.0, 7.0, 6.0), axis=(0.0, 0.0, 1.0), diameter_mm=4.0, length_mm=8.0)
    p_hit_and_out = _pin("P-BOTH", entry=(7.5, 7.0, 8.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    rep = evaluate_fixation_pin_clearances(
        [p_hit_and_out],
        implants=[imp],
        **_std_thresholds(),
        min_bone_engagement_mm=4.0,
        bone_mask=mask,
        bone_affine=affine,
    )
    assert rep.has_collision is True
    assert rep.has_unknown is True
    assert rep.passed is False
    assert rep.overall_status == "COLLISION"


def test_21_bone_mask_and_affine_invalid_inputs_fail_closed() -> None:
    pin = _pin(entry=(5.0, 5.0, 2.0), length_mm=6.0)
    mask = np.ones((12, 12, 12), dtype=bool)
    aff = np.eye(4, dtype=np.float64)

    # Partial bone arguments rejected
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([pin], **_std_thresholds(), bone_mask=mask, bone_affine=aff)
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([pin], **_std_thresholds(), min_bone_engagement_mm=3.0, bone_mask=mask)
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([pin], **_std_thresholds(), min_bone_engagement_mm=3.0, bone_affine=aff)

    # Empty / non-bool / 2D bone_mask
    for bad_mask in (np.zeros((12, 12, 12), dtype=bool), np.ones((12, 12, 12), dtype=np.float32), np.ones((12, 12), dtype=bool), True):
        with pytest.raises(GuideError):
            evaluate_fixation_pin_clearances(
                [pin], **_std_thresholds(), min_bone_engagement_mm=3.0, bone_mask=bad_mask, bone_affine=aff
            )

    # Left-handed reflection, sheared, zero-spacing, bool-containing, NaN bone_affine
    left_handed = np.diag([-1.0, 1.0, 1.0, 1.0])
    sheared = np.eye(4, dtype=np.float64)
    sheared[0, 1] = 0.25
    zero_col = np.diag([1.0, 0.0, 1.0, 1.0])
    bad_row = np.eye(4, dtype=np.float64)
    bad_row[3, 0] = 1.0
    nan_aff = np.eye(4, dtype=np.float64)
    nan_aff[0, 3] = float("nan")
    bool_aff = [[True, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    for bad_aff in (left_handed, sheared, zero_col, bad_row, nan_aff, bool_aff):
        with pytest.raises(GuideError):
            evaluate_fixation_pin_clearances(
                [pin], **_std_thresholds(), min_bone_engagement_mm=3.0, bone_mask=mask, bone_affine=bad_aff
            )


# ===========================================================================
# 4. SE(3) invariance at ||t|| = 1000 mm + random SO(3)
# ===========================================================================


@pytest.mark.parametrize("seed", [11, 23, 37, 53, 89])
def test_22_clearances_and_bone_engagement_se3_invariant_at_1000mm(seed: int) -> None:
    imp1 = _plan(plat=(0.0, 0.0, 0.0), axis=(0.1, -0.2, 0.9746794344808963), diameter_mm=4.1, length_mm=10.5)
    imp2 = _plan(plat=(14.0, 3.0, -1.0), axis=(-0.15, 0.1, 0.9836157786453001), diameter_mm=3.5, length_mm=11.5)
    sl1 = place_sleeve(imp1, SleeveSpec(4.95, 6.95, 4.0, 3.2, LipSpec(8.8, 1.2)))
    sl2 = place_sleeve(imp2, SleeveSpec(4.95, 6.95, 4.0, 2.8))
    p1 = _pin("P1", entry=(6.5, 4.5, 1.5), axis=(0.2, -0.3, 0.9327379053088815), diameter_mm=2.0, length_mm=9.0)
    p2 = _pin("P2", entry=(19.0, 7.0, 2.0), axis=(-0.3, -0.1, 0.9486832980505138), diameter_mm=2.2, length_mm=8.5)
    canal_pts = np.array([[-4.0, -1.0, 17.0], [8.0, 1.5, 16.5], [22.0, 0.5, 17.5]], dtype=np.float64)

    mask = np.zeros((32, 32, 32), dtype=bool)
    mask[8:24, 4:28, 4:28] = True
    affine = np.array([
        [0.8, 0.0, 0.0, -2.0],
        [0.0, 0.8, 0.0, -2.0],
        [0.0, 0.0, 0.9, -3.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    base = evaluate_fixation_pin_clearances(
        [p1, p2],
        implants=[imp1, imp2],
        sleeves=[sl1, sl2],
        canal_polylines=[{"points": canal_pts, "radius_mm": 1.4, "canal_id": "IAN-1"}],
        **_std_thresholds(),
        min_bone_engagement_mm=3.0,
        bone_mask=mask,
        bone_affine=affine,
    )

    rot, trans = _random_se3(seed, trans_norm_mm=1000.0)
    assert np.linalg.norm(trans) == pytest.approx(1000.0, rel=1e-12)

    imp1_t = _plan(_xform_pt(rot, trans, imp1.platform_lps), _xform_vec(rot, imp1.axis_lps), imp1.diameter_mm, imp1.length_mm)
    imp2_t = _plan(_xform_pt(rot, trans, imp2.platform_lps), _xform_vec(rot, imp2.axis_lps), imp2.diameter_mm, imp2.length_mm)
    sl1_t = place_sleeve(imp1_t, sl1.sleeve)
    sl2_t = place_sleeve(imp2_t, sl2.sleeve)
    p1_t = _pin("P1", _xform_pt(rot, trans, p1.entry_lps), _xform_vec(rot, p1.axis_lps), p1.diameter_mm, p1.length_mm)
    p2_t = _pin("P2", _xform_pt(rot, trans, p2.entry_lps), _xform_vec(rot, p2.axis_lps), p2.diameter_mm, p2.length_mm)
    canal_t = (canal_pts @ rot.T) + trans[None, :]
    aff_t = _xform_affine(rot, trans, affine)

    moved = evaluate_fixation_pin_clearances(
        [p1_t, p2_t],
        implants=[imp1_t, imp2_t],
        sleeves=[sl1_t, sl2_t],
        canal_polylines=[{"points": canal_t, "radius_mm": 1.4, "canal_id": "IAN-1"}],
        **_std_thresholds(),
        min_bone_engagement_mm=3.0,
        bone_mask=mask,
        bone_affine=aff_t,
    )

    assert moved.overall_status == base.overall_status
    assert moved.passed == base.passed
    assert moved.has_collision == base.has_collision
    assert moved.has_unknown == base.has_unknown
    assert len(moved.items) == len(base.items)
    for b_it, m_it in zip(base.items, moved.items):
        assert m_it.status == b_it.status
        assert m_it.passed == b_it.passed
        assert m_it.clearance_mm == pytest.approx(b_it.clearance_mm, abs=1e-10)
        assert m_it.margin_mm == pytest.approx(b_it.margin_mm, abs=1e-10)
        if b_it.centerline_distance_mm is not None:
            assert m_it.centerline_distance_mm == pytest.approx(b_it.centerline_distance_mm, abs=1e-10)


# ===========================================================================
# 5. build_fixation_pin_boss_mesh topology, orientation, SE(3) & validation
# ===========================================================================


@pytest.mark.parametrize("n_seg", [8, 16, 36, 72])
def test_23_boss_mesh_watertight_euler_zero_positive_volume_and_axial_alignment(n_seg: int) -> None:
    pin = _pin(
        "PIN-BOSS",
        entry=(12.0, -7.0, 5.0),
        axis=(1.0, 2.0, 2.0),  # normalized to (1/3, 2/3, 2/3)
        diameter_mm=2.0,
        length_mm=10.0,
        sleeve_offset_mm=1.25,
    )
    r_out, r_in, length = 3.6, 1.15, 5.5
    v, f = build_fixation_pin_boss_mesh(
        pin,
        boss_outer_radius_mm=r_out,
        bore_radius_mm=r_in,
        boss_length_mm=length,
        n_segments=n_seg,
    )

    assert v.shape == (4 * n_seg, 3) and v.dtype == np.float64
    assert f.shape == (8 * n_seg, 3) and f.dtype == np.int64

    topo = mesh_topology_report(v, f)
    assert topo.euler_characteristic == 0
    assert topo.genus == 1
    assert topo.is_watertight is True
    assert topo.is_oriented is True
    assert topo.is_closed_manifold is True
    assert topo.n_components == 1
    assert topo.n_boundary_edges == 0
    assert topo.n_nonmanifold_edges == 0
    assert topo.n_nonmanifold_vertices == 0
    assert topo.n_zero_area_faces == 0
    assert topo.n_index_degenerate_faces == 0

    qc = check_mesh(v, f)
    assert qc["ok"] is True and qc["degenerate_faces"] == 0 and qc["non_manifold_edges"] == 0
    validate_closed_mesh(v, f)

    # Exact polygon-prism volume = 0.5 * n * sin(2*pi/n) * (r_out^2 - r_in^2) * length
    expected_vol = 0.5 * n_seg * math.sin(2.0 * math.pi / n_seg) * (r_out ** 2 - r_in ** 2) * length
    assert topo.signed_volume is not None and topo.signed_volume > 0.0
    assert topo.signed_volume == pytest.approx(expected_vol, rel=1e-11)
    assert mesh_volume_mm3(v, f) == pytest.approx(expected_vol, rel=1e-11)

    # Strict orientation along pin axis (e3 = -axis_lps, origin = entry - sleeve_offset * axis)
    axis = np.asarray(pin.axis_lps, dtype=np.float64)
    e3 = -axis
    origin = np.asarray(pin.entry_lps, dtype=np.float64) + pin.sleeve_offset_mm * e3
    rel = v - origin[None, :]
    axial = rel @ e3
    radial = np.linalg.norm(rel - axial[:, None] * e3[None, :], axis=1)
    assert axial.min() == pytest.approx(0.0, abs=1e-12)
    assert axial.max() == pytest.approx(length, abs=1e-12)
    assert np.allclose(radial[:n_seg], r_in, atol=1e-12)
    assert np.allclose(radial[n_seg:2 * n_seg], r_out, atol=1e-12)
    assert np.allclose(radial[2 * n_seg:3 * n_seg], r_out, atol=1e-12)
    assert np.allclose(radial[3 * n_seg:4 * n_seg], r_in, atol=1e-12)


@pytest.mark.parametrize("seed", [3, 19, 41, 73, 101])
def test_24_boss_mesh_se3_invariant_at_1000mm(seed: int) -> None:
    p0 = _pin(
        "PIN-SE3",
        entry=(2.0, -3.0, 4.0),
        axis=(0.3, -0.4, 0.8660254037844386),
        diameter_mm=2.0,
        length_mm=10.0,
        sleeve_offset_mm=0.8,
        u_axis_lps=(1.0, 0.0, 0.0),
    )
    v0, f0 = build_fixation_pin_boss_mesh(
        p0, boss_outer_radius_mm=3.2, bore_radius_mm=1.05, boss_length_mm=6.0, n_segments=36
    )
    t0 = mesh_topology_report(v0, f0)

    rot, trans = _random_se3(seed, trans_norm_mm=1000.0)
    p1 = _pin(
        "PIN-SE3",
        entry=_xform_pt(rot, trans, p0.entry_lps),
        axis=_xform_vec(rot, p0.axis_lps),
        diameter_mm=2.0,
        length_mm=10.0,
        sleeve_offset_mm=0.8,
        u_axis_lps=_xform_vec(rot, p0.u_axis_lps),
    )
    v1, f1 = build_fixation_pin_boss_mesh(
        p1, boss_outer_radius_mm=3.2, bore_radius_mm=1.05, boss_length_mm=6.0, n_segments=36
    )
    t1 = mesh_topology_report(v1, f1)

    assert t1.euler_characteristic == 0 and t1.genus == 1
    assert t1.is_closed_manifold is True and t1.n_zero_area_faces == 0
    assert t1.signed_volume == pytest.approx(t0.signed_volume, rel=1e-11)
    assert t1.surface_area == pytest.approx(t0.surface_area, rel=1e-11)
    assert mesh_volume_mm3(v1, f1) == pytest.approx(mesh_volume_mm3(v0, f0), rel=1e-11)
    # With explicit u_axis_lps transformed by R, vertices themselves match R v0 + t!
    assert np.allclose(v1, (v0 @ rot.T) + trans[None, :], atol=1e-10)


def test_25_boss_mesh_stl_roundtrip_at_1000mm(tmp_path: Path) -> None:
    rot, trans = _random_se3(2026, trans_norm_mm=1000.0)
    pin = _pin("PIN-STL", entry=tuple(trans), axis=tuple(rot[:, 2]), diameter_mm=2.0, length_mm=10.0)
    v, f = build_fixation_pin_boss_mesh(
        pin, boss_outer_radius_mm=3.5, bore_radius_mm=1.1, boss_length_mm=5.0, n_segments=36
    )
    stl_path = tmp_path / "fixation_pin_boss.stl"
    n_written = write_stl_binary(stl_path, v, f, note="V2-85 fixation pin boss")
    assert n_written == len(f)
    assert stl_path.read_bytes()[:36] == b"RESEARCH ONLY - NOT FOR CLINICAL USE"
    v_rt, f_rt = load_mesh(stl_path)
    topo_rt = mesh_topology_report(v_rt, f_rt)
    assert topo_rt.euler_characteristic == 0
    assert topo_rt.is_closed_manifold is True
    assert topo_rt.n_zero_area_faces == 0
    assert topo_rt.signed_volume is not None and topo_rt.signed_volume > 0.0
    assert topo_rt.signed_volume == pytest.approx(mesh_volume_mm3(v, f), rel=1e-4)


def test_26_boss_mesh_rejects_invalid_radii_segments_bool_nan_and_non_pin() -> None:
    pin = _pin()
    # bore_radius_mm >= boss_outer_radius_mm
    for r_in in (3.0, 3.5, 3.0 - 1e-12):
        with pytest.raises(GuideError):
            build_fixation_pin_boss_mesh(pin, boss_outer_radius_mm=3.0, bore_radius_mm=r_in, boss_length_mm=5.0)

    # Non-positive / NaN / Inf / bool / np.bool_ scalar params
    for bad in (0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "3.0"):
        with pytest.raises(GuideError):
            build_fixation_pin_boss_mesh(pin, boss_outer_radius_mm=bad, bore_radius_mm=1.0, boss_length_mm=5.0)
        with pytest.raises(GuideError):
            build_fixation_pin_boss_mesh(pin, boss_outer_radius_mm=3.0, bore_radius_mm=bad, boss_length_mm=5.0)
        with pytest.raises(GuideError):
            build_fixation_pin_boss_mesh(pin, boss_outer_radius_mm=3.0, bore_radius_mm=1.0, boss_length_mm=bad)

    # n_segments < 8, bool, np.bool_, float
    for bad_seg in (7, 3, 0, -8, True, False, np.bool_(True), 36.0, "36"):
        with pytest.raises(GuideError):
            build_fixation_pin_boss_mesh(
                pin, boss_outer_radius_mm=3.0, bore_radius_mm=1.0, boss_length_mm=5.0, n_segments=bad_seg
            )

    # Invalid pin object
    with pytest.raises(GuideBodyError):
        build_fixation_pin_boss_mesh(
            "not-a-pin", boss_outer_radius_mm=3.0, bore_radius_mm=1.0, boss_length_mm=5.0  # type: ignore[arg-type]
        )


def test_27_boss_mesh_rejects_tampered_pin_fields() -> None:
    for attr, bad_val in (
        ("entry_lps", (float("nan"), 0.0, 0.0)),
        ("entry_lps", [True, 0.0, 0.0]),
        ("axis_lps", (0.0, 0.0, 0.0)),
        ("axis_lps", [np.bool_(True), 0.0, 0.0]),
        ("u_axis_lps", (0.0, 0.0, 1.0)),
        ("u_axis_lps", [True, 0.0, 0.0]),
    ):
        pin = _pin(axis=(0.0, 0.0, 1.0))
        object.__setattr__(pin, attr, bad_val)
        with pytest.raises(GuideError):
            build_fixation_pin_boss_mesh(pin, boss_outer_radius_mm=3.0, bore_radius_mm=1.0, boss_length_mm=5.0)


# ===========================================================================
# 6. Step 7 Slicer logic: evaluate_guide_fixation_pins & fixation_pin_diagnostics
# ===========================================================================


def test_28_step7_evaluate_guide_fixation_pins_accepts_sleeve_placement_and_sleeve_input() -> None:
    imp = _plan(plat=(0.0, 0.0, 0.0), diameter_mm=4.0, length_mm=10.0)
    spec = SleeveSpec(5.0, 7.0, 4.0, 3.0)
    placement = place_sleeve(imp, spec)
    sleeve_in = SleeveInput(plan=imp, sleeve=spec)
    pin = _pin("PIN-S7", entry=(10.0, 0.0, 0.0), diameter_mm=2.0, length_mm=10.0)

    r_place = evaluate_guide_fixation_pins([pin], implants=[imp], sleeves=[placement], **_std_thresholds())
    r_input = evaluate_guide_fixation_pins([pin], implants=[imp], sleeves=[sleeve_in], **_std_thresholds())
    r_core = evaluate_fixation_pin_clearances([pin], implants=[imp], sleeves=[placement], **_std_thresholds())
    assert r_place == r_core
    assert r_input == r_core

    # Invalid sleeve type or invalid threshold raises GuidePipelineError (subclass of GuideError)
    with pytest.raises(GuidePipelineError):
        evaluate_guide_fixation_pins([pin], sleeves=["bad"], **_std_thresholds())
    with pytest.raises(GuidePipelineError):
        evaluate_guide_fixation_pins([pin], **_std_thresholds(imp=-1.0))
    with pytest.raises(GuidePipelineError):
        evaluate_guide_fixation_pins([pin], **_std_thresholds(pin=True))  # type: ignore[arg-type]


def test_29_fixation_pin_diagnostics_schema_allow_nan_false_all_statuses() -> None:
    mask = np.zeros((16, 16, 16), dtype=bool)
    mask[4:12, :, :] = True
    affine = np.eye(4, dtype=np.float64)
    imp = _plan(plat=(0.0, 0.0, 2.0), diameter_mm=4.0, length_mm=10.0)

    # PASS report
    rep_pass = evaluate_guide_fixation_pins(
        [_pin("P-OK", entry=(8.0, 8.0, 2.0), length_mm=10.0)],
        implants=[imp],
        **_std_thresholds(),
        min_bone_engagement_mm=5.0,
        bone_mask=mask,
        bone_affine=affine,
    )
    d_pass = fixation_pin_diagnostics(rep_pass)
    raw_pass = json.dumps(d_pass, allow_nan=False)
    assert d_pass["status"] == "ESTIMATED"
    assert d_pass["review_status"] == "draft_ai"
    assert d_pass["requires_doctor_confirmation"] is True
    assert d_pass["frame"] == "CBCT_LPS"
    assert d_pass["overall_status"] == "PASS"
    assert d_pass["passed"] is True
    assert d_pass["has_collision"] is False
    assert d_pass["has_unknown"] is False
    assert d_pass["n_pins"] == 1
    assert d_pass["n_items"] == 2
    assert json.loads(raw_pass)["overall_status"] == "PASS"

    # UNKNOWN report (FOV exit)
    rep_unk = evaluate_guide_fixation_pins(
        [_pin("P-OUT", entry=(8.0, 8.0, 10.0), length_mm=10.0)],
        implants=[imp],
        **_std_thresholds(),
        min_bone_engagement_mm=5.0,
        bone_mask=mask,
        bone_affine=affine,
    )
    d_unk = fixation_pin_diagnostics(rep_unk)
    json.dumps(d_unk, allow_nan=False)
    assert d_unk["overall_status"] == "UNKNOWN"
    assert d_unk["has_unknown"] is True
    assert d_unk["passed"] is False
    assert d_unk["min_clearances_mm"]["bone_engagement"] is None
    assert d_unk["n_unknown"] == 1

    # COLLISION report
    rep_col = evaluate_guide_fixation_pins(
        [_pin("P-COL", entry=(1.0, 0.0, 2.0), length_mm=10.0)],
        implants=[imp],
        **_std_thresholds(),
    )
    d_col = fixation_pin_diagnostics(rep_col)
    json.dumps(d_col, allow_nan=False)
    assert d_col["overall_status"] == "COLLISION"
    assert d_col["has_collision"] is True
    assert d_col["n_collisions"] == 1


def test_30_fixation_pin_diagnostics_strictly_phi_free() -> None:
    phi_tokens = (
        "Nguyen Van A",
        "0912345678",
        "079090012345",
        "/clinic/secret/patient_42.dcm",
    )
    pin = _pin(
        pin_id="PIN-Nguyen Van A-0912345678",
        entry=(10.0, 0.0, 0.0),
        diameter_mm=2.0,
        length_mm=10.0,
        catalog_ref="/clinic/secret/patient_42.dcm",
    )
    canal = {
        "points": [[0.0, 0.0, 20.0], [15.0, 0.0, 20.0]],
        "radius_mm": 1.5,
        "canal_id": "IAN-079090012345",
    }
    rep = evaluate_guide_fixation_pins([pin], canal_polylines=[canal], **_std_thresholds())
    diag = fixation_pin_diagnostics(rep)
    encoded = json.dumps(diag, allow_nan=False)
    for token in phi_tokens:
        assert token not in encoded


def test_31_fixation_pin_diagnostics_blocks_tampering_evilstr_bool_and_nan() -> None:
    base_rep = evaluate_guide_fixation_pins([_pin("P1")], implants=[_plan()], **_std_thresholds())

    # Reject non-report input
    with pytest.raises(GuidePipelineError):
        fixation_pin_diagnostics({"status": "PASS"})  # type: ignore[arg-type]

    # Forged governance flags / EvilStr / np.bool_ / NaN / Inf / inconsistent flags
    tamper_cases = [
        ("review_status", "approved"),
        ("provenance_status", "CLINICAL_APPROVED"),
        ("requires_doctor_confirmation", False),
        ("requires_doctor_confirmation", np.bool_(True)),
        ("frame", "RAS"),
        ("overall_status", EvilStr("PASS", "approved")),
        ("overall_status", "FAIL"),  # inconsistent with passing items
        ("passed", np.bool_(True)),
        ("passed", False),  # inconsistent
        ("has_collision", np.bool_(False)),
        ("min_pin_to_implant_mm", float("nan")),
        ("min_pin_to_implant_mm", True),
        ("min_pin_to_implant_mm", np.bool_(True)),
        ("min_implant_clearance_mm", float("inf")),
    ]
    for attr, bad_val in tamper_cases:
        rep_bad = copy.copy(base_rep)
        object.__setattr__(rep_bad, attr, bad_val)
        with pytest.raises(GuidePipelineError):
            fixation_pin_diagnostics(rep_bad)

    # Tampered item: EvilStr status, bool clearance, NaN clearance, UNKNOWN with non-None clearance
    bad_items = [
        dataclasses.replace(base_rep.items[0], status=EvilStr("PASS", "approved")),
        dataclasses.replace(base_rep.items[0], clearance_mm=float("nan")),
        dataclasses.replace(base_rep.items[0], clearance_mm=True),
        dataclasses.replace(base_rep.items[0], clearance_mm=np.bool_(True)),
        dataclasses.replace(base_rep.items[0], passed=np.bool_(True)),
        FixationPinClearanceItem(
            pin_id="P1",
            target_kind="bone_engagement",
            target_id="bone_mask",
            clearance_mm=5.0,  # illegal non-None on UNKNOWN!
            threshold_mm=4.0,
            margin_mm=1.0,
            passed=False,
            status="UNKNOWN",
        ),
    ]
    for bi in bad_items:
        rep_bad = dataclasses.replace(base_rep, items=(bi,))
        with pytest.raises(GuidePipelineError):
            fixation_pin_diagnostics(rep_bad)


def test_32_review_graph_and_cs2_export_locks_remain_100_percent_immutable(tmp_path: Path) -> None:
    gate = WorkflowGate(pathway="mandible")
    step = GuideExportStep()
    snap_before = _snapshot_review_graph(gate.graph)
    assert gate.can_open_step(7) is False
    assert gate.can_export_report() is False
    assert gate.is_artifact_approved("approved_plan") is False
    assert gate.can_enter_patient_mode() is False
    assert step.last_result is None

    imp = _plan(plat=(0.0, 0.0, 0.0), diameter_mm=4.0, length_mm=10.0)
    sl = place_sleeve(imp, SleeveSpec(5.0, 7.0, 4.0, 3.0))
    pin_pass = _pin("P1", entry=(10.0, 0.0, 0.0), diameter_mm=2.0, length_mm=10.0)
    pin_hit = _pin("P2", entry=(1.0, 0.0, 0.0), diameter_mm=2.0, length_mm=10.0)

    rep_pass = evaluate_guide_fixation_pins([pin_pass], implants=[imp], sleeves=[sl], **_std_thresholds())
    diag_pass = fixation_pin_diagnostics(rep_pass)
    rep_hit = evaluate_guide_fixation_pins([pin_hit], implants=[imp], sleeves=[sl], **_std_thresholds())
    diag_hit = fixation_pin_diagnostics(rep_hit)
    v_boss, f_boss = build_fixation_pin_boss_mesh(
        pin_pass, boss_outer_radius_mm=3.5, bore_radius_mm=1.1, boss_length_mm=5.0
    )

    assert diag_pass["review_status"] == "draft_ai" and diag_pass["requires_doctor_confirmation"] is True
    assert diag_hit["overall_status"] == "COLLISION"
    assert len(v_boss) == 4 * 36 and len(f_boss) == 8 * 36

    # ReviewGraph must be 100% unchanged (same artifact states, versions, and audit log)
    assert _snapshot_review_graph(gate.graph) == snap_before
    assert gate.can_open_step(7) is False
    assert gate.can_export_report() is False
    assert gate.is_artifact_approved("approved_plan") is False
    assert gate.can_enter_patient_mode() is False
    assert step.last_result is None
    assert list(tmp_path.iterdir()) == []

    # AI actor still blocked from approving or opening CS-2 workflow gates
    with pytest.raises(WorkflowGateError):
        gate.approve_step("approved_plan", actor="ai_agent")
    with pytest.raises(WorkflowGateError):
        gate.approve_step(7, actor="BS. Nguyen")


def test_33_zero_clearance_threshold_allows_exact_tangent_contact_and_blocks_overlap() -> None:
    imp = _plan(plat=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), diameter_mm=4.0, length_mm=10.0)  # r=2.0
    # Exact tangent contact: centerline distance 3.0 = r_imp(2.0) + r_pin(1.0) -> clearance = 0.0
    pin_tan = _pin("P-TAN", entry=(3.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    rep_tan = evaluate_fixation_pin_clearances([pin_tan], implants=[imp], **_std_thresholds(imp=0.0))
    assert rep_tan.passed is True
    assert rep_tan.items[0].clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert rep_tan.items[0].status == "PASS"

    # Tiny real overlap (-1e-5 mm) MUST still trigger COLLISION
    pin_ov = _pin("P-OV", entry=(3.0 - 1e-5, 0.0, 0.0), axis=(0.0, 0.0, 1.0), diameter_mm=2.0, length_mm=10.0)
    rep_ov = evaluate_fixation_pin_clearances([pin_ov], implants=[imp], **_std_thresholds(imp=0.0))
    assert rep_ov.passed is False
    assert rep_ov.has_collision is True
    assert rep_ov.items[0].status == "COLLISION"


def test_34_deterministic_repeatability_and_zero_input_mutation() -> None:
    pts = np.array([[0.0, 0.0, 18.0], [10.0, 2.0, 19.0], [20.0, 0.0, 18.5]], dtype=np.float64)
    pts_copy = pts.copy()
    mask = np.ones((24, 24, 24), dtype=bool)
    mask_copy = mask.copy()
    aff = np.eye(4, dtype=np.float64)
    aff_copy = aff.copy()
    pin = _pin("P-DET", entry=(6.0, 6.0, 2.0), axis=(0.1, 0.2, 0.9746794344808963), diameter_mm=2.0, length_mm=9.0)
    imp = _plan(plat=(2.0, 2.0, 2.0), diameter_mm=4.0, length_mm=10.0)
    sl = place_sleeve(imp, SleeveSpec(5.0, 7.0, 4.0, 3.0, LipSpec(9.0, 1.0)))

    r1 = evaluate_fixation_pin_clearances(
        [pin], implants=[imp], sleeves=[sl], canal_polylines=[{"points": pts, "radius_mm": 1.5}],
        **_std_thresholds(), min_bone_engagement_mm=4.0, bone_mask=mask, bone_affine=aff,
    )
    r2 = evaluate_fixation_pin_clearances(
        [pin], implants=[imp], sleeves=[sl], canal_polylines=[{"points": pts, "radius_mm": 1.5}],
        **_std_thresholds(), min_bone_engagement_mm=4.0, bone_mask=mask, bone_affine=aff,
    )
    assert r1 == r2
    assert np.array_equal(pts, pts_copy)
    assert np.array_equal(mask, mask_copy)
    assert np.array_equal(aff, aff_copy)


# ===========================================================================
# 7. AUDIT-V285 R2 Regressions (P0-1, P1-1, P1-2, P2-1, P3-1)
# ===========================================================================


def test_35_p0_1_curved_canal_path_uses_bounded_polyline_and_catches_collision() -> None:
    """AUDIT-V285 P0-1 repro: curved Catmull-Rom CanalPath bows +2.0096 mm past x=20 and MUST collide."""
    from ivn.canal import implant_canal_clearance_mm

    canal = CanalPath(
        np.array([[0.0, 0.0, 20.0], [20.0, 0.0, 20.0], [20.0, 15.0, 20.0], [0.0, 15.0, 20.0]], dtype=np.float64),
        radii_mm=1.5,
    )
    pin = FixationPinSpec("P-LOOP", (24.3096, 7.5, 15.0), (0.0, 0.0, 1.0), 2.0, 10.0)
    ref = implant_canal_clearance_mm(
        canal,
        platform_lps=pin.entry_lps,
        axis=pin.axis_lps,
        length_mm=pin.length_mm,
        radius_mm=pin.radius_mm,
    )
    assert ref.collides is True and ref.clearance_mm < 0.0

    rep = evaluate_fixation_pin_clearances([pin], canal_polylines=[canal], **_std_thresholds(canal=1.5))
    assert len(rep.items) == 1
    it = rep.items[0]
    assert it.clearance_mm is not None and it.clearance_mm < 0.0
    assert it.clearance_mm == pytest.approx(ref.clearance_mm, abs=1e-4)
    assert it.status == "COLLISION"
    assert it.passed is False
    assert rep.has_collision is True
    assert rep.passed is False
    assert rep.overall_status == "COLLISION"

    # Tampered bool/object radii on CanalPath must fail closed (never coerce True -> 1.0)
    for bad_radii in (np.array([True, True, True, True]), np.array(["1.5", "1.5", "1.5", "1.5"], dtype=object)):
        bad_canal = CanalPath(canal.points.copy(), radii_mm=1.5)
        object.__setattr__(bad_canal, "radii_mm", bad_radii)
        with pytest.raises(GuideError):
            evaluate_fixation_pin_clearances([pin], canal_polylines=[bad_canal], **_std_thresholds(canal=1.5))

    bad_upper = CanalPath(canal.points.copy(), radii_mm=1.5)
    object.__setattr__(bad_upper, "radii_upper_mm", np.array([True, True, True, True]))
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([pin], canal_polylines=[bad_upper], **_std_thresholds(canal=1.5))

    bad_err = CanalPath(canal.points.copy(), radii_mm=1.5)
    object.__setattr__(bad_err, "axis_error_mm", True)
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([pin], canal_polylines=[bad_err], **_std_thresholds(canal=1.5))


def test_36_p1_1_fixation_pin_diagnostics_blocks_all_forged_reports() -> None:
    """AUDIT-V285 P1-1: all 9+ forged-report attacks MUST raise GuidePipelineError."""
    p1 = _pin("P1", entry=(10.0, 0.0, 0.0))
    p2 = _pin("P2", entry=(20.0, 0.0, 0.0))

    def _forged_report(
        items: Tuple[FixationPinClearanceItem, ...],
        *,
        pins: Tuple[FixationPinSpec, ...] = (p1,),
        min_imp_thr: float = 2.0,
        min_pin_thr: float = 2.0,
        min_canal_thr: float = 2.0,
        min_sl_thr: float = 1.0,
        min_bone_thr: Any = None,
        min_imp_clr: Any = None,
        min_pin_clr: Any = None,
        min_sl_clr: Any = None,
        min_canal_clr: Any = None,
        min_bone_eng: Any = None,
        has_collision: bool = False,
        has_unknown: bool = False,
        passed: bool = True,
        overall_status: str = "PASS",
    ) -> FixationPinClearanceReport:
        return FixationPinClearanceReport(
            pins=pins,
            items=items,
            min_pin_to_implant_mm=min_imp_thr,
            min_pin_to_pin_mm=min_pin_thr,
            min_pin_to_canal_mm=min_canal_thr,
            min_pin_to_sleeve_mm=min_sl_thr,
            min_bone_engagement_mm=min_bone_thr,
            min_implant_clearance_mm=min_imp_clr,
            min_pin_clearance_mm=min_pin_clr,
            min_sleeve_clearance_mm=min_sl_clr,
            min_canal_clearance_mm=min_canal_clr,
            min_measured_bone_engagement_mm=min_bone_eng,
            has_collision=has_collision,
            has_unknown=has_unknown,
            passed=passed,
            overall_status=overall_status,
        )

    # 1. Forged -4.0 mm collision marked PASS
    r1 = _forged_report(
        (FixationPinClearanceItem("P1", "implant", "implant_0", -4.0, 2.0, -6.0, True, "PASS", 1.0, "forged"),),
        min_imp_clr=-4.0,
    )
    # 2. Below-threshold (0.5 < 2.0) marked PASS
    r2 = _forged_report(
        (FixationPinClearanceItem("P1", "implant", "implant_0", 0.5, 2.0, -1.5, True, "PASS", 3.5, "forged"),),
        min_imp_clr=0.5,
    )
    # 3. Collision (-4.0) downgraded to BELOW_THRESHOLD (hiding has_collision)
    r3 = _forged_report(
        (FixationPinClearanceItem("P1", "implant", "implant_0", -4.0, 2.0, -6.0, False, "BELOW_THRESHOLD", 1.0, "forged"),),
        min_imp_clr=-4.0,
        has_collision=False,
        passed=False,
        overall_status="FAIL",
    )
    # 4. Forged min_implant_clearance_mm (+99.0 vs real -4.0 item)
    r4 = _forged_report(
        (FixationPinClearanceItem("P1", "implant", "implant_0", -4.0, 2.0, -6.0, False, "COLLISION", 1.0, "hit"),),
        min_imp_clr=99.0,
        has_collision=True,
        passed=False,
        overall_status="COLLISION",
    )
    # 5. Negative bone engagement (-3.0) marked PASS
    r5 = _forged_report(
        (FixationPinClearanceItem("P1", "bone_engagement", "bone_mask", -3.0, 4.0, -7.0, True, "PASS", None, "forged"),),
        min_bone_thr=4.0,
        min_bone_eng=10.0,
    )
    # 6. Mismatched item.threshold_mm (0.0 vs report min_pin_to_implant_mm=2.0)
    r6 = _forged_report(
        (FixationPinClearanceItem("P1", "implant", "implant_0", 1.0, 0.0, 1.0, True, "PASS", 4.0, "forged"),),
        min_imp_thr=2.0,
        min_imp_clr=1.0,
    )
    # 7. Forged margin_mm (999.0 != 5.0 - 2.0)
    r7 = _forged_report(
        (FixationPinClearanceItem("P1", "implant", "implant_0", 5.0, 2.0, 999.0, True, "PASS", 8.0, "forged"),),
        min_imp_clr=5.0,
    )
    # 8. Invalid pin_id: whitespace, control char, slash, backslash
    bad_pin_reports = []
    for bad_pid in ("   ", "P\x001", "P\n1", "P/1", "P\\1"):
        p_tamper = _pin("P1")
        object.__setattr__(p_tamper, "pin_id", bad_pid)
        bad_pin_reports.append(_forged_report((), pins=(p_tamper,)))
    # 9. Subclass of FixationPinClearanceReport / FixationPinClearanceItem / list instead of tuple
    class _FakeReport(FixationPinClearanceReport):
        pass

    class _FakeItem(FixationPinClearanceItem):
        pass

    base_ok = evaluate_guide_fixation_pins([p1, p2], **_std_thresholds())
    r_sub = _FakeReport(**{f.name: getattr(base_ok, f.name) for f in dataclasses.fields(FixationPinClearanceReport) if f.init})
    r_sub_item = dataclasses.replace(
        base_ok,
        items=(_FakeItem(**dataclasses.asdict(base_ok.items[0])),),
    )
    r_list_items = dataclasses.replace(base_ok, items=list(base_ok.items))  # type: ignore[arg-type]
    # 10. Self pin-to-pin pair or unknown target_id
    r_self_pin = _forged_report(
        (FixationPinClearanceItem("P1", "pin", "P1", 5.0, 2.0, 3.0, True, "PASS", 7.0, "self"),),
        pins=(p1, p2),
        min_pin_clr=5.0,
    )
    # 11. bone_engagement with non-None centerline_distance_mm
    r_bone_cdist = _forged_report(
        (FixationPinClearanceItem("P1", "bone_engagement", "bone_mask", 6.0, 4.0, 2.0, True, "PASS", 1.0, "ok"),),
        min_bone_thr=4.0,
        min_bone_eng=6.0,
    )

    for forged in (r1, r2, r3, r4, r5, r6, r7, *bad_pin_reports, r_sub, r_sub_item, r_list_items, r_self_pin, r_bone_cdist):
        with pytest.raises(GuidePipelineError):
            fixation_pin_diagnostics(forged)


def test_37_p1_2_overflow_1e200_and_1e308_never_yield_nan_pass() -> None:
    """AUDIT-V285 P1-2: 1e200 touching segments MUST detect exact -3.0 COLLISION; ±1e308 MUST fail closed."""
    pin_big = FixationPinSpec("P-BIG", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 2.0, 1e200)
    imp_big = ImplantPlan("standard", 4.0, 1e200, (-1e200, 0.0, 0.0), (1.0, 0.0, 0.0), "none")
    rep = evaluate_fixation_pin_clearances([pin_big], implants=[imp_big], **_std_thresholds(imp=1.5))
    assert rep.has_collision is True
    assert rep.passed is False
    assert rep.overall_status == "COLLISION"
    assert rep.items[0].status == "COLLISION"
    assert rep.items[0].clearance_mm == pytest.approx(-3.0, abs=1e-9)

    # ±1e308 subtraction overflows to inf -> MUST raise GuideError (NEVER PASS!)
    pin_huge = FixationPinSpec("P-HUGE", (-1e308, 0.0, 0.0), (1.0, 0.0, 0.0), 2.0, 10.0)
    imp_huge = ImplantPlan("standard", 4.0, 10.0, (1e308, 0.0, 0.0), (1.0, 0.0, 0.0), "none")
    with pytest.raises(GuideError):
        evaluate_fixation_pin_clearances([pin_huge], implants=[imp_huge], **_std_thresholds(imp=1.5))

    # Direct _classify_clearance NaN/Inf guard
    from ivn.guide import _classify_clearance

    for bad_c in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(GuideError):
            _classify_clearance("P1", "implant", "implant_0", 5.0, bad_c, 1.5)
        with pytest.raises(GuideError):
            _classify_clearance("P1", "implant", "implant_0", bad_c, 1.0, 1.5)


def test_38_p2_1_huge_int_10_pow_400_and_segment_cap_fail_closed() -> None:
    """AUDIT-V285 P2-1: 10**400 & n_segments > 512 raise GuideBodyError/GuideError/GuidePipelineError (not OverflowError)."""
    huge = 10 ** 400
    pin = _pin()

    with pytest.raises(GuideBodyError):
        build_fixation_pin_boss_mesh(pin, boss_outer_radius_mm=huge, bore_radius_mm=1.0, boss_length_mm=5.0)
    with pytest.raises(GuideBodyError):
        build_fixation_pin_boss_mesh(pin, boss_outer_radius_mm=3.5, bore_radius_mm=huge, boss_length_mm=5.0)
    with pytest.raises(GuideBodyError):
        build_fixation_pin_boss_mesh(pin, boss_outer_radius_mm=3.5, bore_radius_mm=1.0, boss_length_mm=huge)
    with pytest.raises(GuideBodyError):
        build_fixation_pin_boss_mesh(pin, boss_outer_radius_mm=3.5, bore_radius_mm=1.0, boss_length_mm=5.0, n_segments=huge)
    with pytest.raises(GuideBodyError):
        build_fixation_pin_boss_mesh(pin, boss_outer_radius_mm=3.5, bore_radius_mm=1.0, boss_length_mm=5.0, n_segments=513)

    # Boundary n_segments == 512 succeeds and remains watertight Euler == 0
    v512, f512 = build_fixation_pin_boss_mesh(
        pin, boss_outer_radius_mm=3.5, bore_radius_mm=1.0, boss_length_mm=5.0, n_segments=512
    )
    assert v512.shape == (4 * 512, 3) and f512.shape == (8 * 512, 3)
    assert mesh_topology_report(v512, f512).euler_characteristic == 0

    # 10**400 into FixationPinSpec & fixation_pin_diagnostics
    with pytest.raises(GuideError):
        _pin(diameter_mm=huge)
    with pytest.raises(GuideError):
        _pin(entry=(huge, 0.0, 0.0))  # type: ignore[arg-type]

    base_rep = evaluate_guide_fixation_pins([pin], implants=[_plan()], **_std_thresholds())
    rep_huge = copy.copy(base_rep)
    object.__setattr__(rep_huge, "min_pin_to_implant_mm", huge)
    with pytest.raises(GuidePipelineError):
        fixation_pin_diagnostics(rep_huge)


def test_39_p3_1_ultrashort_pin_inside_solid_bone_measures_exact_length() -> None:
    mask = np.ones((10, 10, 10), dtype=bool)
    aff = np.eye(4, dtype=np.float64)
    pin = FixationPinSpec("P-TINY", (5.0, 5.0, 5.0), (0.0, 0.0, 1.0), 1.0, 1e-13)
    rep = evaluate_fixation_pin_clearances(
        [pin], **_std_thresholds(), min_bone_engagement_mm=0.0, bone_mask=mask, bone_affine=aff
    )
    assert rep.bone_engagement_for_pin("P-TINY") == pytest.approx(1e-13, rel=1e-9)
