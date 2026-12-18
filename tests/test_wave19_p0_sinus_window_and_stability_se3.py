"""Wave19 regression tests: P0-1 lateral sinus window osteotomy prism (intraosseous PSAA
transected by the cut used to report PASS) and P1-1 primary-stability full-arch support
degeneracy SE(3) invariance (a rotated planar All-on-4 arch used to flip PASS -> FAIL).

Every expected value is an analytic oracle. Synthetic geometry only (not clinical validation).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import List, Sequence, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_MOD_ROOT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_MOD_ROOT) not in sys.path:
    sys.path.insert(0, str(_SLICER_MOD_ROOT))

from ivn.lateral_sinus_window_qc import (  # noqa: E402
    AntralSeptumObstacleSpec,
    LateralSinusWindowSpec,
    LateralSinusWindowThresholds,
    PsaaVesselCanalSpec,
    _segment_to_rounded_rect_dist_local,
    evaluate_lateral_sinus_window_qc,
)
from ivn.primary_stability_loading_qc import (  # noqa: E402
    ImmediateLoadingThresholds,
    SitePrimaryStabilityMeasurement,
    _has_support_area,
    evaluate_primary_stability_loading_qc,
)
from ImplantVNLib.logic.lateral_sinus_window_step import (  # noqa: E402
    _segment_to_rounded_rect_dist_local as _step_segment_dist,
    lateral_sinus_window_diagnostics,
)
from ImplantVNLib.logic.primary_stability_loading_step import (  # noqa: E402
    primary_stability_loading_diagnostics,
)

_Vec3 = Tuple[float, float, float]
_T_FAR = np.array([1000.0, -1000.0, 1000.0])


# ---------------------------------------------------------------------------
# Rigid-motion helpers
# ---------------------------------------------------------------------------


def _rx(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _random_so3(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _pt(rot: np.ndarray, trans: np.ndarray, p: Sequence[float]) -> _Vec3:
    return tuple(float(c) for c in rot @ np.asarray(p, dtype=float) + trans)


def _dir(rot: np.ndarray, d: Sequence[float]) -> _Vec3:
    return tuple(float(c) for c in rot @ np.asarray(d, dtype=float))


_POSES = [
    ("identity", np.eye(3), np.zeros(3)),
    ("identity_T", np.eye(3), _T_FAR),
    ("rx90_T", _rx(math.pi / 2), _T_FAR),
    ("ry90_T", _ry(math.pi / 2), _T_FAR),
    ("rand7_T", _random_so3(7), _T_FAR),
    ("rand19_T", _random_so3(19), _T_FAR),
]


# ---------------------------------------------------------------------------
# P0-1: lateral sinus window prism
# ---------------------------------------------------------------------------

_WALL = 4.0
_HALF_W, _HALF_H, _R = 6.0, 3.5, 2.0
_CENTER = (0.0, 0.0, 7.0)
_BUCCAL = (0.0, -1.0, 0.0)  # outward; medial (into the wall / sinus) is +Y
_SUPERIOR = (0.0, 0.0, 1.0)
_FLOOR = (0.0, 0.0, 0.0)


def _thresholds(**overrides: float) -> LateralSinusWindowThresholds:
    params = dict(
        min_window_width_mm=8.0,
        max_window_width_mm=15.0,
        min_window_height_mm=6.0,
        max_window_height_mm=10.0,
        min_corner_radius_mm=1.0,
        min_inferior_border_above_floor_mm=2.0,
        max_inferior_border_above_floor_mm=5.0,
        min_psaa_clearance_mm=1.0,
        max_safe_unmanaged_psaa_diameter_mm=2.0,
        min_septum_and_root_clearance_mm=2.0,
        max_lateral_wall_thickness_mm=5.0,
    )
    params.update(overrides)
    return LateralSinusWindowThresholds(**params)


def _window(rot: np.ndarray, trans: np.ndarray) -> LateralSinusWindowSpec:
    """12x7 mm (r=2) window on the outer buccal cortex, 4.0 mm lateral wall, inferior border 3.5 mm."""
    return LateralSinusWindowSpec(
        window_id="LSW-W19",
        center_lps=_pt(rot, trans, _CENTER),
        buccal_normal_lps=_dir(rot, _BUCCAL),
        superior_dir_lps=_dir(rot, _SUPERIOR),
        width_mm=2.0 * _HALF_W,
        height_mm=2.0 * _HALF_H,
        corner_radius_mm=_R,
        lateral_wall_thickness_mm=_WALL,
        sinus_floor_plane_point_lps=_pt(rot, trans, _FLOOR),
    )


def _psaa_at_depth(
    rot: np.ndarray,
    trans: np.ndarray,
    depth: float,
    diameter: float = 0.8,
    intraosseous: bool = True,
) -> PsaaVesselCanalSpec:
    """Mesiodistal PSAA through the window centre, ``depth`` mm medial to the outer cortex."""
    return PsaaVesselCanalSpec(
        vessel_id="PSAA-W19",
        points_lps=(_pt(rot, trans, (-20.0, depth, 7.0)), _pt(rot, trans, (20.0, depth, 7.0))),
        vessel_diameter_mm=diameter,
        is_intraosseous=intraosseous,
    )


def _far_root(rot: np.ndarray, trans: np.ndarray) -> AntralSeptumObstacleSpec:
    """Root 6 mm mesial to the window edge, inside the wall depth: clearance 6 - 1 = 5 mm."""
    return AntralSeptumObstacleSpec(
        septum_id="ROOT-W19-FAR",
        obstacle_kind="adjacent_tooth_root",
        points_lps=(_pt(rot, trans, (-12.0, 2.0, -2.0)), _pt(rot, trans, (-12.0, 2.0, 12.0))),
        safety_radius_mm=1.0,
    )


def _eval(rot, trans, vessels=(), obstacles=None, **th):
    obs = (_far_root(rot, trans),) if obstacles is None else obstacles
    return evaluate_lateral_sinus_window_qc(
        _window(rot, trans), psaa_vessels=vessels, obstacles=obs, thresholds=_thresholds(**th)
    )


@pytest.mark.parametrize("depth", [1.5, 2.0, 3.0])
@pytest.mark.parametrize("intraosseous", [True, False])
@pytest.mark.parametrize("pose", _POSES, ids=[p[0] for p in _POSES])
def test_p0_psaa_transected_inside_wall_fails_closed(depth, intraosseous, pose) -> None:
    _, rot, trans = pose
    vessel = _psaa_at_depth(rot, trans, depth, intraosseous=intraosseous)
    # Old bug: the zero-thickness patch reported distance == depth, so clearance
    # depth - 0.4 in {1.1, 1.6, 2.6} >= 1.0 -> PASS.
    planar = _segment_to_rounded_rect_dist_local((-20.0, 0.0, -depth), (20.0, 0.0, -depth), _HALF_W, _HALF_H, _R)
    assert planar == pytest.approx(depth, abs=1e-15)
    assert planar - 0.4 >= 1.0

    qc = _eval(rot, trans, vessels=(vessel,))
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.failure_reasons == ("PSAA_VESSEL_CLEARANCE_VIOLATION",)
    assert qc.min_psaa_clearance_mm is not None
    assert qc.min_psaa_clearance_mm <= 0.0
    assert qc.min_psaa_clearance_mm == pytest.approx(-0.4, abs=1e-12)

    diag = lateral_sinus_window_diagnostics(qc)
    assert diag["status"] == "FAIL"
    assert diag["blocking_reasons"] == ["PSAA_VESSEL_CLEARANCE_VIOLATION"]
    assert diag["windows"][0]["n_intraosseous_psaa_vessels"] == (1 if intraosseous else 0)


@pytest.mark.parametrize("pose", _POSES, ids=[p[0] for p in _POSES])
def test_p0_large_transected_psaa_triggers_hemorrhage_risk(pose) -> None:
    _, rot, trans = pose
    qc = _eval(rot, trans, vessels=(_psaa_at_depth(rot, trans, 2.0, diameter=2.5),))
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("PSAA_VESSEL_CLEARANCE_VIOLATION", "LARGE_PSAA_HEMORRHAGE_RISK")
    assert qc.min_psaa_clearance_mm == pytest.approx(-1.25, abs=1e-12)
    assert lateral_sinus_window_diagnostics(qc)["status"] == "FAIL"


def test_p0_medial_to_inner_cortex_exact_clearance_and_se3_drift() -> None:
    vessel_r = 0.4
    cases = [
        # (centreline depth, analytic clearance, status with min_psaa_clearance 1.0)
        (_WALL + 0.5 + vessel_r, 0.5, "FAIL"),
        (_WALL + 0.5, 0.5 - vessel_r, "FAIL"),
        (_WALL + 2.0 + vessel_r, 2.0, "PASS"),
        # Buccal (outside) surface: unchanged outer-face distance.
        (-(0.5 + vessel_r), 0.5, "FAIL"),
    ]
    for depth, expected, status in cases:
        ref = None
        for _, rot, trans in _POSES:
            qc = _eval(rot, trans, vessels=(_psaa_at_depth(rot, trans, depth),))
            assert qc.status == status
            assert qc.min_psaa_clearance_mm == pytest.approx(expected, abs=1e-12)
            if ref is None:
                ref = qc.min_psaa_clearance_mm
            assert abs(qc.min_psaa_clearance_mm - ref) < 1e-11
            assert lateral_sinus_window_diagnostics(qc)["status"] == status


@pytest.mark.parametrize(
    ("kind", "reason", "points"),
    [
        # Vertical Underwood septum 3.5 mm deep, crossing the window column.
        ("underwood_septum", "ANTRAL_SEPTUM_INTERFERENCE", ((0.0, 3.5, -2.0), (0.0, 3.5, 14.0))),
        # Root apex column under the window footprint, 3.5 mm deep in the wall.
        ("adjacent_tooth_root", "ADJACENT_ROOT_CLEARANCE_VIOLATION", ((-5.0, 3.5, -2.0), (-5.0, 3.5, 8.0))),
        # Foramen canal segment inside the wall depth and window outline.
        ("infraorbital_foramen", "INFRAORBITAL_FORAMEN_CLEARANCE_VIOLATION", ((-1.0, 3.5, 9.0), (1.0, 3.5, 9.0))),
    ],
)
@pytest.mark.parametrize("pose", _POSES, ids=[p[0] for p in _POSES])
def test_p0_obstacles_inside_wall_depth_collide(kind, reason, points, pose) -> None:
    _, rot, trans = pose
    # Old planar distance 3.5 - 0.5 = 3.0 >= 2.0 would have passed.
    obstacle = AntralSeptumObstacleSpec(
        septum_id="OBS-W19",
        obstacle_kind=kind,
        points_lps=tuple(_pt(rot, trans, p) for p in points),
        safety_radius_mm=0.5,
    )
    qc = _eval(rot, trans, obstacles=(obstacle,))
    assert qc.status == "FAIL"
    assert qc.failure_reasons == (reason,)
    metric = {
        "underwood_septum": qc.min_septum_clearance_mm,
        "adjacent_tooth_root": qc.min_root_clearance_mm,
        "infraorbital_foramen": qc.min_foramen_clearance_mm,
    }[kind]
    assert metric == pytest.approx(-0.5, abs=1e-12)
    assert lateral_sinus_window_diagnostics(qc)["status"] == "FAIL"


def _prism_dist(p: np.ndarray) -> np.ndarray:
    hx, hy = _HALF_W - _R, _HALF_H - _R
    qx = np.maximum(0.0, np.abs(p[:, 0]) - hx)
    qy = np.maximum(0.0, np.abs(p[:, 1]) - hy)
    d_xy = np.maximum(0.0, np.hypot(qx, qy) - _R)
    w = p[:, 2] - np.clip(p[:, 2], -_WALL, 0.0)
    return np.hypot(d_xy, w)


@pytest.mark.parametrize("solver", [_segment_to_rounded_rect_dist_local, _step_segment_dist])
def test_p0_prism_solver_matches_dense_ground_truth_and_faces(solver) -> None:
    # Analytic face / edge / interior oracles.
    assert solver((0.0, 0.0, 3.0), (0.0, 0.0, -8.0), _HALF_W, _HALF_H, _R, _WALL) == 0.0
    assert solver((0.0, 0.0, -6.0), (0.0, 0.0, -6.0), _HALF_W, _HALF_H, _R, _WALL) == pytest.approx(2.0, abs=1e-15)
    assert solver((10.0, 0.0, 3.0), (10.0, 0.0, -8.0), _HALF_W, _HALF_H, _R, _WALL) == pytest.approx(4.0, abs=1e-15)
    assert solver((10.0, 0.0, -6.0), (10.0, 0.0, -6.0), _HALF_W, _HALF_H, _R, _WALL) == pytest.approx(
        math.sqrt(20.0), abs=1e-14
    )
    # Default thickness keeps the legacy planar patch exactly.
    p0, p1 = (2.0, 6.5, -3.5), (8.0, 1.0, 4.0)
    assert solver(p0, p1, 5.0, 4.0, 2.0) == solver(p0, p1, 5.0, 4.0, 2.0, 0.0)

    rng = np.random.default_rng(2026)
    ts = np.linspace(0.0, 1.0, 200_001)
    for _ in range(25):
        a = rng.uniform(-12.0, 12.0, 3)
        b = rng.uniform(-12.0, 12.0, 3)
        exact = solver(tuple(a), tuple(b), _HALF_W, _HALF_H, _R, _WALL)
        brute = float(np.min(_prism_dist(a[None, :] + ts[:, None] * (b - a)[None, :])))
        assert exact <= brute + 1e-12
        assert abs(exact - brute) < 1e-6
        assert solver(tuple(b), tuple(a), _HALF_W, _HALF_H, _R, _WALL) == exact


# ---------------------------------------------------------------------------
# P1-1: primary stability full-arch support degeneracy is SE(3)-invariant
# ---------------------------------------------------------------------------

_ARCH = ((-20.0, -6.0, 0.0), (-7.0, -18.0, 0.0), (7.0, -18.0, 0.0), (20.0, -6.0, 0.0))  # 40 x 12 mm
_LINE = ((-20.0, 0.0, 0.0), (-7.0, 0.0, 0.0), (7.0, 0.0, 0.0), (20.0, 0.0, 0.0))
_SIDES = ("right", "right", "left", "left")


def _loading_thresholds() -> ImmediateLoadingThresholds:
    return ImmediateLoadingThresholds(
        min_single_site_torque_ncm=35.0,
        max_safe_torque_ncm=50.0,
        min_single_site_isq=65.0,
        min_splinted_site_torque_ncm=25.0,
        min_splinted_mean_torque_ncm=35.0,
        min_splinted_site_isq=60.0,
        min_splinted_implant_count=4,
        min_splinted_cross_arch_span_mm=20.0,
        allow_immediate_load_with_parafunction=False,
        allow_immediate_load_with_major_graft=False,
    )


def _full_arch(coords: Sequence[_Vec3]):
    sites: List[SitePrimaryStabilityMeasurement] = [
        SitePrimaryStabilityMeasurement(
            site_id=f"IMP-{i + 1}",
            platform_lps=coords[i],
            side=_SIDES[i],
            measurement_source="clinician_both",
            insertion_torque_ncm=45.0,
            isq_value=70.0,
        )
        for i in range(4)
    ]
    return evaluate_primary_stability_loading_qc(
        sites, loading_mode="splinted_full_arch", thresholds=_loading_thresholds()
    )


def _arch_poses() -> List[Tuple[str, np.ndarray, np.ndarray]]:
    poses = [
        ("identity", np.eye(3), np.zeros(3)),
        ("rx90", _rx(math.pi / 2), _T_FAR),
        ("rx89.99999999", _rx(math.radians(89.99999999)), _T_FAR),
        ("ry90", _ry(math.pi / 2), _T_FAR),
    ]
    rng = np.random.default_rng(1919)
    for k in range(30):
        trans = rng.standard_normal(3)
        trans = 1000.0 * trans / np.linalg.norm(trans)
        poses.append((f"rand{k}", _random_so3(100 + k), trans))
    return poses


@pytest.mark.parametrize("pose", _arch_poses(), ids=lambda p: p[0] if isinstance(p, tuple) else None)
def test_p1_all_on_4_arch_passes_under_every_rigid_pose(pose) -> None:
    _, rot, trans = pose
    coords = [_pt(rot, trans, p) for p in _ARCH]
    assert _has_support_area(coords) is True
    qc = _full_arch(coords)
    assert qc.status == "PASS", qc.failure_reasons
    assert "DEGENERATE_FULL_ARCH_SUPPORT" not in qc.failure_reasons
    assert qc.cross_arch_span_mm == pytest.approx(40.0, abs=1e-11)
    assert primary_stability_loading_diagnostics(qc)["overall_status"] == "PASS"


@pytest.mark.parametrize("seed", range(20))
def test_p1_collinear_implants_fail_under_random_rigid_poses(seed) -> None:
    rot = _random_so3(500 + seed)
    rng = np.random.default_rng(seed)
    trans = rng.standard_normal(3)
    trans = 1000.0 * trans / np.linalg.norm(trans)
    coords = [_pt(rot, trans, p) for p in _LINE]
    assert _has_support_area(coords) is False
    qc = _full_arch(coords)
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("DEGENERATE_FULL_ARCH_SUPPORT",)
    assert primary_stability_loading_diagnostics(qc)["overall_status"] == "FAIL"


def test_p1_support_check_is_permutation_and_scale_safe() -> None:
    arch = [_pt(_random_so3(3), _T_FAR, p) for p in _ARCH]
    line = [_pt(_random_so3(3), _T_FAR, p) for p in _LINE]
    for perm in ((0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1)):
        assert _has_support_area([arch[i] for i in perm]) is True
        assert _has_support_area([line[i] for i in perm]) is False
    huge = [tuple(1e200 * c for c in p) for p in _ARCH]
    assert _has_support_area(huge) is True
    assert _has_support_area([tuple(1e200 * c for c in p) for p in _LINE]) is False
    assert _has_support_area(arch[:2]) is False
