"""V2-90 (BSP-M8 Model Builder Pro) unit, adversarial, SE(3)-1000mm & real-case tests.

Covers:
1. ivn.print_model: ArticulatorMountSpec, DrainHoleSpec, HollowPrintReadinessQC,
   evaluate_hollow_print_readiness (flat base planarity & contact area, opposing-wall
   hollow shell thickness, suction-cup drain vent connectivity & mount non-overlap,
   articulator mount pairwise non-overlap & base-footprint edge margin).
2. ivn.tooth_isolate: IsolatedDieInsertionQC, evaluate_isolated_die_insertion_qc
   (supra-margin axial undercut area fraction excluding flat apical base, closed
   margin-loop smoothness & self-intersection / zero-edge rejection).
3. ImplantVNLib.logic.mesh_io_step: tamper-proof, PHI-free print_model_and_die_qc_summary
   (strict lab_code ^[A-Z0-9_-]{1,16}$, zero PHI echo, forged dataclass & setattr rejection,
   ESTIMATED / draft_ai / requires_doctor_confirmation=True, allow_nan=False, ReviewGraph immutable).
4. SE(3) 1000 mm invariance, UserList/deque bool & 10**400/1e200 defenses, and real_lower/real_upper smoke.
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
from dataclasses import replace
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic.mesh_io_step import (  # noqa: E402
    MeshIOStepError,
    ModelBuilderQCError,
    RESEARCH_LABEL,
    STATUS_ESTIMATED,
    print_model_and_die_qc_summary,
)
from ImplantVNLib.logic.real_sample import load_real_bundle  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate  # noqa: E402
from ivn import frames, print_model as pm, tooth_isolate as ti  # noqa: E402
from ivn.print_model import (  # noqa: E402
    ArticulatorMountSpec,
    DrainHoleSpec,
    HollowPrintReadinessQC,
    PrintModelError,
    evaluate_hollow_print_readiness,
)
from ivn.tooth_isolate import (  # noqa: E402
    IsolatedDieInsertionQC,
    ToothIsolationError,
    evaluate_isolated_die_insertion_qc,
)


# ---------------------------------------------------------------------------
# Analytic phantom & helper builders
# ---------------------------------------------------------------------------


def _box_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    invert: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    v = np.array(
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
    f = np.array(
        [
            [0, 3, 2], [0, 2, 1],  # -z bottom
            [4, 5, 6], [4, 6, 7],  # +z top
            [0, 1, 5], [0, 5, 4],  # -y front
            [2, 3, 7], [2, 7, 6],  # +y back
            [0, 4, 7], [0, 7, 3],  # -x left
            [1, 2, 6], [1, 6, 5],  # +x right
        ],
        dtype=np.int64,
    )
    if invert:
        f = f[:, [0, 2, 1]].copy()
    return v, f


def _hollow_box_mesh(
    lx: float = 40.0,
    ly: float = 30.0,
    lz: float = 20.0,
    wall_x0: float = 2.0,
    wall_x1: float = 2.0,
    wall_y0: float = 2.0,
    wall_y1: float = 2.0,
    wall_z0: float = 2.0,
    wall_z1: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed 2-shell hollow box (outward outer box + inward cavity box)."""
    vo, fo = _box_mesh(0.0, lx, 0.0, ly, 0.0, lz, invert=False)
    vi, fi = _box_mesh(wall_x0, lx - wall_x1, wall_y0, ly - wall_y1, wall_z0, lz - wall_z1, invert=True)
    v = np.vstack([vo, vi])
    f = np.vstack([fo, fi + len(vo)])
    return v, f


def _frustum_die_mesh(
    r_base: float,
    r_top: float,
    z_base: float = 0.0,
    z_top: float = 8.0,
    n_seg: int = 36,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented conical/cylindrical/flared frustum die with flat apical base."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    bot_ring = np.column_stack([r_base * np.cos(angles), r_base * np.sin(angles), np.full(n_seg, z_base)])
    top_ring = np.column_stack([r_top * np.cos(angles), r_top * np.sin(angles), np.full(n_seg, z_top)])
    c_bot = np.array([[0.0, 0.0, z_base]], dtype=np.float64)
    c_top = np.array([[0.0, 0.0, z_top]], dtype=np.float64)
    v = np.vstack([bot_ring, top_ring, c_bot, c_top])
    idx_c_bot = 2 * n_seg
    idx_c_top = 2 * n_seg + 1
    faces: List[Tuple[int, int, int]] = []
    for i in range(n_seg):
        ni = (i + 1) % n_seg
        b0, b1 = i, ni
        t0, t1 = n_seg + i, n_seg + ni
        # Side quad (outward)
        faces.append((b0, b1, t1))
        faces.append((b0, t1, t0))
        # Top cap (+z outward)
        faces.append((idx_c_top, t0, t1))
        # Bottom flat apical base (-z outward)
        faces.append((idx_c_bot, b1, b0))
    return v, np.asarray(faces, dtype=np.int64)


def _circle_loop(radius: float, z: float = 0.0, n_pts: int = 36) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(n_pts, z)])


def _rigid_1000mm(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=seed).as_matrix()
    t = rng.normal(size=3)
    t = t / np.linalg.norm(t) * 1000.0
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = t
    frames.assert_rigid(mat)
    return mat


def _apply_se3_pt(mat: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = frames.apply(mat, np.asarray(pt, dtype=np.float64).reshape(1, 3))[0]
    return (float(out[0]), float(out[1]), float(out[2]))


class _BenignSubStr(str):
    pass


class _EvilStr(str):
    def __new__(cls, base: str, rendered: str) -> "_EvilStr":
        obj = super().__new__(cls, base)
        obj._rendered = rendered
        return obj

    def __str__(self) -> str:
        return self._rendered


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
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


def _graph_snapshot(gate: WorkflowGate) -> Any:
    return (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        deepcopy(gate.graph.log),
    )


def _default_pass_print_qc() -> HollowPrintReadinessQC:
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0)
    return evaluate_hollow_print_readiness(
        v,
        f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5,
        articulator_mounts=(
            ArticulatorMountSpec("M1", (8.0, 15.0, 0.0), 3.0),
            ArticulatorMountSpec("M2", (32.0, 15.0, 0.0), 3.0),
        ),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )


def _default_pass_die_qc() -> IsolatedDieInsertionQC:
    v, f = _frustum_die_mesh(r_base=5.0, r_top=3.5, z_base=0.0, z_top=8.0, n_seg=36)
    loop = _circle_loop(5.0, z=0.0, n_pts=36)
    return evaluate_isolated_die_insertion_qc(
        v,
        f,
        draw_axis_lps=(0.0, 0.0, 1.0),
        margin_loop_lps=loop,
        max_undercut_area_fraction=0.02,
        max_margin_turn_deg=25.0,
    )


# ===========================================================================
# 1. ivn/print_model.py — Hollow Print Readiness, Drain Vents & Mounts
# ===========================================================================


def test_01_hollow_box_with_valid_drain_and_mounts_pass() -> None:
    qc = _default_pass_print_qc()
    assert type(qc) is HollowPrintReadinessQC
    assert qc.overall_status == "PASS"
    assert qc.failed_checks == ()
    assert qc.base_face_count == 2
    assert qc.base_contact_area_mm2 == pytest.approx(1200.0, abs=1e-9)
    assert qc.base_planarity_error_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.measured_min_wall_thickness_mm == pytest.approx(2.0, abs=1e-9)
    assert qc.valid_drain_hole_count == 1
    assert qc.drain_mount_overlap_count == 0
    assert qc.mount_overlap_pair_count == 0
    assert qc.min_mount_pair_clearance_mm == pytest.approx(18.0, abs=1e-9)
    assert qc.min_mount_edge_margin_measured_mm == pytest.approx(5.0, abs=1e-9)
    assert qc.status == "ESTIMATED"
    assert qc.review_status == "draft_ai"
    assert qc.requires_doctor_confirmation is True


def test_02_hollow_box_without_drain_vent_fails_suction_cup() -> None:
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0)
    qc = evaluate_hollow_print_readiness(
        v,
        f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(),
        min_drain_radius_mm=1.5,
        articulator_mounts=(),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert qc.overall_status == "FAIL"
    assert qc.suction_cup_relief_ok is False
    assert qc.valid_drain_hole_count == 0
    assert qc.failed_checks == ("suction_cup_relief",)


def test_03_solid_model_without_drain_vent_passes_when_is_hollow_false() -> None:
    v, f = _box_mesh(0.0, 40.0, 0.0, 30.0, 0.0, 20.0)
    qc = evaluate_hollow_print_readiness(
        v,
        f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=2.0,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(),
        min_drain_radius_mm=1.5,
        articulator_mounts=(),
        min_mount_edge_margin_mm=2.0,
        is_hollow=False,
    )
    assert qc.overall_status == "PASS"
    assert qc.measured_min_wall_thickness_mm == pytest.approx(20.0, abs=1e-9)
    assert qc.suction_cup_relief_ok is True


def test_04_hollow_box_thin_wall_fails() -> None:
    # Make one wall (x0) thin at 0.8 mm while others remain 2.5 mm
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0, wall_x0=0.8, wall_x1=2.5, wall_y0=2.5, wall_y1=2.5, wall_z0=2.5, wall_z1=2.5)
    qc = evaluate_hollow_print_readiness(
        v,
        f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=({"hole_id": "DRN1", "center_lps": (20.0, 15.0, 0.0), "radius_mm": 2.0},),
        min_drain_radius_mm=1.5,
        articulator_mounts=(),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert qc.measured_min_wall_thickness_mm == pytest.approx(0.8, abs=1e-9)
    assert qc.wall_thickness_ok is False
    assert qc.overall_status == "FAIL"
    assert qc.failed_checks == ("wall_thickness",)


@pytest.mark.parametrize(
    "bad_drain",
    [
        DrainHoleSpec("D_SMALL", (20.0, 15.0, 0.0), 0.8),
        DrainHoleSpec("D_OUT", (120.0, 15.0, 0.0), 2.5),
        DrainHoleSpec("D_HIGH", (20.0, 15.0, 19.5), 2.5),
        DrainHoleSpec("D_BELOW", (20.0, 15.0, -3.0), 2.5),
    ],
)
def test_05_undersized_and_floating_drain_holes_fail_suction_cup(bad_drain: DrainHoleSpec) -> None:
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0)
    qc = evaluate_hollow_print_readiness(
        v,
        f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(bad_drain,),
        min_drain_radius_mm=1.5,
        articulator_mounts=(),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert qc.valid_drain_hole_count == 0
    assert qc.suction_cup_relief_ok is False
    assert qc.overall_status == "FAIL"


def test_06_drain_hole_intersecting_articulator_mount_fails() -> None:
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0)
    # D1 intersects M1; even with a second valid drain D2, mount intersection still fails suction_cup_relief
    qc = evaluate_hollow_print_readiness(
        v,
        f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(
            DrainHoleSpec("DRN1", (10.0, 15.0, 0.0), 2.0),
            DrainHoleSpec("DRN2", (20.0, 15.0, 0.0), 2.0),
        ),
        min_drain_radius_mm=1.5,
        articulator_mounts=(ArticulatorMountSpec("M1", (8.0, 15.0, 0.0), 3.0),),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert qc.drain_mount_overlap_count == 1
    assert qc.valid_drain_hole_count == 1
    assert qc.suction_cup_relief_ok is False
    assert qc.overall_status == "FAIL"
    assert "suction_cup_relief" in qc.failed_checks


def test_07_warped_base_planarity_fail_and_small_base_contact_area_fail() -> None:
    # (a) Warped base: lift one bottom vertex by 0.5 mm (> tol 0.1 mm)
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0)
    v_warp = v.copy()
    v_warp[0, 2] = 0.5
    qc_warp = evaluate_hollow_print_readiness(
        v_warp,
        f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.0,
        min_base_contact_area_mm2=200.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5,
        articulator_mounts=(),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert qc_warp.base_planarity_error_mm == pytest.approx(0.5, abs=1e-9)
    assert qc_warp.base_planarity_ok is False
    assert qc_warp.overall_status == "FAIL"
    assert "base_planarity" in qc_warp.failed_checks

    # (b) Small base area: 12 x 10 = 120 mm^2 < min 250 mm^2
    v_sm, f_sm = _hollow_box_mesh(12.0, 10.0, 10.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0)
    qc_sm = evaluate_hollow_print_readiness(
        v_sm,
        f_sm,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=250.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (6.0, 5.0, 0.0), 1.5),),
        min_drain_radius_mm=1.0,
        articulator_mounts=(),
        min_mount_edge_margin_mm=1.0,
        is_hollow=True,
    )
    assert qc_sm.base_contact_area_mm2 == pytest.approx(120.0, abs=1e-9)
    assert qc_sm.base_contact_area_ok is False
    assert qc_sm.overall_status == "FAIL"
    assert qc_sm.failed_checks == ("base_contact_area",)


def test_08_articulator_mount_pairwise_overlap_edge_margin_and_off_base_fail() -> None:
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0)
    # (a) Overlapping mount pair (dist 5.0 <= 3.0 + 3.0)
    qc_ov = evaluate_hollow_print_readiness(
        v,
        f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (30.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5,
        articulator_mounts=(
            ArticulatorMountSpec("M1", (10.0, 15.0, 0.0), 3.0),
            ArticulatorMountSpec("M2", (15.0, 15.0, 0.0), 3.0),
        ),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert qc_ov.mount_overlap_pair_count == 1
    assert qc_ov.min_mount_pair_clearance_mm == pytest.approx(-1.0, abs=1e-9)
    assert qc_ov.mount_pairwise_non_overlap_ok is False
    assert qc_ov.overall_status == "FAIL"
    assert "mount_pairwise_non_overlap" in qc_ov.failed_checks

    # (b) Mount too close to edge (center x=4.0, r=3.0 => edge margin 1.0 < 2.0)
    qc_edge = evaluate_hollow_print_readiness(
        v,
        f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5,
        articulator_mounts=(ArticulatorMountSpec("M1", (4.0, 15.0, 0.0), 3.0),),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert qc_edge.min_mount_edge_margin_measured_mm == pytest.approx(1.0, abs=1e-9)
    assert qc_edge.mount_edge_margin_ok is False
    assert "mount_edge_margin" in qc_edge.failed_checks

    # (c) Mount floating vertically off base (z=5.0 > tol=0.1)
    qc_z = evaluate_hollow_print_readiness(
        v,
        f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5,
        articulator_mounts=(ArticulatorMountSpec("M1", (10.0, 15.0, 5.0), 3.0),),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert qc_z.mount_all_on_base is False
    assert qc_z.mount_edge_margin_ok is False


def test_09_hollow_print_model_integration_with_physical_drain_cutout() -> None:
    xs = np.linspace(-8.0, 8.0, 9)
    ys = np.linspace(-6.0, 6.0, 7)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zz = np.full_like(xx, 4.0)
    v = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    nx, ny = len(xs), len(ys)
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + j + 1
            d = i * ny + j + 1
            tris.append((a, b, c))
            tris.append((a, c, d))
    f = np.asarray(tris, dtype=np.int64)
    hm = pm.hollow_print_model(v, f, wall_mm=2.0, base_offset_mm=6.5, up_lps=[0.0, 0.0, 1.0])
    zmin = float(hm.vertices_lps[:, 2].min())
    cx, cy = float(hm.vertices_lps[:, 0].mean()), float(hm.vertices_lps[:, 1].mean())
    qc = evaluate_hollow_print_readiness(
        hm.vertices_lps,
        hm.faces,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(cx, cy, zmin),
        min_wall_thickness_mm=1.0,
        min_base_contact_area_mm2=80.0,
        max_base_planarity_tol_mm=0.30,
        drain_holes=(DrainHoleSpec("DRN1", (cx, cy, zmin), hm.drain_radius_mm),),
        min_drain_radius_mm=0.5,
        articulator_mounts=(
            ArticulatorMountSpec("M1", (cx - 5.5, cy, zmin), 1.0),
            ArticulatorMountSpec("M2", (cx + 5.5, cy, zmin), 1.0),
        ),
        min_mount_edge_margin_mm=0.5,
        is_hollow=True,
    )
    assert qc.overall_status == "PASS"
    assert qc.base_planarity_error_mm <= 0.30
    assert qc.valid_drain_hole_count == 1
    assert qc.measured_min_wall_thickness_mm >= 1.0


def test_10_print_readiness_se3_1000mm_invariance() -> None:
    v0, f0 = _hollow_box_mesh(40.0, 30.0, 20.0, 2.0, 2.5, 2.5, 2.5, 2.0, 2.5)
    base_pt0 = (0.0, 0.0, 0.0)
    normal0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d0 = DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0)
    m1_0 = ArticulatorMountSpec("M1", (8.0, 15.0, 0.0), 3.0)
    m2_0 = ArticulatorMountSpec("M2", (32.0, 15.0, 0.0), 3.0)

    ref = evaluate_hollow_print_readiness(
        v0,
        f0,
        build_plate_normal_lps=normal0,
        base_plane_point_lps=base_pt0,
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(d0,),
        min_drain_radius_mm=1.5,
        articulator_mounts=(m1_0, m2_0),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert ref.overall_status == "PASS"

    for seed in (901, 902, 903, 904, 905, 906):
        mat = _rigid_1000mm(seed)
        v_t = frames.apply(mat, v0)
        n_t = mat[:3, :3] @ normal0
        bp_t = _apply_se3_pt(mat, base_pt0)
        d_t = DrainHoleSpec("DRN1", _apply_se3_pt(mat, d0.center_lps), d0.radius_mm)
        m1_t = ArticulatorMountSpec("M1", _apply_se3_pt(mat, m1_0.center_lps), m1_0.radius_mm)
        m2_t = ArticulatorMountSpec("M2", _apply_se3_pt(mat, m2_0.center_lps), m2_0.radius_mm)
        got = evaluate_hollow_print_readiness(
            v_t,
            f0,
            build_plate_normal_lps=n_t,
            base_plane_point_lps=bp_t,
            min_wall_thickness_mm=1.5,
            min_base_contact_area_mm2=800.0,
            max_base_planarity_tol_mm=0.1,
            drain_holes=(d_t,),
            min_drain_radius_mm=1.5,
            articulator_mounts=(m1_t, m2_t),
            min_mount_edge_margin_mm=2.0,
            is_hollow=True,
        )
        assert got.overall_status == ref.overall_status
        assert got.base_face_count == ref.base_face_count
        assert got.base_contact_area_mm2 == pytest.approx(ref.base_contact_area_mm2, abs=1e-10)
        assert got.base_planarity_error_mm == pytest.approx(ref.base_planarity_error_mm, abs=1e-11)
        assert got.measured_min_wall_thickness_mm == pytest.approx(ref.measured_min_wall_thickness_mm, abs=1e-11)
        assert got.min_mount_pair_clearance_mm == pytest.approx(ref.min_mount_pair_clearance_mm, abs=1e-11)
        assert got.min_mount_edge_margin_measured_mm == pytest.approx(ref.min_mount_edge_margin_measured_mm, abs=1e-11)


@pytest.mark.parametrize(
    "bad_scalar",
    [True, False, np.bool_(True), np.bool_(False), float("nan"), float("inf"), float("-inf"), 10**400, 1e200, -1.0, "2.0", None],
)
def test_11_print_readiness_rejects_bad_scalars_and_userlist_deque_bools(bad_scalar: Any) -> None:
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0)
    kwargs: Dict[str, Any] = {
        "build_plate_normal_lps": (0.0, 0.0, 1.0),
        "base_plane_point_lps": (0.0, 0.0, 0.0),
        "min_wall_thickness_mm": 1.5,
        "min_base_contact_area_mm2": 800.0,
        "max_base_planarity_tol_mm": 0.1,
        "drain_holes": (DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),),
        "min_drain_radius_mm": 1.5,
        "articulator_mounts": (),
        "min_mount_edge_margin_mm": 2.0,
        "is_hollow": True,
    }
    for key in (
        "min_wall_thickness_mm",
        "min_base_contact_area_mm2",
        "max_base_planarity_tol_mm",
        "min_drain_radius_mm",
        "min_mount_edge_margin_mm",
    ):
        bad_kw = dict(kwargs, **{key: bad_scalar})
        with pytest.raises(PrintModelError):
            evaluate_hollow_print_readiness(v, f, **bad_kw)

    # UserList / deque bools & 10**400 in vectors, vertices, faces, specs
    v_bool_nested = UserList([deque([True, 0.0, 0.0]) if i == 0 else deque(row.tolist()) for i, row in enumerate(v)])
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v_bool_nested, f, **kwargs)

    f_bool_nested = UserList([deque([0, 1, np.bool_(True)]) if i == 0 else deque(row.tolist()) for i, row in enumerate(f)])
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v, f_bool_nested, **kwargs)

    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v, f, **dict(kwargs, build_plate_normal_lps=UserList([0.0, 0.0, True])))

    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v, f, **dict(kwargs, base_plane_point_lps=deque([10**400, 0.0, 0.0])))

    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v, f, **dict(kwargs, is_hollow=1))  # type: ignore[arg-type]

    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v.astype(str), f, **kwargs)


def test_12_print_readiness_rejects_degenerate_open_inverted_duplicate_ids_and_over_cap() -> None:
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0)
    base_kw: Dict[str, Any] = {
        "build_plate_normal_lps": (0.0, 0.0, 1.0),
        "base_plane_point_lps": (0.0, 0.0, 0.0),
        "min_wall_thickness_mm": 1.5,
        "min_base_contact_area_mm2": 800.0,
        "max_base_planarity_tol_mm": 0.1,
        "drain_holes": (DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),),
        "min_drain_radius_mm": 1.5,
        "articulator_mounts": (),
        "min_mount_edge_margin_mm": 2.0,
        "is_hollow": True,
    }
    # Empty mesh
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), **base_kw)
    # Open mesh (drop one face)
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v, f[1:], **base_kw)
    # Inverted mesh (negative signed volume)
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v, f[:, [0, 2, 1]], **base_kw)
    # Duplicate mount IDs
    m_dup = (
        ArticulatorMountSpec("M1", (8.0, 15.0, 0.0), 2.0),
        ArticulatorMountSpec("M1", (32.0, 15.0, 0.0), 2.0),
    )
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v, f, **dict(base_kw, articulator_mounts=m_dup))
    # Duplicate drain IDs
    d_dup = (
        DrainHoleSpec("DRN1", (15.0, 15.0, 0.0), 2.0),
        DrainHoleSpec("DRN1", (25.0, 15.0, 0.0), 2.0),
    )
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v, f, **dict(base_kw, drain_holes=d_dup))
    # Over-cap (> 1024) and infinite generator capped safely
    inf_mounts = (ArticulatorMountSpec(f"M{i}", (10.0, 15.0, 0.0), 1.0) for i in itertools.count())
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(v, f, **dict(base_kw, articulator_mounts=inf_mounts))


def test_13_print_readiness_mandatory_thresholds_zero_hardcoded_defaults() -> None:
    sig = inspect.signature(evaluate_hollow_print_readiness)
    for param_name in (
        "build_plate_normal_lps",
        "base_plane_point_lps",
        "min_wall_thickness_mm",
        "min_base_contact_area_mm2",
        "max_base_planarity_tol_mm",
        "min_drain_radius_mm",
        "min_mount_edge_margin_mm",
    ):
        assert sig.parameters[param_name].default is inspect.Parameter.empty


@pytest.mark.parametrize(
    ("bad_id", "secret"),
    [
        ("PatientName: Alice", "Alice"),
        ("Bệnh nhân: Trần Văn B", "Trần"),
        ("MRN: 88991", "88991"),
        ("PATIENT_01", "PATIENT_01"),
        ("0912345678", "0912345678"),
        ("/" + "Users/alice/m.stl", "alice"),
        ("C:" + "\\Patients\\Alice\\m.stl", "Alice"),
        ("~" + "/Desktop/m.stl", "Desktop"),
        ("file:" + "///tmp/secret.stl", "secret"),
        ("\\\\nas\\share\\secret.stl", "secret"),
        ("lower_id", "lower_id"),
        ("A" * 17, "A" * 17),
        ("M1\n", ""),
        ("NAN", ""),
        ("HOUNSFIELD", "HOUNSFIELD"),
        (_EvilStr("M1", "PatientName: Alice"), "Alice"),
        (_BenignSubStr("M1"), ""),
    ],
)
def test_14_mount_and_drain_ids_strict_regex_phi_and_evil_str_zero_echo(bad_id: Any, secret: str) -> None:
    with pytest.raises(PrintModelError) as exc_m:
        ArticulatorMountSpec(bad_id, (10.0, 10.0, 0.0), 2.0)
    if secret:
        assert secret not in str(exc_m.value)

    with pytest.raises(PrintModelError) as exc_d:
        DrainHoleSpec(bad_id, (10.0, 10.0, 0.0), 2.0)
    if secret:
        assert secret not in str(exc_d.value)


def test_15_hollow_print_qc_forged_subclass_and_setattr_tampering_rejected() -> None:
    qc = _default_pass_print_qc()

    # Subclass rejected
    class _ForgedQC(HollowPrintReadinessQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    forged = _ForgedQC(**qc.__dict__)
    with pytest.raises(PrintModelError):
        HollowPrintReadinessQC.validate(forged)

    # Extra attribute / shadowed validate rejected
    qc_extra = _default_pass_print_qc()
    object.__setattr__(qc_extra, "validate", lambda: None)
    with pytest.raises(PrintModelError):
        HollowPrintReadinessQC.validate(qc_extra)

    # Flipping governance or wall check rejected
    qc_tamper = _default_pass_print_qc()
    object.__setattr__(qc_tamper, "review_status", "approved")
    with pytest.raises(PrintModelError):
        HollowPrintReadinessQC.validate(qc_tamper)

    qc_wall = _default_pass_print_qc()
    object.__setattr__(qc_wall, "measured_min_wall_thickness_mm", 0.5)
    with pytest.raises(PrintModelError):
        HollowPrintReadinessQC.validate(qc_wall)


# ===========================================================================
# 2. ivn/tooth_isolate.py — Isolated Die Insertion & Margin Smoothness QC
# ===========================================================================


def test_16_conical_undercut_free_die_passes() -> None:
    qc = _default_pass_die_qc()
    assert type(qc) is IsolatedDieInsertionQC
    assert qc.overall_status == "PASS"
    assert qc.failed_checks == ()
    assert qc.undercut_face_count == 0
    assert qc.undercut_area_mm2 == 0.0
    assert qc.undercut_area_fraction == 0.0
    assert qc.undercut_ok is True
    assert qc.margin_smoothness_ok is True
    assert qc.max_margin_turn_deg_measured == pytest.approx(10.0, abs=1e-9)
    assert qc.mean_margin_turn_deg_measured == pytest.approx(10.0, abs=1e-9)
    assert qc.status == "ESTIMATED"
    assert qc.review_status == "draft_ai"
    assert qc.requires_doctor_confirmation is True


def test_17_vertical_cylinder_die_passes_zero_undercut() -> None:
    v, f = _frustum_die_mesh(r_base=5.0, r_top=5.0, z_base=0.0, z_top=8.0, n_seg=36)
    loop = _circle_loop(5.0, z=0.0, n_pts=36)
    qc = evaluate_isolated_die_insertion_qc(
        v,
        f,
        draw_axis_lps=(0.0, 0.0, 1.0),
        margin_loop_lps=loop,
        max_undercut_area_fraction=0.0,
        max_margin_turn_deg=15.0,
    )
    assert qc.undercut_face_count == 0
    assert qc.undercut_area_fraction == 0.0
    assert qc.overall_status == "PASS"


def test_18_flared_undercut_die_fails_with_exact_analytic_fraction() -> None:
    r_base, r_top, h, n_seg = 4.0, 6.0, 8.0, 48
    v, f = _frustum_die_mesh(r_base=r_base, r_top=r_top, z_base=0.0, z_top=h, n_seg=n_seg)
    loop = _circle_loop(r_base, z=0.0, n_pts=48)
    qc = evaluate_isolated_die_insertion_qc(
        v,
        f,
        draw_axis_lps=(0.0, 0.0, 1.0),
        margin_loop_lps=loop,
        max_undercut_area_fraction=0.05,
        max_margin_turn_deg=20.0,
    )
    # Exact polygonal frustum side area vs top cap area
    dtheta = 2.0 * math.pi / n_seg
    # Each side trapezoid has parallel chord bases 2*r*sin(dtheta/2) and slant height sqrt((dr*cos(dtheta/2))^2 + h^2)
    b_bot = 2.0 * r_base * math.sin(dtheta / 2.0)
    b_top = 2.0 * r_top * math.sin(dtheta / 2.0)
    dr_ap = (r_top - r_base) * math.cos(dtheta / 2.0)
    slant = math.hypot(dr_ap, h)
    expected_side = n_seg * 0.5 * (b_bot + b_top) * slant
    expected_top = n_seg * 0.5 * r_top * r_top * math.sin(dtheta)
    expected_frac = expected_side / (expected_side + expected_top)

    assert qc.undercut_area_fraction == pytest.approx(expected_frac, abs=1e-10)
    assert qc.undercut_ok is False
    assert qc.margin_smoothness_ok is True
    assert qc.overall_status == "FAIL"
    assert qc.failed_checks == ("undercut",)


def test_19_mushroom_overhang_above_margin_caught_while_apical_base_excluded() -> None:
    # Build a 2-tier mushroom: narrow stem [z=-3..4, r=3] + wider cap [z=4..8, r=5]
    # Flat apical base at z=-3 is EXCLUDED; undercut underside of cap at z=4 is CAUGHT!
    n_seg = 24
    ang = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    r0 = np.column_stack([3.0 * ca, 3.0 * sa, np.full(n_seg, -3.0)])  # apical base
    r1 = np.column_stack([3.0 * ca, 3.0 * sa, np.full(n_seg, 4.0)])   # neck top
    r2 = np.column_stack([5.0 * ca, 5.0 * sa, np.full(n_seg, 4.0)])   # overhang rim
    r3 = np.column_stack([4.5 * ca, 4.5 * sa, np.full(n_seg, 8.0)])   # occlusal rim
    c_bot = np.array([[0.0, 0.0, -3.0]])
    c_top = np.array([[0.0, 0.0, 8.0]])
    v = np.vstack([r0, r1, r2, r3, c_bot, c_top])
    ib, it = 4 * n_seg, 4 * n_seg + 1
    faces = []
    for i in range(n_seg):
        ni = (i + 1) % n_seg
        # Apical base (-z)
        faces.append((ib, ni, i))
        # Stem side
        faces.append((i, ni, n_seg + ni))
        faces.append((i, n_seg + ni, n_seg + i))
        # Flat undercut shelf at z=4 (-z outward!)
        faces.append((n_seg + i, n_seg + ni, 2 * n_seg + ni))
        faces.append((n_seg + i, 2 * n_seg + ni, 2 * n_seg + i))
        # Cap tapered side
        faces.append((2 * n_seg + i, 2 * n_seg + ni, 3 * n_seg + ni))
        faces.append((2 * n_seg + i, 3 * n_seg + ni, 3 * n_seg + i))
        # Top occlusal cap (+z)
        faces.append((it, 3 * n_seg + i, 3 * n_seg + ni))
    f = np.asarray(faces, dtype=np.int64)
    loop = _circle_loop(3.0, z=0.0, n_pts=24)

    qc = evaluate_isolated_die_insertion_qc(
        v,
        f,
        draw_axis_lps=(0.0, 0.0, 1.0),
        margin_loop_lps=loop,
        max_undercut_area_fraction=0.02,
        max_margin_turn_deg=30.0,
    )
    assert qc.undercut_face_count == 2 * n_seg  # exact underside overhang shelf
    assert qc.undercut_ok is False
    assert qc.overall_status == "FAIL"


def test_20_spiky_margin_loop_fails_smoothness() -> None:
    v, f = _frustum_die_mesh(r_base=5.0, r_top=3.5, z_base=0.0, z_top=8.0, n_seg=36)
    loop = _circle_loop(5.0, z=0.0, n_pts=36)
    # Pull vertex 0 radially outward into a sharp non-self-intersecting spike
    loop[0, 0] = 9.0
    qc = evaluate_isolated_die_insertion_qc(
        v,
        f,
        draw_axis_lps=(0.0, 0.0, 1.0),
        margin_loop_lps=loop,
        max_undercut_area_fraction=0.05,
        max_margin_turn_deg=35.0,
    )
    assert qc.undercut_ok is True
    assert qc.max_margin_turn_deg_measured > 90.0
    assert qc.margin_smoothness_ok is False
    assert qc.overall_status == "FAIL"
    assert qc.failed_checks == ("margin_smoothness",)


def test_21_self_intersecting_zero_edge_foldback_and_collinear_margin_loops_rejected() -> None:
    v, f = _frustum_die_mesh(r_base=5.0, r_top=3.5, z_base=0.0, z_top=8.0, n_seg=24)
    # Figure-8 self-intersecting loop
    fig8 = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    # Zero-edge (duplicate consecutive vertex)
    zero_edge = np.array([[5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [-5.0, 0.0, 0.0]])
    # Repeated closing point
    dup_close = np.vstack([_circle_loop(5.0, z=0.0, n_pts=12), _circle_loop(5.0, z=0.0, n_pts=12)[:1]])
    # Collinear zero-area loop
    collinear = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    # Too few vertices
    too_few = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    # Over cap (> 1024 vertices)
    over_cap = _circle_loop(5.0, z=0.0, n_pts=1025)
    # 180-deg foldback spike along the same ray
    foldback = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 5.0, 0.0]])

    for bad_loop in (fig8, zero_edge, dup_close, collinear, too_few, over_cap, foldback):
        with pytest.raises(ToothIsolationError):
            evaluate_isolated_die_insertion_qc(
                v,
                f,
                draw_axis_lps=(0.0, 0.0, 1.0),
                margin_loop_lps=bad_loop,
                max_undercut_area_fraction=0.05,
                max_margin_turn_deg=35.0,
            )


def test_22_die_qc_se3_1000mm_invariance() -> None:
    for r_base, r_top, exp_status in ((5.0, 3.5, "PASS"), (4.0, 6.0, "FAIL")):
        v0, f0 = _frustum_die_mesh(r_base=r_base, r_top=r_top, z_base=0.0, z_top=8.0, n_seg=36)
        loop0 = _circle_loop(r_base, z=0.0, n_pts=36)
        axis0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        ref = evaluate_isolated_die_insertion_qc(
            v0,
            f0,
            draw_axis_lps=axis0,
            margin_loop_lps=loop0,
            max_undercut_area_fraction=0.05,
            max_margin_turn_deg=25.0,
        )
        assert ref.overall_status == exp_status
        for seed in (911, 912, 913, 914, 915, 916):
            mat = _rigid_1000mm(seed)
            got = evaluate_isolated_die_insertion_qc(
                frames.apply(mat, v0),
                f0,
                draw_axis_lps=mat[:3, :3] @ axis0,
                margin_loop_lps=frames.apply(mat, loop0),
                max_undercut_area_fraction=0.05,
                max_margin_turn_deg=25.0,
            )
            assert got.overall_status == ref.overall_status
            assert got.undercut_face_count == ref.undercut_face_count
            assert got.undercut_area_fraction == pytest.approx(ref.undercut_area_fraction, abs=1e-11)
            assert got.evaluated_surface_area_mm2 == pytest.approx(ref.evaluated_surface_area_mm2, abs=1e-10)
            assert got.margin_length_mm == pytest.approx(ref.margin_length_mm, abs=1e-10)
            assert got.max_margin_turn_deg_measured == pytest.approx(ref.max_margin_turn_deg_measured, abs=1e-10)
            assert got.mean_margin_turn_deg_measured == pytest.approx(ref.mean_margin_turn_deg_measured, abs=1e-10)


def test_23_die_qc_rejects_bool_userlist_deque_nan_inf_10_400_1e200() -> None:
    v, f = _frustum_die_mesh(r_base=5.0, r_top=3.5, z_base=0.0, z_top=8.0, n_seg=16)
    loop = _circle_loop(5.0, z=0.0, n_pts=16)

    for bad_frac in (True, False, np.bool_(False), float("nan"), float("inf"), -0.01, 1.01, 10**400, 1e200):
        with pytest.raises(ToothIsolationError):
            evaluate_isolated_die_insertion_qc(
                v, f, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=loop,
                max_undercut_area_fraction=bad_frac, max_margin_turn_deg=35.0,
            )

    for bad_turn in (True, False, np.bool_(True), float("nan"), float("inf"), 0.0, -5.0, 180.1, 10**400, 1e200):
        with pytest.raises(ToothIsolationError):
            evaluate_isolated_die_insertion_qc(
                v, f, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=loop,
                max_undercut_area_fraction=0.05, max_margin_turn_deg=bad_turn,
            )

    # UserList/deque bool in loop, vertices, faces, draw_axis
    loop_bool = UserList([deque([True, 0.0, 0.0]) if i == 0 else deque(row.tolist()) for i, row in enumerate(loop)])
    with pytest.raises(ToothIsolationError):
        evaluate_isolated_die_insertion_qc(
            v, f, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=loop_bool,
            max_undercut_area_fraction=0.05, max_margin_turn_deg=35.0,
        )
    with pytest.raises(ToothIsolationError):
        evaluate_isolated_die_insertion_qc(
            v, f, draw_axis_lps=UserList([0.0, 0.0, np.bool_(True)]), margin_loop_lps=loop,
            max_undercut_area_fraction=0.05, max_margin_turn_deg=35.0,
        )
    with pytest.raises(ToothIsolationError):
        evaluate_isolated_die_insertion_qc(
            v, f, draw_axis_lps=(0.0, 0.0, 0.0), margin_loop_lps=loop,
            max_undercut_area_fraction=0.05, max_margin_turn_deg=35.0,
        )
    # Margin above entire die -> no faces above margin plane
    with pytest.raises(ToothIsolationError):
        evaluate_isolated_die_insertion_qc(
            v, f, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=_circle_loop(5.0, z=20.0, n_pts=16),
            max_undercut_area_fraction=0.05, max_margin_turn_deg=35.0,
        )
    # Inverted mesh -> fail closed
    with pytest.raises(ToothIsolationError):
        evaluate_isolated_die_insertion_qc(
            v, f[:, [0, 2, 1]], draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=loop,
            max_undercut_area_fraction=0.05, max_margin_turn_deg=35.0,
        )


def test_24_die_qc_mandatory_thresholds_zero_hardcoded_defaults() -> None:
    sig = inspect.signature(evaluate_isolated_die_insertion_qc)
    for param_name in ("draw_axis_lps", "margin_loop_lps", "max_undercut_area_fraction", "max_margin_turn_deg"):
        assert sig.parameters[param_name].default is inspect.Parameter.empty


def test_25_isolated_die_qc_forged_subclass_and_setattr_tampering_rejected() -> None:
    qc = _default_pass_die_qc()

    class _ForgedDie(IsolatedDieInsertionQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    forged = _ForgedDie(**qc.__dict__)
    with pytest.raises(ToothIsolationError):
        IsolatedDieInsertionQC.validate(forged)

    qc_shadow = _default_pass_die_qc()
    object.__setattr__(qc_shadow, "validate", lambda: None)
    with pytest.raises(ToothIsolationError):
        IsolatedDieInsertionQC.validate(qc_shadow)

    # Fenchel closed-curve lower bound catches forged 0.0 turn angle
    qc_zero_turn = _default_pass_die_qc()
    object.__setattr__(qc_zero_turn, "mean_margin_turn_deg_measured", 0.0)
    object.__setattr__(qc_zero_turn, "max_margin_turn_deg_measured", 0.0)
    with pytest.raises(ToothIsolationError):
        IsolatedDieInsertionQC.validate(qc_zero_turn)

    qc_gov = _default_pass_die_qc()
    object.__setattr__(qc_gov, "requires_doctor_confirmation", False)
    with pytest.raises(ToothIsolationError):
        IsolatedDieInsertionQC.validate(qc_gov)


# ===========================================================================
# 3. mesh_io_step.py — print_model_and_die_qc_summary & Governance
# ===========================================================================


def test_26_summary_combined_pass_fail_single_and_empty_unknown() -> None:
    p_pass = _default_pass_print_qc()
    d_pass = _default_pass_die_qc()

    v_box, f_box = _hollow_box_mesh(40.0, 30.0, 20.0)
    p_fail = evaluate_hollow_print_readiness(
        v_box, f_box,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(),
        min_drain_radius_mm=1.5,
        articulator_mounts=(),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    v_fl, f_fl = _frustum_die_mesh(r_base=4.0, r_top=6.0, z_base=0.0, z_top=8.0, n_seg=24)
    d_fail = evaluate_isolated_die_insertion_qc(
        v_fl, f_fl,
        draw_axis_lps=(0.0, 0.0, 1.0),
        margin_loop_lps=_circle_loop(4.0, z=0.0, n_pts=24),
        max_undercut_area_fraction=0.05,
        max_margin_turn_deg=25.0,
    )

    s_both = print_model_and_die_qc_summary(p_pass, d_pass, lab_code="LAB_VN-01")
    assert s_both["overall_status"] == "PASS"
    assert s_both["lab_code"] == "LAB_VN-01"
    assert s_both["failed_checks"] == []
    assert s_both["status"] == STATUS_ESTIMATED
    assert s_both["review_status"] == "draft_ai"
    assert s_both["requires_doctor_confirmation"] is True
    assert s_both["phi_free"] is True
    assert s_both["disclaimer"] == RESEARCH_LABEL
    _assert_all_plain_strings(s_both)
    assert json.loads(json.dumps(s_both, allow_nan=False, ensure_ascii=False)) == s_both

    s_pf = print_model_and_die_qc_summary(p_fail, d_pass, lab_code="LAB-02")
    assert s_pf["overall_status"] == "FAIL"
    assert s_pf["failed_checks"] == ["print:suction_cup_relief"]

    s_df = print_model_and_die_qc_summary(p_pass, d_fail)
    assert s_df["overall_status"] == "FAIL"
    assert s_df["lab_code"] is None
    assert s_df["failed_checks"] == ["die:undercut"]

    s_empty = print_model_and_die_qc_summary()
    assert s_empty["overall_status"] == "UNKNOWN"
    assert s_empty["print_readiness"] is None
    assert s_empty["die_insertion"] is None
    assert s_empty["review_status"] == "draft_ai"
    assert s_empty["requires_doctor_confirmation"] is True
    json.dumps(s_empty, allow_nan=False)


@pytest.mark.parametrize(
    ("bad_lab_code", "secret_tokens"),
    [
        ("PatientName: Nguyen Van A", ("Nguyen", "Van A")),
        ("PatientID: PT-12345", ("PT-12345",)),
        ("Bệnh nhân: Trần Văn B", ("Trần", "Văn B")),
        ("Họ tên: Lê Thị C", ("Lê", "Thị C")),
        ("MRN: 88991", ("88991",)),
        ("PATIENT_01", ("PATIENT_01",)),
        ("MRN_12345", ("MRN_12345",)),
        ("0912345678", ("0912345678",)),
        ("079091001234", ("079091001234",)),
        ("/" + "Users/alice/patient.stl", ("alice", "patient")),
        ("C:" + "\\Patients\\NguyenVanA\\model.stl", ("NguyenVanA", "Patients")),
        ("~" + "/Desktop/NguyenVanA/model.stl", ("NguyenVanA", "Desktop")),
        ("file:" + "///tmp/NguyenVanA/model.stl", ("NguyenVanA",)),
        ("\\\\clinic-nas\\patients\\NguyenVanA\\m.stl", ("clinic-nas", "NguyenVanA")),
        ("LAB/01-SECRET", ("01-SECRET",)),
        ("LAB\\01-SECRET", ("01-SECRET",)),
        ("lab_lowercase", ("lab_lowercase",)),
        ("A" * 17, ("A" * 17,)),
        ("", ()),
        ("LAB01\n", ()),
        ("850HU", ("850HU",)),
        ("HOUNSFIELD", ("HOUNSFIELD",)),
        ("NAN", ()),
        ("TRUE", ()),
        (_EvilStr("LAB01", "PatientName: Nguyen Van A"), ("Nguyen",)),
        (_BenignSubStr("LAB01"), ()),
        (12345, ("12345",)),
    ],
)
def test_27_summary_lab_code_rejects_phi_paths_evil_str_with_zero_echo(
    bad_lab_code: Any,
    secret_tokens: Tuple[str, ...],
) -> None:
    p_pass = _default_pass_print_qc()
    with pytest.raises((ModelBuilderQCError, MeshIOStepError, ValueError)) as exc_info:
        print_model_and_die_qc_summary(p_pass, lab_code=bad_lab_code)
    assert isinstance(exc_info.value, ModelBuilderQCError)
    assert isinstance(exc_info.value, MeshIOStepError)
    assert isinstance(exc_info.value, ValueError)
    msg = str(exc_info.value)
    for tok in secret_tokens:
        assert tok not in msg


def test_28_summary_rejects_forged_subclasses_and_non_dataclasses() -> None:
    p_pass = _default_pass_print_qc()
    d_pass = _default_pass_die_qc()

    class _SubPrint(HollowPrintReadinessQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    class _SubDie(IsolatedDieInsertionQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    for bad_p in (_SubPrint(**p_pass.__dict__), dict(p_pass.__dict__), SimpleNamespace(**p_pass.__dict__), "PASS", 1):
        with pytest.raises(ModelBuilderQCError):
            print_model_and_die_qc_summary(print_qc=bad_p)

    for bad_d in (_SubDie(**d_pass.__dict__), dict(d_pass.__dict__), SimpleNamespace(**d_pass.__dict__), "PASS", 1):
        with pytest.raises(ModelBuilderQCError):
            print_model_and_die_qc_summary(die_qc=bad_d)


def test_29_summary_rejects_object_setattr_tampered_print_qc() -> None:
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0)
    p_fail = evaluate_hollow_print_readiness(
        v, f,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(),
        min_drain_radius_mm=1.5,
        articulator_mounts=(
            ArticulatorMountSpec("M1", (10.0, 15.0, 0.0), 3.0),
            ArticulatorMountSpec("M2", (14.0, 15.0, 0.0), 3.0),
        ),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert p_fail.overall_status == "FAIL"

    # Attack 1: shadow validate & flip FAIL -> PASS
    object.__setattr__(p_fail, "overall_status", "PASS")
    object.__setattr__(p_fail, "failed_checks", ())
    object.__setattr__(p_fail, "suction_cup_relief_ok", True)
    object.__setattr__(p_fail, "mount_pairwise_non_overlap_ok", True)
    object.__setattr__(p_fail, "validate", lambda: None)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(print_qc=p_fail)

    # Attack 2: tamper child mount radius inside valid print_qc so mounts now overlap
    p_child = _default_pass_print_qc()
    object.__setattr__(p_child.articulator_mounts[0], "radius_mm", 20.0)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(print_qc=p_child)

    # Attack 3: tamper child drain radius below min_drain_radius_mm
    p_drain = _default_pass_print_qc()
    object.__setattr__(p_drain.drain_holes[0], "radius_mm", 0.1)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(print_qc=p_drain)

    # Attack 4: inject extra attribute or NaN
    p_extra = _default_pass_print_qc()
    object.__setattr__(p_extra, "injected_flag", True)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(print_qc=p_extra)

    p_nan = _default_pass_print_qc()
    object.__setattr__(p_nan, "measured_min_wall_thickness_mm", float("nan"))
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(print_qc=p_nan)


def test_30_summary_rejects_object_setattr_tampered_die_qc() -> None:
    v_fl, f_fl = _frustum_die_mesh(r_base=4.0, r_top=6.0, z_base=0.0, z_top=8.0, n_seg=24)
    d_fail = evaluate_isolated_die_insertion_qc(
        v_fl, f_fl,
        draw_axis_lps=(0.0, 0.0, 1.0),
        margin_loop_lps=_circle_loop(4.0, z=0.0, n_pts=24),
        max_undercut_area_fraction=0.05,
        max_margin_turn_deg=25.0,
    )
    assert d_fail.overall_status == "FAIL"

    object.__setattr__(d_fail, "overall_status", "PASS")
    object.__setattr__(d_fail, "failed_checks", ())
    object.__setattr__(d_fail, "undercut_ok", True)
    object.__setattr__(d_fail, "validate", lambda: None)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(die_qc=d_fail)

    d_frac = _default_pass_die_qc()
    object.__setattr__(d_frac, "undercut_area_fraction", 0.5)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(die_qc=d_frac)

    d_extra = _default_pass_die_qc()
    object.__setattr__(d_extra, "extra_attr", "bypass")
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(die_qc=d_extra)


def test_31_review_graph_100_percent_immutable_across_all_summary_calls() -> None:
    gate = WorkflowGate()
    before = _graph_snapshot(gate)

    p_pass = _default_pass_print_qc()
    d_pass = _default_pass_die_qc()
    out = print_model_and_die_qc_summary(p_pass, d_pass, lab_code="LAB-90")
    assert out["overall_status"] == "PASS"
    assert _graph_snapshot(gate) == before

    # Failing and error paths must also leave ReviewGraph untouched
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(p_pass, d_pass, lab_code="PatientName: Alice")
    assert _graph_snapshot(gate) == before
    assert gate.can_export_report() is False


def test_33_concave_u_arch_base_rejects_tongue_cutout_mount_and_accepts_arch_mounts() -> None:
    # Build a closed L/U-shaped concave horseshoe prism via a clean 2D grid of solid cells in XY extruded to [0, 12]
    # Grid cells (x in 0..4, y in 0..3) each 10x10 mm: U-shape occupies x=0 (left arm), x=4 (right arm), y=0 (anterior)
    # Concave tongue void sits at x in [10, 40], y in [10, 40]!
    solid_cells = set()
    for ix in range(5):
        solid_cells.add((ix, 0))  # anterior bridge y in [0, 10]
    for iy in range(1, 4):
        solid_cells.add((0, iy))  # left arm x in [0, 10]
        solid_cells.add((4, iy))  # right arm x in [40, 50]

    cell = 10.0
    z0, z1 = 0.0, 12.0
    vert_map: Dict[Tuple[int, int, int], int] = {}
    verts: List[Tuple[float, float, float]] = []

    def vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in vert_map:
            vert_map[key] = len(verts)
            verts.append((ix * cell, iy * cell, z0 if iz == 0 else z1))
        return vert_map[key]

    faces: List[Tuple[int, int, int]] = []
    for (ix, iy) in sorted(solid_cells):
        # Bottom (-z)
        b00, b10, b11, b01 = vid(ix, iy, 0), vid(ix + 1, iy, 0), vid(ix + 1, iy + 1, 0), vid(ix, iy + 1, 0)
        t00, t10, t11, t01 = vid(ix, iy, 1), vid(ix + 1, iy, 1), vid(ix + 1, iy + 1, 1), vid(ix, iy + 1, 1)
        faces.append((b00, b01, b11))
        faces.append((b00, b11, b10))
        # Top (+z)
        faces.append((t00, t10, t11))
        faces.append((t00, t11, t01))
        # Side faces only where neighbor is empty
        if (ix - 1, iy) not in solid_cells:
            faces.append((b00, t00, t01))
            faces.append((b00, t01, b01))
        if (ix + 1, iy) not in solid_cells:
            faces.append((b10, b11, t11))
            faces.append((b10, t11, t10))
        if (ix, iy - 1) not in solid_cells:
            faces.append((b00, b10, t10))
            faces.append((b00, t10, t00))
        if (ix, iy + 1) not in solid_cells:
            faces.append((b01, t01, t11))
            faces.append((b01, t11, b11))

    v_u = np.asarray(verts, dtype=np.float64)
    f_u = np.asarray(faces, dtype=np.int64)

    # Mounts cleanly inside left/right posterior heels on solid U-arch -> PASS (base area = 11 cells * 100 = 1100 mm^2)
    qc_ok = evaluate_hollow_print_readiness(
        v_u,
        f_u,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=2.0,
        min_base_contact_area_mm2=1000.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(),
        min_drain_radius_mm=1.5,
        articulator_mounts=(
            ArticulatorMountSpec("M_L", (5.0, 25.0, 0.0), 2.0),
            ArticulatorMountSpec("M_R", (45.0, 25.0, 0.0), 2.0),
        ),
        min_mount_edge_margin_mm=2.5,
        is_hollow=False,
    )
    assert qc_ok.overall_status == "PASS"
    assert qc_ok.mount_all_on_base is True
    assert qc_ok.base_contact_area_mm2 == pytest.approx(1100.0, abs=1e-9)
    assert qc_ok.min_mount_edge_margin_measured_mm == pytest.approx(3.0, abs=1e-9)

    # Solid U-arch claiming is_hollow=True without an enclosed cavity -> PrintModelError (P1-1d)
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(
            v_u,
            f_u,
            build_plate_normal_lps=(0.0, 0.0, 1.0),
            base_plane_point_lps=(0.0, 0.0, 0.0),
            min_wall_thickness_mm=2.0,
            min_base_contact_area_mm2=1000.0,
            max_base_planarity_tol_mm=0.1,
            drain_holes=(DrainHoleSpec("DRN1", (25.0, 5.0, 0.0), 2.0),),
            min_drain_radius_mm=1.5,
            articulator_mounts=(),
            min_mount_edge_margin_mm=1.0,
            is_hollow=True,
        )

    # Mount placed inside concave tongue cutout (25, 25, 0) — inside convex hull, OUTSIDE actual horseshoe base -> FAIL!
    qc_void = evaluate_hollow_print_readiness(
        v_u,
        f_u,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=2.0,
        min_base_contact_area_mm2=1000.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(),
        min_drain_radius_mm=1.5,
        articulator_mounts=(ArticulatorMountSpec("M_VOID", (25.0, 25.0, 0.0), 2.0),),
        min_mount_edge_margin_mm=1.0,
        is_hollow=False,
    )
    assert qc_void.mount_all_on_base is False
    assert qc_void.mount_edge_margin_ok is False
    assert qc_void.min_mount_edge_margin_measured_mm is not None
    assert qc_void.min_mount_edge_margin_measured_mm < 0.0
    assert qc_void.overall_status == "FAIL"


# ===========================================================================
# 4. Real Cases (real_lower & real_upper) Integration & SE(3) 1000 mm Smoke
# ===========================================================================


def _extract_real_tooth_seed_and_mask(bundle_dir: Path, jaw: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    bundle = load_real_bundle(bundle_dir)
    seg = np.load(bundle_dir / "seg.npz")
    key = "mask__lower_teeth" if jaw == "lower" else "mask__upper_teeth"
    mask = np.asarray(seg[key], dtype=bool)
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    labeled, _ = ndi.label(mask)
    slices = ndi.find_objects(labeled)
    best_single = None
    best_single_sz = 0
    best_fused = None
    best_fused_sz = 0
    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        if any(s.start == 0 or s.stop == n for s, n in zip(sl, mask.shape)):
            continue
        sz = int(np.count_nonzero(labeled[sl] == cid))
        if 200 <= sz <= 25000 and sz > best_single_sz:
            best_single_sz = sz
            best_single = (labeled == cid)
        elif sz > 25000 and (best_fused is None or sz < best_fused_sz):
            best_fused_sz = sz
            best_fused = (labeled == cid)

    if best_single is not None:
        coords = np.argwhere(best_single)
        kji = coords[len(coords) // 2]
        seed_lps = frames.apply(affine, np.array([[float(kji[2]), float(kji[1]), float(kji[0])]]))[0]
        return best_single, affine, seed_lps

    assert best_fused is not None
    coords = np.argwhere(best_fused)
    pts_lps = frames.apply(affine, coords[:, ::-1].astype(np.float64))
    center = pts_lps.mean(axis=0)
    _, _, vh = np.linalg.svd(pts_lps - center, full_matrices=False)
    order = np.argsort((pts_lps - center) @ vh[0])
    i0 = order[int(0.10 * len(order))]
    i1 = order[int(0.35 * len(order))]
    seeds = np.vstack([pts_lps[i0], pts_lps[i1]])
    return best_fused, affine, seeds


@pytest.mark.parametrize(
    ("case_key", "jaw", "fdi", "lab_code"),
    [
        ("real_lower", "lower", 46, "LAB-LOW90"),
        ("real_upper", "upper", 16, "LAB-UPP90"),
    ],
)
def test_32_real_lower_and_real_upper_die_and_print_qc_se3_smoke(
    case_key: str,
    jaw: str,
    fdi: int,
    lab_code: str,
) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available")

    case_dir = bundle_root / case_key
    tooth_mask, affine, seed_lps = _extract_real_tooth_seed_and_mask(case_dir, jaw)
    iso = ti.isolate_tooth(
        labels=tooth_mask,
        affine_lps_mm=affine,
        seed_lps=seed_lps,
        target_fdi=fdi,
        jaw=jaw,
    )
    assert iso.n_components == 1
    assert iso.euler_characteristic == 2

    # Build a smooth closed cervical margin loop around the isolated tooth's neck/mid-axis in CBCT_LPS
    axis = np.asarray(iso.axis_lps, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    origin = np.asarray(iso.neck_lps if iso.neck_lps is not None else 0.5 * (iso.apex_lps + iso.crown_tip_lps), dtype=np.float64)
    u_ax, v_ax = ti._plane_basis(axis)
    rel = iso.vertices_lps - origin[None, :]
    rad = float(np.percentile(np.hypot(rel @ u_ax, rel @ v_ax), 75.0))
    angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    margin_loop = origin[None, :] + rad * (np.cos(angles)[:, None] * u_ax[None, :] + np.sin(angles)[:, None] * v_ax[None, :])

    die_qc = evaluate_isolated_die_insertion_qc(
        iso.vertices_lps,
        iso.faces,
        draw_axis_lps=axis,
        margin_loop_lps=margin_loop,
        max_undercut_area_fraction=0.60,
        max_margin_turn_deg=25.0,
    )
    assert math.isfinite(die_qc.undercut_area_fraction)
    assert 0.0 <= die_qc.undercut_area_fraction <= 1.0
    assert die_qc.margin_smoothness_ok is True

    # Verify SE(3) 1000 mm invariance on the real isolated tooth die
    mat = _rigid_1000mm(932 if jaw == "lower" else 933)
    die_qc_se3 = evaluate_isolated_die_insertion_qc(
        frames.apply(mat, iso.vertices_lps),
        iso.faces,
        draw_axis_lps=mat[:3, :3] @ axis,
        margin_loop_lps=frames.apply(mat, margin_loop),
        max_undercut_area_fraction=0.60,
        max_margin_turn_deg=25.0,
    )
    assert die_qc_se3.overall_status == die_qc.overall_status
    assert die_qc_se3.undercut_area_fraction == pytest.approx(die_qc.undercut_area_fraction, abs=1e-10)
    assert die_qc_se3.max_margin_turn_deg_measured == pytest.approx(die_qc.max_margin_turn_deg_measured, abs=1e-10)

    # Also build a print-base box anchored in this real case's CBCT_LPS frame & verify combined summary
    bundle = load_real_bundle(case_dir)
    scan_mesh = bundle.meshes[0]
    scan_center = np.median(scan_mesh.vertices_lps, axis=0)
    v_box, f_box = _hollow_box_mesh(40.0, 30.0, 20.0)
    v_box_lps = v_box + scan_center[None, :]
    bp = (float(scan_center[0]), float(scan_center[1]), float(scan_center[2]))
    print_qc = evaluate_hollow_print_readiness(
        v_box_lps,
        f_box,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=bp,
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (bp[0] + 20.0, bp[1] + 15.0, bp[2]), 2.0),),
        min_drain_radius_mm=1.5,
        articulator_mounts=(
            ArticulatorMountSpec("M1", (bp[0] + 8.0, bp[1] + 15.0, bp[2]), 3.0),
            ArticulatorMountSpec("M2", (bp[0] + 32.0, bp[1] + 15.0, bp[2]), 3.0),
        ),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert print_qc.overall_status == "PASS"

    gate = WorkflowGate()
    before = _graph_snapshot(gate)
    summary = print_model_and_die_qc_summary(print_qc, die_qc, lab_code=lab_code)
    assert summary["lab_code"] == lab_code
    assert summary["status"] == STATUS_ESTIMATED
    assert summary["review_status"] == "draft_ai"
    assert summary["requires_doctor_confirmation"] is True
    assert summary["phi_free"] is True
    assert _graph_snapshot(gate) == before
    json.dumps(summary, allow_nan=False, ensure_ascii=False)


# ===========================================================================
# 5. AUDIT-V290 R2 Regressions (100% closure of P1-1..P1-4, P2-1..P2-3, P3-1..P3-2)
# ===========================================================================


def _subdivided_top_dimple_hollow_box(dimple_angle_deg: float, min_wall_mm: float = 0.30) -> Tuple[np.ndarray, np.ndarray]:
    """20x15x10 outer box (2.0 mm nominal wall) with a subdivided top-face dimple of given slope reaching min_wall_mm."""
    lx, ly, lz, w = 20.0, 15.0, 10.0, 2.0
    depth = w - min_wall_mm
    radius = depth / math.tan(math.radians(dimple_angle_deg))
    nx, ny = 41, 31
    xs = np.linspace(0.0, lx, nx)
    ys = np.linspace(0.0, ly, ny)
    cx, cy = 0.5 * lx, 0.5 * ly
    verts: List[Tuple[float, float, float]] = []
    for x in xs:
        for y in ys:
            r = math.hypot(x - cx, y - cy)
            z = lz - max(0.0, depth * (1.0 - r / radius))
            verts.append((float(x), float(y), float(z)))
    b0 = len(verts)
    verts.extend([(0.0, 0.0, 0.0), (lx, 0.0, 0.0), (lx, ly, 0.0), (0.0, ly, 0.0)])

    def tid(ix: int, iy: int) -> int:
        return ix * ny + iy

    faces: List[Tuple[int, int, int]] = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            a, b, c, d = tid(ix, iy), tid(ix + 1, iy), tid(ix + 1, iy + 1), tid(ix, iy + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))
    faces.append((b0, b0 + 3, b0 + 2))
    faces.append((b0, b0 + 2, b0 + 1))
    for ix in range(nx - 1):
        faces.append((b0, tid(ix + 1, 0), tid(ix, 0)))
    faces.append((b0, b0 + 1, tid(nx - 1, 0)))
    for iy in range(ny - 1):
        faces.append((b0 + 1, tid(nx - 1, iy + 1), tid(nx - 1, iy)))
    faces.append((b0 + 1, b0 + 2, tid(nx - 1, ny - 1)))
    for ix in range(nx - 1, 0, -1):
        faces.append((b0 + 2, tid(ix - 1, ny - 1), tid(ix, ny - 1)))
    faces.append((b0 + 2, b0 + 3, tid(0, ny - 1)))
    for iy in range(ny - 1, 0, -1):
        faces.append((b0 + 3, tid(0, iy - 1), tid(0, iy)))
    faces.append((b0 + 3, b0, tid(0, 0)))

    vo = np.asarray(verts, dtype=np.float64)
    fo = np.asarray(faces, dtype=np.int64)
    vi, fi = _box_mesh(w, lx - w, w, ly - w, w, lz - w, invert=True)
    return np.vstack([vo, vi]), np.vstack([fo, fi + len(vo)])


def test_34_r2_p1_1_dimple_65deg_and_45deg_pyramid_wall_blind_spot_closed() -> None:
    # (a) 65-deg dimple on subdivided 20x15x10 wall reaching 0.30 mm -> caught accurately!
    v65, f65 = _subdivided_top_dimple_hollow_box(65.0, min_wall_mm=0.30)
    qc65 = evaluate_hollow_print_readiness(
        v65,
        f65,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=200.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (10.0, 7.5, 0.0), 1.5),),
        min_drain_radius_mm=1.0,
        articulator_mounts=(),
        min_mount_edge_margin_mm=1.0,
        is_hollow=True,
    )
    assert qc65.measured_min_wall_thickness_mm == pytest.approx(0.30, abs=1e-9)
    assert qc65.wall_thickness_ok is False
    assert qc65.overall_status == "FAIL"
    assert "wall_thickness" in qc65.failed_checks

    # (b) 45-deg pyramid dimple on coarse 40x30x20 wall reaching exact 0.30 mm -> exact 0.30 mm FAIL!
    vo, fo = _box_mesh(0.0, 40.0, 0.0, 30.0, 0.0, 20.0, invert=False)
    v_dimp = np.vstack([vo, [[20.0, 15.0, 18.30]]])
    apex = len(vo)
    fo_dimp = np.vstack([fo[:2], fo[4:], [[4, 5, apex], [5, 6, apex], [6, 7, apex], [7, 4, apex]]])
    vi, fi = _box_mesh(2.0, 38.0, 2.0, 28.0, 2.0, 18.0, invert=True)
    v45 = np.vstack([v_dimp, vi])
    f45 = np.vstack([fo_dimp, fi + len(v_dimp)])

    qc45 = evaluate_hollow_print_readiness(
        v45,
        f45,
        build_plate_normal_lps=(0.0, 0.0, 1.0),
        base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5,
        articulator_mounts=(),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert qc45.measured_min_wall_thickness_mm == pytest.approx(0.30, abs=1e-9)
    assert qc45.wall_thickness_ok is False
    assert qc45.overall_status == "FAIL"

    # SE(3) 1000 mm invariance on dimple wall thickness
    mat = _rigid_1000mm(934)
    qc45_se3 = evaluate_hollow_print_readiness(
        frames.apply(mat, v45),
        f45,
        build_plate_normal_lps=mat[:3, :3] @ np.array([0.0, 0.0, 1.0]),
        base_plane_point_lps=_apply_se3_pt(mat, (0.0, 0.0, 0.0)),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=800.0,
        max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", _apply_se3_pt(mat, (20.0, 15.0, 0.0)), 2.0),),
        min_drain_radius_mm=1.5,
        articulator_mounts=(),
        min_mount_edge_margin_mm=2.0,
        is_hollow=True,
    )
    assert qc45_se3.measured_min_wall_thickness_mm == pytest.approx(0.30, abs=1e-9)
    assert qc45_se3.overall_status == "FAIL"


def test_35_r2_p1_1_punctured_double_outward_and_solid_claiming_hollow_rejected() -> None:
    kw: Dict[str, Any] = {
        "build_plate_normal_lps": (0.0, 0.0, 1.0),
        "base_plane_point_lps": (0.0, 0.0, 0.0),
        "min_wall_thickness_mm": 1.5,
        "min_base_contact_area_mm2": 800.0,
        "max_base_planarity_tol_mm": 0.1,
        "drain_holes": (DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),),
        "min_drain_radius_mm": 1.5,
        "articulator_mounts": (),
        "min_mount_edge_margin_mm": 2.0,
        "is_hollow": True,
    }
    vo, fo = _box_mesh(0.0, 40.0, 0.0, 30.0, 0.0, 20.0, invert=False)
    # (a) Punctured hollow shell (cavity protrudes -1.0 mm outside x=0) -> PrintModelError
    vi_p, fi_p = _box_mesh(-1.0, 38.0, 2.0, 28.0, 2.0, 18.0, invert=True)
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(np.vstack([vo, vi_p]), np.vstack([fo, fi_p + len(vo)]), **kw)

    # (b) Non-inverted inner cavity (double outward orientation, 0.20 mm wall) -> PrintModelError
    vi_out, fi_out = _box_mesh(0.20, 39.80, 0.20, 29.80, 0.20, 19.80, invert=False)
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(np.vstack([vo, vi_out]), np.vstack([fo, fi_out + len(vo)]), **kw)

    # (c) Solid 40x30x20 box claiming is_hollow=True -> PrintModelError
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(vo, fo, **kw)


def _hollow_box_with_physical_blind_pocket() -> Tuple[np.ndarray, np.ndarray]:
    """40x30x20 hollow box (3.0 mm base wall) with a physical 1.5 mm deep blind pocket at [18,22]x[13,17]x[0,1.5]."""
    xs = [0.0, 18.0, 22.0, 40.0]
    ys = [0.0, 13.0, 17.0, 30.0]
    verts: List[List[float]] = []
    for y in ys:
        for x in xs:
            verts.append([x, y, 0.0])
    verts.extend([[18.0, 13.0, 1.5], [22.0, 13.0, 1.5], [22.0, 17.0, 1.5], [18.0, 17.0, 1.5]])
    verts.extend([[0.0, 0.0, 20.0], [40.0, 0.0, 20.0], [40.0, 30.0, 20.0], [0.0, 30.0, 20.0]])

    def g(ix: int, iy: int) -> int:
        return iy * 4 + ix

    faces: List[List[int]] = []
    for iy in range(3):
        for ix in range(3):
            if ix == 1 and iy == 1:
                continue
            a, b, c, d = g(ix, iy), g(ix + 1, iy), g(ix + 1, iy + 1), g(ix, iy + 1)
            faces.append([a, d, c])
            faces.append([a, c, b])
    faces.extend([[16, 19, 18], [16, 18, 17]])
    b0, b1, b2, b3 = g(1, 1), g(2, 1), g(2, 2), g(1, 2)
    t0, t1, t2, t3 = 16, 17, 18, 19
    faces.extend([[b0, t1, b1], [b0, t0, t1], [b1, t2, b2], [b1, t1, t2], [b2, t3, b3], [b2, t2, t3], [b3, t0, b0], [b3, t3, t0]])
    faces.extend([[g(0, 0), g(1, 0), 20], [g(1, 0), g(2, 0), 20], [g(2, 0), g(3, 0), 21], [g(2, 0), 21, 20]])
    faces.extend([[g(3, 0), g(3, 1), 21], [g(3, 1), g(3, 2), 21], [g(3, 2), g(3, 3), 22], [g(3, 2), 22, 21]])
    faces.extend([[g(3, 3), g(2, 3), 22], [g(2, 3), g(1, 3), 22], [g(1, 3), g(0, 3), 23], [g(1, 3), 23, 22]])
    faces.extend([[g(0, 3), g(0, 2), 23], [g(0, 2), g(0, 1), 23], [g(0, 1), g(0, 0), 20], [g(0, 1), 20, 23]])
    faces.extend([[20, 21, 22], [20, 22, 23]])
    vo = np.asarray(verts, dtype=np.float64)
    fo = np.asarray(faces, dtype=np.int64)
    vi, fi = _box_mesh(3.0, 37.0, 3.0, 27.0, 3.0, 17.0, invert=True)
    return np.vstack([vo, vi]), np.vstack([fo, fi + len(vo)])


def test_36_r2_p1_2_drain_connectivity_rejects_floating_and_blind_pockets_accepts_flared_wall() -> None:
    vh, fh = _hollow_box_mesh(40.0, 30.0, 20.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0)
    # (a) Floating mid-air drain inside hollow cavity (20, 15, 9.5) -> FAIL
    qc_flt = evaluate_hollow_print_readiness(
        vh, fh, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN_AIR", (20.0, 15.0, 9.5), 2.0),), min_drain_radius_mm=1.5,
        articulator_mounts=(), min_mount_edge_margin_mm=2.0, is_hollow=True,
    )
    assert qc_flt.valid_drain_hole_count == 0
    assert qc_flt.suction_cup_relief_ok is False
    assert qc_flt.overall_status == "FAIL"

    # (b) Sealed 1.5 mm blind bore (depth_mm=1.5) in a 3.0 mm base wall -> FAIL
    qc_blind_spec = evaluate_hollow_print_readiness(
        vh, fh, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN_BLD", (20.0, 15.0, 0.0), 2.0, axis_lps=(0.0, 0.0, 1.0), depth_mm=1.5),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=2.0, is_hollow=True,
    )
    assert qc_blind_spec.valid_drain_hole_count == 0
    assert qc_blind_spec.overall_status == "FAIL"

    # (c) Physical 1.5 mm recessed blind pocket in 3.0 mm base (depth_mm=None) at mouth, mid, and ceiling -> FAIL!
    vbp, fbp = _hollow_box_with_physical_blind_pocket()
    for z_try in (0.0, 0.75, 1.5):
        qc_bp = evaluate_hollow_print_readiness(
            vbp, fbp, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
            min_wall_thickness_mm=1.0, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=2.0,
            drain_holes=(DrainHoleSpec("DRN_PKT", (20.0, 15.0, z_try), 2.0),), min_drain_radius_mm=1.5,
            articulator_mounts=(), min_mount_edge_margin_mm=2.0, is_hollow=True,
        )
        assert qc_bp.valid_drain_hole_count == 0
        assert qc_bp.suction_cup_relief_ok is False
        assert qc_bp.overall_status == "FAIL"

    # (d) Valid drain on outwardly flared side wall (41, 15, 4) -> PASS (and SE(3) 1000 mm invariant!)
    vo_f, fo_f = _box_mesh(0.0, 40.0, 0.0, 30.0, 0.0, 20.0, invert=False)
    vo_f[5, 0] = 45.0
    vo_f[6, 0] = 45.0
    vi_f, fi_f = _box_mesh(2.0, 38.0, 2.0, 28.0, 2.0, 18.0, invert=True)
    vi_f[1, 0] = 38.5
    vi_f[2, 0] = 38.5
    vi_f[5, 0] = 42.5
    vi_f[6, 0] = 42.5
    v_fl = np.vstack([vo_f, vi_f])
    f_fl = np.vstack([fo_f, fi_f + len(vo_f)])
    qc_fl = evaluate_hollow_print_readiness(
        v_fl, f_fl, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN_FLR", (41.0, 15.0, 4.0), 2.0),), min_drain_radius_mm=1.5,
        articulator_mounts=(), min_mount_edge_margin_mm=2.0, is_hollow=True,
    )
    assert qc_fl.valid_drain_hole_count == 1
    assert qc_fl.overall_status == "PASS"

    mat = _rigid_1000mm(936)
    qc_fl_se3 = evaluate_hollow_print_readiness(
        frames.apply(mat, v_fl), f_fl, build_plate_normal_lps=mat[:3, :3] @ np.array([0.0, 0.0, 1.0]),
        base_plane_point_lps=_apply_se3_pt(mat, (0.0, 0.0, 0.0)),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN_FLR", _apply_se3_pt(mat, (41.0, 15.0, 4.0)), 2.0),), min_drain_radius_mm=1.5,
        articulator_mounts=(), min_mount_edge_margin_mm=2.0, is_hollow=True,
    )
    assert qc_fl_se3.valid_drain_hole_count == 1
    assert qc_fl_se3.overall_status == "PASS"


def _make_3d_margin_die(
    z_margin_fn: Any,
    *,
    undercut_pocket: bool = False,
    ditched_root: bool = False,
    n_seg: int = 48,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    zm = z_margin_fn(ang)
    rings = [np.column_stack([4.2 * ca, 4.2 * sa, np.full(n_seg, -4.0)])]
    if ditched_root:
        rings.append(np.column_stack([4.2 * ca, 4.2 * sa, zm - 0.8]))
    rings.append(np.column_stack([5.0 * ca, 5.0 * sa, zm]))
    if undercut_pocket:
        r_mid = np.where(np.abs(ang - np.pi / 2.0) < 0.4, 5.8, 4.7)
        rings.append(np.column_stack([r_mid * ca, r_mid * sa, zm + 1.2]))
    rings.append(np.column_stack([3.5 * ca, 3.5 * sa, np.full(n_seg, 8.0)]))
    c_bot = np.array([[0.0, 0.0, -4.0]])
    c_top = np.array([[0.0, 0.0, 8.0]])
    v = np.vstack(rings + [c_bot, c_top])
    n_rings = len(rings)
    ib, it = n_rings * n_seg, n_rings * n_seg + 1
    faces: List[Tuple[int, int, int]] = []
    for r in range(n_rings - 1):
        for i in range(n_seg):
            ni = (i + 1) % n_seg
            a, b = r * n_seg + i, r * n_seg + ni
            c, d = (r + 1) * n_seg + ni, (r + 1) * n_seg + i
            faces.append((a, b, c))
            faces.append((a, c, d))
    for i in range(n_seg):
        ni = (i + 1) % n_seg
        faces.append((ib, ni, i))
        faces.append((it, (n_rings - 1) * n_seg + i, (n_rings - 1) * n_seg + ni))
    loop = np.column_stack([5.0 * ca, 5.0 * sa, zm])
    return v, np.asarray(faces, dtype=np.int64), loop


def test_37_r2_p1_3_scalloped_tilted_margins_disjoint_loop_and_float32_base() -> None:
    # (a) Scalloped z_m = 2*cos(2*theta) with supra-margin undercut pocket above trough (z in [-2.0,-0.8]) -> FAIL
    vp, fp, lp = _make_3d_margin_die(lambda th: 2.0 * np.cos(2.0 * th), undercut_pocket=True)
    qcp = evaluate_isolated_die_insertion_qc(
        vp, fp, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=lp,
        max_undercut_area_fraction=0.01, max_margin_turn_deg=35.0,
    )
    assert qcp.undercut_face_count > 0
    assert qcp.undercut_ok is False
    assert qcp.overall_status == "FAIL"

    # (b1) Scalloped z_m = 2*cos(2*theta) undercut-free crown + ditched root collar (z_m - 0.8) -> 0% PASS
    vd1, fd1, ld1 = _make_3d_margin_die(lambda th: 2.0 * np.cos(2.0 * th), ditched_root=True)
    qcd1 = evaluate_isolated_die_insertion_qc(
        vd1, fd1, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=ld1,
        max_undercut_area_fraction=0.01, max_margin_turn_deg=35.0,
    )
    assert qcd1.undercut_face_count == 0
    assert qcd1.undercut_area_fraction == 0.0
    assert qcd1.overall_status == "PASS"

    # (b2) 20-deg tilted planar margin undercut-free crown + ditched root collar -> 0% PASS
    vd2, fd2, ld2 = _make_3d_margin_die(lambda th: 5.0 * np.cos(th) * math.tan(math.radians(20.0)), ditched_root=True)
    qcd2 = evaluate_isolated_die_insertion_qc(
        vd2, fd2, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=ld2,
        max_undercut_area_fraction=0.01, max_margin_turn_deg=35.0,
    )
    assert qcd2.undercut_face_count == 0
    assert qcd2.overall_status == "PASS"

    # (a2) Disjoint margin loop 500 mm away -> ToothIsolationError
    with pytest.raises(ToothIsolationError):
        evaluate_isolated_die_insertion_qc(
            vd1, fd1, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=ld1 + np.array([500.0, 0.0, 0.0]),
            max_undercut_area_fraction=0.05, max_margin_turn_deg=35.0,
        )

    # (c) 0.01-deg tilted apical base AND float32 STL rotated undercut-free cone at SE(3) 1000mm -> 0% PASS
    v_cone, f_cone = _frustum_die_mesh(r_base=5.0, r_top=3.5, z_base=0.0, z_top=8.0, n_seg=36)
    loop_cone = _circle_loop(5.0, z=0.0, n_pts=36)
    v_tilt = v_cone.copy()
    v_tilt[:36, 2] += v_tilt[:36, 0] * math.tan(math.radians(0.01))
    qc_tilt = evaluate_isolated_die_insertion_qc(
        v_tilt, f_cone, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=loop_cone,
        max_undercut_area_fraction=0.0, max_margin_turn_deg=20.0,
    )
    assert qc_tilt.undercut_face_count == 0
    assert qc_tilt.overall_status == "PASS"

    mat = _rigid_1000mm(937)
    v_f32 = frames.apply(mat, v_cone).astype(np.float32).astype(np.float64)
    loop_f32 = frames.apply(mat, loop_cone).astype(np.float32).astype(np.float64)
    qc_f32 = evaluate_isolated_die_insertion_qc(
        v_f32, f_cone, draw_axis_lps=mat[:3, :3] @ np.array([0.0, 0.0, 1.0]), margin_loop_lps=loop_f32,
        max_undercut_area_fraction=0.0, max_margin_turn_deg=20.0,
    )
    assert qc_f32.undercut_face_count == 0
    assert qc_f32.overall_status == "PASS"


@pytest.mark.parametrize(
    "bypass_payload",
    [
        "HU_CALIBRATED",
        "HU_1200",
        "HU-800",
        "CBCT_HU",
        "BONE_HU",
        "HU_VALUE",
        "PATIENTNAME",
        "PATIENTID",
        "LAB-PATIENTNAME",
        "LAB_PATIENTID",
        "MRNABC",
        "BN_12345",
        "BN-NGUYEN",
        "123-45-6789",
        "091-234-5678",
        "012-345-678-901",
        "D1",
        "D2",
        "HU",
        "BN",
    ],
)
def test_38_r2_p1_4_all_16_uppercase_phi_f06_pii_bypasses_blocked_zero_echo(bypass_payload: str) -> None:
    with pytest.raises(PrintModelError) as exc_m:
        ArticulatorMountSpec(bypass_payload, (10.0, 10.0, 0.0), 2.0)
    assert bypass_payload not in str(exc_m.value)

    with pytest.raises(PrintModelError) as exc_d:
        DrainHoleSpec(bypass_payload, (10.0, 10.0, 0.0), 2.0)
    assert bypass_payload not in str(exc_d.value)

    with pytest.raises(ModelBuilderQCError) as exc_l:
        print_model_and_die_qc_summary(lab_code=bypass_payload)
    assert bypass_payload not in str(exc_l.value)


def test_39_r2_p2_1_stepped_two_level_base_and_26_6_deg_warped_base_fail_planarity() -> None:
    # (a) Stepped two-level base: x in [0,20] at z=0.0, x in [20,40] stepped up to z=0.5 mm (vertical riser at x=20)
    vo_s = np.array(
        [
            [0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [20.0, 30.0, 0.0], [0.0, 30.0, 0.0],
            [20.0, 0.0, 0.5], [40.0, 0.0, 0.5], [40.0, 30.0, 0.5], [20.0, 30.0, 0.5],
            [0.0, 0.0, 20.0], [40.0, 0.0, 20.0], [40.0, 30.0, 20.0], [0.0, 30.0, 20.0],
        ],
        dtype=np.float64,
    )
    fo_s = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 7, 6], [4, 6, 5],
            [1, 2, 7], [1, 7, 4],
            [8, 9, 10], [8, 10, 11],
            [0, 1, 4], [0, 4, 8], [4, 5, 9], [4, 9, 8],
            [5, 6, 10], [5, 10, 9],
            [6, 7, 10], [7, 11, 10], [7, 2, 3], [7, 3, 11],
            [3, 0, 8], [3, 8, 11],
        ],
        dtype=np.int64,
    )
    vi_s, fi_s = _box_mesh(3.0, 37.0, 3.0, 27.0, 4.0, 17.0, invert=True)
    qc_step = evaluate_hollow_print_readiness(
        np.vstack([vo_s, vi_s]), np.vstack([fo_s, fi_s + len(vo_s)]),
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=400.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (10.0, 15.0, 0.0), 2.0),), min_drain_radius_mm=1.5,
        articulator_mounts=(), min_mount_edge_margin_mm=2.0, is_hollow=True,
    )
    assert qc_step.base_planarity_error_mm == pytest.approx(0.5, abs=1e-9)
    assert qc_step.base_planarity_ok is False
    assert "base_planarity" in qc_step.failed_checks
    assert qc_step.overall_status == "FAIL"

    # (b) Steeply warped 26.6-deg / 5.0 mm lifted base -> planarity_err == 5.0 -> FAIL
    vo_w = np.array(
        [
            [0.0, 0.0, 5.0], [10.0, 0.0, 0.0], [40.0, 0.0, 0.0],
            [0.0, 30.0, 5.0], [10.0, 30.0, 0.0], [40.0, 30.0, 0.0],
            [0.0, 0.0, 20.0], [40.0, 0.0, 20.0], [40.0, 30.0, 20.0], [0.0, 30.0, 20.0],
        ],
        dtype=np.float64,
    )
    fo_w = np.array(
        [
            [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2],
            [6, 7, 8], [6, 8, 9],
            [0, 1, 6], [1, 2, 7], [1, 7, 6],
            [2, 5, 8], [2, 8, 7],
            [5, 4, 8], [4, 3, 9], [4, 9, 8],
            [3, 0, 6], [3, 6, 9],
        ],
        dtype=np.int64,
    )
    vi_w, fi_w = _box_mesh(4.0, 36.0, 4.0, 26.0, 8.0, 17.0, invert=True)
    qc_w = evaluate_hollow_print_readiness(
        np.vstack([vo_w, vi_w]), np.vstack([fo_w, fi_w + len(vo_w)]),
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=500.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (25.0, 15.0, 0.0), 2.0),), min_drain_radius_mm=1.5,
        articulator_mounts=(), min_mount_edge_margin_mm=2.0, is_hollow=True,
    )
    assert qc_w.base_planarity_error_mm == pytest.approx(5.0, abs=1e-9)
    assert qc_w.base_planarity_ok is False
    assert qc_w.overall_status == "FAIL"


def test_40_r2_p2_2_forged_100_percent_undercut_die_rejected() -> None:
    d_base = _default_pass_die_qc()
    with pytest.raises(ToothIsolationError):
        replace(
            d_base,
            evaluated_face_count=100,
            undercut_face_count=100,
            evaluated_surface_area_mm2=100.0,
            undercut_area_mm2=0.001,
            undercut_area_fraction=1e-5,
            undercut_ok=True,
            overall_status="PASS",
            failed_checks=(),
        )
    d_tamper = _default_pass_die_qc()
    object.__setattr__(d_tamper, "evaluated_face_count", 100)
    object.__setattr__(d_tamper, "undercut_face_count", 100)
    object.__setattr__(d_tamper, "evaluated_surface_area_mm2", 100.0)
    object.__setattr__(d_tamper, "undercut_area_mm2", 0.001)
    object.__setattr__(d_tamper, "undercut_area_fraction", 1e-5)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(die_qc=d_tamper)


def test_41_r2_p2_3_off_footprint_mount_all_on_base_false_and_forged_zero_base_rejected() -> None:
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0)
    qc_far = evaluate_hollow_print_readiness(
        v, f, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),), min_drain_radius_mm=1.5,
        articulator_mounts=(ArticulatorMountSpec("M_FAR", (1000.0, 1000.0, 0.0), 3.0),),
        min_mount_edge_margin_mm=2.0, is_hollow=True,
    )
    assert qc_far.mount_all_on_base is False
    assert qc_far.mount_edge_margin_ok is False
    assert qc_far.min_mount_edge_margin_measured_mm is not None
    assert qc_far.min_mount_edge_margin_measured_mm < -1000.0

    p_forged = _default_pass_print_qc()
    object.__setattr__(p_forged, "base_face_count", 0)
    object.__setattr__(p_forged, "base_contact_area_mm2", 0.0)
    object.__setattr__(p_forged, "base_planarity_error_mm", 5.0)
    object.__setattr__(p_forged, "base_planarity_ok", False)
    object.__setattr__(p_forged, "base_contact_area_ok", False)
    object.__setattr__(p_forged, "mount_all_on_base", True)
    object.__setattr__(p_forged, "failed_checks", ("base_planarity", "base_contact_area"))
    object.__setattr__(p_forged, "overall_status", "FAIL")
    with pytest.raises(PrintModelError):
        HollowPrintReadinessQC.validate(p_forged)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(print_qc=p_forged)


def test_42_r2_p3_1_evil_str_failed_checks_and_p3_2_pinch_vertex_cw_loops() -> None:
    v, f = _hollow_box_mesh(40.0, 30.0, 20.0)
    p_fail = evaluate_hollow_print_readiness(
        v, f, build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(), min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=2.0, is_hollow=True,
    )
    object.__setattr__(p_fail, "failed_checks", (_EvilStr("suction_cup_relief", "PWNED"),))
    with pytest.raises(PrintModelError):
        HollowPrintReadinessQC.validate(p_fail)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(print_qc=p_fail)

    v_fl, f_fl = _frustum_die_mesh(r_base=4.0, r_top=6.0, z_base=0.0, z_top=8.0, n_seg=24)
    d_fail = evaluate_isolated_die_insertion_qc(
        v_fl, f_fl, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=_circle_loop(4.0, z=0.0, n_pts=24),
        max_undercut_area_fraction=0.05, max_margin_turn_deg=25.0,
    )
    object.__setattr__(d_fail, "failed_checks", (_EvilStr("undercut", "PWNED"),))
    with pytest.raises(ToothIsolationError):
        IsolatedDieInsertionQC.validate(d_fail)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(die_qc=d_fail)

    pts = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [1.0, 2.0], [2.0, 2.0], [2.0, 1.0]], dtype=np.float64)
    bedges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [2, 4], [4, 5], [5, 6], [6, 2]], dtype=np.int64)
    loops = pm._trace_2d_boundary_loops(bedges, pts)
    assert len(loops) == 2
    assert sorted(len(lp) for lp in loops) == [4, 4]


# ---------------------------------------------------------------------------
# R3 Regression Tests — Close 100% of AUDIT-V290R (P1-1R..P1-4R, P2-1R..P2-2R, P3-1R)
# ---------------------------------------------------------------------------


def _r3_extrude_polygon_prism(
    poly_2d: np.ndarray,
    z0: float,
    z1: float,
    *,
    invert: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build closed outward prism from simple CCW 2D polygon (supports concave polygons via ear clipping)."""
    pts = np.asarray(poly_2d, dtype=np.float64)
    k = len(pts)
    idxs = list(range(k))
    tris_2d: List[Tuple[int, int, int]] = []

    def _cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def _pt_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        return (_cross2(a, b, p) >= -1e-12) and (_cross2(b, c, p) >= -1e-12) and (_cross2(c, a, p) >= -1e-12)

    guard = 0
    while len(idxs) > 3 and guard < 10_000:
        guard += 1
        clipped = False
        m = len(idxs)
        for i in range(m):
            ia, ib, ic = idxs[(i - 1) % m], idxs[i], idxs[(i + 1) % m]
            a, b, c = pts[ia], pts[ib], pts[ic]
            if _cross2(a, b, c) <= 1e-12:
                continue
            if any(j not in (ia, ib, ic) and _pt_in_tri(pts[j], a, b, c) for j in idxs):
                continue
            tris_2d.append((ia, ib, ic))
            idxs.pop(i)
            clipped = True
            break
        if not clipped:
            raise AssertionError("Ear clipping failed on test polygon")
    tris_2d.append((idxs[0], idxs[1], idxs[2]))

    v_bot = np.column_stack([pts, np.full(k, z0, dtype=np.float64)])
    v_top = np.column_stack([pts, np.full(k, z1, dtype=np.float64)])
    v = np.vstack([v_bot, v_top])
    faces: List[List[int]] = []
    for a_i, b_i, c_i in tris_2d:
        faces.append([a_i, c_i, b_i])
        faces.append([k + a_i, k + b_i, k + c_i])
    for i in range(k):
        j = (i + 1) % k
        faces.append([i, j, k + j])
        faces.append([i, k + j, k + i])
    f = np.asarray(faces, dtype=np.int64)
    if invert:
        f = f[:, [0, 2, 1]]
    return v, f


def _r3_single_comp_hollow_box_with_base_hole(
    wx: float = 40.0,
    wy: float = 30.0,
    h: float = 20.0,
    wall: float = 2.0,
    z_ceil: Optional[float] = None,
    hole_r: float = 2.5,
    neck_r: Optional[float] = None,
    n_seg: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 1-component closed manifold hollow box with circular/funnel physical base drain."""
    if z_ceil is None:
        z_ceil = h - wall
    if neck_r is None:
        neck_r = hole_r
    cx, cy = wx * 0.5, wy * 0.5
    th = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cos_t = np.cos(th)
    sin_t = np.sin(th)

    def _rect_ray(rx: float, ry: float) -> np.ndarray:
        tx = np.where(np.abs(cos_t) > 1e-12, rx / np.maximum(np.abs(cos_t), 1e-12), np.inf)
        ty = np.where(np.abs(sin_t) > 1e-12, ry / np.maximum(np.abs(sin_t), 1e-12), np.inf)
        t = np.minimum(tx, ty)
        return np.column_stack([cx + t * cos_t, cy + t * sin_t])

    out_xy = _rect_ray(wx * 0.5, wy * 0.5)
    in_xy = _rect_ray(wx * 0.5 - wall, wy * 0.5 - wall)
    hole_xy = np.column_stack([cx + hole_r * cos_t, cy + hole_r * sin_t])
    neck_xy = np.column_stack([cx + neck_r * cos_t, cy + neck_r * sin_t])

    r0 = np.column_stack([hole_xy, np.zeros(n_seg)])
    r1 = np.column_stack([out_xy, np.zeros(n_seg)])
    r2 = np.column_stack([out_xy, np.full(n_seg, h)])
    r3 = np.column_stack([neck_xy, np.full(n_seg, wall)])
    r4 = np.column_stack([in_xy, np.full(n_seg, wall)])
    r5 = np.column_stack([in_xy, np.full(n_seg, z_ceil)])
    c_top = np.array([[cx, cy, h]], dtype=np.float64)
    c_ceil = np.array([[cx, cy, z_ceil]], dtype=np.float64)
    v = np.vstack([r0, r1, r2, r3, r4, r5, c_top, c_ceil])
    id_ctop = 6 * n_seg
    id_cceil = 6 * n_seg + 1

    faces: List[List[int]] = []

    def _quad(a: int, b: int, c: int, d: int) -> None:
        faces.append([a, b, c])
        faces.append([a, c, d])

    for i in range(n_seg):
        j = (i + 1) % n_seg
        _quad(0 * n_seg + i, 0 * n_seg + j, 1 * n_seg + j, 1 * n_seg + i)
        _quad(1 * n_seg + i, 1 * n_seg + j, 2 * n_seg + j, 2 * n_seg + i)
        faces.append([2 * n_seg + i, 2 * n_seg + j, id_ctop])
        _quad(0 * n_seg + i, 3 * n_seg + i, 3 * n_seg + j, 0 * n_seg + j)
        _quad(3 * n_seg + i, 4 * n_seg + i, 4 * n_seg + j, 3 * n_seg + j)
        _quad(4 * n_seg + i, 5 * n_seg + i, 5 * n_seg + j, 4 * n_seg + j)
        faces.append([5 * n_seg + i, id_cceil, 5 * n_seg + j])
    return v, np.asarray(faces, dtype=np.int64)


def test_43_r3_p1_1r_one_comp_wall_thickness_and_solid_c_shape() -> None:
    # 1. Solid 8.5-deg drafted 40x30x20 frustum (is_hollow=False) must PASS (no convex-corner false FAIL)
    dx = 20.0 * math.tan(math.radians(8.5))
    v_fr = np.array(
        [
            [0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [40.0, 30.0, 0.0], [0.0, 30.0, 0.0],
            [dx, dx, 20.0], [40.0 - dx, dx, 20.0], [40.0 - dx, 30.0 - dx, 20.0], [dx, 30.0 - dx, 20.0],
        ],
        dtype=np.float64,
    )
    _, f_fr = _box_mesh(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    qc_fr = evaluate_hollow_print_readiness(
        v_fr, f_fr,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=2.0, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(), min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=False,
    )
    assert qc_fr.overall_status == "PASS"
    assert qc_fr.measured_min_wall_thickness_mm >= 19.0

    # 2. Solid 60-deg pitched roof (0.1 mm ridge strip, is_hollow=False) must PASS (no ridge false FAIL)
    z_pk = 5.0 + 19.95 * math.tan(math.radians(60.0))
    poly_xz = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 5.0], [20.05, z_pk], [19.95, z_pk], [0.0, 5.0]], dtype=np.float64)
    v_rf_tmp, f_rf = _r3_extrude_polygon_prism(poly_xz, 0.0, 30.0)
    v_rf = np.column_stack([v_rf_tmp[:, 0], 30.0 - v_rf_tmp[:, 2], v_rf_tmp[:, 1]])
    qc_rf = evaluate_hollow_print_readiness(
        v_rf, f_rf,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=2.0, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(), min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=False,
    )
    assert qc_rf.overall_status == "PASS"
    assert qc_rf.measured_min_wall_thickness_mm >= 20.0

    # 3. Solid genus-0 C-shaped overhanging block claiming is_hollow=True must FAIL CLOSED (PrintModelError)
    c_xz = np.array(
        [[0.0, 0.0], [40.0, 0.0], [40.0, 4.0], [8.0, 4.0], [8.0, 16.0], [40.0, 16.0], [40.0, 20.0], [0.0, 20.0]],
        dtype=np.float64,
    )
    v_c_tmp, f_c = _r3_extrude_polygon_prism(c_xz, 0.0, 30.0)
    v_c = np.column_stack([v_c_tmp[:, 0], 30.0 - v_c_tmp[:, 2], v_c_tmp[:, 1]])
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(
            v_c, f_c,
            build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
            min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
            drain_holes=(DrainHoleSpec("DRN1", (25.0, 15.0, 0.0), 2.0),),
            min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
        )

    # 4. 1-component hollow box with a 0.30 mm roof dimple directly over the cavity ceiling still catches FAIL
    v_dim, f_dim = _r3_single_comp_hollow_box_with_base_hole(40.0, 30.0, 20.0, wall=2.0, z_ceil=18.0, hole_r=2.5, n_seg=32)
    # Push outer top center vertex down from z=20.0 to z=18.30 (0.30 mm above cavity ceiling at z=18.0)
    v_dim[6 * 32, 2] = 18.30
    qc_dim = evaluate_hollow_print_readiness(
        v_dim, f_dim,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.5),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_dim.wall_thickness_ok is False
    assert qc_dim.measured_min_wall_thickness_mm == pytest.approx(0.30, abs=0.02)
    assert qc_dim.overall_status == "FAIL"


def test_44_r3_p1_2r_one_comp_cavity_ceiling_excluded_from_base_planarity() -> None:
    # Clean 1-component flat-base hollow box (z=8 ceiling directly above base drain, H=20) -> plan_err == 0.0 PASS
    v_hb, f_hb = _r3_single_comp_hollow_box_with_base_hole(40.0, 30.0, 20.0, wall=2.0, z_ceil=8.0, hole_r=2.5, n_seg=32)
    ref = evaluate_hollow_print_readiness(
        v_hb, f_hb,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.5),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert ref.overall_status == "PASS"
    assert ref.base_planarity_error_mm < 1e-12
    assert ref.base_planarity_ok is True
    assert ref.valid_drain_hole_count == 1
    assert ref.cavity_count == 1 and ref.vented_cavity_count == 1

    # Verify SE(3) 1000 mm invariance on the 1-comp flat-base z=8 hollow box
    mat = _rigid_1000mm(9301)
    v_t = frames.apply(mat, v_hb)
    n_t = mat[:3, :3] @ np.array([0.0, 0.0, 1.0])
    p0_t = _apply_se3_pt(mat, (0.0, 0.0, 0.0))
    d_t = DrainHoleSpec("DRN1", _apply_se3_pt(mat, (20.0, 15.0, 0.0)), 2.5)
    got = evaluate_hollow_print_readiness(
        v_t, f_hb,
        build_plate_normal_lps=n_t, base_plane_point_lps=p0_t,
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(d_t,), min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert got.overall_status == "PASS"
    assert got.base_planarity_error_mm < 1e-10
    assert got.measured_min_wall_thickness_mm == pytest.approx(ref.measured_min_wall_thickness_mm, abs=1e-9)


def test_45_r3_p1_3r_u_arch_se3_invariance_blind_slot_and_pinhole() -> None:
    # 1. Hollow U-arch lingual drain (6 mm anterior bay): PASS across identity + 6/6 SE(3) 1000 mm rotations
    u_outer = np.array([[0, 0], [40, 0], [40, 30], [23, 30], [23, 12], [17, 12], [17, 30], [0, 30]], dtype=np.float64)
    u_inner = np.array([[2, 2], [38, 2], [38, 28], [25, 28], [25, 10], [15, 10], [15, 28], [2, 28]], dtype=np.float64)
    vo_u, fo_u = _r3_extrude_polygon_prism(u_outer, 0.0, 20.0, invert=False)
    vi_u, fi_u = _r3_extrude_polygon_prism(u_inner, 2.0, 18.0, invert=True)
    v_u = np.vstack([vo_u, vi_u])
    f_u = np.vstack([fo_u, fi_u + len(vo_u)])
    for pt_local, ax_local in (
        ((20.0, 12.0, 4.0), (0.0, -1.0, 0.0)),
        ((17.0, 20.0, 4.0), (-1.0, 0.0, 0.0)),
    ):
        for seed in (0, 9311, 9312, 9313, 9314, 9315, 9316):
            if seed == 0:
                mat = np.eye(4, dtype=np.float64)
            else:
                mat = _rigid_1000mm(seed)
            v_t = frames.apply(mat, v_u)
            n_t = mat[:3, :3] @ np.array([0.0, 0.0, 1.0])
            p0_t = _apply_se3_pt(mat, (0.0, 0.0, 0.0))
            dc_t = _apply_se3_pt(mat, pt_local)
            ax_t = tuple(float(c) for c in (mat[:3, :3] @ np.asarray(ax_local, dtype=np.float64)))
            qc_u = evaluate_hollow_print_readiness(
                v_t, f_u,
                build_plate_normal_lps=n_t, base_plane_point_lps=p0_t,
                min_wall_thickness_mm=1.5, min_base_contact_area_mm2=400.0, max_base_planarity_tol_mm=0.1,
                drain_holes=(DrainHoleSpec("DRN1", dc_t, 2.0, axis_lps=ax_t),),
                min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
            )
            assert qc_u.overall_status == "PASS"
            assert qc_u.valid_drain_hole_count == 1

    # 2. 1.5 mm 2-wall blind slot in 3.0 mm base (4 mm & 6 mm wide): FAIL consistently at 0/30/45/60/90 deg
    for slot_half in (2.0, 3.0):
        slot_xz = np.array(
            [[0, 0], [20 - slot_half, 0], [20 - slot_half, 1.5], [20 + slot_half, 1.5], [20 + slot_half, 0], [40, 0], [40, 20], [0, 20]],
            dtype=np.float64,
        )
        vo_s_tmp, fo_s = _r3_extrude_polygon_prism(slot_xz, 0.0, 30.0)
        vo_s = np.column_stack([vo_s_tmp[:, 0], 30.0 - vo_s_tmp[:, 2], vo_s_tmp[:, 1]])
        vi_s, fi_s = _box_mesh(3.0, 37.0, 3.0, 27.0, 3.0, 17.0, invert=True)
        v_sl = np.vstack([vo_s, vi_s])
        f_sl = np.vstack([fo_s, fi_s + len(vo_s)])
        for ang_deg in (0, 30, 45, 60, 90):
            rad = math.radians(ang_deg)
            rz = np.array(
                [[math.cos(rad), -math.sin(rad), 0.0], [math.sin(rad), math.cos(rad), 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            v_r = v_sl @ rz.T
            dc_r = tuple(float(c) for c in (rz @ np.array([20.0, 15.0, 1.5])))
            qc_sl = evaluate_hollow_print_readiness(
                v_r, f_sl,
                build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
                min_wall_thickness_mm=1.0, min_base_contact_area_mm2=600.0, max_base_planarity_tol_mm=2.0,
                drain_holes=(DrainHoleSpec("DRN1", dc_r, 2.0),),
                min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
            )
            assert qc_sl.valid_drain_hole_count == 0
            assert qc_sl.suction_cup_relief_ok is False
            assert qc_sl.overall_status == "FAIL"

    # 3. 0.1 mm physical pinhole & 3.0->0.1 mm funnel pinhole with forged radius_mm=3.0 -> valid_drains=0 FAIL
    for hr, nr in ((0.1, 0.1), (3.0, 0.1)):
        v_pin, f_pin = _r3_single_comp_hollow_box_with_base_hole(40.0, 30.0, 20.0, wall=2.0, z_ceil=18.0, hole_r=hr, neck_r=nr, n_seg=32)
        for dz, axis_opt in ((0.0, None), (0.05, None), (-0.05, (0.0, 0.0, 1.0)), (0.0, (0.2, 0.0, 0.9797958971132712))):
            qc_pin = evaluate_hollow_print_readiness(
                v_pin, f_pin,
                build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
                min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
                drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, dz), 3.0, axis_lps=axis_opt),),
                min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
            )
            assert qc_pin.valid_drain_hole_count == 0
            assert qc_pin.suction_cup_relief_ok is False
            assert qc_pin.overall_status == "FAIL"


def test_46_r3_p1_4r_saucer_overhang_and_tilted_planar_margin() -> None:
    # 1. 81.5-deg inverted-flange / saucer die (ndot = -0.989): supra-margin overhang NEVER erased -> FAIL
    n_s = 36
    th = np.linspace(0.0, 2.0 * math.pi, n_s, endpoint=False)
    radii = [3.0, 7.0, 7.0, 4.0]
    zs = [0.0, 0.6, 5.0, 8.0]
    v_sau = np.vstack(
        [np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n_s, z)]) for r, z in zip(radii, zs)]
        + [np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 8.0]])]
    )
    c_bot, c_top = 4 * n_s, 4 * n_s + 1
    f_sau_list: List[List[int]] = []
    for i in range(n_s):
        j = (i + 1) % n_s
        f_sau_list.append([c_bot, j, i])
        for rk in range(3):
            a, b = rk * n_s + i, rk * n_s + j
            c, d = (rk + 1) * n_s + j, (rk + 1) * n_s + i
            f_sau_list.append([a, b, c])
            f_sau_list.append([a, c, d])
        f_sau_list.append([3 * n_s + i, 3 * n_s + j, c_top])
    f_sau = np.asarray(f_sau_list, dtype=np.int64)
    m_sau = np.column_stack([3.0 * np.cos(th), 3.0 * np.sin(th), np.zeros(n_s)])
    qc_sau = evaluate_isolated_die_insertion_qc(
        v_sau, f_sau, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=m_sau,
        max_undercut_area_fraction=0.01, max_margin_turn_deg=25.0,
    )
    assert qc_sau.undercut_face_count == 2 * n_s
    assert qc_sau.undercut_ok is False
    assert qc_sau.overall_status == "FAIL"

    # 2. 20-deg tilted planar margin: plane-parallel ditched root collar 0.20 mm below plane -> 0% PASS (+ SE(3))
    tilt = math.tan(math.radians(20.0))
    m_tilt = np.column_stack([5.0 * np.cos(th), 5.0 * np.sin(th), 5.0 * np.cos(th) * tilt])
    v_td = np.vstack(
        [
            np.column_stack([4.2 * np.cos(th), 4.2 * np.sin(th), np.full(n_s, -4.0)]),
            np.column_stack([4.2 * np.cos(th), 4.2 * np.sin(th), 4.2 * np.cos(th) * tilt - 0.20]),
            np.column_stack([5.0 * np.cos(th), 5.0 * np.sin(th), 5.0 * np.cos(th) * tilt]),
            np.column_stack([3.0 * np.cos(th), 3.0 * np.sin(th), 3.0 * np.cos(th) * tilt + 5.0]),
            np.array([[0.0, 0.0, -4.0], [0.0, 0.0, 5.0]]),
        ]
    )
    qc_td = evaluate_isolated_die_insertion_qc(
        v_td, f_sau, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=m_tilt,
        max_undercut_area_fraction=0.01, max_margin_turn_deg=25.0,
    )
    assert qc_td.undercut_face_count == 0
    assert qc_td.undercut_area_fraction == 0.0
    assert qc_td.overall_status == "PASS"

    mat = _rigid_1000mm(9341)
    qc_td_se3 = evaluate_isolated_die_insertion_qc(
        frames.apply(mat, v_td), f_sau,
        draw_axis_lps=mat[:3, :3] @ np.array([0.0, 0.0, 1.0]),
        margin_loop_lps=frames.apply(mat, m_tilt),
        max_undercut_area_fraction=0.01, max_margin_turn_deg=25.0,
    )
    assert qc_td_se3.undercut_face_count == 0
    assert qc_td_se3.overall_status == "PASS"

    # 3. 20-deg tilted planar margin: confined supra-margin undercut pocket above plane -> 100% caught FAIL (+ SE(3))
    v_tp = np.vstack(
        [
            np.column_stack([4.2 * np.cos(th), 4.2 * np.sin(th), np.full(n_s, -4.0)]),
            np.column_stack([5.0 * np.cos(th), 5.0 * np.sin(th), 5.0 * np.cos(th) * tilt]),
            np.column_stack([4.2 * np.cos(th), 4.2 * np.sin(th), 4.2 * np.cos(th) * tilt + 0.15]),
            np.column_stack([4.8 * np.cos(th), 4.8 * np.sin(th), 4.8 * np.cos(th) * tilt + 1.20]),
            np.column_stack([3.0 * np.cos(th), 3.0 * np.sin(th), 3.0 * np.cos(th) * tilt + 5.0]),
            np.array([[0.0, 0.0, -4.0], [0.0, 0.0, 5.0]]),
        ]
    )
    cb2, ct2 = 5 * n_s, 5 * n_s + 1
    f_tp_list: List[List[int]] = []
    for i in range(n_s):
        j = (i + 1) % n_s
        f_tp_list.append([cb2, j, i])
        for rk in range(4):
            a, b = rk * n_s + i, rk * n_s + j
            c, d = (rk + 1) * n_s + j, (rk + 1) * n_s + i
            f_tp_list.append([a, b, c])
            f_tp_list.append([a, c, d])
        f_tp_list.append([4 * n_s + i, 4 * n_s + j, ct2])
    f_tp = np.asarray(f_tp_list, dtype=np.int64)
    qc_tp = evaluate_isolated_die_insertion_qc(
        v_tp, f_tp, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=m_tilt,
        max_undercut_area_fraction=0.01, max_margin_turn_deg=25.0,
    )
    assert qc_tp.undercut_face_count == 2 * n_s
    assert qc_tp.undercut_ok is False
    assert qc_tp.overall_status == "FAIL"

    qc_tp_se3 = evaluate_isolated_die_insertion_qc(
        frames.apply(mat, v_tp), f_tp,
        draw_axis_lps=mat[:3, :3] @ np.array([0.0, 0.0, 1.0]),
        margin_loop_lps=frames.apply(mat, m_tilt),
        max_undercut_area_fraction=0.01, max_margin_turn_deg=25.0,
    )
    assert qc_tp_se3.undercut_face_count == qc_tp.undercut_face_count
    assert qc_tp_se3.undercut_area_fraction == pytest.approx(qc_tp.undercut_area_fraction, abs=1e-12)


def test_47_r3_p2_1r_multi_cavity_drain_connectivity_and_tamper() -> None:
    vo, fo = _box_mesh(0.0, 40.0, 0.0, 30.0, 0.0, 20.0, invert=False)
    via, fia = _box_mesh(2.0, 18.0, 2.0, 28.0, 2.0, 18.0, invert=True)
    vib, fib = _box_mesh(22.0, 38.0, 2.0, 28.0, 2.0, 18.0, invert=True)
    v_2c = np.vstack([vo, via, vib])
    f_2c = np.vstack([fo, fia + len(vo), fib + len(vo) + len(via)])

    # 1. Only cavity 1 vented -> FAIL
    qc_1 = evaluate_hollow_print_readiness(
        v_2c, f_2c,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (10.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_1.cavity_count == 2 and qc_1.vented_cavity_count == 1
    assert qc_1.suction_cup_relief_ok is False and qc_1.overall_status == "FAIL"

    # 2. Two drains BOTH into cavity 1 (cavity 2 still sealed!) -> FAIL
    qc_same = evaluate_hollow_print_readiness(
        v_2c, f_2c,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (8.0, 15.0, 0.0), 2.0), DrainHoleSpec("DRN2", (13.0, 15.0, 0.0), 2.0)),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_same.valid_drain_hole_count == 2 and qc_same.cavity_count == 2 and qc_same.vented_cavity_count == 1
    assert qc_same.suction_cup_relief_ok is False and qc_same.overall_status == "FAIL"
    summ_same = print_model_and_die_qc_summary(print_qc=qc_same, lab_code="LAB_2CAV")
    assert summ_same["overall_status"] == "FAIL"
    assert summ_same["print_readiness"]["cavity_count"] == 2
    assert summ_same["print_readiness"]["vented_cavity_count"] == 1

    # 3. Both cavities vented -> PASS
    qc_both = evaluate_hollow_print_readiness(
        v_2c, f_2c,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (10.0, 15.0, 0.0), 2.0), DrainHoleSpec("DRN2", (30.0, 15.0, 0.0), 2.0)),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_both.cavity_count == 2 and qc_both.vented_cavity_count == 2
    assert qc_both.suction_cup_relief_ok is True and qc_both.overall_status == "PASS"

    # 4. Thin 0.4 mm septum wall between two cavities is caught by wall thickness QC
    via_t, fia_t = _box_mesh(2.0, 19.8, 2.0, 28.0, 2.0, 18.0, invert=True)
    vib_t, fib_t = _box_mesh(20.2, 38.0, 2.0, 28.0, 2.0, 18.0, invert=True)
    v_sep = np.vstack([vo, via_t, vib_t])
    f_sep = np.vstack([fo, fia_t + len(vo), fib_t + len(vo) + len(via_t)])
    qc_sep = evaluate_hollow_print_readiness(
        v_sep, f_sep,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (10.0, 15.0, 0.0), 2.0), DrainHoleSpec("DRN2", (30.0, 15.0, 0.0), 2.0)),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_sep.wall_thickness_ok is False
    assert qc_sep.measured_min_wall_thickness_mm == pytest.approx(0.4, abs=1e-6)

    # 5. Tampering vented_cavity_count > valid_drain_hole_count rejected by validate() & summary()
    object.__setattr__(qc_1, "vented_cavity_count", 2)
    object.__setattr__(qc_1, "suction_cup_relief_ok", True)
    object.__setattr__(qc_1, "failed_checks", ())
    object.__setattr__(qc_1, "overall_status", "PASS")
    with pytest.raises(PrintModelError):
        HollowPrintReadinessQC.validate(qc_1)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(print_qc=qc_1)


def test_48_r3_p2_2r_die_2d_encirclement_and_se3_proximity() -> None:
    v_die, f_die = _frustum_die_mesh(r_base=5.0, r_top=3.5, z_base=0.0, z_top=8.0, n_seg=32)
    th = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    for cx_bad in (7.0, 4.5):
        m_bad = np.column_stack([cx_bad + 1.0 * np.cos(th), 1.0 * np.sin(th), np.zeros(24)])
        with pytest.raises(ToothIsolationError):
            evaluate_isolated_die_insertion_qc(
                v_die, f_die, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=m_bad,
                max_undercut_area_fraction=0.05, max_margin_turn_deg=25.0,
            )
        mat = _rigid_1000mm(9381)
        with pytest.raises(ToothIsolationError):
            evaluate_isolated_die_insertion_qc(
                frames.apply(mat, v_die), f_die,
                draw_axis_lps=mat[:3, :3] @ np.array([0.0, 0.0, 1.0]),
                margin_loop_lps=frames.apply(mat, m_bad),
                max_undercut_area_fraction=0.05, max_margin_turn_deg=25.0,
            )


@pytest.mark.parametrize("bad_token", ["20000101DOB", "1234SDT", "999SSN", "DOB20000101", "SDT091", "SSN99"])
def test_49_r3_p3_1r_trailing_dob_sdt_ssn_blocked_zero_echo(bad_token: str) -> None:
    with pytest.raises(ModelBuilderQCError) as e_lab:
        print_model_and_die_qc_summary(lab_code=bad_token)
    assert bad_token not in str(e_lab.value)

    with pytest.raises(PrintModelError) as e_mnt:
        ArticulatorMountSpec(bad_token, (0.0, 0.0, 0.0), 2.0)
    assert bad_token not in str(e_mnt.value)

    with pytest.raises(PrintModelError) as e_drn:
        DrainHoleSpec(bad_token, (0.0, 0.0, 0.0), 2.0)
    assert bad_token not in str(e_drn.value)


# ---------------------------------------------------------------------------
# V2-90 R4 Regression Tests (Closing 100% of AUDIT-V290R2: 4 P1 · 2 P2 · 1 P3)
# ---------------------------------------------------------------------------


def _r4_voxel_block_mesh(
    xs: Sequence[float],
    ys: Sequence[float],
    zs: Sequence[float],
    occ: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed outward-oriented manifold mesh from a non-uniform 3D occupancy grid."""
    nx, ny, nz = occ.shape
    assert len(xs) == nx + 1 and len(ys) == ny + 1 and len(zs) == nz + 1
    vmap: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        idx = vmap.get(key)
        if idx is None:
            idx = len(verts)
            vmap[key] = idx
            verts.append((float(xs[ix]), float(ys[iy]), float(zs[iz])))
        return idx

    def _quad(a: tuple[int, int, int], b: tuple[int, int, int], c: tuple[int, int, int], d: tuple[int, int, int]) -> None:
        ia, ib, ic, id_ = _vid(*a), _vid(*b), _vid(*c), _vid(*d)
        faces.append((ia, ib, ic))
        faces.append((ia, ic, id_))

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if not bool(occ[ix, iy, iz]):
                    continue
                if ix == 0 or not bool(occ[ix - 1, iy, iz]):
                    _quad((ix, iy, iz), (ix, iy, iz + 1), (ix, iy + 1, iz + 1), (ix, iy + 1, iz))
                if ix == nx - 1 or not bool(occ[ix + 1, iy, iz]):
                    _quad((ix + 1, iy, iz), (ix + 1, iy + 1, iz), (ix + 1, iy + 1, iz + 1), (ix + 1, iy, iz + 1))
                if iy == 0 or not bool(occ[ix, iy - 1, iz]):
                    _quad((ix, iy, iz), (ix + 1, iy, iz), (ix + 1, iy, iz + 1), (ix, iy, iz + 1))
                if iy == ny - 1 or not bool(occ[ix, iy + 1, iz]):
                    _quad((ix, iy + 1, iz), (ix, iy + 1, iz + 1), (ix + 1, iy + 1, iz + 1), (ix + 1, iy + 1, iz))
                if iz == 0 or not bool(occ[ix, iy, iz - 1]):
                    _quad((ix, iy, iz), (ix, iy + 1, iz), (ix + 1, iy + 1, iz), (ix + 1, iy, iz))
                if iz == nz - 1 or not bool(occ[ix, iy, iz + 1]):
                    _quad((ix, iy, iz + 1), (ix + 1, iy, iz + 1), (ix + 1, iy + 1, iz + 1), (ix, iy + 1, iz + 1))

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _r4_stepped_or_diaphragm_base_hole_box(
    lx: float,
    ly: float,
    lz: float,
    wall: float,
    bore_profile: Sequence[tuple[float, float]],
    n_seg: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed 1-comp hollow box with piecewise-constant/stepped base drain profile [(z, r), ...]."""
    cx, cy = 0.5 * lx, 0.5 * ly
    th = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    dx, dy = np.cos(th), np.sin(th)
    t_out = np.minimum(
        np.where(np.abs(dx) > 1e-12, (0.5 * lx) / np.maximum(np.abs(dx), 1e-12), 1e9),
        np.where(np.abs(dy) > 1e-12, (0.5 * ly) / np.maximum(np.abs(dy), 1e-12), 1e9),
    )
    t_in = np.minimum(
        np.where(np.abs(dx) > 1e-12, (0.5 * lx - wall) / np.maximum(np.abs(dx), 1e-12), 1e9),
        np.where(np.abs(dy) > 1e-12, (0.5 * ly - wall) / np.maximum(np.abs(dy), 1e-12), 1e9),
    )
    ox, oy = cx + t_out * dx, cy + t_out * dy
    ix, iy = cx + t_in * dx, cy + t_in * dy

    rings: list[np.ndarray] = [
        np.column_stack([ox, oy, np.full(n_seg, 0.0)]),
        np.column_stack([ox, oy, np.full(n_seg, lz)]),
    ]
    bore_rings: list[np.ndarray] = [
        np.column_stack([cx + r * dx, cy + r * dy, np.full(n_seg, z)]) for z, r in bore_profile
    ]
    cav_rings: list[np.ndarray] = [
        np.column_stack([ix, iy, np.full(n_seg, wall)]),
        np.column_stack([ix, iy, np.full(n_seg, lz - wall)]),
    ]
    all_rings = rings + bore_rings + cav_rings
    n_rings = len(all_rings)
    v = np.vstack(all_rings + [np.array([[cx, cy, lz], [cx, cy, lz - wall]], dtype=np.float64)])
    id_top = n_rings * n_seg
    id_cceil = id_top + 1
    faces: list[list[int]] = []

    def _quad(a: int, b: int, c: int, d: int) -> None:
        faces.append([a, b, c])
        faces.append([a, c, d])

    # Outer side wall (ring 0 -> ring 1) and outer top cap
    for i in range(n_seg):
        j = (i + 1) % n_seg
        _quad(0 * n_seg + i, 0 * n_seg + j, 1 * n_seg + j, 1 * n_seg + i)
        faces.append([1 * n_seg + i, 1 * n_seg + j, id_top])
    # Base ring 0 -> bore_ring[0] -> ... -> bore_ring[-1] -> cav_ring[0] -> cav_ring[1] -> id_cceil
    chain = [0] + list(range(2, n_rings))
    for k in range(len(chain) - 1):
        ra = chain[k]
        rb = chain[k + 1]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            _quad(ra * n_seg + i, rb * n_seg + i, rb * n_seg + j, ra * n_seg + j)
    last_r = chain[-1]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        faces.append([last_r * n_seg + i, id_cceil, last_r * n_seg + j])
    return v, np.asarray(faces, dtype=np.int64)


def test_50_r4_p1_1r2_continuous_bore_clearance_and_1comp_u_arch_side_drains() -> None:
    # 1. Shifted 0.1 mm straight pinhole at z=2.05 (forged r=3.0) -> FAIL across identity + 6/6 SE(3) 1000 mm
    v_pin, f_pin = _r3_single_comp_hollow_box_with_base_hole(40.0, 30.0, 20.0, wall=2.0, z_ceil=18.0, hole_r=0.10, n_seg=24)
    for seed in (None, 9401, 9402, 9403, 9404, 9405, 9406):
        if seed is None:
            vv, nn, p0 = v_pin, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)
            dh = DrainHoleSpec("DRN_PIN", (20.0, 15.0, 2.05), 3.0)
        else:
            mat = _rigid_1000mm(seed)
            vv = frames.apply(mat, v_pin)
            nn = tuple(float(x) for x in (mat[:3, :3] @ np.array([0.0, 0.0, 1.0])))
            p0 = _apply_se3_pt(mat, (0.0, 0.0, 0.0))
            dh = DrainHoleSpec("DRN_PIN", _apply_se3_pt(mat, (20.0, 15.0, 2.05)), 3.0)
        qc_pin = evaluate_hollow_print_readiness(
            vv, f_pin,
            build_plate_normal_lps=nn, base_plane_point_lps=p0,
            min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.3,
            drain_holes=(dh,), min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
        )
        assert qc_pin.valid_drain_hole_count == 0
        assert qc_pin.suction_cup_relief_ok is False
        assert qc_pin.overall_status == "FAIL"

    # 2. Shifted 3.0 -> 0.1 mm stepped pinhole at z=2.05 AND z=3.5 -> FAIL
    v_step, f_step = _r4_stepped_or_diaphragm_base_hole_box(
        40.0, 30.0, 20.0, wall=2.0,
        bore_profile=[(0.0, 3.0), (1.0, 3.0), (1.0, 0.10), (2.0, 0.10)],
    )
    for z_probe in (0.0, 2.05, 3.5):
        qc_step = evaluate_hollow_print_readiness(
            v_step, f_step,
            build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
            min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.3,
            drain_holes=(DrainHoleSpec("DRN_STP", (20.0, 15.0, z_probe), 3.0),),
            min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
        )
        assert qc_step.valid_drain_hole_count == 0
        assert qc_step.overall_status == "FAIL"

    # 3. 0.1 mm thin orifice diaphragm at z in [0.10, 0.15] (between legacy discrete s_samples) -> FAIL
    v_dia, f_dia = _r4_stepped_or_diaphragm_base_hole_box(
        40.0, 30.0, 20.0, wall=2.0,
        bore_profile=[(0.0, 2.5), (0.10, 2.5), (0.10, 0.10), (0.15, 0.10), (0.15, 2.5), (2.0, 2.5)],
    )
    qc_dia = evaluate_hollow_print_readiness(
        v_dia, f_dia,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.3,
        drain_holes=(DrainHoleSpec("DRN_DIA", (20.0, 15.0, 0.0), 2.5),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_dia.valid_drain_hole_count == 0
    assert qc_dia.overall_status == "FAIL"

    # 4. Valid 1-comp hollow U-arch with 4x4 mm physical lingual & buccal side-wall drains -> PASS (+ SE(3) 1000 mm)
    xs = [0.0, 2.0, 10.0, 12.0, 28.0, 30.0, 38.0, 40.0]
    ys = [0.0, 2.0, 10.0, 12.0, 18.0, 22.0, 28.0, 30.0]
    zs = [0.0, 2.0, 4.0, 8.0, 18.0, 20.0]
    for mode, drain_pt, drain_ax, drain_cell in (
        ("lingual", (12.0, 20.0, 6.0), (-1.0, 0.0, 0.0), (2, 4, 2)),
        ("buccal", (0.0, 20.0, 6.0), (1.0, 0.0, 0.0), (0, 4, 2)),
    ):
        occ = np.ones((7, 7, 5), dtype=bool)
        # Carve 16 mm tongue bay: x in [12, 28] (ix=3), y in [12, 30] (iy>=3)
        occ[3, 3:, :] = False
        # Carve U-shaped continuous interior cavity (wall = 2 mm): z in [2, 18] (iz in 1..3)
        occ[1:6, 1:2, 1:4] = False  # anterior bridge cavity x in [2,38], y in [2,10]
        occ[1:2, 1:6, 1:4] = False  # left arm cavity x in [2,10], y in [2,28]
        occ[5:6, 1:6, 1:4] = False  # right arm cavity x in [30,38], y in [2,28]
        # Carve physical 4x4 mm side-wall drain at y in [18,22] (iy=4), z in [4,8] (iz=2)
        occ[drain_cell] = False
        v_u, f_u = _r4_voxel_block_mesh(xs, ys, zs, occ)
        for ax_arg in (drain_ax, None):
            qc_u = evaluate_hollow_print_readiness(
                v_u, f_u,
                build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
                min_wall_thickness_mm=1.5, min_base_contact_area_mm2=500.0, max_base_planarity_tol_mm=0.1,
                drain_holes=(DrainHoleSpec("DRN_U", drain_pt, 2.0, axis_lps=ax_arg),),
                min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
            )
            assert qc_u.valid_drain_hole_count == 1, f"{mode} (axis={ax_arg}) U-arch drain failed: {qc_u.failed_checks}"
            assert qc_u.overall_status == "PASS"

        mat = _rigid_1000mm(9410 if mode == "lingual" else 9411)
        for ax_arg in (tuple(float(x) for x in (mat[:3, :3] @ np.asarray(drain_ax))), None):
            qc_u_se3 = evaluate_hollow_print_readiness(
                frames.apply(mat, v_u), f_u,
                build_plate_normal_lps=mat[:3, :3] @ np.array([0.0, 0.0, 1.0]),
                base_plane_point_lps=_apply_se3_pt(mat, (0.0, 0.0, 0.0)),
                min_wall_thickness_mm=1.5, min_base_contact_area_mm2=500.0, max_base_planarity_tol_mm=0.1,
                drain_holes=(DrainHoleSpec("DRN_U", _apply_se3_pt(mat, drain_pt), 2.0, axis_lps=ax_arg),),
                min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
            )
            assert qc_u_se3.valid_drain_hole_count == 1
            assert qc_u_se3.overall_status == "PASS"


def test_51_r4_p1_2r2_skirted_recessed_exterior_base_and_side_drain_ceiling() -> None:
    # 1. Solid 40x30x20 box with 3 mm perimeter rim at z=0 and central base lifted 0.5 mm / 3.0 mm -> FAIL
    for lift in (0.5, 3.0):
        xs = [0.0, 3.0, 37.0, 40.0]
        ys = [0.0, 3.0, 27.0, 30.0]
        zs = [0.0, lift, 20.0]
        occ = np.ones((3, 3, 2), dtype=bool)
        occ[1, 1, 0] = False  # recessed central exterior base lifted by `lift`
        v_rec, f_rec = _r4_voxel_block_mesh(xs, ys, zs, occ)
        qc_rec = evaluate_hollow_print_readiness(
            v_rec, f_rec,
            build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
            min_wall_thickness_mm=1.5, min_base_contact_area_mm2=200.0, max_base_planarity_tol_mm=0.3,
            drain_holes=(), min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=False,
        )
        assert qc_rec.base_planarity_ok is False
        assert qc_rec.base_planarity_error_mm == pytest.approx(lift, abs=1e-6)
        assert qc_rec.overall_status == "FAIL"

    # 2. Solid 40x30x20 box with 1.5 mm recessed central base + exact 45-deg chamfer skirt -> FAIL
    v_ch = np.array(
        [
            [0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [40.0, 30.0, 0.0], [0.0, 30.0, 0.0],
            [0.0, 0.0, 20.0], [40.0, 0.0, 20.0], [40.0, 30.0, 20.0], [0.0, 30.0, 20.0],
            [3.0, 3.0, 0.0], [37.0, 3.0, 0.0], [37.0, 27.0, 0.0], [3.0, 27.0, 0.0],
            [4.5, 4.5, 1.5], [35.5, 4.5, 1.5], [35.5, 25.5, 1.5], [4.5, 25.5, 1.5],
        ],
        dtype=np.float64,
    )
    f_ch_list: list[list[int]] = [[4, 5, 6], [4, 6, 7], [12, 15, 14], [12, 14, 13]]
    for i in range(4):
        j = (i + 1) % 4
        f_ch_list.extend([[i, j, 4 + j], [i, 4 + j, 4 + i]])
        f_ch_list.extend([[i, 8 + i, 8 + j], [i, 8 + j, j]])
        f_ch_list.extend([[8 + i, 12 + i, 12 + j], [8 + i, 12 + j, 8 + j]])
    f_ch = np.asarray(f_ch_list, dtype=np.int64)
    qc_ch = evaluate_hollow_print_readiness(
        v_ch, f_ch,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=200.0, max_base_planarity_tol_mm=0.3,
        drain_holes=(), min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=False,
    )
    assert qc_ch.base_planarity_ok is False
    assert qc_ch.base_planarity_error_mm == pytest.approx(1.5, abs=1e-6)
    assert qc_ch.overall_status == "FAIL"

    # 3. 1-comp hollow box (is_hollow=True) with 2.0 mm recessed central exterior base -> FAIL (plan_err == 2.0 mm)
    xs_h = [0.0, 3.0, 18.0, 22.0, 37.0, 40.0]
    ys_h = [0.0, 3.0, 13.0, 17.0, 27.0, 30.0]
    zs_h = [0.0, 2.0, 4.0, 18.0, 20.0]
    occ_h = np.ones((5, 5, 4), dtype=bool)
    occ_h[1:4, 1:4, 0] = False  # 2.0 mm recessed exterior central base
    occ_h[1:4, 1:4, 2] = False  # interior hollow cavity z in [4, 18]
    occ_h[2, 2, 1] = False      # physical base drain through central base wall z in [2, 4]
    v_hrec, f_hrec = _r4_voxel_block_mesh(xs_h, ys_h, zs_h, occ_h)
    qc_hrec = evaluate_hollow_print_readiness(
        v_hrec, f_hrec,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=200.0, max_base_planarity_tol_mm=0.3,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 2.0), 2.0),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_hrec.base_planarity_ok is False
    assert qc_hrec.base_planarity_error_mm == pytest.approx(2.0, abs=1e-6)
    assert qc_hrec.overall_status == "FAIL"

    # 4. Flat-base hollow box (z=8 ceiling, H=20) with side drain (z in [4, 8]) -> plan_err == 0.0, PASS
    xs_s = [0.0, 2.0, 38.0, 40.0]
    ys_s = [0.0, 2.0, 13.0, 17.0, 28.0, 30.0]
    zs_s = [0.0, 2.0, 4.0, 8.0, 20.0]
    occ_s = np.ones((3, 5, 4), dtype=bool)
    occ_s[1, 1:4, 1:3] = False  # cavity z in [2, 8]
    occ_s[0, 2, 2] = False      # side drain z in [4, 8], y in [13, 17]
    v_sd, f_sd = _r4_voxel_block_mesh(xs_s, ys_s, zs_s, occ_s)
    qc_sd = evaluate_hollow_print_readiness(
        v_sd, f_sd,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN_SD", (0.0, 15.0, 6.0), 2.0, axis_lps=(1.0, 0.0, 0.0)),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_sd.base_planarity_error_mm < 1e-12
    assert qc_sd.base_planarity_ok is True
    assert qc_sd.valid_drain_hole_count == 1
    assert qc_sd.overall_status == "PASS"


def test_52_r4_p1_3r2_side_drain_cavity_heights_and_solid_baffle_labyrinth_rejected() -> None:
    # 1. Valid 40x30x20 hollow box with side drain at mid-cavity z=10 (z in [7.5, 12.5]) -> PASS (no crash!)
    xs = [0.0, 2.0, 38.0, 40.0]
    ys = [0.0, 2.0, 12.5, 17.5, 28.0, 30.0]
    zs20 = [0.0, 2.0, 7.5, 12.5, 18.0, 20.0]
    occ20 = np.ones((3, 5, 5), dtype=bool)
    occ20[1, 1:4, 1:4] = False
    occ20[0, 2, 2] = False  # 5x5 mm (r=2.5) side drain centered at z=10
    v20, f20 = _r4_voxel_block_mesh(xs, ys, zs20, occ20)
    qc20 = evaluate_hollow_print_readiness(
        v20, f20,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN20", (0.0, 15.0, 10.0), 2.5, axis_lps=(1.0, 0.0, 0.0)),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc20.overall_status == "PASS"
    assert qc20.valid_drain_hole_count == 1

    # 2. Realistic dental-height 40x30x12 hollow box with low side drain z=4.5 (z in [2.5, 6.5] across mid z=6.0) -> PASS
    ys12 = [0.0, 2.0, 13.0, 17.0, 28.0, 30.0]
    zs12 = [0.0, 2.0, 2.5, 6.5, 10.0, 12.0]
    occ12 = np.ones((3, 5, 5), dtype=bool)
    occ12[1, 1:4, 1:4] = False
    occ12[0, 2, 2] = False  # 4x4 mm (r=2.0) low side drain z in [2.5, 6.5]
    v12, f12 = _r4_voxel_block_mesh(xs, ys12, zs12, occ12)
    qc12 = evaluate_hollow_print_readiness(
        v12, f12,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN12", (0.0, 15.0, 4.5), 2.0, axis_lps=(1.0, 0.0, 0.0)),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc12.overall_status == "PASS"
    assert qc12.valid_drain_hole_count == 1

    # 3. 100% solid genus-0 overhanging baffle-labyrinth with open 6x20 mm side corridor -> REJECTED (PrintModelError)
    # Build a solid block z in [0, 20] with solid floor [0, 4] and solid roof [16, 20], and an L/U-shaped
    # open side corridor at z in [4, 16] with overlapping inner baffle wing (wraps 360 deg azimuthally, 0 closed loop!).
    xs_b = [0.0, 4.0, 10.0, 16.0, 24.0, 30.0, 36.0, 40.0]
    ys_b = [0.0, 4.0, 10.0, 16.0, 22.0, 26.0, 30.0]
    zs_b = [0.0, 4.0, 16.0, 20.0]
    occ_b = np.ones((7, 6, 3), dtype=bool)
    # Open side corridor enters at x=40, y in [10, 16] (iy=2), turns up to y in [16, 22] (iy=3) behind a baffle wing,
    # then goes left into central bay x in [10, 30], y in [10, 22], leaving an open path to exterior air at x=40!
    occ_b[5:7, 2, 1] = False     # side entry corridor x in [30, 40], y in [10, 16]
    occ_b[5, 3, 1] = False       # turn behind baffle x in [30, 36], y in [16, 22]
    occ_b[2:5, 3, 1] = False     # upper hallway x in [10, 30], y in [16, 22]
    occ_b[2:4, 2, 1] = False     # inner bay x in [10, 24], y in [10, 16] (baffle at ix=4, iy=2 blocks direct view!)
    v_baf, f_baf = _r4_voxel_block_mesh(xs_b, ys_b, zs_b, occ_b)
    with pytest.raises(PrintModelError):
        evaluate_hollow_print_readiness(
            v_baf, f_baf,
            build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
            min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
            drain_holes=(DrainHoleSpec("DRN_B", (20.0, 13.0, 0.0), 2.0),),
            min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
        )


def test_53_r4_p1_4r2_asymmetric_roof_v_notch_and_mixed_2comp_outer_audit() -> None:
    # 1. 1-comp hollow box (2.0 mm nominal wall) with 0.25 mm asymmetric roof V-notch (62 deg + 88 deg walls) -> FAIL
    # Build via clean prism-with-roof-notch + interior cavity + base drain (watertight, exact 62 & 88 deg slopes)
    z_tip = 18.25  # 0.25 mm above cavity ceiling at z=18.00
    dx_62 = (20.0 - z_tip) / math.tan(math.radians(62.0))  # ~0.9305 mm
    dx_88 = (20.0 - z_tip) / math.tan(math.radians(88.0))  # ~0.0611 mm
    x_tip = 12.0
    xs_n = [0.0, 2.0, x_tip - dx_62, x_tip, x_tip + dx_88, 18.0, 22.0, 38.0, 40.0]
    ys_n = [0.0, 2.0, 13.0, 17.0, 28.0, 30.0]
    zs_n = [0.0, 2.0, 18.0, 20.0]
    occ_n = np.ones((8, 5, 3), dtype=bool)
    occ_n[1:7, 1:4, 1] = False  # interior cavity z in [2, 18]
    occ_n[5, 2, 0] = False      # physical 4x4 mm base drain x in [18,22], y in [13,17], z in [0,2]
    v_vn, f_vn = _r4_voxel_block_mesh(xs_n, ys_n, zs_n, occ_n)
    # Depress the outer roof ridge line at x == x_tip, z == 20.0 down to z == 18.25 -> exact 62 deg & 88 deg V-notch!
    for vi in range(len(v_vn)):
        if abs(v_vn[vi, 0] - x_tip) < 1e-9 and abs(v_vn[vi, 2] - 20.0) < 1e-9:
            v_vn[vi, 2] = z_tip
    qc_vn = evaluate_hollow_print_readiness(
        v_vn, f_vn,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN_VN", (20.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_vn.wall_thickness_ok is False
    assert qc_vn.measured_min_wall_thickness_mm == pytest.approx(0.25, abs=0.02)
    assert qc_vn.overall_status == "FAIL"

    # SE(3) 1000 mm invariance on the 0.25 mm V-notch
    mat = _rigid_1000mm(9431)
    qc_vn_se3 = evaluate_hollow_print_readiness(
        frames.apply(mat, v_vn), f_vn,
        build_plate_normal_lps=mat[:3, :3] @ np.array([0.0, 0.0, 1.0]),
        base_plane_point_lps=_apply_se3_pt(mat, (0.0, 0.0, 0.0)),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN_VN", _apply_se3_pt(mat, (20.0, 15.0, 0.0)), 2.0),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_vn_se3.measured_min_wall_thickness_mm == pytest.approx(qc_vn.measured_min_wall_thickness_mm, abs=1e-9)
    assert qc_vn_se3.overall_status == "FAIL"

    # 2. Mixed 2-comp mesh: f_outer has physical-drain Cavity 1 (0.25 mm thin roof) + enclosed f_inner Cavity 2 (2.0 mm)
    xs_m = [0.0, 2.0, 7.0, 11.0, 18.0, 40.0]
    ys_m = [0.0, 2.0, 13.0, 17.0, 28.0, 30.0]
    zs_m = [0.0, 2.0, 19.75, 20.0]  # 0.25 mm roof above Cavity 1!
    occ_m = np.ones((5, 5, 3), dtype=bool)
    occ_m[1:4, 1:4, 1] = False  # Cavity 1 in f_outer: x in [2, 18], y in [2, 28], z in [2, 19.75]
    occ_m[2, 2, 0] = False      # physical drain into Cavity 1: x in [7, 11], y in [13, 17]
    vo_m, fo_m = _r4_voxel_block_mesh(xs_m, ys_m, zs_m, occ_m)
    vi_m, fi_m = _box_mesh(22.0, 38.0, 2.0, 28.0, 2.0, 18.0, invert=True)  # Cavity 2: 2.0 mm wall everywhere
    v_mix = np.vstack([vo_m, vi_m])
    f_mix = np.vstack([fo_m, fi_m + len(vo_m)])
    # Vent ONLY Cavity 2 -> must catch BOTH thin 0.25 mm roof AND unvented Cavity 1 (cavity_count==2, vented==1)!
    qc_mix_fail = evaluate_hollow_print_readiness(
        v_mix, f_mix,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN_C2", (30.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_mix_fail.wall_thickness_ok is False
    assert qc_mix_fail.measured_min_wall_thickness_mm == pytest.approx(0.25, abs=1e-6)
    assert qc_mix_fail.cavity_count == 2
    assert qc_mix_fail.vented_cavity_count == 1
    assert qc_mix_fail.suction_cup_relief_ok is False
    assert qc_mix_fail.overall_status == "FAIL"

    # Thickened mixed 2-comp mesh (2.0 mm roof on Cavity 1 + both Cavity 1 & Cavity 2 vented) -> PASS!
    zs_m_ok = [0.0, 2.0, 18.0, 20.0]
    vo_ok, fo_ok = _r4_voxel_block_mesh(xs_m, ys_m, zs_m_ok, occ_m)
    v_mix_ok = np.vstack([vo_ok, vi_m])
    f_mix_ok = np.vstack([fo_ok, fi_m + len(vo_ok)])
    qc_mix_pass = evaluate_hollow_print_readiness(
        v_mix_ok, f_mix_ok,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(
            DrainHoleSpec("DRN_C1", (9.0, 15.0, 0.0), 2.0),
            DrainHoleSpec("DRN_C2", (30.0, 15.0, 0.0), 2.0),
        ),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    assert qc_mix_pass.cavity_count == 2
    assert qc_mix_pass.vented_cavity_count == 2
    assert qc_mix_pass.measured_min_wall_thickness_mm == pytest.approx(2.0, abs=1e-6)
    assert qc_mix_pass.overall_status == "PASS"


def test_54_r4_p2_1r2_tiny_non_encircling_loop_on_flared_die_rejected() -> None:
    v_fl, f_fl = _frustum_die_mesh(r_base=4.0, r_top=5.5, z_base=0.0, z_top=10.0, n_seg=32)
    th = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    tiny_loop = np.column_stack([0.2 * np.cos(th), 0.2 * np.sin(th), np.full(24, 9.9)])
    with pytest.raises(ToothIsolationError):
        evaluate_isolated_die_insertion_qc(
            v_fl, f_fl, draw_axis_lps=(0.0, 0.0, 1.0), margin_loop_lps=tiny_loop,
            max_undercut_area_fraction=0.05, max_margin_turn_deg=25.0,
        )
    mat = _rigid_1000mm(9441)
    with pytest.raises(ToothIsolationError):
        evaluate_isolated_die_insertion_qc(
            frames.apply(mat, v_fl), f_fl,
            draw_axis_lps=mat[:3, :3] @ np.array([0.0, 0.0, 1.0]),
            margin_loop_lps=frames.apply(mat, tiny_loop),
            max_undercut_area_fraction=0.05, max_margin_turn_deg=25.0,
        )


@pytest.mark.parametrize(
    "bad_token",
    [
        "01DOB2000",
        "123SSN4567",
        "091SDT2345",
        "01BN12345",
        "A1DOB2",
        "X9BN8",
        "D__2",
        "GV_850",
        "OtherPatientNames",
        "PatientBirthDate",
        "AccessionNumber",
        "StudyID",
    ],
)
def test_55_r4_p2_2r2_digit_embedded_phi_tokens_blocked_zero_echo(bad_token: str) -> None:
    with pytest.raises(ModelBuilderQCError) as e_lab:
        print_model_and_die_qc_summary(lab_code=bad_token)
    assert bad_token not in str(e_lab.value)

    with pytest.raises(PrintModelError) as e_mnt:
        ArticulatorMountSpec(bad_token, (0.0, 0.0, 0.0), 2.0)
    assert bad_token not in str(e_mnt.value)

    with pytest.raises(PrintModelError) as e_drn:
        DrainHoleSpec(bad_token, (0.0, 0.0, 0.0), 2.0)
    assert bad_token not in str(e_drn.value)


def test_56_r4_p3_1r2_forged_hollow_drain_cavity_invariants_rejected() -> None:
    # 1. Forged is_hollow=True, valid_drain_hole_count=1, vented_cavity_count=0 -> rejected by validate() & summary()
    v_h, f_h = _hollow_box_mesh()
    qc_base = evaluate_hollow_print_readiness(
        v_h, f_h,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=True,
    )
    object.__setattr__(qc_base, "vented_cavity_count", 0)
    object.__setattr__(qc_base, "suction_cup_relief_ok", False)
    object.__setattr__(qc_base, "failed_checks", ("suction_cup_relief",))
    object.__setattr__(qc_base, "overall_status", "FAIL")
    with pytest.raises(PrintModelError):
        HollowPrintReadinessQC.validate(qc_base)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(print_qc=qc_base)

    # 2. Forged is_hollow=False, valid_drain_hole_count=1, cavity_count=1, vented_cavity_count=1 -> rejected!
    v_s, f_s = _box_mesh(0.0, 40.0, 0.0, 30.0, 0.0, 20.0)
    qc_sol = evaluate_hollow_print_readiness(
        v_s, f_s,
        build_plate_normal_lps=(0.0, 0.0, 1.0), base_plane_point_lps=(0.0, 0.0, 0.0),
        min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.1,
        drain_holes=(DrainHoleSpec("DRN1", (20.0, 15.0, 0.0), 2.0),),
        min_drain_radius_mm=1.5, articulator_mounts=(), min_mount_edge_margin_mm=1.0, is_hollow=False,
    )
    assert qc_sol.valid_drain_hole_count == 0 and qc_sol.vented_cavity_count == 0
    object.__setattr__(qc_sol, "valid_drain_hole_count", 1)
    object.__setattr__(qc_sol, "cavity_count", 1)
    object.__setattr__(qc_sol, "vented_cavity_count", 1)
    with pytest.raises(PrintModelError):
        HollowPrintReadinessQC.validate(qc_sol)
    with pytest.raises(ModelBuilderQCError):
        print_model_and_die_qc_summary(print_qc=qc_sol)


# ---------------------------------------------------------------------------
# V2-90 R5 Regression Tests (Closing FINAL 2 P1 from AUDIT-V290R3: P1-1R3 & P1-2R3)
# ---------------------------------------------------------------------------


def _r5_thick_plinth_hollow_box(
    bore_profile: Sequence[tuple[float, float]],
    *,
    lx: float = 40.0,
    ly: float = 30.0,
    lz: float = 30.0,
    wall: float = 2.0,
    z_cav0: float = 20.0,
    z_cav1: float = 28.0,
    n_seg: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed 1-comp hollow box with thick plinth z in [0, z_cav0] and interior cavity z in [z_cav0, z_cav1]."""
    cx, cy = 0.5 * lx, 0.5 * ly
    th = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    dx, dy = np.cos(th), np.sin(th)
    t_out = np.minimum(
        np.where(np.abs(dx) > 1e-12, (0.5 * lx) / np.maximum(np.abs(dx), 1e-12), 1e9),
        np.where(np.abs(dy) > 1e-12, (0.5 * ly) / np.maximum(np.abs(dy), 1e-12), 1e9),
    )
    t_in = np.minimum(
        np.where(np.abs(dx) > 1e-12, (0.5 * lx - wall) / np.maximum(np.abs(dx), 1e-12), 1e9),
        np.where(np.abs(dy) > 1e-12, (0.5 * ly - wall) / np.maximum(np.abs(dy), 1e-12), 1e9),
    )
    ox, oy = cx + t_out * dx, cy + t_out * dy
    ix, iy = cx + t_in * dx, cy + t_in * dy
    rings = (
        [
            np.column_stack([ox, oy, np.full(n_seg, 0.0)]),
            np.column_stack([ox, oy, np.full(n_seg, lz)]),
        ]
        + [np.column_stack([cx + r * dx, cy + r * dy, np.full(n_seg, z)]) for z, r in bore_profile]
        + [
            np.column_stack([ix, iy, np.full(n_seg, z_cav0)]),
            np.column_stack([ix, iy, np.full(n_seg, z_cav1)]),
        ]
    )
    n_rings = len(rings)
    v = np.vstack(rings + [np.array([[cx, cy, lz], [cx, cy, z_cav1]], dtype=np.float64)])
    id_top, id_cceil = n_rings * n_seg, n_rings * n_seg + 1
    faces: list[list[int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        faces.append([i, j, n_seg + j])
        faces.append([i, n_seg + j, n_seg + i])
        faces.append([n_seg + i, n_seg + j, id_top])
    chain = [0] + list(range(2, n_rings))
    for k in range(len(chain) - 1):
        ra, rb = chain[k], chain[k + 1]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            faces.append([ra * n_seg + i, rb * n_seg + i, rb * n_seg + j])
            faces.append([ra * n_seg + i, rb * n_seg + j, ra * n_seg + j])
    last_r = chain[-1]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        faces.append([last_r * n_seg + i, id_cceil, last_r * n_seg + j])
    return v, np.asarray(faces, dtype=np.int64)


def test_57_r5_p1_1r3_floating_cavity_pinhole_and_funnel_rejected_se3() -> None:
    # P1-1R3(a): Floating interior-cavity DrainHoleSpec at z=3.55 / 3.5 (axis=None OR horizontal (1,0,0))
    # inside 40x30x20 hollow box (wall=2.0) with ONLY 0.1 mm / 0.01 mm pinhole or 3.0->0.1 mm funnel -> FAIL (7/7 SE(3))
    cases = (
        (0.10, None, (20.0, 15.0, 3.55)),
        (0.01, None, (20.0, 15.0, 3.55)),
        (3.0, 0.10, (20.0, 15.0, 3.50)),
    )
    for hr, nr, pt in cases:
        vm, fm = _r3_single_comp_hollow_box_with_base_hole(
            40.0, 30.0, 20.0, wall=2.0, z_ceil=18.0, hole_r=hr, neck_r=nr, n_seg=24
        )
        for ax_base in (None, (1.0, 0.0, 0.0)):
            seeds = (None, 9501, 9502, 9503, 9504, 9505, 9506) if hr == 0.10 else (None, 9507, 9508)
            for seed in seeds:
                if seed is None:
                    vv, nn, p0 = vm, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)
                    dh = DrainHoleSpec("DRN_1", pt, 1.5, axis_lps=ax_base)
                else:
                    mat = _rigid_1000mm(seed)
                    vv = frames.apply(mat, vm)
                    nn = tuple(float(x) for x in (mat[:3, :3] @ np.array([0.0, 0.0, 1.0])))
                    p0 = _apply_se3_pt(mat, (0.0, 0.0, 0.0))
                    ax_t = None if ax_base is None else tuple(float(x) for x in (mat[:3, :3] @ np.asarray(ax_base)))
                    dh = DrainHoleSpec("DRN_1", _apply_se3_pt(mat, pt), 1.5, axis_lps=ax_t)
                qc = evaluate_hollow_print_readiness(
                    vv, fm,
                    build_plate_normal_lps=nn, base_plane_point_lps=p0,
                    min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.3,
                    drain_holes=(dh,), min_drain_radius_mm=1.5, articulator_mounts=(),
                    min_mount_edge_margin_mm=1.0, is_hollow=True,
                )
                assert qc.valid_drain_hole_count == 0
                assert qc.suction_cup_relief_ok is False
                assert qc.overall_status == "FAIL"


def test_58_r5_p1_1r3_thick_plinth_pinch_rejected_and_curved_u_arch_lingual_passes_se3() -> None:
    # 1. P1-1R3(b): 40x30x30 hollow box with 20 mm thick plinth, bore r=3.0 to z=14.1 tapering to 0.1 mm pinch at z=[17.5,20.0]
    #    PLUS bulbous chamber inside plinth + 0.1 mm pinch -> valid_drains=0, FAIL (identity + SE(3) 1000 mm)
    plinth_profiles = (
        [(0.0, 3.0), (14.1, 3.0), (17.5, 0.10), (20.0, 0.10)],
        [(0.0, 3.0), (2.0, 12.0), (14.0, 12.0), (17.5, 0.10), (20.0, 0.10)],
    )
    for prof in plinth_profiles:
        v_tp, f_tp = _r5_thick_plinth_hollow_box(prof)
        for seed in (None, 9511, 9512):
            if seed is None:
                vv, nn, p0 = v_tp, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)
                dh = DrainHoleSpec("DRN_1", (20.0, 15.0, 0.0), 3.0)
            else:
                mat = _rigid_1000mm(seed)
                vv = frames.apply(mat, v_tp)
                nn = tuple(float(x) for x in (mat[:3, :3] @ np.array([0.0, 0.0, 1.0])))
                p0 = _apply_se3_pt(mat, (0.0, 0.0, 0.0))
                dh = DrainHoleSpec("DRN_1", _apply_se3_pt(mat, (20.0, 15.0, 0.0)), 3.0)
            qc_tp = evaluate_hollow_print_readiness(
                vv, f_tp,
                build_plate_normal_lps=nn, base_plane_point_lps=p0,
                min_wall_thickness_mm=1.5, min_base_contact_area_mm2=800.0, max_base_planarity_tol_mm=0.3,
                drain_holes=(dh,), min_drain_radius_mm=1.5, articulator_mounts=(),
                min_mount_edge_margin_mm=1.0, is_hollow=True,
            )
            assert qc_tp.valid_drain_hole_count == 0
            assert qc_tp.suction_cup_relief_ok is False
            assert qc_tp.overall_status == "FAIL"

    # 2. P1-1R3(c): Curved hollow U-arch (wall=2.0) with valid 4x4 mm (r=2.0) lingual drain (8 mm clear behind mouth),
    #    where an anterior palatal arch curve passes within 1.0 mm of extended -d_bore at 8-14 mm away -> PASS (+ SE(3))
    xs = [0.0, 2.0, 8.0, 10.0, 18.0, 24.0, 26.0, 32.0, 34.0]
    ys = [0.0, 2.0, 8.0, 10.0, 17.0, 18.0, 19.0, 22.0, 28.0, 30.0]
    zs = [0.0, 2.0, 4.0, 8.0, 18.0, 20.0]
    occ = np.ones((len(xs) - 1, len(ys) - 1, len(zs) - 1), dtype=bool)
    occ[3:5, 3:, :] = False          # open tongue bay x in [10, 24], y in [10, 30]
    occ[4, 3:6, :] = True            # curved anterior palatal arch bulge at x in [18, 24], y in [10, 19] (1.0 mm from y=20)
    occ[1:2, 1:8, 1:4] = False       # left arm cavity
    occ[1:7, 1:2, 1:4] = False       # anterior bridge cavity
    occ[6:7, 1:8, 1:4] = False       # right arm cavity (hits -d_bore at x=24 -> back_hits[0] == 14 mm)
    occ[2, 5:7, 2] = False           # physical 4x4 mm lingual drain at x in [8, 10], y in [18, 22], z in [4, 8]
    v_cu, f_cu = _r4_voxel_block_mesh(xs, ys, zs, occ)

    for seed in (None, 9513, 9514):
        for ax_base in ((-1.0, 0.0, 0.0), None):
            if seed is None:
                vv, nn, p0 = v_cu, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)
                dh = DrainHoleSpec("DRN_CU", (10.0, 20.0, 6.0), 2.0, axis_lps=ax_base)
            else:
                mat = _rigid_1000mm(seed)
                vv = frames.apply(mat, v_cu)
                nn = tuple(float(x) for x in (mat[:3, :3] @ np.array([0.0, 0.0, 1.0])))
                p0 = _apply_se3_pt(mat, (0.0, 0.0, 0.0))
                ax_t = None if ax_base is None else tuple(float(x) for x in (mat[:3, :3] @ np.asarray(ax_base)))
                dh = DrainHoleSpec("DRN_CU", _apply_se3_pt(mat, (10.0, 20.0, 6.0)), 2.0, axis_lps=ax_t)
            qc_cu = evaluate_hollow_print_readiness(
                vv, f_cu,
                build_plate_normal_lps=nn, base_plane_point_lps=p0,
                min_wall_thickness_mm=1.5, min_base_contact_area_mm2=500.0, max_base_planarity_tol_mm=0.1,
                drain_holes=(dh,), min_drain_radius_mm=1.5, articulator_mounts=(),
                min_mount_edge_margin_mm=1.0, is_hollow=True,
            )
            assert qc_cu.valid_drain_hole_count == 1
            assert qc_cu.suction_cup_relief_ok is True
            assert qc_cu.overall_status == "PASS"


def test_59_r5_p1_2r3_hollow_recessed_base_with_inward_skirt_lip_caught_se3() -> None:
    # P1-2R3: 40x30x24 hollow box (wall=2.0) with 4.0 mm recessed central base (z=4.0) and a 2.0 mm-thick
    # inward skirt lip on ONE edge (x=3..6, z=0..2; 91% open to build plate), PLUS 60%-coverage lip variant -> FAIL (plan_err=4.0)!
    configs = (
        ([0.0, 3.0, 6.0, 18.0, 22.0, 37.0, 40.0], (20.0, 15.0, 4.0)),
        ([0.0, 3.0, 23.0, 26.0, 30.0, 37.0, 40.0], (28.0, 15.0, 4.0)),
    )
    ys = [0.0, 3.0, 13.0, 17.0, 27.0, 30.0]
    zs = [0.0, 2.0, 4.0, 6.0, 22.0, 24.0]
    for xs, d_pt in configs:
        occ = np.ones((len(xs) - 1, len(ys) - 1, len(zs) - 1), dtype=bool)
        occ[1:5, 1:4, 0:2] = False   # 4.0 mm recessed central exterior base
        occ[1, 1:4, 0] = True        # 2.0 mm inward skirt lip on one edge
        occ[1:5, 1:4, 3] = False     # hollow interior cavity z in [6, 22]
        occ[3, 2, 2] = False         # physical 4x4 mm base drain through central base wall z in [4, 6]
        v_lip, f_lip = _r4_voxel_block_mesh(xs, ys, zs, occ)
        for seed in (None, 9521, 9522):
            if seed is None:
                vv, nn, p0 = v_lip, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)
                dh = DrainHoleSpec("DRN_LIP", d_pt, 2.0)
            else:
                mat = _rigid_1000mm(seed)
                vv = frames.apply(mat, v_lip)
                nn = tuple(float(x) for x in (mat[:3, :3] @ np.array([0.0, 0.0, 1.0])))
                p0 = _apply_se3_pt(mat, (0.0, 0.0, 0.0))
                dh = DrainHoleSpec("DRN_LIP", _apply_se3_pt(mat, d_pt), 2.0)
            qc_lip = evaluate_hollow_print_readiness(
                vv, f_lip,
                build_plate_normal_lps=nn, base_plane_point_lps=p0,
                min_wall_thickness_mm=1.5, min_base_contact_area_mm2=200.0, max_base_planarity_tol_mm=0.3,
                drain_holes=(dh,), min_drain_radius_mm=1.5, articulator_mounts=(),
                min_mount_edge_margin_mm=1.0, is_hollow=True,
            )
            assert qc_lip.base_planarity_ok is False
            assert qc_lip.base_planarity_error_mm == pytest.approx(4.0, abs=1e-6)
            assert qc_lip.valid_drain_hole_count == 1
            assert qc_lip.overall_status == "FAIL"
            assert "base_planarity" in qc_lip.failed_checks
