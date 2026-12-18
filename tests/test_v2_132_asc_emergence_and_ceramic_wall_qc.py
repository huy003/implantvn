"""Wave 15 Work Package V2-132 tests:
- BSP-M5-06 / BSP-M7-05: Angulated Screw-Channel (ASC) Emergence-Zone, Facial-Esthetic Exit &
  Restorative Ceramic Wall-Thickness QC (`ivn/asc_emergence_qc.py`)
- Chairside tamper-proof, monkeypatch-proof read-only Slicer logic wrapper
  (`ImplantVNLib.logic.asc_emergence_step`)
"""
from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import importlib.util
import json
import math
import os
import sys
import types
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG_DIR = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(SLICER_PKG_DIR))

from ivn.asc_emergence_qc import (  # noqa: E402
    ASC_FAILURE_REASONS,
    ASC_FAILURE_REASONS_ORDER,
    AscEmergenceQC,
    AscEmergenceQCError,
    AscEmergenceThresholds,
    AscImplantSiteSpec,
    AscPhiF06Error,
    evaluate_asc_emergence_qc,
)
from ivn.phi_f06_guard import (  # noqa: E402
    DICOM_FORBIDDEN_IDENTIFIER_TAGS,
    PhiF06GuardError,
)
from ivn.review import Artifact, ReviewGraph  # noqa: E402

try:
    from ImplantVNLib.logic.asc_emergence_step import (  # noqa: E402
        AscEmergenceStepError,
        AscStepPhiF06Error,
        asc_emergence_diagnostics,
    )
except ModuleNotFoundError as _imp_exc:
    if _imp_exc.name != "pydicom":
        raise
    if "ImplantVNLib" not in sys.modules:
        _pkg_root = types.ModuleType("ImplantVNLib")
        _pkg_root.__path__ = [str(SLICER_PKG_DIR / "ImplantVNLib")]  # type: ignore[attr-defined]
        sys.modules["ImplantVNLib"] = _pkg_root
    if "ImplantVNLib.logic" not in sys.modules:
        _pkg_logic = types.ModuleType("ImplantVNLib.logic")
        _pkg_logic.__path__ = [str(SLICER_PKG_DIR / "ImplantVNLib" / "logic")]  # type: ignore[attr-defined]
        sys.modules["ImplantVNLib.logic"] = _pkg_logic
    _step_file = SLICER_PKG_DIR / "ImplantVNLib" / "logic" / "asc_emergence_step.py"
    _step_spec = importlib.util.spec_from_file_location("ImplantVNLib.logic.asc_emergence_step", _step_file)
    assert _step_spec is not None and _step_spec.loader is not None
    _step_mod = importlib.util.module_from_spec(_step_spec)
    sys.modules["ImplantVNLib.logic.asc_emergence_step"] = _step_mod
    _step_spec.loader.exec_module(_step_mod)
    AscEmergenceStepError = _step_mod.AscEmergenceStepError
    AscStepPhiF06Error = _step_mod.AscStepPhiF06Error
    asc_emergence_diagnostics = _step_mod.asc_emergence_diagnostics


# ---------------------------------------------------------------------------
# Helpers & exact analytical closed crown mesh generators
# ---------------------------------------------------------------------------


class _EvilInt(int):
    pass


class _EvilFloat(float):
    pass


class _EvilStr(str):
    def __new__(cls, clean: str, secret: str = "PatientName=NguyenVanA") -> "_EvilStr":
        obj = super().__new__(cls, clean)
        obj._secret = secret
        return obj

    def __str__(self) -> str:
        return self._secret


class _EvilList(list):
    pass


class _SubArray(np.ndarray):
    pass


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    q = q @ np.diag(d)
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def _snapshot_review_graph(g: ReviewGraph) -> Tuple[Dict[str, Tuple[str, int, str]], List[Dict[str, Any]]]:
    arts = {k: (v.state, v.version, v.kind) for k, v in g.a.items()}
    return arts, copy.deepcopy(g.log)


def _to_unwelded_stl_soup(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an indexed triangle mesh into an unwelded STL triangle soup ``(3*M, 3)``."""
    soup_v = np.ascontiguousarray(verts[faces].reshape(-1, 3), dtype=np.float64)
    soup_f = np.arange(len(soup_v), dtype=np.int64).reshape(-1, 3)
    return soup_v, soup_f


def _make_closed_box_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    invert: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed manifold axis-aligned box with exact outward normals (or inverted if ``invert=True``)."""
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
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # bottom (-Z)
            [4, 5, 6],
            [4, 6, 7],  # top (+Z)
            [0, 1, 5],
            [0, 5, 4],  # -Y (palatal)
            [2, 3, 7],
            [2, 7, 6],  # +Y (facial)
            [0, 4, 7],
            [0, 7, 3],  # -X
            [1, 2, 6],
            [1, 6, 5],  # +X
        ],
        dtype=np.int64,
    )
    if invert:
        faces = faces[:, ::-1].copy()
    return verts, faces


def _make_closed_cylinder_mesh(
    radius_mm: float,
    z0: float,
    z1: float,
    *,
    n_theta: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed watertight cylinder centered on +Z with shared top/bottom fan apex vertices at (0, 0, z)."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    verts: List[List[float]] = []
    for z in (z0, z1):
        for th in thetas:
            verts.append([radius_mm * math.cos(float(th)), radius_mm * math.sin(float(th)), float(z)])
    bot_c = len(verts)
    verts.append([0.0, 0.0, float(z0)])
    top_c = len(verts)
    verts.append([0.0, 0.0, float(z1)])

    faces: List[List[int]] = []
    for i in range(n_theta):
        j = (i + 1) % n_theta
        faces.append([i, j, n_theta + j])
        faces.append([i, n_theta + j, n_theta + i])
        faces.append([bot_c, j, i])
        faces.append([top_c, n_theta + i, n_theta + j])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_anterior_incisor_crown_mesh(
    *,
    half_md_mm: float = 4.0,
    y_palatal_cervical_mm: float = -3.2,
    y_facial_cervical_mm: float = 3.2,
    z_cingulum_mm: float = 3.0,
    y_incisal_palatal_mm: float = 0.2,
    y_incisal_facial_mm: float = 1.8,
    height_mm: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact closed watertight outward-oriented anterior maxillary central incisor prism (FDI 11).

    Sagittal 5-vertex tooth profile in ``(y_facial, z_coronal)`` extruded across ``x in [-half_md, +half_md]``:
      0: (y_palatal_cervical, 0)       -- palatal cervical margin
      1: (y_facial_cervical,  0)       -- labial/facial cervical margin
      2: (y_incisal_facial,   height)  -- facial-incisal line angle
      3: (y_incisal_palatal,  height)  -- palatal-incisal edge
      4: (y_palatal_cervical, z_cing)  -- palatal cingulum crest
    """
    profile_yz = [
        (y_palatal_cervical_mm, 0.0),
        (y_facial_cervical_mm, 0.0),
        (y_incisal_facial_mm, height_mm),
        (y_incisal_palatal_mm, height_mm),
        (y_palatal_cervical_mm, z_cingulum_mm),
    ]
    # Left (-X, indices 0..4) and Right (+X, indices 5..9).
    # In (y, z), profile_yz is counter-clockwise (area > 0), so e_y x e_z = +e_x:
    # Right (+X) cap uses CCW winding (5..9), Left (-X) cap uses reversed winding.
    verts: List[List[float]] = []
    for x_val in (-half_md_mm, +half_md_mm):
        for y_val, z_val in profile_yz:
            verts.append([x_val, y_val, z_val])

    faces: List[List[int]] = []
    # 5 extruded perimeter quads (outward normals):
    # For CCW loop in (y, z), edge p_k -> p_{k+1} has outward 2D normal (dz, -dy);
    #(-X -> +X) crossed with (0, dy, dz) gives (0, -dz, dy), so quad (R_k, L_k, L_{k+1}, R_{k+1}) points outward!
    for k in range(5):
        kn = (k + 1) % 5
        lk, lkn = k, kn
        rk, rkn = 5 + k, 5 + kn
        faces.append([rk, lk, lkn])
        faces.append([rk, lkn, rkn])

    # Left (-X) cap (convex pentagon fan 0-2-1, 0-3-2, 0-4-3)
    faces.extend([[0, 2, 1], [0, 3, 2], [0, 4, 3]])
    # Right (+X) cap (convex pentagon fan 5-6-7, 5-7-8, 5-8-9)
    faces.extend([[5, 6, 7], [5, 7, 8], [5, 8, 9]])

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_box_with_narrow_facial_concavity(
    *,
    half_x: float = 3.5,
    y_palatal: float = -3.5,
    y_facial: float = 3.5,
    z0: float = 0.0,
    z1: float = 10.0,
    pit_x: float = 0.07,
    pit_z: float = 5.37,
    pit_y_tip: float = 1.40,
    pit_width_mm: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed watertight box whose +Y facial wall has a narrow ``0.1 mm`` inward concavity poking to ``pit_y_tip``."""
    hw = 0.5 * pit_width_mm
    verts = np.array(
        [
            [-half_x, y_palatal, z0],  # 0
            [+half_x, y_palatal, z0],  # 1
            [+half_x, y_facial, z0],   # 2
            [-half_x, y_facial, z0],   # 3
            [-half_x, y_palatal, z1],  # 4
            [+half_x, y_palatal, z1],  # 5
            [+half_x, y_facial, z1],   # 6
            [-half_x, y_facial, z1],   # 7
            # Inner 0.1 mm rim on +Y facial wall (3->2->6->7 viewed from +Y has +X left, +Z up)
            [pit_x - hw, y_facial, pit_z - hw],  # 8 (bottom-left in (-x, +z) -> Wait: use exact (x, z))
            [pit_x + hw, y_facial, pit_z - hw],  # 9
            [pit_x + hw, y_facial, pit_z + hw],  # 10
            [pit_x - hw, y_facial, pit_z + hw],  # 11
            [pit_x, pit_y_tip, pit_z],           # 12 inward concavity apex!
        ],
        dtype=np.float64,
    )
    # Verify +Y face normal: on original box, +Y face was [2, 3, 7], [2, 7, 6].
    # Check (v3 - v2) x (v7 - v2) = (-2*hx, 0, 0) x (-2*hx, 0, dz) = (0, +2*hx*dz, 0) -> +Y outward!
    # In (x, z) coordinates, e_z x e_x = +e_y, so clockwise in (x, z) gives +Y outward normal:
    # Outer loop in (x, z): 3(-hx, z0) -> 7(-hx, z1) -> 6(+hx, z1) -> 2(+hx, z0) is clockwise in (x, z)!
    # Inner loop matching clockwise in (x, z): 8(-hw, -hw) -> 11(-hw, +hw) -> 10(+hw, +hw) -> 9(+hw, -hw)!
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # bottom (-Z)
            [4, 5, 6],
            [4, 6, 7],  # top (+Z)
            [0, 1, 5],
            [0, 5, 4],  # -Y
            [0, 4, 7],
            [0, 7, 3],  # -X
            [1, 2, 6],
            [1, 6, 5],  # +X
            # Subdivided +Y facial wall around the 0.1 mm square opening:
            [3, 7, 11],
            [3, 11, 8],
            [7, 6, 10],
            [7, 10, 11],
            [6, 2, 9],
            [6, 9, 10],
            [2, 3, 8],
            [2, 8, 9],
            # 4 inward pyramid faces of the 0.1 mm facial concavity (outward from solid points into the pit +Y!):
            [8, 11, 12],
            [11, 10, 12],
            [10, 9, 12],
            [9, 8, 12],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _make_c_shaped_overhang_crown_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """Closed single-component C-shaped overhanging crown where a vertical bore at (0, 0) exits at z=5 and re-enters overhang at z=7..9."""
    # Extrude a 2D C-polygon in (y, z) across x in [-3, +3]:
    # Counter-clockwise in (y, z):
    # (-3, 0) -> (+3, 0) -> (+3, 4) -> (-1, 4) -> (-1, 7) -> (+2, 7) -> (+2, 10) -> (-3, 10)
    # Wait: along y=0, z goes inside [0, 4], exits at z=4 into pocket (4, 7), and re-enters overhang [7, 10]!
    prof = [
        (-3.0, 0.0),   # 0
        (3.0, 0.0),    # 1
        (3.0, 4.0),    # 2
        (-1.5, 4.0),   # 3
        (-1.5, 7.0),   # 4
        (2.5, 7.0),    # 5
        (2.5, 10.0),   # 6
        (-3.0, 10.0),  # 7
    ]
    n_p = len(prof)
    verts: List[List[float]] = []
    for xv in (-3.0, 3.0):
        for yv, zv in prof:
            verts.append([xv, yv, zv])

    faces: List[List[int]] = []
    for k in range(n_p):
        kn = (k + 1) % n_p
        rk, rkn = n_p + k, n_p + kn
        faces.append([rk, k, kn])
        faces.append([rk, kn, rkn])

    # Decompose non-convex C-polygon into 3 convex rectangles in (y, z):
    # Bottom bar [0, 1, 2, 3'] -> split using existing vertices:
    # Triangulation of CCW C-polygon (0..7):
    # Triangles in CCW order (verified non-overlapping inside C):
    ccw_tris = [
        (0, 1, 2),
        (0, 2, 3),
        (0, 3, 4),
        (0, 4, 7),
        (4, 5, 6),
        (4, 6, 7),
    ]
    for a, b, c in ccw_tris:
        faces.append([a, c, b])  # Left (-X) cap
        faces.append([n_p + a, n_p + b, n_p + c])  # Right (+X) cap

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _default_thresholds(**overrides: Any) -> AscEmergenceThresholds:
    kw: Dict[str, Any] = dict(
        max_allowed_asc_angle_deg=25.0,
        min_facial_margin_from_incisal_mm=1.5,
        min_ceramic_wall_thickness_mm=0.8,
        max_exit_facial_cos=0.15,
        min_channel_length_mm=3.0,
    )
    kw.update(overrides)
    return AscEmergenceThresholds(**kw)


def _default_site_spec(**overrides: Any) -> AscImplantSiteSpec:
    kw: Dict[str, Any] = dict(
        site_id="IMP-11",
        platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        facial_normal_lps=(0.0, 1.0, 0.0),
        screw_channel_radius_mm=1.0,
        pivot_offset_coronal_mm=1.5,
        asc_angle_deg=0.0,
        asc_tilt_direction_lps=None,
        is_esthetic_zone=True,
    )
    kw.update(overrides)
    return AscImplantSiteSpec(**kw)


# ---------------------------------------------------------------------------
# Section A: Analytical Anterior Tooth Straight FAIL -> 20° ASC Rescue PASS -> 30° Angle FAIL
# ---------------------------------------------------------------------------


def test_01_anterior_incisor_straight_labial_fail_rescued_by_20deg_palatal_asc_and_30deg_angle_fail() -> None:
    v_inc, f_inc = _make_anterior_incisor_crown_mesh()
    thr = _default_thresholds(
        max_allowed_asc_angle_deg=25.0,
        min_facial_margin_from_incisal_mm=1.5,
        min_ceramic_wall_thickness_mm=0.8,
        max_exit_facial_cos=0.15,
        min_channel_length_mm=3.0,
    )

    # Anterior maxillary ridge implant tilted 12° labially (+Y) from platform (0, +0.3, 0):
    imp_tilt_rad = math.radians(12.0)
    imp_axis = (0.0, math.sin(imp_tilt_rad), math.cos(imp_tilt_rad))
    piv_off = 1.5
    piv_y = 0.3 + piv_off * math.sin(imp_tilt_rad)
    piv_z = piv_off * math.cos(imp_tilt_rad)

    # 1. Straight channel (0° ASC): perforates the labial enamel wall!
    # Labial plane: y(z) = 3.2 - 0.14 * z  =>  piv_y + s*sin(12°) = 3.2 - 0.14*(piv_z + s*cos(12°))
    exp_s_labial = (3.2 - 0.14 * piv_z - piv_y) / (math.sin(imp_tilt_rad) + 0.14 * math.cos(imp_tilt_rad))
    exp_labial_cos = 10.0 / math.hypot(10.0, 1.4)

    spec_0 = _default_site_spec(
        site_id="FDI-11",
        platform_lps=(0.0, 0.3, 0.0),
        implant_axis_lps=imp_axis,
        facial_normal_lps=(0.0, 1.0, 0.0),
        screw_channel_radius_mm=0.9,
        pivot_offset_coronal_mm=piv_off,
        asc_angle_deg=0.0,
    )
    qc_0 = evaluate_asc_emergence_qc(spec_0, v_inc, f_inc, thresholds=thr, case_id="ASC-11")
    assert qc_0.status == "FAIL" and qc_0.passed is False
    assert qc_0.mesh_topology_valid is True and qc_0.channel_exits_crown is True
    assert "FACIAL_ESTHETIC_EXIT_VIOLATION" in qc_0.failure_reasons
    assert qc_0.exit_facial_cos == pytest.approx(exp_labial_cos, abs=1e-12)
    assert qc_0.channel_length_mm == pytest.approx(exp_s_labial, abs=1e-12)
    assert qc_0.evidence_tier == "ESTIMATED"
    assert qc_0.review_mode == "draft_ai"
    assert qc_0.requires_doctor_confirmation is True

    # 2a. 20° palatal ASC (default -facial_normal projection -> u_asc tilted -8° palatally from +Z):
    # Palatal fossa plane from (-3.2, 3.0) to (+0.2, 10.0):
    # y(z) = -3.2 + (3.4 / 7.0) * (z - 3.0), outward normal = unit(0, -7.0, 3.4)!
    # With true cylindrical-bore clearance (P2-3), R_bore=0.9 reaches y=+0.3215 on the incisal table,
    # leaving cylindrical clearance 1.464103 mm < 1.5 mm -> rightly FAILS FACIAL_ESTHETIC_EXIT_VIOLATION!
    asc_net_rad_20 = math.radians(-8.0)  # 12° - 20° = -8°
    slope_p = 3.4 / 7.0
    exp_s_pal_20 = (-3.2 + slope_p * (piv_z - 3.0) - piv_y) / (
        math.sin(asc_net_rad_20) - slope_p * math.cos(asc_net_rad_20)
    )
    exp_pal_cos = -7.0 / math.hypot(7.0, 3.4)
    exp_exit_y_20 = piv_y + exp_s_pal_20 * math.sin(asc_net_rad_20)
    exp_exit_z_20 = piv_z + exp_s_pal_20 * math.cos(asc_net_rad_20)
    # Exact 3D cylindrical clearance from facial-incisal edge (y=+1.8, z=10.0) to bore cylinder:
    exp_fi_margin_20 = abs(
        (1.8 - piv_y) * math.cos(asc_net_rad_20) - (10.0 - piv_z) * math.sin(asc_net_rad_20)
    ) - 0.9

    spec_20 = dataclasses.replace(spec_0, asc_angle_deg=20.0)
    qc_20 = evaluate_asc_emergence_qc(spec_20, v_inc, f_inc, thresholds=thr, case_id="ASC-11")
    assert qc_20.status == "FAIL" and qc_20.passed is False
    assert qc_20.failure_reasons == ("FACIAL_ESTHETIC_EXIT_VIOLATION",)
    assert qc_20.exit_facial_cos == pytest.approx(exp_pal_cos, abs=1e-12)
    assert qc_20.channel_length_mm == pytest.approx(exp_s_pal_20, abs=1e-12)
    assert qc_20.exit_point_lps == pytest.approx((0.0, exp_exit_y_20, exp_exit_z_20), abs=1e-12)
    assert qc_20.facial_incisal_margin_mm == pytest.approx(exp_fi_margin_20, abs=1e-12)
    assert qc_20.facial_incisal_margin_mm < 1.5
    assert qc_20.min_wall_thickness_mm is not None and qc_20.min_wall_thickness_mm > 0.8

    # 2b. 22° palatal ASC (net -10° palatal tilt, still <= 25° limit) clears facial-incisal crest >= 1.5 mm -> PASS!
    asc_net_rad_22 = math.radians(-10.0)  # 12° - 22° = -10°
    exp_s_pal_22 = (-3.2 + slope_p * (piv_z - 3.0) - piv_y) / (
        math.sin(asc_net_rad_22) - slope_p * math.cos(asc_net_rad_22)
    )
    exp_exit_y_22 = piv_y + exp_s_pal_22 * math.sin(asc_net_rad_22)
    exp_exit_z_22 = piv_z + exp_s_pal_22 * math.cos(asc_net_rad_22)
    exp_fi_margin_22 = abs(
        (1.8 - piv_y) * math.cos(asc_net_rad_22) - (10.0 - piv_z) * math.sin(asc_net_rad_22)
    ) - 0.9

    spec_22 = dataclasses.replace(spec_0, asc_angle_deg=22.0)
    qc_22 = evaluate_asc_emergence_qc(spec_22, v_inc, f_inc, thresholds=thr, case_id="ASC-11")
    assert qc_22.status == "PASS" and qc_22.passed is True
    assert qc_22.failure_reasons == ()
    assert qc_22.exit_facial_cos == pytest.approx(exp_pal_cos, abs=1e-12)
    assert qc_22.channel_length_mm == pytest.approx(exp_s_pal_22, abs=1e-12)
    assert qc_22.exit_point_lps == pytest.approx((0.0, exp_exit_y_22, exp_exit_z_22), abs=1e-12)
    assert qc_22.facial_incisal_margin_mm == pytest.approx(exp_fi_margin_22, abs=1e-12)
    assert qc_22.min_wall_thickness_mm is not None and qc_22.min_wall_thickness_mm > 0.8

    # 3. 30° palatal ASC (> max_allowed_asc_angle_deg = 25.0°): fails ASC_ANGLE_EXCEEDED!
    spec_30 = dataclasses.replace(spec_0, asc_angle_deg=30.0)
    qc_30 = evaluate_asc_emergence_qc(spec_30, v_inc, f_inc, thresholds=thr, case_id="ASC-11")
    assert qc_30.status == "FAIL" and qc_30.passed is False
    assert "ASC_ANGLE_EXCEEDED" in qc_30.failure_reasons

    # 4. Incisal-edge exit (exit_facial_cos == 0.0 <= 0.15, sufficient ceramic wall >= 0.30 mm,
    # yet facial_incisal_margin_mm < 1.5 mm) -> isolates FACIAL_ESTHETIC_EXIT_VIOLATION!
    # Tilt 9.0° palatally -> net +3.0° labial -> hits flat incisal table center y ~ 1.059 in [0.2, 1.8] at z=10.0!
    spec_inc = dataclasses.replace(spec_0, asc_angle_deg=9.0, screw_channel_radius_mm=0.35)
    qc_inc = evaluate_asc_emergence_qc(
        spec_inc,
        v_inc,
        f_inc,
        thresholds=dataclasses.replace(thr, min_ceramic_wall_thickness_mm=0.30),
        case_id="ASC-11",
    )
    assert qc_inc.status == "FAIL" and qc_inc.passed is False
    assert qc_inc.exit_facial_cos == pytest.approx(0.0, abs=1e-12)
    assert qc_inc.facial_incisal_margin_mm < 1.5
    assert qc_inc.failure_reasons == ("FACIAL_ESTHETIC_EXIT_VIOLATION",)

    # 5. Posterior non-esthetic zone (is_esthetic_zone=False): facial exit cosine does NOT trigger esthetic violation.
    spec_post = dataclasses.replace(spec_0, site_id="FDI-46", is_esthetic_zone=False)
    qc_post = evaluate_asc_emergence_qc(
        spec_post,
        v_inc,
        f_inc,
        thresholds=_default_thresholds(min_ceramic_wall_thickness_mm=0.5),
        case_id="ASC-46",
    )
    assert "FACIAL_ESTHETIC_EXIT_VIOLATION" not in qc_post.failure_reasons
    assert qc_post.status == "PASS"


# ---------------------------------------------------------------------------
# Section B: Exact Continuous Wall Thickness, 0.4 mm Thin Wall & 0.1 mm Concavity
# ---------------------------------------------------------------------------


def test_02_exact_box_and_cylinder_wall_thickness_thin_0_4mm_wall_and_0_1mm_concavity() -> None:
    thr = _default_thresholds(min_ceramic_wall_thickness_mm=0.8, min_channel_length_mm=3.0)

    # 1. Coaxial box [-3, 3]^2 x [0, 10] (hits diagonal shared edge, wall=2.0) & 48-fan cylinder (hits apex, wall=3*cos(pi/48)-1):
    for (v_sym, f_sym), exp_wall in (
        (_make_closed_box_mesh(-3.0, 3.0, -3.0, 3.0, 0.0, 10.0), 2.0),
        (_make_closed_cylinder_mesh(3.0, 0.0, 10.0, n_theta=48), 3.0 * math.cos(math.pi / 48.0) - 1.0),
    ):
        qc_sym = evaluate_asc_emergence_qc(
            _default_site_spec(pivot_offset_coronal_mm=0.0, screw_channel_radius_mm=1.0),
            v_sym,
            f_sym,
            thresholds=thr,
        )
        assert qc_sym.status == "PASS" and qc_sym.passed is True
        assert qc_sym.min_wall_thickness_mm == pytest.approx(exp_wall, abs=1e-12)
        assert qc_sym.channel_length_mm == pytest.approx(10.0, abs=1e-12)
        assert qc_sym.facial_incisal_margin_mm == pytest.approx(2.0, abs=1e-12)
        assert qc_sym.exit_normal_lps == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)

    # 2. Thin facial wall: y_facial = +1.4 mm with R_bore = 1.0 mm -> exact 0.400000000000 mm < 0.8 mm -> FAIL!
    v_thin, f_thin = _make_closed_box_mesh(-3.0, 3.0, -3.0, 1.4, 0.0, 10.0)
    qc_thin = evaluate_asc_emergence_qc(
        _default_site_spec(
            pivot_offset_coronal_mm=1.0,
            screw_channel_radius_mm=1.0,
            is_esthetic_zone=False,
        ),
        v_thin,
        f_thin,
        thresholds=thr,
    )
    assert qc_thin.status == "FAIL" and qc_thin.passed is False
    assert qc_thin.min_wall_thickness_mm == pytest.approx(0.4, abs=1e-12)
    assert qc_thin.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)

    # 3. Narrow 0.1 mm wide facial concavity poking inward to y = 1.40 mm at irrational (x=0.07, z=5.37)
    # on an otherwise thick [-3.5, 3.5]^2 crown: exact radial distance = hypot(0.07, 1.40) - 1.0!
    v_pit, f_pit = _make_box_with_narrow_facial_concavity(
        pit_x=0.07, pit_z=5.37, pit_y_tip=1.40, pit_width_mm=0.10
    )
    exp_pit_wall = math.hypot(0.07, 1.40) - 1.0
    qc_pit = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=1.0),
        v_pit,
        f_pit,
        thresholds=thr,
    )
    assert qc_pit.status == "FAIL" and qc_pit.passed is False
    assert qc_pit.min_wall_thickness_mm == pytest.approx(exp_pit_wall, abs=1e-12)
    assert qc_pit.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)

    # 4. Same 0.1 mm concavity at z = 9.0 mm when 24° palatal ASC ALREADY exited the palatal wall at z ~ 7.7 mm!
    # Sutherland-Hodgman axial slab clipping restricts to [s_in, s_out] so coronal geometry above exit is ignored!
    v_pit_hi, f_pit_hi = _make_box_with_narrow_facial_concavity(
        pit_x=0.0, pit_z=9.2, pit_y_tip=1.40, pit_width_mm=0.10
    )
    qc_pit_above = evaluate_asc_emergence_qc(
        _default_site_spec(
            pivot_offset_coronal_mm=0.0,
            screw_channel_radius_mm=0.8,
            asc_angle_deg=24.0,  # exits palatal wall y = -3.5 at z = 3.5 / tan(24°) = 7.86 mm < 9.15 mm!
        ),
        v_pit_hi,
        f_pit_hi,
        thresholds=thr,
    )
    assert qc_pit_above.status == "PASS" and qc_pit_above.passed is True
    assert qc_pit_above.min_wall_thickness_mm > 2.0

    # 5. Short channel length (< min_channel_length_mm) -> CHANNEL_TOO_SHORT!
    v_short, f_short = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 3.2)
    qc_short = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=1.2, screw_channel_radius_mm=1.0),
        v_short,
        f_short,
        thresholds=_default_thresholds(min_channel_length_mm=2.5),
    )
    assert qc_short.status == "FAIL" and qc_short.passed is False
    assert qc_short.channel_length_mm == pytest.approx(2.0, abs=1e-12)
    assert qc_short.failure_reasons == ("CHANNEL_TOO_SHORT",)


# ---------------------------------------------------------------------------
# Section C: Blind / Non-Exiting Channels (`CHANNEL_BLIND_OR_NO_EXIT`)
# ---------------------------------------------------------------------------


def test_03_blind_and_non_exiting_channels_fail_closed() -> None:
    v_box, f_box = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 2.0, 10.0)
    thr = _default_thresholds()

    # 1. Bore tilted past crown so +u_asc misses crown completely
    qc_miss = evaluate_asc_emergence_qc(
        _default_site_spec(
            platform_lps=(6.0, 0.0, 0.0),
            pivot_offset_coronal_mm=0.5,
            asc_angle_deg=15.0,
        ),
        v_box,
        f_box,
        thresholds=thr,
    )
    assert qc_miss.status == "FAIL" and qc_miss.passed is False
    assert qc_miss.mesh_topology_valid is True and qc_miss.channel_exits_crown is False
    assert qc_miss.failure_reasons == ("CHANNEL_BLIND_OR_NO_EXIT",)
    assert qc_miss.exit_point_lps is None and qc_miss.min_wall_thickness_mm is None

    # 2. Pivot placed coronal to crown so forward +u_asc never enters crown
    qc_above = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=11.0),
        v_box,
        f_box,
        thresholds=thr,
    )
    assert qc_above.status == "FAIL" and qc_above.channel_exits_crown is False
    assert qc_above.failure_reasons == ("CHANNEL_BLIND_OR_NO_EXIT",)

    # 3. C-shaped overhanging crown where bore exits into blind pocket at z=4 and collides with roof z=7..10!
    v_c, f_c = _make_c_shaped_overhang_crown_mesh()
    qc_blind_pocket = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.8),
        v_c,
        f_c,
        thresholds=thr,
    )
    assert qc_blind_pocket.status == "FAIL" and qc_blind_pocket.passed is False
    assert qc_blind_pocket.mesh_topology_valid is True and qc_blind_pocket.channel_exits_crown is False
    assert qc_blind_pocket.failure_reasons == ("CHANNEL_BLIND_OR_NO_EXIT",)
    assert qc_blind_pocket.exit_normal_lps is None and qc_blind_pocket.channel_length_mm is None

    # 4. Partial screwdriver-shaft overhang: 1D centerline at x = +2.8 slips past overhang y <= 2.5 (Wait:
    # shift bore to y = +2.7 with R_bore = 0.6 so centerline y=+2.7 misses roof y in [-3, +2.5], while cylinder
    # reaches y = 2.7 - 0.6 = +2.1 < 2.5 and collides with overhanging roof z=7..10!)
    qc_shaft_blocked = evaluate_asc_emergence_qc(
        _default_site_spec(
            platform_lps=(0.0, 2.65, 0.0),
            pivot_offset_coronal_mm=1.0,
            screw_channel_radius_mm=0.5,
            is_esthetic_zone=False,
        ),
        v_c,
        f_c,
        thresholds=thr,
    )
    assert qc_shaft_blocked.status == "FAIL" and qc_shaft_blocked.channel_exits_crown is False
    assert qc_shaft_blocked.failure_reasons == ("CHANNEL_BLIND_OR_NO_EXIT",)


# ---------------------------------------------------------------------------
# Section D: Unwelded STL-Soup, Inverted, Folded Self-Intersecting & Malformed Meshes
# ---------------------------------------------------------------------------


def test_04_unwelded_stl_soup_inverted_self_intersecting_and_malformed_meshes() -> None:
    spec = _default_site_spec(
        platform_lps=(0.0, 0.3, 0.0),
        implant_axis_lps=(0.0, math.sin(math.radians(12.0)), math.cos(math.radians(12.0))),
        asc_angle_deg=22.0,
        screw_channel_radius_mm=0.9,
    )
    thr = _default_thresholds()

    # 1. Valid unwelded STL-soup anterior incisor -> welded cleanly -> identical PASS metrics!
    v_inc, f_inc = _make_anterior_incisor_crown_mesh()
    qc_indexed = evaluate_asc_emergence_qc(spec, v_inc, f_inc, thresholds=thr)
    v_soup_ok, f_soup_ok = _to_unwelded_stl_soup(v_inc, f_inc)
    assert len(v_soup_ok) == 3 * len(f_inc)
    qc_soup_ok = evaluate_asc_emergence_qc(spec, v_soup_ok, f_soup_ok, thresholds=thr)
    assert qc_soup_ok.status == "PASS" and qc_soup_ok.passed is True
    assert qc_soup_ok.n_welded_vertices == len(v_inc)
    assert qc_soup_ok.min_wall_thickness_mm == pytest.approx(qc_indexed.min_wall_thickness_mm, abs=1e-13)
    assert qc_soup_ok.exit_facial_cos == pytest.approx(qc_indexed.exit_facial_cos, abs=1e-13)

    # 2. Unwelded STL-soup INVERTED shell -> welded -> negative signed volume caught -> MESH_TOPOLOGY_INVALID!
    v_inv, f_inv = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0, invert=True)
    v_soup_inv, f_soup_inv = _to_unwelded_stl_soup(v_inv, f_inv)
    qc_inv = evaluate_asc_emergence_qc(_default_site_spec(), v_soup_inv, f_soup_inv, thresholds=thr)
    assert qc_inv.status == "FAIL" and qc_inv.passed is False
    assert qc_inv.mesh_topology_valid is False and qc_inv.channel_exits_crown is False
    assert qc_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert qc_inv.min_wall_thickness_mm is None and qc_inv.exit_point_lps is None

    # 3. Folded self-intersecting closed funnel shell (positive volume, watertight edges, top apex pierces bottom!)
    v_funnel = np.array(
        [
            [-4.0, -4.0, 2.0],
            [4.0, -4.0, 2.0],
            [4.0, 4.0, 2.0],
            [-4.0, 4.0, 2.0],
            [-4.0, -4.0, 10.0],
            [4.0, -4.0, 10.0],
            [4.0, 4.0, 10.0],
            [-4.0, 4.0, 10.0],
            [0.0, 0.0, -1.0],  # pierces right through bottom z=2.0 plane!
        ],
        dtype=np.float64,
    )
    f_funnel = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 8],
            [5, 6, 8],
            [6, 7, 8],
            [7, 4, 8],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    qc_funnel = evaluate_asc_emergence_qc(_default_site_spec(), v_funnel, f_funnel, thresholds=thr)
    assert qc_funnel.status == "FAIL" and qc_funnel.mesh_topology_valid is False
    assert qc_funnel.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 4. Open shell, flipped single face, two disconnected closed boxes, and pinch-vertex hourglass -> MESH_TOPOLOGY_INVALID
    v_ok, f_ok = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0)
    f_open = f_ok[:-1].copy()
    f_flip1 = f_ok.copy()
    f_flip1[0] = f_flip1[0, ::-1]
    v_b2, f_b2 = _make_closed_box_mesh(10.0, 14.0, 10.0, 14.0, 0.0, 4.0)
    v_two = np.vstack([v_ok, v_b2])
    f_two = np.vstack([f_ok, f_b2 + len(v_ok)])

    # Two closed tetrahedra sharing a single pinch vertex (0, 0, 5)
    v_pinch = np.array(
        [
            [0.0, 0.0, 5.0],   # 0 shared pinch apex
            [-2.0, -2.0, 0.0], # 1
            [2.0, -2.0, 0.0],  # 2
            [0.0, 2.0, 0.0],   # 3
            [-2.0, -2.0, 9.0], # 4
            [0.0, 2.0, 9.0],   # 5
            [2.0, -2.0, 9.0],  # 6
        ],
        dtype=np.float64,
    )
    f_pinch = np.array(
        [
            [1, 3, 2],
            [1, 2, 0],
            [2, 3, 0],
            [3, 1, 0],
            [4, 5, 6],
            [4, 0, 5],
            [5, 0, 6],
            [6, 0, 4],
        ],
        dtype=np.int64,
    )

    for tv, tf in ((v_ok, f_open), (v_ok, f_flip1), (v_two, f_two), (v_pinch, f_pinch)):
        qc_bad_t = evaluate_asc_emergence_qc(_default_site_spec(), tv, tf, thresholds=thr)
        assert qc_bad_t.status == "FAIL" and qc_bad_t.mesh_topology_valid is False
        assert qc_bad_t.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 5. Malformed / non-finite / overflowing / adversarial array types -> raise AscEmergenceQCError!
    v_nan = v_ok.copy()
    v_nan[0, 1] = float("nan")
    v_inf = v_ok.copy()
    v_inf[2, 2] = float("-inf")
    v_1e200 = v_ok.copy()
    v_1e200[0, 0] = 1.0e200

    def _inf_gen():
        while True:
            yield (0.0, 0.0, 1.0)

    f_obj_huge = np.empty((1, 3), dtype=object)
    f_obj_huge[0, :] = [0, 1, 10**400]

    for bad_v, bad_f in (
        (v_nan, f_ok),
        (v_inf, f_ok),
        (v_1e200, f_ok),
        (v_ok.astype(bool), f_ok),
        (v_ok.view(_SubArray), f_ok),
        (v_ok, f_ok.view(_SubArray)),
        ([[True, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [[0, 1, 2]]),
        ([[_EvilFloat(0.0), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [[0, 1, 2]]),
        ([[10**400, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [[0, 1, 2]]),
        (_inf_gen(), [[0, 1, 2]]),
        (v_ok, [[0, 1, True]]),
        (v_ok, [[0, 1, _EvilInt(2)]]),
        (v_ok, [[0, 1, 10**400]]),
        (v_ok, f_obj_huge),
        (v_ok, np.array([[0, 1, 2**63]], dtype=np.uint64)),
        (v_ok, np.array([[0, 1, 99]], dtype=np.int64)),
        (v_ok, np.array([[-1, 1, 2]], dtype=np.int64)),
        (v_ok, np.array([[0.0, 1.0, 2.0]], dtype=np.float64)),
        (np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)),
    ):
        with pytest.raises(AscEmergenceQCError):
            evaluate_asc_emergence_qc(_default_site_spec(), bad_v, bad_f, thresholds=thr)


# ---------------------------------------------------------------------------
# Section E: 16x SE(3) 1000 mm Invariance (< 1e-11), Exact ULP Boundary & 1e200 Axis Norm Safety
# ---------------------------------------------------------------------------


def test_05_16x_se3_1000mm_invariance_under_1e_11() -> None:
    v_inc, f_inc = _make_anterior_incisor_crown_mesh()
    v_pit, f_pit = _make_box_with_narrow_facial_concavity()
    v_inv_s, f_inv_s = _to_unwelded_stl_soup(
        *_make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0, invert=True)
    )
    thr = _default_thresholds()

    imp_tilt = (0.0, math.sin(math.radians(18.0)), math.cos(math.radians(18.0)))
    cases = [
        (
            "incisor_asc20_pass",
            v_inc,
            f_inc,
            _default_site_spec(implant_axis_lps=imp_tilt, asc_angle_deg=20.0, screw_channel_radius_mm=0.9),
        ),
        (
            "incisor_straight_fail",
            v_inc,
            f_inc,
            _default_site_spec(implant_axis_lps=imp_tilt, asc_angle_deg=0.0, screw_channel_radius_mm=0.9),
        ),
        (
            "concavity_0_1mm_fail",
            v_pit,
            f_pit,
            _default_site_spec(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=1.0),
        ),
        (
            "unwelded_inverted_fail",
            v_inv_s,
            f_inv_s,
            _default_site_spec(),
        ),
    ]

    for tag, v0, f0, spec0 in cases:
        ref = evaluate_asc_emergence_qc(spec0, v0, f0, thresholds=thr, case_id="ASC-11")
        plat0 = np.array(spec0.platform_lps, dtype=np.float64)
        imp0 = np.array(spec0.implant_axis_lps, dtype=np.float64)
        fac0 = np.array(spec0.facial_normal_lps, dtype=np.float64)
        rng = np.random.default_rng(13200 + len(tag))

        for trial in range(16):
            R = _random_so3(1320 + trial * 17 + len(tag))
            d = rng.normal(size=3)
            t = (d / np.linalg.norm(d)) * 1000.0

            vt = (R @ v0.T).T + t
            spec_t = dataclasses.replace(
                spec0,
                platform_lps=tuple(float(x) for x in (R @ plat0 + t)),
                implant_axis_lps=tuple(float(x) for x in (R @ imp0)),
                facial_normal_lps=tuple(float(x) for x in (R @ fac0)),
            )
            qc_t = evaluate_asc_emergence_qc(spec_t, vt, f0, thresholds=thr, case_id="ASC-11")

            assert qc_t.status == ref.status
            assert qc_t.passed is ref.passed
            assert qc_t.failure_reasons == ref.failure_reasons
            assert qc_t.mesh_topology_valid is ref.mesh_topology_valid
            assert qc_t.channel_exits_crown is ref.channel_exits_crown

            if ref.channel_exits_crown:
                assert qc_t.min_wall_thickness_mm is not None and ref.min_wall_thickness_mm is not None
                assert abs(qc_t.min_wall_thickness_mm - ref.min_wall_thickness_mm) < 1e-11
                assert abs(qc_t.channel_length_mm - ref.channel_length_mm) < 1e-11
                assert abs(qc_t.facial_incisal_margin_mm - ref.facial_incisal_margin_mm) < 1e-11
                assert abs(qc_t.exit_facial_cos - ref.exit_facial_cos) < 1e-11

                exp_exit_pt = R @ np.array(ref.exit_point_lps, dtype=np.float64) + t
                exp_exit_nrm = R @ np.array(ref.exit_normal_lps, dtype=np.float64)
                assert np.linalg.norm(np.array(qc_t.exit_point_lps) - exp_exit_pt) < 1e-11
                assert np.linalg.norm(np.array(qc_t.exit_normal_lps) - exp_exit_nrm) < 1e-11


def test_06_scale_aware_ulp_boundary_consistency_and_1e200_axis_norm_safety() -> None:
    # 1. Exact ULP boundary consistency: box [-1.8, 1.8]^2 x [0, 10], R_bore = 1.0 -> exact wall = 0.8,
    # exact facial_incisal_margin = 0.8, exact exit_facial_cos = 0.0, exact channel_length = 10.0, asc_angle = 25.0?
    # Use asc_angle = 0.0 with max_allowed_asc_angle_deg = 0.0 AND asc_angle = 25.0 on wide box!
    v_b, f_b = _make_closed_box_mesh(-1.8, 1.8, -1.8, 1.8, 0.0, 10.0)
    spec_bnd = _default_site_spec(pivot_offset_coronal_mm=0.0, screw_channel_radius_mm=1.0, asc_angle_deg=0.0)
    thr_exact = AscEmergenceThresholds(
        max_allowed_asc_angle_deg=0.0,
        min_facial_margin_from_incisal_mm=0.8,
        min_ceramic_wall_thickness_mm=0.8,
        max_exit_facial_cos=0.0,
        min_channel_length_mm=10.0,
    )

    # Exact boundary MUST PASS across all 16 SE(3) 1000 mm transforms!
    rng = np.random.default_rng(2026132)
    for trial in range(16):
        R = _random_so3(5000 + trial)
        d = rng.normal(size=3)
        t = (d / np.linalg.norm(d)) * 1000.0
        vt = (R @ v_b.T).T + t
        st = dataclasses.replace(
            spec_bnd,
            platform_lps=tuple(float(x) for x in t),
            implant_axis_lps=tuple(float(x) for x in (R @ np.array([0.0, 0.0, 1.0]))),
            facial_normal_lps=tuple(float(x) for x in (R @ np.array([0.0, 1.0, 0.0]))),
        )
        qc_ok = evaluate_asc_emergence_qc(st, vt, f_b, thresholds=thr_exact)
        assert qc_ok.status == "PASS" and qc_ok.failure_reasons == ()

        # Tightening wall threshold by 10 * ulp_tol (1e-8) -> MUST FAIL across all 16 SE(3) 1000 mm poses!
        qc_w_fail = evaluate_asc_emergence_qc(
            st,
            vt,
            f_b,
            thresholds=dataclasses.replace(thr_exact, min_ceramic_wall_thickness_mm=0.8 + 1.0e-8),
        )
        assert qc_w_fail.status == "FAIL" and qc_w_fail.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)

    # Also test ASC angle ULP boundary at 25.0 deg:
    v_wide, f_wide = _make_closed_box_mesh(-8.0, 8.0, -8.0, 8.0, 0.0, 10.0)
    tol_25 = 1.0e-9 * max(1.0, 25.0)
    qc_ang_pass = evaluate_asc_emergence_qc(
        _default_site_spec(asc_angle_deg=25.0 + 0.25 * tol_25),
        v_wide,
        f_wide,
        thresholds=_default_thresholds(max_allowed_asc_angle_deg=25.0),
    )
    assert qc_ang_pass.status == "PASS"

    qc_ang_fail = evaluate_asc_emergence_qc(
        _default_site_spec(asc_angle_deg=25.0 + 10.0 * tol_25),
        v_wide,
        f_wide,
        thresholds=_default_thresholds(max_allowed_asc_angle_deg=25.0),
    )
    assert qc_ang_fail.status == "FAIL" and qc_ang_fail.failure_reasons == ("ASC_ANGLE_EXCEEDED",)

    # 2. 1e200 axis norm safety on implant_axis_lps, facial_normal_lps, AND asc_tilt_direction_lps!
    v_inc, f_inc = _make_anterior_incisor_crown_mesh()
    s_12 = math.sin(math.radians(12.0))
    c_12 = math.cos(math.radians(12.0))
    spec_unit = AscImplantSiteSpec(
        site_id="IMP-11",
        platform_lps=(0.0, 0.3, 0.0),
        implant_axis_lps=(0.0, s_12, c_12),
        facial_normal_lps=(0.0, 1.0, 0.0),
        screw_channel_radius_mm=0.9,
        pivot_offset_coronal_mm=1.5,
        asc_angle_deg=22.0,
        asc_tilt_direction_lps=(0.0, -1.0, 0.05),
    )
    spec_1e200 = AscImplantSiteSpec(
        site_id="IMP-11",
        platform_lps=(0.0, 0.3, 0.0),
        implant_axis_lps=(0.0, s_12 * 1.0e200, c_12 * 1.0e200),
        facial_normal_lps=(0.0, 1.0e200, 0.0),
        screw_channel_radius_mm=0.9,
        pivot_offset_coronal_mm=1.5,
        asc_angle_deg=22.0,
        asc_tilt_direction_lps=(0.0, -1.0e200, 0.05e200),
    )
    qc_u = evaluate_asc_emergence_qc(spec_unit, v_inc, f_inc, thresholds=_default_thresholds())
    qc_big = evaluate_asc_emergence_qc(spec_1e200, v_inc, f_inc, thresholds=_default_thresholds())
    assert qc_big.status == "PASS" and qc_u.status == "PASS"
    assert qc_big.min_wall_thickness_mm == pytest.approx(qc_u.min_wall_thickness_mm, abs=1e-13)
    assert qc_big.exit_facial_cos == pytest.approx(qc_u.exit_facial_cos, abs=1e-13)
    assert qc_big.channel_length_mm == pytest.approx(qc_u.channel_length_mm, abs=1e-13)


# ---------------------------------------------------------------------------
# Section F: Zero Hardcoded Defaults, Forged PASS, EvilStr, @property & Monkeypatch Rejection
# ---------------------------------------------------------------------------


def test_07_zero_hardcoded_defaults_and_strict_domain_validation() -> None:
    # Missing mandatory fields -> TypeError
    with pytest.raises(TypeError):
        AscImplantSiteSpec(site_id="IMP-11", platform_lps=(0.0, 0.0, 0.0))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        AscEmergenceThresholds(max_allowed_asc_angle_deg=25.0)  # type: ignore[call-arg]

    for bad_spec_kw in (
        {"screw_channel_radius_mm": 0.0},
        {"screw_channel_radius_mm": -0.5},
        {"screw_channel_radius_mm": True},
        {"pivot_offset_coronal_mm": -0.1},
        {"asc_angle_deg": -1.0},
        {"asc_angle_deg": 90.0},
        {"implant_axis_lps": (0.0, 0.0, 0.0)},
        {"facial_normal_lps": (0.0, 0.0, 1.0)},  # collinear with implant_axis_lps=(0,0,1)!
        {"asc_tilt_direction_lps": (0.0, 0.0, -2.0)},  # collinear with implant_axis_lps=(0,0,1)!
        {"platform_lps": (1.0e200, 0.0, 0.0)},
        {"is_esthetic_zone": 1},
        {"site_id": _EvilStr("IMP-11")},
    ):
        with pytest.raises(AscEmergenceQCError):
            _default_site_spec(**bad_spec_kw)

    for bad_thr_kw in (
        {"max_allowed_asc_angle_deg": -0.1},
        {"max_allowed_asc_angle_deg": 90.0},
        {"min_facial_margin_from_incisal_mm": -0.1},
        {"min_ceramic_wall_thickness_mm": 0.0},
        {"min_ceramic_wall_thickness_mm": -1.0},
        {"max_exit_facial_cos": 1.01},
        {"max_exit_facial_cos": -1.01},
        {"min_channel_length_mm": 0.0},
        {"min_channel_length_mm": _EvilFloat(3.0)},
    ):
        with pytest.raises(AscEmergenceQCError):
            _default_thresholds(**bad_thr_kw)


def test_08_forged_pass_evil_str_property_shadowing_and_monkeypatch_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v_pass, f_pass = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0)
    v_fail, f_fail = _make_closed_box_mesh(-3.5, 3.5, -3.5, 1.4, 0.0, 10.0)
    thr = _default_thresholds()

    qc_pass = evaluate_asc_emergence_qc(_default_site_spec(), v_pass, f_pass, thresholds=thr)
    qc_fail = evaluate_asc_emergence_qc(_default_site_spec(), v_fail, f_fail, thresholds=thr)
    assert qc_pass.status == "PASS" and qc_fail.status == "FAIL"

    # 1. Direct dataclass replacements forging governance, algebra, or enum codes -> rejected!
    for bad_fields in (
        {"status": "FAIL", "passed": False, "failure_reasons": ("RESTORATIVE_WALL_TOO_THIN",)},
        {"evidence_tier": "CLINICAL"},
        {"review_mode": "approved"},
        {"requires_doctor_confirmation": False},
        {"pivot_lps": (0.0, 0.0, 9.9)},
        {"asc_angle_deg": 15.0},
        {"exit_facial_cos": -0.9},
        {"exit_point_lps": (2.0, 0.0, 10.0)},
        {"failure_reasons": ("INVENTED_REASON",)},
    ):
        with pytest.raises(AscEmergenceQCError):
            dataclasses.replace(qc_pass, **bad_fields)

    with pytest.raises(AscEmergenceQCError):
        dataclasses.replace(qc_fail, status="PASS", passed=True, failure_reasons=())

    # 2. Subclass with @property descriptor shadowing via object.__new__ -> rejected by BOTH validate() & step!
    class _ShadowPropertyQC(AscEmergenceQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_inst = object.__new__(_ShadowPropertyQC)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(qc_fail, "__dict__"))
    with pytest.raises((AscPhiF06Error, PhiF06GuardError)):
        AscEmergenceQC.validate(sub_inst)
    with pytest.raises((AscStepPhiF06Error, PhiF06GuardError)):
        asc_emergence_diagnostics([sub_inst])

    # 3. EvilStr key in __dict__ -> rejected!
    qc_evil_key = copy.copy(qc_pass)
    d_evil = object.__getattribute__(qc_evil_key, "__dict__")
    st_val = d_evil.pop("status")
    d_evil[_EvilStr("status", "PatientName=Alice")] = st_val
    with pytest.raises((AscPhiF06Error, PhiF06GuardError)) as exc_ek:
        AscEmergenceQC.validate(qc_evil_key)
    assert "Alice" not in str(exc_ek.value)
    with pytest.raises((AscStepPhiF06Error, PhiF06GuardError)) as exc_ek2:
        asc_emergence_diagnostics([qc_evil_key])
    assert "Alice" not in str(exc_ek2.value)

    # 4. Instance-level shadowed validate callable -> rejected!
    qc_shadow_val = copy.copy(qc_fail)
    object.__setattr__(qc_shadow_val, "validate", lambda: None)
    object.__setattr__(qc_shadow_val, "status", "PASS")
    object.__setattr__(qc_shadow_val, "passed", True)
    object.__setattr__(qc_shadow_val, "failure_reasons", ())
    with pytest.raises((AscStepPhiF06Error, PhiF06GuardError)):
        asc_emergence_diagnostics([qc_shadow_val])

    # 5. Class-level monkeypatched AscEmergenceQC.validate -> step mirror STILL catches forged PASS & governance!
    monkeypatch.setattr(AscEmergenceQC, "validate", lambda self: None)
    forged_pass = copy.copy(qc_fail)
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "passed", True)
    object.__setattr__(forged_pass, "failure_reasons", ())
    with pytest.raises(AscEmergenceStepError):
        asc_emergence_diagnostics([forged_pass])

    forged_gov = copy.copy(qc_pass)
    object.__setattr__(forged_gov, "review_mode", "approved")
    with pytest.raises(AscEmergenceStepError):
        asc_emergence_diagnostics([forged_gov])

    forged_cos = copy.copy(qc_pass)
    object.__setattr__(forged_cos, "exit_facial_cos", 0.5)
    with pytest.raises(AscEmergenceStepError):
        asc_emergence_diagnostics([forged_cos])


# ---------------------------------------------------------------------------
# Section G: Canonical PHI / 47-Tag DICOM PS3.15 / F06 Zero-Echo & Clean Vietnamese Allowlist
# ---------------------------------------------------------------------------


def test_09_all_47_dicom_ps315_phi_f06_zero_echo_clean_vietnamese_and_zero_regex_duplication() -> None:
    v_box, f_box = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0)
    thr = _default_thresholds()
    qc_clean = evaluate_asc_emergence_qc(_default_site_spec(), v_box, f_box, thresholds=thr)

    attacks = sorted(DICOM_FORBIDDEN_IDENTIFIER_TAGS) + [
        "PatientName:NguyenVanA",
        "PatientID=12345",
        "PatientBirthDate=19850412",
        "AccessionNumber-TEST",
        "StudyID-SYN",
        "StudyInstanceUID_1",
        "SeriesInstanceUID_1",
        "SITEMRN12345",
        "SITEDOB19850412",
        "SITECCCD012345",
        "SITECMND012345",
        "SITESDT0912345",
        "SITESSN12345",
        "D.O.B=20000101",
        "M.R.N=88991",
        "123-45-6789",
        "123/45/6789",
        "(415) 555-1234",
        "+84 912 345 678",
        "doctor@clinic.vn",
        "1,2,3,4,5,6,7,8,9",
        "Be\u0323nh nha\u0302n: Tran A",
        "Số điện thoại",
        unicodedata.normalize("NFD", "Địa chỉ"),
        "\u0420atientName",
        "H\u03bfu\u03b7sfield",
        "HU:850",
        "H_U",
        "GV_850",
        "x.a.m_850",
        "R46Xam850",
        "0x0010|0x0020",
        "D2",
        "D/2",
        "SITED2",
        "Misch_D2",
        "Lekholm-Zarb",
        "mật độ xương 850",
        "cort_850",
        "trabec_1",
        "bmd_1",
        "calibrated_1",
        "C:\\Patients\\Nguyen\\scan.dcm",
        "IMP\u202e11",
        "IMP\u200b11",
        "NaN",
        "-Infinity",
        "true",
    ]
    assert len(attacks) >= 90

    for atk in attacks:
        with pytest.raises((AscPhiF06Error, PhiF06GuardError)) as exc_site:
            _default_site_spec(site_id=atk)
        assert atk not in str(exc_site.value) and exc_site.value.__cause__ is None

        with pytest.raises((AscPhiF06Error, PhiF06GuardError)) as exc_case:
            evaluate_asc_emergence_qc(_default_site_spec(), v_box, f_box, thresholds=thr, case_id=atk)
        assert atk not in str(exc_case.value) and exc_case.value.__cause__ is None

        with pytest.raises((AscStepPhiF06Error, PhiF06GuardError)) as exc_tag:
            asc_emergence_diagnostics([qc_clean], case_tag=atk)
        assert atk not in str(exc_tag.value) and exc_tag.value.__cause__ is None

    # Clean technical & Vietnamese identifiers MUST ALL PASS across site_id, case_id, and case_tag!
    clean_allowlist = [
        "ASC-11",
        "IMP-21",
        "Site-11.A",
        "QUAD-1",
        "QUAD_1",
        "CAD_2",
        "MOD_1",
        "END_4",
        "ID_1",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "mão_răng_11",
        "mô_hình_mão_11",
        "exam_123",
        "Răng-11",
        "adobe",
    ]
    for cid in clean_allowlist:
        qc_ok = evaluate_asc_emergence_qc(
            _default_site_spec(site_id=cid),
            v_box,
            f_box,
            thresholds=thr,
            case_id=cid,
        )
        assert qc_ok.status == "PASS" and qc_ok.site_id == cid and qc_ok.case_id == cid
        diag = asc_emergence_diagnostics([qc_ok], case_tag=cid)
        assert diag["overall_status"] == "PASS" and diag["case_tag"] == cid and diag["phi_free"] is True
        encoded = json.dumps(diag, allow_nan=False, ensure_ascii=False)
        assert json.loads(encoded)["case_tag"] == cid

    # Verify ZERO regex duplication & Python 3.9 AST cleanliness & zero legacy ortho branding across new files!
    banned_ortho = ("align" + "er", "brack" + "et", "orthod" + "ontic")
    for rel in (
        "ivn/asc_emergence_qc.py",
        "slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py",
        "tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 9))
        low = src.lower()
        for b_term in banned_ortho:
            assert b_term not in low
        if rel != "tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(alias.name != "re" for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "re"


# ---------------------------------------------------------------------------
# Section H: Chairside Diagnostics Aggregation, Duplicate site_id & ReviewGraph Immutability
# ---------------------------------------------------------------------------


def test_10_diagnostics_wrapper_duplicate_site_id_and_review_graph_immutability() -> None:
    assert ASC_FAILURE_REASONS == frozenset(ASC_FAILURE_REASONS_ORDER)
    assert ASC_FAILURE_REASONS_ORDER == (
        "ASC_ANGLE_EXCEEDED",
        "FACIAL_ESTHETIC_EXIT_VIOLATION",
        "RESTORATIVE_WALL_TOO_THIN",
        "CHANNEL_BLIND_OR_NO_EXIT",
        "CHANNEL_TOO_SHORT",
        "MESH_TOPOLOGY_INVALID",
    )

    g = ReviewGraph()
    g.add(Artifact(id="seg", kind="segmentation"))
    g.add(Artifact(id="crown", kind="virtual_crown", depends_on=["seg"]))
    snap_before = _snapshot_review_graph(g)

    # 1. Empty site sequence -> UNKNOWN fail-closed
    d_empty = asc_emergence_diagnostics([], case_tag="ASC-EMPTY", review_graph=g)
    assert d_empty["overall_status"] == "UNKNOWN" and d_empty["passed"] is False
    assert d_empty["evidence_tier"] == "ESTIMATED"
    assert d_empty["review_mode"] == "draft_ai"
    assert d_empty["requires_doctor_confirmation"] is True
    assert d_empty["approval"] == "not_approved"
    assert d_empty["phi_free"] is True
    json.dumps(d_empty, allow_nan=False)

    # 2. Multi-site PASS + PASS -> PASS; PASS + FAIL -> FAIL
    v_ok, f_ok = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0)
    v_thin, f_thin = _make_closed_box_mesh(-3.5, 3.5, -3.5, 1.4, 0.0, 10.0)
    thr = _default_thresholds()

    q11 = evaluate_asc_emergence_qc(_default_site_spec(site_id="FDI-11", asc_angle_deg=6.0), v_ok, f_ok, thresholds=thr)
    q21 = evaluate_asc_emergence_qc(_default_site_spec(site_id="FDI-21", asc_angle_deg=9.0), v_ok, f_ok, thresholds=thr)
    q12_fail = evaluate_asc_emergence_qc(
        _default_site_spec(site_id="FDI-12", is_esthetic_zone=False),
        v_thin,
        f_thin,
        thresholds=thr,
    )

    d_pass = asc_emergence_diagnostics((q11, q21), case_tag="QUAD-1", review_graph=g)
    assert d_pass["overall_status"] == "PASS" and d_pass["passed"] is True
    assert d_pass["n_sites"] == 2 and d_pass["n_passed"] == 2 and d_pass["n_failed"] == 0
    assert d_pass["max_asc_angle_deg_overall"] == pytest.approx(9.0, abs=1e-12)
    json.dumps(d_pass, allow_nan=False)

    d_fail = asc_emergence_diagnostics([q11, q21, q12_fail], case_tag="QUAD-1", review_graph=g)
    assert d_fail["overall_status"] == "FAIL" and d_fail["passed"] is False
    assert d_fail["n_failed"] == 1
    assert d_fail["min_wall_thickness_mm_overall"] == pytest.approx(0.4, abs=1e-12)
    assert d_fail["blocking_reasons"] == ["RESTORATIVE_WALL_TOO_THIN"]
    json.dumps(d_fail, allow_nan=False)

    # 3. Duplicate site_id, non-list/tuple containers, and non-ReviewGraph objects rejected!
    with pytest.raises(AscEmergenceStepError):
        asc_emergence_diagnostics([q11, q11], case_tag="QUAD-1")
    with pytest.raises(AscEmergenceStepError):
        asc_emergence_diagnostics(collections.UserList([q11]))  # type: ignore[arg-type]
    with pytest.raises(AscEmergenceStepError):
        asc_emergence_diagnostics(_EvilList([q11]))
    with pytest.raises(AscEmergenceStepError):
        asc_emergence_diagnostics([q11], review_graph={"not_a_review_graph": True})

    # 4. ReviewGraph 100% immutable!
    assert _snapshot_review_graph(g) == snap_before


# ---------------------------------------------------------------------------
# Section I: Real Anonymized Demo Bundles (`real_lower` & `real_upper`) Smoke Entrypoint
# ---------------------------------------------------------------------------


def run_real_demo_bundles_asc_smoke() -> Dict[str, Dict[str, Any]]:
    """Run ASC emergence & ceramic wall QC on closed virtual crowns anchored via ``get_real_bundle(case_key)``."""
    from ImplantVNLib.logic.real_sample import get_real_bundle
    from ivn.crown import VirtualCrownSpec, generate_virtual_crown

    g = ReviewGraph()
    g.add(Artifact(id="real_bundle_seg", kind="segmentation"))
    snap_before = _snapshot_review_graph(g)

    thr = AscEmergenceThresholds(
        max_allowed_asc_angle_deg=25.0,
        min_facial_margin_from_incisal_mm=1.2,
        min_ceramic_wall_thickness_mm=0.8,
        max_exit_facial_cos=0.20,
        min_channel_length_mm=3.0,
    )

    out_summary: Dict[str, Dict[str, Any]] = {}
    for case_key, jaw, fdi_num, site_label in (
        ("real_lower", "lower", 41, "Site-41"),
        ("real_upper", "upper", 11, "Site-11"),
    ):
        bundle = get_real_bundle(case_key)
        assert bundle.case_key == case_key and len(bundle.meshes) >= 1
        ios_v = np.asarray(bundle.meshes[0].vertices_lps, dtype=np.float64)

        # Anchor at real anterior arch crest in CBCT_LPS:
        # In CBCT_LPS (+L, +P, +S): anterior labial/facial points toward -Y (anterior),
        # coronal occlusal axis points +Z for lower arch and -Z for upper arch!
        coronal_hat = np.array([0.0, 0.0, 1.0 if jaw == "lower" else -1.0], dtype=np.float64)
        facial_hat = np.array([0.0, -1.0, 0.0], dtype=np.float64)

        # Pick anterior-most IOS region (minimum Y in CBCT_LPS) to anchor the real-frame crown
        y_p10 = float(np.percentile(ios_v[:, 1], 10.0))
        ant_pts = ios_v[ios_v[:, 1] <= y_p10]
        crest_lps = np.median(ant_pts, axis=0)

        crown_h = 9.5
        plat_lps = crest_lps - 2.0 * coronal_hat
        crown_center_lps = plat_lps + (0.5 * crown_h) * coronal_hat

        # VirtualCrownSpec.axis_lps points platform -> apex (-coronal_hat)
        crown_v, crown_f = generate_virtual_crown(
            VirtualCrownSpec(
                site_fdi=fdi_num,
                center_lps=tuple(float(x) for x in crown_center_lps),
                axis_lps=tuple(float(x) for x in (-coronal_hat)),
                buccolingual_mm=7.4,
                mesiodistal_mm=8.0,
                height_mm=crown_h,
            )
        )

        # Labially tilted implant (16° toward facial_hat): 0° straight FAIL -> 18° lingual/palatal ASC rescues PASS!
        tilt_rad = math.radians(16.0)
        imp_axis = math.cos(tilt_rad) * coronal_hat + math.sin(tilt_rad) * facial_hat

        spec_straight = AscImplantSiteSpec(
            site_id=site_label,
            platform_lps=tuple(float(x) for x in plat_lps),
            implant_axis_lps=tuple(float(x) for x in imp_axis),
            facial_normal_lps=tuple(float(x) for x in facial_hat),
            screw_channel_radius_mm=0.95,
            pivot_offset_coronal_mm=1.2,
            asc_angle_deg=0.0,
            is_esthetic_zone=True,
        )
        qc_straight = evaluate_asc_emergence_qc(
            spec_straight, crown_v, crown_f, thresholds=thr, case_id=bundle.case_id
        )
        assert qc_straight.status == "FAIL" and "FACIAL_ESTHETIC_EXIT_VIOLATION" in qc_straight.failure_reasons

        spec_asc = dataclasses.replace(spec_straight, asc_angle_deg=18.0)
        qc = evaluate_asc_emergence_qc(spec_asc, crown_v, crown_f, thresholds=thr, case_id=bundle.case_id)
        assert qc.mesh_topology_valid is True and qc.channel_exits_crown is True
        assert qc.status == "PASS" and qc.passed is True
        assert qc.min_wall_thickness_mm is not None and qc.min_wall_thickness_mm >= 0.8

        # SE(3) 1000 mm invariance on real-frame crown
        R = _random_so3(1321 if jaw == "lower" else 1322)
        t_shift = np.array([600.0, -700.0, 387.2983346207417], dtype=np.float64)
        qc_se3 = evaluate_asc_emergence_qc(
            dataclasses.replace(
                spec_asc,
                platform_lps=tuple(float(x) for x in (R @ plat_lps + t_shift)),
                implant_axis_lps=tuple(float(x) for x in (R @ imp_axis)),
                facial_normal_lps=tuple(float(x) for x in (R @ facial_hat)),
            ),
            (R @ crown_v.T).T + t_shift,
            crown_f,
            thresholds=thr,
            case_id=bundle.case_id,
        )
        assert qc_se3.status == qc.status
        assert abs(qc_se3.min_wall_thickness_mm - qc.min_wall_thickness_mm) < 1e-11
        assert abs(qc_se3.exit_facial_cos - qc.exit_facial_cos) < 1e-11

        diag = asc_emergence_diagnostics([qc], case_tag=bundle.case_id, review_graph=g)
        assert diag["overall_status"] == "PASS" and diag["phi_free"] is True
        json.dumps(diag, allow_nan=False)
        out_summary[case_key] = diag

    assert _snapshot_review_graph(g) == snap_before
    return out_summary


def test_11_real_lower_and_real_upper_asc_emergence_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from ImplantVNLib.logic import real_sample as _rs
    except ModuleNotFoundError as exc:
        if exc.name == "pydicom":
            pytest.skip("pydicom not installed in minimal sandbox interpreter")
        raise

    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not env_dir:
        default_dir = REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
        try:
            if (
                (default_dir / "real_lower" / "manifest.json").is_file()
                and (default_dir / "real_upper" / "manifest.json").is_file()
            ):
                monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(default_dir))
        except OSError:
            pass

    try:
        available = _rs.real_samples_available()
    except OSError:
        available = False
    if not available:
        pytest.skip("real_lower/real_upper demo bundles not accessible in current sandbox")

    summary = run_real_demo_bundles_asc_smoke()
    assert summary["real_lower"]["overall_status"] == "PASS"
    assert summary["real_upper"]["overall_status"] == "PASS"


# ---------------------------------------------------------------------------
# Section J: AUDIT_V2132 R2 Regression Suite (All 1 P0 + 5 P1 + 4 P2 + 1 P3)
# ---------------------------------------------------------------------------


def _make_extruded_sagittal_mesh(
    profile_yz: List[Tuple[float, float]],
    *,
    half_x: float = 3.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build closed watertight outward-oriented prism from a CCW 2D ``(y, z)`` polygon extruded in ``[-half_x, +half_x]``."""
    n = len(profile_yz)
    verts: List[List[float]] = []
    for xv in (-half_x, half_x):
        for yv, zv in profile_yz:
            verts.append([float(xv), float(yv), float(zv)])

    faces: List[List[int]] = []
    for k in range(n):
        kn = (k + 1) % n
        faces.append([n + k, k, kn])
        faces.append([n + k, kn, n + kn])

    def _cross2(ia: int, ib: int, ic: int) -> float:
        ax, ay = profile_yz[ia]
        bx, by = profile_yz[ib]
        cx, cy = profile_yz[ic]
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    def _in_tri(ip: int, ia: int, ib: int, ic: int) -> bool:
        return _cross2(ia, ib, ip) >= 0.0 and _cross2(ib, ic, ip) >= 0.0 and _cross2(ic, ia, ip) >= 0.0

    rem = list(range(n))
    tris: List[Tuple[int, int, int]] = []
    while len(rem) > 3:
        clipped = False
        for idx in range(len(rem)):
            ia, ib, ic = rem[idx - 1], rem[idx], rem[(idx + 1) % len(rem)]
            if _cross2(ia, ib, ic) > 1.0e-12:
                if not any(_in_tri(ip, ia, ib, ic) for ip in rem if ip not in (ia, ib, ic)):
                    tris.append((ia, ib, ic))
                    rem.pop(idx)
                    clipped = True
                    break
        assert clipped, "ear-clip triangulation failed for sagittal profile"
    tris.append((rem[0], rem[1], rem[2]))
    for ia, ib, ic in tris:
        faces.append([ia, ic, ib])
        faces.append([n + ia, n + ib, n + ic])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_tapered_frustum_mesh(
    *,
    r_bot: float = 3.5,
    r_mid: float = 3.5,
    r_top: float = 0.5,
    z_bot: float = 0.0,
    z_mid: float = 8.908,
    z_top: float = 10.0,
    n_theta: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed watertight cylinder + tapered conical frustum roof with outward normals."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    verts: List[List[float]] = []
    for rad, zv in ((r_bot, z_bot), (r_mid, z_mid), (r_top, z_top)):
        for th in thetas:
            verts.append([rad * math.cos(float(th)), rad * math.sin(float(th)), float(zv)])
    bot_c = len(verts)
    verts.append([0.0, 0.0, float(z_bot)])
    top_c = len(verts)
    verts.append([0.0, 0.0, float(z_top)])
    faces: List[List[int]] = []
    for i in range(n_theta):
        j = (i + 1) % n_theta
        faces.append([bot_c, j, i])
        faces.append([i, j, n_theta + j])
        faces.append([i, n_theta + j, n_theta + i])
        faces.append([n_theta + i, n_theta + j, 2 * n_theta + j])
        faces.append([n_theta + i, 2 * n_theta + j, 2 * n_theta + i])
        faces.append([top_c, 2 * n_theta + i, 2 * n_theta + j])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_uv_sphere_mesh(
    radius: float = 5.0,
    center_z: float = 5.0,
    *,
    n_lat: int = 24,
    n_lon: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed watertight outward-oriented UV sphere."""
    verts: List[List[float]] = [[0.0, 0.0, center_z - radius]]
    for i in range(1, n_lat):
        phi = math.pi * float(i) / float(n_lat)
        rk = radius * math.sin(phi)
        zk = center_z - radius * math.cos(phi)
        for j in range(n_lon):
            th = 2.0 * math.pi * float(j) / float(n_lon)
            verts.append([rk * math.cos(th), rk * math.sin(th), zk])
    top_idx = len(verts)
    verts.append([0.0, 0.0, center_z + radius])
    faces: List[List[int]] = [[0, 1 + (j + 1) % n_lon, 1 + j] for j in range(n_lon)]
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r0 + jn, r1 + jn])
            faces.append([r0 + j, r1 + jn, r1 + j])
    rl = 1 + (n_lat - 2) * n_lon
    faces.extend([[rl + j, rl + (j + 1) % n_lon, top_idx] for j in range(n_lon)])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_domed_cylinder_mesh(
    *,
    radius: float = 3.5,
    z0: float = 0.0,
    z_cyl: float = 7.0,
    dome_h: float = 2.0,
    n_th: int = 36,
    n_ring: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed watertight cylinder capped by a smooth ellipsoidal dome."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    verts: List[List[float]] = [[radius * math.cos(float(t)), radius * math.sin(float(t)), z0] for t in thetas]
    for k in range(n_ring):
        frac = float(k) / float(n_ring)
        rk = radius * math.cos(0.5 * math.pi * frac)
        zk = z_cyl + dome_h * math.sin(0.5 * math.pi * frac)
        verts.extend([[rk * math.cos(float(t)), rk * math.sin(float(t)), zk] for t in thetas])
    bot_c = len(verts)
    verts.append([0.0, 0.0, z0])
    top_c = len(verts)
    verts.append([0.0, 0.0, z_cyl + dome_h])
    faces: List[List[int]] = []
    for i in range(n_th):
        j = (i + 1) % n_th
        faces.append([bot_c, j, i])
        faces.append([i, j, n_th + j])
        faces.append([i, n_th + j, n_th + i])
    for k in range(n_ring - 1):
        r0 = (1 + k) * n_th
        r1 = (2 + k) * n_th
        for i in range(n_th):
            j = (i + 1) % n_th
            faces.append([r0 + i, r0 + j, r1 + j])
            faces.append([r0 + i, r1 + j, r1 + i])
    rl = n_ring * n_th
    faces.extend([[rl + i, rl + (i + 1) % n_th, top_c] for i in range(n_th)])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_12_p0_1_curved_crown_monotonicity_concavity_frustum_azimuth_and_steep_exit() -> None:
    from ivn.crown import VirtualCrownSpec, generate_virtual_crown

    thr = _default_thresholds(min_ceramic_wall_thickness_mm=0.8)

    # 1a. VirtualCrown width monotonicity: wider crown -> strictly thicker lateral wall & PASS
    w_walls: List[float] = []
    for width_mm in (8.0, 14.0, 20.0):
        vc_v, vc_f = generate_virtual_crown(
            VirtualCrownSpec(
                site_fdi=46,
                center_lps=(0.0, 0.0, 4.75),
                axis_lps=(0.0, 0.0, -1.0),
                buccolingual_mm=width_mm,
                mesiodistal_mm=width_mm,
                height_mm=9.5,
            )
        )
        qc = evaluate_asc_emergence_qc(
            _default_site_spec(pivot_offset_coronal_mm=1.2, screw_channel_radius_mm=1.0, is_esthetic_zone=False),
            vc_v,
            vc_f,
            thresholds=thr,
        )
        assert qc.status == "PASS" and qc.min_wall_thickness_mm is not None
        w_walls.append(qc.min_wall_thickness_mm)
    assert w_walls[0] > 2.5 and w_walls[0] < w_walls[1] < w_walls[2] and w_walls[2] > 8.0

    # 1b. VirtualCrown bore-radius monotonicity: smaller bore -> strictly thicker wall (exact -dR) & PASS
    v11, f11 = generate_virtual_crown(
        VirtualCrownSpec(
            site_fdi=11,
            center_lps=(0.0, 0.0, 4.75),
            axis_lps=(0.0, 0.0, -1.0),
            buccolingual_mm=7.4,
            mesiodistal_mm=8.0,
            height_mm=9.5,
        )
    )
    r_walls: List[float] = []
    for rb in (0.40, 0.80, 0.95, 1.50):
        qc = evaluate_asc_emergence_qc(
            _default_site_spec(pivot_offset_coronal_mm=1.2, screw_channel_radius_mm=rb, is_esthetic_zone=False),
            v11,
            f11,
            thresholds=thr,
        )
        assert qc.status == "PASS" and qc.min_wall_thickness_mm is not None
        r_walls.append(qc.min_wall_thickness_mm)
    assert r_walls[0] > r_walls[1] > r_walls[2] > r_walls[3] > 1.8
    assert (r_walls[0] - r_walls[3]) == pytest.approx(1.50 - 0.40, abs=1e-12)

    # 1c. Normal thick molar (VirtualCrown FDI-46, 9.5x10.5 mm, imp_tilt=12°, asc=0°) -> PASS (> 2.0 mm)
    vm46, fm46 = generate_virtual_crown(
        VirtualCrownSpec(
            site_fdi=46,
            center_lps=(0.0, 0.0, 4.75),
            axis_lps=(0.0, 0.0, -1.0),
            buccolingual_mm=9.5,
            mesiodistal_mm=10.5,
            height_mm=9.5,
        )
    )
    qc_molar = evaluate_asc_emergence_qc(
        _default_site_spec(
            implant_axis_lps=(0.0, math.sin(math.radians(12.0)), math.cos(math.radians(12.0))),
            pivot_offset_coronal_mm=1.2,
            screw_channel_radius_mm=1.0,
            is_esthetic_zone=False,
        ),
        vm46,
        fm46,
        thresholds=thr,
    )
    assert qc_molar.status == "PASS" and qc_molar.min_wall_thickness_mm is not None and qc_molar.min_wall_thickness_mm > 2.0

    # 1d. Analytical sphere (R=5.0, center=(0,0,5), pivot=(0,0,5)): monotonically decreasing wall as R_bore increases
    for n_lat in (12, 24):
        v_sp, f_sp = _make_uv_sphere_mesh(5.0, 5.0, n_lat=n_lat, n_lon=48)
        sp_walls: List[float] = []
        for rb in (0.5, 1.0, 1.5):
            q_sp = evaluate_asc_emergence_qc(
                _default_site_spec(
                    platform_lps=(0.0, 0.0, 5.0),
                    pivot_offset_coronal_mm=0.0,
                    screw_channel_radius_mm=rb,
                    is_esthetic_zone=False,
                ),
                v_sp,
                f_sp,
                thresholds=thr,
            )
            assert q_sp.status == "PASS" and q_sp.min_wall_thickness_mm is not None
            sp_walls.append(q_sp.min_wall_thickness_mm)
        assert sp_walls[0] > sp_walls[1] > sp_walls[2] > 1.5
        assert (sp_walls[0] - sp_walls[2]) == pytest.approx(1.0, abs=1e-12)

    # 2a. Thin 0.20 mm concave palatal wall (prof_conc) -> MUST FAIL RESTORATIVE_WALL_TOO_THIN at exact 0.200000 mm
    prof_conc = [(-3.5, 0.0), (3.5, 0.0), (3.5, 9.0), (1.2, 8.437), (-0.5, 7.818), (-1.2, 7.80), (-3.5, 6.19)]
    v_conc, f_conc = _make_extruded_sagittal_mesh(prof_conc, half_x=3.5)
    qc_conc = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=1.0, is_esthetic_zone=False),
        v_conc,
        f_conc,
        thresholds=thr,
    )
    assert qc_conc.status == "FAIL" and qc_conc.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)
    assert qc_conc.min_wall_thickness_mm == pytest.approx(0.2, abs=1e-12)

    # 2b. Tapered 20° frustum: r_top=0.5 < R_bore=1.0 -> perforated (0.0 mm FAIL); r_top=2.0 -> 2*cos(pi/48)-1 PASS
    v_fr_bad, f_fr_bad = _make_tapered_frustum_mesh(r_top=0.5, z_mid=8.908, z_top=10.0)
    qc_fr_bad = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=1.0, is_esthetic_zone=False),
        v_fr_bad,
        f_fr_bad,
        thresholds=thr,
    )
    assert qc_fr_bad.status == "FAIL" and qc_fr_bad.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)
    assert qc_fr_bad.min_wall_thickness_mm == pytest.approx(0.0, abs=1e-12)

    v_fr_ok, f_fr_ok = _make_tapered_frustum_mesh(r_top=2.0, z_mid=8.908, z_top=10.0)
    qc_fr_ok = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=1.0, is_esthetic_zone=False),
        v_fr_ok,
        f_fr_ok,
        thresholds=thr,
    )
    assert qc_fr_ok.status == "PASS"
    assert qc_fr_ok.min_wall_thickness_mm == pytest.approx(2.0 * math.cos(math.pi / 48.0) - 1.0, abs=1e-12)

    # 3. 0° physical bore azimuth invariance on domed cylinder (0° vs 15° vs 37° vs 90° -> 0.0 mm diff)
    v_dc, f_dc = _make_domed_cylinder_mesh(radius=3.5, z0=0.0, z_cyl=7.0, dome_h=2.0, n_th=36, n_ring=8)
    qc_az0 = evaluate_asc_emergence_qc(
        _default_site_spec(
            pivot_offset_coronal_mm=1.0,
            screw_channel_radius_mm=1.0,
            asc_angle_deg=0.0,
            asc_tilt_direction_lps=(1.0, 0.0, 0.0),
            is_esthetic_zone=False,
        ),
        v_dc,
        f_dc,
        thresholds=thr,
    )
    assert qc_az0.status == "PASS" and qc_az0.min_wall_thickness_mm is not None and qc_az0.min_wall_thickness_mm > 1.5
    for deg in (15.0, 37.0, 90.0, 143.0):
        qc_az = evaluate_asc_emergence_qc(
            _default_site_spec(
                pivot_offset_coronal_mm=1.0,
                screw_channel_radius_mm=1.0,
                asc_angle_deg=0.0,
                asc_tilt_direction_lps=(math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0),
                is_esthetic_zone=False,
            ),
            v_dc,
            f_dc,
            thresholds=thr,
        )
        assert qc_az.status == "PASS"
        assert abs(qc_az.min_wall_thickness_mm - qc_az0.min_wall_thickness_mm) <= 1e-13

    # 4. Steep 78° exit (nz = 0.2079 <= 0.25): no hardcoded nz > 0.25 collapse to 0.0 mm
    prof_steep = [(-3.5, 0.0), (3.5, 0.0), (3.5, 10.0), (0.8502, 10.0), (-0.8502, 2.0), (-3.5, 2.0)]
    v_st, f_st = _make_extruded_sagittal_mesh(prof_steep, half_x=3.5)
    qc_st1 = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.1, is_esthetic_zone=False),
        v_st,
        f_st,
        thresholds=_default_thresholds(min_ceramic_wall_thickness_mm=0.5),
    )
    assert qc_st1.status == "PASS" and qc_st1.min_wall_thickness_mm == pytest.approx(0.7502, abs=1e-12)
    qc_st2 = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=2.5, screw_channel_radius_mm=0.1, is_esthetic_zone=False),
        v_st,
        f_st,
        thresholds=thr,
    )
    assert qc_st2.status == "PASS" and qc_st2.min_wall_thickness_mm == pytest.approx(3.4, abs=1e-12)

    # 5. Vertex/face/cyclic-winding permutation invariance on prof_conc & domed cylinder
    rng_perm = np.random.default_rng(20261322)
    for vm, fm, sp_m, ref_q in (
        (v_conc, f_conc, _default_site_spec(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=1.0, is_esthetic_zone=False), qc_conc),
        (v_dc, f_dc, _default_site_spec(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=1.0, is_esthetic_zone=False), qc_az0),
    ):
        for _ in range(5):
            vp = rng_perm.permutation(len(vm))
            inv_vp = np.empty_like(vp)
            inv_vp[vp] = np.arange(len(vm))
            fp = rng_perm.permutation(len(fm))
            f_perm = inv_vp[fm[fp]]
            # Cyclic shift winding of each triangle randomly
            for row_i in range(len(f_perm)):
                sh = int(rng_perm.integers(0, 3))
                if sh == 1:
                    f_perm[row_i] = [f_perm[row_i, 1], f_perm[row_i, 2], f_perm[row_i, 0]]
                elif sh == 2:
                    f_perm[row_i] = [f_perm[row_i, 2], f_perm[row_i, 0], f_perm[row_i, 1]]
            qp = evaluate_asc_emergence_qc(sp_m, vm[vp], f_perm, thresholds=thr)
            assert qp.status == ref_q.status and qp.failure_reasons == ref_q.failure_reasons
            assert abs(qp.min_wall_thickness_mm - ref_q.min_wall_thickness_mm) <= 1e-13


def test_13_p1_1_coronal_obstruction_open_molar_fossa_pass_and_sloped_overhang_fail() -> None:
    thr = _default_thresholds()

    # 1. Open concave molar occlusal fossa (ZERO overhang; all occlusal faces have nz > 0) -> PASS (wall = 2.8 mm)
    prof_molar = [(-4.0, 0.0), (4.0, 0.0), (4.0, 9.0), (1.4, 9.0), (0.4, 8.0), (-0.4, 8.0), (-1.4, 9.0), (-4.0, 9.0)]
    v_mol, f_mol = _make_extruded_sagittal_mesh(prof_molar, half_x=4.0)
    qc_mol = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=1.2, is_esthetic_zone=False),
        v_mol,
        f_mol,
        thresholds=thr,
    )
    assert qc_mol.status == "PASS" and qc_mol.channel_exits_crown is True and qc_mol.failure_reasons == ()
    assert qc_mol.min_wall_thickness_mm == pytest.approx(2.8, abs=1e-12)

    # 2. Solid overhanging roof blocking 85%, 5%, and 1% of screwdriver on 60° oblique exit -> FAIL CHANNEL_BLIND_OR_NO_EXIT
    for y_tip in (-0.15, -0.95, -0.99):
        prof_ovh = [
            (-3.5, 0.0), (3.5, 0.0), (3.5, 7.5), (1.443, 7.5),
            (-1.5, 2.402), (-2.8, 2.402), (-2.8, 5.5), (y_tip, 5.5), (y_tip, 6.5), (-3.5, 6.5),
        ]
        v_ovh, f_ovh = _make_extruded_sagittal_mesh(prof_ovh, half_x=3.5)
        qc_ovh = evaluate_asc_emergence_qc(
            _default_site_spec(pivot_offset_coronal_mm=0.5, screw_channel_radius_mm=1.0, is_esthetic_zone=False),
            v_ovh,
            f_ovh,
            thresholds=thr,
        )
        assert qc_ovh.status == "FAIL" and qc_ovh.channel_exits_crown is False
        assert qc_ovh.failure_reasons == ("CHANNEL_BLIND_OR_NO_EXIT",)

    # 3. Overhang tucked BELOW s_out=5.0004 (at z=4.6) on lower side of 60° exit -> STILL caught FAIL!
    prof_ovh_low = [
        (-3.5, 0.0), (3.5, 0.0), (3.5, 7.5), (1.443, 7.5),
        (-1.5, 2.402), (-2.8, 2.402), (-2.8, 4.6), (-0.4, 4.6), (-0.4, 5.6), (-3.5, 5.6),
    ]
    v_ovl, f_ovl = _make_extruded_sagittal_mesh(prof_ovh_low, half_x=3.5)
    qc_ovl = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=0.5, screw_channel_radius_mm=1.0, is_esthetic_zone=False),
        v_ovl,
        f_ovl,
        thresholds=thr,
    )
    assert qc_ovl.status == "FAIL" and qc_ovl.channel_exits_crown is False
    assert qc_ovl.failure_reasons == ("CHANNEL_BLIND_OR_NO_EXIT",)


def test_14_p1_2_p2_1_p2_3_continuous_facial_incisal_crest_threshold_independence_and_oblique_clearance() -> None:
    # P1-2: Beveled labial crown -> picks facial-incisal edge (0.3, 5.0), NOT cervical collar (4.0, 1.5)
    prof_bevel = [(-4.0, 0.0), (4.0, 0.0), (4.0, 1.5), (0.3, 5.0), (-3.5, 5.0), (-4.0, 2.0)]
    v_bev, f_bev = _make_extruded_sagittal_mesh(prof_bevel, half_x=4.0)
    qc_bev = evaluate_asc_emergence_qc(
        _default_site_spec(
            platform_lps=(0.0, -1.6, 0.0),
            pivot_offset_coronal_mm=0.5,
            screw_channel_radius_mm=0.6,
            is_esthetic_zone=True,
        ),
        v_bev,
        f_bev,
        thresholds=_default_thresholds(min_facial_margin_from_incisal_mm=2.0),
    )
    assert qc_bev.status == "FAIL" and qc_bev.failure_reasons == ("FACIAL_ESTHETIC_EXIT_VIOLATION",)
    assert qc_bev.facial_incisal_margin_mm == pytest.approx(1.3, abs=1e-12)

    # P2-1: Measured facial_incisal_margin_mm MUST NOT mutate when caller changes max_exit_facial_cos
    prof_thr2 = [(-3.0, 0.0), (3.0, 0.0), (1.0, 1.8), (-2.5, 2.5)]
    v_t2, f_t2 = _make_extruded_sagittal_mesh(prof_thr2, half_x=3.0)
    sp_t2 = _default_site_spec(
        platform_lps=(0.0, -1.0, 0.0),
        pivot_offset_coronal_mm=0.2,
        screw_channel_radius_mm=0.3,
        is_esthetic_zone=False,
    )
    margins = [
        evaluate_asc_emergence_qc(
            sp_t2,
            v_t2,
            f_t2,
            thresholds=_default_thresholds(max_exit_facial_cos=c_val, min_channel_length_mm=1.0),
        ).facial_incisal_margin_mm
        for c_val in (0.05, 0.10, 0.20, 0.30, 0.50)
    ]
    assert all(m is not None and abs(m - margins[0]) == 0.0 for m in margins)


def test_15_p1_3_p1_4_p2_4_sos_exact_taylor_tie_continuous_entry_cap_and_large_scale() -> None:
    thr = _default_thresholds()

    # P1-3: Apical concave crease below pivot (z=-2, piv=2.0) -> PASS at identity, 12 azimuths, and 32x SE(3) 1000 mm
    prof_notch = [(-3.5, -5.0), (3.5, -5.0), (3.5, 10.0), (-3.5, 10.0), (-3.5, -1.0), (0.0, -2.0), (-3.5, -3.0)]
    v_nt, f_nt = _make_extruded_sagittal_mesh(prof_notch, half_x=3.5)
    sp_nt = _default_site_spec(pivot_offset_coronal_mm=2.0, screw_channel_radius_mm=1.0, is_esthetic_zone=False)
    qc_nt0 = evaluate_asc_emergence_qc(sp_nt, v_nt, f_nt, thresholds=thr)
    assert qc_nt0.status == "PASS" and qc_nt0.channel_length_mm == pytest.approx(8.0, abs=1e-12)
    assert qc_nt0.min_wall_thickness_mm == pytest.approx(2.5, abs=1e-12)

    rng_nt = np.random.default_rng(42)
    for k in range(32):
        R = _random_so3(1000 + k)
        d = rng_nt.normal(size=3)
        t = (d / np.linalg.norm(d)) * 1000.0
        qt = evaluate_asc_emergence_qc(
            dataclasses.replace(
                sp_nt,
                platform_lps=tuple(float(x) for x in t),
                implant_axis_lps=tuple(float(x) for x in (R @ np.array([0.0, 0.0, 1.0]))),
                facial_normal_lps=tuple(float(x) for x in (R @ np.array([0.0, 1.0, 0.0]))),
            ),
            (R @ v_nt.T).T + t,
            f_nt,
            thresholds=thr,
        )
        assert qt.status == "PASS"
        assert abs(qt.channel_length_mm - 8.0) < 1e-11
        assert abs(qt.min_wall_thickness_mm - 2.5) < 1e-11

    # P1-4: Continuous entry cap exclusion across s_en = 0 / -1e-9 / -1e-8 (ZERO 3.64 mm cliff) + 32x SE(3) 1000 mm
    v_b8, f_b8 = _make_closed_box_mesh(-8.0, 8.0, -8.0, 8.0, 0.0, 10.0)
    q_piv0 = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=0.0, asc_angle_deg=20.0, screw_channel_radius_mm=1.0, is_esthetic_zone=False),
        v_b8,
        f_b8,
        thresholds=thr,
    )
    # The far top edge is beyond s_out. Its perpendicular distance is the
    # projection of (8, 10) onto the transverse axis of the 20° bore.
    angle = math.radians(20.0)
    expected = 8.0 * math.cos(angle) - 10.0 * math.sin(angle) - 1.0
    assert q_piv0.status == "PASS" and q_piv0.min_wall_thickness_mm == pytest.approx(expected, abs=1e-11, rel=0)
    for piv_eps in (1.0e-10, 1.0e-9 * math.cos(math.radians(20.0)), 1.0e-8):
        q_pe = evaluate_asc_emergence_qc(
            _default_site_spec(pivot_offset_coronal_mm=piv_eps, asc_angle_deg=20.0, screw_channel_radius_mm=1.0, is_esthetic_zone=False),
            v_b8,
            f_b8,
            thresholds=thr,
        )
        assert q_pe.status == "PASS"
        assert abs(q_pe.min_wall_thickness_mm - q_piv0.min_wall_thickness_mm) < 1e-7

    sp_cliff = _default_site_spec(
        pivot_offset_coronal_mm=1.0e-9 * math.cos(math.radians(20.0)),
        asc_angle_deg=20.0,
        screw_channel_radius_mm=1.0,
        is_esthetic_zone=False,
    )
    rng_cl = np.random.default_rng(12345)
    for k in range(32):
        R = _random_so3(6000 + k)
        d = rng_cl.normal(size=3)
        t = (d / np.linalg.norm(d)) * 1000.0
        qt = evaluate_asc_emergence_qc(
            dataclasses.replace(
                sp_cliff,
                platform_lps=tuple(float(x) for x in t),
                implant_axis_lps=tuple(float(x) for x in (R @ np.array([0.0, 0.0, 1.0]))),
                facial_normal_lps=tuple(float(x) for x in (R @ np.array([0.0, 1.0, 0.0]))),
            ),
            (R @ v_b8.T).T + t,
            f_b8,
            thresholds=thr,
        )
        assert qt.status == "PASS"
        assert abs(qt.min_wall_thickness_mm - q_piv0.min_wall_thickness_mm) < 1e-7

    # P1-4 safety guard: thin lateral facial wall when backward tilted ray hits facial wall MUST STILL FAIL!
    v_tf, f_tf = _make_closed_box_mesh(-8.0, 8.0, -8.0, 1.4, 0.0, 10.0)
    q_tf = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=5.0, asc_angle_deg=25.0, screw_channel_radius_mm=1.0, is_esthetic_zone=False),
        v_tf,
        f_tf,
        thresholds=thr,
    )
    assert q_tf.status == "FAIL" and q_tf.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)
    assert q_tf.min_wall_thickness_mm == pytest.approx(1.4 / math.cos(math.radians(25.0)) - 1.0, abs=1e-12)

    # P2-4: Large-scale 1e20 mm closed box does not underflow float64 ULP on cap clipping
    v_big, f_big = _make_closed_box_mesh(-3.0e20, 3.0e20, -3.0e20, 3.0e20, 0.0, 1.0e21)
    q_big = evaluate_asc_emergence_qc(
        _default_site_spec(pivot_offset_coronal_mm=0.0, screw_channel_radius_mm=1.0, is_esthetic_zone=False),
        v_big,
        f_big,
        thresholds=thr,
    )
    assert q_big.status == "PASS"
    assert q_big.min_wall_thickness_mm == pytest.approx(3.0e20, rel=1e-12)
    assert q_big.channel_length_mm == pytest.approx(1.0e21, rel=1e-12)


def test_16_p1_5_p2_2_p3_1_unicode_dedup_euler_ray_forgeries_canonical_order_and_review_graph_subclass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v_ok, f_ok = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0)
    v_thin, f_thin = _make_closed_box_mesh(-3.5, 3.5, -3.5, 1.4, 0.0, 10.0)
    thr = _default_thresholds()
    qc_ok = evaluate_asc_emergence_qc(_default_site_spec(site_id="IMP-11"), v_ok, f_ok, thresholds=thr)

    # P1-5: Canonical NFKC + Unicode-dash + casefold duplicate site_id rejection (all 6+ pairs)
    for sid_a, sid_b in (
        ("m\u00e3o_11", "ma\u0303o_11"),       # NFC vs NFD
        ("IMP-11", "\uff29\uff2d\uff30-11"),   # Fullwidth NFKC
        ("fi-11", "\ufb01-11"),                # Ligature NFKC
        ("Site2", "Site\u00b2"),               # Superscript NFKC
        ("IMP-11", "IMP\u201011"),             # Unicode hyphen
        ("IMP-11", "IMP\u201311"),             # En-dash
        ("IMP-11", "IMP\u221211"),             # Minus sign
        ("IMP-11", "imp-11"),                  # Casefold duplicate
    ):
        qa = dataclasses.replace(qc_ok, site_id=sid_a)
        qb = dataclasses.replace(qc_ok, site_id=sid_b)
        with pytest.raises(AscEmergenceStepError):
            asc_emergence_diagnostics([qa, qb])

    # P3-1: Canonical blocking_reasons order independent of qc_results permutation + reject ReviewGraph subclasses
    q_thin = evaluate_asc_emergence_qc(
        _default_site_spec(site_id="S-THIN", is_esthetic_zone=False), v_thin, f_thin, thresholds=thr
    )
    q_ang = evaluate_asc_emergence_qc(
        _default_site_spec(site_id="S-ANG", asc_angle_deg=28.0, is_esthetic_zone=False), v_ok, f_ok, thresholds=thr
    )
    d_ta = asc_emergence_diagnostics([q_thin, q_ang])
    d_at = asc_emergence_diagnostics([q_ang, q_thin])
    assert d_ta["blocking_reasons"] == ["ASC_ANGLE_EXCEEDED", "RESTORATIVE_WALL_TOO_THIN"]
    assert d_at["blocking_reasons"] == ["ASC_ANGLE_EXCEEDED", "RESTORATIVE_WALL_TOO_THIN"]

    class _FakeReviewGraph(ReviewGraph):
        pass

    with pytest.raises(AscEmergenceStepError):
        asc_emergence_diagnostics([qc_ok], review_graph=_FakeReviewGraph())

    # P2-2: Forged off-centerline / backward exit at 1e10 mm, forged pivot, and Euler/parity violations rejected by BOTH
    qc_blind = evaluate_asc_emergence_qc(
        _default_site_spec(platform_lps=(10.0, 0.0, 0.0)), v_ok, f_ok, thresholds=thr
    )
    assert qc_blind.mesh_topology_valid is True and qc_blind.channel_exits_crown is False

    forged_specs = [
        (qc_ok, {"platform_lps": (1.0e10, 0.0, 0.0), "pivot_lps": (1.0e10, 0.0, 1.5), "exit_point_lps": (1.0e10 + 50000.0, 0.0, -5000.0)}),
        (qc_ok, {"platform_lps": (1.0e10, 0.0, 0.0), "pivot_lps": (1.0e10, 0.0, 1.5), "exit_point_lps": (1.0e10 + 50000.0, 0.0, 10.0)}),
        (qc_ok, {"platform_lps": (1.0e10, 0.0, 0.0), "pivot_lps": (1.0e10, 0.0, 1000.0), "exit_point_lps": (1.0e10, 0.0, 1008.5)}),
        (qc_ok, {"n_welded_vertices": 100, "n_crown_faces": 5}),
        (qc_ok, {"n_welded_vertices": 100, "n_crown_faces": 6}),
        (qc_blind, {"n_welded_vertices": 100, "n_crown_faces": 5}),
        (qc_blind, {"n_welded_vertices": 100, "n_crown_faces": 6}),
    ]
    for base_qc, bad_kw in forged_specs:
        with pytest.raises(AscEmergenceQCError):
            dataclasses.replace(base_qc, **bad_kw)

    monkeypatch.setattr(AscEmergenceQC, "validate", lambda self: None)
    for base_qc, bad_kw in forged_specs:
        forged = copy.copy(base_qc)
        for k, val in bad_kw.items():
            object.__setattr__(forged, k, val)
        with pytest.raises(AscEmergenceStepError):
            asc_emergence_diagnostics([forged])


# AUDIT_V2132R: exercise the old discontinuities on both sides, in physical mm.
@pytest.mark.parametrize("posed", [False, True], ids=["identity", "rigid-1000mm"])
@pytest.mark.parametrize("shape", ["frustum", "concavity"])
def test_17_bore_clearance_across_shallow_shoulders(shape: str, posed: bool) -> None:
    rotation = _random_so3(13203) if posed else np.eye(3)
    shift = np.array([600.0, 0.0, -800.0]) if posed else np.zeros(3)
    site = _default_site_spec(
        platform_lps=tuple(shift.tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()),
        facial_normal_lps=tuple(rotation[:, 1].tolist()),
        pivot_offset_coronal_mm=1.0,
        screw_channel_radius_mm=1.0,
        is_esthetic_zone=False,
    )
    thresholds = _default_thresholds(min_ceramic_wall_thickness_mm=0.8)
    heights = range(900, 921) if shape == "frustum" else range(695, 711)
    for hundredths in heights:
        h = hundredths / 100.0
        if shape == "frustum":
            vertices, faces = _make_tapered_frustum_mesh(z_mid=h, r_top=0.5)
            # On each meridian the cylinder cuts the taper at z = 10 - (10 - h)/6.
            expected = 0.0
        else:
            profile = [
                (-3.5, 0.0), (3.5, 0.0), (3.5, 9.0), (1.2, 8.437),
                (-0.5, 7.818), (-1.2, 7.80), (-3.5, h),
            ]
            vertices, faces = _make_extruded_sagittal_mesh(profile, half_x=3.5)
            expected = 1.2 - site.screw_channel_radius_mm
        qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=thresholds)
        assert qc.min_wall_thickness_mm == pytest.approx(expected, abs=1e-11, rel=0), h
        assert qc.status == "FAIL" and qc.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",), h


@pytest.mark.parametrize("posed", [False, True], ids=["identity", "rigid-1000mm"])
def test_18_facial_table_edge_is_independent_of_collar_height(posed: bool) -> None:
    rotation = _random_so3(13204) if posed else np.eye(3)
    shift = np.array([0.0, -600.0, 800.0]) if posed else np.zeros(3)
    site = _default_site_spec(
        platform_lps=tuple((shift - 1.6 * rotation[:, 1]).tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()),
        facial_normal_lps=tuple(rotation[:, 1].tolist()),
        pivot_offset_coronal_mm=0.5,
        screw_channel_radius_mm=0.6,
    )
    thresholds = _default_thresholds(min_facial_margin_from_incisal_mm=2.0)
    for h in sorted([k / 100.0 for k in range(350, 421, 5)] + [3.843, 3.84375, 3.844]):
        profile = [(-4.0, 0.0), (4.0, 0.0), (4.0, h), (0.3, 5.0), (-3.5, 5.0), (-4.0, 2.0)]
        vertices, faces = _make_extruded_sagittal_mesh(profile, half_x=4.0)
        qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=thresholds)
        assert qc.facial_incisal_margin_mm == pytest.approx(0.3 - (-1.6 + 0.6), abs=1e-12, rel=0), h
        assert qc.status == "FAIL" and qc.failure_reasons == ("FACIAL_ESTHETIC_EXIT_VIOLATION",), h


@pytest.mark.parametrize("translation,offset", [(1.0e10, 0.09), (1.0e12, 5.0)])
def test_19_translation_cannot_mask_ray_or_pivot_error(
    translation: float, offset: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vertices, faces = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0)
    qc = evaluate_asc_emergence_qc(_default_site_spec(), vertices, faces, thresholds=_default_thresholds())
    valid = dataclasses.replace(
        qc, platform_lps=(translation, 0.0, 0.0), pivot_lps=(translation, 0.0, 1.5),
        exit_point_lps=(translation, 0.0, 10.0),
    )
    assert asc_emergence_diagnostics([valid])["overall_status"] == "PASS"
    # An oblique ray translated in all axes loses precision in both
    # its axial projection and the three perpendicular residuals.
    rotation = _random_so3(13205)
    axis = rotation[:, 2]
    shift = np.array([translation, -translation, translation])
    oblique = dataclasses.replace(
        qc, platform_lps=tuple(shift.tolist()), pivot_lps=tuple((shift + 1.5 * axis).tolist()),
        exit_point_lps=tuple((shift + 10.0 * axis).tolist()), implant_axis_lps=tuple(axis.tolist()),
        asc_axis_lps=tuple(axis.tolist()), exit_normal_lps=tuple(axis.tolist()),
        facial_normal_lps=tuple(rotation[:, 1].tolist()),
    )
    assert asc_emergence_diagnostics([oblique])["overall_status"] == "PASS"
    # Shift the exit alone, then the entire ray without moving the platform.
    for shift_pivot in (False, True):
        changes = {"exit_point_lps": (translation + offset, 0.0, 10.0)}
        if shift_pivot:
            changes["pivot_lps"] = (translation + offset, 0.0, 1.5)
        with pytest.raises(AscEmergenceQCError):
            dataclasses.replace(valid, **changes)
        with monkeypatch.context() as patch:
            patch.setattr(AscEmergenceQC, "validate", lambda self: None)
            forged = dataclasses.replace(valid, **changes)
            with pytest.raises(AscEmergenceStepError):
                asc_emergence_diagnostics([forged])


def test_20_aperture_meets_polygon_side_before_vertices_and_survives_retriangulation() -> None:
    site = _default_site_spec(pivot_offset_coronal_mm=1.0, is_esthetic_zone=False)
    for n in (6, 12, 48):
        # The vertices clear the bore, but the middle of each edge is inside.
        for top in (0.5, 0.5 * (1.0 + 1.0 / math.cos(math.pi / n)), 2.2):
            vertices, faces = _make_tapered_frustum_mesh(z_mid=9.20, r_top=top, n_theta=n)
            # Replace the centre fan with a fan from a perimeter vertex.
            outer = [row for row in faces.tolist() if 3 * n + 1 not in row]
            outer.extend([2 * n, 2 * n + i, 2 * n + i + 1] for i in range(1, n - 1))
            expected = max(0.0, top * math.cos(math.pi / n) - site.screw_channel_radius_mm)
            for v, f in ((vertices, faces), (vertices[:-1], np.asarray(outer))):
                qc = evaluate_asc_emergence_qc(site, v, f, thresholds=_default_thresholds())
                assert qc.min_wall_thickness_mm == pytest.approx(expected, abs=1e-12, rel=0)
                assert qc.status == ("PASS" if expected >= 0.8 else "FAIL")


@pytest.mark.parametrize("posed", [False, True], ids=["identity", "rigid-1000mm"])
def test_21_perturbed_tapers_and_intact_barrel_vaults(posed: bool) -> None:
    rotation = _random_so3(13205) if posed else np.eye(3)
    shift = np.array([600.0, 0.0, -800.0]) if posed else np.zeros(3)
    site = _default_site_spec(
        platform_lps=tuple(shift.tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()),
        facial_normal_lps=tuple(rotation[:, 1].tolist()),
        pivot_offset_coronal_mm=1.0,
        is_esthetic_zone=False,
    )

    def check(v: np.ndarray, f: np.ndarray, angle: float, expected: float) -> None:
        qc = evaluate_asc_emergence_qc(
            dataclasses.replace(site, asc_angle_deg=angle), v @ rotation.T + shift, f,
            thresholds=_default_thresholds(),
        )
        assert qc.min_wall_thickness_mm == pytest.approx(expected, abs=1e-11, rel=0)
        assert qc.status == ("PASS" if expected >= 0.8 else "FAIL")
        assert qc.failure_reasons == (() if expected >= 0.8 else ("RESTORATIVE_WALL_TOO_THIN",))

    for rise in (1e-5, 1e-3):
        for n in (6, 48):
            for top in (0.5, 1.2, 2.2):
                vertices, faces = _make_tapered_frustum_mesh(z_mid=9.06, n_theta=n, r_top=top)
                vertices[-1, 2] += rise
                check(vertices, faces, 0.0, max(0.0, top * math.cos(math.pi / n) - 1.0))

    n = 6
    vertices, faces = _make_tapered_frustum_mesh(z_mid=9.20, n_theta=n)
    outer = [row for row in faces.tolist() if 3 * n + 1 not in row]
    outer.extend([2 * n, 2 * n + i, 2 * n + i + 1] for i in range(1, n - 1))
    for angle in (0.01, 1.0, 5.0, 8.0):
        check(vertices[:-1], np.asarray(outer), angle, 0.0)

    # An odd count puts the apex on a seam, an even count inside a planar strip.
    for samples in (15, 16):
        profile = [(-3.5, 0.0), (3.5, 0.0)]
        profile.extend((float(y), float(9.0 - 0.08 * y * y)) for y in np.linspace(3.5, -3.5, samples))
        vertices, faces = _make_extruded_sagittal_mesh(profile, half_x=3.5)
        check(vertices, faces, 0.0, 2.5)


@pytest.mark.parametrize("posed", [False, True], ids=["identity", "rigid-1000mm"])
def test_22_incisal_boundary_survives_roof_slope_and_facial_tilt(posed: bool) -> None:
    rotation = _random_so3(13206) if posed else np.eye(3)
    shift = np.array([0.0, -600.0, 800.0]) if posed else np.zeros(3)
    for rise, tilt in ((1e-10, 0.0), (1e-4, 0.0), (0.01, 0.0), (0.0, 1e-6), (0.0, -1e-6)):
        angle = math.radians(tilt)
        site = _default_site_spec(
            platform_lps=tuple((shift - 1.6 * rotation[:, 1]).tolist()),
            implant_axis_lps=tuple(rotation[:, 2].tolist()),
            facial_normal_lps=tuple((rotation @ [0.0, math.cos(angle), math.sin(angle)]).tolist()),
            pivot_offset_coronal_mm=0.5,
            screw_channel_radius_mm=0.6,
        )
        profile = [(-4.0, 0.0), (4.0, 0.0), (4.0, 3.844), (0.3, 5.0), (-3.5, 5.0 + rise), (-4.0, 2.0)]
        vertices, faces = _make_extruded_sagittal_mesh(profile, half_x=4.0)
        qc = evaluate_asc_emergence_qc(
            site, vertices @ rotation.T + shift, faces,
            thresholds=_default_thresholds(min_facial_margin_from_incisal_mm=2.0),
        )
        assert qc.facial_incisal_margin_mm == pytest.approx(1.30, abs=1e-11, rel=0)
        assert qc.status == "FAIL" and qc.failure_reasons == ("FACIAL_ESTHETIC_EXIT_VIOLATION",)


def test_23_review_graph_storage_descriptor_and_keys_are_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    from ivn import review

    vertices, faces = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0)
    qc = evaluate_asc_emergence_qc(_default_site_spec(), vertices, faces, thresholds=_default_thresholds())

    def reject(graph: ReviewGraph) -> None:
        before = [(id(k), id(v)) for k, v in vars(graph).items()]
        with pytest.raises(AscEmergenceStepError) as exc:
            asc_emergence_diagnostics([qc], review_graph=graph)
        assert "PatientName" not in str(exc.value)
        assert [(id(k), id(v)) for k, v in vars(graph).items()] == before

    legacy = object.__new__(ReviewGraph)
    vars(legacy).update(a={}, log=[])
    reject(legacy)
    for key, value in (
        ("_log_entries", []), ("_log_entries", ReviewGraph().log), ("_events", _EvilList()), ("log", []),
    ):
        graph = ReviewGraph()
        vars(graph)[key] = value
        reject(graph)
    for key in vars(ReviewGraph()):
        graph = ReviewGraph()
        vars(graph)[_EvilStr(key)] = vars(graph).pop(key)
        reject(graph)
    graph = ReviewGraph()
    backing = vars(graph.log)
    backing[_EvilStr("_owner")] = backing.pop("_owner")
    reject(graph)

    graph = ReviewGraph()
    graph.add(Artifact(id="crown", kind="virtual_crown"))
    snapshot = _snapshot_review_graph(graph)
    events = copy.deepcopy(graph._events)
    assert asc_emergence_diagnostics([qc], review_graph=graph)["overall_status"] == "PASS"
    with monkeypatch.context() as patch:
        patch.delattr(ReviewGraph, "log")
        reject(graph)
    for replacement in ([], property(lambda self: pytest.fail("untrusted log descriptor invoked"))):
        with monkeypatch.context() as patch:
            patch.setattr(ReviewGraph, "log", replacement)
            reject(graph)
    with monkeypatch.context() as patch:
        patch.setattr(review, "ReviewGraph", object)
        reject(graph)
    assert _snapshot_review_graph(graph) == snapshot and graph._events == events


# AUDIT_V2132R3: oblique lips, the incisal roof and raw V2-138 storage.
@pytest.fixture(params=[0, 1000, 5000], ids=["identity", "rigid-1000mm", "rigid-5000mm"])
def asc_pose(request: pytest.FixtureRequest) -> Tuple[np.ndarray, np.ndarray]:
    from ivn.frames import assert_rigid

    transform = np.eye(4)
    if request.param:
        transform[:3, :3] = _random_so3(13207 + request.param)
        transform[:3, 3] = request.param * np.array([0.6, 0.0, -0.8])
    assert_rigid(transform)
    return transform[:3, :3], transform[:3, 3]


@pytest.mark.parametrize("beta,alpha,shoulder", [
    (44, 24, 0.95), (46, 24, 0.95), (46, 25, 0.98),
    pytest.param(46, 24, 1.0 / math.cos(math.radians(24)), id="tangent"),
])
def test_24_oblique_bore_pierces_far_lip_above_center_exit(asc_pose, beta, alpha, shoulder) -> None:
    rotation, shift = asc_pose
    knee = 6.0 - (4.0 - shoulder) * math.tan(math.radians(beta))
    profile = [(-5.0, 0.0), (4.0, 0.0), (4.0, knee), (shoulder, 6.0), (-5.0, 6.0)]
    vertices, faces = _make_extruded_sagittal_mesh(profile, half_x=4.0)
    # Rotate the extrusion into XZ. The center ray hits (0, 0, 6).
    vertices = vertices @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    angle = math.radians(alpha)
    assert shoulder * math.cos(angle) <= 1.0 and shoulder * math.sin(angle) > 0.0
    site = _default_site_spec(
        platform_lps=tuple((shift - 5.0 * math.tan(angle) * rotation[:, 0]).tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()),
        facial_normal_lps=tuple(rotation[:, 1].tolist()),
        asc_tilt_direction_lps=tuple(rotation[:, 0].tolist()),
        asc_angle_deg=float(alpha), pivot_offset_coronal_mm=1.0, is_esthetic_zone=False,
    )
    qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())
    assert qc.min_wall_thickness_mm == 0.0
    assert qc.status == "FAIL" and qc.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)
    assert asc_emergence_diagnostics([qc])["overall_status"] == "FAIL"


def test_25_barrel_vault_nonuniform_and_coarse_sampling(asc_pose) -> None:
    rotation, shift = asc_pose
    site = _default_site_spec(
        platform_lps=tuple(shift.tolist()), implant_axis_lps=tuple(rotation[:, 2].tolist()),
        facial_normal_lps=tuple(rotation[:, 1].tolist()), pivot_offset_coronal_mm=1.0,
        is_esthetic_zone=False,
    )
    for samples in ([3.5, 3.0, 1.0], [3.5, 2.3, 1.0], [3.5, 1.75]):
        ys = [*samples, 0.0, *(-y for y in reversed(samples))]
        profile = [(-3.5, 0.0), (3.5, 0.0)] + [(y, 9.0 - 0.08 * y * y) for y in ys]
        vertices, faces = _make_extruded_sagittal_mesh(profile)
        qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())
        assert qc.min_wall_thickness_mm == pytest.approx(2.50, abs=1e-11, rel=0)
        assert qc.status == "PASS"


@pytest.mark.parametrize("incisor", [True, False], ids=["incisor", "sloped-bevel"])
def test_26_incisal_crest_stops_before_facial_wall(asc_pose, incisor) -> None:
    rotation, shift = asc_pose
    if incisor:
        profile = [(-3., 0.), (2.2, 0.), (2.2, 3.), (1.5, 7.), (0., 9.), (-3., 3.)]
        platform_y, pivot, radius, expected = -0.6, 1.0, 0.5, 0.10
    else:
        profile = [(-3.5, 0.), (3.5, 0.), (3.5, 4.), (0., 5.), (-3.5, 5.34)]
        platform_y, pivot, radius, expected = -1.6, 0.5, 0.6, 1.00
    vertices, faces = _make_extruded_sagittal_mesh(profile)
    site = _default_site_spec(
        platform_lps=tuple((shift + platform_y * rotation[:, 1]).tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()), facial_normal_lps=tuple(rotation[:, 1].tolist()),
        pivot_offset_coronal_mm=pivot, screw_channel_radius_mm=radius, is_esthetic_zone=True,
    )
    qc = evaluate_asc_emergence_qc(
        site, vertices @ rotation.T + shift, faces,
        thresholds=_default_thresholds(min_facial_margin_from_incisal_mm=2.0, max_exit_facial_cos=0.1),
    )
    assert qc.facial_incisal_margin_mm == pytest.approx(expected, abs=1e-11, rel=0)
    assert qc.status == "FAIL"
    if incisor:
        # The sharp incisal ridge is also the exposed edge of the opening.
        assert qc.min_wall_thickness_mm == pytest.approx(0.10, abs=1e-11, rel=0)
        assert qc.failure_reasons == ("FACIAL_ESTHETIC_EXIT_VIOLATION", "RESTORATIVE_WALL_TOO_THIN")
    else:
        assert qc.failure_reasons == ("FACIAL_ESTHETIC_EXIT_VIOLATION",)
    assert asc_emergence_diagnostics([qc])["overall_status"] == "FAIL"


def test_26b_rounded_summit_stops_at_absolute_inclination(asc_pose) -> None:
    rotation, shift = asc_pose
    profile = [(-3.5, 0.0), (3.5, 0.0)]
    profile.extend((float(y), float(9.0 - 0.08 * y * y)) for y in np.linspace(3.5, -3.5, 15))
    vertices, faces = _make_extruded_sagittal_mesh(profile)
    site = _default_site_spec(
        platform_lps=tuple(shift.tolist()), implant_axis_lps=tuple(rotation[:, 2].tolist()),
        facial_normal_lps=tuple(rotation[:, 1].tolist()), pivot_offset_coronal_mm=1.0,
    )
    # All turns are gradual. Secants on either side of y=2.5 have slopes 0.36 and 0.44.
    assert 0.36 < math.tan(math.radians(20.0)) < 0.44
    qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())
    assert qc.facial_incisal_margin_mm == pytest.approx(2.5 - 1.0, abs=1e-11, rel=0)
    assert qc.min_wall_thickness_mm == pytest.approx(2.5, abs=1e-11, rel=0)
    assert qc.status == "PASS"


def test_26c_palatal_aperture_crosses_roof_but_not_opposite_lip(asc_pose) -> None:
    rotation, shift = asc_pose
    tilt = math.radians(12.0)
    axis = rotation @ [0.0, math.sin(tilt), math.cos(tilt)]
    site = _default_site_spec(
        platform_lps=tuple((shift + 0.3 * rotation[:, 1]).tolist()), implant_axis_lps=tuple(axis.tolist()),
        facial_normal_lps=tuple(rotation[:, 1].tolist()), screw_channel_radius_mm=0.9, asc_angle_deg=20.0,
    )
    # As in test_01, the bore reaches y=0.3215 on the table starting at y=0.2.
    for edge in (1.8, 0.3):
        vertices, faces = _make_anterior_incisor_crown_mesh(y_incisal_facial_mm=edge)
        qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())
        if edge == 1.8:
            assert qc.min_wall_thickness_mm > 0.8
            assert qc.failure_reasons == ("FACIAL_ESTHETIC_EXIT_VIOLATION",)
        else:
            assert qc.min_wall_thickness_mm == 0.0
            assert "RESTORATIVE_WALL_TOO_THIN" in qc.failure_reasons


@pytest.fixture
def asc_control_qc() -> AscEmergenceQC:
    vertices, faces = _make_closed_box_mesh(-3.5, 3.5, -3.5, 3.5, 0.0, 10.0)
    return evaluate_asc_emergence_qc(_default_site_spec(), vertices, faces, thresholds=_default_thresholds())


def _reject_graph(qc: AscEmergenceQC, graph: ReviewGraph) -> None:
    with pytest.raises(AscEmergenceStepError, match=r"^review_graph: [A-Z_]+$") as exc:
        asc_emergence_diagnostics([qc], review_graph=graph)
    assert exc.value.__cause__ is None and "PatientName" not in str(exc.value)


def test_27_review_graph_raw_layout_hooks(monkeypatch: pytest.MonkeyPatch, asc_control_qc) -> None:
    from ivn import review

    def untrusted(*args):
        pytest.fail("untrusted review descriptor invoked")

    graph = ReviewGraph()
    graph.add(Artifact(id="crown", kind="virtual_crown"))
    log_type = review._AuditLogList
    log_hooks = ("_owner", "__iter__", "__len__", "__delitem__", "__setitem__", "pop",
                 "clear", "remove", "sort", "reverse", "append", "extend", "insert")
    for cls, names in (
        (ReviewGraph, tuple(vars(graph)) + ("log", "add", "__deepcopy__")),
        (log_type, log_hooks),
        (Artifact, tuple(vars(graph.a["crown"]))),
    ):
        for name in names:
            for value in (property(untrusted), untrusted, None, 42):
                with monkeypatch.context() as patch:
                    patch.setattr(cls, name, value, raising=False)
                    _reject_graph(asc_control_qc, graph)
    for cls, names in ((ReviewGraph, ("add", "__deepcopy__")), (log_type, ("__delitem__",))):
        for name in names:
            with monkeypatch.context() as patch:
                patch.delattr(cls, name)
                _reject_graph(asc_control_qc, graph)

    class ExtraBase:
        pass

    bases = log_type.__bases__
    try:
        log_type.__bases__ = (ExtraBase,) + bases
        _reject_graph(asc_control_qc, graph)
    finally:
        log_type.__bases__ = bases
    assert asc_emergence_diagnostics([asc_control_qc], review_graph=graph)["overall_status"] == "PASS"


def test_28_review_graph_forged_storage_is_never_read(monkeypatch: pytest.MonkeyPatch, asc_control_qc) -> None:
    from ivn import review

    graph = ReviewGraph()
    raw = object.__new__(ReviewGraph)
    foreign = ReviewGraph()
    foreign._log_entries = graph.log  # Same length, different owner.
    called = []
    for cls, invalid, storage in (
        (ReviewGraph, raw, vars(graph)),
        (review._AuditLogList, foreign, {"_owner": foreign}),
    ):
        def forge(obj, name):
            called.append(name)
            return storage if name == "__dict__" else object.__getattribute__(obj, name)

        with monkeypatch.context() as patch:
            patch.setattr(cls, "__getattribute__", forge)
            _reject_graph(asc_control_qc, invalid)
            _reject_graph(asc_control_qc, graph)
        assert not called
    assert not vars(raw) and vars(graph.log) == {"_owner": graph}


def test_29_review_graph_nested_keys_and_raw_storage(asc_control_qc) -> None:
    class TupleKey(tuple):
        pass

    graph = ReviewGraph()
    graph.add(Artifact(id="crown", kind="virtual_crown"))
    for field in ("a", "_artifact_specs", "_version_bump_ns"):
        bad = copy.deepcopy(graph)
        mapping = vars(bad)[field]
        mapping[_EvilStr("crown")] = mapping.pop("crown", 1)
        _reject_graph(asc_control_qc, bad)
        assert type(next(iter(mapping))) is _EvilStr
    chain = (("crown", 1),)
    for key in (_EvilStr("crown"), (), TupleKey(chain), (TupleKey(chain[0]),),
                ((_EvilStr("crown"), 1),), (("crown", True),), (("crown", 0),)):
        bad = copy.deepcopy(graph)
        bad._chain_bindings[key] = {"locked": False}
        _reject_graph(asc_control_qc, bad)
    bad = copy.deepcopy(graph)
    bad._chain_bindings[chain] = {_EvilStr("locked"): False}
    _reject_graph(asc_control_qc, bad)
    for nonce in ("", " ", "PatientName=Test", "a" * 31 + "\u200b", _EvilStr("a" * 32)):
        bad = ReviewGraph()
        bad._graph_nonce = nonce
        _reject_graph(asc_control_qc, bad)
    bad = ReviewGraph()
    bad._retired_decision_seals.add(_EvilStr("seal"))
    _reject_graph(asc_control_qc, bad)
    bad = ReviewGraph()
    vars(bad.log)["extra"] = True
    _reject_graph(asc_control_qc, bad)
    for attr in ("_events", "_log_entries"):
        for attack in ("length", "key", "value", "record"):
            bad = copy.deepcopy(graph)
            records = vars(bad)[attr]
            if attack == "length":
                records.pop()
            elif attack == "key":
                records[0][_EvilStr("note")] = records[0].pop("note")
            elif attack == "value":
                records[0]["note"] = "PatientName=Test"
            else:
                records[0] = object()
            _reject_graph(asc_control_qc, bad)


def test_30_review_graph_valid_storage_unchanged(asc_control_qc) -> None:
    graph = ReviewGraph()
    graph.add(Artifact(id="crown", kind="virtual_crown"))
    graph.new_version("crown", by="system", state="draft_ai")
    graph.transition("crown", "under_review", by="reviewer", note="create")
    chain, _ = graph.decision_chain_key("crown", frozenset())
    graph._chain_bindings[chain] = {"locked": False}
    baseline = asc_emergence_diagnostics([asc_control_qc], review_graph=None)
    assert baseline["overall_status"] == "PASS"
    for valid in (ReviewGraph(), graph, copy.deepcopy(graph)):
        before = copy.deepcopy(vars(valid))
        identities = {k: id(v) for k, v in vars(valid).items()}
        assert asc_emergence_diagnostics([asc_control_qc], review_graph=valid) == baseline
        assert vars(valid) == before
        assert {k: id(v) for k, v in vars(valid).items()} == identities
        assert vars(valid.log) == {"_owner": valid}


# AUDIT_V2132R4 — continuous oblique wall and facial-side crest
@pytest.mark.parametrize("beta,alpha,shoulder", [
    (46, 25, 1.11), (46, 25, 1.15), (46, 25, 1.30),
    (35, 25, 1.15), (44, 24, 1.10), (60, 25, 1.15),
    pytest.param(46, 25, 2.20, id="intact"),
])
def test_31_oblique_far_lip_clearance(asc_pose, beta, alpha, shoulder) -> None:
    rotation, shift = asc_pose
    knee = 6.0 - (4.0 - shoulder) * math.tan(math.radians(beta))
    profile = [(-5., 0.), (4., 0.), (4., knee), (shoulder, 6.), (-5., 6.)]
    vertices, faces = _make_extruded_sagittal_mesh(profile, half_x=4.0)
    vertices = vertices @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    angle = math.radians(alpha)
    site = _default_site_spec(
        platform_lps=tuple((shift - 5.0 * math.tan(angle) * rotation[:, 0]).tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()), facial_normal_lps=tuple(rotation[:, 1].tolist()),
        asc_tilt_direction_lps=tuple(rotation[:, 0].tolist()),
        asc_angle_deg=float(alpha), pivot_offset_coronal_mm=1.0, is_esthetic_zone=False,
    )
    qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())
    # Project the midpoint of the shoulder onto the plane normal to the channel.
    expected = shoulder * math.cos(angle) - 1.0
    assert qc.min_wall_thickness_mm == pytest.approx(expected, abs=1e-11, rel=0)
    assert qc.status == ("FAIL" if expected < 0.8 else "PASS")
    assert qc.failure_reasons == (("RESTORATIVE_WALL_TOO_THIN",) if expected < 0.8 else ())


def test_32_oblique_wall_waist_between_center_exit_and_rim(asc_pose) -> None:
    rotation, shift = asc_pose
    angle = math.radians(25.0)
    # Both roof lips are thick. The inward fold is on the lateral wall alone.
    profile = [(-5., 0.), (4., 0.), (4., 3.), (1.15, 5.8), (2.2, 6.), (-5., 6.)]
    vertices, faces = _make_extruded_sagittal_mesh(profile, half_x=4.0)
    site = _default_site_spec(
        platform_lps=tuple((shift - 5.0 * math.tan(angle) * rotation[:, 1]).tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()), facial_normal_lps=tuple(rotation[:, 1].tolist()),
        asc_tilt_direction_lps=tuple(rotation[:, 1].tolist()),
        asc_angle_deg=25.0, pivot_offset_coronal_mm=1.0, is_esthetic_zone=False,
    )
    assert 0.0 < 1.15 * math.sin(angle) - 0.2 * math.cos(angle) < math.tan(angle)
    expected = 1.15 * math.cos(angle) + 0.2 * math.sin(angle) - 1.0
    qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())
    assert qc.min_wall_thickness_mm == pytest.approx(expected, abs=1e-11, rel=0)
    assert qc.status == "FAIL" and qc.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)


@pytest.mark.parametrize("roof,platform_y,max_cos,expected", [
    pytest.param([(3.5, 5.), (0., 5.), (-3.5, 6.)], 2.4, 0.1, 0.60, id="B1a"),
    pytest.param([(3.5, 5.2), (1.5, 5.2), (0., 4.8), (-2., 4.8), (-3.5, 6.)],
                 2.4, 0.1, 0.60, id="B1b-facial"),
    pytest.param([(3.5, 5.2), (1.5, 5.2), (0., 4.8), (-2., 4.8), (-3.5, 6.)],
                 -1.5, 0.1, 4.50, id="B1b-palatal"),
    pytest.param([(3.5, 5.), (-3.5, 5.8)], 2.4, 0.15, 0.60, id="B1c"),
    pytest.param([(3.5, 3.), (2.75, 5.2), (0.5, 5.2), (0., 4.8), (-2., 4.8), (-3.5, 7.)],
                 1.65, 0.1, 0.60, id="sloping-buccal-wall"),
])
def test_33_taller_palatal_cusp_does_not_mask_buccal_crest(asc_pose, roof, platform_y, max_cos, expected) -> None:
    rotation, shift = asc_pose
    vertices, faces = _make_extruded_sagittal_mesh([(-3.5, 0.), (3.5, 0.), *roof])
    site = _default_site_spec(
        platform_lps=tuple((shift + platform_y * rotation[:, 1]).tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()), facial_normal_lps=tuple(rotation[:, 1].tolist()),
        pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.5, is_esthetic_zone=True,
    )
    thresholds = _default_thresholds(
        min_ceramic_wall_thickness_mm=0.4, min_facial_margin_from_incisal_mm=2.0, max_exit_facial_cos=max_cos,
    )
    qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=thresholds)
    assert qc.exit_facial_cos < max_cos
    assert qc.facial_incisal_margin_mm == pytest.approx(expected, abs=1e-11, rel=0)
    assert qc.status == ("FAIL" if expected < 2.0 else "PASS")
    assert qc.failure_reasons == (("FACIAL_ESTHETIC_EXIT_VIOLATION",) if expected < 2.0 else ())


def test_34_palatal_exit_clearance_varies_smoothly_with_roof(asc_pose) -> None:
    rotation, shift = asc_pose
    site = _default_site_spec(
        platform_lps=tuple((shift + 0.456 * rotation[:, 1]).tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()), facial_normal_lps=tuple(rotation[:, 1].tolist()),
        pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.8, asc_angle_deg=15.0,
    )
    # AUDIT_V2132R5 P1-1: the flat roof quad is one facet; its internal
    # diagonal is never a boundary. The limiting edge is the palatal
    # shoulder (-3,3), exactly as on the subdivided roofs of test_35.
    angle = math.radians(15.0)
    expected = 3.456 * math.cos(angle) - 2.0 * math.sin(angle) - 0.8
    walls = []
    for degrees in (0.0, 0.01, 1.0, 5.0):
        dz = 3.8 * math.tan(math.radians(degrees))
        profile = [(-3., 0.), (3.5, 0.), (3.5, 3.), (3.5, 6. - dz), (-0.3, 6.), (-3., 3.)]
        vertices, faces = _make_extruded_sagittal_mesh(profile)
        qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())
        assert qc.status == "PASS" and qc.failure_reasons == (), degrees
        assert qc.min_wall_thickness_mm == pytest.approx(expected, abs=1e-11, rel=0), degrees
        walls.append(qc.min_wall_thickness_mm)
    assert abs(walls[1] - walls[0]) < 1e-11


def test_35_palatal_exit_over_curved_and_subdivided_roofs(asc_pose) -> None:
    rotation, shift = asc_pose
    site = _default_site_spec(
        platform_lps=tuple((shift + 0.456 * rotation[:, 1]).tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()), facial_normal_lps=tuple(rotation[:, 1].tolist()),
        pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.8, asc_angle_deg=15.0,
    )
    # The bore reaches the roof across several facets. The limiting edge
    # is the palatal shoulder at (y,z) = (-3,3), below the exit centre.
    angle = math.radians(15.0)
    expected = 3.456 * math.cos(angle) - 2.0 * math.sin(angle) - 0.8
    for samples in (3, 8, 30):
        for bend in (0.0, 0.009):
            roof = [(float(y), 6.0 - bend * (y + 0.3) ** 2) for y in np.linspace(3.5, -0.3, samples)]
            profile = [(-3., 0.), (3.5, 0.), (3.5, 3.), *roof, (-3., 3.)]
            vertices, faces = _make_extruded_sagittal_mesh(profile)
            qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())
            assert qc.status == "PASS" and qc.failure_reasons == ()
            assert qc.min_wall_thickness_mm == pytest.approx(expected, abs=1e-11, rel=0)


def test_36_tilted_roof_does_not_hide_perforated_or_thin_opposite_lip(asc_pose) -> None:
    rotation, shift = asc_pose
    tilt = math.radians(12.0)
    axis = rotation @ [0.0, math.sin(tilt), math.cos(tilt)]
    site = _default_site_spec(
        platform_lps=tuple((shift + 0.3 * rotation[:, 1]).tolist()), implant_axis_lps=tuple(axis.tolist()),
        facial_normal_lps=tuple(rotation[:, 1].tolist()), screw_channel_radius_mm=0.9, asc_angle_deg=20.0,
    )
    pivot_y = 0.3 + 1.5 * math.sin(tilt)
    pivot_z = 1.5 * math.cos(tilt)
    angle = math.radians(8.0)
    for edge in (0.30, 0.35):
        for degrees in (0.0, 0.01, 1.0, 5.0):
            vertices, faces = _make_anterior_incisor_crown_mesh(y_incisal_facial_mm=edge)
            height = 10.0 - (edge - 0.2) * math.tan(math.radians(degrees))
            vertices[[2, 7], 2] = height
            radius = (edge - pivot_y) * math.cos(angle) + (height - pivot_z) * math.sin(angle)
            qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())
            assert qc.min_wall_thickness_mm == pytest.approx(max(0.0, radius - 0.9), abs=1e-11, rel=0)
            assert qc.status == "FAIL" and "RESTORATIVE_WALL_TOO_THIN" in qc.failure_reasons


# AUDIT_V2132R5 — concave fossa walls, roof stitching and facial collars
def _posed_qc(asc_pose, profile, *, half_x=3.5, platform_y=0.0, alt_diagonals=False, thresholds=None, **site):
    rotation, shift = asc_pose
    vertices, faces = _make_extruded_sagittal_mesh(profile, half_x=half_x)
    if alt_diagonals:
        # Same polyhedron, the other diagonal of every extruded quad.
        n = len(profile)
        for k in range(n):
            kn = (k + 1) % n
            faces[2 * k] = [n + k, k, n + kn]
            faces[2 * k + 1] = [k, kn, n + kn]
    spec = _default_site_spec(
        platform_lps=tuple((shift + platform_y * rotation[:, 1]).tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()), facial_normal_lps=tuple(rotation[:, 1].tolist()),
        **site,
    )
    return evaluate_asc_emergence_qc(
        spec, vertices @ rotation.T + shift, faces, thresholds=thresholds or _default_thresholds(),
    )


@pytest.mark.parametrize("cusp_y", [1.5, 1.8], ids=["cusp-1.5", "raised-cusp-1.8"])
@pytest.mark.parametrize("subdivided", [False, True], ids=["planar-fossa", "subdivided-fossa"])
def test_37_concave_fossa_rising_cusp_wall_above_centre_exit(asc_pose, cusp_y, subdivided) -> None:
    # The bore exits the fossa floor at z=6. Its rim y=1 meets the 25°
    # slope at z=6.466, so at z=6.25 the ceramic spans y in [0.536, y_w]
    # around the bore: the true wall is y_w - 1, above the centre exit.
    slope = math.tan(math.radians(25.0))
    top = 6.0 + cusp_y * slope
    fossa = [(cusp_y, top), (1.02, 6.45), (0.0, 6.0)] if subdivided else [(cusp_y, top), (0.0, 6.0)]
    for y_w in (1.05, 1.20):
        profile = [(-4., 0.), (4., 0.), (4., 6.), (y_w, 6.25), *fossa, (-cusp_y, top), (-4., top)]
        qc = _posed_qc(asc_pose, profile, half_x=4.0, pivot_offset_coronal_mm=1.0, is_esthetic_zone=False)
        assert qc.exit_point_lps is not None and qc.channel_length_mm == pytest.approx(5.0, abs=1e-11)
        assert qc.min_wall_thickness_mm == pytest.approx(y_w - 1.0, abs=1e-11, rel=0), y_w
        assert qc.status == "FAIL" and qc.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)
    # Thick outer wall: the cusp tip edge of the fossa table limits.
    profile = [(-4., 0.), (4., 0.), (4., 6.), (2.2, 6.25), *fossa, (-cusp_y, top), (-4., top)]
    qc = _posed_qc(asc_pose, profile, half_x=4.0, pivot_offset_coronal_mm=1.0, is_esthetic_zone=False)
    assert qc.min_wall_thickness_mm == pytest.approx(cusp_y - 1.0, abs=1e-11, rel=0)
    assert qc.status == ("PASS" if cusp_y - 1.0 >= 0.8 else "FAIL")


def test_37b_subdivided_fossa_table_edge_above_tangent_plane(asc_pose) -> None:
    # (0,6) -> (1.02,6.354) -> (1.15,6.40): the facet beyond the rim lies
    # wholly above the tangent plane z=6. Its convex cusp edge at y=1.15
    # is still the boundary of the exit table.
    profile = [(-4., 0.), (4., 0.), (4., 6.), (1.15, 6.40), (1.02, 6.354), (0., 6.), (-1.5, 6.7), (-4., 6.7)]
    qc = _posed_qc(asc_pose, profile, half_x=4.0, pivot_offset_coronal_mm=1.0, is_esthetic_zone=False)
    assert qc.min_wall_thickness_mm == pytest.approx(0.15, abs=1e-11, rel=0)
    assert qc.status == "FAIL" and qc.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)


def test_38_palatal_exit_roof_stitch_is_continuous_in_exit_position(asc_pose) -> None:
    # The flank -> roof seam depends on the exit point, not on the top of
    # the bore disk. Exact limits: palatal shoulder (-3,3), or the facial
    # wall y=3.5 at the pivot plane s_in = 0.
    angle = math.radians(15.0)
    profile = [(-3., 0.), (3.5, 0.), (3.5, 3.), (3.5, 6.), (-0.3, 6.), (-3., 3.)]
    # The centre exit stays on the 48° palatal flank while the axis meets
    # z=6 palatal to the crease y=-0.3, i.e. for py < 5 tan 15° - 0.3.
    py_star = 5.0 * math.tan(angle) - 0.3
    assert py_star == pytest.approx(1.03975, abs=1e-5)
    for platform_y in (0.456, 0.65, 0.72, 0.80, 0.90, 1.00, 1.03):
        shoulder = (3.0 + platform_y) * math.cos(angle) - 2.0 * math.sin(angle)
        facial = (3.5 - platform_y) / math.cos(angle)
        expected = min(shoulder, facial) - 0.8
        for half_x in (3.5, 4.0):
            for alt in (False, True):
                qc = _posed_qc(
                    asc_pose, profile, half_x=half_x, platform_y=platform_y, alt_diagonals=alt,
                    pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.8, asc_angle_deg=15.0,
                )
                assert qc.min_wall_thickness_mm == pytest.approx(expected, abs=1e-11, rel=0), (platform_y, half_x, alt)
                assert qc.status == "PASS" and qc.failure_reasons == ()


def test_38b_gentle_roof_ridge_and_quad_diagonal_invariance(asc_pose) -> None:
    angle = math.radians(15.0)
    expected = 3.456 * math.cos(angle) - 2.0 * math.sin(angle) - 0.8
    kw = dict(platform_y=0.456, pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.8, asc_angle_deg=15.0)
    # A 9.5° occlusal ridge between two roof facets is anatomy, not a wall.
    ridge = [(-3., 0.), (3.5, 0.), (3.5, 3.), (3.5, 5.70), (0.05, 6.025), (-0.3, 6.), (-3., 3.)]
    flat = [(-3., 0.), (3.5, 0.), (3.5, 3.), (3.5, 6.), (-0.3, 6.), (-3., 3.)]
    subdivided = [(-3., 0.), (3.5, 0.), (3.5, 3.), (3.5, 6.), (1.6, 6.), (-0.3, 6.), (-3., 3.)]
    for profile in (ridge, flat, subdivided):
        for half_x in (3.5, 4.0):
            for alt in (False, True):
                qc = _posed_qc(asc_pose, profile, half_x=half_x, alt_diagonals=alt, **kw)
                assert qc.min_wall_thickness_mm == pytest.approx(expected, abs=1e-11, rel=0), (profile, half_x, alt)
                assert qc.status == "PASS" and qc.failure_reasons == ()


@pytest.mark.parametrize("profile", [
    pytest.param([(-3.5, 0.), (3.8, 0.), (3.8, 1.0), (3.5, 1.05), (3.5, 5.2), (1.5, 5.2), (-3.5, 6.)], id="cerv-ledge"),
    pytest.param([(-3.5, 0.), (3.5, 0.), (4.0, 1.2), (3.7, 1.25), (3.5, 5.2), (1.5, 5.2), (-3.5, 6.)], id="cerv-bulge"),
])
def test_39_facial_crest_walk_passes_cervical_collar(asc_pose, profile) -> None:
    kw = dict(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.5, is_esthetic_zone=True)
    for platform_y, max_cos, expected in ((2.4, 0.1, 0.60), (1.2, 0.2, 1.80), (0.0, 0.2, 3.00)):
        thresholds = _default_thresholds(
            min_ceramic_wall_thickness_mm=0.4, min_facial_margin_from_incisal_mm=2.0, max_exit_facial_cos=max_cos,
        )
        qc = _posed_qc(asc_pose, profile, platform_y=platform_y, thresholds=thresholds, **kw)
        assert qc.exit_facial_cos < max_cos
        # True crest (3.5, 5.2) atop the facial wall, never the collar.
        assert qc.facial_incisal_margin_mm == pytest.approx(expected, abs=1e-11, rel=0), platform_y
        assert qc.min_wall_thickness_mm >= 0.4
        assert qc.status == ("FAIL" if expected < 2.0 else "PASS")
        assert qc.failure_reasons == (("FACIAL_ESTHETIC_EXIT_VIOLATION",) if expected < 2.0 else ())


def test_39b_collar_rule_never_climbs_a_taller_opposite_cusp(asc_pose) -> None:
    # A flat buccal table directly below a steep (38.7°) palatal cusp has
    # the same profile pattern as a collar. The steep run tops out
    # palatal to the exit, so the crest stays at the buccal edge (3.5, 5.2).
    profile = [(-3.5, 0.), (3.5, 0.), (3.5, 5.2), (1.5, 5.2), (-3.5, 9.)]
    thresholds = _default_thresholds(
        min_ceramic_wall_thickness_mm=0.4, min_facial_margin_from_incisal_mm=2.0, max_exit_facial_cos=0.9,
    )
    for platform_y in (2.4, 0.0, -1.0):
        qc = _posed_qc(asc_pose, profile, platform_y=platform_y, thresholds=thresholds,
                       pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.5, is_esthetic_zone=True)
        assert qc.facial_incisal_margin_mm == pytest.approx(3.0 - platform_y, abs=1e-11, rel=0), platform_y


# AUDIT_V2132R6 — roof-exit ridges, sloped incisal seams and exit-independent facial crest
_RIDGE_KW = dict(half_x=4.0, pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.8, is_esthetic_zone=False)


@pytest.mark.parametrize("profile", [
    *(pytest.param([(-4., 0.), (4., 0.), (4., 6. - 3.8 * math.tan(math.radians(t))), (0.2, 6.), (-4., 6.)],
                   id=f"ridge-{t}deg") for t in (0.5, 2.0, 5.0, 9.5, 15.0)),
    pytest.param([(-4., 0.), (4., 0.), (4., 5.6675), (0.2, 6.), (-4., 5.6325)], id="gable-in-disk"),
    pytest.param([(-4., 0.), (4., 0.), (4., 5.755), (1.2, 6.), (-4., 5.545)], id="gable-past-rim"),
    pytest.param([(-4., 0.), (4., 0.), (4., 6. - 2.8 * math.tan(math.radians(5.))), (1.2, 6.), (-4., 6.)],
                 id="flat-ridge-past-rim"),
])
def test_40_roof_exit_crosses_gentle_occlusal_ridge(asc_pose, profile) -> None:
    # The bore exits a roof facet. A gentle ridge (inside the disk or past
    # the rim, level with or above the exit) is anatomy: the wall is the
    # 3.2 mm crown side, never the 0.0 / 0.4 mm ridge.
    qc = _posed_qc(asc_pose, profile, **_RIDGE_KW)
    assert qc.min_wall_thickness_mm == pytest.approx(3.2, abs=1e-11, rel=0)
    assert qc.status == "PASS" and qc.failure_reasons == ()


def test_40b_roof_ridge_never_hides_fossa_cusp_or_shoulder(asc_pose) -> None:
    # Planar 19.2° fossa wall to a cusp tip 0.15 mm past the rim, then an 8°
    # descent: the 27° fold is a cusp tip, not a ridge (P0-1 stays closed).
    kw = dict(half_x=4.0, pivot_offset_coronal_mm=1.0, is_esthetic_zone=False)
    for profile in (
        [(-4., 0.), (4., 0.), (4., 6.), (1.15, 6.40), (0., 6.), (-1.5, 6.7), (-4., 6.7)],
        [(-4., 0.), (4., 0.), (4., 6.), (1.15, 6.40), (0., 6.), (-1.15, 6.40), (-4., 6.)],
    ):
        qc = _posed_qc(asc_pose, profile, **kw)
        assert qc.min_wall_thickness_mm == pytest.approx(0.15, abs=1e-11, rel=0)
        assert qc.status == "FAIL" and qc.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)
    # The same cusp opening onto a level table is the crater rim of a thick crown.
    qc = _posed_qc(asc_pose, [(-4., 0.), (4., 0.), (4., 6.40), (1.15, 6.40), (0., 6.), (-1.5, 6.7), (-4., 6.7)], **kw)
    assert qc.min_wall_thickness_mm == pytest.approx(3.0, abs=1e-11, rel=0) and qc.status == "PASS"
    # A frustum plateau swallowed by the bore keeps its taper as the wall.
    rotation, shift = asc_pose
    site = _default_site_spec(
        platform_lps=tuple(shift.tolist()), implant_axis_lps=tuple(rotation[:, 2].tolist()),
        facial_normal_lps=tuple(rotation[:, 1].tolist()), pivot_offset_coronal_mm=1.0, is_esthetic_zone=False,
    )
    vertices, faces = _make_tapered_frustum_mesh(z_mid=9.20, r_top=0.5)
    qc = evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())
    assert qc.min_wall_thickness_mm == 0.0 and qc.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)


def _tilted_incisal_qc(asc_pose, half_x, z_tilt, platform_y):
    rotation, shift = asc_pose
    profile = [(-3., 0.), (3.5, 0.), (3.5, 3.), (3.5, 6.), (-0.3, 6.), (-3., 3.)]
    vertices, faces = _make_extruded_sagittal_mesh(profile, half_x=half_x)
    coronal = vertices[:, 2] > 1.0
    vertices[coronal, 2] += z_tilt * vertices[coronal, 0] / 4.0
    site = _default_site_spec(
        platform_lps=tuple((shift + platform_y * rotation[:, 1]).tolist()),
        implant_axis_lps=tuple(rotation[:, 2].tolist()), facial_normal_lps=tuple(rotation[:, 1].tolist()),
        pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.8, asc_angle_deg=15.0,
    )
    return evaluate_asc_emergence_qc(site, vertices @ rotation.T + shift, faces, thresholds=_default_thresholds())


@pytest.mark.parametrize("half_x", [3.5, 4.0])
def test_41_flank_to_roof_seam_is_judged_at_the_bore_not_proximal_corners(asc_pose, half_x) -> None:
    # Mesiodistal tilt z += t x / 4 of the incisal edge: at x = ±4 a corner dips
    # below the exit (5.56) but across the disk the edge stays near z = 6.
    # The limit is the tilted palatal shoulder: |a| / sqrt(1 + b^2) - R with
    # a = 3.456 cos15° - 2 sin15°, b = t sin15° / 4.
    angle = math.radians(15.0)
    a = 3.456 * math.cos(angle) - 2.0 * math.sin(angle)
    for z_tilt in (-0.8, -0.5, -0.3, 0.5):
        qc = _tilted_incisal_qc(asc_pose, half_x, z_tilt, 0.456)
        expected = a / math.sqrt(1.0 + (z_tilt * math.sin(angle) / 4.0) ** 2) - 0.8
        assert qc.min_wall_thickness_mm == pytest.approx(expected, abs=1e-11, rel=0), z_tilt
        assert qc.status == "PASS" and qc.failure_reasons == ()
    # Past py* = 1.039746 the exit is on the roof: roof -> flank stays fail-closed.
    for z_tilt in (-0.5, 0.0, 0.5):
        qc = _tilted_incisal_qc(asc_pose, half_x, z_tilt, 1.05)
        assert qc.min_wall_thickness_mm == 0.0 and qc.failure_reasons == ("RESTORATIVE_WALL_TOO_THIN",)


@pytest.mark.parametrize("profile", [
    pytest.param([(-3.5, 0.), (3.5, 0.), (4.0, 1.2), (3.85, 1.23), (3.7, 1.25), (3.5, 5.2), (-3.5, 5.2)],
                 id="2-segment-bulge"),
    pytest.param([(-3.5, 0.), (3.5, 0.), (4.0, 1.2), (3.92, 1.22), (3.82, 1.25), (3.70, 1.30), (3.58, 1.38),
                  (3.5, 5.2), (-3.5, 5.2)], id="5-point-arc"),
    pytest.param([(-3.5, 0.), (3.5, 0.), (4.0, 1.2), (3.85, 1.15), (3.7, 1.20), (3.5, 5.2), (-3.5, 5.2)],
                 id="2-segment-groove"),
    pytest.param([(-3.5, 0.), (3.8, 0.), (3.8, 3.0), (3.6, 3.05), (3.5, 5.2), (1.5, 5.2), (-3.5, 6.)],
                 id="mid-wall-ledge"),
])
def test_42_facial_crest_climbs_multisegment_cervical_features(asc_pose, profile) -> None:
    kw = dict(pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.5, is_esthetic_zone=True)
    for platform_y, max_cos, expected in ((2.4, 0.1, 0.60), (1.2, 0.2, 1.80), (0.0, 0.2, 3.00)):
        thresholds = _default_thresholds(
            min_ceramic_wall_thickness_mm=0.4, min_facial_margin_from_incisal_mm=2.0, max_exit_facial_cos=max_cos,
        )
        qc = _posed_qc(asc_pose, profile, platform_y=platform_y, thresholds=thresholds, **kw)
        assert qc.exit_facial_cos < max_cos
        # True crest (3.5, 5.2) atop the facial wall, never the bulge/groove/ledge.
        assert qc.facial_incisal_margin_mm == pytest.approx(expected, abs=1e-11, rel=0), platform_y
        assert qc.status == ("FAIL" if expected < 2.0 else "PASS")


def test_43_facial_crest_is_independent_of_the_exit_position(asc_pose) -> None:
    thresholds = _default_thresholds(
        min_ceramic_wall_thickness_mm=0.4, min_facial_margin_from_incisal_mm=2.0, max_exit_facial_cos=0.1,
    )
    kw = dict(thresholds=thresholds, pivot_offset_coronal_mm=1.0, is_esthetic_zone=True)
    # Two-cusp premolar: the crest is the buccal cusp (3.5, 5.2) for every
    # exit, never the taller palatal cusp (1.0, 6.0); margin 3.0 - py.
    premolar = [(-3.5, 0.), (3.5, 0.), (3.5, 5.2), (2.0, 4.9), (1.0, 6.0), (-3.5, 6.0)]
    for platform_y in (2.4, 1.05, 1.0, 0.95, 0.0, -1.0):
        qc = _posed_qc(asc_pose, premolar, platform_y=platform_y, screw_channel_radius_mm=0.5, **kw)
        assert qc.facial_incisal_margin_mm == pytest.approx(3.0 - platform_y, abs=1e-11, rel=0), platform_y
    assert qc.status == "PASS" and qc.failure_reasons == ()
    # Tapered facial wall over a cervical collar: crest (3.0, 5.2), monotone.
    tapered = [(-3.5, 0.), (3.8, 0.), (3.8, 1.0), (3.6, 1.05), (3.0, 5.2), (1.0, 5.2), (-3.5, 6.0)]
    for platform_y in (2.0, 2.5, 2.95, 3.05):
        qc = _posed_qc(asc_pose, tapered, platform_y=platform_y, screw_channel_radius_mm=0.3, **kw)
        expected = max(0.0, 3.0 - platform_y - 0.3)
        assert qc.facial_incisal_margin_mm == pytest.approx(expected, abs=1e-11, rel=0), platform_y
        assert qc.status == "FAIL"


# AUDIT_V2132R7 — compound cervical emergence (P1-1), occlusal fossa / 45° chord cliff (P1-2)
@pytest.mark.parametrize("profile, kwargs, cases", [
    pytest.param(
        [(-3.5, 0.), (4.0, 0.), (4.0, 1.14), (3.70, 1.16), (3.60, 1.21), (3.52, 1.21), (3.50, 5.20), (-3.5, 5.20)],
        dict(min_ceramic_wall_thickness_mm=0.4, min_facial_margin_from_incisal_mm=2.0, max_exit_facial_cos=0.1),
        ((1.4, 1.6), (1.2, 1.8), (2.4, 0.6), (0.0, 3.0)), id="ADV2a-cerv-S-curve-groove"),
    pytest.param(
        [(-3.5, 0.), (4.2, 0.), (4.2, 3.80), (1.10, 3.65), (0.20, 7.85), (-3.5, 7.85)],
        dict(min_ceramic_wall_thickness_mm=0.8, min_facial_margin_from_incisal_mm=2.0, max_exit_facial_cos=0.1),
        ((2.85, 0.85), (2.2, 1.5), (1.6, 2.1)), id="ADV3b-worn-buccal-tall-palatal"),
    pytest.param(
        [(-3.5, 0.), (3.5, 0.), (3.5, 5.20), (3.25, 5.15), (2.95, 5.75), (-3.5, 5.75)],
        dict(min_ceramic_wall_thickness_mm=0.4, min_facial_margin_from_incisal_mm=2.0, max_exit_facial_cos=0.1),
        ((0.4, 2.6), (2.1, 0.9)), id="ADV3c-buccal-subtle-groove-45deg"),
])
def test_44_compound_cervical_and_occlusal_fossa_crest(asc_pose, profile, kwargs, cases) -> None:
    thresholds = _default_thresholds(**kwargs)
    for platform_y, expected in cases:
        qc = _posed_qc(asc_pose, profile, platform_y=platform_y, thresholds=thresholds,
                       pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.5, is_esthetic_zone=True)
        assert qc.facial_incisal_margin_mm == pytest.approx(expected, abs=1e-11, rel=0), platform_y


# AUDIT_V2132R8 — multi-ripple S-curve (P1-1), occlusal-fossa teleport + SE(3) cliffs (P1-2)
_R8_DEFAULT = dict(min_ceramic_wall_thickness_mm=0.8, min_facial_margin_from_incisal_mm=2.0, max_exit_facial_cos=0.1)
_R8_CLIFFS = [
    pytest.param([(-4, 0.), (4, 0.), (4, 1.2), (2, 1.2), (1.8, 5.6), (-4, 5.6)], -0.5, 3.5, id="ADV4a-quarter-crown-w"),
    pytest.param([(-3.5, 0.), (3.5, 0.), (3.5, 5.0), (3.2, 4.95), (3.195, 5.6), (-3.5, 5.6)], 0.9, 3.5, id="ADV4b-half-height"),
    pytest.param([(-3.5, 0.), (3.8, 0.), (3.8, 2.6), (3.5, 2.6), (2.4, 5.2), (-3.5, 5.2)], 0.9, 3.5, id="ADV4c-midheight"),
    pytest.param([(-3.5, 0.), (3.5, 0.), (3.5, 5.0), (3.25, 4.95), (3.0, 5.0 + 0.5 * math.tan(math.radians(63.0))),
                  (-3.5, 6.0)], 0.8, 3.5, id="ADV4d-chord-63deg"),
]


def _r8_margin(pose, profile, platform_y, half_x):
    return _posed_qc(pose, profile, platform_y=platform_y, half_x=half_x, thresholds=_default_thresholds(**_R8_DEFAULT),
                     pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.5,
                     is_esthetic_zone=True).facial_incisal_margin_mm


def test_45_three_ripple_cervical_s_curve_climbs_to_primary_wall(asc_pose) -> None:
    profile = [(-3.5, 0.), (4.0, 0.), (4.0, 1.00), (3.85, 1.02), (3.75, 1.10), (3.65, 1.12), (3.55, 1.25),
               (3.48, 1.25), (3.45, 5.50), (-3.5, 5.50)]
    for platform_y, expected in ((1.35, 1.6), (1.15, 1.8)):
        assert _r8_margin(asc_pose, profile, platform_y, 3.5) == pytest.approx(expected, abs=1e-11, rel=0)


def test_46_wide_occlusal_fossa_never_teleports_to_palatal_cusp(asc_pose) -> None:
    molar = [(-5.4, 0.), (5.4, 0.), (5.4, 2.65), (2.75, 2.55), (-2.0, 8.05), (-5.4, 8.05)]
    for platform_y, expected in ((4.08, 0.82), (3.6, 1.3), (0.5, 4.4), (-1.5, 6.4)):
        assert _r8_margin(asc_pose, molar, platform_y, 4.5) == pytest.approx(expected, abs=1e-11, rel=0), platform_y


@pytest.mark.parametrize("profile, platform_y, half_x", _R8_CLIFFS)
def test_47_step_gate_boundaries_have_no_se3_cliff(asc_pose, profile, platform_y, half_x) -> None:
    reference = _r8_margin((np.eye(3), np.zeros(3)), profile, platform_y, half_x)
    assert _r8_margin(asc_pose, profile, platform_y, half_x) == pytest.approx(reference, abs=1e-11, rel=0)


# AUDIT_V2132R9 — cervical emergence + occlusal fossa (P1-1), lo/hi ramp-edge and chain cliffs (P1-2)
_T15 = math.tan(math.radians(15.0))
_T63 = math.tan(math.radians(63.0))
_R10_FOSSA_TAIL = [(5.25, 4.15), (2.30, 4.10), (-2.00, 8.60), (-5.70, 8.60)]


@pytest.mark.parametrize("profile", [
    pytest.param([(-5.70, 0.), (6.30, 0.), (6.30, 0.80), (5.95, 0.82), *_R10_FOSSA_TAIL], id="1-ripple"),
    pytest.param([(-5.70, 0.), (6.30, 0.), (6.30, 0.65), (6.12, 0.66), (6.02, 0.80), (5.88, 0.82), *_R10_FOSSA_TAIL],
                 id="2-ripple"),
])
def test_48_cervical_emergence_never_drops_buccal_wall_for_palatal_cusp(asc_pose, profile) -> None:
    # True buccal crest (5.25, 4.15): margin 1.10 FAIL, never the CEJ (2.16 PASS).
    qc = _posed_qc(asc_pose, profile, platform_y=3.65, half_x=4.5, thresholds=_default_thresholds(**_R8_DEFAULT),
                   pivot_offset_coronal_mm=1.0, screw_channel_radius_mm=0.5, is_esthetic_zone=True)
    assert qc.facial_incisal_margin_mm == pytest.approx(1.1, abs=1e-11, rel=0)
    assert qc.status == "FAIL" and qc.failure_reasons == ("FACIAL_ESTHETIC_EXIT_VIOLATION",)


_R10_EDGE_CLIFFS = [
    pytest.param(lambda e: [(-4, 0.), (4, 0.), (4, 1.), (2.5, 1.), (2. - e, 5.), (0.5 - e, 5. + 1.5 * _T15),
                            (-4, 5. + 1.5 * _T15)], -0.80, 3.5, 0.8, id="ADV2a-lo-setback-vault"),
    pytest.param(lambda e: [(-4, 0.), (4, 0.), (4, 1.), (2.5 - e, 1.), (2.4 - e, 4.), (0.8, 4. + 1.6 * _T15),
                            (-4, 4. + 1.6 * _T15)], -0.50, 3.5, 0.8, id="ADV2b-lo-run-rise-vault"),
    pytest.param(lambda e: [(-4, 0.), (4, 0.), (4, 3.2), (3.75, 3.15), (3.5 + e, 3.2 + 0.5 * _T63),
                            (2., 3.2 + 0.5 * _T63 + 1.5 * _T15), (-4, 3.2 + 0.5 * _T63 + 1.5 * _T15)],
                 0.80, 3.5, 0.7, id="ADV2c-lo-chord-63-vault"),
    pytest.param(lambda e: [(-3.5, 0.), (4, 0.), (4, 1.2), (3.45, 1.2), (3.4, 2. + e), (3.3, 2. + e), (3.2, 4.),
                            (-3.5, 4.)], 1.10, 3.5, 1.6, id="ADV3a-chain-midheight"),
    pytest.param(lambda e: [(-8, 0.), (8, 0.), (8, 1.), (7.8, 1.), (7.1, 4.1), (6.9, 4.1), (6.8, 6.), (3.3 - e, 6.),
                            (3.2 - e, 13.), (-8, 13.)], 5.30, 4.5, 1.0, id="ADV3b-hi-setback-030W"),
    pytest.param(lambda e: [(-5.7, 0.), (6.3, 0.), (6.3, 0.8), (5.95, 0.82), (5.25, 4.15), (2.25 + e, 4.1), (-2, 8.6),
                            (-5.7, 8.6)], 3.65, 4.5, 1.1, id="ADV3c-fossa-025W"),
]


@pytest.mark.parametrize("build, platform_y, half_x, expected", _R10_EDGE_CLIFFS)
def test_49_ramp_edges_and_chain_peaks_have_no_se3_cliff(asc_pose, build, platform_y, half_x, expected) -> None:
    # On each gate edge the crest is the continued walk from the peak; the
    # recursion blends it, so a 1e-9 mm edge shift moves the margin O(1e-8).
    assert _r8_margin(asc_pose, build(0.0), platform_y, half_x) == pytest.approx(expected, abs=1e-11, rel=0)
    for eps in (-1.0e-9, 1.0e-9):
        assert _r8_margin(asc_pose, build(eps), platform_y, half_x) == pytest.approx(expected, abs=1e-7, rel=0), eps
