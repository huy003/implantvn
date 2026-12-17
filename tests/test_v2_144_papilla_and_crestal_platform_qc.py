"""V2-144 (BSP-M4-08 / BSP-M7-11): Unit, analytical, SE(3)-1000mm, adversarial,
tamper/monkeypatch, PHI/F06 zero-echo, ReviewGraph immutability & real_lower/real_upper
smoke tests for ``ivn.papilla_platform_qc`` and ``papilla_platform_step``.
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
import dataclasses
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple
import unicodedata

import numpy as np
import pytest

import ivn.papilla_platform_qc as qc_mod
from ivn.papilla_platform_qc import (
    AdjacentToothRefSpec,
    CrestalPlatformThresholds,
    FAILURE_REASONS,
    FixtureCrestalMeasurement,
    ImplantToToothPapillaMeasurement,
    InterImplantSpacingMeasurement,
    PAPILLA_PLATFORM_FAILURE_REASONS,
    PapillaPlatformQC,
    PapillaPlatformQCError,
    PlatformFixtureSpec,
    evaluate_papilla_platform_qc,
)
import ivn.phi_f06_guard as guard_mod
from ivn.review import Artifact, ReviewGraph

_SLICER_ROOT = str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN")
if _SLICER_ROOT not in sys.path:
    sys.path.insert(0, _SLICER_ROOT)

from ImplantVNLib.logic.papilla_platform_step import (  # noqa: E402
    PapillaPlatformStepError,
    papilla_platform_diagnostics,
)


# =============================================================================
# Analytical Closed-Manifold Bone Mesh & SE(3) Helpers
# =============================================================================


def _closed_box_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Outward-oriented watertight rectangular bone block [x0,x1] x [y0,y1] x [z0,z1]."""
    verts = np.array(
        [
            [x0, y0, z0],  # 0
            [x1, y0, z0],  # 1
            [x1, y1, z0],  # 2
            [x0, y1, z0],  # 3
            [x0, y0, z1],  # 4
            [x1, y0, z1],  # 5
            [x1, y1, z1],  # 6
            [x0, y1, z1],  # 7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # Bottom (z=z0, normal -z)
            [0, 2, 1],
            [0, 3, 2],
            # Top (z=z1, normal +z)
            [4, 5, 6],
            [4, 6, 7],
            # -y face (normal -y)
            [0, 1, 5],
            [0, 5, 4],
            # +y face (normal +y)
            [3, 7, 6],
            [3, 6, 2],
            # -x face (normal -x)
            [0, 4, 7],
            [0, 7, 3],
            # +x face (normal +x)
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _sloped_top_box_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_bot: float,
    z_top_fn: Any,
    *,
    nx: int = 2,
    ny: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented grid prism with arbitrary top surface z = z_top_fn(x, y)."""
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    verts_list: List[List[float]] = []
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            verts_list.append([float(xs[ix]), float(ys[iy]), float(z_top_fn(float(xs[ix]), float(ys[iy])))])
    n_top = (nx + 1) * (ny + 1)
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            verts_list.append([float(xs[ix]), float(ys[iy]), float(z_bot)])

    def _top(ix: int, iy: int) -> int:
        return iy * (nx + 1) + ix

    def _bot(ix: int, iy: int) -> int:
        return n_top + iy * (nx + 1) + ix

    faces_list: List[List[int]] = []
    # Top (+z) and bottom (-z)
    for iy in range(ny):
        for ix in range(nx):
            t00, t10, t11, t01 = _top(ix, iy), _top(ix + 1, iy), _top(ix + 1, iy + 1), _top(ix, iy + 1)
            faces_list.append([t00, t10, t11])
            faces_list.append([t00, t11, t01])
            b00, b10, b11, b01 = _bot(ix, iy), _bot(ix + 1, iy), _bot(ix + 1, iy + 1), _bot(ix, iy + 1)
            faces_list.append([b00, b11, b10])
            faces_list.append([b00, b01, b11])
    # -y boundary (iy = 0)
    for ix in range(nx):
        faces_list.append([_bot(ix, 0), _bot(ix + 1, 0), _top(ix + 1, 0)])
        faces_list.append([_bot(ix, 0), _top(ix + 1, 0), _top(ix, 0)])
    # +y boundary (iy = ny)
    for ix in range(nx):
        faces_list.append([_bot(ix + 1, ny), _bot(ix, ny), _top(ix, ny)])
        faces_list.append([_bot(ix + 1, ny), _top(ix, ny), _top(ix + 1, ny)])
    # -x boundary (ix = 0)
    for iy in range(ny):
        faces_list.append([_bot(0, iy + 1), _bot(0, iy), _top(0, iy)])
        faces_list.append([_bot(0, iy + 1), _top(0, iy), _top(0, iy + 1)])
    # +x boundary (ix = nx)
    for iy in range(ny):
        faces_list.append([_bot(nx, iy), _bot(nx, iy + 1), _top(nx, iy + 1)])
        faces_list.append([_bot(nx, iy), _top(nx, iy + 1), _top(nx, iy)])

    return np.asarray(verts_list, dtype=np.float64), np.asarray(faces_list, dtype=np.int64)


def _tapered_ridge_mesh(
    x_crest_lo: float,
    x_crest_hi: float,
    x_base_lo: float,
    x_base_hi: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trapezoidal alveolar ridge narrower at crest z=z1 and wider at base z=z0."""
    verts = np.array(
        [
            [x_base_lo, y0, z0],   # 0
            [x_base_hi, y0, z0],   # 1
            [x_base_hi, y1, z0],   # 2
            [x_base_lo, y1, z0],   # 3
            [x_crest_lo, y0, z1],  # 4
            [x_crest_hi, y0, z1],  # 5
            [x_crest_hi, y1, z1],  # 6
            [x_crest_lo, y1, z1],  # 7
        ],
        dtype=np.float64,
    )
    _, faces = _closed_box_mesh(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    return verts, faces


def _se3_transform(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    t_dir = rng.normal(size=3)
    t_dir = t_dir / np.linalg.norm(t_dir)
    return np.ascontiguousarray(q, dtype=np.float64), np.ascontiguousarray(t_dir * t_norm, dtype=np.float64)


def _apply_se3_pt(pt: Tuple[float, float, float], rot: np.ndarray, t: np.ndarray) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + t
    return (float(out[0]), float(out[1]), float(out[2]))


def _apply_se3_dir(vec: Tuple[float, float, float], rot: np.ndarray) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _default_thresholds(**overrides: float) -> CrestalPlatformThresholds:
    params: Dict[str, float] = {
        "min_subcrestal_sink_mm": 0.5,
        "max_subcrestal_sink_mm": 2.0,
        "min_tissue_level_supracrestal_collar_mm": 1.8,
        "min_platform_switch_offset_mm": 0.4,
        "min_implant_to_implant_crestal_mm": 3.0,
        "min_implant_to_tooth_crestal_mm": 1.5,
        "max_contact_to_bone_crest_papilla_mm": 5.0,
        "min_buccal_collar_wall_mm": 2.0,
    }
    params.update(overrides)
    return CrestalPlatformThresholds(**params)


def _snapshot_review_graph(rg: ReviewGraph) -> Tuple[Tuple[Tuple[str, str, int, str, Tuple[str, ...]], ...], Tuple[Tuple[Any, ...], ...]]:
    arts = tuple(
        sorted(
            (k, v.kind, v.version, v.state, tuple(v.depends_on))
            for k, v in object.__getattribute__(rg, "a").items()
        )
    )
    logs = tuple(tuple(entry.items()) if isinstance(entry, dict) else (entry,) for entry in object.__getattribute__(rg, "log"))
    return arts, logs


def _assert_zero_echo(msg: str, payload: str, secrets: Sequence[str]) -> None:
    low = msg.lower()
    if len(payload) >= 4:
        assert payload.lower() not in low, f"Leaked payload in error message: {msg!r}"
    for tok in secrets:
        assert tok.lower() not in low, f"Leaked secret token {tok!r} in error message: {msg!r}"


class _EvilStr(str):
    def __new__(cls, benign: str, malicious: str) -> "_EvilStr":
        obj = super().__new__(cls, benign)
        obj._mal = malicious
        return obj

    def __str__(self) -> str:
        return self._mal


class _EvilFloat(float):
    pass


class _EvilInt(int):
    pass


# =============================================================================
# 1. Analytical Bone-Level PASS + Tissue-Level PASS / Submerged FAIL
# =============================================================================


def test_01_analytical_bone_level_pass_with_tarnow_spacing_papilla_and_buccal_wall() -> None:
    v_bone, f_bone = _closed_box_mesh(-6.0, 6.0, -20.0, 20.0, -12.0, 0.0)
    # Two bone-level fixtures along arch Y, buccal is +X (+6.0 -> buccal wall = 6.0 - 2.0 = 4.0 mm).
    # Center-to-center = 7.5 mm -> edge-to-edge = 7.5 - 2.0 - 2.0 = 3.5 mm >= 3.0 mm.
    # Platform switch offset = 2.0 - 1.5 = 0.5 mm >= 0.4 mm.
    # Subcrestal sink = 0.0 - (-1.0) = +1.0 mm in [0.5, 2.0].
    fix_a = PlatformFixtureSpec(
        site_id="IMP-45",
        fixture_type="bone_level",
        platform_center_lps=(0.0, -3.75, -1.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        platform_radius_mm=2.0,
        abutment_connection_radius_mm=1.5,
    )
    fix_b = PlatformFixtureSpec(
        site_id="IMP-46",
        fixture_type="bone_level",
        platform_center_lps=(0.0, 3.75, -1.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        platform_radius_mm=2.0,
        abutment_connection_radius_mm=1.5,
    )
    # Adjacent tooth mesial to IMP-45 at y = -7.55 -> horizontal distance = 3.80 - 2.0 = 1.80 mm >= 1.50 mm.
    # Contact point at z = +4.5 mm above bone crest z = 0.0 -> papilla height = 4.5 mm <= 5.0 mm.
    tooth_44 = AdjacentToothRefSpec(
        tooth_id="T-44",
        cej_crest_point_lps=(0.0, -7.55, 0.0),
        root_surface_point_lps=(0.0, -7.55, -1.0),
        contact_point_lps=(0.0, -6.5, 4.5),
    )
    thr = _default_thresholds()
    qc = evaluate_papilla_platform_qc(
        [fix_a, fix_b],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        buccal_dir_lps=(1.0, 0.0, 0.0),
        adjacent_teeth=[tooth_44],
        pair_contacts_lps={("IMP-45", "IMP-46"): (0.0, 0.0, 4.0)},
        thresholds=thr,
        case_id="PAP-45-46",
    )

    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.mesh_topology_valid is True
    assert qc.has_crestal_bone_overlap is True
    assert qc.min_bone_level_sink_mm == pytest.approx(1.0, abs=1e-12)
    assert qc.max_bone_level_sink_mm == pytest.approx(1.0, abs=1e-12)
    assert qc.min_tissue_level_supracrestal_collar_mm is None
    assert qc.min_platform_switch_offset_mm == pytest.approx(0.5, abs=1e-12)
    assert qc.min_inter_implant_crestal_mm == pytest.approx(3.5, abs=1e-12)
    assert qc.min_implant_to_tooth_crestal_mm == pytest.approx(1.8, abs=1e-12)
    assert qc.max_contact_to_bone_crest_papilla_mm == pytest.approx(4.5, abs=1e-12)
    assert qc.min_buccal_collar_wall_mm == pytest.approx(4.0, abs=1e-12)
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.phi_free is True

    diag = papilla_platform_diagnostics(qc, case_tag="CHAIR-45-46")
    assert diag["status"] == "PASS"
    assert diag["overall_status"] == "PASS"
    assert diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    encoded = json.dumps(diag, allow_nan=False)
    assert '"status": "PASS"' in encoded


def test_02_sloped_and_v_scalloped_crest_exact_continuous_360_extrema_and_tapered_buccal_wall() -> None:
    # A) Sloped plane z = 1.0 + 0.3 * x - 0.4 * y over circle R = 2.0 centered at (0,0,0):
    # Analytical extrema: 1.0 +- 2.0 * hypot(0.3, -0.4) = 1.0 +- 1.0 -> [0.0, 2.0]!
    v_sloped, f_sloped = _sloped_top_box_mesh(-8.0, 8.0, -8.0, 8.0, -10.0, lambda x, y: 1.0 + 0.3 * x - 0.4 * y)
    fix = PlatformFixtureSpec(
        site_id="IMP-SLOPE",
        fixture_type="bone_level",
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        platform_radius_mm=2.0,
        abutment_connection_radius_mm=1.5,
    )
    thr = _default_thresholds(min_subcrestal_sink_mm=0.0, max_subcrestal_sink_mm=2.0)
    qc_s = evaluate_papilla_platform_qc(
        [fix], bone_vertices_lps=v_sloped, bone_faces=f_sloped, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_s.status == "PASS"
    assert qc_s.min_bone_level_sink_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_s.max_bone_level_sink_mm == pytest.approx(2.0, abs=1e-12)

    # B) V-scalloped crest z = 1.0 + 0.5 * |x| (higher at x=+-2 -> 2.0, valley at x=0 -> 1.0).
    v_sc, f_sc = _sloped_top_box_mesh(-8.0, 8.0, -8.0, 8.0, -10.0, lambda x, y: 1.0 + 0.5 * abs(x), nx=4, ny=2)
    qc_v = evaluate_papilla_platform_qc(
        [fix], bone_vertices_lps=v_sc, bone_faces=f_sc, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_v.status == "PASS"
    assert qc_v.min_bone_level_sink_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_v.max_bone_level_sink_mm == pytest.approx(2.0, abs=1e-12)

    # C) Tapered alveolar ridge: buccal wall at x=3.2 at crest z=0.0 tapering to x=5.2 at z=-10.0.
    # For a tissue-level fixture entering bone at z=0.0^- with R=2.0, exact buccal wall = 3.2 - 2.0 = 1.2 mm!
    v_tap, f_tap = _tapered_ridge_mesh(-5.0, 3.2, -5.0, 5.2, -8.0, 8.0, -10.0, 0.0)
    tl_fix = PlatformFixtureSpec(
        site_id="TL-TAPER",
        fixture_type="tissue_level",
        platform_center_lps=(0.0, 0.0, 2.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        platform_radius_mm=2.0,
        abutment_connection_radius_mm=2.0,
        polished_collar_height_mm=2.0,
    )
    qc_t = evaluate_papilla_platform_qc(
        [tl_fix], bone_vertices_lps=v_tap, bone_faces=f_tap, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_t.status == "FAIL"
    assert qc_t.failure_reasons == ("BUCCAL_COLLAR_WALL_TOO_THIN",)
    assert qc_t.min_buccal_collar_wall_mm == pytest.approx(1.2, abs=1e-12)


def test_03_tissue_level_supracrestal_pass_vs_submerged_and_short_collar_fail() -> None:
    v_bone, f_bone = _closed_box_mesh(-6.0, 6.0, -10.0, 10.0, -12.0, 0.0)
    thr = _default_thresholds()

    # Proper tissue-level placement: platform +2.2 mm supracrestal, 2.2 mm polished collar -> 2.2 >= 1.8 PASS!
    # Also verify bone-level platform_switch_offset is NOT required on tissue-level (r_plat == r_abut passes!).
    tl_ok = PlatformFixtureSpec(
        site_id="TL-36",
        fixture_type="tissue_level",
        platform_center_lps=(0.0, 0.0, 2.2),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        platform_radius_mm=2.4,
        abutment_connection_radius_mm=2.4,
        polished_collar_height_mm=2.2,
    )
    qc_ok = evaluate_papilla_platform_qc(
        [tl_ok], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_ok.status == "PASS"
    assert qc_ok.min_tissue_level_supracrestal_collar_mm == pytest.approx(2.2, abs=1e-12)
    assert qc_ok.min_bone_level_sink_mm is None
    assert qc_ok.min_platform_switch_offset_mm is None
    assert qc_ok.min_buccal_collar_wall_mm == pytest.approx(3.6, abs=1e-12)

    # Submerged tissue-level collar: platform only +0.8 mm above bone -> 0.8 < 1.8 FAIL!
    tl_sub = PlatformFixtureSpec(
        site_id="TL-36",
        fixture_type="tissue_level",
        platform_center_lps=(0.0, 0.0, 0.8),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        platform_radius_mm=2.4,
        abutment_connection_radius_mm=2.4,
        polished_collar_height_mm=2.2,
    )
    qc_sub = evaluate_papilla_platform_qc(
        [tl_sub], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_sub.status == "FAIL"
    assert qc_sub.failure_reasons == ("TISSUE_LEVEL_COLLAR_SUBMERGED",)
    assert qc_sub.min_tissue_level_supracrestal_collar_mm == pytest.approx(0.8, abs=1e-12)

    # Buried subcrestal tissue-level collar (platform at -0.5 mm) -> exposed collar = -0.5 < 1.8 FAIL!
    tl_buried = PlatformFixtureSpec(
        site_id="TL-36",
        fixture_type="tissue_level",
        platform_center_lps=(0.0, 0.0, -0.5),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        platform_radius_mm=2.4,
        abutment_connection_radius_mm=2.4,
        polished_collar_height_mm=2.2,
    )
    qc_bur = evaluate_papilla_platform_qc(
        [tl_buried], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_bur.status == "FAIL"
    assert qc_bur.failure_reasons == ("TISSUE_LEVEL_COLLAR_SUBMERGED",)
    assert qc_bur.min_tissue_level_supracrestal_collar_mm == pytest.approx(-0.5, abs=1e-12)

    # Short polished collar (1.0 mm) even when platform is +2.5 mm above bone -> min(1.0, 2.5) = 1.0 < 1.8 FAIL!
    tl_short = PlatformFixtureSpec(
        site_id="TL-36",
        fixture_type="tissue_level",
        platform_center_lps=(0.0, 0.0, 2.5),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        platform_radius_mm=2.4,
        abutment_connection_radius_mm=2.4,
        polished_collar_height_mm=1.0,
    )
    qc_short = evaluate_papilla_platform_qc(
        [tl_short], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_short.status == "FAIL"
    assert qc_short.failure_reasons == ("TISSUE_LEVEL_COLLAR_SUBMERGED",)
    assert qc_short.min_tissue_level_supracrestal_collar_mm == pytest.approx(1.0, abs=1e-12)


# =============================================================================
# 2. Individual Failure Mode Isolation Tests (Every Single Enum Code Verified!)
# =============================================================================


def test_04_bone_level_shallow_and_deep_sink_and_platform_switch_failures() -> None:
    v_bone, f_bone = _closed_box_mesh(-6.0, 6.0, -10.0, 10.0, -12.0, 0.0)
    thr = _default_thresholds()

    # Shallow sink: z = -0.2 -> sink = +0.2 < 0.5 -> PLATFORM_SINK_TOO_SHALLOW.
    f_shallow = PlatformFixtureSpec("BL-1", "bone_level", (0.0, 0.0, -0.2), (0.0, 0.0, 1.0), 2.0, 1.5)
    qc_sh = evaluate_papilla_platform_qc(
        [f_shallow], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_sh.status == "FAIL"
    assert qc_sh.failure_reasons == ("PLATFORM_SINK_TOO_SHALLOW",)
    assert qc_sh.min_bone_level_sink_mm == pytest.approx(0.2, abs=1e-12)

    # Deep sink: z = -2.6 -> sink = +2.6 > 2.0 -> PLATFORM_SINK_TOO_DEEP.
    f_deep = PlatformFixtureSpec("BL-2", "bone_level", (0.0, 0.0, -2.6), (0.0, 0.0, 1.0), 2.0, 1.5)
    qc_dp = evaluate_papilla_platform_qc(
        [f_deep], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_dp.status == "FAIL"
    assert qc_dp.failure_reasons == ("PLATFORM_SINK_TOO_DEEP",)
    assert qc_dp.max_bone_level_sink_mm == pytest.approx(2.6, abs=1e-12)

    # Insufficient platform-switching offset: r_plat=2.0, r_abut=1.8 -> 0.2 < 0.4.
    f_nops = PlatformFixtureSpec("BL-3", "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.8)
    qc_ps = evaluate_papilla_platform_qc(
        [f_nops], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_ps.status == "FAIL"
    assert qc_ps.failure_reasons == ("PLATFORM_SWITCH_OFFSET_INSUFFICIENT",)
    assert qc_ps.min_platform_switch_offset_mm == pytest.approx(0.2, abs=1e-12)


def test_05_inter_implant_crowding_tooth_spacing_papilla_height_and_buccal_wall_failures() -> None:
    v_bone, f_bone = _closed_box_mesh(-6.0, 6.0, -20.0, 20.0, -12.0, 0.0)
    thr = _default_thresholds()

    # A) Crowded inter-implant spacing (even with vertical stagger where 3D dist = hypot(6.4, 2.5)=6.87 -> 2.87,
    # or hypot(6.8, 3.0) = 7.43 -> 3D edge 3.43 > 3.0, while true horizontal edge = 6.8 - 4.0 = 2.8 < 3.0 FAIL!).
    f1 = PlatformFixtureSpec("IMP-1", "bone_level", (0.0, 0.0, -0.6), (0.0, 0.0, 1.0), 2.0, 1.5)
    f2 = PlatformFixtureSpec("IMP-2", "bone_level", (0.0, 6.8, -1.9), (0.0, 0.0, 1.0), 2.0, 1.5)
    qc_crowd = evaluate_papilla_platform_qc(
        [f1, f2], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_crowd.status == "FAIL"
    assert qc_crowd.failure_reasons == ("INTER_IMPLANT_CRESTAL_SPACING_VIOLATION", "PAPILLA_EVIDENCE_UNAVAILABLE")
    assert qc_crowd.min_inter_implant_crestal_mm == pytest.approx(2.8, abs=1e-12)

    # B) Crowded tooth-to-implant spacing (horizontal edge = 3.2 - 2.0 = 1.2 < 1.5 FAIL!).
    t_close = AdjacentToothRefSpec("T-1", (0.0, -3.2, 0.0), (0.0, -3.2, 0.0), contact_point_lps=None)
    qc_tooth = evaluate_papilla_platform_qc(
        [f1],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        buccal_dir_lps=(1.0, 0.0, 0.0),
        adjacent_teeth=[t_close],
        thresholds=thr,
    )
    assert qc_tooth.status == "FAIL"
    assert qc_tooth.failure_reasons == ("IMPLANT_TO_TOOTH_SPACING_VIOLATION", "PAPILLA_EVIDENCE_UNAVAILABLE")
    assert qc_tooth.min_implant_to_tooth_crestal_mm == pytest.approx(1.2, abs=1e-12)
    assert qc_tooth.max_contact_to_bone_crest_papilla_mm is None

    # C) Excessive contact-point-to-bone-crest papilla height (5.6 mm > 5.0 mm -> FAIL).
    t_tall = AdjacentToothRefSpec("T-2", (0.0, -4.0, 0.0), (0.0, -4.0, -1.0), contact_point_lps=(0.0, -3.0, 5.6))
    qc_pap = evaluate_papilla_platform_qc(
        [f1],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        buccal_dir_lps=(1.0, 0.0, 0.0),
        adjacent_teeth=[t_tall],
        thresholds=thr,
    )
    assert qc_pap.status == "FAIL"
    assert qc_pap.failure_reasons == ("PAPILLA_CONTACT_TO_CREST_EXCEEDED",)
    assert qc_pap.max_contact_to_bone_crest_papilla_mm == pytest.approx(5.6, abs=1e-12)

    # C2) Adjacent tooth periodontal bone loss (cej_crest at z=-1.5 below ridge z=0 -> 4.5 - (-1.5) = 6.0 > 5.0 FAIL!).
    t_loss = AdjacentToothRefSpec("T-3", (0.0, -4.0, -1.5), (0.0, -4.0, -1.5), contact_point_lps=(0.0, -3.0, 4.5))
    qc_loss = evaluate_papilla_platform_qc(
        [f1],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        buccal_dir_lps=(1.0, 0.0, 0.0),
        adjacent_teeth=[t_loss],
        thresholds=thr,
    )
    assert qc_loss.status == "FAIL"
    assert qc_loss.failure_reasons == ("PAPILLA_CONTACT_TO_CREST_EXCEEDED",)
    assert qc_loss.max_contact_to_bone_crest_papilla_mm == pytest.approx(6.0, abs=1e-12)

    # D) Thin buccal collar wall (x_max = 3.1, R = 2.0 -> 1.1 < 2.0 FAIL) and incomplete rim (x_max = 1.5).
    v_thin, f_thin = _closed_box_mesh(-6.0, 3.1, -10.0, 10.0, -12.0, 0.0)
    qc_thin = evaluate_papilla_platform_qc(
        [f1], bone_vertices_lps=v_thin, bone_faces=f_thin, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_thin.status == "FAIL"
    assert qc_thin.failure_reasons == ("BUCCAL_COLLAR_WALL_TOO_THIN",)
    assert qc_thin.min_buccal_collar_wall_mm == pytest.approx(1.1, abs=1e-12)

    v_deh, f_deh = _closed_box_mesh(-6.0, 1.5, -10.0, 10.0, -12.0, 0.0)
    qc_deh = evaluate_papilla_platform_qc(
        [f1], bone_vertices_lps=v_deh, bone_faces=f_deh, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_deh.status == "UNKNOWN"
    assert qc_deh.failure_reasons == ("NO_CRESTAL_BONE_OVERLAP",)
    assert qc_deh.min_buccal_collar_wall_mm is None


# =============================================================================
# 3. Mesh Topology Invalid & Non-Overlapping Bone Fail-Closed (UNKNOWN)
# =============================================================================


def test_06_invalid_bone_mesh_topology_and_non_overlapping_bone_unknown() -> None:
    v_box, f_box = _closed_box_mesh(-6.0, 6.0, -10.0, 10.0, -12.0, 0.0)
    fix = PlatformFixtureSpec("IMP-11", "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    thr = _default_thresholds()

    # 1) Open mesh (drop 1 triangle).
    qc_open = evaluate_papilla_platform_qc(
        [fix], bone_vertices_lps=v_box, bone_faces=f_box[:-1], buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_open.status == "FAIL"
    assert qc_open.passed is False
    assert qc_open.mesh_topology_valid is False
    assert qc_open.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert qc_open.min_bone_level_sink_mm is None
    diag_open = papilla_platform_diagnostics(qc_open)
    assert diag_open["status"] == "FAIL"
    assert diag_open["failure_reasons"] == ["MESH_TOPOLOGY_INVALID"]

    # 2) Inverted normals (negative signed volume).
    qc_inv = evaluate_papilla_platform_qc(
        [fix], bone_vertices_lps=v_box, bone_faces=f_box[:, [0, 2, 1]], buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_inv.status == "FAIL"
    assert qc_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 3) Unwelded STL-soup inverted box (duplicate vertices per face) MUST still be caught by Euclidean cKDTree weld!
    v_soup = v_box[f_box[:, [0, 2, 1]].reshape(-1)]
    f_soup = np.arange(len(v_soup), dtype=np.int64).reshape(-1, 3)
    qc_soup = evaluate_papilla_platform_qc(
        [fix], bone_vertices_lps=v_soup, bone_faces=f_soup, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_soup.status == "FAIL"
    assert qc_soup.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 4) Self-intersecting two-box overlap.
    v_b2, f_b2 = _closed_box_mesh(2.0, 10.0, -4.0, 4.0, -8.0, 2.0)
    v_si = np.vstack([v_box, v_b2])
    f_si = np.vstack([f_box, f_b2 + len(v_box)])
    qc_si = evaluate_papilla_platform_qc(
        [fix], bone_vertices_lps=v_si, bone_faces=f_si, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_si.status == "FAIL"
    assert qc_si.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # 5) Non-overlapping bone -> status="UNKNOWN", failure_reasons=("NO_CRESTAL_BONE_OVERLAP",).
    v_far, f_far = _closed_box_mesh(50.0, 70.0, 50.0, 70.0, -12.0, 0.0)
    qc_unk = evaluate_papilla_platform_qc(
        [fix], bone_vertices_lps=v_far, bone_faces=f_far, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_unk.status == "UNKNOWN"
    assert qc_unk.passed is False
    assert qc_unk.mesh_topology_valid is True
    assert qc_unk.has_crestal_bone_overlap is False
    assert qc_unk.failure_reasons == ("NO_CRESTAL_BONE_OVERLAP",)
    assert qc_unk.min_bone_level_sink_mm is None
    assert qc_unk.min_buccal_collar_wall_mm is None
    diag_unk = papilla_platform_diagnostics(qc_unk)
    assert diag_unk["status"] == "UNKNOWN"
    assert diag_unk["failure_reasons"] == ["NO_CRESTAL_BONE_OVERLAP"]

    # 6) Partial multi-fixture overlap (fixture 1 overlaps, fixture 2 misses bone) -> fail closed UNKNOWN!
    fix_far = PlatformFixtureSpec("IMP-12", "bone_level", (0.0, 40.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    qc_part = evaluate_papilla_platform_qc(
        [fix, fix_far], bone_vertices_lps=v_box, bone_faces=f_box, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr
    )
    assert qc_part.status == "UNKNOWN"
    assert qc_part.failure_reasons == ("NO_CRESTAL_BONE_OVERLAP",)


# =============================================================================
# 4. 16x SE(3) 1000 mm Invariance, Exact Boundary Stability & Permutation Invariance
# =============================================================================


def test_07_se3_1000mm_16x_invariance_and_permutation_invariance() -> None:
    # Sloped crest with mixed bone_level + tissue_level + 2 adjacent teeth + contact points!
    v_bone, f_bone = _sloped_top_box_mesh(
        -8.0, 8.0, -18.0, 18.0, -12.0, lambda x, y: 0.15 * x - 0.05 * y, nx=4, ny=6
    )
    fix_bl = PlatformFixtureSpec("IMP-B", "bone_level", (0.0, -4.0, -1.2), (0.0, 0.0, 1.0), 2.0, 1.4)
    fix_tl = PlatformFixtureSpec("IMP-A", "tissue_level", (0.0, 4.0, 2.3), (0.0, 0.0, 1.0), 2.1, 2.1, 2.5)
    tooth_m = AdjacentToothRefSpec("T-M", (0.0, -8.5, -0.3), (0.0, -8.5, -1.0), (0.0, -7.2, 4.0))
    tooth_d = AdjacentToothRefSpec("T-D", (0.0, 8.8, -0.5), (0.0, 8.8, -1.0), (0.0, 7.5, 3.8))
    b_dir = (1.0, 0.0, 0.0)
    thr = _default_thresholds(min_subcrestal_sink_mm=0.5, max_subcrestal_sink_mm=2.0)

    ref = evaluate_papilla_platform_qc(
        [fix_bl, fix_tl],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        buccal_dir_lps=b_dir,
        adjacent_teeth=[tooth_m, tooth_d],
        pair_contacts_lps={("IMP-B", "IMP-A"): (0.0, 0.0, 4.0)},
        thresholds=thr,
        case_id="SE3-REF",
    )
    assert ref.status == "PASS"

    # Permutation invariance (reverse fixtures & reverse teeth -> identical tuple order & bit-exact metrics!).
    perm = evaluate_papilla_platform_qc(
        [fix_tl, fix_bl],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        buccal_dir_lps=b_dir,
        adjacent_teeth=[tooth_d, tooth_m],
        pair_contacts_lps={("IMP-A", "IMP-B"): (0.0, 0.0, 4.0)},
        thresholds=thr,
        case_id="SE3-REF",
    )
    assert [f.site_id for f in perm.fixtures] == [f.site_id for f in ref.fixtures]
    assert [t.tooth_id for t in perm.adjacent_teeth] == [t.tooth_id for t in ref.adjacent_teeth]
    assert perm == ref

    # 16 random SE(3) transforms at ||t|| = 1000 mm: drift < 1e-11 mm on EVERY metric!
    for seed in range(16):
        rot, t = _se3_transform(14400 + seed, t_norm=1000.0)
        f_list_t = [
            PlatformFixtureSpec(
                site_id=sp.site_id,
                fixture_type=sp.fixture_type,
                platform_center_lps=_apply_se3_pt(sp.platform_center_lps, rot, t),
                axis_apical_to_coronal_lps=_apply_se3_dir(sp.axis_apical_to_coronal_lps, rot),
                platform_radius_mm=sp.platform_radius_mm,
                abutment_connection_radius_mm=sp.abutment_connection_radius_mm,
                polished_collar_height_mm=sp.polished_collar_height_mm,
            )
            for sp in (fix_bl, fix_tl)
        ]
        t_list_t = [
            AdjacentToothRefSpec(
                tooth_id=td.tooth_id,
                cej_crest_point_lps=_apply_se3_pt(td.cej_crest_point_lps, rot, t),
                root_surface_point_lps=_apply_se3_pt(td.root_surface_point_lps, rot, t),
                contact_point_lps=(
                    _apply_se3_pt(td.contact_point_lps, rot, t) if td.contact_point_lps is not None else None
                ),
            )
            for td in (tooth_m, tooth_d)
        ]
        got = evaluate_papilla_platform_qc(
            f_list_t,
            bone_vertices_lps=v_bone @ rot.T + t,
            bone_faces=f_bone,
            buccal_dir_lps=_apply_se3_dir(b_dir, rot),
            adjacent_teeth=t_list_t,
            pair_contacts_lps={("IMP-B", "IMP-A"): _apply_se3_pt((0.0, 0.0, 4.0), rot, t)},
            thresholds=thr,
            case_id="SE3-REF",
        )
        assert got.status == ref.status
        assert got.failure_reasons == ref.failure_reasons
        for attr in (
            "min_bone_level_sink_mm",
            "max_bone_level_sink_mm",
            "min_tissue_level_supracrestal_collar_mm",
            "min_platform_switch_offset_mm",
            "min_inter_implant_crestal_mm",
            "min_implant_to_tooth_crestal_mm",
            "max_contact_to_bone_crest_papilla_mm",
            "min_buccal_collar_wall_mm",
        ):
            v_ref = getattr(ref, attr)
            v_got = getattr(got, attr)
            assert v_ref is not None and v_got is not None
            assert abs(v_got - v_ref) < 1e-11, f"SE(3) seed={seed} attr={attr}: {v_got} vs {v_ref}"


def test_08_exact_boundary_threshold_stability_under_se3_1000mm() -> None:
    v_bone, f_bone = _closed_box_mesh(-4.0, 4.0, -15.0, 15.0, -12.0, 0.0)
    # Exact boundary hits: sink=1.0 (min=1.0, max=1.0), ps_offset=0.5, inter_implant=3.0, tooth=1.5, papilla=5.0, buccal=2.0.
    f_a = PlatformFixtureSpec("B-1", "bone_level", (0.0, -3.5, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    f_b = PlatformFixtureSpec("B-2", "bone_level", (0.0, 3.5, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    tooth = AdjacentToothRefSpec("T-B", (0.0, -7.0, 0.0), (0.0, -7.0, -1.0), (0.0, -6.0, 5.0))
    thr_exact = CrestalPlatformThresholds(
        min_subcrestal_sink_mm=1.0,
        max_subcrestal_sink_mm=1.0,
        min_tissue_level_supracrestal_collar_mm=2.0,
        min_platform_switch_offset_mm=0.5,
        min_implant_to_implant_crestal_mm=3.0,
        min_implant_to_tooth_crestal_mm=1.5,
        max_contact_to_bone_crest_papilla_mm=5.0,
        min_buccal_collar_wall_mm=2.0,
    )
    for seed in range(6):
        rot, t = _se3_transform(14490 + seed, t_norm=1000.0)
        qc = evaluate_papilla_platform_qc(
            [
                PlatformFixtureSpec("B-1", "bone_level", _apply_se3_pt(f_a.platform_center_lps, rot, t), _apply_se3_dir((0.0, 0.0, 1.0), rot), 2.0, 1.5),
                PlatformFixtureSpec("B-2", "bone_level", _apply_se3_pt(f_b.platform_center_lps, rot, t), _apply_se3_dir((0.0, 0.0, 1.0), rot), 2.0, 1.5),
            ],
            bone_vertices_lps=v_bone @ rot.T + t,
            bone_faces=f_bone,
            buccal_dir_lps=_apply_se3_dir((1.0, 0.0, 0.0), rot),
            adjacent_teeth=[
                AdjacentToothRefSpec(
                    "T-B",
                    _apply_se3_pt(tooth.cej_crest_point_lps, rot, t),
                    _apply_se3_pt(tooth.root_surface_point_lps, rot, t),
                    _apply_se3_pt(tooth.contact_point_lps, rot, t),  # type: ignore[arg-type]
                )
            ],
            pair_contacts_lps={("B-1", "B-2"): _apply_se3_pt((0.0, 0.0, 5.0), rot, t)},
            thresholds=thr_exact,
        )
        assert qc.status == "PASS"
        diag = papilla_platform_diagnostics(qc)
        assert diag["status"] == "PASS"

    # Genuinely sub-limit by 1e-5 mm MUST FAIL!
    thr_tighter = dataclasses.replace(thr_exact, min_buccal_collar_wall_mm=2.00001)
    qc_fail = evaluate_papilla_platform_qc(
        [f_a, f_b],
        bone_vertices_lps=v_bone,
        bone_faces=f_bone,
        buccal_dir_lps=(1.0, 0.0, 0.0),
        adjacent_teeth=[tooth],
        pair_contacts_lps={("B-1", "B-2"): (0.0, 0.0, 5.0)},
        thresholds=thr_tighter,
    )
    assert qc_fail.status == "FAIL"
    assert qc_fail.failure_reasons == ("BUCCAL_COLLAR_WALL_TOO_THIN",)


# =============================================================================
# 5. Scaled-Norm 1e200 Safety, Type/Domain Hardening, NFC/NFD Duplicate Rejection
# =============================================================================


def test_09_axis_1e200_and_1e_300_safety_and_collinear_buccal_rejection() -> None:
    v_bone, f_bone = _closed_box_mesh(-6.0, 6.0, -10.0, 10.0, -12.0, 0.0)
    thr = _default_thresholds()

    f_unit = PlatformFixtureSpec("AX-1", "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    f_huge = PlatformFixtureSpec("AX-1", "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 1e200), 2.0, 1.5)
    f_tiny = PlatformFixtureSpec("AX-1", "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 1e-300), 2.0, 1.5)

    q_u = evaluate_papilla_platform_qc([f_unit], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr)
    q_h = evaluate_papilla_platform_qc([f_huge], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1e200, 0.0, 0.0), thresholds=thr)
    q_t = evaluate_papilla_platform_qc([f_tiny], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1e-300, 0.0, 0.0), thresholds=thr)

    assert q_u.status == q_h.status == q_t.status == "PASS"
    assert q_h.min_bone_level_sink_mm == pytest.approx(q_u.min_bone_level_sink_mm, abs=1e-12)
    assert q_t.min_buccal_collar_wall_mm == pytest.approx(q_u.min_buccal_collar_wall_mm, abs=1e-12)
    assert papilla_platform_diagnostics(q_h)["status"] == "PASS"

    # Collinear buccal_dir_lps with fixture axis fails closed.
    with pytest.raises(PapillaPlatformQCError):
        evaluate_papilla_platform_qc([f_unit], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(0.0, 0.0, 1.0), thresholds=thr)


def test_10_adversarial_inputs_bool_userlist_deque_10_400_nan_nfc_duplicates_and_no_defaults() -> None:
    v_bone, f_bone = _closed_box_mesh(-6.0, 6.0, -10.0, 10.0, -12.0, 0.0)
    thr = _default_thresholds()

    # Zero hardcoded clinical defaults: omitting any threshold field MUST raise TypeError.
    with pytest.raises(TypeError):
        CrestalPlatformThresholds(min_subcrestal_sink_mm=0.5)  # type: ignore[call-arg]

    # Invalid threshold bounds & bad scalars.
    with pytest.raises(PapillaPlatformQCError):
        _default_thresholds(min_subcrestal_sink_mm=2.5, max_subcrestal_sink_mm=1.0)
    for bad_val in (True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), 10**400, _EvilFloat(1.0), _EvilInt(1)):
        with pytest.raises(PapillaPlatformQCError):
            _default_thresholds(min_buccal_collar_wall_mm=bad_val)  # type: ignore[arg-type]

    # Fixture validation: abutment > platform, invalid fixture_type, zero axis, bool in UserList/deque.
    with pytest.raises(PapillaPlatformQCError):
        PlatformFixtureSpec("BAD-1", "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 2.0, 2.2)
    with pytest.raises(PapillaPlatformQCError):
        PlatformFixtureSpec("BAD-2", "zygomatic", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    with pytest.raises(PapillaPlatformQCError):
        PlatformFixtureSpec("BAD-3", "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 0.0), 2.0, 1.5)
    with pytest.raises(PapillaPlatformQCError):
        PlatformFixtureSpec("BAD-4", "bone_level", UserList([0.0, True, -1.0]), (0.0, 0.0, 1.0), 2.0, 1.5)  # type: ignore[arg-type]
    with pytest.raises(PapillaPlatformQCError):
        PlatformFixtureSpec("BAD-5", "bone_level", deque([0.0, 0.0, np.bool_(False)]), (0.0, 0.0, 1.0), 2.0, 1.5)  # type: ignore[arg-type]

    # Empty fixtures rejected.
    with pytest.raises(PapillaPlatformQCError):
        evaluate_papilla_platform_qc([], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr)

    # NFC vs NFD duplicate site_id and tooth_id MUST be rejected!
    nfc_id = unicodedata.normalize("NFC", "Răng-46")
    nfd_id = unicodedata.normalize("NFD", "Răng-46")
    assert nfc_id != nfd_id
    f_nfc = PlatformFixtureSpec(nfc_id, "bone_level", (0.0, -4.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    f_nfd = PlatformFixtureSpec(nfd_id, "bone_level", (0.0, 4.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    with pytest.raises(PapillaPlatformQCError):
        evaluate_papilla_platform_qc([f_nfc, f_nfd], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr)

    t_nfc = AdjacentToothRefSpec(nfc_id, (0.0, -8.0, 0.0), (0.0, -8.0, -1.0))
    t_nfd = AdjacentToothRefSpec(nfd_id, (0.0, 8.0, 0.0), (0.0, 8.0, -1.0))
    with pytest.raises(PapillaPlatformQCError):
        evaluate_papilla_platform_qc(
            [f_nfc], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), adjacent_teeth=[t_nfc, t_nfd], thresholds=thr
        )

    # Bool / NaN / 10**400 inside bone vertices & faces rejected before np.asarray.
    bad_v_userlist = UserList([[0.0, 0.0, True], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(PapillaPlatformQCError):
        evaluate_papilla_platform_qc([f_nfc], bone_vertices_lps=bad_v_userlist, bone_faces=[[0, 1, 2]], buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr)
    bad_v_big = deque([[0.0, 0.0, 10**400], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(PapillaPlatformQCError):
        evaluate_papilla_platform_qc([f_nfc], bone_vertices_lps=bad_v_big, bone_faces=[[0, 1, 2]], buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr)
    v_nan = v_bone.copy()
    v_nan[0, 0] = float("nan")
    with pytest.raises(PapillaPlatformQCError):
        evaluate_papilla_platform_qc([f_nfc], bone_vertices_lps=v_nan, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr)
    with pytest.raises(PapillaPlatformQCError):
        evaluate_papilla_platform_qc([f_nfc], bone_vertices_lps=v_bone, bone_faces=np.array([[True, False, True]]), buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr)


# =============================================================================
# 6. Anti-Tamper, Forged PASS, EvilStr, @property Subclass & Monkeypatch Immunity
# =============================================================================


def _make_pass_and_fail_qc() -> Tuple[PapillaPlatformQC, PapillaPlatformQC]:
    v_bone, f_bone = _closed_box_mesh(-6.0, 6.0, -15.0, 15.0, -12.0, 0.0)
    f_ok = PlatformFixtureSpec("IMP-1", "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    f_bad = PlatformFixtureSpec("IMP-1", "bone_level", (0.0, 0.0, -0.1), (0.0, 0.0, 1.0), 2.0, 1.9)
    thr = _default_thresholds()
    q_pass = evaluate_papilla_platform_qc([f_ok], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr)
    q_fail = evaluate_papilla_platform_qc([f_bad], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr)
    return q_pass, q_fail


def test_11_forged_pass_dataclasses_replace_evilstr_property_and_full_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qc_pass, qc_fail = _make_pass_and_fail_qc()

    # 1) dataclasses.replace forged PASS on failing report MUST fail in __post_init__ / validate!
    with pytest.raises(PapillaPlatformQCError):
        dataclasses.replace(qc_fail, status="PASS", passed=True, failure_reasons=())

    # 2) object.__setattr__ forged PASS mutation rejected by BOTH validate() and papilla_platform_diagnostics().
    forged = deepcopy(qc_fail)
    object.__setattr__(forged, "status", "PASS")
    object.__setattr__(forged, "passed", True)
    object.__setattr__(forged, "failure_reasons", ())
    with pytest.raises(PapillaPlatformQCError):
        PapillaPlatformQC.validate(forged)
    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(forged)

    # 3) Forged platform_switch_offset_mm on per_fixture rejected.
    bad_ps = deepcopy(qc_fail)
    pf0 = deepcopy(bad_ps.per_fixture[0])
    object.__setattr__(pf0, "platform_switch_offset_mm", 1.5)
    object.__setattr__(bad_ps, "per_fixture", (pf0,))
    with pytest.raises(PapillaPlatformQCError):
        PapillaPlatformQC.validate(bad_ps)
    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(bad_ps)

    # 4) Extra attribute / shadowed validate in __dict__ rejected.
    extra = deepcopy(qc_pass)
    object.__setattr__(extra, "validate", lambda: None)
    with pytest.raises(PapillaPlatformQCError):
        PapillaPlatformQC.validate(extra)
    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(extra)

    # 5) EvilStr key in __dict__ rejected.
    evil_key_qc = deepcopy(qc_pass)
    raw_d = object.__getattribute__(evil_key_qc, "__dict__")
    st_val = raw_d.pop("status")
    raw_d[_EvilStr("status", "status")] = st_val
    with pytest.raises(PapillaPlatformQCError):
        PapillaPlatformQC.validate(evil_key_qc)
    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(evil_key_qc)

    # 6) Governance field tampering rejected.
    for gfield, gbad in (
        ("evidence_tier", "VERIFIED"),
        ("review_mode", "approved"),
        ("requires_doctor_confirmation", False),
        ("phi_free", False),
        ("frame", "RAS"),
        ("units", "cm"),
    ):
        g_qc = deepcopy(qc_pass)
        object.__setattr__(g_qc, gfield, gbad)
        with pytest.raises(PapillaPlatformQCError):
            PapillaPlatformQC.validate(g_qc)
        with pytest.raises(PapillaPlatformStepError):
            papilla_platform_diagnostics(g_qc)

    # 7) Subclass with @property shadowing status & passed rejected.
    class _ForgedSub(PapillaPlatformQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

        @property
        def passed(self) -> bool:  # type: ignore[override]
            return True

    sub = object.__new__(_ForgedSub)
    object.__getattribute__(sub, "__dict__").update(object.__getattribute__(qc_fail, "__dict__"))
    with pytest.raises(PapillaPlatformQCError):
        PapillaPlatformQC.validate(sub)
    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(sub)

    # 8) Full monkeypatch attack: patch validate() on QC & Thresholds, phi_f06_guard, AND json.dumps!
    monkeypatch.setattr(PapillaPlatformQC, "validate", lambda self: None)
    monkeypatch.setattr(CrestalPlatformThresholds, "validate", lambda self: None)
    monkeypatch.setattr(guard_mod, "validate_clean_identifier", lambda v, **kw: v)
    monkeypatch.setattr(guard_mod, "validate_clean_nested_payload", lambda obj, **kw: None)
    monkeypatch.setattr(json, "dumps", lambda *a, **kw: "{}")

    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(forged)

    bad_thr_qc = deepcopy(qc_pass)
    bad_thr = deepcopy(qc_pass.thresholds)
    object.__setattr__(bad_thr, "min_buccal_collar_wall_mm", float("nan"))
    object.__setattr__(bad_thr_qc, "thresholds", bad_thr)
    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(bad_thr_qc)

    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(qc_pass, case_tag="PatientName=SecretLeak")


# =============================================================================
# 7. PHI / DICOM / F06 Zero-Echo Blocking & Clean Vietnamese Allowlist
# =============================================================================


@pytest.mark.parametrize(
    ("bad_payload", "secret_tokens"),
    [
        ("PatientName=NguyenVanA", ("NguyenVanA",)),
        ("PatientID_998877", ("998877",)),
        ("OtherPatientNames=SYN", ("OtherPatientNames",)),
        ("PatientBirthDate=19900101", ("19900101",)),
        ("AccessionNumber-ACC551", ("ACC551",)),
        ("StudyID-SYN01", ("StudyID",)),
        ("ReferringPhysicianName=DrTran", ("DrTran",)),
        ("benh_nhan_le_thi_b", ("le_thi_b",)),
        ("ho_va_ten:PhamVanC", ("PhamVanC",)),
        ("so_dien_thoai_0912345678", ("0912345678",)),
        ("can_cuoc_079201001234", ("079201001234",)),
        ("patient@hospital.org", ("hospital.org",)),
        ("123-45-6789", ("6789",)),
        ("1,2,3,4,5,6,7,8,9", ("1,2,3,4,5,6,7,8,9",)),
        ("C" + ":" + "\\Clinic\\scan.stl", ("Clinic",)),
        ("/" + "Users" + "/alice/case.stl", ("alice",)),
        ("PAP_850HU", ("850HU",)),
        ("Hounsfield_900", ("Hounsfield",)),
        ("Misch_D2", ("Misch",)),
        ("SITEhu_850", ("SITEhu_850",)),
        ("SITEd2", ("SITEd2",)),
        ("mat_do_xuong_cao", ("mat_do_xuong",)),
        ("pa\u03c4ient_01", ("pa\u03c4ient",)),
        ("PAP\u202e46", ("PAP\u202e46",)),
        (_EvilStr("PAP-46", "PatientName=Secret"), ("Secret",)),
    ],
)
def test_12_phi_dicom_f06_blocked_with_zero_echo(bad_payload: Any, secret_tokens: Tuple[str, ...]) -> None:
    v_bone, f_bone = _closed_box_mesh(-6.0, 6.0, -10.0, 10.0, -12.0, 0.0)
    f_ok = PlatformFixtureSpec("IMP-46", "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    thr = _default_thresholds()

    # Reject in site_id
    with pytest.raises(PapillaPlatformQCError) as exc_s:
        PlatformFixtureSpec(bad_payload, "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    assert exc_s.value.__cause__ is None
    if type(bad_payload) is str:
        _assert_zero_echo(str(exc_s.value), bad_payload, secret_tokens)

    # Reject in case_id
    with pytest.raises(PapillaPlatformQCError) as exc_c:
        evaluate_papilla_platform_qc(
            [f_ok], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr, case_id=bad_payload
        )
    assert exc_c.value.__cause__ is None
    if type(bad_payload) is str:
        _assert_zero_echo(str(exc_c.value), bad_payload, secret_tokens)

    # Reject in case_tag on papilla_platform_diagnostics
    qc_ok = evaluate_papilla_platform_qc(
        [f_ok], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr, case_id="PAP-46"
    )
    with pytest.raises(PapillaPlatformStepError) as exc_d:
        papilla_platform_diagnostics(qc_ok, case_tag=bad_payload)
    assert exc_d.value.__cause__ is None
    if type(bad_payload) is str:
        _assert_zero_echo(str(exc_d.value), bad_payload, secret_tokens)


@pytest.mark.parametrize(
    "clean_label",
    [
        "PAP-11",
        "IMP-46",
        "QUAD_1",
        "ID_1",
        "CAD_2",
        "thu_nghiem_1",
        "huấn_luyện_mô_hình",
        "Hàm dưới: răng 46",
    ],
)
def test_13_clean_technical_and_vietnamese_allowlist_pass(clean_label: str) -> None:
    v_bone, f_bone = _closed_box_mesh(-6.0, 6.0, -10.0, 10.0, -12.0, 0.0)
    f_ok = PlatformFixtureSpec(clean_label, "bone_level", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 2.0, 1.5)
    thr = _default_thresholds()
    qc = evaluate_papilla_platform_qc(
        [f_ok], bone_vertices_lps=v_bone, bone_faces=f_bone, buccal_dir_lps=(1.0, 0.0, 0.0), thresholds=thr, case_id=clean_label
    )
    assert qc.status == "PASS"
    diag = papilla_platform_diagnostics(qc, case_tag=clean_label)
    assert diag["status"] == "PASS"
    assert diag["case_id"] == clean_label
    assert diag["case_tag"] == clean_label
    assert diag["phi_free"] is True


# =============================================================================
# 8. ReviewGraph 100% Immutability & Closed Enum Integrity
# =============================================================================


def test_14_review_graph_100_percent_immutable_and_closed_enum() -> None:
    assert FAILURE_REASONS == PAPILLA_PLATFORM_FAILURE_REASONS
    assert len(PAPILLA_PLATFORM_FAILURE_REASONS) == 12

    rg = ReviewGraph()
    rg.add(Artifact("cbct", "volume", version=1, state="draft_ai"))
    rg.transition("cbct", "under_review", by="dr_linh")
    rg.transition("cbct", "approved", by="dr_linh")
    rg.add(Artifact("implant_plan", "plan", version=1, state="draft_ai", depends_on=["cbct"]))
    snap_before = _snapshot_review_graph(rg)

    qc_pass, qc_fail = _make_pass_and_fail_qc()
    d_pass = papilla_platform_diagnostics(qc_pass, case_tag="RG-PASS", review_graph=rg)
    d_fail = papilla_platform_diagnostics(qc_fail, case_tag="RG-FAIL", review_graph=rg)
    assert d_pass["review_graph_mutated"] is False
    assert d_pass["review_graph_attached"] is True
    assert d_fail["review_graph_mutated"] is False
    assert _snapshot_review_graph(rg) == snap_before

    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(qc_pass, case_tag="PatientName=Blocked", review_graph=rg)
    assert _snapshot_review_graph(rg) == snap_before

    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(qc_pass, review_graph={"a": {}})


# =============================================================================
# 9. Real Anonymized BlueSky Cases (real_lower & real_upper) via get_real_bundle
# =============================================================================


def _build_closed_crest_solid_from_real_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    axis: np.ndarray,
    *,
    half_width_mm: float = 6.5,
    grid_n: int = 12,
    extrude_depth_mm: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample the real IOS crestal upper-envelope surface onto a watertight outward-oriented solid."""
    from scipy.spatial import cKDTree

    ax = axis / np.linalg.norm(axis)
    crest_idx = int(np.argmax(verts @ ax))
    center = verts[crest_idx]
    e1, e2, _u = qc_mod._ortho_basis_for_axis((float(ax[0]), float(ax[1]), float(ax[2])))
    basis = np.column_stack((e1, e2, ax))

    v_local = (verts - center) @ basis
    # Filter local ROI vertices & upward triangles within horizontal window.
    pad = half_width_mm + 2.0
    in_box = (np.abs(v_local[:, 0]) <= pad) & (np.abs(v_local[:, 1]) <= pad)
    f_mask = in_box[faces[:, 0]] & in_box[faces[:, 1]] & in_box[faces[:, 2]]
    f_sub = faces[f_mask]
    distinct = (f_sub[:, 0] != f_sub[:, 1]) & (f_sub[:, 1] != f_sub[:, 2]) & (f_sub[:, 0] != f_sub[:, 2])
    f_sub = f_sub[distinct]
    up_pack = qc_mod._prepare_upward_triangles_local(v_local, f_sub)

    # Fallback KDTree strictly on upward-facing triangle vertices (never underside/base points).
    if len(up_pack[0]) > 0:
        up_v = np.vstack([up_pack[0], up_pack[1], up_pack[2]])
        up_pts_xy = up_v[:, :2]
        up_pts_s = up_v[:, 2]
    else:
        up_pts_xy = v_local[in_box, :2]
        up_pts_s = v_local[in_box, 2]
    tree_xy = cKDTree(up_pts_xy)

    coords = np.linspace(-half_width_mm, half_width_mm, grid_n + 1)
    top_s = np.empty((grid_n + 1, grid_n + 1), dtype=np.float64)
    for iy in range(grid_n + 1):
        for ix in range(grid_n + 1):
            qx = float(coords[ix])
            qy = float(coords[iy])
            h = qc_mod._bone_crest_height_at_xy(
                up_pack[0], up_pack[1], up_pack[2], up_pack[3], up_pack[4], up_pack[5], up_pack[6], up_pack[7], qx, qy
            )
            if h is None:
                _d, nn = tree_xy.query([qx, qy], k=1)
                h = float(up_pts_s[int(nn)])
            top_s[iy, ix] = h

    s_bot = float(np.min(top_s)) - extrude_depth_mm

    # Build watertight closed prism in local (e1, e2, ax) coordinates, then map back to CBCT_LPS.
    v_loc_list: List[List[float]] = []
    for iy in range(grid_n + 1):
        for ix in range(grid_n + 1):
            v_loc_list.append([float(coords[ix]), float(coords[iy]), float(top_s[iy, ix])])
    n_top = (grid_n + 1) * (grid_n + 1)
    for iy in range(grid_n + 1):
        for ix in range(grid_n + 1):
            v_loc_list.append([float(coords[ix]), float(coords[iy]), s_bot])

    def _ti(ix: int, iy: int) -> int:
        return iy * (grid_n + 1) + ix

    def _bi(ix: int, iy: int) -> int:
        return n_top + iy * (grid_n + 1) + ix

    faces_list: List[List[int]] = []
    for iy in range(grid_n):
        for ix in range(grid_n):
            t00, t10, t11, t01 = _ti(ix, iy), _ti(ix + 1, iy), _ti(ix + 1, iy + 1), _ti(ix, iy + 1)
            faces_list.append([t00, t10, t11])
            faces_list.append([t00, t11, t01])
            b00, b10, b11, b01 = _bi(ix, iy), _bi(ix + 1, iy), _bi(ix + 1, iy + 1), _bi(ix, iy + 1)
            faces_list.append([b00, b11, b10])
            faces_list.append([b00, b01, b11])
    for ix in range(grid_n):
        faces_list.append([_bi(ix, 0), _bi(ix + 1, 0), _ti(ix + 1, 0)])
        faces_list.append([_bi(ix, 0), _ti(ix + 1, 0), _ti(ix, 0)])
        faces_list.append([_bi(ix + 1, grid_n), _bi(ix, grid_n), _ti(ix, grid_n)])
        faces_list.append([_bi(ix + 1, grid_n), _ti(ix, grid_n), _ti(ix + 1, grid_n)])
    for iy in range(grid_n):
        faces_list.append([_bi(0, iy + 1), _bi(0, iy), _ti(0, iy)])
        faces_list.append([_bi(0, iy + 1), _ti(0, iy), _ti(0, iy + 1)])
        faces_list.append([_bi(grid_n, iy), _bi(grid_n, iy + 1), _ti(grid_n, iy + 1)])
        faces_list.append([_bi(grid_n, iy), _ti(grid_n, iy + 1), _ti(grid_n, iy)])

    v_loc_arr = np.asarray(v_loc_list, dtype=np.float64)
    v_world = center + v_loc_arr @ basis.T
    f_solid = np.asarray(faces_list, dtype=np.int64)
    # Anchor at the minimum crest height inside the central platform footprint (r <= 2.2 mm) so seating
    # below anchor sits reliably inside the real ridge contour while retaining genuine 3D crestal slope.
    gx, gy = np.meshgrid(coords, coords)
    in_rim = (gx * gx + gy * gy) <= 2.2 * 2.2
    anchor_s = float(np.min(top_s[in_rim]))
    anchor_crest = center + anchor_s * ax
    return np.ascontiguousarray(v_world, dtype=np.float64), f_solid, anchor_crest


@pytest.mark.parametrize(
    ("case_key", "coronal_axis", "buccal_dir"),
    [
        ("real_lower", (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
        ("real_upper", (0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    ],
)
def test_15_real_lower_and_real_upper_smoke_se3_and_review_graph_immutable(
    case_key: str,
    coronal_axis: Tuple[float, float, float],
    buccal_dir: Tuple[float, float, float],
) -> None:
    if not os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"):
        repo_root = Path(__file__).resolve().parents[1]
        for cand in (
            repo_root / "outputs" / "demo_bundles",
            repo_root.parent.parent / "implantvn" / "outputs" / "demo_bundles",
        ):
            if (cand / case_key / "manifest.json").is_file():
                os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = str(cand)
                break

    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
    v_raw = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    f_raw = np.asarray(ios_mesh.faces, dtype=np.int64)
    ax = np.asarray(coronal_axis, dtype=np.float64)

    v_solid, f_solid, anchor = _build_closed_crest_solid_from_real_mesh(v_raw, f_raw, ax, half_width_mm=6.5)
    assert len(v_solid) >= 20 and len(f_solid) >= 20

    # Seat a bone-level fixture 1.5 mm apical to the central rim-floor anchor (inside real ridge contour).
    plat_center = anchor - 1.5 * ax
    fix_ok = PlatformFixtureSpec(
        site_id=f"REAL-{case_key}",
        fixture_type="bone_level",
        platform_center_lps=(float(plat_center[0]), float(plat_center[1]), float(plat_center[2])),
        axis_apical_to_coronal_lps=coronal_axis,
        platform_radius_mm=1.8,
        abutment_connection_radius_mm=1.3,
    )
    thr_pass = _default_thresholds(
        min_subcrestal_sink_mm=0.2,
        max_subcrestal_sink_mm=8.0,
        min_buccal_collar_wall_mm=0.5,
    )
    qc_ok = evaluate_papilla_platform_qc(
        [fix_ok],
        bone_vertices_lps=v_solid,
        bone_faces=f_solid,
        buccal_dir_lps=buccal_dir,
        thresholds=thr_pass,
        case_id=f"PAP-{case_key}",
    )
    assert qc_ok.mesh_topology_valid is True
    assert qc_ok.has_crestal_bone_overlap is True
    assert qc_ok.status == "PASS"
    assert qc_ok.min_bone_level_sink_mm is not None and qc_ok.max_bone_level_sink_mm is not None
    assert qc_ok.min_bone_level_sink_mm <= qc_ok.max_bone_level_sink_mm
    assert qc_ok.min_buccal_collar_wall_mm is not None and qc_ok.min_buccal_collar_wall_mm >= 0.5

    # Shallow-seating FAIL check on real anatomy: pull fixture 2.0 mm coronal above crest anchor!
    plat_high = anchor + 2.0 * ax
    fix_high = PlatformFixtureSpec(
        site_id=f"REAL-{case_key}",
        fixture_type="bone_level",
        platform_center_lps=(float(plat_high[0]), float(plat_high[1]), float(plat_high[2])),
        axis_apical_to_coronal_lps=coronal_axis,
        platform_radius_mm=1.8,
        abutment_connection_radius_mm=1.3,
    )
    qc_fail = evaluate_papilla_platform_qc(
        [fix_high],
        bone_vertices_lps=v_solid,
        bone_faces=f_solid,
        buccal_dir_lps=buccal_dir,
        thresholds=thr_pass,
        case_id=f"PAP-{case_key}",
    )
    assert qc_fail.status == "FAIL"
    assert "PLATFORM_SINK_TOO_SHALLOW" in qc_fail.failure_reasons

    # SE(3) 1000 mm invariance on real anatomy.
    rot, t = _se3_transform(14450 if case_key == "real_lower" else 14451, t_norm=1000.0)
    fix_se3 = PlatformFixtureSpec(
        site_id=fix_ok.site_id,
        fixture_type=fix_ok.fixture_type,
        platform_center_lps=_apply_se3_pt(fix_ok.platform_center_lps, rot, t),
        axis_apical_to_coronal_lps=_apply_se3_dir(coronal_axis, rot),
        platform_radius_mm=fix_ok.platform_radius_mm,
        abutment_connection_radius_mm=fix_ok.abutment_connection_radius_mm,
    )
    qc_se3 = evaluate_papilla_platform_qc(
        [fix_se3],
        bone_vertices_lps=v_solid @ rot.T + t,
        bone_faces=f_solid,
        buccal_dir_lps=_apply_se3_dir(buccal_dir, rot),
        thresholds=thr_pass,
        case_id=f"PAP-{case_key}",
    )
    assert qc_se3.status == "PASS"
    assert abs(qc_se3.min_bone_level_sink_mm - qc_ok.min_bone_level_sink_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.max_bone_level_sink_mm - qc_ok.max_bone_level_sink_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.min_buccal_collar_wall_mm - qc_ok.min_buccal_collar_wall_mm) < 1e-11  # type: ignore[operator]

    # Chairside diagnostics + ReviewGraph immutability.
    rg = ReviewGraph()
    rg.add(Artifact("real_cbct", "volume", version=1, state="draft_ai"))
    snap = _snapshot_review_graph(rg)
    diag = papilla_platform_diagnostics(qc_ok, case_tag=f"SMOKE-{case_key}", review_graph=rg)
    assert diag["status"] == "PASS"
    assert diag["phi_free"] is True
    assert diag["review_graph_mutated"] is False
    assert _snapshot_review_graph(rg) == snap
    json.dumps(diag, allow_nan=False)


# R2 independent audit reproductions, in CBCT_LPS mm.
def _audit_fixture() -> PlatformFixtureSpec:
    return PlatformFixtureSpec("IMP-1", "bone_level", (0, 0, -1), (0, 0, 1), 2., 1.5)


def _audit_box(*, fixtures=None, teeth=(), xmin=-6., bottom=-12., wall=2., **kwargs):
    v, f = _closed_box_mesh(xmin, 6., -15., 15., bottom, 0.)
    return evaluate_papilla_platform_qc(
        (_audit_fixture(),) if fixtures is None else fixtures,
        bone_vertices_lps=v, bone_faces=f, buccal_dir_lps=(1, 0, 0), adjacent_teeth=teeth,
        thresholds=_default_thresholds(min_buccal_collar_wall_mm=wall), **kwargs,
    )


def _audit_tooth(contact, z=0.):
    return AdjacentToothRefSpec("T-45", (0, 5, z), (0, 5, -1), contact)


def test_r2_graph_exact_storage_and_owner():
    qc = _audit_box()
    graph = ReviewGraph()
    assert not papilla_platform_diagnostics(qc)["review_graph_attached"]
    assert papilla_platform_diagnostics(qc, review_graph=graph)["review_graph_attached"]
    graph.add(Artifact("abc", "volume"))
    for valid in (graph, deepcopy(graph)):
        before = _snapshot_review_graph(valid)
        assert papilla_platform_diagnostics(qc, review_graph=valid)["review_graph_mutated"] is False
        assert _snapshot_review_graph(valid) == before
        assert valid.log._owner is valid

    class SubGraph(ReviewGraph):
        pass

    with pytest.raises(PapillaPlatformStepError):
        papilla_platform_diagnostics(qc, review_graph=SubGraph())
    for corrupt in (
        lambda g: vars(g).pop("_graph_nonce"),
        lambda g: vars(g).update(extra=True),
        lambda g: vars(g).update(_log_entries=[]),
        lambda g: vars(g).update(_events=()),
        lambda g: vars(g).update(_log_entries=graph.log),
        lambda g: vars(g.log).pop("_owner"),
    ):
        broken = deepcopy(graph)
        corrupt(broken)
        with pytest.raises(PapillaPlatformStepError):
            papilla_platform_diagnostics(qc, review_graph=broken)


def test_r2_graph_zero_descriptor_or_key_callbacks(monkeypatch):
    qc = _audit_box()
    graph = ReviewGraph()
    graph.add(Artifact("abc", "volume"))
    calls = []

    def trap(obj):
        calls.append("descriptor")
        return []

    for cls, name, replacement in (
        (ReviewGraph, "log", property(trap)), (ReviewGraph, "log", []),
        (ReviewGraph, "a", property(trap)), (ReviewGraph, "_log_entries", property(trap)),
        (type(graph.log), "_owner", property(trap)), (type(graph.log), "__len__", trap),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(cls, name, replacement, raising=False)
            with pytest.raises(PapillaPlatformStepError):
                papilla_platform_diagnostics(qc, review_graph=graph)
    with monkeypatch.context() as patch:
        patch.delattr(ReviewGraph, "log")
        with pytest.raises(PapillaPlatformStepError):
            papilla_platform_diagnostics(qc, review_graph=graph)

    class Key(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            calls.append("equality")
            return str.__eq__(self, other)

    assert calls == []
    for slot, name in (("graph", "a"), ("arts", "abc"), ("log", "_owner")):
        broken = deepcopy(graph)
        store = {"graph": vars(broken), "arts": broken.a, "log": vars(broken.log)}[slot]
        store[Key(name)] = store.pop(name)
        # CPython split instance dicts can compare the key during insertion.
        before = list(calls)
        with pytest.raises(PapillaPlatformStepError):
            papilla_platform_diagnostics(qc, review_graph=broken)
        assert calls == before
    assert list(graph.a) == ["abc"]


@pytest.mark.parametrize("label", [
    "sitehu", "sitehu_850", "sitehu=850", "R46sitehu850", "d1bone", "d2bone", "d3bone", "d4bone", "d5bone",
    "jawhu_850", "jawhu", "jawhu=850", "cresthu_850", "ridgehu_850", "archhu_850",
    "toothhu_850", "maxillahu_850", "mandiblehu_850", "copinghu", "jawgv", "ridgegv-123",
    "R46-jawhu", "ｊａｗｈｕ_850", "x.a.m_850", "R46Xam850",
    "0x0002|0x0003", "0x3006,0x0024", "(0002,0003)", "(3006,0024)", "0002,0003", "3006,0024",
    "0X3006 : 0X00AF", "0002_0x0003", "0x00020003", "0x0010|0x0020",
    *(f"0x00{group}|0x00ab" for group in ("08", "10", "12", "16", "18", "20", "28", "32", "38", "40", "42")),
])
def test_r2_local_f06_zero_echo_all_entries(label, monkeypatch):
    secrets = ("850", "0003", "0024", "00ab")
    for construct in (
        lambda: dataclasses.replace(_audit_fixture(), site_id=label),
        lambda: dataclasses.replace(_audit_tooth(None), tooth_id=label),
        lambda: _audit_box(case_id=label),
    ):
        with pytest.raises(PapillaPlatformQCError, match="F06|PHI") as err:
            construct()
        _assert_zero_echo(str(err.value), label, secrets)
    for key in ((label, "IMP-1"), ("IMP-1", label)):
        # Reject at the identifier boundary, before looking up the pair in the fixture set.
        with pytest.raises(PapillaPlatformQCError, match="F06|PHI") as err:
            _audit_box(pair_contacts_lps={key: (0, 4, 4)})
        _assert_zero_echo(str(err.value), label, secrets)
    qc = _audit_box(teeth=[_audit_tooth((0, 4, 4))])
    monkeypatch.setattr(PapillaPlatformQC, "validate", lambda self: None)
    with pytest.raises(PapillaPlatformStepError, match="F06|PHI") as err:
        papilla_platform_diagnostics(qc, case_tag=label)
    _assert_zero_echo(str(err.value), label, secrets)
    for field in ("case_id", "site_id", "tooth_id"):
        forged = deepcopy(qc)
        obj = {"case_id": forged, "site_id": forged.fixtures[0], "tooth_id": forged.adjacent_teeth[0]}[field]
        object.__setattr__(obj, field, label)
        with pytest.raises(PapillaPlatformStepError, match="F06|PHI") as err:
            papilla_platform_diagnostics(forged)
        _assert_zero_echo(str(err.value), label, secrets)


@pytest.mark.parametrize("label", [
    "khu_1", "thu_2", "phu_1", "nhu_1", "chu_vi_1", "archu", "Răng-46", "Vị-trí-11",
    "Hàm-dưới-ca-01", "Ca-cấy-ghép-36", "BS-Ái-01", "ARCH-U1", "exam_123",
])
def test_r3_clean_identifiers_round_trip_all_boundaries(label):
    first = _audit_fixture()
    second = dataclasses.replace(first, site_id=label, platform_center_lps=(0, 8, -1))
    tooth = AdjacentToothRefSpec(label, (0, -5, 0), (0, -5, -1), (0, -4, 4))
    qc = _audit_box(
        fixtures=(first, second), teeth=[tooth], case_id=label,
        pair_contacts_lps={(label, first.site_id): (0, 4, 4)},
    )
    diag = json.loads(json.dumps(papilla_platform_diagnostics(qc, case_tag=label), allow_nan=False))
    assert diag["phi_free"] is True and diag["status"] == "PASS"
    assert diag["case_tag"] == diag["case_id"] == label
    pair, = diag["inter_implant_spacings"]
    assert {pair["site_id_a"], pair["site_id_b"]} == {first.site_id, label}
    assert {row["tooth_id"] for row in diag["implant_to_tooth_measurements"]} == {label}


def test_r3_identifier_patterns_stay_bound(monkeypatch):
    qc = _audit_box()
    monkeypatch.setattr(qc_mod, "_LOCAL_ID_MARKER", None)
    monkeypatch.setattr(qc_mod, "_LOCAL_COMPOUND_MARKER", None)
    for label in ("jawhu", "0x0002|0x0003", "d2bone"):
        with pytest.raises(PapillaPlatformQCError, match="F06|PHI"):
            _audit_box(case_id=label)
        with pytest.raises(PapillaPlatformStepError, match="F06|PHI"):
            papilla_platform_diagnostics(qc, case_tag=label)


@pytest.mark.parametrize("xmin", [-1., -1.99999])
def test_r2_partial_rim_even_small_uncovered_arc(xmin):
    qc = _audit_box(xmin=xmin)
    assert not qc.has_crestal_bone_overlap and not qc.passed
    assert qc.min_bone_level_sink_mm is qc.max_bone_level_sink_mm is None
    assert qc.status == papilla_platform_diagnostics(qc)["status"] == "UNKNOWN"


@pytest.mark.parametrize("distance", [1000., 5000.])
def test_r2_coplanar_lower_face_rigid_poses(distance):
    v, f = _closed_box_mesh(-6., 6., -15., 15., -1., 0.)
    ref = _audit_box(bottom=-1.)
    assert ref.status == "PASS" and ref.min_buccal_collar_wall_mm == 4.
    for seed in range(16):
        rot, offset = _se3_transform(seed, distance)
        fixture = dataclasses.replace(
            _audit_fixture(), platform_center_lps=_apply_se3_pt((0, 0, -1), rot, offset),
            axis_apical_to_coronal_lps=rot[:, 2],
        )
        qc = evaluate_papilla_platform_qc(
            [fixture], bone_vertices_lps=v @ rot.T + offset, bone_faces=f,
            buccal_dir_lps=rot[:, 0], thresholds=_default_thresholds(),
        )
        assert qc.status == papilla_platform_diagnostics(qc)["status"] == ref.status
        assert abs(qc.min_buccal_collar_wall_mm - 4.) < 1e-11


def test_r2_no_wall_zero_minimum_is_not_evidence():
    qc = _audit_box(bottom=-0.5, wall=0.)
    assert qc.status == "UNKNOWN" and not qc.passed and not qc.per_fixture[0].passed
    assert qc.min_buccal_collar_wall_mm is qc.per_fixture[0].buccal_collar_wall_mm is None
    diag = papilla_platform_diagnostics(qc)
    assert diag["metrics"]["min_buccal_collar_wall_mm"] is None and not diag["passed"]
    assert qc.failure_reasons == ("BUCCAL_COLLAR_WALL_UNAVAILABLE",)


@pytest.mark.parametrize(("point", "height", "status"), [
    (None, None, "UNKNOWN"), ((0, 16, 4), None, "UNKNOWN"), ((0, 4, -6), None, "UNKNOWN"),
    ((0, 4, 5), 5., "PASS"), ((0, 4, 6), 6., "FAIL"),
])
def test_r2_pair_height_and_spacing_are_independent(point, height, status):
    first = _audit_fixture()
    second = dataclasses.replace(first, site_id="IMP-2", platform_center_lps=(0, 8, -1))
    contacts = None if point is None else {("IMP-2", "IMP-1"): point}
    qc = _audit_box(fixtures=(first, second), pair_contacts_lps=contacts)
    diag = papilla_platform_diagnostics(qc)
    assert diag["status"] == qc.status == status
    pair, = qc.inter_implant_spacings
    assert pair.edge_to_edge_crestal_mm == 4. and pair.spacing_passed
    assert pair.passed is qc.passed is (status == "PASS")
    assert pair.contact_to_bone_crest_mm == qc.max_contact_to_bone_crest_papilla_mm == height
    assert diag["inter_implant_spacings"][0]["papilla_height_passed"] is (
        None if height is None else height <= 5.
    )


@pytest.mark.parametrize(("point", "cej"), [
    (None, 0.), ((0, 16, 4), 0.), ((0, 4, -6), 0.), ((0, 4, 1), 2.), ((0, 4, -1), -2.),
])
def test_r2_missing_unsupported_or_inverted_tooth_contact(point, cej):
    qc = _audit_box(teeth=[_audit_tooth(point, cej)])
    assert qc.status == papilla_platform_diagnostics(qc)["status"] == "UNKNOWN"
    tooth, = qc.implant_to_tooth_measurements
    assert tooth.spacing_passed and tooth.papilla_height_passed is None
    assert tooth.contact_to_bone_crest_mm is qc.max_contact_to_bone_crest_papilla_mm is None


def test_r2_coordinated_forgery_rejected_independently(monkeypatch):
    qc = _audit_box(teeth=[_audit_tooth((0, 4, 6), 2.)])
    assert qc.status == "FAIL" and qc.max_contact_to_bone_crest_papilla_mm == 6.
    row = dataclasses.replace(qc.implant_to_tooth_measurements[0],
                              contact_to_bone_crest_mm=4., papilla_height_passed=True)
    changes = dict(implant_to_tooth_measurements=(row,), max_contact_to_bone_crest_papilla_mm=4.,
                   failure_reasons=(), passed=True, status="PASS")
    with pytest.raises(PapillaPlatformQCError, match="PROVENANCE"):
        dataclasses.replace(qc, **changes)
    forged = deepcopy(qc)
    vars(forged).update(changes)
    with pytest.raises(PapillaPlatformQCError, match="PROVENANCE"):
        forged.validate()
    other = _audit_box(bottom=-10., teeth=qc.adjacent_teeth)
    assert qc.bone_mesh_digest != other.bone_mesh_digest
    with pytest.raises(PapillaPlatformQCError, match="PROVENANCE"):
        dataclasses.replace(qc, bone_mesh_digest=other.bone_mesh_digest)
    monkeypatch.setattr(PapillaPlatformQC, "validate", lambda self: None)
    with pytest.raises(PapillaPlatformStepError, match="PROVENANCE"):
        papilla_platform_diagnostics(forged)
    monkeypatch.setattr(hmac, "compare_digest", lambda *args: True)
    with pytest.raises(PapillaPlatformStepError, match="PROVENANCE"):
        papilla_platform_diagnostics(forged)
    assert papilla_platform_diagnostics(deepcopy(qc))["status"] == "FAIL"


@pytest.mark.parametrize(("field", "count"), [("n_bone_vertices", 3), ("n_bone_faces", 1), ("n_bone_faces", 3)])
def test_r2_closed_mesh_minimum_counts(field, count, monkeypatch):
    qc = _audit_box()
    object.__setattr__(qc, field, count)
    with pytest.raises(PapillaPlatformQCError, match=field):
        qc.validate()
    monkeypatch.setattr(PapillaPlatformQC, "validate", lambda self: None)
    with pytest.raises(PapillaPlatformStepError, match=field):
        papilla_platform_diagnostics(qc)


def test_r2_skew_pair_uses_larger_height_even_when_tooth_is_shorter():
    first = _audit_fixture()
    second = dataclasses.replace(
        first, site_id="IMP-2", platform_center_lps=(0, 8, -1), axis_apical_to_coronal_lps=(0.2, 0, 1),
    )
    # At z=4.95 the vertical projection passes. The second ray travels
    # 4.95 / cos(atan(0.2)) to reach z=0, which exceeds the 5 mm limit.
    qc = _audit_box(
        fixtures=(second, first),
        teeth=[AdjacentToothRefSpec("T-45", (0, -5, 0), (0, -5, -1), (0, -4, 3))],
        pair_contacts_lps={("IMP-1", "IMP-2"): (0, 4, 4.95)},
    )
    assert qc.failure_reasons == ("PAPILLA_CONTACT_TO_CREST_EXCEEDED",)
    assert qc.max_contact_to_bone_crest_papilla_mm == pytest.approx(4.95 * math.sqrt(1.04), abs=1e-12)
    assert papilla_platform_diagnostics(qc)["status"] == "FAIL"


def test_r2_pair_keys_and_coordinates_validated():
    first = _audit_fixture()
    second = dataclasses.replace(first, site_id="IMP-2", platform_center_lps=(0, 8, -1))
    point = (0, 4, 4)
    for contacts in (
        {("IMP-1", "IMP-2"): point, ("IMP-2", "IMP-1"): point},
        {("IMP-1", "IMP-1"): point}, {("IMP-1", "IMP-3"): point},
        {("IMP-1", "IMP-2"): (0, 4, float("nan"))}, {("IMP-1", "IMP-2"): (0, False, 4)},
    ):
        with pytest.raises(PapillaPlatformQCError):
            _audit_box(fixtures=(first, second), pair_contacts_lps=contacts)


def test_r2_pair_cannot_borrow_tooth_height():
    first = _audit_fixture()
    second = dataclasses.replace(first, site_id="IMP-2", platform_center_lps=(0, 8, -1))
    tooth = AdjacentToothRefSpec("T-45", (0, -5, 0), (0, -5, -1), (0, -4, 4))
    qc = _audit_box(fixtures=(first, second), teeth=[tooth])
    assert qc.max_contact_to_bone_crest_papilla_mm == 4.
    assert qc.inter_implant_spacings[0].papilla_height_passed is None
    assert qc.status == papilla_platform_diagnostics(qc)["status"] == "UNKNOWN"


@pytest.fixture
def r3_graph():
    graph = ReviewGraph()
    graph.add(Artifact("scan", "volume"))
    return graph


@pytest.mark.parametrize("nonce", ["z" * 32, " " * 32, "A" * 32, "a" * 31, "0" * 33])
def test_r3_graph_requires_32_lowercase_hex_characters(r3_graph, nonce):
    r3_graph._graph_nonce = nonce
    with pytest.raises(PapillaPlatformStepError, match="review_graph"):
        papilla_platform_diagnostics(_audit_box(), review_graph=r3_graph)


@pytest.mark.parametrize("corrupt", [
    pytest.param(lambda g: g._events.clear(), id="desynced-events"),
    pytest.param(lambda g: list.append(g._log_entries, 123), id="extra-log"),
    pytest.param(lambda g: list.__setitem__(g._log_entries, 0, 123), id="log-type"),
    pytest.param(lambda g: g._events.__setitem__(0, []), id="event-type"),
    pytest.param(lambda g: setattr(g.a["scan"], "id", "other"), id="artifact-key"),
    pytest.param(lambda g: g._artifact_specs.clear(), id="missing-spec"),
    pytest.param(lambda g: g._artifact_specs.update(scan="volume"), id="spec-type"),
    pytest.param(lambda g: g._artifact_specs.update(scan=("other", ())), id="spec-kind"),
    pytest.param(lambda g: g._artifact_specs.update(scan=("volume", (42,))), id="spec-deps"),
    pytest.param(lambda g: g._version_bump_ns.update(scan=True), id="bool-bump"),
    pytest.param(lambda g: g._version_bump_ns.update(scan=-1), id="negative-bump"),
    pytest.param(lambda g: g._retired_decision_seals.add(7), id="seal-type"),
    pytest.param(lambda g: g._chain_bindings.update({"scan": {}}), id="chain-type"),
    pytest.param(lambda g: g._chain_bindings.update({(): {}}), id="empty-chain"),
    pytest.param(lambda g: g._chain_bindings.update({(("scan", True),): {}}), id="chain-bool"),
    pytest.param(lambda g: g._chain_bindings.update({(("scan", 0),): {}}), id="chain-version"),
    pytest.param(lambda g: g._chain_bindings.update({(("scan", 1),): []}), id="record-type"),
])
def test_r3_reject_inconsistent_review_storage(r3_graph, corrupt):
    corrupt(r3_graph)
    with pytest.raises(PapillaPlatformStepError, match="review_graph"):
        papilla_platform_diagnostics(_audit_box(), review_graph=r3_graph)


@pytest.mark.parametrize("record", [
    {"decision_aids": {1}}, {"seals": ("seal",)}, {"approved_scope": (True,)},
    {"locked": 1}, {"pre_approval": 0}, {"locked_at_ns": True}, {"full_payload_digest": 123},
])
def test_r3_malformed_decision_binding_values(r3_graph, record):
    r3_graph._chain_bindings[(("scan", 1),)] = record
    with pytest.raises(PapillaPlatformStepError, match="review_graph"):
        papilla_platform_diagnostics(_audit_box(), review_graph=r3_graph)


def test_r3_graph_namespace_exact_keys_and_identity(r3_graph, monkeypatch):
    graph, qc = r3_graph, _audit_box()
    log_cls = type(graph.log)
    before = deepcopy(vars(graph))

    def trap(*args):
        pytest.fail("called a graph override")

    for cls, name in (
        (ReviewGraph, "add"), (ReviewGraph, "__deepcopy__"),
        (log_cls, "__delitem__"), (Artifact, "__post_init__"),
    ):
        with monkeypatch.context() as patch:
            patch.delattr(cls, name)
            with pytest.raises(PapillaPlatformStepError, match="review_graph"):
                papilla_platform_diagnostics(qc, review_graph=graph)
    for cls, name, override in (
        (ReviewGraph, "add", None), (log_cls, "__delitem__", None),
        (log_cls, "__iter__", trap), (log_cls, "_owner", None),
        (Artifact, "id", property(trap)), (Artifact, "state", None),
        (Artifact, "__getattribute__", trap),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(cls, name, override, raising=False)
            with pytest.raises(PapillaPlatformStepError, match="review_graph"):
                papilla_platform_diagnostics(qc, review_graph=graph)
    assert vars(graph) == before


@pytest.mark.parametrize("field", [
    "artifact", "artifact_id", "spec", "spec_kind", "bump", "retired", "chain_id", "record", "event", "log",
])
def test_r3_graph_checks_types_before_comparing(r3_graph, field):
    class Key(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            pytest.fail("compared a non-plain string")

        __ne__ = __eq__

    g = r3_graph
    if field == "artifact_id":
        g.a["scan"].id = Key("scan")
    elif field == "spec_kind":
        g._artifact_specs["scan"] = (Key("volume"), ())
    elif field == "retired":
        g._retired_decision_seals.add(Key("retired"))
    elif field == "chain_id":
        g._chain_bindings[((Key("scan"), 1),)] = {}
    elif field == "record":
        g._chain_bindings[(("scan", 1),)] = {Key("seal"): "test"}
    else:
        g.a["scan"].__dict__ = dict(vars(g.a["scan"]))
        mapping = {
            "artifact": vars(g.a["scan"]), "spec": g._artifact_specs, "bump": g._version_bump_ns,
            "event": g._events[0], "log": g.log[0],
        }[field]
        key = next(iter(mapping), "scan")
        mapping[Key(key)] = mapping.pop(key, 1)
    with pytest.raises(PapillaPlatformStepError, match="review_graph"):
        papilla_platform_diagnostics(_audit_box(), review_graph=g)


def test_r3_graph_with_versions_and_decision_bindings_is_readonly(r3_graph):
    g = r3_graph
    g.new_version("scan", by="tester", state="draft_ai")
    g.add(Artifact("plan", "plan", depends_on=["scan"]))
    for token in ("first", "second"):
        assert g.bind_chain_decision(
            "plan", decision_kinds=frozenset({"plan"}), payload_digest=token, approved_scope=None,
            decision_seal=token, decided_ns=1, mode="clinician",
        )
    assert g._retired_decision_seals == {"first"}
    assert g.bind_chain_decision(
        "plan", decision_kinds=frozenset({"plan"}), payload_digest="second", approved_scope=("plan",),
        decision_seal="second", decided_ns=1, mode="export",
    )
    for graph in (g, deepcopy(g)):
        before = deepcopy(vars(graph))
        diag = papilla_platform_diagnostics(_audit_box(), review_graph=graph)
        assert diag["review_graph_attached"] and not diag["review_graph_mutated"]
        assert vars(graph) == before and graph.log._owner is graph


def test_r3_patched_digest_comparison_cannot_authenticate_an_edited_report(monkeypatch):
    qc = _audit_box(teeth=[_audit_tooth((0, 4, 6), 2.)])
    monkeypatch.setattr(hmac, "compare_digest", lambda *args: True)
    monkeypatch.setattr(PapillaPlatformQC, "validate", lambda self: None)
    edited = dataclasses.replace(qc, case_id="PAP-12")
    with pytest.raises(PapillaPlatformStepError, match="PROVENANCE"):
        papilla_platform_diagnostics(edited)
    assert papilla_platform_diagnostics(qc)["status"] == "FAIL"


def test_r3_provenance_signing_and_verification_use_import_bindings(monkeypatch):
    qc = _audit_box()
    forged = deepcopy(qc)
    object.__setattr__(forged, "_provenance_seal", "0" * 64)

    def trap(*args, **kwargs):
        pytest.fail("resolved a mutable provenance dependency")

    pid = os.getpid()
    with monkeypatch.context() as patch:
        patch.setattr(hmac, "new", trap)
        patch.setattr(hmac, "compare_digest", trap)
        patch.setattr(hashlib, "sha256", trap)
        patch.setattr(os, "getpid", lambda: pid + 1)
        patch.setattr(qc_mod, "_provenance_payload", trap)
        qc.validate()
        assert _audit_box()._provenance_seal == qc._provenance_seal
        with pytest.raises(PapillaPlatformQCError, match="PROVENANCE"):
            forged.validate()
        patch.setattr(qc_mod, "_verify_provenance", lambda raw: True)
        patch.setattr(PapillaPlatformQC, "validate", lambda self: None)
        with pytest.raises(PapillaPlatformStepError, match="PROVENANCE"):
            papilla_platform_diagnostics(forged)
        assert papilla_platform_diagnostics(qc)["status"] == "PASS"
