"""Wave 15 Work Package V2-109 tests:
- BSP-M4-05 / BSP-M7: Dual-Arch Inter-Arch Restorative Space & Opposing Occlusal Clearance QC
  (`ivn/occlusal_clearance_qc.py`)
- Chairside tamper-proof read-only diagnostics (`ImplantVNLib.logic.occlusal_clearance_step`)
"""
from __future__ import annotations

import collections
import copy
import dataclasses
import json
import math
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG_DIR = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(SLICER_PKG_DIR))

from ivn.case_store import _FORBIDDEN_IDENTIFIER_TAGS  # noqa: E402
from ivn.occlusal_clearance_qc import (  # noqa: E402
    OCCLUSAL_FAILURE_REASONS,
    InterArchRestorativeSpaceQC,
    OcclusalClearanceError,
    RestorativeSpaceSiteSpec,
    evaluate_inter_arch_restorative_space_qc,
)
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic.occlusal_clearance_step import (  # noqa: E402
    OcclusalClearanceStepError,
    inter_arch_restorative_space_diagnostics,
)


# ---------------------------------------------------------------------------
# Helpers & analytic mesh generators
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


def _make_flat_plane_mesh(
    z_height: float,
    *,
    half_extent: float = 10.0,
    cx: float = 0.0,
    cy: float = 0.0,
    tilt_deg: float = 0.0,
    flip_winding: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Open 2-triangle planar opposing surface: ``z(x, y) = z_height + (x - cx) * tan(tilt_deg)``."""
    slope = math.tan(math.radians(tilt_deg))
    xs = [cx - half_extent, cx + half_extent, cx + half_extent, cx - half_extent]
    ys = [cy - half_extent, cy - half_extent, cy + half_extent, cy + half_extent]
    verts = np.array([[x, y, z_height + (x - cx) * slope] for x, y in zip(xs, ys)], dtype=np.float64)
    if flip_winding:
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)  # +Z normal
    else:
        faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)  # -Z normal (facing platform)
    return verts, faces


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
            [0, 5, 4],  # -Y
            [2, 3, 7],
            [2, 7, 6],  # +Y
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


def _make_plane_with_narrow_cusp_needle(
    plane_z: float,
    tip_x: float,
    tip_y: float,
    tip_z: float,
    *,
    needle_width_mm: float = 0.1,
    half_extent: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Open manifold plane at ``z=plane_z`` with a tiny ``needle_width_mm`` square pyramid poking down to ``tip_z``.

    All edges are manifold (interior shared edges have opposite half-edges; outer rim is boundary).
    """
    hw = 0.5 * needle_width_mm
    # Outer ring (0..3), inner square rim around needle (4..7), needle tip (8)
    verts = np.array(
        [
            [-half_extent, -half_extent, plane_z],  # 0
            [+half_extent, -half_extent, plane_z],  # 1
            [+half_extent, +half_extent, plane_z],  # 2
            [-half_extent, +half_extent, plane_z],  # 3
            [tip_x - hw, tip_y - hw, plane_z],      # 4
            [tip_x + hw, tip_y - hw, plane_z],      # 5
            [tip_x + hw, tip_y + hw, plane_z],      # 6
            [tip_x - hw, tip_y + hw, plane_z],      # 7
            [tip_x, tip_y, tip_z],                  # 8 (cusp tip!)
        ],
        dtype=np.float64,
    )
    # Consistently oriented -Z (clockwise when viewed from +Z -> downward normal facing platform)
    faces = np.array(
        [
            # 4 surrounding quads split into 8 triangles (outer ring 0..3 -> inner ring 4..7)
            [0, 4, 1],
            [1, 4, 5],
            [1, 5, 2],
            [2, 5, 6],
            [2, 6, 3],
            [3, 6, 7],
            [3, 7, 0],
            [0, 7, 4],
            # 4 needle pyramid faces (inner ring 4..7 -> tip 8)
            [4, 8, 5],
            [5, 8, 6],
            [6, 8, 7],
            [7, 8, 4],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _default_spec(**overrides: Any) -> RestorativeSpaceSiteSpec:
    kw: Dict[str, Any] = dict(
        site_id="IMP-46",
        platform_lps=(0.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        prosthetic_cylinder_radius_mm=4.0,
        min_restorative_space_mm=7.0,
        max_restorative_space_mm=15.0,
        max_opposing_plane_tilt_deg=25.0,
        probe_max_height_mm=25.0,
    )
    kw.update(overrides)
    return RestorativeSpaceSiteSpec(**kw)


def _snapshot_review_graph(g: ReviewGraph) -> Tuple[Dict[str, Tuple[str, int, str]], List[Dict[str, Any]]]:
    arts = {k: (v.state, v.version, v.kind) for k, v in g.a.items()}
    return arts, copy.deepcopy(g.log)


# ---------------------------------------------------------------------------
# Section A: Analytical Geometry & Exact Continuous Cylinder Clipping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flip_winding", [False, True])
def test_01_analytic_flat_opposing_plane_exact_pass_and_boundaries(flip_winding: bool) -> None:
    verts, faces = _make_flat_plane_mesh(9.25, half_extent=12.0, flip_winding=flip_winding)
    spec = _default_spec(prosthetic_cylinder_radius_mm=4.0)
    qc = evaluate_inter_arch_restorative_space_qc(verts, faces, spec)

    assert qc.status == "PASS" and qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.n_opposing_triangles_in_cylinder == 2
    assert qc.min_vertical_space_mm == pytest.approx(9.25, abs=1e-12)
    assert qc.mean_vertical_space_mm == pytest.approx(9.25, abs=1e-12)
    assert qc.max_vertical_space_mm == pytest.approx(9.25, abs=1e-12)
    assert qc.opposing_plane_tilt_deg == pytest.approx(0.0, abs=1e-12)
    assert qc.footprint_area_mm2 == pytest.approx(math.pi * 16.0, abs=1e-11)
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True

    # Exact lower & upper thresholds pass cleanly
    qc_lo = evaluate_inter_arch_restorative_space_qc(
        *_make_flat_plane_mesh(7.0), _default_spec(min_restorative_space_mm=7.0, max_restorative_space_mm=15.0)
    )
    qc_hi = evaluate_inter_arch_restorative_space_qc(
        *_make_flat_plane_mesh(15.0), _default_spec(min_restorative_space_mm=7.0, max_restorative_space_mm=15.0)
    )
    assert qc_lo.status == "PASS" and qc_hi.status == "PASS"


def test_02_insufficient_and_excessive_restorative_space_fail() -> None:
    qc_insuff = evaluate_inter_arch_restorative_space_qc(*_make_flat_plane_mesh(4.5), _default_spec())
    assert qc_insuff.status == "FAIL" and qc_insuff.passed is False
    assert qc_insuff.min_vertical_space_mm == pytest.approx(4.5, abs=1e-12)
    assert qc_insuff.failure_reasons == ("RESTORATIVE_SPACE_INSUFFICIENT",)

    qc_excess = evaluate_inter_arch_restorative_space_qc(*_make_flat_plane_mesh(18.25), _default_spec())
    assert qc_excess.status == "FAIL" and qc_excess.passed is False
    assert qc_excess.min_vertical_space_mm == pytest.approx(18.25, abs=1e-12)
    assert qc_excess.failure_reasons == ("RESTORATIVE_SPACE_EXCESSIVE",)


def test_03_narrow_0_1mm_off_center_cusp_needle_caught_at_exact_analytical_height() -> None:
    # A 0.1 mm wide cusp needle poking down at irrational off-center (2.13, -1.47) inside R=4.0
    # would be completely missed by any coarse ray grid, but exact continuous clipping catches 3.25 mm!
    verts, faces = _make_plane_with_narrow_cusp_needle(
        plane_z=10.0,
        tip_x=2.13,
        tip_y=-1.47,
        tip_z=3.25,
        needle_width_mm=0.1,
    )
    spec = _default_spec(prosthetic_cylinder_radius_mm=4.0, min_restorative_space_mm=7.0)
    qc = evaluate_inter_arch_restorative_space_qc(verts, faces, spec)

    assert qc.status == "FAIL" and qc.passed is False
    assert qc.min_vertical_space_mm == pytest.approx(3.25, abs=1e-12)
    assert qc.mean_vertical_space_mm > 9.9  # flat plane dominates footprint area
    assert qc.max_vertical_space_mm == pytest.approx(10.0, abs=1e-12)
    assert qc.failure_reasons == ("RESTORATIVE_SPACE_INSUFFICIENT",)

    # Place the exact same 0.1 mm needle strictly OUTSIDE the cylinder (r = 5.5 > R = 4.0) -> IGNORED -> PASS!
    verts_out, faces_out = _make_plane_with_narrow_cusp_needle(
        plane_z=10.0,
        tip_x=5.5,
        tip_y=0.0,
        tip_z=-1.0,
        needle_width_mm=0.1,
    )
    qc_out = evaluate_inter_arch_restorative_space_qc(verts_out, faces_out, spec)
    assert qc_out.status == "PASS" and qc_out.passed is True
    assert qc_out.min_vertical_space_mm == pytest.approx(10.0, abs=1e-12)
    assert qc_out.mean_vertical_space_mm == pytest.approx(10.0, abs=1e-12)


def test_04_opposing_contact_interference_negative_vertical_space_fails() -> None:
    # Opposing arch penetrates 1.75 mm BELOW implant platform -> negative h_min!
    verts, faces = _make_flat_plane_mesh(-1.75)
    qc = evaluate_inter_arch_restorative_space_qc(verts, faces, _default_spec())
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.min_vertical_space_mm == pytest.approx(-1.75, abs=1e-12)
    assert qc.failure_reasons == ("OPPOSING_CONTACT_INTERFERENCE", "RESTORATIVE_SPACE_INSUFFICIENT")

    # Even with min_restorative_space_mm=0.0, negative h_min STILL triggers OPPOSING_CONTACT_INTERFERENCE!
    qc_zero_min = evaluate_inter_arch_restorative_space_qc(
        verts, faces, _default_spec(min_restorative_space_mm=0.0)
    )
    assert qc_zero_min.status == "FAIL"
    assert "OPPOSING_CONTACT_INTERFERENCE" in qc_zero_min.failure_reasons


def test_05_tilted_opposing_plane_30_deg_exact_analytic_min_mean_max_and_tilt() -> None:
    radius = 4.0
    tilt = 30.0
    z_center = 10.5
    verts, faces = _make_flat_plane_mesh(z_center, half_extent=12.0, tilt_deg=tilt)

    exp_delta = radius * math.tan(math.radians(tilt))
    exp_min = z_center - exp_delta
    exp_max = z_center + exp_delta

    qc_fail = evaluate_inter_arch_restorative_space_qc(
        verts,
        faces,
        _default_spec(
            prosthetic_cylinder_radius_mm=radius,
            min_restorative_space_mm=6.0,
            max_restorative_space_mm=15.0,
            max_opposing_plane_tilt_deg=25.0,
        ),
    )
    assert qc_fail.status == "FAIL" and qc_fail.passed is False
    assert qc_fail.opposing_plane_tilt_deg == pytest.approx(tilt, abs=1e-11)
    assert qc_fail.min_vertical_space_mm == pytest.approx(exp_min, abs=1e-12)
    assert qc_fail.mean_vertical_space_mm == pytest.approx(z_center, abs=1e-12)
    assert qc_fail.max_vertical_space_mm == pytest.approx(exp_max, abs=1e-12)
    assert qc_fail.footprint_area_mm2 == pytest.approx(math.pi * radius * radius, abs=1e-11)
    assert qc_fail.failure_reasons == ("OPPOSING_PLANE_TILT_EXCEEDED",)

    # Raising tilt tolerance to 30.001 deg -> PASS!
    qc_pass = evaluate_inter_arch_restorative_space_qc(
        verts,
        faces,
        _default_spec(
            prosthetic_cylinder_radius_mm=radius,
            min_restorative_space_mm=6.0,
            max_restorative_space_mm=15.0,
            max_opposing_plane_tilt_deg=30.001,
        ),
    )
    assert qc_pass.status == "PASS" and qc_pass.passed is True


def test_06_closed_opposing_tooth_box_ignores_root_back_face_in_mean_and_tilt() -> None:
    verts, faces = _make_closed_box_mesh(-6.0, 6.0, -6.0, 6.0, 8.5, 16.5)
    qc = evaluate_inter_arch_restorative_space_qc(verts, faces, _default_spec())
    assert qc.status == "PASS" and qc.passed is True
    assert qc.min_vertical_space_mm == pytest.approx(8.5, abs=1e-12)
    assert qc.mean_vertical_space_mm == pytest.approx(8.5, abs=1e-12)
    assert qc.max_vertical_space_mm == pytest.approx(8.5, abs=1e-12)
    assert qc.opposing_plane_tilt_deg == pytest.approx(0.0, abs=1e-12)
    assert qc.footprint_area_mm2 == pytest.approx(math.pi * 16.0, abs=1e-11)


def test_07_missing_opposing_arch_in_footprint_returns_unknown_fail_closed() -> None:
    # 1. Opposing mesh laterally outside cylinder (cx=20, half_extent=4 -> x in [16, 24], R=4)
    v_lat, f_lat = _make_flat_plane_mesh(9.0, half_extent=4.0, cx=20.0, cy=0.0)
    qc_lat = evaluate_inter_arch_restorative_space_qc(v_lat, f_lat, _default_spec())
    assert qc_lat.status == "UNKNOWN" and qc_lat.passed is False
    assert qc_lat.n_opposing_triangles_in_cylinder == 0
    assert qc_lat.footprint_area_mm2 == 0.0
    assert qc_lat.min_vertical_space_mm is None
    assert qc_lat.mean_vertical_space_mm is None
    assert qc_lat.max_vertical_space_mm is None
    assert qc_lat.opposing_plane_tilt_deg is None
    assert qc_lat.failure_reasons == ("OPPOSING_ARCH_MISSING_IN_FOOTPRINT",)

    # 2. Opposing mesh strictly above probe_max_height_mm (z=30.0 > probe_max_height_mm=25.0)
    v_high, f_high = _make_flat_plane_mesh(30.0, half_extent=10.0)
    qc_high = evaluate_inter_arch_restorative_space_qc(
        v_high, f_high, _default_spec(probe_max_height_mm=25.0)
    )
    assert qc_high.status == "UNKNOWN" and qc_high.passed is False
    assert qc_high.failure_reasons == ("OPPOSING_ARCH_MISSING_IN_FOOTPRINT",)


# ---------------------------------------------------------------------------
# Section B: SE(3) 1000 mm Invariance
# ---------------------------------------------------------------------------

def test_08_se3_1000mm_invariance_tilted_plane_and_narrow_needle() -> None:
    # Combine a tilted plane and a 0.1 mm off-center cusp needle across 12 random SO(3) + 1000 mm shifts!
    for case_tag, (v0, f0), spec0 in (
        ("tilted30", _make_flat_plane_mesh(10.5, half_extent=12.0, tilt_deg=30.0), _default_spec(max_opposing_plane_tilt_deg=35.0)),
        ("needle01", _make_plane_with_narrow_cusp_needle(10.0, 2.13, -1.47, 3.25, needle_width_mm=0.1), _default_spec()),
    ):
        ref = evaluate_inter_arch_restorative_space_qc(v0, f0, spec0)
        plat0 = np.array(spec0.platform_lps, dtype=np.float64)
        occ0 = np.array(spec0.occlusal_axis_lps, dtype=np.float64)
        rng = np.random.default_rng(109 if case_tag == "tilted30" else 209)

        for trial in range(12):
            R = _random_so3(1090 + trial)
            t = rng.normal(size=3)
            t = (t / np.linalg.norm(t)) * 1000.0
            vt = (R @ v0.T).T + t
            spec_t = dataclasses.replace(
                spec0,
                platform_lps=tuple(float(x) for x in (R @ plat0 + t)),
                occlusal_axis_lps=tuple(float(x) for x in (R @ occ0)),
            )
            qc_t = evaluate_inter_arch_restorative_space_qc(vt, f0, spec_t)
            assert qc_t.status == ref.status
            assert qc_t.failure_reasons == ref.failure_reasons
            assert abs(qc_t.min_vertical_space_mm - ref.min_vertical_space_mm) < 1e-11
            assert abs(qc_t.mean_vertical_space_mm - ref.mean_vertical_space_mm) < 1e-11
            assert abs(qc_t.max_vertical_space_mm - ref.max_vertical_space_mm) < 1e-11
            assert abs(qc_t.footprint_area_mm2 - ref.footprint_area_mm2) < 1e-10
            assert abs(qc_t.opposing_plane_tilt_deg - ref.opposing_plane_tilt_deg) < 1e-10


# ---------------------------------------------------------------------------
# Section C: Mesh Topology & Adversarial Input Validation
# ---------------------------------------------------------------------------

def test_09_mesh_validity_gate_rejects_bad_topology_and_adversarial_arrays() -> None:
    spec = _default_spec()
    v_ok, f_ok = _make_flat_plane_mesh(9.0)

    # 1. NaN, Inf, extreme coords, bool, EvilFloat, out-of-range index, degenerate zero-area face
    v_nan = v_ok.copy()
    v_nan[0, 2] = float("nan")
    v_inf = v_ok.copy()
    v_inf[1, 0] = float("inf")
    v_huge = v_ok.copy()
    v_huge[0, 0] = 1e200
    v_degen = np.array([[0.0, 0.0, 9.0], [1.0, 0.0, 9.0], [2.0, 0.0, 9.0]], dtype=np.float64)

    def _inf_gen():
        while True:
            yield [0.0, 0.0, 9.0]

    bad_meshes: List[Tuple[Any, Any]] = [
        (v_nan, f_ok),
        (v_inf, f_ok),
        (v_huge, f_ok),
        (v_ok.astype(bool), f_ok),
        ([[True, 0.0, 9.0], [1.0, 0.0, 9.0], [0.0, 1.0, 9.0]], [[0, 1, 2]]),
        ([[_EvilFloat(0.0), 0.0, 9.0], [1.0, 0.0, 9.0], [0.0, 1.0, 9.0]], [[0, 1, 2]]),
        ([[10**400, 0.0, 9.0], [1.0, 0.0, 9.0], [0.0, 1.0, 9.0]], [[0, 1, 2]]),
        (_inf_gen(), [[0, 1, 2]]),
        (v_ok, [[0, 1, True]]),
        (v_ok, [[0, 1, _EvilInt(2)]]),
        (v_ok, np.array([[0, 1, 99]], dtype=np.int64)),
        (v_ok, np.array([[-1, 1, 2]], dtype=np.int64)),
        (v_ok, np.array([[0, 1, 1]], dtype=np.int64)),
        (v_degen, np.array([[0, 1, 2]], dtype=np.int64)),
        (np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)),
    ]
    for bv, bf in bad_meshes:
        with pytest.raises(OcclusalClearanceError):
            evaluate_inter_arch_restorative_space_qc(bv, bf, spec)

    # 2. Non-manifold edge shared by 3 faces -> REJECTED!
    v_nm = np.array(
        [[0.0, 0.0, 9.0], [2.0, 0.0, 9.0], [1.0, 2.0, 9.0], [1.0, -2.0, 9.0], [1.0, 0.0, 11.0]],
        dtype=np.float64,
    )
    f_nm = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)
    with pytest.raises(OcclusalClearanceError):
        evaluate_inter_arch_restorative_space_qc(v_nm, f_nm, spec)

    # 3. Duplicate directed half-edge (flipped adjacent face on open mesh) -> REJECTED!
    v_dup = np.array([[0.0, 0.0, 9.0], [2.0, 0.0, 9.0], [1.0, 2.0, 9.0], [1.0, -2.0, 9.0]], dtype=np.float64)
    f_dup = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)  # shared directed edge (0 -> 1)!
    with pytest.raises(OcclusalClearanceError):
        evaluate_inter_arch_restorative_space_qc(v_dup, f_dup, spec)

    # 4. Inverted closed box (negative signed volume) -> REJECTED!
    v_inv, f_inv = _make_closed_box_mesh(-5.0, 5.0, -5.0, 5.0, 8.0, 14.0, invert=True)
    with pytest.raises(OcclusalClearanceError):
        evaluate_inter_arch_restorative_space_qc(v_inv, f_inv, spec)

    # 5. Per-component closed signed volume: huge outward box (+1000) CANNOT mask separate inverted box (-8)!
    v_big, f_big = _make_closed_box_mesh(20.0, 30.0, 20.0, 30.0, 8.0, 18.0, invert=False)
    v_sml, f_sml = _make_closed_box_mesh(-1.0, 1.0, -1.0, 1.0, 8.0, 10.0, invert=True)
    v_two = np.vstack([v_big, v_sml])
    f_two = np.vstack([f_big, f_sml + len(v_big)])
    with pytest.raises(OcclusalClearanceError):
        evaluate_inter_arch_restorative_space_qc(v_two, f_two, spec)


def test_10_site_spec_zero_hardcoded_defaults_and_strict_domain_bounds() -> None:
    # Missing mandatory clinical limits -> TypeError
    with pytest.raises(TypeError):
        RestorativeSpaceSiteSpec(site_id="IMP-46", platform_lps=(0, 0, 0), occlusal_axis_lps=(0, 0, 1))  # type: ignore[call-arg]

    for bad_kw in (
        {"prosthetic_cylinder_radius_mm": 0.0},
        {"prosthetic_cylinder_radius_mm": -1.0},
        {"prosthetic_cylinder_radius_mm": True},
        {"min_restorative_space_mm": -0.1},
        {"min_restorative_space_mm": 16.0, "max_restorative_space_mm": 15.0},
        {"max_opposing_plane_tilt_deg": -1.0},
        {"max_opposing_plane_tilt_deg": 90.1},
        {"probe_max_height_mm": 0.0},
        {"occlusal_axis_lps": (0.0, 0.0, 0.0)},
        {"platform_lps": (0.0, float("nan"), 0.0)},
        {"site_id": _EvilStr("IMP-46", "PatientName:A")},
        {"min_restorative_space_mm": _EvilFloat(7.0)},
    ):
        with pytest.raises(OcclusalClearanceError):
            _default_spec(**bad_kw)


# ---------------------------------------------------------------------------
# Section D: Forgery, EvilStr __dict__, Subclass & Monkeypatch Defenses
# ---------------------------------------------------------------------------

def test_11_forged_dataclasses_evil_dict_keys_and_monkeypatched_validate_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qc_pass = evaluate_inter_arch_restorative_space_qc(*_make_flat_plane_mesh(9.5), _default_spec())
    qc_fail = evaluate_inter_arch_restorative_space_qc(*_make_flat_plane_mesh(4.0), _default_spec())
    assert qc_pass.status == "PASS" and qc_fail.status == "FAIL"

    # Direct dataclass forgeries -> OcclusalClearanceError
    for overrides in (
        {"status": "FAIL", "passed": False, "failure_reasons": ("RESTORATIVE_SPACE_INSUFFICIENT",)},
        {"evidence_tier": "CLINICAL"},
        {"review_mode": "approved"},
        {"requires_doctor_confirmation": False},
        {"occlusal_axis_lps": (0.0, 0.0, 2.0)},
        {"min_vertical_space_mm": 12.0, "mean_vertical_space_mm": 9.5},
        {"failure_reasons": ("FABRICATED_REASON",)},
        {"n_opposing_triangles_in_cylinder": 0, "footprint_area_mm2": 0.0, "min_vertical_space_mm": None, "mean_vertical_space_mm": None, "max_vertical_space_mm": None, "opposing_plane_tilt_deg": None},
    ):
        with pytest.raises(OcclusalClearanceError):
            dataclasses.replace(qc_pass, **overrides)

    with pytest.raises(OcclusalClearanceError):
        dataclasses.replace(qc_fail, status="PASS", passed=True, failure_reasons=())
    with pytest.raises(OcclusalClearanceError):
        dataclasses.replace(qc_fail, failure_reasons=("ALL_LOOKS_GREAT",))

    # Subclass rejected
    class _SubQC(InterArchRestorativeSpaceQC):
        def validate(self) -> None:
            pass

    with pytest.raises(OcclusalClearanceError):
        _SubQC(**{f.name: getattr(qc_pass, f.name) for f in dataclasses.fields(InterArchRestorativeSpaceQC)})

    # EvilStr key inside __dict__ rejected by validate() AND diagnostics!
    qc_evil_k = copy.copy(qc_pass)
    d = object.__getattribute__(qc_evil_k, "__dict__")
    val_st = d.pop("status")
    d[_EvilStr("status", "status")] = val_st
    with pytest.raises(OcclusalClearanceError):
        InterArchRestorativeSpaceQC.validate(qc_evil_k)
    with pytest.raises(OcclusalClearanceStepError):
        inter_arch_restorative_space_diagnostics([qc_evil_k])

    # validate attribute shadowed on instance -> rejected!
    qc_shadow = copy.copy(qc_fail)
    object.__setattr__(qc_shadow, "validate", lambda: None)
    object.__setattr__(qc_shadow, "status", "PASS")
    object.__setattr__(qc_shadow, "passed", True)
    object.__setattr__(qc_shadow, "failure_reasons", ())
    with pytest.raises(OcclusalClearanceStepError):
        inter_arch_restorative_space_diagnostics([qc_shadow])

    # Even when class-level InterArchRestorativeSpaceQC.validate is monkeypatched to no-op,
    # inter_arch_restorative_space_diagnostics STILL catches forged PASS / bad governance / bad reasons!
    monkeypatch.setattr(InterArchRestorativeSpaceQC, "validate", lambda self: None)
    qc_forged = copy.copy(qc_fail)
    object.__setattr__(qc_forged, "status", "PASS")
    object.__setattr__(qc_forged, "passed", True)
    object.__setattr__(qc_forged, "failure_reasons", ())
    with pytest.raises(OcclusalClearanceStepError):
        inter_arch_restorative_space_diagnostics([qc_forged])

    qc_forged_gov = copy.copy(qc_pass)
    object.__setattr__(qc_forged_gov, "review_mode", "approved")
    with pytest.raises(OcclusalClearanceStepError):
        inter_arch_restorative_space_diagnostics([qc_forged_gov])


# ---------------------------------------------------------------------------
# Section E: 45+ PHI / DICOM PS3.15 / F06 Zero-Echo & Clean Vietnamese Allowlist
# ---------------------------------------------------------------------------

def test_12_all_45_dicom_ps315_phi_and_f06_zero_echo_plus_clean_allowlist() -> None:
    qc_clean = evaluate_inter_arch_restorative_space_qc(*_make_flat_plane_mesh(9.5), _default_spec())

    attacks = sorted(_FORBIDDEN_IDENTIFIER_TAGS) + [
        "PatientName:NguyenVanA",
        "PatientID=12345",
        "PatientBirthDate=19850412",
        "OtherPatientNames=SYN",
        "AccessionNumber-TEST",
        "StudyID-SYN",
        "StudyDate=20260101",
        "InstitutionName=ClinicA",
        "ReferringPhysicianName=DrX",
        "SITEMRN12345",
        "SITEDOB19850412",
        "SITECCCD012345",
        "SITECMND012345",
        "SITESDT0912345",
        "SITESSN12345",
        "123-45-6789",
        "123/45/6789",
        "(415) 555-1234",
        "123:456:7890",
        "123;456;7890",
        "123|456|7890",
        "Be\u0323nh nha\u0302n: Tran A",
        "Ho va ten: Nguyen B",
        "HU:850",
        "H_U",
        "SITE_H_U",
        "GV_850",
        "D2",
        "D/2",
        "D__2",
        "D - 2",
        "Misch_D2",
        "Lekholm-Zarb",
        "Hòunsfield 850",
        "bône_dénsity_850",
        "mật độ xương 850",
        "mat do xuong",
        "C:\\Patients\\Nguyen\\scan.dcm",
        "IMP\u202e46",
        "IMP\u200b46",
    ]
    assert len(attacks) >= 80
    for atk in attacks:
        with pytest.raises(OcclusalClearanceError) as exc_s:
            _default_spec(site_id=atk)
        assert atk not in str(exc_s.value) and exc_s.value.__cause__ is None

        with pytest.raises(OcclusalClearanceStepError) as exc_d:
            inter_arch_restorative_space_diagnostics([qc_clean], case_tag=atk)
        assert atk not in str(exc_d.value) and exc_d.value.__cause__ is None

    # Clean Vietnamese & technical IDs MUST ALL PASS in BOTH site_id and case_tag!
    clean_ids = [
        "IMP-46",
        "Site-11.A",
        "QUAD-1",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "adobe",
    ]
    for cid in clean_ids:
        spec_ok = _default_spec(site_id=cid)
        qc_ok = evaluate_inter_arch_restorative_space_qc(*_make_flat_plane_mesh(9.5), spec_ok)
        assert qc_ok.status == "PASS" and qc_ok.site_id == cid
        diag = inter_arch_restorative_space_diagnostics([qc_ok], case_tag=cid)
        assert diag["overall_status"] == "PASS" and diag["case_tag"] == cid and diag["phi_free"] is True
        json.dumps(diag, allow_nan=False)


# ---------------------------------------------------------------------------
# Section F: Chairside Diagnostics Wrapper & ReviewGraph Immutability
# ---------------------------------------------------------------------------

def test_13_diagnostics_aggregation_governance_and_review_graph_immutability() -> None:
    g = ReviewGraph()
    g.add(Artifact(id="seg", kind="segmentation"))
    g.add(Artifact(id="plan", kind="implant_plan", depends_on=["seg"]))
    snap_before = _snapshot_review_graph(g)

    # 1. Empty list -> UNKNOWN fail-closed
    d_empty = inter_arch_restorative_space_diagnostics([], case_tag="SYNTH-EMPTY", review_graph=g)
    assert d_empty["overall_status"] == "UNKNOWN" and d_empty["passed"] is False
    assert d_empty["evidence_tier"] == "ESTIMATED"
    assert d_empty["review_mode"] == "draft_ai"
    assert d_empty["requires_doctor_confirmation"] is True
    assert d_empty["phi_free"] is True
    json.dumps(d_empty, allow_nan=False)

    # 2. Multi-site PASS + PASS -> PASS; PASS + UNKNOWN -> UNKNOWN; PASS + FAIL -> FAIL
    q_pass_1 = evaluate_inter_arch_restorative_space_qc(*_make_flat_plane_mesh(9.0), _default_spec(site_id="IMP-46"))
    q_pass_2 = evaluate_inter_arch_restorative_space_qc(*_make_flat_plane_mesh(11.0), _default_spec(site_id="IMP-36"))
    q_unk = evaluate_inter_arch_restorative_space_qc(*_make_flat_plane_mesh(9.0, cx=30.0), _default_spec(site_id="IMP-45"))
    q_fail = evaluate_inter_arch_restorative_space_qc(*_make_flat_plane_mesh(4.0), _default_spec(site_id="IMP-35"))

    d_pass = inter_arch_restorative_space_diagnostics([q_pass_1, q_pass_2], case_tag="QUAD-1", review_graph=g)
    assert d_pass["overall_status"] == "PASS" and d_pass["passed"] is True
    assert d_pass["n_sites"] == 2 and d_pass["n_passed"] == 2
    assert d_pass["min_vertical_space_mm_overall"] == pytest.approx(9.0, abs=1e-12)
    json.dumps(d_pass, allow_nan=False)

    d_unk = inter_arch_restorative_space_diagnostics((q_pass_1, q_unk), case_tag="QUAD-1", review_graph=g)
    assert d_unk["overall_status"] == "UNKNOWN" and d_unk["passed"] is False and d_unk["n_unknown"] == 1

    d_fail = inter_arch_restorative_space_diagnostics([q_pass_1, q_unk, q_fail], case_tag="QUAD-1", review_graph=g)
    assert d_fail["overall_status"] == "FAIL" and d_fail["passed"] is False and d_fail["n_failed"] == 1
    assert "RESTORATIVE_SPACE_INSUFFICIENT" in d_fail["blocking_reasons"]

    # Duplicate site_id & non-list/tuple containers rejected
    with pytest.raises(OcclusalClearanceStepError):
        inter_arch_restorative_space_diagnostics([q_pass_1, q_pass_1])
    with pytest.raises(OcclusalClearanceStepError):
        inter_arch_restorative_space_diagnostics(collections.UserList([q_pass_1]))  # type: ignore[arg-type]
    with pytest.raises(OcclusalClearanceStepError):
        inter_arch_restorative_space_diagnostics([q_pass_1], review_graph={"fake": True})

    # ReviewGraph 100% immutable!
    assert _snapshot_review_graph(g) == snap_before


# ---------------------------------------------------------------------------
# Section G: Real Anonymized Demo Bundles (`real_lower` & `real_upper`)
# ---------------------------------------------------------------------------

def _extract_opposing_occlusal_open_shell_from_mask(
    opp_mask: np.ndarray,
    aff: np.ndarray,
    *,
    toward_positive_z: bool,
    stride: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a clean manifold open opposing-teeth occlusal surface grid in CBCT_LPS from binary mask.

    For each ``(j, i)`` column containing opposing teeth voxels, takes the occlusal-most ``k`` index
    facing the implant arch (minimum ``k`` if ``toward_positive_z`` i.e. upper teeth above lower arch;
    maximum ``k`` if ``not toward_positive_z`` i.e. lower teeth below upper arch), triangulates valid
    2x2 quads into a clean open surface mesh with consistent winding.
    """
    sub = opp_mask[:, ::stride, ::stride]
    nz_k, nz_j, nz_i = np.nonzero(sub)
    assert len(nz_k) > 0
    nj, ni = sub.shape[1], sub.shape[2]
    k_grid = np.full((nj, ni), -1, dtype=np.int64)
    if toward_positive_z:
        # Take min k (most inferior voxel of upper teeth facing lower arch)
        order = np.argsort(nz_k)[::-1]
    else:
        # Take max k (most superior voxel of lower teeth facing upper arch)
        order = np.argsort(nz_k)
    k_grid[nz_j[order], nz_i[order]] = nz_k[order]

    valid = k_grid >= 0
    v_idx_map = np.full((nj, ni), -1, dtype=np.int64)
    vj, vi = np.nonzero(valid)
    vk = k_grid[vj, vi]
    ijk = np.column_stack((vi * stride, vj * stride, vk)).astype(np.float64)
    verts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
    v_idx_map[vj, vi] = np.arange(len(verts), dtype=np.int64)

    faces_list: List[Tuple[int, int, int]] = []
    for jj in range(nj - 1):
        for ii in range(ni - 1):
            a = int(v_idx_map[jj, ii])
            b = int(v_idx_map[jj, ii + 1])
            c = int(v_idx_map[jj + 1, ii + 1])
            d = int(v_idx_map[jj + 1, ii])
            if a >= 0 and b >= 0 and c >= 0 and d >= 0:
                faces_list.append((a, b, c))
                faces_list.append((a, c, d))
    faces = np.asarray(faces_list, dtype=np.int64)
    return verts, faces


def test_14_real_lower_and_real_upper_dual_arch_occlusal_clearance_and_se3() -> None:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    default_dir = REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
    bundles_dir = Path(env_dir) if env_dir else default_dir
    if not (bundles_dir / "real_lower" / "seg.npz").is_file() or not (bundles_dir / "real_upper" / "seg.npz").is_file():
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    from ivn.guide_pipeline import occlusal_axis

    g = ReviewGraph()
    g.add(Artifact(id="real_dual_seg", kind="segmentation"))
    snap_before = _snapshot_review_graph(g)

    for case_key, jaw, opp_jaw, site_id in (
        ("real_lower", "lower", "upper", "Site-46"),
        ("real_upper", "upper", "lower", "Site-16"),
    ):
        cdir = bundles_dir / case_key
        meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
        with np.load(cdir / "arrays.npz", allow_pickle=False) as az:
            aff = np.asarray(az["volume_affine_lps"], dtype=np.float64)
        with np.load(cdir / "seg.npz", allow_pickle=False) as sz:
            arch_mask = np.asarray(sz[f"mask__{jaw}_teeth"], dtype=bool)
            opp_mask = np.asarray(sz[f"mask__{opp_jaw}_teeth"], dtype=bool)

        tk, tj, ti = np.nonzero(arch_mask)
        step = max(1, len(tk) // 5000)
        ijk_a = np.column_stack((ti[::step], tj[::step], tk[::step])).astype(np.float64)
        pts_a = (aff[:3, :3] @ ijk_a.T).T + aff[:3, 3]
        occ_ax = occlusal_axis(pts_a, jaw)

        # Extract genuine open opposing occlusal surface mesh from the opposing teeth segmentation!
        opp_v, opp_f = _extract_opposing_occlusal_open_shell_from_mask(
            opp_mask, aff, toward_positive_z=(jaw == "lower"), stride=3
        )
        assert len(opp_f) > 50

        # Place implant platform directly under a dense opposing molar region (9 mm apical along -occ_ax)
        opp_med = np.median(opp_v, axis=0)
        # Pick opposing vertex closest to right posterior arch quadrant so cylinder intersects dense mesh
        right_opp = opp_v[opp_v[:, 0] < opp_med[0] - 5.0]
        anchor = right_opp[len(right_opp) // 2]
        plat_lps = tuple(float(x) for x in (anchor - 9.0 * occ_ax))

        spec = RestorativeSpaceSiteSpec(
            site_id=site_id,
            platform_lps=plat_lps,
            occlusal_axis_lps=tuple(float(x) for x in occ_ax),
            prosthetic_cylinder_radius_mm=4.0,
            min_restorative_space_mm=5.0,
            max_restorative_space_mm=15.0,
            max_opposing_plane_tilt_deg=60.0,
            probe_max_height_mm=25.0,
        )
        qc = evaluate_inter_arch_restorative_space_qc(opp_v, opp_f, spec)
        assert qc.n_opposing_triangles_in_cylinder > 0
        assert qc.footprint_area_mm2 > 0.0
        assert qc.min_vertical_space_mm is not None and qc.mean_vertical_space_mm is not None
        assert qc.min_vertical_space_mm <= qc.mean_vertical_space_mm <= qc.max_vertical_space_mm
        assert 0.0 <= qc.opposing_plane_tilt_deg <= 90.0

        # SE(3) 1000 mm invariance on real opposing mesh
        R = _random_so3(1091 if jaw == "lower" else 1092)
        t_shift = np.array([600.0, -700.0, 387.2983346207417], dtype=np.float64)
        opp_v_se3 = (R @ opp_v.T).T + t_shift
        spec_se3 = dataclasses.replace(
            spec,
            platform_lps=tuple(float(x) for x in (R @ np.array(plat_lps) + t_shift)),
            occlusal_axis_lps=tuple(float(x) for x in (R @ occ_ax)),
        )
        qc_se3 = evaluate_inter_arch_restorative_space_qc(opp_v_se3, opp_f, spec_se3)
        assert qc_se3.status == qc.status
        assert abs(qc_se3.min_vertical_space_mm - qc.min_vertical_space_mm) < 1e-11
        assert abs(qc_se3.mean_vertical_space_mm - qc.mean_vertical_space_mm) < 1e-11
        assert abs(qc_se3.opposing_plane_tilt_deg - qc.opposing_plane_tilt_deg) < 1e-10

        diag = inter_arch_restorative_space_diagnostics([qc], case_tag=meta["case_id"], review_graph=g)
        assert diag["overall_status"] == qc.status
        assert diag["evidence_tier"] == "ESTIMATED" and diag["review_mode"] == "draft_ai"
        assert diag["requires_doctor_confirmation"] is True and diag["phi_free"] is True
        json.dumps(diag, allow_nan=False)

    assert _snapshot_review_graph(g) == snap_before


# ---------------------------------------------------------------------------
# Section H: Additional Geometric & Governance Boundary Tests
# ---------------------------------------------------------------------------

def test_15_exterior_tangent_touch_ignored_and_non_unit_occlusal_axis_normalized() -> None:
    # A flat plane whose edge merely grazes the cylinder at x == +4.0 (strictly x in [4.0, 12.0])
    # has zero interior overlap -> must report UNKNOWN (OPPOSING_ARCH_MISSING_IN_FOOTPRINT), not 90 deg tilt!
    v_tan, f_tan = _make_flat_plane_mesh(5.0, half_extent=4.0, cx=8.0, cy=0.0)  # x in [4.0, 12.0]
    qc_tan = evaluate_inter_arch_restorative_space_qc(
        v_tan, f_tan, _default_spec(prosthetic_cylinder_radius_mm=4.0)
    )
    assert qc_tan.status == "UNKNOWN" and qc_tan.n_opposing_triangles_in_cylinder == 0
    assert qc_tan.failure_reasons == ("OPPOSING_ARCH_MISSING_IN_FOOTPRINT",)

    # Non-unit occlusal axis (0, 0, 5.0) produces identical clearance and stores unit (0, 0, 1.0).
    v_p, f_p = _make_flat_plane_mesh(9.5)
    qc_u = evaluate_inter_arch_restorative_space_qc(v_p, f_p, _default_spec(occlusal_axis_lps=(0.0, 0.0, 1.0)))
    qc_5 = evaluate_inter_arch_restorative_space_qc(v_p, f_p, _default_spec(occlusal_axis_lps=(0.0, 0.0, 5.0)))
    assert qc_5 == qc_u
    assert qc_5.occlusal_axis_lps == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)


def test_16_mesh_topology_invalid_enum_and_closed_enum_coverage() -> None:
    assert OCCLUSAL_FAILURE_REASONS == frozenset(
        {
            "RESTORATIVE_SPACE_INSUFFICIENT",
            "RESTORATIVE_SPACE_EXCESSIVE",
            "OPPOSING_CONTACT_INTERFERENCE",
            "OPPOSING_ARCH_MISSING_IN_FOOTPRINT",
            "OPPOSING_PLANE_TILT_EXCEEDED",
            "MESH_TOPOLOGY_INVALID",
        }
    )
    qc_topo = InterArchRestorativeSpaceQC(
        site_id="Site-11.A",
        platform_lps=(0.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        prosthetic_cylinder_radius_mm=4.0,
        min_restorative_space_mm=7.0,
        max_restorative_space_mm=15.0,
        max_opposing_plane_tilt_deg=25.0,
        probe_max_height_mm=25.0,
        n_opposing_triangles_in_cylinder=0,
        footprint_area_mm2=0.0,
        min_vertical_space_mm=None,
        mean_vertical_space_mm=None,
        max_vertical_space_mm=None,
        opposing_plane_tilt_deg=None,
        status="FAIL",
        passed=False,
        failure_reasons=("MESH_TOPOLOGY_INVALID",),
    )
    diag = inter_arch_restorative_space_diagnostics([qc_topo], case_tag="Site-11.A")
    assert diag["overall_status"] == "FAIL" and diag["blocking_reasons"] == ["MESH_TOPOLOGY_INVALID"]
    json.dumps(diag, allow_nan=False)


def test_17_partial_disk_overlap_exact_circle_arc_extremum_and_area() -> None:
    # Half-plane covering u >= 0 inside disk R=4.0 with tilt 30 deg along +u:
    # h(u, v) = 10.0 + u * tan(30°), for u in [0, 4]:
    # Exact area = 0.5 * pi * 16 = 8*pi; exact min = 10.0 (at u=0); exact max = 10.0 + 4*tan(30°) (at arc point (4,0))!
    # Exact mean = 10.0 + (4*R / (3*pi)) * tan(30°)!
    r = 4.0
    tilt = 30.0
    slope = math.tan(math.radians(tilt))
    v_half, f_half = _make_flat_plane_mesh(10.0 + 5.0 * slope, half_extent=5.0, cx=5.0, cy=0.0, tilt_deg=tilt)
    qc = evaluate_inter_arch_restorative_space_qc(
        v_half,
        f_half,
        _default_spec(prosthetic_cylinder_radius_mm=r, max_opposing_plane_tilt_deg=35.0),
    )
    exp_area = 0.5 * math.pi * r * r
    exp_mean = 10.0 + (4.0 * r / (3.0 * math.pi)) * slope
    exp_max = 10.0 + r * slope
    assert qc.status == "PASS"
    assert qc.footprint_area_mm2 == pytest.approx(exp_area, abs=1e-11)
    assert qc.min_vertical_space_mm == pytest.approx(10.0, abs=1e-12)
    assert qc.mean_vertical_space_mm == pytest.approx(exp_mean, abs=1e-12)
    assert qc.max_vertical_space_mm == pytest.approx(exp_max, abs=1e-12)
    assert qc.opposing_plane_tilt_deg == pytest.approx(tilt, abs=1e-11)


# ---------------------------------------------------------------------------
# Section I: AUDIT-V2109 R2 Closure Regression Tests (P1-1..P3-1)
# ---------------------------------------------------------------------------

def _make_wall_quad(u_half: float, v0: float, dv: float, h_lo: float, h_hi: float) -> Tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [-u_half, v0, h_lo],
            [u_half, v0, h_lo],
            [u_half, v0 + dv, h_hi],
            [-u_half, v0 + dv, h_hi],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return verts, faces


def test_18_r2_p1_1_vertical_and_near_vertical_walls_se3_1000mm() -> None:
    # 1. Pure vertical wall (h=2..10 mm): MUST FAIL across 20/20 SE(3) 1000 mm poses (never UNKNOWN).
    v_wall, f_wall = _make_wall_quad(10.0, 0.0, 0.0, 2.0, 10.0)
    spec = _default_spec()
    qc_id = evaluate_inter_arch_restorative_space_qc(v_wall, f_wall, spec)
    assert qc_id.status == "FAIL" and qc_id.passed is False
    assert qc_id.min_vertical_space_mm == pytest.approx(2.0, abs=1e-12)
    assert qc_id.mean_vertical_space_mm == pytest.approx(6.0, abs=1e-12)
    assert qc_id.opposing_plane_tilt_deg == pytest.approx(90.0, abs=1e-12)
    assert qc_id.failure_reasons == ("RESTORATIVE_SPACE_INSUFFICIENT", "OPPOSING_PLANE_TILT_EXCEEDED")

    for trial in range(20):
        R = _random_so3(2100 + trial)
        rng = np.random.default_rng(3100 + trial)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        t_shift = d * 1000.0
        v_s = (R @ v_wall.T).T + t_shift
        spec_s = dataclasses.replace(
            spec,
            platform_lps=tuple(float(x) for x in t_shift),
            occlusal_axis_lps=tuple(float(x) for x in (R @ np.array([0.0, 0.0, 1.0]))),
        )
        qc_s = evaluate_inter_arch_restorative_space_qc(v_s, f_wall, spec_s)
        assert qc_s.status == "FAIL" and qc_s.passed is False
        assert qc_s.min_vertical_space_mm == pytest.approx(2.0, abs=1e-10)
        assert qc_s.opposing_plane_tilt_deg == pytest.approx(90.0, abs=1e-10)

    # 2. Penetrating vertical wall (h=-3..10 mm) + h=9 mm occlusal plane: MUST catch interference 20/20 SE(3) poses.
    v_pen, f_pen = _make_wall_quad(10.0, 0.0, 0.0, -3.0, 10.0)
    v_pl, f_pl = _make_flat_plane_mesh(9.0)
    v_comb = np.vstack([v_pen, v_pl])
    f_comb = np.vstack([f_pen, f_pl + len(v_pen)])
    for trial in range(20):
        R = _random_so3(4100 + trial)
        rng = np.random.default_rng(5100 + trial)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        t_shift = d * 1000.0
        v_s = (R @ v_comb.T).T + t_shift
        spec_s = dataclasses.replace(
            spec,
            platform_lps=tuple(float(x) for x in t_shift),
            occlusal_axis_lps=tuple(float(x) for x in (R @ np.array([0.0, 0.0, 1.0]))),
        )
        qc_c = evaluate_inter_arch_restorative_space_qc(v_s, f_comb, spec_s)
        assert qc_c.status == "FAIL" and qc_c.passed is False
        assert qc_c.min_vertical_space_mm == pytest.approx(-3.0, abs=1e-10)
        assert "OPPOSING_CONTACT_INTERFERENCE" in qc_c.failure_reasons
        assert "RESTORATIVE_SPACE_INSUFFICIENT" in qc_c.failure_reasons

    # 3. Near-vertical penetrating walls in the old det2 dead zone (dv in {1e-13, 2e-13, 4e-13}) at identity & SE(3).
    for dv in (1e-13, 2e-13, 4e-13):
        v_nv, f_nv = _make_wall_quad(10.0, 0.0, dv, -3.0, 10.0)
        qc_nv = evaluate_inter_arch_restorative_space_qc(v_nv, f_nv, spec)
        assert qc_nv.status == "FAIL" and qc_nv.passed is False
        assert qc_nv.min_vertical_space_mm == pytest.approx(-3.0, abs=1e-10)
        assert "OPPOSING_CONTACT_INTERFERENCE" in qc_nv.failure_reasons

        R = _random_so3(6100)
        t_shift = np.array([600.0, -700.0, 387.2983346207417], dtype=np.float64)
        qc_nv_se3 = evaluate_inter_arch_restorative_space_qc(
            (R @ v_nv.T).T + t_shift,
            f_nv,
            dataclasses.replace(
                spec,
                platform_lps=tuple(float(x) for x in t_shift),
                occlusal_axis_lps=tuple(float(x) for x in (R @ np.array([0.0, 0.0, 1.0]))),
            ),
        )
        assert qc_nv_se3.status == "FAIL"
        assert qc_nv_se3.min_vertical_space_mm == pytest.approx(-3.0, abs=1e-10)
        assert "OPPOSING_CONTACT_INTERFERENCE" in qc_nv_se3.failure_reasons

    # 4. Exterior tangent flat plane stays UNKNOWN across 20/20 SE(3) 1000 mm poses (zero false-positive wall catch).
    v_tan, f_tan = _make_flat_plane_mesh(5.0, half_extent=4.0, cx=8.0, cy=0.0)
    for trial in range(20):
        R = _random_so3(7100 + trial)
        t_shift = np.array([500.0 + trial, -600.0, 624.4997998398398], dtype=np.float64)
        qc_t = evaluate_inter_arch_restorative_space_qc(
            (R @ v_tan.T).T + t_shift,
            f_tan,
            dataclasses.replace(
                spec,
                platform_lps=tuple(float(x) for x in t_shift),
                occlusal_axis_lps=tuple(float(x) for x in (R @ np.array([0.0, 0.0, 1.0]))),
            ),
        )
        assert qc_t.status == "UNKNOWN" and qc_t.n_opposing_triangles_in_cylinder == 0


def test_19_r2_p1_2_phi_dicom_homoglyph_unicode_f06_and_clean_id_allowlist() -> None:
    r2_forbidden_payloads = [
        # Dotted & extra DICOM PS3.15
        "RequestedProcedureID-Q7",
        "AdmissionID-Q7",
        "O.t.h.e.r.P.a.t.i.e.n.t.N.a.m.e.s",
        "P.a.t.i.e.n.t.N.a.m.e",
        # Dotted / generic PHI
        "D.O.B=20000101",
        "M.R.N=88991",
        "C.C.C.D",
        "S.S.N",
        "S.D.T",
        "B.N",
        "MYFULLNAME=Alice",
        "MYNAME",
        "FirstName=Tran",
        "LastName=An",
        "Email:test",
        "Phone:1234",
        "Address:HCMC",
        # Vietnamese PHI (NFC & NFD)
        "Số điện thoại",
        unicodedata.normalize("NFD", "Số điện thoại"),
        "Địa chỉ",
        unicodedata.normalize("NFD", "Địa chỉ"),
        # Comma / Mn / Me / Mc digits & markers
        "1,2,3,4,5,6,7,8,9",
        "1\u030123456789",
        "1\u20dd23456789",
        "1\u090323456789",
        "D\u20ddO\u20ddB=2000",
        "H\u20ddU_850",
        "D\u20dd2",
        # Cyrillic / Greek / IPA homoglyphs
        "\u0420atientName",
        "pa\u03c4ient_id",
        "H\u03bfu\u03b7sfield",
        "850g\u03bd",
        "850\u0261v",
        "\u05012",
        # F06 bypasses
        "HUvalue850",
        "D5",
        "D-5",
        "D_5",
        "SITED5",
        "d.e.n.s.i.t.y",
        "c.o.r.t",
        "cort_850",
        "trabec_1",
        "mineral_1",
        "b.m.d",
        "bmd_1",
        "calibrated_1",
    ]

    v, f = _make_flat_plane_mesh(9.0)
    clean_qc = evaluate_inter_arch_restorative_space_qc(v, f, _default_spec(site_id="QUAD1"))
    for payload in r2_forbidden_payloads:
        with pytest.raises(OcclusalClearanceError) as exc1:
            _default_spec(site_id=payload)
        assert payload not in str(exc1.value)
        assert exc1.value.__cause__ is None

        with pytest.raises(OcclusalClearanceStepError) as exc2:
            inter_arch_restorative_space_diagnostics([clean_qc], case_tag=payload)
        assert payload not in str(exc2.value)
        assert exc2.value.__cause__ is None

    # Clean technical & Vietnamese IDs MUST ALL PASS (zero false positives).
    clean_allowlist = [
        "QUAD1",
        "QUAD_1",
        "QUAD-1",
        "CAD2",
        "MOD1",
        "END4",
        "ID_1",
        "IMP-46",
        "Site-11.A",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "adobe",
    ]
    for cid in clean_allowlist:
        qc_ok = evaluate_inter_arch_restorative_space_qc(v, f, _default_spec(site_id=cid))
        assert qc_ok.site_id == cid and qc_ok.status == "PASS"
        diag = inter_arch_restorative_space_diagnostics([qc_ok], case_tag=cid)
        assert diag["case_tag"] == cid and diag["overall_status"] == "PASS" and diag["phi_free"] is True


def test_20_r2_p2_1_self_intersecting_closed_crown_funnel_rejected() -> None:
    # Watertight positive-volume box [-5,5]^2 x [8,14] whose subdivided top center vertex is pulled
    # down to z=1.0 (piercing right through the bottom face z=8.0!). Must fail closed!
    v_funnel = np.array(
        [
            [-5.0, -5.0, 8.0],  # 0 bottom SW
            [5.0, -5.0, 8.0],   # 1 bottom SE
            [5.0, 5.0, 8.0],    # 2 bottom NE
            [-5.0, 5.0, 8.0],   # 3 bottom NW
            [-5.0, -5.0, 14.0], # 4 top SW
            [5.0, -5.0, 14.0],  # 5 top SE
            [5.0, 5.0, 14.0],   # 6 top NE
            [-5.0, 5.0, 14.0],  # 7 top NW
            [0.0, 0.0, 1.0],    # 8 top center funnel piercing below bottom z=8 to z=1!
        ],
        dtype=np.float64,
    )
    f_funnel = np.array(
        [
            # bottom (nz = -1)
            [0, 2, 1], [0, 3, 2],
            # top funnel (outward normal points +z / into funnel, pierces bottom!)
            [4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8],
            # sides (outward)
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    with pytest.raises(OcclusalClearanceError):
        evaluate_inter_arch_restorative_space_qc(v_funnel, f_funnel, _default_spec())

    # Also under SE(3) 1000 mm
    R = _random_so3(2020)
    t_shift = np.array([-400.0, 750.0, 526.7826876426369], dtype=np.float64)
    with pytest.raises(OcclusalClearanceError):
        evaluate_inter_arch_restorative_space_qc(
            (R @ v_funnel.T).T + t_shift,
            f_funnel,
            dataclasses.replace(
                _default_spec(),
                platform_lps=tuple(float(x) for x in t_shift),
                occlusal_axis_lps=tuple(float(x) for x in (R @ np.array([0.0, 0.0, 1.0]))),
            ),
        )

    # Valid non-self-intersecting closed opposing box still passes cleanly.
    v_ok, f_ok = _make_closed_box_mesh(-5.0, 5.0, -5.0, 5.0, 8.0, 14.0)
    qc_ok = evaluate_inter_arch_restorative_space_qc(v_ok, f_ok, _default_spec())
    assert qc_ok.status == "PASS" and qc_ok.min_vertical_space_mm == pytest.approx(8.0, abs=1e-12)


def test_21_r2_p2_2_strict_min_mean_max_and_zero_footprint_tilt_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    v, f = _make_flat_plane_mesh(9.0)
    base_qc = evaluate_inter_arch_restorative_space_qc(v, f, _default_spec())

    # 1. Forged min > mean by 5e-13 must fail BOTH .validate() and step mirror (even under monkeypatched .validate).
    with pytest.raises(OcclusalClearanceError):
        dataclasses.replace(base_qc, min_vertical_space_mm=9.0 + 5e-13, mean_vertical_space_mm=9.0, max_vertical_space_mm=9.0 + 1e-12)
    with pytest.raises(OcclusalClearanceError):
        dataclasses.replace(base_qc, min_vertical_space_mm=9.0, mean_vertical_space_mm=9.0 + 5e-13, max_vertical_space_mm=9.0)

    # 2. Forged n_tri=1, footprint_area_mm2=0.0, opposing_plane_tilt_deg=0.0, status="PASS" must fail.
    with pytest.raises(OcclusalClearanceError):
        dataclasses.replace(
            base_qc,
            n_opposing_triangles_in_cylinder=1,
            footprint_area_mm2=0.0,
            opposing_plane_tilt_deg=0.0,
            status="PASS",
            passed=True,
            failure_reasons=(),
        )

    # Monkeypatch InterArchRestorativeSpaceQC.validate to no-op and verify step mirror independently blocks both!
    forged_order = object.__new__(InterArchRestorativeSpaceQC)
    forged_order.__dict__.update(base_qc.__dict__)
    forged_order.__dict__["min_vertical_space_mm"] = 9.0 + 5e-13
    forged_order.__dict__["mean_vertical_space_mm"] = 9.0
    forged_order.__dict__["max_vertical_space_mm"] = 9.0 + 1e-12

    forged_fp0 = object.__new__(InterArchRestorativeSpaceQC)
    forged_fp0.__dict__.update(base_qc.__dict__)
    forged_fp0.__dict__["n_opposing_triangles_in_cylinder"] = 1
    forged_fp0.__dict__["footprint_area_mm2"] = 0.0
    forged_fp0.__dict__["opposing_plane_tilt_deg"] = 0.0

    monkeypatch.setattr(InterArchRestorativeSpaceQC, "validate", lambda self: None)
    with pytest.raises(OcclusalClearanceStepError):
        inter_arch_restorative_space_diagnostics([forged_order], case_tag="case")
    with pytest.raises(OcclusalClearanceStepError):
        inter_arch_restorative_space_diagnostics([forged_fp0], case_tag="case")


def test_22_r2_p2_3_huge_int_10_pow_400_in_opposing_faces_raises_domain_error() -> None:
    v, _ = _make_flat_plane_mesh(9.0)
    spec = _default_spec()

    # Python list with 10**400 -> OcclusalClearanceError (never raw OverflowError).
    with pytest.raises(OcclusalClearanceError):
        evaluate_inter_arch_restorative_space_qc(v, [[0, 1, 10**400]], spec)

    # Object ndarray with 10**400 -> OcclusalClearanceError (never raw OverflowError).
    f_obj = np.empty((1, 3), dtype=object)
    f_obj[0, 0] = 0
    f_obj[0, 1] = 1
    f_obj[0, 2] = 10**400
    with pytest.raises(OcclusalClearanceError):
        evaluate_inter_arch_restorative_space_qc(v, f_obj, spec)

    # uint64 overflow past int64 max -> OcclusalClearanceError (never wraps negative).
    f_u64 = np.array([[0, 1, 2**63]], dtype=np.uint64)
    with pytest.raises(OcclusalClearanceError):
        evaluate_inter_arch_restorative_space_qc(v, f_u64, spec)


def test_23_r2_p3_1_steep_near_vertical_long_wall_exact_mean_no_cancellation() -> None:
    # Steep near-vertical long wall (dv=1e-10, h=2..10): exact analytical mean inside disk R=4 is 6.000 mm!
    spec = _default_spec()
    for v0 in (0.0, 1.0):
        v_steep, f_steep = _make_wall_quad(10.0, v0, 1e-10, 2.0, 10.0)
        qc = evaluate_inter_arch_restorative_space_qc(v_steep, f_steep, spec)
        assert qc.status == "FAIL"
        assert qc.min_vertical_space_mm == pytest.approx(2.0, abs=1e-9)
        assert qc.mean_vertical_space_mm == pytest.approx(6.0, abs=1e-6)
        assert qc.max_vertical_space_mm == pytest.approx(10.0, abs=1e-9)
        assert qc.opposing_plane_tilt_deg == pytest.approx(90.0, abs=1e-5)

        # Pure SO(3) rotation (input float64 ULP at ||x||~14 is ~2e-15 -> ~2e-5 relative on dv=1e-10).
        R = _random_so3(8888 if v0 == 0.0 else 8889)
        qc_rot = evaluate_inter_arch_restorative_space_qc(
            (R @ v_steep.T).T,
            f_steep,
            dataclasses.replace(
                spec,
                occlusal_axis_lps=tuple(float(x) for x in (R @ np.array([0.0, 0.0, 1.0]))),
            ),
        )
        assert qc_rot.status == "FAIL"
        assert qc_rot.min_vertical_space_mm == pytest.approx(2.0, abs=1e-9)
        assert qc_rot.mean_vertical_space_mm == pytest.approx(6.0, abs=1e-4)
        assert qc_rot.max_vertical_space_mm == pytest.approx(10.0, abs=1e-9)

        # SE(3) 1000 mm (IEEE-754 ULP of 1000 + 1e-10 is ~2.3e-13, ~0.2% input quantization on dv):
        # still stays within 5e-3 of 6.000 (vs old sector cancellation drifting to 4.667).
        t_shift = np.array([300.0, -800.0, 519.6152422706632], dtype=np.float64)
        qc_se3 = evaluate_inter_arch_restorative_space_qc(
            (R @ v_steep.T).T + t_shift,
            f_steep,
            dataclasses.replace(
                spec,
                platform_lps=tuple(float(x) for x in t_shift),
                occlusal_axis_lps=tuple(float(x) for x in (R @ np.array([0.0, 0.0, 1.0]))),
            ),
        )
        assert qc_se3.status == "FAIL"
        assert qc_se3.min_vertical_space_mm == pytest.approx(2.0, abs=1e-7)
        assert qc_se3.mean_vertical_space_mm == pytest.approx(6.0, abs=5e-3)
        assert qc_se3.max_vertical_space_mm == pytest.approx(10.0, abs=1e-7)
