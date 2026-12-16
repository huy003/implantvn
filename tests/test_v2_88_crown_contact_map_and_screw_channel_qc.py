"""Wave 12 V2-88 tests: BSP-M7 Prosthetic Contact Map + Screw-Channel Emergence QC.

Covers:
1. ``ivn.crown_eval.compute_prosthetic_contact_map`` & ``ProstheticContactMap``:
   - Exact point-to-triangle surface distance vs vertex-only NN edge case on large triangles.
   - Penetration vs open gap area accuracy (analytic linear triangle integration).
   - Strict caller-provided bands & penetration tolerance (zero hardcoded clinical defaults).
   - Omitted contexts (``UNKNOWN`` vs ``PASS`` vs ``FAIL``) and read-only distance arrays.
   - ``SE(3)`` invariance at ``||t|| = 1000 mm`` + random ``SO(3)`` (closed & open surfaces).
   - Fail-closed rejection of ``bool``/``np.bool_``/``NaN``/``Inf``/inverted bands/bad meshes.
2. ``ivn.crown_axis.evaluate_screw_channel_emergence`` & ``ScrewChannelEmergenceQC``:
   - Exact Möller-Trumbore ray exit & radial wall thickness on solid & hollow crown boxes/cylinders.
   - Lateral wall perforation flagging (``lateral_wall_perforation=True``, ``status="FAIL"``).
   - Angulated & facially offset emergence classification (``occlusal_cingulum`` vs ``facial_incisal_risk``).
   - ``SE(3)`` invariance at ``||t|| = 1000 mm`` + random ``SO(3)`` (solid & hollow crowns).
   - Fail-closed (``CrownAxisError``, subclass of both ``CrownError`` & ``ValueError``) on ray miss,
     non-positive radius/thresholds, zero/collinear axes, ``bool``/``np.bool_``/``NaN``/``Inf``/bad meshes.
3. ``ImplantVNLib.logic.prosthetic_step.prosthetic_contact_and_channel_qc``:
   - PHI-free allowlist JSON payload (``allow_nan=False``), ``ESTIMATED``/``draft_ai``,
     ``requires_doctor_confirmation=True``, ``ReviewGraph`` immutability.
   - Fail-closed rejection of ``EvilStr`` subclasses, ``bool``/``np.bool_``, ``NaN``/``Inf``, wrong types.
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_EXT = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(REPO_ROOT), str(SLICER_EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn  # noqa: E402
from ivn.crown import CrownError, VirtualCrownSpec, generate_virtual_crown  # noqa: E402
from ivn.crown_axis import (  # noqa: E402
    CrownAxisError,
    ScrewChannelEmergenceQC,
    evaluate_screw_channel_emergence,
)
from ivn.crown_eval import (  # noqa: E402
    CrownEvalError,
    ProstheticContactMap,
    compute_prosthetic_contact_map,
)
from ivn.crown_tibase import (  # noqa: E402
    CrownTiBaseResult,
    build_crown_on_tibase,
    load_crown_tibase_params,
)
from ivn.review import ReviewGraph  # noqa: E402

import ImplantVNLib  # noqa: E402
from ImplantVNLib.logic.prosthetic_step import (  # noqa: E402
    ProstheticStepError,
    prosthetic_contact_and_channel_qc,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate  # noqa: E402


# ---------------------------------------------------------------------------
# Adversarial str subclasses (mirroring V2-79 EvilStr probes)
# ---------------------------------------------------------------------------


class EvilStr(str):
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
        raise RuntimeError("EvilStr.__str__ must never execute")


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


# ---------------------------------------------------------------------------
# Analytic mesh & SE(3) helpers
# ---------------------------------------------------------------------------


def make_box(low: tuple[float, float, float], high: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = low
    x1, y1, z1 = high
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
            [0, 2, 1],
            [0, 3, 2],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
            [4, 5, 6],
            [4, 6, 7],
        ],
        dtype=np.int64,
    )
    return v, f


def make_cylinder(radius: float, z0: float, z1: float, sides: int = 64) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    bot_ring = np.column_stack([radius * np.cos(ang), radius * np.sin(ang), np.full(sides, z0)])
    top_ring = np.column_stack([radius * np.cos(ang), radius * np.sin(ang), np.full(sides, z1)])
    bot_center = np.array([[0.0, 0.0, z0]])
    top_center = np.array([[0.0, 0.0, z1]])
    v = np.vstack([bot_ring, top_ring, bot_center, top_center])
    bot_c = 2 * sides
    top_c = 2 * sides + 1
    faces = []
    for k in range(sides):
        kn = (k + 1) % sides
        b0, b1 = k, kn
        t0, t1 = sides + k, sides + kn
        faces.append([b0, b1, t1])
        faces.append([b0, t1, t0])
        faces.append([bot_c, b1, b0])
        faces.append([top_c, t0, t1])
    return v, np.asarray(faces, dtype=np.int64)


def make_hollow_box(
    outer_half_xy: float,
    inner_half_xy: float,
    z0: float,
    z_cavity_top: float,
    z_outer_top: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Watertight genus-0 hollow box crown: outer shell + open-bottom inner cavity + annular bottom."""
    o = outer_half_xy
    i = inner_half_xy
    # 0..3 outer bottom, 4..7 outer top, 8..11 inner bottom, 12..15 inner roof
    v = np.array(
        [
            [-o, -o, z0],
            [o, -o, z0],
            [o, o, z0],
            [-o, o, z0],
            [-o, -o, z_outer_top],
            [o, -o, z_outer_top],
            [o, o, z_outer_top],
            [-o, o, z_outer_top],
            [-i, -i, z0],
            [i, -i, z0],
            [i, i, z0],
            [-i, i, z0],
            [-i, -i, z_cavity_top],
            [i, -i, z_cavity_top],
            [i, i, z_cavity_top],
            [-i, i, z_cavity_top],
        ],
        dtype=np.float64,
    )
    faces = [
        # Outer top (+z)
        [4, 5, 6],
        [4, 6, 7],
        # Inner cavity roof (-z, pointing down into cavity)
        [12, 14, 13],
        [12, 15, 14],
    ]
    for k in range(4):
        kn = (k + 1) % 4
        # Outer lateral walls (outward)
        faces.append([k, kn, 4 + kn])
        faces.append([k, 4 + kn, 4 + k])
        # Inner lateral walls (inward toward axis)
        faces.append([8 + k, 12 + kn, 8 + kn])
        faces.append([8 + k, 12 + k, 12 + kn])
        # Annular bottom ring at z0 (-z)
        faces.append([k, 8 + kn, kn])
        faces.append([k, 8 + k, 8 + kn])
    return v, np.asarray(faces, dtype=np.int64)


def make_hollow_cylinder(
    r_outer: float,
    r_inner: float,
    z0: float,
    z_cavity_top: float,
    z_outer_top: float,
    sides: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Watertight genus-0 hollow cylinder crown with inner axial cavity."""
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    cos_a, sin_a = np.cos(ang), np.sin(ang)
    ob = np.column_stack([r_outer * cos_a, r_outer * sin_a, np.full(sides, z0)])
    ot = np.column_stack([r_outer * cos_a, r_outer * sin_a, np.full(sides, z_outer_top)])
    ib = np.column_stack([r_inner * cos_a, r_inner * sin_a, np.full(sides, z0)])
    it = np.column_stack([r_inner * cos_a, r_inner * sin_a, np.full(sides, z_cavity_top)])
    top_c = np.array([[0.0, 0.0, z_outer_top]])
    cav_c = np.array([[0.0, 0.0, z_cavity_top]])
    v = np.vstack([ob, ot, ib, it, top_c, cav_c])
    idx_top_c = 4 * sides
    idx_cav_c = 4 * sides + 1
    faces = []
    for k in range(sides):
        kn = (k + 1) % sides
        # Outer lateral
        faces.append([k, kn, sides + kn])
        faces.append([k, sides + kn, sides + k])
        # Outer top cap (+z)
        faces.append([idx_top_c, sides + k, sides + kn])
        # Inner lateral (normals pointing inward)
        faces.append([2 * sides + k, 3 * sides + kn, 2 * sides + kn])
        faces.append([2 * sides + k, 3 * sides + k, 3 * sides + kn])
        # Inner cavity roof (-z)
        faces.append([idx_cav_c, 3 * sides + kn, 3 * sides + k])
        # Bottom annular ring (-z)
        faces.append([k, 2 * sides + kn, kn])
        faces.append([k, 2 * sides + k, 2 * sides + kn])
    return v, np.asarray(faces, dtype=np.int64)


def make_large_plane(z: float, half_span: float = 50.0, normal_down: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Two huge triangles at height z; vertices are far (~70 mm) from origin."""
    s = half_span
    v = np.array([[-s, -s, z], [s, -s, z], [s, s, z], [-s, s, z]], dtype=np.float64)
    if normal_down:
        f = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
    else:
        f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return v, f


def random_se3_1000mm(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    t_dir = rng.standard_normal(3)
    t = 1000.0 * t_dir / np.linalg.norm(t_dir)
    return q, t


def transform_mesh(
    mesh: tuple[np.ndarray, np.ndarray], rot: np.ndarray, trans: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    v, f = mesh
    return (v @ rot.T) + trans[None, :], f.copy()


# ===========================================================================
# 0. Worktree Import Hygiene
# ===========================================================================


def test_01_worktree_imports_resolve_inside_v2_88() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(REPO_ROOT)


# ===========================================================================
# 1. compute_prosthetic_contact_map (ivn/crown_eval.py)
# ===========================================================================


def test_02_contact_map_exact_point_to_triangle_vs_vertex_only_large_plane_gap() -> None:
    crown = make_box((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
    antag = make_large_plane(z=2.12, half_span=50.0, normal_down=True)
    # Vertex-only NN from top crown vertices to antag vertices would be > 69 mm!
    vertex_nn = float(np.min(np.linalg.norm(crown[0][:, None, :] - antag[0][None, :, :], axis=2)))
    assert vertex_nn > 69.0

    res = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.25),
        interproximal_contact_band_mm=(0.0, 0.20),
    )
    assert isinstance(res, ProstheticContactMap)
    assert res.min_occlusal_clearance_mm == pytest.approx(0.12, abs=1e-12)
    assert res.occlusal_penetration_area_mm2 == pytest.approx(0.0, abs=1e-12)
    # Top face (4 mm^2) + 4 side strips of width 2 mm * height (0.25 - 0.12) = 1.04 mm^2
    assert res.occlusal_contact_area_mm2 == pytest.approx(4.0 + 4.0 * 2.0 * 0.13, abs=1e-12)
    assert res.occlusal_status == "PASS"
    assert res.mesial_status == "UNKNOWN"
    assert res.distal_status == "UNKNOWN"
    assert res.status == "PASS"
    assert res.min_mesial_clearance_mm is None
    assert res.min_distal_clearance_mm is None
    assert res.occlusal_signed_distances_mm is not None
    assert res.occlusal_unsigned_distances_mm is not None
    assert not res.occlusal_signed_distances_mm.flags.writeable
    assert not res.occlusal_unsigned_distances_mm.flags.writeable


def test_03_contact_map_large_open_plane_penetration_sign_and_area() -> None:
    crown = make_box((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
    antag = make_large_plane(z=1.85, half_span=50.0, normal_down=True)
    res = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.25),
        interproximal_contact_band_mm=(0.0, 0.20),
        penetration_tol_mm=0.0,
    )
    assert res.min_occlusal_clearance_mm == pytest.approx(-0.15, abs=1e-12)
    # Top face (4 mm^2) + 4 side strips (4 * 2.0 * 0.15 = 1.2 mm^2)
    assert res.occlusal_penetration_area_mm2 == pytest.approx(5.2, abs=1e-12)
    # Contact band [0.0, 0.25] sits on 4 side strips of height 0.25 -> 4 * 2 * 0.25 = 2.0 mm^2
    assert res.occlusal_contact_area_mm2 == pytest.approx(2.0, abs=1e-12)
    assert res.occlusal_status == "FAIL"
    assert res.status == "FAIL"


def test_04_contact_map_open_dihedral_pseudonormal_on_shared_edge() -> None:
    # V-shaped open antagonist with shared ridge edge along x=0, z=2.0 (normals pointing down/outward)
    v_ant = np.array(
        [
            [0.0, -5.0, 2.0],
            [0.0, 5.0, 2.0],
            [-5.0, -5.0, 7.0],
            [-5.0, 5.0, 7.0],
            [5.0, -5.0, 7.0],
            [5.0, 5.0, 7.0],
        ],
        dtype=np.float64,
    )
    f_ant = np.array(
        [
            [0, 2, 1],
            [1, 2, 3],
            [0, 1, 4],
            [1, 5, 4],
        ],
        dtype=np.int64,
    )
    # Crown vertex at (0, 0, 1.8) directly below shared ridge edge at (0, 0, 2.0) -> exact gap +0.2
    crown_gap = (
        np.array([[0.0, 0.0, 1.8], [-0.5, -0.5, 0.8], [0.5, -0.5, 0.8], [0.0, 0.5, 0.8]], dtype=np.float64),
        np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int64),
    )
    res_gap = compute_prosthetic_contact_map(
        crown_gap,
        antagonist_mesh=(v_ant, f_ant),
        occlusal_contact_band_mm=(0.0, 0.3),
        interproximal_contact_band_mm=(0.0, 0.2),
    )
    assert res_gap.min_occlusal_clearance_mm == pytest.approx(0.2, abs=1e-12)
    assert res_gap.occlusal_penetration_area_mm2 == pytest.approx(0.0, abs=1e-12)
    assert res_gap.status == "PASS"

    # Crown top vertex at (0, 0, 2.3) penetrates 0.3 mm above V-apex; perpendicular dist to 45 deg wall is 0.3/sqrt(2)
    crown_pen = (
        np.array([[0.0, 0.0, 2.3], [-0.5, -0.5, 1.0], [0.5, -0.5, 1.0], [0.0, 0.5, 1.0]], dtype=np.float64),
        np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int64),
    )
    res_pen = compute_prosthetic_contact_map(
        crown_pen,
        antagonist_mesh=(v_ant, f_ant),
        occlusal_contact_band_mm=(0.0, 0.3),
        interproximal_contact_band_mm=(0.0, 0.2),
    )
    assert res_pen.min_occlusal_clearance_mm == pytest.approx(-0.3 / math.sqrt(2.0), abs=1e-12)
    assert res_pen.occlusal_penetration_area_mm2 is not None and res_pen.occlusal_penetration_area_mm2 > 0.0
    assert res_pen.status == "FAIL"


def test_05_contact_map_closed_penetration_exact_area_accuracy() -> None:
    crown = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    # Wider closed antagonist enclosing the top 0.2 mm of crown so all 4 top vertices are strictly inside
    antag = make_box((-1.0, -1.0, 1.8), (3.0, 3.0, 4.0))
    res = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.2),
        interproximal_contact_band_mm=(0.0, 0.2),
        penetration_tol_mm=0.0,
    )
    assert res.min_occlusal_clearance_mm == pytest.approx(-0.2, abs=1e-12)
    # Exact analytical penetrating surface area: top 4.0 + 4 sides * (2.0 * 0.2) = 5.6 mm^2
    assert res.occlusal_penetration_area_mm2 == pytest.approx(5.6, abs=1e-12)
    # Exact contact band [0.0, 0.2]: 4 sides * (2.0 * 0.2) = 1.6 mm^2
    assert res.occlusal_contact_area_mm2 == pytest.approx(1.6, abs=1e-12)
    assert res.status == "FAIL"


def test_06_contact_map_exact_touch_zero_penetration_and_band_area() -> None:
    crown = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    antag = make_box((0.0, 0.0, 2.0), (2.0, 2.0, 4.0))
    res = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.2),
        interproximal_contact_band_mm=(0.0, 0.2),
        penetration_tol_mm=0.0,
    )
    assert res.min_occlusal_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert res.occlusal_penetration_area_mm2 == pytest.approx(0.0, abs=1e-12)
    assert res.occlusal_contact_area_mm2 == pytest.approx(5.6, abs=1e-12)
    assert res.occlusal_status == "PASS"
    assert res.status == "PASS"


def test_07_contact_map_caller_bands_only_zero_hardcoded_defaults() -> None:
    crown = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    antag = make_box((0.0, 0.0, 2.6), (2.0, 2.0, 4.6))
    r_fail = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.25),
        interproximal_contact_band_mm=(0.0, 0.25),
    )
    assert r_fail.min_occlusal_clearance_mm == pytest.approx(0.6, abs=1e-12)
    assert r_fail.occlusal_contact_area_mm2 == pytest.approx(0.0, abs=1e-12)
    assert r_fail.occlusal_status == "FAIL"
    assert r_fail.status == "FAIL"

    # Shifting caller band to (0.5, 0.8) flips exact same geometry to PASS
    r_pass = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.5, 0.8),
        interproximal_contact_band_mm=(0.0, 0.25),
    )
    assert r_pass.occlusal_status == "PASS"
    assert r_pass.status == "PASS"
    assert r_pass.occlusal_contact_area_mm2 is not None and r_pass.occlusal_contact_area_mm2 > 4.0


def test_08_contact_map_penetration_tolerance_semantics() -> None:
    crown = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    antag = make_box((-1.0, -1.0, 1.96), (3.0, 3.0, 4.0))
    r_strict = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(-0.05, 0.15),
        interproximal_contact_band_mm=(0.0, 0.20),
        penetration_tol_mm=0.0,
    )
    assert r_strict.min_occlusal_clearance_mm == pytest.approx(-0.04, abs=1e-12)
    assert r_strict.occlusal_penetration_area_mm2 is not None and r_strict.occlusal_penetration_area_mm2 > 4.0
    assert r_strict.status == "FAIL"

    r_tol = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(-0.05, 0.15),
        interproximal_contact_band_mm=(0.0, 0.20),
        penetration_tol_mm=0.05,
    )
    assert r_tol.min_occlusal_clearance_mm == pytest.approx(-0.04, abs=1e-12)
    assert r_tol.occlusal_penetration_area_mm2 == pytest.approx(0.0, abs=1e-12)
    assert r_tol.status == "PASS"


def test_09_contact_map_omitted_unknown_and_three_context_aggregation() -> None:
    crown = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    r_unk = compute_prosthetic_contact_map(
        crown,
        occlusal_contact_band_mm=(0.0, 0.2),
        interproximal_contact_band_mm=(0.0, 0.2),
    )
    assert r_unk.status == "UNKNOWN"
    assert r_unk.occlusal_status == "UNKNOWN"
    assert r_unk.mesial_status == "UNKNOWN"
    assert r_unk.distal_status == "UNKNOWN"
    assert r_unk.min_occlusal_clearance_mm is None
    assert r_unk.occlusal_penetration_area_mm2 is None
    assert r_unk.occlusal_contact_area_mm2 is None
    assert r_unk.min_mesial_clearance_mm is None
    assert r_unk.min_distal_clearance_mm is None
    assert r_unk.occlusal_signed_distances_mm is None

    antag = make_box((0.0, 0.0, 2.1), (2.0, 2.0, 4.0))
    mesial_ok = make_box((-2.1, 0.0, 0.0), (-0.1, 2.0, 2.0))
    distal_ok = make_box((2.15, 0.0, 0.0), (4.15, 2.0, 2.0))
    r_all_ok = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        mesial_mesh=mesial_ok,
        distal_mesh=distal_ok,
        occlusal_contact_band_mm=(0.0, 0.2),
        interproximal_contact_band_mm=(0.0, 0.2),
    )
    assert r_all_ok.status == "PASS"
    assert r_all_ok.min_occlusal_clearance_mm == pytest.approx(0.1, abs=1e-12)
    assert r_all_ok.min_mesial_clearance_mm == pytest.approx(0.1, abs=1e-12)
    assert r_all_ok.min_distal_clearance_mm == pytest.approx(0.15, abs=1e-12)

    mesial_pen = make_box((-1.9, -1.0, -1.0), (0.1, 3.0, 3.0))
    r_mes_fail = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        mesial_mesh=mesial_pen,
        distal_mesh=distal_ok,
        occlusal_contact_band_mm=(0.0, 0.2),
        interproximal_contact_band_mm=(0.0, 0.2),
    )
    assert r_mes_fail.occlusal_status == "PASS"
    assert r_mes_fail.mesial_status == "FAIL"
    assert r_mes_fail.distal_status == "PASS"
    assert r_mes_fail.status == "FAIL"
    assert r_mes_fail.min_mesial_clearance_mm == pytest.approx(-0.1, abs=1e-12)


@pytest.mark.parametrize("seed", [7, 42, 2026])
def test_10_contact_map_se3_1000mm_invariance_closed_meshes(seed: int) -> None:
    crown = make_box((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
    antag = make_box((-2.0, -2.0, 1.88), (2.0, 2.0, 4.0))
    mesial = make_box((-3.12, -1.0, 0.0), (-1.12, 1.0, 2.0))
    distal = make_box((1.08, -1.0, 0.0), (3.08, 1.0, 2.0))

    base = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        mesial_mesh=mesial,
        distal_mesh=distal,
        occlusal_contact_band_mm=(0.0, 0.2),
        interproximal_contact_band_mm=(0.0, 0.2),
        penetration_tol_mm=0.0,
    )
    assert base.min_occlusal_clearance_mm == pytest.approx(-0.12, abs=1e-12)
    assert base.occlusal_penetration_area_mm2 == pytest.approx(4.0 + 4.0 * 2.0 * 0.12, abs=1e-12)
    assert base.status == "FAIL"
    rot, trans = random_se3_1000mm(seed)
    moved = compute_prosthetic_contact_map(
        transform_mesh(crown, rot, trans),
        antagonist_mesh=transform_mesh(antag, rot, trans),
        mesial_mesh=transform_mesh(mesial, rot, trans),
        distal_mesh=transform_mesh(distal, rot, trans),
        occlusal_contact_band_mm=(0.0, 0.2),
        interproximal_contact_band_mm=(0.0, 0.2),
        penetration_tol_mm=0.0,
    )
    assert moved.status == base.status
    assert moved.occlusal_status == base.occlusal_status
    assert moved.mesial_status == base.mesial_status
    assert moved.distal_status == base.distal_status
    assert moved.min_occlusal_clearance_mm == pytest.approx(base.min_occlusal_clearance_mm, abs=1e-10)
    assert moved.occlusal_penetration_area_mm2 == pytest.approx(base.occlusal_penetration_area_mm2, abs=1e-10)
    assert moved.occlusal_contact_area_mm2 == pytest.approx(base.occlusal_contact_area_mm2, abs=1e-10)
    assert moved.min_mesial_clearance_mm == pytest.approx(base.min_mesial_clearance_mm, abs=1e-10)
    assert moved.min_distal_clearance_mm == pytest.approx(base.min_distal_clearance_mm, abs=1e-10)
    np.testing.assert_allclose(moved.occlusal_signed_distances_mm, base.occlusal_signed_distances_mm, atol=1e-10)
    np.testing.assert_allclose(moved.mesial_signed_distances_mm, base.mesial_signed_distances_mm, atol=1e-10)
    np.testing.assert_allclose(moved.distal_signed_distances_mm, base.distal_signed_distances_mm, atol=1e-10)


def test_11_contact_map_se3_1000mm_invariance_open_antagonist() -> None:
    crown = make_box((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
    antag = make_large_plane(z=2.14, half_span=40.0, normal_down=True)
    base = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.25),
        interproximal_contact_band_mm=(0.0, 0.25),
    )
    rot, trans = random_se3_1000mm(99)
    moved = compute_prosthetic_contact_map(
        transform_mesh(crown, rot, trans),
        antagonist_mesh=transform_mesh(antag, rot, trans),
        occlusal_contact_band_mm=(0.0, 0.25),
        interproximal_contact_band_mm=(0.0, 0.25),
    )
    assert moved.status == base.status
    assert moved.min_occlusal_clearance_mm == pytest.approx(base.min_occlusal_clearance_mm, abs=1e-10)
    assert moved.occlusal_contact_area_mm2 == pytest.approx(base.occlusal_contact_area_mm2, abs=1e-10)
    np.testing.assert_allclose(moved.occlusal_signed_distances_mm, base.occlusal_signed_distances_mm, atol=1e-10)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        dict(occlusal_contact_band_mm=(0.3, 0.1), interproximal_contact_band_mm=(0.0, 0.2)),
        dict(occlusal_contact_band_mm=(0.0, 0.2), interproximal_contact_band_mm=(0.5, 0.1)),
        dict(occlusal_contact_band_mm=(float("nan"), 0.2), interproximal_contact_band_mm=(0.0, 0.2)),
        dict(occlusal_contact_band_mm=(0.0, float("inf")), interproximal_contact_band_mm=(0.0, 0.2)),
        dict(occlusal_contact_band_mm=(False, 0.2), interproximal_contact_band_mm=(0.0, 0.2)),
        dict(occlusal_contact_band_mm=(0.0, np.bool_(True)), interproximal_contact_band_mm=(0.0, 0.2)),
        dict(occlusal_contact_band_mm=(0.0, 0.2), interproximal_contact_band_mm=(0.0, 0.2), penetration_tol_mm=-0.01),
        dict(occlusal_contact_band_mm=(0.0, 0.2), interproximal_contact_band_mm=(0.0, 0.2), penetration_tol_mm=True),
        dict(occlusal_contact_band_mm=(0.0, 0.2), interproximal_contact_band_mm=(0.0, 0.2), penetration_tol_mm=np.bool_(False)),
        dict(occlusal_contact_band_mm=(0.0, 0.2), interproximal_contact_band_mm=(0.0, 0.2), penetration_tol_mm=float("nan")),
        dict(occlusal_contact_band_mm="0.0,0.2", interproximal_contact_band_mm=(0.0, 0.2)),
    ],
)
def test_12_contact_map_rejects_invalid_bands_and_penetration_tol(bad_kwargs: dict[str, Any]) -> None:
    crown = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map(crown, **bad_kwargs)


def test_13_contact_map_rejects_bad_meshes_bool_nan_degenerate_inward() -> None:
    v, f = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    kw = dict(occlusal_contact_band_mm=(0.0, 0.2), interproximal_contact_band_mm=(0.0, 0.2))

    # NaN vertex
    v_nan = v.copy()
    v_nan[0, 0] = np.nan
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map((v_nan, f), **kw)

    # Inf vertex in antagonist
    v_inf = v.copy()
    v_inf[1, 2] = np.inf
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map((v, f), antagonist_mesh=(v_inf, f), **kw)

    # Nested Python bool in vertices
    v_bool = v.tolist()
    v_bool[0][0] = True
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map((v_bool, f), **kw)

    # np.bool_ in faces
    f_bool = f.astype(object)
    f_bool[0, 0] = np.bool_(False)
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map((v, f_bool), **kw)

    # Empty mesh
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map((np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)), **kw)

    # Degenerate zero-area triangle
    v_deg = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    f_deg = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map((v_deg, f_deg), **kw)

    # Inward-normal closed box
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map((v, f[:, ::-1]), **kw)


def test_14_contact_map_accepts_closed_tibase_and_rejects_open_tibase() -> None:
    v, f = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    antag = make_box((0.0, 0.0, 2.1), (2.0, 2.0, 4.0))
    tb_ok = CrownTiBaseResult(
        vertices_lps=v,
        faces=f,
        backend="sdf",
        iso_method="marching_tets",
        spacing_mm=0.2,
        n_components=1,
        closed=True,
        euler=2,
        volume_mm3=8.0,
        crown_volume_mm3=8.0,
        removed_by_channel_mm3=0.0,
        chimney={},
        ops=(),
        verification={},
        warnings=(),
        timings_s={},
    )
    res = compute_prosthetic_contact_map(
        tb_ok,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.2),
        interproximal_contact_band_mm=(0.0, 0.2),
    )
    assert res.status == "PASS"
    assert res.min_occlusal_clearance_mm == pytest.approx(0.1, abs=1e-12)

    tb_bad = replace(tb_ok, closed=False)
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map(
            tb_bad,
            antagonist_mesh=antag,
            occlusal_contact_band_mm=(0.0, 0.2),
            interproximal_contact_band_mm=(0.0, 0.2),
        )


# ===========================================================================
# 2. evaluate_screw_channel_emergence (ivn/crown_axis.py)
# ===========================================================================


def test_15_screw_channel_solid_box_exact_exit_and_wall_thickness() -> None:
    # Centered ray hits exact shared diagonal edge of top face at (0, 0, 8)
    crown = make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    qc = evaluate_screw_channel_emergence(
        crown,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert isinstance(qc, ScrewChannelEmergenceQC)
    assert qc.exit_point_lps == pytest.approx((0.0, 0.0, 8.0), abs=1e-12)
    assert qc.ray_exit_distance_mm == pytest.approx(8.0, abs=1e-12)
    assert qc.angulation_deg == pytest.approx(0.0, abs=1e-12)
    # Must measure face midpoint radial clearance 4.0 mm, NOT corner vertex sqrt(32) = 5.657 mm
    assert qc.outer_radial_clearance_mm == pytest.approx(4.0, abs=1e-12)
    assert qc.min_wall_thickness_mm == pytest.approx(2.8, abs=1e-12)
    assert qc.lateral_wall_perforation is False
    assert qc.angulation_ok is True
    assert qc.wall_thickness_ok is True
    assert qc.emergence_zone == "occlusal_cingulum"
    assert qc.buccal_exit_offset_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.status == "PASS"


def test_16_screw_channel_solid_cylinder_exact_exit_and_apothem_wall() -> None:
    sides = 64
    crown = make_cylinder(radius=4.0, z0=0.0, z1=8.0, sides=sides)
    expected_r = 4.0 * math.cos(math.pi / sides)
    qc = evaluate_screw_channel_emergence(
        crown,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=15.0,
        min_wall_thickness_mm=1.0,
    )
    assert qc.exit_point_lps == pytest.approx((0.0, 0.0, 8.0), abs=1e-12)
    assert qc.outer_radial_clearance_mm == pytest.approx(expected_r, abs=1e-12)
    assert qc.min_wall_thickness_mm == pytest.approx(expected_r - 1.2, abs=1e-12)
    assert qc.buccal_exit_offset_mm is None
    assert qc.emergence_zone == "occlusal_cingulum"
    assert qc.status == "PASS"


def test_17_screw_channel_hollow_box_cavity_wall_vs_channel_cut() -> None:
    # Outer [-4, 4]^2 x [0, 8], inner cavity [-2.5, 2.5]^2 x [0, 6] -> shell wall = 1.5 mm
    hollow = make_hollow_box(outer_half_xy=4.0, inner_half_xy=2.5, z0=0.0, z_cavity_top=6.0, z_outer_top=8.0)

    # Small channel R=1.0 inside cavity R=2.5 -> limiting wall is cavity shell wall 1.5 mm
    qc_small = evaluate_screw_channel_emergence(
        hollow,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=15.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_small.exit_point_lps == pytest.approx((0.0, 0.0, 8.0), abs=1e-12)
    assert qc_small.outer_radial_clearance_mm == pytest.approx(4.0, abs=1e-12)
    assert qc_small.min_wall_thickness_mm == pytest.approx(1.5, abs=1e-12)
    assert qc_small.status == "PASS"

    # Larger channel R=3.0 > cavity R=2.5 -> channel cuts wall down to 4.0 - 3.0 = 1.0 mm
    qc_wide = evaluate_screw_channel_emergence(
        hollow,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=3.0,
        max_angulation_deg=15.0,
        min_wall_thickness_mm=1.2,
    )
    assert qc_wide.min_wall_thickness_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_wide.lateral_wall_perforation is False
    assert qc_wide.wall_thickness_ok is False
    assert qc_wide.status == "FAIL"


def test_18_screw_channel_hollow_cylinder_wall_and_perforation() -> None:
    sides = 64
    hollow_cyl = make_hollow_cylinder(r_outer=4.0, r_inner=2.5, z0=0.0, z_cavity_top=5.5, z_outer_top=8.0, sides=sides)
    expected_wall = (4.0 - 2.5) * math.cos(math.pi / sides)
    qc = evaluate_screw_channel_emergence(
        hollow_cyl,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=15.0,
        min_wall_thickness_mm=1.0,
    )
    assert qc.exit_point_lps == pytest.approx((0.0, 0.0, 8.0), abs=1e-12)
    assert qc.min_wall_thickness_mm == pytest.approx(expected_wall, abs=1e-12)
    assert qc.status == "PASS"

    # Channel radius exceeding outer crown envelope -> lateral wall perforation FAIL
    qc_perf = evaluate_screw_channel_emergence(
        hollow_cyl,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=4.5,
        max_angulation_deg=15.0,
        min_wall_thickness_mm=1.0,
    )
    assert qc_perf.lateral_wall_perforation is True
    assert qc_perf.min_wall_thickness_mm < 0.0
    assert qc_perf.wall_thickness_ok is False
    assert qc_perf.status == "FAIL"


def test_19_screw_channel_angulated_facial_risk_vs_lingual_occlusal_pass() -> None:
    crown = make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    # 18 deg tilt toward buccal (+x): exit at x = 8*tan(18 deg) = 2.599 mm (> 0.5*4.0) -> facial_incisal_risk
    ang_rad = math.radians(18.0)
    qc_facial = evaluate_screw_channel_emergence(
        crown,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(math.sin(ang_rad), 0.0, math.cos(ang_rad)),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=0.8,
        max_angulation_deg=25.0,
        min_wall_thickness_mm=0.5,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_facial.angulation_deg == pytest.approx(18.0, abs=1e-12)
    assert qc_facial.exit_point_lps == pytest.approx((8.0 * math.tan(ang_rad), 0.0, 8.0), abs=1e-12)
    assert qc_facial.buccal_exit_offset_mm == pytest.approx(8.0 * math.tan(ang_rad), abs=1e-12)
    assert qc_facial.emergence_zone == "facial_incisal_risk"
    assert qc_facial.status == "FAIL"

    # 10 deg tilt toward lingual/cingulum (-x): occlusal_cingulum PASS
    ang_ling = math.radians(10.0)
    qc_cing = evaluate_screw_channel_emergence(
        crown,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(-math.sin(ang_ling), 0.0, math.cos(ang_ling)),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=0.8,
        max_angulation_deg=25.0,
        min_wall_thickness_mm=0.5,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_cing.angulation_deg == pytest.approx(10.0, abs=1e-12)
    assert qc_cing.buccal_exit_offset_mm == pytest.approx(-8.0 * math.tan(ang_ling), abs=1e-12)
    assert qc_cing.emergence_zone == "occlusal_cingulum"
    assert qc_cing.status == "PASS"


def test_20_screw_channel_facial_offset_and_steep_lateral_perforation() -> None:
    crown = make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    # Zero angulation, but platform shifted facially to x = +2.5 mm -> facial_incisal_risk
    qc_shift = evaluate_screw_channel_emergence(
        crown,
        implant_platform_lps=(2.5, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=0.8,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_shift.angulation_deg == pytest.approx(0.0, abs=1e-12)
    assert qc_shift.buccal_exit_offset_mm == pytest.approx(2.5, abs=1e-12)
    assert qc_shift.outer_radial_clearance_mm == pytest.approx(1.5, abs=1e-12)
    assert qc_shift.min_wall_thickness_mm == pytest.approx(0.7, abs=1e-12)
    assert qc_shift.emergence_zone == "facial_incisal_risk"
    assert qc_shift.status == "FAIL"

    # Steep 40 deg facial tilt: coronal ray exits directly out buccal wall x = +4.0 at z = 4/tan(40)
    ang40 = math.radians(40.0)
    qc_lat = evaluate_screw_channel_emergence(
        crown,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(math.sin(ang40), 0.0, math.cos(ang40)),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=45.0,
        min_wall_thickness_mm=0.5,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_lat.exit_point_lps == pytest.approx((4.0, 0.0, 4.0 / math.tan(ang40)), abs=1e-12)
    assert qc_lat.lateral_wall_perforation is True
    assert qc_lat.min_wall_thickness_mm == pytest.approx(-1.0, abs=1e-12)
    assert qc_lat.emergence_zone == "facial_incisal_risk"
    assert qc_lat.status == "FAIL"


def test_21_screw_channel_subcrestal_platform_below_solid_crown() -> None:
    # Platform sits 3 mm below a solid crown at z in [3, 11]
    crown = make_box((-4.0, -4.0, 3.0), (4.0, 4.0, 11.0))
    qc = evaluate_screw_channel_emergence(
        crown,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=15.0,
        min_wall_thickness_mm=1.0,
    )
    assert qc.exit_point_lps == pytest.approx((0.0, 0.0, 11.0), abs=1e-12)
    assert qc.ray_exit_distance_mm == pytest.approx(11.0, abs=1e-12)
    assert qc.outer_radial_clearance_mm == pytest.approx(4.0, abs=1e-12)
    assert qc.min_wall_thickness_mm == pytest.approx(2.8, abs=1e-12)
    assert qc.status == "PASS"


@pytest.mark.parametrize("seed", [11, 101, 2026])
def test_22_screw_channel_se3_1000mm_invariance_solid_and_hollow(seed: int) -> None:
    ang = math.radians(12.0)
    plat = np.array([0.2, -0.3, 0.0], dtype=np.float64)
    imp_ax = np.array([math.sin(ang), 0.0, math.cos(ang)], dtype=np.float64)
    occ_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    buccal = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    rot, trans = random_se3_1000mm(seed)
    plat_t = rot @ plat + trans
    imp_t = rot @ imp_ax
    occ_t = rot @ occ_ax
    buc_t = rot @ buccal

    for mesh in (
        make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0)),
        make_hollow_box(outer_half_xy=4.0, inner_half_xy=2.2, z0=0.0, z_cavity_top=5.5, z_outer_top=8.0),
    ):
        base = evaluate_screw_channel_emergence(
            mesh,
            implant_platform_lps=plat,
            implant_axis_lps=imp_ax,
            crown_occlusal_axis_lps=occ_ax,
            channel_radius_mm=1.1,
            max_angulation_deg=20.0,
            min_wall_thickness_mm=0.8,
            buccal_dir_lps=buccal,
        )
        moved = evaluate_screw_channel_emergence(
            transform_mesh(mesh, rot, trans),
            implant_platform_lps=plat_t,
            implant_axis_lps=imp_t,
            crown_occlusal_axis_lps=occ_t,
            channel_radius_mm=1.1,
            max_angulation_deg=20.0,
            min_wall_thickness_mm=0.8,
            buccal_dir_lps=buc_t,
        )
        expected_exit = rot @ np.asarray(base.exit_point_lps) + trans
        np.testing.assert_allclose(moved.exit_point_lps, expected_exit, atol=1e-10)
        assert moved.ray_exit_distance_mm == pytest.approx(base.ray_exit_distance_mm, abs=1e-10)
        assert moved.angulation_deg == pytest.approx(base.angulation_deg, abs=1e-10)
        assert moved.outer_radial_clearance_mm == pytest.approx(base.outer_radial_clearance_mm, abs=1e-10)
        assert moved.min_wall_thickness_mm == pytest.approx(base.min_wall_thickness_mm, abs=1e-10)
        assert moved.buccal_exit_offset_mm == pytest.approx(base.buccal_exit_offset_mm, abs=1e-10)
        assert moved.lateral_wall_perforation == base.lateral_wall_perforation
        assert moved.emergence_zone == base.emergence_zone
        assert moved.status == base.status


def test_23_screw_channel_fail_closed_ray_miss_raises_crown_and_value_error() -> None:
    crown = make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    for plat, ax in (
        ((10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # offset outside crown
        ((0.0, 0.0, 10.0), (0.0, 0.0, 1.0)),  # above crown pointing away
        ((0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),  # pointing apically away from crown
        ((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)),   # starting on top surface pointing away
    ):
        with pytest.raises(CrownAxisError) as exc_info:
            evaluate_screw_channel_emergence(
                crown,
                implant_platform_lps=plat,
                implant_axis_lps=ax,
                crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
                channel_radius_mm=1.0,
                max_angulation_deg=20.0,
                min_wall_thickness_mm=0.5,
            )
        assert isinstance(exc_info.value, CrownError)
        assert isinstance(exc_info.value, ValueError)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(channel_radius_mm=0.0),
        dict(channel_radius_mm=-1.0),
        dict(channel_radius_mm=True),
        dict(channel_radius_mm=np.bool_(True)),
        dict(channel_radius_mm=float("nan")),
        dict(channel_radius_mm=float("inf")),
        dict(max_angulation_deg=0.0),
        dict(max_angulation_deg=181.0),
        dict(max_angulation_deg=True),
        dict(min_wall_thickness_mm=0.0),
        dict(min_wall_thickness_mm=-0.5),
        dict(min_wall_thickness_mm=np.bool_(False)),
        dict(implant_axis_lps=(0.0, 0.0, 0.0)),
        dict(crown_occlusal_axis_lps=(0.0, 0.0, 0.0)),
        dict(implant_axis_lps=(0.0, 0.0, float("nan"))),
        dict(implant_platform_lps=(float("inf"), 0.0, 0.0)),
        dict(implant_platform_lps=(True, 0.0, 0.0)),
        dict(buccal_dir_lps=(0.0, 0.0, 0.0)),
        dict(buccal_dir_lps=(0.0, 0.0, 1.0)),  # collinear with crown_occlusal_axis_lps
        dict(buccal_dir_lps=(np.bool_(True), 0.0, 0.0)),
    ],
)
def test_24_screw_channel_fail_closed_invalid_params_bool_nan_axes(overrides: dict[str, Any]) -> None:
    crown = make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    params: dict[str, Any] = dict(
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    params.update(overrides)
    with pytest.raises((CrownError, ValueError)):
        evaluate_screw_channel_emergence(crown, **params)


def test_25_screw_channel_fail_closed_bad_mesh_inputs() -> None:
    v, f = make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    kw: dict[str, Any] = dict(
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
    )
    # Inverted normals
    with pytest.raises((CrownError, ValueError)):
        evaluate_screw_channel_emergence((v, f[:, ::-1]), **kw)
    # NaN vertex
    v_nan = v.copy()
    v_nan[0, 1] = np.nan
    with pytest.raises((CrownError, ValueError)):
        evaluate_screw_channel_emergence((v_nan, f), **kw)
    # Bool in vertices
    v_bool = v.tolist()
    v_bool[0][2] = False
    with pytest.raises((CrownError, ValueError)):
        evaluate_screw_channel_emergence((v_bool, f), **kw)
    # Empty mesh
    with pytest.raises((CrownError, ValueError)):
        evaluate_screw_channel_emergence((np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)), **kw)


# ===========================================================================
# 3. prosthetic_contact_and_channel_qc (ImplantVNLib.logic.prosthetic_step)
# ===========================================================================


def _sample_pass_contact_map() -> ProstheticContactMap:
    crown = make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    antag = make_box((-4.0, -4.0, 8.1), (4.0, 4.0, 10.0))
    return compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.25),
        interproximal_contact_band_mm=(0.0, 0.25),
    )


def _sample_pass_channel_qc() -> ScrewChannelEmergenceQC:
    crown = make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    return evaluate_screw_channel_emergence(
        crown,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )


def test_26_logic_qc_both_none_returns_unknown_draft_ai_json() -> None:
    out = prosthetic_contact_and_channel_qc()
    assert out["status"] == "UNKNOWN"
    assert out["status_label"] == "ESTIMATED"
    assert out["review_status"] == "draft_ai"
    assert out["requires_doctor_confirmation"] is True
    assert out["research_only"] is True
    assert out["frame"] == "CBCT_LPS"
    assert out["review_graph_mutated"] is False
    assert out["contact_map"] is None
    assert out["channel_qc"] is None
    serialized = json.dumps(out, allow_nan=False)
    assert "NaN" not in serialized and "Infinity" not in serialized


def test_27_logic_qc_combines_contact_and_channel_and_preserves_phi_free_allowlist() -> None:
    cm = _sample_pass_contact_map()
    ch = _sample_pass_channel_qc()
    out = prosthetic_contact_and_channel_qc(contact_map=cm, channel_qc=ch)
    assert out["status"] == "PASS"
    assert out["status_label"] == "ESTIMATED"
    assert out["review_status"] == "draft_ai"
    assert out["requires_doctor_confirmation"] is True
    assert out["contact_map"]["status"] == "PASS"
    assert out["contact_map"]["omitted_contexts"] == ["mesial", "distal"]
    assert out["contact_map"]["min_occlusal_clearance_mm"] == pytest.approx(0.1, abs=1e-12)
    assert out["channel_qc"]["status"] == "PASS"
    assert out["channel_qc"]["emergence_zone"] == "occlusal_cingulum"
    assert out["channel_qc"]["exit_point_lps"] == pytest.approx([0.0, 0.0, 8.0], abs=1e-12)
    # Round-trip strict JSON
    raw = json.dumps(out, allow_nan=False)
    assert json.loads(raw) == out

    # Contact UNKNOWN + Channel PASS -> overall UNKNOWN (fail-closed, never hides UNKNOWN as PASS)
    cm_unk = compute_prosthetic_contact_map(
        make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0)),
        occlusal_contact_band_mm=(0.0, 0.2),
        interproximal_contact_band_mm=(0.0, 0.2),
    )
    out_unk = prosthetic_contact_and_channel_qc(contact_map=cm_unk, channel_qc=ch)
    assert out_unk["status"] == "UNKNOWN"

    # Contact PASS + Channel FAIL -> overall FAIL
    ch_fail = evaluate_screw_channel_emergence(
        make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0)),
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=4.5,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
    )
    out_fail = prosthetic_contact_and_channel_qc(contact_map=cm, channel_qc=ch_fail)
    assert out_fail["status"] == "FAIL"
    assert out_fail["channel_qc"]["lateral_wall_perforation"] is True


def test_28_logic_qc_review_graph_immutable() -> None:
    gate = WorkflowGate("mandible")
    graph: ReviewGraph = gate.graph
    before_states = {aid: art.state for aid, art in graph.a.items()}
    before_versions = {aid: art.version for aid, art in graph.a.items()}
    before_log_len = len(graph.log)

    out = prosthetic_contact_and_channel_qc(
        contact_map=_sample_pass_contact_map(),
        channel_qc=_sample_pass_channel_qc(),
    )
    assert out["review_status"] == "draft_ai"
    assert out["requires_doctor_confirmation"] is True
    assert out["review_graph_mutated"] is False

    after_states = {aid: art.state for aid, art in graph.a.items()}
    after_versions = {aid: art.version for aid, art in graph.a.items()}
    assert after_states == before_states
    assert after_versions == before_versions
    assert len(graph.log) == before_log_len
    assert not gate.can_enter_patient_mode()
    assert not gate.can_export_report()


@pytest.mark.parametrize(
    "evil",
    [
        EvilStr("PASS", "Patient: Nguyen Van A"),
        NestedEvilStr("PASS", "PASS", "CCCD 012345678901"),
        RaisingEvilStr("PASS"),
        FlipFlopEvilStr("PASS", "PHI-LEAK", clean_calls=1),
    ],
)
def test_29_logic_qc_rejects_evil_str_subclasses_in_contact_and_channel(evil: str) -> None:
    cm = _sample_pass_contact_map()
    ch = _sample_pass_channel_qc()

    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(contact_map=replace(cm, status=evil))
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(contact_map=replace(cm, occlusal_status=evil))
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(contact_map=replace(cm, frame=EvilStr("CBCT_LPS", "PHI")))
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(channel_qc=replace(ch, status=evil))
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(
            channel_qc=replace(ch, emergence_zone=EvilStr("occlusal_cingulum", "PHI"))
        )
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(channel_qc=replace(ch, frame=EvilStr("CBCT_LPS", "PHI")))


@pytest.mark.parametrize(
    "bad_val",
    [float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), np.bool_(False)],
)
def test_30_logic_qc_rejects_bool_np_bool_nan_inf_in_metrics(bad_val: Any) -> None:
    cm = _sample_pass_contact_map()
    ch = _sample_pass_channel_qc()

    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(contact_map=replace(cm, min_occlusal_clearance_mm=bad_val))
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(contact_map=replace(cm, occlusal_penetration_area_mm2=bad_val))
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(contact_map=replace(cm, penetration_tol_mm=bad_val))
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(channel_qc=replace(ch, angulation_deg=bad_val))
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(channel_qc=replace(ch, min_wall_thickness_mm=bad_val))
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(channel_qc=replace(ch, exit_point_lps=(bad_val, 0.0, 8.0)))


def test_31_logic_qc_rejects_wrong_types_and_poisoned_arrays_and_np_bool_flags() -> None:
    cm = _sample_pass_contact_map()
    ch = _sample_pass_channel_qc()

    for bad_obj in ({"status": "PASS", "patient": "PHI"}, "PASS", True, np.bool_(True), 123):
        with pytest.raises(ProstheticStepError):
            prosthetic_contact_and_channel_qc(contact_map=bad_obj)  # type: ignore[arg-type]
        with pytest.raises(ProstheticStepError):
            prosthetic_contact_and_channel_qc(channel_qc=bad_obj)  # type: ignore[arg-type]

    # Poisoned NaN distance array inside contact_map
    bad_arr = np.full(cm.n_crown_vertices, np.nan, dtype=np.float64)
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(contact_map=replace(cm, occlusal_signed_distances_mm=bad_arr))

    # np.bool_ in boolean flag field rejected (requires pure Python bool)
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(channel_qc=replace(ch, lateral_wall_perforation=np.bool_(False)))  # type: ignore[arg-type]


def test_32_contact_map_subdivided_crown_interior_vertex_penetration_in_equal_width_antag() -> None:
    # Add a top-face center vertex (1, 1, 2.0) to a [0, 2]^3 box; antagonist has same [0, 2]^2 footprint
    v_base, f_base = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    v = np.vstack([v_base, [[1.0, 1.0, 2.0]]])
    # Replace top faces [4, 5, 6] and [4, 6, 7] with 4 triangles meeting at center vertex 8
    f = np.vstack([f_base[:-2], [[4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]]])
    antag = make_box((0.0, 0.0, 1.8), (2.0, 2.0, 4.0))
    res = compute_prosthetic_contact_map(
        (v, f),
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.25),
        interproximal_contact_band_mm=(0.0, 0.25),
    )
    assert res.min_occlusal_clearance_mm == pytest.approx(-0.2, abs=1e-12)
    assert res.occlusal_penetration_area_mm2 == pytest.approx(4.0, abs=1e-12)
    assert res.status == "FAIL"


# ===========================================================================
# 4. R2 Regression Closures for AUDIT-V288 (P0-1, P0-2, P1-1..P1-3, P2-1..P2-2)
# ===========================================================================


def _make_flared_neck_crown(
    r_neck: float = 1.4,
    r_body: float = 5.0,
    z_neck: float = 0.0,
    z_flare_top: float = 2.5,
    z_top: float = 8.0,
    sides: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed crown with 55-deg flared cervical neck (r=1.4 -> 5.0) + vertical body + flat caps."""
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    ring0 = np.column_stack([r_neck * ca, r_neck * sa, np.full(sides, z_neck)])
    ring1 = np.column_stack([r_body * ca, r_body * sa, np.full(sides, z_flare_top)])
    ring2 = np.column_stack([r_body * ca, r_body * sa, np.full(sides, z_top)])
    bot_c = np.array([[0.0, 0.0, z_neck]])
    top_c = np.array([[0.0, 0.0, z_top]])
    v = np.vstack([ring0, ring1, ring2, bot_c, top_c])
    ib, it = 3 * sides, 3 * sides + 1
    faces = []
    for k in range(sides):
        kn = (k + 1) % sides
        # Flat bottom disk (-z)
        faces.append([ib, kn, k])
        # Flared 55-deg cervical neck (outward & downward)
        faces.append([k, kn, sides + kn])
        faces.append([k, sides + kn, sides + k])
        # Vertical body wall
        faces.append([sides + k, sides + kn, 2 * sides + kn])
        faces.append([sides + k, 2 * sides + kn, 2 * sides + k])
        # Flat top cap (+z)
        faces.append([it, 2 * sides + k, 2 * sides + kn])
    return v, np.asarray(faces, dtype=np.int64)


def test_33_p0_1_subcrestal_solid_open_virtual_and_hollow_lateral_perforation_fail() -> None:
    # (a) Exact AUDIT-V288 P0-1 repro: subcrestal solid box [-5,5]^2 x [4,12] tilted 38 deg -> +y wall exit
    box_sub = make_box((-5.0, -5.0, 4.0), (5.0, 5.0, 12.0))
    ang38 = math.radians(38.0)
    qc_solid = evaluate_screw_channel_emergence(
        box_sub,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, math.sin(ang38), math.cos(ang38)),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=45.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_solid.exit_point_lps == pytest.approx((0.0, 5.0, 5.0 / math.tan(ang38)), abs=1e-10)
    assert qc_solid.outer_radial_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_solid.min_wall_thickness_mm == pytest.approx(-1.2, abs=1e-12)
    assert qc_solid.lateral_wall_perforation is True
    assert qc_solid.emergence_zone == "non_occlusal_lateral_or_cervical"
    assert qc_solid.status == "FAIL"

    # (b) Bottomless open single-shell box tilted 38 deg -> MUST also FAIL with outer_clr=0
    v_open, f_open = box_sub
    open_box = (v_open, f_open[2:])  # drop bottom faces [0,2,1],[0,3,2]
    qc_open = evaluate_screw_channel_emergence(
        open_box,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, math.sin(ang38), math.cos(ang38)),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=45.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_open.outer_radial_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_open.lateral_wall_perforation is True
    assert qc_open.status == "FAIL"

    # (c) generate_virtual_crown(46, (0,0,8), (0,0,-1), 8,8,8) tilted 40 deg -> lateral perforation FAIL
    vcrown = generate_virtual_crown(
        VirtualCrownSpec(site_fdi=46, center_lps=(0.0, 0.0, 8.0), axis_lps=(0.0, 0.0, -1.0),
                         buccolingual_mm=8.0, mesiodistal_mm=8.0, height_mm=8.0)
    )
    ang40 = math.radians(40.0)
    qc_vc = evaluate_screw_channel_emergence(
        vcrown,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, math.sin(ang40), math.cos(ang40)),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=45.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_vc.outer_radial_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_vc.lateral_wall_perforation is True
    assert qc_vc.status == "FAIL"

    # (d) Subcrestal hollow box o=5, i=1.5, z=[4,12] tilted 42 deg -> lateral perforation FAIL
    hollow_sub = make_hollow_box(outer_half_xy=5.0, inner_half_xy=1.5, z0=4.0, z_cavity_top=10.0, z_outer_top=12.0)
    ang42 = math.radians(42.0)
    qc_h = evaluate_screw_channel_emergence(
        hollow_sub,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, math.sin(ang42), math.cos(ang42)),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=45.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_h.outer_radial_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_h.lateral_wall_perforation is True
    assert qc_h.status == "FAIL"

    # (e) Subcrestal solid box tilted 20 deg (ray still exits TOP z=12, but cylinder edge hits +y wall!)
    ang20 = math.radians(20.0)
    qc_20 = evaluate_screw_channel_emergence(
        box_sub,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, math.sin(ang20), math.cos(ang20)),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=45.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    expected_clr = abs(5.0 * math.cos(ang20) - 12.0 * math.sin(ang20))
    assert qc_20.outer_radial_clearance_mm == pytest.approx(expected_clr, abs=1e-12)
    assert qc_20.min_wall_thickness_mm == pytest.approx(expected_clr - 1.2, abs=1e-12)
    assert qc_20.lateral_wall_perforation is True
    assert qc_20.status == "FAIL"


def test_34_p0_2_sloped_55deg_cervical_neck_perforation_detected() -> None:
    sides = 64
    flared = _make_flared_neck_crown(r_neck=1.4, r_body=5.0, z_neck=0.0, z_flare_top=2.5, z_top=8.0, sides=sides)
    expected_neck_r = 1.4 * math.cos(math.pi / sides)
    qc = evaluate_screw_channel_emergence(
        flared,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.5,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc.outer_radial_clearance_mm == pytest.approx(expected_neck_r, abs=1e-12)
    assert qc.min_wall_thickness_mm <= -0.10
    assert qc.lateral_wall_perforation is True
    assert qc.wall_thickness_ok is False
    assert qc.emergence_zone != "occlusal_cingulum"
    assert qc.status == "FAIL"


def test_35_p1_1_logic_qc_rejects_subclasses_and_contradictory_forged_structs() -> None:
    cm = _sample_pass_contact_map()
    ch = _sample_pass_channel_qc()

    # Exact runtime type required (subclasses rejected)
    class FakeContactMap(ProstheticContactMap):
        pass

    class FakeChannelQC(ScrewChannelEmergenceQC):
        pass

    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(contact_map=FakeContactMap(**cm.__dict__))
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(channel_qc=FakeChannelQC(**ch.__dict__))

    # Forged contact_map contradictions
    for forged_cm in (
        replace(cm, status="PASS", occlusal_status="FAIL"),
        replace(cm, min_occlusal_clearance_mm=-5.0, occlusal_penetration_area_mm2=25.0, status="PASS", occlusal_status="PASS"),
        replace(cm, occlusal_unsigned_distances_mm=np.full(cm.n_crown_vertices, -2.0)),
        replace(cm, occlusal_signed_distances_mm=np.full(cm.n_crown_vertices, -0.5)),
        replace(cm, mesial_status="UNKNOWN", min_mesial_clearance_mm=0.1),
        replace(cm, occlusal_status="PASS", occlusal_penetration_area_mm2=1.0),
    ):
        with pytest.raises(ProstheticStepError):
            prosthetic_contact_and_channel_qc(contact_map=forged_cm)

    # Forged channel_qc contradictions
    for forged_ch in (
        replace(ch, status="PASS", lateral_wall_perforation=True),
        replace(ch, status="PASS", angulation_ok=False),
        replace(ch, status="PASS", wall_thickness_ok=False),
        replace(ch, status="PASS", emergence_zone="facial_incisal_risk"),
        replace(ch, status="PASS", angulation_deg=85.0, max_angulation_deg=20.0, angulation_ok=True),
        replace(ch, status="PASS", min_wall_thickness_mm=-2.0, required_min_wall_thickness_mm=1.0, wall_thickness_ok=True),
        replace(ch, status="PASS", outer_radial_clearance_mm=1.0, channel_radius_mm=1.2, lateral_wall_perforation=False),
        replace(ch, status="PASS", angulation_deg=180.0, max_angulation_deg=180.0, angulation_ok=True),
        replace(ch, status="FAIL", angulation_ok=True, wall_thickness_ok=True, lateral_wall_perforation=False, emergence_zone="occlusal_cingulum"),
    ):
        with pytest.raises(ProstheticStepError):
            prosthetic_contact_and_channel_qc(channel_qc=forged_ch)


def test_36_p1_2_clip_triangles_forward_halfspace_no_extrapolation_near_zero() -> None:
    # Exact AUDIT-V288 P1-2 repro: bottom vertices perturbed by -0.999999e-12 / -1.000001e-12 around z=0
    v, f = make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    v = v.copy()
    v[0, 2] = -0.999999e-12
    v[1, 2] = -1.000001e-12
    v[2, 2] = -0.999999e-12
    v[3, 2] = -1.000001e-12
    qc = evaluate_screw_channel_emergence(
        (v, f),
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
    )
    assert qc.outer_radial_clearance_mm == pytest.approx(4.0, abs=1e-10)
    assert qc.min_wall_thickness_mm == pytest.approx(2.8, abs=1e-10)
    assert qc.status == "PASS"


def test_37_p1_3_reversed_180deg_and_90deg_mesial_never_occlusal_or_pass() -> None:
    box = make_box((-5.0, -5.0, 0.0), (5.0, 5.0, 10.0))
    # 180 deg reversed cervical exit (both with buccal_dir and with buccal_dir=None)
    for bdir in ((1.0, 0.0, 0.0), None):
        qc_180 = evaluate_screw_channel_emergence(
            box,
            implant_platform_lps=(0.0, 0.0, 5.0),
            implant_axis_lps=(0.0, 0.0, -1.0),
            crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
            channel_radius_mm=1.0,
            max_angulation_deg=180.0,
            min_wall_thickness_mm=0.5,
            buccal_dir_lps=bdir,
        )
        assert qc_180.angulation_deg == pytest.approx(180.0, abs=1e-12)
        assert qc_180.lateral_wall_perforation is True
        assert qc_180.emergence_zone == "non_occlusal_lateral_or_cervical"
        assert qc_180.status == "FAIL"
        summary_180 = prosthetic_contact_and_channel_qc(channel_qc=qc_180)
        assert summary_180["status"] == "FAIL"

    # 90 deg mesial lateral perforation
    qc_90 = evaluate_screw_channel_emergence(
        box,
        implant_platform_lps=(0.0, 0.0, 5.0),
        implant_axis_lps=(0.0, 1.0, 0.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=120.0,
        min_wall_thickness_mm=0.5,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_90.angulation_deg == pytest.approx(90.0, abs=1e-12)
    assert qc_90.lateral_wall_perforation is True
    assert qc_90.emergence_zone == "non_occlusal_lateral_or_cervical"
    assert qc_90.status == "FAIL"


def test_38_p2_1_huge_int_10_pow_400_raises_domain_errors_not_overflow_or_type() -> None:
    huge = 10 ** 400
    box = make_box((-4.0, -4.0, 0.0), (4.0, 4.0, 8.0))
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map(
            box,
            occlusal_contact_band_mm=(0.0, huge),
            interproximal_contact_band_mm=(0.0, 0.2),
        )
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map(
            box,
            occlusal_contact_band_mm=(0.0, 0.2),
            interproximal_contact_band_mm=(0.0, 0.2),
            penetration_tol_mm=huge,
        )
    with pytest.raises(CrownAxisError):
        evaluate_screw_channel_emergence(
            box,
            implant_platform_lps=(0.0, 0.0, 0.0),
            implant_axis_lps=(0.0, 0.0, 1.0),
            crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
            channel_radius_mm=huge,
            max_angulation_deg=20.0,
            min_wall_thickness_mm=1.0,
        )
    cm = _sample_pass_contact_map()
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(contact_map=replace(cm, penetration_tol_mm=huge))


def test_39_p2_2_inverted_tibase_antagonist_rejected_and_orphan_crown_vertex_ignored() -> None:
    # (a) Inverted closed CrownTiBaseResult (volume < 0) rejected as crown or antagonist
    v, f = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    tb_inverted = CrownTiBaseResult(
        vertices_lps=v,
        faces=f[:, ::-1],
        backend="sdf",
        iso_method="marching_tets",
        spacing_mm=0.2,
        n_components=1,
        closed=True,
        euler=2,
        volume_mm3=-8.0,
        crown_volume_mm3=-8.0,
        removed_by_channel_mm3=0.0,
        chimney={},
        ops=(),
        verification={},
        warnings=(),
        timings_s={},
    )
    valid_crown = make_box((0.0, 0.0, 2.5), (2.0, 2.0, 4.5))
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map(
            valid_crown,
            antagonist_mesh=tb_inverted,
            occlusal_contact_band_mm=(0.0, 1.0),
            interproximal_contact_band_mm=(0.0, 1.0),
        )
    with pytest.raises(CrownEvalError):
        compute_prosthetic_contact_map(
            tb_inverted,
            antagonist_mesh=valid_crown,
            occlusal_contact_band_mm=(0.0, 1.0),
            interproximal_contact_band_mm=(0.0, 1.0),
        )

    # (b) Unreferenced orphan vertex inside antagonist must NOT corrupt min_occlusal_clearance_mm
    v_crown, f_crown = make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    # Append an orphan vertex at (1.0, 1.0, 3.0) deep inside antagonist [0,2]^2 x [2.5, 4.5]
    v_with_orphan = np.vstack([v_crown, [[1.0, 1.0, 3.0]]])
    antag = make_box((-1.0, -1.0, 2.5), (3.0, 3.0, 4.5))
    res = compute_prosthetic_contact_map(
        (v_with_orphan, f_crown),
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 1.0),
        interproximal_contact_band_mm=(0.0, 1.0),
    )
    assert res.n_crown_vertices == 8
    assert res.occlusal_signed_distances_mm is not None and len(res.occlusal_signed_distances_mm) == 8
    assert res.min_occlusal_clearance_mm == pytest.approx(0.5, abs=1e-12)
    assert res.occlusal_penetration_area_mm2 == pytest.approx(0.0, abs=1e-12)
    assert res.status == "PASS"
    # Must also pass strict cross-field readout validation
    out = prosthetic_contact_and_channel_qc(contact_map=res)
    assert out["status"] == "PASS"


# ===========================================================================
# 5. R3 Regression Closures for AUDIT-V288R (P0-1 A/B, P0-2, P1-1 A/B, P2-1)
# ===========================================================================


def _make_oval_flared_frustum() -> tuple[np.ndarray, np.ndarray]:
    """Closed oval-neck frustum: [-1.5,1.5]x[-5,5] at z=0 -> [-9,9]x[-7,7] at z=4..10."""
    v = np.array(
        [
            [-1.5, -5.0, 0.0],
            [1.5, -5.0, 0.0],
            [1.5, 5.0, 0.0],
            [-1.5, 5.0, 0.0],
            [-9.0, -7.0, 4.0],
            [9.0, -7.0, 4.0],
            [9.0, 7.0, 4.0],
            [-9.0, 7.0, 4.0],
            [-9.0, -7.0, 10.0],
            [9.0, -7.0, 10.0],
            [9.0, 7.0, 10.0],
            [-9.0, 7.0, 10.0],
        ],
        dtype=np.float64,
    )
    faces = [
        # Bottom z=0 (-z)
        [0, 2, 1],
        [0, 3, 2],
        # Top z=10 (+z)
        [8, 9, 10],
        [8, 10, 11],
    ]
    for k in range(4):
        kn = (k + 1) % 4
        # Flared neck z=0 -> z=4
        faces.append([k, kn, 4 + kn])
        faces.append([k, 4 + kn, 4 + k])
        # Vertical body z=4 -> z=10
        faces.append([4 + k, 4 + kn, 8 + kn])
        faces.append([4 + k, 8 + kn, 8 + k])
    return v, np.asarray(faces, dtype=np.int64)


def _make_grooved_overhang_crown() -> tuple[np.ndarray, np.ndarray]:
    """Watertight crown [-7,5]x[-5,5]x[0,10] with exterior groove (5,-1.2)->(0.8,0)->(5,1.2) on z=[0,8] under overhang z=[8,10]."""
    # 7-vertex CCW outer contour with groove notch on +x side:
    # 0:(-7,-5), 1:(5,-5), 2:(5,-1.2), 3:(0.8,0), 4:(5,1.2), 5:(5,5), 6:(-7,5)
    ring_g = np.array(
        [
            [-7.0, -5.0],
            [5.0, -5.0],
            [5.0, -1.2],
            [0.8, 0.0],
            [5.0, 1.2],
            [5.0, 5.0],
            [-7.0, 5.0],
        ],
        dtype=np.float64,
    )
    # 6-vertex CCW overhang contour on z=[8,10] (bridges straight across +x from (5,-1.2) to (5,1.2)):
    # indices 14..19 at z=8 (shared boundary vertices except notch apex), 20..25 at z=10
    v_z0 = np.column_stack([ring_g, np.full(7, 0.0)])      # 0..6
    v_z8 = np.column_stack([ring_g, np.full(7, 8.0)])      # 7..13 (vertex 10 is groove ceiling apex (0.8,0,8))
    # Overhang ring at z=10 uses same 6 outer XY corners (skip groove apex index 3):
    outer_idx = [0, 1, 2, 4, 5, 6]
    v_z10 = np.column_stack([ring_g[outer_idx], np.full(6, 10.0)])  # 14..19
    v = np.vstack([v_z0, v_z8, v_z10])

    faces = []
    # 1. Bottom cap z=0 (-z): fan from (-7,-5)? No, groove apex 3 is reflex; triangulate convexly:
    # Left rectangle (-7,-5)-(0.8,0)-(-7,5), lower-right (0.8,0)-(5,-5)-(5,-1.2), upper-right (0.8,0)-(5,1.2)-(5,5)
    # All triangles below are CCW in XY -> reverse for -z normal:
    bot_tris_ccw = [
        (0, 1, 3),
        (1, 2, 3),
        (3, 4, 5),
        (3, 5, 6),
        (0, 3, 6),
    ]
    for a, b, c in bot_tris_ccw:
        faces.append([a, c, b])

    # 2. Lower lateral walls z=0 -> z=8 (7 quads, outward)
    for k in range(7):
        kn = (k + 1) % 7
        faces.append([k, kn, 7 + kn])
        faces.append([k, 7 + kn, 7 + k])

    # 3. Horizontal groove ceiling overhang face at z=8 (-z normal, covering triangle (2, 3, 4) -> (9, 10, 11)):
    # In XY, (5,-1.2)->(5,1.2)->(0.8,0) is CCW (+z), so (9, 10, 11) is CW (-z)!
    faces.append([9, 10, 11])

    # 4. Upper lateral walls z=8 -> z=10 (6 outer edges: 7->8, 8->9, 9->11, 11->12, 12->13, 13->7)
    z8_outer = [7, 8, 9, 11, 12, 13]
    z10_outer = [14, 15, 16, 17, 18, 19]
    for k in range(6):
        kn = (k + 1) % 6
        a, b = z8_outer[k], z8_outer[kn]
        c, d = z10_outer[kn], z10_outer[k]
        faces.append([a, b, c])
        faces.append([a, c, d])

    # 5. Top cap z=10 (+z, CCW fan from 14)
    for k in range(1, 5):
        faces.append([14, 14 + k, 14 + k + 1])

    return v, np.asarray(faces, dtype=np.int64)


def _make_sloped_occlusal_box(tilt_deg: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    """Solid [-5,5]^2 crown with top occlusal plane tilted by ``tilt_deg`` around y (z = 10 + x*tan(tilt))."""
    dz = 5.0 * math.tan(math.radians(tilt_deg))
    v = np.array(
        [
            [-5.0, -5.0, 0.0],
            [5.0, -5.0, 0.0],
            [5.0, 5.0, 0.0],
            [-5.0, 5.0, 0.0],
            [-5.0, -5.0, 10.0 - dz],
            [5.0, -5.0, 10.0 + dz],
            [5.0, 5.0, 10.0 + dz],
            [-5.0, 5.0, 10.0 - dz],
        ],
        dtype=np.float64,
    )
    _, f = make_box((-5.0, -5.0, 0.0), (5.0, 5.0, 10.0))
    return v, f


def _make_molar_central_fossa_box(cusp_deg: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Solid [-5,5]^2 molar with V-shaped central fossa (x=0 valley, +-cusp_deg slopes -> 2*cusp_deg dihedral)."""
    dz = 5.0 * math.tan(math.radians(cusp_deg))
    # Bottom ring: 0..3 at z=0, plus valley bottom midpoints not needed on flat bottom.
    # Top has 6 vertices: left x=-5 (z=10+dz), valley x=0 (z=10), right x=+5 (z=10+dz) at y=-5 and y=+5.
    v = np.array(
        [
            [-5.0, -5.0, 0.0],   # 0
            [0.0, -5.0, 0.0],    # 1
            [5.0, -5.0, 0.0],    # 2
            [5.0, 5.0, 0.0],     # 3
            [0.0, 5.0, 0.0],     # 4
            [-5.0, 5.0, 0.0],    # 5
            [-5.0, -5.0, 10.0 + dz],  # 6
            [0.0, -5.0, 10.0],        # 7
            [5.0, -5.0, 10.0 + dz],   # 8
            [5.0, 5.0, 10.0 + dz],    # 9
            [0.0, 5.0, 10.0],         # 10
            [-5.0, 5.0, 10.0 + dz],   # 11
        ],
        dtype=np.float64,
    )
    faces = [
        # Bottom (-z)
        [0, 4, 1],
        [0, 5, 4],
        [1, 3, 2],
        [1, 4, 3],
        # Top left slope (+z tilted +x, cos(20 deg))
        [6, 7, 10],
        [6, 10, 11],
        # Top right slope (+z tilted -x, cos(20 deg))
        [7, 8, 9],
        [7, 9, 10],
    ]
    for k in range(6):
        kn = (k + 1) % 6
        faces.append([k, kn, 6 + kn])
        faces.append([k, 6 + kn, 6 + k])
    return v, np.asarray(faces, dtype=np.int64)


def _make_knife_edge_hollow_crown(r_outer: float = 4.5, r_inner: float = 2.5, sides: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Hollow cylinder whose inner cavity meets the outer wall at a shared knife-edge cervical margin ring."""
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    # 0..N-1: shared knife-edge cervical margin ring at r=2.7, z=0
    # N..2N-1: outer shoulder ring at r=r_outer, z=2.0
    # 2N..3N-1: outer top ring at r=r_outer, z=8.0
    # 3N..4N-1: inner shoulder ring at r=r_inner, z=2.0 (steep inward bevel from r=2.7 -> 2.5)
    # 4N..5N-1: inner roof ring at r=r_inner, z=6.0
    r_margin = np.column_stack([2.7 * ca, 2.7 * sa, np.zeros(sides)])
    r_oshoulder = np.column_stack([r_outer * ca, r_outer * sa, np.full(sides, 2.0)])
    r_otop = np.column_stack([r_outer * ca, r_outer * sa, np.full(sides, 8.0)])
    r_ishoulder = np.column_stack([r_inner * ca, r_inner * sa, np.full(sides, 2.0)])
    r_iroof = np.column_stack([r_inner * ca, r_inner * sa, np.full(sides, 6.0)])
    top_c = np.array([[0.0, 0.0, 8.0]])
    cav_c = np.array([[0.0, 0.0, 6.0]])
    v = np.vstack([r_margin, r_oshoulder, r_otop, r_ishoulder, r_iroof, top_c, cav_c])
    itop, icav = 5 * sides, 5 * sides + 1
    faces = []
    for k in range(sides):
        kn = (k + 1) % sides
        # Outer flare (margin -> outer shoulder)
        faces.append([k, kn, sides + kn])
        faces.append([k, sides + kn, sides + k])
        # Outer body (outer shoulder -> outer top)
        faces.append([sides + k, sides + kn, 2 * sides + kn])
        faces.append([sides + k, 2 * sides + kn, 2 * sides + k])
        # Outer top cap (+z)
        faces.append([itop, 2 * sides + k, 2 * sides + kn])
        # Inner knife-edge wall sharing margin vertices (margin -> inner shoulder, inward)
        faces.append([k, 3 * sides + kn, kn])
        faces.append([k, 3 * sides + k, 3 * sides + kn])
        # Inner cavity vertical wall (inner shoulder -> inner roof, inward)
        faces.append([3 * sides + k, 4 * sides + kn, 3 * sides + kn])
        faces.append([3 * sides + k, 4 * sides + k, 4 * sides + kn])
        # Inner cavity roof (-z)
        faces.append([icav, 4 * sides + kn, 4 * sides + k])
    return v, np.asarray(faces, dtype=np.int64)


@pytest.mark.parametrize("sides", [4, 8, 64])
def test_40a_r3_p0_1_flared_cone_offset_ray_piercing_sloped_wall_fails(sides: int) -> None:
    # Exact AUDIT-V288R P0-1 Repro A: 54.5 deg flared cone r_neck=1.4 -> r_body=7.0, z=[0,4,10], ray at x=3.0 outside neck
    cone = _make_flared_neck_crown(r_neck=1.4, r_body=7.0, z_neck=0.0, z_flare_top=4.0, z_top=10.0, sides=sides)
    qc = evaluate_screw_channel_emergence(
        cone,
        implant_platform_lps=(3.0, 0.0, -2.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=25.0,
        min_wall_thickness_mm=0.8,
    )
    assert qc.outer_radial_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.min_wall_thickness_mm == pytest.approx(-1.2, abs=1e-12)
    assert qc.lateral_wall_perforation is True
    assert qc.status == "FAIL"


def test_40b_r3_p0_1_oval_flared_frustum_tilted_and_offset_rays_fail() -> None:
    # Exact AUDIT-V288R P0-1 Repro B: oval neck [-1.5,1.5]x[-5,5] at z=0 -> [-9,9]x[-7,7] at z=4..10
    frustum = _make_oval_flared_frustum()
    ang22 = math.radians(22.0)
    qc_tilt = evaluate_screw_channel_emergence(
        frustum,
        implant_platform_lps=(0.0, 0.0, -4.5),
        implant_axis_lps=(math.sin(ang22), 0.0, math.cos(ang22)),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=30.0,
        min_wall_thickness_mm=1.0,
    )
    assert qc_tilt.outer_radial_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_tilt.min_wall_thickness_mm == pytest.approx(-1.2, abs=1e-12)
    assert qc_tilt.lateral_wall_perforation is True
    assert qc_tilt.status == "FAIL"

    qc_off = evaluate_screw_channel_emergence(
        frustum,
        implant_platform_lps=(2.5, 0.0, -2.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=30.0,
        min_wall_thickness_mm=1.0,
    )
    assert qc_off.outer_radial_clearance_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_off.min_wall_thickness_mm == pytest.approx(-1.2, abs=1e-12)
    assert qc_off.lateral_wall_perforation is True
    assert qc_off.status == "FAIL"


def test_41_r3_p0_2_exterior_groove_under_overhang_retained_and_se3_invariant() -> None:
    # Exact AUDIT-V288R P0-2 repro: exterior buccal groove under overhang z=[8,10], tilted 15 deg
    crown = _make_grooved_overhang_crown()
    ang15 = math.radians(15.0)
    plat = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    u_imp = np.array([-math.sin(ang15), 0.0, math.cos(ang15)], dtype=np.float64)
    u_occ = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    buccal = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    qc = evaluate_screw_channel_emergence(
        crown,
        implant_platform_lps=plat,
        implant_axis_lps=u_imp,
        crown_occlusal_axis_lps=u_occ,
        channel_radius_mm=1.2,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=buccal,
    )
    expected_clr = 0.8 / math.cos(ang15)  # 0.8282209...
    assert qc.outer_radial_clearance_mm == pytest.approx(expected_clr, abs=1e-6)
    assert qc.min_wall_thickness_mm == pytest.approx(expected_clr - 1.2, abs=1e-6)
    assert qc.lateral_wall_perforation is True
    assert qc.status == "FAIL"

    # Verify SE(3) 1000mm invariance on grooved overhang crown (360-deg azimuth rays are SO(3)-equivariant)
    rot, trans = random_se3_1000mm(303)
    qc_moved = evaluate_screw_channel_emergence(
        transform_mesh(crown, rot, trans),
        implant_platform_lps=rot @ plat + trans,
        implant_axis_lps=rot @ u_imp,
        crown_occlusal_axis_lps=rot @ u_occ,
        channel_radius_mm=1.2,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=rot @ buccal,
    )
    assert qc_moved.outer_radial_clearance_mm == pytest.approx(qc.outer_radial_clearance_mm, abs=1e-9)
    assert qc_moved.min_wall_thickness_mm == pytest.approx(qc.min_wall_thickness_mm, abs=1e-9)
    assert qc_moved.lateral_wall_perforation is True
    assert qc_moved.status == "FAIL"


def test_42_r3_p1_1_40deg_occlusal_cusp_and_molar_central_fossa_pass() -> None:
    # Exact AUDIT-V288R P1-1 Repro A: 40 deg sloped occlusal cusp -> true min_wall=3.8 mm, PASS
    cusp_crown = _make_sloped_occlusal_box(tilt_deg=40.0)
    qc_a = evaluate_screw_channel_emergence(
        cusp_crown,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_a.outer_radial_clearance_mm == pytest.approx(5.0, abs=1e-12)
    assert qc_a.min_wall_thickness_mm == pytest.approx(3.8, abs=1e-12)
    assert qc_a.lateral_wall_perforation is False
    assert qc_a.emergence_zone == "occlusal_cingulum"
    assert qc_a.status == "PASS"

    # Exact AUDIT-V288R P1-1 Repro B: +-20 deg molar central fossa (40 deg dihedral), exit at x=-0.2 -> min_wall=3.6, PASS
    molar = _make_molar_central_fossa_box(cusp_deg=20.0)
    qc_b = evaluate_screw_channel_emergence(
        molar,
        implant_platform_lps=(-0.2, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.2,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc_b.outer_radial_clearance_mm == pytest.approx(4.8, abs=1e-12)
    assert qc_b.min_wall_thickness_mm == pytest.approx(3.6, abs=1e-12)
    assert qc_b.lateral_wall_perforation is False
    assert qc_b.emergence_zone == "occlusal_cingulum"
    assert qc_b.status == "PASS"


def test_43_r3_p2_1_contradictory_fail_structs_blocked_and_knife_edge_hollow_wall_preserved() -> None:
    # (a) Contradictory forged FAIL contact_map structs rejected
    cm_pass = _sample_pass_contact_map()
    all_pos = np.full(cm_pass.n_crown_vertices, 0.1, dtype=np.float64)
    all_neg = np.full(cm_pass.n_crown_vertices, -0.5, dtype=np.float64)
    for forged_cm in (
        replace(
            cm_pass,
            status="FAIL",
            occlusal_status="FAIL",
            min_occlusal_clearance_mm=0.1,
            occlusal_penetration_area_mm2=10.0,
            occlusal_signed_distances_mm=all_pos,
            occlusal_unsigned_distances_mm=np.abs(all_pos),
        ),
        replace(
            cm_pass,
            status="FAIL",
            occlusal_status="FAIL",
            min_occlusal_clearance_mm=-0.5,
            occlusal_penetration_area_mm2=0.0,
            occlusal_signed_distances_mm=all_neg,
            occlusal_unsigned_distances_mm=np.abs(all_neg),
        ),
    ):
        with pytest.raises(ProstheticStepError):
            prosthetic_contact_and_channel_qc(contact_map=forged_cm)

    # (b) Contradictory forged FAIL channel_qc structs rejected
    ch_pass = _sample_pass_channel_qc()
    for forged_ch in (
        replace(ch_pass, status="FAIL", buccal_exit_offset_mm=None, emergence_zone="facial_incisal_risk"),
        replace(
            ch_pass,
            status="FAIL",
            outer_radial_clearance_mm=10.0,
            channel_radius_mm=1.2,
            min_wall_thickness_mm=-0.5,
            lateral_wall_perforation=True,
            wall_thickness_ok=False,
            emergence_zone="non_occlusal_lateral_or_cervical",
        ),
    ):
        with pytest.raises(ProstheticStepError):
            prosthetic_contact_and_channel_qc(channel_qc=forged_ch)

    # (c) Knife-edge hollow crown sharing margin vertices does not collapse min_wall to ~0.1 mm
    knife = _make_knife_edge_hollow_crown(r_outer=4.5, r_inner=2.5, sides=32)
    qc_knife = evaluate_screw_channel_emergence(
        knife,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
    )
    # Exact perpendicular distance from inner shoulder (r=2.5, z=2.0) to 32-gon outer flare (r=2.7->4.5, z=0->2)
    # is ~1.4826 mm (shared knife-edge margin triangles would collapse centroid distance to < 0.5 mm!).
    assert qc_knife.min_wall_thickness_mm > 1.45
    assert qc_knife.min_wall_thickness_mm < 1.50
    assert qc_knife.lateral_wall_perforation is False
    assert qc_knife.status == "PASS"


# ===========================================================================
# 6. R4 Regression Closures for AUDIT-V288R2 (P0-1, P1-1 A/B, P2-1, P3-2)
# ===========================================================================


def _make_stepped_overhang_crown() -> tuple[np.ndarray, np.ndarray]:
    """Watertight stepped crown: stem [-1.5,1.5]x[-5,5]x[0,5] + coronal overhang [-7,7]x[-5,5]x[5,10] (vol=850)."""
    # Bottom stem ring z=0 (0..3), stem top / overhang underside inner ring z=5 (4..7),
    # overhang underside outer corners z=5 (8..11), top ring z=10 (12..15)
    v = np.array(
        [
            [-1.5, -5.0, 0.0],   # 0
            [1.5, -5.0, 0.0],    # 1
            [1.5, 5.0, 0.0],     # 2
            [-1.5, 5.0, 0.0],    # 3
            [-1.5, -5.0, 5.0],   # 4
            [1.5, -5.0, 5.0],    # 5
            [1.5, 5.0, 5.0],     # 6
            [-1.5, 5.0, 5.0],    # 7
            [-7.0, -5.0, 5.0],   # 8
            [7.0, -5.0, 5.0],    # 9
            [7.0, 5.0, 5.0],     # 10
            [-7.0, 5.0, 5.0],    # 11
            [-7.0, -5.0, 10.0],  # 12
            [7.0, -5.0, 10.0],   # 13
            [7.0, 5.0, 10.0],    # 14
            [-7.0, 5.0, 10.0],   # 15
        ],
        dtype=np.float64,
    )
    faces = [
        # Stem bottom z=0 (-z)
        [0, 2, 1],
        [0, 3, 2],
        # Stem +x/-x/+y/-y walls z=0..5
        [0, 1, 5], [0, 5, 4],  # y=-5
        [1, 2, 6], [1, 6, 5],  # x=+1.5
        [2, 3, 7], [2, 7, 6],  # y=+5
        [3, 0, 4], [3, 4, 7],  # x=-1.5
        # Flat exterior underside overhangs at z=5 (-z): left [-7,-1.5] and right [1.5,7]
        [8, 7, 4], [8, 11, 7],
        [5, 10, 9], [5, 6, 10],
        # Upper y=-5 wall z=5..10 split along x=-1.5 and x=+1.5 so edges match stem cleanly (watertight!)
        [8, 4, 12], [4, 5, 12], [5, 13, 12], [5, 9, 13],
        # Upper y=+5 wall z=5..10 split along x=-1.5 and x=+1.5
        [10, 6, 14], [6, 7, 14], [7, 15, 14], [7, 11, 15],
        # Upper x=+7 and x=-7 walls z=5..10
        [9, 10, 14], [9, 14, 13],
        [11, 8, 12], [11, 12, 15],
        # Top cap z=10 (+z)
        [12, 13, 14], [12, 14, 15],
    ]
    return v, np.asarray(faces, dtype=np.int64)


def _make_sloped_roof_hollow_box(roof_tilt_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Watertight hollow box [-5,5]^2x[0,10], inner cavity [-2,2]^2x[0,6] with roof tilted ``roof_tilt_deg``."""
    v, f = make_hollow_box(outer_half_xy=5.0, inner_half_xy=2.0, z0=0.0, z_cavity_top=6.0, z_outer_top=10.0)
    v = v.copy()
    dz = 2.0 * math.tan(math.radians(roof_tilt_deg))
    # Inner roof vertices are indices 12..15: (-2,-2,6), (2,-2,6), (2,2,6), (-2,2,6)
    v[12, 2] -= dz
    v[15, 2] -= dz
    v[13, 2] += dz
    v[14, 2] += dz
    return v, f


def test_44_r4_p0_1_stepped_overhang_crown_fails() -> None:
    # Exact AUDIT-V288R2 P0-1 repro: vertical ray outside stem pierces exterior flat underside at z=5
    stepped = _make_stepped_overhang_crown()
    for plat in ((4.0, 0.0, -2.0), (4.0, 0.0, 0.0)):
        qc = evaluate_screw_channel_emergence(
            stepped,
            implant_platform_lps=plat,
            implant_axis_lps=(0.0, 0.0, 1.0),
            crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
            channel_radius_mm=1.2,
            max_angulation_deg=20.0,
            min_wall_thickness_mm=1.0,
            buccal_dir_lps=(0.0, 1.0, 0.0),
        )
        assert qc.outer_radial_clearance_mm == pytest.approx(0.0, abs=1e-12)
        assert qc.min_wall_thickness_mm == pytest.approx(-1.2, abs=1e-12)
        assert qc.lateral_wall_perforation is True
        assert qc.status == "FAIL"


@pytest.mark.parametrize("tilt_deg", [5.0, 15.0, 25.0])
def test_45a_r4_p1_1_sloped_intaglio_roof_hollow_box_passes(tilt_deg: float) -> None:
    # Exact AUDIT-V288R2 P1-1 Repro A: 5/15/25 deg sloped intaglio ceiling -> outer_clr=5.0, min_wall=3.0, PASS
    hollow = _make_sloped_roof_hollow_box(tilt_deg)
    qc = evaluate_screw_channel_emergence(
        hollow,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc.outer_radial_clearance_mm == pytest.approx(5.0, abs=1e-12)
    assert qc.min_wall_thickness_mm == pytest.approx(3.0, abs=1e-12)
    assert qc.lateral_wall_perforation is False
    assert qc.emergence_zone == "occlusal_cingulum"
    assert qc.status == "PASS"


def test_45b_r4_p1_1_real_build_crown_on_tibase_passes() -> None:
    # Exact AUDIT-V288R2 P1-1 Repro B: real SDF-filleted build_crown_on_tibase (chimney_reach="tibase_top")
    crown_cyl = make_cylinder(radius=5.0, z0=0.0, z1=10.0, sides=48)
    tibase_cyl = make_cylinder(radius=1.8, z0=0.0, z1=4.5, sides=32)
    base_params = load_crown_tibase_params(
        gap_mm=0.1,
        min_thickness_mm=2.2,
        chimney_reach="tibase_top",
        screw_channel_enabled=False,
    )
    params_07 = replace(base_params, spacing_mm=0.7)
    res_tb = build_crown_on_tibase(
        *crown_cyl,
        *tibase_cyl,
        axis_lps=(0.0, 0.0, 1.0),
        axis_origin_lps=(0.0, 0.0, 0.0),
        params=params_07,
    )
    qc = evaluate_screw_channel_emergence(
        res_tb,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    assert qc.lateral_wall_perforation is False
    assert qc.outer_radial_clearance_mm > 3.5
    assert qc.min_wall_thickness_mm > 1.0
    assert qc.emergence_zone == "occlusal_cingulum"
    assert qc.status == "PASS"


def test_46_r4_p2_1_highres_tibase_spacing_04_fast_under_5s() -> None:
    # Exact AUDIT-V288R2 P2-1 repro: build_crown_on_tibase at spacing=0.4 (~10k-26k faces) evaluates in < 5.0s
    crown_cyl = make_cylinder(radius=5.0, z0=0.0, z1=10.0, sides=48)
    tibase_cyl = make_cylinder(radius=1.8, z0=0.0, z1=4.5, sides=32)
    base_params = load_crown_tibase_params(
        gap_mm=0.1,
        min_thickness_mm=1.25,
        chimney_reach="tibase_top",
        screw_channel_enabled=False,
    )
    params_04 = replace(base_params, spacing_mm=0.4)
    res_tb = build_crown_on_tibase(
        *crown_cyl,
        *tibase_cyl,
        axis_lps=(0.0, 0.0, 1.0),
        axis_origin_lps=(0.0, 0.0, 0.0),
        params=params_04,
    )
    t0 = time.perf_counter()
    qc = evaluate_screw_channel_emergence(
        res_tb,
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=1.0,
        buccal_dir_lps=(1.0, 0.0, 0.0),
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"High-res Ti-base ({len(res_tb.faces)} faces) took {elapsed:.2f}s >= 3.0s"
    assert qc.lateral_wall_perforation is False
    assert qc.outer_radial_clearance_mm > 4.0
    assert qc.min_wall_thickness_mm > 2.0
    assert qc.status == "PASS"


def test_47_r4_p3_2_forged_contact_area_outside_band_blocked_while_straddling_passes() -> None:
    cm_pass = _sample_pass_contact_map()
    far_pos = np.full(cm_pass.n_crown_vertices, 10.0, dtype=np.float64)
    deep_neg = np.full(cm_pass.n_crown_vertices, -5.0, dtype=np.float64)
    in_band_all = np.full(cm_pass.n_crown_vertices, 0.1, dtype=np.float64)

    # Forged contact_area=999 on FAIL when all vertices are +10.0 > hi=0.25 -> rejected!
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(
            contact_map=replace(
                cm_pass,
                status="FAIL",
                occlusal_status="FAIL",
                min_occlusal_clearance_mm=10.0,
                occlusal_penetration_area_mm2=0.0,
                occlusal_contact_area_mm2=999.0,
                occlusal_signed_distances_mm=far_pos,
                occlusal_unsigned_distances_mm=np.abs(far_pos),
            )
        )

    # Forged contact_area=999 when all vertices are -5.0 < lo=0.0 -> rejected!
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(
            contact_map=replace(
                cm_pass,
                status="FAIL",
                occlusal_status="FAIL",
                min_occlusal_clearance_mm=-5.0,
                occlusal_penetration_area_mm2=10.0,
                occlusal_contact_area_mm2=999.0,
                occlusal_signed_distances_mm=deep_neg,
                occlusal_unsigned_distances_mm=np.abs(deep_neg),
            )
        )

    # Forged contact_area=0.0 when all vertices lie inside [0.0, 0.25] -> rejected!
    with pytest.raises(ProstheticStepError):
        prosthetic_contact_and_channel_qc(
            contact_map=replace(
                cm_pass,
                occlusal_contact_area_mm2=0.0,
                occlusal_signed_distances_mm=in_band_all,
                occlusal_unsigned_distances_mm=np.abs(in_band_all),
            )
        )

    # Legitimate straddling penetration (0 vertices in [0, 0.2], yet side faces straddle [0, 0.2] -> area=1.6) PASSES readout!
    cm_straddle = compute_prosthetic_contact_map(
        make_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0)),
        antagonist_mesh=make_box((-1.0, -1.0, 1.8), (3.0, 3.0, 4.0)),
        occlusal_contact_band_mm=(0.0, 0.2),
        interproximal_contact_band_mm=(0.0, 0.2),
    )
    out = prosthetic_contact_and_channel_qc(contact_map=cm_straddle)
    assert out["status"] == "FAIL"
    assert out["contact_map"]["occlusal_contact_area_mm2"] == pytest.approx(1.6, abs=1e-12)
