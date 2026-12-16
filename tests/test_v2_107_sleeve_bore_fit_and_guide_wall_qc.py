"""Analytical, adversarial, SE(3) 1000 mm, PHI/F06, and real-case tests for V2-107.

Covers:
- ivn/sleeve_fit_qc.py (SleeveGeometrySpec, SleeveBoreFitQC, evaluate_guide_sleeve_bore_fit_qc)
- slicer/ImplantVN/ImplantVNLib/logic/guide_sleeve_qc_step.py (sleeve_bore_fit_diagnostics)
"""
from __future__ import annotations

import ast
import copy
from dataclasses import FrozenInstanceError, replace
import json
import math
import os
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "slicer" / "ImplantVN"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import ivn
from ivn import frames
from ivn.review import Artifact, ReviewGraph
from ivn.sleeve_fit_qc import (
    ALLOWED_FAILURE_REASONS,
    SleeveBoreFitQC,
    SleeveFitQCError,
    SleeveGeometrySpec,
    evaluate_guide_sleeve_bore_fit_qc,
)
try:
    from ImplantVNLib.logic.guide_sleeve_qc_step import (
        GuideSleeveQCError,
        sleeve_bore_fit_diagnostics,
    )
except ModuleNotFoundError as _exc:  # pragma: no cover - fallback when pydicom absent in minimal sandbox
    if _exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _mod_path = ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_sleeve_qc_step.py"
    _spec = _ilu.spec_from_file_location("guide_sleeve_qc_step", _mod_path)
    assert _spec is not None and _spec.loader is not None
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    GuideSleeveQCError = _mod.GuideSleeveQCError
    sleeve_bore_fit_diagnostics = _mod.sleeve_bore_fit_diagnostics


# ---------------------------------------------------------------------------
# Exact parametric watertight mesh builders (genus-1 annulus, C-ring, notches)
# ---------------------------------------------------------------------------

def _make_annular_ring(
    r_in: float,
    r_out: float,
    height: float,
    *,
    n_seg: int = 64,
    z_levels: tuple[float, ...] = (0.0, 4.0),
    inner_r_fn=None,
    outer_r_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed, outward-oriented, genus-1 annular sleeve housing mesh along +Z."""
    if z_levels == (0.0, 4.0) and height != 4.0:
        z_levels = (0.0, float(height))
    nz = len(z_levels)
    assert nz >= 2
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float64)

    inner_verts = np.empty((nz, n_seg, 3), dtype=np.float64)
    outer_verts = np.empty((nz, n_seg, 3), dtype=np.float64)
    for iz, zv in enumerate(z_levels):
        for ia, th in enumerate(angles):
            ri = float(inner_r_fn(iz, ia, th, zv)) if inner_r_fn is not None else float(r_in)
            ro = float(outer_r_fn(iz, ia, th, zv)) if outer_r_fn is not None else float(r_out)
            ct, st = math.cos(th), math.sin(th)
            inner_verts[iz, ia] = (ri * ct, ri * st, zv)
            outer_verts[iz, ia] = (ro * ct, ro * st, zv)

    verts = np.vstack((inner_verts.reshape(-1, 3), outer_verts.reshape(-1, 3)))
    out_off = nz * n_seg

    def idx_in(iz: int, ia: int) -> int:
        return iz * n_seg + (ia % n_seg)

    def idx_out(iz: int, ia: int) -> int:
        return out_off + iz * n_seg + (ia % n_seg)

    faces: list[tuple[int, int, int]] = []
    # Outer cylinder wall (outward normal = +e_r)
    for iz in range(nz - 1):
        for ia in range(n_seg):
            a = idx_out(iz, ia)
            b = idx_out(iz, ia + 1)
            c = idx_out(iz + 1, ia + 1)
            d = idx_out(iz + 1, ia)
            faces.append((a, b, c))
            faces.append((a, c, d))

    # Inner bore wall (outward normal = -e_r, pointing into empty bore)
    for iz in range(nz - 1):
        for ia in range(n_seg):
            a = idx_in(iz, ia)
            b = idx_in(iz, ia + 1)
            c = idx_in(iz + 1, ia + 1)
            d = idx_in(iz + 1, ia)
            faces.append((a, c, b))
            faces.append((a, d, c))

    # Bottom annular cap at z_levels[0] (outward normal = -Z)
    for ia in range(n_seg):
        i0 = idx_in(0, ia)
        i1 = idx_in(0, ia + 1)
        o0 = idx_out(0, ia)
        o1 = idx_out(0, ia + 1)
        faces.append((i0, i1, o1))
        faces.append((i0, o1, o0))

    # Top annular cap at z_levels[-1] (outward normal = +Z)
    top = nz - 1
    for ia in range(n_seg):
        i0 = idx_in(top, ia)
        i1 = idx_in(top, ia + 1)
        o0 = idx_out(top, ia)
        o1 = idx_out(top, ia + 1)
        faces.append((i0, o1, i1))
        faces.append((i0, o0, o1))

    return verts, np.asarray(faces, dtype=np.int64)


def _make_slotted_c_ring(
    r_in: float,
    r_out: float,
    height: float,
    slot_width_mm: float,
    *,
    n_seg: int = 72,
    slot_center_rad: float = 0.37,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed, watertight genus-0 C-ring with an exact vertical slot of width slot_width_mm at r_in."""
    half_gap = math.asin(min(0.99, (0.5 * slot_width_mm) / r_in))
    angles = np.linspace(slot_center_rad + half_gap, slot_center_rad + 2.0 * math.pi - half_gap, n_seg + 1)
    # Cross-section per angle: [0]=in_bot, [1]=out_bot, [2]=out_top, [3]=in_top
    pts = np.empty((n_seg + 1, 4, 3), dtype=np.float64)
    radii = np.array([r_in, r_out, r_out, r_in], dtype=np.float64)
    zs = np.array([0.0, 0.0, height, height], dtype=np.float64)
    pts[:, :, 0] = np.cos(angles)[:, None] * radii[None, :]
    pts[:, :, 1] = np.sin(angles)[:, None] * radii[None, :]
    pts[:, :, 2] = zs[None, :]

    faces: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        for j in range(4):
            a = 4 * i + j
            b = 4 * i + (j + 1) % 4
            faces.append((a, a + 4, b + 4))
            faces.append((a, b + 4, b))
    end = 4 * n_seg
    # Close both vertical slot cut planes with outward normals
    faces.extend(((0, 1, 2), (0, 2, 3), (end, end + 2, end + 1), (end, end + 3, end + 2)))
    return pts.reshape(-1, 3), np.asarray(faces, dtype=np.int64)


def _make_box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.int64,
    )
    return v, f


def _make_solid_cylinder(
    radius: float,
    z0: float,
    z1: float,
    *,
    n_seg: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float64)
    bot = np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.full(n_seg, z0)))
    top = np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.full(n_seg, z1)))
    centers = np.array([[0.0, 0.0, z0], [0.0, 0.0, z1]], dtype=np.float64)
    v = np.vstack((bot, top, centers))
    c_bot = 2 * n_seg
    c_top = 2 * n_seg + 1
    faces: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        faces.append((i, j, n_seg + j))
        faces.append((i, n_seg + j, n_seg + i))
        faces.append((c_bot, j, i))
        faces.append((c_top, n_seg + i, n_seg + j))
    return v, np.asarray(faces, dtype=np.int64)


def _merge_meshes(
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    va, fa = a
    vb, fb = b
    return np.vstack((va, vb)), np.vstack((fa, fb + len(va)))


def _default_spec(**overrides) -> SleeveGeometrySpec:
    params = dict(
        sleeve_id="SLV-36",
        center_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        outer_diameter_mm=5.0,
        inner_diameter_mm=3.0,
        height_mm=4.0,
        radial_fit_clearance_mm=0.05,
        min_radial_fit_clearance_mm=0.02,
        max_radial_fit_clearance_mm=0.12,
        min_surrounding_wall_mm=1.50,
        max_axis_tilt_deg=2.0,
        max_axial_offset_mm=0.25,
    )
    params.update(overrides)
    return SleeveGeometrySpec(**params)


def _apply_se3(
    verts: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot
    m[:3, 3] = trans
    frames.assert_rigid(m, name="test_se3")
    return frames.apply(m, verts)


def _transform_spec(
    spec: SleeveGeometrySpec,
    rot: np.ndarray,
    trans: np.ndarray,
) -> SleeveGeometrySpec:
    c = rot @ np.asarray(spec.center_lps, dtype=np.float64) + trans
    a = rot @ np.asarray(spec.axis_lps, dtype=np.float64)
    return replace(
        spec,
        center_lps=(float(c[0]), float(c[1]), float(c[2])),
        axis_lps=(float(a[0]), float(a[1]), float(a[2])),
    )


def _real_bundle_smoke(case_name: str) -> None:
    """Smoke-test sleeve bore fit QC & chairside diagnostics on real_lower / real_upper CBCT_LPS frames."""
    from ImplantVNLib.logic.implant_edit import estimated_view_pose
    from ImplantVNLib.logic.real_sample import attach_segmentation, load_real_bundle, real_bundle_dir
    from ImplantVNLib.logic.real_segmentation import load_segmentation
    from ImplantVNLib.logic.workflow_gate import WorkflowGate

    bundle_env = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    case_dir = (Path(bundle_env) / case_name) if bundle_env else real_bundle_dir(case_name)
    if not (case_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"Real demo bundle not available at {case_dir}")

    bundle = attach_segmentation(load_real_bundle(case_dir), load_segmentation(case_dir))
    pose = estimated_view_pose(bundle)
    platform = np.asarray(pose.platform_lps, dtype=np.float64)
    imp_axis = np.asarray(pose.axis_lps, dtype=np.float64)
    imp_axis = imp_axis / float(np.linalg.norm(imp_axis))

    # Place sleeve coronally along -imp_axis at 4.0 mm offset from planned platform
    sleeve_axis = -imp_axis
    sleeve_center = platform + 4.0 * sleeve_axis
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(sleeve_axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(sleeve_axis, ref)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(sleeve_axis, e1)
    rot_local_to_lps = np.column_stack((e1, e2, sleeve_axis))
    pose_mat = np.eye(4, dtype=np.float64)
    pose_mat[:3, :3] = rot_local_to_lps
    pose_mat[:3, 3] = sleeve_center
    frames.assert_rigid(pose_mat, name=f"{case_name}_sleeve_pose")

    spec = _default_spec(
        sleeve_id=f"SLV-{case_name}",
        center_lps=tuple(float(x) for x in sleeve_center),
        axis_lps=tuple(float(x) for x in sleeve_axis),
    )

    # 1. Exact passing guide collar placed in real_lower / real_upper CBCT_LPS frame
    v_loc, f_loc = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64)
    v_lps = frames.apply(pose_mat, v_loc)
    qc_pass = evaluate_guide_sleeve_bore_fit_qc(
        v_lps,
        f_loc,
        spec,
        planned_implant_axis_lps=imp_axis,
        planned_platform_lps=platform,
        expected_offset_mm=4.0,
    )
    assert qc_pass.status == "PASS"
    assert qc_pass.failure_reasons == ()
    assert qc_pass.azimuthal_enclosure_deg == 360.0
    assert qc_pass.measured_axis_tilt_deg == 0.0
    assert qc_pass.measured_axial_offset_error_mm == 0.0

    # 2. 0.1 mm vertical slot FAIL in same real CBCT_LPS frame
    v_slot_loc, f_slot_loc = _make_slotted_c_ring(2.55, 4.55, 4.0, slot_width_mm=0.1, n_seg=72)
    v_slot_lps = frames.apply(pose_mat, v_slot_loc)
    qc_slot = evaluate_guide_sleeve_bore_fit_qc(
        v_slot_lps,
        f_slot_loc,
        replace(spec, sleeve_id=f"SLV-{case_name}-slot"),
        planned_implant_axis_lps=imp_axis,
        planned_platform_lps=platform,
        expected_offset_mm=4.0,
    )
    assert qc_slot.status == "FAIL"
    assert "BORE_INCOMPLETE_ENCLOSURE" in qc_slot.failure_reasons

    # 3. Chairside diagnostics with ReviewGraph immutability + allow_nan=False JSON
    gate = WorkflowGate()
    snap_before = (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        copy.deepcopy(gate.graph.log),
    )
    diag = sleeve_bore_fit_diagnostics([qc_pass, qc_slot], case_tag=case_name, review_graph=gate.graph)
    snap_after = (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        copy.deepcopy(gate.graph.log),
    )
    assert snap_after == snap_before
    assert diag["overall_status"] == "FAIL"
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag
    print(
        case_name,
        "PASS wall=", round(qc_pass.measured_min_surrounding_wall_mm, 4),
        "SLOT enc=", round(qc_slot.azimuthal_enclosure_deg, 3),
        "RG immutable OK",
        flush=True,
    )


if __name__ == "__main__":
    # Headless PythonSlicer 3.9.10 entrypoint (no pytest required in Slicer runtime)
    assert Path(ivn.__file__).resolve().parent == ROOT / "ivn"
    print("PYTHON:", sys.version, "IVN:", ivn.__file__, flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # Core analytical probes inside PythonSlicer
        v_ok, f_ok = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64)
        qc_ok = evaluate_guide_sleeve_bore_fit_qc(v_ok, f_ok, _default_spec())
        assert qc_ok.status == "PASS"
        d_ok = sleeve_bore_fit_diagnostics(qc_ok, case_tag="huấn_luyện_mô_hình")
        assert d_ok["overall_status"] == "PASS"
        assert json.loads(json.dumps(d_ok, allow_nan=False)) == d_ok
        for cname in ("real_lower", "real_upper"):
            _real_bundle_smoke(cname)
    print("PYTHONSLICER_39_V2_107_OK", flush=True)
    raise SystemExit(0)


import pytest


# ---------------------------------------------------------------------------
# 1. Exact analytical annular ring PASS + polygonal chord interference
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_seg", [36, 64, 128])
def test_exact_annular_ring_analytical_pass(n_seg: int) -> None:
    r_in, r_out, height = 2.55, 4.55, 4.0
    v, f = _make_annular_ring(r_in, r_out, height, n_seg=n_seg)
    spec = _default_spec()
    qc = evaluate_guide_sleeve_bore_fit_qc(
        v,
        f,
        spec,
        planned_implant_axis_lps=(0.0, 0.0, 1.0),
        planned_platform_lps=(0.0, 0.0, -5.0),
        expected_offset_mm=5.0,
    )
    cos_half = math.cos(math.pi / n_seg)
    exp_min_r = r_in * cos_half
    exp_max_r = r_in
    exp_wall = (r_out - r_in) * cos_half

    assert type(qc) is SleeveBoreFitQC
    assert qc.status == "PASS"
    assert qc.failure_reasons == ()
    assert qc.topology_valid is True
    assert qc.topology_issues == ()
    assert qc.self_intersections_checked is True
    assert qc.n_self_intersections == 0
    assert qc.measured_min_bore_radius_mm == pytest.approx(exp_min_r, abs=1e-12)
    assert qc.measured_max_bore_radius_mm == pytest.approx(exp_max_r, abs=1e-12)
    assert qc.measured_min_radial_clearance_mm == pytest.approx(exp_min_r - 2.5, abs=1e-12)
    assert qc.measured_max_radial_clearance_mm == pytest.approx(exp_max_r - 2.5, abs=1e-12)
    assert qc.azimuthal_enclosure_deg == pytest.approx(360.0, abs=1e-12)
    assert qc.measured_min_surrounding_wall_mm == pytest.approx(exp_wall, abs=1e-12)
    assert qc.measured_axis_tilt_deg == 0.0
    assert qc.measured_axial_offset_mm == pytest.approx(5.0, abs=1e-12)
    assert qc.measured_axial_offset_error_mm == 0.0
    assert qc.measured_lateral_offset_mm == 0.0
    qc.validate()

    with pytest.raises(FrozenInstanceError):
        qc.status = "FAIL"  # type: ignore[misc]


def test_coarse_polygon_chord_encroachment_caught_continuously() -> None:
    # Octagon bore with vertex radius 2.55 mm has chord midpoint apothem 2.55*cos(pi/8)=2.35589 < 2.50 mm!
    v, f = _make_annular_ring(2.55, 5.0, 4.0, n_seg=8)
    qc = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())
    assert qc.status == "FAIL"
    assert "BORE_INTERFERENCE" in qc.failure_reasons
    assert qc.measured_min_bore_radius_mm == pytest.approx(2.55 * math.cos(math.pi / 8), abs=1e-12)
    assert qc.measured_min_radial_clearance_mm < 0.0


# ---------------------------------------------------------------------------
# 2. 0.05 mm narrow mid-bore protrusion / diaphragm / solid-block FAIL
# ---------------------------------------------------------------------------

def test_0p05mm_narrow_mid_bore_burr_caught_between_slices() -> None:
    # Narrow 0.05 mm tall axial band at z in [1.975, 2.025] poking inward by 0.05 mm inside sleeve OD (r=2.45)
    z_levels = (0.0, 1.975, 2.0, 2.025, 4.0)

    def burr_inner_r(iz: int, ia: int, _th: float, _zv: float) -> float:
        if iz == 2 and ia == 7:
            return 2.45  # 0.05 mm interference into OD=5.0 (r_outer=2.50)
        return 2.55

    v, f = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64, z_levels=z_levels, inner_r_fn=burr_inner_r)
    qc = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("BORE_INTERFERENCE",)
    assert qc.measured_min_bore_radius_mm == pytest.approx(2.45, abs=1e-12)
    assert qc.measured_min_radial_clearance_mm == pytest.approx(-0.05, abs=1e-12)
    assert qc.azimuthal_enclosure_deg == pytest.approx(360.0, abs=1e-12)
    assert qc.measured_min_surrounding_wall_mm >= 1.50


def test_0p05mm_thin_offgrid_diaphragm_and_undrilled_solid_cylinder_fail() -> None:
    # A. 0.05 mm thick closed diaphragm at off-grid z in [1.373, 1.423] inside annular ring
    ring = _make_annular_ring(2.55, 4.55, 4.0, n_seg=48)
    diaphragm = _make_solid_cylinder(2.0, 1.373, 1.423, n_seg=24)
    v_comb, f_comb = _merge_meshes(ring, diaphragm)
    qc_dia = evaluate_guide_sleeve_bore_fit_qc(v_comb, f_comb, _default_spec())
    assert qc_dia.status == "FAIL"
    assert "BORE_INTERFERENCE" in qc_dia.failure_reasons
    assert qc_dia.measured_min_bore_radius_mm == 0.0
    assert qc_dia.measured_min_radial_clearance_mm == pytest.approx(-2.5, abs=1e-12)

    # B. Un-drilled solid cylinder spanning z in [-2.0, 6.0] (end caps outside [0, 4.0]!)
    v_sol, f_sol = _make_solid_cylinder(5.0, -2.0, 6.0, n_seg=36)
    qc_sol = evaluate_guide_sleeve_bore_fit_qc(v_sol, f_sol, _default_spec())
    assert qc_sol.status == "FAIL"
    assert "BORE_INTERFERENCE" in qc_sol.failure_reasons
    assert qc_sol.measured_min_bore_radius_mm == 0.0
    assert qc_sol.measured_min_radial_clearance_mm == pytest.approx(-2.5, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Oversized bore FAIL (uniform & locally recessed pocket)
# ---------------------------------------------------------------------------

def test_oversized_bore_uniform_and_local_recess_fail() -> None:
    # Uniformly oversized bore: r_in = 2.85 mm (clearance 0.35 > max 0.12)
    v_u, f_u = _make_annular_ring(2.85, 5.0, 4.0, n_seg=64)
    qc_u = evaluate_guide_sleeve_bore_fit_qc(v_u, f_u, _default_spec())
    assert qc_u.status == "FAIL"
    assert qc_u.failure_reasons == ("BORE_OVERSIZED_CLEARANCE",)
    assert qc_u.measured_max_radial_clearance_mm == pytest.approx(0.35, abs=1e-12)
    assert qc_u.azimuthal_enclosure_deg == pytest.approx(360.0, abs=1e-12)

    # Local recess on one azimuth sector: mostly r_in=2.55, pocket at r_in=2.85 (clearance 0.35 > 0.12)
    def pocket_inner_r(_iz: int, ia: int, _th: float, _zv: float) -> float:
        return 2.85 if 10 <= ia <= 14 else 2.55

    v_p, f_p = _make_annular_ring(2.55, 5.0, 4.0, n_seg=64, inner_r_fn=pocket_inner_r)
    qc_p = evaluate_guide_sleeve_bore_fit_qc(v_p, f_p, _default_spec())
    assert qc_p.status == "FAIL"
    assert "BORE_OVERSIZED_CLEARANCE" in qc_p.failure_reasons
    assert qc_p.measured_min_radial_clearance_mm == pytest.approx(2.55 * math.cos(math.pi / 64) - 2.5, abs=1e-6)
    assert qc_p.measured_max_radial_clearance_mm == pytest.approx(0.35, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. 0.1 mm vertical split slot & partial-height BORE_INCOMPLETE_ENCLOSURE FAIL
# ---------------------------------------------------------------------------

def test_0p1mm_vertical_split_slot_caught_as_incomplete_enclosure() -> None:
    r_in, r_out, height, slot_w = 2.55, 4.55, 4.0, 0.1
    v, f = _make_slotted_c_ring(r_in, r_out, height, slot_width_mm=slot_w, n_seg=72)
    qc = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())
    expected_gap_deg = math.degrees(2.0 * math.asin((0.5 * slot_w) / r_in))
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("BORE_INCOMPLETE_ENCLOSURE",)
    assert qc.topology_valid is True
    assert qc.azimuthal_enclosure_deg == pytest.approx(360.0 - expected_gap_deg, abs=1e-9)
    assert qc.measured_min_surrounding_wall_mm >= 1.50


def test_0p1mm_slot_not_masked_by_distant_arch_wall_and_short_housing_fails() -> None:
    # A. Slotted C-ring with a distant closed box sitting 15 mm away directly facing the slot
    c_ring = _make_slotted_c_ring(2.55, 4.55, 4.0, slot_width_mm=0.1, n_seg=72, slot_center_rad=0.0)
    far_wall = _make_box_mesh((15.0, -5.0, -1.0), (20.0, 5.0, 5.0))
    v_m, f_m = _merge_meshes(c_ring, far_wall)
    qc_m = evaluate_guide_sleeve_bore_fit_qc(v_m, f_m, _default_spec())
    assert qc_m.status == "FAIL"
    assert "BORE_INCOMPLETE_ENCLOSURE" in qc_m.failure_reasons
    assert qc_m.azimuthal_enclosure_deg < 359.0

    # B. Short sleeve housing covering only z in [0, 3.0] when spec height_mm = 4.0
    v_s, f_s = _make_annular_ring(2.55, 4.55, 3.0, n_seg=64, z_levels=(0.0, 3.0))
    qc_s = evaluate_guide_sleeve_bore_fit_qc(v_s, f_s, _default_spec(height_mm=4.0))
    assert qc_s.status == "FAIL"
    assert "BORE_INCOMPLETE_ENCLOSURE" in qc_s.failure_reasons
    assert qc_s.azimuthal_enclosure_deg == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 5. 0.25 mm outer collar thin notch FAIL
# ---------------------------------------------------------------------------

def test_0p25mm_outer_collar_local_thin_notch_caught() -> None:
    # Local single-vertex dimple at z = 1.73 pushing outer wall inward to r = 2.80 (wall = 0.25 mm < 1.50)
    z_levels = (0.0, 1.48, 1.73, 1.98, 4.0)

    def notch_outer_r(iz: int, ia: int, _th: float, _zv: float) -> float:
        if iz == 2 and ia == 19:
            return 2.55 + 0.25  # exact 0.25 mm wall thickness at dimple vertex!
        return 4.55

    v, f = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64, z_levels=z_levels, outer_r_fn=notch_outer_r)
    qc = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("SURROUNDING_WALL_THIN",)
    assert qc.measured_min_surrounding_wall_mm == pytest.approx(0.25, abs=1e-6)
    assert qc.azimuthal_enclosure_deg == pytest.approx(360.0, abs=1e-12)


def test_0p25mm_vertical_groove_outer_notch_caught() -> None:
    def groove_outer_r(_iz: int, ia: int, _th: float, _zv: float) -> float:
        return 2.55 + 0.25 if ia == 3 else 4.55

    v, f = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64, outer_r_fn=groove_outer_r)
    qc = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("SURROUNDING_WALL_THIN",)
    assert qc.measured_min_surrounding_wall_mm == pytest.approx(0.25, abs=1e-3)


def test_exact_threshold_boundary_se3_1000mm_stability() -> None:
    r_in, r_out, height, n_seg = 2.55, 4.55, 4.0, 64
    cos_h = math.cos(math.pi / n_seg)
    exact_min_clr = r_in * cos_h - 2.5
    exact_max_clr = r_in - 2.5
    exact_wall = (r_out - r_in) * cos_h

    spec0 = _default_spec(
        radial_fit_clearance_mm=exact_max_clr,
        min_radial_fit_clearance_mm=exact_min_clr,
        max_radial_fit_clearance_mm=exact_max_clr,
        min_surrounding_wall_mm=exact_wall,
    )
    v0, f0 = _make_annular_ring(r_in, r_out, height, n_seg=n_seg)
    qc0 = evaluate_guide_sleeve_bore_fit_qc(v0, f0, spec0)
    assert qc0.status == "PASS"

    rot = Rotation.from_euler("zyx", (73.0, -41.0, 159.0), degrees=True).as_matrix()
    trans = np.array([750.0, -680.0, 420.0], dtype=np.float64)
    assert float(np.linalg.norm(trans)) > 1000.0
    v1 = _apply_se3(v0, rot, trans)
    spec1 = _transform_spec(spec0, rot, trans)
    qc1 = evaluate_guide_sleeve_bore_fit_qc(v1, f0, spec1)
    assert qc1.status == "PASS"
    assert qc1.failure_reasons == ()
    assert abs(qc1.measured_min_surrounding_wall_mm - qc0.measured_min_surrounding_wall_mm) < 1e-11
    assert abs(qc1.measured_min_radial_clearance_mm - qc0.measured_min_radial_clearance_mm) < 1e-11


# ---------------------------------------------------------------------------
# 6. Axis tilt & axial offset QC (PASS / FAIL / antiparallel / fail-closed)
# ---------------------------------------------------------------------------

def test_axis_tilt_and_axial_offset_qc() -> None:
    v, f = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64)
    spec = _default_spec(max_axis_tilt_deg=2.0, max_axial_offset_mm=0.25)

    # Antiparallel implant axis (platform->apex opposite coronal sleeve axis) -> 0.0 deg coaxial PASS
    qc_anti = evaluate_guide_sleeve_bore_fit_qc(
        v, f, spec,
        planned_implant_axis_lps=(0.0, 0.0, -1.0),
        planned_platform_lps=(0.0, 0.0, -6.0),
        expected_offset_mm=6.0,
    )
    assert qc_anti.status == "PASS"
    assert qc_anti.measured_axis_tilt_deg == 0.0
    assert qc_anti.measured_axial_offset_error_mm == 0.0

    # Tilt 3.0 deg > 2.0 deg -> AXIS_TILT_EXCEEDED
    tilt_rad = math.radians(3.0)
    qc_tilt = evaluate_guide_sleeve_bore_fit_qc(
        v, f, spec,
        planned_implant_axis_lps=(math.sin(tilt_rad), 0.0, math.cos(tilt_rad)),
    )
    assert qc_tilt.status == "FAIL"
    assert qc_tilt.failure_reasons == ("AXIS_TILT_EXCEEDED",)
    assert qc_tilt.measured_axis_tilt_deg == pytest.approx(3.0, abs=1e-12)

    # Axial offset error 0.45 mm > 0.25 mm -> AXIAL_OFFSET_EXCEEDED
    qc_off = evaluate_guide_sleeve_bore_fit_qc(
        v, f, spec,
        planned_implant_axis_lps=(0.0, 0.0, 1.0),
        planned_platform_lps=(0.0, 0.0, -5.45),
        expected_offset_mm=5.0,
    )
    assert qc_off.status == "FAIL"
    assert qc_off.failure_reasons == ("AXIAL_OFFSET_EXCEEDED",)
    assert qc_off.measured_axial_offset_mm == pytest.approx(5.45, abs=1e-12)
    assert qc_off.measured_axial_offset_error_mm == pytest.approx(0.45, abs=1e-12)

    # Missing expected_offset_mm when planned_platform_lps supplied -> fail closed
    with pytest.raises(SleeveFitQCError):
        evaluate_guide_sleeve_bore_fit_qc(v, f, spec, planned_platform_lps=(0.0, 0.0, -5.0))
    with pytest.raises(SleeveFitQCError):
        evaluate_guide_sleeve_bore_fit_qc(v, f, spec, expected_offset_mm=5.0)


def test_missing_housing_outside_sleeve_slab_is_unverifiable_unknown() -> None:
    v_far, f_far = _make_box_mesh((40.0, 40.0, 40.0), (50.0, 50.0, 50.0))
    qc = evaluate_guide_sleeve_bore_fit_qc(v_far, f_far, _default_spec())
    assert qc.status == "UNKNOWN"
    assert qc.failure_reasons == ("SLEEVE_UNVERIFIABLE",)
    assert qc.topology_valid is True
    assert qc.measured_min_radial_clearance_mm is None
    assert qc.measured_min_surrounding_wall_mm is None
    assert qc.azimuthal_enclosure_deg is None


# ---------------------------------------------------------------------------
# 7. SE(3) 1000 mm invariance (< 1e-11) across PASS, burr, slot, notch, tilt
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "euler_deg,trans_mm",
    [
        ((37.0, -53.0, 121.0), (610.0, -720.0, 490.0)),   # |t| = 1063.3 mm
        ((-113.0, 29.0, 74.0), (-800.0, 550.0, -450.0)),  # |t| = 1069.9 mm
    ],
)
def test_se3_1000mm_invariance_under_1e11(euler_deg: tuple[float, float, float], trans_mm: tuple[float, float, float]) -> None:
    rot = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    trans = np.asarray(trans_mm, dtype=np.float64)
    assert float(np.linalg.norm(trans)) > 1000.0

    # Prepare 4 distinct geometries: PASS ring, 0.05 mm burr, 0.1 mm slot, 0.25 mm outer thin notch
    v_pass, f_pass = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64)
    v_burr, f_burr = _make_annular_ring(
        2.55, 4.55, 4.0, n_seg=48, z_levels=(0.0, 1.975, 2.0, 2.025, 4.0),
        inner_r_fn=lambda iz, ia, _th, _z: 2.45 if (iz == 2 and ia == 5) else 2.55,
    )
    v_slot, f_slot = _make_slotted_c_ring(2.55, 4.55, 4.0, slot_width_mm=0.1, n_seg=64)
    v_notch, f_notch = _make_annular_ring(
        2.55, 4.55, 4.0, n_seg=48, z_levels=(0.0, 1.75, 2.0, 2.25, 4.0),
        outer_r_fn=lambda iz, ia, _th, _z: 2.80 if (iz == 2 and ia == 11) else 4.55,
    )

    spec0 = _default_spec()
    spec1 = _transform_spec(spec0, rot, trans)

    tilt_rad = math.radians(1.25)
    imp_ax0 = np.array([math.sin(tilt_rad), 0.0, math.cos(tilt_rad)], dtype=np.float64)
    plat0 = np.array([0.0, 0.0, -5.1], dtype=np.float64)
    imp_ax1 = rot @ imp_ax0
    plat1 = rot @ plat0 + trans

    for v0, f0 in ((v_pass, f_pass), (v_burr, f_burr), (v_slot, f_slot), (v_notch, f_notch)):
        v1 = _apply_se3(v0, rot, trans)
        qc0 = evaluate_guide_sleeve_bore_fit_qc(
            v0, f0, spec0, planned_implant_axis_lps=imp_ax0, planned_platform_lps=plat0, expected_offset_mm=5.0
        )
        qc1 = evaluate_guide_sleeve_bore_fit_qc(
            v1, f0, spec1, planned_implant_axis_lps=imp_ax1, planned_platform_lps=plat1, expected_offset_mm=5.0
        )
        assert qc1.status == qc0.status
        assert qc1.failure_reasons == qc0.failure_reasons
        for field_name in (
            "measured_min_bore_radius_mm",
            "measured_max_bore_radius_mm",
            "measured_min_radial_clearance_mm",
            "measured_max_radial_clearance_mm",
            "azimuthal_enclosure_deg",
            "measured_min_surrounding_wall_mm",
            "measured_axis_tilt_deg",
            "measured_axial_offset_mm",
            "measured_axial_offset_error_mm",
            "measured_lateral_offset_mm",
        ):
            val0 = getattr(qc0, field_name)
            val1 = getattr(qc1, field_name)
            assert (val0 is None) == (val1 is None)
            if val0 is not None:
                assert abs(val1 - val0) < 1e-11, f"{field_name} drift={abs(val1 - val0)}"


# ---------------------------------------------------------------------------
# 8. Full mesh topology & orientation gate rejection
# ---------------------------------------------------------------------------

def test_topology_gate_rejects_flipped_nonmanifold_inverted_open_degenerate_selfint() -> None:
    spec = _default_spec()
    v_base, f_base = _make_annular_ring(2.55, 4.55, 4.0, n_seg=24)

    # 1. Single flipped face -> duplicate directed half-edge
    f_flip = f_base.copy()
    f_flip[0] = f_flip[0, ::-1]
    qc_flip = evaluate_guide_sleeve_bore_fit_qc(v_base, f_flip, spec)
    assert qc_flip.status == "FAIL"
    assert qc_flip.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert qc_flip.topology_valid is False
    assert "DUPLICATE_DIRECTED_HALF_EDGE" in qc_flip.topology_issues
    assert qc_flip.measured_min_radial_clearance_mm is None

    # 2. Non-manifold edge (3rd triangle sharing an existing edge)
    v_nm = np.vstack((v_base, [[10.0, 10.0, 2.0]]))
    e0, e1 = int(f_base[0, 0]), int(f_base[0, 1])
    f_nm = np.vstack((f_base, [[e0, e1, len(v_base)]]))
    qc_nm = evaluate_guide_sleeve_bore_fit_qc(v_nm, f_nm, spec)
    assert qc_nm.status == "FAIL"
    assert qc_nm.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert "NON_MANIFOLD_EDGE" in qc_nm.topology_issues

    # 3. Inverted closed mesh (negative signed volume)
    f_inv = f_base[:, ::-1]
    qc_inv = evaluate_guide_sleeve_bore_fit_qc(v_base, f_inv, spec)
    assert qc_inv.status == "FAIL"
    assert qc_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert "NON_POSITIVE_COMPONENT_VOLUME" in qc_inv.topology_issues

    # 4. Multi-component mesh: valid positive ring + small inverted closed island (total vol > 0!)
    v_small, f_small = _make_box_mesh((10.0, 10.0, 0.0), (11.0, 11.0, 1.0))
    v_mc, f_mc = _merge_meshes((v_base, f_base), (v_small, f_small[:, ::-1]))
    qc_mc = evaluate_guide_sleeve_bore_fit_qc(v_mc, f_mc, spec)
    assert qc_mc.status == "FAIL"
    assert qc_mc.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert "NON_POSITIVE_COMPONENT_VOLUME" in qc_mc.topology_issues

    # 5. Open mesh (missing 1 face -> boundary edges)
    qc_open = evaluate_guide_sleeve_bore_fit_qc(v_base, f_base[1:], spec)
    assert qc_open.status == "FAIL"
    assert qc_open.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert "BOUNDARY_EDGE" in qc_open.topology_issues

    # 6. Degenerate face (repeated index / zero area)
    f_deg = np.vstack((f_base, [[0, 0, 1]]))
    qc_deg = evaluate_guide_sleeve_bore_fit_qc(v_base, f_deg, spec)
    assert qc_deg.status == "FAIL"
    assert qc_deg.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert "DEGENERATE_FACE" in qc_deg.topology_issues

    # 7. Self-intersecting mesh (two intersecting closed components)
    v_cross, f_cross = _make_box_mesh((2.0, -0.5, 1.0), (6.0, 0.5, 3.0))
    v_si, f_si = _merge_meshes((v_base, f_base), (v_cross, f_cross))
    qc_si = evaluate_guide_sleeve_bore_fit_qc(v_si, f_si, spec, check_self_intersections=True)
    assert qc_si.status == "FAIL"
    assert qc_si.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert "SELF_INTERSECTION" in qc_si.topology_issues
    assert qc_si.n_self_intersections is not None and qc_si.n_self_intersections > 0

    # 8. Pinch / non-manifold bowtie vertex (two closed tetrahedra sharing a single vertex)
    v_pinch = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0],
            [-2.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -2.0],
        ],
        dtype=np.float64,
    )
    f_pinch = np.array(
        [
            [0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3],
            [0, 5, 4], [0, 4, 6], [4, 5, 6], [5, 0, 6],
        ],
        dtype=np.int64,
    )
    qc_pinch = evaluate_guide_sleeve_bore_fit_qc(v_pinch, f_pinch, spec)
    assert qc_pinch.status == "FAIL"
    assert qc_pinch.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert "PINCH_VERTEX" in qc_pinch.topology_issues

    # 9. check_self_intersections=False sets n_self_intersections=None (never fake 0!)
    qc_nocheck = evaluate_guide_sleeve_bore_fit_qc(v_base, f_base, spec, check_self_intersections=False)
    assert qc_nocheck.status == "PASS"
    assert qc_nocheck.self_intersections_checked is False
    assert qc_nocheck.n_self_intersections is None


def test_malformed_inputs_fail_closed() -> None:
    class EvilFloat(float):
        pass

    class EvilInt(int):
        pass

    v_ok, f_ok = _make_annular_ring(2.55, 4.55, 4.0, n_seg=16)
    spec = _default_spec()

    for bad_v in (
        np.ones((4, 3), dtype=bool),
        np.array([[math.nan, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[math.inf, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[1e200, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        [[EvilFloat(1.0), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "not_a_mesh",
        None,
    ):
        with pytest.raises(SleeveFitQCError):
            evaluate_guide_sleeve_bore_fit_qc(bad_v, f_ok, spec)

    for bad_f in (
        np.zeros((1, 3), dtype=bool),
        np.array([[0, 1, 99999]], dtype=np.int64),
        [[EvilInt(0), 1, 2]],
        np.empty((0, 3), dtype=np.int64),
    ):
        with pytest.raises(SleeveFitQCError):
            evaluate_guide_sleeve_bore_fit_qc(v_ok, bad_f, spec)

    # Invalid spec parameters (zero axis, outer <= inner, inverted clearance bounds, bool, NaN)
    for bad_kw in (
        {"axis_lps": (0.0, 0.0, 0.0)},
        {"outer_diameter_mm": 3.0, "inner_diameter_mm": 3.0},
        {"outer_diameter_mm": 2.5, "inner_diameter_mm": 3.0},
        {"height_mm": 0.0},
        {"min_radial_fit_clearance_mm": -0.01},
        {"radial_fit_clearance_mm": 0.20, "max_radial_fit_clearance_mm": 0.12},
        {"min_surrounding_wall_mm": 0.0},
        {"max_axis_tilt_deg": 95.0},
        {"max_axial_offset_mm": -0.1},
        {"height_mm": True},
        {"outer_diameter_mm": EvilFloat(5.0)},
        {"height_mm": math.nan},
    ):
        with pytest.raises(SleeveFitQCError):
            _default_spec(**bad_kw)


# ---------------------------------------------------------------------------
# 9. Forged PASS / EvilStr / dict subclass / monkeypatch rejection
# ---------------------------------------------------------------------------

def test_forged_pass_evilstr_shadowing_and_monkeypatch_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    class EvilStr(str):
        pass

    class EvilFloat(float):
        pass

    class SubSpec(SleeveGeometrySpec):
        pass

    class SubQC(SleeveBoreFitQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    v_slot, f_slot = _make_slotted_c_ring(2.55, 4.55, 4.0, slot_width_mm=0.1, n_seg=64)
    qc_fail = evaluate_guide_sleeve_bore_fit_qc(v_slot, f_slot, _default_spec())
    assert qc_fail.status == "FAIL"

    # A. Direct forged PASS on failing measurements rejected by .validate() and diagnostics
    forged_pass = copy.copy(qc_fail)
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "failure_reasons", ())
    with pytest.raises(SleeveFitQCError):
        forged_pass.validate()
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(forged_pass)

    # B. EvilStr key injection in __dict__ rejected by both .validate() and diagnostics
    qc_evil_key = copy.copy(qc_fail)
    d = object.__getattribute__(qc_evil_key, "__dict__")
    st_val = d.pop("status")
    d[EvilStr("status")] = st_val
    with pytest.raises(SleeveFitQCError):
        qc_evil_key.validate()
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(qc_evil_key)

    # C. EvilStr value in sleeve_id / status / failure_reasons / case_tag rejected
    with pytest.raises(SleeveFitQCError):
        _default_spec(sleeve_id=EvilStr("SLV-36"))
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(qc_fail, case_tag=EvilStr("case"))

    qc_evil_float = copy.copy(qc_fail)
    object.__setattr__(qc_evil_float, "azimuthal_enclosure_deg", EvilFloat(qc_fail.azimuthal_enclosure_deg))
    with pytest.raises(SleeveFitQCError):
        qc_evil_float.validate()
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(qc_evil_float)

    # D. Subclasses rejected
    with pytest.raises(SleeveFitQCError):
        SubSpec(**vars(_default_spec()))
    sub_qc = SubQC(**vars(qc_fail))
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(sub_qc)

    # E. Instance .validate shadowing rejected
    qc_shadow = copy.copy(qc_fail)
    object.__setattr__(qc_shadow, "validate", lambda: None)
    with pytest.raises(SleeveFitQCError):
        SleeveBoreFitQC.validate(qc_shadow)
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(qc_shadow)

    # F. Monkeypatching class-level SleeveBoreFitQC.validate & SleeveGeometrySpec.validate STILL caught!
    monkeypatch.setattr(SleeveBoreFitQC, "validate", lambda self: None)
    monkeypatch.setattr(SleeveGeometrySpec, "validate", lambda self: None)

    v_ok, f_ok = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64)
    qc_ok = evaluate_guide_sleeve_bore_fit_qc(v_ok, f_ok, _default_spec())

    def _tamper(base: SleeveBoreFitQC, **changes) -> SleeveBoreFitQC:
        clone = copy.copy(base)
        for k, val in changes.items():
            object.__setattr__(clone, k, val)
        return clone

    # Even dataclass replace() is still blocked by __post_init__ defense-in-depth!
    with pytest.raises(SleeveFitQCError):
        replace(qc_ok, measured_min_radial_clearance_mm=0.99)

    for bad_obj in (
        forged_pass,
        qc_evil_key,
        qc_shadow,
        _tamper(qc_ok, measured_min_radial_clearance_mm=0.99),  # breaks exact bore_radius - od/2
        _tamper(qc_ok, requires_doctor_confirmation=False),
        _tamper(qc_ok, evidence_tier="APPROVED"),
        _tamper(qc_ok, review_mode="approved"),
        _tamper(qc_ok, status="FAIL", failure_reasons=("BORE_INTERFERENCE",)),
        _tamper(qc_ok, measured_min_surrounding_wall_mm=math.nan),
        _tamper(qc_ok, sleeve_id="PatientName_X"),
    ):
        with pytest.raises(GuideSleeveQCError):
            sleeve_bore_fit_diagnostics(bad_obj)

    # Tampered nested sleeve_spec (EvilStr key, non-unit axis, shadowed .validate) STILL caught!
    qc_bad_spec_key = copy.copy(qc_ok)
    bad_spec_k = copy.copy(qc_ok.sleeve_spec)
    sd = object.__getattribute__(bad_spec_k, "__dict__")
    od_v = sd.pop("outer_diameter_mm")
    sd[EvilStr("outer_diameter_mm")] = od_v
    object.__setattr__(qc_bad_spec_key, "sleeve_spec", bad_spec_k)
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(qc_bad_spec_key)

    qc_bad_spec_ax = copy.copy(qc_ok)
    bad_spec_ax = copy.copy(qc_ok.sleeve_spec)
    object.__setattr__(bad_spec_ax, "axis_lps", (0.0, 0.0, 2.0))
    object.__setattr__(qc_bad_spec_ax, "sleeve_spec", bad_spec_ax)
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(qc_bad_spec_ax)

    # Empty & duplicate sleeve batches rejected
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics([])
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics([qc_ok, qc_ok])


# ---------------------------------------------------------------------------
# 10. 45+ PHI / DICOM PS3.15 / F06 zero-echo payloads + clean Vietnamese allowlist
# ---------------------------------------------------------------------------

_ADVERSARIAL_PHI_F06_PAYLOADS: list[tuple[str, str]] = [
    ("PatientName:NguyenVanA", "NguyenVanA"),
    ("PatientID=PT99881", "PT99881"),
    ("PatientBirthDate_19850101", "19850101"),
    ("OtherPatientNames_TranB", "TranB"),
    ("OtherPatientIDs_X77", "X77"),
    ("AccessionNumber_ACC42", "ACC42"),
    ("StudyID_ST99", "ST99"),
    ("StudyDate_20261216", "20261216"),
    ("InstitutionName_ClinicABC", "ClinicABC"),
    ("ReferringPhysicianName_DrMinh", "DrMinh"),
    ("MRN-77123", "77123"),
    ("DOB_1990_05_14", "1990_05_14"),
    ("SSN-123-45-6789", "6789"),
    ("CCCD_079091001", "079091001"),
    ("CMND_241555111", "241555111"),
    ("SDT_0912345678", "0912345678"),
    ("BN-4455", "4455"),
    ("Benh_Nhan_LeVanC", "LeVanC"),
    ("Bệnh nhân Phạm Thị D", "Phạm"),
    ("Họ và tên: Trần Văn E", "Trần"),
    ("Ngày sinh 1988-03-22", "1988"),
    ("Số điện thoại 0987", "0987"),
    ("Địa chỉ Hà Nội", "Hà"),
    ("012345678", "012345678"),
    ("012-345-678", "012-345-678"),
    ("0912.345.678", "0912.345.678"),
    ("079|090|012|345", "079|090"),
    ("ID_123_456_789", "456_789"),
    ("123:456:789", "123:456"),
    ("123;456;789", "123;456"),
    ("012 345 678", "345 678"),
    ("clinic.user@hospital.vn", "hospital.vn"),
    ("2026-12-16", "2026-12-16"),
    ("16/12/2026", "16/12/2026"),
    ("1.2.840.10008.1.2.1", "1.2.840"),
    ("a1b2c3d4-e5f6-7890-abcd-ef1234567890", "ef1234567890"),
    ("../secret_case", "secret_case"),
    ("SLV\u200b36", "\u200b"),
    ("SLV\u202e36", "\u202e"),
    ("SLV-36\nINJECT", "INJECT"),
    # F06 quantitative bone density payloads
    ("HU", "HU"),
    ("HU_850", "850"),
    ("H_U", "H_U"),
    ("H-U-600", "600"),
    ("\u041dU_700", "700"),  # Cyrillic H homoglyph
    ("boneHU", "boneHU"),
    ("GV_850", "850"),
    ("gv1200", "1200"),
    ("siteGV", "siteGV"),
    ("D2", "D2"),
    ("bone_d3", "d3"),
    ("siteD2", "siteD2"),
    ("Misch_class", "Misch"),
    ("Lekholm_score", "Lekholm"),
    ("Zarb_index", "Zarb"),
    ("Hounsfield_unit", "Hounsfield"),
    ("bone_density", "density"),
    ("mật độ xương cao", "xương"),
    ("Mat_Do_Xuong", "Xuong"),
    ("m\u0061\u0323\u0302t \u0111\u006f\u0323\u0302 x\u01b0\u01a1ng", "x\u01b0\u01a1ng"),  # NFD Vietnamese F06
    ("Be\u0323\u0302nh nha\u0302n A", "nha\u0302n"),  # NFD Vietnamese PHI
]


@pytest.mark.parametrize("payload,secret", _ADVERSARIAL_PHI_F06_PAYLOADS)
def test_zero_echo_phi_dicom_f06_guard(payload: str, secret: str) -> None:
    assert len(_ADVERSARIAL_PHI_F06_PAYLOADS) >= 45
    # 1. Blocked on SleeveGeometrySpec.sleeve_id with ZERO echo
    with pytest.raises(SleeveFitQCError) as exc_spec:
        _default_spec(sleeve_id=payload)
    msg_spec = str(exc_spec.value)
    assert payload not in msg_spec
    assert secret not in msg_spec

    # 2. Blocked on sleeve_bore_fit_diagnostics case_tag with ZERO echo
    v_ok, f_ok = _make_annular_ring(2.55, 4.55, 4.0, n_seg=16)
    qc_ok = evaluate_guide_sleeve_bore_fit_qc(v_ok, f_ok, _default_spec(min_radial_fit_clearance_mm=0.0))
    with pytest.raises(GuideSleeveQCError) as exc_diag:
        sleeve_bore_fit_diagnostics(qc_ok, case_tag=payload)
    msg_diag = str(exc_diag.value)
    assert payload not in msg_diag
    assert secret not in msg_diag


@pytest.mark.parametrize(
    "clean_id",
    [
        "IMP-46",
        "SLV-36",
        "huấn_luyện_mô_hình",
        "hua\u0302\u0301n_luye\u0323\u0302n_mo\u0302_hi\u0300nh",  # NFD clean Vietnamese
        "thu_nghiem_1",
        "case",
        "máng_phẫu_thuật_46",
        "ID-1",
        "SITE-R46",
    ],
)
def test_clean_vietnamese_and_technical_ids_allowed(clean_id: str) -> None:
    v_ok, f_ok = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64)
    spec = _default_spec(sleeve_id=clean_id)
    qc = evaluate_guide_sleeve_bore_fit_qc(v_ok, f_ok, spec)
    assert qc.status == "PASS"
    diag = sleeve_bore_fit_diagnostics(qc, case_tag=clean_id)
    assert diag["overall_status"] == "PASS"
    assert diag["case_tag"] == clean_id
    assert diag["sleeves"][0]["sleeve_id"] == clean_id
    assert json.loads(json.dumps(diag, allow_nan=False, ensure_ascii=False)) == diag


# ---------------------------------------------------------------------------
# 11. ReviewGraph immutability & chairside summary schema
# ---------------------------------------------------------------------------

def test_review_graph_immutability_and_multi_sleeve_aggregation() -> None:
    graph = ReviewGraph()
    graph.add(Artifact("plan_46", "implant_plan"))
    graph.add(Artifact("guide_46", "surgical_guide", depends_on=["plan_46"]))
    graph.transition("plan_46", "under_review", by="dr_minh")

    snap_before = (
        {k: (v.state, v.version, list(v.depends_on)) for k, v in graph.a.items()},
        copy.deepcopy(graph.log),
    )

    v_ok, f_ok = _make_annular_ring(2.55, 4.55, 4.0, n_seg=64)
    qc1 = evaluate_guide_sleeve_bore_fit_qc(v_ok, f_ok, _default_spec(sleeve_id="SLV-46"))
    v_far, f_far = _make_box_mesh((50.0, 50.0, 50.0), (55.0, 55.0, 55.0))
    qc2 = evaluate_guide_sleeve_bore_fit_qc(v_far, f_far, _default_spec(sleeve_id="SLV-36"))

    diag = sleeve_bore_fit_diagnostics([qc1, qc2], case_tag="IMP-46", review_graph=graph)
    snap_after = (
        {k: (v.state, v.version, list(v.depends_on)) for k, v in graph.a.items()},
        copy.deepcopy(graph.log),
    )
    assert snap_after == snap_before
    assert diag["overall_status"] == "UNKNOWN"
    assert diag["n_sleeves"] == 2
    assert diag["n_passed"] == 1
    assert diag["n_unknown"] == 1
    assert diag["n_failed"] == 0
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["review_graph_checked"] is True
    assert diag["review_graph_artifact_count"] == 2
    assert diag["review_graph_all_approved"] is False
    assert diag["min_radial_clearance_mm"] is None  # conservative: qc2 is None
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag

    # Non-ReviewGraph rejected
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(qc1, review_graph={"a": {}})


# ---------------------------------------------------------------------------
# 12. Real SDF guide_body integration + Real-case real_lower/real_upper smoke
# ---------------------------------------------------------------------------

def test_sdf_generated_guide_body_integration() -> None:
    from ivn.decision.model import ImplantPlan
    from ivn.guide import SleeveSpec, place_sleeve
    from ivn.guide_body import FootprintSpec, build_guide_body

    # Solid anatomical block (ridge phantom) in CBCT_LPS
    v_anat, f_anat = _make_box_mesh((-10.0, -10.0, 0.0), (10.0, 10.0, 10.0))
    plan = ImplantPlan(
        implant_kind="standard",
        diameter_mm=4.0,
        length_mm=8.0,
        platform_lps=(0.0, 0.0, 1.0),
        axis_lps=(0.0, 0.0, 1.0),
        graft_type="none",
    )
    sleeve_cad = SleeveSpec(
        inner_diameter_mm=4.0,
        outer_diameter_mm=8.0,
        height_mm=4.0,
        offset_mm=2.0,
    )
    placed = place_sleeve(plan, sleeve_cad)
    fp = FootprintSpec(
        polygon_uv_mm=np.array([[-8.0, -8.0], [8.0, -8.0], [8.0, 8.0], [-8.0, 8.0]]),
        origin_lps=(0.0, 0.0, 0.0),
        insertion_axis_lps=(0.0, 0.0, 1.0),
        w_min_mm=-7.0,
        w_max_mm=3.0,
    )
    res = build_guide_body(
        v_anat,
        f_anat,
        footprint=fp,
        sleeves=[placed],
        thickness_mm=2.0,
        offset_mm=0.4,
        spacing_mm=0.4,
        bore_gap_mm=0.2,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=0.95,
        final_opening=False,
    )
    # In build_guide_body, bore radius = (4.0 + 0.2)/2 = 2.1 mm; sleeve spans z in [-5.0, -1.0] along +Z
    # Evaluate inner sleeve segment [bottom - 0.5*a, top + 0.5*a] strictly inside the cylindrical housing
    top_arr = np.asarray(placed.top_center_lps, dtype=np.float64)
    ax_arr = np.asarray(placed.axis_lps, dtype=np.float64)
    spec_sdf = SleeveGeometrySpec(
        sleeve_id="SLV-SDF-46",
        center_lps=tuple(float(x) for x in (top_arr + 0.6 * ax_arr)),
        axis_lps=tuple(float(x) for x in ax_arr),
        outer_diameter_mm=3.8,   # r_outer = 1.90 mm vs bore radius 2.10 mm -> clearance ~0.20 mm
        inner_diameter_mm=2.5,
        height_mm=2.8,
        radial_fit_clearance_mm=0.20,
        min_radial_fit_clearance_mm=0.05,
        max_radial_fit_clearance_mm=0.50,
        min_surrounding_wall_mm=1.0,
        max_axis_tilt_deg=1.0,
        max_axial_offset_mm=0.5,
    )
    qc = evaluate_guide_sleeve_bore_fit_qc(
        res.vertices,
        res.faces,
        spec_sdf,
        planned_implant_axis_lps=plan.axis_lps,
    )
    assert qc.status == "PASS"
    assert qc.topology_valid is True
    assert qc.azimuthal_enclosure_deg == pytest.approx(360.0, abs=1e-9)
    assert qc.measured_min_surrounding_wall_mm >= 1.0
    diag = sleeve_bore_fit_diagnostics(qc, case_tag="thu_nghiem_1")
    assert diag["overall_status"] == "PASS"
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag


@pytest.mark.parametrize("case_name", ["real_lower", "real_upper"])
def test_real_cases_smoke_real_lower_and_real_upper(case_name: str) -> None:
    bundle_env = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if bundle_env:
        case_dir = Path(bundle_env) / case_name
    else:
        case_dir = ROOT / "outputs" / "demo_bundles" / case_name
    if not (case_dir / "manifest.json").is_file():
        pytest.skip(f"Local real demo bundle {case_name} not mounted in test environment")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _real_bundle_smoke(case_name)


def test_python39_ast_and_zero_legacy_branding() -> None:
    banned = "".join(["ce", "ph", "vn"])
    for rel in (
        "ivn/sleeve_fit_qc.py",
        "slicer/ImplantVN/ImplantVNLib/logic/guide_sleeve_qc_step.py",
        "tests/test_v2_107_sleeve_bore_fit_and_guide_wall_qc.py",
    ):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "from __future__ import annotations" in src
        ast.parse(src, filename=rel, feature_version=(3, 9))
        assert banned not in src.lower()
