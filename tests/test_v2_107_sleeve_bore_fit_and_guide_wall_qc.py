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
import unicodedata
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
        copy.deepcopy(list(gate.graph.log)),
        gate.graph.events(),
    )
    diag = sleeve_bore_fit_diagnostics([qc_pass, qc_slot], case_tag=case_name, review_graph=gate.graph)
    snap_after = (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        copy.deepcopy(list(gate.graph.log)),
        gate.graph.events(),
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
        # R4 smoke checks inside PythonSlicer 3.9.10 (P1-1R2, P2-1R2, P2-2R2, P3-1R2)
        for bad_f06 in ("GVraw", "BONEHUraw", "boneGVraw", "H+U", "H\u25e6U", "SITE_H:U", "thang x\u00e1m 850", "x\u00e1m=850", "\u01892", "\u0126U_850", "\u0193V_850"):
            try:
                _default_spec(sleeve_id=bad_f06)
                raise AssertionError(f"Slicer F06 leak: {bad_f06!r}")
            except SleeveFitQCError as exc:
                assert "F06" in str(exc) and bad_f06 not in str(exc)
        for bad_phi in ("D  O  B", "B+N 12345", "1+2+3+4+5+6+7+8+9", "ID00100010", "0008,0014", "0008,1155", "\ua731\ua731N_1234", "\u01a4atient_1"):
            try:
                sleeve_bore_fit_diagnostics(qc_ok, case_tag=bad_phi)
                raise AssertionError(f"Slicer PHI leak: {bad_phi!r}")
            except GuideSleeveQCError as exc:
                assert bad_phi not in str(exc)
        # R5 smoke checks inside PythonSlicer 3.9.10 (all 13 AUDIT_V2107R3 P1-1R2 variants in both fields)
        for bad_r5_f06 in ("G+Vraw_850", "BONEH+U_850", "SITE_H:Uraw", "G\u00b7Vscore", "H|Umean", "G Vraw", "BONEG+V850"):
            try:
                evaluate_guide_sleeve_bore_fit_qc(v_ok, f_ok, _default_spec(sleeve_id=bad_r5_f06))
                raise AssertionError(f"Slicer R5 F06 sleeve_id leak: {bad_r5_f06!r}")
            except SleeveFitQCError as exc:
                assert "F06" in str(exc) and bad_r5_f06 not in str(exc)
            try:
                sleeve_bore_fit_diagnostics(qc_ok, case_tag=bad_r5_f06)
                raise AssertionError(f"Slicer R5 F06 case_tag leak: {bad_r5_f06!r}")
            except GuideSleeveQCError as exc:
                assert "F06" in str(exc) and bad_r5_f06 not in str(exc)
        for bad_r5_dicom in ("0x0010,0x0010", "(0x0010, 0x0020)", "0010&0010", "0010%0010", "0010!0010", "0010?0010"):
            try:
                evaluate_guide_sleeve_bore_fit_qc(v_ok, f_ok, _default_spec(sleeve_id=bad_r5_dicom))
                raise AssertionError(f"Slicer R5 DICOM sleeve_id leak: {bad_r5_dicom!r}")
            except SleeveFitQCError as exc:
                assert bad_r5_dicom not in str(exc)
            try:
                sleeve_bore_fit_diagnostics(qc_ok, case_tag=bad_r5_dicom)
                raise AssertionError(f"Slicer R5 DICOM case_tag leak: {bad_r5_dicom!r}")
            except GuideSleeveQCError as exc:
                assert bad_r5_dicom not in str(exc)
        for dup_a, dup_b in (("IMP-46", "\uff29\uff2d\uff30-46"), ("IMP-46", "IMP\u201046"), ("SLV-fi-1", "SLV-\ufb01-1")):
            qa = evaluate_guide_sleeve_bore_fit_qc(v_ok, f_ok, _default_spec(sleeve_id=dup_a))
            qb = evaluate_guide_sleeve_bore_fit_qc(v_ok, f_ok, _default_spec(sleeve_id=dup_b))
            try:
                sleeve_bore_fit_diagnostics([qa, qb])
                raise AssertionError(f"Slicer dup leak: {dup_a!r} vs {dup_b!r}")
            except GuideSleeveQCError:
                pass
        for sc in (1e80, 1e135):
            try:
                evaluate_guide_sleeve_bore_fit_qc(v_ok * sc, f_ok, _default_spec())
                raise AssertionError(f"Slicer overflow accepted: {sc}")
            except SleeveFitQCError:
                pass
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


# ---------------------------------------------------------------------------
# 13. V2-107 R2 Adversarial Audit Regression Suite (P1-1..P3-1)
# ---------------------------------------------------------------------------

def _make_sloped_collar(
    r_in0: float,
    r_in1: float,
    r_out: float,
    z0: float,
    z1: float,
    *,
    n_seg: int = 64,
    bottom_slope_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented conical/sloped-base annular collar."""
    th = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float64)
    c, s = np.cos(th), np.sin(th)
    verts = np.empty((4 * n_seg, 3), dtype=np.float64)
    for i in range(n_seg):
        verts[i] = (r_in0 * c[i], r_in0 * s[i], z0 + bottom_slope_x * r_in0 * c[i])
        verts[n_seg + i] = (r_in1 * c[i], r_in1 * s[i], z1)
        verts[2 * n_seg + i] = (r_out * c[i], r_out * s[i], z0 + bottom_slope_x * r_out * c[i])
        verts[3 * n_seg + i] = (r_out * c[i], r_out * s[i], z1)
    faces: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        faces.append((i, n_seg + j, j))
        faces.append((i, n_seg + i, n_seg + j))
        faces.append((2 * n_seg + i, 2 * n_seg + j, 3 * n_seg + j))
        faces.append((2 * n_seg + i, 3 * n_seg + j, 3 * n_seg + i))
        faces.append((i, j, 2 * n_seg + j))
        faces.append((i, 2 * n_seg + j, 2 * n_seg + i))
        faces.append((n_seg + i, 3 * n_seg + j, n_seg + j))
        faces.append((n_seg + i, 3 * n_seg + i, 3 * n_seg + j))
    return verts, np.asarray(faces, dtype=np.int64)


def _make_bent_dogleg_c_ring(
    r_vals: tuple[float, float, float, float] = (2.60, 4.30, 4.60, 6.50),
    z0: float = 0.0,
    z1: float = 5.0,
    n_th: int = 72,
) -> tuple[np.ndarray, np.ndarray]:
    """Watertight split-open C-ring collar with a bent L-shaped dog-leg exterior through-slot.

    Inner radial entry at 0..5 deg (band 0), circumferential bend 0..25 deg (band 1),
    outer exit at 20..25 deg (band 2). Every straight polar ray hits solid, yet the collar
    is topologically a genus-0 open C-ring (zero CW hole loops).
    """
    removed = {(0, 0), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (2, 4)}
    verts: list[tuple[float, float, float]] = []
    vid: dict[tuple[int, int, int], int] = {}
    for iz, zv in enumerate((z0, z1)):
        for ir, rv in enumerate(r_vals):
            for it in range(n_th):
                th = 2.0 * math.pi * it / n_th
                vid[(iz, ir, it)] = len(verts)
                verts.append((rv * math.cos(th), rv * math.sin(th), zv))
    solid = {(b, k) for b in range(3) for k in range(n_th) if (b, k) not in removed}
    faces: list[tuple[int, int, int]] = []
    for (b, k) in sorted(solid):
        kn = (k + 1) % n_th
        p00, p01, p11, p10 = vid[(0, b, k)], vid[(0, b, kn)], vid[(0, b + 1, kn)], vid[(0, b + 1, k)]
        q00, q01, q11, q10 = vid[(1, b, k)], vid[(1, b, kn)], vid[(1, b + 1, kn)], vid[(1, b + 1, k)]
        # Bottom (-Z) and Top (+Z)
        faces.append((p00, p01, p11))
        faces.append((p00, p11, p10))
        faces.append((q00, q11, q01))
        faces.append((q00, q10, q11))
        # Inner (-r) and Outer (+r)
        if b == 0 or (b - 1, k) not in solid:
            faces.append((p00, q01, p01))
            faces.append((p00, q00, q01))
        if b == 2 or (b + 1, k) not in solid:
            faces.append((p10, p11, q11))
            faces.append((p10, q11, q10))
        # -theta cut wall (outward normal -e_theta) and +theta cut wall (outward normal +e_theta)
        if (b, (k - 1) % n_th) not in solid:
            faces.append((p00, p10, q10))
            faces.append((p00, q10, q00))
        if (b, kn) not in solid:
            faces.append((p11, p01, q01))
            faces.append((p11, q01, q11))
    f_arr = np.asarray(faces, dtype=np.int64)
    u, inv = np.unique(f_arr, return_inverse=True)
    return np.asarray(verts, dtype=np.float64)[u], inv.reshape(-1, 3)


def test_r2_p1_1_conical_bore_oversizing_and_se3_invariance() -> None:
    spec = _default_spec(
        height_mm=5.0,
        min_radial_fit_clearance_mm=0.02,
        max_radial_fit_clearance_mm=0.25,
        min_surrounding_wall_mm=1.20,
    )
    # Smooth n=256 conical bore 2.56 -> 2.92 mm (true max_clr = 0.42 mm vs 0.25 mm limit)
    v256, f256 = _make_sloped_collar(2.56, 2.92, 4.50, 0.0, 5.0, n_seg=256)
    qc256 = evaluate_guide_sleeve_bore_fit_qc(v256, f256, spec)
    assert qc256.status == "FAIL"
    assert "BORE_OVERSIZED_CLEARANCE" in qc256.failure_reasons
    assert qc256.measured_max_radial_clearance_mm == pytest.approx(0.42, abs=1e-4)

    # n=64 & n=128 conical bore 2.56 -> 2.80 mm (true max_clr = 0.30 mm) across 6 SE(3) 1000 mm poses
    for n_seg in (64, 128):
        vc, fc = _make_sloped_collar(2.56, 2.80, 4.50, 0.0, 5.0, n_seg=n_seg)
        qc0 = evaluate_guide_sleeve_bore_fit_qc(vc, fc, spec)
        assert qc0.status == "FAIL"
        assert "BORE_OVERSIZED_CLEARANCE" in qc0.failure_reasons
        assert qc0.measured_max_radial_clearance_mm == pytest.approx(0.30, abs=1e-4)
        for seed in range(6):
            rng = np.random.default_rng(1070 + n_seg + seed)
            rot = Rotation.random(random_state=rng).as_matrix()
            t = rng.uniform(-1000.0, 1000.0, size=3)
            vt = vc @ rot.T + t[None, :]
            sp_t = replace(
                spec,
                center_lps=tuple(float(x) for x in t),
                axis_lps=tuple(float(x) for x in (rot @ np.array(spec.axis_lps))),
            )
            qct = evaluate_guide_sleeve_bore_fit_qc(vt, fc, sp_t)
            assert qct.status == "FAIL"
            assert qct.failure_reasons == qc0.failure_reasons
            assert abs(qct.measured_max_radial_clearance_mm - qc0.measured_max_radial_clearance_mm) < 1e-11


def test_r2_p1_1_distant_arch_wall_through_slot_does_not_corrupt_collar_wall() -> None:
    spec = _default_spec(height_mm=5.0, min_surrounding_wall_mm=1.20)
    slot_w = 2.0 * 2.60 * math.sin(math.radians(5.0))
    vs, fs = _make_slotted_c_ring(2.60, 4.20, 5.0, slot_w, n_seg=72, slot_center_rad=0.0)
    vb, fb = _make_box_mesh((15.0, -5.0, 0.0), (15.40, 5.0, 5.0))
    qc = evaluate_guide_sleeve_bore_fit_qc(np.vstack((vs, vb)), np.vstack((fs, fb + len(vs))), spec)
    assert qc.topology_valid is True
    assert qc.status == "FAIL"
    assert "BORE_INCOMPLETE_ENCLOSURE" in qc.failure_reasons
    assert "SURROUNDING_WALL_THIN" not in qc.failure_reasons
    assert qc.measured_min_surrounding_wall_mm == pytest.approx(1.60 * math.cos(math.pi / 72), abs=0.02)


def test_r2_p1_2_sloped_gingival_base_and_2deg_tilted_bore_no_false_axis_blocked() -> None:
    spec = _default_spec(
        height_mm=5.0,
        min_radial_fit_clearance_mm=0.02,
        max_radial_fit_clearance_mm=0.25,
        min_surrounding_wall_mm=1.20,
    )
    # 8.5 deg sloped gingival base cutting z=0 (z_bot = 0.15*x): open centerline must NOT report min_r=0 or SLEEVE_UNVERIFIABLE
    v_sl, f_sl = _make_sloped_collar(2.60, 2.60, 4.20, 0.0, 5.0, n_seg=64, bottom_slope_x=0.15)
    qc_sl = evaluate_guide_sleeve_bore_fit_qc(v_sl, f_sl, spec)
    assert qc_sl.topology_valid is True
    assert "BORE_INTERFERENCE" not in qc_sl.failure_reasons
    assert "SLEEVE_UNVERIFIABLE" not in qc_sl.failure_reasons
    assert qc_sl.measured_min_bore_radius_mm == pytest.approx(2.60 * math.cos(math.pi / 64), abs=1e-4)
    assert qc_sl.measured_min_surrounding_wall_mm is not None

    # 8.5 deg sloped gingival base strictly below z=0 (z_bot = -0.65 + 0.15*x): full PASS
    v_sl_ok, f_sl_ok = _make_sloped_collar(2.60, 2.60, 4.20, -0.65, 5.0, n_seg=64, bottom_slope_x=0.15)
    qc_sl_ok = evaluate_guide_sleeve_bore_fit_qc(v_sl_ok, f_sl_ok, spec)
    assert qc_sl_ok.status == "PASS"
    assert qc_sl_ok.azimuthal_enclosure_deg == pytest.approx(360.0, abs=1e-9)

    # Exact-height [0, 5] bore tilted 2.0 deg: open centerline (wn_axis==0) must NOT report min_r=0 or SLEEVE_UNVERIFIABLE
    v_cyl, f_cyl = _make_sloped_collar(2.60, 2.60, 4.20, 0.0, 5.0, n_seg=64)
    ang = math.radians(2.0)
    rot_y = np.array([[math.cos(ang), 0.0, math.sin(ang)], [0.0, 1.0, 0.0], [-math.sin(ang), 0.0, math.cos(ang)]])
    qc_tilt = evaluate_guide_sleeve_bore_fit_qc(v_cyl @ rot_y.T, f_cyl, spec)
    assert qc_tilt.topology_valid is True
    assert "SLEEVE_UNVERIFIABLE" not in qc_tilt.failure_reasons
    assert qc_tilt.measured_min_bore_radius_mm is not None and qc_tilt.measured_min_bore_radius_mm > 2.40
    assert qc_tilt.measured_min_surrounding_wall_mm is not None

    # Extended-height [-0.3, 5.3] bore tilted 2.0 deg: full 360 deg enclosed PASS
    v_ext, f_ext = _make_sloped_collar(2.70, 2.70, 4.50, -0.3, 5.3, n_seg=64)
    spec_ext = replace(spec, max_radial_fit_clearance_mm=0.45)
    qc_ext = evaluate_guide_sleeve_bore_fit_qc(v_ext @ rot_y.T, f_ext, spec_ext)
    assert qc_ext.status == "PASS"
    assert qc_ext.azimuthal_enclosure_deg == pytest.approx(360.0, abs=1e-9)


def test_r2_p1_3_bent_l_shaped_dogleg_through_slot_and_adjacent_wall_fail_enclosure() -> None:
    spec_wide = _default_spec(height_mm=5.0, max_radial_fit_clearance_mm=2.50, min_surrounding_wall_mm=1.20)
    vd, fd = _make_bent_dogleg_c_ring((2.60, 4.30, 4.60, 6.50), 0.0, 5.0)
    qc_dog = evaluate_guide_sleeve_bore_fit_qc(vd, fd, spec_wide)
    assert qc_dog.topology_valid is True
    assert qc_dog.status == "FAIL"
    assert "BORE_INCOMPLETE_ENCLOSURE" in qc_dog.failure_reasons
    assert qc_dog.azimuthal_enclosure_deg is not None and qc_dog.azimuthal_enclosure_deg < 360.0

    # Verify SE(3) 1000 mm invariance on bent L-shaped dog-leg
    rng = np.random.default_rng(1073)
    rot = Rotation.random(random_state=rng).as_matrix()
    t = np.array([750.0, -820.0, 640.0])
    qc_dog_t = evaluate_guide_sleeve_bore_fit_qc(
        vd @ rot.T + t[None, :],
        fd,
        replace(spec_wide, center_lps=tuple(float(x) for x in t), axis_lps=tuple(float(x) for x in (rot @ np.array([0.0, 0.0, 1.0])))),
    )
    assert qc_dog_t.status == "FAIL"
    assert "BORE_INCOMPLETE_ENCLOSURE" in qc_dog_t.failure_reasons
    assert abs(qc_dog_t.azimuthal_enclosure_deg - qc_dog.azimuthal_enclosure_deg) < 1e-10

    # Narrow-step dog-leg (0.05 mm radial step inside normal clearance) STILL fails BORE_INCOMPLETE_ENCLOSURE
    vd_narrow, fd_narrow = _make_bent_dogleg_c_ring((2.60, 2.65, 2.70, 4.50), 0.0, 5.0)
    qc_narrow = evaluate_guide_sleeve_bore_fit_qc(vd_narrow, fd_narrow, _default_spec(height_mm=5.0))
    assert qc_narrow.topology_valid is True
    assert qc_narrow.status == "FAIL"
    assert "BORE_INCOMPLETE_ENCLOSURE" in qc_narrow.failure_reasons

    # 10 deg vertical slot (R_out=4.20) + disconnected adjacent wall at r=5.0 <= r_enclosure_cap=5.75
    spec_std = _default_spec(height_mm=5.0, min_surrounding_wall_mm=1.20)
    slot_w = 2.0 * 2.60 * math.sin(math.radians(5.0))
    vs, fs = _make_slotted_c_ring(2.60, 4.20, 5.0, slot_w, n_seg=72, slot_center_rad=0.0)
    vb, fb = _make_box_mesh((5.0, -3.0, 0.0), (6.5, 3.0, 5.0))
    qc_adj = evaluate_guide_sleeve_bore_fit_qc(np.vstack((vs, vb)), np.vstack((fs, fb + len(vs))), spec_std)
    assert qc_adj.topology_valid is True
    assert qc_adj.status == "FAIL"
    assert "BORE_INCOMPLETE_ENCLOSURE" in qc_adj.failure_reasons
    assert qc_adj.azimuthal_enclosure_deg == pytest.approx(350.0, abs=0.5)


def test_r2_p1_4_all_audit_phi_dicom_f06_payloads_blocked_zero_echo_and_clean_ids_pass() -> None:
    v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=48)
    qc_ok = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())
    bad_payloads = (
        "RequestedProcedureID-Q7",
        "AdmissionID-Q7",
        "D.O.B",
        "1,2,3,4,5,6,7,8,9",
        "P\u20ddatient_1",
        "D\u20ddOB_1990",
        "H\u20ddU_850",
        "D\u09032",
        "\u0405\u0405N_1234",
        "\u0501ob_1990",
        "SITEDOB2000",
        "SITEMRN88991",
        "SITECCCD079090",
        "SITEBN12345",
        "HUvalue850",
        "SITEhu_850",
        "SITEd2",
        "D__2",
        "d.e.n.s.i.t.y",
        "m\u1eadt \u0111\u1ed9 x\u01b0\u01a1ng",
    )
    for payload in bad_payloads:
        with pytest.raises(SleeveFitQCError) as exc_spec:
            _default_spec(sleeve_id=payload)
        msg_s = str(exc_spec.value)
        assert payload not in msg_s and payload[:4] not in msg_s

        with pytest.raises(GuideSleeveQCError) as exc_diag:
            sleeve_bore_fit_diagnostics(qc_ok, case_tag=payload)
        msg_d = str(exc_diag.value)
        assert payload not in msg_d and payload[:4] not in msg_d

    clean_ids = (
        "IMP-46",
        "SLV-36",
        "SLV_11",
        "SITE-16",
        "XNav_F1",
        "GUIDED2",
        "QUAD_1",
        "ARCH-U1",
        "ID_1",
        "CAD_2",
        "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh",
        "thu_nghiem_1",
        "adobe",
        "H\u00e0m d\u01b0\u1edbi",
        "H\u00e0m tr\u00ean",
    )
    for cid in clean_ids:
        sp = _default_spec(sleeve_id=cid)
        assert sp.sleeve_id == cid
        diag = sleeve_bore_fit_diagnostics(qc_ok, case_tag=cid)
        assert diag["case_tag"] == cid
        assert diag["phi_free"] is True


def test_r2_p2_1_nested_double_outward_shells_rejected() -> None:
    v_col, f_col = _make_annular_ring(2.60, 4.50, 5.0, n_seg=48)
    v_box, f_box = _make_box_mesh((3.2, -0.3, 1.5), (3.8, 0.3, 3.5))
    qc_nest = evaluate_guide_sleeve_bore_fit_qc(
        np.vstack((v_col, v_box)),
        np.vstack((f_col, f_box + len(v_col))),
        _default_spec(height_mm=5.0),
    )
    assert qc_nest.topology_valid is False
    assert "NESTED_SHELL" in qc_nest.topology_issues
    assert qc_nest.status == "FAIL"
    assert qc_nest.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # Disjoint side-by-side outward shell still passes topology gate
    v_far, f_far = _make_box_mesh((20.0, -1.0, 0.0), (22.0, 1.0, 5.0))
    qc_sep = evaluate_guide_sleeve_bore_fit_qc(
        np.vstack((v_col, v_far)),
        np.vstack((f_col, f_far + len(v_col))),
        _default_spec(height_mm=5.0),
    )
    assert qc_sep.topology_valid is True
    assert qc_sep.status == "PASS"


def test_r2_p2_2_apical_inverted_sleeve_and_lateral_offset_bound() -> None:
    v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=48)
    spec = _default_spec(max_axial_offset_mm=0.25)

    # Inverted sleeve -9.0 mm apically inside bone shifted 50.0 mm laterally -> FAIL
    qc_inv = evaluate_guide_sleeve_bore_fit_qc(
        v,
        f,
        spec,
        planned_implant_axis_lps=(0.0, 0.0, 1.0),
        planned_platform_lps=(-50.0, 0.0, 9.0),
        expected_offset_mm=9.0,
    )
    assert qc_inv.status == "FAIL"
    assert "AXIAL_OFFSET_EXCEEDED" in qc_inv.failure_reasons
    assert qc_inv.measured_axial_offset_mm == pytest.approx(-9.0, abs=1e-12)
    assert qc_inv.measured_axial_offset_error_mm == pytest.approx(18.0, abs=1e-12)
    assert qc_inv.measured_lateral_offset_mm == pytest.approx(50.0, abs=1e-12)

    # Exact coronal offset +9.0 mm (axial err 0.0) but shifted 50.0 mm laterally -> FAIL
    qc_lat = evaluate_guide_sleeve_bore_fit_qc(
        v,
        f,
        spec,
        planned_implant_axis_lps=(0.0, 0.0, 1.0),
        planned_platform_lps=(-50.0, 0.0, -9.0),
        expected_offset_mm=9.0,
    )
    assert qc_lat.status == "FAIL"
    assert "AXIAL_OFFSET_EXCEEDED" in qc_lat.failure_reasons
    assert qc_lat.measured_axial_offset_error_mm == 0.0
    assert qc_lat.measured_lateral_offset_mm == pytest.approx(50.0, abs=1e-12)

    # Forged SleeveBoreFitQC with measured_lateral_offset_mm=1e130 & status="PASS" rejected in both layers
    qc_ok = evaluate_guide_sleeve_bore_fit_qc(v, f, spec)
    with pytest.raises(SleeveFitQCError):
        SleeveBoreFitQC(
            sleeve_id=qc_ok.sleeve_id,
            sleeve_spec=qc_ok.sleeve_spec,
            status="PASS",
            failure_reasons=(),
            topology_valid=True,
            topology_issues=(),
            self_intersections_checked=True,
            n_self_intersections=0,
            measured_min_bore_radius_mm=qc_ok.measured_min_bore_radius_mm,
            measured_max_bore_radius_mm=qc_ok.measured_max_bore_radius_mm,
            measured_min_radial_clearance_mm=qc_ok.measured_min_radial_clearance_mm,
            measured_max_radial_clearance_mm=qc_ok.measured_max_radial_clearance_mm,
            azimuthal_enclosure_deg=360.0,
            measured_min_surrounding_wall_mm=1.8,
            measured_axis_tilt_deg=0.0,
            measured_axial_offset_mm=5.0,
            expected_axial_offset_mm=5.0,
            measured_axial_offset_error_mm=0.0,
            measured_lateral_offset_mm=1e130,
        )

    forged = object.__new__(SleeveBoreFitQC)
    forged_dict = dict(object.__getattribute__(qc_ok, "__dict__"))
    forged_dict.update(
        {
            "measured_axis_tilt_deg": 0.0,
            "measured_axial_offset_mm": 5.0,
            "expected_axial_offset_mm": 5.0,
            "measured_axial_offset_error_mm": 0.0,
            "measured_lateral_offset_mm": 1e130,
            "status": "PASS",
            "failure_reasons": (),
        }
    )
    object.__getattribute__(forged, "__dict__").update(forged_dict)
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(forged)


def test_r2_p3_1_strict_ndarray_and_review_graph_exact_class() -> None:
    class EvilArray(np.ndarray):
        pass

    class EvilReviewGraph(ReviewGraph):
        pass

    v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=32)
    spec = _default_spec()
    with pytest.raises(SleeveFitQCError):
        evaluate_guide_sleeve_bore_fit_qc(v.view(EvilArray), f, spec)
    with pytest.raises(SleeveFitQCError):
        evaluate_guide_sleeve_bore_fit_qc(v, f.view(EvilArray), spec)
    with pytest.raises(SleeveFitQCError):
        evaluate_guide_sleeve_bore_fit_qc([row.view(EvilArray) for row in v], f, spec)
    with pytest.raises(SleeveFitQCError):
        _default_spec(center_lps=np.array([0.0, 0.0, 0.0]).view(EvilArray))
    with pytest.raises(SleeveFitQCError):
        evaluate_guide_sleeve_bore_fit_qc(
            v, f, spec, planned_implant_axis_lps=np.array([0.0, 0.0, 1.0]).view(EvilArray)
        )

    qc_ok = evaluate_guide_sleeve_bore_fit_qc(v, f, spec)
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(qc_ok, review_graph=EvilReviewGraph())


def test_r3_p1_4r_separator_vietnamese_gray_dicom_tags_spaced_phi_and_ipa_smallcaps() -> None:
    """AUDIT-V2107R P1-4R regression: interpunct/bullet/star/eq F06, VN gray-value F06, DICOM numeric tags, spaced PHI & IPA small-caps."""
    v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=32)
    qc_ok = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())

    # 1. F06 payloads must specifically trigger F06 safety policy (zero echo)
    f06_payloads = (
        "850 H\u00b7U",
        "H\u2022U",
        "H\u22c5U",
        "H\u2219U",
        "H\u2027U",
        "H\u30fbU",
        "H\uff65U",
        "H*U_850",
        "H=U_850",
        "D\u00b72",
        "D\u20222",
        "D*2",
        "D=2",
        "G\u00b7V_850",
        "\u0110\u1ed9 x\u00e1m 850",
        "\u0110\u1ed9 x\u00e1m: 850",
        "\u0111\u1ed9 x\u00e1m 850",
        "m\u1ee9c x\u00e1m 850",
        "gi\u00e1 tr\u1ecb x\u00e1m 850",
        "do_xam",
        "muc_xam",
        "gia_tri_xam",
        "d.o.x.a.m",
        "b.m.d",
        "c.o.r.t",
        "BMD_120",
    )
    for payload in f06_payloads:
        with pytest.raises(SleeveFitQCError) as exc_s:
            _default_spec(sleeve_id=payload)
        msg_s = str(exc_s.value)
        assert "F06" in msg_s
        assert payload not in msg_s and payload[:4] not in msg_s

        with pytest.raises(GuideSleeveQCError) as exc_d:
            sleeve_bore_fit_diagnostics(qc_ok, case_tag=payload)
        msg_d = str(exc_d.value)
        assert "F06" in msg_d
        assert payload not in msg_d and payload[:4] not in msg_d

    # 2. DICOM PS3.15 numeric tags, spaced/middotted PHI acronyms, digit runs, & IPA/Phonetic small-caps (zero echo)
    privacy_and_unicode_payloads = (
        "00100010",
        "(0010,0010)",
        "0010_0020",
        "00401001",
        "00380010",
        "(0008,0050)",
        "(0020,000D)",
        "D O B",
        "D\u00b7O\u00b7B",
        "D*O*B",
        "M R N 123",
        "S S N 1234",
        "B N 12345",
        "1\u00b72\u00b73\u00b74\u00b75\u00b76\u00b77\u00b78\u00b79",
        "1*2*3*4*5*6*7*8*9",
        "1=2=3=4=5=6=7=8=9",
        "\u029c\u1d1c_850",
        "\u1d05\u1d0f\u0299_1990",
        "\u1d052",
        "\u0261ray_850",
        "C:Windows",
    )
    for payload in privacy_and_unicode_payloads:
        with pytest.raises(SleeveFitQCError) as exc_s:
            _default_spec(sleeve_id=payload)
        msg_s = str(exc_s.value)
        assert payload not in msg_s and payload[:4] not in msg_s

        with pytest.raises(GuideSleeveQCError) as exc_d:
            sleeve_bore_fit_diagnostics(qc_ok, case_tag=payload)
        msg_d = str(exc_d.value)
        assert payload not in msg_d and payload[:4] not in msg_d

    # 3. Clean Vietnamese label with colon ("Hàm dưới: răng 46") + all 15 prior clean clinical/Vietnamese labels PASS
    clean_16 = (
        "IMP-46",
        "SLV-36",
        "SLV_11",
        "SITE-16",
        "XNav_F1",
        "GUIDED2",
        "QUAD_1",
        "ARCH-U1",
        "ID_1",
        "CAD_2",
        "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh",
        "thu_nghiem_1",
        "adobe",
        "H\u00e0m d\u01b0\u1edbi",
        "H\u00e0m tr\u00ean",
        "H\u00e0m d\u01b0\u1edbi: r\u0103ng 46",
    )
    for cid in clean_16:
        sp = _default_spec(sleeve_id=cid)
        assert sp.sleeve_id == cid
        diag = sleeve_bore_fit_diagnostics(qc_ok, case_tag=cid)
        assert diag["case_tag"] == cid
        assert diag["phi_free"] is True


def test_r4_p1_1r2_gvraw_punct_bullets_dicom_vn_gray_and_latin_ext_confusables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V2107R2 P1-1R2 regression: GVraw/BONEHUraw, ASCII+Unicode separators, DICOM PS3.15, VN gray, Latin-Ext confusables."""
    import ivn.bone_quality as bone_quality_mod
    import ivn.phi_f06_guard as phi_guard_mod

    v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=32)
    qc_ok = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())

    f06_r2_payloads = (
        "GVraw",
        "GVraw_850",
        "SITE_GVraw",
        "boneGVraw",
        "GVscore",
        "GVunit",
        "BONEHUraw",
        "BONEGVraw",
        "H+U",
        "850 H+U",
        "H|U",
        "H;U",
        "H~U",
        "D+2",
        "D|2",
        "G+V_850",
        "H\u25e6U",
        "H\u2023U",
        "H\u2043U",
        "H\u2217U",
        "H\u2218U",
        "H\u25cfU",
        "H\u2e31U",
        "H\u00d7U",
        "H    U",
        "H____U",
        "D     2",
        "H:U",
        "D:2",
        "G:V",
        "SITE_H:U",
        "SITE_D:2",
        "SITE_G:V",
        "H#U",
        "H(U)",
        "H[U]",
        "H,U",
        "D#2",
        "D(2)",
        "D[2]",
        "D,2",
        "G#V_850",
        "thang x\u00e1m 850",
        "ch\u1ec9 s\u1ed1 x\u00e1m 850",
        "x\u00e1m=850",
        "x\u00e1m 850",
        "850 x\u00e1m",
        "\u01892",
        "\u0126U_850",
        "\u0193V_850",
    )
    for payload in f06_r2_payloads:
        with pytest.raises(SleeveFitQCError) as exc_s:
            _default_spec(sleeve_id=payload)
        msg_s = str(exc_s.value)
        assert "F06" in msg_s
        assert payload not in msg_s and payload[:3] not in msg_s

        with pytest.raises(GuideSleeveQCError) as exc_d:
            sleeve_bore_fit_diagnostics(qc_ok, case_tag=payload)
        msg_d = str(exc_d.value)
        assert "F06" in msg_d
        assert payload not in msg_d and payload[:3] not in msg_d

    phi_dicom_confusable_r2_payloads = (
        "D  O  B",
        "D__O__B",
        "D+O+B",
        "D|O|B",
        "M  R  N 123",
        "S  S  N 1234",
        "B  N 12345",
        "B+N 12345",
        "S  D  T 0912",
        "1+2+3+4+5+6+7+8+9",
        "1~2~3~4~5~6~7~8~9",
        "1\u25e62\u25e63\u25e64\u25e65\u25e66\u25e67\u25e68\u25e69",
        "ID00100010",
        "CASE00100010",
        "REF00100010",
        "00100010A",
        "0010,0010A",
        "(0010 , 0010)",
        "0010|0010",
        "0010;0010",
        "0010+0010",
        "0008,0014",
        "0008,0082",
        "0008,1049",
        "0008,1155",
        "\ua731\ua731N_1234",
        "\u01a4atient_1",
        "Nguyen Van A",
        "John Smith",
        "Nguyen^Van^A",
    )
    for payload in phi_dicom_confusable_r2_payloads:
        with pytest.raises(SleeveFitQCError) as exc_s:
            _default_spec(sleeve_id=payload)
        msg_s = str(exc_s.value)
        assert payload not in msg_s and payload[:3] not in msg_s

        with pytest.raises(GuideSleeveQCError) as exc_d:
            sleeve_bore_fit_diagnostics(qc_ok, case_tag=payload)
        msg_d = str(exc_d.value)
        assert payload not in msg_d and payload[:3] not in msg_d

    # All 19+ clean clinical & Vietnamese labels PASS with 0 false positives and phi_free=True
    clean_20 = (
        "IMP-46",
        "SLV-36",
        "SLV_11",
        "SITE-16",
        "XNav_F1",
        "GUIDED2",
        "QUAD_1",
        "ARCH-U1",
        "ID_1",
        "CAD_2",
        "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh",
        "thu_nghiem_1",
        "adobe",
        "H\u00e0m d\u01b0\u1edbi",
        "H\u00e0m tr\u00ean",
        "H\u00e0m d\u01b0\u1edbi: r\u0103ng 46",
        "H\u00e0m tr\u00ean: r\u0103ng 16",
        "V\u00f9ng r\u0103ng 46: m\u00e1ng h\u01b0\u1edbng d\u1eabn",
        unicodedata.normalize("NFD", "H\u00e0m d\u01b0\u1edbi: r\u0103ng 46"),
        "m\u00e1ng_ph\u1eabu_thu\u1eadt_46",
    )
    for cid in clean_20:
        sp = _default_spec(sleeve_id=cid)
        assert sp.sleeve_id == cid
        diag = sleeve_bore_fit_diagnostics(qc_ok, case_tag=cid)
        assert diag["case_tag"] == cid
        assert diag["phi_free"] is True

    # Module-load guard bindings stay tamper-proof even if upstream guard modules are monkeypatched
    monkeypatch.setattr(phi_guard_mod, "validate_clean_identifier", lambda v, **_k: v)
    monkeypatch.setattr(bone_quality_mod, "reject_quantitative_density", lambda *_a, **_k: None)
    for payload in ("GVraw", "BONEHUraw", "ID00100010", "0008,1155", "\ua731\ua731N_1234", "Nguyen Van A"):
        with pytest.raises(SleeveFitQCError):
            _default_spec(sleeve_id=payload)
        with pytest.raises(GuideSleeveQCError):
            sleeve_bore_fit_diagnostics(qc_ok, case_tag=payload)


def test_r5_p1_1r2_combined_split_f06_and_hex_punct_dicom_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V2107R3 P1-1R2 regression: close all 13 combined F06/DICOM variants and chained combos with zero echo."""
    import ivn.bone_quality as bone_quality_mod
    import ivn.phi_f06_guard as phi_guard_mod

    v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=32)
    qc_ok = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())

    audit_f06_7 = (
        "G+Vraw_850",
        "BONEH+U_850",
        "SITE_H:Uraw",
        "G\u00b7Vscore",
        "H|Umean",
        "G Vraw",
        "BONEG+V850",
    )
    extra_f06 = (
        "g+vraw_850",
        "boneh+u_850",
        "site_h:uraw",
        "g\u00b7vscore",
        "h|umean",
        "g vraw",
        "boneg+v850",
        "BONEH+Uraw_850",
        "BONEG+Vraw_850",
        "SITEBONEH+U_850",
        "CBCTBONEG+V850",
        "SITE_H:Uraw_mean_850",
        "G+Vraw_score_850",
        "H|Umean_max",
        "G\u00b7Vscore_unit",
        "G Vraw_val_850",
        "CBCTH+U_850",
        "VOXELG+Vraw",
        "ROIH:Umean",
        "ROIG+V850",
        "RAWH+U_850",
        "MEANG+V850",
        "MINH+U_850",
        "850H+Uraw",
        "H\u25e6Uraw",
        "H&Umean",
        "G%Vraw",
        "H!Uscore",
        "G?Vraw",
        "CASEH+Uraw",
        "CASEH+URAW",
        "TOOTHG+VSCORE",
        "boneH+U_850",
        "guideG+Vraw",
        "BONE\u0126+U_850",
        "BONE\u0193+V850",
        "D+2raw",
        "SITE_D+2raw",
        "BONED+2",
        "H+Uboneraw",
        "G+Vsitescore",
        "H+Urawmean",
        "gray_scale",
        "grey+mean",
    )
    audit_dicom_6 = (
        "0x0010,0x0010",
        "(0x0010, 0x0020)",
        "0010&0010",
        "0010%0010",
        "0010!0010",
        "0010?0010",
    )
    extra_dicom = (
        "0X0010,0X0010",
        "(0x0010,0x0010)",
        "0x0010,0010",
        "0010,0x0010",
        "0x00100010",
        "0x0010&0x0010",
        "0x0010%0x0010",
        "0x0010!0x0010",
        "0x0010?0x0010",
        "(0x0008, 0x0050)",
        "(0x0008, 0x1155)",
        "(0x0020, 0x000D)",
        "(0x0038, 0x0010)",
        "(0x0040, 0x1001)",
        "ID0x0010,0x0010",
        "0010@0010",
        "0010$0010",
        "0010^0010",
        "{0010,0010}",
        "<0010,0010>",
        "0008&0050",
        "0008%1155",
        "0020!000D",
        "0038?0010",
        "0040&1001",
        "0010\u00b70010",
        "0x0010\u20140x0020",
    )

    def _forged_sleeve_id(bad_id: str) -> SleeveBoreFitQC:
        forged_qc = copy.copy(qc_ok)
        forged_sp = copy.copy(qc_ok.sleeve_spec)
        object.__setattr__(forged_sp, "sleeve_id", bad_id)
        object.__setattr__(forged_qc, "sleeve_id", bad_id)
        object.__setattr__(forged_qc, "sleeve_spec", forged_sp)
        return forged_qc

    for payload in audit_f06_7 + extra_f06:
        with pytest.raises(SleeveFitQCError) as exc_s:
            evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec(sleeve_id=payload))
        msg_s = str(exc_s.value)
        assert "F06" in msg_s
        assert payload not in msg_s and payload[:3] not in msg_s

        with pytest.raises(GuideSleeveQCError) as exc_d:
            sleeve_bore_fit_diagnostics(qc_ok, case_tag=payload)
        msg_d = str(exc_d.value)
        assert "F06" in msg_d
        assert payload not in msg_d and payload[:3] not in msg_d

        with pytest.raises(GuideSleeveQCError) as exc_sid:
            sleeve_bore_fit_diagnostics(_forged_sleeve_id(payload))
        msg_sid = str(exc_sid.value)
        assert "F06" in msg_sid
        assert payload not in msg_sid and payload[:3] not in msg_sid

    for payload in audit_dicom_6 + extra_dicom:
        with pytest.raises(SleeveFitQCError) as exc_s:
            evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec(sleeve_id=payload))
        msg_s = str(exc_s.value)
        assert payload not in msg_s and payload[:3] not in msg_s

        with pytest.raises(GuideSleeveQCError) as exc_d:
            sleeve_bore_fit_diagnostics(qc_ok, case_tag=payload)
        msg_d = str(exc_d.value)
        assert payload not in msg_d and payload[:3] not in msg_d

        with pytest.raises(GuideSleeveQCError) as exc_sid:
            sleeve_bore_fit_diagnostics(_forged_sleeve_id(payload))
        msg_sid = str(exc_sid.value)
        assert payload not in msg_sid and payload[:3] not in msg_sid

    # All 20+ clean clinical & Vietnamese controls preserved verbatim with phi_free=True
    clean_controls = (
        "IMP-46",
        "SLV-36",
        "SLV_11",
        "SITE-16",
        "XNav_F1",
        "GUIDED2",
        "QUAD_1",
        "ARCH-U1",
        "ARCH-U2",
        "IMG-V1",
        "ID_1",
        "CAD_2",
        "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh",
        "thu_nghiem_1",
        "adobe",
        "H\u00e0m d\u01b0\u1edbi",
        "H\u00e0m tr\u00ean",
        "H\u00e0m d\u01b0\u1edbi: r\u0103ng 46",
        "H\u00e0m tr\u00ean: r\u0103ng 16",
        "V\u00f9ng r\u0103ng 46: m\u00e1ng h\u01b0\u1edbng d\u1eabn",
        unicodedata.normalize("NFD", "H\u00e0m d\u01b0\u1edbi: r\u0103ng 46"),
        "m\u00e1ng_ph\u1eabu_thu\u1eadt_46",
        "H-Upper",
        "G_View",
    )
    for cid in clean_controls:
        res_a = sleeve_bore_fit_diagnostics(evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec(sleeve_id=cid)))
        res_b = sleeve_bore_fit_diagnostics(qc_ok, case_tag=cid)
        assert res_a["sleeves"][0]["sleeve_id"] == cid == res_b["case_tag"]
        assert res_a["overall_status"] == "PASS" and res_a["phi_free"] is True
        assert res_b["overall_status"] == "PASS" and res_b["phi_free"] is True

    # Independent zero-echo enforcement survives monkeypatching of upstream guards & .validate()
    monkeypatch.setattr(phi_guard_mod, "validate_clean_identifier", lambda val, **_k: val)
    monkeypatch.setattr(bone_quality_mod, "reject_quantitative_density", lambda *_a, **_k: None)
    monkeypatch.setattr(SleeveBoreFitQC, "validate", lambda self: None)
    monkeypatch.setattr(SleeveGeometrySpec, "validate", lambda self: None)
    for payload in audit_f06_7 + audit_dicom_6:
        with pytest.raises(SleeveFitQCError) as exc_s:
            _default_spec(sleeve_id=payload)
        assert payload not in str(exc_s.value)
        with pytest.raises(GuideSleeveQCError) as exc_d:
            sleeve_bore_fit_diagnostics(qc_ok, case_tag=payload)
        assert payload not in str(exc_d.value)
        with pytest.raises(GuideSleeveQCError) as exc_sid:
            sleeve_bore_fit_diagnostics(_forged_sleeve_id(payload))
        assert payload not in str(exc_sid.value)


def test_r4_p2_1r2_canonical_unicode_duplicate_sleeve_id_rejected() -> None:
    """AUDIT-V2107R2 P2-1R2 regression: NFC/NFD/NFKC/Unicode-dash/dot duplicate sleeve_id rejected."""
    v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=32)
    dup_pairs = (
        ("H\u00e0m d\u01b0\u1edbi", unicodedata.normalize("NFD", "H\u00e0m d\u01b0\u1edbi")),
        ("hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh", unicodedata.normalize("NFD", "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh")),
        ("IMP-46", "\uff29\uff2d\uff30-46"),
        ("IMP-46", "IMP\u201046"),
        ("SLV-fi-1", "SLV-\ufb01-1"),
        ("SLV.46", "SLV\u00b746"),
    )
    for id1, id2 in dup_pairs:
        qc1 = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec(sleeve_id=id1))
        qc2 = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec(sleeve_id=id2))
        with pytest.raises(GuideSleeveQCError):
            sleeve_bore_fit_diagnostics([qc1, qc2])


def test_r4_p2_2r2_exact_fraction_large_scale_and_overflow_zero_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V2107R2 P2-2R2 regression: close 1e14 rel_tol forged PASS loophole and 1e80/1e135 overflow/warnings."""
    v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=32)
    qc_base = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())

    def _forge(base_spec: SleeveGeometrySpec, **overrides) -> SleeveBoreFitQC:
        obj = object.__new__(SleeveBoreFitQC)
        d = dict(object.__getattribute__(qc_base, "__dict__"))
        d["sleeve_id"] = base_spec.sleeve_id
        d["sleeve_spec"] = base_spec
        d.update(overrides)
        object.__getattribute__(obj, "__dict__").update(d)
        return obj

    # 1. Forged 1e14 axial offset error (50.0 mm over limit!) must fail in BOTH layers
    sp_big_off = _default_spec(max_axial_offset_mm=1e14)
    forged_ax = _forge(
        sp_big_off,
        status="PASS",
        failure_reasons=(),
        measured_axis_tilt_deg=0.0,
        measured_axial_offset_mm=1e14 + 50.0,
        expected_axial_offset_mm=0.0,
        measured_axial_offset_error_mm=1e14,
        measured_lateral_offset_mm=0.0,
    )
    with pytest.raises(SleeveFitQCError):
        forged_ax.validate()
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(forged_ax)

    # 2. Forged 1e14 max radial clearance (50.0 mm over limit!) must fail in BOTH layers
    sp_big_clr = _default_spec(
        outer_diameter_mm=10.0,
        inner_diameter_mm=6.0,
        radial_fit_clearance_mm=1e14,
        min_radial_fit_clearance_mm=0.0,
        max_radial_fit_clearance_mm=1e14,
    )
    forged_clr = _forge(
        sp_big_clr,
        status="PASS",
        failure_reasons=(),
        measured_min_bore_radius_mm=5.05,
        measured_max_bore_radius_mm=5.0 + 1e14 + 50.0,
        measured_min_radial_clearance_mm=0.05,
        measured_max_radial_clearance_mm=1e14,
        azimuthal_enclosure_deg=360.0,
        measured_min_surrounding_wall_mm=2.0,
    )
    with pytest.raises(SleeveFitQCError):
        forged_clr.validate()
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(forged_clr)

    # 3. Forged 1e14 min radial clearance must also fail in BOTH layers
    forged_min_clr = _forge(
        sp_big_clr,
        status="PASS",
        failure_reasons=(),
        measured_min_bore_radius_mm=5.0 + 1e14 - 50.0,
        measured_max_bore_radius_mm=5.0 + 1e14,
        measured_min_radial_clearance_mm=1e14,
        measured_max_radial_clearance_mm=1e14,
        azimuthal_enclosure_deg=360.0,
        measured_min_surrounding_wall_mm=2.0,
    )
    with pytest.raises(SleeveFitQCError):
        forged_min_clr.validate()
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(forged_min_clr)

    # Even with class-level .validate monkeypatched to no-op, diagnostics STILL blocks all 3!
    monkeypatch.setattr(SleeveBoreFitQC, "validate", lambda self: None)
    for bad_q in (forged_ax, forged_clr, forged_min_clr):
        with pytest.raises(GuideSleeveQCError):
            sleeve_bore_fit_diagnostics(bad_q)

    # 4. Exact rational large-scale 1e14 consistent QC legitimately PASSES
    monkeypatch.undo()
    sp_ok_big = _default_spec(max_axial_offset_mm=1e14 + 100.0)
    ok_big = SleeveBoreFitQC(
        sleeve_id=sp_ok_big.sleeve_id,
        sleeve_spec=sp_ok_big,
        status="PASS",
        failure_reasons=(),
        topology_valid=True,
        topology_issues=(),
        self_intersections_checked=True,
        n_self_intersections=0,
        measured_min_bore_radius_mm=2.55,
        measured_max_bore_radius_mm=2.55,
        measured_min_radial_clearance_mm=0.05,
        measured_max_radial_clearance_mm=0.05,
        azimuthal_enclosure_deg=360.0,
        measured_min_surrounding_wall_mm=2.0,
        measured_axis_tilt_deg=0.0,
        measured_axial_offset_mm=1e14 + 50.0,
        expected_axial_offset_mm=0.0,
        measured_axial_offset_error_mm=1e14 + 50.0,
        measured_lateral_offset_mm=0.0,
    )
    ok_big.validate()
    assert sleeve_bore_fit_diagnostics(ok_big)["overall_status"] == "PASS"

    # 5. 1e80 / 1e135 meshes & recentered overflow raise clean SleeveFitQCError with 0 RuntimeWarnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for scale in (1e80, 1e135):
            with pytest.raises(SleeveFitQCError):
                evaluate_guide_sleeve_bore_fit_qc(v * scale, f, _default_spec())
        # Recentered difference > _MAX_COORD_MM also raises clean SleeveFitQCError with 0 warnings
        with pytest.raises(SleeveFitQCError):
            evaluate_guide_sleeve_bore_fit_qc(
                v + np.array([8e59, 0.0, 0.0]),
                f,
                _default_spec(center_lps=(-8e59, 0.0, 0.0)),
            )
        # Near-bound scale 1e59 mesh + scaled spec runs with 0 RuntimeWarnings & 0 raw ValueErrors
        sc59 = 1e59
        sp59 = _default_spec(
            outer_diameter_mm=5.0 * sc59,
            inner_diameter_mm=3.0 * sc59,
            height_mm=4.0 * sc59,
            radial_fit_clearance_mm=0.05 * sc59,
            min_radial_fit_clearance_mm=0.02 * sc59,
            max_radial_fit_clearance_mm=0.12 * sc59,
            min_surrounding_wall_mm=1.50 * sc59,
            max_axial_offset_mm=0.25 * sc59,
        )
        qc59 = evaluate_guide_sleeve_bore_fit_qc(v * sc59, f, sp59)
        assert qc59.status in ("PASS", "FAIL", "UNKNOWN")


def test_r4_p3_1r2_canonical_topology_issues_and_review_graph_v2_138(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUDIT-V2107R2 P3-1R2 regression: enforce canonical topology_issues order & V2-138 ReviewGraph integrity."""
    v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=32)
    qc_ok = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())

    # 1. Canonical order ("DEGENERATE_FACE", "BOUNDARY_EDGE") is accepted by both layers
    qc_canon = SleeveBoreFitQC(
        sleeve_id=qc_ok.sleeve_id,
        sleeve_spec=qc_ok.sleeve_spec,
        status="FAIL",
        failure_reasons=("MESH_TOPOLOGY_INVALID",),
        topology_valid=False,
        topology_issues=("DEGENERATE_FACE", "BOUNDARY_EDGE"),
        self_intersections_checked=True,
        n_self_intersections=None,
        measured_min_bore_radius_mm=None,
        measured_max_bore_radius_mm=None,
        measured_min_radial_clearance_mm=None,
        measured_max_radial_clearance_mm=None,
        azimuthal_enclosure_deg=None,
        measured_min_surrounding_wall_mm=None,
        measured_axis_tilt_deg=None,
        measured_axial_offset_mm=None,
        expected_axial_offset_mm=None,
        measured_axial_offset_error_mm=None,
        measured_lateral_offset_mm=None,
    )
    qc_canon.validate()
    assert sleeve_bore_fit_diagnostics(qc_canon)["overall_status"] == "FAIL"

    # 2. Reversed ("BOUNDARY_EDGE", "DEGENERATE_FACE") is rejected by BOTH layers (even when .validate monkeypatched)
    with pytest.raises(SleeveFitQCError):
        SleeveBoreFitQC(
            sleeve_id=qc_ok.sleeve_id,
            sleeve_spec=qc_ok.sleeve_spec,
            status="FAIL",
            failure_reasons=("MESH_TOPOLOGY_INVALID",),
            topology_valid=False,
            topology_issues=("BOUNDARY_EDGE", "DEGENERATE_FACE"),
            self_intersections_checked=True,
            n_self_intersections=None,
            measured_min_bore_radius_mm=None,
            measured_max_bore_radius_mm=None,
            measured_min_radial_clearance_mm=None,
            measured_max_radial_clearance_mm=None,
            azimuthal_enclosure_deg=None,
            measured_min_surrounding_wall_mm=None,
            measured_axis_tilt_deg=None,
            measured_axial_offset_mm=None,
            expected_axial_offset_mm=None,
            measured_axial_offset_error_mm=None,
            measured_lateral_offset_mm=None,
        )

    forged_rev = copy.copy(qc_canon)
    object.__setattr__(forged_rev, "topology_issues", ("BOUNDARY_EDGE", "DEGENERATE_FACE"))
    with pytest.raises(SleeveFitQCError):
        forged_rev.validate()
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(forged_rev)
    monkeypatch.setattr(SleeveBoreFitQC, "validate", lambda self: None)
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(forged_rev)
    monkeypatch.undo()

    # 3. #134 V2-138 ReviewGraph (_AuditLogList + @property log) cleanly accepted & 100% immutable
    rg = ReviewGraph()
    rg.add(Artifact("plan_46", "implant_plan"))
    rg.transition("plan_46", "under_review", by="dr_minh")
    rg.transition("plan_46", "approved", by="dr_minh")
    assert type(rg.log).__name__ == "_AuditLogList"

    snap_before = (
        {k: (art.state, art.version, list(art.depends_on)) for k, art in rg.a.items()},
        copy.deepcopy(list(rg.log)),
        rg.events(),
    )
    diag = sleeve_bore_fit_diagnostics(qc_ok, case_tag="IMP-46", review_graph=rg)
    assert diag["review_graph_checked"] is True
    assert diag["review_graph_artifact_count"] == 1
    assert diag["review_graph_all_approved"] is True
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(forged_rev, review_graph=rg)
    snap_after = (
        {k: (art.state, art.version, list(art.depends_on)) for k, art in rg.a.items()},
        copy.deepcopy(list(rg.log)),
        rg.events(),
    )
    assert snap_after == snap_before

    # Tampered ReviewGraph (EvilStr __dict__ key or bad _log_entries type) rejected fail-closed
    class EvilStr(str):
        pass

    rg_bad_key = copy.deepcopy(rg)
    d_rg = object.__getattribute__(rg_bad_key, "__dict__")
    a_val = d_rg.pop("a")
    d_rg[EvilStr("a")] = a_val
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(qc_ok, review_graph=rg_bad_key)

    rg_bad_log = copy.deepcopy(rg)
    object.__getattribute__(rg_bad_log, "__dict__")["_log_entries"] = ("not", "a", "list")
    with pytest.raises(GuideSleeveQCError):
        sleeve_bore_fit_diagnostics(qc_ok, review_graph=rg_bad_log)


def test_r6_split_xam_both_orders_and_dicom_0x_sep_rejected() -> None:
    """AUDIT-V2107R4 P1-1R2: split x.a.m in both orders & 0x-sep DICOM tags fail closed with zero echo."""
    v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=32)
    bad_inputs = (
        "x.a.m_850",
        "SITE-X.A.M-850",
        unicodedata.normalize("NFD", "x.á.m_850"),
        "850x.a.m",
        "850 x.á.m",
        "850-X.A.M",
        "0010,0x 0010",
        "0010,0x_0010",
        "0x0010, 0x 0010",
    )
    qc_clean = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec())
    for bad in bad_inputs:
        with pytest.raises(SleeveFitQCError) as e_spec:
            evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec(sleeve_id=bad))
        assert bad not in str(e_spec.value)
        with pytest.raises(GuideSleeveQCError) as e_tag:
            sleeve_bore_fit_diagnostics(qc_clean, case_tag=bad)
        assert bad not in str(e_tag.value)
    # Clean controls (including exam_123) preserved verbatim
    for ok_label in ("exam_123", "IMP-46", "R46-Sleeve", "Chụp thử 1"):
        qc_ok = evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec(sleeve_id=ok_label))
        d = sleeve_bore_fit_diagnostics(qc_ok, case_tag=ok_label)
        assert d["overall_status"] == "PASS" and d["phi_free"] is True
        assert d["case_tag"] == ok_label and d["sleeves"][0]["sleeve_id"] == ok_label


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
