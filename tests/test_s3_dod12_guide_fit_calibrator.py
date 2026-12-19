"""Comprehensive unit, geometry, STL round-trip, calibration math, zero-PHI & adversarial tests
for ``ivn.guide_fit_calibrator`` (DoD #12).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pytest

import ivn.guide_fit_calibrator as cal
from ivn.guide_fit_calibrator import (
    DEFAULT_BORE_DELTAS_MM,
    DEFAULT_TOOTH_GAP_DELTAS_MM,
    EXPORT_SCHEMA_VERSION,
    PROFILE_SCHEMA_VERSION,
    STL_COUPON_HEADER_TEXT,
    CalibrationCoupon,
    GuideFitCalibratorError,
    PrinterCalibrationProfile,
    compute_printer_calibration_profile,
    export_calibration_coupon_stl,
    generate_sleeve_fit_coupon,
    generate_tooth_offset_gauge,
    load_printer_calibration_profile,
    save_printer_calibration_profile,
    verify_watertight_manifold,
)
from ivn.mesh_io import load_mesh
from ivn.mesh_selfint import self_intersections


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _make_sample_profile(**overrides):
    kwargs = dict(
        printer_model="Phrozen Sonic Mini 8K",
        resin_name="NextDent SG",
        layer_height_um=50.0,
        nominal_sleeve_od_mm=5.0,
        measured_x_mm=19.90,
        measured_y_mm=19.92,
        measured_z_mm=19.96,
        best_tooth_gap_mm=0.15,
        best_fit_bore_index=2,
        resin_lot_id="LOT-2026A",
        measured_at_utc="2026-12-19T10:35:00Z",
    )
    kwargs.update(overrides)
    return compute_printer_calibration_profile(**kwargs)


# =============================================================================
# 1. Sleeve-Fit Coupon Geometry, Topology & Analytical Volume Tests
# =============================================================================


def test_sleeve_fit_coupon_default_topology_and_volume():
    coupon = generate_sleeve_fit_coupon(5.0)
    k = len(DEFAULT_BORE_DELTAS_MM)
    assert coupon.coupon_type == "sleeve_fit_coupon"
    assert coupon.genus == k
    assert coupon.euler_characteristic == 2 - 2 * k
    assert coupon.self_intersection_count == 0
    assert coupon.units == "mm"
    assert coupon.frame == "PRINT_BED_MM"
    assert coupon.requires_doctor_confirmation is True

    topo = verify_watertight_manifold(
        coupon.vertices,
        coupon.faces,
        expected_genus=k,
        check_self_intersections=True,
    )
    assert topo["watertight"] is True
    assert topo["manifold"] is True
    assert topo["euler_characteristic"] == 2 - 2 * k
    assert topo["n_vertices"] - topo["n_edges"] + topo["n_faces"] == 2 - 2 * k
    assert topo["self_intersection_hits"] == 0

    hits, _coplanar = self_intersections(coupon.vertices, coupon.faces, backend="numpy", check_patch=True)
    assert hits == 0

    # Check BOTH exact chamfered analytical volume AND prompt's V_box - sum(pi*r_i^2*h) within < 0.5%.
    v_box_minus_bores = coupon.gross_box_volume_mm3 - coupon.total_bore_volume_mm3
    rel_err_no_chamfer = abs(coupon.signed_volume_mm3 - v_box_minus_bores) / v_box_minus_bores
    assert rel_err_no_chamfer < 0.005
    assert coupon.volume_relative_error < 0.0015

    # Verify physical corner index notch at bore 1 (min X, min Y) is chamfered.
    x_min = float(coupon.vertices[:, 0].min())
    y_min = float(coupon.vertices[:, 1].min())
    has_unmodified_sw_corner = np.any(
        (np.abs(coupon.vertices[:, 0] - x_min) < 1e-6)
        & (np.abs(coupon.vertices[:, 1] - y_min) < 1e-6)
    )
    assert not has_unmodified_sw_corner
    c = coupon.chamfer_leg_mm
    assert c > 0.3
    assert np.any(
        (np.abs(coupon.vertices[:, 0] - (x_min + c)) < 1e-6)
        & (np.abs(coupon.vertices[:, 1] - y_min) < 1e-6)
    )
    assert np.any(
        (np.abs(coupon.vertices[:, 0] - x_min) < 1e-6)
        & (np.abs(coupon.vertices[:, 1] - (y_min + c)) < 1e-6)
    )

    # Verify bore centers monotonically increase along +X, matching diameter_i = od + delta_i.
    xs = [cx for cx, _cy in coupon.bore_centers_xy_mm]
    assert xs == sorted(xs)
    assert len(set(xs)) == k
    expected_diams = tuple(5.0 + d for d in DEFAULT_BORE_DELTAS_MM)
    assert np.allclose(coupon.features_mm, expected_diams, atol=1e-12)

    # Verify actual mesh bore ring vertices match nominal radii and wall thickness >= wall_min_mm.
    x_max = float(coupon.vertices[:, 0].max())
    y_max = float(coupon.vertices[:, 1].max())
    for (cx, cy), diam in zip(coupon.bore_centers_xy_mm, expected_diams):
        r_exp = 0.5 * diam
        dists = np.hypot(coupon.vertices[:, 0] - cx, coupon.vertices[:, 1] - cy)
        on_ring = np.abs(dists - r_exp) < 1e-9
        assert int(on_ring.sum()) == 2 * 72
        assert (cx - x_min) - r_exp >= coupon.wall_min_mm - 1e-9
        assert (x_max - cx) - r_exp >= coupon.wall_min_mm - 1e-9
        assert (y_max - cy) - r_exp >= coupon.wall_min_mm - 1e-9
        assert (cy - y_min) - r_exp >= coupon.wall_min_mm - 1e-9


@pytest.mark.parametrize(
    ("od", "deltas", "height", "wall", "n_seg"),
    [
        (3.5, (-0.05, 0.10), 4.0, 1.5, 72),
        (5.0, (0.15, -0.05, 0.05), 8.0, 2.5, 72),
        (8.0, (-0.10, 0.0, 0.05, 0.10, 0.20, 0.30, 0.40), 5.0, 3.0, 48),
        # Non-multiple-of-4 & prime segment counts (robustness of quadrant chord merge).
        (5.0, (-0.05, 0.0, 0.05), 6.0, 2.5, 13),
        (4.2, (0.0, 0.10, 0.20), 6.0, 2.0, 37),
        (1.0, (-0.2, 0.0, 0.2), 3.0, 1.5, 72),
        (20.0, (0.0, 0.5), 10.0, 1.5, 12),
    ],
)
def test_sleeve_fit_coupon_parametric_sweep(od, deltas, height, wall, n_seg):
    coupon = generate_sleeve_fit_coupon(
        od,
        bore_deltas_mm=deltas,
        block_height_mm=height,
        wall_min_mm=wall,
        n_segments=n_seg,
    )
    assert coupon.genus == len(deltas)
    assert coupon.euler_characteristic == 2 - 2 * len(deltas)
    if n_seg >= 36:
        assert coupon.volume_relative_error < 0.005
        v_box_minus_bores = coupon.gross_box_volume_mm3 - coupon.total_bore_volume_mm3
        assert abs(coupon.signed_volume_mm3 - v_box_minus_bores) / v_box_minus_bores < 0.005
    else:
        poly_factor = 0.5 * n_seg * math.sin((2.0 * math.pi) / n_seg)
        radii = [0.5 * d for d in coupon.features_mm]
        exact_poly_vol = (
            coupon.gross_box_volume_mm3
            - coupon.chamfer_volume_mm3
            - sum(poly_factor * r * r * coupon.block_height_mm for r in radii)
        )
        assert abs(coupon.signed_volume_mm3 - exact_poly_vol) / exact_poly_vol < 1e-10
    assert coupon.self_intersection_count == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nominal_sleeve_od_mm": 0.0},
        {"nominal_sleeve_od_mm": -5.0},
        {"nominal_sleeve_od_mm": float("nan")},
        {"nominal_sleeve_od_mm": float("inf")},
        {"nominal_sleeve_od_mm": True},
        {"nominal_sleeve_od_mm": 0.5},  # delta -0.05 gives bore <= 0.5
        {"nominal_sleeve_od_mm": 0.6, "bore_deltas_mm": (-0.10, 0.0)},  # exact 0.50 bore rejected
        {"nominal_sleeve_od_mm": 5.0, "bore_deltas_mm": (0.0,)},  # len < 2
        {"nominal_sleeve_od_mm": 5.0, "bore_deltas_mm": ()},
        {"nominal_sleeve_od_mm": 5.0, "bore_deltas_mm": (0.0, float("nan"))},
        {"nominal_sleeve_od_mm": 5.0, "wall_min_mm": 1.499},
        {"nominal_sleeve_od_mm": 5.0, "wall_min_mm": float("inf")},
        {"nominal_sleeve_od_mm": 5.0, "block_height_mm": 0.0},
        {"nominal_sleeve_od_mm": 5.0, "block_height_mm": -1.0},
        {"nominal_sleeve_od_mm": 5.0, "n_segments": 11},
        {"nominal_sleeve_od_mm": 5.0, "n_segments": 72.0},
        {"nominal_sleeve_od_mm": 5.0, "n_segments": True},
    ],
)
def test_sleeve_fit_coupon_fails_closed(kwargs):
    with pytest.raises(ValueError):
        generate_sleeve_fit_coupon(**kwargs)


# =============================================================================
# 2. Tooth-Offset Gauge Geometry, Topology & Slot Width Tests
# =============================================================================


def test_tooth_offset_gauge_default_genus0_and_20mm_bars():
    gauge = generate_tooth_offset_gauge()
    assert gauge.coupon_type == "tooth_offset_gauge"
    assert gauge.genus == 0
    assert gauge.euler_characteristic == 2
    assert gauge.reference_bar_mm == 20.0
    assert gauge.self_intersection_count == 0
    assert np.allclose(gauge.dimensions_mm, (20.0, 20.0, 20.0), atol=1e-12)
    assert gauge.volume_relative_error < 1e-10

    topo = verify_watertight_manifold(
        gauge.vertices,
        gauge.faces,
        expected_genus=0,
        check_self_intersections=True,
    )
    assert topo["euler_characteristic"] == 2
    assert topo["self_intersection_hits"] == 0

    # Verify exact physical slot widths directly from mesh fin wall X-coordinates.
    fin_top_z = 4.0 + 5.0
    top_x_cuts = sorted(
        {
            round(float(x), 9)
            for x, z in zip(gauge.vertices[:, 0], gauge.vertices[:, 2])
            if abs(float(z) - fin_top_z) < 1e-9
        }
    )
    # 6 fins produce 12 distinct X boundaries (lo_0, hi_0, lo_1, hi_1, ..., lo_5, hi_5).
    assert len(top_x_cuts) == 2 * (len(DEFAULT_TOOTH_GAP_DELTAS_MM) + 1)
    measured_gaps = [top_x_cuts[2 * i + 2] - top_x_cuts[2 * i + 1] for i in range(len(DEFAULT_TOOTH_GAP_DELTAS_MM))]
    expected_gaps = [0.15 + d for d in DEFAULT_TOOTH_GAP_DELTAS_MM]
    assert np.allclose(measured_gaps, expected_gaps, atol=1e-8)


def test_tooth_offset_gauge_wide_overflow_stays_genus0_manifold():
    gauge = generate_tooth_offset_gauge(
        nominal_gap_mm=1.0,
        gap_deltas_mm=(-0.2, 0.0, 0.2, 0.4, 0.6, 0.8),
        fin_width_mm=2.5,
    )
    assert gauge.genus == 0
    assert gauge.euler_characteristic == 2
    assert gauge.dimensions_mm[0] > 20.0
    assert math.isclose(gauge.dimensions_mm[1], 20.0, abs_tol=1e-12)
    assert math.isclose(gauge.dimensions_mm[2], 20.0, abs_tol=1e-12)
    assert gauge.volume_relative_error < 1e-10
    assert gauge.self_intersection_count == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nominal_gap_mm": 0.0},
        {"nominal_gap_mm": -0.1},
        {"nominal_gap_mm": float("nan")},
        {"nominal_gap_mm": 0.15, "gap_deltas_mm": (-0.15, 0.0)},  # exact 0.0 slot rejected
        {"nominal_gap_mm": 0.15, "gap_deltas_mm": (-0.20, 0.0)},  # negative slot rejected
        {"nominal_gap_mm": 0.15, "gap_deltas_mm": (0.0,)},
        {"reference_bar_mm": 9.9},
        {"base_height_mm": 1.0},
        {"base_height_mm": 10.0, "slot_depth_mm": 10.0, "reference_bar_mm": 20.0},
        {"fin_width_mm": 0.5},
    ],
)
def test_tooth_offset_gauge_fails_closed(kwargs):
    with pytest.raises(ValueError):
        generate_tooth_offset_gauge(**kwargs)


# =============================================================================
# 3. Binary STL Export, Round-Trip & Symlink / Reparse-Point Safety Tests
# =============================================================================


@pytest.mark.parametrize("factory", [lambda: generate_sleeve_fit_coupon(5.0), generate_tooth_offset_gauge])
def test_export_stl_binary_roundtrip_and_header(tmp_path: Path, factory):
    coupon = factory()
    out_stl = tmp_path / f"{coupon.coupon_type}.stl"
    summary = export_calibration_coupon_stl(coupon, out_stl)

    assert out_stl.exists()
    raw = out_stl.read_bytes()
    assert len(raw) == 84 + 50 * coupon.n_faces
    assert summary["schema"] == EXPORT_SCHEMA_VERSION
    assert summary["file_name"] == out_stl.name
    assert str(tmp_path) not in json.dumps(summary)
    assert summary["byte_size"] == len(raw)
    assert summary["sha256"] == hashlib.sha256(raw).hexdigest()

    header_80 = raw[:80]
    assert all(32 <= b <= 126 for b in header_80)
    assert not header_80.lstrip().lower().startswith(b"solid")
    header_text = header_80.decode("ascii").rstrip()
    assert header_text == STL_COUPON_HEADER_TEXT
    assert "DIBIX Studio Calibration Coupon" in header_text
    assert "zero PHI" in header_text
    assert "RESEARCH ONLY" in header_text

    n_tri = struct.unpack_from("<I", raw, 80)[0]
    assert n_tri == coupon.n_faces

    v_rt, f_rt = load_mesh(out_stl, strict=True)
    topo_rt = verify_watertight_manifold(v_rt, f_rt, expected_genus=coupon.genus, check_self_intersections=True)
    assert topo_rt["watertight"] is True
    assert topo_rt["genus"] == coupon.genus
    assert abs(topo_rt["signed_volume_mm3"] - coupon.signed_volume_mm3) / coupon.signed_volume_mm3 < 1e-5

    # Overwriting an existing regular STL file works atomically.
    summary2 = export_calibration_coupon_stl(coupon, out_stl)
    assert summary2["sha256"] == summary["sha256"]


def test_export_stl_rejects_bad_paths_symlinks_reparse_and_tampered_coupon(tmp_path: Path, monkeypatch):
    coupon = generate_sleeve_fit_coupon(5.0, bore_deltas_mm=(0.0, 0.10))

    # Reject wrong extension, empty path, missing parent, non-coupon object, existing dir.
    with pytest.raises(GuideFitCalibratorError):
        export_calibration_coupon_stl(coupon, tmp_path / "coupon.obj")
    with pytest.raises(GuideFitCalibratorError):
        export_calibration_coupon_stl(coupon, "")
    with pytest.raises(GuideFitCalibratorError):
        export_calibration_coupon_stl(coupon, tmp_path / "missing_dir" / "c.stl")
    with pytest.raises(GuideFitCalibratorError):
        export_calibration_coupon_stl("not_a_coupon", tmp_path / "c.stl")  # type: ignore[arg-type]
    dir_stl = tmp_path / "adir.stl"
    dir_stl.mkdir()
    with pytest.raises(GuideFitCalibratorError):
        export_calibration_coupon_stl(coupon, dir_stl)
    if os.name != "nt":
        with pytest.raises(GuideFitCalibratorError):
            export_calibration_coupon_stl(coupon, "folder\\coupon.stl")

    # Symlink target & symlink parent directory rejected.
    real_target = tmp_path / "real.stl"
    real_target.write_bytes(b"placeholder")
    link_target = tmp_path / "link.stl"
    link_target.symlink_to(real_target)
    with pytest.raises(GuideFitCalibratorError):
        export_calibration_coupon_stl(coupon, link_target)

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(GuideFitCalibratorError):
        export_calibration_coupon_stl(coupon, link_dir / "coupon.stl")

    # Simulated Windows NTFS reparse point (FILE_ATTRIBUTE_REPARSE_POINT = 0x0400).
    orig_lstat = os.lstat

    def _fake_reparse_lstat(p):
        st = orig_lstat(p)
        if Path(p) == real_target:
            return SimpleNamespace(st_mode=st.st_mode, st_file_attributes=0x0400, st_reparse_tag=0xA0000003)
        return st

    monkeypatch.setattr(cal.os, "lstat", _fake_reparse_lstat)
    with pytest.raises(GuideFitCalibratorError):
        export_calibration_coupon_stl(coupon, real_target)
    monkeypatch.setattr(cal.os, "lstat", orig_lstat)

    # Tampered coupon faces (flipped single face) fail closed before writing.
    bad_faces = coupon.faces.copy()
    bad_faces[0] = bad_faces[0, [0, 2, 1]]
    bad_coupon = CalibrationCoupon(**{**coupon.__dict__, "faces": bad_faces})
    untouched = tmp_path / "should_not_exist.stl"
    with pytest.raises(GuideFitCalibratorError):
        export_calibration_coupon_stl(bad_coupon, untouched)
    assert not untouched.exists()


# =============================================================================
# 4. Printer Calibration Profile Math, Bounds & Tamper-Evident JSON Tests
# =============================================================================


def test_compute_calibration_profile_bore_index_and_caliper_modes():
    p_idx = _make_sample_profile(best_fit_bore_index=2, measured_bore_diameter_mm=None)
    assert p_idx.schema == PROFILE_SCHEMA_VERSION
    assert p_idx.best_fit_bore_index == 2
    assert p_idx.best_fit_hole_number == 3
    assert math.isclose(p_idx.recommended_sleeve_clearance_mm, 0.05, abs_tol=1e-12)
    assert math.isclose(p_idx.recommended_sleeve_radial_clearance_mm, 0.025, abs_tol=1e-12)
    assert math.isclose(p_idx.x_scale_compensation, 20.0 / 19.90, rel_tol=1e-12)
    assert math.isclose(p_idx.y_scale_compensation, 20.0 / 19.92, rel_tol=1e-12)
    assert math.isclose(p_idx.xy_scale_compensation, 20.0 / 19.91, rel_tol=1e-12)
    assert math.isclose(p_idx.z_scale_compensation, 20.0 / 19.96, rel_tol=1e-12)
    assert math.isclose(p_idx.xy_shrinkage_percent, (20.0 - 19.91) / 20.0 * 100.0, rel_tol=1e-12)
    assert math.isclose(p_idx.z_shrinkage_percent, (20.0 - 19.96) / 20.0 * 100.0, rel_tol=1e-12)
    assert math.isclose(p_idx.recommended_tooth_offset_mm, 0.15, abs_tol=1e-12)
    assert p_idx.recalibrate_after_resin_lot_change is True
    assert p_idx.recommended_recalibration_interval_days == 30
    assert p_idx.approved is False
    assert p_idx.review_mode == "draft_lab"
    assert p_idx.requires_doctor_confirmation is True
    assert any(
        "lỗ số 3" in line and "đường kính" in line and "bán kính" in line
        for line in p_idx.lab_guidance_vi
    )
    assert any("bù tỷ lệ XY cũng làm nở lỗ ống" in line for line in p_idx.lab_guidance_vi)
    assert "30 ngày" in p_idx.expiration_reminder_vi

    # Direct caliper reading without bore index (inward bleed & outward under-cure).
    p_cal_pos = _make_sample_profile(best_fit_bore_index=None, measured_bore_diameter_mm=4.92)
    assert p_cal_pos.best_fit_hole_number is None
    assert math.isclose(p_cal_pos.recommended_sleeve_clearance_mm, 0.08, abs_tol=1e-12)
    assert any("thước kẹp" in line for line in p_cal_pos.lab_guidance_vi)

    p_cal_neg = _make_sample_profile(best_fit_bore_index=None, measured_bore_diameter_mm=5.06)
    assert math.isclose(p_cal_neg.recommended_sleeve_clearance_mm, -0.06, abs_tol=1e-12)

    # Both bore index and caliper measurement (CAD bore = 5.05, measured = 5.00 -> +0.05).
    p_both = _make_sample_profile(best_fit_bore_index=2, measured_bore_diameter_mm=5.00)
    assert math.isclose(p_both.recommended_sleeve_clearance_mm, 0.05, abs_tol=1e-12)

    # Anisotropy warning triggers when |x - y| / nominal > 0.5%.
    p_aniso = _make_sample_profile(measured_x_mm=19.80, measured_y_mm=20.00)
    assert p_aniso.xy_anisotropy_percent > 0.5
    assert any("lệch tỷ lệ trục X và Y" in line for line in p_aniso.lab_guidance_vi)
    assert p_aniso.to_dict()["schema"] == PROFILE_SCHEMA_VERSION
    assert p_cal_pos.to_dict()["recommended_sleeve_clearance_mm"] == p_cal_pos.recommended_sleeve_clearance_mm


@pytest.mark.parametrize(
    "overrides",
    [
        {"measured_x_mm": 20.0 / 1.031},  # X shrinkage > 3%
        {"measured_x_mm": 20.0 / 0.969},  # X expansion > 3%
        {"measured_y_mm": 20.0 / 1.035},  # Y shrinkage > 3%
        {"measured_z_mm": 20.0 / 1.04},   # Z shrinkage > 3%
        {"measured_z_mm": 20.0 / 0.96},   # Z expansion > 3%
        {"measured_x_mm": 19.0, "measured_y_mm": 21.0},  # sneaky opposing cancellation
        {"best_fit_bore_index": None, "measured_bore_diameter_mm": None},
        {"best_fit_bore_index": -1},
        {"best_fit_bore_index": len(DEFAULT_BORE_DELTAS_MM)},
        {"best_fit_bore_index": True},
        {"best_fit_bore_index": 2.0},
        {"best_fit_bore_index": None, "measured_bore_diameter_mm": 4.64},  # +0.36 > +0.35
        {"best_fit_bore_index": None, "measured_bore_diameter_mm": 5.11},  # -0.11 < -0.10
        {"best_tooth_gap_mm": 0.029},
        {"best_tooth_gap_mm": 0.401},
        {"layer_height_um": 0.0},
        {"layer_height_um": 500.0},
        {"measured_x_mm": float("nan")},
        {"measured_z_mm": float("inf")},
    ],
)
def test_compute_calibration_profile_fails_closed_out_of_bounds(overrides):
    with pytest.raises(GuideFitCalibratorError):
        _make_sample_profile(**overrides)


def test_compute_calibration_profile_exact_safe_boundaries():
    p_hi = _make_sample_profile(
        measured_x_mm=20.0 / 1.03,
        measured_y_mm=20.0 / 1.03,
        measured_z_mm=20.0 / 1.03,
        best_fit_bore_index=None,
        measured_bore_diameter_mm=4.65,  # +0.35 exactly
        best_tooth_gap_mm=0.40,
    )
    assert math.isclose(p_hi.xy_scale_compensation, 1.03, rel_tol=1e-12)
    assert math.isclose(p_hi.z_scale_compensation, 1.03, rel_tol=1e-12)
    assert math.isclose(p_hi.recommended_sleeve_clearance_mm, 0.35, abs_tol=1e-12)
    assert math.isclose(p_hi.recommended_tooth_offset_mm, 0.40, abs_tol=1e-12)

    p_lo = _make_sample_profile(
        measured_x_mm=20.0 / 0.97,
        measured_y_mm=20.0 / 0.97,
        measured_z_mm=20.0 / 0.97,
        best_fit_bore_index=None,
        measured_bore_diameter_mm=5.10,  # -0.10 exactly
        best_tooth_gap_mm=0.03,
    )
    assert math.isclose(p_lo.xy_scale_compensation, 0.97, rel_tol=1e-12)
    assert math.isclose(p_lo.z_scale_compensation, 0.97, rel_tol=1e-12)
    assert math.isclose(p_lo.recommended_sleeve_clearance_mm, -0.10, abs_tol=1e-12)
    assert math.isclose(p_lo.recommended_tooth_offset_mm, 0.03, abs_tol=1e-12)


def test_save_and_load_profile_roundtrip_and_tamper_rejection(tmp_path: Path):
    profile = _make_sample_profile()
    out_json = tmp_path / "printer_profile.json"
    summary = save_printer_calibration_profile(profile, out_json)

    raw_text = out_json.read_text(encoding="utf-8")
    assert summary["schema"] == PROFILE_SCHEMA_VERSION
    assert summary["file_name"] == out_json.name
    assert summary["sha256"] == hashlib.sha256(out_json.read_bytes()).hexdigest()
    assert str(tmp_path) not in raw_text
    assert str(tmp_path) not in json.dumps(summary)
    assert out_json.name not in raw_text

    loaded = load_printer_calibration_profile(out_json)
    assert loaded == profile

    # Symlink rejected on both save and load.
    link_json = tmp_path / "link_profile.json"
    link_json.symlink_to(out_json)
    with pytest.raises(GuideFitCalibratorError):
        save_printer_calibration_profile(profile, link_json)
    with pytest.raises(GuideFitCalibratorError):
        load_printer_calibration_profile(link_json)

    # Tamper attacks fail closed.
    base_data = json.loads(raw_text)
    tampers = []

    d1 = dict(base_data, xy_scale_compensation=1.0)
    tampers.append(json.dumps(d1))

    d2 = dict(base_data, recommended_sleeve_clearance_mm=0.20)
    tampers.append(json.dumps(d2))

    d3 = dict(base_data, approved=True)
    tampers.append(json.dumps(d3))

    d4 = dict(base_data, recalibrate_after_resin_lot_change=False)
    tampers.append(json.dumps(d4))

    d5 = dict(base_data, extra_field="oops")
    tampers.append(json.dumps(d5))

    d6 = dict(base_data)
    d6.pop("recommended_tooth_offset_mm")
    tampers.append(json.dumps(d6))

    d7 = dict(base_data, schema="dibix.printer_calibration_profile.v99")
    tampers.append(json.dumps(d7))

    d8 = dict(base_data, lab_guidance_vi=["patient_001 leaked note"])
    tampers.append(json.dumps(d8))

    d9 = dict(base_data, measured_at_utc="2026-13-45T99:99:99Z")
    tampers.append(json.dumps(d9))

    tampers.append('{"schema": "a", "schema": "b"}')
    tampers.append(raw_text.replace("19.9", "NaN", 1))
    tampers.append("")

    bad_path = tmp_path / "tampered.json"
    for content in tampers:
        bad_path.write_text(content, encoding="utf-8")
        with pytest.raises(GuideFitCalibratorError):
            load_printer_calibration_profile(bad_path)

    bad_path.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(GuideFitCalibratorError):
        load_printer_calibration_profile(bad_path)

    with pytest.raises(GuideFitCalibratorError):
        load_printer_calibration_profile(tmp_path / "nope.txt")


# =============================================================================
# 5. Zero-PHI / F06 Guard & Python 3.9 AST / Purity Tests
# =============================================================================


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("printer_model", "Nguyen Van An"),
        ("printer_model", "patient_001"),
        ("printer_model", "doc@example.com"),
        ("printer_model", "0901234567"),
        ("printer_model", "PatientName"),
        ("printer_model", "(0010,0010)"),
        ("printer_model", "C:" + "\\" + "Users" + "\\" + "admin" + "\\" + "printer"),
        ("printer_model", "/" + "Users" + "/" + "admin" + "/" + "printer"),
        ("resin_name", "HU 800 resin"),
        ("resin_name", "Misch D2"),
        ("resin_lot_id", "0912345678"),
        ("profile_id", "patient_42"),
    ],
)
def test_zero_echo_phi_and_f06_blocking(field, bad_val):
    with pytest.raises(GuideFitCalibratorError) as exc_info:
        _make_sample_profile(**{field: bad_val})
    assert bad_val not in str(exc_info.value)


def test_module_py39_ast_clean_zero_qt_vtk_network_and_no_bare_except_pass():
    mod_path = _repo_root() / "ivn" / "guide_fit_calibrator.py"
    source = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(mod_path), feature_version=(3, 9))

    forbidden_prefixes = (
        "PyQt",
        "PySide",
        "qt",
        "vtk",
        "vtkmodules",
        "slicer",
        "urllib",
        "requests",
        "httpx",
        "socket",
        "http",
        "ssl",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden_prefixes
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in forbidden_prefixes
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "bare except forbidden"
            assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), "except: pass forbidden"
        elif isinstance(node, ast.Attribute) and node.attr == "UTC":
            raise AssertionError("datetime.UTC requires Python 3.11+")


# =============================================================================
# 6. BSR Observed Preset, DenCT & Shrinkage QC Parity Tests
# =============================================================================


def test_bsr_guide_preset_and_shrinkage_qc_parity(tmp_path: Path):
    from ivn.guide_fit_calibrator import (
        SCALE_COMPENSATION_MAX,
        SCALE_COMPENSATION_MIN,
        SLEEVE_CLEARANCE_MAX_MM,
        SLEEVE_CLEARANCE_MIN_MM,
        TOOTH_OFFSET_MAX_MM,
        TOOTH_OFFSET_MIN_MM,
    )
    from ivn.guide_shrinkage_qc import (
        ResinShrinkageModelSpec,
        compute_inverse_shrinkage_compensation_matrix,
    )

    presets_dir = _repo_root() / "config" / "presets"
    bsr = json.loads((presets_dir / "guide_bsr_observed.json").read_text(encoding="utf-8"))
    shrink = json.loads((presets_dir / "guide_shrinkage_qc_ivn.json").read_text(encoding="utf-8"))
    sfit = json.loads((presets_dir / "guide_sleeve_fit_qc_ivn.json").read_text(encoding="utf-8"))

    bsr_tube_gap = float(bsr["values"]["guide.tube_gap_g_mm"]["value"])  # 0.20 mm diametral
    bsr_offset = float(bsr["values"]["guide.offset_mm"]["value"])  # 0.20 mm
    bsr_sw_wall = float(bsr["values"]["guide.sw_tube_wall_mm"]["value"])  # 2.7 mm
    export_min_wall = float(sfit["profiles"]["export"]["min_surrounding_wall_mm"])  # 1.5 mm

    # Default bore sweep covers both DenCT (0.10 diametral / 0.05 radial) and BSR (0.20 diametral / 0.10 radial).
    assert DEFAULT_BORE_DELTAS_MM == (-0.05, 0.0, 0.05, 0.10, 0.15, 0.20)
    assert any(math.isclose(d, 0.10, abs_tol=1e-12) for d in DEFAULT_BORE_DELTAS_MM)
    assert any(math.isclose(d, bsr_tube_gap, abs_tol=1e-12) for d in DEFAULT_BORE_DELTAS_MM)
    assert SLEEVE_CLEARANCE_MIN_MM <= bsr_tube_gap <= SLEEVE_CLEARANCE_MAX_MM

    # Default tooth-offset gauge covers BSR guide.offset_mm (0.20 mm) and wall constraint matches export QC (1.5 mm).
    gauge = generate_tooth_offset_gauge()
    assert any(math.isclose(g, bsr_offset, abs_tol=1e-12) for g in gauge.features_mm)
    assert TOOTH_OFFSET_MIN_MM <= bsr_offset <= TOOTH_OFFSET_MAX_MM
    with pytest.raises(GuideFitCalibratorError):
        generate_sleeve_fit_coupon(4.95, wall_min_mm=export_min_wall - 0.01)

    # BSR SW tube default (OD 4.95, wall 2.7) produces a watertight manifold genus-6 STL round-trip.
    coupon_bsr = generate_sleeve_fit_coupon(4.95, wall_min_mm=bsr_sw_wall)
    assert coupon_bsr.genus == 6
    assert coupon_bsr.self_intersection_count == 0
    out_stl = tmp_path / "bsr_sw_coupon.stl"
    export_calibration_coupon_stl(coupon_bsr, out_stl)
    v_rt, f_rt = load_mesh(out_stl, strict=True)
    topo_rt = verify_watertight_manifold(v_rt, f_rt, expected_genus=6, check_self_intersections=True)
    assert topo_rt["watertight"] is True
    assert topo_rt["manifold"] is True

    # Resin shrinkage compensation matches ivn.guide_shrinkage_qc F^{-1} = 1 / (1 - s).
    s_xy_pct = float(shrink["assumptions"]["xy_shrinkage_percent"])
    s_z_pct = float(shrink["assumptions"]["z_shrinkage_percent"])
    nom_bar = 20.0
    prof = _make_sample_profile(
        nominal_bar_mm=nom_bar,
        measured_x_mm=nom_bar * (1.0 - s_xy_pct / 100.0),
        measured_y_mm=nom_bar * (1.0 - s_xy_pct / 100.0),
        measured_z_mm=nom_bar * (1.0 - s_z_pct / 100.0),
        best_fit_bore_index=DEFAULT_BORE_DELTAS_MM.index(0.20),
        best_tooth_gap_mm=bsr_offset,
    )
    assert SCALE_COMPENSATION_MIN <= prof.xy_scale_compensation <= SCALE_COMPENSATION_MAX
    assert SCALE_COMPENSATION_MIN <= prof.z_scale_compensation <= SCALE_COMPENSATION_MAX
    assert math.isclose(prof.xy_shrinkage_percent, s_xy_pct, abs_tol=1e-12)
    assert math.isclose(prof.z_shrinkage_percent, s_z_pct, abs_tol=1e-12)
    assert math.isclose(prof.recommended_sleeve_clearance_mm, bsr_tube_gap, abs_tol=1e-12)
    assert math.isclose(prof.recommended_sleeve_radial_clearance_mm, 0.5 * bsr_tube_gap, abs_tol=1e-12)
    assert "recommended_sleeve_radial_clearance_mm" not in prof.to_dict()

    model = ResinShrinkageModelSpec(
        resin_profile_id="TEST_PARITY",
        xy_shrinkage_percent=prof.xy_shrinkage_percent,
        z_shrinkage_percent=prof.z_shrinkage_percent,
        xy_cure_bleed_mm=0.0,
        z_cure_bleed_mm=0.0,
        build_normal_lps=(0.0, 0.0, 1.0),
    )
    f_inv = compute_inverse_shrinkage_compensation_matrix(model)
    assert math.isclose(prof.xy_scale_compensation, float(f_inv[0, 0]), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(prof.z_scale_compensation, float(f_inv[2, 2]), rel_tol=0.0, abs_tol=1e-12)

    out_json = tmp_path / "bsr_parity_profile.json"
    save_printer_calibration_profile(prof, out_json)
    assert load_printer_calibration_profile(out_json) == prof
