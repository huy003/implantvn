"""Analytic ground-truth, fail-closed, zero-PHI/path, and Python 3.9 AST tests for S3-BENCH-1."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import benchmark_vs_bsr as bench  # noqa: E402
from ivn import mesh_io  # noqa: E402

SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_vs_bsr.py"
PROTOCOL_PATH = REPO_ROOT / "docs" / "qa" / "BSR_BENCHMARK_AND_3DPRINT_PROTOCOL.md"
THIS_TEST_PATH = Path(__file__).resolve()


def _make_closed_box(
    size_xyz: Tuple[float, float, float] = (20.0, 20.0, 20.0),
    offset_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a watertight, outward-oriented closed manifold box mesh in mm."""
    lx, ly, lz = size_xyz
    ox, oy, oz = offset_xyz
    vertices = np.array(
        [
            [ox, oy, oz],
            [ox + lx, oy, oz],
            [ox + lx, oy + ly, oz],
            [ox, oy + ly, oz],
            [ox, oy, oz + lz],
            [ox + lx, oy, oz + lz],
            [ox + lx, oy + ly, oz + lz],
            [ox, oy + ly, oz + lz],
        ],
        dtype=np.float64,
    )
    # Outward right-handed face winding (positive signed volume).
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return vertices, faces


def _write_ascii_stl(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines: List[str] = ["solid research_guide"]
    for tri in faces:
        p0, p1, p2 = vertices[int(tri[0])], vertices[int(tri[1])], vertices[int(tri[2])]
        cr = np.cross(p1 - p0, p2 - p0)
        ln = float(np.linalg.norm(cr))
        nrm = cr / ln if ln > 0.0 else np.zeros(3, dtype=np.float64)
        lines.append(f"  facet normal {nrm[0]:.9g} {nrm[1]:.9g} {nrm[2]:.9g}")
        lines.append("    outer loop")
        for pt in (p0, p1, p2):
            lines.append(f"      vertex {pt[0]:.17g} {pt[1]:.17g} {pt[2]:.17g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid research_guide\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def _make_annular_sleeve_tube(
    *,
    inner_radius_mm: float,
    outer_radius_mm: float = 10.0,
    height_mm: float = 6.0,
    n_seg: int = 48,
    tilt_x_deg: float = 0.0,
    center_xyz: Tuple[float, float, float] = (15.0, -20.0, 5.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a watertight, outward-oriented annular sleeve ring with exact inner bore radius."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca = np.cos(angles)
    sa = np.sin(angles)
    hz = 0.5 * height_mm

    # Ring ordering: 0..N-1 outer bottom, N..2N-1 outer top, 2N..3N-1 inner bottom, 3N..4N-1 inner top.
    verts_local = np.vstack(
        [
            np.column_stack((outer_radius_mm * ca, outer_radius_mm * sa, np.full(n_seg, -hz))),
            np.column_stack((outer_radius_mm * ca, outer_radius_mm * sa, np.full(n_seg, +hz))),
            np.column_stack((inner_radius_mm * ca, inner_radius_mm * sa, np.full(n_seg, -hz))),
            np.column_stack((inner_radius_mm * ca, inner_radius_mm * sa, np.full(n_seg, +hz))),
        ]
    )

    faces_list: List[Tuple[int, int, int]] = []
    for i in range(n_seg):
        ip = (i + 1) % n_seg
        ob0, ob1 = i, ip
        ot0, ot1 = n_seg + i, n_seg + ip
        ib0, ib1 = 2 * n_seg + i, 2 * n_seg + ip
        it0, it1 = 3 * n_seg + i, 3 * n_seg + ip

        # Outer cylindrical wall (outward normal +r)
        faces_list.append((ob0, ob1, ot1))
        faces_list.append((ob0, ot1, ot0))
        # Inner bore wall (outward from solid = inward toward centerline -r)
        faces_list.append((ib0, it1, ib1))
        faces_list.append((ib0, it0, it1))
        # Top annular cap (+z)
        faces_list.append((it0, ot0, ot1))
        faces_list.append((it0, ot1, it1))
        # Bottom annular cap (-z)
        faces_list.append((ib0, ob1, ob0))
        faces_list.append((ib0, ib1, ob1))

    rad = math.radians(tilt_x_deg)
    rot_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(rad), -math.sin(rad)],
            [0.0, math.sin(rad), math.cos(rad)],
        ],
        dtype=np.float64,
    )
    center = np.asarray(center_xyz, dtype=np.float64)
    verts_world = (verts_local @ rot_x.T) + center[None, :]
    axis_world = rot_x @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return verts_world, np.asarray(faces_list, dtype=np.int64), axis_world


# =============================================================================
# 1. Guide STL Geometry Ground-Truth Tests
# =============================================================================


def test_identical_meshes_binary_and_ascii_stl_zero_distance(tmp_path: Path) -> None:
    v, f = _make_closed_box(size_xyz=(22.0, 24.0, 18.0), offset_xyz=(5.0, -10.0, 2.0))
    bin_stl = tmp_path / "dibix_guide.stl"
    asc_stl = tmp_path / "bsr_guide.stl"
    mesh_io.write_stl_binary(bin_stl, v, f)
    _write_ascii_stl(asc_stl, v, f)

    res = bench.compare_guide_meshes(bin_stl, asc_stl, sample_spacing_mm=0.50)
    sym = res["symmetric_surface_distance_mm"]

    assert sym["rms_mm"] == pytest.approx(0.0, abs=1e-7)
    assert sym["mean_mm"] == pytest.approx(0.0, abs=1e-7)
    assert sym["p95_mm"] == pytest.approx(0.0, abs=1e-7)
    assert sym["p99_mm"] == pytest.approx(0.0, abs=1e-7)
    assert sym["hausdorff_max_mm"] == pytest.approx(0.0, abs=1e-7)
    assert res["face_count_delta"] == 0
    assert res["dibix_mesh"]["is_watertight"] is True
    assert res["dibix_mesh"]["is_closed_manifold"] is True
    assert res["bsr_mesh"]["is_watertight"] is True
    assert res["bsr_mesh"]["is_closed_manifold"] is True
    assert res["sampling_disclosure"]["evidence_tier"] == "ESTIMATED"


def test_translated_box_050mm_matches_closed_form_surface_integrals(tmp_path: Path) -> None:
    side_mm = 20.0
    shift_mm = 0.50
    v_a, f_a = _make_closed_box(size_xyz=(side_mm, side_mm, side_mm), offset_xyz=(0.0, 0.0, 0.0))
    v_b, f_b = _make_closed_box(size_xyz=(side_mm, side_mm, side_mm), offset_xyz=(shift_mm, 0.0, 0.0))

    stl_a = tmp_path / "box_a.stl"
    stl_b = tmp_path / "box_b.stl"
    mesh_io.write_stl_binary(stl_a, v_a, f_a)
    mesh_io.write_stl_binary(stl_b, v_b, f_b)

    # Exact closed-form surface integrals for cube [0, L]^3 translated by (delta, 0, 0):
    #   mean = delta / 3 + 2 * delta^3 / (9 * L^2)
    #   rms  = delta * sqrt(1/3 - 2*delta / (9*L) + delta^2 / (3*L^2))
    #   P95 = P99 = Hausdorff_max = delta (since >30% of surface area lies at distance == delta)
    analytic_mean = (shift_mm / 3.0) + (2.0 * (shift_mm ** 3)) / (9.0 * (side_mm ** 2))
    analytic_rms = shift_mm * math.sqrt(
        (1.0 / 3.0) - (2.0 * shift_mm) / (9.0 * side_mm) + (shift_mm ** 2) / (3.0 * (side_mm ** 2))
    )

    res = bench.compare_guide_meshes(stl_a, stl_b, sample_spacing_mm=0.25)
    sym = res["symmetric_surface_distance_mm"]

    assert sym["hausdorff_max_mm"] == pytest.approx(shift_mm, abs=5e-4)
    assert sym["p95_mm"] == pytest.approx(shift_mm, abs=5e-4)
    assert sym["p99_mm"] == pytest.approx(shift_mm, abs=5e-4)
    assert sym["mean_mm"] == pytest.approx(analytic_mean, abs=5e-4)
    assert sym["rms_mm"] == pytest.approx(analytic_rms, abs=5e-4)


def test_uniform_normal_offset_sheet_050mm() -> None:
    """Two open planar sheets separated along their normal by 0.50 mm have uniform 0.50 mm distance."""
    v0 = np.array(
        [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [20.0, 20.0, 0.0], [0.0, 20.0, 0.0]],
        dtype=np.float64,
    )
    v1 = v0 + np.array([0.0, 0.0, 0.50], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)

    res = bench.compare_guide_meshes((v0, faces), (v1, faces), sample_spacing_mm=0.25)
    sym = res["symmetric_surface_distance_mm"]

    assert res["dibix_mesh"]["is_watertight"] is False
    assert sym["mean_mm"] == pytest.approx(0.50, abs=0.002)
    assert sym["rms_mm"] == pytest.approx(0.50, abs=0.002)
    assert sym["p95_mm"] == pytest.approx(0.50, abs=0.002)
    assert sym["hausdorff_max_mm"] == pytest.approx(0.50, abs=0.002)


def test_optional_sleeve_bore_cylinder_axis_and_radius_recovery() -> None:
    v_dibix, f_dibix, _ax_d = _make_annular_sleeve_tube(
        inner_radius_mm=2.50,
        outer_radius_mm=10.0,
        height_mm=6.0,
        tilt_x_deg=0.0,
    )
    v_bsr, f_bsr, _ax_b = _make_annular_sleeve_tube(
        inner_radius_mm=2.56,
        outer_radius_mm=10.0,
        height_mm=6.0,
        tilt_x_deg=1.75,
    )
    specs = [
        {
            "fdi": 46,
            "center_lps": [15.0, -20.0, 5.0],
            "axis_lps": [0.0, 0.0, 1.0],
            "nominal_radius_mm": 2.53,
            "height_mm": 6.0,
        }
    ]
    res = bench.compare_guide_meshes(
        (v_dibix, f_dibix),
        (v_bsr, f_bsr),
        sample_spacing_mm=0.50,
        sleeve_specs=specs,
    )
    bores = res["sleeve_bore_comparisons"]
    assert bores is not None and len(bores) == 1
    bore = bores[0]
    assert bore["status"] == "MEASURED"
    assert bore["fdi"] == 46
    assert bore["dibix_radius_mm"] == pytest.approx(2.50, abs=1e-5)
    assert bore["bsr_radius_mm"] == pytest.approx(2.56, abs=1e-5)
    assert bore["radius_delta_mm"] == pytest.approx(-0.06, abs=1e-5)
    assert bore["axis_angle_deg"] == pytest.approx(1.75, abs=1e-3)


# =============================================================================
# 2. Implant Pose Ground-Truth Tests
# =============================================================================


def test_implant_pose_exact_030mm_entry_shift_and_250deg_tilt() -> None:
    length_mm = 10.0
    bsr_entry = np.array([12.0, -24.0, 4.0], dtype=np.float64)
    bsr_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    bsr_apex = bsr_entry + length_mm * bsr_axis

    # Exact 3D entry shift = sqrt(0.18^2 + 0.24^2) = 0.30 mm (0.18 lateral, +0.24 axial depth).
    dibix_entry = bsr_entry + np.array([0.18, 0.0, -0.24], dtype=np.float64)
    tilt_rad = math.radians(2.50)
    dibix_axis = np.array([0.0, math.sin(tilt_rad), -math.cos(tilt_rad)], dtype=np.float64)
    dibix_apex = dibix_entry + length_mm * dibix_axis
    expected_apex_dev = float(np.linalg.norm(dibix_apex - bsr_apex))

    bsr_plan = {
        "coordinate_frame": "CBCT_LPS",
        "units": "mm",
        "implants": [
            {
                "fdi": 46,
                "platform_lps": bsr_entry.tolist(),
                "apex_lps": bsr_apex.tolist(),
                "diameter_mm": 4.1,
                "length_mm": length_mm,
            }
        ],
    }
    dibix_plan = {
        "coordinate_frame": "CBCT_LPS",
        "implant_sites": [
            {
                "fdi": 46,
                "plan": {
                    "platform_lps": dibix_entry.tolist(),
                    "axis_lps": dibix_axis.tolist(),
                    "diameter_mm": 4.1,
                    "length_mm": length_mm,
                },
            }
        ],
    }

    cmp_res = bench.compare_implant_poses(dibix_plan, bsr_plan)
    assert cmp_res["all_sites_matched"] is True
    assert cmp_res["matched_fdi_sites"] == [46]
    site = cmp_res["sites"][0]

    assert site["entry_deviation_mm"] == pytest.approx(0.30, abs=1e-12)
    assert site["entry_lateral_deviation_mm"] == pytest.approx(0.18, abs=1e-12)
    assert site["depth_delta_mm"] == pytest.approx(0.24, abs=1e-12)
    assert site["angular_deviation_deg"] == pytest.approx(2.50, abs=1e-12)
    assert site["apex_deviation_mm"] == pytest.approx(expected_apex_dev, abs=1e-12)
    assert site["diameter_match"] is True
    assert site["length_match"] is True


def test_implant_pose_ras_conversion_and_zero_overlap_fails_closed() -> None:
    # Same physical implant expressed in RAS (-x, -y, +z) vs CBCT_LPS (+x, +y, +z) -> 0.0 deviation!
    lps_plan = [{"fdi": 16, "entry_lps": [10.0, -15.0, 8.0], "apex_lps": [10.0, -15.0, 18.0], "diameter_mm": 4.3}]
    ras_plan = {
        "coordinate_frame": "RAS",
        "implants": [
            {"fdi": 16, "entry": [-10.0, 15.0, 8.0], "apex": [-10.0, 15.0, 18.0], "diameter_mm": 4.5}
        ],
    }
    res = bench.compare_implant_poses(ras_plan, lps_plan)
    site = res["sites"][0]
    assert site["dibix_converted_from_ras"] is True
    assert site["entry_deviation_mm"] == pytest.approx(0.0, abs=1e-12)
    assert site["angular_deviation_deg"] == pytest.approx(0.0, abs=1e-12)
    assert site["diameter_match"] is False

    # Disjoint FDI sites must never report fake 0.0 summary metrics (Law #5).
    disjoint = bench.compare_implant_poses(
        [{"fdi": 36, "entry_lps": [0.0, 0.0, 0.0], "apex_lps": [0.0, 0.0, -10.0]}],
        lps_plan,
    )
    assert disjoint["all_sites_matched"] is False
    assert disjoint["n_matched_sites"] == 0
    assert disjoint["summary"]["max_entry_deviation_mm"] is None


# =============================================================================
# 3. Workflow Timing Comparison Tests (Honest Slowdowns)
# =============================================================================


def test_timings_honestly_reports_slowdowns_ratio_below_one(tmp_path: Path) -> None:
    csv_path = tmp_path / "timings.csv"
    # Prepend UTF-8 BOM to verify Windows Excel CSV compatibility.
    csv_content = (
        "\ufeffstep,dibix_seconds,bsr_seconds\n"
        "cbct_ios_registration,12.0,24.0\n"
        "implant_placement,15.0,15.0\n"
        "surgical_guide_cad,40.0,16.0\n"
    )
    csv_path.write_text(csv_content, encoding="utf-8")

    res = bench.compare_timings(csv_path)
    assert res["n_steps"] == 3
    by_step = {row["step"]: row for row in res["steps"]}

    assert by_step["cbct_ios_registration"]["speedup_ratio"] == pytest.approx(2.0, abs=1e-12)
    assert by_step["cbct_ios_registration"]["outcome"] == "FASTER"
    assert by_step["cbct_ios_registration"]["is_slowdown"] is False

    assert by_step["implant_placement"]["speedup_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert by_step["implant_placement"]["outcome"] == "EQUAL"

    # Slowdown step: DIBIX took 40s vs BSR 16s -> ratio = 0.40 (< 1.0), never hidden!
    cad_step = by_step["surgical_guide_cad"]
    assert cad_step["speedup_ratio"] == pytest.approx(0.40, abs=1e-12)
    assert cad_step["speedup_ratio"] < 1.0
    assert cad_step["delta_seconds"] == pytest.approx(24.0, abs=1e-12)
    assert cad_step["outcome"] == "SLOWER"
    assert cad_step["is_slowdown"] is True
    assert res["slower_steps"] == ["surgical_guide_cad"]
    assert res["overall_speedup_ratio"] == pytest.approx(55.0 / 67.0, abs=1e-12)


# =============================================================================
# 4. Physical 3D-Printed Guide Verification Tests (DoD #12 Fail-Closed)
# =============================================================================


def test_physical_fit_pass_and_fail_closed_cases() -> None:
    passing_row = {
        "sample_id": "GUIDE-R46-01",
        "passive_seating": "PASS",
        "rocking": "PASS",
        "inspection_window": "PASS",
        "sleeve_press_fit": "PASS",
        "sleeve_torque_ncm": 6.4,
        "nominal_bore_id_mm": 5.00,
        "measured_bore_id_mm": 5.04,
        "bore_ovality_mm": 0.02,
        "optical_scan_rms_mm": 0.09,
        "optical_scan_p95_mm": 0.17,
    }
    ok_res = bench.evaluate_physical_fit_log([passing_row])
    assert ok_res["overall_status"] == "PASS"
    assert ok_res["passed"] is True
    assert ok_res["samples"][0]["bore_id_error_mm"] == pytest.approx(0.04, abs=1e-12)

    failure_mutations = [
        ({"passive_seating": "FAIL"}, "PASSIVE_SEATING_FAILED"),
        ({"rocking": "FAIL"}, "ROCKING_DETECTED"),
        ({"inspection_window": "GAP"}, "INSPECTION_WINDOW_GAP_DETECTED"),
        ({"sleeve_press_fit": "LOOSE"}, "SLEEVE_RETENTION_FAILED"),
        ({"sleeve_torque_ncm": 3.0}, "SLEEVE_TORQUE_OUT_OF_RANGE"),
        ({"measured_bore_id_mm": 5.16}, "BORE_ID_ERROR_EXCEEDED"),
        ({"bore_ovality_mm": 0.08}, "BORE_OVALITY_EXCEEDED"),
        ({"optical_scan_rms_mm": 0.21}, "OPTICAL_SCAN_DEVIATION_EXCEEDED"),
        ({"passive_seating": ""}, "MISSING_REQUIRED_MEASUREMENT"),
        ({"measured_bore_id_mm": None, "nominal_bore_id_mm": None}, "MISSING_REQUIRED_MEASUREMENT"),
    ]
    for patch_fields, expected_code in failure_mutations:
        mutated = dict(passing_row)
        mutated.update(patch_fields)
        bad_res = bench.evaluate_physical_fit_log([mutated])
        assert bad_res["overall_status"] == "FAIL"
        assert bad_res["passed"] is False
        assert expected_code in bad_res["samples"][0]["failure_reasons"]

    with pytest.raises(bench.BenchmarkError):
        bench.evaluate_physical_fit_log([])


# =============================================================================
# 5. Zero-PHI / Zero-Host-Path Scrubbing & Full CLI End-to-End Tests
# =============================================================================


def test_cli_e2e_zero_host_path_echo_and_mandatory_disclaimer_stamp(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    nested_dir = tmp_path / "private_host_folder_do_not_echo"
    nested_dir.mkdir(parents=True)

    v, f = _make_closed_box(size_xyz=(20.0, 20.0, 20.0))
    dibix_stl = nested_dir / "dibix_raw_export.stl"
    bsr_stl = nested_dir / "bsr_raw_export.stl"
    mesh_io.write_stl_binary(dibix_stl, v, f)
    mesh_io.write_stl_binary(bsr_stl, v, f)

    dibix_plan = nested_dir / "dibix_plan.json"
    bsr_plan = nested_dir / "bsr_plan.json"
    plan_obj = {
        "coordinate_frame": "CBCT_LPS",
        "implants": [
            {"fdi": 46, "platform_lps": [0.0, 0.0, 0.0], "apex_lps": [0.0, 0.0, -10.0], "diameter_mm": 4.1}
        ],
    }
    dibix_plan.write_text(json.dumps(plan_obj), encoding="utf-8")
    bsr_plan.write_text(json.dumps(plan_obj), encoding="utf-8")

    timings_csv = nested_dir / "timings.csv"
    timings_csv.write_text("step,dibix_seconds,bsr_seconds\ncad_step,25.0,20.0\n", encoding="utf-8")

    phys_csv = nested_dir / "physical.csv"
    phys_csv.write_text(
        "sample_id,passive_seating,rocking,sleeve_press_fit,bore_id_error_mm\n"
        "SAMPLE-01,PASS,PASS,PASS,0.03\n",
        encoding="utf-8",
    )

    out_json = nested_dir / "report.json"
    out_md = nested_dir / "report.md"

    rc = bench.main(
        [
            "--case-label",
            "BENCH-R46-01",
            "--dibix-stl",
            str(dibix_stl),
            "--bsr-stl",
            str(bsr_stl),
            "--dibix-plan",
            str(dibix_plan),
            "--bsr-plan",
            str(bsr_plan),
            "--timings",
            str(timings_csv),
            "--physical-log",
            str(phys_csv),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    json_text = out_json.read_text(encoding="utf-8")
    md_text = out_md.read_text(encoding="utf-8")
    parsed = json.loads(json_text)

    assert parsed["disclaimer"] == bench.BENCHMARK_DISCLAIMER_STAMP
    assert bench.BENCHMARK_DISCLAIMER_STAMP in md_text
    assert "private_host_folder_do_not_echo" not in json_text
    assert "private_host_folder_do_not_echo" not in md_text
    assert "dibix_raw_export.stl" not in json_text
    assert "dibix_raw_export.stl" not in md_text
    assert str(tmp_path) not in json_text
    assert str(tmp_path) not in md_text

    # Error path on missing file must also scrub host paths from stderr!
    missing_stl = nested_dir / "missing_secret_file.stl"
    rc_err = bench.main(["--dibix-stl", str(missing_stl), "--bsr-stl", str(bsr_stl)])
    assert rc_err == 2
    captured = capsys.readouterr()
    assert "private_host_folder_do_not_echo" not in captured.err
    assert "missing_secret_file.stl" not in captured.err


def test_phi_and_f06_and_embedded_paths_fail_closed_with_zero_echo() -> None:
    posix_secret = "/" + "/".join(("Users", "secret_doctor", "case46.stl"))
    win_secret = ":\\".join(("C", "ClinicSecret\\case46.stl"))
    assert bench.scrub_host_paths(f"loaded from {posix_secret} and {win_secret}") == (
        "loaded from [REDACTED_PATH] and [REDACTED_PATH]"
    )

    forbidden_Payloads = [
        ("Nguyen Van A", "Nguyen"),
        ("PatientName: Tran Thi B", "Tran"),
        ("0901234567", "0901234567"),
        ("(0010,0010)", "0010"),
        ("1250 HU cortical", "1250"),
        ("Misch D2 bone", "Misch"),
        (posix_secret, "secret_doctor"),
        (win_secret, "ClinicSecret"),
    ]
    for bad_token, forbidden_echo in forbidden_Payloads:
        with pytest.raises(bench.BenchmarkError) as exc_info:
            bench.compare_timings([{"step": bad_token, "dibix_seconds": 10.0, "bsr_seconds": 12.0}])
        assert forbidden_echo not in str(exc_info.value)

        with pytest.raises(bench.BenchmarkError) as exc_info_phys:
            bench.evaluate_physical_fit_log(
                [
                    {
                        "sample_id": "GUIDE-01",
                        "passive_seating": "PASS",
                        "rocking": "PASS",
                        "sleeve_press_fit": "PASS",
                        "bore_id_error_mm": 0.02,
                        "notes": bad_token,
                    }
                ]
            )
        assert forbidden_echo not in str(exc_info_phys.value)


# =============================================================================
# 6. Python 3.9 AST, Zero Forbidden Imports, Zero Silent Except, & Protocol Gate
# =============================================================================


def test_export_directory_and_read_stl_hook_and_cli_arg_pairing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    export_dir = tmp_path / "dibix_export_pkg"
    export_dir.mkdir()
    v, f = _make_closed_box(size_xyz=(20.0, 20.0, 20.0))
    mesh_io.write_stl_binary(export_dir / "guide.stl", v, f)
    plan_payload = {
        "coordinate_system": "CBCT_LPS",
        "unit": "mm",
        "implants": [
            {"fdi": 46, "platform_lps": [1.0, 2.0, 3.0], "apex_lps": [1.0, 2.0, -7.0], "diameter_mm": 4.0}
        ],
    }
    (export_dir / "nav_plan_RESEARCH_ONLY.json").write_text(json.dumps(plan_payload), encoding="utf-8")

    bsr_stl = tmp_path / "bsr.stl"
    mesh_io.write_stl_binary(bsr_stl, v, f)
    bsr_plan = tmp_path / "bsr_plan.json"
    bsr_plan.write_text(json.dumps(plan_payload), encoding="utf-8")

    calls: List[Path] = []

    def _custom_read_stl(path: Path) -> Tuple[np.ndarray, np.ndarray]:
        calls.append(Path(path))
        return mesh_io.load_mesh(path)

    monkeypatch.setattr(mesh_io, "read_stl", _custom_read_stl, raising=False)
    rep = bench.run_benchmark(
        dibix_stl=export_dir,
        bsr_stl=bsr_stl,
        dibix_plan=export_dir,
        bsr_plan=bsr_plan,
    )
    assert len(calls) == 2
    assert rep["guide_mesh_comparison"]["symmetric_surface_distance_mm"]["rms_mm"] == pytest.approx(0.0, abs=1e-7)
    assert rep["implant_pose_comparison"]["sites"][0]["entry_deviation_mm"] == pytest.approx(0.0, abs=1e-12)

    # Verify a genuine 64-hex SHA-256 containing >=9 decimal digits passes zero-PHI check.
    rep["inputs"]["dibix_stl"]["sha256"] = "0123456789" + ("a" * 54)
    bench.assert_zero_phi_and_paths(rep)

    # Unpaired CLI flags must fail closed with exit code 2.
    assert bench.main(["--dibix-stl", str(bsr_stl)]) == 2
    assert bench.main(["--dibix-plan", str(bsr_plan)]) == 2
    assert bench.main([]) == 2


def test_python39_ast_zero_forbidden_imports_zero_silent_except_and_portability() -> None:
    assert PROTOCOL_PATH.is_file()
    proto_text = PROTOCOL_PATH.read_text(encoding="utf-8")
    assert bench.BENCHMARK_DISCLAIMER_STAMP in proto_text
    assert "DoD #11" in proto_text and "DoD #12" in proto_text

    forbidden_roots = frozenset({"qt", "slicer", "vtk", "matplotlib", "PyQt5", "PySide2", "PySide6"})

    for py_path in (SCRIPT_PATH, THIS_TEST_PATH):
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path), feature_version=(3, 9))

        has_future_annot = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
            for node in tree.body
        )
        assert has_future_annot, f"{py_path.name} missing from __future__ import annotations"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".", 1)[0]
                    assert root_mod not in forbidden_roots, f"Forbidden import {root_mod} in {py_path.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".", 1)[0]
                assert root_mod not in forbidden_roots, f"Forbidden import {root_mod} in {py_path.name}"
            elif isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except: prohibited in {py_path.name}:{node.lineno}"
                is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                assert not is_only_pass, f"Silent except: pass prohibited in {py_path.name}:{node.lineno}"

    import check_portability

    for py_path in (SCRIPT_PATH, THIS_TEST_PATH):
        violations = check_portability.scan_file(py_path)
        assert violations == [], f"Portability violations in {py_path.name}: {violations}"


# =============================================================================
# 7. Adversarial Pre-Audit Regression Tests
# =============================================================================


def test_multiscale_kdtree_never_misses_large_flat_face_behind_tiny_cluster() -> None:
    """Dense tiny triangles hovering near a large flat face must not mask true nearest distance."""
    v_flat = np.array(
        [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [20.0, 20.0, 0.0], [0.0, 20.0, 0.0]],
        dtype=np.float64,
    )
    f_flat = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    qx, qy = 10.10, 10.09
    tiny_v: List[List[float]] = []
    tiny_f: List[List[int]] = []
    base = 4
    for i in range(12):
        ang = 2.0 * math.pi * i / 12.0
        cx = qx + 0.005 * math.cos(ang)
        cy = qy + 0.005 * math.sin(ang)
        tiny_v.extend([[cx, cy, 0.04], [cx + 0.001, cy, 0.04], [cx, cy + 0.001, 0.04]])
        tiny_f.append([base, base + 1, base + 2])
        base += 3
    v_b = np.vstack((v_flat, np.asarray(tiny_v, dtype=np.float64)))
    f_b = np.vstack((f_flat, np.asarray(tiny_f, dtype=np.int64)))

    q_pts, _w, t_pts, t_fids, _eff = bench._sample_surface_deterministic(
        v_b,
        f_b,
        target_spacing_mm=0.20,
        max_subtriangles=120_000,
        sampling_mode="dense_surface",
    )
    assert len(q_pts) > 0
    trees = bench._build_scale_bucket_trees(
        t_pts, t_fids, v_b, f_b, sampling_mode="dense_surface"
    )
    d = bench._query_nearest_surface_dist(
        np.array([[qx, qy, 0.005]], dtype=np.float64),
        trees,
        t_fids,
        v_b,
        f_b,
        sampling_mode="dense_surface",
    )
    assert d[0] == pytest.approx(0.005, abs=1e-12)


def test_mesh_fail_closed_on_bool_float_nonfinite_unreferenced_and_nonmanifold() -> None:
    v_box, f_box = _make_closed_box(size_xyz=(20.0, 20.0, 20.0))

    # Bool vertices & float/bool faces must be rejected strictly.
    v_bool = np.array([[True, False, False], [False, True, False], [False, False, True]])
    f_tri = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(bench.BenchmarkError):
        bench.compare_guide_meshes((v_bool, f_tri), (v_box, f_box))
    with pytest.raises(bench.BenchmarkError):
        bench.compare_guide_meshes((v_box, np.array([[0.9, 1.1, 2.9]])), (v_box, f_box))
    with pytest.raises(bench.BenchmarkError):
        bench.compare_guide_meshes((v_box, np.array([[True, False, False]])), (v_box, f_box))

    # NaN / Inf / all-degenerate / empty meshes must fail closed.
    v_nan = v_box.copy()
    v_nan[0, 0] = float("nan")
    with pytest.raises(bench.BenchmarkError):
        bench.compare_guide_meshes((v_nan, f_box), (v_box, f_box))
    with pytest.raises(bench.BenchmarkError):
        bench.compare_guide_meshes(
            (np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)),
            (v_box, f_box),
        )
    v_degen = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(bench.BenchmarkError):
        bench.compare_guide_meshes((v_degen, f_tri), (v_degen, f_tri))

    # Extreme overflow coordinate must wrap MeshError cleanly into BenchmarkError.
    v_huge = v_box * 1e200
    with pytest.raises(bench.BenchmarkError):
        bench.compare_guide_meshes((v_huge, f_box), (v_box, f_box))

    # Unreferenced stray vertex must not corrupt symmetric Hausdorff max.
    v_with_orphan = np.vstack((v_box, np.array([[999.0, 999.0, 999.0]], dtype=np.float64)))
    res_orphan = bench.compare_guide_meshes((v_with_orphan, f_box), (v_box, f_box), sample_spacing_mm=2.0)
    assert res_orphan["symmetric_surface_distance_mm"]["hausdorff_max_mm"] == pytest.approx(0.0, abs=1e-7)

    # Non-manifold T-junction reports fail-closed QC flags and surfaces them in Markdown.
    v_nm = np.array(
        [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [10.0, 20.0, 0.0], [10.0, -20.0, 0.0], [10.0, 0.0, 20.0]],
        dtype=np.float64,
    )
    f_nm = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int64)
    res_nm = bench.compare_guide_meshes((v_nm, f_nm), (v_nm, f_nm), sample_spacing_mm=2.0)
    assert res_nm["dibix_mesh"]["non_manifold_edges"] == 1
    assert res_nm["dibix_mesh"]["is_closed_manifold"] is False
    assert res_nm["dibix_mesh"]["geometry_manifold_ok"] is False
    assert res_nm["dibix_mesh"]["strict_cad_ok"] is False

    # Vertices-only disclosure must accurately state vertices_only mode.
    res_vo = bench.compare_guide_meshes(
        (v_box, f_box), (v_box, f_box), sampling_mode="vertices_only"
    )
    assert "Vertices-only" in res_vo["sampling_disclosure"]["disclosure"]


def test_se3_pose_nested_ras_frame_matrix_and_length_consistency() -> None:
    # Nested K14 site_plan_spec declaring RAS inside plan must convert cleanly to CBCT_LPS.
    lps_plan = [
        {"fdi": 46, "platform_lps": [10.0, -20.0, 5.0], "apex_lps": [10.0, -20.0, -5.0], "length_mm": 10.0}
    ]
    nested_ras = {
        "implant_sites": [
            {
                "fdi": 46,
                "plan": {
                    "coordinate_frame": "RAS",
                    "platform_lps": [-10.0, 20.0, 5.0],
                    "apex_lps": [-10.0, 20.0, -5.0],
                    "length_mm": 10.0,
                },
            }
        ]
    }
    cmp_ok = bench.compare_implant_poses(nested_ras, lps_plan)
    assert cmp_ok["sites"][0]["dibix_converted_from_ras"] is True
    assert cmp_ok["sites"][0]["entry_deviation_mm"] == pytest.approx(0.0, abs=1e-12)
    assert cmp_ok["sites"][0]["apex_deviation_mm"] == pytest.approx(0.0, abs=1e-12)

    # Contradictory explicit length_mm vs |apex - entry| must fail closed.
    bad_len = [{"fdi": 46, "platform_lps": [0.0, 0.0, 0.0], "apex_lps": [0.0, 0.0, -10.0], "length_mm": 12.0}]
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan(bad_len)

    # Boolean matrix_4x4 must not bypass frames.assert_rigid via float64 cast.
    bool_mat = [
        [True, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan([{"fdi": 46, "matrix_4x4": bool_mat, "length_mm": 10.0}])

    # Reflection matrix (det = -1) and inconsistent matrix translation/axis must fail closed.
    refl_mat = [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan([{"fdi": 46, "matrix_4x4": refl_mat, "length_mm": 10.0}])

    id_mat = [
        [1.0, 0.0, 0.0, 5.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan(
            [{"fdi": 46, "platform_lps": [0.0, 0.0, 0.0], "axis_lps": [0.0, 0.0, 1.0], "length_mm": 10.0, "matrix_4x4": id_mat}]
        )

    # Conflicting site map FDI key vs inner fdi, and conflicting frame aliases, must fail closed.
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan(
            {"sites": {"46": {"fdi": 36, "entry_lps": [0.0, 0.0, 0.0], "apex_lps": [0.0, 0.0, -10.0]}}}
        )
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan(
            {
                "coordinate_frame": "CBCT_LPS",
                "frame": "RAS",
                "implants": [{"fdi": 46, "entry_lps": [0.0, 0.0, 0.0], "apex_lps": [0.0, 0.0, -10.0]}],
            }
        )

    # Pre-loaded site dict with NaN or non-unit axis passed directly must fail closed.
    with pytest.raises(bench.BenchmarkError):
        bench.compare_implant_poses(
            {
                "sites_by_fdi": {
                    46: {
                        "entry_lps": np.array([0.0, 0.0, 0.0]),
                        "apex_lps": np.array([0.0, 0.0, -10.0]),
                        "axis_lps": np.array([0.0, 0.0, -2.0]),
                        "diameter_mm": 4.0,
                        "length_mm": 10.0,
                        "converted_from_ras": False,
                    }
                }
            },
            lps_plan,
        )


def test_strict_json_csv_rocking_polarity_bore_conflict_and_evildict_guards(tmp_path: Path) -> None:
    # Bare "rocking" key must fail closed on ambiguous YES/TRUE/True instead of silently passing!
    base_phys = {
        "sample_id": "GUIDE-ADV-01",
        "passive_seating": "PASS",
        "sleeve_press_fit": "PASS",
        "bore_id_error_mm": 0.02,
    }
    for ambiguous_rocking in ("YES", "TRUE", "1", True, "NO", "FALSE", False):
        row = dict(base_phys)
        row["rocking"] = ambiguous_rocking
        res = bench.evaluate_physical_fit_log([row])
        assert res["overall_status"] == "FAIL"
        assert "MISSING_REQUIRED_MEASUREMENT" in res["samples"][0]["failure_reasons"]

    # Contradictory bore_id_error_mm vs (measured_bore_id_mm - nominal_bore_id_mm) must fail closed.
    bad_bore = dict(base_phys)
    bad_bore.update(
        {"rocking": "PASS", "measured_bore_id_mm": 5.30, "nominal_bore_id_mm": 5.00}
    )
    with pytest.raises(bench.BenchmarkError):
        bench.evaluate_physical_fit_log([bad_bore])

    # Duplicate JSON keys, NaN JSON constants, duplicate CSV headers, and ragged CSV rows must fail closed.
    dup_json = tmp_path / "dup.json"
    dup_json.write_text('{"fdi": 46, "fdi": 36}', encoding="utf-8")
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan(dup_json)

    nan_json = tmp_path / "nan.json"
    nan_json.write_text('[{"step": "a", "dibix_seconds": NaN, "bsr_seconds": 1.0}]', encoding="utf-8")
    with pytest.raises(bench.BenchmarkError):
        bench.load_timings(nan_json)

    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("step,dibix_seconds,dibix_seconds,bsr_seconds\na,1,2,3\n", encoding="utf-8")
    with pytest.raises(bench.BenchmarkError):
        bench.load_timings(dup_csv)

    ragged_csv = tmp_path / "ragged.csv"
    ragged_csv.write_text("step,dibix_seconds,bsr_seconds\na,1,2,extra\n", encoding="utf-8")
    with pytest.raises(bench.BenchmarkError):
        bench.load_timings(ragged_csv)

    # Non-plain dict subclass (EvilDict) must remain rejected by assert_zero_phi_and_paths.
    class _EvilDict(dict):
        pass

    evil_rep = bench.run_benchmark(
        timings=[{"step": "cad", "dibix_seconds": 12.0, "bsr_seconds": 10.0}]
    )
    evil_rep["extra"] = _EvilDict({"k": "v"})
    with pytest.raises(bench.BenchmarkError):
        bench.assert_zero_phi_and_paths(evil_rep)

    # Markdown report surfaces non-manifold counts and overall timing slowdown outcome.
    md = bench.render_markdown_report(
        bench.run_benchmark(
            timings=[{"step": "cad", "dibix_seconds": 12.0, "bsr_seconds": 10.0}]
        )
    )
    assert "**TOTAL**" in md and "**SLOWER**" in md

    # Host path scrubber handles POSIX-style //server/share paths and '+' chars.
    unc_posix = "/" + "/server/share/case+01.stl"
    assert bench.scrub_host_paths(f"src={unc_posix}") == "src=[REDACTED_PATH]"

    # Symlink output target must fail closed with exit code 2.
    real_target = tmp_path / "real.json"
    link_target = tmp_path / "link.json"
    real_target.write_text("{}", encoding="utf-8")
    link_target.symlink_to(real_target)
    t_csv = tmp_path / "ok.csv"
    t_csv.write_text("step,dibix_seconds,bsr_seconds\ncad,12.0,10.0\n", encoding="utf-8")
    assert bench.main(["--timings", str(t_csv), "--out-json", str(link_target)]) == 2

    # Missing sleeve_specs required keys raise BenchmarkError instead of raw KeyError.
    v_box, f_box = _make_closed_box(size_xyz=(20.0, 20.0, 20.0))
    with pytest.raises(bench.BenchmarkError):
        bench.compare_guide_meshes(
            (v_box, f_box), (v_box, f_box), sleeve_specs=[{"fdi": 46}]
        )


def test_logarithmic_multiscale_kdtree_distant_sliver_no_blind_spot() -> None:
    """Distant 100 mm sliver must not push a 3 mm face into the tiny-triangle bucket."""
    v_far = np.array([[500.0, 0.0, 0.0], [600.0, 0.0, 0.0], [550.0, 10.0, 0.0]], dtype=np.float64)
    f_far = np.array([[0, 1, 2]], dtype=np.int64)
    v_mid = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 3.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float64)
    f_mid = np.array([[3, 4, 5], [3, 5, 6]], dtype=np.int64)
    qx, qy = 2.1, 0.7
    tiny_v: List[List[float]] = []
    tiny_f: List[List[int]] = []
    base = 7
    for i in range(20):
        ang = 2.0 * math.pi * i / 20.0
        cx = qx + 0.005 * math.cos(ang)
        cy = qy + 0.005 * math.sin(ang)
        tiny_v.extend([[cx, cy, 0.04], [cx + 0.001, cy, 0.04], [cx, cy + 0.001, 0.04]])
        tiny_f.append([base, base + 1, base + 2])
        base += 3
    v_all = np.vstack((v_far, v_mid, np.asarray(tiny_v, dtype=np.float64)))
    f_all = np.vstack((f_far, f_mid, np.asarray(tiny_f, dtype=np.int64)))

    _, _, t_pts, t_fids, _eff = bench._sample_surface_deterministic(
        v_all,
        f_all,
        target_spacing_mm=2.0,
        max_subtriangles=120_000,
        sampling_mode="dense_surface",
    )
    trees = bench._build_scale_bucket_trees(
        t_pts, t_fids, v_all, f_all, sampling_mode="dense_surface"
    )
    d = bench._query_nearest_surface_dist(
        np.array([[qx, qy, 0.005]], dtype=np.float64),
        trees,
        t_fids,
        v_all,
        f_all,
        sampling_mode="dense_surface",
    )
    assert d[0] == pytest.approx(0.005, abs=1e-12)


def test_sha256_path_scoping_deepcopy_evildict_alias_conflicts_and_atomic_out_pair(
    tmp_path: Path,
) -> None:
    # 1. Arbitrary *_sha256 keys and unknown inputs roles must not bypass digit-run PHI checks.
    rep = bench.run_benchmark(timings=[{"step": "cad", "dibix_seconds": 10.0, "bsr_seconds": 12.0}])
    rep_smug = dict(rep)
    rep_smug["smuggled_sha256"] = "0901234567" + ("0" * 54)
    with pytest.raises(bench.BenchmarkError):
        bench.assert_zero_phi_and_paths(rep_smug)

    rep_bad_role = dict(rep)
    rep_bad_role["inputs"] = {"evil_role": {"role": "evil_role", "sha256": "0901234567" + ("0" * 54), "size_bytes": 1}}
    with pytest.raises(bench.BenchmarkError):
        bench.assert_zero_phi_and_paths(rep_bad_role)

    # 2. Custom __deepcopy__ EvilDict must fail closed with BenchmarkError (never run __deepcopy__).
    class _EvilCopyDict(dict):
        def __deepcopy__(self, memo: object) -> object:
            raise RuntimeError("deepcopy_must_not_run")

    rep_evil = dict(rep)
    rep_evil["extra"] = _EvilCopyDict({"k": "v"})
    with pytest.raises(bench.BenchmarkError):
        bench.assert_zero_phi_and_paths(rep_evil)

    # 3. render_markdown_report rejects non-plain dict subclass and incomplete schema cleanly.
    with pytest.raises(bench.BenchmarkError):
        bench.render_markdown_report(_EvilCopyDict(rep))
    with pytest.raises(bench.BenchmarkError):
        bench.render_markdown_report({"disclaimer": bench.BENCHMARK_DISCLAIMER_STAMP})

    # 4. Contradictory alias columns fail closed across plan, timings, and physical fit logs.
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan([{"fdi": 46, "entry_lps": [0, 0, 0], "apex_lps": [0, 0, -10], "apex": [0, 0, -15]}])
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan([{"fdi": 46, "entry_lps": [0, 0, 0], "axis_lps": [0, 0, -1], "axis": [1, 0, 0], "length_mm": 10.0}])
    with pytest.raises(bench.BenchmarkError):
        bench.compare_timings([{"step": "cad", "dibix_seconds": 10.0, "dibix_s": 99.0, "bsr_seconds": 12.0}])
    with pytest.raises(bench.BenchmarkError):
        bench.compare_timings([{"step": "cad", "stage": "other", "dibix_seconds": 10.0, "bsr_seconds": 12.0}])

    base_phys = {
        "sample_id": "GUIDE-ALIAS-01",
        "passive_seating": "PASS",
        "rocking": "PASS",
        "sleeve_press_fit": "PASS",
        "bore_id_error_mm": 0.02,
    }
    for conflict in (
        {"passive_seating_pass": "FAIL"},
        {"inspection_window": "PASS", "inspection_window_pass": "FAIL"},
        {"sleeve_retention": "FAIL"},
        {"sleeve_torque_ncm": 6.0, "press_fit_torque_ncm": 1.0},
        {"measured_bore_id_mm": 5.02, "printed_bore_id_mm": 5.50, "nominal_bore_id_mm": 5.00},
        {"bore_ovality_mm": 0.02, "printed_bore_ovality_mm": 0.99},
    ):
        row = dict(base_phys)
        row.update(conflict)
        with pytest.raises(bench.BenchmarkError):
            bench.evaluate_physical_fit_log([row])

    # 5. Atomic output-pair pre-validation: symlink out_md leaves no leaked out_json; identical paths rejected.
    t_csv = tmp_path / "t.csv"
    t_csv.write_text("step,dibix_seconds,bsr_seconds\ncad,10,12\n", encoding="utf-8")
    out_json = tmp_path / "report_pair.json"
    real_md = tmp_path / "real.md"
    real_md.write_text("keep", encoding="utf-8")
    link_md = tmp_path / "link.md"
    link_md.symlink_to(real_md)

    assert bench.main(["--timings", str(t_csv), "--out-json", str(out_json), "--out-md", str(link_md)]) == 2
    assert not out_json.exists()
    assert real_md.read_text(encoding="utf-8") == "keep"

    same_out = tmp_path / "same.out"
    assert bench.main(["--timings", str(t_csv), "--out-json", str(same_out), "--out-md", str(same_out)]) == 2
    assert not same_out.exists()
