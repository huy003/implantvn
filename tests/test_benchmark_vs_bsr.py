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
        "dataset_id": "BENCH-R46-01",
        "image": {"volume_sha256": "a" * 64, "ios_sha256": "b" * 64},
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
    assert parsed["dataset_pairing"]["pairing_status"] == "INDEPENDENTLY_VERIFIED"
    assert parsed["evidence_classification"]["dod11_complete"] is True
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


# =============================================================================
# 8. Codex Independent Audit R2 Regression Tests (P1-1..P1-6, P2-1..P2-8, P3-1)
# =============================================================================


def _make_closed_prism(
    *,
    radius_mm: float,
    z_bot: float,
    z_top: float,
    n_sides: int,
    top_center_xy: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a watertight outward-oriented closed regular n-sided prism with fan-triangulated caps."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    cx_b, cy_b = 0.0, 0.0
    cx_t, cy_t = top_center_xy
    verts = np.vstack(
        [
            np.column_stack((radius_mm * np.cos(angles), radius_mm * np.sin(angles), np.full(n_sides, z_bot))),
            np.column_stack((radius_mm * np.cos(angles), radius_mm * np.sin(angles), np.full(n_sides, z_top))),
            np.array([[cx_b, cy_b, z_bot], [cx_t, cy_t, z_top]], dtype=np.float64),
        ]
    )
    bot_c = 2 * n_sides
    top_c = 2 * n_sides + 1
    faces_list: List[Tuple[int, int, int]] = []
    for i in range(n_sides):
        ip = (i + 1) % n_sides
        b0, b1 = i, ip
        t0, t1 = n_sides + i, n_sides + ip
        faces_list.append((b0, b1, t1))
        faces_list.append((b0, t1, t0))
        faces_list.append((bot_c, b1, b0))
        faces_list.append((top_c, t0, t1))
    return verts, np.asarray(faces_list, dtype=np.int64)


def _make_cube_with_split_lid(
    *,
    side_mm: float,
    split_lid_at_center: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cube of side ``side_mm`` with its top face centered at ``(0, 0, 0)``."""
    hs = 0.5 * side_mm
    verts = [
        [-hs, -hs, -side_mm],
        [+hs, -hs, -side_mm],
        [+hs, +hs, -side_mm],
        [-hs, +hs, -side_mm],
        [-hs, -hs, 0.0],
        [+hs, -hs, 0.0],
        [+hs, +hs, 0.0],
        [-hs, +hs, 0.0],
    ]
    faces = [
        [0, 2, 1],
        [0, 3, 2],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ]
    if split_lid_at_center:
        verts.append([0.0, 0.0, 0.0])
        c = 8
        faces.extend([[4, 5, c], [5, 6, c], [6, 7, c], [7, 4, c]])
    else:
        faces.extend([[4, 5, 6], [4, 6, 7]])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _combine_meshes(
    m1: Tuple[np.ndarray, np.ndarray],
    m2: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    v1, f1 = m1
    v2, f2 = m2
    return np.vstack((v1, v2)), np.vstack((f1, f2 + len(v1)))


def test_p1_1_dataset_pairing_validation_self_cmp_and_evidence_classification(tmp_path: Path) -> None:
    from ivn import nav_export

    def _nav_plan_json(vol_sha: str, *, notes_source: str, ios_sha: str | None = None) -> dict:
        img = nav_export.make_image(volume_sha256=vol_sha, modality="CBCT")
        imp = nav_export.make_implant(
            id="IMP-46",
            fdi=46,
            platform_lps=[0.0, 0.0, 0.0],
            apex_lps=[0.0, 0.0, -10.0],
            diameter_mm=4.1,
        )
        pl = nav_export.make_plan(img, [imp], source=notes_source, created_utc="2026-12-19T00:00:00Z")
        obj = nav_export.plan_to_dict(pl)
        if ios_sha is not None:
            obj["ios_sha256"] = ios_sha
        return obj

    # 1. Conflicting image.volume_sha256 must fail closed even under operator_attested.
    p_a = _nav_plan_json("a" * 64, notes_source="dibix_export", ios_sha="c" * 64)
    p_b = _nav_plan_json("b" * 64, notes_source="bsr_export", ios_sha="c" * 64)
    with pytest.raises(bench.BenchmarkError):
        bench.compare_implant_poses(p_a, p_b)
    with pytest.raises(bench.BenchmarkError):
        bench.run_benchmark(dibix_plan=p_a, bsr_plan=p_b, pairing_attestation="operator_attested")

    # 2. Conflicting dataset_id / case_id / ios_sha256 / shape_ijk must fail closed.
    p_ds1 = {
        "dataset_id": "DS-01",
        "image": {"volume_sha256": "a" * 64, "shape_ijk": [100, 100, 100]},
        "implants": [{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10]}],
    }
    for patch in (
        {"dataset_id": "DS-02"},
        {"image": {"volume_sha256": "a" * 64, "shape_ijk": [128, 100, 100]}},
    ):
        p_bad = dict(p_ds1)
        p_bad.update(patch)
        with pytest.raises(bench.BenchmarkError):
            bench.compare_implant_poses(p_ds1, p_bad)

    p_ios_a = _nav_plan_json("a" * 64, notes_source="dibix_export", ios_sha="c" * 64)
    p_ios_b = _nav_plan_json("a" * 64, notes_source="bsr_export", ios_sha="d" * 64)
    with pytest.raises(bench.BenchmarkError):
        bench.compare_implant_poses(p_ios_a, p_ios_b)

    # 3. Matching source hashes with DIFFERENT exported plan bytes -> INDEPENDENTLY_VERIFIED.
    f_d = tmp_path / "dibix_plan.json"
    f_b = tmp_path / "bsr_plan.json"
    p_match_d = _nav_plan_json("a" * 64, notes_source="dibix_export", ios_sha="c" * 64)
    p_match_b = _nav_plan_json("a" * 64, notes_source="bsr_export", ios_sha="c" * 64)
    f_d.write_text(json.dumps(p_match_d), encoding="utf-8")
    f_b.write_text(json.dumps(p_match_b), encoding="utf-8")
    v, f = _make_closed_box(size_xyz=(10.0, 10.0, 10.0))
    s_d = tmp_path / "dibix.stl"
    s_b = tmp_path / "bsr.stl"
    mesh_io.write_stl_binary(s_d, v, f)
    mesh_io.write_stl_binary(s_b, v, f)
    t_csv = tmp_path / "t.csv"
    t_csv.write_text("step,dibix_seconds,bsr_seconds\ncad,5,5\n", encoding="utf-8")

    rep_ok = bench.run_benchmark(
        dibix_plan=f_d, bsr_plan=f_b, dibix_stl=s_d, bsr_stl=s_b, timings=t_csv
    )
    assert rep_ok["dataset_pairing"]["pairing_status"] == "INDEPENDENTLY_VERIFIED"
    assert rep_ok["dataset_pairing"]["plan_file_digests_identical"] is False
    assert rep_ok["evidence_classification"]["dod11_complete"] is True
    assert rep_ok["evidence_classification"]["evidence_status"] == "DOD11_MEASURED_PAIRED"
    assert rep_ok["disclaimer"] == bench.BENCHMARK_DISCLAIMER_STAMP

    # 4. Self-comparison rejected for both plans and STLs.
    with pytest.raises(bench.BenchmarkError):
        bench.run_benchmark(dibix_plan=f_d, bsr_plan=f_d)
    with pytest.raises(bench.BenchmarkError):
        bench.run_benchmark(dibix_stl=s_d, bsr_stl=s_d)

    # 5. Role-specific unambiguous directory selection.
    shared_dir = tmp_path / "shared_export"
    shared_dir.mkdir()
    (shared_dir / "nav_plan_RESEARCH_ONLY.json").write_text(json.dumps(p_match_d), encoding="utf-8")
    (shared_dir / "bsr_plan.json").write_text(json.dumps(p_match_b), encoding="utf-8")
    rep_dir = bench.run_benchmark(dibix_plan=shared_dir, bsr_plan=shared_dir)
    assert rep_dir["inputs"]["dibix_plan"]["sha256"] != rep_dir["inputs"]["bsr_plan"]["sha256"]
    assert rep_dir["dataset_pairing"]["pairing_status"] == "INDEPENDENTLY_VERIFIED"

    dibix_only_dir = tmp_path / "dibix_only_dir"
    dibix_only_dir.mkdir()
    (dibix_only_dir / "nav_plan_RESEARCH_ONLY.json").write_text(json.dumps(p_match_d), encoding="utf-8")
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan(dibix_only_dir, role="bsr_plan")

    # 6. Physical-only, synthetic, and unverified/attested runs are distinguished clearly.
    phys_row = {
        "sample_id": "G-01",
        "passive_seating": "PASS",
        "rocking": "PASS",
        "sleeve_press_fit": "PASS",
        "bore_id_error_mm": 0.02,
    }
    rep_phys = bench.run_benchmark(physical_log=[phys_row])
    assert rep_phys["disclaimer"] == bench.PHYSICAL_ONLY_DISCLAIMER_STAMP
    assert "on paired dataset" not in rep_phys["disclaimer"]
    assert rep_phys["dataset_pairing"]["pairing_status"] == "UNAVAILABLE"
    assert rep_phys["evidence_classification"]["evidence_status"] == "PHYSICAL_ONLY_INCOMPLETE"
    assert rep_phys["evidence_classification"]["dod11_complete"] is False

    rep_syn = bench.run_benchmark(
        dibix_plan=f_d, bsr_plan=f_b, dibix_stl=s_d, bsr_stl=s_b, timings=t_csv, is_synthetic=True
    )
    assert rep_syn["disclaimer"] == bench.SYNTHETIC_DISCLAIMER_STAMP
    assert rep_syn["evidence_classification"]["evidence_status"] == "SYNTHETIC_HARNESS_RUN"
    assert rep_syn["evidence_classification"]["dod11_complete"] is False

    p_no_ios = _nav_plan_json("a" * 64, notes_source="dibix_export", ios_sha=None)
    p_no_ios_b = _nav_plan_json("a" * 64, notes_source="bsr_export", ios_sha=None)
    rep_unv = bench.run_benchmark(dibix_plan=p_no_ios, bsr_plan=p_no_ios_b)
    assert rep_unv["dataset_pairing"]["pairing_status"] == "UNAVAILABLE"
    assert rep_unv["disclaimer"] == bench.UNPAIRED_DISCLAIMER_STAMP
    rep_att = bench.run_benchmark(
        dibix_plan=p_no_ios, bsr_plan=p_no_ios_b, pairing_attestation="operator_attested"
    )
    assert rep_att["dataset_pairing"]["pairing_status"] == "OPERATOR_ATTESTED"
    assert rep_att["evidence_classification"]["dod11_complete"] is False


def test_p1_2_malformed_timing_csv_rejected(tmp_path: Path) -> None:
    malformed_samples = [
        'step,dibix_seconds,bsr_seconds\ncad,5,"1\n2"\n',
        'step,dibix_seconds,bsr_seconds\ncad,5,"1\r2"\n',
        'step,dibix_seconds,bsr_seconds\ncad,5,"1"2\n',
        'step,dibix_seconds,bsr_seconds\ncad,5,"12\n',
        "step,dibix_seconds,bsr_seconds\ncad,5\n",
    ]
    for idx, payload in enumerate(malformed_samples):
        csv_p = tmp_path / f"bad_{idx}.csv"
        csv_p.write_bytes(payload.encode("utf-8"))
        with pytest.raises(bench.BenchmarkError):
            bench.compare_timings(csv_p)

    # Valid Windows CRLF CSV continues to parse cleanly.
    good_crlf = tmp_path / "good_crlf.csv"
    good_crlf.write_bytes(b"step,dibix_seconds,bsr_seconds\r\ncad,5,10\r\n")
    res = bench.compare_timings(good_crlf)
    assert res["steps"][0]["bsr_seconds"] == pytest.approx(10.0, abs=1e-12)
    assert res["steps"][0]["speedup_ratio"] == pytest.approx(2.0, abs=1e-12)


def test_p1_3_exact_bvh_beats_sparse_kdtree_on_codex_meshes_and_exhaustive_check() -> None:
    # Codex Case 1: 0.12 mm cube centered at origin + closed 24-sided prism at z=0.02..0.10 mm.
    cube_2 = _make_cube_with_split_lid(side_mm=0.12, split_lid_at_center=False)
    cube_4 = _make_cube_with_split_lid(side_mm=0.12, split_lid_at_center=True)
    prism_24 = _make_closed_prism(radius_mm=0.08, z_bot=0.02, z_top=0.10, n_sides=24)
    mesh_a = _combine_meshes(cube_2, prism_24)
    mesh_b = _combine_meshes(cube_4, prism_24)

    res1 = bench.compare_guide_meshes(mesh_a, mesh_b, sample_spacing_mm=0.20)
    assert res1["symmetric_surface_distance_mm"]["hausdorff_max_mm"] == pytest.approx(0.0, abs=1e-12)

    # Codex Case 2: regular 64-sided prism with one cap fan center shifted 0.04 mm in-plane.
    p64_a = _make_closed_prism(radius_mm=8.0, z_bot=0.0, z_top=2.0, n_sides=64, top_center_xy=(0.0, 0.0))
    p64_b = _make_closed_prism(radius_mm=8.0, z_bot=0.0, z_top=2.0, n_sides=64, top_center_xy=(0.04, 0.0))
    res2 = bench.compare_guide_meshes(p64_a, p64_b, sample_spacing_mm=0.20)
    assert res2["symmetric_surface_distance_mm"]["hausdorff_max_mm"] == pytest.approx(0.0, abs=1e-12)

    # Exhaustive brute-force verification against BVH on random query points & retriangulated meshes.
    rng = np.random.default_rng(1337)
    v_t, f_t = mesh_a
    pts = rng.uniform(low=[-0.15, -0.15, -0.20], high=[0.15, 0.15, 0.20], size=(120, 3))
    q_pts, _w, t_pts, t_fids, _eff = bench._sample_surface_deterministic(
        v_t, f_t, target_spacing_mm=0.20, max_subtriangles=120_000, sampling_mode="dense_surface"
    )
    assert len(q_pts) > 0
    trees = bench._build_scale_bucket_trees(t_pts, t_fids, v_t, f_t, sampling_mode="dense_surface")
    d_bvh = bench._query_nearest_surface_dist(
        pts, trees, t_fids, v_t, f_t, sampling_mode="dense_surface"
    )
    d_brute = np.full(len(pts), np.inf, dtype=np.float64)
    for fi in range(len(f_t)):
        tri = f_t[fi]
        a_r = np.broadcast_to(v_t[tri[0]], pts.shape)
        b_r = np.broadcast_to(v_t[tri[1]], pts.shape)
        c_r = np.broadcast_to(v_t[tri[2]], pts.shape)
        d_brute = np.minimum(d_brute, bench._point_to_triangle_dist(pts, a_r, b_r, c_r))
    np.testing.assert_allclose(d_bvh, d_brute, atol=1e-12, rtol=1e-12)


def test_p1_4_zero_raw_echo_on_invalid_fdi_and_cli_argparse(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fdi_canary = 91234567891
    path_canary = "secret_canary_path_token_99"
    bad_plan_int = tmp_path / "bad_fdi_int.json"
    bad_plan_int.write_text(
        json.dumps({"implants": [{"fdi": fdi_canary, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10]}]}),
        encoding="utf-8",
    )
    ok_plan = tmp_path / "ok_plan.json"
    ok_plan.write_text(
        json.dumps({"implants": [{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10]}]}),
        encoding="utf-8",
    )
    assert bench.main(["--dibix-plan", str(bad_plan_int), "--bsr-plan", str(ok_plan)]) == 2
    cap1 = capsys.readouterr()
    assert str(fdi_canary) not in cap1.out and str(fdi_canary) not in cap1.err

    bad_plan_str = tmp_path / "bad_fdi_str.json"
    bad_plan_str.write_text(
        json.dumps({"implants": [{"fdi": str(fdi_canary), "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10]}]}),
        encoding="utf-8",
    )
    assert bench.main(["--dibix-plan", str(bad_plan_str), "--bsr-plan", str(ok_plan)]) == 2
    cap2 = capsys.readouterr()
    assert str(fdi_canary) not in cap2.out and str(fdi_canary) not in cap2.err

    secret_val = "/" + "/".join(("Users", path_canary, "file.stl"))
    for bad_argv in (
        ["--sample-spacing-mm", secret_val],
        [f"--out-jsn={secret_val}"],
        ["--out-j", secret_val],
        ["--out-json"],
    ):
        assert bench.main(bad_argv) == 2
        cap = capsys.readouterr()
        assert path_canary not in cap.out and path_canary not in cap.err


def test_p1_5_output_preflight_refuses_to_clobber_any_input(tmp_path: Path) -> None:
    export_dir = tmp_path / "exp_in"
    export_dir.mkdir()
    v, f = _make_closed_box(size_xyz=(10.0, 10.0, 10.0))
    d_stl = export_dir / "guide.stl"
    b_stl = tmp_path / "bsr_guide.stl"
    mesh_io.write_stl_binary(d_stl, v, f)
    mesh_io.write_stl_binary(b_stl, v, f)
    plan_obj = {
        "image": {"volume_sha256": "a" * 64, "ios_sha256": "b" * 64},
        "implants": [{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10]}],
    }
    d_plan = export_dir / "nav_plan_RESEARCH_ONLY.json"
    b_plan = tmp_path / "bsr_plan.json"
    d_plan.write_text(json.dumps(plan_obj), encoding="utf-8")
    b_plan.write_text(json.dumps(plan_obj), encoding="utf-8")
    t_csv = tmp_path / "timings.csv"
    t_csv.write_text("step,dibix_seconds,bsr_seconds\ncad,5,10\n", encoding="utf-8")
    p_csv = tmp_path / "phys.csv"
    p_csv.write_text(
        "sample_id,passive_seating,rocking,sleeve_press_fit,bore_id_error_mm\nS1,PASS,PASS,PASS,0.02\n",
        encoding="utf-8",
    )

    base_argv = [
        "--dibix-stl", str(export_dir),
        "--bsr-stl", str(b_stl),
        "--dibix-plan", str(export_dir),
        "--bsr-plan", str(b_plan),
        "--timings", str(t_csv),
        "--physical-log", str(p_csv),
    ]
    protected = (d_stl, b_stl, d_plan, b_plan, t_csv, p_csv)
    originals = {p: p.read_bytes() for p in protected}
    for flag in ("--out-json", "--out-md"):
        for target in protected:
            assert bench.main([*base_argv, flag, str(target)]) == 2
            assert target.read_bytes() == originals[target]

    # Writing a fresh report file inside export_dir is still allowed.
    fresh_json = export_dir / "fresh_report.json"
    fresh_md = export_dir / "fresh_report.md"
    assert bench.main([*base_argv, "--out-json", str(fresh_json), "--out-md", str(fresh_md)]) == 0
    assert fresh_json.is_file() and fresh_md.is_file()


def test_p1_6_physical_fit_invalid_and_dual_bore_measurements() -> None:
    base = {
        "sample_id": "GUIDE-BORE-01",
        "passive_seating": "PASS",
        "rocking": "PASS",
        "inspection_window": "PASS",
        "sleeve_press_fit": "PASS",
        "bore_ovality_mm": 0.01,
    }
    # Direct error 0.1000 passes limit alone, but measured 5.1009 - nominal 5.0000 = 0.1009 exceeds limit.
    over_row = dict(base)
    over_row.update({"bore_id_error_mm": 0.1000, "nominal_bore_id_mm": 5.0000, "measured_bore_id_mm": 5.1009})
    res_over = bench.evaluate_physical_fit_log([over_row])
    assert res_over["overall_status"] == "FAIL"
    assert "BORE_ID_ERROR_EXCEEDED" in res_over["samples"][0]["failure_reasons"]
    assert res_over["samples"][0]["bore_id_error_mm"] == pytest.approx(0.1009, abs=1e-12)

    # Negative / incomplete supplemental diameters must fail closed even when direct error is supplied.
    for bad_patch in (
        {"bore_id_error_mm": 0.10, "measured_bore_id_mm": -1.0},
        {"bore_id_error_mm": 0.10, "nominal_bore_id_mm": 0.0},
        {"bore_id_error_mm": 0.10, "measured_bore_id_mm": 5.05},
        {"bore_id_error_mm": 0.10, "nominal_bore_id_mm": 5.00},
    ):
        row = dict(base)
        row.update(bad_patch)
        res = bench.evaluate_physical_fit_log([row])
        assert res["overall_status"] == "FAIL"
        assert "MISSING_REQUIRED_MEASUREMENT" in res["samples"][0]["failure_reasons"]


def test_p2_1_atomic_output_pair_rollback_on_second_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os as _os

    t_csv = tmp_path / "t.csv"
    t_csv.write_text("step,dibix_seconds,bsr_seconds\ncad,10,12\n", encoding="utf-8")
    out_json = tmp_path / "out.json"
    out_md = tmp_path / "out.md"

    real_replace = _os.replace
    state = {"count": 0}

    def _fail_second_replace(src: str, dst: str) -> None:
        state["count"] += 1
        if state["count"] == 2:
            raise OSError("simulated_replace_failure")
        real_replace(src, dst)

    monkeypatch.setattr(_os, "replace", _fail_second_replace)

    # Case 1: neither output existed beforehand -> JSON must be removed on MD failure.
    assert bench.main(["--timings", str(t_csv), "--out-json", str(out_json), "--out-md", str(out_md)]) == 2
    assert not out_json.exists() and not out_md.exists()
    assert list(tmp_path.glob(".bench_*.tmp")) == []

    # Case 2: prior JSON existed -> original bytes must be restored on MD failure.
    out_json.write_text('{"previous": true}\n', encoding="utf-8")
    state["count"] = 0
    assert bench.main(["--timings", str(t_csv), "--out-json", str(out_json), "--out-md", str(out_md)]) == 2
    assert out_json.read_text(encoding="utf-8") == '{"previous": true}\n'
    assert not out_md.exists()
    assert list(tmp_path.glob(".bench_*.tmp")) == []


def test_p2_2_input_symlink_rejection_and_single_snapshot_hashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os as _os

    real_csv = tmp_path / "real_timings.csv"
    real_csv.write_text("step,dibix_seconds,bsr_seconds\ncad,5,10\n", encoding="utf-8")
    link_csv = tmp_path / "link_timings.csv"
    link_csv.symlink_to(real_csv)
    with pytest.raises(bench.BenchmarkError):
        bench.load_timings(link_csv)

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    nested_csv = real_dir / "t.csv"
    nested_csv.write_text("step,dibix_seconds,bsr_seconds\ncad,5,10\n", encoding="utf-8")
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(bench.BenchmarkError):
        bench.load_timings(link_dir / "t.csv")

    # Single-snapshot invariant: os.open called once per input file (no double hashing / TOCTOU).
    real_open = _os.open
    open_calls: List[str] = []

    def _counting_open(path: str, flags: int, *args: object, **kwargs: object) -> int:
        if path == str(real_csv):
            open_calls.append(path)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(_os, "open", _counting_open)
    rep = bench.run_benchmark(timings=real_csv)
    assert len(open_calls) == 1
    assert rep["timing_comparison"]["steps"][0]["speedup_ratio"] == pytest.approx(2.0, abs=1e-12)


def test_p2_3_to_p3_1_audit_regressions() -> None:
    # P2-3: contradictory top-level fdi/site_fdi on 'implant' wrapper & simultaneous containers rejected.
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan(
            {"fdi": 36, "site_fdi": 46, "implant": {"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10]}}
        )
    with pytest.raises(bench.BenchmarkError):
        bench.load_implant_plan(
            {
                "implants": [{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10]}],
                "implant": {"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10]},
            }
        )

    # P2-4: nominal catalog length preserved separately from derived endpoint span.
    cmp_cat_diff = bench.compare_implant_poses(
        [{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10.0], "length_mm": 10.004}],
        [{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10.0], "length_mm": 10.000}],
    )
    s_cd = cmp_cat_diff["sites"][0]
    assert s_cd["length_match"] is False
    assert s_cd["length_delta_mm"] == pytest.approx(0.004, abs=1e-12)
    assert s_cd["geometric_length_delta_mm"] == pytest.approx(0.0, abs=1e-12)
    assert s_cd["length_match_basis"] == "catalog_nominal"

    cmp_span_diff = bench.compare_implant_poses(
        [{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10.004], "length_mm": 10.000}],
        [{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10.000], "length_mm": 10.000}],
    )
    s_sd = cmp_span_diff["sites"][0]
    assert s_sd["length_match"] is True
    assert s_sd["length_delta_mm"] == pytest.approx(0.0, abs=1e-12)
    assert s_sd["geometric_length_delta_mm"] == pytest.approx(0.004, abs=1e-12)

    # P2-5: reversed unit axis on pre-loaded sites_by_fdi must fail closed.
    loaded_d = bench.load_implant_plan([{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10.0]}])
    loaded_b = bench.load_implant_plan([{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10.0]}])
    loaded_d["sites_by_fdi"][46]["axis_lps"] = -loaded_d["sites_by_fdi"][46]["axis_lps"]
    with pytest.raises(bench.BenchmarkError):
        bench.compare_implant_poses(loaded_d, loaded_b)

    # P2-6: extra timing columns & nested plan metadata containing DICOM/F06 rejected with zero echo.
    with pytest.raises(bench.BenchmarkError) as exc_t:
        bench.compare_timings([{"step": "cad", "dibix_seconds": 5, "bsr_seconds": 5, "extra_col": "(0010,0010)"}])
    assert "0010" not in str(exc_t.value)
    with pytest.raises(bench.BenchmarkError) as exc_p:
        bench.load_implant_plan(
            {
                "meta": {"bone": "1250 HU"},
                "implants": [{"fdi": 46, "platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10.0]}],
            }
        )
    assert "1250" not in str(exc_p.value)

    # P2-7: pipe/backtick step names rejected at intake; _md_code_cell escapes safely.
    for bad_step in ("cad|1|2", "cad`tick"):
        with pytest.raises(bench.BenchmarkError) as exc_s:
            bench.compare_timings([{"step": bad_step, "dibix_seconds": 5, "bsr_seconds": 6}])
        assert bad_step not in str(exc_s.value)
    assert "\\|" in bench._md_code_cell("a|b")
    assert bench._md_code_cell("a`b").startswith("``")

    # P2-8: slab vs slab with centered 0.030 mm square through-hole discloses sampled lower bound & exact upper bound.
    slab_intact = _make_closed_box(size_xyz=(0.12, 0.12, 0.012), offset_xyz=(-0.06, -0.06, 0.0))
    # Build slab with 0.030 mm square through-hole centered at (0, 0) using 4 outer strips.
    v_parts = [
        _make_closed_box(size_xyz=(0.12, 0.045, 0.012), offset_xyz=(-0.06, -0.06, 0.0)),
        _make_closed_box(size_xyz=(0.12, 0.045, 0.012), offset_xyz=(-0.06, 0.015, 0.0)),
        _make_closed_box(size_xyz=(0.045, 0.030, 0.012), offset_xyz=(-0.06, -0.015, 0.0)),
        _make_closed_box(size_xyz=(0.045, 0.030, 0.012), offset_xyz=(0.015, -0.015, 0.0)),
    ]
    slab_hole = _combine_meshes(_combine_meshes(v_parts[0], v_parts[1]), _combine_meshes(v_parts[2], v_parts[3]))
    res_slab = bench.compare_guide_meshes(slab_intact, slab_hole, sample_spacing_mm=0.20)
    sym_s = res_slab["symmetric_surface_distance_mm"]
    assert sym_s["hausdorff_is_sampled_lower_bound"] is True
    assert sym_s["hausdorff_max_mm"] <= 0.015 + 1e-12
    assert sym_s["hausdorff_exact_upper_bound_mm"] >= 0.015
    md_slab = bench.render_markdown_report(
        bench.run_benchmark(dibix_stl=slab_intact, bsr_stl=slab_hole, sample_spacing_mm=0.20)
    )
    assert "Hausdorff Max (sampled, ESTIMATED)" in md_slab

    # P3-1: 60 x 0.2 mm right triangle reports subdivision cap and true max subedge length.
    v_rt = np.array([[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [0.0, 0.2, 0.0]], dtype=np.float64)
    f_rt = np.array([[0, 1, 2]], dtype=np.int64)
    res_rt = bench.compare_guide_meshes((v_rt, f_rt), (v_rt, f_rt), sample_spacing_mm=0.20)
    disc_rt = res_rt["sampling_disclosure"]
    assert disc_rt["subdivision_cap"] == 256
    assert disc_rt["dibix_subdivision_capped"] is True
    assert disc_rt["dibix_actual_max_subedge_mm"] == pytest.approx(math.hypot(60.0, 0.2) / 256.0, abs=1e-9)
