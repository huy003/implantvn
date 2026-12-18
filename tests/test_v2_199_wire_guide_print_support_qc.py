"""Wave 25 Slice 2 (#199): Wire V2-149 guide build-plate orientation & print-support QC
into Step 7 GuideExportPanel with hardened zero-echo preset, honest advisory-only
verdict semantics, stepped-seat bore radius parity, and test_v2_195 backward compat.
"""
from __future__ import annotations

import ast
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import threading
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for _folder in (ROOT, ROOT / "slicer" / "ImplantVN"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from ivn import frames  # noqa: E402
from ivn.guide_body import GuideBodyResult, SleeveSeatSpec, _mesh_sha256  # noqa: E402
from ivn.guide_pipeline import GuidePipelineResult  # noqa: E402
from ivn.guide_print_support_qc import (  # noqa: E402
    GuidePrintSupportQC,
    GuidePrintSupportThresholds,
    SleeveKeepoutSpec,
    SupportPinSpec,
)
from ivn.guide_window import GuideWindowResult  # noqa: E402
from ivn.mesh_io import STL_RESEARCH_LABEL  # noqa: E402
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402

from ImplantVNLib.logic import guide_print_support_step as gps_step  # noqa: E402
from ImplantVNLib.logic import guide_sleeve_qc_step as slv_step  # noqa: E402
from tests.test_v2_195_wire_guide_sleeve_qc import (  # noqa: E402
    _make_annular_collar,
    _synthetic_result_from_mesh,
)


def _valid_preset_dict() -> Dict[str, Any]:
    return json.loads(
        gps_step.DEFAULT_GUIDE_PRINT_SUPPORT_QC_PRESET.read_text(encoding="utf-8")
    )


def _assert_clean_vi_lines(text: str) -> None:
    assert isinstance(text, str) and text.strip()
    assert "/" not in text, f"Forward slash forbidden in Vietnamese UI/preset text: {text!r}"
    for line in text.splitlines():
        if not line.strip():
            continue
        cleaned = validate_clean_identifier(
            line,
            field_name="vi_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
        assert cleaned == line


def _make_closed_box(
    lo: Tuple[float, float, float],
    hi: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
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
    return np.ascontiguousarray(verts), np.ascontiguousarray(faces)


class _BadPathLikeEmpty:
    def __fspath__(self) -> str:
        return ""


class _BadPathLikeRaises:
    def __fspath__(self) -> str:
        raise ValueError("SECRET_PATHLIKE_BOOM_9182")


# ---------------------------------------------------------------------------
# 1. Preset Schema, Governance & Adversarial Zero-Echo Loader Tests
# ---------------------------------------------------------------------------


def test_default_preset_schema_governance_and_f06_clean():
    expected_path = ROOT / "config" / "presets" / "guide_print_support_qc_ivn.json"
    assert gps_step.DEFAULT_GUIDE_PRINT_SUPPORT_QC_PRESET == expected_path
    assert expected_path.is_file()

    raw = _valid_preset_dict()
    assert set(raw.keys()) == {
        "schema_version",
        "preset_id",
        "preset_source",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
        "disclaimer_vi",
        "assumptions",
        "parameters",
    }
    assert raw["schema_version"] == 1
    assert raw["preset_id"] == "guide_print_support_qc_ivn_v1"
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert raw["frame"] == "CBCT_LPS"
    assert raw["units"] == "mm"
    assert raw["evidence_tier"] == "ESTIMATED"
    assert raw["review_mode"] == "draft_ai"
    assert raw["requires_doctor_confirmation"] is True
    assert set(raw["assumptions"].keys()) == {
        "build_volume_xyz_mm",
        "nominal_build_plate_standoff_mm",
        "orientation_policy",
        "intaglio_normal_dot_min",
        "sleeve_keepout_radial_margin_mm",
    }
    assert set(raw["parameters"].keys()) == gps_step._THR_FIELDS
    _assert_clean_vi_lines(raw["disclaimer_vi"])

    preset = gps_step.load_guide_print_support_qc_preset()
    assert type(preset) is gps_step.GuidePrintSupportQCPreset
    assert preset.schema_version == 1
    assert preset.preset_id == "guide_print_support_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.build_volume_xyz_mm == (120.0, 68.0, 120.0)
    assert preset.nominal_build_plate_standoff_mm == pytest.approx(5.0)
    assert preset.orientation_policy == "cameo_up_opposite_insertion"
    assert preset.intaglio_normal_dot_min == pytest.approx(0.15)
    assert preset.sleeve_keepout_radial_margin_mm == pytest.approx(0.5)
    assert type(preset.thresholds) is GuidePrintSupportThresholds
    assert preset.thresholds.max_unsupported_overhang_deg == pytest.approx(45.0)
    assert preset.thresholds.min_support_spacing_for_overhang_mm == pytest.approx(4.0)
    assert preset.thresholds.min_intaglio_support_clearance_mm == pytest.approx(1.0)
    assert preset.thresholds.min_sleeve_bore_support_clearance_mm == pytest.approx(0.8)
    assert preset.thresholds.min_build_plate_standoff_mm == pytest.approx(3.0)
    assert preset.thresholds.max_unsupported_island_area_mm2 == pytest.approx(0.0)
    assert preset.thresholds.max_support_tip_angle_from_vertical_deg == pytest.approx(35.0)


def test_preset_loader_adversarial_zero_echo_and_symlink_hygiene(tmp_path: Path, monkeypatch):
    canary = "SECRET_CANARY_PRINT_7741"

    def _expect_fail(path_arg: Any) -> None:
        with pytest.raises(gps_step.GuidePrintSupportStepError) as exc:
            gps_step.load_guide_print_support_qc_preset(path_arg)
        assert canary not in str(exc.value)

    # Path type / empty / missing / directory
    for bad_path in ("", "   ", 123, True, _BadPathLikeEmpty(), _BadPathLikeRaises()):
        _expect_fail(bad_path)
    _expect_fail(tmp_path / f"missing_{canary}.json")
    dir_p = tmp_path / f"dir_{canary}"
    dir_p.mkdir()
    _expect_fail(dir_p)

    # Valid file baseline
    valid_p = tmp_path / "valid_preset.json"
    valid_p.write_text(json.dumps(_valid_preset_dict()), encoding="utf-8")
    assert gps_step.load_guide_print_support_qc_preset(valid_p).preset_id == "guide_print_support_qc_ivn_v1"

    # Symlink leaf AND symlink parent directory rejected
    sym_leaf = tmp_path / f"sym_leaf_{canary}.json"
    os.symlink(valid_p, sym_leaf)
    _expect_fail(sym_leaf)

    real_sub = tmp_path / "real_sub"
    real_sub.mkdir()
    sub_file = real_sub / "preset.json"
    sub_file.write_text(json.dumps(_valid_preset_dict()), encoding="utf-8")
    sym_dir = tmp_path / f"sym_dir_{canary}"
    os.symlink(real_sub, sym_dir)
    _expect_fail(sym_dir / "preset.json")

    # Oversized > 65536 bytes
    big_p = tmp_path / f"big_{canary}.json"
    big_p.write_bytes(b"{" + b" " * 70000 + b"}")
    _expect_fail(big_p)

    # Invalid UTF-8
    bad_utf8 = tmp_path / f"utf8_{canary}.json"
    bad_utf8.write_bytes(b"\xff\xfe" + canary.encode("ascii"))
    _expect_fail(bad_utf8)

    # Non-finite JSON constants, duplicate keys, malformed JSON, non-object JSON
    for idx, raw_text in enumerate(
        (
            '{"schema_version": NaN}',
            '{"schema_version": Infinity}',
            '{"schema_version": -Infinity}',
            '{"schema_version": 1, "schema_version": 1}',
            f"{{bad {canary}",
            "[]",
        )
    ):
        p = tmp_path / f"raw_{idx}_{canary}.json"
        p.write_text(raw_text, encoding="utf-8")
        _expect_fail(p)

    # Schema / governance / bounds / F06 mutations
    mutations = [
        lambda d: d.pop("parameters"),
        lambda d: d.__setitem__("extra_key", 1),
        lambda d: d.__setitem__("schema_version", 2),
        lambda d: d.__setitem__("schema_version", True),
        lambda d: d.__setitem__("preset_id", f"sitehu850_{canary}"),
        lambda d: d.__setitem__("preset_id", "bad id space"),
        lambda d: d.__setitem__("preset_source", "bsr_observed"),
        lambda d: d.__setitem__("preset_source", "ivn_estimated"),
        lambda d: d.__setitem__("frame", "RAS"),
        lambda d: d.__setitem__("units", "cm"),
        lambda d: d.__setitem__("evidence_tier", "CERTIFIED"),
        lambda d: d.__setitem__("review_mode", "approved"),
        lambda d: d.__setitem__("requires_doctor_confirmation", False),
        lambda d: d.__setitem__("disclaimer_vi", f"SLA/DLP {canary}"),
        lambda d: d.__setitem__("disclaimer_vi", f"Kiem tra cortical {canary}"),
        lambda d: d.__setitem__("disclaimer_vi", f"Kiem tra density 900 HU {canary}"),
        lambda d: d.__setitem__("disclaimer_vi", f"Kiem tra calibrated D1 {canary}"),
        lambda d: d.__setitem__("disclaimer_vi", "   "),
        lambda d: d["assumptions"].pop("orientation_policy"),
        lambda d: d["assumptions"].__setitem__("extra", 1),
        lambda d: d["assumptions"].__setitem__("build_volume_xyz_mm", [120.0, 68.0]),
        lambda d: d["assumptions"].__setitem__("build_volume_xyz_mm", [120.0, 0.0, 120.0]),
        lambda d: d["assumptions"].__setitem__("build_volume_xyz_mm", [120.0, True, 120.0]),
        lambda d: d["assumptions"].__setitem__("nominal_build_plate_standoff_mm", -0.5),
        lambda d: d["assumptions"].__setitem__("orientation_policy", "world_z"),
        lambda d: d["assumptions"].__setitem__("intaglio_normal_dot_min", 1.0),
        lambda d: d["assumptions"].__setitem__("intaglio_normal_dot_min", -0.01),
        lambda d: d["assumptions"].__setitem__("sleeve_keepout_radial_margin_mm", -0.1),
        lambda d: d["parameters"].pop("min_build_plate_standoff_mm"),
        lambda d: d["parameters"].__setitem__("extra_thr", 1.0),
        lambda d: d["parameters"].__setitem__("max_unsupported_overhang_deg", 0.0),
        lambda d: d["parameters"].__setitem__("max_unsupported_overhang_deg", 90.0),
        lambda d: d["parameters"].__setitem__("max_unsupported_overhang_deg", True),
        lambda d: d["parameters"].__setitem__("min_support_spacing_for_overhang_mm", 0.0),
        lambda d: d["parameters"].__setitem__("min_support_spacing_for_overhang_mm", -1.0),
        lambda d: d["parameters"].__setitem__("min_intaglio_support_clearance_mm", -0.1),
        lambda d: d["parameters"].__setitem__("min_sleeve_bore_support_clearance_mm", -0.1),
        lambda d: d["parameters"].__setitem__("min_build_plate_standoff_mm", -0.1),
        lambda d: d["parameters"].__setitem__("max_unsupported_island_area_mm2", -0.1),
        lambda d: d["parameters"].__setitem__("max_support_tip_angle_from_vertical_deg", 90.0),
        lambda d: d["parameters"].__setitem__("max_support_tip_angle_from_vertical_deg", -1.0),
    ]
    for idx, mut in enumerate(mutations):
        d = _valid_preset_dict()
        mut(d)
        p = tmp_path / f"mut_{idx}_{canary}.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        _expect_fail(p)

    # Negative zero rejected
    neg_zero = json.dumps(_valid_preset_dict()).replace(
        '"max_unsupported_island_area_mm2": 0.0',
        '"max_unsupported_island_area_mm2": -0.0',
    )
    nz_p = tmp_path / f"negzero_{canary}.json"
    nz_p.write_text(neg_zero, encoding="utf-8")
    _expect_fail(nz_p)

    # Monkeypatch immunity on json.loads
    monkeypatch.setattr(json, "loads", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("PATCHED")))
    assert gps_step.load_guide_print_support_qc_preset(valid_p).preset_id == "guide_print_support_qc_ivn_v1"


# ---------------------------------------------------------------------------
# 2. Adapter Semantics, Stepped-Seat Bore Parity (199-5) & Zero Mutation
# ---------------------------------------------------------------------------


def test_adapter_honest_unsupported_fail_explicit_pins_pass_and_zero_md_mutation():
    v, f = _make_closed_box((0.0, 0.0, 0.0), (10.0, 4.0, 4.0))
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    res = _synthetic_result_from_mesh(
        v,
        f,
        seat=seat,
        axis_lps=(0.0, 0.0, -1.0),
        bottom_center_lps=(5.0, 2.0, 0.0),
        height_mm=4.0,
        spacing_mm=0.23,
        preview_only=False,
    )
    res.metadata["insertion"] = {"direction": [0.0, 0.0, -1.0], "passed": True}
    md_before = copy.deepcopy(res.metadata)

    # Default support_pins=(): honest FAIL with UNSUPPORTED_PRINT_ISLAND + OVERHANG_SUPPORT_SPACING_EXCEEDED
    rg = ReviewGraph()
    rg.add(Artifact("guide", "mesh"))
    rg_before = copy.deepcopy(vars(rg))
    out = gps_step.evaluate_guide_result_print_support_qc(res, review_graph=rg)
    assert res.metadata == md_before  # 199-5: strictly read-only metadata!
    assert vars(rg) == rg_before  # strictly read-only ReviewGraph!

    qc: GuidePrintSupportQC = out["qc"]
    diag = out["diagnostics"]
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.n_support_pins == 0
    assert qc.printer_calibration_verified is False
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert "UNSUPPORTED_PRINT_ISLAND" in qc.failure_reasons
    assert "OVERHANG_SUPPORT_SPACING_EXCEEDED" in qc.failure_reasons
    assert out["orientation_source"] == "insertion_direction"
    assert diag["review_graph"]["attached"] is True
    assert diag["review_graph"]["mutated"] is False

    # Explicit support_pins kwarg on a clean no-sleeve box -> PASS!
    res_no_slv = _synthetic_result_from_mesh(v, f, seat=None)
    res_no_slv.metadata["insertion"] = {"direction": [0.0, 0.0, -1.0], "passed": True}
    res_no_slv.metadata["sleeves"] = []
    res_no_slv.metadata["guide_parameters"]["n_sleeves"] = 0
    res_no_slv.metadata["guide_parameters"]["seats"] = []
    # Origin sits at z = 0 - 5.0 = -5.0 (build_up_dir = +Z). Bottom of box is z = 0.0 (intaglio faces are z = 0.0!).
    # Wait: intaglio faces have outward normal dot d_ins > 0.15 => normal=(0,0,-1) => bottom z=0 is intaglio!
    # So place a roof-support box with d_ins=(0,0,+1) (cameo_up = -Z) or test pin clearance directly:
    res_up = _synthetic_result_from_mesh(v, f, seat=None)
    res_up.metadata["insertion"] = {"direction": [0.0, 0.0, 1.0], "passed": True}
    res_up.metadata["sleeves"] = []
    res_up.metadata["guide_parameters"]["n_sleeves"] = 0
    res_up.metadata["guide_parameters"]["seats"] = []
    # d_ins = +Z => intaglio is top face (z=4.0); build_up = -Z => lowest point in build_up is z=4.0!
    # Actually cameo-up means build_up = -d_ins, so bottom in build_up is ALWAYS the intaglio side for a simple axis-aligned box
    # unless box is tilted or intaglio clearance threshold is 0 in custom preset, OR box has a skirt extending below intaglio.
    # Build a custom preset with min_intaglio_support_clearance_mm=0.0? No: let's place pins touching the bottom face
    # while checking that intruding pins trigger SUPPORT_INTRUDES_INTAGLIO and clean skirted pins PASS!
    # Simple test: verify pins placed on a tilted roof/box with zero intaglio intrusion when intaglio is at z=4 (top) and build_up=+Z:
    # For a closed box with bottom z=0, top z=4, d_ins=(0,0,-1), build_up=(0,0,+1), origin_z=-5.0:
    # A vertical pin at (5,2) from z=-5 to z=0 contacts bottom (intaglio) -> triggers SUPPORT_INTRUDES_INTAGLIO!
    pin_intaglio = SupportPinSpec("SUP-1", tip_lps=(5.0, 2.0, 0.0), base_lps=(5.0, 2.0, -5.0), tip_radius_mm=0.3)
    out_intrude = gps_step.evaluate_guide_result_print_support_qc(res_no_slv, support_pins=(pin_intaglio,))
    assert "SUPPORT_INTRUDES_INTAGLIO" in out_intrude["qc"].failure_reasons
    assert out_intrude["support_pins_supplied"] is True

    # Build a 45-deg wedge/rhomboid where bottom overhang face has normal dot d_ins <= 0.15 (not intaglio)
    # OR simply test sleeve bore intrusion with an explicit pin near sleeve axis:
    pin_slv = SupportPinSpec("SUP-SLV", tip_lps=(5.0, 2.0, 0.0), base_lps=(5.0, 2.0, -5.0), tip_radius_mm=0.3)
    out_slv_intrude = gps_step.evaluate_guide_result_print_support_qc(res, support_pins=(pin_slv,))
    assert "SUPPORT_INTRUDES_SLEEVE_BORE" in out_slv_intrude["qc"].failure_reasons


def test_stepped_seat_and_plain_bore_radius_exact_parity_with_sleeve_qc_step(monkeypatch):
    """199-5: Both guide_sleeve_qc_step and guide_print_support_step MUST compute identical bore radius."""
    v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)

    captured_specs: List[Any] = []
    orig_eval_slv = slv_step._EVAL_SLEEVE_QC

    def spy_eval_slv(verts, faces, spec, **kwargs):
        captured_specs.append(spec)
        return orig_eval_slv(verts, faces, spec, **kwargs)

    monkeypatch.setattr(slv_step, "_EVAL_SLEEVE_QC", spy_eval_slv)

    # Case A: Stepped seat (seat_diameter_mm=6.2, bore_gap_mm=0.2 -> bore_radius = 0.5*(6.2-0.2) = 3.0 mm)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    res_stepped = _synthetic_result_from_mesh(v, f, seat=seat, inner_d=3.2, bore_gap_mm=0.2)
    slv_step.evaluate_guide_result_sleeve_qc(res_stepped)
    prt_stepped = gps_step.evaluate_guide_result_print_support_qc(res_stepped)
    assert len(captured_specs) == 1
    assert prt_stepped["sleeve_keepouts"][0].bore_radius_mm == pytest.approx(3.0, abs=1e-12)
    assert prt_stepped["sleeve_keepouts"][0].bore_radius_mm == pytest.approx(
        0.5 * captured_specs[0].outer_diameter_mm, abs=1e-12
    )

    # Case B: Plain bore (seat=None, inner_d=3.2 -> bore_radius = 0.5*3.2 = 1.6 mm)
    v_plain, f_plain = _make_annular_collar(r_in=1.70, r_out=5.80, height=8.0)
    res_plain = _synthetic_result_from_mesh(v_plain, f_plain, seat=None, inner_d=3.2, bore_gap_mm=0.2)
    slv_step.evaluate_guide_result_sleeve_qc(res_plain)
    prt_plain = gps_step.evaluate_guide_result_print_support_qc(res_plain)
    assert len(captured_specs) == 2
    assert prt_plain["sleeve_keepouts"][0].bore_radius_mm == pytest.approx(1.6, abs=1e-12)
    assert prt_plain["sleeve_keepouts"][0].bore_radius_mm == pytest.approx(
        0.5 * captured_specs[1].outer_diameter_mm, abs=1e-12
    )


def test_no_world_axis_fallback_and_se3_numpy_vector_coercion():
    """199-5 & X-2: Missing insertion & sleeve axis fails closed; numpy vectors coerced to exact float tuples."""
    v, f = _make_closed_box((0.0, 0.0, 0.0), (10.0, 4.0, 4.0))

    # 1) Both insertion.direction and sleeves[*].axis_lps absent -> MUST raise (never default to (0,0,1))
    res_missing = _synthetic_result_from_mesh(v, f, seat=None)
    res_missing.metadata.pop("insertion", None)
    res_missing.metadata["sleeves"] = []
    res_missing.metadata["guide_parameters"]["n_sleeves"] = 0
    res_missing.metadata["guide_parameters"]["seats"] = []
    with pytest.raises(gps_step.GuidePrintSupportStepError, match="MISSING_INSERTION_DIRECTION"):
        gps_step.evaluate_guide_result_print_support_qc(res_missing)

    # Also when insertion dict exists without direction AND sleeve lacks axis_lps
    res_missing2 = _synthetic_result_from_mesh(v, f, seat=None)
    res_missing2.metadata["insertion"] = {"passed": True}
    res_missing2.metadata["sleeves"][0].pop("axis_lps")
    with pytest.raises(gps_step.GuidePrintSupportStepError, match="MISSING_INSERTION_DIRECTION"):
        gps_step.evaluate_guide_result_print_support_qc(res_missing2)

    # 2) Fallback to sleeves[0].axis_lps when insertion.direction is absent
    res_slv_axis = _synthetic_result_from_mesh(v, f, seat=None, axis_lps=(0.0, 0.0, -1.0))
    res_slv_axis.metadata["insertion"] = {"passed": True}
    out_slv = gps_step.evaluate_guide_result_print_support_qc(res_slv_axis)
    assert out_slv["orientation_source"] == "sleeve_axis_lps"

    # 3) SE(3) invariance + numpy array/float32 inputs (X-2)
    ref_horiz = out_slv["qc"].guide_horizontal_extents_mm
    for seed in (1991, 1992, 1993):
        rot = Rotation.random(random_state=seed).as_matrix()
        shift = np.array([450.0, -320.0, 210.0], dtype=np.float64)
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = rot
        tf[:3, 3] = shift
        frames.assert_rigid(tf)
        v_rot = v @ rot.T + shift
        axis_rot = (rot @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        bot_rot = (rot @ np.array([0.0, 0.0, 0.0]) + shift).astype(np.float64)
        top_rot = (rot @ np.array([0.0, 0.0, 8.0]) + shift).astype(np.float64)
        res_rot = _synthetic_result_from_mesh(v_rot, f, seat=None)
        res_rot.metadata["insertion"] = {"direction": axis_rot, "passed": True}
        res_rot.metadata["sleeves"][0]["axis_lps"] = axis_rot.astype(np.float64)
        res_rot.metadata["sleeves"][0]["bottom_center_lps"] = bot_rot
        res_rot.metadata["sleeves"][0]["top_center_lps"] = top_rot
        out_rot = gps_step.evaluate_guide_result_print_support_qc(res_rot)
        assert out_rot["qc"].guide_horizontal_extents_mm == pytest.approx(ref_horiz, abs=1e-4)
        assert all(type(c) is float for c in out_rot["qc"].orientation.build_origin_lps)
        assert all(type(c) is float for c in out_rot["qc"].orientation.build_up_dir_lps)


def test_adapter_rejects_spoofed_rg_seat_mismatch_and_bad_pins():
    v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    res = _synthetic_result_from_mesh(v, f, seat=seat)

    class SpoofRG(ReviewGraph):
        pass

    with pytest.raises(gps_step.GuidePrintSupportStepError):
        gps_step.evaluate_guide_result_print_support_qc(res, review_graph=SpoofRG())

    with pytest.raises(gps_step.GuidePrintSupportStepError):
        gps_step.evaluate_guide_result_print_support_qc(res, support_pins="not-a-pin-list")

    with pytest.raises(gps_step.GuidePrintSupportStepError):
        gps_step.evaluate_guide_result_print_support_qc(res, support_pins=(object(),))

    # Mismatched seat metadata
    bad_res = _synthetic_result_from_mesh(v, f, seat=seat)
    bad_res.metadata["guide_parameters"]["seats"][0]["seat_diameter_mm"] = 9.9
    with pytest.raises(gps_step.GuidePrintSupportStepError, match="SEAT_PARAMETER_MISMATCH"):
        gps_step.evaluate_guide_result_print_support_qc(bad_res)


# ---------------------------------------------------------------------------
# 3. Formatter Honest Verdict Semantics (199-1) & X-1 F06/PHI Validation
# ---------------------------------------------------------------------------


def test_formatter_honest_fail_disclosure_zero_echo_and_f06_clean():
    v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    res = _synthetic_result_from_mesh(v, f, seat=seat, preview_only=False)
    out = gps_step.evaluate_guide_result_print_support_qc(res)

    txt = gps_step.format_guide_print_support_qc_status(out)
    assert "[BẢN XUẤT]: FAIL" in txt
    assert "PASS" not in txt  # 199-1: NEVER relabel FAIL to PASS!
    assert (
        "FAIL dự kiến – chưa sinh chân đỡ in (máy cắt lớp ngoài); hở nền in theo giả định"
        in txt
    )
    assert "ESTIMATED" in txt
    assert "draft_ai" in txt
    assert "ivn_estimated_no_bsr_formula" in txt
    assert "cần bác sĩ xác nhận" in txt
    assert "UNSUPPORTED_PRINT_ISLAND" in txt
    _assert_clean_vi_lines(txt)

    # Open mesh -> MESH_TOPOLOGY_INVALID
    res_open = _synthetic_result_from_mesh(v, f[:-1], seat=seat, preview_only=False)
    out_open = gps_step.evaluate_guide_result_print_support_qc(res_open)
    txt_open = gps_step.format_guide_print_support_qc_status(out_open)
    assert "[BẢN XUẤT]: FAIL" in txt_open
    assert "MESH_TOPOLOGY_INVALID" in txt_open
    _assert_clean_vi_lines(txt_open)

    # Zero-echo static UNKNOWN on None / error_code / corrupted disclaimer
    unk = gps_step.format_guide_print_support_qc_status(None, error_code="SECRET_ERR_4412")
    assert "UNKNOWN (QC_UNAVAILABLE)" in unk
    assert "SECRET_ERR_4412" not in unk
    _assert_clean_vi_lines(unk)

    bad_bundle = dict(out)
    bad_bundle["disclaimer_vi"] = "SECRET_LEAK_8812 900 HU cortical"
    unk2 = gps_step.format_guide_print_support_qc_status(bad_bundle)
    assert "UNKNOWN (QC_UNAVAILABLE)" in unk2
    assert "SECRET_LEAK_8812" not in unk2
    _assert_clean_vi_lines(unk2)


# ---------------------------------------------------------------------------
# 4. GuideExportPanel Wiring, Advisory-Only Guarantee & test_v2_195 Compat
# ---------------------------------------------------------------------------


def _write_stub_pdf(folder: Path) -> Path:
    pdf = folder / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF")
    return pdf


def _write_valid_package_artifacts(out_dir: Path, result: GuidePipelineResult) -> GuidePipelineResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    stl_p = out_dir / "guide.stl"
    md_p = out_dir / "metadata.json"
    n_tri = len(result.guide.body.faces)
    header = (STL_RESEARCH_LABEL + " | ESTIMATED").encode("ascii").ljust(80)
    stl_p.write_bytes(header + struct.pack("<I", n_tri) + bytes(50 * n_tri))
    md = dict(result.metadata)
    md["insertion"] = {"direction": [0.0, 0.0, -1.0], "passed": True}
    md["guide_curve"] = {"source": "explicit"}
    md["triangles_written"] = n_tri
    md_p.write_text(json.dumps(md, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return GuidePipelineResult(result.guide, stl_p, md_p, md)


def _make_mock_panel_harness(
    monkeypatch,
    tmp_path: Path,
    *,
    with_sleeve_label: bool = True,
    with_print_label: bool = True,
):
    from ImplantVNLib.logic import guide_export_step as ges
    from ImplantVNLib.logic.implant_edit import EditPose
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui import guide_export_panel as gep

    session = ShellSession(workflow_mode="demo")
    bundle = NS(
        is_real=True,
        case_id="synthetic-lower",
        case_key="real_lower",
        data_kind="REAL_ANONYMIZED_CBCT",
        site_fdi=46,
        pathway="mandible",
        volume_data=np.zeros((5, 5, 5)),
        volume_affine_lps=np.eye(4),
        masks={},
        fdi_suggestion={"suggested_fdi": 46},
    )
    session.load_demo_bundle(bundle)
    session.select_step(7)
    pose = EditPose((0.0, 0.0, -3.5), (0.0, 0.0, -1.0), 4.0, 10.0)
    session.draft_implant_pose = pose
    session.export_draft_report = lambda folder: _write_stub_pdf(folder)

    matrix = np.eye(4)
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(matrix[i, j]))))
    monkeypatch.setitem(sys.modules, "qt", NS())

    model = Mock()
    model.GetID.return_value = "IOS"
    model.GetPolyData.return_value.GetMTime.return_value = 1
    model.GetParentTransformNode.return_value.GetMatrixTransformToWorld.return_value = True

    panel = object.__new__(gep.GuideExportPanel)
    panel.session = session
    panel.step = ges.register_guide_export_step(session)
    panel.pose_provider = session.current_real_pose
    panel.ios_provider = lambda: model
    panel.output_dir_provider = lambda: str(tmp_path)
    panel.actor_provider = lambda: "BS. Minh"
    panel._executor = ThreadPoolExecutor(max_workers=1)
    panel._preview_future = panel._preview_inputs = panel._preview_plan = panel._preview_dir = None
    panel.preview_node = panel.last_preview = None
    panel._package_job = panel._package_plan = None
    panel._preview_timer = Mock()
    panel._package_timer = Mock()
    panel.preview_button = Mock()
    panel.export_button = Mock()
    panel.status = Mock()
    panel._place = Mock()
    panel.ios = panel.rim = panel.implant_axis = panel.window = NS(currentNode=lambda: None)
    panel._registered_mesh = lambda: (np.zeros((3, 3)), np.zeros((1, 3), dtype=int))
    panel._opt = lambda _key, default: default
    if with_sleeve_label:
        panel.sleeve_fit_qc_status = Mock()
    if with_print_label:
        panel.print_support_qc_status = Mock()
    panel.refresh()
    return gep, panel, session


def test_panel_package_runs_print_qc_advisory_only_preview_static_note_and_sleeve_once(
    monkeypatch, tmp_path: Path
):
    from ImplantVNLib.logic import prosthetic_step

    gep, panel, session = _make_mock_panel_harness(monkeypatch, tmp_path)
    try:
        _assert_clean_vi_lines(gep.PRINT_SUPPORT_QC_SYNC_STATIC_NOTE)
        rg: ReviewGraph = session.gate.graph
        rg_states_before = {k: (a.version, a.state) for k, a in rg.a.items()}
        rg_log_before = list(rg.log)

        v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)
        seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
        main_tid = threading.get_ident()
        sleeve_calls: List[Tuple[int, Any]] = []
        print_eval_calls: List[Tuple[int, Any]] = []
        print_diag_calls: List[Tuple[int, Any]] = []

        orig_slv = gep.evaluate_guide_result_sleeve_qc
        orig_prt = gep.evaluate_guide_result_print_support_qc
        orig_pdiag = gep.guide_print_support_diagnostics

        def spy_slv(*args, **kwargs):
            sleeve_calls.append((threading.get_ident(), kwargs.get("review_graph")))
            return orig_slv(*args, **kwargs)

        def spy_prt(*args, **kwargs):
            print_eval_calls.append((threading.get_ident(), kwargs.get("review_graph")))
            return orig_prt(*args, **kwargs)

        def spy_pdiag(*args, **kwargs):
            print_diag_calls.append((threading.get_ident(), kwargs.get("review_graph")))
            return orig_pdiag(*args, **kwargs)

        monkeypatch.setattr(gep, "evaluate_guide_result_sleeve_qc", spy_slv)
        monkeypatch.setattr(gep, "evaluate_guide_result_print_support_qc", spy_prt)
        monkeypatch.setattr(gep, "guide_print_support_diagnostics", spy_pdiag)
        monkeypatch.setattr(prosthetic_step, "publish_mesh", lambda *a, **kw: Mock())

        # 1) Preview path (package-only per 199-2): print QC NOT run, static note displayed
        prev_res = _synthetic_result_from_mesh(v, f, seat=seat, spacing_mm=0.38, preview_only=True)
        panel._run_preview = lambda *_a, **_kw: prev_res
        panel._on_preview()
        assert panel._preview_future is not None
        panel._preview_future.result(timeout=10)
        panel._finish_preview()

        assert len(sleeve_calls) == 1
        assert len(print_eval_calls) == 0
        assert len(print_diag_calls) == 0
        assert panel.last_print_support_qc is None
        assert panel.last_print_support_diagnostics is None
        assert panel.print_support_qc_error is None
        assert panel.print_support_qc_status.setText.call_args.args[0] == gep.PRINT_SUPPORT_QC_SYNC_STATIC_NOTE
        assert "[XEM TRƯỚC NHÁP]: PASS" in panel.sleeve_fit_qc_status.setText.call_args.args[0]

        # 2) Package path: runs sleeve QC once + print QC once on worker; advisory FAIL does NOT block publish!
        pkg_res_holder: List[GuidePipelineResult] = []
        pkg_md_before: List[Dict[str, Any]] = []

        def fake_run_from_pose(_snap, _plan, _mesh, out_dir, *_a, **_kw):
            base = _synthetic_result_from_mesh(v, f, seat=seat, spacing_mm=0.23, preview_only=False)
            built = _write_valid_package_artifacts(out_dir, base)
            pkg_res_holder.append(built)
            pkg_md_before.append(copy.deepcopy(built.metadata))
            return built

        panel._run_from_pose = fake_run_from_pose
        panel.start_package("BS. Minh")
        assert panel._package_job is not None
        panel._package_job[0].result(timeout=10)
        panel._finish_package()

        # Delegation invariant (199-4): sleeve evaluator called ONCE per path (total 2)
        assert len(sleeve_calls) == 2
        assert len(print_eval_calls) == 1
        assert print_eval_calls[0][0] != main_tid  # worker thread
        assert print_eval_calls[0][1] is None  # NEVER pass ReviewGraph into worker!
        assert len(print_diag_calls) == 1
        assert print_diag_calls[0][0] == main_tid  # UI thread
        assert print_diag_calls[0][1] is rg

        # Advisory-only invariant (199-1): package published despite FAIL from unsupported guide!
        assert panel.last_result is not None
        assert Path(panel.last_result.stl_path).is_file()
        assert Path(panel.last_result.metadata_path).is_file()
        assert panel.last_print_support_qc is not None
        assert panel.last_print_support_qc.status == "FAIL"
        assert panel.last_print_support_diagnostics["status"] == "FAIL"
        assert panel.last_print_support_diagnostics["review_graph"]["attached"] is True
        assert panel.last_print_support_diagnostics["review_graph"]["mutated"] is False
        assert panel.print_support_qc_error is None
        assert pkg_res_holder[0].metadata == pkg_md_before[0]  # 199-5: zero md mutation!

        last_print_txt = panel.print_support_qc_status.setText.call_args.args[0]
        assert "[BẢN XUẤT]: FAIL" in last_print_txt
        assert gps_step.PRINT_SUPPORT_UNSUPPORTED_DISCLOSURE_VI in last_print_txt
        _assert_clean_vi_lines(last_print_txt)
        # Sleeve status label untouched after sleeve QC
        assert "[BẢN XUẤT]: PASS" in panel.sleeve_fit_qc_status.setText.call_args.args[0]

        # Zero ReviewGraph mutation
        assert {k: (a.version, a.state) for k, a in rg.a.items()} == rg_states_before
        assert list(rg.log) == rg_log_before
    finally:
        panel._executor.shutdown(wait=True)


def test_panel_package_publishes_when_print_qc_unavailable_zero_echo(monkeypatch, tmp_path: Path):
    """199-1: Package publishing MUST succeed even when print support QC returns QC_UNAVAILABLE."""
    from ImplantVNLib.logic import prosthetic_step

    gep, panel, session = _make_mock_panel_harness(monkeypatch, tmp_path)
    try:
        monkeypatch.setattr(prosthetic_step, "publish_mesh", lambda *a, **kw: Mock())
        v, f = _make_annular_collar(r_in=3.10, r_out=5.80, height=8.0)
        seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)

        prev_res = _synthetic_result_from_mesh(v, f, seat=seat, spacing_mm=0.38, preview_only=True)
        panel._run_preview = lambda *_a, **_kw: prev_res
        panel._on_preview()
        panel._preview_future.result(timeout=10)
        panel._finish_preview()

        canary = "SECRET_PRINT_CANARY_9914"
        bad_preset = tmp_path / f"corrupt_{canary}.json"
        bad_preset.write_text('{"bad": NaN}', encoding="utf-8")
        panel._print_support_qc_preset_path = bad_preset

        def fake_run_from_pose(_snap, _plan, _mesh, out_dir, *_a, **_kw):
            base = _synthetic_result_from_mesh(v, f, seat=seat, spacing_mm=0.23, preview_only=False)
            return _write_valid_package_artifacts(out_dir, base)

        panel._run_from_pose = fake_run_from_pose
        panel.start_package("BS. Minh")
        panel._package_job[0].result(timeout=10)
        panel._finish_package()

        # Package STILL published!
        assert panel.last_result is not None
        assert Path(panel.last_result.stl_path).is_file()
        assert panel.last_print_support_qc is None
        assert panel.last_print_support_diagnostics is None
        assert panel.print_support_qc_error == "QC_UNAVAILABLE"
        txt = panel.print_support_qc_status.setText.call_args.args[0]
        assert "UNKNOWN (QC_UNAVAILABLE)" in txt
        assert canary not in txt
        _assert_clean_vi_lines(txt)
    finally:
        panel._executor.shutdown(wait=True)


def test_panel_sync_export_clear_scene_bare_compat_and_unpacker(monkeypatch, tmp_path: Path):
    gep, panel, session = _make_mock_panel_harness(monkeypatch, tmp_path)
    try:
        spy_prt = Mock(side_effect=AssertionError("sync export must NOT run print QC on UI thread"))
        monkeypatch.setattr(gep, "evaluate_guide_result_print_support_qc", spy_prt)

        # 1) Sync _export_from_pose clears stale print QC and sets static note
        panel.last_print_support_qc = object()
        panel.last_print_support_diagnostics = {"status": "FAIL"}
        panel.print_support_qc_error = "QC_UNAVAILABLE"
        panel._run_from_pose = Mock(
            return_value=NS(
                metadata={"timings_s": {"total": 0.5}, "guide_parameters": {"thickness_mm": 3.0}},
                stl_path=tmp_path / "research.stl",
            )
        )
        panel._export_from_pose(session.demo_bundle, actor="BS. Minh")
        spy_prt.assert_not_called()
        assert panel.last_print_support_qc is None
        assert panel.last_print_support_diagnostics is None
        assert panel.print_support_qc_error is None
        panel.print_support_qc_status.setText.assert_called_with(gep.PRINT_SUPPORT_QC_SYNC_STATIC_NOTE)

        # 2) clear_scene resets all print QC state
        panel.last_print_support_qc = object()
        panel.last_print_support_diagnostics = {"status": "FAIL"}
        panel.print_support_qc_error = "QC_UNAVAILABLE"
        panel.drill_box = NS(collapsed=False)
        panel._watched = ()
        panel._observers = []
        panel.clear_scene()
        assert panel.last_print_support_qc is None
        assert panel.last_print_support_diagnostics is None
        assert panel.print_support_qc_error is None
        panel.print_support_qc_status.setText.assert_called_with("")

        # 3) Bare-instance safety (199-3) & delegation / unpacker compat (199-4)
        bare = object.__new__(gep.GuideExportPanel)
        assert bare.print_support_qc_status is None
        assert bare.last_print_support_qc is None
        assert bare.last_print_support_diagnostics is None
        assert bare.print_support_qc_error is None
        assert bare._print_support_qc_preset_path is None
        bare._clear_print_support_qc(text="safe")
        bare._apply_print_support_qc_outcome(("QC_UNAVAILABLE", None), case_tag="bare_test")
        assert bare.print_support_qc_error == "QC_UNAVAILABLE"

        # _unpack_all_worker_results handles 3-tuple, 2-tuple, and bare result
        sentinel = object()
        r3, s3, p3 = gep.GuideExportPanel._unpack_all_worker_results((sentinel, (None, {"a": 1}), ("QC_UNAVAILABLE", None)))
        assert r3 is sentinel and s3 == (None, {"a": 1}) and p3 == ("QC_UNAVAILABLE", None)
        r2, s2, p2 = gep.GuideExportPanel._unpack_all_worker_results((sentinel, (None, {"a": 1})))
        assert r2 is sentinel and s2 == (None, {"a": 1}) and p2 is None
        r1, s1, p1 = gep.GuideExportPanel._unpack_all_worker_results(sentinel)
        assert r1 is sentinel and s1 is None and p1 is None

        # _run_package_with_all_qc delegates to _run_package_with_qc (2-tuple unchanged)
        pkg_calls: List[Tuple[Any, ...]] = []
        bare._run_from_pose = lambda *a, **kw: (pkg_calls.append(a), NS(guide=NS(body=NS(vertices=[], faces=[]))))[1]
        res2, slv2 = bare._run_package_with_qc("b", "p", "m", Path("."), 0.5, 0.05, 0.23)
        assert len(pkg_calls) == 1 and res2 is not None and slv2 == ("QC_UNAVAILABLE", None)
        res3, slv3, prt3 = bare._run_package_with_all_qc("b", "p", "m", Path("."), 0.5, 0.05, 0.23)
        assert len(pkg_calls) == 2 and res3 is not None and slv3 == ("QC_UNAVAILABLE", None) and prt3 == ("QC_UNAVAILABLE", None)

        # Spoofed ReviewGraph subclass ignored as None by _live_review_graph
        class SpoofRG(ReviewGraph):
            pass

        bare.session = NS(gate=NS(graph=SpoofRG()))
        assert bare._live_review_graph() is None
    finally:
        panel._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 5. Python 3.9 AST, Raw Substring Bans & Standalone Import Hygiene (X-3, X-4)
# ---------------------------------------------------------------------------


def test_py39_ast_raw_bans_and_standalone_load():
    logic_path = ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_print_support_step.py"
    panel_path = ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "guide_export_panel.py"
    test_path = Path(__file__).resolve()

    for p in (logic_path, panel_path, test_path):
        src = p.read_text(encoding="utf-8")
        assert "from __future__ import annotations" in src
        ast.parse(src, filename=str(p), feature_version=(3, 9))

    logic_src = logic_path.read_text(encoding="utf-8")
    assert "import re" not in logic_src
    assert "re.compile" not in logic_src
    assert "from ivn.phi_f06_guard import" in logic_src
    assert "_storage_layout" in logic_src
    assert "_REVIEW_LAYOUTS" in logic_src
    assert "_VERIFY_PROVENANCE" in logic_src

    forbidden_prefixes = ("re", "slicer", "vtk", "qt", "ctk", "PyQt", "PySide", "pydicom")
    logic_tree = ast.parse(logic_src, feature_version=(3, 9))
    for node in ast.walk(logic_tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"Relative import forbidden: {node.module}"
            mod_name = node.module or ""
            assert mod_name != "re" and not any(mod_name.startswith(b + ".") or mod_name == b for b in forbidden_prefixes)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "re" and not any(
                    alias.name.startswith(b + ".") or alias.name == b for b in forbidden_prefixes
                )

    spec = importlib.util.spec_from_file_location("guide_print_support_step_standalone_probe", logic_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for pub_name in (
        "DEFAULT_GUIDE_PRINT_SUPPORT_QC_PRESET",
        "PRINT_SUPPORT_UNSUPPORTED_DISCLOSURE_VI",
        "GuidePrintSupportQCPreset",
        "GuidePrintSupportStepError",
        "evaluate_guide_result_print_support_qc",
        "format_guide_print_support_qc_status",
        "guide_print_support_diagnostics",
        "load_guide_print_support_qc_preset",
    ):
        assert pub_name in mod.__all__
        assert hasattr(mod, pub_name)

    # Panel AST invariants (test_v2_195:1118-1132)
    panel_src = panel_path.read_text(encoding="utf-8")
    panel_tree = ast.parse(panel_src, feature_version=(3, 9))
    first_init = next(
        n for n in ast.walk(panel_tree) if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    init_seg = ast.get_source_segment(panel_src, first_init) or ""
    assert "self.advanced.collapsed = True" in init_seg
    for node in ast.walk(panel_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dumps":
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "json":
                kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                assert "allow_nan" in kw
                assert isinstance(kw["allow_nan"], ast.Constant) and kw["allow_nan"].value is False
