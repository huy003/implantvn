"""Wave 26 Slice 5 (#210 ADAPTER-GUIDE-STERILIZATION-QC): Pure-Python chairside adapter,
hardened zero-echo preset loader & clinical-honesty status formatter for V2-158
surgical guide sterilization & anisotropic thermal-warpage QC.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import frames  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.guide import LipSpec, SleeveSpec, place_sleeve  # noqa: E402
from ivn.guide_body import GuideBodyResult, SleeveSeatSpec  # noqa: E402
from ivn.guide_pipeline import (  # noqa: E402
    GuidePipelineResult,
    GuidePipelineSettings,
    SleeveInput,
    bone_crest_height,
    default_arch_site_params,
    find_arch_site,
    occlusal_axis,
    research_sleeve_input,
    run_guide_pipeline,
)
from ivn.guide_sterilization_qc import (  # noqa: E402
    GuideResinThermalProfileSpec,
    GuideSterilizationQC,
    GuideSterilizationThresholds,
    SterilizationCycleSpec,
    _identifier_violation,
)
from ivn.guide_window import GuideWindowResult, PRESET_PATH  # noqa: E402
from ivn.ios_close import default_preset_path  # noqa: E402
from ivn.mesh_io import STL_RESEARCH_LABEL  # noqa: E402
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import guide_sterilization_step as gs_step  # noqa: E402
from ImplantVNLib.logic import real_sample, reg_step  # noqa: E402
from tests.test_mesh_offset import box  # noqa: E402


def _valid_preset_dict() -> Dict[str, Any]:
    return json.loads(gs_step.DEFAULT_GUIDE_STERILIZATION_QC_PRESET.read_text(encoding="utf-8"))


def _verified_resin(
    *,
    resin_code: str = "VERIFIED_SLA_RESIN_01",
    allowed_methods: Tuple[str, ...] = ("steam_121c", "cold_chemical"),
    max_certified_temp_c: float = 121.0,
    max_certified_exposure_min: float = 30.0,
    max_certified_cycles: int = 1,
    warp_xy: float = 0.15,
    warp_z: float = 0.25,
    min_autoclave_wall_mm: float = 2.0,
) -> GuideResinThermalProfileSpec:
    return GuideResinThermalProfileSpec(
        resin_code=resin_code,
        allowed_methods=allowed_methods,
        max_certified_temp_c=max_certified_temp_c,
        max_certified_exposure_min=max_certified_exposure_min,
        max_certified_cycles=max_certified_cycles,
        linear_thermal_warpage_pct_xy=warp_xy,
        linear_thermal_warpage_pct_z=warp_z,
        min_autoclave_wall_mm=min_autoclave_wall_mm,
    )


def _verified_cycle(
    *,
    cycle_id: str = "VERIFIED_STEAM_121C",
    method: str = "steam_121c",
    peak_temp_c: float = 121.0,
    exposure_min: float = 15.0,
    planned_cycles: int = 1,
) -> SterilizationCycleSpec:
    return SterilizationCycleSpec(
        cycle_id=cycle_id,
        method=method,
        peak_temp_c=peak_temp_c,
        exposure_min=exposure_min,
        planned_cycles=planned_cycles,
    )


def _make_guide_result(
    sleeve_inputs: Sequence[Tuple[ImplantPlan, SleeveSpec, Optional[SleeveSeatSpec]]],
    *,
    thickness_mm: float = 2.6,
    min_thickness_mm: Optional[float] = 2.5,
    offset_mm: float = 0.20,
    bore_gap_mm: float = 0.20,
    insertion_direction: Optional[Tuple[float, float, float]] = (0.0, 0.0, -1.0),
    include_sleeve_sources: bool = True,
    drill_stop_in_md: bool = False,
    drill_stop_seat_gap: bool = False,
    canary_metadata: bool = False,
) -> GuidePipelineResult:
    """Build a schema-accurate GuidePipelineResult matching ivn.guide_pipeline.run_guide_pipeline."""
    placements = [place_sleeve(plan, spec) for plan, spec, _ in sleeve_inputs]
    seats = tuple(seat for _, _, seat in sleeve_inputs)
    gp_seats = [None if st is None else dataclasses.asdict(st) for st in seats]
    gp: Dict[str, Any] = {
        "thickness_mm": float(thickness_mm),
        "offset_mm": float(offset_mm),
        "spacing_mm": 0.25,
        "bore_gap_mm": float(bore_gap_mm),
        "undercut": "block",
        "n_sleeves": len(placements),
        "n_windows": 0,
        "seats": gp_seats,
    }
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    f = np.array([[0, 1, 2]], dtype=np.int64)
    body = GuideBodyResult(
        vertices=v,
        faces=f,
        label=STL_RESEARCH_LABEL,
        params=gp,
        grid_shape=(4, 4, 4),
        n_vertices_iso=3,
        n_faces_iso=1,
        checks={"min_thickness_mm": min_thickness_mm},
    )
    gw = GuideWindowResult(body=body, windows=(), seats=seats, provenance={})

    md: Dict[str, Any] = {
        "label": STL_RESEARCH_LABEL,
        "status": "ESTIMATED",
        "review_status": "draft",
        "approval_implied": False,
        "requires_doctor_confirmation": True,
        "frame": "CBCT_LPS",
        "units": "mm",
        "guide_parameters": gp,
        "sleeves": [dataclasses.asdict(p) for p in placements],
    }
    if min_thickness_mm is not None:
        md["min_thickness_mm"] = float(min_thickness_mm)
    if insertion_direction is not None:
        md["insertion"] = {
            "direction": list(insertion_direction),
            "status": "PASS",
            "fraction": 0.0,
            "eps_mm": 0.05,
        }
    if include_sleeve_sources:
        md["sleeve_sources"] = [
            {
                "catalog_ref": None,
                "source": "research",
                "sleeve_ref": None,
                "lip_height": None,
                "seat": (
                    None
                    if (drill_stop_seat_gap or st is None)
                    else dataclasses.asdict(st)
                ),
            }
            for st in seats
        ]
    if drill_stop_in_md:
        md["drill_stop"] = {
            "kit_ref": "KIT_STOP_TEST",
            "catalog_version": "v1",
            "status": "PASS",
        }
    if canary_metadata:
        md["mesh_sha256"] = "deadbeef" * 8
        md["prepared_digest"] = "cafebabe" * 8
        md["guide_preset"] = "/secret/CANARY_PRESET_PATH_210/guide.json"
        md["footprint_points_lps"] = [[111.0, 222.0, 333.0], [444.0, 555.0, 666.0]]

    return GuidePipelineResult(
        guide=gw,
        stl_path=Path("guide.stl"),
        metadata_path=Path("metadata.json"),
        metadata=md,
    )


def _two_sleeve_stepped_result(
    *,
    span_mm: float = 20.0,
    min_thickness_mm: Optional[float] = 2.5,
    offset_mm: float = 0.20,
    lip: Optional[LipSpec] = None,
    insertion_direction: Optional[Tuple[float, float, float]] = (0.0, 0.0, -1.0),
    canary_metadata: bool = False,
) -> GuidePipelineResult:
    """Two-sleeve production-style stepped-seat guide (anchors separated by span_mm along +X)."""
    half = 0.5 * span_mm
    spec = SleeveSpec(3.0, 11.6, 8.0, 3.0, lip=lip)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    p1 = ImplantPlan("std", 4.0, 10.0, (-half, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    p2 = ImplantPlan("std", 4.0, 10.0, (half, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    return _make_guide_result(
        [(p1, spec, seat), (p2, spec, seat)],
        thickness_mm=2.6,
        min_thickness_mm=min_thickness_mm,
        offset_mm=offset_mm,
        insertion_direction=insertion_direction,
        canary_metadata=canary_metadata,
    )


def _single_sleeve_stepped_result(
    *,
    min_thickness_mm: Optional[float] = 2.5,
    drill_stop_in_md: bool = False,
    drill_stop_seat_gap: bool = False,
) -> GuidePipelineResult:
    spec = SleeveSpec(3.0, 11.6, 8.0, 3.0)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    p1 = ImplantPlan("std", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    return _make_guide_result(
        [(p1, spec, seat)],
        thickness_mm=2.6,
        min_thickness_mm=min_thickness_mm,
        offset_mm=0.20,
        drill_stop_in_md=drill_stop_in_md,
        drill_stop_seat_gap=drill_stop_seat_gap,
    )


def _assert_clean_status(status_txt: str, *, expected_lines: int = 3) -> List[str]:
    assert "/" not in status_txt
    assert "\\" not in status_txt
    assert "\u00b5" not in status_txt
    assert "\u03bc" not in status_txt
    assert "calibrated" not in status_txt.lower()
    assert "chu trình hấp" not in status_txt.lower()
    lines = status_txt.splitlines()
    assert len(lines) == expected_lines
    for line in lines:
        cleaned = validate_clean_identifier(
            line,
            field_name="status_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
        assert _identifier_violation(cleaned) is None
    return lines


def _se3_transforms_4() -> List[np.ndarray]:
    out: List[np.ndarray] = []
    shifts = (
        (1000.0, -750.0, 620.0),
        (-1120.0, 840.0, -530.0),
        (510.0, 1080.0, -920.0),
        (-680.0, -950.0, 1150.0),
    )
    for seed, shift in zip((2101, 2102, 2103, 2104), shifts):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        out.append(tf)
    return out


# ---------------------------------------------------------------------------
# 1. Default Preset Schema, Governance & Adversarial Zero-Echo Loader (X-1)
# ---------------------------------------------------------------------------


def test_01_default_preset_schema_honesty_and_x1_disclaimer():
    expected_path = _REPO_ROOT / "config" / "presets" / "guide_sterilization_qc_ivn.json"
    assert gs_step.DEFAULT_GUIDE_STERILIZATION_QC_PRESET == expected_path
    assert expected_path.is_file()

    raw = _valid_preset_dict()
    assert set(raw.keys()) == gs_step._a210_PRESET_TOP_KEYS
    assert raw["schema_version"] == 1
    assert raw["preset_id"] == "guide_sterilization_qc_ivn_v1"
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert raw["frame"] == "CBCT_LPS"
    assert raw["units"] == "mm"
    assert raw["evidence_tier"] == "ESTIMATED"
    assert raw["review_mode"] == "draft_ai"
    assert raw["requires_doctor_confirmation"] is True

    # Trim 2: no decorative *_verified_by_default knobs in assumptions.
    assert set(raw["assumptions"].keys()) == gs_step._a210_PRESET_ASSUMPTIONS_KEYS
    assert "resin_ifu_lot_verified_by_default" not in raw["assumptions"]
    assert "printer_calibration_verified_by_default" not in raw["assumptions"]
    assert set(raw["parameters"].keys()) == gs_step._a210_THR_FIELDS

    # X-1: Opus-verified Vietnamese disclaimer without "chu trình hấp" or "calibrated".
    disc = raw["disclaimer_vi"]
    assert "quy trình hấp hơi nước 121 độ C trong 15 phút" in disc
    assert "chu trình hấp" not in disc.lower()
    assert "calibrated" not in disc.lower()
    assert "/" not in disc and "\\" not in disc and "\u00b5" not in disc and "\u03bc" not in disc
    cleaned = validate_clean_identifier(
        disc,
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )
    assert cleaned == disc
    assert _identifier_violation(cleaned) is None

    preset = gs_step.load_guide_sterilization_qc_preset()
    assert type(preset) is gs_step.GuideSterilizationQCPreset
    assert type(preset.resin_profile) is GuideResinThermalProfileSpec
    assert type(preset.cycle) is SterilizationCycleSpec
    assert type(preset.thresholds) is GuideSterilizationThresholds
    assert preset.resin_profile.resin_code == "SLA_GUIDE_RESIN_EST"
    assert preset.resin_profile.allowed_methods == ("steam_121c", "cold_chemical")
    assert preset.resin_profile.max_certified_temp_c == pytest.approx(121.0)
    assert preset.resin_profile.max_certified_exposure_min == pytest.approx(30.0)
    assert preset.resin_profile.max_certified_cycles == 1
    assert preset.resin_profile.linear_thermal_warpage_pct_xy == pytest.approx(0.15)
    assert preset.resin_profile.linear_thermal_warpage_pct_z == pytest.approx(0.25)
    assert preset.resin_profile.min_autoclave_wall_mm == pytest.approx(2.0)
    assert preset.cycle.cycle_id == "STEAM_121C_15M_EST"
    assert preset.cycle.method == "steam_121c"
    assert preset.cycle.peak_temp_c == pytest.approx(121.0)
    assert preset.cycle.exposure_min == pytest.approx(15.0)
    assert preset.cycle.planned_cycles == 1
    assert preset.thresholds.max_arch_span_drift_mm == pytest.approx(0.15)
    assert preset.thresholds.max_sleeve_bore_drift_mm == pytest.approx(0.04)
    assert preset.thresholds.min_residual_intaglio_clearance_mm == pytest.approx(0.05)
    assert preset.thresholds.max_residual_intaglio_clearance_mm == pytest.approx(0.45)
    assert preset.thresholds.min_wall_safety_margin_mm == pytest.approx(0.30)


class _BadPathLikeEmpty:
    def __fspath__(self) -> str:
        return "   "


class _BadPathLikeBytes:
    def __fspath__(self) -> bytes:
        return b"/tmp/CANARY_BYTES_PATH_210.json"


class _BadPathLikeInt:
    def __fspath__(self):
        return 42


class _EvilStr(str):
    pass


@pytest.mark.parametrize(
    "bad_path,expected_code",
    [
        (True, "INVALID_PRESET_PATH"),
        (False, "INVALID_PRESET_PATH"),
        (123, "INVALID_PRESET_PATH"),
        (4.5, "INVALID_PRESET_PATH"),
        (b"/tmp/CANARY_RAW_BYTES.json", "INVALID_PRESET_PATH"),
        (["a"], "INVALID_PRESET_PATH"),
        (_EvilStr("/tmp/CANARY_EVIL_STR.json"), "INVALID_PRESET_PATH"),
        ("", "EMPTY_PRESET_PATH"),
        ("   ", "EMPTY_PRESET_PATH"),
        (_BadPathLikeEmpty(), "EMPTY_PRESET_PATH"),
        (_BadPathLikeBytes(), "INVALID_PRESET_PATH"),
        (_BadPathLikeInt(), "INVALID_PRESET_PATH"),
    ],
)
def test_02_preset_loader_rejects_bad_paths_zero_echo(bad_path, expected_code):
    with pytest.raises(gs_step.GuideSterilizationStepError) as exc_info:
        gs_step.load_guide_sterilization_qc_preset(bad_path)
    msg = str(exc_info.value)
    assert expected_code in msg
    assert "CANARY" not in msg
    assert exc_info.value.__cause__ is None


def test_03_preset_loader_fs_symlinks_toctou_size_utf8_zero_echo(tmp_path, monkeypatch):
    canary = "SECRET_CASE_CANARY_2109"
    missing = tmp_path / canary / "missing.json"
    with pytest.raises(gs_step.GuideSterilizationStepError) as exc_miss:
        gs_step.load_guide_sterilization_qc_preset(missing)
    assert canary not in str(exc_miss.value)
    assert str(tmp_path) not in str(exc_miss.value)
    assert exc_miss.value.__cause__ is None

    dir_target = tmp_path / "CANARY_DIR"
    dir_target.mkdir()
    with pytest.raises(gs_step.GuideSterilizationStepError) as exc_dir:
        gs_step.load_guide_sterilization_qc_preset(dir_target)
    assert "CANARY_DIR" not in str(exc_dir.value)
    assert "NOT_REGULAR_FILE" in str(exc_dir.value)

    valid_file = tmp_path / "valid.json"
    valid_file.write_text(json.dumps(_valid_preset_dict()), encoding="utf-8")

    # Symlink leaf
    sym_leaf = tmp_path / "CANARY_SYM_LEAF.json"
    sym_leaf.symlink_to(valid_file)
    with pytest.raises(gs_step.GuideSterilizationStepError) as exc_sl:
        gs_step.load_guide_sterilization_qc_preset(sym_leaf)
    assert "SYMLINK_PATH_REJECTED" in str(exc_sl.value)
    assert "CANARY_SYM_LEAF" not in str(exc_sl.value)

    # Symlink parent
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    nested_valid = real_dir / "preset.json"
    nested_valid.write_text(json.dumps(_valid_preset_dict()), encoding="utf-8")
    sym_parent = tmp_path / "CANARY_SYM_PARENT"
    sym_parent.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(gs_step.GuideSterilizationStepError) as exc_sp:
        gs_step.load_guide_sterilization_qc_preset(sym_parent / "preset.json")
    assert "SYMLINK_PATH_REJECTED" in str(exc_sp.value)
    assert "CANARY_SYM_PARENT" not in str(exc_sp.value)

    # Simulated TOCTOU: fstat reports st_ino + 1
    orig_fstat = os.fstat

    def _fake_fstat(fd):
        st = orig_fstat(fd)
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_size=st.st_size,
            st_dev=st.st_dev,
            st_ino=st.st_ino + 1,
        )

    monkeypatch.setattr(gs_step._a210_os, "fstat", _fake_fstat)
    with pytest.raises(gs_step.GuideSterilizationStepError) as exc_toctou:
        gs_step.load_guide_sterilization_qc_preset(valid_file)
    assert "INVALID_FILE_DESCRIPTOR" in str(exc_toctou.value)
    monkeypatch.undo()

    # Oversized (> 65536 bytes)
    big_file = tmp_path / "CANARY_BIG.json"
    big_file.write_bytes(b" " * 65537)
    with pytest.raises(gs_step.GuideSterilizationStepError) as exc_big:
        gs_step.load_guide_sterilization_qc_preset(big_file)
    assert "PRESET_FILE_TOO_LARGE" in str(exc_big.value)
    assert "CANARY_BIG" not in str(exc_big.value)

    # Invalid UTF-8
    bad_utf8 = tmp_path / "CANARY_UTF8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x80\x81")
    with pytest.raises(gs_step.GuideSterilizationStepError) as exc_utf:
        gs_step.load_guide_sterilization_qc_preset(bad_utf8)
    assert "INVALID_UTF8" in str(exc_utf.value)
    assert "CANARY_UTF8" not in str(exc_utf.value)


@pytest.mark.parametrize(
    "bad_disclaimer",
    [
        "ESTIMATED — chu trình hấp 121 độ C CANARY_X1",
        "ESTIMATED — printer is calibrated CANARY_X1",
        "ESTIMATED — uncalibrated printer CANARY_X1",
        "ESTIMATED — mật độ 850 HU CANARY_X1",
        "ESTIMATED — dữ liệu bệnh nhân CANARY_X1",
        "ESTIMATED — có dấu / gạch chéo CANARY_X1",
        "ESTIMATED — có dấu \\ gạch ngược CANARY_X1",
        "ESTIMATED — có ký tự \u00b5m CANARY_X1",
        "ESTIMATED — có ký tự \u03bcm CANARY_X1",
        "",
        "   ",
        "  leading space  ",
        "A" * 1025,
    ],
)
def test_04_preset_loader_x1_disclaimer_rejects_phi_f06_zero_echo(tmp_path, bad_disclaimer):
    d = _valid_preset_dict()
    d["disclaimer_vi"] = bad_disclaimer
    p = tmp_path / "bad_disc.json"
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(gs_step.GuideSterilizationStepError) as exc_info:
        gs_step.load_guide_sterilization_qc_preset(p)
    msg = str(exc_info.value)
    assert "INVALID_DISCLAIMER" in msg
    assert "CANARY_X1" not in msg
    assert exc_info.value.__cause__ is None


def test_05_preset_loader_rejects_json_anomalies_and_schema_tampering(tmp_path):
    # Duplicate JSON key
    dup_path = tmp_path / "dup.json"
    raw_txt = json.dumps(_valid_preset_dict())
    dup_path.write_text(raw_txt[:-1] + ', "schema_version": 1}', encoding="utf-8")
    with pytest.raises(gs_step.GuideSterilizationStepError, match="DUPLICATE_JSON_KEY"):
        gs_step.load_guide_sterilization_qc_preset(dup_path)

    # Non-finite JSON constants (NaN, Infinity, -Infinity)
    for tok in ("NaN", "Infinity", "-Infinity"):
        p_nf = tmp_path / f"nf_{tok}.json"
        txt = json.dumps(_valid_preset_dict()).replace("0.15", tok, 1)
        p_nf.write_text(txt, encoding="utf-8")
        with pytest.raises(gs_step.GuideSterilizationStepError, match="NON_FINITE_JSON_CONSTANT"):
            gs_step.load_guide_sterilization_qc_preset(p_nf)

    # Negative zero (-0.0)
    p_nz = tmp_path / "neg_zero.json"
    txt_nz = json.dumps(_valid_preset_dict()).replace("0.15", "-0.0", 1)
    p_nz.write_text(txt_nz, encoding="utf-8")
    with pytest.raises(gs_step.GuideSterilizationStepError, match="NEGATIVE_ZERO_REJECTED"):
        gs_step.load_guide_sterilization_qc_preset(p_nz)

    # Schema mutations
    mutations = [
        lambda d: d.__setitem__("schema_version", 2),
        lambda d: d.__setitem__("schema_version", True),
        lambda d: d.__setitem__("preset_source", "bsr_observed"),
        lambda d: d.__setitem__("frame", "RAS"),
        lambda d: d.__setitem__("units", "cm"),
        lambda d: d.__setitem__("evidence_tier", "VERIFIED"),
        lambda d: d.__setitem__("review_mode", "approved"),
        lambda d: d.__setitem__("requires_doctor_confirmation", False),
        lambda d: d.__setitem__("extra_top", 1),
        lambda d: d.pop("units"),
        lambda d: d["assumptions"].__setitem__("extra_a", 1),
        lambda d: d["assumptions"].__setitem__("resin_ifu_lot_verified_by_default", False),
        lambda d: d["assumptions"].__setitem__("allowed_methods", []),
        lambda d: d["assumptions"].__setitem__("allowed_methods", ["steam_121c", "steam_121c"]),
        lambda d: d["assumptions"].__setitem__("default_peak_temp_c", 134.0),  # contradicts steam_121c
        lambda d: d["assumptions"].__setitem__("max_certified_cycles", True),
        lambda d: d["parameters"].__setitem__("extra_p", 1.0),
        lambda d: d["parameters"].__setitem__("max_sleeve_bore_drift_mm", True),
        lambda d: d["parameters"].__setitem__("min_residual_intaglio_clearance_mm", 0.60),  # > max 0.45
    ]
    for idx, mut in enumerate(mutations):
        d = _valid_preset_dict()
        mut(d)
        p = tmp_path / f"mut_{idx}.json"
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(gs_step.GuideSterilizationStepError):
            gs_step.load_guide_sterilization_qc_preset(p)


# ---------------------------------------------------------------------------
# 2. Nested Metadata Paths (X-2), Drill-Stop UNKNOWN (X-3), Zero Echo (X-7)
# ---------------------------------------------------------------------------


def test_06_x2_nested_sleeve_paths_lip_and_cross_checks():
    # Lip present (lip_height = 1.5 mm) accepted cleanly
    res_lip = _two_sleeve_stepped_result(lip=LipSpec(13.0, 1.5))
    b_lip = gs_step.evaluate_guide_result_sterilization_qc(
        res_lip,
        verified_resin_profile=_verified_resin(),
        verified_cycle=_verified_cycle(),
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=(0.0, 0.0, 1.0),
    )
    assert b_lip["status"] == "PASS" and b_lip["passed"] is True

    # Flat/stale sleeve keys (e.g. top-level inner_diameter_mm or lip_height_mm inside sleeve) rejected
    res_bad_flat = _two_sleeve_stepped_result()
    res_bad_flat.metadata["sleeves"][0]["inner_diameter_mm"] = 3.0
    with pytest.raises(gs_step.GuideSterilizationStepError, match="INVALID_SLEEVE_PLACEMENT_ENTRY"):
        gs_step.evaluate_guide_result_sterilization_qc(res_bad_flat)

    res_bad_lip_key = _two_sleeve_stepped_result()
    del res_bad_lip_key.metadata["sleeves"][0]["sleeve"]["lip"]
    res_bad_lip_key.metadata["sleeves"][0]["sleeve"]["lip_height_mm"] = 0.0
    with pytest.raises(gs_step.GuideSterilizationStepError, match="INVALID_NESTED_SLEEVE_SPEC"):
        gs_step.evaluate_guide_result_sterilization_qc(res_bad_lip_key)

    # Tuple instead of list for sleeves rejected
    res_bad_tuple = _two_sleeve_stepped_result()
    res_bad_tuple.metadata["sleeves"] = tuple(res_bad_tuple.metadata["sleeves"])
    with pytest.raises(gs_step.GuideSterilizationStepError, match="INVALID_SLEEVES_LIST"):
        gs_step.evaluate_guide_result_sterilization_qc(res_bad_tuple)

    # Length mismatch between gp["n_sleeves"] and sleeves rejected
    res_bad_len = _two_sleeve_stepped_result()
    res_bad_len.metadata["guide_parameters"]["n_sleeves"] = 1
    with pytest.raises(gs_step.GuideSterilizationStepError, match="LENGTH_MISMATCH"):
        gs_step.evaluate_guide_result_sterilization_qc(res_bad_len)

    # Seat mismatch between guide.seats and gp["seats"] rejected
    res_seat_mis = _two_sleeve_stepped_result()
    res_seat_mis.metadata["guide_parameters"]["seats"][0]["seat_diameter_mm"] = 6.5
    with pytest.raises(gs_step.GuideSterilizationStepError, match="SEAT_MISMATCH"):
        gs_step.evaluate_guide_result_sterilization_qc(res_seat_mis)

    # Seat mismatch between sleeve_sources and gp["seats"] rejected
    res_ss_mis = _two_sleeve_stepped_result()
    res_ss_mis.metadata["sleeve_sources"][0]["seat"]["seat_diameter_mm"] = 6.4
    with pytest.raises(gs_step.GuideSterilizationStepError, match="SEAT_MISMATCH"):
        gs_step.evaluate_guide_result_sterilization_qc(res_ss_mis)


@pytest.mark.parametrize(
    "drill_stop_in_md,drill_stop_seat_gap",
    [
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_07_x3_drill_stop_returns_non_raising_unknown_without_stale_calc(
    drill_stop_in_md, drill_stop_seat_gap
):
    # Even with both attestation flags True + explicit specs + explicit axis + bad wall in stale md,
    # drill-stop must return clean non-raising UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED).
    res = _single_sleeve_stepped_result(
        min_thickness_mm=0.5,  # stale wall would FAIL if mistakenly computed!
        drill_stop_in_md=drill_stop_in_md,
        drill_stop_seat_gap=drill_stop_seat_gap,
    )
    md_before = copy.deepcopy(res.metadata)
    rg = ReviewGraph()
    rg.add(Artifact(id="ds-guide", kind="guide_mesh"))
    snap = copy.deepcopy((rg.a, rg.log))

    bundle = gs_step.evaluate_guide_result_sterilization_qc(
        res,
        verified_resin_profile=_verified_resin(),
        verified_cycle=_verified_cycle(),
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=(0.0, 0.0, 1.0),
        review_graph=rg,
    )

    assert res.metadata == md_before
    assert (rg.a, rg.log) == snap
    assert bundle["status"] == "UNKNOWN"
    assert bundle["passed"] is False
    assert bundle["upstream_status"] == "UNKNOWN"
    assert bundle["failure_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
    assert bundle["adapter_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
    assert bundle["drill_stop_unmodeled"] is True
    assert bundle["qc_results"] == ()
    assert bundle["min_guide_wall_thickness_mm"] is None
    assert bundle["review_mode"] == "draft_ai"
    assert bundle["requires_doctor_confirmation"] is True

    txt = gs_step.format_guide_sterilization_qc_status(bundle)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert "UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)" in lines[0]
    assert "DRILL_STOP_HOUSING_NOT_MODELED" in lines[1]


def test_08_x7_zero_metadata_echo_and_readonly_immutability():
    res = _two_sleeve_stepped_result(canary_metadata=True)
    md_before = copy.deepcopy(res.metadata)
    rg = ReviewGraph()
    rg.add(Artifact(id="seg-210", kind="segmentation"))
    snap = copy.deepcopy((rg.a, rg.log))

    bundle = gs_step.evaluate_guide_result_sterilization_qc(res, review_graph=rg)

    assert res.metadata == md_before
    assert (rg.a, rg.log) == snap

    # Verify zero forbidden metadata keys or canary values leaked into bundle or status text.
    forbidden_keys = {"mesh_sha256", "prepared_digest", "guide_preset", "footprint_points_lps"}
    assert forbidden_keys.isdisjoint(set(bundle.keys()))
    bundle_repr = repr({k: v for k, v in bundle.items() if k != "qc_results"})
    txt = gs_step.format_guide_sterilization_qc_status(bundle)
    for canary in ("deadbeef", "cafebabe", "CANARY_PRESET_PATH_210", "333.0", "666.0"):
        assert canary not in bundle_repr
        assert canary not in txt

    # Exact ReviewGraph subclass rejected
    with pytest.raises(gs_step.GuideSterilizationStepError):
        gs_step.evaluate_guide_result_sterilization_qc(res, review_graph=type("SubRG", (ReviewGraph,), {})())


# ---------------------------------------------------------------------------
# 3. Analytical Phantom Math (210-1, 210-5) & SE(3) 1000 mm Invariance (210-3)
# ---------------------------------------------------------------------------


def test_09_analytical_phantom_per_sleeve_stepped_and_plain_bores():
    # Two-sleeve stepped guide: span = 20 mm perpendicular to build axis (0,0,1),
    # seat_d = 6.2, chan_d = 3.2 -> bore_d = max(6.2, 3.2) = 6.2,
    # outer_d = 11.6 -> collar_wall = 2.7, body_wall = 2.5 -> effective wall = 2.5.
    res = _two_sleeve_stepped_result(span_mm=20.0, min_thickness_mm=2.5, offset_mm=0.20)
    b = gs_step.evaluate_guide_result_sterilization_qc(
        res,
        verified_resin_profile=_verified_resin(),
        verified_cycle=_verified_cycle(),
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=(0.0, 0.0, 1.0),
    )

    # 210-1: ONE GuideSterilizationQC per sleeve (SLV-01, SLV-02)
    assert b["status"] == "PASS" and b["passed"] is True
    assert b["upstream_status"] == "PASS"
    assert b["site_ids"] == ("SLV-01", "SLV-02")
    assert len(b["qc_results"]) == 2
    assert b["diagnostics"]["n_sites"] == 2

    for qc in b["qc_results"]:
        assert type(qc) is GuideSterilizationQC
        assert qc.n_sleeves == 2
        assert qc.geometry.nominal_sleeve_bore_diameter_mm == pytest.approx(6.2, abs=1e-12)
        assert qc.max_arch_span_mm == pytest.approx(20.0, abs=1e-12)
        assert qc.max_arch_span_drift_mm == pytest.approx(20.0 * 0.0015, abs=1e-12)
        assert qc.sleeve_bore_drift_mm == pytest.approx(6.2 * 0.0025, abs=1e-12)
        assert qc.residual_intaglio_clearance_min_mm == pytest.approx(0.20 - 0.030, abs=1e-12)
        assert qc.residual_intaglio_clearance_max_mm == pytest.approx(0.20 + 0.030, abs=1e-12)
        assert qc.required_min_wall_mm == pytest.approx(2.30, abs=1e-12)
        assert qc.geometry.min_guide_wall_thickness_mm == pytest.approx(2.50, abs=1e-12)

    # Mixed stepped + plain bore guide: SLV-01 uses max(6.2, 3.2)=6.2, SLV-02 uses inner(4.5)+gap(0.2)=4.7
    p1 = ImplantPlan("std", 4.0, 10.0, (-10.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    p2 = ImplantPlan("std", 4.0, 10.0, (10.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")
    res_mixed = _make_guide_result(
        [
            (p1, SleeveSpec(3.0, 11.6, 8.0, 3.0), SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)),
            (p2, SleeveSpec(4.5, 10.5, 8.0, 3.0), None),
        ],
        min_thickness_mm=2.5,
        bore_gap_mm=0.20,
    )
    b_mix = gs_step.evaluate_guide_result_sterilization_qc(
        res_mixed,
        verified_resin_profile=_verified_resin(),
        verified_cycle=_verified_cycle(),
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=(0.0, 0.0, 1.0),
    )
    assert b_mix["qc_results"][0].geometry.nominal_sleeve_bore_diameter_mm == pytest.approx(6.2, abs=1e-12)
    assert b_mix["qc_results"][1].geometry.nominal_sleeve_bore_diameter_mm == pytest.approx(4.7, abs=1e-12)
    assert b_mix["qc_results"][0].sleeve_bore_drift_mm == pytest.approx(6.2 * 0.0025, abs=1e-12)
    assert b_mix["qc_results"][1].sleeve_bore_drift_mm == pytest.approx(4.7 * 0.0025, abs=1e-12)

    # 210-5: Thin body wall (< 2.3 mm) honestly yields FAIL
    res_thin = _two_sleeve_stepped_result(span_mm=20.0, min_thickness_mm=2.1)
    b_thin = gs_step.evaluate_guide_result_sterilization_qc(
        res_thin,
        verified_resin_profile=_verified_resin(),
        verified_cycle=_verified_cycle(),
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=(0.0, 0.0, 1.0),
    )
    assert b_thin["upstream_status"] == "FAIL"
    assert b_thin["status"] == "FAIL"
    assert b_thin["passed"] is False
    assert b_thin["failure_reasons"] == ("GUIDE_WALL_TOO_THIN_FOR_STERILIZATION",)


@pytest.mark.parametrize("axis_mode", ["caller", "insertion", "mean_sleeve"])
def test_10_se3_1000mm_invariance_all_build_axis_modes(axis_mode):
    base_spec = SleeveSpec(3.0, 11.6, 8.0, 3.0)
    base_seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    p1_0 = np.array([-12.0, -3.0, 2.0], dtype=np.float64)
    p2_0 = np.array([15.0, 6.0, 5.0], dtype=np.float64)
    ax_0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    ba_0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _run_pose(tf: np.ndarray) -> Dict[str, Any]:
        rot, shift = tf[:3, :3], tf[:3, 3]
        p1 = tuple(float(x) for x in (rot @ p1_0 + shift))
        p2 = tuple(float(x) for x in (rot @ p2_0 + shift))
        ax = tuple(float(x) for x in (rot @ ax_0))
        ba = tuple(float(x) for x in (rot @ ba_0))
        res = _make_guide_result(
            [
                (ImplantPlan("std", 4.0, 10.0, p1, ax, "none"), base_spec, base_seat),
                (ImplantPlan("std", 4.0, 10.0, p2, ax, "none"), base_spec, base_seat),
            ],
            min_thickness_mm=2.5,
            insertion_direction=ax if axis_mode == "insertion" else None,
        )
        return gs_step.evaluate_guide_result_sterilization_qc(
            res,
            verified_resin_profile=_verified_resin(),
            verified_cycle=_verified_cycle(),
            resin_ifu_lot_verified=True,
            printer_calibration_verified=True,
            build_up_axis_lps=ba if axis_mode == "caller" else None,
        )

    ref = _run_pose(np.eye(4, dtype=np.float64))
    for tf in _se3_transforms_4():
        cur = _run_pose(tf)
        assert cur["status"] == ref["status"]
        assert cur["upstream_status"] == ref["upstream_status"]
        assert cur["failure_reasons"] == ref["failure_reasons"]
        assert cur["adapter_reasons"] == ref["adapter_reasons"]
        for key in (
            "max_arch_span_drift_mm_overall",
            "max_sleeve_bore_drift_mm_overall",
            "min_residual_intaglio_clearance_mm_overall",
            "max_residual_intaglio_clearance_mm_overall",
        ):
            assert abs(cur["diagnostics"][key] - ref["diagnostics"][key]) < 1e-10


def test_11_210_3_degenerate_mean_sleeve_axis_rejected():
    # Two antiparallel sleeves with no insertion metadata and no explicit build_up_axis_lps -> norm == 0 < 1e-6
    spec = SleeveSpec(3.0, 11.6, 8.0, 3.0)
    seat = SleeveSeatSpec(6.2, 3.2, "coronal", 3.0)
    res = _make_guide_result(
        [
            (ImplantPlan("std", 4.0, 10.0, (-10.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none"), spec, seat),
            (ImplantPlan("std", 4.0, 10.0, (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), "none"), spec, seat),
        ],
        insertion_direction=None,
    )
    with pytest.raises(gs_step.GuideSterilizationStepError, match="DEGENERATE_MEAN_SLEEVE_AXIS"):
        gs_step.evaluate_guide_result_sterilization_qc(res)


# ---------------------------------------------------------------------------
# 4. Rule 5 Clinical Honesty (X-4, X-5, 210-2, 210-3, 210-4) & Formatter Tamper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_flag", [1, 0, np.bool_(True), np.bool_(False), "true", None])
def test_12_x4_exact_bool_flags_enforced(bad_flag):
    res = _two_sleeve_stepped_result()
    with pytest.raises(gs_step.GuideSterilizationStepError, match="INVALID_FLAG_TYPE"):
        gs_step.evaluate_guide_result_sterilization_qc(res, resin_ifu_lot_verified=bad_flag)
    with pytest.raises(gs_step.GuideSterilizationStepError, match="INVALID_FLAG_TYPE"):
        gs_step.evaluate_guide_result_sterilization_qc(res, printer_calibration_verified=bad_flag)


def test_13_210_4_anti_forgery_requires_both_explicit_verified_specs():
    res = _two_sleeve_stepped_result()
    vr = _verified_resin()
    vc = _verified_cycle()

    # Either flag True without BOTH specs -> static EXPLICIT_VERIFIED_SPECS_REQUIRED
    for r_flag, p_flag in ((True, False), (False, True), (True, True)):
        for rp, cyc in ((None, None), (vr, None), (None, vc)):
            with pytest.raises(gs_step.GuideSterilizationStepError, match="EXPLICIT_VERIFIED_SPECS_REQUIRED"):
                gs_step.evaluate_guide_result_sterilization_qc(
                    res,
                    verified_resin_profile=rp,
                    verified_cycle=cyc,
                    resin_ifu_lot_verified=r_flag,
                    printer_calibration_verified=p_flag,
                    build_up_axis_lps=(0.0, 0.0, 1.0),
                )

    # Wrong types for verified specs rejected
    with pytest.raises(gs_step.GuideSterilizationStepError, match="INVALID_RESIN_PROFILE_TYPE"):
        gs_step.evaluate_guide_result_sterilization_qc(res, verified_resin_profile={"resin_code": "X"})
    with pytest.raises(gs_step.GuideSterilizationStepError, match="INVALID_CYCLE_TYPE"):
        gs_step.evaluate_guide_result_sterilization_qc(res, verified_cycle={"cycle_id": "X"})


def test_14_rule5_downgrades_single_anchor_build_axis_and_fail_preservation():
    vr = _verified_resin()
    vc = _verified_cycle()

    # 1) Default unverified 2-sleeve + assumed build axis -> UNKNOWN with 3 adapter reasons
    res2 = _two_sleeve_stepped_result()
    b_unv = gs_step.evaluate_guide_result_sterilization_qc(res2)
    assert b_unv["upstream_status"] == "PASS"
    assert b_unv["status"] == "UNKNOWN"
    assert b_unv["passed"] is False
    assert b_unv["adapter_reasons"] == (
        "RESIN_IFU_LOT_UNVERIFIED",
        "PRINTER_CALIBRATION_UNVERIFIED",
        "BUILD_AXIS_ASSUMED",
    )
    assert b_unv["failure_reasons"] == b_unv["adapter_reasons"]
    assert b_unv["caller_attested_resin_ifu_lot"] is False
    assert b_unv["caller_attested_printer_calibration"] is False
    assert b_unv["review_mode"] == "draft_ai"
    assert b_unv["requires_doctor_confirmation"] is True
    _assert_clean_status(gs_step.format_guide_sterilization_qc_status(b_unv))

    # 2) 210-2: Single sleeve with BOTH flags True + explicit specs + explicit build axis -> UNKNOWN!
    res1 = _single_sleeve_stepped_result()
    b_single = gs_step.evaluate_guide_result_sterilization_qc(
        res1,
        verified_resin_profile=vr,
        verified_cycle=vc,
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=(0.0, 0.0, 1.0),
    )
    assert b_single["upstream_status"] == "PASS"
    assert b_single["status"] == "UNKNOWN"
    assert b_single["passed"] is False
    assert b_single["failure_reasons"] == ("CROSS_ARCH_SPAN_SINGLE_ANCHOR",)
    assert b_single["adapter_reasons"] == ("CROSS_ARCH_SPAN_SINGLE_ANCHOR",)
    txt_single = gs_step.format_guide_sterilization_qc_status(b_single)
    _assert_clean_status(txt_single)
    assert "UNKNOWN (CROSS_ARCH_SPAN_SINGLE_ANCHOR)" in txt_single

    # 3) 210-3: 2 sleeves with BOTH flags True + explicit specs, but build_up_axis_lps=None -> UNKNOWN!
    b_axis = gs_step.evaluate_guide_result_sterilization_qc(
        res2,
        verified_resin_profile=vr,
        verified_cycle=vc,
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=None,
    )
    assert b_axis["upstream_status"] == "PASS"
    assert b_axis["status"] == "UNKNOWN"
    assert b_axis["passed"] is False
    assert b_axis["failure_reasons"] == ("BUILD_AXIS_ASSUMED",)
    assert b_axis["build_axis_assumed"] is True
    assert b_axis["build_axis_source"] == "neg_insertion_direction"
    txt_axis = gs_step.format_guide_sterilization_qc_status(b_axis)
    _assert_clean_status(txt_axis)
    assert "UNKNOWN (BUILD_AXIS_ASSUMED)" in txt_axis

    # 4) Full verified PASS keeps review_mode="draft_ai" and requires_doctor_confirmation=True (X-4!)
    b_pass = gs_step.evaluate_guide_result_sterilization_qc(
        res2,
        verified_resin_profile=_verified_resin(resin_code="BioMed Clear V1"),
        verified_cycle=_verified_cycle(cycle_id="Autoclave 121C"),
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=(0.0, 0.0, 1.0),
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["failure_reasons"] == ()
    assert b_pass["caller_attested_resin_ifu_lot"] is True
    assert b_pass["caller_attested_printer_calibration"] is True
    assert b_pass["review_mode"] == "draft_ai"
    assert b_pass["requires_doctor_confirmation"] is True
    txt_pass = gs_step.format_guide_sterilization_qc_status(b_pass)
    _assert_clean_status(txt_pass)
    assert ": PASS ·" in txt_pass

    # 5) X-5: Upstream FAIL preserved + adapter reasons appended in order, diag untouched
    res_fail = _single_sleeve_stepped_result(min_thickness_mm=1.8)
    b_fail = gs_step.evaluate_guide_result_sterilization_qc(res_fail)
    assert b_fail["diagnostics"]["status"] == "FAIL"
    assert b_fail["diagnostics"]["blocking_reasons"] == ["GUIDE_WALL_TOO_THIN_FOR_STERILIZATION"]
    assert b_fail["upstream_status"] == "FAIL"
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert b_fail["failure_reasons"] == (
        "GUIDE_WALL_TOO_THIN_FOR_STERILIZATION",
        "RESIN_IFU_LOT_UNVERIFIED",
        "PRINTER_CALIBRATION_UNVERIFIED",
        "CROSS_ARCH_SPAN_SINGLE_ANCHOR",
        "BUILD_AXIS_ASSUMED",
    )
    txt_fail = gs_step.format_guide_sterilization_qc_status(b_fail)
    _assert_clean_status(txt_fail)
    assert ": FAIL ·" in txt_fail


def test_15_formatter_reverification_blocks_tampering_zero_echo():
    res2 = _two_sleeve_stepped_result()
    b_unv = gs_step.evaluate_guide_result_sterilization_qc(res2)
    b_pass = gs_step.evaluate_guide_result_sterilization_qc(
        res2,
        verified_resin_profile=_verified_resin(),
        verified_cycle=_verified_cycle(),
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=(0.0, 0.0, 1.0),
    )

    assert "UNKNOWN (QC_UNAVAILABLE)" in gs_step.format_guide_sterilization_qc_status(None)
    assert "UNKNOWN (QC_UNAVAILABLE)" in gs_step.format_guide_sterilization_qc_status(b_pass, error_code="ERR")

    # Tamper 1: forge PASS on unverified bundle
    t1 = copy.deepcopy(b_unv)
    t1["status"] = "PASS"
    t1["passed"] = True
    t1["failure_reasons"] = ()
    t1["adapter_reasons"] = ()
    assert "UNKNOWN (QC_UNAVAILABLE)" in gs_step.format_guide_sterilization_qc_status(t1)

    # Tamper 2: alter review_mode or requires_doctor_confirmation
    t2 = copy.deepcopy(b_pass)
    t2["review_mode"] = "approved"
    assert "UNKNOWN (QC_UNAVAILABLE)" in gs_step.format_guide_sterilization_qc_status(t2)

    t3 = copy.deepcopy(b_pass)
    t3["requires_doctor_confirmation"] = False
    assert "UNKNOWN (QC_UNAVAILABLE)" in gs_step.format_guide_sterilization_qc_status(t3)

    # Tamper 3: poison disclaimer_vi with PHI/F06/calibrated canary
    for poisoned in (
        "SECRET_CANARY_210 850 HU",
        "SECRET_CANARY_210 calibrated",
        "SECRET_CANARY_210 chu trình hấp",
    ):
        t4 = copy.deepcopy(b_pass)
        t4["disclaimer_vi"] = poisoned
        out = gs_step.format_guide_sterilization_qc_status(t4)
        assert "UNKNOWN (QC_UNAVAILABLE)" in out
        assert "SECRET_CANARY_210" not in out

    # Tamper 4: forge PASS on drill-stop bundle
    b_ds = gs_step.evaluate_guide_result_sterilization_qc(_single_sleeve_stepped_result(drill_stop_in_md=True))
    t5 = copy.deepcopy(b_ds)
    t5["status"] = "PASS"
    t5["passed"] = True
    assert "UNKNOWN (QC_UNAVAILABLE)" in gs_step.format_guide_sterilization_qc_status(t5)

    # All 5 sterilization methods format cleanly
    for method, peak in (
        ("steam_121c", 121.0),
        ("steam_134c", 134.0),
        ("cold_chemical", 25.0),
        ("h2o2_plasma", 50.0),
        ("eto_gas", 55.0),
    ):
        vr_m = _verified_resin(allowed_methods=(method,), max_certified_temp_c=135.0)
        vc_m = _verified_cycle(cycle_id=f"CYC_{method.upper()}", method=method, peak_temp_c=peak)
        bm = gs_step.evaluate_guide_result_sterilization_qc(
            res2,
            verified_resin_profile=vr_m,
            verified_cycle=vc_m,
            resin_ifu_lot_verified=True,
            printer_calibration_verified=True,
            build_up_axis_lps=(0.0, 0.0, 1.0),
        )
        _assert_clean_status(gs_step.format_guide_sterilization_qc_status(bm))


# ---------------------------------------------------------------------------
# 5. Python 3.9 AST, Zero re / Slicer Hygiene (X-6), Standalone Load & Patching
# ---------------------------------------------------------------------------


def test_16_py39_ast_zero_re_standalone_load_and_monkeypatch_resilience(monkeypatch):
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_sterilization_step.py"
    src = step_path.read_text(encoding="utf-8")

    # X-6 & Carbon §2.1 substring locks
    assert "import re" not in src
    assert "re.compile" not in src
    assert ("ce" + "ph" + "vn") not in src.lower()
    assert "calibrated" not in src.lower()
    assert "re" not in gs_step.__dict__

    # Py3.9 AST parse of both logic file and this test file
    tree = ast.parse(src, filename=str(step_path), feature_version=(3, 9))
    ast.parse(Path(__file__).read_text(encoding="utf-8"), filename=__file__, feature_version=(3, 9))

    # Zero duplicate top-level names (excluding __all__ extension)
    seen_top = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert node.name not in seen_top, f"Duplicate top-level def: {node.name}"
            seen_top.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id != "__all__":
                    assert t.id not in seen_top, f"Duplicate top-level assign: {t.id}"
                    seen_top.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assert node.target.id not in seen_top, f"Duplicate top-level annassign: {node.target.id}"
            seen_top.add(node.target.id)

    # Import hygiene: zero relative imports, zero re*, zero Slicer/VTK/Qt
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imported.add(root)
                assert not root.startswith("re")
                if alias.asname:
                    assert not alias.asname.startswith("re")
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            if node.module:
                root = node.module.split(".")[0]
                imported.add(root)
                assert not root.startswith("re")
            for alias in node.names:
                assert not alias.name.startswith("re")
                if alias.asname:
                    assert not alias.asname.startswith("re")
    assert imported.isdisjoint({"re", "slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"})

    # Unregistered standalone importlib load (NO sys.modules[...] registration!)
    unreg_name = "_standalone_gs_step_210_unregistered"
    assert unreg_name not in sys.modules
    spec = importlib.util.spec_from_file_location(unreg_name, step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert unreg_name not in sys.modules
    assert "re" not in mod.__dict__
    loaded = mod.load_guide_sterilization_qc_preset()
    loaded_again = mod.load_guide_sterilization_qc_preset()
    assert loaded.preset_source == "ivn_estimated_no_bsr_formula"
    assert loaded == loaded_again
    assert hash(loaded) == hash(loaded_again)
    assert "GuideSterilizationQCPreset(" in repr(loaded)
    assert not hasattr(loaded, "__dict__")
    with pytest.raises(AttributeError):
        loaded.preset_id = "mutated"
    with pytest.raises(AttributeError):
        del loaded.preset_id
    for exp_name in (
        "DEFAULT_GUIDE_STERILIZATION_QC_PRESET",
        "GuideSterilizationQCPreset",
        "load_guide_sterilization_qc_preset",
        "evaluate_guide_result_sterilization_qc",
        "format_guide_sterilization_qc_status",
    ):
        assert exp_name in mod.__all__
        assert hasattr(mod, exp_name)

    # Post-import monkeypatch resilience
    import ivn.guide_sterilization_qc as steril_mod
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(steril_mod, "evaluate_guide_sterilization_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")

    res2 = _two_sleeve_stepped_result()
    b = gs_step.evaluate_guide_result_sterilization_qc(
        res2,
        verified_resin_profile=_verified_resin(),
        verified_cycle=_verified_cycle(),
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=(0.0, 0.0, 1.0),
    )
    assert b["status"] == "PASS"
    with pytest.raises(gs_step.GuideSterilizationStepError):
        gs_step.evaluate_guide_result_sterilization_qc(res2, case_tag="850 HU")


# ---------------------------------------------------------------------------
# 6. Genuine run_guide_pipeline & Real Clinical Demo Bundles (real_lower/upper)
# ---------------------------------------------------------------------------


def test_17_genuine_run_guide_pipeline_integration(tmp_path):
    """End-to-end check on a genuine voxel-derived GuidePipelineResult from run_guide_pipeline."""
    v, f = box((3.0, 3.0, 4.0))
    v[:, 2] += 4.0
    cap = np.all(v[f, 2] == 8.0, axis=1)
    cp = tmp_path / "ios_close.json"
    src = json.loads(default_preset_path().read_text(encoding="utf-8"))
    src["min_component_faces"] = 0
    cp.write_text(json.dumps(src), encoding="utf-8")
    gp_p = tmp_path / "guide_preset.json"
    geom = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
    for k, val in (("guide.thickness_mm", 2.5), ("guide.offset_mm", 0.4)):
        geom["values"][k].update(value=val, source="test_v2_210 box integration")
    gp_p.write_text(json.dumps(geom), encoding="utf-8")

    rim = np.array([[-6.5, -6.5, 0.0], [6.5, -6.5, 0.0], [6.5, 6.5, 0.0], [-6.5, 6.5, 0.0]])
    imp = ImplantPlan("standard", 4.0, 10.0, (9.5, 0.0, 2.0), (0.0, 0.0, 1.0), "none")
    slv = SleeveInput(imp, SleeveSpec(3.0, 11.6, 8.0, 1.0), SleeveSeatSpec(6.2, 3.2, "coronal", 3.0))
    res = run_guide_pipeline(
        v,
        f[~cap],
        footprint_points_lps=rim,
        sleeves=(slv,),
        windows=(),
        settings=GuidePipelineSettings("upper", 0.0, 0.001, 0.35, 1e-6, 1.0),
        insertion_direction=(0.0, 0.0, 1.0),
        guide_preset_path=gp_p,
        ios_close_preset_path=cp,
        output_dir=tmp_path / "guide_out",
    )

    md_before = copy.deepcopy(res.metadata)
    b = gs_step.evaluate_guide_result_sterilization_qc(res, case_tag="pipe_box_210")
    assert res.metadata == md_before
    assert b["n_sleeves"] == 1
    assert b["site_ids"] == ("SLV-01",)
    assert b["review_mode"] == "draft_ai"
    assert b["requires_doctor_confirmation"] is True
    # 210-5: honest wall reporting — grid-measured min_thickness_mm < 2.30 yields honest FAIL.
    min_t = float(res.metadata["min_thickness_mm"])
    assert b["min_guide_wall_thickness_mm"] == pytest.approx(min(min_t, 2.7), abs=1e-12)
    if min_t < 2.30:
        assert b["status"] == "FAIL"
        assert "GUIDE_WALL_TOO_THIN_FOR_STERILIZATION" in b["failure_reasons"]
    else:
        assert b["status"] == "UNKNOWN"
    _assert_clean_status(gs_step.format_guide_sterilization_qc_status(b))


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_18_real_clinical_bundles_lower_and_upper(case_key):
    try:
        bundle = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")

    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    reg_preset = reg_step.load_registration_preset()
    teeth, _, _ = reg_step.teeth_target_from_bundle(bundle, reg_preset)
    assert teeth.ndim == 2 and teeth.shape[1] == 3 and len(teeth) > 100

    prm = default_arch_site_params()
    up = occlusal_axis(teeth, jaw)
    site = find_arch_site(teeth, prm, up)
    bone = bundle.masks["mandible" if jaw == "lower" else "maxilla_skull"]
    crest = bone_crest_height(
        np.asarray(getattr(bone, "data", bone)).astype(bool),
        bundle.volume_affine_lps,
        site,
        prm.bone_window_mm,
    )
    occ_h = crest + 6.0
    slv_primary = research_sleeve_input(site, crest, occ_h, prm)

    # Derive a second contralateral anchor on the real CBCT_LPS teeth arch for bilateral span QC
    u_up = up / np.linalg.norm(up)
    q_x = np.quantile(teeth[:, 0], [0.20, 0.80])
    c_primary = np.asarray(slv_primary.plan.platform_lps, dtype=np.float64)
    cand_a = teeth[int(np.argmin(np.abs(teeth[:, 0] - q_x[0])))]
    cand_b = teeth[int(np.argmin(np.abs(teeth[:, 0] - q_x[1])))]
    contra_pt = cand_a if np.linalg.norm(cand_a - c_primary) >= np.linalg.norm(cand_b - c_primary) else cand_b
    # Clamp bilateral span to 24 mm along arch direction for realistic 2-unit partial guide test
    vec = contra_pt - c_primary
    vec_perp = vec - float(vec @ u_up) * u_up
    span_dir = vec_perp / np.linalg.norm(vec_perp)
    p_contra = tuple(float(x) for x in (c_primary + 24.0 * span_dir))
    plan_contra = dataclasses.replace(slv_primary.plan, platform_lps=p_contra)

    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-steril-210", kind="guide_mesh", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    # 1) Single-sleeve real-arch stepped-seat guide (production research_sleeve_input) -> UNKNOWN
    res_single = _make_guide_result(
        [(slv_primary.plan, slv_primary.sleeve, slv_primary.seat)],
        thickness_mm=3.2,
        min_thickness_mm=2.6,
        offset_mm=0.20,
        insertion_direction=tuple(float(x) for x in (-u_up)),
        canary_metadata=True,
    )
    md_s_before = copy.deepcopy(res_single.metadata)
    b_s = gs_step.evaluate_guide_result_sterilization_qc(
        res_single,
        case_tag=f"steril-{case_key}",
        review_graph=rg,
    )
    assert res_single.metadata == md_s_before
    assert (rg.a, rg.log) == snap
    assert b_s["status"] == "UNKNOWN"
    assert b_s["passed"] is False
    assert "CROSS_ARCH_SPAN_SINGLE_ANCHOR" in b_s["failure_reasons"]
    assert "BUILD_AXIS_ASSUMED" in b_s["failure_reasons"]
    _assert_clean_status(gs_step.format_guide_sterilization_qc_status(b_s))

    # 2) Two-sleeve bilateral real-arch guide with explicit verified specs & build axis -> PASS
    res_bilat = _make_guide_result(
        [
            (slv_primary.plan, slv_primary.sleeve, slv_primary.seat),
            (plan_contra, slv_primary.sleeve, slv_primary.seat),
        ],
        thickness_mm=3.2,
        min_thickness_mm=2.6,
        offset_mm=0.20,
        insertion_direction=tuple(float(x) for x in (-u_up)),
    )
    b_pass = gs_step.evaluate_guide_result_sterilization_qc(
        res_bilat,
        verified_resin_profile=_verified_resin(),
        verified_cycle=_verified_cycle(),
        resin_ifu_lot_verified=True,
        printer_calibration_verified=True,
        build_up_axis_lps=tuple(float(x) for x in u_up),
        case_tag=f"steril-{case_key}-bilat",
        review_graph=rg,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["review_mode"] == "draft_ai"
    assert b_pass["requires_doctor_confirmation"] is True
    assert b_pass["diagnostics"]["max_arch_span_drift_mm_overall"] == pytest.approx(24.0 * 0.0015, abs=1e-9)
    assert (rg.a, rg.log) == snap
    txt_pass = gs_step.format_guide_sterilization_qc_status(b_pass)
    _assert_clean_status(txt_pass)
    assert ": PASS ·" in txt_pass

    # 3) Honest wall FAIL on real-arch guide when measured min_thickness_mm < 2.30 (210-5)
    res_thin = _make_guide_result(
        [(slv_primary.plan, slv_primary.sleeve, slv_primary.seat)],
        thickness_mm=3.2,
        min_thickness_mm=2.05,
        offset_mm=0.20,
        insertion_direction=tuple(float(x) for x in (-u_up)),
    )
    b_fail = gs_step.evaluate_guide_result_sterilization_qc(
        res_thin,
        case_tag=f"steril-{case_key}-thin",
    )
    assert b_fail["status"] == "FAIL"
    assert "GUIDE_WALL_TOO_THIN_FOR_STERILIZATION" in b_fail["failure_reasons"]
    _assert_clean_status(gs_step.format_guide_sterilization_qc_status(b_fail))

    # 4) Drill-stop real-arch guide -> non-raising UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)
    res_ds = _make_guide_result(
        [(slv_primary.plan, slv_primary.sleeve, slv_primary.seat)],
        thickness_mm=3.2,
        min_thickness_mm=2.05,
        offset_mm=0.20,
        insertion_direction=tuple(float(x) for x in (-u_up)),
        drill_stop_in_md=True,
    )
    b_ds = gs_step.evaluate_guide_result_sterilization_qc(res_ds, case_tag=f"steril-{case_key}-ds")
    assert b_ds["status"] == "UNKNOWN"
    assert b_ds["failure_reasons"] == ("DRILL_STOP_HOUSING_NOT_MODELED",)
    _assert_clean_status(gs_step.format_guide_sterilization_qc_status(b_ds))
