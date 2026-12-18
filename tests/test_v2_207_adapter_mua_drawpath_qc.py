"""Wave 26 Slice 2 (#207): Contract & hardening tests for MUA draw-path QC adapter."""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, List, Sequence, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = str(_REPO_ROOT / "slicer" / "ImplantVN")
if _SLICER_PKG not in sys.path:
    sys.path.insert(0, _SLICER_PKG)

from ivn.decision.model import ImplantPlan
from ivn.mua_drawpath_qc import MuaDrawPathError
from ivn.phi_f06_guard import validate_clean_identifier
from ivn.review import Artifact, ReviewGraph
from ImplantVNLib.logic import mua_drawpath_step as mua_step
from ImplantVNLib.logic import real_sample, reg_step
from ImplantVNLib.logic.implant_edit import EditPose


def _make_pose(
    platform_lps: Tuple[float, float, float],
    axis_lps: Tuple[float, float, float] = (0.0, 0.0, -1.0),
) -> EditPose:
    return EditPose(platform_lps=platform_lps, axis_lps=axis_lps, diameter_mm=4.0, length_mm=10.0)


def _allon4_mandible_parallel_sites() -> List[Tuple[int, EditPose]]:
    """Mandible All-on-4 poses with EditPose.axis_lps pointing platform -> apex (-Z)."""
    return [
        (45, _make_pose((-18.0, 4.0, 0.0), (0.0, 0.0, -1.0))),
        (42, _make_pose((-8.0, -14.0, 0.0), (0.0, 0.0, -1.0))),
        (32, _make_pose((8.0, -14.0, 0.0), (0.0, 0.0, -1.0))),
        (35, _make_pose((18.0, 4.0, 0.0), (0.0, 0.0, -1.0))),
    ]


def _allon4_mandible_tilted_posterior_sites() -> List[Tuple[int, EditPose]]:
    """Mandible All-on-4 with 30-deg posteriorly tilted distal implants (platform -> apex)."""
    s30 = math.sin(math.radians(30.0))
    c30 = math.cos(math.radians(30.0))
    # Coronal vector = (0, +s30, +c30) => platform->apex EditPose.axis_lps = (0, -s30, -c30).
    return [
        (45, _make_pose((-18.0, 4.0, 0.0), (0.0, -s30, -c30))),
        (42, _make_pose((-8.0, -14.0, 0.0), (0.0, 0.0, -1.0))),
        (32, _make_pose((8.0, -14.0, 0.0), (0.0, 0.0, -1.0))),
        (35, _make_pose((18.0, 4.0, 0.0), (0.0, -s30, -c30))),
    ]


def _assert_clean_status(text: str, *, expected_lines: int = 3) -> None:
    lines = text.splitlines()
    assert len(lines) == expected_lines, f"Expected {expected_lines} lines, got {len(lines)}: {text!r}"
    for line in lines:
        assert "/" not in line
        assert "\\" not in line
        assert "\u00b5" not in line
        assert "\u03bc" not in line
        validate_clean_identifier(
            line,
            field_name="status_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )


def _base_preset_dict() -> dict:
    return json.loads(mua_step.DEFAULT_MUA_DRAWPATH_QC_PRESET.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Preset Loader & Security Hardening
# ---------------------------------------------------------------------------


def test_default_preset_load_and_disclaimer_hygiene() -> None:
    preset = mua_step.load_mua_drawpath_qc_preset()
    assert preset.schema_version == 1
    assert preset.preset_id == "mua_drawpath_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.assumed_mua_nominal_angle_deg == 0.0
    assert preset.assumed_mua_collar_height_mm == 2.0
    assert preset.mua_platform_radius_mm == 2.4
    assert preset.prosthetic_screw_head_radius_mm == 1.2
    assert preset.driver_access_length_mm == 15.0
    assert preset.thresholds.max_site_divergence_from_draw_path_deg == 20.0
    assert preset.thresholds.max_pairwise_mua_divergence_deg == 40.0
    assert preset.thresholds.min_inter_mua_edge_clearance_mm == 1.5
    assert preset.thresholds.min_screw_driver_clearance_mm == 1.0
    assert preset.thresholds.max_platform_plane_step_mm == 4.0
    assert preset.thresholds.min_arch_span_mm == 15.0
    assert "/" not in preset.disclaimer_vi and "\\" not in preset.disclaimer_vi
    assert "\u00b5" not in preset.disclaimer_vi and "\u03bc" not in preset.disclaimer_vi
    validate_clean_identifier(
        preset.disclaimer_vi,
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )


class _BytesPathLike:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __fspath__(self) -> bytes:
        return self._payload


class _EmptyStrPathLike:
    def __fspath__(self) -> str:
        return "   "


@pytest.mark.parametrize(
    "case_kind,expected_code",
    [
        ("empty_str", "EMPTY_PRESET_PATH"),
        ("space_str", "EMPTY_PRESET_PATH"),
        ("empty_pathlike", "EMPTY_PRESET_PATH"),
        ("raw_bytes", "INVALID_PRESET_PATH"),
        ("bytes_pathlike", "INVALID_PRESET_PATH"),
        ("int_path", "INVALID_PRESET_PATH"),
        ("directory", "NOT_REGULAR_FILE"),
        ("leaf_symlink", "SYMLINK_PATH_REJECTED"),
        ("parent_symlink", "SYMLINK_PATH_REJECTED"),
        ("relative_symlink", "SYMLINK_PATH_REJECTED"),
        ("too_large", "PRESET_FILE_TOO_LARGE"),
        ("invalid_utf8", "INVALID_UTF8"),
        ("missing_file", "UNREADABLE_PRESET_FILE"),
    ],
)
def test_preset_loader_filesystem_and_path_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_kind: str, expected_code: str
) -> None:
    secret_marker = "SECRET_PATIENT_DO_NOT_ECHO_9981"
    real_file = tmp_path / f"{secret_marker}_valid.json"
    real_file.write_text(json.dumps(_base_preset_dict()), encoding="utf-8")

    bad_input: Any
    if case_kind == "empty_str":
        bad_input = ""
    elif case_kind == "space_str":
        bad_input = "   \t "
    elif case_kind == "empty_pathlike":
        bad_input = _EmptyStrPathLike()
    elif case_kind == "raw_bytes":
        bad_input = str(real_file).encode("utf-8")
    elif case_kind == "bytes_pathlike":
        bad_input = _BytesPathLike(str(real_file).encode("utf-8"))
    elif case_kind == "int_path":
        bad_input = 12345
    elif case_kind == "directory":
        d = tmp_path / f"{secret_marker}_dir"
        d.mkdir()
        bad_input = d
    elif case_kind == "leaf_symlink":
        link = tmp_path / f"{secret_marker}_leaf.json"
        link.symlink_to(real_file)
        bad_input = link
    elif case_kind == "parent_symlink":
        real_dir = tmp_path / "real_sub"
        real_dir.mkdir()
        inner = real_dir / "preset.json"
        inner.write_text(json.dumps(_base_preset_dict()), encoding="utf-8")
        sym_dir = tmp_path / f"{secret_marker}_symdir"
        sym_dir.symlink_to(real_dir)
        bad_input = sym_dir / "preset.json"
    elif case_kind == "relative_symlink":
        monkeypatch.chdir(tmp_path)
        rel_link = Path(f"{secret_marker}_rel.json")
        rel_link.symlink_to(real_file)
        bad_input = rel_link
    elif case_kind == "too_large":
        big = tmp_path / f"{secret_marker}_big.json"
        big.write_bytes(b" " * 65537)
        bad_input = big
    elif case_kind == "invalid_utf8":
        bad_utf8 = tmp_path / f"{secret_marker}_bad.json"
        bad_utf8.write_bytes(b"\xff\xfe\xfd")
        bad_input = bad_utf8
    elif case_kind == "missing_file":
        bad_input = tmp_path / f"{secret_marker}_missing.json"
    else:
        raise AssertionError(case_kind)

    with pytest.raises(mua_step.MuaDrawPathStepError) as exc_info:
        mua_step.load_mua_drawpath_qc_preset(bad_input)
    assert expected_code in str(exc_info.value)
    assert secret_marker not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_preset_loader_toctou_inode_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "preset.json"
    p.write_text(json.dumps(_base_preset_dict()), encoding="utf-8")
    real_fstat = os.fstat

    def _spoof_fstat(fd: int) -> Any:
        st = real_fstat(fd)
        return SimpleNamespace(st_mode=st.st_mode, st_size=st.st_size, st_dev=st.st_dev, st_ino=st.st_ino + 999999)

    monkeypatch.setattr(mua_step._a207_os, "fstat", _spoof_fstat)
    with pytest.raises(mua_step.MuaDrawPathStepError, match="INVALID_FILE_DESCRIPTOR") as exc_info:
        mua_step.load_mua_drawpath_qc_preset(p)
    assert exc_info.value.__cause__ is None


@pytest.mark.parametrize(
    "mutator,expected_code",
    [
        ("nan_const", "NON_FINITE_JSON_CONSTANT"),
        ("inf_const", "NON_FINITE_JSON_CONSTANT"),
        ("dup_key", "DUPLICATE_JSON_KEY"),
        ("neg_zero", "NEGATIVE_ZERO_REJECTED"),
        ("bool_param", "INVALID_NUMERIC_PARAMETER"),
        ("extra_top", "INVALID_TOP_LEVEL_KEYS"),
        ("missing_top", "INVALID_TOP_LEVEL_KEYS"),
        ("extra_assump", "INVALID_ASSUMPTIONS_SECTION"),
        ("missing_param", "INVALID_PARAMETERS_SECTION"),
        ("nonzero_assumed_angle", "ASSUMED_MUA_ANGLE_MUST_BE_ZERO"),
        ("zero_assumed_collar", "NON_POSITIVE_OR_BELOW_MIN"),
        ("huge_assumed_collar", "PARAMETER_OUT_OF_RANGE"),
        ("screw_ge_plat", "SCREW_HEAD_RADIUS_NOT_LESS_THAN_PLATFORM"),
        ("confirm_false", "CONFIRMATION_MUST_BE_TRUE"),
        ("bad_frame", "FRAME_MUST_BE_CBCT_LPS"),
        ("bad_source", "INVALID_PRESET_SOURCE"),
    ],
)
def test_preset_loader_json_and_schema_hardening(tmp_path: Path, mutator: str, expected_code: str) -> None:
    p = tmp_path / "bad_schema.json"
    if mutator == "nan_const":
        text = json.dumps(_base_preset_dict()).replace('"driver_access_length_mm": 15.0', '"driver_access_length_mm": NaN', 1)
    elif mutator == "inf_const":
        text = json.dumps(_base_preset_dict()).replace('"driver_access_length_mm": 15.0', '"driver_access_length_mm": Infinity', 1)
    elif mutator == "dup_key":
        text = '{"schema_version": 1, "schema_version": 1}'
    elif mutator == "neg_zero":
        text = json.dumps(_base_preset_dict()).replace('"assumed_mua_nominal_angle_deg": 0.0', '"assumed_mua_nominal_angle_deg": -0.0')
    else:
        data = _base_preset_dict()
        if mutator == "bool_param":
            data["parameters"]["min_arch_span_mm"] = True
        elif mutator == "extra_top":
            data["extra_key"] = 1
        elif mutator == "missing_top":
            del data["units"]
        elif mutator == "extra_assump":
            data["assumptions"]["extra"] = 1.0
        elif mutator == "missing_param":
            del data["parameters"]["min_arch_span_mm"]
        elif mutator == "nonzero_assumed_angle":
            data["assumptions"]["assumed_mua_nominal_angle_deg"] = 17.0
        elif mutator == "zero_assumed_collar":
            data["assumptions"]["assumed_mua_collar_height_mm"] = 0.0
        elif mutator == "huge_assumed_collar":
            data["assumptions"]["assumed_mua_collar_height_mm"] = 12.0
        elif mutator == "screw_ge_plat":
            data["assumptions"]["prosthetic_screw_head_radius_mm"] = 2.4
        elif mutator == "confirm_false":
            data["requires_doctor_confirmation"] = False
        elif mutator == "bad_frame":
            data["frame"] = "RAS"
        elif mutator == "bad_source":
            data["preset_source"] = "vendor_magic"
        text = json.dumps(data)
    p.write_text(text, encoding="utf-8")

    with pytest.raises(mua_step.MuaDrawPathStepError) as exc_info:
        mua_step.load_mua_drawpath_qc_preset(p)
    assert expected_code in str(exc_info.value)
    assert exc_info.value.__cause__ is None


@pytest.mark.parametrize(
    "bad_token",
    [
        "cort",
        "density",
        "mineral",
        "bmd",
        "calibrated",
        "mật độ",
        "hounsfield",
        "misch",
        "lekholm",
        "zarb",
        "850 HU",
        "500 GV",
        "D2",
        "a/b",
        "a\\b",
        "50 \u00b5m",
        "50 \u03bcm",
    ],
)
def test_preset_loader_rejects_f06_and_forbidden_chars_in_disclaimer(tmp_path: Path, bad_token: str) -> None:
    data = _base_preset_dict()
    data["disclaimer_vi"] = f"ESTIMATED — Kiểm tra MUA với {bad_token} cần bác sĩ xác nhận."
    p = tmp_path / "bad_disc.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(mua_step.MuaDrawPathStepError, match="DISCLAIMER_POLICY_REJECTED") as exc_info:
        mua_step.load_mua_drawpath_qc_preset(p)
    assert bad_token not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# 2. Rule 5 Clinical Honesty Matrix (207-1, 207-2, X-5) & Formatter
# ---------------------------------------------------------------------------


def test_rule5_matrix_unmeasured_partial_measured_and_fail_disclosure() -> None:
    sites = _allon4_mandible_parallel_sites()

    # 1) Both omitted -> engine PASS downgraded to UNKNOWN with both reasons in fixed order
    b_unm = mua_step.evaluate_multi_implant_mua_drawpath_qc(sites)
    assert b_unm["diagnostics"]["status"] == "PASS"
    assert b_unm["status"] == "UNKNOWN"
    assert b_unm["passed"] is False
    assert b_unm["adapter_reasons"] == ("MUA_COLLAR_HEIGHT_UNMEASURED", "MUA_SITE_ANGLES_UNCONFIRMED")
    assert b_unm["failure_reasons"] == ("MUA_COLLAR_HEIGHT_UNMEASURED", "MUA_SITE_ANGLES_UNCONFIRMED")
    txt_unm = mua_step.format_mua_drawpath_qc_status(b_unm)
    _assert_clean_status(txt_unm)
    assert "UNKNOWN (MUA_COLLAR_HEIGHT_UNMEASURED, MUA_SITE_ANGLES_UNCONFIRMED)" in txt_unm

    # 2) Partial: only collar heights measured -> UNKNOWN (MUA_SITE_ANGLES_UNCONFIRMED)
    b_only_h = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        sites, measured_collar_heights_mm={45: 2.0, 42: 2.0, 32: 2.0, 35: 2.0}
    )
    assert b_only_h["status"] == "UNKNOWN"
    assert b_only_h["passed"] is False
    assert b_only_h["adapter_reasons"] == ("MUA_SITE_ANGLES_UNCONFIRMED",)
    assert b_only_h["failure_reasons"] == ("MUA_SITE_ANGLES_UNCONFIRMED",)
    _assert_clean_status(mua_step.format_mua_drawpath_qc_status(b_only_h))

    # 3) Partial: explicit all-0.0 angles confirmed (207-1) clears MUA_SITE_ANGLES_UNCONFIRMED
    b_only_a = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        sites, site_mua_angles_deg=[0.0, 0.0, 0.0, 0.0]
    )
    assert b_only_a["status"] == "UNKNOWN"
    assert b_only_a["passed"] is False
    assert b_only_a["site_angles_confirmed"] is True
    assert b_only_a["adapter_reasons"] == ("MUA_COLLAR_HEIGHT_UNMEASURED",)
    assert b_only_a["failure_reasons"] == ("MUA_COLLAR_HEIGHT_UNMEASURED",)
    _assert_clean_status(mua_step.format_mua_drawpath_qc_status(b_only_a))

    # 4) Same poses with measured collar heights + confirmed all-0.0 angles -> PASS (207-2)
    b_pass = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        sites,
        measured_collar_heights_mm={45: 2.0, 42: 2.0, 32: 2.0, 35: 2.0},
        site_mua_angles_deg={45: 0.0, 42: 0.0, 32: 0.0, 35: 0.0},
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["adapter_reasons"] == ()
    assert b_pass["failure_reasons"] == ()
    txt_pass = mua_step.format_mua_drawpath_qc_status(b_pass)
    _assert_clean_status(txt_pass)
    assert ": PASS ·" in txt_pass

    # 5) Engine FAIL with unmeasured assumptions -> stays FAIL + preserves upstream reasons + X-5 line3 disclosure
    crowded_sites = [
        (45, _make_pose((-2.0, 0.0, 0.0), (0.0, 0.0, -1.0))),
        (35, _make_pose((2.0, 0.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    b_fail_unm = mua_step.evaluate_multi_implant_mua_drawpath_qc(crowded_sites)
    assert b_fail_unm["status"] == "FAIL"
    assert b_fail_unm["passed"] is False
    assert "MUA_PLATFORM_COLLISION_OR_CROWDING" in b_fail_unm["failure_reasons"]
    assert "ARCH_SPAN_INSUFFICIENT" in b_fail_unm["failure_reasons"]
    assert b_fail_unm["adapter_reasons"] == ("MUA_COLLAR_HEIGHT_UNMEASURED", "MUA_SITE_ANGLES_UNCONFIRMED")
    txt_fail_unm = mua_step.format_mua_drawpath_qc_status(b_fail_unm)
    _assert_clean_status(txt_fail_unm)
    assert ": FAIL ·" in txt_fail_unm
    assert "FAIL tính trên giá trị giả định" in txt_fail_unm.splitlines()[2]
    assert "MUA_COLLAR_HEIGHT_UNMEASURED" in txt_fail_unm.splitlines()[2]
    assert "MUA_SITE_ANGLES_UNCONFIRMED" in txt_fail_unm.splitlines()[2]

    # 6) Engine FAIL with all measured inputs -> stays FAIL, empty adapter_reasons, normal line3 prefix
    b_fail_meas = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        crowded_sites,
        measured_collar_heights_mm=[2.5, 2.5],
        site_mua_angles_deg=[0.0, 0.0],
    )
    assert b_fail_meas["status"] == "FAIL"
    assert b_fail_meas["adapter_reasons"] == ()
    txt_fail_meas = mua_step.format_mua_drawpath_qc_status(b_fail_meas)
    _assert_clean_status(txt_fail_meas)
    assert "FAIL tính trên giá trị giả định" not in txt_fail_meas


def test_single_site_returns_fail_insufficient_sites_with_clean_status() -> None:
    b_one = mua_step.evaluate_multi_implant_mua_drawpath_qc([(42, _make_pose((0.0, 0.0, 0.0), (0.0, 0.0, -1.0)))])
    assert b_one["status"] == "FAIL"
    assert b_one["passed"] is False
    assert b_one["failure_reasons"] == ("INSUFFICIENT_MUA_SITES",)
    assert b_one["adapter_reasons"] == ("MUA_COLLAR_HEIGHT_UNMEASURED", "MUA_SITE_ANGLES_UNCONFIRMED")
    txt = mua_step.format_mua_drawpath_qc_status(b_one)
    _assert_clean_status(txt)
    assert "INSUFFICIENT_MUA_SITES" in txt
    assert "FAIL tính trên giá trị giả định" in txt.splitlines()[2]


# ---------------------------------------------------------------------------
# 3. Geometry: Axis Sign Flip, Rodrigues MUA Correction, Collar/Azimuth & FDI Sort
# ---------------------------------------------------------------------------


def test_axis_sign_flip_and_angled_mua_rodrigues_correction() -> None:
    # Mandible: platform->apex (-Z) negated to coronal (+Z); q_mua = p_imp + h*(0,0,+1)
    mand_sites = _allon4_mandible_tilted_posterior_sites()
    b_mand = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        mand_sites,
        measured_collar_heights_mm={45: 3.0, 42: 2.0, 32: 2.0, 35: 3.0},
        site_mua_angles_deg={45: 30.0, 42: 0.0, 32: 0.0, 35: 30.0},
        site_mua_azimuth_dirs_lps={45: (0.0, 0.0, 1.0), 35: (0.0, 0.0, 1.0)},
    )
    assert b_mand["status"] == "PASS"
    assert b_mand["qc"].optimal_draw_path_lps == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)
    assert b_mand["qc"].max_site_divergence_deg < 1e-12
    # Ordered right-to-left: 45 (h=3.0), 42 (h=2.0), 32 (h=2.0), 35 (h=3.0); z = +3, +2, +2, +3 -> step = 1.0 mm
    assert b_mand["qc"].mua_platforms_lps[0][2] == pytest.approx(3.0, abs=1e-12)
    assert b_mand["qc"].mua_platforms_lps[1][2] == pytest.approx(2.0, abs=1e-12)
    assert b_mand["qc"].platform_plane_step_mm == pytest.approx(1.0, abs=1e-12)

    # Maxilla: platform->apex (+Z) negated to coronal (-Z); q_mua shifts -h in Z
    max_sites = [
        (15, _make_pose((-18.0, 4.0, 10.0), (0.0, 0.0, 1.0))),
        (25, _make_pose((18.0, 4.0, 10.0), (0.0, 0.0, 1.0))),
    ]
    b_max = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        max_sites,
        measured_collar_heights_mm=[2.5, 2.5],
        site_mua_angles_deg=[0.0, 0.0],
    )
    assert b_max["status"] == "PASS"
    assert b_max["qc"].optimal_draw_path_lps == pytest.approx((0.0, 0.0, -1.0), abs=1e-12)
    assert b_max["qc"].mua_platforms_lps[0][2] == pytest.approx(7.5, abs=1e-12)


@pytest.mark.parametrize(
    "bad_heights,expected_code",
    [
        ([0.0, 2.0, 2.0, 2.0], "OUT_OF_RANGE"),
        ([-1.0, 2.0, 2.0, 2.0], "OUT_OF_RANGE"),
        ([10.01, 2.0, 2.0, 2.0], "OUT_OF_RANGE"),
        ([True, 2.0, 2.0, 2.0], "INVALID_NUMERIC_TYPE"),
        ([np.bool_(True), 2.0, 2.0, 2.0], "INVALID_NUMERIC_TYPE"),
        ([float("nan"), 2.0, 2.0, 2.0], "NON_FINITE_NUMBER"),
        ([2.0, 2.0], "LENGTH_MISMATCH"),
        ({45: 2.0, 42: 2.0, 32: 2.0, 99: 2.0}, "UNKNOWN_SITE_KEY"),
        ({45: 2.0, "FDI-45": 2.0, 32: 2.0, 35: 2.0}, "DUPLICATE_SITE_KEY"),
    ],
)
def test_collar_height_domain_and_azimuth_collinearity_207_1(
    bad_heights: Any, expected_code: str
) -> None:
    sites = _allon4_mandible_parallel_sites()
    with pytest.raises(mua_step.MuaDrawPathStepError, match=expected_code):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(sites, measured_collar_heights_mm=bad_heights)

    # Boundary 10.0 mm accepted
    b_max_h = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        sites,
        measured_collar_heights_mm=[10.0, 10.0, 10.0, 10.0],
        site_mua_angles_deg=[0.0, 0.0, 0.0, 0.0],
    )
    assert b_max_h["status"] == "PASS"

    # Angled MUA without azimuth or with collinear azimuth -> MISSING_OR_COLLINEAR_MUA_AZIMUTH
    with pytest.raises(mua_step.MuaDrawPathStepError, match="MISSING_OR_COLLINEAR_MUA_AZIMUTH"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(
            sites,
            measured_collar_heights_mm=[2.0, 2.0, 2.0, 2.0],
            site_mua_angles_deg=[17.0, 0.0, 0.0, 0.0],
            site_mua_azimuth_dirs_lps=None,
        )
    with pytest.raises(mua_step.MuaDrawPathStepError, match="MISSING_OR_COLLINEAR_MUA_AZIMUTH"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(
            sites,
            measured_collar_heights_mm=[2.0, 2.0, 2.0, 2.0],
            site_mua_angles_deg=[17.0, 0.0, 0.0, 0.0],
            site_mua_azimuth_dirs_lps=[(0.0, 0.0, 1.0), None, None, None],
        )


def test_positional_alignment_before_fdi_sort_and_custom_order_disclosure() -> None:
    s30 = math.sin(math.radians(30.0))
    c30 = math.cos(math.radians(30.0))
    # Deliberately scrambled FDI order: [35, 42, 45, 32]
    scrambled = [
        (35, _make_pose((18.0, 4.0, 0.0), (0.0, -s30, -c30))),
        (42, _make_pose((-8.0, -14.0, 0.0), (0.0, 0.0, -1.0))),
        (45, _make_pose((-18.0, 4.0, 0.0), (0.0, -s30, -c30))),
        (32, _make_pose((8.0, -14.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    b_pos = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        scrambled,
        measured_collar_heights_mm=[3.5, 1.5, 2.5, 2.0],
        site_mua_angles_deg=[30.0, 0.0, 30.0, 0.0],
        site_mua_azimuth_dirs_lps=[(0.0, 0.0, 1.0), None, (0.0, 0.0, 1.0), None],
    )
    b_map = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        _allon4_mandible_tilted_posterior_sites(),
        measured_collar_heights_mm={45: 2.5, 42: 1.5, 32: 2.0, 35: 3.5},
        site_mua_angles_deg={45: 30.0, 42: 0.0, 32: 0.0, 35: 30.0},
        site_mua_azimuth_dirs_lps={45: (0.0, 0.0, 1.0), 35: (0.0, 0.0, 1.0)},
    )
    assert b_pos["ordered_site_ids"] == ("FDI-45", "FDI-42", "FDI-32", "FDI-35")
    assert b_pos["ordered_site_ids"] == b_map["ordered_site_ids"]
    assert b_pos["ordering_mode"] == "canonical_fdi_arch"
    assert [s["mua_collar_height_mm"] for s in b_pos["diagnostics"]["sites"]] == [2.5, 1.5, 2.0, 3.5]
    assert [s["mua_collar_height_mm"] for s in b_map["diagnostics"]["sites"]] == [2.5, 1.5, 2.0, 3.5]
    assert b_pos["qc"].platform_plane_step_mm == pytest.approx(b_map["qc"].platform_plane_step_mm, abs=1e-12)
    assert b_pos["status"] == "PASS"

    # Custom string IDs preserve caller sequence and disclose it on line 3
    custom_sites = [
        ("SITE-B", _make_pose((12.0, 0.0, 0.0), (0.0, 0.0, -1.0))),
        ("SITE-A", _make_pose((-12.0, 0.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    b_cust = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        custom_sites, measured_collar_heights_mm=[2.0, 2.0], site_mua_angles_deg=[0.0, 0.0]
    )
    assert b_cust["ordering_mode"] == "caller_sequence"
    assert b_cust["ordered_site_ids"] == ("SITE-B", "SITE-A")
    txt_cust = mua_step.format_mua_drawpath_qc_status(b_cust)
    _assert_clean_status(txt_cust)
    assert "trình tự đầu vào tùy chỉnh" in txt_cust.splitlines()[2]


def test_site_validation_mixed_arch_duplicates_coincident_and_dicom_keys() -> None:
    with pytest.raises(mua_step.MuaDrawPathStepError, match="EMPTY_SITES"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc([])

    too_many = [(f"S-{i:02d}", _make_pose((float(i * 10), 0.0, 0.0))) for i in range(17)]
    with pytest.raises(mua_step.MuaDrawPathStepError, match="TOO_MANY_SITES"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(too_many)

    with pytest.raises(mua_step.MuaDrawPathStepError, match="MIXED_FDI_AND_CUSTOM_IDS"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(
            [(45, _make_pose((-10.0, 0.0, 0.0))), ("S-2", _make_pose((10.0, 0.0, 0.0)))]
        )

    with pytest.raises(mua_step.MuaDrawPathStepError, match="MIXED_ARCH_FDI_REJECTED"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(
            [(15, _make_pose((-10.0, 0.0, 0.0))), (45, _make_pose((10.0, 0.0, 0.0)))]
        )

    with pytest.raises(mua_step.MuaDrawPathStepError, match="INVALID_PERMANENT_FDI"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc([(51, _make_pose((0.0, 0.0, 0.0)))])

    for dup_a, dup_b in (("IMP-1", "IMP\u20131"), ("IMP-2", "IMP-\u00b2")):
        with pytest.raises(mua_step.MuaDrawPathStepError, match="DUPLICATE_SITE_ID"):
            mua_step.evaluate_multi_implant_mua_drawpath_qc(
                [(dup_a, _make_pose((-10.0, 0.0, 0.0))), (dup_b, _make_pose((10.0, 0.0, 0.0)))]
            )

    with pytest.raises(mua_step.MuaDrawPathStepError, match="COINCIDENT_PLATFORMS"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(
            [(45, _make_pose((0.0, 0.0, 0.0))), (35, _make_pose((5e-7, 0.0, 0.0)))]
        )

    # X-2: allow_dicom_geometry_keys=False enforced on site_id and case_tag
    with pytest.raises(mua_step.MuaDrawPathStepError, match="INVALID_SITE_ID"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc([("ImagePositionPatient", _make_pose((0.0, 0.0, 0.0)))])
    with pytest.raises(mua_step.MuaDrawPathStepError, match="INVALID_CASE_TAG"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(
            _allon4_mandible_parallel_sites(), case_tag="ImageOrientationPatient"
        )


def test_duck_typed_poses_numpy_scalars_and_review_graph_immutability() -> None:
    e45 = EditPose((-18.0, 4.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    p42 = ImplantPlan("standard", 4.0, 10.0, (-8.0, -14.0, 0.0), (0.0, 0.0, -1.0), "none")
    np32 = SimpleNamespace(
        fdi=32,
        platform_lps=np.array([8.0, -14.0, 0.0], dtype=np.float64),
        axis_lps=np.array([0.0, 0.0, -5.0], dtype=np.float32),
    )
    wrap35 = SimpleNamespace(fdi=35, pose=_make_pose((18.0, 4.0, 0.0), (0.0, 0.0, -1.0)))

    rg = ReviewGraph()
    rg.add(Artifact(id="mua-207-test", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    b = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        [(45, e45), (42, p42), np32, wrap35],
        measured_collar_heights_mm=[np.float64(2.0), np.float32(2.0), np.int32(2), np.uint8(2)],
        site_mua_angles_deg=[np.float64(0.0), np.int64(0), np.float32(0.0), 0.0],
        review_graph=rg,
    )
    assert b["status"] == "PASS"
    assert (rg.a, rg.log) == snap

    class _SpoofedRG(ReviewGraph):
        pass

    with pytest.raises(mua_step.MuaDrawPathStepError, match="INVALID_REVIEW_GRAPH"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(
            _allon4_mandible_parallel_sites(), review_graph=_SpoofedRG()
        )
    assert (rg.a, rg.log) == snap

    class _EvilNpFloat(np.float64):
        __module__ = "numpy"

    with pytest.raises(mua_step.MuaDrawPathStepError, match="INVALID_NUMERIC_TYPE"):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(
            _allon4_mandible_parallel_sites(),
            measured_collar_heights_mm=[_EvilNpFloat(2.0), 2.0, 2.0, 2.0],
        )


def test_x4_upstream_exception_wrapping_zero_echo(monkeypatch: pytest.MonkeyPatch) -> None:
    # Antipodal axes -> NON_HEMISPHERE_MUA_AXES with __cause__ is None
    anti = [
        (45, _make_pose((-15.0, 0.0, 0.0), (0.0, 0.0, -1.0))),
        (35, _make_pose((15.0, 0.0, 0.0), (0.0, 0.0, 1.0))),
    ]
    with pytest.raises(mua_step.MuaDrawPathStepError, match="NON_HEMISPHERE_MUA_AXES") as exc_anti:
        mua_step.evaluate_multi_implant_mua_drawpath_qc(anti)
    assert exc_anti.value.__cause__ is None

    # Forced upstream errors in eval / diagnostics -> static code, zero echo, __cause__ is None
    secret = "PATIENT_LEAK_XYZ_777"
    monkeypatch.setattr(
        mua_step, "_a207_EVAL_MUA_QC", lambda *a, **k: (_ for _ in ()).throw(MuaDrawPathError(secret))
    )
    with pytest.raises(mua_step.MuaDrawPathStepError, match="EVALUATION_FAILED") as exc_eval:
        mua_step.evaluate_multi_implant_mua_drawpath_qc(_allon4_mandible_parallel_sites())
    assert secret not in str(exc_eval.value)
    assert exc_eval.value.__cause__ is None


def test_formatter_tamper_rejection() -> None:
    b_unm = mua_step.evaluate_multi_implant_mua_drawpath_qc(_allon4_mandible_parallel_sites())
    b_pass = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        _allon4_mandible_parallel_sites(),
        measured_collar_heights_mm=[2.0, 2.0, 2.0, 2.0],
        site_mua_angles_deg=[0.0, 0.0, 0.0, 0.0],
    )
    expected_unk = mua_step._a207_UNKNOWN_MUA_QC_STATUS

    assert mua_step.format_mua_drawpath_qc_status(None) == expected_unk
    assert mua_step.format_mua_drawpath_qc_status(b_pass, error_code="ERR") == expected_unk
    assert mua_step.format_mua_drawpath_qc_status("bad") == expected_unk  # type: ignore[arg-type]

    # Forge PASS on unmeasured bundle
    forged_pass = copy.deepcopy(b_unm)
    forged_pass["status"] = "PASS"
    forged_pass["passed"] = True
    forged_pass["failure_reasons"] = ()
    forged_pass["adapter_reasons"] = ()
    assert mua_step.format_mua_drawpath_qc_status(forged_pass) == expected_unk

    # Tamper site collar height while claiming unmeasured
    tampered_row = copy.deepcopy(b_unm)
    tampered_row["diagnostics"]["sites"][0]["mua_collar_height_mm"] = 5.0
    assert mua_step.format_mua_drawpath_qc_status(tampered_row) == expected_unk

    # Tamper disclaimer with F06 token or slash
    for bad_disc in ("ESTIMATED 850 HU", "ESTIMATED a/b"):
        tampered_disc = copy.deepcopy(b_pass)
        tampered_disc["disclaimer_vi"] = bad_disc
        assert mua_step.format_mua_drawpath_qc_status(tampered_disc) == expected_unk

    # Tamper NaN metric
    tampered_nan = copy.deepcopy(b_pass)
    tampered_nan["diagnostics"]["arch_span_mm"] = float("nan")
    assert mua_step.format_mua_drawpath_qc_status(tampered_nan) == expected_unk


# ---------------------------------------------------------------------------
# 4. X-3 Zero Duplicate Top-Level Names, AST 3.9, X-8 Hygiene & Monkeypatch Resilience
# ---------------------------------------------------------------------------


def test_x3_zero_duplicate_top_level_names_ast39_and_standalone_load() -> None:
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "mua_drawpath_step.py"
    src = step_path.read_text(encoding="utf-8")
    assert "import re" not in src
    assert "re.compile" not in src

    tree = ast.parse(src, filename=str(step_path), feature_version=(3, 9))

    # X-3: ZERO duplicate top-level definitions/bindings anywhere in mua_drawpath_step.py
    seen_top: dict[str, int] = {}
    duplicates: List[Tuple[str, int, int]] = []

    def _record(name: str, lineno: int) -> None:
        if name in seen_top:
            duplicates.append((name, seen_top[name], lineno))
        else:
            seen_top[name] = lineno

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _record(stmt.name, stmt.lineno)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    _record(tgt.id, stmt.lineno)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            _record(stmt.target.id, stmt.lineno)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".")[0]
                _record(bound, stmt.lineno)

    assert duplicates == [], f"Duplicate top-level definitions found (X-3 violation): {duplicates}"

    # AST import hygiene: zero re, zero relative imports, zero Slicer/VTK/Qt imports
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imported.add(root)
                assert root != "re"
                assert alias.asname != "re"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            if node.module:
                root = node.module.split(".")[0]
                imported.add(root)
                assert root != "re"
            for alias in node.names:
                assert alias.name != "re"
                assert alias.asname != "re"
    assert "re" not in imported
    assert imported.isdisjoint({"slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"})

    # Standalone importlib load
    spec = importlib.util.spec_from_file_location("_standalone_mua_step_207", step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_standalone_mua_step_207"] = mod
    try:
        spec.loader.exec_module(mod)
        loaded = mod.load_mua_drawpath_qc_preset()
        assert loaded.preset_id == "mua_drawpath_qc_ivn_v1"
    finally:
        sys.modules.pop("_standalone_mua_step_207", None)


def test_post_import_monkeypatch_resilience(monkeypatch: pytest.MonkeyPatch) -> None:
    import ivn.mua_drawpath_qc as core_mod
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(core_mod, "evaluate_mua_drawpath_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})

    b = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        _allon4_mandible_parallel_sites(),
        measured_collar_heights_mm=[2.0, 2.0, 2.0, 2.0],
        site_mua_angles_deg=[0.0, 0.0, 0.0, 0.0],
    )
    assert b["status"] == "PASS"
    with pytest.raises(mua_step.MuaDrawPathStepError):
        mua_step.evaluate_multi_implant_mua_drawpath_qc(
            _allon4_mandible_parallel_sites(), case_tag="850 HU"
        )


# ---------------------------------------------------------------------------
# 5. Real Clinical Demo Bundles (X-6: synthetic multi-site poses on real CBCT_LPS anatomy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_key,fdis,axis_lps,coronal_dir",
    [
        ("real_lower", (45, 42, 32, 35), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)),
        ("real_upper", (15, 12, 22, 25), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)),
    ],
)
def test_real_clinical_bundle_allon4_mua_drawpath_qc(
    case_key: str,
    fdis: Sequence[int],
    axis_lps: Tuple[float, float, float],
    coronal_dir: Tuple[float, float, float],
) -> None:
    try:
        bundle = real_sample.get_real_bundle(case_key)
    except (ImportError, real_sample.RealSampleError) as exc:
        pytest.skip(f"Demo bundle {case_key} unavailable: {exc}")

    midx = reg_step.auto_mesh_index(bundle)
    verts = np.asarray(bundle.meshes[midx].vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] > 100
    center = np.mean(verts, axis=0)

    s30 = math.sin(math.radians(30.0))
    c30 = math.cos(math.radians(30.0))
    cor_z = coronal_dir[2]
    # Synthetic multi-site All-on-4 poses anchored on real-bundle CBCT_LPS anatomy centroid
    tilted_pose_axis = (0.0, -s30, -cor_z * c30)
    offsets = ((-18.0, 4.0, 0.0), (-8.0, -12.0, 0.0), (8.0, -12.0, 0.0), (18.0, 4.0, 0.0))
    axes = (tilted_pose_axis, axis_lps, axis_lps, tilted_pose_axis)
    sites = [
        (fdi, _make_pose(tuple(float(x) for x in (center + np.asarray(off))), ax))
        for fdi, off, ax in zip(fdis, offsets, axes)
    ]

    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-mua-207", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    # 1) Unmeasured assumptions on parallel synthetic poses -> UNKNOWN
    parallel_sites = [
        (fdi, _make_pose(tuple(float(x) for x in (center + np.asarray(off))), axis_lps))
        for fdi, off in zip(fdis, offsets)
    ]
    b_unm = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        parallel_sites, case_tag=f"mua-{case_key}", review_graph=rg
    )
    assert b_unm["status"] == "UNKNOWN"
    assert b_unm["passed"] is False
    assert b_unm["failure_reasons"] == ("MUA_COLLAR_HEIGHT_UNMEASURED", "MUA_SITE_ANGLES_UNCONFIRMED")
    assert (rg.a, rg.log) == snap
    txt_unm = mua_step.format_mua_drawpath_qc_status(b_unm)
    _assert_clean_status(txt_unm)
    assert "UNKNOWN (MUA_COLLAR_HEIGHT_UNMEASURED, MUA_SITE_ANGLES_UNCONFIRMED)" in txt_unm

    # 2) Test-injected collar heights & confirmed angled MUAs -> PASS
    b_pass = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        sites,
        measured_collar_heights_mm={fdis[0]: 2.5, fdis[1]: 2.0, fdis[2]: 2.0, fdis[3]: 2.5},
        site_mua_angles_deg={fdis[0]: 30.0, fdis[1]: 0.0, fdis[2]: 0.0, fdis[3]: 30.0},
        site_mua_azimuth_dirs_lps={fdis[0]: coronal_dir, fdis[3]: coronal_dir},
        case_tag=f"mua-{case_key}",
        review_graph=rg,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["qc"].max_site_divergence_deg < 1e-12
    assert (rg.a, rg.log) == snap
    txt_pass = mua_step.format_mua_drawpath_qc_status(b_pass)
    _assert_clean_status(txt_pass)
    assert ": PASS ·" in txt_pass

    # 3) Uncorrected 45-deg tilted posterior implants with unmeasured assumptions -> FAIL + line3 disclosure
    s45 = math.sin(math.radians(45.0))
    c45 = math.cos(math.radians(45.0))
    steep_axis = (0.0, -s45, -cor_z * c45)
    steep_sites = [
        (fdi, _make_pose(tuple(float(x) for x in (center + np.asarray(off))), ax))
        for fdi, off, ax in zip(fdis, offsets, (steep_axis, axis_lps, axis_lps, steep_axis))
    ]
    b_fail = mua_step.evaluate_multi_implant_mua_drawpath_qc(
        steep_sites, case_tag=f"mua-{case_key}", review_graph=rg
    )
    assert b_fail["status"] == "FAIL"
    assert "DRAW_PATH_DIVERGENCE_EXCEEDED" in b_fail["failure_reasons"]
    assert "PAIRWISE_MUA_DIVERGENCE_EXCEEDED" in b_fail["failure_reasons"]
    assert "MUA_COLLAR_HEIGHT_UNMEASURED" in b_fail["adapter_reasons"]
    assert "MUA_SITE_ANGLES_UNCONFIRMED" in b_fail["adapter_reasons"]
    assert (rg.a, rg.log) == snap
    txt_fail = mua_step.format_mua_drawpath_qc_status(b_fail)
    _assert_clean_status(txt_fail)
    assert ": FAIL ·" in txt_fail
    assert "FAIL tính trên giá trị giả định" in txt_fail.splitlines()[2]
