"""Wave 26 Slice 3 (#208 ADAPTER-OVERDENTURE-LOCATOR-QC): Pure-stdlib chairside adapter,
hardened zero-echo preset loader & clinical-honesty status formatter for V2-148
removable overdenture Locator attachment QC.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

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
from ivn.overdenture_locator_qc import (  # noqa: E402
    OVERDENTURE_LOCATOR_FAILURE_REASON_SET,
    OverdentureLocatorQC,
    OverdentureLocatorThresholds,
)
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import overdenture_locator_step as ovd_step  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402

_EXPECTED_ALL_ADAPTER_REASONS = (
    "OCCLUSAL_FRAME_ASSUMED_FROM_CBCT_AXES",
    "MUCOSAL_CUFF_HEIGHT_UNMEASURED",
    "OPPOSING_OCCLUSAL_SPACE_UNMEASURED",
    "DENTURE_FLANGE_WIDTH_UNMEASURED",
)


def _valid_preset_dict() -> dict:
    return json.loads(ovd_step.DEFAULT_OVERDENTURE_LOCATOR_QC_PRESET.read_text(encoding="utf-8"))


def _make_pose(
    platform_lps=(0.0, 0.0, 0.0),
    axis_lps=(0.0, 0.0, -1.0),
    diameter_mm=4.0,
    length_mm=10.0,
):
    return SimpleNamespace(
        platform_lps=tuple(platform_lps),
        axis_lps=tuple(axis_lps),
        diameter_mm=diameter_mm,
        length_mm=length_mm,
    )


def _mandible_2_locator_sites(*, span_mm: float = 22.0, tilt_deg: float = 0.0, dy_left: float = 0.0):
    """Symmetric 2-implant mandibular canine Locator layout (EditPose axis: platform -> apex)."""
    half = 0.5 * span_mm
    rad = math.radians(tilt_deg)
    # Platform -> apex is roughly (0, 0, -1); tilt symmetrically in XZ.
    ax_r = (-math.sin(rad), 0.0, -math.cos(rad))
    ax_l = (math.sin(rad), 0.0, -math.cos(rad))
    return [
        (43, _make_pose((-half, -5.0, 0.0), ax_r)),
        (33, _make_pose((half, -5.0 + dy_left, 0.0), ax_l)),
    ]


def _maxilla_4_locator_sites(*, shuffled: bool = False):
    """4-implant maxillary overdenture Locator layout (all 6 pairwise spans in [14, 35] mm)."""
    sites = [
        (15, _make_pose((-16.0, 6.0, 20.0), (0.0, 0.0, 1.0))),
        (13, _make_pose((-8.0, -7.0, 20.0), (0.0, 0.0, 1.0))),
        (23, _make_pose((8.0, -7.0, 20.0), (0.0, 0.0, 1.0))),
        (25, _make_pose((16.0, 6.0, 20.0), (0.0, 0.0, 1.0))),
    ]
    if shuffled:
        return [sites[2], sites[0], sites[3], sites[1]]
    return sites


def _assert_clean_status(status_txt: str, *, expected_lines: int = 3) -> list[str]:
    assert "/" not in status_txt
    assert "\\" not in status_txt
    assert "\u00b5" not in status_txt
    assert "\u03bc" not in status_txt
    assert "A-P:" not in status_txt
    lines = status_txt.splitlines()
    assert len(lines) == expected_lines
    for line in lines:
        validate_clean_identifier(
            line,
            field_name="status_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    return lines


def _se3_transforms_4() -> list[np.ndarray]:
    out = []
    shifts = (
        (1000.0, -750.0, 620.0),
        (-1120.0, 840.0, -530.0),
        (510.0, 1080.0, -920.0),
        (-680.0, -950.0, 1150.0),
    )
    for seed, shift in zip((2081, 2082, 2083, 2084), shifts):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        out.append(tf)
    return out


# ---------------------------------------------------------------------------
# 1. Preset Loader & Security Hardening
# ---------------------------------------------------------------------------


def test_01_default_preset_loads_and_matches_schema():
    preset = ovd_step.load_overdenture_locator_qc_preset()
    assert isinstance(preset, ovd_step.OverdentureLocatorQCPreset)
    assert preset.schema_version == 1
    assert preset.preset_id == "overdenture_locator_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.attachment_kind == "locator_stud"
    assert preset.assumed_cuff_height_mm == 2.0
    assert preset.housing_height_mm == 3.2
    assert preset.housing_outer_radius_mm == 2.75
    assert preset.assumed_opposing_occlusal_plane_offset_mm == 10.0
    assert preset.assumed_available_flange_half_width_mm == 5.5
    assert isinstance(preset.thresholds, OverdentureLocatorThresholds)
    assert preset.thresholds.min_attachment_count == 2
    assert preset.thresholds.max_individual_divergence_deg == 10.0
    assert preset.thresholds.max_pairwise_divergence_deg == 20.0
    assert preset.thresholds.min_inter_attachment_span_mm == 14.0
    assert preset.thresholds.max_inter_attachment_span_mm == 35.0
    assert preset.thresholds.max_hinge_line_tilt_deg == 10.0
    assert preset.thresholds.max_platform_height_step_mm == 2.5
    assert preset.thresholds.min_acrylic_overhead_clearance_mm == 2.0
    assert preset.thresholds.min_housing_flange_wall_mm == 2.0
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
    def __fspath__(self) -> bytes:
        return b"/tmp/secret_bytes_preset.json"


@pytest.mark.parametrize(
    "case_name,expected_code",
    [
        ("empty_str", "EMPTY_PRESET_PATH"),
        ("whitespace_str", "EMPTY_PRESET_PATH"),
        ("raw_bytes", "INVALID_PRESET_PATH"),
        ("bytes_pathlike", "INVALID_PRESET_PATH"),
        ("int_path", "INVALID_PRESET_PATH"),
        ("directory", "NOT_REGULAR_FILE"),
        ("leaf_symlink", "SYMLINK_PATH_REJECTED"),
        ("parent_symlink", "SYMLINK_PATH_REJECTED"),
        ("relative_symlink", "SYMLINK_PATH_REJECTED"),
        ("too_large", "PRESET_FILE_TOO_LARGE"),
        ("invalid_utf8", "INVALID_UTF8"),
        ("nan_constant", "NON_FINITE_JSON_CONSTANT"),
        ("inf_constant", "NON_FINITE_JSON_CONSTANT"),
        ("duplicate_key", "DUPLICATE_JSON_KEY"),
        ("neg_zero_assumption", "NEGATIVE_ZERO_REJECTED"),
        ("neg_zero_param", "NEGATIVE_ZERO_REJECTED"),
        ("bool_as_int_param", "INVALID_INT_PARAMETER"),
        ("bool_as_float_assumption", "INVALID_NUMERIC_PARAMETER"),
        ("extra_top_key", "INVALID_TOP_LEVEL_KEYS"),
        ("missing_assumption_key", "INVALID_ASSUMPTIONS_SECTION"),
        ("extra_param_key", "INVALID_PARAMETERS_SECTION"),
        ("max_span_lt_min", "MAX_SPAN_LESS_THAN_MIN"),
        ("f06_hu_disclaimer", "DISCLAIMER_POLICY_REJECTED"),
        ("f06_slash_disclaimer", "DISCLAIMER_POLICY_REJECTED"),
        ("f06_micro_disclaimer", "DISCLAIMER_POLICY_REJECTED"),
        ("f06_dicom_disclaimer", "DISCLAIMER_POLICY_REJECTED"),
        ("toctou_inode_mismatch", "INVALID_FILE_DESCRIPTOR"),
    ],
)
def test_02_preset_loader_hardening_parametrized(tmp_path, monkeypatch, case_name, expected_code):
    sentinel = "SECRET_PHI_ECHO_TOKEN_208"
    valid = _valid_preset_dict()
    target_path = tmp_path / "preset.json"
    target_path.write_text(json.dumps(valid, ensure_ascii=False), encoding="utf-8")

    arg = target_path
    if case_name == "empty_str":
        arg = ""
    elif case_name == "whitespace_str":
        arg = "   "
    elif case_name == "raw_bytes":
        arg = b"secret_bytes_path.json"
    elif case_name == "bytes_pathlike":
        arg = _BytesPathLike()
    elif case_name == "int_path":
        arg = 12345
    elif case_name == "directory":
        arg = tmp_path
    elif case_name == "leaf_symlink":
        link = tmp_path / f"leaf_{sentinel}.json"
        link.symlink_to(target_path)
        arg = link
    elif case_name == "parent_symlink":
        real_dir = tmp_path / "real_dir"
        real_dir.mkdir()
        inner = real_dir / "preset.json"
        inner.write_text(json.dumps(valid, ensure_ascii=False), encoding="utf-8")
        sym_dir = tmp_path / f"sym_{sentinel}"
        sym_dir.symlink_to(real_dir)
        arg = sym_dir / "preset.json"
    elif case_name == "relative_symlink":
        link = tmp_path / f"rel_{sentinel}.json"
        link.symlink_to(target_path)
        monkeypatch.chdir(tmp_path)
        arg = Path(f"rel_{sentinel}.json")
    elif case_name == "too_large":
        big = tmp_path / "big.json"
        big.write_bytes(b" " * 70000)
        arg = big
    elif case_name == "invalid_utf8":
        bad = tmp_path / "bad_utf8.json"
        bad.write_bytes(b"\xff\xfe\xfd" + sentinel.encode("ascii"))
        arg = bad
    elif case_name == "nan_constant":
        raw_txt = json.dumps(valid).replace(": 10.0", ": NaN", 1)
        target_path.write_text(raw_txt, encoding="utf-8")
    elif case_name == "inf_constant":
        raw_txt = json.dumps(valid).replace(": 10.0", ": Infinity", 1)
        target_path.write_text(raw_txt, encoding="utf-8")
    elif case_name == "duplicate_key":
        raw_txt = json.dumps(valid)
        target_path.write_text(raw_txt[:-1] + ', "schema_version": 1}', encoding="utf-8")
    elif case_name == "neg_zero_assumption":
        raw_txt = json.dumps(valid).replace('"assumed_cuff_height_mm": 2.0', '"assumed_cuff_height_mm": -0.0')
        target_path.write_text(raw_txt, encoding="utf-8")
    elif case_name == "neg_zero_param":
        raw_txt = json.dumps(valid).replace('"max_hinge_line_tilt_deg": 10.0', '"max_hinge_line_tilt_deg": -0.0')
        target_path.write_text(raw_txt, encoding="utf-8")
    elif case_name == "bool_as_int_param":
        valid["parameters"]["min_attachment_count"] = True
        target_path.write_text(json.dumps(valid), encoding="utf-8")
    elif case_name == "bool_as_float_assumption":
        valid["assumptions"]["assumed_cuff_height_mm"] = True
        target_path.write_text(json.dumps(valid), encoding="utf-8")
    elif case_name == "extra_top_key":
        valid[sentinel] = 1
        target_path.write_text(json.dumps(valid), encoding="utf-8")
    elif case_name == "missing_assumption_key":
        del valid["assumptions"]["housing_height_mm"]
        target_path.write_text(json.dumps(valid), encoding="utf-8")
    elif case_name == "extra_param_key":
        valid["parameters"][sentinel] = 1.0
        target_path.write_text(json.dumps(valid), encoding="utf-8")
    elif case_name == "max_span_lt_min":
        valid["parameters"]["min_inter_attachment_span_mm"] = 30.0
        valid["parameters"]["max_inter_attachment_span_mm"] = 20.0
        target_path.write_text(json.dumps(valid), encoding="utf-8")
    elif case_name == "f06_hu_disclaimer":
        valid["disclaimer_vi"] = f"ESTIMATED {sentinel} 850 HU bone density"
        target_path.write_text(json.dumps(valid), encoding="utf-8")
    elif case_name == "f06_slash_disclaimer":
        valid["disclaimer_vi"] = f"ESTIMATED {sentinel} a/b"
        target_path.write_text(json.dumps(valid), encoding="utf-8")
    elif case_name == "f06_micro_disclaimer":
        valid["disclaimer_vi"] = f"ESTIMATED {sentinel} 50 \u00b5m"
        target_path.write_text(json.dumps(valid), encoding="utf-8")
    elif case_name == "f06_dicom_disclaimer":
        valid["disclaimer_vi"] = f"ESTIMATED {sentinel} ImagePositionPatient"
        target_path.write_text(json.dumps(valid), encoding="utf-8")
    elif case_name == "toctou_inode_mismatch":
        orig_fstat = os.fstat

        def _spoofed_fstat(fd):
            real_st = orig_fstat(fd)
            return SimpleNamespace(
                st_mode=real_st.st_mode,
                st_size=real_st.st_size,
                st_dev=real_st.st_dev,
                st_ino=real_st.st_ino + 999999,
            )

        monkeypatch.setattr(os, "fstat", _spoofed_fstat)

    with pytest.raises(ovd_step.OverdentureLocatorStepError) as exc_info:
        ovd_step.load_overdenture_locator_qc_preset(arg)

    msg = str(exc_info.value)
    assert expected_code in msg
    assert sentinel not in msg
    assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# 2. Rule 5 Clinical Honesty Matrix (208-1, X-5)
# ---------------------------------------------------------------------------


def test_03_rule5_unmeasured_engine_pass_downgrades_to_unknown_fixed_order():
    for sites, exp_arch in (
        (_mandible_2_locator_sites(), "mandible"),
        (_maxilla_4_locator_sites(), "maxilla"),
    ):
        b = ovd_step.evaluate_multi_implant_overdenture_locator_qc(sites)
        assert b["arch"] == exp_arch
        assert b["diagnostics"]["status"] == "PASS"
        assert b["status"] == "UNKNOWN"
        assert b["passed"] is False
        assert b["adapter_reasons"] == _EXPECTED_ALL_ADAPTER_REASONS
        assert b["failure_reasons"] == _EXPECTED_ALL_ADAPTER_REASONS
        assert b["occlusal_frame_explicit"] is False
        assert b["cuff_height_measured"] is False
        assert b["opposing_space_measured"] is False
        assert b["flange_width_measured"] is False
        txt = ovd_step.format_overdenture_locator_qc_status(b)
        lines = _assert_clean_status(txt, expected_lines=3)
        assert f"UNKNOWN ({', '.join(_EXPECTED_ALL_ADAPTER_REASONS)})" in lines[0]
        assert "Lệch bản lề trước-sau:" in lines[1]
        assert "Giả định chưa đo" in lines[2]


@pytest.mark.parametrize(
    "kwargs,expected_reasons",
    [
        (
            {"anterior_dir_lps": (0.0, -1.0, 0.0)},
            _EXPECTED_ALL_ADAPTER_REASONS,  # occlusal_normal_lps still defaulted!
        ),
        (
            {"occlusal_normal_lps": (0.0, 0.0, 1.0)},
            _EXPECTED_ALL_ADAPTER_REASONS,  # anterior_dir_lps still defaulted!
        ),
        (
            {"anterior_dir_lps": (0.0, -1.0, 0.0), "occlusal_normal_lps": (0.0, 0.0, 1.0)},
            (
                "MUCOSAL_CUFF_HEIGHT_UNMEASURED",
                "OPPOSING_OCCLUSAL_SPACE_UNMEASURED",
                "DENTURE_FLANGE_WIDTH_UNMEASURED",
            ),
        ),
        (
            {
                "anterior_dir_lps": (0.0, -1.0, 0.0),
                "occlusal_normal_lps": (0.0, 0.0, 1.0),
                "measured_cuff_heights_mm": {43: 2.0, 33: 2.0},
            },
            (
                "OPPOSING_OCCLUSAL_SPACE_UNMEASURED",
                "DENTURE_FLANGE_WIDTH_UNMEASURED",
            ),
        ),
        (
            {
                "anterior_dir_lps": (0.0, -1.0, 0.0),
                "occlusal_normal_lps": (0.0, 0.0, 1.0),
                "measured_cuff_heights_mm": {43: 2.0, 33: 2.0},
                "measured_opposing_occlusal_plane_offset_mm": 10.5,
            },
            ("DENTURE_FLANGE_WIDTH_UNMEASURED",),
        ),
        (
            {
                "measured_cuff_heights_mm": {43: 2.0, 33: 2.0},
                "measured_opposing_occlusal_plane_offset_mm": 10.5,
                "measured_available_flange_half_width_mm": 5.5,
            },
            ("OCCLUSAL_FRAME_ASSUMED_FROM_CBCT_AXES",),
        ),
    ],
)
def test_04_rule5_partial_measurement_clears_only_measured_reasons(kwargs, expected_reasons):
    b = ovd_step.evaluate_multi_implant_overdenture_locator_qc(_mandible_2_locator_sites(), **kwargs)
    assert b["diagnostics"]["status"] == "PASS"
    assert b["status"] == "UNKNOWN"
    assert b["passed"] is False
    assert b["adapter_reasons"] == expected_reasons
    assert b["failure_reasons"] == expected_reasons
    txt = ovd_step.format_overdenture_locator_qc_status(b)
    _assert_clean_status(txt, expected_lines=3)
    assert f"UNKNOWN ({', '.join(expected_reasons)})" in txt


def test_05_rule5_all_four_measured_reaches_pass():
    b = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        _mandible_2_locator_sites(span_mm=22.0, tilt_deg=4.0),
        measured_cuff_heights_mm={43: 2.0, 33: 2.0},
        measured_opposing_occlusal_plane_offset_mm=10.5,
        measured_available_flange_half_width_mm=5.5,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    assert b["status"] == "PASS"
    assert b["passed"] is True
    assert b["failure_reasons"] == ()
    assert b["adapter_reasons"] == ()
    assert b["occlusal_frame_explicit"] is True
    assert b["cuff_height_measured"] is True
    assert b["opposing_space_measured"] is True
    assert b["flange_width_measured"] is True
    txt = ovd_step.format_overdenture_locator_qc_status(b)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert ": PASS ·" in lines[0]
    assert "Thông số đã đo đầu vào" in lines[2]


def test_06_rule5_upstream_fail_preserved_and_discloses_assumptions_on_line3():
    # Too narrow span (10 mm < 14 mm) AND excessive tilt (14 deg > 10 deg) with unmeasured defaults
    b_fail = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        _mandible_2_locator_sites(span_mm=10.0, tilt_deg=14.0)
    )
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert "INTER_ATTACHMENT_SPAN_OUT_OF_RANGE" in b_fail["failure_reasons"]
    assert "INDIVIDUAL_DIVERGENCE_EXCEEDED" in b_fail["failure_reasons"]
    assert "PAIRWISE_DIVERGENCE_EXCEEDED" in b_fail["failure_reasons"]
    assert b_fail["adapter_reasons"] == _EXPECTED_ALL_ADAPTER_REASONS
    # Upstream failure_reasons MUST NOT contain adapter_reasons
    assert set(b_fail["failure_reasons"]).issubset(OVERDENTURE_LOCATOR_FAILURE_REASON_SET)
    txt = ovd_step.format_overdenture_locator_qc_status(b_fail)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert ": FAIL ·" in lines[0]
    assert "FAIL tính trên giá trị giả định" in lines[2]
    for code in _EXPECTED_ALL_ADAPTER_REASONS:
        assert code in lines[2]

    # Single implant fails closed with INSUFFICIENT_ATTACHMENTS + MISSING_BILATERAL_RETENTION
    b_one = ovd_step.evaluate_multi_implant_overdenture_locator_qc([_mandible_2_locator_sites()[0]])
    assert b_one["status"] == "FAIL"
    assert b_one["failure_reasons"] == ("INSUFFICIENT_ATTACHMENTS", "MISSING_BILATERAL_RETENTION")
    txt_one = ovd_step.format_overdenture_locator_qc_status(b_one)
    _assert_clean_status(txt_one, expected_lines=3)
    assert "FAIL tính trên giá trị giả định" in txt_one


# ---------------------------------------------------------------------------
# 3. Analytic Geometry, Axis Flip, Duck-Typing, Permutation & SE(3) Invariance
# ---------------------------------------------------------------------------


def test_07_analytic_opposing_offset_from_origin_along_e_occ():
    # Platforms at z=+1.0 (right) and z=-1.0 (left) -> origin centroid z=0.0 -> plat_h = +1.0, -1.0
    sites = [
        (43, _make_pose((-11.0, -5.0, 1.0), (0.0, 0.0, -1.0))),
        (33, _make_pose((11.0, -5.0, -1.0), (0.0, 0.0, -1.0))),
    ]
    b = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        sites,
        measured_cuff_heights_mm={43: 2.0, 33: 2.0},
        measured_opposing_occlusal_plane_offset_mm=10.5,
        measured_available_flange_half_width_mm=5.5,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    assert b["status"] == "PASS"
    qc: OverdentureLocatorQC = b["qc"]
    assert qc.arch_frame.origin_lps == pytest.approx((0.0, -5.0, 0.0), abs=1e-12)
    # stack = 2.0 + 3.2 = 5.2 mm; overhead(43) = 10.5 - (1.0 + 5.2) = 4.3; overhead(33) = 10.5 - (-1.0 + 5.2) = 6.3
    assert qc.min_acrylic_overhead_clearance_mm == pytest.approx(4.3, abs=1e-12)
    by_id = {m.site_id: m for m in qc.per_attachment}
    assert by_id["FDI-43"].acrylic_overhead_clearance_mm == pytest.approx(4.3, abs=1e-12)
    assert by_id["FDI-33"].acrylic_overhead_clearance_mm == pytest.approx(6.3, abs=1e-12)

    # Reduce offset to 8.0 -> min overhead = 8.0 - 6.2 = 1.8 < 2.0 -> FAIL
    b_low = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        sites,
        measured_cuff_heights_mm={43: 2.0, 33: 2.0},
        measured_opposing_occlusal_plane_offset_mm=8.0,
        measured_available_flange_half_width_mm=5.5,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    assert b_low["status"] == "FAIL"
    assert b_low["failure_reasons"] == ("INSUFFICIENT_HOUSING_VERTICAL_SPACE",)
    assert b_low["qc"].min_acrylic_overhead_clearance_mm == pytest.approx(1.8, abs=1e-12)


def test_08_hinge_line_frame_never_derived_from_c_left_minus_c_right():
    # Shift left implant anteriorly by 8.0 mm over 22.0 mm lateral span -> tilt = atan2(8, 22) = 19.983 deg > 10 deg
    sites = _mandible_2_locator_sites(span_mm=22.0, dy_left=-8.0)
    expected_tilt = math.degrees(math.atan2(8.0, 22.0))

    b_default = ovd_step.evaluate_multi_implant_overdenture_locator_qc(sites)
    assert b_default["status"] == "FAIL"
    assert "HINGE_LINE_ASYMMETRY_EXCEEDED" in b_default["failure_reasons"]
    assert b_default["qc"].hinge_line_tilt_deg == pytest.approx(expected_tilt, abs=1e-11)

    b_explicit = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        sites,
        measured_cuff_heights_mm={43: 2.0, 33: 2.0},
        measured_opposing_occlusal_plane_offset_mm=10.5,
        measured_available_flange_half_width_mm=5.5,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    assert b_explicit["status"] == "FAIL"
    assert b_explicit["failure_reasons"] == ("HINGE_LINE_ASYMMETRY_EXCEEDED",)
    assert b_explicit["qc"].hinge_line_tilt_deg == pytest.approx(expected_tilt, abs=1e-11)


def test_09_axis_sign_flip_from_editpose_and_implantplan():
    rad = math.radians(6.0)
    ep_r = EditPose((-11.0, -5.0, 0.0), (-math.sin(rad), 0.0, -math.cos(rad)), 4.0, 10.0)
    ip_l = ImplantPlan(
        implant_kind="generic_cylindrical",
        diameter_mm=4.0,
        length_mm=10.0,
        platform_lps=(11.0, -5.0, 0.0),
        axis_lps=(math.sin(rad), 0.0, -math.cos(rad)),
        graft_type="none",
    )
    b = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        [(43, ep_r), (33, ip_l)],
        measured_cuff_heights_mm={43: 2.0, 33: 2.0},
        measured_opposing_occlusal_plane_offset_mm=10.5,
        measured_available_flange_half_width_mm=6.0,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    assert b["status"] == "PASS"
    by_id = {a.site_id: a for a in b["qc"].attachments}
    # Negated from platform->apex into apical->coronal (+Z coronal for mandible)
    assert by_id["FDI-43"].axis_apical_to_coronal_lps == pytest.approx(
        (math.sin(rad), 0.0, math.cos(rad)), abs=1e-12
    )
    assert by_id["FDI-33"].axis_apical_to_coronal_lps == pytest.approx(
        (-math.sin(rad), 0.0, math.cos(rad)), abs=1e-12
    )
    assert b["qc"].max_individual_divergence_deg == pytest.approx(6.0, abs=1e-11)
    assert b["qc"].max_pairwise_divergence_deg == pytest.approx(12.0, abs=1e-11)


def test_10_duck_typed_numpy_ndarray_and_scalars_pure_stdlib():
    sites_np = [
        (
            43,
            SimpleNamespace(
                platform_lps=np.array([-11.0, -5.0, 0.0], dtype=np.float32),
                axis_lps=np.array([0, 0, -1], dtype=np.int32),
            ),
        ),
        (
            33,
            SimpleNamespace(
                platform_lps=np.array([11.0, -5.0, 0.0], dtype=np.float64),
                axis_lps=np.array([0.0, 0.0, -2.0], dtype=np.float64),
            ),
        ),
    ]
    b = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        sites_np,
        measured_cuff_heights_mm=[np.float32(2.0), np.int64(2)],
        measured_opposing_occlusal_plane_offset_mm=np.float64(10.5),
        measured_available_flange_half_width_mm=np.float32(5.5),
        housing_height_mm=np.float64(3.2),
        housing_outer_radius_mm=np.float32(2.75),
        anterior_dir_lps=np.array([0.0, -1.0, 0.0], dtype=np.float64),
        occlusal_normal_lps=np.array([0, 0, 1], dtype=np.int16),
        preferred_insertion_axis_lps=np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    assert b["status"] == "PASS"
    assert b["qc"].insertion_path_mode == "preferred_axis"

    # Reject bool arrays & np.bool_ scalars
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="INVALID_VEC3"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            [(43, SimpleNamespace(platform_lps=np.array([True, False, True]), axis_lps=(0, 0, -1)))]
        )
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="INVALID_NUMERIC_TYPE"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            _mandible_2_locator_sites(),
            measured_opposing_occlusal_plane_offset_mm=np.bool_(True),  # type: ignore[arg-type]
        )


def test_11_fdi_permutation_invariance_and_positional_override_alignment():
    ordered = _maxilla_4_locator_sites(shuffled=False)
    shuffled = _maxilla_4_locator_sites(shuffled=True)  # [23, 15, 25, 13]

    cuffs_map = {15: 1.5, 13: 2.0, 23: 2.5, 25: 3.0}
    cuffs_pos_ordered = [cuffs_map[fdi] for fdi, _ in ordered]
    cuffs_pos_shuffled = [cuffs_map[fdi] for fdi, _ in shuffled]

    common_kw = dict(
        measured_opposing_occlusal_plane_offset_mm=11.0,
        measured_available_flange_half_width_mm=5.5,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, -1.0),
    )
    b1 = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        ordered, measured_cuff_heights_mm=cuffs_pos_ordered, **common_kw
    )
    b2 = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        shuffled, measured_cuff_heights_mm=cuffs_pos_shuffled, **common_kw
    )
    b3 = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        shuffled, measured_cuff_heights_mm=cuffs_map, **common_kw
    )

    assert b1["ordered_site_ids"] == ("FDI-15", "FDI-13", "FDI-23", "FDI-25")
    assert b1["ordered_site_ids"] == b2["ordered_site_ids"] == b3["ordered_site_ids"]
    assert b1["ordering_mode"] == "canonical_fdi_arch"
    assert b1["status"] == b2["status"] == b3["status"] == "PASS"
    assert b1["qc"].per_attachment == b2["qc"].per_attachment == b3["qc"].per_attachment
    by_id = {a.site_id: a.cuff_height_mm for a in b2["qc"].attachments}
    assert by_id == {"FDI-15": 1.5, "FDI-13": 2.0, "FDI-23": 2.5, "FDI-25": 3.0}


def test_12_custom_site_ids_require_explicit_sides_and_frame():
    custom_sites = [
        ("IMP-LEFT", _make_pose((11.0, -5.0, 0.0), (0.0, 0.0, -1.0))),
        ("IMP-RIGHT", _make_pose((-11.0, -5.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    # Omitting site_sides fails closed
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="REQUIRED_FOR_CUSTOM_SITES"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            custom_sites,
            anterior_dir_lps=(0.0, -1.0, 0.0),
            occlusal_normal_lps=(0.0, 0.0, 1.0),
        )
    # Omitting arch frame directions fails closed
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="EXPLICIT_FRAME_REQUIRED"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            custom_sites, site_sides=["left", "right"]
        )
    # Explicit sides + frame + measurements -> PASS with caller_sequence preserved
    b = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        custom_sites,
        site_sides={"IMP-LEFT": "left", "IMP-RIGHT": "right"},
        measured_cuff_heights_mm=[2.0, 2.0],
        measured_opposing_occlusal_plane_offset_mm=10.5,
        measured_available_flange_half_width_mm=5.5,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    assert b["status"] == "PASS"
    assert b["arch"] == "custom"
    assert b["ordering_mode"] == "caller_sequence"
    assert b["ordered_site_ids"] == ("IMP-LEFT", "IMP-RIGHT")
    txt = ovd_step.format_overdenture_locator_qc_status(b)
    _assert_clean_status(txt, expected_lines=3)
    assert "trình tự đầu vào tùy chỉnh" in txt

    # Mixed FDI and custom IDs rejected
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="MIXED_FDI_AND_CUSTOM_IDS"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            [(43, _make_pose((-11.0, 0.0, 0.0))), ("IMP-L", _make_pose((11.0, 0.0, 0.0)))],
            site_sides=["right", "left"],
            anterior_dir_lps=(0.0, -1.0, 0.0),
            occlusal_normal_lps=(0.0, 0.0, 1.0),
        )


def test_13_site_validation_rejects_mixed_arch_deciduous_duplicates_coincident_and_bounds():
    # Mixed upper + lower arches
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="MIXED_ARCH_FDI_REJECTED"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            [(13, _make_pose((-11.0, 0.0, 0.0))), (33, _make_pose((11.0, 0.0, 0.0)))]
        )
    # Deciduous FDI
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="INVALID_PERMANENT_FDI"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc([(53, _make_pose((0.0, 0.0, 0.0)))])
    # NFC vs NFD & NFKC duplicate custom site_id
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="DUPLICATE_SITE_ID"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            [
                ("Site-\u00e9", _make_pose((-11.0, 0.0, 0.0))),
                ("Site-e\u0301", _make_pose((11.0, 0.0, 0.0))),
            ],
            site_sides=["right", "left"],
            anterior_dir_lps=(0.0, -1.0, 0.0),
            occlusal_normal_lps=(0.0, 0.0, 1.0),
        )
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="DUPLICATE_SITE_ID"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            [
                ("SITE-1", _make_pose((-11.0, 0.0, 0.0))),
                ("\uff33\uff29\uff34\uff25-1", _make_pose((11.0, 0.0, 0.0))),
            ],
            site_sides=["right", "left"],
            anterior_dir_lps=(0.0, -1.0, 0.0),
            occlusal_normal_lps=(0.0, 0.0, 1.0),
        )
    # Coincident platforms (<= 1e-6 mm)
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="COINCIDENT_PLATFORMS"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            [(43, _make_pose((0.0, 0.0, 0.0))), (33, _make_pose((1e-7, 0.0, 0.0)))]
        )
    # Empty sites & > 16 sites
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="AT_LEAST_1_IMPLANT_REQUIRED"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc([])
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="TOO_MANY_IMPLANTS"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            [(f"S{i}", _make_pose((float(i * 5), 0.0, 0.0))) for i in range(17)],
            site_sides=["left"] * 17,
            anterior_dir_lps=(0.0, -1.0, 0.0),
            occlusal_normal_lps=(0.0, 0.0, 1.0),
        )
    # Collinear anterior & occlusal directions
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="COLLINEAR_BASIS_VECTORS"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            _mandible_2_locator_sites(),
            anterior_dir_lps=(0.0, 0.0, 1.0),
            occlusal_normal_lps=(0.0, 0.0, 1.0),
        )


def test_14_se3_invariance_with_explicit_frame():
    base_sites = _mandible_2_locator_sites(span_mm=22.0, tilt_deg=5.0, dy_left=-2.0)
    ant0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    occ0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ref = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        base_sites,
        measured_cuff_heights_mm={43: 1.8, 33: 2.3},
        measured_opposing_occlusal_plane_offset_mm=10.8,
        measured_available_flange_half_width_mm=5.8,
        anterior_dir_lps=ant0,
        occlusal_normal_lps=occ0,
    )
    assert ref["status"] == "PASS"
    ref_m = ref["diagnostics"]["cases"][0]["metrics"]

    for tf in _se3_transforms_4():
        rot = tf[:3, :3]
        trans = tf[:3, 3]
        tf_sites = [
            (
                fdi,
                _make_pose(
                    tuple(float(x) for x in (rot @ np.asarray(p.platform_lps) + trans)),
                    tuple(float(x) for x in (rot @ np.asarray(p.axis_lps))),
                ),
            )
            for fdi, p in base_sites
        ]
        got = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            tf_sites,
            measured_cuff_heights_mm={43: 1.8, 33: 2.3},
            measured_opposing_occlusal_plane_offset_mm=10.8,
            measured_available_flange_half_width_mm=5.8,
            anterior_dir_lps=rot @ ant0,
            occlusal_normal_lps=rot @ occ0,
        )
        assert got["status"] == ref["status"]
        got_m = got["diagnostics"]["cases"][0]["metrics"]
        for k, v in ref_m.items():
            assert got_m[k] == pytest.approx(v, abs=1e-10)


# ---------------------------------------------------------------------------
# 4. Exception Wrapping (X-4), Diagnostics Isolation (208-4) & Tamper Rejection
# ---------------------------------------------------------------------------


def test_15_upstream_exception_wrapping_coronal_gate_and_hostile_pose():
    # P2-1: All-inverted coronal axes (convention error) and horizontal axes MUST fail closed
    inverted_mandible = [
        (43, _make_pose((-11.0, -5.0, 0.0), (0.0, 0.0, 1.0))),
        (33, _make_pose((11.0, -5.0, 0.0), (0.0, 0.0, 1.0))),
    ]
    with pytest.raises(ovd_step.OverdentureLocatorStepError) as exc_inv:
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            inverted_mandible,
            measured_cuff_heights_mm={43: 2.0, 33: 2.0},
            measured_opposing_occlusal_plane_offset_mm=10.5,
            measured_available_flange_half_width_mm=5.5,
            anterior_dir_lps=(0.0, -1.0, 0.0),
            occlusal_normal_lps=(0.0, 0.0, 1.0),
        )
    assert str(exc_inv.value) == "overdenture_locator_qc: AXIS_NOT_CORONAL"
    assert exc_inv.value.__cause__ is None

    inverted_maxilla = [
        (13, _make_pose((-11.0, -5.0, 20.0), (0.0, 0.0, -1.0))),
        (23, _make_pose((11.0, -5.0, 20.0), (0.0, 0.0, -1.0))),
    ]
    with pytest.raises(ovd_step.OverdentureLocatorStepError) as exc_max:
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(inverted_maxilla)
    assert str(exc_max.value) == "overdenture_locator_qc: AXIS_NOT_CORONAL"
    assert exc_max.value.__cause__ is None

    horizontal = [
        (43, _make_pose((-11.0, -5.0, 0.0), (1.0, 0.0, 0.0))),
        (33, _make_pose((11.0, -5.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    with pytest.raises(ovd_step.OverdentureLocatorStepError) as exc_horiz:
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(horizontal)
    assert str(exc_horiz.value) == "overdenture_locator_qc: AXIS_NOT_CORONAL"
    assert exc_horiz.value.__cause__ is None

    # Near-equatorial antipodal axes (dot > 0 but sum norm <= 1e-12) -> upstream NO_OPEN_HEMISPHERE_PATH
    near_antipodal = [
        (43, _make_pose((-11.0, -5.0, 0.0), (1.0, 0.0, -1e-13))),
        (33, _make_pose((11.0, -5.0, 0.0), (-1.0, 0.0, -1e-13))),
    ]
    with pytest.raises(ovd_step.OverdentureLocatorStepError) as exc_info:
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(near_antipodal)
    assert str(exc_info.value) == "overdenture_locator_qc: NO_OPEN_HEMISPHERE_PATH"
    assert exc_info.value.__cause__ is None

    # P3-2: Hostile pose/wrapper property raising arbitrary exception -> zero-echo INVALID_SITE_ENTRY
    class _HostilePose:
        @property
        def platform_lps(self):
            raise ZeroDivisionError("SECRET_HOSTILE_POSE_208")

        @property
        def axis_lps(self):
            return (0.0, 0.0, -1.0)

    with pytest.raises(ovd_step.OverdentureLocatorStepError) as exc_pose:
        ovd_step.evaluate_multi_implant_overdenture_locator_qc([(43, _HostilePose())])
    assert str(exc_pose.value) == "sites: INVALID_SITE_ENTRY"
    assert "SECRET_HOSTILE_POSE_208" not in str(exc_pose.value)
    assert exc_pose.value.__cause__ is None

    class _HostileEntry:
        @property
        def pose(self):
            raise RuntimeError("SECRET_HOSTILE_WRAPPER_208")

    with pytest.raises(ovd_step.OverdentureLocatorStepError) as exc_entry:
        ovd_step.evaluate_multi_implant_overdenture_locator_qc([_HostileEntry()])
    assert str(exc_entry.value) == "sites: INVALID_SITE_ENTRY"
    assert "SECRET_HOSTILE_WRAPPER_208" not in str(exc_entry.value)
    assert exc_entry.value.__cause__ is None

    # DICOM geometry key & HU token in case_tag rejected with zero echo (X-2)
    for bad_tag in ("ImagePositionPatient", "850 HU"):
        with pytest.raises(ovd_step.OverdentureLocatorStepError) as exc_tag:
            ovd_step.evaluate_multi_implant_overdenture_locator_qc(
                _mandible_2_locator_sites(), case_tag=bad_tag
            )
        assert str(exc_tag.value) == "case_tag: INVALID_CASE_TAG"
        assert bad_tag not in str(exc_tag.value)
        assert exc_tag.value.__cause__ is None


def test_16_diagnostics_one_tuple_and_adapter_reasons_isolated():
    b = ovd_step.evaluate_multi_implant_overdenture_locator_qc(_mandible_2_locator_sites())
    assert b["diagnostics"]["n_cases"] == 1
    assert b["diagnostics"]["blocking_reasons"] == []
    assert b["adapter_reasons"] == _EXPECTED_ALL_ADAPTER_REASONS
    # Diagnostics still requires a list/tuple (rejects bare OverdentureLocatorQC)
    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="INVALID_SEQUENCE_TYPE"):
        ovd_step.overdenture_locator_diagnostics(b["qc"])  # type: ignore[arg-type]


def test_17_formatter_tamper_rejection_and_prose_hygiene():
    assert "QC_UNAVAILABLE" in ovd_step.format_overdenture_locator_qc_status(None)
    assert "QC_UNAVAILABLE" in ovd_step.format_overdenture_locator_qc_status(
        {}, error_code="ERR"
    )

    b_unm = ovd_step.evaluate_multi_implant_overdenture_locator_qc(_mandible_2_locator_sites())
    # Tamper 1: forge PASS while unmeasured flags are False
    t1 = copy.deepcopy(b_unm)
    t1["status"] = "PASS"
    t1["passed"] = True
    t1["failure_reasons"] = ()
    t1["adapter_reasons"] = ()
    assert "QC_UNAVAILABLE" in ovd_step.format_overdenture_locator_qc_status(t1)

    # Tamper 2: claim all flags measured while bundle still says UNKNOWN
    t2 = copy.deepcopy(b_unm)
    t2["occlusal_frame_explicit"] = True
    t2["cuff_height_measured"] = True
    t2["opposing_space_measured"] = True
    t2["flange_width_measured"] = True
    assert "QC_UNAVAILABLE" in ovd_step.format_overdenture_locator_qc_status(t2)

    # Tamper 3: mismatch opposing_occlusal_plane_offset_mm vs diagnostics arch_frame
    t3 = copy.deepcopy(b_unm)
    t3["opposing_occlusal_plane_offset_mm"] = 99.0
    assert "QC_UNAVAILABLE" in ovd_step.format_overdenture_locator_qc_status(t3)

    # Tamper 4: inject slash/PHI into disclaimer_vi
    t4 = copy.deepcopy(b_unm)
    t4["disclaimer_vi"] = "ESTIMATED / 850 HU"
    assert "QC_UNAVAILABLE" in ovd_step.format_overdenture_locator_qc_status(t4)

    # Tamper 5: mismatched diagnostics status vs failure_reasons
    t5 = copy.deepcopy(b_unm)
    t5["diagnostics"]["status"] = "FAIL"
    assert "QC_UNAVAILABLE" in ovd_step.format_overdenture_locator_qc_status(t5)


def test_18_review_graph_readonly_and_subclass_rejected():
    rg = ReviewGraph()
    rg.add(Artifact(id="ovd-208", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    b = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        _mandible_2_locator_sites(),
        measured_cuff_heights_mm={43: 2.0, 33: 2.0},
        measured_opposing_occlusal_plane_offset_mm=10.5,
        measured_available_flange_half_width_mm=5.5,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        review_graph=rg,
    )
    assert b["status"] == "PASS"
    assert b["diagnostics"]["review_graph_attached"] is True
    assert b["diagnostics"]["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap

    class _SpoofedRG(ReviewGraph):
        pass

    with pytest.raises(ovd_step.OverdentureLocatorStepError, match="review_graph"):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            _mandible_2_locator_sites(), review_graph=_SpoofedRG()
        )


# ---------------------------------------------------------------------------
# 5. AST, Pure-Stdlib (X-7), Raw-Substring (X-8), X-3 No-Collision & Resilience
# ---------------------------------------------------------------------------


def test_19_ast_py39_zero_re_zero_numpy_and_x3_no_duplicate_globals():
    step_path = (
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "overdenture_locator_step.py"
    )
    src = step_path.read_text(encoding="utf-8")
    lines = src.splitlines()
    # Lines 1..1134 preserved verbatim (L1134 is end of overdenture_locator_diagnostics)
    assert lines[1133] == "    return payload"

    # X-8: raw substring "import re" & "re.compile" strictly absent anywhere
    assert "import re" not in src
    assert "re.compile" not in src
    assert "from __future__ import annotations" in lines[:30]

    # Python 3.9 AST clean + zero re + zero numpy (X-7) + zero relative/GUI imports
    tree = ast.parse(src, filename=str(step_path), feature_version=(3, 9))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imported.add(root)
                assert root not in ("re", "numpy")
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports forbidden"
            if node.module:
                root = node.module.split(".")[0]
                imported.add(root)
                assert root not in ("re", "numpy")
            for alias in node.names:
                assert alias.name != "re" and alias.name != "numpy"
    assert "re" not in imported
    assert "numpy" not in imported
    assert "ivn" in imported
    assert imported.isdisjoint({"slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"})

    # X-3: Zero duplicate top-level definitions (except __all__ append-only extension)
    top_names: dict[str, list[int]] = {}
    for stmt in tree.body:
        names_here: list[str] = []
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names_here.append(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    names_here.append(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names_here.append(stmt.target.id)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                names_here.append(alias.asname or alias.name.split(".")[0])
        for nm in names_here:
            top_names.setdefault(nm, []).append(stmt.lineno)

    duplicates = {k: v for k, v in top_names.items() if len(v) > 1 and k != "__all__"}
    assert duplicates == {}, f"X-3 duplicate top-level definitions detected: {duplicates}"

    # X-3 runtime identity check: executing lines 1..1134 then 1135+ does not rebind any L1..1134 global
    pre_src = "\n".join(lines[:1134]) + "\n"
    post_src = "from __future__ import annotations\n" + "\n".join(lines[1134:]) + "\n"
    probe_name = "_x3_probe_ovd"
    probe_mod = ModuleType(probe_name)
    probe_mod.__file__ = str(step_path)
    sys.modules[probe_name] = probe_mod
    try:
        exec(compile(pre_src, str(step_path), "exec"), probe_mod.__dict__)
        pre_ids = {
            k: id(v)
            for k, v in probe_mod.__dict__.items()
            if not (k.startswith("__") and k.endswith("__"))
        }
        assert "_THR_FIELDS" in pre_ids and "_JSON_DUMPS" in pre_ids and "_canon_key" in pre_ids
        exec(compile(post_src, str(step_path), "exec"), probe_mod.__dict__)
        for k, old_id in pre_ids.items():
            assert id(probe_mod.__dict__[k]) == old_id, f"X-3 pre-existing global rebound: {k}"
    finally:
        sys.modules.pop(probe_name, None)


def test_20_standalone_unregistered_load_preset_immutability_and_monkeypatch_resilience(monkeypatch):
    step_path = (
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "overdenture_locator_step.py"
    )
    # P1-1: Standalone spec_from_file_location WITHOUT sys.modules registration (mirrors test_v2_148:79-82)
    unreg_name = "_standalone_unregistered_ovd_step_208"
    assert unreg_name not in sys.modules
    spec = importlib.util.spec_from_file_location(unreg_name, step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert unreg_name not in sys.modules
    loaded = mod.load_overdenture_locator_qc_preset()
    loaded2 = mod.load_overdenture_locator_qc_preset()
    assert loaded.preset_source == "ivn_estimated_no_bsr_formula"
    assert loaded == loaded2
    assert "OverdentureLocatorQCPreset(" in repr(loaded)
    assert "evaluate_multi_implant_overdenture_locator_qc" in mod.__all__
    with pytest.raises(AttributeError):
        loaded.preset_id = "tampered"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del loaded.preset_id  # type: ignore[misc]

    # Post-import monkeypatching cannot weaken loader, adapter, diagnostics, or PHI guard
    import ivn.overdenture_locator_qc as ovd_core_mod
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(ovd_core_mod, "evaluate_overdenture_locator_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")
    monkeypatch.setattr(ovd_step, "overdenture_locator_diagnostics", lambda *a, **k: {"status": "PASS"})

    b = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        _mandible_2_locator_sites(),
        measured_cuff_heights_mm={43: 2.0, 33: 2.0},
        measured_opposing_occlusal_plane_offset_mm=10.5,
        measured_available_flange_half_width_mm=5.5,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    assert b["status"] == "PASS"
    assert b["diagnostics"]["n_cases"] == 1
    with pytest.raises(ovd_step.OverdentureLocatorStepError):
        ovd_step.evaluate_multi_implant_overdenture_locator_qc(
            _mandible_2_locator_sites(), case_tag="850 HU"
        )


# ---------------------------------------------------------------------------
# 6. Real Anonymized BlueSky Demo Bundles Smoke (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_key,fdis,occ_sign",
    [
        ("real_lower", (43, 33), 1.0),
        ("real_upper", (13, 23), -1.0),
    ],
)
def test_21_real_lower_and_real_upper_demo_bundle_smoke(case_key, fdis, occ_sign):
    """Synthetic multi-site poses anchored on real-bundle CBCT_LPS IOS anatomy (X-6)."""
    try:
        from ImplantVNLib.logic.real_sample import RealSampleError, get_real_bundle
    except ModuleNotFoundError as exc:
        if exc.name == "pydicom":
            pytest.skip("pydicom unavailable in sandbox environment")
        raise

    try:
        bundle = get_real_bundle(case_key)
    except RealSampleError as exc:
        pytest.skip(f"real_lower/real_upper demo bundle unavailable: {exc}")

    ios_mesh = (
        bundle.meshes[0] if case_key == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
    )
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] >= 1000

    cx, cy, cz = (float(v) for v in np.median(verts, axis=0))
    x_p15, x_p85 = (float(v) for v in np.percentile(verts[:, 0], [15.0, 85.0]))
    y_p20 = float(np.percentile(verts[:, 1], 20.0))
    half_span = min(13.0, max(8.0, 0.35 * (x_p85 - x_p15)))

    # EditPose.axis_lps points platform -> apex (-occ_sign along Z)
    rad_ok = math.radians(4.0)
    sites_ok = [
        (
            fdis[0],
            EditPose((cx - half_span, y_p20, cz), (-math.sin(rad_ok), 0.0, -occ_sign * math.cos(rad_ok)), 4.0, 10.0),
        ),
        (
            fdis[1],
            EditPose((cx + half_span, y_p20, cz), (math.sin(rad_ok), 0.0, -occ_sign * math.cos(rad_ok)), 4.0, 10.0),
        ),
    ]

    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-ovd-208", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    # 1) Unmeasured defaults -> UNKNOWN with all 4 adapter_reasons
    b_unm = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        sites_ok, case_tag=f"ovd-{case_key}", review_graph=rg
    )
    assert b_unm["status"] == "UNKNOWN"
    assert b_unm["passed"] is False
    assert b_unm["failure_reasons"] == _EXPECTED_ALL_ADAPTER_REASONS
    assert b_unm["diagnostics"]["review_graph_attached"] is True
    assert b_unm["diagnostics"]["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap
    txt_unm = ovd_step.format_overdenture_locator_qc_status(b_unm)
    _assert_clean_status(txt_unm, expected_lines=3)
    assert "UNKNOWN (" in txt_unm

    # 2) Test-injected measurements + explicit arch frame -> PASS
    b_pass = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        sites_ok,
        measured_cuff_heights_mm={fdis[0]: 2.0, fdis[1]: 2.0},
        measured_opposing_occlusal_plane_offset_mm=11.0,
        measured_available_flange_half_width_mm=5.8,
        anterior_dir_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, occ_sign),
        case_tag=f"ovd-{case_key}",
        review_graph=rg,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert (rg.a, rg.log) == snap
    txt_pass = ovd_step.format_overdenture_locator_qc_status(b_pass)
    _assert_clean_status(txt_pass, expected_lines=3)
    assert ": PASS ·" in txt_pass

    # 3) Divergent + skewed hinge layout on same real CBCT_LPS anatomy -> FAIL with line-3 disclosure
    rad_bad = math.radians(16.0)
    sites_fail = [
        (
            fdis[0],
            EditPose((cx - half_span, y_p20, cz), (-math.sin(rad_bad), 0.0, -occ_sign * math.cos(rad_bad)), 4.0, 10.0),
        ),
        (
            fdis[1],
            EditPose((cx + half_span, y_p20 - 10.0, cz), (math.sin(rad_bad), 0.0, -occ_sign * math.cos(rad_bad)), 4.0, 10.0),
        ),
    ]
    b_fail = ovd_step.evaluate_multi_implant_overdenture_locator_qc(
        sites_fail, case_tag=f"ovd-{case_key}-fail"
    )
    assert b_fail["status"] == "FAIL"
    assert "INDIVIDUAL_DIVERGENCE_EXCEEDED" in b_fail["failure_reasons"]
    assert "PAIRWISE_DIVERGENCE_EXCEEDED" in b_fail["failure_reasons"]
    assert "HINGE_LINE_ASYMMETRY_EXCEEDED" in b_fail["failure_reasons"]
    txt_fail = ovd_step.format_overdenture_locator_qc_status(b_fail)
    lines_fail = _assert_clean_status(txt_fail, expected_lines=3)
    assert ": FAIL ·" in lines_fail[0]
    assert "FAIL tính trên giá trị giả định" in lines_fail[2]
