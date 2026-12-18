"""Wave 26 Slice 4 (#209 ADAPTER-PROVISIONAL-PICKUP-QC): Pure-stdlib chairside adapter,
hardened zero-echo preset loader & clinical-honesty status formatter for V2-163 immediate
All-on-X provisional pick-up cylinder QC.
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
from types import SimpleNamespace
import unicodedata

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import frames  # noqa: E402
import ivn.phi_f06_guard as phi_guard  # noqa: E402
import ivn.provisional_pickup_qc as ppqc  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import provisional_pickup_step as pps  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402

_ALL_8_ADAPTER_REASONS = (
    "OCCLUSAL_FRAME_ASSUMED_FROM_CBCT_AXES",
    "CYLINDER_SEAT_GEOMETRY_UNMEASURED",
    "LABIAL_DIRECTION_ESTIMATED_FROM_ARCH",
    "TRIMMED_CYLINDER_HEIGHT_UNMEASURED",
    "RETENTION_GROOVES_UNMEASURED",
    "OPPOSING_OCCLUSAL_PLANE_UNMEASURED",
    "PROVISIONAL_FLANGE_WIDTH_UNMEASURED",
    "CYLINDER_MIDLINE_OFFSET_UNMEASURED",
)


def _valid_preset_dict() -> dict:
    return json.loads(pps.DEFAULT_PROVISIONAL_PICKUP_QC_PRESET.read_text(encoding="utf-8"))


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


def _allon4_mandible_sites(*, shuffled: bool = False):
    """Mandibular All-on-4 arch (axis_lps platform->apex points -Z)."""
    sites = [
        (45, _make_pose((-16.0, 4.0, 0.0), (0.0, 0.0, -1.0))),
        (42, _make_pose((-6.0, -4.0, 0.0), (0.0, 0.0, -1.0))),
        (32, _make_pose((6.0, -4.0, 0.0), (0.0, 0.0, -1.0))),
        (35, _make_pose((16.0, 4.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    if shuffled:
        return [sites[2], sites[0], sites[3], sites[1]]
    return sites


def _allon4_maxilla_sites(*, shuffled: bool = False):
    """Maxillary All-on-4 arch (axis_lps platform->apex points +Z)."""
    sites = [
        (15, _make_pose((-16.0, 4.0, 20.0), (0.0, 0.0, 1.0))),
        (12, _make_pose((-6.0, -4.0, 20.0), (0.0, 0.0, 1.0))),
        (22, _make_pose((6.0, -4.0, 20.0), (0.0, 0.0, 1.0))),
        (25, _make_pose((16.0, 4.0, 20.0), (0.0, 0.0, 1.0))),
    ]
    if shuffled:
        return [sites[1], sites[3], sites[0], sites[2]]
    return sites


def _full_measured_kwargs_mandible(n: int = 4) -> dict:
    return {
        "occlusal_up_normal_lps": (0.0, 0.0, 1.0),
        "site_cylinder_base_lift_mm": [2.0] * n,
        "site_cylinder_axes_lps": [(0.0, 0.0, 1.0)] * n,
        "site_labial_dirs_lps": [(0.0, -1.0, 0.0)] * n,
        "measured_trimmed_heights_mm": [5.5] * n,
        "measured_retention_grooves": [3] * n,
        "measured_opposing_plane_offset_mm": 10.0,
        "measured_provisional_buccolingual_half_width_mm": 5.5,
        "measured_base_buccolingual_offsets_mm": [0.0] * n,
    }


def _assert_clean_status(status_txt: str, *, expected_lines: int = 3) -> list[str]:
    assert "/" not in status_txt
    assert "\\" not in status_txt
    assert "\u00b5" not in status_txt
    assert "\u03bc" not in status_txt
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


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


class _BytesPathLike:
    def __init__(self, raw: bytes) -> None:
        self._raw = raw

    def __fspath__(self) -> bytes:
        return self._raw


class _StrPathLike:
    def __init__(self, raw: str) -> None:
        self._raw = raw

    def __fspath__(self) -> str:
        return self._raw


# =============================================================================
# 1. Preset Loader Hardening
# =============================================================================


def test_01_default_preset_load_and_disclaimer_hygiene() -> None:
    preset = pps.load_provisional_pickup_qc_preset()
    assert isinstance(preset, pps.ProvisionalPickupQCPreset)
    assert preset.schema_version == 1
    assert preset.preset_id == "provisional_pickup_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.cylinder_outer_radius_mm == 2.0
    assert preset.assumed_trimmed_height_mm == 5.0
    assert preset.assumed_retention_groove_count == 2
    assert preset.assumed_base_buccolingual_offset_mm == 0.0
    assert preset.assumed_opposing_plane_offset_mm == 10.0
    assert preset.assumed_provisional_buccolingual_half_width_mm == 5.5
    assert preset.labial_emergence_margin_deg == 75.0
    assert preset.thresholds.min_trimmed_retention_height_mm == 4.0
    assert preset.thresholds.min_retention_grooves == 2
    assert preset.thresholds.min_opposing_occlusal_clearance_mm == 1.5
    assert preset.thresholds.min_surrounding_acrylic_wall_mm == 1.5
    assert preset.thresholds.min_inter_cylinder_clearance_mm == 2.0
    assert preset.thresholds.max_labial_flare_component_cos == pytest.approx(0.258819, abs=1e-12)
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


@pytest.mark.parametrize(
    "case_kind,expected_code",
    [
        ("empty_str", "EMPTY_PRESET_PATH"),
        ("ws_str", "EMPTY_PRESET_PATH"),
        ("ws_pathlike", "EMPTY_PRESET_PATH"),
        ("raw_bytes", "INVALID_PRESET_PATH"),
        ("bytes_pathlike", "INVALID_PRESET_PATH"),
        ("int_arg", "INVALID_PRESET_PATH"),
        ("missing_file", "UNREADABLE_PRESET_FILE"),
        ("directory", "NOT_REGULAR_FILE"),
        ("leaf_symlink", "SYMLINK_PATH_REJECTED"),
        ("parent_symlink", "SYMLINK_PATH_REJECTED"),
        ("relative_symlink", "SYMLINK_PATH_REJECTED"),
        ("too_large", "PRESET_FILE_TOO_LARGE"),
        ("invalid_utf8", "INVALID_UTF8"),
    ],
)
def test_02_preset_loader_path_and_filesystem_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_kind: str, expected_code: str
) -> None:
    secret_marker = "SECRET_PHI_MARKER_987654"
    target = _write_json(tmp_path / f"{secret_marker}_valid.json", _valid_preset_dict())

    if case_kind == "empty_str":
        arg: object = ""
    elif case_kind == "ws_str":
        arg = "   \t  "
    elif case_kind == "ws_pathlike":
        arg = _StrPathLike("   ")
    elif case_kind == "raw_bytes":
        arg = os.fsencode(str(target))
    elif case_kind == "bytes_pathlike":
        arg = _BytesPathLike(os.fsencode(str(target)))
    elif case_kind == "int_arg":
        arg = 12345
    elif case_kind == "missing_file":
        arg = tmp_path / f"{secret_marker}_missing.json"
    elif case_kind == "directory":
        d = tmp_path / f"{secret_marker}_dir"
        d.mkdir()
        arg = d
    elif case_kind == "leaf_symlink":
        link = tmp_path / f"{secret_marker}_leaf.json"
        link.symlink_to(target)
        arg = link
    elif case_kind == "parent_symlink":
        real_dir = tmp_path / "real_dir"
        real_dir.mkdir()
        inner = _write_json(real_dir / "preset.json", _valid_preset_dict())
        assert inner.exists()
        link_dir = tmp_path / f"{secret_marker}_linkdir"
        link_dir.symlink_to(real_dir)
        arg = link_dir / "preset.json"
    elif case_kind == "relative_symlink":
        rel_link = tmp_path / f"{secret_marker}_rel.json"
        rel_link.symlink_to(target.name)
        monkeypatch.chdir(tmp_path)
        arg = Path(rel_link.name)
    elif case_kind == "too_large":
        big = tmp_path / f"{secret_marker}_big.json"
        big.write_bytes(b"{" + b" " * 65540 + b"}")
        arg = big
    elif case_kind == "invalid_utf8":
        bad = tmp_path / f"{secret_marker}_utf8.json"
        bad.write_bytes(b"\xff\xfe\x00\x01")
        arg = bad
    else:
        raise AssertionError(case_kind)

    with pytest.raises(pps.ProvisionalPickupStepError) as exc_info:
        pps.load_provisional_pickup_qc_preset(arg)
    msg = str(exc_info.value)
    assert expected_code in msg
    assert secret_marker not in msg
    assert exc_info.value.__cause__ is None


@pytest.mark.parametrize(
    "mutator,expected_code",
    [
        ("bad_json", "INVALID_JSON_SYNTAX"),
        ("json_list", "EXPECTED_JSON_OBJECT"),
        ("nan_const", "NON_FINITE_JSON_CONSTANT"),
        ("inf_const", "NON_FINITE_JSON_CONSTANT"),
        ("dup_key", "DUPLICATE_JSON_KEY"),
        ("extra_top", "INVALID_TOP_LEVEL_KEYS"),
        ("missing_top", "INVALID_TOP_LEVEL_KEYS"),
        ("bad_schema_v", "UNSUPPORTED_SCHEMA_VERSION"),
        ("bad_preset_id_dicom", "INVALID_PRESET_ID"),
        ("bad_source", "INVALID_PRESET_SOURCE"),
        ("bad_frame", "FRAME_MUST_BE_CBCT_LPS"),
        ("bad_confirm_false", "CONFIRMATION_MUST_BE_TRUE"),
        ("neg_zero", "NEGATIVE_ZERO_REJECTED"),
        ("bool_as_num", "INVALID_NUMERIC_PARAMETER"),
        ("bool_as_grooves", "INVALID_INTEGER_PARAMETER"),
        ("float_as_grooves", "INVALID_INTEGER_PARAMETER"),
        ("nonzero_base_off", "ASSUMED_BASE_OFFSET_MUST_BE_ZERO"),
        ("margin_90", "LABIAL_MARGIN_OUT_OF_RANGE"),
        ("extra_assumption", "INVALID_ASSUMPTIONS_SECTION"),
        ("missing_param", "INVALID_PARAMETERS_SECTION"),
        ("disclaimer_slash", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_micro", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_patient", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_email", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_phone", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_dob", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_dicom_uid", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_winpath", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_mrn", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_cccd", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_vn_name", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_hu", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_d2", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_bidi", "DISCLAIMER_POLICY_REJECTED"),
        ("disclaimer_f06_hex", "DISCLAIMER_POLICY_REJECTED"),
    ],
)
def test_03_preset_loader_schema_and_json_hardening(
    tmp_path: Path, mutator: str, expected_code: str
) -> None:
    p = tmp_path / "preset_mut.json"
    data = _valid_preset_dict()

    if mutator == "bad_json":
        p.write_text("{broken json", encoding="utf-8")
    elif mutator == "json_list":
        p.write_text("[1, 2, 3]", encoding="utf-8")
    elif mutator == "nan_const":
        txt = json.dumps(data).replace(": 5.5", ": NaN", 1)
        p.write_text(txt, encoding="utf-8")
    elif mutator == "inf_const":
        txt = json.dumps(data).replace(": 10.0", ": Infinity", 1)
        p.write_text(txt, encoding="utf-8")
    elif mutator == "dup_key":
        p.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    elif mutator == "neg_zero":
        txt = json.dumps(data).replace('"assumed_base_buccolingual_offset_mm": 0.0', '"assumed_base_buccolingual_offset_mm": -0.0')
        p.write_text(txt, encoding="utf-8")
    else:
        if mutator == "extra_top":
            data["extra"] = 1
        elif mutator == "missing_top":
            del data["parameters"]
        elif mutator == "bad_schema_v":
            data["schema_version"] = 2
        elif mutator == "bad_preset_id_dicom":
            data["preset_id"] = "image_position_patient_mm"
        elif mutator == "bad_source":
            data["preset_source"] = "bsr_observed"
        elif mutator == "bad_frame":
            data["frame"] = "RAS"
        elif mutator == "bad_confirm_false":
            data["requires_doctor_confirmation"] = False
        elif mutator == "bool_as_num":
            data["assumptions"]["cylinder_outer_radius_mm"] = True
        elif mutator == "bool_as_grooves":
            data["assumptions"]["assumed_retention_groove_count"] = True
        elif mutator == "float_as_grooves":
            data["parameters"]["min_retention_grooves"] = 2.0
        elif mutator == "nonzero_base_off":
            data["assumptions"]["assumed_base_buccolingual_offset_mm"] = 0.5
        elif mutator == "margin_90":
            data["assumptions"]["labial_emergence_margin_deg"] = 90.0
        elif mutator == "extra_assumption":
            data["assumptions"]["unexpected"] = 1.0
        elif mutator == "missing_param":
            del data["parameters"]["min_retention_grooves"]
        elif mutator == "disclaimer_slash":
            data["disclaimer_vi"] = "ESTIMATED A/B"
        elif mutator == "disclaimer_micro":
            data["disclaimer_vi"] = "ESTIMATED 50 \u00b5m"
        elif mutator == "disclaimer_f06_patient":
            data["disclaimer_vi"] = "PatientName secret"
        elif mutator == "disclaimer_f06_email":
            data["disclaimer_vi"] = "contact test@clinic.org"
        elif mutator == "disclaimer_f06_phone":
            data["disclaimer_vi"] = "sdt 0912345678"
        elif mutator == "disclaimer_f06_dob":
            data["disclaimer_vi"] = "DOB 1985-04-12"
        elif mutator == "disclaimer_f06_dicom_uid":
            data["disclaimer_vi"] = "1.2.840.10008.5.1.4.1.1.2"
        elif mutator == "disclaimer_f06_winpath":
            data["disclaimer_vi"] = "C:temp"
        elif mutator == "disclaimer_f06_mrn":
            data["disclaimer_vi"] = "MRN 123456"
        elif mutator == "disclaimer_f06_cccd":
            data["disclaimer_vi"] = "CCCD 079090001234"
        elif mutator == "disclaimer_f06_vn_name":
            data["disclaimer_vi"] = "Nguyen Van An"
        elif mutator == "disclaimer_f06_hu":
            data["disclaimer_vi"] = "Mat do xuong 850 HU"
        elif mutator == "disclaimer_f06_d2":
            data["disclaimer_vi"] = "Xuong loai D2 bone"
        elif mutator == "disclaimer_f06_bidi":
            data["disclaimer_vi"] = "An toan \u202e bi an"
        elif mutator == "disclaimer_f06_hex":
            data["disclaimer_vi"] = "0123456789abcdef0123456789abcdef"
        else:
            raise AssertionError(mutator)
        _write_json(p, data)

    with pytest.raises(pps.ProvisionalPickupStepError) as exc_info:
        pps.load_provisional_pickup_qc_preset(p)
    assert expected_code in str(exc_info.value)
    assert exc_info.value.__cause__ is None


# =============================================================================
# 2. Rule 5 Clinical Honesty Matrix (Opus X-5, 209-1, 209-2)
# =============================================================================


@pytest.mark.parametrize("arch_name", ["mandible", "maxilla"])
def test_04_rule5_unmeasured_engine_pass_downgrades_to_unknown(arch_name: str) -> None:
    sites = _allon4_mandible_sites() if arch_name == "mandible" else _allon4_maxilla_sites()
    res = pps.evaluate_multi_implant_provisional_pickup_qc(sites)

    assert res["diagnostics"]["status"] == "PASS"
    assert res["status"] == "UNKNOWN"
    assert res["passed"] is False
    assert res["adapter_reasons"] == _ALL_8_ADAPTER_REASONS
    assert res["failure_reasons"] == _ALL_8_ADAPTER_REASONS
    assert res["arch"] == arch_name
    assert res["ordering_mode"] == "canonical_fdi_arch"

    txt = pps.format_provisional_pickup_qc_status(res)
    lines = _assert_clean_status(txt)
    assert "UNKNOWN (" in lines[0]
    assert "CYLINDER_SEAT_GEOMETRY_UNMEASURED" in lines[0]
    assert "ống pick-up đặt trên tâm bệ implant, chưa cộng chiều cao trụ MUA" in lines[2]


def test_05_rule5_unmeasured_engine_fail_preserves_fail_and_discloses_assumptions() -> None:
    # Crowded mandible platforms 4.5 mm apart with outer_radius=2.0 -> inter-cylinder clearance 0.5 < 2.0 FAIL!
    crowded_sites = [
        (45, _make_pose((-6.75, 0.0, 0.0), (0.0, 0.0, -1.0))),
        (42, _make_pose((-2.25, -2.0, 0.0), (0.0, 0.0, -1.0))),
        (32, _make_pose((2.25, -2.0, 0.0), (0.0, 0.0, -1.0))),
        (35, _make_pose((6.75, 0.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    res = pps.evaluate_multi_implant_provisional_pickup_qc(crowded_sites)

    assert res["status"] == "FAIL"
    assert res["passed"] is False
    assert res["failure_reasons"] == ("INTER_CYLINDER_COLLISION_OR_CROWDING",)
    assert res["adapter_reasons"] == _ALL_8_ADAPTER_REASONS

    txt = pps.format_provisional_pickup_qc_status(res)
    lines = _assert_clean_status(txt)
    assert ": FAIL ·" in lines[0]
    assert "INTER_CYLINDER_COLLISION_OR_CROWDING" in lines[1]
    assert "FAIL tính trên giá trị giả định" in lines[2]
    assert "ống pick-up đặt trên tâm bệ implant, chưa cộng chiều cao trụ MUA" in lines[2]


def test_06_rule5_partial_measurements_and_all_measured_pass() -> None:
    sites = _allon4_mandible_sites()
    full_kw = _full_measured_kwargs_mandible()

    # All 8 explicit geometry & measurements supplied -> PASS!
    res_pass = pps.evaluate_multi_implant_provisional_pickup_qc(sites, **full_kw)
    assert res_pass["status"] == "PASS"
    assert res_pass["passed"] is True
    assert res_pass["failure_reasons"] == ()
    assert res_pass["adapter_reasons"] == ()
    lines_pass = _assert_clean_status(pps.format_provisional_pickup_qc_status(res_pass))
    assert ": PASS ·" in lines_pass[0]
    assert "Thông số đo đầy đủ" in lines_pass[2]

    # Omitting ANY single geometry or measurement downgrades PASS -> UNKNOWN with exact reason!
    omit_map = [
        ("occlusal_up_normal_lps", "OCCLUSAL_FRAME_ASSUMED_FROM_CBCT_AXES"),
        ("site_cylinder_base_lift_mm", "CYLINDER_SEAT_GEOMETRY_UNMEASURED"),
        ("site_cylinder_axes_lps", "CYLINDER_SEAT_GEOMETRY_UNMEASURED"),
        ("site_labial_dirs_lps", "LABIAL_DIRECTION_ESTIMATED_FROM_ARCH"),
        ("measured_trimmed_heights_mm", "TRIMMED_CYLINDER_HEIGHT_UNMEASURED"),
        ("measured_retention_grooves", "RETENTION_GROOVES_UNMEASURED"),
        ("measured_opposing_plane_offset_mm", "OPPOSING_OCCLUSAL_PLANE_UNMEASURED"),
        ("measured_provisional_buccolingual_half_width_mm", "PROVISIONAL_FLANGE_WIDTH_UNMEASURED"),
        ("measured_base_buccolingual_offsets_mm", "CYLINDER_MIDLINE_OFFSET_UNMEASURED"),
    ]
    for omitted_key, expected_reason in omit_map:
        kw = dict(full_kw)
        kw.pop(omitted_key)
        res = pps.evaluate_multi_implant_provisional_pickup_qc(sites, **kw)
        assert res["status"] == "UNKNOWN", f"omitting {omitted_key} must NOT yield PASS"
        assert res["passed"] is False
        assert res["adapter_reasons"] == (expected_reason,)
        assert res["failure_reasons"] == (expected_reason,)
        lines = _assert_clean_status(pps.format_provisional_pickup_qc_status(res))
        assert expected_reason in lines[0]


# =============================================================================
# 3. Geometry, MUA Seat Lift (209-1), Opposing Plane (209-4), Labial Tangent & X-4
# =============================================================================


def test_07_mua_seat_lift_cylinder_axis_and_opposing_plane_analytical() -> None:
    sites = _allon4_mandible_sites()
    kw = _full_measured_kwargs_mandible()
    kw.pop("measured_opposing_plane_offset_mm")

    # 1. Absolute opposing plane at z = 8.0: lift=0.0 -> clearance = 8.0 - 5.5 = 2.5 (PASS).
    kw_no_lift = dict(kw, site_cylinder_base_lift_mm=[0.0] * 4, measured_opposing_plane_point_lps=(0.0, 0.0, 8.0))
    res_no_lift = pps.evaluate_multi_implant_provisional_pickup_qc(sites, **kw_no_lift)
    assert res_no_lift["status"] == "PASS"
    assert res_no_lift["qc"].min_opposing_clearance_mm == pytest.approx(2.5, abs=1e-12)

    # 2. Adding MUA seat lift = 2.0 mm raises base_center_lps to z=2.0 -> clearance = 8.0 - 7.5 = 0.5 < 1.5 (FAIL!).
    kw_lift = dict(kw, site_cylinder_base_lift_mm=[2.0] * 4, measured_opposing_plane_point_lps=(0.0, 0.0, 8.0))
    res_lift = pps.evaluate_multi_implant_provisional_pickup_qc(sites, **kw_lift)
    assert res_lift["status"] == "FAIL"
    assert res_lift["failure_reasons"] == ("OPPOSING_OCCLUSAL_INTERFERENCE",)
    assert res_lift["qc"].min_opposing_clearance_mm == pytest.approx(0.5, abs=1e-12)
    for cyl in res_lift["qc"].cylinders:
        assert cyl.base_center_lps[2] == pytest.approx(2.0, abs=1e-12)

    # 3. Opus 209-4: Scalar offset measured_opposing_plane_offset_mm uses mean_seat INCLUDING base lift!
    kw_off = dict(_full_measured_kwargs_mandible(), site_cylinder_base_lift_mm=[2.5] * 4, measured_opposing_plane_offset_mm=10.0)
    res_off = pps.evaluate_multi_implant_provisional_pickup_qc(sites, **kw_off)
    assert res_off["status"] == "PASS"
    assert res_off["qc"].envelope.opposing_plane_point_lps[2] == pytest.approx(12.5, abs=1e-12)
    assert res_off["qc"].min_opposing_clearance_mm == pytest.approx(4.5, abs=1e-12)

    # 4. Angled MUA cylinder axis (20 deg labially) overrides vertical implant axis -> labial FAIL!
    ang = math.radians(20.0)
    flared_axis = (0.0, -math.sin(ang), math.cos(ang))
    kw_flare = dict(_full_measured_kwargs_mandible(), site_cylinder_axes_lps=[flared_axis] * 4)
    res_flare = pps.evaluate_multi_implant_provisional_pickup_qc(sites, **kw_flare)
    assert res_flare["status"] == "FAIL"
    assert "LABIAL_ESTHETIC_EMERGENCE_VIOLATION" in res_flare["failure_reasons"]
    assert res_flare["qc"].min_labial_emergence_angle_deg == pytest.approx(70.0, abs=1e-10)

    # 5. Ambiguous opposing plane spec (both scalar offset and 3D point) fails closed!
    with pytest.raises(pps.ProvisionalPickupStepError, match="AMBIGUOUS_OPPOSING_PLANE_SPEC"):
        pps.evaluate_multi_implant_provisional_pickup_qc(
            sites,
            measured_opposing_plane_offset_mm=10.0,
            measured_opposing_plane_point_lps=(0.0, 0.0, 10.0),
        )


def test_08_curved_arch_labial_normal_mandible_and_maxilla() -> None:
    # Mandible All-on-4: 45=(-16,4,0), 42=(-6,-4,0), 32=(6,-4,0), 35=(16,4,0).
    res_mand = pps.evaluate_multi_implant_provisional_pickup_qc(_allon4_mandible_sites())
    cyl_by_id = {c["site_id"]: c for c in res_mand["diagnostics"]["cases"][0]["cylinders"]}
    # Distal right (FDI-45): t = (+10, -8, 0), t x (0,0,1) = (-8, -10, 0) -> outward right-anterior!
    lab_45 = cyl_by_id["FDI-45"]["labial_unit_lps"]
    assert lab_45[0] < -0.5 and lab_45[1] < -0.5 and abs(lab_45[2]) < 1e-12
    # Distal left (FDI-35): t = (+10, +8, 0), t x (0,0,1) = (+8, -10, 0) -> outward left-anterior!
    lab_35 = cyl_by_id["FDI-35"]["labial_unit_lps"]
    assert lab_35[0] > 0.5 and lab_35[1] < -0.5 and abs(lab_35[2]) < 1e-12
    # Anterior (FDI-42, FDI-32): negative Y (anterior/labial)!
    assert cyl_by_id["FDI-42"]["labial_unit_lps"][1] < -0.8
    assert cyl_by_id["FDI-32"]["labial_unit_lps"][1] < -0.8

    # Maxilla All-on-4: u_occ = (0,0,-1), u_occ x t must ALSO point outward buccal/labial (-Y anterior)!
    res_max = pps.evaluate_multi_implant_provisional_pickup_qc(_allon4_maxilla_sites())
    cyl_max = {c["site_id"]: c for c in res_max["diagnostics"]["cases"][0]["cylinders"]}
    assert cyl_max["FDI-15"]["labial_unit_lps"][0] < -0.5 and cyl_max["FDI-15"]["labial_unit_lps"][1] < -0.5
    assert cyl_max["FDI-25"]["labial_unit_lps"][0] > 0.5 and cyl_max["FDI-25"]["labial_unit_lps"][1] < -0.5
    assert cyl_max["FDI-12"]["labial_unit_lps"][1] < -0.8
    assert cyl_max["FDI-22"]["labial_unit_lps"][1] < -0.8


def test_09_coronal_axis_flip_and_non_coronal_error_mapping() -> None:
    # Wrong-sign mandible implant axis_lps=(0,0,+1) -> negated coronal is (0,0,-1) -> CYLINDER_AXIS_NOT_CORONAL!
    bad_sites = [
        (42, _make_pose((-6.0, -4.0, 0.0), (0.0, 0.0, 1.0))),
        (32, _make_pose((6.0, -4.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    with pytest.raises(pps.ProvisionalPickupStepError, match="CYLINDER_AXIS_NOT_CORONAL") as exc1:
        pps.evaluate_multi_implant_provisional_pickup_qc(bad_sites)
    assert exc1.value.__cause__ is None

    # Explicit apically-directed site_cylinder_axes_lps -> CYLINDER_AXIS_NOT_CORONAL!
    good_sites = _allon4_mandible_sites()
    with pytest.raises(pps.ProvisionalPickupStepError, match="CYLINDER_AXIS_NOT_CORONAL") as exc2:
        pps.evaluate_multi_implant_provisional_pickup_qc(
            good_sites,
            site_cylinder_axes_lps=[(0.0, 0.0, -1.0)] * 4,
        )
    assert exc2.value.__cause__ is None

    # Explicit labial_dir parallel to occlusal normal -> LABIAL_PARALLEL_TO_OCCLUSAL_NORMAL!
    with pytest.raises(pps.ProvisionalPickupStepError, match="LABIAL_PARALLEL_TO_OCCLUSAL_NORMAL") as exc3:
        pps.evaluate_multi_implant_provisional_pickup_qc(
            good_sites,
            site_labial_dirs_lps=[(0.0, 0.0, 1.0)] * 4,
        )
    assert exc3.value.__cause__ is None


def test_10_retention_grooves_exact_int_validation() -> None:
    sites = _allon4_mandible_sites()
    base_kw = _full_measured_kwargs_mandible()

    for bad_grooves in ([True, 2, 2, 2], [np.bool_(True), 2, 2, 2], [2.0, 2, 2, 2], [-1, 2, 2, 2], [10_001, 2, 2, 2]):
        kw = dict(base_kw, measured_retention_grooves=bad_grooves)
        with pytest.raises(pps.ProvisionalPickupStepError, match="INVALID_EXACT_INT"):
            pps.evaluate_multi_implant_provisional_pickup_qc(sites, **kw)

    # NumPy int64 accepted and grooves=1 -> FAIL (INSUFFICIENT_RETENTION_GROOVES).
    kw_low = dict(base_kw, measured_retention_grooves=[np.int64(3), np.int64(1), np.int64(3), np.int64(3)])
    res = pps.evaluate_multi_implant_provisional_pickup_qc(sites, **kw_low)
    assert res["status"] == "FAIL"
    assert res["failure_reasons"] == ("INSUFFICIENT_RETENTION_GROOVES",)
    assert res["qc"].min_retention_grooves_observed == 1


def test_11_fdi_permutation_invariance_and_positional_vs_mapping_alignment() -> None:
    sites_canon = _allon4_mandible_sites(shuffled=False)  # [45, 42, 32, 35]
    sites_shuf = _allon4_mandible_sites(shuffled=True)    # [32, 45, 35, 42]

    # Positional sequence aligns with caller sites BEFORE canonical FDI sort!
    # Put unique height 6.75 on FDI-35: index 3 in canon, index 2 in shuffled.
    kw_canon = dict(_full_measured_kwargs_mandible(), measured_trimmed_heights_mm=[5.0, 5.2, 5.4, 6.75])
    kw_shuf = dict(_full_measured_kwargs_mandible(), measured_trimmed_heights_mm=[5.4, 5.0, 6.75, 5.2])
    res_c = pps.evaluate_multi_implant_provisional_pickup_qc(sites_canon, **kw_canon)
    res_s = pps.evaluate_multi_implant_provisional_pickup_qc(sites_shuf, **kw_shuf)

    assert res_c["ordered_site_ids"] == ("FDI-45", "FDI-42", "FDI-32", "FDI-35")
    assert res_s["ordered_site_ids"] == res_c["ordered_site_ids"]
    h_c = {c.site_id: c.trimmed_height_mm for c in res_c["qc"].cylinders}
    h_s = {c.site_id: c.trimmed_height_mm for c in res_s["qc"].cylinders}
    assert h_c == h_s == {"FDI-45": 5.0, "FDI-42": 5.2, "FDI-32": 5.4, "FDI-35": 6.75}

    # Mapping keyed by int FDI or "FDI-<n>" string produces identical result.
    kw_map = dict(
        _full_measured_kwargs_mandible(),
        measured_trimmed_heights_mm={45: 5.0, "FDI-42": 5.2, 32: 5.4, "FDI-35": 6.75},
    )
    res_m = pps.evaluate_multi_implant_provisional_pickup_qc(sites_shuf, **kw_map)
    assert {c.site_id: c.trimmed_height_mm for c in res_m["qc"].cylinders} == h_c

    # Duplicate mapping key (both 45 and "FDI-45") rejected!
    kw_dup = dict(
        _full_measured_kwargs_mandible(),
        measured_trimmed_heights_mm={45: 5.0, "FDI-45": 5.2, 32: 5.4, 35: 6.75},
    )
    with pytest.raises(pps.ProvisionalPickupStepError, match="DUPLICATE_SITE_KEY"):
        pps.evaluate_multi_implant_provisional_pickup_qc(sites_canon, **kw_dup)


def test_12_custom_ids_single_site_and_validation_rejections() -> None:
    custom_sites = [
        ("MUA-B", _make_pose((-10.0, 0.0, 0.0), (0.0, 0.0, -1.0))),
        ("MUA-A", _make_pose((10.0, 0.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    # Custom IDs without occlusal normal -> MISSING_OCCLUSAL_NORMAL.
    with pytest.raises(pps.ProvisionalPickupStepError, match="MISSING_OCCLUSAL_NORMAL"):
        pps.evaluate_multi_implant_provisional_pickup_qc(custom_sites)

    # Custom IDs without labial dirs -> MISSING_LABIAL_DIRECTION.
    with pytest.raises(pps.ProvisionalPickupStepError, match="MISSING_LABIAL_DIRECTION"):
        pps.evaluate_multi_implant_provisional_pickup_qc(
            custom_sites, occlusal_up_normal_lps=(0.0, 0.0, 1.0)
        )

    # Custom IDs with explicit geometry -> preserves caller_sequence & passes cleanly.
    res_cust = pps.evaluate_multi_implant_provisional_pickup_qc(
        custom_sites, **_full_measured_kwargs_mandible(n=2)
    )
    assert res_cust["status"] == "PASS"
    assert res_cust["ordering_mode"] == "caller_sequence"
    assert res_cust["ordered_site_ids"] == ("MUA-B", "MUA-A")
    lines_c = _assert_clean_status(pps.format_provisional_pickup_qc_status(res_cust))
    assert "trình tự đầu vào tùy chỉnh" in lines_c[2]

    # Single-site FDI without labial dir fails closed; with explicit labial dir passes (min_inter=None).
    single = [(42, _make_pose((0.0, -4.0, 0.0), (0.0, 0.0, -1.0)))]
    with pytest.raises(pps.ProvisionalPickupStepError, match="MISSING_LABIAL_DIRECTION"):
        pps.evaluate_multi_implant_provisional_pickup_qc(single)
    res_one = pps.evaluate_multi_implant_provisional_pickup_qc(single, **_full_measured_kwargs_mandible(n=1))
    assert res_one["status"] == "PASS"
    assert res_one["qc"].min_inter_cylinder_clearance_mm is None
    lines_1 = _assert_clean_status(pps.format_provisional_pickup_qc_status(res_one))
    assert "không áp dụng (1 trụ)" in lines_1[1]

    # Reject mixed FDI + custom, mixed arch, deciduous FDI, NFC/NFD dup ID, DICOM key, coincident platforms, 0 or 17 sites.
    with pytest.raises(pps.ProvisionalPickupStepError, match="MIXED_FDI_AND_CUSTOM_IDS"):
        pps.evaluate_multi_implant_provisional_pickup_qc(
            [(42, _make_pose((-5, 0, 0))), ("MUA-1", _make_pose((5, 0, 0)))]
        )
    with pytest.raises(pps.ProvisionalPickupStepError, match="MIXED_ARCH_FDI_REJECTED"):
        pps.evaluate_multi_implant_provisional_pickup_qc(
            [(42, _make_pose((-5, 0, 0))), (12, _make_pose((5, 0, 0)))]
        )
    with pytest.raises(pps.ProvisionalPickupStepError, match="INVALID_PERMANENT_FDI"):
        pps.evaluate_multi_implant_provisional_pickup_qc([(51, _make_pose((0, 0, 0)))])
    nfc = unicodedata.normalize("NFC", "Răng-1")
    nfd = unicodedata.normalize("NFD", "Răng-1")
    with pytest.raises(pps.ProvisionalPickupStepError, match="DUPLICATE_SITE_ID"):
        pps.evaluate_multi_implant_provisional_pickup_qc(
            [(nfc, _make_pose((-5, 0, 0))), (nfd, _make_pose((5, 0, 0)))]
        )
    with pytest.raises(pps.ProvisionalPickupStepError, match="INVALID_SITE_ID"):
        pps.evaluate_multi_implant_provisional_pickup_qc([("image_position_patient_mm", _make_pose((0, 0, 0)))])
    with pytest.raises(pps.ProvisionalPickupStepError, match="INVALID_CASE_TAG"):
        pps.evaluate_multi_implant_provisional_pickup_qc(
            _allon4_mandible_sites(), case_tag="image_orientation_patient"
        )
    with pytest.raises(pps.ProvisionalPickupStepError, match="COINCIDENT_PLATFORMS"):
        pps.evaluate_multi_implant_provisional_pickup_qc(
            [(42, _make_pose((0.0, 0.0, 0.0))), (32, _make_pose((1e-7, 0.0, 0.0)))]
        )
    with pytest.raises(pps.ProvisionalPickupStepError, match="AT_LEAST_1_SITE_REQUIRED"):
        pps.evaluate_multi_implant_provisional_pickup_qc([])
    sites_17 = [(f"S-{i:02d}", _make_pose((float(i * 10), 0.0, 0.0))) for i in range(17)]
    with pytest.raises(pps.ProvisionalPickupStepError, match="TOO_MANY_SITES"):
        pps.evaluate_multi_implant_provisional_pickup_qc(sites_17)


def test_13_duck_typed_poses_editpose_implantplan_and_numpy_types() -> None:
    edit_pose = EditPose(
        platform_lps=(-10.0, -4.0, 0.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
    )
    implant_plan = ImplantPlan(
        implant_kind="standard",
        platform_lps=(10.0, -4.0, 0.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
        graft_type="none",
    )
    wrapper = SimpleNamespace(fdi=42, pose=edit_pose)
    np_site = SimpleNamespace(
        fdi=35,
        platform_lps=np.array([18.0, 4.0, 0.0], dtype=np.float32),
        axis_lps=np.array([0, 0, -1], dtype=np.int64),
    )

    res = pps.evaluate_multi_implant_provisional_pickup_qc(
        [wrapper, (32, implant_plan), np_site],
        occlusal_up_normal_lps=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        site_cylinder_base_lift_mm=[np.float32(2.0), np.float64(2.0), np.int32(2)],
        site_cylinder_axes_lps=[np.array([0.0, 0.0, 1.0], dtype=np.float32)] * 3,
        site_labial_dirs_lps=[np.array([0.0, -1.0, 0.0], dtype=np.float64)] * 3,
        measured_trimmed_heights_mm=[np.float32(5.5)] * 3,
        measured_retention_grooves=[np.int64(3)] * 3,
        measured_opposing_plane_offset_mm=np.float64(10.0),
        measured_provisional_buccolingual_half_width_mm=np.float32(5.5),
        measured_base_buccolingual_offsets_mm=[np.float32(0.0)] * 3,
    )
    assert res["status"] == "PASS"
    assert res["ordered_site_ids"] == ("FDI-42", "FDI-32", "FDI-35")

    # Reject bool ndarray and 2D ndarray.
    with pytest.raises(pps.ProvisionalPickupStepError, match="INVALID_VEC3"):
        pps.evaluate_multi_implant_provisional_pickup_qc(
            [(42, SimpleNamespace(platform_lps=np.array([True, False, True]), axis_lps=(0, 0, -1)))]
        )
    with pytest.raises(pps.ProvisionalPickupStepError, match="INVALID_VEC3"):
        pps.evaluate_multi_implant_provisional_pickup_qc(
            [(42, SimpleNamespace(platform_lps=np.zeros((1, 3)), axis_lps=(0, 0, -1)))]
        )


def test_14_se3_invariance_1000mm() -> None:
    sites = _allon4_mandible_sites()
    kw = _full_measured_kwargs_mandible()
    kw.pop("measured_opposing_plane_offset_mm")
    kw["measured_opposing_plane_point_lps"] = (0.0, 0.0, 12.0)

    base = pps.evaluate_multi_implant_provisional_pickup_qc(sites, **kw)
    assert base["status"] == "PASS"

    shifts = (
        (1000.0, -750.0, 620.0),
        (-1120.0, 840.0, -530.0),
        (510.0, 1080.0, -920.0),
        (-680.0, -950.0, 1150.0),
    )
    for seed, shift in zip((2091, 2092, 2093, 2094), shifts):
        tf = np.eye(4, dtype=np.float64)
        rot = Rotation.random(random_state=seed).as_matrix()
        tf[:3, :3] = rot
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        t_vec = tf[:3, 3]

        t_sites = [
            (
                fdi,
                _make_pose(
                    tuple((rot @ np.asarray(p.platform_lps) + t_vec).tolist()),
                    tuple((rot @ np.asarray(p.axis_lps)).tolist()),
                ),
            )
            for fdi, p in sites
        ]
        t_kw = dict(
            kw,
            occlusal_up_normal_lps=tuple((rot @ np.asarray(kw["occlusal_up_normal_lps"])).tolist()),
            site_cylinder_axes_lps=[tuple((rot @ np.asarray(a)).tolist()) for a in kw["site_cylinder_axes_lps"]],
            site_labial_dirs_lps=[tuple((rot @ np.asarray(d)).tolist()) for d in kw["site_labial_dirs_lps"]],
            measured_opposing_plane_point_lps=tuple(
                (rot @ np.asarray(kw["measured_opposing_plane_point_lps"]) + t_vec).tolist()
            ),
        )
        res_t = pps.evaluate_multi_implant_provisional_pickup_qc(t_sites, **t_kw)
        assert res_t["status"] == base["status"]
        assert res_t["failure_reasons"] == base["failure_reasons"]
        assert abs(res_t["qc"].min_opposing_clearance_mm - base["qc"].min_opposing_clearance_mm) < 1e-10
        assert abs(res_t["qc"].min_acrylic_wall_mm - base["qc"].min_acrylic_wall_mm) < 1e-10
        assert abs(
            res_t["qc"].min_inter_cylinder_clearance_mm - base["qc"].min_inter_cylinder_clearance_mm
        ) < 1e-10
        assert abs(res_t["qc"].min_labial_emergence_angle_deg - base["qc"].min_labial_emergence_angle_deg) < 1e-10


# =============================================================================
# 4. Formatter Tamper Rejection, ReviewGraph, AST (X-3/X-7/X-8) & Monkeypatch
# =============================================================================


@pytest.mark.parametrize(
    "tamper_kind",
    [
        "none_bundle",
        "error_code",
        "forged_pass_while_unmeasured",
        "flipped_passed_bool",
        "stripped_adapter_reasons",
        "unknown_adapter_reason",
        "mismatched_failure_reasons",
        "tampered_diag_status",
        "tampered_case0_status",
        "nan_metric",
        "bad_disclaimer_slash",
    ],
)
def test_15_formatter_tamper_rejection(tamper_kind: str) -> None:
    if tamper_kind == "none_bundle":
        assert "UNKNOWN (QC_UNAVAILABLE)" in pps.format_provisional_pickup_qc_status(None)
        return
    base = pps.evaluate_multi_implant_provisional_pickup_qc(_allon4_mandible_sites())
    if tamper_kind == "error_code":
        assert "UNKNOWN (QC_UNAVAILABLE)" in pps.format_provisional_pickup_qc_status(base, error_code="ERR")
        return

    b = copy.deepcopy(base)
    if tamper_kind == "forged_pass_while_unmeasured":
        b["status"] = "PASS"
        b["passed"] = True
        b["failure_reasons"] = ()
    elif tamper_kind == "flipped_passed_bool":
        b["passed"] = True
    elif tamper_kind == "stripped_adapter_reasons":
        b["adapter_reasons"] = ()
    elif tamper_kind == "unknown_adapter_reason":
        b["adapter_reasons"] = ("FAKE_REASON",)
    elif tamper_kind == "mismatched_failure_reasons":
        b["failure_reasons"] = ("TRIMMED_CYLINDER_HEIGHT_UNMEASURED",)
    elif tamper_kind == "tampered_diag_status":
        b["diagnostics"]["status"] = "FAIL"
    elif tamper_kind == "tampered_case0_status":
        b["diagnostics"]["cases"][0]["status"] = "FAIL"
    elif tamper_kind == "nan_metric":
        b["diagnostics"]["min_opposing_clearance_mm_overall"] = float("nan")
    elif tamper_kind == "bad_disclaimer_slash":
        b["disclaimer_vi"] = "ESTIMATED A/B"
    else:
        raise AssertionError(tamper_kind)

    out = pps.format_provisional_pickup_qc_status(b)
    assert out == pps._a209_UNKNOWN_PICKUP_QC_STATUS
    _assert_clean_status(out, expected_lines=1)


def test_16_review_graph_read_only_and_subclass_rejected() -> None:
    rg = ReviewGraph()
    rg.add(Artifact(id="plan-1", kind="implant_plan", state="draft_ai"))
    snap_before = copy.deepcopy(rg.__dict__)

    res = pps.evaluate_multi_implant_provisional_pickup_qc(
        _allon4_mandible_sites(), review_graph=rg
    )
    assert res["status"] == "UNKNOWN"
    assert rg.__dict__ == snap_before

    class EvilReviewGraph(ReviewGraph):
        pass

    with pytest.raises(pps.ProvisionalPickupStepError, match="MUST_BE_REVIEW_GRAPH_OR_NONE"):
        pps.evaluate_multi_implant_provisional_pickup_qc(
            _allon4_mandible_sites(), review_graph=EvilReviewGraph()
        )


def test_17_ast_py39_pure_stdlib_zero_numpy_zero_re_and_x3_no_duplicate_globals() -> None:
    step_path = _EXT_DIR / "ImplantVNLib" / "logic" / "provisional_pickup_step.py"
    src = step_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(step_path), feature_version=(3, 9))

    assert "import re" not in src
    assert "re.compile" not in src
    assert "numpy" not in pps.__dict__

    forbidden_roots = {"re", "numpy", "slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden_roots, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports forbidden"
            if node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, f"Forbidden from-import: {node.module}"

    # Opus X-3: ZERO duplicate top-level definitions (except append-only `__all__`).
    top_defs: list[tuple[str, int]] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_defs.append((stmt.name, stmt.lineno))
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    top_defs.append((tgt.id, stmt.lineno))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            top_defs.append((stmt.target.id, stmt.lineno))
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                bound = alias.asname if alias.asname else alias.name.split(".")[0]
                top_defs.append((bound, stmt.lineno))

    seen: dict[str, int] = {}
    duplicates: list[tuple[str, int, int]] = []
    for name, lineno in top_defs:
        if name == "__all__":
            continue
        if name in seen:
            duplicates.append((name, seen[name], lineno))
        else:
            seen[name] = lineno
    assert duplicates == [], f"X-3 duplicate top-level definitions detected: {duplicates}"

    # Verify lines 1-879 pre-existing global names are NEVER rebound after line 879.
    pre_names = {name for name, ln in top_defs if ln <= 879 and name != "__all__"}
    post_names = {name for name, ln in top_defs if ln > 879 and name != "__all__"}
    assert pre_names.isdisjoint(post_names), f"X-3 collision: {pre_names & post_names}"


def test_18_standalone_importlib_load_and_post_import_monkeypatch_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step_path = _EXT_DIR / "ImplantVNLib" / "logic" / "provisional_pickup_step.py"
    # Unregistered standalone spec_from_file_location load (NO sys.modules[...] assignment!):
    # catches P1-class @dataclass + `from __future__ import annotations` crash when unregistered.
    mod_name = "_a209_unregistered_standalone_provisional_pickup_step"
    assert mod_name not in sys.modules
    spec = importlib.util.spec_from_file_location(mod_name, str(step_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod_name not in sys.modules

    # Verify ProvisionalPickupQCPreset immutability, equality, hash, and repr.
    preset_a = mod.load_provisional_pickup_qc_preset()
    preset_b = mod.load_provisional_pickup_qc_preset()
    assert preset_a == preset_b
    assert hash(preset_a) == hash(preset_b)
    assert "provisional_pickup_qc_ivn_v1" in repr(preset_a)
    with pytest.raises(AttributeError):
        preset_a.preset_id = "tampered"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del preset_a.preset_id  # type: ignore[misc]

    # Post-import monkeypatch attack against json.loads, phi_guard, engine, and module helpers.
    monkeypatch.setattr(json, "loads", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("HACK")))
    monkeypatch.setattr(
        phi_guard, "validate_clean_identifier", lambda *a, **kw: "BYPASSED"
    )
    monkeypatch.setattr(
        ppqc, "evaluate_provisional_pickup_qc", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("HACK"))
    )
    monkeypatch.setattr(
        mod, "provisional_pickup_diagnostics", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("HACK"))
    )

    preset = mod.load_provisional_pickup_qc_preset()
    assert preset.preset_id == "provisional_pickup_qc_ivn_v1"

    res = mod.evaluate_multi_implant_provisional_pickup_qc(
        _allon4_mandible_sites(), **_full_measured_kwargs_mandible()
    )
    assert res["status"] == "PASS"
    _assert_clean_status(mod.format_provisional_pickup_qc_status(res))


# =============================================================================
# 5. Real Anonymized BlueSky Demo Bundles Smoke (real_lower & real_upper, Opus X-6)
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_19_real_lower_and_real_upper_provisional_pickup_smoke(case_key: str) -> None:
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

    ios_mesh = bundle.meshes[0] if case_key == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    assert len(verts) >= 1000

    # Synthesize multi-site All-on-4 poses on real-bundle CBCT_LPS anatomy.
    cx, cy, cz = (float(v) for v in np.median(verts, axis=0))
    x_p15, x_p85 = (float(v) for v in np.percentile(verts[:, 0], [15.0, 85.0]))
    y_p20 = float(np.percentile(verts[:, 1], 20.0))
    half_distal = min(18.0, max(12.0, 0.38 * (x_p85 - x_p15)))
    half_ant = min(8.0, max(5.0, 0.45 * half_distal))

    is_lower = case_key == "real_lower"
    fdis = (45, 42, 32, 35) if is_lower else (15, 12, 22, 25)
    # platform->apex axis_lps points -Z for mandible, +Z for maxilla.
    imp_axis = (0.0, 0.0, -1.0) if is_lower else (0.0, 0.0, 1.0)
    occ_up = (0.0, 0.0, 1.0) if is_lower else (0.0, 0.0, -1.0)

    sites = [
        (fdis[0], _make_pose((cx - half_distal, y_p20 + 6.0, cz), imp_axis)),
        (fdis[1], _make_pose((cx - half_ant, y_p20 - 2.0, cz), imp_axis)),
        (fdis[2], _make_pose((cx + half_ant, y_p20 - 2.0, cz), imp_axis)),
        (fdis[3], _make_pose((cx + half_distal, y_p20 + 6.0, cz), imp_axis)),
    ]

    # 1. Unmeasured -> UNKNOWN with all 8 adapter_reasons & clean Vietnamese status.
    res_unk = pps.evaluate_multi_implant_provisional_pickup_qc(sites, case_tag=f"REAL-{case_key.upper()}-UNK")
    assert res_unk["status"] == "UNKNOWN"
    assert res_unk["passed"] is False
    assert res_unk["adapter_reasons"] == _ALL_8_ADAPTER_REASONS
    _assert_clean_status(pps.format_provisional_pickup_qc_status(res_unk))

    # 2. Test-injected full measurements -> PASS.
    res_pass = pps.evaluate_multi_implant_provisional_pickup_qc(
        sites,
        occlusal_up_normal_lps=occ_up,
        site_cylinder_base_lift_mm=[2.0] * 4,
        site_cylinder_axes_lps=[occ_up] * 4,
        site_labial_dirs_lps=[(0.0, -1.0, 0.0)] * 4,
        measured_trimmed_heights_mm=[5.5] * 4,
        measured_retention_grooves=[3] * 4,
        measured_opposing_plane_offset_mm=10.0,
        measured_provisional_buccolingual_half_width_mm=5.5,
        measured_base_buccolingual_offsets_mm=[0.0] * 4,
        case_tag=f"REAL-{case_key.upper()}-PASS",
    )
    assert res_pass["status"] == "PASS"
    assert res_pass["passed"] is True
    assert res_pass["adapter_reasons"] == ()
    _assert_clean_status(pps.format_provisional_pickup_qc_status(res_pass))

    # 3. Test-injected opposing occlusal interference + short retention height -> FAIL.
    res_fail = pps.evaluate_multi_implant_provisional_pickup_qc(
        sites,
        measured_trimmed_heights_mm=[3.0] * 4,
        measured_opposing_plane_offset_mm=3.5,
        case_tag=f"REAL-{case_key.upper()}-FAIL",
    )
    assert res_fail["status"] == "FAIL"
    assert res_fail["passed"] is False
    assert "CYLINDER_RETENTION_HEIGHT_TOO_SHORT" in res_fail["failure_reasons"]
    assert "OPPOSING_OCCLUSAL_INTERFERENCE" in res_fail["failure_reasons"]
    lines_fail = _assert_clean_status(pps.format_provisional_pickup_qc_status(res_fail))
    assert "FAIL tính trên giá trị giả định" in lines_fail[2]
