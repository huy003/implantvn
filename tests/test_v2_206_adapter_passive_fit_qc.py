"""V2-206 (Wave 26 Slice 1): Chairside preset & adapter tests for Multi-Unit Passive-Fit & MUA QC.

Covers:
1. Hardened zero-echo preset loader (path/symlink/TOCTOU inode/size/UTF-8/JSON/schema/F06).
2. Rule 5 clinical honesty decision table (206-1, 206-3, X-5):
   - No bypass flags in adapter signature.
   - Ambiguous optimize=True + fixed MUA angles/dirs rejected (AMBIGUOUS_MUA_ANGLE_MODE).
   - Fixed optimize=False with angle > 0 and missing/collinear rotation dir rejected.
   - Auto-selected angled MUA downgrades upstream PASS -> UNKNOWN (ANGLED_MUA_HEX_INDEX_UNCONFIRMED).
   - Straight 0 deg and fixed confirmed angled MUA yield PASS.
   - Upstream FAIL and <2-site UNKNOWN preserved unchanged; FAIL discloses unmeasured assumptions on line 3.
3. Axis sign flip invariance (206-4), FDI permutation invariance & positional alignment,
   duck-typed EditPose/ImplantPlan/NumPy, SE(3) 1000 mm invariance, ReviewGraph read-only.
4. Formatter tamper rejection & PHI/F06 prose verification on every status line.
5. X-3 zero duplicate top-level definitions, AST/hygiene/standalone load, and 206-2 monkeypatch behavior.
6. Synthetic multi-site poses on real_lower & real_upper CBCT_LPS demo bundles (X-6).
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SLICER_PKG) not in sys.path:
    sys.path.insert(0, str(_SLICER_PKG))

import ivn
from ivn import frames, passive_fit_qc as pqc_mod, phi_f06_guard
from ivn.decision.model import ImplantPlan
from ivn.phi_f06_guard import validate_clean_identifier
from ivn.review import Artifact, ReviewGraph
import ImplantVNLib
from ImplantVNLib.logic import passive_fit_step as pf_step, real_sample, reg_step
from ImplantVNLib.logic.implant_edit import EditPose
from ImplantVNLib.logic.real_sample import RealSampleError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pose(
    platform_lps: Tuple[float, float, float],
    axis_lps: Tuple[float, float, float] = (0.0, 0.0, -1.0),
    diameter_mm: float = 4.0,
    length_mm: float = 10.0,
) -> EditPose:
    return EditPose(platform_lps, axis_lps, diameter_mm, length_mm)


def _parallel_mandible_sites() -> List[Tuple[int, EditPose]]:
    return [
        (45, _make_pose((-15.0, 2.0, 0.0), (0.0, 0.0, -1.0))),
        (42, _make_pose((-5.5, -6.5, 0.0), (0.0, 0.0, -1.0))),
        (32, _make_pose((5.5, -6.5, 0.0), (0.0, 0.0, -1.0))),
        (35, _make_pose((15.0, 2.0, 0.0), (0.0, 0.0, -1.0))),
    ]


def _tilted_pair_sites(half_angle_deg: float) -> List[Tuple[int, EditPose]]:
    """Two mandible sites whose apical->coronal axes diverge by ``2 * half_angle_deg``."""
    th = math.radians(half_angle_deg)
    # EditPose.axis_lps is platform -> apex; negating gives (-/+sin(th), 0, +cos(th)).
    return [
        (45, _make_pose((-15.0, 0.0, 0.0), (math.sin(th), 0.0, -math.cos(th)))),
        (35, _make_pose((15.0, 0.0, 0.0), (-math.sin(th), 0.0, -math.cos(th)))),
    ]


def _base_preset_dict() -> Dict[str, Any]:
    return json.loads(pf_step.DEFAULT_PASSIVE_FIT_QC_PRESET.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _assert_clean_status(text: str, *, expected_lines: int = 3) -> List[str]:
    assert isinstance(text, str) and text.strip()
    lines = text.splitlines()
    assert len(lines) == expected_lines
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
    return lines


def _se3_transforms_4() -> List[np.ndarray]:
    def _rot_z(deg: float) -> np.ndarray:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _rot_x(deg: float) -> np.ndarray:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

    def _rot_y(deg: float) -> np.ndarray:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    specs = [
        (np.eye(3, dtype=np.float64), np.array([1000.0, -500.0, 250.0], dtype=np.float64)),
        (_rot_z(37.0) @ _rot_x(19.0), np.array([-820.0, 610.0, -340.0], dtype=np.float64)),
        (_rot_y(-53.0) @ _rot_z(121.0), np.array([150.0, 1000.0, -900.0], dtype=np.float64)),
        (_rot_x(41.0) @ _rot_y(28.0) @ _rot_z(-77.0), np.array([999.0, 999.0, 999.0], dtype=np.float64)),
    ]
    out: List[np.ndarray] = []
    for rot, t in specs:
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = rot
        tf[:3, 3] = t
        frames.assert_rigid(tf)
        out.append(tf)
    return out


# ---------------------------------------------------------------------------
# 1. Preset Loader Hardening
# ---------------------------------------------------------------------------


def test_01_worktree_import_and_default_preset_load() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(pf_step.__file__).resolve().is_relative_to(_REPO_ROOT)

    preset = pf_step.load_passive_fit_qc_preset()
    assert isinstance(preset, pf_step.PassiveFitQCPreset)
    assert preset.schema_version == 1
    assert preset.preset_id == "passive_fit_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.allowed_mua_angles_deg == (0.0, 17.0, 30.0)
    assert preset.screw_channel_radius_mm == 1.0
    assert preset.default_optimize_mua_angles is True
    assert preset.thresholds.max_pairwise_divergence_deg == 25.0
    assert preset.thresholds.max_draw_path_deviation_deg == 15.0
    assert preset.thresholds.min_passive_fit_margin_deg == 2.0
    assert preset.thresholds.max_abutment_correction_deg == 30.0
    assert preset.thresholds.min_platform_spacing_mm == 4.0

    assert "/" not in preset.disclaimer_vi
    assert "\\" not in preset.disclaimer_vi
    assert "\u00b5" not in preset.disclaimer_vi
    assert "\u03bc" not in preset.disclaimer_vi
    validate_clean_identifier(
        preset.disclaimer_vi,
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )


def test_02_preset_loader_path_symlink_size_and_utf8_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BytesPathLike:
        def __fspath__(self) -> bytes:
            return b"/tmp/secret_patient_preset.json"

    class _WhitespacePathLike:
        def __fspath__(self) -> str:
            return "   "

    class _BadFspath:
        def __fspath__(self) -> str:
            raise ValueError("secret_echo_token_999")

    # Path type & empty checks (bytes PathLike MUST raise INVALID_PRESET_PATH)
    for bad_path, expected_code in (
        ("", "EMPTY_PRESET_PATH"),
        ("   \t ", "EMPTY_PRESET_PATH"),
        (_WhitespacePathLike(), "EMPTY_PRESET_PATH"),
        (b"preset.json", "INVALID_PRESET_PATH"),
        (_BytesPathLike(), "INVALID_PRESET_PATH"),
        (_BadFspath(), "INVALID_PRESET_PATH"),
        (12345, "INVALID_PRESET_PATH"),
    ):
        with pytest.raises(pf_step.PassiveFitStepError) as exc_info:
            pf_step.load_passive_fit_qc_preset(bad_path)  # type: ignore[arg-type]
        assert expected_code in str(exc_info.value)
        assert "secret" not in str(exc_info.value)
        assert exc_info.value.__cause__ is None

    # Missing file & directory
    secret_missing = tmp_path / "NguyenVanA_missing.json"
    with pytest.raises(pf_step.PassiveFitStepError) as exc_miss:
        pf_step.load_passive_fit_qc_preset(secret_missing)
    assert "NguyenVanA" not in str(exc_miss.value)
    assert exc_miss.value.__cause__ is None

    with pytest.raises(pf_step.PassiveFitStepError, match="NOT_REGULAR_FILE"):
        pf_step.load_passive_fit_qc_preset(tmp_path)

    # Real valid file for symlink tests
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = _write_json(real_dir / "valid.json", _base_preset_dict())
    assert pf_step.load_passive_fit_qc_preset(real_file).preset_id == "passive_fit_qc_ivn_v1"

    # Leaf symlink
    leaf_link = tmp_path / "leaf_link.json"
    leaf_link.symlink_to(real_file)
    with pytest.raises(pf_step.PassiveFitStepError, match="SYMLINK_PATH_REJECTED"):
        pf_step.load_passive_fit_qc_preset(leaf_link)

    # Parent symlink
    parent_link = tmp_path / "parent_link"
    parent_link.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(pf_step.PassiveFitStepError, match="SYMLINK_PATH_REJECTED"):
        pf_step.load_passive_fit_qc_preset(parent_link / "valid.json")

    # Relative symlink
    monkeypatch.chdir(tmp_path)
    with pytest.raises(pf_step.PassiveFitStepError, match="SYMLINK_PATH_REJECTED"):
        pf_step.load_passive_fit_qc_preset(Path("parent_link") / "valid.json")

    # Oversized > 65536 bytes
    big_file = tmp_path / "oversized.json"
    big_file.write_bytes(b" " * 65537)
    with pytest.raises(pf_step.PassiveFitStepError, match="PRESET_FILE_TOO_LARGE"):
        pf_step.load_passive_fit_qc_preset(big_file)

    # Invalid UTF-8
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\xfa\xfb")
    with pytest.raises(pf_step.PassiveFitStepError, match="INVALID_UTF8") as exc_u8:
        pf_step.load_passive_fit_qc_preset(bad_utf8)
    assert exc_u8.value.__cause__ is None


def test_03_preset_loader_toctou_inode_mismatch_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f1 = _write_json(tmp_path / "p1.json", _base_preset_dict())
    f2 = _write_json(tmp_path / "p2.json", _base_preset_dict())
    st2 = os.lstat(f2)
    orig_fstat = os.fstat
    monkeypatch.setattr(os, "fstat", lambda _fd: st2)
    with pytest.raises(pf_step.PassiveFitStepError, match="INVALID_FILE_DESCRIPTOR"):
        pf_step.load_passive_fit_qc_preset(f1)
    monkeypatch.setattr(os, "fstat", orig_fstat)


@pytest.mark.parametrize(
    "case_name,raw_text,mutate_fn,expected_code",
    [
        ("nan_const", '{"a": NaN}', None, "NON_FINITE_JSON_CONSTANT"),
        ("inf_const", '{"a": Infinity}', None, "NON_FINITE_JSON_CONSTANT"),
        ("dup_key", '{"schema_version": 1, "schema_version": 1}', None, "DUPLICATE_JSON_KEY"),
        ("json_list", "[1, 2, 3]", None, "EXPECTED_JSON_OBJECT"),
        ("bad_json", "{not_json", None, "INVALID_JSON_SYNTAX"),
        ("extra_top", None, lambda d: d.update({"extra": 1}), "INVALID_TOP_LEVEL_KEYS"),
        ("missing_top", None, lambda d: d.pop("units"), "INVALID_TOP_LEVEL_KEYS"),
        ("bad_schema_ver", None, lambda d: d.update({"schema_version": 2}), "UNSUPPORTED_SCHEMA_VERSION"),
        ("bool_schema_ver", None, lambda d: d.update({"schema_version": True}), "UNSUPPORTED_SCHEMA_VERSION"),
        ("dicom_geom_preset_id", None, lambda d: d.update({"preset_id": "ImagePositionPatient"}), "INVALID_PRESET_ID"),
        ("bad_source", None, lambda d: d.update({"preset_source": "custom"}), "INVALID_PRESET_SOURCE"),
        ("bad_frame", None, lambda d: d.update({"frame": "RAS"}), "FRAME_MUST_BE_CBCT_LPS"),
        ("bad_units", None, lambda d: d.update({"units": "cm"}), "UNITS_MUST_BE_MM"),
        ("bad_tier", None, lambda d: d.update({"evidence_tier": "VERIFIED"}), "EVIDENCE_TIER_MUST_BE_ESTIMATED"),
        ("bad_review", None, lambda d: d.update({"review_mode": "approved"}), "REVIEW_MODE_MUST_BE_DRAFT_AI"),
        ("bad_confirm", None, lambda d: d.update({"requires_doctor_confirmation": False}), "CONFIRMATION_MUST_BE_TRUE"),
        ("extra_assump", None, lambda d: d["assumptions"].update({"x": 1}), "INVALID_ASSUMPTIONS_SECTION"),
        ("extra_param", None, lambda d: d["parameters"].update({"x": 1}), "INVALID_PARAMETERS_SECTION"),
        ("neg_zero", None, lambda d: d["parameters"].update({"min_platform_spacing_mm": -0.0}), "NEGATIVE_ZERO_REJECTED"),
        ("bool_param", None, lambda d: d["parameters"].update({"min_platform_spacing_mm": True}), "INVALID_NUMERIC_PARAMETER"),
        ("non_inc_angles", None, lambda d: d["assumptions"].update({"allowed_mua_angles_deg": [0.0, 17.0, 17.0]}), "MUA_ANGLES_NOT_STRICTLY_INCREASING"),
        ("angle_ge_90", None, lambda d: d["assumptions"].update({"allowed_mua_angles_deg": [0.0, 90.0]}), "PARAMETER_OUT_OF_RANGE"),
        ("no_angle_within_max", None, lambda d: d["assumptions"].update({"allowed_mua_angles_deg": [35.0]}), "NO_ALLOWED_MUA_WITHIN_MAX_CORRECTION"),
        ("bad_channel_rad", None, lambda d: d["assumptions"].update({"screw_channel_radius_mm": 0.0}), "NON_POSITIVE_OR_BELOW_MIN"),
        ("non_bool_opt", None, lambda d: d["assumptions"].update({"default_optimize_mua_angles": 1}), "INVALID_DEFAULT_OPTIMIZE_FLAG"),
    ],
)
def test_04a_preset_loader_schema_and_numeric_hardening(
    tmp_path: Path,
    case_name: str,
    raw_text: str | None,
    mutate_fn: Any,
    expected_code: str,
) -> None:
    p = tmp_path / f"{case_name}.json"
    if raw_text is not None:
        p.write_text(raw_text, encoding="utf-8")
    else:
        data = _base_preset_dict()
        mutate_fn(data)
        _write_json(p, data)
    with pytest.raises(pf_step.PassiveFitStepError) as exc_info:
        pf_step.load_passive_fit_qc_preset(p)
    assert expected_code in str(exc_info.value)
    assert exc_info.value.__cause__ is None


@pytest.mark.parametrize(
    "bad_token",
    [
        "850 HU",
        "1200 GV",
        "Hounsfield scale",
        "bone density",
        "mật độ xương",
        "cortical bone",
        "mineral content",
        "BMD 1.2",
        "calibrated CT",
        "Misch D2",
        "Lekholm class",
        "Zarb grading",
        "D1 bone",
        "slash/prohibited",
        "back\\slash",
        "50 \u00b5m",
        "50 \u03bcm",
        "PatientName Nguyen Van A",
    ],
)
def test_04b_preset_disclaimer_f06_phi_and_slash_rejection(tmp_path: Path, bad_token: str) -> None:
    data = _base_preset_dict()
    data["disclaimer_vi"] = f"ESTIMATED — {bad_token} — RESEARCH ONLY."
    p = _write_json(tmp_path / "bad_disc.json", data)
    with pytest.raises(pf_step.PassiveFitStepError) as exc_info:
        pf_step.load_passive_fit_qc_preset(p)
    msg = str(exc_info.value)
    assert "DISCLAIMER_POLICY_REJECTED" in msg
    assert bad_token not in msg
    assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# 2. Rule 5 Honesty, Decision Table (206-1, 206-3, X-5) & Coronal Sign (206-4)
# ---------------------------------------------------------------------------


def test_05_signature_has_no_bypass_flags_206_1() -> None:
    sig = inspect.signature(pf_step.evaluate_multi_implant_passive_fit_qc)
    names = list(sig.parameters.keys())
    assert "measured_sheffield_verified" not in names
    assert "allowed_mua_angles_deg" not in names
    assert names == [
        "sites",
        "optimize_mua_angles",
        "site_mua_angles_deg",
        "site_mua_rotation_dirs_lps",
        "screw_channel_radius_mm",
        "preset_path",
        "case_tag",
        "review_graph",
    ]


def test_06_rule5_parallel_straight_all_zero_yields_pass() -> None:
    sites = _parallel_mandible_sites()
    bundle = pf_step.evaluate_multi_implant_passive_fit_qc(sites)

    assert bundle["status"] == "PASS"
    assert bundle["passed"] is True
    assert bundle["failure_reasons"] == ()
    assert bundle["adapter_reasons"] == ()
    assert bundle["selected_mua_angles_deg"] == (0.0, 0.0, 0.0, 0.0)
    assert bundle["draw_path_convention"] == "apical_to_coronal_lps"
    assert bundle["optimal_draw_path_coronal_lps"] == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)
    assert bundle["sheffield_gap_measured"] is False
    assert bundle["ordering_mode"] == "canonical_fdi_arch"
    assert bundle["arch"] == "mandible"

    txt = pf_step.format_passive_fit_qc_status(bundle)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert ": PASS ·" in lines[0]
    assert "chưa đo khe hở Sheffield 1 vít sau chế tác" in lines[2]


def test_07_rule5_auto_angled_mua_downgrades_pass_to_unknown() -> None:
    # 40 deg divergence -> upstream rescues with angled MUAs to PASS, adapter downgrades to UNKNOWN
    sites = _tilted_pair_sites(half_angle_deg=20.0)
    bundle = pf_step.evaluate_multi_implant_passive_fit_qc(sites)

    assert bundle["diagnostics"]["status"] == "PASS"
    assert any(a > 0.0 for a in bundle["selected_mua_angles_deg"])
    assert bundle["status"] == "UNKNOWN"
    assert bundle["passed"] is False
    assert bundle["failure_reasons"] == ("ANGLED_MUA_HEX_INDEX_UNCONFIRMED",)
    assert bundle["adapter_reasons"] == ("ANGLED_MUA_HEX_INDEX_UNCONFIRMED",)

    txt = pf_step.format_passive_fit_qc_status(bundle)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert "UNKNOWN (ANGLED_MUA_HEX_INDEX_UNCONFIRMED)" in lines[0]
    assert "chưa xác nhận rãnh khóa chống xoay hex" in lines[2]
    assert "chưa đo khe hở Sheffield 1 vít sau chế tác" in lines[2]


def test_08_rule5_fixed_confirmed_angled_mua_yields_pass() -> None:
    sites = _tilted_pair_sites(half_angle_deg=20.0)
    # Coronal axes are (-sin20, 0, +cos20) at FDI-45 and (+sin20, 0, +cos20) at FDI-35.
    # Tilt FDI-45 toward +X and FDI-35 toward -X by 17 deg -> residual divergence = 6 deg (PASS!).
    b_map = pf_step.evaluate_multi_implant_passive_fit_qc(
        sites,
        optimize_mua_angles=False,
        site_mua_angles_deg={45: 17.0, 35: 17.0},
        site_mua_rotation_dirs_lps={45: (1.0, 0.0, 0.0), 35: (-1.0, 0.0, 0.0)},
    )
    assert b_map["status"] == "PASS"
    assert b_map["passed"] is True
    assert b_map["failure_reasons"] == ()
    assert b_map["adapter_reasons"] == ()
    assert b_map["selected_mua_angles_deg"] == (17.0, 17.0)
    assert b_map["diagnostics"]["max_corrected_divergence_deg"] == pytest.approx(6.0, abs=1e-6)

    txt = pf_step.format_passive_fit_qc_status(b_map)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert ": PASS ·" in lines[0]
    assert "góc MUA cố định" in lines[1]

    # Positional sequences with REVERSED input order (35 before 45) must align BEFORE FDI sort!
    sites_rev = [sites[1], sites[0]]  # caller order: [35, 45]
    b_seq = pf_step.evaluate_multi_implant_passive_fit_qc(
        sites_rev,
        optimize_mua_angles=False,
        site_mua_angles_deg=[17.0, 17.0],
        site_mua_rotation_dirs_lps=[(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
    )
    assert b_seq["status"] == "PASS"
    assert b_seq["ordered_site_ids"] == ("FDI-45", "FDI-35")
    assert b_seq["diagnostics"]["max_corrected_divergence_deg"] == pytest.approx(6.0, abs=1e-6)


def test_09_rule5_fixed_straight_zero_angles_yields_pass() -> None:
    sites = _parallel_mandible_sites()
    b_none = pf_step.evaluate_multi_implant_passive_fit_qc(sites, optimize_mua_angles=False)
    assert b_none["status"] == "PASS"
    assert b_none["passed"] is True
    assert b_none["adapter_reasons"] == ()

    b_zero = pf_step.evaluate_multi_implant_passive_fit_qc(
        sites,
        optimize_mua_angles=False,
        site_mua_angles_deg=[0.0, 0.0, 0.0, 0.0],
        site_mua_rotation_dirs_lps=None,
    )
    assert b_zero["status"] == "PASS"
    assert b_zero["passed"] is True


def test_10_rule5_upstream_fail_preserved_and_discloses_assumptions_x5() -> None:
    # A) 92 deg divergence -> 30+30 deg auto MUAs leave 32 deg residual (>25 deg) -> FAIL
    #    Upstream failure_reasons preserved unchanged AND adapter_reasons disclosed on line3!
    sites_fail_div = _tilted_pair_sites(half_angle_deg=46.0)
    b_div = pf_step.evaluate_multi_implant_passive_fit_qc(sites_fail_div)
    assert b_div["status"] == "FAIL"
    assert b_div["passed"] is False
    assert "PAIRWISE_DIVERGENCE_EXCEEDED" in b_div["failure_reasons"]
    assert "DRAW_PATH_DEVIATION_EXCEEDED" in b_div["failure_reasons"]
    assert "ANGLED_MUA_HEX_INDEX_UNCONFIRMED" not in b_div["failure_reasons"]
    assert b_div["adapter_reasons"] == ("ANGLED_MUA_HEX_INDEX_UNCONFIRMED",)

    txt_div = pf_step.format_passive_fit_qc_status(b_div)
    lines_div = _assert_clean_status(txt_div, expected_lines=3)
    assert ": FAIL ·" in lines_div[0]
    assert "FAIL tính trên giá trị giả định" in lines_div[2]
    assert "ANGLED_MUA_HEX_INDEX_UNCONFIRMED" in lines_div[2]
    assert "chưa đo khe hở Sheffield 1 vít sau chế tác" in lines_div[2]

    # B) Spacing < 4.0 mm on parallel straight implants -> FAIL with empty adapter_reasons
    sites_close = [
        (45, _make_pose((0.0, 0.0, 0.0), (0.0, 0.0, -1.0))),
        (44, _make_pose((2.5, 0.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    b_sp = pf_step.evaluate_multi_implant_passive_fit_qc(sites_close)
    assert b_sp["status"] == "FAIL"
    assert b_sp["failure_reasons"] == ("PLATFORM_SPACING_BELOW_MIN",)
    assert b_sp["adapter_reasons"] == ()
    txt_sp = pf_step.format_passive_fit_qc_status(b_sp)
    lines_sp = _assert_clean_status(txt_sp, expected_lines=3)
    assert ": FAIL ·" in lines_sp[0]
    assert "chưa đo khe hở Sheffield 1 vít sau chế tác" in lines_sp[2]


def test_11_rule5_single_site_upstream_unknown_passes_through_unchanged() -> None:
    sites = [(46, _make_pose((0.0, 0.0, 0.0), (0.0, 0.0, -1.0)))]
    b = pf_step.evaluate_multi_implant_passive_fit_qc(sites)
    assert b["status"] == "UNKNOWN"
    assert b["passed"] is False
    assert b["failure_reasons"] == ("INSUFFICIENT_SITES_FOR_PASSIVE_FIT",)
    assert b["adapter_reasons"] == ()
    assert b["optimal_draw_path_coronal_lps"] is None
    assert b["selected_mua_angles_deg"] == ()

    txt = pf_step.format_passive_fit_qc_status(b)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert "UNKNOWN (INSUFFICIENT_SITES_FOR_PASSIVE_FIT)" in lines[0]
    assert "chưa đo khe hở Sheffield 1 vít sau chế tác" in lines[2]


def test_12_decision_table_206_3_ambiguous_mode_and_fixed_rotation_dir_gates(tmp_path: Path) -> None:
    sites = _tilted_pair_sites(half_angle_deg=20.0)

    # 1. site_mua_angles_deg while optimize_mua_angles is effective True -> AMBIGUOUS_MUA_ANGLE_MODE
    for opt_arg in (None, True):
        with pytest.raises(pf_step.PassiveFitStepError, match="AMBIGUOUS_MUA_ANGLE_MODE") as ei:
            pf_step.evaluate_multi_implant_passive_fit_qc(
                sites,
                optimize_mua_angles=opt_arg,
                site_mua_angles_deg=[0.0, 0.0],
            )
        assert ei.value.__cause__ is None

    with pytest.raises(pf_step.PassiveFitStepError, match="AMBIGUOUS_MUA_ANGLE_MODE"):
        pf_step.evaluate_multi_implant_passive_fit_qc(
            sites,
            optimize_mua_angles=True,
            site_mua_rotation_dirs_lps=[(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)],
        )

    # 2. Fixed mode (optimize=False) with angle > 0 and missing or collinear rotation dir -> fail closed
    with pytest.raises(pf_step.PassiveFitStepError, match="MISSING_ROTATION_DIR_FOR_FIXED_ANGLED_MUA"):
        pf_step.evaluate_multi_implant_passive_fit_qc(
            sites,
            optimize_mua_angles=False,
            site_mua_angles_deg=[17.0, 17.0],
            site_mua_rotation_dirs_lps=None,
        )

    with pytest.raises(pf_step.PassiveFitStepError, match="MISSING_ROTATION_DIR_FOR_FIXED_ANGLED_MUA"):
        pf_step.evaluate_multi_implant_passive_fit_qc(
            sites,
            optimize_mua_angles=False,
            site_mua_angles_deg={45: 17.0, 35: 0.0},
            site_mua_rotation_dirs_lps={45: None, 35: None},
        )

    # Collinear rotation dir with FDI-45 coronal axis (-sin20, 0, +cos20)
    th = math.radians(20.0)
    collinear = (-math.sin(th), 0.0, math.cos(th))
    with pytest.raises(pf_step.PassiveFitStepError, match="MISSING_ROTATION_DIR_FOR_FIXED_ANGLED_MUA"):
        pf_step.evaluate_multi_implant_passive_fit_qc(
            sites,
            optimize_mua_angles=False,
            site_mua_angles_deg={45: 17.0, 35: 17.0},
            site_mua_rotation_dirs_lps={45: collinear, 35: (-1.0, 0.0, 0.0)},
        )

    # 3. Custom preset with default_optimize_mua_angles=False accepts fixed angles with optimize=None
    custom_data = _base_preset_dict()
    custom_data["assumptions"]["default_optimize_mua_angles"] = False
    custom_p = _write_json(tmp_path / "fixed_default.json", custom_data)
    b_custom = pf_step.evaluate_multi_implant_passive_fit_qc(
        sites,
        site_mua_angles_deg={45: 17.0, 35: 17.0},
        site_mua_rotation_dirs_lps={45: (1.0, 0.0, 0.0), 35: (-1.0, 0.0, 0.0)},
        preset_path=custom_p,
    )
    assert b_custom["status"] == "PASS"
    assert b_custom["optimize_mua_angles"] is False


def test_13_axis_sign_flip_invariance_and_coronal_draw_path_206_4() -> None:
    # Maxilla platform -> apex is (0, 0, +1), so coronal draw path is (0, 0, -1).
    maxilla = [
        (15, _make_pose((-15.0, 0.0, 0.0), (0.0, 0.0, 1.0))),
        (25, _make_pose((15.0, 0.0, 0.0), (0.0, 0.0, 1.0))),
    ]
    b_max = pf_step.evaluate_multi_implant_passive_fit_qc(maxilla)
    assert b_max["status"] == "PASS"
    assert b_max["optimal_draw_path_coronal_lps"] == pytest.approx((0.0, 0.0, -1.0), abs=1e-12)

    # Flipping sign of EVERY input axis MUST NOT change status, reasons, or angular metrics!
    for base_sites, expected_status in (
        (_parallel_mandible_sites(), "PASS"),
        (_tilted_pair_sites(20.0), "UNKNOWN"),
        (_tilted_pair_sites(46.0), "FAIL"),
    ):
        flipped = [
            (
                fdi,
                _make_pose(
                    pose.platform_lps,
                    (-pose.axis_lps[0], -pose.axis_lps[1], -pose.axis_lps[2]),
                ),
            )
            for fdi, pose in base_sites
        ]
        b0 = pf_step.evaluate_multi_implant_passive_fit_qc(base_sites)
        b1 = pf_step.evaluate_multi_implant_passive_fit_qc(flipped)
        assert b0["status"] == b1["status"] == expected_status
        assert b0["failure_reasons"] == b1["failure_reasons"]
        assert b0["adapter_reasons"] == b1["adapter_reasons"]
        assert b0["selected_mua_angles_deg"] == b1["selected_mua_angles_deg"]
        for metric_key in (
            "max_uncorrected_divergence_deg",
            "max_corrected_divergence_deg",
            "max_draw_path_deviation_deg",
            "passive_fit_margin_deg",
            "min_platform_spacing_mm",
        ):
            assert b1["diagnostics"][metric_key] == pytest.approx(
                b0["diagnostics"][metric_key], abs=1e-10
            )
        u0 = b0["diagnostics"]["uncorrected_draw_path_lps"]
        u1 = b1["diagnostics"]["uncorrected_draw_path_lps"]
        assert u0 is not None and u1 is not None
        assert u1 == pytest.approx([-u0[0], -u0[1], -u0[2]], abs=1e-12)
        d0 = b0["optimal_draw_path_coronal_lps"]
        d1 = b1["optimal_draw_path_coronal_lps"]
        assert d0 is not None and d1 is not None
        # Coronal Z sign flips cleanly under -I; unique-optimum cases negate all 3 components.
        assert d1[2] == pytest.approx(-d0[2], abs=1e-12)
        if expected_status in ("PASS", "FAIL"):
            assert d1 == pytest.approx((-d0[0], -d0[1], -d0[2]), abs=1e-12)


# ---------------------------------------------------------------------------
# 3. FDI Ordering, Invalid Inputs, Duck Typing, SE(3) & Formatter Tampering
# ---------------------------------------------------------------------------


def test_14_fdi_permutation_invariance_and_custom_caller_sequence() -> None:
    sites_a = _parallel_mandible_sites()
    sites_b = [sites_a[2], sites_a[0], sites_a[3], sites_a[1]]

    ba = pf_step.evaluate_multi_implant_passive_fit_qc(sites_a)
    bb = pf_step.evaluate_multi_implant_passive_fit_qc(sites_b)
    assert ba["ordered_site_ids"] == bb["ordered_site_ids"] == ("FDI-45", "FDI-42", "FDI-32", "FDI-35")
    assert ba["status"] == bb["status"] == "PASS"

    custom = [
        ("IMP-B", _make_pose((15.0, 0.0, 0.0), (0.0, 0.0, -1.0))),
        ("IMP-A", _make_pose((-15.0, 0.0, 0.0), (0.0, 0.0, -1.0))),
    ]
    bc = pf_step.evaluate_multi_implant_passive_fit_qc(custom)
    assert bc["ordering_mode"] == "caller_sequence"
    assert bc["arch"] == "custom"
    assert bc["ordered_site_ids"] == ("IMP-B", "IMP-A")
    txt = pf_step.format_passive_fit_qc_status(bc)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert "trình tự đầu vào tùy chỉnh" in lines[2]


def test_15_invalid_sites_mixed_arch_deciduous_unicode_dup_coincident_and_guards() -> None:
    p1 = _make_pose((-10.0, 0.0, 0.0))
    p2 = _make_pose((10.0, 0.0, 0.0))

    bad_site_cases: List[Tuple[Any, str]] = [
        ([], "AT_LEAST_1_IMPLANT_REQUIRED"),
        ([(f"S-{i}", _make_pose((float(i * 5), 0.0, 0.0))) for i in range(17)], "TOO_MANY_IMPLANTS"),
        ("not-a-list", "EXPECTED_ORDERED_SEQUENCE"),
        ([(45, p1), ("IMP-1", p2)], "MIXED_FDI_AND_CUSTOM_IDS"),
        ([(45, p1), (15, p2)], "MIXED_ARCH_FDI_REJECTED"),
        ([(55, p1), (54, p2)], "INVALID_PERMANENT_FDI"),
        ([(True, p1), (45, p2)], "INVALID_SITE_ID"),
        ([("Site-A", p1), ("site-a", p2)], "DUPLICATE_SITE_ID"),
        ([("R\u0103ng-1", p1), ("Ra\u0306ng-1", p2)], "DUPLICATE_SITE_ID"),
        ([("ImagePositionPatient", p1), ("IMP-2", p2)], "INVALID_SITE_ID"),
        ([(45, _make_pose((0.0, 0.0, 0.0))), (35, _make_pose((0.0, 0.0, 0.0)))], "COINCIDENT_PLATFORMS"),
        ([(45, _make_pose((0.0, 0.0, 0.0))), (35, _make_pose((5e-7, 0.0, 0.0)))], "COINCIDENT_PLATFORMS"),
    ]
    for bad_sites, expected_code in bad_site_cases:
        with pytest.raises(pf_step.PassiveFitStepError) as ei:
            pf_step.evaluate_multi_implant_passive_fit_qc(bad_sites)
        assert expected_code in str(ei.value), f"Expected {expected_code}, got {ei.value}"
        assert ei.value.__cause__ is None

    # Bad case_tag (PHI / F06 / DICOM geometry key) & bad scalar params
    valid = _parallel_mandible_sites()
    for bad_tag in ("850 HU", "PatientName:Nguyen", "ImageOrientationPatient"):
        with pytest.raises(pf_step.PassiveFitStepError, match="INVALID_CASE_TAG") as ei:
            pf_step.evaluate_multi_implant_passive_fit_qc(valid, case_tag=bad_tag)
        assert bad_tag not in str(ei.value)
        assert ei.value.__cause__ is None

    with pytest.raises(pf_step.PassiveFitStepError, match="INVALID_OPTIMIZE_FLAG"):
        pf_step.evaluate_multi_implant_passive_fit_qc(valid, optimize_mua_angles=1)  # type: ignore[arg-type]

    with pytest.raises(pf_step.PassiveFitStepError, match="INVALID_SCREW_CHANNEL_RADIUS"):
        pf_step.evaluate_multi_implant_passive_fit_qc(valid, screw_channel_radius_mm=0.0)


def test_16_duck_typed_poses_numpy_and_review_graph_readonly() -> None:
    e45 = EditPose((-16.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    p42 = ImplantPlan("standard", 4.0, 10.0, (-6.0, -8.0, 0.0), (0.0, 0.0, -1.0), "none")
    np32 = SimpleNamespace(
        fdi=32,
        platform_lps=np.array([6.0, -8.0, 0.0], dtype=np.float64),
        axis_lps=np.array([0.0, 0.0, -5.0], dtype=np.float32),
    )
    wrap35 = SimpleNamespace(
        fdi=35,
        pose=_make_pose((16.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    )
    sites = [(45, e45), (42, p42), np32, wrap35]

    rg = ReviewGraph()
    rg.add(Artifact(id="pf-206-test", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    b = pf_step.evaluate_multi_implant_passive_fit_qc(
        sites,
        screw_channel_radius_mm=np.float64(1.1),
        review_graph=rg,
    )
    assert b["status"] == "PASS"
    assert b["diagnostics"]["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap

    class _SpoofedRG(ReviewGraph):
        pass

    with pytest.raises(pf_step.PassiveFitStepError, match="INVALID_REVIEW_GRAPH") as ei:
        pf_step.evaluate_multi_implant_passive_fit_qc(sites, review_graph=_SpoofedRG())
    assert ei.value.__cause__ is None


def test_17_se3_1000mm_invariance() -> None:
    base_sites = _tilted_pair_sites(half_angle_deg=20.0)
    base_dirs = {45: (1.0, 0.0, 0.0), 35: (-1.0, 0.0, 0.0)}
    ref = pf_step.evaluate_multi_implant_passive_fit_qc(
        base_sites,
        optimize_mua_angles=False,
        site_mua_angles_deg={45: 17.0, 35: 17.0},
        site_mua_rotation_dirs_lps=base_dirs,
    )
    assert ref["status"] == "PASS"

    for tf in _se3_transforms_4():
        rot = tf[:3, :3]
        t_sites = []
        t_dirs = {}
        for fdi, pose in base_sites:
            plat_t = frames.apply(tf, np.asarray([pose.platform_lps], dtype=np.float64))[0]
            axis_t = rot @ np.asarray(pose.axis_lps, dtype=np.float64)
            dir_t = rot @ np.asarray(base_dirs[fdi], dtype=np.float64)
            t_sites.append((fdi, _make_pose(tuple(float(c) for c in plat_t), tuple(float(c) for c in axis_t))))
            t_dirs[fdi] = tuple(float(c) for c in dir_t)
        got = pf_step.evaluate_multi_implant_passive_fit_qc(
            t_sites,
            optimize_mua_angles=False,
            site_mua_angles_deg={45: 17.0, 35: 17.0},
            site_mua_rotation_dirs_lps=t_dirs,
        )
        assert got["status"] == "PASS"
        for k in (
            "max_uncorrected_divergence_deg",
            "max_corrected_divergence_deg",
            "max_draw_path_deviation_deg",
            "passive_fit_margin_deg",
            "min_platform_spacing_mm",
        ):
            assert got["diagnostics"][k] == pytest.approx(ref["diagnostics"][k], abs=1e-9)


def test_18_formatter_tamper_rejection_matrix() -> None:
    assert "UNKNOWN (QC_UNAVAILABLE)" in pf_step.format_passive_fit_qc_status(None)
    assert "UNKNOWN (QC_UNAVAILABLE)" in pf_step.format_passive_fit_qc_status({}, error_code="ANY")
    assert "UNKNOWN (QC_UNAVAILABLE)" in pf_step.format_passive_fit_qc_status("bad")  # type: ignore[arg-type]

    b_unk = pf_step.evaluate_multi_implant_passive_fit_qc(_tilted_pair_sites(20.0))
    b_fail = pf_step.evaluate_multi_implant_passive_fit_qc(_tilted_pair_sites(46.0))
    b_pass = pf_step.evaluate_multi_implant_passive_fit_qc(_parallel_mandible_sites())

    tampered_cases: List[Dict[str, Any]] = []

    # 1. Forged PASS on auto-angled UNKNOWN
    t1 = copy.deepcopy(b_unk)
    t1["status"] = "PASS"
    t1["passed"] = True
    t1["failure_reasons"] = ()
    t1["adapter_reasons"] = ()
    tampered_cases.append(t1)

    # 2. Forged PASS on upstream FAIL
    t2 = copy.deepcopy(b_fail)
    t2["status"] = "PASS"
    t2["passed"] = True
    t2["failure_reasons"] = ()
    tampered_cases.append(t2)

    # 3. Stripped adapter_reasons on angled FAIL
    t3 = copy.deepcopy(b_fail)
    t3["adapter_reasons"] = ()
    tampered_cases.append(t3)

    # 4. Tampered sheffield_gap_measured=True
    t4 = copy.deepcopy(b_pass)
    t4["sheffield_gap_measured"] = True
    tampered_cases.append(t4)

    # 5. Tampered draw_path_convention
    t5 = copy.deepcopy(b_pass)
    t5["draw_path_convention"] = "platform_to_apex"
    tampered_cases.append(t5)

    # 6. Mismatched selected_mua_angles_deg vs diagnostics
    t6 = copy.deepcopy(b_unk)
    t6["selected_mua_angles_deg"] = (0.0, 0.0)
    tampered_cases.append(t6)

    # 7. Mismatched optimal_draw_path_coronal_lps vs diagnostics
    t7 = copy.deepcopy(b_pass)
    t7["optimal_draw_path_coronal_lps"] = (0.0, 0.0, -1.0)
    tampered_cases.append(t7)

    # 8. Tampered disclaimer_vi with F06 token or slash
    t8 = copy.deepcopy(b_pass)
    t8["disclaimer_vi"] = "ESTIMATED 850 HU RESEARCH ONLY."
    tampered_cases.append(t8)

    # 9. Inconsistent diagnostics["overall_status"]
    t9 = copy.deepcopy(b_pass)
    t9["diagnostics"]["overall_status"] = "FAIL"
    tampered_cases.append(t9)

    for idx, tb in enumerate(tampered_cases):
        out = pf_step.format_passive_fit_qc_status(tb)
        assert "UNKNOWN (QC_UNAVAILABLE)" in out, f"Tamper case {idx + 1} was not rejected"


# ---------------------------------------------------------------------------
# 4. X-3 Global Identity, AST Hygiene (X-7, X-8), Standalone Load & 206-2 Monkeypatch
# ---------------------------------------------------------------------------


def test_19_x3_zero_duplicate_top_level_definitions_and_preexisting_globals_untouched() -> None:
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "passive_fit_step.py"
    src = step_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(step_path), feature_version=(3, 9))

    seen: Dict[str, int] = {}
    duplicates: List[Tuple[str, int, int]] = []
    for node in tree.body:
        names: List[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.append(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.append(alias.asname or alias.name.split(".")[0])
        for n in names:
            if n in seen:
                duplicates.append((n, seen[n], node.lineno))
            else:
                seen[n] = node.lineno

    assert duplicates == [], f"X-3 violation: duplicate top-level definitions: {duplicates}"

    # Verify lines 1..456 existing globals are still the exact original bindings.
    assert pf_step._ORIG_THR_FIELDS is pqc_mod._THRESHOLDS_FIELDS
    assert pf_step._ORIG_QC_FIELDS is pqc_mod._PASSIVE_FIT_QC_FIELDS
    assert pf_step._ORIG_SITE_FIELDS is pqc_mod._SITE_SPEC_FIELDS
    assert pf_step._ORIG_EVALUATE_QC is pqc_mod._ORIG_EVALUATE_QC
    assert pf_step._ORIG_JSON_DUMPS is json.dumps
    assert "multi_unit_passive_fit_diagnostics" in pf_step.__all__
    assert "evaluate_multi_implant_passive_fit_qc" in pf_step.__all__


def test_20_ast_hygiene_zero_re_zero_ortho_no_module_numpy_and_standalone_load() -> None:
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "passive_fit_step.py"
    src = step_path.read_text(encoding="utf-8")
    assert "from __future__ import annotations" in src
    assert "re.compile" not in src

    # X-8: zero banned ortho tokens & zero legacy branding anywhere (comments included)
    low = src.lower()
    banned_a = "".join(chr(c) for c in (98, 114, 97, 99, 107, 101, 116, 115))
    banned_b = "".join(chr(c) for c in (105, 110, 118, 105, 115, 97, 108, 105, 103, 110))
    legacy = "ce" + "ph" + "vn"
    assert banned_a not in low
    assert banned_b not in low
    assert legacy not in low

    tree = ast.parse(src, filename=str(step_path), feature_version=(3, 9))
    # X-8: root != "re" and alias.name != "re" (NOT startswith("re"), preserving ivn.review)
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imported_roots.add(root)
                assert root != "re"
                assert alias.name != "re"
                assert alias.asname != "re"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports forbidden"
            if node.module:
                root = node.module.split(".")[0]
                imported_roots.add(root)
                assert root != "re"
            for alias in node.names:
                assert alias.name != "re"
                assert alias.asname != "re"
    assert "re" not in imported_roots
    assert imported_roots.isdisjoint({"slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"})

    # X-7: zero module-level numpy import (only function-local inside pre-existing L235)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "numpy"
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "numpy"

    # Unregistered standalone importlib load (NO sys.modules[...] assignment!)
    unreg_name = "_unregistered_standalone_passive_fit_step_206"
    assert unreg_name not in sys.modules
    spec = importlib.util.spec_from_file_location(unreg_name, step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert unreg_name not in sys.modules

    loaded = mod.load_passive_fit_qc_preset()
    loaded_again = mod.load_passive_fit_qc_preset()
    assert loaded.preset_id == "passive_fit_qc_ivn_v1"
    assert loaded == loaded_again
    assert hash(loaded) == hash(loaded_again)
    assert "PassiveFitQCPreset(" in repr(loaded)
    with pytest.raises(AttributeError):
        loaded.preset_id = "tampered"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del loaded.preset_id  # type: ignore[misc]
    bundle = mod.evaluate_multi_implant_passive_fit_qc(_parallel_mandible_sites())
    assert bundle["status"] == "PASS"


def test_21_monkeypatch_detection_206_2_and_guard_binding_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sites = _parallel_mandible_sites()

    # 206-2: Existing _assert_not_monkeypatched() rejects patched _pqc or json.dumps fail-closed
    with monkeypatch.context() as mp:
        mp.setattr(pqc_mod, "evaluate_multi_unit_passive_fit_qc", lambda *a, **k: None)
        with pytest.raises(pf_step.PassiveFitStepError, match="MONKEYPATCH_DETECTED") as ei:
            pf_step.evaluate_multi_implant_passive_fit_qc(sites)
        assert ei.value.__cause__ is None

    with monkeypatch.context() as mp:
        mp.setattr(json, "dumps", lambda *a, **k: "{}")
        with pytest.raises(pf_step.PassiveFitStepError, match="MONKEYPATCH_DETECTED"):
            pf_step.evaluate_multi_implant_passive_fit_qc(sites)

    # Module-load-bound _a206_JSON_LOADS and _a206_VALIDATE_CLEAN_ID defeat post-import patches
    with monkeypatch.context() as mp:
        mp.setattr(json, "loads", lambda *a, **k: {})
        mp.setattr(phi_f06_guard, "validate_clean_identifier", lambda v, **k: str(v))
        b = pf_step.evaluate_multi_implant_passive_fit_qc(sites)
        assert b["status"] == "PASS"
        with pytest.raises(pf_step.PassiveFitStepError, match="INVALID_CASE_TAG"):
            pf_step.evaluate_multi_implant_passive_fit_qc(sites, case_tag="850 HU")


# ---------------------------------------------------------------------------
# 5. Real Clinical Demo Bundles (real_lower & real_upper, synthetic multi-site poses)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_key,fdis,straight_axis_lps,tilted_sign",
    [
        ("real_lower", (45, 42, 32, 35), (0.0, 0.0, -1.0), -1.0),
        ("real_upper", (15, 12, 22, 25), (0.0, 0.0, 1.0), 1.0),
    ],
)
def test_22_real_clinical_bundles_synthetic_multi_site_poses_x6(
    case_key: str,
    fdis: Tuple[int, int, int, int],
    straight_axis_lps: Tuple[float, float, float],
    tilted_sign: float,
) -> None:
    try:
        bundle = real_sample.get_real_bundle(case_key)
    except (ImportError, ModuleNotFoundError, RealSampleError) as exc:
        pytest.skip(f"Demo bundle {case_key} unavailable in this environment: {type(exc).__name__}")

    midx = reg_step.auto_mesh_index(bundle)
    verts = np.asarray(bundle.meshes[midx].vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] > 100
    c = np.mean(verts, axis=0)

    offsets = (
        (-15.0, 2.0, 0.0),
        (-5.5, -6.5, 0.0),
        (5.5, -6.5, 0.0),
        (15.0, 2.0, 0.0),
    )

    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-pf-206", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    # 1) Synthetic parallel straight poses on real-bundle CBCT_LPS anatomy -> PASS
    sites_straight = [
        (fdi, EditPose(tuple(float(x) for x in (c + np.asarray(off))), straight_axis_lps, 4.0, 10.0))
        for fdi, off in zip(fdis, offsets)
    ]
    b_pass = pf_step.evaluate_multi_implant_passive_fit_qc(
        sites_straight,
        case_tag=f"pf-{case_key}",
        review_graph=rg,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert (rg.a, rg.log) == snap
    txt_pass = pf_step.format_passive_fit_qc_status(b_pass)
    _assert_clean_status(txt_pass, expected_lines=3)
    assert ": PASS ·" in txt_pass

    # 2) Synthetic distal-tilted poses (20 deg each -> 40 deg divergence):
    #    a) Auto angled MUA -> UNKNOWN (ANGLED_MUA_HEX_INDEX_UNCONFIRMED)
    th20 = math.radians(20.0)
    distal_l = (math.sin(th20), 0.0, tilted_sign * math.cos(th20))
    distal_r = (-math.sin(th20), 0.0, tilted_sign * math.cos(th20))
    axes_tilted = (distal_l, straight_axis_lps, straight_axis_lps, distal_r)
    sites_tilted = [
        (fdi, EditPose(tuple(float(x) for x in (c + np.asarray(off))), ax, 4.0, 10.0))
        for fdi, off, ax in zip(fdis, offsets, axes_tilted)
    ]
    b_unk = pf_step.evaluate_multi_implant_passive_fit_qc(
        sites_tilted,
        case_tag=f"pf-{case_key}",
        review_graph=rg,
    )
    assert b_unk["status"] == "UNKNOWN"
    assert b_unk["passed"] is False
    assert b_unk["failure_reasons"] == ("ANGLED_MUA_HEX_INDEX_UNCONFIRMED",)
    assert b_unk["adapter_reasons"] == ("ANGLED_MUA_HEX_INDEX_UNCONFIRMED",)
    assert (rg.a, rg.log) == snap
    txt_unk = pf_step.format_passive_fit_qc_status(b_unk)
    _assert_clean_status(txt_unk, expected_lines=3)
    assert "UNKNOWN (ANGLED_MUA_HEX_INDEX_UNCONFIRMED)" in txt_unk

    #    b) Same tilted poses with test-injected fixed confirmed MUA angles + rotation dirs -> PASS
    b_fixed = pf_step.evaluate_multi_implant_passive_fit_qc(
        sites_tilted,
        optimize_mua_angles=False,
        site_mua_angles_deg={fdis[0]: 17.0, fdis[1]: 0.0, fdis[2]: 0.0, fdis[3]: 17.0},
        site_mua_rotation_dirs_lps={
            fdis[0]: (1.0, 0.0, 0.0),
            fdis[1]: None,
            fdis[2]: None,
            fdis[3]: (-1.0, 0.0, 0.0),
        },
        case_tag=f"pf-{case_key}",
        review_graph=rg,
    )
    assert b_fixed["status"] == "PASS"
    assert b_fixed["passed"] is True
    assert (rg.a, rg.log) == snap
    txt_fixed = pf_step.format_passive_fit_qc_status(b_fixed)
    _assert_clean_status(txt_fixed, expected_lines=3)
    assert ": PASS ·" in txt_fixed

    # 3) Synthetic severe 92 deg distal divergence -> FAIL with assumption disclosure on line 3
    th46 = math.radians(46.0)
    axes_fail = (
        (math.sin(th46), 0.0, tilted_sign * math.cos(th46)),
        straight_axis_lps,
        straight_axis_lps,
        (-math.sin(th46), 0.0, tilted_sign * math.cos(th46)),
    )
    sites_fail = [
        (fdi, EditPose(tuple(float(x) for x in (c + np.asarray(off))), ax, 4.0, 10.0))
        for fdi, off, ax in zip(fdis, offsets, axes_fail)
    ]
    b_fail = pf_step.evaluate_multi_implant_passive_fit_qc(
        sites_fail,
        case_tag=f"pf-{case_key}",
        review_graph=rg,
    )
    assert b_fail["status"] == "FAIL"
    assert b_fail["passed"] is False
    assert "PAIRWISE_DIVERGENCE_EXCEEDED" in b_fail["failure_reasons"]
    assert b_fail["adapter_reasons"] == ("ANGLED_MUA_HEX_INDEX_UNCONFIRMED",)
    assert (rg.a, rg.log) == snap
    txt_fail = pf_step.format_passive_fit_qc_status(b_fail)
    lines_fail = _assert_clean_status(txt_fail, expected_lines=3)
    assert ": FAIL ·" in lines_fail[0]
    assert "FAIL tính trên giá trị giả định" in lines_fail[2]
