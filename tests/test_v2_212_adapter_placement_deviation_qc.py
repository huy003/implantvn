"""Wave 26 Slice 7 (#212 ADAPTER-PLACEMENT-DEVIATION-QC): Pure-Python chairside adapter,
hardened zero-echo preset loader, Opus 212-1..212-4 clinical-honesty guards & status
formatter for V2-151 planned-vs-actual 3D implant placement deviation QC.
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
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.placement_deviation_qc import (  # noqa: E402
    PlacementDeviationQC,
    PlacementDeviationThresholds,
)
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import placement_deviation_step as dev_step  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_preset_dict() -> dict:
    return json.loads(dev_step.DEFAULT_PLACEMENT_DEVIATION_QC_PRESET.read_text(encoding="utf-8"))


def _rot_axis_angle(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / float(np.linalg.norm(a))
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    kx, ky, kz = float(a[0]), float(a[1]), float(a[2])
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return c * np.eye(3) + s * k_mat + (1.0 - c) * np.outer(a, a)


def _make_pose(
    platform_lps=(0.0, 0.0, 10.0),
    axis_lps=(0.0, 0.0, -1.0),
    length_mm=10.0,
    *,
    index_dir_lps=None,
    symmetry_fold=None,
):
    return SimpleNamespace(
        platform_lps=tuple(float(v) for v in platform_lps),
        axis_lps=tuple(float(v) for v in axis_lps),
        length_mm=float(length_mm),
        index_dir_lps=None if index_dir_lps is None else tuple(float(v) for v in index_dir_lps),
        symmetry_fold=symmetry_fold,
    )


def _realistic_pair_sites(
    *,
    lateral_mm: float = 0.30,
    shallow_mm: float = 0.20,
    tilt_deg: float = 1.5,
    roll_deg: float = 4.0,
    planned_length_mm: float = 10.0,
    placed_length_mm: float = 10.0,
    with_index: bool = True,
    symmetry_fold=6,
    site_id=36,
):
    """Build a single-site (planned, placed) pair with exact analytical deviations."""
    p_cor = np.array([10.0, 2.0, 12.0], dtype=np.float64)
    u_plan = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    idx_plan = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    perp2 = np.cross(u_plan, idx_plan)

    r_tilt = _rot_axis_angle(perp2, tilt_deg)
    u_act = r_tilt @ u_plan
    a_cor = p_cor + lateral_mm * idx_plan - shallow_mm * u_plan
    idx_act = _rot_axis_angle(u_act, roll_deg) @ (r_tilt @ idx_plan)

    plan_pose = _make_pose(
        p_cor,
        u_plan,
        planned_length_mm,
        index_dir_lps=idx_plan if with_index else None,
        symmetry_fold=symmetry_fold,
    )
    post_pose = _make_pose(
        a_cor,
        u_act,
        placed_length_mm,
        index_dir_lps=idx_act if with_index else None,
        symmetry_fold=symmetry_fold,
    )
    return [(site_id, plan_pose)], [(site_id, post_pose)]


def _assert_clean_status(status_txt: str, *, expected_lines: int = 3) -> list:
    assert "/" not in status_txt
    assert "\\" not in status_txt
    assert "\u00b5" not in status_txt
    assert "\u03bc" not in status_txt
    assert "calibrated" not in status_txt.lower()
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


def _se3_transforms_4() -> list:
    out = []
    shifts = (
        (1000.0, -750.0, 620.0),
        (-1120.0, 840.0, -530.0),
        (510.0, 1080.0, -920.0),
        (-680.0, -950.0, 1150.0),
    )
    for seed, shift in zip((2121, 2122, 2123, 2124), shifts):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        out.append(tf)
    return out


def _transform_pose_ns(pose: SimpleNamespace, tf: np.ndarray) -> SimpleNamespace:
    rot = tf[:3, :3]
    trans = tf[:3, 3]
    p_new = tuple((rot @ np.asarray(pose.platform_lps, dtype=np.float64) + trans).tolist())
    a_new = tuple((rot @ np.asarray(pose.axis_lps, dtype=np.float64)).tolist())
    i_new = (
        None
        if pose.index_dir_lps is None
        else tuple((rot @ np.asarray(pose.index_dir_lps, dtype=np.float64)).tolist())
    )
    return SimpleNamespace(
        platform_lps=p_new,
        axis_lps=a_new,
        length_mm=pose.length_mm,
        index_dir_lps=i_new,
        symmetry_fold=pose.symmetry_fold,
    )


# ---------------------------------------------------------------------------
# 1. Preset Schema, Governance & Adversarial Zero-Echo Loader Tests
# ---------------------------------------------------------------------------


def test_default_preset_schema_opus_overrides_and_phi_clean():
    expected_path = _REPO_ROOT / "config" / "presets" / "placement_deviation_qc_ivn.json"
    assert dev_step.DEFAULT_PLACEMENT_DEVIATION_QC_PRESET == expected_path
    assert expected_path.is_file()

    raw = _valid_preset_dict()
    assert raw["schema_version"] == 1
    assert raw["preset_id"] == "placement_deviation_qc_ivn_v1"
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert raw["frame"] == "CBCT_LPS"
    assert raw["units"] == "mm"
    assert raw["evidence_tier"] == "ESTIMATED"
    assert raw["review_mode"] == "draft_ai"
    assert raw["requires_doctor_confirmation"] is True
    # Opus 212-1: default_symmetry_fold MUST be 1 (NOT 6!).
    assert raw["assumptions"] == {"default_symmetry_fold": 1}
    # Opus Trim 2: max_postop_reg_rmse_mm in dedicated adapter_thresholds section.
    assert raw["adapter_thresholds"] == {"max_postop_reg_rmse_mm": 0.5}
    assert set(raw["parameters"].keys()) == dev_step._THR_FIELDS
    assert "/" not in raw["disclaimer_vi"]
    assert "\\" not in raw["disclaimer_vi"]
    assert "\u00b5" not in raw["disclaimer_vi"]
    assert "\u03bc" not in raw["disclaimer_vi"]
    assert "calibrated" not in raw["disclaimer_vi"].lower()

    cleaned = validate_clean_identifier(
        raw["disclaimer_vi"],
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )
    assert cleaned == raw["disclaimer_vi"]

    preset = dev_step.load_placement_deviation_qc_preset()
    assert type(preset) is dev_step.PlacementDeviationQCPreset
    assert type(preset.thresholds) is PlacementDeviationThresholds
    assert preset.default_symmetry_fold == 1
    assert preset.max_postop_reg_rmse_mm == pytest.approx(0.5)
    assert preset.thresholds.max_coronal_3d_mm == pytest.approx(1.5)
    assert preset.thresholds.max_coronal_lateral_mm == pytest.approx(1.2)
    assert preset.thresholds.max_apical_3d_mm == pytest.approx(2.0)
    assert preset.thresholds.max_apical_lateral_mm == pytest.approx(1.6)
    assert preset.thresholds.max_shallow_depth_mm == pytest.approx(1.0)
    assert preset.thresholds.max_overdrill_depth_mm == pytest.approx(0.8)
    assert preset.thresholds.max_angular_deviation_deg == pytest.approx(5.0)
    assert preset.thresholds.max_clocking_roll_deg == pytest.approx(15.0)
    assert preset.thresholds.max_length_discrepancy_mm == pytest.approx(0.5)


class _BadPathLikeEmpty:
    def __fspath__(self) -> str:
        return "   "


class _BadPathLikeBytes:
    def __fspath__(self) -> bytes:
        return b"/tmp/CANARY_BYTES_PATH_212.json"


class _BadPathLikeInt:
    def __fspath__(self):
        return 212


@pytest.mark.parametrize(
    "bad_path,expected_code",
    [
        (True, "INVALID_PRESET_PATH"),
        (False, "INVALID_PRESET_PATH"),
        (123, "INVALID_PRESET_PATH"),
        (4.5, "INVALID_PRESET_PATH"),
        (b"/tmp/CANARY.json", "INVALID_PRESET_PATH"),
        (["a"], "INVALID_PRESET_PATH"),
        ("", "EMPTY_PRESET_PATH"),
        ("   ", "EMPTY_PRESET_PATH"),
        (_BadPathLikeEmpty(), "EMPTY_PRESET_PATH"),
        (_BadPathLikeBytes(), "INVALID_PRESET_PATH"),
        (_BadPathLikeInt(), "INVALID_PRESET_PATH"),
    ],
)
def test_preset_loader_rejects_bad_paths_zero_echo(bad_path, expected_code):
    with pytest.raises(dev_step.PlacementDeviationStepError) as exc_info:
        dev_step.load_placement_deviation_qc_preset(bad_path)
    msg = str(exc_info.value)
    assert expected_code in msg
    assert "CANARY" not in msg
    assert exc_info.value.__cause__ is None


def test_preset_loader_missing_file_and_dir_zero_echo(tmp_path):
    canary = "SECRET_PATIENT_CASE_CANARY_2120"
    missing = tmp_path / canary / "missing_dev_preset.json"
    with pytest.raises(dev_step.PlacementDeviationStepError) as exc_info:
        dev_step.load_placement_deviation_qc_preset(missing)
    msg = str(exc_info.value)
    assert canary not in msg
    assert "missing_dev_preset.json" not in msg
    assert str(tmp_path) not in msg
    assert exc_info.value.__cause__ is None

    dir_target = tmp_path / "CANARY_DIR_212"
    dir_target.mkdir()
    with pytest.raises(dev_step.PlacementDeviationStepError) as exc_dir:
        dev_step.load_placement_deviation_qc_preset(dir_target)
    assert "CANARY_DIR_212" not in str(exc_dir.value)
    assert "NOT_REGULAR_FILE" in str(exc_dir.value)


def test_preset_loader_rejects_schema_tampering_and_f06_zero_echo(tmp_path):
    cases = [
        ("bsr_observed", lambda d: d.__setitem__("preset_source", "bsr_observed")),
        ("unknown_source", lambda d: d.__setitem__("preset_source", "CANARY_SRC_212")),
        ("bad_schema_ver", lambda d: d.__setitem__("schema_version", 2)),
        ("bool_schema_ver", lambda d: d.__setitem__("schema_version", True)),
        ("bad_frame", lambda d: d.__setitem__("frame", "RAS_CANARY")),
        ("bad_units", lambda d: d.__setitem__("units", "cm_CANARY")),
        ("bad_tier", lambda d: d.__setitem__("evidence_tier", "VERIFIED_CANARY")),
        ("bad_review_mode", lambda d: d.__setitem__("review_mode", "approved")),
        ("false_confirm", lambda d: d.__setitem__("requires_doctor_confirmation", False)),
        ("int_confirm", lambda d: d.__setitem__("requires_doctor_confirmation", 1)),
        ("extra_top_key", lambda d: d.__setitem__("SECRET_TOP_CANARY", "VAL_1")),
        ("missing_assumptions", lambda d: d.pop("assumptions")),
        ("missing_adapter_thr", lambda d: d.pop("adapter_thresholds")),
        ("extra_assumption_key", lambda d: d["assumptions"].__setitem__("SECRET_ASSUMP", 1)),
        # Opus 212-1: default_symmetry_fold != 1 MUST be rejected!
        ("fold_6_forbidden", lambda d: d["assumptions"].__setitem__("default_symmetry_fold", 6)),
        ("fold_bool_forbidden", lambda d: d["assumptions"].__setitem__("default_symmetry_fold", True)),
        ("extra_adapter_thr", lambda d: d["adapter_thresholds"].__setitem__("SECRET_THR", 0.5)),
        ("neg_reg_rmse", lambda d: d["adapter_thresholds"].__setitem__("max_postop_reg_rmse_mm", -0.1)),
        ("huge_reg_rmse", lambda d: d["adapter_thresholds"].__setitem__("max_postop_reg_rmse_mm", 101.0)),
        ("bool_reg_rmse", lambda d: d["adapter_thresholds"].__setitem__("max_postop_reg_rmse_mm", True)),
        ("extra_param_key", lambda d: d["parameters"].__setitem__("SECRET_PARAM", 1.0)),
        ("missing_param_key", lambda d: d["parameters"].pop("max_clocking_roll_deg")),
        ("bool_param", lambda d: d["parameters"].__setitem__("max_coronal_3d_mm", True)),
        ("neg_param", lambda d: d["parameters"].__setitem__("max_coronal_3d_mm", -0.1)),
        ("bad_preset_id", lambda d: d.__setitem__("preset_id", "_CANARY_LEAD")),
        ("f06_preset_id", lambda d: d.__setitem__("preset_id", "dev_850_HU")),
        ("slash_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Lệch 3D A/P CANARY_SLASH")),
        ("backslash_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Lệch \\ CANARY_BSLASH")),
        ("micro_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Sai số 0.5 \u00b5m CANARY_MICRO")),
        ("greek_mu_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Sai số 0.5 \u03bcm CANARY_MU")),
        ("calibrated_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Model calibrated CANARY_CAL")),
        ("uncalibrated_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Model uncalibrated CANARY_UNCAL")),
        ("f06_hu_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Giá trị 850 HU CANARY_F06")),
        ("phi_email_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Liên hệ doctor@clinic.vn CANARY")),
        ("bidi_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "An toàn \u202e CANARY_BIDI")),
        ("ws_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "  CANARY_PAD  ")),
    ]
    for name, mutator in cases:
        data = _valid_preset_dict()
        mutator(data)
        p = tmp_path / f"bad_{name}_CANARYFILE.json"
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(dev_step.PlacementDeviationStepError) as exc_info:
            dev_step.load_placement_deviation_qc_preset(p)
        msg = str(exc_info.value)
        if "disclaimer" in name:
            assert "INVALID_DISCLAIMER" in msg
        assert "CANARY" not in msg, f"canary leaked in {name}: {msg}"
        assert "doctor@clinic.vn" not in msg
        assert "850" not in msg
        assert str(tmp_path) not in msg
        assert exc_info.value.__cause__ is None


@pytest.mark.parametrize("bad_literal", ["NaN", "Infinity", "-Infinity"])
def test_preset_loader_rejects_non_finite_neg_zero_dup_keys_size_and_utf8(tmp_path, bad_literal):
    raw_text = dev_step.DEFAULT_PLACEMENT_DEVIATION_QC_PRESET.read_text(encoding="utf-8")
    p = tmp_path / f"CANARY_{bad_literal}.json"
    p.write_text(raw_text.replace("1.5", bad_literal, 1), encoding="utf-8")
    with pytest.raises(dev_step.PlacementDeviationStepError) as exc_info:
        dev_step.load_placement_deviation_qc_preset(p)
    assert "CANARY" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    p_nz = tmp_path / "CANARY_negzero.json"
    p_nz.write_text(
        raw_text.replace('"max_postop_reg_rmse_mm": 0.5', '"max_postop_reg_rmse_mm": -0.0'),
        encoding="utf-8",
    )
    with pytest.raises(dev_step.PlacementDeviationStepError) as exc_nz:
        dev_step.load_placement_deviation_qc_preset(p_nz)
    assert "NEGATIVE_ZERO_REJECTED" in str(exc_nz.value)
    assert "CANARY" not in str(exc_nz.value)

    p_dup = tmp_path / "CANARY_dup.json"
    p_dup.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(dev_step.PlacementDeviationStepError) as exc_dup:
        dev_step.load_placement_deviation_qc_preset(p_dup)
    assert "DUPLICATE_JSON_KEY" in str(exc_dup.value)

    p_big = tmp_path / "CANARY_BIG.json"
    p_big.write_bytes(b" " * (65536 + 10))
    with pytest.raises(dev_step.PlacementDeviationStepError) as exc_big:
        dev_step.load_placement_deviation_qc_preset(p_big)
    assert "PRESET_FILE_TOO_LARGE" in str(exc_big.value)
    assert "CANARY_BIG" not in str(exc_big.value)

    p_bad_utf8 = tmp_path / "CANARY_UTF8.json"
    p_bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(dev_step.PlacementDeviationStepError) as exc_utf8:
        dev_step.load_placement_deviation_qc_preset(p_bad_utf8)
    assert "INVALID_UTF8" in str(exc_utf8.value)


def test_preset_loader_rejects_symlinks_and_inode_toctou(tmp_path, monkeypatch):
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "preset.json"
    real_file.write_text(
        dev_step.DEFAULT_PLACEMENT_DEVIATION_QC_PRESET.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    ok_preset = dev_step.load_placement_deviation_qc_preset(real_file)
    assert ok_preset.preset_id == "placement_deviation_qc_ivn_v1"

    # 1) Leaf symlink
    leaf_link = tmp_path / "CANARY_LEAF_LINK.json"
    leaf_link.symlink_to(real_file)
    with pytest.raises(dev_step.PlacementDeviationStepError) as e_leaf:
        dev_step.load_placement_deviation_qc_preset(leaf_link)
    assert "SYMLINK_PATH_REJECTED" in str(e_leaf.value)
    assert "CANARY_LEAF_LINK" not in str(e_leaf.value)

    # 2) Parent directory symlink
    dir_link = tmp_path / "CANARY_DIR_LINK"
    dir_link.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(dev_step.PlacementDeviationStepError) as e_parent:
        dev_step.load_placement_deviation_qc_preset(dir_link / "preset.json")
    assert "SYMLINK_PATH_REJECTED" in str(e_parent.value)
    assert "CANARY_DIR_LINK" not in str(e_parent.value)

    # 3) Simulated TOCTOU inode swap between lstat and fstat
    real_fstat = os.fstat

    def _spoofed_fstat(fd: int):
        st = real_fstat(fd)
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_size=st.st_size,
            st_dev=st.st_dev,
            st_ino=st.st_ino + 1,
        )

    monkeypatch.setattr(dev_step._a212_os_mod, "fstat", _spoofed_fstat)
    with pytest.raises(dev_step.PlacementDeviationStepError) as e_toctou:
        dev_step.load_placement_deviation_qc_preset(real_file)
    assert "INVALID_FILE_DESCRIPTOR" in str(e_toctou.value)


# ---------------------------------------------------------------------------
# 2. Rule 5a (Zero Fabricated Post-Op Poses) & Opus 212-1/212-2/212-3/212-4
# ---------------------------------------------------------------------------


def test_rule_5a_zero_fabricated_postop_poses_and_site_set_matching():
    planned, placed = _realistic_pair_sites()

    for bad_placed in (None, []):
        with pytest.raises(dev_step.PlacementDeviationStepError, match="POSTOP_POSES_REQUIRED"):
            dev_step.evaluate_chairside_placement_deviation_qc(planned, bad_placed, reg_rmse_mm=0.2)

    for bad_planned in (None, []):
        with pytest.raises(dev_step.PlacementDeviationStepError, match="PLANNED_POSES_REQUIRED"):
            dev_step.evaluate_chairside_placement_deviation_qc(bad_planned, placed, reg_rmse_mm=0.2)

    # Site set mismatch
    _, placed_other = _realistic_pair_sites(site_id=46)
    with pytest.raises(dev_step.PlacementDeviationStepError, match="SITE_SET_MISMATCH"):
        dev_step.evaluate_chairside_placement_deviation_qc(planned, placed_other, reg_rmse_mm=0.2)

    # Mixed FDI and custom site IDs
    _, placed_custom = _realistic_pair_sites(site_id="FDI-36")
    with pytest.raises(dev_step.PlacementDeviationStepError, match="MIXED_FDI_AND_CUSTOM_IDS"):
        dev_step.evaluate_chairside_placement_deviation_qc(planned, placed_custom, reg_rmse_mm=0.2)

    # Duplicate NFC/NFD site IDs
    s_nfc = (unicodedata.normalize("NFC", "Hàm_36"), planned[0][1])
    s_nfd = (unicodedata.normalize("NFD", "Hàm_36"), planned[0][1])
    with pytest.raises(dev_step.PlacementDeviationStepError, match="DUPLICATE_SITE_ID"):
        dev_step.evaluate_chairside_placement_deviation_qc([s_nfc, s_nfd], [s_nfc, s_nfd], reg_rmse_mm=0.2)

    # Broken iterator cannot leak PHI
    class _BrokenIter:
        def __iter__(self):
            raise ValueError("PatientName:SECRET_PHI_212")

    with pytest.raises(dev_step.PlacementDeviationStepError) as exc_it:
        dev_step.evaluate_chairside_placement_deviation_qc(planned, _BrokenIter(), reg_rmse_mm=0.2)
    assert "SECRET_PHI_212" not in str(exc_it.value)
    assert exc_it.value.__cause__ is None

    # Oversized > 256 sites rejected
    too_many = [(f"S-{i:03d}", planned[0][1]) for i in range(257)]
    with pytest.raises(dev_step.PlacementDeviationStepError, match="TOO_MANY_SITES"):
        dev_step.evaluate_chairside_placement_deviation_qc(too_many, too_many, reg_rmse_mm=0.2)


def test_opus_212_1_default_fold_1_no_aliasing_and_unverified_fold_downgrade():
    # 1) 60-degree misclock with NO explicit fold -> preset fold=1 (NOT 6!) catches 60° > 15° -> FAIL!
    plan_60, post_60 = _realistic_pair_sites(roll_deg=60.0, symmetry_fold=None)
    b_60 = dev_step.evaluate_chairside_placement_deviation_qc(plan_60, post_60, reg_rmse_mm=0.15)
    assert b_60["default_symmetry_fold"] == 1
    assert b_60["upstream_status"] == "FAIL"
    assert b_60["status"] == "FAIL"
    assert b_60["passed"] is False
    assert b_60["diagnostics"]["cohort_metrics"]["max_clocking_roll_deg"] == pytest.approx(60.0, abs=1e-11)
    assert "INDEX_CLOCKING_ROLL_EXCEEDED" in b_60["failure_reasons"]
    assert "CLOCKING_SYMMETRY_FOLD_UNVERIFIED" in b_60["adapter_reasons"]

    # 2) Small 4° roll with index dirs supplied, NO per-site fold & NO caller override -> PASS downgraded to UNKNOWN!
    plan_4, post_4 = _realistic_pair_sites(roll_deg=4.0, symmetry_fold=None)
    b_unv = dev_step.evaluate_chairside_placement_deviation_qc(plan_4, post_4, reg_rmse_mm=0.15)
    assert b_unv["upstream_status"] == "PASS"
    assert b_unv["diagnostics"]["status"] == "PASS"  # upstream diag untouched!
    assert b_unv["status"] == "UNKNOWN"
    assert b_unv["passed"] is False
    assert b_unv["clocking_symmetry_fold_unverified"] is True
    assert b_unv["adapter_reasons"] == ("CLOCKING_SYMMETRY_FOLD_UNVERIFIED",)
    assert b_unv["failure_reasons"] == ("CLOCKING_SYMMETRY_FOLD_UNVERIFIED",)
    txt_unv = dev_step.format_placement_deviation_qc_status(b_unv)
    _assert_clean_status(txt_unv)
    assert "UNKNOWN (CLOCKING_SYMMETRY_FOLD_UNVERIFIED)" in txt_unv

    # 3) Explicit per-site fold=6 (supplied on planned site) with 64° roll (= 4° mod 60°) -> PASS!
    plan_hex, post_hex = _realistic_pair_sites(roll_deg=64.0, symmetry_fold=6)
    post_hex_no_fold = [(post_hex[0][0], SimpleNamespace(**{**vars(post_hex[0][1]), "symmetry_fold": None}))]
    b_hex = dev_step.evaluate_chairside_placement_deviation_qc(plan_hex, post_hex_no_fold, reg_rmse_mm=0.15)
    assert b_hex["status"] == "PASS"
    assert b_hex["passed"] is True
    assert b_hex["clocking_symmetry_fold_unverified"] is False
    assert b_hex["diagnostics"]["cohort_metrics"]["max_clocking_roll_deg"] == pytest.approx(4.0, abs=1e-11)

    # 4) Explicit caller override default_symmetry_fold=3 (tri-lobe): 60° fails, 124° (=4°) passes!
    b_tri_fail = dev_step.evaluate_chairside_placement_deviation_qc(
        plan_60, post_60, reg_rmse_mm=0.15, default_symmetry_fold=3
    )
    assert b_tri_fail["status"] == "FAIL"
    assert b_tri_fail["diagnostics"]["cohort_metrics"]["max_clocking_roll_deg"] == pytest.approx(60.0, abs=1e-11)
    assert b_tri_fail["clocking_symmetry_fold_unverified"] is False

    plan_124, post_124 = _realistic_pair_sites(roll_deg=124.0, symmetry_fold=None)
    b_tri_pass = dev_step.evaluate_chairside_placement_deviation_qc(
        plan_124, post_124, reg_rmse_mm=0.15, default_symmetry_fold=3
    )
    assert b_tri_pass["status"] == "PASS"
    assert b_tri_pass["passed"] is True
    assert b_tri_pass["clocking_symmetry_fold_unverified"] is False
    assert b_tri_pass["diagnostics"]["cohort_metrics"]["max_clocking_roll_deg"] == pytest.approx(4.0, abs=1e-11)

    # 5) Conflicting per-site symmetry folds rejected
    plan_f6, _ = _realistic_pair_sites(symmetry_fold=6)
    _, post_f3 = _realistic_pair_sites(symmetry_fold=3)
    with pytest.raises(dev_step.PlacementDeviationStepError, match="SYMMETRY_FOLD_MISMATCH"):
        dev_step.evaluate_chairside_placement_deviation_qc(plan_f6, post_f3, reg_rmse_mm=0.15)

    for bad_fold in (True, 5, 0, -1, 6.0):
        with pytest.raises(dev_step.PlacementDeviationStepError, match="INVALID_SYMMETRY_FOLD"):
            dev_step.evaluate_chairside_placement_deviation_qc(
                plan_4, post_4, reg_rmse_mm=0.15, default_symmetry_fold=bad_fold  # type: ignore[arg-type]
            )


def test_opus_212_2_reg_rmse_validation_exceeded_unmeasured_and_guard_band():
    planned, placed = _realistic_pair_sites(lateral_mm=0.30, shallow_mm=0.20, tilt_deg=1.5, roll_deg=4.0, symmetry_fold=6)

    # Strict reg_rmse_mm type/range checks (reject bool, subclasses, numpy scalars, non-finite, out-of-range)
    class _EvilFloat(float):
        pass

    class _EvilInt(int):
        pass

    for bad_rmse in (
        True,
        False,
        np.bool_(False),
        np.float64(0.2),
        _EvilFloat(0.2),
        _EvilInt(1),
        "0.2",
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.01,
        100.01,
        10**400,
    ):
        with pytest.raises(dev_step.PlacementDeviationStepError):
            dev_step.evaluate_chairside_placement_deviation_qc(planned, placed, reg_rmse_mm=bad_rmse)  # type: ignore[arg-type]

    # -0.0 normalized cleanly to +0.0
    b_nz = dev_step.evaluate_chairside_placement_deviation_qc(planned, placed, reg_rmse_mm=-0.0)
    assert b_nz["status"] == "PASS"
    assert b_nz["reg_rmse_mm"] == 0.0
    assert math.copysign(1.0, b_nz["reg_rmse_mm"]) > 0.0

    # reg_rmse_mm=None -> PASS downgraded to UNKNOWN (POSTOP_REGISTRATION_RMSE_UNMEASURED)
    b_none = dev_step.evaluate_chairside_placement_deviation_qc(planned, placed, reg_rmse_mm=None)
    assert b_none["upstream_status"] == "PASS"
    assert b_none["diagnostics"]["status"] == "PASS"
    assert b_none["status"] == "UNKNOWN"
    assert b_none["passed"] is False
    assert b_none["reg_uncertainty_measured"] is False
    assert b_none["reg_rmse_mm"] is None
    assert b_none["failure_reasons"] == ("POSTOP_REGISTRATION_RMSE_UNMEASURED",)
    txt_none = dev_step.format_placement_deviation_qc_status(b_none)
    _assert_clean_status(txt_none)
    assert "CHƯA ĐO" in txt_none
    assert "UNKNOWN (POSTOP_REGISTRATION_RMSE_UNMEASURED)" in txt_none

    # reg_rmse_mm=None preserves upstream FAIL!
    p_fail, a_fail = _realistic_pair_sites(lateral_mm=1.80, shallow_mm=0.0, tilt_deg=0.0, roll_deg=0.0, symmetry_fold=6)
    b_fail_unm = dev_step.evaluate_chairside_placement_deviation_qc(p_fail, a_fail, reg_rmse_mm=None)
    assert b_fail_unm["upstream_status"] == "FAIL"
    assert b_fail_unm["status"] == "FAIL"
    assert b_fail_unm["passed"] is False
    assert "CORONAL_3D_DEVIATION_EXCEEDED" in b_fail_unm["failure_reasons"]
    assert "POSTOP_REGISTRATION_RMSE_UNMEASURED" in b_fail_unm["failure_reasons"]

    # reg_rmse_mm > max_postop_reg_rmse_mm (0.50) forces FAIL even on tight geometry!
    b_exc = dev_step.evaluate_chairside_placement_deviation_qc(planned, placed, reg_rmse_mm=0.55)
    assert b_exc["upstream_status"] == "PASS"
    assert b_exc["status"] == "FAIL"
    assert b_exc["passed"] is False
    assert b_exc["failure_reasons"] == ("POSTOP_REGISTRATION_RMSE_EXCEEDED",)
    txt_exc = dev_step.format_placement_deviation_qc_status(b_exc)
    _assert_clean_status(txt_exc)
    assert "VƯỢT ngưỡng" in txt_exc

    # --- Guard band (212-2): WITHIN_REGISTRATION_UNCERTAINTY ---
    # (a) Coronal 3D: lateral=1.15, shallow=0.40 -> cor_3d = sqrt(1.15^2 + 0.40^2) ~= 1.2176 <= 1.50 (PASS upstream).
    #     With reg_rmse_mm=0.35 (<= 0.50): 1.2176 + 0.35 = 1.5676 > 1.50 -> UNKNOWN (WITHIN_REGISTRATION_UNCERTAINTY)!
    p_c3, a_c3 = _realistic_pair_sites(lateral_mm=1.15, shallow_mm=0.40, tilt_deg=0.0, roll_deg=2.0, symmetry_fold=6)
    b_gb_c3 = dev_step.evaluate_chairside_placement_deviation_qc(p_c3, a_c3, reg_rmse_mm=0.35)
    assert b_gb_c3["upstream_status"] == "PASS"
    assert b_gb_c3["status"] == "UNKNOWN"
    assert b_gb_c3["passed"] is False
    assert b_gb_c3["within_registration_uncertainty"] is True
    assert b_gb_c3["failure_reasons"] == ("WITHIN_REGISTRATION_UNCERTAINTY",)
    txt_gb = dev_step.format_placement_deviation_qc_status(b_gb_c3)
    _assert_clean_status(txt_gb)
    assert "vùng bất định" in txt_gb
    # Same site with tighter reg_rmse_mm=0.20 -> 1.2176 + 0.20 <= 1.50 -> PASS!
    b_gb_c3_ok = dev_step.evaluate_chairside_placement_deviation_qc(p_c3, a_c3, reg_rmse_mm=0.20)
    assert b_gb_c3_ok["status"] == "PASS"
    assert b_gb_c3_ok["within_registration_uncertainty"] is False

    # (b) Apical 3D: lateral=1.0, tilt=4.5° (10*sin(4.5°)=0.785 -> apical_lat=1.785? keep lat<=1.6):
    #     Use lateral=0.80, tilt=4.5° -> apical_3d ~= 1.585; use shallow=0.70, lateral=0.80, tilt=4.5°:
    #     cor_lat=0.80 <= 1.2, cor_3d=1.063 <= 1.5, ap_lat=1.585 <= 1.6, ap_3d=sqrt(1.585^2 + 0.731^2) ~= 1.745 <= 2.0.
    #     With reg_rmse_mm=0.30: cor_3d+0.30=1.363<=1.5, shallow+0.30=1.00<=1.0, ap_3d+0.30=2.045>2.0 -> UNKNOWN!
    p_a3, a_a3 = _realistic_pair_sites(lateral_mm=0.80, shallow_mm=0.65, tilt_deg=4.5, roll_deg=2.0, symmetry_fold=6)
    b_gb_a3 = dev_step.evaluate_chairside_placement_deviation_qc(p_a3, a_a3, reg_rmse_mm=0.30)
    assert b_gb_a3["upstream_status"] == "PASS"
    assert b_gb_a3["status"] == "UNKNOWN"
    assert b_gb_a3["within_registration_uncertainty"] is True
    assert b_gb_a3["failure_reasons"] == ("WITHIN_REGISTRATION_UNCERTAINTY",)

    # (c) Shallow depth: shallow=+0.75 (<= 1.00), reg_rmse=0.30 -> 0.75 + 0.30 = 1.05 > 1.00 -> UNKNOWN!
    p_sh, a_sh = _realistic_pair_sites(lateral_mm=0.10, shallow_mm=0.75, tilt_deg=0.0, roll_deg=2.0, symmetry_fold=6)
    b_gb_sh = dev_step.evaluate_chairside_placement_deviation_qc(p_sh, a_sh, reg_rmse_mm=0.30)
    assert b_gb_sh["upstream_status"] == "PASS"
    assert b_gb_sh["status"] == "UNKNOWN"
    assert b_gb_sh["failure_reasons"] == ("WITHIN_REGISTRATION_UNCERTAINTY",)

    # (d) Overdrill depth: shallow=-0.55 (overdrill=0.55 <= 0.80), reg_rmse=0.30 -> 0.55 + 0.30 = 0.85 > 0.80 -> UNKNOWN!
    p_od, a_od = _realistic_pair_sites(lateral_mm=0.10, shallow_mm=-0.55, tilt_deg=0.0, roll_deg=2.0, symmetry_fold=6)
    b_gb_od = dev_step.evaluate_chairside_placement_deviation_qc(p_od, a_od, reg_rmse_mm=0.30)
    assert b_gb_od["upstream_status"] == "PASS"
    assert b_gb_od["status"] == "UNKNOWN"
    assert b_gb_od["failure_reasons"] == ("WITHIN_REGISTRATION_UNCERTAINTY",)


def test_opus_212_3_copy_plan_forgery_guard():
    # Identical planned == placed pose -> upstream PASS downgraded to UNKNOWN (POSTOP_POSE_IDENTICAL_TO_PLAN)!
    plan_id, post_id = _realistic_pair_sites(
        lateral_mm=0.0, shallow_mm=0.0, tilt_deg=0.0, roll_deg=0.0, symmetry_fold=6
    )
    b_id = dev_step.evaluate_chairside_placement_deviation_qc(plan_id, post_id, reg_rmse_mm=0.15)
    assert b_id["upstream_status"] == "PASS"
    assert b_id["diagnostics"]["status"] == "PASS"
    assert b_id["status"] == "UNKNOWN"
    assert b_id["passed"] is False
    assert b_id["identical_to_plan_detected"] is True
    assert b_id["failure_reasons"] == ("POSTOP_POSE_IDENTICAL_TO_PLAN",)
    txt_id = dev_step.format_placement_deviation_qc_status(b_id)
    _assert_clean_status(txt_id)
    assert "POSTOP_POSE_IDENTICAL_TO_PLAN" in txt_id

    # Multi-site where only one site is exact-zero and the second has real deviation -> PASS (not forgery)
    plan_ok, post_ok = _realistic_pair_sites(
        lateral_mm=0.25, shallow_mm=0.15, tilt_deg=1.0, roll_deg=3.0, symmetry_fold=6, site_id=46
    )
    b_multi = dev_step.evaluate_chairside_placement_deviation_qc(
        plan_id + plan_ok, post_id + post_ok, reg_rmse_mm=0.15
    )
    assert b_multi["status"] == "PASS"
    assert b_multi["identical_to_plan_detected"] is False

    # Same coronal/apical but real 3° clocking roll -> NOT identical to plan -> PASS
    plan_roll, post_roll = _realistic_pair_sites(
        lateral_mm=0.0, shallow_mm=0.0, tilt_deg=0.0, roll_deg=3.0, symmetry_fold=6
    )
    b_roll = dev_step.evaluate_chairside_placement_deviation_qc(plan_roll, post_roll, reg_rmse_mm=0.15)
    assert b_roll["status"] == "PASS"
    assert b_roll["identical_to_plan_detected"] is False


def test_opus_212_4_duck_typed_poses_and_upstream_length_discrepancy():
    # Mix ImplantPlan, duck-typed SimpleNamespace, explicit (coronal_lps, apical_lps) dict, and wrapper object
    plan_1 = (
        36,
        ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 10.0), (0.0, 0.0, -1.0), "none"),
    )
    post_1 = (
        36,
        {
            "platform_lps": np.array([0.2, 0.0, 10.1], dtype=np.float64),
            "axis_lps": np.array([0.0, 0.0, -2.0], dtype=np.float64),
            "length_mm": np.float64(10.0),
        },
    )
    plan_2 = SimpleNamespace(
        fdi=46,
        coronal_lps=(20.0, 0.0, 10.0),
        apical_lps=(20.0, 0.0, 0.0),
        index_dir_lps=(1.0, 0.0, 0.0),
        symmetry_fold=6,
    )
    post_2 = SimpleNamespace(
        fdi=46,
        pose={
            "coronal_lps": (20.2, 0.0, 10.0),
            "apical_lps": (20.2, 0.0, 0.0),
            "index_dir_lps": (1.0, 0.0, 0.0),
            "symmetry_fold": 6,
        },
    )
    # Site 36 has no index_dir_lps -> upstream CLOCKING_INDEX_MISSING (UNKNOWN)
    b_mix = dev_step.evaluate_chairside_placement_deviation_qc(
        [plan_1, plan_2], [post_1, post_2], reg_rmse_mm=0.15
    )
    assert b_mix["upstream_status"] == "UNKNOWN"
    assert b_mix["status"] == "UNKNOWN"
    assert b_mix["failure_reasons"] == ("CLOCKING_INDEX_MISSING",)
    assert b_mix["site_ids"] == ("FDI-36", "FDI-46")

    # Planned length=10.0 vs placed length=11.0 -> upstream IMPLANT_LENGTH_DISCREPANCY_EXCEEDED (no silent override!)
    p_len, a_len = _realistic_pair_sites(
        lateral_mm=0.0, shallow_mm=0.0, tilt_deg=0.0, roll_deg=0.0,
        planned_length_mm=10.0, placed_length_mm=11.0, symmetry_fold=6,
    )
    b_len = dev_step.evaluate_chairside_placement_deviation_qc(p_len, a_len, reg_rmse_mm=0.10)
    assert b_len["status"] == "FAIL"
    assert b_len["diagnostics"]["cohort_metrics"]["max_length_discrepancy_mm"] == pytest.approx(1.0, abs=1e-12)
    assert "IMPLANT_LENGTH_DISCREPANCY_EXCEEDED" in b_len["failure_reasons"]

    # Ambiguous pose with both platform_lps and coronal_lps rejected
    ambig = SimpleNamespace(
        fdi=36,
        platform_lps=(0.0, 0.0, 10.0),
        axis_lps=(0.0, 0.0, -1.0),
        length_mm=10.0,
        coronal_lps=(0.0, 0.0, 10.0),
        apical_lps=(0.0, 0.0, 0.0),
    )
    with pytest.raises(dev_step.PlacementDeviationStepError, match="AMBIGUOUS_POSE_GEOMETRY"):
        dev_step.evaluate_chairside_placement_deviation_qc([ambig], [ambig], reg_rmse_mm=0.10)


# ---------------------------------------------------------------------------
# 3. SE(3) 1000 mm Invariance, ReviewGraph Immutability & Formatter Tampering
# ---------------------------------------------------------------------------


def test_se3_1000mm_invariance_and_review_graph_readonly():
    p1, a1 = _realistic_pair_sites(lateral_mm=0.35, shallow_mm=0.25, tilt_deg=2.0, roll_deg=65.0, symmetry_fold=6, site_id=36)
    p2, a2 = _realistic_pair_sites(lateral_mm=0.20, shallow_mm=-0.15, tilt_deg=1.0, roll_deg=3.0, symmetry_fold=6, site_id=46)
    planned = p1 + p2
    placed = a1 + a2

    rg = ReviewGraph()
    rg.add(Artifact(id="dev-212-test", kind="implant_plan", version=1, state="draft_ai"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    ref = dev_step.evaluate_chairside_placement_deviation_qc(
        planned, placed, reg_rmse_mm=0.20, case_tag="dev_se3", review_graph=rg
    )
    assert ref["status"] == "PASS"
    assert ref["passed"] is True
    assert ref["diagnostics"]["review_graph"]["attached"] is True
    assert ref["diagnostics"]["review_graph"]["mutated"] is False
    assert (rg.a, rg.log) == rg_snap

    ref_m = ref["diagnostics"]["cohort_metrics"]
    for tf in _se3_transforms_4():
        t_plan = [(sid, _transform_pose_ns(pose, tf)) for sid, pose in planned]
        t_post = [(sid, _transform_pose_ns(pose, tf)) for sid, pose in placed]
        got = dev_step.evaluate_chairside_placement_deviation_qc(
            t_plan, t_post, reg_rmse_mm=0.20, case_tag="dev_se3"
        )
        assert got["status"] == "PASS"
        for k, v_ref in ref_m.items():
            assert abs(got["diagnostics"]["cohort_metrics"][k] - v_ref) < 1e-10, f"SE(3) drift on {k}"

    # Copy-plan forgery guard also invariant under SE(3) 1000 mm
    p_id, a_id = _realistic_pair_sites(lateral_mm=0.0, shallow_mm=0.0, tilt_deg=0.0, roll_deg=0.0, symmetry_fold=6)
    for tf in _se3_transforms_4():
        t_p = [(sid, _transform_pose_ns(pose, tf)) for sid, pose in p_id]
        t_a = [(sid, _transform_pose_ns(pose, tf)) for sid, pose in a_id]
        got_id = dev_step.evaluate_chairside_placement_deviation_qc(t_p, t_a, reg_rmse_mm=0.20)
        assert got_id["status"] == "UNKNOWN"
        assert got_id["identical_to_plan_detected"] is True
        assert got_id["failure_reasons"] == ("POSTOP_POSE_IDENTICAL_TO_PLAN",)

    # Spoofed ReviewGraph subclass rejected fail-closed
    class _SpoofedRG(ReviewGraph):
        pass

    with pytest.raises(dev_step.PlacementDeviationStepError, match="review_graph"):
        dev_step.evaluate_chairside_placement_deviation_qc(planned, placed, reg_rmse_mm=0.20, review_graph=_SpoofedRG())


def test_formatter_tamper_proofing_and_fail_closed():
    unknown_txt = dev_step._a212_UNKNOWN_DEVIATION_QC_STATUS
    assert dev_step.format_placement_deviation_qc_status(None) == unknown_txt
    assert dev_step.format_placement_deviation_qc_status({}, error_code="ERR") == unknown_txt

    # Forged PASS from unmeasured reg_rmse_mm
    planned, placed = _realistic_pair_sites(lateral_mm=0.30, shallow_mm=0.20, tilt_deg=1.5, roll_deg=4.0, symmetry_fold=6)
    b_unm = dev_step.evaluate_chairside_placement_deviation_qc(planned, placed, reg_rmse_mm=None)
    forged_unm = copy.deepcopy(b_unm)
    forged_unm["status"] = "PASS"
    forged_unm["passed"] = True
    forged_unm["failure_reasons"] = ()
    forged_unm["adapter_reasons"] = ()
    assert dev_step.format_placement_deviation_qc_status(forged_unm) == unknown_txt

    # Forged PASS from WITHIN_REGISTRATION_UNCERTAINTY
    p_gb, a_gb = _realistic_pair_sites(lateral_mm=1.15, shallow_mm=0.40, tilt_deg=0.0, roll_deg=2.0, symmetry_fold=6)
    b_gb = dev_step.evaluate_chairside_placement_deviation_qc(p_gb, a_gb, reg_rmse_mm=0.35)
    forged_gb = copy.deepcopy(b_gb)
    forged_gb["status"] = "PASS"
    forged_gb["passed"] = True
    forged_gb["within_registration_uncertainty"] = False
    forged_gb["failure_reasons"] = ()
    forged_gb["adapter_reasons"] = ()
    assert dev_step.format_placement_deviation_qc_status(forged_gb) == unknown_txt

    # Forged PASS from POSTOP_POSE_IDENTICAL_TO_PLAN
    p_id, a_id = _realistic_pair_sites(lateral_mm=0.0, shallow_mm=0.0, tilt_deg=0.0, roll_deg=0.0, symmetry_fold=6)
    b_id = dev_step.evaluate_chairside_placement_deviation_qc(p_id, a_id, reg_rmse_mm=0.15)
    forged_id = copy.deepcopy(b_id)
    forged_id["status"] = "PASS"
    forged_id["passed"] = True
    forged_id["identical_to_plan_detected"] = False
    forged_id["failure_reasons"] = ()
    forged_id["adapter_reasons"] = ()
    assert dev_step.format_placement_deviation_qc_status(forged_id) == unknown_txt

    # Tampered cohort_metrics away from sites
    b_ok = dev_step.evaluate_chairside_placement_deviation_qc(planned, placed, reg_rmse_mm=0.15)
    assert ": PASS ·" in dev_step.format_placement_deviation_qc_status(b_ok)
    tampered_cohort = copy.deepcopy(b_ok)
    tampered_cohort["diagnostics"]["cohort_metrics"]["max_coronal_3d_mm"] = 0.0
    assert dev_step.format_placement_deviation_qc_status(tampered_cohort) == unknown_txt

    # Tampered review_mode / requires_doctor_confirmation
    tampered_mode = copy.deepcopy(b_ok)
    tampered_mode["review_mode"] = "approved"
    assert dev_step.format_placement_deviation_qc_status(tampered_mode) == unknown_txt


# ---------------------------------------------------------------------------
# 4. Py3.9 AST, Zero re/implant_edit/Slicer, Standalone Load & Monkeypatch
# ---------------------------------------------------------------------------


def test_py39_ast_zero_re_standalone_load_and_monkeypatch_resilience(monkeypatch):
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "placement_deviation_step.py"
    src = step_path.read_text(encoding="utf-8")
    assert "import re" not in src
    assert "re.compile" not in src
    assert ("ce" + "ph" + "vn") not in src.lower()
    assert "calibrated" not in src.lower()
    assert "implant_edit" not in src
    assert "re" not in dev_step.__dict__

    tree = ast.parse(src, filename=str(step_path), feature_version=(3, 9))
    seen_top = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert node.name not in seen_top, f"Duplicate top-level symbol: {node.name}"
            seen_top.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id != "__all__":
                    assert tgt.id not in seen_top, f"Duplicate top-level symbol: {tgt.id}"
                    seen_top.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id != "__all__":
                assert node.target.id not in seen_top, f"Duplicate top-level symbol: {node.target.id}"
                seen_top.add(node.target.id)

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
            assert node.level == 0, "Relative imports forbidden in placement_deviation_step.py"
            if node.module:
                root = node.module.split(".")[0]
                imported.add(root)
                assert root != "re"
                assert "implant_edit" not in node.module
            for alias in node.names:
                assert not alias.name.startswith("re")
                if alias.asname:
                    assert not alias.asname.startswith("re")
    assert "re" not in imported
    assert "ivn" in imported
    assert imported.isdisjoint({"slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"})

    # Standalone importlib load WITHOUT sys.modules registration (must not crash under future annotations!)
    unreg_name = "_unregistered_standalone_dev_step_212"
    assert unreg_name not in sys.modules
    spec = importlib.util.spec_from_file_location(unreg_name, step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert unreg_name not in sys.modules
    loaded = mod.load_placement_deviation_qc_preset()
    loaded_again = mod.load_placement_deviation_qc_preset()
    assert type(loaded) is mod.PlacementDeviationQCPreset
    assert loaded == loaded_again
    assert hash(loaded) == hash(loaded_again)
    assert "PlacementDeviationQCPreset(" in repr(loaded)
    assert loaded.preset_source == "ivn_estimated_no_bsr_formula"
    assert loaded.default_symmetry_fold == 1
    with pytest.raises(AttributeError):
        loaded.default_symmetry_fold = 6
    with pytest.raises(AttributeError):
        del loaded.default_symmetry_fold
    planned_u, placed_u = _realistic_pair_sites(
        lateral_mm=0.30, shallow_mm=0.20, tilt_deg=1.5, roll_deg=4.0, symmetry_fold=6
    )
    b_unreg = mod.evaluate_chairside_placement_deviation_qc(planned_u, placed_u, reg_rmse_mm=0.15)
    assert b_unreg["status"] == "PASS"
    _assert_clean_status(mod.format_placement_deviation_qc_status(b_unreg))

    # Post-import monkeypatch resilience
    import ivn.phi_f06_guard as phi_mod
    import ivn.placement_deviation_qc as qc_mod

    monkeypatch.setattr(qc_mod, "evaluate_placement_deviation_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")

    planned, placed = _realistic_pair_sites(lateral_mm=0.30, shallow_mm=0.20, tilt_deg=1.5, roll_deg=4.0, symmetry_fold=6)
    b = dev_step.evaluate_chairside_placement_deviation_qc(planned, placed, reg_rmse_mm=0.15)
    assert type(b["qc"]) is PlacementDeviationQC
    assert b["status"] == "PASS"
    with pytest.raises(dev_step.PlacementDeviationStepError):
        dev_step.evaluate_chairside_placement_deviation_qc(planned, placed, reg_rmse_mm=0.15, case_tag="850 HU")


# ---------------------------------------------------------------------------
# 5. Real Clinical Demo Bundles (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key,site_fdi", [("real_lower", 36), ("real_upper", 26)])
def test_real_clinical_bundle_placement_deviation_adapter(case_key: str, site_fdi: int):
    from ImplantVNLib.logic import implant_edit, real_sample

    try:
        bundle = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")

    pose = implant_edit.estimated_view_pose(bundle)
    p_cor = np.asarray(pose.platform_lps, dtype=np.float64)
    u_plan = np.asarray(pose.axis_lps, dtype=np.float64)
    u_plan = u_plan / float(np.linalg.norm(u_plan))
    length_mm = float(pose.length_mm)

    # Deterministic orthogonal index direction in the real case's CBCT_LPS frame
    idx_min = int(np.argmin(np.abs(u_plan)))
    ref_v = np.zeros(3, dtype=np.float64)
    ref_v[idx_min] = 1.0
    idx_plan = ref_v - float(np.dot(ref_v, u_plan)) * u_plan
    idx_plan = idx_plan / float(np.linalg.norm(idx_plan))
    perp2 = np.cross(u_plan, idx_plan)

    # Realistic guided post-op deviation: 0.35 mm lateral, 0.20 mm shallow, 2.0 deg tilt, 64 deg hex roll (4 deg mod 60)
    r_tilt = _rot_axis_angle(perp2, 2.0)
    u_act = r_tilt @ u_plan
    a_cor = p_cor + 0.35 * idx_plan - 0.20 * u_plan
    idx_act = _rot_axis_angle(u_act, 64.0) @ (r_tilt @ idx_plan)

    planned_site = SimpleNamespace(
        fdi=site_fdi,
        platform_lps=tuple(p_cor.tolist()),
        axis_lps=tuple(u_plan.tolist()),
        length_mm=length_mm,
        index_dir_lps=tuple(idx_plan.tolist()),
        symmetry_fold=6,
    )
    placed_site = SimpleNamespace(
        fdi=site_fdi,
        platform_lps=tuple(a_cor.tolist()),
        axis_lps=tuple(u_act.tolist()),
        length_mm=length_mm,
        index_dir_lps=tuple(idx_act.tolist()),
        symmetry_fold=6,
    )

    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-dev-212", kind="implant_plan", version=1, state="draft_ai"))
    rg_snap = copy.deepcopy((rg.a, rg.log))

    # 1) Measured reg_rmse_mm=0.20 + verified hex fold=6 -> PASS
    b_pass = dev_step.evaluate_chairside_placement_deviation_qc(
        [planned_site], [placed_site], reg_rmse_mm=0.20, case_tag=f"dev-{case_key}", review_graph=rg
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert b_pass["diagnostics"]["cohort_metrics"]["max_coronal_lateral_mm"] == pytest.approx(0.35, abs=1e-11)
    assert b_pass["diagnostics"]["cohort_metrics"]["max_shallow_depth_mm"] == pytest.approx(0.20, abs=1e-11)
    assert b_pass["diagnostics"]["cohort_metrics"]["max_angular_deviation_deg"] == pytest.approx(2.0, abs=1e-11)
    assert b_pass["diagnostics"]["cohort_metrics"]["max_clocking_roll_deg"] == pytest.approx(4.0, abs=1e-11)
    assert b_pass["diagnostics"]["review_graph"]["attached"] is True
    assert b_pass["diagnostics"]["review_graph"]["mutated"] is False
    assert (rg.a, rg.log) == rg_snap
    txt_pass = dev_step.format_placement_deviation_qc_status(b_pass)
    _assert_clean_status(txt_pass)
    assert ": PASS ·" in txt_pass

    # 2) Unmeasured reg_rmse_mm=None -> UNKNOWN (POSTOP_REGISTRATION_RMSE_UNMEASURED)
    b_unm = dev_step.evaluate_chairside_placement_deviation_qc(
        [planned_site], [placed_site], reg_rmse_mm=None, case_tag=f"dev-{case_key}", review_graph=rg
    )
    assert b_unm["status"] == "UNKNOWN"
    assert b_unm["failure_reasons"] == ("POSTOP_REGISTRATION_RMSE_UNMEASURED",)
    assert (rg.a, rg.log) == rg_snap
    _assert_clean_status(dev_step.format_placement_deviation_qc_status(b_unm))

    # 3) Copy-plan forgery (planned == placed) -> UNKNOWN (POSTOP_POSE_IDENTICAL_TO_PLAN)
    b_copy = dev_step.evaluate_chairside_placement_deviation_qc(
        [planned_site], [planned_site], reg_rmse_mm=0.15, case_tag=f"dev-{case_key}"
    )
    assert b_copy["status"] == "UNKNOWN"
    assert b_copy["failure_reasons"] == ("POSTOP_POSE_IDENTICAL_TO_PLAN",)
    _assert_clean_status(dev_step.format_placement_deviation_qc_status(b_copy))

    # 4) Exceeded reg_rmse_mm=0.80 -> FAIL (POSTOP_REGISTRATION_RMSE_EXCEEDED)
    b_fail = dev_step.evaluate_chairside_placement_deviation_qc(
        [planned_site], [placed_site], reg_rmse_mm=0.80, case_tag=f"dev-{case_key}"
    )
    assert b_fail["status"] == "FAIL"
    assert b_fail["failure_reasons"] == ("POSTOP_REGISTRATION_RMSE_EXCEEDED",)
    txt_fail = dev_step.format_placement_deviation_qc_status(b_fail)
    _assert_clean_status(txt_fail)
    assert ": FAIL ·" in txt_fail
