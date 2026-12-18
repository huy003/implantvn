"""Wave 25 Slice 6 (#203 ADAPTER-BAR-FRAMEWORK-QC): Pure-Python chairside adapter,
hardened zero-echo preset loader & clinical-honesty status formatter for V2-159
All-on-X milled bar framework QC.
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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import frames  # noqa: E402
from ivn.bar_framework_qc import (  # noqa: E402
    BarFrameworkQC,
    BarFrameworkThresholds,
    BarMaterialSpec,
)
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import bar_framework_step as bar_step  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic import real_sample, reg_step  # noqa: E402


def _valid_preset_dict() -> dict:
    return json.loads(bar_step.DEFAULT_BAR_FRAMEWORK_QC_PRESET.read_text(encoding="utf-8"))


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


def _allon4_mandible_sites(*, diameter_mm: float = 4.0, shuffled: bool = False):
    """Realistic mandibular All-on-4 arch (AP spread = 8.0 mm, inter-implant spans <= 12.81 mm)."""
    sites = [
        (45, _make_pose((-16.0, 0.0, 0.0), (0.0, 0.0, -1.0), diameter_mm=diameter_mm)),
        (42, _make_pose((-6.0, -8.0, 0.0), (0.0, 0.0, -1.0), diameter_mm=diameter_mm)),
        (32, _make_pose((6.0, -8.0, 0.0), (0.0, 0.0, -1.0), diameter_mm=diameter_mm)),
        (35, _make_pose((16.0, 0.0, 0.0), (0.0, 0.0, -1.0), diameter_mm=diameter_mm)),
    ]
    if shuffled:
        return [sites[2], sites[0], sites[3], sites[1]]
    return sites


def _allon4_maxilla_sites(*, diameter_mm: float = 4.0, shuffled: bool = False):
    """Realistic maxillary All-on-4 arch (axis platform->apex points +Z)."""
    sites = [
        (15, _make_pose((-16.0, 0.0, 20.0), (0.0, 0.0, 1.0), diameter_mm=diameter_mm)),
        (12, _make_pose((-6.0, -8.0, 20.0), (0.0, 0.0, 1.0), diameter_mm=diameter_mm)),
        (22, _make_pose((6.0, -8.0, 20.0), (0.0, 0.0, 1.0), diameter_mm=diameter_mm)),
        (25, _make_pose((16.0, 0.0, 20.0), (0.0, 0.0, 1.0), diameter_mm=diameter_mm)),
    ]
    if shuffled:
        return [sites[1], sites[3], sites[0], sites[2]]
    return sites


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


def _se3_transforms_4() -> list:
    out = []
    shifts = (
        (1000.0, -750.0, 620.0),
        (-1120.0, 840.0, -530.0),
        (510.0, 1080.0, -920.0),
        (-680.0, -950.0, 1150.0),
    )
    for seed, shift in zip((2031, 2032, 2033, 2034), shifts):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        out.append(tf)
    return out


# ---------------------------------------------------------------------------
# 1. Preset Schema, Governance & Adversarial Zero-Echo Loader Tests (X-1, X-2)
# ---------------------------------------------------------------------------


def test_default_bar_preset_schema_honesty_and_phi_clean():
    expected_path = _REPO_ROOT / "config" / "presets" / "bar_framework_qc_ivn.json"
    assert bar_step.DEFAULT_BAR_FRAMEWORK_QC_PRESET == expected_path
    assert expected_path.is_file()

    raw = _valid_preset_dict()
    assert raw["schema_version"] == 1
    assert raw["preset_id"] == "bar_framework_qc_ivn_v1"
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert raw["frame"] == "CBCT_LPS"
    assert raw["units"] == "mm"
    assert raw["evidence_tier"] == "ESTIMATED"
    assert raw["review_mode"] == "draft_ai"
    assert raw["requires_doctor_confirmation"] is True
    assert set(raw["assumptions"].keys()) == bar_step._PRESET_ASSUMPTIONS_KEYS
    assert raw["assumptions"]["assumed_sheffield_passive_gap_um"] == 0.0
    assert raw["assumptions"]["coping_outer_to_platform_radius_ratio"] == 1.0
    assert raw["assumptions"]["screw_channel_radius_mm"] == 1.1
    assert set(raw["parameters"].keys()) == bar_step._THR_FIELDS
    assert "/" not in raw["disclaimer_vi"]
    assert "\u00b5" not in raw["disclaimer_vi"]
    assert "0.0 um" in raw["disclaimer_vi"]
    assert "MUA" in raw["disclaimer_vi"]

    cleaned = validate_clean_identifier(
        raw["disclaimer_vi"],
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )
    assert cleaned == raw["disclaimer_vi"]

    preset = bar_step.load_bar_framework_qc_preset()
    assert type(preset) is bar_step.BarFrameworkQCPreset
    assert type(preset.material) is BarMaterialSpec
    assert type(preset.thresholds) is BarFrameworkThresholds
    assert preset.material_code == "TI6AL4V_MILL_EST"
    assert preset.elastic_modulus_gpa == pytest.approx(110.0)
    assert preset.yield_strength_mpa == pytest.approx(880.0)
    assert preset.cross_section_shape == "rectangular"
    assert preset.bar_width_mm == pytest.approx(4.0)
    assert preset.bar_height_mm == pytest.approx(5.0)
    assert preset.design_load_n == pytest.approx(200.0)
    assert preset.coping_outer_to_platform_radius_ratio == pytest.approx(1.0)
    assert preset.screw_channel_radius_mm == pytest.approx(1.1)
    assert preset.assumed_sheffield_passive_gap_um == 0.0
    assert preset.thresholds.min_cross_section_area_mm2 == pytest.approx(12.0)
    assert preset.thresholds.min_section_modulus_mm3 == pytest.approx(8.0)
    assert preset.thresholds.max_inter_implant_span_mm == pytest.approx(18.0)
    assert preset.thresholds.max_cantilever_span_mm == pytest.approx(12.0)
    assert preset.thresholds.max_cantilever_to_ap_ratio == pytest.approx(1.5)
    assert preset.thresholds.max_cantilever_bending_stress_ratio == pytest.approx(0.5)
    assert preset.thresholds.max_sheffield_passive_gap_um == pytest.approx(50.0)
    assert preset.thresholds.min_coping_collar_wall_mm == pytest.approx(0.75)
    assert preset.thresholds.max_tip_deflection_um == pytest.approx(150.0)


class _BadPathLikeEmpty:
    def __fspath__(self) -> str:
        return "   "


class _BadPathLikeBytes:
    def __fspath__(self) -> bytes:
        return b"/tmp/CANARY_BYTES_PATH_999.json"


class _BadPathLikeInt:
    def __fspath__(self):
        return 42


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
def test_preset_loader_rejects_bad_paths_and_bytes_pathlike_zero_echo(bad_path, expected_code):
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_info:
        bar_step.load_bar_framework_qc_preset(bad_path)
    msg = str(exc_info.value)
    assert expected_code in msg
    assert "CANARY" not in msg
    assert exc_info.value.__cause__ is None


def test_preset_loader_missing_file_and_dir_zero_echo(tmp_path):
    canary = "SECRET_PATIENT_CASE_CANARY_2031"
    missing = tmp_path / canary / "missing_bar_preset.json"
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_info:
        bar_step.load_bar_framework_qc_preset(missing)
    msg = str(exc_info.value)
    assert canary not in msg
    assert "missing_bar_preset.json" not in msg
    assert str(tmp_path) not in msg
    assert exc_info.value.__cause__ is None

    dir_target = tmp_path / "CANARY_DIR"
    dir_target.mkdir()
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_dir:
        bar_step.load_bar_framework_qc_preset(dir_target)
    assert "CANARY_DIR" not in str(exc_dir.value)
    assert "NOT_REGULAR_FILE" in str(exc_dir.value)


def test_preset_loader_rejects_schema_tampering_and_unpinned_sheffield_zero_echo(tmp_path):
    cases = [
        ("bsr_observed", lambda d: d.__setitem__("preset_source", "bsr_observed")),
        ("ivn_estimated_short", lambda d: d.__setitem__("preset_source", "ivn_estimated")),
        ("unknown_source", lambda d: d.__setitem__("preset_source", "CANARY_SRC_99")),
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
        ("extra_assumption_key", lambda d: d["assumptions"].__setitem__("SECRET_ASSUMP", 1.0)),
        ("unpinned_sheffield", lambda d: d["assumptions"].__setitem__("assumed_sheffield_passive_gap_um", 5.0)),
        ("neg_sheffield", lambda d: d["assumptions"].__setitem__("assumed_sheffield_passive_gap_um", -1.0)),
        ("bool_sheffield", lambda d: d["assumptions"].__setitem__("assumed_sheffield_passive_gap_um", False)),
        ("bad_shape", lambda d: d["assumptions"].__setitem__("cross_section_shape", "CANARY_HEX")),
        ("zero_bar_width", lambda d: d["assumptions"].__setitem__("bar_width_mm", 0.0)),
        ("zero_bar_height", lambda d: d["assumptions"].__setitem__("bar_height_mm", 0.0)),
        ("zero_load", lambda d: d["assumptions"].__setitem__("design_load_n", 0.0)),
        ("zero_ratio", lambda d: d["assumptions"].__setitem__("coping_outer_to_platform_radius_ratio", 0.0)),
        ("f06_material", lambda d: d["assumptions"].__setitem__("material_code", "TI6AL4V_850HU")),
        ("extra_param_key", lambda d: d["parameters"].__setitem__("SECRET_PARAM", 1.0)),
        ("missing_param_key", lambda d: d["parameters"].pop("max_tip_deflection_um")),
        ("bool_param", lambda d: d["parameters"].__setitem__("min_cross_section_area_mm2", True)),
        ("zero_area_param", lambda d: d["parameters"].__setitem__("min_cross_section_area_mm2", 0.0)),
        ("bad_preset_id", lambda d: d.__setitem__("preset_id", "_CANARY_LEAD")),
        ("f06_preset_id", lambda d: d.__setitem__("preset_id", "bar_850_HU")),
        ("slash_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Khung thanh A/P CANARY_SLASH")),
        ("micro_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Khe hở 0.0 \u00b5m CANARY_MICRO")),
        ("f06_hu_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Giá trị 850 HU CANARY_F06")),
        ("f06_d2_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Xương loại D2 bone CANARY_D2")),
        ("phi_email_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Liên hệ doctor@clinic.vn CANARY")),
        ("bidi_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "An toàn \u202e CANARY_BIDI")),
        ("ws_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "  CANARY_PAD  ")),
    ]
    for name, mutator in cases:
        data = _valid_preset_dict()
        mutator(data)
        p = tmp_path / f"bad_{name}_CANARYFILE.json"
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(bar_step.BarFrameworkStepError) as exc_info:
            bar_step.load_bar_framework_qc_preset(p)
        msg = str(exc_info.value)
        assert "CANARY" not in msg, f"canary leaked in {name}: {msg}"
        assert "doctor@clinic.vn" not in msg
        assert "850" not in msg
        assert str(tmp_path) not in msg
        assert exc_info.value.__cause__ is None


@pytest.mark.parametrize("bad_literal", ["NaN", "Infinity", "-Infinity"])
def test_preset_loader_rejects_non_finite_neg_zero_dup_keys_size_and_utf8(tmp_path, bad_literal):
    raw_text = bar_step.DEFAULT_BAR_FRAMEWORK_QC_PRESET.read_text(encoding="utf-8")
    p = tmp_path / f"CANARY_{bad_literal}.json"
    p.write_text(raw_text.replace("110.0", bad_literal), encoding="utf-8")
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_info:
        bar_step.load_bar_framework_qc_preset(p)
    assert "CANARY" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    p_nz = tmp_path / "CANARY_negzero.json"
    p_nz.write_text(
        raw_text.replace('"assumed_sheffield_passive_gap_um": 0.0', '"assumed_sheffield_passive_gap_um": -0.0'),
        encoding="utf-8",
    )
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_nz:
        bar_step.load_bar_framework_qc_preset(p_nz)
    assert "NEGATIVE_ZERO_REJECTED" in str(exc_nz.value)
    assert "CANARY" not in str(exc_nz.value)

    p_dup = tmp_path / "CANARY_dup.json"
    p_dup.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_dup:
        bar_step.load_bar_framework_qc_preset(p_dup)
    assert "DUPLICATE_JSON_KEY" in str(exc_dup.value)

    p_big = tmp_path / "CANARY_BIG.json"
    p_big.write_bytes(b" " * (65536 + 10))
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_big:
        bar_step.load_bar_framework_qc_preset(p_big)
    assert "PRESET_FILE_TOO_LARGE" in str(exc_big.value)
    assert "CANARY_BIG" not in str(exc_big.value)

    p_bad_utf8 = tmp_path / "CANARY_UTF8.json"
    p_bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_utf8:
        bar_step.load_bar_framework_qc_preset(p_bad_utf8)
    assert "INVALID_UTF8" in str(exc_utf8.value)


def test_preset_loader_rejects_symlinks_and_inode_toctou(tmp_path, monkeypatch):
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "preset.json"
    real_file.write_text(
        bar_step.DEFAULT_BAR_FRAMEWORK_QC_PRESET.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    ok_preset = bar_step.load_bar_framework_qc_preset(real_file)
    assert ok_preset.preset_id == "bar_framework_qc_ivn_v1"

    # 1) Leaf symlink
    leaf_link = tmp_path / "CANARY_LEAF_LINK.json"
    leaf_link.symlink_to(real_file)
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_leaf:
        bar_step.load_bar_framework_qc_preset(leaf_link)
    assert "SYMLINK_PATH_REJECTED" in str(exc_leaf.value)
    assert "CANARY_LEAF_LINK" not in str(exc_leaf.value)

    # 2) Parent symlink
    parent_link = tmp_path / "CANARY_PARENT_LINK"
    parent_link.symlink_to(real_dir)
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_parent:
        bar_step.load_bar_framework_qc_preset(parent_link / "preset.json")
    assert "SYMLINK_PATH_REJECTED" in str(exc_parent.value)
    assert "CANARY_PARENT_LINK" not in str(exc_parent.value)

    # 3) Nested parent symlink
    deep_real = tmp_path / "deep_target" / "c"
    deep_real.mkdir(parents=True)
    (deep_real / "preset.json").write_text(real_file.read_text(encoding="utf-8"), encoding="utf-8")
    outer_a = tmp_path / "a"
    outer_a.mkdir()
    nested_link = outer_a / "CANARY_NESTED_LINK"
    nested_link.symlink_to(tmp_path / "deep_target")
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_nested:
        bar_step.load_bar_framework_qc_preset(nested_link / "c" / "preset.json")
    assert "SYMLINK_PATH_REJECTED" in str(exc_nested.value)
    assert "CANARY_NESTED_LINK" not in str(exc_nested.value)

    # 4) Relative '..' traversal through symlink
    monkeypatch.chdir(tmp_path)
    rel_tricky = Path("CANARY_PARENT_LINK") / ".." / "real_dir" / "preset.json"
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_rel:
        bar_step.load_bar_framework_qc_preset(rel_tricky)
    assert "SYMLINK_PATH_REJECTED" in str(exc_rel.value)
    assert "CANARY_PARENT_LINK" not in str(exc_rel.value)

    # 5) Inode TOCTOU mismatch between lstat(path) and fstat(fd) (Wave 24 Audit F-1)
    real_fstat = os.fstat

    def _spoofed_fstat(fd: int):
        st = real_fstat(fd)
        return SimpleNamespace(st_mode=st.st_mode, st_size=st.st_size, st_dev=st.st_dev, st_ino=st.st_ino + 1)

    monkeypatch.setattr(bar_step._os_mod, "fstat", _spoofed_fstat)
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_toctou:
        bar_step.load_bar_framework_qc_preset(real_file)
    assert "INVALID_FILE_DESCRIPTOR" in str(exc_toctou.value)


# ---------------------------------------------------------------------------
# 2. Opus 203-1: No Forged Sheffield PASS (Rule 5 Downgrade & PASS/FAIL Modes)
# ---------------------------------------------------------------------------


def test_rule5_unmeasured_sheffield_downgrades_engine_pass_to_unknown():
    sites = _allon4_mandible_sites(diameter_mm=4.0)
    bundle = bar_step.evaluate_multi_implant_bar_framework_qc(
        sites,
        cantilever_extensions_mm=(8.0, 8.0),
        measured_sheffield_gaps_um=None,
    )
    assert type(bundle["qc"]) is BarFrameworkQC
    # Upstream engine saw 0.0 um gap and returned PASS...
    assert bundle["qc"].status == "PASS"
    assert bundle["diagnostics"]["status"] == "PASS"
    # ...but Rule 5 / Opus 203-1 MUST downgrade effective status to UNKNOWN!
    assert bundle["sheffield_gap_measured"] is False
    assert bundle["status"] == "UNKNOWN"
    assert bundle["passed"] is False
    assert bundle["adapter_reasons"] == ("SHEFFIELD_GAP_UNMEASURED",)
    assert bundle["failure_reasons"] == ("SHEFFIELD_GAP_UNMEASURED",)

    txt = bar_step.format_bar_framework_qc_status(bundle)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert "UNKNOWN (SHEFFIELD_GAP_UNMEASURED)" in lines[0]
    assert "SHEFFIELD_GAP_UNMEASURED" in lines[1]
    assert "CHƯA ĐO thực tế" in lines[2]
    assert "MUA" in lines[2]
    assert "không trên MUA" in lines[2]

    # Tampering bundle["status"] = "PASS" when sheffield_gap_measured is False -> fail closed!
    forged = dict(bundle)
    forged["status"] = "PASS"
    forged["passed"] = True
    forged["failure_reasons"] = ()
    forged["adapter_reasons"] = ()
    assert bar_step.format_bar_framework_qc_status(forged) == bar_step._UNKNOWN_BAR_QC_STATUS


def test_measured_sheffield_allows_pass_and_matches_analytical_euler_bernoulli():
    sites = _allon4_mandible_sites(diameter_mm=4.0)
    gaps_map = {45: 20.0, 42: 18.0, 32: 22.0, 35: 25.0}
    bundle = bar_step.evaluate_multi_implant_bar_framework_qc(
        sites,
        cantilever_extensions_mm=(8.0, 8.0),
        measured_sheffield_gaps_um=gaps_map,
    )
    assert bundle["sheffield_gap_measured"] is True
    assert bundle["status"] == "PASS"
    assert bundle["passed"] is True
    assert bundle["failure_reasons"] == ()
    assert bundle["adapter_reasons"] == ()

    qc = bundle["qc"]
    assert qc.status == "PASS"
    assert qc.n_copings == 4
    assert qc.n_segments == 5
    assert qc.n_inter_implant_segments == 3
    assert qc.n_cantilever_segments == 2

    # Analytical verification (b=4.0, h=5.0, E=110 GPa, yield=880 MPa, P=200 N, L_cant=8.0 mm)
    exp_area = 20.0
    exp_i = (4.0 * 125.0) / 12.0
    exp_z = (4.0 * 25.0) / 6.0
    exp_stress = (200.0 * 8.0) / exp_z
    exp_defl_um = ((200.0 * (8.0 ** 3)) / (3.0 * 110_000.0 * exp_i)) * 1000.0
    exp_max_inter = math.hypot(10.0, 8.0)  # (-16,0)->(-6,-8)
    assert qc.min_area_mm2 == pytest.approx(exp_area, abs=1e-12)
    assert qc.min_section_modulus_mm3 == pytest.approx(exp_z, abs=1e-12)
    assert qc.ap_spread_mm == pytest.approx(8.0, abs=1e-12)
    assert qc.max_inter_implant_span_mm == pytest.approx(exp_max_inter, abs=1e-12)
    assert qc.max_cantilever_span_mm == pytest.approx(8.0, abs=1e-12)
    assert qc.cantilever_to_ap_ratio == pytest.approx(1.0, abs=1e-12)
    assert qc.max_bending_stress_mpa == pytest.approx(exp_stress, abs=1e-12)
    assert qc.max_bending_stress_ratio == pytest.approx(exp_stress / 880.0, abs=1e-12)
    assert qc.max_tip_deflection_um == pytest.approx(exp_defl_um, abs=1e-12)
    assert qc.max_sheffield_gap_um == pytest.approx(25.0, abs=1e-12)
    assert qc.min_coping_wall_mm == pytest.approx(0.90, abs=1e-12)

    txt = bar_step.format_bar_framework_qc_status(bundle)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert ": PASS ·" in lines[0]
    assert "khe hở Sheffield đo được lớn nhất 25.0 um" in lines[2]
    assert "không trên MUA" in lines[2]

    # Also accepts string keys ("FDI-45"...) and positional sequence aligned to input sites!
    b_str = bar_step.evaluate_multi_implant_bar_framework_qc(
        sites,
        cantilever_extensions_mm=(8.0, 8.0),
        measured_sheffield_gaps_um={"FDI-45": 20.0, "FDI-42": 18.0, "FDI-32": 22.0, "FDI-35": 25.0},
    )
    b_seq = bar_step.evaluate_multi_implant_bar_framework_qc(
        sites,
        cantilever_extensions_mm=(8.0, 8.0),
        measured_sheffield_gaps_um=[20.0, 18.0, 22.0, 25.0],
    )
    assert b_str["status"] == "PASS"
    assert b_seq["status"] == "PASS"
    assert b_str["qc"].max_sheffield_gap_um == pytest.approx(25.0)
    assert b_seq["qc"].max_sheffield_gap_um == pytest.approx(25.0)


def test_engine_fail_stays_fail_even_when_sheffield_unmeasured_and_measured_gap_fail():
    # 1) Narrow implants (diameter=3.5 -> r_out=1.75, wall=0.65 < 0.75) with unmeasured Sheffield -> stays FAIL!
    narrow_sites = _allon4_mandible_sites(diameter_mm=3.5)
    b_narrow = bar_step.evaluate_multi_implant_bar_framework_qc(
        narrow_sites,
        cantilever_extensions_mm=(0.0, 0.0),
        measured_sheffield_gaps_um=None,
    )
    assert b_narrow["qc"].status == "FAIL"
    assert b_narrow["status"] == "FAIL"
    assert b_narrow["passed"] is False
    assert "COPING_COLLAR_WALL_TOO_THIN" in b_narrow["failure_reasons"]
    assert b_narrow["adapter_reasons"] == ("SHEFFIELD_GAP_UNMEASURED",)
    txt_narrow = bar_step.format_bar_framework_qc_status(b_narrow)
    lines = _assert_clean_status(txt_narrow, expected_lines=3)
    assert ": FAIL ·" in lines[0]
    assert "không nhịp vươn" in lines[1]
    assert "COPING_COLLAR_WALL_TOO_THIN" in lines[1]
    assert "không trên MUA" in lines[2]
    assert "CHƯA ĐO thực tế" in lines[2]

    # 2) Excessive cantilever (15.0 mm > 12.0 mm, ratio 15/8 = 1.875 > 1.5) with unmeasured Sheffield -> stays FAIL!
    b_cant = bar_step.evaluate_multi_implant_bar_framework_qc(
        _allon4_mandible_sites(diameter_mm=4.0),
        cantilever_extensions_mm=(15.0, 8.0),
        measured_sheffield_gaps_um=None,
    )
    assert b_cant["status"] == "FAIL"
    assert "CANTILEVER_SPAN_EXCEEDED" in b_cant["failure_reasons"]
    assert "CANTILEVER_RATIO_EXCEEDED" in b_cant["failure_reasons"]

    # 3) Measured Sheffield gap 65.0 um > 50.0 um -> FAIL!
    b_gap = bar_step.evaluate_multi_implant_bar_framework_qc(
        _allon4_mandible_sites(diameter_mm=4.0),
        cantilever_extensions_mm=(6.0, 6.0),
        measured_sheffield_gaps_um={45: 20.0, 42: 65.0, 32: 15.0, 35: 18.0},
    )
    assert b_gap["status"] == "FAIL"
    assert b_gap["sheffield_gap_measured"] is True
    assert b_gap["failure_reasons"] == ("SHEFFIELD_PASSIVE_GAP_EXCEEDED",)
    assert b_gap["adapter_reasons"] == ()
    _assert_clean_status(bar_step.format_bar_framework_qc_status(b_gap), expected_lines=3)


# ---------------------------------------------------------------------------
# 3. Opus 203-2, 203-3, 203-4: Coping Radius, Tuple Identity, Arch, Collinear
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_diameter", [2.2, 2.0, 1.5])
def test_opus_203_2_r_out_le_r_sc_raises_static_error(bad_diameter):
    sites = _allon4_mandible_sites(diameter_mm=bad_diameter)
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_info:
        bar_step.evaluate_multi_implant_bar_framework_qc(sites)
    assert "COPING_RADIUS_NOT_GREATER_THAN_SCREW_CHANNEL" in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    unk = bar_step.format_bar_framework_qc_status(None, error_code="QC_UNAVAILABLE")
    _assert_clean_status(unk, expected_lines=1)
    assert "UNKNOWN (QC_UNAVAILABLE)" in unk


def test_opus_203_3_fdi_arch_ordering_permutation_invariance_and_tuple_identity():
    gaps = {45: 20.0, 42: 15.0, 32: 18.0, 35: 22.0}
    b_canon = bar_step.evaluate_multi_implant_bar_framework_qc(
        _allon4_mandible_sites(shuffled=False),
        cantilever_extensions_mm=(7.0, 9.0),
        measured_sheffield_gaps_um=gaps,
    )
    b_shuf = bar_step.evaluate_multi_implant_bar_framework_qc(
        _allon4_mandible_sites(shuffled=True),
        cantilever_extensions_mm=(7.0, 9.0),
        measured_sheffield_gaps_um=gaps,
    )
    assert b_canon["arch"] == "mandible"
    assert b_canon["ordering_mode"] == "canonical_fdi_arch"
    assert b_canon["ordered_site_ids"] == ("FDI-45", "FDI-42", "FDI-32", "FDI-35")
    assert b_shuf["ordered_site_ids"] == b_canon["ordered_site_ids"]
    assert b_shuf["diagnostics"]["metrics"] == b_canon["diagnostics"]["metrics"]

    # Exact tuple identity between coping platforms and fixed SEG-* endpoints
    qc = b_canon["qc"]
    platform_set = {c.spec.platform_lps for c in qc.coping_results}
    for seg in qc.segment_results:
        assert seg.spec.start_lps in platform_set
        if seg.is_cantilever:
            assert seg.spec.end_lps not in platform_set
        else:
            assert seg.spec.end_lps in platform_set

    # Maxilla canonical ordering (18..28)
    b_max = bar_step.evaluate_multi_implant_bar_framework_qc(
        _allon4_maxilla_sites(shuffled=True),
        cantilever_extensions_mm=(6.0, 6.0),
        measured_sheffield_gaps_um={15: 10.0, 12: 12.0, 22: 14.0, 25: 16.0},
    )
    assert b_max["arch"] == "maxilla"
    assert b_max["ordered_site_ids"] == ("FDI-15", "FDI-12", "FDI-22", "FDI-25")
    assert b_max["status"] == "PASS"


def test_opus_203_3_rejects_mixed_arch_duplicates_bounds_and_cantilever_collision():
    # Mixed upper + lower FDI
    mixed = [
        (15, _make_pose((-16.0, 0.0, 0.0))),
        (12, _make_pose((-6.0, -8.0, 0.0))),
        (32, _make_pose((6.0, -8.0, 0.0))),
        (35, _make_pose((16.0, 0.0, 0.0))),
    ]
    with pytest.raises(bar_step.BarFrameworkStepError, match="MIXED_ARCH_FDI_REJECTED"):
        bar_step.evaluate_multi_implant_bar_framework_qc(mixed)

    # Duplicate FDI
    dup = [
        (45, _make_pose((-16.0, 0.0, 0.0))),
        (42, _make_pose((-6.0, -8.0, 0.0))),
        (42, _make_pose((6.0, -8.0, 0.0))),
        (35, _make_pose((16.0, 0.0, 0.0))),
    ]
    with pytest.raises(bar_step.BarFrameworkStepError, match="DUPLICATE_SITE_ID"):
        bar_step.evaluate_multi_implant_bar_framework_qc(dup)

    # Mixed int FDI and custom str ID
    mixed_id = [
        (45, _make_pose((-16.0, 0.0, 0.0))),
        ("IMP-2", _make_pose((-6.0, -8.0, 0.0))),
        (35, _make_pose((16.0, 0.0, 0.0))),
    ]
    with pytest.raises(bar_step.BarFrameworkStepError, match="MIXED_FDI_AND_CUSTOM_IDS"):
        bar_step.evaluate_multi_implant_bar_framework_qc(mixed_id)

    # Fewer than 3 implants
    with pytest.raises(bar_step.BarFrameworkStepError, match="AT_LEAST_3_IMPLANTS_REQUIRED"):
        bar_step.evaluate_multi_implant_bar_framework_qc(_allon4_mandible_sites()[:2])

    # More than 16 implants
    too_many = [
        (f"SITE-{i:02d}", _make_pose((float(i * 3), float((i % 2) * 5), 0.0)))
        for i in range(17)
    ]
    with pytest.raises(bar_step.BarFrameworkStepError, match="TOO_MANY_IMPLANTS"):
        bar_step.evaluate_multi_implant_bar_framework_qc(too_many)

    # Cantilever end_lps landing exactly on another platform (custom folded arch):
    # p0=(0,0,0), p1=(10,0,0), p2=(0,10,0), p3=(-10,0,0) -> outward chord at p0 is p0 - p1 = (-10,0,0);
    # extending by 10.0 mm lands on (-10,0,0) == p3!
    folded = [
        ("IMP-A", _make_pose((0.0, 0.0, 0.0))),
        ("IMP-B", _make_pose((10.0, 0.0, 0.0))),
        ("IMP-C", _make_pose((0.0, 10.0, 0.0))),
        ("IMP-D", _make_pose((-10.0, 0.0, 0.0))),
    ]
    with pytest.raises(bar_step.BarFrameworkStepError, match="CANTILEVER_ENDPOINT_COINCIDES_WITH_PLATFORM"):
        bar_step.evaluate_multi_implant_bar_framework_qc(folded, cantilever_extensions_mm=(10.0, 0.0))


def test_opus_203_3_custom_string_ids_preserve_caller_order_and_disclose():
    custom_sites = [
        ("IMP-Z", _make_pose((-14.0, 0.0, 0.0))),
        ("IMP-A", _make_pose((0.0, -7.0, 0.0))),
        ("IMP-M", _make_pose((14.0, 0.0, 0.0))),
    ]
    bundle = bar_step.evaluate_multi_implant_bar_framework_qc(
        custom_sites,
        cantilever_extensions_mm=(5.0, 5.0),
        measured_sheffield_gaps_um={"IMP-Z": 15.0, "IMP-A": 12.0, "IMP-M": 18.0},
    )
    assert bundle["arch"] == "custom"
    assert bundle["ordering_mode"] == "caller_sequence"
    # Caller order preserved (not alphabetically re-sorted!)
    assert bundle["ordered_site_ids"] == ("IMP-Z", "IMP-A", "IMP-M")
    assert bundle["status"] == "PASS"

    txt = bar_step.format_bar_framework_qc_status(bundle)
    lines = _assert_clean_status(txt, expected_lines=3)
    assert "thứ tự kết nối thanh theo trình tự đầu vào tùy chỉnh" in lines[2]


def test_opus_203_4_collinear_sites_32_31_41_map_to_static_error_and_unknown_status():
    """Nearly collinear anterior sites (FDI 32, 31, 41) -> static zero-echo error -> UNKNOWN (QC_UNAVAILABLE)."""
    collinear_sites = [
        (41, _make_pose((-5.0, 0.0, 0.0), (0.0, 0.0, -1.0), diameter_mm=4.0)),
        (31, _make_pose((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), diameter_mm=4.0)),
        (32, _make_pose((5.0, 0.0, 0.0), (0.0, 0.0, -1.0), diameter_mm=4.0)),
    ]
    with pytest.raises(bar_step.BarFrameworkStepError) as exc_info:
        bar_step.evaluate_multi_implant_bar_framework_qc(collinear_sites)
    assert "DEGENERATE_SUPPORT_GEOMETRY" in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    unk = bar_step.format_bar_framework_qc_status(None, error_code="QC_UNAVAILABLE")
    lines = _assert_clean_status(unk, expected_lines=1)
    assert "UNKNOWN (QC_UNAVAILABLE)" in lines[0]


def test_invalid_measured_sheffield_gaps_rejected_fail_closed():
    sites = _allon4_mandible_sites()
    bad_inputs = [
        {45: 10.0, 42: 10.0, 32: 10.0},  # missing site 35
        {45: 10.0, 42: 10.0, 32: 10.0, 35: 10.0, 36: 10.0},  # extra unknown site
        {45: 10.0, 42: 10.0, 32: 10.0, 99: 10.0},  # unknown key
        {45: 10.0, "FDI-45": 10.0, 32: 10.0, 35: 10.0},  # duplicate site key
        {45: -1.0, 42: 10.0, 32: 10.0, 35: 10.0},  # negative gap
        {45: True, 42: 10.0, 32: 10.0, 35: 10.0},  # bool gap
        [10.0, 10.0, 10.0],  # wrong sequence length
        25.0,  # scalar instead of per-site map/sequence
        "25.0",  # string
    ]
    for bad in bad_inputs:
        with pytest.raises(bar_step.BarFrameworkStepError) as exc_info:
            bar_step.evaluate_multi_implant_bar_framework_qc(sites, measured_sheffield_gaps_um=bad)
        assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# 4. SE(3) Invariance, Duck-Typed Poses, ReviewGraph & Hygiene Checks
# ---------------------------------------------------------------------------


def test_se3_1000mm_invariance_4_transforms():
    base_sites = _allon4_mandible_sites(diameter_mm=4.0)
    gaps = {45: 20.0, 42: 15.0, 32: 18.0, 35: 22.0}
    ref = bar_step.evaluate_multi_implant_bar_framework_qc(
        base_sites,
        cantilever_extensions_mm=(8.0, 9.0),
        measured_sheffield_gaps_um=gaps,
    )
    ref_metrics = ref["diagnostics"]["metrics"]

    for tf in _se3_transforms_4():
        rot = tf[:3, :3]
        t_sites = []
        for fdi, pose in base_sites:
            plat_t = frames.apply(tf, np.asarray([pose.platform_lps], dtype=np.float64))[0]
            axis_t = rot @ np.asarray(pose.axis_lps, dtype=np.float64)
            t_sites.append(
                (
                    fdi,
                    _make_pose(
                        platform_lps=tuple(float(c) for c in plat_t),
                        axis_lps=tuple(float(c) for c in axis_t),
                        diameter_mm=pose.diameter_mm,
                    ),
                )
            )
        got = bar_step.evaluate_multi_implant_bar_framework_qc(
            t_sites,
            cantilever_extensions_mm=(8.0, 9.0),
            measured_sheffield_gaps_um=gaps,
        )
        assert got["status"] == ref["status"] == "PASS"
        for k, v_ref in ref_metrics.items():
            assert abs(got["diagnostics"]["metrics"][k] - v_ref) < 1e-10, f"SE(3) drift on {k}"


def test_duck_typed_editpose_implantplan_and_review_graph_readonly():
    # EditPose + ImplantPlan + NumPy duck-typed object + wrapper object with .fdi/.pose
    e45 = EditPose((-16.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    p42 = ImplantPlan("standard", 4.0, 10.0, (-6.0, -8.0, 0.0), (0.0, 0.0, -1.0), "none")
    np32 = SimpleNamespace(
        fdi=32,
        platform_lps=np.array([6.0, -8.0, 0.0], dtype=np.float64),
        axis_lps=np.array([0.0, 0.0, -5.0], dtype=np.float64),
        diameter_mm=np.float64(4.0),
    )
    wrap35 = SimpleNamespace(
        fdi=35,
        pose=_make_pose((16.0, 0.0, 0.0), (0.0, 0.0, -1.0), diameter_mm=4.0),
    )
    sites = [(45, e45), (42, p42), np32, wrap35]

    rg = ReviewGraph()
    rg.add(Artifact(id="bar-203-test", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    bundle = bar_step.evaluate_multi_implant_bar_framework_qc(
        sites,
        cantilever_extensions_mm=(7.0, 7.0),
        measured_sheffield_gaps_um={45: 15.0, 42: 16.0, 32: 14.0, 35: 17.0},
        review_graph=rg,
    )
    assert bundle["status"] == "PASS"
    assert bundle["diagnostics"]["review_graph"]["attached"] is True
    assert bundle["diagnostics"]["review_graph"]["mutated"] is False
    assert (rg.a, rg.log) == snap

    # Spoofed ReviewGraph subclass rejected fail-closed
    class _SpoofedRG(ReviewGraph):
        pass

    with pytest.raises(bar_step.BarFrameworkStepError, match="review_graph"):
        bar_step.evaluate_multi_implant_bar_framework_qc(sites, review_graph=_SpoofedRG())


def test_py39_ast_zero_re_standalone_load_and_monkeypatch_resilience(monkeypatch):
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "bar_framework_step.py"
    src = step_path.read_text(encoding="utf-8")
    assert "re.compile" not in src
    tree = ast.parse(src, filename=str(step_path), feature_version=(3, 9))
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
            assert node.level == 0, "Relative imports forbidden in bar_framework_step.py"
            if node.module:
                root = node.module.split(".")[0]
                imported.add(root)
                assert root != "re"
            for alias in node.names:
                assert not alias.name.startswith("re")
                if alias.asname:
                    assert not alias.asname.startswith("re")
    assert "re" not in imported
    assert "ivn" in imported
    assert imported.isdisjoint({"slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6"})

    # Standalone importlib load
    spec = importlib.util.spec_from_file_location("_standalone_bar_step_203", step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_standalone_bar_step_203"] = mod
    try:
        spec.loader.exec_module(mod)
        loaded = mod.load_bar_framework_qc_preset()
        assert loaded.preset_source == "ivn_estimated_no_bsr_formula"
    finally:
        sys.modules.pop("_standalone_bar_step_203", None)

    # Post-import monkeypatch resilience
    import ivn.bar_framework_qc as bar_mod
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(bar_mod, "evaluate_bar_framework_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")

    b = bar_step.evaluate_multi_implant_bar_framework_qc(
        _allon4_mandible_sites(),
        measured_sheffield_gaps_um={45: 20.0, 42: 18.0, 32: 22.0, 35: 25.0},
    )
    assert b["status"] == "PASS"
    with pytest.raises(bar_step.BarFrameworkStepError):
        bar_step.evaluate_multi_implant_bar_framework_qc(_allon4_mandible_sites(), case_tag="850 HU")


# ---------------------------------------------------------------------------
# 5. Real Clinical Demo Bundles (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_key,fdis,axis_lps",
    [
        ("real_lower", (45, 42, 32, 35), (0.0, 0.0, -1.0)),
        ("real_upper", (15, 12, 22, 25), (0.0, 0.0, 1.0)),
    ],
)
def test_real_clinical_bundle_allon4_bar_framework_qc(case_key, fdis, axis_lps):
    try:
        bundle = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")
    midx = reg_step.auto_mesh_index(bundle)
    verts = np.asarray(bundle.meshes[midx].vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] > 100

    # Anchor a realistic All-on-4 arch centered on the real CBCT_LPS arch centroid
    c = np.mean(verts, axis=0)
    offsets = (
        (-15.0, 2.0, 0.0),
        (-5.5, -6.5, 0.0),
        (5.5, -6.5, 0.0),
        (15.0, 2.0, 0.0),
    )
    sites_std = [
        (fdi, EditPose(tuple(float(x) for x in (c + np.asarray(off))), axis_lps, 4.0, 10.0))
        for fdi, off in zip(fdis, offsets)
    ]

    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-bar-203", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    # 1) Unmeasured Sheffield -> UNKNOWN (SHEFFIELD_GAP_UNMEASURED)
    b_unm = bar_step.evaluate_multi_implant_bar_framework_qc(
        sites_std,
        cantilever_extensions_mm=(8.0, 8.0),
        measured_sheffield_gaps_um=None,
        case_tag=f"bar-{case_key}",
        review_graph=rg,
    )
    assert b_unm["status"] == "UNKNOWN"
    assert b_unm["passed"] is False
    assert b_unm["failure_reasons"] == ("SHEFFIELD_GAP_UNMEASURED",)
    assert b_unm["diagnostics"]["review_graph"]["attached"] is True
    assert b_unm["diagnostics"]["review_graph"]["mutated"] is False
    assert (rg.a, rg.log) == snap
    txt_unm = bar_step.format_bar_framework_qc_status(b_unm)
    _assert_clean_status(txt_unm, expected_lines=3)
    assert "UNKNOWN (SHEFFIELD_GAP_UNMEASURED)" in txt_unm

    # 2) Measured Sheffield -> PASS
    gaps = {fdi: 20.0 + idx * 2.0 for idx, fdi in enumerate(fdis)}
    b_pass = bar_step.evaluate_multi_implant_bar_framework_qc(
        sites_std,
        cantilever_extensions_mm=(8.0, 8.0),
        measured_sheffield_gaps_um=gaps,
        case_tag=f"bar-{case_key}",
        review_graph=rg,
    )
    assert b_pass["status"] == "PASS"
    assert b_pass["passed"] is True
    assert (rg.a, rg.log) == snap
    txt_pass = bar_step.format_bar_framework_qc_status(b_pass)
    _assert_clean_status(txt_pass, expected_lines=3)
    assert ": PASS ·" in txt_pass

    # 3) Narrow implants (diameter=3.5 mm) or excessive cantilever (15.0 mm) -> FAIL
    sites_narrow = [
        (fdi, EditPose(tuple(float(x) for x in (c + np.asarray(off))), axis_lps, 3.5, 10.0))
        for fdi, off in zip(fdis, offsets)
    ]
    b_fail = bar_step.evaluate_multi_implant_bar_framework_qc(
        sites_narrow,
        cantilever_extensions_mm=(15.0, 8.0),
        measured_sheffield_gaps_um=None,
        case_tag=f"bar-{case_key}",
    )
    assert b_fail["status"] == "FAIL"
    assert "COPING_COLLAR_WALL_TOO_THIN" in b_fail["failure_reasons"]
    assert "CANTILEVER_SPAN_EXCEEDED" in b_fail["failure_reasons"]
    txt_fail = bar_step.format_bar_framework_qc_status(b_fail)
    _assert_clean_status(txt_fail, expected_lines=3)
    assert ": FAIL ·" in txt_fail
