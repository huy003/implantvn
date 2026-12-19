"""Wave 24 Slice B (#197): Wire V2-142 Crown-to-Implant (C-I) ratio & lever-arm QC
into Step 6 ProstheticPanel with hardened zero-echo preset and clinical honesty disclosures.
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
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))

from ivn import frames  # noqa: E402
from ivn.crown_implant_ratio_qc import (  # noqa: E402
    CrownImplantRatioQC,
    CrownImplantRatioThresholds,
)
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import crown_implant_ratio_step as ci_step  # noqa: E402
from ImplantVNLib.logic import prosthetic_step as ps  # noqa: E402
from ImplantVNLib.logic import real_sample, reg_step  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import prosthetic_panel as panel_mod  # noqa: E402


def _valid_preset_dict() -> dict:
    return json.loads(ci_step.DEFAULT_CROWN_IMPLANT_RATIO_QC_PRESET.read_text(encoding="utf-8"))


def _make_arch_points(center=(0.0, 0.0, 0.0), bl=(1.0, 0.0, 0.0), md=(0.0, 1.0, 0.0)) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    b = np.asarray(bl, dtype=np.float64)
    m = np.asarray(md, dtype=np.float64)
    return np.asarray([c - 8.0 * b, c - 8.0 * b + 5.0 * m, c - 8.0 * b - 5.0 * m], dtype=np.float64)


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


def _se3_transforms_4() -> list:
    out = []
    shifts = (
        (1000.0, -750.0, 620.0),
        (-1120.0, 840.0, -530.0),
        (510.0, 1080.0, -920.0),
        (-680.0, -950.0, 1150.0),
    )
    for seed, shift in zip((1971, 1972, 1973, 1974), shifts):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        out.append(tf)
    return out


class _FakeLabel:
    def __init__(self) -> None:
        self.text = ""
        self.style = ""

    def setText(self, text: str) -> None:  # noqa: N802
        self.text = text

    def setStyleSheet(self, style: str) -> None:  # noqa: N802
        self.style = style

    def clear(self) -> None:
        self.text = ""


class _FakeText:
    def __init__(self) -> None:
        self.text = ""

    def setPlainText(self, text: str) -> None:  # noqa: N802
        self.text = text


class _FakeSpin:
    def __init__(self, value: float) -> None:
        self.value = float(value)


class _FakeCombo:
    def __init__(self, text: str, data: str) -> None:
        self.currentText = text
        self.currentData = data


class _FakeDraftNode:
    def __init__(self, *, fail_set_attr: bool = False) -> None:
        self.save_with_scene = True
        self.attrs = {}
        self._fail_set_attr = fail_set_attr
        self.scene = Mock()
        self.display = Mock()
        self.display.GetScene.return_value = self.scene

    def SetSaveWithScene(self, flag: bool) -> None:  # noqa: N802
        self.save_with_scene = bool(flag)

    def SetAttribute(self, key: str, value: str) -> None:  # noqa: N802
        if self._fail_set_attr:
            raise RuntimeError("SECRET_MRML_ATTR_BOOM_999")
        self.attrs[str(key)] = str(value)

    def GetScene(self):  # noqa: N802
        return self.scene

    def GetDisplayNode(self):  # noqa: N802
        return self.display


def _make_panel_for_collision(
    monkeypatch,
    *,
    pose=None,
    real_fdi_confirmed=46,
    height_mm=8.0,
    preset_path=None,
    fail_set_attr=False,
):
    session = ShellSession()
    session.current_step = 6
    session.real_fdi_confirmed = real_fdi_confirmed
    session.demo_bundle = SimpleNamespace(pathway="mandible")
    active_pose = pose if pose is not None else _make_pose()
    monkeypatch.setattr(session, "current_real_pose", lambda: active_pose)

    ios = Mock(key=1)
    monkeypatch.setattr(panel_mod, "registered_ios_key", lambda model: model.key)
    pan = panel_mod.ProstheticPanel(
        session,
        lambda: "SYNTHETIC-REVIEWER-1",
        lambda: None,
        lambda: ios,
        ci_ratio_qc_preset_path=preset_path,
    )
    pan.shape_combo = _FakeCombo("Hình vuông", "square")
    pan.md_spin = _FakeSpin(9.0)
    pan.bl_spin = _FakeSpin(8.5)
    pan.height_spin = _FakeSpin(height_mm)
    pan.gap_spin = _FakeSpin(-0.02)
    pan.proximal_spin = _FakeSpin(0.25)
    pan.min_thk_spin = _FakeSpin(0.5)
    pan.collision_label = _FakeLabel()
    pan.ci_ratio_label = _FakeLabel()
    pan.status_label = _FakeLabel()
    pan.report_text = _FakeText()

    arch_v = _make_arch_points()
    monkeypatch.setattr(pan, "_registered_mesh", lambda: (arch_v, np.zeros((0, 3), dtype=np.int64)))

    created_nodes = []

    def fake_publish_draft(key, v, f, color):
        node = _FakeDraftNode(fail_set_attr=fail_set_attr)
        node.SetSaveWithScene(False)
        pan._draft_nodes[key] = node
        created_nodes.append(node)

    monkeypatch.setattr(pan, "_publish_draft", fake_publish_draft)
    return pan, session, created_nodes


# ---------------------------------------------------------------------------
# 1. Preset Schema, Governance & 20+ Adversarial Zero-Echo Loader Tests
# ---------------------------------------------------------------------------


def test_default_ci_ratio_preset_schema_honesty_and_phi_clean():
    expected_path = _REPO_ROOT / "config" / "presets" / "crown_implant_ratio_qc_ivn.json"
    assert ci_step.DEFAULT_CROWN_IMPLANT_RATIO_QC_PRESET == expected_path
    assert expected_path.is_file()

    raw = _valid_preset_dict()
    assert raw["schema_version"] == 1
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert set(raw["assumptions"].keys()) == {"crestal_bone_loss_mm", "occlusal_load_direction"}
    assert raw["assumptions"]["crestal_bone_loss_mm"] == 0.0
    assert raw["assumptions"]["occlusal_load_direction"] == "implant_axis"
    assert set(raw["parameters"].keys()) == ci_step._THRESHOLDS_FIELDS
    assert "/" not in raw["disclaimer_vi"]
    assert "chưa tính chiều cao trụ phục hình (abutment) và mô mềm" in raw["disclaimer_vi"]

    # Re-verify disclaimer_vi directly with canonical ivn.phi_f06_guard
    cleaned = validate_clean_identifier(
        raw["disclaimer_vi"],
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )
    assert cleaned == raw["disclaimer_vi"]

    preset = ci_step.load_crown_implant_ratio_qc_preset()
    assert type(preset) is ci_step.CrownImplantRatioQCPreset
    assert preset.schema_version == 1
    assert preset.preset_id == "crown_implant_ratio_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert preset.assumed_crestal_bone_loss_mm == 0.0
    assert preset.assumed_occlusal_load_direction == "implant_axis"
    assert type(preset.thresholds) is CrownImplantRatioThresholds
    assert preset.thresholds.max_anatomical_ci_ratio == pytest.approx(1.25)
    assert preset.thresholds.max_clinical_ci_ratio == pytest.approx(1.5)
    assert preset.thresholds.max_occlusal_eccentricity_mm == pytest.approx(2.5)
    assert preset.thresholds.max_occlusal_eccentricity_to_diameter_ratio == pytest.approx(0.65)
    assert preset.thresholds.max_off_axis_load_angle_deg == pytest.approx(20.0)
    assert preset.thresholds.max_normalized_bending_lever_index == pytest.approx(2.5)
    assert preset.thresholds.min_engaged_intraosseous_length_mm == pytest.approx(7.0)


class _BadPathLikeEmpty:
    def __fspath__(self) -> str:
        return ""


class _BadPathLikeBytes:
    def __fspath__(self) -> bytes:
        return b"/tmp/preset.json"


@pytest.mark.parametrize(
    "bad_path",
    [True, False, 123, 4.5, ["a"], "", "   ", _BadPathLikeEmpty(), _BadPathLikeBytes()],
)
def test_preset_loader_rejects_bad_path_types_and_empty_zero_echo(bad_path):
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_info:
        ci_step.load_crown_implant_ratio_qc_preset(bad_path)
    assert exc_info.value.__cause__ is None


def test_preset_loader_missing_file_zero_echo(tmp_path):
    canary = "SECRET_PATIENT_CASE_CANARY_8842"
    missing = tmp_path / canary / "missing_ci_preset.json"
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_info:
        ci_step.load_crown_implant_ratio_qc_preset(missing)
    msg = str(exc_info.value)
    assert canary not in msg
    assert "missing_ci_preset.json" not in msg
    assert str(tmp_path) not in msg
    assert exc_info.value.__cause__ is None


def test_preset_loader_rejects_bsr_observed_and_schema_tampering_zero_echo(tmp_path):
    cases = [
        ("bsr_observed", lambda d: d.__setitem__("preset_source", "bsr_observed")),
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
        ("bad_load_dir", lambda d: d["assumptions"].__setitem__("occlusal_load_direction", "CANARY_OBLIQUE")),
        ("neg_bone_loss", lambda d: d["assumptions"].__setitem__("crestal_bone_loss_mm", -0.5)),
        ("bool_bone_loss", lambda d: d["assumptions"].__setitem__("crestal_bone_loss_mm", False)),
        ("bone_loss_ge_anch", lambda d: d["assumptions"].__setitem__("crestal_bone_loss_mm", 7.0)),
        ("extra_param_key", lambda d: d["parameters"].__setitem__("assumed_crestal_bone_loss_mm", 0.0)),
        ("missing_param_key", lambda d: d["parameters"].pop("max_clinical_ci_ratio")),
        ("bool_param", lambda d: d["parameters"].__setitem__("max_anatomical_ci_ratio", True)),
        ("zero_anat_ci", lambda d: d["parameters"].__setitem__("max_anatomical_ci_ratio", 0.0)),
        ("angle_over_90", lambda d: d["parameters"].__setitem__("max_off_axis_load_angle_deg", 95.0)),
        ("bad_preset_id_token", lambda d: d.__setitem__("preset_id", "_CANARY_LEADING_UNDERSCORE")),
        ("f06_preset_id", lambda d: d.__setitem__("preset_id", "preset_850_HU")),
        ("slash_disclaimer", lambda d: d.__setitem__("disclaimer_vi", "Kiểm định tỷ lệ C/I CANARY_SLASH")),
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
        with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_info:
            ci_step.load_crown_implant_ratio_qc_preset(p)
        msg = str(exc_info.value)
        assert "CANARY" not in msg, f"canary leaked in {name}: {msg}"
        assert "doctor@clinic.vn" not in msg
        assert "850" not in msg
        assert str(tmp_path) not in msg
        assert exc_info.value.__cause__ is None


@pytest.mark.parametrize("bad_literal", ["NaN", "Infinity", "-Infinity"])
def test_preset_loader_rejects_non_finite_and_neg_zero_and_dup_keys(tmp_path, bad_literal):
    raw_text = ci_step.DEFAULT_CROWN_IMPLANT_RATIO_QC_PRESET.read_text(encoding="utf-8")
    p = tmp_path / f"CANARY_{bad_literal}.json"
    p.write_text(raw_text.replace("1.25", bad_literal), encoding="utf-8")
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_info:
        ci_step.load_crown_implant_ratio_qc_preset(p)
    assert "CANARY" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    # Negative zero rejected
    p_nz = tmp_path / "CANARY_negzero.json"
    p_nz.write_text(raw_text.replace('"crestal_bone_loss_mm": 0.0', '"crestal_bone_loss_mm": -0.0'), encoding="utf-8")
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_nz:
        ci_step.load_crown_implant_ratio_qc_preset(p_nz)
    assert "CANARY" not in str(exc_nz.value)
    assert exc_nz.value.__cause__ is None

    # Duplicate key rejected
    p_dup = tmp_path / "CANARY_dup.json"
    p_dup.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_dup:
        ci_step.load_crown_implant_ratio_qc_preset(p_dup)
    assert "CANARY" not in str(exc_dup.value)
    assert exc_dup.value.__cause__ is None


def test_preset_loader_rejects_oversized_and_invalid_utf8_zero_echo(tmp_path):
    p_big = tmp_path / "CANARY_BIG.json"
    p_big.write_bytes(b" " * (65536 + 10))
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_big:
        ci_step.load_crown_implant_ratio_qc_preset(p_big)
    assert "CANARY_BIG" not in str(exc_big.value)
    assert exc_big.value.__cause__ is None

    p_bad_utf8 = tmp_path / "CANARY_UTF8.json"
    p_bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_utf8:
        ci_step.load_crown_implant_ratio_qc_preset(p_bad_utf8)
    assert "CANARY_UTF8" not in str(exc_utf8.value)
    assert exc_utf8.value.__cause__ is None


def test_preset_loader_rejects_leaf_parent_nested_and_relative_dotdot_symlinks(tmp_path, monkeypatch):
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "preset.json"
    real_file.write_text(
        ci_step.DEFAULT_CROWN_IMPLANT_RATIO_QC_PRESET.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    # Sanity: real file inside tmp_path loads cleanly (verifies macOS /var root alias exemption!)
    ok_preset = ci_step.load_crown_implant_ratio_qc_preset(real_file)
    assert ok_preset.preset_id == "crown_implant_ratio_qc_ivn_v1"

    # 1) Leaf symlink
    leaf_link = tmp_path / "CANARY_LEAF_LINK.json"
    leaf_link.symlink_to(real_file)
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_leaf:
        ci_step.load_crown_implant_ratio_qc_preset(leaf_link)
    assert "CANARY_LEAF_LINK" not in str(exc_leaf.value)
    assert exc_leaf.value.__cause__ is None

    # 2) Parent directory symlink
    parent_link = tmp_path / "CANARY_PARENT_LINK"
    parent_link.symlink_to(real_dir)
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_parent:
        ci_step.load_crown_implant_ratio_qc_preset(parent_link / "preset.json")
    assert "CANARY_PARENT_LINK" not in str(exc_parent.value)
    assert exc_parent.value.__cause__ is None

    # 3) Nested parent symlink: a / symlink_b / c / preset.json
    deep_real = tmp_path / "deep_target" / "c"
    deep_real.mkdir(parents=True)
    (deep_real / "preset.json").write_text(real_file.read_text(encoding="utf-8"), encoding="utf-8")
    outer_a = tmp_path / "a"
    outer_a.mkdir()
    nested_link = outer_a / "CANARY_NESTED_LINK"
    nested_link.symlink_to(tmp_path / "deep_target")
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_nested:
        ci_step.load_crown_implant_ratio_qc_preset(nested_link / "c" / "preset.json")
    assert "CANARY_NESTED_LINK" not in str(exc_nested.value)
    assert exc_nested.value.__cause__ is None

    # 4) Relative lexical '..' traversal through symlink: CANARY_PARENT_LINK/../real_dir/preset.json
    monkeypatch.chdir(tmp_path)
    rel_tricky = Path("CANARY_PARENT_LINK") / ".." / "real_dir" / "preset.json"
    with pytest.raises(ci_step.CrownImplantRatioStepError) as exc_rel:
        ci_step.load_crown_implant_ratio_qc_preset(rel_tricky)
    assert "CANARY_PARENT_LINK" not in str(exc_rel.value)
    assert exc_rel.value.__cause__ is None


# ---------------------------------------------------------------------------
# 2. Adapter Sign Conventions, PASS/FAIL Modes, Status Format & 4x SE(3)
# ---------------------------------------------------------------------------


def test_adapter_drops_crestal_bone_loss_kwarg_per_t6():
    sig = inspect.signature(ci_step.evaluate_draft_crown_implant_ratio_qc)
    assert "crestal_bone_loss_mm" not in sig.parameters
    assert "occlusal_force_dir_lps" in sig.parameters
    assert "fdi_confirmed" in sig.parameters


@pytest.mark.parametrize("shape", ["square", "oval", "triangle"])
def test_adapter_solve_draft_crown_pass_and_sign_conventions(shape):
    pose = _make_pose(platform_lps=(1.0, -2.0, 3.0), axis_lps=(0.0, 0.0, -1.0), diameter_mm=4.0, length_mm=10.0)
    ios = _make_arch_points(center=(1.0, -2.0, 3.0))
    crown_res = ps.solve_draft_crown(
        pose,
        ios,
        site_fdi=46,
        shape=shape,
        md_mm=9.0,
        bl_mm=8.5,
        height_mm=8.0,
        min_wall_mm=0.5,
        opposing_gap_mm=-0.02,
        proximal_gap_mm=0.25,
    )
    bundle = ci_step.evaluate_draft_crown_implant_ratio_qc(pose, crown_res, site_fdi=46, fdi_confirmed=True)
    qc = bundle["qc"]
    diag = bundle["diagnostics"]
    assert type(qc) is CrownImplantRatioQC
    assert qc.status == "PASS"
    assert diag["status"] == "PASS"
    assert qc.site_spec.implant_radius_mm == pytest.approx(2.0)
    assert qc.off_axis_load_angle_deg == pytest.approx(0.0, abs=1e-12)
    assert qc.anatomical_ci_ratio == pytest.approx(0.80, abs=0.02)
    assert qc.clinical_ci_ratio == pytest.approx(qc.anatomical_ci_ratio, abs=1e-12)
    assert bundle["fdi_confirmed"] is True
    assert bundle["assumed_axial_load"] is True
    assert bundle["assumed_bone_loss"] is True
    assert bundle["preset_source"] == "ivn_estimated_no_bsr_formula"

    status_txt = ci_step.format_crown_implant_ratio_qc_status(bundle)
    lines = status_txt.splitlines()
    assert len(lines) == 3
    assert "/" not in status_txt
    assert "FDI chưa xác nhận" not in status_txt
    assert "chưa tính chiều cao trụ phục hình (abutment) và mô mềm" in lines[2]
    for line in lines:
        validate_clean_identifier(
            line,
            field_name="status_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )


def test_adapter_fail_modes_unconfirmed_fdi_and_duck_typed_pose():
    ios = _make_arch_points()

    # 1) Tall crown height=16mm -> CI ratio FAIL
    pose_std = _make_pose(diameter_mm=4.0, length_mm=10.0)
    tall_res = ps.solve_draft_crown(
        pose_std, ios, site_fdi=46, shape="square", md_mm=9.0, bl_mm=8.5, height_mm=16.0,
        min_wall_mm=0.5, opposing_gap_mm=-0.02,
    )
    b_tall = ci_step.evaluate_draft_crown_implant_ratio_qc(pose_std, tall_res, site_fdi=46, fdi_confirmed=False)
    assert b_tall["diagnostics"]["status"] == "FAIL"
    assert "ANATOMICAL_CI_RATIO_EXCEEDED" in b_tall["diagnostics"]["failure_reasons"]
    assert "CLINICAL_CI_RATIO_EXCEEDED" in b_tall["diagnostics"]["failure_reasons"]
    assert b_tall["fdi_confirmed"] is False
    txt_tall = ci_step.format_crown_implant_ratio_qc_status(b_tall)
    assert "FDI chưa xác nhận" in txt_tall
    assert "/" not in txt_tall
    assert "chưa tính chiều cao trụ phục hình (abutment) và mô mềm" in txt_tall.splitlines()[2]
    for line in txt_tall.splitlines():
        validate_clean_identifier(
            line, field_name="status_line", ascii_only=False, max_len=1024,
            allow_iso_utc=False, allow_dicom_geometry_keys=False,
        )

    # 2) Short implant length=6mm -> anchorage FAIL
    pose_short = _make_pose(diameter_mm=4.0, length_mm=6.0)
    std_res = ps.solve_draft_crown(
        pose_short, ios, site_fdi=46, shape="square", md_mm=9.0, bl_mm=8.5, height_mm=7.0,
        min_wall_mm=0.5, opposing_gap_mm=-0.02,
    )
    b_short = ci_step.evaluate_draft_crown_implant_ratio_qc(pose_short, std_res, site_fdi=46)
    assert b_short["diagnostics"]["status"] == "FAIL"
    assert "INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE" in b_short["diagnostics"]["failure_reasons"]

    # 3) Explicit 30-degree off-axis biting load -> load angle & lever index FAIL
    ang = math.radians(30.0)
    off_axis_force = (math.sin(ang), 0.0, -math.cos(ang))
    res_std = ps.solve_draft_crown(
        pose_std, ios, site_fdi=46, shape="square", md_mm=9.0, bl_mm=8.5, height_mm=10.5,
        min_wall_mm=0.5, opposing_gap_mm=-0.02,
    )
    b_off = ci_step.evaluate_draft_crown_implant_ratio_qc(
        pose_std, res_std, site_fdi=46, occlusal_force_dir_lps=off_axis_force
    )
    assert b_off["diagnostics"]["status"] == "FAIL"
    assert b_off["assumed_axial_load"] is False
    assert "OFF_AXIS_LOAD_ANGLE_EXCEEDED" in b_off["diagnostics"]["failure_reasons"]
    assert "BENDING_LEVER_INDEX_EXCEEDED" in b_off["diagnostics"]["failure_reasons"]
    txt_off = ci_step.format_crown_implant_ratio_qc_status(b_off)
    assert "lực nhai lệch trục" in txt_off
    for line in txt_off.splitlines():
        validate_clean_identifier(
            line, field_name="status_line", ascii_only=False, max_len=1024,
            allow_iso_utc=False, allow_dicom_geometry_keys=False,
        )

    # 4) Duck-typed pose with non-unit axis_lps=(0, 0, -5) normalizes cleanly
    class _CustomPose:
        platform_lps = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        axis_lps = np.array([0.0, 0.0, -5.0], dtype=np.float64)
        diameter_mm = np.float64(4.0)
        length_mm = np.float64(10.0)

    b_duck = ci_step.evaluate_draft_crown_implant_ratio_qc(_CustomPose(), res_std, site_fdi=46)
    assert b_duck["diagnostics"]["status"] == "PASS"
    assert b_duck["qc"].off_axis_load_angle_deg == pytest.approx(0.0, abs=1e-12)

    # 5) Fail-closed invalid adapter inputs
    for bad_pose in (
        None,
        _make_pose(axis_lps=(0.0, 0.0, 0.0)),
        _make_pose(axis_lps=(0.0, 0.0, 1e-15)),
        _make_pose(axis_lps=(0.0, math.nan, -1.0)),
        _make_pose(diameter_mm=True),
        _make_pose(length_mm=False),
    ):
        with pytest.raises(ci_step.CrownImplantRatioStepError):
            ci_step.evaluate_draft_crown_implant_ratio_qc(bad_pose, res_std, site_fdi=46)

    for bad_fdi in (99, 0, True, "46"):
        with pytest.raises(ci_step.CrownImplantRatioStepError):
            ci_step.evaluate_draft_crown_implant_ratio_qc(pose_std, res_std, site_fdi=bad_fdi)  # type: ignore[arg-type]

    with pytest.raises(ci_step.CrownImplantRatioStepError):
        ci_step.evaluate_draft_crown_implant_ratio_qc(pose_std, res_std, site_fdi=46, fdi_confirmed=1)  # type: ignore[arg-type]

    # 6) Formatter fail-closed on UNKNOWN / None / tampered fields + PHI clean check
    unk = ci_step.format_crown_implant_ratio_qc_status(None, error_code="QC_UNAVAILABLE")
    assert "UNKNOWN (QC_UNAVAILABLE)" in unk
    assert "/" not in unk
    validate_clean_identifier(
        unk, field_name="unknown_status", ascii_only=False, max_len=1024,
        allow_iso_utc=False, allow_dicom_geometry_keys=False,
    )
    tampered = dict(b_duck)
    tampered["preset_source"] = "bsr_observed"
    assert ci_step.format_crown_implant_ratio_qc_status(tampered) == unk


def test_adapter_se3_1000mm_invariance_4_transforms():
    pose0 = _make_pose(platform_lps=(2.0, -3.0, 4.0), axis_lps=(0.0, 0.0, -1.0), diameter_mm=4.0, length_mm=10.0)
    ios0 = _make_arch_points(center=(2.0, -3.0, 4.0))
    res0 = ps.solve_draft_crown(
        pose0, ios0, site_fdi=46, shape="oval", md_mm=9.0, bl_mm=8.5, height_mm=8.0,
        min_wall_mm=0.5, opposing_gap_mm=-0.02,
    )
    ref = ci_step.evaluate_draft_crown_implant_ratio_qc(pose0, res0, site_fdi=46)
    ref_metrics = ref["diagnostics"]["summary_metrics"]

    for tf in _se3_transforms_4():
        rot = tf[:3, :3]
        plat_t = frames.apply(tf, np.asarray([pose0.platform_lps], dtype=np.float64))[0]
        axis_t = rot @ np.asarray(pose0.axis_lps, dtype=np.float64)
        ios_t = frames.apply(tf, ios0)
        pose_t = _make_pose(
            platform_lps=tuple(float(c) for c in plat_t),
            axis_lps=tuple(float(c) for c in axis_t),
            diameter_mm=pose0.diameter_mm,
            length_mm=pose0.length_mm,
        )
        res_t = ps.solve_draft_crown(
            pose_t, ios_t, site_fdi=46, shape="oval", md_mm=9.0, bl_mm=8.5, height_mm=8.0,
            min_wall_mm=0.5, opposing_gap_mm=-0.02,
        )
        got = ci_step.evaluate_draft_crown_implant_ratio_qc(pose_t, res_t, site_fdi=46)
        assert got["diagnostics"]["status"] == ref["diagnostics"]["status"]
        for k, v_ref in ref_metrics.items():
            assert abs(got["diagnostics"]["summary_metrics"][k] - v_ref) < 1e-10, f"SE(3) drift on {k}"


# ---------------------------------------------------------------------------
# 3. ProstheticPanel Live Wiring, Failure Isolation, Lifecycle & ReviewGraph
# ---------------------------------------------------------------------------


def test_panel_on_collision_pass_fail_unconfirmed_fdi_and_review_graph_immutability(monkeypatch):
    # PASS case with confirmed FDI + live ReviewGraph
    pan, session, nodes = _make_panel_for_collision(monkeypatch, real_fdi_confirmed=46, height_mm=8.0)
    rg = session.gate.graph
    rg.add(Artifact(id="step6-ci-test", kind="implant_plan", version=1, state="draft_ai"))
    before_a = copy.deepcopy(rg.a)
    before_log = copy.deepcopy(rg.log)

    pan._on_collision()
    assert pan.last_collision is not None
    assert type(pan.last_ci_ratio_qc) is CrownImplantRatioQC
    assert pan.last_ci_ratio_diagnostics["status"] == "PASS"
    assert pan.last_ci_ratio_diagnostics["review_graph_attached"] is True
    assert pan.last_ci_ratio_diagnostics["review_graph_mutated"] is False
    assert pan.ci_ratio_qc_error is None
    assert "PASS" in pan.ci_ratio_label.text
    assert "chưa tính chiều cao trụ phục hình (abutment) và mô mềm" in pan.ci_ratio_label.text
    assert "FDI chưa xác nhận" not in pan.ci_ratio_label.text
    assert "ESTIMATED" in pan.collision_label.text
    assert pan.status_label.style == panel_mod._WARN_STYLE
    assert pan.status_label.style != panel_mod._OK_STYLE
    assert len(nodes) == 1
    assert nodes[0].attrs["ImplantVN.CrownImplantRatioStatus"] == "PASS"
    assert nodes[0].attrs["ImplantVN.CrownImplantPresetSource"] == "ivn_estimated_no_bsr_formula"
    assert rg.a == before_a
    assert rg.log == before_log

    # Unconfirmed FDI -> warning suffix present
    pan_u, _, _ = _make_panel_for_collision(monkeypatch, real_fdi_confirmed=None, height_mm=8.0)
    pan_u._on_collision()
    assert pan_u.last_ci_ratio_diagnostics["status"] == "PASS"
    assert "FDI chưa xác nhận" in pan_u.ci_ratio_label.text
    assert pan_u.status_label.style == panel_mod._WARN_STYLE

    # FAIL case (height=16mm) -> _ERR_STYLE
    pan_f, _, nodes_f = _make_panel_for_collision(monkeypatch, real_fdi_confirmed=46, height_mm=16.0)
    pan_f._on_collision()
    assert pan_f.last_ci_ratio_diagnostics["status"] == "FAIL"
    assert "ANATOMICAL_CI_RATIO_EXCEEDED" in pan_f.last_ci_ratio_diagnostics["failure_reasons"]
    assert "tỷ lệ mão-implant giải phẫu vượt ngưỡng" in pan_f.ci_ratio_label.text
    assert "ANATOMICAL_CI_RATIO_EXCEEDED" not in pan_f.ci_ratio_label.text
    assert pan_f.status_label.style == panel_mod._ERR_STYLE
    assert pan_f.status_label.style != panel_mod._OK_STYLE
    assert nodes_f[0].attrs["ImplantVN.CrownImplantRatioStatus"] == "FAIL"


def test_panel_on_collision_isolates_corrupt_preset_mrml_failure_and_spoofed_review_graph(tmp_path, monkeypatch):
    # 1) Corrupt preset -> UNKNOWN (QC_UNAVAILABLE), zero echo, CrownContact & last_collision preserved!
    bad_preset = tmp_path / "SECRET_CORRUPT_CANARY_404.json"
    bad_preset.write_text('{"corrupt": "SECRET_BODY_CANARY"}', encoding="utf-8")
    pan, _, nodes = _make_panel_for_collision(monkeypatch, preset_path=bad_preset)

    pan._on_collision()
    assert pan.last_collision is not None
    assert "CrownContact" in pan._draft_nodes
    assert "ESTIMATED" in pan.collision_label.text
    assert pan.last_ci_ratio_qc is None
    assert pan.last_ci_ratio_diagnostics is None
    assert pan.ci_ratio_qc_error == "QC_UNAVAILABLE"
    assert "UNKNOWN (QC_UNAVAILABLE)" in pan.ci_ratio_label.text
    assert "SECRET_CORRUPT_CANARY_404" not in pan.ci_ratio_label.text
    assert "SECRET_BODY_CANARY" not in pan.ci_ratio_label.text
    assert "SECRET_CORRUPT_CANARY_404" not in pan.status_label.text
    assert pan.status_label.style == panel_mod._ERR_STYLE
    assert nodes[0].attrs["ImplantVN.CrownImplantRatioStatus"] == "UNKNOWN"
    assert nodes[0].attrs["ImplantVN.CrownImplantPresetSource"] == "unknown"

    # 2) SetAttribute failure isolated cleanly (B-10)
    pan_mrml, _, _ = _make_panel_for_collision(monkeypatch, fail_set_attr=True)
    pan_mrml._on_collision()
    assert pan_mrml.last_collision is not None
    assert pan_mrml.last_ci_ratio_diagnostics["status"] == "PASS"
    assert "PASS" in pan_mrml.ci_ratio_label.text
    assert pan_mrml.status_label.style == panel_mod._WARN_STYLE
    assert "SECRET_MRML_ATTR_BOOM_999" not in pan_mrml.status_label.text

    # 3) Spoofed ReviewGraph subclass ignored cleanly (exact type check B-3)
    class _SpoofedRG(ReviewGraph):
        pass

    class ReviewGraphSpoofByName:
        pass

    ReviewGraphSpoofByName.__name__ = "ReviewGraph"

    for fake_rg in (_SpoofedRG(), ReviewGraphSpoofByName()):
        pan_rg, sess_rg, _ = _make_panel_for_collision(monkeypatch)
        sess_rg.gate = SimpleNamespace(graph=fake_rg)
        pan_rg._on_collision()
        assert pan_rg.last_ci_ratio_diagnostics["status"] == "PASS"
        assert pan_rg.last_ci_ratio_diagnostics["review_graph_attached"] is False


@pytest.mark.parametrize("trigger", ["drop_crown", "pose", "fdi", "ios", "leave_step", "dispose"])
def test_panel_lifecycle_and_bare_instance_clear_ci_ratio_state(monkeypatch, trigger):
    pan, session, _ = _make_panel_for_collision(monkeypatch)
    pan._on_collision()
    assert pan.last_ci_ratio_qc is not None
    assert pan.last_ci_ratio_diagnostics is not None
    assert pan.ci_ratio_label.text != ""

    if trigger == "drop_crown":
        pan._drop_crown()
    elif trigger == "pose":
        new_pose = _make_pose(platform_lps=(5.0, 5.0, 5.0))
        monkeypatch.setattr(session, "current_real_pose", lambda: new_pose)
        pan.refresh()
    elif trigger == "fdi":
        session.real_fdi_confirmed = 36
        pan.refresh()
    elif trigger == "ios":
        pan._ios_provider().key += 1
        pan.refresh()
    elif trigger == "leave_step":
        session.current_step = 7
        pan.refresh()
    elif trigger == "dispose":
        pan.dispose()

    assert not pan._draft_nodes
    assert pan.last_collision is None
    assert pan.last_ci_ratio_qc is None
    assert pan.last_ci_ratio_diagnostics is None
    assert pan.ci_ratio_qc_error is None
    assert pan.ci_ratio_label.text == ""


def test_bare_prosthetic_panel_object_new_safety():
    bare = object.__new__(panel_mod.ProstheticPanel)
    assert bare.last_ci_ratio_qc is None
    assert bare.last_ci_ratio_diagnostics is None
    assert bare.ci_ratio_qc_error is None
    assert bare._ci_ratio_qc_preset_path is None
    assert bare.ci_ratio_label is None
    bare._draft_nodes = {}
    bare._print_timer = None
    bare._drop_crown()
    assert bare.last_ci_ratio_qc is None


# ---------------------------------------------------------------------------
# 4. Py3.9 AST, Zero re / "re.compile", Standalone Load & Monkeypatch Hygiene
# ---------------------------------------------------------------------------


def test_ast_hygiene_standalone_load_and_monkeypatch_resilience(monkeypatch):
    step_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "crown_implant_ratio_step.py"
    panel_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "prosthetic_panel.py"

    # Both files parse cleanly under Python 3.9+ AST
    panel_src = panel_path.read_text(encoding="utf-8")
    ast.parse(panel_src, filename=str(panel_path))

    step_src = step_path.read_text(encoding="utf-8")
    assert "re.compile" not in step_src
    tree = ast.parse(step_src, filename=str(step_path))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports forbidden in crown_implant_ratio_step.py"
            if node.module:
                imported.add(node.module.split(".")[0])
    assert "re" not in imported
    assert "ivn" in imported
    assert imported.isdisjoint({"slicer", "vtk", "qt", "PyQt5", "PyQt6", "PySide2", "PySide6"})

    # Standalone importlib load
    spec = importlib.util.spec_from_file_location("_standalone_ci_step_197", step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_standalone_ci_step_197"] = mod
    try:
        spec.loader.exec_module(mod)
        loaded = mod.load_crown_implant_ratio_qc_preset()
        assert loaded.preset_source == "ivn_estimated_no_bsr_formula"
    finally:
        sys.modules.pop("_standalone_ci_step_197", None)

    # Compute draft crown before patching json.loads (ivn.crown_eval uses json.loads)
    pose = _make_pose()
    ios = _make_arch_points()
    res = ps.solve_draft_crown(
        pose, ios, site_fdi=46, shape="square", md_mm=9.0, bl_mm=8.5, height_mm=8.0,
        min_wall_mm=0.5, opposing_gap_mm=-0.02,
    )

    # Monkeypatch resilience on upstream ivn + json modules
    import ivn.crown_implant_ratio_qc as cir_mod
    import ivn.phi_f06_guard as phi_mod

    monkeypatch.setattr(cir_mod, "evaluate_crown_implant_ratio_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")

    b = ci_step.evaluate_draft_crown_implant_ratio_qc(pose, res, site_fdi=46)
    assert b["diagnostics"]["status"] == "PASS"
    with pytest.raises(ci_step.CrownImplantRatioStepError):
        ci_step.evaluate_draft_crown_implant_ratio_qc(pose, res, site_fdi=46, case_tag="850 HU")


# ---------------------------------------------------------------------------
# 5. Real Clinical Demo Bundles (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key,site_fdi", [("real_lower", 46), ("real_upper", 16)])
def test_real_clinical_bundle_step6_ci_ratio_wire(case_key, site_fdi):
    try:
        bundle = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")
    midx = reg_step.auto_mesh_index(bundle)
    verts = np.asarray(bundle.meshes[midx].vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] > 100

    # Place a realistic platform on the arch rim with axis pointing platform -> apex
    centroid = np.mean(verts, axis=0)
    plat = centroid + np.array([15.0, 0.0, 0.0], dtype=np.float64)
    axis_lps = (0.0, 0.0, -1.0) if case_key == "real_lower" else (0.0, 0.0, 1.0)
    pose = _make_pose(platform_lps=tuple(float(c) for c in plat), axis_lps=axis_lps, diameter_mm=4.0, length_mm=10.0)

    crown_res = ps.solve_draft_crown(
        pose,
        verts,
        site_fdi=site_fdi,
        shape="square",
        md_mm=9.0,
        bl_mm=8.5,
        height_mm=8.0,
        min_wall_mm=0.5,
        opposing_gap_mm=-0.02,
    )
    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-step6", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    ci_bundle = ci_step.evaluate_draft_crown_implant_ratio_qc(
        pose,
        crown_res,
        site_fdi=site_fdi,
        fdi_confirmed=True,
        review_graph=rg,
    )
    assert ci_bundle["diagnostics"]["status"] == "PASS"
    assert ci_bundle["diagnostics"]["review_graph_attached"] is True
    assert ci_bundle["diagnostics"]["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap

    status_txt = ci_step.format_crown_implant_ratio_qc_status(ci_bundle)
    assert "/" not in status_txt
    assert "chưa tính chiều cao trụ phục hình (abutment) và mô mềm" in status_txt
    for line in status_txt.splitlines():
        validate_clean_identifier(
            line,
            field_name="real_status_line",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
