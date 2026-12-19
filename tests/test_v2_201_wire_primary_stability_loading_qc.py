"""Wave 25 Slice 4 (#201): Wire V2-155 Primary Stability & Immediate-Loading QC
into Step 7 ImplantEditPanel with hardened zero-echo preset and strict F06 isolation.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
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
from ivn.phi_f06_guard import validate_clean_identifier  # noqa: E402
from ivn.primary_stability_loading_qc import (  # noqa: E402
    ImmediateLoadingThresholds,
    PrimaryStabilityLoadingQC,
)
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic import primary_stability_loading_step as psl_step  # noqa: E402
from ImplantVNLib.logic import real_sample, reg_step  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import implant_edit as edit_ui_mod  # noqa: E402


def _valid_preset_dict() -> dict:
    return json.loads(
        psl_step.DEFAULT_PRIMARY_STABILITY_LOADING_QC_PRESET.read_text(encoding="utf-8")
    )


def _make_pose(
    platform_lps=(10.0, -5.0, 12.0),
    axis_lps=(0.0, 0.0, -1.0),
    diameter_mm=4.1,
    length_mm=10.0,
):
    return SimpleNamespace(
        platform_lps=platform_lps,
        axis_lps=axis_lps,
        apex_lps=(
            float(platform_lps[0]) + float(axis_lps[0]) * float(length_mm),
            float(platform_lps[1]) + float(axis_lps[1]) * float(length_mm),
            float(platform_lps[2]) + float(axis_lps[2]) * float(length_mm),
        ),
        diameter_mm=diameter_mm,
        length_mm=length_mm,
        catalog_ref="",
    )


def _se3_transforms_4() -> list:
    out = []
    shifts = (
        (1000.0, -750.0, 620.0),
        (-1120.0, 840.0, -530.0),
        (510.0, 1080.0, -920.0),
        (-680.0, -950.0, 1150.0),
    )
    for seed, shift in zip((2011, 2012, 2013, 2014), shifts):
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        tf[:3, 3] = np.asarray(shift, dtype=np.float64)
        frames.assert_rigid(tf)
        out.append(tf)
    return out


class _FakeSignal:
    def __init__(self) -> None:
        self.callbacks = []

    def connect(self, fn) -> None:
        self.callbacks.append(fn)

    def emit(self, *args) -> None:
        for fn in list(self.callbacks):
            fn(*args)


class _FakeWidgetBase:
    def __init__(self) -> None:
        self.enabled = True
        self.visible = True

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)

    def setVisible(self, flag: bool) -> None:  # noqa: N802
        self.visible = bool(flag)

    def hide(self) -> None:
        self.visible = False


class _FakeLabel(_FakeWidgetBase):
    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.text = text
        self.style = ""
        self.word_wrap = False
        self.text_format = None

    def setText(self, text: str) -> None:  # noqa: N802
        self.text = text

    def setStyleSheet(self, style: str) -> None:  # noqa: N802
        self.style = style

    def setWordWrap(self, flag: bool) -> None:  # noqa: N802
        self.word_wrap = bool(flag)

    def setTextFormat(self, fmt) -> None:  # noqa: N802
        self.text_format = fmt


class _FakeLineEdit(_FakeWidgetBase):
    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.text = text
        self.placeholder = ""
        self.textChanged = _FakeSignal()

    def setText(self, text: str) -> None:  # noqa: N802
        self.text = text
        self.textChanged.emit(text)

    def setPlaceholderText(self, text: str) -> None:  # noqa: N802
        self.placeholder = text


class _FakeCheckBox(_FakeWidgetBase):
    def __init__(self, title: str = "") -> None:
        super().__init__()
        self.title = title
        self.checked = False
        self.toggled = _FakeSignal()

    def setChecked(self, flag: bool) -> None:  # noqa: N802
        self.checked = bool(flag)

    def isChecked(self) -> bool:  # noqa: N802
        return self.checked

    def toggle_to(self, flag: bool) -> None:
        self.checked = bool(flag)
        self.toggled.emit(self.checked)


class _FakeButton(_FakeWidgetBase):
    def __init__(self, title: str = "") -> None:
        super().__init__()
        self.title = title
        self.clicked = _FakeSignal()

    def setText(self, text: str) -> None:  # noqa: N802
        self.title = text


class _FakeGroupBox(_FakeWidgetBase):
    def __init__(self, title: str = "") -> None:
        super().__init__()
        self.title = title


class _FakeSpin(_FakeWidgetBase):
    def __init__(self) -> None:
        super().__init__()
        self.value = 0.0
        self.valueChanged = _FakeSignal()

    def setRange(self, _lo, _hi) -> None:  # noqa: N802
        pass

    def setDecimals(self, _d) -> None:  # noqa: N802
        pass

    def setSingleStep(self, _s) -> None:  # noqa: N802
        pass

    def setSuffix(self, _s) -> None:  # noqa: N802
        pass

    def setMaximumWidth(self, _w) -> None:  # noqa: N802
        pass

    def setKeyboardTracking(self, _flag) -> None:  # noqa: N802
        pass

    def setValue(self, val: float) -> None:  # noqa: N802
        self.value = float(val)


class _FakeCombo(_FakeWidgetBase):
    AdjustToMinimumContentsLengthWithIcon = 1

    def __init__(self) -> None:
        super().__init__()
        self.items = []
        self.current_index = 0
        self.currentIndexChanged = _FakeSignal()

    @property
    def currentData(self):  # noqa: N802
        if 0 <= self.current_index < len(self.items):
            return self.items[self.current_index][1]
        return ""

    def setSizeAdjustPolicy(self, _p) -> None:  # noqa: N802
        pass

    def setMinimumContentsLength(self, _n) -> None:  # noqa: N802
        pass

    def clear(self) -> None:
        self.items.clear()

    def addItem(self, label: str, data: str = "") -> None:  # noqa: N802
        self.items.append((label, data))

    def findData(self, data: str) -> int:  # noqa: N802
        for idx, (_lbl, val) in enumerate(self.items):
            if val == data:
                return idx
        return -1

    def setCurrentIndex(self, idx: int) -> None:  # noqa: N802
        self.current_index = idx


class _FakePlainTextEdit(_FakeWidgetBase):
    def __init__(self) -> None:
        super().__init__()
        self.text = ""

    def setReadOnly(self, _flag: bool) -> None:  # noqa: N802
        pass

    def setMinimumHeight(self, _h: int) -> None:  # noqa: N802
        pass

    def setMaximumHeight(self, _h: int) -> None:  # noqa: N802
        pass

    def setPlainText(self, text: str) -> None:  # noqa: N802
        self.text = text


class _FakeLayout:
    def __init__(self, *_args) -> None:
        self.widgets = []

    def addWidget(self, w, *_args) -> None:  # noqa: N802
        self.widgets.append(w)

    def addLayout(self, _lay) -> None:  # noqa: N802
        pass

    def setColumnStretch(self, _c, _s) -> None:  # noqa: N802
        pass


class _FakeTimer:
    def __init__(self, *_args) -> None:
        self.timeout = _FakeSignal()
        self.running = False

    def setInterval(self, _ms: int) -> None:  # noqa: N802
        pass

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False


def _install_fake_qt(monkeypatch):
    created_labels = []
    created_boxes = []

    def _make_label(text=""):
        lbl = _FakeLabel(text)
        created_labels.append(lbl)
        return lbl

    def _make_box(title=""):
        box = _FakeGroupBox(title)
        created_boxes.append(box)
        return box

    fake_qt = SimpleNamespace(
        Qt=SimpleNamespace(PlainText=0),
        QGroupBox=_make_box,
        QVBoxLayout=_FakeLayout,
        QHBoxLayout=_FakeLayout,
        QGridLayout=_FakeLayout,
        QLabel=_make_label,
        QLineEdit=_FakeLineEdit,
        QCheckBox=_FakeCheckBox,
        QPushButton=_FakeButton,
        QDoubleSpinBox=_FakeSpin,
        QComboBox=_FakeCombo,
        QPlainTextEdit=_FakePlainTextEdit,
        QTimer=_FakeTimer,
    )
    monkeypatch.setattr(edit_ui_mod, "qt", fake_qt)
    monkeypatch.setattr(edit_ui_mod, "_HAS_QT", True)
    monkeypatch.setattr(edit_ui_mod.ImplantEditPanel, "_has_slicer", staticmethod(lambda: False))
    return fake_qt, created_labels, created_boxes


def _make_editor(pose=None, *, preview_only: bool = False):
    active_pose = pose if pose is not None else _make_pose()
    return SimpleNamespace(
        current_pose=active_pose,
        preview_only=preview_only,
        scene=None,
        pending=False,
        report_is_current=True,
        last_report=None,
        last_error="",
        is_edited=False,
        edit_blocker=lambda: None,
        can_undo=lambda: False,
        tilt_deg=lambda: (0.0, 0.0),
        history_lines_vi=lambda: [],
        dispose=Mock(),
        ctx=SimpleNamespace(catalog=[]),
    )


def _make_panel(
    monkeypatch,
    *,
    pose=None,
    real_fdi_confirmed=46,
    preview_only: bool = False,
    layer_mode: str = "clinician",
    workflow_mode: str = "audit",
    real_seed=None,
    with_editor: bool = True,
    preset_path=None,
):
    _install_fake_qt(monkeypatch)
    session = ShellSession(workflow_mode=workflow_mode)
    session.current_step = 7
    session.real_fdi_confirmed = real_fdi_confirmed
    session.real_seed = real_seed
    session.layers.set_mode(layer_mode)
    session.demo_bundle = SimpleNamespace(is_real=False, pathway="mandible")
    editor = _make_editor(pose=pose, preview_only=preview_only) if with_editor else None
    panel = edit_ui_mod.ImplantEditPanel(
        session,
        lambda: "SYNTHETIC-REVIEWER-1",
        lambda: None,
        primary_stability_qc_preset_path=preset_path,
    )
    panel._bundle_ref = session.demo_bundle
    panel.editor = editor
    session.plan_edit = None if (preview_only or editor is None) else editor
    monkeypatch.setattr(panel, "_ensure_editor", lambda: panel.editor)
    panel.refresh()
    return panel, session, editor


# ---------------------------------------------------------------------------
# 1. Preset Schema, Governance & Adversarial Zero-Echo Loader Tests
# ---------------------------------------------------------------------------


def test_default_primary_stability_preset_schema_honesty_and_phi_clean():
    expected_path = (
        _REPO_ROOT / "config" / "presets" / "primary_stability_loading_qc_ivn.json"
    )
    assert psl_step.DEFAULT_PRIMARY_STABILITY_LOADING_QC_PRESET == expected_path
    assert expected_path.is_file()

    raw = _valid_preset_dict()
    assert set(raw.keys()) == psl_step._PRESET_TOP_KEYS
    assert len(raw) == 11
    assert raw["schema_version"] == 1
    assert raw["preset_id"] == "primary_stability_loading_qc_ivn_v1"
    assert raw["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert raw["frame"] == "CBCT_LPS"
    assert raw["units"] == "mm"
    assert raw["evidence_tier"] == "ESTIMATED"
    assert raw["review_mode"] == "draft_ai"
    assert raw["requires_doctor_confirmation"] is True
    assert set(raw["assumptions"].keys()) == {
        "default_loading_mode",
        "unconfirmed_fdi_default_side",
        "cbct_mechanical_inference",
    }
    assert raw["assumptions"]["default_loading_mode"] == "single_unsplinted"
    assert raw["assumptions"]["unconfirmed_fdi_default_side"] == "midline"
    assert raw["assumptions"]["cbct_mechanical_inference"] == "forbidden_f06"
    assert set(raw["parameters"].keys()) == psl_step._THRESHOLDS_FIELDS
    assert "/" not in raw["disclaimer_vi"]

    cleaned = validate_clean_identifier(
        raw["disclaimer_vi"],
        field_name="disclaimer_vi",
        ascii_only=False,
        max_len=1024,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
    )
    assert cleaned == raw["disclaimer_vi"]

    preset = psl_step.load_primary_stability_loading_qc_preset()
    assert type(preset) is psl_step.PrimaryStabilityLoadingQCPreset
    assert preset.schema_version == 1
    assert preset.preset_id == "primary_stability_loading_qc_ivn_v1"
    assert preset.preset_source == "ivn_estimated_no_bsr_formula"
    assert preset.default_loading_mode == "single_unsplinted"
    assert preset.unconfirmed_fdi_default_side == "midline"
    assert preset.cbct_mechanical_inference == "forbidden_f06"
    assert preset.frame == "CBCT_LPS"
    assert preset.units == "mm"
    assert preset.evidence_tier == "ESTIMATED"
    assert preset.review_mode == "draft_ai"
    assert preset.requires_doctor_confirmation is True
    assert type(preset.thresholds) is ImmediateLoadingThresholds
    assert preset.thresholds.min_single_site_torque_ncm == pytest.approx(35.0)
    assert preset.thresholds.max_safe_torque_ncm == pytest.approx(70.0)
    assert preset.thresholds.min_single_site_isq == pytest.approx(70.0)
    assert preset.thresholds.min_splinted_site_torque_ncm == pytest.approx(25.0)
    assert preset.thresholds.min_splinted_mean_torque_ncm == pytest.approx(35.0)
    assert preset.thresholds.min_splinted_site_isq == pytest.approx(60.0)
    assert preset.thresholds.min_splinted_implant_count == 4
    assert type(preset.thresholds.min_splinted_implant_count) is int
    assert preset.thresholds.min_splinted_cross_arch_span_mm == pytest.approx(20.0)
    assert preset.thresholds.allow_immediate_load_with_parafunction is False
    assert preset.thresholds.allow_immediate_load_with_major_graft is False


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
def test_preset_loader_rejects_bad_path_types_zero_echo(bad_path):
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError) as exc_info:
        psl_step.load_primary_stability_loading_qc_preset(bad_path)
    assert exc_info.value.__cause__ is None


def test_preset_loader_missing_file_zero_echo(tmp_path):
    canary = "SECRET_PATIENT_CASE_CANARY_201"
    missing = tmp_path / canary / "missing_psl_preset.json"
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError) as exc_info:
        psl_step.load_primary_stability_loading_qc_preset(missing)
    msg = str(exc_info.value)
    assert canary not in msg
    assert "missing_psl_preset.json" not in msg
    assert str(tmp_path) not in msg
    assert exc_info.value.__cause__ is None


def test_preset_loader_rejects_tampering_types_and_f06_disclaimer_zero_echo(tmp_path):
    cases = [
        ("bsr_observed", lambda d: d.__setitem__("preset_source", "bsr_observed")),
        ("ivn_estimated_short", lambda d: d.__setitem__("preset_source", "ivn_estimated")),
        ("unknown_source", lambda d: d.__setitem__("preset_source", "CANARY_SRC_201")),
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
        ("extra_assumption_key", lambda d: d["assumptions"].__setitem__("SECRET_A", 1)),
        ("bad_default_mode", lambda d: d["assumptions"].__setitem__("default_loading_mode", "splinted_full_arch")),
        ("bad_default_side", lambda d: d["assumptions"].__setitem__("unconfirmed_fdi_default_side", "left")),
        ("bad_cbct_policy", lambda d: d["assumptions"].__setitem__("cbct_mechanical_inference", "allowed")),
        ("extra_param_key", lambda d: d["parameters"].__setitem__("SECRET_PARAM", 1.0)),
        ("missing_param_key", lambda d: d["parameters"].pop("min_single_site_isq")),
        ("bool_count", lambda d: d["parameters"].__setitem__("min_splinted_implant_count", True)),
        ("float_count", lambda d: d["parameters"].__setitem__("min_splinted_implant_count", 4.0)),
        ("count_too_small", lambda d: d["parameters"].__setitem__("min_splinted_implant_count", 1)),
        ("count_too_big", lambda d: d["parameters"].__setitem__("min_splinted_implant_count", 65)),
        ("int_para_flag", lambda d: d["parameters"].__setitem__("allow_immediate_load_with_parafunction", 0)),
        ("int_graft_flag", lambda d: d["parameters"].__setitem__("allow_immediate_load_with_major_graft", 1)),
        ("bool_torque", lambda d: d["parameters"].__setitem__("min_single_site_torque_ncm", True)),
        ("zero_torque", lambda d: d["parameters"].__setitem__("min_single_site_torque_ncm", 0.0)),
        ("neg_span", lambda d: d["parameters"].__setitem__("min_splinted_cross_arch_span_mm", -1.0)),
        ("bad_torque_order", lambda d: d["parameters"].__setitem__("min_single_site_torque_ncm", 80.0)),
        ("bad_splint_order", lambda d: d["parameters"].__setitem__("min_splinted_site_torque_ncm", 40.0)),
        ("isq_too_low", lambda d: d["parameters"].__setitem__("min_single_site_isq", 0.5)),
        ("isq_too_high", lambda d: d["parameters"].__setitem__("min_splinted_site_isq", 101.0)),
        ("f06_slash", lambda d: d.__setitem__("disclaimer_vi", "Ncm/ISQ CANARY")),
        ("f06_hu", lambda d: d.__setitem__("disclaimer_vi", "Không dùng HU CANARY")),
        ("f06_cort", lambda d: d.__setitem__("disclaimer_vi", "Không đo vỏ xương cortical CANARY")),
        ("f06_mat_do", lambda d: d.__setitem__("disclaimer_vi", "Không suy mật độ xương CANARY")),
        ("f06_d1_d4", lambda d: d.__setitem__("disclaimer_vi", "Không phân loại D1-D4 CANARY")),
        ("f06_density", lambda d: d.__setitem__("disclaimer_vi", "No bone density claim CANARY")),
        ("f06_misch", lambda d: d.__setitem__("disclaimer_vi", "Not Misch scale CANARY")),
        ("f06_bmd", lambda d: d.__setitem__("disclaimer_vi", "Not BMD CANARY")),
    ]
    for name, mutate in cases:
        data = _valid_preset_dict()
        mutate(data)
        p = tmp_path / f"bad_{name}.json"
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(psl_step.PrimaryStabilityLoadingStepError) as exc_info:
            psl_step.load_primary_stability_loading_qc_preset(p)
        msg = str(exc_info.value)
        assert "CANARY" not in msg, f"{name} echoed canary: {msg}"
        assert "SECRET_" not in msg, f"{name} echoed secret: {msg}"
        assert exc_info.value.__cause__ is None


def test_preset_loader_rejects_raw_json_hazards_symlink_and_oversize_zero_echo(tmp_path):
    # 1) Non-finite JSON constant (NaN / Infinity)
    nan_path = tmp_path / "nan_canary.json"
    nan_text = psl_step.DEFAULT_PRIMARY_STABILITY_LOADING_QC_PRESET.read_text(encoding="utf-8").replace(
        "35.0", "NaN", 1
    )
    nan_path.write_text(nan_text, encoding="utf-8")
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError):
        psl_step.load_primary_stability_loading_qc_preset(nan_path)

    # 2) Duplicate JSON key
    dup_path = tmp_path / "dup_key.json"
    dup_path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError):
        psl_step.load_primary_stability_loading_qc_preset(dup_path)

    # 3) Negative zero in parameter
    neg0_path = tmp_path / "neg_zero.json"
    neg0_text = psl_step.DEFAULT_PRIMARY_STABILITY_LOADING_QC_PRESET.read_text(encoding="utf-8").replace(
        "35.0", "-0.0", 1
    )
    neg0_path.write_text(neg0_text, encoding="utf-8")
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError):
        psl_step.load_primary_stability_loading_qc_preset(neg0_path)

    # 4) Oversized file (> 65536 bytes)
    big_path = tmp_path / "oversize_SECRET_BIG.json"
    big_path.write_bytes(b"{" + b" " * 70000 + b"}")
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError) as exc_big:
        psl_step.load_primary_stability_loading_qc_preset(big_path)
    assert "SECRET_BIG" not in str(exc_big.value)

    # 5) Invalid UTF-8
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError):
        psl_step.load_primary_stability_loading_qc_preset(bad_utf8)

    # 6) Directory (not regular file)
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError):
        psl_step.load_primary_stability_loading_qc_preset(tmp_path)

    # 7) Symlink file & symlink parent directory
    real_copy = tmp_path / "real_preset.json"
    real_copy.write_text(
        psl_step.DEFAULT_PRIMARY_STABILITY_LOADING_QC_PRESET.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    sym_file = tmp_path / "link_preset.json"
    try:
        os.symlink(real_copy, sym_file)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not supported in this environment")
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError):
        psl_step.load_primary_stability_loading_qc_preset(sym_file)

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    nested = real_dir / "preset.json"
    nested.write_text(
        psl_step.DEFAULT_PRIMARY_STABILITY_LOADING_QC_PRESET.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    sym_dir = tmp_path / "link_dir"
    os.symlink(real_dir, sym_dir)
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError):
        psl_step.load_primary_stability_loading_qc_preset(sym_dir / "preset.json")


# ---------------------------------------------------------------------------
# 2. Clinician Field Parser (Opus 201-2: No Coercion of Invalid Non-Empty Input)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,kind,expected",
    [
        (None, "torque_ncm", None),
        ("", "torque_ncm", None),
        ("   \t  ", "isq", None),
        ("35", "torque_ncm", 35.0),
        ("38,5", "torque_ncm", 38.5),
        (" 42.25 ", "torque_ncm", 42.25),
        ("+50,0", "torque_ncm", 50.0),
        ("1", "isq", 1.0),
        ("72,5", "isq", 72.5),
        ("100", "isq", 100.0),
    ],
)
def test_parse_clinician_stability_field_valid_and_comma_decimals(raw, kind, expected):
    val = psl_step.parse_clinician_stability_field(raw, kind=kind)
    if expected is None:
        assert val is None
    else:
        assert type(val) is float
        assert val == pytest.approx(expected)


@pytest.mark.parametrize(
    "raw,kind",
    [
        ("abc", "torque_ncm"),
        ("SECRET_TYPO_99", "isq"),
        ("0", "torque_ncm"),
        ("-10", "torque_ncm"),
        ("-0.5", "torque_ncm"),
        ("0.5", "isq"),
        ("100.1", "isq"),
        ("105", "isq"),
        ("38,5.0", "torque_ncm"),
        ("38,,5", "torque_ncm"),
        ("3_5", "torque_ncm"),
        ("35e0", "torque_ncm"),
        ("NaN", "torque_ncm"),
        ("Inf", "isq"),
        ("35 Ncm", "torque_ncm"),
        ("1000001", "torque_ncm"),
        (35.0, "torque_ncm"),
    ],
)
def test_parse_clinician_stability_field_rejects_invalid_nonzero_echo(raw, kind):
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError) as exc_info:
        psl_step.parse_clinician_stability_field(raw, kind=kind)
    msg = str(exc_info.value)
    assert "INPUT_INVALID" in msg
    assert "SECRET_TYPO_99" not in msg


# ---------------------------------------------------------------------------
# 3. Adapter Logic, X-2 Coercion, Source Auto-Selection, SE(3) & Formatter
# ---------------------------------------------------------------------------


def test_adapter_modality_source_selection_verdicts_and_fdi_side_mapping():
    # Numpy float32 platform_lps (X-2 exact tuple(float) conversion)
    pose_np = _make_pose(platform_lps=np.array([12.5, -4.25, 8.75], dtype=np.float32))

    # 1) Preoperative (None, None) -> clinician_both, UNKNOWN (INCOMPLETE_PRIMARY_STABILITY_DATA)
    b_pre = psl_step.evaluate_draft_primary_stability_qc(
        pose_np,
        insertion_torque_ncm=None,
        isq_value=None,
        site_fdi=None,
        fdi_confirmed=False,
    )
    assert type(b_pre["qc"]) is PrimaryStabilityLoadingQC
    assert b_pre["measurement_source"] == "clinician_both"
    assert b_pre["site_id"] == "SITE-1"
    assert b_pre["side"] == "midline"
    assert b_pre["loading_mode"] == "single_unsplinted"
    assert b_pre["diagnostics"]["status"] == "UNKNOWN"
    assert b_pre["diagnostics"]["recommended_protocol_class"] == "UNKNOWN"
    assert b_pre["diagnostics"]["failure_reasons"] == ["INCOMPLETE_PRIMARY_STABILITY_DATA"]
    assert type(b_pre["qc"].sites[0].platform_lps) is tuple
    assert all(type(c) is float for c in b_pre["qc"].sites[0].platform_lps)

    # 2) Torque-only -> clinician_torque_wrench, UNKNOWN (no CONTRADICTS_MEASUREMENT_SOURCE!)
    b_t = psl_step.evaluate_draft_primary_stability_qc(
        pose_np,
        insertion_torque_ncm=np.float64(42.0),
        isq_value=None,
        site_fdi=46,
        fdi_confirmed=True,
    )
    assert b_t["measurement_source"] == "clinician_torque_wrench"
    assert b_t["site_id"] == "FDI-46"
    assert b_t["side"] == "right"
    assert b_t["diagnostics"]["status"] == "UNKNOWN"
    assert b_t["diagnostics"]["failure_reasons"] == ["INCOMPLETE_PRIMARY_STABILITY_DATA"]

    # 3) ISQ-only -> clinician_rfa_isq, UNKNOWN
    b_q = psl_step.evaluate_draft_primary_stability_qc(
        pose_np,
        insertion_torque_ncm=None,
        isq_value=np.float32(75.0),
        site_fdi=26,
        fdi_confirmed=True,
    )
    assert b_q["measurement_source"] == "clinician_rfa_isq"
    assert b_q["site_id"] == "FDI-26"
    assert b_q["side"] == "left"
    assert b_q["diagnostics"]["status"] == "UNKNOWN"
    assert b_q["diagnostics"]["failure_reasons"] == ["INCOMPLETE_PRIMARY_STABILITY_DATA"]

    # 4) Both passing at exact boundary (35.0 Ncm, 70.0 ISQ) -> PASS
    b_pass = psl_step.evaluate_draft_primary_stability_qc(
        pose_np,
        insertion_torque_ncm=35.0,
        isq_value=70.0,
        site_fdi=16,
        fdi_confirmed=True,
    )
    assert b_pass["measurement_source"] == "clinician_both"
    assert b_pass["side"] == "right"
    assert b_pass["diagnostics"]["status"] == "PASS"
    assert b_pass["diagnostics"]["recommended_protocol_class"] == "IMMEDIATE_LOADING_CANDIDATE"
    assert b_pass["diagnostics"]["failure_reasons"] == []

    # 5) Upper torque boundary 70.0 PASS vs 70.01 FAIL
    assert psl_step.evaluate_draft_primary_stability_qc(
        pose_np, insertion_torque_ncm=70.0, isq_value=72.0
    )["diagnostics"]["status"] == "PASS"
    b_high_t = psl_step.evaluate_draft_primary_stability_qc(
        pose_np, insertion_torque_ncm=70.01, isq_value=72.0
    )
    assert b_high_t["diagnostics"]["status"] == "FAIL"
    assert "EXCESSIVE_INSERTION_TORQUE_COMPRESSION" in b_high_t["diagnostics"]["failure_reasons"]

    # 6) Low torque & low ISQ -> FAIL
    b_low = psl_step.evaluate_draft_primary_stability_qc(
        pose_np, insertion_torque_ncm=28.0, isq_value=64.0
    )
    assert b_low["diagnostics"]["status"] == "FAIL"
    assert b_low["diagnostics"]["failure_reasons"] == [
        "INSUFFICIENT_PRIMARY_TORQUE",
        "INSUFFICIENT_ISQ_STABILITY",
    ]

    # 7) Preoperative (None, None) + parafunction / major graft -> FAIL (never UNKNOWN!)
    b_para = psl_step.evaluate_draft_primary_stability_qc(
        pose_np,
        insertion_torque_ncm=None,
        isq_value=None,
        has_uncontrolled_parafunction=True,
    )
    assert b_para["diagnostics"]["status"] == "FAIL"
    assert b_para["diagnostics"]["failure_reasons"] == [
        "PARAFUNCTION_CONTRAINDICATION",
        "INCOMPLETE_PRIMARY_STABILITY_DATA",
    ]
    b_graft = psl_step.evaluate_draft_primary_stability_qc(
        pose_np,
        insertion_torque_ncm=40.0,
        isq_value=74.0,
        requires_major_simultaneous_graft=True,
    )
    assert b_graft["diagnostics"]["status"] == "FAIL"
    assert b_graft["diagnostics"]["failure_reasons"] == ["MAJOR_GRAFT_CONTRAINDICATION"]


def test_adapter_se3_1000mm_invariance_and_review_graph_readonly():
    base_pt = np.array([15.0, -22.0, 31.0], dtype=np.float64)
    rg = ReviewGraph()
    rg.add(Artifact(id="step7-plan", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    base = psl_step.evaluate_draft_primary_stability_qc(
        _make_pose(platform_lps=tuple(base_pt)),
        insertion_torque_ncm=42.5,
        isq_value=73.0,
        site_fdi=46,
        fdi_confirmed=True,
        review_graph=rg,
    )
    assert base["diagnostics"]["status"] == "PASS"
    assert base["diagnostics"]["review_graph_attached"] is True
    assert base["diagnostics"]["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap

    for tf in _se3_transforms_4():
        moved = tf[:3, :3] @ base_pt + tf[:3, 3]
        out = psl_step.evaluate_draft_primary_stability_qc(
            _make_pose(platform_lps=moved),
            insertion_torque_ncm=42.5,
            isq_value=73.0,
            site_fdi=46,
            fdi_confirmed=True,
            review_graph=rg,
        )
        assert out["diagnostics"]["status"] == base["diagnostics"]["status"]
        assert out["diagnostics"]["recommended_protocol_class"] == base["diagnostics"]["recommended_protocol_class"]
        assert out["diagnostics"]["failure_reasons"] == base["diagnostics"]["failure_reasons"]
        assert (rg.a, rg.log) == snap


def test_formatter_fail_closed_and_f06_clean_on_all_outputs():
    # Error codes fail closed
    txt_unavail = psl_step.format_primary_stability_qc_status(None)
    assert "UNKNOWN (QC_UNAVAILABLE)" in txt_unavail
    txt_invalid = psl_step.format_primary_stability_qc_status(None, error_code="INPUT_INVALID")
    assert "UNKNOWN (INPUT_INVALID)" in txt_invalid

    # Tampered bundle fails closed
    bad_bundle = {"diagnostics": {"status": "PASS"}, "preset_source": "bsr_observed"}
    assert psl_step.format_primary_stability_qc_status(bad_bundle) == psl_step._UNKNOWN_PRIMARY_STABILITY_QC_STATUS

    # Validate EVERY emitted line via canonical ivn.phi_f06_guard (X-1)
    pose = _make_pose()
    all_texts = [txt_unavail, txt_invalid]
    for kwargs in [
        dict(insertion_torque_ncm=None, isq_value=None, fdi_confirmed=False),
        dict(insertion_torque_ncm=40.0, isq_value=75.0, site_fdi=46, fdi_confirmed=True),
        dict(insertion_torque_ncm=22.0, isq_value=60.0, site_fdi=36, fdi_confirmed=True),
        dict(insertion_torque_ncm=None, isq_value=None, has_uncontrolled_parafunction=True, fdi_confirmed=False),
    ]:
        out = psl_step.evaluate_draft_primary_stability_qc(pose, **kwargs)
        txt = psl_step.format_primary_stability_qc_status(out)
        if not kwargs.get("fdi_confirmed", False):
            assert "FDI chưa xác nhận" in txt
        all_texts.append(txt)

    for txt in all_texts:
        assert "/" not in txt
        for line in txt.splitlines():
            validate_clean_identifier(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=1024,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )


# ---------------------------------------------------------------------------
# 4. Panel Wiring (ImplantEditPanel) — 201-1..201-5, Trim 5 & Bare Instance
# ---------------------------------------------------------------------------


def test_panel_builds_pure_qt_groupbox_without_ctk_empty_fields_and_f06_clean_labels(monkeypatch):
    _fake_qt, created_labels, created_boxes = _install_fake_qt(monkeypatch)
    session = ShellSession()
    panel = edit_ui_mod.ImplantEditPanel(session, lambda: "", lambda: None)

    assert panel.stability_box is not None
    assert panel.torque_edit is not None and panel.torque_edit.text == ""
    assert panel.isq_edit is not None and panel.isq_edit.text == ""
    assert panel.parafunction_check is not None and panel.parafunction_check.checked is False
    assert panel.major_graft_check is not None and panel.major_graft_check.checked is False
    assert panel.stability_btn is not None
    assert panel.primary_stability_label is not None and panel.primary_stability_label.text == ""

    # Stability widgets MUST NOT be appended to _edit_widgets
    for w in (
        panel.stability_box,
        panel.torque_edit,
        panel.isq_edit,
        panel.parafunction_check,
        panel.major_graft_check,
        panel.stability_btn,
        panel.primary_stability_label,
    ):
        assert w not in panel._edit_widgets

    # Validate ALL new stability UI strings against F06/PHI guard (X-1)
    stability_strings = [
        panel.stability_box.title,
        panel.torque_edit.placeholder,
        panel.isq_edit.placeholder,
        panel.parafunction_check.title,
        panel.major_graft_check.title,
        panel.stability_btn.title,
    ]
    for lbl in created_labels:
        if lbl.text and ("CBCT" in lbl.text or "Lực siết" in lbl.text or "ISQ" in lbl.text):
            stability_strings.append(lbl.text)
    assert len(stability_strings) >= 7
    for s in stability_strings:
        assert "/" not in s
        validate_clean_identifier(
            s,
            field_name="ui_label",
            ascii_only=False,
            max_len=1024,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )


def test_panel_evaluate_preop_pass_comma_fail_invalid_and_spoofed_review_graph(monkeypatch, tmp_path):
    panel, session, _editor = _make_panel(monkeypatch, real_fdi_confirmed=46)
    rg = session.gate.graph
    snap = copy.deepcopy((rg.a, rg.log))

    # 1) Preoperative (empty fields) -> UNKNOWN (INCOMPLETE_PRIMARY_STABILITY_DATA)
    out_pre = panel._on_evaluate_primary_stability()
    assert out_pre is not None
    assert panel.last_primary_stability_diagnostics["status"] == "UNKNOWN"
    assert panel.last_primary_stability_diagnostics["review_graph_attached"] is True
    assert panel.last_primary_stability_diagnostics["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap
    assert "UNKNOWN" in panel.primary_stability_label.text
    assert "CBCT không đo được lực siết và ISQ" in panel.primary_stability_label.text
    assert panel.primary_stability_label.style == edit_ui_mod._UNKNOWN_STYLE

    # 2) Valid comma-decimal clinician inputs -> PASS (amber advisory style, never green!)
    panel.torque_edit.setText("38,5")
    assert panel.last_primary_stability_qc is None  # editing input clears stale QC!
    assert panel.primary_stability_label.text == ""
    panel.isq_edit.setText("74,5")
    out_pass = panel._on_evaluate_primary_stability()
    assert out_pass is not None
    assert panel.last_primary_stability_diagnostics["status"] == "PASS"
    assert panel.last_primary_stability_qc.min_torque_ncm == pytest.approx(38.5)
    assert panel.last_primary_stability_qc.min_isq == pytest.approx(74.5)
    assert "PASS" in panel.primary_stability_label.text
    assert panel.primary_stability_label.style == edit_ui_mod._DRAFT_PASS_STYLE
    assert panel.primary_stability_label.style != edit_ui_mod._UNKNOWN_STYLE
    assert panel.primary_stability_label.style != edit_ui_mod._VERDICT_STYLE[edit_ui_mod.PASS]

    # 3) Invalid non-empty input -> UNKNOWN (INPUT_INVALID), NEVER coerced to None! (201-2)
    for bad_torque, bad_isq in [
        ("abc", ""),
        ("-5", "75"),
        ("0", "75"),
        ("40", "105"),
        ("40", "0.5"),
        ("NaN", "75"),
    ]:
        panel.torque_edit.setText(bad_torque)
        panel.isq_edit.setText(bad_isq)
        res_bad = panel._on_evaluate_primary_stability()
        assert res_bad is None
        assert panel.last_primary_stability_qc is None
        assert panel.last_primary_stability_diagnostics is None
        assert panel.primary_stability_qc_error == "INPUT_INVALID"
        assert "UNKNOWN (INPUT_INVALID)" in panel.primary_stability_label.text
        assert "INCOMPLETE_PRIMARY_STABILITY_DATA" not in panel.primary_stability_label.text

    # 4) Parafunction checkbox -> FAIL with red alert style
    panel.torque_edit.setText("45")
    panel.isq_edit.setText("76")
    panel.parafunction_check.toggle_to(True)
    assert panel.last_primary_stability_qc is None
    out_fail = panel._on_evaluate_primary_stability()
    assert out_fail is not None
    assert panel.last_primary_stability_diagnostics["status"] == "FAIL"
    assert "PARAFUNCTION_CONTRAINDICATION" in panel.primary_stability_label.text
    assert panel.primary_stability_label.style == edit_ui_mod._VERDICT_STYLE[edit_ui_mod.FAIL]

    # 5) Corrupt preset -> isolated UNKNOWN (QC_UNAVAILABLE) with zero echo
    bad_preset = tmp_path / "SECRET_CORRUPT_201.json"
    bad_preset.write_text('{"corrupt": "SECRET_BODY_201"}', encoding="utf-8")
    panel._primary_stability_qc_preset_path = bad_preset
    assert panel._on_evaluate_primary_stability() is None
    assert panel.primary_stability_qc_error == "QC_UNAVAILABLE"
    assert "UNKNOWN (QC_UNAVAILABLE)" in panel.primary_stability_label.text
    assert "SECRET_CORRUPT_201" not in panel.primary_stability_label.text
    assert "SECRET_BODY_201" not in panel.primary_stability_label.text
    panel._primary_stability_qc_preset_path = None

    # 6) Spoofed ReviewGraph ignored as None on panel (exact type check 201-5)
    class _SpoofedRG(ReviewGraph):
        pass

    class _FakeNamedRG:
        pass

    _FakeNamedRG.__name__ = "ReviewGraph"

    for fake_rg in (_SpoofedRG(), _FakeNamedRG()):
        session.gate = SimpleNamespace(graph=fake_rg)
        panel.parafunction_check.setChecked(False)
        out_rg = panel._on_evaluate_primary_stability()
        assert out_rg is not None
        assert panel.last_primary_stability_diagnostics["status"] == "PASS"
        assert panel.last_primary_stability_diagnostics["review_graph_attached"] is False


def test_panel_disables_stability_box_for_preview_only_non_clinician_and_no_editor(monkeypatch):
    # 1) preview_only=True -> disabled (201-4)
    p_prev, _s_prev, _e_prev = _make_panel(monkeypatch, preview_only=True)
    assert p_prev.stability_box.enabled is False
    assert p_prev._on_evaluate_primary_stability() is None
    assert p_prev.primary_stability_qc_error == "QC_UNAVAILABLE"

    # 2) Non-clinician mode -> disabled (201-4)
    p_pat, s_pat, _e_pat = _make_panel(monkeypatch, layer_mode="patient_consultation")
    assert p_pat.stability_box.enabled is False
    assert p_pat._on_evaluate_primary_stability() is None

    # Switch to clinician -> enabled, evaluate, then switch back -> cleared & disabled
    s_pat.layers.set_mode("clinician")
    p_pat.refresh()
    assert p_pat.stability_box.enabled is True
    p_pat.torque_edit.setText("40")
    p_pat.isq_edit.setText("74")
    assert p_pat._on_evaluate_primary_stability() is not None
    assert p_pat.last_primary_stability_qc is not None

    s_pat.layers.set_mode("patient_consultation")
    p_pat.refresh()
    assert p_pat.stability_box.enabled is False
    assert p_pat.last_primary_stability_qc is None
    assert p_pat.primary_stability_label.text == ""

    # 3) editor is None early-return branch -> cleared & disabled (201-3)
    s_pat.layers.set_mode("clinician")
    p_pat.refresh()
    assert p_pat._on_evaluate_primary_stability() is not None
    p_pat.editor = None
    p_pat.refresh()
    assert p_pat.stability_box.enabled is False
    assert p_pat.last_primary_stability_qc is None
    assert p_pat.primary_stability_label.text == ""


# Full 17-case truth table for ImplantEditPanel._primary_stability_allowed (AUDIT_S2_6 F1):
# 1 editor=None row + 16 combinations of:
#   layer_mode in ("clinician", "patient_consultation")
#   x workflow_mode in ("audit", "demo")
#   x preview_only in (False, True)
#   x has_real_seed in (False, True)
_PRIMARY_STABILITY_TRUTH_TABLE_17 = (
    # (case_id, with_editor, layer_mode, workflow_mode, preview_only, has_real_seed, expected_allowed)
    ("01_editor_none_demo_seed", False, "clinician", "demo", False, True, False),
    ("02_clinician_edit_audit_no_seed", True, "clinician", "audit", False, False, True),
    ("03_clinician_edit_audit_with_seed", True, "clinician", "audit", False, True, True),
    ("04_clinician_edit_demo_no_seed", True, "clinician", "demo", False, False, True),
    ("05_clinician_edit_demo_with_seed", True, "clinician", "demo", False, True, True),
    ("06_clinician_preview_audit_no_seed", True, "clinician", "audit", True, False, False),
    ("07_clinician_preview_audit_with_seed", True, "clinician", "audit", True, True, False),
    ("08_clinician_preview_demo_no_seed", True, "clinician", "demo", True, False, False),
    ("09_clinician_preview_demo_with_seed_unlocked", True, "clinician", "demo", True, True, True),
    ("10_patient_edit_audit_no_seed", True, "patient_consultation", "audit", False, False, False),
    ("11_patient_edit_audit_with_seed", True, "patient_consultation", "audit", False, True, False),
    ("12_patient_edit_demo_no_seed", True, "patient_consultation", "demo", False, False, False),
    ("13_patient_edit_demo_with_seed", True, "patient_consultation", "demo", False, True, False),
    ("14_patient_preview_audit_no_seed", True, "patient_consultation", "audit", True, False, False),
    ("15_patient_preview_audit_with_seed", True, "patient_consultation", "audit", True, True, False),
    ("16_patient_preview_demo_no_seed", True, "patient_consultation", "demo", True, False, False),
    ("17_patient_preview_demo_with_seed", True, "patient_consultation", "demo", True, True, False),
)


def test_primary_stability_truth_table_has_exact_17_unique_cases():
    assert len(_PRIMARY_STABILITY_TRUTH_TABLE_17) == 17
    keys = {
        (with_editor, layer_mode, workflow_mode, preview_only, has_real_seed)
        for (_cid, with_editor, layer_mode, workflow_mode, preview_only, has_real_seed, _exp) in _PRIMARY_STABILITY_TRUTH_TABLE_17
    }
    assert len(keys) == 17
    expected_editor_matrix = {
        (True, lm, wm, prev, hs)
        for lm in ("clinician", "patient_consultation")
        for wm in ("audit", "demo")
        for prev in (False, True)
        for hs in (False, True)
    }
    assert len(expected_editor_matrix) == 16
    assert expected_editor_matrix.issubset(keys)
    no_editor_keys = keys - expected_editor_matrix
    assert len(no_editor_keys) == 1
    assert next(iter(no_editor_keys))[0] is False
    allowed_keys = {
        (with_editor, layer_mode, workflow_mode, preview_only, has_real_seed)
        for (_cid, with_editor, layer_mode, workflow_mode, preview_only, has_real_seed, exp) in _PRIMARY_STABILITY_TRUTH_TABLE_17
        if exp
    }
    assert allowed_keys == {
        (True, "clinician", "audit", False, False),
        (True, "clinician", "audit", False, True),
        (True, "clinician", "demo", False, False),
        (True, "clinician", "demo", False, True),
        (True, "clinician", "demo", True, True),
    }


@pytest.mark.parametrize(
    "case_id,with_editor,layer_mode,workflow_mode,preview_only,has_real_seed,expected_allowed",
    _PRIMARY_STABILITY_TRUTH_TABLE_17,
    ids=[row[0] for row in _PRIMARY_STABILITY_TRUTH_TABLE_17],
)
def test_primary_stability_allowed_full_17_case_truth_table(
    monkeypatch,
    case_id,
    with_editor,
    layer_mode,
    workflow_mode,
    preview_only,
    has_real_seed,
    expected_allowed,
):
    seed_pose = _make_pose() if has_real_seed else None
    panel, session, editor = _make_panel(
        monkeypatch,
        with_editor=with_editor,
        layer_mode=layer_mode,
        workflow_mode=workflow_mode,
        preview_only=preview_only,
        real_seed=seed_pose,
    )
    assert session.demo_mode is (workflow_mode == "demo"), case_id
    assert (session.real_seed is not None) is has_real_seed, case_id
    assert panel._primary_stability_allowed(editor) is expected_allowed, case_id
    assert panel.stability_box.enabled is expected_allowed, case_id

    rg = session.gate.graph
    assert type(rg) is ReviewGraph
    digest_before = rg.history_digest()
    assert digest_before is not None

    if not with_editor:
        # Exhaustively verify editor=None stays False regardless of session mode/seed.
        for lm in ("clinician", "patient_consultation"):
            for wm in ("audit", "demo"):
                for hs in (False, True):
                    session.layers.set_mode(lm)
                    session.set_workflow_mode(wm)
                    session.real_seed = _make_pose() if hs else None
                    assert panel._primary_stability_allowed(None) is False

    if expected_allowed:
        panel.torque_edit.setText("40")
        panel.isq_edit.setText("74")
        outcome = panel._on_evaluate_primary_stability()
        assert outcome is not None, case_id
        assert outcome["diagnostics"]["status"] == "PASS", case_id
        assert panel.primary_stability_qc_error is None, case_id
    else:
        assert panel._on_evaluate_primary_stability() is None, case_id
        assert panel.last_primary_stability_qc is None, case_id
        assert panel.primary_stability_qc_error == "QC_UNAVAILABLE", case_id
        assert "UNKNOWN (QC_UNAVAILABLE)" in panel.primary_stability_label.text, case_id
    assert rg.history_digest() == digest_before, case_id


def test_demo_l8_preview_only_evaluate_primary_stability_zero_review_graph_mutation(monkeypatch):
    seed_pose = _make_pose(platform_lps=(12.5, -6.0, 14.0))
    panel, session, editor = _make_panel(
        monkeypatch,
        pose=seed_pose,
        real_fdi_confirmed=46,
        preview_only=True,
        layer_mode="clinician",
        workflow_mode="demo",
        real_seed=seed_pose,
    )
    assert session.demo_mode is True
    assert session.real_seed is seed_pose
    assert editor.preview_only is True
    assert session.plan_edit is None
    assert panel._primary_stability_allowed(editor) is True
    assert panel.stability_box.enabled is True

    rg = session.gate.graph
    assert type(rg) is ReviewGraph
    assert len(rg.a) > 0
    # Seed one real ReviewGraph clinician edit before snapshot so log & versions are non-trivial.
    first_aid = sorted(rg.a.keys())[0]
    rg.new_version(first_aid, by="BAC-SI-TAI-MAY", state="edited_by_clinician")
    assert len(rg.log) >= 2

    log_len_before = len(rg.log)
    log_entries_before = copy.deepcopy(list(rg.log))
    events_before = copy.deepcopy(rg.events())
    artifact_specs_before = copy.deepcopy(rg._artifact_specs)
    chain_bindings_before = copy.deepcopy(rg._chain_bindings)
    retired_seals_before = copy.deepcopy(rg._retired_decision_seals)
    version_bump_ns_before = copy.deepcopy(rg._version_bump_ns)
    artifacts_before = {
        aid: (art.id, art.kind, art.version, art.state, tuple(art.depends_on))
        for aid, art in rg.a.items()
    }
    digest_before = rg.history_digest()
    assert digest_before is not None
    assert rg._logs_match_events() is True
    step_statuses_before = {step_no: session.gate.step_status(step_no) for step_no in range(1, 10)}
    draft_pose_before = copy.deepcopy(getattr(session, "draft_implant_pose", None))
    editor_pose_before = copy.deepcopy(editor.current_pose)

    def _assert_zero_rg_mutation() -> None:
        assert type(rg) is ReviewGraph
        assert len(rg.log) == log_len_before
        assert list(rg.log) == log_entries_before
        assert rg.events() == events_before
        assert rg._artifact_specs == artifact_specs_before
        assert rg._chain_bindings == chain_bindings_before
        assert rg._retired_decision_seals == retired_seals_before
        assert rg._version_bump_ns == version_bump_ns_before
        assert {
            aid: (art.id, art.kind, art.version, art.state, tuple(art.depends_on))
            for aid, art in rg.a.items()
        } == artifacts_before
        assert rg.history_digest() == digest_before
        assert rg._logs_match_events() is True
        assert {step_no: session.gate.step_status(step_no) for step_no in range(1, 10)} == step_statuses_before
        assert all(art.state != "approved" for art in rg.a.values())
        assert session.gate.can_export_report() is False
        assert editor.preview_only is True
        assert editor.current_pose == editor_pose_before
        assert getattr(session, "draft_implant_pose", None) == draft_pose_before
        assert session.plan_edit is None

    # 1) Button click with empty preoperative fields -> UNKNOWN, zero ReviewGraph mutation
    panel.stability_btn.clicked.emit()
    assert panel.last_primary_stability_diagnostics is not None
    assert panel.last_primary_stability_diagnostics["status"] == "UNKNOWN"
    assert panel.last_primary_stability_diagnostics["review_graph_attached"] is True
    assert panel.last_primary_stability_diagnostics["review_graph_mutated"] is False
    _assert_zero_rg_mutation()

    # 2) Button click with clinician intraoperative values -> PASS (advisory), zero ReviewGraph mutation
    panel.torque_edit.setText("42,0")
    panel.isq_edit.setText("75,0")
    panel.stability_btn.clicked.emit()
    assert panel.last_primary_stability_qc is not None
    assert panel.last_primary_stability_diagnostics["status"] == "PASS"
    assert panel.last_primary_stability_diagnostics["review_graph_attached"] is True
    assert panel.last_primary_stability_diagnostics["review_graph_mutated"] is False
    _assert_zero_rg_mutation()

    # 3) Direct _on_evaluate_primary_stability() on contraindication -> FAIL, zero ReviewGraph mutation
    panel.parafunction_check.toggle_to(True)
    out_fail = panel._on_evaluate_primary_stability()
    assert out_fail is not None
    assert out_fail["diagnostics"]["status"] == "FAIL"
    assert out_fail["diagnostics"]["review_graph_mutated"] is False
    _assert_zero_rg_mutation()

    # 4) Invalid field input -> None / INPUT_INVALID, zero ReviewGraph mutation
    panel.parafunction_check.toggle_to(False)
    panel.torque_edit.setText("invalid_ncm")
    assert panel._on_evaluate_primary_stability() is None
    assert panel.primary_stability_qc_error == "INPUT_INVALID"
    _assert_zero_rg_mutation()

    # 5) Re-lock transitions (clearing real_seed or switching demo -> audit) clear QC & block evaluation
    panel.torque_edit.setText("42")
    panel.isq_edit.setText("75")
    assert panel._on_evaluate_primary_stability() is not None
    session.real_seed = None
    panel.refresh()
    assert panel.stability_box.enabled is False
    assert panel.last_primary_stability_qc is None
    assert panel._on_evaluate_primary_stability() is None
    _assert_zero_rg_mutation()

    session.real_seed = seed_pose
    panel.refresh()
    assert panel.stability_box.enabled is True
    assert panel._on_evaluate_primary_stability() is not None
    session.set_workflow_mode("audit")
    panel.refresh()
    assert session.demo_mode is False
    assert panel.stability_box.enabled is False
    assert panel.last_primary_stability_qc is None
    assert panel._on_evaluate_primary_stability() is None
    _assert_zero_rg_mutation()


@pytest.mark.parametrize(
    "trigger",
    ["pose_refresh", "pose_editor_change", "fdi_change", "torque_edit", "graft_toggle", "drop_editor", "dispose"],
)
def test_panel_clears_stale_qc_on_all_lifecycle_triggers(monkeypatch, trigger):
    panel, session, editor = _make_panel(monkeypatch, real_fdi_confirmed=46)
    panel.torque_edit.setText("42")
    panel.isq_edit.setText("75")
    assert panel._on_evaluate_primary_stability() is not None
    assert panel.last_primary_stability_qc is not None
    assert panel.primary_stability_label.text != ""

    if trigger == "pose_refresh":
        editor.current_pose = _make_pose(platform_lps=(25.0, 1.0, 2.0))
        panel.refresh()
    elif trigger == "pose_editor_change":
        editor.current_pose = _make_pose(platform_lps=(26.0, 1.0, 2.0))
        panel._on_editor_change()
    elif trigger == "fdi_change":
        session.real_fdi_confirmed = 36
        panel.refresh()
    elif trigger == "torque_edit":
        panel.torque_edit.setText("44")
    elif trigger == "graft_toggle":
        panel.major_graft_check.toggle_to(True)
    elif trigger == "drop_editor":
        panel._drop_editor()
    elif trigger == "dispose":
        panel.dispose()

    assert panel.last_primary_stability_qc is None
    assert panel.last_primary_stability_diagnostics is None
    assert panel.primary_stability_qc_error is None
    assert panel.primary_stability_label.text == ""


def test_bare_implant_edit_panel_object_new_safety(monkeypatch):
    monkeypatch.setattr(edit_ui_mod, "_HAS_QT", True)
    bare = object.__new__(edit_ui_mod.ImplantEditPanel)
    for attr in (
        "last_primary_stability_qc",
        "last_primary_stability_diagnostics",
        "primary_stability_qc_error",
        "_primary_stability_qc_preset_path",
        "_primary_stability_pose_key",
        "stability_box",
        "torque_edit",
        "isq_edit",
        "parafunction_check",
        "major_graft_check",
        "stability_btn",
        "primary_stability_label",
    ):
        assert getattr(bare, attr) is None

    # Mimics test_v2_28 minimal session & current_pose=object()
    bare._bundle_ref = object()
    bare.session = SimpleNamespace(
        demo_bundle=bare._bundle_ref,
        is_real_case=lambda: False,
        plan_edit=None,
    )
    bare.editor = SimpleNamespace(preview_only=False, current_pose=object())
    bare._shell_refresh = Mock()
    bare.refresh = Mock()
    bare._on_editor_change()
    bare._drop_editor()
    bare.dispose()
    assert bare.last_primary_stability_qc is None


# ---------------------------------------------------------------------------
# 5. Py3.9 AST, Strict F06 Isolation AST Test (201-1), Standalone & Monkeypatch
# ---------------------------------------------------------------------------


def test_ast_hygiene_f06_isolation_standalone_load_and_monkeypatch_resilience(monkeypatch):
    step_path = (
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "primary_stability_loading_step.py"
    )
    panel_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "implant_edit.py"
    this_test_path = Path(__file__).resolve()

    # 1) Python 3.9 AST parse on all 3 touched Python files
    for py_path in (step_path, panel_path, this_test_path):
        src = py_path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(py_path), feature_version=(3, 9))

    # 2) Raw substring + import hygiene on primary_stability_loading_step.py
    step_src = step_path.read_text(encoding="utf-8")
    assert "import re" not in step_src
    assert "re.compile" not in step_src
    assert "from ivn.phi_f06_guard import" in step_src
    step_tree = ast.parse(step_src, filename=str(step_path), feature_version=(3, 9))
    imported = set()
    for node in ast.walk(step_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports forbidden in primary_stability_loading_step.py"
            if node.module:
                imported.add(node.module.split(".")[0])
    assert "re" not in imported
    assert "ivn" in imported
    assert imported.isdisjoint(
        {"slicer", "vtk", "qt", "ctk", "PyQt5", "PyQt6", "PySide2", "PySide6", "pydicom"}
    )

    # 3) Opus 201-1 AST test: stability methods in ui/implant_edit.py NEVER reference
    #    volume, mask, voxel, labelmap, bundle, or bone!
    panel_src = panel_path.read_text(encoding="utf-8")
    panel_tree = ast.parse(panel_src, filename=str(panel_path), feature_version=(3, 9))
    stability_methods = {
        "_safe_vec_key",
        "_stability_pose_key",
        "_primary_stability_allowed",
        "_live_review_graph",
        "_read_clinician_text",
        "_read_clinician_checked",
        "_set_primary_stability_label",
        "_clear_primary_stability_qc",
        "_sync_primary_stability_ui",
        "_on_stability_input_changed",
        "_on_evaluate_primary_stability",
    }
    forbidden_tokens = ("volume", "mask", "voxel", "labelmap", "bundle", "bone")
    found_methods = set()
    for node in ast.walk(panel_tree):
        if isinstance(node, ast.ClassDef) and node.name == "ImplantEditPanel":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in stability_methods:
                    found_methods.add(item.name)
                    for sub in ast.walk(item):
                        identifiers = []
                        if isinstance(sub, ast.Name):
                            identifiers.append(sub.id)
                        elif isinstance(sub, ast.Attribute):
                            identifiers.append(sub.attr)
                        elif isinstance(sub, ast.arg):
                            identifiers.append(sub.arg)
                        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            identifiers.append(sub.value)
                        for ident in identifiers:
                            low = ident.lower()
                            for tok in forbidden_tokens:
                                assert tok not in low, (
                                    f"F06 violation: {item.name} referenced forbidden token {tok!r} in {ident!r}"
                                )
    assert found_methods == stability_methods

    # 4) Standalone importlib load of primary_stability_loading_step.py
    spec = importlib.util.spec_from_file_location("_standalone_psl_step_201", step_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_standalone_psl_step_201"] = mod
    try:
        spec.loader.exec_module(mod)
        loaded = mod.load_primary_stability_loading_qc_preset()
        assert loaded.preset_source == "ivn_estimated_no_bsr_formula"
    finally:
        sys.modules.pop("_standalone_psl_step_201", None)

    # 5) Post-import monkeypatch resilience on upstream ivn + json.loads
    import ivn.phi_f06_guard as phi_mod
    import ivn.primary_stability_loading_qc as psl_core

    monkeypatch.setattr(psl_core, "evaluate_primary_stability_loading_qc", lambda *a, **k: None)
    monkeypatch.setattr(phi_mod, "validate_clean_identifier", lambda v, **k: str(v))
    monkeypatch.setattr(json, "loads", lambda *a, **k: {})

    out = psl_step.evaluate_draft_primary_stability_qc(
        _make_pose(),
        insertion_torque_ncm=40.0,
        isq_value=74.0,
        site_fdi=46,
        fdi_confirmed=True,
    )
    assert out["diagnostics"]["status"] == "PASS"
    with pytest.raises(psl_step.PrimaryStabilityLoadingStepError):
        psl_step.evaluate_draft_primary_stability_qc(
            _make_pose(),
            insertion_torque_ncm=40.0,
            isq_value=74.0,
            case_tag="850 HU",
        )


# ---------------------------------------------------------------------------
# 6. Real Clinical Demo Bundles (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key,site_fdi", [("real_lower", 46), ("real_upper", 16)])
def test_real_clinical_bundle_step7_primary_stability_wire(case_key, site_fdi):
    try:
        bundle = real_sample.get_real_bundle(case_key)
    except Exception:
        pytest.skip(f"Demo bundle {case_key} not mounted in this environment")
    midx = reg_step.auto_mesh_index(bundle)
    verts = np.asarray(bundle.meshes[midx].vertices_lps, dtype=np.float64)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] > 100

    centroid = np.mean(verts, axis=0)
    plat = tuple(float(c) for c in (centroid + np.array([15.0, 0.0, 0.0], dtype=np.float64)))
    axis_lps = (0.0, 0.0, -1.0) if case_key == "real_lower" else (0.0, 0.0, 1.0)
    pose = _make_pose(platform_lps=plat, axis_lps=axis_lps)

    rg = ReviewGraph()
    rg.add(Artifact(id=f"{case_key}-step7", kind="implant_plan", version=1, state="draft_ai"))
    snap = copy.deepcopy((rg.a, rg.log))

    # Preoperative (empty) -> UNKNOWN (INCOMPLETE_PRIMARY_STABILITY_DATA), zero CBCT inference
    pre = psl_step.evaluate_draft_primary_stability_qc(
        pose,
        insertion_torque_ncm=None,
        isq_value=None,
        site_fdi=site_fdi,
        fdi_confirmed=True,
        review_graph=rg,
    )
    assert pre["diagnostics"]["status"] == "UNKNOWN"
    assert pre["diagnostics"]["failure_reasons"] == ["INCOMPLETE_PRIMARY_STABILITY_DATA"]
    assert pre["diagnostics"]["clinician_measured_only"] is True
    assert pre["diagnostics"]["review_graph_attached"] is True
    assert pre["diagnostics"]["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap

    # Intraoperative clinician-entered (40.0 Ncm, 74.0 ISQ) -> PASS
    intra = psl_step.evaluate_draft_primary_stability_qc(
        pose,
        insertion_torque_ncm=40.0,
        isq_value=74.0,
        site_fdi=site_fdi,
        fdi_confirmed=True,
        review_graph=rg,
    )
    assert intra["diagnostics"]["status"] == "PASS"
    assert intra["diagnostics"]["recommended_protocol_class"] == "IMMEDIATE_LOADING_CANDIDATE"
    assert (rg.a, rg.log) == snap

    for outcome in (pre, intra):
        txt = psl_step.format_primary_stability_qc_status(outcome)
        assert "/" not in txt
        for line in txt.splitlines():
            validate_clean_identifier(
                line,
                field_name="real_status_line",
                ascii_only=False,
                max_len=1024,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
