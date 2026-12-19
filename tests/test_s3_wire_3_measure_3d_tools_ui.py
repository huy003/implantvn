"""Tests for S3-WIRE-3-MEASURE-3D-TOOLS-UI (DoD #9 wiring inside ResliceMeasurePanel)."""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Tuple

import numpy as np
import pytest

from ivn import frames
from ivn.canal import CanalPath
from ivn.clinical_measurements import (
    DEFAULT_APICAL_SAFETY_MARGIN_MM,
    DEFAULT_MIN_BONE_PLATE_MM,
    DEFAULT_SAFETY_MARGIN_MM,
    FRAME_ID,
    SCHEMA_VERSION,
    UNIT,
    AngleProtractorMeasurement,
    HazardDistanceProbe,
    LinearRulerMeasurement,
    MeasurementAnnotationSet,
    RidgeCrossSectionCaliper,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
_PANEL_PATH = _EXT_DIR / "ImplantVNLib" / "ui" / "reslice_measure_panel.py"
_DOCTOR = "BS-KIEM-TRA"

_F06_FORBIDDEN_RE = re.compile(
    r"(?<![A-Za-z])(?:hu|hounsfield|misch|lekholm|zarb)(?![A-Za-z])"
    r"|(?<![A-Za-z0-9])d[\s_-]?[1-5](?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _assert_no_f06(text: str, *, ctx: str = "") -> None:
    match = _F06_FORBIDDEN_RE.search(text)
    assert match is None, f"F06 forbidden term {match.group(0)!r} in {ctx}: {text!r}"


def _make_rigid_1000mm() -> np.ndarray:
    """Deterministic proper SE(3) matrix with ||t|| = 1000 mm."""
    theta = math.radians(37.0)
    phi = math.radians(-23.0)
    rz = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(phi), -math.sin(phi)],
            [0.0, math.sin(phi), math.cos(phi)],
        ],
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rz @ rx
    t_dir = np.array([0.6, -0.8, 0.0], dtype=np.float64)
    mat[:3, 3] = t_dir * 1000.0
    frames.assert_rigid(mat, name="s3_wire_3_test_se3")
    return mat


# ---------------------------------------------------------------------------
# Strict module-scoped sys.modules isolation (protects test_v2_222_doctor_qa_e2e)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ui_env() -> Iterator[SimpleNamespace]:
    saved_modules = dict(sys.modules)
    saved_path = list(sys.path)
    if str(_EXT_DIR) not in sys.path:
        sys.path.insert(0, str(_EXT_DIR))
    try:
        from ImplantVNLib.logic import implant_edit, reslice_measure_step, shell_logic
        from ImplantVNLib.ui import reslice_measure_panel

        yield SimpleNamespace(
            implant_edit=implant_edit,
            reslice_measure_step=reslice_measure_step,
            shell_logic=shell_logic,
            panel_mod=reslice_measure_panel,
        )
    finally:
        for mod_name in list(sys.modules.keys()):
            if mod_name not in saved_modules:
                if mod_name in {"qt", "slicer", "vtk", "ctk"} or mod_name.startswith("ImplantVNLib"):
                    sys.modules.pop(mod_name, None)
        for mod_name in ("qt", "slicer", "vtk", "ctk"):
            if mod_name in saved_modules:
                sys.modules[mod_name] = saved_modules[mod_name]
            else:
                sys.modules.pop(mod_name, None)
        sys.path[:] = saved_path


# ---------------------------------------------------------------------------
# Fake Qt doubles: PythonQt property-style AND PyQt method-style
# ---------------------------------------------------------------------------
class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Callable[..., Any]] = []

    def connect(self, cb: Callable[..., Any]) -> None:
        self._cbs.append(cb)

    def emit(self, *args: Any) -> None:
        for cb in list(self._cbs):
            cb(*args)


def _read_lbl(widget: Any) -> str:
    to_plain = getattr(widget, "toPlainText", None)
    if callable(to_plain):
        return str(to_plain())
    raw = getattr(widget, "text", "")
    return str(raw()) if callable(raw) else str(raw)


def _read_val(widget: Any) -> float:
    raw = getattr(widget, "value", 0.0)
    return float(raw()) if callable(raw) else float(raw)


class _FakeClipboard:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:
        self.text = str(text)


class _BaseFakeWidget:
    def __init__(self, *args: Any) -> None:
        self._text = str(args[0]) if args and isinstance(args[0], str) else ""
        self._plain_text = ""
        self._checked = False
        self._value = 0.0
        self._items: List[Tuple[str, Any]] = []
        self._current_index = -1
        self.enabled = True
        self.visible = True
        self.checkable = False
        self.size_adjust_policy: Any = None
        self.min_contents_length: int | None = None
        self.word_wrap = False
        self.text_format: Any = None
        self.line_wrap_mode: Any = None
        self.max_width: int | None = None
        self.max_height: int | None = None
        self.min_width: int | None = None
        self.tooltip = ""
        self.placeholder_text = ""
        self.decimals = 3
        self.signals_blocked = False
        self.toggled = _FakeSignal()
        self.valueChanged = _FakeSignal()
        self.clicked = _FakeSignal()

    def blockSignals(self, flag: bool) -> bool:
        prev = self.signals_blocked
        self.signals_blocked = bool(flag)
        return prev

    def setVisible(self, flag: bool) -> None:
        self.visible = bool(flag)

    def setCheckable(self, flag: bool) -> None:
        self.checkable = bool(flag)

    def setSizeAdjustPolicy(self, policy: Any) -> None:
        self.size_adjust_policy = policy

    def setMinimumContentsLength(self, n: int) -> None:
        self.min_contents_length = int(n)

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setWordWrap(self, flag: bool) -> None:
        self.word_wrap = bool(flag)

    def setTextFormat(self, fmt: Any) -> None:
        self.text_format = fmt

    def setLineWrapMode(self, mode: Any) -> None:
        self.line_wrap_mode = mode

    def setMaximumWidth(self, w: int) -> None:
        self.max_width = int(w)

    def setMaximumHeight(self, h: int) -> None:
        self.max_height = int(h)

    def setMinimumHeight(self, _h: int) -> None:
        pass

    def setMinimumWidth(self, w: int) -> None:
        self.min_width = int(w)

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def setText(self, val: str) -> None:
        self._text = str(val)

    def setReadOnly(self, _flag: bool) -> None:
        pass

    def setPlaceholderText(self, text: str) -> None:
        self.placeholder_text = str(text)

    def setDecimals(self, d: int) -> None:
        self.decimals = int(d)

    def setSingleStep(self, _s: float) -> None:
        pass

    def setRange(self, *_a: float) -> None:
        pass

    def setSuffix(self, _s: str) -> None:
        pass

    def setKeyboardTracking(self, _flag: bool) -> None:
        pass

    def setChecked(self, flag: bool) -> None:
        self._checked = bool(flag)
        if not self.signals_blocked:
            self.toggled.emit(self._checked)

    def setValue(self, val: float) -> None:
        self._value = float(val)

    def clear(self) -> None:
        self._text = ""
        self._plain_text = ""
        self._items.clear()
        self._current_index = -1

    def addItem(self, label: str, data: Any = None) -> None:
        self._items.append((str(label), data))
        if self._current_index < 0:
            self._current_index = 0

    def removeItem(self, idx: int) -> None:
        if 0 <= idx < len(self._items):
            self._items.pop(idx)
            if not self._items:
                self._current_index = -1
            elif self._current_index >= len(self._items):
                self._current_index = len(self._items) - 1

    def itemData(self, idx: int) -> Any:
        if 0 <= idx < len(self._items):
            return self._items[idx][1]
        return None

    def setCurrentIndex(self, idx: int) -> None:
        if 0 <= idx < len(self._items):
            self._current_index = idx


class _PythonQtWidget(_BaseFakeWidget):
    """PythonQt-style properties (Slicer 5.8)."""

    @property
    def text(self) -> str:
        return self._text

    @property
    def checked(self) -> bool:
        return self._checked

    @property
    def value(self) -> float:
        return self._value

    @property
    def currentIndex(self) -> int:
        return self._current_index

    @property
    def currentData(self) -> Any:
        return self.itemData(self._current_index)

    @property
    def count(self) -> int:
        return len(self._items)


class _PyQtMethodWidget(_BaseFakeWidget):
    """PyQt-style methods."""

    def text(self) -> str:
        return self._text

    def isChecked(self) -> bool:
        return self._checked

    def value(self) -> float:
        return self._value

    def currentIndex(self) -> int:
        return self._current_index

    def currentData(self) -> Any:
        return self.itemData(self._current_index)

    def count(self) -> int:
        return len(self._items)


class _FakeTableItem:
    def __init__(self, text: str) -> None:
        self.text = str(text)


class _FakeTable(_PythonQtWidget):
    def __init__(self, rows: int, cols: int) -> None:
        super().__init__()
        self.row_count = rows
        self.col_count = cols
        self.headers: List[str] = []
        self.cells: Dict[Tuple[int, int], _FakeTableItem] = {}

    def setHorizontalHeaderLabels(self, labels: List[str]) -> None:
        self.headers = list(labels)

    def setEditTriggers(self, _t: Any) -> None:
        pass

    def setSelectionMode(self, _m: Any) -> None:
        pass

    def setAlternatingRowColors(self, _v: bool) -> None:
        pass

    def verticalHeader(self) -> SimpleNamespace:
        return SimpleNamespace(setVisible=lambda _v: None)

    def setRowCount(self, n: int) -> None:
        self.row_count = int(n)
        if n == 0:
            self.cells.clear()

    def setItem(self, r: int, c: int, item: _FakeTableItem) -> None:
        self.cells[(r, c)] = item


class _FakePlainTextWidget(_BaseFakeWidget):
    """Matches real QPlainTextEdit: exposes setPlainText/toPlainText (not setText/text)."""

    def setPlainText(self, val: str) -> None:
        self._plain_text = str(val)

    def toPlainText(self) -> str:
        return self._plain_text


def _build_fake_qt(widget_cls: type, *, clipboard: _FakeClipboard | None = None) -> Any:
    created_labels: List[Any] = []
    created_edits: List[Any] = []
    created_layouts: List[Any] = []

    def _make_label(*args: Any) -> Any:
        w = widget_cls(*args)
        created_labels.append(w)
        return w

    def _make_plain(*args: Any) -> Any:
        w = _FakePlainTextWidget(*args)
        created_edits.append(w)
        return w

    class _FakePlainCls:
        WidgetWidth = 1

        def __new__(cls, *args: Any) -> Any:
            return _make_plain(*args)

    class _FakeFormLayout:
        WrapLongRows = 1
        WrapAllRows = 2

        def __init__(self, *_a: Any) -> None:
            self.wrap_policy: Any = None
            self.rows: List[Tuple[Any, ...]] = []
            created_layouts.append(self)

        def setRowWrapPolicy(self, policy: Any) -> None:
            self.wrap_policy = policy

        def addRow(self, *args: Any) -> None:
            self.rows.append(args)

    class _FakeComboBox(widget_cls):  # type: ignore[valid-type, misc]
        AdjustToMinimumContentsLengthWithIcon = 1

    class _FakeHBoxLayout:
        def __init__(self, *_a: Any) -> None:
            self.margins: Tuple[int, int, int, int] | None = None
            self.spacing: int | None = None
            self.widgets: List[Any] = []

        def setContentsMargins(self, l: int, t: int, r: int, b: int) -> None:
            self.margins = (l, t, r, b)

        def setSpacing(self, s: int) -> None:
            self.spacing = s

        def addWidget(self, w: Any) -> None:
            self.widgets.append(w)

    class _FakeQApp:
        @staticmethod
        def clipboard() -> _FakeClipboard | None:
            return clipboard

    class _FakeQtMod:
        class Qt:
            PlainText = 0

        class QAbstractItemView:
            NoEditTriggers = 0
            NoSelection = 0

        QFormLayout = _FakeFormLayout
        QHBoxLayout = _FakeHBoxLayout
        QWidget = widget_cls
        QGroupBox = widget_cls
        QCheckBox = widget_cls
        QDoubleSpinBox = widget_cls
        QLabel = staticmethod(_make_label)
        QPushButton = widget_cls
        QPlainTextEdit = _FakePlainCls
        QLineEdit = widget_cls
        QComboBox = _FakeComboBox
        QTableWidget = _FakeTable
        QTableWidgetItem = _FakeTableItem
        QApplication = _FakeQApp
        _created_labels = created_labels
        _created_edits = created_edits
        _created_layouts = created_layouts

    return _FakeQtMod


def _make_panel(
    ui_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    *,
    widget_cls: type = _PythonQtWidget,
    clipboard: _FakeClipboard | None = None,
    pose: Any = None,
    actor: str = _DOCTOR,
) -> Tuple[Any, Any, Any, Dict[str, str], Any]:
    fake_qt = _build_fake_qt(widget_cls, clipboard=clipboard)
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    session = ui_env.shell_logic.ShellSession(case_id="IVN-S3W3", site_fdi=46, pathway="mandible", workflow_mode="demo")
    session.demo_bundle = SimpleNamespace(is_real=False, pathway="mandible", case_key="syn_lower")
    session.demo_scene = SimpleNamespace(volume_node=object())
    actor_box = {"name": actor}
    pose_box = {"pose": pose}
    step = ui_env.reslice_measure_step.register_reslice_measure_step(
        session, pose_provider=lambda: pose_box["pose"]
    )
    panel = ui_env.panel_mod.ResliceMeasurePanel(step, lambda: actor_box["name"])
    return panel, session, fake_qt, actor_box, pose_box


def _set_point(edits: Tuple[Any, Any, Any], pt: Tuple[float, float, float]) -> None:
    for edit, val in zip(edits, pt):
        text = str(float(val))
        if hasattr(edit, "setPlainText"):
            edit.setPlainText(text)
        else:
            edit.setText(text)


# ---------------------------------------------------------------------------
# 1. Static AST / Python 3.9 / no !important / no bare except / no * -1 flip
# ---------------------------------------------------------------------------
def test_panel_static_py39_ast_zero_bare_except_no_important() -> None:
    source = _PANEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_PANEL_PATH), feature_version=(3, 9))
    assert "!important" not in source
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "bare except forbidden"
            is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_only_pass, "except: pass forbidden"
        elif isinstance(node, ast.Attribute) and node.attr == "UTC":
            raise AssertionError("datetime.UTC requires Python 3.11+")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.op, ast.USub):
                if isinstance(node.right.operand, ast.Constant) and node.right.operand.value == 1:
                    raise AssertionError("ad-hoc '* -1' coordinate flip forbidden")


# ---------------------------------------------------------------------------
# 2. Wrap-safe 374px checks & F06 clean UI strings
# ---------------------------------------------------------------------------
def test_panel_wrap_safe_374px_and_f06_clean_labels(
    ui_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "ctk", None)  # type: ignore[arg-type]
    panel, _sess, fake_qt, _actor, _pose = _make_panel(ui_env, monkeypatch)
    assert len(fake_qt._created_layouts) >= 6
    for lay in fake_qt._created_layouts:
        assert lay.wrap_policy == fake_qt.QFormLayout.WrapAllRows

    # Default-collapsed standalone Qt fallback
    assert panel._tools_collapsed() is True
    assert panel._tools_body.visible is False
    panel._tools_toggle_button.clicked.emit(True)
    assert panel._tools_collapsed() is False
    assert panel._tools_body.visible is True
    panel._tools_toggle_button.clicked.emit(False)
    assert panel._tools_collapsed() is True
    assert panel._tools_body.visible is False

    # Every label created for the new 3D tools section is wrap-safe, PlainText, <= 342px
    for lbl in (
        panel.tools_banner,
        panel.ruler3d_result,
        panel.angle3d_result,
        panel.caliper_result,
        panel.hazard_result,
        panel.history_status,
        panel.tools_status,
    ):
        assert lbl.word_wrap is True
        assert lbl.text_format == fake_qt.Qt.PlainText
        assert lbl.max_width is not None and lbl.max_width <= 342
        _assert_no_f06(_read_lbl(lbl), ctx="3d tool label")

    for edit in (panel.hazard_curve_edit, panel.measure_summary_view, panel.measure_json_view):
        assert edit.line_wrap_mode == fake_qt.QPlainTextEdit.WidgetWidth
        assert edit.max_width is not None and edit.max_width <= 342

    for line_edit in (panel.measure_label_input, panel.measure_rename_input):
        assert line_edit.max_width is not None and line_edit.max_width <= 342
        assert line_edit.min_width == 0

    for combo in (panel.hazard_kind_combo, panel.measure_item_combo):
        assert combo.size_adjust_policy == fake_qt.QComboBox.AdjustToMinimumContentsLengthWithIcon
        assert combo.min_contents_length == 12
        assert combo.max_width is not None and combo.max_width <= 342
        assert combo.min_width == 0

    for spin in (panel.caliper_plate_spin, panel.caliper_apical_spin, panel.hazard_radius_spin, panel.hazard_margin_spin):
        _assert_no_f06(spin.tooltip, ctx="preset tooltip")
    assert _read_val(panel.caliper_plate_spin) == pytest.approx(DEFAULT_MIN_BONE_PLATE_MM)
    assert _read_val(panel.caliper_apical_spin) == pytest.approx(DEFAULT_APICAL_SAFETY_MARGIN_MM)
    assert _read_val(panel.hazard_radius_spin) == pytest.approx(0.0)
    assert _read_val(panel.hazard_margin_spin) == pytest.approx(DEFAULT_SAFETY_MARGIN_MM)
    assert panel.ruler3d_p1[0].max_width is not None and panel.ruler3d_p1[0].max_width <= 342
    assert panel.ruler3d_p1[0].min_width == 0
    assert panel.hazard_radius_spin.decimals == 3

    # Every coordinate input must start EMPTY with placeholder hints only (zero pre-filled values)
    for attr in (
        "ruler3d_p1",
        "ruler3d_p2",
        "angle3d_pa",
        "angle3d_vertex",
        "angle3d_pc",
        "caliper_crest",
        "caliper_buccal",
        "caliper_lingual",
        "caliper_floor",
        "caliper_up",
        "hazard_point",
    ):
        for edit in getattr(panel, attr):
            assert _read_lbl(edit) == "", f"{attr} must start empty"
            assert edit.placeholder_text != "", f"{attr} must expose a placeholder hint"
    assert panel.export_json_button.enabled is False


def test_ctk_collapsible_default_collapsed_and_case_switch_resets_defaults(
    ui_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeCollapsible:
        def __init__(self) -> None:
            self.text = ""
            self.collapsed = False

    monkeypatch.setitem(sys.modules, "ctk", SimpleNamespace(ctkCollapsibleButton=_FakeCollapsible))
    panel, session, _fake_qt, _actor, _pose = _make_panel(ui_env, monkeypatch)
    assert isinstance(panel.tools_group, _FakeCollapsible)
    assert panel.tools_group.collapsed is True
    assert panel._tools_collapsed() is True

    # Simulate user expanding and changing defaults on Case A
    panel.tools_group.collapsed = False
    panel.hazard_radius_spin.setValue(1.85)
    panel.hazard_margin_spin.setValue(3.5)
    panel.caliper_plate_spin.setValue(2.2)
    panel.caliper_apical_spin.setValue(4.0)
    panel.hazard_kind_combo.setCurrentIndex(2)
    _set_point(panel.ruler3d_p1, (1.0, 2.0, 3.0))
    _set_point(panel.ruler3d_p2, (42.5, 11.2, -3.4))
    _set_point(panel.caliper_up, (0.0, 0.0, 1.0))
    _set_point(panel.hazard_point, (5.0, 6.0, 7.0))
    assert panel.add_3d_ruler() is not None

    # Switch case -> collapses again and resets every spinbox/combo to defaults
    session.demo_bundle = SimpleNamespace(is_real=False, pathway="maxilla", case_key="syn_upper")
    panel.refresh()
    assert panel.tools_group.collapsed is True
    assert _read_val(panel.hazard_radius_spin) == pytest.approx(0.0)
    assert _read_val(panel.hazard_margin_spin) == pytest.approx(DEFAULT_SAFETY_MARGIN_MM)
    assert _read_val(panel.caliper_plate_spin) == pytest.approx(DEFAULT_MIN_BONE_PLATE_MM)
    assert _read_val(panel.caliper_apical_spin) == pytest.approx(DEFAULT_APICAL_SAFETY_MARGIN_MM)
    assert panel.hazard_kind_combo.currentIndex == 0
    assert tuple(_read_lbl(e) for e in panel.ruler3d_p1) == ("", "", "")
    assert tuple(_read_lbl(e) for e in panel.ruler3d_p2) == ("", "", "")
    assert tuple(_read_lbl(e) for e in panel.caliper_up) == ("", "", "")
    assert tuple(_read_lbl(e) for e in panel.hazard_point) == ("", "", "")
    assert panel.export_json_button.enabled is False


# ---------------------------------------------------------------------------
# 2b. R2 Regression: untouched defaults CANNOT create, append, or export
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("widget_cls", [_PythonQtWidget, _PyQtMethodWidget])
def test_untouched_defaults_cannot_create_append_or_export_measurements(
    ui_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    widget_cls: type,
) -> None:
    clip = _FakeClipboard()
    panel, _session, _fake_qt, _actor, _pose = _make_panel(
        ui_env, monkeypatch, widget_cls=widget_cls, clipboard=clip
    )
    assert panel.export_json_button.enabled is False

    # Clicking every tool button / invoking every add_* method on untouched defaults fails closed
    panel.ruler3d_button.clicked.emit(False)
    assert panel.add_3d_ruler() is None
    assert "chưa có tọa độ" in _read_lbl(panel.ruler3d_result)

    panel.angle3d_button.clicked.emit(False)
    assert panel.add_3point_angle() is None
    assert "chưa có tọa độ" in _read_lbl(panel.angle3d_result)

    panel.caliper_button.clicked.emit(False)
    assert panel.add_ridge_caliper() is None
    assert "chưa có tọa độ" in _read_lbl(panel.caliper_result)

    panel.hazard_button.clicked.emit(False)
    assert panel.add_hazard_probe() is None
    assert "chưa có tọa độ" in _read_lbl(panel.hazard_result)

    # Partial input (e.g. only X filled) and non-numeric / underscore / non-finite input fail closed zero-echo
    panel.ruler3d_p1[0].setText("1.0")
    assert panel.add_3d_ruler() is None
    panel.ruler3d_p1[1].setText("0.0")
    panel.ruler3d_p1[2].setText("0.0")
    secret = "PATIENT_XYZ_0909"
    panel.ruler3d_p2[0].setText(secret)
    panel.ruler3d_p2[1].setText("0.0")
    panel.ruler3d_p2[2].setText("0.0")
    assert panel.add_3d_ruler() is None
    assert secret not in _read_lbl(panel.ruler3d_result)
    assert secret not in _read_lbl(panel.tools_status)

    panel.ruler3d_p2[0].setText("1_000")
    assert panel.add_3d_ruler() is None
    panel.ruler3d_p2[0].setText("nan")
    assert panel.add_3d_ruler() is None

    # Hazard curve entered without hazard_point still fails closed
    panel.hazard_curve_edit.setPlainText("0, 0, 0\n10, 0, 0")
    assert panel.add_hazard_probe() is None
    assert "chưa có tọa độ" in _read_lbl(panel.hazard_result)

    # Export on untouched/empty store fails closed without writing clipboard or JSON preview
    assert panel.export_measurements_json() is None
    assert panel.measure_json_view.toPlainText() == ""
    assert clip.text == ""
    assert "Chưa có phép đo nào để xuất JSON" in _read_lbl(panel.tools_status)
    assert len(panel._measurement_set) == 0
    assert panel._measurement_set.can_undo is False
    assert "Chưa có phép đo" in panel.measure_summary_view.toPlainText()


# ---------------------------------------------------------------------------
# 3. Full analytical wiring for all 5 tools (PythonQt AND PyQt styles)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("widget_cls", [_PythonQtWidget, _PyQtMethodWidget])
def test_all_five_tools_analytical_undo_redo_se3_and_json_roundtrip(
    ui_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    widget_cls: type,
) -> None:
    clip = _FakeClipboard()
    pose = ui_env.implant_edit.EditPose((10.0, 20.0, 15.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    panel, session, _fake_qt, _actor, _pose = _make_panel(
        ui_env, monkeypatch, widget_cls=widget_cls, clipboard=clip, pose=pose
    )

    graph = session.gate.graph
    graph_snap = ({k: (a.state, a.version) for k, a in graph.a.items()}, len(graph.log))

    # (a) 3D Ruler: (0,0,0) -> (3,4,12) = 13.0 mm
    panel.measure_label_input.setText("R46 chieu dai")
    _set_point(panel.ruler3d_p1, (0.0, 0.0, 0.0))
    _set_point(panel.ruler3d_p2, (3.0, 4.0, 12.0))
    ruler = panel.add_3d_ruler()
    assert isinstance(ruler, LinearRulerMeasurement)
    assert ruler.distance_mm == pytest.approx(13.0, abs=1e-12)
    assert "13.000 mm" in _read_lbl(panel.ruler3d_result)

    # Coincident ruler fails closed
    _set_point(panel.ruler3d_p2, (0.0, 0.0, 0.0))
    assert panel.add_3d_ruler() is None
    assert "Lỗi thước 3D" in _read_lbl(panel.ruler3d_result)

    # (b) Angle Protractor (atan2): 90°, 180°, 0° and degenerate fail-closed
    panel.measure_label_input.setText("Goc truc")
    _set_point(panel.angle3d_pa, (10.0, 0.0, 0.0))
    _set_point(panel.angle3d_vertex, (0.0, 0.0, 0.0))
    _set_point(panel.angle3d_pc, (0.0, 10.0, 0.0))
    angle = panel.add_3point_angle()
    assert isinstance(angle, AngleProtractorMeasurement)
    assert angle.angle_deg == pytest.approx(90.0, abs=1e-12)
    assert "90.00°" in _read_lbl(panel.angle3d_result)

    _set_point(panel.angle3d_pc, (-5.0, 0.0, 0.0))
    angle_180 = panel.add_3point_angle()
    assert angle_180 is not None and angle_180.angle_deg == pytest.approx(180.0, abs=1e-12)

    _set_point(panel.angle3d_pc, (0.0, 0.0, 0.0))
    assert panel.add_3point_angle() is None
    assert "Lỗi đo góc" in _read_lbl(panel.angle3d_result)

    # (c) Alveolar Ridge Caliper: width=7.0, height=10.0 -> Ø max=4.0, L max=8.0 (ESTIMATED)
    panel.measure_label_input.setText("Song ham 46")
    _set_point(panel.caliper_crest, (0.0, 0.0, 10.0))
    _set_point(panel.caliper_buccal, (3.5, 0.0, 8.0))
    _set_point(panel.caliper_lingual, (-3.5, 0.0, 8.0))
    _set_point(panel.caliper_floor, (0.0, 0.0, 0.0))
    _set_point(panel.caliper_up, (0.0, 0.0, 1.0))
    caliper = panel.add_ridge_caliper()
    assert isinstance(caliper, RidgeCrossSectionCaliper)
    assert caliper.ridge_width_mm == pytest.approx(7.0, abs=1e-12)
    assert caliper.vertical_height_mm == pytest.approx(10.0, abs=1e-12)
    assert caliper.recommended_max_diameter_mm == pytest.approx(4.0, abs=1e-12)
    assert caliper.recommended_max_length_mm == pytest.approx(8.0, abs=1e-12)
    assert caliper.estimated_only is True
    assert caliper.clinician_approval_required is True
    assert "ESTIMATED" in _read_lbl(panel.caliper_result)
    assert "cần bác sĩ duyệt" in _read_lbl(panel.caliper_result)

    # Narrow ridge -> recommended_max_diameter_mm is None
    _set_point(panel.caliper_buccal, (1.2, 0.0, 8.0))
    _set_point(panel.caliper_lingual, (-1.2, 0.0, 8.0))
    narrow = panel.add_ridge_caliper()
    assert narrow is not None and narrow.recommended_max_diameter_mm is None
    assert "không đủ biên xương" in _read_lbl(panel.caliper_result)

    # (d) Hazard Proximity Probe: SAFE / CAUTION / DANGER_BREACH + CanalPath + pose apex
    assert panel.fill_hazard_point_from_pose() is True
    assert float(_read_lbl(panel.hazard_point[2])) == pytest.approx(5.0, abs=1e-6)

    canal = CanalPath(
        points=np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64),
        radii_mm=1.25,
    )
    session.real_inputs["clinician_canal"] = lambda: canal
    assert panel.load_hazard_curve_from_canal() is True
    assert _read_val(panel.hazard_radius_spin) == pytest.approx(1.25, abs=1e-9)

    # SAFE: point at (10, 0, 4.0) -> center 4.0, radius 1.25 -> clearance 2.75 >= 2.0
    panel.measure_label_input.setText("IAN R46")
    _set_point(panel.hazard_point, (10.0, 0.0, 4.0))
    p_safe = panel.add_hazard_probe()
    assert isinstance(p_safe, HazardDistanceProbe)
    assert p_safe.safety_band == "SAFE"
    assert p_safe.surface_clearance_mm == pytest.approx(2.75, abs=1e-12)
    assert "AN TOÀN" in _read_lbl(panel.hazard_result)

    # CAUTION: point at (10, 0, 2.75) -> clearance 1.50 in [1.0, 2.0)
    _set_point(panel.hazard_point, (10.0, 0.0, 2.75))
    p_caution = panel.add_hazard_probe()
    assert p_caution is not None and p_caution.safety_band == "CAUTION"
    assert "THẬN TRỌNG" in _read_lbl(panel.hazard_result)

    # CAUTION boundary near 2.0 mm must display 3 decimals (not misleading "2.00 mm")
    _set_point(panel.hazard_point, (10.0, 0.0, 3.249))
    p_edge = panel.add_hazard_probe()
    assert p_edge is not None and p_edge.safety_band == "CAUTION"
    assert "1.999 mm" in _read_lbl(panel.hazard_result)

    # DANGER_BREACH + penetration: point at (10, 0, 0.5) -> clearance -0.75
    _set_point(panel.hazard_point, (10.0, 0.0, 0.5))
    p_breach = panel.add_hazard_probe()
    assert p_breach is not None and p_breach.safety_band == "DANGER_BREACH"
    assert p_breach.penetrates_hazard is True
    assert "XUYÊN VÀO VÙNG NGUY HIỂM" in _read_lbl(panel.hazard_result)

    # Corrupt canal radii fail closed without overwriting curve/radius; None resets radius to 0.0
    prev_curve = panel.hazard_curve_edit.toPlainText()
    bad_canal = SimpleNamespace(
        points=np.array([[1.0, 2.0, 3.0], [11.0, 2.0, 3.0]], dtype=np.float64),
        radii_mm=np.array([99.0, 99.0], dtype=np.float64),
    )
    monkeypatch.setattr(ui_env.implant_edit, "clinician_canal_for", lambda _s: (bad_canal, None))
    assert panel.load_hazard_curve_from_canal() is False
    assert panel.hazard_curve_edit.toPlainText() == prev_curve
    assert _read_val(panel.hazard_radius_spin) == pytest.approx(1.25, abs=1e-9)

    bool_canal = SimpleNamespace(
        points=np.array([[1.0, 2.0, 3.0], [11.0, 2.0, 3.0]], dtype=np.float64),
        radii_mm=np.array([True, True], dtype=bool),
    )
    monkeypatch.setattr(ui_env.implant_edit, "clinician_canal_for", lambda _s: (bool_canal, None))
    assert panel.load_hazard_curve_from_canal() is False
    assert panel.hazard_curve_edit.toPlainText() == prev_curve

    no_rad_canal = SimpleNamespace(
        points=np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64),
        radii_mm=None,
    )
    monkeypatch.setattr(ui_env.implant_edit, "clinician_canal_for", lambda _s: (no_rad_canal, None))
    assert panel.load_hazard_curve_from_canal() is True
    assert _read_val(panel.hazard_radius_spin) == pytest.approx(0.0, abs=1e-9)

    var_rad_canal = CanalPath(
        points=np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64),
        radii_mm=np.array([1.0, 1.5], dtype=np.float64),
    )
    monkeypatch.setattr(ui_env.implant_edit, "clinician_canal_for", lambda _s: (var_rad_canal, None))
    assert panel.load_hazard_curve_from_canal() is True
    assert _read_val(panel.hazard_radius_spin) == pytest.approx(1.5, abs=1e-9)
    assert "bảo thủ" in _read_lbl(panel.hazard_result)

    # Export JSON and check strict round-trip & clipboard copy
    raw_json = panel.export_measurements_json()
    assert raw_json is not None
    assert clip.text == raw_json
    parsed = json.loads(raw_json)
    assert parsed["schema"] == SCHEMA_VERSION
    assert parsed["frame_id"] == FRAME_ID
    assert parsed["unit"] == UNIT
    reloaded = MeasurementAnnotationSet.from_json(raw_json)
    assert len(reloaded.items) == len(panel._measurement_set.items)

    # (e) SE(3) rigid pose transform invariance + Undo/Redo clears stale JSON
    rigid = _make_rigid_1000mm()
    assert panel.apply_measurement_pose_transform(rigid) is True
    assert panel.measure_json_view.toPlainText() == ""
    moved_ruler = panel._measurement_set.get(str(ruler.measurement_id))
    assert isinstance(moved_ruler, LinearRulerMeasurement)
    assert moved_ruler.distance_mm == pytest.approx(13.0, abs=1e-12)
    assert moved_ruler.p1_lps != ruler.p1_lps

    # Non-rigid scaling matrix rejected fail-closed
    bad_scale = np.eye(4, dtype=np.float64)
    bad_scale[0, 0] = 2.0
    assert panel.apply_measurement_pose_transform(bad_scale) is False
    assert "SE(3)" in _read_lbl(panel.tools_status)

    # Undo & redo rigid transform
    assert panel.undo_measurement() is True
    restored_ruler = panel._measurement_set.get(str(ruler.measurement_id))
    assert isinstance(restored_ruler, LinearRulerMeasurement)
    assert restored_ruler.p1_lps == ruler.p1_lps
    assert panel.redo_measurement() is True
    redone_ruler = panel._measurement_set.get(str(ruler.measurement_id))
    assert isinstance(redone_ruler, LinearRulerMeasurement)
    assert redone_ruler.p1_lps == moved_ruler.p1_lps

    # Rename, remove, clear, undo clear, redo clear
    panel.measure_item_combo.setCurrentIndex(0)
    panel.measure_rename_input.setText("Ruler moi")
    assert panel.rename_selected_measurement() is True
    assert panel._measurement_set.get(str(ruler.measurement_id)).label == "Ruler moi"

    count_before_rm = len(panel._measurement_set)
    assert panel.remove_selected_measurement() is True
    assert len(panel._measurement_set) == count_before_rm - 1
    assert panel.undo_measurement() is True
    assert len(panel._measurement_set) == count_before_rm

    assert panel.clear_measurements() == count_before_rm
    assert len(panel._measurement_set) == 0
    assert panel.undo_measurement() is True
    assert len(panel._measurement_set) == count_before_rm
    assert panel.redo_measurement() is True
    assert len(panel._measurement_set) == 0

    _assert_no_f06(panel.measure_summary_view.toPlainText(), ctx="summary view")
    _assert_no_f06(raw_json, ctx="exported json")
    assert ({k: (a.state, a.version) for k, a in graph.a.items()}, len(graph.log)) == graph_snap


# ---------------------------------------------------------------------------
# 4. Zero-echo PHI/F06 rejection & malformed curve handling
# ---------------------------------------------------------------------------
def test_zero_echo_phi_f06_and_malformed_curve_fail_closed(
    ui_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel, _sess, _qt, _actor, _pose = _make_panel(ui_env, monkeypatch)
    _set_point(panel.ruler3d_p1, (0.0, 0.0, 0.0))
    _set_point(panel.ruler3d_p2, (5.0, 0.0, 0.0))

    phi_secret = "Nguyen Van An 0912345678"
    panel.measure_label_input.setText(f"Benh nhan {phi_secret}")
    assert panel.add_3d_ruler() is None
    assert phi_secret not in panel.ruler3d_result.text
    assert phi_secret not in panel.tools_status.text
    assert len(panel._measurement_set) == 0

    f06_secret = "450 HU Misch D2"
    panel.measure_label_input.setText(f06_secret)
    assert panel.add_3d_ruler() is None
    assert f06_secret not in panel.ruler3d_result.text
    assert f06_secret not in panel.tools_status.text

    panel.measure_label_input.setText("IAN test")
    bad_curve_secret = "PATIENT_SECRET_999888777"
    panel.hazard_curve_edit.setPlainText(f"{bad_curve_secret}\n0, 0, 0")
    assert panel.add_hazard_probe() is None
    assert bad_curve_secret not in panel.hazard_result.text
    assert bad_curve_secret not in panel.tools_status.text

    # Direct parser check: zero-echo __cause__, rejects underscores and >100k points
    with pytest.raises(ui_env.panel_mod.ClinicalMeasurementError) as exc_info:
        ui_env.panel_mod._parse_polyline_text(f"{bad_curve_secret}, 0, 0\n1, 2, 3")
    assert bad_curve_secret not in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    with pytest.raises(ui_env.panel_mod.ClinicalMeasurementError):
        ui_env.panel_mod._parse_polyline_text("1_000, 0, 0\n2, 0, 0")

    # Host paths rejected zero-echo in label & rename inputs
    for host_path in (
        "/Users/alice/cbct.nrrd",
        "C:\\Users\\alice\\case.stl",
        "\\\\server\\share\\scan.dcm",
        "file:///tmp/case.json",
    ):
        panel.measure_label_input.setText(host_path)
        assert panel.add_3d_ruler() is None
        assert host_path not in panel.ruler3d_result.text
        assert host_path not in panel.tools_status.text
    panel.measure_label_input.setText("Sach")
    assert panel.add_3d_ruler() is not None
    assert panel.rename_selected_measurement("C:\\Users\\alice\\leak.dcm") is False
    assert "alice" not in panel.tools_status.text

    # Fail-closed Qt value/index/blockSignals helpers
    bad_spin = SimpleNamespace(value=np.bool_(True))
    assert math.isnan(ui_env.panel_mod._qt_read_value(bad_spin, default=1.5))
    bad_spin_str = SimpleNamespace(value="not-a-number")
    assert math.isnan(ui_env.panel_mod._qt_read_value(bad_spin_str, default=1.5))
    assert ui_env.panel_mod._qt_read_value(None, default=1.5) == 1.5
    assert ui_env.panel_mod._qt_combo_index(SimpleNamespace(currentIndex=True)) == -1
    assert ui_env.panel_mod._qt_combo_index(SimpleNamespace(currentIndex=1.9)) == -1
    assert ui_env.panel_mod._qt_combo_index(SimpleNamespace(currentIndex="0")) == -1
    assert ui_env.panel_mod._qt_combo_index(SimpleNamespace(currentIndex=np.int64(2))) == 2
    chk = _PythonQtWidget()
    chk.blockSignals(True)
    ui_env.panel_mod._qt_set_checked(chk, True)
    assert chk.signals_blocked is True

    # QApplication.instance() is None must skip clipboard() cleanly
    fake_qt = sys.modules["qt"]
    monkeypatch.setattr(fake_qt.QApplication, "instance", staticmethod(lambda: None), raising=False)
    monkeypatch.setattr(
        fake_qt.QApplication,
        "clipboard",
        staticmethod(lambda: (_ for _ in ()).throw(AssertionError("clipboard called without QApp"))),
        raising=False,
    )
    assert panel.export_measurements_json() is not None


# ---------------------------------------------------------------------------
# 5. Governance blocking, case switch reset, and markup disposal
# ---------------------------------------------------------------------------
def test_governance_blocks_all_tool_actions_before_mrml_and_resets_on_case_switch(
    ui_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel, session, _qt, actor_box, _pose = _make_panel(ui_env, monkeypatch)
    scene_calls: List[str] = []
    monkeypatch.setitem(
        sys.modules,
        "slicer",
        SimpleNamespace(
            mrmlScene=SimpleNamespace(AddNewNodeByClass=lambda *_a, **_kw: scene_calls.append("add")),
            modules=SimpleNamespace(markups=SimpleNamespace(logic=lambda: None)),
        ),
    )

    def _assert_all_blocked() -> None:
        panel.refresh()
        assert panel.ruler3d_button.enabled is False
        assert panel.angle3d_button.enabled is False
        assert panel.caliper_button.enabled is False
        assert panel.hazard_button.enabled is False
        assert panel.undo_measure_button.enabled is False
        assert panel.redo_measure_button.enabled is False
        assert panel.export_json_button.enabled is False
        assert panel.add_3d_ruler() is None
        assert panel.add_3point_angle() is None
        assert panel.add_ridge_caliper() is None
        assert panel.add_hazard_probe() is None
        assert panel.fill_hazard_point_from_pose() is False
        assert panel.load_hazard_curve_from_canal() is False
        assert panel.apply_measurement_pose_transform(np.eye(4)) is False
        assert panel.undo_measurement() is False
        assert panel.redo_measurement() is False
        assert panel.rename_selected_measurement("X") is False
        assert panel.remove_selected_measurement() is False
        assert panel.clear_measurements() == 0
        assert panel.export_measurements_json() is None
        panel._place_tool_markup("ruler3d")
        assert scene_calls == []

    # Intake blocked
    session.gate.set_intake_blocked(["DICOM_PHI"])
    _assert_all_blocked()
    session.gate.clear_intake_blocked()

    # Patient consultation mode
    session.layers.set_mode("patient_consultation")
    _assert_all_blocked()
    session.layers.set_mode("clinician")

    # Audit mode Step 5 locked
    session.set_workflow_mode("audit")
    assert session.step_available(5) is False
    _assert_all_blocked()
    session.set_workflow_mode("demo")

    # AI actor blocked
    actor_box["name"] = "codex"
    _assert_all_blocked()
    actor_box["name"] = _DOCTOR

    # Valid edit then case switch clears store & UI
    panel.refresh()
    _set_point(panel.ruler3d_p1, (0.0, 0.0, 0.0))
    _set_point(panel.ruler3d_p2, (6.0, 8.0, 0.0))
    assert panel.add_3d_ruler() is not None
    assert len(panel._measurement_set) == 1
    assert panel.export_measurements_json() is not None

    session.demo_bundle = SimpleNamespace(is_real=False, pathway="maxilla", case_key="syn_upper")
    panel.refresh()
    assert len(panel._measurement_set) == 0
    assert panel._measurement_set.can_undo is False
    assert panel.measure_json_view.toPlainText() == ""
    assert "Chưa có phép đo" in panel.measure_summary_view.toPlainText()


# ---------------------------------------------------------------------------
# 6. Slicer markup pick + RAS->LPS conversion + observer cleanup on dispose()
# ---------------------------------------------------------------------------
def test_slicer_markup_picking_ras_to_lps_and_dispose_cleanup(
    ui_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel, _sess, _qt, _actor, _pose = _make_panel(ui_env, monkeypatch)
    monkeypatch.setattr(ui_env.panel_mod, "volume_affine_lps", lambda _v: np.eye(4))

    nodes: Dict[str, Any] = {}
    removed_nodes: List[str] = []

    class _FakeMarkupNode:
        PositionDefined = 1
        PointModifiedEvent = 10
        PointPositionDefinedEvent = 11
        PointPositionUndefinedEvent = 12

        def __init__(self, key: str, points_ras: List[Tuple[float, float, float]]) -> None:
            self._key = key
            self._points_ras = list(points_ras)
            self._defined = len(points_ras)
            self._observers: Dict[int, Tuple[int, Callable[..., Any]]] = {}
            self._next_tag = 1
            self._in_scene = True

        def GetID(self) -> str:
            return self._key

        def GetScene(self) -> Any:
            return fake_scene if self._in_scene else None

        def CreateDefaultDisplayNodes(self) -> None:
            pass

        def SetMaximumNumberOfControlPoints(self, _n: int) -> None:
            pass

        def SetRequiredNumberOfControlPoints(self, _n: int) -> None:
            pass

        def SetControlPointLabelFormat(self, _fmt: str) -> None:
            pass

        def RemoveAllControlPoints(self) -> None:
            pass

        def SetLastUsedControlPointNumber(self, _n: int) -> None:
            pass

        def GetNumberOfControlPoints(self) -> int:
            return len(self._points_ras)

        def GetNumberOfDefinedControlPoints(self) -> int:
            return self._defined

        def GetNthControlPointPositionStatus(self, idx: int) -> int:
            return self.PositionDefined if idx < self._defined else 0

        def GetNthControlPointPositionWorld(self, idx: int, out: List[float]) -> bool:
            p = self._points_ras[idx]
            out[0], out[1], out[2] = p[0], p[1], p[2]
            return True

        def AddObserver(self, event: int, cb: Callable[..., Any]) -> int:
            tag = self._next_tag
            self._next_tag += 1
            self._observers[tag] = (event, cb)
            return tag

        def RemoveObserver(self, tag: int) -> None:
            self._observers.pop(tag, None)

        def fire_defined(self) -> None:
            for _ev, cb in list(self._observers.values()):
                cb()
                break

    scripted = {
        "Đặt 2 điểm P1→P2": [(-10.123456, -20.654321, 5.004999), (-13.123456, -24.654321, 5.004999)],  # exact 5 mm
        "Đặt 3 điểm A→Đỉnh B→C": [(-1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)],  # 90°
        "Đặt 4 mốc": [(0.0, 0.0, 10.0), (-3.0, 0.0, 8.0), (3.0, 0.0, 8.0), (0.0, 0.0, 0.0)],  # W=6, H=10
        "Đặt ≥2 điểm": [(0.0, 0.0, 0.0), (-10.123456, 0.0, 0.0)],
    }

    def _add_node(_cls_name: str, name: str) -> Any:
        for prefix, pts in scripted.items():
            if prefix in name:
                node = _FakeMarkupNode(prefix, pts)
                nodes[prefix] = node
                return node
        raise AssertionError(f"unexpected node name: {name}")

    start_modes: List[bool] = []
    fake_scene = SimpleNamespace(
        AddNewNodeByClass=_add_node,
        RemoveNode=lambda n: (setattr(n, "_in_scene", False), removed_nodes.append(n.GetID())),
    )
    fake_logic = SimpleNamespace(
        SetActiveList=lambda _n: None,
        StartPlaceMode=lambda p: (start_modes.append(bool(p)), True)[1],
    )
    fake_slicer = SimpleNamespace(
        mrmlScene=fake_scene,
        modules=SimpleNamespace(markups=SimpleNamespace(logic=lambda: fake_logic)),
        app=SimpleNamespace(
            applicationLogic=lambda: SimpleNamespace(
                GetSelectionNode=lambda: SimpleNamespace(GetActivePlaceNodeID=lambda: ""),
                GetInteractionNode=lambda: SimpleNamespace(SwitchToViewTransformMode=lambda: None),
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)

    for key in ("ruler3d", "angle3d", "caliper", "hazard_curve"):
        panel._place_tool_markup(key)
    # Multi-point markups MUST use persistent placement (True); _read_tool_markup stops it.
    assert start_modes == [True, True, True, True]

    # Variable-length curve with 1 undefined point must wait instead of throwing
    curve_node = nodes["Đặt ≥2 điểm"]
    curve_node._defined = 1
    curve_node.fire_defined()
    assert panel.hazard_curve_edit.toPlainText() == ""
    curve_node._defined = 2
    curve_node.fire_defined()
    assert "10.123456, 0.000000, 0.000000" in panel.hazard_curve_edit.toPlainText()

    # Simulate rounding/formatting text fields and duplicate callback events
    nodes["Đặt 2 điểm P1→P2"].fire_defined()
    nodes["Đặt 2 điểm P1→P2"].fire_defined()  # duplicate event must not double-append
    nodes["Đặt 3 điểm A→Đỉnh B→C"].fire_defined()
    # Caliper markup pick MUST fail closed while occlusal-up axis (caliper_up) is unset
    nodes["Đặt 4 mốc"].fire_defined()
    assert len(panel._measurement_set) == 2
    assert "Trục lên" in _read_lbl(panel.caliper_result)
    assert "caliper" not in panel._last_markup_pts
    # Once clinician explicitly supplies caliper_up, the caliper pick succeeds cleanly
    _set_point(panel.caliper_up, (0.0, 0.0, 1.0))
    nodes["Đặt 4 mốc"].fire_defined()
    assert len(panel._measurement_set) == 3
    m_ruler = panel._measurement_set.items[0]
    m_angle = panel._measurement_set.items[1]
    m_caliper = panel._measurement_set.items[2]
    assert isinstance(m_ruler, LinearRulerMeasurement) and m_ruler.distance_mm == pytest.approx(5.0, abs=1e-12)
    assert m_ruler.p1_lps == pytest.approx((10.123456, 20.654321, 5.004999), abs=1e-12)
    assert isinstance(m_angle, AngleProtractorMeasurement) and m_angle.angle_deg == pytest.approx(90.0, abs=1e-12)
    assert isinstance(m_caliper, RidgeCrossSectionCaliper) and m_caliper.ridge_width_mm == pytest.approx(6.0, abs=1e-12)

    # defined_markup_points_lps failure reports to BOTH target label and tools_status
    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise ui_env.panel_mod.ResliceMeasureError("bad markup coord")

    monkeypatch.setattr(ui_env.panel_mod, "defined_markup_points_lps", _boom)
    panel._last_markup_pts.pop("angle3d", None)
    nodes["Đặt 3 điểm A→Đỉnh B→C"].fire_defined()
    assert "bad markup coord" in _read_lbl(panel.angle3d_result)
    assert "bad markup coord" in _read_lbl(panel.tools_status)

    panel.dispose()
    assert len(removed_nodes) == 4
    assert panel._tool_markups == {}
    assert panel._tool_markup_tags == {}
    for node in nodes.values():
        assert node._observers == {}


# ---------------------------------------------------------------------------
# 7. Minimal _FakeQt subset (like test_v2_73) constructs cleanly
# ---------------------------------------------------------------------------
def test_minimal_fake_qt_subset_constructs_and_computes(
    ui_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _MinWidget:
        def __init__(self, *args: Any) -> None:
            self.text = str(args[0]) if args and isinstance(args[0], str) else ""
            self.plain_text = ""
            self.checked = False
            self.value = 0.0
            self.currentData = None
            self.toggled = _FakeSignal()
            self.valueChanged = _FakeSignal()
            self.clicked = _FakeSignal()

        def setWordWrap(self, _v: bool) -> None:
            pass

        def setTextFormat(self, _f: Any) -> None:
            pass

        def setText(self, val: str) -> None:
            self.text = str(val)

        def setPlainText(self, val: str) -> None:
            self.plain_text = str(val)

        def toPlainText(self) -> str:
            return self.plain_text

        def setReadOnly(self, _v: bool) -> None:
            pass

        def setPlaceholderText(self, _t: str) -> None:
            pass

        def setMaximumHeight(self, _h: int) -> None:
            pass

        def setMinimumHeight(self, _h: int) -> None:
            pass

        def setRange(self, *_a: float) -> None:
            pass

        def setSuffix(self, _s: str) -> None:
            pass

        def setKeyboardTracking(self, _v: bool) -> None:
            pass

        def setChecked(self, v: bool) -> None:
            self.checked = bool(v)

        def setValue(self, v: float) -> None:
            self.value = float(v)

        def clear(self) -> None:
            self.text = ""
            self.plain_text = ""

        def addItem(self, _label: str, data: Any = None) -> None:
            self.currentData = data

        def setCurrentIndex(self, _idx: int) -> None:
            pass

    class _MinQt:
        class Qt:
            PlainText = 0

        class QAbstractItemView:
            NoEditTriggers = 0
            NoSelection = 0

        class QFormLayout:
            def __init__(self, *_a: Any) -> None:
                pass

            def addRow(self, *_a: Any) -> None:
                pass

        QGroupBox = _MinWidget
        QCheckBox = _MinWidget
        QDoubleSpinBox = _MinWidget
        QLabel = _MinWidget
        QPushButton = _MinWidget
        QPlainTextEdit = _MinWidget
        QComboBox = _MinWidget
        QTableWidget = _FakeTable
        QTableWidgetItem = _FakeTableItem

    monkeypatch.setitem(sys.modules, "qt", _MinQt)
    session = ui_env.shell_logic.ShellSession(workflow_mode="demo")
    session.demo_bundle = SimpleNamespace(is_real=False, pathway="mandible")
    session.demo_scene = SimpleNamespace(volume_node=object())
    step = ui_env.reslice_measure_step.register_reslice_measure_step(session)
    panel = ui_env.panel_mod.ResliceMeasurePanel(step, lambda: _DOCTOR)
    # Untouched defaults fail closed even on minimal fake Qt subset (QPlainTextEdit fallback)
    assert panel.add_3d_ruler() is None
    assert panel.export_measurements_json() is None
    _set_point(panel.ruler3d_p1, (0.0, 0.0, 0.0))
    _set_point(panel.ruler3d_p2, (7.0, 0.0, 0.0))
    res = panel.add_3d_ruler()
    assert isinstance(res, LinearRulerMeasurement)
    assert res.distance_mm == pytest.approx(7.0, abs=1e-12)
    assert panel.export_measurements_json() is not None
    panel.dispose()


def test_legacy_distance_ruler_syncs_into_measurement_set(
    ui_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel, _sess, _qt, _actor, _pose = _make_panel(ui_env, monkeypatch)
    monkeypatch.setattr(ui_env.panel_mod, "volume_affine_lps", lambda _v: np.eye(4))
    line_node = SimpleNamespace(
        GetID=lambda: "legacy-line",
        GetScene=lambda: None,
        GetNumberOfDefinedControlPoints=lambda: 2,
        GetNumberOfControlPoints=lambda: 2,
        PositionDefined=1,
        GetNthControlPointPositionStatus=lambda _i: 1,
        GetNthControlPointPositionWorld=lambda i, out: (
            out.__setitem__(slice(None), [-3.0, 0.0, 0.0] if i == 0 else [-3.0, -4.0, 0.0]) or True
        ),
    )
    fake_slicer = SimpleNamespace(
        app=SimpleNamespace(
            applicationLogic=lambda: SimpleNamespace(
                GetSelectionNode=lambda: SimpleNamespace(GetActivePlaceNodeID=lambda: ""),
                GetInteractionNode=lambda: SimpleNamespace(SwitchToViewTransformMode=lambda: None),
            )
        )
    )
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    panel._rulers["distance"] = line_node
    panel._read_ruler("distance")
    panel._read_ruler("distance")  # duplicate event must not double-append
    assert _read_lbl(panel._ruler_labels["distance"]) == (
        "Khoảng cách thẳng giữa hai điểm đã chọn · 4.000 mm"
    )
    assert len(panel._measurement_set) == 1
    item = panel._measurement_set.items[0]
    assert isinstance(item, LinearRulerMeasurement)
    assert item.distance_mm == pytest.approx(4.0, abs=1e-12)
    assert panel.undo_measurement() is True
    assert len(panel._measurement_set) == 0
