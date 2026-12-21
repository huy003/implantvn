"""S3-WIRE-6: Headless Qt (PythonQt property-mode & PyQt method-mode), CTK & fallback
collapsible, 374px wrap-safe, zero-fabrication, symlink/atomic-I/O, governance, and
clean sys.modules-isolated tests for DoD #5 (ivn.stackable_guide_cad) and DoD #12
(ivn.guide_fit_calibrator) wired into GuideWindowPanel.
"""
from __future__ import annotations

import ast
import importlib
import json
import math
from pathlib import Path
import sys
import types
from types import SimpleNamespace as NS
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.guide_fit_calibrator import (
    DEFAULT_BORE_DELTAS_MM,
    STL_COUPON_HEADER_TEXT,
    verify_watertight_manifold,
)

_PANEL_PATH = _EXT_DIR / "ImplantVNLib" / "ui" / "guide_window_panel.py"


# =============================================================================
# Isolated Fake Qt / CTK / Slicer Factories (zero top-level sys.modules leak)
# =============================================================================


class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Callable[..., Any]] = []

    def connect(self, cb: Callable[..., Any]) -> None:
        self._cbs.append(cb)

    def disconnect(self, cb: Callable[..., Any]) -> None:
        if cb in self._cbs:
            self._cbs.remove(cb)

    def emit(self, *args: Any) -> None:
        for cb in list(self._cbs):
            cb(*args)


class _FakeLayout:
    WrapAllRows = "WrapAllRows"

    def __init__(self, parent: Any = None) -> None:
        self.parent = parent
        self.items: List[Any] = []
        self.row_wrap_policy: Any = None
        self.margins: Any = None
        self.spacing: Optional[int] = None

    def addWidget(self, w: Any, *args: Any) -> None:
        self.items.append(w)

    def addLayout(self, lay: Any, *args: Any) -> None:
        self.items.append(lay)

    def addRow(self, *args: Any) -> None:
        self.items.append(args[-1] if args else None)

    def setRowWrapPolicy(self, policy: Any) -> None:
        self.row_wrap_policy = policy

    def setContentsMargins(self, l: int, t: int, r: int, b: int) -> None:
        self.margins = (l, t, r, b)

    def setSpacing(self, s: int) -> None:
        self.spacing = s


def _make_fake_qt_modules(
    *,
    property_mode: bool,
    with_ctk: bool,
) -> Tuple[types.ModuleType, Optional[types.ModuleType], types.ModuleType, List[Any]]:
    """Build duck-typed ``qt``, optional ``ctk``, and minimal ``slicer`` modules.

    ``property_mode=True`` mimics Slicer PythonQt (``text``, ``value``, ``checked``,
    ``currentIndex``, ``currentData``, ``collapsed`` are properties, NOT callables).
    ``property_mode=False`` mimics PyQt/PySide method API.
    """
    all_widgets: List[Any] = []
    all_form_layouts: List[_FakeLayout] = []
    all_editors: List[Any] = []
    all_labels: List[Any] = []

    class _BaseWidget:
        def __init__(self, *_args: Any) -> None:
            self._enabled = True
            self._visible = True
            self._tooltip = ""
            self._stylesheet = ""
            self._min_width = 0
            self._fixed_width: Optional[int] = None
            self._min_height = 0
            self._sig_map: Dict[str, List[Callable[..., Any]]] = {}
            self.clicked = _FakeSignal()
            self.toggled = _FakeSignal()
            self.currentIndexChanged = _FakeSignal()
            self.valueChanged = _FakeSignal()
            self.textChanged = _FakeSignal()
            all_widgets.append(self)

        def setEnabled(self, flag: bool) -> None:
            self._enabled = bool(flag)

        @property
        def enabled(self) -> bool:
            return self._enabled

        def isEnabled(self) -> bool:
            return self._enabled

        def setVisible(self, flag: bool) -> None:
            self._visible = bool(flag)

        def isVisible(self) -> bool:
            return self._visible

        def setToolTip(self, tip: str) -> None:
            self._tooltip = str(tip)

        def setStyleSheet(self, qss: str) -> None:
            self._stylesheet = str(qss)

        def setMinimumWidth(self, w: int) -> None:
            self._min_width = int(w)

        def setFixedWidth(self, w: int) -> None:
            self._fixed_width = int(w)

        def setMinimumHeight(self, h: int) -> None:
            self._min_height = int(h)

        def blockSignals(self, flag: bool) -> None:
            self._blocked = bool(flag)

        def _is_blocked(self) -> bool:
            return bool(getattr(self, "_blocked", False))

        def connect(self, sig: str, cb: Callable[..., Any]) -> None:
            self._sig_map.setdefault(sig, []).append(cb)

        def disconnect(self, sig: str, cb: Callable[..., Any]) -> None:
            cbs = self._sig_map.get(sig, [])
            if cb in cbs:
                cbs.remove(cb)

        def _emit_str_sig(self, sig: str, *args: Any) -> None:
            if not self._is_blocked():
                for cb in list(self._sig_map.get(sig, [])):
                    cb(*args)

        def click(self) -> None:
            if self._enabled:
                if getattr(self, "_checkable", False):
                    self.setChecked(not self._checked_val)
                self.clicked.emit(False)
                self._emit_str_sig("clicked(bool)", False)

    class _Label(_BaseWidget):
        def __init__(self, text: str = "") -> None:
            super().__init__()
            self._text = str(text)
            self.word_wrap = False
            self.text_format: Any = None
            all_labels.append(self)

        def setText(self, text: str) -> None:
            self._text = str(text)

        def setWordWrap(self, flag: bool) -> None:
            self.word_wrap = bool(flag)

        def setTextFormat(self, fmt: Any) -> None:
            self.text_format = fmt

        if property_mode:
            @property
            def text(self) -> str:
                return self._text
        else:
            def text(self) -> str:  # type: ignore[misc]
                return self._text

    class _Button(_BaseWidget):
        def __init__(self, text: str = "") -> None:
            super().__init__()
            self._text = str(text)
            self._checkable = False
            self._checked_val = False

        def setText(self, text: str) -> None:
            self._text = str(text)

        def setCheckable(self, flag: bool) -> None:
            self._checkable = bool(flag)

        def setChecked(self, flag: bool) -> None:
            val = bool(flag)
            changed = val != self._checked_val
            self._checked_val = val
            if changed and not self._is_blocked():
                self.toggled.emit(val)
                self._emit_str_sig("toggled(bool)", val)

        if property_mode:
            @property
            def text(self) -> str:
                return self._text

            @property
            def checked(self) -> bool:
                return self._checked_val
        else:
            def text(self) -> str:  # type: ignore[misc]
                return self._text

            def isChecked(self) -> bool:
                return self._checked_val

    class _CheckBox(_Button):
        def __init__(self, text: str = "") -> None:
            super().__init__(text)
            self._checkable = True

    class _LineEdit(_BaseWidget):
        def __init__(self, text: str = "") -> None:
            super().__init__()
            self._text = str(text)
            self.placeholder = ""

        def setPlaceholderText(self, text: str) -> None:
            self.placeholder = str(text)

        def setText(self, text: str) -> None:
            val = str(text)
            changed = val != self._text
            self._text = val
            if changed and not self._is_blocked():
                self.textChanged.emit(val)
                self._emit_str_sig("textChanged(QString)", val)

        if property_mode:
            @property
            def text(self) -> str:
                return self._text
        else:
            def text(self) -> str:  # type: ignore[misc]
                return self._text

    class _PlainTextEdit(_BaseWidget):
        WidgetWidth = "WidgetWidth"

        def __init__(self) -> None:
            super().__init__()
            self._text = ""
            self.read_only = False
            self.line_wrap_mode: Any = None
            all_editors.append(self)

        def setReadOnly(self, flag: bool) -> None:
            self.read_only = bool(flag)

        def setLineWrapMode(self, mode: Any) -> None:
            self.line_wrap_mode = mode

        def setPlainText(self, text: str) -> None:
            self._text = str(text)

        def toPlainText(self) -> str:
            return self._text

    class _SpinBox(_BaseWidget):
        def __init__(self, is_double: bool = False) -> None:
            super().__init__()
            self._is_double = is_double
            self._val: Any = 0.0 if is_double else 0
            self._min: Any = 0.0 if is_double else 0
            self._max: Any = 100.0 if is_double else 100
            self._step: Any = 1.0 if is_double else 1
            self._decimals = 2
            self._suffix = ""

        def setDecimals(self, n: int) -> None:
            self._decimals = int(n)

        def setRange(self, lo: Any, hi: Any) -> None:
            self._min = lo
            self._max = hi

        def setSingleStep(self, step: Any) -> None:
            self._step = step

        def setSuffix(self, suffix: str) -> None:
            self._suffix = str(suffix)

        def setValue(self, val: Any) -> None:
            new_val = float(val) if self._is_double else int(val)
            changed = new_val != self._val
            self._val = new_val
            if changed and not self._is_blocked():
                self.valueChanged.emit(new_val)
                sig = "valueChanged(double)" if self._is_double else "valueChanged(int)"
                self._emit_str_sig(sig, new_val)

        if property_mode:
            @property
            def value(self) -> Any:
                return self._val
        else:
            def value(self) -> Any:  # type: ignore[misc]
                return self._val

    class _ComboBox(_BaseWidget):
        AdjustToMinimumContentsLengthWithIcon = "AdjustToMinimumContentsLengthWithIcon"

        def __init__(self) -> None:
            super().__init__()
            self._items: List[Tuple[str, Any]] = []
            self._idx = -1
            self.size_adjust_policy: Any = None
            self.min_contents_len = 0

        def setSizeAdjustPolicy(self, policy: Any) -> None:
            self.size_adjust_policy = policy

        def setMinimumContentsLength(self, n: int) -> None:
            self.min_contents_len = int(n)

        def addItem(self, text: str, data: Any = None) -> None:
            self._items.append((str(text), data))
            if self._idx < 0:
                self._idx = 0

        def addItems(self, items: Any) -> None:
            for item in items:
                self.addItem(item, None)

        def clear(self) -> None:
            self._items.clear()
            self._idx = -1

        def count(self) -> int:
            return len(self._items)

        def itemData(self, idx: int) -> Any:
            if 0 <= idx < len(self._items):
                return self._items[idx][1]
            return None

        def setCurrentIndex(self, idx: int) -> None:
            new_idx = int(idx)
            changed = new_idx != self._idx
            self._idx = new_idx
            if changed and not self._is_blocked():
                self.currentIndexChanged.emit(new_idx)
                self._emit_str_sig("currentIndexChanged(int)", new_idx)

        if property_mode:
            @property
            def currentIndex(self) -> int:
                return self._idx

            @property
            def currentData(self) -> Any:
                return self.itemData(self._idx)

            @property
            def currentText(self) -> str:
                return self._items[self._idx][0] if 0 <= self._idx < len(self._items) else ""
        else:
            def currentIndex(self) -> int:  # type: ignore[misc]
                return self._idx

            def currentData(self) -> Any:  # type: ignore[misc]
                return self.itemData(self._idx)

            def currentText(self) -> str:  # type: ignore[misc]
                return self._items[self._idx][0] if 0 <= self._idx < len(self._items) else ""

    class _GroupBox(_BaseWidget):
        def __init__(self, title: str = "") -> None:
            super().__init__()
            self.title = str(title)

    class _Timer:
        def __init__(self, *_args: Any) -> None:
            self.timeout = _FakeSignal()

        def setInterval(self, _ms: int) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    class _FormLayout(_FakeLayout):
        WrapAllRows = "WrapAllRows"

        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            all_form_layouts.append(self)

    qt_mod = types.ModuleType("qt")
    qt_mod.Qt = NS(PlainText="PlainText")
    qt_mod.QWidget = _BaseWidget
    qt_mod.QGroupBox = _GroupBox
    qt_mod.QVBoxLayout = _FakeLayout
    qt_mod.QFormLayout = _FormLayout
    qt_mod.QGridLayout = _FakeLayout
    qt_mod.QLabel = _Label
    qt_mod.QComboBox = _ComboBox
    qt_mod.QSpinBox = lambda: _SpinBox(is_double=False)
    qt_mod.QDoubleSpinBox = lambda: _SpinBox(is_double=True)
    qt_mod.QCheckBox = _CheckBox
    qt_mod.QPushButton = _Button
    qt_mod.QLineEdit = _LineEdit
    qt_mod.QPlainTextEdit = _PlainTextEdit
    qt_mod.QTimer = _Timer
    qt_mod.QFileDialog = NS(
        getExistingDirectory=lambda *_a: "",
        getSaveFileName=lambda *_a: ("" if property_mode else ("", "")),
        getOpenFileName=lambda *_a: ("" if property_mode else ("", "")),
    )

    ctk_mod: Optional[types.ModuleType] = None
    if with_ctk:
        class _Collapsible(_BaseWidget):
            def __init__(self) -> None:
                super().__init__()
                self.text = ""
                self.collapsed = False

        ctk_mod = types.ModuleType("ctk")
        ctk_mod.ctkCollapsibleButton = _Collapsible

    class _MRMLCombo(_BaseWidget):
        def __init__(self) -> None:
            super().__init__()
            self.nodeTypes: List[str] = []
            self.noneEnabled = True
            self.addEnabled = False
            self.removeEnabled = False
            self.selectNodeUponCreation = False

        def setMRMLScene(self, _scene: Any) -> None:
            pass

        def currentNode(self) -> Any:
            return None

    slicer_mod = types.ModuleType("slicer")
    slicer_mod.qMRMLNodeComboBox = _MRMLCombo
    slicer_mod.mrmlScene = object()

    qt_mod._meta = NS(  # type: ignore[attr-defined]
        widgets=all_widgets,
        forms=all_form_layouts,
        editors=all_editors,
        labels=all_labels,
    )
    return qt_mod, ctk_mod, slicer_mod, all_widgets


_MISSING = object()


def _load_isolated_panel_module(
    qt_mod: Optional[types.ModuleType],
    ctk_mod: Optional[types.ModuleType],
    slicer_mod: Optional[types.ModuleType],
):
    """Import fresh ``ImplantVNLib.ui.guide_window_panel`` inside isolated ``sys.modules``."""
    saved: Dict[str, Optional[types.ModuleType]] = {}
    for name in ("qt", "ctk", "slicer"):
        saved[name] = sys.modules.get(name)
    parent_pkg = sys.modules.get("ImplantVNLib")
    saved_parent_ui = getattr(parent_pkg, "ui", _MISSING) if parent_pkg is not None else _MISSING
    saved_ui = {k: v for k, v in sys.modules.items() if k.startswith("ImplantVNLib.ui")}
    for k in list(saved_ui.keys()):
        sys.modules.pop(k, None)
    if parent_pkg is not None and hasattr(parent_pkg, "ui"):
        delattr(parent_pkg, "ui")

    def _apply(name: str, mod: Optional[types.ModuleType]) -> None:
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod

    _apply("qt", qt_mod)
    _apply("ctk", ctk_mod)
    _apply("slicer", slicer_mod)
    gwp = importlib.import_module("ImplantVNLib.ui.guide_window_panel")

    def _cleanup() -> None:
        for k in list(sys.modules.keys()):
            if k.startswith("ImplantVNLib.ui"):
                sys.modules.pop(k, None)
        for k, v in saved_ui.items():
            sys.modules[k] = v
        cur_parent = sys.modules.get("ImplantVNLib")
        if cur_parent is not None:
            if saved_parent_ui is _MISSING:
                if hasattr(cur_parent, "ui"):
                    delattr(cur_parent, "ui")
            else:
                setattr(cur_parent, "ui", saved_parent_ui)
        for name, old_mod in saved.items():
            if old_mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old_mod

    return gwp, _cleanup


@pytest.fixture(scope="module", autouse=True)
def _guard_clean_sys_modules_for_downstream_tests():
    """Guarantee test_v2_222_doctor_qa_e2e.py sees zero leaked qt/slicer/ImplantVNLib.ui modules."""
    pre_ui = {k for k in sys.modules if k.startswith("ImplantVNLib.ui")}
    pre_qt = "qt" in sys.modules
    pre_ctk = "ctk" in sys.modules
    pre_slicer = "slicer" in sys.modules
    yield
    for k in list(sys.modules.keys()):
        if k.startswith("ImplantVNLib.ui") and k not in pre_ui:
            sys.modules.pop(k, None)
    if not pre_qt:
        sys.modules.pop("qt", None)
    if not pre_ctk:
        sys.modules.pop("ctk", None)
    if not pre_slicer:
        sys.modules.pop("slicer", None)


# =============================================================================
# Synthetic Zero-PHI Full-Arch Fixtures
# =============================================================================


# =============================================================================
# 1. Static Safety, Py3.9 AST, Zero Bare Except & Clean-Room Import Checks
# =============================================================================


def test_guide_window_panel_py39_ast_zero_bare_except_and_required_guards() -> None:
    src = _PANEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_PANEL_PATH), feature_version=(3, 9))
    assert '_HAS_QT = hasattr(qt, "QGroupBox")' in src
    assert "from ivn.guide_fit_calibrator import" in src
    assert "Hiệu chuẩn khe hở máy in 3D (Lab Offset)" in src
    assert "/Users/" not in src
    assert "/Applications/Slicer.app" not in src

    bare_excepts = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler) and node.type is None
    ]
    assert bare_excepts == []

    print_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]
    assert print_calls == []


# =============================================================================
# 2. Collapsible Sections, 374px Wrap-Safe & PythonQt Property/Method Modes
# =============================================================================


@pytest.mark.parametrize("property_mode", [True, False])
@pytest.mark.parametrize("with_ctk", [True, False])
def test_sections_start_collapsed_wrap_safe_and_zero_fabrication(
    property_mode: bool,
    with_ctk: bool,
) -> None:
    qt_mod, ctk_mod, slicer_mod, _ = _make_fake_qt_modules(
        property_mode=property_mode,
        with_ctk=with_ctk,
    )
    gwp, cleanup = _load_isolated_panel_module(qt_mod, ctk_mod, slicer_mod)
    try:
        panel = gwp.GuideWindowPanel()
        assert panel.widget is not None
        assert panel.lab_box is not None
        if with_ctk:
            assert panel.lab_box.collapsed is True
            assert panel.lab_box.text == "Hiệu chuẩn khe hở máy in 3D (Lab Offset)"
        else:
            # Pure-Qt fallback toggles visibility cleanly
            assert panel.lab_toggle.checked is False if property_mode else (not panel.lab_toggle.isChecked())
            panel.lab_toggle.click()
            assert panel.lab_toggle.checked is True if property_mode else panel.lab_toggle.isChecked()
            panel.lab_toggle.click()
            assert panel.lab_toggle.checked is False if property_mode else (not panel.lab_toggle.isChecked())

        # 374px wrap-safe guarantees
        meta = qt_mod._meta  # type: ignore[attr-defined]
        assert all(w._min_width <= 300 for w in meta.widgets)
        assert all(w._fixed_width is None or w._fixed_width <= 300 for w in meta.widgets)
        assert panel.lab_status_label.word_wrap is True
        assert panel.lab_status_label.text_format == "PlainText"
        assert all(ed.line_wrap_mode == "WidgetWidth" and ed.read_only is True for ed in meta.editors)
        assert sum(1 for fl in meta.forms if fl.row_wrap_policy == "WrapAllRows") >= 2

        # Zero fabricated physical measurements on startup
        for edit in (
            panel.lab_printer_edit,
            panel.lab_resin_edit,
            panel.lab_resin_lot_edit,
            panel.lab_layer_um_edit,
            panel.lab_meas_x_edit,
            panel.lab_meas_y_edit,
            panel.lab_meas_z_edit,
            panel.lab_meas_bore_edit,
            panel.lab_best_tooth_gap_edit,
        ):
            val = edit.text if property_mode else edit.text()
            assert val == ""
        assert panel.lab_bore_index_combo.itemData(0) is None
        assert panel.lab_export_stl_btn.enabled is False
        assert panel.lab_save_profile_btn.enabled is False

        # Clicking compute immediately fails closed when measurements are blank
        msg = panel.on_compute_calibration_profile()
        assert "Chưa tính được hồ sơ" in msg
        assert panel.active_calibration_profile() is None

        # Idempotent dispose disconnects local signals and clears drafts
        assert len(panel._local_signals) > 0
        panel.dispose()
        assert panel._local_signals == []
        panel.dispose()
        assert panel._local_signals == []
    finally:
        cleanup()


# =============================================================================
# 4. DoD #12 — 3D-Printer Guide Fit Calibrator End-to-End UI Wiring Tests
# =============================================================================


@pytest.mark.parametrize("property_mode", [True, False])
def test_lab_calibrator_coupon_export_profile_roundtrip_and_bore_index_zero(
    tmp_path: Path,
    property_mode: bool,
) -> None:
    qt_mod, ctk_mod, slicer_mod, _ = _make_fake_qt_modules(property_mode=property_mode, with_ctk=True)
    gwp, cleanup = _load_isolated_panel_module(qt_mod, ctk_mod, slicer_mod)
    try:
        panel = gwp.GuideWindowPanel()

        # 1) Sleeve-fit coupon generation & binary STL export (genus=6)
        msg_c1 = panel.on_generate_calibration_coupon()
        c1 = panel.active_calibration_coupon()
        assert c1 is not None and c1.coupon_type == "sleeve_fit_coupon"
        assert c1.genus == len(DEFAULT_BORE_DELTAS_MM)
        assert c1.self_intersection_count == 0
        assert "sleeve_fit_coupon" in msg_c1
        assert panel.lab_export_stl_btn.enabled is True
        topo = verify_watertight_manifold(c1.vertices, c1.faces, expected_genus=c1.genus)
        assert topo["watertight"] is True

        stl_path = tmp_path / "sleeve_coupon.stl"
        sym_stl = tmp_path / "link.stl"
        sym_stl.symlink_to(tmp_path / "missing.stl")
        assert "LỖI" in panel.on_export_calibration_coupon_stl(sym_stl)

        msg_stl = panel.on_export_calibration_coupon_stl(stl_path)
        assert stl_path.is_file()
        assert str(tmp_path) not in msg_stl
        assert "sleeve_coupon.stl" in msg_stl
        raw_header = stl_path.read_bytes()[:80].decode("ascii").strip()
        assert raw_header == STL_COUPON_HEADER_TEXT

        # 2) Tooth-offset gauge generation (genus=0, invalidates previous coupon on switch)
        panel.lab_coupon_type_combo.setCurrentIndex(1)
        assert panel.active_calibration_coupon() is None
        assert panel.lab_export_stl_btn.enabled is False
        msg_c2 = panel.on_generate_calibration_coupon()
        c2 = panel.active_calibration_coupon()
        assert c2 is not None and c2.coupon_type == "tooth_offset_gauge" and c2.genus == 0
        assert "tooth_offset_gauge" in msg_c2
        gauge_stl = tmp_path / "tooth_gauge.stl"
        panel.on_export_calibration_coupon_stl(gauge_stl)
        assert gauge_stl.is_file()

        # 3) Compute profile with Vietnamese decimal comma & best_fit_bore_index == 0 (never dropped!)
        panel.lab_printer_edit.setText("Phrozen Sonic Mini 8K")
        panel.lab_resin_edit.setText("NextDent SG")
        panel.lab_resin_lot_edit.setText("LOT-2026B")
        panel.lab_layer_um_edit.setText("50")
        panel.lab_meas_x_edit.setText("19,90")
        panel.lab_meas_y_edit.setText("19.92")
        panel.lab_meas_z_edit.setText("19,96")
        panel.lab_bore_index_combo.setCurrentIndex(1)  # userData == 0 (-0.05 mm)
        panel.lab_best_tooth_gap_edit.setText("0,15")

        msg_prof = panel.on_compute_calibration_profile()
        assert "Đã tính nháp hồ sơ" in msg_prof
        draft = panel._lab_draft_profile
        assert draft is not None
        assert draft.best_fit_bore_index == 0
        assert draft.best_fit_hole_number == 1
        assert draft.recommended_sleeve_clearance_mm == pytest.approx(DEFAULT_BORE_DELTAS_MM[0])
        assert draft.recommended_tooth_offset_mm == pytest.approx(0.15)
        assert draft.x_scale_compensation == pytest.approx(20.0 / 19.90)
        assert draft.approved is False
        assert draft.review_mode == "draft_lab"
        assert draft.requires_doctor_confirmation is True
        assert panel.lab_save_profile_btn.enabled is True

        # Editing a field invalidates unsaved draft profile
        panel.lab_meas_x_edit.setText("19,90.5")  # ambiguous mixed separator
        assert panel._lab_draft_profile is None
        assert panel.lab_save_profile_btn.enabled is False
        assert "Chưa tính được hồ sơ" in panel.on_compute_calibration_profile()

        # Out-of-bounds shrinkage (> ±3%) fails closed
        panel.lab_meas_x_edit.setText("18.50")
        assert "Chưa tính được hồ sơ" in panel.on_compute_calibration_profile()

        # Restore valid reading, compute, save JSON (zero local path leak)
        panel.lab_meas_x_edit.setText("19.90")
        panel.on_compute_calibration_profile()
        prof_path = tmp_path / "phrozen_nextdent.json"
        msg_save = panel.on_save_calibration_profile(prof_path)
        assert prof_path.is_file()
        assert str(tmp_path) not in msg_save
        assert "phrozen_nextdent.json" in msg_save
        assert panel.active_calibration_profile() is not None

        # Load into a fresh panel instance & verify combo selection/deselection
        panel2 = gwp.GuideWindowPanel()
        msg_load = panel2.on_load_calibration_profile(prof_path)
        assert "Đã chọn hồ sơ" in msg_load
        loaded = panel2.active_calibration_profile()
        assert loaded is not None and loaded.profile_id == draft.profile_id
        assert loaded.approved is False
        panel2.lab_profile_combo.setCurrentIndex(0)
        assert panel2.active_calibration_profile() is None
        panel2.lab_profile_combo.setCurrentIndex(1)
        assert panel2.active_calibration_profile() is not None

        # Tampered JSON is rejected fail-closed
        tampered = json.loads(prof_path.read_text(encoding="utf-8"))
        tampered["approved"] = True
        tampered_path = tmp_path / "tampered.json"
        tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
        assert "LỖI mở hồ sơ" in panel2.on_load_calibration_profile(tampered_path)

        # Reset measurements clears fields without deleting saved/loaded profiles
        panel2.lab_printer_edit.setText("Temp")
        panel2.on_reset_lab_measurements()
        assert (panel2.lab_printer_edit.text if property_mode else panel2.lab_printer_edit.text()) == ""
        assert panel2.active_calibration_profile() is not None
    finally:
        cleanup()


# =============================================================================
# 5. Headless No-Qt (_HAS_QT = False) Compatibility Check
# =============================================================================


def test_headless_no_qt_stub_still_runs_engines_and_returns_none_widget() -> None:
    stub_qt = types.ModuleType("qt")  # lacks QGroupBox -> _HAS_QT is False
    gwp, cleanup = _load_isolated_panel_module(stub_qt, None, None)
    try:
        assert gwp._HAS_QT is False
        panel = gwp.GuideWindowPanel()
        assert panel.widget is None

        assert "sleeve_fit_coupon" in panel.on_generate_calibration_coupon()
        panel.dispose()
    finally:
        cleanup()


# =============================================================================
# 6. Adversarial Pre-Audit Regressions (Stale Lab Save, Strict Parsing, Multi-Lot, PHI/Symlink)
# =============================================================================


def test_lab_calibrator_stale_save_strict_parse_multilot_and_bad_profile_jsons(
    tmp_path: Path,
) -> None:
    qt_mod, ctk_mod, slicer_mod, _ = _make_fake_qt_modules(property_mode=True, with_ctk=True)
    gwp, cleanup = _load_isolated_panel_module(qt_mod, ctk_mod, slicer_mod)
    try:
        panel = gwp.GuideWindowPanel()

        # Populate valid Lot A and save
        panel.lab_printer_edit.setText("Phrozen Sonic Mini 8K")
        panel.lab_resin_edit.setText("NextDent SG")
        panel.lab_resin_lot_edit.setText("LOT-2026A")
        panel.lab_layer_um_edit.setText("50")
        panel.lab_meas_x_edit.setText("19.90")
        panel.lab_meas_y_edit.setText("19.92")
        panel.lab_meas_z_edit.setText("19.96")
        panel.lab_bore_index_combo.setCurrentIndex(1)  # 0 (-0.05 mm)
        panel.lab_best_tooth_gap_edit.setText("0.15")
        assert "Đã tính nháp hồ sơ" in panel.on_compute_calibration_profile()
        lot_a_path = tmp_path / "lot_a.json"
        assert "Đã lưu hồ sơ" in panel.on_save_calibration_profile(lot_a_path)
        assert panel.lab_save_profile_btn.enabled is True

        # Editing measurements after save disables Save and blocks silent stale re-save!
        panel.lab_meas_x_edit.setText("19.85")
        assert panel.lab_save_profile_btn.enabled is False
        stale_path = tmp_path / "stale_overwrite.json"
        assert "Chưa tính lại hồ sơ" in panel.on_save_calibration_profile(stale_path)
        assert not stale_path.exists()

        # Reject underscores and non-ASCII digits in decimal text
        panel.lab_meas_x_edit.setText("1_9.90")
        assert "Chưa tính được hồ sơ" in panel.on_compute_calibration_profile()
        panel.lab_meas_x_edit.setText("١٩.٩٠")
        assert "Chưa tính được hồ sơ" in panel.on_compute_calibration_profile()
        panel.lab_meas_x_edit.setText("19.90")

        # Reject float bore_idx_raw (would otherwise truncate 0.9 -> 0)
        panel.lab_bore_index_combo.addItem("Bad float", 0.9)
        panel.lab_bore_index_combo.setCurrentIndex(panel.lab_bore_index_combo.count() - 1)
        assert "Chưa tính được hồ sơ" in panel.on_compute_calibration_profile()
        panel.lab_bore_index_combo.setCurrentIndex(1)

        # Save Lot B (same printer/resin/layer_um) -> both lots stay distinct and labeled!
        panel.lab_resin_lot_edit.setText("LOT-2026B")
        panel.lab_meas_x_edit.setText("19.94")
        assert "Đã tính nháp hồ sơ" in panel.on_compute_calibration_profile()
        lot_b_path = tmp_path / "lot_b.json"
        assert "Đã lưu hồ sơ" in panel.on_save_calibration_profile(lot_b_path)
        assert panel.lab_profile_combo.count() == 3  # blank + Lot A + Lot B
        combo_labels = [panel.lab_profile_combo._items[i][0] for i in range(panel.lab_profile_combo.count())]
        assert any("LOT-2026A" in lbl for lbl in combo_labels)
        assert any("LOT-2026B" in lbl for lbl in combo_labels)
        # Ambiguous profile_id lookup across two lots fails closed
        shared_pid = panel.active_calibration_profile().profile_id
        assert "trùng mã" in panel.on_select_calibration_profile(shared_pid)
        assert panel.active_calibration_profile() is None

        # Symlink, dangling symlink, symlinked parent, corrupt JSON, duplicate keys,
        # review_mode promotion, and PHI contamination MUST all fail closed
        sym_prof = tmp_path / "sym_prof.json"
        sym_prof.symlink_to(lot_a_path)
        assert "LỖI mở hồ sơ" in panel.on_load_calibration_profile(sym_prof)

        dangling = tmp_path / "dangling.json"
        dangling.symlink_to(tmp_path / "missing.json")
        assert "LỖI mở hồ sơ" in panel.on_load_calibration_profile(dangling)

        real_dir = tmp_path / "real_dir"
        real_dir.mkdir()
        (real_dir / "ok.json").write_text(lot_a_path.read_text(encoding="utf-8"), encoding="utf-8")
        sym_dir = tmp_path / "sym_dir"
        sym_dir.symlink_to(real_dir)
        assert "LỖI mở hồ sơ" in panel.on_load_calibration_profile(sym_dir / "ok.json")

        corrupt = tmp_path / "corrupt.json"
        corrupt.write_text("{not valid json", encoding="utf-8")
        assert "LỖI mở hồ sơ" in panel.on_load_calibration_profile(corrupt)

        dup = tmp_path / "dup.json"
        raw_obj = json.loads(lot_a_path.read_text(encoding="utf-8"))
        dup_text = lot_a_path.read_text(encoding="utf-8").replace(
            '"approved": false,',
            '"approved": false,\n  "approved": false,',
            1,
        )
        assert dup_text != lot_a_path.read_text(encoding="utf-8")
        dup.write_text(dup_text, encoding="utf-8")
        assert "LỖI mở hồ sơ" in panel.on_load_calibration_profile(dup)

        promoted = dict(raw_obj, review_mode="verified")
        promoted_path = tmp_path / "promoted.json"
        promoted_path.write_text(json.dumps(promoted), encoding="utf-8")
        assert "LỖI mở hồ sơ" in panel.on_load_calibration_profile(promoted_path)

        phi_obj = dict(raw_obj, resin_lot_id="0912345678")
        phi_path = tmp_path / "phi.json"
        phi_path.write_text(json.dumps(phi_obj), encoding="utf-8")
        assert "LỖI mở hồ sơ" in panel.on_load_calibration_profile(phi_path)

        phi_name = dict(raw_obj, printer_model="PatientName: Nguyen Van A")
        phi_name_path = tmp_path / "phi_name.json"
        phi_name_path.write_text(json.dumps(phi_name), encoding="utf-8")
        assert "LỖI mở hồ sơ" in panel.on_load_calibration_profile(phi_name_path)
    finally:
        cleanup()
