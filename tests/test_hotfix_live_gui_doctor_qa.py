"""Regression tests for HOTFIX-LIVE-GUI-DOCTOR-QA (live 3D Slicer 5.8.1 Doctor-QA #222).

Covers:
(a) PythonQt property-vs-method safety in scripts/doctor_qa_e2e.py (dp.table.rowCount,
    log_model.rowCount, shell._tabs.count/currentIndex, label text, cancel_btn.visible)
    plus AST audit preventing zero-arg calls on Qt Q_PROPERTY getters.
(b) main_shell catalog path sanitization (zero 'file file' duplicate across _sanitize_catalog_path_note,
    _format_clinician_missing_note, and _set_status).
(c) MultiImplantPanel busy/progress indicator visibility for multi_papilla_qc and multi_bridge_qc
    (matching S3-PERF-1 Step 6 pattern, cleanly restored/cleared on finish/cancel/error/stale/dispose)
    and Doctor-QA _has_progress_indicator() / FreezeDetector integration.
"""
from __future__ import annotations

import ast
from concurrent.futures import Future
from pathlib import Path
import re
import sys
from typing import Any
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
SLICER_EXT = ROOT / "slicer" / "ImplantVN"
for _entry in (str(ROOT), str(SCRIPTS_DIR), str(SLICER_EXT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import doctor_qa_e2e as dqa  # noqa: E402
from ivn.phi_f06_guard import has_explicit_phi_text  # noqa: E402

_CLEANUP_EXACT_MODULES = frozenset({"ImplantVNLib", "qt", "ctk", "slicer"})
_CLEANUP_PREFIX_MODULES = ("ImplantVNLib.", "qt.", "ctk.", "slicer.", "slicer_")


def _is_ui_or_slicer_module(name: str) -> bool:
    return name in _CLEANUP_EXACT_MODULES or name.startswith(_CLEANUP_PREFIX_MODULES)


@pytest.fixture(scope="module", autouse=True)
def _restore_ui_and_slicer_sys_modules():
    """Keep ImplantVNLib/qt/ctk/slicer module imports from leaking past this test module."""
    before = {k: v for k, v in sys.modules.items() if _is_ui_or_slicer_module(k)}
    try:
        yield
    finally:
        for name in list(sys.modules):
            if _is_ui_or_slicer_module(name) and name not in before:
                sys.modules.pop(name, None)
        for name, mod in before.items():
            sys.modules[name] = mod


class _FakeLabel:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.tooltip = ""

    def setText(self, value: str) -> None:
        self.text = str(value)

    def setToolTip(self, value: str) -> None:
        self.tooltip = str(value)


class _FakeTimer:
    def __init__(self) -> None:
        self.active = False

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False


class _FakeReport:
    def __init__(self) -> None:
        self.plainText = ""

    def toPlainText(self) -> str:
        return self.plainText

    def setPlainText(self, value: str) -> None:
        self.plainText = str(value)

    def clear(self) -> None:
        self.plainText = ""


def _sample_pose(x_mm: float) -> Any:
    from ImplantVNLib.logic.implant_edit import EditPose

    return EditPose(
        platform_lps=(x_mm, 5.0, 5.0),
        axis_lps=(0.0, 0.0, -1.0),
        diameter_mm=4.0,
        length_mm=10.0,
        catalog_ref=None,
    )


def _bare_multi_panel() -> Any:
    from ImplantVNLib.ui import multi_implant_panel as multi_ui

    panel = object.__new__(multi_ui.MultiImplantPanel)
    panel._disposed = False
    panel.editors = {
        45: NS(current_pose=_sample_pose(3.0)),
        46: NS(current_pose=_sample_pose(10.0)),
    }
    panel.nodes = {"buccal": NS(currentNode=lambda: None)}
    panel.bundle = NS(pathway="mandible", is_real=False)
    panel.session = NS(gate=NS(graph=None))
    panel.step = NS(future=None, result=None, invalidate=Mock(), dispose=Mock())
    panel.timer = _FakeTimer()
    panel._observers = []
    panel.preview_node = None
    panel.report = _FakeReport()
    panel.status = _FakeLabel()
    panel.papilla_label = _FakeLabel()
    panel.allonx_label = _FakeLabel()
    panel._papilla_future = None
    panel._papilla_cancel = None
    panel._papilla_prev_label_text = None
    panel.papilla_qc_bundle = None
    panel.papilla_qc_error = None
    panel._allonx_future = None
    panel._allonx_cancel = None
    panel._allonx_prev_label_text = None
    panel._allonx_generation = 0
    panel._allonx_submitted_gen = None
    panel.allonx_qc_bundles = multi_ui._empty_allonx_bundles()
    panel._allonx_raw_bundles = {}
    panel.prosthetic_mode = NS(currentData=multi_ui.MODE_FIXED_BRIDGE)
    panel.cantilever_left_spin = NS(value=0.0)
    panel.cantilever_right_spin = NS(value=0.0)
    return panel


# ---------------------------------------------------------------------------
# (a) PythonQt int property vs callable method safety + AST audit
# ---------------------------------------------------------------------------
def test_qt_attr_helpers_handle_pythonqt_properties_and_callables() -> None:
    assert dqa._qt_int(NS(rowCount=3), "rowCount", 0) == 3
    assert dqa._qt_int(NS(rowCount=lambda: 4), "rowCount", 0) == 4
    assert dqa._qt_int(NS(rowCount=0), "rowCount", 5) == 0
    assert dqa._qt_int(NS(rowCount=None), "rowCount", 2) == 2
    assert dqa._qt_int(NS(), "rowCount", 7) == 7

    assert dqa._qt_int(NS(count=2), "count", 0) == 2
    assert dqa._qt_int(NS(count=lambda: 5), "count", 0) == 5
    assert dqa._qt_int(NS(currentIndex=1), "currentIndex", -1) == 1
    assert dqa._qt_int(NS(currentIndex=lambda: 0), "currentIndex", -1) == 0

    assert dqa._qt_attr_value(NS(text="Đang tính..."), "text", "") == "Đang tính..."
    assert dqa._qt_attr_value(NS(text=lambda: "Đang đánh giá"), "text", "") == "Đang đánh giá"
    assert dqa._qt_attr_value(NS(visible=True), "visible", False) is True
    assert dqa._qt_attr_value(NS(visible=lambda: True), "visible", False) is True


def test_doctor_qa_e2e_has_zero_pythonqt_qproperty_method_calls() -> None:
    """Guard scripts/doctor_qa_e2e.py against calling PythonQt Q_PROPERTY getters as methods."""
    source = (SCRIPTS_DIR / "doctor_qa_e2e.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    # Names that PythonQt exposes as properties on QWidget/QTableWidget/QTabWidget/QComboBox/etc.
    forbidden_zero_arg_calls = {
        "rowCount",
        "columnCount",
        "count",
        "text",
        "value",
        "isChecked",
        "checked",
        "isVisible",
        "visible",
        "isEnabled",
        "enabled",
        "currentIndex",
        "currentText",
        "currentData",
        "currentRow",
        "currentColumn",
        "title",
        "windowTitle",
        "objectName",
        "collapsed",
        "plainText",
        "applicationVersion",
    }
    offenders = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in forbidden_zero_arg_calls
            and len(node.args) == 0
            and not node.keywords
        ):
            offenders.append(f"L{node.lineno}:{ast.unparse(node)}")
    assert offenders == [], f"PythonQt Q_PROPERTY called as method: {offenders}"


def test_scan_error_log_delta_accepts_int_property_and_callable_rowcount() -> None:
    for row_count in (2, lambda: 2):
        log_model = NS(
            rowCount=row_count,
            index=lambda r, c: (r, c),
            data=lambda idx: {
                1: "WARNING" if idx[0] == 0 else "ERROR",
                2: "VTK" if idx[0] == 1 else "Qt",
                3: "Synthetic test message",
            }[idx[1]],
        )
        runner = object.__new__(dqa._InSlicerDoctorQARunner)
        runner.slicer = NS(app=NS(errorLogModel=lambda m=log_model: m))
        runner.auditor = dqa.PhiF06UiAuditor()
        runner._error_log_cursor = 0
        runner.error_counters = {
            "qt_warning_count": 0,
            "qt_critical_count": 0,
            "vtk_error_count": 0,
            "python_traceback_count": 0,
            "unexpected_modal_count": 0,
            "sanitized_error_samples": [],
        }
        runner._scan_error_log_delta()
        assert runner.error_counters["qt_warning_count"] == 1
        assert runner.error_counters["vtk_error_count"] == 1
        assert runner._error_log_cursor == 2


# ---------------------------------------------------------------------------
# (b) main_shell status sanitization — zero duplicate 'file file'
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "không có file config/catalogs/real_catalog.local.json",
            "không có file cấu hình catalog hãng tại máy",
        ),
        (
            "không có file  config/catalogs/real_catalog.local.json",
            "không có file cấu hình catalog hãng tại máy",
        ),
        (
            "File config/catalogs/real_catalog.local.json không tồn tại",
            "File cấu hình catalog hãng tại máy không tồn tại",
        ),
        (
            "Thiếu config/catalogs/real_catalog.local.json",
            "Thiếu file cấu hình catalog hãng tại máy",
        ),
        (
            "Thiếu catalog implant tại máy: config/catalogs/real_catalog.local.json",
            "Thiếu catalog implant thật tại máy (cần nạp file cấu hình catalog hãng)",
        ),
        (
            "thiếu profile config/catalogs/real_catalog.local.json",
            "thiếu profile file cấu hình catalog hãng tại máy",
        ),
    ],
)
def test_main_shell_catalog_sanitization_never_duplicates_file(raw: str, expected: str) -> None:
    from ImplantVNLib.ui import main_shell as ms

    cleaned = ms._sanitize_catalog_path_note(raw)
    assert cleaned == expected
    assert re.search(r"\bfile\s+file\b", cleaned, re.IGNORECASE) is None
    assert "config/catalogs/real_catalog.local.json" not in cleaned
    assert not has_explicit_phi_text(cleaned)

    # _format_clinician_missing_note path
    missing_cleaned = ms._format_clinician_missing_note(7, raw)
    assert missing_cleaned == "Thiếu để dùng đầy đủ: " + expected
    assert re.search(r"\bfile\s+file\b", missing_cleaned, re.IGNORECASE) is None

    # ImplantVNShellView._set_status path
    shell = object.__new__(ms.ImplantVNShellView)
    shell._status_label = _FakeLabel()
    shell.chairside = NS(show_message=Mock())
    shell._set_status(raw)
    assert shell._status_label.text == expected
    assert shell._status_label.tooltip == expected
    assert re.search(r"\bfile\s+file\b", shell._status_label.text, re.IGNORECASE) is None
    shell.chairside.show_message.assert_called_once_with(expected)


# ---------------------------------------------------------------------------
# (c) multi_papilla_qc & multi_bridge_qc busy/progress indicator visibility
# ---------------------------------------------------------------------------
def test_multi_papilla_busy_label_set_and_cleaned_across_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.logic import multi_implant_step as multi_step
    from ImplantVNLib.logic import papilla_platform_step as papilla_step
    from ImplantVNLib.ui import multi_implant_panel as multi_ui

    panel = _bare_multi_panel()
    bone_lm = NS(
        array=np.ones((2, 2, 2), dtype=np.uint8),
        ijk_to_lps=np.eye(4, dtype=np.float64),
        spacing_mm=(1.0, 1.0, 1.0),
    )
    monkeypatch.setattr(multi_step, "anatomy", lambda _b, _c: NS(bone=bone_lm))
    futures = []

    def fake_submit(_fn, *_args):
        fut: Future = Future()
        futures.append(fut)
        return fut

    monkeypatch.setattr(multi_ui._PAPILLA_EXECUTOR, "submit", fake_submit)

    # 1. Start sets visible Vietnamese busy label; None result restores previous idle label.
    panel.papilla_label.setText("Nhãn trước")
    panel._start_papilla_qc(object())
    assert panel.papilla_label.text == "Đang tính..."
    futures[-1].set_result(None)
    panel._publish_papilla()
    assert panel.papilla_label.text == "Nhãn trước"
    assert panel._papilla_prev_label_text is None

    # 2. Explicit cancel clears busy label to "" (never leaves busy text or stale PASS).
    panel.papilla_label.setText("QC cũ: PASS")
    panel._start_papilla_qc(object())
    assert panel.papilla_label.text == "Đang tính..."
    panel._cancel_papilla()
    assert panel.papilla_label.text == ""
    assert panel._papilla_prev_label_text is None

    # 3. Worker exception replaces busy label with QC_UNAVAILABLE (fail closed, not stuck).
    panel._start_papilla_qc(object())
    assert panel.papilla_label.text == "Đang tính..."
    futures[-1].set_exception(RuntimeError("boom"))
    panel._publish_papilla()
    assert panel.papilla_label.text == papilla_step.format_papilla_platform_qc_status(
        None, error_code="QC_UNAVAILABLE"
    )
    assert "Đang tính" not in panel.papilla_label.text

    # 4. Success replaces busy label with formatted QC status.
    monkeypatch.setattr(
        papilla_step,
        "attach_papilla_platform_qc_diagnostics",
        lambda worker_bundle, **_kw: worker_bundle,
    )
    monkeypatch.setattr(
        papilla_step,
        "format_papilla_platform_qc_status",
        lambda bundle, error_code=None: "QC_UNKNOWN" if error_code else f"QC gai nướu: {bundle['status']}",
    )
    panel._start_papilla_qc(object())
    assert panel.papilla_label.text == "Đang tính..."
    futures[-1].set_result({"status": "PASS"})
    panel._publish_papilla()
    assert panel.papilla_label.text == "QC gai nướu: PASS"
    assert panel._papilla_prev_label_text is None

    # 5. Cancelled event detected in _publish_papilla clears busy text instead of sticking.
    panel._start_papilla_qc(object())
    assert panel.papilla_label.text == "Đang tính..."
    panel._papilla_cancel.set()
    futures[-1].set_result({"status": "PASS"})
    panel._publish_papilla()
    assert panel.papilla_label.text == ""

    # 6. Synchronous submit error clears busy state and shows QC_UNAVAILABLE.
    monkeypatch.setattr(
        multi_ui._PAPILLA_EXECUTOR,
        "submit",
        Mock(side_effect=RuntimeError("executor down")),
    )
    panel._start_papilla_qc(object())
    assert panel._papilla_future is None
    assert panel._papilla_prev_label_text is None
    assert panel.papilla_label.text == "QC_UNKNOWN"


def test_multi_allonx_busy_label_set_and_cleaned_across_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import multi_implant_panel as multi_ui

    panel = _bare_multi_panel()
    futures = []

    def fake_submit(_fn, *_args):
        fut: Future = Future()
        futures.append(fut)
        return fut

    monkeypatch.setattr(multi_ui._ALLONX_EXECUTOR, "submit", fake_submit)

    # 1. Start sets "Đang tính..."; empty {} restores idle text.
    panel._start_allonx_qc()
    assert panel.allonx_label.text == "Đang tính..."
    futures[-1].set_result({})
    panel._publish_allonx()
    assert panel.allonx_label.text == ""

    # 2. Dict with unrecognized keys clears stuck "Đang tính..." instead of hanging forever.
    panel._start_allonx_qc()
    assert panel.allonx_label.text == "Đang tính..."
    futures[-1].set_result({"unrecognized_key": {"status": "UNKNOWN"}})
    panel._publish_allonx()
    assert panel.allonx_label.text == ""

    # 3. Worker exception shows UNKNOWN status (fail closed, not stuck on "Đang tính...").
    panel._start_allonx_qc()
    assert panel.allonx_label.text == "Đang tính..."
    futures[-1].set_exception(RuntimeError("boom"))
    panel._publish_allonx()
    assert "UNKNOWN" in panel.allonx_label.text
    assert "Đang tính" not in panel.allonx_label.text

    # 4. Stale generation clears busy text cleanly and never applies stale result.
    panel._start_allonx_qc()
    assert panel.allonx_label.text == "Đang tính..."
    old_gen = panel._allonx_submitted_gen
    panel._allonx_generation += 1
    futures[-1].set_result({"mua_drawpath": {"error": "QC_UNAVAILABLE"}})
    panel._allonx_submitted_gen = old_gen
    panel._publish_allonx()
    assert panel.allonx_label.text == ""

    # 5. Valid result replaces busy label with formatted summary badge.
    panel._start_allonx_qc()
    assert panel.allonx_label.text == "Đang tính..."
    futures[-1].set_result({"mua_drawpath": {"error": "QC_UNAVAILABLE"}})
    panel._publish_allonx()
    assert "QC đa trụ" in panel.allonx_label.text
    assert "Đang tính" not in panel.allonx_label.text

    # 6. Cancel clears busy text cleanly.
    panel._start_allonx_qc()
    assert panel.allonx_label.text == "Đang tính..."
    panel._cancel_allonx()
    assert panel.allonx_label.text == ""


def test_doctor_qa_progress_indicator_detects_multi_panel_and_avoids_false_freeze() -> None:
    def _runner_with_multi(status_text="", papilla_text="", allonx_text="", callable_text=False):
        def _lbl(txt: str):
            return NS(text=(lambda t=txt: t)) if callable_text else NS(text=txt)

        mp = NS(
            status=_lbl(status_text),
            papilla_label=_lbl(papilla_text),
            allonx_label=_lbl(allonx_text),
        )
        shell = NS(
            chairside=NS(cancel_btn=NS(visible=False)),
            _status_label=NS(text=""),
            guide_export_panel=None,
            prosthetic_panel=None,
            implant_edit_panel=NS(autoplan_label=NS(text=""), multi_panel=mp),
        )
        runner = object.__new__(dqa._InSlicerDoctorQARunner)
        runner.cw = NS(shell=shell)
        return runner

    assert _runner_with_multi()._has_progress_indicator() is False
    assert _runner_with_multi(status_text="Đang đánh giá · An toàn UNKNOWN")._has_progress_indicator() is True
    assert _runner_with_multi(papilla_text="Đang tính...")._has_progress_indicator() is True
    assert _runner_with_multi(allonx_text="Đang tính...")._has_progress_indicator() is True
    assert _runner_with_multi(papilla_text="Đang tính...", callable_text=True)._has_progress_indicator() is True

    # FreezeDetector matches live timings from Doctor-QA #222 (8.3s papilla, 16.8s bridge).
    fd = dqa.FreezeDetector()
    ev_pap_busy = fd.record(
        action_id="persona_a.real_lower.multi_papilla_qc",
        persona="persona_a",
        case_key="real_lower",
        wall_elapsed_ms=8300.0,
        main_thread_sync_block_ms=29.9,
        progress_indicator_visible=_runner_with_multi(papilla_text="Đang tính...")._has_progress_indicator(),
    )
    ev_bridge_busy = fd.record(
        action_id="persona_a.real_lower.multi_bridge_qc",
        persona="persona_a",
        case_key="real_lower",
        wall_elapsed_ms=16800.0,
        main_thread_sync_block_ms=6.7,
        progress_indicator_visible=_runner_with_multi(
            status_text="Đang đánh giá · An toàn UNKNOWN", allonx_text="Đang tính..."
        )._has_progress_indicator(),
    )
    assert ev_pap_busy.ui_freeze_alert is False
    assert ev_bridge_busy.ui_freeze_alert is False
    assert fd.alerts == []

    # Without busy indicator, >3000ms wall wait MUST still raise async_wait_unannounced!
    ev_silent = fd.record(
        action_id="persona_a.real_lower.multi_papilla_qc",
        persona="persona_a",
        case_key="real_lower",
        wall_elapsed_ms=8300.0,
        main_thread_sync_block_ms=29.9,
        progress_indicator_visible=_runner_with_multi()._has_progress_indicator(),
    )
    assert ev_silent.ui_freeze_alert is True
    assert fd.alerts[-1]["reason"] == "async_wait_unannounced"


# ---------------------------------------------------------------------------
# (d) Vision QA #222 follow-up: 5 live-GUI fixes
# ---------------------------------------------------------------------------
def test_chairside_open_drill_protocol_keeps_drill_box_expanded_in_full_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import chairside_panel as cp

    class _Box:
        def __init__(self, collapsed: bool = True) -> None:
            self.collapsed = collapsed
            self.visible = False

        def setVisible(self, flag: bool) -> None:
            self.visible = bool(flag)

    class _FocusTarget:
        def __init__(self, parent: Any = None) -> None:
            self._parent = parent
            self.focused = False

        def setFocus(self) -> None:
            self.focused = True

        def parentWidget(self) -> Any:
            return self._parent

    outer_scroll = NS(visible=True, ensureWidgetVisible=Mock(), parentWidget=lambda: None)
    basic_scroll = NS(visible=False, ensureWidgetVisible=Mock(), parentWidget=lambda: None)
    drill_box = _Box(collapsed=True)
    drill_kit = _FocusTarget(parent=outer_scroll)
    refresh_drill = Mock()

    def _make_chair(*, advanced: bool) -> Any:
        session = NS(
            demo_bundle=object(),
            current_step=7,
            layers=NS(mode="clinician"),
            gate=NS(is_intake_blocked=False),
        )
        guide = NS(
            drill_box=drill_box,
            drill_kit=drill_kit,
            drill_panel=None,
            _drill_available=lambda: True,
            _refresh_drill=refresh_drill,
        )
        shell = NS(
            _loading=False,
            _closing=False,
            _set_status=Mock(),
            _on_select_step=lambda _i: None,
            guide_export_panel=guide,
        )
        chair = object.__new__(cp.ChairsidePanel)
        chair.session = session
        chair.shell = shell
        chair.page = 1
        chair.tool = None
        chair.advanced = NS(checked=advanced)
        chair.quick_toggle = NS(setChecked=Mock())
        chair._quick_box = drill_box  # simulate stale binding from prior Basic mode
        chair.scroll = basic_scroll
        chair.show_message = Mock()
        chair.refresh = lambda: chair._close_quick() if advanced else None
        return chair

    pending_callbacks = []
    monkeypatch.setitem(
        sys.modules,
        "qt",
        NS(QTimer=NS(singleShot=lambda _ms, fn: pending_callbacks.append(fn))),
    )

    # Full 9-step mode: must NOT bind _quick_box, must stay expanded after refresh/_close_quick,
    # and must scroll the visible outer scroll area instead of hidden Basic scroll.
    chair_full = _make_chair(advanced=True)
    assert chair_full.open_drill_protocol() is True
    assert chair_full._quick_box is None
    assert drill_box.collapsed is False
    assert drill_box.visible is True
    assert drill_kit.focused is True
    for cb in pending_callbacks:
        cb()
    outer_scroll.ensureWidgetVisible.assert_called_once_with(drill_kit)
    basic_scroll.ensureWidgetVisible.assert_not_called()

    # Basic mode: still binds _quick_box so closing quick view collapses drill_box.
    pending_callbacks.clear()
    drill_box.collapsed = True
    chair_basic = _make_chair(advanced=False)
    chair_basic._quick_box = None
    chair_basic.open_tool = lambda step: (
        setattr(chair_basic, "tool", step),
        setattr(chair_basic.session, "current_step", step),
    )
    chair_basic.refresh = Mock()
    assert chair_basic.open_drill_protocol() is True
    assert chair_basic._quick_box is drill_box
    assert drill_box.collapsed is False
    chair_basic._close_quick()
    assert drill_box.collapsed is True
    assert chair_basic._quick_box is None


def test_guide_export_panel_layout_wrapping_none_display_and_escaped_ampersands() -> None:
    src = (
        ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "guide_export_panel.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Verify WrapAllRows callable guard, noneDisplay, full-row draw button, stacked dx/dy/dz, and '&&' escaping.
    assert 'callable(getattr(form, "setRowWrapPolicy", None))' in src
    assert 'callable(getattr(directions, "setRowWrapPolicy", None))' in src
    assert 'combo.noneDisplay = "Chưa chọn (không dùng)"' in src
    assert 'form.addRow(draw)' in src
    assert 'form.addRow("", draw)' not in src
    assert "target_form.addRow(axis_label, spin)" in src
    assert "spin.setDecimals(3)" in src
    assert src.count("setRowWrapPolicy(qt.QFormLayout.WrapAllRows)") >= 3

    expected_escaped = (
        "Hướng lắp máng && vùng lẹm (Undercut · NHÁP)",
        "Kiểm hướng lắp && vùng lẹm",
        "Kiểm tra sleeve offset && khe hở ống dẫn",
        "Trình tự mũi khoan && Cữ 3D · NHÁP",
    )
    for literal in expected_escaped:
        assert literal in src

    # Ensure none of those 4 labels have an unescaped single '&'.
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if any(tok in val for tok in ("Hướng lắp máng", "Kiểm hướng lắp", "Kiểm tra sleeve offset", "Trình tự mũi khoan")):
                if "&" in val:
                    assert re.search(r"(?<!&)&(?!&)", val) is None, f"Unescaped '&' in {val!r}"


def test_prosthetic_panel_groupbox_title_is_short_with_wrapped_subtitle() -> None:
    src = (
        ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "prosthetic_panel.py"
    ).read_text(encoding="utf-8")
    assert 'qt.QGroupBox("Phục hình · NHÁP nghiên cứu")' in src
    assert 'qt.QLabel("Margin → đáy mão → mão trên Ti-base + kênh vít")' in src
    assert "subtitle.setWordWrap(True)" in src
    assert len("Phục hình · NHÁP nghiên cứu") <= 32


def test_multi_implant_quiets_auxiliary_markups_display_nodes_only() -> None:
    from ImplantVNLib.ui import multi_implant_panel as multi_ui

    def _make_node():
        disp = NS(
            SetTextScale=Mock(),
            SetPropertiesLabelVisibility=Mock(),
            SetPointLabelsVisibility=Mock(),
        )
        return NS(GetDisplayNode=lambda: disp), disp

    for aux_key in ("axis", "samples", "centers"):
        node, disp = _make_node()
        multi_ui._quiet_markups_display(node, aux_key)
        disp.SetTextScale.assert_called_once_with(0.0)
        disp.SetPropertiesLabelVisibility.assert_called_once_with(False)
        disp.SetPointLabelsVisibility.assert_called_once_with(False)

    # Non-auxiliary markups stay untouched.
    buccal_node, buccal_disp = _make_node()
    multi_ui._quiet_markups_display(buccal_node, "buccal")
    buccal_disp.SetTextScale.assert_not_called()
    buccal_disp.SetPropertiesLabelVisibility.assert_not_called()
    buccal_disp.SetPointLabelsVisibility.assert_not_called()

    # Missing display node / missing methods do not crash.
    multi_ui._quiet_markups_display(NS(GetDisplayNode=lambda: None), "axis")
    multi_ui._quiet_markups_display(NS(GetDisplayNode=lambda: NS()), "samples")

    # _on_aux_node_changed silences selected node and invalidates panel state.
    panel = _bare_multi_panel()
    panel.invalidate = Mock()
    aux_node, aux_disp = _make_node()
    panel._on_aux_node_changed("samples", aux_node, None)
    aux_disp.SetTextScale.assert_called_once_with(0.0)
    aux_disp.SetPropertiesLabelVisibility.assert_called_once_with(False)
    aux_disp.SetPointLabelsVisibility.assert_called_once_with(False)
    panel.invalidate.assert_called_once_with()


def test_main_shell_select_step_concise_status_and_load_demo_repaints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import main_shell as ms

    raw_note = (
        "Bước 7 đang khóa vì thiếu dữ liệu: Bước 7 (Ứng viên implant) còn thiếu: "
        "không có file config/catalogs/real_catalog.local.json"
    )
    shell = object.__new__(ms.ImplantVNShellView)
    shell._loading = False
    shell._closing = False
    shell._status_label = _FakeLabel()
    shell.chairside = None
    shell.decision_panel = NS(clear=Mock())
    shell.session = NS(
        demo_mode=True,
        demo_scene=None,
        layers=NS(mode="clinician"),
        select_step=Mock(),
        missing_note=lambda _idx: raw_note,
    )
    shell._step_open_or_explain = lambda _idx: True
    shell._auto_adjust_bone_opacity_for_step = Mock()
    shell.refresh = Mock()

    shell._on_select_step(7)
    status_text = shell._status_label.text
    assert status_text.startswith("Đang mở Bước 7.")
    assert "Bước 7 đang khóa" not in status_text
    assert "config/catalogs/real_catalog.local.json" not in status_text
    assert re.search(r"\bfile\s+file\b", status_text, re.IGNORECASE) is None
    assert len(status_text) < 90

    # _on_load_demo must repaint + processEvents right after "Đang nạp ca..." BEFORE demo_loader runs.
    events = []
    status_repaint = Mock(side_effect=lambda: events.append(("repaint", shell._status_label.text)))
    shell._status_label.repaint = status_repaint
    fake_qt = NS(QApplication=NS(processEvents=lambda: events.append(("processEvents", shell._status_label.text))))
    monkeypatch.setattr(ms, "qt", fake_qt)
    shell._demo_case_combo = NS(currentData="real_lower")
    shell.demo_loader = lambda key: events.append(("demo_loader", key))
    shell._before_case_change = Mock()
    shell._bind_session_case = Mock()
    shell._loaded_disclaimer = lambda: "DEMO"
    shell.session.is_real_case = lambda: True

    shell._on_load_demo()
    assert events[0][0] == "repaint"
    assert "Đang nạp ca REAL_LOWER" in events[0][1]
    assert events[1][0] == "processEvents"
    assert events[2] == ("demo_loader", "real_lower")


def test_preaudit_p2_hardening_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.ui import chairside_panel as cp
    from ImplantVNLib.ui import main_shell as ms
    from ImplantVNLib.ui import multi_implant_panel as multi_ui

    # 1. ChairsidePanel.open_drill_protocol: cyclic parentWidget, missing scroll/_quick_box,
    #    non-callable setVisible, disposed guide, and can_drill=False stale _quick_box cleanup.
    class _CyclicWidget:
        def __init__(self) -> None:
            self.setVisible = True  # non-callable mock attr
            self.collapsed = True

        def parentWidget(self) -> Any:
            return self

        def setFocus(self) -> None:
            return None

    pending: list[Any] = []
    monkeypatch.setitem(
        sys.modules,
        "qt",
        NS(QTimer=NS(singleShot=lambda _ms, fn: pending.append(fn))),
    )
    cyclic_box = _CyclicWidget()
    guide = NS(
        drill_box=cyclic_box,
        drill_kit=None,
        drill_panel=None,
        _disposed=False,
        _drill_available=lambda: True,
        _refresh_drill=Mock(),
    )
    shell = NS(
        _loading=False,
        _closing=False,
        _set_status=Mock(),
        _on_select_step=lambda _i: None,
        guide_export_panel=guide,
    )
    chair = object.__new__(cp.ChairsidePanel)
    chair.session = NS(
        demo_bundle=object(),
        current_step=7,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False),
    )
    chair.shell = shell
    chair.page = 1
    chair.tool = None
    chair.advanced = NS(checked=True)
    chair.show_message = Mock()
    chair.refresh = Mock()
    # Missing _quick_box and missing scroll must not crash; cyclic parentWidget must terminate.
    assert chair.open_drill_protocol() is True
    for cb in pending:
        cb()
    # Disposed guide skips reveal without calling parentWidget/ensureWidgetVisible.
    pending.clear()
    chair.scroll = NS(ensureWidgetVisible=Mock())
    assert chair.open_drill_protocol() is True
    guide._disposed = True
    for cb in pending:
        cb()
    chair.scroll.ensureWidgetVisible.assert_not_called()
    # can_drill=False in Full mode clears stale _quick_box referencing drill_box.
    guide._disposed = False
    guide._drill_available = lambda: False
    chair._quick_box = cyclic_box
    assert chair.open_drill_protocol() is True
    assert chair._quick_box is None

    # 2. main_shell._on_load_demo: repaint/processEvents error resets _loading; closing aborts loader.
    shell2 = object.__new__(ms.ImplantVNShellView)
    shell2._loading = False
    shell2._closing = False
    shell2._status_label = _FakeLabel()
    shell2._status_label.repaint = Mock(side_effect=RuntimeError("widget gone"))
    shell2.chairside = None
    shell2.decision_panel = NS(clear=Mock())
    shell2.session = NS(layers=NS(mode="clinician"), demo_mode=True, is_real_case=lambda: True)
    shell2._demo_case_combo = NS(currentData="real_lower")
    shell2.demo_loader = Mock()
    shell2._before_case_change = Mock()
    shell2._bind_session_case = Mock()
    shell2._loaded_disclaimer = lambda: "DEMO"
    shell2.refresh = Mock()
    monkeypatch.setattr(ms, "qt", NS(QApplication=NS(processEvents=lambda: None)))
    shell2._on_load_demo()
    assert shell2._loading is False
    shell2.demo_loader.assert_not_called()

    shell2._status_label.repaint = Mock()
    monkeypatch.setattr(
        ms,
        "qt",
        NS(QApplication=NS(processEvents=lambda: setattr(shell2, "_closing", True))),
    )
    shell2._on_load_demo()
    assert shell2._loading is False
    shell2.demo_loader.assert_not_called()

    # 3. multi_implant_panel._widget_text handles callable text() and non-callable setText.
    assert multi_ui._widget_text(NS(text="hello")) == "hello"
    assert multi_ui._widget_text(NS(text=lambda: "from_fn")) == "from_fn"
    assert multi_ui._widget_text(NS(text=lambda: None)) == ""
    panel = _bare_multi_panel()
    panel.papilla_label = NS(text=lambda: "idle", setText="not_callable")
    panel._papilla_prev_label_text = "stale"
    panel._restore_papilla_busy_label()
    assert panel._papilla_prev_label_text is None

    # 4. doctor_qa_e2e guards preview_disp.GetVisibility.
    dqa_src = (SCRIPTS_DIR / "doctor_qa_e2e.py").read_text(encoding="utf-8")
    assert 'callable(getattr(preview_disp, "GetVisibility", None))' in dqa_src
