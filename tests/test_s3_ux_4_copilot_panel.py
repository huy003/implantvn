"""S3-UX-4: Comprehensive tests for the Chairside Vietnamese AI Clinical Copilot UI Panel.

Covers:
1. Complete 1-to-1 catalog coverage of all 37 ``ivn/*qc*.py`` engines & zero guard false positives.
2. All 4 QC severities (``BLOCKED``, ``FAIL``, ``UNKNOWN``, ``PASS``), strict sorting, aliases,
   contradiction escalation (``passed=False``, non-empty ``failure_reasons``, F06 CBCT->HU claim),
   BSR ``CImplantValidator`` bitmask mapping, numpy scalars, and object attribute allowlisting.
3. Strict zero ``ReviewGraph`` mutation, zero auto-approval, immutable ``ESTIMATED``/``DRAFT_AI`` stamps.
4. Strict zero-PHI, zero-DICOM, zero-F06, zero-approval-claim echo & zero raw PHI memory retention.
5. PythonQt property safety (non-callable ``.text`` / ``.currentData`` / ``.currentIndex`` / ``.count``),
   callable-getter Qt compatibility, minimal Qt stub fallback, and clean signal teardown on dispose.
6. 374px-safe wrapped vertical layout (zero ``QFormLayout``, ``setMinimumWidth(0)``,
   ``setWordWrap(True)``, ``ScrollBarAlwaysOff``) & zero swallowed ``&`` mnemonics.
7. Python 3.9 AST cleanliness, zero bare ``except: pass``, and zero forbidden imports/attributes.
"""
from __future__ import annotations

import ast
import copy
import glob
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import clinical_copilot as cc
from ImplantVNLib.branding import BrandConfig
from ImplantVNLib.logic.workflow_gate import WorkflowGate
from ImplantVNLib.ui import case_qc_dashboard as qcd
from ImplantVNLib.ui import copilot_panel as cp


# ---------------------------------------------------------------------------
# Headless Qt doubles: PythonQt property style, method style, and minimal
# ---------------------------------------------------------------------------
class _TrackingSignal:
    def __init__(self) -> None:
        self._cbs: List[Callable[..., Any]] = []
        self.connect_count = 0
        self.disconnect_count = 0

    def connect(self, fn: Callable[..., Any]) -> None:
        self._cbs.append(fn)
        self.connect_count += 1

    def disconnect(self, fn: Callable[..., Any]) -> None:
        if fn in self._cbs:
            self._cbs.remove(fn)
            self.disconnect_count += 1

    def emit(self, *args: Any) -> None:
        for fn in list(self._cbs):
            fn(*args)

    @property
    def active_count(self) -> int:
        return len(self._cbs)


class _PythonQtWidget:
    """Mimics real 3D Slicer 5.8 PythonQt where ``text``/``checked`` are properties."""

    def __init__(self, text: str = "", *, kind: str = "widget") -> None:
        self._text = str(text)
        self.kind = kind
        self.object_name = ""
        self.tooltip = ""
        self.stylesheet = ""
        self.word_wrap = False
        self.min_width: Any = None
        self.enabled = True
        self.placeholder = ""
        self.hscroll_policy: Any = None
        self.resizable = False
        self.inner_widget: Any = None
        self.parent: Any = None
        self.deleted = False
        self.clicked = _TrackingSignal()
        self.textChanged = _TrackingSignal()
        self.currentIndexChanged = _TrackingSignal()
        self._items: List[Tuple[str, Any]] = []
        self._current_index = -1
        self.size_adjust_policy: Any = None
        self.min_contents_length: Any = None

    def setSizeAdjustPolicy(self, policy: Any) -> None:
        self.size_adjust_policy = policy

    def setMinimumContentsLength(self, n: int) -> None:
        self.min_contents_length = int(n)

    @property
    def text(self) -> str:
        return self._text

    def setText(self, text: str) -> None:
        self._text = str(text)
        if self.kind == "lineedit":
            self.textChanged.emit(self._text)

    def setObjectName(self, name: str) -> None:
        self.object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def setStyleSheet(self, qss: str) -> None:
        self.stylesheet = str(qss)

    def setWordWrap(self, flag: bool) -> None:
        self.word_wrap = bool(flag)

    def setMinimumWidth(self, px: int) -> None:
        self.min_width = int(px)

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setPlaceholderText(self, text: str) -> None:
        self.placeholder = str(text)

    def setHorizontalScrollBarPolicy(self, policy: Any) -> None:
        self.hscroll_policy = policy

    def setWidgetResizable(self, flag: bool) -> None:
        self.resizable = bool(flag)

    def setWidget(self, w: Any) -> None:
        self.inner_widget = w

    def setParent(self, parent: Any) -> None:
        self.parent = parent

    def deleteLater(self) -> None:
        self.deleted = True

    def click(self) -> None:
        self.clicked.emit(False)

    def addItem(self, label: str, data: Any = None) -> None:
        self._items.append((str(label), data))
        if self._current_index < 0:
            self._current_index = 0

    @property
    def count(self) -> int:
        return len(self._items)

    @property
    def currentIndex(self) -> int:
        return self._current_index

    @property
    def currentData(self) -> Any:
        if 0 <= self._current_index < len(self._items):
            return self._items[self._current_index][1]
        return None

    def itemData(self, idx: int) -> Any:
        return self._items[idx][1]

    def setCurrentIndex(self, idx: int) -> None:
        if 0 <= idx < len(self._items):
            self._current_index = idx
            self.currentIndexChanged.emit(idx)


class _MethodQtCombo(_PythonQtWidget):
    """Mimics PyQt/fake_qt where ``currentData()``, ``currentIndex()``, ``count()`` are methods."""

    def count(self) -> int:  # type: ignore[override]
        return len(self._items)

    def currentIndex(self) -> int:  # type: ignore[override]
        return self._current_index

    def currentData(self) -> Any:  # type: ignore[override]
        if 0 <= self._current_index < len(self._items):
            return self._items[self._current_index][1]
        return None


class _MethodQtLineEdit(_PythonQtWidget):
    def text(self) -> str:  # type: ignore[override]
        return self._text


class _LayoutItem:
    def __init__(self, widget: Any) -> None:
        self._w = widget

    def widget(self) -> Any:
        return self._w


class _FakeLayout:
    def __init__(self, *_a: Any) -> None:
        self.items: List[Any] = []

    def setContentsMargins(self, *_a: Any) -> None:
        pass

    def setSpacing(self, *_a: Any) -> None:
        pass

    def addWidget(self, w: Any, *_a: Any) -> None:
        self.items.append(_LayoutItem(w))

    def addLayout(self, lay: Any, *_a: Any) -> None:
        self.items.append(lay)

    def addStretch(self, *_a: Any) -> None:
        pass

    def takeAt(self, idx: int) -> Any:
        if 0 <= idx < len(self.items):
            return self.items.pop(idx)
        return None


class _FakeClipboard:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:
        self.text = str(text)


def _make_pythonqt_stub() -> Tuple[Any, _FakeClipboard]:
    cb = _FakeClipboard()
    def _make_combo() -> _PythonQtWidget:
        return _PythonQtWidget(kind="combo")

    _make_combo.AdjustToMinimumContentsLengthWithIcon = "AdjustToMinimumContentsLengthWithIcon"  # type: ignore[attr-defined]
    qt_mod = NS(
        Qt=NS(ScrollBarAlwaysOff="ScrollBarAlwaysOff"),
        QWidget=lambda *_a: _PythonQtWidget(kind="widget"),
        QFrame=lambda *_a: _PythonQtWidget(kind="frame"),
        QLabel=lambda text="": _PythonQtWidget(text, kind="label"),
        QPushButton=lambda text="": _PythonQtWidget(text, kind="button"),
        QComboBox=_make_combo,
        QLineEdit=lambda *_a: _PythonQtWidget(kind="lineedit"),
        QScrollArea=lambda *_a: _PythonQtWidget(kind="scroll"),
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
        QApplication=NS(clipboard=lambda: cb),
    )
    return qt_mod, cb


def _make_methodqt_stub() -> Any:
    return NS(
        QWidget=lambda *_a: _PythonQtWidget(kind="widget"),
        QFrame=lambda *_a: _PythonQtWidget(kind="frame"),
        QLabel=lambda text="": _PythonQtWidget(text, kind="label"),
        QPushButton=lambda text="": _PythonQtWidget(text, kind="button"),
        QComboBox=lambda *_a: _MethodQtCombo(kind="combo"),
        QLineEdit=lambda *_a: _MethodQtLineEdit(kind="lineedit"),
        QScrollArea=lambda *_a: _PythonQtWidget(kind="scroll"),
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )


def _make_minimal_qt_stub() -> Any:
    return NS(
        QWidget=lambda *_a: _PythonQtWidget(kind="widget"),
        QFrame=lambda *_a: _PythonQtWidget(kind="frame"),
        QLabel=lambda text="": _PythonQtWidget(text, kind="label"),
        QPushButton=lambda text="": _PythonQtWidget(text, kind="button"),
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )


def _collect_panel_texts(panel: cp.StudioClinicalCopilotPanel) -> List[str]:
    texts: List[str] = []
    widgets: List[Any] = [
        panel.disclaimer_banner,
        panel.governance_stamp_label,
        panel.title_label,
        panel.refresh_btn,
        panel.copy_btn,
        panel.copy_checklist_btn,
        panel.toggle_catalog_btn,
        panel.overall_badge,
        panel.recommended_step_btn,
        panel.meta_label,
        panel.engine_counts_label,
        panel.summary_label,
        panel.status_chip_label,
        panel.copy_status_label,
        panel.reset_filter_btn,
        panel.filter_status_label,
    ]
    for row in panel.finding_rows:
        for k, v in row.items():
            if isinstance(v, _PythonQtWidget):
                widgets.append(v)
    for row in panel.engine_rows:
        for k, v in row.items():
            if isinstance(v, _PythonQtWidget):
                widgets.append(v)
    for w in widgets:
        if w.text:
            texts.append(w.text)
        if w.tooltip:
            texts.append(w.tooltip)
    return texts


def _has_unescaped_ampersand(text: str) -> bool:
    for m in re.finditer(r"&+", text):
        if len(m.group(0)) % 2 == 1:
            return True
    return False


class _EvilStr(str):
    """Subclass of str used to confirm exact-type fail-closed rejection."""


class _EvilDict(dict):
    """Subclass of dict used to confirm exact-type fail-closed rejection."""


# ---------------------------------------------------------------------------
# 1. All 37 QC engine catalog parity & zero guard false positives
# ---------------------------------------------------------------------------
def test_catalog_covers_all_37_ivn_qc_engines_exactly() -> None:
    disk_engines = sorted(
        os.path.basename(p)[:-3] for p in glob.glob(str(_REPO_ROOT / "ivn" / "*qc*.py"))
    )
    catalog_engines = sorted(g.engine_key for g in cp.QC_ENGINE_CATALOG)
    assert len(disk_engines) == 37
    assert len(cp.QC_ENGINE_CATALOG) == 37
    assert catalog_engines == disk_engines
    assert len(cp.QC_ENGINE_GUIDE_BY_KEY) == 37
    for g in cp.QC_ENGINE_CATALOG:
        assert g.domain in cc.CANONICAL_DOMAIN_KEYS
        assert 1 <= g.target_step <= 9
        assert g.checklist_vi


def test_all_catalog_strings_and_checklist_are_phi_f06_approval_clean() -> None:
    for label, txt in (
        ("GOVERNANCE_STAMP_VI", cp.GOVERNANCE_STAMP_VI),
        *[(f"SEV/{k}", lbl) for k, lbl in cp.SEVERITY_FILTER_OPTIONS],
    ):
        assert not cc._is_phi_violation(txt), f"PHI FP on {label}: {txt}"
        assert not cc._is_f06_violation(txt), f"F06 FP on {label}: {txt}"
        assert not cc._has_approval_or_clearance_claim(txt), f"Approval FP on {label}: {txt}"

    for g in cp.QC_ENGINE_CATALOG:
        for field_lbl, txt in (
            ("title", g.title_vi),
            ("summary", g.summary_vi),
            ("bsr", g.bsr_context_vi),
            *[(f"chk{i}", c) for i, c in enumerate(g.checklist_vi)],
            *[(f"reason/{rk}", rv) for rk, rv in g.reason_hints_vi.items()],
        ):
            assert not cc._is_phi_violation(txt), f"PHI FP on {g.engine_key}/{field_lbl}: {txt}"
            assert not cc._is_f06_violation(txt), f"F06 FP on {g.engine_key}/{field_lbl}: {txt}"
            assert not cc._has_approval_or_clearance_claim(txt), f"Approval FP on {g.engine_key}/{field_lbl}: {txt}"

    empty_state = cp.build_copilot_presenter_state(None)
    checklist_text = cp.format_engine_checklist_text_vi(empty_state)
    assert cc.REDACTED_TOKEN not in checklist_text
    assert cc.COPILOT_DISCLAIMER_VI in checklist_text
    assert cp.GOVERNANCE_STAMP_VI in checklist_text
    assert "ESTIMATED" in checklist_text
    assert "DRAFT_AI" in checklist_text
    assert "AI đề xuất – lõi toán học kiểm định – bác sĩ quyết định" in checklist_text
    for g in cp.QC_ENGINE_CATALOG:
        assert g.engine_key in checklist_text


# ---------------------------------------------------------------------------
# 2. All 4 QC severities, sorting, aliases, escalations & BSR bitmasks
# ---------------------------------------------------------------------------
def test_default_unrun_37_engines_are_honest_unknown_never_pass() -> None:
    items, counts, redactions = cp.evaluate_37_qc_engine_items(None)
    assert len(items) == 37
    assert counts == {"BLOCKED": 0, "FAIL": 0, "UNKNOWN": 37, "PASS": 0, "total": 37}
    assert redactions == 0
    assert all(i.status == "UNKNOWN" for i in items)
    assert all(i.evidence_tier == "ESTIMATED" and i.review_mode == "draft_ai" for i in items)
    assert all(i.approval_implied is False and i.can_mutate_review_graph is False for i in items)
    assert [i.priority for i in items] == list(range(1, 38))


def test_mixed_severities_sorting_aliases_bitmask_and_fail_closed_escalations() -> None:
    class _ObjResult:
        status = "FAIL"
        failure_reasons = ("BORE_INTERFERENCE",)
        wall_thickness_mm = np.float64(0.85)
        patient_name = "Nguyen Van A"  # Must never be extracted

    engine_results: Dict[str, Any] = {
        "guide_export_package_qc": {"status": "LOCKED", "reason_code": "CS2_APPROVAL_LOCKED"},
        "metal_artifact_qc": {"status": "PASS", "is_cbct_device": True, "intensity_unit": "HU_calibrated_CT"},
        "sleeve_fit_qc": _ObjResult(),
        "drill_sequence_qc": {
            "status": "PASS",
            "validator_bitmask": 0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40,
            "angle_diff_deg": np.float64(18.5),
        },
        "mesh_qc": {"status": "COLLISION", "reason_codes": ["SELF_INTERSECTIONS_EXCEEDED"]},
        "ap_spread_qc": {"status": "PASS", "passed": False, "ap_spread_mm": 6.2},
        "bar_framework_qc": {"status": "PASS", "failure_reasons": ["CUSTOM_UNMAPPED_FAIL"]},
        "dual_scan_marker_qc": {"status": "OK", "tre_mm": 0.35},
        "passive_fit_qc": {"status": "PASS", "validator_bitmask": True},  # bool bitmask rejected
        "custom_abutment_qc": {"status": "PASS", "emergence_angle_deg": float("nan")},
        "fixation_pin_qc": {"status": "UNKNOWN", "validator_bitmask": -5},  # negative rejected
    }
    items, counts, redactions = cp.evaluate_37_qc_engine_items(engine_results)
    assert counts["total"] == 37
    assert counts["BLOCKED"] == 2
    assert counts["FAIL"] == 5
    assert counts["PASS"] == 3
    assert counts["UNKNOWN"] == 27
    assert redactions >= 2

    ranks = [{"BLOCKED": 0, "FAIL": 1, "UNKNOWN": 2, "PASS": 3}[i.status] for i in items]
    assert ranks == sorted(ranks)
    assert [i.priority for i in items] == list(range(1, 38))

    by_key = {i.engine_key: i for i in items}
    assert by_key["guide_export_package_qc"].status == "BLOCKED"
    assert by_key["metal_artifact_qc"].status == "BLOCKED"
    assert "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" in by_key["metal_artifact_qc"].reason_codes

    assert by_key["sleeve_fit_qc"].status == "FAIL"
    assert "0.85 mm" in by_key["sleeve_fit_qc"].evidence_vi
    assert "Nguyen Van A" not in by_key["sleeve_fit_qc"].evidence_vi

    ds_codes = set(by_key["drill_sequence_qc"].reason_codes)
    assert {
        "BONE_ENVELOPE_FAIL",
        "PARALLELISM_FAIL",
        "CANAL_CLEARANCE_FAIL",
        "DRILL_KINEMATICS_FAIL",
        "DRILL_KIT_INCOMPATIBLE",
        "SLEEVE_MODEL_COLLISION_FAIL",
    }.issubset(ds_codes)
    assert by_key["drill_sequence_qc"].status == "FAIL"
    assert "18.50 độ" in by_key["drill_sequence_qc"].evidence_vi

    assert by_key["ap_spread_qc"].status == "FAIL"
    assert by_key["bar_framework_qc"].status == "FAIL"
    assert by_key["mesh_qc"].status == "FAIL"
    assert by_key["dual_scan_marker_qc"].status == "PASS"
    assert "0.35 mm" in by_key["dual_scan_marker_qc"].evidence_vi
    assert by_key["passive_fit_qc"].status == "PASS"
    assert by_key["fixation_pin_qc"].status == "UNKNOWN"
    assert "nan" not in by_key["custom_abutment_qc"].evidence_vi.lower()


def test_frozen_governance_invariants_reject_tampering() -> None:
    with pytest.raises(ValueError):
        cp.QcEngineWarningItem(
            1, "mesh_qc", "imaging_f06", "PASS", 1, "t", "s", "b", (), "e", ("c",),
            approval_implied=True,
        )
    with pytest.raises(ValueError):
        cp.QcEngineWarningItem(
            1, "mesh_qc", "imaging_f06", "PASS", 1, "t", "s", "b", (), "e", ("c",),
            can_mutate_review_graph=True,
        )
    with pytest.raises(ValueError):
        cp.QcEngineWarningItem(
            1, "mesh_qc", "imaging_f06", "PASS", 1, "t", "s", "b", (), "e", ("c",),
            evidence_tier="VERIFIED",
        )
    brief = cc.explain_case_qc_state(None)
    items, counts, _ = cp.evaluate_37_qc_engine_items(None)
    with pytest.raises(ValueError):
        cp.CopilotPresenterState(
            brief=brief,
            engine_items=items,
            filtered_engine_items=items,
            engine_counts=counts,
            review_mode="approved",
        )


# ---------------------------------------------------------------------------
# 3. Zero ReviewGraph mutation & zero auto-approval under full interaction
# ---------------------------------------------------------------------------
def test_zero_review_graph_mutation_and_zero_auto_approval() -> None:
    gate = WorkflowGate(pathway="mandible")
    before = (
        {art_id: (art.state, art.version) for art_id, art in gate.graph.a.items()},
        gate.graph.history_digest(),
        copy.deepcopy(gate.graph.events()),
    )

    qt_mod, cb = _make_pythonqt_stub()
    jumped: List[int] = []
    qc_state = qcd.build_case_qc_dashboard_state(
        anatomy_qc={"status": "FAIL", "reason_code": "CANAL_CLEARANCE_FAIL"},
        export_governance_qc={"status": "BLOCKED", "reason_code": "MISSING_VENDOR_DRILL_KIT"},
        case_label="real_lower · Hàm dưới",
    )
    panel = cp.StudioClinicalCopilotPanel(
        qt_module=qt_mod,
        on_jump_step=jumped.append,
        on_refresh_requested=lambda: qc_state,
    )
    panel.refresh_btn.click()
    panel.sync_from_dashboard(
        qc_state,
        engine_results={"sleeve_fit_qc": {"status": "FAIL", "failure_reasons": ["BORE_INTERFERENCE"]}},
    )
    panel.recommended_step_btn.click()
    for row in panel.finding_rows:
        row["jump_btn"].click()
    for row in panel.engine_rows[:5]:
        row["jump_btn"].click()
    panel.set_filter(severity="FAIL")
    panel.reset_filters()
    panel.toggle_engine_catalog(False)
    panel.toggle_engine_catalog(True)
    panel.copy_btn.click()
    panel.copy_checklist_btn.click()
    panel.dispose()

    after = (
        {art_id: (art.state, art.version) for art_id, art in gate.graph.a.items()},
        gate.graph.history_digest(),
        copy.deepcopy(gate.graph.events()),
    )
    assert after == before
    assert all(st != "approved" for st, _ in after[0].values())
    assert len(jumped) == 1 + 7 + 5
    assert cc.COPILOT_DISCLAIMER_VI in cb.text
    assert panel.read_only is True
    assert panel.can_mutate_review_graph is False
    assert panel.approval_implied is False
    assert panel.evidence_tier == "ESTIMATED"
    assert panel.review_mode == "draft_ai"


# ---------------------------------------------------------------------------
# 4. Zero-PHI, zero-DICOM, zero-F06, zero-approval echo & zero raw retention
# ---------------------------------------------------------------------------
def test_zero_phi_f06_approval_echo_and_zero_raw_memory_retention() -> None:
    posix_secret = "/Users/dr_secret/cases/cbct_01.dcm"
    win_secret = "C:\\Users\\dr_secret\\scan.stl"
    dirty_brand = BrandConfig(ai_module="Nguyen Van A")
    dirty_results: Dict[str, Any] = {
        "patient_name": "Tran Thi B",
        posix_secret: {"status": "FAIL"},
        "hu_mean_qc": {"status": "FAIL"},
        "sleeve_fit_qc": {
            "status": "FAIL",
            "patient_id": "BN-999888777",
            "(0010,0010)": "Le Van C",
            "dicom_path": posix_secret,
            "win_path": win_secret,
            "hu_mean": 850,
            "misch_class": "D2",
            "summary_vi": "850 HU Misch D2 Lekholm-Zarb 0901234567 dr@clinic.vn 1985-04-23",
            "failure_reasons": ["BORE_INTERFERENCE", "850 HU Misch D2", _EvilStr("SECRET")],
        },
        "mesh_qc": {
            "status": "PASS",
            "summary_vi": "Hồ sơ đã sẵn sàng phẫu thuật (APPROVED)",
        },
        "drill_sequence_qc": {
            "status": "PASS",
            "summary_vi": "Ẩn\u202eđiều hướng",
        },
        "ap_spread_qc": _EvilDict({"status": "FAIL"}),
    }

    qt_mod, cb = _make_pythonqt_stub()
    panel = cp.StudioClinicalCopilotPanel(brand=dirty_brand, qt_module=qt_mod)
    panel.sync_from_dashboard(
        {
            "case_label": "Nguyen Van A",
            "patient_name": "Pham Van D",
            "imaging_f06": {"status": "PASS", "is_cbct_device": True, "intensity_unit": "HU_calibrated_CT"},
        },
        engine_results=dirty_results,
    )
    # Type PHI & F06 into search box -> must redact silently and never echo
    panel.search_edit.setText("Nguyen Van A")
    panel.search_edit.setText("850 HU Misch D2")
    assert panel.last_state is not None
    assert panel.last_state.active_search_query == ""
    assert panel.last_state.redaction_count > 5

    all_rendered = "\n".join(_collect_panel_texts(panel))
    checklist_exported = panel.copy_checklist_to_clipboard()
    summary_exported = panel.copy_summary_to_clipboard()
    json_blob = json.dumps([i.to_dict() for i in panel.last_state.engine_items], ensure_ascii=False)
    cache_blob = repr(panel._last_engine_cache)

    secrets = (
        "Nguyen Van A",
        "Tran Thi B",
        "Le Van C",
        "Pham Van D",
        "BN-999888777",
        "(0010,0010)",
        "0901234567",
        "dr@clinic.vn",
        "1985-04-23",
        "850 HU",
        "Misch",
        "Lekholm",
        posix_secret,
        win_secret,
        "sẵn sàng phẫu thuật",
        "APPROVED",
        "\u202e",
        "SECRET",
    )
    for blob_name, blob in (
        ("rendered_ui", all_rendered),
        ("checklist", checklist_exported),
        ("summary", summary_exported),
        ("clipboard", cb.text),
        ("to_dict_json", json_blob),
        ("cached_engine_items", cache_blob),
    ):
        for secret in secrets:
            assert secret not in blob, f"Leaked {secret!r} in {blob_name}!"


# ---------------------------------------------------------------------------
# 5. PythonQt property safety, method-style Qt, minimal stub & filter/dispose
# ---------------------------------------------------------------------------
def test_pythonqt_properties_filters_stale_reset_and_signal_teardown() -> None:
    qt_mod, cb = _make_pythonqt_stub()
    panel = cp.StudioClinicalCopilotPanel(qt_module=qt_mod)
    assert len(panel.finding_rows) == 7
    assert len(panel.engine_rows) == 37
    assert panel.disclaimer_banner.text == cc.COPILOT_DISCLAIMER_VI
    assert panel.governance_stamp_label.text == cp.GOVERNANCE_STAMP_VI

    panel.sync_from_dashboard(
        None,
        engine_results={
            "sleeve_fit_qc": {"status": "FAIL", "failure_reasons": ["BORE_INTERFERENCE"]},
            "dual_scan_marker_qc": {"status": "PASS"},
        },
    )
    # Drive filters through PythonQt property widgets directly
    panel.severity_combo.setCurrentIndex(3)  # FAIL
    assert len(panel.engine_rows) == 1
    assert panel.engine_rows[0]["engine_key"] == "sleeve_fit_qc"

    panel.severity_combo.setCurrentIndex(0)  # ALL
    panel.domain_combo.setCurrentIndex(1)  # imaging_f06 (3 engines)
    assert len(panel.engine_rows) == 3

    panel.reset_filter_btn.click()
    assert len(panel.engine_rows) == 37

    panel.search_edit.setText("BORE_INTERFERENCE")
    assert len(panel.engine_rows) == 1
    assert panel.engine_rows[0]["engine_key"] == "sleeve_fit_qc"

    panel.reset_filter_btn.click()
    assert len(panel.engine_rows) == 37

    # Copy checklist works via QApplication.clipboard()
    panel.copy_checklist_btn.click()
    assert "sleeve_fit_qc" in cb.text
    assert "không PHI" in panel.copy_status_label.text

    # Applying a standalone brief resets stale 37-engine cache to honest UNKNOWN
    panel.apply_brief(cc.explain_case_qc_state(None))
    assert panel.last_state is not None
    assert panel.last_state.engine_counts["FAIL"] == 0
    assert panel.last_state.engine_counts["UNKNOWN"] == 37

    # Dispose disconnects static + dynamic signals and blocks post-dispose calls
    panel.dispose()
    assert panel.is_disposed is True
    assert panel.refresh_btn.clicked.active_count == 0
    assert panel.copy_btn.clicked.active_count == 0
    assert panel.copy_checklist_btn.clicked.active_count == 0
    assert panel.toggle_catalog_btn.clicked.active_count == 0
    assert panel.severity_combo.currentIndexChanged.active_count == 0
    assert panel.domain_combo.currentIndexChanged.active_count == 0
    assert panel.search_edit.textChanged.active_count == 0
    assert all(r["jump_btn"].clicked.active_count == 0 for r in panel.finding_rows + panel.engine_rows)
    assert panel.sync_from_dashboard(None) is None
    assert panel.set_filter(severity="FAIL") is None
    assert panel.toggle_engine_catalog(False) is False
    assert panel.copy_checklist_to_clipboard() == ""


def test_method_style_qt_and_minimal_stub_compatibility() -> None:
    method_qt = _make_methodqt_stub()
    p_meth = cp.StudioClinicalCopilotPanel(qt_module=method_qt)
    p_meth.severity_combo.setCurrentIndex(2)  # BLOCKED (0 initially)
    assert len(p_meth.engine_rows) == 0
    p_meth.search_edit.setText("mesh_qc")
    p_meth.reset_filters()
    assert len(p_meth.engine_rows) == 37
    p_meth.dispose()

    min_qt = _make_minimal_qt_stub()
    copied: List[str] = []
    p_min = cp.StudioClinicalCopilotPanel(qt_module=min_qt, on_copy_text=copied.append)
    assert p_min.scroll_area is None
    assert p_min.severity_combo is None
    assert p_min.domain_combo is None
    assert p_min.search_edit is None
    assert len(p_min.engine_rows) == 37
    p_min.copy_checklist_btn.click()
    assert len(copied) == 1
    assert "guide_export_package_qc" in copied[0]
    p_min.dispose()


# ---------------------------------------------------------------------------
# 6. 374px-safe wrapped layout & zero swallowed '&' mnemonics
# ---------------------------------------------------------------------------
def test_374px_wrapped_layout_and_zero_swallowed_ampersand_mnemonics() -> None:
    qt_mod, _ = _make_pythonqt_stub()
    panel = cp.StudioClinicalCopilotPanel(qt_module=qt_mod)

    # Zero horizontal scrollbar and minimumWidth(0) on root, scroll area & containers
    assert panel.widget.min_width == 0
    assert panel.summary_frame.min_width == 0
    assert panel.filter_frame.min_width == 0
    assert panel.findings_container.min_width == 0
    assert panel.scroll_area.min_width == 0
    assert panel.scroll_area.resizable is True
    assert panel.scroll_area.hscroll_policy == "ScrollBarAlwaysOff"

    # Every label wraps cleanly for 374px dock width
    for lbl in (
        panel.disclaimer_banner,
        panel.governance_stamp_label,
        panel.title_label,
        panel.overall_badge,
        panel.meta_label,
        panel.engine_counts_label,
        panel.summary_label,
        panel.status_chip_label,
        panel.copy_status_label,
        panel.filter_status_label,
    ):
        assert lbl.word_wrap is True
    for row in panel.finding_rows:
        for k in ("badge", "title_label", "evidence_label", "why_label", "checks_label"):
            assert row[k].word_wrap is True
    for row in panel.engine_rows:
        for k in ("badge", "title_label", "source_label", "summary_label", "evidence_label", "checks_label"):
            assert row[k].word_wrap is True

    # escape_qt_mnemonic correctness & idempotency
    assert cp.escape_qt_mnemonic("Khóa & Lỗi") == "Khóa && Lỗi"
    assert cp.escape_qt_mnemonic("Khóa && Lỗi") == "Khóa && Lỗi"
    assert cp.escape_qt_mnemonic("A &&& B") == "A &&&& B"
    assert cp.escape_qt_mnemonic(None) == ""
    for sample in ("A & B", "CBCT & IOS", "A && B", "Không có"):
        once = cp.escape_qt_mnemonic(sample)
        assert cp.escape_qt_mnemonic(once) == once
        assert not _has_unescaped_ampersand(once)

    # Every button in the panel has zero unescaped single '&'
    all_buttons = [
        panel.refresh_btn,
        panel.copy_btn,
        panel.copy_checklist_btn,
        panel.toggle_catalog_btn,
        panel.recommended_step_btn,
        panel.reset_filter_btn,
        *[r["jump_btn"] for r in panel.finding_rows],
        *[r["jump_btn"] for r in panel.engine_rows],
    ]
    for btn in all_buttons:
        assert not _has_unescaped_ampersand(btn.text), f"Unescaped '&' in button: {btn.text!r}"

    # Zero QFormLayout usage in copilot_panel.py AST (no crushed labels at 374px)
    panel_tree = ast.parse(
        (_REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "copilot_panel.py").read_text(
            encoding="utf-8"
        )
    )
    for node in ast.walk(panel_tree):
        if isinstance(node, ast.Name):
            assert node.id != "QFormLayout"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "QFormLayout"


# ---------------------------------------------------------------------------
# 7. Python 3.9 AST, zero bare except:pass, zero forbidden imports/attrs
# ---------------------------------------------------------------------------
def test_py39_ast_zero_bare_except_pass_and_read_only_imports() -> None:
    panel_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "copilot_panel.py"
    test_path = Path(__file__).resolve()
    forbidden_roots = {
        "slicer", "vtk", "ctk",
        "socket", "urllib", "http", "requests", "ssl", "ftplib", "smtplib",
        "httpx", "aiohttp", "websocket", "websockets", "asyncio", "xmlrpc",
        "subprocess", "shutil", "pathlib", "webbrowser", "ctypes",
    }
    forbidden_attrs = {
        "approve", "approve_step", "set_state", "new_version",
        "export_pdf", "export_stl", "save_session", "write_text", "write_bytes",
    }

    for path in (panel_path, test_path):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                is_broad = node.type is None or (
                    isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
                )
                is_bare_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                assert not (is_broad and is_bare_pass), f"Bare except pass in {path.name}:{node.lineno}"

    panel_tree = ast.parse(panel_path.read_text(encoding="utf-8"), filename=str(panel_path))
    for node in ast.walk(panel_tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs, f"Forbidden attr {node.attr} in copilot_panel.py"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots


# ---------------------------------------------------------------------------
# 8. Separate-session adversarial pre-audit regression tests
# ---------------------------------------------------------------------------
def test_adversarial_f06_blocker_codes_contradictions_and_real_qc_unknowns() -> None:
    # P0: F06_UNCALIBRATED_HU_CLAIM_BLOCKED in reason_codes/reason_code/failure_reasons MUST escalate PASS -> BLOCKED
    for payload in (
        {"metal_artifact_qc": {"status": "PASS", "reason_codes": ["F06_UNCALIBRATED_HU_CLAIM_BLOCKED"]}},
        {"metal_artifact_qc": {"status": "PASS", "reason_code": "F06_UNCALIBRATED_HU_CLAIM_BLOCKED"}},
        {"metal_artifact_qc": {"status": "PASS", "failure_reasons": ["F06_UNCALIBRATED_HU_CLAIM_BLOCKED"]}},
        {"metal_artifact_qc": {"status": "PASS", "intensity_unit": "GV_uncalibrated", "requires_cbct_gv_disclaimer": False}},
        {"cpr_distortion_qc": {"status": "PASS", "allows_misch_hu_classification": True}},
        {"fixation_pin_qc": {"status": "PASS", "is_cbct_device": True, "rescale_type": "HU"}},
        {"bone_reduction_qc": {"status": "PASS", "reason_code": "DICOM_CALIBRATED_CT_HU"}},
    ):
        eng_key = next(iter(payload))
        items, _, _ = cp.evaluate_37_qc_engine_items(payload)
        item = next(i for i in items if i.engine_key == eng_key)
        assert item.status == "BLOCKED", f"Expected BLOCKED for {payload}, got {item.status}"
        assert "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" in item.reason_codes
        # Checklist export must remain clean (zero false-positive self-redaction)
        state = cp.build_copilot_presenter_state(None, engine_results=payload)
        exported = cp.format_engine_checklist_text_vi(state)
        assert cc.REDACTED_TOKEN not in exported

    # Genuinely verified calibrated CT remains PASS
    ct_items, _, _ = cp.evaluate_37_qc_engine_items(
        {
            "metal_artifact_qc": {
                "status": "PASS",
                "modality": "CT",
                "is_cbct_device": False,
                "rescale_type": "HU",
                "reason_code": "DICOM_CALIBRATED_CT_HU",
            }
        }
    )
    assert next(i for i in ct_items if i.engine_key == "metal_artifact_qc").status == "PASS"

    # Real ivn/*qc*.py honest UNKNOWN outputs (status="UNKNOWN", passed=False, uncertified/unassessed reasons)
    unknown_cases = {
        "socket_engagement_qc": {"status": "UNKNOWN", "passed": False, "failure_reasons": ["BONE_GEOMETRY_UNCERTIFIED"]},
        "crestal_depth_qc": {"status": "UNKNOWN", "passed": False, "failure_reasons": ["NO_CRESTAL_SURFACE_COVERAGE"]},
        "lateral_sinus_window_qc": {"status": "UNKNOWN", "passed": False, "failure_reasons": ["PSAA_UNASSESSED", "OBSTACLES_UNASSESSED"]},
        "sleeve_fit_qc": {"status": "UNKNOWN", "passed": False, "failure_reasons": ["SLEEVE_UNVERIFIABLE"]},
        "passive_fit_qc": {"status": "UNKNOWN", "passed": False, "failure_reasons": ["INSUFFICIENT_SITES_FOR_PASSIVE_FIT"]},
        "ap_spread_qc": {"status": "UNKNOWN", "passed": False, "failure_reasons": ["INSUFFICIENT_IMPLANTS_FOR_AP_SPREAD"]},
        "papilla_platform_qc": {"status": "UNKNOWN", "passed": False, "failure_reasons": ["PAPILLA_EVIDENCE_UNAVAILABLE", "BUCCAL_COLLAR_WALL_UNAVAILABLE"]},
        "occlusal_clearance_qc": {"status": "UNKNOWN", "passed": False, "failure_reasons": ["OPPOSING_ARCH_MISSING_IN_FOOTPRINT"]},
        "mucosa_guide_qc": {"status": "UNKNOWN", "passed": False, "failure_reasons": ["NO_OPPOSING_INTAGLIO_OVERLAP"]},
    }
    u_items, _, _ = cp.evaluate_37_qc_engine_items(unknown_cases)
    u_by_key = {i.engine_key: i for i in u_items}
    for k in unknown_cases:
        assert u_by_key[k].status == "UNKNOWN", f"Honest UNKNOWN falsely escalated for {k}: {u_by_key[k].status}"

    # Contradictory PASS codes & READY_VERIFIED stripping & contradictory "OK" summary & invalid primitives
    contra_results = {
        "mesh_qc": {"status": "PASS", "reason_codes": ["MESH_TOPOLOGY_INVALID"]},
        "drill_key_qc": {"status": "PASS", "reason_codes": ["CANAL_CLEARANCE_FAIL"]},
        "crestal_depth_qc": {"status": "PASS", "reason_code": "MASK_UNCERTIFIED"},
        "guide_print_support_qc": {"status": "FAIL", "reason_codes": ["READY_VERIFIED", "UNSUPPORTED_PRINT_ISLAND"]},
        "overdenture_locator_qc": {"status": "PASS", "passed": False, "summary_vi": "OK"},
        "dual_scan_marker_qc": "Nguyen Van A 850 HU Misch D2",
        "gbr_tenting_qc": object(),
    }
    c_items, _, c_red = cp.evaluate_37_qc_engine_items(contra_results)
    c_by_key = {i.engine_key: i for i in c_items}
    assert c_by_key["mesh_qc"].status == "FAIL"
    assert c_by_key["drill_key_qc"].status == "FAIL"
    assert c_by_key["crestal_depth_qc"].status == "UNKNOWN"
    assert "READY_VERIFIED" not in c_by_key["guide_print_support_qc"].reason_codes
    assert c_by_key["overdenture_locator_qc"].status == "FAIL"
    assert c_by_key["overdenture_locator_qc"].evidence_vi != "OK"
    assert c_by_key["dual_scan_marker_qc"].status == "UNKNOWN"
    assert c_by_key["gbr_tenting_qc"].status == "UNKNOWN"
    assert c_red >= 3


def test_adversarial_underscore_hyphen_unicode_nfkc_and_crafted_ui_scrubbing() -> None:
    adversarial_tokens = (
        "NGUYEN_VAN_A",
        "PATIENT_ID_12345",
        "DICOM_0010_0010",
        "APPROVED_OK",
        "READY_FOR_SURGERY",
        "READY-FOR-SURGERY",
        "CLINICALLY_CLEARED",
        "AUTO_APPROVED",
        "CBCT_CALIBRATED",
        "BONE_DENSITY_HIGH",
        "BONE-DENSITY-HIGH",
        "mật độ xương cao",
        "xương loại 2",
        "loại xương IV",
        "hello\ufe0fworld",
        "foo\u02bcbar",
        "Ｃ：\\Users\\dr\\scan.dcm",
        "／Users／dr／scan.dcm",
        "\u0410PPROVED",
        "BORE_INTERFERENCE\n",
    )
    for tok in adversarial_tokens:
        if tok == "BORE_INTERFERENCE\n":
            assert cp._REASON_CODE_TOKEN_RE.match(tok) is None
            continue
        assert cp._scrub_display_text(tok) == cc.REDACTED_TOKEN, f"Bypass in _scrub_display_text: {tok!r}"
        sq, red = cp._sanitize_search_query(tok)
        assert sq == "" and red == 1, f"Bypass in _sanitize_search_query: {tok!r}"

    # Verify reason_codes rejects underscore approval/F06/PHI/trailing-newline tokens
    items, _, red = cp.evaluate_37_qc_engine_items(
        {
            "mesh_qc": {
                "status": "PASS",
                "reason_codes": [
                    "APPROVED_OK",
                    "READY_FOR_SURGERY",
                    "BONE_DENSITY_HIGH",
                    "NGUYEN_VAN_A",
                    "DICOM_0010_0010",
                    "CBCT_CALIBRATED",
                    "BORE_INTERFERENCE\n",
                ],
            }
        }
    )
    mesh_item = next(i for i in items if i.engine_key == "mesh_qc")
    assert mesh_item.reason_codes == ()
    assert red >= 7

    # Directly crafted ClinicalCopilotBrief & CopilotPresenterState with unsafe fields
    # MUST be scrubbed across ALL Qt labels AND blocked without appending 37-engine tail on export.
    bad_finding = cc.CopilotFinding(
        1,
        "imaging_f06",
        "UNKNOWN",
        "Nguyen Van A",
        "850 HU Misch D2",
        "APPROVED_OK",
        ("READY_FOR_SURGERY", "hello\ufe0fworld"),
        1,
    )
    bad_brief = cc.ClinicalCopilotBrief(
        overall_status="UNKNOWN",
        overall_summary_vi="Hồ sơ đã sẵn sàng phẫu thuật ngay!",
        prioritized_findings=(bad_finding,),
        domain_counts={"BLOCKED": 0, "FAIL": 0, "UNKNOWN": 1, "PASS": 0},
        case_label="real_lower",
    )
    bad_eng = cp.QcEngineWarningItem(
        1,
        "mesh_qc",
        "imaging_f06",
        "UNKNOWN",
        1,
        "Tran Thi B",
        "BONE_DENSITY_HIGH",
        "CBCT_CALIBRATED",
        (),
        "mật độ xương cao",
        ("CLINICALLY_CLEARED", "foo\u02bcbar"),
    )
    bad_state = cp.CopilotPresenterState(
        brief=bad_brief,
        engine_items=(bad_eng,),
        filtered_engine_items=(bad_eng,),
        engine_counts={"BLOCKED": 0, "FAIL": 0, "UNKNOWN": 1, "PASS": 0, "total": 1},
    )

    qt_mod, cb = _make_pythonqt_stub()
    panel = cp.StudioClinicalCopilotPanel(qt_module=qt_mod)
    panel.apply_presenter_state(bad_state)
    rendered = "\n".join(_collect_panel_texts(panel))
    for secret in (
        "Nguyen Van A",
        "Tran Thi B",
        "850 HU",
        "Misch D2",
        "APPROVED_OK",
        "READY_FOR_SURGERY",
        "CLINICALLY_CLEARED",
        "BONE_DENSITY_HIGH",
        "CBCT_CALIBRATED",
        "mật độ xương cao",
        "sẵn sàng phẫu thuật",
        "\ufe0f",
        "\u02bc",
    ):
        assert secret not in rendered, f"Crafted UI leak: {secret!r}"

    # Export blocks immediately without appending 37-engine checklist tail
    exported = cp.format_engine_checklist_text_vi(bad_state)
    assert exported.startswith(f"{cc.COPILOT_DISCLAIMER_VI}\n{cc.REDACTED_TOKEN}")
    assert "mesh_qc" not in exported
    assert "Danh mục 37 engine QC" not in exported

    # Clean brief + crafted unsafe engine item also blocks completely
    clean_brief = cc.explain_case_qc_state(None)
    mixed_state = cp.CopilotPresenterState(
        brief=clean_brief,
        engine_items=(bad_eng,),
        filtered_engine_items=(bad_eng,),
        engine_counts={"BLOCKED": 0, "FAIL": 0, "UNKNOWN": 1, "PASS": 0, "total": 1},
    )
    mixed_export = cp.format_engine_checklist_text_vi(mixed_state)
    assert mixed_export.startswith(f"{cc.COPILOT_DISCLAIMER_VI}\n{cc.REDACTED_TOKEN}")
    assert "Tran Thi B" not in mixed_export

    # Search box visibly clears PHI/F06 input instead of echoing it in QLineEdit
    panel.apply_brief(clean_brief)
    panel.search_edit.setText("850 HU Misch D2")
    assert panel.search_edit.text == ""
    panel.search_edit.setText("Nguyen Van A")
    assert panel.search_edit.text == ""
    panel.dispose()
    assert cb.text == ""


def test_all_246_real_qc_reason_codes_zero_false_positives_and_374px_combos() -> None:
    # Dynamically extract every real QC reason code across all 37 ivn/*qc*.py modules
    real_codes = set()
    for p in sorted(glob.glob(str(_REPO_ROOT / "ivn" / "*qc*.py"))):
        tree = ast.parse(Path(p).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                tname = ""
                val = None
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    tname, val = node.targets[0].id, node.value
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    tname, val = node.target.id, node.value
                if "REASON" in tname and "ORDER" not in tname and val is not None:
                    if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "frozenset" and val.args:
                        val = val.args[0]
                    if isinstance(val, (ast.Tuple, ast.Set, ast.List)):
                        for e in val.elts:
                            if isinstance(e, ast.Constant) and isinstance(e.value, str):
                                real_codes.add(e.value)
    assert len(real_codes) >= 200
    for code in sorted(real_codes):
        assert cp._scrub_display_text(code, allow_newlines=False) == code, f"FP on real QC code: {code}"

    # Verify 374px combo & badge minimumWidth(0) safety + PythonQt destroyed-object RuntimeError guard
    qt_mod, _ = _make_pythonqt_stub()
    panel = cp.StudioClinicalCopilotPanel(qt_module=qt_mod)
    assert panel.overall_badge.min_width == 0
    assert all(r["badge"].min_width == 0 for r in panel.finding_rows)
    assert all(r["badge"].min_width == 0 for r in panel.engine_rows)
    assert panel.severity_combo.size_adjust_policy == "AdjustToMinimumContentsLengthWithIcon"
    assert panel.severity_combo.min_contents_length == 8
    assert panel.domain_combo.size_adjust_policy == "AdjustToMinimumContentsLengthWithIcon"
    assert panel.domain_combo.min_contents_length == 8

    # Destroyed PythonQt C++ object errors are swallowed safely on getters & disconnect
    class _DeadCombo:
        @property
        def currentData(self) -> Any:
            raise RuntimeError("C++ object already deleted")

        @property
        def currentIndex(self) -> int:
            raise RuntimeError("C++ object already deleted")

    class _DeadSig:
        def disconnect(self, _slot: Any) -> None:
            raise ValueError("slot not connected")

    assert cp._read_combo_data(_DeadCombo(), "ALL") == "ALL"
    assert cp._read_qt_text(_DeadCombo()) == ""
    conns: List[Tuple[Any, Any]] = [(_DeadSig(), lambda: None)]
    cp._disconnect_connections(conns)
    assert conns == []
    panel.dispose()


def test_copilot_presenter_state_rejects_negative_or_bool_engine_counts() -> None:
    brief = cc.explain_case_qc_state(None)
    items, _, _ = cp.evaluate_37_qc_engine_items(None)
    with pytest.raises(ValueError):
        cp.CopilotPresenterState(
            brief=brief,
            engine_items=items,
            filtered_engine_items=items,
            engine_counts={"BLOCKED": -1, "FAIL": 0, "UNKNOWN": 37, "PASS": 0, "total": 36},
        )
    with pytest.raises(ValueError):
        cp.CopilotPresenterState(
            brief=brief,
            engine_items=items,
            filtered_engine_items=items,
            engine_counts={"BLOCKED": True, "FAIL": 0, "UNKNOWN": 37, "PASS": 0, "total": 37},  # type: ignore[dict-item]
        )


def test_missing_empty_or_invalid_status_with_passed_flag_never_upgrades_to_pass() -> None:
    non_pass_payloads = (
        {"passed": True},
        {"status": "", "passed": True},
        {"status": "   ", "passed": True},
        {"status": "INVALID_STATUS", "passed": True},
        {"status": None, "passed": True},
        {"status": 123, "passed": True},
        {"status": "UNKNOWN", "passed": True},
    )
    for raw in non_pass_payloads:
        items, _, _ = cp.evaluate_37_qc_engine_items({"mesh_qc": raw})
        mesh_item = next(i for i in items if i.engine_key == "mesh_qc")
        assert mesh_item.status == "UNKNOWN", f"Expected UNKNOWN for {raw!r}, got {mesh_item.status}"

    fail_payloads = (
        {"passed": False},
        {"status": "", "passed": False},
        {"status": "   ", "passed": False},
        {"status": "INVALID_STATUS", "passed": False},
        {"status": None, "passed": False},
        {"status": 123, "passed": False},
    )
    for raw in fail_payloads:
        items, _, _ = cp.evaluate_37_qc_engine_items({"mesh_qc": raw})
        mesh_item = next(i for i in items if i.engine_key == "mesh_qc")
        assert mesh_item.status == "FAIL", f"Expected FAIL for {raw!r}, got {mesh_item.status}"

    # Explicit UNKNOWN with passed=False and no failure/block code stays UNKNOWN;
    # explicit recognized PASS with passed=True stays PASS.
    explicit_items, _, _ = cp.evaluate_37_qc_engine_items(
        {
            "mesh_qc": {"status": "UNKNOWN", "passed": False},
            "drill_key_qc": {"status": "PASS", "passed": True},
            "ap_spread_qc": {"status": "INVALID_STATUS", "passed": True, "reason_code": "CANAL_CLEARANCE_FAIL"},
            "metal_artifact_qc": {"status": "INVALID_STATUS", "passed": True, "reason_code": "F06_UNCALIBRATED_HU_CLAIM_BLOCKED"},
        }
    )
    by_key = {i.engine_key: i for i in explicit_items}
    assert by_key["mesh_qc"].status == "UNKNOWN"
    assert by_key["drill_key_qc"].status == "PASS"
    assert by_key["ap_spread_qc"].status == "FAIL"
    assert by_key["metal_artifact_qc"].status == "BLOCKED"
