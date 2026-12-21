"""Isolated UI-wiring tests for S3-WIRE-5 (DoD #6/#8) in DrillProtocolPanel.

Uses strictly fictional vendor names/dimensions and module-scoped ``sys.modules`` cleanup
so sibling tests (including ``test_v2_222_doctor_qa_e2e.py``) are never contaminated.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = _ROOT / "slicer" / "ImplantVN"
_VENDOR_TEMPLATE = _ROOT / "config" / "catalogs" / "templates" / "vendor_bundle_TEMPLATE.json"
_PANEL_PATH = _SLICER_PKG / "ImplantVNLib" / "ui" / "drill_protocol_panel.py"

from ivn.catalog import HandpiecePreset, review_catalog  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.drill_protocol import DrillSpec, DrillStopSpec, ProtocolKitSpec, build_drilling_sequence  # noqa: E402
from ivn.guide import SleeveSpec  # noqa: E402
from ivn.kit_compatibility_matrix import KitCompatibilityError  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ivn.surgical_card_export import (  # noqa: E402
    CATALOG_PROVENANCE_SYNTHETIC,
    CATALOG_PROVENANCE_VERIFIED,
    DEMO_WATERMARK_TEXT,
    DrillStepRow,
    SurgicalCardError,
    SurgicalCardInput,
    SurgicalImplantRow,
    render_surgical_card_html,
)


def _make_pythonqt_fake(
    *,
    open_files: Optional[List[str]] = None,
    export_dir: str = "",
) -> ModuleType:
    """Strict PythonQt stand-in: Qt properties are non-callable attributes."""
    qt_mod = ModuleType("qt")

    class _SignalMixin:
        def __init__(self) -> None:
            self._slots: Dict[str, List[Any]] = {}

        def connect(self, sig: str, fn: Any) -> None:
            self._slots.setdefault(sig, []).append(fn)

        def disconnect(self, sig: str, fn: Any) -> None:
            slots = self._slots.get(sig, [])
            if fn in slots:
                slots.remove(fn)

        def _emit(self, sig: str, *args: Any) -> None:
            for fn in list(self._slots.get(sig, ())):
                fn(*args)

    class _QWidget(_SignalMixin):
        def __init__(self, parent: Any = None) -> None:
            super().__init__()
            self.parent = parent
            self.deleted = False
            self.size_policy: Optional[Tuple[int, int]] = None

        def setSizePolicy(self, h: int, v: int) -> None:
            self.size_policy = (h, v)

        def deleteLater(self) -> None:
            self.deleted = True

    class _QGroupBox(_QWidget):
        def __init__(self, title: str = "", parent: Any = None) -> None:
            super().__init__(parent)
            self.title = title

    class _QVBoxLayout:
        def __init__(self, widget: Any) -> None:
            self.widget = widget
            self.items: List[Any] = []

        def addWidget(self, item: Any) -> None:
            self.items.append(item)

    class _QLabel(_QWidget):
        def __init__(self, text: str = "") -> None:
            super().__init__()
            self.text = text
            self.text_format: Any = None
            self.word_wrap = False

        def setTextFormat(self, fmt: Any) -> None:
            self.text_format = fmt

        def setWordWrap(self, flag: bool) -> None:
            self.word_wrap = bool(flag)

        def setText(self, text: str) -> None:
            self.text = text

    class _QPushButton(_QWidget):
        def __init__(self, text: str = "") -> None:
            super().__init__()
            self.text = text

        def click(self) -> None:
            self._emit("clicked(bool)", False)

    class _QCheckBox(_QWidget):
        def __init__(self, text: str = "") -> None:
            super().__init__()
            self.text = text
            self.checked = False

        def setChecked(self, flag: bool) -> None:
            val = bool(flag)
            if val != self.checked:
                self.checked = val
                self._emit("toggled(bool)", val)

    class _QDoubleSpinBox(_QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.value = 0.0
            self.decimals = 2
            self.minimum = 0.0
            self.maximum = 100.0
            self.single_step = 1.0
            self.suffix = ""

        def setDecimals(self, d: int) -> None:
            self.decimals = int(d)

        def setRange(self, lo: float, hi: float) -> None:
            self.minimum, self.maximum = float(lo), float(hi)

        def setSingleStep(self, step: float) -> None:
            self.single_step = float(step)

        def setSuffix(self, suffix: str) -> None:
            self.suffix = suffix

        def setValue(self, val: float) -> None:
            fv = float(val)
            changed = fv != self.value
            self.value = fv
            if changed:
                self._emit("valueChanged(double)", fv)

    class _QLineEdit(_QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.text = ""
            self.placeholder = ""

        def setText(self, text: str) -> None:
            changed = text != self.text
            self.text = text
            if changed:
                self._emit("textChanged(QString)", text)

        def setPlaceholderText(self, text: str) -> None:
            self.placeholder = text

    class _QComboBox(_QWidget):
        def __init__(self) -> None:
            super().__init__()
            self._items: List[Tuple[str, Any]] = []
            self.currentIndex = -1

        def addItem(self, label: str, data: Any = None) -> None:
            self._items.append((label, data))
            if self.currentIndex == -1:
                self.currentIndex = 0

        def itemData(self, idx: int) -> Any:
            if 0 <= idx < len(self._items):
                return self._items[idx][1]
            return None

        def setCurrentIndex(self, idx: int) -> None:
            iv = int(idx)
            changed = iv != self.currentIndex
            self.currentIndex = iv
            if changed:
                self._emit("currentIndexChanged(int)", iv)

    class _QPlainTextEdit(_QWidget):
        WidgetWidth = 1

        def __init__(self) -> None:
            super().__init__()
            self.plainText = ""
            self.read_only = False
            self.line_wrap_mode: Optional[int] = None
            self.max_height: Optional[int] = None

        def setReadOnly(self, flag: bool) -> None:
            self.read_only = bool(flag)

        def setLineWrapMode(self, mode: int) -> None:
            self.line_wrap_mode = mode

        def setMaximumHeight(self, h: int) -> None:
            self.max_height = int(h)

        def setPlainText(self, text: str) -> None:
            self.plainText = text

    class _QHeader:
        def __init__(self) -> None:
            self.hidden = False
            self.stretch_last = False

        def hide(self) -> None:
            self.hidden = True

        def setStretchLastSection(self, flag: bool) -> None:
            self.stretch_last = bool(flag)

    class _QTableWidgetItem:
        def __init__(self, value: str) -> None:
            self.value = value

    class _QTableWidget(_QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.rowCount = 0  # non-callable PythonQt int property
            self.columnCount = 0  # non-callable PythonQt int property
            self.headers: List[str] = []
            self.cells: Dict[Tuple[int, int], str] = {}
            self.currentRow = -1
            self.currentColumn = -1
            self._vheader = _QHeader()
            self._hheader = _QHeader()

        def setEditTriggers(self, _v: Any) -> None:
            pass

        def setSelectionBehavior(self, _v: Any) -> None:
            pass

        def setSelectionMode(self, _v: Any) -> None:
            pass

        def setSortingEnabled(self, _v: Any) -> None:
            pass

        def verticalHeader(self) -> _QHeader:
            return self._vheader

        def horizontalHeader(self) -> _QHeader:
            return self._hheader

        def setColumnCount(self, n: int) -> None:
            self.columnCount = int(n)

        def setHorizontalHeaderLabels(self, labels: List[str]) -> None:
            self.headers = list(labels)

        def setRowCount(self, n: int) -> None:
            self.rowCount = int(n)
            if n == 0:
                self.cells.clear()
                self.currentRow = -1
                self.currentColumn = -1

        def setItem(self, row: int, col: int, item: _QTableWidgetItem) -> None:
            self.cells[(row, col)] = item.value

        def resizeColumnsToContents(self) -> None:
            pass

        def setCurrentCell(self, row: int, col: int) -> None:
            prev_row, prev_col = self.currentRow, self.currentColumn
            self.currentRow, self.currentColumn = int(row), int(col)
            self._emit("currentCellChanged(int,int,int,int)", row, col, prev_row, prev_col)

    class _QFileDialog:
        picked_files: List[str] = list(open_files or ())
        picked_dir: str = export_dir

        @classmethod
        def getOpenFileNames(cls, *_args: Any) -> List[str]:
            return list(cls.picked_files)

        @classmethod
        def getExistingDirectory(cls, *_args: Any) -> str:
            return cls.picked_dir

    qt_mod.QWidget = _QWidget
    qt_mod.QGroupBox = _QGroupBox
    qt_mod.QVBoxLayout = _QVBoxLayout
    qt_mod.QLabel = _QLabel
    qt_mod.QPushButton = _QPushButton
    qt_mod.QCheckBox = _QCheckBox
    qt_mod.QDoubleSpinBox = _QDoubleSpinBox
    qt_mod.QLineEdit = _QLineEdit
    qt_mod.QComboBox = _QComboBox
    qt_mod.QPlainTextEdit = _QPlainTextEdit
    qt_mod.QTableWidget = _QTableWidget
    qt_mod.QTableWidgetItem = _QTableWidgetItem
    qt_mod.QFileDialog = _QFileDialog
    qt_mod.QSizePolicy = SimpleNamespace(Ignored=0, Preferred=1, Fixed=2, Expanding=3)
    qt_mod.Qt = SimpleNamespace(PlainText=0)
    qt_mod.QAbstractItemView = SimpleNamespace(NoEditTriggers=0, SelectRows=1, SingleSelection=1)
    return qt_mod


class _FakeScene:
    def __init__(self) -> None:
        self.nodes: List[Any] = []

    def RemoveNode(self, node: Any) -> None:
        if node in self.nodes:
            self.nodes.remove(node)
        node._scene = None


class _FakeModelNode:
    def __init__(self, scene: _FakeScene, name: str) -> None:
        self._scene: Optional[_FakeScene] = scene
        self.name = name
        self.save_with_scene = True
        scene.nodes.append(self)

    def GetScene(self) -> Optional[_FakeScene]:
        return self._scene

    def SetSaveWithScene(self, flag: bool) -> None:
        self.save_with_scene = bool(flag)


def _make_ctk_fake(qt_mod: ModuleType) -> ModuleType:
    """Fake ``ctk`` module providing ``ctkCollapsibleButton`` defaulting to expanded until set."""
    ctk_mod = ModuleType("ctk")

    class _CtkCollapsibleButton(qt_mod.QWidget):  # type: ignore[misc]
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self.text = ""
            self.collapsed = False

    ctk_mod.ctkCollapsibleButton = _CtkCollapsibleButton
    return ctk_mod


def _is_isolated_mod(name: str) -> bool:
    return (
        name == "qt"
        or name == "ctk"
        or name == "slicer"
        or name == "ImplantVNLib"
        or name.startswith("ImplantVNLib.")
    )


@pytest.fixture(scope="module")
def panel_env():
    """Module-scoped lazy import + full sys.modules/sys.path cleanup so sibling tests stay clean."""
    orig_path = list(sys.path)
    saved_mods = {k: v for k, v in sys.modules.items() if _is_isolated_mod(k)}
    added_path = str(_SLICER_PKG)
    if added_path not in sys.path:
        sys.path.insert(0, added_path)
    try:
        guide_step = importlib.import_module("ImplantVNLib.logic.guide_export_step")
        panel_mod = importlib.import_module("ImplantVNLib.ui.drill_protocol_panel")
        yield SimpleNamespace(guide_step=guide_step, panel_mod=panel_mod)
    finally:
        for name in [k for k in list(sys.modules.keys()) if _is_isolated_mod(k)]:
            if name not in saved_mods:
                sys.modules.pop(name, None)
        for name, mod in saved_mods.items():
            sys.modules[name] = mod
        sys.path[:] = orig_path


@pytest.fixture(autouse=True)
def _restore_qt_ctk_per_test():
    had_qt = "qt" in sys.modules
    orig_qt = sys.modules.get("qt")
    had_ctk = "ctk" in sys.modules
    orig_ctk = sys.modules.get("ctk")
    try:
        yield
    finally:
        if had_qt:
            sys.modules["qt"] = orig_qt  # type: ignore[assignment]
        else:
            sys.modules.pop("qt", None)
        if had_ctk:
            sys.modules["ctk"] = orig_ctk  # type: ignore[assignment]
        else:
            sys.modules.pop("ctk", None)


def _teeth_grid() -> np.ndarray:
    x, y = np.meshgrid(np.arange(-20, 21), np.arange(-15, 16))
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])


def _sim_inputs(guide_step: Any):
    plan = ImplantPlan("standard", 4.0, 10.0, (5.0, 2.0, 0.0), (0.0, 0.0, -1.0), "none")
    return guide_step.simulated_drill_inputs(plan, _teeth_grid(), "lower")


_VALID_PDF_SHA256 = "0123456789abcdef" * 4
_VALID_REVISION = "Rev B"
_ALPHA_SOURCE_NOTE = "FictionalAlpha IFU Rev B verified"


def _make_verified_bundle(
    *,
    manufacturer: str = "FictionalAlpha",
    system: str = "AlphaGuide",
    catalog_version: str = "2026.1",
    kit_ref: str = "ALPHA-KIT-1",
    implant_ref: str = "ALPHA-IMP-4010",
    sleeve_ref: str = "ALPHA-SLV-50",
    source_note: Optional[str] = None,
    roles: Optional[List[str]] = None,
    handpiece_head_height_mm: float = 15.0,
    available_drill_lengths_mm: Optional[List[float]] = None,
    sleeve_inner_diameter_mm: float = 5.0,
    sleeve_outer_diameter_mm: float = 6.0,
    drill_tip_length_mm: float = 0.5,
    working_length_mm: float = 20.0,
    collar_height_mm: float = 0.5,
    extra_provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    step_roles = roles or ["pilot", "twist", "final"]
    eff_source = source_note or f"{manufacturer} IFU {_VALID_REVISION} verified"
    if manufacturer == "FictionalAlpha" and source_note is None:
        eff_source = _ALPHA_SOURCE_NOTE
    verified_at = (datetime.now(timezone.utc) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "units": "mm",
        "manufacturer": manufacturer,
        "system": system,
        "catalog_version": catalog_version,
        "source_note": eff_source,
        "not_real_clinical_products": False,
        "is_template": False,
        "provenance": extra_provenance if extra_provenance is not None else {
            "document_code": f"{kit_ref}-DOC-01",
            "revision": _VALID_REVISION,
            "pdf_sha256": _VALID_PDF_SHA256,
            "publication_date": "2026-06-15",
            "pdf_page_refs": {"implants": 3, "sleeves": 7, "drill_protocol": 12},
            "human_verified": True,
            "verified_by": "BAC-SI-TAI-MAY",
            "verified_at": verified_at,
        },
        "items": [
            {
                "id": f"{implant_ref}-ID",
                "component": "implant",
                "manufacturer": manufacturer,
                "system": system,
                "model": "AlphaTaper",
                "ref": implant_ref,
                "kind": "standard",
                "platform": "ALPHA-RP",
                "diameter_mm": 4.0,
                "length_mm": 10.0,
                "apex_diameter_mm": 3.0,
            }
        ],
        "components": [
            {
                "id": f"{sleeve_ref}-ID",
                "component": "sleeve",
                "ref": sleeve_ref,
                "inner_diameter_mm": sleeve_inner_diameter_mm,
                "outer_diameter_mm": sleeve_outer_diameter_mm,
                "height_mm": 4.0,
                "offset_mm": 5.0,
            }
        ],
        "drill_kit": {
            "kit_ref": kit_ref,
            "guidance_type": "c_stop",
            "compatible_implant_refs": [implant_ref],
            "compatible_sleeve_refs": [sleeve_ref],
            "available_drill_lengths_mm": available_drill_lengths_mm or [20.0, 20.5],
            "drill_tip_length_mm": drill_tip_length_mm,
            "handpiece_head_height_mm": handpiece_head_height_mm,
            "handpiece": {
                "ref": f"{kit_ref}-HP",
                "kit_ref": kit_ref,
                "short_mm": 19.0,
                "long_mm": 28.0,
                "source": eff_source,
            },
            "drill_stop": {
                "inner_diameter_mm": 4.5,
                "outer_diameter_mm": 9.0,
                "min_wall_mm": 1.5,
                "opening_angle_deg": 150.0,
            },
            "key_od_mm": 4.8,
            "key_id_mm": 4.2,
            "drill_protocol": [
                {
                    "implant_ref": implant_ref,
                    "sleeve_ref": sleeve_ref,
                    "steps": [
                        {
                            "drill_ref": f"{kit_ref}-DRL-1",
                            "role": step_roles[0],
                            "diameter_mm": 2.0,
                            "working_length_mm": working_length_mm,
                            "collar_height_mm": collar_height_mm,
                        },
                        {
                            "drill_ref": f"{kit_ref}-DRL-2",
                            "role": step_roles[1],
                            "diameter_mm": 3.2,
                            "working_length_mm": working_length_mm,
                            "collar_height_mm": collar_height_mm,
                        },
                        {
                            "drill_ref": f"{kit_ref}-DRL-3",
                            "role": step_roles[2],
                            "diameter_mm": 4.0,
                            "working_length_mm": working_length_mm,
                            "collar_height_mm": collar_height_mm,
                        },
                    ],
                }
            ],
        },
    }


def _make_matching_vendor_sequence(
    *,
    document_revision: str = _VALID_REVISION,
    document_pdf_sha256: str = _VALID_PDF_SHA256,
    enforce_declared_order: bool = True,
    source: str = _ALPHA_SOURCE_NOTE,
    kit_ref: str = "ALPHA-KIT-1",
    sleeve_inner_diameter_mm: float = 5.0,
):
    plan = ImplantPlan(
        "standard",
        4.0,
        10.0,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        "none",
        catalog_ref="ALPHA-IMP-4010",
    )
    sleeve = SleeveSpec(sleeve_inner_diameter_mm, 6.0, 4.0, 5.0)
    hp = HandpiecePreset("ALPHA-HP", kit_ref, 19.0, 28.0, source)
    implant = {
        "component": "implant",
        "catalog_ref": "ALPHA-IMP-4010",
        "diameter_mm": 4.0,
        "length_mm": 10.0,
        "apex_diameter_mm": 3.0,
    }
    tube = {
        "component": "sleeve",
        "catalog_ref": "ALPHA-SLV-50",
        "inner_diameter_mm": sleeve_inner_diameter_mm,
        "outer_diameter_mm": 6.0,
        "height_mm": 4.0,
        "offset_mm": 5.0,
    }
    saved = {
        "schema_version": 11,
        "units": "mm",
        "catalog_version": "2026.1",
        "components": [implant, tube],
        "kit_ref": hp.kit_ref,
        "handpiece": {
            "ref": hp.ref,
            "kit_ref": hp.kit_ref,
            "short_mm": hp.short_mm,
            "long_mm": hp.long_mm,
            "source": hp.source,
        },
    }
    catalog = {
        "units": "mm",
        "catalog_version": "2026.1",
        "items": [dict(implant, ref="ALPHA-IMP-4010")],
        "components": [dict(tube, ref="ALPHA-SLV-50")],
    }
    stop = DrillStopSpec(4.5, 9.0, 1.5, 150.0)
    kit = ProtocolKitSpec(
        0.5,
        (20.0, 20.5),
        hp.kit_ref,
        ("ALPHA-IMP-4010",),
        hp,
        implant_ref="ALPHA-IMP-4010",
        sleeve_ref="ALPHA-SLV-50",
        catalog_version="2026.1",
        source=source,
        drills=(
            DrillSpec("ALPHA-DRL-1", "pilot", 2.0, 20.0),
            DrillSpec("ALPHA-DRL-2", "twist", 3.2, 20.0),
            DrillSpec("ALPHA-DRL-3", "final", 4.0, 20.0),
        ),
        guidance_type="c_stop",
        drill_stop=stop,
        enforce_declared_order=enforce_declared_order,
        document_revision=document_revision,
        document_pdf_sha256=document_pdf_sha256,
    )
    return build_drilling_sequence(plan, sleeve, kit, review_catalog(saved, catalog))


def _install_panel_env(
    monkeypatch: pytest.MonkeyPatch,
    panel_mod: Any,
    fake_qt: ModuleType,
    *,
    with_ctk: bool = True,
) -> _FakeScene:
    fake_scene = _FakeScene()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    if with_ctk:
        monkeypatch.setitem(sys.modules, "ctk", _make_ctk_fake(fake_qt))
    else:
        monkeypatch.delitem(sys.modules, "ctk", raising=False)
    monkeypatch.setattr(
        panel_mod,
        "model_node_from_mesh_lps",
        lambda verts, faces, *, name, color_rgb: _FakeModelNode(fake_scene, name),
    )
    return fake_scene


def test_compat_panel_pass_warn_fail_and_zero_fabrication(
    monkeypatch: pytest.MonkeyPatch, panel_env: Any
) -> None:
    panel_mod = panel_env.panel_mod
    fake_qt = _make_pythonqt_fake()
    _install_panel_env(monkeypatch, panel_mod, fake_qt)
    panel = panel_mod.DrillProtocolPanel()
    assert panel.compat_group is not None
    assert panel.card_group is not None
    assert panel.compat_group.collapsed is True
    assert panel.card_group.collapsed is True

    # 1. Fail-closed with zero fabricated vendor specs when no catalog is loaded.
    assert panel.check_kit_compatibility() is None
    assert panel.compat_error == "MISSING_CATALOG_BUNDLE"
    assert panel.compat_table.rowCount == 0
    assert "không tự bịa" in panel.compat_status.text

    # 2. Verified READY_FOR_L6 bundle -> PASS with exact Fraction rationale.
    alpha = _make_verified_bundle()
    matrix = panel.check_kit_compatibility([alpha], require_verified_vendor=True)
    assert matrix is not None
    assert panel.compat_table.rowCount == 1
    assert panel.compat_table.columnCount == len(panel_mod.COMPAT_TABLE_HEADERS)
    assert panel.compat_table.cells[(0, 0)] == "PASS"
    assert "1/10" in panel.compat_table.cells[(0, 5)]
    assert "-> 39/2" in panel.compat_table.cells[(0, 4)]
    assert "69/2" in panel.compat_detail.plainText
    assert "1/10" in panel.compat_detail.plainText
    assert "draft_ai" in panel.compat_detail.plainText

    # 3. Posterior mouth-opening margin -> WARN (34.5 > 38 - 5 = 33).
    panel.max_opening_spin.setValue(38.0)
    assert panel.compat_table.rowCount == 0  # stale PASS wiped immediately!
    assert panel.compat_matrix is None
    panel.compat_check_btn.click()
    assert panel.compat_table.rowCount == 1
    assert panel.compat_table.cells[(0, 0)] == "WARN"
    assert "POSTERIOR_MOLAR_ACCESS_WARNING" in panel.compat_table.cells[(0, 6)]

    # 4. Insufficient mouth opening -> FAIL (34.5 > 34.4).
    panel.max_opening_spin.setValue(34.4)
    panel.compat_check_btn.click()
    assert panel.compat_table.cells[(0, 0)] == "FAIL"
    assert "MOUTH_OPENING_INSUFFICIENT" in panel.compat_table.cells[(0, 6)]

    # 5. Cross-vendor & cortical partial-depth role -> FAIL (zero crash, zero bypass).
    beta_mismatch = _make_verified_bundle(
        manufacturer="FictionalBeta",
        system="BetaSystem",
        catalog_version="2026.2",
        kit_ref="BETA-KIT-1",
        implant_ref="BETA-IMP-4010",
        sleeve_ref="BETA-SLV-50",
    )
    panel.max_opening_spin.setValue(40.0)
    panel.check_kit_compatibility([alpha, beta_mismatch], require_verified_vendor=True)
    statuses = [panel.compat_table.cells[(r, 0)] for r in range(panel.compat_table.rowCount)]
    assert "PASS" in statuses and "FAIL" in statuses
    reasons_joined = " ".join(
        panel.compat_table.cells[(r, 6)] for r in range(panel.compat_table.rowCount)
    )
    assert "CROSS_KIT_MISMATCH" in reasons_joined

    cortical_bundle = _make_verified_bundle(roles=["pilot", "cortical", "final"])
    assert panel.check_kit_compatibility([cortical_bundle], require_verified_vendor=True) is None
    assert panel.compat_error == "CATALOG_NOT_READY_FOR_L6"
    assert panel.compat_table.rowCount == 0
    # In demo_only mode, cortical partial-depth role is still shown as FAIL (never WARN/PASS).
    panel.check_kit_compatibility([cortical_bundle], require_verified_vendor=False)
    assert panel.compat_table.cells[(0, 0)] == "FAIL"
    assert "UNMODELLED_PARTIAL_DEPTH_ROLE" in panel.compat_table.cells[(0, 6)]

    # 6. Case clear() removes loaded bundles, badges, and preview cleanly.
    panel.clear("Đổi ca")
    assert panel.compat_matrix is None
    assert panel.compat_table.rowCount == 0
    assert panel.check_kit_compatibility() is None
    assert panel.compat_error == "MISSING_CATALOG_BUNDLE"
    panel.dispose()
    assert panel.widget is None


def test_compat_synthetic_template_blocked_and_demo_mode_never_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, panel_env: Any
) -> None:
    panel_mod = panel_env.panel_mod
    fake_qt = _make_pythonqt_fake(open_files=[str(_VENDOR_TEMPLATE)])
    _install_panel_env(monkeypatch, panel_mod, fake_qt)
    panel = panel_mod.DrillProtocolPanel()

    # Load repo TEMPLATE via file dialog button -> blocked fail-closed by default.
    panel.load_catalog_btn.click()
    assert "Đã nạp 1 danh mục JSON" in panel.compat_status.text
    panel.compat_check_btn.click()
    assert panel.compat_matrix is None
    assert panel.compat_error == "SYNTHETIC_CATALOG_BLOCKED"
    assert "FAIL" in panel.compat_status.text
    assert panel.compat_table.rowCount == 0

    # Non-READY_FOR_L6 bundles (minimal provenance, missing drill_stop, human_verified=False,
    # mixed drill_kit+drill_kits, drill_kits-only, incompatible sleeve/drill diameter) MUST fail closed.
    minimal_non_l6 = _make_verified_bundle(
        extra_provenance={
            "human_verified": True,
            "verified_by": "BAC-SI-TAI-MAY",
            "verified_at": "2026-12-19T00:00:00Z",
        }
    )
    assert panel.check_kit_compatibility([minimal_non_l6], require_verified_vendor=True) is None
    assert panel.compat_error == "CATALOG_NOT_READY_FOR_L6"

    no_stop = _make_verified_bundle()
    del no_stop["drill_kit"]["drill_stop"]
    assert panel.check_kit_compatibility([no_stop], require_verified_vendor=True) is None
    assert panel.compat_error == "CATALOG_NOT_READY_FOR_L6"

    mixed_kits = _make_verified_bundle()
    mixed_kits["drill_kits"] = [deepcopy(mixed_kits["drill_kit"])]
    assert panel.check_kit_compatibility([mixed_kits], require_verified_vendor=True) is None
    assert panel.compat_error == "CATALOG_NOT_READY_FOR_L6"

    legacy_only = _make_verified_bundle()
    legacy_only["drill_kits"] = [legacy_only.pop("drill_kit")]
    assert panel.check_kit_compatibility([legacy_only], require_verified_vendor=True) is None
    assert panel.compat_error == "CATALOG_NOT_READY_FOR_L6"

    bad_diam = _make_verified_bundle(sleeve_inner_diameter_mm=3.8, sleeve_outer_diameter_mm=6.0)
    assert panel.check_kit_compatibility([bad_diam], require_verified_vendor=True) is None
    assert panel.compat_error == "CATALOG_NOT_READY_FOR_L6"
    # Even in demo_only mode, drill >= sleeve ID MUST be FAIL (never WARN/PASS).
    panel.check_kit_compatibility([bad_diam], require_verified_vendor=False)
    assert panel.compat_table.cells[(0, 0)] == "FAIL"
    assert "DRILL_EXCEEDS_SLEEVE_ID" in panel.compat_table.cells[(0, 6)]

    # Even with demo_only checked, a clean unverified bundle can ONLY show WARN (never PASS).
    unverified_clean = _make_verified_bundle(
        extra_provenance={
            "document_code": "ALPHA-DOC-01",
            "revision": _VALID_REVISION,
            "pdf_sha256": _VALID_PDF_SHA256,
            "publication_date": "2026-06-15",
            "pdf_page_refs": {"implants": 3, "sleeves": 7, "drill_protocol": 12},
            "human_verified": False,
            "verified_by": None,
            "verified_at": None,
        }
    )
    panel.load_catalog_bundles([unverified_clean])
    assert panel.check_kit_compatibility() is None
    assert panel.compat_error == "CATALOG_NOT_READY_FOR_L6"

    panel.demo_catalog_checkbox.setChecked(True)
    matrix_demo = panel.check_kit_compatibility()
    assert matrix_demo is not None and matrix_demo.demo_only is True
    assert panel.compat_table.cells[(0, 0)] == "WARN"
    assert "DEMO_ONLY_UNVERIFIED_CATALOG" in panel.compat_table.cells[(0, 6)]

    # Flipping demo_only back off wipes the stale WARN immediately.
    panel.demo_catalog_checkbox.setChecked(False)
    assert panel.compat_table.rowCount == 0
    assert panel.compat_matrix is None

    # Malformed JSON, NaN, duplicate keys, leaf symlink, parent symlink, >10MB -> zero-echo rejection.
    bad_nan = tmp_path / "SecretPatient_999_nan.json"
    bad_nan.write_text('{"units": "mm", "val": NaN}', encoding="utf-8")
    with pytest.raises(KitCompatibilityError) as exc_nan:
        panel.load_catalog_files([bad_nan])
    assert exc_nan.value.code == "CATALOG_JSON_INVALID"
    assert "SecretPatient_999" not in panel.compat_status.text
    assert panel.compat_error == "CATALOG_JSON_INVALID"

    dup_keys = tmp_path / "SecretPatient_888_dup.json"
    dup_keys.write_text('{"units": "mm", "units": "cm"}', encoding="utf-8")
    with pytest.raises(KitCompatibilityError) as exc_dup:
        panel.load_catalog_files([dup_keys])
    assert exc_dup.value.code == "CATALOG_JSON_INVALID"
    assert "SecretPatient_888" not in panel.compat_status.text

    sym = tmp_path / "SecretPatient_777_link.json"
    try:
        sym.symlink_to(bad_nan)
    except OSError:
        pass
    else:
        with pytest.raises(KitCompatibilityError) as exc_sym:
            panel.load_catalog_files([sym])
        assert exc_sym.value.code == "CATALOG_SYMLINK_REJECTED"
        assert "SecretPatient_777" not in panel.compat_status.text

    real_parent = tmp_path / "SecretRealDir_666"
    real_parent.mkdir()
    good_inside = real_parent / "alpha.json"
    good_inside.write_text(json.dumps(_make_verified_bundle()), encoding="utf-8")
    sym_parent = tmp_path / "SecretSymDir_666"
    try:
        sym_parent.symlink_to(real_parent, target_is_directory=True)
    except OSError:
        pass
    else:
        with pytest.raises(KitCompatibilityError) as exc_psym:
            panel.load_catalog_files([sym_parent / "alpha.json"])
        assert exc_psym.value.code == "CATALOG_SYMLINK_REJECTED"
        assert "SecretSymDir_666" not in panel.compat_status.text
        assert "SecretRealDir_666" not in panel.compat_status.text

    huge_file = tmp_path / "SecretHuge_555.json"
    with huge_file.open("wb") as fh:
        fh.truncate(10 * 1024 * 1024 + 1)
    with pytest.raises(KitCompatibilityError) as exc_huge:
        panel.load_catalog_files([huge_file])
    assert exc_huge.value.code == "CATALOG_FILE_TOO_LARGE"
    assert "SecretHuge_555" not in panel.compat_status.text

    # str/bytes/bytearray/dict/non-dict must fail closed AND wipe stale loaded bundles.
    panel.load_catalog_bundles([_make_verified_bundle()])
    for bad_arg in ("invalid", b"invalid", bytearray(b"x"), {"units": "mm"}):
        with pytest.raises(KitCompatibilityError):
            panel.load_catalog_bundles(bad_arg)  # type: ignore[arg-type]
    with pytest.raises(KitCompatibilityError) as exc_item:
        panel.load_catalog_bundles(["not-a-dict"])  # type: ignore[list-item]
    assert exc_item.value.code == "INVALID_BUNDLE"

    panel.load_catalog_bundles([_make_verified_bundle()])
    assert panel.check_kit_compatibility("invalid") is None  # type: ignore[arg-type]
    assert panel.compat_error == "MISSING_CATALOG_BUNDLE"
    # Calling again with no arg MUST NOT resurrect the prior bundle!
    assert panel.check_kit_compatibility() is None
    assert panel.compat_error == "MISSING_CATALOG_BUNDLE"
    panel.dispose()


def test_surgical_card_preview_export_watermark_phi_f06_and_no_auto_approve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, panel_env: Any
) -> None:
    panel_mod = panel_env.panel_mod
    export_dir = tmp_path / "card_out"
    fake_qt = _make_pythonqt_fake(export_dir="")
    _install_panel_env(monkeypatch, panel_mod, fake_qt)

    graph = ReviewGraph()
    graph.add(Artifact("plan", "plan", 1, "draft_ai"))
    graph_snapshot = deepcopy(vars(graph))

    panel = panel_mod.DrillProtocolPanel()

    # 1. Missing sequence fails closed.
    assert panel.preview_surgical_card(case_code="CASE-001", site_fdi=36) is None
    assert "MISSING_DRILLING_SEQUENCE" in (panel.last_card_error or "")

    # 2. Load simulated drill sequence -> missing FDI still fails closed.
    demo, sleeve, kit, review, opening = _sim_inputs(panel_env.guide_step)
    panel.refresh(demo, sleeve, kit, review, opening_direction_lps=opening)
    assert panel.preview_surgical_card(case_code="CASE-001") is None
    assert "INVALID_FDI_TOOTH" in (panel.last_card_error or "")

    # 3. Select FDI 36 and preview (zero disk writes, mandatory CS-2 watermark).
    fdi_idx = next(i for i, (_, data) in enumerate(panel.card_fdi_combo._items) if data == 36)
    panel.card_fdi_combo.setCurrentIndex(fdi_idx)
    panel.card_case_code_edit.setText("CASE-SIM-036")
    panel.card_preview_btn.click()
    assert panel.last_card_input is not None
    assert panel.last_card_input.review_status == "draft_ai"
    assert panel.last_card_input.research_only is True
    assert panel.last_card_input.catalog_provenance_status == CATALOG_PROVENANCE_SYNTHETIC
    assert panel.last_card_input.requires_demo_watermark is True
    assert DEMO_WATERMARK_TEXT in (panel.last_card_html or "")
    assert DEMO_WATERMARK_TEXT in (panel.last_card_svg or "")
    svg_root = ET.fromstring(panel.last_card_svg or "")
    assert svg_root.tag.endswith("svg")
    assert not export_dir.exists()

    # 4. Export button cancelled -> zero files written.
    panel.card_export_btn.click()
    assert not export_dir.exists()
    assert "chưa chọn thư mục" in panel.card_status.text

    # 5. Export button with directory -> atomic bundle + SHA-256 + watermark_applied=True.
    fake_qt.QFileDialog.picked_dir = str(export_dir)
    panel.card_export_btn.click()
    res = panel.last_card_export_result
    assert res is not None
    assert res.html_path.is_file() and res.svg_path.is_file() and res.manifest_path.is_file()
    for path, key in (
        (res.html_path, "surgical_drill_card.html"),
        (res.svg_path, "fdi_arch_map.svg"),
        (res.manifest_path, "surgical_card_manifest.json"),
    ):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == res.sha256[key]
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["review_status"] == "draft_ai"
    assert manifest["watermark_applied"] is True
    assert manifest["research_only"] is True

    # 6. Auto-approve attempts are strictly forbidden.
    with pytest.raises(SurgicalCardError, match="UI_AUTO_APPROVE_FORBIDDEN"):
        panel.build_surgical_card_input(case_code="CASE-SIM-036", site_fdi=36, review_status="approved")
    approved_card = SurgicalCardInput(
        case_code="CASE-VER-036",
        implants=(
            SurgicalImplantRow(
                site_fdi=36,
                implant_id="IMP-36",
                manufacturer="FictionalAlpha",
                catalog_ref="ALPHA-IMP-4010",
                diameter_mm=4.0,
                length_mm=10.0,
                sleeve_offset_mm=5.0,
                sleeve_height_mm=4.0,
                drill_steps=(
                    DrillStepRow(1, "ALPHA-DRL-1", "pilot", 2.0, 20.0, 19.0, 1.0, site_fdi=36),
                ),
            ),
        ),
        catalog_provenance_status=CATALOG_PROVENANCE_VERIFIED,
        is_demo_or_synthetic=False,
        research_only=False,
        review_status="approved",
    )
    assert panel.export_surgical_card_bundle(tmp_path / "blocked_approved", card_input=approved_card) is None
    assert panel.last_card_error == "review_status: UI_AUTO_APPROVE_FORBIDDEN"
    assert not (tmp_path / "blocked_approved").exists()

    # CS-2 contrast check: engine omits watermark only for externally approved verified cards.
    approved_html = render_surgical_card_html(approved_card)
    assert DEMO_WATERMARK_TEXT not in approved_html
    assert "Đã được bác sĩ phê duyệt" in approved_html

    # 7. Verified compat matrix + matching vendor sequence upgrades provenance ONLY,
    #    keeping research_only=True, review_status='draft_ai', and watermark ON.
    vendor_seq = _make_matching_vendor_sequence()
    panel.vendor_sequence = vendor_seq
    panel.sequence = None
    panel.check_kit_compatibility([_make_verified_bundle()], require_verified_vendor=True)
    ver_preview = panel.preview_surgical_card(case_code="CASE-VER-036", site_fdi=36)
    assert ver_preview is not None
    ver_card, ver_html, _ = ver_preview
    assert ver_card.catalog_provenance_status == CATALOG_PROVENANCE_VERIFIED
    assert ver_card.is_demo_or_synthetic is False
    assert ver_card.research_only is True
    assert ver_card.review_status == "draft_ai"
    assert ver_card.requires_demo_watermark is True
    assert DEMO_WATERMARK_TEXT in ver_html

    # 8. Cortical-blocked combo (in demo_only mode) must NOT false-trigger F06 via reason_vi.
    panel.check_kit_compatibility(
        [_make_verified_bundle(roles=["pilot", "cortical", "final"])],
        require_verified_vendor=False,
    )
    cort_preview = panel.preview_surgical_card(case_code="CASE-PARTIAL-036", site_fdi=36)
    assert cort_preview is not None
    cort_card = cort_preview[0]
    assert cort_card.catalog_provenance_status == CATALOG_PROVENANCE_SYNTHETIC
    assert cort_card.requires_demo_watermark is True
    compat_qc = next(q for q in cort_card.qc_items if q.check_id == "KIT-COMPAT-MATRIX")
    assert compat_qc.status == "BLOCK"
    assert "UNMODELLED_PARTIAL_DEPTH_ROLE" in compat_qc.detail

    # 8b. Sequence provenance/order mismatch or forged VERIFIED_VENDOR card MUST NOT bypass provenance!
    panel.check_kit_compatibility([_make_verified_bundle()], require_verified_vendor=True)
    for bad_seq in (
        _make_matching_vendor_sequence(document_pdf_sha256="f" * 64),
        _make_matching_vendor_sequence(enforce_declared_order=False),
        _make_matching_vendor_sequence(sleeve_inner_diameter_mm=5.2),
        _make_matching_vendor_sequence(source="simulated demo"),
    ):
        panel.vendor_sequence = bad_seq
        prev_bad = panel.preview_surgical_card(case_code="CASE-MISMATCH-036", site_fdi=36)
        assert prev_bad is not None
        assert prev_bad[0].catalog_provenance_status == CATALOG_PROVENANCE_SYNTHETIC
        assert prev_bad[0].is_demo_or_synthetic is True
        assert prev_bad[0].requires_demo_watermark is True
    panel.vendor_sequence = vendor_seq

    # Changing case_code or FDI invalidates stale card preview immediately.
    panel.card_case_code_edit.setText("CASE-NEW-036")
    assert panel.last_card_input is None
    assert panel.card_preview_text.plainText == ""
    panel.card_preview_btn.click()
    assert panel.last_card_input is not None
    panel.card_fdi_combo.setCurrentIndex(fdi_idx + 1)
    assert panel.last_card_input is None
    assert panel.card_preview_text.plainText == ""
    panel.card_fdi_combo.setCurrentIndex(fdi_idx)

    # Forged VERIFIED_VENDOR card_input rejected when no READY_FOR_L6 binding is active.
    panel.clear("Reset before forged card check")
    forged_ver_draft = SurgicalCardInput(
        case_code="CASE-FORGED-036",
        implants=ver_card.implants,
        catalog_provenance_status=CATALOG_PROVENANCE_VERIFIED,
        is_demo_or_synthetic=False,
        research_only=True,
        review_status="draft_ai",
    )
    assert panel.export_surgical_card_bundle(tmp_path / "blocked_forged", card_input=forged_ver_draft) is None
    assert panel.last_card_error == "catalog_provenance_status: UNVERIFIED_CARD_PROVENANCE"
    assert not (tmp_path / "blocked_forged").exists()

    # Re-establish sequence & verify failed export clears any stale preview/export state.
    panel.refresh(demo, sleeve, kit, review, opening_direction_lps=opening)
    assert panel.preview_surgical_card(case_code="CASE-OK-036", site_fdi=36) is not None
    assert panel.export_surgical_card_bundle(tmp_path / "card_ok2", case_code="CASE-OK-036", site_fdi=36) is not None
    assert panel.export_surgical_card_bundle(tmp_path / "card_fail", case_code="BN_NGUYEN_VAN_A", site_fdi=36) is None
    assert panel.last_card_input is None
    assert panel.last_card_html is None
    assert panel.last_card_svg is None
    assert panel.last_card_export_result is None
    assert panel.card_preview_text.plainText == ""
    assert DEMO_WATERMARK_TEXT in panel.card_watermark_label.text

    # 8c. PHI/host-path in seq.kit.implant_ref is never echoed into compat_status.
    panel.vendor_sequence = SimpleNamespace(
        kit=SimpleNamespace(implant_ref="/Users/secret_patient/cbct.nii", sleeve_ref="S", kit_ref="K")
    )
    panel.sequence = None
    panel.check_kit_compatibility([_make_verified_bundle()], require_verified_vendor=True)
    assert "secret_patient" not in panel.compat_status.text
    assert "/Users/" not in panel.compat_status.text
    panel.refresh(demo, sleeve, kit, review, opening_direction_lps=opening)

    # 9. Zero-echo PHI / DICOM / F06 rejection on case_code and clinical_notes.
    assert panel.preview_surgical_card(case_code="BN_NGUYEN_VAN_A", site_fdi=36) is None
    assert "BN_NGUYEN_VAN_A" not in panel.card_status.text
    assert panel.preview_surgical_card(
        case_code="CASE-036", site_fdi=36, clinical_notes="Mat do xuong Misch D2 850 HU"
    ) is None
    assert "Misch" not in panel.card_status.text
    assert "850" not in panel.card_status.text

    # 10. Symlink export target rejected cleanly without leaking target path.
    real_dir = tmp_path / "real_target_secret"
    real_dir.mkdir()
    link_dir = tmp_path / "symlink_export_secret"
    try:
        link_dir.symlink_to(real_dir, target_is_directory=True)
    except OSError:
        pass
    else:
        assert panel.export_surgical_card_bundle(link_dir, case_code="CASE-036", site_fdi=36) is None
        assert "symlink_export_secret" not in panel.card_status.text
        assert "SYMLINK_OR_REPARSE_POINT_REJECTED" in (panel.last_card_error or "")

    assert vars(graph) == graph_snapshot
    panel.dispose()


def test_wrap_safe_374px_pythonqt_properties_and_py39_ast_clean(
    monkeypatch: pytest.MonkeyPatch, panel_env: Any
) -> None:
    panel_mod = panel_env.panel_mod
    fake_qt = _make_pythonqt_fake()
    _install_panel_env(monkeypatch, panel_mod, fake_qt, with_ctk=True)
    panel = panel_mod.DrillProtocolPanel()
    assert panel.compat_group.collapsed is True
    assert panel.card_group.collapsed is True

    ignored = fake_qt.QSizePolicy.Ignored
    for w in (
        panel.status,
        panel.table,
        panel.compat_group,
        panel.load_catalog_btn,
        panel.max_opening_spin,
        panel.demo_catalog_checkbox,
        panel.compat_check_btn,
        panel.compat_status,
        panel.compat_table,
        panel.compat_detail,
        panel.card_group,
        panel.card_case_code_edit,
        panel.card_fdi_combo,
        panel.card_watermark_label,
        panel.card_preview_btn,
        panel.card_export_btn,
        panel.card_status,
        panel.card_preview_text,
    ):
        assert w.size_policy is not None and w.size_policy[0] == ignored

    assert panel.compat_table.horizontalHeader().stretch_last is True
    assert panel.compat_detail.read_only is True
    assert panel.compat_detail.line_wrap_mode == fake_qt.QPlainTextEdit.WidgetWidth
    assert panel.card_preview_text.read_only is True
    assert panel.card_preview_text.line_wrap_mode == fake_qt.QPlainTextEdit.WidgetWidth

    panel.dispose()
    # Every registered connection cleanly detached.
    assert panel._connections == []

    # Fallback without ctk still builds QGroupBox cleanly without crashing.
    _install_panel_env(monkeypatch, panel_mod, fake_qt, with_ctk=False)
    fb_panel = panel_mod.DrillProtocolPanel()
    assert isinstance(fb_panel.compat_group, fake_qt.QGroupBox)
    assert isinstance(fb_panel.card_group, fake_qt.QGroupBox)
    fb_panel.dispose()
    assert fb_panel._connections == []

    # Py3.9 AST clean, zero bare except, zero forbidden Qt method calls in panel source.
    for path in (_PANEL_PATH, Path(__file__).resolve()):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except in {path}:{node.lineno}"
            if path == _PANEL_PATH and isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {
                    "rowCount",
                    "columnCount",
                    "isChecked",
                    "currentRow",
                    "currentColumn",
                }, f"PythonQt property called as method: {node.func.attr}() at line {node.lineno}"
