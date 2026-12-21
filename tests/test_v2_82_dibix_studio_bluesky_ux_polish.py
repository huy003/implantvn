"""V2-82 tests: BlueSkyPlan-style DIBIX Studio UX polish & chairside ergonomics.

Covers:
1. All 8 clinical keyboard shortcuts (Ctrl+1/2/3, Ctrl+Z/Y, Ctrl+S, Ctrl+D, Ctrl+P),
   CS-2 / TOCTOU / missing-kit fail-closed PDF blocking (0 PDF, 0 bypass),
   real-Qt-style QShortcut wiring & 100% cleanup on dispose() (0 callbacks, GC clean),
   and PHI-safe HUD status bar.
2. PHI-safe CaseReadinessSummary across ChairsidePanel & MainShell on both
   real_lower and real_upper (including adversarial patient name/phone/CCCD/path
   injection -> 0 leaks, 0 ReviewGraph mutation).
3. Read-only summarize_catalog_specs(catalog) on valid multi-kind catalogs,
   empty/malformed inputs, SYNTHETIC/template demo catalogs, and RealSetupDialog
   without loosening clinic unlock gates.
4. Zero legacy ortho-brand strings across the entire slicer/ tree.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, List, Optional
from unittest.mock import Mock
import weakref

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.branding import DEFAULT_BRAND  # noqa: E402
from ImplantVNLib.logic import real_unlock  # noqa: E402
from ImplantVNLib.logic.canal_step import build_canal_draft  # noqa: E402
from ImplantVNLib.logic.implant_edit import CLINICIAN_CANAL_INPUT, EditPose  # noqa: E402
from ImplantVNLib.logic.real_sample import (  # noqa: E402
    CLINIC_DATA_KIND,
    REAL_DATA_KIND,
    MeshData,
    RealSampleBundle,
    real_bundle_dir,
)
from ImplantVNLib.logic.real_unlock import ApprovedValues  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import chairside_panel, main_shell, real_setup_dialog, studio_chrome as chrome  # noqa: E402
from ivn import real_setup as setup  # noqa: E402
from ivn.catalog import CatalogItem, HandpiecePreset, load_catalog, review_catalog  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.drill_protocol import DrillSpec, DrillStopSpec, ProtocolKitSpec, build_drilling_sequence  # noqa: E402
from ivn.guide import SleeveSpec  # noqa: E402

DOCTOR = "BAC-SI-TAI-MAY"


# ---------------------------------------------------------------------------
# Lightweight fake Qt runtime WITH QShortcut / QKeySequence / QDialog / QTable
# ---------------------------------------------------------------------------
class _FakeSignal:
    def __init__(self) -> None:
        self._callbacks: List[Any] = []

    def connect(self, fn: Any) -> None:
        self._callbacks.append(fn)

    def disconnect(self, fn: Any) -> None:
        self._callbacks = [cb for cb in self._callbacks if cb is not fn and cb != fn]

    def emit(self, *args: Any) -> None:
        for fn in list(self._callbacks):
            fn(*args)


class _FakeKeySequence:
    def __init__(self, text: str) -> None:
        self._text = str(text)

    def toString(self) -> str:
        return self._text


class _FakeShortcut:
    def __init__(self, seq: Any, parent: Any) -> None:
        self.seq = seq
        self.parent = parent
        self.context: Any = None
        self.enabled = True
        self.deleted = False
        self.activated = _FakeSignal()
        if hasattr(parent, "_children"):
            parent._children.append(self)

    def setContext(self, ctx: Any) -> None:
        self.context = ctx

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setParent(self, parent: Any) -> None:
        self.parent = parent

    def deleteLater(self) -> None:
        self.deleted = True

    def trigger(self) -> None:
        if self.enabled:
            self.activated.emit()


class _FakeWidget:
    def __init__(self, text: Any = "") -> None:
        self._text = str(text) if isinstance(text, str) else ""
        self._object_name = ""
        self._tooltip = ""
        self._stylesheet = ""
        self._window_title = ""
        self._visible = True
        self._enabled = True
        self._checkable = False
        self._checked = False
        self._height: Optional[int] = None
        self.focused = False
        self._children: List[Any] = []
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()

    @property
    def text(self) -> str:
        return self._text

    @property
    def checked(self) -> bool:
        return self._checked

    @property
    def visible(self) -> bool:
        return self._visible

    @property
    def enabled(self) -> bool:
        return self._enabled

    def setText(self, text: str) -> None:
        self._text = str(text)

    def setTextFormat(self, _fmt: Any) -> None:
        pass

    def setObjectName(self, name: str) -> None:
        self._object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self._tooltip = str(tip)

    def setStyleSheet(self, qss: str) -> None:
        self._stylesheet = str(qss)

    def setWindowTitle(self, title: str) -> None:
        self._window_title = str(title)

    def setVisible(self, vis: bool) -> None:
        self._visible = bool(vis)

    def setEnabled(self, en: bool) -> None:
        self._enabled = bool(en)

    def setWordWrap(self, _flag: bool) -> None:
        pass

    def setFixedHeight(self, height: int) -> None:
        self._height = int(height)

    def setCheckable(self, flag: bool) -> None:
        self._checkable = bool(flag)

    def setChecked(self, flag: bool) -> None:
        new_val = bool(flag)
        if new_val != self._checked:
            self._checked = new_val
            self.toggled.emit(new_val)

    def setFocus(self) -> None:
        self.focused = True

    def setModal(self, _flag: bool) -> None:
        pass

    def resize(self, _w: int, _h: int) -> None:
        pass

    def reject(self) -> None:
        pass

    def isHidden(self) -> bool:
        return not self._visible

    def click(self) -> None:
        if self._checkable:
            self.setChecked(not self._checked)
        self.clicked.emit(self._checked)


class _FakeHeader:
    def hide(self) -> None:
        pass

    def setStretchLastSection(self, _flag: bool) -> None:
        pass


class _FakeTable(_FakeWidget):
    def __init__(self) -> None:
        super().__init__()
        self.rows: int = 0
        self.cols: int = 0
        self.items: dict[tuple[int, int], Any] = {}

    def setColumnCount(self, n: int) -> None:
        self.cols = n

    def setHorizontalHeaderLabels(self, _labels: Any) -> None:
        pass

    def setEditTriggers(self, _v: Any) -> None:
        pass

    def setSelectionBehavior(self, _v: Any) -> None:
        pass

    def setAlternatingRowColors(self, _v: bool) -> None:
        pass

    def verticalHeader(self) -> _FakeHeader:
        return _FakeHeader()

    def horizontalHeader(self) -> _FakeHeader:
        return _FakeHeader()

    def setColumnWidth(self, _c: int, _w: int) -> None:
        pass

    def setRowCount(self, n: int) -> None:
        self.rows = n

    def setItem(self, r: int, c: int, item: Any) -> None:
        self.items[(r, c)] = item

    def resizeRowsToContents(self) -> None:
        pass


class _FakeLayout:
    def __init__(self, _parent: Any = None) -> None:
        self.widgets: List[Any] = []

    def setContentsMargins(self, *_args: Any) -> None:
        pass

    def setSpacing(self, _val: int) -> None:
        pass

    def addWidget(self, w: Any, *_args: Any) -> None:
        self.widgets.append(w)

    def addLayout(self, _layout: Any) -> None:
        pass

    def addStretch(self, _stretch: int = 1) -> None:
        pass


def _fake_qt(*, with_shortcuts: bool = True) -> Any:
    attrs: dict[str, Any] = dict(
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QDialog=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QTableWidget=_FakeTable,
        QTableWidgetItem=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
        QAbstractItemView=NS(NoEditTriggers=0, SelectRows=1),
        Qt=NS(PlainText=0, WindowShortcut=1),
        QTimer=NS(singleShot=lambda _ms, fn: fn()),
    )
    if with_shortcuts:
        attrs["QShortcut"] = _FakeShortcut
        attrs["QKeySequence"] = _FakeKeySequence
    return NS(**attrs)


def _fake_slicer() -> Any:
    return NS(
        vtkMRMLLayoutNode=NS(
            SlicerLayoutFourUpView=3,
            SlicerLayoutOneUp3DView=4,
            SlicerLayoutConventionalView=2,
        ),
        modules=NS(implantvn=object()),
        util=NS(selectModule=lambda _name: True),
    )


def _approved_values() -> ApprovedValues:
    vals = {
        "measurement.error_budget_mm": 0.35,
        "measurement.min_wall_mm": 1.0,
        "safety.min_implant_nerve_distance_mm": 1.5,
        "safety.min_sinus_distance_mm": 1.0,
        "safety.min_adjacent_tooth_distance_mm": 1.5,
        "safety.min_buccal_plate_mm": 1.5,
        "safety.min_lingual_plate_mm": 1.5,
        "layers.safety_margin_mm": 1.5,
        "plan_tolerance.position_mm": 0.5,
        "plan_tolerance.angle_deg": 2.0,
    }
    keys = list(vals) + ["decision.min_bone_wall_effective_mm"]
    prov = {k: {"approved_by": DOCTOR, "approved_at": "2026-12-16T00:00:00Z"} for k in keys}
    return ApprovedValues(
        values=vals,
        provenance=prov,
        rejected={},
        source_path=None,
        source_sha256_16="a1b2c3d4e5f60708",
    )


def _synthetic_real_bundle(
    jaw: str = "lower",
    *,
    data_kind: str = CLINIC_DATA_KIND,
    with_masks: bool = True,
    with_meshes: bool = True,
    case_key_override: Optional[str] = None,
    case_id_override: Optional[str] = None,
    mesh_name_override: Optional[str] = None,
    out_dir_override: Optional[Path] = None,
    extra_meta: Optional[dict[str, Any]] = None,
) -> RealSampleBundle:
    shape = (48, 48, 48)
    lower = jaw == "lower"
    bone = np.ones(shape, dtype=bool)
    teeth = np.zeros(shape, dtype=bool)
    teeth[28:36, 18:30, 18:30] = True
    structure = np.zeros(shape, dtype=bool)
    structure[12:36, 12:36, 22:26] = True
    is_clinic = data_kind == CLINIC_DATA_KIND
    case_key = case_key_override or (f"clinic_{jaw}_{'c' * 32}" if is_clinic else f"real_{jaw}")
    case_id = case_id_override or (f"IVN-{'C' * 32}" if is_clinic else f"SYNTH-{jaw}-{data_kind}")
    verts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    source_hashes = {"arrays.npz": "0" * 64, "meta.json": "1" * 64}
    seg_meta = (
        {
            "case_key": case_key,
            "case_id": case_id,
            "review_status": "draft_ai",
            "volume_sha256": source_hashes["arrays.npz"],
            "meta_sha256": source_hashes["meta.json"],
        }
        if is_clinic
        else {}
    )
    mesh_name = mesh_name_override or f"IOS_{jaw}"
    meta: dict[str, Any] = {
        "jaw": jaw,
        "requested_fdi": 46 if lower else 16,
        "dims_kji": list(shape),
        "spacing_mm": [1.0, 1.0, 1.0],
        "source_kind": "synthetic",
        "gray_min": 0,
        "gray_max": 0,
        "intensity_unit": "gray",
        "meshes": [mesh_name] if with_meshes else [],
    }
    if is_clinic:
        meta["clinic_identity"] = {"jaw": jaw, "site_fdi": 46 if lower else 16}
    if extra_meta:
        meta.update(extra_meta)
    meshes = [MeshData(name=mesh_name, vertices_lps=verts, faces=faces)] if with_meshes else []
    masks = (
        {
            "mandible" if lower else "maxilla_skull": bone,
            f"{jaw}_teeth": teeth,
            "mandibular_canal" if lower else "maxillary_sinus": structure,
        }
        if with_masks
        else {}
    )
    out_dir = out_dir_override if out_dir_override is not None else (real_bundle_dir(case_key) if is_clinic else Path("."))
    return RealSampleBundle(
        case_key=case_key,
        case_id=case_id,
        pathway="mandible" if lower else "maxilla",
        data_kind=data_kind,
        disclaimer_vi="PHANTOM TỔNG HỢP — CHỈ DÙNG KIỂM THỬ",
        volume_data=np.zeros(shape, dtype=np.int16),
        volume_affine_lps=np.eye(4),
        meshes=meshes,
        locks={},
        out_dir=out_dir,
        seg_meta=seg_meta,
        source_hashes=source_hashes,
        meta=meta,
        masks=masks,
    )


def _make_session(
    *,
    jaw: str = "lower",
    data_kind: str = CLINIC_DATA_KIND,
    workflow_mode: str = "demo",
    approve_steps: int = 0,
    set_decision_pose: bool = False,
    with_pose: bool = True,
    catalog_ref: Optional[str] = None,
    with_masks: bool = True,
    with_meshes: bool = True,
    bundle_override: Optional[RealSampleBundle] = None,
) -> tuple[ShellSession, Optional[EditPose]]:
    pathway = "mandible" if jaw == "lower" else "maxilla"
    s = ShellSession(pathway=pathway, workflow_mode=workflow_mode)
    bundle = bundle_override or _synthetic_real_bundle(
        jaw, data_kind=data_kind, with_masks=with_masks, with_meshes=with_meshes
    )
    s.load_real_bundle(bundle)
    s._approved = _approved_values()
    if approve_steps > 0 or workflow_mode == "audit":
        s.site_fdi = s.real_fdi_confirmed = 46 if jaw == "lower" else 16
        s.real_fdi_confirmed_by = DOCTOR
    if jaw == "lower":
        canal_path = build_canal_draft(
            [(24.0, y, 25.0) for y in (12.0, 24.0, 36.0)], 1.0, input_frame="CBCT_LPS"
        ).path
        s.real_inputs.update({CLINICIAN_CANAL_INPUT: lambda: canal_path, "canal_points": lambda: 3})
    if not with_pose:
        return s, None
    pose = EditPose(
        (10.0, 24.0, 30.0),
        (0.0, 0.0, -1.0 if jaw == "lower" else 1.0),
        4.0,
        10.0,
        catalog_ref,
        "none",
    )
    s.draft_implant_pose = pose
    s.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)
    if catalog_ref is not None:
        s.real_seed = pose
    if set_decision_pose:
        s.real_decision_pose = s.current_real_pose()
    for step_idx in range(1, approve_steps + 1):
        s.gate.approve_step(step_idx, DOCTOR)
    return s, s.current_real_pose()


def _graph_snapshot(session: ShellSession) -> tuple[Any, ...]:
    return (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
        session.current_step,
        session.workflow_mode,
        session.demo_bundle,
    )


def _write_vendor_catalog_and_sequence(
    tmp_path: Path,
    pose: EditPose,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Any]:
    cat = {
        "manufacturer": "VendorFixture",
        "system": "SystemV82",
        "source_note": "IFU 2026 test fixture",
        "units": "mm",
        "catalog_version": "vendor-v282-2026",
        "items": [
            {
                "manufacturer": "VendorFixture",
                "model": "VF-Taper",
                "ref": "V82-4010",
                "diameter_mm": 4.0,
                "length_mm": 10.0,
                "apex_diameter_mm": 3.0,
                "kind": "tapered",
                "platform": "internal_hex",
            }
        ],
    }
    sleeve = SleeveSpec(4.95, 6.95, 4.0, 3.0)
    hp = HandpiecePreset("V82-HP-1", "V82-KIT-1", 19.0, 31.0, "Vendor IFU 2026")
    kit = ProtocolKitSpec(
        0.5,
        (18.0, 26.0),
        "V82-KIT-1",
        ("V82-4010",),
        hp,
        implant_ref="V82-4010",
        sleeve_ref="V82-SLV-1",
        source="Vendor IFU 2026 (verified)",
        catalog_version="vendor-v282-2026",
        drills=(
            DrillSpec("V82-P20", "pilot", 2.0, 18.0),
            DrillSpec("V82-T25", "twist", 2.5, 26.0),
            DrillSpec("V82-F30", "final", 3.0, 26.0),
        ),
        guidance_type="c_stop",
        drill_stop=DrillStopSpec(4.95, 8.95, 2.0, 90.0),
    )
    cat["components"] = [
        {
            "component": "sleeve",
            "ref": kit.sleeve_ref,
            "inner_diameter_mm": sleeve.inner_diameter_mm,
            "outer_diameter_mm": sleeve.outer_diameter_mm,
            "height_mm": sleeve.height_mm,
            "offset_mm": sleeve.offset_mm,
            "lip": None,
        }
    ]
    cat["drill_kits"] = [
        {
            "kit_ref": kit.kit_ref,
            "implant_ref": kit.implant_ref,
            "sleeve_ref": kit.sleeve_ref,
            "source": kit.source,
            "catalog_version": kit.catalog_version,
            "drill_tip_length_mm": kit.drill_tip_length_mm,
            "available_drill_lengths_mm": list(kit.available_drill_lengths_mm),
            "handpiece": asdict(hp),
            "drills": [asdict(d) for d in kit.drills],
            "guidance_type": "c_stop",
            "drill_stop": asdict(kit.drill_stop),
        }
    ]
    cat_path = tmp_path / "vendor_catalog_v282.json"
    cat_path.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(cat_path))
    monkeypatch.setenv(real_unlock.ENV_UNLOCK_FILE, str(tmp_path / "missing_unlock.json"))
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "missing_price.json"))

    plan = ImplantPlan("tapered", 4.0, 10.0, pose.platform_lps, pose.axis_lps, "none", catalog_ref="V82-4010")
    saved = {
        "schema_version": 11,
        "units": "mm",
        "catalog_version": kit.catalog_version,
        "kit_ref": kit.kit_ref,
        "handpiece": asdict(kit.handpiece),
        "components": [
            {
                "catalog_ref": "V82-4010",
                "component": "implant",
                "diameter_mm": 4.0,
                "length_mm": 10.0,
                "apex_diameter_mm": 3.0,
            },
            dict(catalog_ref=kit.sleeve_ref, component="sleeve", **asdict(sleeve)),
        ],
    }
    current = {
        "units": "mm",
        "catalog_version": kit.catalog_version,
        "items": [dict(saved["components"][0], ref="V82-4010")],
        "components": [dict(saved["components"][1], ref=kit.sleeve_ref)],
    }
    seq = build_drilling_sequence(plan, sleeve, kit, review_catalog(saved, current))
    return cat_path, seq


def _make_shell(
    session: ShellSession,
    tmp_path: Path,
    *,
    actor: str = DOCTOR,
    drilling_sequence_provider: Any = None,
) -> tuple[main_shell.ImplantVNShellView, dict[str, Mock], Mock]:
    shell = main_shell.ImplantVNShellView(session)
    shell.pdf_output_dir = tmp_path
    shell._status_label = _FakeWidget("")
    shell._clinician_input = NS(text=actor)
    shell.drilling_sequence_provider = drilling_sequence_provider
    shell._demo_case_combo = NS(findData=lambda k: 0 if k in ("real_lower", "real_upper") else -1)
    buttons = {k: Mock(enabled=True) for k in ("undo", "redo", "save")}
    clinic_save = Mock(enabled=True)
    clinic_save.isHidden.return_value = False
    shell.session_panel = NS(_buttons=buttons, _clinic_save=clinic_save)
    shell.implant_edit_panel = NS(editor=None, undo_btn=Mock(enabled=True))
    return shell, buttons, clinic_save


# ---------------------------------------------------------------------------
# 1. Clinical Keyboard Shortcuts & HUD Status Bar
# ---------------------------------------------------------------------------
def test_shortcut_table_spec_normalization_and_evil_str() -> None:
    expected_keys = ("Ctrl+1", "Ctrl+2", "Ctrl+3", "Ctrl+Z", "Ctrl+Y", "Ctrl+S", "Ctrl+D", "Ctrl+P")
    assert tuple(spec.key_seq for spec in chrome.STUDIO_SHORTCUTS) == expected_keys
    assert len(chrome.STUDIO_SHORTCUTS) == 8
    with pytest.raises(FrozenInstanceError):
        chrome.STUDIO_SHORTCUTS[0].key_seq = "Alt+1"  # type: ignore[misc]

    assert chrome.normalize_shortcut_sequence("ctrl + 1") == "Ctrl+1"
    assert chrome.normalize_shortcut_sequence("CONTROL+p") == "Ctrl+P"
    assert chrome.normalize_shortcut_sequence("Ctrl+z") == "Ctrl+Z"
    assert chrome.resolve_shortcut("ctrl+d") is not None
    assert chrome.resolve_shortcut("ctrl+d").action_id == "open_drill"

    for bad in ("", "   ", "Ctrl+", "+P", "Shift+Ctrl+P", "Alt+P", "Ctrl+Q", None, 123, True, b"Ctrl+P"):
        assert chrome.resolve_shortcut(bad) is None

    class _SpoofStr(str):
        def __str__(self) -> str:
            return "Ctrl+P"

    assert chrome.resolve_shortcut(_SpoofStr("Alt+X")) is None
    assert chrome.resolve_shortcut(_SpoofStr("Ctrl+1")).action_id == "layout_fourup"

    called: List[str] = []
    assert chrome.dispatch_shortcut({"open_drill": lambda: called.append("drill") or True}, "Ctrl+D") is True
    assert called == ["drill"]
    assert chrome.dispatch_shortcut({"open_drill": lambda: True}, "Ctrl+Q") is False


def test_all_eight_shortcuts_dispatch_and_qshortcut_binding(tmp_path: Path) -> None:
    session, _pose = _make_session(jaw="lower", data_kind=REAL_DATA_KIND, workflow_mode="demo")
    shell, buttons, _clinic_save = _make_shell(session, tmp_path)
    drill_calls: List[bool] = []
    shell.open_drill_protocol = lambda: drill_calls.append(True) or True  # type: ignore[method-assign]

    layouts: List[int] = []
    win = _FakeWidget()
    ctrl = chrome.StudioChrome(
        win,
        shell,
        NS(setLayout=layouts.append),
        _fake_slicer(),
        brand=DEFAULT_BRAND,
        qt_module=_fake_qt(with_shortcuts=True),
    )
    assert len(ctrl._shortcuts) == 8
    assert len(ctrl.active_shortcuts()) == 8
    assert all(sc.context == 1 for sc, _cb, _k in ctrl._shortcuts)

    before_graph = _graph_snapshot(session)

    # Ctrl+1 / Ctrl+2 / Ctrl+3 -> FourUp (3) / OneUp3D (4) / Conventional (2)
    assert ctrl.dispatch_shortcut("Ctrl+2") is True
    assert ctrl.active_layout_key == "OneUp3D"
    assert ctrl.dispatch_shortcut("Ctrl+3") is True
    assert ctrl.active_layout_key == "Conventional"
    assert ctrl.dispatch_shortcut("Ctrl+1") is True
    assert ctrl.active_layout_key == "FourUp"
    assert layouts == [4, 2, 3]
    assert _graph_snapshot(session) == before_graph

    # Ctrl+Z / Ctrl+Y / Ctrl+S route through guarded SessionPanel callbacks
    assert ctrl.dispatch_shortcut("Ctrl+Z") is True
    assert ctrl.dispatch_shortcut("Ctrl+Y") is True
    assert ctrl.dispatch_shortcut("Ctrl+S") is True
    buttons["undo"].click.assert_called_once_with()
    buttons["redo"].click.assert_called_once_with()
    buttons["save"].click.assert_called_once_with()

    # Ctrl+D routes through StudioChrome.open_drill_protocol()
    assert ctrl.dispatch_shortcut("Ctrl+D") is True
    assert drill_calls == [True]
    assert _graph_snapshot(session) == before_graph

    # Ctrl+P on anonymized real_lower in demo mode exports draft PDF via MainShell._on_export_pdf
    assert ctrl.dispatch_shortcut("Ctrl+P") is True
    pdfs = list(tmp_path.glob("*.pdf"))
    assert len(pdfs) == 1
    assert _graph_snapshot(session) == before_graph

    # Trigger via QShortcut.activated directly
    sc_by_key = {k: sc for sc, _cb, k in ctrl._shortcuts}
    sc_by_key["Ctrl+2"].trigger()
    assert ctrl.active_layout_key == "OneUp3D"
    assert layouts[-1] == 4

    # HUD label populated & PHI-free
    assert "HUD:" in ctrl.footer.hud_label.text
    assert "Ctrl+1/2/3" in ctrl.footer.hud_label._tooltip
    assert "Ctrl+1" in ctrl.topbar.layout_buttons["FourUp"]._tooltip
    assert "Ctrl+2" in ctrl.topbar.layout_buttons["OneUp3D"]._tooltip
    assert "Ctrl+3" in ctrl.topbar.layout_buttons["Conventional"]._tooltip


def test_ctrl_z_y_s_respect_readonly_qc_clinic_save_and_preview_undo(tmp_path: Path) -> None:
    session, _pose = _make_session(jaw="lower", data_kind=CLINIC_DATA_KIND, workflow_mode="demo")
    shell, buttons, clinic_save = _make_shell(session, tmp_path)
    ctrl = chrome.StudioChrome(
        _FakeWidget(), shell, NS(setLayout=lambda _i: None), _fake_slicer(), qt_module=_fake_qt()
    )

    # Clinic case: Ctrl+S MUST invoke _clinic_save, NEVER portable _buttons["save"]
    assert ctrl.dispatch_shortcut("Ctrl+S") is True
    clinic_save.click.assert_called_once_with()
    buttons["save"].click.assert_not_called()

    # Hidden _clinic_save -> blocked, still NEVER falls back to portable save
    clinic_save.isHidden.return_value = True
    assert ctrl.dispatch_shortcut("Ctrl+S") is False
    buttons["save"].click.assert_not_called()

    # Preview-only implant editor: Ctrl+Z routes to implant_edit_panel.undo_btn
    shell.implant_edit_panel.editor = NS(preview_only=True, pending=False)
    assert ctrl.dispatch_shortcut("Ctrl+Z") is True
    shell.implant_edit_panel.undo_btn.click.assert_called_once_with()
    buttons["undo"].click.assert_not_called()
    shell.implant_edit_panel.editor = None

    # Read-only patient consultation blocks Z/Y/S/D/P
    session.layers = NS(mode="patient_consultation")
    for k in ("Ctrl+Z", "Ctrl+Y", "Ctrl+S", "Ctrl+D", "Ctrl+P"):
        assert ctrl.dispatch_shortcut(k) is False
    buttons["undo"].click.assert_not_called()
    buttons["redo"].click.assert_not_called()

    # Intake QC block also blocks Z/Y/S/D/P
    session.layers = NS(mode="clinician")
    session.gate.set_intake_blocked(["QC_FAIL"])
    for k in ("Ctrl+Z", "Ctrl+Y", "Ctrl+S", "Ctrl+D", "Ctrl+P"):
        assert ctrl.dispatch_shortcut(k) is False
    assert list(tmp_path.glob("*.pdf")) == []


@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_ctrl_p_cs2_fail_closed_blocks_unapproved_ai_missing_kit_and_toctou(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    jaw: str,
) -> None:
    # 1) Clinic case in demo mode (Step 9 unapproved) -> 0 PDF
    s_demo, _ = _make_session(jaw=jaw, data_kind=CLINIC_DATA_KIND, workflow_mode="demo")
    shell_demo, _, _ = _make_shell(s_demo, tmp_path)
    ctrl_demo = chrome.StudioChrome(
        _FakeWidget(), shell_demo, NS(setLayout=lambda _i: None), _fake_slicer(), qt_module=_fake_qt()
    )
    snap_demo = _graph_snapshot(s_demo)
    assert ctrl_demo.dispatch_shortcut("Ctrl+P") is False
    assert list(tmp_path.glob("*.pdf")) == []
    assert "BLOCKED" in shell_demo._status_label.text
    assert _graph_snapshot(s_demo) == snap_demo

    # 2) Clinic audit with Steps 1..8 approved (Step 9 NOT approved) -> 0 PDF
    s_s8, pose_s8 = _make_session(
        jaw=jaw,
        data_kind=CLINIC_DATA_KIND,
        workflow_mode="audit",
        approve_steps=8,
        set_decision_pose=True,
        catalog_ref="V82-4010",
    )
    assert pose_s8 is not None
    _, seq_ok = _write_vendor_catalog_and_sequence(tmp_path, pose_s8, monkeypatch)
    shell_s8, _, _ = _make_shell(s_s8, tmp_path, drilling_sequence_provider=lambda: seq_ok)
    ctrl_s8 = chrome.StudioChrome(
        _FakeWidget(), shell_s8, NS(setLayout=lambda _i: None), _fake_slicer(), qt_module=_fake_qt()
    )
    snap_s8 = _graph_snapshot(s_s8)
    assert ctrl_s8.dispatch_shortcut("Ctrl+P") is False
    assert list(tmp_path.glob("*.pdf")) == []
    assert _graph_snapshot(s_s8) == snap_s8

    # 3) Steps 1..9 approved, missing kit -> 0 PDF
    s_ok, pose_ok = _make_session(
        jaw=jaw,
        data_kind=CLINIC_DATA_KIND,
        workflow_mode="audit",
        approve_steps=9,
        set_decision_pose=True,
        catalog_ref="V82-4010",
    )
    assert pose_ok is not None
    # Satisfy Step 9 price-list prerequisite so the missing-kit & TOCTOU gates are exercised directly
    s_ok.real_missing = lambda _step: []  # type: ignore[method-assign]
    shell_nokit, _, _ = _make_shell(s_ok, tmp_path, drilling_sequence_provider=lambda: None)
    ctrl_nokit = chrome.StudioChrome(
        _FakeWidget(), shell_nokit, NS(setLayout=lambda _i: None), _fake_slicer(), qt_module=_fake_qt()
    )
    assert ctrl_nokit.dispatch_shortcut("Ctrl+P") is False
    assert "MISSING_KIT" in shell_nokit._status_label.text
    assert list(tmp_path.glob("*.pdf")) == []

    # 4) Steps 1..9 approved + valid vendor kit, but AI actor -> 0 PDF
    shell_ai, _, _ = _make_shell(s_ok, tmp_path, actor="agent", drilling_sequence_provider=lambda: seq_ok)
    ctrl_ai = chrome.StudioChrome(
        _FakeWidget(), shell_ai, NS(setLayout=lambda _i: None), _fake_slicer(), qt_module=_fake_qt()
    )
    assert ctrl_ai.dispatch_shortcut("Ctrl+P") is False
    assert list(tmp_path.glob("*.pdf")) == []

    # 5) Steps 1..9 approved + valid vendor kit + real doctor, THEN TOCTOU pose drift -> 0 PDF
    drifted = EditPose(
        (pose_ok.platform_lps[0] + 2.5, pose_ok.platform_lps[1], pose_ok.platform_lps[2]),
        pose_ok.axis_lps,
        pose_ok.diameter_mm,
        pose_ok.length_mm,
        "V82-4010",
        "none",
    )
    s_ok.real_seed = drifted
    s_ok.draft_implant_pose = drifted
    shell_drift, _, _ = _make_shell(s_ok, tmp_path, actor=DOCTOR, drilling_sequence_provider=lambda: seq_ok)
    ctrl_drift = chrome.StudioChrome(
        _FakeWidget(), shell_drift, NS(setLayout=lambda _i: None), _fake_slicer(), qt_module=_fake_qt()
    )
    snap_drift = _graph_snapshot(s_ok)
    assert ctrl_drift.dispatch_shortcut("Ctrl+P") is False
    assert list(tmp_path.glob("*.pdf")) == []
    assert _graph_snapshot(s_ok) == snap_drift

    # 6) Restore exact approved pose -> Ctrl+P exports through CS-2 cleanly
    s_ok.real_seed = pose_ok
    s_ok.draft_implant_pose = pose_ok
    s_ok.real_decision_pose = pose_ok
    ctrl_drift.sync()
    assert ctrl_drift.dispatch_shortcut("Ctrl+P") is True
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_dispose_cleans_100pct_shortcuts_zero_callbacks_and_gc(tmp_path: Path) -> None:
    session, _pose = _make_session(jaw="lower", data_kind=REAL_DATA_KIND, workflow_mode="demo")
    shell, buttons, _ = _make_shell(session, tmp_path)
    advanced_btn = _FakeWidget("Nâng cao")
    advanced_btn.setCheckable(True)
    shell.chairside = NS(advanced=advanced_btn, _change_case=Mock())
    drill_mock = Mock(return_value=True)
    shell.open_drill_protocol = drill_mock  # type: ignore[method-assign]

    layouts: List[int] = []
    win = _FakeWidget()
    ctrl = chrome.StudioChrome(
        win,
        shell,
        NS(setLayout=layouts.append),
        _fake_slicer(),
        brand=DEFAULT_BRAND,
        qt_module=_fake_qt(with_shortcuts=True),
    )
    created_shortcuts = [sc for sc, _cb, _k in ctrl._shortcuts]
    assert len(created_shortcuts) == 8
    ref = weakref.ref(ctrl)

    before_graph = _graph_snapshot(session)
    ctrl.dispose()
    # Idempotent second dispose
    ctrl.dispose()

    assert ctrl._shortcuts == []
    assert ctrl.active_shortcuts() == ()
    assert shell._refresh_listeners == []
    assert len(advanced_btn.toggled._callbacks) == 0

    for sc in created_shortcuts:
        assert sc.enabled is False
        assert sc.deleted is True
        assert sc.parent is None
        assert len(sc.activated._callbacks) == 0
        # Even forcibly emitting activated after dispose fires 0 callbacks
        sc.activated.emit()

    for spec in chrome.STUDIO_SHORTCUTS:
        assert ctrl.dispatch_shortcut(spec.key_seq) is False
    assert ctrl.set_layout("OneUp3D") is False
    ctrl.open_case_picker()
    ctrl.set_advanced_mode(True)

    assert layouts == []
    buttons["undo"].click.assert_not_called()
    buttons["redo"].click.assert_not_called()
    buttons["save"].click.assert_not_called()
    drill_mock.assert_not_called()
    shell.chairside._change_case.assert_not_called()
    assert list(tmp_path.glob("*.pdf")) == []
    assert _graph_snapshot(session) == before_graph

    # GC must reclaim StudioChrome even while window and shell stay alive
    del ctrl
    gc.collect()
    assert ref() is None


def test_studio_chrome_minimal_qt_without_qshortcut_still_dispatches_and_blocks_sim_kit(
    tmp_path: Path,
) -> None:
    session, pose = _make_session(
        jaw="lower",
        data_kind=CLINIC_DATA_KIND,
        workflow_mode="audit",
        approve_steps=9,
        set_decision_pose=True,
        catalog_ref="V82-4010",
    )
    assert pose is not None
    session.real_missing = lambda _step: []  # type: ignore[method-assign]
    sim_seq = NS(kit=NS(source="SYNTHETIC_SIMULATED_KIT", kit_ref="SYNTH-KIT"))
    shell, _, _ = _make_shell(session, tmp_path, actor=DOCTOR, drilling_sequence_provider=lambda: sim_seq)
    layouts: List[int] = []
    ctrl = chrome.StudioChrome(
        _FakeWidget(),
        shell,
        NS(setLayout=layouts.append),
        _fake_slicer(),
        qt_module=_fake_qt(with_shortcuts=False),
    )
    assert ctrl._shortcuts == []
    assert ctrl.dispatch_shortcut("Ctrl+2") is True
    assert layouts == [4]
    assert ctrl.dispatch_shortcut("Ctrl+P") is False
    assert "SIMULATED_KIT_FORBIDDEN" in shell._status_label.text
    assert list(tmp_path.glob("*.pdf")) == []
    ctrl.dispose()
    assert ctrl.dispatch_shortcut("Ctrl+1") is False

    # Headless PythonSlicer stub qt (lacking QFrame/QWidget) fails cleanly with RuntimeError
    with pytest.raises(RuntimeError, match="Qt is required"):
        chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), _fake_slicer(), qt_module=NS())


# ---------------------------------------------------------------------------
# 2. CaseReadinessSummary (PHI-safe on real_lower & real_upper + adversarial PHI)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("jaw", ["lower", "upper"])
@pytest.mark.parametrize("data_kind,wf_mode,expected_mode", [
    (REAL_DATA_KIND, "demo", "demo"),
    (REAL_DATA_KIND, "audit", "audit"),
    (CLINIC_DATA_KIND, "demo", "clinic"),
    (CLINIC_DATA_KIND, "audit", "clinic"),
])
def test_case_readiness_summary_modes_and_phi_zero_leak_real_lower_and_upper(
    tmp_path: Path,
    jaw: str,
    data_kind: str,
    wf_mode: str,
    expected_mode: str,
) -> None:
    # Build adversarial PHI tokens without literal hardcoded OS paths
    phi_name = "NGUYEN_VAN_AN"
    phi_name_vi = "Trần Thị Bích"
    phi_phone = "0912345678"
    phi_cccd = "079123456789"
    fake_posix = "/".join(["", "clinic_srv", "Patients", f"{phi_name}_{phi_phone}", f"{phi_cccd}.dcm"])
    fake_win = "\\".join(["D:", "BenhNhan", f"{phi_name}_{phi_cccd}", "ios_scan.stl"])

    # Load valid bundle first (respecting validate_clinic_identity), then adversarially inject PHI tokens
    bundle = _synthetic_real_bundle(
        jaw,
        data_kind=data_kind,
        with_masks=True,
        with_meshes=True,
    )
    session, _ = _make_session(jaw=jaw, data_kind=data_kind, workflow_mode=wf_mode, bundle_override=bundle)
    bundle.case_id = f"{phi_name}-{phi_phone}-{phi_cccd}"
    bundle.out_dir = Path(fake_posix).parent
    old_mesh = bundle.meshes[0]
    bundle.meshes = [
        MeshData(
            name=f"{phi_name}_{phi_phone}_IOS.stl",
            vertices_lps=old_mesh.vertices_lps,
            faces=old_mesh.faces,
        )
    ]
    bundle.meta.update(
        {
            "patient_name": phi_name_vi,
            "phone": phi_phone,
            "cccd": phi_cccd,
            "source_path": fake_posix,
            "ios_path": fake_win,
        }
    )
    session.case_dir = Path(fake_posix).parent
    shell, _, _ = _make_shell(session, tmp_path)
    shell.reg_panel = NS(
        _model=NS(GetParentTransformNode=lambda: object()),
        _status=NS(text=f"Lỗi đọc {fake_win} {phi_name_vi} {phi_phone} {phi_cccd}"),
    )

    before_graph = _graph_snapshot(session)
    summary = shell.case_readiness_summary()
    card_text = shell.readiness_card_text()

    assert summary.case_loaded is True
    assert summary.mode == expected_mode
    assert summary.cbct_ready is True
    assert "DICOM/NRRD" in summary.cbct_status_vi
    assert "48×48×48" in summary.cbct_status_vi
    assert summary.ios_ready is True
    assert summary.ios_mesh_count == 1
    assert "STL/PLY" in summary.ios_status_vi
    assert summary.segmentation_state == "ready"
    assert summary.registration_state == "aligned_draft"
    assert summary.pathway_label_vi == ("Hàm dưới" if jaw == "lower" else "Hàm trên")

    # Verify ZERO PHI or path leaks across every field, card text, and StudioChrome HUD
    hud_text = chrome.format_hud_status(session)
    all_texts = [
        card_text,
        hud_text,
        *[str(v) for v in asdict(summary).values()],
    ]
    joined = "\n".join(all_texts)
    for forbidden in (phi_name, phi_name_vi, phi_phone, phi_cccd, "clinic_srv", "BenhNhan", "Patients", "ios_scan"):
        assert forbidden not in joined

    # ReviewGraph strictly unchanged
    assert _graph_snapshot(session) == before_graph


def test_case_readiness_states_empty_missing_seg_running_readonly_and_intake_block() -> None:
    empty_session = ShellSession(pathway="mandible", workflow_mode="demo")
    s_empty = chairside_panel.build_case_readiness_summary(empty_session)
    assert s_empty.case_loaded is False
    assert s_empty.mode == "empty"
    assert s_empty.cbct_ready is False and s_empty.ios_ready is False
    assert s_empty.suggested_action_id == "open_case"

    # Unsegmented real_lower without IOS alignment
    s_noseg, _ = _make_session(jaw="lower", data_kind=REAL_DATA_KIND, workflow_mode="demo", with_masks=False)
    before = _graph_snapshot(s_noseg)
    r_miss = chairside_panel.build_case_readiness_summary(s_noseg)
    assert r_miss.segmentation_state == "missing"
    assert r_miss.registration_state == "pending"
    assert r_miss.suggested_action_id == "run_segmentation"

    r_run = chairside_panel.build_case_readiness_summary(s_noseg, seg_running=True)
    assert r_run.segmentation_state == "running"
    assert r_run.suggested_action_id == "wait_segmentation"

    # Intake blocked (with PHI injected into reason string -> 0 echo)
    s_noseg.gate.set_intake_blocked(["LEAK_NGUYEN_VAN_A_0912345678"])
    r_blk = chairside_panel.build_case_readiness_summary(s_noseg)
    assert r_blk.intake_blocked is True
    assert r_blk.suggested_action_id == "check_intake"
    assert "NGUYEN" not in r_blk.format_card_text()
    assert "0912345678" not in r_blk.format_card_text()

    # Patient consultation read-only
    s_noseg.gate.clear_intake_blocked()
    s_noseg.layers = NS(mode="patient_consultation")
    r_ro = chairside_panel.build_case_readiness_summary(s_noseg)
    assert r_ro.readonly is True
    assert r_ro.suggested_action_id == "readonly"
    assert _graph_snapshot(s_noseg) == before


def test_chairside_trigger_readiness_action_never_approves_or_mutates_graph() -> None:
    s_audit, _ = _make_session(jaw="upper", data_kind=REAL_DATA_KIND, workflow_mode="audit")
    ui = object.__new__(chairside_panel.ChairsidePanel)
    ui.session = s_audit
    ui.page = 1
    ui._seg_job = None
    ui.shell = NS(_loading=False, _closing=False, reg_panel=None)
    opened_tools: List[int] = []
    ui.open_tool = lambda step: opened_tools.append(step)  # type: ignore[method-assign]

    before = _graph_snapshot(s_audit)
    assert ui.trigger_readiness_action() is True
    assert opened_tools == [1]
    assert _graph_snapshot(s_audit) == before


# ---------------------------------------------------------------------------
# 3. summarize_catalog_specs & RealSetupDialog
# ---------------------------------------------------------------------------
def _valid_multi_kind_catalog() -> dict[str, Any]:
    return {
        "manufacturer": "ClinicVendor",
        "system": "SystemPro",
        "source_note": "Vendor IFU Rev 2026 (surgical template guide)",
        "units": "mm",
        "catalog_version": "2026.1",
        "items": [
            {
                "manufacturer": "ClinicVendor",
                "model": "Pro-T",
                "ref": "CV-3508",
                "diameter_mm": 3.5,
                "length_mm": 8.0,
                "apex_diameter_mm": 2.6,
                "kind": "tapered",
                "platform": "NP",
            },
            {
                "manufacturer": "ClinicVendor",
                "model": "Pro-T",
                "ref": "CV-4010",
                "diameter_mm": 4.0,
                "length_mm": 10.0,
                "apex_diameter_mm": 3.1,
                "kind": "tapered",
                "platform": "RP",
            },
            {
                "manufacturer": "ClinicVendor",
                "model": "Pro-C",
                "ref": "CV-4512",
                "diameter_mm": 4.5,
                "length_mm": 12.0,
                "apex_diameter_mm": 4.5,
                "kind": "cylindrical",
                "platform": "WP",
            },
            {
                "manufacturer": "ClinicVendor",
                "model": "Pro-X",
                "ref": "CV-5011",
                "diameter_mm": 5.0,
                "length_mm": 11.5,
                "implant_kind": "custom",
                "platform": "WP",
            },
        ],
        "components": [
            {
                "component": "drill_sleeve",
                "ref": "SLV-A",
                "inner_diameter_mm": 4.0,
                "outer_diameter_mm": 5.0,
                "height_mm": 4.0,
                "offset_mm": 2.0,
                "seat_diameter_mm": 5.2,
                "seat_shoulder_mm": 1.5,
                "lip": {"diameter_mm": 5.8, "height_mm": 0.6},
            },
            {
                "component": "sleeve",
                "ref": "SLV-B",
                "inner_diameter_mm": 4.5,
                "outer_diameter_mm": 6.5,
                "height_mm": 5.0,
                "offset_mm": 3.0,
                "wall_mm": 1.2,
            },
        ],
        "drill_kit": {
            "kit_ref": "KIT-PRO",
            "compatible_implant_refs": ["CV-3508", "CV-4010", "CV-4512", "CV-5011"],
            "drill_tip_length_mm": 0.7,
            "available_drill_lengths_mm": [18.0, 22.0, 26.0],
            "handpiece": {
                "kit_ref": "KIT-PRO",
                "ref": "HP-PRO",
                "short_mm": 20.0,
                "long_mm": 28.0,
                "source": "Vendor IFU Rev 2026",
            },
        },
    }


def test_summarize_catalog_specs_valid_readonly_and_clinic_gate() -> None:
    cat = _valid_multi_kind_catalog()
    snapshot = deepcopy(cat)

    # Default (clinic_unlocked not confirmed) -> warning badge shown, never self-unlocks
    s_locked = real_setup_dialog.summarize_catalog_specs(cat)
    assert cat == snapshot  # strictly read-only
    assert s_locked.total_implants == 4
    assert s_locked.counts_by_kind_dict == {"custom": 1, "cylindrical": 1, "tapered": 2}
    assert s_locked.diameter_range_mm == (3.5, 5.0)
    assert s_locked.length_range_mm == (8.0, 12.0)
    assert s_locked.apex_diameter_range_mm == (2.6, 4.5)
    assert s_locked.sleeve_count == 2
    assert s_locked.sleeve_inner_diameter_range_mm == (4.0, 4.5)
    assert s_locked.sleeve_outer_diameter_range_mm == (5.0, 6.5)
    assert s_locked.sleeve_height_range_mm == (4.0, 5.0)
    assert s_locked.sleeve_offset_range_mm == (2.0, 3.0)
    assert s_locked.sleeve_wall_range_mm == (0.5, 1.2)
    assert s_locked.sleeve_seat_diameter_range_mm == (5.2, 5.2)
    assert s_locked.sleeve_seat_shoulder_range_mm == (1.5, 1.5)
    assert s_locked.sleeve_lip_count == 1
    assert s_locked.sleeve_lip_height_range_mm == (0.6, 0.6)
    assert s_locked.kit_count == 1
    assert s_locked.drill_tip_length_range_mm == (0.7, 0.7)
    assert s_locked.drill_lengths_mm == (18.0, 22.0, 26.0)
    assert s_locked.handpiece_range_mm == (20.0, 28.0)
    assert s_locked.is_demo_or_placeholder is False
    assert s_locked.clinic_unlocked is False
    assert "CHƯA MỞ KHÓA PHÒNG KHÁM" in s_locked.warning_badge_vi

    text = s_locked.format_summary_vi()
    assert "tapered: 2" in text and "cylindrical: 1" in text and "custom: 1" in text
    assert "3.5–5 mm" in text and "8–12 mm" in text
    assert "Wall 0.5–1.2 mm" in text and "Offset/Seat 2–3 mm" in text
    assert "ClinicVendor" not in text  # pure technical metrics, no vendor name echo

    # Explicitly verified clinic_unlocked=True clears warning ONLY for complete non-demo catalog
    s_unlocked = real_setup_dialog.summarize_catalog_specs(cat, clinic_unlocked=True)
    assert s_unlocked.clinic_unlocked is True
    assert s_unlocked.warning_badge_vi == ""


def test_summarize_catalog_specs_empty_demo_template_and_adversarial_inputs(tmp_path: Path) -> None:
    # 1) Empty / None / non-dict
    for empty_in in (None, {}, [], "not-a-catalog", 42):
        s_emp = real_setup_dialog.summarize_catalog_specs(empty_in, clinic_unlocked=True)
        assert s_emp.total_implants == 0
        assert s_emp.sleeve_count == 0
        assert s_emp.kit_count == 0
        assert s_emp.diameter_range_mm is None
        assert s_emp.sleeve_wall_range_mm is None
        assert s_emp.is_demo_or_placeholder is True
        assert s_emp.clinic_unlocked is False
        assert "CẢNH BÁO" in s_emp.warning_badge_vi

    # 2) Repo SYNTHETIC.json -> cannot be unlocked even if clinic_unlocked=True is passed
    synth_raw = json.loads((_REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json").read_text(encoding="utf-8"))
    s_syn = real_setup_dialog.summarize_catalog_specs(synth_raw, clinic_unlocked=True)
    assert s_syn.total_implants == 8
    assert s_syn.counts_by_kind_dict == {"narrow": 2, "short": 1, "standard": 4, "wide": 1}
    assert s_syn.diameter_range_mm == (3.0, 5.0)
    assert s_syn.length_range_mm == (6.0, 11.5)
    assert s_syn.sleeve_count == 0
    assert s_syn.kit_count == 0
    assert s_syn.is_demo_or_placeholder is True
    assert s_syn.clinic_unlocked is False
    assert "DEMO / PLACEHOLDER" in s_syn.warning_badge_vi

    # 3) Sequence[CatalogItem] loaded via ivn.catalog.load_catalog
    items = load_catalog(_REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json")
    s_seq = real_setup_dialog.summarize_catalog_specs(items, clinic_unlocked=True)
    assert s_seq.total_implants == 8
    assert s_seq.is_demo_or_placeholder is True
    assert s_seq.clinic_unlocked is False

    # 4) Blank template generated by ivn.real_setup.write_templates
    cat_tpl_path, _ = setup.write_templates(tmp_path)
    tpl_raw = json.loads(cat_tpl_path.read_text(encoding="utf-8"))
    s_tpl = real_setup_dialog.summarize_catalog_specs(tpl_raw, clinic_unlocked=True)
    assert s_tpl.total_implants == 0
    assert s_tpl.invalid_item_count >= 1
    assert s_tpl.is_demo_or_placeholder is True
    assert s_tpl.clinic_unlocked is False

    # 5) Adversarial numeric / geometry / PHI kind inputs
    bad_cat = {
        "manufacturer": "VendorB",
        "system": "SysB",
        "source_note": "IFU B",
        "units": "mm",
        "catalog_version": "1.0",
        "items": [
            {"diameter_mm": float("nan"), "length_mm": 10.0, "kind": "tapered"},
            {"diameter_mm": True, "length_mm": 10.0, "kind": "tapered"},
            {"diameter_mm": 10**400, "length_mm": 10.0, "kind": "tapered"},
            {"diameter_mm": -4.0, "length_mm": 10.0, "kind": "tapered"},
            {"diameter_mm": 4.0, "length_mm": 10.0, "kind": "NGUYEN_VAN_A/0912345678"},
        ],
        "components": [
            {"component": "sleeve", "inner_diameter_mm": 5.0, "outer_diameter_mm": 4.0, "height_mm": 4.0},
        ],
        "drill_kit": {
            "drill_tip_length_mm": float("inf"),
            "handpiece": {"short_mm": 28.0, "long_mm": 20.0},
        },
    }
    s_bad = real_setup_dialog.summarize_catalog_specs(bad_cat, clinic_unlocked=True)
    assert s_bad.total_implants == 1
    assert s_bad.counts_by_kind_dict == {"custom": 1}  # PHI kind scrubbed to custom
    assert s_bad.sleeve_count == 0
    assert s_bad.kit_count == 0
    assert s_bad.invalid_item_count == 5
    assert s_bad.clinic_unlocked is False
    assert "NGUYEN" not in s_bad.format_summary_vi()
    assert "0912345678" not in s_bad.format_summary_vi()


def test_real_setup_dialog_renders_catalog_summary_and_keeps_unlock_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IVN_REAL_CATALOG_FILE", str(tmp_path / "missing_catalog.local.json"))
    monkeypatch.setenv("IVN_REAL_UNLOCK_FILE", str(tmp_path / "missing_unlock.local.json"))
    monkeypatch.setitem(sys.modules, "qt", _fake_qt())

    dlg = real_setup_dialog.RealSetupDialog()
    assert dlg.last_catalog_summary is not None
    assert dlg.last_catalog_summary.is_demo_or_placeholder is True
    assert dlg.last_catalog_summary.clinic_unlocked is False
    assert dlg.catalog_warning_badge.visible is True
    assert "CẢNH BÁO" in dlg.catalog_warning_badge.text
    assert dlg.save_button.enabled is False

    # Loading SYNTHETIC.json MUST NOT enable save or clear warning
    dlg.editor.load("catalog", _REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json")
    dlg.refresh()
    assert dlg.save_button.enabled is False
    assert dlg.catalog_warning_badge.visible is True


# ---------------------------------------------------------------------------
# 4. Zero legacy ortho-brand strings across entire slicer/ directory
# ---------------------------------------------------------------------------
def test_zero_legacy_ortho_brand_strings_across_entire_slicer_tree() -> None:
    forbidden = "ceph" + "vn"
    slicer_root = _REPO_ROOT / "slicer"
    hits: List[str] = []
    for path in sorted(slicer_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if forbidden in text.lower():
            hits.append(path.relative_to(_REPO_ROOT).as_posix())
    assert hits == [], f"Unexpected legacy brand references found in slicer/: {hits}"
