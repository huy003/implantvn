"""V2-65 tests: StudioTopBar 1-click Bảng khoan + Xuất PDF (CS-2), DIBIX Ortho (DIBIXOrtho) hook,
and GuideWindowPanel.dispose() / MainShell._refresh_impl lifecycle synchronization.

100% synthetic fixtures (no PHI, no hardcoded machine paths, no Slicer GUI required).
"""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import FrozenInstanceError, asdict
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from typing import Any, List, Optional
from unittest.mock import Mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.branding import (  # noqa: E402
    BrandConfig,
    DEFAULT_BRAND,
    IMPLANT_MODULE_DESCRIPTOR,
    ORTHO_MODULE_DESCRIPTOR,
    STUDIO_APP_DESCRIPTORS,
    StudioAppDescriptor,
    get_brand,
)
from ImplantVNLib.logic import real_unlock  # noqa: E402
from ImplantVNLib.logic.canal_step import build_canal_draft  # noqa: E402
from ImplantVNLib.logic.implant_edit import CLINICIAN_CANAL_INPUT, EditPose  # noqa: E402
from ImplantVNLib.logic.real_sample import CLINIC_DATA_KIND, REAL_DATA_KIND, MeshData, RealSampleBundle, real_bundle_dir  # noqa: E402
from ImplantVNLib.logic.real_unlock import ApprovedValues  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import chairside_panel, main_shell, studio_chrome as chrome  # noqa: E402
from ImplantVNLib.ui.guide_window_panel import GuideWindowPanel  # noqa: E402
from ivn.catalog import HandpiecePreset, review_catalog  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.drill_protocol import DrillSpec, DrillStopSpec, ProtocolKitSpec, build_drilling_sequence  # noqa: E402
from ivn.guide import SleeveSpec  # noqa: E402
from ivn.report_pdf import extract_pdf_text_lines  # noqa: E402

DOCTOR = "BAC-SI-TAI-MAY"


# ---------------------------------------------------------------------------
# Lightweight fake Qt runtime matching both real Qt5/Qt6 & V2-55 conventions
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


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self._text = text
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

    def click(self) -> None:
        if self._checkable:
            self.setChecked(not self._checked)
        self.clicked.emit(self._checked)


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


def _fake_qt() -> Any:
    return NS(
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
        QTimer=NS(singleShot=lambda _ms, fn: fn()),
    )


def _fake_slicer(*, has_dibix_ortho: bool = False, select_raises: bool = False) -> tuple[Any, List[str]]:
    selected: List[str] = []

    def select_module(name: str) -> None:
        if select_raises:
            raise RuntimeError("Module unavailable in standalone mode")
        selected.append(name)

    modules = NS(implantvn=object(), dibixortho=object()) if has_dibix_ortho else NS(implantvn=object())
    slicer_mod = NS(
        vtkMRMLLayoutNode=NS(
            SlicerLayoutFourUpView=3,
            SlicerLayoutOneUp3DView=4,
            SlicerLayoutConventionalView=2,
        ),
        modules=modules,
        util=NS(selectModule=select_module),
    )
    return slicer_mod, selected


# ---------------------------------------------------------------------------
# Synthetic real / clinic session helpers (no PHI)
# ---------------------------------------------------------------------------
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


def _synthetic_real_bundle(jaw: str = "lower", *, data_kind: str = CLINIC_DATA_KIND) -> RealSampleBundle:
    shape = (48, 48, 48)
    lower = jaw == "lower"
    bone = np.ones(shape, dtype=bool)
    teeth = np.zeros(shape, dtype=bool)
    teeth[28:36, 18:30, 18:30] = True
    structure = np.zeros(shape, dtype=bool)
    structure[12:36, 12:36, 22:26] = True
    is_clinic = data_kind == CLINIC_DATA_KIND
    case_key = f"clinic_{jaw}_{'c' * 32}" if is_clinic else f"real_{jaw}"
    case_id = f"IVN-{'C' * 32}" if is_clinic else f"SYNTH-{jaw}-{data_kind}"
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
    meta = {
        "jaw": jaw,
        "requested_fdi": 46 if lower else 16,
        "dims_kji": list(shape),
        "spacing_mm": [1.0, 1.0, 1.0],
        "source_kind": "synthetic",
        "gray_min": 0,
        "gray_max": 0,
        "intensity_unit": "gray",
        "meshes": [f"IOS_{jaw}"],
    }
    if is_clinic:
        meta["clinic_identity"] = {"jaw": jaw, "site_fdi": 46 if lower else 16}
    return RealSampleBundle(
        case_key=case_key,
        case_id=case_id,
        pathway="mandible" if lower else "maxilla",
        data_kind=data_kind,
        disclaimer_vi="PHANTOM TỔNG HỢP — CHỈ DÙNG KIỂM THỬ",
        volume_data=np.zeros(shape, dtype=np.int16),
        volume_affine_lps=np.eye(4),
        meshes=[MeshData(name=f"IOS_{jaw}", vertices_lps=verts, faces=faces)],
        locks={},
        out_dir=real_bundle_dir(case_key) if is_clinic else Path("."),
        seg_meta=seg_meta,
        source_hashes=source_hashes,
        meta=meta,
        masks={
            "mandible" if lower else "maxilla_skull": bone,
            f"{jaw}_teeth": teeth,
            "mandibular_canal" if lower else "maxillary_sinus": structure,
        },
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
) -> tuple[ShellSession, Optional[EditPose]]:
    pathway = "mandible" if jaw == "lower" else "maxilla"
    s = ShellSession(pathway=pathway, workflow_mode=workflow_mode)
    s.load_real_bundle(_synthetic_real_bundle(jaw, data_kind=data_kind))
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
    cat = json.loads((_REPO_ROOT / "config" / "catalogs" / "SYNTHETIC.json").read_text(encoding="utf-8"))
    cat["catalog_kind"] = "VENDOR_FIXTURE_TEST_ONLY"
    cat.pop("not_real_clinical_products", None)
    cat["note"] = "Vendor test fixture rev 1"
    cat["catalog_version"] = "vendor-v265-2026"
    cat["items"] = [
        {
            "manufacturer": "VendorCo",
            "model": "VEND-LINE",
            "ref": "VEND-4010",
            "diameter_mm": 4.0,
            "length_mm": 10.0,
            "kind": "standard",
            "platform": "internal_hex",
        }
    ]
    sleeve = SleeveSpec(4.95, 6.95, 4.0, 3.0)
    hp = HandpiecePreset("VEND-HP-1", "VEND-KIT-1", 19.0, 31.0, "Vendor IFU 2026")
    kit = ProtocolKitSpec(
        0.5,
        (18.0, 26.0),
        "VEND-KIT-1",
        ("VEND-4010",),
        hp,
        implant_ref="VEND-4010",
        sleeve_ref="VEND-SLV-1",
        source="Vendor IFU 2026 (verified)",
        catalog_version="vendor-v265-2026",
        drills=(
            DrillSpec("VEND-P20", "pilot", 2.0, 18.0),
            DrillSpec("VEND-T25", "twist", 2.5, 26.0),
            DrillSpec("VEND-F30", "final", 3.0, 26.0),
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
    cat_path = tmp_path / "vendor_catalog_v265.json"
    cat_path.write_text(json.dumps(cat, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(cat_path))
    monkeypatch.setenv(real_unlock.ENV_UNLOCK_FILE, str(tmp_path / "missing_unlock.json"))
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "missing_price.json"))

    plan = ImplantPlan("standard", 4.0, 10.0, pose.platform_lps, pose.axis_lps, "none", catalog_ref="VEND-4010")
    saved = {
        "schema_version": 11,
        "units": "mm",
        "catalog_version": kit.catalog_version,
        "kit_ref": kit.kit_ref,
        "handpiece": asdict(kit.handpiece),
        "components": [
            {
                "catalog_ref": "VEND-4010",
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
        "items": [dict(saved["components"][0], ref="VEND-4010")],
        "components": [dict(saved["components"][1], ref=kit.sleeve_ref)],
    }
    seq = build_drilling_sequence(plan, sleeve, kit, review_catalog(saved, current))
    return cat_path, seq


def _make_shell_for_chrome(
    session: ShellSession,
    tmp_path: Path,
    *,
    actor: str = DOCTOR,
    drilling_sequence_provider: Any = None,
) -> main_shell.ImplantVNShellView:
    shell = main_shell.ImplantVNShellView(session)
    shell.pdf_output_dir = tmp_path
    shell._status_label = _FakeWidget("")
    shell._clinician_input = NS(text=actor)
    shell.drilling_sequence_provider = drilling_sequence_provider
    shell._demo_case_combo = NS(findData=lambda k: 0 if k in ("real_lower", "real_upper") else -1)
    return shell


# ---------------------------------------------------------------------------
# 1. Branding descriptors (DIBIX Implant | DIBIX Ortho / DIBIXOrtho)
# ---------------------------------------------------------------------------
def test_branding_ortho_descriptor_preserves_v255_defaults_and_is_phi_free() -> None:
    brand = get_brand()
    assert brand is DEFAULT_BRAND
    assert isinstance(IMPLANT_MODULE_DESCRIPTOR, StudioAppDescriptor)
    assert isinstance(ORTHO_MODULE_DESCRIPTOR, StudioAppDescriptor)
    assert STUDIO_APP_DESCRIPTORS == (IMPLANT_MODULE_DESCRIPTOR, ORTHO_MODULE_DESCRIPTOR)
    assert IMPLANT_MODULE_DESCRIPTOR.app_id == "implant"
    assert IMPLANT_MODULE_DESCRIPTOR.display_name == "DIBIX Implant"
    assert IMPLANT_MODULE_DESCRIPTOR.module_key == "ImplantVN"
    assert ORTHO_MODULE_DESCRIPTOR.app_id == "ortho"
    assert ORTHO_MODULE_DESCRIPTOR.display_name == "DIBIX Ortho"
    assert ORTHO_MODULE_DESCRIPTOR.module_key == "DIBIXOrtho"
    assert ORTHO_MODULE_DESCRIPTOR.available_by_default is False
    assert "DIBIX Studio" in ORTHO_MODULE_DESCRIPTOR.description_vi
    assert "chưa kích hoạt" in ORTHO_MODULE_DESCRIPTOR.status_vi
    assert len(brand.app_descriptors) == 2

    # Zero legacy CephVN strings anywhere in branding.py or studio_chrome.py
    branding_src = (_EXT_DIR / "ImplantVNLib" / "branding.py").read_text(encoding="utf-8")
    chrome_src = (_EXT_DIR / "ImplantVNLib" / "ui" / "studio_chrome.py").read_text(encoding="utf-8")
    assert "cephvn" not in branding_src.lower()
    assert "cephvn" not in chrome_src.lower()
    assert "cephvn" not in ORTHO_MODULE_DESCRIPTOR.description_vi.lower()
    assert "cephvn" not in ORTHO_MODULE_DESCRIPTOR.status_vi.lower()

    with pytest.raises(FrozenInstanceError):
        ORTHO_MODULE_DESCRIPTOR.module_key = "Other"  # type: ignore[misc]

    custom = BrandConfig(publisher="ACME", studio_name="ACME Dental", ortho_module="ACME Ortho")
    assert custom.app_descriptors[1].display_name == "ACME Ortho"
    assert custom.app_descriptors[1].module_key == "DIBIXOrtho"


# ---------------------------------------------------------------------------
# 2. DIBIX Implant <-> DIBIX Ortho (DIBIXOrtho) switcher: both installed & missing
# ---------------------------------------------------------------------------
def test_topbar_ortho_switch_installed_dibix_ortho_preserves_session_and_review_graph(tmp_path: Path) -> None:
    fake_qt = _fake_qt()
    fake_slicer, selected_modules = _fake_slicer(has_dibix_ortho=True)
    session, _pose = _make_session(jaw="lower", data_kind=REAL_DATA_KIND, workflow_mode="demo")
    shell = _make_shell_for_chrome(session, tmp_path)
    win = _FakeWidget()
    ctrl = chrome.StudioChrome(win, shell, NS(setLayout=lambda _i: None), fake_slicer, qt_module=fake_qt)
    ctrl.sync()

    snap_before = _graph_snapshot(session)
    assert ctrl.topbar.implant_app_btn.checked is True
    assert ctrl.topbar.ortho_app_btn.checked is False
    assert ctrl.ortho_card.widget.visible is False

    # Switch to DIBIX Ortho when DIBIXOrtho is installed
    ctrl.topbar.ortho_app_btn.click()
    assert selected_modules == ["DIBIXOrtho"]
    assert ctrl.active_app_id == "ortho"
    assert ctrl.topbar.ortho_app_btn.checked is True
    assert ctrl.topbar.implant_app_btn.checked is False
    assert ctrl.ortho_card.widget.visible is False
    assert _graph_snapshot(session) == snap_before

    # Switch back to DIBIX Implant
    ctrl.topbar.implant_app_btn.click()
    assert selected_modules == ["DIBIXOrtho", "ImplantVN"]
    assert ctrl.active_app_id == "implant"
    assert ctrl.topbar.implant_app_btn.checked is True
    assert ctrl.topbar.ortho_app_btn.checked is False
    assert ctrl.ortho_card.widget.visible is False
    assert _graph_snapshot(session) == snap_before


@pytest.mark.parametrize("mode", ["missing_module", "select_raises", "no_slicer"])
def test_topbar_ortho_switch_uninstalled_shows_phi_safe_card_and_preserves_state(
    tmp_path: Path, mode: str
) -> None:
    fake_qt = _fake_qt()
    if mode == "missing_module":
        slicer_mod, selected = _fake_slicer(has_dibix_ortho=False)
    elif mode == "select_raises":
        slicer_mod, selected = _fake_slicer(has_dibix_ortho=True, select_raises=True)
    else:
        slicer_mod, selected = None, []

    session, _pose = _make_session(jaw="upper", data_kind=CLINIC_DATA_KIND, workflow_mode="audit")
    # Inject synthetic PHI-like identifiers into bundle to verify zero leak into Ortho card / TopBar
    session.demo_bundle.case_id = "PATIENT_SECRET_NGUYEN_VAN_A"
    shell = _make_shell_for_chrome(session, tmp_path)
    win = _FakeWidget()
    ctrl = chrome.StudioChrome(win, shell, NS(setLayout=lambda _i: None), slicer_mod, qt_module=fake_qt)
    ctrl.sync()

    snap_before = _graph_snapshot(session)
    ctrl.topbar.ortho_app_btn.click()

    if mode == "missing_module":
        assert selected == []
    assert ctrl.active_app_id == "ortho"
    assert ctrl.ortho_card.widget.visible is True
    assert "DIBIXOrtho" in ctrl.ortho_card.title_label.text
    assert "DIBIX Ortho" in ctrl.ortho_card.title_label.text
    assert "Quay lại DIBIX Implant" == ctrl.ortho_card.return_implant_btn.text
    card_blob = " ".join(
        [
            ctrl.ortho_card.title_label.text,
            ctrl.ortho_card.description_label.text,
            ctrl.ortho_card.status_label.text,
            ctrl.topbar.case_status_label.text,
            win._window_title,
        ]
    )
    assert "cephvn" not in card_blob.lower()
    assert "PATIENT_SECRET" not in card_blob and "NGUYEN" not in card_blob
    assert _graph_snapshot(session) == snap_before

    # Return button restores DIBIX Implant cleanly without losing case or ReviewGraph
    ctrl.ortho_card.return_implant_btn.click()
    assert ctrl.active_app_id == "implant"
    assert ctrl.ortho_card.widget.visible is False
    assert ctrl.topbar.implant_app_btn.checked is True
    assert _graph_snapshot(session) == snap_before

    # QSS keeps zero !important and includes new selectors
    qss = chrome.build_studio_qss(DEFAULT_BRAND)
    assert "!important" not in qss
    for sel in ("QPushButton#dibixAppBtn", "QPushButton#dibixPdfBtn", "QFrame#DibixOrthoCard"):
        assert sel in qss
    with pytest.raises(ValueError, match="Unknown studio app_id"):
        ctrl.select_app("unknown_app")


# ---------------------------------------------------------------------------
# 3. 1-Click Bảng khoan across no-case, demo, unapproved clinic/audit, approved
# ---------------------------------------------------------------------------
def test_topbar_drill_button_handles_no_case_safely_without_exception(tmp_path: Path) -> None:
    fake_qt = _fake_qt()
    session = ShellSession(workflow_mode="demo")
    shell = _make_shell_for_chrome(session, tmp_path)
    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    ctrl.sync()

    assert ctrl.topbar.drill_btn.enabled is True
    ctrl.topbar.drill_btn.click()
    assert "Chưa mở ca" in shell._status_label.text
    assert session.demo_bundle is None


@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_topbar_drill_button_opens_and_focuses_drill_panel_on_demo_sample(
    jaw: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    session, _pose = _make_session(jaw=jaw, data_kind=REAL_DATA_KIND, workflow_mode="demo")
    shell = _make_shell_for_chrome(session, tmp_path)

    # Wire lightweight ChairsidePanel + GuideExportPanel stub
    drill_box = NS(collapsed=True)
    drill_kit = _FakeWidget("kit")
    refresh_drill = Mock()
    guide = NS(
        drill_box=drill_box,
        drill_kit=drill_kit,
        drill_panel=None,
        _drill_available=lambda: True,
        _refresh_drill=refresh_drill,
    )
    shell.guide_export_panel = guide

    chair = object.__new__(chairside_panel.ChairsidePanel)
    chair.shell = shell
    chair.session = session
    chair.page = 1
    chair.tool = None
    chair.advanced = _FakeWidget("Nâng cao")
    chair.advanced.setCheckable(True)
    chair.quick_toggle = _FakeWidget("Quick")
    chair.quick_toggle.setCheckable(True)
    chair._quick_box = None
    chair.scroll = NS(
        verticalScrollBar=lambda: NS(setValue=lambda _v: None),
        ensureWidgetVisible=Mock(),
    )
    chair.refresh = Mock()
    chair.show_message = Mock()
    chair._block = Mock()
    shell.implant_edit_panel = NS(editor=None)
    shell.chairside = chair

    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    ctrl.sync()
    snap_before = (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
    )

    ctrl.topbar.drill_btn.click()
    assert session.current_step == 7
    assert chair.tool == 7
    assert chair.page == 1  # origin preserved for "Trở về"
    assert drill_box.collapsed is False
    refresh_drill.assert_called_once_with()
    assert drill_kit.focused is True
    chair.scroll.ensureWidgetVisible.assert_called_once_with(drill_kit)
    assert (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
    ) == snap_before

    # Returning collapses drill_box cleanly
    chair._back()
    assert chair.tool is None
    assert drill_box.collapsed is True


def test_topbar_drill_button_respects_audit_gate_and_refuses_simulated_kit_on_clinic(tmp_path: Path) -> None:
    fake_qt = _fake_qt()
    # Unapproved audit clinic case -> Step 7 locked; clicking Bảng khoan must NOT bypass workflow gate
    session_audit, _pose = _make_session(jaw="lower", data_kind=CLINIC_DATA_KIND, workflow_mode="audit")
    shell_audit = _make_shell_for_chrome(session_audit, tmp_path)
    drill_box_audit = NS(collapsed=True)
    shell_audit.guide_export_panel = NS(
        drill_box=drill_box_audit,
        drill_kit=_FakeWidget(),
        drill_panel=None,
        _drill_available=lambda: False,
        _refresh_drill=Mock(),
    )
    ctrl_audit = chrome.StudioChrome(_FakeWidget(), shell_audit, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    ctrl_audit.sync()
    assert ctrl_audit.open_drill_protocol() is False
    assert session_audit.current_step == 1
    assert drill_box_audit.collapsed is True

    # Demo mode on LOCAL_CLINIC_CBCT -> Step 7 opens read/view, but simulated V2-03 kit stays disabled/collapsed
    session_clinic_demo, _pose2 = _make_session(jaw="lower", data_kind=CLINIC_DATA_KIND, workflow_mode="demo")
    shell_clinic = _make_shell_for_chrome(session_clinic_demo, tmp_path)
    drill_box_clinic = NS(collapsed=True)
    refresh_mock = Mock()
    shell_clinic.guide_export_panel = NS(
        drill_box=drill_box_clinic,
        drill_kit=_FakeWidget(),
        drill_panel=None,
        _drill_available=lambda: False,
        _refresh_drill=refresh_mock,
    )
    ctrl_clinic = chrome.StudioChrome(_FakeWidget(), shell_clinic, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    ctrl_clinic.sync()
    assert ctrl_clinic.open_drill_protocol() is True
    assert session_clinic_demo.current_step == 7
    assert drill_box_clinic.collapsed is True
    refresh_mock.assert_not_called()
    assert "kit hãng" in shell_clinic._status_label.text


# ---------------------------------------------------------------------------
# 4. 1-Click Xuất PDF & CS-2 Fail-Closed Invariant across all modes
# ---------------------------------------------------------------------------
def test_topbar_pdf_no_case_is_locked_and_writes_zero_files(tmp_path: Path) -> None:
    fake_qt = _fake_qt()
    session = ShellSession(workflow_mode="demo")
    shell = _make_shell_for_chrome(session, tmp_path)
    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    ctrl.sync()

    assert ctrl.topbar.pdf_btn.enabled is False
    ctrl.topbar.pdf_btn.click()  # forced click even while disabled
    assert ctrl.export_pdf() is None
    assert "BLOCKED" in shell._status_label.text
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_topbar_pdf_demo_anonymized_sample_exports_draft_pdf_one_click(
    jaw: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(real_unlock.ENV_PRICE_FILE, str(tmp_path / "no_price.json"))
    fake_qt = _fake_qt()
    session, _pose = _make_session(jaw=jaw, data_kind=REAL_DATA_KIND, workflow_mode="demo")
    shell = _make_shell_for_chrome(session, tmp_path)
    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    ctrl.sync()

    snap_before = _graph_snapshot(session)
    assert ctrl.topbar.pdf_btn.enabled is True
    assert "nháp" in ctrl.topbar.pdf_btn.text.lower()

    ctrl.topbar.pdf_btn.click()
    expected = tmp_path / f"report_real_{jaw}_DRAFT.pdf"
    assert expected.is_file(), f"status={shell._status_label.text!r}"
    raw = expected.read_bytes()
    assert raw.startswith(b"%PDF-") and raw.rstrip().endswith(b"%%EOF")
    assert _graph_snapshot(session) == snap_before


@pytest.mark.parametrize("jaw", ["lower", "upper"])
@pytest.mark.parametrize("workflow_mode", ["demo", "audit"])
def test_topbar_pdf_cs2_unapproved_clinic_case_blocks_zero_files(
    jaw: str, workflow_mode: str, tmp_path: Path
) -> None:
    fake_qt = _fake_qt()
    session, _pose = _make_session(
        jaw=jaw, data_kind=CLINIC_DATA_KIND, workflow_mode=workflow_mode, approve_steps=0
    )
    shell = _make_shell_for_chrome(session, tmp_path)
    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    ctrl.sync()

    assert ctrl.topbar.pdf_btn.enabled is False
    ctrl.topbar.pdf_btn.click()
    assert ctrl.export_pdf() is None
    assert shell._on_export_pdf() is None
    assert "BLOCKED" in shell._status_label.text
    assert list(tmp_path.iterdir()) == []


def test_topbar_pdf_cs2_audit_partial_approval_and_ai_actors_blocked_zero_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _fake_qt()
    # 1. Audit mode on REAL_ANONYMIZED_CBCT with Steps 1..8 only (missing Step 9) -> fail-closed
    session_partial, _pose = _make_session(
        jaw="lower", data_kind=REAL_DATA_KIND, workflow_mode="audit", approve_steps=8, set_decision_pose=True
    )
    shell_partial = _make_shell_for_chrome(session_partial, tmp_path)
    ctrl_partial = chrome.StudioChrome(_FakeWidget(), shell_partial, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    ctrl_partial.sync()
    assert ctrl_partial.topbar.pdf_btn.enabled is False
    ctrl_partial.topbar.pdf_btn.click()
    assert list(tmp_path.iterdir()) == []

    # 2. Fully approved LOCAL_CLINIC_CBCT (Steps 1..9 + decision pose + vendor kit), BUT AI/empty actors -> 0 files
    session_ok, pose_ok = _make_session(
        jaw="lower",
        data_kind=CLINIC_DATA_KIND,
        workflow_mode="audit",
        approve_steps=9,
        set_decision_pose=True,
        catalog_ref="VEND-4010",
    )
    assert pose_ok is not None
    _cat, vendor_seq = _write_vendor_catalog_and_sequence(tmp_path, pose_ok, monkeypatch)
    monkeypatch.setattr(session_ok, "real_missing", lambda _step: [])
    out_dir = tmp_path / "ai_out"
    out_dir.mkdir()

    for bad_actor in ("", "   ", "claude", "gemini-4", "gpt-4o", "agent_worker"):
        shell_ai = _make_shell_for_chrome(
            session_ok, out_dir, actor=bad_actor, drilling_sequence_provider=lambda: vendor_seq
        )
        ctrl_ai = chrome.StudioChrome(_FakeWidget(), shell_ai, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
        ctrl_ai.sync()
        assert ctrl_ai.topbar.pdf_btn.enabled is False, f"AI actor {bad_actor!r} must lock PDF button"
        ctrl_ai.topbar.pdf_btn.click()
        assert shell_ai._on_export_pdf() is None
        assert list(out_dir.iterdir()) == []


def test_topbar_pdf_approved_clinic_case_with_real_doctor_exports_and_blocks_on_toctou_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _fake_qt()
    session, pose = _make_session(
        jaw="lower",
        data_kind=CLINIC_DATA_KIND,
        workflow_mode="audit",
        approve_steps=9,
        set_decision_pose=True,
        catalog_ref="VEND-4010",
    )
    assert pose is not None
    _cat, vendor_seq = _write_vendor_catalog_and_sequence(tmp_path, pose, monkeypatch)
    monkeypatch.setattr(session, "real_missing", lambda _step: [])

    out_dir = tmp_path / "approved_out"
    out_dir.mkdir()
    shell = _make_shell_for_chrome(
        session, out_dir, actor=DOCTOR, drilling_sequence_provider=lambda: vendor_seq
    )
    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    state = ctrl.sync()

    assert state.pdf_enabled is True, f"blocked: {state.pdf_block_reason!r}"
    assert ctrl.topbar.pdf_btn.enabled is True
    ctrl.topbar.pdf_btn.click()

    pdf_files = list(out_dir.glob("*.pdf"))
    assert len(pdf_files) == 1
    raw = pdf_files[0].read_bytes()
    assert raw.startswith(b"%PDF-") and raw.rstrip().endswith(b"%%EOF")
    flat = re.sub(r"\s+", " ", " ".join(extract_pdf_text_lines(raw)))
    for marker in ("DIBIX Studio", "a1b2c3d4e5f60708", "VEND-4010", "VEND-P20", "RESEARCH ONLY"):
        assert marker in flat

    # TOCTOU drift after approval (2 µm shift) -> button locks immediately & writes 0 files
    drift_dir = tmp_path / "drift_out"
    drift_dir.mkdir()
    shell.pdf_output_dir = drift_dir
    session.real_seed = EditPose(
        (pose.platform_lps[0] + 0.002, pose.platform_lps[1], pose.platform_lps[2]),
        pose.axis_lps,
        pose.diameter_mm,
        pose.length_mm,
        pose.catalog_ref,
        pose.graft_type,
    )
    ctrl.sync()
    assert ctrl.topbar.pdf_btn.enabled is False
    ctrl.topbar.pdf_btn.click()
    assert shell._on_export_pdf() is None
    assert list(drift_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 5. GuideWindowPanel.dispose() idempotency & MainShell lifecycle + refresh()
# ---------------------------------------------------------------------------
def test_guide_window_panel_dispose_is_idempotent_cleans_temp_future_and_observers(tmp_path: Path) -> None:
    panel = GuideWindowPanel()
    panel._timer = Mock()
    panel.export_btn = _FakeWidget("Xuất")
    panel.build_btn = _FakeWidget("Xem")
    panel._ensure_step()

    # Fake MRML preview node attached to a fake scene
    removed_nodes: List[Any] = []
    fake_scene = NS(RemoveNode=removed_nodes.append)
    fake_preview = NS(GetScene=lambda: fake_scene)
    panel.step.preview_node = fake_preview

    # Fake VTK observers + Qt signals
    removed_obs: List[int] = []
    obs_node = NS(RemoveObserver=removed_obs.append)
    panel._observers = [(obs_node, 101), (obs_node, 202)]

    disconnected_sigs: List[tuple[str, Any]] = []
    sig_widget = NS(disconnect=lambda sig, cb: disconnected_sigs.append((sig, cb)))
    panel._signals = [(sig_widget, "valueChanged(double)")]

    # Real staging TemporaryDirectory (.ivn-windows-*) + cancellable pending Future
    temp_dir = TemporaryDirectory(prefix=".ivn-windows-", dir=str(tmp_path))
    temp_path = Path(temp_dir.name)
    (temp_path / "inspection").mkdir()
    (temp_path / "inspection" / "guide.stl").write_bytes(b"draft")
    assert temp_path.is_dir()

    fut: Future = Future()
    panel._job = fut
    panel._temp = temp_dir
    panel._target = tmp_path / "guide-windows-target"
    panel._build_plan = object()
    panel._draft = object()
    panel._preview_key = ("k",)

    # 1st dispose(): stops timer, cancels future, deletes .ivn-windows-*, detaches 100% observers/signals
    panel.dispose()
    panel._timer.stop.assert_called()
    assert fut.cancelled() is True
    assert panel._job is None
    assert panel._temp is None
    assert panel._target is None
    assert panel._build_plan is None
    assert panel._draft is None
    assert panel._preview_key is None
    assert panel._observers == []
    assert panel._signals == []
    assert removed_obs == [101, 202]
    assert len(disconnected_sigs) == 1
    assert removed_nodes == [fake_preview]
    assert panel.step.preview_node is None
    assert panel.export_btn.enabled is False
    assert not temp_path.exists()
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".ivn-windows-")] == []

    # 2nd & 3rd dispose(): strictly idempotent, no errors
    panel.dispose()
    panel.dispose()
    assert panel._observers == [] and panel._signals == []

    # Stale _poll() after dispose() writes 0 files
    panel._poll()
    assert list(tmp_path.iterdir()) == []


def test_guide_window_panel_dispose_defers_cleanup_for_active_non_cancellable_future(tmp_path: Path) -> None:
    panel = GuideWindowPanel()
    temp_dir = TemporaryDirectory(prefix=".ivn-windows-", dir=str(tmp_path))
    temp_path = Path(temp_dir.name)
    callbacks: List[Any] = []
    running_future = NS(
        cancel=lambda: False,
        done=lambda: False,
        add_done_callback=callbacks.append,
    )
    panel._job = running_future
    panel._temp = temp_dir
    panel._target = tmp_path / "never-created"
    panel._build_plan = object()

    panel.dispose()
    assert panel._job is None and panel._temp is None and panel._target is None and panel._build_plan is None
    assert len(callbacks) == 1
    assert temp_path.exists()  # still alive until running worker finishes
    callbacks[0](running_future)
    assert not temp_path.exists()  # cleaned immediately upon worker completion


def test_main_shell_wires_guide_window_dispose_and_proactive_refresh_on_load_and_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, pose = _make_session(
        jaw="lower", data_kind=CLINIC_DATA_KIND, workflow_mode="demo", approve_steps=0
    )
    assert pose is not None
    shell = main_shell.ImplantVNShellView(session)
    guide_stub = NS(session=session, _export_actor=lambda: DOCTOR, _clinic_preview_approved=lambda: False)
    window_panel = GuideWindowPanel(guide_provider=lambda: guide_stub)
    window_panel.build_btn = _FakeWidget("Xem trước 3D")
    window_panel.export_btn = _FakeWidget("Xuất và đo STL")
    window_panel.build_btn.setEnabled(True)
    window_panel.export_btn.setEnabled(True)
    shell.guide_window_panel = window_panel

    # AUDIT-V261 P3: MainShell._refresh_impl proactively calls guide_window_panel.refresh(),
    # immediately locking build_btn/export_btn on an unapproved LOCAL_CLINIC_CBCT case.
    shell._refresh_impl()
    assert window_panel.build_btn.enabled is False
    assert window_panel.export_btn.enabled is False

    # Approving Steps 1..9 + matching Step 8 decision pose immediately unlocks build_btn on _refresh_impl()
    session.real_decision_pose = pose
    for step_idx in range(1, 10):
        session.gate.approve_step(step_idx, DOCTOR)
    guide_stub._clinic_preview_approved = lambda: True
    shell._refresh_impl()
    assert window_panel.build_btn.enabled is True
    assert window_panel.export_btn.enabled is False  # still requires draft preview

    # Pose change immediately re-locks build_btn via _on_pose_change -> guide_window_panel.refresh()
    shell._on_pose_change()
    assert window_panel.build_btn.enabled is False

    # Verify both scene_closing() and dispose_panels() call guide_window_panel.dispose()
    shell._refresh_timer = Mock()
    shell.chairside = Mock()
    shell.guide_export_panel = Mock()
    shell.reslice_measure_panel = Mock()
    shell.implant_edit_panel = Mock()
    shell.prosthetic_panel = Mock()
    shell.canal_panel = Mock()
    shell.reg_panel = Mock()
    shell.session_panel = Mock()

    temp1 = TemporaryDirectory(prefix=".ivn-windows-", dir=str(tmp_path))
    p1 = Path(temp1.name)
    window_panel._temp = temp1
    window_panel._observers = [(NS(RemoveObserver=lambda _t: None), 1)]
    shell.scene_closing()
    assert not p1.exists()
    assert window_panel._observers == []

    temp2 = TemporaryDirectory(prefix=".ivn-windows-", dir=str(tmp_path))
    p2 = Path(temp2.name)
    window_panel._temp = temp2
    window_panel._observers = [(NS(RemoveObserver=lambda _t: None), 2)]
    shell.dispose_panels()
    assert not p2.exists()
    assert window_panel._observers == []


def test_topbar_pdf_approved_clinic_refuses_missing_or_simulated_kit_zero_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _fake_qt()
    session, pose = _make_session(
        jaw="lower",
        data_kind=CLINIC_DATA_KIND,
        workflow_mode="audit",
        approve_steps=9,
        set_decision_pose=True,
        catalog_ref="VEND-4010",
    )
    assert pose is not None
    _write_vendor_catalog_and_sequence(tmp_path, pose, monkeypatch)
    monkeypatch.setattr(session, "real_missing", lambda _step: [])

    out_dir = tmp_path / "missing_kit_out"
    out_dir.mkdir()
    shell = _make_shell_for_chrome(session, out_dir, actor=DOCTOR, drilling_sequence_provider=None)
    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    ctrl.sync()
    ctrl.topbar.pdf_btn.click()
    assert "MISSING_KIT" in shell._status_label.text or "BLOCKED" in shell._status_label.text
    assert list(out_dir.iterdir()) == []

    # QC intake block & patient consultation read-only lock both buttons / emit 0 files
    session.gate.set_intake_blocked(["QC_SLICE_THICKNESS"])
    state_qc = ctrl.sync()
    assert state_qc.pdf_enabled is False
    assert ctrl.topbar.pdf_btn.enabled is False
    assert ctrl.export_pdf() is None
    assert ctrl.open_drill_protocol() is False
    assert list(out_dir.iterdir()) == []

    session.gate.clear_intake_blocked()
    session.switch_mode("patient_consultation")
    state_ro = ctrl.sync()
    assert state_ro.pdf_enabled is False
    assert state_ro.drill_enabled is False
    assert ctrl.topbar.pdf_btn.enabled is False
    assert ctrl.topbar.drill_btn.enabled is False
    assert ctrl.export_pdf() is None
    assert ctrl.open_drill_protocol() is False
    assert list(out_dir.iterdir()) == []


def test_topbar_drill_button_in_advanced_nine_step_mode_focuses_step_7(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    session, _pose = _make_session(jaw="lower", data_kind=REAL_DATA_KIND, workflow_mode="demo")
    shell = _make_shell_for_chrome(session, tmp_path)

    drill_box = NS(collapsed=True)
    drill_kit = _FakeWidget("kit")
    refresh_drill = Mock()
    shell.guide_export_panel = NS(
        drill_box=drill_box,
        drill_kit=drill_kit,
        drill_panel=None,
        _drill_available=lambda: True,
        _refresh_drill=refresh_drill,
    )
    chair = object.__new__(chairside_panel.ChairsidePanel)
    chair.shell = shell
    chair.session = session
    chair.page = 1
    chair.tool = None
    chair.advanced = _FakeWidget("Nâng cao")
    chair.advanced.setCheckable(True)
    chair.advanced.setChecked(True)
    chair._quick_box = None
    chair.scroll = NS(ensureWidgetVisible=Mock())
    chair.refresh = Mock()
    chair.show_message = Mock()
    shell.chairside = chair

    ctrl = chrome.StudioChrome(_FakeWidget(), shell, NS(setLayout=lambda _i: None), None, qt_module=fake_qt)
    ctrl.sync()
    snap_before = (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
    )

    ctrl.topbar.drill_btn.click()
    assert session.current_step == 7
    assert drill_box.collapsed is False
    refresh_drill.assert_called_once_with()
    assert drill_kit.focused is True
    assert (
        {k: (v.state, v.version) for k, v in session.gate.graph.a.items()},
        list(session.gate.graph.log),
    ) == snap_before

