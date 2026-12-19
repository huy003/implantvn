"""Regression tests for S3-UX-7: Run #4 P0 safety/async fixes, MPR reset, and UI polish."""
from __future__ import annotations

import ast
from concurrent.futures import Future
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS
from typing import Any, Callable, List, Optional
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_DIR = ROOT / "slicer" / "ImplantVN"
SCRIPTS_DIR = ROOT / "scripts"
for _p in (str(ROOT), str(EXTENSION_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_CLEANUP_PREFIXES = ("qt", "ctk", "slicer", "vtk", "ImplantVNLib")


def _should_track(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in _CLEANUP_PREFIXES)


@pytest.fixture(scope="module", autouse=True)
def _restore_sys_modules():
    snapshot = {k: v for k, v in sys.modules.items() if _should_track(k)}
    parent_attrs = {
        k: set(vars(v).keys()) for k, v in snapshot.items() if hasattr(v, "__dict__")
    }
    yield
    for key in list(sys.modules):
        if _should_track(key):
            if key in snapshot:
                sys.modules[key] = snapshot[key]
            else:
                removed = sys.modules.pop(key, None)
                if "." in key:
                    parent_name, child_name = key.rsplit(".", 1)
                    parent_mod = snapshot.get(parent_name)
                    if (
                        parent_mod is not None
                        and child_name not in parent_attrs.get(parent_name, set())
                        and getattr(parent_mod, child_name, None) is removed
                    ):
                        delattr(parent_mod, child_name)
    for key, val in snapshot.items():
        if key not in sys.modules:
            sys.modules[key] = val


class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Callable[..., Any]] = []

    def connect(self, cb: Callable[..., Any]) -> None:
        self._cbs.append(cb)

    def emit(self, *args: Any) -> None:
        for cb in list(self._cbs):
            cb(*args)


class _FakeTimer:
    def __init__(self, _parent: Any = None) -> None:
        self.interval_ms = 0
        self.active = False
        self.timeout = _FakeSignal()

    def setInterval(self, ms: int) -> None:
        self.interval_ms = int(ms)

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def tick(self) -> None:
        if self.active:
            self.timeout.emit()


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self.text = str(text)
        self.enabled = True
        self.visible = True
        self.tooltip = ""
        self.style = ""
        self.min_height = 0
        self.max_height = 0

    def setText(self, text: str) -> None:
        self.text = str(text)

    def setPlainText(self, text: str) -> None:
        self.text = str(text)

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setVisible(self, flag: bool) -> None:
        self.visible = bool(flag)

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def setStyleSheet(self, qss: str) -> None:
        self.style = str(qss)

    def setMinimumHeight(self, px: int) -> None:
        self.min_height = int(px)

    def setMaximumHeight(self, px: int) -> None:
        self.max_height = int(px)

    def setValue(self, val: Any) -> None:
        self.value = val

    def setCurrentIndex(self, idx: int) -> None:
        self.currentIndex = int(idx)

    def findData(self, _data: Any) -> int:
        return -1

    def repaint(self) -> None:
        pass


_EDITED_FILES = [
    "slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py",
    "slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py",
    "slicer/ImplantVN/ImplantVNLib/ui/main_shell.py",
    "slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py",
    "slicer/ImplantVN/ImplantVNLib/ui/reslice_measure_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py",
    "scripts/doctor_qa_e2e.py",
]


@pytest.mark.parametrize("rel_path", _EDITED_FILES)
def test_edited_files_parse_py39(rel_path: str) -> None:
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path, feature_version=(3, 9))
    assert isinstance(tree, ast.Module)


def test_doctor_qa_freeze_threshold_unchanged() -> None:
    from scripts import doctor_qa_e2e as dqa

    assert dqa.FREEZE_THRESHOLD_MS == 3000.0


# ---------------------------------------------------------------------------
# P0 #1: current_real_pose(), stale guide preview, stale QC & decision clear
# ---------------------------------------------------------------------------
def test_p0_1_current_real_pose_demo_vs_audit_and_clinic_invariants() -> None:
    from ImplantVNLib.logic.demo_case import ImplantPose, MeshData
    from ImplantVNLib.logic.implant_edit import EditPose
    from ImplantVNLib.logic.real_sample import (
        CLINIC_DATA_KIND,
        REAL_DATA_KIND,
        RealSampleBundle,
        real_bundle_dir,
    )
    from ImplantVNLib.logic.shell_logic import ShellSession

    def _bundle(data_kind: str) -> RealSampleBundle:
        if data_kind == REAL_DATA_KIND:
            return RealSampleBundle(
                case_key="real_lower",
                case_id="SYNTH-P01",
                pathway="mandible",
                data_kind=data_kind,
                disclaimer_vi="TEST",
                volume_data=np.zeros((8, 8, 8), dtype=np.int16),
                volume_affine_lps=np.eye(4),
                meshes=[],
                meta={},
                locks={},
            )
        clinic_key = "clinic_lower_" + "a" * 32
        return RealSampleBundle(
            case_key=clinic_key,
            case_id="IVN-" + clinic_key[-32:].upper(),
            pathway="mandible",
            data_kind=data_kind,
            disclaimer_vi="TEST",
            volume_data=np.zeros((8, 8, 8), dtype=np.int16),
            volume_affine_lps=np.eye(4),
            meshes=[MeshData("IOS_lower", np.zeros((3, 3), dtype=float), np.array([[0, 1, 2]], dtype=np.int64))],
            meta={"jaw": "lower", "requested_fdi": None},
            locks={},
            out_dir=real_bundle_dir(clinic_key),
        )

    seed = ImplantPose(4.0, 10.0, (10.0, 10.0, 10.0), (0.0, 0.0, -1.0), None, "none")
    dragged = EditPose((10.6, 10.0, 10.0), (0.0, 0.0, -1.0), 4.5, 8.5)

    # Demo mode (non-clinic): draft_implant_pose MUST win over real_seed when plan_edit is None.
    sess_demo = ShellSession(workflow_mode="demo")
    sess_demo.load_real_bundle(_bundle(REAL_DATA_KIND))
    sess_demo.real_seed = seed
    assert sess_demo.current_real_pose() == EditPose.from_pose(seed)
    sess_demo.draft_implant_pose = dragged
    assert sess_demo.current_real_pose() == dragged

    # Audit mode: draft_implant_pose MUST NEVER be returned even if forced on session.
    sess_demo.set_workflow_mode("audit")
    sess_demo.draft_implant_pose = dragged
    assert sess_demo.current_real_pose() == EditPose.from_pose(seed)
    sess_demo.real_seed = None
    assert sess_demo.current_real_pose() is None

    # Clinic mode: draft_implant_pose MUST NEVER be returned even if workflow_mode="demo".
    sess_clinic = ShellSession(workflow_mode="demo")
    sess_clinic.load_real_bundle(_bundle(CLINIC_DATA_KIND))
    sess_clinic.real_seed = seed
    sess_clinic.draft_implant_pose = dragged
    assert sess_clinic.current_real_pose() == EditPose.from_pose(seed)


def test_p0_1_pose_edit_clears_guide_preview_sleeve_qc_stability_and_decision(monkeypatch) -> None:
    from ImplantVNLib.logic.demo_case import ImplantPose
    from ImplantVNLib.logic.guide_export_step import register_guide_export_step
    from ImplantVNLib.logic.implant_edit import EditPose, PlacementEditor
    from ImplantVNLib.logic.real_sample import REAL_DATA_KIND, RealSampleBundle
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui import guide_export_panel as gep
    from ImplantVNLib.ui import implant_edit as ie_mod
    from ImplantVNLib.ui import main_shell as ms

    bundle = RealSampleBundle(
        case_key="real_lower",
        case_id="SYNTH-P01-UI",
        pathway="mandible",
        data_kind=REAL_DATA_KIND,
        disclaimer_vi="TEST",
        volume_data=np.zeros((16, 16, 16), dtype=np.int16),
        volume_affine_lps=np.eye(4),
        meshes=[],
        meta={},
        locks={},
    )
    seed = ImplantPose(4.0, 10.0, (10.0, 10.0, 10.0), (0.0, 0.0, -1.0), None, "none")
    session = ShellSession(workflow_mode="demo")
    session.load_real_bundle(bundle)
    session.select_step(7)
    session.real_seed = seed
    session.draft_implant_pose = EditPose.from_pose(seed)

    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))
    tf = NS(GetMatrixTransformToWorld=lambda _m: True)
    ios_model = NS(GetID=lambda: "IOS", GetParentTransformNode=lambda: tf)
    guide = object.__new__(gep.GuideExportPanel)
    guide._disposed = False
    guide.session = session
    guide.step = register_guide_export_step(session)
    guide.ios_provider = lambda: ios_model
    guide._preview_timer = _FakeTimer()
    guide._preview_future = None
    guide._preview_dir = None
    guide._package_job = None
    guide._suggestion_job = None
    guide._insertion_job = None
    guide._insertion_error = None
    guide.preview_button = _FakeWidget()
    guide.export_button = _FakeWidget()
    guide.status = _FakeWidget("")
    guide.sleeve_fit_qc_status = _FakeWidget("PASS")
    guide.print_support_qc_status = _FakeWidget("PASS")
    guide.export_package_qc_status = _FakeWidget("PASS")
    guide.irrigation_stackup_qc_status = _FakeWidget("PASS")
    guide.sterilization_qc_banner = _FakeWidget("")
    guide.shrinkage_qc_banner = _FakeWidget("")
    guide.drill_panel = None
    guide._context = guide._export_key()
    guide._preview_inputs = guide._context
    preview_scene = NS(RemoveNode=Mock())
    preview_node = NS(GetScene=lambda: preview_scene)
    guide.preview_node = preview_node
    guide.last_preview = object()
    guide.last_sleeve_fit_qc = [object()]

    shell = object.__new__(ms.ImplantVNShellView)
    shell.session = session
    shell.decision_panel = NS(context=object(), clear=lambda: setattr(shell.decision_panel, "context", None))
    shell.guide_export_panel = guide
    shell.request_refresh = Mock()

    edit = object.__new__(ie_mod.ImplantEditPanel)
    edit.session = session
    edit._bundle_ref = bundle
    edit._shell_refresh = shell._on_pose_change
    edit._clear_autoplan = Mock()
    edit.refresh = Mock()
    edit.info_label = _FakeWidget("")
    edit.primary_stability_label = _FakeWidget("PASS")
    edit.last_primary_stability_qc = object()
    edit.last_primary_stability_diagnostics = {"status": "PASS"}
    edit.primary_stability_qc_error = None
    fake_ctx = NS(
        catalog_ref_for=lambda *_a: None,
        kind_for=lambda *_a, default="custom": default,
    )
    edit.editor = PlacementEditor(
        fake_ctx,
        session.gate,
        EditPose.from_pose(seed),
        actor_provider=lambda: "",
        step_available=session.step_available,
        preview_only=True,
        on_change=edit._on_editor_change,
    )
    edit._primary_stability_pose_key = edit._stability_pose_key(edit.editor)

    # Simulate drag + size edit + flush in Demo mode with real_seed present.
    edit.editor.set_platform((10.6, 10.0, 10.0))
    edit.editor.set_size(4.5, 8.5)
    edit.editor.flush()

    assert session.draft_implant_pose == edit.editor.current_pose
    assert session.current_real_pose() == edit.editor.current_pose
    preview_scene.RemoveNode.assert_called_once_with(preview_node)
    assert guide.preview_node is None
    assert guide.last_preview is None
    assert guide.last_sleeve_fit_qc is None
    assert "PASS" not in guide.sleeve_fit_qc_status.text
    assert edit.last_primary_stability_qc is None
    assert edit.primary_stability_label.text == ""
    assert shell.decision_panel.context is None


# ---------------------------------------------------------------------------
# P0 #2: Async open_case / export_draft_pdf + _before_case_change cleanup
# ---------------------------------------------------------------------------
def test_p0_2_async_open_case_and_export_draft_pdf_and_toctou(monkeypatch, tmp_path: Path) -> None:
    from ImplantVNLib.logic import real_sample, shell_logic
    from ImplantVNLib.ui import main_shell as ms

    timers: List[_FakeTimer] = []

    class _TimerFactory(_FakeTimer):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            timers.append(self)

    fake_qt = NS(
        QTimer=_TimerFactory,
        QApplication=NS(processEvents=lambda *_a: None),
        Qt=NS(WaitCursor="WAIT"),
        QEventLoop=NS(ExcludeUserInputEvents=1),
    )
    monkeypatch.setattr(ms, "qt", fake_qt)

    main_tid = threading.get_ident()
    worker_tids: List[int] = []
    started = threading.Event()
    release = threading.Event()
    fake_bundle = NS(case_key="real_lower", case_id="SYNTH-ASYNC", is_real=True, data_kind=real_sample.REAL_DATA_KIND)
    fake_scene = NS(volume_node=None, mesh_nodes=[])

    def _fake_get_real_bundle(key: str) -> Any:
        worker_tids.append(threading.get_ident())
        started.set()
        assert release.wait(timeout=5.0)
        return fake_bundle

    monkeypatch.setattr(real_sample, "get_real_bundle", _fake_get_real_bundle)

    shell = object.__new__(ms.ImplantVNShellView)
    shell._loading = False
    shell._closing = False
    shell._prefer_async_open = False
    shell._shell_executor = None
    shell._load_gen = 0
    shell._load_job = None
    shell._load_timer = None
    shell._pdf_gen = 0
    shell._pdf_job = None
    shell._pdf_timer = None
    shell._busy_cursor_active = False
    shell._status_label = _FakeWidget("")
    shell._busy_progress = _FakeWidget("")
    shell._busy_progress.setVisible(False)
    shell._demo_case_combo = NS(currentData="real_lower", findData=lambda _k: 0, currentIndex=0, blockSignals=lambda _b: None, setCurrentIndex=lambda _i: None)
    shell.root_widget = None
    shell.demo_loader = Mock(side_effect=AssertionError("async path uses get_real_bundle + _scene_loader"))
    shell._scene_loader = Mock(return_value=fake_scene)
    shell._scene_sync = Mock()
    shell._before_case_change = Mock()
    shell._bind_session_case = Mock()
    shell._drop_pano = Mock()
    shell._drop_tooth_seg = Mock()
    shell._drop_mesh_io = Mock()
    shell._refresh_timer = None
    shell._loaded_disclaimer = lambda: "ESTIMATED"
    shell.refresh = Mock()
    shell.chairside = None
    shell.pdf_output_dir = tmp_path
    shell.decision_panel = NS(clear=Mock())
    shell.session = NS(
        demo_bundle=None,
        demo_mode=True,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False),
        load_real_bundle=lambda b, _s: setattr(shell.session, "demo_bundle", b),
        is_real_case=lambda: True,
        is_clinic_case=lambda: False,
        prepare_draft_report_payload=lambda d: (worker_tids.append(threading.get_ident()), ([], "CID", d / "draft.pdf"))[1],
    )

    try:
        t0 = time.perf_counter()
        shell.open_case_async("real_lower")
        sync_ms = (time.perf_counter() - t0) * 1000.0
        assert sync_ms < 1000.0
        assert shell.is_busy is True
        assert shell._busy_progress.visible is True
        assert "Đang nạp ca REAL_LOWER" in shell._status_label.text
        assert started.wait(timeout=3.0)
        assert worker_tids[0] != main_tid

        release.set()
        shell.wait_async(timeout_s=5.0)
        assert shell.is_busy is False
        assert shell._busy_progress.visible is False
        assert shell.session.demo_bundle is fake_bundle
        shell._scene_loader.assert_called_once_with(fake_bundle)
        shell._scene_sync.assert_called_once_with(fake_scene)

        # Async draft PDF drops late result when active bundle changes before completion (TOCTOU)
        render_mock = Mock(side_effect=AssertionError("stale PDF must not be rendered"))
        monkeypatch.setattr(shell_logic, "_render_draft_pdf", render_mock)
        worker_tids.clear()
        pdf_started = threading.Event()
        pdf_release = threading.Event()

        def _slow_payload(d: Path):
            worker_tids.append(threading.get_ident())
            pdf_started.set()
            assert pdf_release.wait(timeout=5.0)
            return ([], "CID", d / "draft.pdf")

        shell.session.prepare_draft_report_payload = _slow_payload
        assert shell._on_export_pdf() is None
        assert shell.is_busy is True
        assert shell._busy_progress.visible is True
        assert pdf_started.wait(timeout=3.0)
        assert worker_tids[0] != main_tid

        # Mutate active bundle mid-flight
        shell.session.demo_bundle = NS(case_key="real_upper")
        pdf_release.set()
        shell.wait_async(timeout_s=5.0)
        assert shell.is_busy is False
        assert shell._busy_progress.visible is False
        render_mock.assert_not_called()
    finally:
        shell.dispose_panels()


def test_p0_2_before_case_change_cleans_non_clinic_panels_and_resets_mpr(monkeypatch) -> None:
    from ImplantVNLib.ui import main_shell as ms

    shell = object.__new__(ms.ImplantVNShellView)
    shell.ai_studio_panel = None
    shell._drop_pano = Mock()
    shell._drop_tooth_seg = Mock()
    shell._drop_mesh_io = Mock()
    shell.guide_export_panel = NS(clear_scene=Mock())
    shell.implant_edit_panel = NS(_drop_editor=Mock())
    shell.reg_panel = NS(clear_scene=Mock(), _auto_cancelled_by_user=True)
    shell.reslice_measure_panel = NS(_restore_views=Mock())
    shell.chairside = NS(before_load=Mock())
    shell.prosthetic_panel = NS(dispose=Mock())
    shell.ios_close_panel = None
    shell.session = NS(is_clinic_case=lambda: False)
    reset_mock = Mock()
    monkeypatch.setattr(shell, "_reset_slice_orientations_safe", reset_mock)

    shell._before_case_change(opening_clinic=False)
    shell.guide_export_panel.clear_scene.assert_called_once()
    shell.implant_edit_panel._drop_editor.assert_called_once()
    shell.reg_panel.clear_scene.assert_called_once()
    assert shell.reg_panel._auto_cancelled_by_user is False
    shell.reslice_measure_panel._restore_views.assert_called_once_with(reset_standard=True)
    reset_mock.assert_called_once()
    shell.prosthetic_panel.dispose.assert_called_once()


# ---------------------------------------------------------------------------
# P0 #3: Qt clicked wrappers catch WorkflowGateError; export_button gated
# ---------------------------------------------------------------------------
def test_p0_3_clicked_wrappers_catch_gate_error_and_disable_export_button() -> None:
    from ImplantVNLib.logic.workflow_gate import WorkflowGateError
    from ImplantVNLib.ui import guide_export_panel as gep

    panel = object.__new__(gep.GuideExportPanel)
    panel._disposed = False
    panel.status = _FakeWidget("")
    panel._clear_preview = Mock()
    panel.refresh = Mock()
    panel._on_export = Mock(side_effect=WorkflowGateError("Chưa duyệt chuỗi Bước 1..9"))
    panel._on_preview = Mock(side_effect=WorkflowGateError("Khóa CS-2"))

    # Clicked wrappers MUST swallow WorkflowGateError and show sanitized BLOCKED message.
    panel._on_export_clicked()
    assert panel.status.text.startswith("BLOCKED — ")
    panel.refresh.assert_called_once()

    panel._on_preview_clicked()
    assert panel.status.text.startswith("BLOCKED — ")
    panel._clear_preview.assert_called_once()

    # Programmatic calls keep raising WorkflowGateError.
    with pytest.raises(WorkflowGateError):
        panel._on_export()
    with pytest.raises(WorkflowGateError):
        panel._on_preview()

    # Proactive export_button gating in Audit/Clinic mode
    panel.session = NS(
        demo_mode=False,
        is_clinic_case=lambda: False,
        is_real_case=lambda: True,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False, can_export_report=lambda: False),
        current_real_pose=lambda: None,
        real_missing=lambda _i: ["step9"],
        real_decision_pose=None,
        multi_implant_drafts=(),
    )
    en, tip = panel._export_gate_tooltip_and_enabled(True)
    assert en is False
    assert tip.startswith("BLOCKED — ")

    panel.session.demo_mode = True
    en_demo, _tip_demo = panel._export_gate_tooltip_and_enabled(True)
    assert en_demo is True


# ---------------------------------------------------------------------------
# P1 #1, P1 #3, P1 #4, and P2 partials
# ---------------------------------------------------------------------------
def test_p1_mpr_reset_orientations_and_token_cleanup() -> None:
    from ImplantVNLib.ui import guide_export_panel as gep
    from ImplantVNLib.ui import implant_edit as ie_mod
    from ImplantVNLib.ui import reslice_measure_panel as rmp

    calls: List[str] = []

    def _node(name: str):
        return NS(
            SetOrientationToAxial=lambda: calls.append(f"{name}:Axial"),
            SetOrientationToCoronal=lambda: calls.append(f"{name}:Coronal"),
            SetOrientationToSagittal=lambda: calls.append(f"{name}:Sagittal"),
            UpdateMatrices=lambda: calls.append(f"{name}:Update"),
        )

    out = rmp.reset_slice_orientations_to_standard(
        {"Red": _node("Red"), "Green": _node("Green"), "Yellow": _node("Yellow")}
    )
    assert out == ["Red", "Green", "Yellow"]
    assert "Red:Axial" in calls
    assert "Green:Coronal" in calls
    assert "Yellow:Sagittal" in calls
    assert rmp._humanize_mpr_warning("Chưa cung cấp hướng ngoài–trong (bl_dir_lps); dùng trục trực giao.") == (
        "Chưa cung cấp hướng ngoài–trong; dùng trục trực giao."
    )

    # Primary stability text cleanup preserves PASS/FAIL/UNKNOWN/PARAFUNCTION/F06
    cleaned_stab = ie_mod._humanize_primary_stability_text(
        "QC: UNKNOWN · ESTIMATED · nguồn ivn_estimated_no_bsr_formula · "
        "Chế độ: một trụ đơn lẻ (single_unsplinted) · bsr_observed · PARAFUNCTION_CONTRAINDICATION"
    )
    for forbidden in ("ivn_estimated_no_bsr_formula", "single_unsplinted", "bsr_observed"):
        assert forbidden not in cleaned_stab
    assert "UNKNOWN" in cleaned_stab
    assert "PARAFUNCTION_CONTRAINDICATION" in cleaned_stab

    cleaned_guide = gep._humanize_guide_ui_text(
        "Mô phỏng V2-03 (sim-K) sim-I sim-S sdf/flying_edges "
        "Khe hở ống dẫn (sleeve_clearance_mm) ivn_estimated_no_bsr_formula bsr_observed single_unsplinted"
    )
    for forbidden in (
        "sim-K",
        "sim-I",
        "sim-S",
        "sdf/flying_edges",
        "sleeve_clearance_mm",
        "ivn_estimated_no_bsr_formula",
        "bsr_observed",
        "single_unsplinted",
    ):
        assert forbidden not in cleaned_guide


def test_p2_implant_edit_hides_empty_preview_boxes_and_calculating_status(monkeypatch) -> None:
    from ImplantVNLib.ui import implant_edit as ie_mod

    monkeypatch.setattr(ie_mod, "_HAS_QT", True)
    panel = object.__new__(ie_mod.ImplantEditPanel)
    panel.widget = _FakeWidget()
    panel._edit_widgets = []
    panel.undo_btn = _FakeWidget()
    panel.restore_btn = _FakeWidget()
    panel.handles_check = _FakeWidget()
    panel.handles_check.checked = False
    panel.autoplan_btn = _FakeWidget()
    panel.autoplan_label = _FakeWidget()
    panel.info_label = _FakeWidget()
    panel.verdict_label = _FakeWidget()
    panel.report_text = _FakeWidget()
    panel.history_label = _FakeWidget()
    panel.history_text = _FakeWidget()
    panel.session = NS(
        demo_mode=True,
        demo_bundle=None,
        real_seed=None,
        current_step=7,
        layers=NS(mode="clinician"),
        is_real_case=lambda: True,
        locked_message=lambda _i: "locked",
    )
    panel._refresh_multi = Mock()
    panel._sync_primary_stability_ui = Mock()
    panel._autoplan_key = None
    panel._autoplan_future = None
    panel.platform_spins = [_FakeWidget() for _ in range(3)]
    panel.tip_spins = [_FakeWidget() for _ in range(3)]
    panel.theta_spin = _FakeWidget()
    panel.phi_spin = _FakeWidget()
    panel.diameter_spin = _FakeWidget()
    panel.length_spin = _FakeWidget()
    panel.catalog_combo = _FakeWidget()
    panel.catalog_combo.setCurrentIndex = Mock()
    panel.catalog_combo.findData = lambda _d: 0

    pose = NS(platform_lps=(1.0, 2.0, 3.0), apex_lps=(1.0, 2.0, -7.0), diameter_mm=4.0, length_mm=10.0, catalog_ref=None)
    editor = NS(
        preview_only=True,
        pending=False,
        report_is_current=False,
        last_report=None,
        last_error="",
        is_edited=False,
        scene=None,
        current_pose=pose,
        edit_blocker=lambda: None,
        can_undo=lambda: False,
        tilt_deg=lambda: (0.0, 0.0),
        history_lines_vi=lambda: [],
    )
    panel._ensure_editor = lambda: editor
    panel.refresh()
    assert panel.report_text.visible is False
    assert panel.history_label.visible is False
    assert panel.history_text.visible is False

    # Preview mode while actively pending MUST also show calculating indicator.
    editor.pending = True
    panel.refresh()
    assert "Đang tính" in panel.verdict_label.text
    assert panel.report_text.visible is False
    assert panel.history_label.visible is False
    assert panel.history_text.visible is False

    # Non-preview calculating state shows explicit "Đang tính..." indicator.
    editor.preview_only = False
    editor.pending = True
    panel.refresh()
    assert "Đang tính" in panel.verdict_label.text
    assert panel.report_text.visible is True
    assert panel.history_label.visible is True
    assert panel.history_text.visible is True


def test_p0_2_session_adapter_open_session_async(monkeypatch, tmp_path: Path) -> None:
    from ImplantVNLib.logic.session_state import CADState
    from ImplantVNLib.logic.workflow_gate import WorkflowGate
    from ImplantVNLib.ui import session_adapter as sa

    fake_qt = NS(QTimer=_FakeTimer, QApplication=NS(processEvents=lambda *_a: None))
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    main_tid = threading.get_ident()
    worker_tids: List[int] = []
    started = threading.Event()
    release = threading.Event()
    fake_state = NS(cad=CADState(), gate=WorkflowGate(pathway="mandible"))
    fake_bundle = NS(case_key="real_lower")

    def _fake_load(target: Path):
        worker_tids.append(threading.get_ident())
        started.set()
        assert release.wait(timeout=5.0)
        return fake_state, fake_bundle

    adapter = object.__new__(sa.ShellSessionAdapter)
    busy_events: List[tuple] = []
    adapter._shell = NS(
        _closing=False,
        root_widget=None,
        _set_busy_indicator=lambda active, msg=None: busy_events.append((bool(active), msg)),
    )
    adapter._open_executor = None
    adapter._open_gen = 0
    adapter._open_job = None
    adapter._open_timer = None
    adapter._status = Mock()
    adapter._load_session_and_bundle = _fake_load
    installed: List[tuple] = []
    adapter.panel = NS(
        _apply_cad=lambda _c: None,
        _install=lambda st, b: installed.append((st, b)),
        _stop_autosave_timer=Mock(),
        _resolve_case_key=lambda _s: "real_lower",
        _resolve_manager_for_case=lambda _k: None,
        _build_baseline_payload=lambda _s: {},
        check_for_recovery=Mock(),
        _start_autosave_timer=Mock(),
        _notify_shell=Mock(),
    )

    try:
        sess_file = tmp_path / "test.ivnsess.json"
        assert adapter.open_session_async(sess_file) is None
        assert adapter.is_open_busy is True
        assert busy_events[0][0] is True
        assert "Đang nạp ca" in str(busy_events[0][1])
        assert started.wait(timeout=3.0)
        assert worker_tids[0] != main_tid

        release.set()
        deadline = time.monotonic() + 5.0
        while adapter.is_open_busy and time.monotonic() < deadline:
            adapter._poll_open_session()
            time.sleep(0.01)

        assert adapter.is_open_busy is False
        adapter._status.assert_not_called()
        assert installed == [(fake_state, fake_bundle)]
        assert busy_events[-1][0] is False
        adapter.panel._notify_shell.assert_called_once()
    finally:
        if adapter._open_executor is not None:
            adapter._open_executor.shutdown(wait=False)


def test_p2_reg_panel_distinguishes_fresh_load_vs_user_cancel() -> None:
    from ImplantVNLib.ui import reg_panel as rp

    panel = object.__new__(rp.RegistrationPanel)
    panel._disposed = False
    panel._auto_gen = 0
    panel._auto_cancelled_by_user = False
    fut = Future()
    panel._auto_job = (fut, ())
    panel._auto_timer = _FakeTimer()
    panel._auto_btn = _FakeWidget()
    panel._auto_cancel_btn = _FakeWidget()
    panel._status = _FakeWidget("")
    panel._shell_refresh = Mock()

    panel.cancel_auto(user_initiated=False)
    assert "Chưa chạy ghép tự động" in panel._status.text
    assert panel._auto_cancelled_by_user is False

    fut2 = Future()
    panel._auto_job = (fut2, ())
    panel.cancel_auto(user_initiated=True)
    assert "Đã hủy ghép tự động" in panel._status.text
    assert panel._auto_cancelled_by_user is True
