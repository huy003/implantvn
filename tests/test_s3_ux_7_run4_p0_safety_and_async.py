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
    shell._shell_executor = None
    shell._load_gen = 0
    shell._load_job = None
    shell._load_timer = None
    shell._load_stage_fn = None
    shell._load_stage_timer = None
    shell._load_busy_held = False
    shell._pdf_gen = 0
    shell._pdf_job = None
    shell._pdf_timer = None
    shell._pdf_busy_held = False
    shell._busy_depth = 0
    shell._busy_cursor_active = False
    shell._last_max_main_thread_tick_ms = 0.0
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
    from ImplantVNLib.ui import session_panel as sp

    fake_qt = NS(QTimer=_FakeTimer, QApplication=NS(processEvents=lambda *_a: None))
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    main_tid = threading.get_ident()
    worker_tids: List[int] = []
    started = threading.Event()
    release = threading.Event()
    fake_state = NS(cad=CADState(), gate=WorkflowGate(pathway="mandible"))
    fake_bundle = NS(case_key="real_lower")
    restored: List[tuple] = []
    monkeypatch.setattr(
        sa,
        "restore_shell_session",
        lambda _sess, st, b, _scene: restored.append((st, b)),
    )

    def _fake_load(target: Path):
        worker_tids.append(threading.get_ident())
        started.set()
        assert release.wait(timeout=5.0)
        return fake_state, fake_bundle

    adapter = object.__new__(sa.ShellSessionAdapter)
    busy_events: List[tuple] = []
    adapter._shell = NS(
        _closing=False,
        _loading=False,
        _load_job=None,
        _load_stage_fn=None,
        _pdf_job=None,
        _last_max_main_thread_tick_ms=0.0,
        root_widget=None,
        refresh=Mock(),
        _set_busy_indicator=lambda active, msg=None: busy_events.append((bool(active), msg)),
    )
    adapter.session = NS(layers=NS(mode="clinician"), gate=fake_state.gate)
    adapter._sync_timer = None
    adapter._reg = None
    adapter._scene_loader = None
    adapter._scene_sync = None
    adapter._on_installed = Mock()
    adapter.apply_cad = Mock()
    adapter._open_executor = None
    adapter._open_gen = 0
    adapter._open_job = None
    adapter._open_timer = None
    adapter._open_stage_fn = None
    adapter._open_stage_timer = None
    adapter._open_busy_held = False
    adapter._in_session_open_install = False
    adapter._status = Mock()
    adapter._load_session_and_bundle = _fake_load
    panel = object.__new__(sp.SessionPanel)
    panel._apply_cad = lambda _c: None
    panel._install = Mock(side_effect=AssertionError("staged async path must not double-install"))
    panel._stop_autosave_timer = Mock()
    panel._resolve_case_key = lambda _s: "real_lower"
    panel._resolve_manager_for_case = lambda _k: None
    panel._build_baseline_payload = lambda _s: {}
    panel.check_for_recovery = Mock()
    panel._start_autosave_timer = Mock()
    panel._notify_shell = Mock()
    adapter.panel = panel

    try:
        sess_file = tmp_path / "test.ivnsess.json"
        assert adapter.open_session_async(sess_file) is None
        assert adapter.is_open_busy is True
        assert busy_events[0][0] is True
        assert "Đang nạp ca" in str(busy_events[0][1])
        adapter._shell.refresh.assert_called_once()
        assert started.wait(timeout=3.0)
        assert worker_tids[0] != main_tid

        release.set()
        deadline = time.monotonic() + 5.0
        while adapter.is_open_busy and time.monotonic() < deadline:
            adapter._poll_open_session()
            time.sleep(0.01)

        assert adapter.is_open_busy is False
        adapter._status.assert_not_called()
        assert restored == [(fake_state, fake_bundle)]
        adapter.panel._install.assert_not_called()
        adapter._on_installed.assert_called_once()
        adapter.apply_cad.assert_called_once_with(fake_state.cad)
        assert panel._bound is fake_state
        assert panel._last_saved_path == sess_file
        assert busy_events[-1][0] is False
        assert adapter._shell._last_max_main_thread_tick_ms >= 0.0
        panel._notify_shell.assert_called_once()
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


# ---------------------------------------------------------------------------
# Pre-audit regressions: teardown busy reset, PDF pose/FDI TOCTOU, mutual
# exclusion, post-processEvents guard, clicked-wrapper status retention
# ---------------------------------------------------------------------------
def _make_async_shell_fixture(monkeypatch, tmp_path: Path):
    from ImplantVNLib.logic import real_sample
    from ImplantVNLib.ui import main_shell as ms

    restore_calls: List[int] = []
    override_calls: List[Any] = []
    timers: List[_FakeTimer] = []

    class _TimerFactory(_FakeTimer):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            timers.append(self)

    fake_qt = NS(
        QTimer=_TimerFactory,
        QApplication=NS(
            processEvents=lambda *_a: None,
            setOverrideCursor=lambda cur: override_calls.append(cur),
            restoreOverrideCursor=lambda: restore_calls.append(1),
        ),
        Qt=NS(WaitCursor="WAIT"),
        QEventLoop=NS(ExcludeUserInputEvents=1),
    )
    monkeypatch.setattr(ms, "qt", fake_qt)
    bundle = NS(case_key="real_lower", case_id="SYNTH-AUDIT", is_real=True, data_kind=real_sample.REAL_DATA_KIND)
    scene = NS(volume_node=None, mesh_nodes=[])

    shell = object.__new__(ms.ImplantVNShellView)
    shell._loading = False
    shell._closing = False
    shell._shell_executor = None
    shell._load_gen = 0
    shell._load_job = None
    shell._load_timer = None
    shell._load_stage_fn = None
    shell._load_stage_timer = None
    shell._load_busy_held = False
    shell._pdf_gen = 0
    shell._pdf_job = None
    shell._pdf_timer = None
    shell._pdf_busy_held = False
    shell._busy_depth = 0
    shell._busy_cursor_active = False
    shell._last_max_main_thread_tick_ms = 0.0
    shell._status_label = _FakeWidget("")
    shell._busy_progress = _FakeWidget("")
    shell._busy_progress.setVisible(False)
    shell._demo_case_combo = NS(
        currentData="real_lower",
        findData=lambda _k: 0,
        currentIndex=0,
        blockSignals=lambda _b: None,
        setCurrentIndex=lambda _i: None,
    )
    shell.root_widget = None
    shell.demo_loader = Mock()
    shell._scene_loader = Mock(return_value=scene)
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
    shell.session_adapter = None
    shell.session = NS(
        demo_bundle=bundle,
        demo_mode=True,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False),
        real_fdi_confirmed=46,
        _pose="POSE_A",
        current_real_pose=lambda: shell.session._pose,
        load_real_bundle=lambda b, _s: setattr(shell.session, "demo_bundle", b),
        is_real_case=lambda: True,
        is_clinic_case=lambda: False,
        prepare_draft_report_payload=lambda d: ([], "CID", d / "draft.pdf"),
    )
    return shell, bundle, fake_qt, timers, override_calls, restore_calls


def test_audit_cancel_shell_async_jobs_resets_loading_and_busy_indicator(monkeypatch, tmp_path: Path) -> None:
    from ImplantVNLib.logic import real_sample
    from ImplantVNLib.ui import session_adapter as sa

    shell, bundle, fake_qt, _timers, _ov, restores = _make_async_shell_fixture(monkeypatch, tmp_path)
    started = threading.Event()
    release = threading.Event()

    def _slow_bundle(_key: str):
        started.set()
        release.wait(timeout=5.0)
        return bundle

    monkeypatch.setattr(real_sample, "get_real_bundle", _slow_bundle)
    shell.session.demo_bundle = None

    try:
        shell.open_case_async("real_lower")
        assert started.wait(timeout=3.0)
        assert shell._loading is True
        assert shell.is_busy is True
        assert shell._busy_progress.visible is True
        assert shell._busy_cursor_active is True

        # Simulate mrmlScene.Clear(0) interrupting an in-flight async case load.
        shell._closing = True
        shell._cancel_shell_async_jobs()
        assert shell._loading is False
        assert shell.is_busy is False
        assert shell._busy_progress.visible is False
        assert shell._busy_cursor_active is False
        assert shell._load_timer.active is False
        assert len(restores) == 1

        # After scene_closed(), subsequent open_case_async must NOT be permanently wedged.
        release.set()
        shell._closing = False
        shell.open_case_async("real_lower")
        shell.wait_async(timeout_s=5.0)
        assert shell.is_busy is False
        assert shell.session.demo_bundle is bundle

        # session_adapter._cancel_open_job() must also clear busy indicator and stop timer.
        monkeypatch.setitem(sys.modules, "qt", fake_qt)
        busy_events: List[tuple] = []
        adapter = object.__new__(sa.ShellSessionAdapter)
        adapter._shell = NS(
            _closing=False,
            _loading=False,
            _load_job=None,
            _pdf_job=None,
            root_widget=None,
            _set_busy_indicator=lambda active, msg=None: busy_events.append((bool(active), msg)),
        )
        adapter._open_executor = None
        adapter._open_gen = 0
        adapter._open_job = (Future(), 1, tmp_path / "x.ivnsess.json")
        adapter._open_stage_fn = None
        adapter._open_stage_timer = None
        adapter._open_busy_held = False
        adapter._open_timer = _FakeTimer()
        adapter._open_timer.start()
        adapter._cancel_open_job()
        assert adapter.is_open_busy is False
        assert adapter._open_timer.active is False
        assert busy_events == [(False, None)]
    finally:
        shell.dispose_panels()


@pytest.mark.parametrize("mutation", ["pose", "fdi"])
def test_audit_async_export_pdf_drops_stale_pose_and_fdi(monkeypatch, tmp_path: Path, mutation: str) -> None:
    from ImplantVNLib.logic import shell_logic

    shell, _bundle, _qt, _timers, _ov, _restores = _make_async_shell_fixture(monkeypatch, tmp_path)
    started = threading.Event()
    release = threading.Event()
    render_mock = Mock(side_effect=AssertionError("stale draft PDF must not be rendered"))
    monkeypatch.setattr(shell_logic, "_render_draft_pdf", render_mock)

    def _slow_payload(d: Path):
        started.set()
        assert release.wait(timeout=5.0)
        return ([], "CID", d / "draft.pdf")

    shell.session.prepare_draft_report_payload = _slow_payload
    try:
        assert shell._on_export_pdf() is None
        assert started.wait(timeout=3.0)
        if mutation == "pose":
            shell.session._pose = "POSE_B"
        else:
            shell.session.real_fdi_confirmed = 47
        release.set()
        shell.wait_async(timeout_s=5.0)
        assert shell.is_busy is False
        assert shell._busy_progress.visible is False
        render_mock.assert_not_called()
    finally:
        shell.dispose_panels()


def test_audit_mutual_exclusion_process_events_guard_and_submit_failure(monkeypatch, tmp_path: Path) -> None:
    from ImplantVNLib.logic import real_sample
    from ImplantVNLib.ui import session_adapter as sa

    shell, _bundle, fake_qt, _timers, _ov, _restores = _make_async_shell_fixture(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    try:
        # 1. Shell refuses load / PDF / clinic install when session_adapter.is_open_busy is True.
        shell.session_adapter = NS(is_open_busy=True, _cancel_open_job=Mock(), _open_executor=None)
        shell._on_load_demo(allow_async=True)
        assert shell._load_job is None
        assert shell._on_export_pdf() is None
        assert shell._pdf_job is None
        clinic_bundle = NS(case_key="clinic_lower_" + "a" * 32)
        monkeypatch.setattr("ImplantVNLib.logic.clinic_case_import.validate_clinic_identity", lambda _b: None)
        shell.install_clinic_case(clinic_bundle)
        assert shell._loading is False

        # 2. session_adapter.open_session_async refuses when shell is loading or closing.
        busy_events: List[tuple] = []
        adapter = object.__new__(sa.ShellSessionAdapter)
        adapter._shell = shell
        adapter._open_executor = None
        adapter._open_gen = 0
        adapter._open_job = None
        adapter._open_stage_fn = None
        adapter._open_stage_timer = None
        adapter._open_busy_held = False
        adapter._in_session_open_install = False
        adapter._open_timer = None
        adapter._status = Mock()
        adapter._load_session_and_bundle = Mock(side_effect=AssertionError("must not submit"))
        shell.session_adapter = adapter
        shell._loading = True
        assert adapter.open_session_async(tmp_path / "a.ivnsess.json") is None
        assert adapter._open_executor is None
        shell._loading = False
        shell._closing = True
        assert adapter.open_session_async(tmp_path / "a.ivnsess.json") is None
        assert adapter._open_executor is None
        shell._closing = False

        # 3. Nested scene_closing() + scene_closed() during processEvents() aborts submit cleanly.
        real_set_busy = shell._set_busy_indicator

        def _reentrant_busy(active: bool, message: Optional[str] = None) -> None:
            real_set_busy(active, message)
            if active:
                shell._load_gen += 1
                shell._pdf_gen += 1
                adapter._open_gen += 1

        shell._set_busy_indicator = _reentrant_busy
        monkeypatch.setattr(real_sample, "get_real_bundle", Mock(side_effect=AssertionError("zombie load")))
        shell._start_async_real_load("real_lower")
        assert shell._load_job is None
        assert shell._loading is False
        assert shell._busy_progress.visible is False
        assert shell._on_export_pdf() is None
        assert shell._pdf_job is None
        assert shell._loading is False
        assert adapter.open_session_async(tmp_path / "a.ivnsess.json") is None
        assert adapter.is_open_busy is False
        assert adapter._open_executor is None

        # 4. Executor submit() failure clears busy state and reports BLOCKED.
        shell._set_busy_indicator = real_set_busy
        boom_exec = NS(submit=Mock(side_effect=RuntimeError("executor down")), shutdown=Mock())
        shell._shell_executor = boom_exec
        shell._start_async_real_load("real_lower")
        assert shell._load_job is None
        assert shell._loading is False
        assert shell._busy_progress.visible is False
        assert shell._status_label.text.startswith("BLOCKED:")
        assert shell._on_export_pdf() is None
        assert shell._pdf_job is None
        assert shell._loading is False
        assert shell._status_label.text.startswith("BLOCKED:")

        adapter._open_executor = boom_exec
        adapter._set_busy = busy_events
        assert adapter.open_session_async(tmp_path / "a.ivnsess.json") is None
        assert adapter.is_open_busy is False
        adapter._status.assert_called_once()
        assert str(adapter._status.call_args.args[0]).startswith("BLOCKED:")
    finally:
        shell._shell_executor = None
        if shell.session_adapter is not None and hasattr(shell.session_adapter, "_open_executor"):
            shell.session_adapter._open_executor = None


def test_audit_finalize_loaded_case_skips_chairside_when_closing(monkeypatch, tmp_path: Path) -> None:
    from ImplantVNLib.logic import view_fit

    shell, _bundle, _qt, _timers, _ov, _restores = _make_async_shell_fixture(monkeypatch, tmp_path)
    shell.chairside = NS(reset_scroll=Mock(), prepare_masks=Mock())
    scene = NS(volume_node=object(), mesh_nodes=[])
    monkeypatch.setattr(view_fit, "fit_views", Mock())
    monkeypatch.setattr(shell, "_flush_ui_events", lambda: setattr(shell, "_closing", True))

    shell._finalize_loaded_case("real_lower", scene)
    shell.chairside.reset_scroll.assert_not_called()
    shell.chairside.prepare_masks.assert_not_called()


def test_audit_clicked_wrappers_preserve_blocked_status_and_multi_sleeve_fail_closed() -> None:
    from ImplantVNLib.logic.workflow_gate import WorkflowGateError
    from ImplantVNLib.ui import guide_export_panel as gep

    panel = object.__new__(gep.GuideExportPanel)
    panel._disposed = False
    panel._context = "OLD_CONTEXT"
    panel._preview_inputs = None
    panel._preview_future = None
    panel._preview_dir = None
    panel._package_job = None
    panel._suggestion_job = None
    panel._insertion_job = None
    panel._insertion_error = None
    panel.preview_node = None
    panel.last_preview = None
    panel.drill_panel = None
    panel.preview_button = _FakeWidget()
    panel.export_button = _FakeWidget()
    panel.status = _FakeWidget("")
    panel.step = NS(reset=Mock())
    panel._preview_timer = _FakeTimer()
    panel._clear_sleeve_fit_qc = Mock()
    panel._clear_print_support_qc = Mock()
    panel._clear_extended_qc = Mock()
    panel._cancel_suggestion = Mock()
    panel.cancel_package = Mock()
    panel._reset_insertion = Mock()
    panel._clinician_allowed = lambda: True
    panel._clinic_preview_approved = lambda: False
    panel._export_key = lambda: "NEW_CONTEXT"
    panel._has_multi_sleeve = Mock(side_effect=RuntimeError("boom"))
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
    panel._on_export = Mock(side_effect=WorkflowGateError("Chưa duyệt chuỗi Bước 1..9"))
    panel._on_preview = Mock(side_effect=WorkflowGateError("Khóa CS-2"))

    # Even though real refresh() sees _context != context and clears status, clicked wrappers MUST retain BLOCKED text.
    panel._on_export_clicked()
    assert panel.status.text.startswith("BLOCKED — ")
    panel._context = "OLD_CONTEXT"
    panel._on_preview_clicked()
    assert panel.status.text.startswith("BLOCKED — ")

    # Multi-sleeve exception inside _export_gate_tooltip_and_enabled must fail closed.
    en, tip = panel._export_gate_tooltip_and_enabled(True)
    assert en is False
    assert tip.startswith("BLOCKED — ")


def test_audit_implant_edit_preview_never_writes_draft_pose_on_clinic_case() -> None:
    from ImplantVNLib.ui import implant_edit as ie_mod

    bundle = object()
    session = NS(
        demo_bundle=bundle,
        demo_mode=True,
        draft_implant_pose="ORIGINAL",
        is_clinic_case=lambda: True,
        real_fdi_confirmed=46,
    )
    panel = object.__new__(ie_mod.ImplantEditPanel)
    panel.session = session
    panel._bundle_ref = bundle
    panel._primary_stability_pose_key = None
    panel._clear_autoplan = Mock()
    panel._clear_primary_stability_qc = Mock()
    panel._shell_refresh = Mock()
    panel.refresh = Mock()
    panel.editor = NS(
        preview_only=True,
        current_pose=NS(platform_lps=(1.0, 2.0, 3.0), axis_lps=(0.0, 0.0, -1.0), diameter_mm=4.0, length_mm=10.0),
    )

    panel._on_editor_change()
    assert session.draft_implant_pose == "ORIGINAL"


# ---------------------------------------------------------------------------
# R2 Opus 5.5 audit closure tests (P0-1, P0-2, P1-1, P1-2, P2-2, P3-1/2/4)
# ---------------------------------------------------------------------------
def test_r2_p0_1_default_open_case_is_async_and_no_prefer_async_flag(monkeypatch, tmp_path: Path) -> None:
    from ImplantVNLib.logic import real_sample

    main_shell_src = (ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    dqa_src = (ROOT / "scripts" / "doctor_qa_e2e.py").read_text(encoding="utf-8")
    assert "_prefer_async_open" not in main_shell_src
    assert "_prefer_async_open" not in dqa_src
    for cli_name in ("launch_implantvn_chairside.py", "slicer_demo_capture.py", "slicer_auto_reg_check.py"):
        cli_src = (ROOT / "scripts" / cli_name).read_text(encoding="utf-8")
        assert "async_load=False" in cli_src, cli_name

    # Opus Probe A inverted: default open_case("real_lower") under Qt runs OFF main thread + staged ticks.
    shell, bundle, _qt, _timers, _ov, restores = _make_async_shell_fixture(monkeypatch, tmp_path)
    assert not hasattr(shell, "_prefer_async_open")
    shell.session.demo_bundle = None
    main_tid = threading.get_ident()
    worker_tids: List[int] = []
    started = threading.Event()
    release = threading.Event()
    reset_calls: List[int] = []
    stage_order: List[str] = []

    shell._before_case_change = Mock(side_effect=lambda **_kw: stage_order.append("before"))
    shell._scene_loader = Mock(side_effect=lambda b: (stage_order.append("scene"), NS(volume_node=None, mesh_nodes=[]))[1])
    shell._scene_sync = Mock(side_effect=lambda _s: stage_order.append("sync"))
    shell._reset_slice_orientations_safe = Mock(side_effect=lambda: (reset_calls.append(1), stage_order.append("reset_mpr")))

    def _fake_bundle(_key: str):
        worker_tids.append(threading.get_ident())
        started.set()
        assert release.wait(timeout=5.0)
        return bundle

    monkeypatch.setattr(real_sample, "get_real_bundle", _fake_bundle)
    try:
        shell.open_case("real_lower")
        assert shell._load_job is not None
        assert shell.is_busy is True
        shell.refresh.assert_called()
        assert started.wait(timeout=3.0)
        assert worker_tids[0] != main_tid

        release.set()
        shell.wait_async(timeout_s=5.0)
        assert shell.is_busy is False
        assert shell._load_job is None
        assert shell._load_stage_fn is None
        assert shell.session.demo_bundle is bundle
        assert stage_order == ["before", "scene", "sync", "reset_mpr"]
        assert len(reset_calls) == 1  # P3-2: single MPR orientation reset per load
        assert shell._last_max_main_thread_tick_ms >= 0.0
        assert shell._busy_depth == 0
        assert len(restores) == 1
    finally:
        shell.dispose_panels()


def test_r2_p1_1_sync_session_install_cancels_inflight_async_load(monkeypatch, tmp_path: Path) -> None:
    """Opus Probe B: sync session_adapter.install() cancels in-flight async case load so late bundle cannot win."""
    from ImplantVNLib.logic import real_sample
    from ImplantVNLib.logic.session_state import CADState
    from ImplantVNLib.logic.workflow_gate import WorkflowGate
    from ImplantVNLib.ui import session_adapter as sa

    shell, stale_bundle, fake_qt, _timers, _ov, _restores = _make_async_shell_fixture(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    shell.session.demo_bundle = None
    started = threading.Event()
    release = threading.Event()
    restored_bundle = NS(case_key="real_upper", case_id="RESTORED", is_real=True, data_kind=real_sample.REAL_DATA_KIND)
    restored_state = NS(cad=CADState(), gate=WorkflowGate(pathway="maxilla"), data_kind=real_sample.REAL_DATA_KIND)
    loaded_bundles: List[Any] = []
    shell._scene_loader = Mock(side_effect=lambda b: (loaded_bundles.append(b), NS(volume_node=None, mesh_nodes=[]))[1])

    def _slow_stale(_key: str):
        started.set()
        release.wait(timeout=5.0)
        return stale_bundle

    monkeypatch.setattr(real_sample, "get_real_bundle", _slow_stale)

    adapter = object.__new__(sa.ShellSessionAdapter)
    adapter._shell = shell
    adapter.session = shell.session
    adapter._sync_timer = None
    adapter._reg = None
    adapter._scene_loader = shell._scene_loader
    adapter._scene_sync = shell._scene_sync
    adapter._on_installed = None
    adapter.apply_cad = Mock()
    adapter._open_executor = None
    adapter._open_gen = 0
    adapter._open_job = None
    adapter._open_stage_fn = None
    adapter._open_stage_timer = None
    adapter._open_busy_held = False
    adapter._in_session_open_install = False
    shell.session_adapter = adapter
    monkeypatch.setattr(sa, "restore_shell_session", lambda sess, _st, b, _s: setattr(sess, "demo_bundle", b))

    try:
        shell.open_case("real_lower")
        assert started.wait(timeout=3.0)
        gen_before = shell._load_gen
        assert shell.is_busy is True

        adapter.install(restored_state, restored_bundle)
        assert shell._load_gen > gen_before
        assert shell._load_job is None
        assert shell._load_stage_fn is None
        assert shell.session.demo_bundle is restored_bundle

        # Release the stale worker and drain any queued callbacks: restored session MUST remain intact.
        release.set()
        shell.wait_async(timeout_s=5.0)
        assert shell.session.demo_bundle is restored_bundle
        assert loaded_bundles == [restored_bundle]
        assert shell._busy_depth == 0
        assert shell._busy_progress.visible is False
    finally:
        shell.dispose_panels()


def test_r2_p0_2_session_panel_shared_finish_open_and_busy_guards(monkeypatch, tmp_path: Path) -> None:
    from ImplantVNLib.logic.session_state import SessionStateError
    from ImplantVNLib.ui import session_panel as sp

    fake_qt = NS(QTimer=_FakeTimer, QFileDialog=NS(getOpenFileName=lambda *_a: str(tmp_path / "demo.ivnsess.json")))
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    busy_flag = {"val": True}
    statuses: List[str] = []
    async_calls: List[Path] = []
    panel = object.__new__(sp.SessionPanel)
    panel.widget = _FakeWidget()
    panel._is_busy = lambda: busy_flag["val"]
    panel._open_async = lambda p: async_calls.append(Path(p))
    panel._status = lambda m: statuses.append(str(m))
    panel._default_dialog_dir = lambda: str(tmp_path)
    panel._stack = NS(can_undo=False, can_redo=False)
    panel._can_edit = lambda: True
    panel.is_bound_to_live = lambda: True
    panel._pending_recovery = None
    panel._autosave_manager = None
    panel._autosave_case_key = None
    panel._last_checkpoint_utc = None
    panel._last_checkpoint_sha256 = None
    panel._last_autosave_error = None
    panel._autosave_status_label = None
    panel._recovery_banner = None
    panel._buttons = {k: _FakeWidget() for k in ("save", "open", "undo", "redo", "autosave_now")}

    # Busy refuses open(), open_path(), _file_dialog(False), and disables open/save buttons.
    with pytest.raises(SessionStateError):
        panel.open(tmp_path / "demo.ivnsess.json")
    assert panel.open_path(tmp_path / "demo.ivnsess.json") is None
    assert async_calls == []
    panel._file_dialog(False)
    assert async_calls == []
    panel.refresh()
    assert panel._buttons["open"].enabled is False
    assert panel._buttons["save"].enabled is False

    # When idle under Qt, _file_dialog(False) delegates through open_path() -> open_async().
    busy_flag["val"] = False
    panel.refresh()
    assert panel._buttons["open"].enabled is True
    panel._file_dialog(False)
    assert async_calls == [tmp_path / "demo.ivnsess.json"]


def test_r2_p3_4_busy_indicator_ref_counted_and_force_reset(monkeypatch, tmp_path: Path) -> None:
    shell, _bundle, _qt, _timers, overrides, restores = _make_async_shell_fixture(monkeypatch, tmp_path)
    try:
        shell._set_busy_indicator(True, "outer")
        assert shell._busy_depth == 1
        assert shell._busy_progress.visible is True
        assert len(overrides) == 1
        shell._set_busy_indicator(True, "inner")
        assert shell._busy_depth == 2
        assert shell._status_label.text == "inner"
        assert len(overrides) == 1  # no nested overrideCursor push
        shell._set_busy_indicator(False)
        assert shell._busy_depth == 1
        assert shell._busy_progress.visible is True
        assert len(restores) == 0  # inner release MUST NOT clear outer busy bar
        shell._set_busy_indicator(False)
        assert shell._busy_depth == 0
        assert shell._busy_progress.visible is False
        assert len(restores) == 1

        # force_reset=True clears nested depth cleanly (Clear(0) / scene_closing).
        shell._set_busy_indicator(True, "a")
        shell._set_busy_indicator(True, "b")
        shell._set_busy_indicator(False, force_reset=True)
        assert shell._busy_depth == 0
        assert shell._busy_progress.visible is False
        assert shell._busy_cursor_active is False
        assert len(restores) == 2
    finally:
        shell.dispose_panels()


def test_r2_p1_2_and_p2_2_doctor_qa_honest_progress_and_max_tick() -> None:
    dqa_src = (ROOT / "scripts" / "doctor_qa_e2e.py").read_text(encoding="utf-8")
    assert "verdict_label" not in dqa_src
    assert "FREEZE_THRESHOLD_MS = 3000.0" in dqa_src
    assert 'getattr(shell.session_panel, "open_path", None)' in dqa_src
    assert "main_thread_sync_block_ms=max(sync_ms, max_tick_ms)" in dqa_src

    try:
        import doctor_qa_e2e as dqa
    except ModuleNotFoundError:
        return  # host .venv / PythonSlicer executes full runtime assertions below

    assert dqa.FREEZE_THRESHOLD_MS == 3000.0
    runner = object.__new__(dqa._InSlicerDoctorQARunner)
    runner._active_persona = "persona_a"
    runner._active_case = "real_lower"
    runner._scan_error_log_delta = Mock()
    shell = NS(
        _busy_progress=_FakeWidget(""),
        _status_label=_FakeWidget("Sẵn sàng"),
        _last_max_main_thread_tick_ms=0.0,
        implant_edit_panel=NS(verdict_label=_FakeWidget("Đang tính toán..."), autoplan_label=_FakeWidget("")),
    )
    shell._busy_progress.setVisible(False)
    runner.cw = NS(shell=shell)

    # P2-2: verdict_label alone MUST NOT count as an active progress indicator.
    assert runner._has_progress_indicator() is False
    shell._busy_progress.setVisible(True)
    assert runner._has_progress_indicator() is True

    # P1-2: _run_timed records max(sync_ms, _last_max_main_thread_tick_ms).
    recorded: List[dict] = []
    runner.freeze = NS(record=lambda **kw: recorded.append(kw))
    runner._run_timed(
        "persona_a.real_lower.test_tick",
        lambda: "ok",
        wait_fn=lambda: setattr(shell, "_last_max_main_thread_tick_ms", 3500.0),
    )
    assert len(recorded) == 1
    assert recorded[0]["main_thread_sync_block_ms"] >= 3500.0
