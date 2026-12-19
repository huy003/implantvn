"""Tests for DoD #7 UI wiring: rolling SHA-256 autosave & recovery diff panel (S3-WIRE-2).

Uses fixture-scoped ``monkeypatch.setitem(sys.modules, ...)`` so zero fake Qt/Slicer
modules leak into sibling test files such as ``tests/test_v2_222_doctor_qa_e2e.py``.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_EXT = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(REPO_ROOT), str(SLICER_EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn  # noqa: E402
from ivn import mesh_io, session_autosave as sa  # noqa: E402
from ivn.geom import phantom  # noqa: E402
from ivn.phi_f06_guard import has_explicit_phi_text  # noqa: E402
import ImplantVNLib  # noqa: E402
from ImplantVNLib.logic import demo_bundle_io  # noqa: E402
from ImplantVNLib.logic.clinic_case_import import import_clinic_case  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.real_sample import (  # noqa: E402
    REAL_DATA_KIND,
    attach_segmentation,
    load_real_bundle,
    real_bundle_dir,
)
from ImplantVNLib.logic.real_segmentation import load_segmentation  # noqa: E402
from ImplantVNLib.logic.session_state import (  # noqa: E402
    CADState,
    SessionState,
    SessionStateError,
    _encode,
    load_session,
)
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError  # noqa: E402

ACTOR = "BAC-SI-WIRE2-TEST"
_UI_MODS: Dict[str, Any] = {}


@pytest.fixture(scope="module", autouse=True)
def _isolate_ui_sys_modules():
    """Keep ImplantVNLib.ui and any qt/slicer/vtk imports strictly scoped to this test module."""
    prior_keys = set(sys.modules)
    from ImplantVNLib.ui import session_adapter as sadapt
    from ImplantVNLib.ui import session_panel as spanel

    _UI_MODS["sadapt"] = sadapt
    _UI_MODS["spanel"] = spanel
    try:
        yield
    finally:
        _UI_MODS.clear()
        for name in list(sys.modules):
            if name in prior_keys:
                continue
            if name in ("qt", "slicer", "vtk") or name.startswith("ImplantVNLib.ui"):
                sys.modules.pop(name, None)
        if "ImplantVNLib.ui" not in prior_keys and hasattr(ImplantVNLib, "ui"):
            delattr(ImplantVNLib, "ui")


def _canonical_sha(payload: Dict[str, Any]) -> str:
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _find_real_bundle(key: str) -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir) / key)
    candidates.append(real_bundle_dir(key))
    candidates.append(REPO_ROOT.parents[1] / "implantvn" / "outputs" / "demo_bundles" / key)
    for cand in candidates:
        if (cand / "manifest.json").is_file() and (cand / "seg.npz").is_file():
            return cand
    return None


def _approve_up_to(gate: WorkflowGate, step_idx: int, actor: str = ACTOR) -> None:
    for idx in range(1, step_idx + 1):
        gate.approve_step(idx, actor=actor)


# ---------------------------------------------------------------------------
# PythonQt-accurate fake Qt harness (properties instead of getter methods!)
# ---------------------------------------------------------------------------


class _FakeSignal:
    def __init__(self) -> None:
        self._callbacks: List[Callable[..., Any]] = []

    def connect(self, cb: Callable[..., Any]) -> None:
        self._callbacks.append(cb)

    def emit(self, *args: Any) -> None:
        for cb in list(self._callbacks):
            cb(*args)


class _FakeLayout:
    def __init__(self, parent: Any = None) -> None:
        self.items: List[Any] = []
        self.margins: Any = None
        self.spacing: int = 0
        if parent is not None:
            parent._layout = self

    def setContentsMargins(self, *args: int) -> None:
        self.margins = args

    def setSpacing(self, spacing: int) -> None:
        self.spacing = spacing

    def addWidget(self, w: Any) -> None:
        self.items.append(w)

    def insertWidget(self, index: int, w: Any) -> None:
        self.items.insert(index, w)

    def addLayout(self, lay: Any) -> None:
        self.items.append(lay)


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self._text = str(text)
        self._visible = True
        self._enabled = True
        self._layout: Optional[_FakeLayout] = None
        self.word_wrap = False
        self.size_policy: Any = None
        self.object_name = ""
        self.stylesheet = ""
        self.tooltip = ""
        self.clicked = _FakeSignal()

    @property
    def text(self) -> str:
        return self._text

    @property
    def visible(self) -> bool:
        return self._visible

    @property
    def enabled(self) -> bool:
        return self._enabled

    def layout(self) -> Optional[_FakeLayout]:
        return self._layout

    def setText(self, val: str) -> None:
        self._text = str(val)

    def setVisible(self, val: bool) -> None:
        self._visible = bool(val)

    def setEnabled(self, val: bool) -> None:
        self._enabled = bool(val)

    def setWordWrap(self, val: bool) -> None:
        self.word_wrap = bool(val)

    def setSizePolicy(self, h: Any, v: Any) -> None:
        self.size_policy = (h, v)

    def setObjectName(self, name: str) -> None:
        self.object_name = name

    def setStyleSheet(self, qss: str) -> None:
        self.stylesheet = qss

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def click(self) -> None:
        if self._enabled:
            self.clicked.emit(False)


class _FakeTimer:
    def __init__(self, _parent: Any = None) -> None:
        self.timeout = _FakeSignal()
        self.single_shot = False
        self.interval = 0
        self.active = False

    def setSingleShot(self, val: bool) -> None:
        self.single_shot = bool(val)

    def setInterval(self, ms: int) -> None:
        self.interval = int(ms)

    def start(self, ms: Optional[int] = None) -> None:
        if ms is not None:
            self.interval = int(ms)
        self.active = True

    def stop(self) -> None:
        self.active = False

    def isActive(self) -> bool:
        return self.active


def _make_fake_qt(msg_box_response: int = 65536) -> Any:
    recorded_dialogs: List[Dict[str, Any]] = []

    def _question(parent: Any, title: str, text: str, buttons: int, default_btn: int) -> int:
        recorded_dialogs.append(
            {
                "parent": parent,
                "title": title,
                "text": text,
                "buttons": buttons,
                "default_btn": default_btn,
            }
        )
        return msg_box_response

    msg_box = SimpleNamespace(Yes=16384, No=65536, question=_question, calls=recorded_dialogs)
    return SimpleNamespace(
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
        QTimer=_FakeTimer,
        QSizePolicy=SimpleNamespace(Ignored=7, Expanding=7, Preferred=5),
        QMessageBox=msg_box,
        QFileDialog=SimpleNamespace(getSaveFileName=lambda *a: "", getOpenFileName=lambda *a: ""),
    )


def _phantom_bundle(case_id: str = "IVN-DEMO-R46-001", case_key: str = "r46", pathway: str = "mandible") -> Any:
    return SimpleNamespace(
        case_id=case_id,
        case_key=case_key,
        site_fdi=46 if pathway == "mandible" else 16,
        pathway=pathway,
        data_kind="SYNTHETIC_PHANTOM",
        is_real=False,
        meshes=(),
        selected_implant=EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none"),
    )


def _make_rig(
    tmp_path: Path,
    *,
    autosave_dir: Optional[Path] = None,
    confirm_recovery: Optional[Callable[[str, str], bool]] = None,
    bundle: Optional[Any] = None,
    actor: str = ACTOR,
    attach_qt: bool = False,
) -> SimpleNamespace:
    bdir = tmp_path / "case" / "bundles" / "r46"
    bdir.mkdir(parents=True, exist_ok=True)
    manifest = bdir / "manifest.json"
    if not manifest.exists():
        manifest.write_text('{"sha256":{}}', encoding="utf-8")
    save_path = tmp_path / "case" / "case.ivnsess.json"
    active_bundle = _phantom_bundle() if bundle is None else bundle
    session = ShellSession(pathway=active_bundle.pathway)
    session.load_demo_bundle(active_bundle)
    state_holder = {"actor": actor}
    statuses: List[str] = []
    before_calls: List[bool] = []
    reg_stub = SimpleNamespace(
        _bundle=None,
        _mesh_index=0,
        _preview_pose=None,
        _auto_pose=None,
        _auto_done_for=None,
        _updating=False,
        _markup_nodes=[],
        _timer=SimpleNamespace(stop=lambda: None, pending=False, isActive=lambda: False),
        refresh=lambda: None,
        clear_scene=lambda: None,
        widget=_FakeWidget(),
    )
    session.registration_panel = reg_stub
    fake_shell = SimpleNamespace(
        canal_panel=None,
        sinus_panel=None,
        guide_export_panel=None,
        implant_edit_panel=None,
        _before_case_change=lambda opening_clinic=False: before_calls.append(opening_clinic),
    )

    def _refresh() -> None:
        return None

    adapter = _UI_MODS["sadapt"].ShellSessionAdapter(
        session,
        editor_provider=lambda: None,
        window_step_provider=lambda: None,
        actor_provider=lambda: state_holder["actor"],
        status=statuses.append,
        refresh=_refresh,
        scene_loader=None,
        bundle_dir_provider=lambda _b: bdir,
        autosave_dir=autosave_dir,
        confirm_recovery=confirm_recovery,
    )
    adapter._shell = fake_shell
    adapter._reg = reg_stub
    adapter._sync_timer = SimpleNamespace(stop=lambda: None, start=lambda _ms: None, isActive=lambda: False)
    if attach_qt:
        root_layout = _FakeLayout()
        adapter.panel.attach(root_layout)
    adapter.bind_case()
    return SimpleNamespace(
        session=session,
        adapter=adapter,
        panel=adapter.panel,
        bundle=active_bundle,
        bundle_dir=bdir,
        save_path=save_path,
        statuses=statuses,
        before_calls=before_calls,
        reg=reg_stub,
        actor_box=state_holder,
    )


# ---------------------------------------------------------------------------
# 1. Hygiene, Py3.9 AST & worktree import provenance
# ---------------------------------------------------------------------------


def test_worktree_imports_py39_ast_clean_and_no_bare_except() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(REPO_ROOT)

    for rel in (
        "slicer/ImplantVN/ImplantVNLib/ui/session_panel.py",
        "slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py",
        "tests/test_s3_wire_2_autosave_recovery_ui.py",
    ):
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {rel}:{node.lineno}"
            if isinstance(node, ast.Attribute) and node.attr == "UTC":
                assert not (isinstance(node.value, ast.Name) and node.value.id == "datetime")


def test_fake_qt_sys_modules_stay_scoped_and_374px_wrap_safe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    rig = _make_rig(tmp_path, autosave_dir=tmp_path / "auto", attach_qt=True)
    panel = rig.panel
    # Verify wrap-safe flags across recovery banner & autosave status label.
    for lbl in (
        panel._autosave_status_label,
        panel._recovery_meta_label,
        panel._recovery_diff_label,
        panel._recovery_warning_label,
    ):
        assert lbl.word_wrap is True
        assert lbl.size_policy == (7, 5)
    # _clinic_save inserted at index 0 of _button_row alongside save/open/autosave_now.
    assert panel._button_row.items[0] is panel._clinic_save
    for key in ("save", "open", "autosave_now", "undo", "redo"):
        assert key in panel._buttons
    assert panel._recovery_banner.visible is False


# ---------------------------------------------------------------------------
# 2. Rolling SHA-256 checkpointing, periodic timer, save/unbind semantics
# ---------------------------------------------------------------------------


def test_rolling_checkpoints_undo_redo_timer_and_save_clears_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    auto_root = tmp_path / "autosave"
    rig = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True)
    panel = rig.panel
    p0 = rig.bundle.selected_implant
    assert panel._autosave_timer.active is True

    # Empty fields in guide_ui_options & empty strings in multi_implant_drafts must serialize cleanly!
    p1 = EditPose((11.5, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    guide_opts = {
        "decimate": True,
        "hugging": False,
        "insertion_mode": 0,
        "direction_lps": None,
        "opening_side": 0,
        "margins_mm": (1.0, 2.0),
        "fields": {"eps": "0.001", "spacing": "", "offset": ""},
    }
    panel.record_edit(
        CADState(
            implant_pose=p1,
            multi_implant_drafts=((46, p1, "", ""),),
            guide_ui_options=guide_opts,
        )
    )
    first_sha = panel.last_checkpoint_sha256
    assert isinstance(first_sha, str) and len(first_sha) == 64
    assert "SHA-256" in panel._autosave_status_label.text
    assert panel._autosave_status_label.text.endswith("Chưa lưu chính thức")

    # Undo & redo rotate rolling slots 0, 1, 2.
    panel.undo()
    second_sha = panel.last_checkpoint_sha256
    assert second_sha != first_sha
    panel.redo()
    third_sha = panel.last_checkpoint_sha256
    mgr = sa.SessionAutosaveManager(auto_root / rig.bundle.case_id)
    assert mgr.read_slot(0).payload_sha256 == third_sha
    assert mgr.read_slot(1).payload_sha256 == second_sha
    assert mgr.read_slot(2).payload_sha256 == first_sha
    assert mgr.has_unrecovered_crash(rig.bundle.case_id) is True

    # Periodic timer fires cleanly when dirty.
    panel._autosave_timer.timeout.emit()
    assert mgr.read_slot(0).payload_sha256 == third_sha

    # Explicit save clears dirty flag & prevents false crash banner on reopen.
    panel.save(rig.save_path)
    assert panel.has_unsaved_changes is False
    assert mgr.has_unrecovered_crash(rig.bundle.case_id) is False

    # Clean shutdown when clean leaves sentinel clean.
    panel.mark_clean_shutdown()
    assert mgr.has_unrecovered_crash(rig.bundle.case_id) is False
    assert panel.pending_recovery is None
    assert p0 != p1


def test_case_isolation_and_symlink_autosave_dir_fails_closed(tmp_path: Path) -> None:
    auto_root = tmp_path / "autosave"
    b1 = _phantom_bundle("IVN-CASE-ALPHA", "r46", "mandible")
    b2 = _phantom_bundle("IVN-CASE-BETA", "r16", "maxilla")
    rig1 = _make_rig(tmp_path / "c1", autosave_dir=auto_root, bundle=b1)
    rig2 = _make_rig(tmp_path / "c2", autosave_dir=auto_root, bundle=b2)

    p1 = EditPose((12.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    rig1.panel.record_edit(CADState(implant_pose=p1))
    # 4 edits on case 2 must NEVER evict case 1's isolated rolling ring.
    for dx in (1.0, 2.0, 3.0, 4.0):
        px = EditPose((10.0 + dx, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
        rig2.panel.record_edit(CADState(implant_pose=px))

    m1 = sa.SessionAutosaveManager(auto_root / "IVN-CASE-ALPHA")
    m2 = sa.SessionAutosaveManager(auto_root / "IVN-CASE-BETA")
    assert m1.read_slot(0).case_key == "IVN-CASE-ALPHA"
    assert m2.read_slot(0).case_key == "IVN-CASE-BETA"

    # Symlinked autosave root must fail closed without breaking record_edit or leaking path.
    real_dir = tmp_path / "real_target"
    real_dir.mkdir()
    link_dir = tmp_path / "bad_link"
    try:
        link_dir.symlink_to(real_dir, target_is_directory=True)
    except OSError:
        pytest.skip("OS disallows symlink creation")
    rig_sym = _make_rig(tmp_path / "csym", autosave_dir=link_dir)
    rig_sym.panel.record_edit(CADState(implant_pose=p1))
    assert rig_sym.panel.last_checkpoint_sha256 is None
    assert rig_sym.panel.current_cad.implant_pose == p1
    assert str(real_dir) not in rig_sym.panel._status_text_and_qss()[0]


# ---------------------------------------------------------------------------
# 3. Crash recovery banner, diff preview, fallback, v1->v2, unreviewed protection
# ---------------------------------------------------------------------------


def test_crash_detection_diff_preview_confirmation_and_cs2_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _make_fake_qt(msg_box_response=65536)  # Default QMessageBox -> No
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    auto_root = tmp_path / "autosave"

    # Session A: approve Steps 1..8 (approved_plan == approved!), edit pose & save a crash snapshot.
    rig_a = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True)
    _approve_up_to(rig_a.session.gate, 8)
    moved_pose = EditPose((12.5, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    rig_a.panel.record_edit(
        CADState(
            implant_pose=moved_pose,
            guide_ui_options={
                "decimate": True,
                "hugging": False,
                "insertion_mode": 0,
                "direction_lps": None,
                "opening_side": 0,
                "margins_mm": (1.5, 2.0),
                "fields": {"eps": "0.001", "spacing": "0.35"},
            },
        )
    )
    snap_sha = rig_a.panel.last_checkpoint_sha256
    assert snap_sha is not None
    # Simulate crash: unbind WITHOUT calling mark_clean_shutdown()!
    rig_a.panel.unbind()

    # Session B: reopen case -> banner appears with verified SHA-256 & Vietnamese diff preview!
    monkeypatch.setattr(demo_bundle_io, "load_bundle", lambda _root: rig_a.bundle)
    rig_b = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True)
    panel_b = rig_b.panel
    assert panel_b.pending_recovery is not None
    assert panel_b._recovery_banner.visible is True
    assert "SHA-256 đã xác minh" in panel_b._recovery_meta_label.text
    assert snap_sha[:8] in panel_b._recovery_meta_label.text
    assert snap_sha[-8:] in panel_b._recovery_meta_label.text
    assert panel_b.pending_recovery.sha256_short in panel_b._recovery_meta_label.text
    assert "CS-2" in panel_b._recovery_meta_label.text
    assert "Dịch chuyển implant" in panel_b._recovery_diff_label.text
    assert "2.50 mm" in panel_b._recovery_diff_label.text
    assert "máng hướng dẫn" in panel_b._recovery_diff_label.text
    confirm_msg = panel_b._build_restore_confirm_message(panel_b.pending_recovery, has_live_edits=True)
    for label_text in (
        panel_b._recovery_meta_label.text,
        panel_b._recovery_diff_label.text,
        panel_b._autosave_status_label.text,
        confirm_msg,
    ):
        assert not has_explicit_phi_text(label_text), f"False-positive PHI match in {label_text!r}"

    # Default QMessageBox -> No MUST leave live state & banner untouched and default button MUST be No.
    panel_b._recovery_restore_btn.click()
    assert fake_qt.QMessageBox.calls[-1]["default_btn"] == fake_qt.QMessageBox.No
    assert panel_b.pending_recovery is not None
    assert panel_b.current_cad.implant_pose == rig_b.bundle.selected_implant

    # Making live edits while recovery banner is visible MUST NOT rotate/evict crash slot & warns clinician!
    live_pose = EditPose((9.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    panel_b.record_edit(CADState(implant_pose=live_pose))
    mgr = sa.SessionAutosaveManager(auto_root / rig_b.bundle.case_id)
    assert mgr.read_slot(0).payload_sha256 == snap_sha  # NOT overwritten!
    assert panel_b._recovery_warning_label.visible is True
    assert "chỉnh sửa chưa lưu" in panel_b._recovery_warning_label.text

    # AI actor MUST be blocked before install!
    rig_b.actor_box["actor"] = "claude-agent"
    panel_b._confirm_recovery = lambda _t, _m: True
    with pytest.raises(WorkflowGateError):
        panel_b.restore_pending_recovery(confirmed=False)
    assert panel_b.pending_recovery is not None
    assert panel_b.current_cad.implant_pose == live_pose

    # Explicit human confirmation restores verified pose, preserves _auto_done_for, resets CS-2!
    rig_b.actor_box["actor"] = ACTOR
    restored = panel_b.restore_pending_recovery(confirmed=False)
    assert panel_b.pending_recovery is None
    assert panel_b._recovery_banner.visible is False
    assert rig_b.reg._auto_done_for is rig_b.bundle
    assert rig_b.before_calls == [False]
    assert restored.cad.implant_pose == moved_pose
    assert restored.cad.user_edited is True
    assert restored.cad.requires_doctor_confirmation is True
    assert rig_b.session.gate.graph.a["approved_plan"].state != "approved"
    assert rig_b.session.gate.can_export_report() is False
    assert rig_b.session._decision_inputs is None
    assert rig_b.session.real_decision_pose is None
    assert panel_b.has_unsaved_changes is True
    # Restored state can still be saved & reloaded via session_state!
    panel_b.save(rig_b.save_path)
    reloaded = load_session(rig_b.save_path)
    assert reloaded.cad.implant_pose == moved_pose
    assert reloaded.gate.can_export_report() is False


def test_corrupt_slot0_falls_back_to_intact_slot1_and_toctou_blocks_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    auto_root = tmp_path / "autosave"
    rig_a = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True)
    p1 = EditPose((11.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    p2 = EditPose((13.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    rig_a.panel.record_edit(CADState(implant_pose=p1))
    slot1_sha = rig_a.panel.last_checkpoint_sha256
    rig_a.panel.record_edit(CADState(implant_pose=p2))
    # Corrupt slot 0 on disk!
    s0 = auto_root / rig_a.bundle.case_id / "autosave_0.ivnsess.json"
    s0.write_text("{corrupt-json", encoding="utf-8")
    rig_a.panel.unbind()

    rig_b = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True, confirm_recovery=lambda _t, _m: True)
    rec = rig_b.panel.pending_recovery
    assert rec is not None
    assert rec.used_fallback_slot is True
    assert rec.snapshot.slot_index == 1
    assert rec.snapshot.payload_sha256 == slot1_sha
    assert "Slot khôi phục: #1" in rig_b.panel._recovery_meta_label.text

    # TOCTOU: tamper slot 1 AFTER banner detection -> restore MUST fail closed!
    s1 = auto_root / rig_a.bundle.case_id / "autosave_1.ivnsess.json"
    raw1 = json.loads(s1.read_text(encoding="utf-8"))
    raw1["payload"]["cad"]["implant_pose"]["platform_lps"][0] = 99.0
    s1.write_text(json.dumps(raw1), encoding="utf-8")
    with pytest.raises((sa.SessionIntegrityError, SessionStateError)):
        rig_b.panel.restore_pending_recovery(confirmed=False)


def test_discard_requires_confirmation_and_suppresses_next_crash_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    auto_root = tmp_path / "autosave"
    rig_a = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True)
    p1 = EditPose((11.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    rig_a.panel.record_edit(CADState(implant_pose=p1))
    rig_a.panel.unbind()

    answers = iter([False, True])
    rig_b = _make_rig(
        tmp_path,
        autosave_dir=auto_root,
        attach_qt=True,
        confirm_recovery=lambda _t, _m: next(answers),
    )
    assert rig_b.panel.pending_recovery is not None
    # First click declined -> stays visible.
    rig_b.panel._recovery_discard_btn.click()
    assert rig_b.panel.pending_recovery is not None
    assert rig_b.panel._recovery_banner.visible is True
    # Second click confirmed -> hides banner and clears crash flag.
    rig_b.panel._recovery_discard_btn.click()
    assert rig_b.panel.pending_recovery is None
    assert rig_b.panel._recovery_banner.visible is False

    rig_c = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True)
    assert rig_c.panel.pending_recovery is None
    assert rig_c.panel._recovery_banner.visible is False


def test_approved_zero_diff_and_patient_mode_reset_cs2_and_v1_migrates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    auto_root = tmp_path / "autosave"
    rig = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True, confirm_recovery=lambda _t, _m: True)
    _approve_up_to(rig.session.gate, 8)
    bdir = rig.bundle_dir
    manifest_sha = hashlib.sha256((bdir / "manifest.json").read_bytes()).hexdigest()
    pose = rig.bundle.selected_implant
    v2_state = SessionState(
        rig.bundle.case_id,
        "SYNTHETIC_PHANTOM",
        "bundle",
        rig.session.gate,
        CADState(implant_pose=pose),
        current_step=8,
        site_fdi=46,
        bundle_manifest_sha256=manifest_sha,
        workflow_mode="patient_consultation",
    )
    v2_payload = _UI_MODS["spanel"]._sanitize_payload_for_autosave(_encode(v2_state))
    # Downgrade to valid legacy v1 payload with content_sha256.
    v1_payload = copy.deepcopy(v2_payload)
    v1_payload["version"] = 1
    v1_payload.pop("workflow_mode")
    for k in ("draft_implant_pose", "multi_implant_drafts", "sinus_points_lps", "guide_ui_options"):
        v1_payload["cad"].pop(k)
    v1_payload["content_sha256"] = _canonical_sha(v1_payload)

    mgr = sa.SessionAutosaveManager(auto_root / rig.bundle.case_id)
    mgr.save_snapshot(rig.bundle.case_id, v1_payload, payload_schema_version=1)

    rec = rig.panel.check_for_recovery(notify=True)
    assert rec is not None
    assert rec.migrated_from_version == 1
    assert "v1 → v2" in rig.panel._recovery_meta_label.text

    restored = rig.panel.restore_pending_recovery(confirmed=False)
    assert restored.workflow_mode == "audit"
    assert restored.cad.user_edited is True
    assert restored.cad.requires_doctor_confirmation is True
    assert restored.gate.graph.a["approved_plan"].state != "approved"
    assert restored.gate.can_export_report() is False
    assert rig.session.real_decision_pose is None
    assert rig.session._decision_inputs is None

    # Tampered v1 content_sha256 inside freshly re-enveloped snapshot MUST fail closed!
    bad_v1 = copy.deepcopy(v1_payload)
    bad_v1["cad"]["implant_pose"]["platform_lps"][0] += 5.0
    mgr.save_snapshot(rig.bundle.case_id, bad_v1, payload_schema_version=1)
    assert rig.panel.check_for_recovery(notify=False) is not None
    with pytest.raises(SessionStateError):
        rig.panel.restore_pending_recovery(confirmed=True)


def test_patient_consultation_readonly_blocks_recovery_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    auto_root = tmp_path / "autosave"
    rig_a = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True)
    p1 = EditPose((12.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    rig_a.panel.record_edit(CADState(implant_pose=p1))
    rig_a.panel.unbind()

    rig_b = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True, confirm_recovery=lambda _t, _m: True)
    _approve_up_to(rig_b.session.gate, 8)
    rig_b.session.switch_mode("patient_consultation")
    rig_b.panel.refresh()
    assert rig_b.panel._recovery_restore_btn.enabled is False
    assert rig_b.panel._recovery_discard_btn.enabled is False
    assert rig_b.panel._buttons["autosave_now"].enabled is False
    with pytest.raises(SessionStateError):
        rig_b.panel.restore_pending_recovery(confirmed=True)
    with pytest.raises(SessionStateError):
        rig_b.panel.discard_pending_recovery(confirmed=True)


# ---------------------------------------------------------------------------
# 4. Zero-PHI clinic case & real_lower/real_upper sample roundtrip
# ---------------------------------------------------------------------------


def test_clinic_case_autosave_zero_phi_and_intake_lock_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "clinic-store"))
    src = tmp_path / "private-source-name"
    phantom.write_phantom(src, spacing=(1.5, 2.0, 2.5), noise_sd=0.0)
    ios = src / "private-source-name.ply"
    mesh_io.write_mesh(
        ios,
        np.array([[0.0, 0.0, 0.0], [32.0, 0.0, 0.0], [0.0, 24.0, 0.0], [0.0, 0.0, 12.0]]),
        np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]),
    )
    bundle = import_clinic_case(src, ios, "upper", 16)
    auto_root = tmp_path / "autosave"
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    session = ShellSession()
    session.load_real_bundle(bundle)
    session.gate.record_placement_edit("registration", "synthetic-secret", note="private-note-secret")
    session.gate.set_intake_blocked(["private-note-secret", str(bundle.out_dir)])
    reg_stub = SimpleNamespace(
        _bundle=None, _mesh_index=0, _preview_pose=None, _auto_pose=None,
        _auto_done_for=None, _updating=False, _markup_nodes=[],
        _timer=SimpleNamespace(stop=lambda: None, pending=False, isActive=lambda: False),
        refresh=lambda: None, clear_scene=lambda: None, widget=_FakeWidget(),
    )
    session.registration_panel = reg_stub
    adapter = _UI_MODS["sadapt"].ShellSessionAdapter(
        session,
        editor_provider=lambda: None,
        window_step_provider=lambda: None,
        actor_provider=lambda: ACTOR,
        status=lambda _m: None,
        refresh=lambda: None,
        autosave_dir=auto_root,
        confirm_recovery=lambda _t, _m: True,
    )
    adapter._shell = SimpleNamespace(
        canal_panel=None, sinus_panel=None, guide_export_panel=None,
        implant_edit_panel=None, _before_case_change=lambda opening_clinic=False: None,
    )
    adapter._reg = reg_stub
    adapter._sync_timer = SimpleNamespace(stop=lambda: None, start=lambda _ms: None, isActive=lambda: False)
    adapter.panel.attach(_FakeLayout())
    adapter.bind_case()

    snap = adapter.panel.checkpoint_autosave(force=True)
    assert snap is not None
    raw_disk = snap.path.read_text(encoding="utf-8")
    sentinel_disk = (auto_root / bundle.case_key / sa.SENTINEL_FILENAME).read_text(encoding="utf-8")
    for secret in ("synthetic-secret", "private-source-name", "private-note-secret", str(bundle.out_dir)):
        assert secret not in raw_disk
        assert secret not in sentinel_disk
        assert secret not in adapter.panel._autosave_status_label.text

    # Reopen -> detect -> restore preserves intake block lock!
    adapter.panel.unbind()
    session2 = ShellSession()
    session2.load_real_bundle(bundle)
    session2.registration_panel = reg_stub
    adapter2 = _UI_MODS["sadapt"].ShellSessionAdapter(
        session2,
        editor_provider=lambda: None,
        window_step_provider=lambda: None,
        actor_provider=lambda: ACTOR,
        status=lambda _m: None,
        refresh=lambda: None,
        autosave_dir=auto_root,
        confirm_recovery=lambda _t, _m: True,
    )
    adapter2._shell = adapter._shell
    adapter2._reg = reg_stub
    adapter2._sync_timer = adapter._sync_timer
    adapter2.panel.attach(_FakeLayout())
    adapter2.bind_case()
    assert adapter2.panel.pending_recovery is not None
    assert not has_explicit_phi_text(adapter2.panel._recovery_meta_label.text)
    assert not has_explicit_phi_text(adapter2.panel._recovery_diff_label.text)
    restored = adapter2.panel.restore_pending_recovery(confirmed=False)
    assert restored.gate.is_intake_blocked is True
    assert session2.gate.is_intake_blocked is True
    assert session2.real_decision_pose is None
    assert reg_stub._auto_done_for is not None

    # Free-text person name with spaces in gate log must fail closed without writing any new slot.
    auto_phi = tmp_path / "autosave_phi"
    session3 = ShellSession()
    session3.load_real_bundle(bundle)
    session3.gate.record_placement_edit("registration", "Nguyen Van A", note="private-note-secret")
    session3.registration_panel = reg_stub
    adapter3 = _UI_MODS["sadapt"].ShellSessionAdapter(
        session3,
        editor_provider=lambda: None,
        window_step_provider=lambda: None,
        actor_provider=lambda: ACTOR,
        status=lambda _m: None,
        refresh=lambda: None,
        autosave_dir=auto_phi,
    )
    adapter3._shell = adapter._shell
    adapter3._reg = reg_stub
    adapter3._sync_timer = adapter._sync_timer
    adapter3.panel.attach(_FakeLayout())
    adapter3.bind_case()
    assert adapter3.panel.checkpoint_autosave(force=True) is None
    assert not (auto_phi / bundle.case_key / "autosave_0.ivnsess.json").exists()
    assert "Nguyen Van A" not in adapter3.panel._autosave_status_label.text


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_sample_autosave_recovery_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_key: str
) -> None:
    bdir = _find_real_bundle(case_key)
    if bdir is None:
        pytest.skip(f"Local sample bundle {case_key} not available")
    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bdir.parent))
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)

    bundle = attach_segmentation(load_real_bundle(bdir), load_segmentation(bdir))
    auto_root = tmp_path / "autosave"
    session = ShellSession(workflow_mode="demo")
    session.load_real_bundle(bundle)
    fdi = 46 if bundle.pathway == "mandible" else 16
    draft_pose = EditPose((1.25, -2.5, 3.75), (0.0, 0.0, -1.0), 4.0, 10.0)
    session.draft_implant_pose = draft_pose
    session.multi_implant_drafts = ((fdi, draft_pose, "sim-kit", "slv-1"),)

    reg_stub = SimpleNamespace(
        _bundle=None, _mesh_index=0, _preview_pose=None, _auto_pose=None,
        _auto_done_for=None, _updating=False, _markup_nodes=[],
        _timer=SimpleNamespace(stop=lambda: None, pending=False, isActive=lambda: False),
        refresh=lambda: None, clear_scene=lambda: None, widget=_FakeWidget(),
    )
    session.registration_panel = reg_stub
    adapter = _UI_MODS["sadapt"].ShellSessionAdapter(
        session,
        editor_provider=lambda: None,
        window_step_provider=lambda: None,
        actor_provider=lambda: ACTOR,
        status=lambda _m: None,
        refresh=lambda: None,
        bundle_dir_provider=lambda _b: bdir,
        autosave_dir=auto_root,
        confirm_recovery=lambda _t, _m: True,
    )
    adapter._shell = SimpleNamespace(
        canal_panel=None, sinus_panel=None, guide_export_panel=None,
        implant_edit_panel=None, _before_case_change=lambda opening_clinic=False: None,
    )
    adapter._reg = reg_stub
    adapter._sync_timer = SimpleNamespace(stop=lambda: None, start=lambda _ms: None, isActive=lambda: False)
    adapter.panel.attach(_FakeLayout())
    adapter.bind_case()
    snap = adapter.panel.checkpoint_autosave(force=True)
    assert snap is not None
    assert snap.payload["bundle_ref"] == f"sample:{case_key}"
    adapter.panel.unbind()

    # Reopen and recover from sample:<case_key>
    session2 = ShellSession(workflow_mode="audit")
    session2.load_real_bundle(bundle)
    session2.registration_panel = reg_stub
    adapter2 = _UI_MODS["sadapt"].ShellSessionAdapter(
        session2,
        editor_provider=lambda: None,
        window_step_provider=lambda: None,
        actor_provider=lambda: ACTOR,
        status=lambda _m: None,
        refresh=lambda: None,
        bundle_dir_provider=lambda _b: bdir,
        autosave_dir=auto_root,
        confirm_recovery=lambda _t, _m: True,
    )
    adapter2._shell = adapter._shell
    adapter2._reg = reg_stub
    adapter2._sync_timer = adapter._sync_timer
    adapter2.panel.attach(_FakeLayout())
    adapter2.bind_case()
    assert adapter2.panel.pending_recovery is not None
    assert adapter2.panel.pending_recovery.diff.provenance_changed is False
    restored = adapter2.panel.restore_pending_recovery(confirmed=False)
    assert restored.cad.draft_implant_pose == draft_pose
    assert restored.cad.multi_implant_drafts == ((fdi, draft_pose, "sim-kit", "slv-1"),)
    assert session2.real_decision_pose is None
    assert session2.gate.can_export_report() is False
    assert reg_stub._auto_done_for is not None


# ---------------------------------------------------------------------------
# 5. Adversarial pre-audit regressions (PHI-safe formatting, fail-closed edge cases)
# ---------------------------------------------------------------------------


def test_short_sha256_and_status_text_avoid_phi_digit_run_false_positives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spanel = _UI_MODS["spanel"]
    assert spanel._short_sha256("z" * 64) == "không hợp lệ"
    assert spanel._short_sha256("A" * 64) == "không hợp lệ"
    tricky_digests = (
        "44638ba00440" + "a" * 44 + "60829ccb",
        "12345678" + "b" * 48 + "87654321",
        "01234567" + "e" * 48 + "09876543",
    )
    for digest in tricky_digests:
        short = spanel._short_sha256(digest)
        assert digest[:8] in short and digest[-8:] in short
        for text in (
            f"✓ SHA-256 đã xác minh: {short}",
            f"• Dấu băm SHA-256 (mã {short})",
            f"Tự lưu SHA-256 lúc 09:07:49 UTC · {short} · Chưa lưu chính thức",
            f"Đã ghi điểm khôi phục SHA-256 (mã {short}).",
            f"Có bản tự lưu sau sự cố ({short}) — chờ xác nhận.",
        ):
            assert not has_explicit_phi_text(text), f"Unexpected PHI match for {text!r}"

    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    rig = _make_rig(tmp_path, autosave_dir=tmp_path / "auto", attach_qt=True)
    rig.panel.record_edit(
        CADState(implant_pose=EditPose((11.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none"))
    )
    assert "Tự lưu SHA-256 lúc " in rig.panel._autosave_status_label.text
    assert not has_explicit_phi_text(rig.panel._autosave_status_label.text)


def test_sha_mismatch_fallback_symlink_slot_and_missing_fields_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    auto_root = tmp_path / "autosave"
    rig_a = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True)
    p1 = EditPose((11.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    p2 = EditPose((14.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    rig_a.panel.record_edit(CADState(implant_pose=p1))
    slot1_sha = rig_a.panel.last_checkpoint_sha256
    rig_a.panel.record_edit(CADState(implant_pose=p2))

    # 1. Envelope SHA-256 mismatch in slot 0 falls back cleanly to intact slot 1.
    s0 = auto_root / rig_a.bundle.case_id / "autosave_0.ivnsess.json"
    env0 = json.loads(s0.read_text(encoding="utf-8"))
    env0["payload"]["cad"]["implant_pose"]["platform_lps"][0] = 22.0
    s0.write_text(json.dumps(env0), encoding="utf-8")
    rig_a.panel.unbind()

    rig_b = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True, confirm_recovery=lambda _t, _m: True)
    rec = rig_b.panel.pending_recovery
    assert rec is not None and rec.used_fallback_slot is True and rec.snapshot.slot_index == 1
    assert rec.snapshot.payload_sha256 == slot1_sha

    # 2. Symlinked slot 0 file MUST fail closed without following target or leaking path.
    secret_target = tmp_path / "outside_secret_slot.ivnsess.json"
    secret_target.write_bytes(s0.read_bytes())
    s0.unlink()
    try:
        s0.symlink_to(secret_target)
    except OSError:
        pass
    else:
        assert rig_b.panel.check_for_recovery(notify=False) is None
        assert str(secret_target) not in rig_b.panel._status_text_and_qss()[0]
        s0.unlink()

    # 3. Missing required fields in freshly enveloped v2 payload MUST fail closed on restore.
    mgr = sa.SessionAutosaveManager(auto_root / rig_a.bundle.case_id)
    base_payload = rig_b.adapter._build_autosave_payload(CADState(implant_pose=p1))
    clean_payload = _UI_MODS["spanel"]._sanitize_payload_for_autosave(base_payload)

    missing_cad_field = copy.deepcopy(clean_payload)
    missing_cad_field["cad"].pop("guide_ui_options")
    mgr.save_snapshot(rig_a.bundle.case_id, missing_cad_field)
    assert rig_b.panel.check_for_recovery(notify=False) is not None
    with pytest.raises(SessionStateError):
        rig_b.panel.restore_pending_recovery(confirmed=True)

    missing_axis = copy.deepcopy(clean_payload)
    missing_axis["cad"]["implant_pose"].pop("axis_lps")
    mgr.save_snapshot(rig_a.bundle.case_id, missing_axis)
    assert rig_b.panel.check_for_recovery(notify=False) is not None
    with pytest.raises(SessionStateError):
        rig_b.panel.restore_pending_recovery(confirmed=True)

    # 4. v1 payload smuggling a v2-only key MUST fail closed on restore.
    smuggled_v1 = copy.deepcopy(clean_payload)
    smuggled_v1["version"] = 1
    for k in ("draft_implant_pose", "multi_implant_drafts", "sinus_points_lps", "guide_ui_options"):
        smuggled_v1["cad"].pop(k)
    mgr.save_snapshot(rig_a.bundle.case_id, smuggled_v1, payload_schema_version=1)
    assert rig_b.panel.check_for_recovery(notify=False) is not None
    with pytest.raises(SessionStateError, match="v2"):
        rig_b.panel.restore_pending_recovery(confirmed=True)


def test_swapped_gate_failed_install_and_missing_manifest_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_qt = _make_fake_qt()
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    auto_root = tmp_path / "autosave"
    rig_a = _make_rig(tmp_path, autosave_dir=auto_root, attach_qt=True)
    p1 = EditPose((11.5, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    rig_a.panel.record_edit(CADState(implant_pose=p1))
    rig_a.panel.unbind()

    confirm_calls: List[str] = []
    rig_b = _make_rig(
        tmp_path,
        autosave_dir=auto_root,
        attach_qt=True,
        confirm_recovery=lambda t, _m: (confirm_calls.append(t), True)[1],
    )
    assert rig_b.panel.pending_recovery is not None

    # 1. Swapping live gate disables buttons and blocks restore/discard BEFORE confirmation.
    orig_gate = rig_b.session.gate
    rig_b.session.gate = WorkflowGate(pathway=orig_gate.pathway)
    rig_b.panel.refresh()
    assert rig_b.panel._recovery_restore_btn.enabled is False
    assert rig_b.panel._recovery_discard_btn.enabled is False
    with pytest.raises(SessionStateError, match="Ca đang mở đã thay đổi"):
        rig_b.panel.restore_pending_recovery(confirmed=False)
    with pytest.raises(SessionStateError, match="Ca đang mở đã thay đổi"):
        rig_b.panel.discard_pending_recovery(confirmed=False)
    assert confirm_calls == []

    # 2. Failed install during restore clears _pending_recovery, stops timer, and unbinds cleanly.
    rig_b.session.gate = orig_gate
    rig_b.panel.refresh()
    assert rig_b.panel._autosave_timer.active is True
    rig_b.panel._install = lambda _state, _bundle: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        rig_b.panel.restore_pending_recovery(confirmed=True)
    assert rig_b.panel._stack is None and rig_b.panel._bound is None
    assert rig_b.panel.pending_recovery is None
    assert rig_b.panel._autosave_timer.active is False

    # 3. Missing bundle_manifest_sha256 refuses to write an unrecoverable autosave snapshot.
    auto_nom = tmp_path / "autosave_no_manifest"
    rig_c = _make_rig(tmp_path / "nom", autosave_dir=auto_nom, attach_qt=True)
    (rig_c.bundle_dir / "manifest.json").unlink()
    rig_c.panel._bound = SessionState(
        rig_c.bundle.case_id,
        "SYNTHETIC_PHANTOM",
        "bundle",
        rig_c.session.gate,
        CADState(implant_pose=rig_c.bundle.selected_implant),
        bundle_manifest_sha256=None,
    )
    assert rig_c.panel.checkpoint_autosave(force=True) is None
    assert not (auto_nom / rig_c.bundle.case_id / "autosave_0.ivnsess.json").exists()
