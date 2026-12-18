"""Stage 2 WP S2-3 tests: Live CaseQcDashboard Mounting, .ivnsess.json v2 Hardening,
TopBar Mở phiên (Ctrl+O), Cross-WP Hooks (S2-X1..S2-X4), and Live Vision QA P0/P1 Fixes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, List
from unittest.mock import Mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_EXT = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(REPO_ROOT), str(SLICER_EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn  # noqa: E402
from ivn.phi_f06_guard import has_explicit_phi_text  # noqa: E402
import ImplantVNLib  # noqa: E402
from ImplantVNLib.branding import DEFAULT_BRAND  # noqa: E402
from ImplantVNLib.logic import session_state as ss  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.real_sample import (  # noqa: E402
    CLINIC_DATA_KIND,
    REAL_DATA_KIND,
    attach_segmentation,
    load_real_bundle,
    real_bundle_dir,
)
from ImplantVNLib.logic.real_segmentation import load_segmentation  # noqa: E402
from ImplantVNLib.logic.session_state import (  # noqa: E402
    CADCommandStack,
    CADState,
    SESSION_VERSION,
    SessionState,
    SessionStateError,
    bundle_reference,
    derive_real_decision_pose,
    load_session,
    load_session_bundle,
    sample_bundle_reference,
    save_session,
)
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import STEPS, WorkflowGate  # noqa: E402
from ImplantVNLib.ui import case_qc_dashboard as qcd  # noqa: E402
from ImplantVNLib.ui import main_shell as ms  # noqa: E402
from ImplantVNLib.ui import studio_chrome as chrome  # noqa: E402
from ImplantVNLib.ui.session_adapter import ShellSessionAdapter  # noqa: E402
from ImplantVNLib.ui.session_panel import capture_shell_session, restore_shell_session  # noqa: E402

ACTOR = "BAC-SI-S23-TEST"


def _rehash(path: Path, raw: dict[str, Any]) -> None:
    payload = copy.deepcopy(raw)
    payload.pop("content_sha256", None)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["content_sha256"] = hashlib.sha256(encoded).hexdigest()
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _find_real_bundle(key: str) -> Path | None:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / key)
    candidates.append(real_bundle_dir(key))
    candidates.append(REPO_ROOT.parents[1] / "implantvn" / "outputs" / "demo_bundles" / key)
    for cand in candidates:
        if (cand / "manifest.json").is_file() and (cand / "seg.npz").is_file():
            return cand
    return None


def _approve_steps(gate: WorkflowGate, up_to: int, actor: str = ACTOR) -> None:
    for idx in range(1, up_to + 1):
        gate.approve_step(idx, actor=actor)


def _graph_snapshot(session: Any) -> tuple[Any, Any]:
    return (copy.deepcopy(session.gate.graph.a), copy.deepcopy(session.gate.graph.log))


# Minimal fake Qt harness for offline StudioChrome / StudioCaseQcDashboard tests
class _FakeSignal:
    def __init__(self) -> None:
        self._callbacks: List[Any] = []

    def connect(self, cb: Any) -> None:
        self._callbacks.append(cb)

    def disconnect(self, cb: Any) -> None:
        self._callbacks = [c for c in self._callbacks if c is not cb]

    def emit(self, *args: Any) -> None:
        for cb in list(self._callbacks):
            cb(*args)


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self.text = str(text)
        self.visible = True
        self.enabled = True
        self.checked = False
        self.checkable = False
        self.tooltip = ""
        self.object_name = ""
        self.properties: dict[str, Any] = {}
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()

    def setObjectName(self, name: str) -> None:
        self.object_name = name

    def setWindowTitle(self, title: str) -> None:
        self.window_title = title

    def setStyleSheet(self, qss: str) -> None:
        self.stylesheet = qss

    def setFixedHeight(self, _h: int) -> None:
        pass

    def setWordWrap(self, _w: bool) -> None:
        pass

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def setText(self, text: str) -> None:
        self.text = str(text)

    def setVisible(self, vis: bool) -> None:
        self.visible = bool(vis)

    def setEnabled(self, en: bool) -> None:
        self.enabled = bool(en)

    def setCheckable(self, val: bool) -> None:
        self.checkable = bool(val)

    def setChecked(self, val: bool) -> None:
        old = self.checked
        self.checked = bool(val)
        if old != self.checked:
            self.toggled.emit(self.checked)

    def setProperty(self, key: str, value: Any) -> None:
        self.properties[key] = value

    def click(self) -> None:
        if not self.enabled:
            return
        if self.checkable:
            self.setChecked(not self.checked)
        self.clicked.emit(self.checked)


class _FakeLayout:
    def __init__(self, _parent: Any = None) -> None:
        self.widgets: List[Any] = []

    def setContentsMargins(self, *_args: int) -> None:
        pass

    def setSpacing(self, _s: int) -> None:
        pass

    def addWidget(self, w: Any, *_args: Any) -> None:
        self.widgets.append(w)

    def addLayout(self, _lay: Any, *_args: Any) -> None:
        pass

    def addStretch(self, _s: int = 1) -> None:
        pass


class _FakeShortcut:
    def __init__(self, key_seq: Any, parent: Any = None) -> None:
        self.key_seq = str(key_seq)
        self.parent = parent
        self.enabled = True
        self.deleted = False
        self.activated = _FakeSignal()

    def setContext(self, ctx: Any) -> None:
        self.context = ctx

    def setEnabled(self, val: bool) -> None:
        self.enabled = bool(val)

    def setParent(self, parent: Any) -> None:
        self.parent = parent

    def deleteLater(self) -> None:
        self.deleted = True


def _fake_qt() -> Any:
    return NS(
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
        QShortcut=_FakeShortcut,
        QKeySequence=lambda s: str(s),
        Qt=NS(WindowShortcut=1, PlainText=0),
        QTimer=NS(singleShot=lambda _ms, fn: fn()),
    )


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


# =============================================================================
# 1. Hygiene & S2-X1 ShellSession.multi_implant_drafts lifecycle
# =============================================================================
def test_worktree_imports_and_s2_x1_multi_implant_drafts_lifecycle() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(REPO_ROOT)
    assert SESSION_VERSION == 2

    s = ShellSession(workflow_mode="audit")
    assert s.multi_implant_drafts == ()

    pose = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    s.multi_implant_drafts = ((46, pose, "kit-a", "slv-1"),)
    assert len(s.multi_implant_drafts) == 1

    bundle = NS(
        case_id="IVN-S2X1",
        site_fdi=46,
        pathway="mandible",
        data_kind="SYNTHETIC_PHANTOM",
        is_real=False,
    )
    s.load_demo_bundle(bundle)
    assert s.multi_implant_drafts == ()

    s.multi_implant_drafts = ((46, pose, "kit-a", "slv-1"),)
    s.close_case()
    assert s.multi_implant_drafts == ()


# =============================================================================
# 2. Exact v1 / v2 Schema Compatibility & Strict Key Enforcement (Opus C.5)
# =============================================================================
def test_v1_legacy_session_decodes_identically_and_rejects_v2_keys(tmp_path: Path) -> None:
    bdir = tmp_path / "b_legacy"
    bdir.mkdir()
    (bdir / "manifest.json").write_text('{"sha256":{}}', encoding="utf-8")
    path = tmp_path / "legacy_v1.ivnsess.json"

    pose = EditPose((10.25, -4.5, 22.125), (1.0, 1.0, 7.0), 4.1, 10.0, "REF-4110", "none")
    gate = WorkflowGate("mandible")
    save_session(
        path,
        SessionState("IVN-V1-COMPAT", "SYNTHETIC_PHANTOM", "b_legacy", gate, CADState(implant_pose=pose)),
    )
    raw_v2 = json.loads(path.read_text(encoding="utf-8"))
    assert raw_v2["version"] == 2
    assert "decision_pose" not in raw_v2
    assert "decision_pose" not in raw_v2["cad"]

    # Downgrade to exact v1 key set
    raw_v1 = copy.deepcopy(raw_v2)
    raw_v1["version"] = 1
    raw_v1.pop("workflow_mode")
    for k in ("draft_implant_pose", "multi_implant_drafts", "sinus_points_lps", "guide_ui_options"):
        raw_v1["cad"].pop(k)
    _rehash(path, raw_v1)

    loaded = load_session(path)
    assert loaded.workflow_mode == "audit"
    assert loaded.cad.implant_pose == pose
    assert loaded.cad.implant_pose.apex_lps == pose.apex_lps  # type: ignore[union-attr]
    assert loaded.cad.draft_implant_pose is None
    assert loaded.cad.multi_implant_drafts == ()
    assert loaded.cad.sinus_points_lps == ()
    assert loaded.cad.guide_ui_options is None

    # v1 MUST reject any v2 key mixed in
    bad_v1 = copy.deepcopy(raw_v1)
    bad_v1["workflow_mode"] = "demo"
    _rehash(path, bad_v1)
    with pytest.raises(SessionStateError):
        load_session(path)

    # v2 MUST reject missing v2 keys (no loose/optional keys within one version)
    bad_v2 = copy.deepcopy(raw_v2)
    bad_v2["cad"].pop("guide_ui_options")
    _rehash(path, bad_v2)
    with pytest.raises(SessionStateError):
        load_session(path)


def test_v2_roundtrip_all_new_fields_maxilla_and_mandible_guard(tmp_path: Path) -> None:
    bdir = tmp_path / "b_v2"
    bdir.mkdir()
    (bdir / "manifest.json").write_text('{"sha256":{}}', encoding="utf-8")
    path = tmp_path / "full_v2.ivnsess.json"

    p_main = EditPose((11.0, -5.0, 20.0), (1.0, 1.0, 7.0), 4.0, 10.0, "REF-1", "none", implant_kind="tapered")
    p_draft = EditPose((12.5, -4.0, 19.5), (0.0, 0.0, -1.0), 4.2, 11.5, None, "none")
    p_m1 = EditPose((14.0, -3.0, 20.0), (0.1, 0.0, -0.99498743710662), 3.8, 10.0, "REF-2", "none")
    p_m2 = EditPose((18.0, -2.0, 20.0), (-0.1, 0.0, -0.99498743710662), 3.8, 10.0, "REF-3", "none")
    guide_opts = {
        "decimate": True,
        "hugging": True,
        "insertion_mode": 2,
        "direction_lps": (0.0, 0.0, -1.0),
        "opening_side": 1,
        "margins_mm": (1.5, 2.0),
        "fields": {"eps": "0.001", "spacing": "0.35"},
    }
    cad = CADState(
        implant_pose=p_main,
        draft_implant_pose=p_draft,
        multi_implant_drafts=((14, p_m1, "sim-kit", "slv-1"), (16, p_m2, "sim-kit", "slv-2")),
        sinus_points_lps=(("seed", (1.0, 2.0, 3.0)), ("site", (1.0, 2.0, -4.0))),
        guide_ui_options=guide_opts,
    )
    gate = WorkflowGate("maxilla")
    state = SessionState(
        "IVN-V2-MAX", "REAL_ANONYMIZED_CBCT", "b_v2", gate, cad,
        current_step=7, site_fdi=16, real_fdi_confirmed_by=ACTOR, workflow_mode="demo",
    )
    save_session(path, state)
    loaded = load_session(path)
    assert loaded.workflow_mode == "demo"
    assert loaded.cad == cad
    assert loaded.cad.implant_pose.apex_lps == p_main.apex_lps  # type: ignore[union-attr]
    assert loaded.cad.multi_implant_drafts[0][1].apex_lps == p_m1.apex_lps

    # Mandible rejects sinus_points_lps fail-closed
    with pytest.raises(SessionStateError):
        save_session(
            tmp_path / "mand_bad.ivnsess.json",
            SessionState("IVN-V2-MAND", "REAL_ANONYMIZED_CBCT", "b_v2", WorkflowGate("mandible"), cad),
        )


# =============================================================================
# 3. Approval Invalidation for All 4 New Editable Fields (Opus C.6)
# =============================================================================
def test_approval_invalidation_for_all_four_new_v2_fields(tmp_path: Path) -> None:
    p1 = EditPose((10.0, 10.0, 10.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    p2 = EditPose((15.0, 10.0, 10.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    opts = {
        "decimate": True,
        "hugging": False,
        "insertion_mode": 0,
        "direction_lps": None,
        "opening_side": 0,
        "margins_mm": (0.0, 0.0),
        "fields": {"eps": "0.001"},
    }

    cases = [
        ("mandible", {"draft_implant_pose": p2}, "implant_candidates"),
        ("mandible", {"multi_implant_drafts": ((46, p2, "kit", "slv"),)}, "implant_candidates"),
        ("maxilla", {"sinus_points_lps": (("seed", (1.0, 2.0, 3.0)),)}, "anatomy_sinus"),
        ("mandible", {"guide_ui_options": opts}, "approved_plan"),
    ]
    for pathway, changes, expected_artifact in cases:
        gate = WorkflowGate(pathway)
        _approve_steps(gate, 8)
        assert gate.graph.a["approved_plan"].state == "approved"
        stack = CADCommandStack(CADState(implant_pose=p1), gate)
        updated = stack.record(replace(stack.current, **changes), actor=ACTOR)
        assert updated.user_edited is True
        assert updated.requires_doctor_confirmation is True
        assert gate.graph.a[expected_artifact].state == "edited_by_clinician"
        assert gate.graph.a["approved_plan"].state != "approved"
        assert ss._gate_requires_edit_flags(gate) is True

        # Saving then stripping user_edited + rehashing MUST fail closed on load
        bdir = tmp_path / f"b_{expected_artifact}"
        bdir.mkdir(exist_ok=True)
        (bdir / "manifest.json").write_text('{"sha256":{}}', encoding="utf-8")
        p = tmp_path / f"inv_{expected_artifact}.ivnsess.json"
        save_session(p, SessionState("IVN-INV", "SYNTHETIC_PHANTOM", bdir.name, gate, updated))
        raw = json.loads(p.read_text(encoding="utf-8"))
        raw["cad"]["user_edited"] = False
        _rehash(p, raw)
        with pytest.raises(SessionStateError):
            load_session(p)


# =============================================================================
# 4. NO Stored decision_pose — Safe Derivation & Tamper Resistance (Opus C.7/C.8)
# =============================================================================
def test_derive_real_decision_pose_and_tamper_resistance(tmp_path: Path) -> None:
    bdir = tmp_path / "b_dec"
    bdir.mkdir()
    (bdir / "manifest.json").write_text('{"sha256":{}}', encoding="utf-8")
    path = tmp_path / "approved.ivnsess.json"

    orig_pose = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-4010", "none")
    gate = WorkflowGate("mandible")
    _approve_steps(gate, 8)
    state = SessionState(
        "IVN-DEC-1", "SYNTHETIC_PHANTOM", "b_dec", gate, CADState(implant_pose=orig_pose),
        current_step=8, site_fdi=46, workflow_mode="audit",
    )
    save_session(path, state)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "decision_pose" not in raw and "decision_pose" not in raw["cad"]

    bundle = NS(
        case_id="IVN-DEC-1",
        site_fdi=46,
        pathway="mandible",
        data_kind="SYNTHETIC_PHANTOM",
        is_real=False,
        selected_implant=orig_pose,
    )
    # 1. Valid approved Audit session derives real_decision_pose == orig_pose and keeps _decision_inputs=None
    sess = ShellSession(workflow_mode="demo")
    loaded = load_session(path)
    restore_shell_session(sess, loaded, bundle)
    assert sess.workflow_mode == "audit"
    assert sess.gate.is_preview_mode is False
    assert sess.real_decision_pose == orig_pose
    assert sess._decision_inputs is None

    # 2. Tamper with implant_pose on disk + recompute content_sha256 -> NOT derived!
    tampered = copy.deepcopy(raw)
    tampered["cad"]["implant_pose"]["platform_lps"] = [99.0, 99.0, 99.0]
    _rehash(path, tampered)
    loaded_tampered = load_session(path)
    sess_t = ShellSession(workflow_mode="audit")
    restore_shell_session(sess_t, loaded_tampered, bundle)
    assert sess_t.real_decision_pose is None
    assert sess_t._decision_inputs is None

    # 3. Demo mode / draft_implant_pose is NEVER promoted to real_decision_pose
    demo_state = replace(loaded, workflow_mode="demo")
    assert derive_real_decision_pose(demo_state, bundle=bundle) is None
    draft_state = replace(loaded, cad=replace(loaded.cad, draft_implant_pose=orig_pose))
    assert derive_real_decision_pose(draft_state, bundle=bundle) is None

    # 4. Restored demo mode restores BEFORE _sync_gate_preview_mode & NEVER unlocks clinic export
    sess_demo = ShellSession(workflow_mode="audit")
    restore_shell_session(sess_demo, demo_state, bundle)
    assert sess_demo.workflow_mode == "demo"
    assert sess_demo.gate.is_preview_mode is True


# =============================================================================
# 5. Safe External Desktop Save (`sample:` ref) on Real Bundles (Opus C.9)
# =============================================================================
@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_external_save_via_sample_ref_on_real_bundles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_key: str
) -> None:
    bdir = _find_real_bundle(case_key)
    if bdir is None:
        pytest.skip(f"Local sample bundle {case_key} not available")
    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bdir.parent))

    bundle = attach_segmentation(load_real_bundle(bdir), load_segmentation(bdir))
    session = ShellSession(workflow_mode="demo")
    session.load_real_bundle(bundle)

    # bundle_reference MUST still fail closed when saving outside bundle_dir.parent!
    outside_dir = tmp_path / "Desktop_outside"
    outside_dir.mkdir()
    sess_path = outside_dir / f"{case_key}_desktop.ivnsess.json"
    with pytest.raises(SessionStateError):
        bundle_reference(sess_path, bdir)

    # sample_bundle_reference resolves verified sample key cleanly
    assert sample_bundle_reference(case_key, bdir) == f"sample:{case_key}"

    draft_pose = EditPose((1.25, -2.5, 3.75), (1.0, 1.0, 7.0), 4.0, 10.0)
    multi_pose = EditPose((5.0, -2.5, 3.75), (0.0, 0.0, -1.0), 3.8, 10.0)
    fdi = 46 if case_key == "real_lower" else 16
    session.draft_implant_pose = draft_pose
    session.multi_implant_drafts = ((fdi, multi_pose, "sim-kit", "slv-1"),)

    captured = capture_shell_session(session, sess_path, bdir, CADState())
    assert captured.bundle_ref == f"sample:{case_key}"
    assert captured.workflow_mode == "demo"
    save_session(sess_path, captured)

    # Reload from external Desktop path & verify bit-exact restore
    reloaded = load_session(sess_path)
    reloaded_bundle = load_session_bundle(sess_path, reloaded)
    assert reloaded_bundle.case_key == case_key
    assert reloaded.cad.draft_implant_pose == draft_pose
    assert reloaded.cad.draft_implant_pose.apex_lps == draft_pose.apex_lps  # type: ignore[union-attr]
    assert reloaded.cad.multi_implant_drafts == ((fdi, multi_pose, "sim-kit", "slv-1"),)

    # Restore via ShellSessionAdapter and verify restore_multi_implant_drafts hook called
    restored_rows: List[Any] = []
    fake_edit_panel = NS(editor=None, restore_multi_implant_drafts=restored_rows.append)
    fake_shell = NS(implant_edit_panel=fake_edit_panel, canal_panel=None, sinus_panel=None, guide_export_panel=None)

    def _noop_refresh() -> None:
        return None

    sess2 = ShellSession(workflow_mode="audit")
    adapter = ShellSessionAdapter(
        sess2,
        editor_provider=lambda: None,
        window_step_provider=lambda: None,
        actor_provider=lambda: ACTOR,
        status=lambda _m: None,
        refresh=_noop_refresh,
        bundle_dir_provider=lambda _b: bdir,
    )
    adapter._shell = fake_shell
    adapter.install(reloaded, reloaded_bundle)
    assert sess2.workflow_mode == "demo"
    assert sess2.draft_implant_pose == draft_pose
    assert sess2.real_decision_pose is None  # Demo draft NEVER promoted!
    assert sess2.multi_implant_drafts == ((fdi, multi_pose, "sim-kit", "slv-1"),)
    assert restored_rows == [((fdi, multi_pose, "sim-kit", "slv-1"),)]

    # Tampered sample ref / manifest SHA fails closed with ZERO path leaked
    bad_raw = json.loads(sess_path.read_text(encoding="utf-8"))
    bad_raw["bundle_ref"] = "sample:../secret_dir"
    _rehash(sess_path, bad_raw)
    with pytest.raises(SessionStateError) as exc_info:
        load_session(sess_path)
    assert "secret_dir" not in str(exc_info.value)
    assert str(bdir) not in str(exc_info.value)


# =============================================================================
# 6. Read-Only collect_live_case_qc_inputs & StudioCaseQcDashboard Mounting (Opus C.10)
# =============================================================================
def test_collect_live_case_qc_inputs_7_domains_readonly_and_chrome_mount() -> None:
    session = ShellSession(workflow_mode="demo")
    bundle = NS(
        case_key="real_lower",
        case_id="BLUESKY-LOWER-12345678",
        site_fdi=None,
        pathway="mandible",
        data_kind=REAL_DATA_KIND,
        is_real=True,
        volume_data=np.zeros((16, 16, 16), dtype=np.int16),
        meta={
            "intensity_unit": "GV_uncalibrated",
            "dicom_qc_summary": {
                "intensity_unit": "GV_uncalibrated",
                "is_cbct_device": True,
                "right_handed_lps": True,
                "status": "PASS",
            },
        },
    )
    session.load_demo_bundle(bundle)
    before_graph = _graph_snapshot(session)

    multi_panel = NS(
        allonx_qc_bundles={
            "passive_fit": {"diagnostics": {"status": "PASS"}},
            "mua_drawpath": {"diagnostics": {"status": "PASS"}},
            "bar_framework": {"diagnostics": {"status": "FAIL"}},
            "overdenture_locator": None,
            "provisional_pickup": {"diagnostics": {"status": "UNKNOWN"}},
        },
        last_papilla_diagnostics={"status": "PASS"},
    )
    nav_calls: List[int] = []
    open_clicked: List[bool] = []
    open_btn = _FakeWidget("Mở phiên")
    open_btn.clicked.connect(lambda _c=False: open_clicked.append(True))

    shell = NS(
        session=session,
        _loading=False,
        _closing=False,
        _actor_id=lambda: ACTOR,
        drilling_sequence_provider=lambda: None,
        canal_panel=NS(draft=NS(path=NS(points=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))))),
        sinus_panel=NS(last_lateral_window_diagnostics=None, result=None),
        reg_panel=NS(last_proposal=NS(metrics={"surface_rms_mm": 0.42, "overlap_fraction": 0.85})),
        implant_edit_panel=NS(
            last_primary_stability_diagnostics={"status": "PASS"},
            multi_panel=multi_panel,
        ),
        guide_export_panel=NS(
            last_sleeve_fit_diagnostics={"status": "PASS"},
            last_print_support_diagnostics={"status": "PASS"},
            last_export_package_diagnostics={"status": "PASS"},
            last_irrigation_stackup_diagnostics={"status": "PASS"},
            last_sterilization_diagnostics={"status": "UNKNOWN"},
            last_shrinkage_diagnostics={"status": "UNKNOWN"},
        ),
        prosthetic_panel=NS(
            last_ci_ratio_diagnostics={"status": "PASS"},
            last_custom_abutment_diagnostics={"status": "PASS"},
            last_print=None,
        ),
        session_panel=NS(_buttons={"open": open_btn, "save": _FakeWidget(), "undo": _FakeWidget(), "redo": _FakeWidget()}),
        go_step=lambda idx: nav_calls.append(idx) or True,
        _demo_case_combo=NS(findData=lambda k: 0 if k in ("real_lower", "real_upper") else -1),
        _refresh_listeners=[],
    )
    shell.add_refresh_listener = shell._refresh_listeners.append
    shell.remove_refresh_listener = lambda cb: shell._refresh_listeners.remove(cb) if cb in shell._refresh_listeners else None

    inputs = qcd.collect_live_case_qc_inputs(shell)
    state = qcd.build_case_qc_dashboard_state(session, **inputs)
    assert len(state.cards) == 7
    by_key = {c.domain_key: c for c in state.cards}
    assert by_key["imaging_f06"].status == "PASS"
    assert by_key["anatomy_canal_sinus"].status == "PASS"
    assert by_key["registration_arch"].status == "UNKNOWN"  # Auto proposal stays unconfirmed!
    assert by_key["surgical_guide"].status == "UNKNOWN"  # #210/#211 UNKNOWN stays honest!
    assert by_key["prosthetics"].status == "FAIL"  # bar_framework FAIL surfaces!
    assert _graph_snapshot(session) == before_graph  # ZERO ReviewGraph mutation!

    # StudioChrome wires TopBar "Bảng QC" drawer, "Mở phiên" (Ctrl+O), and subdued Draft PDF styling
    win = _FakeWidget()
    ctrl = chrome.StudioChrome(win, shell, NS(setLayout=lambda _v: None), _fake_slicer(), brand=DEFAULT_BRAND, qt_module=_fake_qt())
    ctrl.sync()
    assert ctrl.topbar.open_session_btn.text == "Mở phiên"
    assert ctrl.topbar.qc_btn.text == "Bảng QC"
    assert "QC:" in ctrl.topbar.qc_btn.tooltip
    assert ctrl.qc_drawer.widget.visible is False
    ctrl.toggle_qc_dashboard(True)
    assert ctrl.qc_drawer.widget.visible is True
    ctrl.qc_drawer.navigate_to_domain("prosthetics")
    assert nav_calls == [6]

    # Ctrl+O resolves and dispatches to open_session (even with no case loaded)
    assert chrome.resolve_shortcut("Ctrl+O") is not None
    assert chrome.resolve_shortcut("Ctrl+O").action_id == "open_session"
    assert ctrl.dispatch_shortcut("Ctrl+O") is True
    assert open_clicked == [True]

    # Demo Draft PDF button has draftOnly=True property while preserving label_vi="Xuất PDF nháp"
    session.draft_implant_pose = EditPose((1.0, 2.0, 3.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    ctrl.sync()
    assert ctrl.topbar.pdf_btn.text == "Xuất PDF nháp"
    assert ctrl.topbar.pdf_btn.properties.get("draftOnly") is True
    assert 'QPushButton#dibixPdfBtn[draftOnly="true"]' in chrome.build_studio_qss()

    ctrl.dispose()
    assert ctrl.qc_drawer.widget.visible is False
    assert ctrl._extra_shortcuts == []
    assert _graph_snapshot(session) == before_graph


# =============================================================================
# 7. Live Vision QA P0/P1 & Cross-WP S2-X2/S2-X3/S2-X4 Verification
# =============================================================================
def test_vision_qa_p0_phi_gate_notes_and_p1_missing_note_and_fit_meshes() -> None:
    # P0: ZERO has_explicit_phi_text hit across ALL 9 steps' rendered gate notes (especially Steps 3, 4, 7!)
    for step in STEPS:
        rendered = ms._format_clinician_gate_note(step.gate_note_vi)
        assert not has_explicit_phi_text(rendered), f"Step {step.index} hit phi_text: {rendered!r}"
    assert "Cổng A —" in ms._format_clinician_gate_note(STEPS[2].gate_note_vi)
    assert "Cổng B —" in ms._format_clinician_gate_note(STEPS[3].gate_note_vi)
    assert "Cổng C–D —" in ms._format_clinician_gate_note(STEPS[6].gate_note_vi)

    # P0 + P1: Raw catalog path replaced & duplicate "Bước 7 đang khóa" prefix deduplicated
    raw_missing = (
        "Bước 7 đang khóa vì thiếu dữ liệu: Bước 7 (Ứng viên implant) còn thiếu: "
        "Thiếu catalog implant tại máy: config/catalogs/real_catalog.local.json"
    )
    cleaned = ms._format_clinician_missing_note(7, raw_missing)
    assert "config/catalogs/real_catalog.local.json" not in cleaned
    assert "Thiếu catalog implant thật tại máy" in cleaned
    assert cleaned.count("Bước 7") == 1
    assert not has_explicit_phi_text(cleaned)

    # P1: _visible_fit_meshes excludes unregistered floating meshes & hidden meshes
    raw_floating = NS(GetParentTransformNode=lambda: None, GetDisplayVisibility=lambda: True)
    hidden_reg = NS(GetParentTransformNode=lambda: object(), GetDisplayVisibility=lambda: False)
    visible_reg = NS(GetParentTransformNode=lambda: object(), GetDisplayVisibility=lambda: True)
    scene = NS(mesh_nodes=[raw_floating, hidden_reg, visible_reg])
    assert ms._visible_fit_meshes(scene) == [visible_reg]


def test_chairside_s2_x3_cancel_and_metrics_and_s2_x4_multi_button() -> None:
    from ImplantVNLib.ui.chairside_panel import ChairsidePanel

    # S2-X3: ChairsidePanel.cancel calls reg_panel.cancel_auto() and _summary surfaces RMS/overlap
    cancel_auto = Mock()
    reg_panel = NS(
        cancel_auto=cancel_auto,
        auto_busy=True,
        _model=NS(GetParentTransformNode=lambda: object()),
        last_proposal=NS(metrics={"surface_rms_mm": 0.37, "overlap_fraction": 0.84}),
        _status=NS(text=""),
    )
    guide_panel = NS(cancel_package=Mock(), _preview_future=None, status=NS(clear=Mock(), text=""))
    cp = object.__new__(ChairsidePanel)
    cp._seg_job = None
    cp._seg_thread = None
    cp.page = 1
    cp.session = NS(
        demo_bundle=NS(masks={"mandible": True}),
        is_real_case=lambda: True,
        demo_mode=True,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False),
        current_step=7,
    )
    cp.shell = NS(guide_export_panel=guide_panel, reg_panel=reg_panel, _loading=False, _closing=False)

    cp.cancel()
    cancel_auto.assert_called_once_with()

    summary_text = cp._summary()
    assert "RMS 0.37 mm" in summary_text
    assert "phủ 84%" in summary_text

    # S2-X4: _open_multi_implant calls implant_edit_panel.open_multi()
    open_multi = Mock(return_value=True)
    cp.advanced = NS(checked=True)
    cp.shell.implant_edit_panel = NS(open_multi=open_multi)
    cp.shell._on_select_step = Mock()
    cp.show_message = Mock()
    assert cp._open_multi_implant() is True
    open_multi.assert_called_once_with()
