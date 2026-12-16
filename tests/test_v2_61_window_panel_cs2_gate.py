"""Wave 8 V2-61 adversarial & contract tests: CS-2 gate on GuideWindowPanel + #58 P2 fixes."""
from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.decision.model import ImplantPlan
from ImplantVNLib.logic import chairside_export, real_unlock
from ImplantVNLib.logic.canal_step import build_canal_draft
from ImplantVNLib.logic.demo_case import MeshData
from ImplantVNLib.logic.guide_window_step import GuideWindowStep
from ImplantVNLib.logic.implant_edit import CLINICIAN_CANAL_INPUT, EditPose
from ImplantVNLib.logic.real_sample import CLINIC_DATA_KIND, REAL_DATA_KIND, RealSampleBundle, real_bundle_dir
from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.logic.workflow_gate import WorkflowGateError
from ImplantVNLib.ui.guide_export_panel import GuideExportPanel
from ImplantVNLib.ui.guide_window_panel import GuideWindowPanel
from scripts.slicer_v250_canal_consistency_check import _approved

DOCTOR = "BAC-SI-TAI-MAY"


# =============================================================================
# Helpers
# =============================================================================


class _ImmediateExecutor:
    def __init__(self) -> None:
        self.calls: list = []

    def submit(self, fn, *args, **kwargs) -> Future:
        self.calls.append((fn, args, kwargs))
        fut: Future = Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001
            fut.set_exception(exc)
        return fut


class _DeferredExecutor:
    """Runs worker function eagerly into staging dir, returns Future ready on poll."""

    def __init__(self) -> None:
        self.calls: list = []

    def submit(self, fn, *args, **kwargs) -> Future:
        self.calls.append((fn, args, kwargs))
        fut: Future = Future()
        fut.set_result(fn(*args, **kwargs))
        return fut


class _FakeDraft:
    def __init__(self, marker: str = "draft") -> None:
        self.marker = marker
        self.prepared = NS(
            guide=NS(
                body=NS(
                    faces=np.zeros((4, 3), dtype=int),
                    timings_s={"total": 0.1},
                    checks={"genus": 2, "iso_method": "marching_tets", "min_thickness_mm": 2.7},
                )
            )
        )
        self.write_calls: list[Path] = []

    def write(self, directory: Path) -> dict:
        self.write_calls.append(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "guide.stl").write_text(f"solid {self.marker}\nendsolid\n", encoding="utf-8")
        (directory / "metadata.json").write_text('{"review_status":"draft"}', encoding="utf-8")
        return {
            "ok": True,
            "marker": self.marker,
            "window_measurements": [
                {
                    "reference_fdi": 45,
                    "width_mm": 2.0,
                    "height_mm": 2.0,
                    "azimuth_deg": 0.0,
                    "sleeve_clearance_bound_mm": 1.2,
                }
            ],
            "min_wall_stl_mm": 2.7,
        }


class _Btn:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.history: list[bool] = []

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)
        self.history.append(self.enabled)


class _TextEdit:
    def __init__(self) -> None:
        self.text = ""

    def setPlainText(self, text: str) -> None:
        self.text = text


class _Combo:
    def __init__(self, data: int = 46) -> None:
        self.currentData = data
        self.currentIndex = -1
        self.items: list = []

    def blockSignals(self, _flag: bool) -> None:
        pass

    def clear(self) -> None:
        self.items.clear()

    def addItem(self, label: str, data: object = None) -> None:
        self.items.append((label, data))

    def setCurrentIndex(self, idx: int) -> None:
        self.currentIndex = idx


def _synthetic_real_bundle(jaw: str, *, data_kind: str = CLINIC_DATA_KIND) -> RealSampleBundle:
    shape = (48, 48, 48)
    lower = jaw == "lower"
    bone = np.ones(shape, dtype=bool)
    teeth = np.zeros(shape, dtype=bool)
    teeth[28:36, 18:30, 18:30] = True
    structure = np.zeros(shape, dtype=bool)
    structure[12:36, 12:36, 22:26] = True
    is_clinic = data_kind == CLINIC_DATA_KIND
    case_key = f"clinic_{jaw}_{'b' * 32}" if is_clinic else f"real_{jaw}"
    case_id = f"IVN-{'B' * 32}" if is_clinic else f"SYNTH-{jaw}-{data_kind}"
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
        meta={
            "jaw": jaw,
            "requested_fdi": 46 if lower else 16,
            "dims_kji": list(shape),
            "spacing_mm": [1.0, 1.0, 1.0],
            "source_kind": "synthetic",
            "gray_min": 0,
            "gray_max": 0,
            "intensity_unit": "gray",
            "meshes": [f"IOS_{jaw}"],
        },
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
) -> tuple[ShellSession, EditPose]:
    pathway = "mandible" if jaw == "lower" else "maxilla"
    s = ShellSession(pathway=pathway, workflow_mode=workflow_mode)
    s.load_real_bundle(_synthetic_real_bundle(jaw, data_kind=data_kind))
    s._approved = _approved()
    pose = EditPose(
        (15.0, 24.0, 30.0),
        (0.0, 0.0, -1.0 if jaw == "lower" else 1.0),
        4.0,
        10.0,
        None,
        "none",
    )
    s.draft_implant_pose = pose
    s.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)
    if jaw == "lower":
        canal_path = build_canal_draft(
            [(24.0, y, 25.0) for y in (12.0, 24.0, 36.0)], 1.0, input_frame="CBCT_LPS"
        ).path
        s.real_inputs.update({CLINICIAN_CANAL_INPUT: lambda: canal_path, "canal_points": lambda: 3})
    if set_decision_pose:
        s.real_decision_pose = s.current_real_pose()
    for step_idx in range(1, approve_steps + 1):
        s.gate.approve_step(step_idx, DOCTOR)
    return s, s.current_real_pose()


def _make_window_panel(
    session: ShellSession,
    out_dir: Path,
    *,
    actor: str = DOCTOR,
    executor: object | None = None,
    draft_factory=None,
    constant_key: bool = False,
) -> tuple[GuideWindowPanel, object, _ImmediateExecutor]:
    exec_obj = executor or _ImmediateExecutor()
    fdi = 46 if session.demo_bundle.pathway == "mandible" else 16
    session.real_fdi_confirmed = fdi

    def _export_key():
        if constant_key:
            return ("CONST_KEY",)
        return (
            session.demo_mode,
            session.current_real_pose(),
            session.gate.can_export_report(),
            getattr(session, "real_decision_pose", None),
        )

    def _clinic_preview_approved() -> bool:
        if not chairside_export.is_clinic_case(session):
            return True
        return bool(session.gate.can_export_report())

    guide = NS(
        session=session,
        _executor=exec_obj,
        _export_actor=lambda: actor,
        _clinic_preview_approved=_clinic_preview_approved,
        _export_key=_export_key,
        _auto_mode=lambda: True,
        _using_suggestion=lambda: False,
        _insertion_error=None,
        _teeth_and_jaw=lambda _b, _p: (np.zeros((4, 3)), "lower" if fdi >= 30 else "upper"),
        _opt=lambda _k, default: default,
        _registered_mesh=lambda: (np.zeros((3, 3)), np.zeros((1, 3), dtype=int)),
        _options=lambda: NS(),
        _drill_available=lambda: False,
        fields={},
        direction_spins=[],
        margins=[],
        insertion_mode=None,
        opening_side=None,
        decimate_check=NS(connect=lambda *_: None, disconnect=lambda *_: None),
        hugging_check=NS(connect=lambda *_: None, disconnect=lambda *_: None),
        direction=NS(connect=lambda *_: None, disconnect=lambda *_: None, currentNode=lambda: None),
        ios=NS(connect=lambda *_: None, disconnect=lambda *_: None, currentNode=lambda: None),
        rim=NS(connect=lambda *_: None, disconnect=lambda *_: None, currentNode=lambda: None),
        implant_axis=NS(connect=lambda *_: None, disconnect=lambda *_: None, currentNode=lambda: None),
        window=NS(connect=lambda *_: None, disconnect=lambda *_: None, currentNode=lambda: None),
        gingival_marks=NS(connect=lambda *_: None, disconnect=lambda *_: None, currentNode=lambda: None),
        ios_provider=None,
    )

    step = GuideWindowStep()
    step.add_window((0.0, 0.0, 0.0), x_axis_lps=(1.0, 0.0, 0.0), up_axis_lps=(0.0, 0.0, 1.0), fdi=fdi - 1)
    if draft_factory is not None:
        step.prepare_inspection = lambda *a, **k: draft_factory()
    else:
        step.prepare_inspection = lambda *a, **k: _FakeDraft()

    panel = GuideWindowPanel(step=step, guide_provider=lambda: guide)
    panel.widget = object()
    panel.implant_combo = _Combo(fdi)
    panel.window_combo = _Combo(0)
    panel.clearance_spin = NS(value=1.0)
    panel.wall_spin = NS(value=2.6)
    panel.arch_margin_spin = NS(value=16.0)
    panel.size_spins = [NS(value=2.0, blockSignals=lambda _: None, setValue=lambda _: None) for _ in range(3)]
    panel.reference_line = NS(currentNode=lambda: None)
    panel.build_btn = _Btn(True)
    panel.export_btn = _Btn(False)
    panel.info_text = _TextEdit()
    panel._timer = NS(start=lambda: None, stop=lambda: None)
    panel.output_dir_provider = lambda: str(out_dir)
    return panel, guide, exec_obj


def _all_entries(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


# =============================================================================
# P0-1: Unapproved clinic cases (both demo_mode=True and False, lower & upper)
# =============================================================================


@pytest.mark.parametrize("jaw", ["lower", "upper"])
@pytest.mark.parametrize("workflow_mode", ["demo", "audit"])
def test_p0_1_unapproved_clinic_case_locks_ui_and_blocks_build_and_export(jaw, workflow_mode, tmp_path):
    session, _pose = _make_session(jaw=jaw, data_kind=CLINIC_DATA_KIND, workflow_mode=workflow_mode, approve_steps=0)
    dir_calls = []
    panel, guide, exec_obj = _make_window_panel(session, tmp_path)
    panel.output_dir_provider = lambda: (dir_calls.append(1), str(tmp_path))[1]

    # 1. refresh() MUST disable BOTH build_btn and export_btn and show Bước 8/9 notice
    panel.refresh()
    assert panel.build_btn.enabled is False
    assert panel.export_btn.enabled is False
    assert "Bước 8/9" in panel.info_text.text

    # 2. on_build() MUST fail closed BEFORE submitting worker
    msg_build = panel.on_build()
    assert "Không thể tạo máng" in msg_build
    assert len(exec_obj.calls) == 0
    assert panel._build_plan is None and panel._target is None
    assert panel.build_btn.enabled is False and panel.export_btn.enabled is False
    assert _all_entries(tmp_path) == []

    # 3. on_export() with no draft fails closed, never opens folder dialog, writes 0 files
    msg_exp_empty = panel.on_export()
    assert "Không thể tạo máng" in msg_exp_empty
    assert dir_calls == []
    assert _all_entries(tmp_path) == []

    # 4. Exact Opus 5.5 P0-1 repro: forged _draft + matching _preview_key -> MUST still fail closed (0 STL!)
    panel._draft = _FakeDraft("forged")
    panel._preview_key = panel._key(guide)
    panel._build_plan = session.current_real_pose().to_plan()
    msg_exp = panel.on_export()
    panel._poll()
    assert "Không thể tạo máng" in msg_exp
    assert dir_calls == []
    assert len(exec_obj.calls) == 0
    assert panel._draft is None and panel._preview_key is None
    assert panel._build_plan is None and panel._target is None
    assert panel.last_directory is None
    assert panel.build_btn.enabled is False and panel.export_btn.enabled is False
    assert _all_entries(tmp_path) == []


def test_p0_1_missing_actor_on_stub_guide_fails_closed_zero_files(tmp_path):
    """Exact M58_probe_window.py scenario: stub guide with no _export_actor -> fail closed, 0 STL."""
    pose = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, 1.0), 4.0, 10.0, None, "none")
    gate = NS(is_intake_blocked=False, can_export_report=lambda: False)
    session = NS(
        demo_bundle=NS(data_kind=CLINIC_DATA_KIND, is_real=True, pathway="mandible"),
        demo_mode=False,
        layers=NS(mode="clinician"),
        gate=gate,
        is_real_case=lambda: True,
        is_clinic_case=lambda: True,
        current_real_pose=lambda: pose,
        real_decision_pose=None,
        real_inputs={},
        plan_edit=None,
        real_missing=lambda _i: [],
    )
    guide = NS(session=session, _executor=_ImmediateExecutor())
    panel = GuideWindowPanel(guide_provider=lambda: guide)
    panel.export_btn = _Btn(True)
    panel.build_btn = _Btn(True)
    panel._key = lambda _g: "K"
    panel._preview_key = "K"
    panel._draft = _FakeDraft("m58")
    panel.output_dir_provider = lambda: str(tmp_path)

    msg = panel.on_export()
    panel._poll()
    assert "Không thể tạo máng" in msg
    assert panel.last_directory is None
    assert panel._target is None and panel._build_plan is None
    assert panel.build_btn.enabled is False and panel.export_btn.enabled is False
    assert _all_entries(tmp_path) == []


# =============================================================================
# P0-1: Approved Step 9 but real_decision_pose is None or pose dragged/mismatched
# =============================================================================


@pytest.mark.parametrize("tamper", ["no_decision_pose", "moved_pose", "changed_diameter", "changed_graft"])
def test_p0_1_approved_clinic_with_missing_or_mismatched_decision_pose_blocked(tamper, tmp_path):
    with patch.object(real_unlock, "price_list_status", return_value=(None, "")):
        session, pose = _make_session(
            jaw="lower", data_kind=CLINIC_DATA_KIND, workflow_mode="demo", approve_steps=9, set_decision_pose=True
        )
        if tamper == "no_decision_pose":
            session.real_decision_pose = None
        elif tamper == "moved_pose":
            session.real_decision_pose = pose.replaced(platform_lps=(18.0, 24.0, 30.0))
        elif tamper == "changed_diameter":
            session.real_decision_pose = pose.replaced(diameter_mm=5.0)
        elif tamper == "changed_graft":
            session.real_decision_pose = pose.replaced(graft_type="gbr")

        panel, guide, exec_obj = _make_window_panel(session, tmp_path)
        panel.refresh()
        assert panel.build_btn.enabled is False and panel.export_btn.enabled is False

        msg_b = panel.on_build()
        assert "Không thể tạo máng" in msg_b
        assert len(exec_obj.calls) == 0

        panel._draft = _FakeDraft("stale")
        panel._preview_key = panel._key(guide)
        panel._build_plan = pose.to_plan()
        msg_e = panel.on_export()
        panel._poll()
        assert "Không thể tạo máng" in msg_e
        assert panel.last_directory is None
        assert panel._target is None and panel._build_plan is None
        assert _all_entries(tmp_path) == []


# =============================================================================
# P0-1 TOCTOU: Revocation / pose drift during folder dialog OR before _poll rename
# =============================================================================


@pytest.mark.parametrize("mutation", ["revoke_step9", "drag_pose", "clear_decision_pose"])
def test_p0_1_toctou_during_folder_dialog_blocks_before_staging(mutation, tmp_path):
    with patch.object(real_unlock, "price_list_status", return_value=(None, "")):
        session, pose = _make_session(
            jaw="lower", data_kind=CLINIC_DATA_KIND, workflow_mode="demo", approve_steps=9, set_decision_pose=True
        )
        panel, _guide, exec_obj = _make_window_panel(session, tmp_path, constant_key=True)
        panel.refresh()
        assert panel.build_btn.enabled is True

        # Build succeeds while approved
        assert "Đang dựng" in panel.on_build()
        panel._poll()
        assert panel._draft is not None and panel.export_btn.enabled is True
        assert panel._build_plan is not None
        calls_after_build = len(exec_obj.calls)

        # Mutate session WHILE modal folder picker is open
        def _choose_dir_and_tamper() -> str:
            if mutation == "revoke_step9":
                session.gate.record_placement_edit("implant_candidates", DOCTOR)
            elif mutation == "drag_pose":
                moved = pose.replaced(platform_lps=(19.0, 24.0, 30.0))
                session.real_seed = moved
                session.draft_implant_pose = moved
            elif mutation == "clear_decision_pose":
                session.real_decision_pose = None
            return str(tmp_path)

        panel.output_dir_provider = _choose_dir_and_tamper
        msg = panel.on_export()
        panel._poll()
        assert "Không thể tạo máng" in msg
        assert len(exec_obj.calls) == calls_after_build  # export worker NEVER started
        assert panel.last_directory is None
        assert panel._target is None and panel._build_plan is None and panel._temp is None
        assert _all_entries(tmp_path) == []


@pytest.mark.parametrize("mutation", ["revoke_step9", "move_live_pose", "swap_both_to_pose_b", "missing_build_plan"])
def test_p0_1_toctou_before_poll_rename_cleans_staging_and_writes_zero_stl(mutation, tmp_path):
    with patch.object(real_unlock, "price_list_status", return_value=(None, "")):
        session, pose_a = _make_session(
            jaw="lower", data_kind=CLINIC_DATA_KIND, workflow_mode="demo", approve_steps=9, set_decision_pose=True
        )
        # constant_key=True simulates worst case where _preview_key does not detect state drift
        panel, _guide, _exec = _make_window_panel(
            session, tmp_path, executor=_DeferredExecutor(), constant_key=True
        )
        panel.on_build()
        panel._poll()
        assert panel._draft is not None and panel._build_plan is not None

        # Start export while still approved -> worker writes staged guide.stl inside .ivn-windows-*
        msg_start = panel.on_export()
        assert "Đang đo lỗ" in msg_start
        assert panel._job is not None and panel._temp is not None and panel._target is not None
        staged_stl = Path(panel._temp.name) / "inspection" / "guide.stl"
        assert staged_stl.is_file()

        # Tamper AFTER staging write, RIGHT BEFORE _poll() rename!
        if mutation == "revoke_step9":
            session.gate.record_placement_edit("implant_candidates", DOCTOR)
        elif mutation == "move_live_pose":
            pose_b = pose_a.replaced(platform_lps=(17.0, 24.0, 30.0))
            session.real_seed = pose_b
            session.draft_implant_pose = pose_b
        elif mutation == "swap_both_to_pose_b":
            # Even if live pose AND real_decision_pose BOTH became safe pose B,
            # the staged STL was built for pose A (_build_plan != live_plan) -> MUST BLOCK!
            pose_b = pose_a.replaced(platform_lps=(15.5, 24.0, 30.0))
            session.real_seed = pose_b
            session.draft_implant_pose = pose_b
            session.real_decision_pose = pose_b
        elif mutation == "missing_build_plan":
            panel._build_plan = None

        panel._poll()
        assert panel.last_directory is None
        assert panel._target is None and panel._temp is None and panel._build_plan is None
        assert panel._draft is None
        assert panel.step.last_error
        assert not staged_stl.exists()
        assert _all_entries(tmp_path) == []  # 0 STL, 0 metadata.json, 0 staging dirs!


def test_fail_cleans_up_temp_and_target_when_executor_raises(tmp_path):
    with patch.object(real_unlock, "price_list_status", return_value=(None, "")):
        session, _pose = _make_session(
            jaw="lower", data_kind=CLINIC_DATA_KIND, workflow_mode="demo", approve_steps=9, set_decision_pose=True
        )
        panel, guide, _exec = _make_window_panel(session, tmp_path)
        panel.on_build()
        panel._poll()

        def _boom(*_a, **_k):
            raise RuntimeError("executor unavailable")

        guide._executor = NS(submit=_boom)
        msg = panel.on_export()
        assert "executor unavailable" in msg
        assert panel._temp is None and panel._target is None and panel._build_plan is None
        assert _all_entries(tmp_path) == []


# =============================================================================
# Happy paths: Approved clinic case + Demo sample + Synthetic phantom
# =============================================================================


def test_approved_clinic_case_builds_and_exports_successfully(tmp_path):
    with patch.object(real_unlock, "price_list_status", return_value=(None, "")):
        session, _pose = _make_session(
            jaw="lower", data_kind=CLINIC_DATA_KIND, workflow_mode="demo", approve_steps=9, set_decision_pose=True
        )
        panel, _guide, _exec = _make_window_panel(session, tmp_path)
        panel.refresh()
        assert panel.build_btn.enabled is True
        assert panel.export_btn.enabled is False

        msg_b = panel.on_build()
        assert "Đang dựng" in msg_b
        panel._poll()
        assert panel._draft is not None
        assert panel.build_btn.enabled is True and panel.export_btn.enabled is True

        msg_e = panel.on_export()
        assert "Đang đo lỗ" in msg_e
        panel._poll()
        assert panel.last_directory is not None
        assert panel._target is None and panel._temp is None
        assert (panel.last_directory / "guide.stl").is_file()
        assert (panel.last_directory / "metadata.json").is_file()
        assert panel.step.last_export["ok"] is True and panel.step.last_export["marker"] == "draft"


def test_real_anonymized_demo_and_audit_mode_behavior(tmp_path):
    # 1. REAL_ANONYMIZED_CBCT in demo_mode=True with 0 approvals STILL builds & exports (no regression)
    s_demo, _pose = _make_session(jaw="lower", data_kind=REAL_DATA_KIND, workflow_mode="demo", approve_steps=0)
    panel, _guide, _exec = _make_window_panel(s_demo, tmp_path / "demo")
    (tmp_path / "demo").mkdir()
    panel.refresh()
    assert panel.build_btn.enabled is True
    assert "Đang dựng" in panel.on_build()
    panel._poll()
    assert panel.export_btn.enabled is True
    assert "Đang đo lỗ" in panel.on_export()
    panel._poll()
    assert panel.last_directory is not None and (panel.last_directory / "guide.stl").is_file()

    # 2. Same REAL_ANONYMIZED_CBCT in audit mode (demo_mode=False) with 0 approvals MUST block
    s_audit, _pose2 = _make_session(jaw="lower", data_kind=REAL_DATA_KIND, workflow_mode="audit", approve_steps=0)
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    p_audit, g_audit, _ = _make_window_panel(s_audit, audit_dir)
    p_audit.refresh()
    assert p_audit.build_btn.enabled is False and p_audit.export_btn.enabled is False
    assert "Không thể tạo máng" in p_audit.on_build()
    p_audit._draft = _FakeDraft("audit")
    p_audit._preview_key = p_audit._key(g_audit)
    assert "Không thể tạo máng" in p_audit.on_export()
    p_audit._poll()
    assert _all_entries(audit_dir) == []


def test_synthetic_headless_panel_has_no_regression():
    panel = GuideWindowPanel()
    panel._ensure_step().add_window(
        (0.0, 0.0, -1.4), x_axis_lps=(1.0, 0.0, 0.0), up_axis_lps=(0.0, 0.0, 1.0), size_mm=(4.0, 10.0, 4.0)
    )
    assert "Đã dựng máng NHÁP" in panel.on_build()


# =============================================================================
# Adjacent #58 P2 #1: GuideExportPanel._finish_preview plan-match check
# =============================================================================


def test_p2_guide_export_finish_preview_blocks_when_plan_drifts_from_approved(tmp_path, monkeypatch):
    from ImplantVNLib.logic import prosthetic_step
    from ImplantVNLib.logic.guide_export_step import register_guide_export_step

    monkeypatch.setitem(sys.modules, "qt", NS())
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))

    with patch.object(real_unlock, "price_list_status", return_value=(None, "")):
        session, pose_a = _make_session(
            jaw="lower", data_kind=CLINIC_DATA_KIND, workflow_mode="demo", approve_steps=9, set_decision_pose=True
        )
        panel = object.__new__(GuideExportPanel)
        panel.session = session
        panel.step = register_guide_export_step(session)
        panel.pose_provider = session.current_real_pose
        panel.actor_provider = lambda: DOCTOR
        panel.output_dir_provider = lambda: tmp_path
        model = Mock()
        model.GetID.return_value = "IOS"
        model.GetPolyData.return_value.GetMTime.return_value = 1
        model.GetParentTransformNode.return_value.GetMatrixTransformToWorld.return_value = True
        panel.ios_provider = lambda: model
        panel.ios = panel.rim = panel.implant_axis = NS(currentNode=lambda: None)
        panel._preview_future = panel._preview_inputs = panel._preview_plan = panel.last_preview = panel.preview_node = None
        panel._preview_timer = Mock()
        panel.preview_button = Mock()
        panel.export_button = Mock()
        panel.status = Mock()
        panel._place = Mock()
        panel.refresh()

        pub = Mock(return_value=Mock())
        monkeypatch.setattr(prosthetic_step, "publish_mesh", pub)

        # Case A: Submitted _preview_plan differs from approved real_decision_pose -> MUST discard!
        panel._preview_inputs = panel._preview_key()
        assert panel._preview_inputs is not None
        panel._preview_plan = pose_a.replaced(platform_lps=(18.0, 24.0, 30.0)).to_plan()
        panel._preview_future = Future()
        panel._preview_future.set_result(NS(guide=NS(body=NS(vertices=[], faces=[])), metadata=None))
        panel._finish_preview()
        pub.assert_not_called()
        assert panel.preview_node is None and panel.last_preview is None and panel._preview_plan is None

        # Case B: Live pose matches decision pose and _preview_plan matches -> publishes normally
        panel._preview_inputs = panel._preview_key()
        panel._preview_plan = pose_a.to_plan()
        panel._preview_future = Future()
        panel._preview_future.set_result(NS(guide=NS(body=NS(vertices=[], faces=[])), metadata=None))
        panel._finish_preview()
        pub.assert_called_once()
        assert panel.last_preview is not None


# =============================================================================
# Adjacent #58 P2 #2: EditPose.same_as & require_plan_matches_approved metadata
# =============================================================================


def test_p2_edit_pose_same_as_and_plan_match_distinguish_graft_type_and_implant_kind():
    base = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref="REF-4010", graft_type="none")
    same = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, catalog_ref="REF-4010", graft_type="none")
    assert base.same_as(same) is True

    # graft_type differences MUST return False
    for other_graft in ("gbr", "sinus_lift_crestal", "sinus_lift_lateral", "unspecified"):
        diff_graft = base.replaced(graft_type=other_graft)
        assert base.same_as(diff_graft) is False

    # implant_kind differences distinguished when both carry implant_kind; unspecified stays compatible
    plan_std = base.to_plan(kind="standard")
    plan_narrow = base.to_plan(kind="narrow")
    assert base.same_as(plan_std) is True
    assert base.same_as(plan_narrow) is True
    # Two objects carrying different implant_kind disagree via same_as:
    tagged_std = NS(**vars(base), implant_kind="standard")
    tagged_narrow = NS(**vars(base), implant_kind="narrow")
    assert EditPose.same_as(tagged_std, tagged_std) is True
    assert EditPose.same_as(tagged_std, tagged_narrow) is False

    # require_plan_matches_approved rejects graft_type mismatch AND implant_kind mismatch
    session = NS(
        demo_mode=False,
        demo_bundle=NS(data_kind=CLINIC_DATA_KIND),
        is_clinic_case=lambda: True,
        real_decision_pose=base,
        current_real_pose=lambda: base,
    )
    chairside_export.require_plan_matches_approved(session, base.to_plan())
    with pytest.raises(WorkflowGateError):
        chairside_export.require_plan_matches_approved(session, base.replaced(graft_type="gbr").to_plan())

    session_kind = NS(
        demo_mode=False,
        demo_bundle=NS(data_kind=CLINIC_DATA_KIND),
        is_clinic_case=lambda: True,
        real_decision_pose=plan_std,
        current_real_pose=lambda: plan_std,
    )
    chairside_export.require_plan_matches_approved(session_kind, plan_std)
    with pytest.raises(WorkflowGateError):
        chairside_export.require_plan_matches_approved(session_kind, plan_narrow)
