"""Save/Open/Undo/Redo controls and crash-safe autosave recovery UI for the Slicer shell.

The shell binds a baseline after loading a case and routes each completed CAD
operation through record_edit. The same scene adapter applies those snapshots
for normal edits and undo/redo. Its restore path suppresses editor observers so
that rendering a snapshot cannot create an edit or approval.

Crash-recovery checkpoints use ``ivn.session_autosave.SessionAutosaveManager``
with tamper-evident canonical SHA-256 verification, zero-PHI guards, structured
Vietnamese diff previews, explicit human confirmation, and mandatory CS-2
approval reset on recovery restore.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import logging
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

from ivn.session_autosave import (
    AUTOSAVE_ENVELOPE_SCHEMA,
    DEFAULT_MAX_SLOTS,
    AutosaveSnapshot,
    SessionAutosaveError,
    SessionAutosaveManager,
    SessionRecoveryDiff,
    SessionSecurityError,
    compute_session_recovery_diff,
    migrate_session_payload,
    validate_case_key,
)

from ..logic import app_paths
from ..logic.real_sample import CLINIC_DATA_KIND
from ..logic.session_state import (
    CADCommandStack,
    CADState,
    SESSION_SUFFIX,
    SESSION_WORKFLOW_MODES,
    SessionState,
    SessionStateError,
    _content_sha256,
    _decode,
    _decode_gate,
    _encode,
    _encode_gate,
    bundle_reference,
    derive_real_decision_pose,
    load_session,
    load_session_bundle,
    sample_bundle_reference,
    save_session,
)
from ..logic.workflow_gate import WorkflowGateError, assert_human_clinician

_LOGGER = logging.getLogger(__name__)
_CS2_RESET_NOTICE_VI = (
    "Khi khôi phục, xác nhận CS-2 và quyền xuất báo cáo sẽ được đặt lại "
    "để bác sĩ rà soát lại trước khi xuất."
)
_DEFAULT_AUTOSAVE_INTERVAL_MS = 30000
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_V2_ONLY_SESSION_KEYS = ("workflow_mode",)
_V2_ONLY_CAD_KEYS = ("draft_implant_pose", "multi_implant_drafts", "sinus_points_lps", "guide_ui_options")
_MIGRATION_ONLY_KEYS = ("source_content_sha256", "schema_migrations", "autosave_meta", "content_sha256")
_AUTOSAVE_BANNER_QSS = (
    "QFrame#ivnRecoveryBanner { background-color: #1f2937; border: 1px solid #f59e0b; "
    "border-radius: 6px; }"
    "QLabel#ivnRecoveryTitle { color: #fbbf24; font-weight: 600; font-size: 12px; }"
    "QLabel#ivnRecoveryMeta { color: #cbd5e1; font-size: 11px; }"
    "QLabel#ivnRecoveryDiff { color: #f1f5f9; font-size: 11px; }"
    "QLabel#ivnRecoveryWarn { color: #fbbf24; font-size: 11px; font-weight: 600; }"
    "QPushButton#ivnRecoveryRestoreBtn { background-color: #0284c7; color: #ffffff; "
    "border: 1px solid #0ea5e9; border-radius: 4px; padding: 4px 8px; font-weight: 600; }"
    "QPushButton#ivnRecoveryRestoreBtn:disabled { background-color: #334155; color: #94a3b8; "
    "border: 1px solid #475569; }"
    "QPushButton#ivnRecoveryDiscardBtn { background-color: #334155; color: #f1f5f9; "
    "border: 1px solid #475569; border-radius: 4px; padding: 4px 8px; }"
)
_AUTOSAVE_STATUS_QSS = "QLabel#ivnAutosaveStatus { color: #94a3b8; font-size: 11px; }"
_AUTOSAVE_STATUS_WARN_QSS = "QLabel#ivnAutosaveStatus { color: #fbbf24; font-size: 11px; }"
_AUTOSAVE_STATUS_OK_QSS = "QLabel#ivnAutosaveStatus { color: #34d399; font-size: 11px; }"


@dataclass(frozen=True)
class RecoveryState:
    """Immutable view-model for a verified unrecovered crash checkpoint."""

    case_key: str
    snapshot: AutosaveSnapshot
    diff: SessionRecoveryDiff
    extra_changes_vi: Tuple[str, ...]
    migrated_from_version: Optional[int]
    used_fallback_slot: bool
    sha256_short: str
    timestamp_display_vi: str
    summary_lines_vi: Tuple[str, ...]
    summary_vi: str
    has_live_unsaved_edits: bool
    cs2_reset_notice_vi: str = _CS2_RESET_NOTICE_VI


def _short_sha256(digest: Any) -> str:
    if type(digest) is str and _SHA256_HEX_RE.fullmatch(digest) is not None:
        return f"{digest[:8]} · cuối {digest[-8:]}"
    return "không hợp lệ"


def _parse_utc_dt(iso_utc: Any) -> Optional[datetime]:
    if type(iso_utc) is not str or not iso_utc.strip():
        return None
    text = iso_utc.strip()
    norm = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc_display(iso_utc: Any) -> str:
    dt = _parse_utc_dt(iso_utc)
    if dt is None:
        return "không rõ thời điểm"
    return dt.strftime("%d/%m/%Y lúc %H:%M:%S UTC")


def _format_utc_time_only(iso_utc: Any) -> str:
    dt = _parse_utc_dt(iso_utc)
    if dt is None:
        return "không rõ thời điểm"
    return dt.strftime("%H:%M:%S UTC")


def _default_autosave_root() -> Optional[Path]:
    """Resolve rolling autosave root without polluting OS folders during offline tests."""
    override = os.environ.get("DIBIX_AUTOSAVE_DIR", "").strip()
    if override:
        if "\x00" in override:
            return None
        return Path(os.path.expanduser(override))
    try:
        resolved = app_paths.resolve_app_paths()
    except (OSError, ValueError):
        return None
    if resolved is not None:
        return resolved.tmp_dir / "autosave"
    slicer_mod = sys.modules.get("slicer")
    if slicer_mod is not None and getattr(slicer_mod, "app", None) is not None:
        if sys.platform == "win32":
            local_app = os.environ.get("LOCALAPPDATA", "").strip()
            base = Path(local_app) if local_app else Path.home() / "AppData" / "Local"
            return base / "DIBIXStudio" / "autosave"
        if sys.platform == "darwin":
            return Path.home() / "Library" / "Application Support" / "DIBIXStudio" / "autosave"
        xdg = os.environ.get("XDG_DATA_HOME", "").strip()
        base = Path(xdg) if xdg else Path.home() / ".local" / "share"
        return base / "DIBIXStudio" / "autosave"
    return None


def _resolve_autosave_case_key(state: SessionState, bundle: Any = None) -> Optional[str]:
    """Return a deterministic zero-PHI case key accepted by ``ivn.session_autosave``."""
    candidate: Optional[str] = None
    if state.data_kind == CLINIC_DATA_KIND:
        candidate = state.bundle_ref
    elif type(state.bundle_ref) is str and state.bundle_ref.startswith("sample:"):
        candidate = state.bundle_ref[len("sample:"):]
    else:
        bundle_key = getattr(bundle, "case_key", None)
        if state.data_kind != "SYNTHETIC_PHANTOM" and type(bundle_key) is str and bundle_key.strip():
            candidate = bundle_key.strip()
        else:
            candidate = state.case_id
    if not candidate:
        return None
    try:
        return validate_case_key(candidate)
    except SessionSecurityError:
        return None


def _to_json_value(obj: Any) -> Any:
    if obj is None or type(obj) is bool or type(obj) is int or type(obj) is float or type(obj) is str:
        return obj
    if type(obj) is list or type(obj) is tuple:
        return [_to_json_value(x) for x in obj]
    if type(obj) is dict:
        return {k: _to_json_value(v) for k, v in obj.items()}
    return obj


def _sanitize_payload_for_autosave(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a ``session_state._encode`` dict into strict zero-PHI autosave JSON form."""
    out = _to_json_value(payload)
    if type(out) is not dict:
        raise SessionStateError("Dữ liệu phiên tự lưu không hợp lệ.")
    cad = out.get("cad")
    if type(cad) is dict:
        guide_opts = cad.get("guide_ui_options")
        if type(guide_opts) is dict and type(guide_opts.get("fields")) is dict:
            guide_opts["fields"] = {
                k: v for k, v in sorted(guide_opts["fields"].items()) if v != ""
            }
        multi_rows = cad.get("multi_implant_drafts")
        if type(multi_rows) is list:
            clean_rows: List[Any] = []
            for row in multi_rows:
                if type(row) is dict:
                    item = dict(row)
                    if item.get("kit_ref") == "":
                        item["kit_ref"] = None
                    if item.get("sleeve_ref") == "":
                        item["sleeve_ref"] = None
                    clean_rows.append(item)
                else:
                    clean_rows.append(row)
            cad["multi_implant_drafts"] = clean_rows
    return out


def _verify_embedded_content_sha256(raw: Dict[str, Any]) -> None:
    if "content_sha256" not in raw:
        return
    check_copy = deepcopy(raw)
    recorded = check_copy.pop("content_sha256")
    if type(recorded) is not str or recorded != _content_sha256(check_copy):
        raise SessionStateError("SHA-256 nội dung bản tự lưu không khớp.")


def _restore_payload_from_autosave(
    snapshot: AutosaveSnapshot,
    path_for_decode: Path,
) -> SessionState:
    """Validate, migrate (v1 -> v2 if needed), and decode an autosave snapshot strictly."""
    raw_in = deepcopy(snapshot.payload)
    if type(raw_in) is not dict:
        raise SessionStateError("Nội dung bản tự lưu không hợp lệ.")
    _verify_embedded_content_sha256(raw_in)
    if snapshot.payload_schema_version == 1:
        if any(k in raw_in for k in _V2_ONLY_SESSION_KEYS):
            raise SessionStateError("Bản tự lưu v1 chứa khóa v2 không hợp lệ.")
        raw_cad = raw_in.get("cad")
        if type(raw_cad) is dict and any(k in raw_cad for k in _V2_ONLY_CAD_KEYS):
            raise SessionStateError("Bản tự lưu v1 chứa trường CAD v2 không hợp lệ.")
    migrated = migrate_session_payload(raw_in)
    out = deepcopy(migrated)
    for key in _MIGRATION_ONLY_KEYS:
        out.pop(key, None)
    if snapshot.payload_schema_version == 1:
        out.setdefault("workflow_mode", "audit")
        cad = out.get("cad")
        if type(cad) is dict:
            cad.setdefault("draft_implant_pose", None)
            cad.setdefault("multi_implant_drafts", [])
            cad.setdefault("sinus_points_lps", {"seed": None, "site": None})
            cad.setdefault("guide_ui_options", None)
    cad_out = out.get("cad")
    if type(cad_out) is dict and type(cad_out.get("multi_implant_drafts")) is list:
        fixed_rows: List[Any] = []
        for row in cad_out["multi_implant_drafts"]:
            if type(row) is dict:
                item = dict(row)
                if item.get("kit_ref") is None:
                    item["kit_ref"] = ""
                if item.get("sleeve_ref") is None:
                    item["sleeve_ref"] = ""
                fixed_rows.append(item)
            else:
                fixed_rows.append(row)
        cad_out["multi_implant_drafts"] = fixed_rows
    return _decode(out, path_for_decode)


def _norm_compare(obj: Any) -> Any:
    if obj is None or type(obj) is bool or type(obj) is str:
        return obj
    if type(obj) is int or type(obj) is float:
        num = float(obj)
        return num if math.isfinite(num) else None
    if type(obj) is list or type(obj) is tuple:
        return [_norm_compare(x) for x in obj]
    if type(obj) is dict:
        return {k: _norm_compare(v) for k, v in sorted(obj.items())}
    return obj


def _norm_guide_options(opts: Any) -> Any:
    if type(opts) is not dict:
        return None
    out = _norm_compare(opts)
    if type(out) is dict and type(out.get("fields")) is dict:
        out["fields"] = {k: v for k, v in sorted(out["fields"].items()) if v != ""}
    return out


def _pose_disp_mm(old_pose: Any, new_pose: Any) -> Optional[float]:
    if type(old_pose) is not dict or type(new_pose) is not dict:
        return None
    p0 = old_pose.get("platform_lps")
    p1 = new_pose.get("platform_lps")
    if type(p0) not in (list, tuple) or type(p1) not in (list, tuple) or len(p0) != 3 or len(p1) != 3:
        return None
    try:
        d = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(p0, p1)))
    except (TypeError, ValueError):
        return None
    return d if math.isfinite(d) else None


def _extra_v2_diff_flags(
    base_payload: Optional[Dict[str, Any]],
    auto_payload: Dict[str, Any],
) -> Tuple[Dict[str, bool], Tuple[str, ...]]:
    """Detect zero-PHI changes in v2 shell fields not directly scored by ``ivn.session_autosave``."""
    base = base_payload if type(base_payload) is dict else {}
    base_cad = base.get("cad") if type(base.get("cad")) is dict else {}
    auto_cad = auto_payload.get("cad") if type(auto_payload.get("cad")) is dict else {}

    labels: List[str] = []
    flags = {
        "draft_pose": False,
        "multi_implants": False,
        "sinus": False,
        "guide_ui_options": False,
    }

    old_draft = base_cad.get("draft_implant_pose")
    new_draft = auto_cad.get("draft_implant_pose")
    if _norm_compare(old_draft) != _norm_compare(new_draft):
        flags["draft_pose"] = True
        disp = _pose_disp_mm(old_draft, new_draft)
        if disp is not None and disp > 1e-6:
            labels.append(f"dịch chuyển vị trí implant nháp ({disp:.2f} mm)")
        else:
            labels.append("thay đổi vị trí implant nháp")

    old_multi = base_cad.get("multi_implant_drafts")
    new_multi = auto_cad.get("multi_implant_drafts")
    old_multi_list = old_multi if type(old_multi) is list else []
    new_multi_list = new_multi if type(new_multi) is list else []
    if _norm_compare(old_multi_list) != _norm_compare(new_multi_list):
        flags["multi_implants"] = True
        labels.append(f"thay đổi danh sách đa implant ({len(old_multi_list)} → {len(new_multi_list)} trụ)")

    old_sinus = base_cad.get("sinus_points_lps")
    new_sinus = auto_cad.get("sinus_points_lps")
    norm_old_sinus = {"seed": None, "site": None} if old_sinus is None else _norm_compare(old_sinus)
    norm_new_sinus = {"seed": None, "site": None} if new_sinus is None else _norm_compare(new_sinus)
    if norm_old_sinus != norm_new_sinus:
        flags["sinus"] = True
        labels.append("thay đổi điểm mốc xoang hàm")

    old_gopts = _norm_guide_options(base_cad.get("guide_ui_options"))
    new_gopts = _norm_guide_options(auto_cad.get("guide_ui_options"))
    if old_gopts != new_gopts:
        flags["guide_ui_options"] = True
        labels.append("thay đổi thông số giao diện máng hướng dẫn")

    if "current_step" in base and "current_step" in auto_payload:
        if base.get("current_step") != auto_payload.get("current_step"):
            old_step = base.get("current_step")
            new_step = auto_payload.get("current_step")
            if type(old_step) is int and type(new_step) is int:
                labels.append(f"thay đổi bước hiện tại (Bước {old_step} → Bước {new_step})")

    if "site_fdi" in base and "site_fdi" in auto_payload and base.get("site_fdi") != auto_payload.get("site_fdi"):
        old_fdi = base.get("site_fdi")
        new_fdi = auto_payload.get("site_fdi")
        old_txt = f"FDI-{old_fdi}" if type(old_fdi) is int else "chưa chọn"
        new_txt = f"FDI-{new_fdi}" if type(new_fdi) is int else "chưa chọn"
        labels.append(f"thay đổi vị trí răng ({old_txt} → {new_txt})")

    if "workflow_mode" in base and "workflow_mode" in auto_payload:
        if base.get("workflow_mode") != auto_payload.get("workflow_mode"):
            labels.append("thay đổi chế độ làm việc")

    return flags, tuple(labels)


def _build_recovery_state(
    case_key: str,
    snapshot: AutosaveSnapshot,
    baseline_payload: Optional[Dict[str, Any]],
    *,
    has_live_unsaved_edits: bool,
) -> RecoveryState:
    diff = compute_session_recovery_diff(baseline_payload, snapshot.payload)
    extra_flags, extra_vi = _extra_v2_diff_flags(baseline_payload, snapshot.payload)

    lines: List[str] = []
    if diff.added_implants:
        lines.append(f"• Thêm {len(diff.added_implants)} implant: {', '.join(diff.added_implants)}")
    if diff.removed_implants:
        lines.append(f"• Xóa {len(diff.removed_implants)} implant: {', '.join(diff.removed_implants)}")
    if diff.moved_implants_mm:
        moved_txt = ", ".join(
            f"{k} ({v:.3f} mm)" if v < 0.01 else f"{k} ({v:.2f} mm)"
            for k, v in sorted(diff.moved_implants_mm.items())
        )
        lines.append(f"• Dịch chuyển implant: {moved_txt}")
    if diff.sleeve_or_kit_changed:
        lines.append("• Thay đổi sleeve hoặc bộ kit")
    if diff.guide_options_changed:
        lines.append("• Thay đổi tùy chọn máng hướng dẫn")
    if diff.provenance_changed:
        lines.append("• Thay đổi dữ liệu nguồn CBCT / IOS")
    if diff.registration_changed:
        lines.append("• Thay đổi ma trận đăng ký hoặc chỉ số RMS")
    if diff.canal_changed:
        lines.append("• Thay đổi ống thần kinh")
    if diff.review_lock_changed:
        lines.append("• Thay đổi trạng thái ReviewGraph hoặc khóa lâm sàng")
    for item in extra_vi:
        if extra_flags["guide_ui_options"] and diff.guide_options_changed and "máng hướng dẫn" in item:
            continue
        lines.append(f"• {item[:1].upper()}{item[1:]}")
    if not lines:
        lines.append("• Không phát hiện khác biệt hình học hoặc tùy chọn so với bản đã lưu.")

    summary_vi = diff.summary_vi
    if extra_vi:
        summary_vi = f"{summary_vi} Bổ sung: {'; '.join(extra_vi)}."

    migrated_from = 1 if snapshot.payload_schema_version == 1 else None
    return RecoveryState(
        case_key=case_key,
        snapshot=snapshot,
        diff=diff,
        extra_changes_vi=extra_vi,
        migrated_from_version=migrated_from,
        used_fallback_slot=snapshot.slot_index > 0,
        sha256_short=_short_sha256(snapshot.payload_sha256),
        timestamp_display_vi=_format_utc_display(snapshot.saved_utc),
        summary_lines_vi=tuple(lines),
        summary_vi=summary_vi,
        has_live_unsaved_edits=bool(has_live_unsaved_edits),
    )


def _reset_cs2_approvals_for_recovery(
    state: SessionState,
    diff: SessionRecoveryDiff,
    extra_flags: Dict[str, bool],
    actor: str,
) -> SessionState:
    """Enforce mandatory CS-2 approval reset when restoring from a crash autosave."""
    clinician = assert_human_clinician(actor, action="khôi phục phiên sau sự cố")
    gate = _decode_gate(_encode_gate(state.gate))
    graph = gate.graph

    targets = set()
    if diff.registration_changed:
        targets.add("registration")
    if diff.canal_changed:
        targets.add("anatomy_canal")
    if extra_flags.get("sinus"):
        targets.add("anatomy_sinus")
    if (
        diff.added_implants
        or diff.removed_implants
        or diff.moved_implants_mm
        or diff.sleeve_or_kit_changed
        or extra_flags.get("draft_pose")
        or extra_flags.get("multi_implants")
    ):
        targets.add("implant_candidates")
    if "approved_plan" in graph.a:
        targets.add("approved_plan")

    for aid in list(graph.a):
        if aid in targets and graph.a[aid].state == "approved":
            graph.new_version(aid, by=clinician, state="edited_by_clinician")

    # Even if an artifact was already unapproved, force explicit confirmation flags and drop consultation mode.
    cad = replace(state.cad, user_edited=True, requires_doctor_confirmation=True)
    workflow_mode = "audit" if state.workflow_mode == "patient_consultation" else state.workflow_mode
    return replace(state, gate=gate, cad=cad, workflow_mode=workflow_mode)


def _qt_confirm_dialog(parent: Any, title: str, message: str) -> bool:
    """Fail-closed confirmation prompt defaulting to ``No`` in PythonQt/PyQt."""
    try:
        import qt  # type: ignore
    except ImportError:
        return False
    msg_box = getattr(qt, "QMessageBox", None)
    question_fn = getattr(msg_box, "question", None) if msg_box is not None else None
    if not callable(question_fn):
        return False
    yes_btn = getattr(msg_box, "Yes", None)
    no_btn = getattr(msg_box, "No", None)
    if yes_btn is None or no_btn is None:
        std = getattr(msg_box, "StandardButton", None)
        if std is not None:
            yes_btn = getattr(std, "Yes", None)
            no_btn = getattr(std, "No", None)
    if yes_btn is None or no_btn is None:
        return False
    ans = question_fn(parent, title, message, yes_btn | no_btn, no_btn)
    return ans == yes_btn


def _session_workflow_mode(session: Any) -> str:
    layers = getattr(session, "layers", None)
    if getattr(layers, "mode", "clinician") == "patient_consultation":
        return "patient_consultation"
    is_clinic = getattr(session, "is_clinic_case", None)
    if callable(is_clinic) and is_clinic():
        return "audit"
    mode = getattr(session, "workflow_mode", "audit")
    return "demo" if mode == "demo" else "audit"


def capture_shell_session(session: Any, path: Path, bundle_dir: Path, cad: CADState) -> SessionState:
    """Capture the live shell gate, navigation and FDI alongside the CAD snapshot."""
    bundle = session.demo_bundle
    if bundle is None:
        raise SessionStateError("Chưa nạp ca để lưu phiên.")
    try:
        ref = bundle_reference(path, bundle_dir)
    except SessionStateError:
        sample_ref = None
        if getattr(bundle, "data_kind", None) != CLINIC_DATA_KIND:
            sample_ref = sample_bundle_reference(getattr(bundle, "case_key", None), bundle_dir)
        if sample_ref is None:
            raise
        ref = sample_ref
    wf = _session_workflow_mode(session)
    if (
        wf == "demo"
        and getattr(session, "is_real_case", lambda: False)()
        and getattr(session, "real_seed", None) is None
        and getattr(session, "draft_implant_pose", None) is not None
        and cad.draft_implant_pose is None
    ):
        cad = replace(cad, draft_implant_pose=session.draft_implant_pose)
    live_multi = tuple(getattr(session, "multi_implant_drafts", ()))
    if live_multi and not cad.multi_implant_drafts:
        cad = replace(cad, multi_implant_drafts=live_multi)
    return SessionState(
        case_id=session.case_id,
        data_kind=bundle.data_kind,
        bundle_ref=ref,
        gate=session.gate,
        cad=cad,
        current_step=session.current_step,
        site_fdi=session.site_fdi,
        real_fdi_confirmed_by=session.real_fdi_confirmed_by,
        workflow_mode=wf,
    )


def restore_shell_session(session: Any, state: SessionState, bundle: Any, scene: Any = None) -> None:
    """Bind verified metadata to ShellSession before applying CAD to the new scene.

    The caller stages the new scene and resets panel-local state for the new
    bundle. Registration QC and derived outputs are rebuilt by their editors.
    """
    wf = state.workflow_mode if state.workflow_mode in SESSION_WORKFLOW_MODES else "audit"
    want_patient = wf == "patient_consultation"
    target_wf = "demo" if (wf == "demo" and state.data_kind != CLINIC_DATA_KIND) else "audit"
    session.switch_mode("clinician")
    if hasattr(session, "set_workflow_mode"):
        session.set_workflow_mode(target_wf)
    if getattr(bundle, "is_real", False):
        session.load_real_bundle(bundle, scene)
    else:
        session.load_demo_bundle(bundle, scene)
    session.case_dir = None  # Drop the workstation-local case directory from the previous case.
    session.last_reslice = None
    session.gate = state.gate
    if hasattr(session, "_sync_gate_preview_mode"):
        session._sync_gate_preview_mode(bundle)
    session.gate.set_read_only_mode(False)
    session.site_fdi = state.site_fdi
    if state.real_fdi_confirmed_by is not None:
        session.real_fdi_confirmed = state.site_fdi
        session.real_fdi_confirmed_by = state.real_fdi_confirmed_by
    # Never restore _decision_inputs; force live safety evaluation before export.
    session._decision_inputs = None
    session._demo_panel_actor = None
    is_clinic = state.data_kind == CLINIC_DATA_KIND
    if getattr(session, "demo_mode", False) and not is_clinic and state.cad.draft_implant_pose is not None:
        session.draft_implant_pose = state.cad.draft_implant_pose
    else:
        session.draft_implant_pose = None
    session.multi_implant_drafts = tuple(state.cad.multi_implant_drafts)
    session.real_decision_pose = derive_real_decision_pose(state, bundle=bundle)
    if session.step_available(state.current_step):
        session.select_step(state.current_step)
    if want_patient and session.gate.can_enter_patient_mode():
        session.switch_mode("patient_consultation")


def _set_size_policy_wrap(qt_mod: Any, widget: Any) -> None:
    sp = getattr(qt_mod, "QSizePolicy", None)
    if sp is None or not hasattr(widget, "setSizePolicy"):
        return
    horiz = getattr(sp, "Ignored", None)
    if horiz is None:
        horiz = getattr(sp, "Expanding", None)
    vert = getattr(sp, "Preferred", None)
    if horiz is not None and vert is not None:
        widget.setSizePolicy(horiz, vert)


def _set_word_wrap(widget: Any) -> None:
    if hasattr(widget, "setWordWrap"):
        widget.setWordWrap(True)


def _set_object_name(widget: Any, name: str) -> None:
    if hasattr(widget, "setObjectName"):
        widget.setObjectName(name)


def _set_style_sheet(widget: Any, qss: str) -> None:
    if hasattr(widget, "setStyleSheet"):
        widget.setStyleSheet(qss)


def _set_margins_spacing(layout: Any, margins: Tuple[int, int, int, int], spacing: int) -> None:
    if hasattr(layout, "setContentsMargins"):
        layout.setContentsMargins(*margins)
    if hasattr(layout, "setSpacing"):
        layout.setSpacing(spacing)


def _is_timer_active(timer: Any) -> bool:
    if timer is None:
        return False
    active = getattr(timer, "isActive", None)
    if callable(active):
        return bool(active())
    return bool(active)


class SessionPanel:
    """Connect the controls to a shell's case lifecycle and MRML adapters.

    capture(path, cad) reads the current shell metadata. install(state, bundle)
    installs the already verified bundle, gate and CAD state as a unit. In
    particular, the host should apply the saved state without invoking editing
    callbacks and should run ordinary case/scene gating before showing any
    restored data. apply_cad(cad) applies a discrete snapshot to the current
    case with editor observers suppressed.
    """

    def __init__(
        self, *,
        capture: Callable[[Path, CADState], SessionState],
        install: Callable[[SessionState, Any], None],
        apply_cad: Callable[[CADState], None],
        actor_provider: Callable[[], str],
        status: Callable[[str], None],
        before_action: Optional[Callable[[], None]] = None,
        has_pending: Optional[Callable[[], bool]] = None,
        refresh: Optional[Callable[[], None]] = None,
        can_edit: Optional[Callable[[], bool]] = None,
        live_gate: Optional[Callable[[], Any]] = None,
        default_dir_provider: Optional[Callable[[], Optional[Path]]] = None,
        autosave_manager: Optional[Any] = None,
        autosave_dir_provider: Optional[Callable[[], Optional[Path]]] = None,
        autosave_payload_provider: Optional[Callable[[CADState], Dict[str, Any]]] = None,
        case_key_provider: Optional[Callable[[SessionState], Optional[str]]] = None,
        recovery_bundle_loader: Optional[Callable[[SessionState, AutosaveSnapshot], Any]] = None,
        confirm_recovery: Optional[Callable[[str, str], bool]] = None,
        autosave_interval_ms: int = _DEFAULT_AUTOSAVE_INTERVAL_MS,
        after_recovery_install: Optional[Callable[[], None]] = None,
        is_dirty_provider: Optional[Callable[[], bool]] = None,
        open_async: Optional[Callable[[Path], Any]] = None,
        is_busy: Optional[Callable[[], bool]] = None,
    ) -> None:
        self._capture = capture
        self._install = install
        self._apply_cad = apply_cad
        self._actor = actor_provider
        self._status = status
        self._before_action = before_action
        self._has_pending = has_pending
        self._refresh_shell = refresh
        self._can_edit = can_edit
        self._open_async = open_async
        self._is_busy = is_busy
        # Returns the gate of the case currently shown. Commands may only touch the bound case.
        self._live_gate = live_gate
        self._default_dir_provider = default_dir_provider
        self._autosave_manager_override = autosave_manager
        self._autosave_dir_provider = autosave_dir_provider
        self._autosave_payload_provider = autosave_payload_provider
        self._case_key_provider = case_key_provider
        self._recovery_bundle_loader = recovery_bundle_loader
        self._confirm_recovery = confirm_recovery
        self._autosave_interval_ms = max(0, int(autosave_interval_ms))
        self._after_recovery_install = after_recovery_install
        self._is_dirty_provider = is_dirty_provider

        self._stack: Optional[CADCommandStack] = None
        self._bound: Optional[SessionState] = None
        self._autosave_manager: Optional[Any] = autosave_manager
        self._autosave_case_key: Optional[str] = None
        self._baseline_payload: Optional[Dict[str, Any]] = None
        self._last_saved_path: Optional[Path] = None
        self._last_checkpoint_utc: Optional[str] = None
        self._last_checkpoint_sha256: Optional[str] = None
        self._last_autosave_error: Optional[str] = None
        self._dirty_since_save: bool = False
        self._pending_recovery: Optional[RecoveryState] = None
        self._autosave_timer: Any = None

        self.widget: Any = None
        self._button_row: Any = None
        self._edit_row: Any = None
        self._buttons: dict[str, Any] = {}
        self._autosave_status_label: Any = None
        self._recovery_banner: Any = None
        self._recovery_meta_label: Any = None
        self._recovery_diff_label: Any = None
        self._recovery_warning_label: Any = None
        self._recovery_restore_btn: Any = None
        self._recovery_discard_btn: Any = None
        self.setup_button: Any = None
        self.setup_dialog: Any = None

    @property
    def pending_recovery(self) -> Optional[RecoveryState]:
        return self._pending_recovery

    @property
    def last_checkpoint_sha256(self) -> Optional[str]:
        return self._last_checkpoint_sha256

    @property
    def last_checkpoint_utc(self) -> Optional[str]:
        return self._last_checkpoint_utc

    @property
    def has_unsaved_changes(self) -> bool:
        return self._dirty_since_save

    def _has_live_edits(self) -> bool:
        if self._dirty_since_save:
            return True
        if callable(self._is_dirty_provider):
            try:
                return bool(self._is_dirty_provider())
            except Exception as exc:  # noqa: BLE001 - fail conservatively by warning clinician
                _LOGGER.debug("is_dirty_provider failed (%s)", type(exc).__name__)
                return True
        return False

    def _resolve_case_key(self, state: SessionState) -> Optional[str]:
        if callable(self._case_key_provider):
            try:
                raw_key = self._case_key_provider(state)
            except Exception as exc:  # noqa: BLE001 - fail closed without leaking identifiers
                _LOGGER.debug("case_key_provider failed (%s)", type(exc).__name__)
                return None
            if type(raw_key) is str and raw_key.strip():
                try:
                    return validate_case_key(raw_key.strip())
                except SessionSecurityError:
                    return None
        return _resolve_autosave_case_key(state)

    def _resolve_manager_for_case(self, case_key: Optional[str]) -> Optional[Any]:
        if self._autosave_manager_override is not None:
            return self._autosave_manager_override
        if case_key is None or self._autosave_dir_provider is None:
            return None
        try:
            root = self._autosave_dir_provider()
        except Exception as exc:  # noqa: BLE001 - fail closed on invalid autosave root
            _LOGGER.warning("Autosave directory lookup failed (%s)", type(exc).__name__)
            self._last_autosave_error = "AUTOSAVE_DIR_UNAVAILABLE"
            return None
        if root is None:
            return None
        try:
            safe_key = validate_case_key(case_key)
            return SessionAutosaveManager(Path(root) / safe_key, max_slots=DEFAULT_MAX_SLOTS)
        except (SessionAutosaveError, OSError, ValueError) as exc:
            _LOGGER.warning("Autosave manager init failed (%s)", type(exc).__name__)
            self._last_autosave_error = "AUTOSAVE_INIT_FAILED"
            return None

    def _build_baseline_payload(self, state: SessionState) -> Optional[Dict[str, Any]]:
        if self._autosave_manager is None or self._autosave_case_key is None:
            return None
        try:
            if callable(self._autosave_payload_provider):
                raw = self._autosave_payload_provider(state.cad)
            else:
                raw = _encode(state)
            return _sanitize_payload_for_autosave(raw)
        except (SessionStateError, SessionAutosaveError, OSError, ValueError, TypeError) as exc:
            _LOGGER.debug("Autosave baseline capture skipped (%s)", type(exc).__name__)
            return None

    def _start_autosave_timer(self) -> None:
        timer = self._autosave_timer
        if timer is None or self._autosave_interval_ms <= 0:
            return
        if self._autosave_manager is None or self._autosave_case_key is None or not self.is_bound_to_live():
            return
        if not _is_timer_active(timer) and hasattr(timer, "start"):
            timer.start(self._autosave_interval_ms)

    def _stop_autosave_timer(self) -> None:
        timer = self._autosave_timer
        if timer is not None and hasattr(timer, "stop"):
            timer.stop()

    def bind_case(self, state: SessionState) -> None:
        """Start a fresh command history after an ordinary bundle load."""
        self._stop_autosave_timer()
        self._stack = CADCommandStack(state.cad, state.gate, self._apply_cad)
        self._bound = state
        self._last_saved_path = None
        self._dirty_since_save = False
        self._last_checkpoint_utc = None
        self._last_checkpoint_sha256 = None
        self._last_autosave_error = None
        self._pending_recovery = None
        self._autosave_case_key = self._resolve_case_key(state)
        self._autosave_manager = self._resolve_manager_for_case(self._autosave_case_key)
        self._baseline_payload = self._build_baseline_payload(state)
        self.check_for_recovery(notify=True)
        self._start_autosave_timer()
        self.refresh()

    def unbind(self) -> None:
        """Detach the active case without clearing an undecided crash-recovery sentinel."""
        self._stop_autosave_timer()
        self._stack = self._bound = None
        self._pending_recovery = None
        self._baseline_payload = None
        self._last_saved_path = None
        self._autosave_case_key = None
        self._autosave_manager = self._autosave_manager_override
        self._dirty_since_save = False
        self._last_checkpoint_utc = None
        self._last_checkpoint_sha256 = None
        self._last_autosave_error = None
        self.refresh()

    def dispose(self) -> None:
        """Stop background autosave timer during module cleanup."""
        self._stop_autosave_timer()
        self._autosave_timer = None

    def _active(self) -> CADCommandStack:
        if self._stack is None:
            raise SessionStateError("Chưa nạp ca.")
        return self._stack

    def _assert_editable(self) -> None:
        if self._can_edit is not None and not self._can_edit():
            raise SessionStateError("Phiên CAD đang ở chế độ chỉ đọc.")

    def is_bound_to_live(self) -> bool:
        """True only while the command history belongs to the gate of the case on screen."""
        if self._stack is None or self._bound is None:
            return False
        return self._live_gate is None or self._bound.gate is self._live_gate()

    def _assert_bound(self) -> None:
        # P1-3: never replay case A's history on case B (failed open, swapped gate).
        self._active()
        if not self.is_bound_to_live():
            raise SessionStateError("Ca đang mở đã thay đổi. Cần gắn lại bộ điều khiển phiên.")

    @property
    def current_cad(self) -> CADState:
        """Return a detached baseline for the next editor command."""
        return self._active().current

    def checkpoint_autosave(self, *, force: bool = False) -> Optional[AutosaveSnapshot]:
        """Persist a verified rolling SHA-256 snapshot without breaking live CAD edits."""
        if not self.is_bound_to_live():
            return None
        if self._can_edit is not None and not self._can_edit():
            return None
        if self._pending_recovery is not None:
            # Never rotate over or evict an unreviewed crash snapshot before clinician decides.
            self.refresh()
            return None
        if not force and not self._dirty_since_save:
            return None
        manager = self._autosave_manager
        case_key = self._autosave_case_key
        if manager is None or case_key is None or self._bound is None:
            return None
        try:
            cad = self._active().current
            if callable(self._autosave_payload_provider):
                raw_payload = self._autosave_payload_provider(cad)
            else:
                raw_payload = _encode(replace(self._bound, cad=cad))
            clean_payload = _sanitize_payload_for_autosave(raw_payload)
            snap = manager.save_snapshot(case_key, clean_payload)
        except (SessionAutosaveError, SessionStateError, OSError, ValueError, TypeError) as exc:
            self._last_autosave_error = "AUTOSAVE_FAILED"
            _LOGGER.warning("Autosave checkpoint failed (%s)", type(exc).__name__)
            self.refresh()
            return None
        self._last_checkpoint_utc = snap.saved_utc
        self._last_checkpoint_sha256 = snap.payload_sha256
        self._last_autosave_error = None
        self.refresh()
        return snap

    def check_for_recovery(self, *, notify: bool = True) -> Optional[RecoveryState]:
        """Detect an unrecovered crash snapshot and populate the diff preview state."""
        manager = self._autosave_manager
        case_key = self._autosave_case_key
        if manager is None or case_key is None:
            self._pending_recovery = None
            self.refresh()
            return None
        try:
            if not manager.has_unrecovered_crash(case_key):
                self._pending_recovery = None
                self.refresh()
                return None
            snap = manager.find_latest_recoverable_snapshot(case_key)
            if snap is None or snap.schema != AUTOSAVE_ENVELOPE_SCHEMA:
                self._pending_recovery = None
                self.refresh()
                return None
            rec = _build_recovery_state(
                case_key,
                snap,
                self._baseline_payload,
                has_live_unsaved_edits=self._has_live_edits(),
            )
        except (SessionAutosaveError, SessionStateError, OSError, ValueError, TypeError) as exc:
            self._pending_recovery = None
            self._last_autosave_error = "RECOVERY_CHECK_FAILED"
            _LOGGER.warning("Autosave recovery check failed (%s)", type(exc).__name__)
            self.refresh()
            return None
        self._pending_recovery = rec
        self._last_autosave_error = None
        self.refresh()
        if notify:
            self._status(
                f"Phát hiện bản tự lưu sau sự cố ({rec.timestamp_display_vi}, SHA-256 đã xác minh). "
                "Mở mục 'Phiên ca: Lưu / Mở / Hoàn tác' để xem khác biệt và Khôi phục/Bỏ qua."
            )
        return rec

    def _ask_confirmation(self, title: str, message: str) -> bool:
        if callable(self._confirm_recovery):
            return bool(self._confirm_recovery(title, message))
        return _qt_confirm_dialog(self.widget, title, message)

    def _build_restore_confirm_message(self, rec: RecoveryState, *, has_live_edits: bool) -> str:
        lines = [
            "Khôi phục bản tự lưu sau sự cố đã xác minh SHA-256?",
            f"• Thời điểm: {rec.timestamp_display_vi}",
            f"• Dấu băm SHA-256 (mã {rec.sha256_short})",
        ]
        if rec.migrated_from_version is not None:
            lines.append(f"• Nâng cấp lược đồ: v{rec.migrated_from_version} → v2 (giữ nguyên khóa lâm sàng)")
        if rec.used_fallback_slot:
            lines.append(f"• Đã bỏ qua slot mới bị lỗi; chọn bản nguyên vẹn ở slot {rec.snapshot.slot_index}.")
        lines.append("")
        lines.append("Khác biệt sẽ được áp dụng:")
        lines.extend(rec.summary_lines_vi)
        if has_live_edits:
            lines.append("")
            lines.append(
                "CẢNH BÁO: Hiện có chỉnh sửa chưa lưu trên màn hình. "
                "Khôi phục sẽ thay thế toàn bộ các chỉnh sửa chưa lưu này."
            )
        lines.append("")
        lines.append(rec.cs2_reset_notice_vi)
        return "\n".join(lines)

    def _find_verified_snapshot_for_restore(self, manager: Any, rec: RecoveryState) -> AutosaveSnapshot:
        """Re-read the snapshot from disk (TOCTOU guard) and confirm exact SHA-256 match."""
        snap = manager.read_slot(rec.snapshot.slot_index)
        if (
            snap.payload_sha256 != rec.snapshot.payload_sha256
            or snap.case_key != rec.case_key
            or snap.payload_schema_version != rec.snapshot.payload_schema_version
            or snap.saved_utc != rec.snapshot.saved_utc
        ):
            raise SessionStateError("Bản tự lưu đã thay đổi trên đĩa trước khi khôi phục. Đã chặn thao tác.")
        return snap

    def restore_pending_recovery(self, *, confirmed: bool = False) -> SessionState:
        """Verify, confirm, CS-2 reset, and install the pending crash-recovery snapshot."""
        self._assert_editable()
        self._assert_bound()
        rec = self._pending_recovery
        manager = self._autosave_manager
        if rec is None or manager is None:
            raise SessionStateError("Không có bản tự lưu cần khôi phục.")
        live_dirty = self._has_live_edits()
        if not confirmed:
            title = "Xác nhận khôi phục bản tự lưu"
            msg = self._build_restore_confirm_message(rec, has_live_edits=live_dirty)
            if not self._ask_confirmation(title, msg):
                raise SessionStateError("Đã hủy khôi phục bản tự lưu — giữ nguyên phiên hiện tại.")

        # Validate explicit human clinician identity BEFORE touching live state or ReviewGraph.
        clinician = assert_human_clinician(self._actor(), action="khôi phục phiên sau sự cố")
        verified_snap = self._find_verified_snapshot_for_restore(manager, rec)
        path_for_decode = self._last_saved_path or verified_snap.path
        decoded = _restore_payload_from_autosave(verified_snap, path_for_decode)
        extra_flags, _extra_vi = _extra_v2_diff_flags(self._baseline_payload, verified_snap.payload)
        reset_state = _reset_cs2_approvals_for_recovery(decoded, rec.diff, extra_flags, clinician)

        if callable(self._recovery_bundle_loader):
            bundle = self._recovery_bundle_loader(reset_state, verified_snap)
        else:
            bundle = load_session_bundle(path_for_decode, reset_state)

        stack = CADCommandStack(reset_state.cad, reset_state.gate, self._apply_cad)
        try:
            self._install(reset_state, bundle)
            if callable(self._after_recovery_install):
                self._after_recovery_install()
        except BaseException:
            self._stack = self._bound = None
            self._pending_recovery = None
            self._stop_autosave_timer()
            try:
                self._notify_shell()
            except Exception as exc:  # noqa: BLE001 - keep the original install error
                _LOGGER.debug("Recovery rollback notify failed (%s)", type(exc).__name__)
            raise

        self._stack, self._bound = stack, reset_state
        self._pending_recovery = None
        new_key = self._resolve_case_key(reset_state) or rec.case_key
        if new_key != self._autosave_case_key:
            self._autosave_case_key = new_key
            self._autosave_manager = self._resolve_manager_for_case(new_key)
        self._dirty_since_save = True
        self.checkpoint_autosave(force=True)
        self._start_autosave_timer()
        self._notify_shell()
        return reset_state

    def discard_pending_recovery(self, *, confirmed: bool = False) -> bool:
        """Dismiss an unrecovered crash banner after explicit human confirmation."""
        self._assert_editable()
        self._assert_bound()
        rec = self._pending_recovery
        manager = self._autosave_manager
        if rec is None or manager is None:
            return False
        if not confirmed:
            title = "Xác nhận bỏ qua bản tự lưu"
            msg = "\n".join([
                "Bỏ qua bản tự lưu sau sự cố này và tiếp tục với phiên hiện tại?",
                f"• Thời điểm: {rec.timestamp_display_vi}",
                f"• Dấu băm SHA-256 (mã {rec.sha256_short})",
                "",
                "Bản lưu vẫn nằm trong vòng quay slot cục bộ cho tới khi bị ghi đè bởi các bản tự lưu mới hơn.",
            ])
            if not self._ask_confirmation(title, msg):
                return False
        manager.mark_clean_shutdown(rec.case_key)
        self._pending_recovery = None
        self.refresh()
        return True

    def mark_clean_shutdown(self) -> None:
        """Record a clean shutdown only when no unsaved edits or undecided recovery exist."""
        manager = self._autosave_manager
        case_key = self._autosave_case_key
        if manager is None or case_key is None:
            return
        if self._dirty_since_save or self._pending_recovery is not None:
            return
        try:
            manager.mark_clean_shutdown(case_key)
        except (SessionAutosaveError, OSError, ValueError) as exc:
            _LOGGER.debug("Clean shutdown sentinel skipped (%s)", type(exc).__name__)

    def record_edit(self, target: CADState, *, applied: bool = False) -> CADState:
        """Apply and track a completed CAD command from an editor.

        ``applied=True`` when the editor has already versioned the gate and shown the change."""
        self._assert_editable()
        self._assert_bound()
        result = self._active().record(target, actor=self._actor(), applied=applied)
        self._dirty_since_save = True
        self.checkpoint_autosave(force=True)
        self._notify_shell()
        return result

    def save(self, path: Path) -> Path:
        self._assert_bound()
        if self._before_action is not None:
            self._before_action()
        self._assert_bound()
        state = self._capture(path, self._active().current)
        bound = self._bound
        if bound is None or (state.case_id, state.data_kind, state.gate) != (
            bound.case_id, bound.data_kind, bound.gate
        ):
            raise SessionStateError("Ca đang mở đã thay đổi. Cần gắn lại bộ điều khiển phiên.")
        if bound.bundle_manifest_sha256 is not None:
            state = replace(state, bundle_manifest_sha256=bound.bundle_manifest_sha256)
        saved_path = save_session(path, state)
        self._last_saved_path = Path(saved_path)
        self._dirty_since_save = False
        self._pending_recovery = None
        self._baseline_payload = self._build_baseline_payload(state)
        if self._autosave_manager is not None and self._autosave_case_key is not None:
            try:
                self._autosave_manager.mark_session_saved(self._autosave_case_key)
            except (SessionAutosaveError, OSError, ValueError) as exc:
                self._last_autosave_error = "SENTINEL_UPDATE_FAILED"
                _LOGGER.warning("Autosave sentinel update after save failed (%s)", type(exc).__name__)
        self.refresh()
        return saved_path

    def _check_not_busy(self) -> None:
        is_busy = getattr(self, "_is_busy", None)
        if callable(is_busy) and bool(is_busy()):
            raise SessionStateError("Đang bận nạp/xuất ca, vui lòng chờ hoàn tất.")

    def _abort_open(self) -> None:
        # P1-3: install may already have swapped the live bundle/gate. The old
        # history must not stay bound to the new scene.
        self._stack = self._bound = None
        self._pending_recovery = None
        self._stop_autosave_timer()
        try:
            self._notify_shell()
        except Exception:  # noqa: BLE001 - keep the original install error
            pass

    def _finish_open(
        self,
        state: SessionState,
        bundle: Any,
        path: Path,
        *,
        preinstalled: bool = False,
    ) -> SessionState:
        """Shared session-open commit path for both sync open() and async open_session_async()."""
        stack = CADCommandStack(state.cad, state.gate, self._apply_cad)
        if not preinstalled:
            try:
                self._install(state, bundle)
            except BaseException:
                self._abort_open()
                raise
        self._stack, self._bound = stack, state
        self._last_saved_path = Path(path)
        self._dirty_since_save = False
        self._pending_recovery = None
        self._last_checkpoint_utc = None
        self._last_checkpoint_sha256 = None
        self._last_autosave_error = None
        self._autosave_case_key = self._resolve_case_key(state)
        self._autosave_manager = self._resolve_manager_for_case(self._autosave_case_key)
        self._baseline_payload = self._build_baseline_payload(state)
        self.check_for_recovery(notify=True)
        self._start_autosave_timer()
        self._notify_shell()
        return state

    def open(self, path: Path) -> SessionState:
        self._check_not_busy()
        state = load_session(path)
        bundle = load_session_bundle(path, state)
        return self._finish_open(state, bundle, path)

    def open_path(self, path: Path) -> Optional[SessionState]:
        """Production UI open path: delegates to open_async under Qt, else sync open()."""
        import sys

        try:
            self._check_not_busy()
        except SessionStateError as exc:
            self._status(str(exc))
            return None
        target = Path(path)
        open_async = getattr(self, "_open_async", None)
        qt_mod = sys.modules.get("qt")
        if callable(open_async) and qt_mod is not None and callable(getattr(qt_mod, "QTimer", None)):
            return open_async(target)
        self._run(lambda: self.open(target), "Đã mở phiên ca.")
        return None

    def undo(self) -> Optional[CADState]:
        self._assert_editable()
        # P2 (AUDIT-V250R): no stack / unbound / empty with no pending edit -> skip before_action.
        self._assert_bound()
        pending = self._has_pending is not None and bool(self._has_pending())
        if not self._active().can_undo and not pending:
            return None
        if self._before_action is not None:
            self._before_action()
        self._assert_bound()
        if not self._active().can_undo:
            return None
        result = self._active().undo(actor=self._actor())
        self._dirty_since_save = True
        self.checkpoint_autosave(force=True)
        self._notify_shell()
        return result

    def redo(self) -> Optional[CADState]:
        self._assert_editable()
        self._assert_bound()
        if not self._active().can_redo:
            return None  # a flush could only clear the redo list: nothing to redo, no side effect
        if self._before_action is not None:
            self._before_action()
        self._assert_bound()
        result = self._active().redo(actor=self._actor())
        self._dirty_since_save = True
        self.checkpoint_autosave(force=True)
        self._notify_shell()
        return result

    def _status_text_and_qss(self) -> Tuple[str, str]:
        if self._pending_recovery is not None:
            return (
                f"Có bản tự lưu sau sự cố ({self._pending_recovery.sha256_short}) — chờ xác nhận.",
                _AUTOSAVE_STATUS_WARN_QSS,
            )
        if self._last_autosave_error is not None:
            return (
                "Tự lưu SHA-256 tạm dừng (kiểm tra quyền ghi và tính hợp lệ của phiên).",
                _AUTOSAVE_STATUS_WARN_QSS,
            )
        if self._autosave_manager is None or self._autosave_case_key is None:
            return ("Tự lưu SHA-256: Chưa kích hoạt cho phiên này.", _AUTOSAVE_STATUS_QSS)
        if self._last_checkpoint_utc and self._last_checkpoint_sha256:
            state_tag = "Chưa lưu chính thức" if self._dirty_since_save else "Đã lưu"
            return (
                f"Tự lưu SHA-256 lúc {_format_utc_time_only(self._last_checkpoint_utc)} · "
                f"{_short_sha256(self._last_checkpoint_sha256)} · {state_tag}",
                _AUTOSAVE_STATUS_WARN_QSS if self._dirty_since_save else _AUTOSAVE_STATUS_OK_QSS,
            )
        return ("Tự lưu SHA-256: Sẵn sàng (3 slot vòng quay).", _AUTOSAVE_STATUS_QSS)

    def refresh(self) -> None:
        if self.widget is None:
            return
        stack = self._stack
        is_busy_fn = getattr(self, "_is_busy", None)
        busy = bool(callable(is_busy_fn) and is_busy_fn())
        editable = (not busy) and (self._can_edit is None or self._can_edit()) and self.is_bound_to_live()
        self._buttons["save"].setEnabled((not busy) and stack is not None)
        if "open" in self._buttons:
            self._buttons["open"].setEnabled(not busy)
        self._buttons["undo"].setEnabled(editable and stack is not None and stack.can_undo)
        self._buttons["redo"].setEnabled(editable and stack is not None and stack.can_redo)
        if "autosave_now" in self._buttons:
            self._buttons["autosave_now"].setEnabled(
                editable and self._autosave_manager is not None and self._pending_recovery is None
            )
        if self._autosave_status_label is not None:
            status_text, qss = self._status_text_and_qss()
            self._autosave_status_label.setText(status_text)
            _set_style_sheet(self._autosave_status_label, qss)

        rec = self._pending_recovery
        if self._recovery_banner is not None:
            self._recovery_banner.setVisible(rec is not None)
        if rec is not None:
            meta_lines = [
                f"Thời điểm: {rec.timestamp_display_vi}",
                f"✓ SHA-256 đã xác minh: {rec.sha256_short}",
            ]
            if rec.migrated_from_version is not None:
                meta_lines.append(f"Lược đồ: nâng cấp v{rec.migrated_from_version} → v2 (giữ nguyên khóa)")
            if rec.used_fallback_slot:
                meta_lines.append(f"Slot khôi phục: #{rec.snapshot.slot_index} (bỏ qua slot lỗi)")
            meta_lines.append(rec.cs2_reset_notice_vi)
            if self._recovery_meta_label is not None:
                self._recovery_meta_label.setText("\n".join(meta_lines))
            if self._recovery_diff_label is not None:
                self._recovery_diff_label.setText(
                    "Khác biệt so với bản đã lưu:\n" + "\n".join(rec.summary_lines_vi)
                )
            live_dirty = rec.has_live_unsaved_edits or self._has_live_edits()
            if self._recovery_warning_label is not None:
                self._recovery_warning_label.setVisible(live_dirty)
                if live_dirty:
                    self._recovery_warning_label.setText(
                        "⚠ Hiện có chỉnh sửa chưa lưu trên màn hình. "
                        "Khôi phục sẽ thay thế các chỉnh sửa này sau khi bạn xác nhận."
                    )
            can_decide = editable
            if self._recovery_restore_btn is not None:
                self._recovery_restore_btn.setEnabled(bool(can_decide))
            if self._recovery_discard_btn is not None:
                self._recovery_discard_btn.setEnabled(bool(can_decide))

    def _notify_shell(self) -> None:
        self.refresh()
        if self._refresh_shell is not None:
            self._refresh_shell()

    def _run(self, action: Callable[[], Any], message: str) -> None:
        try:
            action()
        except SessionStateError as exc:
            self._status(str(exc))
        except WorkflowGateError as exc:
            from .chairside_panel import _sanitize_ui_status_text

            self._status(_sanitize_ui_status_text(str(exc)))
        except SessionAutosaveError:
            self._status("Không thể hoàn tất thao tác tự lưu an toàn. Kiểm tra tính hợp lệ và quyền ghi.")
        except Exception:
            self._status("Không thể hoàn tất thao tác phiên ca. Kiểm tra quyền ghi và tính hợp lệ của tệp phiên.")
        else:
            self._status(message)

    def _on_restore_recovery_clicked(self) -> None:
        try:
            self.restore_pending_recovery(confirmed=False)
        except SessionStateError as exc:
            self._status(str(exc))
        except WorkflowGateError as exc:
            from .chairside_panel import _sanitize_ui_status_text

            self._status(_sanitize_ui_status_text(str(exc)))
        except SessionAutosaveError:
            self._status("Không thể khôi phục: bản tự lưu không đạt kiểm tra toàn vẹn hoặc an toàn.")
        except Exception:
            self._status("Không thể khôi phục bản tự lưu sau sự cố.")
        else:
            self._status(
                "Đã khôi phục bản tự lưu (SHA-256 đã xác minh). "
                "Vui lòng rà soát và xác nhận lại CS-2 trước khi xuất."
            )

    def _on_discard_recovery_clicked(self) -> None:
        try:
            discarded = self.discard_pending_recovery(confirmed=False)
        except SessionStateError as exc:
            self._status(str(exc))
        except SessionAutosaveError:
            self._status("Không thể cập nhật trạng thái bỏ qua bản tự lưu.")
        except Exception:
            self._status("Không thể bỏ qua bản tự lưu lúc này.")
        else:
            if discarded:
                self._status("Đã bỏ qua bản tự lưu sau sự cố (giữ nguyên phiên hiện tại).")
            else:
                self._status("Đã giữ nguyên cảnh báo khôi phục bản tự lưu.")

    def _on_autosave_now_clicked(self) -> None:
        snap = self.checkpoint_autosave(force=True)
        if snap is not None:
            self._status(f"Đã ghi điểm khôi phục SHA-256 (mã {_short_sha256(snap.payload_sha256)}).")
        elif self._pending_recovery is not None:
            self._status("Đang chờ xác nhận bản tự lưu sau sự cố trước khi ghi đè slot.")
        else:
            self._status("Không thể ghi điểm khôi phục tự động lúc này.")

    def _default_dialog_dir(self) -> str:
        provider = getattr(self, "_default_dir_provider", None)
        if not callable(provider):
            return ""
        try:
            folder = provider()
        except Exception:
            return ""
        if folder is None:
            return ""
        p = Path(folder)
        return str(p) if p.is_dir() else ""

    def save_file_dialog(self) -> None:
        self._file_dialog(True)

    def open_file_dialog(self) -> None:
        self._file_dialog(False)

    def _file_dialog(self, saving: bool) -> None:
        import qt

        if not saving:
            is_busy_fn = getattr(self, "_is_busy", None)
            if callable(is_busy_fn) and bool(is_busy_fn()):
                self._status("Đang bận nạp/xuất ca, vui lòng chờ hoàn tất.")
                return
        dialog = qt.QFileDialog.getSaveFileName if saving else qt.QFileDialog.getOpenFileName
        start_dir = self._default_dialog_dir()
        chosen = dialog(
            self.widget, "Lưu phiên ca" if saving else "Mở phiên ca", start_dir,
            f"Phiên DIBIX Studio (*{SESSION_SUFFIX})",
        )
        if not chosen:
            return
        path = Path(chosen)
        if saving:
            if not path.name.endswith(SESSION_SUFFIX):
                path = path.with_name(path.name + SESSION_SUFFIX)
            self._run(lambda: self.save(path), "Đã lưu phiên ca.")
        else:
            self.open_path(path)

    def _open_setup(self) -> None:
        from .real_setup_dialog import RealSetupDialog

        if self.setup_dialog is not None:
            self.setup_dialog.widget.deleteLater()
        self.setup_dialog = RealSetupDialog(self.widget)
        self.setup_dialog.widget.show()

    def attach(self, layout: Any) -> None:
        import qt

        self.widget = qt.QWidget()
        root = qt.QVBoxLayout(self.widget)
        _set_margins_spacing(root, (0, 0, 0, 0), 4)

        # Crash-recovery detection banner (hidden until verified crash snapshot found).
        banner_cls = getattr(qt, "QFrame", qt.QWidget)
        self._recovery_banner = banner_cls()
        _set_object_name(self._recovery_banner, "ivnRecoveryBanner")
        _set_style_sheet(self._recovery_banner, _AUTOSAVE_BANNER_QSS)
        _set_size_policy_wrap(qt, self._recovery_banner)
        banner_layout = qt.QVBoxLayout(self._recovery_banner)
        _set_margins_spacing(banner_layout, (8, 8, 8, 8), 4)

        title = qt.QLabel("⚠ Phát hiện bản tự lưu sau sự cố")
        _set_object_name(title, "ivnRecoveryTitle")
        _set_word_wrap(title)
        _set_size_policy_wrap(qt, title)
        banner_layout.addWidget(title)

        self._recovery_meta_label = qt.QLabel("")
        _set_object_name(self._recovery_meta_label, "ivnRecoveryMeta")
        _set_word_wrap(self._recovery_meta_label)
        _set_size_policy_wrap(qt, self._recovery_meta_label)
        banner_layout.addWidget(self._recovery_meta_label)

        self._recovery_diff_label = qt.QLabel("")
        _set_object_name(self._recovery_diff_label, "ivnRecoveryDiff")
        _set_word_wrap(self._recovery_diff_label)
        _set_size_policy_wrap(qt, self._recovery_diff_label)
        banner_layout.addWidget(self._recovery_diff_label)

        self._recovery_warning_label = qt.QLabel("")
        _set_object_name(self._recovery_warning_label, "ivnRecoveryWarn")
        _set_word_wrap(self._recovery_warning_label)
        _set_size_policy_wrap(qt, self._recovery_warning_label)
        self._recovery_warning_label.setVisible(False)
        banner_layout.addWidget(self._recovery_warning_label)

        recovery_actions = qt.QHBoxLayout()
        _set_margins_spacing(recovery_actions, (0, 2, 0, 0), 6)
        self._recovery_restore_btn = qt.QPushButton("Khôi phục")
        _set_object_name(self._recovery_restore_btn, "ivnRecoveryRestoreBtn")
        self._recovery_restore_btn.setToolTip("Xác nhận và khôi phục bản tự lưu đã xác minh SHA-256")
        self._recovery_restore_btn.clicked.connect(lambda _checked=False: self._on_restore_recovery_clicked())
        recovery_actions.addWidget(self._recovery_restore_btn)

        self._recovery_discard_btn = qt.QPushButton("Bỏ qua")
        _set_object_name(self._recovery_discard_btn, "ivnRecoveryDiscardBtn")
        self._recovery_discard_btn.setToolTip("Bỏ qua bản tự lưu này và tiếp tục với phiên hiện tại")
        self._recovery_discard_btn.clicked.connect(lambda _checked=False: self._on_discard_recovery_clicked())
        recovery_actions.addWidget(self._recovery_discard_btn)
        banner_layout.addLayout(recovery_actions)

        self._recovery_banner.setVisible(False)
        root.addWidget(self._recovery_banner)

        # Row 1 (374px-safe): Save / Open / Checkpoint now.
        self._button_row = qt.QHBoxLayout()
        _set_margins_spacing(self._button_row, (0, 0, 0, 0), 4)
        for key, label, action in (
            ("save", "Lưu phiên", lambda: self._file_dialog(True)),
            ("open", "Mở phiên", lambda: self._file_dialog(False)),
            ("autosave_now", "Lưu tạm", self._on_autosave_now_clicked),
        ):
            button = qt.QPushButton(label)
            button.clicked.connect(lambda _checked=False, run=action: run())
            self._button_row.addWidget(button)
            self._buttons[key] = button
        self._buttons["autosave_now"].setToolTip("Ghi ngay một điểm khôi phục tự động SHA-256")
        root.addLayout(self._button_row)

        # Row 2 (374px-safe): Undo / Redo / Kit setup.
        self._edit_row = qt.QHBoxLayout()
        _set_margins_spacing(self._edit_row, (0, 0, 0, 0), 4)
        for key, label, action in (
            ("undo", "Hoàn tác", lambda: self._run(self.undo, "Đã hoàn tác thao tác CAD.")),
            ("redo", "Làm lại", lambda: self._run(self.redo, "Đã làm lại thao tác CAD.")),
        ):
            button = qt.QPushButton(label)
            button.clicked.connect(lambda _checked=False, run=action: run())
            self._edit_row.addWidget(button)
            self._buttons[key] = button
        self.setup_button = qt.QPushButton("Kit và ngưỡng…")
        self.setup_button.setToolTip("Thiết lập catalog hãng và ngưỡng mở khóa ca thật")
        self.setup_button.clicked.connect(self._open_setup)
        self._edit_row.addWidget(self.setup_button)
        root.addLayout(self._edit_row)

        self._autosave_status_label = qt.QLabel("Tự lưu SHA-256: Chưa kích hoạt cho phiên này.")
        _set_object_name(self._autosave_status_label, "ivnAutosaveStatus")
        _set_word_wrap(self._autosave_status_label)
        _set_size_policy_wrap(qt, self._autosave_status_label)
        _set_style_sheet(self._autosave_status_label, _AUTOSAVE_STATUS_QSS)
        root.addWidget(self._autosave_status_label)

        timer_cls = getattr(qt, "QTimer", None)
        if callable(timer_cls):
            self._autosave_timer = timer_cls(self.widget)
            if hasattr(self._autosave_timer, "setSingleShot"):
                self._autosave_timer.setSingleShot(False)
            if hasattr(self._autosave_timer, "setInterval") and self._autosave_interval_ms > 0:
                self._autosave_timer.setInterval(self._autosave_interval_ms)
            timeout_sig = getattr(self._autosave_timer, "timeout", None)
            if timeout_sig is not None and hasattr(timeout_sig, "connect"):
                timeout_sig.connect(lambda: self.checkpoint_autosave(force=False))

        layout.addWidget(self.widget)
        self._start_autosave_timer()
        self.refresh()


def attach_session_panel(layout: Any, panel: SessionPanel) -> SessionPanel:
    """Mount a configured SessionPanel on a Slicer layout."""
    panel.attach(layout)
    return panel


register_session_controls = attach_session_panel
