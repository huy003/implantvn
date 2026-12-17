"""Portable metadata and discrete CAD snapshots for an ImplantVN case.

The session contains CBCT_LPS millimetres and a reference to an existing case
bundle. The bundle stays on disk. Undo/redo restores CAD inputs and records a
fresh review version on the live gate for each affected artifact.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Optional

from ivn.atomic_io import atomic_replace_with_retry
from ivn.frames import FrameError, assert_rigid
from ivn.guide import GuideError
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier
from ivn.review import ALLOWED, ReviewError

from .guide_window_step import WindowDraft
from .implant_edit import EditPose
from .real_sample import CLINIC_DATA_KIND, _CLINIC_KEY, real_bundle_dir
from .real_unlock import _SEP_NORM_MAP, _has_extra_phi_f06, _has_spoof_unicode
from .workflow_gate import STEPS, WorkflowGate, assert_human_clinician, is_ai_actor

SESSION_FORMAT = "implantvn-session"
SESSION_VERSION = 1
SESSION_SUFFIX = ".ivnsess.json"
DATA_KINDS = ("SYNTHETIC_PHANTOM", "REAL_ANONYMIZED_CBCT", CLINIC_DATA_KIND)
_FIELDS_TO_ARTIFACTS = {
    "implant_pose": "implant_candidates",
    "canal_points_lps": "anatomy_canal",
    "canal_radius_mm": "anatomy_canal",
    "registration_matrix_lps": "registration",
    "registration_mesh_index": "registration",
    "registration_landmarks_lps": "registration",
    "guide_windows": "approved_plan",
}
_ID = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_MACHINE_HASH_ID_RE = re.compile(
    r"\A(?:IVN-[0-9A-F]{32}|reviewer-[0-9a-f]{64}|clinic_(?:lower|upper)_[0-9a-f]{32})\Z"
)
_ISO_TZ_TS_RE = re.compile(
    r"\A(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})T"
    r"(?P<hh>[0-9]{2}):(?P<mm>[0-9]{2}):(?P<ss>[0-9]{2})"
    r"(?:\.(?P<frac>[0-9]{1,9}))?"
    r"(?P<tz>[Zz]|(?P<tz_sign>[+-])(?P<tz_h>[0-9]{2}):(?P<tz_m>[0-9]{2}))\Z"
)
_WINDOWS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", re.IGNORECASE)
_PATH_IN_TEXT = re.compile(r"(?:^|[\s\"'=:([{])[/\\]|[A-Za-z]:[/\\]|~[/\\]|file:[/]{2,}", re.IGNORECASE)
_RESERVED_LOG_NOTE_RE = re.compile(r"\A(?:create|new version [0-9]+|upstream [A-Za-z0-9_.-]+ v[0-9]+)\Z")
_BUNDLE_CORE_FILES = ("manifest.json", "arrays.npz", "meta.json", "seg.npz", "seg_meta.json")
_INVALID_DATA = (ValueError, TypeError, KeyError, RuntimeError, ReviewError, FrameError, GuideError, OverflowError)


class SessionStateError(ValueError):
    """A session or CAD command failed validation."""


@dataclass(frozen=True)
class CADState:
    implant_pose: Optional[EditPose] = None
    canal_points_lps: tuple = ()
    canal_radius_mm: Optional[float] = None
    registration_matrix_lps: Optional[tuple] = None
    registration_mesh_index: Optional[int] = None  # zero-based bundle index
    # Fit IOS, fit CBCT, QC IOS, QC CBCT. IOS points are before registration.
    registration_landmarks_lps: tuple = ((), (), (), ())
    guide_windows: tuple[WindowDraft, ...] = ()
    user_edited: bool = False
    requires_doctor_confirmation: bool = False


@dataclass(frozen=True)
class SessionState:
    case_id: str
    data_kind: str
    bundle_ref: str
    gate: WorkflowGate
    cad: CADState
    current_step: int = 1
    site_fdi: Optional[int] = None
    real_fdi_confirmed_by: Optional[str] = None
    bundle_manifest_sha256: Optional[str] = None


def _fields(raw: Any, names: Any, label: str) -> dict:
    if not isinstance(raw, dict) or set(raw) != set(names):
        raise SessionStateError(f"Trường không hợp lệ hoặc bị thiếu trong {label}.")
    return raw


def _record(raw: Any, cls: type) -> dict:
    return _fields(raw, (f.name for f in fields(cls)), cls.__name__)


def _has_vn_gray_f06(text: str) -> bool:
    return _has_extra_phi_f06(text)


def _is_clean_metadata_text(value: str, *, allow_empty: bool = True, max_len: int = 512) -> bool:
    if type(value) is not str or type(allow_empty) is not bool or type(max_len) is not int or max_len < 1:
        return False
    if len(value) > max_len:
        return False
    nfkc = unicodedata.normalize("NFKC", value)
    if len(nfkc) > max_len or _has_spoof_unicode(value) or _has_spoof_unicode(nfkc):
        return False
    if value == "":
        return allow_empty
    if _MACHINE_HASH_ID_RE.fullmatch(value) is not None:
        return True
    if _PATH_IN_TEXT.search(value) or _has_extra_phi_f06(value):
        return False
    stripped = value.strip()
    if not stripped:
        return allow_empty
    probe = stripped.translate(_SEP_NORM_MAP)
    if _has_extra_phi_f06(probe):
        return False
    try:
        validate_clean_identifier(stripped, field_name="session_metadata", max_len=max_len)
        if probe != stripped:
            validate_clean_identifier(probe, field_name="session_metadata", max_len=max_len)
    except PhiF06GuardError:
        return False
    return True


def _identifier(value: Any) -> str:
    if type(value) is not str or _ID.fullmatch(value) is None:
        raise SessionStateError("Cần mã định danh phiên hợp lệ.")
    if not _is_clean_metadata_text(value, allow_empty=False, max_len=128):
        raise SessionStateError("Mã định danh phiên chứa nội dung PHI/F06 hoặc đường dẫn không hợp lệ.")
    return value


def _text(value: Any) -> str:
    if type(value) is not str or not _is_clean_metadata_text(value, allow_empty=True, max_len=512):
        raise SessionStateError("Nội dung metadata không hợp lệ hoặc chứa đường dẫn/PHI/F06.")
    return value


def _portable_text(value: str) -> str:
    if type(value) is not str or not _is_clean_metadata_text(value, allow_empty=True, max_len=512):
        return "Đã ẩn nội dung chứa đường dẫn cục bộ hoặc thông tin nhạy cảm."
    return value


def _parse_iso_tz_timestamp(value: Any) -> datetime:
    """Parse timezone-aware ISO-8601 timestamp identically on Python 3.9 and 3.14+ (supports 'Z')."""
    if type(value) is not str:
        raise SessionStateError("Mốc thời gian duyệt không hợp lệ.")
    m = _ISO_TZ_TS_RE.fullmatch(value)
    if m is None:
        raise SessionStateError("Mốc thời gian duyệt thiếu múi giờ hoặc sai định dạng ISO-8601.")
    y, mo, d = int(m.group("y")), int(m.group("mo")), int(m.group("d"))
    hh, mm, ss = int(m.group("hh")), int(m.group("mm")), int(m.group("ss"))
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        raise SessionStateError("Mốc thời gian duyệt không hợp lệ.")
    if m.group("tz_sign") is not None:
        tz_h, tz_m = int(m.group("tz_h")), int(m.group("tz_m"))
        if not (0 <= tz_h <= 23 and 0 <= tz_m <= 59):
            raise SessionStateError("Mốc thời gian duyệt không hợp lệ.")
    try:
        datetime(y, mo, d)
    except ValueError as exc:
        raise SessionStateError("Mốc thời gian duyệt không hợp lệ.") from exc
    frac = m.group("frac")
    tz = m.group("tz")
    canonical = f"{m.group('y')}-{m.group('mo')}-{m.group('d')}T{m.group('hh')}:{m.group('mm')}:{m.group('ss')}"
    if frac is not None:
        canonical += "." + (frac + "000000")[:6]
    canonical += "+00:00" if tz in ("Z", "z") else tz
    try:
        dt = datetime.fromisoformat(canonical)
    except ValueError as exc:
        raise SessionStateError("Mốc thời gian duyệt không hợp lệ.") from exc
    if dt.utcoffset() is None:
        raise SessionStateError("Mốc thời gian duyệt thiếu múi giờ.")
    return dt


def _number(value: Any, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise SessionStateError("Cần giá trị hữu hạn và đúng miền.")
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SessionStateError("Cần giá trị hữu hạn và đúng miền.") from exc
    if not math.isfinite(num) or (positive and num <= 0.0):
        raise SessionStateError("Cần giá trị hữu hạn và đúng miền.")
    return num


def _integer(value: Any, minimum: int, maximum: Optional[int] = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise SessionStateError("Số nguyên ngoài miền cho phép.")
    return value


def _fdi(value: Any) -> Optional[int]:
    if value is not None:
        _integer(value, 11, 48)
        _integer(value % 10, 1, 8)
    return value


def _sequence(value: Any, size: Optional[int] = None) -> tuple:
    if type(value) not in (list, tuple) or (size is not None and len(value) != size):
        raise SessionStateError("Danh sách sai kích thước hoặc kiểu dữ liệu.")
    return tuple(value)


def _vector(value: Any, size: int = 3, *, positive: bool = False) -> tuple:
    return tuple(_number(x, positive=positive) for x in _sequence(value, size))


def _points(value: Any) -> tuple:
    return tuple(_vector(p) for p in _sequence(value))


def _pose(raw: Any) -> Optional[EditPose]:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SessionStateError("Trường không hợp lệ hoặc bị thiếu trong EditPose.")
    keys = set(raw)
    base_keys = {f.name for f in fields(EditPose)}
    all_keys = base_keys | {"implant_kind"}
    if keys != base_keys and keys != all_keys:
        raise SessionStateError("Trường không hợp lệ hoặc bị thiếu trong EditPose.")
    axis = _vector(raw["axis_lps"])
    if not math.isclose(math.hypot(*axis), 1.0, rel_tol=1e-7):
        raise SessionStateError("Trục implant phải là vector đơn vị.")
    kind = _identifier(raw["implant_kind"]) if "implant_kind" in raw else "custom"
    pose = EditPose(
        _vector(raw["platform_lps"]), axis,
        _number(raw["diameter_mm"], positive=True), _number(raw["length_mm"], positive=True),
        _identifier(raw["catalog_ref"]) if raw["catalog_ref"] is not None else None,
        _identifier(raw["graft_type"]),
        implant_kind=kind,
    )
    # EditPose normalizes on construction. A second normalization of an already
    # unit vector can change its last bit and move the apex on every round trip.
    if math.isclose(math.hypot(*axis), 1.0, rel_tol=2 * math.ulp(1.0)):
        object.__setattr__(pose, "axis_lps", axis)
    return pose


def _window(raw: Any) -> WindowDraft:
    w = _record(raw, WindowDraft)
    sources = {"manual": ("bsr_observed_preset", "user"), "auto": ("bsr_auto_formula", "user")}
    source = _identifier(w["source"])
    if source not in sources or w["size_source"] not in sources[source]:
        raise SessionStateError("Nguồn cửa sổ máng không hợp lệ.")
    window = WindowDraft(
        _integer(w["window_id"], 1), _vector(w["center_lps"]), _vector(w["x_axis_lps"]),
        _vector(w["up_axis_lps"]), _vector(w["size_mm"], positive=True),
        source, w["size_source"], _fdi(w["fdi"]),
    )
    window.spec()  # WindowSpec validates dimensions and rigidity.
    return window


def _decode_cad(raw: Any) -> CADState:
    c = _record(raw, CADState)
    matrix = c["registration_matrix_lps"]
    if matrix is not None:
        matrix = tuple(_vector(row, 4) for row in _sequence(matrix, 4))
        assert_rigid(matrix, tol=1e-9, name="transform_ios_to_cbct")
    landmarks = tuple(_points(group) for group in _sequence(c["registration_landmarks_lps"], 4))
    mesh = c["registration_mesh_index"]
    if mesh is not None:
        _integer(mesh, 0)
    if (any(landmarks) or matrix is not None) and mesh is None:
        raise SessionStateError("Mốc đăng ký cần tham chiếu lưới IOS.")
    windows = tuple(_window(w) for w in _sequence(c["guide_windows"]))
    if len({w.window_id for w in windows}) != len(windows):
        raise SessionStateError("Mã cửa sổ máng bị trùng.")
    flags = c["user_edited"], c["requires_doctor_confirmation"]
    if any(type(flag) is not bool for flag in flags):
        raise SessionStateError("Cờ xác nhận CAD phải có kiểu boolean.")
    points = _points(c["canal_points_lps"])
    radius = c["canal_radius_mm"]
    if points and radius is None:
        raise SessionStateError("Thiếu bán kính nháp của ống thần kinh.")
    return CADState(
        _pose(c["implant_pose"]), points,
        None if radius is None else _number(radius, positive=True),
        matrix, mesh, landmarks, windows, *flags,
    )


def _bundle_path(ref: Any, location: Path) -> Path:
    if type(ref) is not str or not ref or len(ref) > 512:
        raise SessionStateError("Thiếu tham chiếu bundle.")
    rel = PurePosixPath(ref)
    if (
        rel.as_posix() != ref
        or any(
            part in (".", "..")
            or _ID.fullmatch(part) is None
            or part.endswith(".")
            or _WINDOWS_DEVICE.fullmatch(part.split(".", 1)[0])
            or not _is_clean_metadata_text(part, allow_empty=False, max_len=128)
            for part in rel.parts
        )
        or (
            bool(rel.parts)
            and (
                not _is_clean_metadata_text(" ".join(rel.parts), allow_empty=False, max_len=512)
                or not _is_clean_metadata_text("_".join(rel.parts), allow_empty=False, max_len=512)
            )
        )
    ):
        raise SessionStateError("Bundle cần đường dẫn tương đối, có tên thư mục di động.")
    root = location.parent.resolve()
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink() or not cur.resolve().is_relative_to(root):
            raise SessionStateError("Bundle nằm ngoài thư mục phiên.")
    target = cur.resolve()
    if not target.is_relative_to(root):
        raise SessionStateError("Bundle nằm ngoài thư mục phiên.")
    for name in _BUNDLE_CORE_FILES:
        raw_entry = cur / name
        res_entry = target / name
        if raw_entry.is_symlink() or res_entry.is_symlink() or not res_entry.resolve().is_relative_to(root):
            raise SessionStateError("Manifest hoặc tệp bundle chứa liên kết tượng trưng không hợp lệ.")
    return target


def bundle_reference(path: Path, bundle_dir: Path) -> str:
    """Return the portable reference to a bundle under the session directory."""
    try:
        ref = Path(bundle_dir).resolve().relative_to(Path(path).parent.resolve()).as_posix()
    except ValueError as exc:
        raise SessionStateError("Lưu phiên trong thư mục bundle hoặc thư mục cha của bundle.") from exc
    _bundle_path(ref, Path(path))
    return ref


def _manifest_sha256(bundle_dir: Path) -> str:
    manifest = Path(bundle_dir) / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise SessionStateError("Manifest bundle không hợp lệ.")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def _bundle_root(kind: str, ref: str, case_id: str, pathway: str, path: Path) -> Path:
    if kind != CLINIC_DATA_KIND:
        return _bundle_path(ref, path)
    # A clinic reference is an opaque import key. Never resolve it relative
    # to the session or fall back to a sample when the workstation changes.
    match = _CLINIC_KEY.fullmatch(ref) if type(ref) is str and _ID.fullmatch(ref) else None
    if (not match or case_id != "IVN-" + ref[-32:].upper()
            or pathway != {"lower": "mandible", "upper": "maxilla"}[match[1]]):
        raise SessionStateError("Mã ca không khớp loại dữ liệu phòng khám.")
    root = real_bundle_dir(ref)
    if root.resolve() != root or any((root / name).is_symlink() for name in (
        "manifest.json", "arrays.npz", "meta.json", "seg.npz", "seg_meta.json",
    )):
        raise SessionStateError("Tham chiếu ca phòng khám không hợp lệ.")
    return root


def _clinic_actor(actor: str) -> str:
    _identifier(actor)
    if actor in ("system", "ai", "BAC-SI-TAI-MAY") or re.fullmatch(r"reviewer-[a-f0-9]{64}", actor):
        return actor
    if is_ai_actor(actor):
        return "ai"
    return "reviewer-" + hashlib.sha256(actor.encode("utf-8")).hexdigest()


def _clinic_catalog_kind(catalog_ref: str) -> str:
    """Resolve the unique valid ``implant_kind`` for *catalog_ref* from the local clinic catalog."""
    from .real_unlock import real_catalog_status

    matched = [item for item in real_catalog_status()[0] if getattr(item, "ref", None) == catalog_ref]
    if not matched:
        raise SessionStateError("Mã implant không thuộc catalog tại máy.")
    kinds = {_identifier(getattr(item, "kind", None)) for item in matched}
    if len(kinds) != 1:
        raise SessionStateError("Mã implant trong catalog không xác định duy nhất loại implant.")
    return next(iter(kinds))


def _clinic_metadata(payload: dict) -> Optional[str]:
    """Keep only machine-generated strings required to replay the review graph.

    Returns the catalog-inferred ``implant_kind`` when a legacy 6-field clinic
    ``implant_pose`` omits ``implant_kind`` while referencing a valid local catalog item.
    """
    gate = payload["gate"]
    for event in gate["log"]:
        event["by"] = _clinic_actor(event["by"])
        note = event["note"]
        upstream = re.fullmatch(r"upstream ([a-z_]+) v[0-9]+", note)
        if not (note == "create" or re.fullmatch(r"new version [0-9]+", note)
                or (upstream and upstream[1] in gate["artifacts"])):
            event["note"] = ""
    gate["intake_block_reasons"] = ["Hồ sơ đang khóa QC tại máy."] * len(gate["intake_block_reasons"])
    if payload["real_fdi_confirmed_by"] is not None:
        payload["real_fdi_confirmed_by"] = _clinic_actor(payload["real_fdi_confirmed_by"])
    inferred_kind: Optional[str] = None
    pose = payload["cad"]["implant_pose"]
    if pose:
        if pose["graft_type"] not in ("none", "gbr", "sinus_lift_crestal", "sinus_lift_lateral"):
            raise SessionStateError("Loại ghép không hợp lệ.")
        if pose["catalog_ref"] is not None:
            expected_kind = _clinic_catalog_kind(pose["catalog_ref"])
            if "implant_kind" in pose:
                if pose["implant_kind"] != expected_kind:
                    raise SessionStateError("Loại implant không khớp catalog tại máy.")
            else:
                inferred_kind = expected_kind
        elif "implant_kind" in pose and pose["implant_kind"] != "custom":
            raise SessionStateError("Implant không có mã catalog trong ca phòng khám chỉ chấp nhận loại 'custom'.")
    return inferred_kind


def _encode_gate(gate: WorkflowGate) -> dict:
    return {
        "pathway": gate.pathway,
        "artifacts": {aid: asdict(art) for aid, art in gate.graph.a.items()},
        "log": [dict(event, note=_portable_text(event["note"])) for event in gate.graph.log],
        # WorkflowGate exposes a setter and a boolean, but no public reasons accessor.
        "intake_block_reasons": [_portable_text(reason) for reason in gate._intake_block_reasons],
    }


def _event(raw: Any) -> dict:
    e = _fields(raw, ("t", "artifact", "from", "to", "by", "note"), "review event")
    _parse_iso_tz_timestamp(e["t"])
    _identifier(e["artifact"])
    _identifier(e["by"])
    _text(e["note"])
    for state in (e["to"], e["from"]):
        if state is not None and state not in ALLOWED:
            raise SessionStateError("Trạng thái duyệt không hợp lệ.")
    return e


def _event_key(event: dict) -> tuple:
    return tuple(event[k] for k in ("artifact", "from", "to", "by", "note"))


def _decode_gate(raw: Any) -> WorkflowGate:
    g = _fields(raw, ("pathway", "artifacts", "log", "intake_block_reasons"), "WorkflowGate")
    gate = WorkflowGate(pathway=g["pathway"])
    graph = gate.graph
    saved = _fields(g["artifacts"], graph.a, "ReviewGraph")
    events = [_event(item) for item in _sequence(g["log"])]
    i = len(graph.log)
    if [_event_key(e) for e in events[:i]] != [_event_key(e) for e in graph.log]:
        raise SessionStateError("Thiếu lịch sử khởi tạo ReviewGraph.")
    while i < len(events):
        e = events[i]
        aid, new, actor, note = e["artifact"], e["to"], e["by"], e["note"]
        art = graph.a[aid]
        if e["from"] != art.state:
            raise SessionStateError("Lịch sử ReviewGraph sai thứ tự.")
        if note == f"new version {art.version + 1}" and new in ("edited_by_clinician", "draft_ai"):
            if new == "edited_by_clinician":
                assert_human_clinician(actor)
            start = len(graph.log)
            hit = graph.new_version(aid, by=actor, state=new)
            expected = graph.log[start:]
            actual = events[i:i + len(expected)]
            # ReviewGraph iterates a set when recording invalidations.
            if _event_key(expected[0]) != _event_key(actual[0]) or (
                {_event_key(x) for x in expected[1:]} != {_event_key(x) for x in actual[1:]}
                or len(actual) != len(expected)
            ):
                raise SessionStateError("Lịch sử thiếu bước đánh dấu superseded.")
            i += 1 + len(hit)
            continue
        if _RESERVED_LOG_NOTE_RE.fullmatch(note) is not None:
            raise SessionStateError("Ghi chú sự kiện duyệt dùng từ khóa hệ thống không hợp lệ.")
        if new != art.state:
            if new == "approved":
                assert_human_clinician(actor)
            graph.transition(aid, new, by=actor, note=note)
        elif new not in ("draft_ai", "edited_by_clinician"):
            raise SessionStateError("Lịch sử duyệt chứa thao tác lặp không hợp lệ.")
        i += 1
    for aid, art in graph.a.items():
        entry = _record(saved[aid], type(art))
        _integer(entry["version"], 1)
        if entry != asdict(art):
            raise SessionStateError("Trạng thái ReviewGraph không khớp lịch sử.")
    graph.log = events
    reasons = [_text(reason) for reason in _sequence(g["intake_block_reasons"])]
    if any(not reason.strip() for reason in reasons):
        raise SessionStateError("Lý do khóa hồ sơ trống.")
    gate.set_intake_blocked(reasons)
    return gate


def _artifact_current_version_edited(gate: WorkflowGate, artifact_id: str) -> bool:
    art = gate.graph.a[artifact_id]
    if art.state == "edited_by_clinician":
        return True
    ver = 0
    edited = False
    for ev in gate.graph.log:
        if ev.get("artifact") != artifact_id:
            continue
        frm = ev.get("from")
        to = ev.get("to")
        note = ev.get("note", "")
        if frm is None:
            ver = 1
            edited = to == "edited_by_clinician"
        elif to in ("draft_ai", "edited_by_clinician") and note == f"new version {ver + 1}" and ver + 1 <= art.version:
            ver += 1
            edited = to == "edited_by_clinician"
        elif to == "edited_by_clinician" or frm == "edited_by_clinician":
            edited = True
    return edited


def _gate_requires_edit_flags(gate: WorkflowGate) -> bool:
    return any(
        art.state == "edited_by_clinician"
        or (art.state in ("under_review", "rejected") and _artifact_current_version_edited(gate, aid))
        for aid, art in gate.graph.a.items()
    )


def _decode(raw: Any, path: Path) -> SessionState:
    try:
        s = _fields(raw, ("format", "version", "frame", *(f.name for f in fields(SessionState))), "session")
        if s["format"] != SESSION_FORMAT or type(s["version"]) is not int or s["version"] != SESSION_VERSION:
            raise SessionStateError("Định dạng hoặc phiên bản phiên ca không được hỗ trợ.")
        if type(s["frame"]) is not str or s["frame"] != "CBCT_LPS" or type(s["data_kind"]) is not str or s["data_kind"] not in DATA_KINDS:
            raise SessionStateError("Hệ tọa độ hoặc loại dữ liệu không hợp lệ.")
        digest = s["bundle_manifest_sha256"]
        if type(digest) is not str or re.fullmatch(r"\A[0-9a-f]{64}\Z", digest) is None:
            raise SessionStateError("Thiếu SHA-256 manifest của bundle.")
        gate, cad = _decode_gate(s["gate"]), _decode_cad(s["cad"])
        if _gate_requires_edit_flags(gate) and (not cad.user_edited or not cad.requires_doctor_confirmation):
            raise SessionStateError("Phiên có chỉnh sửa của bác sĩ nhưng thiếu cờ xác nhận CAD.")
        _bundle_root(s["data_kind"], s["bundle_ref"], s["case_id"], gate.pathway, path)
        if s["data_kind"] == CLINIC_DATA_KIND:
            clean = deepcopy(s)
            inferred_kind = _clinic_metadata(clean)
            if clean != s:
                raise SessionStateError("Metadata ca phòng khám không hợp lệ.")
            if inferred_kind is not None and cad.implant_pose is not None:
                upgraded_pose = cad.implant_pose.replaced(implant_kind=inferred_kind)
                # Preserve exact unit-vector bits from _pose so round-trip apex does not drift.
                object.__setattr__(upgraded_pose, "axis_lps", cad.implant_pose.axis_lps)
                cad = replace(cad, implant_pose=upgraded_pose)
        if "anatomy_canal" not in gate.graph.a and (cad.canal_points_lps or cad.canal_radius_mm is not None):
            raise SessionStateError("Phiên ca này không có bước chỉnh ống thần kinh.")
        site = _fdi(s["site_fdi"])
        actor = s["real_fdi_confirmed_by"]
        if actor is not None:
            _identifier(actor)
            assert_human_clinician(actor)
            if site is None or s["data_kind"] not in ("REAL_ANONYMIZED_CBCT", CLINIC_DATA_KIND):
                raise SessionStateError("Xác nhận FDI không khớp hồ sơ.")
        return SessionState(
            _identifier(s["case_id"]), s["data_kind"], s["bundle_ref"], gate, cad,
            _integer(s["current_step"], 1, len(STEPS)), site, actor, digest,
        )
    except SessionStateError:
        raise
    except _INVALID_DATA as exc:
        raise SessionStateError("Dữ liệu phiên ca không hợp lệ.") from exc


def _encode_cad(cad: CADState) -> dict:
    raw = asdict(cad)
    if cad.implant_pose is not None:
        if not isinstance(cad.implant_pose, EditPose):
            raise SessionStateError("Tư thế implant phải là EditPose hợp lệ.")
        raw["implant_pose"]["implant_kind"] = cad.implant_pose.implant_kind
    return raw


def _encode(state: SessionState) -> dict:
    return {
        "format": SESSION_FORMAT, "version": SESSION_VERSION, "frame": "CBCT_LPS",
        "case_id": state.case_id, "data_kind": state.data_kind, "bundle_ref": state.bundle_ref,
        "gate": _encode_gate(state.gate), "cad": _encode_cad(state.cad),
        "current_step": state.current_step, "site_fdi": state.site_fdi,
        "real_fdi_confirmed_by": state.real_fdi_confirmed_by,
        "bundle_manifest_sha256": state.bundle_manifest_sha256,
    }


def _unique_keys(items: list) -> dict:
    result = dict(items)
    if len(result) != len(items):
        raise SessionStateError("JSON chứa khóa trùng.")
    return result


def _content_sha256(payload: dict) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def save_session(path: Path, state: SessionState) -> Path:
    """Atomically write metadata referencing a portable bundle or a local clinic key."""
    path = Path(path)
    tmp = None
    try:
        if not path.name.endswith(SESSION_SUFFIX):
            raise SessionStateError(f"Tệp phiên cần đuôi {SESSION_SUFFIX}.")
        root = _bundle_root(state.data_kind, state.bundle_ref, state.case_id, state.gate.pathway, path)
        if state.data_kind == CLINIC_DATA_KIND and path.parent.resolve().is_relative_to(root):
            raise SessionStateError("Với loại dữ liệu phòng khám, hãy lưu phiên ngoài thư mục chứa CBCT và IOS.")
        digest = _manifest_sha256(root)
        if state.bundle_manifest_sha256 is not None and digest != state.bundle_manifest_sha256:
            raise SessionStateError("Bundle đã thay đổi từ lần mở phiên.")
        payload = _encode(replace(state, bundle_manifest_sha256=digest))
        if state.data_kind == CLINIC_DATA_KIND:
            _clinic_metadata(payload)
        _decode(payload, path)
        payload["content_sha256"] = _content_sha256(payload)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
        atomic_replace_with_retry(tmp, path)
    except SessionStateError:
        raise
    except (OSError, *_INVALID_DATA) as exc:
        raise SessionStateError("Không thể lưu phiên ca hợp lệ.") from exc
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


def load_session(path: Path) -> SessionState:
    """Read a local session and validate the recorded review history.

    The event log proves structural consistency. It is not a signed record.
    """
    path = Path(path)
    try:
        if not path.name.endswith(SESSION_SUFFIX):
            raise SessionStateError(f"Tệp phiên cần đuôi {SESSION_SUFFIX}.")
        raw = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
        if not isinstance(raw, dict):
            raise SessionStateError("Metadata phiên phải là một đối tượng JSON.")
        digest = raw.pop("content_sha256", None)
        if digest != _content_sha256(raw):
            raise SessionStateError("SHA-256 nội dung phiên không khớp.")
        return _decode(raw, path)
    except SessionStateError:
        raise
    except (OSError, *_INVALID_DATA) as exc:
        raise SessionStateError("Không thể mở phiên ca hợp lệ.") from exc


def load_session_bundle(path: Path, state: SessionState) -> Any:
    """Load and verify the referenced bundle before changing the live Slicer session."""
    try:
        sess_path = Path(path)
        root = _bundle_root(state.data_kind, state.bundle_ref, state.case_id, state.gate.pathway, sess_path)
        manifest_path = root / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise SessionStateError("Manifest bundle không hợp lệ.")
        if state.data_kind != CLINIC_DATA_KIND and not manifest_path.resolve().is_relative_to(sess_path.parent.resolve()):
            raise SessionStateError("Manifest bundle nằm ngoài thư mục phiên.")
        manifest_bytes = manifest_path.read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != state.bundle_manifest_sha256:
            raise SessionStateError("Manifest bundle đã thay đổi hoặc không khớp phiên.")
        manifest_obj = json.loads(manifest_bytes, object_pairs_hook=_unique_keys)
        if not isinstance(manifest_obj, dict):
            raise SessionStateError("Manifest bundle không hợp lệ.")
        sha_map = manifest_obj.get("sha256")
        if isinstance(sha_map, dict):
            for rel_name in sha_map:
                if type(rel_name) is not str or not rel_name:
                    raise SessionStateError("Manifest bundle chứa đường dẫn tệp không hợp lệ.")
                entry = root / rel_name
                if entry.is_symlink() or not entry.resolve().is_relative_to(root):
                    raise SessionStateError("Tệp trong bundle chứa liên kết tượng trưng hoặc nằm ngoài bundle.")
        if state.data_kind == "SYNTHETIC_PHANTOM":
            from .demo_bundle_io import load_bundle

            bundle = load_bundle(root)
        elif state.data_kind in ("REAL_ANONYMIZED_CBCT", CLINIC_DATA_KIND):
            from .real_sample import attach_segmentation, load_real_bundle
            from .real_segmentation import SEG_FILES, load_segmentation

            bundle = load_real_bundle(root)
            listed = manifest_obj["sha256"]
            if any(name in listed or (root / name).exists() for name in SEG_FILES):
                if not all((root / name).is_file() for name in SEG_FILES):
                    raise SessionStateError("Bundle thiếu tệp phân đoạn.")
                bundle = attach_segmentation(bundle, load_segmentation(root))
            if state.data_kind == CLINIC_DATA_KIND:
                from .clinic_case_import import validate_clinic_identity

                validate_clinic_identity(bundle)
                if bundle.case_key != state.bundle_ref or _manifest_sha256(root) != state.bundle_manifest_sha256:
                    raise SessionStateError("Ca phòng khám đã thay đổi trong khi mở phiên.")
        else:
            raise SessionStateError("Loại bundle không hợp lệ.")
        if (bundle.case_id, bundle.data_kind, bundle.pathway) != (
            state.case_id, state.data_kind, state.gate.pathway
        ):
            raise SessionStateError("Bundle không khớp mã ca, loại dữ liệu hoặc workflow.")
        mesh_index = state.cad.registration_mesh_index
        mesh_count = 1 if state.data_kind == "SYNTHETIC_PHANTOM" else len(bundle.meshes)
        if mesh_index is not None and mesh_index >= mesh_count:
            raise SessionStateError("Mốc đăng ký tham chiếu lưới IOS không tồn tại trong bundle.")
        return bundle
    except SessionStateError:
        raise
    except (OSError, *_INVALID_DATA) as exc:
        raise SessionStateError("Không thể nạp bundle được phiên tham chiếu.") from exc


class CADCommandStack:
    """Record discrete CAD changes and apply them to a live gate and optional view.

    The callback receives a detached snapshot after the gate is updated. It must
    apply the scene change as a unit and suppress editor events during restore.
    """

    def __init__(
        self, initial: CADState, gate: WorkflowGate,
        on_change: Optional[Callable[[CADState], None]] = None,
    ) -> None:
        self._current = self._checked(initial)
        self._past: list[CADState] = []
        self._future: list[CADState] = []
        self._gate = gate
        self._on_change = on_change
        self._applying = False
        self._last_versions: dict[str, int] = {
            aid: art.version for aid, art in gate.graph.a.items()
        }

    def _sync_versions(self) -> None:
        self._last_versions = {
            aid: art.version for aid, art in self._gate.graph.a.items()
        }

    @staticmethod
    def _checked(state: CADState) -> CADState:
        try:
            return _decode_cad(_encode_cad(state))
        except _INVALID_DATA as exc:
            raise SessionStateError("Trạng thái CAD không hợp lệ.") from exc

    @property
    def current(self) -> CADState:
        snap = deepcopy(self._current)
        if (not snap.user_edited or not snap.requires_doctor_confirmation) and _gate_requires_edit_flags(self._gate):
            return replace(snap, user_edited=True, requires_doctor_confirmation=True)
        return snap

    @property
    def can_undo(self) -> bool:
        return bool(self._past)

    @property
    def can_redo(self) -> bool:
        return bool(self._future)

    def _apply(self, target: CADState, actor: str) -> None:
        if self._applying or self._gate.is_intake_blocked:
            raise SessionStateError("Không thể thay đổi CAD trong lúc phiên đang khóa.")
        clinician = assert_human_clinician(actor, action="chỉnh sửa CAD")
        changed = {aid for field, aid in _FIELDS_TO_ARTIFACTS.items()
                   if getattr(target, field) != getattr(self._current, field)}
        graph = self._gate.graph
        if not changed.issubset(graph.a):
            raise SessionStateError("Thao tác CAD không thuộc workflow của ca.")
        old = self._current
        saved = deepcopy(graph.a)
        log_size = len(graph.log)
        saved_versions = dict(self._last_versions)
        self._applying = True
        try:
            # Process inputs before dependents when a single edit changes both.
            for aid in graph.a:
                if aid in changed:
                    graph.new_version(aid, by=clinician, state="edited_by_clinician")
            self._current = replace(target, user_edited=True, requires_doctor_confirmation=True) if changed else target
            self._sync_versions()
            if self._on_change is not None:
                self._on_change(self.current)
        except Exception:
            graph.a.clear()
            graph.a.update(saved)
            del graph.log[log_size:]
            self._current = old
            self._last_versions = saved_versions
            raise
        finally:
            self._applying = False

    def record(self, target: CADState, *, actor: str, applied: bool = False) -> CADState:
        """Track a CAD change. ``applied=True``: the editor already updated the scene;
        synchronize ReviewGraph whenever any modified artifact remained approved or unversioned."""
        target = self._checked(target)
        old = self._current
        changed = {
            aid for field, aid in _FIELDS_TO_ARTIFACTS.items()
            if getattr(target, field) != getattr(old, field)
        }
        if not changed:
            return self.current
        target = replace(target, user_edited=True, requires_doctor_confirmation=True)
        if applied:
            if self._applying or self._gate.is_intake_blocked:
                raise SessionStateError("Không thể thay đổi CAD trong lúc phiên đang khóa.")
            graph = self._gate.graph
            if not changed.issubset(graph.a):
                raise SessionStateError("Thao tác CAD không thuộc workflow của ca.")
            clinician = assert_human_clinician(actor, action="chỉnh sửa CAD")
            partial_canal = (
                changed == {"anatomy_canal"}
                and graph.a["anatomy_canal"].state != "approved"
                and len(target.canal_points_lps) < 2
                and len(old.canal_points_lps) < 2
            )
            unfit_demo_reg_preview = (
                changed == {"registration"}
                and getattr(self._gate, "is_preview_mode", False) is True
                and all(
                    graph.a[key].state == "draft_ai"
                    for key in {"registration", *graph.downstream("registration")}
                )
                and not any(target.registration_landmarks_lps[:2])
            )
            needs_version = set()
            if not partial_canal and not unfit_demo_reg_preview:
                for aid in graph.a:
                    if aid not in changed:
                        continue
                    art = graph.a[aid]
                    if art.state == "approved" or art.version <= self._last_versions.get(aid, 0):
                        needs_version.add(aid)
            if needs_version:
                saved = deepcopy(graph.a)
                log_size = len(graph.log)
                saved_versions = dict(self._last_versions)
                self._applying = True
                try:
                    for aid in graph.a:
                        if aid in needs_version:
                            graph.new_version(aid, by=clinician, state="edited_by_clinician")
                    self._current = target
                    self._sync_versions()
                except Exception:
                    graph.a.clear()
                    graph.a.update(saved)
                    del graph.log[log_size:]
                    self._current = old
                    self._last_versions = saved_versions
                    raise
                finally:
                    self._applying = False
            else:
                self._current = target
                self._sync_versions()
        else:
            self._apply(target, actor)
        self._past.append(old)
        self._future.clear()
        return self.current

    def undo(self, *, actor: str) -> Optional[CADState]:
        if not self._past:
            return None
        old = self._current
        restored = replace(self._past[-1], user_edited=True, requires_doctor_confirmation=True)
        self._apply(restored, actor)
        self._past.pop()
        self._future.append(old)
        return self.current

    def redo(self, *, actor: str) -> Optional[CADState]:
        if not self._future:
            return None
        old = self._current
        restored = replace(self._future[-1], user_edited=True, requires_doctor_confirmation=True)
        self._apply(restored, actor)
        self._future.pop()
        self._past.append(old)
        return self.current
