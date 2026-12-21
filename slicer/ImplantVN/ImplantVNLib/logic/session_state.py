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

from .canal_step import load_canal_preset
from .guide_window_step import WindowDraft
from .implant_edit import EditPose
from .real_sample import CLINIC_DATA_KIND, _CLINIC_KEY, real_bundle_dir
from .real_unlock import _SEP_NORM_MAP, _has_extra_phi_f06, _has_spoof_unicode
from .workflow_gate import STEPS, WorkflowGate, assert_human_clinician, is_ai_actor

SESSION_FORMAT = "implantvn-session"
SESSION_VERSION = 2
_SUPPORTED_SESSION_VERSIONS = (1, 2)
SESSION_SUFFIX = ".ivnsess.json"
SESSION_WORKFLOW_MODES = ("audit", "demo", "patient_consultation")
DATA_KINDS = ("SYNTHETIC_PHANTOM", "REAL_ANONYMIZED_CBCT", CLINIC_DATA_KIND)
MAX_MULTI_IMPLANT_DRAFTS = 8
_SINUS_POINT_KINDS = ("seed", "site")
_SAMPLE_BUNDLE_SPECS = {
    "real_lower": ("REAL_ANONYMIZED_CBCT", "mandible"),
    "real_upper": ("REAL_ANONYMIZED_CBCT", "maxilla"),
    "r46": ("SYNTHETIC_PHANTOM", "mandible"),
    "r16": ("SYNTHETIC_PHANTOM", "maxilla"),
}
_GUIDE_OPTION_KEYS = (
    "decimate",
    "hugging",
    "insertion_mode",
    "direction_lps",
    "opening_side",
    "margins_mm",
    "fields",
)
_GUIDE_OPTION_FIELD_KEYS = frozenset({
    "implant_diameter",
    "seat",
    "channel",
    "outer",
    "height",
    "offset",
    "shoulder",
    "undercut",
    "eps",
    "spacing",
})
_V1_CAD_KEYS = (
    "implant_pose",
    "canal_points_lps",
    "canal_radius_mm",
    "registration_matrix_lps",
    "registration_mesh_index",
    "registration_landmarks_lps",
    "guide_windows",
    "user_edited",
    "requires_doctor_confirmation",
)
_V2_CAD_KEYS = (
    *_V1_CAD_KEYS,
    "draft_implant_pose",
    "multi_implant_drafts",
    "sinus_points_lps",
    "guide_ui_options",
)
_V1_SESSION_KEYS = (
    "format",
    "version",
    "frame",
    "case_id",
    "data_kind",
    "bundle_ref",
    "gate",
    "cad",
    "current_step",
    "site_fdi",
    "real_fdi_confirmed_by",
    "bundle_manifest_sha256",
)
_V2_SESSION_KEYS = (*_V1_SESSION_KEYS, "workflow_mode")
_FIELDS_TO_ARTIFACTS = {
    "implant_pose": "implant_candidates",
    "draft_implant_pose": "implant_candidates",
    "multi_implant_drafts": "implant_candidates",
    "canals": "anatomy_canal",
    "canal_points_lps": "anatomy_canal",
    "canal_radius_mm": "anatomy_canal",
    "sinus_points_lps": "anatomy_sinus",
    "registration_matrix_lps": "registration",
    "registration_mesh_index": "registration",
    "registration_landmarks_lps": "registration",
    "guide_windows": "approved_plan",
    "guide_ui_options": "approved_plan",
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


CANAL_IDS = range(0x709, 0x709 + 19)


@dataclass(frozen=True)
class CanalSlot:
    """One active BP!140a8ec20 entry. Absence means inactive (BP!140a8e000)."""
    slot_id: int
    side: str
    points_lps: tuple
    radius_mm: float
    locked: bool = False
    visible: bool = True


def first_free_canal_id(canals) -> int:
    """BP!140a8dda0, first free slot. Raise on exhaustion to avoid a sentinel ID."""
    used = {slot.slot_id for slot in canals}
    for slot_id in CANAL_IDS:
        if slot_id not in used:
            return slot_id
    raise SessionStateError("Đã đủ 19 ống thần kinh.")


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
    # v2 fields (defaulted so v1 callers and legacy files decode identically).
    draft_implant_pose: Optional[EditPose] = None
    multi_implant_drafts: tuple = ()
    sinus_points_lps: tuple = ()
    guide_ui_options: Optional[dict] = None
    canals: tuple[CanalSlot, ...] = ()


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
    workflow_mode: str = "audit"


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


def _optional_identifier(value: Any) -> str:
    if value == "":
        return ""
    return _identifier(value)


def _decode_multi_implant_drafts(raw: Any) -> tuple:
    items = _sequence(raw)
    if len(items) > MAX_MULTI_IMPLANT_DRAFTS:
        raise SessionStateError("Danh sách trụ đa-implant vượt quá giới hạn cho phép.")
    seen_fdi: set[int] = set()
    rows = []
    for item in items:
        rec = _fields(item, ("fdi", "pose", "kit_ref", "sleeve_ref"), "multi_implant_draft")
        fdi = _fdi(rec["fdi"])
        if fdi is None:
            raise SessionStateError("Mỗi trụ đa-implant cần mã răng FDI hợp lệ.")
        if fdi in seen_fdi:
            raise SessionStateError("Mã răng FDI trong danh sách đa-implant bị trùng.")
        seen_fdi.add(fdi)
        pose = _pose(rec["pose"])
        if pose is None:
            raise SessionStateError("Mỗi trụ đa-implant cần tư thế EditPose hợp lệ.")
        kit_ref = _optional_identifier(rec["kit_ref"])
        sleeve_ref = _optional_identifier(rec["sleeve_ref"])
        rows.append((fdi, pose, kit_ref, sleeve_ref))
    return tuple(rows)


def _decode_sinus_points(raw: Any) -> tuple:
    rec = _fields(raw, _SINUS_POINT_KINDS, "sinus_points_lps")
    out = []
    for kind in _SINUS_POINT_KINDS:
        val = rec[kind]
        if val is not None:
            out.append((kind, _vector(val, 3)))
    return tuple(out)


def _decode_guide_ui_options(raw: Any) -> Optional[dict]:
    if raw is None:
        return None
    rec = _fields(raw, _GUIDE_OPTION_KEYS, "guide_ui_options")
    if type(rec["decimate"]) is not bool or type(rec["hugging"]) is not bool:
        raise SessionStateError("Tùy chọn bề mặt máng phải có kiểu boolean.")
    insertion_mode = _integer(rec["insertion_mode"], 0, 2)
    opening_side = _integer(rec["opening_side"], 0, 2)
    raw_dir = rec["direction_lps"]
    direction_lps: Optional[tuple] = None
    if raw_dir is not None:
        direction_lps = _vector(raw_dir, 3)
        if any(abs(c) >= 1000.0 for c in direction_lps):
            raise SessionStateError("Vector hướng lắp máng vượt miền cho phép.")
    margins_mm = _vector(rec["margins_mm"], 2)
    if any(m < 0.0 or m > 100.0 for m in margins_mm):
        raise SessionStateError("Khoảng mở rộng đường nướu ngoài miền cho phép.")
    raw_fields = rec["fields"]
    if not isinstance(raw_fields, dict):
        raise SessionStateError("Danh sách thông số máng không hợp lệ.")
    clean_fields: dict[str, str] = {}
    for key in sorted(raw_fields):
        if type(key) is not str or key not in _GUIDE_OPTION_FIELD_KEYS:
            raise SessionStateError("Khóa thông số máng không hợp lệ.")
        val = raw_fields[key]
        if type(val) is not str or len(val) > 32 or not _is_clean_metadata_text(val, allow_empty=True, max_len=32):
            raise SessionStateError("Giá trị thông số máng không hợp lệ.")
        stripped = val.strip()
        if stripped:
            try:
                num = float(stripped.replace(",", "."))
            except ValueError as exc:
                raise SessionStateError("Thông số máng phải là giá trị số hợp lệ.") from exc
            if not math.isfinite(num):
                raise SessionStateError("Thông số máng phải hữu hạn.")
        clean_fields[key] = stripped
    return {
        "decimate": rec["decimate"],
        "hugging": rec["hugging"],
        "insertion_mode": insertion_mode,
        "direction_lps": direction_lps,
        "opening_side": opening_side,
        "margins_mm": margins_mm,
        "fields": clean_fields,
    }


def _decode_canals(raw: Any) -> tuple[CanalSlot, ...]:
    rows = _sequence(raw)
    if not rows:
        return ()
    if len(rows) > len(CANAL_IDS):
        raise SessionStateError("Quá 19 ống thần kinh.")
    # BP!140338590. A spin box would silently clamp an out-of-range diameter
    # during restore, leaving the displayed and measured radii inconsistent.
    low, high = load_canal_preset()["diameter_range_mm"]
    slots = []
    for row in rows:
        item = _record(row, CanalSlot)
        slot_id = _integer(item["slot_id"], CANAL_IDS.start, CANAL_IDS.stop - 1)
        if any(slot.slot_id == slot_id for slot in slots):
            raise SessionStateError("Mã ống bị trùng.")
        if (item["side"] not in ("left", "right", "midline", "unknown")
                or type(item["locked"]) is not bool or type(item["visible"]) is not bool):
            raise SessionStateError("Bên hoặc trạng thái khóa ống không hợp lệ.")
        radius = _number(item["radius_mm"], positive=True)
        if not low <= 2 * radius <= high:
            raise SessionStateError("Đường kính ống lưu trong phiên ngoài miền chỉnh tay.")
        slots.append(CanalSlot(slot_id, item["side"], _points(item["points_lps"]),
                               radius, item["locked"], item["visible"]))
    return tuple(slots)


def _check_canal_locks(old: CADState, target: CADState, *, allow_unlock: bool = False) -> None:
    """A history replay cannot unlock, remove or overwrite a locked slot."""
    by_id = {slot.slot_id: slot for slot in target.canals}
    for slot in old.canals:
        if slot.locked:
            new = by_id.get(slot.slot_id)
            if new != slot and not (allow_unlock and new == replace(slot, locked=False)):
                raise SessionStateError("Ống thần kinh đã khóa. Hãy mở khóa trước khi chỉnh sửa.")


def _decode_cad(raw: Any, *, version: int = SESSION_VERSION) -> CADState:
    expected_keys = _V1_CAD_KEYS if version == 1 else _V2_CAD_KEYS
    # v2 sessions written before XF-02 carry just the single legacy path.
    if version == 2 and isinstance(raw, dict) and "canals" in raw:
        expected_keys = (*expected_keys, "canals")
    c = _fields(raw, expected_keys, "CADState")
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
    if version == 1:
        return CADState(
            _pose(c["implant_pose"]), points,
            None if radius is None else _number(radius, positive=True),
            matrix, mesh, landmarks, windows, *flags,
        )
    canals = _decode_canals(c.get("canals", ()))
    if canals and (points or radius is not None):
        if (points, radius) != (canals[0].points_lps, canals[0].radius_mm):
            raise SessionStateError("Ống tham chiếu khác danh sách ống.")
    draft_pose = _pose(c["draft_implant_pose"])
    multi_drafts = _decode_multi_implant_drafts(c["multi_implant_drafts"])
    sinus_pts = _decode_sinus_points(c["sinus_points_lps"])
    guide_opts = _decode_guide_ui_options(c["guide_ui_options"])
    return CADState(
        _pose(c["implant_pose"]), points,
        None if radius is None else _number(radius, positive=True),
        matrix, mesh, landmarks, windows, *flags,
        draft_implant_pose=draft_pose,
        multi_implant_drafts=multi_drafts,
        sinus_points_lps=sinus_pts,
        guide_ui_options=guide_opts,
        canals=canals,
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


def _parse_sample_ref(ref: Any) -> Optional[str]:
    """Return the validated sample key for ``sample:<key>`` refs, or None for ordinary refs."""
    if type(ref) is not str or not ref.startswith("sample:"):
        return None
    key = ref[len("sample:"):]
    if key not in _SAMPLE_BUNDLE_SPECS:
        raise SessionStateError("Tham chiếu ca mẫu không hợp lệ.")
    return key


def sample_bundle_reference(case_key: Any, bundle_dir: Path) -> Optional[str]:
    """Return ``sample:<key>`` iff *bundle_dir* is the verified local sample bundle for *case_key*."""
    key = str(case_key).lower() if type(case_key) is str else ""
    if key not in _SAMPLE_BUNDLE_SPECS:
        return None
    expected_root = real_bundle_dir(key)
    if expected_root.is_symlink():
        return None
    resolved_expected = expected_root.resolve()
    raw_dir = Path(bundle_dir)
    if raw_dir.is_symlink() or raw_dir.resolve() != resolved_expected:
        return None
    for name in _BUNDLE_CORE_FILES:
        raw_entry = expected_root / name
        res_entry = resolved_expected / name
        if raw_entry.is_symlink() or res_entry.is_symlink():
            return None
        if res_entry.exists() and not res_entry.resolve().is_relative_to(resolved_expected):
            return None
    if not (resolved_expected / "manifest.json").is_file():
        return None
    return f"sample:{key}"


def _bundle_root(
    kind: str, ref: str, case_id: str, pathway: str, path: Path, *, version: int = SESSION_VERSION
) -> Path:
    if kind != CLINIC_DATA_KIND:
        if version >= 2 and type(ref) is str and ref.startswith("sample:"):
            sample_key = _parse_sample_ref(ref)
            if sample_key is None or _SAMPLE_BUNDLE_SPECS[sample_key] != (kind, pathway):
                raise SessionStateError("Tham chiếu ca mẫu không khớp loại dữ liệu hoặc hàm.")
            root = real_bundle_dir(sample_key)
            if root.is_symlink():
                raise SessionStateError("Tham chiếu ca mẫu chứa liên kết tượng trưng không hợp lệ.")
            resolved = root.resolve()
            for name in _BUNDLE_CORE_FILES:
                raw_entry = root / name
                res_entry = resolved / name
                if raw_entry.is_symlink() or res_entry.is_symlink():
                    raise SessionStateError("Manifest hoặc tệp ca mẫu chứa liên kết tượng trưng không hợp lệ.")
                if res_entry.exists() and not res_entry.resolve().is_relative_to(resolved):
                    raise SessionStateError("Tệp ca mẫu nằm ngoài thư mục ca mẫu.")
            return resolved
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


def _validate_clinic_pose(pose: dict) -> Optional[str]:
    if pose["graft_type"] not in ("none", "gbr", "sinus_lift_crestal", "sinus_lift_lateral"):
        raise SessionStateError("Loại ghép không hợp lệ.")
    if pose["catalog_ref"] is not None:
        expected_kind = _clinic_catalog_kind(pose["catalog_ref"])
        if "implant_kind" in pose:
            if pose["implant_kind"] != expected_kind:
                raise SessionStateError("Loại implant không khớp catalog tại máy.")
            return None
        return expected_kind
    if "implant_kind" in pose and pose["implant_kind"] != "custom":
        raise SessionStateError("Implant không có mã catalog trong ca phòng khám chỉ chấp nhận loại 'custom'.")
    return None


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
    if payload.get("workflow_mode") == "demo":
        raise SessionStateError("Ca phòng khám không chấp nhận chế độ Trải nghiệm (demo).")
    inferred_kind: Optional[str] = None
    cad = payload["cad"]
    if cad.get("draft_implant_pose") is not None:
        raise SessionStateError("Ca phòng khám không chấp nhận vị trí nháp chế độ demo.")
    pose = cad["implant_pose"]
    if pose:
        inferred_kind = _validate_clinic_pose(pose)
    for row in cad.get("multi_implant_drafts", ()):
        if isinstance(row, dict) and isinstance(row.get("pose"), dict):
            _validate_clinic_pose(row["pose"])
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


def _last_approved_index(log: list[dict], artifact_id: str) -> Optional[int]:
    """Return index of the final event for *artifact_id* iff it is a human approval."""
    last_idx: Optional[int] = None
    last_ev: Optional[dict] = None
    for idx, ev in enumerate(log):
        if ev.get("artifact") == artifact_id:
            last_idx = idx
            last_ev = ev
    if last_ev is None or last_ev.get("to") != "approved":
        return None
    if is_ai_actor(last_ev.get("by")):
        return None
    return last_idx


def _has_edit_after_index(log: list[dict], artifact_ids: set[str], after_idx: int) -> bool:
    for ev in log[after_idx + 1:]:
        if ev.get("artifact") not in artifact_ids:
            continue
        if ev.get("to") == "edited_by_clinician" or ev.get("from") == "edited_by_clinician":
            return True
    return False


def derive_real_decision_pose(state: SessionState, *, bundle: Any = None) -> Optional[EditPose]:
    """Fail-closed derivation of ``real_decision_pose`` from verified bundle + approval replay.

    ``decision_pose`` is never stored as its own field in ``.ivnsess.json``. Because
    ``content_sha256`` is unkeyed and ``ReviewGraph`` logs do not cryptographically bind
    pose coordinates, derivation is permitted ONLY for ``SYNTHETIC_PHANTOM`` when an
    independent ``bundle.selected_implant`` reference is present and matches ``implant_pose``
    with zero clinician edits to ``implant_candidates``.

    For ``REAL_ANONYMIZED_CBCT``, ``LOCAL_CLINIC_CBCT``, or ``bundle is None``, ALWAYS
    returns ``None`` so the clinician must reopen and confirm Step 8 live (zero forged-pose
    export surface).
    """
    if state.data_kind != "SYNTHETIC_PHANTOM":
        return None
    if bundle is None or getattr(bundle, "selected_implant", None) is None:
        return None
    if state.workflow_mode == "demo":
        return None
    pose = state.cad.implant_pose
    if pose is None or state.cad.draft_implant_pose is not None:
        return None
    gate = state.gate
    if gate.is_intake_blocked or gate.is_preview_mode:
        return None
    graph = gate.graph
    if "approved_plan" not in graph.a or "implant_candidates" not in graph.a:
        return None
    if _gate_requires_edit_flags(gate):
        return None
    if _artifact_current_version_edited(gate, "implant_candidates"):
        return None
    required = {"implant_candidates", "approved_plan"} | set(graph.upstream("approved_plan"))
    for aid in required:
        if aid not in graph.a or graph.a[aid].state != "approved":
            return None
    cand_idx = _last_approved_index(graph.log, "implant_candidates")
    plan_idx = _last_approved_index(graph.log, "approved_plan")
    if cand_idx is None or plan_idx is None or cand_idx >= plan_idx:
        return None
    if _has_edit_after_index(graph.log, {"implant_candidates"}, cand_idx):
        return None
    if _has_edit_after_index(graph.log, required, plan_idx):
        return None
    if not pose.same_as(EditPose.from_pose(bundle.selected_implant)):
        return None
    return pose


def _decode(raw: Any, path: Path) -> SessionState:
    try:
        if not isinstance(raw, dict):
            raise SessionStateError("Metadata phiên phải là một đối tượng JSON.")
        version = raw.get("version")
        if type(version) is not int or version not in _SUPPORTED_SESSION_VERSIONS:
            raise SessionStateError("Định dạng hoặc phiên bản phiên ca không được hỗ trợ.")
        expected_keys = _V1_SESSION_KEYS if version == 1 else _V2_SESSION_KEYS
        s = _fields(raw, expected_keys, "session")
        if s["format"] != SESSION_FORMAT:
            raise SessionStateError("Định dạng hoặc phiên bản phiên ca không được hỗ trợ.")
        if type(s["frame"]) is not str or s["frame"] != "CBCT_LPS" or type(s["data_kind"]) is not str or s["data_kind"] not in DATA_KINDS:
            raise SessionStateError("Hệ tọa độ hoặc loại dữ liệu không hợp lệ.")
        workflow_mode = "audit"
        if version == 2:
            wf = s["workflow_mode"]
            if type(wf) is not str or wf not in SESSION_WORKFLOW_MODES:
                raise SessionStateError("Chế độ quy trình trong phiên ca không hợp lệ.")
            workflow_mode = wf
        digest = s["bundle_manifest_sha256"]
        if type(digest) is not str or re.fullmatch(r"\A[0-9a-f]{64}\Z", digest) is None:
            raise SessionStateError("Thiếu SHA-256 manifest của bundle.")
        gate, cad = _decode_gate(s["gate"]), _decode_cad(s["cad"], version=version)
        if workflow_mode == "patient_consultation" and not gate.can_enter_patient_mode():
            raise SessionStateError("Chế độ tư vấn bệnh nhân chỉ hợp lệ khi toàn bộ chuỗi đã được duyệt.")
        if _gate_requires_edit_flags(gate) and (not cad.user_edited or not cad.requires_doctor_confirmation):
            raise SessionStateError("Phiên có chỉnh sửa của bác sĩ nhưng thiếu cờ xác nhận CAD.")
        _bundle_root(s["data_kind"], s["bundle_ref"], s["case_id"], gate.pathway, path, version=version)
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
        if "anatomy_canal" not in gate.graph.a and (cad.canals or cad.canal_points_lps or cad.canal_radius_mm is not None):
            raise SessionStateError("Phiên ca này không có bước chỉnh ống thần kinh.")
        if "anatomy_sinus" not in gate.graph.a and cad.sinus_points_lps:
            raise SessionStateError("Phiên ca này không có bước phân đoạn xoang hàm trên.")
        site = _fdi(s["site_fdi"])
        actor = s["real_fdi_confirmed_by"]
        if actor is not None:
            _identifier(actor)
            assert_human_clinician(actor)
            if site is None or s["data_kind"] not in ("REAL_ANONYMIZED_CBCT", CLINIC_DATA_KIND):
                raise SessionStateError("Xác nhận FDI không khớp hồ sơ.")
        return SessionState(
            _identifier(s["case_id"]), s["data_kind"], s["bundle_ref"], gate, cad,
            _integer(s["current_step"], 1, len(STEPS)), site, actor, digest, workflow_mode,
        )
    except SessionStateError:
        raise
    except _INVALID_DATA as exc:
        raise SessionStateError("Dữ liệu phiên ca không hợp lệ.") from exc


def _encode_pose(pose: Any) -> dict:
    if not isinstance(pose, EditPose):
        raise SessionStateError("Tư thế implant phải là EditPose hợp lệ.")
    raw = asdict(pose)
    raw["implant_kind"] = pose.implant_kind
    return raw


def _encode_multi_implant_drafts(rows: Any) -> list:
    items = _sequence(rows)
    if len(items) > MAX_MULTI_IMPLANT_DRAFTS:
        raise SessionStateError("Danh sách trụ đa-implant vượt quá giới hạn cho phép.")
    encoded = []
    for item in items:
        fdi, pose, kit_ref, sleeve_ref = _sequence(item, 4)
        encoded.append({
            "fdi": fdi,
            "pose": _encode_pose(pose),
            "kit_ref": kit_ref,
            "sleeve_ref": sleeve_ref,
        })
    return encoded


def _encode_sinus_points(points: Any) -> dict:
    out: dict[str, Any] = {kind: None for kind in _SINUS_POINT_KINDS}
    seen: set[str] = set()
    for item in _sequence(points):
        kind, pt = _sequence(item, 2)
        if type(kind) is not str or kind not in out or kind in seen:
            raise SessionStateError("Loại mốc xoang không hợp lệ hoặc bị trùng.")
        seen.add(kind)
        out[kind] = list(_vector(pt, 3))
    return out


def _encode_cad(cad: CADState) -> dict:
    return {
        "implant_pose": None if cad.implant_pose is None else _encode_pose(cad.implant_pose),
        **({"canals": [asdict(slot) for slot in cad.canals]} if cad.canals else {}),
        "canal_points_lps": cad.canal_points_lps,
        "canal_radius_mm": cad.canal_radius_mm,
        "registration_matrix_lps": cad.registration_matrix_lps,
        "registration_mesh_index": cad.registration_mesh_index,
        "registration_landmarks_lps": cad.registration_landmarks_lps,
        "guide_windows": [asdict(w) for w in cad.guide_windows],
        "user_edited": cad.user_edited,
        "requires_doctor_confirmation": cad.requires_doctor_confirmation,
        "draft_implant_pose": None if cad.draft_implant_pose is None else _encode_pose(cad.draft_implant_pose),
        "multi_implant_drafts": _encode_multi_implant_drafts(cad.multi_implant_drafts),
        "sinus_points_lps": _encode_sinus_points(cad.sinus_points_lps),
        "guide_ui_options": None if cad.guide_ui_options is None else deepcopy(cad.guide_ui_options),
    }


def _encode(state: SessionState) -> dict:
    return {
        "format": SESSION_FORMAT, "version": SESSION_VERSION, "frame": "CBCT_LPS",
        "case_id": state.case_id, "data_kind": state.data_kind, "bundle_ref": state.bundle_ref,
        "gate": _encode_gate(state.gate), "cad": _encode_cad(state.cad),
        "current_step": state.current_step, "site_fdi": state.site_fdi,
        "real_fdi_confirmed_by": state.real_fdi_confirmed_by,
        "bundle_manifest_sha256": state.bundle_manifest_sha256,
        "workflow_mode": state.workflow_mode,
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
        sample_key = _parse_sample_ref(state.bundle_ref) if state.data_kind != CLINIC_DATA_KIND else None
        root = _bundle_root(state.data_kind, state.bundle_ref, state.case_id, state.gate.pathway, sess_path)
        manifest_path = root / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise SessionStateError("Manifest bundle không hợp lệ.")
        if state.data_kind != CLINIC_DATA_KIND and sample_key is None:
            if not manifest_path.resolve().is_relative_to(sess_path.parent.resolve()):
                raise SessionStateError("Manifest bundle nằm ngoài thư mục phiên.")
        elif sample_key is not None:
            if not manifest_path.resolve().is_relative_to(root.resolve()):
                raise SessionStateError("Manifest ca mẫu nằm ngoài thư mục ca mẫu.")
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
        if sample_key is not None and str(getattr(bundle, "case_key", "")).lower() != sample_key:
            raise SessionStateError("Ca mẫu không khớp tham chiếu phiên.")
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
        return self._can_replay(self._past)

    @property
    def can_redo(self) -> bool:
        return self._can_replay(self._future)

    def _can_replay(self, history: list) -> bool:
        if not history:
            return False
        try:
            _check_canal_locks(self._current, history[-1])
        except SessionStateError:
            return False
        return True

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
        _check_canal_locks(old, target, allow_unlock=True)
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
                and not any(len(slot.points_lps) >= 2 for slot in old.canals + target.canals)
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
        _check_canal_locks(old, restored)
        self._apply(restored, actor)
        self._past.pop()
        self._future.append(old)
        return self.current

    def redo(self, *, actor: str) -> Optional[CADState]:
        if not self._future:
            return None
        old = self._current
        restored = replace(self._future[-1], user_edited=True, requires_doctor_confirmation=True)
        _check_canal_locks(old, restored)
        self._apply(restored, actor)
        self._future.pop()
        self._past.append(old)
        return self.current
