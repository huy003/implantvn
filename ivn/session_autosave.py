"""Crash-safe atomic rolling session auto-save, schema migration, and recovery diff engine (DoD #7).

Pure Python 3.9+ standard library plus ``ivn.atomic_io``, ``ivn.phi_f06_guard``,
and lazy ``ivn.review.is_ai_actor`` validation during schema migration.
Zero Qt, VTK, NumPy, or network imports.

Design invariants:
- Rolling snapshots (``autosave_0.ivnsess.json`` .. ``autosave_{max_slots - 1}.ivnsess.json``)
  are written via temp file + ``os.fsync`` + ``ivn.atomic_io.atomic_replace_with_retry``.
- Every snapshot is wrapped in a tamper-evident envelope (``dibix.session_autosave.v1``)
  with strict canonical JSON SHA-256 verification on read.
- Uncollapsed path-chain validation rejects symlinks and Windows reparse points/junctions
  even across ``symlink/../target`` patterns.
- Zero-PHI enforcement scans ``case_key`` and all payload keys/strings through
  ``ivn.phi_f06_guard`` with zero echo in exceptions or log messages.
- Schema migration (``v1 -> v2``) is pure, deterministic, idempotent, and non-mutating,
  preserving ``ReviewGraph`` audit trails and clinical locks verbatim while failing closed
  on unknown future major versions.
- Recovery diff produces a concise, zero-PHI Vietnamese clinician summary prior to restore.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import NamedTemporaryFile
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Union
import unicodedata

from ivn.atomic_io import atomic_replace_with_retry
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_pseudonymous_id,
)

__all__ = [
    "AUTOSAVE_ENVELOPE_SCHEMA",
    "STATE_SCHEMA",
    "SESSION_FORMAT",
    "SESSION_SUFFIX",
    "DEFAULT_MAX_SLOTS",
    "MAX_ALLOWED_SLOTS",
    "MAX_PAYLOAD_BYTES",
    "MIN_SCHEMA_VERSION",
    "CURRENT_SCHEMA_VERSION",
    "MIGRATION_POLICY_TAG",
    "SENTINEL_FILENAME",
    "SessionAutosaveError",
    "SessionSecurityError",
    "SessionIntegrityError",
    "SessionMigrationError",
    "AutosaveSnapshot",
    "SessionRecoveryDiff",
    "SessionAutosaveManager",
    "validate_case_key",
    "migrate_session_payload",
    "compute_session_recovery_diff",
]

_LOGGER = logging.getLogger(__name__)

AUTOSAVE_ENVELOPE_SCHEMA: str = "dibix.session_autosave.v1"
STATE_SCHEMA: str = "dibix.session_autosave_state.v1"
SESSION_FORMAT: str = "implantvn-session"
SESSION_SUFFIX: str = ".ivnsess.json"
DEFAULT_MAX_SLOTS: int = 3
MAX_ALLOWED_SLOTS: int = 16
MAX_PAYLOAD_BYTES: int = 16 * 1024 * 1024
MIN_SCHEMA_VERSION: int = 1
CURRENT_SCHEMA_VERSION: int = 2
MIGRATION_POLICY_TAG: str = "dibix.session_migration.v1_to_v2"
SENTINEL_FILENAME: str = "autosave_state.json"

_SLOT_PREFIX: str = "autosave_"
_MAX_JSON_DEPTH: int = 32
_MAX_JSON_NODES: int = 100_000
_MAX_STATE_FILE_BYTES: int = 1024 * 1024
_MAX_DIFF_LIST_ITEMS: int = 8
_DISPLACEMENT_EPS_MM: float = 1e-6

_FILE_ATTRIBUTE_REPARSE_POINT: int = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_IO_REPARSE_TAG_MOUNT_POINT: int = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
_IO_REPARSE_TAG_SYMLINK: int = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
_LINK_REPARSE_TAGS: FrozenSet[int] = frozenset({_IO_REPARSE_TAG_MOUNT_POINT, _IO_REPARSE_TAG_SYMLINK})

# Standard macOS OS-level root symlinks (validated by exact readlink target).
_MAC_OS_ROOT_SYMLINKS: Dict[str, str] = {
    os.path.join(os.sep, "var"): "private/var",
    os.path.join(os.sep, "tmp"): "private/tmp",
    os.path.join(os.sep, "etc"): "private/etc",
}

_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_ID_SEG_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_MACHINE_HASH_ID_RE = re.compile(
    r"\A(?:IVN-[0-9A-F]{32}|reviewer-[0-9a-f]{64}|clinic_(?:lower|upper)_[0-9a-f]{32})\Z"
)
_ISO_UTC_RE = re.compile(
    r"\A(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})T"
    r"(?P<hh>[0-9]{2}):(?P<mm>[0-9]{2}):(?P<ss>[0-9]{2})"
    r"(?:\.(?P<frac>[0-9]{1,9}))?"
    r"(?:Z|\+00:00)\Z"
)
_WINDOWS_RESERVED_NAMES: FrozenSet[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)
_FORBIDDEN_ROOT_DIRS: FrozenSet[str] = frozenset(
    {
        "users",
        "home",
        "volumes",
        "var",
        "tmp",
        "private",
        "mnt",
        "media",
        "srv",
        "opt",
        "etc",
        "windows",
        "programdata",
        "programfiles",
    }
)
_ENVELOPE_KEYS: FrozenSet[str] = frozenset(
    {
        "schema",
        "payload_schema_version",
        "saved_utc",
        "case_key",
        "payload_sha256",
        "payload",
    }
)
_STATE_KEYS: FrozenSet[str] = frozenset({"schema", "cases"})
_CASE_STATE_KEYS: FrozenSet[str] = frozenset(
    {
        "clean_shutdown",
        "dirty",
        "last_autosave_utc",
        "last_autosave_sha256",
        "last_clean_shutdown_utc",
        "last_clean_payload_sha256",
        "last_saved_utc",
        "last_saved_payload_sha256",
    }
)
_ALLOWED_REVIEW_STATES: FrozenSet[str] = frozenset(
    {"draft_ai", "edited_by_clinician", "under_review", "approved", "rejected", "superseded"}
)
_HUMAN_ONLY_LOG_STATES: FrozenSet[str] = frozenset(
    {"approved", "under_review", "rejected", "edited_by_clinician"}
)
_EMPTY_OMITTED_LIST_KEYS: FrozenSet[str] = frozenset(
    {"guide_windows", "inspection_windows", "sleeves"}
)
_SHA256_TOP_FIELDS: FrozenSet[str] = frozenset(
    {"bundle_manifest_sha256", "content_sha256", "source_content_sha256"}
)
_SHA256_PROVENANCE_FIELDS: FrozenSet[str] = frozenset(
    {
        "bundle_manifest_sha256",
        "manifest_sha256",
        "cbct_sha256",
        "dcm_sha256",
        "ios_sha256",
        "ios_upper_sha256",
        "ios_lower_sha256",
        "bite_sha256",
        "volume_sha256",
        "meta_sha256",
        "mask_sha256",
        "input_sha256",
        "seg_input_sha256",
        "series_sha256",
        "arrays_sha256",
        "model_sha256",
        "scan_sha256",
        "crown_sha256",
        "guide_sha256",
        "stl_sha256",
        "registration_sha256",
    }
)
_SHA256_16_HEX_RE = re.compile(r"\A[0-9a-f]{16}\Z")
_SOURCE_HASH_FILE_KEY_RE = re.compile(
    r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.(?:npz|json|pdf|stl|ply|obj|dcm|nii|nrrd|mha)\Z"
)
_PROVENANCE_DIFF_KEYS: FrozenSet[str] = _SHA256_PROVENANCE_FIELDS | frozenset(
    {"dcm_sha256_16", "source_hashes", "provenance", "seg_meta", "bundle_ref", "case_id", "data_kind"}
)
_REGISTRATION_SCALAR_BOUNDS: Dict[str, Tuple[float, Optional[float]]] = {
    "registration_rms_mm": (0.0, None),
    "surface_rms_mm": (0.0, None),
    "heldout_tre_mm": (0.0, None),
    "fit_rms_mm": (0.0, None),
    "rms_mm": (0.0, None),
    "icp_fitness": (0.0, 1.0),
    "observability_ratio": (0.0, 1.0),
}
_REGISTRATION_DIFF_KEYS: FrozenSet[str] = frozenset(
    {
        "registration_matrix_lps",
        "registration_mesh_index",
        "registration_landmarks_lps",
        "registration_qc",
        *_REGISTRATION_SCALAR_BOUNDS.keys(),
    }
)
_CANAL_DIFF_KEYS: FrozenSet[str] = frozenset({"canal_points_lps", "canal_radius_mm", "canals"})
_LOCK_DIFF_KEYS: FrozenSet[str] = frozenset({"gate", "user_edited", "requires_doctor_confirmation"})
_MACHINE_ID_FIELDS: FrozenSet[str] = frozenset(
    {"case_key", "case_id", "bundle_ref", "real_fdi_confirmed_by", "by"}
)
_KNOWN_GUARD_REASONS: FrozenSet[str] = frozenset(
    {
        "INVALID_IDENTIFIER_TYPE",
        "INVALID_IDENTIFIER_WHITESPACE",
        "INVALID_IDENTIFIER_LENGTH",
        "INVALID_PSEUDONYMOUS_ID",
        "FORBIDDEN_UNICODE_CATEGORY",
        "NON_ASCII_CHARACTER_DETECTED",
        "INVALID_ISO_UTC_TIMESTAMP",
        "PHI_MARKER_DETECTED",
        "PHI_EMAIL_DETECTED",
        "PHI_PHONE_OR_SSN_DETECTED",
        "PHI_PATH_DETECTED",
        "LONG_DIGIT_RUN_DETECTED",
        "F06_DENSITY_CLAIM_DETECTED",
    }
)
_IMPLANT_SLEEVE_OR_KIT_KEYS: FrozenSet[str] = frozenset(
    {
        "sleeve",
        "sleeve_id",
        "sleeve_spec",
        "sleeve_preset",
        "sleeve_inner_diameter_mm",
        "sleeve_outer_diameter_mm",
        "sleeve_height_mm",
        "sleeve_offset_mm",
        "sleeve_wall_mm",
        "sw_guide_tube",
        "kit",
        "kit_id",
        "kit_name",
        "kit_ref",
        "catalog_version",
        "stop_kit",
        "driver_length_mm",
        "drill_depth_mm",
        "surgical_kit",
        "drill_kit",
        "drill_protocol",
        "protocol_kit",
        "catalog_ref",
        "implant_kind",
        "abutment_length_mm",
        "abutment_rotation_deg",
        "tibase",
        "crown_tibase",
        "guided",
        "diameter_mm",
        "graft_type",
    }
)
_SLEEVE_OR_KIT_KEYS: FrozenSet[str] = _IMPLANT_SLEEVE_OR_KIT_KEYS | frozenset({"sleeves"})
_GUIDE_OPTION_KEYS: FrozenSet[str] = frozenset(
    {
        "guide",
        "guide_windows",
        "guide_options",
        "guide_config",
        "guide_preset",
        "guide_params",
        "guide_settings",
        "guide_body",
        "guide_seat",
        "seats",
        "seat_clearance_mm",
        "channel_tol_mm",
        "guide_thickness_mm",
        "endo_thickness_mm",
        "thickness_mm",
        "guide_offset_mm",
        "offset_mm",
        "tube_gap_g_mm",
        "lip_width_mm",
        "guide_lip_mm",
        "sw_tube_wall_mm",
        "guide_wall_mm",
        "handpiece_head_diameter_mm",
        "second_tube_diameter_mm",
        "sleeve_offset_mm",
        "cement_spacer_mm",
        "guide_undercut",
        "undercut",
        "spacing_mm",
        "guide_bore_gap_mm",
        "bore_gap_mm",
        "insertion_axis_lps",
        "insertion_direction",
        "drill_stop",
        "drill_stops",
        "drill_stop_pocket",
        "drill_stop_min_thickness_mm",
        "drill_stop_opening_angle_deg",
        "gingival_curve",
        "edited_rim",
        "footprint",
        "decimate",
        "hugging",
        "inspection_windows",
    }
)


class SessionAutosaveError(ValueError):
    """Base fail-closed zero-echo error for session autosave operations."""


class SessionSecurityError(SessionAutosaveError):
    """Symlink, reparse-point, traversal, size-limit, or PHI/F06 violation."""


class SessionIntegrityError(SessionAutosaveError):
    """Corrupt JSON, invalid envelope structure, non-finite float, or SHA-256 mismatch."""


class SessionMigrationError(SessionAutosaveError):
    """Unsupported/future schema version or clinical-lock invariant violation."""


@dataclass(frozen=True)
class AutosaveSnapshot:
    """Verified immutable session autosave snapshot loaded from a rolling slot."""

    slot_index: int
    path: Path
    schema: str
    payload_schema_version: int
    saved_utc: str
    case_key: str
    payload_sha256: str
    payload: Dict[str, Any]


@dataclass(frozen=True)
class SessionRecoveryDiff:
    """Concise zero-PHI Vietnamese summary comparing saved session vs autosave."""

    added_implants: Tuple[str, ...]
    removed_implants: Tuple[str, ...]
    moved_implants_mm: Dict[str, float]
    sleeve_or_kit_changed: bool
    guide_options_changed: bool
    summary_vi: str
    provenance_changed: bool = False
    registration_changed: bool = False
    canal_changed: bool = False
    review_lock_changed: bool = False


def _is_exact_int(value: object) -> bool:
    return type(value) is int


def _is_exact_number(value: object) -> bool:
    return type(value) is int or type(value) is float


def _has_control_chars(text: str) -> bool:
    return any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp", "Cs")
        for ch in text
    )


def _extract_guard_reason(exc: PhiF06GuardError) -> str:
    msg = str(exc)
    if ": " in msg:
        candidate = msg.rsplit(": ", 1)[1].strip()
        if candidate in _KNOWN_GUARD_REASONS:
            return candidate
    return "GUARD_REJECTED"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_strict_iso_utc(value: object, *, label: str = "timestamp") -> datetime:
    if type(value) is not str:
        raise SessionIntegrityError(f"INVALID_UTC_TIMESTAMP:{label}")
    match = _ISO_UTC_RE.fullmatch(value)
    if match is None:
        raise SessionIntegrityError(f"INVALID_UTC_TIMESTAMP:{label}")
    y = int(match.group("y"))
    mo = int(match.group("mo"))
    d = int(match.group("d"))
    hh = int(match.group("hh"))
    mm = int(match.group("mm"))
    ss = int(match.group("ss"))
    frac = match.group("frac") or ""
    micro = int((frac + "000000")[:6])
    try:
        return datetime(y, mo, d, hh, mm, ss, micro, tzinfo=timezone.utc)
    except ValueError:
        raise SessionIntegrityError(f"INVALID_UTC_TIMESTAMP:{label}") from None


def _normalize_utc_str(value: str, *, label: str = "timestamp") -> str:
    dt = _parse_strict_iso_utc(value, label=label)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _is_symlink_or_reparse(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    if getattr(st, "st_reparse_tag", 0) in _LINK_REPARSE_TAGS:
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _is_allowed_os_root_symlink(path: Path) -> bool:
    if sys.platform != "darwin":
        return False
    expected = _MAC_OS_ROOT_SYMLINKS.get(path.as_posix())
    if expected is None:
        return False
    try:
        return str(os.readlink(path)).lstrip("/") == expected
    except (OSError, ValueError):
        return False


def _validate_raw_path_text(raw_path: Union[str, os.PathLike]) -> str:
    if not isinstance(raw_path, (str, os.PathLike)):
        raise SessionSecurityError("INVALID_PATH_TYPE")
    try:
        raw_str = os.fspath(raw_path)
    except (TypeError, ValueError):
        raise SessionSecurityError("INVALID_PATH_TYPE") from None
    if type(raw_str) is not str or not raw_str.strip():
        raise SessionSecurityError("INVALID_PATH_EMPTY")
    if "\x00" in raw_str or _has_control_chars(raw_str):
        raise SessionSecurityError("INVALID_PATH_CONTROL_CHAR")
    return raw_str


def _walk_and_check_uncollapsed(raw_path: Union[str, os.PathLike], *, must_be_dir_if_exists: bool) -> Path:
    """Validate every segment in an uncollapsed path chain against symlinks/reparse points.

    Unlike ``Path.resolve()`` or ``os.path.abspath()``, this checks each prefix *before* any
    ``..`` component is collapsed, blocking ``symlink/../target`` bypasses.
    """
    raw_str = _validate_raw_path_text(raw_path)
    path_obj = Path(raw_str)

    if path_obj.drive and not path_obj.is_absolute():
        raise SessionSecurityError("INVALID_PATH_DRIVE_RELATIVE")

    if path_obj.is_absolute():
        cur = Path(path_obj.anchor)
        segments = list(path_obj.parts[1:])
    else:
        try:
            cwd = Path(os.getcwd())
        except OSError:
            raise SessionSecurityError("PATH_ACCESS_ERROR") from None
        cur = Path(cwd.anchor)
        segments = list(cwd.parts[1:]) + list(path_obj.parts)

    prev_missing = False
    for part in segments:
        if not part or part == ".":
            continue
        if os.name == "nt" and ":" in part:
            raise SessionSecurityError("INVALID_PATH_ADS")
        if part == "..":
            if prev_missing:
                raise SessionSecurityError("PATH_TRAVERSAL_DETECTED")
            cur = cur / part
        else:
            cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            prev_missing = True
            continue
        except NotADirectoryError:
            raise SessionSecurityError("AUTOSAVE_PATH_NOT_DIRECTORY") from None
        except OSError:
            raise SessionSecurityError("PATH_ACCESS_ERROR") from None

        prev_missing = False
        if _is_symlink_or_reparse(st) and not _is_allowed_os_root_symlink(cur):
            raise SessionSecurityError("SYMLINK_OR_REPARSE_DETECTED")

    if not prev_missing:
        try:
            final_st = os.lstat(cur)
        except FileNotFoundError:
            final_st = None
        except OSError:
            raise SessionSecurityError("PATH_ACCESS_ERROR") from None
        if final_st is not None:
            if _is_symlink_or_reparse(final_st) and not _is_allowed_os_root_symlink(cur):
                raise SessionSecurityError("SYMLINK_OR_REPARSE_DETECTED")
            if must_be_dir_if_exists and not stat.S_ISDIR(final_st.st_mode):
                raise SessionSecurityError("AUTOSAVE_PATH_NOT_DIRECTORY")

    try:
        resolved = cur.resolve()
    except (OSError, RuntimeError, ValueError):
        raise SessionSecurityError("PATH_RESOLUTION_ERROR") from None

    # Double-check resolved existing target is not itself a symlink/reparse point.
    try:
        res_st = os.lstat(resolved)
    except FileNotFoundError:
        return resolved
    except OSError:
        raise SessionSecurityError("PATH_ACCESS_ERROR") from None
    if _is_symlink_or_reparse(res_st):
        raise SessionSecurityError("SYMLINK_OR_REPARSE_DETECTED")
    if must_be_dir_if_exists and not stat.S_ISDIR(res_st.st_mode):
        raise SessionSecurityError("AUTOSAVE_PATH_NOT_DIRECTORY")
    return resolved


def _ensure_safe_directory(raw_dir: Union[str, os.PathLike]) -> Path:
    """Validate and safely create missing directory segments without traversing symlinks."""
    resolved = _walk_and_check_uncollapsed(raw_dir, must_be_dir_if_exists=True)
    try:
        res_st = os.lstat(resolved)
    except FileNotFoundError:
        res_st = None
    except OSError:
        raise SessionSecurityError("PATH_ACCESS_ERROR") from None
    if res_st is not None:
        if _is_symlink_or_reparse(res_st):
            raise SessionSecurityError("SYMLINK_OR_REPARSE_DETECTED")
        if not stat.S_ISDIR(res_st.st_mode):
            raise SessionSecurityError("AUTOSAVE_PATH_NOT_DIRECTORY")
        return resolved

    cur = Path(resolved.anchor)
    for part in resolved.parts[1:]:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            try:
                cur.mkdir(exist_ok=True)
            except OSError:
                raise SessionSecurityError("AUTOSAVE_DIR_CREATE_FAILED") from None
            try:
                st = os.lstat(cur)
            except OSError:
                raise SessionSecurityError("PATH_ACCESS_ERROR") from None
        except OSError:
            raise SessionSecurityError("PATH_ACCESS_ERROR") from None

        if _is_symlink_or_reparse(st) and not _is_allowed_os_root_symlink(cur):
            raise SessionSecurityError("SYMLINK_OR_REPARSE_DETECTED")
        if not stat.S_ISDIR(st.st_mode):
            raise SessionSecurityError("AUTOSAVE_PATH_NOT_DIRECTORY")
    return resolved


def _validate_single_filename(name: str) -> str:
    if (
        type(name) is not str
        or not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or _has_control_chars(name)
        or name.endswith(".")
    ):
        raise SessionSecurityError("INVALID_SLOT_FILENAME")
    if name.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise SessionSecurityError("INVALID_SLOT_FILENAME")
    return name


def _safe_child_path(base_dir: Path, filename: str) -> Path:
    safe_name = _validate_single_filename(filename)
    try:
        base_st = os.lstat(base_dir)
    except FileNotFoundError:
        base_st = None
    except OSError:
        raise SessionSecurityError("PATH_ACCESS_ERROR") from None
    if base_st is not None:
        if _is_symlink_or_reparse(base_st):
            raise SessionSecurityError("SYMLINK_OR_REPARSE_DETECTED")
        if not stat.S_ISDIR(base_st.st_mode):
            raise SessionSecurityError("AUTOSAVE_PATH_NOT_DIRECTORY")
    candidate = base_dir / safe_name
    try:
        st = os.lstat(candidate)
    except FileNotFoundError:
        st = None
    except OSError:
        raise SessionSecurityError("PATH_ACCESS_ERROR") from None
    if st is not None:
        if _is_symlink_or_reparse(st):
            raise SessionSecurityError("SYMLINK_OR_REPARSE_DETECTED")
        if not stat.S_ISREG(st.st_mode):
            raise SessionSecurityError("SLOT_PATH_NOT_REGULAR_FILE")
    try:
        base_resolved = base_dir.resolve()
        cand_resolved = candidate.resolve()
    except (OSError, RuntimeError, ValueError):
        raise SessionSecurityError("PATH_RESOLUTION_ERROR") from None
    if cand_resolved.parent != base_resolved or cand_resolved.name != safe_name:
        raise SessionSecurityError("PATH_TRAVERSAL_DETECTED")
    return candidate


def _read_file_bounded(path: Path, max_bytes: int) -> bytes:
    """Read a regular non-symlink file with bounded size and POSIX ``O_NOFOLLOW`` protection."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        if getattr(exc, "errno", None) == getattr(errno, "ELOOP", -1):
            raise SessionSecurityError("SYMLINK_OR_REPARSE_DETECTED") from None
        raise SessionIntegrityError("FILE_READ_FAILED") from None
    try:
        try:
            st = os.fstat(fd)
        except OSError:
            raise SessionIntegrityError("FILE_READ_FAILED") from None
        if _is_symlink_or_reparse(st):
            raise SessionSecurityError("SYMLINK_OR_REPARSE_DETECTED")
        if not stat.S_ISREG(st.st_mode):
            raise SessionSecurityError("SLOT_PATH_NOT_REGULAR_FILE")
        if st.st_size > max_bytes:
            raise SessionSecurityError("PAYLOAD_TOO_LARGE")
        chunks: List[bytes] = []
        total = 0
        while True:
            try:
                chunk = os.read(fd, min(65536, max_bytes - total + 1))
            except OSError:
                raise SessionIntegrityError("FILE_READ_FAILED") from None
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise SessionSecurityError("PAYLOAD_TOO_LARGE")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _fsync_directory_best_effort(dir_path: Path) -> None:
    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(os.fspath(dir_path), flags)
    except OSError as exc:
        _LOGGER.debug("Directory open for fsync skipped (%s)", type(exc).__name__)
        return
    try:
        os.fsync(fd)
    except OSError as exc:
        _LOGGER.debug("Directory fsync skipped (%s)", type(exc).__name__)
    finally:
        os.close(fd)


def _stage_temp_bytes(target: Path, data: bytes, *, base_dir: Path) -> Path:
    """Write and fsync *data* into a temp file inside *base_dir* without replacing *target*."""
    _safe_child_path(base_dir, target.name)
    tmp_path: Optional[Path] = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        return tmp_path
    except SessionAutosaveError:
        _cleanup_temp_file(tmp_path)
        raise
    except OSError:
        _cleanup_temp_file(tmp_path)
        raise SessionAutosaveError("ATOMIC_WRITE_FAILED") from None


def _commit_staged_bytes(tmp_path: Path, target: Path, *, base_dir: Path) -> Path:
    try:
        _safe_child_path(base_dir, target.name)
        atomic_replace_with_retry(tmp_path, target)
        _fsync_directory_best_effort(target.parent)
        return target
    except SessionAutosaveError:
        raise
    except OSError:
        raise SessionAutosaveError("ATOMIC_WRITE_FAILED") from None


def _cleanup_temp_file(tmp_path: Optional[Path]) -> None:
    if tmp_path is not None:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError as exc:
            _LOGGER.debug("Temp file cleanup skipped (%s)", type(exc).__name__)


def _atomic_write_bytes(target: Path, data: bytes, *, base_dir: Path) -> Path:
    tmp_path: Optional[Path] = None
    try:
        tmp_path = _stage_temp_bytes(target, data, base_dir=base_dir)
        _commit_staged_bytes(tmp_path, target, base_dir=base_dir)
        tmp_path = None
        return target
    finally:
        _cleanup_temp_file(tmp_path)


def _no_duplicate_object_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise SessionIntegrityError("DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _reject_json_constant(_token: str) -> Any:
    raise SessionIntegrityError("NON_FINITE_NUMBER")


def _strict_json_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise SessionIntegrityError("NON_FINITE_NUMBER")
    return val


def _strict_json_loads(raw_text: str) -> Any:
    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_no_duplicate_object_pairs,
            parse_constant=_reject_json_constant,
            parse_float=_strict_json_float,
        )
    except SessionAutosaveError:
        raise
    except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
        raise SessionIntegrityError("INVALID_JSON") from None


def _clone_strict_json(obj: object) -> Any:
    """Iteratively validate exact JSON runtime types and return a detached deep copy."""
    root_sentinel: List[Any] = [None]
    stack: List[Tuple[object, int, List[Any], Any]] = [(obj, 0, root_sentinel, 0)]
    nodes = 0

    while stack:
        cur, depth, parent, slot = stack.pop()
        nodes += 1
        if nodes > _MAX_JSON_NODES:
            raise SessionSecurityError("PAYLOAD_MAX_NODES_EXCEEDED")
        if depth > _MAX_JSON_DEPTH:
            raise SessionSecurityError("PAYLOAD_MAX_DEPTH_EXCEEDED")

        if cur is None:
            value: Any = None
        elif type(cur) is bool or type(cur) is int or type(cur) is str:
            value = cur
        elif type(cur) is float:
            if not math.isfinite(cur):
                raise SessionIntegrityError("NON_FINITE_NUMBER")
            value = cur
        elif type(cur) is dict:
            if len(cur) > _MAX_JSON_NODES - nodes - len(stack):
                raise SessionSecurityError("PAYLOAD_MAX_NODES_EXCEEDED")
            cloned_dict: Dict[str, Any] = {}
            value = cloned_dict
            child_depth = depth + 1
            if child_depth > _MAX_JSON_DEPTH and cur:
                raise SessionSecurityError("PAYLOAD_MAX_DEPTH_EXCEEDED")
            for k, v in cur.items():
                if type(k) is not str:
                    raise SessionIntegrityError("INVALID_JSON_KEY_TYPE")
                cloned_dict[k] = None
                stack.append((v, child_depth, cloned_dict, k))  # type: ignore[arg-type]
        elif type(cur) is list or type(cur) is tuple:
            if len(cur) > _MAX_JSON_NODES - nodes - len(stack):
                raise SessionSecurityError("PAYLOAD_MAX_NODES_EXCEEDED")
            cloned_list: List[Any] = [None] * len(cur)
            value = cloned_list
            child_depth = depth + 1
            if child_depth > _MAX_JSON_DEPTH and cur:
                raise SessionSecurityError("PAYLOAD_MAX_DEPTH_EXCEEDED")
            for idx, item in enumerate(cur):
                stack.append((item, child_depth, cloned_list, idx))
        elif isinstance(cur, float) and not math.isfinite(cur):
            raise SessionIntegrityError("NON_FINITE_NUMBER")
        else:
            raise SessionIntegrityError("INVALID_JSON_VALUE_TYPE")

        parent[slot] = value

    return root_sentinel[0]


def _canonical_json_bytes(obj: object) -> bytes:
    """Serialize *obj* to canonical RFC 8259 UTF-8 bytes (sorted keys, compact, finite)."""
    try:
        return json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except UnicodeEncodeError:
        raise SessionIntegrityError("INVALID_UTF8") from None
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise SessionIntegrityError("NON_CANONICAL_JSON") from None


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_clean_relative_bundle_ref(value: str) -> bool:
    if type(value) is not str or not value or len(value) > 512:
        return False
    if "\\" in value or ":" in value or "//" in value or value.startswith("/") or value.endswith("/"):
        return False
    if not value.isascii() or _has_control_chars(value):
        return False
    parts = value.split("/")
    if not parts or parts[0].lower() in _FORBIDDEN_ROOT_DIRS:
        return False
    for part in parts:
        if (
            not part
            or part in (".", "..")
            or part.endswith(".")
            or _ID_SEG_RE.fullmatch(part) is None
            or part.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES
        ):
            return False
        try:
            validate_clean_identifier(
                part,
                field_name="bundle_ref",
                ascii_only=True,
                max_len=128,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except PhiF06GuardError:
            return False
    try:
        validate_clean_identifier(
            " ".join(parts),
            field_name="bundle_ref",
            ascii_only=True,
            max_len=512,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
        validate_clean_identifier(
            "_".join(parts),
            field_name="bundle_ref",
            ascii_only=True,
            max_len=512,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except PhiF06GuardError:
        return False
    return True


def validate_case_key(case_key: object) -> str:
    """Validate a pseudonymous filename-safe ``case_key`` with zero-echo PHI/F06 checks."""
    if type(case_key) is not str:
        raise SessionSecurityError("INVALID_CASE_KEY:INVALID_IDENTIFIER_TYPE")
    if _MACHINE_HASH_ID_RE.fullmatch(case_key) is not None:
        return case_key
    if case_key.upper() in _WINDOWS_RESERVED_NAMES:
        raise SessionSecurityError("INVALID_CASE_KEY:RESERVED_DEVICE_NAME")
    try:
        return validate_pseudonymous_id(
            case_key,
            field_name="case_key",
            max_len=128,
            allow_dot=False,
        )
    except PhiF06GuardError as exc:
        raise SessionSecurityError(f"INVALID_CASE_KEY:{_extract_guard_reason(exc)}") from None


def _validate_payload_zero_phi(payload: Dict[str, Any]) -> None:
    """Scan every key and string value in *payload* through ``ivn.phi_f06_guard`` (zero echo)."""
    if type(payload) is not dict:
        raise SessionIntegrityError("PAYLOAD_MUST_BE_DICT")

    stack: List[Tuple[object, int, str, Optional[str], Optional[str]]] = [
        (payload, 0, "payload", None, None)
    ]
    nodes = 0

    while stack:
        cur, depth, path, field_key, parent_key = stack.pop()
        nodes += 1
        if nodes > _MAX_JSON_NODES:
            raise SessionSecurityError("PAYLOAD_MAX_NODES_EXCEEDED")
        if depth > _MAX_JSON_DEPTH:
            raise SessionSecurityError("PAYLOAD_MAX_DEPTH_EXCEEDED")

        if cur is None or type(cur) is bool or type(cur) is int:
            continue
        if type(cur) is float:
            if not math.isfinite(cur):
                raise SessionIntegrityError("NON_FINITE_NUMBER")
            continue
        if type(cur) is str:
            if cur == "" and field_key == "note":
                # Real clinic .ivnsess.json audit entries clear free-text note to "".
                continue
            if depth == 1 and field_key in _SHA256_TOP_FIELDS and _SHA256_HEX_RE.fullmatch(cur) is not None:
                continue
            if field_key in _SHA256_PROVENANCE_FIELDS and _SHA256_HEX_RE.fullmatch(cur) is not None:
                continue
            if (
                parent_key == "source_hashes"
                and type(field_key) is str
                and _SOURCE_HASH_FILE_KEY_RE.fullmatch(field_key) is not None
                and _SHA256_HEX_RE.fullmatch(cur) is not None
            ):
                continue
            if field_key == "dcm_sha256_16" and _SHA256_16_HEX_RE.fullmatch(cur) is not None:
                continue
            if field_key in _MACHINE_ID_FIELDS and _MACHINE_HASH_ID_RE.fullmatch(cur) is not None:
                continue
            if depth == 1 and field_key == "bundle_ref" and _is_clean_relative_bundle_ref(cur):
                continue
            try:
                validate_clean_identifier(
                    cur,
                    field_name=path,
                    ascii_only=False,
                    max_len=512,
                    allow_iso_utc=True,
                    allow_dicom_geometry_keys=True,
                )
            except PhiF06GuardError as exc:
                raise SessionSecurityError(f"PHI_OR_GUARD_VIOLATION:{_extract_guard_reason(exc)}") from None
            continue
        if type(cur) is dict:
            if len(cur) > _MAX_JSON_NODES - nodes:
                raise SessionSecurityError("PAYLOAD_MAX_NODES_EXCEEDED")
            child_depth = depth + 1
            for idx, (k, v) in enumerate(cur.items()):
                if type(k) is not str:
                    raise SessionIntegrityError("INVALID_JSON_KEY_TYPE")
                try:
                    validate_clean_identifier(
                        k,
                        field_name=f"{path}[key#{idx}]",
                        ascii_only=False,
                        max_len=128,
                        allow_iso_utc=False,
                        allow_dicom_geometry_keys=True,
                    )
                except PhiF06GuardError as exc:
                    raise SessionSecurityError(f"PHI_OR_GUARD_VIOLATION:{_extract_guard_reason(exc)}") from None
                if child_depth > _MAX_JSON_DEPTH:
                    raise SessionSecurityError("PAYLOAD_MAX_DEPTH_EXCEEDED")
                stack.append((v, child_depth, f"{path}[val#{idx}]", k, field_key))
            continue
        if type(cur) is list or type(cur) is tuple:
            if len(cur) > _MAX_JSON_NODES - nodes:
                raise SessionSecurityError("PAYLOAD_MAX_NODES_EXCEEDED")
            child_depth = depth + 1
            for idx, item in enumerate(cur):
                if child_depth > _MAX_JSON_DEPTH:
                    raise SessionSecurityError("PAYLOAD_MAX_DEPTH_EXCEEDED")
                stack.append((item, child_depth, f"{path}[{idx}]", None, field_key))
            continue
        raise SessionIntegrityError("INVALID_JSON_VALUE_TYPE")


def _validate_schema_version(version: object) -> int:
    if not _is_exact_int(version):
        raise SessionMigrationError("INVALID_SCHEMA_VERSION_TYPE")
    if version < MIN_SCHEMA_VERSION:  # type: ignore[operator]
        raise SessionMigrationError("UNSUPPORTED_LEGACY_SCHEMA_VERSION")
    if version > CURRENT_SCHEMA_VERSION:  # type: ignore[operator]
        raise SessionMigrationError("UNSUPPORTED_FUTURE_SCHEMA_VERSION")
    return version  # type: ignore[return-value]


def _validate_gate_structure(gate: object) -> None:
    if type(gate) is not dict:
        raise SessionMigrationError("INVALID_GATE_STRUCTURE")
    artifacts: Optional[Dict[str, Any]] = None
    if "artifacts" in gate:
        raw_artifacts = gate["artifacts"]
        if type(raw_artifacts) is not dict:
            raise SessionMigrationError("INVALID_GATE_ARTIFACTS")
        artifacts = raw_artifacts
        for aid, art in artifacts.items():
            if type(art) is not dict:
                raise SessionMigrationError("INVALID_GATE_ARTIFACT_ENTRY")
            if "version" in art and (not _is_exact_int(art["version"]) or art["version"] < 1):
                raise SessionMigrationError("INVALID_GATE_ARTIFACT_VERSION")
            if "state" in art and art["state"] not in _ALLOWED_REVIEW_STATES:
                raise SessionMigrationError("INVALID_GATE_ARTIFACT_STATE")
            if "depends_on" in art:
                deps = art["depends_on"]
                if type(deps) not in (list, tuple) or any(type(d) is not str or not d for d in deps):
                    raise SessionMigrationError("INVALID_GATE_DEPENDENCY")
                for dep in deps:
                    if dep == aid or dep not in artifacts:
                        raise SessionMigrationError("INVALID_GATE_DEPENDENCY")
        # Iterative 3-color cycle check on artifact dependency graph.
        color: Dict[str, int] = {}
        for start in artifacts:
            if color.get(start, 0) != 0:
                continue
            dfs: List[Tuple[str, int]] = [(start, 0)]
            while dfs:
                node, phase = dfs.pop()
                if phase == 1:
                    color[node] = 2
                    continue
                if color.get(node, 0) == 2:
                    continue
                color[node] = 1
                dfs.append((node, 1))
                node_deps = artifacts[node].get("depends_on", ())
                for dep in node_deps:
                    st = color.get(dep, 0)
                    if st == 1:
                        raise SessionMigrationError("INVALID_GATE_CYCLE")
                    if st == 0:
                        dfs.append((dep, 0))
    if "log" in gate:
        log = gate["log"]
        if type(log) is not list or any(type(item) is not dict for item in log):
            raise SessionMigrationError("INVALID_GATE_LOG")
        from ivn.review import is_ai_actor

        approved_by_human: Dict[str, bool] = {}
        tracked_version: Dict[str, int] = {}
        for item in log:
            aid = item.get("artifact")
            frm = item.get("from")
            to_state = item.get("to")
            note = item.get("note", "")
            if to_state in _HUMAN_ONLY_LOG_STATES and is_ai_actor(item.get("by")):
                raise SessionMigrationError(
                    "AI_AUTO_APPROVE_FORBIDDEN" if to_state == "approved" else "AI_CLINICAL_ACTION_FORBIDDEN"
                )
            if type(aid) is not str:
                continue
            if frm is None:
                if to_state == "approved":
                    raise SessionMigrationError("INVALID_INITIAL_APPROVAL_STATE")
                tracked_version[aid] = 1
                approved_by_human[aid] = False
                continue
            cur_ver = tracked_version.get(aid)
            if (
                to_state in ("draft_ai", "edited_by_clinician")
                and type(note) is str
                and cur_ver is not None
                and note == f"new version {cur_ver + 1}"
            ):
                tracked_version[aid] = cur_ver + 1
                approved_by_human[aid] = False
                continue
            if to_state == "approved":
                approved_by_human[aid] = True
            elif to_state is not None:
                approved_by_human[aid] = False
        if artifacts is not None:
            for aid, art in artifacts.items():
                if art.get("state") == "approved":
                    if approved_by_human.get(aid) is not True:
                        raise SessionMigrationError("UNLOGGED_APPROVAL_STATE")
                    if aid in tracked_version and "version" in art and art["version"] != tracked_version[aid]:
                        raise SessionMigrationError("UNLOGGED_APPROVAL_STATE")
    elif artifacts is not None:
        if any(art.get("state") == "approved" for art in artifacts.values()):
            raise SessionMigrationError("UNLOGGED_APPROVAL_STATE")
    # After verifying actor/log integrity, verify transitive upstream approval invariant.
    if artifacts is not None:
        for aid, art in artifacts.items():
            if art.get("state") != "approved":
                continue
            seen = set()
            stack = list(art.get("depends_on", ()))
            while stack:
                dep = stack.pop()
                if dep in seen:
                    continue
                seen.add(dep)
                dep_art = artifacts[dep]
                if dep_art.get("state") != "approved":
                    raise SessionMigrationError("UPSTREAM_NOT_APPROVED")
                stack.extend(dep_art.get("depends_on", ()))
    if "intake_block_reasons" in gate:
        reasons = gate["intake_block_reasons"]
        if type(reasons) is not list or any(type(item) is not str for item in reasons):
            raise SessionMigrationError("INVALID_GATE_BLOCK_REASONS")


def _validate_schema_migrations(migrations: object) -> None:
    if type(migrations) is not list:
        raise SessionMigrationError("INVALID_SCHEMA_MIGRATIONS")
    for entry in migrations:
        if type(entry) is not dict:
            raise SessionMigrationError("INVALID_SCHEMA_MIGRATIONS")
        if "from_version" in entry:
            fv = entry["from_version"]
            if not _is_exact_int(fv) or fv < MIN_SCHEMA_VERSION or fv > CURRENT_SCHEMA_VERSION:
                raise SessionMigrationError("UNSUPPORTED_SCHEMA_MIGRATION_RECORD")
        if "to_version" in entry:
            tv = entry["to_version"]
            if not _is_exact_int(tv) or tv < MIN_SCHEMA_VERSION or tv > CURRENT_SCHEMA_VERSION:
                raise SessionMigrationError("UNSUPPORTED_SCHEMA_MIGRATION_RECORD")
        if "from_version" in entry and "to_version" in entry and entry["from_version"] > entry["to_version"]:
            raise SessionMigrationError("UNSUPPORTED_SCHEMA_MIGRATION_RECORD")


def _artifact_current_version_edited(gate: Dict[str, Any], artifact_id: str) -> bool:
    artifacts = gate.get("artifacts")
    art = artifacts.get(artifact_id) if type(artifacts) is dict else None
    if type(art) is not dict:
        return False
    if art.get("state") == "edited_by_clinician":
        return True
    log = gate.get("log")
    if type(log) is not list:
        return False
    art_ver = art.get("version")
    ver = 0
    edited = False
    for ev in log:
        if type(ev) is not dict or ev.get("artifact") != artifact_id:
            continue
        frm = ev.get("from")
        to = ev.get("to")
        note = ev.get("note", "")
        if frm is None:
            ver = 1
            edited = to == "edited_by_clinician"
        elif (
            to in ("draft_ai", "edited_by_clinician")
            and note == f"new version {ver + 1}"
            and _is_exact_int(art_ver)
            and ver + 1 <= art_ver
        ):
            ver += 1
            edited = to == "edited_by_clinician"
        elif to == "edited_by_clinician" or frm == "edited_by_clinician":
            edited = True
    return edited


def _check_clinical_lock_consistency(payload: Dict[str, Any]) -> None:
    cad = payload.get("cad")
    if cad is None:
        return
    if type(cad) is not dict:
        raise SessionMigrationError("INVALID_CAD_STRUCTURE")
    if "user_edited" in cad and type(cad["user_edited"]) is not bool:
        raise SessionMigrationError("INVALID_CAD_LOCK_FLAG")
    if "requires_doctor_confirmation" in cad and type(cad["requires_doctor_confirmation"]) is not bool:
        raise SessionMigrationError("INVALID_CAD_LOCK_FLAG")
    if cad.get("user_edited") is True and cad.get("requires_doctor_confirmation") is not True:
        raise SessionMigrationError("CLINICAL_LOCK_INCONSISTENT")
    gate = payload.get("gate")
    if type(gate) is dict and type(gate.get("artifacts")) is dict:
        for aid, art in gate["artifacts"].items():
            if type(art) is not dict:
                continue
            state = art.get("state")
            needs_edit_lock = state == "edited_by_clinician" or (
                state in ("under_review", "rejected") and _artifact_current_version_edited(gate, aid)
            )
            if needs_edit_lock and (
                cad.get("user_edited") is not True or cad.get("requires_doctor_confirmation") is not True
            ):
                raise SessionMigrationError("CLINICAL_LOCK_INCONSISTENT")


def _validate_scalar_bound(value: object, *, low: float, high: Optional[float], code: str) -> None:
    if value is None:
        return
    if not _is_exact_number(value):
        raise SessionIntegrityError(code)
    num = float(value)
    if not math.isfinite(num):
        raise SessionIntegrityError("NON_FINITE_NUMBER")
    if num < low or (high is not None and num > high):
        raise SessionIntegrityError(code)


def _validate_rigid_matrix_4x4(matrix: object) -> None:
    if matrix is None:
        return
    if type(matrix) not in (list, tuple) or len(matrix) != 4:
        raise SessionMigrationError("NON_RIGID_REGISTRATION_TRANSFORM")
    clean_rows: List[List[float]] = []
    for row in matrix:
        if type(row) not in (list, tuple) or len(row) != 4:
            raise SessionMigrationError("NON_RIGID_REGISTRATION_TRANSFORM")
        clean_row: List[float] = []
        for elem in row:
            if not _is_exact_number(elem):
                raise SessionMigrationError("NON_RIGID_REGISTRATION_TRANSFORM")
            num = float(elem)
            if not math.isfinite(num):
                raise SessionIntegrityError("NON_FINITE_NUMBER")
            clean_row.append(num)
        clean_rows.append(clean_row)
    from ivn.frames import FrameError, assert_rigid

    try:
        assert_rigid(clean_rows, tol=1e-9, name="transform_ios_to_cbct")
    except FrameError:
        raise SessionMigrationError("NON_RIGID_REGISTRATION_TRANSFORM") from None


def _validate_registration_state(payload: Dict[str, Any]) -> None:
    cad = payload.get("cad")
    cad_dict = cad if type(cad) is dict else {}
    if "registration_matrix_lps" in cad_dict:
        _validate_rigid_matrix_4x4(cad_dict["registration_matrix_lps"])
    if "registration_matrix_lps" in payload:
        _validate_rigid_matrix_4x4(payload["registration_matrix_lps"])
    for container in (payload, cad_dict):
        for key, (low, high) in _REGISTRATION_SCALAR_BOUNDS.items():
            if key in container:
                _validate_scalar_bound(container[key], low=low, high=high, code="INVALID_REGISTRATION_METRIC")
        if "registration_qc" in container and container["registration_qc"] is not None:
            qc = container["registration_qc"]
            if type(qc) is not dict:
                raise SessionIntegrityError("INVALID_REGISTRATION_QC")
            for key, (low, high) in _REGISTRATION_SCALAR_BOUNDS.items():
                if key in qc:
                    _validate_scalar_bound(qc[key], low=low, high=high, code="INVALID_REGISTRATION_METRIC")
            if "failed_checks" in qc:
                fc = qc["failed_checks"]
                if type(fc) not in (list, tuple) or any(type(item) is not str for item in fc):
                    raise SessionIntegrityError("INVALID_REGISTRATION_QC")


def _validate_session_invariants(payload: Dict[str, Any], *, require_version: bool) -> None:
    if require_version and "version" not in payload:
        raise SessionMigrationError("MISSING_SCHEMA_VERSION")
    if "version" in payload:
        _validate_schema_version(payload["version"])
    if "format" in payload and payload["format"] != SESSION_FORMAT:
        raise SessionMigrationError("UNSUPPORTED_SESSION_FORMAT")
    if "frame" in payload and payload["frame"] != "CBCT_LPS":
        raise SessionMigrationError("UNSUPPORTED_COORDINATE_FRAME")
    if "cad" in payload and "frame" not in payload:
        raise SessionMigrationError("MISSING_FRAME_DECLARATION")
    if "gate" in payload:
        _validate_gate_structure(payload["gate"])
    if "schema_migrations" in payload:
        _validate_schema_migrations(payload["schema_migrations"])
    _check_clinical_lock_consistency(payload)
    _validate_registration_state(payload)


def _assert_clinical_locks_preserved(before: Dict[str, Any], after: Dict[str, Any]) -> None:
    if "gate" in before:
        if "gate" not in after or after["gate"] != before["gate"]:
            raise SessionMigrationError("REVIEW_GRAPH_MUTATED_BY_MIGRATION")
    for prov_key in ("bundle_manifest_sha256", "source_hashes", "provenance", "dcm_sha256_16", "registration_qc"):
        if prov_key in before and after.get(prov_key) != before[prov_key]:
            raise SessionMigrationError("PROVENANCE_MUTATED_BY_MIGRATION")
    before_cad = before.get("cad")
    after_cad = after.get("cad")
    if type(before_cad) is dict:
        if type(after_cad) is not dict:
            raise SessionMigrationError("CAD_STATE_LOST_BY_MIGRATION")
        for flag_name in ("user_edited", "requires_doctor_confirmation"):
            if flag_name in before_cad and after_cad.get(flag_name) != before_cad[flag_name]:
                raise SessionMigrationError("CLINICAL_LOCK_WEAKENED_BY_MIGRATION")
        for cad_key in ("registration_matrix_lps", "registration_qc"):
            if cad_key in before_cad and after_cad.get(cad_key) != before_cad[cad_key]:
                raise SessionMigrationError("PROVENANCE_MUTATED_BY_MIGRATION")


def migrate_session_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically migrate an older ``.ivnsess.json`` payload to ``CURRENT_SCHEMA_VERSION``.

    Properties:
    - Pure, deterministic, idempotent, and non-mutating (returns a detached copy).
    - Preserves ``gate`` (``ReviewGraph`` artifacts, audit log, intake block reasons) and
      clinical confirmation flags 100% untouched; never auto-approves any draft or weakens
      any lock.
    - Fails closed on unknown future major versions (``version > CURRENT_SCHEMA_VERSION``),
      unsupported legacy versions (``version < MIN_SCHEMA_VERSION``), bad formats/frames,
      non-finite floats, and PHI/F06 leaks.
    """
    if type(payload) is not dict:
        raise SessionMigrationError("SESSION_PAYLOAD_MUST_BE_DICT")

    clean_before = _clone_strict_json(payload)
    _validate_session_invariants(clean_before, require_version=True)
    src_version = clean_before["version"]
    _validate_payload_zero_phi(clean_before)

    migrated = _clone_strict_json(clean_before)
    if src_version == 1:
        old_digest = migrated.pop("content_sha256", None)
        if old_digest is not None:
            if type(old_digest) is not str or _SHA256_HEX_RE.fullmatch(old_digest) is None:
                raise SessionIntegrityError("INVALID_CONTENT_SHA256")
            migrated["source_content_sha256"] = old_digest
        migrated["version"] = 2
        migrations = migrated.get("schema_migrations")
        if type(migrations) is not list:
            migrations = []
        v1_v2_record = {
            "from_version": 1,
            "to_version": 2,
            "policy": MIGRATION_POLICY_TAG,
        }
        if v1_v2_record not in migrations:
            migrations.append(v1_v2_record)
        migrated["schema_migrations"] = migrations
        meta = migrated.get("autosave_meta")
        if type(meta) is not dict:
            meta = {}
        meta["recovery_capable"] = True
        meta["migrated_from_version"] = 1
        migrated["autosave_meta"] = meta
        migrated["content_sha256"] = _sha256_hex(_canonical_json_bytes(migrated))
    elif src_version == CURRENT_SCHEMA_VERSION:
        # Validate self-consistency if caller already has v2.
        if "schema_migrations" in migrated:
            _validate_schema_migrations(migrated["schema_migrations"])
        if "autosave_meta" in migrated and type(migrated["autosave_meta"]) is not dict:
            raise SessionMigrationError("INVALID_AUTOSAVE_META")
    else:  # pragma: no cover - unreachable while MIN=1, CURRENT=2
        raise SessionMigrationError("UNSUPPORTED_SCHEMA_VERSION")

    _assert_clinical_locks_preserved(clean_before, migrated)
    _validate_payload_zero_phi(migrated)
    return migrated


def _validate_point3(value: object) -> Tuple[float, float, float]:
    if type(value) not in (list, tuple) or len(value) != 3:
        raise SessionAutosaveError("INVALID_IMPLANT_VECTOR")
    coords: List[float] = []
    for elem in value:
        if not _is_exact_number(elem):
            raise SessionAutosaveError("INVALID_IMPLANT_VECTOR")
        num = float(elem)
        if not math.isfinite(num):
            raise SessionIntegrityError("NON_FINITE_NUMBER")
        coords.append(num)
    return (coords[0], coords[1], coords[2])


def _vec_dist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _pose_displacement_mm(old_pose: Dict[str, Any], new_pose: Dict[str, Any]) -> float:
    old_plat = _validate_point3(old_pose["platform_lps"]) if "platform_lps" in old_pose else None
    new_plat = _validate_point3(new_pose["platform_lps"]) if "platform_lps" in new_pose else None
    if old_plat is None or new_plat is None:
        return 0.0
    max_disp = _vec_dist(old_plat, new_plat)

    has_lengths = (
        "length_mm" in old_pose
        and "length_mm" in new_pose
        and _is_exact_number(old_pose["length_mm"])
        and _is_exact_number(new_pose["length_mm"])
    )
    if has_lengths:
        old_len = float(old_pose["length_mm"])
        new_len = float(new_pose["length_mm"])
        if not (math.isfinite(old_len) and math.isfinite(new_len)):
            raise SessionIntegrityError("NON_FINITE_NUMBER")
        if old_len <= 0.0 or new_len <= 0.0:
            raise SessionAutosaveError("INVALID_IMPLANT_LENGTH")
        if "axis_lps" in old_pose and "axis_lps" in new_pose:
            old_axis = _validate_point3(old_pose["axis_lps"])
            new_axis = _validate_point3(new_pose["axis_lps"])
            old_norm = math.sqrt(old_axis[0] ** 2 + old_axis[1] ** 2 + old_axis[2] ** 2)
            new_norm = math.sqrt(new_axis[0] ** 2 + new_axis[1] ** 2 + new_axis[2] ** 2)
            if old_norm == 0.0 or new_norm == 0.0:
                raise SessionAutosaveError("INVALID_IMPLANT_AXIS")
            old_apex = (
                old_plat[0] + old_axis[0] / old_norm * old_len,
                old_plat[1] + old_axis[1] / old_norm * old_len,
                old_plat[2] + old_axis[2] / old_norm * old_len,
            )
            new_apex = (
                new_plat[0] + new_axis[0] / new_norm * new_len,
                new_plat[1] + new_axis[1] / new_norm * new_len,
                new_plat[2] + new_axis[2] / new_norm * new_len,
            )
            max_disp = max(max_disp, _vec_dist(old_apex, new_apex))
        else:
            max_disp = max(max_disp, abs(new_len - old_len))
    return max_disp


def _extract_implants(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    implants: Dict[str, Dict[str, Any]] = {}
    cad = payload.get("cad")
    cad_dict = cad if type(cad) is dict else {}

    # Canonical DIBIX single-implant pose.
    single_pose = cad_dict.get("implant_pose")
    if type(single_pose) is dict:
        site_fdi = payload.get("site_fdi")
        if _is_exact_int(site_fdi) and 11 <= site_fdi <= 48 and 1 <= (site_fdi % 10) <= 8:  # type: ignore[operator]
            key = f"FDI-{site_fdi}"
        else:
            key = "implant_primary"
        implants[key] = single_pose

    # Forward-compatible multi-implant containers under cad["implants"] or payload["implants"].
    for container in (cad_dict.get("implants"), payload.get("implants")):
        if type(container) is dict:
            for raw_id, entry in container.items():
                if type(entry) is not dict:
                    raise SessionAutosaveError("INVALID_IMPLANT_ENTRY")
                try:
                    clean_id = validate_clean_identifier(
                        raw_id,
                        field_name="implant_id",
                        ascii_only=False,
                        max_len=128,
                        allow_iso_utc=False,
                        allow_dicom_geometry_keys=False,
                    )
                except PhiF06GuardError as exc:
                    raise SessionSecurityError(f"PHI_OR_GUARD_VIOLATION:{_extract_guard_reason(exc)}") from None
                if clean_id in implants:
                    raise SessionAutosaveError("DUPLICATE_IMPLANT_ID")
                implants[clean_id] = entry
        elif type(container) is list:
            for idx, entry in enumerate(container):
                if type(entry) is not dict:
                    raise SessionAutosaveError("INVALID_IMPLANT_ENTRY")
                raw_id = entry.get("id", entry.get("implant_id"))
                if raw_id is not None:
                    try:
                        clean_id = validate_clean_identifier(
                            raw_id,
                            field_name="implant_id",
                            ascii_only=False,
                            max_len=128,
                            allow_iso_utc=False,
                            allow_dicom_geometry_keys=False,
                        )
                    except PhiF06GuardError as exc:
                        raise SessionSecurityError(f"PHI_OR_GUARD_VIOLATION:{_extract_guard_reason(exc)}") from None
                elif _is_exact_int(entry.get("fdi")) and 11 <= entry["fdi"] <= 48 and 1 <= (entry["fdi"] % 10) <= 8:
                    clean_id = f"FDI-{entry['fdi']}"
                else:
                    clean_id = f"implant_{idx + 1}"
                if clean_id in implants:
                    raise SessionAutosaveError("DUPLICATE_IMPLANT_ID")
                implants[clean_id] = entry

    return implants


def _normalize_for_equality(obj: Any) -> Any:
    """Normalize int/float representation (e.g. 3 vs 3.0) for spurious-diff-free comparison."""
    if obj is None or type(obj) is bool or type(obj) is str:
        return obj
    if type(obj) is int or type(obj) is float:
        num = float(obj)
        if not math.isfinite(num):
            raise SessionIntegrityError("NON_FINITE_NUMBER")
        return num
    if type(obj) is list or type(obj) is tuple:
        return [_normalize_for_equality(x) for x in obj]
    if type(obj) is dict:
        return {k: _normalize_for_equality(v) for k, v in sorted(obj.items())}
    raise SessionIntegrityError("INVALID_JSON_VALUE_TYPE")


def _canonical_section_bytes(payload: Dict[str, Any], keys: FrozenSet[str]) -> bytes:
    cad = payload.get("cad")
    cad_dict = cad if type(cad) is dict else {}

    def _collect(src: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k in sorted(keys):
            if k not in src:
                continue
            val = src[k]
            if k in _EMPTY_OMITTED_LIST_KEYS and type(val) in (list, tuple) and len(val) == 0:
                continue
            out[k] = _normalize_for_equality(val)
        return out

    section = {
        "top": _collect(payload),
        "cad": _collect(cad_dict),
    }
    return _canonical_json_bytes(section)


def _format_id_list(ids: Tuple[str, ...]) -> str:
    if len(ids) <= _MAX_DIFF_LIST_ITEMS:
        return ", ".join(ids)
    shown = ", ".join(ids[:_MAX_DIFF_LIST_ITEMS])
    return f"{shown} và {len(ids) - _MAX_DIFF_LIST_ITEMS} khác"


def compute_session_recovery_diff(
    last_saved_payload: Optional[Dict[str, Any]],
    autosave_payload: Dict[str, Any],
) -> SessionRecoveryDiff:
    """Compare last saved session vs autosave and return a zero-PHI Vietnamese recovery summary."""
    if last_saved_payload is None:
        base_raw: Dict[str, Any] = {}
    elif type(last_saved_payload) is dict:
        base_raw = _clone_strict_json(last_saved_payload)
    else:
        raise SessionAutosaveError("LAST_SAVED_PAYLOAD_MUST_BE_DICT_OR_NONE")
    if type(autosave_payload) is not dict:
        raise SessionAutosaveError("AUTOSAVE_PAYLOAD_MUST_BE_DICT")
    auto_raw = _clone_strict_json(autosave_payload)

    _validate_payload_zero_phi(base_raw)
    _validate_payload_zero_phi(auto_raw)
    _validate_registration_state(base_raw)
    _validate_registration_state(auto_raw)

    old_implants = _extract_implants(base_raw)
    new_implants = _extract_implants(auto_raw)

    old_ids = set(old_implants)
    new_ids = set(new_implants)
    added = tuple(sorted(new_ids - old_ids))
    removed = tuple(sorted(old_ids - new_ids))

    moved: Dict[str, float] = {}
    sleeve_or_kit_changed = _canonical_section_bytes(base_raw, _SLEEVE_OR_KIT_KEYS) != _canonical_section_bytes(
        auto_raw, _SLEEVE_OR_KIT_KEYS
    )

    for implant_id in sorted(old_ids & new_ids):
        old_entry = old_implants[implant_id]
        new_entry = new_implants[implant_id]
        disp = _pose_displacement_mm(old_entry, new_entry)
        if disp > _DISPLACEMENT_EPS_MM:
            rounded = round(disp, 3)
            if rounded > 0.0:
                moved[implant_id] = rounded
        if not sleeve_or_kit_changed:
            old_sk = {
                k: _normalize_for_equality(old_entry[k]) for k in _IMPLANT_SLEEVE_OR_KIT_KEYS if k in old_entry
            }
            new_sk = {
                k: _normalize_for_equality(new_entry[k]) for k in _IMPLANT_SLEEVE_OR_KIT_KEYS if k in new_entry
            }
            if _canonical_json_bytes(old_sk) != _canonical_json_bytes(new_sk):
                sleeve_or_kit_changed = True

    guide_options_changed = _canonical_section_bytes(base_raw, _GUIDE_OPTION_KEYS) != _canonical_section_bytes(
        auto_raw, _GUIDE_OPTION_KEYS
    )
    provenance_changed = _canonical_section_bytes(base_raw, _PROVENANCE_DIFF_KEYS) != _canonical_section_bytes(
        auto_raw, _PROVENANCE_DIFF_KEYS
    )
    registration_changed = _canonical_section_bytes(
        base_raw, _REGISTRATION_DIFF_KEYS
    ) != _canonical_section_bytes(auto_raw, _REGISTRATION_DIFF_KEYS)
    canal_changed = _canonical_section_bytes(base_raw, _CANAL_DIFF_KEYS) != _canonical_section_bytes(
        auto_raw, _CANAL_DIFF_KEYS
    )
    review_lock_changed = _canonical_section_bytes(base_raw, _LOCK_DIFF_KEYS) != _canonical_section_bytes(
        auto_raw, _LOCK_DIFF_KEYS
    )

    parts: List[str] = []
    if added:
        parts.append(f"thêm {len(added)} implant ({_format_id_list(added)})")
    if removed:
        parts.append(f"xóa {len(removed)} implant ({_format_id_list(removed)})")
    if moved:
        moved_items = sorted(moved.items())

        def _fmt_mm(val: float) -> str:
            return f"{val:.3f}" if val < 0.01 else f"{val:.2f}"

        if len(moved_items) <= _MAX_DIFF_LIST_ITEMS:
            moved_text = ", ".join(f"{k}: {_fmt_mm(v)} mm" for k, v in moved_items)
        else:
            shown = ", ".join(f"{k}: {_fmt_mm(v)} mm" for k, v in moved_items[:_MAX_DIFF_LIST_ITEMS])
            moved_text = f"{shown} và {len(moved_items) - _MAX_DIFF_LIST_ITEMS} khác"
        parts.append(f"dịch chuyển {len(moved_items)} implant ({moved_text})")
    if sleeve_or_kit_changed:
        parts.append("thay đổi sleeve hoặc bộ kit")
    if guide_options_changed:
        parts.append("thay đổi tùy chọn máng hướng dẫn")
    if provenance_changed:
        parts.append("thay đổi dữ liệu nguồn CBCT hoặc IOS")
    if registration_changed:
        parts.append("thay đổi ma trận đăng ký hoặc chỉ số RMS")
    if canal_changed:
        parts.append("thay đổi ống thần kinh")
    if review_lock_changed:
        parts.append("thay đổi trạng thái ReviewGraph hoặc khóa lâm sàng")

    if not parts:
        summary_vi = (
            "Không phát hiện thay đổi hình học implant, bộ kit và sleeve, tùy chọn máng hướng dẫn, "
            "dữ liệu nguồn, đăng ký, ống thần kinh hoặc trạng thái duyệt so với bản đã lưu gần nhất."
        )
    else:
        summary_vi = f"Thay đổi chưa lưu: {'; '.join(parts)}."

    return SessionRecoveryDiff(
        added_implants=added,
        removed_implants=removed,
        moved_implants_mm=moved,
        sleeve_or_kit_changed=sleeve_or_kit_changed,
        guide_options_changed=guide_options_changed,
        summary_vi=summary_vi,
        provenance_changed=provenance_changed,
        registration_changed=registration_changed,
        canal_changed=canal_changed,
        review_lock_changed=review_lock_changed,
    )


class SessionAutosaveManager:
    """Crash-safe atomic rolling autosave journal for DIBIX ``.ivnsess.json`` sessions."""

    def __init__(
        self,
        autosave_dir: Union[str, os.PathLike],
        *,
        max_slots: int = DEFAULT_MAX_SLOTS,
        max_payload_bytes: int = MAX_PAYLOAD_BYTES,
    ) -> None:
        if not _is_exact_int(max_slots) or max_slots < 1 or max_slots > MAX_ALLOWED_SLOTS:
            raise SessionAutosaveError("INVALID_MAX_SLOTS")
        if not _is_exact_int(max_payload_bytes) or max_payload_bytes < 1 or max_payload_bytes > MAX_PAYLOAD_BYTES:
            raise SessionAutosaveError("INVALID_MAX_PAYLOAD_BYTES")
        self._raw_autosave_dir: Union[str, os.PathLike] = autosave_dir
        self._autosave_dir: Path = _walk_and_check_uncollapsed(autosave_dir, must_be_dir_if_exists=True)
        self._max_slots: int = max_slots
        self._max_payload_bytes: int = max_payload_bytes

    @property
    def autosave_dir(self) -> Path:
        return self._autosave_dir

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def max_payload_bytes(self) -> int:
        return self._max_payload_bytes

    def _refresh_safe_dir(self, *, create: bool) -> Path:
        if create:
            resolved = _ensure_safe_directory(self._raw_autosave_dir)
        else:
            resolved = _walk_and_check_uncollapsed(self._raw_autosave_dir, must_be_dir_if_exists=True)
        self._autosave_dir = resolved
        return resolved

    def slot_path(self, slot_index: int) -> Path:
        """Return verified path for rolling slot ``autosave_{slot_index}.ivnsess.json``."""
        if not _is_exact_int(slot_index) or slot_index < 0 or slot_index >= self._max_slots:
            raise SessionAutosaveError("INVALID_SLOT_INDEX")
        base_dir = self._refresh_safe_dir(create=False)
        return _safe_child_path(base_dir, f"{_SLOT_PREFIX}{slot_index}{SESSION_SUFFIX}")

    def sentinel_path(self) -> Path:
        """Return verified path for ``autosave_state.json``."""
        base_dir = self._refresh_safe_dir(create=False)
        return _safe_child_path(base_dir, SENTINEL_FILENAME)

    def _verify_envelope_bytes(self, raw_bytes: bytes, *, slot_index: int, path: Path) -> AutosaveSnapshot:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raise SessionIntegrityError("INVALID_UTF8") from None
        envelope = _strict_json_loads(text)
        if type(envelope) is not dict or frozenset(envelope.keys()) != _ENVELOPE_KEYS:
            raise SessionIntegrityError("INVALID_ENVELOPE_SCHEMA")
        if envelope["schema"] != AUTOSAVE_ENVELOPE_SCHEMA:
            raise SessionIntegrityError("UNSUPPORTED_ENVELOPE_SCHEMA")
        raw_ver = envelope["payload_schema_version"]
        try:
            payload_version = _validate_schema_version(raw_ver)
        except SessionMigrationError:
            raise SessionIntegrityError("INVALID_PAYLOAD_SCHEMA_VERSION") from None
        saved_utc = _normalize_utc_str(envelope["saved_utc"], label="saved_utc")
        clean_case_key = validate_case_key(envelope["case_key"])
        recorded_sha = envelope["payload_sha256"]
        if type(recorded_sha) is not str or _SHA256_HEX_RE.fullmatch(recorded_sha) is None:
            raise SessionIntegrityError("INVALID_PAYLOAD_SHA256")
        payload = envelope["payload"]
        if type(payload) is not dict:
            raise SessionIntegrityError("PAYLOAD_MUST_BE_DICT")
        # Enforce strict JSON types, finite floats, depth and node caps BEFORE canonicalization.
        detached_payload = _clone_strict_json(payload)
        computed_sha = _sha256_hex(_canonical_json_bytes(detached_payload))
        if not hmac.compare_digest(recorded_sha, computed_sha):
            raise SessionIntegrityError("PAYLOAD_SHA256_MISMATCH")
        if "version" in detached_payload:
            if not _is_exact_int(detached_payload["version"]) or detached_payload["version"] != payload_version:
                raise SessionIntegrityError("PAYLOAD_VERSION_MISMATCH")
        _validate_payload_zero_phi(detached_payload)
        _validate_session_invariants(detached_payload, require_version=False)
        return AutosaveSnapshot(
            slot_index=slot_index,
            path=path,
            schema=AUTOSAVE_ENVELOPE_SCHEMA,
            payload_schema_version=payload_version,
            saved_utc=saved_utc,
            case_key=clean_case_key,
            payload_sha256=recorded_sha,
            payload=detached_payload,
        )

    def read_slot(self, slot_index: int) -> AutosaveSnapshot:
        """Read and strictly verify a single autosave slot (raises on corruption or security errors)."""
        path = self.slot_path(slot_index)
        raw_bytes = _read_file_bounded(path, self._max_payload_bytes)
        return self._verify_envelope_bytes(raw_bytes, slot_index=slot_index, path=path)

    def _rotate_slots_before_write(self, base_dir: Path) -> None:
        if self._max_slots <= 1:
            return
        slot0 = _safe_child_path(base_dir, f"{_SLOT_PREFIX}0{SESSION_SUFFIX}")
        # Avoid evicting intact older snapshots if slot 0 is missing, unreadable, or corrupt.
        try:
            slot0_bytes = _read_file_bounded(slot0, self._max_payload_bytes)
            self._verify_envelope_bytes(slot0_bytes, slot_index=0, path=slot0)
        except FileNotFoundError:
            return
        except SessionIntegrityError as exc:
            _LOGGER.warning("Skipping rotation of corrupt autosave slot 0 (%s)", str(exc))
            return

        for idx in range(self._max_slots - 1, 0, -1):
            src = _safe_child_path(base_dir, f"{_SLOT_PREFIX}{idx - 1}{SESSION_SUFFIX}")
            dst = _safe_child_path(base_dir, f"{_SLOT_PREFIX}{idx}{SESSION_SUFFIX}")
            if idx == 1:
                src_bytes = slot0_bytes
            else:
                try:
                    src_bytes = _read_file_bounded(src, self._max_payload_bytes)
                    self._verify_envelope_bytes(src_bytes, slot_index=idx - 1, path=src)
                except FileNotFoundError:
                    continue
                except SessionIntegrityError as exc:
                    _LOGGER.warning(
                        "Skipping rotation of corrupt autosave slot %d (%s)", idx - 1, str(exc)
                    )
                    continue
            _atomic_write_bytes(dst, src_bytes, base_dir=base_dir)

    def _load_state(self, base_dir: Path) -> Optional[Dict[str, Any]]:
        path = _safe_child_path(base_dir, SENTINEL_FILENAME)
        try:
            raw_bytes = _read_file_bounded(path, _MAX_STATE_FILE_BYTES)
        except FileNotFoundError:
            return None
        try:
            data = _strict_json_loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, SessionIntegrityError) as exc:
            _LOGGER.warning("Autosave sentinel rejected (%s)", str(exc) if isinstance(exc, SessionIntegrityError) else "INVALID_UTF8")
            return None
        if type(data) is not dict or frozenset(data.keys()) != _STATE_KEYS:
            _LOGGER.warning("Autosave sentinel rejected (INVALID_STATE_SCHEMA)")
            return None
        if data["schema"] != STATE_SCHEMA or type(data["cases"]) is not dict:
            _LOGGER.warning("Autosave sentinel rejected (INVALID_STATE_SCHEMA)")
            return None
        cases: Dict[str, Any] = {}
        for raw_key, entry in data["cases"].items():
            try:
                clean_key = validate_case_key(raw_key)
            except SessionSecurityError:
                _LOGGER.warning("Autosave sentinel rejected (INVALID_CASE_KEY)")
                return None
            if type(entry) is not dict or not frozenset(entry.keys()).issubset(_CASE_STATE_KEYS):
                _LOGGER.warning("Autosave sentinel rejected (INVALID_CASE_STATE)")
                return None
            for bkey in ("clean_shutdown", "dirty"):
                if bkey in entry and type(entry[bkey]) is not bool:
                    _LOGGER.warning("Autosave sentinel rejected (INVALID_CASE_STATE_FLAG)")
                    return None
            for tkey in ("last_autosave_utc", "last_clean_shutdown_utc", "last_saved_utc"):
                if tkey in entry and entry[tkey] is not None:
                    try:
                        _parse_strict_iso_utc(entry[tkey], label=tkey)
                    except SessionIntegrityError:
                        _LOGGER.warning("Autosave sentinel rejected (INVALID_CASE_STATE_TS)")
                        return None
            for hkey in ("last_autosave_sha256", "last_clean_payload_sha256", "last_saved_payload_sha256"):
                if hkey in entry and entry[hkey] is not None and (
                    type(entry[hkey]) is not str or _SHA256_HEX_RE.fullmatch(entry[hkey]) is None
                ):
                    _LOGGER.warning("Autosave sentinel rejected (INVALID_CASE_STATE_HASH)")
                    return None
            cases[clean_key] = entry
        return {"schema": STATE_SCHEMA, "cases": cases}

    def _write_state(self, base_dir: Path, state: Dict[str, Any]) -> None:
        raw = _canonical_json_bytes(state) + b"\n"
        if len(raw) > _MAX_STATE_FILE_BYTES:
            raise SessionSecurityError("STATE_FILE_TOO_LARGE")
        target = _safe_child_path(base_dir, SENTINEL_FILENAME)
        _atomic_write_bytes(target, raw, base_dir=base_dir)

    def _update_case_state(self, base_dir: Path, case_key: str, updates: Dict[str, Any]) -> None:
        state = self._load_state(base_dir) or {"schema": STATE_SCHEMA, "cases": {}}
        existing = dict(state["cases"].get(case_key, {}))
        existing.update(updates)
        state["cases"][case_key] = existing
        self._write_state(base_dir, state)

    def save_snapshot(
        self,
        case_key: str,
        payload: Dict[str, Any],
        *,
        payload_schema_version: Optional[int] = None,
        saved_utc: Optional[str] = None,
    ) -> AutosaveSnapshot:
        """Atomically persist *payload* into rolling slot 0 with SHA-256 envelope & zero-PHI checks."""
        clean_case_key = validate_case_key(case_key)
        if type(payload) is not dict:
            raise SessionIntegrityError("PAYLOAD_MUST_BE_DICT")
        cloned_payload = _clone_strict_json(payload)

        if payload_schema_version is None:
            inferred = cloned_payload.get("version", CURRENT_SCHEMA_VERSION)
            schema_version = _validate_schema_version(inferred)
        else:
            schema_version = _validate_schema_version(payload_schema_version)
            if "version" in cloned_payload:
                if not _is_exact_int(cloned_payload["version"]) or cloned_payload["version"] != schema_version:
                    raise SessionMigrationError("PAYLOAD_VERSION_MISMATCH")

        payload_bytes = _canonical_json_bytes(cloned_payload)
        if len(payload_bytes) > self._max_payload_bytes:
            raise SessionSecurityError("PAYLOAD_TOO_LARGE")
        _validate_payload_zero_phi(cloned_payload)
        _validate_session_invariants(cloned_payload, require_version=False)

        ts_str = _utc_now_iso() if saved_utc is None else _normalize_utc_str(saved_utc, label="saved_utc")
        payload_sha = _sha256_hex(payload_bytes)
        envelope = {
            "schema": AUTOSAVE_ENVELOPE_SCHEMA,
            "payload_schema_version": schema_version,
            "saved_utc": ts_str,
            "case_key": clean_case_key,
            "payload_sha256": payload_sha,
            "payload": cloned_payload,
        }
        envelope_bytes = _canonical_json_bytes(envelope) + b"\n"
        if len(envelope_bytes) > self._max_payload_bytes:
            raise SessionSecurityError("PAYLOAD_TOO_LARGE")

        base_dir = self._refresh_safe_dir(create=True)
        slot0 = _safe_child_path(base_dir, f"{_SLOT_PREFIX}0{SESSION_SUFFIX}")
        # Stage and fsync the new slot 0 BEFORE rotating older slots so write/ENOSPC failures leave history intact.
        tmp_path: Optional[Path] = None
        try:
            tmp_path = _stage_temp_bytes(slot0, envelope_bytes, base_dir=base_dir)
            self._rotate_slots_before_write(base_dir)
            _commit_staged_bytes(tmp_path, slot0, base_dir=base_dir)
            tmp_path = None
        finally:
            _cleanup_temp_file(tmp_path)
        self._update_case_state(
            base_dir,
            clean_case_key,
            {
                "clean_shutdown": False,
                "dirty": True,
                "last_autosave_utc": ts_str,
                "last_autosave_sha256": payload_sha,
            },
        )
        return AutosaveSnapshot(
            slot_index=0,
            path=slot0,
            schema=AUTOSAVE_ENVELOPE_SCHEMA,
            payload_schema_version=schema_version,
            saved_utc=ts_str,
            case_key=clean_case_key,
            payload_sha256=payload_sha,
            payload=_clone_strict_json(cloned_payload),
        )

    def find_latest_recoverable_snapshot(
        self,
        case_key: Optional[str] = None,
    ) -> Optional[AutosaveSnapshot]:
        """Return newest verified intact snapshot, falling back past corrupt/tampered slots."""
        target_key = None if case_key is None else validate_case_key(case_key)
        base_dir = self._refresh_safe_dir(create=False)
        if not base_dir.exists():
            return None

        for idx in range(self._max_slots):
            path = _safe_child_path(base_dir, f"{_SLOT_PREFIX}{idx}{SESSION_SUFFIX}")
            try:
                raw_bytes = _read_file_bounded(path, self._max_payload_bytes)
                snap = self._verify_envelope_bytes(raw_bytes, slot_index=idx, path=path)
            except FileNotFoundError:
                continue
            except SessionIntegrityError as exc:
                _LOGGER.warning("Autosave slot %d rejected (%s); trying older slot", idx, str(exc))
                continue
            if target_key is not None and snap.case_key != target_key:
                continue
            return snap
        return None

    def mark_session_saved(self, case_key: str, *, saved_utc: Optional[str] = None) -> None:
        """Record an explicit manual session save timestamp and clear the dirty flag."""
        clean_case_key = validate_case_key(case_key)
        base_dir = self._refresh_safe_dir(create=True)
        latest = self.find_latest_recoverable_snapshot(clean_case_key)
        now_str = _utc_now_iso() if saved_utc is None else _normalize_utc_str(saved_utc, label="saved_utc")
        updates: Dict[str, Any] = {
            "dirty": False,
            "last_saved_utc": now_str,
            "last_saved_payload_sha256": latest.payload_sha256 if latest is not None else None,
        }
        if saved_utc is None and latest is not None:
            now_dt = _parse_strict_iso_utc(now_str)
            snap_dt = _parse_strict_iso_utc(latest.saved_utc)
            if snap_dt > now_dt:
                updates["last_saved_utc"] = latest.saved_utc
        self._update_case_state(base_dir, clean_case_key, updates)

    def mark_clean_shutdown(self, case_key: str, *, shutdown_utc: Optional[str] = None) -> None:
        """Write a clean-shutdown sentinel so normal exit never triggers a false crash banner."""
        clean_case_key = validate_case_key(case_key)
        base_dir = self._refresh_safe_dir(create=True)
        latest = self.find_latest_recoverable_snapshot(clean_case_key)
        now_str = _utc_now_iso() if shutdown_utc is None else _normalize_utc_str(shutdown_utc, label="shutdown_utc")
        effective_str = now_str
        if shutdown_utc is None and latest is not None:
            now_dt = _parse_strict_iso_utc(now_str)
            snap_dt = _parse_strict_iso_utc(latest.saved_utc)
            if snap_dt > now_dt:
                effective_str = latest.saved_utc
        self._update_case_state(
            base_dir,
            clean_case_key,
            {
                "clean_shutdown": True,
                "dirty": False,
                "last_clean_shutdown_utc": effective_str,
                "last_clean_payload_sha256": latest.payload_sha256 if latest is not None else None,
            },
        )

    def has_unrecovered_crash(
        self,
        case_key: str,
        *,
        last_saved_utc: Optional[str] = None,
    ) -> bool:
        """Return ``True`` only when a verified autosave is newer than last save without clean shutdown."""
        clean_case_key = validate_case_key(case_key)
        explicit_saved_dt: Optional[datetime] = (
            None
            if last_saved_utc is None
            else _parse_strict_iso_utc(last_saved_utc, label="last_saved_utc")
        )
        base_dir = self._refresh_safe_dir(create=False)
        if not base_dir.exists():
            return False

        latest = self.find_latest_recoverable_snapshot(clean_case_key)
        if latest is None:
            return False
        snap_dt = _parse_strict_iso_utc(latest.saved_utc, label="saved_utc")

        state = self._load_state(base_dir)
        case_state = state["cases"].get(clean_case_key) if state is not None else None

        if explicit_saved_dt is not None:
            if snap_dt <= explicit_saved_dt:
                return False
        elif type(case_state) is dict and case_state.get("last_saved_utc") is not None:
            try:
                rec_saved_dt = _parse_strict_iso_utc(case_state["last_saved_utc"], label="last_saved_utc")
            except SessionIntegrityError:
                _LOGGER.warning("Autosave sentinel timestamp rejected (INVALID_LAST_SAVED_UTC)")
                rec_saved_dt = None
            if rec_saved_dt is not None:
                if snap_dt < rec_saved_dt:
                    return False
                if (
                    snap_dt == rec_saved_dt
                    and case_state.get("dirty") is False
                    and case_state.get("last_saved_payload_sha256") == latest.payload_sha256
                ):
                    return False

        if type(case_state) is dict and case_state.get("clean_shutdown") is True:
            clean_ts = case_state.get("last_clean_shutdown_utc")
            if clean_ts is not None:
                try:
                    clean_dt = _parse_strict_iso_utc(clean_ts, label="last_clean_shutdown_utc")
                except SessionIntegrityError:
                    _LOGGER.warning("Autosave sentinel timestamp rejected (INVALID_CLEAN_UTC)")
                    return True
                if snap_dt < clean_dt:
                    return False
                if (
                    snap_dt == clean_dt
                    and case_state.get("last_clean_payload_sha256") == latest.payload_sha256
                ):
                    return False
                # Snapshot is strictly newer than the last clean shutdown (crash mid-update).
                return True
            return False

        return True
