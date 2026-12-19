"""DentalSegmentator / nnU-Net segmentation runner with deterministic hash cache.

Runs 3D CBCT anatomical segmentation (aligned with verified
``gaudot/SlicerDentalSegmentator@90e1ecc`` / ``KitwareMedical/SlicerNNUnet@45557d4``)
via a configurable backend (``nnunet_cli`` or ``slicer_headless``) or an
injectable ``runner_fn`` for unit testing without Slicer/GPU.

Key invariants (AGENTS.md & ENVIRONMENT.md):
- Single coordinate frame ``CBCT_LPS`` (mm). Any LPS <-> RAS conversion for
  NIfTI exchange goes exclusively through ``ivn.frames``.
- Every output mask is wrapped in ``ivn.geom.grid.LabelMap`` with the exact
  shape and validated 4x4 affine of the input ``Volume``.
- Label 5 (``mandibular_canal``) is NEVER island-filtered (preserves thin
  canal segments per ``SlicerDentalSegmentator@90e1ecc``).
- Maxillary sinus is NOT segmented by DentalSegmentator; callers must run
  ``ivn.sinus`` separately.
- AI outputs ALWAYS carry ``review_status == "draft_ai"`` and NEVER
  ``"approved"``.
- Fail closed on invalid device, unavailable requested accelerator, empty or
  non-finite volume, affine/shape mismatch, unknown label IDs, corrupt cache,
  subprocess error, or timeout.
- Cross-platform (Windows x64 workstation + macOS dev), Python 3.9+, NumPy 1.26+.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import errno
import gzip
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path, PurePath, PureWindowsPath
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import uuid
import zipfile

import numpy as np

from .atomic_io import atomic_replace_with_retry
from .frames import FrameError, lps_to_ras_points, ras_to_lps_points
from .geom.dicom_io import Volume
from .geom.grid import GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine
from .seg_post import SegPostError, filter_islands

__all__ = [
    "CACHE_SCHEMA_VERSION",
    "DEFAULT_MODEL_VERSION",
    "DENTAL_SEGMENTATOR_LABELS",
    "ENV_SEG_DEVICE",
    "HOST_OOM_MESSAGE_VI",
    "ISLAND_FILTER_EXCLUDED_LABELS",
    "NNUNET_INTERNAL_CPU_RESULTS_PHRASE",
    "PROGRESS_STAGES",
    "RESOLVED_DEVICES",
    "REVIEW_STATUS_DRAFT_AI",
    "SINUS_NOT_SEGMENTED_WARNING",
    "VALID_BACKENDS",
    "VALID_DEVICES",
    "WEIGHTS_MANIFEST_STATUSES",
    "WINDOWS_CMD_METACHARS",
    "SegRunnerConfig",
    "SegmentationError",
    "SegmentationCancelled",
    "SegmentationOutOfMemory",
    "SegmentationCudaOutOfMemory",
    "SegmentationHostOutOfMemory",
    "SegmentationTensorError",
    "check_cancelled",
    "SegmentationResult",
    "apply_island_filter",
    "build_command",
    "build_subprocess_env",
    "compute_inference_profile",
    "compute_inference_profile_digest",
    "compute_volume_hash",
    "get_configured_device",
    "parse_progress_line",
    "probe_venv_cuda_available",
    "resolve_device",
    "run_segmentation",
    "sanitize_diagnostic_text",
    "sanitize_progress_event",
    "terminate_process_tree",
    "validate_windows_batch_command",
    "verify_weights_manifest",
]


class SegmentationError(Exception):
    """Segmentation execution, validation, or cache error — fail closed."""


class SegmentationCancelled(SegmentationError):
    """Explicit user cancellation, including a request during inference."""


class SegmentationOutOfMemory(SegmentationError):
    """Runner exhausted host or device memory."""


class SegmentationCudaOutOfMemory(SegmentationOutOfMemory):
    """Runner exhausted CUDA/GPU device memory (VRAM)."""


class SegmentationHostOutOfMemory(SegmentationOutOfMemory):
    """Runner exhausted host system RAM; NEVER triggers a CPU retry."""


class SegmentationTensorError(SegmentationError):
    """Invalid tensor or incompatible tensor dimensions."""


HOST_OOM_MESSAGE_VI: str = (
    "Không đủ bộ nhớ RAM hệ thống để phân đoạn CBCT. "
    "Đã dừng an toàn (không thử lại trên CPU vì sẽ tốn thêm RAM)."
)

# Exact fixed phrase emitted by nnunetv2 2.8.1 (predict_from_raw_data.py:703)
# when its internal logits buffer falls back to CPU RAM during CUDA inference.
NNUNET_INTERNAL_CPU_RESULTS_PHRASE: str = (
    "Prediction on device was unsuccessful, probably due to a lack of memory. "
    "Moving results arrays to CPU"
)
_NNUNET_INTERNAL_CPU_RESULTS_BYTES: bytes = NNUNET_INTERNAL_CPU_RESULTS_PHRASE.lower().encode("ascii")

PROGRESS_STAGES: frozenset[str] = frozenset(
    {
        "preprocess",
        "predict",
        "export",
        "upsample",
        "retry_not_on_device",
        "retry_cpu",
        "cancelling",
    }
)
_PROGRESS_MIN_INTERVAL_SECONDS: float = 0.25
_PROGRESS_PCT_RE = re.compile(r"(?<![\d.-])(\d{1,3})\s*%(?![0-9A-Za-z])")
_PROGRESS_LINE_MAX_BYTES: int = 4096
_PROGRESS_LINE_KEEP_TAIL_BYTES: int = 128


def sanitize_progress_event(event: Any) -> dict[str, Any] | None:
    """Validate and rebuild a strictly sanitized progress event dict.

    Allowed schema: ``{"stage": <enum>, "pct": int 0..100 | None, "elapsed_s": float}``.
    Returns ``None`` on any invalid type, unknown stage, out-of-range percentage,
    non-finite elapsed time, or unexpected non-primitive field.
    """
    if not isinstance(event, Mapping):
        return None
    stage = event.get("stage")
    if type(stage) is not str or stage not in PROGRESS_STAGES:
        return None
    raw_pct = event.get("pct")
    if raw_pct is None:
        pct: int | None = None
    elif isinstance(raw_pct, bool) or not isinstance(raw_pct, (int, np.integer)):
        return None
    else:
        pct_i = int(raw_pct)
        if pct_i < 0 or pct_i > 100:
            return None
        pct = pct_i
    raw_elapsed = event.get("elapsed_s")
    if isinstance(raw_elapsed, bool) or not isinstance(
        raw_elapsed, (int, float, np.integer, np.floating)
    ):
        return None
    elapsed_f = float(raw_elapsed)
    if not math.isfinite(elapsed_f) or elapsed_f < 0.0:
        return None
    return {"stage": stage, "pct": pct, "elapsed_s": round(elapsed_f, 3)}


def parse_progress_line(line: bytes | str) -> tuple[str, int | None] | None:
    """Extract only fixed stage enum and integer percentage (0..100) from one log line.

    Never echoes or retains raw text, paths, filenames, or usernames.
    """
    if isinstance(line, bytes):
        text = line.decode("utf-8", errors="replace")
    elif isinstance(line, str):
        text = line
    else:
        return None
    if not text:
        return None
    low = text.lower()
    # Ignore benign allocator warning lines so warning text cannot imply progress or errors.
    if (
        ("pytorch_cuda_alloc_conf" in low or "expandable_segments" in low)
        and not _REAL_OOM_EXCEPTION_RE.search(low)
    ):
        return None
    pct: int | None = None
    for match in _PROGRESS_PCT_RE.finditer(text):
        val = int(match.group(1))
        if 0 <= val <= 100:
            pct = val
            break
    if "preprocessing" in low:
        return ("preprocess", pct)
    if (
        "collecting results" in low
        or "segmentation export" in low
        or "sending off prediction" in low
        or "resampling to original shape" in low
        or "gpu prediction completed" in low
        or "exporting segmentation" in low
        or "export complete" in low
    ):
        return ("export", pct)
    if "predicting" in low or "running prediction:" in low or pct is not None:
        return ("predict", pct)
    return None


class _ProgressEmitter:
    """Thread-safe sanitized progress emitter rate-limited to <= 4 Hz for stream lines."""

    def __init__(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
        *,
        start_monotonic: float | None = None,
        min_interval_seconds: float = _PROGRESS_MIN_INTERVAL_SECONDS,
    ) -> None:
        self._callback = callback
        self._start = time.monotonic() if start_monotonic is None else float(start_monotonic)
        self._min_interval = max(0.0, float(min_interval_seconds))
        self._lock = threading.Lock()
        self._last_emit: float | None = None
        self._last_stream_stage: str | None = None

    def emit(
        self,
        stage: str,
        pct: int | None = None,
        *,
        force: bool = False,
        from_stream: bool = False,
    ) -> bool:
        cb = self._callback
        if cb is None or type(stage) is not str or stage not in PROGRESS_STAGES:
            return False
        now = time.monotonic()
        elapsed = max(0.0, now - self._start)
        event = sanitize_progress_event({"stage": stage, "pct": pct, "elapsed_s": elapsed})
        if event is None:
            return False
        with self._lock:
            if not force:
                if (
                    self._last_emit is not None
                    and (now - self._last_emit) < self._min_interval
                ):
                    return False
            self._last_emit = now
            if from_stream:
                self._last_stream_stage = stage
        try:
            cb(event)
        except Exception as exc:  # noqa: BLE001 - UI callback must never abort inference
            _ = type(exc).__name__
            return False
        return True

    def emit_from_stream_line(self, line: bytes | str) -> bool:
        parsed = parse_progress_line(line)
        if parsed is None:
            return False
        stage, pct = parsed
        return self.emit(stage, pct, force=False, from_stream=True)


def check_cancelled(cancel_requested: Callable[[], bool] | None) -> None:
    if cancel_requested is not None and cancel_requested():
        raise SegmentationCancelled("Segmentation cancelled")


_REAL_OOM_EXCEPTION_RE = re.compile(
    r"outofmemoryerror|memoryerror|bad_alloc|tried to allocate|insufficient available cpu ram",
    re.IGNORECASE,
)
_CUDA_OOM_RE = re.compile(
    r"torch\.cuda\.outofmemoryerror"
    r"|torch\.outofmemoryerror"
    r"|cuda out of memory"
    r"|cuda\s+oom"
    r"|outofmemoryerror"
    r"|cublas_status_alloc_failed"
    r"|cudnn_status_alloc_failed"
    r"|cuda error:\s*out of memory",
    re.IGNORECASE,
)
_HOST_OOM_RE = re.compile(
    r"\bmemoryerror\b"
    r"|arraymemoryerror"
    r"|cannot allocate memory"
    r"|bad_alloc"
    r"|defaultcpuallocator[^\r\n]{0,256}not enough memory"
    r"|insufficient available cpu ram"
    r"|segmentationhostoutofmemory",
    re.IGNORECASE,
)
_GENERIC_OOM_RE = re.compile(r"\boom\b|out of memory", re.IGNORECASE)


def _strip_alloc_conf_warnings(detail: str) -> str:
    """Drop benign Windows PYTORCH_CUDA_ALLOC_CONF / expandable_segments warning lines.

    Preserves genuine PyTorch ``OutOfMemoryError`` lines (which recommend setting
    ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` in their trailing hint)
    while preventing platform allocator warnings from tripping the OOM classifier.
    """
    if not detail:
        return ""
    kept: list[str] = []
    for line in detail.splitlines():
        low = line.lower()
        if (
            ("pytorch_cuda_alloc_conf" in low or "expandable_segments" in low)
            and not _REAL_OOM_EXCEPTION_RE.search(low)
        ):
            continue
        kept.append(line)
    return "\n".join(kept)


def _failure_type(detail: str) -> type[SegmentationError]:
    # Runner exit codes are backend-specific. Only classify explicit diagnostics.
    text = _strip_alloc_conf_warnings(detail).lower()
    # Host RAM OOM ALWAYS takes precedence over CUDA OOM (e.g. chained traceback
    # when nnU-Net's internal CPU fallback hits MemoryError / _ArrayMemoryError).
    if _HOST_OOM_RE.search(text):
        return SegmentationHostOutOfMemory
    if _CUDA_OOM_RE.search(text):
        return SegmentationCudaOutOfMemory
    # Ambiguous non-CUDA OOM fails closed as host RAM OOM (never retries CPU).
    if _GENERIC_OOM_RE.search(text):
        return SegmentationHostOutOfMemory
    if re.search(r"\btensors?\b|tensorerror", text):
        return SegmentationTensorError
    return SegmentationError


def _series_hash(vol: Volume) -> str:
    if not isinstance(vol.series_uid, str) or not vol.series_uid.strip():
        raise SegmentationError("Missing volume series_uid")
    return hashlib.sha256(vol.series_uid.encode("utf-8")).hexdigest()


# Verified label mapping from gaudot/SlicerDentalSegmentator@90e1ecc
# (SegmentationWidget.py:441-469 and PostDentalSurgery_Segmentation.nii.gz).
# NOTE:
# - Label 5 ("mandibular_canal") is intentionally NOT island-filtered to avoid
#   dropping thin nerve canal segments.
# - Maxillary sinus is NOT produced by DentalSegmentator; use ivn.sinus instead.
DENTAL_SEGMENTATOR_LABELS: dict[int, str] = {
    1: "maxilla_upper_skull",
    2: "mandible",
    3: "upper_teeth",
    4: "lower_teeth",
    5: "mandibular_canal",
}

DEFAULT_MODEL_VERSION: str = "DentalSegmentator@90e1ecc"
ENV_SEG_DEVICE: str = "IVN_SEG_DEVICE"
ENV_IN_ISOLATED_PGROUP: str = "IVN_IN_ISOLATED_PGROUP"
VALID_DEVICES: frozenset[str] = frozenset({"auto", "cpu", "cuda", "mps"})
RESOLVED_DEVICES: frozenset[str] = frozenset({"cpu", "cuda", "mps"})
VALID_BACKENDS: frozenset[str] = frozenset({"nnunet_cli", "slicer_headless"})
WEIGHTS_MANIFEST_STATUSES: frozenset[str] = frozenset(
    {"PASS", "UNPINNED", "MISSING", "MISMATCH", "SYMLINK_REJECTED"}
)
_SAFE_MANIFEST_ID_RE = re.compile(r"^[A-Za-z0-9._@:+-]{1,128}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_WEIGHTS_HASH_CHUNK_BYTES: int = 1024 * 1024
_MAX_WEIGHTS_MANIFEST_BYTES: int = 1024 * 1024
_OFFLINE_ENV_LOCK_KEYS: frozenset[str] = frozenset(
    {
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "NO_ALBUMENTATIONS_UPDATE",
        "PYTORCH_CUDA_ALLOC_CONF",
    }
)
ISLAND_FILTER_EXCLUDED_LABELS: frozenset[int] = frozenset({5})
HAZARD_LABEL_NAME_PARTS: tuple[str, ...] = ("canal", "nerve", "sinus")
_ISOLATED_PYTHON_ENV_KEYS: frozenset[str] = frozenset(
    {"PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE"}
)
_SUBPROCESS_POLL_INTERVAL_SECONDS: float = 0.1
_CUDA_PROBE_TIMEOUT_SECONDS: float = 10.0
_MAX_STREAM_HEAD_BYTES: int = 16384
_MAX_STREAM_TAIL_BYTES: int = 65536
_MAX_STREAM_CAPTURE_BYTES: int = _MAX_STREAM_HEAD_BYTES + _MAX_STREAM_TAIL_BYTES
_WIN_CREATE_NEW_PROCESS_GROUP: int = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
# Console children (nnUNetv2_predict.exe, venv python.exe) spawned from the GUI-subsystem
# SlicerApp-real.exe must never allocate a visible console window (closing it kills nnU-Net).
_WIN_CREATE_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_IO_REPARSE_TAG_MOUNT_POINT: int = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
_IO_REPARSE_TAG_SYMLINK: int = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
_LINK_REPARSE_TAGS: tuple[int, int] = (_IO_REPARSE_TAG_MOUNT_POINT, _IO_REPARSE_TAG_SYMLINK)
_IS_JUNCTION = getattr(os.path, "isjunction", None)
_HOST_PLATFORM: str = sys.platform
_ALLOWED_OS_ROOT_SYMLINKS: dict[str, dict[str, str]] = {
    "darwin": {"/var": "private/var", "/tmp": "private/tmp", "/etc": "private/etc"},
    "linux": {"/bin": "usr/bin", "/sbin": "usr/sbin", "/lib": "usr/lib", "/lib64": "usr/lib64"},
}
_QUOTED_ABS_PATH_RE = re.compile(
    r"""(?:"(?:file://)?(?:[A-Za-z]:[\\/]|\\\\|/)[^"\r\n]+"|'(?:file://)?(?:[A-Za-z]:[\\/]|\\\\|/)[^'\r\n]+')"""
)
_UNQUOTED_ABS_PATH_RE = re.compile(
    r"""(?<![A-Za-z0-9_])(?:file://)?(?:[A-Za-z]:[\\/]|\\\\|/(?=[A-Za-z0-9_.\u00C0-\u024F\u1E00-\u1EFF]))(?:(?!:\s)[^\r\n'"<>|;\]}])+"""
)
_UNQUOTED_REL_WIN_PATH_RE = re.compile(
    r"""(?<![A-Za-z0-9_])(?:\.{1,3}|[A-Za-z0-9_.-]+)\\(?:(?!:\s)[^\r\n'"<>|;\]}])+"""
)
_SINGLE_DIAGNOSTIC_TOKEN_RE = re.compile(
    r"^(?:"
    r"CUDA out of memory"
    r"|torch\.cuda\.OutOfMemoryError"
    r"|OutOfMemoryError"
    r"|out of memory"
    r"|OOM"
    r"|CUDA error"
    r"|RuntimeError"
    r"|PermissionError"
    r"|MemoryError"
    r"|FileNotFoundError"
    r"|OSError"
    r"|ImportError"
    r"|ModuleNotFoundError"
    r"|TimeoutExpired"
    r"|TimeoutError"
    r"|ValueError"
    r"|SegmentationError"
    r"|SegmentationCancelled"
    r"|permission denied"
    r"|access denied"
    r"|retry later"
    r"|exit code [+-]?\d{1,10}"
    r"|return ?code(?:\s*=|\s+)[+-]?\d{1,10}"
    r"|errno \d{1,6}"
    r"|WinError \d{1,6}"
    r")$",
    re.IGNORECASE,
)
_MAX_PRESERVED_DIAGNOSTIC_SUFFIXES: int = 8
_PYTHON_STEM_RE = re.compile(r"^python(?:3(?:\.\d+)?)?$")


def _is_hazard_label_name(name: str) -> bool:
    """Cấu trúc cần tránh (ống thần kinh, xoang) nhận diện theo TÊN; không bao giờ bị bớt voxel."""
    low = name.lower()
    return any(part in low for part in HAZARD_LABEL_NAME_PARTS)
CACHE_SCHEMA_VERSION: str = "seg_runner.v2"
_NIFTI_DECODER_REVISION = "nifti1.single-file.offset352.v1"
_LEGACY_CACHE_SCHEMA_VERSIONS: frozenset[str] = frozenset({"seg_runner.v1"})
REVIEW_STATUS_DRAFT_AI: str = "draft_ai"
SINUS_NOT_SEGMENTED_WARNING: str = (
    "DentalSegmentator does not segment maxillary_sinus; "
    "label 5 (mandibular_canal) is not island-filtered. "
    "Use ivn.sinus separately for maxillary sinus segmentation."
)

_NIFTI_INT_DTYPES: dict[int, tuple[str, int]] = {
    2: ("u1", 1),     # DT_UINT8
    4: ("i2", 2),     # DT_INT16
    8: ("i4", 4),     # DT_INT32
    256: ("i1", 1),   # DT_INT8
    512: ("u2", 2),   # DT_UINT16
    768: ("u4", 4),   # DT_UINT32
    1024: ("i8", 8),  # DT_INT64
    1280: ("u8", 8),  # DT_UINT64
}

_PATH_FLAG_REDACTIONS: dict[str, str] = {
    "-i": "<input_path>",
    "-o": "<output_dir>",
    "--input": "<input_path>",
    "--output": "<output_dir>",
    "--python-script": "<script_path>",
    "--model-dir": "<model_dir>",
}

_WINDOWS_BATCH_EXTENSIONS: tuple[str, ...] = (".bat", ".cmd")
# CVE-2024-24576 (BatBadBut): cmd.exe metacharacters, parentheses grouping,
# quote breakouts (double/single), and control chars. Shared with real_segmentation.
WINDOWS_CMD_METACHARS: frozenset[str] = frozenset("&|<>^%!()\"'\r\n\x00")
_WINDOWS_CMD_METACHARS: frozenset[str] = WINDOWS_CMD_METACHARS


def _is_windows_batch_executable(executable: str, *, platform_name: str | None = None) -> bool:
    plat = sys.platform if platform_name is None else platform_name
    if not isinstance(plat, str) or not (plat.startswith("win") or plat == "nt"):
        return False
    # Windows strips trailing spaces and dots when resolving file extensions.
    cleaned = executable.rstrip(" .").lower()
    return cleaned.endswith(_WINDOWS_BATCH_EXTENSIONS)


def validate_windows_batch_command(
    cmd: Sequence[str],
    *,
    platform_name: str | None = None,
) -> None:
    """Fail closed against CVE-2024-24576 (BatBadBut) when running ``.cmd``/``.bat`` on Windows.

    On Windows, ``CreateProcessW`` implicitly routes ``.cmd``/``.bat`` files through
    ``cmd.exe /c`` even with ``subprocess.run(..., shell=False)``. Reject any
    abnormal trailing dot/space batch extension (e.g. ``.cMd.``, ``.bat ``) as well
    as any executable or argument containing ``cmd.exe`` shell control characters
    (``&``, ``|``, ``<``, ``>``, ``^``, ``%``, ``!``, ``(``, ``)``, ``"``, ``'``,
    ``\\r``, ``\\n``, ``\\x00``). Never echo raw paths or arguments in errors.
    """
    if not cmd:
        raise SegmentationError("Empty command for segmentation subprocess.")
    exe_str = str(cmd[0])
    if not _is_windows_batch_executable(exe_str, platform_name=platform_name):
        return
    if exe_str != exe_str.rstrip(" ."):
        raise SegmentationError(
            "Rejected abnormal Windows .cmd/.bat executable name with trailing dots or spaces "
            "(CVE-2024-24576 / BatBadBut fail-closed guard). Prefer a canonical .exe executable."
        )
    for idx, arg in enumerate(cmd):
        if not isinstance(arg, str):
            raise SegmentationError(
                f"Segmentation batch command argument [{idx}] must be str, got {type(arg).__name__}"
            )
        bad = [ch for ch in arg if ch in WINDOWS_CMD_METACHARS]
        if bad:
            codes = ", ".join(sorted({f"U+{ord(ch):04X}" for ch in bad}))
            raise SegmentationError(
                f"Rejected unsafe cmd.exe shell control character ({codes}) in Windows .cmd/.bat "
                f"argument [{idx}] (CVE-2024-24576 / BatBadBut fail-closed guard). "
                "Prefer a native .exe executable or remove shell metacharacters."
            )


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _coerce_finite_float(value: object, name: str) -> float:
    if not _is_real_number(value):
        raise SegmentationError(f"{name} must be a finite real number (not bool)")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        raise SegmentationError(f"{name} overflows float64 or is not convertible to float") from None
    if not math.isfinite(out):
        raise SegmentationError(f"{name} must be finite (no NaN/Inf)")
    return out


def _normalize_required_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise SegmentationError(f"{name}: must be a non-empty string without NUL bytes")
    return value


def _normalize_path(value: object, name: str, *, allow_pure: bool = False) -> PurePath:
    if isinstance(value, Path):
        p: PurePath = value
    elif allow_pure and isinstance(value, PurePath):
        p = value
    elif isinstance(value, str):
        if not value.strip() or "\x00" in value:
            raise SegmentationError(f"{name}: path must be a non-empty string without NUL bytes")
        p = Path(value)
    else:
        raise SegmentationError(f"{name}: expected Path or str, got {type(value).__name__}")
    s = str(p)
    if not s.strip() or "\x00" in s:
        raise SegmentationError(f"{name}: path must not be empty or contain NUL bytes")
    return p


def _path_basename(raw_path: str) -> str:
    cleaned = raw_path.rstrip("/\\")
    if not cleaned:
        return "<executable>"
    return cleaned.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


def _truncate_text(text: str | None, limit: int = 400) -> str:
    if not text:
        return ""
    stripped = text.strip()
    if len(stripped) <= limit:
        return stripped
    return stripped[:limit] + "... [truncated]"


def _redact_unquoted_path_match(match: re.Match[str]) -> str:
    """Replace an unquoted path span while preserving fixed allowlisted trailing error tokens.

    Scans strictly right-to-left on commas in O(N) time (ReDoS-safe) and only
    preserves tokens matching the closed technical allowlist ``_SINGLE_DIAGNOSTIC_TOKEN_RE``,
    guaranteeing zero username/path/PHI leakage.
    """
    head = match.group(0)
    preserved: list[str] = []
    while len(preserved) < _MAX_PRESERVED_DIAGNOSTIC_SUFFIXES:
        comma_idx = head.rfind(",")
        if comma_idx <= 0:
            break
        tail = head[comma_idx + 1 :].strip()
        if not tail or len(tail) > 64 or not _SINGLE_DIAGNOSTIC_TOKEN_RE.fullmatch(tail):
            break
        preserved.append(", " + tail)
        head = head[:comma_idx]
    if not preserved:
        return "<redacted_path>"
    preserved.reverse()
    return "<redacted_path>" + "".join(preserved)


def sanitize_diagnostic_text(
    text: str | None,
    *,
    limit: int = 400,
    keep_tail: bool = False,
) -> str:
    """Redact absolute/Windows filesystem paths (including unquoted Unicode spaces)."""
    if not text:
        return ""
    lines = text.splitlines()
    redacted_lines: list[str] = []
    for line in lines:
        cleaned = _QUOTED_ABS_PATH_RE.sub("<redacted_path>", line)
        cleaned = _UNQUOTED_ABS_PATH_RE.sub(_redact_unquoted_path_match, cleaned)
        cleaned = _UNQUOTED_REL_WIN_PATH_RE.sub(_redact_unquoted_path_match, cleaned)
        redacted_lines.append(cleaned)
    joined = "\n".join(redacted_lines).strip()
    if len(joined) <= limit:
        return joined
    if keep_tail:
        return "[truncated] ... " + joined[-limit:]
    return joined[:limit] + "... [truncated]"


def _strip_isolated_python_env(env: dict[str, str]) -> dict[str, str]:
    """Remove Slicer/host Python env vars that corrupt external nnU-Net venvs."""
    for key in list(env):
        if key.upper() in _ISOLATED_PYTHON_ENV_KEYS:
            env.pop(key, None)
    return env


def get_configured_device(
    device: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Return explicit ``device`` or ``IVN_SEG_DEVICE`` env var, defaulting to ``'auto'``."""
    if device is not None:
        if not isinstance(device, str) or device not in VALID_DEVICES:
            raise SegmentationError(
                f"Unsupported device {device!r}; expected one of {sorted(VALID_DEVICES)}"
            )
        return device
    env = os.environ if environ is None else environ
    raw = env.get(ENV_SEG_DEVICE)
    if raw is None or not raw.strip():
        return "auto"
    val = raw.strip().lower()
    if val not in VALID_DEVICES:
        raise SegmentationError(
            f"Unsupported {ENV_SEG_DEVICE} value {raw!r}; expected one of {sorted(VALID_DEVICES)}"
        )
    return val


@dataclass(frozen=True)
class SegRunnerConfig:
    """Immutable configuration for running DentalSegmentator / nnU-Net.

    Attributes:
        device: Requested compute device (``"auto" | "cpu" | "cuda" | "mps"``).
        backend: Execution backend (``"nnunet_cli" | "slicer_headless"``).
        cache_dir: Directory for deterministic ``<sha256>.npz`` + ``.meta.json`` cache.
        model_version: Explicit model identifier included in cache hash and provenance.
        executable_path: Optional path to ``nnUNetv2_predict`` or ``Slicer`` executable.
        timeout_seconds: Positive finite subprocess timeout in seconds.
        extra_args: Optional additional CLI arguments passed directly in argv list.
        model_dir: Optional directory containing nnU-Net ``Dataset*`` weights.
        dataset_name: nnU-Net dataset folder name (default ``Dataset111_453CT``;
            CLI runtime overrides to ``Dataset112_DentalSegmentator_v100``).
        trainer: nnU-Net trainer class name.
        plans: nnU-Net plans identifier.
        configuration: nnU-Net configuration (e.g. ``3d_fullres``).
        folds: nnU-Net fold identifiers (DentalSegmentator uses ``("0",)``).
        checkpoint_name: Checkpoint filename inside fold directory.
        disable_tta: Pass ``--disable_tta`` to ``nnUNetv2_predict`` (matches SlicerNNUnet).
        step_size: Sliding window step size in ``(0, 1]``.
        slicer_script_path: Optional custom headless Python script for ``slicer_headless``.
        allow_mps_in_auto: When False (default), ``device="auto"`` checks CUDA then CPU
            so Windows workstations are primary and Apple Silicon MPS is opt-in only.
    """

    device: str
    backend: str
    cache_dir: Path
    model_version: str
    executable_path: Path | None = None
    timeout_seconds: float = 1800.0
    extra_args: tuple[str, ...] = ()
    model_dir: Path | None = None
    dataset_name: str = "Dataset111_453CT"
    trainer: str = "nnUNetTrainer"
    plans: str = "nnUNetPlans"
    configuration: str = "3d_fullres"
    folds: tuple[str, ...] = ("0",)
    checkpoint_name: str = "checkpoint_final.pth"
    disable_tta: bool = True
    step_size: float = 0.5
    slicer_script_path: Path | None = None
    allow_mps_in_auto: bool = False
    weights_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.device, str) or self.device not in VALID_DEVICES:
            raise SegmentationError(
                f"Invalid device {self.device!r}; expected one of {sorted(VALID_DEVICES)}"
            )
        if not isinstance(self.backend, str) or self.backend not in VALID_BACKENDS:
            raise SegmentationError(
                f"Invalid backend {self.backend!r}; expected one of {sorted(VALID_BACKENDS)}"
            )

        norm_cache = _normalize_path(self.cache_dir, "cache_dir", allow_pure=False)
        if _path_chain_has_symlink(Path(norm_cache)):
            raise SegmentationError("cache_dir must not be a symlink or traverse a symlinked directory")
        object.__setattr__(self, "cache_dir", norm_cache)

        _normalize_required_str(self.model_version, "model_version")

        if self.executable_path is not None:
            norm_exe = _normalize_path(self.executable_path, "executable_path", allow_pure=True)
            object.__setattr__(self, "executable_path", norm_exe)

        timeout_val = _coerce_finite_float(self.timeout_seconds, "timeout_seconds")
        if timeout_val <= 0.0:
            raise SegmentationError(
                f"timeout_seconds must be positive and finite, got {timeout_val!r}"
            )
        object.__setattr__(self, "timeout_seconds", timeout_val)

        if not isinstance(self.extra_args, tuple):
            raise SegmentationError(
                f"extra_args must be a tuple[str, ...], got {type(self.extra_args).__name__}"
            )
        for idx, arg in enumerate(self.extra_args):
            if not isinstance(arg, str) or "\x00" in arg:
                raise SegmentationError(f"extra_args[{idx}] must be a str without NUL bytes")

        if self.model_dir is not None:
            norm_model_dir = _normalize_path(self.model_dir, "model_dir", allow_pure=True)
            object.__setattr__(self, "model_dir", norm_model_dir)

        _normalize_required_str(self.dataset_name, "dataset_name")
        _normalize_required_str(self.trainer, "trainer")
        _normalize_required_str(self.plans, "plans")
        _normalize_required_str(self.configuration, "configuration")
        _normalize_required_str(self.checkpoint_name, "checkpoint_name")

        if not isinstance(self.folds, tuple) or len(self.folds) == 0:
            raise SegmentationError("folds must be a non-empty tuple[str, ...]")
        for idx, fold in enumerate(self.folds):
            _normalize_required_str(fold, f"folds[{idx}]")

        if not isinstance(self.disable_tta, bool):
            raise SegmentationError("disable_tta must be a bool")
        if not isinstance(self.allow_mps_in_auto, bool):
            raise SegmentationError("allow_mps_in_auto must be a bool")

        step_val = _coerce_finite_float(self.step_size, "step_size")
        if step_val <= 0.0 or step_val > 1.0:
            raise SegmentationError(f"step_size must be in (0, 1], got {step_val!r}")
        object.__setattr__(self, "step_size", step_val)

        if self.slicer_script_path is not None:
            norm_script = _normalize_path(
                self.slicer_script_path, "slicer_script_path", allow_pure=True
            )
            object.__setattr__(self, "slicer_script_path", norm_script)

        if self.weights_sha256 is not None:
            if type(self.weights_sha256) is not str or not (
                self.weights_sha256 == "UNPINNED"
                or bool(_SHA256_HEX_RE.fullmatch(self.weights_sha256))
            ):
                raise SegmentationError(
                    "weights_sha256 must be None, 'UNPINNED', or 64 lowercase hex characters"
                )


@dataclass(frozen=True)
class SegmentationResult:
    """Validated segmentation result wrapped in affine-checked ``LabelMap``s."""

    labels: dict[str, LabelMap]
    label_ids: dict[int, str]
    model_version: str
    device_used: str
    input_sha256: str
    from_cache: bool
    runtime_seconds: float
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.labels, dict) or not self.labels:
            raise SegmentationError("SegmentationResult.labels must be a non-empty dict[str, LabelMap]")
        for name, lm in self.labels.items():
            if not isinstance(name, str) or not name:
                raise SegmentationError(f"Invalid label name in SegmentationResult: {name!r}")
            if not isinstance(lm, LabelMap):
                raise SegmentationError(
                    f"SegmentationResult.labels[{name!r}] must be LabelMap, got {type(lm).__name__}"
                )
        if not isinstance(self.label_ids, dict) or not self.label_ids:
            raise SegmentationError("SegmentationResult.label_ids must be a non-empty dict[int, str]")
        if self.device_used not in RESOLVED_DEVICES:
            raise SegmentationError(f"Invalid device_used: {self.device_used!r}")
        if not isinstance(self.from_cache, bool):
            raise SegmentationError("from_cache must be bool")
        rt = _coerce_finite_float(self.runtime_seconds, "runtime_seconds")
        if rt < 0.0:
            raise SegmentationError(f"runtime_seconds must be finite and >= 0, got {rt!r}")
        object.__setattr__(self, "runtime_seconds", rt)
        if not isinstance(self.metadata, dict):
            raise SegmentationError("SegmentationResult.metadata must be a dict")
        # Hard invariant (AGENTS.md §2.7): AI segmentation can NEVER be "approved".
        if self.metadata.get("review_status") != REVIEW_STATUS_DRAFT_AI:
            raise SegmentationError(
                "SegmentationResult.metadata['review_status'] must be 'draft_ai'; "
                "AI/agent outputs can never be marked 'approved'."
            )


def _detect_cuda_available() -> bool:
    """Best-effort CUDA availability probe using optional PyTorch import."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _detect_mps_available() -> bool:
    """Best-effort MPS availability probe via optional PyTorch (no Mac-only imports)."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return False
    try:
        backends = getattr(torch, "backends", None)
        mps = getattr(backends, "mps", None)
        is_avail = getattr(mps, "is_available", None)
        return bool(is_avail()) if callable(is_avail) else False
    except Exception:
        return False


def _evaluate_availability(
    override: bool | Callable[[], bool] | None,
    detector: Callable[[], bool],
    name: str,
) -> bool:
    if override is None:
        return bool(detector())
    if isinstance(override, bool):
        return override
    if callable(override):
        try:
            result = override()
        except Exception as exc:
            raise SegmentationError(f"Device availability probe {name} failed: {exc}") from exc
        if not isinstance(result, bool):
            raise SegmentationError(f"{name}() must return bool, got {type(result).__name__}")
        return result
    raise SegmentationError(f"{name} must be bool, callable, or None, got {type(override).__name__}")


def _is_allowed_os_root_symlink(path: Path) -> bool:
    """Allow only verified canonical OS root aliases (e.g. macOS /var -> private/var)."""
    allowed = _ALLOWED_OS_ROOT_SYMLINKS.get(_HOST_PLATFORM)
    if not allowed:
        return False
    expected = allowed.get(path.as_posix())
    if expected is None:
        return False
    try:
        target = path.readlink()
    except (OSError, AttributeError):
        return False
    return str(target).lstrip("/") == expected


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True for POSIX/Windows symlinks or Windows NTFS directory junctions."""
    try:
        if path.is_symlink():
            return True
        if callable(_IS_JUNCTION) and _IS_JUNCTION(path):
            return True
        st = path.lstat()
    except (OSError, ValueError):
        return True
    return getattr(st, "st_reparse_tag", 0) in _LINK_REPARSE_TAGS


def _is_existing_symlink_or_junction(path: Path) -> bool:
    """Return True if *path* exists (including dangling links) and is a symlink/junction."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    try:
        if path.is_symlink():
            return True
        if callable(_IS_JUNCTION) and _IS_JUNCTION(path):
            return True
    except (OSError, ValueError):
        return True
    if getattr(st, "st_reparse_tag", 0) in _LINK_REPARSE_TAGS:
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(file_attrs & 0x0400)


def _path_chain_has_symlink(path: Path) -> bool:
    """Check *path* (even if not yet created) and every existing ancestor for symlinks/junctions.

    Walks both the raw lexical path (so ``evil_symlink/../real`` cannot be collapsed away)
    and ``os.path.abspath(path)`` (so relative paths also validate ancestors above CWD).
    """
    candidates = (path, Path(os.path.abspath(os.fspath(path))))
    for start in candidates:
        cur = start
        while True:
            parent = cur.parent
            if parent == cur:
                break
            if _is_existing_symlink_or_junction(cur) and not _is_allowed_os_root_symlink(cur):
                return True
            cur = parent
    return False


def _has_symlink_in_chain(path: Path) -> bool:
    """Check the leaf and every ancestor directory up to root for symlinks/junctions."""
    cur = path
    while True:
        parent = cur.parent
        if parent == cur:
            break
        if _is_symlink_or_junction(cur) and not _is_allowed_os_root_symlink(cur):
            return True
        cur = parent
    return False


def _resolve_venv_python(
    executable_path: os.PathLike[str] | str,
    *,
    platform_name: str | None = None,
) -> Path | None:
    """Locate the Python executable belonging to an external nnU-Net venv.

    Fail-closed security checks:
    - Requires an absolute ``executable_path`` (rejects relative CWD hijack).
    - Rejects any symlink or Windows NTFS junction/reparse point in parent
      directory chains of ``executable_path`` and candidate interpreters.
    - On Windows, rejects symlinks/reparse points on the ``python.exe`` leaf.
    - On POSIX, permits standard venv leaf symlinks ONLY when ``resolve()``
      points to an executable regular file whose basename matches ``python*``.
    - Returns the un-resolved venv path so POSIX ``pyvenv.cfg`` stays active.
    """
    raw = str(executable_path)
    if not raw.strip() or "\x00" in raw:
        return None
    plat = sys.platform if platform_name is None else platform_name
    is_windows = plat.startswith("win") or plat == "nt"
    exe = executable_path if isinstance(executable_path, Path) else Path(raw)
    if not exe.is_absolute():
        return None
    if _has_symlink_in_chain(exe.parent):
        return None

    def _usable_py(candidate: Path) -> bool:
        try:
            raw_cand = str(candidate)
            if not candidate.is_absolute() or "\x00" in raw_cand:
                return False
            if _has_symlink_in_chain(candidate.parent):
                return False
            if is_windows:
                if raw_cand != raw_cand.rstrip(" ."):
                    return False
                if candidate.suffix.lower() != ".exe":
                    return False
                if not _PYTHON_STEM_RE.fullmatch(candidate.stem.lower()):
                    return False
                if _is_symlink_or_junction(candidate):
                    return False
                st = candidate.lstat()
                return stat.S_ISREG(st.st_mode)
            if not _PYTHON_STEM_RE.fullmatch(candidate.name.lower()):
                return False
            if _is_symlink_or_junction(candidate):
                resolved = candidate.resolve(strict=True)
                if not _PYTHON_STEM_RE.fullmatch(resolved.name.lower()):
                    return False
                st_res = resolved.lstat()
                return stat.S_ISREG(st_res.st_mode) and os.access(resolved, os.X_OK)
            st = candidate.lstat()
            return stat.S_ISREG(st.st_mode) and os.access(candidate, os.X_OK)
        except (OSError, ValueError):
            return False

    exe_is_py_name = (
        (is_windows and exe.suffix.lower() == ".exe" and bool(_PYTHON_STEM_RE.fullmatch(exe.stem.lower())))
        or (not is_windows and bool(_PYTHON_STEM_RE.fullmatch(exe.name.lower())))
    )
    if exe_is_py_name:
        return exe if _usable_py(exe) else None

    if _is_symlink_or_junction(exe):
        return None

    parent = exe.parent
    if is_windows:
        candidates = (
            parent / "python.exe",
            parent.parent / "Scripts" / "python.exe",
            parent.parent / "python.exe",
        )
    else:
        candidates = (
            parent / "python",
            parent / "python3",
        )
    for cand in candidates:
        if _usable_py(cand):
            return cand
    return None


def _inspect_stream_line(
    raw_line: bytes,
    *,
    progress_emitter: _ProgressEmitter | None,
    internal_cpu_results_flag: list[bool] | None,
) -> None:
    if internal_cpu_results_flag is not None and not internal_cpu_results_flag[0]:
        if _NNUNET_INTERNAL_CPU_RESULTS_BYTES in raw_line.lower():
            internal_cpu_results_flag[0] = True
    if progress_emitter is not None:
        progress_emitter.emit_from_stream_line(raw_line)


def _drain_stream(
    stream: Any,
    bucket: list[bytes],
    *,
    head_bytes: int = _MAX_STREAM_HEAD_BYTES,
    tail_bytes: int = _MAX_STREAM_TAIL_BYTES,
    progress_emitter: _ProgressEmitter | None = None,
    internal_cpu_results_flag: list[bool] | None = None,
) -> None:
    """Drain *stream* to EOF while preserving both HEAD and rolling TAIL bytes.

    Preserving the final ``tail_bytes`` guarantees trailing Python tracebacks
    (e.g. ``torch.cuda.OutOfMemoryError`` after >45 KiB of ``tqdm`` bars) are
    never lost while keeping memory strictly bounded. Optionally inspects lines
    in bounded O(1) memory for fixed stage/% progress and nnU-Net's internal
    CPU-results fallback phrase without retaining raw lines.
    """
    if stream is None:
        return
    head = bytearray()
    tail = bytearray()
    dropped = False
    line_pending = b""
    inspect_lines = progress_emitter is not None or internal_cpu_results_flag is not None
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            raw = chunk.encode("utf-8", errors="replace") if isinstance(chunk, str) else bytes(chunk)
            if inspect_lines:
                buf = line_pending + raw
                parts = re.split(rb"[\r\n]+", buf)
                for completed in parts[:-1]:
                    if completed:
                        _inspect_stream_line(
                            completed,
                            progress_emitter=progress_emitter,
                            internal_cpu_results_flag=internal_cpu_results_flag,
                        )
                rem = parts[-1]
                if len(rem) > _PROGRESS_LINE_MAX_BYTES:
                    _inspect_stream_line(
                        rem,
                        progress_emitter=progress_emitter,
                        internal_cpu_results_flag=internal_cpu_results_flag,
                    )
                    line_pending = rem[-_PROGRESS_LINE_KEEP_TAIL_BYTES:]
                else:
                    line_pending = rem
            if len(head) < head_bytes:
                need = head_bytes - len(head)
                head.extend(raw[:need])
                rest = raw[need:]
            else:
                rest = raw
            if rest and tail_bytes > 0:
                if len(rest) >= tail_bytes:
                    if tail or len(rest) > tail_bytes:
                        dropped = True
                    tail = bytearray(rest[-tail_bytes:])
                else:
                    tail.extend(rest)
                    if len(tail) > tail_bytes:
                        dropped = True
                        del tail[:-tail_bytes]
            elif rest:
                dropped = True
    except (OSError, ValueError):
        pass
    finally:
        if inspect_lines and line_pending:
            _inspect_stream_line(
                line_pending,
                progress_emitter=progress_emitter,
                internal_cpu_results_flag=internal_cpu_results_flag,
            )
        if head:
            bucket.append(bytes(head))
        if dropped and tail:
            bucket.append(b"\n... [middle truncated] ...\n")
        if tail:
            bucket.append(bytes(tail))
        try:
            stream.close()
        except OSError:
            pass


def _list_posix_descendants(root_pid: int) -> list[int]:
    """Return all descendant PIDs of *root_pid* (deepest first) on POSIX."""
    if sys.platform == "win32" or root_pid <= 0:
        return []
    try:
        res = subprocess.run(
            ["ps", "-eo", "pid=,ppid="],
            env={**os.environ, "PYTHONUTF8": "1"},
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if res.returncode != 0:
        return []
    children_map: dict[int, list[int]] = {}
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            pid_val = int(parts[0])
            ppid_val = int(parts[1])
        except ValueError:
            continue
        children_map.setdefault(ppid_val, []).append(pid_val)
    order: list[int] = []
    stack = list(children_map.get(root_pid, ()))
    seen: set[int] = {root_pid}
    while stack:
        cur = stack.pop()
        if cur in seen or cur <= 0:
            continue
        seen.add(cur)
        order.append(cur)
        stack.extend(children_map.get(cur, ()))
    order.reverse()
    return order


def _resolve_taskkill_exe() -> str:
    """Prefer canonical %SystemRoot%\\System32\\taskkill.exe on Windows; fallback to 'taskkill'."""
    default_root = "C:" + os.sep + "Windows" if os.sep == "\\" else "C:" + "\\" + "Windows"
    system_root = (os.environ.get("SystemRoot") or os.environ.get("WINDIR") or "").strip() or default_root
    candidate = os.path.join(system_root, "System32", "taskkill.exe")
    if os.path.isfile(candidate):
        return candidate
    return "taskkill"


def terminate_process_tree(proc: subprocess.Popen[Any], *, grace_seconds: float = 0.5) -> None:
    """Terminate *proc* and every child/grandchild process cleanly without orphans."""
    pid = getattr(proc, "pid", None)
    valid_pid = isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
    if sys.platform == "win32":
        if valid_pid:
            try:
                subprocess.run(
                    [_resolve_taskkill_exe(), "/T", "/F", "/PID", str(pid)],
                    env={**os.environ, "PYTHONUTF8": "1"},
                    shell=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=_WIN_CREATE_NO_WINDOW,
                    timeout=10.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
        try:
            proc.kill()
        except OSError:
            pass
    else:
        pgid: int | None = None
        if valid_pid:
            try:
                pgid = os.getpgid(pid)
            except OSError:
                pgid = None
        own_pgrp: int | None = None
        try:
            own_pgrp = os.getpgrp()
        except OSError:
            own_pgrp = None
        if pgid is not None and pgid > 0 and pgid != own_pgrp:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                pass
            try:
                proc.wait(timeout=grace_seconds)
            except (OSError, subprocess.SubprocessError):
                pass
            # Always send SIGKILL to the process group so grandchildren that
            # outlived the direct child cannot remain holding VRAM.
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        else:
            descendants = _list_posix_descendants(pid) if valid_pid else []
            for dpid in descendants:
                try:
                    os.kill(dpid, signal.SIGTERM)
                except OSError:
                    pass
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=grace_seconds)
            except (OSError, subprocess.SubprocessError):
                pass
            all_desc = set(descendants)
            if valid_pid:
                all_desc.update(_list_posix_descendants(pid))
            for dpid in all_desc:
                try:
                    os.kill(dpid, signal.SIGKILL)
                except OSError:
                    pass
            try:
                proc.kill()
            except OSError:
                pass
    try:
        proc.wait(timeout=5.0)
    except (OSError, subprocess.SubprocessError):
        pass


def _run_managed_subprocess(
    cmd: Sequence[str],
    env: Mapping[str, str],
    *,
    timeout_seconds: float,
    exe_label: str,
    cancel_requested: Callable[[], bool] | None = None,
    poll_interval: float = _SUBPROCESS_POLL_INTERVAL_SECONDS,
    progress_emitter: _ProgressEmitter | None = None,
    internal_cpu_results_flag: list[bool] | None = None,
) -> tuple[int, str, str]:
    """Run *cmd* via ``Popen`` with process-group isolation, cancellation, and tree-kill."""
    check_cancelled(cancel_requested)
    child_env = dict(env)
    in_isolated_pgroup = os.environ.get(ENV_IN_ISOLATED_PGROUP) == "1"
    child_env.pop(ENV_IN_ISOLATED_PGROUP, None)
    extra_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        extra_kwargs["creationflags"] = _WIN_CREATE_NEW_PROCESS_GROUP | _WIN_CREATE_NO_WINDOW
    elif not in_isolated_pgroup:
        extra_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(
            list(cmd),
            env={**child_env, "PYTHONUTF8": "1"},
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **extra_kwargs,
        )
    except OSError as exc:
        raise SegmentationError(
            f"Failed to launch segmentation executable '{exe_label}': {type(exc).__name__}"
        ) from exc

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    drain_kwargs = {
        "progress_emitter": progress_emitter,
        "internal_cpu_results_flag": internal_cpu_results_flag,
    }
    out_thread = threading.Thread(
        target=_drain_stream,
        args=(getattr(proc, "stdout", None), stdout_chunks),
        kwargs=drain_kwargs,
        name="ivn-seg-stdout",
        daemon=True,
    )
    err_thread = threading.Thread(
        target=_drain_stream,
        args=(getattr(proc, "stderr", None), stderr_chunks),
        kwargs=drain_kwargs,
        name="ivn-seg-stderr",
        daemon=True,
    )
    out_thread.start()
    err_thread.start()

    deadline = time.monotonic() + float(timeout_seconds)
    try:
        while proc.poll() is None:
            if cancel_requested is not None and cancel_requested():
                if progress_emitter is not None:
                    progress_emitter.emit("cancelling", None, force=True)
                terminate_process_tree(proc)
                raise SegmentationCancelled("Segmentation cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                terminate_process_tree(proc)
                raise SegmentationError(
                    f"Segmentation subprocess ({exe_label}) timed out after "
                    f"{timeout_seconds:.1f}s."
                )
            wait_slice = min(poll_interval, remaining)
            try:
                proc.wait(timeout=wait_slice)
            except subprocess.TimeoutExpired:
                continue
        returncode = proc.returncode
        if returncode is None:
            returncode = proc.wait(timeout=1.0)
    except BaseException:
        if proc.poll() is None:
            terminate_process_tree(proc)
        raise
    finally:
        out_thread.join(timeout=1.0)
        err_thread.join(timeout=1.0)
        for stream in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    return int(returncode), stdout_text, stderr_text


def probe_venv_cuda_available(
    executable_path: os.PathLike[str] | str,
    *,
    timeout_seconds: float = _CUDA_PROBE_TIMEOUT_SECONDS,
    base_env: Mapping[str, str] | None = None,
) -> bool:
    """Probe CUDA inside an external nnU-Net venv's Python with isolated env.

    Fail-closed to ``False`` on missing venv Python, timeout, non-zero exit,
    or unparseable output so Slicer's ``python-real`` is never used to detect
    CUDA for an external nnU-Net venv.
    """
    venv_python = _resolve_venv_python(executable_path)
    if venv_python is None:
        return False
    probe_env = _strip_isolated_python_env(dict(os.environ if base_env is None else base_env))
    cmd = [
        str(venv_python),
        "-c",
        "import torch; print(int(torch.cuda.is_available()))",
    ]
    try:
        rc, stdout_text, _ = _run_managed_subprocess(
            cmd,
            probe_env,
            timeout_seconds=timeout_seconds,
            exe_label=_path_basename(str(venv_python)),
        )
    except (SegmentationError, OSError, subprocess.SubprocessError):
        return False
    if rc != 0:
        return False
    lines = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
    return bool(lines and lines[-1] == "1")


def resolve_device(
    requested: str,
    *,
    cuda_available: bool | Callable[[], bool] | None = None,
    mps_available: bool | Callable[[], bool] | None = None,
    allow_mps_auto: bool = False,
    executable_path: os.PathLike[str] | str | None = None,
    cuda_probe_timeout_seconds: float = _CUDA_PROBE_TIMEOUT_SECONDS,
) -> str:
    """Resolve requested compute device for Windows-primary + macOS-dev execution.

    Rules:
    - Valid inputs: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"mps"``. Anything else fails closed.
    - When ``executable_path`` is provided (external nnU-Net venv) and
      ``cuda_available`` is None, CUDA availability is probed using that venv's
      Python with an isolated environment rather than importing ``torch`` inside
      Slicer's ``python-real``.
    - ``"auto"`` checks CUDA first (primary Windows clinic workstation target), then
      falls back to ``"cpu"``. MPS is only chosen in ``"auto"`` if ``allow_mps_auto=True``,
      never forcing Apple Silicon MPS automatically.
    - Explicit ``"cuda"`` or ``"mps"`` fails closed with ``SegmentationError`` if that
      accelerator is unavailable.
    """
    if not isinstance(requested, str) or requested not in VALID_DEVICES:
        raise SegmentationError(
            f"Unsupported device {requested!r}; expected one of {sorted(VALID_DEVICES)}"
        )
    if not isinstance(allow_mps_auto, bool):
        raise SegmentationError("allow_mps_auto must be a bool")

    if requested == "cpu":
        return "cpu"

    def _cuda_detector() -> bool:
        if executable_path is not None:
            return probe_venv_cuda_available(
                executable_path,
                timeout_seconds=cuda_probe_timeout_seconds,
            )
        return _detect_cuda_available()

    if requested == "cuda":
        has_cuda = _evaluate_availability(cuda_available, _cuda_detector, "cuda_available")
        if not has_cuda:
            raise SegmentationError(
                "Requested device 'cuda' is unavailable on this machine (fail closed)."
            )
        return "cuda"

    if requested == "mps":
        has_mps = _evaluate_availability(mps_available, _detect_mps_available, "mps_available")
        if not has_mps:
            raise SegmentationError(
                "Requested device 'mps' is unavailable on this machine (fail closed)."
            )
        return "mps"

    # requested == "auto"
    has_cuda = _evaluate_availability(cuda_available, _cuda_detector, "cuda_available")
    if has_cuda:
        return "cuda"
    if allow_mps_auto:
        has_mps = _evaluate_availability(mps_available, _detect_mps_available, "mps_available")
        if has_mps:
            return "mps"
    return "cpu"


def _validate_volume(vol: object) -> np.ndarray:
    """Validate input Volume (3D non-empty finite real array + valid voxel affine).

    Returns a validated float64 copy of ``vol.affine``.
    """
    if not isinstance(vol, Volume):
        raise SegmentationError(
            f"Expected ivn.geom.dicom_io.Volume, got {type(vol).__name__}"
        )
    data = vol.data
    if not isinstance(data, np.ndarray):
        raise SegmentationError(f"Volume.data must be numpy.ndarray, got {type(data).__name__}")
    if data.ndim != 3:
        raise SegmentationError(
            f"Volume.data must be 3D [k, j, i], got ndim={data.ndim} (shape={data.shape})"
        )
    if any(dim <= 0 for dim in data.shape):
        raise SegmentationError(f"Volume.data must be non-empty, got shape={data.shape}")
    if np.iscomplexobj(data):
        raise SegmentationError("Volume.data must not contain complex numbers")
    if data.dtype == np.dtype(bool) or not (
        np.issubdtype(data.dtype, np.floating) or np.issubdtype(data.dtype, np.integer)
    ):
        raise SegmentationError(
            f"Volume.data must have numeric real dtype, got {data.dtype}"
        )
    # Check finiteness slice-by-slice to avoid full-volume bool allocation on 10^8 voxel CBCTs.
    if np.issubdtype(data.dtype, np.floating):
        for k in range(data.shape[0]):
            if not bool(np.all(np.isfinite(data[k]))):
                raise SegmentationError(
                    f"Volume.data contains NaN or Inf values (detected at slice k={k})"
                )

    try:
        validated_affine = validate_voxel_affine(vol.affine, name="volume.affine")
    except GeometryError as exc:
        raise SegmentationError(f"Invalid Volume.affine: {exc}") from exc
    return validated_affine


def _update_len_prefixed(hasher: "hashlib._Hash", payload: bytes) -> None:
    hasher.update(struct.pack("<Q", len(payload)))
    hasher.update(payload)


def _cache_digest(purpose: str, *hashes: str) -> str:
    """Domain separate cache lookup and integrity, binding both to the decoder."""
    digest = hashlib.sha256()
    for value in (purpose, CACHE_SCHEMA_VERSION, _NIFTI_DECODER_REVISION, *hashes):
        _update_len_prefixed(digest, value.encode("ascii"))
    return digest.hexdigest()


def compute_volume_hash(
    vol: Volume,
    *,
    model_version: str,
    device: str | None = None,
) -> str:
    """Cache key for this volume, model and canonical decoder revision."""
    content = _volume_content_hash(vol, model_version=model_version, device=device)
    return _cache_digest("lookup", content)


def _volume_content_hash(
    vol: Volume,
    *,
    model_version: str,
    device: str | None = None,
) -> str:
    """Stable input fingerprint, also the lookup key for legacy demo bundles.

    Hashes:
    - ``model_version`` (UTF-8)
    - optional ``device`` tag (omitted when ``device is None`` — the default used by
      ``run_segmentation`` so CPU and CUDA runs share one deterministic semantic cache
      independent of OS, hostname, or accelerator)
    - ``vol.data.shape``
    - canonical dtype name (``vol.data.dtype.name``, matching ``str(vol.data.dtype)`` on
      little-endian Windows x64 / macOS ARM64)
    - ``vol.affine`` as float64 little-endian C-order bytes (with ``-0.0`` normalized to ``+0.0``)
    - ``vol.data`` as little-endian C-order bytes (streamed slice-by-slice for low peak RAM)
    """
    validated_affine = _validate_volume(vol)
    _normalize_required_str(model_version, "model_version")
    if device is not None:
        if not isinstance(device, str) or device not in VALID_DEVICES:
            raise SegmentationError(
                f"Invalid device for volume hash: {device!r}; expected one of {sorted(VALID_DEVICES)}"
            )

    hasher = hashlib.sha256()
    hasher.update(b"ivn.seg_runner.volume_hash.v1\x00")
    _update_len_prefixed(hasher, model_version.encode("utf-8"))
    if device is not None:
        _update_len_prefixed(hasher, ("device:" + device).encode("utf-8"))
    else:
        _update_len_prefixed(hasher, b"device:agnostic")

    shape_bytes = ",".join(str(int(d)) for d in vol.data.shape).encode("ascii")
    _update_len_prefixed(hasher, shape_bytes)

    le_dtype = vol.data.dtype.newbyteorder("<")
    _update_len_prefixed(hasher, le_dtype.name.encode("ascii"))

    affine_le = np.array(validated_affine, dtype=np.dtype("<f8"), copy=True, order="C")
    affine_le[affine_le == 0.0] = 0.0
    _update_len_prefixed(hasher, affine_le.tobytes(order="C"))

    total_nbytes = int(vol.data.size) * int(le_dtype.itemsize)
    hasher.update(struct.pack("<Q", total_nbytes))
    for k in range(vol.data.shape[0]):
        slice_arr = np.ascontiguousarray(vol.data[k], dtype=le_dtype)
        hasher.update(slice_arr.tobytes(order="C"))

    return hasher.hexdigest()


def compute_inference_profile(
    config: SegRunnerConfig,
    *,
    weights_sha256: str | None = None,
) -> dict[str, Any]:
    """Build canonical inference profile dict for cache validation (excludes ``not_on_device``)."""
    if not isinstance(config, SegRunnerConfig):
        raise SegmentationError(f"Expected SegRunnerConfig, got {type(config).__name__}")
    raw_sha = config.weights_sha256 if weights_sha256 is None else weights_sha256
    if raw_sha is None or raw_sha == "UNPINNED":
        w_sha = "UNPINNED"
    elif type(raw_sha) is str and _SHA256_HEX_RE.fullmatch(raw_sha):
        w_sha = raw_sha
    else:
        raise SegmentationError("weights_sha256 must be None, 'UNPINNED', or 64 lowercase hex chars")
    return {
        "step_size": float(config.step_size),
        "disable_tta": bool(config.disable_tta),
        "dataset_name": str(config.dataset_name),
        "configuration": str(config.configuration),
        "folds": [str(f) for f in config.folds],
        "checkpoint_name": str(config.checkpoint_name),
        "weights_sha256": w_sha,
    }


def _nominal_inference_profile(config: SegRunnerConfig) -> dict[str, Any]:
    """Nominal baseline profile assumed for legacy cache entries lacking profile metadata."""
    return {
        "step_size": 0.5,
        "disable_tta": True,
        "dataset_name": str(config.dataset_name),
        "configuration": "3d_fullres",
        "folds": ["0"],
        "checkpoint_name": "checkpoint_final.pth",
        "weights_sha256": "UNPINNED",
    }


def compute_inference_profile_digest(profile: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hex digest of a canonical ``inference_profile`` mapping."""
    if not isinstance(profile, Mapping):
        raise SegmentationError("inference_profile must be a mapping")
    canonical = json.dumps(
        dict(profile),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def build_command(
    config: SegRunnerConfig,
    input_path: os.PathLike[str] | str,
    output_dir: os.PathLike[str] | str,
    resolved_device: str,
    *,
    platform_name: str | None = None,
    script_path: os.PathLike[str] | str | None = None,
    not_on_device: bool = False,
) -> list[str]:
    """Build a pure argv ``list[str]`` for subprocess execution (NEVER ``shell=True``).

    - Uses ``pathlib.Path`` / ``PurePath`` cleanly for Windows x64 and macOS paths
      (including paths containing spaces such as ``Program Files``).
    - On macOS (``darwin``) with ``nnunet_cli``, enforces ``-npp 0 -nps 0`` per
      ``SlicerNNUnet/Parameter.py:83-88`` (avoids hang during segmentation export).
    - Passes ``-device <cpu|cuda|mps>`` explicitly.
    """
    if not isinstance(config, SegRunnerConfig):
        raise SegmentationError(f"Expected SegRunnerConfig, got {type(config).__name__}")
    if not isinstance(resolved_device, str) or resolved_device not in RESOLVED_DEVICES:
        raise SegmentationError(
            f"resolved_device must be one of {sorted(RESOLVED_DEVICES)}, got {resolved_device!r}"
        )

    plat = sys.platform if platform_name is None else platform_name
    if not isinstance(plat, str) or not plat:
        raise SegmentationError(f"Invalid platform_name: {plat!r}")

    in_path = _normalize_path(input_path, "input_path", allow_pure=True)
    out_path = _normalize_path(output_dir, "output_dir", allow_pure=True)
    is_windows = plat.startswith("win") or plat == "nt"
    is_darwin = plat == "darwin"

    if config.backend == "nnunet_cli":
        if config.executable_path is not None:
            exe = str(config.executable_path)
        else:
            exe = "nnUNetv2_predict.exe" if is_windows else "nnUNetv2_predict"
        npp = "0" if is_darwin else "1"
        nps = "0" if is_darwin else "1"
        cmd = [
            exe,
            "-i",
            str(in_path),
            "-o",
            str(out_path),
            "-d",
            config.dataset_name,
            "-tr",
            config.trainer,
            "-p",
            config.plans,
            "-c",
            config.configuration,
            "-f",
            *config.folds,
            "-npp",
            npp,
            "-nps",
            nps,
            "-step_size",
            str(config.step_size),
            "-device",
            resolved_device,
            "-chk",
            config.checkpoint_name,
        ]
        if config.disable_tta:
            cmd.append("--disable_tta")
        if config.extra_args:
            _protected_nnunet_flags = (
                "-i",
                "-o",
                "-d",
                "-tr",
                "-p",
                "-c",
                "-f",
                "-npp",
                "-nps",
                "-step_size",
                "--step_size",
                "-device",
                "--device",
                "-chk",
                "--disable_tta",
                "--input_folder",
                "--output_folder",
                "--dataset_name_or_id",
                "--trainer_class_name",
                "--plans_identifier",
                "--configuration",
                "--folds",
                "--checkpoint_name",
            )
            for arg in config.extra_args:
                for flag in _protected_nnunet_flags:
                    if arg == flag or arg.startswith(flag + "="):
                        raise SegmentationError(
                            f"extra_args must not override protected nnU-Net flag '{flag}'"
                        )
            cmd.extend(config.extra_args)
        if not_on_device and "--not_on_device" not in cmd:
            cmd.append("--not_on_device")
        validate_windows_batch_command(cmd, platform_name=plat)
        return cmd

    if config.backend == "slicer_headless":
        if config.executable_path is not None:
            exe = str(config.executable_path)
        else:
            exe = "Slicer.exe" if is_windows else "Slicer"
        chosen_script = script_path if script_path is not None else config.slicer_script_path
        if chosen_script is not None:
            script_arg = str(_normalize_path(chosen_script, "script_path", allow_pure=True))
        elif is_windows:
            script_arg = str(PureWindowsPath(str(out_path)) / "_run_dentalsegmentator.py")
        else:
            script_arg = str(out_path / "_run_dentalsegmentator.py")
        cmd = [
            exe,
            "--no-splash",
            "--no-main-window",
            "--python-script",
            script_arg,
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            "-device",
            resolved_device,
            "--model-version",
            config.model_version,
        ]
        if config.model_dir is not None:
            cmd.extend(["--model-dir", str(config.model_dir)])
        if config.extra_args:
            cmd.extend(config.extra_args)
        validate_windows_batch_command(cmd, platform_name=plat)
        return cmd

    raise SegmentationError(f"Unsupported backend: {config.backend!r}")


def build_subprocess_env(
    config: SegRunnerConfig,
    resolved_device: str,
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build isolated subprocess environment variables aligned with ``SlicerNNUnet``.

    Always strips ``PYTHONHOME``, ``PYTHONPATH``, and ``PYTHONNOUSERSITE`` so
    3D Slicer's embedded Python configuration never crashes an external nnU-Net
    virtual environment with ``No module named 'encodings'``, and enforces
    offline air-gapped locks plus CUDA expandable-segment allocation.
    """
    if not isinstance(config, SegRunnerConfig):
        raise SegmentationError(f"Expected SegRunnerConfig, got {type(config).__name__}")
    if resolved_device not in RESOLVED_DEVICES:
        raise SegmentationError(f"Invalid resolved_device: {resolved_device!r}")

    env = _strip_isolated_python_env(dict(os.environ if base_env is None else base_env))
    for key in list(env):
        if key.upper() in _OFFLINE_ENV_LOCK_KEYS:
            env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["NO_ALBUMENTATIONS_UPDATE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cpu_count = os.cpu_count() or 1
    env["nnUNet_n_proc_DA"] = str(min(12, cpu_count))
    env["nnUNet_def_n_proc"] = str(min(8, cpu_count))
    if config.model_dir is not None:
        model_dir_str = str(config.model_dir)
        env["nnUNet_raw"] = model_dir_str
        env["nnUNet_preprocessed"] = model_dir_str
        env["nnUNet_results"] = model_dir_str
        m_dir = config.model_dir
        parent_dir = m_dir.parent
        if (
            m_dir.name == "nnUNet_results"
            and parent_dir != m_dir
            and parent_dir.parent != parent_dir
            and str(parent_dir) not in ("", ".")
        ):
            torch_root = parent_dir
        else:
            torch_root = m_dir
        for key in list(env):
            if key.upper() == "TORCH_HOME":
                env.pop(key, None)
        env["TORCH_HOME"] = str(torch_root / "torch_cache")
    else:
        raw_seg_home = env.get("IVN_SEG_HOME", "")
        if isinstance(raw_seg_home, str) and raw_seg_home.strip() and "\x00" not in raw_seg_home:
            for key in list(env):
                if key.upper() == "TORCH_HOME":
                    env.pop(key, None)
            env["TORCH_HOME"] = str(Path(raw_seg_home.strip()) / "torch_cache")
    if resolved_device == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    return env


def _coerce_fs_path_no_echo(value: object, label: str) -> Path:
    """Validate and coerce *value* to ``Path`` without echoing host paths in errors."""
    if isinstance(value, bool) or not isinstance(value, (str, os.PathLike)):
        raise SegmentationError(f"{label}: expected Path or str, got {type(value).__name__}")
    try:
        raw = os.fspath(value)
    except TypeError:
        raise SegmentationError(f"{label}: invalid path-like object") from None
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise SegmentationError(f"{label}: path must be a non-empty string without NUL bytes")
    return Path(raw)


def _validate_manifest_relpath(raw: object, field_label: str) -> tuple[str, ...]:
    """Validate a manifest relative path and return safe path parts (no '..', drive, or root)."""
    if type(raw) is not str or not raw.strip() or "\x00" in raw or "\\" in raw:
        raise SegmentationError(f"Invalid {field_label} in weights manifest")
    if raw.startswith("/") or raw.endswith("/") or ":" in raw or "//" in raw:
        raise SegmentationError(f"Absolute, trailing-slash, or drive-qualified {field_label} forbidden in weights manifest")
    parts = tuple(raw.split("/"))
    if (
        not parts
        or any(
            not part
            or not part.strip()
            or part in (".", "..")
            or part != part.rstrip(" .")
            for part in parts
        )
    ):
        raise SegmentationError(f"Unsafe relative path in weights manifest ({field_label})")
    return parts


def _parse_strict_weights_manifest_json(raw_text: str) -> dict[str, Any]:
    """Parse weights manifest JSON strictly (no NaN/Inf, no duplicate keys, no path echo)."""
    def _reject_const(_tok: str) -> None:
        raise SegmentationError("Invalid weights manifest JSON: NaN/Infinity forbidden")

    def _strict_float(tok: str) -> float:
        try:
            val = float(tok)
        except (ValueError, OverflowError):
            raise SegmentationError("Invalid weights manifest JSON: malformed float") from None
        if not math.isfinite(val):
            raise SegmentationError("Invalid weights manifest JSON: non-finite float")
        return val

    def _strict_int(tok: str) -> int:
        digits = tok.lstrip("+-")
        if len(digits) > 30:
            raise SegmentationError("Invalid weights manifest JSON: oversized integer")
        return int(tok)

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, val in pairs:
            if type(key) is not str or key in out:
                raise SegmentationError("Invalid weights manifest JSON: duplicate key")
            out[key] = val
        return out

    try:
        parsed = json.loads(
            raw_text,
            parse_constant=_reject_const,
            parse_float=_strict_float,
            parse_int=_strict_int,
            object_pairs_hook=_no_dup_pairs,
        )
    except SegmentationError:
        raise
    except (ValueError, TypeError, RecursionError):
        raise SegmentationError("Invalid weights manifest JSON syntax") from None
    if not isinstance(parsed, dict):
        raise SegmentationError("Invalid weights manifest JSON: root must be an object")
    return parsed


def _weights_manifest_report(
    *,
    status: str,
    require_pinned: bool,
    pinned: bool,
    dataset_name: str | None = None,
    model_version: str | None = None,
    hash_pin_status: str | None = None,
    files: dict[str, dict[str, Any]] | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    if status not in WEIGHTS_MANIFEST_STATUSES:
        raise SegmentationError("Internal weights manifest status invariant violated")
    ok = status == "PASS" or (status == "UNPINNED" and not require_pinned)
    return {
        "status": status,
        "ok": ok,
        "pinned": bool(pinned),
        "require_pinned": bool(require_pinned),
        "dataset_name": dataset_name,
        "model_version": model_version,
        "hash_pin_status": hash_pin_status,
        "files": {} if files is None else files,
        "errors": [] if errors is None else list(errors),
    }


def _stream_sha256_and_size(
    target: Path,
    *,
    expected_stat: os.stat_result | None = None,
) -> tuple[str, int] | None:
    """Stream-hash a regular file without following symlinks; returns None on non-regular/race."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(target), flags)
    except OSError:
        return None
    hasher = hashlib.sha256()
    total = 0
    try:
        st_fd = os.fstat(fd)
        if not stat.S_ISREG(st_fd.st_mode):
            return None
        if expected_stat is not None:
            exp_ino = getattr(expected_stat, "st_ino", 0)
            fd_ino = getattr(st_fd, "st_ino", 0)
            if exp_ino and fd_ino and (
                st_fd.st_dev != expected_stat.st_dev or fd_ino != exp_ino
            ):
                return None
        with os.fdopen(fd, "rb", closefd=True) as fh:
            fd = -1
            while True:
                chunk = fh.read(_WEIGHTS_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
                total += len(chunk)
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    return hasher.hexdigest(), total


def verify_weights_manifest(
    model_dir: Path | os.PathLike[str] | str,
    manifest_path: Path | os.PathLike[str] | str,
    *,
    require_pinned: bool = False,
) -> dict[str, Any]:
    """Verify offline nnU-Net weights directory against a JSON checksum manifest.

    Security & honesty guarantees:
    - Rejects symlinks and Windows NTFS junctions/reparse points anywhere in
      ``manifest_path``, ``model_dir``, intermediate subdirectories, or weight files.
    - Never guesses hashes: unpinned manifests honestly report ``status="UNPINNED"``
      (``ok=True`` when ``require_pinned=False``, ``ok=False`` when ``require_pinned=True``).
    - Enforces strict fail-closed SHA-256 and byte-length verification the instant
      pinned values are present in the manifest.
    - Never echoes raw host filesystem paths in the returned dict or raised errors.
    """
    if not isinstance(require_pinned, bool):
        raise SegmentationError("require_pinned must be a bool")
    model_p = _coerce_fs_path_no_echo(model_dir, "model_dir")
    manifest_p = _coerce_fs_path_no_echo(manifest_path, "manifest_path")

    if _is_existing_symlink_or_junction(manifest_p) or _path_chain_has_symlink(manifest_p):
        return _weights_manifest_report(
            status="SYMLINK_REJECTED",
            require_pinned=require_pinned,
            pinned=False,
            errors=["SYMLINK_IN_MANIFEST_PATH"],
        )
    if _is_existing_symlink_or_junction(model_p) or _path_chain_has_symlink(model_p):
        return _weights_manifest_report(
            status="SYMLINK_REJECTED",
            require_pinned=require_pinned,
            pinned=False,
            errors=["SYMLINK_IN_MODEL_DIR"],
        )

    try:
        man_st = manifest_p.lstat()
    except FileNotFoundError:
        return _weights_manifest_report(
            status="MISSING",
            require_pinned=require_pinned,
            pinned=False,
            errors=["MANIFEST_NOT_FOUND"],
        )
    except OSError:
        raise SegmentationError("Unable to stat weights manifest") from None

    if stat.S_ISLNK(man_st.st_mode) or _is_existing_symlink_or_junction(manifest_p):
        return _weights_manifest_report(
            status="SYMLINK_REJECTED",
            require_pinned=require_pinned,
            pinned=False,
            errors=["SYMLINK_IN_MANIFEST_PATH"],
        )
    if not stat.S_ISREG(man_st.st_mode):
        return _weights_manifest_report(
            status="MISSING",
            require_pinned=require_pinned,
            pinned=False,
            errors=["MANIFEST_NOT_REGULAR_FILE"],
        )

    man_stream_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        man_fd = os.open(os.fspath(manifest_p), man_stream_flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP or _is_existing_symlink_or_junction(manifest_p):
            return _weights_manifest_report(
                status="SYMLINK_REJECTED",
                require_pinned=require_pinned,
                pinned=False,
                errors=["SYMLINK_IN_MANIFEST_PATH"],
            )
        if isinstance(exc, FileNotFoundError):
            return _weights_manifest_report(
                status="MISSING",
                require_pinned=require_pinned,
                pinned=False,
                errors=["MANIFEST_NOT_FOUND"],
            )
        raise SegmentationError("Unable to read weights manifest") from None

    try:
        man_fd_st = os.fstat(man_fd)
        if not stat.S_ISREG(man_fd_st.st_mode):
            return _weights_manifest_report(
                status="MISSING",
                require_pinned=require_pinned,
                pinned=False,
                errors=["MANIFEST_NOT_REGULAR_FILE"],
            )
        if man_fd_st.st_size > _MAX_WEIGHTS_MANIFEST_BYTES:
            raise SegmentationError("Weights manifest exceeds maximum allowed size")
        with os.fdopen(man_fd, "rb", closefd=True) as mfh:
            man_fd = -1
            manifest_bytes = mfh.read(_MAX_WEIGHTS_MANIFEST_BYTES + 1)
        if len(manifest_bytes) > _MAX_WEIGHTS_MANIFEST_BYTES:
            raise SegmentationError("Weights manifest exceeds maximum allowed size")
        manifest_raw = manifest_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise SegmentationError("Weights manifest is not valid UTF-8") from None
    except OSError:
        raise SegmentationError("Unable to read weights manifest") from None
    finally:
        if man_fd >= 0:
            try:
                os.close(man_fd)
            except OSError:
                pass

    manifest = _parse_strict_weights_manifest_json(manifest_raw)

    def _opt_clean_id(field: str) -> str | None:
        val = manifest.get(field)
        if val is None:
            return None
        if type(val) is not str or not _SAFE_MANIFEST_ID_RE.fullmatch(val):
            raise SegmentationError(f"Invalid {field} in weights manifest")
        return val

    dataset_name = _opt_clean_id("dataset_name")
    if dataset_name is not None:
        ds_parts = _validate_manifest_relpath(dataset_name, "dataset_name")
        if len(ds_parts) != 1:
            raise SegmentationError("Invalid dataset_name in weights manifest")
    model_version = _opt_clean_id("model_version")
    hash_pin_status = _opt_clean_id("hash_pin_status")

    files_obj = manifest.get("files")
    if not isinstance(files_obj, dict) or not files_obj:
        raise SegmentationError("Weights manifest must define a non-empty 'files' object")

    parsed_entries: list[tuple[str, tuple[str, ...], str | None, int | None]] = []
    seen_relpaths: set[tuple[str, ...]] = set()
    for file_key, spec in files_obj.items():
        _validate_manifest_relpath(file_key, "files key")
        if not isinstance(spec, dict):
            raise SegmentationError("Weights manifest file entry must be an object")
        rel_raw = spec.get("relpath", file_key)
        rel_parts = _validate_manifest_relpath(rel_raw, "relpath")
        if rel_parts in seen_relpaths:
            raise SegmentationError("Duplicate relpath in weights manifest")
        seen_relpaths.add(rel_parts)
        exp_sha = spec.get("sha256")
        if exp_sha is not None and (type(exp_sha) is not str or not _SHA256_HEX_RE.fullmatch(exp_sha)):
            raise SegmentationError("Weights manifest sha256 must be 64 lowercase hex chars or null")
        exp_bytes = spec.get("bytes")
        if exp_bytes is not None and (type(exp_bytes) is not int or exp_bytes < 0):
            raise SegmentationError("Weights manifest bytes must be a non-negative integer or null")
        if hash_pin_status == "PINNED" and (exp_sha is None or exp_bytes is None):
            raise SegmentationError("Weights manifest marked PINNED cannot contain null sha256 or bytes")
        parsed_entries.append((file_key, rel_parts, exp_sha, exp_bytes))

    all_pinned_fields = all(entry[2] is not None and entry[3] is not None for entry in parsed_entries)
    pin_status_allows_pin = hash_pin_status in (None, "PINNED")
    pinned = bool(all_pinned_fields and pin_status_allows_pin)

    model_dir_exists = True
    try:
        mod_st = model_p.lstat()
    except FileNotFoundError:
        model_dir_exists = False
        mod_st = None
    except OSError:
        raise SegmentationError("Unable to stat model_dir") from None

    if mod_st is not None:
        if stat.S_ISLNK(mod_st.st_mode) or _is_existing_symlink_or_junction(model_p):
            return _weights_manifest_report(
                status="SYMLINK_REJECTED",
                require_pinned=require_pinned,
                pinned=pinned,
                dataset_name=dataset_name,
                model_version=model_version,
                hash_pin_status=hash_pin_status,
                errors=["SYMLINK_IN_MODEL_DIR"],
            )
        if not stat.S_ISDIR(mod_st.st_mode):
            return _weights_manifest_report(
                status="MISSING",
                require_pinned=require_pinned,
                pinned=pinned,
                dataset_name=dataset_name,
                model_version=model_version,
                hash_pin_status=hash_pin_status,
                errors=["MODEL_DIR_NOT_DIRECTORY"],
            )

    dataset_root = model_p
    if model_dir_exists and dataset_name is not None:
        cand_ds = model_p / dataset_name
        if _is_existing_symlink_or_junction(cand_ds):
            return _weights_manifest_report(
                status="SYMLINK_REJECTED",
                require_pinned=require_pinned,
                pinned=pinned,
                dataset_name=dataset_name,
                model_version=model_version,
                hash_pin_status=hash_pin_status,
                errors=["SYMLINK_IN_DATASET_DIR"],
            )
        try:
            ds_st = cand_ds.lstat()
        except FileNotFoundError:
            ds_st = None
        except OSError:
            raise SegmentationError("Unable to stat dataset directory") from None
        if ds_st is not None:
            if not stat.S_ISDIR(ds_st.st_mode):
                return _weights_manifest_report(
                    status="MISSING",
                    require_pinned=require_pinned,
                    pinned=pinned,
                    dataset_name=dataset_name,
                    model_version=model_version,
                    hash_pin_status=hash_pin_status,
                    errors=["DATASET_DIR_NOT_DIRECTORY"],
                )
            dataset_root = cand_ds

    if model_dir_exists:
        for _fkey, rel_parts, _esha, _ebytes in parsed_entries:
            cur = dataset_root
            for part in rel_parts:
                cur = cur / part
                if _is_existing_symlink_or_junction(cur):
                    return _weights_manifest_report(
                        status="SYMLINK_REJECTED",
                        require_pinned=require_pinned,
                        pinned=pinned,
                        dataset_name=dataset_name,
                        model_version=model_version,
                        hash_pin_status=hash_pin_status,
                        errors=["SYMLINK_IN_WEIGHTS_PATH"],
                    )

    file_reports: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    has_missing = not model_dir_exists
    has_mismatch = False

    if not model_dir_exists:
        errors.append("MODEL_DIR_NOT_FOUND")
        for file_key, _rel_parts, exp_sha, exp_bytes in parsed_entries:
            file_reports[file_key] = {
                "status": "MISSING",
                "expected_sha256": exp_sha,
                "actual_sha256": None,
                "expected_bytes": exp_bytes,
                "actual_bytes": None,
            }
    else:
        for file_key, rel_parts, exp_sha, exp_bytes in parsed_entries:
            target = dataset_root.joinpath(*rel_parts)
            if _is_existing_symlink_or_junction(target):
                return _weights_manifest_report(
                    status="SYMLINK_REJECTED",
                    require_pinned=require_pinned,
                    pinned=pinned,
                    dataset_name=dataset_name,
                    model_version=model_version,
                    hash_pin_status=hash_pin_status,
                    errors=["SYMLINK_IN_WEIGHTS_PATH"],
                )
            try:
                f_st = target.lstat()
            except FileNotFoundError:
                has_missing = True
                if "WEIGHTS_FILE_MISSING" not in errors:
                    errors.append("WEIGHTS_FILE_MISSING")
                file_reports[file_key] = {
                    "status": "MISSING",
                    "expected_sha256": exp_sha,
                    "actual_sha256": None,
                    "expected_bytes": exp_bytes,
                    "actual_bytes": None,
                }
                continue
            except OSError:
                raise SegmentationError("Unable to stat weights file") from None

            if not stat.S_ISREG(f_st.st_mode):
                has_missing = True
                if "WEIGHTS_FILE_NOT_REGULAR" not in errors:
                    errors.append("WEIGHTS_FILE_NOT_REGULAR")
                file_reports[file_key] = {
                    "status": "MISSING",
                    "expected_sha256": exp_sha,
                    "actual_sha256": None,
                    "expected_bytes": exp_bytes,
                    "actual_bytes": None,
                }
                continue

            hashed = _stream_sha256_and_size(target, expected_stat=f_st)
            if hashed is None:
                return _weights_manifest_report(
                    status="SYMLINK_REJECTED" if _is_existing_symlink_or_junction(target) else "MISSING",
                    require_pinned=require_pinned,
                    pinned=pinned,
                    dataset_name=dataset_name,
                    model_version=model_version,
                    hash_pin_status=hash_pin_status,
                    errors=["UNREADABLE_OR_SYMLINKED_WEIGHTS_FILE"],
                )
            actual_sha, actual_bytes = hashed
            bytes_bad = exp_bytes is not None and actual_bytes != exp_bytes
            sha_bad = exp_sha is not None and actual_sha != exp_sha
            if bytes_bad or sha_bad:
                has_mismatch = True
                if bytes_bad and "BYTE_SIZE_MISMATCH" not in errors:
                    errors.append("BYTE_SIZE_MISMATCH")
                if sha_bad and "SHA256_MISMATCH" not in errors:
                    errors.append("SHA256_MISMATCH")
                f_status = "MISMATCH"
            elif exp_sha is not None and exp_bytes is not None and pin_status_allows_pin:
                f_status = "PASS"
            else:
                f_status = "UNPINNED"

            file_reports[file_key] = {
                "status": f_status,
                "expected_sha256": exp_sha,
                "actual_sha256": actual_sha,
                "expected_bytes": exp_bytes,
                "actual_bytes": actual_bytes,
            }

    if has_mismatch:
        overall_status = "MISMATCH"
    elif has_missing:
        overall_status = "MISSING"
    elif pinned:
        overall_status = "PASS"
    else:
        overall_status = "UNPINNED"
        if require_pinned:
            errors.append("UNPINNED_MANIFEST_REJECTED")

    return _weights_manifest_report(
        status=overall_status,
        require_pinned=require_pinned,
        pinned=pinned,
        dataset_name=dataset_name,
        model_version=model_version,
        hash_pin_status=hash_pin_status,
        files=file_reports,
        errors=errors,
    )


def _sanitize_command_for_metadata(cmd: Sequence[str]) -> list[str]:
    """Strip filesystem directories / potential PHI paths from argv before recording."""
    if not cmd:
        return []
    sanitized: list[str] = [_path_basename(cmd[0])]
    redact_next: str | None = None
    for token in cmd[1:]:
        if redact_next is not None:
            sanitized.append(redact_next)
            redact_next = None
            continue
        if token in _PATH_FLAG_REDACTIONS:
            sanitized.append(token)
            redact_next = _PATH_FLAG_REDACTIONS[token]
            continue
        # Also redact any stray path-like token containing directory separators.
        if "/" in token or "\\" in token:
            sanitized.append("<redacted_path>")
        else:
            sanitized.append(token)
    return sanitized


def _ijk_lps_to_ras(affine_lps: np.ndarray) -> np.ndarray:
    """Convert voxel->LPS 4x4 affine to voxel->RAS strictly via ``ivn.frames``."""
    try:
        affine_ras = np.eye(4, dtype=np.float64)
        affine_ras[:3, :3] = lps_to_ras_points(affine_lps[:3, :3].T).T
        affine_ras[:3, 3] = lps_to_ras_points(affine_lps[:3, 3])[0]
        return affine_ras
    except FrameError as exc:
        raise SegmentationError(f"LPS->RAS affine conversion failed: {exc}") from exc


def _ijk_ras_to_lps(affine_ras: np.ndarray) -> np.ndarray:
    """Convert voxel->RAS 4x4 affine to voxel->LPS strictly via ``ivn.frames``."""
    try:
        affine_lps = np.eye(4, dtype=np.float64)
        affine_lps[:3, :3] = ras_to_lps_points(affine_ras[:3, :3].T).T
        affine_lps[:3, 3] = ras_to_lps_points(affine_ras[:3, 3])[0]
        return affine_lps
    except FrameError as exc:
        raise SegmentationError(f"RAS->LPS affine conversion failed: {exc}") from exc


def _rotation_to_nifti_quaternion(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert a proper 3x3 rotation matrix (det=+1) to NIfTI (qb, qc, qd) with qa >= 0."""
    r00, r01, r02 = float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2])
    r10, r11, r12 = float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2])
    r20, r21, r22 = float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])

    trace = r00 + r11 + r22
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qa = 0.25 * s
        qb = (r21 - r12) / s
        qc = (r02 - r20) / s
        qd = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r00 - r11 - r22))
        qa = (r21 - r12) / s
        qb = 0.25 * s
        qc = (r01 + r10) / s
        qd = (r02 + r20) / s
    elif r11 > r22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r11 - r00 - r22))
        qa = (r02 - r20) / s
        qb = (r01 + r10) / s
        qc = 0.25 * s
        qd = (r12 + r21) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r22 - r00 - r11))
        qa = (r10 - r01) / s
        qb = (r02 + r20) / s
        qc = (r12 + r21) / s
        qd = 0.25 * s

    if qa < 0.0:
        qb, qc, qd = -qb, -qc, -qd
    return (qb, qc, qd)


def _nifti_quaternion_to_affine(
    qb: float,
    qc: float,
    qd: float,
    qoff: tuple[float, float, float],
    pixdim: tuple[float, float, float, float],
) -> np.ndarray:
    """Reconstruct 4x4 voxel->RAS affine from NIfTI-1 qform fields."""
    qfac = -1.0 if pixdim[0] < 0.0 else 1.0
    qa_sq = max(0.0, 1.0 - (qb * qb + qc * qc + qd * qd))
    qa = math.sqrt(qa_sq)
    rot = np.array(
        [
            [qa * qa + qb * qb - qc * qc - qd * qd, 2.0 * (qb * qc - qa * qd), 2.0 * (qb * qd + qa * qc)],
            [2.0 * (qb * qc + qa * qd), qa * qa + qc * qc - qb * qb - qd * qd, 2.0 * (qc * qd - qa * qb)],
            [2.0 * (qb * qd - qa * qc), 2.0 * (qc * qd + qa * qb), qa * qa + qd * qd - qb * qb - qc * qc],
        ],
        dtype=np.float64,
    )
    scales = np.array([pixdim[1], pixdim[2], qfac * pixdim[3]], dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot * scales[np.newaxis, :]
    affine[:3, 3] = np.array(qoff, dtype=np.float64)
    return affine


_NIFTI_F32_MAX: float = float(np.finfo(np.float32).max)


def _write_nifti1_gz(vol: Volume, out_path: Path) -> None:
    """Write ``vol`` to a standards-compliant NIfTI-1 ``.nii.gz`` file (RAS header)."""
    out_p = Path(_normalize_path(out_path, "out_path", allow_pure=False))
    if _is_existing_symlink_or_junction(out_p) or _path_chain_has_symlink(out_p):
        raise SegmentationError("Refusing to write NIfTI-1 file through a symlink or junction")
    affine_lps = _validate_volume(vol)
    affine_ras = _ijk_lps_to_ras(affine_lps)
    nk, nj, ni = vol.data.shape
    norms = np.linalg.norm(affine_ras[:3, :3], axis=0)
    rot = affine_ras[:3, :3] / norms
    qb, qc, qd = _rotation_to_nifti_quaternion(rot)

    hdr_floats = [
        float(norms[0]),
        float(norms[1]),
        float(norms[2]),
        float(qb),
        float(qc),
        float(qd),
        *(float(v) for row in affine_ras[:3] for v in row),
    ]
    for hf in hdr_floats:
        if not math.isfinite(hf) or abs(hf) > _NIFTI_F32_MAX:
            raise SegmentationError(
                "Volume affine exceeds NIfTI-1 float32 header range (> 3.4028235e38)"
            )

    # Pre-scan slices before opening out_path so float64 > 3.4e38 never silently casts to <f4 Inf
    # and never leaves a truncated .nii.gz on disk.
    for k in range(nk):
        sl = vol.data[k]
        if not bool(np.all(np.isfinite(sl))):
            raise SegmentationError("Volume contains non-finite voxel values (NaN/Inf)")
        if sl.size > 0 and float(np.max(np.abs(sl))) > _NIFTI_F32_MAX:
            raise SegmentationError(
                "Volume voxel magnitude exceeds NIfTI-1 float32 range (> 3.4028235e38)"
            )

    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, int(ni), int(nj), int(nk), 1, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, 16)  # DT_FLOAT32
    struct.pack_into("<h", hdr, 72, 32)  # bitpix
    struct.pack_into(
        "<8f",
        hdr,
        76,
        1.0,
        float(norms[0]),
        float(norms[1]),
        float(norms[2]),
        0.0,
        0.0,
        0.0,
        0.0,
    )
    struct.pack_into("<f", hdr, 108, 352.0)  # vox_offset
    struct.pack_into("<f", hdr, 112, 1.0)    # scl_slope
    struct.pack_into("<f", hdr, 116, 0.0)    # scl_inter
    hdr[123] = 2  # NIFTI_UNITS_MM
    struct.pack_into("<hh", hdr, 252, 1, 1)  # qform_code=1, sform_code=1
    struct.pack_into(
        "<6f",
        hdr,
        256,
        float(qb),
        float(qc),
        float(qd),
        float(affine_ras[0, 3]),
        float(affine_ras[1, 3]),
        float(affine_ras[2, 3]),
    )
    struct.pack_into("<4f", hdr, 280, *(float(v) for v in affine_ras[0]))
    struct.pack_into("<4f", hdr, 296, *(float(v) for v in affine_ras[1]))
    struct.pack_into("<4f", hdr, 312, *(float(v) for v in affine_ras[2]))
    hdr[344:348] = b"n+1\x00"

    if _is_existing_symlink_or_junction(out_p) or _path_chain_has_symlink(out_p):
        raise SegmentationError("Refusing to write NIfTI-1 file through a symlink or junction")
    with gzip.open(out_p, "wb") as gz:
        gz.write(hdr)
        for k in range(nk):
            # Volume.data is [k, j, i] C-order -> i fastest, identical to NIfTI Fortran (i, j, k).
            with np.errstate(over="ignore"):
                sl_f32 = np.ascontiguousarray(vol.data[k], dtype=np.dtype("<f4"))
            if not bool(np.all(np.isfinite(sl_f32))):
                raise SegmentationError(
                    "Volume voxel overflowed NIfTI-1 float32 representation"
                )
            gz.write(sl_f32.tobytes(order="C"))


def _read_nifti1_labelmap(nifti_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an integer NIfTI-1 ``.nii`` / ``.nii.gz`` segmentation and return ``(raw_kji, affine_lps)``."""
    try:
        if nifti_path.suffix == ".gz":
            with gzip.open(nifti_path, "rb") as gz:
                blob = gz.read()
        else:
            blob = nifti_path.read_bytes()
    except (OSError, EOFError, _zlib_or_gzip_error()) as exc:
        raise SegmentationError(f"Failed to read NIfTI output '{nifti_path.name}': {exc}") from exc

    if len(blob) < 348:
        raise SegmentationError(f"Truncated NIfTI header in '{nifti_path.name}' ({len(blob)} bytes)")

    sizeof_hdr_le = struct.unpack_from("<i", blob, 0)[0]
    sizeof_hdr_be = struct.unpack_from(">i", blob, 0)[0]
    if sizeof_hdr_le == 348:
        endian = "<"
    elif sizeof_hdr_be == 348:
        endian = ">"
    else:
        raise SegmentationError(f"Invalid NIfTI sizeof_hdr in '{nifti_path.name}'")

    magic = blob[344:348]
    if magic != b"n+1\x00":
        raise SegmentationError(
            f"Unsupported NIfTI magic {magic!r} in '{nifti_path.name}' (expected single-file NIfTI-1)"
        )
    if len(blob) < 352:
        raise SegmentationError(
            f"Truncated single-file NIfTI-1 header/extender in '{nifti_path.name}' ({len(blob)} bytes < 352)"
        )

    dims = struct.unpack_from(endian + "8h", blob, 40)
    ndim = dims[0]
    if ndim != 3:
        raise SegmentationError(f"Expected 3D NIfTI segmentation, got ndim={ndim}")
    ni, nj, nk = int(dims[1]), int(dims[2]), int(dims[3])
    if ni <= 0 or nj <= 0 or nk <= 0:
        raise SegmentationError(f"Invalid NIfTI dimensions {(ni, nj, nk)}")

    datatype = struct.unpack_from(endian + "h", blob, 70)[0]
    if datatype not in _NIFTI_INT_DTYPES:
        raise SegmentationError(
            f"Segmentation NIfTI must have integer datatype, got NIfTI datatype code {datatype}"
        )
    dt_code, itemsize = _NIFTI_INT_DTYPES[datatype]

    pixdim = struct.unpack_from(endian + "8f", blob, 76)
    vox_offset_raw = float(struct.unpack_from(endian + "f", blob, 108)[0])
    if not math.isfinite(vox_offset_raw) or not vox_offset_raw.is_integer() or vox_offset_raw < 352.0:
        raise SegmentationError(
            f"Invalid NIfTI-1 single-file vox_offset={vox_offset_raw} (must be finite integer >= 352)"
        )
    vox_offset = int(vox_offset_raw)
    scl_slope = float(struct.unpack_from(endian + "f", blob, 112)[0])
    scl_inter = float(struct.unpack_from(endian + "f", blob, 116)[0])
    if not (
        (math.isnan(scl_slope) or scl_slope in (0.0, 1.0))
        and (math.isnan(scl_inter) or scl_inter == 0.0)
    ):
        raise SegmentationError(
            f"Segmentation NIfTI has non-identity intensity scaling "
            f"(scl_slope={scl_slope}, scl_inter={scl_inter})"
        )

    qform_code, sform_code = struct.unpack_from(endian + "2h", blob, 252)
    if sform_code > 0:
        row0 = struct.unpack_from(endian + "4f", blob, 280)
        row1 = struct.unpack_from(endian + "4f", blob, 296)
        row2 = struct.unpack_from(endian + "4f", blob, 312)
        affine_ras = np.array([row0, row1, row2, (0.0, 0.0, 0.0, 1.0)], dtype=np.float64)
    elif qform_code > 0:
        qb, qc, qd, qx, qy, qz = struct.unpack_from(endian + "6f", blob, 256)
        affine_ras = _nifti_quaternion_to_affine(
            qb, qc, qd, (qx, qy, qz), (pixdim[0], pixdim[1], pixdim[2], pixdim[3])
        )
    else:
        raise SegmentationError(
            f"NIfTI output '{nifti_path.name}' defines neither sform nor qform affine"
        )

    affine_lps = _ijk_ras_to_lps(affine_ras)
    if vox_offset < 352 or vox_offset > len(blob):
        raise SegmentationError(f"Invalid NIfTI vox_offset={vox_offset}")

    expected_bytes = ni * nj * nk * itemsize
    payload = blob[vox_offset : vox_offset + expected_bytes]
    if len(payload) != expected_bytes:
        raise SegmentationError(
            f"Truncated NIfTI voxel data: expected {expected_bytes} bytes, got {len(payload)}"
        )

    arr = np.frombuffer(payload, dtype=np.dtype(endian + dt_code)).reshape((nk, nj, ni)).copy()
    return arr, affine_lps


def _zlib_or_gzip_error() -> tuple[type[BaseException], ...]:
    import zlib

    return (gzip.BadGzipFile, zlib.error)


def _validate_raw_labels(raw: object, vol: Volume) -> tuple[np.ndarray, list[int]]:
    """Validate raw multi-label segmentation array against input volume geometry and schema."""
    if not isinstance(raw, np.ndarray):
        raise SegmentationTensorError(
            f"Segmentation output must be numpy.ndarray, got {type(raw).__name__}"
        )
    if raw.dtype == np.dtype(bool) or not np.issubdtype(raw.dtype, np.integer):
        raise SegmentationTensorError(
            f"Segmentation output must have integer dtype (not bool/float), got {raw.dtype}"
        )
    if raw.ndim != 3 or raw.shape != vol.data.shape:
        raise SegmentationTensorError(
            f"Segmentation output shape {raw.shape} does not match input volume shape {vol.data.shape}"
        )

    unique_vals = [int(v) for v in np.unique(raw)]
    allowed = {0} | set(DENTAL_SEGMENTATOR_LABELS.keys())
    invalid = [v for v in unique_vals if v not in allowed]
    if invalid:
        raise SegmentationError(
            f"Segmentation output contains unexpected label IDs {invalid}; "
            f"allowed IDs are {sorted(allowed)}"
        )

    present_ids = [v for v in unique_vals if v != 0]
    if not present_ids:
        raise SegmentationError(
            "Segmentation output is empty (no foreground anatomical labels detected)."
        )
    return raw, present_ids


def _build_label_maps(raw: np.ndarray, present_ids: Sequence[int], vol: Volume) -> tuple[dict[str, LabelMap], dict[int, str]]:
    labels: dict[str, LabelMap] = {}
    label_ids: dict[int, str] = {}
    for lid in present_ids:
        name = DENTAL_SEGMENTATOR_LABELS[lid]
        mask = np.asarray(raw == lid, dtype=bool)
        try:
            labels[name] = LabelMap.from_volume(mask, vol)
        except GeometryError as exc:
            raise SegmentationError(f"Failed to wrap label {name!r} as LabelMap: {exc}") from exc
        label_ids[lid] = name
    return labels, label_ids


def _render_slicer_headless_script() -> str:
    """Return headless 3D Slicer Python script invoking ``SlicerNNUNetLib`` without GUI."""
    return (
        "from __future__ import annotations\n"
        "import argparse\n"
        "from pathlib import Path\n"
        "import sys\n"
        "import slicer\n"
        "from SlicerNNUNetLib import Parameter, SegmentationLogic\n\n"
        "def main() -> int:\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--input', required=True)\n"
        "    parser.add_argument('--output', required=True)\n"
        "    parser.add_argument('-device', '--device', required=True)\n"
        "    parser.add_argument('--model-dir', default='')\n"
        "    parser.add_argument('--model-version', default='')\n"
        "    args, _ = parser.parse_known_args()\n"
        "    vol_node = slicer.util.loadVolume(args.input)\n"
        "    if vol_node is None:\n"
        "        return 2\n"
        "    logic = SegmentationLogic()\n"
        "    errors = []\n"
        "    logic.errorOccurred.connect(errors.append)\n"
        "    param = Parameter(\n"
        "        folds='0',\n"
        "        modelPath=Path(args.model_dir) if args.model_dir else Path(),\n"
        "        device=args.device,\n"
        "    )\n"
        "    logic.setParameter(param)\n"
        "    logic.startSegmentation(vol_node)\n"
        "    logic.waitForSegmentationFinished()\n"
        "    slicer.app.processEvents()\n"
        "    if errors:\n"
        "        sys.stderr.write('; '.join(str(e) for e in errors) + '\\n')\n"
        "        return 1\n"
        "    seg_node = logic.loadSegmentation()\n"
        "    label_node = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLLabelMapVolumeNode')\n"
        "    seg_ids = seg_node.GetSegmentation().GetSegmentIDs()\n"
        "    slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(\n"
        "        seg_node, seg_ids, label_node, vol_node,\n"
        "        slicer.vtkSegmentation.EXTENT_REFERENCE_GEOMETRY,\n"
        "    )\n"
        "    out_path = Path(args.output) / 'volume.nii.gz'\n"
        "    ok = slicer.util.saveNode(label_node, str(out_path))\n"
        "    return 0 if ok else 3\n\n"
        "sys.exit(main())\n"
    )


def _locate_nifti_output(out_dir: Path) -> Path:
    preferred = [out_dir / "volume.nii.gz", out_dir / "volume.nii"]
    for cand in preferred:
        if cand.is_file():
            return cand
    matches = sorted(
        p for p in out_dir.iterdir()
        if p.is_file() and (p.name.endswith(".nii.gz") or p.name.endswith(".nii"))
    )
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SegmentationError("Segmentation subprocess finished without producing a NIfTI output file.")
    raise SegmentationError(
        f"Ambiguous segmentation output: expected 1 NIfTI file, found {len(matches)}"
    )


def _cleanup_temp_dir(tmp_root: Path) -> None:
    """Remove temporary workspace cleanly across Python 3.9+ and Windows file locks."""
    for attempt in range(4):
        try:
            if tmp_root.exists():
                shutil.rmtree(tmp_root)
            return
        except OSError:
            if attempt < 3:
                time.sleep(0.1)
    shutil.rmtree(tmp_root, ignore_errors=True)


def _run_subprocess_backend(
    vol: Volume,
    resolved_device: str,
    config: SegRunnerConfig,
    cancel_requested: Callable[[], bool] | None = None,
    *,
    not_on_device: bool = False,
    progress_emitter: _ProgressEmitter | None = None,
) -> tuple[np.ndarray, list[str], bool]:
    """Run ``nnunet_cli`` or ``slicer_headless`` via managed ``Popen(..., shell=False)``."""
    tmp_path = Path(tempfile.mkdtemp(prefix="ivn_seg_"))
    try:
        in_dir = tmp_path / "input"
        out_dir = tmp_path / "output"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        in_file = in_dir / "volume_0000.nii.gz"
        _write_nifti1_gz(vol, in_file)

        script_path: Path | None = None
        if config.backend == "slicer_headless":
            if config.slicer_script_path is not None:
                script_path = Path(config.slicer_script_path)
            else:
                script_path = tmp_path / "_run_dentalsegmentator.py"
                script_path.write_text(_render_slicer_headless_script(), encoding="utf-8")
            cmd = build_command(
                config,
                in_file,
                out_dir,
                resolved_device,
                script_path=script_path,
            )
        else:
            cmd = build_command(
                config,
                in_dir,
                out_dir,
                resolved_device,
                not_on_device=not_on_device,
            )

        env = build_subprocess_env(config, resolved_device)
        validate_windows_batch_command(cmd)
        sanitized_cmd = _sanitize_command_for_metadata(cmd)
        internal_cpu_flag = [False]

        returncode, stdout_text, stderr_text = _run_managed_subprocess(
            cmd,
            env,
            timeout_seconds=config.timeout_seconds,
            exe_label=sanitized_cmd[0],
            cancel_requested=cancel_requested,
            progress_emitter=progress_emitter,
            internal_cpu_results_flag=internal_cpu_flag,
        )

        check_cancelled(cancel_requested)
        if not internal_cpu_flag[0]:
            phrase_low = NNUNET_INTERNAL_CPU_RESULTS_PHRASE.lower()
            if phrase_low in stdout_text.lower() or phrase_low in stderr_text.lower():
                internal_cpu_flag[0] = True
        if returncode != 0:
            diag_parts = [part for part in (stderr_text, stdout_text) if part and part.strip()]
            combined_diag = "\n".join(diag_parts)
            detail_source = stderr_text.strip() or stdout_text.strip()
            detail = sanitize_diagnostic_text(detail_source, keep_tail=True)
            err_cls = _failure_type(combined_diag)
            if err_cls is SegmentationHostOutOfMemory:
                raise err_cls(f"{HOST_OOM_MESSAGE_VI} (exit code {returncode})")
            raise err_cls(
                f"Segmentation subprocess ({sanitized_cmd[0]}) failed with exit code "
                f"{returncode}: {detail}"
            )

        out_nifti = _locate_nifti_output(out_dir)
        raw, out_affine_lps = _read_nifti1_labelmap(out_nifti)
        try:
            # NIfTI-1 stores sform/qform in float32; 1e-4 mm tolerance absorbs float32
            # header rounding while strictly blocking sub-voxel / rotation / flip drift.
            assert_affine_matches(
                out_affine_lps,
                vol.affine,
                name="subprocess_segmentation",
                atol=1e-4,
            )
        except GeometryError as exc:
            raise SegmentationError(
                f"Subprocess segmentation affine does not match input Volume: {exc}"
            ) from exc

        return raw, sanitized_cmd, bool(internal_cpu_flag[0])
    finally:
        _cleanup_temp_dir(tmp_path)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_array_le(arr: np.ndarray) -> str:
    le_dtype = arr.dtype.newbyteorder("<")
    hasher = hashlib.sha256()
    for k in range(arr.shape[0]):
        hasher.update(np.ascontiguousarray(arr[k], dtype=le_dtype).tobytes(order="C"))
    return hasher.hexdigest()


def _parse_strict_cache_meta_json(meta_text: str) -> dict[str, Any]:
    def _reject_const(_tok: str) -> None:
        raise SegmentationError("Corrupt segmentation cache metadata: NaN/Infinity forbidden")

    def _strict_float(tok: str) -> float:
        try:
            val = float(tok)
        except (ValueError, OverflowError):
            raise SegmentationError("Corrupt segmentation cache metadata: invalid float") from None
        if not math.isfinite(val):
            raise SegmentationError("Corrupt segmentation cache metadata: non-finite float")
        return val

    def _strict_int(tok: str) -> int:
        digits = tok.lstrip("+-")
        if len(digits) > 101:
            raise SegmentationError("Corrupt segmentation cache metadata: oversized integer")
        val = int(tok)
        if abs(val) > 10**100:
            raise SegmentationError("Corrupt segmentation cache metadata: oversized integer")
        return val

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if type(k) is not str or k in out:
                raise SegmentationError("Corrupt segmentation cache metadata: duplicate JSON key")
            out[k] = v
        return out

    obj = json.loads(
        meta_text,
        parse_constant=_reject_const,
        parse_float=_strict_float,
        parse_int=_strict_int,
        object_pairs_hook=_no_dup_pairs,
    )
    if not isinstance(obj, dict):
        raise SegmentationError("Corrupt segmentation cache metadata: JSON root must be an object.")
    return obj


def _load_from_cache(
    vol: Volume,
    config: SegRunnerConfig,
    input_sha256: str,
    resolved_device: str,
    start_time: float,
    *,
    legacy: bool = False,
) -> SegmentationResult | None:
    cache_dir_path = Path(config.cache_dir)
    if _is_existing_symlink_or_junction(cache_dir_path) or _path_chain_has_symlink(cache_dir_path):
        raise SegmentationError("Refusing to read segmentation cache through a symlink or junction")
    using_pre_revision_key = False
    if legacy:
        # Only the explicit demo loader may fall back to the pre-revision key when no v2 entry exists.
        content = _volume_content_hash(vol, model_version=config.model_version)
        if input_sha256 != _cache_digest("lookup", content):
            raise SegmentationError("Legacy cache volume fingerprint mismatch.")
        cur_npz = cache_dir_path / f"{input_sha256}.npz"
        cur_meta = cache_dir_path / f"{input_sha256}.meta.json"
        if _is_existing_symlink_or_junction(cur_npz) or _is_existing_symlink_or_junction(cur_meta):
            raise SegmentationError("Refusing to read symlinked segmentation cache target")
        if not cur_npz.exists() and not cur_meta.exists():
            input_sha256 = content
            using_pre_revision_key = True
    npz_path = cache_dir_path / f"{input_sha256}.npz"
    meta_path = cache_dir_path / f"{input_sha256}.meta.json"
    if _is_existing_symlink_or_junction(npz_path) or _is_existing_symlink_or_junction(meta_path):
        raise SegmentationError("Refusing to read symlinked segmentation cache target")
    npz_exists = npz_path.exists()
    meta_exists = meta_path.exists()

    if not npz_exists and not meta_exists:
        return None
    if not npz_exists or not meta_exists:
        raise SegmentationError(
            f"Incomplete segmentation cache for hash {input_sha256[:12]}: "
            f"npz_exists={npz_exists}, meta_exists={meta_exists} (fail closed)."
        )
    if not npz_path.is_file() or not meta_path.is_file():
        raise SegmentationError(
            f"Corrupt segmentation cache entry for hash {input_sha256[:12]}: expected regular files."
        )

    try:
        meta_text = meta_path.read_text(encoding="utf-8")
        meta = _parse_strict_cache_meta_json(meta_text)
    except SegmentationError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise SegmentationError(f"Corrupt segmentation cache metadata: {exc}") from exc
    cached_schema = meta.get("schema_version")
    if type(cached_schema) is not str:
        raise SegmentationError("Cache schema_version must be a string.")
    if using_pre_revision_key and cached_schema not in _LEGACY_CACHE_SCHEMA_VERSIONS:
        raise SegmentationError("Unsupported legacy cache schema_version.")
    if cached_schema != CACHE_SCHEMA_VERSION:
        if using_pre_revision_key and cached_schema in _LEGACY_CACHE_SCHEMA_VERSIONS:
            pass
        elif not legacy and cached_schema in _LEGACY_CACHE_SCHEMA_VERSIONS:
            # Invalidate pre-fix seg_runner.v1 entries (potentially decoded with shifted vox_offset < 352)
            # on upgrade so run_segmentation recomputes cleanly, while still failing closed on tampered metadata.
            if meta.get("input_sha256") != input_sha256:
                raise SegmentationError("Cache metadata input_sha256 mismatch.")
            if "series_sha256" in meta and meta.get("series_sha256") != _series_hash(vol):
                raise SegmentationError("Cache volume series mismatch")
            if meta.get("review_status") != REVIEW_STATUS_DRAFT_AI:
                raise SegmentationError(
                    f"Cache metadata review_status must be 'draft_ai', got {meta.get('review_status')!r}"
                )
            return None
        else:
            raise SegmentationError("Unsupported cache schema_version.")
    if meta.get("input_sha256") != input_sha256:
        raise SegmentationError("Cache metadata input_sha256 mismatch.")
    if ("series_sha256" in meta or not legacy) and meta.get("series_sha256") != _series_hash(vol):
        raise SegmentationError("Cache volume series mismatch")
    if meta.get("model_version") != config.model_version:
        raise SegmentationError(
            f"Cache metadata model_version mismatch: "
            f"cached={meta.get('model_version')!r}, requested={config.model_version!r}"
        )
    if meta.get("review_status") != REVIEW_STATUS_DRAFT_AI:
        raise SegmentationError(
            f"Cache metadata review_status must be 'draft_ai', got {meta.get('review_status')!r}"
        )
    if meta.get("shape_kji") != list(vol.data.shape):
        raise SegmentationError(
            f"Cache metadata shape_kji {meta.get('shape_kji')!r} does not match "
            f"volume shape {list(vol.data.shape)}"
        )

    # R-AI2-4: Verify inference_profile digest without altering _volume_content_hash.
    # Profile mismatch counts as a cache miss; legacy entries with no profile are treated as nominal.
    expected_profile = compute_inference_profile(config)
    expected_profile_digest = compute_inference_profile_digest(expected_profile)
    has_profile = "inference_profile" in meta
    has_profile_digest = "inference_profile_digest" in meta
    if has_profile or has_profile_digest:
        cached_digest = meta.get("inference_profile_digest")
        cached_profile = meta.get("inference_profile")
        if has_profile:
            if not isinstance(cached_profile, dict):
                return None
            try:
                recomputed_digest = compute_inference_profile_digest(cached_profile)
            except SegmentationError:
                return None
            if has_profile_digest and cached_digest != recomputed_digest:
                return None
            if recomputed_digest != expected_profile_digest:
                return None
        elif cached_digest != expected_profile_digest:
            return None
    else:
        nominal_digest = compute_inference_profile_digest(_nominal_inference_profile(config))
        if expected_profile_digest != nominal_digest:
            return None

    expected_npz_sha = meta.get("npz_sha256")
    expected_raw_sha = meta.get("raw_labels_sha256")
    if not isinstance(expected_npz_sha, str) or not isinstance(expected_raw_sha, str):
        raise SegmentationError("Cache metadata missing required SHA-256 integrity fields.")
    if not using_pre_revision_key and meta.get("decoder_revision") != _NIFTI_DECODER_REVISION:
        raise SegmentationError("Cache decoder revision mismatch.")

    try:
        payload = npz_path.read_bytes()
        actual_npz_sha = _sha256_bytes(payload)
    except OSError as exc:
        raise SegmentationError(f"Failed to read cached npz file: {exc}") from exc
    if actual_npz_sha != expected_npz_sha:
        raise SegmentationError(
            "Corrupt segmentation cache: .npz SHA-256 checksum mismatch."
        )

    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if "raw_labels" not in archive.files or "affine" not in archive.files:
                raise SegmentationError(
                    "Corrupt segmentation cache: .npz missing 'raw_labels' or 'affine'."
                )
            cached_raw = np.array(archive["raw_labels"], copy=True)
            cached_affine = np.array(archive["affine"], copy=True)
            cached_decoder_rev = (
                np.array(archive["decoder_revision"], copy=True)
                if "decoder_revision" in archive.files
                else None
            )
    except SegmentationError:
        raise
    except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
        raise SegmentationError(f"Corrupt segmentation cache .npz archive: {exc}") from exc

    if cached_raw.ndim != 3:
        raise SegmentationError(
            f"Corrupt cached raw_labels: expected 3D array, got shape {cached_raw.shape}"
        )
    if _sha256_array_le(cached_raw) != expected_raw_sha:
        raise SegmentationError(
            "Corrupt segmentation cache: decoded raw_labels SHA-256 mismatch."
        )

    if (
        cached_affine.shape != (4, 4)
        or cached_affine.dtype == np.dtype(bool)
        or not bool(np.all(np.isfinite(cached_affine)))
    ):
        raise SegmentationError("Corrupt segmentation cache: non-finite or malformed affine in .npz")

    try:
        assert_affine_matches(cached_affine, vol.affine, name="cached_segmentation")
    except GeometryError as exc:
        raise SegmentationError(f"Cached segmentation affine mismatch: {exc}") from exc

    if not using_pre_revision_key:
        if (
            cached_decoder_rev is None
            or cached_decoder_rev.dtype != np.uint8
            or cached_decoder_rev.ndim != 1
            or cached_decoder_rev.tobytes() != _NIFTI_DECODER_REVISION.encode("ascii")
        ):
            raise SegmentationError("Corrupt segmentation cache: .npz decoder_revision mismatch.")
        if meta.get("cache_sha256") != _cache_digest(
            "integrity", input_sha256, actual_npz_sha, expected_raw_sha
        ):
            raise SegmentationError("Corrupt segmentation cache: decoder-bound checksum mismatch.")

    validated_raw, present_ids = _validate_raw_labels(cached_raw, vol)
    labels, label_ids = _build_label_maps(validated_raw, present_ids, vol)

    cached_label_ids = meta.get("label_ids")
    expected_label_ids_json = {str(lid): name for lid, name in label_ids.items()}
    if cached_label_ids != expected_label_ids_json:
        raise SegmentationError(
            "Corrupt segmentation cache: metadata label_ids does not match cached mask labels."
        )

    result_metadata = dict(meta)
    result_metadata["review_status"] = REVIEW_STATUS_DRAFT_AI
    result_metadata["loaded_from_cache"] = True
    result_metadata["cache_hit_device"] = resolved_device

    device_used = meta.get("device_used")
    if not isinstance(device_used, str) or device_used not in RESOLVED_DEVICES:
        raise SegmentationError(f"Corrupt cache metadata device_used: {device_used!r}")

    elapsed = max(0.0, time.perf_counter() - start_time)
    return SegmentationResult(
        labels=labels,
        label_ids=label_ids,
        model_version=config.model_version,
        device_used=device_used,
        input_sha256=input_sha256,
        from_cache=True,
        runtime_seconds=elapsed,
        metadata=result_metadata,
    )


def _write_cache_atomic(
    cache_dir: Path,
    input_sha256: str,
    raw_labels: np.ndarray,
    affine: np.ndarray,
    metadata: dict[str, Any],
    cancel_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Atomically persist ``<sha256>.npz`` and ``<sha256>.meta.json`` via tmp + ``os.replace``."""
    cache_dir = Path(_normalize_path(cache_dir, "cache_dir", allow_pure=False))
    if _is_existing_symlink_or_junction(cache_dir) or _path_chain_has_symlink(cache_dir):
        raise SegmentationError("Refusing to write segmentation cache through a symlink or junction")
    if cache_dir.exists() and not cache_dir.is_dir():
        raise SegmentationError("cache_dir must be a directory")
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SegmentationError(f"Failed to create cache directory: {type(exc).__name__}") from exc
    if _is_existing_symlink_or_junction(cache_dir) or _path_chain_has_symlink(cache_dir):
        raise SegmentationError("Refusing to write segmentation cache through a symlink or junction")

    npz_path = cache_dir / f"{input_sha256}.npz"
    meta_path = cache_dir / f"{input_sha256}.meta.json"
    if _is_existing_symlink_or_junction(npz_path) or _is_existing_symlink_or_junction(meta_path):
        raise SegmentationError("Refusing to overwrite symlinked segmentation cache target")
    if (npz_path.exists() and npz_path.is_dir()) or (meta_path.exists() and meta_path.is_dir()):
        raise SegmentationError("Segmentation cache target must not be a directory")
    nonce = uuid.uuid4().hex
    tmp_npz = cache_dir / f".{input_sha256[:16]}.{nonce}.npz.tmp"
    tmp_meta = cache_dir / f".{input_sha256[:16]}.{nonce}.meta.json.tmp"
    bak_npz: Path | None = None
    npz_replaced = False

    raw_u8 = np.ascontiguousarray(raw_labels, dtype=np.uint8)
    affine_f64 = np.array(affine, dtype=np.dtype("<f8"), copy=True, order="C")
    if affine_f64.shape != (4, 4) or not bool(np.all(np.isfinite(affine_f64))):
        raise SegmentationError("Segmentation cache affine must be a finite 4x4 matrix")

    is_current_schema = metadata.get("schema_version") == CACHE_SCHEMA_VERSION
    try:
        with tmp_npz.open("wb") as fh:
            if is_current_schema:
                np.savez_compressed(
                    fh,
                    raw_labels=raw_u8,
                    affine=affine_f64,
                    decoder_revision=np.frombuffer(_NIFTI_DECODER_REVISION.encode("ascii"), dtype=np.uint8),
                )
            else:
                np.savez_compressed(fh, raw_labels=raw_u8, affine=affine_f64)
            fh.flush()
            os.fsync(fh.fileno())
        npz_sha256 = _sha256_bytes(tmp_npz.read_bytes())

        full_meta = dict(metadata)
        full_meta["npz_sha256"] = npz_sha256
        full_meta["raw_labels_sha256"] = _sha256_array_le(raw_u8)
        if is_current_schema:
            full_meta["decoder_revision"] = _NIFTI_DECODER_REVISION
            full_meta["cache_sha256"] = _cache_digest(
                "integrity", input_sha256, npz_sha256, full_meta["raw_labels_sha256"]
            )
        full_meta["review_status"] = REVIEW_STATUS_DRAFT_AI

        try:
            meta_json = (
                json.dumps(
                    full_meta,
                    indent=2,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )
        except (TypeError, ValueError) as exc:
            raise SegmentationError(
                f"Segmentation cache metadata contains non-finite or non-serializable value: {exc}"
            ) from exc
        with tmp_meta.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(meta_json)
            fh.flush()
            os.fsync(fh.fileno())

        check_cancelled(cancel_requested)
        if _is_existing_symlink_or_junction(npz_path) or _is_existing_symlink_or_junction(meta_path):
            raise SegmentationError("Refusing to overwrite symlinked segmentation cache target")
        if npz_path.is_file():
            bak_cand = cache_dir / f".{input_sha256[:16]}.{nonce}.npz.bak"
            shutil.copy2(npz_path, bak_cand)
            bak_npz = bak_cand
        atomic_replace_with_retry(tmp_npz, npz_path)
        npz_replaced = True
        if _is_existing_symlink_or_junction(meta_path):
            raise SegmentationError("Refusing to overwrite symlinked segmentation cache target")
        atomic_replace_with_retry(tmp_meta, meta_path)
    except BaseException as exc:
        if npz_replaced:
            try:
                if bak_npz is not None and bak_npz.is_file():
                    atomic_replace_with_retry(bak_npz, npz_path)
                else:
                    npz_path.unlink(missing_ok=True)
            except OSError:
                pass
        if isinstance(exc, OSError):
            raise SegmentationError(
                f"Failed to write segmentation cache atomically: {type(exc).__name__}"
            ) from exc
        raise
    finally:
        for leftover in (tmp_npz, tmp_meta, bak_npz):
            if leftover is None:
                continue
            try:
                if leftover.exists():
                    leftover.unlink()
            except OSError:
                pass
    return full_meta


def _run_segmentation_core(
    vol: Volume,
    config: SegRunnerConfig,
    *,
    runner_fn: Callable[[Volume, str, SegRunnerConfig], Any] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
    cuda_available: bool | Callable[[], bool] | None = None,
    mps_available: bool | Callable[[], bool] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> SegmentationResult:
    """Run DentalSegmentator segmentation on ``vol`` with deterministic disk cache.

    Args:
        vol: Input CBCT ``Volume`` in ``CBCT_LPS`` (mm).
        config: Validated ``SegRunnerConfig``.
        runner_fn: Optional injectable callable ``(vol, resolved_device, config) -> np.ndarray``
            (or ``(raw_array, output_affine)``) for unit testing without Slicer/GPU.
        cuda_available: Optional override for CUDA availability detection.
        mps_available: Optional override for MPS availability detection.
        progress_cb: Optional callback receiving sanitized
            ``{"stage": <enum>, "pct": int 0..100 | None, "elapsed_s": float}`` events at <= 4 Hz.

    Returns:
        ``SegmentationResult`` with every present anatomical label wrapped in
        ``ivn.geom.grid.LabelMap`` matching ``vol.affine`` and ``review_status="draft_ai"``.

    Raises:
        SegmentationError: Fail closed on any invalid input, unavailable requested device,
            corrupt/mismatched cache, runner failure, subprocess failure/timeout, or invalid
            output geometry/labels.
    """
    start_time = time.perf_counter()
    emitter = _ProgressEmitter(progress_cb, start_monotonic=time.monotonic())

    if not isinstance(config, SegRunnerConfig):
        raise SegmentationError(f"Expected SegRunnerConfig, got {type(config).__name__}")
    check_cancelled(cancel_requested)
    validated_affine = _validate_volume(vol)
    series_hash = _series_hash(vol)

    resolved_device = resolve_device(
        config.device,
        cuda_available=cuda_available,
        mps_available=mps_available,
        allow_mps_auto=config.allow_mps_in_auto,
        executable_path=config.executable_path if config.backend == "nnunet_cli" else None,
    )

    # Semantic cache key excludes device/OS/hostname so CPU & CUDA caches are deterministic.
    # Inference profile digest is stored and checked separately inside cache metadata (R-AI2-4).
    input_sha256 = compute_volume_hash(vol, model_version=config.model_version)
    inference_profile = compute_inference_profile(config)
    inference_profile_digest = compute_inference_profile_digest(inference_profile)

    def check_session() -> None:
        check_cancelled(cancel_requested)
        if (_series_hash(vol) != series_hash
                or compute_volume_hash(vol, model_version=config.model_version) != input_sha256):
            raise SegmentationError("Volume changed during segmentation")

    check_cancelled(cancel_requested)
    cached = _load_from_cache(vol, config, input_sha256, resolved_device, start_time)
    if cached is not None:
        check_session()
        return cached

    def _run_once(target_device: str, *, not_on_device: bool) -> tuple[Any, list[str], bool]:
        check_cancelled(cancel_requested)
        attempt_cfg = config
        if not_on_device and config.backend == "nnunet_cli" and "--not_on_device" not in config.extra_args:
            attempt_cfg = replace(config, extra_args=config.extra_args + ("--not_on_device",))
        if runner_fn is not None:
            if not callable(runner_fn):
                raise SegmentationError(f"runner_fn must be callable, got {type(runner_fn).__name__}")
            try:
                runner_out = runner_fn(vol, target_device, attempt_cfg)
                check_cancelled(cancel_requested)
            except SegmentationError:
                raise
            except CancelledError as exc:
                raise SegmentationCancelled("Segmentation cancelled") from exc
            except Exception as exc:
                check_cancelled(cancel_requested)
                error = (
                    SegmentationHostOutOfMemory
                    if isinstance(exc, MemoryError)
                    else _failure_type(str(exc))
                )
                if error is SegmentationHostOutOfMemory:
                    raise error(
                        f"{HOST_OOM_MESSAGE_VI} ({sanitize_diagnostic_text(str(exc))})"
                    ) from exc
                raise error(
                    f"Injected segmentation runner failed: {sanitize_diagnostic_text(str(exc))}"
                ) from exc

            if isinstance(runner_out, tuple) and len(runner_out) == 2:
                raw_inner, out_affine = runner_out
                try:
                    assert_affine_matches(out_affine, validated_affine, name="runner_output")
                except GeometryError as exc:
                    raise SegmentationError(
                        f"Runner output affine does not match input Volume: {exc}"
                    ) from exc
            else:
                raw_inner = runner_out
            return raw_inner, ["<injected_runner_fn>"], False
        return _run_subprocess_backend(
            vol,
            target_device,
            attempt_cfg,
            cancel_requested,
            not_on_device=not_on_device,
            progress_emitter=emitter,
        )

    # R-AI2-2 / R-AI2-3: Deterministic max-3-attempt CUDA OOM ladder.
    # Host RAM OOM (SegmentationHostOutOfMemory) NEVER retries.
    # step_size is NEVER mutated across rungs.
    device_used = resolved_device
    cuda_oom_fallback = False
    ladder_stage_reached = 0
    nnunet_internal_results_on_cpu = False
    current_not_on_device = False
    emitter.emit("preprocess", None, force=False)

    while True:
        check_cancelled(cancel_requested)
        try:
            raw_obj, sanitized_cmd, internal_cpu = _run_once(
                device_used, not_on_device=current_not_on_device
            )
            nnunet_internal_results_on_cpu = bool(internal_cpu)
            break
        except SegmentationCudaOutOfMemory:
            if (
                device_used == "cuda"
                and ladder_stage_reached == 0
                and config.backend == "nnunet_cli"
                and "--not_on_device" not in config.extra_args
            ):
                check_cancelled(cancel_requested)
                ladder_stage_reached = 1
                current_not_on_device = True
                emitter.emit("retry_not_on_device", None, force=True)
                continue
            if config.device == "auto" and device_used == "cuda" and ladder_stage_reached <= 1:
                check_cancelled(cancel_requested)
                ladder_stage_reached = 2
                current_not_on_device = False
                cuda_oom_fallback = True
                device_used = "cpu"
                emitter.emit("retry_cpu", None, force=True)
                continue
            raise

    check_session()

    validated_raw, present_ids = _validate_raw_labels(raw_obj, vol)
    labels, label_ids = _build_label_maps(validated_raw, present_ids, vol)

    warnings_list = [SINUS_NOT_SEGMENTED_WARNING]
    if ladder_stage_reached == 1 and not cuda_oom_fallback:
        warnings_list.append("CUDA out of memory; retried with --not_on_device (results arrays on CPU).")
    if cuda_oom_fallback:
        warnings_list.append("CUDA out of memory; automatically retried on CPU.")
    if nnunet_internal_results_on_cpu:
        warnings_list.append("nnU-Net moved prediction results arrays to CPU internally due to low VRAM.")

    metadata: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "review_status": REVIEW_STATUS_DRAFT_AI,
        "backend": config.backend,
        "model_version": config.model_version,
        "device_requested": config.device,
        "device_used": device_used,
        "cuda_oom_fallback": cuda_oom_fallback,
        "ladder_stage_reached": ladder_stage_reached,
        "nnunet_internal_results_on_cpu": nnunet_internal_results_on_cpu,
        "inference_profile": inference_profile,
        "inference_profile_digest": inference_profile_digest,
        "input_sha256": input_sha256,
        "series_sha256": series_hash,
        "shape_kji": [int(d) for d in vol.data.shape],
        "label_ids": {str(lid): name for lid, name in label_ids.items()},
        "present_label_ids": list(present_ids),
        "missing_labels": [
            name for lid, name in sorted(DENTAL_SEGMENTATOR_LABELS.items())
            if lid not in present_ids
        ],
        "voxel_counts": {name: int(np.count_nonzero(lm.data)) for name, lm in labels.items()},
        "command": sanitized_cmd,
        "warnings": warnings_list,
        "sinus_segmented": False,
        "island_filtered_labels": [],
        "island_filter_excluded_labels": sorted(ISLAND_FILTER_EXCLUDED_LABELS),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    persisted_meta = _write_cache_atomic(
        config.cache_dir,
        input_sha256,
        validated_raw,
        validated_affine,
        metadata,
        cancel_requested,
    )

    elapsed = max(0.0, time.perf_counter() - start_time)
    result_metadata = dict(persisted_meta)
    result_metadata["loaded_from_cache"] = False
    return SegmentationResult(
        labels=labels,
        label_ids=label_ids,
        model_version=config.model_version,
        device_used=device_used,
        input_sha256=input_sha256,
        from_cache=False,
        runtime_seconds=elapsed,
        metadata=result_metadata,
    )


def apply_island_filter(
    result: SegmentationResult,
    *,
    min_volume_mm3: float,
    connectivity: int = 26,
) -> SegmentationResult:
    """Opt-in: bỏ đảo nhỏ (< ``min_volume_mm3``) cho mọi nhãn TRỪ ``ISLAND_FILTER_EXCLUDED_LABELS``.

    Ngưỡng do người gọi cấp (Slicer dùng 60 mm3 nhưng đó chỉ là tham chiếu, chưa hiệu chỉnh).
    Trả ``SegmentationResult`` mới: ``island_filtered_labels`` ghi đúng các nhãn đã lọc,
    ``island_filter_reports`` ghi báo cáo từng nhãn, ``review_status`` vẫn ``draft_ai``.
    Cache (mask thô) không bị đụng.
    """
    if not isinstance(result, SegmentationResult):
        raise SegmentationError(f"Expected SegmentationResult, got {type(result).__name__}")
    min_vol = _coerce_finite_float(min_volume_mm3, "min_volume_mm3")
    if min_vol <= 0.0:
        raise SegmentationError("min_volume_mm3 must be > 0")
    if isinstance(connectivity, (bool, np.bool_)) or not isinstance(connectivity, (int, np.integer)):
        raise SegmentationError("connectivity must be 6, 18, or 26 (not bool)")
    conn = int(connectivity)
    if conn not in (6, 18, 26):
        raise SegmentationError(f"connectivity must be 6, 18, or 26, got {conn}")
    new_labels: dict[str, LabelMap] = {}
    reports: dict[str, Any] = {}
    filtered: list[str] = []
    new_warnings: list[str] = []
    # Fail closed: bảng nhãn phải nhất quán với bảng DentalSegmentator và phủ mọi nhãn.
    ids_by_name: dict[str, int] = {}
    for lid, nm in result.label_ids.items():
        if lid in DENTAL_SEGMENTATOR_LABELS and DENTAL_SEGMENTATOR_LABELS[lid] != nm:
            raise SegmentationError(
                f"label_ids mâu thuẫn: id {lid} = {nm!r}, bảng chuẩn = {DENTAL_SEGMENTATOR_LABELS[lid]!r}"
            )
        ids_by_name[nm] = lid
    for name in result.labels:
        if name not in ids_by_name:
            raise SegmentationError(f"Nhãn {name!r} không có trong label_ids; không thể xác định an toàn (fail closed).")
    for name, lm in result.labels.items():
        hazard = _is_hazard_label_name(name) or ids_by_name[name] in ISLAND_FILTER_EXCLUDED_LABELS
        if hazard:
            new_labels[name] = lm
            continue
        try:
            new_lm, rep = filter_islands(
                lm, name, structure_role="support", min_volume_mm3=min_vol, connectivity=conn
            )
        except (SegPostError, GeometryError) as exc:
            raise SegmentationError(f"Island filter failed for {name!r}: {exc}") from exc
        new_labels[name] = new_lm
        reports[name] = rep.to_dict()
        filtered.append(name)
        if rep.removed_voxels:
            new_warnings.extend(rep.warnings)
    meta = dict(result.metadata)
    meta["island_filtered_labels"] = sorted(filtered)
    meta["warnings"] = list(meta.get("warnings", [])) + new_warnings
    meta["island_filter_reports"] = reports
    meta["island_filter_params"] = {"min_volume_mm3": min_vol, "connectivity": conn}
    meta["voxel_counts"] = {n: int(np.count_nonzero(l.data)) for n, l in new_labels.items()}
    meta["review_status"] = REVIEW_STATUS_DRAFT_AI
    return SegmentationResult(
        labels=new_labels, label_ids=dict(result.label_ids), model_version=result.model_version,
        device_used=result.device_used, input_sha256=result.input_sha256,
        from_cache=result.from_cache, runtime_seconds=result.runtime_seconds, metadata=meta,
    )


def run_segmentation(
    vol: Volume,
    config: SegRunnerConfig,
    *,
    runner_fn: Callable[[Volume, str, SegRunnerConfig], Any] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
    cuda_available: bool | Callable[[], bool] | None = None,
    mps_available: bool | Callable[[], bool] | None = None,
    island_filter_min_volume_mm3: float | None = None,
    island_filter_connectivity: int = 26,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> SegmentationResult:
    """Cooperative cancellation at cache, inference and publication boundaries."""
    try:
        res = _run_segmentation_core(
            vol,
            config,
            runner_fn=runner_fn,
            cancel_requested=cancel_requested,
            cuda_available=cuda_available,
            mps_available=mps_available,
            progress_cb=progress_cb,
        )
        check_cancelled(cancel_requested)
        if island_filter_min_volume_mm3 is not None:
            res = apply_island_filter(
                res, min_volume_mm3=island_filter_min_volume_mm3, connectivity=island_filter_connectivity,
            )
            check_cancelled(cancel_requested)
        return res
    except MemoryError as exc:
        raise SegmentationHostOutOfMemory(HOST_OOM_MESSAGE_VI) from exc
