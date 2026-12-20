"""#222 DOCTOR-QA-E2E-AND-CARBON-VISION: Layer 1 real 3D Slicer Qt click-through harvester.

Dual-entry CLI (Host Supervisor / In-Slicer Qt GUI Worker / Headless --dry-run):
- Spawns an isolated 3D Slicer 5.8 process (--no-splash --no-main-window --disable-settings)
  hosting ChairsideWindow (DIBIX Studio, 1440x900, Qt.WA_ShowWithoutActivating).
- Runs Persona A (real_lower + real_upper, all 9 wired QC panels), Persona B (real_lower
  fail-closed audit/consultation safety), and Persona C (real_lower invalidation, Undo/Redo,
  trimmed mode/step/Ortho storm, zero-leak Clear(0)).
- Captures at most 14 regular screenshots + 1 reserved emergency modal/error slot (cap 15),
  writes telemetry.json atomically after each block, audits visible strings with zero-echo
  PHI/DICOM/F06 guards, and generates vision_review_prompt.md for a disjoint Layer 2 reviewer.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib
import json
import logging
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import types
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_DIR = ROOT / "slicer" / "ImplantVN"
SCRIPTS_DIR = ROOT / "scripts"

SCHEMA_ID = "dibix.doctor_qa_telemetry.v1"
RUBRIC_REL_PATH = "docs/qa/DOCTOR_QA_RUBRIC.md"
GIT_SHA_ENV = "IVN_DOCTOR_QA_GIT_SHA"
_GIT_SHA_RE = re.compile(r"[0-9a-fA-F]{4,40}")
_LOGGER = logging.getLogger(__name__)

DEFAULT_CASES: Tuple[str, ...] = ("real_lower", "real_upper")
PHANTOM_CASES: Tuple[str, ...] = ("r46", "r16")

DEFAULT_STEP_TIMEOUT_S = 180
DEFAULT_TOTAL_TIMEOUT_S = 2400
DEFAULT_MAX_WIDTH_PX = 1440
HARD_MAX_WIDTH_PX = 1600
MIN_MAX_WIDTH_PX = 320

MAX_REGULAR_SCREENSHOTS = 14
EMERGENCY_SLOT_INDEX = 15
HARD_SCREENSHOT_CAP = 15
FREEZE_THRESHOLD_MS = 3000.0
VIEWPORT_NONBLACK_STDDEV_MIN = 2.0

VERBATIM_TIER_LINE = (
    "Verification tier: automated Qt click-through + AI vision inspection on "
    "internal demo bundles — NOT clinical validation, NOT doctor sign-off."
)
VERBATIM_REVIEWGRAPH_LINE = (
    "Scores are UX observations; they never change ReviewGraph state or approve any step."
)

# Exact static Vietnamese UI chrome labels verified in main_shell.py / pano_panel.py.
# Exact full-string match only (never substring match), preventing false positives on
# benign mode labels while keeping strict fail-closed PHI detection on any leaked text.
_BENIGN_STATIC_UI_EXACT_STRINGS = frozenset(
    {
        "Chế độ Tư vấn Bệnh nhân",
        "Chế độ Tư vấn Bệnh nhân (chỉ đọc, chỉ hiển thị dữ liệu đã duyệt).",
        "Pano · phải → trái bệnh nhân",
        "Chế độ Trải nghiệm không duyệt bước. Chuyển sang 'Kiểm định chặt' để rà soát và duyệt.",
        "Chỉ lưu tại máy. Kiểm tra đúng ca và chiều trái/phải.",
    }
)

_PROGRESS_HINTS: Tuple[str, ...] = (
    "Đang nạp ca",
    "Đang ghép tự động",
    "Đang dựng máng",
    "Đang đo vùng lẹm",
    "Đang làm rỗng IOS",
    "Đang đánh giá",
    "Đang tính",
    "Đang xử lý",
)

_TRACEBACK_MARKER = "Traceback (most recent call last):"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CUSTOM_RIM_MIN_RADIUS_MM = 5.0
_CUSTOM_RIM_MAX_RADIUS_MM = 8.0
_CUSTOM_RIM_TARGET_RADIUS_MM = 6.5
_CUSTOM_RIM_MIN_NORMAL_DOT = 0.5
_CUSTOM_RIM_MIN_POINTS = 4
_CUSTOM_RIM_SECTORS = 8


def _select_custom_rim_centroids_lps(
    vertices_lps: Any,
    faces: Any,
    pose: Any,
    *,
    min_radius_mm: float = _CUSTOM_RIM_MIN_RADIUS_MM,
    max_radius_mm: float = _CUSTOM_RIM_MAX_RADIUS_MM,
    min_normal_dot: float = _CUSTOM_RIM_MIN_NORMAL_DOT,
    min_points: int = _CUSTOM_RIM_MIN_POINTS,
) -> List[Tuple[float, float, float]]:
    """Select >=4 CCW IOS triangle centroids in r=[5, 8] mm with |n . (-up_lps)| >= 0.5."""
    import numpy as np

    verts = np.asarray(vertices_lps, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0:
        raise AssertionError("custom_rim_e2e: invalid IOS mesh shape")
    plat = np.asarray(getattr(pose, "platform_lps", None), dtype=np.float64).reshape(3)
    axis = np.asarray(getattr(pose, "axis_lps", None), dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(plat)) and np.all(np.isfinite(axis))):
        raise AssertionError("custom_rim_e2e: non-finite implant pose")
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 1e-12:
        raise AssertionError("custom_rim_e2e: degenerate implant axis")
    # Implant axis points coronally->apically, so up_lps points occlusally.
    axis_unit = axis / axis_norm
    up_lps = -axis_unit
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    raw_normals = np.cross(v1 - v0, v2 - v0)
    n_norms = np.linalg.norm(raw_normals, axis=1)
    valid = n_norms > 1e-12
    if not np.any(valid):
        raise AssertionError("custom_rim_e2e: degenerate IOS triangles")
    normals = raw_normals[valid] / n_norms[valid, None]
    centroids = (v0[valid] + v1[valid] + v2[valid]) / 3.0
    align_ok = np.abs(normals @ (-up_lps)) >= float(min_normal_dot)
    centroids = centroids[align_ok]
    if len(centroids) == 0:
        raise AssertionError("custom_rim_e2e: no occlusal IOS triangles passed normal filter")
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(up_lps[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, up_lps)) * up_lps
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(up_lps, e1)
    delta = centroids - plat
    x_proj = delta @ e1
    y_proj = delta @ e2
    radii = np.hypot(x_proj, y_proj)
    in_ring = (radii >= float(min_radius_mm)) & (radii <= float(max_radius_mm)) & np.all(np.isfinite(centroids), axis=1)
    cand_pts = centroids[in_ring]
    cand_r = radii[in_ring]
    cand_ang = np.arctan2(y_proj[in_ring], x_proj[in_ring])
    if len(cand_pts) < int(min_points):
        raise AssertionError(
            f"custom_rim_e2e: found only {len(cand_pts)} IOS centroids in [{min_radius_mm}, {max_radius_mm}] mm"
        )
    sector_best: Dict[int, Tuple[float, float, int]] = {}
    sector_width = (2.0 * math.pi) / float(_CUSTOM_RIM_SECTORS)
    for idx in range(len(cand_pts)):
        ang = float(cand_ang[idx])
        sec = int(((ang + math.pi) / sector_width)) % _CUSTOM_RIM_SECTORS
        score = abs(float(cand_r[idx]) - _CUSTOM_RIM_TARGET_RADIUS_MM)
        prev = sector_best.get(sec)
        if prev is None or score < prev[0]:
            sector_best[sec] = (score, ang, idx)
    if len(sector_best) >= int(min_points):
        chosen = sorted(((ang, idx) for _score, ang, idx in sector_best.values()), key=lambda item: item[0])
        selected_indices = [idx for _ang, idx in chosen]
    else:
        ranked = sorted(range(len(cand_pts)), key=lambda i: (float(cand_ang[i]), abs(float(cand_r[i]) - _CUSTOM_RIM_TARGET_RADIUS_MM)))
        selected_indices = ranked
    return [
        (float(cand_pts[i, 0]), float(cand_pts[i, 1]), float(cand_pts[i, 2]))
        for i in selected_indices
    ]


def _ensure_repo_paths() -> None:
    for entry in (str(ROOT), str(EXTENSION_DIR), str(SCRIPTS_DIR)):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def _import_launcher():
    _ensure_repo_paths()
    from ImplantVNLib.logic import launcher

    return launcher


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_git_sha(value: Any) -> Optional[str]:
    if type(value) is not str:
        return None
    sha = value.strip()
    if _GIT_SHA_RE.fullmatch(sha):
        return sha
    return None


def _git_short_sha(root: Path = ROOT) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        sha = _validate_git_sha(res.stdout or "")
        if res.returncode == 0 and sha is not None:
            return sha
    except (OSError, subprocess.SubprocessError) as exc:
        _LOGGER.debug("_git_short_sha skipped (%s)", type(exc).__name__)
    return "nogit"


def _resolve_runner_git_sha(root: Path = ROOT, env: Optional[Dict[str, str]] = None) -> str:
    local_sha = _git_short_sha(root)
    if local_sha != "nogit":
        return local_sha
    source_env = os.environ if env is None else env
    return _validate_git_sha(source_env.get(GIT_SHA_ENV)) or "nogit"


def _safe_run_id(out_dir: Path, git_sha: str) -> str:
    name = out_dir.name.strip()
    if name and re.fullmatch(r"[A-Za-z0-9._-]{1,80}", name):
        return name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{git_sha}"


def display_rel_path(path: Path, root: Path = ROOT) -> str:
    """Return a strictly repo-relative POSIX path with zero host path or $HOME echo."""
    try:
        rel = path.resolve().relative_to(root.resolve())
        return rel.as_posix()
    except (ValueError, OSError):
        safe_leaf = re.sub(r"[^A-Za-z0-9._-]", "_", path.name or "run")
        return f"outputs/doctor_qa/{safe_leaf}"


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError as cleanup_exc:
            _LOGGER.debug("atomic_write_text: temp cleanup skipped (%s)", type(cleanup_exc).__name__)
        raise


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(path, serialized)


# ---------------------------------------------------------------------------
# Pure-stdlib PNG IHDR parser & Retina downscale math (zero third-party deps)
# ---------------------------------------------------------------------------
def parse_png_ihdr(source: Any) -> Tuple[int, int]:
    """Read PNG (width, height) from bytes or Path using pure stdlib struct."""
    if isinstance(source, (bytes, bytearray)):
        header = bytes(source[:24])
    else:
        with Path(source).open("rb") as stream:
            header = stream.read(24)
    if len(header) < 24 or header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise ValueError("Invalid PNG IHDR header")
    width, height = struct.unpack(">II", header[16:24])
    if width <= 0 or height <= 0:
        raise ValueError("Invalid PNG dimensions")
    return int(width), int(height)


def compute_downscale_size(width: int, height: int, max_width: int = DEFAULT_MAX_WIDTH_PX) -> Tuple[int, int]:
    """Compute aspect-preserving target dimensions clamped to <= HARD_MAX_WIDTH_PX."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    cap = max(MIN_MAX_WIDTH_PX, min(int(max_width), HARD_MAX_WIDTH_PX))
    if width <= cap:
        return int(width), int(height)
    scaled_h = max(1, int(round(height * (cap / float(width)))))
    return int(cap), int(scaled_h)


# ---------------------------------------------------------------------------
# Screenshot manifest registry (14 regular + 1 emergency slot = hard cap 15)
# ---------------------------------------------------------------------------
class ScreenshotRegistry:
    """Enforces 14 regular + 1 reserved emergency screenshot cap (hard max 15)."""

    def __init__(self, max_width: int = DEFAULT_MAX_WIDTH_PX) -> None:
        self.max_width = max(MIN_MAX_WIDTH_PX, min(int(max_width), HARD_MAX_WIDTH_PX))
        self.entries: List[Dict[str, Any]] = []
        self._emergency_used = False

    def can_add(self, *, emergency: bool = False) -> bool:
        if len(self.entries) >= HARD_SCREENSHOT_CAP:
            return False
        if emergency:
            return not self._emergency_used
        regular_count = sum(1 for item in self.entries if not item.get("emergency", False))
        return regular_count < MAX_REGULAR_SCREENSHOTS

    def next_index(self, *, emergency: bool = False) -> int:
        if emergency:
            return EMERGENCY_SLOT_INDEX
        regular_count = sum(1 for item in self.entries if not item.get("emergency", False))
        return regular_count + 1

    def register(
        self,
        *,
        rel_file: str,
        persona: str,
        case_key: str,
        layout_key: str,
        width_px: int,
        height_px: int,
        size_bytes: int,
        vtk_viewport_nonblack: bool,
        emergency: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if not self.can_add(emergency=emergency):
            return None
        if width_px > self.max_width:
            raise ValueError(f"Screenshot width {width_px} exceeds cap {self.max_width}")
        idx = self.next_index(emergency=emergency)
        entry = {
            "index": idx,
            "file": rel_file,
            "persona": persona,
            "case_key": case_key,
            "layout_key": layout_key,
            "width_px": int(width_px),
            "height_px": int(height_px),
            "bytes": int(size_bytes),
            "vtk_viewport_nonblack": bool(vtk_viewport_nonblack),
            "emergency": bool(emergency),
        }
        if emergency:
            self._emergency_used = True
        self.entries.append(entry)
        return entry

    def any_degraded_viewport(self) -> bool:
        return any(
            (not item["vtk_viewport_nonblack"]) and item["case_key"] != "none"
            for item in self.entries
        )


# ---------------------------------------------------------------------------
# UI Freeze Detector (> 3000 ms unannounced stall)
# ---------------------------------------------------------------------------
@dataclass
class FreezeEvaluation:
    action_id: str
    persona: str
    case_key: str
    wall_elapsed_ms: float
    main_thread_sync_block_ms: float
    progress_indicator_visible: bool
    ui_freeze_alert: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_id": self.action_id,
            "persona": self.persona,
            "case_key": self.case_key,
            "wall_elapsed_ms": round(float(self.wall_elapsed_ms), 2),
            "main_thread_sync_block_ms": round(float(self.main_thread_sync_block_ms), 2),
            "progress_indicator_visible": bool(self.progress_indicator_visible),
            "ui_freeze_alert": bool(self.ui_freeze_alert),
        }


class FreezeDetector:
    """Detect synchronous or silent async UI stalls exceeding freeze_threshold_ms."""

    def __init__(self, threshold_ms: float = FREEZE_THRESHOLD_MS) -> None:
        self.threshold_ms = float(threshold_ms)
        self.timings: List[Dict[str, Any]] = []
        self.alerts: List[Dict[str, Any]] = []

    def record(
        self,
        *,
        action_id: str,
        persona: str,
        case_key: str,
        wall_elapsed_ms: float,
        main_thread_sync_block_ms: float,
        progress_indicator_visible: bool,
    ) -> FreezeEvaluation:
        sync_ms = float(main_thread_sync_block_ms)
        wall_ms = float(wall_elapsed_ms)
        if not (math.isfinite(sync_ms) and math.isfinite(wall_ms)):
            raise ValueError("Timing measurements must be finite")
        sync_stall = sync_ms > self.threshold_ms and not progress_indicator_visible
        silent_async_stall = wall_ms > self.threshold_ms and not progress_indicator_visible
        alert = bool(sync_stall or silent_async_stall)
        ev = FreezeEvaluation(
            action_id=action_id,
            persona=persona,
            case_key=case_key,
            wall_elapsed_ms=wall_ms,
            main_thread_sync_block_ms=sync_ms,
            progress_indicator_visible=bool(progress_indicator_visible),
            ui_freeze_alert=alert,
        )
        entry = ev.to_dict()
        self.timings.append(entry)
        if alert:
            self.alerts.append(
                {
                    "action_id": action_id,
                    "persona": persona,
                    "case_key": case_key,
                    "main_thread_sync_block_ms": entry["main_thread_sync_block_ms"],
                    "wall_elapsed_ms": entry["wall_elapsed_ms"],
                    "reason": "sync_block_unannounced" if sync_stall else "async_wait_unannounced",
                }
            )
        return ev


# ---------------------------------------------------------------------------
# Zero-Echo PHI / DICOM PS3.15 / F06 Auditor (DQA-09: pure-Python, 100% qt-free)
# ---------------------------------------------------------------------------
# Self-contained path/PHI/F06 scrubbers (zero ImplantVNLib.ui.* imports so qt/slicer
# are NEVER imported in host Python or PythonSlicer, and zero hardcoded path literals).
_POSIX_KNOWN_ROOTS = (
    r"(?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc|System|data|root|Library|Applications)"
)
_QUOTED_PATH_START_RE = (
    r"(?:"
    r"file://"
    r"|\\\\[?.]\\"
    r"|//\?/"
    r"|[A-Za-z]:[\\/]"
    r"|\\\\[^\s/\\:*?\"<>|'\"]+\\"
    r"|//[^\s/\\:*?\"<>|'\"]+/"
    r"|[~][/\\]"
    rf"|[/]{_POSIX_KNOWN_ROOTS}(?=[/\\'\"]|$)"
    r")"
)
_QUOTED_PATH_INNER_RE = re.compile(rf"^{_QUOTED_PATH_START_RE}[^\r\n]*\Z", re.IGNORECASE)
_UNQUOTED_HOST_PATH_RE = re.compile(
    r"(?:"
    r"file://[^\s\"']+"
    r"|\\\\[?.]\\[^\s\"']+"
    r"|//\?/[^\s\"']+"
    r"|(?<![A-Za-z0-9_\\])[A-Za-z]:[\\/][^\s\"',;:)\]]+"
    r"|\\\\[^\s/\\:*?\"<>|'\"]+\\[^\s\"',;:)\]]+"
    r"|(?<![\w/\\])[~][/\\][^\s\"',;:)\]]*"
    rf"|(?<![\w/\\])[/]{_POSIX_KNOWN_ROOTS}[/\\][^\s\"',;:)\]]+"
    r")",
    re.IGNORECASE,
)
_DICOM_PHI_TAG_RE = re.compile(
    r"\(0010\s*,\s*[0-9A-Fa-f]{4}\)(?:\s*[A-Za-z_][A-Za-z0-9_ ]{0,32})?(?:\s*[:=]\s*[^\r\n;,)\]]+)?",
    re.IGNORECASE,
)
_DICOM_PHI_KV_RE = re.compile(
    r"\b(?:PatientName|PatientID|PatientBirthDate|PatientBirthTime|PatientAddress|"
    r"PatientTelephoneNumbers|OtherPatientIDs|OtherPatientNames|ReferringPhysicianName|"
    r"IssuerOfPatientID|PatientComments|Họ\s*(?:và\s*)?tên|Tên\s*bệnh\s*nhân|"
    r"Ngày\s*sinh|Số\s*điện\s*thoại|CCCD|CMND|SĐT|SDT)\s*[:=]\s*[^\r\n;,)\]]+",
    re.IGNORECASE,
)
_DICOM_PN_CARET_RE = re.compile(r"\b[A-Z]{2,}\^[A-Z]{1,}(?:\^[A-Z0-9]*){0,3}\b")
_UI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)
_UI_PHONE_CCCD_RE = re.compile(
    r"(?<![\dA-Za-z._-])(?:"
    r"(?:\+?84|0)[1-9](?:[\s.-]?\d){8,9}"
    r"|\(0\d{1,3}\)\s*\d(?:[\s.-]?\d){6,9}"
    r"|\+[1-9](?:[\s.-]?\d){7,14}"
    r"|\d{9,15}"
    r")(?![\dA-Za-z])"
)
_UI_F06_HU_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?\s*HU\b"
    r"|\bHU\s*[:=~]\s*[-+]?\d+(?:\.\d+)?"
    r"|\bHounsfield(?:\s+units?)?(?:\s*[:=~]?\s*[-+]?\d+(?:\.\d+)?)?\b"
    r"|\b(?:Misch(?:\s*[-:]?\s*D[1-4])?|Lekholm(?:\s*[-&/]\s*Zarb)?)\b"
    r"|\b(?:xương\s+loại|loại\s+xương|bone\s+type|bone\s+class|density\s+class)\s*[:=]?\s*D[1-4]\b"
    r")",
    re.IGNORECASE,
)


def _sanitize_ui_status_text(text: str) -> str:
    """Pure-Python zero-echo scrubber for host paths, DICOM/VN PHI, and F06 HU tokens."""
    if not text:
        return ""
    scrubbed = _UNQUOTED_HOST_PATH_RE.sub("<path>", str(text))
    scrubbed = _DICOM_PHI_TAG_RE.sub("<PHI đã ẩn>", scrubbed)
    scrubbed = _DICOM_PHI_KV_RE.sub("<PHI đã ẩn>", scrubbed)
    scrubbed = _DICOM_PN_CARET_RE.sub("<PHI đã ẩn>", scrubbed)
    scrubbed = _UI_EMAIL_RE.sub("<PHI đã ẩn>", scrubbed)
    scrubbed = _UI_PHONE_CCCD_RE.sub("<PHI đã ẩn>", scrubbed)
    scrubbed = _UI_F06_HU_RE.sub("<F06 đã ẩn>", scrubbed)
    return scrubbed


def _load_auditor_guards() -> Optional[Dict[str, Any]]:
    """Lazy-load canonical pure-Python PHI/F06 guards (never imports ImplantVNLib.ui / qt / slicer)."""
    _ensure_repo_paths()
    try:
        from ivn.phi_f06_guard import has_dicom_numeric_tag, has_explicit_phi_text
        from ivn.bone_quality import reject_quantitative_density
    except Exception:
        return None
    return {
        "has_dicom_numeric_tag": has_dicom_numeric_tag,
        "has_explicit_phi_text": has_explicit_phi_text,
        "reject_quantitative_density": reject_quantitative_density,
        "sanitize_ui_status_text": _sanitize_ui_status_text,
        "ui_f06_hu_re": _UI_F06_HU_RE,
        "unquoted_host_path_re": _UNQUOTED_HOST_PATH_RE,
        "quoted_path_inner_re": _QUOTED_PATH_INNER_RE,
    }


class PhiF06UiAuditor:
    """Dual-stage zero-echo PHI / DICOM PS3.15 / F06 UI string auditor."""

    def __init__(self, guard_loader: Callable[[], Optional[Dict[str, Any]]] = _load_auditor_guards) -> None:
        self._guards = guard_loader()
        self.strings_scanned = 0
        self.phi_violations_count = 0
        self.f06_violations_count = 0
        self._categories: List[str] = []
        self._widget_flags: List[Dict[str, str]] = []
        if self._guards is None:
            self._add_category("auditor_unavailable")

    @property
    def available(self) -> bool:
        return self._guards is not None

    def _add_category(self, category: str) -> None:
        if category not in self._categories:
            self._categories.append(category)

    def _detect_categories(self, text: str) -> List[str]:
        if self._guards is None:
            return ["auditor_unavailable"]
        stripped = text.strip()
        if not stripped:
            return []
        if stripped in _BENIGN_STATIC_UI_EXACT_STRINGS:
            return []
        cats: List[str] = []
        if (
            self._guards["unquoted_host_path_re"].search(text) is not None
            or self._guards["quoted_path_inner_re"].match(stripped) is not None
        ):
            cats.append("host_path")
        if self._guards["has_dicom_numeric_tag"](text):
            cats.append("dicom_tag")
        if self._guards["has_explicit_phi_text"](text):
            cats.append("phi_text")
        f06_hit = self._guards["ui_f06_hu_re"].search(text) is not None
        if not f06_hit:
            try:
                self._guards["reject_quantitative_density"](text)
            except Exception:
                f06_hit = True
        if f06_hit:
            cats.append("f06_quantitative_hu")
        return cats

    def sanitize_text(self, text: str) -> str:
        """Zero-echo sanitize arbitrary text (e.g. error/stdout samples) without incrementing audit stats."""
        if not text:
            return ""
        if self._guards is None:
            return "<REDACTED:auditor_unavailable>"
        cats = self._detect_categories(text)
        if not cats:
            return text
        scrubbed = self._guards["sanitize_ui_status_text"](text)
        residual = self._detect_categories(scrubbed)
        if residual:
            return f"<REDACTED:{residual[0]}>"
        return scrubbed

    def scan_string(self, text: str, *, widget_name: str = "unknown") -> str:
        """Audit a visible UI string and return a guaranteed zero-echo safe copy."""
        self.strings_scanned += 1
        if self._guards is None:
            self.phi_violations_count += 1
            self._add_category("auditor_unavailable")
            return "<REDACTED:auditor_unavailable>"
        cats = self._detect_categories(text)
        if not cats:
            return text
        for cat in cats:
            self._add_category(cat)
            if cat == "f06_quantitative_hu":
                self.f06_violations_count += 1
            else:
                self.phi_violations_count += 1
        safe_widget = re.sub(r"[^A-Za-z0-9_.-]", "_", widget_name or "unknown")[:64]
        self._widget_flags.append({"widget": safe_widget, "category": cats[0]})
        scrubbed = self._guards["sanitize_ui_status_text"](text)
        residual = self._detect_categories(scrubbed)
        if residual:
            return f"<REDACTED:{residual[0]}>"
        return scrubbed

    def scan_bucket(self, strings: Iterable[Tuple[str, str]]) -> List[str]:
        seen = set()
        out: List[str] = []
        for widget_name, text in strings:
            cleaned = (text or "").strip()
            if not cleaned:
                continue
            safe = self.scan_string(cleaned, widget_name=widget_name)
            if safe and safe not in seen:
                seen.add(safe)
                out.append(safe)
        return out

    def summary(self) -> Dict[str, Any]:
        passed = (
            self._guards is not None
            and self.phi_violations_count == 0
            and self.f06_violations_count == 0
            and not self._categories
        )
        return {
            "passed": bool(passed),
            "strings_scanned": int(self.strings_scanned),
            "phi_violations_count": int(self.phi_violations_count),
            "f06_violations_count": int(self.f06_violations_count),
            "violation_categories": list(self._categories),
        }


# ---------------------------------------------------------------------------
# CLI parsing & allowlist validation (DQA-11: launcher.CASES default, --phantom opt-in)
# ---------------------------------------------------------------------------
def parse_cases_csv(raw_csv: str, *, allow_phantom: bool = False) -> Tuple[str, ...]:
    launcher = _import_launcher()
    allowed = tuple(launcher.CASES) + (PHANTOM_CASES if allow_phantom else ())
    items = [part.strip() for part in str(raw_csv or "").split(",") if part.strip()]
    if not items:
        raise ValueError("Empty --cases list")
    deduped: List[str] = []
    for item in items:
        if item not in allowed:
            raise ValueError("Invalid case key in --cases")
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def build_arg_parser() -> argparse.ArgumentParser:
    launcher = _import_launcher()
    parser = launcher.SafeParser(
        prog="doctor_qa_e2e.py",
        description="DIBIX Studio 2-Layer Doctor-QA E2E Harvester",
        allow_abbrev=False,
    )
    parser.add_argument("--out", type=Path, default=None, help="Output run directory.")
    parser.add_argument(
        "--cases",
        type=str,
        default=",".join(DEFAULT_CASES),
        help="Comma-separated allowlisted cases (default: real_lower,real_upper).",
    )
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Override IMPLANTVN_DEMO_BUNDLE_DIR.")
    parser.add_argument("--dry-run", action="store_true", help="Headless schema/auditor/prompt check (no Slicer).")
    parser.add_argument("--fast", action="store_true", help="Skip heavy voxel hollowing & 3D bridge CSG.")
    parser.add_argument("--phantom", action="store_true", help="Allow phantom cases (r46,r16); tagged *_phantom.")
    parser.add_argument("--step-timeout", type=int, default=DEFAULT_STEP_TIMEOUT_S, help="Per-step wait timeout (s).")
    parser.add_argument("--total-timeout", type=int, default=DEFAULT_TOTAL_TIMEOUT_S, help="Total child timeout (s).")
    parser.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH_PX, help="Max PNG width (<= 1600).")
    parser.add_argument("--in-slicer", action="store_true", help=argparse.SUPPRESS)
    return parser


def parse_cli_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "--":
        raw = raw[1:]
    args = parser.parse_args(raw)
    if args.step_timeout <= 0 or args.total_timeout <= 0:
        parser.error("invalid timeout")
    if args.max_width < MIN_MAX_WIDTH_PX or args.max_width > HARD_MAX_WIDTH_PX:
        parser.error("invalid max-width")
    try:
        args.cases_tuple = parse_cases_csv(args.cases, allow_phantom=bool(args.phantom))
    except ValueError:
        parser.error("invalid cases")
    return args


def compute_verification_tier(
    *,
    dry_run: bool,
    fast_mode: bool,
    phantom: bool,
    degraded: bool,
) -> str:
    if dry_run:
        return "dry_run_headless"
    if degraded:
        base = "slicer_gui_degraded_capture"
    elif fast_mode:
        base = "slicer_gui_real_samples_fast"
    else:
        base = "slicer_gui_real_samples_full"
    return f"{base}_phantom" if phantom else base


# ---------------------------------------------------------------------------
# Isolated Slicer command & environment builder (Host Supervisor)
# ---------------------------------------------------------------------------
def build_slicer_command(
    slicer_exe: Path,
    *,
    out_dir: Path,
    cases: Sequence[str],
    step_timeout: int = DEFAULT_STEP_TIMEOUT_S,
    max_width: int = DEFAULT_MAX_WIDTH_PX,
    fast: bool = False,
    phantom: bool = False,
    bundle_dir: Optional[Path] = None,
    root: Path = ROOT,
) -> List[str]:
    resolved_root = Path(root).resolve()
    cmd = [
        str(slicer_exe),
        "--no-splash",
        "--no-main-window",
        "--disable-settings",
        "--additional-module-paths",
        str(resolved_root / "slicer" / "ImplantVN"),
        "--python-script",
        str(resolved_root / "scripts" / "doctor_qa_e2e.py"),
        "--",
        "--in-slicer",
        "--out",
        str(out_dir),
        "--cases",
        ",".join(cases),
        "--step-timeout",
        str(int(step_timeout)),
        "--max-width",
        str(int(max_width)),
    ]
    if bundle_dir is not None:
        cmd.extend(["--bundle-dir", str(bundle_dir)])
    if fast:
        cmd.append("--fast")
    if phantom:
        cmd.append("--phantom")
    return cmd


def build_slicer_env(
    *,
    work_tmp_dir: Path,
    bundle_dir: Optional[Path] = None,
    phantom: bool = False,
    root: Path = ROOT,
    base_env: Optional[Dict[str, str]] = None,
    git_sha: Optional[str] = None,
) -> Dict[str, str]:
    launcher = _import_launcher()
    child_env = launcher.build_environment(root, env=base_env, bundle_dir=bundle_dir)
    clinic_dir = work_tmp_dir / "clinic_cases"
    seg_dir = work_tmp_dir / "seg_home"
    clinic_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    child_env["IVN_CLINIC_CASE_DIR"] = str(clinic_dir)
    child_env["IVN_SEG_HOME"] = str(seg_dir)
    if phantom:
        child_env["IVN_SHOW_PHANTOM"] = "1"
    else:
        child_env.pop("IVN_SHOW_PHANTOM", None)
    valid_sha = _validate_git_sha(git_sha)
    if valid_sha is not None:
        child_env[GIT_SHA_ENV] = valid_sha
    else:
        child_env.pop(GIT_SHA_ENV, None)
    return child_env


# ---------------------------------------------------------------------------
# Telemetry evaluation & Vision Prompt Generator (Layer 2 handoff)
# ---------------------------------------------------------------------------
def evaluate_overall_passed(telemetry: Dict[str, Any]) -> Optional[bool]:
    """Compute overall_passed honestly: None for dry-run, strict bool for live runs."""
    if telemetry.get("dry_run") is True or telemetry.get("verification_tier") == "dry_run_headless":
        return None
    if telemetry.get("status") != "complete":
        return False
    tier = str(telemetry.get("verification_tier", ""))
    if tier.startswith("slicer_gui_degraded_capture"):
        return False
    phi = telemetry.get("phi_f06_audit") or {}
    if phi.get("passed") is not True:
        return False
    errs = telemetry.get("error_counters") or {}
    if (
        int(errs.get("python_traceback_count", 0)) > 0
        or int(errs.get("qt_critical_count", 0)) > 0
        or int(errs.get("unexpected_modal_count", 0)) > 0
    ):
        return False
    if telemetry.get("ui_freeze_alerts"):
        return False
    shots = telemetry.get("screenshots") or []
    if not shots or len(shots) > HARD_SCREENSHOT_CAP:
        return False
    if any((not s.get("vtk_viewport_nonblack", False)) and s.get("case_key") != "none" for s in shots):
        return False
    personas = telemetry.get("personas") or {}
    for name in ("persona_a_careful", "persona_b_hurried", "persona_c_indecisive"):
        block = personas.get(name) or {}
        if block.get("passed") is not True:
            return False
    pb = personas.get("persona_b_hurried") or {}
    if (
        int(pb.get("stl_files_written", 0)) != 0
        or int(pb.get("pdf_files_written", 0)) != 0
        or int(pb.get("xnav_files_written", 0)) != 0
    ):
        return False
    pc_asserts = (personas.get("persona_c_indecisive") or {}).get("assertions") or {}
    if pc_asserts.get("zero_stale_pass_badges") is not True:
        return False
    return True


def reconcile_host_telemetry(
    telemetry: Dict[str, Any],
    *,
    child_stdout: str,
    child_returncode: Optional[int],
    timed_out: bool,
    out_dir: Path,
    max_width: int,
    auditor: PhiF06UiAuditor,
    host_git_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Post-exit host cross-check: tracebacks in stdout, PNG IHDR cap, degraded capture."""
    valid_host_sha = _validate_git_sha(host_git_sha)
    if telemetry.get("git_sha") in (None, "", "nogit") and valid_host_sha is not None:
        telemetry["git_sha"] = valid_host_sha
    errs = telemetry.setdefault(
        "error_counters",
        {
            "qt_warning_count": 0,
            "qt_critical_count": 0,
            "vtk_error_count": 0,
            "python_traceback_count": 0,
            "unexpected_modal_count": 0,
            "sanitized_error_samples": [],
        },
    )
    samples: List[str] = list(errs.get("sanitized_error_samples") or [])
    tb_hits = child_stdout.count(_TRACEBACK_MARKER)
    if tb_hits > int(errs.get("python_traceback_count", 0)):
        errs["python_traceback_count"] = int(tb_hits)
    if tb_hits > 0:
        for line in child_stdout.splitlines():
            if _TRACEBACK_MARKER in line or "Error:" in line or "Exception:" in line:
                clean = auditor.sanitize_text(line.strip())
                if clean and clean not in samples and len(samples) < 12:
                    samples.append(clean)
    errs["sanitized_error_samples"] = [auditor.sanitize_text(s) for s in samples[:12]]

    shots = telemetry.get("screenshots") or []
    if len(shots) > HARD_SCREENSHOT_CAP:
        errs["qt_critical_count"] = int(errs.get("qt_critical_count", 0)) + 1
    for item in shots:
        shot_path = out_dir / str(item.get("file", ""))
        if shot_path.is_file():
            w, h = parse_png_ihdr(shot_path)
            item["width_px"] = w
            item["height_px"] = h
            item["bytes"] = int(shot_path.stat().st_size)
            if w > max_width:
                errs["qt_critical_count"] = int(errs.get("qt_critical_count", 0)) + 1

    degraded = timed_out or any(
        (not s.get("vtk_viewport_nonblack", False)) and s.get("case_key") != "none"
        for s in shots
    )
    if timed_out:
        telemetry["status"] = "timed_out"
    elif child_returncode not in (0, None) and telemetry.get("status") == "partial":
        telemetry["status"] = "error"

    if degraded and not telemetry.get("dry_run"):
        phantom = str(telemetry.get("verification_tier", "")).endswith("_phantom")
        telemetry["verification_tier"] = compute_verification_tier(
            dry_run=False,
            fast_mode=bool(telemetry.get("fast_mode", False)),
            phantom=phantom,
            degraded=True,
        )

    telemetry["overall_passed"] = evaluate_overall_passed(telemetry)
    if child_returncode not in (0, None) and not telemetry.get("dry_run"):
        telemetry["overall_passed"] = False
    return telemetry


def generate_vision_review_prompt(telemetry: Dict[str, Any], rel_out_dir: str) -> str:
    """Generate the disjoint Layer 2 Blind Clinician Vision Doctor-Reviewer prompt."""
    rel_out = rel_out_dir.rstrip("/")
    rel_telemetry = f"{rel_out}/telemetry.json"
    rel_report = f"{rel_out}/DOCTOR_QA_REPORT.md"
    shots = telemetry.get("screenshots") or []
    shot_lines = [f"  - `{rel_out}/{item['file']}`" for item in shots]
    if not shot_lines:
        shot_lines = ["  - *(none — dry-run or partial capture with 0 PNGs)*"]

    lines = [
        "# Layer 2 — Blind Clinician Vision Doctor-QA Audit Prompt",
        "",
        f"> {VERBATIM_TIER_LINE}",
        f">",
        f"> {VERBATIM_REVIEWGRAPH_LINE}",
        "",
        "## Run Metadata (Repo-Relative Paths Only)",
        f"- **Run ID:** `{telemetry.get('run_id', 'unknown')}`",
        f"- **Git SHA:** `{telemetry.get('git_sha', 'nogit')}`",
        f"- **Verification Tier:** `{telemetry.get('verification_tier', 'unknown')}`",
        f"- **Capture Status:** `{telemetry.get('status', 'unknown')}`",
        f"- **Dry Run:** `{telemetry.get('dry_run', False)}`",
        f"- **Cases Tested:** `{', '.join(telemetry.get('cases_tested') or [])}`",
        "",
        "## Phase 1 — Strictly Blind Clinician Inspection (NO SOURCE CODE READING)",
        "1. Read **ONLY** these inputs first (do **NOT** open `ivn/`, `slicer/`, `config/`, or `tests/` during Phase 1):",
        f"   - Rubric: `{RUBRIC_REL_PATH}`",
        f"   - Telemetry: `{rel_telemetry}`",
        "   - Harvested screenshots (inspect in parallel batches of up to 5):",
        *shot_lines,
        "2. Check mandatory pre-score gates BEFORE assigning scores:",
        "   - If `dry_run == true` or `verification_tier == \"dry_run_headless\"`: **STOP and emit verdict `NOT_SCORABLE_DRY_RUN`** with `N/A` scores.",
        "   - If ANY screenshot has `vtk_viewport_nonblack == false`, OR `verification_tier` starts with `slicer_gui_degraded_capture`, OR `status` is `partial` / `timed_out`: **emit verdict `DEGRADED_CAPTURE`** and raise a `P0` capture-integrity ticket.",
        "3. Lock scores `1–5` across all 5 clinical UX rubrics defined in `docs/qa/DOCTOR_QA_RUBRIC.md`.",
        "",
        "## Phase 2 — Post-Score UI Ticket Pinpointing (Read-Only Lookup Only)",
        "1. Only after Phase 1 scores are locked, if you raised `P0`/`P1`/`P2` UI defects, inspect `slicer/ImplantVN/ImplantVNLib/ui/` read-only solely to attach `file.py:line` coordinates.",
        f"2. Write **ONLY** the markdown report to `{rel_report}`. Do **NOT** edit any repository source file.",
        "3. Never echo raw host filesystem paths, `$HOME`, bundle directories, or suspected PHI/F06 strings.",
        "",
        "## Disjoint CSA Invocation Example (Owner-Controlled Runtime/Model)",
        "```bash",
        "# Example only — adjust runtime, account, and vision model to Owner's active configuration:",
        f"# csa run --runtime <owner-runtime> --account <owner-account> --model <vision-model> \\",
        f"#   --prompt-file {rel_out}/vision_review_prompt.md",
        "```",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Headless --dry-run Mode (DQA-06 & T2: honest schema, zero ShellSession faking)
# ---------------------------------------------------------------------------
def build_dry_run_telemetry(
    *,
    run_id: str,
    git_sha: str,
    cases: Sequence[str],
    fast_mode: bool,
) -> Dict[str, Any]:
    """Build honest dry-run telemetry exercising only auditor, freeze detector, and schema."""
    auditor = PhiF06UiAuditor()
    benign_samples = [
        ("StudioTopBar.brand_label", "DIBIX Studio"),
        ("StudioFooter.hud_label", "Chưa mở ca · PDF: Khóa (CS-2)"),
        ("SinusPanel.air_label", "Ngưỡng khí (giá trị xám ≤)"),
        ("ImplantEditPanel.f06_note", "CBCT không đo được lực siết và ISQ"),
        ("ResliceMeasurePanel.gv_label", "GV chưa hiệu chuẩn · UNVERIFIED / ESTIMATED · cần bác sĩ duyệt"),
        ("MainShell.mode_combo", "Chế độ Tư vấn Bệnh nhân"),
    ]
    scanned_topbar = auditor.scan_bucket(benign_samples[:2])
    scanned_chairside = auditor.scan_bucket(benign_samples[2:4])
    scanned_banners = auditor.scan_bucket(benign_samples[4:])

    freeze = FreezeDetector(threshold_ms=FREEZE_THRESHOLD_MS)
    freeze.record(
        action_id="dry_run.self_check.auditor_and_schema",
        persona="dry_run",
        case_key="none",
        wall_elapsed_ms=1.0,
        main_thread_sync_block_ms=1.0,
        progress_indicator_visible=True,
    )

    return {
        "schema": SCHEMA_ID,
        "run_id": run_id,
        "timestamp_utc": _utc_now_iso(),
        "git_sha": git_sha,
        "status": "complete",
        "dry_run": True,
        "fast_mode": bool(fast_mode),
        "verification_tier": "dry_run_headless",
        "platform": sys.platform,
        "slicer_version": "not_run_dry_run",
        "cases_tested": list(cases),
        "window_geometry": None,
        "screenshots": [],
        "action_timings_ms": freeze.timings,
        "ui_freeze_alerts": freeze.alerts,
        "freeze_threshold_ms": FREEZE_THRESHOLD_MS,
        "error_counters": {
            "qt_warning_count": 0,
            "qt_critical_count": 0,
            "vtk_error_count": 0,
            "python_traceback_count": 0,
            "unexpected_modal_count": 0,
            "sanitized_error_samples": [],
        },
        "qc_panels_exercised": [],
        "personas": {
            "persona_a_careful": {"passed": "not_run", "assertions": {}},
            "persona_b_hurried": {
                "passed": "not_run",
                "stl_files_written": 0,
                "pdf_files_written": 0,
                "xnav_files_written": 0,
                "assertions": {},
            },
            "persona_c_indecisive": {"passed": "not_run", "assertions": {}},
        },
        "visible_vietnamese_strings": {
            "topbar_and_hud": scanned_topbar,
            "chairside_and_steps": scanned_chairside,
            "qc_and_blocking_banners": scanned_banners,
        },
        "phi_f06_audit": auditor.summary(),
        "overall_passed": None,
    }


def run_dry_run(args: argparse.Namespace) -> int:
    git_sha = _git_short_sha(ROOT)
    out_dir = args.out
    if out_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "outputs" / "doctor_qa" / f"{stamp}_{git_sha}_dry"
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = _safe_run_id(out_dir, git_sha)
    rel_out = display_rel_path(out_dir, ROOT)

    telemetry = build_dry_run_telemetry(
        run_id=run_id,
        git_sha=git_sha,
        cases=args.cases_tuple,
        fast_mode=bool(args.fast),
    )
    atomic_write_json(out_dir / "telemetry.json", telemetry)
    prompt_text = generate_vision_review_prompt(telemetry, rel_out)
    atomic_write_text(out_dir / "vision_review_prompt.md", prompt_text)

    if telemetry["phi_f06_audit"]["passed"] is not True:
        print(f"[DOCTOR-QA] DRY_RUN_FAILED out={rel_out}", flush=True)
        return 1
    print(f"[DOCTOR-QA] DRY_RUN_OK out={rel_out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# In-Slicer Qt GUI Click-Through Harvester (DQA-01..DQA-10, T1, T3..T5)
# ---------------------------------------------------------------------------
def _pump(slicer_mod: Any, cycles: int = 2) -> None:
    """GIL-safe event pump matching slicer_e2e_real_chain._wait_until (no QEventLoop.exec_)."""
    for _ in range(max(1, int(cycles))):
        time.sleep(0.04)
        slicer_mod.app.processEvents()


def _wait_until(slicer_mod: Any, predicate: Callable[[], bool], description: str, timeout: float) -> None:
    deadline = time.monotonic() + float(timeout)
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(0.04)
        slicer_mod.app.processEvents()


def _local_geometry(cw: Any) -> Dict[str, Any]:
    """DQA-02: Compute window/panel/viewport geometry from ChairsideWindow (no mainWindow)."""
    win = cw.window
    w = max(1, int(win.width))
    h = max(1, int(win.height))
    dpr_fn = getattr(win, "devicePixelRatioF", None)
    dpr = float(dpr_fn()) if callable(dpr_fn) else 1.0
    panel_w = int(cw.shell.root_widget.width)
    view_sizes: Dict[str, List[int]] = {}
    views_area = 0
    td = cw.manager.threeDWidget(0)
    if td is not None:
        vw, vh = int(td.width), int(td.height)
        view_sizes["3D"] = [vw, vh]
        if td.visible:
            views_area += max(0, vw) * max(0, vh)
    for name in ("Red", "Yellow", "Green"):
        sw = cw.manager.sliceWidget(name)
        if sw is not None:
            vw, vh = int(sw.width), int(sw.height)
            view_sizes[name] = [vw, vh]
            if sw.visible:
                views_area += max(0, vw) * max(0, vh)
    return {
        "logical_size_px": [w, h],
        "device_pixel_ratio": round(dpr, 2),
        "panel_width_px": panel_w,
        "panel_fraction": round(panel_w / float(w), 4),
        "views_area_fraction": round(views_area / float(w * h), 4),
        "view_sizes": view_sizes,
    }


def _force_render_all_views(cw: Any, slicer_mod: Any) -> None:
    """DQA-08: Force-render visible 3D & MPR views before window.grab() (zero VTK compositing)."""
    td = cw.manager.threeDWidget(0)
    if td is not None and td.visible:
        view = td.threeDView()
        if view is not None:
            view.forceRender()
    for name in ("Red", "Yellow", "Green"):
        sw = cw.manager.sliceWidget(name)
        if sw is not None and sw.visible:
            sview = sw.sliceView()
            if sview is not None:
                sview.forceRender()
    slicer_mod.app.processEvents()


def _qimage_rect_stddev(qimg: Any, x0: int, y0: int, w: int, h: int) -> float:
    """Compute pixel luminance stddev over a 20x20 interior grid of a QImage rect."""
    img_w = int(qimg.width())
    img_h = int(qimg.height())
    if w < 12 or h < 12 or img_w <= 0 or img_h <= 0:
        return 0.0
    ix0 = max(0, min(img_w - 1, x0 + int(w * 0.1)))
    iy0 = max(0, min(img_h - 1, y0 + int(h * 0.1)))
    ix1 = max(ix0 + 1, min(img_w, x0 + int(w * 0.9)))
    iy1 = max(iy0 + 1, min(img_h, y0 + int(h * 0.9)))
    cols = min(20, ix1 - ix0)
    rows = min(20, iy1 - iy0)
    if cols < 2 or rows < 2:
        return 0.0
    step_x = max(1, (ix1 - ix0) // cols)
    step_y = max(1, (iy1 - iy0) // rows)
    samples: List[float] = []
    for yy in range(iy0, iy1, step_y):
        for xx in range(ix0, ix1, step_x):
            rgb = int(qimg.pixel(xx, yy))
            r = (rgb >> 16) & 0xFF
            g = (rgb >> 8) & 0xFF
            b = rgb & 0xFF
            samples.append(0.299 * r + 0.587 * g + 0.114 * b)
    if len(samples) < 2:
        return 0.0
    mean = sum(samples) / float(len(samples))
    var = sum((v - mean) ** 2 for v in samples) / float(len(samples))
    return math.sqrt(var)


def _check_viewports_nonblack(cw: Any, qt_mod: Any, qimg: Any, case_key: str) -> bool:
    """DQA-08: Detect black/blank VTK viewports directly from grabbed QImage pixel stddev."""
    win_w = max(1, int(cw.window.width))
    win_h = max(1, int(cw.window.height))
    scale_x = float(qimg.width()) / float(win_w)
    scale_y = float(qimg.height()) / float(win_h)
    if case_key == "none":
        return _qimage_rect_stddev(qimg, 0, 0, int(qimg.width()), int(qimg.height())) >= VIEWPORT_NONBLACK_STDDEV_MIN

    view_widgets: List[Any] = []
    td = cw.manager.threeDWidget(0)
    if td is not None and td.visible:
        view_widgets.append(td.threeDView())
    for name in ("Red", "Yellow", "Green"):
        sw = cw.manager.sliceWidget(name)
        if sw is not None and sw.visible:
            view_widgets.append(sw.sliceView())
    if not view_widgets:
        return False
    for vw in view_widgets:
        if vw is None or not vw.visible:
            continue
        pos = vw.mapTo(cw.window, qt_mod.QPoint(0, 0))
        rx = int(round(pos.x() * scale_x))
        ry = int(round(pos.y() * scale_y))
        rw = int(round(vw.width * scale_x))
        rh = int(round(vw.height * scale_y))
        if _qimage_rect_stddev(qimg, rx, ry, rw, rh) < VIEWPORT_NONBLACK_STDDEV_MIN:
            return False
    return True


def _collect_visible_ui_strings(cw: Any, qt_mod: Any, auditor: PhiF06UiAuditor) -> Dict[str, List[str]]:
    """Harvest and zero-echo audit visible Vietnamese UI strings from key Studio widgets."""
    topbar_pairs: List[Tuple[str, str]] = []
    chairside_pairs: List[Tuple[str, str]] = []
    banner_pairs: List[Tuple[str, str]] = []

    def gather(root_w: Any, target: List[Tuple[str, str]]) -> None:
        if root_w is None:
            return
        widgets = [root_w]
        find_children = getattr(root_w, "findChildren", None)
        if callable(find_children):
            for cls_name in ("QLabel", "QPushButton", "QGroupBox", "QCheckBox"):
                cls = getattr(qt_mod, cls_name, None)
                if cls is not None:
                    try:
                        widgets.extend(find_children(cls))
                    except Exception as exc:  # noqa: BLE001
                        _LOGGER.debug("collect_visible_ui_strings: findChildren skipped (%s)", type(exc).__name__)
        for w in widgets:
            try:
                if hasattr(w, "visible") and not w.visible:
                    continue
                txt = str(getattr(w, "text", "") or getattr(w, "title", "") or "").strip()
                if txt:
                    wname = str(getattr(w, "objectName", "") or type(w).__name__)
                    target.append((wname, txt))
            except Exception:
                continue

    gather(getattr(cw.chrome.topbar, "widget", None), topbar_pairs)
    gather(getattr(cw.chrome.footer, "widget", None), topbar_pairs)
    gather(getattr(cw.shell, "root_widget", None), chairside_pairs)
    for attr_name in ("_status_label", "_next_step_label", "_demo_warning_label", "_banner_label"):
        lbl = getattr(cw.shell, attr_name, None)
        if lbl is not None:
            txt = str(getattr(lbl, "text", "") or "").strip()
            if txt:
                banner_pairs.append((f"shell.{attr_name}", txt))

    return {
        "topbar_and_hud": auditor.scan_bucket(topbar_pairs)[:30],
        "chairside_and_steps": auditor.scan_bucket(chairside_pairs)[:40],
        "qc_and_blocking_banners": auditor.scan_bucket(banner_pairs)[:30],
    }


def _qt_attr_value(obj: Any, attr: str, default: Any = None) -> Any:
    """Read a Qt property or zero-arg getter safely across PythonQt and mock/PyQt."""
    val = getattr(obj, attr, default)
    if callable(val):
        return val()
    return val


def _qt_int(obj: Any, attr: str, default: int = 0) -> int:
    val = _qt_attr_value(obj, attr, default)
    if val is None:
        return int(default)
    return int(val)


class _InSlicerDoctorQARunner:
    """Executes Personas A, B, C inside a real 3D Slicer 5.8 Qt session."""

    def __init__(self, slicer_mod: Any, qt_mod: Any, args: argparse.Namespace, out_dir: Path) -> None:
        self.slicer = slicer_mod
        self.qt = qt_mod
        self.args = args
        self.out_dir = out_dir
        self.shots_dir = out_dir / "screenshots"
        self.shots_dir.mkdir(parents=True, exist_ok=True)
        self.git_sha = _resolve_runner_git_sha(ROOT, os.environ)
        self.run_id = _safe_run_id(out_dir, self.git_sha)
        self.auditor = PhiF06UiAuditor()
        self.freeze = FreezeDetector(threshold_ms=FREEZE_THRESHOLD_MS)
        self.shots = ScreenshotRegistry(max_width=args.max_width)
        self.work_tmp = tempfile.TemporaryDirectory(prefix="ivn-docqa-work-")
        self.work_root = Path(self.work_tmp.name)
        self.cw: Any = None
        self._watchdog_timer: Any = None  # DQA-05: strong Python ref so PythonQt never GCs QTimer
        self._error_log_cursor = 0
        self.error_counters: Dict[str, Any] = {
            "qt_warning_count": 0,
            "qt_critical_count": 0,
            "vtk_error_count": 0,
            "python_traceback_count": 0,
            "unexpected_modal_count": 0,
            "sanitized_error_samples": [],
        }
        self.qc_panels: Dict[str, Dict[str, Any]] = {}
        self.dashboard_7domain: Dict[str, str] = {}
        self.personas: Dict[str, Dict[str, Any]] = {
            "persona_a_careful": {"passed": "not_run", "assertions": {}},
            "persona_b_hurried": {
                "passed": "not_run",
                "stl_files_written": 0,
                "pdf_files_written": 0,
                "xnav_files_written": 0,
                "assertions": {},
            },
            "persona_c_indecisive": {"passed": "not_run", "assertions": {}},
        }
        self._active_case = "none"
        self._active_persona = "persona_a"
        self._active_layout = "FourUp"

    def _record_qc(self, name: str, case_key: str, status_text: str) -> None:
        entry = self.qc_panels.setdefault(name, {"exercised": True, "cases": [], "statuses": []})
        entry["exercised"] = True
        if case_key not in entry["cases"]:
            entry["cases"].append(case_key)
        clean = self.auditor.sanitize_text(str(status_text or "").strip())
        token = "UNKNOWN"
        for cand in ("PASS", "FAIL", "BLOCKED", "UNKNOWN", "ESTIMATED", "SKIPPED_FAST"):
            if cand in clean.upper():
                token = cand
                break
        if token not in entry["statuses"]:
            entry["statuses"].append(token)

    def _scan_error_log_delta(self) -> None:
        model = getattr(self.slicer.app, "errorLogModel", None)
        if not callable(model):
            return
        log_model = model()
        if log_model is None:
            return
        rows = _qt_int(log_model, "rowCount", 0)
        for r in range(self._error_log_cursor, rows):
            try:
                level = str(log_model.data(log_model.index(r, 1)) or "")
                origin = str(log_model.data(log_model.index(r, 2)) or "")
                desc = str(log_model.data(log_model.index(r, 3)) or "")
            except Exception:
                continue
            lvl_u = level.upper()
            orig_u = origin.upper()
            if "WARNING" in lvl_u:
                self.error_counters["qt_warning_count"] += 1
            elif "CRITICAL" in lvl_u or "ERROR" in lvl_u or "FATAL" in lvl_u:
                if "VTK" in orig_u:
                    self.error_counters["vtk_error_count"] += 1
                else:
                    self.error_counters["qt_critical_count"] += 1
                sample = self.auditor.sanitize_text(f"{level}:{origin}: {desc[:180]}")
                if len(self.error_counters["sanitized_error_samples"]) < 12:
                    self.error_counters["sanitized_error_samples"].append(sample)
            if _TRACEBACK_MARKER in desc:
                self.error_counters["python_traceback_count"] += 1
        self._error_log_cursor = rows

    def _has_progress_indicator(self) -> bool:
        if self.cw is None:
            return False
        shell = self.cw.shell
        chair = getattr(shell, "chairside", None)
        if chair is not None:
            cancel_btn = getattr(chair, "cancel_btn", None)
            if cancel_btn is not None and bool(_qt_attr_value(cancel_btn, "visible", False)):
                return True
        ie_panel = getattr(shell, "implant_edit_panel", None)
        multi_panel = getattr(ie_panel, "multi_panel", None)
        busy_bar = getattr(shell, "_busy_progress", None)
        if busy_bar is not None and bool(_qt_attr_value(busy_bar, "visible", False)):
            return True
        texts: List[str] = []
        for obj, attr in (
            (shell, "_status_label"),
            (getattr(shell, "reg_panel", None), "_status"),
            (getattr(shell, "sinus_panel", None), "_status"),
            (getattr(shell, "guide_export_panel", None), "status"),
            (getattr(shell, "guide_export_panel", None), "insertion_status"),
            (getattr(shell, "guide_export_panel", None), "sleeve_check_status"),
            (getattr(shell, "prosthetic_panel", None), "print_label"),
            (getattr(shell, "prosthetic_panel", None), "status_label"),
            (getattr(shell, "prosthetic_panel", None), "custom_abutment_qc_label"),
            (getattr(shell, "prosthetic_panel", None), "collision_label"),
            (ie_panel, "autoplan_label"),
            (multi_panel, "status"),
            (multi_panel, "papilla_label"),
            (multi_panel, "allonx_label"),
        ):
            lbl = getattr(obj, attr, None) if obj is not None else None
            if lbl is not None:
                texts.append(str(_qt_attr_value(lbl, "text", "") or ""))
        joined = " ".join(texts)
        return any(hint in joined for hint in _PROGRESS_HINTS)

    def _run_timed(
        self,
        action_id: str,
        fn: Callable[[], Any],
        *,
        wait_fn: Optional[Callable[[], None]] = None,
    ) -> Any:
        shell = getattr(getattr(self, "cw", None), "shell", None)
        guide_panel = getattr(shell, "guide_export_panel", None) if shell is not None else None
        epoch_before = int(getattr(guide_panel, "_sync_busy_indicator_epoch", 0) or 0) if guide_panel is not None else 0
        if shell is not None and hasattr(shell, "_last_max_main_thread_tick_ms"):
            shell._last_max_main_thread_tick_ms = 0.0
        t0 = time.perf_counter()
        result = fn()
        sync_ms = (time.perf_counter() - t0) * 1000.0
        prog = self._has_progress_indicator()
        if wait_fn is not None:
            wait_fn()
            prog = prog or self._has_progress_indicator()
        epoch_after = int(getattr(guide_panel, "_sync_busy_indicator_epoch", 0) or 0) if guide_panel is not None else 0
        prog = prog or (epoch_after > epoch_before)
        max_tick_ms = float(getattr(shell, "_last_max_main_thread_tick_ms", 0.0) or 0.0) if shell is not None else 0.0
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.freeze.record(
            action_id=action_id,
            persona=self._active_persona,
            case_key=self._active_case,
            wall_elapsed_ms=wall_ms,
            main_thread_sync_block_ms=max(sync_ms, max_tick_ms),
            progress_indicator_visible=prog,
        )
        self._scan_error_log_delta()
        return result

    def _on_modal_watchdog_tick(self) -> None:
        modal = self.slicer.app.activeModalWidget()
        if modal is None:
            return
        self.error_counters["unexpected_modal_count"] += 1
        title = str(getattr(modal, "windowTitle", "") or type(modal).__name__)
        sample = self.auditor.sanitize_text(f"unexpected_modal:{title}")
        if len(self.error_counters["sanitized_error_samples"]) < 12:
            self.error_counters["sanitized_error_samples"].append(sample)
        self._capture("15_unexpected_modal_or_error.png", emergency=True)
        for method_name in ("reject", "close"):
            fn = getattr(modal, method_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.debug("on_modal_watchdog_tick: dismiss skipped (%s)", type(exc).__name__)

    def _capture(self, filename: str, *, emergency: bool = False) -> Optional[Dict[str, Any]]:
        if self.cw is None or not self.shots.can_add(emergency=emergency):
            return None
        _pump(self.slicer, cycles=2)
        _force_render_all_views(self.cw, self.slicer)
        pixmap = self.cw.window.grab()
        qimg = pixmap.toImage()
        nonblack = _check_viewports_nonblack(self.cw, self.qt, qimg, self._active_case)
        qimg.setDevicePixelRatio(1.0)
        target_w, _ = compute_downscale_size(int(qimg.width()), int(qimg.height()), self.args.max_width)
        if int(qimg.width()) > target_w:
            qimg = qimg.scaledToWidth(target_w, self.qt.Qt.SmoothTransformation)
        dest = self.shots_dir / filename
        if not qimg.save(str(dest), "PNG"):
            raise RuntimeError(f"Failed to save screenshot {filename}")
        w, h = parse_png_ihdr(dest)
        return self.shots.register(
            rel_file=f"screenshots/{filename}",
            persona=self._active_persona,
            case_key=self._active_case,
            layout_key=self._active_layout,
            width_px=w,
            height_px=h,
            size_bytes=int(dest.stat().st_size),
            vtk_viewport_nonblack=nonblack,
            emergency=emergency,
        )

    def _ensure_button_clickable(self, btn: Any, label: str) -> None:
        chair = self.cw.shell.chairside
        scroll = getattr(chair, "scroll", None)
        if scroll is not None:
            def exposed() -> bool:
                scroll.ensureWidgetVisible(btn)
                return bool(btn.visible) and (not btn.visibleRegion().isEmpty())

            _wait_until(self.slicer, exposed, f"expose {label}", timeout=5.0)
        if not btn.enabled:
            raise AssertionError(f"Button disabled: {label}")

    def _scroll_widget_into_view(self, widget: Any) -> None:
        if widget is None or self.cw is None:
            return
        chair = getattr(self.cw.shell, "chairside", None)
        scroll = getattr(chair, "scroll", None)
        if scroll is None or not callable(getattr(scroll, "ensureWidgetVisible", None)):
            return
        try:
            scroll.ensureWidgetVisible(widget, 0, 24)
        except TypeError:
            try:
                scroll.ensureWidgetVisible(widget)
            except (RuntimeError, ValueError, TypeError, AttributeError):
                return
        except (RuntimeError, ValueError, AttributeError):
            return
        _pump(self.slicer, cycles=1)

    def _click_step(self, step_num: int) -> None:
        shell = self.cw.shell
        btn = shell._step_buttons[step_num]
        btn.click()
        _pump(self.slicer, cycles=2)

    def _redirect_temp_providers(self, base_dir: Path) -> None:
        """DQA-05 / DQA-10: Redirect EVERY file/dir provider into disposable temp dir."""
        shell = self.cw.shell
        pdf_dir = base_dir / "pdf"
        guide_dir = base_dir / "guide_export"
        win_dir = base_dir / "guide_window"
        clinic_dir = base_dir / "clinic_cases"
        seg_dir = base_dir / "seg_home"
        for folder in (pdf_dir, guide_dir, win_dir, clinic_dir, seg_dir):
            folder.mkdir(parents=True, exist_ok=True)
        shell.pdf_output_dir = pdf_dir
        shell.guide_export_panel.output_dir_provider = lambda: str(guide_dir)
        if getattr(shell, "guide_window_panel", None) is not None:
            shell.guide_window_panel.output_dir_provider = lambda: str(win_dir)
        shell.clinic_case_provider = lambda: None
        os.environ["IVN_CLINIC_CASE_DIR"] = str(clinic_dir)
        os.environ["IVN_SEG_HOME"] = str(seg_dir)

    def _build_telemetry(self, *, status: str) -> Dict[str, Any]:
        degraded = self.shots.any_degraded_viewport() or status in ("partial", "timed_out", "error")
        tier = compute_verification_tier(
            dry_run=False,
            fast_mode=bool(self.args.fast),
            phantom=bool(self.args.phantom),
            degraded=degraded,
        )
        qc_summary: Dict[str, Any] = dict(self.qc_panels)
        qc_summary["case_qc_dashboard_7domain"] = dict(self.dashboard_7domain)
        visible_vi = _collect_visible_ui_strings(self.cw, self.qt, self.auditor) if self.cw is not None else {
            "topbar_and_hud": [],
            "chairside_and_steps": [],
            "qc_and_blocking_banners": [],
        }
        payload: Dict[str, Any] = {
            "schema": SCHEMA_ID,
            "run_id": self.run_id,
            "timestamp_utc": _utc_now_iso(),
            "git_sha": self.git_sha,
            "status": status,
            "dry_run": False,
            "fast_mode": bool(self.args.fast),
            "verification_tier": tier,
            "platform": sys.platform,
            "slicer_version": str(getattr(self.slicer.app, "applicationVersion", "unknown")),
            "cases_tested": list(self.args.cases_tuple),
            "window_geometry": _local_geometry(self.cw) if self.cw is not None else None,
            "screenshots": list(self.shots.entries),
            "action_timings_ms": list(self.freeze.timings),
            "ui_freeze_alerts": list(self.freeze.alerts),
            "freeze_threshold_ms": FREEZE_THRESHOLD_MS,
            "error_counters": dict(self.error_counters),
            "qc_panels_exercised": qc_summary,
            "personas": dict(self.personas),
            "visible_vietnamese_strings": visible_vi,
            "phi_f06_audit": self.auditor.summary(),
            "overall_passed": False,
        }
        payload["overall_passed"] = evaluate_overall_passed(payload)
        return payload

    def _flush_telemetry(self, *, status: str) -> Dict[str, Any]:
        payload = self._build_telemetry(status=status)
        atomic_write_json(self.out_dir / "telemetry.json", payload)
        return payload

    def _confirm_l8_seed(self, pose: Any) -> None:
        shell = self.cw.shell
        self._click_step(5)
        rsp = shell.real_seed_panel
        for sp, val in zip(rsp.platform + rsp.axis, (*pose.platform_lps, *pose.axis_lps)):
            sp.setValue(float(val))
        rsp.diameter.setValue(float(pose.diameter_mm))
        rsp.length.setValue(float(pose.length_mm))
        self._run_timed(f"{self._active_persona}.{self._active_case}.confirm_l8_seed", rsp.button.click)
        _pump(self.slicer, cycles=2)

    def _run_custom_rim_e2e(self, guide: Any, pose: Any, key: str) -> bool:
        """Draw >=4 CCW custom-rim points on real_lower IOS, run insertion, and assert clear."""
        from ivn.frames import lps_to_ras_points

        verts_lps, faces = guide._registered_mesh()
        selected_lps = _select_custom_rim_centroids_lps(verts_lps, faces, pose)
        selected_ras = lps_to_ras_points(selected_lps)
        draw_btn = guide.draw_rim_button
        clear_btn = guide.clear_rim_button
        draw_btn.click()
        place = getattr(guide, "_place", None)
        if place is not None and callable(getattr(place, "setPlaceModeEnabled", None)):
            place.setPlaceModeEnabled(False)
        rim_node = guide.rim.currentNode()
        if rim_node is None:
            raise AssertionError("custom_rim_e2e: draw_rim_button did not create a rim node")
        primary_error: Optional[BaseException] = None
        try:
            try:
                import vtk as _vtk  # type: ignore[import-not-found]

                vec_cls = getattr(_vtk, "vtkVector3d", None)
            except ImportError:
                vec_cls = None
            for pt_ras in selected_ras:
                coord = (
                    vec_cls(float(pt_ras[0]), float(pt_ras[1]), float(pt_ras[2]))
                    if callable(vec_cls)
                    else (float(pt_ras[0]), float(pt_ras[1]), float(pt_ras[2]))
                )
                added = rim_node.AddControlPointWorld(coord)
                if added is not None and int(added) < 0:
                    raise AssertionError("custom_rim_e2e: AddControlPointWorld rejected point")
            self._run_timed(
                f"persona_a.{key}.custom_rim_insertion",
                guide.insertion_button.click,
                wait_fn=lambda: _wait_until(
                    self.slicer,
                    lambda: getattr(guide, "_insertion_job", None) is None,
                    f"{key}: wait custom rim insertion",
                    timeout=self.args.step_timeout,
                ),
            )
            _pump(self.slicer, cycles=2)
            ins_txt = str(_qt_attr_value(getattr(guide, "insertion_status", None), "text", "") or "")
            self._record_qc("custom_rim_e2e", key, ins_txt)
            if "vượt ra ngoài vùng lưới IOS" in ins_txt:
                raise AssertionError(f"custom_rim_e2e: rim rejected as out of IOS crop: {ins_txt[:180]}")
            if "BLOCKED" in ins_txt:
                if "Vùng lẹm cần block-out" not in ins_txt:
                    raise AssertionError(f"custom_rim_e2e: unexpected BLOCKED insertion status: {ins_txt[:180]}")
            elif "ESTIMATED" not in ins_txt:
                raise AssertionError(f"custom_rim_e2e: unexpected insertion status: {ins_txt[:180]}")
            return True
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            try:
                clear_btn.click()
                _pump(self.slicer, cycles=1)
                scene = self.slicer.mrmlScene
                still_bound = guide.rim.currentNode() is not None
                still_present = bool(scene.IsNodePresent(rim_node))
                remaining_pts = int(rim_node.GetNumberOfControlPoints()) if still_present else 0
                if still_bound or (still_present and remaining_pts != 0):
                    raise AssertionError(
                        "custom_rim_e2e: clear_rim_button left rim attached or populated "
                        f"(bound={still_bound}, present={still_present}, pts={remaining_pts})"
                    )
            except BaseException:
                if primary_error is None:
                    raise

    def _run_persona_a_case(self, key: str, *, is_first: bool) -> Dict[str, bool]:
        from ImplantVNLib.ui.case_qc_dashboard import build_case_qc_dashboard_state
        from slicer_e2e_real_chain import _drag_pose
        from slicer_sinus_graft_check import _air_seeds, _mark
        from slicer_multi_implant_check import _inputs as multi_inputs
        sinus_step = importlib.import_module("ImplantVNLib.logic.sinus_step")
        from ImplantVNLib.logic.mrml_bridge import model_node_from_mesh_lps
        from slicer_l5_widgets_check import _add_points

        shell = self.cw.shell
        chrome = self.cw.chrome
        self._active_persona = "persona_a"
        self._active_case = key
        self._active_layout = "FourUp"
        checks: Dict[str, bool] = {}

        shell_wait_timeout = max(180.0, float(self.args.step_timeout))
        wait_shell = getattr(shell, "wait_async", None)
        shell_wait_fn = (
            (lambda: wait_shell(timeout_s=shell_wait_timeout))
            if callable(wait_shell)
            else None
        )
        if is_first:
            if key == "real_lower" and chrome.welcome.open_lower_btn.enabled:
                self._run_timed(
                    f"persona_a.{key}.open_case",
                    chrome.welcome.open_lower_btn.click,
                    wait_fn=shell_wait_fn,
                )
            else:
                self._run_timed(
                    f"persona_a.{key}.open_case",
                    lambda: shell.open_case(key),
                    wait_fn=shell_wait_fn,
                )
        else:
            self._run_timed(
                f"persona_a.{key}.open_case",
                lambda: shell.open_case(key),
                wait_fn=shell_wait_fn,
            )
        _pump(self.slicer, cycles=3)

        reg = shell.reg_panel
        reg_wait_timeout = max(180.0, float(self.args.step_timeout))
        if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
            reg.wait_auto(timeout_s=reg_wait_timeout)
            _pump(self.slicer, cycles=2)
        if reg.last_proposal is None and reg._auto_btn.enabled:
            self._run_timed(f"persona_a.{key}.auto_reg", reg._auto_btn.click)
            if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
                reg.wait_auto(timeout_s=reg_wait_timeout)
            _pump(self.slicer, cycles=2)
        checks["loaded_and_registered"] = bool(
            getattr(shell.session.demo_bundle, "case_key", None) == key
            and reg.last_proposal is not None
            and reg.last_proposal.status == "ESTIMATED"
            and reg._model is not None
            and reg._model.GetParentTransformNode() is not None
        )
        if key == "real_lower":
            self._capture("02_persona_a_real_lower_intake_fourup.png")

        # Switch to Full 9-step mode if still in Basic 4-step mode
        if not shell.chairside.advanced.checked:
            self._run_timed(f"persona_a.{key}.toggle_full_mode", chrome.topbar.mode_toggle_btn.click)
            _pump(self.slicer, cycles=2)

        # Mandible Step 3 canal + fail-closed lateral sinus window check (DQA-04)
        if key == "real_lower":
            self._click_step(3)
            sinus = shell.sinus_panel
            if sinus._draft is not None:
                sinus._draft.collapsed = False
                _pump(self.slicer, cycles=2)
            if sinus._window_box is not None and sinus._window_box.enabled and sinus._window_run_button.enabled:
                self._run_timed(f"persona_a.{key}.lateral_window_mandible", sinus._window_run_button.click)
            status_txt = str(getattr(sinus._window_status, "text", "") or "")
            checks["mandible_lateral_window_fail_closed"] = bool(
                (sinus._window_box is not None and not sinus._window_box.enabled)
                or ("NON_MAXILLA_OR_AXIS" in status_txt)
            )
            self._record_qc("lateral_sinus", key, status_txt or "BLOCKED")
            self._capture("03_persona_a_real_lower_step3_canal_3d.png")

        # Step 4 reg -> Step 7 drag pose -> Step 5 L8 seed confirm (DQA-03: BEFORE real_upper sinus QC!)
        self._click_step(4)
        if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
            reg.wait_auto(timeout_s=reg_wait_timeout)
            _pump(self.slicer, cycles=2)
        if reg.last_proposal is None and reg._auto_btn.enabled:
            self._run_timed(f"persona_a.{key}.auto_reg_step4", reg._auto_btn.click)
            if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
                reg.wait_auto(timeout_s=reg_wait_timeout)
            _pump(self.slicer, cycles=2)
            checks["loaded_and_registered"] = bool(
                getattr(shell.session.demo_bundle, "case_key", None) == key
                and reg.last_proposal is not None
                and reg.last_proposal.status == "ESTIMATED"
                and reg._model is not None
                and reg._model.GetParentTransformNode() is not None
            )
        if getattr(reg, "auto_busy", False):
            raise TimeoutError(f"{key}: auto-registration still busy before _drag_pose")
        checks["loaded_and_registered"] = bool(
            getattr(shell.session.demo_bundle, "case_key", None) == key
            and reg.last_proposal is not None
            and reg.last_proposal.status == "ESTIMATED"
            and reg._model is not None
            and reg._model.GetParentTransformNode() is not None
        )
        if not checks["loaded_and_registered"]:
            reg_status_txt = self.auditor.sanitize_text(str(_qt_attr_value(getattr(reg, "_status", None), "text", "") or "")[:180])
            raise AssertionError(
                f"{key}: registration missing/unapplied before _drag_pose "
                f"(status={getattr(reg.last_proposal, 'status', None)}, "
                f"has_model={reg._model is not None}, "
                f"has_tf={reg._model is not None and reg._model.GetParentTransformNode() is not None}, "
                f"msg={reg_status_txt})"
            )
        self._click_step(7)
        editor = shell.implant_edit_panel.editor
        pose = self._run_timed(
            f"persona_a.{key}.drag_pose",
            lambda: _drag_pose(shell, reg._model),
            wait_fn=lambda: _wait_until(
                self.slicer,
                lambda: (not editor.pending) and bool(editor.report_is_current),
                f"{key}: wait pose report",
                timeout=self.args.step_timeout,
            ),
        )
        self._confirm_l8_seed(pose)
        rg_before_step7 = (
            len(shell.session.gate.graph.log),
            {aid: (art.state, art.version) for aid, art in shell.session.gate.graph.a.items()},
        )
        self._click_step(7)
        editor = shell.implant_edit_panel.editor
        rg_after_step7 = (
            len(shell.session.gate.graph.log),
            {aid: (art.state, art.version) for aid, art in shell.session.gate.graph.a.items()},
        )
        # S2-1: Demo mode keeps a non-mutating preview_only=True editor even after L8 seed confirm.
        demo_preview_ok = (not shell.session.demo_mode) or (
            editor is not None
            and editor.preview_only is True
            and rg_after_step7 == rg_before_step7
        )
        # DQA-04: editor.current_pose.catalog_ref (NOT editor.catalog_ref)
        checks["l8_seed_unlocked_editor"] = bool(
            shell.session.real_seed is not None
            and editor is not None
            and editor.current_pose.catalog_ref is None
            and demo_preview_ok
        )

        # Step 5 MPR follow & F06 GV profile (switch to Step 5 so shot 04 differs from Step 7 shot 05)
        if key == "real_lower":
            self._click_step(5)
        rmp = shell.reslice_measure_panel
        if hasattr(rmp, "follow") and not rmp.follow.checked:
            rmp.follow.setChecked(True)
        if hasattr(rmp, "profile_button") and rmp.profile_button.enabled:
            self._run_timed(f"persona_a.{key}.gv_profile", rmp.profile_button.click)
            _pump(self.slicer, cycles=2)
        if key == "real_lower":
            self._scroll_widget_into_view(getattr(rmp, "profile", None) or getattr(rmp, "profile_button", None))
            self._capture("04_persona_a_real_lower_step4_reg_step5_mpr.png")

        # DQA-03: On real_upper, run Step 3 maxillary sinus segmentation + QC #3 AFTER _drag_pose & L8 seed!
        if key == "real_upper":
            self._click_step(3)
            sinus = shell.sinus_panel
            # Expand _draft BEFORE sinus_run so _toggle_draft -> _invalidate() never wipes the preview/result.
            if sinus._draft is not None:
                sinus._draft.collapsed = False
                _pump(self.slicer, cycles=2)
            _mark(sinus, "site", sinus._site_button, pose.platform_lps)
            vol = sinus_step.volume_from_mrml(sinus._volume)
            seeds = _air_seeds(vol, pose, sinus._preset)
            _mark(sinus, "seed", sinus._seed_button, seeds[0])
            self._run_timed(
                f"persona_a.{key}.sinus_run",
                sinus._run.click,
                wait_fn=getattr(sinus, "wait_sinus", None),
            )
            _pump(self.slicer, cycles=2)
            # DQA-04: assert rbh_status != "PASS" and no numeric clearance shown
            rbh_ok = (
                sinus.result is not None
                and str(sinus.result.rbh_status) != "PASS"
                and sinus.result.rbh_lower_bound_after_budget_mm is None
            )
            sinus._window_width.setText("8")
            sinus._window_height.setText("6")
            sinus._window_corner_radius.setText("1.5")
            sinus._window_wall_thickness.setText("1.8")
            win_box_enabled = sinus._window_box is not None and bool(_qt_attr_value(sinus._window_box, "enabled", False))
            win_btn_enabled = sinus._window_run_button is not None and bool(_qt_attr_value(sinus._window_run_button, "enabled", False))
            if win_box_enabled and win_btn_enabled:
                self._run_timed(f"persona_a.{key}.lateral_window_maxilla", sinus._window_run_button.click)
                _pump(self.slicer, cycles=2)
            win_txt = str(_qt_attr_value(sinus._window_status, "text", "") or "")
            win_err = getattr(sinus, "lateral_window_qc_error", None)
            checks["maxilla_sinus_and_lateral_window_fail_closed"] = bool(
                rbh_ok
                and win_box_enabled
                and win_btn_enabled
                and win_err == "MISSING_CERTIFIED_FLOOR"
                and ("UNKNOWN" in win_txt)
                and ("chưa có sàn xoang đã chứng nhận" in win_txt)
            )
            if not checks["maxilla_sinus_and_lateral_window_fail_closed"]:
                if len(self.error_counters["sanitized_error_samples"]) < 12:
                    self.error_counters["sanitized_error_samples"].append(
                        self.auditor.sanitize_text(
                            f"{key}:lateral_window_fail(rbh_ok={rbh_ok},box={win_box_enabled},"
                            f"btn={win_btn_enabled},err={win_err},msg={win_txt[:120]})"
                        )
                    )
            self._record_qc("lateral_sinus", key, win_txt or "UNKNOWN")
            self._scroll_widget_into_view(getattr(sinus, "_window_status", None) or getattr(sinus, "_window_box", None))
            self._capture("11_persona_a_real_upper_step3_sinus_lateral_window_qc.png")

        # Step 7 QC #4 Primary Stability
        self._click_step(7)
        ie = shell.implant_edit_panel
        ie.torque_edit.setText("38,5")
        ie.isq_edit.setText("72")
        ie.parafunction_check.setChecked(False)
        ie.major_graft_check.setChecked(False)
        self._run_timed(f"persona_a.{key}.primary_stability_qc", ie.stability_btn.click)
        _pump(self.slicer, cycles=2)
        stab_txt = str(getattr(ie.primary_stability_label, "text", "") or "")
        checks["primary_stability_qc"] = bool(stab_txt)
        self._record_qc("primary_stability", key, stab_txt)
        if key == "real_lower":
            self._scroll_widget_into_view(getattr(ie, "primary_stability_label", None) or getattr(ie, "stability_btn", None))
            self._capture("05_persona_a_real_lower_step7_implant_stability_qc.png")

        # Step 6 ProstheticPanel: QCs #5 (Custom Abutment), #1 (C-I Ratio), #9 (Print Readiness on real_lower)
        self._click_step(6)
        pro = shell.prosthetic_panel
        pro.cement_spin.setValue(0.05)
        pro.channel_d_spin.setValue(2.0)
        self._run_timed(
            f"persona_a.{key}.tibase_custom_abutment",
            pro.tibase_btn.click,
            wait_fn=getattr(pro, "wait_tibase", None),
        )
        _pump(self.slicer, cycles=2)
        abt_txt = str(getattr(pro.custom_abutment_qc_label, "text", "") or "")
        self._record_qc("custom_abutment", key, abt_txt)
        pro.draft_box.collapsed = False
        _pump(self.slicer, cycles=2)
        self._run_timed(
            f"persona_a.{key}.crown_ci_ratio",
            pro.collision_btn.click,
            wait_fn=getattr(pro, "wait_collision", None),
        )
        _pump(self.slicer, cycles=2)
        ci_txt = str(getattr(pro.ci_ratio_label, "text", "") or "")
        self._record_qc("crown_implant_ratio", key, ci_txt)
        if key == "real_lower":
            if not self.args.fast:
                pro.wall_spin.setValue(1.5)
                self._run_timed(
                    f"persona_a.{key}.print_hollow_qc",
                    pro.print_btn.click,
                    wait_fn=lambda: _wait_until(
                        self.slicer,
                        lambda: pro._print_future is None,
                        f"{key}: wait print hollowing",
                        timeout=self.args.step_timeout,
                    ),
                )
                print_txt = str(getattr(pro.print_label, "text", "") or "")
                self._record_qc("print_readiness", key, print_txt)
            else:
                self._record_qc("print_readiness", key, "SKIPPED_FAST")
            _step6_lbl = (getattr(pro, "print_label", None) if not self.args.fast else None) or getattr(pro, "ci_ratio_label", None) or getattr(pro, "custom_abutment_qc_label", None)
            self._scroll_widget_into_view(_step6_lbl)
            self._capture("06_persona_a_real_lower_step6_crown_ci_abutment_print_qc.png")

        # T4: Multi-Implant & Bridge (QCs #6 & #8) on real_lower only
        if key == "real_lower":
            self._click_step(7)
            saved_pose = ie.editor.current_pose
            if hasattr(ie, "open_multi"):
                opened = ie.open_multi()
            else:
                ie.multi_box.collapsed = False
                opened = ie.multi_panel is not None
            _pump(self.slicer, cycles=2)
            mp = ie.multi_panel
            if not opened or mp is None:
                raise AssertionError("MultiImplantPanel failed to open in Step 7")
            checks["multi_implant_opened"] = True
            temp_nodes: List[Any] = []
            try:
                rows, points, surfaces, values = multi_inputs(shell.session.demo_bundle)
                sim_idx = mp.kit.findData("simulation")
                if sim_idx >= 0:
                    mp.kit.setCurrentIndex(sim_idx)
                for row in rows:
                    ie.editor.set_platform(row.pose.platform_lps)
                    ie.editor.set_tip(row.pose.apex_lps)
                    ie.editor.flush()
                    fdi_idx = mp.fdi.findData(row.fdi)
                    if fdi_idx >= 0:
                        mp.fdi.setCurrentIndex(fdi_idx)
                    mp.add_button.click()
                    _pump(self.slicer, cycles=1)
                mp.fields["height"].setText(str(values["height"]))
                scene = self.slicer.mrmlScene
                for pname, coords in points.items():
                    node = scene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", pname)
                    node.SetSaveWithScene(False)
                    _add_points(node, coords)
                    temp_nodes.append(node)
                    mp.nodes[pname].setCurrentNode(node)
                for sname, mesh in surfaces.items():
                    node = model_node_from_mesh_lps(*mesh, name=sname)
                    node.SetSaveWithScene(False)
                    temp_nodes.append(node)
                    mp.nodes[sname].setCurrentNode(node)
                self._run_timed(
                    f"persona_a.{key}.multi_papilla_qc",
                    mp.evaluate_button.click,
                    wait_fn=lambda: _wait_until(
                        self.slicer,
                        lambda: (mp.step.future is None) and (mp._papilla_future is None),
                        f"{key}: wait papilla qc",
                        timeout=self.args.step_timeout,
                    ),
                )
                self._record_qc("papilla_platform", key, str(getattr(mp.papilla_label, "text", "") or ""))
                if not self.args.fast:
                    mp.bridge_box.collapsed = False
                    mp.confirm.setChecked(True)
                    self._run_timed(
                        f"persona_a.{key}.multi_bridge_qc",
                        mp.preview_button.click,
                        wait_fn=lambda: _wait_until(
                            self.slicer,
                            lambda: mp.step.future is None,
                            f"{key}: wait bridge preview",
                            timeout=self.args.step_timeout,
                        ),
                    )
                    self._record_qc("bridge_biomechanics", key, str(getattr(mp.status, "text", "") or ""))
                else:
                    self._record_qc("bridge_biomechanics", key, "SKIPPED_FAST")
                self._scroll_widget_into_view(getattr(mp, "papilla_label", None) or getattr(mp, "bridge_box", None))
                self._capture("07_persona_a_real_lower_step7_multi_papilla_bridge_qc.png")
            finally:
                scene = self.slicer.mrmlScene
                try:
                    clear_rows = getattr(mp, "_clear_rows", None)
                    if callable(clear_rows):
                        clear_rows()
                finally:
                    if getattr(shell.session, "multi_implant_drafts", ()):
                        shell.session.multi_implant_drafts = ()
                    for node in temp_nodes:
                        if scene.IsNodePresent(node):
                            scene.RemoveNode(node)
                ie.multi_box.collapsed = True
                _pump(self.slicer, cycles=2)
                ie.editor.set_platform(saved_pose.platform_lps)
                ie.editor.set_tip(saved_pose.apex_lps)
                ie.editor.flush()
                _pump(self.slicer, cycles=2)

        # Step 7 QC #2 Drill Sequence (TopBar 1-click)
        self._click_step(7)
        self._run_timed(f"persona_a.{key}.open_drill_protocol", chrome.topbar.drill_btn.click)
        _pump(self.slicer, cycles=2)
        guide = shell.guide_export_panel
        dp = guide.drill_panel
        if dp is not None and _qt_int(dp.table, "rowCount", 0) >= 2:
            dp.table.setCurrentCell(1, 0)
            _pump(self.slicer, cycles=2)
        drill_txt = str(getattr(dp.status, "text", "") or "") if dp is not None else "UNKNOWN"
        self._record_qc("drill_sequence", key, drill_txt)
        if key == "real_lower":
            self._scroll_widget_into_view(
                getattr(dp, "status", None) if dp is not None else getattr(guide, "drill_box", None)
            )
            self._capture("08_persona_a_real_lower_step7_drill_sequence_3d_collar.png")

        # Step 7 Custom-Rim E2E (real_lower only, before automatic guide_insertion)
        if key == "real_lower":
            if self.args.fast:
                self._record_qc("custom_rim_e2e", key, "SKIPPED_FAST")
            elif (
                getattr(guide, "draw_rim_button", None) is not None
                and getattr(guide, "clear_rim_button", None) is not None
            ):
                checks["custom_rim_e2e_ok"] = self._run_custom_rim_e2e(guide, ie.editor.current_pose, key)

        # Step 7 Guide Insertion, Sleeve Check & Preview (QC #7 Guide Sleeve Fit)
        if guide.insertion_button.enabled:
            self._run_timed(
                f"persona_a.{key}.guide_insertion",
                guide.insertion_button.click,
                wait_fn=lambda: _wait_until(
                    self.slicer,
                    lambda: guide._insertion_job is None,
                    f"{key}: wait insertion",
                    timeout=self.args.step_timeout,
                ),
            )
        if guide.sleeve_check_button.enabled:
            self._run_timed(f"persona_a.{key}.sleeve_check", guide.sleeve_check_button.click)
            _pump(self.slicer, cycles=1)
        _wait_until(
            self.slicer,
            lambda: (guide._preview_future is None) and (getattr(guide, "_suggestion_job", None) is None),
            f"{key}: wait idle before guide preview",
            timeout=self.args.step_timeout,
        )
        self._run_timed(
            f"persona_a.{key}.guide_preview",
            guide.preview_button.click,
            wait_fn=lambda: _wait_until(
                self.slicer,
                lambda: guide._preview_future is None,
                f"{key}: wait guide preview",
                timeout=self.args.step_timeout,
            ),
        )
        sleeve_txt = str(getattr(guide.sleeve_fit_qc_status, "text", "") or "")
        self._record_qc("guide_sleeve_fit", key, sleeve_txt)
        preview_disp = (
            guide.preview_node.GetDisplayNode()
            if guide.preview_node is not None and callable(getattr(guide.preview_node, "GetDisplayNode", None))
            else None
        )
        checks["guide_preview_visible"] = bool(
            guide.last_preview is not None
            and preview_disp is not None
            and callable(getattr(preview_disp, "GetVisibility", None))
            and preview_disp.GetVisibility() == 1
        )
        if not checks["guide_preview_visible"]:
            g_status_txt = self.auditor.sanitize_text(str(_qt_attr_value(getattr(guide, "status", None), "text", "") or "")[:180])
            ins_status_txt = self.auditor.sanitize_text(str(_qt_attr_value(getattr(guide, "insertion_status", None), "text", "") or "")[:180])
            detail = g_status_txt or ins_status_txt
            if len(self.error_counters["sanitized_error_samples"]) < 12:
                self.error_counters["sanitized_error_samples"].append(f"{key}:guide_preview_hidden:{detail}")
        layout_target = "OneUp3D" if key == "real_lower" else "Conventional"
        if layout_target in chrome.topbar.layout_buttons:
            chrome.topbar.layout_buttons[layout_target].click()
            self._active_layout = layout_target
            _pump(self.slicer, cycles=2)
        if key == "real_lower":
            self._capture("09_persona_a_real_lower_step7_guide_preview_sleeve_qc.png")
        else:
            self._capture("12_persona_a_real_upper_step7_guide_preview_3d.png")
        if "FourUp" in chrome.topbar.layout_buttons:
            chrome.topbar.layout_buttons["FourUp"].click()
            self._active_layout = "FourUp"
            _pump(self.slicer, cycles=2)

        # Step 9 Draft PDF via StudioChrome TopBar & Audit tab + 7-domain QC dashboard
        self._click_step(9)
        self._run_timed(
            f"persona_a.{key}.export_draft_pdf",
            chrome.topbar.pdf_btn.click,
            wait_fn=shell_wait_fn,
        )
        _pump(self.slicer, cycles=2)
        pdf_path = Path(shell.pdf_output_dir) / f"report_{key}_DRAFT.pdf"
        pdf_ok = False
        if pdf_path.is_file():
            raw_pdf = pdf_path.read_bytes()
            pdf_ok = raw_pdf.startswith(b"%PDF-") and raw_pdf.rstrip().endswith(b"%%EOF")
        no_auto_approve = (not shell.session.gate.can_export_report()) and all(
            shell.session.gate.step_status(i).state != "approved" for i in range(1, 10)
        )
        checks["draft_pdf_without_auto_approval"] = bool(pdf_ok and no_auto_approve)

        qc_btn = getattr(chrome.topbar, "qc_btn", None)
        qc_btn_clicked = False
        if qc_btn is not None and getattr(qc_btn, "enabled", False):
            self._run_timed(f"persona_a.{key}.open_qc_dashboard", qc_btn.click)
            qc_btn_clicked = True
            _pump(self.slicer, cycles=2)
        if hasattr(shell, "_tabs") and shell._tabs is not None and _qt_int(shell._tabs, "count", 0) >= 2:
            qc_dash_obj = getattr(shell, "qc_dashboard", None) or getattr(chrome, "qc_dashboard", None)
            dash_w = getattr(qc_dash_obj, "widget", None)
            is_win_fn = getattr(dash_w, "isWindow", None) if dash_w is not None else None
            dash_standalone = bool(
                dash_w is not None
                and callable(is_win_fn)
                and is_win_fn()
                and getattr(dash_w, "visible", False)
            )
            if (not qc_btn_clicked or _qt_int(shell._tabs, "currentIndex", -1) != 1) and not dash_standalone:
                shell._tabs.setCurrentIndex(1)
                _pump(self.slicer, cycles=1)
            if dash_w is None and hasattr(shell.root_widget, "findChild") and hasattr(self.qt, "QFrame"):
                dash_w = shell.root_widget.findChild(self.qt.QFrame, "DibixCaseQcDashboard")
            dash_visible = bool(dash_w is not None and getattr(dash_w, "visible", False))
            if qc_btn_clicked:
                checks["qc_dashboard_topbar_visible"] = dash_visible
            badge_lbl = getattr(qc_dash_obj, "overall_badge", None)
            if badge_lbl is None and dash_w is not None and hasattr(dash_w, "findChild") and hasattr(self.qt, "QLabel"):
                badge_lbl = dash_w.findChild(self.qt.QLabel, "dibixQcOverallBadge")
            if badge_lbl is not None:
                self._record_qc("qc_dashboard_widget", key, str(getattr(badge_lbl, "text", "") or ""))
            elif qc_btn_clicked:
                self._record_qc("qc_dashboard_widget", key, "ESTIMATED" if dash_visible else "UNKNOWN")
            if key == "real_lower":
                self._capture("10_persona_a_real_lower_step9_draft_report_and_audit_tab.png")
            if dash_standalone and dash_w is not None and getattr(dash_w, "visible", False):
                dash_w.close()
                _pump(self.slicer, cycles=1)
            shell._tabs.setCurrentIndex(0)
            _pump(self.slicer, cycles=1)
        dash = build_case_qc_dashboard_state(
            shell.session,
            actor=shell._actor_id(),
            drilling_sequence_provider=shell._provide_drilling_sequence,
        )
        self.dashboard_7domain[key] = str(dash.overall_status)

        # DoD #7: Save -> clear -> reopen -> wait_auto -> verify seed/pose -> nudge +0.3 mm -> zero auto-approval
        if key == "real_lower":
            import numpy as np

            sess_path = self.work_root / "dod7_roundtrip.ivnsess.json"
            dod7_ok = False
            try:
                self._click_step(7)
                pre_save_seed = shell.session.real_seed
                pre_save_pose = shell.session.current_real_pose()
                saved_path = Path(
                    self._run_timed(
                        f"persona_a.{key}.dod7_save_session",
                        lambda: shell.session_panel.save(sess_path),
                    )
                )
                saved_json_obj = (
                    json.loads(saved_path.read_text(encoding="utf-8-sig"))
                    if saved_path.is_file()
                    else None
                )
                saved_ok = isinstance(saved_json_obj, dict)

                self.slicer.mrmlScene.Clear(0)
                _pump(self.slicer, cycles=3)

                open_ui_path = getattr(shell.session_panel, "open_path", None)
                self._run_timed(
                    f"persona_a.{key}.dod7_reopen_session",
                    (lambda: open_ui_path(saved_path)) if callable(open_ui_path) else (lambda: shell.session_panel.open(saved_path)),
                    wait_fn=shell_wait_fn if callable(open_ui_path) else None,
                )
                _pump(self.slicer, cycles=3)
                reg_after = shell.reg_panel
                if getattr(reg_after, "auto_busy", False) and hasattr(reg_after, "wait_auto"):
                    reg_after.wait_auto(timeout_s=reg_wait_timeout)
                    _pump(self.slicer, cycles=2)

                reopened_case_ok = bool(
                    getattr(shell.session.demo_bundle, "case_key", None) == key
                    and shell.session.demo_mode is True
                )
                reopened_seed = shell.session.real_seed
                reopened_pose = shell.session.current_real_pose()
                pose_restored_ok = bool(
                    pre_save_seed is not None
                    and reopened_seed is not None
                    and pre_save_pose is not None
                    and reopened_pose is not None
                    and np.allclose(reopened_seed.platform_lps, pre_save_seed.platform_lps, atol=1e-4)
                    and np.allclose(reopened_seed.axis_lps, pre_save_seed.axis_lps, atol=1e-4)
                    and np.allclose(reopened_pose.platform_lps, pre_save_pose.platform_lps, atol=1e-4)
                    and np.allclose(reopened_pose.axis_lps, pre_save_pose.axis_lps, atol=1e-4)
                )

                self._click_step(7)
                edit_editor = shell.implant_edit_panel.editor
                pose_edited_ok = False
                if edit_editor is not None and reopened_pose is not None:
                    base_plat = np.asarray(edit_editor.current_pose.platform_lps, dtype=float)
                    target_plat = base_plat + np.array([0.3, 0.0, 0.0], dtype=float)
                    edit_editor.set_platform(target_plat.tolist())
                    edit_editor.flush()
                    _pump(self.slicer, cycles=2)
                    updated_pose = edit_editor.current_pose
                    delta_x = float(updated_pose.platform_lps[0] - base_plat[0])
                    pose_edited_ok = bool(
                        np.allclose(updated_pose.platform_lps, target_plat, atol=1e-3)
                        and abs(delta_x - 0.3) <= 1e-2
                    )
                no_auto_approve_after_edit = (not shell.session.gate.can_export_report()) and all(
                    shell.session.gate.step_status(i).state != "approved" for i in range(1, 10)
                )
                dod7_ok = bool(
                    saved_ok
                    and reopened_case_ok
                    and pose_restored_ok
                    and pose_edited_ok
                    and no_auto_approve_after_edit
                )
                self._record_qc("session_roundtrip_dod7", key, "PASS" if dod7_ok else "FAIL")
            except Exception as exc:  # noqa: BLE001
                dod7_ok = False
                self._record_qc("session_roundtrip_dod7", key, f"FAIL:{type(exc).__name__}")
                _LOGGER.debug("persona_a.dod7_roundtrip failed (%s)", type(exc).__name__)
            finally:
                try:
                    if sess_path.is_file():
                        sess_path.unlink()
                except OSError as exc:
                    _LOGGER.debug("persona_a.dod7_roundtrip cleanup skipped (%s)", type(exc).__name__)
            checks["dod7_session_save_reopen_edit"] = dod7_ok
        return checks

    def _run_persona_b(self, key: str) -> None:
        """DQA-10 & T4: Fail-closed hurried clinician test on real_lower only."""
        from ImplantVNLib.logic.workflow_gate import WorkflowGateError

        shell = self.cw.shell
        chrome = self.cw.chrome
        self._active_persona = "persona_b"
        self._active_case = key
        self._active_layout = "FourUp"

        if getattr(shell.session.demo_bundle, "case_key", None) != key:
            wait_shell = getattr(shell, "wait_async", None)
            self._run_timed(
                f"persona_b.{key}.reopen_case",
                lambda: shell.open_case(key),
                wait_fn=(lambda: wait_shell(timeout_s=max(180.0, float(self.args.step_timeout)))) if callable(wait_shell) else None,
            )
            _pump(self.slicer, cycles=2)

        pb_dir = self.work_root / "persona_b_isolated"
        pb_dir.mkdir(parents=True, exist_ok=True)
        shell.pdf_output_dir = pb_dir
        shell.guide_export_panel.output_dir_provider = lambda: str(pb_dir)
        if getattr(shell, "guide_window_panel", None) is not None:
            shell.guide_window_panel.output_dir_provider = lambda: str(pb_dir)

        try:
            self._run_timed(f"persona_b.{key}.switch_audit_mode", lambda: shell.set_workflow_mode("audit"))
            _pump(self.slicer, cycles=2)

            # DQA-10: verify case still open & demo_mode is False (reopen via open_case if closed)
            if shell.session.demo_bundle is None:
                wait_shell = getattr(shell, "wait_async", None)
                self._run_timed(
                    f"persona_b.{key}.reopen_in_audit",
                    lambda: shell.open_case(key),
                    wait_fn=(lambda: wait_shell(timeout_s=max(180.0, float(self.args.step_timeout)))) if callable(wait_shell) else None,
                )
                _pump(self.slicer, cycles=2)
            audit_active = (shell.session.demo_mode is False) and (
                getattr(shell.session.demo_bundle, "case_key", None) == key
            )

            # Attempt locked step jump to Step 7 and Step 9
            shell._step_buttons[7].click()
            _pump(self.slicer, cycles=1)
            shell._step_buttons[9].click()
            _pump(self.slicer, cycles=1)
            locked_upstream = bool(audit_active and shell.session.current_step != 9)

            # Attempt Ctrl+P & TopBar export (DQA-04: check shell._status_label.text)
            ctrl_p_ret = chrome.dispatch_shortcut("Ctrl+P")
            _pump(self.slicer, cycles=1)
            status_after_ctrl_p = str(shell._status_label.text or "")
            topbar_blocked = bool(
                (not chrome.topbar.pdf_btn.enabled)
                and (ctrl_p_ret is False)
                and status_after_ctrl_p.startswith("BLOCKED:")
            )

            # Direct calls to export handlers must fail closed
            chrome.export_pdf()
            shell._on_export_pdf()
            shell._on_export_xnav()
            _pump(self.slicer, cycles=1)

            step7_blocked = True
            guide = shell.guide_export_panel
            if guide.export_button.enabled:
                guide.export_button.click()
                _pump(self.slicer, cycles=1)
            try:
                guide.start_package(shell._actor_id())
                step7_blocked = False
            except (WorkflowGateError, Exception):
                step7_blocked = True

            # Patient consultation read-only lock
            pat_idx = shell._mode_combo.findData("patient_consultation")
            clin_idx = shell._mode_combo.findData("clinician")
            patient_blocked = False
            if pat_idx >= 0:
                shell._mode_combo.setCurrentIndex(pat_idx)
                _pump(self.slicer, cycles=1)
                pat_ctrl_p = chrome.dispatch_shortcut("Ctrl+P")
                shell._on_export_pdf()
                _pump(self.slicer, cycles=1)
                patient_blocked = bool(pat_ctrl_p is False)
                if clin_idx >= 0:
                    shell._mode_combo.setCurrentIndex(clin_idx)
                    _pump(self.slicer, cycles=1)

            self._capture("13_persona_b_hurried_audit_shortcut_blocked.png")

            all_files = [p for p in pb_dir.rglob("*") if p.is_file()]
            stl_cnt = sum(1 for p in all_files if p.suffix.lower() == ".stl")
            pdf_cnt = sum(1 for p in all_files if p.suffix.lower() == ".pdf")
            xnav_cnt = sum(1 for p in all_files if p.suffix.lower() not in (".stl", ".pdf"))
            zero_artifacts = len(all_files) == 0

            assertions = {
                "audit_mode_locked_upstream_steps": locked_upstream,
                "topbar_pdf_and_ctrl_p_blocked": topbar_blocked,
                "step7_guide_export_blocked": step7_blocked,
                "step9_pdf_and_xnav_blocked": zero_artifacts,
                "patient_consultation_readonly_blocked": patient_blocked,
                "zero_artifacts_written": zero_artifacts,
            }
            self.personas["persona_b_hurried"] = {
                "passed": all(assertions.values()),
                "stl_files_written": stl_cnt,
                "pdf_files_written": pdf_cnt,
                "xnav_files_written": xnav_cnt,
                "assertions": assertions,
            }
        finally:
            # DQA-10: Always restore temp providers before Persona C
            self._redirect_temp_providers(self.work_root)

    def _run_persona_c(self, key: str) -> None:
        """T3, T4, DQA-04: Pose drag invalidation, Undo/Redo, trimmed storm, Clear(0) on real_lower."""
        import numpy as np
        from ImplantVNLib.logic.implant_edit import transform_between
        from ImplantVNLib.logic.mrml_bridge import set_linear_transform_from_lps
        from slicer_e2e_real_chain import _drag_pose

        shell = self.cw.shell
        chrome = self.cw.chrome
        self._active_persona = "persona_c"
        self._active_case = key
        self._active_layout = "FourUp"

        self._run_timed(f"persona_c.{key}.switch_demo_mode", lambda: shell.set_workflow_mode("demo"))
        _pump(self.slicer, cycles=2)
        if getattr(shell.session.demo_bundle, "case_key", None) != key:
            wait_shell = getattr(shell, "wait_async", None)
            self._run_timed(
                f"persona_c.{key}.reopen_case",
                lambda: shell.open_case(key),
                wait_fn=(lambda: wait_shell(timeout_s=max(180.0, float(self.args.step_timeout)))) if callable(wait_shell) else None,
            )
            _pump(self.slicer, cycles=2)

        # Ensure Step 4 auto-registration completed with an applied transform before _drag_pose
        # (Persona B reopened real_lower then switched to audit mode, invalidating auto_reg).
        reg = shell.reg_panel
        reg_wait_timeout = max(180.0, float(self.args.step_timeout))
        if shell.session.real_seed is None:
            def _reg_ready() -> bool:
                mdl = getattr(reg, "_model", None)
                prop = getattr(reg, "last_proposal", None)
                has_tf = (
                    mdl is not None
                    and callable(getattr(mdl, "GetParentTransformNode", None))
                    and mdl.GetParentTransformNode() is not None
                )
                return bool(
                    prop is not None
                    and getattr(prop, "status", None) == "ESTIMATED"
                    and has_tf
                )

            if getattr(reg, "auto_busy", False) or not _reg_ready():
                self._click_step(4)
                if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
                    reg.wait_auto(timeout_s=reg_wait_timeout)
                    _pump(self.slicer, cycles=2)
                if (not _reg_ready()) and getattr(reg, "_auto_btn", None) is not None and bool(_qt_attr_value(reg._auto_btn, "enabled", False)):
                    self._run_timed(f"persona_c.{key}.auto_reg_step4", reg._auto_btn.click)
                    if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
                        reg.wait_auto(timeout_s=reg_wait_timeout)
                    _pump(self.slicer, cycles=2)
            if getattr(reg, "auto_busy", False):
                raise TimeoutError(f"persona_c {key}: auto-registration still busy before _drag_pose")
            if not _reg_ready():
                mdl = getattr(reg, "_model", None)
                has_tf = (
                    mdl is not None
                    and callable(getattr(mdl, "GetParentTransformNode", None))
                    and mdl.GetParentTransformNode() is not None
                )
                reg_status_txt = self.auditor.sanitize_text(
                    str(_qt_attr_value(getattr(reg, "_status", None), "text", "") or "")[:180]
                )
                raise AssertionError(
                    f"persona_c {key}: registration missing/unapplied before _drag_pose "
                    f"(status={getattr(getattr(reg, 'last_proposal', None), 'status', None)}, "
                    f"has_model={mdl is not None}, has_tf={has_tf}, msg={reg_status_txt})"
                )

        # Ensure baseline active L8 seed + stability QC + guide preview
        self._click_step(7)
        ie = shell.implant_edit_panel
        editor = ie.editor
        if shell.session.real_seed is None:
            pose = _drag_pose(shell, shell.reg_panel._model)
            _wait_until(self.slicer, lambda: (not editor.pending) and bool(editor.report_is_current), "pc pose", 60.0)
            self._confirm_l8_seed(pose)
            self._click_step(7)
            editor = ie.editor
        if editor is None:
            raise AssertionError("Persona C: editor missing after Step 7")

        if ie.last_primary_stability_qc is None and ie.stability_btn.enabled:
            ie.torque_edit.setText("38,5")
            ie.isq_edit.setText("72")
            ie.stability_btn.click()
            _pump(self.slicer, cycles=1)

        guide = shell.guide_export_panel
        _wait_until(
            self.slicer,
            lambda: (guide._preview_future is None) and (getattr(guide, "_suggestion_job", None) is None),
            "pc idle before preview",
            timeout=self.args.step_timeout,
        )
        if guide.last_preview is None and guide.preview_button.enabled:
            self._run_timed(
                f"persona_c.{key}.baseline_guide_preview",
                guide.preview_button.click,
                wait_fn=lambda: _wait_until(
                    self.slicer,
                    lambda: guide._preview_future is None,
                    "pc baseline preview",
                    timeout=self.args.step_timeout,
                ),
            )

        # Simulate clinician drag (+0.6 mm shift + 3 deg tilt) + size edit
        cur_pose = editor.current_pose
        angle_rad = math.radians(3.0)
        axis = np.asarray(cur_pose.axis_lps, dtype=float)
        tilt = np.array(
            [
                axis[0] * math.cos(angle_rad) - axis[1] * math.sin(angle_rad),
                axis[0] * math.sin(angle_rad) + axis[1] * math.cos(angle_rad),
                axis[2],
            ],
            dtype=float,
        )
        tilt /= max(1e-9, float(np.linalg.norm(tilt)))
        shifted = cur_pose.replaced(
            platform_lps=np.asarray(cur_pose.platform_lps, dtype=float) + np.array([0.6, 0.0, 0.0]),
            axis_lps=tilt,
        )
        set_linear_transform_from_lps(editor.scene.transform_node, transform_between(editor.scene.base_pose, shifted))
        ie.diameter_spin.setValue(float(ie.diameter_spin.value) + 0.5)
        ie.length_spin.setValue(max(6.0, float(ie.length_spin.value) - 1.5))
        editor.flush()
        _pump(self.slicer, cycles=3)
        edited_pose = editor.current_pose

        guide_cleared = (guide.last_preview is None) and (guide.preview_node is None)
        sleeve_cleared = (guide.last_sleeve_fit_qc is None) and (
            "PASS" not in str(getattr(guide.sleeve_fit_qc_status, "text", "") or "")
        )
        stab_cleared = (ie.last_primary_stability_qc is None) and (
            str(getattr(ie.primary_stability_label, "text", "") or "") == ""
        )
        pro = shell.prosthetic_panel
        pro.refresh()
        _pump(self.slicer, cycles=1)
        pro_cleared = (pro.last_ci_ratio_qc is None) and (pro.last_custom_abutment_qc is None)
        decision_cleared = getattr(shell.decision_panel, "context", None) is None
        invalidated_all = bool(guide_cleared and sleeve_cleared and stab_cleared and pro_cleared and decision_cleared)

        self._capture("14_persona_c_indecisive_pose_drag_invalidates_qc.png")

        # Undo / Redo check:
        # - Non-preview (audit) mode: CADCommandStack owns Undo x2 + Redo x2 -> exact round-trip to edited_pose.
        # - S2-1 Demo preview_only mode: edits stay local to PlacementEditor (never pushed to CADCommandStack
        #   or ReviewGraph) and PlacementEditor provides Undo only (no Redo), so verify Undo reverts pose
        #   with zero ReviewGraph mutation and Redo stays inactive.
        undo_redo_ok = True
        try:
            active_editor = shell.implant_edit_panel.editor
            is_preview = bool(active_editor is not None and getattr(active_editor, "preview_only", False))
            rg_before_undo = (
                len(shell.session.gate.graph.log),
                {aid: (art.state, art.version) for aid, art in shell.session.gate.graph.a.items()},
            )
            if is_preview:
                hist_len_before = len(getattr(active_editor, "_history", ()))
                undo_hits = 0
                for _ in range(2):
                    if chrome.dispatch_shortcut("Ctrl+Z") or shell.chairside.trigger_session_action("undo"):
                        undo_hits += 1
                    _pump(self.slicer, cycles=1)
                active_editor = shell.implant_edit_panel.editor
                after_undo = (
                    active_editor.current_pose
                    if active_editor is not None
                    else shell.session.current_real_pose()
                )
                rg_after_undo = (
                    len(shell.session.gate.graph.log),
                    {aid: (art.state, art.version) for aid, art in shell.session.gate.graph.a.items()},
                )
                pose_changed = bool(
                    after_undo is not None
                    and (
                        not np.allclose(after_undo.platform_lps, edited_pose.platform_lps, atol=1e-6)
                        or abs(float(after_undo.diameter_mm) - float(edited_pose.diameter_mm)) > 1e-6
                        or abs(float(after_undo.length_mm) - float(edited_pose.length_mm)) > 1e-6
                    )
                )
                draft_pose = getattr(shell.session, "draft_implant_pose", None)
                draft_synced = bool(
                    draft_pose is not None
                    and after_undo is not None
                    and np.allclose(draft_pose.platform_lps, after_undo.platform_lps, atol=1e-6)
                )
                redo_ran = bool(
                    chrome.dispatch_shortcut("Ctrl+Y") or shell.chairside.trigger_session_action("redo")
                )
                _pump(self.slicer, cycles=1)
                rg_after_redo = (
                    len(shell.session.gate.graph.log),
                    {aid: (art.state, art.version) for aid, art in shell.session.gate.graph.a.items()},
                )
                undo_redo_ok = bool(
                    undo_hits >= 1
                    and hist_len_before >= 2
                    and pose_changed
                    and draft_synced
                    and (not redo_ran)
                    and rg_after_undo == rg_before_undo
                    and rg_after_redo == rg_before_undo
                )
            else:
                for _ in range(2):
                    if not chrome.dispatch_shortcut("Ctrl+Z"):
                        shell.chairside.trigger_session_action("undo")
                    _pump(self.slicer, cycles=1)
                for _ in range(2):
                    if not chrome.dispatch_shortcut("Ctrl+Y"):
                        shell.chairside.trigger_session_action("redo")
                    _pump(self.slicer, cycles=1)
                active_editor = shell.implant_edit_panel.editor
                restored = (
                    active_editor.current_pose
                    if active_editor is not None
                    else shell.session.current_real_pose()
                )
                undo_redo_ok = bool(
                    restored is not None
                    and np.allclose(restored.platform_lps, edited_pose.platform_lps, atol=1e-6)
                )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("persona_c.undo_redo failed (%s)", type(exc).__name__)
            undo_redo_ok = False

        # T3 trimmed storm: 1 Basic<->Full cycle, 1 reverse pass over DEMO_STEPS, 1 Ortho round-trip
        storm_ok = True
        try:
            chrome.topbar.mode_toggle_btn.click()
            _pump(self.slicer, cycles=1)
            chrome.topbar.mode_toggle_btn.click()
            _pump(self.slicer, cycles=1)
            for step_idx in reversed(shell.DEMO_STEPS):
                if step_idx in shell._step_buttons:
                    shell._step_buttons[step_idx].click()
                    _pump(self.slicer, cycles=1)
            chrome.topbar.ortho_app_btn.click()
            _pump(self.slicer, cycles=1)
            ortho_shown = bool(chrome.ortho_card.widget.visible) and (shell.session.demo_bundle is not None)
            chrome.ortho_card.return_implant_btn.click()
            _pump(self.slicer, cycles=1)
            storm_ok = bool(ortho_shown and (not chrome.ortho_card.widget.visible))
        except Exception:
            storm_ok = False

        # Scene close & zero-leak teardown assertion
        self.slicer.mrmlScene.Clear(0)
        _pump(self.slicer, cycles=3)
        self._scan_error_log_delta()
        teardown_ok = bool(
            shell.session.demo_bundle is None
            and shell.session.current_step == 1
            and ie._autoplan_future is None
            and guide._preview_future is None
            and guide._package_job is None
            and pro._print_future is None
            and not pro._draft_nodes
            and not pro._ios_observers
        )

        assertions = {
            "pose_drag_invalidated_guide_and_qc_badges": invalidated_all,
            "zero_stale_pass_badges": bool(sleeve_cleared and stab_cleared),
            "undo_redo_pose_roundtrip_exact": undo_redo_ok,
            "rapid_mode_and_tab_storm_zero_exceptions": storm_ok,
            "scene_close_zero_dangling_jobs_or_observers": teardown_ok,
        }
        self.personas["persona_c_indecisive"] = {
            "passed": all(assertions.values()),
            "assertions": assertions,
        }

    def run(self) -> int:
        from ImplantVNLib.ui.main_shell import panel_width_for
        from launch_implantvn_chairside import ChairsideWindow

        # DQA-05: disable native macOS dialogs BEFORE constructing any widget
        self.qt.QApplication.setAttribute(self.qt.Qt.AA_DontUseNativeDialogs, True)

        # DQA-01: ChairsideWindow(smoke=False) + WA_ShowWithoutActivating + resize(1440, 900) BEFORE start()
        self.cw = ChairsideWindow(self.slicer, self.qt, smoke=False)
        self.cw.window.setAttribute(self.qt.Qt.WA_ShowWithoutActivating, True)
        self.cw.window.resize(1440, 900)
        split = self.cw.shell.root_widget.parentWidget()
        left = panel_width_for(1440)
        if split is not None and hasattr(split, "setSizes"):
            split.setSizes([left, 1440 - left])
        self.cw.start(types.SimpleNamespace(mode="demo", case=None, headless_smoke=True))

        # DQA-05: Redirect ALL output providers BEFORE first click
        self._redirect_temp_providers(self.work_root)

        # DQA-05: Keep strong Python reference to modal watchdog QTimer
        self._watchdog_timer = self.qt.QTimer()
        self._watchdog_timer.setInterval(250)
        self._watchdog_timer.timeout.connect(self._on_modal_watchdog_tick)
        self._watchdog_timer.start()

        rc = 1
        try:
            # Welcome chrome capture before opening any case
            self._active_persona = "persona_a"
            self._active_case = "none"
            self._active_layout = "FourUp"
            welcome_ok = bool(
                self.cw.chrome.welcome.widget.visible
                and (not self.cw.chrome.topbar.pdf_btn.enabled)
            )
            self._capture("01_studio_welcome_chrome.png")

            pa_asserts: Dict[str, bool] = {"welcome_chrome_locked": welcome_ok}
            for idx, key in enumerate(self.args.cases_tuple):
                case_checks = self._run_persona_a_case(key, is_first=(idx == 0))
                for ck, val in case_checks.items():
                    pa_asserts[f"{key}_{ck}"] = bool(val)
                self.personas["persona_a_careful"] = {
                    "passed": all(pa_asserts.values()),
                    "assertions": dict(pa_asserts),
                }
                # DQA-07: Incremental atomic partial telemetry write after each case
                self._flush_telemetry(status="partial")

            # T4: Persona B & C on primary mandible case (real_lower, or first requested case)
            primary_key = "real_lower" if "real_lower" in self.args.cases_tuple else self.args.cases_tuple[0]
            self._run_persona_b(primary_key)
            self._flush_telemetry(status="partial")

            self._run_persona_c(primary_key)
            final_telemetry = self._flush_telemetry(status="complete")
            rc = 0 if final_telemetry.get("overall_passed") is True else 1
        except Exception as exc:
            self.error_counters["python_traceback_count"] += 1
            sample = self.auditor.sanitize_text(f"{type(exc).__name__}: {exc}")
            self.error_counters["sanitized_error_samples"].append(sample)
            self._capture("15_unexpected_modal_or_error.png", emergency=True)
            self._flush_telemetry(status="error")
            traceback.print_exc()
            rc = 1
        finally:
            if self._watchdog_timer is not None:
                try:
                    self._watchdog_timer.stop()
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.debug("run.finally: watchdog stop skipped (%s)", type(exc).__name__)
                self._watchdog_timer = None
            try:
                self.work_tmp.cleanup()
            except OSError as exc:
                _LOGGER.debug("run.finally: work_tmp cleanup skipped (%s)", type(exc).__name__)
            if self.cw is not None:
                self.cw.shutdown(rc)
        return rc


def _run_in_slicer(slicer_mod: Any, argv: Optional[Sequence[str]] = None) -> None:
    """DQA-01: Copy bootstrap invariants verbatim from launch_implantvn_chairside.py:main()."""
    try:
        import qt

        root = Path(globals().get("__file__", sys.argv[0])).resolve().parents[1]
        extension = root / "slicer" / "ImplantVN"
        if Path(slicer_mod.modules.implantvn.path).resolve().parent != extension:
            raise RuntimeError("Unexpected ImplantVN module")
        sys.path[:0] = [str(root), str(extension), str(root / "scripts")]
        import ivn
        from ImplantVNLib.logic.launcher import BUNDLE_ENV, bundle_root

        if Path(ivn.__file__).resolve().parents[1] != root:
            raise RuntimeError("Unexpected ivn installation")
        args = parse_cli_args(argv)
        os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"
        folder = bundle_root(root, os.environ, args.bundle_dir)
        if folder:
            os.environ[BUNDLE_ENV] = str(folder)
        if args.bundle_dir and not folder:
            raise ValueError("Invalid bundle directory")
        for key in args.cases_tuple:
            if key in DEFAULT_CASES and (not folder or not (folder / key / "manifest.json").is_file()):
                raise ValueError("Missing local demo bundle")
        out_dir = Path(args.out).resolve() if args.out else (root / "outputs" / "doctor_qa" / "in_slicer_run")
        out_dir.mkdir(parents=True, exist_ok=True)
        runner = _InSlicerDoctorQARunner(slicer_mod, qt, args, out_dir)
        runner.run()
    except SystemExit as exc:
        slicer_mod.util.exit(exc.code)
    except Exception:
        traceback.print_exc()
        slicer_mod.util.exit(1)


# ---------------------------------------------------------------------------
# Host Supervisor Mode (spawns isolated Slicer child via launcher.run_tree)
# ---------------------------------------------------------------------------
def run_host_supervisor(args: argparse.Namespace) -> int:
    launcher = _import_launcher()
    git_sha = _git_short_sha(ROOT)
    out_dir = args.out
    if out_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "outputs" / "doctor_qa" / f"{stamp}_{git_sha}"
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "screenshots").mkdir(parents=True, exist_ok=True)
    run_id = _safe_run_id(out_dir, git_sha)
    rel_out = display_rel_path(out_dir, ROOT)

    slicer_exe = launcher.find_slicer()
    if slicer_exe is None:
        print("Slicer 5.8+ required. Set IMPLANTVN_SLICER_EXE.", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="ivn-docqa-host-") as tmp_str:
        work_tmp = Path(tmp_str)
        child_env = build_slicer_env(
            work_tmp_dir=work_tmp,
            bundle_dir=args.bundle_dir,
            phantom=bool(args.phantom),
            root=ROOT,
            git_sha=git_sha,
        )
        bundle_folder = Path(child_env[launcher.BUNDLE_ENV]) if launcher.BUNDLE_ENV in child_env else None
        for key in args.cases_tuple:
            if key in DEFAULT_CASES and (
                bundle_folder is None or not (bundle_folder / key / "manifest.json").is_file()
            ):
                print("Missing local demo bundle manifest. Set IMPLANTVN_DEMO_BUNDLE_DIR.", file=sys.stderr)
                return 1

        cmd = build_slicer_command(
            slicer_exe,
            out_dir=out_dir,
            cases=args.cases_tuple,
            step_timeout=args.step_timeout,
            max_width=args.max_width,
            fast=bool(args.fast),
            phantom=bool(args.phantom),
            bundle_dir=bundle_folder,
            root=ROOT,
        )

        timed_out = False
        child_stdout = ""
        child_rc: Optional[int] = None
        try:
            proc = launcher.run_tree(cmd, cwd=ROOT, env=child_env, timeout=args.total_timeout)
            child_stdout = proc.stdout or ""
            child_rc = int(proc.returncode)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            child_stdout = str(exc.output or "")
            child_rc = None

    telemetry_path = out_dir / "telemetry.json"
    if telemetry_path.is_file():
        telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    else:
        telemetry = {
            "schema": SCHEMA_ID,
            "run_id": run_id,
            "timestamp_utc": _utc_now_iso(),
            "git_sha": git_sha,
            "status": "timed_out" if timed_out else "error",
            "dry_run": False,
            "fast_mode": bool(args.fast),
            "verification_tier": compute_verification_tier(
                dry_run=False,
                fast_mode=bool(args.fast),
                phantom=bool(args.phantom),
                degraded=True,
            ),
            "platform": sys.platform,
            "slicer_version": "unknown",
            "cases_tested": list(args.cases_tuple),
            "window_geometry": None,
            "screenshots": [],
            "action_timings_ms": [],
            "ui_freeze_alerts": [],
            "freeze_threshold_ms": FREEZE_THRESHOLD_MS,
            "error_counters": {
                "qt_warning_count": 0,
                "qt_critical_count": 0,
                "vtk_error_count": 0,
                "python_traceback_count": 0,
                "unexpected_modal_count": 0,
                "sanitized_error_samples": [],
            },
            "qc_panels_exercised": {},
            "personas": {
                "persona_a_careful": {"passed": "not_run", "assertions": {}},
                "persona_b_hurried": {
                    "passed": "not_run",
                    "stl_files_written": 0,
                    "pdf_files_written": 0,
                    "xnav_files_written": 0,
                    "assertions": {},
                },
                "persona_c_indecisive": {"passed": "not_run", "assertions": {}},
            },
            "visible_vietnamese_strings": {
                "topbar_and_hud": [],
                "chairside_and_steps": [],
                "qc_and_blocking_banners": [],
            },
            "phi_f06_audit": PhiF06UiAuditor().summary(),
            "overall_passed": False,
        }

    auditor = PhiF06UiAuditor()
    telemetry = reconcile_host_telemetry(
        telemetry,
        child_stdout=child_stdout,
        child_returncode=child_rc,
        timed_out=timed_out,
        out_dir=out_dir,
        max_width=args.max_width,
        auditor=auditor,
        host_git_sha=git_sha,
    )
    atomic_write_json(telemetry_path, telemetry)
    prompt_text = generate_vision_review_prompt(telemetry, rel_out)
    atomic_write_text(out_dir / "vision_review_prompt.md", prompt_text)

    if telemetry.get("overall_passed") is True:
        print(f"[DOCTOR-QA] HARVEST_OK out={rel_out}", flush=True)
        return 0
    print(f"[DOCTOR-QA] HARVEST_FAILED out={rel_out} status={telemetry.get('status')}", flush=True)
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_cli_args(argv)
    if args.dry_run:
        return run_dry_run(args)
    return run_host_supervisor(args)


if __name__ == "__main__":
    if hasattr(sys.modules.get("slicer"), "mrmlScene") and "--in-slicer" in sys.argv:
        _run_in_slicer(sys.modules["slicer"])
    else:
        raise SystemExit(main())
