"""BlueSky-style Level-A branded Qt shell chrome for DIBIX Studio.

Pure-Python state, palette, QSS, PHI-safe case formatting, and layout-switching
helpers work without Qt or 3D Slicer so they can be unit-tested offline. Qt
widgets are constructed only when a Qt module is available or injected.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import weakref

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QWidget") and hasattr(qt, "QFrame")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..branding import (
    BrandConfig,
    DEFAULT_BRAND,
    IMPLANT_MODULE_DESCRIPTOR,
    ORTHO_MODULE_DESCRIPTOR,
)
from ..logic import chairside_export
from ..logic.workflow_gate import WorkflowGateError, is_ai_actor

_LOGGER = logging.getLogger(__name__)
_UNSET = object()


def _sanitize_status(text: str) -> str:
    from .chairside_panel import _sanitize_ui_status_text

    return _sanitize_ui_status_text(text)


_CONVENTIONAL_GUIDE_OCCUPANCY = 0.58
_POSE_PAD_XY_MM = 16.0
_POSE_PAD_Z_MM = 12.0


def _is_node_visible_3d(node: Any) -> bool:
    """Return True if *node* is explicitly visible in 3D."""
    if node is None:
        return False
    get_vis = getattr(node, "GetDisplayVisibility", None)
    if callable(get_vis):
        return bool(get_vis())
    get_disp = getattr(node, "GetDisplayNode", None)
    disp = get_disp() if callable(get_disp) else None
    disp_vis = getattr(disp, "GetVisibility", None)
    return bool(disp_vis()) if callable(disp_vis) else False


def _pose_ras_bounds(pose: Any) -> Optional[List[float]]:
    """Build an expanded RAS bounding box around ``platform_lps`` and ``apex_lps``."""
    if pose is None:
        return None
    plat = getattr(pose, "platform_lps", None)
    apex = getattr(pose, "apex_lps", None)
    if plat is None or apex is None:
        return None
    try:
        from ivn.frames import FrameError, lps_to_ras_points

        pts_ras = lps_to_ras_points([plat, apex])
    except (FrameError, TypeError, ValueError):
        return None
    if pts_ras.shape != (2, 3):
        return None
    box = [
        float(min(pts_ras[0, 0], pts_ras[1, 0])) - _POSE_PAD_XY_MM,
        float(max(pts_ras[0, 0], pts_ras[1, 0])) + _POSE_PAD_XY_MM,
        float(min(pts_ras[0, 1], pts_ras[1, 1])) - _POSE_PAD_XY_MM,
        float(max(pts_ras[0, 1], pts_ras[1, 1])) + _POSE_PAD_XY_MM,
        float(min(pts_ras[0, 2], pts_ras[1, 2])) - _POSE_PAD_Z_MM,
        float(max(pts_ras[0, 2], pts_ras[1, 2])) + _POSE_PAD_Z_MM,
    ]
    return box if all(math.isfinite(val) for val in box) else None

# Allowlisted demo/phantom case keys -> safe non-PHI display labels.
# Note: ``real_lower`` / ``real_upper`` status strings remain pinned for legacy
# V2-55 top-bar/window-title assertions; use ``_CLINICIAN_CASE_LABELS`` /
# ``format_case_clinician_label`` for clean Vietnamese clinician labels.
_KNOWN_CASE_LABELS: Dict[str, str] = {
    "real_lower": "real_lower · Hàm dưới",
    "real_upper": "real_upper · Hàm trên",
    "r46": "Ca mô phỏng R46",
    "r16": "Ca mô phỏng R16",
}

_CLINICIAN_CASE_LABELS: Dict[str, str] = {
    "real_lower": "Ca mẫu hàm dưới",
    "real_upper": "Ca mẫu hàm trên",
    "r46": "Ca mô phỏng R46",
    "r16": "Ca mô phỏng R16",
}

_CASE_LABELS_VI: Dict[str, str] = {
    "real_lower": "Hàm dưới (Ca mẫu)",
    "real_upper": "Hàm trên (Ca mẫu)",
    "r46": "Ca mô phỏng R46",
    "r16": "Ca mô phỏng R16",
}

_PATHWAY_LABELS: Dict[str, str] = {
    "mandible": "Hàm dưới",
    "maxilla": "Hàm trên",
    "both": "Hai hàm",
}

STUDIO_DARK_PALETTE: Dict[str, str] = {
    "bg_window": "#0f172a",
    "bg_surface": "#1e293b",
    "bg_elevated": "#162033",
    "bg_input": "#0b1220",
    "border": "#334155",
    "border_focus": "#38bdf8",
    "text_primary": "#f1f5f9",
    "text_secondary": "#cbd5e1",
    "text_muted": "#94a3b8",
    "accent": "#0284c7",
    "accent_hover": "#0ea5e9",
    "accent_active": "#0369a1",
    "badge_bg": "#92400e",
    "badge_border": "#f59e0b",
    "badge_text": "#ffffff",
}


@dataclass(frozen=True)
class LayoutPreset:
    """One-click Slicer viewport arrangement preset."""

    key: str
    label_vi: str
    slicer_attr: str
    tooltip_vi: str


STUDIO_LAYOUT_PRESETS: Tuple[LayoutPreset, ...] = (
    LayoutPreset(
        key="FourUp",
        label_vi="4-ô MPR+3D",
        slicer_attr="SlicerLayoutFourUpView",
        tooltip_vi="Hiển thị 4 khung đồng thời: 3D và 3 lát cắt MPR (Axial, Sagittal, Coronal).",
    ),
    LayoutPreset(
        key="OneUp3D",
        label_vi="3D lớn",
        slicer_attr="SlicerLayoutOneUp3DView",
        tooltip_vi="Phóng lớn khung 3D để quan sát implant, mão phục hình và máng phẫu thuật.",
    ),
    LayoutPreset(
        key="Conventional",
        label_vi="3D + MPR ngang",
        slicer_attr="SlicerLayoutConventionalView",
        tooltip_vi="Khung 3D lớn phía trên cùng 3 lát cắt MPR xếp ngang phía dưới.",
    ),
)

_PRESETS_BY_KEY: Dict[str, LayoutPreset] = {p.key: p for p in STUDIO_LAYOUT_PRESETS}


@dataclass(frozen=True)
class StudioShortcutSpec:
    """BlueSkyPlan-style clinical keyboard shortcut binding for DIBIX Studio."""

    key_seq: str
    action_id: str
    label_vi: str
    category: str
    tooltip_vi: str


STUDIO_SHORTCUTS: Tuple[StudioShortcutSpec, ...] = (
    StudioShortcutSpec(
        key_seq="Ctrl+1",
        action_id="layout_fourup",
        label_vi="Bố cục 4-ô MPR+3D",
        category="layout",
        tooltip_vi="Chuyển nhanh sang bố cục 4 khung 3D và 3 lát cắt MPR.",
    ),
    StudioShortcutSpec(
        key_seq="Ctrl+2",
        action_id="layout_oneup3d",
        label_vi="Bố cục 3D lớn",
        category="layout",
        tooltip_vi="Phóng lớn khung 3D toàn màn hình.",
    ),
    StudioShortcutSpec(
        key_seq="Ctrl+3",
        action_id="layout_conventional",
        label_vi="Bố cục 3D + MPR ngang",
        category="layout",
        tooltip_vi="Chuyển sang bố cục 3D phía trên và 3 lát MPR ngang phía dưới.",
    ),
    StudioShortcutSpec(
        key_seq="Ctrl+Z",
        action_id="undo",
        label_vi="Hoàn tác",
        category="session",
        tooltip_vi="Hoàn tác thao tác CAD gần nhất (qua cổng phiên hiện có).",
    ),
    StudioShortcutSpec(
        key_seq="Ctrl+Y",
        action_id="redo",
        label_vi="Làm lại",
        category="session",
        tooltip_vi="Làm lại thao tác CAD vừa hoàn tác (qua cổng phiên hiện có).",
    ),
    StudioShortcutSpec(
        key_seq="Ctrl+S",
        action_id="save_session",
        label_vi="Lưu phiên (.ivnsess.json)",
        category="session",
        tooltip_vi="Lưu phiên ca (.ivnsess.json) qua cổng hiện có.",
    ),
    StudioShortcutSpec(
        key_seq="Ctrl+D",
        action_id="open_drill",
        label_vi="Mở nhanh Bảng khoan",
        category="clinical",
        tooltip_vi="Mở bảng trình tự mũi khoan & cữ 3D (Bước 7) qua thanh công cụ.",
    ),
    StudioShortcutSpec(
        key_seq="Ctrl+P",
        action_id="export_pdf",
        label_vi="Xuất báo cáo PDF",
        category="clinical",
        tooltip_vi="Xuất báo cáo PDF qua cổng kiểm định CS-2.",
    ),
)

STUDIO_SESSION_SHORTCUTS: Tuple[StudioShortcutSpec, ...] = (
    StudioShortcutSpec(
        key_seq="Ctrl+O",
        action_id="open_session",
        label_vi="Mở phiên (.ivnsess.json)",
        category="session",
        tooltip_vi="Mở phiên ca đã lưu (.ivnsess.json) qua cổng an toàn hiện có.",
    ),
)

ALL_STUDIO_SHORTCUTS: Tuple[StudioShortcutSpec, ...] = STUDIO_SHORTCUTS + STUDIO_SESSION_SHORTCUTS

_SHORTCUTS_BY_KEY: Dict[str, StudioShortcutSpec] = {s.key_seq: s for s in ALL_STUDIO_SHORTCUTS}
_SHORTCUTS_BY_ACTION: Dict[str, StudioShortcutSpec] = {s.action_id: s for s in ALL_STUDIO_SHORTCUTS}
_LAYOUT_SHORTCUT_BY_PRESET: Dict[str, str] = {
    "FourUp": "Ctrl+1",
    "OneUp3D": "Ctrl+2",
    "Conventional": "Ctrl+3",
}
_PRESET_BY_SHORTCUT_ACTION: Dict[str, str] = {
    "layout_fourup": "FourUp",
    "layout_oneup3d": "OneUp3D",
    "layout_conventional": "Conventional",
}


def normalize_shortcut_sequence(key_seq: Any) -> str:
    """Normalize a key sequence string (e.g. ``'ctrl + p'`` -> ``'Ctrl+P'``).

    Non-strings, empty strings, or malformed tokens return ``""``. Uses
    ``str.__str__`` to prevent ``str``-subclass override spoofing.
    """
    if not isinstance(key_seq, str):
        return ""
    raw = str.__str__(key_seq).strip()
    if not raw or len(raw) > 32:
        return ""
    parts = [part.strip() for part in raw.split("+")]
    if not parts or any(not part for part in parts):
        return ""
    normalized: List[str] = []
    for idx, part in enumerate(parts):
        low = part.lower()
        if idx < len(parts) - 1:
            if low in ("ctrl", "control"):
                normalized.append("Ctrl")
            elif low == "shift":
                normalized.append("Shift")
            elif low == "alt":
                normalized.append("Alt")
            elif low in ("meta", "cmd", "command"):
                normalized.append("Meta")
            else:
                normalized.append(part)
        else:
            if len(part) == 1 and part.isascii() and part.isalnum():
                normalized.append(part.upper())
            else:
                normalized.append(part)
    return "+".join(normalized)


def resolve_shortcut(key_seq: Any) -> Optional[StudioShortcutSpec]:
    """Resolve *key_seq* to a registered ``StudioShortcutSpec`` or ``None``."""
    canonical = normalize_shortcut_sequence(key_seq)
    if not canonical:
        return None
    return _SHORTCUTS_BY_KEY.get(canonical)


def dispatch_shortcut(target: Any, key_seq: Any) -> bool:
    """Dispatch a normalized shortcut sequence to a ``StudioChrome`` or handler mapping."""
    if target is None:
        return False
    method = getattr(target, "dispatch_shortcut", None)
    if callable(method):
        return bool(method(key_seq))
    if isinstance(target, Mapping):
        spec = resolve_shortcut(key_seq)
        if spec is None:
            return False
        handler = target.get(spec.action_id)
        if not callable(handler):
            handler = target.get(spec.key_seq)
        if not callable(handler):
            return False
        result = handler()
        return bool(result) if isinstance(result, bool) else (result is not None)
    return False


def format_shortcut_hud_hint(shortcuts: Sequence[StudioShortcutSpec] = STUDIO_SHORTCUTS) -> str:
    """Return a compact, PHI-safe clinical shortcut summary for the HUD tooltip."""
    keys = {spec.key_seq for spec in shortcuts}
    parts: List[str] = []
    if {"Ctrl+1", "Ctrl+2", "Ctrl+3"}.issubset(keys):
        parts.append("Ctrl+1/2/3 Bố cục")
    if {"Ctrl+Z", "Ctrl+Y"}.issubset(keys):
        parts.append("Ctrl+Z/Y Hoàn tác")
    if "Ctrl+S" in keys:
        parts.append("Ctrl+S Lưu phiên")
    if "Ctrl+O" in keys:
        parts.append("Ctrl+O Mở phiên")
    if "Ctrl+D" in keys:
        parts.append("Ctrl+D Bảng khoan")
    if "Ctrl+P" in keys:
        parts.append("Ctrl+P PDF (CS-2)")
    if not parts:
        parts = [f"{spec.key_seq} {spec.label_vi}" for spec in shortcuts]
    return "Phím tắt: " + " · ".join(parts)


@dataclass(frozen=True)
class PdfActionState:
    """Derived CS-2 fail-closed state for the 1-click TopBar PDF export button."""

    enabled: bool
    label_vi: str
    tooltip_vi: str
    block_reason_vi: str = ""


@dataclass(frozen=True)
class ChromeState:
    """Derived pure-Python presentation state for the studio shell chrome."""

    window_title: str
    topbar_title: str
    case_status: str
    mode_label: str
    research_badge: str
    footer_left: str
    footer_right: str
    active_layout: str
    show_welcome: bool
    advanced_mode: bool
    active_app: str = "implant"
    show_ortho_card: bool = False
    drill_enabled: bool = True
    drill_tooltip: str = "Mở bảng trình tự mũi khoan (Bước 7)."
    pdf_enabled: bool = False
    pdf_label: str = "Xuất PDF"
    pdf_tooltip: str = "Chưa mở ca: mở ca trước khi xuất báo cáo PDF."
    pdf_block_reason: str = ""
    hud_status: str = ""
    shortcut_hint: str = ""
    case_display_label: str = ""


def is_slicer_module_installed(slicer_module: Any, module_key: str) -> Optional[bool]:
    """Inspect *slicer_module* without side effects to tell if *module_key* is registered.

    Returns ``True`` if confirmed installed, ``False`` if confirmed absent, or
    ``None`` if *slicer_module* is a minimal stub lacking module-registry APIs.
    """
    if slicer_module is None or not module_key:
        return False
    util = getattr(slicer_module, "util", None)
    names_fn = getattr(util, "moduleNames", None)
    if callable(names_fn):
        try:
            names = set(names_fn())
            return module_key in names
        except Exception as exc:  # noqa: BLE001 - fall through to other registries
            _LOGGER.debug(
                "is_slicer_module_installed: util.moduleNames probe failed (%s)",
                type(exc).__name__,
            )
    app = getattr(slicer_module, "app", None)
    mgr_fn = getattr(app, "moduleManager", None)
    if callable(mgr_fn):
        try:
            mgr = mgr_fn()
            mod_fn = getattr(mgr, "module", None)
            if callable(mod_fn):
                return mod_fn(module_key) is not None
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug(
                "is_slicer_module_installed: app.moduleManager probe failed (%s)",
                type(exc).__name__,
            )
    modules_ns = getattr(slicer_module, "modules", None)
    if modules_ns is not None:
        return (
            getattr(modules_ns, module_key.lower(), None) is not None
            or getattr(modules_ns, module_key, None) is not None
        )
    return None


def try_select_slicer_module(slicer_module: Any, module_key: str) -> bool:
    """Safely switch Slicer to *module_key* via ``slicer.util.selectModule``.

    Returns ``True`` only when the module is available and ``selectModule``
    succeeds cleanly; returns ``False`` otherwise (never raises and never closes
    the active Implant session).
    """
    if slicer_module is None or not module_key:
        return False
    installed = is_slicer_module_installed(slicer_module, module_key)
    if installed is False:
        return False
    util = getattr(slicer_module, "util", None)
    select_fn = getattr(util, "selectModule", None)
    if not callable(select_fn):
        return False
    try:
        result = select_fn(module_key)
    except Exception:  # noqa: BLE001 - guard against missing module or --no-main-window
        return False
    return result is not False


def _evaluate_drilling_kit_block(
    pose: Any,
    *,
    drilling_sequence_ready: Optional[bool],
    drilling_sequence_provider: Any,
) -> Optional[PdfActionState]:
    """Check early vendor drilling-kit readiness on real clinic/audit cases (AUDIT-V265 P3-1)."""
    if drilling_sequence_ready is not None and drilling_sequence_ready is not True:
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi=(
                "Khóa xuất PDF (CS-2 · MISSING_KIT): ca phòng khám / kiểm định cần gắn "
                "bộ kit khoan hãng hợp lệ đã đối chiếu catalog (mở Bước 7 · Bảng khoan)."
            ),
            block_reason_vi=(
                "Thiếu bộ kit khoan hãng hợp lệ đã đối chiếu với catalog thật (MISSING_KIT)."
            ),
        )
    if drilling_sequence_provider is _UNSET:
        return None
    if drilling_sequence_provider is None or not callable(drilling_sequence_provider):
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi=(
                "Khóa xuất PDF (CS-2 · MISSING_KIT): ca phòng khám / kiểm định cần gắn "
                "bộ kit khoan hãng hợp lệ đã đối chiếu catalog (mở Bước 7 · Bảng khoan)."
            ),
            block_reason_vi=(
                "Không xuất báo cáo chính thức khi thiếu trình tự khoan từ bộ kit hãng đã đối chiếu (MISSING_KIT)."
            ),
        )
    try:
        sequence = drilling_sequence_provider()
    except Exception:  # noqa: BLE001 - fail closed without echoing arbitrary paths/PHI
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi="Khóa xuất PDF (CS-2 · MISSING_KIT): không đọc được trình tự khoan từ bộ kit hãng.",
            block_reason_vi="Không đọc được trình tự khoan từ bộ kit hãng (MISSING_KIT).",
        )
    if sequence is None:
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi=(
                "Khóa xuất PDF (CS-2 · MISSING_KIT): chưa gắn bộ kit khoan hãng hợp lệ "
                "(mở Bước 7 · Bảng khoan để chọn kit hãng)."
            ),
            block_reason_vi=(
                "Thiếu trình tự khoan từ bộ kit hãng đã đối chiếu (MISSING_KIT)."
            ),
        )
    from ivn.report_data import is_simulated_kit
    from ..logic.real_plan import _validate_sequence_for_pose, _verify_real_catalog_match

    if is_simulated_kit(getattr(sequence, "kit", None)):
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi=(
                "Khóa xuất PDF (CS-2 · SIMULATED_KIT_FORBIDDEN): không dùng bộ khoan mô phỏng "
                "trên ca phòng khám / kiểm định; cần bộ kit hãng đã đối chiếu."
            ),
            block_reason_vi=(
                "Từ chối xuất báo cáo chính thức với bộ khoan mô phỏng / synthetic (SIMULATED_KIT_FORBIDDEN)."
            ),
        )
    try:
        seq_err = _validate_sequence_for_pose(pose, sequence, allow_uncataloged_pose=False)
    except Exception:  # noqa: BLE001 - fail closed
        seq_err = "Không xác thực được trình tự khoan với vị trí implant hiện tại"
    if seq_err is not None:
        code = "POSE_MISMATCH" if ("vị trí" in seq_err or "catalog_ref" in seq_err) else "INVALID_KIT"
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi=f"Khóa xuất PDF (CS-2 · {code}): {seq_err}",
            block_reason_vi=f"Trình tự khoan không hợp lệ ({code}): {seq_err}",
        )
    try:
        cat_err = _verify_real_catalog_match(pose, sequence)
    except Exception:  # noqa: BLE001 - fail closed
        cat_err = "Không đối chiếu được bộ khoan với catalog thật của ca"
    if cat_err is not None:
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi=f"Khóa xuất PDF (CS-2 · INVALID_KIT): {cat_err}",
            block_reason_vi=f"Không đối chiếu được bảng khoan với catalog thật (INVALID_KIT): {cat_err}",
        )
    return None


def compute_pdf_action_state(
    session: Any,
    *,
    actor: Optional[str] = None,
    drilling_sequence_ready: Optional[bool] = None,
    drilling_sequence_provider: Any = _UNSET,
) -> PdfActionState:
    """Evaluate CS-2 fail-closed export eligibility for the TopBar 1-click PDF button.

    - Unloaded case, patient consultation mode, missing gate, or QC intake block -> locked.
    - Anonymized real sample in ``demo`` mode (never ``LOCAL_CLINIC_CBCT``) ->
      1-click draft PDF enabled once an implant pose exists.
    - ``LOCAL_CLINIC_CBCT`` (in ANY mode), ``audit`` mode (``demo_mode=False``),
      or phantom reports -> require real human clinician actor, Steps 1..9
      approved (``can_export_report``), matching Step 8 decision pose, zero
      missing Step 9 items, passing safety checks, and (when ``drilling_sequence_ready``
      or ``drilling_sequence_provider`` is supplied on real clinic/audit cases) a
      verified vendor drilling kit matching pose & real catalog (``MISSING_KIT`` gate).
    """
    if session is None or getattr(session, "demo_bundle", None) is None:
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi="Chưa mở ca: mở ca mẫu hoặc ca phòng khám trước khi xuất PDF.",
            block_reason_vi="Chưa mở ca.",
        )

    layers = getattr(session, "layers", None)
    layer_mode = getattr(layers, "mode", None)
    if layer_mode != "clinician":
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi="Chỉ xuất PDF trong chế độ Bác sĩ (chế độ Tư vấn chỉ đọc).",
            block_reason_vi="Chế độ Tư vấn chỉ đọc: khóa xuất PDF.",
        )

    gate = getattr(session, "gate", None)
    if gate is None or getattr(gate, "is_intake_blocked", True) is not False:
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi="Hồ sơ đang bị khóa QC đầu vào hoặc thiếu cổng kiểm định: không thể xuất PDF.",
            block_reason_vi="Hồ sơ bị khóa QC đầu vào hoặc thiếu cổng kiểm định.",
        )

    bundle = getattr(session, "demo_bundle", None)
    is_clinic = chairside_export.is_clinic_case(session)
    is_real_fn = getattr(session, "is_real_case", None)
    is_real = (is_real_fn() is True) if callable(is_real_fn) else (getattr(bundle, "is_real", False) is True)
    demo_mode = getattr(session, "demo_mode", False) is True
    pose_fn = getattr(session, "current_real_pose", None)

    if demo_mode and is_real and not is_clinic:
        pose = pose_fn() if callable(pose_fn) else None
        if pose is None:
            return PdfActionState(
                enabled=False,
                label_vi="Xuất PDF nháp",
                tooltip_vi="Mở Bước 7 để đặt vị trí implant trước khi xuất PDF nháp.",
                block_reason_vi="Chưa có vị trí implant ở Bước 7.",
            )
        return PdfActionState(
            enabled=True,
            label_vi="Xuất PDF nháp",
            tooltip_vi="Xuất báo cáo PDF nháp (Trải nghiệm · ESTIMATED) qua cổng xuất an toàn.",
        )

    # CS-2 mandatory approval path: clinic case (demo or audit), audit mode, or phantom.
    if is_ai_actor(actor):
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi="Khóa xuất PDF (CS-2): cần mã bác sĩ thật (chặn actor AI hoặc rỗng).",
            block_reason_vi="Cần mã bác sĩ thật để xuất PDF (chặn actor AI/rỗng).",
        )

    can_export_fn = getattr(gate, "can_export_report", None)
    if not (callable(can_export_fn) and can_export_fn() is True):
        return PdfActionState(
            enabled=False,
            label_vi="Xuất PDF",
            tooltip_vi="Khóa xuất PDF (CS-2): cần hoàn tất và duyệt đủ Bước 1–9.",
            block_reason_vi="Chưa duyệt đủ Bước 1–9 (CS-2): khóa xuất PDF.",
        )

    real_pose: Any = None
    if is_real:
        pose = pose_fn() if callable(pose_fn) else None
        if pose is None:
            return PdfActionState(
                enabled=False,
                label_vi="Xuất PDF",
                tooltip_vi="Khóa xuất PDF (CS-2): thiếu vị trí implant ở Bước 7/8.",
                block_reason_vi="Thiếu vị trí implant hợp lệ ở Bước 7/8.",
            )
        real_pose = pose
        try:
            plan = pose.to_plan() if callable(getattr(pose, "to_plan", None)) else pose
            chairside_export.require_plan_matches_approved(session, plan)
        except WorkflowGateError as exc:
            msg = _sanitize_status(str(exc))
            return PdfActionState(
                enabled=False,
                label_vi="Xuất PDF",
                tooltip_vi=f"Khóa xuất PDF (CS-2): {msg}",
                block_reason_vi=msg,
            )
        missing_fn = getattr(session, "real_missing", None)
        if callable(missing_fn):
            try:
                missing = missing_fn(9)
            except Exception as exc:  # noqa: BLE001 - fail closed
                safe_exc = _sanitize_status(str(exc))
                return PdfActionState(
                    enabled=False,
                    label_vi="Xuất PDF",
                    tooltip_vi="Khóa xuất PDF (CS-2): không kiểm tra được điều kiện Bước 9.",
                    block_reason_vi=f"Không kiểm tra được điều kiện Bước 9: {safe_exc}",
                )
            if missing:
                detail = _sanitize_status("; ".join(str(m) for m in missing))
                return PdfActionState(
                    enabled=False,
                    label_vi="Xuất PDF",
                    tooltip_vi=f"Khóa xuất PDF (CS-2): thiếu dữ liệu Bước 9 ({detail}).",
                    block_reason_vi=f"Thiếu dữ liệu Bước 9: {detail}",
                )
    else:
        hand_edited_fn = getattr(session, "plan_is_hand_edited", None)
        if callable(hand_edited_fn) and bool(hand_edited_fn()):
            return PdfActionState(
                enabled=False,
                label_vi="Xuất PDF",
                tooltip_vi="Khóa xuất PDF: vị trí đã chỉnh tay chưa khớp PDF dựng sẵn.",
                block_reason_vi="Vị trí implant đã chỉnh tay chưa khớp PDF dựng sẵn.",
            )

    safety_fn = getattr(session, "plan_safety_blocker", None)
    if callable(safety_fn):
        try:
            blocker = safety_fn()
        except Exception as exc:  # noqa: BLE001 - fail closed on safety error
            safe_exc = _sanitize_status(str(exc))
            return PdfActionState(
                enabled=False,
                label_vi="Xuất PDF",
                tooltip_vi="Khóa xuất PDF (CS-2): lỗi kiểm tra an toàn vị trí implant.",
                block_reason_vi=f"Lỗi kiểm tra an toàn: {safe_exc}",
            )
        if blocker:
            msg = _sanitize_status(str(blocker))
            return PdfActionState(
                enabled=False,
                label_vi="Xuất PDF",
                tooltip_vi=f"Khóa xuất PDF (CS-2): {msg}",
                block_reason_vi=msg,
            )

    if is_real:
        kit_block = _evaluate_drilling_kit_block(
            real_pose,
            drilling_sequence_ready=drilling_sequence_ready,
            drilling_sequence_provider=drilling_sequence_provider,
        )
        if kit_block is not None:
            return kit_block

    return PdfActionState(
        enabled=True,
        label_vi="Xuất PDF",
        tooltip_vi="Xuất báo cáo PDF phẫu thuật (đã duyệt Bước 1–9 · kèm xác thực EKB).",
    )


def resolve_layout_preset(preset_key: str) -> LayoutPreset:
    """Return the validated ``LayoutPreset`` or raise ``ValueError``."""
    preset = _PRESETS_BY_KEY.get(preset_key)
    if preset is None:
        valid = ", ".join(_PRESETS_BY_KEY)
        raise ValueError(f"Unknown studio layout preset {preset_key!r}; expected one of: {valid}")
    return preset


def apply_slicer_layout(
    layout_manager: Any,
    preset_key: str,
    slicer_module: Any = None,
) -> bool:
    """Safely switch ``qSlicerLayoutManager`` to a known layout preset.

    Returns ``True`` if ``setLayout`` was invoked cleanly, ``False`` if the
    layout manager or Slicer layout enum is unavailable. Raises ``ValueError``
    if ``preset_key`` is not an allowlisted preset.
    """
    preset = resolve_layout_preset(preset_key)
    if layout_manager is None or not hasattr(layout_manager, "setLayout"):
        return False
    layout_node_cls = getattr(slicer_module, "vtkMRMLLayoutNode", None) if slicer_module is not None else None
    layout_id = getattr(layout_node_cls, preset.slicer_attr, None) if layout_node_cls is not None else None
    if layout_id is None:
        return False
    try:
        layout_manager.setLayout(layout_id)
    except Exception:  # noqa: BLE001 - guard against disposed Qt/Slicer layout manager
        return False
    return True


def format_case_status(session: Any) -> str:
    """Return a strictly PHI-safe case status label for the top bar.

    Never echoes arbitrary ``case_id``, folder names, DICOM tags, or unknown
    ``case_key`` strings. Only emits allowlisted sample/phantom labels or the
    fixed string ``"Ca phòng khám"``.
    """
    if session is None:
        return "Chưa mở ca"
    bundle = getattr(session, "demo_bundle", None)
    if bundle is None:
        return "Chưa mở ca"

    from ..logic.real_sample import CLINIC_DATA_KIND

    is_clinic_fn = getattr(session, "is_clinic_case", None)
    raw_data_kind = getattr(bundle, "data_kind", None)
    is_clinic_data_kind = (
        isinstance(raw_data_kind, str) and str.__str__(raw_data_kind) == CLINIC_DATA_KIND
    )
    is_clinic = (
        is_clinic_data_kind
        or (bool(is_clinic_fn()) if callable(is_clinic_fn) else False)
        or bool(getattr(bundle, "is_clinic", False))
    )
    if is_clinic:
        jaw = _PATHWAY_LABELS.get(str(getattr(bundle, "pathway", "")))
        return f"Ca phòng khám · {jaw}" if jaw else "Ca phòng khám"

    case_key = getattr(bundle, "case_key", None)
    if isinstance(case_key, str) and case_key in _KNOWN_CASE_LABELS:
        return _KNOWN_CASE_LABELS[case_key]
    return "Ca phòng khám"


def format_case_clinician_label(session: Any) -> str:
    """Return a strictly PHI-safe Vietnamese clinician label for the active case.

    Maps allowlisted sample/simulated keys to clean Vietnamese labels with zero
    raw internal keys (``real_lower`` / ``real_upper``) or English tokens. Never
    echoes arbitrary ``case_id``, folder names, DICOM tags, or unknown keys.
    """
    if session is None:
        return "Chưa mở ca"
    bundle = getattr(session, "demo_bundle", None)
    if bundle is None:
        return "Chưa mở ca"

    from ..logic.real_sample import CLINIC_DATA_KIND

    is_clinic_fn = getattr(session, "is_clinic_case", None)
    raw_data_kind = getattr(bundle, "data_kind", None)
    is_clinic_data_kind = (
        isinstance(raw_data_kind, str) and str.__str__(raw_data_kind) == CLINIC_DATA_KIND
    )
    is_clinic = (
        is_clinic_data_kind
        or (bool(is_clinic_fn()) if callable(is_clinic_fn) else False)
        or bool(getattr(bundle, "is_clinic", False))
    )
    if is_clinic:
        raw_pathway = getattr(bundle, "pathway", "")
        jaw = _PATHWAY_LABELS.get(str.__str__(raw_pathway) if isinstance(raw_pathway, str) else "")
        return f"Ca phòng khám · {jaw}" if jaw else "Ca phòng khám"

    case_key = getattr(bundle, "case_key", None)
    if isinstance(case_key, str):
        safe_key = str.__str__(case_key)
        if safe_key in _CLINICIAN_CASE_LABELS:
            return _CLINICIAN_CASE_LABELS[safe_key]
    return "Ca phòng khám"


def format_mode_button_text(advanced: bool) -> str:
    """Return the toggle label between 4-step Basic and 9-step Full UI layouts."""
    return "Giao diện: Đầy đủ (9 bước)" if advanced else "Giao diện: Cơ bản (4 bước)"


def should_show_welcome(session: Any) -> bool:
    """Welcome banner is visible only when no case is currently loaded."""
    return session is None or getattr(session, "demo_bundle", None) is None


def format_hud_status(
    session: Any,
    *,
    layout_key: str = "FourUp",
    pdf_state: Optional[PdfActionState] = None,
) -> str:
    """Build a strictly PHI-safe clinical HUD status bar summary.

    Uses only allowlisted Vietnamese status tokens and step/approval counts;
    never echoes case IDs, paths, filenames, or DICOM tags, and never mutates
    ``ReviewGraph``.
    """
    _ = resolve_layout_preset(layout_key)
    if session is None or getattr(session, "demo_bundle", None) is None:
        return "HUD: Chưa mở ca · PDF: Khóa · Ctrl+1/2/3 Bố cục"

    layers = getattr(session, "layers", None)
    readonly = getattr(layers, "mode", None) != "clinician"
    raw_step = getattr(session, "current_step", 1)
    step = int(raw_step) if isinstance(raw_step, int) and not isinstance(raw_step, bool) and 1 <= raw_step <= 9 else 1

    if readonly:
        return f"HUD: Tư vấn chỉ đọc · Bước {step}/9 · PDF: Khóa"

    is_clinic = chairside_export.is_clinic_case(session)
    demo_mode = bool(getattr(session, "demo_mode", False))
    if is_clinic:
        mode_tag = "Phòng khám · Trải nghiệm" if demo_mode else "Phòng khám · Kiểm định"
    else:
        mode_tag = "Trải nghiệm (Demo)" if demo_mode else "Kiểm định chặt"

    gate = getattr(session, "gate", None)
    approved_segment = ""
    if gate is not None and callable(getattr(gate, "step_status", None)):
        try:
            approved_count = sum(
                1 for idx in range(1, 10) if getattr(gate.step_status(idx), "state", None) == "approved"
            )
            approved_segment = f" · Duyệt {approved_count}/9"
        except Exception:  # noqa: BLE001 - pure read-only HUD must never fail
            approved_segment = ""

    if pdf_state is None:
        pdf_tag = "PDF: Khóa"
    elif pdf_state.enabled:
        pdf_tag = "PDF: Nháp sẵn sàng" if "nháp" in pdf_state.label_vi.lower() else "PDF: Sẵn sàng"
    else:
        pdf_tag = "PDF: Khóa"

    return f"HUD: {mode_tag} · Bước {step}/9{approved_segment} · {pdf_tag}"


def compute_chrome_state(
    session: Any,
    *,
    advanced: bool = False,
    layout_key: str = "FourUp",
    brand: BrandConfig = DEFAULT_BRAND,
    active_app: str = "implant",
    show_ortho_card: bool = False,
    actor: Optional[str] = None,
    drilling_sequence_ready: Optional[bool] = None,
    drilling_sequence_provider: Any = _UNSET,
) -> ChromeState:
    """Compute all PHI-safe strings and visibility flags for the studio chrome."""
    preset = resolve_layout_preset(layout_key)
    case_status = format_case_status(session)
    show_welcome = should_show_welcome(session)
    pdf_state = compute_pdf_action_state(
        session,
        actor=actor,
        drilling_sequence_ready=drilling_sequence_ready,
        drilling_sequence_provider=drilling_sequence_provider,
    )
    if session is not None:
        layers = getattr(session, "layers", None)
        is_readonly = getattr(layers, "mode", None) != "clinician"
    else:
        is_readonly = False
    drill_enabled = not is_readonly
    if is_readonly:
        drill_tooltip = "Chỉ mở Bảng khoan trong chế độ Bác sĩ (chế độ Tư vấn chỉ đọc)."
    elif show_welcome:
        drill_tooltip = "Mở bảng trình tự mũi khoan (Ctrl+D — chưa mở ca, bấm để xem hướng dẫn)."
    else:
        drill_tooltip = "Mở nhanh trình tự mũi khoan & cữ 3D (Bước 7 · Ctrl+D)."
    app_key = "ortho" if str(active_app).strip().lower() == "ortho" else "implant"
    case_display_label = format_case_clinician_label(session)
    hud_status = format_hud_status(session, layout_key=preset.key, pdf_state=pdf_state)
    shortcut_hint = format_shortcut_hud_hint()
    return ChromeState(
        window_title=brand.window_title_for(case_display_label),
        topbar_title=brand.topbar_title,
        case_status=case_status,
        mode_label=format_mode_button_text(advanced),
        research_badge=brand.research_badge_vi,
        footer_left=f"{brand.footer_title} (Nền tảng: {brand.internal_engine})",
        footer_right=f"Bố cục: {preset.label_vi} · Chỉ dùng nghiên cứu (ESTIMATED)",
        active_layout=preset.key,
        show_welcome=show_welcome,
        advanced_mode=bool(advanced),
        active_app=app_key,
        show_ortho_card=bool(show_ortho_card),
        drill_enabled=drill_enabled,
        drill_tooltip=drill_tooltip,
        pdf_enabled=pdf_state.enabled,
        pdf_label=pdf_state.label_vi,
        pdf_tooltip=pdf_state.tooltip_vi,
        pdf_block_reason=pdf_state.block_reason_vi,
        hud_status=hud_status,
        shortcut_hint=shortcut_hint,
        case_display_label=case_display_label,
    )


def build_studio_qss(brand: BrandConfig = DEFAULT_BRAND) -> str:
    """Return a high-contrast clinical dark-slate QSS theme for CBCT viewing.

    Avoids ``!important`` (unsupported by Qt QSS) and preserves warning pill
    readability inside ``ImplantVNPanelRoot``.
    """
    _ = brand  # reserved for future per-brand accent overrides
    p = STUDIO_DARK_PALETTE
    return f"""
QWidget#DibixStudioWindow {{
    background-color: {p['bg_window']};
    color: {p['text_primary']};
    font-size: 12px;
}}
QFrame#DibixStudioTopBar {{
    background-color: {p['bg_surface']};
    border-bottom: 1px solid {p['border']};
}}
QLabel#dibixBrandLabel {{
    color: #ffffff;
    background-color: {p['accent_active']};
    border: 1px solid {p['accent_hover']};
    border-radius: 5px;
    font-weight: bold;
    font-size: 13px;
    padding: 2px 9px;
}}
QLabel#dibixCaseStatus {{
    color: {p['text_primary']};
    background-color: {p['bg_input']};
    border: 1px solid {p['border']};
    border-radius: 5px;
    font-weight: 600;
    font-size: 11px;
    padding: 2px 8px;
}}
QLabel#dibixResearchBadge {{
    color: {p['badge_text']};
    background-color: {p['badge_bg']};
    border: 1px solid {p['badge_border']};
    border-radius: 5px;
    font-weight: bold;
    font-size: 11px;
    padding: 2px 8px;
}}
QPushButton#dibixLayoutBtn {{
    color: {p['text_secondary']};
    background-color: {p['bg_elevated']};
    border: 1px solid {p['border']};
    border-radius: 4px;
    padding: 2px 8px;
    min-height: 22px;
    font-weight: 600;
    font-size: 11px;
}}
QPushButton#dibixLayoutBtn:hover {{
    background-color: #263449;
    border-color: {p['accent_hover']};
    color: #ffffff;
}}
QPushButton#dibixLayoutBtn:checked {{
    background-color: {p['accent_active']};
    border: 1px solid {p['border_focus']};
    color: #ffffff;
}}
QPushButton#dibixActionBtn, QPushButton#dibixModeToggle {{
    color: {p['text_primary']};
    background-color: {p['bg_elevated']};
    border: 1px solid {p['border']};
    border-radius: 4px;
    padding: 2px 8px;
    min-height: 22px;
    font-weight: 600;
    font-size: 11px;
}}
QPushButton#dibixActionBtn:hover, QPushButton#dibixModeToggle:hover {{
    background-color: #263449;
    border-color: {p['accent_hover']};
}}
QPushButton#dibixActionBtn:disabled {{
    background-color: #131c2e;
    color: #64748b;
    border-color: #1e293b;
}}
QPushButton#dibixAppBtn {{
    color: {p['text_secondary']};
    background-color: {p['bg_input']};
    border: 1px solid {p['border']};
    border-radius: 4px;
    padding: 2px 7px;
    min-height: 22px;
    font-weight: 600;
    font-size: 11px;
}}
QPushButton#dibixAppBtn:hover {{
    background-color: #263449;
    border-color: {p['accent_hover']};
    color: #ffffff;
}}
QPushButton#dibixAppBtn:checked {{
    background-color: {p['accent']};
    border: 1px solid {p['border_focus']};
    color: #ffffff;
}}
QPushButton#dibixPdfBtn {{
    color: #ffffff;
    background-color: {p['accent_active']};
    border: 1px solid {p['border_focus']};
    border-radius: 4px;
    padding: 2px 8px;
    min-height: 22px;
    font-weight: bold;
    font-size: 11px;
}}
QPushButton#dibixPdfBtn:hover {{
    background-color: {p['accent_hover']};
}}
QPushButton#dibixPdfBtn:disabled {{
    background-color: #131c2e;
    color: #64748b;
    border: 1px solid #1e293b;
}}
QPushButton#dibixPdfBtn[draftOnly="true"] {{
    color: #fde68a;
    background-color: #292117;
    border: 1px solid #d97706;
    font-weight: 600;
}}
QPushButton#dibixPdfBtn[draftOnly="true"]:hover {{
    background-color: #3f2f1c;
    border-color: #f59e0b;
    color: #fef3c7;
}}
QFrame#DibixCaseQcDashboard {{
    background-color: {p['bg_elevated']};
    border-bottom: 1px solid {p['border']};
}}
QFrame#DibixOrthoCard {{
    background-color: {p['bg_elevated']};
    border-bottom: 1px solid {p['border_focus']};
}}
QLabel#dibixOrthoTitle {{
    color: #ffffff;
    font-size: 14px;
    font-weight: bold;
}}
QLabel#dibixOrthoDesc {{
    color: {p['text_secondary']};
    font-size: 12px;
}}
QLabel#dibixOrthoStatus {{
    color: #fcd34d;
    font-size: 11px;
}}
QPushButton#dibixModeToggle:checked {{
    background-color: #1e3a8a;
    border-color: {p['border_focus']};
    color: #ffffff;
}}
QFrame#DibixWelcomeBanner {{
    background-color: {p['bg_surface']};
    border-bottom: 1px solid {p['border']};
}}
QLabel#dibixWelcomeTitle {{
    color: #ffffff;
    font-size: 13px;
    font-weight: bold;
}}
QLabel#dibixWelcomeSubtitle {{
    color: {p['text_secondary']};
    font-size: 11px;
}}
QLabel#dibixWelcomeNote {{
    color: #fcd34d;
    font-size: 11px;
}}
QPushButton#dibixWelcomePrimary {{
    background-color: {p['accent']};
    color: #ffffff;
    border: 1px solid {p['border_focus']};
    border-radius: 4px;
    padding: 3px 10px;
    min-height: 24px;
    font-weight: bold;
    font-size: 11px;
}}
QPushButton#dibixWelcomePrimary:hover {{
    background-color: {p['accent_hover']};
}}
QPushButton#dibixWelcomeSecondary {{
    background-color: {p['bg_elevated']};
    color: {p['text_primary']};
    border: 1px solid {p['border']};
    border-radius: 4px;
    padding: 3px 10px;
    min-height: 24px;
    font-weight: 600;
    font-size: 11px;
}}
QPushButton#dibixWelcomeSecondary:hover {{
    border-color: {p['accent_hover']};
    background-color: #263449;
}}
QFrame#DibixStudioFooter {{
    background-color: {p['bg_input']};
    border-top: 1px solid {p['border']};
}}
QLabel#dibixFooterLeft, QLabel#dibixFooterRight {{
    color: {p['text_muted']};
    font-size: 11px;
}}
QLabel#dibixFooterHud {{
    color: {p['text_secondary']};
    background-color: {p['bg_elevated']};
    border: 1px solid {p['border']};
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
    padding: 0px 8px;
}}
QSplitter::handle {{
    background-color: {p['border']};
    width: 3px;
}}
QSplitter::handle:hover {{
    background-color: {p['accent_hover']};
}}
QWidget#ImplantVNPanelRoot {{
    background-color: {p['bg_surface']};
    color: {p['text_primary']};
}}
QWidget#ImplantVNPanelRoot QLabel {{
    color: {p['text_primary']};
}}
QWidget#ImplantVNPanelRoot QLabel#ivnMissing {{
    background-color: #fef3c7;
    color: #78350f;
}}
QWidget#ImplantVNPanelRoot QScrollArea,
QWidget#ImplantVNPanelRoot QScrollArea > QWidget > QWidget {{
    background-color: {p['bg_surface']};
}}
QWidget#ImplantVNPanelRoot QPushButton {{
    background-color: {p['bg_elevated']};
    color: {p['text_primary']};
    border: 1px solid {p['border']};
    border-radius: 4px;
}}
QWidget#ImplantVNPanelRoot QPushButton:hover {{
    background-color: #263449;
    border-color: {p['accent_hover']};
}}
QWidget#ImplantVNPanelRoot QPushButton:disabled {{
    background-color: #131c2e;
    color: #64748b;
    border-color: #1e293b;
}}
QWidget#ImplantVNPanelRoot QComboBox,
QWidget#ImplantVNPanelRoot QLineEdit,
QWidget#ImplantVNPanelRoot QPlainTextEdit,
QWidget#ImplantVNPanelRoot QSpinBox,
QWidget#ImplantVNPanelRoot QDoubleSpinBox {{
    background-color: {p['bg_input']};
    color: {p['text_primary']};
    border: 1px solid {p['border']};
    border-radius: 4px;
    padding: 3px 6px;
}}
QWidget#ImplantVNPanelRoot QComboBox {{
    min-height: 26px;
    padding: 4px 8px;
}}
QWidget#ImplantVNPanelRoot QComboBox QAbstractItemView {{
    background-color: {p['bg_elevated']};
    color: {p['text_primary']};
    selection-background-color: {p['accent_active']};
}}
QWidget#ImplantVNPanelRoot QTabWidget::pane {{
    border: 1px solid {p['border']};
    background-color: {p['bg_surface']};
}}
QWidget#ImplantVNPanelRoot QTabBar::tab {{
    background-color: {p['bg_elevated']};
    color: {p['text_secondary']};
    border: 1px solid {p['border']};
    padding: 4px 10px;
}}
QWidget#ImplantVNPanelRoot QTabBar::tab:selected {{
    background-color: {p['accent_active']};
    color: #ffffff;
    font-weight: bold;
}}
QWidget#ImplantVNPanelRoot QCheckBox {{
    color: {p['text_primary']};
    spacing: 6px;
}}
QWidget#ImplantVNPanelRoot QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1.5px solid #64748b;
    border-radius: 3px;
    background: #0f172a;
}}
QWidget#ImplantVNPanelRoot QCheckBox::indicator:checked {{
    border: 1.5px solid #38bdf8;
    background: #0284c7;
}}
"""


STUDIO_DARK_QSS = build_studio_qss(DEFAULT_BRAND)


def _require_qt(qt_module: Any) -> Any:
    mod = qt if qt_module is None else qt_module
    if mod is None or not hasattr(mod, "QFrame"):
        raise RuntimeError("Qt is required to instantiate StudioChrome widgets.")
    return mod


class StudioTopBar:
    """Clinical top bar: brand identity, Implant|Ortho switcher, PHI-safe badge, layouts, 1-click drill/PDF, mode."""

    def __init__(
        self,
        *,
        brand: BrandConfig = DEFAULT_BRAND,
        on_select_layout: Optional[Callable[[str], None]] = None,
        on_toggle_mode: Optional[Callable[[bool], None]] = None,
        on_change_case: Optional[Callable[[], None]] = None,
        on_select_app: Optional[Callable[[str], None]] = None,
        on_open_drill: Optional[Callable[[], None]] = None,
        on_export_pdf: Optional[Callable[[], None]] = None,
        on_open_session: Optional[Callable[[], None]] = None,
        on_toggle_qc: Optional[Callable[[bool], None]] = None,
        qt_module: Any = None,
    ) -> None:
        q = _require_qt(qt_module)
        self._qt = q
        self.brand = brand
        self._on_select_layout = on_select_layout
        self._on_toggle_mode = on_toggle_mode
        self._on_change_case = on_change_case
        self._on_select_app = on_select_app
        self._on_open_drill = on_open_drill
        self._on_export_pdf = on_export_pdf
        self._on_open_session = on_open_session
        self._on_toggle_qc = on_toggle_qc
        self._syncing = False

        self.widget = q.QFrame()
        self.widget.setObjectName("DibixStudioTopBar")
        self.widget.setFixedHeight(38)
        row = q.QHBoxLayout(self.widget)
        row.setContentsMargins(10, 2, 10, 2)
        row.setSpacing(6)

        self.brand_label = q.QLabel(brand.topbar_title)
        self.brand_label.setObjectName("dibixBrandLabel")
        self.brand_label.setToolTip(f"{brand.studio_name} — {brand.tagline} ({brand.publisher})")
        row.addWidget(self.brand_label)

        self.app_buttons: Dict[str, Any] = {}
        for desc in brand.app_descriptors:
            app_btn = q.QPushButton(desc.display_name)
            app_btn.setObjectName("dibixAppBtn")
            app_btn.setCheckable(True)
            app_btn.setChecked(desc.app_id == "implant")
            app_btn.setToolTip(f"{desc.display_name} ({desc.module_key}) — {desc.description_vi}")
            app_btn.clicked.connect(lambda _checked=False, aid=desc.app_id: self._handle_app_click(aid))
            row.addWidget(app_btn)
            self.app_buttons[desc.app_id] = app_btn
        self.implant_app_btn = self.app_buttons["implant"]
        self.ortho_app_btn = self.app_buttons["ortho"]

        self.case_status_label = q.QLabel("Chưa mở ca")
        self.case_status_label.setObjectName("dibixCaseStatus")
        self.case_status_label.setToolTip(
            "Chưa mở ca: chọn ca mẫu hoặc mở thư mục ca phòng khám DICOM + IOS."
        )
        row.addWidget(self.case_status_label)

        row.addStretch(1)

        self.layout_buttons: Dict[str, Any] = {}
        for preset in STUDIO_LAYOUT_PRESETS:
            btn = q.QPushButton(preset.label_vi)
            btn.setObjectName("dibixLayoutBtn")
            btn.setCheckable(True)
            shortcut_key = _LAYOUT_SHORTCUT_BY_PRESET.get(preset.key, "")
            tip = f"{preset.tooltip_vi} ({shortcut_key})" if shortcut_key else preset.tooltip_vi
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _checked=False, k=preset.key: self._handle_layout_click(k))
            row.addWidget(btn)
            self.layout_buttons[preset.key] = btn

        row.addStretch(1)

        self.drill_btn = q.QPushButton("Bảng khoan")
        self.drill_btn.setObjectName("dibixActionBtn")
        self.drill_btn.setToolTip("Mở nhanh trình tự mũi khoan & cữ 3D (Bước 7 · Ctrl+D).")
        self.drill_btn.clicked.connect(lambda _checked=False: self._handle_open_drill())
        row.addWidget(self.drill_btn)

        self.qc_btn = q.QPushButton("Bảng QC")
        self.qc_btn.setObjectName("dibixActionBtn")
        self.qc_btn.setCheckable(True)
        self.qc_btn.setToolTip("Mở / ẩn Bảng kiểm tra QC 7 phân hệ (chỉ đọc, không tự duyệt).")
        self.qc_btn.toggled.connect(self._handle_qc_toggled)
        row.addWidget(self.qc_btn)

        self.open_session_btn = q.QPushButton("Mở phiên")
        self.open_session_btn.setObjectName("dibixActionBtn")
        self.open_session_btn.setToolTip("Mở phiên ca đã lưu (.ivnsess.json · Ctrl+O).")
        self.open_session_btn.clicked.connect(lambda _checked=False: self._handle_open_session())
        row.addWidget(self.open_session_btn)

        self.pdf_btn = q.QPushButton("Xuất PDF")
        self.pdf_btn.setObjectName("dibixPdfBtn")
        self.pdf_btn.setEnabled(False)
        self.pdf_btn.setToolTip("Chưa mở ca: mở ca mẫu hoặc ca phòng khám trước khi xuất PDF.")
        self.pdf_btn.clicked.connect(lambda _checked=False: self._handle_export_pdf())
        row.addWidget(self.pdf_btn)

        self.mode_toggle_btn = q.QPushButton(format_mode_button_text(False))
        self.mode_toggle_btn.setObjectName("dibixModeToggle")
        self.mode_toggle_btn.setCheckable(True)
        self.mode_toggle_btn.setToolTip(
            "Chuyển giữa giao diện Cơ bản (4 bước) và Đầy đủ (9 bước nâng cao) — "
            "tách biệt với chế độ kiểm định duyệt bước."
        )
        self.mode_toggle_btn.toggled.connect(self._handle_mode_toggled)
        row.addWidget(self.mode_toggle_btn)

        self.case_btn = q.QPushButton("Mở ca / Đổi ca")
        self.case_btn.setObjectName("dibixActionBtn")
        self.case_btn.setToolTip("Mở ca mẫu tại máy hoặc nhập thư mục ca phòng khám DICOM + IOS.")
        self.case_btn.clicked.connect(lambda _checked=False: self._handle_change_case())
        row.addWidget(self.case_btn)

        self.research_badge = q.QLabel(brand.research_badge_vi)
        self.research_badge.setObjectName("dibixResearchBadge")
        self.research_badge.setToolTip(
            "Nguyên mẫu nghiên cứu nội bộ — không thay thế chẩn đoán hoặc phê duyệt lâm sàng."
        )
        row.addWidget(self.research_badge)

    def _handle_app_click(self, app_id: str) -> None:
        if self._syncing:
            return
        if self._on_select_app is not None:
            self._on_select_app(app_id)

    def _handle_layout_click(self, preset_key: str) -> None:
        if self._syncing:
            return
        if self._on_select_layout is not None:
            self._on_select_layout(preset_key)

    def _handle_mode_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        if self._on_toggle_mode is not None:
            self._on_toggle_mode(bool(checked))

    def _handle_change_case(self) -> None:
        if self._on_change_case is not None:
            self._on_change_case()

    def _handle_open_drill(self) -> None:
        if self._on_open_drill is not None:
            self._on_open_drill()

    def _handle_export_pdf(self) -> None:
        if self._on_export_pdf is not None:
            self._on_export_pdf()

    def _handle_open_session(self) -> None:
        if self._on_open_session is not None:
            self._on_open_session()

    def _handle_qc_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        if self._on_toggle_qc is not None:
            self._on_toggle_qc(bool(checked))

    def apply_qc_badge(self, badge_text: str, *, checked: bool = False) -> None:
        self._syncing = True
        try:
            self.qc_btn.setChecked(bool(checked))
            self.qc_btn.setText("Bảng QC")
            self.qc_btn.setToolTip(f"{badge_text} — Bấm để mở/ẩn Bảng QC 7 phân hệ (chỉ đọc).")
        finally:
            self._syncing = False

    def apply_state(self, state: ChromeState) -> None:
        self._syncing = True
        try:
            self.brand_label.setText(state.topbar_title)
            display_label = state.case_display_label or state.case_status
            self.case_status_label.setText(display_label)
            case_tip = display_label
            if not case_tip or case_tip == "Chưa mở ca":
                self.case_status_label.setToolTip(
                    "Chưa mở ca: chọn ca mẫu hoặc mở thư mục ca phòng khám DICOM + IOS."
                )
            else:
                self.case_status_label.setToolTip(
                    f"Ca đang mở: {case_tip} (nhãn ẩn danh nội bộ)."
                )
            self.research_badge.setText(state.research_badge)
            self.mode_toggle_btn.setChecked(state.advanced_mode)
            self.mode_toggle_btn.setText(state.mode_label)
            for aid, btn in self.app_buttons.items():
                btn.setChecked(aid == state.active_app)
            for key, btn in self.layout_buttons.items():
                btn.setChecked(key == state.active_layout)
            self.drill_btn.setEnabled(state.drill_enabled)
            self.drill_btn.setToolTip(state.drill_tooltip)
            self.open_session_btn.setEnabled(state.drill_enabled)
            self.pdf_btn.setEnabled(state.pdf_enabled)
            self.pdf_btn.setText(state.pdf_label)
            self.pdf_btn.setToolTip(state.pdf_tooltip)
            is_draft_pdf = state.pdf_enabled and ("nháp" in state.pdf_label.lower())
            if hasattr(self.pdf_btn, "setProperty"):
                self.pdf_btn.setProperty("draftOnly", is_draft_pdf)
                style_fn = getattr(self.pdf_btn, "style", None)
                if callable(style_fn):
                    st = style_fn()
                    if st is not None and hasattr(st, "unpolish") and hasattr(st, "polish"):
                        st.unpolish(self.pdf_btn)
                        st.polish(self.pdf_btn)
        finally:
            self._syncing = False


class StudioOrthoCard:
    """PHI-safe integration-readiness card shown when DIBIXOrtho is not installed in Slicer."""

    def __init__(
        self,
        *,
        brand: BrandConfig = DEFAULT_BRAND,
        on_return_implant: Optional[Callable[[], None]] = None,
        qt_module: Any = None,
    ) -> None:
        q = _require_qt(qt_module)
        self.brand = brand
        self._on_return_implant = on_return_implant

        ortho_desc = brand.app_descriptors[1]
        self.widget = q.QFrame()
        self.widget.setObjectName("DibixOrthoCard")
        layout = q.QVBoxLayout(self.widget)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)

        self.title_label = q.QLabel(
            f"{ortho_desc.display_name} ({ortho_desc.module_key}) — {ortho_desc.status_vi}"
        )
        self.title_label.setObjectName("dibixOrthoTitle")
        layout.addWidget(self.title_label)

        self.description_label = q.QLabel(ortho_desc.description_vi)
        self.description_label.setObjectName("dibixOrthoDesc")
        self.description_label.setWordWrap(True)
        layout.addWidget(self.description_label)

        self.status_label = q.QLabel(
            f"Mô-đun {ortho_desc.module_key} chưa được cài đặt trong phiên 3D Slicer hiện tại. "
            f"Phiên {brand.implant_module} và trạng thái ca đang mở vẫn được giữ nguyên 100%."
        )
        self.status_label.setObjectName("dibixOrthoStatus")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        actions = q.QHBoxLayout()
        actions.setSpacing(8)
        self.return_implant_btn = q.QPushButton(f"Quay lại {brand.implant_module}")
        self.return_implant_btn.setObjectName("dibixWelcomePrimary")
        self.return_implant_btn.clicked.connect(lambda _c=False: self._handle_return())
        actions.addWidget(self.return_implant_btn)
        actions.addStretch(1)
        layout.addLayout(actions)

        self.widget.setVisible(False)

    def _handle_return(self) -> None:
        if self._on_return_implant is not None:
            self._on_return_implant()

    def apply_state(self, state: ChromeState) -> None:
        self.widget.setVisible(state.show_ortho_card)


class StudioWelcomeBanner:
    """Compact auto-hiding launch banner shown only when no case is loaded."""

    def __init__(
        self,
        *,
        brand: BrandConfig = DEFAULT_BRAND,
        on_open_sample: Optional[Callable[[str], None]] = None,
        on_open_clinic: Optional[Callable[[], None]] = None,
        qt_module: Any = None,
    ) -> None:
        q = _require_qt(qt_module)
        self.brand = brand
        self._on_open_sample = on_open_sample
        self._on_open_clinic = on_open_clinic

        self.widget = q.QFrame()
        self.widget.setObjectName("DibixWelcomeBanner")
        if callable(getattr(self.widget, "setMaximumHeight", None)):
            self.widget.setMaximumHeight(44)
        layout = q.QHBoxLayout(self.widget)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(8)

        suite_line = " · ".join(brand.suite_modules)
        subtitle_text = f"{brand.tagline} ({brand.publisher}) · {suite_line}"
        note_text = f"{brand.research_badge_vi} — Tự động ẩn ngay khi mở ca. Không dùng thay thế chẩn đoán lâm sàng."

        self.title_label = q.QLabel(f"{brand.studio_name} — {brand.implant_module}")
        self.title_label.setObjectName("dibixWelcomeTitle")
        if callable(getattr(self.title_label, "setToolTip", None)):
            self.title_label.setToolTip(f"{subtitle_text}\n{note_text}")
        layout.addWidget(self.title_label)

        self.subtitle_label = q.QLabel(subtitle_text)
        self.subtitle_label.setObjectName("dibixWelcomeSubtitle")
        self.subtitle_label.setWordWrap(True)
        if callable(getattr(self.subtitle_label, "setVisible", None)):
            self.subtitle_label.setVisible(False)

        self.note_label = q.QLabel(note_text)
        self.note_label.setObjectName("dibixWelcomeNote")
        self.note_label.setWordWrap(True)
        if callable(getattr(self.note_label, "setVisible", None)):
            self.note_label.setVisible(False)

        layout.addStretch(1)

        self.open_lower_btn = q.QPushButton("Mở ca mẫu hàm dưới")
        self.open_lower_btn.setObjectName("dibixWelcomePrimary")
        self.open_lower_btn.setToolTip(
            "Mở ca mẫu hàm dưới (dữ liệu kiểm thử nội bộ tại máy, chỉ dùng nghiên cứu)."
        )
        self.open_lower_btn.clicked.connect(lambda _c=False: self._trigger_sample("real_lower"))
        layout.addWidget(self.open_lower_btn)

        self.open_upper_btn = q.QPushButton("Mở ca mẫu hàm trên")
        self.open_upper_btn.setObjectName("dibixWelcomePrimary")
        self.open_upper_btn.setToolTip(
            "Mở ca mẫu hàm trên (dữ liệu kiểm thử nội bộ tại máy, chỉ dùng nghiên cứu)."
        )
        self.open_upper_btn.clicked.connect(lambda _c=False: self._trigger_sample("real_upper"))
        layout.addWidget(self.open_upper_btn)

        self.open_clinic_btn = q.QPushButton("Mở thư mục ca DICOM + IOS...")
        self.open_clinic_btn.setObjectName("dibixWelcomeSecondary")
        self.open_clinic_btn.clicked.connect(lambda _c=False: self._trigger_clinic())
        layout.addWidget(self.open_clinic_btn)

    def _trigger_sample(self, case_key: str) -> None:
        if self._on_open_sample is not None:
            self._on_open_sample(case_key)

    def _trigger_clinic(self) -> None:
        if self._on_open_clinic is not None:
            self._on_open_clinic()

    def set_sample_availability(self, lower_available: bool, upper_available: bool) -> None:
        self.open_lower_btn.setEnabled(bool(lower_available))
        self.open_upper_btn.setEnabled(bool(upper_available))

    def apply_state(self, state: ChromeState) -> None:
        self.widget.setVisible(state.show_welcome)


class StudioFooter:
    """Thin studio footer showing brand identity, live clinical HUD status, active layout, and ESTIMATED notice."""

    def __init__(self, *, brand: BrandConfig = DEFAULT_BRAND, qt_module: Any = None) -> None:
        q = _require_qt(qt_module)
        self.widget = q.QFrame()
        self.widget.setObjectName("DibixStudioFooter")
        self.widget.setFixedHeight(22)
        row = q.QHBoxLayout(self.widget)
        row.setContentsMargins(10, 1, 10, 1)
        row.setSpacing(8)

        self.left_label = q.QLabel(f"{brand.footer_title} (Nền tảng: {brand.internal_engine})")
        self.left_label.setObjectName("dibixFooterLeft")
        row.addWidget(self.left_label)

        row.addStretch(1)

        self.hud_label = q.QLabel("")
        self.hud_label.setObjectName("dibixFooterHud")
        self.hud_label.setToolTip(format_shortcut_hud_hint())
        row.addWidget(self.hud_label)

        row.addStretch(1)

        self.right_label = q.QLabel("")
        self.right_label.setObjectName("dibixFooterRight")
        row.addWidget(self.right_label)

    def apply_state(self, state: ChromeState) -> None:
        self.left_label.setText(state.footer_left)
        self.hud_label.setText(state.hud_status)
        if state.shortcut_hint:
            self.hud_label.setToolTip(state.shortcut_hint)
        self.right_label.setText(state.footer_right)


class StudioChrome:
    """Coordinating controller for DIBIX Studio top bar, welcome banner, theme, and footer."""

    def __init__(
        self,
        window: Any,
        shell: Any,
        layout_manager: Any,
        slicer_module: Any = None,
        *,
        brand: BrandConfig = DEFAULT_BRAND,
        qt_module: Any = None,
    ) -> None:
        self.window = window
        self.shell = shell
        self.layout_manager = layout_manager
        self.slicer = slicer_module
        self.brand = brand
        self.active_layout_key = "FourUp"
        self.active_app_id = "implant"
        self._show_ortho_card = False
        self._show_qc_drawer = False
        self._disposed = False
        self._last_qc_case_token: Any = None
        self._last_qc_bundle_ref: Any = None
        self._qc_case_token_initialized = False
        self._tabs_connected: Any = None
        self._qt = _require_qt(qt_module)
        self._shortcuts: List[Tuple[Any, Callable[..., None], str]] = []
        self._extra_shortcuts: List[Tuple[Any, Callable[..., None], str]] = []

        if hasattr(self.window, "setObjectName"):
            self.window.setObjectName("DibixStudioWindow")
        if hasattr(self.window, "setStyleSheet"):
            self.window.setStyleSheet(build_studio_qss(brand))

        self.topbar = StudioTopBar(
            brand=brand,
            on_select_layout=self.set_layout,
            on_toggle_mode=self.set_advanced_mode,
            on_change_case=self.open_case_picker,
            on_select_app=self.select_app,
            on_open_drill=self.open_drill_protocol,
            on_export_pdf=self.export_pdf,
            on_open_session=self.open_session,
            on_toggle_qc=self.toggle_qc_dashboard,
            qt_module=qt_module,
        )
        self.welcome = StudioWelcomeBanner(
            brand=brand,
            on_open_sample=self._open_sample,
            on_open_clinic=self._open_clinic,
            qt_module=qt_module,
        )
        self.ortho_card = StudioOrthoCard(
            brand=brand,
            on_return_implant=lambda: self.select_app("implant"),
            qt_module=qt_module,
        )
        from .case_qc_dashboard import StudioCaseQcDashboard

        chrome_ref = weakref.ref(self)

        def _nav_step(step_id: int) -> None:
            ctrl = chrome_ref()
            if ctrl is not None and not ctrl._disposed:
                ctrl._navigate_qc_step(step_id)

        def _refresh_qc() -> None:
            ctrl = chrome_ref()
            if ctrl is not None and not ctrl._disposed:
                ctrl.sync()

        self.qc_drawer = StudioCaseQcDashboard(
            brand=brand,
            on_navigate_step=_nav_step,
            on_refresh_requested=_refresh_qc,
            qt_module=qt_module,
            max_height=280,
        )
        self.qc_drawer.widget.setVisible(False)
        self.footer = StudioFooter(brand=brand, qt_module=qt_module)

        self._sync_cb: Callable[[], Any] = self.sync
        self._advanced_toggled_cb: Callable[[bool], None] = self._on_shell_advanced_toggled
        self._tabs_changed_cb: Callable[[int], None] = self._on_shell_tab_changed
        self._advanced_btn_connected: Any = None

        add_listener = getattr(self.shell, "add_refresh_listener", None)
        if callable(add_listener):
            add_listener(self._sync_cb)
        chairside = getattr(self.shell, "chairside", None)
        advanced_btn = getattr(chairside, "advanced", None)
        if advanced_btn is not None and hasattr(advanced_btn, "toggled"):
            try:
                advanced_btn.toggled.connect(self._advanced_toggled_cb)
                self._advanced_btn_connected = advanced_btn
            except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                _LOGGER.debug(
                    "StudioChrome.__init__: connect advanced.toggled skipped (%s)",
                    type(exc).__name__,
                )
        tabs = getattr(self.shell, "_tabs", None)
        tabs_changed = getattr(tabs, "currentChanged", None) if tabs is not None else None
        if tabs_changed is not None and callable(getattr(tabs_changed, "connect", None)):
            try:
                tabs_changed.connect(self._tabs_changed_cb)
                self._tabs_connected = tabs
            except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                _LOGGER.debug(
                    "StudioChrome.__init__: connect _tabs.currentChanged skipped (%s)",
                    type(exc).__name__,
                )
        self._record_qc_case_token(getattr(self.shell, "session", None))
        self._install_shortcuts(self._qt)

    def _install_shortcuts(self, qt_module: Any) -> None:
        """Bind clinical ``QShortcut`` entries safely when Qt provides ``QShortcut``."""
        shortcut_cls = getattr(qt_module, "QShortcut", None)
        if shortcut_cls is None or self.window is None:
            return
        key_seq_cls = getattr(qt_module, "QKeySequence", None)
        qt_ns = getattr(qt_module, "Qt", None)
        win_ctx = getattr(qt_ns, "WindowShortcut", None) if qt_ns is not None else None
        chrome_ref = weakref.ref(self)
        def _bind_group(specs: Sequence[StudioShortcutSpec], target_list: List[Tuple[Any, Callable[..., None], str]]) -> None:
            for spec in specs:
                try:
                    seq = key_seq_cls(spec.key_seq) if key_seq_cls is not None else spec.key_seq
                    sc = shortcut_cls(seq, self.window)
                    if win_ctx is not None and hasattr(sc, "setContext"):
                        sc.setContext(win_ctx)

                    def _make_cb(canonical_key: str) -> Callable[..., None]:
                        def _on_activated(*_args: Any) -> None:
                            ctrl = chrome_ref()
                            if ctrl is not None and not ctrl._disposed:
                                ctrl.dispatch_shortcut(canonical_key)

                        return _on_activated

                    cb = _make_cb(spec.key_seq)
                    sc.activated.connect(cb)
                    target_list.append((sc, cb, spec.key_seq))
                except Exception:  # noqa: BLE001 - non-QWidget test stub or headless environment
                    continue

        _bind_group(STUDIO_SHORTCUTS, self._shortcuts)
        _bind_group(STUDIO_SESSION_SHORTCUTS, self._extra_shortcuts)

    def active_shortcuts(self) -> Tuple[StudioShortcutSpec, ...]:
        """Return registered clinical shortcuts (empty after ``dispose()``)."""
        return () if self._disposed else STUDIO_SHORTCUTS

    def _trigger_session_action(self, action: str) -> bool:
        """Route Undo/Redo/Save strictly through existing guarded Chairside/SessionPanel gates."""
        if self._disposed or action not in ("undo", "redo", "save"):
            return False
        shell = self.shell
        if shell is None or getattr(shell, "_loading", False) or getattr(shell, "_closing", False):
            return False
        session = getattr(shell, "session", None)
        if session is None or getattr(session, "demo_bundle", None) is None:
            return False
        layers = getattr(session, "layers", None)
        if layers is None or getattr(layers, "mode", None) != "clinician":
            return False
        gate = getattr(session, "gate", None)
        if gate is None or getattr(gate, "is_intake_blocked", True) is not False:
            return False

        chairside = getattr(shell, "chairside", None)
        if chairside is not None:
            trigger_fn = getattr(chairside, "trigger_session_action", None)
            if callable(trigger_fn):
                ok = bool(trigger_fn(action))
                if ok:
                    self.sync()
                return ok
            target_fn = getattr(chairside, "_session_target", None)
            action_fn = getattr(chairside, "_session_action", None)
            if callable(target_fn) and callable(action_fn):
                if target_fn(action) is None:
                    return False
                action_fn(action)
                self.sync()
                return True

        panel = getattr(shell, "session_panel", None)
        if panel is None:
            return False
        target: Any = None
        if action == "undo":
            edit = getattr(shell, "implant_edit_panel", None)
            editor = getattr(edit, "editor", None) if edit is not None else None
            if editor is not None and (getattr(editor, "preview_only", False) or getattr(editor, "pending", False)):
                target = getattr(edit, "undo_btn", None)
            else:
                buttons = getattr(panel, "_buttons", None)
                target = buttons.get("undo") if isinstance(buttons, Mapping) else None
        elif action == "save" and chairside_export.is_clinic_case(session):
            clinic_save = getattr(panel, "_clinic_save", None)
            is_hidden = getattr(clinic_save, "isHidden", None)
            if clinic_save is not None and not (callable(is_hidden) and is_hidden()):
                target = clinic_save
        else:
            buttons = getattr(panel, "_buttons", None)
            target = buttons.get(action) if isinstance(buttons, Mapping) else None
        if target is None:
            return False
        enabled_attr = getattr(target, "enabled", None)
        if enabled_attr is not None:
            is_enabled = bool(enabled_attr() if callable(enabled_attr) else enabled_attr)
        else:
            is_enabled_fn = getattr(target, "isEnabled", None)
            is_enabled = bool(is_enabled_fn()) if callable(is_enabled_fn) else False
        click_fn = getattr(target, "click", None)
        if not is_enabled or not callable(click_fn):
            return False
        click_fn()
        self.sync()
        return True

    def open_session(self) -> bool:
        """Route ``Mở phiên`` (``Ctrl+O``) through the guarded SessionPanel open dialog."""
        if self._disposed:
            return False
        shell = self.shell
        if shell is None or getattr(shell, "_loading", False) or getattr(shell, "_closing", False):
            return False
        session = getattr(shell, "session", None)
        if session is not None:
            layers = getattr(session, "layers", None)
            if layers is not None and getattr(layers, "mode", None) != "clinician":
                return False
        chairside = getattr(shell, "chairside", None)
        if chairside is not None:
            trigger_fn = getattr(chairside, "trigger_session_action", None)
            if callable(trigger_fn):
                ok = bool(trigger_fn("open"))
                if ok:
                    self.sync()
                return ok
        panel = getattr(shell, "session_panel", None)
        if panel is None:
            return False
        buttons = getattr(panel, "_buttons", None)
        target = buttons.get("open") if isinstance(buttons, Mapping) else None
        if target is not None:
            enabled_attr = getattr(target, "enabled", None)
            if enabled_attr is not None:
                is_enabled = bool(enabled_attr() if callable(enabled_attr) else enabled_attr)
            else:
                is_enabled_fn = getattr(target, "isEnabled", None)
                is_enabled = bool(is_enabled_fn()) if callable(is_enabled_fn) else True
            click_fn = getattr(target, "click", None)
            if is_enabled and callable(click_fn):
                click_fn()
                self.sync()
                return True
        open_dialog = getattr(panel, "open_file_dialog", None)
        if callable(open_dialog):
            open_dialog()
            self.sync()
            return True
        return False

    def _is_audit_tab_active(self) -> bool:
        tabs = getattr(self.shell, "_tabs", None)
        if tabs is None:
            return False
        raw_idx = getattr(tabs, "currentIndex", -1)
        try:
            idx = int(raw_idx() if callable(raw_idx) else raw_idx)
        except (TypeError, ValueError):
            return False
        if idx < 0:
            return False
        tab_text_fn = getattr(tabs, "tabText", None)
        if callable(tab_text_fn):
            try:
                label = str(tab_text_fn(idx) or "")
            except (RuntimeError, TypeError, ValueError):
                label = ""
            if label:
                return "kiểm định" in label.lower()
        return idx == 1

    def _on_shell_tab_changed(self, _index: int = -1) -> None:
        if self._disposed:
            return
        if self._is_audit_tab_active() and self._show_qc_drawer:
            self._show_qc_drawer = False
            if self.qc_drawer is not None:
                self.qc_drawer.widget.setVisible(False)
            self.sync()

    def _case_token_for_session(self, session: Any) -> Tuple[Any, Any]:
        bundle = getattr(session, "demo_bundle", None) if session is not None else None
        if bundle is None:
            return None, None
        case_key = str(getattr(bundle, "case_key", "") or "")
        case_id = str(getattr(bundle, "case_id", "") or "")
        try:
            bref: Any = weakref.ref(bundle)
        except TypeError:
            bref = None
        return (id(bundle), case_key, case_id), bref

    def _record_qc_case_token(self, session: Any) -> bool:
        token, bref = self._case_token_for_session(session)
        prev_token = self._last_qc_case_token
        prev_bref = self._last_qc_bundle_ref
        was_init = self._qc_case_token_initialized
        self._last_qc_case_token = token
        self._last_qc_bundle_ref = bref
        self._qc_case_token_initialized = True
        if not was_init:
            return False
        if token != prev_token:
            return True
        if token is not None and prev_bref is not None and bref is not None:
            prev_obj = prev_bref()
            cur_obj = bref()
            if prev_obj is None or prev_obj is not cur_obj:
                return True
        return False

    def toggle_qc_dashboard(self, visible: Optional[bool] = None) -> bool:
        """Show or hide the read-only 7-domain ``StudioCaseQcDashboard`` drawer."""
        if self._disposed:
            return False
        target = (not self._show_qc_drawer) if visible is None else bool(visible)
        if target and self._is_audit_tab_active():
            target = False
        self._show_qc_drawer = target
        if self.qc_drawer is not None:
            self.qc_drawer.widget.setVisible(target)
        self.sync()
        return self._show_qc_drawer

    def _navigate_qc_step(self, step_id: int) -> bool:
        """Navigate to *step_id* via ``shell.go_step`` (gated by ``step_available``)."""
        if self._disposed:
            return False
        go_step = getattr(self.shell, "go_step", None)
        if callable(go_step):
            ok = bool(go_step(step_id))
            self.sync()
            return ok
        return False

    def dispatch_shortcut(self, key_seq: str) -> bool:
        """Execute a registered BlueSkyPlan-style clinical shortcut without bypassing any gate.

        - ``Ctrl+1/2/3`` -> ``set_layout("FourUp" / "OneUp3D" / "Conventional")``
        - ``Ctrl+Z/Y/S/O`` -> guarded Undo / Redo / Save / Open session callback
        - ``Ctrl+D`` -> ``open_drill_protocol()``
        - ``Ctrl+P`` -> ``export_pdf()`` (CS-2 fail-closed; returns ``False`` and writes 0 PDF when blocked)
        """
        if self._disposed:
            return False
        spec = resolve_shortcut(key_seq)
        if spec is None:
            return False
        preset_key = _PRESET_BY_SHORTCUT_ACTION.get(spec.action_id)
        if preset_key is not None:
            return bool(self.set_layout(preset_key))
        if spec.action_id == "undo":
            return self._trigger_session_action("undo")
        if spec.action_id == "redo":
            return self._trigger_session_action("redo")
        if spec.action_id == "save_session":
            return self._trigger_session_action("save")
        if spec.action_id == "open_session":
            return self.open_session()
        if spec.action_id == "open_drill":
            return bool(self.open_drill_protocol())
        if spec.action_id == "export_pdf":
            return self.export_pdf() is not None
        return False

    def _advanced_checked(self) -> bool:
        chairside = getattr(self.shell, "chairside", None)
        advanced_btn = getattr(chairside, "advanced", None)
        if advanced_btn is None:
            return False
        checked = getattr(advanced_btn, "checked", False)
        return bool(checked() if callable(checked) else checked)

    def _on_shell_advanced_toggled(self, _checked: bool = False) -> None:
        if not self._disposed:
            self.sync()

    def set_layout(self, preset_key: str) -> bool:
        if self._disposed:
            return False
        preset = resolve_layout_preset(preset_key)
        prev_key = self.active_layout_key
        applied = apply_slicer_layout(self.layout_manager, preset.key, self.slicer)
        if applied:
            self.active_layout_key = preset.key
            if preset.key == "Conventional" and preset.key != prev_key:
                guide = getattr(self.shell, "guide_export_panel", None)
                preview_node = getattr(guide, "preview_node", None) if guide is not None else None
                if _is_node_visible_3d(preview_node):
                    self._schedule_conventional_reframe()
        self.sync()
        return applied

    def _schedule_conventional_reframe(self) -> None:
        qt_mod = qt if qt is not None else sys.modules.get("qt")
        single_shot = getattr(getattr(qt_mod, "QTimer", None), "singleShot", None)
        if callable(single_shot):
            def _reframe() -> None:
                if self._disposed:
                    return
                self._reframe_3d_for_guide_preview()

            single_shot(0, _reframe)
        else:
            self._reframe_3d_for_guide_preview()

    def _reframe_3d_for_guide_preview(self) -> bool:
        if self._disposed:
            return False
        guide = getattr(self.shell, "guide_export_panel", None)
        preview_node = getattr(guide, "preview_node", None) if guide is not None else None
        if not _is_node_visible_3d(preview_node):
            return False
        lm = self.layout_manager
        w3_fn = getattr(lm, "threeDWidget", None) if lm is not None else None
        if not callable(w3_fn):
            return False
        w3 = w3_fn(0)
        if w3 is None:
            return False
        view_fn = getattr(w3, "threeDView", None)
        view = view_fn() if callable(view_fn) else None
        if view is None:
            return False
        rw_fn = getattr(view, "renderWindow", None)
        rw = rw_fn() if callable(rw_fn) else None
        rends_fn = getattr(rw, "GetRenderers", None) if rw is not None else None
        rends = rends_fn() if callable(rends_fn) else None
        first_fn = getattr(rends, "GetFirstRenderer", None) if rends is not None else None
        ren = first_fn() if callable(first_fn) else None
        cam_fn = getattr(ren, "GetActiveCamera", None) if ren is not None else None
        cam = cam_fn() if callable(cam_fn) else None
        if ren is None or cam is None:
            return False
        from ..logic import view_fit

        boxes: List[Optional[Sequence[float]]] = [view_fit._node_bounds(preview_node)]
        heatmap_node = getattr(guide, "undercut_heatmap_node", None)
        if _is_node_visible_3d(heatmap_node):
            boxes.append(view_fit._node_bounds(heatmap_node))
        session = getattr(self.shell, "session", None)
        pose_fn = getattr(session, "current_real_pose", None) if session is not None else None
        pose = pose_fn() if callable(pose_fn) else None
        pose_box = _pose_ras_bounds(pose)
        if pose_box is not None:
            boxes.append(pose_box)
        bounds = view_fit.merge_bounds(boxes)
        if bounds is None:
            return False
        xmin, xmax, ymin, ymax, zmin, zmax = bounds
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        cz = 0.5 * (zmin + zmax)
        dx = max(xmax - xmin, 1.0)
        dy = max(ymax - ymin, 1.0)
        dz = max(zmax - zmin, 1.0)
        side = 1.0 if cx >= 0.0 else -1.0
        vx_raw, vy_raw, vz_raw = side * 0.35, 0.82, 0.45
        v_norm = math.sqrt(vx_raw * vx_raw + vy_raw * vy_raw + vz_raw * vz_raw)
        vx, vy, vz = vx_raw / v_norm, vy_raw / v_norm, vz_raw / v_norm
        r_norm = math.hypot(-vy, vx)
        rx, ry, rz = -vy / r_norm, vx / r_norm, 0.0
        ux = vy * rz - vz * ry
        uy = vz * rx - vx * rz
        uz = vx * ry - vy * rx
        w_proj = abs(rx) * dx + abs(ry) * dy + abs(rz) * dz
        h_proj = abs(ux) * dx + abs(uy) * dy + abs(uz) * dz
        d_proj = abs(vx) * dx + abs(vy) * dy + abs(vz) * dz
        ren_w, ren_h = 1.0, 1.0
        get_size = getattr(ren, "GetSize", None)
        if callable(get_size):
            sz = get_size()
            if sz is not None and len(sz) >= 2 and float(sz[0]) > 0.0 and float(sz[1]) > 0.0:
                ren_w, ren_h = float(sz[0]), float(sz[1])
        aspect = max(ren_w / ren_h, 1e-3)
        get_va = getattr(cam, "GetViewAngle", None)
        raw_fov = float(get_va()) if callable(get_va) else 30.0
        fov_deg = raw_fov if math.isfinite(raw_fov) and 5.0 <= raw_fov <= 120.0 else 30.0
        tan_half_v = math.tan(math.radians(0.5 * fov_deg))
        tan_half_h = tan_half_v * aspect
        occ = _CONVENTIONAL_GUIDE_OCCUPANCY
        dist = max(
            (0.5 * h_proj) / (occ * tan_half_v),
            (0.5 * w_proj) / (occ * tan_half_h),
        ) + 0.5 * d_proj
        get_par = getattr(cam, "GetParallelProjection", None)
        if callable(get_par) and bool(get_par()):
            set_ps = getattr(cam, "SetParallelScale", None)
            if callable(set_ps):
                set_ps(max(0.5 * h_proj, (0.5 * w_proj) / aspect) / occ)
        cam.SetFocalPoint(cx, cy, cz)
        cam.SetPosition(cx + dist * vx, cy + dist * vy, cz + dist * vz)
        cam.SetViewUp(0.0, 0.0, 1.0)
        ren.ResetCameraClippingRange()
        view.forceRender()
        return True

    def set_advanced_mode(self, enabled: bool) -> None:
        if self._disposed:
            return
        chairside = getattr(self.shell, "chairside", None)
        advanced_btn = getattr(chairside, "advanced", None)
        if advanced_btn is not None and hasattr(advanced_btn, "setChecked"):
            if self._advanced_checked() != bool(enabled):
                advanced_btn.setChecked(bool(enabled))
        self.sync()

    def open_case_picker(self) -> None:
        if self._disposed:
            return
        chairside = getattr(self.shell, "chairside", None)
        change_fn = getattr(chairside, "_change_case", None)
        if callable(change_fn):
            change_fn()
        self.sync()

    def _open_sample(self, case_key: str) -> None:
        if self._disposed:
            return
        open_fn = getattr(self.shell, "open_case", None)
        if callable(open_fn):
            open_fn(case_key)
        self.sync()

    def _open_clinic(self) -> None:
        if self._disposed:
            return
        clinic_fn = getattr(self.shell, "open_clinic_case", None)
        if callable(clinic_fn):
            clinic_fn()
        self.sync()

    def _actor_id(self) -> Optional[str]:
        fn = getattr(self.shell, "_actor_id", None)
        if callable(fn):
            try:
                return str(fn())
            except Exception:  # noqa: BLE001
                return ""
        return None

    def _drilling_sequence_provider(self) -> Any:
        provider = getattr(self.shell, "drilling_sequence_provider", _UNSET)
        if provider is not _UNSET:
            return provider
        session = getattr(self.shell, "session", None)
        if session is None:
            return None
        from .main_shell import build_verified_drilling_sequence_for_session

        return lambda: build_verified_drilling_sequence_for_session(session)

    def select_app(self, app_id: str) -> str:
        """Switch top-bar focus between DIBIX Implant and DIBIX Ortho (DIBIXOrtho).

        Never closes the active Implant case or mutates ``ReviewGraph``.
        """
        key = str(app_id).strip().lower()
        if key not in ("implant", "ortho"):
            raise ValueError(f"Unknown studio app_id {app_id!r}; expected 'implant' or 'ortho'")
        if self._disposed:
            return self.active_app_id
        if key == "implant":
            if self.active_app_id == "ortho":
                try_select_slicer_module(self.slicer, IMPLANT_MODULE_DESCRIPTOR.module_key)
            self.active_app_id = "implant"
            self._show_ortho_card = False
            self.sync()
            return "implant"

        switched = try_select_slicer_module(self.slicer, ORTHO_MODULE_DESCRIPTOR.module_key)
        self.active_app_id = "ortho"
        self._show_ortho_card = not switched
        self.sync()
        return "ortho_module" if switched else "ortho_placeholder"

    def _reveal_drill_table(self) -> None:
        if self._disposed:
            return
        guide = getattr(self.shell, "guide_export_panel", None)
        if guide is None or getattr(guide, "_disposed", False):
            return
        drill_box = getattr(guide, "drill_box", None)
        if drill_box is not None and bool(getattr(drill_box, "collapsed", False)):
            return
        dp = getattr(guide, "drill_panel", None)
        table = getattr(dp, "table", None) if dp is not None else None
        if table is None:
            return

        def _is_visible(w: Any) -> bool:
            vis = getattr(w, "visible", None)
            if vis is None:
                vis_fn = getattr(w, "isVisible", None)
                return bool(vis_fn()) if callable(vis_fn) else True
            return bool(vis() if callable(vis) else vis)

        if not _is_visible(table):
            return

        def _sb_int(bar: Any, name: str, default: int = 0) -> int:
            attr = getattr(bar, name, default)
            try:
                return int(attr() if callable(attr) else attr)
            except (TypeError, ValueError):
                return int(default)

        node: Any = table
        seen = set()
        for _ in range(16):
            if node is None or id(node) in seen:
                break
            seen.add(id(node))
            lay_fn = getattr(node, "layout", None)
            lay = lay_fn() if callable(lay_fn) else None
            if lay is not None and callable(getattr(lay, "activate", None)):
                try:
                    lay.activate()
                except (RuntimeError, TypeError, ValueError):
                    _LOGGER.debug("StudioChrome._reveal_drill_table: layout.activate skipped")
            parent_fn = getattr(node, "parentWidget", None)
            node = parent_fn() if callable(parent_fn) else None

        app_cls = getattr(self._qt, "QApplication", None)
        proc = getattr(app_cls, "processEvents", None) if app_cls is not None else None
        if callable(proc):
            try:
                proc()
            except (RuntimeError, TypeError, ValueError):
                _LOGGER.debug("StudioChrome._reveal_drill_table: processEvents skipped")

        scroll_areas: List[Any] = []
        parent_fn = getattr(table, "parentWidget", None)
        node = parent_fn() if callable(parent_fn) else None
        seen_s = set()
        for _ in range(64):
            if node is None or id(node) in seen_s:
                break
            seen_s.add(id(node))
            if callable(getattr(node, "ensureWidgetVisible", None)) and _is_visible(node):
                scroll_areas.append(node)
            parent_fn = getattr(node, "parentWidget", None)
            node = parent_fn() if callable(parent_fn) else None
        if not scroll_areas:
            chairside = getattr(self.shell, "chairside", None)
            fallback = getattr(chairside, "scroll", None) if chairside is not None else None
            if fallback is not None:
                scroll_areas.append(fallback)

        qpoint_cls = getattr(self._qt, "QPoint", None)
        for scroll in scroll_areas:
            widget_fn = getattr(scroll, "widget", None)
            inner_w = widget_fn() if callable(widget_fn) else None
            lay_fn = getattr(inner_w, "layout", None) if inner_w is not None else None
            inner_lay = lay_fn() if callable(lay_fn) else None
            if inner_lay is not None and callable(getattr(inner_lay, "activate", None)):
                try:
                    inner_lay.activate()
                except (RuntimeError, TypeError, ValueError):
                    _LOGGER.debug("StudioChrome._reveal_drill_table: inner layout.activate skipped")
            if callable(getattr(scroll, "ensureWidgetVisible", None)):
                try:
                    scroll.ensureWidgetVisible(table, 0, 12)
                except TypeError:
                    scroll.ensureWidgetVisible(table)
            map_fn = getattr(table, "mapTo", None)
            vbar_fn = getattr(scroll, "verticalScrollBar", None)
            vbar = vbar_fn() if callable(vbar_fn) else None
            if inner_w is not None and qpoint_cls is not None and callable(map_fn) and vbar is not None:
                try:
                    pos = map_fn(inner_w, qpoint_cls(0, 0))
                    tbl_h = _sb_int(table, "height", -1)
                    vp_fn = getattr(scroll, "viewport", None)
                    vp = vp_fn() if callable(vp_fn) else None
                    vp_h = _sb_int(vp, "height", 0) if vp is not None else 0
                    if pos is not None and tbl_h >= 0 and vp_h > 0 and callable(getattr(vbar, "setValue", None)):
                        top_y = _sb_int(pos, "y", 0)
                        bottom_y = top_y + tbl_h + 12
                        cur_v = _sb_int(vbar, "value", 0)
                        if tbl_h + 24 > vp_h:
                            want_v = max(0, top_y - 12)
                        else:
                            want_v = cur_v
                            if bottom_y - vp_h > want_v:
                                want_v = bottom_y - vp_h
                            if top_y - 12 < want_v:
                                want_v = max(0, top_y - 12)
                        lo_v = _sb_int(vbar, "minimum", 0)
                        hi_v = _sb_int(vbar, "maximum", want_v)
                        if hi_v >= lo_v:
                            want_v = max(lo_v, min(want_v, hi_v))
                        vbar.setValue(want_v)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    _LOGGER.debug("StudioChrome._reveal_drill_table: table rect scroll skipped")

    def _schedule_drill_table_reveal(self) -> None:
        self._reveal_drill_table()
        qtimer = getattr(self._qt, "QTimer", None)
        single_shot = getattr(qtimer, "singleShot", None) if qtimer is not None else None
        if callable(single_shot):
            for delay_ms in (0, 150):
                try:
                    single_shot(delay_ms, self._reveal_drill_table)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    _LOGGER.debug("StudioChrome._schedule_drill_table_reveal skipped (%sms)", delay_ms)

    def open_drill_protocol(self) -> bool:
        """1-click Bảng khoan routed through MainShell / ChairsidePanel without mutating ReviewGraph."""
        if self._disposed:
            return False
        if self.active_app_id != "implant":
            self.select_app("implant")
        open_fn = getattr(self.shell, "open_drill_protocol", None)
        if callable(open_fn):
            ok = bool(open_fn())
            self.sync()
            if ok:
                self._schedule_drill_table_reveal()
            return ok
        chairside = getattr(self.shell, "chairside", None)
        chair_fn = getattr(chairside, "open_drill_protocol", None)
        if callable(chair_fn):
            ok = bool(chair_fn())
            self.sync()
            if ok:
                self._schedule_drill_table_reveal()
            return ok
        set_status = getattr(self.shell, "_set_status", None)
        if callable(set_status):
            set_status("Chưa mở ca: hãy mở ca mẫu hoặc ca phòng khám trước khi xem Bảng khoan.")
        self.sync()
        return False

    def export_pdf(self) -> Any:
        """1-click Xuất PDF routed through MainShell._on_export_pdf with CS-2 fail-closed guard."""
        if self._disposed:
            return None
        session = getattr(self.shell, "session", None)
        pdf_state = compute_pdf_action_state(
            session,
            actor=self._actor_id(),
            drilling_sequence_provider=self._drilling_sequence_provider(),
        )
        if not pdf_state.enabled:
            set_status = getattr(self.shell, "_set_status", None)
            if callable(set_status):
                set_status(f"BLOCKED: {pdf_state.block_reason_vi}")
            self.sync()
            return None
        export_fn = getattr(self.shell, "_on_export_pdf", None)
        if not callable(export_fn):
            set_status = getattr(self.shell, "_set_status", None)
            if callable(set_status):
                set_status("BLOCKED: Không tìm thấy cổng xuất PDF của MainShell.")
            self.sync()
            return None
        result = export_fn()
        self.sync()
        return result

    def sync(self) -> ChromeState:
        session = getattr(self.shell, "session", None)
        state = compute_chrome_state(
            session,
            advanced=self._advanced_checked(),
            layout_key=self.active_layout_key,
            brand=self.brand,
            active_app=self.active_app_id,
            show_ortho_card=self._show_ortho_card,
            actor=self._actor_id(),
            drilling_sequence_provider=self._drilling_sequence_provider(),
        )
        if not self._disposed:
            if hasattr(self.window, "setWindowTitle"):
                self.window.setWindowTitle(state.window_title)
            self.topbar.apply_state(state)
            combo = getattr(self.shell, "_demo_case_combo", None)
            if combo is not None and hasattr(combo, "findData"):
                self.welcome.set_sample_availability(
                    combo.findData("real_lower") >= 0,
                    combo.findData("real_upper") >= 0,
                )
            self.welcome.apply_state(state)
            self.ortho_card.apply_state(state)
            self.footer.apply_state(state)
            self._sync_qc_dashboard(session)
        return state

    def _sync_qc_dashboard(self, session: Any) -> None:
        from .case_qc_dashboard import build_case_qc_dashboard_state, collect_live_case_qc_inputs

        case_changed = self._record_qc_case_token(session)
        audit_active = self._is_audit_tab_active()
        if case_changed or audit_active:
            self._show_qc_drawer = False
            if self.qc_drawer is not None:
                self.qc_drawer.widget.setVisible(False)
            self.topbar.apply_qc_badge("QC: CHƯA ĐỦ DỮ LIỆU (0/7) · ESTIMATED", checked=False)
        if case_changed and self.qc_drawer is not None:
            try:
                self.qc_drawer.apply_state(build_case_qc_dashboard_state(None))
            except Exception as reset_exc:  # noqa: BLE001 - fail-closed clear must never break chrome refresh
                _LOGGER.debug("StudioChrome._sync_qc_dashboard reset skipped (%s)", type(reset_exc).__name__)
        try:
            inputs = collect_live_case_qc_inputs(self.shell)
            qc_state = build_case_qc_dashboard_state(session, **inputs)
            badge_text = build_studio_qc_badge_text(qc_state)
            self.topbar.apply_qc_badge(badge_text, checked=self._show_qc_drawer)
            if self.qc_drawer is not None:
                self.qc_drawer.apply_state(qc_state)
                self.qc_drawer.widget.setVisible(self._show_qc_drawer)
        except Exception as exc:  # noqa: BLE001 - read-only QC sync must never break chrome refresh
            _LOGGER.debug("StudioChrome._sync_qc_dashboard skipped (%s)", type(exc).__name__)

    def dispose(self) -> None:
        self._disposed = True
        self._show_qc_drawer = False
        self._last_qc_case_token = None
        self._last_qc_bundle_ref = None
        if self.qc_drawer is not None:
            self.qc_drawer.dispose()
            self.qc_drawer.widget.setVisible(False)
        shortcuts = list(self._shortcuts) + list(self._extra_shortcuts)
        self._shortcuts.clear()
        self._extra_shortcuts.clear()
        for sc, cb, _key_seq in shortcuts:
            if hasattr(sc, "setEnabled"):
                try:
                    sc.setEnabled(False)
                except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                    _LOGGER.debug("StudioChrome.dispose: setEnabled(False) skipped (%s)", type(exc).__name__)
            activated = getattr(sc, "activated", None)
            disconnect_sc = getattr(activated, "disconnect", None)
            if callable(disconnect_sc):
                try:
                    disconnect_sc(cb)
                except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                    _LOGGER.debug("StudioChrome.dispose: disconnect shortcut skipped (%s)", type(exc).__name__)
            if hasattr(sc, "setParent"):
                try:
                    sc.setParent(None)
                except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                    _LOGGER.debug("StudioChrome.dispose: setParent(None) skipped (%s)", type(exc).__name__)
            if hasattr(sc, "deleteLater"):
                try:
                    sc.deleteLater()
                except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                    _LOGGER.debug("StudioChrome.dispose: deleteLater skipped (%s)", type(exc).__name__)
        remove_listener = getattr(self.shell, "remove_refresh_listener", None)
        if callable(remove_listener):
            remove_listener(self._sync_cb)
        tabs = self._tabs_connected
        self._tabs_connected = None
        if tabs is not None and hasattr(tabs, "currentChanged"):
            disconnect_tabs = getattr(tabs.currentChanged, "disconnect", None)
            if callable(disconnect_tabs):
                try:
                    disconnect_tabs(self._tabs_changed_cb)
                except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                    _LOGGER.debug("StudioChrome.dispose: disconnect _tabs.currentChanged skipped (%s)", type(exc).__name__)
        btn = self._advanced_btn_connected
        self._advanced_btn_connected = None
        if btn is not None and hasattr(btn, "toggled"):
            disconnect = getattr(btn.toggled, "disconnect", None)
            if callable(disconnect):
                try:
                    disconnect(self._advanced_toggled_cb)
                except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                    _LOGGER.debug("StudioChrome.dispose: disconnect advanced.toggled skipped (%s)", type(exc).__name__)


__all__ = [
    "ALL_STUDIO_SHORTCUTS",
    "ChromeState",
    "LayoutPreset",
    "PdfActionState",
    "STUDIO_DARK_PALETTE",
    "STUDIO_DARK_QSS",
    "STUDIO_LAYOUT_PRESETS",
    "STUDIO_SESSION_SHORTCUTS",
    "STUDIO_SHORTCUTS",
    "StudioChrome",
    "StudioFooter",
    "StudioOrthoCard",
    "StudioShortcutSpec",
    "StudioTopBar",
    "StudioWelcomeBanner",
    "apply_slicer_layout",
    "build_studio_qss",
    "compute_chrome_state",
    "compute_pdf_action_state",
    "dispatch_shortcut",
    "format_case_clinician_label",
    "format_case_status",
    "format_hud_status",
    "format_mode_button_text",
    "format_shortcut_hud_hint",
    "is_slicer_module_installed",
    "normalize_shortcut_sequence",
    "resolve_layout_preset",
    "resolve_shortcut",
    "should_show_welcome",
    "try_select_slicer_module",
]


def build_studio_qc_badge_text(state: Any) -> str:
    """Return a compact, PHI-safe TopBar/HUD QC readiness badge string for ``CaseQcDashboardState``."""
    from .case_qc_dashboard import CaseQcDashboardState

    CaseQcDashboardState.validate(state)
    passed = len(state.passed_domains)
    total = len(state.cards)
    status_vi = {
        "PASS": "ĐẠT NHÁP",
        "FAIL": "KHÔNG ĐẠT",
        "UNKNOWN": "CHƯA ĐỦ DỮ LIỆU",
        "BLOCKED": "ĐANG KHÓA",
    }[state.overall_status]
    return f"QC: {status_vi} ({passed}/{total}) · {state.evidence_tier}"


__all__.append("build_studio_qc_badge_text")
