"""Qt controls for the maxillary sinus ROI preview and RBH check."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import logging
import math
import os
from pathlib import Path
from collections.abc import Mapping
import sys
import time
from typing import Any, Callable
import unicodedata

import numpy as np

from ivn.ai_anatomy_extractors import (
    PROTOCOL_CRESTAL_SINUS_LIFT,
    PROTOCOL_LATERAL_WINDOW_SINUS_LIFT,
    PROTOCOL_NO_SINUS_OVERLYING,
    PROTOCOL_NO_SUBANTRAL_BONE,
    PROTOCOL_STANDARD_IMPLANT,
    AnatomyExtractionError,
    SinusFloorRBHProfile,
    extract_sinus_floor_rbh_profile,
)
from ivn.bone_graft_reduction_sim import (
    ALLOWED_DOME_PROFILES,
    DEFAULT_PROSTHETIC_SPACE_MM,
    BoneGraftReductionError,
    BoneReductionSimResult,
    SinusGraftDomeResult,
    SocketJumpingGapResult,
    estimate_sinus_graft_dome_volume,
    estimate_socket_jumping_gap_volume,
    simulate_bone_reduction_plane,
)
from ivn.frames import FrameError
from ivn.geom.grid import GeometryError, LabelMap, assert_affine_matches
from ivn.graft_region import GraftRegionError
from ivn.review import ReviewGraph as _REVIEW_GRAPH_CLS
from ivn.sinus import SinusError
from ivn.sinus_lift import SinusLiftPlanSpec

from ..logic import lateral_sinus_window_step, sinus_step

_LOGGER = logging.getLogger(__name__)
_SINUS_POLL_MS = 80
_BUSY_SINUS_TEXT = "Đang tính xoang hàm… (đang phân đoạn ROI và đo RBH)"
_STALE_SINUS_TEXT = "Đầu vào đã thay đổi — vui lòng chạy lại phân đoạn xoang."

SINUS_POINT_TEXT_SCALE: float = 1.65
SINUS_POINT_LABELS_VI: dict[str, str] = {
    "seed": unicodedata.normalize("NFC", "ImplantVN • Hạt giống xoang"),
    "site": unicodedata.normalize("NFC", "ImplantVN • Điểm mào xương"),
    "direction": unicodedata.normalize("NFC", "ImplantVN • Hướng ghép sống hàm"),
    "window_center": unicodedata.normalize("NFC", "ImplantVN • Tâm cửa sổ xoang bên"),
}
SINUS_POINT_LABELS_ASCII: dict[str, str] = {
    "seed": "ImplantVN - Hat giong xoang",
    "site": "ImplantVN - Diem mao xuong",
    "direction": "ImplantVN - Huong ghep song ham",
    "window_center": "ImplantVN - Tam cua so xoang ben",
}
SINUS_CONTROL_POINT_LABELS_VI: dict[str, str] = {
    "seed": unicodedata.normalize("NFC", "Xoang"),
    "site": unicodedata.normalize("NFC", "Mào"),
    "direction": unicodedata.normalize("NFC", "Hướng"),
    "window_center": unicodedata.normalize("NFC", "Cửa sổ"),
}
SINUS_CONTROL_POINT_LABELS_ASCII: dict[str, str] = {
    "seed": "Xoang",
    "site": "Mao",
    "direction": "Huong",
    "window_center": "Cua so",
}
_VTK_VIET_SENTINELS: tuple[str, ...] = tuple(
    dict.fromkeys(
        ("\u0110", "\u0111", "\u01a1", "\u01b0", "\u1ec3", "\u1ea1", "\u1ed1", "\u2022")
        + tuple(ch for label in SINUS_POINT_LABELS_VI.values() for ch in label if ord(ch) > 127)
    )
)
_FONT_VERIFY_CACHE: dict[tuple[str, int, int], bool] = {}


@dataclass(frozen=True)
class _ImplantSnapshot:
    """Immutable snapshot of implant pose passed to background sinus worker thread."""

    platform_lps: Any
    axis_lps: Any
    diameter_mm: Any
    length_mm: Any


def _snapshot_vec3(value: Any) -> Any:
    if value is None or isinstance(value, (bool, np.bool_, str, bytes)):
        return value
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    if isinstance(value, (tuple, list)):
        return tuple(value)
    return value


def _implant_pose_key(implant: Any) -> Any:
    if implant is None:
        return None
    return (
        tuple(implant.platform_lps),
        tuple(implant.axis_lps),
        implant.diameter_mm,
        implant.length_mm,
    )


def _snapshot_implant(implant: Any) -> _ImplantSnapshot | None:
    if implant is None:
        return None
    return _ImplantSnapshot(
        platform_lps=_snapshot_vec3(getattr(implant, "platform_lps", None)),
        axis_lps=_snapshot_vec3(getattr(implant, "axis_lps", None)),
        diameter_mm=getattr(implant, "diameter_mm", None),
        length_mm=getattr(implant, "length_mm", None),
    )


def _compute_sinus_job(job: dict[str, Any]) -> sinus_step.SinusStepResult:
    """Pure-Python/NumPy worker entry point for sinus segmentation and RBH (zero MRML/Qt)."""
    return sinus_step.run_sinus_step(
        job["volume"],
        seed_lps=job["seed"],
        preset=job["preset"],
        site_lps=job["site"],
        implant=job["implant"],
        lift_spec=job["lift_spec"],
    )


_SINUS_DRAFT_PASS_STYLE = "background-color: #115e59; color: #f0fdfa; border-left: 4px solid #2dd4bf; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_SINUS_FAIL_STYLE = "background-color: #7f1d1d; color: #fef2f2; border-left: 4px solid #f87171; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_SINUS_UNKNOWN_STYLE = "background-color: #78350f; color: #fffbeb; border-left: 4px solid #f59e0b; padding: 6px 8px; border-radius: 3px; font-weight: 600;"


def _sinus_qc_pill_style(status_or_text: str) -> str:
    s = str(status_or_text or "").upper()
    if not s.strip():
        return ""
    if "FAIL" in s or "BLOCKED" in s or "NON_MAXILLA" in s:
        return _SINUS_FAIL_STYLE
    if "UNKNOWN" in s or "MISSING" in s or "INVALID" in s or "UNAVAILABLE" in s:
        return _SINUS_UNKNOWN_STYLE
    if "PASS" in s:
        return _SINUS_DRAFT_PASS_STYLE
    return _SINUS_UNKNOWN_STYLE


def _candidate_vietnamese_font_paths() -> list[Path]:
    """Return portable OS candidate TrueType fonts with Vietnamese glyph coverage."""
    if sys.platform == "darwin":
        return [
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
            Path("/Library/Fonts/Arial Unicode.ttf"),
            Path("/System/Library/Fonts/Supplemental/Tahoma.ttf"),
        ]
    if sys.platform == "win32":
        windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
        if not windir:
            return []
        fonts_dir = Path(windir) / "Fonts"
        return [
            fonts_dir / "arial.ttf",
            fonts_dir / "segoeui.ttf",
            fonts_dir / "tahoma.ttf",
        ]
    return [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/dejavu/DejaVuSans.ttf"),
    ]


def _font_supports_vietnamese(font_path: Path, vtk_mod: Any) -> bool:
    """Check whether VTK FreeType can rasterize Vietnamese sentinel glyphs from ``font_path``."""
    try:
        st = font_path.stat()
    except OSError:
        return False
    if not font_path.is_file():
        return False
    cache_key = (str(font_path), int(st.st_size), int(st.st_mtime_ns))
    cached = _FONT_VERIFY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    font_file_enum = getattr(vtk_mod, "VTK_FONT_FILE", None)
    tp_cls = getattr(vtk_mod, "vtkTextProperty", None)
    ft_cls = getattr(vtk_mod, "vtkFreeTypeTools", None)
    img_cls = getattr(vtk_mod, "vtkImageData", None)
    if font_file_enum is None or tp_cls is None or ft_cls is None or img_cls is None:
        _FONT_VERIFY_CACHE[cache_key] = False
        return False
    try:
        ft = ft_cls.GetInstance()
        if ft is None:
            _FONT_VERIFY_CACHE[cache_key] = False
            return False
        tp = tp_cls()
        tp.SetFontFamily(font_file_enum)
        tp.SetFontFile(str(font_path))
        tp.SetFontSize(24)
        tp.SetColor(1.0, 1.0, 1.0)
        for ch in _VTK_VIET_SENTINELS:
            img = img_cls()
            dims = [0, 0]
            ok = ft.RenderString(tp, ch, 72, img, dims)
            if not ok or dims[0] <= 0 or dims[1] <= 0:
                _FONT_VERIFY_CACHE[cache_key] = False
                return False
            pt_data = img.GetPointData()
            scalars = pt_data.GetScalars() if pt_data is not None else None
            if scalars is None or scalars.GetNumberOfTuples() <= 0:
                _FONT_VERIFY_CACHE[cache_key] = False
                return False
            n_comp = int(scalars.GetNumberOfComponents())
            if float(scalars.GetRange(max(0, n_comp - 1))[1]) <= 0.0:
                _FONT_VERIFY_CACHE[cache_key] = False
                return False
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Font verification failed for %s (%s)", font_path, type(exc).__name__)
        _FONT_VERIFY_CACHE[cache_key] = False
        return False
    _FONT_VERIFY_CACHE[cache_key] = True
    return True


def find_vtk_vietnamese_font(candidates: tuple[Path | str, ...] | None = None) -> str | None:
    """Locate a verified Unicode TrueType font usable by VTK FreeType for Vietnamese labels."""
    try:
        import vtk  # type: ignore
    except ImportError:
        return None
    paths = [Path(p) for p in candidates] if candidates is not None else _candidate_vietnamese_font_paths()
    for path in paths:
        if _font_supports_vietnamese(path, vtk):
            return str(path)
    return None


def apply_vtk_vietnamese_font(display_node: Any, font_path: str | None = None) -> bool:
    """Configure ``vtkMRMLMarkupsDisplayNode`` text property with a Vietnamese-capable TTF font."""
    if display_node is None:
        return False
    get_tp = getattr(display_node, "GetTextProperty", None)
    if not callable(get_tp):
        return False
    tp = get_tp()
    if tp is None:
        return False
    try:
        import vtk  # type: ignore
    except ImportError:
        return False
    vtk_font_file = getattr(vtk, "VTK_FONT_FILE", None)
    set_family = getattr(tp, "SetFontFamily", None)
    set_file = getattr(tp, "SetFontFile", None)
    if vtk_font_file is None or not callable(set_family) or not callable(set_file):
        return False
    if font_path is not None:
        target = Path(font_path)
        if not _font_supports_vietnamese(target, vtk):
            return False
        resolved = str(target)
    else:
        resolved = find_vtk_vietnamese_font()
        if not resolved:
            return False
    set_family(vtk_font_file)
    set_file(resolved)
    modified = getattr(display_node, "Modified", None)
    if callable(modified):
        modified()
    return True


def _apply_high_contrast_fiducial_text(display_node: Any, *, modify: bool = True) -> None:
    """Style markups fiducial labels with bright white-cyan text + compact pill so they stay legible."""
    if display_node is None:
        return
    set_glyph_scale = getattr(display_node, "SetGlyphScale", None)
    if callable(set_glyph_scale):
        set_glyph_scale(1.5)
    set_opacity = getattr(display_node, "SetOpacity", None)
    if callable(set_opacity):
        set_opacity(1.0)
    set_occ_vis = getattr(display_node, "SetOccludedVisibility", None)
    if callable(set_occ_vis):
        set_occ_vis(True)
    set_occ_op = getattr(display_node, "SetOccludedOpacity", None)
    if callable(set_occ_op):
        set_occ_op(0.90)
    set_sel_col = getattr(display_node, "SetSelectedColor", None)
    if callable(set_sel_col):
        set_sel_col(0.95, 0.98, 1.0)
    get_tp = getattr(display_node, "GetTextProperty", None)
    tp = get_tp() if callable(get_tp) else None
    if tp is not None:
        set_col = getattr(tp, "SetColor", None)
        if callable(set_col):
            set_col(0.95, 0.98, 1.0)
        set_bold = getattr(tp, "SetBold", None)
        if callable(set_bold):
            set_bold(1)
        elif callable(getattr(tp, "BoldOn", None)):
            tp.BoldOn()
        set_shadow = getattr(tp, "SetShadow", None)
        if callable(set_shadow):
            set_shadow(1)
        elif callable(getattr(tp, "ShadowOn", None)):
            tp.ShadowOn()
        set_shadow_off = getattr(tp, "SetShadowOffset", None)
        if callable(set_shadow_off):
            set_shadow_off(2, -2)
        set_bg = getattr(tp, "SetBackgroundColor", None)
        if callable(set_bg):
            set_bg(0.05, 0.09, 0.16)
        set_bg_op = getattr(tp, "SetBackgroundOpacity", None)
        if callable(set_bg_op):
            set_bg_op(0.45)
        set_frame = getattr(tp, "SetFrame", None)
        if callable(set_frame):
            set_frame(1)
        set_frame_col = getattr(tp, "SetFrameColor", None)
        if callable(set_frame_col):
            set_frame_col(0.38, 0.82, 0.98)
        set_frame_w = getattr(tp, "SetFrameWidth", None)
        if callable(set_frame_w):
            set_frame_w(2)
    if modify:
        modified = getattr(display_node, "Modified", None)
        if callable(modified):
            modified()


def ensure_sinus_point_label_and_font(
    node: Any,
    kind: str,
    *,
    font_path: str | None = None,
) -> bool:
    """Apply Vietnamese TTF font to a markups node; fall back to ASCII Vietnamese if unavailable."""
    if node is None:
        return False
    get_dn = getattr(node, "GetDisplayNode", None)
    dn = get_dn() if callable(get_dn) else None
    if dn is None:
        create_dn = getattr(node, "CreateDefaultDisplayNodes", None)
        if callable(create_dn):
            create_dn()
            dn = get_dn() if callable(get_dn) else None
    font_ok = apply_vtk_vietnamese_font(dn, font_path=font_path)
    reset_modified = False
    if not font_ok and dn is not None:
        get_tp = getattr(dn, "GetTextProperty", None)
        tp = get_tp() if callable(get_tp) else None
        vtk_mod = sys.modules.get("vtk")
        vtk_font_file = getattr(vtk_mod, "VTK_FONT_FILE", None) if vtk_mod is not None else None
        vtk_arial = getattr(vtk_mod, "VTK_ARIAL", None) if vtk_mod is not None else None
        get_family = getattr(tp, "GetFontFamily", None) if tp is not None else None
        set_family = getattr(tp, "SetFontFamily", None) if tp is not None else None
        set_file = getattr(tp, "SetFontFile", None) if tp is not None else None
        if (
            tp is not None
            and vtk_font_file is not None
            and callable(get_family)
            and get_family() == vtk_font_file
        ):
            changed = False
            if callable(set_file):
                set_file("")
                changed = True
            if vtk_arial is not None and callable(set_family):
                set_family(vtk_arial)
                changed = True
            modified = getattr(dn, "Modified", None)
            if changed and callable(modified):
                modified()
                reset_modified = True
    if dn is not None:
        set_text_scale = getattr(dn, "SetTextScale", None)
        if callable(set_text_scale):
            set_text_scale(SINUS_POINT_TEXT_SCALE)
        _apply_high_contrast_fiducial_text(dn, modify=not (font_ok or reset_modified))
    vi_base = SINUS_POINT_LABELS_VI[kind]
    ascii_base = SINUS_POINT_LABELS_ASCII[kind]
    target_base = vi_base if font_ok else ascii_base
    alt_base = ascii_base if font_ok else vi_base
    set_name = getattr(node, "SetName", None)
    get_name = getattr(node, "GetName", None)
    if callable(set_name):
        current_name = get_name() if callable(get_name) else None
        if current_name != target_base:
            set_name(target_base)
    get_count = getattr(node, "GetNumberOfControlPoints", None)
    get_label = getattr(node, "GetNthControlPointLabel", None)
    set_label = getattr(node, "SetNthControlPointLabel", None)
    if callable(get_count) and callable(get_label) and callable(set_label):
        try:
            count = int(get_count())
        except (TypeError, ValueError):
            count = 0
        for idx in range(max(0, count)):
            cur = get_label(idx)
            if isinstance(cur, str):
                cur_nfc = unicodedata.normalize("NFC", cur)
                if cur_nfc.startswith(alt_base):
                    set_label(idx, target_base + cur_nfc[len(alt_base):])
    return font_ok


def shorten_sinus_control_point_labels(
    node: Any,
    kind: str,
    *,
    font_ok: bool | None = None,
) -> bool:
    """Shorten on-slice/3D fiducial labels (e.g. ``Xoang-1``, ``Mào-1``) without altering node names."""
    if node is None or kind not in SINUS_CONTROL_POINT_LABELS_VI:
        return False
    get_dn = getattr(node, "GetDisplayNode", None)
    dn = get_dn() if callable(get_dn) else None
    if dn is not None:
        set_text_scale = getattr(dn, "SetTextScale", None)
        if callable(set_text_scale):
            set_text_scale(SINUS_POINT_TEXT_SCALE)
        _apply_high_contrast_fiducial_text(dn)
    if font_ok is None:
        get_name = getattr(node, "GetName", None)
        cur_name = get_name() if callable(get_name) else ""
        if isinstance(cur_name, str) and cur_name == SINUS_POINT_LABELS_ASCII[kind]:
            use_vi = False
        elif dn is not None:
            vtk_mod = sys.modules.get("vtk")
            vtk_font_file = getattr(vtk_mod, "VTK_FONT_FILE", None) if vtk_mod is not None else None
            get_tp = getattr(dn, "GetTextProperty", None)
            tp = get_tp() if callable(get_tp) else None
            get_family = getattr(tp, "GetFontFamily", None) if tp is not None else None
            if vtk_font_file is not None and callable(get_family):
                use_vi = get_family() == vtk_font_file
            else:
                use_vi = True
        else:
            use_vi = True
    else:
        use_vi = bool(font_ok)
    short_base = SINUS_CONTROL_POINT_LABELS_VI[kind] if use_vi else SINUS_CONTROL_POINT_LABELS_ASCII[kind]
    set_fmt = getattr(node, "SetControlPointLabelFormat", None)
    if callable(set_fmt):
        set_fmt(f"{short_base}-%d")
    get_count = getattr(node, "GetNumberOfControlPoints", None)
    get_label = getattr(node, "GetNthControlPointLabel", None)
    set_label = getattr(node, "SetNthControlPointLabel", None)
    if not (callable(get_count) and callable(get_label) and callable(set_label)):
        return False
    try:
        count = int(get_count())
    except (TypeError, ValueError):
        count = 0
    prefixes = (
        SINUS_POINT_LABELS_VI[kind],
        SINUS_POINT_LABELS_ASCII[kind],
        SINUS_CONTROL_POINT_LABELS_ASCII[kind] if use_vi else SINUS_CONTROL_POINT_LABELS_VI[kind],
    )
    changed = False
    for idx in range(max(0, count)):
        cur = get_label(idx)
        cur_nfc = unicodedata.normalize("NFC", cur) if isinstance(cur, str) else ""
        target = None
        for prefix in prefixes:
            if cur_nfc.startswith(prefix):
                suffix = cur_nfc[len(prefix):]
                target = short_base + (suffix if suffix else f"-{idx + 1}")
                break
        if target is None and not cur_nfc:
            target = f"{short_base}-{idx + 1}"
        if target is not None and target != cur:
            set_label(idx, target)
            changed = True
    return changed


def create_sinus_point_node(kind: str, *, font_path: str | None = None) -> Any:
    """Create a sinus markups fiducial node with verified Vietnamese VTK font or ASCII fallback."""
    node = sinus_step.create_point_node(SINUS_POINT_LABELS_VI[kind])
    ensure_sinus_point_label_and_font(node, kind, font_path=font_path)
    return node


_AI_SINUS_RBH_BTN_TEXT = "AI đo sàn xoang & chiều cao xương RBH (Nháp)"
_AI_GRAFT_SIM_BTN_TEXT = "Mô phỏng ghép xương xoang / hạ mào xương"
_AI_DRAFT_HEADER = "BẢN NHÁP AI (draft_ai / ESTIMATED) · Cần bác sĩ xác nhận · CHƯA duyệt CS-2."
_DOME_PROFILE_KEYS: tuple[str, ...] = ("ellipsoid", "paraboloid", "cylinder")
_DOME_PROFILE_LABELS: tuple[str, ...] = (
    "Elipxoit (ellipsoid)",
    "Parabol (paraboloid)",
    "Trụ (cylinder)",
)
_RBH_PROTOCOL_BADGES: dict[str, str] = {
    PROTOCOL_STANDARD_IMPLANT: "[CHUẨN · Standard ≥8 mm]",
    PROTOCOL_CRESTAL_SINUS_LIFT: "[NÂNG QUA MÀO · Crestal 4–8 mm]",
    PROTOCOL_LATERAL_WINDOW_SINUS_LIFT: "[CỬA SỔ BÊN · Lateral <4 mm]",
    PROTOCOL_NO_SINUS_OVERLYING: "[KHÔNG CÓ XOANG PHÍA TRÊN]",
    PROTOCOL_NO_SUBANTRAL_BONE: "[KHÔNG CÓ XƯƠNG DƯỚI XOANG · UNKNOWN]",
}


def _sanitize_status(text: str) -> str:
    from .chairside_panel import _sanitize_ui_status_text

    return _sanitize_ui_status_text(text)


def _qt_current_index(combo: Any) -> int:
    if combo is None:
        return -1
    raw = getattr(combo, "currentIndex", -1)
    val = raw() if callable(raw) else raw
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        return -1
    return int(val)


def _qt_wrap_safe_button(qt: Any, button: Any, tooltip: str) -> None:
    set_tip = getattr(button, "setToolTip", None)
    if callable(set_tip):
        set_tip(tooltip)
    set_min_w = getattr(button, "setMinimumWidth", None)
    if callable(set_min_w):
        set_min_w(0)
    sp_cls = getattr(qt, "QSizePolicy", None)
    ignored = getattr(sp_cls, "Ignored", None) if sp_cls is not None else None
    fixed = getattr(sp_cls, "Fixed", None) if sp_cls is not None else None
    set_sp = getattr(button, "setSizePolicy", None)
    if ignored is not None and fixed is not None and callable(set_sp):
        set_sp(ignored, fixed)


def _qt_wrap_safe_combo(qt: Any, combo: Any, tooltip: str = "") -> None:
    if tooltip:
        set_tip = getattr(combo, "setToolTip", None)
        if callable(set_tip):
            set_tip(tooltip)
    set_min_w = getattr(combo, "setMinimumWidth", None)
    if callable(set_min_w):
        set_min_w(0)
    sp_cls = getattr(qt, "QSizePolicy", None)
    ignored = getattr(sp_cls, "Ignored", None) if sp_cls is not None else None
    fixed = getattr(sp_cls, "Fixed", None) if sp_cls is not None else None
    set_sp = getattr(combo, "setSizePolicy", None)
    if ignored is not None and fixed is not None and callable(set_sp):
        set_sp(ignored, fixed)
    adj_cls = getattr(type(combo), "AdjustToMinimumContentsLengthWithIcon", None)
    if adj_cls is None:
        cb_cls = getattr(qt, "QComboBox", None)
        adj_cls = getattr(cb_cls, "AdjustToMinimumContentsLengthWithIcon", None) if cb_cls is not None else None
    set_adj = getattr(combo, "setSizeAdjustPolicy", None)
    if adj_cls is not None and callable(set_adj):
        set_adj(adj_cls)


def _qt_wrap_form_rows(qt: Any, form_layout: Any) -> None:
    wrap_cls = getattr(qt, "QFormLayout", None)
    wrap_all = getattr(wrap_cls, "WrapAllRows", None) if wrap_cls is not None else None
    set_policy = getattr(form_layout, "setRowWrapPolicy", None)
    if wrap_all is not None and callable(set_policy):
        set_policy(wrap_all)
    if hasattr(form_layout, "setContentsMargins") and callable(form_layout.setContentsMargins):
        form_layout.setContentsMargins(8, 10, 8, 10)
    if hasattr(form_layout, "setVerticalSpacing") and callable(form_layout.setVerticalSpacing):
        form_layout.setVerticalSpacing(6)
    if hasattr(form_layout, "setHorizontalSpacing") and callable(form_layout.setHorizontalSpacing):
        form_layout.setHorizontalSpacing(6)


def _qt_wrap_safe_label(qt: Any, label: Any) -> None:
    """Keep wrapped Vietnamese QLabels unclipped vertically inside narrow QFormLayouts."""
    if label is None:
        return
    if hasattr(label, "setWordWrap") and callable(label.setWordWrap):
        label.setWordWrap(True)
    sp_cls = getattr(qt, "QSizePolicy", None)
    if sp_cls is not None and hasattr(label, "setSizePolicy") and callable(label.setSizePolicy):
        h_pol = getattr(sp_cls, "Ignored", None)
        v_pol = getattr(sp_cls, "Minimum", getattr(sp_cls, "Preferred", None))
        if h_pol is not None and v_pol is not None:
            label.setSizePolicy(h_pol, v_pol)
    if hasattr(label, "setMinimumHeight") and callable(label.setMinimumHeight):
        label.setMinimumHeight(0)


def _qt_int_prop(obj: Any, name: str, default: int = 0) -> int:
    attr = getattr(obj, name, default)
    try:
        return int(attr() if callable(attr) else attr)
    except (TypeError, ValueError):
        return int(default)


def _qt_is_visible(widget: Any) -> bool:
    vis = getattr(widget, "visible", None)
    if vis is None:
        vis_fn = getattr(widget, "isVisible", None)
        return bool(vis_fn()) if callable(vis_fn) else True
    return bool(vis() if callable(vis) else vis)


def _reveal_in_ancestor_scroll_areas(
    qt_mod: Any,
    target: Any,
    *,
    extra_bottom_px: int = 16,
    guard: Callable[[], bool] | None = None,
) -> None:
    if target is None or qt_mod is None:
        return

    def _reveal() -> None:
        if guard is not None and not guard():
            return
        if not _qt_is_visible(target):
            return
        node = target
        seen_lay: set[int] = set()
        for _ in range(16):
            if node is None or id(node) in seen_lay:
                break
            seen_lay.add(id(node))
            if callable(getattr(node, "updateGeometry", None)):
                try:
                    node.updateGeometry()
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("SinusPanel: updateGeometry skipped (%s)", type(exc).__name__)
            lay_fn = getattr(node, "layout", None)
            lay = lay_fn() if callable(lay_fn) else None
            if lay is not None and callable(getattr(lay, "activate", None)):
                try:
                    lay.activate()
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("SinusPanel: layout.activate skipped (%s)", type(exc).__name__)
            parent_fn = getattr(node, "parentWidget", None)
            node = parent_fn() if callable(parent_fn) else None

        scroll_areas: list[Any] = []
        parent_fn = getattr(target, "parentWidget", None)
        node = parent_fn() if callable(parent_fn) else None
        seen_s: set[int] = set()
        for _ in range(64):
            if node is None or id(node) in seen_s:
                break
            seen_s.add(id(node))
            if callable(getattr(node, "ensureWidgetVisible", None)) and _qt_is_visible(node):
                scroll_areas.append(node)
            parent_fn = getattr(node, "parentWidget", None)
            node = parent_fn() if callable(parent_fn) else None

        qpoint_cls = getattr(qt_mod, "QPoint", None)
        for scroller in scroll_areas:
            widget_fn = getattr(scroller, "widget", None)
            inner_w = widget_fn() if callable(widget_fn) else None
            lay_fn = getattr(inner_w, "layout", None) if inner_w is not None else None
            inner_lay = lay_fn() if callable(lay_fn) else None
            if inner_lay is not None and callable(getattr(inner_lay, "activate", None)):
                try:
                    inner_lay.activate()
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("SinusPanel: inner layout.activate skipped (%s)", type(exc).__name__)
            try:
                scroller.ensureWidgetVisible(target, 0, extra_bottom_px)
            except TypeError:
                scroller.ensureWidgetVisible(target)
            map_fn = getattr(target, "mapTo", None)
            vbar_fn = getattr(scroller, "verticalScrollBar", None)
            vbar = vbar_fn() if callable(vbar_fn) else None
            if inner_w is not None and qpoint_cls is not None and callable(map_fn) and vbar is not None:
                try:
                    pos = map_fn(inner_w, qpoint_cls(0, 0))
                    tgt_h = max(
                        _qt_int_prop(target, "height", -1),
                        _qt_int_prop(target, "minimumHeight", 0),
                    )
                    vp_fn = getattr(scroller, "viewport", None)
                    vp = vp_fn() if callable(vp_fn) else None
                    vp_h = _qt_int_prop(vp, "height", 0) if vp is not None else 0
                    if pos is not None and tgt_h >= 0 and vp_h > 0 and callable(getattr(vbar, "setValue", None)):
                        top_y = _qt_int_prop(pos, "y", 0)
                        bottom_y = top_y + tgt_h + extra_bottom_px
                        cur_v = _qt_int_prop(vbar, "value", 0)
                        if tgt_h + 2 * extra_bottom_px > vp_h:
                            want_v = max(0, top_y - extra_bottom_px)
                        else:
                            want_v = cur_v
                            if bottom_y - vp_h > want_v:
                                want_v = bottom_y - vp_h
                            if top_y - extra_bottom_px < want_v:
                                want_v = max(0, top_y - extra_bottom_px)
                        lo_v = _qt_int_prop(vbar, "minimum", 0)
                        hi_v = _qt_int_prop(vbar, "maximum", want_v)
                        if hi_v >= lo_v:
                            want_v = max(lo_v, min(want_v, hi_v))
                        vbar.setValue(want_v)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("SinusPanel: scroll reveal skipped (%s)", type(exc).__name__)

    _reveal()
    qtimer = getattr(qt_mod, "QTimer", None)
    single_shot = getattr(qtimer, "singleShot", None) if qtimer is not None else None
    if callable(single_shot):
        single_shot(0, _reveal)


def _qt_set_wrapped_status_text(label: Any, text: str) -> None:
    """Update a wrapped status QLabel and reserve vertical height when non-empty."""
    if label is None or not hasattr(label, "setText"):
        return
    clean = str(text or "")
    label.setText(clean)
    if hasattr(label, "setWordWrap") and callable(label.setWordWrap):
        label.setWordWrap(True)
    if hasattr(label, "setMinimumHeight") and callable(label.setMinimumHeight):
        if clean.strip():
            # Conservative estimate for narrow ~340px inner sidebar width so text never slices.
            est_lines = 0
            for para in clean.splitlines() or [""]:
                est_lines += max(1, (len(para) + 39) // 40)
            label.setMinimumHeight(max(48, est_lines * 20 + 12))
        else:
            label.setMinimumHeight(0)
    if hasattr(label, "updateGeometry") and callable(label.updateGeometry):
        label.updateGeometry()


def _make_collapsible_section(qt: Any, title_qt: str, title_ctk: str | None = None, *, collapsed: bool = True) -> Any:
    ctk_cls = None
    try:
        import ctk  # type: ignore
    except ImportError:
        ctk = None
    if ctk is not None:
        ctk_cls = getattr(ctk, "ctkCollapsibleButton", None)
    if ctk_cls is not None:
        box = ctk_cls()
        box.text = title_qt if title_ctk is None else title_ctk
        _set_section_collapsed(box, collapsed)
        return box
    return qt.QGroupBox(title_qt)


def _set_section_collapsed(box: Any, value: bool) -> None:
    if box is None:
        return
    flag = bool(value)
    if hasattr(box, "collapsed"):
        try:
            box.collapsed = flag
            return
        except (AttributeError, TypeError) as exc:
            _LOGGER.debug("SinusPanel: set section collapsed property skipped (%s)", type(exc).__name__)
    setter = getattr(box, "setCollapsed", None)
    if callable(setter):
        setter(flag)


def _qt_set_label_text(label: Any, text: str) -> None:
    if label is not None and hasattr(label, "setText"):
        label.setText(text)


def _qt_set_enabled(widget: Any, flag: bool) -> None:
    if widget is not None and hasattr(widget, "setEnabled"):
        widget.setEnabled(bool(flag))


def _qt_set_visible(widget: Any, flag: bool) -> None:
    if widget is not None and hasattr(widget, "setVisible"):
        widget.setVisible(bool(flag))


def _real_scalar(value: Any, label: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{label}: không hợp lệ.")
    if np.iscomplexobj(value):
        raise ValueError(f"{label}: không chấp nhận số phức.")
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or (out == 0.0 and not allow_zero):
        op = "≥ 0" if allow_zero else "> 0"
        raise ValueError(f"{label}: phải hữu hạn và {op}.")
    return out


def _point_vec3(values: Any, label: str) -> np.ndarray:
    if values is None or sinus_step._has_bool_elements(values) or np.iscomplexobj(values):
        raise ValueError(f"{label}: tọa độ không hợp lệ.")
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: không chuyển được sang mảng số.") from exc
    if raw.dtype == np.dtype(bool) or raw.dtype.kind not in "iuf" or np.iscomplexobj(raw):
        raise ValueError(f"{label}: chỉ chấp nhận tọa độ số thực.")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label}: cần 3 tọa độ hữu hạn.")
    return arr


def _is_real_affine_like(affine: Any) -> bool:
    if affine is None:
        return False
    arr = np.asarray(affine)
    if arr.dtype == np.dtype(bool) or arr.dtype.kind not in "iuf" or np.iscomplexobj(arr):
        return False
    return True


def _unit_vec3(values: Any, label: str) -> np.ndarray:
    arr = _point_vec3(values, label)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-9:
        raise ValueError(f"{label}: vector suy biến.")
    return arr / norm


def _mask_bool_copy(label_map: LabelMap, label: str) -> np.ndarray:
    raw = label_map.data
    if not isinstance(raw, np.ndarray) or raw.ndim != 3:
        raise ValueError(f"{label}: cần mặt nạ 3D [k, j, i].")
    if np.iscomplexobj(raw) or raw.dtype.kind not in "biu":
        raise ValueError(f"{label}: chỉ chấp nhận mặt nạ nhị phân hoặc số nguyên.")
    if raw.dtype.kind == "i" and bool(np.any(raw < 0)):
        raise ValueError(f"{label}: mặt nạ chứa nhãn âm không hợp lệ.")
    if raw.dtype == np.dtype(bool):
        return np.array(raw, dtype=bool, copy=True)
    return np.array(raw > 0, dtype=bool, copy=True)


def _mask_from_bundle(bundle: Any, keys: tuple[str, ...]) -> LabelMap | None:
    if bundle is None:
        return None
    masks = getattr(bundle, "masks", None)
    if not isinstance(masks, Mapping):
        return None
    for key in keys:
        raw = masks.get(key)
        if raw is None:
            continue
        if isinstance(raw, LabelMap):
            return raw
        data = getattr(raw, "data", None)
        affine = getattr(raw, "affine_ijk_to_lps", None)
        if isinstance(data, np.ndarray) and _is_real_affine_like(affine):
            return LabelMap(data, affine)
        vol_aff = getattr(bundle, "volume_affine_lps", None)
        if isinstance(raw, np.ndarray) and _is_real_affine_like(vol_aff):
            return LabelMap(raw, vol_aff)
    return None


class SinusPanel:
    _sinus_executor: Any = None
    _sinus_future: Any = None
    _sinus_timer: Any = None
    _sinus_job: Any = None
    _sinus_gen: int = 0
    _sinus_busy: bool = False
    _sinus_cancel_button: Any = None
    last_lateral_window_qc: Any = None
    last_lateral_window_diagnostics: dict[str, Any] | None = None
    lateral_window_qc_error: str | None = None
    _lateral_window_qc_preset_path: Any = None
    _window_status: Any = None
    _get_review_graph: Callable[[], Any] | None = None
    _get_pathway: Callable[[], Any] | None = None
    _window_box: Any = None
    _window_center_button: Any = None
    _window_width: Any = None
    _window_height: Any = None
    _window_corner_radius: Any = None
    _window_wall_thickness: Any = None
    _window_run_button: Any = None
    _window_fields: tuple[Any, ...] = ()
    last_ai_sinus_rbh_profile: SinusFloorRBHProfile | None = None
    ai_sinus_rbh_error: str | None = None
    last_sinus_graft_dome: SinusGraftDomeResult | None = None
    last_socket_jumping_gap: SocketJumpingGapResult | None = None
    last_bone_reduction_sim: BoneReductionSimResult | None = None
    bone_graft_sim_error: str | None = None
    _get_sinus_mask: Callable[[], LabelMap | None] | None = None
    _get_socket_mask: Callable[[], LabelMap | None] | None = None
    _ai_sinus_box: Any = None
    _ai_sinus_rbh_button: Any = None
    _ai_sinus_rbh_status: Any = None
    _ai_graft_box: Any = None
    _ai_graft_elevation: Any = None
    _ai_graft_radius: Any = None
    _ai_graft_profile: Any = None
    _ai_socket_apex_diam: Any = None
    _ai_reduction_depth: Any = None
    _ai_prosthetic_space: Any = None
    _ai_graft_sim_button: Any = None
    _ai_graft_sim_status: Any = None
    _ai_graft_fields: tuple[Any, ...] = ()

    def __init__(
        self,
        get_volume_node: Callable[[], Any],
        get_implant: Callable[[], Any] | None = None,
        *,
        preset_path: Path = sinus_step.DEFAULT_PRESET,
        get_bone: Callable[[], LabelMap | None] | None = None,
        is_active: Callable[[], bool] | None = None,
    ) -> None:
        import qt
        import slicer

        self._get_volume = get_volume_node
        self._get_implant = get_implant
        self._get_bone = get_bone
        self._is_active = is_active or (lambda: True)
        self._active = False
        self._disposed = False
        self._preset = sinus_step.load_sinus_preset(preset_path)
        self._volume = None
        self._implant_key = None
        self._points = {}
        self._observers = []
        self._close_observer = None
        self._preview = None
        self._lift_preview = self._graft_preview = None
        self.graft_result: sinus_step.RidgeGraft | None = None
        self._scene = slicer.mrmlScene
        self.result: sinus_step.SinusStepResult | None = None
        # Wave20: last clinician-run sinus air mask + the seed/volume it was computed from. Survives
        # implant-pose changes and leaving Step 3 (the air mask is pose-independent) so Step 7/8/9
        # safety gates keep measuring the sinus; cleared on volume/scene change and dispose.
        self._accepted_sinus: tuple[LabelMap, tuple[float, float, float], Any] | None = None
        # Wave20 R2 (P2-1): an accepted segmentation went stale (failed re-run / CBCT modified in place) ->
        # (reason, volume): the provider raises for that volume until a successful re-run (fail closed).
        self._sinus_stale: tuple[str, Any] | None = None
        # Wave20 R2 (P1): shell callback that live-syncs an open Step 7 editor (``sync_clinician_sinus``).
        self._on_sinus_change: Callable[[], Any] | None = None

        self.widget = qt.QGroupBox("Vùng xoang hàm và chiều cao xương (RBH)")
        form = qt.QFormLayout(self.widget)
        voxel_note = qt.QLabel(f"{self._preset.preset_source} • {self._preset.note_vi}")
        voxel_note.setWordWrap(True)
        form.addRow(voxel_note)
        self._seed_button = qt.QPushButton("Đặt hạt giống trong khoang khí")
        self._seed_button.clicked.connect(lambda _checked=False: self._place_point("seed"))
        form.addRow(self._seed_button)
        self._site_button = qt.QPushButton("Đặt điểm mào xương (đo về phía hạt giống)")
        self._site_button.clicked.connect(lambda _checked=False: self._place_point("site"))
        form.addRow(self._site_button)
        roi_box = qt.QWidget()
        roi_layout = qt.QHBoxLayout(roi_box)
        roi_layout.setContentsMargins(0, 0, 0, 0)
        self._roi = []
        for initial in self._preset.roi_size_mm:
            field = qt.QLineEdit(f"{initial:g}")
            roi_layout.addWidget(field)
            self._roi.append(field)
        form.addRow("Hộp ROI X × Y × Z (mm)", roi_box)

        self._air = qt.QLineEdit(f"{self._preset.air_threshold:g}")
        self._bone = qt.QLineEdit(f"{self._preset.bone_threshold:g}")
        self._budget = qt.QLineEdit(f"{self._preset.error_budget_mm:g}")
        form.addRow("Ngưỡng khí (giá trị xám ≤)", self._air)
        form.addRow("Ngưỡng xương (giá trị xám ≥)", self._bone)
        form.addRow("Sai số RBH (mm)", self._budget)

        self._run = qt.QPushButton("Phân đoạn xoang và đo RBH")
        self._run.clicked.connect(lambda _checked=False: self.run())
        form.addRow(self._run)
        self._sinus_cancel_button = qt.QPushButton("Hủy phân đoạn xoang")
        _qt_set_visible(self._sinus_cancel_button, False)
        _qt_set_enabled(self._sinus_cancel_button, False)
        self._sinus_cancel_button.clicked.connect(lambda _checked=False: self.cancel_sinus())
        form.addRow(self._sinus_cancel_button)

        self._ai_sinus_box = _make_collapsible_section(
            qt,
            "AI sàn xoang & RBH (Nháp)",
            "AI sàn xoang && RBH (Nháp)",
            collapsed=True,
        )
        ai_sinus_form = qt.QFormLayout(self._ai_sinus_box)
        _qt_wrap_form_rows(qt, ai_sinus_form)
        ai_sinus_note = qt.QLabel(
            "Đo RBH xuyên xương hàm trên tới sàn xương xoang theo trục +k của ảnh (draft_ai / ESTIMATED). "
            "Cần bác sĩ xác nhận trên CBCT."
        )
        ai_sinus_note.setWordWrap(True)
        ai_sinus_form.addRow(ai_sinus_note)
        self._ai_sinus_rbh_button = qt.QPushButton(_AI_SINUS_RBH_BTN_TEXT)
        _qt_wrap_safe_button(qt, self._ai_sinus_rbh_button, _AI_SINUS_RBH_BTN_TEXT)
        self._ai_sinus_rbh_button.clicked.connect(lambda _checked=False: self.run_ai_sinus_rbh())
        ai_sinus_form.addRow(self._ai_sinus_rbh_button)
        self._ai_sinus_rbh_status = qt.QLabel("")
        self._ai_sinus_rbh_status.setTextFormat(qt.Qt.PlainText)
        self._ai_sinus_rbh_status.setWordWrap(True)
        ai_sinus_form.addRow(self._ai_sinus_rbh_status)
        form.addRow(self._ai_sinus_box)

        self._ai_graft_box = _make_collapsible_section(
            qt,
            "Mô phỏng ghép xương xoang / hạ mào xương (Nháp)",
            collapsed=True,
        )
        ai_graft_form = qt.QFormLayout(self._ai_graft_box)
        _qt_wrap_form_rows(qt, ai_graft_form)
        ai_graft_note = qt.QLabel(
            "Ước lượng thể tích ghép vòm xoang, jumping-gap ổ nhổ và mặt cắt hạ mào xương "
            "(guideline_default · ESTIMATED, không thay thế phê duyệt lâm sàng)."
        )
        ai_graft_note.setWordWrap(True)
        ai_graft_form.addRow(ai_graft_note)
        self._ai_graft_elevation = qt.QLineEdit()
        self._ai_graft_radius = qt.QLineEdit()
        self._ai_graft_profile = qt.QComboBox()
        self._ai_graft_profile.addItems(list(_DOME_PROFILE_LABELS))
        _qt_wrap_safe_combo(qt, self._ai_graft_profile, "Chọn dạng vòm ghép xoang")
        self._ai_socket_apex_diam = qt.QLineEdit()
        self._ai_reduction_depth = qt.QLineEdit()
        self._ai_prosthetic_space = qt.QLineEdit()
        ai_graft_form.addRow("Độ nâng xoang (mm)", self._ai_graft_elevation)
        ai_graft_form.addRow("Bán kính vòm ghép (mm)", self._ai_graft_radius)
        ai_graft_form.addRow("Dạng vòm ghép", self._ai_graft_profile)
        ai_graft_form.addRow("Đường kính chóp (mm, tùy chọn)", self._ai_socket_apex_diam)
        ai_graft_form.addRow("Sâu hạ mào xương (mm, tùy chọn)", self._ai_reduction_depth)
        ai_graft_form.addRow(
            f"Khoảng phục hình (mm, trống={DEFAULT_PROSTHETIC_SPACE_MM:g})",
            self._ai_prosthetic_space,
        )
        self._ai_graft_sim_button = qt.QPushButton(_AI_GRAFT_SIM_BTN_TEXT)
        _qt_wrap_safe_button(qt, self._ai_graft_sim_button, _AI_GRAFT_SIM_BTN_TEXT)
        self._ai_graft_sim_button.clicked.connect(lambda _checked=False: self.run_bone_graft_reduction_sim())
        ai_graft_form.addRow(self._ai_graft_sim_button)
        self._ai_graft_sim_status = qt.QLabel("")
        self._ai_graft_sim_status.setTextFormat(qt.Qt.PlainText)
        self._ai_graft_sim_status.setWordWrap(True)
        ai_graft_form.addRow(self._ai_graft_sim_status)
        form.addRow(self._ai_graft_box)
        title = "Mô phỏng nâng màng xoang & vùng ghép xương · NHÁP"
        ctk_cls = None
        try:
            import ctk
        except ImportError:  # standalone Qt
            ctk = None
        if ctk is not None:
            ctk_cls = getattr(ctk, "ctkCollapsibleButton", None)
        if ctk_cls is None:
            self._draft = qt.QGroupBox(title)
            self._set_draft_collapsed(True)
        else:
            self._draft = ctk_cls()
            self._draft.text = title
            self._draft.collapsed = True
            self._draft.toggled.connect(self._toggle_draft)
        form.addRow(self._draft)
        draft_form = qt.QFormLayout(self._draft)
        _qt_wrap_form_rows(qt, draft_form)
        hint = qt.QLabel("Cần vị trí implant. Chỉ ước lượng hình học, cần bác sĩ xác nhận.")
        _qt_wrap_safe_label(qt, hint)
        draft_form.addRow(hint)
        self._lift = qt.QGroupBox("Nâng xoang theo trục implant")
        lift_form = qt.QFormLayout(self._lift)
        _qt_wrap_form_rows(qt, lift_form)
        self._lift_height = qt.QLineEdit()
        self._lift_radius = qt.QLineEdit()
        self._membrane = qt.QLineEdit()
        self._approach = qt.QComboBox()
        self._approach.addItems(["Chọn đường tiếp cận", "Qua mào xương", "Cửa sổ bên"])
        lift_form.addRow("Chiều cao nâng (mm)", self._lift_height)
        lift_form.addRow("Bán kính vòm (mm)", self._lift_radius)
        lift_form.addRow("Dày màng tại đỉnh (mm)", self._membrane)
        membrane_note = qt.QLabel("Hai vòm cùng đáy. Phần dành cho màng giảm dần từ đỉnh về 0 ở mép.")
        _qt_wrap_safe_label(qt, membrane_note)
        lift_form.addRow(membrane_note)
        lift_form.addRow("Đường tiếp cận", self._approach)
        ridge_note = qt.QLabel(
            "Khảo sát vỏ mào và ổ nhổ răng (nghiên cứu). Nhập hai mốc GV từ cùng ảnh CBCT "
            "và lùi từ platform dọc trục tới ngoài xương. Để trống cả ba ô nếu chưa khảo sát."
        )
        _qt_wrap_safe_label(qt, ridge_note)
        lift_form.addRow(ridge_note)
        self._coronal_offset = qt.QLineEdit()
        self._air_gv = qt.QLineEdit()
        self._cancellous_gv = qt.QLineEdit()
        lift_form.addRow("Lùi về phía thân răng (mm)", self._coronal_offset)
        lift_form.addRow("GV khí", self._air_gv)
        lift_form.addRow("GV xương xốp", self._cancellous_gv)
        self._simulate = qt.QPushButton("Đo lại RBH và xem vòm nâng")
        self._simulate.clicked.connect(lambda _checked=False: self.run(simulate=True))
        lift_form.addRow(self._simulate)
        draft_form.addRow(self._lift)

        self._graft = qt.QGroupBox("Ghép sống hàm quanh trụ")
        graft_form = qt.QFormLayout(self._graft)
        _qt_wrap_form_rows(qt, graft_form)
        note = qt.QLabel("Chấm bên cần ghép để chọn hướng giữa cung. Vùng ghép từ platform về phía "
                         "chóp, ngoài thân trụ và trừ xương hiện có. Kéo mốc rồi xem lại để đổi hướng.")
        _qt_wrap_safe_label(qt, note)
        graft_form.addRow(note)
        self._direction_button = qt.QPushButton("Đặt mốc hướng ghép")
        self._direction_button.clicked.connect(lambda _checked=False: self._place_point("direction"))
        graft_form.addRow(self._direction_button)
        self._graft_height = qt.QLineEdit()
        self._graft_thickness = qt.QLineEdit()
        self._graft_angle = qt.QLineEdit()
        for field, ph in (
            (self._graft_height, "VD: 5.0 (mm)"),
            (self._graft_thickness, "VD: 2.0 (mm)"),
            (self._graft_angle, "VD: 30 (°)"),
        ):
            if callable(getattr(field, "setMinimumHeight", None)):
                field.setMinimumHeight(26)
            if callable(getattr(field, "setPlaceholderText", None)):
                field.setPlaceholderText(ph)
        graft_form.addRow("Chiều cao (mm)", self._graft_height)
        graft_form.addRow("Dày ngoài trụ (mm)", self._graft_thickness)
        graft_form.addRow("Góc mở (°)", self._graft_angle)
        self._graft_button = qt.QPushButton("Xem vùng ghép sống hàm")
        self._graft_button.clicked.connect(lambda _checked=False: self.run_graft())
        graft_form.addRow(self._graft_button)
        draft_form.addRow(self._graft)

        self._window_box = qt.QGroupBox("QC cửa sổ mở xoang bên (Caldwell-Luc · NHÁP)")
        sp_cls = getattr(qt, "QSizePolicy", None)
        if sp_cls is not None and hasattr(self._window_box, "setSizePolicy"):
            h_pol = getattr(sp_cls, "Ignored", getattr(sp_cls, "Preferred", None))
            v_pol = getattr(sp_cls, "Minimum", getattr(sp_cls, "Preferred", None))
            if h_pol is not None and v_pol is not None:
                self._window_box.setSizePolicy(h_pol, v_pol)
        window_form = qt.QFormLayout(self._window_box)
        _qt_wrap_form_rows(qt, window_form)
        window_note = qt.QLabel(
            "Chỉ ước lượng hình học (ESTIMATED · bản nháp chưa duyệt). Bề dày thành xương ngoài do bác sĩ đo trực tiếp. "
            "Chưa đánh giá mạch máu PSAA và vách ngăn hoặc chân răng. "
            "Hướng trên lấy theo trục implant nên implant đặt nghiêng sẽ làm nghiêng khung tham chiếu cửa sổ."
        )
        _qt_wrap_safe_label(qt, window_note)
        window_form.addRow(window_note)
        self._window_center_button = qt.QPushButton("Đặt tâm cửa sổ bên")
        _qt_wrap_safe_button(qt, self._window_center_button, "Đặt tâm cửa sổ bên")
        self._window_center_button.clicked.connect(lambda _checked=False: self._place_point("window_center"))
        window_form.addRow(self._window_center_button)
        self._window_width = qt.QLineEdit()
        self._window_height = qt.QLineEdit()
        self._window_corner_radius = qt.QLineEdit()
        self._window_wall_thickness = qt.QLineEdit()
        window_form.addRow("Chiều rộng cửa sổ (mm)", self._window_width)
        window_form.addRow("Chiều cao cửa sổ (mm)", self._window_height)
        window_form.addRow("Bán kính bo góc (mm)", self._window_corner_radius)
        window_form.addRow("Bề dày thành xương ngoài (mm)", self._window_wall_thickness)
        self._window_run_button = qt.QPushButton("Kiểm tra QC cửa sổ bên")
        _qt_wrap_safe_button(qt, self._window_run_button, "Kiểm tra QC cửa sổ bên")
        self._window_run_button.clicked.connect(lambda _checked=False: self.run_lateral_window_qc())
        window_form.addRow(self._window_run_button)
        self._window_status = qt.QLabel("")
        self._window_status.setTextFormat(qt.Qt.PlainText)
        _qt_wrap_safe_label(qt, self._window_status)
        window_form.addRow(self._window_status)
        draft_form.addRow(self._window_box)

        self._clear_button = qt.QPushButton("Xóa xem trước")
        self._clear_button.clicked.connect(self._invalidate)
        draft_form.addRow(self._clear_button)

        self._status = qt.QLabel()
        self._status.setTextFormat(qt.Qt.PlainText)
        self._status.setWordWrap(True)
        form.addRow(self._status)
        self._case_fields = (self._lift_height, self._lift_radius, self._membrane, self._coronal_offset,
                             self._air_gv, self._cancellous_gv, self._graft_height, self._graft_thickness,
                             self._graft_angle)
        for field in (*self._roi, self._air, self._bone, self._budget, *self._case_fields):
            field.textChanged.connect(self._invalidate)
        self._window_fields = (
            self._window_width,
            self._window_height,
            self._window_corner_radius,
            self._window_wall_thickness,
        )
        for field in self._window_fields:
            field.textChanged.connect(self._clear_lateral_window_qc)
        self._ai_graft_fields = (
            self._ai_graft_elevation,
            self._ai_graft_radius,
            self._ai_socket_apex_diam,
            self._ai_reduction_depth,
            self._ai_prosthetic_space,
        )
        for field in self._ai_graft_fields:
            field.textChanged.connect(self._clear_bone_graft_sim)
        self._ai_graft_profile.currentIndexChanged.connect(self._clear_bone_graft_sim)
        self._approach.currentIndexChanged.connect(self._invalidate)
        self.refresh()

    def _implant(self) -> Any:
        return self._get_implant() if self._get_implant is not None else None

    def _toggle_draft(self, *_args: Any) -> None:
        active = self._active is True
        draft_nodes = []
        for kind in ("direction", "window_center"):
            node = self._points.get(kind)
            if node is not None and node.GetScene() is not None:
                draft_nodes.append(node)
        if not active:
            for node in draft_nodes:
                node.SetDisplayVisibility(False)
                self._stop_placement(node)
            return
        self._invalidate()
        show_draft = not self._draft_collapsed()
        for node in draft_nodes:
            node.SetDisplayVisibility(show_draft)
            if not show_draft:
                self._stop_placement(node)

    def _draft_collapsed(self) -> bool:
        # Standalone QGroupBox has no `collapsed`: treat it as collapsed (drafts hidden).
        return bool(getattr(self._draft, "collapsed", True))

    def _set_draft_collapsed(self, value: bool) -> None:
        try:
            self._draft.collapsed = value
        except AttributeError as exc:
            _LOGGER.debug("SinusPanel: set draft collapsed skipped (%s)", type(exc).__name__)

    @staticmethod
    def _stop_placement(node: Any) -> None:
        import slicer

        logic = slicer.app.applicationLogic()
        if logic.GetSelectionNode().GetActivePlaceNodeID() == node.GetID():
            logic.GetInteractionNode().SwitchToViewTransformMode()

    def _clear_lateral_window_qc(self, *_args: Any, text: str = "") -> None:
        self.last_lateral_window_qc = None
        self.last_lateral_window_diagnostics = None
        self.lateral_window_qc_error = None
        status_label = getattr(self, "_window_status", None)
        _qt_set_wrapped_status_text(status_label, text)
        if status_label is not None and callable(getattr(status_label, "setToolTip", None)):
            status_label.setToolTip("")
        if status_label is not None and callable(getattr(status_label, "setStyleSheet", None)):
            status_label.setStyleSheet(_sinus_qc_pill_style(text) if text.strip() else "")

    def _clear_ai_sinus_rbh(self, *_args: Any, text: str = "") -> None:
        self.last_ai_sinus_rbh_profile = None
        self.ai_sinus_rbh_error = None
        _qt_set_label_text(getattr(self, "_ai_sinus_rbh_status", None), _sanitize_status(text) if text else "")

    def _clear_bone_graft_sim(self, *_args: Any, text: str = "") -> None:
        self.last_sinus_graft_dome = None
        self.last_socket_jumping_gap = None
        self.last_bone_reduction_sim = None
        self.bone_graft_sim_error = None
        _qt_set_label_text(getattr(self, "_ai_graft_sim_status", None), _sanitize_status(text) if text else "")

    @property
    def sinus_busy(self) -> bool:
        """True while background sinus segmentation and RBH computation is running."""
        return bool(getattr(self, "_sinus_busy", False)) or getattr(self, "_sinus_future", None) is not None

    def _ensure_sinus_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_sinus_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ivn-sinus")
            self._sinus_executor = executor
        return executor

    def _can_run_sinus_async(self) -> bool:
        qt_mod = sys.modules.get("qt")
        return qt_mod is not None and callable(getattr(qt_mod, "QTimer", None))

    def _start_sinus_timer(self) -> None:
        qt_mod = sys.modules.get("qt")
        if qt_mod is None or not callable(getattr(qt_mod, "QTimer", None)):
            return
        timer = getattr(self, "_sinus_timer", None)
        if timer is None:
            parent = getattr(self, "widget", None)
            timer = qt_mod.QTimer(parent) if parent is not None else qt_mod.QTimer()
            timer.setInterval(_SINUS_POLL_MS)
            timer.timeout.connect(self._poll_sinus)
            self._sinus_timer = timer
        timer.start()

    def _sync_run_controls(self) -> None:
        active = getattr(self, "_active", False) is True and not getattr(self, "_disposed", False)
        busy = self.sinus_busy
        implant = self._implant() if active and callable(getattr(self, "_get_implant", None)) else None
        _qt_set_enabled(getattr(self, "_run", None), active and not busy)
        _qt_set_enabled(getattr(self, "_simulate", None), active and not busy)
        _qt_set_enabled(getattr(self, "_lift", None), active and implant is not None and not busy)
        cancel_btn = getattr(self, "_sinus_cancel_button", None)
        _qt_set_visible(cancel_btn, busy)
        _qt_set_enabled(cancel_btn, busy)

    def _invalidate_sinus_job(self, *, re_enable: bool = True) -> bool:
        was_busy = bool(getattr(self, "_sinus_busy", False)) or getattr(self, "_sinus_future", None) is not None
        self._sinus_gen = int(getattr(self, "_sinus_gen", 0)) + 1
        fut = getattr(self, "_sinus_future", None)
        self._sinus_future = None
        self._sinus_job = None
        self._sinus_busy = False
        timer = getattr(self, "_sinus_timer", None)
        if timer is not None and callable(getattr(timer, "stop", None)):
            timer.stop()
        if fut is not None:
            try:
                fut.cancel()
            except Exception as exc:  # noqa: BLE001 - best-effort future cancellation
                _LOGGER.debug("SinusPanel._invalidate_sinus_job: cancel skipped (%s)", type(exc).__name__)
        if re_enable:
            self._sync_run_controls()
        else:
            _qt_set_enabled(getattr(self, "_run", None), False)
            _qt_set_enabled(getattr(self, "_simulate", None), False)
            cancel_btn = getattr(self, "_sinus_cancel_button", None)
            _qt_set_visible(cancel_btn, False)
            _qt_set_enabled(cancel_btn, False)
        return was_busy

    def cancel_sinus(self, *_args: Any) -> None:
        """Cancel an in-flight background sinus segmentation job without mutating ReviewGraph."""
        was_busy = self._invalidate_sinus_job()
        if was_busy and not getattr(self, "_disposed", False):
            self._status.setText(f"{sinus_step.UNKNOWN_RBH}\nĐã hủy phân đoạn xoang hàm.")
            self._notify_sinus_change()

    def _invalidate(self, *_args: Any) -> None:
        self._invalidate_sinus_job()
        nodes = self._preview, self._lift_preview, self._graft_preview
        self._preview = self._lift_preview = self._graft_preview = None
        self.result = self.graft_result = None
        for node in nodes:
            sinus_step.remove_draft_node(node)
        self._clear_lateral_window_qc()
        self._clear_ai_sinus_rbh()
        self._clear_bone_graft_sim()
        self._status.setText(sinus_step.UNKNOWN_RBH)
        # Seed moves arrive here through the point observers: let an open Step 7 editor re-read the sinus.
        self._notify_sinus_change()

    def _notify_sinus_change(self) -> None:
        """Wave20 R2 (P1): push the current clinician sinus state into an open Step 7 editor."""
        callback = getattr(self, "_on_sinus_change", None)
        if callable(callback):
            callback()

    def _mark_sinus_stale(self, reason: str) -> None:
        """Drop the cached mask; if one had been accepted, fail closed until a successful re-run."""
        acc = getattr(self, "_accepted_sinus", None)
        self._accepted_sinus = None
        if acc is not None:
            self._sinus_stale = (reason, acc[2])

    def _clear_sinus_cache(self) -> None:
        self._accepted_sinus = None
        self._sinus_stale = None

    def _on_volume_modified(self, *_args: Any) -> None:
        """Wave20 R2 (P2-1): voxels/registration of the SAME volume node changed -> cached mask is stale."""
        self._mark_sinus_stale("Ảnh CBCT đã thay đổi sau khi phân đoạn xoang: chạy lại phân đoạn xoang ở Bước 3.")
        self._invalidate()

    def _detach(self) -> None:
        if self._close_observer is not None:
            self._scene.RemoveObserver(self._close_observer)
            self._close_observer = None
        for obj, tag in self._observers:
            obj.RemoveObserver(tag)
        self._observers.clear()
        for node in self._points.values():
            if node.GetScene() is not None:
                self._stop_placement(node)
        self._active = False

    def _point_handler(self, kind: str) -> Callable[..., Any]:
        return self._clear_lateral_window_qc if kind == "window_center" else self._invalidate

    def _watch_point(
        self,
        node: Any,
        handler: Callable[..., Any] | None = None,
        *,
        kind: str | None = None,
    ) -> None:
        cb = self._invalidate if handler is None else handler

        def _on_point_added(*args: Any, **kwargs: Any) -> Any:
            if not getattr(self, "_shortening_label", False):
                eff_kind = kind
                if eff_kind is None:
                    for k, n in getattr(self, "_points", {}).items():
                        if n is node:
                            eff_kind = k
                            break
                if eff_kind is not None:
                    self._shortening_label = True
                    try:
                        shorten_sinus_control_point_labels(node, eff_kind)
                    finally:
                        self._shortening_label = False
            return cb(*args, **kwargs)

        def _on_point_event(*args: Any, **kwargs: Any) -> Any:
            if getattr(self, "_shortening_label", False):
                return None
            return cb(*args, **kwargs)

        for event in (node.PointAddedEvent, node.PointModifiedEvent, node.PointRemovedEvent,
                      node.TransformModifiedEvent):
            target_cb = _on_point_added if event == node.PointAddedEvent else _on_point_event
            self._observers.append((node, node.AddObserver(event, target_cb)))

    def _reset_fields(self) -> None:
        self._set_draft_collapsed(True)
        _set_section_collapsed(getattr(self, "_ai_sinus_box", None), True)
        _set_section_collapsed(getattr(self, "_ai_graft_box", None), True)
        for field in self._case_fields:
            field.clear()
        for field in getattr(self, "_window_fields", ()):
            if field is not None and hasattr(field, "clear"):
                field.clear()
        for field in getattr(self, "_ai_graft_fields", ()):
            if field is not None and hasattr(field, "clear"):
                field.clear()
        prof_combo = getattr(self, "_ai_graft_profile", None)
        if prof_combo is not None and hasattr(prof_combo, "setCurrentIndex"):
            block = getattr(prof_combo, "blockSignals", None)
            if callable(block):
                block(True)
            try:
                prof_combo.setCurrentIndex(0)
            finally:
                if callable(block):
                    block(False)
        self._clear_lateral_window_qc()
        self._clear_ai_sinus_rbh()
        self._clear_bone_graft_sim()
        self._approach.setCurrentIndex(0)
        preset = self._preset
        defaults = (*preset.roi_size_mm, preset.air_threshold, preset.bone_threshold, preset.error_budget_mm)
        for field, value in zip((*self._roi, self._air, self._bone, self._budget), defaults):
            field.setText(f"{value:g}")

    def clinician_sinus_mask(self) -> LabelMap | None:
        """Provider for ``session.real_inputs[CLINICIAN_SINUS_INPUT]`` (see ``implant_edit``).

        ``None`` = no clinician-run sinus segmentation for the current volume. Raises (-> fail closed
        downstream) when the seed was moved/removed after the segmentation was run.
        """
        if getattr(self, "_disposed", False):
            return None
        live_volume = self._get_volume()
        stale = getattr(self, "_sinus_stale", None)
        if stale is not None and stale[1] is live_volume:
            raise SinusError(stale[0])
        acc = getattr(self, "_accepted_sinus", None)
        if acc is None:
            return None
        mask, seed, volume = acc
        if live_volume is not volume:
            return None
        get_scene = getattr(volume, "GetScene", None)
        if callable(get_scene):
            scene = get_scene()
            own_scene = getattr(self, "_scene", None)
            if scene is None or (own_scene is not None and scene is not own_scene):
                raise SinusError("Ảnh CBCT của phân đoạn xoang không còn trong cảnh: chạy lại phân đoạn xoang.")
        current = sinus_step.point_node_to_lps(self._points.get("seed"))
        if current is None or tuple(float(c) for c in current) != seed:
            raise SinusError("Hạt giống xoang đã đổi sau khi phân đoạn: chạy lại phân đoạn xoang ở Bước 3.")
        # Wave20 R2 (P2-2): never hand out the cached arrays (callers may mutate in place).
        return LabelMap(np.array(mask.data, dtype=bool, copy=True), np.array(mask.affine, dtype=float, copy=True))

    def _on_scene_close(self, *_args: Any) -> None:
        self._clear_sinus_cache()
        self._detach()
        self._points.clear()
        self._volume = self._implant_key = None
        self._invalidate()
        self._clear_lateral_window_qc()
        self._reset_fields()
        self._run.setEnabled(False)
        self._seed_button.setEnabled(False)
        self._site_button.setEnabled(False)
        self._lift.setEnabled(False)
        self._graft.setEnabled(False)
        if self._window_box is not None and hasattr(self._window_box, "setEnabled"):
            self._window_box.setEnabled(False)
        _qt_set_enabled(getattr(self, "_ai_sinus_box", None), False)
        _qt_set_enabled(getattr(self, "_ai_graft_box", None), False)
        if hasattr(self._draft, "setEnabled"):
            self._draft.setEnabled(False)

    def _clear_points(self) -> None:
        for node in self._points.values():
            sinus_step.remove_draft_node(node)
        self._points.clear()

    def refresh(self) -> None:
        """Call on shell case/pose changes to remove previews derived from stale inputs."""
        if self._disposed:
            return
        volume = self._get_volume()
        if volume is not None and volume.GetScene() is None:
            volume = None
        implant = self._implant()
        implant_key = _implant_pose_key(implant)
        volume_changed = volume != self._volume
        active = volume is not None and self._is_active() is True
        if volume_changed or (self._active and not active):
            self._detach()
            self._invalidate()
        if volume_changed:
            self._clear_sinus_cache()
            self._clear_points()
            self._reset_fields()
        elif not active:
            # Keep the seed and crest for workflow gates in subsequent steps.
            for node in self._points.values():
                if node.GetScene() is not None:
                    node.SetDisplayVisibility(False)
        if active and not self._active:
            self._close_observer = self._scene.AddObserver(self._scene.StartCloseEvent, self._on_scene_close)
            for name in ("ImageDataModifiedEvent", "TransformModifiedEvent"):
                event = getattr(volume, name, None)
                if event is not None:
                    self._observers.append((volume, volume.AddObserver(event, self._on_volume_modified)))
            for kind, node in self._points.items():
                if node.GetScene() is not None:
                    self._watch_point(node, handler=self._point_handler(kind), kind=kind)
                    self._shortening_label = True
                    try:
                        shorten_sinus_control_point_labels(node, kind)
                    finally:
                        self._shortening_label = False
                    node.SetDisplayVisibility(
                        kind not in ("direction", "window_center") or not self._draft_collapsed()
                    )
            self._active = True
        elif active:
            for kind, node in self._points.items():
                if node.GetScene() is not None:
                    self._shortening_label = True
                    try:
                        shorten_sinus_control_point_labels(node, kind)
                    finally:
                        self._shortening_label = False
        if volume_changed or implant_key != self._implant_key:
            self._coronal_offset.clear()
            self._invalidate()
        self._volume, self._implant_key = volume, implant_key
        self._seed_button.setEnabled(active)
        self._site_button.setEnabled(active)
        self._graft.setEnabled(active and implant is not None)
        self._sync_run_controls()
        if self._window_box is not None and hasattr(self._window_box, "setEnabled"):
            self._window_box.setEnabled(active and implant is not None)
        _qt_set_enabled(getattr(self, "_ai_sinus_box", None), active)
        _qt_set_enabled(getattr(self, "_ai_graft_box", None), active)
        if hasattr(self._draft, "setEnabled"):
            self._draft.setEnabled(active)
        if volume is None:
            self._status.setText("Nạp ảnh CBCT để chọn vùng xoang.")

    def dispose(self) -> None:
        """Detach scene observers and remove the panel’s own MRML nodes."""
        self._disposed = True
        self._invalidate_sinus_job(re_enable=False)
        executor = getattr(self, "_sinus_executor", None)
        if executor is not None:
            self._sinus_executor = None
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception as exc:  # noqa: BLE001 - teardown must not raise
                _LOGGER.debug("SinusPanel.dispose: executor shutdown skipped (%s)", type(exc).__name__)
        self._clear_sinus_cache()
        self._detach()
        self._clear_points()
        self._invalidate()
        self._clear_lateral_window_qc()
        self._clear_ai_sinus_rbh()
        self._clear_bone_graft_sim()
        self._set_draft_collapsed(True)
        _set_section_collapsed(getattr(self, "_ai_sinus_box", None), True)
        _set_section_collapsed(getattr(self, "_ai_graft_box", None), True)

    def _place_point(self, kind: str) -> None:
        import slicer

        self.refresh()
        if not self._active:
            return
        node = self._points.get(kind)
        if node is None or node.GetScene() is None:
            node = create_sinus_point_node(kind)
            self._watch_point(node, handler=self._point_handler(kind), kind=kind)
            self._points[kind] = node
        else:
            ensure_sinus_point_label_and_font(node, kind)
        self._shortening_label = True
        try:
            shorten_sinus_control_point_labels(node, kind)
        finally:
            self._shortening_label = False
        node.RemoveAllControlPoints()
        if kind == "window_center":
            self._clear_lateral_window_qc()
        else:
            self._invalidate()
        slicer.modules.markups.logic().SetActiveListID(node)
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        interaction.SetPlaceModePersistence(0)
        interaction.SetCurrentInteractionMode(interaction.Place)

    @staticmethod
    def _number(field: Any) -> float:
        try:
            return float(field.text.strip().replace(",", "."))
        except ValueError as exc:
            raise ValueError("Điền giá trị số cho các trường đang dùng.") from exc

    def _draft_lift(self, implant: Any) -> sinus_step.LiftDraft:
        if implant is None:
            raise ValueError("Cần vị trí implant.")
        if self._approach.currentIndex not in (1, 2):
            raise ValueError("Chọn đường tiếp cận để mô phỏng nâng xoang.")
        spec = SinusLiftPlanSpec(
            site_lps=implant.platform_lps,
            axis_lps=implant.axis_lps,
            elevation_height_mm=self._number(self._lift_height),
            lift_radius_mm=self._number(self._lift_radius),
            approach=("", "crestal", "lateral")[self._approach.currentIndex],
        )
        fields = (self._coronal_offset, self._air_gv, self._cancellous_gv)
        present = [bool(field.text.strip()) for field in fields]
        if any(present):
            if not all(present):
                raise ValueError("Cần đủ khoảng lùi, GV khí và GV xương xốp để khảo sát mào xương.")
            spec = sinus_step.with_ridge_probe(
                spec, self._preset.ridge_config, coronal_offset_mm=self._number(self._coronal_offset),
                air_gv=self._number(self._air_gv), cancellous_gv=self._number(self._cancellous_gv),
            )
        return sinus_step.LiftDraft(spec, self._number(self._membrane))

    def _apply_sinus_result(
        self,
        result: Any,
        *,
        seed: tuple[float, float, float],
        site: tuple[float, float, float] | None,
        implant_present: bool,
        simulate: bool,
        volume_node: Any,
    ) -> None:
        self._preview = sinus_step.create_sinus_preview(result)
        if simulate and result.lift is not None and result.lift_graft is not None:
            self._lift_preview = sinus_step.create_graft_preview(result.lift.graft_mask, membrane=True)
            self._graft_preview = sinus_step.create_graft_preview(result.lift_graft.graft_mask)
        self.result = result
        self._accepted_sinus = (
            sinus_step.accepted_sinus_labelmap(result),
            tuple(float(c) for c in seed),
            volume_node,
        )
        self._sinus_stale = None
        self._notify_sinus_change()
        on_applied = getattr(self, "on_result_applied", None)
        if callable(on_applied):
            try:
                on_applied(result)
            except Exception as exc:  # noqa: BLE001 - pure UX camera focus hook must not fail sinus result
                _LOGGER.debug("SinusPanel: on_result_applied skipped (%s)", type(exc).__name__)
        axis = "Đo từ mào xương tới hạt giống" if site is not None else "Đo theo trục implant"
        self._status.setText("\n".join(([axis] if site is not None or implant_present else []) + result.display_lines()))

    def _handle_sinus_error(self, exc: BaseException) -> None:
        # Wave20 R2 (P2-1): a failed re-run must not keep serving the previous run's mask.
        self._mark_sinus_stale("Lần chạy lại phân đoạn xoang gần nhất lỗi: chạy lại thành công ở Bước 3.")
        self._invalidate()
        self._status.setText(_sanitize_status(f"{sinus_step.UNKNOWN_RBH}\nBLOCKED • {exc}"))

    def _sinus_job_is_stale(self, job: dict[str, Any]) -> bool:
        if (
            job["gen"] != int(getattr(self, "_sinus_gen", 0))
            or getattr(self, "_disposed", False)
            or getattr(self, "_active", False) is not True
            or self._get_volume() is not job["volume_node"]
            or self._is_active() is not True
            or self._implant_key != job["implant_key"]
        ):
            return True
        try:
            live_implant = self._implant() if callable(getattr(self, "_get_implant", None)) else None
            live_implant_key = _implant_pose_key(live_implant)
        except (TypeError, ValueError):
            return True
        if live_implant_key != job["implant_key"]:
            return True
        get_scene = getattr(job["volume_node"], "GetScene", None)
        if callable(get_scene) and get_scene() is not getattr(self, "_scene", None):
            return True
        try:
            cur_seed = sinus_step.point_node_to_lps(self._points.get("seed"))
            cur_site = None if job["simulate"] else sinus_step.point_node_to_lps(self._points.get("site"))
        except (SinusError, FrameError, GeometryError, RuntimeError, ValueError):
            return True
        if cur_seed is None or tuple(float(c) for c in cur_seed) != job["seed"]:
            return True
        if cur_site is None:
            return job["site"] is not None
        return job["site"] is None or tuple(float(c) for c in cur_site) != job["site"]

    def _poll_sinus(self) -> None:
        future = getattr(self, "_sinus_future", None)
        job = getattr(self, "_sinus_job", None)
        if future is None or job is None:
            self._sinus_busy = False
            timer = getattr(self, "_sinus_timer", None)
            if timer is not None and callable(getattr(timer, "stop", None)):
                timer.stop()
            self._sync_run_controls()
            return
        if not future.done():
            return
        self._sinus_future = None
        self._sinus_job = None
        self._sinus_busy = False
        timer = getattr(self, "_sinus_timer", None)
        if timer is not None and callable(getattr(timer, "stop", None)):
            timer.stop()
        self._sync_run_controls()
        if self._sinus_job_is_stale(job):
            if not getattr(self, "_disposed", False) and getattr(self, "_active", False) is True:
                self._status.setText(_STALE_SINUS_TEXT)
            return
        try:
            result = future.result()
            self._apply_sinus_result(
                result,
                seed=job["seed"],
                site=job["site"],
                implant_present=bool(job["implant_present"]),
                simulate=bool(job["simulate"]),
                volume_node=job["volume_node"],
            )
        except (SinusError, FrameError, GeometryError, RuntimeError, ValueError, ArithmeticError) as exc:
            self._handle_sinus_error(exc)
        except Exception as exc:  # noqa: BLE001 - UI must never hang busy on unexpected worker failure
            self._handle_sinus_error(RuntimeError(f"{type(exc).__name__}: {exc}"))

    def wait_sinus(self, timeout_s: float = 60.0) -> sinus_step.SinusStepResult | None:
        """Wait for an in-flight background sinus computation while pumping Qt events."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while self.sinus_busy:
            slicer_mod = sys.modules.get("slicer")
            app = getattr(slicer_mod, "app", None) if slicer_mod is not None else None
            if app is not None and callable(getattr(app, "processEvents", None)):
                app.processEvents()
            self._poll_sinus()
            if not self.sinus_busy or time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        return getattr(self, "result", None)

    def run(self, *, simulate: bool = False) -> None:
        self.refresh()
        self._invalidate()
        if not self._active:
            return
        try:
            preset = replace(
                self._preset,
                roi_size_mm=tuple(self._number(field) for field in self._roi),
                air_threshold=self._number(self._air), bone_threshold=self._number(self._bone),
                error_budget_mm=self._number(self._budget),
            )
            seed = sinus_step.point_node_to_lps(self._points.get("seed"))
            if seed is None:
                raise SinusError("Đặt một hạt giống trong khoang khí xoang.")
            seed_tuple = tuple(float(c) for c in seed)
            site = None if simulate else sinus_step.point_node_to_lps(self._points.get("site"))
            site_tuple = None if site is None else tuple(float(c) for c in site)
            implant = self._implant() if site is None else None
            implant_snap = _snapshot_implant(implant)
            lift_spec = self._draft_lift(implant_snap) if simulate else None
            volume = sinus_step.volume_from_mrml(self._volume)
        except (SinusError, FrameError, GeometryError, RuntimeError, ValueError, ArithmeticError) as exc:
            self._handle_sinus_error(exc)
            return

        if not self._can_run_sinus_async():
            try:
                result = sinus_step.run_sinus_step(
                    volume, seed_lps=seed_tuple, preset=preset, site_lps=site_tuple,
                    implant=implant_snap, lift_spec=lift_spec,
                )
                self._apply_sinus_result(
                    result,
                    seed=seed_tuple,
                    site=site_tuple,
                    implant_present=implant_snap is not None,
                    simulate=bool(simulate),
                    volume_node=self._volume,
                )
            except (SinusError, FrameError, GeometryError, RuntimeError, ValueError, ArithmeticError) as exc:
                self._handle_sinus_error(exc)
            return

        self._sinus_gen = int(getattr(self, "_sinus_gen", 0)) + 1
        worker_job = {
            "volume": volume,
            "seed": seed_tuple,
            "preset": preset,
            "site": site_tuple,
            "implant": implant_snap,
            "lift_spec": lift_spec,
        }
        self._sinus_job = {
            "gen": self._sinus_gen,
            "volume_node": self._volume,
            "seed": seed_tuple,
            "site": site_tuple,
            "implant_present": implant_snap is not None,
            "implant_key": self._implant_key,
            "simulate": bool(simulate),
        }
        self._sinus_busy = True
        self._sync_run_controls()
        self._status.setText(_BUSY_SINUS_TEXT)
        try:
            self._sinus_future = self._ensure_sinus_executor().submit(_compute_sinus_job, worker_job)
        except (RuntimeError, OSError) as exc:
            self._invalidate_sinus_job()
            self._handle_sinus_error(exc)
            return
        self._start_sinus_timer()

    def run_graft(self) -> None:
        self.refresh()
        self._invalidate()
        if not self._active:
            return
        try:
            direction = sinus_step.point_node_to_lps(self._points.get("direction"))
            bone = self._get_bone() if self._get_bone else None
            result = sinus_step.plan_ridge_graft(
                sinus_step.volume_from_mrml(self._volume), bone, self._implant(), direction,
                height_mm=self._number(self._graft_height), thickness_mm=self._number(self._graft_thickness),
                angle_deg=self._number(self._graft_angle),
            )
            self._graft_preview = sinus_step.create_graft_preview(result.graft_mask)
            self.graft_result = result
            self._status.setText("\n".join(result.display_lines()))
        except (SinusError, FrameError, GeometryError, GraftRegionError, RuntimeError, ValueError, ArithmeticError) as exc:
            self._invalidate()
            self._status.setText(_sanitize_status(f"Ghép sống hàm BLOCKED • {exc}"))

    @staticmethod
    def _field_text(field: Any) -> str:
        if field is None:
            return ""
        raw = getattr(field, "text", "")
        if callable(raw):
            raw = raw()
        return "" if raw is None else str(raw).strip()

    def _certified_lateral_floor_point(self) -> tuple[float, float, float] | None:
        res = getattr(self, "result", None)
        if res is None or getattr(res, "rbh_status", None) != "CERTIFIED":
            return None
        lift = getattr(res, "lift", None)
        if lift is None:
            return None
        if getattr(lift, "approach", None) != "lateral":
            return None
        if getattr(lift, "rbh_status", None) != "CERTIFIED":
            return None
        pt = getattr(lift, "sinus_floor_lower_bound_point_lps", None)
        if pt is None or sinus_step._has_bool_elements(pt):
            return None
        try:
            arr = np.asarray(pt, dtype=float)
        except (TypeError, ValueError):
            return None
        if arr.shape != (3,) or not bool(np.isfinite(arr).all()):
            return None
        return (float(arr[0]), float(arr[1]), float(arr[2]))

    def _set_lateral_window_qc_error(self, error_code: str) -> None:
        self.last_lateral_window_qc = None
        self.last_lateral_window_diagnostics = None
        self.lateral_window_qc_error = error_code
        text = lateral_sinus_window_step.format_lateral_sinus_window_qc_status(None, error_code=error_code)
        status_label = getattr(self, "_window_status", None)
        display_text = str(text or "").replace("draft_ai", "bản nháp chưa duyệt")
        _qt_set_wrapped_status_text(status_label, display_text)
        if status_label is not None and callable(getattr(status_label, "setToolTip", None)):
            status_label.setToolTip(text)
        if status_label is not None and callable(getattr(status_label, "setStyleSheet", None)):
            status_label.setStyleSheet(_sinus_qc_pill_style(text))
        self._reveal_window_status()

    def _reveal_window_status(self) -> None:
        status_label = getattr(self, "_window_status", None)
        if status_label is None:
            return
        try:
            import qt  # type: ignore
        except ImportError:
            return
        _reveal_in_ancestor_scroll_areas(
            qt,
            status_label,
            extra_bottom_px=16,
            guard=lambda: not bool(getattr(self, "_disposed", False)),
        )

    def run_lateral_window_qc(self) -> None:
        """Evaluate chairside lateral maxillary sinus-lift osteotomy window QC (draft_ai · ESTIMATED)."""
        self.refresh()
        self._clear_lateral_window_qc()
        if not self._active:
            return

        implant = self._implant()
        pathway_getter = getattr(self, "_get_pathway", None)
        pathway = pathway_getter() if callable(pathway_getter) else None
        if implant is None or type(pathway) is not str or pathway != "maxilla":
            self._set_lateral_window_qc_error("NON_MAXILLA_OR_AXIS")
            return

        floor_pt = self._certified_lateral_floor_point()
        if floor_pt is None:
            self._set_lateral_window_qc_error("MISSING_CERTIFIED_FLOOR")
            return

        raw_texts = [
            self._field_text(self._window_width),
            self._field_text(self._window_height),
            self._field_text(self._window_corner_radius),
            self._field_text(self._window_wall_thickness),
        ]
        if any(not txt for txt in raw_texts):
            self._set_lateral_window_qc_error("MISSING_INPUT")
            return

        parsed: list[float] = []
        for idx, txt in enumerate(raw_texts):
            try:
                val = float(txt.replace(",", "."))
            except ValueError:
                self._set_lateral_window_qc_error("INPUT_INVALID")
                return
            if not math.isfinite(val) or val > 1.0e6:
                self._set_lateral_window_qc_error("INPUT_INVALID")
                return
            if idx == 2:
                if val < 0.0 or (val == 0.0 and math.copysign(1.0, val) < 0.0):
                    self._set_lateral_window_qc_error("INPUT_INVALID")
                    return
            elif val <= 0.0:
                self._set_lateral_window_qc_error("INPUT_INVALID")
                return
            parsed.append(0.0 if val == 0.0 else val)

        width_mm, height_mm, corner_radius_mm, wall_thickness_mm = parsed
        if 2.0 * corner_radius_mm > min(width_mm, height_mm):
            self._set_lateral_window_qc_error("INPUT_INVALID")
            return

        window_center = sinus_step.point_node_to_lps(self._points.get("window_center"))
        if window_center is None:
            self._set_lateral_window_qc_error("MISSING_WINDOW_CENTER")
            return

        getter = getattr(self, "_get_review_graph", None)
        rg = getter() if callable(getter) else None
        live_rg = rg if type(rg) is _REVIEW_GRAPH_CLS else None

        try:
            bundle = lateral_sinus_window_step.evaluate_draft_lateral_sinus_window_qc(
                implant,
                pathway=pathway,
                sinus_floor_point_lps=floor_pt,
                window_center_lps=tuple(float(c) for c in window_center),
                width_mm=width_mm,
                height_mm=height_mm,
                corner_radius_mm=corner_radius_mm,
                lateral_wall_thickness_mm=wall_thickness_mm,
                psaa_vessels=(),
                obstacles=(),
                preset_path=self._lateral_window_qc_preset_path,
                review_graph=live_rg,
            )
            status_text = lateral_sinus_window_step.format_lateral_sinus_window_qc_status(bundle)
        except Exception as exc:
            err_msg = str(exc)
            if "NON_SUPERIOR_MAXILLA_AXIS" in err_msg or "MUST_BE_MAXILLA" in err_msg:
                self._set_lateral_window_qc_error("NON_MAXILLA_OR_AXIS")
            else:
                self._set_lateral_window_qc_error("QC_UNAVAILABLE")
            return

        self.last_lateral_window_qc = bundle["qc"]
        self.last_lateral_window_diagnostics = bundle["diagnostics"]
        self.lateral_window_qc_error = None
        status_label = getattr(self, "_window_status", None)
        display_text = str(status_text or "").replace("draft_ai", "bản nháp chưa duyệt")
        _qt_set_wrapped_status_text(status_label, display_text)
        if status_label is not None and callable(getattr(status_label, "setToolTip", None)):
            status_label.setToolTip(status_text)
        if status_label is not None and callable(getattr(status_label, "setStyleSheet", None)):
            st_code = str(bundle["diagnostics"].get("status", "UNKNOWN"))
            status_label.setStyleSheet(_sinus_qc_pill_style(st_code))
        self._reveal_window_status()

    def _current_pathway(self) -> str | None:
        getter = getattr(self, "_get_pathway", None)
        raw = getter() if callable(getter) else None
        return None if raw is None else str(raw)

    def _resolve_sinus_mask_for_ai(self) -> LabelMap | None:
        # Clinician mask takes precedence; if it went stale or moved, fail closed (never fall back to AI).
        clinician_lm = self.clinician_sinus_mask()
        if clinician_lm is not None:
            return clinician_lm
        getter = getattr(self, "_get_sinus_mask", None)
        return getter() if callable(getter) else None

    def _parse_optional_scalar(
        self,
        field: Any,
        label: str,
        *,
        allow_zero: bool = False,
        max_abs: float = 1.0e6,
    ) -> float | None:
        raw = self._field_text(field)
        if not raw:
            return None
        try:
            val = float(raw.replace(",", "."))
        except ValueError as exc:
            raise ValueError(f"{label}: phải là giá trị số hợp lệ.") from exc
        if not math.isfinite(val) or abs(val) > max_abs:
            raise ValueError(f"{label}: giá trị không hữu hạn hoặc vượt giới hạn.")
        if val < 0.0 or (val == 0.0 and not allow_zero):
            op = "≥ 0" if allow_zero else "> 0"
            raise ValueError(f"{label}: phải {op}.")
        return 0.0 if val == 0.0 else val

    def _collect_rbh_stations(self) -> tuple[list[tuple[float, float, float]], list[str]]:
        stations: list[tuple[float, float, float]] = []
        labels: list[str] = []
        site = sinus_step.point_node_to_lps(self._points.get("site"))
        if site is not None:
            stations.append(tuple(float(c) for c in site))
            labels.append("Điểm mào xương")
        implant = self._implant()
        if implant is not None and getattr(implant, "platform_lps", None) is not None:
            plat_vec = np.asarray(implant.platform_lps, dtype=np.float64)
            if (
                sinus_step._has_bool_elements(implant.platform_lps)
                or np.iscomplexobj(plat_vec)
                or plat_vec.shape != (3,)
                or not np.all(np.isfinite(plat_vec))
            ):
                raise ValueError("Platform implant không hợp lệ.")
            plat = (float(plat_vec[0]), float(plat_vec[1]), float(plat_vec[2]))
            if not any(float(np.linalg.norm(np.asarray(plat) - np.asarray(s))) <= 1e-6 for s in stations):
                stations.append(plat)
                labels.append("Platform implant")
        return stations, labels

    def _format_ai_sinus_rbh_status(
        self,
        profile: SinusFloorRBHProfile,
        station_labels: list[str],
    ) -> str:
        min_text = f"{profile.min_rbh_mm:.2f} mm" if profile.min_rbh_mm is not None else "UNKNOWN"
        lines = [
            _AI_DRAFT_HEADER,
            f"Sàn xoang: Phải {profile.right_floor_point_count_total} điểm · "
            f"Trái {profile.left_floor_point_count_total} điểm.",
            f"RBH tối thiểu: {min_text} (đã đo {profile.measured_station_count}/{len(profile.stations)} trạm).",
        ]
        if profile.sinus_fov_truncated:
            faces = ", ".join(profile.sinus_fov_touched_faces) or "FOV"
            lines.append(f"⚠ Chạm biên FOV ({faces}): kiểm tra biên cắt trước khi tin RBH.")
        combined_warnings: list[str] = list(profile.warnings)
        for st in profile.stations:
            label = station_labels[st.station_index] if st.station_index < len(station_labels) else f"Trạm {st.station_index + 1}"
            badge = _RBH_PROTOCOL_BADGES.get(st.protocol_hint, f"[{st.protocol_hint}]")
            rbh_str = f"{st.rbh_mm:.2f} mm" if st.rbh_mm is not None else "UNKNOWN"
            mucosa_str = (
                f" · khe niêm mạc {st.mucosa_gap_mm:.2f} mm"
                if st.mucosa_gap_mm is not None and st.mucosa_gap_mm > 0.0
                else ""
            )
            fov_str = " · ⚠ FOV" if st.fov_truncated else ""
            lines.append(f"• {label}: RBH {rbh_str}{mucosa_str} {badge}{fov_str}")
            if st.lateral_window_qc_recommended:
                lines.append("  → Khuyến nghị chạy QC cửa sổ mở xoang bên (Caldwell-Luc).")
            combined_warnings.extend(st.warnings)
        lines.append(
            f"Sai số tham khảo: {profile.sinus_error_budget_ref_mm:.2f} mm "
            "(kiểm tra nội bộ, KHÔNG phải ngưỡng đã duyệt)."
        )
        dedup_warnings = list(dict.fromkeys(w for w in combined_warnings if str(w).strip()))
        if dedup_warnings:
            lines.append("Cảnh báo:")
            for warning in dedup_warnings:
                lines.append(f"• {warning}")
        else:
            lines.append(
                "Cảnh báo: Chưa có cảnh báo tự động — UNKNOWN lâm sàng "
                "(bắt buộc bác sĩ kiểm trên CBCT)."
            )
        return _sanitize_status("\n".join(lines))

    def run_ai_sinus_rbh(self) -> SinusFloorRBHProfile | None:
        """Extract draft maxillary sinus floor & bony RBH profile (never auto-approves CS-2)."""
        self.refresh()
        self._clear_ai_sinus_rbh()
        self._clear_bone_graft_sim()
        if not self._active:
            return None
        pathway = self._current_pathway()
        if pathway == "mandible":
            msg = "UNKNOWN · Chỉ hỗ trợ đo sàn xoang trên ca hàm trên / hai hàm."
            self.ai_sinus_rbh_error = msg
            _qt_set_label_text(self._ai_sinus_rbh_status, _sanitize_status(msg))
            return None
        try:
            sinus_lm = self._resolve_sinus_mask_for_ai()
            if sinus_lm is None:
                msg = (
                    "UNKNOWN · Thiếu mặt nạ xoang hàm (maxillary_sinus). "
                    "Hãy chạy 'Phân đoạn xoang và đo RBH' hoặc nạp mặt nạ trước."
                )
                self.ai_sinus_rbh_error = msg
                _qt_set_label_text(self._ai_sinus_rbh_status, _sanitize_status(msg))
                return None
            bone_lm = self._get_bone() if callable(self._get_bone) else None
            if bone_lm is None:
                msg = "UNKNOWN · Thiếu mặt nạ xương hàm trên (maxilla_skull / bone)."
                self.ai_sinus_rbh_error = msg
                _qt_set_label_text(self._ai_sinus_rbh_status, _sanitize_status(msg))
                return None
            assert_affine_matches(sinus_lm.affine, bone_lm.affine, "sinus/bone")
            stations, labels = self._collect_rbh_stations()
            if not stations:
                msg = "UNKNOWN · Đặt điểm mào xương hoặc chọn vị trí implant trước khi AI đo RBH."
                self.ai_sinus_rbh_error = msg
                _qt_set_label_text(self._ai_sinus_rbh_status, _sanitize_status(msg))
                return None
            profile = extract_sinus_floor_rbh_profile(
                sinus_lm,
                bone_lm,
                sinus_lm.affine,
                np.asarray(stations, dtype=np.float64),
            )
        except (AnatomyExtractionError, SinusError, FrameError, GeometryError, ValueError, RuntimeError) as exc:
            msg = _sanitize_status(f"BLOCKED · Không đo được sàn xoang/RBH AI: {exc}")
            self.ai_sinus_rbh_error = msg
            _qt_set_label_text(self._ai_sinus_rbh_status, msg)
            return None

        self.last_ai_sinus_rbh_profile = profile
        self.ai_sinus_rbh_error = None
        _qt_set_label_text(
            self._ai_sinus_rbh_status,
            self._format_ai_sinus_rbh_status(profile, labels),
        )
        return profile

    def run_bone_graft_reduction_sim(self) -> dict[str, Any]:
        """Run draft sinus graft dome, socket jumping-gap, and bone reduction plane sims."""
        self.refresh()
        self._clear_bone_graft_sim()
        summary: dict[str, Any] = {
            "sinus_graft_dome": None,
            "socket_jumping_gap": None,
            "bone_reduction": None,
            "errors": [],
        }
        if not self._active:
            return summary

        pathway = self._current_pathway()
        implant = self._implant()
        lines: list[str] = [_AI_DRAFT_HEADER]
        errors: list[str] = []
        ran_any = False

        # 1) Sinus graft dome volume simulation
        try:
            elev_mm = self._parse_optional_scalar(self._ai_graft_elevation, "Độ nâng xoang")
            rad_mm = self._parse_optional_scalar(self._ai_graft_radius, "Bán kính vòm ghép")
            if (elev_mm is None) != (rad_mm is None):
                raise ValueError("Cần nhập đủ cả độ nâng xoang và bán kính vòm ghép.")
            if elev_mm is None and rad_mm is None:
                lines.append("• Vòm ghép xoang: chưa chạy (chưa nhập độ nâng & bán kính vòm).")
            elif pathway == "mandible":
                lines.append("• Vòm ghép xoang: UNKNOWN (chỉ hỗ trợ ca hàm trên / hai hàm).")
            elif implant is None:
                lines.append("• Vòm ghép xoang: UNKNOWN (cần vị trí implant).")
            else:
                sinus_lm = self._resolve_sinus_mask_for_ai()
                if sinus_lm is None:
                    lines.append("• Vòm ghép xoang: UNKNOWN (thiếu mặt nạ xoang hàm).")
                else:
                    sinus_bool = _mask_bool_copy(sinus_lm, "sinus_mask")
                    axis_u = _unit_vec3(implant.axis_lps, "axis_lps")
                    plat_v = _point_vec3(implant.platform_lps, "Platform implant")
                    length_val = _real_scalar(implant.length_mm, "Chiều dài implant")
                    apex_lps = plat_v + length_val * axis_u
                    if self._ai_graft_profile is None:
                        dome_profile = "ellipsoid"
                    else:
                        prof_idx = _qt_current_index(self._ai_graft_profile)
                        if not (0 <= prof_idx < len(_DOME_PROFILE_KEYS)):
                            raise ValueError("Chưa chọn dạng vòm ghép hợp lệ.")
                        dome_profile = _DOME_PROFILE_KEYS[prof_idx]
                    if dome_profile not in ALLOWED_DOME_PROFILES:
                        raise ValueError("Dạng vòm ghép không được hỗ trợ.")
                    dome_res = estimate_sinus_graft_dome_volume(
                        sinus_bool,
                        sinus_lm.affine,
                        apex_lps,
                        axis_u,
                        elev_mm,
                        rad_mm,
                        dome_profile=dome_profile,
                    )
                    self.last_sinus_graft_dome = dome_res
                    summary["sinus_graft_dome"] = dome_res
                    ran_any = True
                    vial_text = (
                        f"lọ {dome_res.suggested_vial_cc:g} mL"
                        if dome_res.suggested_vial_cc is not None
                        else (
                            "tổ hợp " + " + ".join(f"{v:g} mL" for v in dome_res.suggested_vial_combo_cc)
                            if dome_res.suggested_vial_combo_cc
                            else "UNKNOWN"
                        )
                    )
                    perf_text = " · ⚠ NGUY CƠ THỦNG MÀNG" if dome_res.perforation_risk else ""
                    lines.append(
                        f"• Vòm ghép xoang ({dome_res.dome_profile}): "
                        f"{dome_res.graft_volume_cc:.3f} mL ({dome_res.graft_volume_mm3:.1f} mm³) · "
                        f"giải tích {dome_res.analytic_unclipped_dome_volume_cc:.3f} mL · "
                        f"tỷ lệ lấp {dome_res.cavity_fill_ratio:.2f} · gợi ý {vial_text}{perf_text}"
                    )
                    if dome_res.flags:
                        lines.append(f"  Cờ: {', '.join(dome_res.flags)}")
                    lines.append(f"  {dome_res.note_vi}")
        except (BoneGraftReductionError, SinusError, FrameError, GeometryError, ValueError, RuntimeError, ArithmeticError) as exc:
            err = f"Vòm ghép xoang BLOCKED • {exc}"
            errors.append(err)
            lines.append(f"• {err}")

        # 2) Immediate-socket jumping-gap volume simulation
        try:
            socket_getter = getattr(self, "_get_socket_mask", None)
            socket_lm = socket_getter() if callable(socket_getter) else None
            if socket_lm is None:
                lines.append("• Jumping-gap ổ nhổ: UNKNOWN (thiếu mặt nạ ổ nhổ răng).")
            elif implant is None:
                lines.append("• Jumping-gap ổ nhổ: UNKNOWN (cần vị trí implant).")
            else:
                socket_bool = _mask_bool_copy(socket_lm, "socket_mask")
                diam_val = _real_scalar(implant.diameter_mm, "Đường kính implant")
                length_val = _real_scalar(implant.length_mm, "Chiều dài implant")
                apex_diam_opt = self._parse_optional_scalar(
                    self._ai_socket_apex_diam,
                    "Đường kính chóp implant",
                )
                apex_diam = diam_val if apex_diam_opt is None else apex_diam_opt
                apex_note = (
                    f" (giả định trụ đều, đường kính chóp = thân {diam_val:.2f} mm)"
                    if apex_diam_opt is None
                    else ""
                )
                gap_res = estimate_socket_jumping_gap_volume(
                    socket_bool,
                    socket_lm.affine,
                    _point_vec3(implant.platform_lps, "Platform implant"),
                    _unit_vec3(implant.axis_lps, "axis_lps"),
                    diam_val,
                    apex_diam,
                    length_val,
                )
                self.last_socket_jumping_gap = gap_res
                summary["socket_jumping_gap"] = gap_res
                ran_any = True
                g1 = f"{gap_res.buccal_gap_1mm_mm:.2f} mm" if gap_res.buccal_gap_1mm_mm is not None else "UNKNOWN"
                g3 = f"{gap_res.buccal_gap_3mm_mm:.2f} mm" if gap_res.buccal_gap_3mm_mm is not None else "UNKNOWN"
                gmax = f"{gap_res.max_buccal_gap_mm:.2f} mm" if gap_res.max_buccal_gap_mm is not None else "UNKNOWN"
                lines.append(
                    f"• Jumping-gap ổ nhổ [{gap_res.graft_recommendation}]: "
                    f"{gap_res.jumping_gap_volume_cc:.3f} mL ({gap_res.jumping_gap_volume_mm3:.1f} mm³) · "
                    f"khe ngoài 1 mm={g1}, 3 mm={g3}, max={gmax}{apex_note}"
                )
                if gap_res.flags:
                    lines.append(f"  Cờ: {', '.join(gap_res.flags)}")
                lines.append(f"  {gap_res.recommendation_vi}")
        except (BoneGraftReductionError, SinusError, FrameError, GeometryError, ValueError, RuntimeError, ArithmeticError) as exc:
            err = f"Jumping-gap BLOCKED • {exc}"
            errors.append(err)
            lines.append(f"• {err}")

        # 3) Bone reduction plane simulation
        try:
            bone_lm = self._get_bone() if callable(self._get_bone) else None
            if bone_lm is None:
                lines.append("• Mặt cắt hạ mào xương: UNKNOWN (thiếu mặt nạ xương).")
            else:
                site = sinus_step.point_node_to_lps(self._points.get("site"))
                anchor: np.ndarray | None = None
                n_occ: np.ndarray | None = None
                if implant is not None and getattr(implant, "platform_lps", None) is not None:
                    plat_v = _point_vec3(implant.platform_lps, "Platform implant")
                    axis_u = _unit_vec3(implant.axis_lps, "axis_lps")
                    anchor = plat_v
                    # Implant axis points apically; negated unit axis points occlusally in both arches.
                    n_occ = -axis_u
                elif site is not None:
                    anchor = np.asarray(site, dtype=np.float64)
                    col_k = _unit_vec3(bone_lm.affine[:3, 2], "affine_k")
                    n_occ = col_k if pathway == "mandible" else -col_k
                if anchor is None or n_occ is None:
                    lines.append("• Mặt cắt hạ mào xương: UNKNOWN (đặt điểm mào xương hoặc chọn implant).")
                else:
                    bone_bool = _mask_bool_copy(bone_lm, "bone_mask")
                    depth_opt = self._parse_optional_scalar(
                        self._ai_reduction_depth,
                        "Chiều sâu hạ mào xương",
                        allow_zero=True,
                        max_abs=50.0,
                    )
                    depth_mm = 0.0 if depth_opt is None else depth_opt
                    space_opt = self._parse_optional_scalar(
                        self._ai_prosthetic_space,
                        "Khoảng phục hình mục tiêu",
                        allow_zero=False,
                        max_abs=100.0,
                    )
                    target_space = DEFAULT_PROSTHETIC_SPACE_MM if space_opt is None else space_opt
                    plane_origin = anchor - depth_mm * n_occ

                    hazards: list[tuple[float, float, float]] | None = None
                    rbh_prof = self.last_ai_sinus_rbh_profile
                    stale = getattr(self, "_sinus_stale", None)
                    if stale is not None and stale[1] is self._get_volume():
                        raise SinusError(stale[0])
                    if rbh_prof is not None:
                        combined_floors: list[tuple[float, float, float]] = [
                            st.sinus_floor_point_lps
                            for st in rbh_prof.stations
                            if st.sinus_floor_point_lps is not None
                        ]
                        combined_floors.extend(rbh_prof.left_floor_points_lps)
                        combined_floors.extend(rbh_prof.right_floor_points_lps)
                        dedup_floors = list(dict.fromkeys(combined_floors))
                        if dedup_floors:
                            hazards = dedup_floors

                    red_res = simulate_bone_reduction_plane(
                        bone_bool,
                        bone_lm.affine,
                        plane_origin,
                        n_occ,
                        hazard_points_lps=hazards,
                        target_prosthetic_space_mm=target_space,
                    )
                    self.last_bone_reduction_sim = red_res
                    summary["bone_reduction"] = red_res
                    ran_any = True
                    p_prof = red_res.plateau_width_profile
                    plat_str = (
                        f"{p_prof.min_mm:.2f}–{p_prof.max_mm:.2f} mm (trung vị {p_prof.median_mm:.2f} mm)"
                        if p_prof is not None
                        else "UNKNOWN"
                    )
                    haz_str = (
                        f"{red_res.min_height_to_hazard_mm:.2f} mm"
                        if red_res.min_height_to_hazard_mm is not None
                        else "UNKNOWN (thiếu mốc sàn xoang/nguy hiểm)"
                    )
                    lines.append(
                        f"• Mặt cắt hạ mào xương [{red_res.status}] ({red_res.frozen_cut_plane.plane_id}): "
                        f"cắt {red_res.resected_bone_volume_cc:.3f} mL ({red_res.resected_bone_volume_mm3:.1f} mm³) · "
                        f"sâu max {red_res.max_resection_depth_mm:.2f} mm / TB {red_res.mean_resection_depth_mm:.2f} mm."
                    )
                    lines.append(
                        f"  Bề rộng plateau: {plat_str} · chiều cao còn lại tới mốc nguy hiểm: {haz_str} · "
                        f"khoảng phục hình: {red_res.target_prosthetic_space_mm:.1f} mm ({red_res.preset_source})."
                    )
                    if rbh_prof is not None and rbh_prof.sinus_fov_truncated:
                        lines.append(
                            "  ⚠ Mốc sàn xoang tham khảo chạm biên FOV ảnh CBCT; kiểm tra trước khi tin chiều cao còn lại."
                        )
                    if pathway == "both":
                        lines.append(
                            "  ⚠ Ca hai hàm: mặt cắt này chỉ kiểm tra mốc sàn xoang hàm trên (CHƯA kiểm tra ống thần kinh IAN)."
                        )
                    if red_res.flags:
                        lines.append(f"  Cờ: {', '.join(red_res.flags)}")
                    lines.append(f"  {red_res.note_vi}")
        except (BoneGraftReductionError, SinusError, FrameError, GeometryError, ValueError, RuntimeError, ArithmeticError) as exc:
            err = f"Hạ mào xương BLOCKED • {exc}"
            errors.append(err)
            lines.append(f"• {err}")

        if not ran_any and not errors:
            errors.append("UNKNOWN · Chưa đủ dữ liệu đầu vào để chạy bất kỳ mô phỏng nào.")
            lines.append("• " + errors[-1])
        summary["errors"] = errors
        self.bone_graft_sim_error = "; ".join(errors) if errors else None
        _qt_set_label_text(self._ai_graft_sim_status, _sanitize_status("\n".join(lines)))
        return summary


def attach_sinus_panel(
    layout: Any,
    get_volume_node: Callable[[], Any],
    get_implant: Callable[[], Any] | None = None,
    *,
    preset_path: Path = sinus_step.DEFAULT_PRESET,
    get_bone: Callable[[], LabelMap | None] | None = None,
    is_active: Callable[[], bool] | None = None,
) -> SinusPanel:
    """Attach a panel to a Qt layout; keep the instance for refresh and disposal."""
    panel = SinusPanel(get_volume_node, get_implant, preset_path=preset_path,
                       get_bone=get_bone, is_active=is_active)
    layout.addWidget(panel.widget)
    return panel


def register_sinus_step(session: Any, layout: Any) -> SinusPanel:
    """ShellSession entry point for the maxillary path. Call panel.refresh() from shell refresh."""
    def get_volume_node() -> Any:
        return getattr(session.demo_scene, "volume_node", None)

    def get_implant() -> Any:
        if session.is_real_case():
            return session.current_real_pose()
        if session.plan_edit is not None:
            return session.plan_edit.current_pose
        return getattr(session.demo_bundle, "selected_implant", None)

    def get_bone() -> LabelMap | None:
        bundle = session.demo_bundle
        if bundle is None:
            return None
        masks = getattr(bundle, "masks", None)
        if not isinstance(masks, Mapping):
            return None
        if session.is_real_case():
            key = "mandible" if bundle.pathway == "mandible" else "maxilla_skull"
            data = masks.get(key)
            return None if data is None else LabelMap(data, bundle.volume_affine_lps)
        mask = masks.get("bone")
        return None if mask is None else LabelMap(mask.data, mask.affine_ijk_to_lps)

    def _is_active() -> bool:
        layers = getattr(session, "layers", None)
        gate = getattr(session, "gate", None)
        step_avail = getattr(session, "step_available", None)
        return (
            session.current_step == 3
            and getattr(layers, "mode", None) == "clinician"
            and getattr(gate, "is_intake_blocked", None) is False
            and (not callable(step_avail) or step_avail(3) is True)
        )

    panel = attach_sinus_panel(layout, get_volume_node, get_implant, get_bone=get_bone,
                               is_active=_is_active)
    # Wave20: Step 7/8/9 + export safety gates read the clinician-run sinus mask via the session registry
    # (mirrors CLINICIAN_CANAL_INPUT). Only a real panel exposes the provider.
    inputs = getattr(session, "real_inputs", None)
    provider = getattr(panel, "clinician_sinus_mask", None)
    if isinstance(inputs, dict) and callable(provider):
        from ..logic.implant_edit import CLINICIAN_SINUS_INPUT, sync_clinician_sinus

        inputs[CLINICIAN_SINUS_INPUT] = provider
        if isinstance(panel, SinusPanel):
            # Wave20 R2 (P1): run / seed move / volume change / scene close -> live-sync an open Step 7 editor.
            panel._on_sinus_change = lambda: sync_clinician_sinus(session)
            sync_clinician_sinus(session)
    if isinstance(panel, SinusPanel):
        def _get_pathway() -> str | None:
            bundle = getattr(session, "demo_bundle", None)
            p = getattr(bundle, "pathway", None)
            if p is not None:
                return str(p)
            gate = getattr(session, "gate", None)
            gp = getattr(gate, "pathway", None)
            return None if gp is None else str(gp)

        panel._get_review_graph = lambda: getattr(getattr(session, "gate", None), "graph", None)
        panel._get_pathway = _get_pathway
        panel._get_sinus_mask = lambda: _mask_from_bundle(
            getattr(session, "demo_bundle", None), ("maxillary_sinus",)
        )
        panel._get_socket_mask = lambda: _mask_from_bundle(
            getattr(session, "demo_bundle", None), ("extraction_socket", "socket_mask")
        )
    return panel
