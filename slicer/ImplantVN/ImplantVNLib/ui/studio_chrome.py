"""BlueSky-style Level-A branded Qt shell chrome for DIBIX Studio.

Pure-Python state, palette, QSS, PHI-safe case formatting, and layout-switching
helpers work without Qt or 3D Slicer so they can be unit-tested offline. Qt
widgets are constructed only when a Qt module is available or injected.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

try:
    import qt  # type: ignore

    _HAS_QT = True
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..branding import BrandConfig, DEFAULT_BRAND

# Allowlisted demo/phantom case keys -> safe non-PHI display labels.
_KNOWN_CASE_LABELS: Dict[str, str] = {
    "real_lower": "real_lower · Hàm dưới",
    "real_upper": "real_upper · Hàm trên",
    "r46": "R46 · Phantom",
    "r16": "R16 · Phantom",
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

    is_clinic_fn = getattr(session, "is_clinic_case", None)
    is_clinic = bool(is_clinic_fn()) if callable(is_clinic_fn) else bool(getattr(bundle, "is_clinic", False))
    if is_clinic:
        jaw = _PATHWAY_LABELS.get(str(getattr(bundle, "pathway", "")))
        return f"Ca phòng khám · {jaw}" if jaw else "Ca phòng khám"

    case_key = getattr(bundle, "case_key", None)
    if isinstance(case_key, str) and case_key in _KNOWN_CASE_LABELS:
        return _KNOWN_CASE_LABELS[case_key]
    return "Ca phòng khám"


def format_mode_button_text(advanced: bool) -> str:
    """Return the toggle label between 4-step Basic and 9-step Full modes."""
    return "Chế độ: Đầy đủ (9 bước)" if advanced else "Chế độ: Cơ bản (4 bước)"


def should_show_welcome(session: Any) -> bool:
    """Welcome banner is visible only when no case is currently loaded."""
    return session is None or getattr(session, "demo_bundle", None) is None


def compute_chrome_state(
    session: Any,
    *,
    advanced: bool = False,
    layout_key: str = "FourUp",
    brand: BrandConfig = DEFAULT_BRAND,
) -> ChromeState:
    """Compute all PHI-safe strings and visibility flags for the studio chrome."""
    preset = resolve_layout_preset(layout_key)
    case_status = format_case_status(session)
    show_welcome = should_show_welcome(session)
    return ChromeState(
        window_title=brand.window_title_for(case_status),
        topbar_title=brand.topbar_title,
        case_status=case_status,
        mode_label=format_mode_button_text(advanced),
        research_badge=brand.research_badge_vi,
        footer_left=f"{brand.footer_title} (Engine: {brand.internal_engine})",
        footer_right=f"Bố cục: {preset.label_vi} · Chỉ dùng nghiên cứu (ESTIMATED)",
        active_layout=preset.key,
        show_welcome=show_welcome,
        advanced_mode=bool(advanced),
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
    padding: 4px 10px;
}}
QLabel#dibixCaseStatus {{
    color: {p['text_primary']};
    background-color: {p['bg_input']};
    border: 1px solid {p['border']};
    border-radius: 5px;
    font-weight: 600;
    font-size: 11px;
    padding: 4px 9px;
}}
QLabel#dibixResearchBadge {{
    color: {p['badge_text']};
    background-color: {p['badge_bg']};
    border: 1px solid {p['badge_border']};
    border-radius: 5px;
    font-weight: bold;
    font-size: 11px;
    padding: 4px 9px;
}}
QPushButton#dibixLayoutBtn {{
    color: {p['text_secondary']};
    background-color: {p['bg_elevated']};
    border: 1px solid {p['border']};
    border-radius: 4px;
    padding: 4px 10px;
    min-height: 26px;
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
    padding: 4px 10px;
    min-height: 26px;
    font-weight: 600;
    font-size: 11px;
}}
QPushButton#dibixActionBtn:hover, QPushButton#dibixModeToggle:hover {{
    background-color: #263449;
    border-color: {p['accent_hover']};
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
    font-size: 16px;
    font-weight: bold;
}}
QLabel#dibixWelcomeSubtitle {{
    color: {p['text_secondary']};
    font-size: 12px;
}}
QLabel#dibixWelcomeNote {{
    color: #fcd34d;
    font-size: 11px;
}}
QPushButton#dibixWelcomePrimary {{
    background-color: {p['accent']};
    color: #ffffff;
    border: 1px solid {p['border_focus']};
    border-radius: 5px;
    padding: 6px 12px;
    min-height: 30px;
    font-weight: bold;
    font-size: 12px;
}}
QPushButton#dibixWelcomePrimary:hover {{
    background-color: {p['accent_hover']};
}}
QPushButton#dibixWelcomeSecondary {{
    background-color: {p['bg_elevated']};
    color: {p['text_primary']};
    border: 1px solid {p['border']};
    border-radius: 5px;
    padding: 6px 12px;
    min-height: 30px;
    font-weight: 600;
    font-size: 12px;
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
}}
"""


STUDIO_DARK_QSS = build_studio_qss(DEFAULT_BRAND)


def _require_qt(qt_module: Any) -> Any:
    mod = qt if qt_module is None else qt_module
    if mod is None:
        raise RuntimeError("Qt is required to instantiate StudioChrome widgets.")
    return mod


class StudioTopBar:
    """Clinical top bar: brand identity, PHI-safe case badge, layouts, mode, research pill."""

    def __init__(
        self,
        *,
        brand: BrandConfig = DEFAULT_BRAND,
        on_select_layout: Optional[Callable[[str], None]] = None,
        on_toggle_mode: Optional[Callable[[bool], None]] = None,
        on_change_case: Optional[Callable[[], None]] = None,
        qt_module: Any = None,
    ) -> None:
        q = _require_qt(qt_module)
        self._qt = q
        self.brand = brand
        self._on_select_layout = on_select_layout
        self._on_toggle_mode = on_toggle_mode
        self._on_change_case = on_change_case
        self._syncing = False

        self.widget = q.QFrame()
        self.widget.setObjectName("DibixStudioTopBar")
        self.widget.setFixedHeight(44)
        row = q.QHBoxLayout(self.widget)
        row.setContentsMargins(10, 4, 10, 4)
        row.setSpacing(8)

        self.brand_label = q.QLabel(brand.topbar_title)
        self.brand_label.setObjectName("dibixBrandLabel")
        self.brand_label.setToolTip(f"{brand.studio_name} — {brand.tagline} ({brand.publisher})")
        row.addWidget(self.brand_label)

        self.case_status_label = q.QLabel("Chưa mở ca")
        self.case_status_label.setObjectName("dibixCaseStatus")
        row.addWidget(self.case_status_label)

        row.addStretch(1)

        self.layout_buttons: Dict[str, Any] = {}
        for preset in STUDIO_LAYOUT_PRESETS:
            btn = q.QPushButton(preset.label_vi)
            btn.setObjectName("dibixLayoutBtn")
            btn.setCheckable(True)
            btn.setToolTip(preset.tooltip_vi)
            btn.clicked.connect(lambda _checked=False, k=preset.key: self._handle_layout_click(k))
            row.addWidget(btn)
            self.layout_buttons[preset.key] = btn

        row.addStretch(1)

        self.mode_toggle_btn = q.QPushButton(format_mode_button_text(False))
        self.mode_toggle_btn.setObjectName("dibixModeToggle")
        self.mode_toggle_btn.setCheckable(True)
        self.mode_toggle_btn.setToolTip("Chuyển giữa chế độ Cơ bản (4 bước) và Đầy đủ (9 bước nâng cao).")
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

    def apply_state(self, state: ChromeState) -> None:
        self._syncing = True
        try:
            self.brand_label.setText(state.topbar_title)
            self.case_status_label.setText(state.case_status)
            self.research_badge.setText(state.research_badge)
            self.mode_toggle_btn.setChecked(state.advanced_mode)
            self.mode_toggle_btn.setText(state.mode_label)
            for key, btn in self.layout_buttons.items():
                btn.setChecked(key == state.active_layout)
        finally:
            self._syncing = False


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
        layout = q.QVBoxLayout(self.widget)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)

        self.title_label = q.QLabel(f"{brand.studio_name} — {brand.implant_module}")
        self.title_label.setObjectName("dibixWelcomeTitle")
        layout.addWidget(self.title_label)

        suite_line = " · ".join(brand.suite_modules)
        self.subtitle_label = q.QLabel(f"{brand.tagline} ({brand.publisher}) · {suite_line}")
        self.subtitle_label.setObjectName("dibixWelcomeSubtitle")
        self.subtitle_label.setWordWrap(True)
        layout.addWidget(self.subtitle_label)

        actions = q.QHBoxLayout()
        actions.setSpacing(8)

        self.open_lower_btn = q.QPushButton("Mở ca mẫu Hàm dưới (real_lower)")
        self.open_lower_btn.setObjectName("dibixWelcomePrimary")
        self.open_lower_btn.clicked.connect(lambda _c=False: self._trigger_sample("real_lower"))
        actions.addWidget(self.open_lower_btn)

        self.open_upper_btn = q.QPushButton("Mở ca mẫu Hàm trên (real_upper)")
        self.open_upper_btn.setObjectName("dibixWelcomePrimary")
        self.open_upper_btn.clicked.connect(lambda _c=False: self._trigger_sample("real_upper"))
        actions.addWidget(self.open_upper_btn)

        self.open_clinic_btn = q.QPushButton("Mở thư mục ca DICOM + IOS...")
        self.open_clinic_btn.setObjectName("dibixWelcomeSecondary")
        self.open_clinic_btn.clicked.connect(lambda _c=False: self._trigger_clinic())
        actions.addWidget(self.open_clinic_btn)

        actions.addStretch(1)
        layout.addLayout(actions)

        self.note_label = q.QLabel(
            f"{brand.research_badge_vi} — Tự động ẩn ngay khi mở ca. Không dùng thay thế chẩn đoán lâm sàng."
        )
        self.note_label.setObjectName("dibixWelcomeNote")
        self.note_label.setWordWrap(True)
        layout.addWidget(self.note_label)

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
    """Thin studio footer showing brand identity, active layout, and ESTIMATED notice."""

    def __init__(self, *, brand: BrandConfig = DEFAULT_BRAND, qt_module: Any = None) -> None:
        q = _require_qt(qt_module)
        self.widget = q.QFrame()
        self.widget.setObjectName("DibixStudioFooter")
        self.widget.setFixedHeight(24)
        row = q.QHBoxLayout(self.widget)
        row.setContentsMargins(10, 2, 10, 2)
        row.setSpacing(8)

        self.left_label = q.QLabel(f"{brand.footer_title} (Engine: {brand.internal_engine})")
        self.left_label.setObjectName("dibixFooterLeft")
        row.addWidget(self.left_label)

        row.addStretch(1)

        self.right_label = q.QLabel("")
        self.right_label.setObjectName("dibixFooterRight")
        row.addWidget(self.right_label)

    def apply_state(self, state: ChromeState) -> None:
        self.left_label.setText(state.footer_left)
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
        self._disposed = False

        if hasattr(self.window, "setObjectName"):
            self.window.setObjectName("DibixStudioWindow")
        if hasattr(self.window, "setStyleSheet"):
            self.window.setStyleSheet(build_studio_qss(brand))

        self.topbar = StudioTopBar(
            brand=brand,
            on_select_layout=self.set_layout,
            on_toggle_mode=self.set_advanced_mode,
            on_change_case=self.open_case_picker,
            qt_module=qt_module,
        )
        self.welcome = StudioWelcomeBanner(
            brand=brand,
            on_open_sample=self._open_sample,
            on_open_clinic=self._open_clinic,
            qt_module=qt_module,
        )
        self.footer = StudioFooter(brand=brand, qt_module=qt_module)

        self._sync_cb: Callable[[], Any] = self.sync
        self._advanced_toggled_cb: Callable[[bool], None] = self._on_shell_advanced_toggled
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
            except Exception:  # noqa: BLE001 - mock objects without full Qt signal API
                pass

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
        preset = resolve_layout_preset(preset_key)
        applied = apply_slicer_layout(self.layout_manager, preset.key, self.slicer)
        if applied:
            self.active_layout_key = preset.key
        self.sync()
        return applied

    def set_advanced_mode(self, enabled: bool) -> None:
        chairside = getattr(self.shell, "chairside", None)
        advanced_btn = getattr(chairside, "advanced", None)
        if advanced_btn is not None and hasattr(advanced_btn, "setChecked"):
            if self._advanced_checked() != bool(enabled):
                advanced_btn.setChecked(bool(enabled))
        self.sync()

    def open_case_picker(self) -> None:
        chairside = getattr(self.shell, "chairside", None)
        change_fn = getattr(chairside, "_change_case", None)
        if callable(change_fn):
            change_fn()
        self.sync()

    def _open_sample(self, case_key: str) -> None:
        open_fn = getattr(self.shell, "open_case", None)
        if callable(open_fn):
            open_fn(case_key)
        self.sync()

    def _open_clinic(self) -> None:
        clinic_fn = getattr(self.shell, "open_clinic_case", None)
        if callable(clinic_fn):
            clinic_fn()
        self.sync()

    def sync(self) -> ChromeState:
        session = getattr(self.shell, "session", None)
        state = compute_chrome_state(
            session,
            advanced=self._advanced_checked(),
            layout_key=self.active_layout_key,
            brand=self.brand,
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
            self.footer.apply_state(state)
        return state

    def dispose(self) -> None:
        self._disposed = True
        remove_listener = getattr(self.shell, "remove_refresh_listener", None)
        if callable(remove_listener):
            remove_listener(self._sync_cb)
        btn = self._advanced_btn_connected
        self._advanced_btn_connected = None
        if btn is not None and hasattr(btn, "toggled"):
            disconnect = getattr(btn.toggled, "disconnect", None)
            if callable(disconnect):
                try:
                    disconnect(self._advanced_toggled_cb)
                except Exception:  # noqa: BLE001 - guard against disposed Qt widget/signal
                    pass


__all__ = [
    "ChromeState",
    "LayoutPreset",
    "STUDIO_DARK_PALETTE",
    "STUDIO_DARK_QSS",
    "STUDIO_LAYOUT_PRESETS",
    "StudioChrome",
    "StudioFooter",
    "StudioTopBar",
    "StudioWelcomeBanner",
    "apply_slicer_layout",
    "build_studio_qss",
    "compute_chrome_state",
    "format_case_status",
    "format_mode_button_text",
    "resolve_layout_preset",
    "should_show_welcome",
]
