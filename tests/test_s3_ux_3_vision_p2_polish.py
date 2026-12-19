"""S3-UX-3-VISION-P2-POLISH: clinician-chrome Vietnamese polish & zero PHI/F06 regressions."""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, List
import unicodedata

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_MOD = _REPO_ROOT / "slicer" / "ImplantVN"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _entry in (str(_SLICER_MOD), str(_SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import doctor_qa_e2e as dqa  # noqa: E402
from ImplantVNLib.branding import DEFAULT_BRAND  # noqa: E402
from ImplantVNLib.logic.real_sample import CLINIC_DATA_KIND  # noqa: E402
from ImplantVNLib.ui import case_qc_dashboard as qcd  # noqa: E402
from ImplantVNLib.ui import studio_chrome as chrome  # noqa: E402
from ivn.phi_f06_guard import has_explicit_phi_text  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight fake Qt runtime (offline, headless, no Slicer required)
# ---------------------------------------------------------------------------
class _FakeSignal:
    def __init__(self) -> None:
        self._callbacks: List[Any] = []

    def connect(self, fn: Any) -> None:
        self._callbacks.append(fn)

    def disconnect(self, fn: Any) -> None:
        self._callbacks = [cb for cb in self._callbacks if cb is not fn and cb != fn]

    def emit(self, *args: Any) -> None:
        for fn in list(self._callbacks):
            fn(*args)


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self._text = text
        self._object_name = ""
        self._tooltip = ""
        self._stylesheet = ""
        self._window_title = ""
        self._visible = True
        self._enabled = True
        self._checkable = False
        self._checked = False
        self._properties: dict[str, Any] = {}
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()

    @property
    def text(self) -> str:
        return self._text

    @property
    def tooltip(self) -> str:
        return self._tooltip

    @property
    def checked(self) -> bool:
        return self._checked

    @property
    def visible(self) -> bool:
        return self._visible

    @property
    def enabled(self) -> bool:
        return self._enabled

    def setText(self, text: str) -> None:
        self._text = str(text)

    def setObjectName(self, name: str) -> None:
        self._object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self._tooltip = str(tip)

    def setStyleSheet(self, qss: str) -> None:
        self._stylesheet = str(qss)

    def setWindowTitle(self, title: str) -> None:
        self._window_title = str(title)

    def setVisible(self, vis: bool) -> None:
        self._visible = bool(vis)

    def setEnabled(self, en: bool) -> None:
        self._enabled = bool(en)

    def setWordWrap(self, _flag: bool) -> None:
        pass

    def setFixedHeight(self, _height: int) -> None:
        pass

    def setCheckable(self, flag: bool) -> None:
        self._checkable = bool(flag)

    def setChecked(self, flag: bool) -> None:
        new_val = bool(flag)
        if new_val != self._checked:
            self._checked = new_val
            self.toggled.emit(new_val)

    def setProperty(self, name: str, value: Any) -> None:
        self._properties[str(name)] = value

    def click(self) -> None:
        if self._checkable:
            self.setChecked(not self._checked)
        self.clicked.emit(self._checked)


class _FakeLayout:
    def __init__(self, *_args: Any) -> None:
        pass

    def setContentsMargins(self, *_args: Any) -> None:
        pass

    def setSpacing(self, *_args: Any) -> None:
        pass

    def addWidget(self, *_args: Any) -> None:
        pass

    def addLayout(self, *_args: Any) -> None:
        pass

    def addStretch(self, *_args: Any) -> None:
        pass


def _fake_qt() -> Any:
    return NS(
        QFrame=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
        QGridLayout=_FakeLayout,
    )


def _fake_slicer() -> Any:
    return NS(
        vtkMRMLLayoutNode=NS(
            SlicerLayoutFourUpView=3,
            SlicerLayoutOneUp3DView=4,
            SlicerLayoutConventionalView=2,
        )
    )


def _make_session(
    case_key: str | None,
    *,
    pathway: str = "mandible",
    is_clinic: bool = False,
    is_real: bool = True,
    demo_mode: bool = True,
    layer_mode: str = "clinician",
    case_id: str = "SAFE-CASE",
    with_pose: bool = True,
) -> Any:
    if case_key is None:
        return NS(demo_bundle=None, layers=NS(mode=layer_mode), is_clinic_case=lambda: False)
    bundle = NS(case_key=case_key, case_id=case_id, pathway=pathway, is_clinic=is_clinic, is_real=is_real)
    gate = NS(is_intake_blocked=False, can_export_report=lambda: False, step_status=lambda _i: NS(state="draft"))
    return NS(
        demo_bundle=bundle,
        layers=NS(mode=layer_mode),
        gate=gate,
        demo_mode=demo_mode,
        current_step=3,
        is_clinic_case=lambda: is_clinic,
        is_real_case=lambda: is_real,
        current_real_pose=(lambda: NS(to_plan=lambda: NS())) if with_pose else (lambda: None),
    )


def _make_controller(session: Any) -> tuple[chrome.StudioChrome, _FakeWidget, List[Any], _FakeWidget]:
    listeners: List[Any] = []
    events: List[Any] = []
    advanced_btn = _FakeWidget("Nâng cao")
    advanced_btn.setCheckable(True)
    shell = NS(
        session=session,
        chairside=NS(advanced=advanced_btn, _change_case=lambda: events.append(("change_case",))),
        open_case=lambda k: events.append(("open_case", k)),
        open_clinic_case=lambda: events.append(("open_clinic",)),
        _demo_case_combo=NS(findData=lambda k: 0 if k in ("real_lower", "real_upper") else -1),
        add_refresh_listener=listeners.append,
        remove_refresh_listener=lambda cb: listeners.remove(cb) if cb in listeners else None,
        drilling_sequence_provider=None,
    )
    win = _FakeWidget()
    ctrl = chrome.StudioChrome(win, shell, NS(setLayout=lambda _i: None), _fake_slicer(), brand=DEFAULT_BRAND, qt_module=_fake_qt())
    ctrl.sync()
    return ctrl, win, events, advanced_btn


# ---------------------------------------------------------------------------
# 1. Welcome banner buttons: clean Vietnamese, zero raw keys, internal routing intact
# ---------------------------------------------------------------------------
def test_welcome_banner_buttons_polish_and_preserve_internal_dispatch() -> None:
    ctrl, _win, events, _adv = _make_controller(_make_session(None))
    try:
        assert ctrl.welcome.open_lower_btn.text == "Mở ca mẫu hàm dưới"
        assert ctrl.welcome.open_upper_btn.text == "Mở ca mẫu hàm trên"
        assert ctrl.welcome.open_clinic_btn.text == "Mở thư mục ca DICOM + IOS..."

        for btn in (ctrl.welcome.open_lower_btn, ctrl.welcome.open_upper_btn):
            for blob in (btn.text, btn.tooltip):
                assert "real_lower" not in blob
                assert "real_upper" not in blob
                assert "Phantom" not in blob
                assert "bsr_observed" not in blob
                assert "None" not in blob
            assert "&" not in btn.text  # no Qt mnemonic swallowing

        assert "tại máy" in ctrl.welcome.open_lower_btn.tooltip
        assert "nghiên cứu" in ctrl.welcome.open_lower_btn.tooltip
        assert "tại máy" in ctrl.welcome.open_upper_btn.tooltip
        assert "nghiên cứu" in ctrl.welcome.open_upper_btn.tooltip

        # Clicking still routes internal sample keys cleanly.
        ctrl.welcome.open_lower_btn.click()
        ctrl.welcome.open_upper_btn.click()
        ctrl.welcome.open_clinic_btn.click()
        assert ("open_case", "real_lower") in events
        assert ("open_case", "real_upper") in events
        assert ("open_clinic",) in events
    finally:
        ctrl.dispose()


# ---------------------------------------------------------------------------
# 2. TopBar UI layout toggle distinguished from governance "Chế độ:"
# ---------------------------------------------------------------------------
def test_mode_button_uses_giao_dien_label_and_distinguishes_governance() -> None:
    basic = chrome.format_mode_button_text(False)
    full = chrome.format_mode_button_text(True)
    assert basic == "Giao diện: Cơ bản (4 bước)"
    assert full == "Giao diện: Đầy đủ (9 bước)"
    assert not basic.startswith("Chế độ:")
    assert not full.startswith("Chế độ:")
    assert "4 bước" in basic
    assert "9 bước" in full

    ctrl, _win, _events, adv = _make_controller(_make_session(None))
    try:
        assert ctrl.topbar.mode_toggle_btn.text == "Giao diện: Cơ bản (4 bước)"
        assert "giao diện" in ctrl.topbar.mode_toggle_btn.tooltip.lower()
        assert "chế độ kiểm định" in ctrl.topbar.mode_toggle_btn.tooltip.lower()
        assert "&" not in ctrl.topbar.mode_toggle_btn.text

        ctrl.topbar.mode_toggle_btn.click()
        assert adv.checked is True
        assert ctrl.topbar.mode_toggle_btn.text == "Giao diện: Đầy đủ (9 bước)"

        adv.setChecked(False)
        assert ctrl.topbar.mode_toggle_btn.checked is False
        assert ctrl.topbar.mode_toggle_btn.text == "Giao diện: Cơ bản (4 bước)"
    finally:
        ctrl.dispose()


# ---------------------------------------------------------------------------
# 3. Clean Vietnamese clinician case labels + legacy V2-55 status compatibility
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("session", "expected_clinician", "expected_status"),
    [
        (None, "Chưa mở ca", "Chưa mở ca"),
        (_make_session(None), "Chưa mở ca", "Chưa mở ca"),
        (_make_session("real_lower", pathway="mandible"), "Ca mẫu hàm dưới", "real_lower · Hàm dưới"),
        (_make_session("real_upper", pathway="maxilla"), "Ca mẫu hàm trên", "real_upper · Hàm trên"),
        (_make_session("r46", pathway="mandible", is_real=False), "Ca mô phỏng R46", "Ca mô phỏng R46"),
        (_make_session("r16", pathway="maxilla", is_real=False), "Ca mô phỏng R16", "Ca mô phỏng R16"),
        (_make_session("CLINIC_PHI_01", pathway="mandible", is_clinic=True), "Ca phòng khám · Hàm dưới", "Ca phòng khám · Hàm dưới"),
        (_make_session("CLINIC_PHI_02", pathway="maxilla", is_clinic=True), "Ca phòng khám · Hàm trên", "Ca phòng khám · Hàm trên"),
        (_make_session("CLINIC_PHI_03", pathway="both", is_clinic=True), "Ca phòng khám · Hai hàm", "Ca phòng khám · Hai hàm"),
        (_make_session("CLINIC_PHI_04", pathway="unknown", is_clinic=True), "Ca phòng khám", "Ca phòng khám"),
        (_make_session("UNLISTED_KEY_NGUYEN_VAN_A", pathway="mandible", is_clinic=False), "Ca phòng khám", "Ca phòng khám"),
    ],
)
def test_case_clinician_labels_and_legacy_status_compatibility(
    session: Any, expected_clinician: str, expected_status: str
) -> None:
    label = chrome.format_case_clinician_label(session)
    status = chrome.format_case_status(session)
    assert label == expected_clinician
    assert status == expected_status

    for tok in ("real_lower", "real_upper", "Phantom", "CLINIC_PHI", "NGUYEN_VAN_A", "UNLISTED_KEY"):
        assert tok not in label
    assert "Phantom" not in status

    for form in ("NFC", "NFD"):
        variant = unicodedata.normalize(form, label)
        assert not has_explicit_phi_text(variant)
        assert qcd.validate_qc_label(variant, field_name="case_label") == variant


def test_case_clinician_label_blocks_str_subclass_spoofing_and_updates_tooltip() -> None:
    class _SpoofStr(str):
        def __eq__(self, other: object) -> bool:
            return other == "real_lower"

        def __hash__(self) -> int:
            return hash("real_lower")

        def __str__(self) -> str:
            return "SECRET_PHI_CANARY_0912345678"

    spoof_session = NS(
        demo_bundle=NS(
            case_key=_SpoofStr("PatientName=NGUYEN_VAN_A"),
            case_id="CCCD-079123456789",
            pathway=_SpoofStr("mandible"),
            is_clinic=False,
        ),
        is_clinic_case=lambda: False,
    )
    label = chrome.format_case_clinician_label(spoof_session)
    assert label == "Ca phòng khám"
    assert "SECRET_PHI_CANARY" not in label
    assert "NGUYEN" not in label
    assert "0912345678" not in label

    spoof_clinic = NS(
        demo_bundle=NS(
            case_key="PatientID-999",
            case_id="0912345678",
            pathway=_SpoofStr("maxilla"),
            is_clinic=True,
        ),
        is_clinic_case=lambda: True,
    )
    clinic_label = chrome.format_case_clinician_label(spoof_clinic)
    assert clinic_label == "Ca phòng khám · Hàm trên"
    assert "SECRET_PHI_CANARY" not in clinic_label
    assert "0912345678" not in clinic_label
    assert "PatientID" not in clinic_label

    spoof_clinic_bad_pathway = NS(
        demo_bundle=NS(
            case_key="PatientID-999",
            case_id="0912345678",
            pathway=_SpoofStr("PatientName=NGUYEN_VAN_A"),
            is_clinic=True,
        ),
        is_clinic_case=lambda: True,
    )
    assert chrome.format_case_clinician_label(spoof_clinic_bad_pathway) == "Ca phòng khám"

    # TopBar tooltip surfaces the clean Vietnamese label without leaking internal keys.
    ctrl_lower, _win, _events, _adv = _make_controller(_make_session("real_lower", pathway="mandible", case_id="PHI_CANARY_99"))
    ctrl_upper, _win2, _events2, _adv2 = _make_controller(_make_session("real_upper", pathway="maxilla", case_id="PHI_CANARY_88"))
    ctrl_none, _win3, _events3, _adv3 = _make_controller(_make_session(None))
    try:
        assert "Ca mẫu hàm dưới" in ctrl_lower.topbar.case_status_label.tooltip
        assert "real_lower" not in ctrl_lower.topbar.case_status_label.tooltip
        assert "PHI_CANARY" not in ctrl_lower.topbar.case_status_label.tooltip

        assert "Ca mẫu hàm trên" in ctrl_upper.topbar.case_status_label.tooltip
        assert "real_upper" not in ctrl_upper.topbar.case_status_label.tooltip
        assert "PHI_CANARY" not in ctrl_upper.topbar.case_status_label.tooltip

        assert ctrl_none.topbar.case_status_label.tooltip.startswith("Chưa mở ca:")

        # Manual ChromeState without case_display_label falls back safely to case_status.
        fallback_state = chrome.ChromeState(
            window_title=DEFAULT_BRAND.window_title,
            topbar_title=DEFAULT_BRAND.topbar_title,
            case_status="Ca mô phỏng R46",
            mode_label=chrome.format_mode_button_text(False),
            research_badge=DEFAULT_BRAND.research_badge_vi,
            footer_left=DEFAULT_BRAND.footer_title,
            footer_right="Bố cục: 4-ô MPR+3D · ESTIMATED",
            active_layout="FourUp",
            show_welcome=False,
            advanced_mode=False,
        )
        ctrl_none.topbar.apply_state(fallback_state)
        assert "Ca mô phỏng R46" in ctrl_none.topbar.case_status_label.tooltip

        # Empty case_status + case_display_label falls back cleanly to unloaded tooltip.
        empty_state = chrome.ChromeState(
            window_title=DEFAULT_BRAND.window_title,
            topbar_title=DEFAULT_BRAND.topbar_title,
            case_status="",
            mode_label=chrome.format_mode_button_text(False),
            research_badge=DEFAULT_BRAND.research_badge_vi,
            footer_left=DEFAULT_BRAND.footer_title,
            footer_right="Bố cục: 4-ô MPR+3D · ESTIMATED",
            active_layout="FourUp",
            show_welcome=True,
            advanced_mode=False,
        )
        ctrl_none.topbar.apply_state(empty_state)
        assert ctrl_none.topbar.case_status_label.tooltip.startswith("Chưa mở ca:")
    finally:
        ctrl_lower.dispose()
        ctrl_upper.dispose()
        ctrl_none.dispose()


def test_case_clinician_label_detects_local_clinic_data_kind_without_is_clinic_attr() -> None:
    clinic_no_attr = NS(
        demo_bundle=NS(
            case_key="real_lower",
            data_kind=CLINIC_DATA_KIND,
            pathway="mandible",
            case_id="CLINIC_SECRET_0912345678",
        ),
    )
    assert chrome.format_case_clinician_label(clinic_no_attr) == "Ca phòng khám · Hàm dưới"

    clinic_override_false = NS(
        demo_bundle=NS(
            case_key="real_upper",
            data_kind=CLINIC_DATA_KIND,
            pathway="maxilla",
            is_clinic=False,
            is_real=True,
        ),
        is_clinic_case=lambda: False,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False, can_export_report=lambda: False),
        demo_mode=True,
        is_real_case=lambda: True,
        current_real_pose=lambda: NS(to_plan=lambda: NS()),
    )
    assert chrome.format_case_clinician_label(clinic_override_false) == "Ca phòng khám · Hàm trên"
    # CS-2 remains fail-closed on clinic / AI actor states.
    clinic_strict = NS(
        demo_bundle=clinic_override_false.demo_bundle,
        is_clinic_case=lambda: True,
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False, can_export_report=lambda: False),
        demo_mode=True,
        is_real_case=lambda: True,
        current_real_pose=lambda: NS(to_plan=lambda: NS()),
    )
    pdf_blocked = chrome.compute_pdf_action_state(clinic_strict, actor="codex")
    assert pdf_blocked.enabled is False


# ---------------------------------------------------------------------------
# 4. Footer, shortcuts, draft PDF tooltip: zero raw internal English tokens
# ---------------------------------------------------------------------------
def test_footer_shortcuts_and_pdf_tooltip_drop_raw_internal_tokens() -> None:
    session_demo = _make_session("real_lower", pathway="mandible", is_clinic=False, is_real=True, demo_mode=True)
    ctrl, _win, _events, _adv = _make_controller(session_demo)
    try:
        state = ctrl.sync()
        assert "(Nền tảng: ImplantVN)" in state.footer_left
        assert "(Engine:" not in state.footer_left
        assert ctrl.footer.left_label.text == state.footer_left
        assert "ESTIMATED" in state.footer_right
        assert state.case_display_label == "Ca mẫu hàm dưới"

        pdf_state = chrome.compute_pdf_action_state(session_demo)
        assert pdf_state.enabled is True
        assert pdf_state.label_vi == "Xuất PDF nháp"
        assert "MainShell" not in pdf_state.tooltip_vi
        assert "ESTIMATED" in pdf_state.tooltip_vi

        for spec in chrome.ALL_STUDIO_SHORTCUTS:
            for forbidden in ("FourUp", "OneUp3D", "Conventional", "StudioChrome", "export_pdf", "fail-closed"):
                assert forbidden not in spec.tooltip_vi, f"{spec.key_seq} leaked {forbidden!r}"
                assert forbidden not in spec.label_vi, f"{spec.key_seq} leaked {forbidden!r}"
            assert not has_explicit_phi_text(spec.tooltip_vi)
            assert not has_explicit_phi_text(spec.label_vi)
    finally:
        ctrl.dispose()


# ---------------------------------------------------------------------------
# 5. Exhaustive zero-PHI / zero-F06 / zero-mnemonic-bug sweep on rendered chrome
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_key", [None, "real_lower", "real_upper", "r46", "clinic_secret"])
def test_all_rendered_chrome_strings_pass_phi_f06_and_mnemonic_audit(case_key: str | None) -> None:
    if case_key is None:
        session = _make_session(None)
    elif case_key == "clinic_secret":
        session = _make_session(
            "NGUYEN_VAN_AN_1982",
            pathway="maxilla",
            is_clinic=True,
            is_real=True,
            demo_mode=False,
            case_id="PatientName=NGUYEN_VAN_AN_0912345678_CCCD079123456789",
        )
    else:
        session = _make_session(
            case_key,
            pathway="maxilla" if case_key == "real_upper" else "mandible",
            is_real=(case_key != "r46"),
            case_id="PHI_CANARY_PATIENT_SECRET_0987654321",
        )

    ctrl, win, _events, _adv = _make_controller(session)
    try:
        interactive_buttons = [
            ctrl.topbar.implant_app_btn,
            ctrl.topbar.ortho_app_btn,
            *ctrl.topbar.layout_buttons.values(),
            ctrl.topbar.drill_btn,
            ctrl.topbar.qc_btn,
            ctrl.topbar.open_session_btn,
            ctrl.topbar.pdf_btn,
            ctrl.topbar.mode_toggle_btn,
            ctrl.topbar.case_btn,
            ctrl.welcome.open_lower_btn,
            ctrl.welcome.open_upper_btn,
            ctrl.welcome.open_clinic_btn,
            ctrl.ortho_card.return_implant_btn,
        ]
        # Zero swallowed '&' mnemonics and zero raw internal English button leaks.
        for btn in interactive_buttons:
            assert "&" not in btn.text, f"Unexpected mnemonic '&' in button {btn.text!r}"
            for leaked in ("real_lower", "real_upper", "Phantom", "bsr_observed", "Engine:", "MainShell", "StudioChrome", "FourUp", "OneUp3D", "Conventional"):
                assert leaked not in btn.text, f"Button {btn.text!r} leaked {leaked!r}"

        # Collect every rendered chrome string (labels, buttons, tooltips, title, footer).
        all_strings: List[str] = [win._window_title]
        widgets = [
            ctrl.topbar.brand_label,
            ctrl.topbar.case_status_label,
            ctrl.topbar.research_badge,
            *interactive_buttons,
            ctrl.welcome.title_label,
            ctrl.welcome.subtitle_label,
            ctrl.welcome.note_label,
            ctrl.ortho_card.title_label,
            ctrl.ortho_card.description_label,
            ctrl.ortho_card.status_label,
            ctrl.footer.left_label,
            ctrl.footer.hud_label,
            ctrl.footer.right_label,
        ]
        for w in widgets:
            all_strings.append(w.text)
            all_strings.append(w.tooltip)

        auditor = dqa.PhiF06UiAuditor()
        assert auditor.available is True
        for s in all_strings:
            if not s:
                continue
            for form in ("NFC", "NFD"):
                variant = unicodedata.normalize(form, s)
                assert not has_explicit_phi_text(variant), f"PHI/F06 hit on chrome string: {s!r}"
                auditor.scan_string(variant, widget_name=f"chrome.{case_key}.{form}")
            for secret in ("NGUYEN_VAN_AN", "0912345678", "0987654321", "CCCD079", "PHI_CANARY", "clinic_secret", "PatientName"):
                assert secret not in s, f"Secret {secret!r} leaked in chrome string: {s!r}"
        for spec in chrome.ALL_STUDIO_SHORTCUTS:
            auditor.scan_string(spec.label_vi, widget_name=f"shortcut.{spec.action_id}.label")
            auditor.scan_string(spec.tooltip_vi, widget_name=f"shortcut.{spec.action_id}.tip")
        if session.demo_bundle is not None:
            for extra_state in (
                chrome.compute_pdf_action_state(session, actor="codex"),
                chrome.compute_pdf_action_state(session, actor="dr_test", drilling_sequence_ready=False),
                chrome.compute_pdf_action_state(session, actor="dr_test", drilling_sequence_provider=None),
            ):
                for val in (extra_state.label_vi, extra_state.tooltip_vi, extra_state.block_reason_vi):
                    if val:
                        auditor.scan_string(val, widget_name=f"pdf.{case_key}")
        summary = auditor.summary()
        assert summary["passed"] is True, f"PhiF06UiAuditor failed: {summary}"
        assert summary["phi_violations_count"] == 0
        assert summary["f06_violations_count"] == 0
    finally:
        ctrl.dispose()


def test_modified_files_parse_cleanly_under_python39_ast() -> None:
    for rel in (
        "slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py",
        "tests/test_s3_ux_3_vision_p2_polish.py",
    ):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 9))
