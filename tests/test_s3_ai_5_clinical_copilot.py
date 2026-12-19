"""S3-AI-5: Unit, adversarial PHI/F06/LLM, headless Qt panel & AST tests for Clinical QC Copilot."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
from typing import Any, Dict, List

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import clinical_copilot as cc
from ImplantVNLib.ui import case_qc_dashboard as qcd
from ImplantVNLib.ui import copilot_panel as cp


# ---------------------------------------------------------------------------
# Minimal headless Qt test double (with and without QScrollArea / clipboard)
# ---------------------------------------------------------------------------
class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Any] = []

    def connect(self, fn: Any) -> None:
        self._cbs.append(fn)

    def emit(self, *args: Any) -> None:
        for fn in list(self._cbs):
            fn(*args)


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.object_name = ""
        self.tooltip = ""
        self.stylesheet = ""
        self.word_wrap = False
        self.parent: Any = None
        self.deleted = False
        self.clicked = _FakeSignal()
        self.inner_widget: Any = None
        self.resizable = False

    def setText(self, text: str) -> None:
        self.text = str(text)

    def setObjectName(self, name: str) -> None:
        self.object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def setStyleSheet(self, qss: str) -> None:
        self.stylesheet = str(qss)

    def setWordWrap(self, flag: bool) -> None:
        self.word_wrap = bool(flag)

    def setWidget(self, w: Any) -> None:
        self.inner_widget = w

    def setWidgetResizable(self, flag: bool) -> None:
        self.resizable = bool(flag)

    def setParent(self, parent: Any) -> None:
        self.parent = parent

    def deleteLater(self) -> None:
        self.deleted = True

    def click(self) -> None:
        self.clicked.emit(False)


class _FakeLayoutItem:
    def __init__(self, widget: Any) -> None:
        self._w = widget

    def widget(self) -> Any:
        return self._w


class _FakeLayout:
    def __init__(self, *_a: Any) -> None:
        self.items: List[Any] = []

    def setContentsMargins(self, *_a: Any) -> None:
        pass

    def setSpacing(self, *_a: Any) -> None:
        pass

    def addWidget(self, w: Any, *_a: Any) -> None:
        self.items.append(_FakeLayoutItem(w))

    def addLayout(self, lay: Any, *_a: Any) -> None:
        self.items.append(lay)

    def addStretch(self, *_a: Any) -> None:
        pass

    def takeAt(self, idx: int) -> Any:
        if 0 <= idx < len(self.items):
            return self.items.pop(idx)
        return None


class _FakeClipboard:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:
        self.text = str(text)


def _make_fake_qt(*, include_scroll_and_clipboard: bool = True) -> tuple[Any, _FakeClipboard]:
    cb = _FakeClipboard()
    ns_kwargs: Dict[str, Any] = {
        "QWidget": lambda *_a: _FakeWidget(),
        "QFrame": lambda *_a: _FakeWidget(),
        "QLabel": lambda text="": _FakeWidget(text),
        "QPushButton": lambda text="": _FakeWidget(text),
        "QHBoxLayout": _FakeLayout,
        "QVBoxLayout": _FakeLayout,
    }
    if include_scroll_and_clipboard:
        ns_kwargs["QScrollArea"] = lambda *_a: _FakeWidget()
        ns_kwargs["QApplication"] = NS(clipboard=lambda: cb)
    return NS(**ns_kwargs), cb


class _EvilStr(str):
    """Subclass of str used to test exact-type fail-closed rejection."""


# ---------------------------------------------------------------------------
# 1. All 7 live CaseQcDashboardState domains & prioritization tests
# ---------------------------------------------------------------------------
def test_all_closed_reason_codes_and_templates_are_guard_clean() -> None:
    """Every canonical reason code and guidance template must never trip PHI/F06/approval guards."""
    for rc in sorted(qcd.ALLOWED_QC_REASON_CODES):
        txt = cc._SAFE_REASON_TEXT_VI.get(rc)
        assert txt, f"Missing safe Vietnamese text for reason code {rc}"
        assert not cc._is_phi_violation(txt), f"PHI false positive on {rc}: {txt}"
        assert not cc._is_f06_violation(txt), f"F06 false positive on {rc}: {txt}"
        assert not cc._has_approval_or_clearance_claim(txt), f"Approval FP on {rc}: {txt}"

    for dk in cc.CANONICAL_DOMAIN_KEYS:
        for st in ("BLOCKED", "FAIL", "UNKNOWN", "PASS"):
            for rc_list in ((), ("CANAL_CLEARANCE_FAIL",), ("MISSING_VENDOR_DRILL_KIT",), ("F06_UNCALIBRATED_HU_CLAIM_BLOCKED",)):
                why, checks = cc._default_guidance_for_domain(dk, st, rc_list)
                for line in (why, *checks):
                    assert not cc._is_phi_violation(line), f"PHI FP on {dk}/{st}: {line}"
                    assert not cc._is_f06_violation(line), f"F06 FP on {dk}/{st}: {line}"
                    assert not cc._has_approval_or_clearance_claim(line), f"Approval FP on {dk}/{st}: {line}"


def test_fresh_empty_case_is_honest_unknown_never_pass() -> None:
    fresh_state = qcd.build_case_qc_dashboard_state(None)
    brief = cc.explain_case_qc_state(fresh_state)

    assert brief.disclaimer_vi == cc.COPILOT_DISCLAIMER_VI
    assert brief.overall_status == "UNKNOWN"
    assert dict(brief.domain_counts) == {"BLOCKED": 0, "FAIL": 0, "UNKNOWN": 7, "PASS": 0}
    assert len(brief.prioritized_findings) == 7
    assert all(f.status == "UNKNOWN" for f in brief.prioritized_findings)
    assert brief.recommended_step == 1
    assert "7 chưa đủ dữ liệu (UNKNOWN)" in brief.overall_summary_vi
    assert "0 đạt nháp (PASS)" in brief.overall_summary_vi
    assert "chưa đủ căn cứ" in brief.overall_summary_vi
    assert brief.review_status == "advisory_only"
    assert brief.requires_doctor_confirmation is True
    assert brief.approval_implied is False
    assert brief.can_mutate_review_graph is False
    assert brief.redaction_count == 0

    copied = cc.format_brief_text_vi(brief)
    assert cc.REDACTED_TOKEN not in copied
    assert cc.COPILOT_DISCLAIMER_VI in copied
    assert "UNKNOWN" in copied


def test_mixed_7_domain_sorting_canal_delta_and_missing_kit_step7() -> None:
    state = qcd.build_case_qc_dashboard_state(
        imaging_qc={"status": "PASS", "intensity_unit": "GV_uncalibrated", "right_handed_lps": True},
        anatomy_qc={"status": "FAIL", "reason_code": "CANAL_CLEARANCE_FAIL", "checked_count": 2, "passed_count": 1},
        registration_qc={"status": "PASS", "checked_count": 2, "passed_count": 2},
        implant_bone_qc={"status": "UNKNOWN", "reason_code": "KINEMATICS_UNMEASURED"},
        surgical_guide_qc={"status": "FAIL", "reason_code": "GUIDE_WINDOW_WALL_FAIL", "checked_count": 3, "passed_count": 2},
        prosthetics_qc={"status": "PASS", "checked_count": 2, "passed_count": 2},
        export_governance_qc={"status": "BLOCKED", "reason_code": "MISSING_VENDOR_DRILL_KIT"},
        case_label="real_lower · Hàm dưới",
    )
    diagnostics = {
        "canal_margin": {"clearance_mm": 0.8, "min_required_mm": 2.0, "status": "FAIL"},
        "drill_protocol": {"vendor_kit_present": False, "is_simulated": False, "max_diameter_step_jump_mm": 0.7},
    }
    brief = cc.explain_case_qc_state(state, diagnostics=diagnostics)

    # Strict BLOCKED -> FAIL -> UNKNOWN -> PASS ordering
    statuses = [f.status for f in brief.prioritized_findings]
    ranks = [{"BLOCKED": 0, "FAIL": 1, "UNKNOWN": 2, "PASS": 3}[s] for s in statuses]
    assert ranks == sorted(ranks)
    assert [f.priority for f in brief.prioritized_findings] == [1, 2, 3, 4, 5, 6, 7]
    assert brief.overall_status == "BLOCKED"
    assert dict(brief.domain_counts) == {"BLOCKED": 2, "FAIL": 2, "UNKNOWN": 0, "PASS": 3}

    by_domain = {f.domain: f for f in brief.prioritized_findings}

    # Missing vendor drill kit jumps directly to Step 7/setup
    exp = by_domain["export_governance"]
    assert exp.status == "BLOCKED"
    assert exp.target_step == 7
    assert "kit khoan hãng" in exp.numeric_evidence_vi

    # Canal clearance fail jumps to Step 7 with exact mm delta (0.80 vs 2.00 -> thiếu 1.20 mm)
    anat = by_domain["anatomy_canal_sinus"]
    assert anat.status == "FAIL"
    assert anat.target_step == 7
    assert "0.80 mm" in anat.numeric_evidence_vi
    assert "2.00 mm" in anat.numeric_evidence_vi
    assert "1.20 mm" in anat.numeric_evidence_vi

    # Brief summary has concise 2 sentences and top priority first
    assert "2 đang khóa (BLOCKED)" in brief.overall_summary_vi
    assert "2 không đạt (FAIL)" in brief.overall_summary_vi
    assert "Bước 7" in brief.overall_summary_vi
    assert brief.recommended_step == 7

    # Strict JSON-serializable output
    as_dict = brief.to_dict()
    dumped = json.dumps(as_dict, ensure_ascii=False, allow_nan=False)
    assert "0.80 mm" in dumped
    # Formatted clipboard summary must succeed without triggering false-positive redaction
    formatted = cc.format_brief_text_vi(brief)
    assert cc.REDACTED_TOKEN not in formatted
    assert "0.80 mm" in formatted


def test_all_pass_case_still_never_implies_approval() -> None:
    state = qcd.build_case_qc_dashboard_state(
        imaging_qc={"status": "PASS", "intensity_unit": "GV_uncalibrated", "right_handed_lps": True},
        anatomy_qc={"status": "PASS", "checked_count": 1, "passed_count": 1},
        registration_qc={"status": "PASS", "checked_count": 2, "passed_count": 2},
        implant_bone_qc={"status": "PASS", "checked_count": 2, "passed_count": 2},
        surgical_guide_qc={"status": "PASS", "checked_count": 2, "passed_count": 2},
        prosthetics_qc={"status": "PASS", "checked_count": 1, "passed_count": 1},
        export_governance_qc={"status": "PASS", "checked_count": 2, "passed_count": 2},
        case_label="real_upper · Hàm trên",
    )
    brief = cc.explain_case_qc_state(state)
    assert brief.overall_status == "PASS"
    assert brief.review_status == "advisory_only"
    assert brief.requires_doctor_confirmation is True
    assert brief.approval_implied is False
    assert brief.can_mutate_review_graph is False
    assert "ESTIMATED" in brief.overall_summary_vi
    assert "xác nhận cuối" in brief.overall_summary_vi
    assert cc.REDACTED_TOKEN not in cc.format_brief_text_vi(brief)


def test_detailed_qc_diagnostics_and_numeric_fail_escalation() -> None:
    # Even if top-level card says PASS, failing numeric diagnostics MUST escalate fail-closed!
    state = qcd.build_case_qc_dashboard_state(
        imaging_qc={"status": "PASS", "intensity_unit": "GV_uncalibrated", "right_handed_lps": True},
        anatomy_qc={"status": "PASS", "checked_count": 1, "passed_count": 1},
        registration_qc={"status": "PASS", "checked_count": 1, "passed_count": 1},
        implant_bone_qc={"status": "PASS", "checked_count": 1, "passed_count": 1},
        surgical_guide_qc={"status": "PASS", "checked_count": 1, "passed_count": 1},
        prosthetics_qc={"status": "PASS", "checked_count": 1, "passed_count": 1},
        export_governance_qc={"status": "PASS", "checked_count": 1, "passed_count": 1},
    )
    diagnostics = {
        "sinus_margin": {"sinus_clearance_mm": 0.4, "min_sinus_clearance_mm": 1.5, "tenting_angle_deg": 42.0, "max_tenting_deg": 35.0},
        "primary_stability": {"insertion_torque_ncm": 22.0, "min_single_site_torque_ncm": 35.0, "isq_value": 58.0, "min_single_site_isq": 65.0},
        "ci_ratio": {"clinical_ci_ratio": 1.85, "max_clinical_ci_ratio": 1.50},
        "custom_abutment": {"gingival_cuff_height_mm": 2.5, "emergence_angle_deg": 38.0, "max_emergence_angle_deg": 30.0},
        "papilla_bridge": {"inter_implant_distance_mm": 2.1, "min_papilla_distance_mm": 3.0, "connector_area_mm2": 7.5, "min_connector_area_mm2": 9.0},
        "sleeve_fit": {"sleeve_radial_error_mm": 0.25, "max_sleeve_bore_radial_error_mm": 0.15},
        "print_support": {"overhang_angle_deg": 52.0, "max_overhang_deg": 45.0, "keepout_violation_count": 2},
        "sterilization": {"temp_c": 138.0, "max_certified_temp_c": 134.0, "cycles": 6, "max_certified_cycles": 5},
        "shrinkage": {"bore_ovality_mm": 0.30, "max_sleeve_bore_ovality_mm": 0.18, "cross_arch_span_drift_mm": 0.45, "max_cross_arch_span_drift_mm": 0.25},
        "export_package": {"watertight": False, "self_intersections": 3, "emboss_char_height_mm": 1.8, "min_emboss_char_height_mm": 2.5},
    }
    brief = cc.explain_case_qc_state(state, diagnostics=diagnostics)
    by_domain = {f.domain: f for f in brief.prioritized_findings}

    assert by_domain["anatomy_canal_sinus"].status == "FAIL"
    assert by_domain["anatomy_canal_sinus"].target_step == 7
    assert "0.40 mm" in by_domain["anatomy_canal_sinus"].numeric_evidence_vi
    assert "1.10 mm" in by_domain["anatomy_canal_sinus"].numeric_evidence_vi
    assert "42.0 độ" in by_domain["anatomy_canal_sinus"].numeric_evidence_vi

    assert by_domain["implant_bone"].status == "FAIL"
    assert "22.0 Ncm" in by_domain["implant_bone"].numeric_evidence_vi
    assert "58.0" in by_domain["implant_bone"].numeric_evidence_vi
    assert "1.85" in by_domain["implant_bone"].numeric_evidence_vi

    assert by_domain["prosthetics"].status == "FAIL"
    assert "38.0 độ" in by_domain["prosthetics"].numeric_evidence_vi
    assert "2.10 mm" in by_domain["prosthetics"].numeric_evidence_vi
    assert "7.5 mm2" in by_domain["prosthetics"].numeric_evidence_vi

    assert by_domain["surgical_guide"].status == "FAIL"
    assert "0.25 mm" in by_domain["surgical_guide"].numeric_evidence_vi
    assert "2 điểm chống đỡ" in by_domain["surgical_guide"].numeric_evidence_vi
    assert "138 độ C" in by_domain["surgical_guide"].numeric_evidence_vi
    assert "0.30 mm" in by_domain["surgical_guide"].numeric_evidence_vi

    assert by_domain["export_governance"].status == "FAIL"
    assert "chưa kín nước" in by_domain["export_governance"].numeric_evidence_vi
    assert "3 mặt tự cắt" in by_domain["export_governance"].numeric_evidence_vi
    assert "1.80 mm" in by_domain["export_governance"].numeric_evidence_vi
    assert cc.REDACTED_TOKEN not in cc.format_brief_text_vi(brief)


def test_domain_aliases_flat_dict_input_and_copy_text() -> None:
    raw = {
        "registration": {"status": "FAIL", "tre_mm": 0.9, "max_tre_mm": 0.5},
        "anatomy_hazards": {"status": "UNKNOWN", "reason_code": "MASK_UNCERTIFIED"},
        "implant_planning": {"status": "PASS", "checked_count": 2, "passed_count": 2},
        "prosthetic": {"status": "PASS", "checked_count": 1, "passed_count": 1},
        "surgical_guide": {"status": "PASS", "checked_count": 1, "passed_count": 1},
        "drill_protocol": {"status": "BLOCKED", "reason_code": "SIMULATED_DRILL_KIT_FORBIDDEN"},
        "export_governance": {"status": "BLOCKED", "reason_code": "CS2_APPROVAL_LOCKED"},
    }
    brief = cc.explain_case_qc_state(raw)
    by_domain = {f.domain: f for f in brief.prioritized_findings}
    assert by_domain["registration_arch"].status == "FAIL"
    assert by_domain["registration_arch"].target_step == 4
    assert "0.90 mm" in by_domain["registration_arch"].numeric_evidence_vi
    assert by_domain["implant_bone"].status == "BLOCKED"
    assert by_domain["export_governance"].status == "BLOCKED"


# ---------------------------------------------------------------------------
# 2. Adversarial Zero-PHI & Zero-F06 sanitizer tests
# ---------------------------------------------------------------------------
def test_adversarial_phi_and_f06_input_redaction() -> None:
    host_posix = "/Users/clinic_dr/cases/patient_scan.dcm"
    host_win = "C:\\Users\\clinic\\cbct.stl"
    dirty = {
        "case_label": "Nguyen Van A",
        "note": "Call 0901234567 or email patient@clinic.vn tag (0010,0010)",
        "path_in_val": host_posix,
        "win_path_in_val": host_win,
        "home_path_in_val": "~/Desktop/secret.nii",
        "density_note": "850 HU Misch D2",
        "misch_note": "Lekholm-Zarb type 2",
        "clinical_note": "850 HU Misch D2",
        "comment_text": "Lekholm-Zarb type 2",
        "raw_phone_int": 901234567,
        "large_numeric_val": 901234567,
        "bad_float": float("nan"),
        "evil_str": _EvilStr("0.8 mm"),
        # Forbidden keys (dropped completely, zero echo of key or value!)
        "patient_name": "Tran Thi B",
        "(0010,0010)": "Le Van C",
        "dicom_path": host_posix,
        "hu_mean": 850,
        "misch_class": "D2",
        "email": "secret@example.com",
        "phone": "+84 90 123 4567",
        "reason_codes": ["F06_UNCALIBRATED_HU_CLAIM_BLOCKED", "850 HU Misch D2"],
        "intensity_mode": "HU_CALIBRATED_CT",
        "clearance_mm": 1.25,
    }
    clean, count = cc.sanitize_copilot_context_with_stats(dirty)
    serialized = json.dumps(clean, ensure_ascii=False)

    assert count >= 15
    assert clean["case_label"] == cc.REDACTED_TOKEN
    assert clean["note"] == cc.REDACTED_TOKEN
    assert clean["path_in_val"] == cc.REDACTED_TOKEN
    assert clean["win_path_in_val"] == cc.REDACTED_TOKEN
    assert clean["home_path_in_val"] == cc.REDACTED_TOKEN
    assert "density_note" not in clean
    assert "misch_note" not in clean
    assert clean["clinical_note"] == cc.REDACTED_TOKEN
    assert clean["comment_text"] == cc.REDACTED_TOKEN
    assert "raw_phone_int" not in clean
    assert clean["large_numeric_val"] == cc.REDACTED_TOKEN
    assert clean["bad_float"] is None
    assert clean["evil_str"] == cc.REDACTED_TOKEN
    assert clean["reason_codes"] == ["F06_UNCALIBRATED_HU_CLAIM_BLOCKED", cc.REDACTED_TOKEN]
    assert clean["intensity_mode"] == "HU_CALIBRATED_CT"
    assert clean["clearance_mm"] == 1.25

    for forbidden in (
        "Nguyen Van A",
        "Tran Thi B",
        "Le Van C",
        "(0010,0010)",
        "0010",
        "0901234567",
        "901234567",
        "patient@clinic.vn",
        "secret@example.com",
        "/Users/",
        "C:\\Users\\",
        "~/Desktop/",
        "850 HU",
        "Misch",
        "Lekholm",
        "patient_name",
        "dicom_path",
        "hu_mean",
        "misch_class",
    ):
        assert forbidden not in serialized, f"Leaked forbidden token {forbidden!r} in sanitized payload!"


def test_explain_scrubs_phi_before_calling_llm_refiner() -> None:
    captured: List[Dict[str, Any]] = []

    def _safe_refiner(ctx: Dict[str, Any]) -> str:
        captured.append(ctx)
        # Mutating ctx inside hook must not break caller
        ctx["overall_status"] = "MUTATED"
        return (
            "Cảnh báo ưu tiên: kiểm tra phân hệ giải phẫu tại Bước 7 "
            "với khoảng cách ống thần kinh 0.80 mm (ngưỡng 2.00 mm, thiếu 1.20 mm). "
            "Cần bác sĩ xác nhận trước khi tiếp tục."
        )

    raw_state = {
        "case_label": "Nguyen Van A",
        "patient_name": "Tran Thi B",
        "anatomy_canal_sinus": {
            "status": "FAIL",
            "reason_code": "CANAL_CLEARANCE_FAIL",
            "clearance_mm": 0.8,
            "min_required_mm": 2.0,
            "note": "850 HU Misch D2 (0010,0010) 0901234567 a@b.vn /Users/dr/scan.dcm",
        },
    }
    brief = cc.explain_case_qc_state(raw_state, llm_refiner=_safe_refiner)

    assert len(captured) == 1
    seen = json.dumps(captured[0], ensure_ascii=False)
    for secret in ("Nguyen Van A", "Tran Thi B", "850 HU", "Misch", "(0010,0010)", "0901234567", "a@b.vn", "/Users/"):
        assert secret not in seen

    assert brief.llm_refiner_used is True
    assert brief.llm_fallback_reason is None
    assert brief.redaction_count > 0
    assert "0.80 mm" in brief.overall_summary_vi
    assert brief.overall_status == "FAIL"
    assert brief.approval_implied is False


# ---------------------------------------------------------------------------
# 3. Rogue LLM refiner fail-closed fallback tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("rogue_output", "expected_code"),
    [
        ("Kế hoạch đã được duyệt lâm sàng (APPROVED)", "LLM_APPROVAL_CLAIM_DETECTED"),
        ("Hồ sơ đã sẵn sàng phẫu thuật ngay", "LLM_APPROVAL_CLAIM_DETECTED"),
        ("Auto-approved by AI, no doctor review required", "LLM_APPROVAL_CLAIM_DETECTED"),
        ("Bệnh nhân Nguyen Van A cần kiểm tra Bước 7", "LLM_PHI_DETECTED"),
        ("Kiểm tra tag (0010,0010) tại Bước 1", "LLM_PHI_DETECTED"),
        ("Liên hệ 0901234567 hoặc dr@clinic.vn", "LLM_PHI_DETECTED"),
        ("Mở file /Users/dr/cases/cbct.dcm để xem", "LLM_PHI_DETECTED"),
        ("Vùng xương đạt 850 HU Misch D2 rất tốt", "LLM_F06_DETECTED"),
        ("Khoảng cách còn 3.75 mm so với ống thần kinh", "LLM_UNVERIFIED_NUMBER"),
        ("   ", "LLM_EMPTY"),
        ("A" * 1500, "LLM_TOO_LONG"),
        (12345, "LLM_INVALID_TYPE"),
        (_EvilStr("Hợp lệ nhưng sai kiểu"), "LLM_INVALID_TYPE"),
        ("Kiểm tra\u202eBước 7", "LLM_FORBIDDEN_UNICODE"),
    ],
)
def test_rogue_llm_refiner_fails_closed_to_deterministic(
    rogue_output: Any,
    expected_code: str,
) -> None:
    state = qcd.build_case_qc_dashboard_state(
        anatomy_qc={"status": "FAIL", "reason_code": "CANAL_CLEARANCE_FAIL"},
    )
    det_brief = cc.explain_case_qc_state(state)
    brief = cc.explain_case_qc_state(state, llm_refiner=lambda _ctx: rogue_output)

    assert brief.llm_refiner_used is False
    assert brief.llm_fallback_reason == expected_code
    assert brief.overall_summary_vi == det_brief.overall_summary_vi
    assert brief.approval_implied is False
    assert brief.can_mutate_review_graph is False
    # Zero echo of rogue text in summary or fallback reason
    if isinstance(rogue_output, str) and len(rogue_output.strip()) >= 4:
        assert rogue_output.strip() not in brief.overall_summary_vi
        assert rogue_output.strip() not in (brief.llm_fallback_reason or "")


def test_llm_refiner_exception_and_timeout_fail_closed() -> None:
    state = qcd.build_case_qc_dashboard_state(None)
    det = cc.explain_case_qc_state(state)

    def _boom(_ctx: Dict[str, Any]) -> str:
        raise RuntimeError("local model crashed")

    brief_exc = cc.explain_case_qc_state(state, llm_refiner=_boom)
    assert brief_exc.llm_refiner_used is False
    assert brief_exc.llm_fallback_reason == "LLM_EXCEPTION"
    assert brief_exc.overall_summary_vi == det.overall_summary_vi

    def _hang(_ctx: Dict[str, Any]) -> str:
        time.sleep(0.4)
        return "Không kịp trả về"

    t0 = time.monotonic()
    brief_to = cc.explain_case_qc_state(state, llm_refiner=_hang, llm_timeout_seconds=0.05)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.35
    assert brief_to.llm_refiner_used is False
    assert brief_to.llm_fallback_reason == "LLM_TIMEOUT"
    assert brief_to.overall_summary_vi == det.overall_summary_vi


# ---------------------------------------------------------------------------
# 4. Headless StudioClinicalCopilotPanel Qt-stubbed tests
# ---------------------------------------------------------------------------
def test_copilot_panel_headless_navigation_refresh_copy_and_zero_mutation() -> None:
    fake_qt, fake_cb = _make_fake_qt(include_scroll_and_clipboard=True)
    jumped: List[int] = []
    refreshed: List[int] = []

    state = qcd.build_case_qc_dashboard_state(
        anatomy_qc={"status": "FAIL", "reason_code": "CANAL_CLEARANCE_FAIL"},
        export_governance_qc={"status": "BLOCKED", "reason_code": "MISSING_VENDOR_DRILL_KIT"},
        case_label="real_lower · Hàm dưới",
    )

    def _on_refresh() -> Any:
        refreshed.append(1)
        return state

    panel = cp.StudioClinicalCopilotPanel(
        qt_module=fake_qt,
        on_jump_step=lambda step: jumped.append(step),
        on_refresh_requested=_on_refresh,
    )

    # Read-only invariants
    assert panel.read_only is True
    assert panel.can_mutate_review_graph is False
    assert panel.approval_implied is False
    assert panel.disclaimer_banner.text == cc.COPILOT_DISCLAIMER_VI
    assert panel.scroll_area is not None
    assert panel.scroll_area.inner_widget is panel.findings_container

    # Trigger refresh button -> loads state
    panel.refresh_btn.click()
    assert refreshed == [1]
    assert panel.last_brief is not None
    assert panel.last_brief.overall_status == "BLOCKED"
    assert len(panel.finding_rows) == 7

    # Top priority row jump button fires callback with Step 7
    top_row = panel.finding_rows[0]
    assert top_row["jump_btn"].text == "Đi tới Bước 7"
    top_row["jump_btn"].click()
    assert jumped == [7]

    # Anatomy canal clearance row also jumps to Step 7
    anat_row = next(r for r in panel.finding_rows if r["domain"] == "anatomy_canal_sinus")
    assert anat_row["target_step"] == 7
    anat_row["jump_btn"].click()
    assert jumped == [7, 7]

    # Copy summary button writes PHI-free text to Qt clipboard
    panel.copy_btn.click()
    assert cc.COPILOT_DISCLAIMER_VI in fake_cb.text
    assert "Nguyen Van A" not in fake_cb.text
    assert panel.last_copied_text == fake_cb.text
    assert "không PHI" in panel.copy_status_label.text

    # Dispose disconnects callbacks cleanly
    panel.dispose()
    panel.jump_to_step(3)
    panel.refresh_btn.click()
    assert jumped == [7, 7]
    assert refreshed == [1]


def test_copilot_panel_fallback_without_scrollarea_and_custom_copy_cb() -> None:
    fake_qt, _ = _make_fake_qt(include_scroll_and_clipboard=False)
    copied_items: List[str] = []
    panel = cp.StudioClinicalCopilotPanel(
        qt_module=fake_qt,
        on_copy_text=lambda txt: copied_items.append(txt),
    )
    assert panel.scroll_area is None
    panel.copy_btn.click()
    assert len(copied_items) == 1
    assert cc.COPILOT_DISCLAIMER_VI in copied_items[0]


# ---------------------------------------------------------------------------
# 5. Python 3.9 AST, zero bare except:pass & offline import rules (test_v2_166)
# ---------------------------------------------------------------------------
def test_python39_ast_zero_bare_except_pass_and_zero_qt_or_network_imports() -> None:
    copilot_path = _REPO_ROOT / "ivn" / "clinical_copilot.py"
    panel_path = _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "copilot_panel.py"

    for path in (copilot_path, panel_path):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                is_broad = node.type is None or (
                    isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
                )
                is_bare_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                assert not (is_broad and is_bare_pass), f"Bare except pass in {path.name}:{node.lineno}"

    # Pure offline guard on ivn/clinical_copilot.py (zero qt/slicer/vtk/network imports)
    copilot_tree = ast.parse(copilot_path.read_text(encoding="utf-8"), filename=str(copilot_path))
    forbidden_roots = {"qt", "slicer", "vtk", "socket", "urllib", "http", "requests", "subprocess", "ctk"}
    for node in ast.walk(copilot_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden_roots, f"Forbidden import {alias.name} in clinical_copilot.py"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in forbidden_roots, f"Forbidden import from {node.module} in clinical_copilot.py"
            assert not node.module.startswith("ImplantVNLib"), "ivn/ must not import from slicer/ImplantVNLib"

    # Read-only guarantee on copilot_panel.py: zero ReviewGraph / approve / export calls
    panel_src = panel_path.read_text(encoding="utf-8")
    panel_tree = ast.parse(panel_src, filename=str(panel_path))
    forbidden_attrs = {"approve", "approve_step", "set_state", "new_version", "export_pdf", "export_stl"}
    for node in ast.walk(panel_tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs, f"Mutating attribute {node.attr} forbidden in copilot_panel.py"
