"""V2-106 tests: DIBIX Studio 7-domain Case QC Readiness Dashboard & Windows Workstation Diagnostic Packager.

Covers:
1. Pure-Python 7-domain Case QC state engine (``QcDomainCard``, ``CaseQcDashboardState``,
   ``build_case_qc_dashboard_state``, ``serialize_case_qc_dashboard``,
   ``format_dashboard_summary_vi``) and canonical step navigation (1..9).
2. Strict F06 invariant (CBCT uncalibrated GV never claims calibrated HU; forged
   or conflicting CBCT HU/Misch claims fail-closed to ``BLOCKED``).
3. Adversarial tampering: frozen dataclass immutability, subclasses, ``EvilStr``
   keys in ``__dict__``, ``dict`` subclasses, ``validate`` shadowing, forged
   ``PASS`` status/counts/severity/reasons, ``L7``/clearance spoofing, and
   ``allow_nan=False`` JSON serialization.
4. Zero-echo PHI / DICOM PS3.15 (all ``ivn/case_store.py`` forbidden tags,
   ``MRN``/``DOB``/``SSN``/``CCCD``/``CMND``/``SDT``, ``>=9`` digits after
   stripping ``[\\s_.:;|-]``, NFD Vietnamese ``Bệnh nhân``/``Ngày sinh``/``Họ và tên``)
   + F06 (``HU``/``H_U``/``GV_850``/``D2``/``Misch``/``Lekholm``/``Zarb``/
   ``Hounsfield``/``density``/``mật độ xương``) rejection vs legitimate Vietnamese
   labels (``"Hàm dưới"``, ``"Hàm trên"``, ``"huấn_luyện_mô_hình"``,
   ``"thu_nghiem_1"``, ``"IMP-46"``) in both NFC and NFD.
5. ``StudioCaseQcDashboard`` Qt widget (offline ``RuntimeError``, fake-Qt card
   rendering, 1-click step navigation, refresh, ``dispose()`` GC safety),
   ``studio_chrome.build_studio_qc_badge_text(state)`` append-only helper, and
   100% ``ReviewGraph`` immutability.
6. ``scripts/dibix_windows_package_check.py`` launcher UTF-8/safe-token/branding
   audit, entrypoint AST & ``DITHABI / DIBIX Studio`` verification, hardware tier
   classification (``GPU_ACCELERATED``, ``CPU_CHAIRSIDE``, ``UNDER_SPEC``),
   non-Windows ``platform_verified_windows: False`` honesty, and zero PII/path leaks.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import FrozenInstanceError, replace
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Optional
import unicodedata
import weakref

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Guard only when running in a minimal stdlib+numpy host lacking pydicom;
# in .venv and PythonSlicer pydicom is installed so this branch never runs.
if importlib.util.find_spec("pydicom") is None:
    _stub_pydicom = ModuleType("pydicom")
    _stub_pydicom.__path__ = []  # type: ignore[attr-defined]
    _stub_errors = ModuleType("pydicom.errors")
    _stub_errors.InvalidDicomError = Exception  # type: ignore[attr-defined]
    _stub_multival = ModuleType("pydicom.multival")
    _stub_multival.MultiValue = list  # type: ignore[attr-defined]
    _stub_pydicom.errors = _stub_errors  # type: ignore[attr-defined]
    _stub_pydicom.multival = _stub_multival  # type: ignore[attr-defined]
    sys.modules["pydicom"] = _stub_pydicom
    sys.modules["pydicom.errors"] = _stub_errors
    sys.modules["pydicom.multival"] = _stub_multival

from ImplantVNLib.branding import DEFAULT_BRAND  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate  # noqa: E402
from ImplantVNLib.ui import case_qc_dashboard as qcd  # noqa: E402
from ImplantVNLib.ui import studio_chrome as chrome  # noqa: E402
from ivn.bone_quality import reject_quantitative_density  # noqa: E402
from scripts import dibix_windows_package_check as win_pkg  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight fake Qt runtime for headless widget tests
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
    def __init__(self, text: Any = "") -> None:
        self._text = str(text) if isinstance(text, str) else ""
        self._object_name = ""
        self._tooltip = ""
        self._visible = True
        self._enabled = True
        self._checkable = False
        self._checked = False
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()

    @property
    def text(self) -> str:
        return self._text

    def setText(self, text: str) -> None:
        self._text = str(text)

    def setObjectName(self, name: str) -> None:
        self._object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self._tooltip = str(tip)

    def setVisible(self, vis: bool) -> None:
        self._visible = bool(vis)

    def setEnabled(self, en: bool) -> None:
        self._enabled = bool(en)

    def setWordWrap(self, _flag: bool) -> None:
        pass

    def setFixedHeight(self, _h: int) -> None:
        pass

    def setCheckable(self, flag: bool) -> None:
        self._checkable = bool(flag)

    def setChecked(self, flag: bool) -> None:
        self._checked = bool(flag)

    def click(self) -> None:
        self.clicked.emit(self._checked)


class _FakeLayout:
    def __init__(self, _parent: Any = None) -> None:
        self.items: List[Any] = []

    def setContentsMargins(self, *_args: Any) -> None:
        pass

    def setSpacing(self, _val: int) -> None:
        pass

    def addWidget(self, w: Any, *_args: Any) -> None:
        self.items.append(w)

    def addLayout(self, lay: Any) -> None:
        self.items.append(lay)

    def addStretch(self, _s: int = 1) -> None:
        pass


def _fake_qt() -> Any:
    return SimpleNamespace(
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )


class _EvilStr(str):
    """Adversarial str subclass overriding __str__."""

    def __str__(self) -> str:
        return "PatientName: NGUYEN VAN A"


class _BenignLookingEvilStr(str):
    """str subclass whose base value is identical to a clean string."""


class _EvilDict(dict):
    """Adversarial dict subclass."""


def _make_all_pass_kwargs() -> Dict[str, Any]:
    return {
        "imaging_qc": {
            "status": "PASS",
            "intensity_unit": "GV_uncalibrated",
            "allows_misch_hu_classification": False,
            "requires_cbct_gv_disclaimer": True,
            "right_handed_lps": True,
        },
        "anatomy_qc": {"status": "PASS", "checked_count": 2, "passed_count": 2},
        "registration_qc": {"status": "PASS", "checked_count": 2, "passed_count": 2},
        "implant_bone_qc": {"status": "PASS", "checked_count": 3, "passed_count": 3, "target_ids": ("IMP-46",)},
        "surgical_guide_qc": {"status": "PASS", "checked_count": 4, "passed_count": 4},
        "prosthetics_qc": {"status": "PASS", "checked_count": 3, "passed_count": 3},
        "export_governance_qc": {"status": "PASS", "checked_count": 2, "passed_count": 2},
    }


# ===========================================================================
# 1. Canonical 7 Clinical Domains, Step Mapping & Lattice Reduction
# ===========================================================================
def test_01_canonical_domains_and_step_navigation_mapping() -> None:
    assert qcd.QC_DOMAIN_KEYS == (
        "imaging_f06",
        "anatomy_canal_sinus",
        "registration_arch",
        "implant_bone",
        "surgical_guide",
        "prosthetics",
        "export_governance",
    )
    expected_map = {
        "imaging_f06": 1,
        "anatomy_canal_sinus": 3,
        "registration_arch": 4,
        "implant_bone": 7,
        "surgical_guide": 7,
        "prosthetics": 6,
        "export_governance": 9,
    }
    assert dict(qcd.QC_DOMAIN_STEP_MAP) == expected_map
    for dk, step_id in expected_map.items():
        assert qcd.resolve_domain_target_step(dk) == step_id
        assert type(qcd.resolve_domain_target_step(dk)) is int

    for bad_key in ("", "unknown_domain", None, 1, True, _BenignLookingEvilStr("imaging_f06")):
        with pytest.raises(qcd.CaseQcDashboardError):
            qcd.resolve_domain_target_step(bad_key)


def test_02_empty_and_loaded_session_defaults_and_governance_invariants() -> None:
    empty = qcd.build_case_qc_dashboard_state(None)
    empty.validate()
    assert empty.overall_status == "UNKNOWN"
    assert empty.case_label == "Chưa mở ca"
    assert empty.pathway_label_vi == "Chưa xác định"
    assert empty.workflow_mode == "empty"
    assert empty.intensity_mode == "UNKNOWN"
    assert empty.recommended_step_id == 1
    assert empty.evidence_tier == "ESTIMATED"
    assert empty.review_mode == "draft_ai"
    assert empty.requires_doctor_confirmation is True
    assert empty.phi_free is True
    assert empty.unknown_domains == qcd.QC_DOMAIN_KEYS
    assert empty.passed_domains == ()
    assert empty.failing_domains == ()
    assert empty.blocking_domains == ()
    assert empty.step_navigation_map == dict(qcd.QC_DOMAIN_STEP_MAP)

    # All-PASS draft state NEVER claims L7 or clinical clearance
    all_pass = qcd.build_case_qc_dashboard_state(
        None,
        case_label="Hàm dưới",
        **_make_all_pass_kwargs(),
    )
    all_pass.validate()
    assert all_pass.overall_status == "PASS"
    assert all_pass.intensity_mode == "GV_UNCALIBRATED"
    assert all_pass.card("imaging_f06").f06_calibrated_hu is False
    assert all_pass.recommended_step_id == 9
    assert all_pass.evidence_tier == "ESTIMATED"
    assert all_pass.review_mode == "draft_ai"
    assert all_pass.requires_doctor_confirmation is True
    assert all_pass.phi_free is True

    payload = qcd.serialize_case_qc_dashboard(all_pass)
    assert payload["overall_status"] == "PASS"
    assert payload["clinical_clearance_claimed"] is False
    assert payload["maturity_claim_l7"] is False
    assert payload["evidence_tier"] == "ESTIMATED"
    assert payload["review_mode"] == "draft_ai"
    assert payload["requires_doctor_confirmation"] is True
    assert payload["phi_free"] is True
    assert payload["domain_counts"] == {"PASS": 7, "FAIL": 0, "UNKNOWN": 0, "BLOCKED": 0, "total": 7}
    raw_json = qcd.dumps_case_qc_dashboard_json(all_pass)
    parsed = json.loads(raw_json)
    assert parsed["cards"][3]["target_ids"] == ["IMP-46"]


def test_03_overall_status_lattice_algebra() -> None:
    assert qcd.compute_overall_qc_status(["PASS", "PASS"]) == "PASS"
    assert qcd.compute_overall_qc_status(["PASS", "UNKNOWN", "PASS"]) == "UNKNOWN"
    assert qcd.compute_overall_qc_status(["PASS", "UNKNOWN", "FAIL"]) == "FAIL"
    assert qcd.compute_overall_qc_status(["PASS", "FAIL", "BLOCKED", "UNKNOWN"]) == "BLOCKED"

    with pytest.raises(qcd.CaseQcDashboardError):
        qcd.compute_overall_qc_status([])
    for bad in ("L7", "APPROVED", "CLEARED", None, _BenignLookingEvilStr("PASS")):
        with pytest.raises(qcd.CaseQcDashboardError):
            qcd.compute_overall_qc_status([bad])  # type: ignore[list-item]

    # Recommended step follows highest priority (BLOCKED -> FAIL -> UNKNOWN -> 9)
    kw = _make_all_pass_kwargs()
    kw["prosthetics_qc"] = {"status": "UNKNOWN", "reason_code": "PROSTHETIC_NOT_BUILT"}
    kw["registration_qc"] = {"status": "FAIL", "reason_code": "REGISTRATION_TRE_FAIL"}
    st_fail = qcd.build_case_qc_dashboard_state(None, **kw)
    assert st_fail.overall_status == "FAIL"
    assert st_fail.failing_domains == ("registration_arch",)
    assert st_fail.unknown_domains == ("prosthetics",)
    assert st_fail.recommended_step_id == 4

    kw["export_governance_qc"] = {"status": "BLOCKED", "reason_code": "CS2_APPROVAL_LOCKED"}
    st_blk = qcd.build_case_qc_dashboard_state(None, **kw)
    assert st_blk.overall_status == "BLOCKED"
    assert st_blk.blocking_domains == ("export_governance",)
    assert st_blk.recommended_step_id == 9


# ===========================================================================
# 2. F06 Invariant Tests (CBCT GV vs Calibrated CT HU)
# ===========================================================================
def test_04_f06_invariant_blocks_any_calibrated_hu_claim_on_cbct() -> None:
    # 1. Legitimate CBCT uncalibrated GV -> PASS with f06_calibrated_hu=False
    cbct_ok = qcd.build_case_qc_dashboard_state(
        None,
        imaging_qc={
            "modality": "CT",
            "vendor_family": "carestream",
            "is_cbct_device": True,
            "intensity_unit": "GV_uncalibrated",
            "allows_misch_hu_classification": False,
            "requires_cbct_gv_disclaimer": True,
            "right_handed_lps": True,
        },
    )
    img_ok = cbct_ok.card("imaging_f06")
    assert img_ok.status == "PASS"
    assert img_ok.f06_calibrated_hu is False
    assert img_ok.reason_codes == ("DICOM_GV_UNCALIBRATED_LABELED",)
    assert cbct_ok.intensity_mode == "GV_UNCALIBRATED"
    reject_quantitative_density(qcd.format_dashboard_summary_vi(cbct_ok))

    # 2. Adversarial attempts to claim calibrated HU or Misch on CBCT / unverified scans -> BLOCKED!
    contradictory_payloads = [
        {"is_cbct_device": True, "intensity_unit": "HU_calibrated_CT", "modality": "CT", "rescale_type": "HU"},
        {"vendor_family": "planmeca", "intensity_unit": "HU_calibrated_CT", "modality": "CT", "rescale_type": "HU"},
        {"modality": "MR", "intensity_unit": "HU_calibrated_CT", "rescale_type": "HU"},
        {"modality": "CT", "rescale_type": "US", "phantom_calibrated": False, "intensity_unit": "HU_calibrated_CT"},
        {"intensity_unit": "GV_uncalibrated", "f06_calibrated_hu": True},
        {"intensity_unit": "GV_uncalibrated", "allows_misch_hu_classification": True},
        {"intensity_unit": "GV_uncalibrated", "requires_cbct_gv_disclaimer": False},
        {"calibration_reason_code": "NON_ASCII_MANUFACTURER_UNVERIFIED", "intensity_unit": "HU_calibrated_CT"},
        {"modality": "CT"},  # No HU proof at all when paired with f06_calibrated_hu=True below
    ]
    contradictory_payloads[-1]["f06_calibrated_hu"] = True

    for bad_img in contradictory_payloads:
        st = qcd.build_case_qc_dashboard_state(None, imaging_qc=bad_img)
        card = st.card("imaging_f06")
        assert card.status == "BLOCKED"
        assert card.f06_calibrated_hu is False
        assert card.reason_codes == ("F06_UNCALIBRATED_HU_CLAIM_BLOCKED",)
        assert st.intensity_mode == "F06_BLOCKED"
        assert st.overall_status == "BLOCKED"
        reject_quantitative_density(qcd.format_dashboard_summary_vi(st))

    # 3. Verified fan-beam CT with explicit HU tag & zero CBCT flags -> PASS with f06_calibrated_hu=True
    ct_hu = qcd.build_case_qc_dashboard_state(
        None,
        imaging_qc={
            "modality": "CT",
            "rescale_type": "HU",
            "vendor_family": "unknown",
            "is_cbct_device": False,
            "phantom_calibrated": False,
            "intensity_unit": "HU_calibrated_CT",
            "allows_misch_hu_classification": True,
            "requires_cbct_gv_disclaimer": False,
            "right_handed_lps": True,
        },
    )
    assert ct_hu.card("imaging_f06").status == "PASS"
    assert ct_hu.card("imaging_f06").f06_calibrated_hu is True
    assert ct_hu.card("imaging_f06").reason_codes == ("DICOM_CALIBRATED_CT_HU",)
    assert ct_hu.intensity_mode == "HU_CALIBRATED_CT"
    reject_quantitative_density(qcd.format_dashboard_summary_vi(ct_hu))


# ===========================================================================
# 3. Zero-Echo PHI / DICOM PS3.15 + F06 Guard & Vietnamese Cleanliness
# ===========================================================================
@pytest.mark.parametrize(
    "clean_label",
    [
        "Hàm dưới",
        "Hàm trên",
        "Hai hàm",
        "Chưa mở ca",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "IMP-46",
        "real_lower · Hàm dưới",
        "real_upper · Hàm trên",
        "Ca phòng khám · Hàm dưới",
    ],
)
def test_05_legitimate_vietnamese_and_technical_labels_pass_nfc_and_nfd(clean_label: str) -> None:
    for form in ("NFC", "NFD"):
        variant = unicodedata.normalize(form, clean_label)
        assert qcd.validate_qc_label(variant, field_name="test_clean") == variant
        st = qcd.build_case_qc_dashboard_state(None, case_label=variant)
        st.validate()
        assert st.case_label == variant


@pytest.mark.parametrize(
    ("adversarial_label", "secret_probe"),
    [
        # DICOM PS3.15 forbidden identifier tags (CamelCase, snake_case, camelCase-embedded, hex tag)
        ("PatientName=NGUYEN_VAN_AN", "NGUYEN_VAN_AN"),
        ("PatientID:PAT-7788", "PAT-7788"),
        ("PatientBirthDate_1982", "PatientBirthDate"),
        ("OtherPatientNames_TRAN", "OtherPatientNames"),
        ("AccessionNumber_ACC42", "AccessionNumber"),
        ("StudyID_ST99", "StudyID"),
        ("StudyDate_Yesterday", "StudyDate"),
        ("InstitutionName_SaiGonClinic", "SaiGonClinic"),
        ("ReferringPhysicianName_DrLe", "ReferringPhysicianName"),
        ("MedicalRecordLocator_Loc1", "MedicalRecordLocator"),
        ("DeviceSerialNumber_SN88", "DeviceSerialNumber"),
        ("PerformingPhysicianName_DrB", "PerformingPhysicianName"),
        ("patient_birth_time_noon", "patient_birth_time"),
        ("myPatientAddressField", "PatientAddress"),
        ("(0010,0010) SECRET_PATIENT", "SECRET_PATIENT"),
        ("(0008,0050) SECRET_ACC", "SECRET_ACC"),
        # Short PHI markers
        ("MRN: 88421", "88421"),
        ("DOB=1991", "1991"),
        ("SSN-9991", "9991"),
        ("CCCD_VN_01", "CCCD_VN_01"),
        ("CMND_OLD_2", "CMND_OLD_2"),
        ("SDT_KHACH", "SDT_KHACH"),
        ("SĐT: liên hệ", "SĐT"),
        ("BN_PHONG_KHAM", "BN_PHONG_KHAM"),
        ("clinicMrnTag", "clinicMrnTag"),
        ("userDobField", "userDobField"),
        # NFD & NFC Vietnamese PHI phrases
        (unicodedata.normalize("NFD", "Bệnh nhân Lê Minh Tâm"), "Tâm"),
        (unicodedata.normalize("NFC", "Bệnh nhân Lê Minh Tâm"), "Tâm"),
        (unicodedata.normalize("NFD", "Ngày sinh: mười hai"), "mười"),
        (unicodedata.normalize("NFD", "Họ và tên: Phạm Quốc"), "Phạm"),
        ("benh_nhan_ẩn_danh", "benh_nhan"),
        ("ho_va_ten_khach", "ho_va_ten"),
        ("ngay_sinh_khach", "ngay_sinh"),
        # >= 9 digits after stripping [\s_.:;|-]
        ("091234567", "091234567"),
        ("091-234-5678", "091-234-5678"),
        ("079_201_004_321", "079_201_004_321"),
        ("12.34.56.78.9", "12.34.56.78.9"),
        ("123:456;789", "123:456;789"),
        ("123|456|789", "123|456|789"),
        ("987 654 321", "987 654 321"),
        ("+84 912 345 67", "912"),
        ("1984-07-19", "1984-07-19"),
        ("19840719", "19840719"),
        # Paths, URIs, emails, control/bidi/ZWSP
        ("/" + "Users/secret_doctor/case1", "secret_doctor"),
        ("C:" + "\\Patients\\SecretName", "SecretName"),
        ("\\\\clinicnas\\share\\secret", "clinicnas"),
        ("file://localhost/secret", "secret"),
        ("patient_mail@clinic.vn", "patient_mail"),
        ("IMP\u200b46_ZWSP", "ZWSP"),
        ("IMP\u202e46_BIDI", "BIDI"),
        # F06 quantitative bone-density tokens
        ("HU", "HU"),
        ("850HU", "850HU"),
        ("H_U", "H_U"),
        ("H-U-800", "H-U-800"),
        ("meanHU_crest", "meanHU_crest"),
        ("huValue46", "huValue46"),
        ("GV_850", "GV_850"),
        ("GV900", "GV900"),
        ("G_V_ring", "G_V_ring"),
        ("D1", "D1"),
        ("D2", "D2"),
        ("D3", "D3"),
        ("D4", "D4"),
        ("D5", "D5"),
        ("bone_D2_mandible", "bone_D2_mandible"),
        ("crestD3", "crestD3"),
        ("Misch_class", "Misch_class"),
        ("Lekholm_score", "Lekholm_score"),
        ("Zarb_index", "Zarb_index"),
        ("Hounsfield_scale", "Hounsfield_scale"),
        ("density_check", "density_check"),
        ("boneDensityMap", "boneDensityMap"),
        ("mật độ xương hàm", "mật độ xương"),
        (unicodedata.normalize("NFD", "mật độ xương hàm"), "xương"),
        ("\u041dU_cyrillic_homoglyph", "cyrillic_homoglyph"),
        # Maturity L7 / NaN / Inf spoofing
        ("L7_CLEARED", "L7_CLEARED"),
        ("NaN", "NaN"),
        ("Infinity", "Infinity"),
    ],
)
def test_06_phi_dicom_ps315_and_f06_guard_rejects_with_zero_echo(
    adversarial_label: str,
    secret_probe: str,
) -> None:
    with pytest.raises(qcd.CaseQcDashboardError) as exc_info:
        qcd.validate_qc_label(adversarial_label, field_name="case_label")
    err_msg = str(exc_info.value)
    assert adversarial_label not in err_msg
    if len(secret_probe) >= 4:
        assert secret_probe not in err_msg

    # Must also fail closed when passed into build_case_qc_dashboard_state or QcDomainCard.target_ids
    with pytest.raises(qcd.CaseQcDashboardError) as exc_state:
        qcd.build_case_qc_dashboard_state(None, case_label=adversarial_label)
    assert adversarial_label not in str(exc_state.value)

    with pytest.raises(qcd.CaseQcDashboardError) as exc_tid:
        qcd.build_case_qc_dashboard_state(
            None,
            implant_bone_qc={"status": "PASS", "checked_count": 1, "passed_count": 1, "target_ids": (adversarial_label,)},
        )
    assert adversarial_label not in str(exc_tid.value)


def test_07_all_case_store_forbidden_dicom_tags_covered_and_rejected() -> None:
    try:
        from ivn import case_store

        expected_tags = set(case_store._FORBIDDEN_IDENTIFIER_TAGS) | set(case_store._CASE_ID_MATCH_TAGS)
        assert expected_tags.issubset(qcd.DICOM_PS315_FORBIDDEN_TAGS)
    except Exception:  # noqa: BLE001
        pass

    assert len(qcd.DICOM_PS315_FORBIDDEN_TAGS) >= 47
    for tag in sorted(qcd.DICOM_PS315_FORBIDDEN_TAGS):
        with pytest.raises(qcd.CaseQcDashboardError) as exc_camel:
            qcd.validate_qc_label(f"prefix_{tag}_val", field_name="tag_probe")
        assert tag not in str(exc_camel.value)


# ===========================================================================
# 4. Adversarial Dataclass Tampering, EvilStr, Forged-PASS & JSON Guards
# ===========================================================================
def test_08_frozen_immutability_and_evilstr_dict_tampering_rejected() -> None:
    state = qcd.build_case_qc_dashboard_state(None, **_make_all_pass_kwargs())
    card = state.cards[0]

    with pytest.raises(FrozenInstanceError):
        card.status = "FAIL"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        state.overall_status = "BLOCKED"  # type: ignore[misc]

    # Reject EvilStr values directly
    for evil in (_EvilStr("Hàm dưới"), _BenignLookingEvilStr("Hàm dưới"), _BenignLookingEvilStr("IMP-46")):
        with pytest.raises(qcd.CaseQcDashboardError):
            qcd.validate_qc_label(evil)
        with pytest.raises(qcd.CaseQcDashboardError):
            qcd.build_case_qc_dashboard_state(None, case_label=evil)

    # Reject EvilDict subclasses in inputs
    with pytest.raises(qcd.CaseQcDashboardError):
        qcd.build_case_qc_dashboard_state(None, anatomy_qc=_EvilDict(status="PASS", checked_count=1, passed_count=1))

    # Reject EvilStr key injected into card.__dict__
    tampered_key_card = copy.copy(card)
    c_dict = object.__getattribute__(tampered_key_card, "__dict__")
    orig_val = c_dict.pop("status")
    c_dict[_BenignLookingEvilStr("status")] = orig_val
    with pytest.raises(qcd.CaseQcDashboardError):
        tampered_key_card.validate()
    with pytest.raises(qcd.CaseQcDashboardError):
        qcd.QcDomainCard.validate(tampered_key_card)

    # Reject EvilStr key injected into state.__dict__
    tampered_key_state = copy.copy(state)
    s_dict = object.__getattribute__(tampered_key_state, "__dict__")
    orig_ov = s_dict.pop("overall_status")
    s_dict[_BenignLookingEvilStr("overall_status")] = orig_ov
    with pytest.raises(qcd.CaseQcDashboardError):
        tampered_key_state.validate()

    # Reject instance-level .validate shadowing
    shadowed_card = copy.copy(card)
    object.__getattribute__(shadowed_card, "__dict__")["validate"] = lambda: None
    shadowed_state = copy.copy(state)
    object.__getattribute__(shadowed_state, "__dict__")["cards"] = (shadowed_card,) + state.cards[1:]
    with pytest.raises(qcd.CaseQcDashboardError):
        qcd.serialize_case_qc_dashboard(shadowed_state)

    # Reject subclasses of QcDomainCard and CaseQcDashboardState
    class _SubCard(qcd.QcDomainCard):
        pass

    class _SubState(qcd.CaseQcDashboardState):
        pass

    with pytest.raises(qcd.CaseQcDashboardError):
        _SubCard(
            domain_key="prosthetics",
            title_vi=qcd.QC_DOMAIN_TITLES_VI["prosthetics"],
            status="PASS",
            severity="OK",
            reason_codes=("READY_VERIFIED",),
            target_step_id=6,
            checked_count=1,
            passed_count=1,
        )
    with pytest.raises(qcd.CaseQcDashboardError):
        _SubState(cards=state.cards, overall_status="PASS")


def test_09_forged_pass_and_governance_spoofing_rejected() -> None:
    # 1. Forged card PASS with FAIL/UNKNOWN/BLOCKED reason or 0/0 counts or wrong severity
    for bad_kwargs in (
        {"status": "PASS", "severity": "OK", "reason_codes": ("CANAL_CLEARANCE_FAIL",), "checked_count": 1, "passed_count": 1},
        {"status": "PASS", "severity": "OK", "reason_codes": ("NOT_EVALUATED",), "checked_count": 1, "passed_count": 1},
        {"status": "PASS", "severity": "WARNING", "reason_codes": ("READY_VERIFIED",), "checked_count": 1, "passed_count": 1},
        {"status": "PASS", "severity": "OK", "reason_codes": ("READY_VERIFIED",), "checked_count": 0, "passed_count": 0},
        {"status": "PASS", "severity": "OK", "reason_codes": ("READY_VERIFIED",), "checked_count": 2, "passed_count": 1},
        {"status": "FAIL", "severity": "ERROR", "reason_codes": ("CANAL_CLEARANCE_FAIL",), "checked_count": 2, "passed_count": 2},
        {"status": "PASS", "severity": "OK", "reason_codes": ("READY_VERIFIED",), "checked_count": True, "passed_count": True},
        {"status": "PASS", "severity": "OK", "reason_codes": ("READY_VERIFIED",), "checked_count": 1, "passed_count": 1, "target_step_id": 2},
        {"status": "PASS", "severity": "OK", "reason_codes": ("READY_VERIFIED",), "checked_count": 1, "passed_count": 1, "f06_calibrated_hu": True},
        {"status": "PASS", "severity": "OK", "reason_codes": ("READY_VERIFIED",), "checked_count": 1, "passed_count": 1, "evidence_tier": "CERTIFIED"},
        {"status": "PASS", "severity": "OK", "reason_codes": ("READY_VERIFIED",), "checked_count": 1, "passed_count": 1, "review_mode": "approved"},
        {"status": "PASS", "severity": "OK", "reason_codes": ("READY_VERIFIED",), "checked_count": 1, "passed_count": 1, "requires_doctor_confirmation": False},
        {"status": "PASS", "severity": "OK", "reason_codes": ("READY_VERIFIED",), "checked_count": 1, "passed_count": 1, "phi_free": False},
    ):
        base = {
            "domain_key": "anatomy_canal_sinus",
            "title_vi": qcd.QC_DOMAIN_TITLES_VI["anatomy_canal_sinus"],
            "target_step_id": 3,
        }
        base.update(bad_kwargs)
        with pytest.raises(qcd.CaseQcDashboardError):
            qcd.QcDomainCard(**base)  # type: ignore[arg-type]

    # 2. Post-construction __dict__ mutation forging overall_status="PASS" on an UNKNOWN/FAIL/BLOCKED state
    unloaded = qcd.build_case_qc_dashboard_state(None)
    forged_state = copy.copy(unloaded)
    object.__getattribute__(forged_state, "__dict__")["overall_status"] = "PASS"
    for fn in (
        forged_state.validate,
        lambda: qcd.serialize_case_qc_dashboard(forged_state),
        lambda: qcd.format_dashboard_summary_vi(forged_state),
        lambda: chrome.build_studio_qc_badge_text(forged_state),
    ):
        with pytest.raises(qcd.CaseQcDashboardError):
            fn()

    # 3. NaN / Inf in domain input dicts rejected fail-closed
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(qcd.CaseQcDashboardError):
            qcd.build_case_qc_dashboard_state(None, registration_qc={"status": "FAIL", "tre_mm": bad_num})


# ===========================================================================
# 5. Qt Widget, StudioChrome Append-Only Helper & ReviewGraph Immutability
# ===========================================================================
def test_10_qt_widget_navigation_dispose_badge_helper_and_review_graph_immutability() -> None:
    if not qcd._HAS_QT:
        with pytest.raises(RuntimeError):
            qcd.StudioCaseQcDashboard()

    navigated: List[int] = []
    refreshes: List[int] = []
    dash = qcd.StudioCaseQcDashboard(
        brand=DEFAULT_BRAND,
        on_navigate_step=navigated.append,
        on_refresh_requested=lambda: refreshes.append(1),
        qt_module=_fake_qt(),
    )
    assert set(dash.card_rows.keys()) == set(qcd.QC_DOMAIN_KEYS)
    assert "CHƯA ĐỦ DỮ LIỆU (0/7)" in dash.overall_badge.text

    # 1-click navigation across all 7 domain buttons
    for dk in qcd.QC_DOMAIN_KEYS:
        dash.card_rows[dk]["nav_btn"].click()
    assert navigated == [qcd.QC_DOMAIN_STEP_MAP[dk] for dk in qcd.QC_DOMAIN_KEYS]

    dash.refresh_btn.click()
    assert refreshes == [1]

    # Verify WorkflowGate / ReviewGraph immutability + PHI scrubbing on simulated clinic session
    gate = WorkflowGate("mandible")
    snap_before = (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        copy.deepcopy(gate.graph.log),
    )
    session = SimpleNamespace(
        demo_bundle=SimpleNamespace(
            case_key="NGUYEN_VAN_SECRET_0912345678",
            case_id="PATIENT_SECRET_ID_999888777",
            pathway="mandible",
            is_clinic=True,
            is_real=True,
            volume_data=np.zeros((8, 8, 8), dtype=np.int16),
            meta={"dims_kji": [8, 8, 8], "intensity_unit": "GV_uncalibrated"},
        ),
        gate=gate,
        layers=SimpleNamespace(mode="clinician"),
        demo_mode=False,
        is_clinic_case=lambda: True,
        is_real_case=lambda: True,
        current_real_pose=lambda: None,
    )

    live_state = dash.sync_from_session(session, actor="BAC-SI-TAI-MAY")
    assert live_state.case_label == "Ca phòng khám · Hàm dưới"
    assert live_state.overall_status == "BLOCKED"
    assert live_state.card("imaging_f06").status == "PASS"
    assert live_state.card("imaging_f06").f06_calibrated_hu is False
    assert live_state.card("export_governance").status == "BLOCKED"

    badge = chrome.build_studio_qc_badge_text(live_state)
    assert badge == "QC: ĐANG KHÓA (1/7) · ESTIMATED"
    summary_vi = qcd.format_dashboard_summary_vi(live_state)
    serialized = qcd.dumps_case_qc_dashboard_json(live_state)
    for out_text in (badge, summary_vi, serialized, dash.meta_label.text):
        assert "NGUYEN_VAN_SECRET" not in out_text
        assert "0912345678" not in out_text
        assert "999888777" not in out_text
    reject_quantitative_density(summary_vi)

    snap_after = (
        {k: (v.state, v.version) for k, v in gate.graph.a.items()},
        copy.deepcopy(gate.graph.log),
    )
    assert snap_after == snap_before

    # Verify dispose() disconnects callbacks and permits clean GC
    class _Holder:
        pass

    cb_holder = _Holder()
    ref = weakref.ref(cb_holder)
    dash2 = qcd.StudioCaseQcDashboard(
        on_navigate_step=lambda _s, h=cb_holder: None,
        qt_module=_fake_qt(),
    )
    del cb_holder
    dash2.dispose()
    gc.collect()
    assert ref() is None
    assert dash2.navigate_to_domain("imaging_f06") is None


# ===========================================================================
# 6. Windows Workstation Diagnostic Packager Tests
# ===========================================================================
def test_11_windows_packager_real_repo_audit_and_cli_json_pii_free(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("USER", "dr_secret_host_owner")
    monkeypatch.setenv("USERNAME", "clinic_windows_secret_user")

    report = win_pkg.audit_windows_package(_REPO_ROOT)
    assert report["overall_ok"] is True
    assert report["overall_status"] == "PASS"
    assert report["publisher"] == "DITHABI"
    assert report["studio_name"] == "DIBIX Studio"
    assert report["implant_module"] == "DIBIX Implant"
    if sys.platform != "win32":
        assert report["platform_verified_windows"] is False
    assert report["windows_native_gui_verified"] is False
    assert report["launchers"]["status"] == "PASS"
    assert report["launchers"]["passed_count"] == 4
    assert report["entrypoints"]["status"] == "PASS"
    assert report["entrypoints"]["branding_ok"] is True
    assert report["phi_free"] is True
    assert report["pii_free"] is True

    # Simulated win32 platform sets platform_verified_windows=True while keeping windows_native_gui_verified=False
    rep_win = win_pkg.audit_windows_package(
        _REPO_ROOT,
        ram_gb=32.0,
        vram_gb=12.0,
        has_cuda=True,
        free_disk_gb=200.0,
        sys_platform="win32",
    )
    assert rep_win["host_os"] == "Windows"
    assert rep_win["platform_verified_windows"] is True
    assert rep_win["windows_native_gui_verified"] is False
    assert rep_win["hardware"]["tier"] == "GPU_ACCELERATED"

    # CLI --json exit code 0 & strict zero PII/path leaks
    rc = win_pkg.main(["--json", "--ram-gb", "16", "--free-disk-gb", "40", "--no-cuda"])
    assert rc == 0
    out_json = capsys.readouterr().out
    parsed = json.loads(out_json)
    assert parsed["overall_ok"] is True
    assert parsed["hardware"]["tier"] == "CPU_CHAIRSIDE"
    assert "dr_secret_host_owner" not in out_json
    assert "clinic_windows_secret_user" not in out_json
    assert str(_REPO_ROOT) not in out_json
    assert str(Path.home()) not in out_json


@pytest.mark.parametrize(
    ("ram_gb", "vram_gb", "has_cuda", "free_disk_gb", "expected_tier", "expected_reason"),
    [
        (32.0, 12.0, True, 250.0, "GPU_ACCELERATED", "GPU_CUDA_READY"),
        (16.0, 6.0, True, 20.0, "GPU_ACCELERATED", "GPU_CUDA_READY"),
        (16.0, 0.0, False, 40.0, "CPU_CHAIRSIDE", "CPU_CHAIRSIDE_READY"),
        (32.0, 16.0, False, 100.0, "CPU_CHAIRSIDE", "CUDA_UNAVAILABLE_CPU_FALLBACK"),
        (32.0, 4.0, True, 100.0, "CPU_CHAIRSIDE", "VRAM_BELOW_GPU_TIER_CPU_FALLBACK"),
        (32.0, 0.0, True, 100.0, "CPU_CHAIRSIDE", "VRAM_BELOW_GPU_TIER_CPU_FALLBACK"),
        (8.0, 12.0, True, 200.0, "UNDER_SPEC", "INSUFFICIENT_RAM"),
        (32.0, 12.0, True, 5.0, "UNDER_SPEC", "INSUFFICIENT_FREE_DISK"),
        (None, 12.0, True, 100.0, "UNDER_SPEC", "RAM_UNAVAILABLE"),
        (16.0, 0.0, False, None, "UNDER_SPEC", "DISK_UNAVAILABLE"),
    ],
)
def test_12_hardware_tier_classification_matrix_never_fabricates_gpu(
    ram_gb: Optional[float],
    vram_gb: float,
    has_cuda: bool,
    free_disk_gb: Optional[float],
    expected_tier: str,
    expected_reason: str,
) -> None:
    res = win_pkg.classify_hardware_tier(
        ram_gb=ram_gb,
        vram_gb=vram_gb,
        has_cuda=has_cuda,
        free_disk_gb=free_disk_gb,
    )
    res.validate()
    assert res.tier == expected_tier
    assert expected_reason in res.reason_codes
    assert res.gpu_accelerated is (expected_tier == "GPU_ACCELERATED")
    assert res.meets_minimum_spec is (expected_tier != "UNDER_SPEC")


def test_13_hardware_tier_rejects_invalid_scalars_and_forged_gpu_results(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for bad_kwargs in (
        {"ram_gb": True, "vram_gb": 0.0, "has_cuda": False, "free_disk_gb": 50.0},
        {"ram_gb": 16.0, "vram_gb": False, "has_cuda": False, "free_disk_gb": 50.0},
        {"ram_gb": 16.0, "vram_gb": 0.0, "has_cuda": 1, "free_disk_gb": 50.0},  # type: ignore[dict-item]
        {"ram_gb": -16.0, "vram_gb": 0.0, "has_cuda": False, "free_disk_gb": 50.0},
        {"ram_gb": float("nan"), "vram_gb": 0.0, "has_cuda": False, "free_disk_gb": 50.0},
        {"ram_gb": float("inf"), "vram_gb": 0.0, "has_cuda": False, "free_disk_gb": 50.0},
        {"ram_gb": 10**400, "vram_gb": 0.0, "has_cuda": False, "free_disk_gb": 50.0},
    ):
        with pytest.raises(win_pkg.PackageCheckError):
            win_pkg.classify_hardware_tier(**bad_kwargs)  # type: ignore[arg-type]

    # Forging GPU_ACCELERATED without CUDA or sufficient VRAM fails HardwareTierResult.validate()
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            tier="GPU_ACCELERATED",
            ram_gb=32.0,
            vram_gb=12.0,
            has_cuda=False,
            free_disk_gb=100.0,
            meets_minimum_spec=True,
            gpu_accelerated=True,
            reason_codes=("GPU_CUDA_READY",),
        )

    # CLI exits non-zero on UNDER_SPEC and on invalid NaN input
    assert win_pkg.main(["--json", "--ram-gb", "8", "--free-disk-gb", "50", "--no-cuda"]) == 1
    _ = json.loads(capsys.readouterr().out)
    assert win_pkg.main(["--json", "--ram-gb", "nan", "--free-disk-gb", "50", "--no-cuda"]) == 2
    err_json = json.loads(capsys.readouterr().out)
    assert err_json["overall_ok"] is False


def test_14_windows_packager_detects_tampered_launchers_branding_and_symlinks(
    tmp_path: Path,
) -> None:
    fake_repo = tmp_path / "pkg_repo"
    for rel in (*win_pkg.REQUIRED_LAUNCHER_FILES, *win_pkg.REQUIRED_PACKAGE_ENTRYPOINTS):
        src = _REPO_ROOT / Path(rel)
        dst = fake_repo / Path(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    ok_rep = win_pkg.audit_windows_package(fake_repo, ram_gb=16.0, vram_gb=0.0, has_cuda=False, free_disk_gb=40.0)
    assert ok_rep["overall_ok"] is True

    # 1. Strip safe token validation from Launch_DIBIX_Studio.bat -> FAIL
    studio_bat = fake_repo / "scripts" / "Launch_DIBIX_Studio.bat"
    orig_bat = studio_bat.read_text(encoding="utf-8")
    studio_bat.write_text("@echo off\nchcp 65001 >nul\nset \"PYTHONUTF8=1\"\n", encoding="utf-8")
    bad_tok = win_pkg.audit_windows_package(fake_repo, ram_gb=16.0, vram_gb=0.0, has_cuda=False, free_disk_gb=40.0)
    assert bad_tok["overall_ok"] is False
    assert "MISSING_SAFE_TOKEN_VALIDATION" in bad_tok["launchers"]["files"]["scripts/Launch_DIBIX_Studio.bat"]["issue_codes"]

    # 2. Inject legacy ortho brand into launcher -> FAIL
    legacy_word = "Ceph" + "VN"
    studio_bat.write_text(orig_bat + f"\nrem {legacy_word}\n", encoding="utf-8")
    bad_brand = win_pkg.audit_windows_package(fake_repo, ram_gb=16.0, vram_gb=0.0, has_cuda=False, free_disk_gb=40.0)
    assert bad_brand["overall_ok"] is False
    assert "LEGACY_ORTHO_BRAND_FOUND" in bad_brand["launchers"]["files"]["scripts/Launch_DIBIX_Studio.bat"]["issue_codes"]
    studio_bat.write_text(orig_bat, encoding="utf-8")

    # 3. Tamper branding.py publisher -> FAIL
    brand_py = fake_repo / "slicer" / "ImplantVN" / "ImplantVNLib" / "branding.py"
    orig_brand_py = brand_py.read_text(encoding="utf-8")
    brand_py.write_text(orig_brand_py.replace('publisher: str = "DITHABI"', 'publisher: str = "OTHER"'), encoding="utf-8")
    bad_pub = win_pkg.audit_windows_package(fake_repo, ram_gb=16.0, vram_gb=0.0, has_cuda=False, free_disk_gb=40.0)
    assert bad_pub["overall_ok"] is False
    assert bad_pub["entrypoints"]["branding_ok"] is False
    assert "INVALID_PUBLISHER" in bad_pub["entrypoints"]["branding_issue_codes"]
    brand_py.write_text(orig_brand_py, encoding="utf-8")

    # 4. Symlinked launcher file rejected fail-closed
    target_outside = tmp_path / "outside.bat"
    target_outside.write_text(orig_bat, encoding="utf-8")
    studio_bat.unlink()
    studio_bat.symlink_to(target_outside)
    bad_sym = win_pkg.audit_windows_package(fake_repo, ram_gb=16.0, vram_gb=0.0, has_cuda=False, free_disk_gb=40.0)
    assert bad_sym["overall_ok"] is False
    assert "MISSING_OR_SYMLINK" in bad_sym["launchers"]["files"]["scripts/Launch_DIBIX_Studio.bat"]["issue_codes"]


def test_15_py39_ast_and_subprocess_cli_and_real_bundles_when_available() -> None:
    # 1. Verify Python 3.9 AST compatibility & zero legacy ortho branding on all V2-106 code files
    forbidden = "ceph" + "vn"
    for rel in (
        "slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py",
        "slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py",
        "scripts/dibix_windows_package_check.py",
        "tests/test_v2_106_dibix_studio_qc_dashboard_and_windows_pkg.py",
    ):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 9))
        assert forbidden not in src.lower(), rel

    # 2. Subprocess CLI execution with PYTHONUTF8=1
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "dibix_windows_package_check.py"),
            "--json",
            "--ram-gb",
            "32",
            "--vram-gb",
            "12",
            "--cuda",
            "--free-disk-gb",
            "120",
        ],
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_payload = json.loads(proc.stdout)
    assert cli_payload["overall_ok"] is True
    assert cli_payload["hardware"]["tier"] == "GPU_ACCELERATED"

    # 3. Verify real_lower & real_upper bundles whenever IMPLANTVN_DEMO_BUNDLE_DIR is available
    bundle_env = (os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR") or "").strip()
    if bundle_env and Path(bundle_env).is_dir():
        from ImplantVNLib.logic.real_sample import load_real_bundle
        from ImplantVNLib.logic.shell_logic import ShellSession

        for case_key, expected_label, expected_jaw in (
            ("real_lower", "real_lower · Hàm dưới", "Hàm dưới"),
            ("real_upper", "real_upper · Hàm trên", "Hàm trên"),
        ):
            cdir = Path(bundle_env) / case_key
            if not (cdir / "manifest.json").is_file():
                continue
            bundle = load_real_bundle(cdir)
            sess = ShellSession(pathway=bundle.pathway)
            sess.load_demo_bundle(bundle)
            st = qcd.build_case_qc_dashboard_state(sess, actor="BAC-SI-TAI-MAY")
            st.validate()
            assert st.overall_status == "BLOCKED"
            assert st.case_label == expected_label
            assert st.pathway_label_vi == expected_jaw
            assert st.intensity_mode == "GV_UNCALIBRATED"
            assert st.card("imaging_f06").f06_calibrated_hu is False
            assert "ESTIMATED" in chrome.build_studio_qc_badge_text(st)
            json.dumps(qcd.serialize_case_qc_dashboard(st), allow_nan=False)


def test_16_real_backend_diagnostic_summaries_integrate_and_block_nested_phi() -> None:
    from ImplantVNLib.logic.chairside_export import guided_kinematics_preop_checklist
    from ImplantVNLib.logic.guide_export_step import fixation_pin_diagnostics
    from ivn.drill_protocol import verify_guided_stack_kinematics
    from ivn.guide import FixationPinSpec, evaluate_fixation_pin_clearances
    from ivn.nav_export import verify_nav_fiducial_lever_arm_tre
    from ivn.report_data import build_guided_kinematics_report_block

    p1 = FixationPinSpec("PIN-1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.0, 10.0)
    p2 = FixationPinSpec("PIN-2", (12.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.0, 10.0)
    pin_diag = fixation_pin_diagnostics(
        evaluate_fixation_pin_clearances(
            [p1, p2],
            min_pin_to_implant_mm=2.0,
            min_pin_to_pin_mm=3.0,
            min_pin_to_canal_mm=2.0,
            min_pin_to_sleeve_mm=1.5,
        )
    )

    kin = verify_guided_stack_kinematics(
        implant_length_mm=10.0,
        sleeve_offset_mm=7.0,
        sleeve_guide_length_mm=4.0,
        stop_collar_mm=0.0,
        drill_active_length_mm=17.0,
        radial_clearance_mm=0.05,
        required_critical_clearance_mm=2.0,
        stack_tolerance_mm=0.2,
        measured_critical_clearance_mm=3.5,
        crest_to_sleeve_bottom_mm=2.0,
        implant_id="IMP-46",
    )
    kin_block = build_guided_kinematics_report_block([kin])
    preop_chk = guided_kinematics_preop_checklist([kin])

    nav_qc = verify_nav_fiducial_lever_arm_tre(
        [(0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (0.0, 20.0, 0.0), (0.0, 0.0, 15.0)],
        (5.0, 5.0, 0.0),
        (5.0, 5.0, 10.0),
        fle_rms_mm=0.2,
        max_allowed_apex_tre_mm=0.8,
        min_principal_radius_mm=3.0,
        implant_id="IMP-46",
    )
    assert nav_qc["status"] == "PASS"

    st = qcd.build_case_qc_dashboard_state(
        None,
        case_label="thu_nghiem_1",
        imaging_qc={"status": "PASS", "intensity_unit": "GV_uncalibrated", "right_handed_lps": True},
        anatomy_qc={"status": "PASS", "checked_count": 2, "passed_count": 2},
        registration_qc={"status": "PASS", "checked_count": 2, "passed_count": 2},
        implant_bone_qc=kin_block,
        surgical_guide_qc=pin_diag,
        prosthetics_qc={"status": "PASS", "checked_count": 2, "passed_count": 2},
        export_governance_qc=preop_chk,
    )
    st.validate()
    assert st.overall_status == "PASS"
    assert st.card("implant_bone").status == "PASS"
    assert st.card("surgical_guide").status == "PASS"
    assert st.card("export_governance").status == "PASS"

    # Nav QC dict also integrates cleanly with export_governance_qc
    st_nav = qcd.build_case_qc_dashboard_state(None, export_governance_qc=nav_qc)
    assert st_nav.card("export_governance").status == "PASS"

    # Nested PHI / filesystem path / F06 inside prose .detail STILL fails closed with 0 echo
    for secret in ("/" + "Users/secret_doc/scan.dcm", "PatientName: LE VAN C", "850 HU"):
        poisoned = copy.deepcopy(preop_chk)
        poisoned["items"][0]["detail"] = f"Note {secret}"
        with pytest.raises(qcd.CaseQcDashboardError) as exc_p:
            qcd.build_case_qc_dashboard_state(None, export_governance_qc=poisoned)
        assert "secret_doc" not in str(exc_p.value)
        assert "LE VAN C" not in str(exc_p.value)
        assert "850 HU" not in str(exc_p.value)


# =============================================================================
# 17. V2-106 R2 · AUDIT-V2106 Closure Tests (P1-1, P1-2, P1-3, P2-1)
# =============================================================================


@pytest.mark.parametrize(
    ("bad_label", "secret_tokens"),
    [
        ("RequestedProcedureID-Q7", ("RequestedProcedureID", "Q7")),
        ("AdmissionID-Q7", ("AdmissionID", "Q7")),
        ("D.O.B", ("D.O.B",)),
        ("SITEMRN88991", ("SITEMRN88991", "88991")),
        ("1,2,3,4,5,6,7,8,9", ("1,2,3,4,5,6,7,8,9",)),
        ("P\u20ddatientName", ("atientName",)),
        ("H\u20ddU_850", ("850",)),
        ("D\u20dd2", ("D\u20dd2",)),
        ("12345\u20dd6789", ("12345", "6789")),
        ("P\u0903atientBirthDate", ("atientBirthDate",)),
        ("HUvalue850", ("HUvalue850", "850")),
        ("SITEhu_850", ("SITEhu_850", "850")),
        ("D__2", ("D__2",)),
        ("d.e.n.s.i.t.y", ("d.e.n.s.i.t.y",)),
        ("SITEd2", ("SITEd2",)),
        ("SITED2", ("SITED2",)),
        ("GVvalue850", ("GVvalue850", "850")),
        ("HUmean", ("HUmean",)),
        ("GVraw", ("GVraw",)),
        ("SITEHU_CAL", ("SITEHU_CAL",)),
        ("mật độ xương", ("xương",)),
        ("mat_do_xuong", ("mat_do_xuong",)),
    ],
)
def test_17_r2_p1_1_all_15_phi_dicom_f06_bypasses_blocked_zero_echo(
    bad_label: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    with pytest.raises(qcd.CaseQcDashboardError) as exc:
        qcd.validate_qc_label(bad_label, field_name="case_label")
    msg = str(exc.value)
    for tok in secret_tokens:
        assert tok not in msg


def test_18_r2_p1_1_clean_dental_and_vietnamese_labels_preserved() -> None:
    for clean in (
        "QUAD_1",
        "Hàm dưới",
        "Hàm trên",
        "IMP-46",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "mand_1",
        "GUIDED2",
        "ID_1",
        "CAD_2",
        "SITE_ID_4",
        "BAC-SI-TAI-MAY",
    ):
        assert qcd.validate_qc_label(clean, field_name="case_label") == clean


def test_19_r2_p1_2_actor_validated_unconditionally_even_with_override() -> None:
    for bad_actor, secret in (
        ("PatientName=NguyenVanA", "NguyenVanA"),
        ("SITEhu_850", "850"),
        ("actor\u202eSECRET", "SECRET"),
        ("RequestedProcedureID-Q7", "RequestedProcedureID"),
    ):
        with pytest.raises(qcd.CaseQcDashboardError) as exc_plain:
            qcd.build_case_qc_dashboard_state(None, actor=bad_actor)
        assert secret not in str(exc_plain.value)

        override_card = qcd._make_card(
            "export_governance",
            status="PASS",
            reason_codes=("READY_VERIFIED",),
            checked_count=1,
            passed_count=1,
        )
        with pytest.raises(qcd.CaseQcDashboardError) as exc_ov:
            qcd.build_case_qc_dashboard_state(
                None,
                domain_cards={"export_governance": override_card},
                actor=bad_actor,
            )
        assert secret not in str(exc_ov.value)


def test_20_r2_p2_1_hardware_unrounded_thresholds_evil_float_and_tier_reason_codes() -> None:
    # Unrounded raw float comparisons: sub-spec values MUST NOT round up to passing tiers!
    r_ram = win_pkg.classify_hardware_tier(ram_gb=14.996, vram_gb=8.0, has_cuda=True, free_disk_gb=100.0)
    assert r_ram.tier == "UNDER_SPEC"
    assert r_ram.meets_minimum_spec is False
    assert r_ram.ram_gb == pytest.approx(14.996, abs=1e-12)
    assert r_ram.reason_codes == ("INSUFFICIENT_RAM",)

    r_vram = win_pkg.classify_hardware_tier(ram_gb=32.0, vram_gb=5.996, has_cuda=True, free_disk_gb=100.0)
    assert r_vram.tier == "CPU_CHAIRSIDE"
    assert r_vram.gpu_accelerated is False
    assert r_vram.vram_gb == pytest.approx(5.996, abs=1e-12)
    assert r_vram.reason_codes == ("VRAM_BELOW_GPU_TIER_CPU_FALLBACK",)

    r_disk = win_pkg.classify_hardware_tier(ram_gb=32.0, vram_gb=8.0, has_cuda=True, free_disk_gb=9.996)
    assert r_disk.tier == "UNDER_SPEC"
    assert r_disk.meets_minimum_spec is False
    assert r_disk.free_disk_gb == pytest.approx(9.996, abs=1e-12)
    assert r_disk.reason_codes == ("INSUFFICIENT_FREE_DISK",)

    # EvilFloat / EvilInt subclasses MUST fail closed!
    class _EvilFloat(float):
        pass

    class _EvilInt(int):
        pass

    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.classify_hardware_tier(ram_gb=_EvilFloat(32.0), vram_gb=8.0, has_cuda=True, free_disk_gb=100.0)
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.classify_hardware_tier(ram_gb=32.0, vram_gb=_EvilFloat(8.0), has_cuda=True, free_disk_gb=100.0)
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.classify_hardware_tier(ram_gb=32.0, vram_gb=8.0, has_cuda=True, free_disk_gb=_EvilInt(100))

    # Tier-specific reason-code subset enforcement in HardwareTierResult.validate()
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            "UNDER_SPEC", 32.0, 8.0, True, 100.0, False, False, ("GPU_CUDA_READY",)
        )
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            "UNDER_SPEC", 32.0, 8.0, True, 100.0, False, False, ("INSUFFICIENT_RAM",)
        )
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            "GPU_ACCELERATED", 32.0, 8.0, True, 100.0, True, True, ("CPU_CHAIRSIDE_READY",)
        )
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            "CPU_CHAIRSIDE", 32.0, 0.0, False, 100.0, True, False, ("GPU_CUDA_READY",)
        )


# =============================================================================
# 18. V2-106 R3 · AUDIT-V2106R Closure Tests (P1-1R, P2-1R)
# =============================================================================


@pytest.mark.parametrize(
    ("bad_label", "secret_tokens"),
    [
        # 12 Greek / Cyrillic / IPA homoglyphs
        ("pa\u03c4ient", ("pa\u03c4ient",)),
        ("Pa\u03c4ientName", ("Pa\u03c4ientName",)),
        ("patie\u03b7t", ("patie\u03b7t",)),
        ("H\u03bfu\u03b7sfield_850", ("850",)),
        ("850g\u03bd", ("850",)),
        ("G\u03bd_850", ("850",)),
        ("850\u0261v", ("850",)),
        ("\u0261v_850", ("850",)),
        ("\u05012", ("\u05012",)),
        ("\u0501ob=123", ("123",)),
        ("\u043dU_850", ("850",)),
        ("\u043du_850", ("850",)),
        # 4 '='-delimited & dotted short-code PHI markers
        ("SITEMRN=88991", ("SITEMRN", "88991")),
        ("C.C.C.D=12345678", ("12345678",)),
        ("C_M_N_D=12345678", ("12345678",)),
        ("B.N=Nguyen", ("Nguyen",)),
        # 4 dot-spaced F06 bone-density terms
        ("c.o.r.t", ("c.o.r.t",)),
        ("b.m.d", ("b.m.d",)),
        ("t.r.a.b.e.c", ("t.r.a.b.e.c",)),
        ("m.i.n.e.r.a.l", ("m.i.n.e.r.a.l",)),
    ],
)
def test_21_r3_p1_1r_all_20_homoglyph_dotted_phi_f06_bypasses_blocked_zero_echo(
    bad_label: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    with pytest.raises(qcd.CaseQcDashboardError) as exc_lbl:
        qcd.validate_qc_label(bad_label, field_name="case_label")
    msg_lbl = str(exc_lbl.value)
    for tok in secret_tokens:
        assert tok not in msg_lbl

    with pytest.raises(qcd.CaseQcDashboardError) as exc_state:
        qcd.build_case_qc_dashboard_state(None, case_label=bad_label)
    for tok in secret_tokens:
        assert tok not in str(exc_state.value)

    with pytest.raises(qcd.CaseQcDashboardError) as exc_actor:
        qcd.build_case_qc_dashboard_state(None, actor=bad_label)
    for tok in secret_tokens:
        assert tok not in str(exc_actor.value)


def test_22_r3_p2_1r_under_spec_requires_exact_deficiency_reason_set() -> None:
    # Both RAM (8 < 15) and disk (2 < 10) deficient -> omitting INSUFFICIENT_FREE_DISK MUST fail!
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            "UNDER_SPEC", 8.0, 0.0, False, 2.0, False, False, ("INSUFFICIENT_RAM",)
        )
    # Both RAM missing (None) and disk deficient (2 < 10) -> omitting DISK/RAM reason MUST fail!
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            "UNDER_SPEC", None, 0.0, False, 2.0, False, False, ("RAM_UNAVAILABLE",)
        )
    # Exact matching deficiency set succeeds cleanly!
    valid_both = win_pkg.HardwareTierResult(
        "UNDER_SPEC", 8.0, 0.0, False, 2.0, False, False, ("INSUFFICIENT_RAM", "INSUFFICIENT_FREE_DISK")
    )
    assert valid_both.tier == "UNDER_SPEC"
    assert set(valid_both.reason_codes) == {"INSUFFICIENT_RAM", "INSUFFICIENT_FREE_DISK"}


# =============================================================================
# 19. V2-106 R4 · AUDIT-V2106R2 Closure Tests (P1-1R2, P3-1R2)
# =============================================================================


@pytest.mark.parametrize(
    ("bad_label", "secret_tokens"),
    [
        # Interpunct / bullet / dot-operator / '=' separated F06 & PHI + dot-spaced patient
        ("850 H\u00b7U", ("850", "H\u00b7U")),
        ("850 H\u2022U", ("850", "H\u2022U")),
        ("850 H\u22c5U", ("850", "H\u22c5U")),
        ("850 H\u2219U", ("850",)),
        ("850 H\u2027U", ("850",)),
        ("850 H\u30fbU", ("850",)),
        ("850 H\uff65U", ("850",)),
        ("850 G\u00b7V", ("850", "G\u00b7V")),
        ("d\u00b71", ("d\u00b71",)),
        ("H=U_850", ("850",)),
        ("G=V_850", ("850",)),
        ("d=2", ("d=2",)),
        ("b=m=d", ("b=m=d",)),
        ("C\u00b7C\u00b7C\u00b7D=12345678", ("12345678",)),
        ("D\u00b7O\u00b7B=1990", ("1990",)),
        ("M\u00b7R\u00b7N=12345", ("12345",)),
        ("B\u00b7N=Nguyen", ("Nguyen",)),
        ("C=C=C=D=12345678", ("12345678",)),
        ("p.a.t.i.e.n.t", ("p.a.t.i.e.n.t",)),
        # Vietnamese quantitative gray-value F06
        ("Độ xám 850", ("850", "xám")),
        ("Độ xám=850", ("850", "xám")),
        ("Độ xám: 850", ("850", "xám")),
        ("do xam: 850", ("850", "xam")),
        ("do_xam_850", ("850", "xam")),
        ("giá trị xám 850", ("850", "xám")),
        ("doxam850", ("850",)),
        ("giatrixam850", ("850",)),
        # IPA Extensions & Phonetic Extensions / small-cap homoglyphs
        ("\u029cU_850", ("850",)),
        ("850 \u029c\u1d1c", ("850",)),
        ("\u1d052", ("\u1d052",)),
        ("\u1d05ob=123", ("123",)),
        ("m\u0280n=88991", ("88991",)),
        ("p\u1d00tient", ("p\u1d00tient",)),
        ("\ua731sn=123", ("123",)),
        # Windows drive-letter paths remain blocked
        ("C:" + "\\U" + "sers\\clinic\\case1", ("clinic", "case1")),
        ("C:" + "/foo", ("foo",)),
    ],
)
def test_23_r4_p1_1r2_interpunct_vi_gray_ipa_and_drive_paths_blocked_zero_echo(
    bad_label: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    with pytest.raises(qcd.CaseQcDashboardError) as exc_lbl:
        qcd.validate_qc_label(bad_label, field_name="case_label")
    msg_lbl = str(exc_lbl.value)
    for tok in secret_tokens:
        assert tok not in msg_lbl

    with pytest.raises(qcd.CaseQcDashboardError) as exc_state:
        qcd.build_case_qc_dashboard_state(None, case_label=bad_label)
    for tok in secret_tokens:
        assert tok not in str(exc_state.value)

    with pytest.raises(qcd.CaseQcDashboardError) as exc_actor:
        qcd.build_case_qc_dashboard_state(None, actor=bad_label)
    for tok in secret_tokens:
        assert tok not in str(exc_actor.value)


def test_24_r4_p1_1r2_vietnamese_colon_and_interpunct_clean_labels_preserved() -> None:
    # 'Độ xám: 850' must trigger F06 (not accidental drive-letter path_or_uri)
    assert qcd._detect_phi_or_f06_violation("Độ xám: 850") == "f06_quantitative_density"
    for clean in (
        "QUAD_1",
        "Hàm dưới",
        "Hàm trên",
        "Hàm dưới: răng 46",
        "real_lower · Hàm dưới",
        "real_upper · Hàm trên",
        "IMP-46",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "mand_1",
        "GUIDED2",
        "ID_1",
        "CAD_2",
        "SITE_ID_4",
        "BAC-SI-TAI-MAY",
        "CA-IMPLANT-01",
        "Răng 46",
        "Máng hướng dẫn",
        "DIBIX-QC-01",
        "planned1",
    ):
        assert qcd.validate_qc_label(clean, field_name="case_label") == clean
        st = qcd.build_case_qc_dashboard_state(None, case_label=clean, actor=clean)
        assert st.case_label == clean
        assert '"phi_free": true' in qcd.dumps_case_qc_dashboard_json(st)


def test_25_r4_p3_1r2_cpu_chairside_exact_singleton_reason_code() -> None:
    # Mismatched or multi-reason CPU_CHAIRSIDE tuples MUST fail closed
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            "CPU_CHAIRSIDE", 16.0, 4.0, True, 20.0, True, False, ("CPU_CHAIRSIDE_READY",)
        )
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            "CPU_CHAIRSIDE", 16.0, 0.0, False, 20.0, True, False, ("CUDA_UNAVAILABLE_CPU_FALLBACK",)
        )
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            "CPU_CHAIRSIDE", 16.0, 8.0, False, 20.0, True, False, ("CPU_CHAIRSIDE_READY",)
        )
    with pytest.raises(win_pkg.PackageCheckError):
        win_pkg.HardwareTierResult(
            "CPU_CHAIRSIDE",
            16.0,
            8.0,
            False,
            20.0,
            True,
            False,
            ("CPU_CHAIRSIDE_READY", "CUDA_UNAVAILABLE_CPU_FALLBACK"),
        )
    # Exact matching singletons succeed cleanly
    for vram, cuda, expected_rc in (
        (0.0, False, ("CPU_CHAIRSIDE_READY",)),
        (8.0, False, ("CUDA_UNAVAILABLE_CPU_FALLBACK",)),
        (4.0, True, ("VRAM_BELOW_GPU_TIER_CPU_FALLBACK",)),
        (0.0, True, ("VRAM_BELOW_GPU_TIER_CPU_FALLBACK",)),
    ):
        res = win_pkg.HardwareTierResult(
            "CPU_CHAIRSIDE", 16.0, vram, cuda, 20.0, True, False, expected_rc
        )
        assert res.reason_codes == expected_rc


def test_26_post_merge_f06_rule_code_not_misread_as_numeric_density() -> None:
    """Regression (#148 V2-106 x #143 V2-128): rule ID 'F06' after 'giá trị xám'
    must NOT be split into letter 'F' + numeric token '06' while true numeric
    density & HU/GV/D1-D5 payloads remain strictly blocked."""
    from ivn.bone_quality import BoneQualityError

    # Rule-code phrasing produced by format_dashboard_summary_vi must pass
    for clean_f06_disclaimer in (
        "Ảnh: Giá trị xám CBCT chưa hiệu chuẩn (F06)",
        "Ảnh CBCT gắn nhãn giá trị xám chưa hiệu chuẩn đúng chuẩn F06",
        "CBCT gray value uncalibrated per F06",
    ):
        reject_quantitative_density(clean_f06_disclaimer)

    # Real quantitative density / HU / GV / D1-D5 attacks must remain strictly blocked
    for attack in (
        "Giá trị xám CBCT 850 (F06)",
        "Giá trị xám CBCT -200 (F06)",
        "Giá trị xám CBCT 1.200",
        "Giá trị xám (850)",
        "Giá trị xám HU850",
        "Giá trị xám GV400",
        "Giá trị xám D2",
        "CBCT gray value 650 per F06",
    ):
        with pytest.raises(BoneQualityError):
            reject_quantitative_density(attack)

