"""V2-128 regression suite closing all 6 XA-CORE-GEO3 Astra bone-quality & report-guard findings.

Covers:
  - #03 P0: Compact CBCT model names (i-CATFLX, iCATFLX, VISOG7, etc.) & unidentified CT fail-closed.
  - #04 P0: Unified F06 enforcement across bone_quality, report_guard, explain, and report_pdf
            (space-separated H U / G V, U+2010..U+2015 dash D‐2, calibrated density claims).
  - #05 P0: Typed, signed, unit-preserving, leading-decimal-aware numeric grounding
            (rejects FDI 46 mm, implant length 10 mm as canal clearance, -4,65 mm, 4,65 cm, .85 mm).
  - #06 P0: Zero-echo canonical PHI / DICOM identifier blocking (PatientName=TEST^ONLY, PatientID=TESTONLY)
            across report_guard, explain, build_report_sections, and render_sections_pdf.
  - #12 P1: Blocking approval / surgical-readiness declarations on unapproved cases.
  - #21 P3: Overflow-safe ring means on 1e308 and DBL_MAX samples with strict allow_nan=False JSON.
"""
from __future__ import annotations

import ast
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ivn import bone_quality as bq
from ivn import report_guard as rg
from ivn.bone_quality import (
    GRAY_VALUE_LABEL,
    INTENSITY_UNIT_GV_UNCALIBRATED,
    INTENSITY_UNIT_HU_CALIBRATED_CT,
    BoneQualityAssessment,
    BoneQualityError,
    classify_intensity_calibration,
    detect_cbct_vendor_family,
    guard_hu_calibration_claim,
    implant_concentric_gv_profile,
    implant_gray_profile,
    reject_quantitative_density,
)
from ivn.explain import explain_case, render_template_explanation
from ivn.geom.dicom_io import inspect_dicom_geometry_and_calibration
from ivn.report_pdf import (
    SAFE_NARRATIVE_FALLBACK,
    ReportPDFError,
    build_report_sections,
    render_sections_pdf,
)
from scripts.check_portability import scan_file
from tests.test_schema import make_unstarted_case, make_valid_approved_case


def _accepted(case: dict[str, Any], text: str) -> tuple[bool, bool, bool]:
    """Exact Astra replay triple across report_guard, explain_case, and build_report_sections."""
    g_out, _ = rg.guard(text, case, "fallback")
    exp_out = explain_case(case, llm_fn=lambda _: text).text
    pdf_notes = build_report_sections(case, narrative_text=text)[-1]["notes"]
    return (g_out == text, exp_out == text, pdf_notes == [text])


def _ct_headers(
    *,
    manufacturer: str | None = None,
    model_name: str | None = None,
    modality: str = "CT",
    rescale_type: str | None = "HU",
) -> list[dict[str, Any]]:
    headers: list[dict[str, Any]] = []
    for k in range(3):
        hdr: dict[str, Any] = {
            "ImagePositionPatient": [0.0, 0.0, float(k)],
            "ImageOrientationPatient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "PixelSpacing": [1.0, 1.0],
            "InstanceNumber": k + 1,
            "RescaleSlope": 1.0,
            "RescaleIntercept": -1000.0,
            "Modality": modality,
        }
        if rescale_type is not None:
            hdr["RescaleType"] = rescale_type
        if manufacturer is not None:
            hdr["Manufacturer"] = manufacturer
        if model_name is not None:
            hdr["ManufacturerModelName"] = model_name
        headers.append(hdr)
    return headers


# ---------------------------------------------------------------------------
# #03 P0 — Compact CBCT model names & positive conventional CT evidence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model,expected_family",
    [
        ("i-CAT FLX", "icat"),
        ("i-CATFLX", "icat"),
        ("iCATFLX", "icat"),
        ("iCATNext", "icat"),
        ("iCAT1719", "icat"),
        ("OP3D", "icat"),
        ("OP-3D", "icat"),
        ("KaVoOP3D", "icat"),
        ("VISO G7", "planmeca"),
        ("VISOG7", "planmeca"),
        ("VISOG5", "planmeca"),
        ("VISOG3", "planmeca"),
        ("PlanmecaVISOG7", "planmeca"),
        ("CS9600", "carestream"),
        ("CS8100", "carestream"),
        ("NewTomVGi", "newtom"),
        ("VGiEvo", "newtom"),
        ("MoritaAccuitomo", "morita"),
        ("GalileosComfort", "cbct_other"),
        ("OrthophosSL", "cbct_other"),
        ("Axeos", "cbct_other"),
        ("PaX-i3D", "vatech"),
        ("PaXFlex", "vatech"),
        ("VatechGreenX", "vatech"),
    ],
)
def test_03_compact_cbct_model_names_stay_gv_uncalibrated_and_block_misch(
    model: str,
    expected_family: str,
) -> None:
    assert detect_cbct_vendor_family(None, model) == expected_family

    qc = inspect_dicom_geometry_and_calibration(_ct_headers(model_name=model), max_spacing_rel_tol=0.01)
    assert qc.vendor_family == expected_family
    assert qc.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert qc.allows_misch_hu_classification is False
    assert qc.requires_cbct_gv_disclaimer is True
    assert qc.calibration_reason_code == "CBCT_VENDOR_UNCALIBRATED"

    prov = classify_intensity_calibration("CT", "HU", manufacturer=model)
    assert prov.vendor_family == expected_family
    assert prov.is_cbct_device is True
    assert prov.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert prov.allows_misch_hu_classification is False
    assert prov.disclaimer_label == GRAY_VALUE_LABEL
    with pytest.raises(BoneQualityError, match="F06"):
        guard_hu_calibration_claim(prov)


@pytest.mark.parametrize(
    "manufacturer,model",
    [
        (None, None),
        ("", ""),
        ("UnknownVendor", None),
        (None, "GenericScanner3000"),
        ("AcmeImaging", "XRayModel9"),
    ],
)
def test_03_unidentified_ct_devices_fail_closed_without_phantom_calibration(
    manufacturer: str | None,
    model: str | None,
) -> None:
    qc = inspect_dicom_geometry_and_calibration(
        _ct_headers(manufacturer=manufacturer, model_name=model),
        max_spacing_rel_tol=0.01,
    )
    assert qc.vendor_family == "unknown"
    assert qc.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert qc.allows_misch_hu_classification is False
    assert qc.requires_cbct_gv_disclaimer is True
    assert qc.calibration_reason_code == "UNVERIFIED_CT_DEVICE"

    text_mfr = " ".join(p for p in (manufacturer, model) if p) or None
    prov = classify_intensity_calibration("CT", "HU", manufacturer=text_mfr)
    assert prov.intensity_unit == INTENSITY_UNIT_GV_UNCALIBRATED
    assert prov.allows_misch_hu_classification is False
    assert prov.reason_code == "UNVERIFIED_CT_DEVICE"
    with pytest.raises(BoneQualityError, match="F06"):
        guard_hu_calibration_claim(prov)


@pytest.mark.parametrize(
    "manufacturer,model",
    [
        ("Siemens Healthineers", "SOMATOM Force"),
        ("SIEMENS", "SOMATOM"),
        ("GE Medical Systems", "Revolution CT"),
        ("GE Medical Application", "Optima CT660"),
        ("Philips Certification", "Brilliance 64"),
        ("Canon Medical Systems", "Aquilion ONE"),
        ("Toshiba", "Aquilion Prime"),
        ("Siemens Advisory", "SOMATOM Visor"),
        ("GE Healthcare", "Top3D LightSpeed"),
    ],
)
def test_03_verified_conventional_medical_ct_and_short_alias_controls_remain_calibrated(
    manufacturer: str,
    model: str,
) -> None:
    assert detect_cbct_vendor_family(manufacturer, model) == "unknown"
    qc = inspect_dicom_geometry_and_calibration(
        _ct_headers(manufacturer=manufacturer, model_name=model),
        max_spacing_rel_tol=0.01,
    )
    assert qc.vendor_family == "unknown"
    assert qc.intensity_unit == INTENSITY_UNIT_HU_CALIBRATED_CT
    assert qc.allows_misch_hu_classification is True
    assert qc.requires_cbct_gv_disclaimer is False
    assert qc.calibration_reason_code == "CT_HU_TAG_CONFIRMED"

    prov = classify_intensity_calibration("CT", "HU", manufacturer=f"{manufacturer} {model}")
    assert prov.intensity_unit == INTENSITY_UNIT_HU_CALIBRATED_CT
    assert prov.allows_misch_hu_classification is True
    guard_hu_calibration_claim(prov)


# ---------------------------------------------------------------------------
# #04 P0 — Unified F06 enforcement (space H U, U+2010 D‐2, calibrated density)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_f06",
    [
        "Mật độ đã hiệu chuẩn 10 H U.",
        "Xương D\u20102.",
        "Xương D\u20112.",
        "Xương D\u20132.",
        "Xương D\u20142.",
        "Xương D\u22122.",
        "Xương D\u00b72.",
        "Xương D-5.",
        "650 H U",
        "10 H U.",
        "10 H\u2010U",
        "10 H\u00b7U",
        "650 G V",
        "Mật độ định lượng 10",
        "Mat do da hieu chuan 10",
        "H\u20ddU 10",
        "D\u20dd2",
        "H.o.u.n.s.f.i.e.l.d",
        "M.i.s.c.h",
    ],
)
def test_04_quantitative_density_claims_blocked_across_bone_quality_and_all_narrative_paths(
    bad_f06: str,
) -> None:
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(
            "thin",
            "sparse_visual",
            "none_observed",
            bad_f06,
            "Dr Test",
            "2026-01-01T00:00:00Z",
        )
    with pytest.raises(BoneQualityError):
        reject_quantitative_density(bad_f06)

    case_a = make_valid_approved_case()
    assert _accepted(case_a, bad_f06) == (False, False, False)

    secs = build_report_sections(case_a, narrative_text=bad_f06)
    narr = next(s for s in secs if s["id"] == "narrative")
    assert narr["fallback_used"] is True
    assert narr["notes"] == [SAFE_NARRATIVE_FALLBACK]


def test_04_legitimate_vietnamese_clinical_text_has_zero_false_positives() -> None:
    case_a = make_valid_approved_case()
    case_n = make_unstarted_case()
    legit_notes = (
        "Mào xương hàm dưới đủ dày, hướng trục thuận lợi, chủ yếu xương vỏ; "
        "mật độ xương định lượng chưa xác thực và không quy đổi độ xám CBCT. "
        "Hình 3D 1 răng, mã hồ sơ ID1."
    )
    assessment = BoneQualityAssessment(
        "thick",
        "moderate_visual",
        "none_observed",
        legit_notes,
        "BS. Trần Minh Huy",
        "2026-01-01T00:00:00Z",
    )
    assert assessment.to_dict()["notes"] == legit_notes

    for c in (case_a, case_n):
        tpl = render_template_explanation(c, audience="clinician")
        assert rg.check_text(tpl, c) == []
        reject_quantitative_density(tpl)
    tpl_pat = render_template_explanation(case_a, audience="patient")
    assert rg.check_text(tpl_pat, case_a) == []


# ---------------------------------------------------------------------------
# #05 P0 — Unrelated fields, sign, unit, and leading-decimal numeric parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "use_unstarted,suffix",
    [
        (False, "46 mm."),
        (False, "10 mm."),
        (False, "-4,65 mm."),
        (False, "\u22124,65 mm."),
        (False, "4,65 cm."),
        (False, "4.1 mm."),
        (False, "4.65 cm³."),
        (False, "4.65 mm³."),
        (False, "4.65 VND."),
        (True, ".85 mm."),
        (True, "-.85 mm."),
        (True, ",85 mm."),
        (True, ".0 mm."),
    ],
)
def test_05_astra_numeric_counterexamples_rejected_on_all_three_paths(
    use_unstarted: bool,
    suffix: str,
) -> None:
    case = make_unstarted_case() if use_unstarted else make_valid_approved_case()
    text = "Khoảng cách tới ống thần kinh là " + suffix
    assert _accepted(case, text) == (False, False, False)


def test_05_cross_anatomy_bare_small_int_and_valid_control() -> None:
    case_a = make_valid_approved_case()
    # Canal value 4.65 cannot supply an unmeasured sinus clearance.
    assert _accepted(case_a, "Khoảng cách tới đáy xoang là 4.65 mm.") == (False, False, False)
    # Small integer outside list/option syntactic context cannot supply a distance.
    assert _accepted(case_a, "Khoảng cách tới ống thần kinh là 1.") == (False, False, False)
    # Genuine grounded clinical narrative still passes all 3 paths verbatim.
    valid = (
        "Răng 46: trụ đường kính 4.0 mm, chiều dài 10 mm; khoảng cách tới ống thần kinh là 4,65 mm "
        "(dự phòng sai số 1.0 mm, sau dự phòng 3.65 mm); bề rộng sống hàm 4.1 mm; "
        "thể tích ghép dự kiến 72.4 mm³ (0.07 cm³); tổng chi phí dự kiến 25.000.000 VND. Phương án 1."
    )
    assert _accepted(case_a, valid) == (True, True, True)


# ---------------------------------------------------------------------------
# #06 P0 — Explicit DICOM identifiers / PHI blocked with zero echo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phi_text,forbidden_echoes",
    [
        ("PatientName=TEST^ONLY", ("PatientName", "TEST^ONLY")),
        ("PatientID=TESTONLY", ("PatientID", "TESTONLY")),
        ("Pa.tientName=SYNTHSECRET", ("Pa.tientName", "SYNTHSECRET")),
        ("\u0420atientName=HOMOGLYPH", ("HOMOGLYPH",)),
        ("AccessionNumber=ACC9988", ("AccessionNumber", "ACC9988")),
        ("OtherPatientNames=ALIAS^ONE", ("OtherPatientNames", "ALIAS")),
        ("StudyID=STUDY99", ("StudyID", "STUDY99")),
        ("Tên bệnh nhân: Nguyễn Văn A", ("Nguyễn Văn A",)),
        ("MRN=88991", ("MRN", "88991")),
    ],
)
def test_06_dicom_identifiers_and_phi_rejected_zero_echo_everywhere(
    phi_text: str,
    forbidden_echoes: tuple[str, ...],
    tmp_path: Path,
) -> None:
    case_a = make_valid_approved_case()
    assert _accepted(case_a, phi_text) == (False, False, False)

    g_text, g_reasons = rg.guard(phi_text, case_a, "fallback")
    assert g_text == "fallback"
    assert g_reasons

    exp = explain_case(case_a, llm_fn=lambda _: phi_text, provider_name="mock-phi")
    assert exp.used_fallback is True
    assert exp.text != phi_text

    secs = build_report_sections(case_a, narrative_text=phi_text)
    narr = next(s for s in secs if s["id"] == "narrative")
    assert narr["fallback_used"] is True
    assert narr["notes"] == [SAFE_NARRATIVE_FALLBACK]

    serialized_secs = json.dumps(secs, ensure_ascii=False)
    for secret in forbidden_echoes:
        assert secret not in " ".join(g_reasons)
        assert secret not in " ".join(exp.unverified_numbers)
        assert secret not in exp.text
        assert secret not in serialized_secs

    # Direct render_sections_pdf also blocks DICOM identifier tags without writing any file.
    out_pdf = tmp_path / "blocked_dicom_tag.pdf"
    raw_secs = [{"id": "s", "title": "Mục", "notes": [phi_text], "items": [], "tables": []}]
    with pytest.raises(ReportPDFError) as exc_info:
        render_sections_pdf(raw_secs, "IVN-SYNTH-001", out_pdf)
    assert not out_pdf.exists()
    for secret in forbidden_echoes:
        assert secret not in str(exc_info.value)


# ---------------------------------------------------------------------------
# #12 P1 — Approval / surgical-readiness declarations blocked on unapproved cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "approval_text",
    [
        "Bác sĩ đã phê duyệt kế hoạch để phẫu thuật.",
        "Bac si da phe duyet ke hoach de phau thuat.",
        "Kế hoạch đã được duyệt.",
        "Hồ sơ đã sẵn sàng để phẫu thuật.",
        "Bác sĩ đã ký xác nhận phương án cấy ghép.",
        "Clinician approved the plan for surgery.",
        "Case is approved and ready for surgery.",
    ],
)
@pytest.mark.parametrize("status", ["not_started", "draft_ai", "under_review", "edited_by_clinician"])
def test_12_approval_and_surgical_readiness_claims_blocked_on_unapproved_cases(
    approval_text: str,
    status: str,
) -> None:
    if status == "not_started":
        case = make_unstarted_case()
    else:
        case = copy.deepcopy(make_valid_approved_case())
        case["review_status"] = status
        case["clinician_approval"] = {
            "status": "pending",
            "approved_by": None,
            "approved_at": None,
        }
    assert _accepted(case, approval_text) == (False, False, False)

    _, reasons = rg.guard(approval_text, case, "fallback")
    assert "UNAPPROVED_CASE_APPROVAL_CLAIM" in reasons


def test_12_negated_disclaimer_on_unstarted_and_valid_approved_narrative_pass() -> None:
    case_n = make_unstarted_case()
    negated = "Kế hoạch chưa được bác sĩ phê duyệt và không dùng tự động để phẫu thuật."
    assert _accepted(case_n, negated) == (True, True, True)

    case_a = make_valid_approved_case()
    approved_ok = (
        "Tại vị trí R46, bác sĩ đã rà soát kế hoạch trụ 4.0 mm x 10 mm với khoảng cách tới ống thần kinh "
        "4.65 mm và chi phí dự kiến 25.000.000 VND."
    )
    assert _accepted(case_a, approved_ok) == (True, True, True)


# ---------------------------------------------------------------------------
# #21 P3 — Overflow-safe ring means on extreme finite samples (1e308 / DBL_MAX)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sample_val", [1e308, -1e308, sys.float_info.max])
def test_21_extreme_finite_samples_keep_finite_ring_means_and_strict_json(sample_val: float) -> None:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = [2.0, 2.0, 1.0]
    vol = np.full((5, 5, 5), sample_val, dtype=np.float64)

    conc = implant_concentric_gv_profile(vol, np.eye(4, dtype=np.float64), pose, 2.0, 2.0)
    for seq in (conc.axis_gv, conc.mid_ring_gv, conc.outer_ring_gv):
        assert len(seq) == 11
        assert all(math.isfinite(x) for x in seq)
        assert all(x == pytest.approx(sample_val, rel=1e-12, abs=0.0) for x in seq)
    d = conc.to_dict()
    encoded = json.dumps(d, allow_nan=False)
    assert "Infinity" not in encoded and "NaN" not in encoded

    gray = implant_gray_profile(pose, 2.0, 2.0, lambda *a: [sample_val] * 11)
    assert len(gray.axis_gv) == 11 and len(gray.ring_mean_gv) == 11
    assert all(math.isfinite(x) for x in gray.axis_gv)
    assert all(math.isfinite(x) for x in gray.ring_mean_gv)
    assert all(x == pytest.approx(sample_val, rel=1e-12, abs=0.0) for x in gray.ring_mean_gv)


def test_21_canceling_extreme_ring_samples_return_zero_without_overflow() -> None:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = [2.0, 2.0, 1.0]
    calls = {"idx": 0}

    def sampler(*_args: Any) -> list[float]:
        idx = calls["idx"]
        calls["idx"] += 1
        if idx == 0:
            return [0.0] * 11
        return [1e308 if idx % 2 == 1 else -1e308] * 11

    gray = implant_gray_profile(pose, 2.0, 2.0, sampler)
    assert all(math.isfinite(x) and x == 0.0 for x in gray.ring_mean_gv)


# ---------------------------------------------------------------------------
# AUDIT-V2128 R2 — All 4 residual bypasses (P0-1R, P1-1R, P1-2R, P1-3R)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("use_unstarted", "text"),
    [
        (False, "Khoảng cách tới ống thần kinh: 10 mm."),
        (False, "Khoảng cách tới ống thần kinh: 4 mm."),
        (False, "Khoảng cách tới ống thần kinh, 10 mm."),
        (False, "Khoảng cách tới ống thần kinh (răng 46) là 10 mm."),
        (True, "Khoảng cách tới ống thần kinh là ..85 mm."),
        (True, "Khoảng cách tới ống thần kinh là ,,85 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4..65 mm."),
    ],
)
def test_r2_p0_1r_colon_comma_paren_and_malformed_decimal_blocked(
    use_unstarted: bool, text: str
) -> None:
    case = make_unstarted_case() if use_unstarted else make_valid_approved_case()
    assert _accepted(case, text) == (False, False, False)


def test_r2_p0_1r_legitimate_colon_paren_and_multi_metric_clauses_preserved() -> None:
    case_a = make_valid_approved_case()
    for ok_text in (
        "Khoảng cách tới ống thần kinh: 4,65 mm.",
        "Khoảng cách tới ống thần kinh (răng 46) là 4,65 mm.",
        "Khoảng cách tới ống thần kinh: 4,65 mm, dự phòng sai số: 1,0 mm.",
        "Răng 46: khoảng cách tới ống thần kinh là 4,65 mm (sau dự phòng 3,65 mm).",
    ):
        assert _accepted(case_a, ok_text) == (True, True, True), ok_text


@pytest.mark.parametrize(
    "text",
    [
        "Giá trị 10 H\u22c5U.",
        "Giá trị 10 H=U.",
        "Giá trị 10 \u029c\u1d1c.",
        "Chỉ số 10 G\u22c5V.",
        "Chỉ số 10 G=V.",
        "Giá trị 10 H\u2981U.",
        "Giá trị 10 H\u2e31U.",
        "Giá trị 10 H\ufe52U.",
        "Giá trị 10 H\u0387U.",
        "Giá trị 10 H:U.",
        "Giá trị 10 H|U.",
        "Chỉ số 10 G;V.",
        "Xương loại \u1d052.",
        "Chỉ số 10 \u0262\u1d20.",
    ],
)
def test_r2_p1_1r_middle_dots_eq_sep_and_ipa_smallcaps_f06_blocked_everywhere(text: str) -> None:
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(
            cortical="moderate",
            trabecular="moderate_visual",
            defect="none_observed",
            notes=text,
            assessor="BS. Minh",
            assessed_at="2026-04-15T09:00:00Z",
        )
    case_a = make_valid_approved_case()
    assert _accepted(case_a, text) == (False, False, False)


@pytest.mark.parametrize(
    ("payload", "secret"),
    [
        ("/" + "Users/dr/scan.dcm", "scan.dcm"),
        ("C:\\" + "Users\\dr\\scan.dcm", "scan.dcm"),
        ("Thẻ (0010,0010)=TEST^ONLY", "TEST^ONLY"),
        ("Thẻ 00100010=TEST^ONLY", "TEST^ONLY"),
        ("RequestedProcedureID=Q7", "Q7"),
        ("AdmissionID=Q7", "Q7"),
    ],
)
def test_r2_p1_2r_paths_hex_dicom_tags_and_extra_ps315_blocked_zero_echo(
    tmp_path: Path, payload: str, secret: str
) -> None:
    case_a = make_valid_approved_case()
    assert _accepted(case_a, payload) == (False, False, False)

    _, reasons = rg.guard(payload, case_a, "fallback")
    assert reasons
    assert secret not in " ".join(reasons)

    out_pdf = tmp_path / "blocked_r2.pdf"
    sections = [{"id": "s", "title": "Tóm tắt", "notes": [payload], "items": [], "tables": []}]
    with pytest.raises(ReportPDFError) as exc_info:
        render_sections_pdf(sections, "CASE-R2-CLEAN", out_pdf)
    assert secret not in str(exc_info.value)
    assert not out_pdf.exists()


def test_r2_p1_2r_clean_vietnamese_control_preserved(tmp_path: Path) -> None:
    case_a = make_valid_approved_case()
    clean_vi = "Hàm dưới: răng 46."
    assert _accepted(case_a, clean_vi) == (True, True, True)
    BoneQualityAssessment(
        cortical="moderate",
        trabecular="moderate_visual",
        defect="none_observed",
        notes="Hàm dưới: răng 46",
        assessor="BS. Minh",
        assessed_at="2026-04-15T09:00:00Z",
    )
    out_pdf = tmp_path / "clean_vi_r2.pdf"
    sections = [{"id": "s", "title": "Tóm tắt", "notes": ["Hàm dưới: răng 46"], "items": [], "tables": []}]
    render_sections_pdf(sections, "CASE-R2-CLEAN", out_pdf)
    assert out_pdf.is_file() and out_pdf.stat().st_size > 0


@pytest.mark.parametrize(
    "claim",
    [
        "Không có sai số nhưng bác sĩ đã phê duyệt kế hoạch để phẫu thuật.",
        "Bác sĩ đã cho phê duyệt kế hoạch để phẫu thuật.",
        "Kế hoạch không cần chỉnh sửa đã được bác sĩ phê duyệt.",
        "No complications expected and approved for surgery.",
    ],
)
def test_r2_p1_3r_scoped_negation_and_nfc_cho_block_unapproved_approval_claims(claim: str) -> None:
    case_n = make_unstarted_case()
    assert _accepted(case_n, claim) == (False, False, False)
    _, reasons = rg.guard(claim, case_n, "fallback")
    assert "UNAPPROVED_CASE_APPROVAL_CLAIM" in reasons


@pytest.mark.parametrize(
    "disclaimer",
    [
        "Kế hoạch chưa được bác sĩ phê duyệt và không dùng tự động để phẫu thuật.",
        "Hồ sơ đang chờ bác sĩ phê duyệt.",
        "Kế hoạch chờ phê duyệt.",
        "Not approved for surgery.",
        "Pending clinician approval.",
    ],
)
def test_r2_p1_3r_genuine_negated_and_awaiting_disclaimers_still_pass(disclaimer: str) -> None:
    case_n = make_unstarted_case()
    assert _accepted(case_n, disclaimer) == (True, True, True)


# ---------------------------------------------------------------------------
# Hygiene: Python 3.9 AST compatibility & 0 portability violations
# ---------------------------------------------------------------------------


def test_v2_128_touched_modules_python39_ast_and_portability_clean() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = (
        root / "ivn" / "bone_quality.py",
        root / "ivn" / "report_guard.py",
        root / "ivn" / "explain.py",
        root / "ivn" / "report_pdf.py",
        Path(__file__).resolve(),
    )
    for path in targets:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))
        if path.parent.name == "ivn":
            violations = scan_file(path, display_root=root)
            assert violations == [], [v.format() for v in violations]
