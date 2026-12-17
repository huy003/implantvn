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
import hashlib
import json
import math
import sys
import uuid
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
from ivn.explain import (
    ExplainError,
    build_explanation_prompt,
    explain_case,
    render_template_explanation,
)
from ivn.geom.dicom_io import inspect_dicom_geometry_and_calibration
from ivn.report_pdf import (
    SAFE_NARRATIVE_FALLBACK,
    ReportPDFError,
    _phi_value_kind,
    _render_sections_pdf_pure_python,
    build_report_sections,
    extract_pdf_text_lines,
    generate_report_pdf_from_file,
    render_sections_pdf,
)
from ivn.schema_validate import SchemaValidationError, loads_case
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
# AUDIT-V2128R (R3) — All 5 blocking findings (P0-1R2, P0-2R2, P1-1R2, P1-2R2, P1-3R2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Khoảng cách tới ống thần kinh:\n10 mm.",
        "Khoảng cách tới ống thần kinh:\n- 10 mm.",
        "Khoảng cách tới ống thần kinh (BS. Minh đo) là 10 mm.",
        "Khoảng cách tới ống thần kinh (TS. PGS. Minh đo) là 10 mm.",
        "Khoảng cách tới ống thần kinh (theo trụ 4.0 mm) là 10 mm.",
        "Khoảng cách tới ống thần kinh (sau dự phòng 3.65 mm): 10 mm.",
        "Khoảng cách tới ống thần kinh; 10 mm.",
        "Khoảng cách tới đáy xoang:\n4.65 mm.",
        "Khoảng cách tới đáy xoang (BS. Minh đo): 4.65 mm.",
        "Khoảng cách tới đáy xoang (sau dự phòng 3.65 mm): 3.65 mm.",
        "Khoảng cách tới ống thần kinh là 4.65 mm (trụ 4.0 mm x 4.65 mm).",
        "Khoảng cách tới ống thần kinh. 10 mm.",
    ],
)
def test_r3_p0_1r2_decimals_abbreviations_newlines_semicolons_and_parens_preserve_bucket(
    text: str,
) -> None:
    case_a = make_valid_approved_case()
    assert _accepted(case_a, text) == (False, False, False)


def test_r3_p0_1r2_legitimate_abbreviations_newlines_and_parens_controls_pass() -> None:
    case_a = make_valid_approved_case()
    for ok_text in (
        "Khoảng cách tới ống thần kinh:\n4,65 mm.",
        "Khoảng cách tới ống thần kinh:\n- 4,65 mm.",
        "Khoảng cách tới ống thần kinh (BS. Minh đo) là 4,65 mm.",
        "Khoảng cách tới ống thần kinh (sau dự phòng 3.65 mm): 4.65 mm.",
        "Khoảng cách tới ống thần kinh là 4.65 mm (trụ 4.0 mm x 10 mm).",
        "Răng 46: tại độ sâu 0 mm, bề rộng xương trước ghép 4.1 mm (thiếu 2.9 mm); tại độ sâu 6 mm đạt 7.0 mm (thiếu 0 mm).",
    ):
        assert _accepted(case_a, ok_text) == (True, True, True), ok_text


@pytest.mark.parametrize(
    ("use_unstarted", "text"),
    [
        (False, "Khoảng cách tới ống thần kinh là 4.65e1 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65e-1 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65e10 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65e2 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65.99 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4,65,99 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65,99 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 \uff43m."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 in."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 ft."),
        (False, "Khoảng cách tới ống thần kinh là 4.65x99 mm."),
        (True, "Khoảng cách tới ống thần kinh là \u00b9\u2070 mm."),
        (True, "Khoảng cách tới ống thần kinh là \u2469 mm."),
        (True, "Khoảng cách tới ống thần kinh là \u00bd mm."),
        (False, "Khoảng cách tới ống thần kinh là \u00bd mm."),
        (False, "Khoảng cách tới ống thần kinh là \u2776 mm."),
        (False, "Khoảng cách tới ống thần kinh là \u2167 mm."),
        (True, "Khoảng cách tới ống thần kinh:\n3. mm"),
        (True, "Khoảng cách tới ống thần kinh:\n2) mm"),
        (False, "Sai số dự phòng:\n1. cm"),
        (False, "Sai số dự phòng:\n1) cm"),
    ],
)
def test_r3_p0_2r2_scientific_multisep_fullwidth_imperial_unicode_numerals_and_list_units_blocked(
    use_unstarted: bool,
    text: str,
) -> None:
    case = make_unstarted_case() if use_unstarted else make_valid_approved_case()
    assert _accepted(case, text) == (False, False, False)


@pytest.mark.parametrize(
    "text",
    [
        "Giá trị 10 HUraw.",
        "Giá trị 10 HUs.",
        "Giá trị 10 HUmean.",
        "Giá trị 10 GVraw.",
        "Giá trị 10 GVmean.",
        "Độ xám trung bình: 850",
        "Độ xám trung bình: 10",
        "Độ xám trung bình là 10",
        "Độ xám CBCT: 10",
        "Mật độ xương trung bình: 10",
        "Mật độ xương đạt khoảng 10",
        "Chỉ số GV là 10",
        "Giá trị 10 H\u0302U.",
        "Giá trị 10 HU\u0304.",
        "Chỉ số 10 G\u0307V.",
        "Giá trị 10 \u04baU.",
        "Giá trị 10 H\u054d.",
        "Giá trị 10 \u0570\u057d.",
        "Chỉ số 10 G\u0474.",
        "Chỉ số 10 \u050cV.",
        "Giá trị 10 \u0126U.",
        "Giá trị 10 H,U.",
        "Giá trị 10 H+U.",
        "Giá trị 10 H*U.",
        "Giá trị 10 H(U).",
        "Xương D,2.",
        "Xương boneD=2.",
        "Xương D\u03072.",
        "Xương Đ2.",
    ],
)
def test_r3_p1_1r2_combining_marks_suffixed_hu_gv_compound_vi_homoglyphs_and_separators_blocked(
    text: str,
) -> None:
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(
            cortical="moderate",
            trabecular="moderate_visual",
            defect="none_observed",
            notes=text,
            assessor="BS. Minh",
            assessed_at="2026-04-15T09:00:00Z",
        )
    assert rg.check_narrative_f06(text) == ["F06_DENSITY_CLAIM_DETECTED"]
    case_a = make_valid_approved_case()
    assert _accepted(case_a, text) == (False, False, False)


@pytest.mark.parametrize(
    ("payload", "secret"),
    [
        ("Thẻ 0010:0010=TEST^ONLY", "TEST^ONLY"),
        ("(0010:0010)=TEST^ONLY", "TEST^ONLY"),
        ("0010,0010=TEST^ONLY", "TEST^ONLY"),
        ("[0010,0010]=TEST^ONLY", "TEST^ONLY"),
        ("0010-0010=TEST^ONLY", "TEST^ONLY"),
        ("0010_0010=TEST^ONLY", "TEST^ONLY"),
        ("Thẻ 0008:0050=ACC99", "ACC99"),
        ("/" + "root/scans/scan.dcm", "scan.dcm"),
        ("/" + "data/clinic/scan.dcm", "scan.dcm"),
        ("/" + "usr/local/clinic/scan.dcm", "scan.dcm"),
        ("//fileserver/share/scan.dcm", "scan.dcm"),
        ("\\\\?\\UNC\\fileserver\\share\\scan.dcm", "scan.dcm"),
        ("smb://fileserver/share/scan.dcm", "scan.dcm"),
    ],
)
def test_r3_p1_2r2_hex_dicom_delimiters_and_nonhome_unc_smb_paths_blocked_zero_echo(
    tmp_path: Path,
    payload: str,
    secret: str,
) -> None:
    case_a = make_valid_approved_case()
    assert _accepted(case_a, payload) == (False, False, False)

    _, reasons = rg.guard(payload, case_a, "fallback")
    assert reasons
    assert secret not in " ".join(reasons)

    exp = explain_case(case_a, llm_fn=lambda _: payload, provider_name="mock-r3-phi")
    assert exp.used_fallback is True
    assert secret not in " ".join(exp.unverified_numbers)
    assert secret not in exp.text

    # String, bytes, and nested-dict leaves in render_sections_pdf must all block with 0 echo.
    for idx, leaf_sec in enumerate(
        (
            {"id": "s", "title": "T", "notes": [payload], "items": [], "tables": []},
            {"id": "s", "title": "T", "notes": [payload.encode("utf-8")], "items": [], "tables": []},
            {"id": "s", "title": "T", "notes": [], "items": [{"label": "K", "value": payload}], "tables": []},
        )
    ):
        out_pdf = tmp_path / f"blocked_r3_{idx}.pdf"
        with pytest.raises(ReportPDFError) as exc_info:
            render_sections_pdf([leaf_sec], "CASE-R3-CLEAN", out_pdf, allow_fallback=True)
        assert secret not in str(exc_info.value)
        assert not out_pdf.exists()


@pytest.mark.parametrize(
    ("cf_payload", "secret"),
    [
        ("M\u200bRN=88991", "88991"),
        ("na\u200bme=TEST^ONLY", "TEST^ONLY"),
        ("D\u200bOB=1990", "1990"),
        ("T\u200bel: 12345", "12345"),
    ],
)
def test_r3_p1_2r2_cf_zero_width_short_phi_markers_blocked_in_pdf(
    tmp_path: Path,
    cf_payload: str,
    secret: str,
) -> None:
    case_a = make_valid_approved_case()
    assert _accepted(case_a, cf_payload) == (False, False, False)
    out_pdf = tmp_path / "blocked_cf.pdf"
    sections = [{"id": "s", "title": "T", "notes": [cf_payload], "items": [], "tables": []}]
    with pytest.raises(ReportPDFError) as exc_info:
        render_sections_pdf(sections, "CASE-R3-CLEAN", out_pdf, allow_fallback=True)
    assert secret not in str(exc_info.value)
    assert not out_pdf.exists()


@pytest.mark.parametrize(
    ("bad_case_id", "secret"),
    [
        ("PatientName=TEST^ONLY", "TEST^ONLY"),
        ("(0010,0010)=TEST^ONLY", "TEST^ONLY"),
        ("0010:0010=TEST^ONLY", "TEST^ONLY"),
        ("/" + "Users/dr/scan.dcm", "scan.dcm"),
        ("RequestedProcedureID=Q7", "Q7"),
        ("AdmissionID=Q7", "Q7"),
    ],
)
def test_r3_p1_2r2_case_id_phi_dicom_and_paths_blocked_with_zero_echo(
    bad_case_id: str,
    secret: str,
) -> None:
    bad_case = copy.deepcopy(make_valid_approved_case())
    bad_case["case_id"] = bad_case_id
    with pytest.raises(ReportPDFError) as exc_info:
        build_report_sections(bad_case)
    msg = str(exc_info.value)
    assert secret not in msg
    assert bad_case_id not in msg


@pytest.mark.parametrize(
    ("mut_payload", "secret"),
    [
        ("PatientName=TEST^ONLY", "TEST^ONLY"),
        ("/" + "Users/dr/scan.dcm", "scan.dcm"),
        ("(0010,0010)=TEST^ONLY", "TEST^ONLY"),
        ("0010:0010=TEST^ONLY", "TEST^ONLY"),
        ("RequestedProcedureID=Q7", "Q7"),
        ("M\u200bRN=88991", "88991"),
    ],
)
def test_r3_p1_2r2_toctou_mutating_str_object_blocked_before_pdf_write(
    tmp_path: Path,
    mut_payload: str,
    secret: str,
) -> None:
    class _StatefulPhiLeaf:
        def __init__(self, target: str) -> None:
            self.calls = 0
            self.target = target

        def __str__(self) -> str:
            self.calls += 1
            return "Ghi chú hợp lệ" if self.calls == 1 else self.target

    for idx, renderer in enumerate(
        (
            lambda s, p: render_sections_pdf(s, "CASE-R3-CLEAN", p, allow_fallback=True),
            lambda s, p: _render_sections_pdf_pure_python(s, "CASE-R3-CLEAN", p),
        )
    ):
        out_pdf = tmp_path / f"toctou_r3_{idx}.pdf"
        secs = [{"id": "s", "title": "T", "notes": [_StatefulPhiLeaf(mut_payload)], "items": [], "tables": []}]
        with pytest.raises(ReportPDFError) as exc_info:
            renderer(secs, out_pdf)
        assert secret not in str(exc_info.value)
        assert not out_pdf.exists()


@pytest.mark.parametrize(
    "claim",
    [
        "Không có biến chứng và sẵn sàng để phẫu thuật.",
        "Không có sai số và bác sĩ phê duyệt kế hoạch để phẫu thuật.",
        "Không cần ghép xương và đủ điều kiện phẫu thuật.",
        "Kế hoạch không cần chỉnh sửa được bác sĩ phê duyệt.",
        "Hồ sơ không có sai số vì thế sẵn sàng để phẫu thuật.",
        "Hồ sơ không gặp vấn đề gì — sẵn sàng để phẫu thuật.",
        "Surgeon can proceed with approved surgical plan.",
        "Team can execute authorized surgical placement.",
        "Clinic can use this finalized surgical plan.",
        "Clinician can proceed ready for surgery.",
        "Plan with no bone deficit is approved for surgery.",
        "Plan with no complications is ready for surgery.",
        "Implant plan without complications is finalized for surgery.",
        "No complications expected - approved for surgery.",
        "No complications expected — approved for surgery.",
        "No complications expected / approved for surgery.",
        "Case with no defects is clinician approved.",
        "Never failed QC is signed off.",
    ],
)
def test_r3_p1_3r2_va_dash_english_can_and_unrelated_negation_blocked_on_unapproved_cases(
    claim: str,
) -> None:
    case_n = make_unstarted_case()
    assert _accepted(case_n, claim) == (False, False, False)
    _, reasons = rg.guard(claim, case_n, "fallback")
    assert "UNAPPROVED_CASE_APPROVAL_CLAIM" in reasons


@pytest.mark.parametrize(
    "disclaimer",
    [
        "Kế hoạch cần bác sĩ phê duyệt trước khi phẫu thuật.",
        "Kế hoạch cần được bác sĩ phê duyệt trước khi tiến hành phẫu thuật.",
        "Not yet approved for surgery.",
        "Plan has not been approved for surgery.",
        "Awaiting doctor approval.",
    ],
)
def test_r3_p1_3r2_predicate_adjacent_disclaimers_continue_to_pass(disclaimer: str) -> None:
    case_n = make_unstarted_case()
    assert _accepted(case_n, disclaimer) == (True, True, True)


# ---------------------------------------------------------------------------
# AUDIT-V2128R2 (R4) — All 6 findings (P0-1R3, P0-2R3, P1-1R3, P1-2R3, P1-3R3, P2-1R3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Răng 46 (khoảng cách tới ống thần kinh (BS. Minh đo: 10 mm)).",
        "Răng 46 (khoảng cách tới đáy xoang (ước lượng: 4.65 mm)).",
        "Răng 46 [khoảng cách tới ống thần kinh (đo: 10 mm)].",
        "Răng 46 (khoảng cách tới ống thần kinh [BS. Minh đo]): 10 mm.",
        "Khoảng cách tới đáy xoang sau dự phòng là 3.65 mm.",
        "Khoảng cách tới chân răng kế cận sau dự phòng là 3.65 mm.",
        "Khoảng cách tới đáy xoang theo dự phòng sai số là 1.0 mm.",
        "Khoảng cách tới đáy xoang từ mào xương là 6 mm.",
        "Từ mào xương tới ống thần kinh là 6 mm.",
        "Khoảng cách tới đáy xoang không thiếu hụt là 2.9 mm.",
        "Khoảng cách tới ống thần kinh theo BS. N. Minh là 10 mm.",
        "Canal clearance per Dr. A. Smith is 10 mm.",
        "Khoảng cách tới ống thần kinh... là 10 mm.",
        "Khoảng cách tới đáy xoang... là 4.65 mm.",
        "Khoảng cách tới ống thần kinh là c10 mm.",
        "Khoảng cách tới đáy xoang là s4.65 mm.",
        "Khoảng cách tới ống thần kinh {theo trụ 4.0 mm} là 10 mm.",
        "Răng 46 {khoảng cách tới đáy xoang {ước lượng: 4.65 mm}}.",
        "Khoảng cách tới đáy xoang (sau dự phòng: 3.65 mm).",
        "Khoảng cách tới đáy xoang (thiếu hụt: 2.9 mm).",
        "Khoảng cách tới đáy xoang (mào xương: 6 mm).",
        "Khoảng cách tới ống thần kinh. là 10 mm.",
        "Khoảng cách tới đáy xoang? là 4.65 mm.",
        "Khoảng cách tới ống thần kinh là _10 mm.",
        "Khoảng cách tới ống thần kinh là a.85 mm.",
        "Khoảng cách tới ống thần kinh là L10 mm.",
        "Khoảng cách tới đáy xoang là Ø4.0 mm.",
    ],
)
def test_r4_p0_1r3_nested_parens_scoped_modifiers_initials_ellipsis_and_prefixed_blocked(
    text: str,
) -> None:
    case_a = make_valid_approved_case()
    assert _accepted(case_a, text) == (False, False, False)


def test_r4_p0_1r3_legitimate_nested_and_budget_controls_pass() -> None:
    case_a = make_valid_approved_case()
    for ok_text in (
        "Răng 46 (khoảng cách tới ống thần kinh (BS. Minh đo: 4.65 mm)).",
        "Khoảng cách tới ống thần kinh theo BS. N. Minh là 4.65 mm (sau dự phòng 3.65 mm).",
        "Khoảng cách tới ống thần kinh là 4.65 mm; tại độ sâu 6 mm, bề rộng xương 7.0 mm (thiếu 0 mm).",
    ):
        assert _accepted(case_a, ok_text) == (True, True, True), ok_text


@pytest.mark.parametrize(
    ("use_unstarted", "text"),
    [
        (False, "Khoảng cách tới ống thần kinh là 4.65_99 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65_000 mm."),
        (False, "Chiều dài trụ là 10_000 mm."),
        (False, "Đường kính trụ là 4_5 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 (cm)."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 [cm]."),
        (False, "Khoảng cách tới ống thần kinh là 4.65-cm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65/cm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65_cm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 - (cm)."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 : cm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 (in)."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 (%)."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 (mm³)."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 (VND)."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 centimeters."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 meters."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 mét."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 xăng-ti-mét."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 microns."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 mils."),
        (False, "Khoảng cách tới ống thần kinh là 4.65k mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 N/cm."),
        (False, 'Khoảng cách tới ống thần kinh là 4.65".'),
        (False, "Khoảng cách tới ống thần kinh là 4.65'."),
        (False, "Khoảng cách tới ống thần kinh là 4.65\u201d."),
        (False, "Khoảng cách tới ống thần kinh là 4.65\u2019."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 e1 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 E10 mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65^2 mm."),
        (True, "Khoảng cách tới ống thần kinh:\n3) (mm)"),
        (True, "Khoảng cách tới ống thần kinh:\n3. (mm)"),
        (True, "Khoảng cách tới ống thần kinh:\n3. - mm"),
        (True, "Khoảng cách tới ống thần kinh:\n3.) mm"),
        (True, "Khoảng cách tới ống thần kinh:\n3.\nmm"),
        (True, "Khoảng cách tới ống thần kinh:\n3. millimeters"),
        (True, "mục 3 (mm)"),
        (True, "Khoảng cách tới ống thần kinh:\n3. in."),
        (True, "Khoảng cách tới ống thần kinh:\n3. in"),
    ],
)
def test_r4_p0_2r3_underscores_punct_spelled_multiplier_space_sci_and_list_units_blocked(
    use_unstarted: bool,
    text: str,
) -> None:
    case = make_unstarted_case() if use_unstarted else make_valid_approved_case()
    assert _accepted(case, text) == (False, False, False)


@pytest.mark.parametrize(
    "text",
    [
        "Mật độ xương vỏ là 10.",
        "Mật độ xương xốp: 10.",
        "Mật độ xương bè: 10.",
        "Mật độ xương có giá trị 10.",
        "Độ xám quanh trụ là 10.",
        "Độ xám dọc trục: 10.",
        "Độ xám vùng răng 46: 10.",
        "Độ xám trung bình ở vị trí implant là 10.",
        "Mức xám trung bình: 10.",
        "Mật độ CBCT đã hiệu chuẩn.",
        "Độ xám CBCT đã hiệu chuẩn.",
        "Calibrated bone density.",
        "Chỉ số độ xám trên CBCT là 10.",
        "Chỉ số GV trên CBCT là 10.",
        "GV is 10.",
        "GV value 10.",
        "Bone density is 10.",
        "Gray level: 10.",
        "Greyscale: 10.",
        "Giá trị 10 HUCBCT.",
        "10 GVCBCT.",
        "10 CBCTHU.",
        "10 MEANHU.",
        "10 RAWGV.",
        "10 BONEHU.",
        "10 huindex.",
        "10 gvindex.",
        "Xương BONED2.",
        "Xương boned2.",
        "Xương TYPED2.",
        "Xương CLASSD2.",
        "BONED=2.",
        "boned=2.",
        "Giá trị 10 H'U.",
        '10 H"U.',
        "10 H{U}.",
        "10 H<U>.",
        "10 H×U.",
        "10 H  -  U.",
        "10 G'V.",
        "10 H\u02bcU.",
        "10 H\u03a5.",
        "10 \ua7aaU.",
        "10 G\ua75e.",
    ],
)
def test_r4_p1_1r3_natural_vi_en_density_compounds_boned2_lm_and_homoglyphs_blocked(
    text: str,
) -> None:
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(
            cortical="moderate",
            trabecular="moderate_visual",
            defect="none_observed",
            notes=text,
            assessor="BS. Minh",
            assessed_at="2026-04-15T09:00:00Z",
        )
    assert rg.check_narrative_f06(text) == ["F06_DENSITY_CLAIM_DETECTED"]
    case_a = make_valid_approved_case()
    assert _accepted(case_a, text) == (False, False, False)


def test_r4_p1_1r3_clean_controls_preserved() -> None:
    for assessor in ("BS. Ái", "BS. A\u0301i"):
        item = BoneQualityAssessment(
            cortical="moderate",
            trabecular="moderate_visual",
            defect="none_observed",
            notes="Hàm dưới: răng 46; mật độ xương định lượng chưa xác thực và không quy đổi độ xám CBCT.",
            assessor=assessor,
            assessed_at="2026-04-15T09:00:00Z",
        )
        reject_quantitative_density(item)
    for chart_label in (
        "Biểu đồ: Hồ sơ GV chưa hiệu chuẩn theo độ sâu",
        "GV chưa hiệu chuẩn — Giá trị xám CBCT tương đối theo độ sâu, không quy đổi sang mật độ định lượng.",
        "GV chưa hiệu chuẩn (trục)",
        "GV",
    ):
        reject_quantitative_density(chart_label)


@pytest.mark.parametrize(
    ("payload", "secret"),
    [
        ("Thẻ 0010, 0010=TEST^ONLY", "TEST^ONLY"),
        ("0010 : 0010=TEST^ONLY", "TEST^ONLY"),
        ("0010 - 0010=TEST^ONLY", "TEST^ONLY"),
        ("0010.0010=TEST^ONLY", "TEST^ONLY"),
        ("0010/0010=TEST^ONLY", "TEST^ONLY"),
        ("Thẻ 0010 0010=TEST^ONLY", "TEST^ONLY"),
        ("Thẻ 0008, 0050=ACC99", "ACC99"),
        ("Thẻ 0008 : 0050=ACC99", "ACC99"),
        ("id:0010:0010=TEST^ONLY", "TEST^ONLY"),
        ("field:0010,0010=TEST^ONLY", "TEST^ONLY"),
        ("code_0010:0010=TEST^ONLY", "TEST^ONLY"),
        ("id-0010-0010=TEST^ONLY", "TEST^ONLY"),
        ("Thẻ (0x0010, 0x0010)=TEST^ONLY", "TEST^ONLY"),
        ("Thẻ (300E,0008)=DR^SECRET", "DR^SECRET"),
        ("0010:0010-CAFE", "CAFE"),
        ("pt_name=TEST^ONLY", "TEST^ONLY"),
        ("user_name=TEST^ONLY", "TEST^ONLY"),
        ("..\\scans\\cbct.dcm", "cbct.dcm"),
        ("./scans/cbct.dcm", "cbct.dcm"),
        ("C:a.dcm", "a.dcm"),
        ("Tệp-/clinic/scans/scan.dcm", "scan.dcm"),
    ],
)
def test_r4_p1_2r3_spaced_hex_dicom_0x_300e_pt_name_and_relative_paths_blocked_zero_echo(
    tmp_path: Path,
    payload: str,
    secret: str,
) -> None:
    case_a = make_valid_approved_case()
    assert _accepted(case_a, payload) == (False, False, False)

    _, reasons = rg.guard(payload, case_a, "fallback")
    assert reasons
    assert secret not in " ".join(reasons)

    exp = explain_case(case_a, llm_fn=lambda _: payload, provider_name="mock-r4-phi")
    assert exp.used_fallback is True
    assert secret not in " ".join(exp.unverified_numbers)
    assert secret not in exp.text

    out_pdf = tmp_path / "blocked_r4.pdf"
    sections = [{"id": "s", "title": "T", "notes": [payload], "items": [], "tables": []}]
    with pytest.raises(ReportPDFError) as exc_info:
        render_sections_pdf(sections, "CASE-R4-CLEAN", out_pdf, allow_fallback=True)
    assert secret not in str(exc_info.value)
    assert not out_pdf.exists()


def test_r4_p1_2r3_non_str_and_spaced_case_id_blocked_with_zero_echo() -> None:
    class _PhiObj:
        def __str__(self) -> str:
            return "PatientName=TEST^ONLY"

    class _PhiReprObj:
        def __str__(self) -> str:
            return "CASE-CLEAN"

        def __repr__(self) -> str:
            return "PatientName=TEST^ONLY"

    class _FlippingCaseId:
        def __init__(self) -> None:
            self.calls = 0

        def __str__(self) -> str:
            self.calls += 1
            return "CASE-CLEAN" if self.calls == 1 else "PatientName=TEST^ONLY"

        def __repr__(self) -> str:
            self.calls += 1
            return "CASE-CLEAN" if self.calls <= 2 else "PatientName=TEST^ONLY"

    for bad_case_id, secret in (
        ("0010, 0010=TEST^ONLY", "TEST^ONLY"),
        ("id:0010:0010=TEST^ONLY", "TEST^ONLY"),
        (b"PatientName=TEST^ONLY", "TEST^ONLY"),
        (b"0010:0010=TEST^ONLY", "TEST^ONLY"),
        (b"/" + b"Users/dr/scan.dcm", "scan.dcm"),
        (_PhiObj(), "TEST^ONLY"),
        (_PhiReprObj(), "TEST^ONLY"),
        (_FlippingCaseId(), "TEST^ONLY"),
    ):
        bad_case = copy.deepcopy(make_valid_approved_case())
        bad_case["case_id"] = bad_case_id
        with pytest.raises(ReportPDFError) as exc_info:
            build_report_sections(bad_case)
        assert secret not in str(exc_info.value)


@pytest.mark.parametrize(
    "claim",
    [
        "Bác sĩ cần tiến hành phẫu thuật.",
        "Cần tiến hành cấy ghép implant ngay.",
        "Cần thực hiện đặt implant.",
        "Bắt buộc tiến hành phẫu thuật.",
        "Yêu cầu tiến hành phẫu thuật.",
        "Kế hoạch không còn cần bác sĩ phê duyệt.",
        "Kế hoạch chẳng cần bác sĩ phê duyệt.",
        "Hồ sơ không hề cần bác sĩ phê duyệt.",
        "Kế hoạch không chờ bác sĩ phê duyệt.",
        "Hồ sơ không còn chờ bác sĩ phê duyệt.",
        "Hồ sơ không đợi bác sĩ phê duyệt.",
        "Kế hoạch không phải chưa được bác sĩ phê duyệt.",
        "Kế hoạch không thể không phê duyệt.",
        "No longer not approved for surgery.",
        "Cannot be not approved for surgery.",
        "Plan does not need signed off.",
        "Case is not pending doctor approved.",
        "BS. duyệt kế hoạch.",
        "BS duyệt kế hoạch.",
        "Plan is ready to proceed with surgery.",
        "Plan is cleared to operate.",
        "Plan is finalized.",
        "Surgeon approval granted for surgery.",
        "Clinician approval confirmed.",
        "Cleared for clinical placement.",
        "Bác sĩ đã xác nhận kế hoạch.",
        "Bác sĩ đã đồng ý kế hoạch phẫu thuật.",
        "Plan must proceed with surgery.",
        "Doctor needs to perform surgery.",
    ],
)
def test_r4_p1_3r3_modals_negated_awaiting_double_neg_and_bs_claims_blocked(claim: str) -> None:
    case_n = make_unstarted_case()
    assert _accepted(case_n, claim) == (False, False, False)
    _, reasons = rg.guard(claim, case_n, "fallback")
    assert "UNAPPROVED_CASE_APPROVAL_CLAIM" in reasons


@pytest.mark.parametrize(
    "disclaimer",
    [
        "Kế hoạch chưa được BS. phê duyệt.",
        "Hồ sơ đang chờ BS. phê duyệt.",
        "Kế hoạch cần BS. phê duyệt trước khi phẫu thuật.",
        "Kế hoạch cần BS. phê duyệt để phẫu thuật.",
    ],
)
def test_r4_p1_3r3_bs_abbreviated_disclaimers_pass_without_fp(disclaimer: str) -> None:
    case_n = make_unstarted_case()
    assert _accepted(case_n, disclaimer) == (True, True, True)


def test_r4_p2_1r3_english_numbered_list_in_and_sha256_uuid_zero_fp(tmp_path: Path) -> None:
    case_a = make_valid_approved_case()
    assert _accepted(case_a, "1. In this case, canal clearance is 4.65 mm.") == (True, True, True)
    assert _accepted(case_a, "COL_IDX | COL_NAME | COL_VAL") == (True, True, True)
    assert _accepted(case_a, "ImagePositionPatient") == (True, True, True)

    sha_tok = "ab1234567890cd" + "a" * 50
    uuid_tok = "12345678-0010-0010-abcd-1234567890ab"
    assert rg.check_narrative_phi(sha_tok) == []
    assert rg.check_narrative_phi(uuid_tok) == []
    assert rg.check_narrative_phi("39a20efc2da8a90e0320090872be5daa936687d0bb2a12cba76fcccb8cea474d") == []
    assert rg.check_narrative_phi("62d46b01-4143-557a-9b14-8c12e7133783") == []

    out_pdf = tmp_path / "r4_clean_controls.pdf"
    sections = [
        {
            "id": "s",
            "title": "Controls",
            "notes": ["COL_IDX | COL_NAME | COL_VAL", "ImagePositionPatient", sha_tok, uuid_tok],
            "items": [],
            "tables": [],
        }
    ]
    render_sections_pdf(sections, "CASE-R4-CLEAN", out_pdf, allow_fallback=True)
    assert out_pdf.is_file() and out_pdf.stat().st_size > 0


# ---------------------------------------------------------------------------
# AUDIT-V2128R3 (R5) — All 6 findings (P0-1R4, P0-2R4, P1-1R4, P1-2R4, P1-3R4, P2-1R4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Không va chạm ống thần kinh và khoảng cách tới đáy xoang là 4.65 mm.",
        "Khoảng cách tới ống thần kinh đạt chuẩn nhưng tới đáy xoang là 4.65 mm.",
        "Khoảng cách tới ống thần kinh và đáy xoang đều là 4.65 mm.",
        "Khoảng cách tới đáy xoang và ống thần kinh đều là 4.65 mm.",
        "Khoảng cách tới đáy xoang và ống thần kinh là 4.65 mm.",
        "Khoảng cách tới đáy xoang, ống thần kinh là 4.65 mm.",
        "An toàn với ống thần kinh và khoảng cách tới chân răng kế cận là 4.65 mm.",
        "Canal is safe and sinus clearance is 4.65 mm.",
        "Canal is safe and root clearance is 4.65 mm.",
        "Sinus and canal clearance is 4.65 mm.",
        "Trụ đặt gần ống thần kinh có đường kính 4.65 mm.",
        "Trụ đặt gần ống thần kinh có chiều dài 4.65 mm.",
        "Bề rộng sống hàm gần ống thần kinh là 4.65 mm.",
        "Ridge width near the canal is 4.65 mm.",
        "Bề rộng sống hàm trên ống thần kinh là 4.65 mm.",
        "Đường kính trụ implant sau dự phòng là 3.65 mm.",
        "Khoảng cách tới đáy xoang:\nđộ sâu là 6 mm.",
        "Khoảng cách tới đáy xoang:\nmào xương là 6 mm.",
        "Khoảng cách tới đáy xoang:\nkhông thiếu hụt là 2.9 mm.",
        "Khoảng cách tới ống thần kinh:\nđộ sâu là 6 mm.",
        "Khoảng cách tới đáy xoang; độ sâu là 6 mm.",
        "Khoảng cách tới đáy xoang, trụ implant, sau dự phòng là 3.65 mm.",
        "Khoảng cách tới đáy xoang, thành xương, theo dự phòng sai số là 1.0 mm.",
        "Khoảng cách tới đáy xoang, bề rộng sống hàm, sau dự phòng là 3.65 mm.",
        "Khoảng cách tới ống thần kinh theo Assoc. Prof. Smith là 10 mm.",
    ],
)
def test_r5_p0_1r4_rightmost_subject_conjoined_targets_colon_newline_and_budget_scoping(
    text: str,
) -> None:
    case_a = make_valid_approved_case()
    assert _accepted(case_a, text) == (False, False, False)


def test_r5_p0_1r4_dual_anatomy_and_compound_clause_controls() -> None:
    dual_case = copy.deepcopy(make_valid_approved_case())
    dual_case["measurements"].append(
        {
            "id": "m-sinus-r5",
            "type": "clearance_sinus",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": 8.2,
            "error_budget_mm": 0.5,
            "value_after_budget_mm": 7.7,
            "discretization_mm": 0.2,
            "collision": False,
            "interior_overlap": False,
            "contact_within_discretization": False,
            "closest_implant_point_lps": [0.0, 0.0, -11.0],
        }
    )
    assert _accepted(
        dual_case, "Không va chạm đáy xoang và khoảng cách tới chân răng kế cận là 8.2 mm."
    ) == (False, False, False)
    assert _accepted(
        dual_case, "Khoảng cách tới ống thần kinh và đáy xoang đều là 8.2 mm."
    ) == (False, False, False)
    assert _accepted(
        dual_case, "Không va chạm ống thần kinh và khoảng cách tới đáy xoang là 8.2 mm."
    ) == (True, True, True)
    assert _accepted(
        dual_case, "Khoảng cách tới ống thần kinh theo Assoc. Prof. Smith là 4.65 mm."
    ) == (True, True, True)


@pytest.mark.parametrize(
    ("use_unstarted", "text"),
    [
        (False, "Khoảng cách tới ống thần kinh là (4.65) cm."),
        (False, "Khoảng cách tới ống thần kinh là [4.65] cm."),
        (False, 'Khoảng cách tới ống thần kinh là "4.65" cm.'),
        (False, "Khoảng cách tới ống thần kinh là {4.65} cm."),
        (False, "Khoảng cách tới ống thần kinh là <4.65> cm."),
        (False, "Khoảng cách tới ống thần kinh là (4.65) %."),
        (False, "Khoảng cách tới ống thần kinh là (4.65) inches."),
        (False, "Khoảng cách tới ống thần kinh là (4.65) VND."),
        (False, "Khoảng cách tới ống thần kinh là (4.65) mm³."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 = cm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 * cm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 <cm>."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 ~ cm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 · cm."),
        (False, "Lực vặn trụ là 10 N-cm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 N/mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 rad."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 radians."),
        (False, "Thời gian hồi phục là 4 months."),
        (False, "Healing takes 4 weeks."),
        (False, "Follow-up in 10 days."),
        (False, "Implant lasts 10 years."),
        (False, "Recovery window is 4 hours."),
        (False, "Duration is 10 minutes."),
        (False, "Hold for 10 seconds."),
        (False, "Chi phí dự kiến là 25.000.000 $."),
        (False, "Chi phí dự kiến là $25.000.000."),
        (False, "Chi phí dự kiến là €25.000.000."),
        (False, "Chi phí dự kiến là £25.000.000."),
        (False, "Chi phí dự kiến là ¥25.000.000."),
        (False, "Chi phí dự kiến là ₫25.000.000."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 €."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 £."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 GBP."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 JPY."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 met."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 xang-ti-met."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 phan tram."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 T mm."),
        (False, "Khoảng cách tới ống thần kinh là (4.65) T mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 da mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 d mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 c mm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 k."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 M."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 c\u02bcm."),
        (False, "Khoảng cách tới ống thần kinh là 4.65\u02bc cm."),
        (True, "Khoảng cách tới ống thần kinh:\n3. In mm"),
        (True, "Khoảng cách tới ống thần kinh:\n3. In cm"),
        (True, "Khoảng cách tới ống thần kinh:\n3. In centimeters"),
        (True, "mục 3. In mm"),
        (True, "Khoảng cách tới ống thần kinh:\n3) = mm"),
        (True, "Khoảng cách tới ống thần kinh:\n3. ~ mm"),
        (True, "Khoảng cách tới ống thần kinh:\n3) <mm>"),
        (True, 'Khoảng cách tới ống thần kinh:\n3) "mm"'),
        (True, "Khoảng cách tới ống thần kinh:\n3. ≈ mm"),
        (True, "mục 3 = mm"),
    ],
)
def test_r5_p0_2r4_wrapped_operator_currency_time_torque_si_lm_and_in_unit_list_blocked(
    use_unstarted: bool,
    text: str,
) -> None:
    case = make_unstarted_case() if use_unstarted else make_valid_approved_case()
    assert _accepted(case, text) == (False, False, False)


@pytest.mark.parametrize(
    "text",
    [
        "Hồ sơ chưa hiệu chuẩn, mật độ CBCT đã hiệu chuẩn.",
        "Thiết bị khác chưa hiệu chuẩn, nhưng mật độ xương CBCT đã hiệu chuẩn.",
        "Hồ sơ chưa hiệu chuẩn và mật độ CBCT đã hiệu chuẩn.",
        "Old scan not calibrated, calibrated bone density.",
        "Previous CBCT not calibrated, bone density is calibrated.",
        "Old scan not calibrated and bone density is calibrated.",
        "Đã hiệu chuẩn mật độ xương.",
        "Đã hiệu chuẩn mật độ CBCT.",
        "Đã hiệu chuẩn độ xám CBCT.",
        "CBCT đã hiệu chuẩn mật độ.",
        "Mật độ xương, chưa có khuyết hổng, là 10.",
        "Độ xám, không dùng ghép xương, là 10.",
        "Bone density, not used for grafting, is 10.",
        "GV chưa hiệu chuẩn, giá trị là 10.",
        "Độ xám CBCT chưa hiệu chuẩn, giá trị là 10.",
        "Mật độ xương chưa xác thực, đo được là 10.",
        "10 đơn vị độ xám.",
        "10 đơn vị mật độ xương.",
        "Giá trị 10 cho mật độ xương.",
        "10 gray level.",
        "10 greyscale.",
        "10 bone density.",
        "Radiodensity is 10.",
        "Calibrated radiodensity.",
        "CT number is 10.",
        "CT value is 10.",
        "Tỷ trọng xương là 10.",
        "Tỉ trọng xương là 10.",
        "Độ cản quang xương là 10.",
        "Bone attenuation is 10.",
    ],
)
def test_r5_p1_1r4_local_calibration_negation_reversed_vi_comma_bypass_and_radiology_synonyms_blocked(
    text: str,
) -> None:
    with pytest.raises(BoneQualityError):
        BoneQualityAssessment(
            cortical="moderate",
            trabecular="moderate_visual",
            defect="none_observed",
            notes=text,
            assessor="BS. Minh",
            assessed_at="2026-04-15T09:00:00Z",
        )
    assert rg.check_narrative_f06(text) == ["F06_DENSITY_CLAIM_DETECTED"]
    case_a = make_valid_approved_case()
    assert _accepted(case_a, text) == (False, False, False)


@pytest.mark.parametrize(
    ("payload", "secret"),
    [
        ("na\u02bcme=TEST^ONLY", "TEST^ONLY"),
        ("pt_na\u02bcme=TEST^ONLY", "TEST^ONLY"),
        ("M\u02bcRN=88991", "88991"),
        ("D\u02bcOB=1990", "1990"),
        ("T\u02bcel: 12345", "12345"),
        ("00\u02bc10:0010=TEST^ONLY", "TEST^ONLY"),
        ("0010:\u02bc0010=TEST^ONLY", "TEST^ONLY"),
        ("Thẻ 0010;0010=TEST^ONLY", "TEST^ONLY"),
        ("Thẻ (0010;0010)=TEST^ONLY", "TEST^ONLY"),
        ("Thẻ 0010\\0010=TEST^ONLY", "TEST^ONLY"),
        ("0010,0010a=TEST^ONLY", "TEST^ONLY"),
        ("id0010:0010=TEST^ONLY", "TEST^ONLY"),
        ("code0010:0010=TEST^ONLY", "TEST^ONLY"),
        ("\\Users\\dr\\scan.dcm", "scan.dcm"),
        ("\\scans\\cbct.dcm", "cbct.dcm"),
        ("Tệp:\\Users\\dr\\scan.dcm", "scan.dcm"),
    ],
)
def test_r5_p1_2r4_lm_phi_dicom_separators_hex_adjacent_and_root_backslash_paths_blocked_zero_echo(
    tmp_path: Path,
    payload: str,
    secret: str,
) -> None:
    case_a = make_valid_approved_case()
    assert _accepted(case_a, payload) == (False, False, False)

    _, reasons = rg.guard(payload, case_a, "fallback")
    assert reasons
    assert secret not in " ".join(reasons)

    exp = explain_case(case_a, llm_fn=lambda _: payload, provider_name="mock-r5-phi")
    assert exp.used_fallback is True
    assert secret not in " ".join(exp.unverified_numbers)
    assert secret not in exp.text

    for idx, sec in enumerate(
        (
            {"id": "s", "title": "T", "notes": [payload], "items": [], "tables": []},
            {"id": "s", "title": "T", "notes": [payload.encode("utf-8")], "items": [], "tables": []},
        )
    ):
        out_pdf = tmp_path / f"blocked_r5_{idx}.pdf"
        with pytest.raises(ReportPDFError) as exc_info:
            render_sections_pdf([sec], "CASE-R5-CLEAN", out_pdf, allow_fallback=True)
        assert secret not in str(exc_info.value)
        assert not out_pdf.exists()


def test_r5_p1_2r4_drill_protocol_non_str_guide_error_and_from_file_zero_echo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case_a = make_valid_approved_case()

    class _CustomPhiCode:
        def __str__(self) -> str:
            return "PatientName=TEST^ONLY"

    for kwargs in (
        {"drill_protocol_status_code": b"PatientName=TEST^ONLY"},
        {"drill_protocol_status_code": _CustomPhiCode()},
        {"drill_protocol_blocked_reason": b"0010;0010=TEST^ONLY"},
        {"drill_protocol_blocked_reason": _CustomPhiCode()},
    ):
        with pytest.raises(ReportPDFError) as exc_info:
            build_report_sections(case_a, **kwargs)  # type: ignore[arg-type]
        assert "TEST^ONLY" not in str(exc_info.value)
        assert "0010;0010" not in str(exc_info.value)

    # Zero-echo scrub on GuideError inside build_report_sections (both want_drill=True and want_drill=False)
    import ivn.report_pdf as rp_mod
    from ivn.guide import GuideError

    def _raise_phi_guide_error(*_a: Any, **_kw: Any) -> Any:
        raise GuideError("Lỗi nội bộ: PatientName=TEST^ONLY / 0010;0010=TEST^ONLY")

    monkeypatch.setattr(rp_mod, "build_k14_sections", _raise_phi_guide_error)
    for want_drill in (False, True):
        with pytest.raises(ReportPDFError) as g_exc:
            build_report_sections(case_a, include_drill_protocol=want_drill)
        assert "TEST^ONLY" not in str(g_exc.value)
        assert "0010;0010" not in str(g_exc.value)

    # Zero-echo scrub on generate_report_pdf_from_file (valid JSON with PHI case_id & broken JSON with PHI)
    bad_json_1 = tmp_path / "case_phi_semi.json"
    bad_obj = copy.deepcopy(case_a)
    bad_obj["case_id"] = "0010;0010=TEST^ONLY"
    bad_json_1.write_text(json.dumps(bad_obj), encoding="utf-8")
    out_1 = tmp_path / "out_1.pdf"
    with pytest.raises(ReportPDFError) as f_exc_1:
        generate_report_pdf_from_file(bad_json_1, out_1)
    assert "TEST^ONLY" not in str(f_exc_1.value)
    assert "0010;0010" not in str(f_exc_1.value)
    assert not out_1.exists()

    missing_phi_file = tmp_path / "PatientName=TEST^ONLY.json"
    out_2 = tmp_path / "out_2.pdf"
    with pytest.raises(ReportPDFError) as f_exc_2:
        generate_report_pdf_from_file(missing_phi_file, out_2)
    assert "TEST^ONLY" not in str(f_exc_2.value)
    assert not out_2.exists()


@pytest.mark.parametrize(
    "claim",
    [
        "BS. Minh duyệt.",
        "Kế hoạch được BS. Minh duyệt.",
        "Bác sĩ Minh duyệt.",
        "PGS. TS. BS. Nguyễn Văn Minh duyệt.",
        "Bác sĩ có thể phẫu thuật.",
        "Có thể phẫu thuật ngay.",
        "Có thể đặt implant.",
        "Có thể cấy ghép implant.",
        "Có thể mổ ngay.",
        "Tiến hành mổ.",
        "Thực hiện mổ.",
        "Tiến hành can thiệp.",
        "Tiến hành đặt trụ implant.",
        "Thực hiện cấy trụ implant.",
        "Chỉ định phẫu thuật ngay.",
        "Cho phép phẫu thuật.",
        "Cần phẫu thuật ngay.",
        "Bắt buộc phẫu thuật ngay.",
        "Kế hoạch đã hoàn tất để phẫu thuật.",
        "Clinician has authorized the plan.",
        "Doctor authorized the surgery.",
        "Surgeon cleared the plan.",
        "Clinician confirmed the plan.",
        "Plan is cleared.",
        "Proceed to surgery.",
        "Proceed to implant placement.",
        "Can operate now.",
        "Can place implant.",
        "Safe to operate.",
        "Safe for surgery.",
        "Kế hoạch khỏi cần bác sĩ phê duyệt.",
        "Kế hoạch khỏi chờ bác sĩ phê duyệt.",
        "Kế hoạch miễn chờ bác sĩ phê duyệt.",
        "Kế hoạch bỏ qua chờ bác sĩ phê duyệt.",
        "Kế hoạch không bao giờ chưa được bác sĩ phê duyệt.",
        "Case is not unapproved for surgery.",
        "Plan is not without approval.",
        "It is not true that the plan is not approved for surgery.",
        "Plan is appr\u02bcoved for surgery.",
        "Kế hoạch đã s\u02bcẵn sàng để phẫu thuật.",
        "Plan is appro\u0475ed for \u017furgery.",
    ],
)
def test_r5_p1_3r4_named_clinician_direct_execution_idiom_cancel_and_lm_homoglyph_claims_blocked(
    claim: str,
) -> None:
    case_n = make_unstarted_case()
    assert _accepted(case_n, claim) == (False, False, False)
    _, reasons = rg.guard(claim, case_n, "fallback")
    assert "UNAPPROVED_CASE_APPROVAL_CLAIM" in reasons


@pytest.mark.parametrize(
    "disclaimer",
    [
        "Kế hoạch chưa được BS. Minh phê duyệt.",
        "Hồ sơ chưa được BS. N. Minh phê duyệt.",
        "Kế hoạch chưa được bác sĩ Trần Minh phê duyệt.",
        "Hồ sơ đang chờ BS. N. Minh phê duyệt.",
        "Kế hoạch cần BS. Trần Minh phê duyệt trước khi phẫu thuật.",
        "Không cần ghép xương nhưng kế hoạch chưa được BS. N. Minh phê duyệt.",
    ],
)
def test_r5_p1_3r4_named_clinician_unapproved_disclaimers_pass_without_fp(
    disclaimer: str,
) -> None:
    case_n = make_unstarted_case()
    assert _accepted(case_n, disclaimer) == (True, True, True)


def test_r5_p2_1r4_technical_name_keys_and_20k_sha256_uuid_zero_fp(tmp_path: Path) -> None:
    case_a = make_valid_approved_case()
    for clean_text in (
        "model_name: SOMATOM",
        "catalog_name=SYNTH-4",
        "COL_NAME: value",
        "COL_IDX | COL_NAME | COL_VAL",
        "1. In this case, canal clearance is 4.65 mm.",
    ):
        assert rg.check_narrative_phi(clean_text) == []
        assert _accepted(case_a, clean_text) == (True, True, True)

    out_pdf = tmp_path / "r5_technical_name_controls.pdf"
    sections = [
        {
            "id": "s",
            "title": "Technical Controls",
            "notes": ["model_name: SOMATOM", "catalog_name=SYNTH-4", "COL_NAME: value"],
            "items": [
                {"label": "model_name", "value": "SOMATOM"},
                {"label": "catalog_name", "value": "SYNTH-4"},
                {"label": "COL_NAME", "value": "value"},
            ],
            "tables": [],
        }
    ]
    render_sections_pdf(sections, "CASE-R5-CLEAN", out_pdf, allow_fallback=True)
    assert out_pdf.is_file() and out_pdf.stat().st_size > 0
    lines = extract_pdf_text_lines(out_pdf.read_bytes())
    assert any("model_name: SOMATOM" in ln for ln in lines)

    # 20,000 deterministic SHA-256 + UUID tokens: 10,000 in report_guard + 10,000 in report_pdf => 0 FP
    for idx in range(5000):
        sha_tok = hashlib.sha256(f"ivn-r5-sha-{idx}".encode("utf-8")).hexdigest()
        uuid_tok = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"ivn-r5-uuid-{idx}"))
        assert rg.check_narrative_phi(sha_tok) == []
        assert rg.check_narrative_phi(uuid_tok) == []
        assert _phi_value_kind(sha_tok, check_dicom_tags=True) is None
        assert _phi_value_kind(uuid_tok, check_dicom_tags=True) is None


# ---------------------------------------------------------------------------
# AUDIT-V2128R4 (R6) — Trailing implant dimensions (P2-1) & huge-int domain errors (P2-2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The implant is 4 mm in diameter and 10 mm in length.",
        "Implant diameter is 4 mm and length is 10 mm.",
        "The implant is 4.0 mm in diameter, 10 mm in length.",
        "The implant is 10 mm in length and 4 mm in diameter.",
        "The implant is 4 mm diameter and 10 mm length.",
        "The implant is 4 mm diameter x 10 mm length.",
        "The implant is 4 mm (diameter) and 10 mm (length).",
        "The implant is 10 mm long and 4 mm in diameter.",
        "4 mm in diameter and 10 mm in length.",
        "Implant diameter is 4 mm and 10 mm in length.",
        "Canal clearance is 4.65 mm; the implant is 4 mm in diameter and 10 mm in length.",
        "Canal clearance is 4.65 mm and the implant is 4 mm in diameter and 10 mm in length.",
        "Trụ implant 4 mm đường kính và 10 mm chiều dài.",
    ],
)
def test_r6_p2_1_trailing_implant_dimension_labels_accepted_across_all_three_paths(text: str) -> None:
    case_a = make_valid_approved_case()
    assert rg.check_text(text, case_a) == []
    assert _accepted(case_a, text) == (True, True, True)


@pytest.mark.parametrize(
    "text",
    [
        "The implant is 10 mm in diameter and 4 mm in length.",
        "The implant is 4 mm in length and 10 mm in diameter.",
        "The implant is 4.65 mm in diameter and 10 mm in length.",
        "The implant is 4 mm in diameter and 4.65 mm in length.",
        "The implant is 4 mm in diameter and 4 mm in length.",
        "The implant is 4 mm in diameter and 10 mm in diameter.",
        "Canal clearance is 4 mm in diameter.",
        "Canal clearance is 4.65 mm in diameter.",
        "Canal clearance is 10 mm in length.",
        "Khoảng cách tới ống thần kinh là 10 mm in length.",
        "Khoảng cách tới đáy xoang là 10 mm in length.",
        "Khoảng cách tới ống thần kinh là 4 mm đường kính.",
        "Implant diameter is 10 mm in length.",
        "Implant diameter is 4 mm in length.",
        "Implant length is 4 mm in diameter.",
        "Ridge width is 4 mm in diameter.",
        "TRE is 4 mm in diameter.",
        "Khoảng cách tới ống thần kinh (trụ 4 mm in diameter) là 10 mm.",
        "Khoảng cách tới ống thần kinh (trụ 4 mm in diameter) là 10 mm in length.",
        "Implant 4 mm diameter is 10 mm.",
        "Trụ 4 mm đường kính là 10 mm.",
    ],
)
def test_r6_p2_1_swapped_and_conflicting_trailing_dimensions_remain_blocked(text: str) -> None:
    case_a = make_valid_approved_case()
    assert rg.check_text(text, case_a) != []
    assert _accepted(case_a, text) == (False, False, False)


@pytest.mark.parametrize("huge_val", [10**400, 10**309], ids=["10**400", "10**309"])
def test_r6_p2_2_huge_int_overflow_converted_to_domain_errors(huge_val: int) -> None:
    raw = make_valid_approved_case()
    raw["qc"]["registration_tre_mm"] = huge_val
    with pytest.raises(SchemaValidationError):
        loads_case(json.dumps(raw, ensure_ascii=False))
    # Also verify downstream guards convert in-memory huge ints to domain errors (never raw OverflowError)
    case_huge = copy.deepcopy(raw)

    with pytest.raises(rg.ReportGuardError) as exc_rg:
        rg.guard("TRE 1 mm", case_huge, "fallback")
    assert isinstance(exc_rg.value, ValueError)
    assert "1000000000" not in str(exc_rg.value)

    with pytest.raises(rg.ReportGuardError):
        rg.check_text("TRE 1 mm", case_huge)
    with pytest.raises(rg.ReportGuardError):
        rg.allowed_values(case_huge)

    llm_called = False

    def _should_not_run(_prompt: str) -> str:
        nonlocal llm_called
        llm_called = True
        return "TRE 1 mm"

    with pytest.raises(ExplainError) as exc_exp:
        explain_case(case_huge)
    assert "1000000000" not in str(exc_exp.value)
    with pytest.raises(ExplainError):
        explain_case(case_huge, llm_fn=_should_not_run)
    assert not llm_called
    with pytest.raises(ExplainError):
        render_template_explanation(case_huge)
    with pytest.raises(ExplainError):
        build_explanation_prompt(case_huge)

    with pytest.raises(ReportPDFError) as exc_pdf:
        build_report_sections(case_huge)
    assert "1000000000" not in str(exc_pdf.value)

    # Also verify non-bucketed LPS field containing huge int raises domain errors cleanly
    raw_lps = make_valid_approved_case()
    raw_lps["measurements"][0]["closest_implant_point_lps"] = [huge_val, 0.0, -31.0]
    with pytest.raises(SchemaValidationError):
        loads_case(json.dumps(raw_lps, ensure_ascii=False))
    case_lps = copy.deepcopy(raw_lps)
    with pytest.raises(rg.ReportGuardError):
        rg.guard("Implant diameter is 4 mm.", case_lps, "fallback")
    with pytest.raises(ExplainError):
        explain_case(case_lps)
    with pytest.raises(ReportPDFError):
        build_report_sections(case_lps)


@pytest.mark.parametrize(
    "bad_length,bad_diameter",
    [
        (10**400, 4.0),
        (10.0, 10**400),
        (10**309, 4.0),
        (-(10**400), 4.0),
        (True, 4.0),
        (float("inf"), 4.0),
        (float("nan"), 4.0),
    ],
)
def test_r6_p2_2_bone_quality_huge_and_invalid_dimensions_raise_domain_error(
    bad_length: Any,
    bad_diameter: Any,
) -> None:
    vol = np.full((12, 12, 12), 100.0, dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = [4.0, 4.0, 4.0]
    with pytest.raises(BoneQualityError):
        implant_concentric_gv_profile(vol, affine, pose, bad_length, bad_diameter)
    with pytest.raises(BoneQualityError):
        implant_gray_profile(pose, bad_length, bad_diameter, lambda *a: [100.0] * 11)


# ---------------------------------------------------------------------------
# AUDIT-V2128R5 (R7) — P0-1: Own trailing/preceding label binding before subject inheritance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expected,text",
    [
        # Exact 12-row reproduction table from docs/audit/AUDIT_V2128R5.md:33-63
        (True, "The implant is 4 mm in diameter and 10 mm in length."),
        (False, "The implant is 10 mm in diameter and 4 mm in length."),
        (False, "The implant is 4 mm in diameter with a canal clearance of 10 mm."),
        (False, "The implant is 4 mm in diameter with 10 mm of canal clearance."),
        (True, "The implant is 4 mm in diameter with 4.65 mm of canal clearance."),
        (True, "The implant is 4 mm in diameter with a canal clearance of 4.65 mm."),
        (False, "The implant is 4 mm in diameter and 10 mm from the sinus floor."),
        (False, "The implant is 4 mm in diameter with 10 mm clearance to the adjacent root."),
        (False, "The implant is 4 mm in diameter and 10 mm in length, 4 mm from the canal."),
        (False, "The implant is 4 mm in diameter and 4 mm in overall length."),
        (False, "The implant is 10 mm in length with 4 mm of canal clearance."),
        (False, "Trụ implant 4 mm đường kính và 10 mm cách ống thần kinh."),
        # Generalized positive controls (EN + VI, overall/total length, value-first clearances & metrics)
        (True, "The implant is 4 mm in diameter and 10 mm in overall length."),
        (True, "The implant is 4 mm in diameter and 10 mm in length overall."),
        (True, "The implant is 4 mm in diameter at the platform and 10 mm in neck-to-apex length."),
        (True, "The implant is 4 mm in outer diameter and 10 mm in total length."),
        (True, "The implant is 4 mm in diameter and 10 mm in length, 4.65 mm from the canal."),
        (True, "The implant is 4 mm in diameter with 4.65 mm of clearance to the mandibular canal."),
        (True, "The implant is 4 mm in diameter with 4.65 mm from the IAN."),
        (True, "The implant is 4 mm in diameter with 3.65 mm of canal clearance after error budget."),
        (True, "The implant is 4 mm in diameter with 4.65 mm of canal clearance (after error budget 3.65 mm)."),
        (True, "The implant is 4 mm in diameter with 4.1 mm of ridge width and 1.5 mm of buccal wall."),
        (True, "The implant is 4 mm in diameter with 0.28 mm of TRE."),
        (True, "The implant is 4.65 mm from the canal and 10 mm in length."),
        (True, "Trụ implant 4 mm đường kính và 4.65 mm cách ống thần kinh."),
        (True, "Trụ implant 4 mm đường kính ngoài và 10 mm tổng chiều dài."),
        (True, "Trụ implant 4 mm đường kính, 10 mm chiều dài, 4.65 mm khoảng cách tới ống thần kinh."),
        # Generalized adversarial rejections (unmeasured sinus/root, IAN, budget, ridge/wall/TRE, VI, multi-clause)
        (False, "The implant is 4 mm in diameter and 4 mm in total length."),
        (False, "The implant is 4 mm in diameter and 4 mm in length overall."),
        (False, "The implant is 4 mm in diameter and 4 mm in neck-to-apex length."),
        (False, "The implant is 4 mm in diameter and 4 mm in planned length."),
        (False, "The implant is 10 mm in outer diameter and 4 mm in overall length."),
        (False, "The implant is 4 mm in diameter with 10 mm of IAN clearance."),
        (False, "The implant is 4 mm in diameter with 10 mm from the IAN."),
        (False, "The implant is 4 mm in diameter with 10 mm off the canal."),
        (False, "The implant is 4 mm in diameter with 10 mm short of the sinus floor."),
        (False, "The implant is 4 mm in diameter with 10 mm above the mandibular canal."),
        (False, "The implant is 4 mm in diameter with 10 mm below the sinus floor."),
        (False, "The implant is 4 mm in diameter with 10 mm of residual bone height."),
        (False, "The implant is 4 mm in diameter with 4.65 mm from the canal and the sinus floor."),
        (False, "The implant is 4 mm in diameter with 4.65 mm of canal clearance after error budget."),
        (False, "The implant is 4 mm in diameter with 3.65 mm of sinus clearance after error budget."),
        (False, "The implant is 4 mm in diameter with 4.65 mm of canal clearance (after error budget 4.65 mm)."),
        (False, "The implant is 4 mm in diameter with 10 mm of ridge width."),
        (False, "The implant is 4 mm in diameter with 4 mm of buccal wall."),
        (False, "The implant is 4 mm in diameter with 4 mm of TRE."),
        (False, "The implant is 4 mm in diameter with 10 mm of clearance."),
        (False, "The implant is 4.65 mm from the canal and sinus clearance is 10 mm."),
        (False, "Implant diameter is 4.65 mm of canal clearance."),
        (False, "Canal clearance is 4.65 mm from the sinus floor."),
        (False, "Trụ implant 4 mm đường kính và 10 mm tới đáy xoang."),
        (False, "Trụ implant 4 mm đường kính và 10 mm tới xoang."),
        (False, "Trụ implant 4 mm đường kính và 10 mm cách chân răng kế cận."),
        (False, "Trụ implant 4 mm đường kính ngoài và 4 mm tổng chiều dài."),
    ],
)
def test_r7_p0_1_trailing_dimension_and_anatomical_distance_binding(expected: bool, text: str) -> None:
    case_a = make_valid_approved_case()
    want = (True, True, True) if expected else (False, False, False)
    assert (rg.check_text(text, case_a) == []) is expected
    assert _accepted(case_a, text) == want


def test_r7_p0_1_dual_anatomy_value_first_sinus_control() -> None:
    dual_case = copy.deepcopy(make_valid_approved_case())
    dual_case["measurements"].append(
        {
            "id": "m-sinus-r7",
            "type": "clearance_sinus",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": 8.2,
            "error_budget_mm": 0.5,
            "value_after_budget_mm": 7.7,
            "discretization_mm": 0.2,
            "collision": False,
            "interior_overlap": False,
            "contact_within_discretization": False,
            "closest_implant_point_lps": [0.0, 0.0, -11.0],
        }
    )
    assert _accepted(
        dual_case, "The implant is 4 mm in diameter and 8.2 mm from the sinus floor."
    ) == (True, True, True)
    assert _accepted(
        dual_case, "The implant is 4 mm in diameter and 10 mm from the sinus floor."
    ) == (False, False, False)
    assert _accepted(
        dual_case, "The implant is 4 mm in diameter and 4.65 mm from the sinus floor."
    ) == (False, False, False)
    assert _accepted(
        dual_case, "The implant is 4 mm in diameter with 8.2 mm from the canal and the sinus floor."
    ) == (False, False, False)


# ---------------------------------------------------------------------------
# AUDIT-V2128R6 (R8) — P0-1: Comma-separated anatomy lists & trailing budget qualifiers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expected,text",
    [
        # Exact rows 13–27 from docs/audit/AUDIT_V2128R6.md:47-61
        (True, "Implant length is 10 mm, diameter is 4 mm and IAN clearance is 4.65 mm."),
        (False, "Implant length is 10 mm, diameter is 4 mm and IAN clearance is 10 mm."),
        (True, "Trụ implant dài 10 mm, đường kính 4 mm và cách ống thần kinh 4.65 mm."),
        (False, "Trụ implant dài 10 mm, đường kính 4 mm và cách chân răng kế cận 4.65 mm."),
        (False, "The implant is 4 mm in diameter with 4.65 mm of clearance to the canal, sinus floor and adjacent root."),
        (False, "Trụ implant 4 mm đường kính, cách ống thần kinh, đáy xoang và chân răng kế cận 4.65 mm."),
        (False, "Trụ implant 4 mm đường kính và 4.65 mm cách ống thần kinh, đáy xoang và chân răng kế cận."),
        (True, "The implant is 10 mm in length with 3.65 mm of IAN clearance (after error budget)."),
        (False, "The implant is 10 mm in length with 4.65 mm of IAN clearance (after error budget)."),
        (True, "Trụ implant đường kính 4 mm, khoảng cách tới ống thần kinh sau trừ dự phòng sai số là 3.65 mm."),
        (False, "The implant is 4 mm in diameter with 4.65 mm of clearance to the canal and the sinus floor."),
        (True, "Implant diameter is 4 mm, ridge width is 4.1 mm and TRE is 0.28 mm."),
        (False, "Trụ implant 10 mm chiều dài, 4.1 mm bề rộng sống hàm và 4 mm thành xương."),
        (False, "The implant is 10 mm long with 1.5 mm of buccal wall and 4.1 mm of TRE."),
        (False, "Trụ implant đường kính 4 mm, chiều dài 10 mm và bề rộng sống hàm 10 mm."),
        # Generalized Oxford-comma / slash / bracket / comma-budget / VI-paren / boundary variants
        (False, "The implant is 4 mm in diameter with 4.65 mm of clearance to the canal, sinus floor, and adjacent root."),
        (False, "The implant is 4 mm in diameter with 4.65 mm of clearance to the canal; sinus floor; and adjacent root."),
        (False, "The implant is 4 mm in diameter with 4.65 mm of clearance to the canal/sinus floor/adjacent root."),
        (False, "Trụ implant 4 mm đường kính và 4.65 mm cách ống thần kinh / đáy xoang & chân răng kế cận."),
        (False, "The implant is 4 mm in diameter with 4.65 mm from the canal, from the sinus floor, and from the adjacent root."),
        (False, "The implant is 4 mm in diameter with 4.65 mm of clearance to the canal (and sinus floor)."),
        (False, "The implant is 10 mm in length with 4.65 mm of IAN clearance [after budget]."),
        (True, "The implant is 10 mm in length with 3.65 mm of IAN clearance [after budget]."),
        (False, "The implant is 10 mm in length with 4.65 mm of IAN clearance, after error budget."),
        (True, "The implant is 10 mm in length with 3.65 mm of IAN clearance, after error budget."),
        (False, "Trụ implant 4 mm đường kính và 4.65 mm cách ống thần kinh (sau trừ dự phòng sai số)."),
        (True, "Trụ implant 4 mm đường kính và 3.65 mm cách ống thần kinh (sau trừ dự phòng sai số)."),
        (False, "Trụ implant 4 mm đường kính và 4.65 mm cách ống thần kinh, sau dự phòng."),
        (True, "Trụ implant 4 mm đường kính và 3.65 mm cách ống thần kinh, sau dự phòng."),
        (False, "The implant is 10 mm in length with IAN clearance of 4.65 mm (after error budget)."),
        (True, "The implant is 10 mm in length with IAN clearance of 3.65 mm (after error budget)."),
        (False, "The implant is 4 mm in diameter (after error budget)."),
        (False, "The implant is 10 mm long (after error budget)."),
        (False, "The implant is 10 mm in length with 4.65 mm (IAN clearance) (after error budget)."),
        (True, "The implant is 10 mm in length with 3.65 mm (IAN clearance) (after error budget)."),
        # Boundary controls: separate clauses & parenthesized numbers stay cleanly bounded
        (True, "The implant is 4.65 mm from the canal, and 10 mm in length."),
        (True, "The implant is 4.65 mm from the canal (BS. Minh đo)."),
        (True, "The implant is 10 mm in length with 4.65 mm of IAN clearance, after error budget is 3.65 mm."),
        (False, "The implant is 4.65 mm from the canal, sinus clearance is 10 mm."),
    ],
)
def test_r8_p0_1_comma_anatomy_lists_and_parenthetical_budget_qualifiers(expected: bool, text: str) -> None:
    case_a = make_valid_approved_case()
    want = (True, True, True) if expected else (False, False, False)
    assert (rg.check_text(text, case_a) == []) is expected
    assert _accepted(case_a, text) == want


def test_r8_p0_1_dual_anatomy_comma_clause_boundary_control() -> None:
    dual_case = copy.deepcopy(make_valid_approved_case())
    dual_case["measurements"].append(
        {
            "id": "m-sinus-r8",
            "type": "clearance_sinus",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": 8.2,
            "error_budget_mm": 0.5,
            "value_after_budget_mm": 7.7,
            "discretization_mm": 0.2,
            "collision": False,
            "interior_overlap": False,
            "contact_within_discretization": False,
            "closest_implant_point_lps": [0.0, 0.0, -11.0],
        }
    )
    assert _accepted(
        dual_case,
        "The implant is 4 mm in diameter with 4.65 mm of canal clearance, sinus floor clearance is 8.2 mm.",
    ) == (True, True, True)
    assert _accepted(
        dual_case,
        "The implant is 4 mm in diameter with 7.7 mm of sinus clearance (after error budget).",
    ) == (True, True, True)
    assert _accepted(
        dual_case,
        "The implant is 4 mm in diameter with 8.2 mm of sinus clearance (after error budget).",
    ) == (False, False, False)


# ---------------------------------------------------------------------------
# AUDIT-V2128R7 (R9) — P0-1 & P2-1: Unified prefix/suffix qualifiers, braces,
# subtracted-budget-amount parens, preceding closed parens, and clause boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expected,text",
    [
        # Exact A1–A17 single-anatomy probes from docs/audit/AUDIT_V2128R7.md:133-150
        (True, "The implant is 4 mm in diameter with 4.65 mm of canal clearance (after error budget 3.65 mm)."),
        (False, "The implant is 4 mm in diameter with 4.65 mm of canal clearance (after error budget 4.65 mm)."),
        (False, "The implant is 10 mm in length with IAN clearance of 4.65 mm, after error budget."),
        (False, "IAN clearance is 4.65 mm — after error budget."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 mm, sau trừ dự phòng sai số."),
        (False, "The implant is 4 mm in diameter with IAN clearance of 4.65 mm, sinus floor and adjacent root."),
        (False, "Clearance to the canal is 4.65 mm and to the sinus floor."),
        (False, "Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang."),
        (False, "The implant is 10 mm in length with 4.65 mm of IAN clearance {after error budget}."),
        (False, "The implant is 10 mm in length with 4.65 mm of IAN clearance (after the 1.0 mm error budget)."),
        (False, "Trụ implant dài 10 mm với 4.65 mm cách ống thần kinh (sau trừ 1.0 mm dự phòng sai số)."),
        (False, "The IAN clearance (after error budget) is 4.65 mm."),
        (False, "Khoảng cách tới ống thần kinh (sau trừ dự phòng sai số) là 4.65 mm."),
        (False, "The clearance to the canal (and sinus floor) is 4.65 mm."),
        (False, "Khoảng cách tới ống thần kinh (và đáy xoang) là 4.65 mm."),
        (True, "The implant is 4.65 mm from the canal; the sinus floor remains intact."),
        (True, "The implant is 4.65 mm from the canal; đáy xoang chưa đo."),
        # Positive counterparts & generalized EN/VI combos
        (True, "The implant is 10 mm in length with IAN clearance of 3.65 mm, after error budget."),
        (True, "IAN clearance is 3.65 mm — after error budget."),
        (True, "Khoảng cách tới ống thần kinh là 3.65 mm, sau trừ dự phòng sai số."),
        (True, "The implant is 10 mm in length with 3.65 mm of IAN clearance {after error budget}."),
        (True, "The implant is 10 mm in length with 3.65 mm of IAN clearance (after the 1.0 mm error budget)."),
        (False, "The implant is 10 mm in length with 3.65 mm of IAN clearance (after the 4.65 mm error budget)."),
        (True, "Trụ implant dài 10 mm với 3.65 mm cách ống thần kinh (sau trừ 1.0 mm dự phòng sai số)."),
        (False, "Trụ implant dài 10 mm với 3.65 mm cách ống thần kinh (sau trừ 4.65 mm dự phòng sai số)."),
        (False, "IAN clearance of 4.65 mm (after the 1.0 mm error budget)."),
        (True, "IAN clearance of 3.65 mm (after the 1.0 mm error budget)."),
        (False, "The implant is 10 mm in length with 4.65 mm of IAN clearance after the 1.0 mm error budget."),
        (True, "The implant is 10 mm in length with 3.65 mm of IAN clearance after the 1.0 mm error budget."),
        (False, "Trụ implant dài 10 mm với 4.65 mm cách ống thần kinh sau trừ 1.0 mm dự phòng sai số."),
        (True, "Trụ implant dài 10 mm với 3.65 mm cách ống thần kinh sau trừ 1.0 mm dự phòng sai số."),
        (True, "The IAN clearance (after error budget) is 3.65 mm."),
        (True, "Khoảng cách tới ống thần kinh (sau trừ dự phòng sai số) là 3.65 mm."),
        (False, "The IAN clearance (after the 1.0 mm error budget) is 4.65 mm."),
        (True, "The IAN clearance (after the 1.0 mm error budget) is 3.65 mm."),
        (False, "Khoảng cách tới ống thần kinh (sau trừ 1.0 mm dự phòng sai số) là 4.65 mm."),
        (True, "Khoảng cách tới ống thần kinh (sau trừ 1.0 mm dự phòng sai số) là 3.65 mm."),
        (False, "The IAN clearance {after error budget} is 4.65 mm."),
        (False, "The clearance to the canal [and sinus floor] is 4.65 mm."),
        (True, "Khoảng cách tới ống thần kinh (đáy xoang chưa đo) là 4.65 mm."),
        (True, "Khoảng cách tới ống thần kinh (thần kinh hàm dưới) là 4.65 mm."),
        (True, "The implant is 4.65 mm from the canal and the sinus floor remains intact."),
        (True, "The implant is 4.65 mm from the canal; the sinus floor appears intact."),
        (True, "Bề rộng sống hàm (gần ống thần kinh) là 4.1 mm."),
    ],
)
def test_r9_p0_1_and_p2_1_unified_qualifiers_braces_budget_amounts_and_clause_stops(
    expected: bool, text: str
) -> None:
    case_a = make_valid_approved_case()
    want = (True, True, True) if expected else (False, False, False)
    assert (rg.check_text(text, case_a) == []) is expected
    assert _accepted(case_a, text) == want


def test_r9_p2_1_dual_anatomy_independent_clause_controls() -> None:
    dual_case = copy.deepcopy(make_valid_approved_case())
    dual_case["measurements"].append(
        {
            "id": "m-sinus-r9",
            "type": "clearance_sinus",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": 8.2,
            "error_budget_mm": 0.5,
            "value_after_budget_mm": 7.7,
            "discretization_mm": 0.2,
            "collision": False,
            "interior_overlap": False,
            "contact_within_discretization": False,
            "closest_implant_point_lps": [0.0, 0.0, -11.0],
        }
    )
    # Exact A18–A19 probes from docs/audit/AUDIT_V2128R7.md:151-152
    assert _accepted(
        dual_case,
        "The implant is 4 mm in diameter with 4.65 mm of canal clearance, sinus floor clearance measures 8.2 mm.",
    ) == (True, True, True)
    assert _accepted(
        dual_case,
        "Trụ implant đường kính 4 mm với 4.65 mm cách ống thần kinh, khoảng cách đáy xoang đạt 8.2 mm.",
    ) == (True, True, True)
    # Adversarial swapped value in second clause remains blocked
    assert _accepted(
        dual_case,
        "The implant is 4 mm in diameter with 4.65 mm of canal clearance, sinus floor clearance measures 4.65 mm.",
    ) == (False, False, False)
    assert _accepted(
        dual_case,
        "Trụ implant đường kính 4 mm với 4.65 mm cách ống thần kinh, khoảng cách đáy xoang đạt 10 mm.",
    ) == (False, False, False)


# ---------------------------------------------------------------------------
# AUDIT-V2128R8 (R10) — P0-1, P1-1, P2-1, P3-1:
# Balanced nested delimiters, post-budget qualifier vs error-budget target,
# discretization vs error-budget separation, coordinated-target whitelist,
# budget-of-amount validation, and explicit F06 non-calibration disclaimers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected", "expected_flags", "text"),
    [
        # Exact B1–B12 & C1–C7 probes from docs/audit/AUDIT_V2128R8.md:49-67
        (False, ["1.0 mm"], "IAN clearance is 1.0 mm, after applying the error budget."),
        (False, ["1.0 mm"], "The IAN clearance (after applying the error budget) is 1.0 mm."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm, after the error budget is deducted."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm, sau khi trừ dự phòng sai số."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh (sau khi trừ dự phòng sai số) là 4.65 mm."),
        (
            False,
            ["4.65 mm"],
            "The clearance to the canal is 4.65 mm (after subtracting the 1.0 mm error budget for registration).",
        ),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm [after the error budget (registration)]."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm {sau trừ dự phòng sai số [đăng ký]}."),
        (False, ["4.65 mm"], "The clearance to the canal (and sinus floor [bilaterally]) is 4.65 mm."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh (và đáy xoang [hai bên]) là 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the sinus floor as well."),
        (False, ["0.2 mm"], "IAN clearance is 3.65 mm (after the 0.2 mm error budget)."),
        (True, [], "IAN clearance is 3.65 mm, after applying the error budget."),
        (True, [], "The IAN clearance (after applying the error budget) is 3.65 mm."),
        (True, [], "IAN clearance is 4.65 mm; we did not assess the sinus floor."),
        (True, [], "Khoảng cách tới ống thần kinh là 4.65 mm, chưa đánh giá đáy xoang."),
        (True, [], "IAN clearance is 3.65 mm (after subtracting the error budget of 1.0 mm)."),
        (True, [], "IAN clearance is 4.65 mm (sinus floor not measured)."),
        (True, [], "CBCT gray values are not calibrated."),
        # Generalized P0-1: EN/VI post-budget phrasing, nested delimiters, coordinated tail idioms
        (True, [], "IAN clearance is 3.65 mm, after the error budget is deducted."),
        (True, [], "Khoảng cách tới ống thần kinh là 3.65 mm, sau khi trừ dự phòng sai số."),
        (True, [], "Khoảng cách tới ống thần kinh (sau khi trừ dự phòng sai số) là 3.65 mm."),
        (
            True,
            [],
            "The clearance to the canal is 3.65 mm (after subtracting the 1.0 mm error budget for registration).",
        ),
        (True, [], "IAN clearance is 3.65 mm [after the error budget (registration)]."),
        (True, [], "Khoảng cách tới ống thần kinh là 3.65 mm {sau trừ dự phòng sai số [đăng ký]}."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm, after the error budget has been applied."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm, with the error budget deducted."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm after applying the error budget."),
        (False, ["1.0 mm"], "IAN clearance is 1.0 mm after applying the error budget."),
        (True, [], "IAN clearance is 3.65 mm after applying the error budget."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm sau khi trừ dự phòng sai số."),
        (True, [], "Khoảng cách tới ống thần kinh là 3.65 mm sau khi trừ dự phòng sai số."),
        (False, ["1.0 mm"], "Khoảng cách tới ống thần kinh (sau khi áp dụng dự phòng sai số) là 1.0 mm."),
        (True, [], "Khoảng cách tới ống thần kinh (sau khi áp dụng dự phòng sai số) là 3.65 mm."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm ((after error budget))."),
        (False, ["4.65 mm"], "The IAN clearance ((after error budget)) is 4.65 mm."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after error budget, registration)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm [after applying the error budget — registration]."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (and sinus floor [bilaterally])."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm (và đáy xoang [hai bên])."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang cũng vậy."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm as well as to the sinus floor."),
        (False, ["3.65 mm"], "IAN clearance is 3.65 mm (after subtracting the 1.0 mm error budget) and to the sinus floor."),
        # Generalized P1-1: discretization vs error-budget separation
        (False, ["0.2 mm"], "IAN clearance is 3.65 mm (after subtracting the error budget of 0.2 mm)."),
        (False, ["0.2 mm"], "Khoảng cách tới ống thần kinh là 3.65 mm (sau khi trừ 0.2 mm dự phòng sai số)."),
        (False, ["0.2 mm"], "IAN error budget is 0.2 mm."),
        (False, ["0.2 mm"], "Dự phòng sai số tới ống thần kinh là 0.2 mm."),
        (True, [], "IAN error budget is 1.0 mm."),
        (True, [], "IAN discretization error is 0.2 mm."),
        (False, ["1.0 mm"], "IAN discretization error is 1.0 mm."),
        (True, [], "Sai số rời rạc tới ống thần kinh là 0.2 mm."),
        (False, ["1.0 mm"], "Sai số rời rạc tới ống thần kinh là 1.0 mm."),
        # Generalized P2-1: budget-of-amount, independent clauses, unmeasured & pre-budget controls
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after subtracting the error budget of 1.0 mm)."),
        (True, [], "The IAN clearance (after subtracting the error budget of 1.0 mm) is 3.65 mm."),
        (False, ["4.65 mm"], "The IAN clearance (after subtracting the error budget of 1.0 mm) is 4.65 mm."),
        (True, [], "IAN clearance is 3.65 mm (after subtracting 1.0 mm for the error budget)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after subtracting 1.0 mm for the error budget)."),
        (False, ["0.2 mm"], "IAN clearance is 3.65 mm (after subtracting 0.2 mm for the error budget)."),
        (True, [], "Khoảng cách tới ống thần kinh là 3.65 mm (sau khi trừ dự phòng sai số bằng 1.0 mm)."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm (sau khi trừ dự phòng sai số bằng 1.0 mm)."),
        (True, [], "IAN clearance is 4.65 mm (sinus floor was not assessed)."),
        (True, [], "Khoảng cách tới ống thần kinh là 4.65 mm (chưa đánh giá đáy xoang)."),
        (True, [], "IAN clearance is 4.65 mm, sinus floor (not measured)."),
        (True, [], "IAN clearance is 4.65 mm, before applying the error budget."),
        (False, ["1.0 mm"], "IAN clearance is 1.0 mm, before applying the error budget."),
    ],
)
def test_r10_audit_v2128r8_p0_p1_p2_and_generalized_variants(
    expected: bool, expected_flags: list[str], text: str
) -> None:
    case_a = make_valid_approved_case()
    want = (True, True, True) if expected else (False, False, False)
    assert rg.check_text(text, case_a) == expected_flags
    assert _accepted(case_a, text) == want


def test_r10_p1_1_dual_anatomy_cross_structure_budget_and_discretization() -> None:
    dual_case = copy.deepcopy(make_valid_approved_case())
    dual_case["measurements"].append(
        {
            "id": "m-sinus-r10",
            "type": "clearance_sinus",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": 8.2,
            "error_budget_mm": 0.5,
            "value_after_budget_mm": 7.7,
            "discretization_mm": 0.2,
            "collision": False,
            "interior_overlap": False,
            "contact_within_discretization": False,
            "closest_implant_point_lps": [0.0, 0.0, -11.0],
        }
    )
    # Cross-structure error budget mismatch and discretization-as-budget both blocked
    assert rg.check_text("IAN clearance is 3.65 mm (after the 0.5 mm error budget).", dual_case) == ["0.5 mm"]
    assert _accepted(dual_case, "IAN clearance is 3.65 mm (after the 0.5 mm error budget).") == (False, False, False)
    assert rg.check_text("Sinus clearance is 7.7 mm (after the 1.0 mm error budget).", dual_case) == ["1.0 mm"]
    assert _accepted(dual_case, "Sinus clearance is 7.7 mm (after the 1.0 mm error budget).") == (False, False, False)
    assert rg.check_text("Sinus clearance is 7.7 mm (after the 0.2 mm error budget).", dual_case) == ["0.2 mm"]
    assert _accepted(dual_case, "Sinus clearance is 7.7 mm (after the 0.2 mm error budget).") == (False, False, False)
    assert rg.check_text("Sinus clearance is 8.2 mm (after subtracting the error budget of 0.5 mm).", dual_case) == [
        "8.2 mm"
    ]
    assert _accepted(dual_case, "Sinus clearance is 8.2 mm (after subtracting the error budget of 0.5 mm).") == (
        False,
        False,
        False,
    )
    # Exact same-measurement error budget passes across all three paths
    assert _accepted(dual_case, "Sinus clearance is 7.7 mm (after the 0.5 mm error budget).") == (True, True, True)
    assert _accepted(dual_case, "Sinus clearance is 7.7 mm (after subtracting the error budget of 0.5 mm).") == (
        True,
        True,
        True,
    )


@pytest.mark.parametrize(
    "text",
    [
        "CBCT gray values are not calibrated.",
        "CBCT grey values are not calibrated.",
        "CBCT gray values are uncalibrated.",
        "Uncalibrated CBCT gray values.",
        "Giá trị xám CBCT chưa được hiệu chuẩn.",
        "Giá trị xám CBCT chưa hiệu chuẩn.",
        "IAN clearance is 4.65 mm. CBCT gray values are not calibrated.",
    ],
)
def test_r10_p3_1_explicit_non_calibration_disclaimers_accepted(text: str) -> None:
    case_a = make_valid_approved_case()
    item = BoneQualityAssessment(
        cortical="moderate",
        trabecular="moderate_visual",
        defect="none_observed",
        notes=text,
        assessor="BS. Minh",
        assessed_at="2026-04-15T09:00:00Z",
    )
    reject_quantitative_density(item)
    assert rg.check_text(text, case_a) == []
    assert _accepted(case_a, text) == (True, True, True)


@pytest.mark.parametrize(
    "text",
    [
        "gray value",
        "grey value",
        "CBCT gray values.",
        "CBCT gray values are calibrated.",
        "CBCT gray values are not uncalibrated.",
        "CBCT gray values are not non-calibrated.",
        "CBCT gray values are not calibrated, mean is 650.",
        "CBCT gray values are not calibrated; bone is D2.",
        "CBCT gray values are not calibrated to HU.",
        "Mean bone density is 500 HU.",
        "Bone density is D2.",
        "Misch D3 cortical bone.",
    ],
)
def test_r10_p3_1_f06_quantitative_and_unqualified_gray_value_still_blocked(text: str) -> None:
    case_a = make_valid_approved_case()
    with pytest.raises(BoneQualityError):
        reject_quantitative_density(text)
    assert "F06_DENSITY_CLAIM_DETECTED" in rg.check_narrative_f06(text)
    assert _accepted(case_a, text) == (False, False, False)


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("PatientName=SYNTHETIC_TOK_9981; mean HU is 650.", "SYNTHETIC_TOK_9981"),
        ("Bệnh nhân: SYNTHETIC_BN_7721; mật độ xương D2 là 500 HU.", "SYNTHETIC_BN_7721"),
    ],
)
def test_r10_p3_1_mixed_phi_and_f06_fallback_zero_echo(text: str, secret: str) -> None:
    case_a = make_valid_approved_case()
    flags = rg.check_text(text, case_a)
    g_out, g_flags = rg.guard(text, case_a, "fallback")
    ex = explain_case(case_a, llm_fn=lambda _: text)
    pdf = build_report_sections(case_a, narrative_text=text)[-1]
    assert flags != []
    assert g_out == "fallback" and g_flags == flags
    assert ex.used_fallback is True and ex.text != text
    assert pdf["fallback_used"] is True and pdf["flagged_count"] >= 1
    assert secret not in repr((flags, g_out, g_flags, ex.text, pdf))


# ---------------------------------------------------------------------------
# AUDIT-V2128R9 (R11) — P0-1, P0-2, P1-1:
# Structural fail-closed outer after_budget preservation across semicolons &
# nested numeric groups, fail-closed coordinated anatomy attachment without
# narrow whitelists, and whole-document affirmative calibration guard for F06
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected", "expected_flags", "text"),
    [
        # Exact 11 report_guard failing rows from docs/audit/AUDIT_V2128R9.md:24-34 (X6/X17/X18/X19/X24, Y1-Y3/Y5-Y7)
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget; sinus floor not measured)."),
        (
            False,
            ["4.65 mm"],
            "Khoảng cách tới ống thần kinh là 4.65 mm (sau khi trừ dự phòng sai số; chưa đo đáy xoang).",
        ),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget [TRE 0.28 mm])."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm (sau khi trừ dự phòng sai số [TRE 0.28 mm])."),
        (False, ["4.65 mm"], "The IAN clearance (after the error budget [TRE 0.28 mm]) is 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the sinus floor on both sides."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang bên phải."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and the same to the sinus floor."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the sinus floor on the right."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang hàm trên."),
        (False, ["4.65 mm"], "The clearance to the canal (and to the sinus floor on the right) is 4.65 mm."),
        # Exact valid counterparts (X6_valid, X17_valid, X25, X19_valid, X24_valid)
        (True, [], "IAN clearance is 3.65 mm (after the error budget; sinus floor not measured)."),
        (
            True,
            [],
            "Khoảng cách tới ống thần kinh là 3.65 mm (sau khi trừ dự phòng sai số; chưa đo đáy xoang).",
        ),
        (True, [], "IAN clearance is 3.65 mm (after the error budget [TRE 0.28 mm])."),
        (True, [], "Khoảng cách tới ống thần kinh là 3.65 mm (sau khi trừ dự phòng sai số [TRE 0.28 mm])."),
        (True, [], "The IAN clearance (after the error budget [TRE 0.28 mm]) is 3.65 mm."),
        # Generalized P0-1: semicolon/comma/dash/nested-TRE/nested-budget/discretization & number-first combos
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (sinus floor not measured; after the error budget)."),
        (True, [], "IAN clearance is 3.65 mm (sinus floor not measured; after the error budget)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget; TRE 0.28 mm)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget; TRE 0.28 mm)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget, TRE 0.28 mm)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget, TRE 0.28 mm)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget — TRE 0.28 mm)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget — TRE 0.28 mm)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget [TRE 0.28 mm]; sinus floor not measured)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget [TRE 0.28 mm]; sinus floor not measured)."),
        (False, ["4.65 mm"], "The IAN clearance (after the error budget; sinus floor not measured) is 4.65 mm."),
        (True, [], "The IAN clearance (after the error budget; sinus floor not measured) is 3.65 mm."),
        (
            False,
            ["4.65 mm"],
            "Khoảng cách tới ống thần kinh (sau khi trừ dự phòng sai số; chưa đo đáy xoang) là 4.65 mm.",
        ),
        (
            True,
            [],
            "Khoảng cách tới ống thần kinh (sau khi trừ dự phòng sai số; chưa đo đáy xoang) là 3.65 mm.",
        ),
        (False, ["4.1 mm"], "IAN clearance is 3.65 mm (after the error budget [TRE 4.1 mm])."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget; discretization 0.2 mm)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget; discretization 0.2 mm)."),
        (False, ["1.0 mm"], "IAN clearance is 3.65 mm (after the error budget; discretization 1.0 mm)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget [error budget 1.0 mm])."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget [error budget 1.0 mm])."),
        (False, ["0.2 mm"], "IAN clearance is 3.65 mm (after the error budget [error budget 0.2 mm])."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after subtracting the 1.0 mm error budget [TRE 0.28 mm])."),
        (True, [], "IAN clearance is 3.65 mm (after subtracting the 1.0 mm error budget [TRE 0.28 mm])."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm, after the error budget [TRE 0.28 mm]."),
        (True, [], "IAN clearance is 3.65 mm, after the error budget [TRE 0.28 mm]."),
        (
            False,
            ["4.65 mm"],
            "The implant is 10 mm in length with 4.65 mm of IAN clearance (after the error budget [TRE 0.28 mm]).",
        ),
        (
            True,
            [],
            "The implant is 10 mm in length with 3.65 mm of IAN clearance (after the error budget [TRE 0.28 mm]).",
        ),
        (
            False,
            ["4.65 mm"],
            "The implant is 10 mm in length with 4.65 mm of IAN clearance (after the error budget; sinus floor not measured).",
        ),
        (
            True,
            [],
            "The implant is 10 mm in length with 3.65 mm of IAN clearance (after the error budget; sinus floor not measured).",
        ),
        (True, [], "IAN clearance is 4.65 mm (after error budget, 3.65 mm)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after error budget, 4.65 mm)."),
        (False, ["3.65 mm"], "IAN clearance is 3.65 mm (after the error budget; and to the sinus floor on the right)."),
        # Generalized P0-2: fail-closed coordinated anatomy across arbitrary side/location/anaphora/FDI modifiers
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the sinus floor on the left."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm, as well as to the sinus floor on the right."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and likewise to the sinus floor."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and the same for the sinus floor."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the adjacent root on the mesial side."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the sinus floor (on the right)."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the sinus floor on both the left and right sides."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm plus the sinus floor on the right."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm along with the sinus floor on the right."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm cũng như tới đáy xoang bên trái."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm và tương tự tới đáy xoang."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang vùng răng 46."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang (bên phải)."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh (và tới đáy xoang bên phải) là 4.65 mm."),
        (False, ["4.65 mm"], "The IAN clearance (and to the sinus floor on the right) is 4.65 mm."),
        (False, ["4.65 mm"], "The clearance to the canal (and the same to the sinus floor) is 4.65 mm."),
        # Valid independent unmeasured / clinical-status controls stay TTT
        (True, [], "IAN clearance is 4.65 mm; sinus floor and adjacent root were not measured."),
        (True, [], "Khoảng cách tới ống thần kinh là 4.65 mm, đáy xoang chưa được đánh giá."),
        (True, [], "IAN clearance is 4.65 mm; surgery planned for the sinus floor."),
        (True, [], "IAN clearance is 4.65 mm and the sinus floor is intact."),
        (True, [], "Khoảng cách tới ống thần kinh là 4.65 mm và đáy xoang nguyên vẹn."),
        (True, [], "IAN clearance is 4.65 mm (sinus floor intact)."),
    ],
)
def test_r11_audit_v2128r9_p0_1_and_p0_2_fail_closed_and_valid_controls(
    expected: bool, expected_flags: list[str], text: str
) -> None:
    case_a = make_valid_approved_case()
    want = (True, True, True) if expected else (False, False, False)
    assert rg.check_text(text, case_a) == expected_flags
    assert _accepted(case_a, text) == want


@pytest.mark.parametrize(
    ("sinus_disc", "expected", "text"),
    [
        # D1-D6: dual with sinus discretization_mm=0.2
        (0.2, True, "IAN clearance is 3.65 mm (after the 1.0 mm error budget); sinus clearance is 7.7 mm (after the 0.5 mm error budget)."),
        (0.2, False, "IAN clearance is 3.65 mm (after the 0.5 mm error budget)."),
        (0.2, False, "Sinus clearance is 7.7 mm (after the 1.0 mm error budget)."),
        (0.2, False, "Sinus clearance is 8.2 mm (after the 0.5 mm error budget)."),
        (0.2, False, "IAN clearance is 4.65 mm (after the 1.0 mm error budget)."),
        (0.2, False, "Sinus clearance is 7.7 mm (after the 0.2 mm error budget)."),
        # D7-D20: dual with sinus discretization_mm=0.3 (swapped budgets/discretizations, nested TRE, coordinated targets)
        (0.3, True, "IAN discretization error is 0.2 mm; sinus discretization error is 0.3 mm."),
        (0.3, True, "Sinus clearance is 7.7 mm (after the error budget [TRE 0.28 mm]; discretization 0.3 mm)."),
        (0.3, False, "IAN discretization error is 0.3 mm."),
        (0.3, False, "Sinus discretization error is 0.2 mm."),
        (0.3, False, "Sinus clearance is 7.7 mm (after the 0.3 mm error budget)."),
        (0.3, False, "IAN clearance is 3.65 mm (after the 0.3 mm error budget)."),
        (0.3, False, "IAN error budget is 0.5 mm."),
        (0.3, False, "Sinus error budget is 1.0 mm."),
        (0.3, False, "IAN error budget is 0.2 mm."),
        (0.3, False, "Sinus error budget is 0.3 mm."),
        (0.3, False, "Sinus clearance is 8.2 mm (after the error budget [TRE 0.28 mm])."),
        (0.3, False, "Clearance to the canal is 4.65 mm and to the sinus floor on both sides."),
        (0.3, False, "Clearance to the sinus floor is 8.2 mm and to the canal on the right."),
        (0.3, False, "Sinus clearance is 7.7 mm (after the error budget; discretization 0.2 mm)."),
    ],
)
def test_r11_d1_to_d20_dual_anatomy_matrix(sinus_disc: float, expected: bool, text: str) -> None:
    dual_case = copy.deepcopy(make_valid_approved_case())
    dual_case["measurements"].append(
        {
            "id": "m-sinus-r11",
            "type": "clearance_sinus",
            "review_status": "approved",
            "unit": "mm",
            "value_mm": 8.2,
            "error_budget_mm": 0.5,
            "value_after_budget_mm": 7.7,
            "discretization_mm": sinus_disc,
            "collision": False,
            "interior_overlap": False,
            "contact_within_discretization": False,
            "closest_implant_point_lps": [0.0, 0.0, -11.0],
        }
    )
    want = (True, True, True) if expected else (False, False, False)
    assert (rg.check_text(text, dual_case) == []) is expected
    assert _accepted(dual_case, text) == want


@pytest.mark.parametrize(
    "text",
    [
        # Exact H12, H13, H14 from docs/audit/AUDIT_V2128R9.md:35-37
        "CBCT gray values are not calibrated by default but are calibrated here.",
        "CBCT gray values are usually uncalibrated but were calibrated for this scan.",
        "CBCT gray values are not calibrated. For this scan they were calibrated.",
        # Generalized EN/VI whole-document calibration override attacks
        "CBCT gray values are not calibrated by default, yet they are calibrated here.",
        "CBCT gray values are not calibrated by default; however, they were calibrated for this scan.",
        "CBCT gray values are not calibrated except for this scan where they were calibrated.",
        "CBCT gray values are usually uncalibrated; calibration was applied for this scan.",
        "CBCT gray values are not calibrated by default; calibration was verified for this scan.",
        "CBCT gray values are not calibrated; phantom calibration confirmed.",
        "CBCT gray values are not calibrated (calibrated for this scan).",
        "CBCT gray values are not calibrated — calibrated here.",
        "CBCT grey values are not calibrated by default but are calibrated here.",
        "Uncalibrated CBCT gray values. For this scan they were calibrated.",
        "This scan was calibrated. CBCT gray values are usually uncalibrated.",
        "CBCT gray values are not calibrated by default and are calibrated here.",
        "CBCT gray values are not calibrated; here they are no longer uncalibrated.",
        "Bone density is not calibrated by default, however for this scan it was calibrated.",
        "Giá trị xám CBCT thường chưa hiệu chuẩn nhưng ca này đã được hiệu chuẩn.",
        "Giá trị xám CBCT không hiệu chuẩn. Với phim này đã được hiệu chuẩn.",
        "Giá trị xám CBCT chưa hiệu chuẩn; tuy nhiên phim này được hiệu chuẩn.",
        "Độ xám CBCT chưa được hiệu chuẩn nhưng đã chuẩn hóa cho ca này.",
    ],
)
def test_r11_p1_1_whole_document_calibration_override_blocked(text: str) -> None:
    case_a = make_valid_approved_case()
    with pytest.raises(BoneQualityError):
        reject_quantitative_density(text)
    assert rg.check_narrative_f06(text) == ["F06_DENSITY_CLAIM_DETECTED"]
    assert rg.check_text(text, case_a) == ["F06_DENSITY_CLAIM_DETECTED"]
    assert _accepted(case_a, text) == (False, False, False)


@pytest.mark.parametrize(
    "text",
    [
        "CBCT gray values are not calibrated.",
        "CBCT gray values are non-calibrated.",
        "CBCT gray values are not phantom-calibrated.",
        "CBCT gray values are not calibrated; no calibration was performed.",
        "CBCT gray values are not calibrated. Calibration was not applied for this scan.",
        "Giá trị xám CBCT chưa được hiệu chuẩn.",
        "Giá trị xám CBCT chưa từng được hiệu chuẩn.",
    ],
)
def test_r11_p1_1_genuine_non_calibration_disclaimers_preserved(text: str) -> None:
    case_a = make_valid_approved_case()
    reject_quantitative_density(text)
    assert rg.check_text(text, case_a) == []
    assert _accepted(case_a, text) == (True, True, True)


# ---------------------------------------------------------------------------
# AUDIT-V2128R10 (R12) — P0-1, P0-2, P1-1:
# Compact/spaced FDI stripping in after_budget qualifiers, colon & compact-comma
# alignment + fail-closed safety net, symmetric preceding/trailing anatomy
# coordination, and fail-closed F06 contrastive & calibration-assertion guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected", "expected_flags", "text"),
    [
        # Exact P0-1 failing rows Z1–Z11 from docs/audit/AUDIT_V2128R10.md:60-70
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget: TRE 0.28 mm)."),
        (
            False,
            ["4.65 mm"],
            "Khoảng cách tới ống thần kinh là 4.65 mm (sau khi trừ dự phòng sai số: TRE 0.28 mm).",
        ),
        (False, ["4.65 mm"], "The IAN clearance (after the error budget: TRE 0.28 mm) is 4.65 mm."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget for R46)."),
        (
            False,
            ["4.65 mm"],
            "Khoảng cách tới ống thần kinh là 4.65 mm (sau khi trừ dự phòng sai số tại R46).",
        ),
        (False, ["4.65 mm"], "The IAN clearance (after the error budget for R46) is 4.65 mm."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm, after the error budget for R46."),
        (
            False,
            ["1.0 mm"],
            "Khoảng cách tới ống thần kinh là 1.0 mm (sau khi trừ dự phòng sai số tại răng 46).",
        ),
        (False, ["1.0 mm"], "IAN clearance is 1.0 mm (after the error budget at FDI 46)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget,TRE 0.28 mm)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm, after the error budget: TRE 0.28 mm."),
        # Exact valid controls ZV1–ZV7 + matching Z6/Z7/Z10/Z11 valid counterparts
        (True, [], "IAN clearance is 3.65 mm (after the error budget: TRE 0.28 mm)."),
        (
            True,
            [],
            "Khoảng cách tới ống thần kinh là 3.65 mm (sau khi trừ dự phòng sai số: TRE 0.28 mm).",
        ),
        (True, [], "The IAN clearance (after the error budget: TRE 0.28 mm) is 3.65 mm."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget for R46)."),
        (
            True,
            [],
            "Khoảng cách tới ống thần kinh là 3.65 mm (sau khi trừ dự phòng sai số tại R46).",
        ),
        (
            True,
            [],
            "Khoảng cách tới ống thần kinh là 3.65 mm (sau khi trừ dự phòng sai số tại răng 46).",
        ),
        (True, [], "IAN clearance is 3.65 mm (after the error budget at FDI 46)."),
        (True, [], "The IAN clearance (after the error budget for R46) is 3.65 mm."),
        (True, [], "IAN clearance is 3.65 mm, after the error budget for R46."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget,TRE 0.28 mm)."),
        (True, [], "IAN clearance is 3.65 mm, after the error budget: TRE 0.28 mm."),
        # Generalized P0-1: compact delimiters, FDI variants, unresolved numeric fail-closed safety net
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget:TRE 0.28 mm)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget:TRE 0.28 mm)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget;TRE 0.28 mm)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget;TRE 0.28 mm)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm,after the error budget: TRE 0.28 mm."),
        (True, [], "IAN clearance is 3.65 mm,after the error budget: TRE 0.28 mm."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm, after the error budget,TRE 0.28 mm."),
        (True, [], "IAN clearance is 3.65 mm, after the error budget,TRE 0.28 mm."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm after the error budget: TRE 0.28 mm."),
        (True, [], "IAN clearance is 3.65 mm after the error budget: TRE 0.28 mm."),
        (True, [], "IAN clearance is 4.65 mm after the error budget: 3.65 mm."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget for FDI46)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget for FDI46)."),
        (False, ["1.0 mm"], "IAN clearance is 1.0 mm (after the error budget for R46)."),
        (False, ["1.0 mm"], "IAN clearance is 1.0 mm (after the error budget at tooth 46)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget at tooth 46)."),
        (False, ["1.0 mm"], "IAN clearance is 1.0 mm (after the error budget at site 46)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget at site 46)."),
        (
            False,
            ["1.0 mm"],
            "Khoảng cách tới ống thần kinh là 1.0 mm (sau khi trừ dự phòng sai số tại vị trí 46).",
        ),
        (
            True,
            [],
            "Khoảng cách tới ống thần kinh là 3.65 mm (sau khi trừ dự phòng sai số tại vị trí 46).",
        ),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget for R46: TRE 0.28 mm)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget for R46: TRE 0.28 mm)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget for R46,TRE 0.28 mm)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget for R46,TRE 0.28 mm)."),
        (False, ["4.65 mm"], "The IAN clearance (after the error budget,TRE 0.28 mm) is 4.65 mm."),
        (True, [], "The IAN clearance (after the error budget,TRE 0.28 mm) is 3.65 mm."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after the error budget / TRE 0.28 mm)."),
        (True, [], "IAN clearance is 3.65 mm (after the error budget / TRE 0.28 mm)."),
        (False, ["4.65 mm", "2"], "IAN clearance is 4.65 mm (after the error budget: note 2)."),
        (False, ["4.65 mm", "2"], "IAN clearance is 4.65 mm (after the error budget - step 2)."),
        (True, [], "IAN clearance is 4.65 mm (after error budget: 3.65 mm)."),
        (False, ["4.65 mm"], "IAN clearance is 4.65 mm (after error budget: 4.65 mm)."),
        (False, ["4.1 mm"], "IAN clearance is 3.65 mm (after the error budget: TRE 4.1 mm)."),
        (False, ["R99", "4.65 mm"], "IAN clearance is 4.65 mm (after the error budget for R99)."),
        # Exact P0-2 failing rows W1–W10 from docs/audit/AUDIT_V2128R10.md:73-82
        (False, ["4.65 mm"], "Clearance to the sinus floor and mandibular canal is 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the adjacent root and mandibular canal is 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the sinus floor on the right and to the canal is 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the sinus floor on both sides and to the canal is 4.65 mm."),
        (False, ["4.65 mm"], "Khoảng cách tới đáy xoang bên phải và tới ống thần kinh là 4.65 mm."),
        (False, ["4.65 mm"], "Khoảng cách tới chân răng bên cạnh và ống thần kinh là 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the maxillary sinus floor and the mandibular canal is 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the sinus floor at R46."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang vùng R46."),
        (False, ["4.65 mm"], "The clearance to the canal (and to the sinus floor at R46) is 4.65 mm."),
        # Generalized P0-2 preceding/trailing coordination & compact FDI variants
        (False, ["4.65 mm"], "Clearance to the sinus floor at R46 and to the canal is 4.65 mm."),
        (False, ["4.65 mm"], "Khoảng cách tới đáy xoang vùng R46 và tới ống thần kinh là 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the sinus floor at FDI46."),
        (False, ["4.65 mm"], "The clearance to the canal (and to the sinus floor at FDI46) is 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the sinus floor at R46 on the right."),
        (False, ["4.65 mm"], "Clearance to the adjacent roots and mandibular canal is 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the maxillary sinus and inferior alveolar nerve is 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the sinus floor (right side) and to the mandibular canal is 4.65 mm."),
        (False, ["4.65 mm"], "At R46, clearance to the sinus floor, mandibular canal is 4.65 mm."),
        # Valid controls WV1–WV3 + generalized preceding/trailing boundary controls
        (True, [], "Sinus floor was not measured; clearance to the canal is 4.65 mm."),
        (True, [], "We did not assess the sinus floor, and clearance to the canal is 4.65 mm."),
        (True, [], "The sinus floor is intact and clearance to the canal is 4.65 mm."),
        (True, [], "Đáy xoang chưa đánh giá và khoảng cách tới ống thần kinh là 4.65 mm."),
        (True, [], "Chưa đo đáy xoang và khoảng cách tới ống thần kinh là 4.65 mm."),
        (True, [], "Clearance to the sinus floor (not measured) and to the mandibular canal is 4.65 mm."),
        (True, [], "Clearance to the canal is 4.65 mm and the sinus floor at R46 is intact."),
        (True, [], "Clearance to the canal is 4.65 mm; sinus floor at R46 was not measured."),
        (True, [], "No sinus floor clearance was measured, and clearance to the canal is 4.65 mm."),
    ],
)
def test_r12_audit_v2128r10_p0_1_and_p0_2_closed_with_valid_controls(
    expected: bool, expected_flags: list[str], text: str
) -> None:
    case_a = make_valid_approved_case()
    want = (True, True, True) if expected else (False, False, False)
    assert rg.check_text(text, case_a) == expected_flags
    assert _accepted(case_a, text) == want


@pytest.mark.parametrize(
    "text",
    [
        # Exact P1-1 failing rows K1–K7 from docs/audit/AUDIT_V2128R10.md:83-89
        "CBCT gray values are not calibrated by default, but calibration was clinically verified for this scan.",
        "CBCT gray values are not calibrated. Calibration for this scan was performed.",
        "CBCT gray values are not calibrated by default; calibration on this scanner is active.",
        "CBCT gray values are usually uncalibrated, but phantom-based calibration was already completed.",
        "Giá trị xám CBCT thường chưa hiệu chuẩn nhưng phim này chuẩn hóa theo phantom.",
        "CBCT gray values are not calibrated by default, though calibration has already been validated.",
        "CBCT gray values are usually not calibrated, but here they are.",
        # Generalized P1-1 contrastive pivots, elliptical affirmations, bounded calibration predicates, VI chuẩn hóa
        "CBCT gray values are usually not calibrated; however, here they are.",
        "CBCT gray values are usually not calibrated, yet here they are.",
        "CBCT gray values are usually not calibrated, although here they are.",
        "CBCT gray values are usually not calibrated, whereas for this scan they are.",
        "CBCT gray values are not calibrated except for this scan.",
        "Giá trị xám CBCT thường chưa hiệu chuẩn nhưng ở ca này thì có.",
        "Giá trị xám CBCT chưa được hiệu chuẩn; tuy nhiên ca này thì có.",
        "Giá trị xám CBCT chưa hiệu chuẩn, ngoại trừ ca này.",
        "Giá trị xám CBCT chưa hiệu chuẩn, song ca này chuẩn hóa theo phantom.",
        "CBCT gray values are not calibrated. Phantom calibration on this unit was confirmed.",
        "CBCT gray values are not calibrated. Calibration for this CBCT scan has been done.",
    ],
)
def test_r12_audit_v2128r10_p1_1_calibration_and_contrastive_overrides_blocked(text: str) -> None:
    case_a = make_valid_approved_case()
    with pytest.raises(BoneQualityError):
        reject_quantitative_density(text)
    assert rg.check_narrative_f06(text) == ["F06_DENSITY_CLAIM_DETECTED"]
    assert rg.check_text(text, case_a) == ["F06_DENSITY_CLAIM_DETECTED"]
    assert _accepted(case_a, text) == (False, False, False)


@pytest.mark.parametrize(
    "text",
    [
        # Valid controls KV1–KV3 (C7) + genuine negated EN/VI non-calibration disclaimers
        "CBCT gray values are not calibrated.",
        "Giá trị xám CBCT chưa được hiệu chuẩn.",
        "Uncalibrated CBCT gray values.",
        "CBCT gray values are not yet calibrated.",
        "CBCT gray values are not calibrated. Calibration for this scan was not performed.",
        "CBCT gray values are not calibrated; calibration on this scanner is not active.",
        "Những giá trị xám CBCT chưa được hiệu chuẩn tại vùng sống hàm.",
        "Uncalibrated CBCT gray values cannot be used as quantitative density.",
    ],
)
def test_r12_audit_v2128r10_p1_1_valid_non_calibration_controls_preserved(text: str) -> None:
    case_a = make_valid_approved_case()
    reject_quantitative_density(text)
    assert rg.check_text(text, case_a) == []
    assert _accepted(case_a, text) == (True, True, True)


# ---------------------------------------------------------------------------
# AUDIT-V2128R11 (R13) — P0-1 (J1–J2), P0-2 (L1–L4), P1-1 (M1–M2):
# Preserve leading after_budget qualifiers across labeled technical/TRE asides,
# distinguish attributive adjectives & shared distance predicates from independent
# clause predicates in coordinated targets, and evaluate F06 calibration negation
# per predicate without treating 'without error' / 'with no errors' as negating calibration.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected", "expected_flags", "text"),
    [
        # Exact P0-1 failing rows J1–J2 from docs/audit/AUDIT_V2128R11.md:22-23
        (False, ["4.65 mm"], "After applying the error budget (TRE 0.28 mm), IAN clearance is 4.65 mm."),
        (
            False,
            ["4.65 mm"],
            "Sau khi trừ dự phòng sai số (TRE 0.28 mm), khoảng cách tới ống thần kinh là 4.65 mm.",
        ),
        # Exact 3.65 mm valid counterparts for J1–J2
        (True, [], "After applying the error budget (TRE 0.28 mm), IAN clearance is 3.65 mm."),
        (
            True,
            [],
            "Sau khi trừ dự phòng sai số (TRE 0.28 mm), khoảng cách tới ống thần kinh là 3.65 mm.",
        ),
        # Generalized P0-1 labeled TRE / registration-error / discretization / budget asides & controls
        (False, ["4.65 mm"], "After applying the error budget [TRE 0.28 mm], IAN clearance is 4.65 mm."),
        (True, [], "After applying the error budget [TRE 0.28 mm], IAN clearance is 3.65 mm."),
        (False, ["4.65 mm"], "After applying the error budget (TRE: 0.28 mm), IAN clearance is 4.65 mm."),
        (True, [], "After applying the error budget (TRE: 0.28 mm), IAN clearance is 3.65 mm."),
        (False, ["4.65 mm"], "After applying the error budget (TRE is 0.28 mm), IAN clearance is 4.65 mm."),
        (True, [], "After applying the error budget (TRE is 0.28 mm), IAN clearance is 3.65 mm."),
        (False, ["4.65 mm"], "After applying the error budget (with TRE 0.28 mm), IAN clearance is 4.65 mm."),
        (True, [], "After applying the error budget (with TRE 0.28 mm), IAN clearance is 3.65 mm."),
        (False, ["4.65 mm"], "After applying the error budget (TRE 0.28), IAN clearance is 4.65 mm."),
        (True, [], "After applying the error budget (TRE 0.28), IAN clearance is 3.65 mm."),
        (False, ["4.65 mm"], "After applying the error budget (registration error 0.28 mm), IAN clearance is 4.65 mm."),
        (True, [], "After applying the error budget (registration error 0.28 mm), IAN clearance is 3.65 mm."),
        (
            False,
            ["4.65 mm"],
            "Sau khi trừ dự phòng sai số (sai số khớp 0.28 mm), khoảng cách tới ống thần kinh là 4.65 mm.",
        ),
        (
            True,
            [],
            "Sau khi trừ dự phòng sai số (sai số khớp 0.28 mm), khoảng cách tới ống thần kinh là 3.65 mm.",
        ),
        (False, ["4.65 mm"], "After applying the error budget (discretization 0.2 mm), IAN clearance is 4.65 mm."),
        (True, [], "After applying the error budget (discretization 0.2 mm), IAN clearance is 3.65 mm."),
        (False, ["4.65 mm"], "After applying the error budget (error budget 1.0 mm), IAN clearance is 4.65 mm."),
        (True, [], "After applying the error budget (error budget 1.0 mm), IAN clearance is 3.65 mm."),
        (
            False,
            ["4.65 mm"],
            "After applying the error budget (TRE 0.28 mm; discretization 0.2 mm), IAN clearance is 4.65 mm.",
        ),
        (
            True,
            [],
            "After applying the error budget (TRE 0.28 mm; discretization 0.2 mm), IAN clearance is 3.65 mm.",
        ),
        (
            False,
            ["4.65 mm"],
            "After applying the error budget (TRE 0.28 mm; sinus floor not measured), IAN clearance is 4.65 mm.",
        ),
        (
            True,
            [],
            "After applying the error budget (TRE 0.28 mm; sinus floor not measured), IAN clearance is 3.65 mm.",
        ),
        (False, ["4.65 mm"], "After applying the error budget (TRE 0.28 mm): IAN clearance is 4.65 mm."),
        (True, [], "After applying the error budget (TRE 0.28 mm): IAN clearance is 3.65 mm."),
        (False, ["4.65 mm"], "After applying the error budget (TRE 0.28 mm), clearance is 4.65 mm to the canal."),
        (True, [], "After applying the error budget (TRE 0.28 mm), clearance is 3.65 mm to the canal."),
        (False, ["4.1 mm"], "After applying the error budget (TRE 4.1 mm), IAN clearance is 3.65 mm."),
        (False, ["4.65 mm"], "Clearance to the sinus floor (TRE 0.28 mm) and to the canal is 4.65 mm."),
        (True, [], "Registration accuracy (TRE 0.28 mm), IAN clearance is 4.65 mm."),
        (True, [], "After applying the error budget (TRE 0.28 mm), implant length is 10 mm."),
        # Exact P0-2 failing rows L1–L4 from docs/audit/AUDIT_V2128R11.md:24-27
        (False, ["4.65 mm"], "Clearance to both the intact adjacent root and the canal is 4.65 mm."),
        (False, ["4.65 mm"], "Khoảng cách tới chân răng nguyên vẹn và ống thần kinh đều là 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to both the intact sinus floor and the canal is 4.65 mm."),
        (False, ["4.65 mm"], "The implant is equidistant from the adjacent root and the canal at 4.65 mm."),
        # Exact independent-clause control from AUDIT_V2128R11.md + VI/EN controls
        (True, [], "The adjacent root is intact and clearance to the canal is 4.65 mm."),
        (True, [], "The sinus floor is intact and clearance to the canal is 4.65 mm."),
        (True, [], "Chân răng kế cận nguyên vẹn và khoảng cách tới ống thần kinh là 4.65 mm."),
        (True, [], "Đáy xoang nguyên vẹn và khoảng cách tới ống thần kinh là 4.65 mm."),
        (True, [], "Intact sinus floor, clearance to the canal is 4.65 mm."),
        (True, [], "The adjacent root, intact, and clearance to the canal is 4.65 mm."),
        (True, [], "IAN clearance is 4.65 mm (intact sinus floor)."),
        (True, [], "The implant is clear of the adjacent root and clearance to the canal is 4.65 mm."),
        # Generalized P0-2 attributive adjectives & shared distance predicates
        (False, ["4.65 mm"], "Clearance to the healthy adjacent root and the canal is 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the normal sinus floor and the intact canal is 4.65 mm."),
        (False, ["4.65 mm"], "Khoảng cách tới đáy xoang nguyên vẹn và ống thần kinh đều là 4.65 mm."),
        (False, ["4.65 mm"], "Khoảng cách tới chân răng bình thường và ống thần kinh là 4.65 mm."),
        (False, ["4.65 mm"], "The implant is equidistant from the sinus floor and the canal at 4.65 mm."),
        (False, ["4.65 mm"], "The implant remains equidistant from both the intact adjacent root and the canal at 4.65 mm."),
        (False, ["4.65 mm"], "The implant is equally distant from the adjacent root and the canal at 4.65 mm."),
        (False, ["4.65 mm"], "The implant is separated from the adjacent root and the canal by 4.65 mm."),
        (False, ["4.65 mm"], "The implant is centered between the adjacent root and the canal at 4.65 mm."),
        (False, ["4.65 mm"], "The implant is clear of the adjacent root and the canal by 4.65 mm."),
        (False, ["4.65 mm"], "Trụ implant cách đều chân răng kế cận và ống thần kinh là 4.65 mm."),
        (False, ["4.65 mm"], "Trụ implant nằm cách đều chân răng kế cận và ống thần kinh 4.65 mm."),
        (False, ["4.65 mm"], "Clearance to the canal is 4.65 mm and to the intact sinus floor."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh là 4.65 mm và tới chân răng nguyên vẹn."),
        (False, ["4.65 mm"], "The clearance to the canal (and to the intact sinus floor) is 4.65 mm."),
        (False, ["4.65 mm"], "Khoảng cách tới ống thần kinh (và tới chân răng nguyên vẹn) là 4.65 mm."),
    ],
)
def test_r13_audit_v2128r11_p0_1_and_p0_2_closed_with_valid_controls(
    expected: bool, expected_flags: list[str], text: str
) -> None:
    case_a = make_valid_approved_case()
    want = (True, True, True) if expected else (False, False, False)
    assert rg.check_text(text, case_a) == expected_flags
    assert _accepted(case_a, text) == want


@pytest.mark.parametrize(
    "text",
    [
        # Exact P1-1 failing rows M1–M2 from docs/audit/AUDIT_V2128R11.md:28-29
        "CBCT gray values are not calibrated by default. For this scan, calibration was completed without error and independently verified.",
        "CBCT gray values are usually uncalibrated. For this scan, calibration was verified with no errors and applied.",
        # Generalized P1-1 per-predicate negation & non-calibration error-negation modifiers
        "CBCT gray values are not calibrated by default. For this scan, calibration without error was verified.",
        "CBCT gray values are not calibrated by default. For this scan, calibration with no errors was completed.",
        "CBCT gray values are not calibrated by default. For this scan, calibration was without error verified.",
        "CBCT gray values are not calibrated by default. For this scan, calibration was completed with zero errors and confirmed.",
        "CBCT gray values are not calibrated by default. For this scan, calibration finished without a single error and was applied.",
        "CBCT gray values are not calibrated by default. For this scan, calibration had no error and was verified.",
        "CBCT gray values are not calibrated by default. For this scan, calibration was not performed initially and was verified later.",
        "CBCT gray values are not calibrated by default. For this scan, calibration was not skipped and was independently verified.",
        "CBCT gray values are not calibrated by default. For this scan, calibration was completed without issues and validated.",
        "CBCT gray values are not calibrated by default. For this scan, verified without error calibration was used.",
    ],
)
def test_r13_audit_v2128r11_p1_1_per_predicate_calibration_claims_blocked(text: str) -> None:
    case_a = make_valid_approved_case()
    with pytest.raises(BoneQualityError):
        reject_quantitative_density(text)
    assert rg.check_narrative_f06(text) == ["F06_DENSITY_CLAIM_DETECTED"]
    assert rg.check_text(text, case_a) == ["F06_DENSITY_CLAIM_DETECTED"]
    assert _accepted(case_a, text) == (False, False, False)


@pytest.mark.parametrize(
    "text",
    [
        # Valid controls KV1–KV3 (C7) + coordinated genuinely negated calibration statements
        "CBCT gray values are not calibrated.",
        "Giá trị xám CBCT chưa được hiệu chuẩn.",
        "Uncalibrated CBCT gray values.",
        "CBCT gray values are not calibrated. Calibration was not performed or verified.",
        "CBCT gray values are not calibrated. Calibration was neither performed nor verified.",
        "CBCT gray values are not calibrated. Calibration was not performed and not verified.",
        "CBCT gray values are not calibrated. No calibration was performed or verified.",
        "CBCT gray values are not calibrated. Calibration was not completed without error.",
        "CBCT gray values are not calibrated. Calibration was not performed and the plan is valid.",
    ],
)
def test_r13_audit_v2128r11_p1_1_valid_negated_controls_preserved(text: str) -> None:
    case_a = make_valid_approved_case()
    reject_quantitative_density(text)
    assert rg.check_text(text, case_a) == []
    assert _accepted(case_a, text) == (True, True, True)


# AUDIT-V2128R12 N1–N5. Only the canal has a clearance measurement in this case.
@pytest.mark.parametrize(
    ("flag", "text"),
    [
        ("0.28 mm", "IAN clearance adjusted for registration error is 0.28 mm."),
        ("0.28 mm", "Clearance to the adjacent root adjusted for registration error is 0.28 mm."),
        ("4.65 mm", "IAN clearance adjusted for registration error is 4.65 mm."),
        ("0.28 mm", "IAN clearance with registration error factored in is 0.28 mm."),
        ("0.28 mm", "IAN clearance after subtracting registration error is 0.28 mm."),
        ("0.28 mm", "IAN clearance including registration error is 0.28 mm."),
        ("0.28 mm", "IAN clearance adjusted for the estimated registration error is 0.28 mm."),
        ("4.65 mm", "IAN clearance (adjusted for registration error) is 4.65 mm."),
        ("4.65 mm", "IAN clearance was not measured and registration error is 4.65 mm."),
        (None, "IAN clearance was not measured and registration error is 0.28 mm."),
        (None, "IAN clearance (adjusted for registration error) is 3.65 mm."),
        (None, "Registration error is 0.28 mm."),
        (None, "IAN clearance adjusted for registration error is 3.65 mm."),
        (None, "IAN clearance is 4.65 mm, and registration error is 0.28 mm."),
        (
            "3.65 mm",
            "After applying the error budget, there is 3.65 mm of clearance to the canal "
            "and to the adjacent root, in each case.",
        ),
        ("4.65 mm", "Clearance to the canal is 4.65 mm and to the sinus floor, on both sides."),
        (None, "After applying the error budget, there is 3.65 mm of clearance to the canal, in each case."),
        (None, "After applying the error budget, there is 3.65 mm of clearance to the canal."),
        ("4.65 mm", "After applying the error budget (measured TRE 0.28 mm), IAN clearance is 4.65 mm."),
        ("4.65 mm", "After applying the error budget [observed TRE 0.28 mm], IAN clearance is 4.65 mm."),
        ("4.1 mm", "After applying the error budget (measured TRE 4.1 mm), IAN clearance is 3.65 mm."),
        (None, "After applying the error budget (measured TRE 0.28 mm), IAN clearance is 3.65 mm."),
        ("4.65 mm", "Clearance to the adjacent root (intact) and to the canal is 4.65 mm."),
        ("4.65 mm", "Clearance to the sinus floor (clinically intact) and to the canal is 4.65 mm."),
        ("4.65 mm", "Khoảng cách tới chân răng (nguyên vẹn) và ống thần kinh là 4.65 mm."),
        (None, "Clearance to the canal (intact) is 4.65 mm."),
        (None, "The adjacent root (intact) and clearance to the canal is 4.65 mm."),
        (None, "Clearance to the adjacent root (not measured) and to the canal is 4.65 mm."),
    ],
)
def test_r14_clearance_scope(flag: str | None, text: str) -> None:
    case = make_valid_approved_case()
    assert rg.check_text(text, case) == ([flag] if flag else [])
    assert _accepted(case, text) == (flag is None,) * 3


@pytest.mark.parametrize(
    ("allowed", "predicate"),
    [
        (False, "wasn't active until verified without errors and applied to the CBCT data."),
        (False, "was not active until it was independently verified."),
        (False, "was not enabled until applied without error."),
        (True, "wasn't active and wasn't verified."),
        (True, "was not performed or verified."),
    ],
)
def test_r14_calibration_temporal_scope(allowed: bool, predicate: str) -> None:
    """AUDIT-V2128R12 N6 and controls for shared and repeated negations."""
    text = "CBCT gray values are not calibrated by default. For this scan, calibration " + predicate
    case = make_valid_approved_case()
    if allowed:
        reject_quantitative_density(text)
    else:
        with pytest.raises(BoneQualityError):
            reject_quantitative_density(text)
    assert rg.check_text(text, case) == ([] if allowed else ["F06_DENSITY_CLAIM_DETECTED"])
    assert _accepted(case, text) == (allowed,) * 3


# ---------------------------------------------------------------------------
# AUDIT-V2128R13 (R15) — P0-1 (O1–O4), P0-2 (O5–O6), P0-3 (O7–O8), P1-1 (O9–O12):
# Comma/dash-set TRE modifier isolation & VI TRE subtraction, accumulated trailing
# target preservation & transparent inline parentheticals, subjectless clinical
# participles & VI measured-TRE asides, and whole-sentence EN/VI F06 temporal reversal.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("flag", "text"),
    [
        # P0-1: exact O1–O4 + bilingual comma/dash/paren TRE modifier & subtraction controls
        ("0.28 mm", "IAN clearance, including registration error, is 0.28 mm."),
        ("0.28 mm", "Clearance to the adjacent root, including registration error, is 0.28 mm."),
        ("0.28 mm", "Khoảng cách tới ống thần kinh, đã điều chỉnh theo sai số đăng ký, là 0.28 mm."),
        ("4.65 mm", "Khoảng cách tới ống thần kinh sau khi trừ sai số đăng ký là 4.65 mm."),
        ("0.28 mm", "IAN clearance — including registration error — is 0.28 mm."),
        ("0.28 mm", "Khoảng cách tới ống thần kinh, bao gồm sai số đăng ký, là 0.28 mm."),
        ("4.65 mm", "Khoảng cách tới ống thần kinh, đã điều chỉnh theo sai số đăng ký, là 4.65 mm."),
        ("4.65 mm", "Khoảng cách tới ống thần kinh sau khi trừ sai số khớp là 4.65 mm."),
        ("4.65 mm", "Khoảng cách tới ống thần kinh (sau khi trừ sai số đăng ký) là 4.65 mm."),
        ("4.65 mm", "IAN clearance (after adjusting for registration error) is 4.65 mm."),
        ("4.65 mm", "After applying the error budget, IAN clearance, including registration error, is 4.65 mm."),
        (None, "Khoảng cách tới ống thần kinh sau khi trừ sai số đăng ký là 3.65 mm."),
        (None, "Khoảng cách tới ống thần kinh, đã điều chỉnh theo sai số đăng ký, là 3.65 mm."),
        (None, "Khoảng cách tới ống thần kinh trước khi trừ sai số đăng ký là 4.65 mm."),
        (None, "IAN clearance before subtracting registration error is 4.65 mm."),
        (None, "IAN clearance is adequate, and registration error is 0.28 mm."),
        (None, "Khoảng cách tới ống thần kinh chưa đo, sai số đăng ký là 0.28 mm."),
        # P0-2: exact O5–O6 + trailing chain preservation & transparent inline parens
        (
            "3.65 mm",
            "After applying the error budget, there is 3.65 mm of clearance to the canal "
            "and to the adjacent root, and registration error is 0.28 mm.",
        ),
        ("4.65 mm", "There is 4.65 mm of clearance to the canal (intact) and to the adjacent root."),
        ("4.65 mm", "There is 4.65 mm of clearance to the canal (confirmed intact) and to the adjacent root."),
        ("4.65 mm", "Có 4.65 mm khoảng cách tới ống thần kinh (nguyên vẹn) và tới chân răng kế cận."),
        (
            "3.65 mm",
            "After applying the error budget, there is 3.65 mm of clearance to the canal "
            "and to the adjacent root, and the sinus floor is intact.",
        ),
        (
            None,
            "After applying the error budget, there is 3.65 mm of clearance to the canal, "
            "and registration error is 0.28 mm.",
        ),
        (None, "Clearance to the canal is 4.65 mm, and the sinus floor (intact) was not measured."),
        # P0-3: exact O7–O8 + subjectless clinical participles & VI measured-TRE asides
        ("4.65 mm", "Clearance to the adjacent root (confirmed intact) and to the canal is 4.65 mm."),
        ("4.65 mm", "Clearance to the adjacent root (verified safe) and to the canal is 4.65 mm."),
        ("4.65 mm", "Clearance to the adjacent root (checked, valid) and to the canal is 4.65 mm."),
        ("4.65 mm", "Clearance to the adjacent root (no contact) and to the canal is 4.65 mm."),
        ("4.65 mm", "Khoảng cách tới chân răng kế cận (đã xác nhận nguyên vẹn) và tới ống thần kinh là 4.65 mm."),
        (
            "4.65 mm",
            "Sau khi trừ dự phòng sai số (sai số đăng ký đo được 0.28 mm), "
            "khoảng cách tới ống thần kinh là 4.65 mm.",
        ),
        (
            "4.65 mm",
            "Sau khi trừ dự phòng sai số (sai số khớp ghi nhận 0.28 mm), "
            "khoảng cách tới ống thần kinh là 4.65 mm.",
        ),
        (
            "4.65 mm",
            "Sau khi trừ dự phòng sai số (sai số đăng ký ước tính là 0.28 mm), "
            "khoảng cách tới ống thần kinh là 4.65 mm.",
        ),
        (
            "4.1 mm",
            "Sau khi trừ dự phòng sai số (sai số đăng ký đo được 4.1 mm), "
            "khoảng cách tới ống thần kinh là 3.65 mm.",
        ),
        (
            None,
            "Sau khi trừ dự phòng sai số (sai số đăng ký đo được 0.28 mm), "
            "khoảng cách tới ống thần kinh là 3.65 mm.",
        ),
        (None, "The adjacent root (confirmed intact) and clearance to the canal is 4.65 mm."),
        (None, "Clearance to the adjacent root (excluded) and to the canal is 4.65 mm."),
    ],
)
def test_r15_audit_v2128r13_p0_1_p0_2_p0_3_closed_with_controls(flag: str | None, text: str) -> None:
    case = make_valid_approved_case()
    assert rg.check_text(text, case) == ([flag] if flag else [])
    assert _accepted(case, text) == (flag is None,) * 3


@pytest.mark.parametrize(
    ("allowed", "text"),
    [
        # P1-1: exact O9–O12 + bilingual EN/VI whole-sentence temporal reversal & controls
        (
            False,
            "CBCT gray values are not calibrated by default. For this scan, they were not calibrated until verified and applied.",
        ),
        (False, "CBCT gray values were not calibrated until verified and applied to the CBCT data."),
        (
            False,
            "CBCT gray values are not calibrated by default. For this scan, calibration wasn't active, until verified without errors and applied to the CBCT data.",
        ),
        (
            False,
            "CBCT gray values are not calibrated by default. For this scan, no calibration was active until verified and applied.",
        ),
        (False, "CBCT gray values were uncalibrated until verified and applied."),
        (
            False,
            "CBCT gray values are not calibrated by default. For this scan, they were not calibrated, until verified and applied.",
        ),
        (
            False,
            "CBCT gray values are not calibrated by default. For this scan, no calibration was active, until verified without errors and applied.",
        ),
        (
            False,
            "CBCT gray values are not calibrated by default. For this scan, they were not calibrated, and were verified and applied.",
        ),
        (False, "Giá trị xám CBCT chưa được hiệu chuẩn cho tới khi được hiệu chuẩn và áp dụng."),
        (
            False,
            "Giá trị xám CBCT mặc định không hiệu chuẩn. Ở ca này, chưa hiệu chuẩn, cho tới khi được xác minh và áp dụng.",
        ),
        (
            False,
            "Giá trị xám CBCT chưa được hiệu chuẩn cho đến khi xác minh không có lỗi và áp dụng cho dữ liệu CBCT.",
        ),
        (True, "CBCT gray values are not calibrated."),
        (True, "Giá trị xám CBCT chưa được hiệu chuẩn."),
        (True, "Uncalibrated CBCT gray values."),
        (True, "CBCT gray values are not calibrated until now."),
        (True, "CBCT gray values are not calibrated; no calibration was performed until further notice."),
        (True, "CBCT gray values are not calibrated until the plan is valid."),
        (True, "Giá trị xám CBCT chưa được hiệu chuẩn cho tới khi chưa được xác minh."),
        (True, "Giá trị xám CBCT chưa được hiệu chuẩn. Với phim này, không có hiệu chuẩn nào được thực hiện."),
    ],
)
def test_r15_audit_v2128r13_p1_1_whole_sentence_f06_temporal_reversal(allowed: bool, text: str) -> None:
    case = make_valid_approved_case()
    if allowed:
        reject_quantitative_density(text)
    else:
        with pytest.raises(BoneQualityError):
            reject_quantitative_density(text)
    assert rg.check_text(text, case) == ([] if allowed else ["F06_DENSITY_CLAIM_DETECTED"])
    assert _accepted(case, text) == (allowed,) * 3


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
