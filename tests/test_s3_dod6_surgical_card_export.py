"""Comprehensive unit, SVG/HTML validity, XSS/XML-escape, zero-PHI/F06, and atomic export tests
for ``ivn.surgical_card_export`` (S3-DOD6-SURGICAL-DRILL-CARD).
"""
from __future__ import annotations

import ast
import hashlib
import html
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

import ivn.surgical_card_export as sce_mod
from ivn.drill_protocol import DrillingStep
from ivn.surgical_card_export import (
    CATALOG_PROVENANCE_SYNTHETIC,
    CATALOG_PROVENANCE_VERIFIED,
    CLINICIAN_SIGNOFF_LABEL,
    DEMO_WATERMARK_TEXT,
    LOWER_FDI_ORDER,
    SCHEMA_VERSION,
    SURGICAL_CARD_HEADER_TITLE,
    UNMEASURED_TEXT,
    UPPER_FDI_ORDER,
    DrillStepRow,
    QcSummaryItem,
    SurgicalCardError,
    SurgicalCardInput,
    SurgicalImplantRow,
    export_surgical_card,
    render_drill_depth_svg,
    render_fdi_arch_svg,
    render_surgical_card_html,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "ivn" / "surgical_card_export.py"


def _sample_steps(site_fdi: int = 36) -> tuple[DrillStepRow, ...]:
    return (
        DrillStepRow(
            step_index=1,
            drill_ref="DR-PILOT-20",
            role="pilot",
            drill_diameter_mm=2.0,
            working_length_mm=18.0,
            stop_depth_mm=15.0,
            collar_height_mm=2.0,
            tip_depth_mm=15.8,
            rpm_max=1000,
            site_fdi=site_fdi,
        ),
        DrillStepRow(
            step_index=2,
            drill_ref="DR-TWIST-30",
            role="twist",
            drill_diameter_mm=3.0,
            working_length_mm=18.0,
            stop_depth_mm=15.0,
            collar_height_mm=2.0,
            tip_depth_mm=15.8,
            rpm_max=800,
            site_fdi=site_fdi,
        ),
        DrillStepRow(
            step_index=3,
            drill_ref="DR-FINAL-38",
            role="final",
            drill_diameter_mm=3.8,
            working_length_mm=18.0,
            stop_depth_mm=15.0,
            collar_height_mm=2.0,
            tip_depth_mm=15.8,
            rpm_max=600,
            site_fdi=site_fdi,
        ),
    )


def _sample_card(
    *,
    catalog_provenance_status: str = CATALOG_PROVENANCE_SYNTHETIC,
    is_demo_or_synthetic: bool = True,
    research_only: bool = True,
    review_status: str = "draft_ai",
    clinical_notes: str = "Cần bác sĩ xác nhận trước phẫu thuật và kiểm tra cửa sổ quan sát.",
) -> SurgicalCardInput:
    imp36 = SurgicalImplantRow(
        site_fdi=36,
        implant_id="IMP-36",
        manufacturer="Osstem",
        catalog_ref="TSIII-SA-4010",
        diameter_mm=4.0,
        length_mm=10.0,
        sleeve_offset_mm=5.0,
        sleeve_ref="SLV-50-H5",
        mua_angle_deg=0.0,
        abutment_ref="ABT-STR-40",
        axis_tilt_deg=4.5,
        drill_steps=_sample_steps(36),
        notes="Vị trí răng hàm lớn thứ nhất hàm dưới",
    )
    imp14 = SurgicalImplantRow(
        site_fdi=14,
        implant_id="IMP-14",
        manufacturer="Straumann",
        catalog_ref="BLT-4112",
        diameter_mm=4.1,
        length_mm=12.0,
        sleeve_offset_mm=4.0,
        sleeve_ref="SLV-50-H4",
        mua_angle_deg=17.0,
        abutment_ref="MUA-17-H2.5",
        axis_tilt_deg=16.8,
        notes="Nghiêng nhẹ tránh xoang hàm",
    )
    qc_items = (
        QcSummaryItem(
            check_id="QC-CANAL-36",
            label="Khoảng cách tới ống thần kinh hàm dưới",
            status="PASS",
            measured_mm=2.499,
            threshold_mm=2.0,
            site_fdi=36,
            detail="Cận dưới bảo thủ đạt yêu cầu khai báo",
        ),
        QcSummaryItem(
            check_id="QC-SINUS-14",
            label="Khoảng cách tới đáy xoang hàm",
            status="WARN",
            measured_mm=1.359,
            threshold_mm=1.5,
            site_fdi=14,
            detail="Sát ngưỡng xoang hàm, cần kiểm tra lát cắt CBCT",
        ),
        QcSummaryItem(
            check_id="QC-ROOT-15",
            label="Khoảng cách tới chân răng kế cận",
            status="BLOCK",
            measured_mm=None,
            threshold_mm=1.5,
            site_fdi=14,
            detail="Thiếu phân đoạn chân răng kế cận",
        ),
    )
    return SurgicalCardInput(
        case_code="CASE-2026-0042",
        implants=(imp36, imp14),
        qc_items=qc_items,
        catalog_provenance_status=catalog_provenance_status,
        is_demo_or_synthetic=is_demo_or_synthetic,
        research_only=research_only,
        kit_ref="OneGuide Surgical Kit",
        guide_ref="GUIDE-ARCH-01",
        created_utc="2026-12-19T03:30:00Z",
        review_status=review_status,
        clinical_notes=clinical_notes,
    )


# ---------------------------------------------------------------------------
# 1. Static AST, Py3.9 Compatibility & Dependency Hygiene
# ---------------------------------------------------------------------------
def test_py39_ast_clean_no_forbidden_imports_and_no_bare_except() -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE_PATH), feature_version=(3, 9))

    forbidden_tops = {
        "matplotlib",
        "pylab",
        "PySide2",
        "PySide6",
        "PyQt5",
        "PyQt6",
        "qt",
        "vtk",
        "slicer",
        "urllib",
        "http",
        "requests",
        "httpx",
        "socket",
        "subprocess",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top not in forbidden_tops, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top = node.module.split(".", 1)[0]
                assert top not in forbidden_tops, f"Forbidden import from: {node.module}"
                if node.module == "datetime":
                    assert all(a.name != "UTC" for a in node.names)
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "Bare except handler is forbidden"
            is_single_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_single_pass, "except ...: pass is forbidden"


# ---------------------------------------------------------------------------
# 2. Strict Dataclass Validation & Fail-Closed Numeric / FDI Checks
# ---------------------------------------------------------------------------
def test_rejects_empty_implants_and_duplicate_sites_or_ids() -> None:
    with pytest.raises(SurgicalCardError, match="EMPTY_IMPLANTS"):
        SurgicalCardInput(case_code="CASE-01", implants=())

    imp_a = SurgicalImplantRow(
        site_fdi=36,
        implant_id="IMP-A",
        manufacturer="Osstem",
        catalog_ref="TSIII-4010",
        diameter_mm=4.0,
        length_mm=10.0,
    )
    imp_dup_fdi = SurgicalImplantRow(
        site_fdi=36,
        implant_id="IMP-B",
        manufacturer="Osstem",
        catalog_ref="TSIII-4010",
        diameter_mm=4.0,
        length_mm=10.0,
    )
    with pytest.raises(SurgicalCardError, match="DUPLICATE_SITE_FDI"):
        SurgicalCardInput(case_code="CASE-01", implants=(imp_a, imp_dup_fdi))

    imp_dup_id = SurgicalImplantRow(
        site_fdi=46,
        implant_id="IMP-A",
        manufacturer="Osstem",
        catalog_ref="TSIII-4010",
        diameter_mm=4.0,
        length_mm=10.0,
    )
    with pytest.raises(SurgicalCardError, match="DUPLICATE_IMPLANT_ID"):
        SurgicalCardInput(case_code="CASE-01", implants=(imp_a, imp_dup_id))


@pytest.mark.parametrize("bad_fdi", [0, 10, 19, 20, 29, 30, 39, 40, 49, 51, -36, 36.0, "36", True])
def test_rejects_invalid_fdi_numbers(bad_fdi: object) -> None:
    with pytest.raises(SurgicalCardError):
        SurgicalImplantRow(
            site_fdi=bad_fdi,  # type: ignore[arg-type]
            implant_id="IMP-1",
            manufacturer="Osstem",
            catalog_ref="TSIII-4010",
            diameter_mm=4.0,
            length_mm=10.0,
        )


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf, 0.0, -4.0, True, "4.0", None])
def test_rejects_non_finite_or_non_positive_implant_dimensions(bad_val: object) -> None:
    with pytest.raises(SurgicalCardError):
        SurgicalImplantRow(
            site_fdi=36,
            implant_id="IMP-1",
            manufacturer="Osstem",
            catalog_ref="TSIII-4010",
            diameter_mm=bad_val,  # type: ignore[arg-type]
            length_mm=10.0,
        )
    with pytest.raises(SurgicalCardError):
        SurgicalImplantRow(
            site_fdi=36,
            implant_id="IMP-1",
            manufacturer="Osstem",
            catalog_ref="TSIII-4010",
            diameter_mm=4.0,
            length_mm=bad_val,  # type: ignore[arg-type]
        )


def test_rejects_negative_offset_invalid_mua_and_bad_drill_steps() -> None:
    with pytest.raises(SurgicalCardError):
        SurgicalImplantRow(
            site_fdi=36,
            implant_id="IMP-1",
            manufacturer="Osstem",
            catalog_ref="TSIII-4010",
            diameter_mm=4.0,
            length_mm=10.0,
            sleeve_offset_mm=-0.5,
        )
    with pytest.raises(SurgicalCardError):
        SurgicalImplantRow(
            site_fdi=36,
            implant_id="IMP-1",
            manufacturer="Osstem",
            catalog_ref="TSIII-4010",
            diameter_mm=4.0,
            length_mm=10.0,
            mua_angle_deg=75.0,
        )
    with pytest.raises(SurgicalCardError, match="TIP_SHALLOW_THAN_STOP"):
        DrillStepRow(
            step_index=1,
            drill_ref="DR-1",
            role="pilot",
            drill_diameter_mm=2.0,
            working_length_mm=18.0,
            stop_depth_mm=15.0,
            tip_depth_mm=14.0,
        )
    step1 = DrillStepRow(1, "DR-1", "pilot", 2.0, 18.0, 15.0, site_fdi=36)
    step_dup = DrillStepRow(1, "DR-2", "twist", 3.0, 18.0, 15.0, site_fdi=36)
    with pytest.raises(SurgicalCardError, match="STEP_INDEX_NOT_STRICTLY_INCREASING"):
        SurgicalImplantRow(
            site_fdi=36,
            implant_id="IMP-1",
            manufacturer="Osstem",
            catalog_ref="TSIII-4010",
            diameter_mm=4.0,
            length_mm=10.0,
            drill_steps=(step1, step_dup),
        )


def test_rejects_evil_subclasses_and_bad_enums_or_timestamps() -> None:
    class EvilStr(str):
        pass

    class EvilFloat(float):
        pass

    with pytest.raises(SurgicalCardError):
        SurgicalImplantRow(
            site_fdi=36,
            implant_id=EvilStr("IMP-36"),
            manufacturer="Osstem",
            catalog_ref="TSIII-4010",
            diameter_mm=4.0,
            length_mm=10.0,
        )
    with pytest.raises(SurgicalCardError):
        SurgicalImplantRow(
            site_fdi=36,
            implant_id="IMP-36",
            manufacturer="Osstem",
            catalog_ref="TSIII-4010",
            diameter_mm=EvilFloat(4.0),
            length_mm=10.0,
        )
    with pytest.raises(SurgicalCardError, match="INVALID_QC_STATUS"):
        QcSummaryItem(check_id="QC-1", label="Kiểm tra", status="OK")

    imp = SurgicalImplantRow(36, "IMP-36", "Osstem", "TSIII-4010", 4.0, 10.0)
    with pytest.raises(SurgicalCardError, match="INVALID_PROVENANCE_STATUS"):
        SurgicalCardInput(
            case_code="CASE-01",
            implants=(imp,),
            catalog_provenance_status="UNKNOWN_VENDOR",
        )
    with pytest.raises(SurgicalCardError, match="INVALID_ISO_UTC_TIMESTAMP"):
        SurgicalCardInput(
            case_code="CASE-01",
            implants=(imp,),
            created_utc="2026-12-19T10:30:00+07:00",
        )


def test_drill_step_row_from_drilling_step_bridge() -> None:
    proto_step = DrillingStep(
        step_index=2,
        drill_ref="KIT-TWIST-32",
        role="twist",
        drill_diameter_mm=3.2,
        working_length_mm=20.0,
        drill_stop_depth_mm=15.0,
        tip_depth_mm=15.6,
        collar_height_mm=4.4,
    )
    row = DrillStepRow.from_drilling_step(proto_step, site_fdi=46, rpm_max=800)
    assert row.step_index == 2
    assert row.drill_ref == "KIT-TWIST-32"
    assert row.stop_depth_mm == 15.0
    assert row.tip_depth_mm == 15.6
    assert row.collar_height_mm == 4.4
    assert row.site_fdi == 46


# ---------------------------------------------------------------------------
# 3. Zero-PHI, Zero-DICOM, Zero-Path, Zero-F06, Zero-URL & Zero-Echo Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("secret_payload", "sentinel"),
    [
        ("Nguyen Van An", "Nguyen"),
        ("John Smith", "Smith"),
        ("PatientName: SecretCase", "SecretCase"),
        ("patient@clinic.vn", "clinic.vn"),
        ("0912345678", "0912345678"),
        ("123-45-6789", "6789"),
        ("1234567890", "1234567890"),
        ("(0010,0010)", "0010"),
        ("0010|0020", "0020"),
        ("00100020", "00100020"),
        ("Nguyen^Van^A", "Nguyen"),
        ("C:" + "\\" + "Clinics" + "\\" + "patient_scan.dcm", "patient_scan"),
        ("/" + "Users" + "/" + "alice" + "/" + "cbct_secret.nii.gz", "cbct_secret"),
        ("\\\\" + "fileserver" + "\\" + "share" + "\\" + "secret_case.stl", "secret_case"),
        ("~" + "/" + "Desktop" + "/" + "private_scan.dcm", "private_scan"),
        ("850 HU bone", "850"),
        ("H.U. 920", "920"),
        ("Mật độ xương D2", "D2"),
        ("mật độ xương cao", "mật độ"),
        ("Misch D3 bone", "Misch"),
        ("Lekholm Zarb", "Lekholm"),
        ("giá trị xám 1150", "1150"),
        ("\u041dU 600", "600"),
        ("https://evil.example/tracker.png", "evil.example"),
        ("http://cdn.local/font.css", "cdn.local"),
        ("javascript:alert(1)", "alert"),
        ("data:text/html,<script>alert(1)</script>", "alert"),
        ("data:image/png;base64,secretbytes", "secretbytes"),
        ("cbct/case_secret_01.dcm", "case_secret_01"),
        ("scans/archive/vol_hidden.nii.gz", "vol_hidden"),
        ("@import url(x)", "@import"),
    ],
)
def test_rejects_phi_dicom_paths_f06_and_urls_with_zero_echo(
    secret_payload: str,
    sentinel: str,
) -> None:
    # Test inside implant notes / manufacturer
    with pytest.raises(SurgicalCardError) as exc_info:
        SurgicalImplantRow(
            site_fdi=36,
            implant_id="IMP-36",
            manufacturer="Osstem",
            catalog_ref="TSIII-4010",
            diameter_mm=4.0,
            length_mm=10.0,
            notes=secret_payload,
        )
    err_msg = str(exc_info.value)
    assert sentinel not in err_msg
    assert secret_payload not in err_msg

    # Test inside QC detail
    with pytest.raises(SurgicalCardError) as qc_exc:
        QcSummaryItem(
            check_id="QC-1",
            label="Kiểm tra an toàn",
            status="WARN",
            measured_mm=1.8,
            detail=secret_payload,
        )
    qc_err = str(qc_exc.value)
    assert sentinel not in qc_err
    assert secret_payload not in qc_err


def test_rejects_phi_in_case_code_and_false_approval_claim_in_draft_notes() -> None:
    imp = SurgicalImplantRow(36, "IMP-36", "Osstem", "TSIII-4010", 4.0, 10.0)
    with pytest.raises(SurgicalCardError) as exc_info:
        SurgicalCardInput(case_code="PatientName_00100010", implants=(imp,))
    assert "00100010" not in str(exc_info.value)
    assert "PatientName" not in str(exc_info.value)

    with pytest.raises(SurgicalCardError) as f06_exc:
        SurgicalCardInput(case_code="HU_850_CASE", implants=(imp,))
    assert "850" not in str(f06_exc.value)
    assert "HU" not in str(f06_exc.value)

    with pytest.raises(SurgicalCardError, match="UNAPPROVED_CASE_APPROVAL_CLAIM"):
        SurgicalCardInput(
            case_code="CASE-2026-01",
            implants=(imp,),
            review_status="draft_ai",
            clinical_notes="Kế hoạch đã được bác sĩ phê duyệt và sẵn sàng phẫu thuật.",
        )


# ---------------------------------------------------------------------------
# 4. Vector SVG Validity, FDI Highlighting & Proportional Depth-Bar Geometry
# ---------------------------------------------------------------------------
def test_fdi_arch_svg_well_formed_xml_all_32_teeth_and_mua_badges() -> None:
    card = _sample_card()
    svg = render_fdi_arch_svg(card, standalone=True)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")

    fdi_groups = {
        int(el.attrib["data-fdi"]): el
        for el in root.iter()
        if el.tag.endswith("g") and "data-fdi" in el.attrib
    }
    expected_all = set(UPPER_FDI_ORDER) | set(LOWER_FDI_ORDER)
    assert set(fdi_groups.keys()) == expected_all
    assert len(fdi_groups) == 32

    for fdi, group in fdi_groups.items():
        if fdi in (36, 14):
            assert group.attrib["data-planned"] == "true"
        else:
            assert group.attrib["data-planned"] == "false"

    # Planned site 14 has MUA 17.0 deg; site 36 has MUA 0.0 deg (no MUA badge)
    g14_text = "".join(fdi_groups[14].itertext())
    g36_text = "".join(fdi_groups[36].itertext())
    assert "Ø4.1×12.0" in g14_text
    assert "MUA 17.0°" in g14_text
    assert "Ø4.0×10.0" in g36_text
    assert "MUA" not in g36_text
    assert DEMO_WATERMARK_TEXT in svg


def test_drill_depth_svg_exact_proportionality_and_total_depth() -> None:
    card = _sample_card()
    svg = render_drill_depth_svg(card, standalone=True)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")

    site_groups = {
        int(el.attrib["data-site-fdi"]): el
        for el in root.iter()
        if el.tag.endswith("g") and "data-site-fdi" in el.attrib
    }
    assert set(site_groups.keys()) == {36, 14}

    # Site 36: length=10.0, offset=5.0 -> total=15.0
    g36 = site_groups[36]
    assert math.isclose(float(g36.attrib["data-total-depth-mm"]), 15.0, abs_tol=1e-9)
    rects36 = {
        el.attrib["data-segment"]: float(el.attrib["width"])
        for el in g36.iter()
        if el.tag.endswith("rect") and "data-segment" in el.attrib
    }
    assert math.isclose(rects36["bone_osteotomy"] / rects36["sleeve_offset"], 10.0 / 5.0, rel_tol=1e-3)

    # Site 14: length=12.0, offset=4.0 -> total=16.0
    g14 = site_groups[14]
    assert math.isclose(float(g14.attrib["data-total-depth-mm"]), 16.0, abs_tol=1e-9)
    rects14 = {
        el.attrib["data-segment"]: float(el.attrib["width"])
        for el in g14.iter()
        if el.tag.endswith("rect") and "data-segment" in el.attrib
    }
    assert math.isclose(rects14["bone_osteotomy"] / rects14["sleeve_offset"], 12.0 / 4.0, rel_tol=1e-3)

    # Cross-site total-bar proportionality: 15.0 vs 16.0
    tot36_w = rects36["bone_osteotomy"] + rects36["sleeve_offset"]
    tot14_w = rects14["bone_osteotomy"] + rects14["sleeve_offset"]
    assert math.isclose(tot36_w / tot14_w, 15.0 / 16.0, rel_tol=1e-3)


# ---------------------------------------------------------------------------
# 5. Catalog Provenance & Watermark Matrix
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("prov", "is_demo", "research_only", "expect_watermark"),
    [
        (CATALOG_PROVENANCE_SYNTHETIC, True, True, True),
        (CATALOG_PROVENANCE_VERIFIED, True, False, True),
        (CATALOG_PROVENANCE_VERIFIED, False, True, True),
        (CATALOG_PROVENANCE_SYNTHETIC, False, False, True),
        (CATALOG_PROVENANCE_VERIFIED, False, False, False),
    ],
)
def test_watermark_rules_across_provenance_and_flags(
    prov: str,
    is_demo: bool,
    research_only: bool,
    expect_watermark: bool,
) -> None:
    card = _sample_card(
        catalog_provenance_status=prov,
        is_demo_or_synthetic=is_demo,
        research_only=research_only,
    )
    assert card.requires_demo_watermark is expect_watermark
    html_doc = render_surgical_card_html(card)
    arch_svg = render_fdi_arch_svg(card)
    depth_svg = render_drill_depth_svg(card)

    assert (DEMO_WATERMARK_TEXT in html_doc) is expect_watermark
    assert (DEMO_WATERMARK_TEXT in arch_svg) is expect_watermark
    assert (DEMO_WATERMARK_TEXT in depth_svg) is expect_watermark
    # Clinician sign-off is ALWAYS mandatory regardless of watermark status
    assert CLINICIAN_SIGNOFF_LABEL in html_doc
    assert prov in html_doc


# ---------------------------------------------------------------------------
# 6. Self-Contained Printable HTML, Conservative QC Display & XSS/XML Escaping
# ---------------------------------------------------------------------------
class _SafetyHTMLInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.attrs: list[tuple[str, str, str | None]] = []
        self.text_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag.lower())
        for name, val in attrs:
            self.attrs.append((tag.lower(), name.lower(), val))

    def handle_data(self, data: str) -> None:
        self.text_chunks.append(data)


def test_html_self_contained_zero_external_urls_print_css_and_conservative_qc() -> None:
    card = _sample_card()
    html_doc = render_surgical_card_html(card)

    assert "<!DOCTYPE html>" in html_doc
    assert html.escape(SURGICAL_CARD_HEADER_TITLE, quote=True) in html_doc
    parser = _SafetyHTMLInspector()
    parser.feed(html_doc)
    assert SURGICAL_CARD_HEADER_TITLE in "".join(parser.text_chunks)
    assert CLINICIAN_SIGNOFF_LABEL in html_doc
    assert "@page" in html_doc
    assert "size: A4" in html_doc

    # Strictly zero external URLs, scripts, or CSS @import
    lower = html_doc.lower()
    assert "http://" not in lower
    assert "https://" not in lower
    assert "<script" not in lower
    assert "@import" not in lower

    # Conservative floor truncation on clearances (2.499 -> 2.49 mm, 1.359 -> 1.35 mm, None -> không đo được)
    assert "2.49 mm" in html_doc
    assert "1.35 mm" in html_doc
    assert UNMEASURED_TEXT in html_doc
    assert "PASS: 1" in html_doc
    assert "WARN: 1" in html_doc
    assert "BLOCK: 1" in html_doc


def test_preserves_exact_sub_tenth_mm_and_fails_closed_when_tip_depth_missing() -> None:
    step = DrillStepRow(
        step_index=1,
        drill_ref="DR-PILOT-20",
        role="pilot",
        drill_diameter_mm=2.0,
        working_length_mm=20.0,
        stop_depth_mm=16.25,
        collar_height_mm=0.02,
        tip_depth_mm=None,
        site_fdi=41,
    )
    imp41 = SurgicalImplantRow(
        site_fdi=41,
        implant_id="IMP-41",
        manufacturer="Nobel Biocare",
        catalog_ref="NP-3751125",
        diameter_mm=3.75,
        length_mm=11.25,
        sleeve_offset_mm=5.0,
        mua_angle_deg=25.0,
        drill_steps=(step,),
    )
    imp31 = SurgicalImplantRow(
        site_fdi=31,
        implant_id="IMP-31",
        manufacturer="Dentium",
        catalog_ref="SL-3751125",
        diameter_mm=3.75,
        length_mm=11.25,
        sleeve_offset_mm=0.1 + 0.2,
        mua_angle_deg=15.0,
    )
    card = SurgicalCardInput(case_code="CASE-PRECISION-01", implants=(imp41, imp31))

    arch_svg = render_fdi_arch_svg(card, standalone=True)
    depth_svg = render_drill_depth_svg(card, standalone=True)
    html_doc = render_surgical_card_html(card)
    ET.fromstring(arch_svg)
    ET.fromstring(depth_svg)

    # Never round 3.75 -> 3.8 or 11.25 -> 11.2 on an OR drill sheet
    assert "Ø3.75×11.25" in arch_svg
    assert "Ø3.75 × 11.25" in html_doc
    assert "MUA 25.0°" in arch_svg
    assert "0.02 mm" in html_doc
    assert "0.30000000000000004" not in html_doc
    assert "0.3 mm" in html_doc

    # Missing tip_depth_mm MUST render as UNMEASURED_TEXT, never silently equal stop_depth_mm
    row_match = re.search(r"<tr>.*?DR-PILOT-20.*?</tr>", html_doc, re.DOTALL)
    assert row_match is not None
    assert UNMEASURED_TEXT in row_match.group(0)


def test_xss_and_xml_injection_escaped_everywhere() -> None:
    xss_a = '<script>alert(1)</script> & "quote"'
    xss_b = "</text><svg onload=alert(2)><text> 'single'"
    xss_c = '<img src=x onerror="evil()">'

    imp = SurgicalImplantRow(
        site_fdi=36,
        implant_id="IMP-XSS-36",
        manufacturer=xss_a,
        catalog_ref=xss_b,
        diameter_mm=4.0,
        length_mm=10.0,
        sleeve_offset_mm=4.5,
        drill_steps=(
            DrillStepRow(
                step_index=1,
                drill_ref=xss_b,
                role="pilot",
                drill_diameter_mm=2.0,
                working_length_mm=18.0,
                stop_depth_mm=14.5,
                site_fdi=36,
                notes=xss_c,
            ),
        ),
        notes=xss_c,
    )
    qc = QcSummaryItem(
        check_id="QC-XSS-1",
        label=xss_a,
        status="WARN",
        measured_mm=1.8,
        detail=xss_c,
    )
    card = SurgicalCardInput(
        case_code="CASE-XSS-01",
        implants=(imp,),
        qc_items=(qc,),
        clinical_notes=xss_a + "\n" + xss_c,
    )

    arch_svg = render_fdi_arch_svg(card, standalone=True)
    depth_svg = render_drill_depth_svg(card, standalone=True)
    html_doc = render_surgical_card_html(card)

    forbidden_tags = {"script", "img", "iframe", "object", "embed", "link"}

    # Both SVGs must remain 100% well-formed XML with zero injected tags or event/URL attrs
    for svg_blob in (arch_svg, depth_svg):
        root = ET.fromstring(svg_blob)
        svg_count = 0
        for el in root.iter():
            local = el.tag.rsplit("}", 1)[-1].lower()
            assert local not in forbidden_tags
            if local == "svg":
                svg_count += 1
            for attr_name in el.attrib:
                attr_local = attr_name.rsplit("}", 1)[-1].lower()
                assert not attr_local.startswith("on")
                assert attr_local not in {"href", "src"}
        assert svg_count == 1

    # HTML DOM must contain zero injected tags, zero event handlers, zero external URLs
    inspector = _SafetyHTMLInspector()
    inspector.feed(html_doc)
    assert not (set(inspector.tags) & forbidden_tags)
    assert inspector.tags.count("svg") == 2
    for _tag, attr_name, _val in inspector.attrs:
        assert not attr_name.startswith("on")
        assert attr_name not in {"href", "src"}

    # Raw tag payloads must never appear unescaped in HTML or SVGs
    for blob in (arch_svg, depth_svg, html_doc):
        low = blob.lower()
        assert "<script" not in low
        assert "<img" not in low
        assert "<svg onload" not in low

    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert "&amp;" in html_doc
    assert "&quot;quote&quot;" in html_doc
    assert "&#x27;single&#x27;" in html_doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in arch_svg
    assert "&lt;svg onload=alert(2)&gt;" in arch_svg


def test_empty_drill_steps_and_empty_qc_fail_closed_notices() -> None:
    imp = SurgicalImplantRow(36, "IMP-36", "Osstem", "TSIII-4010", 4.0, 10.0)
    card = SurgicalCardInput(case_code="CASE-EMPTY-01", implants=(imp,))
    html_doc = render_surgical_card_html(card)
    assert "CHƯA CÓ TRÌNH TỰ MŨI KHOAN CHI TIẾT" in html_doc
    assert "Chưa có hạng mục kiểm soát an toàn (QC)" in html_doc


# ---------------------------------------------------------------------------
# 7. Atomic File Export, Symlink / Reparse-Point Rejection & SHA-256 Digests
# ---------------------------------------------------------------------------
def test_export_surgical_card_atomic_sha256_and_manifest(tmp_path: Path) -> None:
    card = _sample_card()
    out_dir = tmp_path / "drill_card_bundle"

    res = export_surgical_card(card, out_dir)

    assert res.out_dir == out_dir
    assert res.html_path == out_dir / "surgical_drill_card.html"
    assert res.svg_path == out_dir / "fdi_arch_map.svg"
    assert res.manifest_path == out_dir / "surgical_card_manifest.json"
    assert res.html_path.is_file()
    assert res.svg_path.is_file()
    assert res.manifest_path.is_file()

    # No leftover temp files
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "fdi_arch_map.svg",
        "surgical_card_manifest.json",
        "surgical_drill_card.html",
    ]

    # Exact SHA-256 verification
    for fname, path in (
        ("surgical_drill_card.html", res.html_path),
        ("fdi_arch_map.svg", res.svg_path),
        ("surgical_card_manifest.json", res.manifest_path),
    ):
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert res.sha256[fname] == actual_sha
        assert re.fullmatch(r"[0-9a-f]{64}", actual_sha)

    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest == res.manifest
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["case_code"] == "CASE-2026-0042"
    assert manifest["watermark_applied"] is True
    assert manifest["fdi_sites"] == [36, 14]
    assert manifest["qc_summary"] == {"PASS": 1, "WARN": 1, "BLOCK": 1}
    assert manifest["files"]["surgical_drill_card.html"]["sha256"] == res.sha256["surgical_drill_card.html"]
    assert manifest["files"]["fdi_arch_map.svg"]["sha256"] == res.sha256["fdi_arch_map.svg"]

    # Standalone exported SVG parses cleanly
    ET.fromstring(res.svg_path.read_text(encoding="utf-8"))

    # Atomic overwrite works cleanly on second export
    verified_card = _sample_card(
        catalog_provenance_status=CATALOG_PROVENANCE_VERIFIED,
        is_demo_or_synthetic=False,
        research_only=False,
    )
    res2 = export_surgical_card(verified_card, out_dir)
    assert res2.manifest["watermark_applied"] is False
    assert res2.sha256["surgical_drill_card.html"] != res.sha256["surgical_drill_card.html"]


def test_export_rejects_symlinks_and_windows_reparse_points(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = _sample_card()

    # 1. Symlink out_dir
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(SurgicalCardError, match="SYMLINK_OR_REPARSE_POINT_REJECTED"):
        export_surgical_card(card, link_dir)

    # 2. Symlink in parent chain
    nested_under_link = link_dir / "nested"
    with pytest.raises(SurgicalCardError, match="SYMLINK_OR_REPARSE_POINT_REJECTED"):
        export_surgical_card(card, nested_under_link)

    # 3. Pre-existing target file is a symlink -> external sentinel file must remain untouched
    victim = tmp_path / "victim.txt"
    victim.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
    out_with_link_target = tmp_path / "out_with_link"
    out_with_link_target.mkdir()
    (out_with_link_target / "surgical_drill_card.html").symlink_to(victim)
    with pytest.raises(SurgicalCardError, match="TARGET_SYMLINK_OR_REPARSE_POINT_REJECTED"):
        export_surgical_card(card, out_with_link_target)
    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

    # 4. Simulated Windows NTFS junction / reparse point via os.lstat attributes
    reparse_dir = tmp_path / "ntfs_junction"
    reparse_dir.mkdir()
    orig_lstat = os.lstat

    def _fake_lstat(path: object, *args: object, **kwargs: object) -> object:
        st = orig_lstat(path, *args, **kwargs)  # type: ignore[arg-type]
        if Path(os.fspath(path)) == reparse_dir:  # type: ignore[arg-type]
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_file_attributes=0x0400,
                st_reparse_tag=0xA0000003,
            )
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat)
    with pytest.raises(SurgicalCardError, match="SYMLINK_OR_REPARSE_POINT_REJECTED"):
        export_surgical_card(card, reparse_dir)


def test_export_rejects_file_as_out_dir_and_directory_as_target(tmp_path: Path) -> None:
    card = _sample_card()

    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_text("hello", encoding="utf-8")
    with pytest.raises(SurgicalCardError, match="NOT_A_DIRECTORY"):
        export_surgical_card(card, regular_file)

    bad_out = tmp_path / "bad_out"
    bad_out.mkdir()
    (bad_out / "fdi_arch_map.svg").mkdir()
    with pytest.raises(SurgicalCardError, match="TARGET_IS_DIRECTORY"):
        export_surgical_card(card, bad_out)


def test_export_uses_atomic_replace_with_retry_for_all_three_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = _sample_card()
    calls: list[str] = []
    orig_replace = sce_mod.atomic_replace_with_retry

    def _spy_replace(src: object, dst: object, **kwargs: object) -> Path:
        calls.append(Path(os.fspath(dst)).name)  # type: ignore[arg-type]
        return orig_replace(src, dst, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sce_mod, "atomic_replace_with_retry", _spy_replace)
    export_surgical_card(card, tmp_path / "atomic_spy_out")

    assert sorted(calls) == [
        "fdi_arch_map.svg",
        "surgical_card_manifest.json",
        "surgical_drill_card.html",
    ]
