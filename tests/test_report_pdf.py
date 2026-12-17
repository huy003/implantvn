"""Unit tests cho ivn/report_pdf.py (A9-06 / F14 — PDF báo cáo tiếng Việt).

Toàn bộ dữ liệu thử là 100% SYNTHETIC — không chứa dữ liệu bệnh nhân.
"""
from __future__ import annotations

import ast
import copy
import json
import os
import re
import subprocess
import sys
import warnings
import zlib
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping

import pytest

import ivn.report_pdf as report_pdf
from ivn.report_pdf import (
    AUGMENTATION_WATERMARK,
    REPORT_DISCLAIMER,
    SAFE_NARRATIVE_FALLBACK,
    UNMEASURED_TEXT,
    ReportPDFError,
    build_report_sections,
    format_value,
    generate_report_pdf,
    generate_report_pdf_from_file,
)


def _make_approved_case() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "case_id": "IVN-SYNTH-PDF-001",
        "created_at": "2026-12-05T03:00:00Z",
        "updated_at": "2026-12-05T03:30:00+07:00",
        "data_kind": "SYNTHETIC_PHANTOM",
        "site_fdi": 46,
        "units": {
            "length": "mm",
            "volume": "mm3",
            "angle": "deg",
            "currency": "VND",
        },
        "coordinate_frame": "CBCT_LPS",
        "review_status": "approved",
        "source": {
            "cbct": "1.2.826.0.1.3680043.8.498.10001",
            "pano": "raw/pano/pano.png",
            "pano_source": "radiograph",
            "ios_upper": "raw/ios_upper/ios_upper.stl",
            "ios_lower": "raw/ios_lower/ios_lower.stl",
            "bite": "raw/bite/bite.stl",
            "manifest_sha256": "a" * 64,
        },
        "qc": {
            "input_ok": True,
            "registration_ok": True,
            "risk_structures_reviewed": True,
            "registration_tre_mm": 0.28,
            "mesh_qc_ok": True,
        },
        "measurements": [
            {
                "id": "m-canal-1",
                "type": "clearance_mandibular_canal",
                "review_status": "approved",
                "unit": "mm",
                "value_mm": 4.65,
                "error_budget_mm": 1.0,
                "value_after_budget_mm": 3.65,
                "discretization_mm": 0.2,
                "collision": False,
                "interior_overlap": False,
                "contact_within_discretization": False,
                "closest_implant_point_lps": [0.0, 0.0, -31.0],
            },
            {
                "id": "m-width-crest",
                "type": "ridge_width",
                "review_status": "approved",
                "unit": "mm",
                "value_mm": 4.1,
                "site_plane_id": "plane-crest",
            },
        ],
        "width_before": [
            {"depth_mm": 0.0, "axis_in_bone": True, "width_mm": 4.1, "required_mm": 7.0, "deficit_mm": 2.9},
            {"depth_mm": 6.0, "axis_in_bone": True, "width_mm": 7.0, "required_mm": 7.0, "deficit_mm": 0.0},
        ],
        "width_after_target": [
            {"depth_mm": 0.0, "axis_in_bone": True, "width_mm": 7.0, "required_mm": 7.0, "deficit_mm": 0.0},
        ],
        "implant": {
            "review_status": "approved",
            "catalog_ref": "SYNTHETIC-4.0x10",
            "implant_kind": "standard",
            "diameter_mm": 4.0,
            "length_mm": 10.0,
            "platform_lps": [0.0, 0.0, -21.0],
            "apex_lps": [0.0, 0.0, -31.0],
            "axis_lps": [0.0, 0.0, -1.0],
            "graft_type": "gbr",
            "graft_volume_mm3": 72.4,
        },
        "augmentation": {
            "review_status": "approved",
            "clinician_indicated": True,
            "type": "gbr",
            "target_bone_version": "target-v1",
            "planned_volume_mm3": 72.4,
            "planned_volume_cm3": 0.0724,
            "discretization_uncertainty_mm3": 3.2,
            "voxel_count": 2413,
            "voxel_volume_mm3": 0.03,
            "target_removes_existing_bone_voxels": 0,
            "not_a_biological_prediction": True,
            "note": "Mô phỏng hình học dự kiến; không dự đoán sinh học.",
        },
        "bone_quality": {
            "review_status": "approved",
            "indicators": {
                "morphology_assessable": True,
                "quantitative_density_validated": False,
                "primary_stability_claimed_from_image": False,
            },
            "cortical": "Vỏ xương mặt ngoài liên tục, dày vừa theo quan sát MPR",
            "trabecular": "Mạng bè xương quan sát rõ trên lát cắt cắt ngang",
            "defect": "Khuyết nhẹ mặt ngoài vùng mào xương",
            "note": "Đánh giá định tính của bác sĩ; không quy đổi độ xám CBCT sang mật độ định lượng.",
            "evaluated_by": "dr_implant_reviewer",
            "evaluated_at": "2026-12-05T03:15:00Z",
        },
        "options": [
            {
                "id": "opt-1",
                "review_status": "approved",
                "approved": True,
                "plan": {
                    "implant_kind": "standard",
                    "diameter_mm": 4.0,
                    "length_mm": 10.0,
                    "platform_lps": [0.0, 0.0, -21.0],
                    "axis_lps": [0.0, 0.0, -1.0],
                    "graft_type": "gbr",
                    "graft_volume_mm3": 72.4,
                    "catalog_ref": "SYNTHETIC-4.0x10",
                },
                "metrics": {"clearance_canal_mm": 4.65, "graft_volume_mm3": 72.4},
            }
        ],
        "decision": {
            "review_status": "approved",
            "engine_version": "de-0.1",
            "config_version": "cfg-synth-1",
            "config_approved_by": "dr_implant_reviewer",
            "ordering_rule": "front_then_dominance_count_then_input",
            "rejected": {},
            "fronts": [["opt-1"]],
            "dominated_by": {"opt-1": []},
            "presented": ["opt-1"],
            "selected_option_id": "opt-1",
            "selected_by": "dr_implant_reviewer",
        },
        "cost": {
            "review_status": "approved",
            "currency": "VND",
            "catalog_version": "SYNTH-PRICE-2026",
            "option_id": "opt-1",
            "approved": True,
            "components": [
                {
                    "item": "implant_fixture",
                    "quantity": 1,
                    "unit_price_vnd": 15000000,
                    "subtotal_vnd": 15000000,
                    "is_estimate": False,
                },
                {
                    "item": "bone_graft_per_0_5cc",
                    "quantity": 1,
                    "unit_price_vnd": 3000000,
                    "subtotal_vnd": 3000000,
                    "is_estimate": True,
                },
            ],
            "total_vnd": 18000000,
            "has_uncertain_components": True,
            "budget_vnd": 25000000,
            "within_budget": True,
        },
        "clinician_approval": {
            "status": "approved",
            "approved_by": "dr_implant_reviewer",
            "approved_at": "2026-12-05T03:25:00Z",
            "note": "Đã rà soát đầy đủ cấu trúc giải phẫu.",
        },
        "report_id": "RPT-SYNTH-PDF-001",
    }


def _make_partial_unstarted_case() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "case_id": "IVN-SYNTH-NEW-002",
        "created_at": "2026-12-05T03:00:00Z",
        "site_fdi": None,
        "units": {
            "length": "mm",
            "volume": "mm3",
            "angle": "deg",
            "currency": "VND",
        },
        "coordinate_frame": "CBCT_LPS",
        "review_status": "not_started",
        "source": {"cbct": None},
        "qc": {
            "input_ok": None,
            "registration_ok": None,
            "risk_structures_reviewed": None,
            "registration_tre_mm": None,
        },
        "measurements": [
            {
                "type": "ridge_width",
                "value_mm": None,
                "value_after_budget_mm": None,
                "discretization_mm": None,
                "collision": None,
                "review_status": "pending",
            },
            {
                "type": "clearance_mandibular_canal",
                "value_mm": None,
                "value_after_budget_mm": None,
                "collision": None,
                "review_status": "unmeasured",
            },
        ],
        "width_before": [
            {"depth_mm": 0.0, "axis_in_bone": False, "width_mm": None, "required_mm": None, "deficit_mm": None},
        ],
        "implant": {
            "review_status": "not_started",
            "diameter_mm": None,
            "length_mm": None,
            "graft_volume_mm3": None,
        },
        "augmentation": {
            "review_status": "not_started",
            "clinician_indicated": None,
            "type": None,
            "target_bone_version": None,
            "planned_volume_mm3": None,
            "planned_volume_cm3": None,
            "discretization_uncertainty_mm3": None,
            "voxel_count": None,
            "voxel_volume_mm3": None,
            "not_a_biological_prediction": True,
        },
        "bone_quality": {
            "review_status": "not_started",
            "indicators": {
                "morphology_assessable": False,
                "quantitative_density_validated": False,
                "primary_stability_claimed_from_image": False,
            },
            "cortical": None,
            "trabecular": None,
            "defect": None,
            "note": None,
            "evaluated_by": None,
            "evaluated_at": None,
        },
        "options": [],
        "decision": None,
        "cost": {
            "review_status": "not_started",
            "currency": "VND",
            "catalog_version": None,
            "total_vnd": None,
            "has_uncertain_components": None,
            "within_budget": None,
        },
        "clinician_approval": {
            "status": "pending",
            "approved_by": None,
            "approved_at": None,
        },
    }


def _assert_valid_truetype_pdf(pdf_path: Path) -> bytes:
    assert pdf_path.is_file()
    raw = pdf_path.read_bytes()
    assert len(raw) > 2048
    assert raw.startswith(b"%PDF-")
    assert raw.rstrip(b"\r\n").endswith(b"%%EOF")
    assert b"DejaVuSans" in raw
    assert b"/FontDescriptor" in raw
    assert b"/FontFile2" in raw
    return raw


def test_format_value_never_converts_none_to_zero():
    assert format_value(None) == "không đo được"
    assert format_value(None, "mm") == "không đo được"
    assert format_value(None, "mm3") == "không đo được"
    assert format_value(None, "VND") == "không đo được"
    assert format_value(4.65, "mm") == "4.65 mm"
    assert format_value(18000000, "VND") == "18.000.000 VND"
    assert format_value(True) == "Có"
    assert format_value(False) == "Không"


def test_generate_pdf_approved_and_partial_cases_embed_truetype_and_vietnamese(tmp_path: Path):
    approved = _make_approved_case()
    partial = _make_partial_unstarted_case()

    out_approved = tmp_path / "nested" / "approved_report.pdf"
    out_partial = tmp_path / "partial_report.pdf"

    valid_narrative = (
        "Răng 46: trụ 4.0 mm x 10 mm, khoảng cách tới ống thần kinh 4,65 mm "
        "(sau trừ sai số 3.65 mm), bề rộng sống hàm 4.1 mm, thể tích ghép dự kiến 72.4 mm3; "
        "tổng chi phí 18.000.000 VND. Phương án 1."
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p1 = generate_report_pdf(
            approved,
            out_approved,
            require_approved=True,
            narrative_text=valid_narrative,
        )
        p2 = generate_report_pdf(partial, out_partial, require_approved=False)

    font_warnings = [
        str(w.message)
        for w in caught
        if "glyph" in str(w.message).lower() or "font" in str(w.message).lower()
    ]
    assert font_warnings == []

    assert p1 == out_approved
    assert p2 == out_partial
    _assert_valid_truetype_pdf(p1)
    _assert_valid_truetype_pdf(p2)


def test_build_report_sections_renders_khong_do_duoc_for_all_none_fields():
    partial = _make_partial_unstarted_case()
    sections = build_report_sections(partial)
    by_id = {sec["id"]: sec for sec in sections}

    assert REPORT_DISCLAIMER in by_id["header"]["notes"]
    header_kv = {item["label"]: item["value"] for item in by_id["header"]["items"]}
    assert header_kv["Vị trí răng (FDI)"] == UNMEASURED_TEXT
    assert header_kv["Sai số đăng ký (TRE)"] == UNMEASURED_TEXT
    assert header_kv["Bác sĩ phê duyệt"] == UNMEASURED_TEXT
    assert header_kv["Thời điểm phê duyệt"] == UNMEASURED_TEXT

    meas_tables = by_id["measurements"]["tables"]
    assert len(meas_tables) == 2
    meas_rows = meas_tables[0]["rows"]
    for row in meas_rows:
        # Giá trị, Sau trừ sai số, Rời rạc hóa, Va chạm đều phải là 'không đo được'
        assert row[2] == UNMEASURED_TEXT
        assert row[3] == UNMEASURED_TEXT
        assert row[4] == UNMEASURED_TEXT
        assert row[5] == UNMEASURED_TEXT

    width_rows = meas_tables[1]["rows"]
    assert width_rows[0] == ["0.0 mm", "Không", UNMEASURED_TEXT, UNMEASURED_TEXT, UNMEASURED_TEXT]

    bq_kv = {item["label"]: item["value"] for item in by_id["bone_quality"]["items"]}
    assert bq_kv["Chỉ báo cố định — Mật độ định lượng"] == "mật độ định lượng chưa xác thực"
    assert bq_kv["Vỏ xương (cortical)"] == UNMEASURED_TEXT
    assert bq_kv["Xương xốp / bè xương (trabecular)"] == UNMEASURED_TEXT
    assert bq_kv["Khuyết hổng xương (defect)"] == UNMEASURED_TEXT
    assert bq_kv["Người đánh giá"] == UNMEASURED_TEXT

    imp_aug = by_id["implant_augmentation"]
    assert AUGMENTATION_WATERMARK in imp_aug["notes"]
    imp_kv = {item["label"]: item["value"] for item in imp_aug["items"]}
    for key in (
        "Đường kính implant",
        "Chiều dài implant",
        "Thể tích ghép (implant)",
        "Thể tích ghép dự kiến (mm3)",
        "Thể tích ghép dự kiến (cm3)",
        "Sai số rời rạc hóa thể tích",
        "Số voxel ghép dự kiến",
    ):
        assert imp_kv[key] == UNMEASURED_TEXT
        assert imp_kv[key] not in {"0", "0.0", "0 mm", "0.0 mm"}

    cost_kv = {item["label"]: item["value"] for item in by_id["decision_cost"]["items"]}
    assert cost_kv["Phương án được chọn"] == UNMEASURED_TEXT
    assert cost_kv["Tổng chi phí tất định"] == UNMEASURED_TEXT
    assert cost_kv["Phiên bản bảng giá"] == UNMEASURED_TEXT
    assert cost_kv["Trong ngân sách tham chiếu"] == UNMEASURED_TEXT


def test_vietnamese_diacritics_present_and_rendered_without_warnings(tmp_path: Path):
    case = _make_approved_case()
    case["bone_quality"]["note"] = (
        "Hồ sơ ca vùng răng hàm dưới: Không dùng điều trị thật; mật độ định lượng chưa xác thực."
    )
    sections = build_report_sections(case, narrative_text="Phương án 1: không đo được sai lệch ngoài mức cho phép.")
    flat_text = json.dumps(sections, ensure_ascii=False)
    for phrase in (
        "Hồ sơ ca",
        "Không dùng điều trị thật",
        "mật độ định lượng chưa xác thực",
    ):
        assert phrase in flat_text

    # Kết hợp thêm trường None để kiểm tra đủ cụm 'không đo được'
    partial = _make_partial_unstarted_case()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pdf_path = generate_report_pdf(partial, tmp_path / "vn_diacritics.pdf")
    assert not [w for w in caught if "glyph" in str(w.message).lower()]
    _assert_valid_truetype_pdf(pdf_path)


def test_narrative_fabricated_number_replaced_by_safe_fallback(tmp_path: Path):
    case = _make_approved_case()
    fabricated = "Khoảng cách 9.99 mm rất an toàn, mật độ xương 850 HU, tỷ lệ 99%."
    sections = build_report_sections(case, narrative_text=fabricated)
    narrative_sec = [s for s in sections if s["id"] == "narrative"][0]
    assert narrative_sec["fallback_used"] is True
    assert narrative_sec["flagged_count"] >= 3
    assert narrative_sec["notes"] == [SAFE_NARRATIVE_FALLBACK]
    assert "9.99" not in json.dumps(sections, ensure_ascii=False)
    assert "850" not in json.dumps(sections, ensure_ascii=False)

    # Cũng chặn nhãn D2 không khớp regex số thuần
    d2_text = "Đánh giá xương loại D2 cần ghép thêm xương."
    sections_d2 = build_report_sections(case, narrative_text=d2_text)
    narrative_d2 = [s for s in sections_d2 if s["id"] == "narrative"][0]
    assert narrative_d2["fallback_used"] is True
    assert narrative_d2["notes"] == [SAFE_NARRATIVE_FALLBACK]

    out = generate_report_pdf(case, tmp_path / "guarded.pdf", narrative_text=fabricated)
    _assert_valid_truetype_pdf(out)


def test_fail_closed_on_invalid_case_and_unapproved_when_required(tmp_path: Path):
    # 1. Thiếu schema_version
    no_ver = _make_approved_case()
    del no_ver["schema_version"]
    with pytest.raises(ReportPDFError):
        build_report_sections(no_ver)
    with pytest.raises(ReportPDFError):
        generate_report_pdf(no_ver, tmp_path / "bad_ver.pdf")

    # 2. Chứa khóa PHI
    with_phi = _make_approved_case()
    with_phi["patient_name"] = "REDACTED_SYNTH"
    with pytest.raises(ReportPDFError):
        build_report_sections(with_phi)

    # 3. Số 0 ở trường chưa đo (unmeasured)
    zero_unmeasured = _make_partial_unstarted_case()
    zero_unmeasured["measurements"][0]["value_mm"] = 0.0
    with pytest.raises(ReportPDFError):
        build_report_sections(zero_unmeasured)

    # 4. require_approved=True trên ca chưa duyệt
    draft_case = copy.deepcopy(_make_approved_case())
    draft_case["review_status"] = "draft_ai"
    if isinstance(draft_case.get("clinician_approval"), dict):
        draft_case["clinician_approval"]["status"] = "draft_ai"
    with pytest.raises(ReportPDFError, match="require_approved"):
        generate_report_pdf(draft_case, tmp_path / "unapproved.pdf", require_approved=True)
    assert not (tmp_path / "unapproved.pdf").exists()


def test_from_file_and_portability_no_mac_font_paths(tmp_path: Path):
    case = _make_approved_case()
    json_path = tmp_path / "case_utf8.json"
    json_path.write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")

    # Mô phỏng chuẩn hóa đường dẫn kiểu Windows bằng PureWindowsPath -> Path
    win_rel = PureWindowsPath("exports") / "r46" / "bao_cao_ca.pdf"
    target = tmp_path.joinpath(*win_rel.parts)
    out = generate_report_pdf_from_file(json_path, target, require_approved=True)
    assert out == target
    _assert_valid_truetype_pdf(out)

    # Kiểm tra không có tham chiếu font Mac/Windows hệ thống và hợp lệ AST Python 3.9
    src_path = Path(report_pdf.__file__).resolve()
    src_text = src_path.read_text(encoding="utf-8")
    forbidden_refs = (
        "/System/Library/" + "Fonts",
        "/Library/" + "Fonts",
        "C:" + "\\Windows\\Fonts",
        "Helvetica",
    )
    for forbidden in forbidden_refs:
        assert forbidden not in src_text

    ast.parse(src_text, filename=str(src_path), feature_version=(3, 9))

    font_regular, font_bold = report_pdf._resolve_bundled_dejavu_fonts()
    assert "DejaVuSans" in Path(font_regular.get_file()).name
    assert "DejaVuSans" in Path(font_bold.get_file()).name


def _parse_tounicode_cmap(cmap_bytes: bytes) -> dict[int, str]:
    text = cmap_bytes.decode("latin1")
    mapping: dict[int, str] = {}
    for bm in re.finditer(r"beginbfrange\s*(.*?)\s*endbfrange", text, re.S):
        for line in bm.group(1).splitlines():
            m_arr = re.match(r"\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*\[(.*)\]\s*$", line)
            if m_arr:
                start = int(m_arr.group(1), 16)
                for off, hv in enumerate(re.findall(r"<([0-9a-fA-F]+)>", m_arr.group(3))):
                    mapping[start + off] = "".join(
                        chr(int(hv[i : i + 4], 16)) for i in range(0, len(hv), 4)
                    )
                continue
            m_rng = re.match(r"\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*$", line)
            if m_rng:
                start = int(m_rng.group(1), 16)
                end = int(m_rng.group(2), 16)
                dst = int(m_rng.group(3), 16)
                for off in range(end - start + 1):
                    mapping[start + off] = chr(dst + off)
    for bm in re.finditer(r"beginbfchar\s*(.*?)\s*endbfchar", text, re.S):
        for m_ch in re.finditer(r"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>", bm.group(1)):
            hv = m_ch.group(2)
            mapping[int(m_ch.group(1), 16)] = "".join(
                chr(int(hv[i : i + 4], 16)) for i in range(0, len(hv), 4)
            )
    return mapping


def _read_pdf_literal(stream_bytes: bytes, start_idx: int) -> tuple[bytes, int]:
    out = bytearray()
    depth = 1
    i = start_idx + 1
    n = len(stream_bytes)
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12, 40: 40, 41: 41, 92: 92}
    while i < n and depth > 0:
        b = stream_bytes[i]
        if b == 92 and i + 1 < n:
            nxt = stream_bytes[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
            elif 48 <= nxt <= 55:
                j = i + 1
                digits = []
                while j < n and len(digits) < 3 and 48 <= stream_bytes[j] <= 55:
                    digits.append(chr(stream_bytes[j]))
                    j += 1
                out.append(int("".join(digits), 8))
                i = j
            else:
                out.append(nxt)
                i += 2
        elif b == 40:
            depth += 1
            out.append(b)
            i += 1
        elif b == 41:
            depth -= 1
            if depth > 0:
                out.append(b)
            i += 1
        else:
            out.append(b)
            i += 1
    return bytes(out), i


def parse_pdf_objects(pdf_bytes: bytes) -> dict[int, bytes]:
    """Index PDF ``<oid> <gen> obj ... endobj`` bodies by integer object id."""
    return {
        int(m.group(1)): m.group(2)
        for m in re.finditer(rb"(\d+)\s+\d+\s+obj\b(.*?)\bendobj\b", pdf_bytes, re.S)
    }


def extract_pdf_stream(objs: Mapping[int, bytes], oid: int) -> bytes:
    """Extract and optionally FlateDecode-decompress a PDF stream using ``/Length``.

    Uses the stream dictionary's ``/Length`` (direct ``<int>`` or indirect
    ``<oid> <gen> R``) to slice the exact byte payload after ``stream\\r\\n`` or
    ``stream\\n``, avoiding ``stream...endstream`` regex truncation on trailing
    ``0x0d`` bytes. Falls back to ``endstream`` only when ``/Length`` is absent.
    """
    body = objs[oid]
    sm = re.search(rb"\bstream(?:\r\n|\n)", body)
    if not sm:
        return b""
    header = body[: sm.start()]
    start = sm.end()
    len_m = re.search(rb"/Length\s+(\d+)(?:\s+(\d+)\s+R)?\b", header)
    stream_len: int | None = None
    if len_m:
        if len_m.group(2) is not None:
            ref_oid = int(len_m.group(1))
            if ref_oid in objs:
                stream_len = int(objs[ref_oid].strip())
        else:
            stream_len = int(len_m.group(1))
    if stream_len is not None:
        data = body[start : start + stream_len]
    else:
        em = re.search(rb"\r?\nendstream", body[start:])
        data = body[start : start + em.start()] if em else body[start:]
    return zlib.decompress(data) if b"/FlateDecode" in header else data


def _extract_pdf_text_lines(pdf_bytes: bytes) -> list[str]:
    objs = parse_pdf_objects(pdf_bytes)

    lines: list[str] = []
    tf_re = re.compile(rb"\s*/(F\d+)\s+[\d.]+\s+Tf\b")
    for _, body in sorted((oid, b) for oid, b in objs.items() if b"/Type /Page" in b and b"/Contents" in b):
        res_m = re.search(rb"/Resources\s+(\d+)\s+0\s+R", body)
        res_body = objs[int(res_m.group(1))] if res_m else body
        font_m = re.search(rb"/Font\s+(\d+)\s+0\s+R", res_body)
        font_body = objs[int(font_m.group(1))] if font_m else res_body
        cmaps: dict[str, dict[int, str]] = {}
        for fm_m in re.finditer(rb"/(F\d+)\s+(\d+)\s+0\s+R", font_body):
            tu_m = re.search(rb"/ToUnicode\s+(\d+)\s+0\s+R", objs[int(fm_m.group(2))])
            if tu_m:
                cmaps[fm_m.group(1).decode("ascii")] = _parse_tounicode_cmap(
                    extract_pdf_stream(objs, int(tu_m.group(1)))
                )
        cont_m = re.search(rb"/Contents\s+(\d+)\s+0\s+R", body)
        stream_bytes = extract_pdf_stream(objs, int(cont_m.group(1)))
        for bt in re.finditer(rb"\bBT\b(.*?)\bET\b", stream_bytes, re.S):
            block = bt.group(1)
            cur_font: str | None = None
            buf: list[str] = []
            pos = 0
            while pos < len(block):
                m_tf = tf_re.match(block, pos)
                if m_tf:
                    cur_font = m_tf.group(1).decode("ascii")
                    pos = m_tf.end()
                    continue
                if block[pos] == 40 and cur_font in cmaps:
                    raw_bs, pos = _read_pdf_literal(block, pos)
                    cmap = cmaps[cur_font]
                    if len(raw_bs) % 2 == 0:
                        for j in range(0, len(raw_bs), 2):
                            buf.append(cmap.get((raw_bs[j] << 8) | raw_bs[j + 1], "?"))
                    else:
                        for bv in raw_bs:
                            buf.append(cmap.get(bv, chr(bv)))
                    continue
                pos += 1
            if buf:
                lines.append("".join(buf))
    return lines


def test_lazy_matplotlib_import_and_clear_slicer_install_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. Fresh Python process with matplotlib blocked: ivn & ivn.report_pdf import cleanly,
    #    build_report_sections works, and generate_report_pdf raises ReportPDFError with Slicer tip.
    repo_root = Path(__file__).resolve().parents[1]
    case_json = tmp_path / "case_no_mpl.json"
    case_json.write_text(json.dumps(_make_approved_case(), ensure_ascii=False), encoding="utf-8")
    out_pdf = tmp_path / "should_not_exist.pdf"

    probe = """
import json, sys
from pathlib import Path

class _BlockMatplotlib:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "matplotlib" or fullname.startswith("matplotlib."):
            raise ModuleNotFoundError("Blocked matplotlib for test")
        return None

sys.meta_path.insert(0, _BlockMatplotlib())

import ivn
import ivn.report_pdf as rpdf

assert "matplotlib" not in sys.modules
case_data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sections = rpdf.build_report_sections(case_data, require_approved=True)
assert len(sections) >= 5
try:
    rpdf.generate_report_pdf(case_data, Path(sys.argv[2]), require_approved=True)
except rpdf.ReportPDFError as exc:
    msg = str(exc)
    assert "matplotlib" in msg
    assert 'slicer.util.pip_install("matplotlib")' in msg
    assert "pip install matplotlib" in msg
else:
    raise AssertionError("Expected ReportPDFError when matplotlib is missing")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe, str(case_json), str(out_pdf)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert not out_pdf.exists()

    # 2. In-process check blocking matplotlib in sys.modules during PDF generation.
    for mod_name in list(sys.modules):
        if mod_name == "matplotlib" or mod_name.startswith("matplotlib."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    with pytest.raises(ReportPDFError) as exc_info:
        generate_report_pdf(_make_approved_case(), out_pdf, require_approved=True)
    msg = str(exc_info.value)
    assert "matplotlib" in msg
    assert 'slicer.util.pip_install("matplotlib")' in msg
    assert not out_pdf.exists()


def test_long_option_codes_and_numbers_never_split_in_pdf(tmp_path: Path):
    case = _make_approved_case()
    option_codes = [
        "SYNTH-4.0x3.5__p0000__no",
        "SYNTH-4.0x11.5__p0012__sinus_lift_lateral",
        "SYNTH-3.5x8.5__p0003__gbr",
    ]
    case["options"] = [
        {
            "id": option_codes[0],
            "review_status": "approved",
            "approved": True,
            "plan": {
                "implant_kind": "standard",
                "diameter_mm": 4.0,
                "length_mm": 3.5,
                "platform_lps": [0.0, 0.0, -21.0],
                "axis_lps": [0.0, 0.0, -1.0],
                "graft_type": "none",
                "graft_volume_mm3": None,
                "catalog_ref": "SYNTH-4.0x3.5",
            },
            "metrics": {"bone_containment_ratio": 0.9875, "clearance_sinus_mm": 12.3456},
        },
        {
            "id": option_codes[1],
            "review_status": "approved",
            "approved": True,
            "plan": {
                "implant_kind": "standard",
                "diameter_mm": 4.0,
                "length_mm": 11.5,
                "platform_lps": [0.0, 0.0, -21.0],
                "axis_lps": [0.0, 0.0, -1.0],
                "graft_type": "sinus_lift_lateral",
                "graft_volume_mm3": 72.4,
                "catalog_ref": "SYNTH-4.0x11.5",
            },
            "metrics": {"bone_containment_ratio": 0.9625, "clearance_sinus_mm": 3.65},
        },
        {
            "id": option_codes[2],
            "review_status": "approved",
            "approved": True,
            "plan": {
                "implant_kind": "standard",
                "diameter_mm": 3.5,
                "length_mm": 8.5,
                "platform_lps": [0.0, 0.0, -21.0],
                "axis_lps": [0.0, 0.0, -1.0],
                "graft_type": "gbr",
                "graft_volume_mm3": 72.4,
                "catalog_ref": "SYNTH-3.5x8.5",
            },
            "metrics": {"bone_containment_ratio": 0.9912, "clearance_sinus_mm": 4.65},
        },
    ]
    case["decision"]["fronts"] = [option_codes[:2], [option_codes[2]]]
    case["decision"]["dominated_by"] = {
        option_codes[0]: [],
        option_codes[1]: [],
        option_codes[2]: [option_codes[0]],
    }
    case["decision"]["presented"] = list(option_codes)
    case["decision"]["selected_option_id"] = option_codes[0]
    case["cost"]["option_id"] = option_codes[0]
    case["implant"]["catalog_ref"] = "SYNTH-4.0x3.5"
    case["implant"]["diameter_mm"] = 4.0
    case["implant"]["length_mm"] = 3.5
    case["implant"]["apex_lps"] = [0.0, 0.0, -24.5]

    pdf_path = generate_report_pdf(
        case,
        tmp_path / "long_codes.pdf",
        require_approved=True,
        narrative_text=(
            "Phương án được chọn là SYNTH-4.0x3.5__p0000__no với khoảng cách 4.65 mm "
            "và thể tích ghép 72.4 mm3."
        ),
    )
    raw = _assert_valid_truetype_pdf(pdf_path)
    decoded_lines = _extract_pdf_text_lines(raw)
    assert decoded_lines

    for code in option_codes:
        assert any(code in ln for ln in decoded_lines), (
            f"Option code {code!r} was split or missing in PDF lines"
        )
    for split_fragment in ("SYNTH-4.0x3.", "5__p0000__no", "11.5__p0012"):
        assert not any(ln.strip() == split_fragment for ln in decoded_lines)
    assert not any(ln.rstrip().endswith("SYNTH-4.0x3.") for ln in decoded_lines)
    assert not any(ln.lstrip().startswith("5__p0000__no") for ln in decoded_lines)

    for expected_num in ("12.3456", "0.9875", "0.9625", "0.9912", "3.65", "72.4", "4.65", "18.000.000 VND"):
        assert any(expected_num in ln for ln in decoded_lines), (
            f"Numeric token {expected_num!r} missing or split in PDF lines"
        )


def test_extract_pdf_stream_preserves_trailing_0x0d_with_direct_and_indirect_length():
    # Adler-32 checksum ends with 0x0d ('\r'), so zlib.compress(payload) genuinely
    # ends with b"\r" on all platforms and zlib versions.
    payload = b"ImplantVN synthetic stream #799"
    assert (zlib.adler32(payload) & 0xFF) == 0x0D
    compressed = zlib.compress(payload)
    assert compressed.endswith(b"\r")

    for stream_eol in (b"\n", b"\r\n"):
        # Direct /Length N
        direct_pdf = (
            b"%PDF-1.4\n"
            b"1 0 obj\n"
            + f"<< /Filter /FlateDecode /Length {len(compressed)} >>\n".encode("ascii")
            + b"stream"
            + stream_eol
            + compressed
            + b"\nendstream\nendobj\n"
        )
        # Confirm the old non-greedy regex truncates the trailing 0x0d byte and fails.
        old_m = re.search(rb"stream\r?\n(.*?)\r?\nendstream", direct_pdf, re.S)
        assert old_m is not None
        assert len(old_m.group(1)) == len(compressed) - 1
        with pytest.raises(zlib.error):
            zlib.decompress(old_m.group(1))

        direct_objs = parse_pdf_objects(direct_pdf)
        assert extract_pdf_stream(direct_objs, 1) == payload

        # Indirect /Length 2 0 R (and non-zero generation /Length 2 1 R)
        for gen in (0, 1):
            indirect_pdf = (
                b"%PDF-1.4\n"
                b"1 0 obj\n"
                + f"<< /Filter /FlateDecode /Length 2 {gen} R >>\n".encode("ascii")
                + b"stream"
                + stream_eol
                + compressed
                + b"\nendstream\nendobj\n"
                + f"2 {gen} obj\n{len(compressed)}\nendobj\n".encode("ascii")
            )
            indirect_objs = parse_pdf_objects(indirect_pdf)
            assert extract_pdf_stream(indirect_objs, 1) == payload
