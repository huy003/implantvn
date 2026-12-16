"""F14 — Sinh báo cáo PDF tiếng Việt từ case JSON đã validate (A9-06).

Đặc tả an toàn & tương thích chéo nền tảng (Windows x64 / macOS / Linux, Python 3.9+):
- Chỉ dùng ``matplotlib`` (tùy chọn cho xuất PDF, lazy-import khi tạo PDF; trong 3D Slicer
  cài bằng ``slicer.util.pip_install("matplotlib")``) với backend ``Agg``
  và ``PdfPages`` (``pdf.fonttype = 42``) nhúng font TrueType ``DejaVu Sans`` đi kèm
  sẵn trong ``matplotlib/mpl-data/fonts/ttf/`` — không phụ thuộc font hệ thống Mac/Windows.
- Fail closed:
  1. Bắt buộc validate ``case_data`` qua ``ivn.schema_validate.validate_case`` (hoặc
     ``validate_case_file``); mọi sai lệch schema/PHI/HU/D1–D4/NaN đều raise ``ReportPDFError``.
  2. Khi ``require_approved=True``, từ chối nếu ``review_status != "approved"``.
  3. Mọi giá trị ``None`` (chưa đo / không có) luôn hiển thị ``"không đo được"``,
     không bao giờ thay bằng ``0`` hay ``0.0``.
  4. Mọi văn bản tường thuật (``narrative_text``) bắt buộc đi qua ``ivn.report_guard.guard``
     và kiểm tra chống tuyên bố HU/D1–D4 trước khi vào PDF.
  5. Quét giá trị PHI (email, SĐT VN/quốc tế, dãy 9–12 chữ số kiểu CCCD/CMND) đệ quy trên MỌI
     chuỗi của ``case_data`` (kể cả dict/list lồng nhau) + ``narrative_text``, TRƯỚC
     ``validate_case`` (để lỗi schema không echo PHI); ``render_sections_pdf`` (đường sản xuất
     Slicer) và bản pure-python quét lại ``sections`` + ``case_id`` trước khi ghi bất kỳ byte nào.
     Sau NFKC + bỏ ký tự Cf + chuẩn hóa gạch, token SHA-256/hex dài, UUID, OID, ngày ISO được mask
     (không bị chặn nhầm). Raise ``ReportPDFError`` (thông báo không lặp lại giá trị bị chặn).
     Đây là quét theo mẫu (best-effort), không thay thế việc bác sĩ rà soát và không phải khử
     định danh đầy đủ.

Biên tin cậy (trung thực):
- ``generate_report_pdf`` / ``generate_report_pdf_from_file`` là đường tài liệu/dev: tin vào
  ``case_data`` đã qua ``validate_case`` + quét PHI ở trên; KHÔNG tự chứng minh ca đã được
  bác sĩ duyệt (``require_approved`` chỉ kiểm cờ trong dữ liệu đầu vào).
- Bản sản xuất trong Slicer đi qua ``ReviewGraph`` (cổng duyệt ``ivn.review``/``ivn.decision``)
  rồi dựng mục và gọi ``render_sections_pdf``; hàm này chỉ vẽ các mục đã dựng.
- Chuỗi hash EKB (``ivn.knowledge``) là tamper-evidence bằng SHA-256 nối chuỗi: phát hiện
  sửa/xóa bản ghi sau khi ghi, KHÔNG phải HMAC hay chữ ký khóa, không xác thực người ghi và
  không chống kẻ có quyền ghi tệp dựng lại toàn bộ chuỗi.
- Thương hiệu hiển thị cho người dùng cuối là ``DIBIX Studio (DITHABI)``; định danh kỹ thuật
  (``ivn/``, ``IMPLANTVN_*``) giữ nguyên.
"""
from __future__ import annotations

import json
import math
import numbers
import os
import re
import tempfile
import textwrap
import unicodedata
import zlib
from collections.abc import Sequence as _AbcSequence
from pathlib import Path
from typing import Any, Mapping

from ivn.atomic_io import atomic_replace_with_retry
from ivn.bone_quality import (
    FIXED_INDICATORS,
    BoneQualityError,
    reject_quantitative_density,
)
from ivn.report_data import UNMEASURED_TEXT as _UNMEASURED, build_k14_sections
from ivn.report_guard import allowed_values as _allowed_case_values, guard as report_guard
from ivn.schema_validate import (
    SchemaValidationError,
    validate_case,
    validate_case_file,
)

UNMEASURED_TEXT = _UNMEASURED
REPORT_DISCLAIMER = "TÀI LIỆU HỖ TRỢ QUYẾT ĐỊNH NỘI BỘ — KHÔNG DÙNG ĐIỀU TRỊ THẬT"
AUGMENTATION_WATERMARK = "Thể tích hình học dự kiến; không phải dự đoán sinh học"
# Thương hiệu hiển thị cho người dùng cuối (khớp ImplantVNLib.branding.DEFAULT_BRAND);
# định danh kỹ thuật (``ivn/``, ``IMPLANTVN_*``) giữ nguyên.
BRAND_STUDIO_NAME = "DIBIX Studio"
BRAND_PUBLISHER_LABEL = "(DITHABI)"
REPORT_BANNER_TITLE = "HỒ SƠ CA DIBIX STUDIO — BÁO CÁO HỖ TRỢ QUYẾT ĐỊNH"


def _pdf_info_title(case_id: str) -> str:
    return f"Hồ sơ ca {BRAND_STUDIO_NAME} {BRAND_PUBLISHER_LABEL} — {case_id}"


SAFE_NARRATIVE_FALLBACK = (
    "Nội dung giải thích tự động đã được thay thế bằng văn bản mẫu an toàn "
    "do phát hiện số liệu hoặc thuật ngữ không khớp với hồ sơ ca đã xác thực."
)

# Kích thước trang A4 dọc (inch)
_PAGE_WIDTH_IN = 8.27
_PAGE_HEIGHT_IN = 11.69
_MARGIN_LEFT = 0.055
_MARGIN_RIGHT = 0.945
_CONTENT_WIDTH = _MARGIN_RIGHT - _MARGIN_LEFT
_TOP_START_Y = 0.915
_BOTTOM_LIMIT_Y = 0.075


class ReportPDFError(Exception):
    """Ngoại lệ fail-closed khi dữ liệu đầu vào hoặc quá trình xuất PDF không hợp lệ."""


def _import_matplotlib() -> tuple[Any, Any, Any, Any, Any]:
    """Lazy-import ``matplotlib`` (backend ``Agg``) chỉ khi thực sự xuất PDF."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import font_manager as fm
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle
    except ImportError as exc:
        raise ReportPDFError(
            "Thiếu thư viện 'matplotlib' nên không thể xuất báo cáo PDF. "
            "Các chức năng lõi (phân tích, lập kế hoạch, Decision Engine) vẫn chạy bình thường; "
            'để cài trong 3D Slicer hãy chạy: slicer.util.pip_install("matplotlib") '
            "(hoặc ngoài Slicer: pip install matplotlib)."
        ) from exc
    return matplotlib, fm, PdfPages, Figure, Rectangle


def _resolve_bundled_dejavu_fonts() -> tuple[Any, Any]:
    """Lấy cặp FontProperties (Regular, Bold) từ DejaVu Sans đi kèm matplotlib."""
    matplotlib_mod, fm, _, _, _ = _import_matplotlib()
    regular_path = Path(fm.findfont("DejaVu Sans"))
    if not regular_path.is_file() or "DejaVuSans" not in regular_path.name:
        bundled = Path(matplotlib_mod.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if not bundled.is_file():
            raise ReportPDFError("Không tìm thấy font DejaVuSans.ttf đi kèm matplotlib")
        regular_path = bundled

    bold_candidate = regular_path.with_name("DejaVuSans-Bold.ttf")
    if not bold_candidate.is_file():
        bold_candidate = Path(
            fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))
        )
    if not bold_candidate.is_file():
        bold_candidate = regular_path

    return (
        fm.FontProperties(fname=str(regular_path)),
        fm.FontProperties(fname=str(bold_candidate)),
    )


def _format_number(value: int | float, unit: str = "") -> str:
    if not math.isfinite(value):
        raise ReportPDFError(f"Giá trị số không hữu hạn không thể xuất PDF: {value!r}")
    if unit == "VND":
        num_int = int(round(value)) if isinstance(value, float) else value
        formatted = f"{num_int:,}".replace(",", ".")
        return f"{formatted} VND"
    if isinstance(value, int):
        num_str = str(value)
    elif value == int(value) and abs(value) < 1e12:
        num_str = f"{value:.1f}"
    else:
        num_str = f"{value:.6f}".rstrip("0").rstrip(".")
        if num_str in {"-0", ""}:
            num_str = "0.0"
    return f"{num_str} {unit}" if unit else num_str


def format_value(value: Any, unit: str = "") -> str:
    """Định dạng giá trị an toàn cho báo cáo; ``None`` luôn trả ``'không đo được'``."""
    if value is None:
        return UNMEASURED_TEXT
    if isinstance(value, bool):
        return "Có" if value else "Không"
    if isinstance(value, (int, float)):
        return _format_number(value, unit)
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return UNMEASURED_TEXT
        formatted_items = [format_value(item) for item in value]
        joined = ", ".join(formatted_items)
        return f"[{joined}] {unit}" if unit else f"[{joined}]"
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return UNMEASURED_TEXT
        return f"{cleaned} {unit}" if unit else cleaned
    return f"{value} {unit}" if unit else str(value)


def _build_header_section(case_data: dict[str, Any]) -> dict[str, Any]:
    approval = case_data.get("clinician_approval")
    if not isinstance(approval, dict):
        approval = {}
    qc = case_data.get("qc")
    if not isinstance(qc, dict):
        qc = {}

    items: list[dict[str, str]] = [
        {"label": "Mã hồ sơ (case_id)", "value": format_value(case_data.get("case_id"))},
        {"label": "Vị trí răng (FDI)", "value": format_value(case_data.get("site_fdi"))},
        {"label": "Hệ tọa độ chuẩn", "value": format_value(case_data.get("coordinate_frame"))},
        {"label": "Trạng thái duyệt hồ sơ", "value": format_value(case_data.get("review_status"))},
        {"label": "Loại dữ liệu", "value": format_value(case_data.get("data_kind"))},
        {"label": "Thời điểm tạo", "value": format_value(case_data.get("created_at"))},
        {"label": "Cập nhật lần cuối", "value": format_value(case_data.get("updated_at"))},
        {"label": "Mã báo cáo", "value": format_value(case_data.get("report_id"))},
        {"label": "Trạng thái phê duyệt bác sĩ", "value": format_value(approval.get("status"))},
        {"label": "Bác sĩ phê duyệt", "value": format_value(approval.get("approved_by"))},
        {"label": "Thời điểm phê duyệt", "value": format_value(approval.get("approved_at"))},
        {"label": "Ghi chú phê duyệt", "value": format_value(approval.get("note"))},
        {"label": "QC đầu vào (input_ok)", "value": format_value(qc.get("input_ok"))},
        {"label": "QC ghép ảnh (registration_ok)", "value": format_value(qc.get("registration_ok"))},
        {"label": "Sai số đăng ký (TRE)", "value": format_value(qc.get("registration_tre_mm"), "mm")},
        {
            "label": "Rà soát cấu trúc nguy cơ",
            "value": format_value(qc.get("risk_structures_reviewed")),
        },
    ]
    notes = [REPORT_DISCLAIMER]
    if case_data.get("review_status") != "approved":
        notes.append(
            "BẢN NHÁP — CHƯA DUYỆT LÂM SÀNG (chỉ phục vụ nghiên cứu, cần bác sĩ xác nhận trước khi sử dụng)."
        )
    return {
        "id": "header",
        "title": "1. Hồ sơ ca & Cảnh báo sử dụng",
        "notes": notes,
        "items": items,
        "tables": [],
    }


def _build_width_table(title: str, rows_raw: Any) -> dict[str, Any] | None:
    if not isinstance(rows_raw, list) or not rows_raw:
        return None
    rows: list[list[str]] = []
    for row in rows_raw:
        if not isinstance(row, dict):
            continue
        rows.append([
            format_value(row.get("depth_mm"), "mm"),
            format_value(row.get("axis_in_bone")),
            format_value(row.get("width_mm"), "mm"),
            format_value(row.get("required_mm"), "mm"),
            format_value(row.get("deficit_mm"), "mm"),
        ])
    if not rows:
        return None
    return {
        "title": title,
        "headers": ["Độ sâu", "Trục trong xương", "Bề rộng đo", "Yêu cầu", "Thiếu hụt"],
        "col_widths": [0.16, 0.20, 0.22, 0.20, 0.22],
        "rows": rows,
    }


def _build_measurements_section(case_data: dict[str, Any]) -> dict[str, Any]:
    items: list[dict[str, str]] = []
    tables: list[dict[str, Any]] = []

    raw_measurements = case_data.get("measurements")
    if isinstance(raw_measurements, list) and raw_measurements:
        m_rows: list[list[str]] = []
        for m in raw_measurements:
            if not isinstance(m, dict):
                continue
            m_type = str(m.get("type") or UNMEASURED_TEXT)
            m_id = m.get("id")
            label = f"{m_type} ({m_id})" if m_id else m_type
            has_deg = "value_deg" in m and (
                "value_mm" not in m or m.get("value_deg") is not None
            )
            if has_deg:
                val_str = format_value(m.get("value_deg"), m.get("unit") or "deg")
            else:
                val_str = format_value(m.get("value_mm"), m.get("unit") or "mm")
            m_rows.append([
                label,
                format_value(m.get("review_status")),
                val_str,
                format_value(m.get("value_after_budget_mm"), "mm"),
                format_value(m.get("discretization_mm"), "mm"),
                format_value(m.get("collision")),
            ])
        if m_rows:
            tables.append({
                "title": "Bảng số đo giải phẫu",
                "headers": [
                    "Phép đo",
                    "Trạng thái",
                    "Giá trị",
                    "Sau trừ sai số",
                    "Rời rạc hóa",
                    "Va chạm",
                ],
                "col_widths": [0.31, 0.14, 0.15, 0.16, 0.13, 0.11],
                "rows": m_rows,
            })
    else:
        items.append({"label": "Danh sách phép đo", "value": UNMEASURED_TEXT})

    wb_table = _build_width_table(
        "Mặt cắt bề rộng sống hàm trước ghép (width_before)",
        case_data.get("width_before"),
    )
    if wb_table is not None:
        tables.append(wb_table)
    else:
        items.append({"label": "Bề rộng sống hàm trước ghép", "value": UNMEASURED_TEXT})

    wa_table = _build_width_table(
        "Mặt cắt bề rộng sống hàm sau mục tiêu (width_after_target)",
        case_data.get("width_after_target"),
    )
    if wa_table is not None:
        tables.append(wa_table)
    else:
        items.append({"label": "Bề rộng sống hàm sau mục tiêu", "value": UNMEASURED_TEXT})

    return {
        "id": "measurements",
        "title": "2. Số đo giải phẫu & Bề rộng sống hàm",
        "notes": [],
        "items": items,
        "tables": tables,
    }


def _build_bone_quality_section(case_data: dict[str, Any]) -> dict[str, Any]:
    bq = case_data.get("bone_quality")
    if not isinstance(bq, dict):
        bq = {}
    indicators = bq.get("indicators")
    if not isinstance(indicators, dict):
        indicators = {}

    morph_text = (
        FIXED_INDICATORS["morphology_assessable"]
        if indicators.get("morphology_assessable") is True
        else "hình thái chưa đánh giá được"
    )
    items = [
        {"label": "Trạng thái đánh giá xương", "value": format_value(bq.get("review_status"))},
        {"label": "Chỉ báo cố định — Hình thái", "value": morph_text},
        {
            "label": "Chỉ báo cố định — Mật độ định lượng",
            "value": FIXED_INDICATORS["quantitative_density_status"],
        },
        {
            "label": "Chỉ báo cố định — Độ ổn định sơ khởi",
            "value": FIXED_INDICATORS["primary_stability_status"],
        },
        {"label": "Vỏ xương (cortical)", "value": format_value(bq.get("cortical"))},
        {"label": "Xương xốp / bè xương (trabecular)", "value": format_value(bq.get("trabecular"))},
        {"label": "Khuyết hổng xương (defect)", "value": format_value(bq.get("defect"))},
        {"label": "Ghi chú chuyên môn", "value": format_value(bq.get("note"))},
        {"label": "Người đánh giá", "value": format_value(bq.get("evaluated_by"))},
        {"label": "Thời điểm đánh giá", "value": format_value(bq.get("evaluated_at"))},
    ]
    return {
        "id": "bone_quality",
        "title": "3. Đánh giá chất lượng xương định tính",
        "notes": [
            "Chỉ đánh giá hình thái định tính; giá trị xám CBCT không quy đổi sang mật độ định lượng."
        ],
        "items": items,
        "tables": [],
    }


def _build_implant_augmentation_section(case_data: dict[str, Any]) -> dict[str, Any]:
    imp = case_data.get("implant")
    aug = case_data.get("augmentation")
    if not isinstance(aug, dict):
        aug = {}

    items: list[dict[str, str]] = []
    if not isinstance(imp, dict):
        items.extend([
            {"label": "Trạng thái kế hoạch implant", "value": UNMEASURED_TEXT},
            {"label": "Mã catalog implant", "value": UNMEASURED_TEXT},
            {"label": "Đường kính implant", "value": UNMEASURED_TEXT},
            {"label": "Chiều dài implant", "value": UNMEASURED_TEXT},
            {"label": "Loại ghép theo trụ", "value": UNMEASURED_TEXT},
            {"label": "Thể tích ghép (implant)", "value": UNMEASURED_TEXT},
        ])
    else:
        items.extend([
            {"label": "Trạng thái kế hoạch implant", "value": format_value(imp.get("review_status"))},
            {"label": "Mã catalog implant", "value": format_value(imp.get("catalog_ref"))},
            {"label": "Loại implant", "value": format_value(imp.get("implant_kind"))},
            {"label": "Đường kính implant", "value": format_value(imp.get("diameter_mm"), "mm")},
            {"label": "Chiều dài implant", "value": format_value(imp.get("length_mm"), "mm")},
            {"label": "Tọa độ platform (CBCT_LPS)", "value": format_value(imp.get("platform_lps"), "mm")},
            {"label": "Tọa độ chóp (CBCT_LPS)", "value": format_value(imp.get("apex_lps"), "mm")},
            {"label": "Vector trục (CBCT_LPS)", "value": format_value(imp.get("axis_lps"))},
            {"label": "Loại ghép theo trụ", "value": format_value(imp.get("graft_type"))},
            {"label": "Thể tích ghép (implant)", "value": format_value(imp.get("graft_volume_mm3"), "mm3")},
        ])

    items.extend([
        {"label": "Trạng thái ghép xương", "value": format_value(aug.get("review_status"))},
        {"label": "Chỉ định ghép xương", "value": format_value(aug.get("clinician_indicated"))},
        {"label": "Phương pháp ghép", "value": format_value(aug.get("type"))},
        {"label": "Phiên bản xương mục tiêu", "value": format_value(aug.get("target_bone_version"))},
        {
            "label": "Thể tích ghép dự kiến (mm3)",
            "value": format_value(aug.get("planned_volume_mm3"), "mm3"),
        },
        {
            "label": "Thể tích ghép dự kiến (cm3)",
            "value": format_value(aug.get("planned_volume_cm3"), "cm3"),
        },
        {
            "label": "Sai số rời rạc hóa thể tích",
            "value": format_value(aug.get("discretization_uncertainty_mm3"), "mm3"),
        },
        {"label": "Số voxel ghép dự kiến", "value": format_value(aug.get("voxel_count"))},
        {"label": "Thể tích mỗi voxel", "value": format_value(aug.get("voxel_volume_mm3"), "mm3")},
        {"label": "Ghi chú ghép xương", "value": format_value(aug.get("note"))},
    ])

    return {
        "id": "implant_augmentation",
        "title": "4. Kế hoạch Implant & Mô phỏng ghép xương",
        "notes": [AUGMENTATION_WATERMARK],
        "items": items,
        "tables": [],
    }


def _format_fronts(fronts: Any) -> str:
    if not isinstance(fronts, list) or not fronts:
        return UNMEASURED_TEXT
    parts: list[str] = []
    for idx, front in enumerate(fronts, start=1):
        if isinstance(front, list) and front:
            parts.append(f"Tầng {idx}: {', '.join(str(x) for x in front)}")
    return "; ".join(parts) if parts else UNMEASURED_TEXT


def _build_decision_cost_section(case_data: dict[str, Any]) -> dict[str, Any]:
    items: list[dict[str, str]] = []
    tables: list[dict[str, Any]] = []
    notes: list[str] = []

    dec = case_data.get("decision")
    if not isinstance(dec, dict):
        items.extend([
            {"label": "Trạng thái quyết định", "value": UNMEASURED_TEXT},
            {"label": "Phương án được chọn", "value": UNMEASURED_TEXT},
            {"label": "Người chọn phương án", "value": UNMEASURED_TEXT},
            {"label": "Tập Pareto (fronts)", "value": UNMEASURED_TEXT},
        ])
    else:
        presented = dec.get("presented")
        presented_str = (
            ", ".join(str(x) for x in presented)
            if isinstance(presented, list) and presented
            else UNMEASURED_TEXT
        )
        items.extend([
            {"label": "Trạng thái quyết định", "value": format_value(dec.get("review_status"))},
            {
                "label": "Engine / Cấu hình",
                "value": (
                    f"{format_value(dec.get('engine_version'))} / "
                    f"{format_value(dec.get('config_version'))}"
                ),
            },
            {"label": "Người duyệt cấu hình", "value": format_value(dec.get("config_approved_by"))},
            {"label": "Phương án được chọn", "value": format_value(dec.get("selected_option_id"))},
            {"label": "Người chọn phương án", "value": format_value(dec.get("selected_by"))},
            {"label": "Tập Pareto (fronts)", "value": _format_fronts(dec.get("fronts"))},
            {"label": "Danh sách phương án trình bày", "value": presented_str},
        ])

    options = case_data.get("options")
    if isinstance(options, list) and options:
        opt_rows: list[list[str]] = []
        for opt in options:
            if not isinstance(opt, dict):
                continue
            plan = opt.get("plan") if isinstance(opt.get("plan"), dict) else {}
            metrics = opt.get("metrics") if isinstance(opt.get("metrics"), dict) else {}
            implant_desc = (
                f"{format_value(plan.get('catalog_ref'))} "
                f"({format_value(plan.get('diameter_mm'), 'mm')} x "
                f"{format_value(plan.get('length_mm'), 'mm')})"
                if plan
                else UNMEASURED_TEXT
            )
            metric_parts = [
                f"{k}: {format_value(v)}"
                for k, v in sorted(metrics.items())
            ]
            metrics_desc = "; ".join(metric_parts) if metric_parts else UNMEASURED_TEXT
            opt_rows.append([
                format_value(opt.get("id")),
                format_value(opt.get("review_status")),
                format_value(opt.get("approved")),
                implant_desc,
                metrics_desc,
            ])
        if opt_rows:
            tables.append({
                "title": "Phương án điều trị",
                "headers": ["Mã PA", "Trạng thái", "Duyệt", "Implant", "Chỉ số"],
                "col_widths": [0.24, 0.12, 0.08, 0.24, 0.32],
                "rows": opt_rows,
            })

    cost = case_data.get("cost")
    if not isinstance(cost, dict):
        cost = {}
    items.extend([
        {"label": "Trạng thái chi phí", "value": format_value(cost.get("review_status"))},
        {"label": "Phiên bản bảng giá", "value": format_value(cost.get("catalog_version"))},
        {"label": "Phương án tính giá", "value": format_value(cost.get("option_id"))},
        {"label": "Tổng chi phí tất định", "value": format_value(cost.get("total_vnd"), "VND")},
        {
            "label": "Có hạng mục ước tính",
            "value": format_value(cost.get("has_uncertain_components")),
        },
        {"label": "Ngân sách tham chiếu", "value": format_value(cost.get("budget_vnd"), "VND")},
        {"label": "Trong ngân sách tham chiếu", "value": format_value(cost.get("within_budget"))},
    ])
    if cost.get("has_uncertain_components") is True:
        notes.append(
            "Chi phí bao gồm hạng mục ước tính theo thể tích dự kiến; "
            "ngân sách chỉ dùng để sắp xếp hiển thị."
        )

    comps = cost.get("components")
    if isinstance(comps, list) and comps:
        comp_rows: list[list[str]] = []
        for comp in comps:
            if not isinstance(comp, dict):
                continue
            comp_rows.append([
                format_value(comp.get("item")),
                format_value(comp.get("quantity")),
                format_value(comp.get("unit_price_vnd"), "VND"),
                format_value(comp.get("subtotal_vnd"), "VND"),
                "Ước tính" if comp.get("is_estimate") else "Cố định",
            ])
        if comp_rows:
            tables.append({
                "title": "Chi tiết hạng mục chi phí (VND)",
                "headers": ["Hạng mục", "SL", "Đơn giá", "Thành tiền", "Tính chất"],
                "col_widths": [0.34, 0.08, 0.21, 0.22, 0.15],
                "rows": comp_rows,
            })

    return {
        "id": "decision_cost",
        "title": "5. Phương án Pareto & Chi phí tất định (VND)",
        "notes": notes,
        "items": items,
        "tables": tables,
    }


_PREFIXED_NUM_RE = re.compile(
    r"(?:Ø|ø|\u2300|Φ|φ|[A-Za-zÀ-ỹ]+)(\d{1,3}(?:[.\s]\d{3})+|\d+(?:[.,]\d+)?)(?:mm³|mm3|mm|cm³|cm3|%|đ)?(?![0-9])"
)
_UNIT_EXPONENT_TOKENS = frozenset({"mm2", "mm3", "cm2", "cm3"})


def _allowed_case_strings(case_data: dict[str, Any]) -> list[str]:
    found: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, str):
            tok = unicodedata.normalize("NFC", obj).strip()
            if tok and any(ch.isdigit() for ch in tok):
                found.add(tok)
        elif isinstance(obj, dict):
            for val in obj.values():
                _walk(val)
        elif isinstance(obj, (list, tuple)):
            for val in obj:
                _walk(val)

    _walk(case_data)
    return sorted(found, key=len, reverse=True)


def _check_prefixed_numbers(text: str, case_data: dict[str, Any]) -> list[str]:
    """Catch fabricated clinical numbers glued after prefixes like ``Ø987.65.``, ``Ø987.65mm``, ``R99,``, ``FDI99.``."""
    cleaned = unicodedata.normalize("NFC", text)
    for known in _allowed_case_strings(case_data):
        if known in cleaned:
            cleaned = cleaned.replace(known, " ")
    allowed = _allowed_case_values(case_data)
    bad: list[str] = []
    for match in _PREFIXED_NUM_RE.finditer(cleaned):
        full = match.group(0)
        if full.lower() in _UNIT_EXPONENT_TOKENS:
            continue
        tok = match.group(1)
        try:
            if re.fullmatch(r"\d{1,3}(?:[.\s]\d{3})+", tok):
                val = float(re.sub(r"[.\s]", "", tok))
            else:
                val = float(tok.replace(",", "."))
        except ValueError:
            bad.append(full)
            continue
        if round(val, 2) not in allowed:
            bad.append(full)
    return bad


def _guard_narrative(narrative_text: str, case_data: dict[str, Any]) -> tuple[str, bool, list[str]]:
    safe_text, flagged = report_guard(narrative_text, case_data, fallback=SAFE_NARRATIVE_FALLBACK)
    if flagged:
        return safe_text, True, flagged
    prefixed_bad = _check_prefixed_numbers(safe_text, case_data)
    if prefixed_bad:
        return SAFE_NARRATIVE_FALLBACK, True, prefixed_bad
    try:
        reject_quantitative_density(safe_text)
    except BoneQualityError as exc:
        return SAFE_NARRATIVE_FALLBACK, True, [str(exc)]
    return safe_text, False, []


# --- Quét PHI theo giá trị (P2-1, AUDIT-V264) -----------------------------------------
# Email: local@domain.TLD; TLD chữ cái >= 2 và phần domain trước dấu chấm cuối phải có chữ cái
# (không chặn nhầm ``width@4.0mm`` / ``node@1.0.2``).
_PHI_EMAIL_RE = re.compile(r"[\w.+-]+@(?P<dom>(?:[\w-]+\.)+[A-Za-z]{2,})(?![\w-])")
# Token định danh kỹ thuật được MASK trước khi áp regex SĐT/CCCD (không phải PHI):
_PHI_MASK_RES = (
    # UUID RFC 4122
    re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"),
    # SHA-256 (64 hex), SHA-1/MD5/dài hơn: chuỗi hex >= 32 ký tự
    re.compile(r"(?<![0-9a-zA-Z])(?:0[xX])?[0-9a-fA-F]{32,}(?![0-9a-zA-Z])"),
    # SHA-256[:16] (real_plan.py:517) / short hash: 16..31 hex chứa chữ a-f (trừ nhãn CCCD ghép số)
    re.compile(
        r"(?<![0-9a-zA-Z])(?:0[xX])?"
        r"(?![Cc]{3}[Dd]\d{9,12}(?![0-9a-zA-Z]))"
        r"(?!\d{9,12}[Cc]{3}[Dd](?![0-9a-zA-Z]))"
        r"(?=[0-9a-fA-F]{16,31}(?![0-9a-zA-Z]))[0-9a-fA-F]*[a-fA-F][0-9a-fA-F]*"
    ),
    # OID/DICOM UID dạng 1.2.826.0.1.3680043... hoặc nhánh UUID 2.25.<int>
    re.compile(r"(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)"),
    re.compile(r"(?<![\w.])2\.25\.[1-9]\d{8,45}(?!\d)"),
    # Ngày ISO yyyy-mm-dd / yyyy/mm/dd và dd-mm-yyyy / dd.mm.yyyy / dd/mm/yyyy
    re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}[-./](?:0[1-9]|1[0-2])[-./](?:0[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(r"(?<![\d])\d{1,2}[-./]\d{1,2}[-./]\d{4}(?!\d)"),
)
_PHI_SEP_SPACE_DASH = r"(?:\s*-\s*|\s+)"
_PHI_SEP_NON_DOT = r"(?:\s*[-/]\s*|\s+)"
_PHI_SEP_GROUP = r"(?:\s*[-./]\s*|\s+)"
# SĐT liền khối: E.164 quốc tế (+CC..., 8..15 chữ số) hoặc VN (0xxxxxxxxx / 84xxxxxxxxx).
_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+[1-9]\d{7,14}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])(?:84|0)[1-9]\d{8,9}(?!\d)(?!\.\d)"),
)
# SĐT quốc tế có tách nhóm/ngoặc (+84 912 345 678, (+84)912 345678, (+1)415-555-2671,
# +84 912.345.678, +84/912/345/678, +1 (415) 555-2671, +84.912.345.678...);
# không cho dấu chấm ngay sau +CC ở nhánh có khoảng trắng để không chặn nhầm (+12.345 67.890).
_PHI_PHONE_INTL_RES = (
    re.compile(r"(?<![\d.])\+\d{1,3}(?:\.\d{2,9}){2,4}(?!\d)(?!\.\d)"),
    re.compile(
        r"(?<![\d.])"
        r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
        r"(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
        r"\d{1,12}"
        r"(?:" + _PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
        r"(?:\s*\.\s*\d{2,9}){0,3}"
        r"(?!\d)(?!\.\d)"
    ),
)
# SĐT nội địa có tách nhóm/ngoặc dính/dấu gạch chéo: 0912 345 678, 0912.345.678, 0912 345.678,
# 0912/345/678, (028) 3822-1234, (028)3822-1234, (091)234-5678, 0912-345678...
_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
# CMND 9 / CCCD 12 chữ số viết tách nhóm 3-3-3(-3).
_PHI_ID_GROUPED_RE = re.compile(r"(?<![\d.])\d{3}[\s-]\d{3}[\s-]\d{3}(?:[\s-]\d{3})?(?!\d)(?!\.\d)")
# Dãy 9–12 chữ số liên tiếp (CCCD/CMND); cho phép tiền/hậu tố chữ (CCCD0790..., 0790...a),
# loại số thập phân (``123456789.5``) và timestamp hợp lệ yyyymmddHH[MM].
_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,12}(?!\d)(?!\.\d)")
_PHI_DASH_TRANSLATION = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_PHI_MAX_DEPTH = 40


def _normalize_for_phi(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    return cleaned.translate(_PHI_DASH_TRANSLATION)


def _looks_like_compact_timestamp(run: str) -> bool:
    """yyyymmddHH (10), yyyymmddHHMM (12) hoặc yyyymmddHHMMSS (14) hợp lệ; CCCD bắt đầu 0xx không trùng."""
    if len(run) not in (10, 12, 14) or run[:2] not in ("19", "20"):
        return False
    month, day, hour = int(run[4:6]), int(run[6:8]), int(run[8:10])
    if not (1 <= month <= 12 and 1 <= day <= 31 and hour <= 23):
        return False
    if len(run) >= 12 and int(run[10:12]) > 59:
        return False
    if len(run) == 14 and int(run[12:14]) > 59:
        return False
    return True


def _phi_value_kind(text: str) -> str | None:
    """Trả nhãn loại PHI (không bao giờ trả lại chính giá trị) hoặc ``None``."""
    cleaned = _normalize_for_phi(text)
    # Email trước khi mask (local-part có thể là chuỗi hex).
    for m in _PHI_EMAIL_RE.finditer(cleaned):
        dom = m.group("dom")
        if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
            return "email"
    for rx in _PHI_MASK_RES:
        cleaned = rx.sub(" ", cleaned)
    if any(rx.search(cleaned) for rx in _PHI_PHONE_CONTIGUOUS_RES):
        return "số điện thoại"
    for rx in _PHI_PHONE_INTL_RES:
        for m in rx.finditer(cleaned):
            matched = m.group(0)
            digits = sum(ch.isdigit() for ch in matched)
            min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
            if min_digits <= digits <= 15:
                return "số điện thoại"
    for rx in _PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(cleaned):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return "số điện thoại"
    if _PHI_ID_GROUPED_RE.search(cleaned):
        return "số định danh 9–12 chữ số (CCCD/CMND)"
    for m in _PHI_ID_RUN_RE.finditer(cleaned):
        if not _looks_like_compact_timestamp(m.group(0)):
            return "số định danh 9–12 chữ số (CCCD/CMND)"
    return None


def _safe_phi_path_key(key: Any) -> str:
    """Khóa an toàn để đưa vào đường dẫn lỗi (khóa lạ/PHI -> ``?``)."""
    if isinstance(key, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,40}", key) and _phi_value_kind(key) is None:
        return key
    return "?"


def _non_str_section_leaf_phi_kind(obj: Any, path: str) -> str | None:
    """Quét PHI trên lá phi-``str`` tại cổng ``sections`` trực tiếp (AUDIT-V264R P2-2).

    Miễn trừ ``None``, ``bool`` và ``float`` số đo bình thường; kiểm số nguyên ``>= 9`` chữ số
    trông giống SĐT/CCCD, ``bytes``/``bytearray``/``memoryview`` (UTF-8) và object custom ``__str__``.
    """
    if obj is None or isinstance(obj, bool) or type(obj).__name__ == "bool_":
        return None
    if isinstance(obj, numbers.Integral):
        ival = int(obj)
        digits = str(abs(ival))
        if len(digits) < 9 or _looks_like_compact_timestamp(digits):
            return None
        kind = _phi_value_kind(str(ival)) or _phi_value_kind(digits)
        if kind is not None:
            return kind
        if len(digits) <= 15:
            return "số điện thoại"
        return "số định danh 9–12 chữ số (CCCD/CMND)"
    if isinstance(obj, numbers.Real):
        return None
    if isinstance(obj, (bytes, bytearray, memoryview)):
        decoded = bytes(obj).decode("utf-8", errors="replace")
        kind = _phi_value_kind(decoded)
        if kind is None and "\x00" in decoded:
            kind = _phi_value_kind(decoded.replace("\x00", ""))
        return kind
    try:
        rendered = str(obj)
    except Exception:
        raise ReportPDFError(
            f"Từ chối xuất báo cáo: {path} chứa đối tượng không thể chuỗi hóa an toàn để quét PHI."
        ) from None
    return _phi_value_kind(rendered)


def _coerce_pdf_text(value: Any, *, path: str = "sections") -> str:
    """Chuẩn hóa lá bất kỳ của ``sections``/``case_id`` sang ``str`` an toàn trước khi vẽ PDF."""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if value is None or isinstance(value, (bool, int, float, numbers.Number)):
        return str(value)
    try:
        rendered = str(value)
    except Exception:
        raise ReportPDFError(
            f"Từ chối xuất báo cáo: {path} chứa đối tượng không thể chuỗi hóa an toàn để vẽ PDF."
        ) from None
    kind = _phi_value_kind(rendered)
    if kind is not None:
        raise ReportPDFError(
            f"Từ chối xuất báo cáo: {path} chứa dữ liệu nghi là PHI ({kind}); "
            "giá trị đã bị chặn và không được in ra PDF."
        )
    return rendered


def _scan_phi_obj(
    obj: Any,
    path: str,
    depth: int = 0,
    *,
    scan_non_str_leaves: bool = False,
) -> None:
    """Quét đệ quy mọi chuỗi (giá trị và khóa) trong dict/list/tuple; raise ``ReportPDFError`` không echo."""
    if depth > _PHI_MAX_DEPTH:
        raise ReportPDFError(f"Từ chối xuất báo cáo: {path} lồng quá sâu để quét PHI an toàn.")
    if isinstance(obj, str):
        kind = _phi_value_kind(obj)
        if kind is not None:
            raise ReportPDFError(
                f"Từ chối xuất báo cáo: {path} chứa dữ liệu nghi là PHI ({kind}); "
                "giá trị đã bị chặn và không được in ra PDF."
            )
    elif isinstance(obj, Mapping):
        for key, val in obj.items():
            key_kind: str | None = None
            if isinstance(key, str):
                key_kind = _phi_value_kind(key)
            elif scan_non_str_leaves:
                key_kind = _non_str_section_leaf_phi_kind(key, f"{path}.?")
            if key_kind is not None:
                raise ReportPDFError(
                    f"Từ chối xuất báo cáo: khóa dưới {path} chứa dữ liệu nghi là PHI; "
                    "giá trị đã bị chặn và không được in ra PDF."
                )
            _scan_phi_obj(
                val,
                f"{path}.{_safe_phi_path_key(key)}",
                depth + 1,
                scan_non_str_leaves=scan_non_str_leaves,
            )
    elif isinstance(obj, (list, tuple, set, frozenset)) or (
        scan_non_str_leaves
        and isinstance(obj, _AbcSequence)
        and not isinstance(obj, (str, bytes, bytearray, memoryview))
    ):
        for idx, val in enumerate(obj):
            _scan_phi_obj(
                val,
                f"{path}[{idx}]",
                depth + 1,
                scan_non_str_leaves=scan_non_str_leaves,
            )
    elif scan_non_str_leaves:
        kind = _non_str_section_leaf_phi_kind(obj, path)
        if kind is not None:
            raise ReportPDFError(
                f"Từ chối xuất báo cáo: {path} chứa dữ liệu nghi là PHI ({kind}); "
                "giá trị đã bị chặn và không được in ra PDF."
            )


def _reject_phi_values(case_data: Any) -> None:
    """Fail closed nếu BẤT KỲ chuỗi nào trong ``case_data`` (lồng nhau) chứa email/SĐT/CCCD.

    Chạy TRƯỚC ``validate_case`` để thông báo lỗi schema không echo PHI. Thông báo lỗi chỉ nêu
    đường dẫn trường (khóa an toàn) + loại PHI, KHÔNG lặp lại giá trị bị chặn.
    """
    if case_data is not None and not isinstance(case_data, (int, float, bool)):
        _scan_phi_obj(case_data, "$")


def _reject_phi_in_sections(sections: Any, case_id: Any) -> None:
    """Cổng xuất PDF (kể cả Slicer ``render_sections_pdf``): quét ``sections`` + ``case_id``."""
    _scan_phi_obj(case_id, "case_id", scan_non_str_leaves=True)
    _scan_phi_obj(sections, "sections", scan_non_str_leaves=True)


def build_report_sections(
    case_data: dict[str, Any],
    *,
    require_approved: bool = False,
    narrative_text: str | None = None,
    drilling_sequence: Any = None,
    drill_protocol_blocked_reason: str | None = None,
    drill_protocol_status_code: str | None = None,
    include_drill_protocol: bool = False,
    knowledge_base_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Xác thực ``case_data`` và dựng các mục báo cáo tiếng Việt chuẩn hóa.

    Fail closed: ném ``ReportPDFError`` nếu ``case_data`` không hợp lệ hoặc
    ``require_approved=True`` khi ``review_status != "approved"``.
    """
    # Quét PHI TRƯỚC validate_case: lỗi schema có thể lặp nguyên văn giá trị (vd. case_id).
    _reject_phi_values(case_data)
    if isinstance(narrative_text, str):
        _scan_phi_obj(narrative_text, "narrative_text")
    if isinstance(drill_protocol_blocked_reason, str):
        _scan_phi_obj(drill_protocol_blocked_reason, "drill_protocol_blocked_reason")
    if isinstance(drill_protocol_status_code, str):
        _scan_phi_obj(drill_protocol_status_code, "drill_protocol_status_code")

    try:
        validate_case(case_data)
    except SchemaValidationError as exc:
        raise ReportPDFError(f"Hồ sơ ca không hợp lệ: {exc}") from exc

    if require_approved and case_data.get("review_status") != "approved":
        raise ReportPDFError(
            "Từ chối xuất báo cáo yêu cầu duyệt (require_approved=True) "
            f"khi review_status={case_data.get('review_status')!r}"
        )

    if narrative_text is not None and not isinstance(narrative_text, str):
        raise ReportPDFError("narrative_text phải là chuỗi hoặc None")

    want_drill = (
        drilling_sequence is not None
        or drill_protocol_blocked_reason is not None
        or drill_protocol_status_code is not None
        or include_drill_protocol
    )
    from ivn.guide import GuideError

    if want_drill:
        try:
            k14_sections = build_k14_sections(
                case_data,
                drilling_sequence=drilling_sequence,
                drill_protocol_blocked_reason=drill_protocol_blocked_reason,
                drill_protocol_status_code=drill_protocol_status_code,
                include_drill_protocol_section=True,
                knowledge_base_path=knowledge_base_path,
            )
        except GuideError as exc:
            raise ReportPDFError(f"Bảng trình tự khoan không hợp lệ: {exc}") from exc
    else:
        try:
            k14_sections = build_k14_sections(case_data, knowledge_base_path=knowledge_base_path)
        except GuideError as exc:
            raise ReportPDFError(f"Hồ sơ báo cáo không nhất quán: {exc}") from exc

    sections: list[dict[str, Any]] = [
        _build_header_section(case_data),
        _build_measurements_section(case_data),
        _build_bone_quality_section(case_data),
        _build_implant_augmentation_section(case_data),
        _build_decision_cost_section(case_data),
        *k14_sections,
    ]

    if narrative_text is not None and narrative_text.strip():
        safe_text, used_fallback, flagged = _guard_narrative(narrative_text, case_data)
        sections.append({
            "id": "narrative",
            "title": "6. Giải thích & Tóm tắt hỗ trợ tư vấn",
            "notes": [safe_text],
            "items": [],
            "tables": [],
            "fallback_used": used_fallback,
            "flagged_count": len(flagged),
        })

    _reject_phi_in_sections(sections, case_data.get("case_id", ""))
    return sections


def _wrap_preserving_tokens(text: str, width: int) -> list[str]:
    """Ngắt dòng theo khoảng trắng, không cắt đôi mã phương án hay token số."""
    return textwrap.wrap(
        text,
        width=max(1, width),
        break_long_words=False,
        break_on_hyphens=False,
    )


def _wrap_with_hard_limit(text: str, width: int, hard_max: int) -> list[str]:
    """Preserve normal tokens up to *hard_max*, splitting only unbroken runs that would overflow."""
    cap = max(1, hard_max)
    raw_lines = _wrap_preserving_tokens(text, width=min(max(1, width), cap))
    if not raw_lines:
        return []
    out: list[str] = []
    for line in raw_lines:
        if len(line) <= cap:
            out.append(line)
        else:
            for start in range(0, len(line), cap):
                out.append(line[start : start + cap])
    return out


def _char_em_width(ch: str) -> float:
    """Conservative DejaVu Sans em-width estimate per glyph to prevent inter-column bleed."""
    if ch == "W":
        return 1.02
    if ch == "m":
        return 1.00
    if ch in "M@%":
        return 0.92
    if ch in "wØø":
        return 0.85
    if ch in "iIl|.,:;!'` ":
        return 0.36
    if ch in "_-/":
        return 0.52
    if ch.isupper():
        return 0.76
    return 0.64


def _approx_em_width(line: str) -> float:
    return sum(_char_em_width(ch) for ch in line)


_ATOMIC_SEGMENT_RE = re.compile(
    r"\d{1,3}(?:\.\d{3})+|\d+(?:[.,]\d+)?|__|[/_:-]|[^\d/_:-]+"
)


def _split_token_by_em(token: str, max_em: float) -> list[str]:
    """Split an overlong unbroken token to fit *max_em* without ever splitting inside numeric literals."""
    cap = max(1.05, max_em)
    if _approx_em_width(token) <= cap:
        return [token]
    raw_atoms = _ATOMIC_SEGMENT_RE.findall(token) or [token]
    atoms: list[str] = []
    for atom in raw_atoms:
        if any(ch.isdigit() for ch in atom) or _approx_em_width(atom) <= cap:
            atoms.append(atom)
        else:
            # Break long non-numeric runs (e.g. 'W'*180) character-by-character within cap.
            cur_chars: list[str] = []
            cur_w = 0.0
            for ch in atom:
                cw = _char_em_width(ch)
                if cur_chars and cur_w + cw > cap:
                    atoms.append("".join(cur_chars))
                    cur_chars = [ch]
                    cur_w = cw
                else:
                    cur_chars.append(ch)
                    cur_w += cw
            if cur_chars:
                atoms.append("".join(cur_chars))

    parts: list[str] = []
    cur: list[str] = []
    cur_em = 0.0
    for atom in atoms:
        w = _approx_em_width(atom)
        if cur and cur_em + w > cap:
            parts.append("".join(cur))
            cur = [atom]
            cur_em = w
        else:
            cur.append(atom)
            cur_em += w
    if cur:
        parts.append("".join(cur))
    return parts


def _wrap_to_em_budget(text: Any, target_em: float, max_em: float) -> list[str]:
    """Wrap at whitespace up to *target_em*, splitting unbroken tokens only when exceeding *max_em*."""
    norm = unicodedata.normalize("NFC", _coerce_pdf_text(text)).strip()
    if not norm:
        return []
    soft_cap = max(1.05, min(target_em, max_em))
    hard_cap = max(1.05, max_em)
    out: list[str] = []
    space_em = _char_em_width(" ")
    for paragraph in norm.splitlines() or [norm]:
        words = paragraph.split()
        if not words:
            continue
        cur_words: list[str] = []
        cur_em = 0.0
        for word in words:
            pieces = _split_token_by_em(word, hard_cap)
            for piece in pieces:
                pem = _approx_em_width(piece)
                if not cur_words:
                    cur_words = [piece]
                    cur_em = pem
                elif cur_em + space_em + pem <= soft_cap:
                    cur_words.append(piece)
                    cur_em += space_em + pem
                else:
                    out.append(" ".join(cur_words))
                    cur_words = [piece]
                    cur_em = pem
        if cur_words:
            out.append(" ".join(cur_words))
    return out


def _rebalance_col_widths(col_widths: list[float], rows: list[list[str]]) -> list[float]:
    """Borrow width from a wide prose column (>= 0.45) when a narrow column holds long structured IDs."""
    widths = [float(w) for w in col_widths]
    if not widths or not rows:
        return widths
    wide_idx = max(range(len(widths)), key=lambda i: widths[i])
    if widths[wide_idx] < 0.45:
        return widths
    page_content_pt = _CONTENT_WIDTH * _PAGE_WIDTH_IN * 72.0
    for col_idx in range(len(widths)):
        if col_idx == wide_idx or widths[col_idx] >= 0.24:
            continue
        need_em = 0.0
        for row in rows:
            if col_idx >= len(row):
                continue
            for tok in str(row[col_idx]).split():
                if len(tok) <= 48 and any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
                    need_em = max(need_em, _approx_em_width(tok))
        if need_em <= 0.0:
            continue
        cur_cap_em = max(
            1.0,
            ((widths[col_idx] * _CONTENT_WIDTH - 0.010) * _PAGE_WIDTH_IN * 72.0 * 0.94) / 4.5,
        )
        if need_em <= cur_cap_em:
            continue
        needed_pt = (need_em * 4.5) / 0.94 + 0.010 * _PAGE_WIDTH_IN * 72.0
        target_frac = min(0.26, needed_pt / page_content_pt + 0.01)
        delta = max(0.0, target_frac - widths[col_idx])
        spare = max(0.0, widths[wide_idx] - 0.36)
        shift = min(delta, spare)
        if shift > 0.0:
            widths[col_idx] += shift
            widths[wide_idx] -= shift
    return widths


def _fit_line_fontsize(
    lines: list[str],
    avail_axes_width: float,
    base_fontsize: float,
    min_fontsize: float = 4.5,
) -> float:
    """Co nhẹ cỡ chữ khi một mã dài nguyên vẹn vượt quá bề rộng ô."""
    max_em = max((_approx_em_width(line) for line in lines), default=0.0)
    if max_em <= 0.0:
        return base_fontsize
    avail_pt = max(12.0, avail_axes_width * _PAGE_WIDTH_IN * 72.0)
    needed_pt = max_em * base_fontsize
    if needed_pt <= avail_pt:
        return base_fontsize
    return max(min_fontsize, round(base_fontsize * (avail_pt / needed_pt), 2))


class _PDFPageBuilder:
    """Bộ dàn trang A4 đơn giản, tự ngắt trang theo nội dung bằng matplotlib Figure."""

    def __init__(
        self,
        case_id: str,
        font_regular: Any,
        font_bold: Any,
        *,
        figure_cls: Any = None,
        rectangle_cls: Any = None,
    ) -> None:
        if figure_cls is None or rectangle_cls is None:
            _, _, _, default_fig, default_rect = _import_matplotlib()
            figure_cls = figure_cls or default_fig
            rectangle_cls = rectangle_cls or default_rect
        self.case_id = case_id
        self.font_regular = font_regular
        self.font_bold = font_bold
        self._figure_cls = figure_cls
        self._rectangle_cls = rectangle_cls
        self.figures: list[Any] = []
        self.ax: Any = None
        self.y = _TOP_START_Y
        self._new_page(is_first=True)

    def _new_page(self, *, is_first: bool = False) -> None:
        fig = self._figure_cls(figsize=(_PAGE_WIDTH_IN, _PAGE_HEIGHT_IN), dpi=150)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

        if is_first:
            banner = self._rectangle_cls(
                (_MARGIN_LEFT, 0.928),
                _CONTENT_WIDTH,
                0.044,
                facecolor="#1E293B",
                edgecolor="none",
            )
            ax.add_patch(banner)
            ax.text(
                _MARGIN_LEFT + 0.012,
                0.953,
                REPORT_BANNER_TITLE,
                fontproperties=self.font_bold,
                fontsize=10.5,
                color="#FFFFFF",
                va="center",
            )
            ax.text(
                _MARGIN_LEFT + 0.012,
                0.936,
                REPORT_DISCLAIMER,
                fontproperties=self.font_regular,
                fontsize=7.6,
                color="#FDE68A",
                va="center",
            )
            self.y = 0.912
        else:
            ax.text(
                _MARGIN_LEFT,
                0.955,
                f"{BRAND_STUDIO_NAME} | Hồ sơ ca: {self.case_id} | Không dùng điều trị thật",
                fontproperties=self.font_regular,
                fontsize=7.8,
                color="#475569",
                va="center",
            )
            ax.plot(
                [_MARGIN_LEFT, _MARGIN_RIGHT],
                [0.945, 0.945],
                color="#CBD5E1",
                linewidth=0.7,
            )
            self.y = 0.928

        self.figures.append(fig)
        self.ax = ax

    def _ensure_space(self, height: float) -> None:
        if self.y - height < _BOTTOM_LIMIT_Y:
            self._new_page(is_first=False)

    def draw_section_header(self, title: Any) -> None:
        title_str = unicodedata.normalize("NFC", _coerce_pdf_text(title))
        self._ensure_space(0.042)
        self.y -= 0.008
        box = self._rectangle_cls(
            (_MARGIN_LEFT, self.y - 0.024),
            _CONTENT_WIDTH,
            0.024,
            facecolor="#E2E8F0",
            edgecolor="#94A3B8",
            linewidth=0.6,
        )
        self.ax.add_patch(box)
        self.ax.text(
            _MARGIN_LEFT + 0.01,
            self.y - 0.012,
            title_str,
            fontproperties=self.font_bold,
            fontsize=9.2,
            color="#0F172A",
            va="center",
        )
        self.y -= 0.032

    def draw_note_box(self, text: Any) -> None:
        avail_pt = (_CONTENT_WIDTH - 0.020) * _PAGE_WIDTH_IN * 72.0
        wrapped = _wrap_to_em_budget(_coerce_pdf_text(text), target_em=avail_pt / 8.0, max_em=(avail_pt * 0.94) / 5.0) or [""]
        line_h = 0.0155
        box_h = len(wrapped) * line_h + 0.010
        self._ensure_space(box_h + 0.006)
        box = self._rectangle_cls(
            (_MARGIN_LEFT, self.y - box_h),
            _CONTENT_WIDTH,
            box_h,
            facecolor="#FEF3C7",
            edgecolor="#D97706",
            linewidth=0.6,
        )
        self.ax.add_patch(box)
        note_fontsize = _fit_line_fontsize(wrapped, _CONTENT_WIDTH - 0.020, 8.0, min_fontsize=5.0)
        cur_y = self.y - 0.012
        for line in wrapped:
            self.ax.text(
                _MARGIN_LEFT + 0.01,
                cur_y,
                line,
                fontproperties=self.font_regular,
                fontsize=note_fontsize,
                color="#78350F",
                va="center",
            )
            cur_y -= line_h
        self.y -= box_h + 0.008

    def draw_kv_item(self, label: Any, value: Any) -> None:
        label_str = unicodedata.normalize("NFC", _coerce_pdf_text(label))
        value_str = _coerce_pdf_text(value)
        avail_pt = (_CONTENT_WIDTH - 0.315) * _PAGE_WIDTH_IN * 72.0
        wrapped = _wrap_to_em_budget(value_str, target_em=avail_pt / 8.0, max_em=(avail_pt * 0.94) / 5.0) or [UNMEASURED_TEXT]
        line_h = 0.015
        needed = len(wrapped) * line_h + 0.003
        self._ensure_space(needed)
        self.ax.text(
            _MARGIN_LEFT + 0.008,
            self.y - 0.007,
            f"{label_str}:",
            fontproperties=self.font_bold,
            fontsize=8.0,
            color="#1E293B",
            va="center",
        )
        val_fontsize = _fit_line_fontsize(wrapped, _CONTENT_WIDTH - 0.315, 8.0, min_fontsize=5.0)
        cur_y = self.y - 0.007
        for line in wrapped:
            self.ax.text(
                _MARGIN_LEFT + 0.31,
                cur_y,
                line,
                fontproperties=self.font_regular,
                fontsize=val_fontsize,
                color="#0F172A",
                va="center",
            )
            cur_y -= line_h
        self.y -= needed

    def draw_table(self, table: dict[str, Any]) -> None:
        title = _coerce_pdf_text(table.get("title") or "")
        headers: list[str] = [_coerce_pdf_text(h) for h in table.get("headers", ())]
        rows: list[list[str]] = [[_coerce_pdf_text(c) for c in row] for row in table.get("rows", ())]
        col_widths: list[float] = _rebalance_col_widths(table["col_widths"], rows)

        title_lines = _wrap_with_hard_limit(title, width=90, hard_max=110) or [""]
        title_line_h = 0.015
        title_h = len(title_lines) * title_line_h + 0.004
        self._ensure_space(title_h + 0.042)
        title_fontsize = _fit_line_fontsize(title_lines, _CONTENT_WIDTH - 0.010, 8.3, min_fontsize=5.5)
        cur_y = self.y - 0.008
        for line in title_lines:
            self.ax.text(
                _MARGIN_LEFT + 0.005,
                cur_y,
                line,
                fontproperties=self.font_bold,
                fontsize=title_fontsize,
                color="#334155",
                va="center",
            )
            cur_y -= title_line_h
        self.y -= title_h

        self._draw_table_row(headers, col_widths, is_header=True)
        repeat_header = (headers, col_widths) if headers else None
        for idx, row in enumerate(rows):
            self._draw_table_row(
                row,
                col_widths,
                is_header=False,
                shaded=(idx % 2 == 1),
                repeat_header=repeat_header,
            )
        self.y -= 0.008

    def _draw_table_row(
        self,
        cells: list[str],
        col_widths: list[float],
        *,
        is_header: bool,
        shaded: bool = False,
        repeat_header: tuple[list[str], list[float]] | None = None,
    ) -> None:
        wrapped_cells: list[list[str]] = []
        max_lines = 1
        safety = 0.88 if is_header else 0.94
        for cell_text, frac in zip(cells, col_widths):
            w = _CONTENT_WIDTH * frac
            avail_pt = max(12.0, (w - 0.010) * _PAGE_WIDTH_IN * 72.0)
            target_em = (avail_pt * safety) / 7.3
            max_em = (avail_pt * safety) / 4.5
            lines = _wrap_to_em_budget(str(cell_text), target_em=target_em, max_em=max_em) or [""]
            wrapped_cells.append(lines)
            if len(lines) > max_lines:
                max_lines = len(lines)

        line_h = 0.0135
        row_h = max_lines * line_h + 0.008
        if self.y - (row_h + 0.002) < _BOTTOM_LIMIT_Y:
            self._new_page(is_first=False)
            if not is_header and repeat_header is not None:
                self._draw_table_row(repeat_header[0], repeat_header[1], is_header=True)

        bg_color = "#CBD5E1" if is_header else ("#F8FAFC" if shaded else "#FFFFFF")
        font_prop = self.font_bold if is_header else self.font_regular

        x = _MARGIN_LEFT
        for lines, frac in zip(wrapped_cells, col_widths):
            w = _CONTENT_WIDTH * frac
            rect = self._rectangle_cls(
                (x, self.y - row_h),
                w,
                row_h,
                facecolor=bg_color,
                edgecolor="#94A3B8",
                linewidth=0.5,
            )
            self.ax.add_patch(rect)
            cell_fontsize = _fit_line_fontsize(lines, w - 0.010, 7.3, min_fontsize=4.5)
            cur_y = self.y - 0.009
            for line in lines:
                self.ax.text(
                    x + 0.005,
                    cur_y,
                    line,
                    fontproperties=font_prop,
                    fontsize=cell_fontsize,
                    color="#0F172A",
                    va="center",
                )
                cur_y -= line_h
            x += w
        self.y -= row_h

    def finalize_footers(self) -> None:
        total = len(self.figures)
        for idx, fig in enumerate(self.figures, start=1):
            ax = fig.axes[0]
            ax.plot(
                [_MARGIN_LEFT, _MARGIN_RIGHT],
                [0.052, 0.052],
                color="#CBD5E1",
                linewidth=0.7,
            )
            ax.text(
                _MARGIN_LEFT,
                0.036,
                f"{BRAND_STUDIO_NAME} | {self.case_id} | Không dùng điều trị thật",
                fontproperties=self.font_regular,
                fontsize=7.5,
                color="#475569",
                va="center",
            )
            ax.text(
                _MARGIN_RIGHT,
                0.036,
                f"Trang {idx}/{total}",
                fontproperties=self.font_regular,
                fontsize=7.5,
                color="#475569",
                va="center",
                ha="right",
            )


# Standard 14 Symbol font code points for mathematical/clinical operators (visual + ToUnicode exact).
_SYMBOL_FONT_CODES: dict[str, int] = {
    "\u2264": 0xA3,  # ≤ lessequal
    "\u2265": 0xB3,  # ≥ greaterequal
    "\u2260": 0xB9,  # ≠ notequal
    "\u2248": 0xBB,  # ≈ approxequal
    "\u221e": 0xA5,  # ∞ infinity
    "\u2192": 0xAE,  # → arrowright
    "\u2190": 0xAC,  # ← arrowleft
    "\u00b5": 0x6D,  # µ mu
}

_WINANSI_CIRCUMFLEX_GLYPH: dict[str, str] = {
    "A": "Acircumflex",
    "E": "Ecircumflex",
    "O": "Ocircumflex",
    "a": "acircumflex",
    "e": "ecircumflex",
    "o": "ocircumflex",
}

_VIET_COMBINING_NAMES: dict[int, str] = {
    0x0300: "grave",
    0x0301: "acute",
    0x0302: "circumflex",
    0x0303: "tilde",
    0x0306: "breve",
    0x0309: "hook",
    0x031B: "horn",
    0x0323: "dot_below",
}


def _winansi_byte(ch: str) -> int | None:
    if len(ch) != 1:
        return None
    cp = ord(ch)
    if 0x20 <= cp <= 0x7E:
        return cp
    try:
        raw = ch.encode("cp1252")
    except UnicodeEncodeError:
        return None
    if len(raw) == 1 and raw[0] >= 0x80 and raw[0] not in (0x81, 0x8D, 0x8F, 0x90, 0x9D):
        return raw[0]
    return None


def _vietnamese_overlay_spec(ch: str) -> tuple[str, tuple[str, ...], bool] | None:
    """Return ``(ps_base_glyph_name, vector_marks, is_upper)`` for non-WinAnsi Vietnamese chars."""
    if ch == "\u0110":
        return ("D", ("bar",), True)
    if ch == "\u0111":
        return ("d", ("bar",), False)
    nfd = unicodedata.normalize("NFD", ch)
    if len(nfd) < 2:
        return None
    base = nfd[0]
    if base not in "AEIOUYaeiouy":
        return None
    marks: list[str] = []
    for comb in nfd[1:]:
        name = _VIET_COMBINING_NAMES.get(ord(comb))
        if name is None:
            return None
        marks.append(name)
    is_upper = base.isupper()
    if "circumflex" in marks and base in _WINANSI_CIRCUMFLEX_GLYPH:
        glyph = _WINANSI_CIRCUMFLEX_GLYPH[base]
        rem = tuple(m for m in marks if m != "circumflex")
        return (glyph, rem, is_upper)
    return (base, tuple(marks), is_upper)


def _normalize_fallback_text(text: Any) -> str:
    """Normalize to NFC, keep all WinAnsi/Symbol/Vietnamese chars intact, and escape unsupported codepoints."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", _coerce_pdf_text(text)):
        if ch in ("\t", "\r", "\n"):
            out.append(" ")
        elif _winansi_byte(ch) is not None or ch in _SYMBOL_FONT_CODES or _vietnamese_overlay_spec(ch) is not None:
            out.append(ch)
        else:
            out.append(f"[U+{ord(ch):04X}]")
    return "".join(out)


def _vector_diacritic_ops(
    cx: float,
    by: float,
    size: float,
    marks: tuple[str, ...],
    *,
    is_upper: bool,
    has_circumflex: bool,
) -> list[str]:
    """Emit crisp PDF vector strokes for Vietnamese diacritics on a 0.6*size Courier cell."""
    if not marks:
        return []
    lw = max(0.45, size * 0.075)
    top = by + (0.62 * size if is_upper else 0.48 * size)
    mid_x = cx + 0.30 * size
    stacked = has_circumflex or ("breve" in marks)
    ops: list[str] = [f"q {lw:.2f} w 1 J 1 j 0 0 0 RG 0 0 0 rg"]
    for mark in marks:
        if mark == "bar":
            if is_upper:
                ops.append(f"{cx + 0.04 * size:.2f} {by + 0.31 * size:.2f} m {cx + 0.34 * size:.2f} {by + 0.31 * size:.2f} l S")
            else:
                ops.append(f"{cx + 0.24 * size:.2f} {by + 0.50 * size:.2f} m {cx + 0.54 * size:.2f} {by + 0.50 * size:.2f} l S")
        elif mark == "horn":
            ops.append(
                f"{cx + 0.44 * size:.2f} {top - 0.06 * size:.2f} m "
                f"{cx + 0.56 * size:.2f} {top + 0.03 * size:.2f} l "
                f"{cx + 0.53 * size:.2f} {top + 0.12 * size:.2f} l "
                f"{cx + 0.47 * size:.2f} {top + 0.09 * size:.2f} l S"
            )
        elif mark == "breve":
            ops.append(
                f"{mid_x - 0.12 * size:.2f} {top + 0.14 * size:.2f} m "
                f"{mid_x:.2f} {top + 0.05 * size:.2f} l "
                f"{mid_x + 0.12 * size:.2f} {top + 0.14 * size:.2f} l S"
            )
        elif mark == "acute":
            y0 = top + (0.16 if stacked else 0.05) * size
            x0 = mid_x + (0.05 if stacked else -0.02) * size
            ops.append(f"{x0:.2f} {y0:.2f} m {x0 + 0.13 * size:.2f} {y0 + 0.13 * size:.2f} l S")
        elif mark == "grave":
            y0 = top + (0.16 if stacked else 0.05) * size
            x0 = mid_x - (0.05 if stacked else -0.02) * size
            ops.append(f"{x0 - 0.13 * size:.2f} {y0 + 0.13 * size:.2f} m {x0:.2f} {y0:.2f} l S")
        elif mark == "hook":
            dy = 0.12 * size if stacked else 0.0
            ops.append(
                f"{mid_x - 0.06 * size:.2f} {top + 0.21 * size + dy:.2f} m "
                f"{mid_x + 0.06 * size:.2f} {top + 0.23 * size + dy:.2f} l "
                f"{mid_x + 0.06 * size:.2f} {top + 0.14 * size + dy:.2f} l "
                f"{mid_x:.2f} {top + 0.09 * size + dy:.2f} l S"
            )
        elif mark == "tilde":
            dy = 0.11 * size if stacked else 0.0
            ops.append(
                f"{mid_x - 0.13 * size:.2f} {top + 0.11 * size + dy:.2f} m "
                f"{mid_x - 0.04 * size:.2f} {top + 0.18 * size + dy:.2f} l "
                f"{mid_x + 0.04 * size:.2f} {top + 0.10 * size + dy:.2f} l "
                f"{mid_x + 0.13 * size:.2f} {top + 0.17 * size + dy:.2f} l S"
            )
        elif mark == "dot_below":
            d = max(0.85, 0.10 * size)
            ops.append(f"{mid_x - 0.5 * d:.2f} {by - 0.17 * size:.2f} {d:.2f} {d:.2f} re f")
    ops.append("Q")
    return ops


def _utf16be_hex(ch: str) -> str:
    return ch.encode("utf-16-be").hex().upper()


def _build_tounicode_cmap_1byte(code_to_char: dict[int, str]) -> bytes:
    entries = sorted(code_to_char.items())
    parts = [
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /IVN-Fallback-UCS def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n"
        "<00> <FF>\n"
        "endcodespacerange\n"
    ]
    for start in range(0, len(entries), 100):
        chunk = entries[start : start + 100]
        parts.append(f"{len(chunk)} beginbfchar\n")
        for code, ch in chunk:
            parts.append(f"<{code:02X}> <{_utf16be_hex(ch)}>\n")
        parts.append("endbfchar\n")
    parts.append(
        "endcmap\n"
        "CMapName currentdict /CMap defineresource pop\n"
        "end\n"
        "end\n"
    )
    return "".join(parts).encode("ascii")


def _render_sections_pdf_pure_python(
    sections: list[dict[str, Any]],
    case_id: str,
    target: Path,
) -> Path:
    """Pure-Python PDF 1.4 fallback for draft reports when matplotlib & Qt are unavailable.

    Quét PHI ``sections`` + ``case_id`` trước khi dựng bất kỳ byte PDF nào (fail closed).

    Uses Standard-14 Courier (native WinAnsiEncoding for ASCII, ``Ø``, ``–``, ``×``, ``·``,
    and Latin-1 accents), Standard-14 Symbol (true ``≤``, ``≥``, ``≠`` glyphs), and crisp
    vector diacritic overlays for non-WinAnsi Vietnamese characters so visual rendering and
    ``/ToUnicode`` text extraction match strictly within A4 page bounds.
    """
    _reject_phi_in_sections(sections, case_id)
    case_id = _coerce_pdf_text(case_id, path="case_id")
    page_w = 595.28
    page_h = 841.89
    margin_x = 34.0
    usable_w = page_w - 2.0 * margin_x
    top_y = page_h - 42.0
    bottom_y = 46.0

    def _max_chars_for(size: float) -> int:
        return max(20, int(usable_w // (0.60 * size)) - 2)

    def _fit_lines(raw_text: str, size: float) -> list[str]:
        norm = _normalize_fallback_text(raw_text)
        cap = _max_chars_for(size)
        return _wrap_with_hard_limit(norm, width=cap, hard_max=cap) or [""]

    # Build paginated items; tables carry repeating header_lines across page breaks.
    pages: list[list[tuple[str, bool, float, float]]] = []
    cur_page: list[tuple[str, bool, float, float]] = []
    y = top_y

    def _emit_line(text: str, is_bold: bool, size: float) -> None:
        nonlocal cur_page, y
        step = size + 3.6 if text else size
        if y - step < bottom_y and cur_page:
            pages.append(cur_page)
            cur_page = []
            y = top_y
        if text:
            cur_page.append((text, is_bold, size, y))
        y -= step

    def _emit_table_row(row_lines: list[tuple[str, bool, float]], header_lines: list[tuple[str, bool, float]]) -> None:
        nonlocal cur_page, y
        needed = sum(s + 3.6 for _t, _b, s in row_lines)
        if y - needed < bottom_y and cur_page:
            pages.append(cur_page)
            cur_page = []
            y = top_y
            for h_text, h_bold, h_size in header_lines:
                _emit_line(h_text, h_bold, h_size)
        for r_text, r_bold, r_size in row_lines:
            _emit_line(r_text, r_bold, r_size)

    for text, is_bold, size in (
        (REPORT_BANNER_TITLE, True, 10.5),
        (REPORT_DISCLAIMER, False, 8.0),
        (f"Mã hồ sơ: {case_id}", True, 8.5),
    ):
        for ln in _fit_lines(text, size):
            _emit_line(ln, is_bold, size)
    _emit_line("", False, 6.0)

    for section in sections:
        for ln in _fit_lines(_coerce_pdf_text(section["title"]), 9.5):
            _emit_line(ln, True, 9.5)
        for note in section.get("notes", ()):
            for ln in _fit_lines(f"[!] {_coerce_pdf_text(note)}", 8.0):
                _emit_line(ln, False, 8.0)
        for item in section.get("items", ()):
            for ln in _fit_lines(
                f"{_coerce_pdf_text(item['label'])}: {_coerce_pdf_text(item['value'])}",
                8.0,
            ):
                _emit_line(ln, False, 8.0)
        for table in section.get("tables", ()):
            t_title = _coerce_pdf_text(table.get("title") or "")
            if t_title:
                for ln in _fit_lines(t_title, 8.0):
                    _emit_line(ln, True, 8.0)
            headers = [_coerce_pdf_text(h) for h in table.get("headers", ())]
            header_lines: list[tuple[str, bool, float]] = []
            if headers:
                for ln in _fit_lines(" | ".join(headers), 7.2):
                    header_lines.append((ln, True, 7.2))
                # Keep at least header + 1st row together if possible.
                hdr_h = sum(s + 3.6 for _t, _b, s in header_lines) + (7.2 + 3.6)
                if y - hdr_h < bottom_y and cur_page:
                    pages.append(cur_page)
                    cur_page = []
                    y = top_y
                for h_text, h_bold, h_size in header_lines:
                    _emit_line(h_text, h_bold, h_size)
            for row in table.get("rows", ()):
                row_lines = [(ln, False, 7.2) for ln in _fit_lines(" | ".join(_coerce_pdf_text(c) for c in row), 7.2)]
                _emit_table_row(row_lines, header_lines)
        _emit_line("", False, 5.0)

    if cur_page or not pages:
        pages.append(cur_page)

    total_pages = len(pages)
    for idx, page in enumerate(pages, start=1):
        footer = _fit_lines(
            f"{BRAND_STUDIO_NAME} | {case_id} | Không dùng điều trị thật | Trang {idx}/{total_pages}",
            7.5,
        )[0]
        page.append((footer, False, 7.5, 24.0))

    # Font bank 0 = native WinAnsiEncoding Courier (ASCII + Ø, –, ×, ·, À, Ô, ...).
    # Font banks >= 1 = Courier with /Differences for non-WinAnsi Vietnamese base glyphs + vector marks.
    # Symbol font ("SYM") = Standard-14 Symbol for ≤, ≥, ≠, ≈, ∞, →, ←, µ.
    winansi_cmap: dict[int, str] = {c: chr(c) for c in range(0x20, 0x7F)}
    symbol_cmap: dict[int, str] = {}
    viet_banks: list[dict[int, tuple[str, str]]] = []  # code -> (original_ch, ps_glyph_name)
    viet_map: dict[str, tuple[int, int, tuple[str, ...], bool, bool]] = {}  # ch -> (bank_idx, code, marks, upper, has_circ)
    next_viet_slot = 0x80

    def _register_char(ch: str) -> tuple[str, int, tuple[str, ...], bool, bool]:
        nonlocal next_viet_slot
        wb = _winansi_byte(ch)
        if wb is not None:
            winansi_cmap[wb] = ch
            return ("WIN", wb, (), False, False)
        sym = _SYMBOL_FONT_CODES.get(ch)
        if sym is not None:
            symbol_cmap[sym] = ch
            return ("SYM", sym, (), False, False)
        hit = viet_map.get(ch)
        if hit is not None:
            bidx, code, marks, is_upper, has_circ = hit
            return (f"V{bidx}", code, marks, is_upper, has_circ)
        spec = _vietnamese_overlay_spec(ch)
        assert spec is not None, f"Unexpected unnormalized fallback char: {ch!r}"
        ps_glyph, marks, is_upper = spec
        has_circ = ps_glyph.endswith("circumflex")
        if not viet_banks or next_viet_slot > 0xFD:
            viet_banks.append({})
            next_viet_slot = 0x80
        bidx = len(viet_banks) - 1
        code = next_viet_slot
        next_viet_slot += 1
        viet_banks[bidx][code] = (ch, ps_glyph)
        viet_map[ch] = (bidx, code, marks, is_upper, has_circ)
        return (f"V{bidx}", code, marks, is_upper, has_circ)

    for page in pages:
        for text, _bold, _size, _y in page:
            for ch in text:
                _register_char(ch)

    # Assemble PDF objects.
    objects: list[bytes] = []

    def _add_obj(payload: bytes) -> int:
        objects.append(payload)
        return len(objects)

    catalog_id = _add_obj(b"")  # 1
    pages_id = _add_obj(b"")  # 2
    title_hex = unicodedata.normalize("NFC", _pdf_info_title(case_id)).encode("utf-16-be").hex().upper()
    subject_hex = REPORT_DISCLAIMER.encode("utf-16-be").hex().upper()
    info_id = _add_obj(
        (
            f"<< /Title <FEFF{title_hex}> "
            f"/Creator ({BRAND_STUDIO_NAME} {BRAND_PUBLISHER_LABEL} ivn.report_pdf pure-python) "
            f"/Subject <FEFF{subject_hex}> >>"
        ).encode("ascii")
    )

    font_resources: dict[str, int] = {}
    font_key_map: dict[tuple[str, bool], str] = {}
    font_counter = 0

    def _add_tounicode(mapping: dict[int, str]) -> int:
        cmap_comp = zlib.compress(_build_tounicode_cmap_1byte(mapping))
        return _add_obj(
            f"<< /Filter /FlateDecode /Length {len(cmap_comp)} >>\nstream\n".encode("ascii")
            + cmap_comp
            + b"\nendstream"
        )

    # Bank 0: pure WinAnsi Courier regular & bold.
    win_tu_id = _add_tounicode(winansi_cmap)
    for is_bold, base_font in ((False, "Courier"), (True, "Courier-Bold")):
        font_counter += 1
        fn = f"F{font_counter}"
        fid = _add_obj(
            (
                f"<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} "
                f"/Encoding /WinAnsiEncoding /ToUnicode {win_tu_id} 0 R >>"
            ).encode("ascii")
        )
        font_resources[fn] = fid
        font_key_map[("WIN", is_bold)] = fn

    # Standard-14 Symbol font (only if used).
    if symbol_cmap:
        sym_tu_id = _add_tounicode(symbol_cmap)
        font_counter += 1
        fn = f"F{font_counter}"
        fid = _add_obj(
            f"<< /Type /Font /Subtype /Type1 /BaseFont /Symbol /ToUnicode {sym_tu_id} 0 R >>".encode("ascii")
        )
        font_resources[fn] = fid
        font_key_map[("SYM", False)] = fn
        font_key_map[("SYM", True)] = fn

    # Vietnamese overlay banks (Courier + WinAnsi base + /Differences for base glyph names).
    for bidx, entries in enumerate(viet_banks):
        tu_map = {code: orig_ch for code, (orig_ch, _glyph) in entries.items()}
        tu_id = _add_tounicode(tu_map)
        diffs = " ".join(f"/{entries[code][1]}" for code in sorted(entries))
        enc_id = _add_obj(
            f"<< /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [128 {diffs}] >>".encode("ascii")
        )
        for is_bold, base_font in ((False, "Courier"), (True, "Courier-Bold")):
            font_counter += 1
            fn = f"F{font_counter}"
            fid = _add_obj(
                (
                    f"<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} "
                    f"/Encoding {enc_id} 0 R /ToUnicode {tu_id} 0 R >>"
                ).encode("ascii")
            )
            font_resources[fn] = fid
            font_key_map[(f"V{bidx}", is_bold)] = fn

    font_dict_str = " ".join(f"/{fn} {oid} 0 R" for fn, oid in font_resources.items())
    page_ids: list[int] = []
    for page in pages:
        ops: list[str] = []
        for text, is_bold, size, pos_y in page:
            cell_w = 0.60 * size
            runs: list[tuple[str, float, list[int]]] = []
            diacritic_ops: list[str] = []
            cursor_x = margin_x
            for ch in text:
                kind, code, marks, is_upper, has_circ = _register_char(ch)
                fn = font_key_map[(kind, is_bold)]
                if kind == "SYM":
                    # Position Symbol glyph explicitly on the 0.60*size grid.
                    runs.append((fn, cursor_x, [code]))
                elif runs and runs[-1][0] == fn and kind != "SYM" and (
                    runs[-1][1] + len(runs[-1][2]) * cell_w - cursor_x
                ) ** 2 < 1e-6:
                    runs[-1][2].append(code)
                else:
                    runs.append((fn, cursor_x, [code]))
                if marks:
                    diacritic_ops.extend(
                        _vector_diacritic_ops(
                            cursor_x, pos_y, size, marks, is_upper=is_upper, has_circumflex=has_circ
                        )
                    )
                cursor_x += cell_w
            ops.append("BT")
            for fn, run_x, codes in runs:
                hex_str = "".join(f"{c:02X}" for c in codes)
                ops.append(f"1 0 0 1 {run_x:.2f} {pos_y:.2f} Tm /{fn} {size:.2f} Tf <{hex_str}> Tj")
            ops.append("ET")
            ops.extend(diacritic_ops)
        stream_raw = ("\n".join(ops) + "\n").encode("ascii")
        stream_comp = zlib.compress(stream_raw)
        content_id = _add_obj(
            f"<< /Filter /FlateDecode /Length {len(stream_comp)} >>\nstream\n".encode("ascii")
            + stream_comp
            + b"\nendstream"
        )
        page_id = _add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 {page_w:.2f} {page_h:.2f}] "
                f"/Resources << /Font << {font_dict_str} >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for oid, payload in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{oid} 0 obj\n".encode("ascii"))
        buf.extend(payload)
        buf.extend(b"\nendobj\n")
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R /Info {info_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )

    tmp_path: Path | None = None
    try:
        if target.exists() and target.is_dir():
            raise ReportPDFError("Đường dẫn đích là thư mục, không phải tệp PDF.")
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ivn_pdf_",
            suffix=".tmp.pdf",
            dir=str(target.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_bytes(bytes(buf))
        atomic_replace_with_retry(tmp_path, target)
    except Exception as exc:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        if isinstance(exc, ReportPDFError):
            raise
        raise ReportPDFError(_format_pdf_write_error(exc)) from exc
    return target


def _format_pdf_write_error(exc: BaseException) -> str:
    """Format a PDF write error without leaking any file or directory path."""
    parts = [type(exc).__name__]
    if isinstance(exc, OSError) and exc.errno is not None:
        parts.append(f"errno={exc.errno}")
    winerr = getattr(exc, "winerror", None)
    if isinstance(winerr, int):
        parts.append(f"winerror={winerr}")
    detail = ", ".join(parts)
    return (
        f"Không thể ghi báo cáo PDF ({detail}). "
        "Kiểm tra tệp không đang mở bởi ứng dụng khác và quyền ghi thư mục."
    )


def _parse_pdf_objects(pdf_bytes: bytes) -> dict[int, bytes]:
    return {
        int(m.group(1)): m.group(2)
        for m in re.finditer(rb"(\d+)\s+\d+\s+obj\b(.*?)\bendobj\b", pdf_bytes, re.S)
    }


def _extract_pdf_stream(objs: Mapping[int, bytes], oid: int) -> bytes:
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


def _parse_tounicode_cmap(cmap_bytes: bytes) -> tuple[int, dict[int, str]]:
    text = cmap_bytes.decode("latin1")
    code_bytes = 2
    cs_m = re.search(
        r"begincodespacerange\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*endcodespacerange",
        text,
        re.S,
    )
    if cs_m:
        code_bytes = max(1, len(cs_m.group(1)) // 2)
    mapping: dict[int, str] = {}

    def _decode_utf16_hex(hv: str) -> str:
        if len(hv) % 2 == 1:
            hv = "0" + hv
        raw = bytes.fromhex(hv)
        if len(raw) >= 2 and len(raw) % 2 == 0:
            return raw.decode("utf-16-be")
        return chr(int(hv, 16))

    for bm in re.finditer(r"beginbfrange\s*(.*?)\s*endbfrange", text, re.S):
        for line in bm.group(1).splitlines():
            m_arr = re.match(r"\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*\[(.*)\]\s*$", line)
            if m_arr:
                start = int(m_arr.group(1), 16)
                for off, hv in enumerate(re.findall(r"<([0-9a-fA-F]+)>", m_arr.group(3))):
                    mapping[start + off] = _decode_utf16_hex(hv)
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
            mapping[int(m_ch.group(1), 16)] = _decode_utf16_hex(m_ch.group(2))
    return code_bytes, mapping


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


def _decode_pdf_bytes(raw_bs: bytes, code_bytes: int, cmap: Mapping[int, str]) -> str:
    out: list[str] = []
    if code_bytes == 2 and len(raw_bs) % 2 == 0:
        for j in range(0, len(raw_bs), 2):
            out.append(cmap.get((raw_bs[j] << 8) | raw_bs[j + 1], "?"))
    else:
        for bv in raw_bs:
            out.append(cmap.get(bv, chr(bv)))
    return "".join(out)


def extract_pdf_text_lines(pdf_bytes: bytes) -> list[str]:
    """Deterministically extract UTF-8 text lines from matplotlib, Qt, or fallback PDFs."""
    objs = _parse_pdf_objects(pdf_bytes)
    lines: list[str] = []
    tf_re = re.compile(rb"\s*/(F\d+)\s+[\d.]+\s+Tf\b")
    for _, body in sorted(
        (oid, b) for oid, b in objs.items() if b"/Type /Page" in b and b"/Type /Pages" not in b and b"/Contents" in b
    ):
        res_m = re.search(rb"/Resources\s+(\d+)\s+0\s+R", body)
        res_body = objs[int(res_m.group(1))] if res_m else body
        font_m = re.search(rb"/Font\s+(\d+)\s+0\s+R", res_body)
        font_body = objs[int(font_m.group(1))] if font_m else res_body
        cmaps: dict[str, tuple[int, dict[int, str]]] = {}
        for fm_m in re.finditer(rb"/(F\d+)\s+(\d+)\s+0\s+R", font_body):
            font_obj = objs.get(int(fm_m.group(2)), b"")
            tu_m = re.search(rb"/ToUnicode\s+(\d+)\s+0\s+R", font_obj)
            if tu_m and int(tu_m.group(1)) in objs:
                cmaps[fm_m.group(1).decode("ascii")] = _parse_tounicode_cmap(
                    _extract_pdf_stream(objs, int(tu_m.group(1)))
                )
        content_ids: list[int] = []
        cont_arr = re.search(rb"/Contents\s*\[([^\]]+)\]", body)
        if cont_arr:
            content_ids = [int(m.group(1)) for m in re.finditer(rb"(\d+)\s+0\s+R", cont_arr.group(1))]
        else:
            cont_m = re.search(rb"/Contents\s+(\d+)\s+0\s+R", body)
            if cont_m:
                content_ids = [int(cont_m.group(1))]
        stream_bytes = b"\n".join(_extract_pdf_stream(objs, cid) for cid in content_ids if cid in objs)
        for bt in re.finditer(rb"\bBT\b(.*?)\bET\b", stream_bytes, re.S):
            block = bt.group(1)
            cur_font: str | None = None
            buf: list[str] = []
            pos = 0
            n = len(block)
            while pos < n:
                m_tf = tf_re.match(block, pos)
                if m_tf:
                    cur_font = m_tf.group(1).decode("ascii")
                    pos = m_tf.end()
                    continue
                if block[pos] == 40 and cur_font in cmaps:
                    raw_bs, pos = _read_pdf_literal(block, pos)
                    code_bytes, cmap = cmaps[cur_font]
                    buf.append(_decode_pdf_bytes(raw_bs, code_bytes, cmap))
                    continue
                if block[pos] == 60 and pos + 1 < n and block[pos + 1] != 60 and cur_font in cmaps:
                    end = block.find(b">", pos + 1)
                    if end != -1:
                        hex_str = re.sub(rb"\s+", b"", block[pos + 1 : end]).decode("ascii", errors="ignore")
                        if len(hex_str) % 2 == 1:
                            hex_str += "0"
                        try:
                            raw_bs = bytes.fromhex(hex_str)
                        except ValueError:
                            raw_bs = b""
                        code_bytes, cmap = cmaps[cur_font]
                        buf.append(_decode_pdf_bytes(raw_bs, code_bytes, cmap))
                        pos = end + 1
                        continue
                pos += 1
            if buf:
                # Qt 5.15 macOS CoreText subsets can map space glyph to U+0009 in ToUnicode.
                decoded = "".join(buf).replace("\t", " ")
                lines.append(decoded)
    return lines


def generate_report_pdf(
    case_data: dict[str, Any],
    out_path: str | Path,
    *,
    require_approved: bool = False,
    narrative_text: str | None = None,
    drilling_sequence: Any = None,
    drill_protocol_blocked_reason: str | None = None,
    drill_protocol_status_code: str | None = None,
    include_drill_protocol: bool = False,
    knowledge_base_path: str | Path | None = None,
) -> Path:
    """Sinh file báo cáo PDF tiếng Việt từ ``case_data`` đã validate.

    Ghi tệp nguyên tử (file tạm + ``os.replace``) với ``pdf.fonttype = 42`` và
    font ``DejaVu Sans`` nhúng trực tiếp từ ``matplotlib``.
    """
    sections = build_report_sections(
        case_data,
        require_approved=require_approved,
        narrative_text=narrative_text,
        drilling_sequence=drilling_sequence,
        drill_protocol_blocked_reason=drill_protocol_blocked_reason,
        drill_protocol_status_code=drill_protocol_status_code,
        include_drill_protocol=include_drill_protocol,
        knowledge_base_path=knowledge_base_path,
    )
    return render_sections_pdf(sections, str(case_data["case_id"]), out_path)


def render_sections_pdf(
    sections: list[dict[str, Any]],
    case_id: str,
    out_path: str | Path,
    *,
    allow_fallback: bool = False,
) -> Path:
    """Vẽ các mục đã dựng (id/title/notes/items/tables) ra PDF; dùng chung với báo cáo ca thật (A11-14)."""
    if not isinstance(out_path, (str, Path)) or not str(out_path).strip():
        raise ReportPDFError("Đường dẫn xuất PDF (out_path) không được rỗng")

    target = Path(out_path)
    if target.exists() and target.is_dir():
        raise ReportPDFError("Đường dẫn đích là thư mục, không phải tệp PDF.")

    # Cổng xuất sản xuất của Slicer: quét PHI trên sections + case_id (kể cả lá phi-str) trước khi tạo tệp tạm.
    _reject_phi_in_sections(sections, case_id)
    case_id = _coerce_pdf_text(case_id, path="case_id")
    try:
        matplotlib_mod, _fm, PdfPages, Figure, Rectangle = _import_matplotlib()
    except ReportPDFError:
        if allow_fallback:
            return _render_sections_pdf_pure_python(sections, case_id, target)
        raise

    font_regular, font_bold = _resolve_bundled_dejavu_fonts()
    builder = _PDFPageBuilder(
        case_id=case_id,
        font_regular=font_regular,
        font_bold=font_bold,
        figure_cls=Figure,
        rectangle_cls=Rectangle,
    )

    for section in sections:
        builder.draw_section_header(_coerce_pdf_text(section["title"]))
        for note in section.get("notes", ()):
            builder.draw_note_box(_coerce_pdf_text(note))
        for item in section.get("items", ()):
            builder.draw_kv_item(_coerce_pdf_text(item["label"]), _coerce_pdf_text(item["value"]))
        for table in section.get("tables", ()):
            builder.draw_table(table)

    builder.finalize_footers()

    tmp_path: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ivn_pdf_",
            suffix=".tmp.pdf",
            dir=str(target.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        rc_overrides = {
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.sans-serif": ["DejaVu Sans"],
        }
        with matplotlib_mod.rc_context(rc_overrides):
            with PdfPages(str(tmp_path)) as pdf:
                for fig in builder.figures:
                    pdf.savefig(fig)
                info = pdf.infodict()
                info["Title"] = _pdf_info_title(case_id)
                info["Creator"] = f"{BRAND_STUDIO_NAME} {BRAND_PUBLISHER_LABEL} (ivn.report_pdf)"
                info["Subject"] = REPORT_DISCLAIMER
        atomic_replace_with_retry(tmp_path, target)
    except Exception as exc:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        if isinstance(exc, ReportPDFError):
            raise
        raise ReportPDFError(_format_pdf_write_error(exc)) from exc
    finally:
        for fig in builder.figures:
            fig.clear()

    return target


def _discover_case_kb_path(case_json_path: str | Path, case_data: dict[str, Any]) -> Path | None:
    """Locate ``<case_dir>/plan/ekb.jsonl`` strictly inside the matching ``IVN-...`` case directory."""
    case_id = case_data.get("case_id")
    if not isinstance(case_id, str) or not case_id.strip():
        return None
    try:
        resolved = Path(case_json_path).resolve()
    except OSError:
        return None
    from ivn.knowledge.store import KnowledgeBase, KnowledgeError

    for cand_dir in (resolved.parent, resolved.parent.parent):
        if cand_dir.name != case_id:
            continue
        try:
            kb = KnowledgeBase.for_case(cand_dir)
        except KnowledgeError:
            continue
        if kb.path.is_file() and not kb.path.is_symlink():
            return kb.path
    return None


def generate_report_pdf_from_file(
    case_json_path: str | Path,
    out_path: str | Path,
    *,
    require_approved: bool = False,
    narrative_text: str | None = None,
    drilling_sequence: Any = None,
    drill_protocol_blocked_reason: str | None = None,
    drill_protocol_status_code: str | None = None,
    include_drill_protocol: bool = False,
    knowledge_base_path: str | Path | None = None,
) -> Path:
    """Đọc ``case.json`` UTF-8 qua ``validate_case_file`` và xuất báo cáo PDF."""
    try:
        raw_obj = json.loads(Path(case_json_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw_obj = None  # để validate_case_file báo lỗi đọc/parse chuẩn
    _reject_phi_values(raw_obj)  # trước validate: lỗi schema không được echo PHI
    try:
        case_data = validate_case_file(case_json_path)
    except SchemaValidationError as exc:
        raise ReportPDFError(f"Không đọc/xác thực được file case JSON: {exc}") from exc
    resolved_kb = (
        knowledge_base_path
        if knowledge_base_path is not None
        else _discover_case_kb_path(case_json_path, case_data)
    )
    return generate_report_pdf(
        case_data,
        out_path,
        require_approved=require_approved,
        narrative_text=narrative_text,
        drilling_sequence=drilling_sequence,
        drill_protocol_blocked_reason=drill_protocol_blocked_reason,
        drill_protocol_status_code=drill_protocol_status_code,
        include_drill_protocol=include_drill_protocol,
        knowledge_base_path=resolved_kb,
    )


__all__ = [
    "AUGMENTATION_WATERMARK",
    "REPORT_DISCLAIMER",
    "SAFE_NARRATIVE_FALLBACK",
    "UNMEASURED_TEXT",
    "ReportPDFError",
    "build_report_sections",
    "extract_pdf_text_lines",
    "format_value",
    "generate_report_pdf",
    "generate_report_pdf_from_file",
    "render_sections_pdf",
]
