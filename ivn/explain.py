"""F14 — Sinh lời giải thích tiếng Việt từ case JSON, kiểm soát chặt qua ``ivn.report_guard`` (A9-07).

Nguyên tắc an toàn lâm sàng và fail-closed:
- Luôn xác thực ``case_data`` bằng ``ivn.schema_validate.validate_case`` TRƯỚC KHI dựng prompt
  hoặc gọi bất kỳ mô hình ngôn ngữ (LLM) nào (chặn schema lỗi, khóa PHI, khóa HU/D1–D4, ``NaN``).
- Chặn sinh giải thích cho đối tượng ``"patient"`` khi ``review_status != "approved"``
  (khi ``require_approved_for_patient=True``).
- Mọi đầu ra từ LLM bắt buộc đi qua ``ivn.bone_quality.reject_quantitative_density``,
  bộ kiểm số bổ sung (chống false-pass với ``%``, FDI sai, đơn vị ngoài schema, ``null -> 0``),
  và ``ivn.report_guard.check_text`` + ``ivn.report_guard.guard``.
- Hậu điều kiện bất biến: ``ivn.report_guard.check_text(result.text, case_data) == []`` cho MỌI
  ``ExplanationResult`` trả về. Khi đầu ra LLM có lỗi, rỗng, bịa số hoặc chứa tuyên bố HU/D1–D4,
  hệ thống tự động chuyển về văn mẫu tiếng Việt tất định an toàn.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ivn.bone_quality import BoneQualityError, reject_quantitative_density
from ivn.report_guard import (
    ReportGuardError,
    allowed_values,
    check_narrative_approval_claims,
    check_narrative_phi,
    check_text,
    guard,
)
from ivn.schema_validate import SchemaValidationError, validate_case

VALID_AUDIENCES: frozenset[str] = frozenset({"clinician", "patient"})

_REVIEW_STATUS_VI: dict[str, str] = {
    "not_started": "chưa bắt đầu",
    "unmeasured": "chưa đo",
    "pending": "chờ xử lý",
    "failed": "không thực hiện được",
    "unavailable": "không có dữ liệu",
    "draft_ai": "bản nháp AI (chưa duyệt)",
    "edited_by_clinician": "bác sĩ đã hiệu chỉnh (chưa duyệt)",
    "under_review": "đang rà soát",
    "approved": "đã được bác sĩ duyệt",
    "rejected": "đã từ chối",
    "superseded": "đã bị thay thế bởi phiên bản mới",
}

_MEASUREMENT_TYPE_VI: dict[str, str] = {
    "clearance_mandibular_canal": "khoảng cách tới ống thần kinh hàm dưới",
    "clearance_canal": "khoảng cách tới ống thần kinh",
    "clearance_sinus": "khoảng cách tới đáy xoang hàm",
    "clearance_maxillary_sinus": "khoảng cách tới đáy xoang hàm",
    "clearance_adjacent_root": "khoảng cách tới chân răng kế cận",
    "ridge_width": "bề rộng sống hàm",
    "rbh": "chiều cao xương còn lại dưới xoang",
    "residual_bone_height": "chiều cao xương còn lại",
    "bone_height": "chiều cao xương",
    "buccal_wall": "bề dày thành xương ngoài",
    "lingual_wall": "bề dày thành xương trong",
    "palatal_wall": "bề dày thành xương khẩu cái",
    "angulation": "góc lệch trục",
    "implant_angulation": "góc lệch trục implant",
}

_AUGMENTATION_TYPE_VI: dict[str, str] = {
    "none": "không ghép xương",
    "gbr": "ghép xương có hướng dẫn (GBR)",
    "sinus_lift_crestal": "nâng xoang kín qua mào xương",
    "sinus_lift_lateral": "nâng xoang hở cửa sổ bên",
    "ridge_split": "nong tách sống hàm",
    "block_graft": "ghép xương khối",
    "other": "tăng thể tích xương",
}

_CORTICAL_VI: dict[str, str] = {
    "thick": "dày",
    "moderate": "trung bình",
    "thin": "mỏng",
    "not_assessable": "không đánh giá được",
}

_TRABECULAR_VI: dict[str, str] = {
    "dense_visual": "đặc theo quan sát hình ảnh",
    "moderate_visual": "trung bình theo quan sát hình ảnh",
    "sparse_visual": "thưa theo quan sát hình ảnh",
    "not_assessable": "không đánh giá được",
}

_DEFECT_VI: dict[str, str] = {
    "none_observed": "không ghi nhận khuyết hổng",
    "buccal_concavity": "lõm mặt ngoài",
    "crestal_narrowing": "hẹp mào xương",
    "fenestration_suspected": "nghi ngờ cửa sổ xương",
    "dehiscence_suspected": "nghi ngờ tiêu khuyết mào xương",
    "other_qualitative": "đặc điểm hình thái khác",
}

_IMPLANT_KIND_VI: dict[str, str] = {
    "standard": "tiêu chuẩn",
    "short": "ngắn",
    "narrow": "đường kính hẹp",
    "wide": "đường kính rộng",
    "zygomatic": "xương gò má",
}

# Các mẫu kiểm bổ sung chống false-pass của ivn.report_guard (không sửa report_guard.py).
_PERCENT_RE = re.compile(
    r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(?:%|phần\s+trăm\b)",
    re.IGNORECASE,
)
_UNSUPPORTED_UNIT_RE = re.compile(
    r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*"
    r"(?:cm(?![³3\w])|ml\b|cc\b|N\s*[·.]?\s*cm\b|USD\b"
    r"|triệu\b|tỷ\b|nghìn\b|ngàn\b|tháng\b|tuần\b|năm\b|ngày\b)",
    re.IGNORECASE,
)
_ANGLE_RE = re.compile(
    r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(?:deg\b|°|độ\b)",
    re.IGNORECASE,
)
_FDI_R_RE = re.compile(
    r"(?<![A-Za-z0-9_-])[Rr]([1-4][1-8])(?![A-Za-z0-9_-])"
)
_FDI_WORD_RE = re.compile(
    r"\brăng\s+(?:số\s+)?([1-4][1-8])\b",
    re.IGNORECASE,
)
_ZERO_WITH_UNIT_RE = re.compile(
    r"(?<![\w.,])(?<!\d\s)0+(?:[.,]0+)?\s*(mm³|mm3|mm|cm³|cm3|deg\b|°|độ\b|VND\b|đ\b)",
    re.IGNORECASE,
)
_DEPTH_CTX_RE = re.compile(
    r"(?:độ\s+sâu|mào\s+xương|mức\s+độ\s+sâu)\s*(?:[:=]|là|bằng)?\s*$",
    re.IGNORECASE,
)
_DEFICIT_CTX_RE = re.compile(
    r"(?:thiếu\s+hụt|thiếu\s+xương|thiếu|chênh\s+lệch)\s*(?:[:=]|là|bằng)?\s*$",
    re.IGNORECASE,
)
_NEGATIVE_NUM_RE = re.compile(
    r"(?<![\w.])(-\d+(?:[.,]\d+)?)\s*(mm³|mm3|mm|cm³|cm3|deg\b|°|VND\b|đ\b)?",
    re.IGNORECASE,
)


class ExplainError(Exception):
    """Ngoại lệ fail-closed khi dữ liệu ca, đối tượng đọc hoặc cấu hình giải thích không hợp lệ."""


@dataclass(frozen=True)
class ExplanationResult:
    """Kết quả giải thích tiếng Việt đã kiểm soát chặt qua ``ivn.report_guard``."""

    text: str
    audience: str
    used_fallback: bool
    unverified_numbers: tuple[str, ...]
    provider_name: str
    validated_case_id: str


def _validate_audience(audience: object) -> str:
    if not isinstance(audience, str) or audience not in VALID_AUDIENCES:
        raise ExplainError(
            f"audience không hợp lệ: {audience!r} (chỉ chấp nhận 'clinician' hoặc 'patient')"
        )
    return audience


def _validate_case_or_raise(case_data: object) -> dict[str, Any]:
    if not isinstance(case_data, dict):
        raise ExplainError(
            f"case_data phải là dict hợp lệ theo schema ImplantVN, nhận {type(case_data).__name__}"
        )
    try:
        validate_case(case_data)
    except SchemaValidationError as exc:
        raise ExplainError(f"case_data không hợp lệ theo schema ImplantVN: {exc}") from exc
    try:
        allowed_values(case_data)
    except (ReportGuardError, OverflowError) as exc:
        raise ExplainError(
            "case_data chứa giá trị số vượt giới hạn biểu diễn số thực hữu hạn (float64)"
        ) from exc
    return case_data


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(float(value))
        except OverflowError:
            return False
    return False


def _is_zero_number(value: object) -> bool:
    return _is_finite_number(value) and float(value) == 0.0  # type: ignore[arg-type]


def _fmt_number(value: object, allowed: set[float]) -> str | None:
    """Định dạng số thực/nguyên tới tối đa 2 chữ số thập phân sao cho ``report_guard`` đọc khớp 100%."""
    if not _is_finite_number(value):
        return None
    fval = float(value)  # type: ignore[arg-type]
    rounded = round(fval, 2)
    if rounded == 0.0:
        # Không làm tròn số dương rất nhỏ (vd 0.001 cm³) thành "0" gây hiểu nhầm.
        if fval != 0.0:
            return None
        return "0" if 0.0 in allowed else None
    if rounded < 0.0:
        # report_guard._NUM bỏ dấu '-' khi trích token; chỉ in số âm nếu |rounded| có trong allowed.
        if round(abs(rounded), 2) not in allowed:
            return None
    if rounded not in allowed:
        return None
    if rounded.is_integer():
        return str(int(rounded))
    formatted = f"{rounded:.2f}".rstrip("0").rstrip(".")
    return formatted


def _fmt_vnd(value: object, allowed: set[float]) -> str | None:
    """Định dạng số tiền VND nguyên dương với dấu chấm hàng nghìn (khớp ``report_guard._norm``)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    try:
        fval = float(value)
    except OverflowError:
        return None
    if not math.isfinite(fval) or round(fval, 2) not in allowed:
        return None
    return f"{value:,}".replace(",", ".") + " VND"


def _is_safe_text_fragment(fragment: object, case_data: dict[str, Any]) -> bool:
    """Kiểm tra một đoạn chuỗi từ case JSON có an toàn khi nhúng vào văn mẫu hay không."""
    if type(fragment) is not str or not fragment.strip():
        return False
    if check_text(fragment, case_data):
        return False
    try:
        reject_quantitative_density(fragment)
    except BoneQualityError:
        return False
    if _extra_numeric_violations(fragment, case_data):
        return False
    return True


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _collect_zero_flags(case_data: dict[str, Any]) -> dict[str, bool]:
    """Phân tách các giá trị 0 lâm sàng thực sự khỏi các tọa độ LPS (``*_lps``) trong case JSON."""
    has_unmeasured_length = False
    has_unmeasured_angle = False
    has_unmeasured_volume = False
    has_real_zero_mm_measurement = False
    has_real_zero_depth = False
    has_real_zero_deficit = False
    has_real_zero_deg = False
    has_real_zero_volume = False

    qc = case_data.get("qc")
    if isinstance(qc, dict):
        tre = qc.get("registration_tre_mm")
        if tre is None:
            has_unmeasured_length = True
        elif _is_zero_number(tre):
            has_real_zero_mm_measurement = True

    cfg = case_data.get("config")
    if isinstance(cfg, dict) and _is_zero_number(cfg.get("error_budget_mm")):
        has_real_zero_mm_measurement = True

    measurements = case_data.get("measurements")
    if isinstance(measurements, list):
        for m in measurements:
            if not isinstance(m, dict):
                continue
            if "value_mm" in m:
                if m["value_mm"] is None:
                    has_unmeasured_length = True
                elif _is_zero_number(m["value_mm"]):
                    has_real_zero_mm_measurement = True
            if "value_deg" in m:
                if m["value_deg"] is None:
                    has_unmeasured_angle = True
                elif _is_zero_number(m["value_deg"]):
                    has_real_zero_deg = True
            for zkey in ("value_after_budget_mm", "error_budget_mm", "discretization_mm"):
                if _is_zero_number(m.get(zkey)):
                    has_real_zero_mm_measurement = True

    for wkey in ("width_before", "width_after_target"):
        rows = case_data.get(wkey)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            if row.get("width_mm") is None or (
                "deficit_mm" in row and row.get("deficit_mm") is None
            ):
                has_unmeasured_length = True
            if _is_zero_number(row.get("depth_mm")):
                has_real_zero_depth = True
            if _is_zero_number(row.get("deficit_mm")):
                has_real_zero_deficit = True

    implant = case_data.get("implant")
    if implant is None:
        has_unmeasured_length = True
    elif isinstance(implant, dict):
        if implant.get("diameter_mm") is None or implant.get("length_mm") is None:
            has_unmeasured_length = True
        if _is_zero_number(implant.get("graft_volume_mm3")):
            has_real_zero_volume = True
        elif (
            implant.get("graft_type") not in (None, "none")
            and implant.get("graft_volume_mm3") is None
        ):
            has_unmeasured_volume = True

    aug = case_data.get("augmentation")
    if isinstance(aug, dict):
        if aug.get("planned_volume_mm3") is None:
            has_unmeasured_volume = True
        for vkey in ("planned_volume_mm3", "planned_volume_cm3", "discretization_uncertainty_mm3"):
            if _is_zero_number(aug.get(vkey)):
                has_real_zero_volume = True

    return {
        "has_unmeasured_length": has_unmeasured_length,
        "has_unmeasured_angle": has_unmeasured_angle,
        "has_unmeasured_volume": has_unmeasured_volume,
        "has_real_zero_mm_measurement": has_real_zero_mm_measurement,
        "has_real_zero_depth": has_real_zero_depth,
        "has_real_zero_deficit": has_real_zero_deficit,
        "has_real_zero_deg": has_real_zero_deg,
        "has_real_zero_volume": has_real_zero_volume,
    }


def _extra_numeric_violations(text: str, case_data: dict[str, Any]) -> list[str]:
    """Kiểm bổ sung các khe hở false-pass của ``report_guard`` (%, FDI sai, đơn vị ngoài schema, null->0)."""
    bad: list[str] = []
    allowed = allowed_values(case_data)
    site_fdi = case_data.get("site_fdi")
    zflags = _collect_zero_flags(case_data)

    # 1. Schema ImplantVN không có đơn vị phần trăm -> mọi số kèm '%' / 'phần trăm' đều không có nguồn.
    for m in _PERCENT_RE.finditer(text):
        bad.append(m.group(0).strip())

    # 2. Đơn vị không thuộc case.schema.json (cm, ml, cc, Ncm, triệu/tỷ, thời gian lành thương...).
    for m in _UNSUPPORTED_UNIT_RE.finditer(text):
        bad.append(m.group(0).strip())

    # 3. Góc (deg / ° / độ): report_guard bỏ qua số nguyên <= 3 khi đơn vị không nằm trong _NUM.
    for m in _ANGLE_RE.finditer(text):
        raw_num = m.group(1).replace(",", ".")
        try:
            val = round(float(raw_num), 2)
        except (ValueError, OverflowError):
            bad.append(m.group(0).strip())
            continue
        if val not in allowed:
            bad.append(m.group(0).strip())

    # 4. Mã răng FDI dạng R11..R48 hoặc 'răng 11..48' sai lệch với site_fdi.
    for m in _FDI_R_RE.finditer(text):
        tooth = int(m.group(1))
        if site_fdi is None or tooth != site_fdi:
            bad.append(m.group(0).strip())
    for m in _FDI_WORD_RE.finditer(text):
        tooth = int(m.group(1))
        if site_fdi is None or tooth != site_fdi:
            bad.append(m.group(0).strip())

    # 5. Chặn null -> 0 ngay cả khi 0.0 tồn tại trong tọa độ LPS hoặc độ sâu/thiếu hụt khác.
    for m in _ZERO_WITH_UNIT_RE.finditer(text):
        unit = m.group(1).lower()
        token = m.group(0).strip()
        if unit == "mm":
            has_any_depth_or_deficit = zflags["has_real_zero_depth"] or zflags["has_real_zero_deficit"]
            if not zflags["has_real_zero_mm_measurement"] and not has_any_depth_or_deficit:
                bad.append(token)
            elif zflags["has_unmeasured_length"] and not zflags["has_real_zero_mm_measurement"]:
                prefix = text[max(0, m.start() - 40) : m.start()]
                justified_depth = zflags["has_real_zero_depth"] and (_DEPTH_CTX_RE.search(prefix) is not None)
                justified_deficit = zflags["has_real_zero_deficit"] and (_DEFICIT_CTX_RE.search(prefix) is not None)
                if not (justified_depth or justified_deficit):
                    bad.append(token)
        elif unit in ("mm³", "mm3", "cm³", "cm3"):
            if not zflags["has_real_zero_volume"]:
                bad.append(token)
        elif unit in ("deg", "°", "độ"):
            if not zflags["has_real_zero_deg"]:
                bad.append(token)
        elif unit in ("vnd", "đ"):
            bad.append(token)

    # 6. Chặn số âm bịa dấu khi chỉ có số dương tương ứng trong case JSON.
    for m in _NEGATIVE_NUM_RE.finditer(text):
        raw_neg = m.group(1).replace(",", ".")
        try:
            neg_val = round(float(raw_neg), 2)
        except (ValueError, OverflowError):
            bad.append(m.group(0).strip())
            continue
        if neg_val < 0.0 and neg_val not in allowed:
            bad.append(m.group(0).strip())

    return _dedupe_preserve_order(bad)


def _measurement_label(raw_type: object, case_data: dict[str, Any]) -> str:
    if isinstance(raw_type, str):
        key = raw_type.strip().lower()
        if key in _MEASUREMENT_TYPE_VI:
            return _MEASUREMENT_TYPE_VI[key]
        humanized = raw_type.strip().replace("_", " ")
        if _is_safe_text_fragment(humanized, case_data):
            return humanized
    return "chỉ số đo giải phẫu"


def _bone_field_vi(
    value: object,
    vocab: dict[str, str],
    case_data: dict[str, Any],
) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    cleaned = value.strip()
    if cleaned in vocab:
        return vocab[cleaned]
    if _is_safe_text_fragment(cleaned, case_data):
        return cleaned
    return None


def _render_measurement_line(
    item: dict[str, Any],
    allowed: set[float],
    case_data: dict[str, Any],
    *,
    is_patient: bool,
) -> str:
    label = _measurement_label(item.get("type"), case_data)
    if "value_mm" in item:
        val = item.get("value_mm")
        if val is None:
            return f"- {label.capitalize()}: không đo được."
        v_str = _fmt_number(val, allowed)
        if v_str is None:
            return (
                f"- {label.capitalize()}: giá trị âm hoặc cần xem trực tiếp trong hồ sơ ca."
            )
        parts = [f"- {label.capitalize()}: {v_str} mm"]
        if not is_patient:
            eb = item.get("error_budget_mm")
            va = item.get("value_after_budget_mm")
            if eb is not None and va is not None:
                eb_str = _fmt_number(eb, allowed)
                va_str = _fmt_number(va, allowed)
                if eb_str is not None and va_str is not None:
                    parts.append(f" (dự phòng sai số {eb_str} mm; sau dự phòng {va_str} mm)")
                elif eb_str is not None:
                    parts.append(
                        f" (dự phòng sai số {eb_str} mm; giá trị sau dự phòng âm, cần kiểm tra trực tiếp)"
                    )
            if item.get("collision") is True:
                parts.append("; ghi nhận cờ va chạm trên mô phỏng")
            elif item.get("contact_within_discretization") is True:
                parts.append("; ghi nhận tiếp xúc trong biên sai số rời rạc")
        return "".join(parts) + "."

    if "value_deg" in item:
        val_deg = item.get("value_deg")
        if val_deg is None:
            return f"- {label.capitalize()}: không đo được."
        deg_str = _fmt_number(val_deg, allowed)
        if deg_str is None:
            return f"- {label.capitalize()}: giá trị âm hoặc cần xem trực tiếp trong hồ sơ ca."
        return f"- {label.capitalize()}: {deg_str} deg."

    return f"- {label.capitalize()}: không đo được."


def render_template_explanation(case_data: dict[str, Any], *, audience: str = "clinician") -> str:
    """Sinh văn mẫu giải thích tiếng Việt tất định, chỉ dùng số có trong ``case_data``.

    Đảm bảo:
    - Mọi trường ``None`` hiển thị là ``"không đo được"`` (không bao giờ là ``"0"``).
    - Không chứa tuyên bố HU / D1–D4, không ngưỡng lâm sàng mặc định, không "phương án tốt nhất duy nhất".
    - Luôn thỏa ``ivn.report_guard.check_text(output, case_data) == []``.
    """
    validated_audience = _validate_audience(audience)
    validated = _validate_case_or_raise(case_data)
    allowed = allowed_values(validated)
    is_patient = validated_audience == "patient"

    lines: list[str] = []
    if is_patient:
        lines.append("Thông tin giải thích kế hoạch điều trị implant (dành cho trao đổi cùng bệnh nhân)")
    else:
        lines.append("Tóm tắt hỗ trợ quyết định lâm sàng (DIBIX Studio)")

    # 1. Thông tin chung & vị trí răng
    case_id = validated["case_id"]
    if not is_patient:
        if _is_safe_text_fragment(case_id, validated):
            lines.append(f"- Hồ sơ ca ẩn danh: {case_id}.")
        else:
            lines.append("- Hồ sơ ca ẩn danh đã vượt qua kiểm tra hợp lệ.")

    site_fdi = validated.get("site_fdi")
    if isinstance(site_fdi, int) and not isinstance(site_fdi, bool):
        lines.append(f"- Vị trí răng dự kiến (FDI): răng {site_fdi}.")
    else:
        lines.append("- Vị trí răng dự kiến (FDI): không đo được (chưa xác định).")

    status_raw = str(validated.get("review_status", ""))
    status_vi = _REVIEW_STATUS_VI.get(status_raw, "đang cập nhật")
    lines.append(f"- Trạng thái rà soát hồ sơ: {status_vi}.")

    if not is_patient:
        lines.append("- Hệ tọa độ chuẩn: CBCT_LPS (đơn vị chiều dài chuẩn: mm).")
        qc = validated.get("qc")
        if isinstance(qc, dict):
            tre = qc.get("registration_tre_mm")
            if tre is None:
                lines.append("- Sai số khớp dữ liệu (TRE): không đo được.")
            else:
                tre_str = _fmt_number(tre, allowed)
                if tre_str is not None:
                    lines.append(f"- Sai số khớp dữ liệu (TRE): {tre_str} mm.")
                else:
                    lines.append("- Sai số khớp dữ liệu (TRE): xem chi tiết trong hồ sơ ca.")

    # 2. Thông số trụ implant dự kiến
    implant = validated.get("implant")
    if not isinstance(implant, dict):
        lines.append("- Thông số trụ implant dự kiến: không đo được (chưa có thông số trụ).")
    else:
        d_raw = implant.get("diameter_mm")
        l_raw = implant.get("length_mm")
        d_str = _fmt_number(d_raw, allowed) if d_raw is not None else None
        l_str = _fmt_number(l_raw, allowed) if l_raw is not None else None
        d_txt = f"{d_str} mm" if d_str is not None else "không đo được"
        l_txt = f"{l_str} mm" if l_str is not None else "không đo được"
        kind_raw = implant.get("implant_kind")
        kind_vi = _IMPLANT_KIND_VI.get(kind_raw, "") if isinstance(kind_raw, str) else ""
        kind_suffix = f", loại {kind_vi}" if kind_vi else ""
        lines.append(
            f"- Trụ implant dự kiến: đường kính {d_txt}, chiều dài {l_txt}{kind_suffix}."
        )

    # 3. Các phép đo giải phẫu
    measurements = validated.get("measurements")
    if isinstance(measurements, list) and measurements:
        for item in measurements:
            if isinstance(item, dict):
                lines.append(
                    _render_measurement_line(item, allowed, validated, is_patient=is_patient)
                )
    else:
        lines.append("- Các số đo giải phẫu: không đo được (chưa có dữ liệu đo).")

    # Bề rộng xương theo độ sâu (dành cho bác sĩ)
    if not is_patient:
        width_rows = validated.get("width_before")
        if isinstance(width_rows, list) and width_rows:
            for row in width_rows:
                if not isinstance(row, dict):
                    continue
                depth_str = _fmt_number(row.get("depth_mm"), allowed)
                depth_lbl = f"tại độ sâu {depth_str} mm" if depth_str is not None else "theo mặt cắt"
                if row.get("width_mm") is None:
                    lines.append(f"- Bề rộng xương {depth_lbl}: không đo được.")
                    continue
                w_str = _fmt_number(row.get("width_mm"), allowed)
                if w_str is None:
                    lines.append(f"- Bề rộng xương {depth_lbl}: xem chi tiết trong hồ sơ ca.")
                    continue
                row_parts = [f"- Bề rộng xương {depth_lbl}: {w_str} mm"]
                if "deficit_mm" in row:
                    if row.get("deficit_mm") is None:
                        row_parts.append("; mức thiếu hụt: không đo được")
                    else:
                        def_str = _fmt_number(row.get("deficit_mm"), allowed)
                        if def_str is not None:
                            row_parts.append(f"; mức thiếu hụt: {def_str} mm")
                lines.append("".join(row_parts) + ".")

    # 4. Ghép xương / tăng thể tích xương
    aug = validated.get("augmentation")
    if isinstance(aug, dict):
        indicated = aug.get("clinician_indicated")
        aug_type = aug.get("type")
        type_vi = (
            _AUGMENTATION_TYPE_VI.get(aug_type, "tăng thể tích xương")
            if isinstance(aug_type, str)
            else "tăng thể tích xương"
        )
        vol_mm3 = aug.get("planned_volume_mm3")
        vol_cm3 = aug.get("planned_volume_cm3")
        unc_mm3 = aug.get("discretization_uncertainty_mm3")
        if indicated is True:
            if vol_mm3 is None:
                lines.append(
                    f"- Tăng thể tích xương — {type_vi}: bác sĩ có chỉ định; thể tích ghép dự kiến: không đo được."
                )
            else:
                v_mm3_str = _fmt_number(vol_mm3, allowed)
                if v_mm3_str is None:
                    vol_desc = "không đo được"
                else:
                    vol_desc = f"{v_mm3_str} mm³"
                    if vol_cm3 is not None:
                        v_cm3_str = _fmt_number(vol_cm3, allowed)
                        if v_cm3_str is not None and v_cm3_str != "0":
                            vol_desc += f" ({v_cm3_str} cm³)"
                unc_part = ""
                if not is_patient and unc_mm3 is not None:
                    u_str = _fmt_number(unc_mm3, allowed)
                    if u_str is not None:
                        unc_part = f", sai số rời rạc hóa {u_str} mm³"
                lines.append(
                    f"- Tăng thể tích xương — {type_vi}: thể tích mô phỏng dự kiến {vol_desc}{unc_part}; "
                    "đây là ước tính hình học dự kiến, không phải dự đoán kết quả sinh học."
                )
        elif indicated is False:
            lines.append(
                "- Ghép xương: bác sĩ không chỉ định ghép xương (thể tích ghép dự kiến: không đo được)."
            )
        else:
            lines.append(
                "- Ghép xương: chưa xác định chỉ định lâm sàng (thể tích ghép dự kiến: không đo được)."
            )

    # 5. Đánh giá hình thái xương định tính (tuyệt đối không HU / D1–D4)
    bq = validated.get("bone_quality")
    if isinstance(bq, dict):
        bq_parts: list[str] = []
        cort = _bone_field_vi(bq.get("cortical"), _CORTICAL_VI, validated)
        trab = _bone_field_vi(bq.get("trabecular"), _TRABECULAR_VI, validated)
        defect = _bone_field_vi(bq.get("defect"), _DEFECT_VI, validated)
        if cort:
            bq_parts.append(f"vỏ xương: {cort}")
        if trab:
            bq_parts.append(f"xương bè: {trab}")
        if defect:
            bq_parts.append(f"khuyết hổng hình thái: {defect}")
        if bq_parts:
            lines.append("- Đánh giá hình thái xương định tính của bác sĩ: " + "; ".join(bq_parts) + ".")
        else:
            lines.append("- Đánh giá hình thái xương định tính: chưa có ghi nhận của bác sĩ.")
        lines.append(
            "- Giới hạn đánh giá xương: chỉ sử dụng nhận định hình thái định tính; "
            "mật độ xương định lượng chưa xác thực và độ ổn định sơ khởi không khẳng định từ ảnh CBCT."
        )

    # 6. Phương án điều trị & so sánh đa tiêu chí (không tuyên bố phương án tốt nhất duy nhất)
    options = validated.get("options")
    decision = validated.get("decision")
    if isinstance(options, list) and options:
        if is_patient:
            lines.append(
                "- Phương án điều trị: bác sĩ đối chiếu các phương án khả thi theo giải phẫu thực tế "
                "để trao đổi và thống nhất lựa chọn phù hợp; không có một phương án duy nhất tốt nhất cho mọi trường hợp."
            )
        else:
            lines.append(
                "- Phương án và so sánh: hệ thống trình bày các phương án khả thi theo tập so sánh đa tiêu chí "
                "để bác sĩ lựa chọn và hiệu chỉnh; không áp đặt trọng số ẩn hay phương án tốt nhất tuyệt đối."
            )
            if isinstance(decision, dict):
                sel_id = decision.get("selected_option_id")
                if isinstance(sel_id, str) and sel_id.strip():
                    if _is_safe_text_fragment(sel_id, validated):
                        lines.append(f"- Phương án bác sĩ đã chọn trên hồ sơ: {sel_id}.")
                    else:
                        lines.append("- Bác sĩ đã ghi nhận phương án lựa chọn trên hồ sơ ca.")
                rejected = decision.get("rejected")
                if isinstance(rejected, dict) and rejected:
                    lines.append(
                        "- Một số ứng viên không đáp ứng ràng buộc chuyên môn trong cấu hình đã duyệt đã được loại bỏ."
                    )
    else:
        lines.append("- Phương án điều trị: chưa có danh sách phương án so sánh.")

    # 7. Chi phí dự kiến
    cost = validated.get("cost")
    if isinstance(cost, dict):
        total_vnd = cost.get("total_vnd")
        if total_vnd is None:
            lines.append("- Chi phí dự kiến: không đo được (chưa có phương án hoặc bảng giá được duyệt).")
        else:
            total_str = _fmt_vnd(total_vnd, allowed)
            if total_str is None:
                lines.append("- Chi phí dự kiến: xem chi tiết trong bảng giá hồ sơ ca.")
            else:
                unc_note = ""
                if cost.get("has_uncertain_components") is True:
                    unc_note = " (bao gồm hạng mục ước lượng có thể thay đổi theo thực tế lâm sàng)"
                lines.append(f"- Chi phí dự kiến: {total_str}{unc_note}.")
                budget_vnd = cost.get("budget_vnd")
                if budget_vnd is not None and not is_patient:
                    bud_str = _fmt_vnd(budget_vnd, allowed)
                    if bud_str is not None:
                        lines.append(
                            f"- Ngân sách tham chiếu: {bud_str} (chỉ dùng sắp xếp trình bày, không loại phương án chuyên môn)."
                        )

    # 8. Tuyên bố phạm vi hỗ trợ quyết định nội bộ
    if is_patient:
        lines.append(
            "- Lưu ý: Nội dung này chỉ phục vụ trao đổi tư vấn nội bộ dưới sự hướng dẫn của bác sĩ điều trị, "
            "không thay thế thăm khám trực tiếp và quyết định chuyên môn của bác sĩ."
        )
    else:
        lines.append(
            "- Lưu ý sử dụng: Nội dung này thuộc hệ thống hỗ trợ ra quyết định nội bộ dưới giám sát của chuyên gia implant, "
            "không thay thế đánh giá lâm sàng và không dùng tự động để quyết định phẫu thuật."
        )

    rendered = "\n".join(lines)
    # Kiểm tra chéo bất biến trước khi trả về.
    bad = check_text(rendered, validated)
    if bad:
        raise ExplainError(f"Lỗi nội bộ: văn mẫu dự phòng chứa số không xác thực: {bad}")
    try:
        reject_quantitative_density(rendered)
    except BoneQualityError as exc:
        raise ExplainError(f"Lỗi nội bộ: văn mẫu dự phòng vi phạm quy tắc chất lượng xương: {exc}") from exc
    return rendered


def build_explanation_prompt(case_data: dict[str, Any], *, audience: str = "clinician") -> str:
    """Dựng prompt tiếng Việt chặt chẽ cho LLM sau khi xác thực schema + chặn PHI (fail closed)."""
    validated_audience = _validate_audience(audience)
    validated = _validate_case_or_raise(case_data)

    if validated_audience == "patient":
        audience_desc = (
            "bệnh nhân (ngôn ngữ tiếng Việt dễ hiểu, trung thực, lịch sự, hỗ trợ trao đổi cùng bác sĩ)"
        )
    else:
        audience_desc = (
            "bác sĩ lâm sàng / chuyên gia implant (ngôn ngữ chuyên môn tiếng Việt súc tích, minh bạch)"
        )

    case_json = json.dumps(validated, ensure_ascii=False, allow_nan=False, indent=2)

    return "\n".join(
        [
            f"Hãy viết lời giải thích bằng tiếng Việt cho đối tượng: {audience_desc}.",
            "",
            "QUY TẮC BẮT BUỘC (vi phạm sẽ bị hệ thống chặn và thay bằng văn mẫu):",
            "- CHỈ trích dẫn các con số xuất hiện tường minh trong dữ liệu case JSON bên dưới.",
            "- Tuyệt đối KHÔNG bịa thêm bất kỳ con số nào (không tự nêu tỷ lệ phần trăm %, "
            "không tự nêu thời gian hồi phục, lực vặn hay chi phí ngoài JSON).",
            '- Mọi trường bị thiếu / null bắt buộc diễn đạt là "không đo được", tuyệt đối KHÔNG viết "0" hay "0 mm".',
            "- Số thập phân làm tròn tối đa hai chữ số sau dấu chấm (vd 4.65 mm, 0.07 cm³; "
            "không viết từ ba chữ số thập phân trở lên sau dấu chấm).",
            "- Số tiền VND viết đầy đủ với dấu chấm ngăn cách hàng nghìn và đơn vị VND "
            '(vd 25.000.000 VND; không viết tắt "triệu").',
            "- Không lặp lại chuỗi ngày giờ ISO, số phiên bản schema hay dãy chữ số trong mã định danh "
            "nếu các số đó không phải số đo trong JSON.",
            "- KHÔNG đề cập hay suy diễn mật độ xương định lượng (tuyệt đối không dùng HU, Hounsfield, "
            "Misch, D1–D4, Lekholm–Zarb hay độ xám CBCT); chỉ dùng nhận định hình thái định tính của bác sĩ "
            "và ghi nhận độ ổn định sơ khởi không khẳng định từ ảnh CBCT.",
            "- KHÔNG tự đặt ngưỡng an toàn lâm sàng mặc định (không tự khẳng định đạt chuẩn hay an toàn "
            "dựa trên ngưỡng ngoài JSON).",
            '- KHÔNG tuyên bố một "phương án tốt nhất duy nhất"; trình bày trung lập để bác sĩ lựa chọn và hiệu chỉnh.',
            "- Dùng gạch đầu dòng thay vì đánh số thứ tự để tránh tạo số ngoài dữ liệu.",
            "- Luôn kết thúc bằng tuyên bố đây là thông tin hỗ trợ ra quyết định nội bộ dưới giám sát của bác sĩ, "
            "không thay thế đánh giá lâm sàng và không dùng tự động cho phẫu thuật.",
            "",
            "DỮ LIỆU CASE JSON ĐÃ XÁC THỰC:",
            case_json,
        ]
    )


def explain_case(
    case_data: dict[str, Any],
    *,
    llm_fn: Callable[[str], str] | None = None,
    audience: str = "clinician",
    provider_name: str = "template",
    require_approved_for_patient: bool = True,
) -> ExplanationResult:
    """Sinh lời giải thích tiếng Việt an toàn cho ca implant, bắt buộc lọc qua ``ivn.report_guard``.

    Fail-closed (raise ``ExplainError`` TRƯỚC KHI gọi ``llm_fn``) khi:
    - ``audience`` không thuộc ``{"clinician", "patient"}``.
    - ``case_data`` không đạt ``ivn.schema_validate.validate_case`` (kể cả lỗi PHI / HU / ``null != 0``).
    - ``audience == "patient"`` với ``require_approved_for_patient=True`` nhưng
      ``case_data.get("review_status") != "approved"``.
    """
    validated_audience = _validate_audience(audience)
    if not isinstance(require_approved_for_patient, bool):
        raise ExplainError("require_approved_for_patient phải là bool")
    if not isinstance(provider_name, str) or not provider_name.strip():
        raise ExplainError("provider_name phải là chuỗi không rỗng")
    if llm_fn is not None and not callable(llm_fn):
        raise ExplainError("llm_fn phải là callable hoặc None")

    validated = _validate_case_or_raise(case_data)
    validated_case_id = str(validated["case_id"])

    if validated_audience == "patient" and require_approved_for_patient:
        if validated.get("review_status") != "approved":
            raise ExplainError(
                "Không được sinh giải thích cho bệnh nhân khi hồ sơ ca chưa ở trạng thái 'approved' "
                f"(hiện tại: {validated.get('review_status')!r})"
            )

    fallback = render_template_explanation(validated, audience=validated_audience)
    # Xác minh kép văn mẫu dự phòng trước khi dùng.
    fallback_bad = check_text(fallback, validated)
    if fallback_bad:
        raise ExplainError(f"Văn mẫu dự phòng không vượt qua report_guard: {fallback_bad}")

    if llm_fn is None:
        return ExplanationResult(
            text=fallback,
            audience=validated_audience,
            used_fallback=False,
            unverified_numbers=(),
            provider_name="template",
            validated_case_id=validated_case_id,
        )

    effective_provider = provider_name.strip()
    prompt = build_explanation_prompt(validated, audience=validated_audience)

    try:
        raw_text = llm_fn(prompt)
    except Exception:
        return ExplanationResult(
            text=fallback,
            audience=validated_audience,
            used_fallback=True,
            unverified_numbers=(),
            provider_name=effective_provider,
            validated_case_id=validated_case_id,
        )

    if type(raw_text) is not str or not raw_text.strip():
        return ExplanationResult(
            text=fallback,
            audience=validated_audience,
            used_fallback=True,
            unverified_numbers=(),
            provider_name=effective_provider,
            validated_case_id=validated_case_id,
        )

    # 0. Cổng PHI / định danh DICOM PS3.15 chuẩn hóa (fail closed, zero-echo trước khi trích token).
    phi_reasons = check_narrative_phi(raw_text, validated)
    if phi_reasons:
        return ExplanationResult(
            text=fallback,
            audience=validated_audience,
            used_fallback=True,
            unverified_numbers=tuple(_dedupe_preserve_order(phi_reasons)),
            provider_name=effective_provider,
            validated_case_id=validated_case_id,
        )

    # 1. Cổng kiểm số + F06 + trạng thái phê duyệt bắt buộc qua ivn.report_guard (cả check_text và guard).
    guard_bad = check_text(raw_text, validated)
    guarded_text, guard_flagged = guard(raw_text, validated, fallback=fallback)

    # 2. Kiểm bổ sung chống false-pass (%, FDI sai, đơn vị ngoài schema, null->0, dấu âm bịa).
    extra_bad = _extra_numeric_violations(raw_text, validated)

    # 3. Cấm tuyệt đối tuyên bố mật độ xương định lượng HU / D1–D5 (tái sử dụng ivn.bone_quality).
    has_forbidden_bone_claim = False
    try:
        reject_quantitative_density(raw_text)
    except BoneQualityError:
        has_forbidden_bone_claim = True

    # 4. Cấm tuyệt đối tuyên bố bác sĩ đã phê duyệt / sẵn sàng phẫu thuật trên ca chưa duyệt.
    approval_bad = check_narrative_approval_claims(raw_text, validated)

    all_unverified = tuple(
        _dedupe_preserve_order(list(guard_bad) + list(guard_flagged) + extra_bad + approval_bad)
    )
    if all_unverified or has_forbidden_bone_claim or guarded_text != raw_text:
        final_text = fallback
        used_fallback = True
    else:
        final_text = guarded_text
        used_fallback = False

    # Hậu điều kiện bất biến: mọi kết quả trả về đều có check_text == [].
    post_bad = check_text(final_text, validated)
    if post_bad:
        raise ExplainError(f"Vi phạm hậu điều kiện report_guard trên kết quả cuối: {post_bad}")

    return ExplanationResult(
        text=final_text,
        audience=validated_audience,
        used_fallback=used_fallback,
        unverified_numbers=all_unverified,
        provider_name=effective_provider,
        validated_case_id=validated_case_id,
    )


__all__ = [
    "ExplainError",
    "ExplanationResult",
    "VALID_AUDIENCES",
    "build_explanation_prompt",
    "explain_case",
    "render_template_explanation",
]
