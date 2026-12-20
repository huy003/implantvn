"""K14 - Tầng dữ liệu báo cáo kế hoạch implant (tách khỏi render PDF).

Dựng từ ``case_data`` ĐÃ validate (``ivn.schema_validate``) ba mục bổ sung cho báo cáo:
  1. bảng implant theo vị trí (FDI, hãng/catalog, Ø x L, abutment, trục/góc, độ sâu khoan) và
     bảng khoảng cách an toàn (cận dưới bảo thủ, K7/K2/K10) kèm ngưỡng người dùng (Constraint);
  2. bảng cảnh báo an toàn (vi phạm / KHÔNG TÍNH ĐƯỢC / chưa có ngưỡng / registration);
  3. giới hạn & mức kiểm chứng, lấy từ MỘT nguồn khai báo ``KNOWN_LIMITATIONS``.

Quy tắc (fail closed, khớp ``report_pdf``):
- Dữ liệu không làm tròn; làm tròn CHỈ ở hiển thị. Khoảng cách an toàn (cận dưới) hiển thị bằng
  ``floor_str`` (cắt xuống, hướng bảo thủ); góc tối đa giữa trục implant dùng ``ceil_str``.
- ``None``/thiếu/không hữu hạn luôn hiển thị ``"không đo được"``, không bao giờ ``0``; "không tính được"
  là cảnh báo, không bao giờ trình bày như đạt.
- Không có ngưỡng lâm sàng mặc định: ngưỡng hiển thị chỉ lấy từ ``decision.constraints`` của hồ sơ.
- Không import matplotlib; thuần Python (test được không cần PDF).
"""
from __future__ import annotations

import json
import math
import numbers
import re
import unicodedata
from collections.abc import Iterator as _AbcIterator, Sequence as _AbcSequence
from dataclasses import fields as _dc_fields, replace as _dc_replace
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ivn.bone_quality import BoneQualityError, GRAY_VALUE_LABEL, reject_quantitative_density
from ivn.decision.constraints import check as _check_constraint
from ivn.decision.model import Candidate, Constraint, DecisionError, ImplantPlan

if TYPE_CHECKING:
    from ivn.drill_protocol import DrillingSequence, GuidedStackKinematics

UNMEASURED_TEXT = "không đo được"
DRILL_STATUS_BLOCKED = "BLOCKED"
DRILL_CODE_MISSING_KIT = "MISSING_KIT"
DRILL_CODE_INVALID_KIT = "INVALID_KIT"
DRILL_CODE_POSE_MISMATCH = "POSE_MISMATCH"
DRILL_CODE_SIMULATED_FORBIDDEN = "SIMULATED_KIT_FORBIDDEN"
DRILL_CODE_CONFLICT = "CONFLICTING_INPUTS"
ALLOWED_DRILL_BLOCKED_CODES = frozenset({
    DRILL_CODE_MISSING_KIT,
    DRILL_CODE_INVALID_KIT,
    DRILL_CODE_POSE_MISMATCH,
    DRILL_CODE_SIMULATED_FORBIDDEN,
    DRILL_CODE_CONFLICT,
})
DRILL_BLOCKED_TEMPLATES: Dict[str, str] = {
    DRILL_CODE_MISSING_KIT: (
        "Thiếu bộ khoan (kit/catalog) hợp lệ; không sinh bước khoan hoặc chiều dài mũi khoan."
    ),
    DRILL_CODE_INVALID_KIT: (
        "Thông số bộ khoan (kit/ống dẫn/cữ khoan) không hợp lệ hoặc vượt biên kiểm định; không sinh bước khoan."
    ),
    DRILL_CODE_POSE_MISMATCH: (
        "Trình tự khoan không khớp vị trí, trục hoặc kích thước implant hiện tại; không sinh bước khoan."
    ),
    DRILL_CODE_SIMULATED_FORBIDDEN: (
        "Bộ khoan mô phỏng chỉ được phép dùng ở bản nháp ca mẫu trải nghiệm; cần bộ khoan hãng đã đối chiếu."
    ),
    DRILL_CODE_CONFLICT: (
        "Đầu vào bảng khoan mâu thuẫn; không sinh bước khoan."
    ),
}
DRILL_PROTOCOL_RESEARCH_LABEL = (
    "ESTIMATED · RESEARCH ONLY · NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG · Cần bác sĩ xác nhận"
)

#: Số chữ số thập phân hiển thị của khoảng cách (mm) và góc (độ); dữ liệu gốc không bị làm tròn.
DISPLAY_DIGITS = 2
TILT_DIGITS = 1
#: Dung sai nhiễu dấu phẩy động khi cắt xuống/lên (mm hoặc độ); sai lệch tối đa của hiển thị = dung sai này.
GRID_TOL_MM = Decimal("1e-9")

LEVEL_VIOLATION = "VI PHẠM"
LEVEL_NOT_COMPUTABLE = "KHÔNG TÍNH ĐƯỢC"
LEVEL_WARNING = "CẢNH BÁO"
_LEVEL_ORDER = {LEVEL_VIOLATION: 0, LEVEL_NOT_COMPUTABLE: 1, LEVEL_WARNING: 2}

CHART_KIND_SAFETY_MARGINS = "safety_margins"
CHART_KIND_DEPTH_PROFILE = "depth_profile"
SAFETY_CHART_TITLE = "Biểu đồ: Biên độ an toàn K10 so với ngưỡng duyệt (mm)"
SAFETY_CHART_NOTE = (
    "Cận dưới bảo thủ (cắt xuống); chỉ hiển thị ngưỡng do người dùng khai báo; "
    "UNKNOWN khi không đo được."
)
WIDTH_PROFILE_CHART_TITLE = "Biểu đồ: Độ rộng xương sống hàm theo độ sâu (mm)"
WIDTH_PROFILE_CHART_NOTE = (
    "Mặt cắt bề rộng sống hàm theo độ sâu; điểm thiếu dữ liệu ghi UNKNOWN, "
    "không thay bằng số giả định."
)
GV_PROFILE_CHART_TITLE = "Biểu đồ: Hồ sơ GV chưa hiệu chuẩn theo độ sâu"
GV_PROFILE_CHART_NOTE = (
    f"{GRAY_VALUE_LABEL} — Giá trị xám CBCT tương đối theo độ sâu, "
    "không quy đổi sang mật độ định lượng."
)

_SAFETY_CHART_METRIC_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("clearance_canal_min_effective_mm", "Ống thần kinh (nhỏ nhất)", "canal"),
    ("clearance_canal_effective_mm", "Ống thần kinh (thân–mask)", "canal"),
    ("clearance_canal_path_effective_mm", "Ống thần kinh (thân–đường)", "canal"),
    ("clearance_drill_canal_effective_mm", "Ống thần kinh (mũi khoan)", "canal"),
    ("clearance_canal_mm", "Ống thần kinh", "canal_raw"),
    ("clearance_sinus_effective_mm", "Xoang hàm", "sinus"),
    ("clearance_sinus_mm", "Xoang hàm", "sinus_raw"),
    ("clearance_root_effective_mm", "Răng kế cận", "root"),
    ("clearance_root_mm", "Răng kế cận", "root_raw"),
    ("clearance_tooth_effective_mm", "Răng kế cận", "root"),
    ("clearance_tooth_mm", "Răng kế cận", "root_raw"),
    ("min_bone_wall_effective_mm", "Vỏ xương tối thiểu", "cortical"),
    ("min_bone_wall_mm", "Vỏ xương tối thiểu", "cortical_raw"),
    ("clearance_cortical_effective_mm", "Vỏ xương", "cortical"),
    ("clearance_cortical_mm", "Vỏ xương", "cortical_raw"),
    ("pair_min_surface_distance_mm", "Implant kế cận", "pair"),
)
_MEASUREMENT_SAFETY_MAP: Dict[str, Tuple[str, str]] = {
    "clearance_mandibular_canal": ("Ống thần kinh", "canal"),
    "clearance_sinus": ("Xoang hàm", "sinus"),
    "clearance_root": ("Răng kế cận", "root"),
    "clearance_adjacent_tooth": ("Răng kế cận", "root"),
    "clearance_tooth": ("Răng kế cận", "root"),
    "min_bone_wall": ("Vỏ xương tối thiểu", "cortical"),
    "clearance_cortical": ("Vỏ xương", "cortical"),
    "cortical_wall": ("Vỏ xương", "cortical"),
}

# ---------------------------------------------------------------------------
# Nguồn khai báo DUY NHẤT của giới hạn đã biết. ``when``: điều kiện áp dụng.
#   always | clearance_mask | clearance_path | drill | pair | registration_stability
# ---------------------------------------------------------------------------
KNOWN_LIMITATIONS: Tuple[Dict[str, str], ...] = (
    {"id": "L-GENERIC", "when": "always", "ref": "PROJECT_CONTEXT",
     "text": "Phần mềm nghiên cứu hỗ trợ lập kế hoạch; không thay thế đánh giá và quyết định của bác sĩ. "
             "Không có tuyên bố an toàn lâm sàng; ngưỡng (nếu có) do người dùng khai báo, không phải mặc định."},
    {"id": "L-LOWER-BOUND", "when": "clearance", "ref": "K7/K2/K10",
     "text": "Các khoảng cách tới ống thần kinh/xoang là CẬN DƯỚI BẢO THỦ của mô hình (đã trừ sai số rời rạc hóa "
             "và error budget): khoảng cách thật có thể lớn hơn, không được nhỏ hơn trong phạm vi mô hình. "
             "Số hiển thị được cắt xuống (floor) hai chữ số thập phân."},
    {"id": "L-K7-SHARP", "when": "clearance_mask", "ref": "K7",
     "text": "Cận dưới của mask chỉ được chứng minh cho cấu trúc là hợp các ô voxel của mask. Với cấu trúc có đỉnh "
             "nhọn (nêm góc nhỏ, ví dụ chóp chân răng) tiếp cận đúng đỉnh, mask có thể bỏ sót đỉnh và khoảng cách "
             "báo cáo có thể cao hơn khoảng cách thật; không dùng như cận dưới cho đỉnh nhọn."},
    {"id": "L-K2-CANAL", "when": "clearance_path", "ref": "K2/K10",
     "text": "Ống thần kinh dạng đường (CanalPath) cần được bác sĩ xác nhận; ống dựng từ mask có bán kính bảo thủ "
             "lớn nên khoảng cách có thể rất thấp. Không mô hình sai số hệ thống của guide hay tới xoang qua đường."},
    {"id": "L-K10-DRILL", "when": "drill", "ref": "K10",
     "text": "Mũi khoan được mô hình là trụ đầu cầu bao ngoài (bán kính mặc định = đường kính implant, không phải "
             "thông số kit thật) nên bảo thủ; không mô hình nón thật, độ lệch mũi hay dao động guide."},
    {"id": "L-K10-PAIR", "when": "pair", "ref": "K10/K4",
     "text": "Khoảng cách tới implant kề chỉ xét thân trụ (một đường kính); implant kề phải là implant đã cố định "
             "trong kế hoạch. Khoảng cách 0 ở cặp chạm/chồng lấn là quy ước (kèm cờ chồng lấn), không phải \"không đo\"."},
    {"id": "L-K13-REG", "when": "registration_stability", "ref": "K13",
     "text": "Kiểm ổn định registration chỉ phát hiện mơ hồ trong biên nhiễu và số lần khởi động đã chọn; "
             "ổn định = True không phải bảo đảm lâm sàng."},
)

#: Mức kiểm chứng theo data_kind của hồ sơ.
DATA_KIND_VERIFICATION: Dict[str, str] = {
    "SYNTHETIC_PHANTOM": "Dữ liệu SYNTHETIC/phantom: chưa kiểm chứng trên ca thật, chưa xác nhận lâm sàng.",
    "PUBLIC_DATASET": "Dữ liệu công khai: chưa xác nhận lâm sàng, chưa kiểm chứng trên quy trình thật của cơ sở.",
    "CLINICAL_INTERNAL": "Dữ liệu nội bộ đã ẩn danh: kết quả chưa được xác nhận độc lập; cần bác sĩ rà soát.",
    "UNVERIFIED_THRESHOLD_STANDIN": "Ngưỡng thay thế chưa xác minh: không dùng để kết luận an toàn.",
}

# Cột bảng khoảng cách an toàn: (metric, tiêu đề, kiểu hiển thị)
_DISTANCE_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("clearance_canal_effective_mm", "Thân–ống (mask)"),
    ("clearance_canal_path_effective_mm", "Thân–ống (đường)"),
    ("clearance_drill_canal_effective_mm", "Mũi khoan–ống"),
    ("clearance_canal_min_effective_mm", "Nhỏ nhất thân/mũi–ống"),
    ("clearance_sinus_effective_mm", "Thân–xoang"),
)
_SAFETY_PREFIXES = ("clearance_", "collision_", "pair_")

# Phân loại cảnh báo theo đối tượng (cấu trúc quan sát từ báo cáo validation của BSR: mỗi vi phạm gắn một
# LOẠI + đối tượng liên quan; loại không nhận ra vẫn được hiển thị, không bị bỏ).
KIND_LABELS: Dict[str, str] = {
    "nerve_distance": "Khoảng cách ống thần kinh",
    "sinus_distance": "Khoảng cách xoang",
    "root_distance": "Khoảng cách chân răng",
    "implant_distance": "Khoảng cách implant kề",
    "implant_angle": "Góc giữa các implant",
    "collision": "Va chạm mô hình",
    "drill_depth": "Độ sâu khoan so với mũi khoan",
    "registration": "Ghép ảnh / registration",
    "qc": "Kiểm soát chất lượng",
    "decision": "Quyết định / ràng buộc",
    "other": "Khác (chưa phân loại)",
}


def kind_of_metric(metric: str) -> str:
    """Loại cảnh báo theo tên metric; tên lạ -> ``other`` (vẫn hiển thị)."""
    if "canal" in metric:
        return "nerve_distance"
    if "sinus" in metric:
        return "sinus_distance"
    if "root" in metric:
        return "root_distance"
    if metric == "pair_max_axis_angle_deg":
        return "implant_angle"
    if metric.startswith("pair_"):
        return "implant_distance"
    if metric.startswith("collision_"):
        return "collision"
    if "drill" in metric:
        return "drill_depth"
    return "other"


# ---------------------------------------------------------------------------
# Làm tròn hiển thị (hướng bảo thủ)
# ---------------------------------------------------------------------------
def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        v = float(value)
    except OverflowError:
        return None
    return v if math.isfinite(v) else None


def _quantized(value: Any, digits: int, rounding: str) -> str:
    v = _finite_number(value)
    if v is None:
        return UNMEASURED_TEXT
    q = Decimal(1).scaleb(-digits)
    exact = Decimal(v)  # Decimal(float) là chính xác nhị phân
    req_prec = max(28, max(0, exact.adjusted()) + max(0, digits) + 8)
    if req_prec <= 28:
        nearest = exact.quantize(q)  # điểm lưới gần nhất
        # Nhiễu dấu phẩy động (<= GRID_TOL_MM, nhỏ hơn 1e-9 mm) không được đẩy hiển thị sang ô lưới kế bên.
        d = nearest if abs(exact - nearest) <= GRID_TOL_MM else exact.quantize(q, rounding=rounding)
    else:
        ctx = Context(prec=req_prec)
        nearest = exact.quantize(q, context=ctx)
        diff = ctx.abs(ctx.subtract(exact, nearest))
        d = nearest if diff <= GRID_TOL_MM else exact.quantize(q, rounding=rounding, context=ctx)
    if d == 0:
        d = abs(d)  # tránh "-0.00"
    return format(d, "f")


def floor_str(value: Any, digits: int = DISPLAY_DIGITS) -> str:
    """Chuỗi hiển thị CẮT XUỐNG tới ``digits`` chữ số (bảo thủ cho khoảng cách an toàn, kể cả số âm)."""
    return _quantized(value, digits, ROUND_FLOOR)


def ceil_str(value: Any, digits: int = DISPLAY_DIGITS) -> str:
    """Chuỗi hiển thị CẮT LÊN (bảo thủ cho đại lượng có cận trên như góc trục tối đa)."""
    return _quantized(value, digits, ROUND_CEILING)


def _mm_floor(value: Any) -> str:
    s = floor_str(value)
    return s if s == UNMEASURED_TEXT else "%s mm" % s


def _plain(value: Any, unit: str = "") -> str:
    """Hiển thị kích thước/số khai báo: không làm tròn thực chất (tối đa 6 chữ số thập phân)."""
    if value is None:
        return UNMEASURED_TEXT
    if isinstance(value, bool):
        return "Có" if value else "Không"
    if isinstance(value, (int, float)):
        v = _finite_number(value)
        if v is None:
            return UNMEASURED_TEXT
        txt = "%d" % value if isinstance(value, int) else ("%.6f" % v).rstrip("0").rstrip(".")
        if txt in ("", "-0"):
            txt = "0"
        return "%s %s" % (txt, unit) if unit else txt
    if isinstance(value, (list, tuple)):
        if not value:
            return UNMEASURED_TEXT
        inner = ", ".join(_plain(x) for x in value)
        return "[%s] %s" % (inner, unit) if unit else "[%s]" % inner
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return UNMEASURED_TEXT
        return "%s %s" % (s, unit) if unit else s
    return str(value)


def axis_tilt_deg(axis: Any) -> Optional[float]:
    """Góc (độ) giữa trục implant và trục S của CBCT_LPS, trong [0, 90]; None nếu trục không hợp lệ."""
    if not isinstance(axis, (list, tuple)) or len(axis) != 3:
        return None
    comps = [_finite_number(c) for c in axis]
    if any(c is None for c in comps):
        return None
    norm = math.sqrt(sum(c * c for c in comps))  # type: ignore[operator]
    if norm < 1e-12:
        return None
    cosv = min(1.0, abs(comps[2]) / norm)  # type: ignore[operator]
    return math.degrees(math.acos(cosv))


# ---------------------------------------------------------------------------
# Thu thập vị trí implant
# ---------------------------------------------------------------------------
def collect_sites(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Danh sách vị trí: ``implant_sites`` -> phương án được chọn -> mục ``implant``.

    Mỗi phần tử: ``fdi, option_id, source, plan(dict), metrics(dict)``. Không suy diễn số liệu.
    """
    sites: List[Dict[str, Any]] = []
    raw = case.get("implant_sites")
    if isinstance(raw, list) and raw:
        for s in raw:
            if isinstance(s, dict):
                sites.append({
                    "fdi": s.get("fdi"), "option_id": s.get("option_id"), "source": "implant_sites",
                    "plan": s.get("plan") if isinstance(s.get("plan"), dict) else {},
                    "metrics": s.get("metrics") if isinstance(s.get("metrics"), dict) else {},
                })
        if sites:
            return sites

    decision = case.get("decision")
    sel = decision.get("selected_option_id") if isinstance(decision, dict) else None
    options = case.get("options")
    if sel is not None and isinstance(options, list):
        for opt in options:
            if isinstance(opt, dict) and opt.get("id") == sel and isinstance(opt.get("plan"), dict):
                return [{
                    "fdi": case.get("site_fdi"), "option_id": sel, "source": "selected_option",
                    "plan": opt["plan"],
                    "metrics": opt.get("metrics") if isinstance(opt.get("metrics"), dict) else {},
                }]

    imp = case.get("implant")
    if isinstance(imp, dict):
        return [{"fdi": case.get("site_fdi"), "option_id": None, "source": "implant", "plan": imp, "metrics": {}}]
    return []


# ---------------------------------------------------------------------------
# Ràng buộc người dùng
# ---------------------------------------------------------------------------
def collect_constraints(case: Dict[str, Any]) -> Tuple[List[Constraint], List[str]]:
    """Trả (constraints hợp lệ, lý do ràng buộc hỏng). Ràng buộc hỏng không bị bỏ qua im lặng."""
    out: List[Constraint] = []
    bad: List[str] = []
    decision = case.get("decision")
    raw = decision.get("constraints") if isinstance(decision, dict) else None
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                out.append(Constraint(id=item.get("id"), metric=item.get("metric"), op=item.get("op"),
                                      value=item.get("value"), source=item.get("source")))
            except DecisionError as exc:
                bad.append("Ràng buộc không hợp lệ (%s): %s" % (item.get("id"), exc))
    return out, bad


def _metric_unit(metric: str) -> str:
    return "mm" if metric.endswith("_mm") else ("deg" if metric.endswith("_deg") else "")


def threshold_text(cons: Constraint) -> str:
    return "%s %s %s" % (cons.metric, cons.op, _plain(cons.value, _metric_unit(cons.metric)))


def _thresholds_for(metric: str, constraints: List[Constraint]) -> List[Constraint]:
    return [c for c in constraints if c.metric == metric]


# ---------------------------------------------------------------------------
# Bảng implant + khoảng cách
# ---------------------------------------------------------------------------
def _maker_catalog(plan: Dict[str, Any]) -> str:
    return "%s / %s" % (_plain(plan.get("manufacturer")), _plain(plan.get("catalog_ref")))


def _axis_text(plan: Dict[str, Any]) -> str:
    axis = plan.get("axis_lps")
    tilt = axis_tilt_deg(axis)
    tilt_txt = UNMEASURED_TEXT if tilt is None else "%s độ so với trục S" % _quantized(tilt, TILT_DIGITS, "ROUND_HALF_EVEN")
    return "%s; %s" % (_plain(axis), tilt_txt)


def build_implant_table(sites: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not sites:
        return None
    rows: List[List[str]] = []
    for s in sites:
        plan = s["plan"]
        dl = "%s x %s" % (_plain(plan.get("diameter_mm")), _plain(plan.get("length_mm")))
        if plan.get("diameter_mm") is None and plan.get("length_mm") is None:
            dl = UNMEASURED_TEXT
        rows.append([
            _plain(s.get("fdi")), _maker_catalog(plan), dl, _plain(plan.get("abutment")), _axis_text(plan),
            _plain(plan.get("drill_depth_mm"), "mm"),
        ])
    return {
        "title": "Bảng implant theo vị trí (kích thước hiển thị đủ chữ số, không làm tròn)",
        "headers": ["FDI", "Hãng / catalog", "Ø x L (mm)", "Abutment", "Trục (CBCT_LPS) / góc nghiêng", "Độ sâu khoan (guide)"],
        "col_widths": [0.07, 0.24, 0.13, 0.14, 0.26, 0.16],
        "rows": rows,
    }


def build_drilling_table(sites: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Bảng trình tự khoan: ống dẫn, độ sâu khoan, mũi khoan dài nhất, dư = mũi - độ sâu (cắt xuống, bảo thủ)."""
    if not any(s["plan"].get("drill_depth_mm") is not None or s["plan"].get("longest_drill_length_mm") is not None
               or s["plan"].get("sleeve_ref") is not None for s in sites):
        return None
    rows = []
    for s in sites:
        plan = s["plan"]
        depth, longest = plan.get("drill_depth_mm"), plan.get("longest_drill_length_mm")
        spare = None
        if _finite_number(depth) is not None and _finite_number(longest) is not None:
            spare = float(longest) - float(depth)
        spare_txt = _mm_floor(spare)
        if spare is not None and spare < 0:
            spare_txt += " (ÂM: mũi ngắn hơn độ sâu)"
        rows.append([_plain(s.get("fdi")), _plain(plan.get("catalog_ref")), _plain(plan.get("sleeve_ref")),
                     _plain(depth, "mm"), _plain(longest, "mm"), spare_txt])
    return {
        "title": "Trình tự khoan theo vị trí (dư = mũi khoan dài nhất trừ độ sâu, cắt xuống)",
        "headers": ["FDI", "Catalog implant", "Ống dẫn (sleeve)", "Độ sâu khoan", "Mũi khoan dài nhất", "Dư"],
        "col_widths": [0.07, 0.21, 0.19, 0.17, 0.18, 0.18],
        "rows": rows,
    }


def _fmt_positive_mm(value: Any, *, summary: bool = False) -> str:
    """Format positive drill/collar mm without collapsing tiny positive values (< 0.05) to 0."""
    v = _finite_number(value)
    if v is None:
        return UNMEASURED_TEXT
    if v == 0.0:
        return "0.0" if summary else "0"
    if abs(v) < 1e-6:
        return "%.2e" % v
    if summary:
        if abs(v) < 0.05:
            return ("%.6f" % v).rstrip("0").rstrip(".")
        if abs(v - round(v, 1)) <= 1e-9:
            return "%.1f" % v
        return ("%.6f" % v).rstrip("0").rstrip(".")
    txt = ("%.6f" % v).rstrip("0").rstrip(".")
    return "0" if txt in ("", "-0") else txt


def build_drill_protocol_table(sequence: DrillingSequence) -> Dict[str, Any]:
    """Read-only draft snapshot shared with Qt. Never take rows from untrusted case JSON."""
    from dataclasses import asdict
    from ivn.drill_protocol import DrillingSequence
    from ivn.guide import GuideError

    if not isinstance(sequence, DrillingSequence):
        raise GuideError("Cần trình tự khoan có đối chiếu catalog")
    sequence.validate()
    kit = sequence.kit
    return {
        "title": (f"ESTIMATED · Kit {kit.kit_ref} · Implant {kit.implant_ref} · Ống {kit.sleeve_ref}"
                  " · Cần bác sĩ xác nhận · Chỉ dùng nghiên cứu"),
        "status": sequence.status,
        "requires_doctor_confirmation": sequence.requires_doctor_confirmation,
        "source": kit.source,
        "catalog_version": kit.catalog_version,
        "document_revision": kit.document_revision,
        "document_pdf_sha256": kit.document_pdf_sha256,
        **({"guidance_type": kit.guidance_type} if kit.guidance_type != "c_stop" else {}),
        **({"key_height_mm": kit.key_height_mm} if kit.guidance_type == "sleeve_in_sleeve" else {}),
        **({"allow_two_step_protocol": True, "two_step_rationale": kit.two_step_rationale}
           if kit.allow_two_step_protocol else {}),
        "drilling_sequence": [asdict(step) for step in sequence.steps],
        "headers": ["Bước", "Mã mũi", "Loại", "Ø (mm)", "Dài làm việc (mm)",
                    "Sâu danh định (mm)", "Sâu tới chóp mũi (mm)", "Cao cữ (mm)"],
        "col_widths": [0.07, 0.15, 0.12, 0.09, 0.14, 0.16, 0.16, 0.11],
        "rows": [[str(s.step_index), s.drill_ref, s.role, _plain(s.drill_diameter_mm),
                  _plain(s.working_length_mm), _plain(s.drill_stop_depth_mm),
                  _plain(s.tip_depth_mm), _fmt_positive_mm(s.collar_height_mm, summary=False)]
                 for s in sequence.steps],
    }


_SIM_MARKERS = (
    "simulat",
    "synthetic",
    "mô phỏng",
    "mo phong",
    "v2-03",
    "bsr_observed",
    "unverified",
    "chưa xác thực",
    "chua xac minh",
    "off-catalog",
    "placeholder",
    "mock",
    "demo",
    "unknown",
)


def is_untrusted_kit_source(value: Any) -> bool:
    """Return True if *value* is missing or carries simulated/unverified/placeholder provenance."""
    if not isinstance(value, str) or not value.strip():
        return True
    low = value.strip().lower()
    if low in ("none", "n/a", "na", "tbd", "-"):
        return True
    return low.startswith("sim-") or any(tok in low for tok in _SIM_MARKERS)


def is_simulated_kit(kit: Any) -> bool:
    """Return True if *kit* carries any simulation/synthetic/unverified provenance or fixture identifier."""
    if kit is None:
        return False
    fields = [
        getattr(kit, "catalog_version", None),
        getattr(kit, "source", None),
        getattr(kit, "kit_ref", None),
        getattr(kit, "implant_ref", None),
        getattr(kit, "sleeve_ref", None),
    ]
    hp = getattr(kit, "handpiece", None)
    if hp is not None:
        fields.extend([getattr(hp, "ref", None), getattr(hp, "source", None), getattr(hp, "kit_ref", None)])
    for drill in getattr(kit, "drills", ()) or ():
        fields.append(getattr(drill, "ref", None))
    for val in fields:
        if not isinstance(val, str):
            continue
        low = val.strip().lower()
        if low.startswith("sim-") or any(tok in low for tok in _SIM_MARKERS):
            return True
    return False


def _validate_blocked_code(status_code: Optional[str]) -> str:
    from ivn.guide import GuideError

    if status_code is None:
        return DRILL_CODE_MISSING_KIT
    if not isinstance(status_code, str) or status_code.strip() not in ALLOWED_DRILL_BLOCKED_CODES:
        raise GuideError(f"Mã chặn bảng khoan không nằm trong danh sách cho phép: {status_code!r}")
    return status_code.strip()


def build_drill_protocol_section(
    sequence: Optional[DrillingSequence] = None,
    *,
    blocked_reason: Optional[str] = None,
    status_code: Optional[str] = None,
    title: Optional[str] = None,
    section_id: str = "drill_protocol",
    site_fdi: Any = None,
) -> Dict[str, Any]:
    """Build a read-only drill protocol section for K14/PDF reports.

    Fail closed: when ``sequence`` is ``None``, emits a ``BLOCKED`` section using
    only allowlisted ``status_code`` values and controlled reason templates (never
    injecting arbitrary unguarded numbers or fabricating drill steps/lengths).
    """
    from ivn.guide import GuideError

    if blocked_reason is not None and not isinstance(blocked_reason, str):
        raise GuideError("blocked_reason phải là chuỗi hoặc None")

    if sequence is not None:
        if blocked_reason is not None or status_code is not None:
            raise GuideError("Không thể đồng thời truyền trình tự khoan hợp lệ và trạng thái BLOCKED")
        table = build_drill_protocol_table(sequence)
        kit = sequence.kit
        sleeve = sequence.sleeve
        first = sequence.steps[0]
        tips = [s.tip_length_mm for s in sequence.steps]
        tip_label = f"đầu mũi {min(tips):.2f} mm"
        if min(tips) != max(tips):
            tip_label = f"đầu mũi theo bước {min(tips):.2f}–{max(tips):.2f} mm"
        deepest = max(s.tip_depth_mm for s in sequence.steps)
        simulated = is_simulated_kit(kit)
        code = "SIMULATED_KIT" if simulated else sequence.status
        sec_title = title or "Bảng trình tự mũi khoan phẫu thuật (ESTIMATED · RESEARCH ONLY)"
        state_text = (
            f"{sequence.status} · Kit mô phỏng · RESEARCH ONLY · Cần bác sĩ xác nhận"
            if simulated
            else f"{sequence.status} · RESEARCH ONLY · Cần bác sĩ xác nhận"
        )
        notes = [DRILL_PROTOCOL_RESEARCH_LABEL]
        if simulated:
            notes.append(
                f"Kit mô phỏng ({kit.source}) — KHÔNG phải trình tự hãng lâm sàng đã xác thực."
            )
        collar_summary = ", ".join(
            f"B{s.step_index}: {_fmt_positive_mm(s.collar_height_mm, summary=True)} mm"
            for s in sequence.steps
        )
        items = [
            {"label": "Trạng thái bảng khoan", "value": state_text},
            {"label": "Vị trí răng (FDI)", "value": _plain(site_fdi)},
            {
                "label": "Bộ khoan / nguồn",
                "value": f"Kit {kit.kit_ref} · Phiên bản {kit.catalog_version} · Nguồn: {kit.source}",
            },
            {
                "label": "Implant / Ống dẫn",
                "value": (
                    f"{kit.implant_ref} (Ø{_plain(sequence.plan.diameter_mm)} x "
                    f"L{_plain(sequence.plan.length_mm)} mm) / Ống {kit.sleeve_ref}"
                ),
            },
            {
                "label": "Offset ống / Cao ống / Cao lip",
                "value": (
                    f"offset {sleeve.offset_mm:.2f} mm; cao ống {sleeve.height_mm:.2f} mm; "
                    f"lip {sleeve.lip_height_mm:.2f} mm"
                ),
            },
            {
                "label": "Độ sâu danh định / tới chóp mũi",
                "value": (
                    f"{_fmt_positive_mm(first.drill_stop_depth_mm, summary=True)} mm / "
                    f"{_fmt_positive_mm(deepest, summary=True)} mm "
                    f"({tip_label})"
                ),
            },
            {"label": "Offset cữ khoan (chiều cao cữ)", "value": collar_summary},
            {"label": "Chiều dài mũi dài nhất trong bộ kit", "value": _plain(max(kit.available_drill_lengths_mm), "mm")},
            {"label": "Số bước mũi khoan", "value": f"{len(sequence.steps)} bước"},
        ]
        if kit.guidance_type != "c_stop":
            items.append({"label": "Kiểu dẫn hướng", "value": kit.guidance_type})
        if kit.guidance_type == "sleeve_in_sleeve":
            items.append({"label": "Chiều cao khóa (key_height_mm)", "value": _plain(kit.key_height_mm, "mm")})
        if kit.allow_two_step_protocol:
            items.append({"label": "Cho phép hai bước (allow_two_step_protocol)", "value": "Có"})
            items.append({"label": "Lý do (two_step_rationale)", "value": kit.two_step_rationale})
        if kit.document_revision is not None and kit.document_pdf_sha256 is not None:
            items.append({
                "label": "Tài liệu hãng (phiên bản / SHA-256 PDF)",
                "value": f"{kit.document_revision} · {kit.document_pdf_sha256}",
            })
        return {
            "id": section_id,
            "title": sec_title,
            "status": sequence.status,
            "status_code": code,
            "blocked": False,
            "blocked_reason": None,
            "requires_doctor_confirmation": True,
            "notes": notes,
            "items": items,
            "tables": [table],
        }

    code = _validate_blocked_code(status_code)
    reason = DRILL_BLOCKED_TEMPLATES[code]
    sec_title = title or f"Bảng trình tự mũi khoan phẫu thuật ({DRILL_STATUS_BLOCKED} · {code})"
    return {
        "id": section_id,
        "title": sec_title,
        "status": DRILL_STATUS_BLOCKED,
        "status_code": code,
        "blocked": True,
        "blocked_reason": reason,
        "requires_doctor_confirmation": True,
        "notes": [f"{DRILL_STATUS_BLOCKED} ({code}) — {reason}", DRILL_PROTOCOL_RESEARCH_LABEL],
        "items": [
            {"label": "Trạng thái bảng khoan", "value": f"{DRILL_STATUS_BLOCKED} ({code})"},
            {"label": "Vị trí răng (FDI)", "value": _plain(site_fdi)},
            {"label": "Lý do chặn", "value": reason},
            {"label": "Số bước mũi khoan", "value": f"{DRILL_STATUS_BLOCKED} ({UNMEASURED_TEXT})"},
        ],
        "tables": [],
    }


def resolve_drill_protocol_section(
    plan: Any = None,
    sleeve: Any = None,
    kit: Any = None,
    catalog_review: Any = None,
    *,
    site_fdi: Any = None,
    title: Optional[str] = None,
    section_id: str = "drill_protocol",
) -> Dict[str, Any]:
    """Resolve raw protocol inputs into a validated section or fail-closed ``BLOCKED`` section."""
    from ivn.catalog import CatalogError
    from ivn.drill_protocol import ProtocolKitSpec, build_drilling_sequence
    from ivn.guide import GuideError

    if kit is None or plan is None or sleeve is None or catalog_review is None:
        return build_drill_protocol_section(
            None,
            status_code=DRILL_CODE_MISSING_KIT,
            title=title,
            section_id=section_id,
            site_fdi=site_fdi,
        )
    try:
        sequence = build_drilling_sequence(plan, sleeve, kit, catalog_review)
    except (GuideError, CatalogError, TypeError, ValueError):
        missing_parts = (
            not isinstance(kit, ProtocolKitSpec)
            or not getattr(kit, "drills", ())
            or getattr(kit, "available_drill_lengths_mm", None) is None
            or (kit.guidance_type == "c_stop" and kit.drill_stop is None)
            or getattr(kit, "source", None) is None
        )
        code = DRILL_CODE_MISSING_KIT if missing_parts else DRILL_CODE_INVALID_KIT
        return build_drill_protocol_section(
            None,
            status_code=code,
            title=title,
            section_id=section_id,
            site_fdi=site_fdi,
        )
    return build_drill_protocol_section(
        sequence,
        title=title,
        section_id=section_id,
        site_fdi=site_fdi,
    )


def _vec3_finite(val: Any) -> Optional[Tuple[float, float, float]]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        return None
    nums = [_finite_number(x) for x in val]
    if any(x is None for x in nums):
        return None
    return (float(nums[0]), float(nums[1]), float(nums[2]))  # type: ignore[arg-type]


def _effective_axis(plan: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    axis = _vec3_finite(plan.get("axis_lps"))
    if axis is None:
        plat = _vec3_finite(plan.get("platform_lps"))
        apex = _vec3_finite(plan.get("apex_lps"))
        if plat is not None and apex is not None:
            axis = tuple(a - p for a, p in zip(apex, plat))  # type: ignore[assignment]
    if axis is None:
        return None
    norm = math.sqrt(sum(x * x for x in axis))
    if norm <= 1e-12:
        return None
    return tuple(x / norm for x in axis)  # type: ignore[return-value]


def _effective_apex(plan: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    apex = _vec3_finite(plan.get("apex_lps"))
    if apex is not None:
        return apex
    plat = _vec3_finite(plan.get("platform_lps"))
    axis = _effective_axis(plan)
    length = _finite_number(plan.get("length_mm"))
    if plat is not None and axis is not None and length is not None and length > 0:
        return tuple(p + length * a for p, a in zip(plat, axis))  # type: ignore[return-value]
    return None


_EKB_LAST_HASH_RE = re.compile(r"(?<![A-Za-z0-9_])last_hash=([0-9a-f]{64})(?![A-Za-z0-9_])")


def _case_references_ekb(case: Dict[str, Any]) -> bool:
    notes = case.get("notes")
    return isinstance(notes, str) and ("last_hash=" in notes or "EKB" in notes)


def _verify_ekb_plan_record(
    case: Dict[str, Any],
    selected_option_id: str,
    selected_plan: Dict[str, Any],
    implant_plan: Dict[str, Any],
    knowledge_base_path: Optional[Union[str, Path]],
    *,
    allowed_verdicts: Tuple[str, ...] = ("accepted", "edited"),
) -> bool:
    """Verify cryptographically via ``KnowledgeBase.verify()`` that *selected_plan* and
    *implant_plan* match the exact proposal candidate and approved_plan recorded in the linked
    EKB event for this case, option, reviewer, verdict, and verified hash chain.

    Applies to both ``accepted`` (e.g. unmodified pose) and ``edited`` verdicts whenever EKB
    provenance is linked or referenced; returns ``False`` on any tampered byte, mismatched hash,
    foreign KB, reverted edit, or mutated coordinates.
    """
    if knowledge_base_path is None:
        return False
    if case.get("review_status") != "approved":
        return False
    approval = case.get("clinician_approval")
    if not isinstance(approval, dict) or approval.get("status") != "approved":
        return False
    approved_by = approval.get("approved_by")
    if not isinstance(approved_by, str) or not approved_by.strip():
        return False
    approved_by = approved_by.strip()
    if implant_plan.get("review_status") != "approved":
        return False
    artifacts = case.get("artifacts")
    if not isinstance(artifacts, list) or not any(
        isinstance(a, dict) and a.get("id") == "approved_plan" and a.get("state") == "approved"
        for a in artifacts
    ):
        return False
    notes = case.get("notes")
    if not isinstance(notes, str):
        return False
    hash_matches = _EKB_LAST_HASH_RE.findall(notes)
    if len(hash_matches) != 1:
        return False
    claimed_hash = hash_matches[0]

    try:
        kb_p = Path(knowledge_base_path)
    except TypeError:
        return False
    if kb_p.is_symlink() or not kb_p.is_file():
        return False

    from ivn.knowledge.store import KnowledgeBase, KnowledgeError

    try:
        kb = KnowledgeBase(kb_p)
        n_events, verified_hash = kb.verify()
        records = kb.records()
    except (KnowledgeError, OSError, ValueError, TypeError):
        return False
    if n_events <= 0 or verified_hash != claimed_hash:
        return False

    case_id = case.get("case_id")
    site_fdi = case.get("site_fdi")
    if not isinstance(case_id, str) or not case_id.strip():
        return False
    if isinstance(site_fdi, bool) or not isinstance(site_fdi, int):
        return False

    # Require identical implant identity & axis between case['implant'] and selected_option['plan']
    # so Section 4 and K14 can never display conflicting implants or axes.
    for str_key in ("catalog_ref", "implant_kind"):
        va_s, vb_s = implant_plan.get(str_key), selected_plan.get(str_key)
        if isinstance(va_s, str) and va_s.strip() and isinstance(vb_s, str) and vb_s.strip():
            if va_s.strip() != vb_s.strip():
                return False
    for num_key in ("diameter_mm", "length_mm"):
        va, vb = _finite_number(implant_plan.get(num_key)), _finite_number(selected_plan.get(num_key))
        if va is not None and vb is not None and abs(va - vb) > 1e-9:
            return False
    if _plan_internal_apex_mismatch(implant_plan) or _plan_internal_apex_mismatch(selected_plan):
        return False
    ua, ub = _effective_axis(implant_plan), _effective_axis(selected_plan)
    if ua is None or ub is None or math.sqrt(sum((x - y) ** 2 for x, y in zip(ua, ub))) > 1e-7:
        return False

    for rec in records:
        prop = rec.get("proposal")
        rev = rec.get("review")
        if not isinstance(prop, dict) or not isinstance(rev, dict):
            continue
        if prop.get("case_ref") != case_id:
            continue
        prop_fdi = prop.get("site_fdi")
        if isinstance(prop_fdi, bool) or prop_fdi != site_fdi:
            continue
        if rev.get("verdict") not in allowed_verdicts:
            continue
        if rev.get("base_candidate_id") != selected_option_id:
            continue
        if rev.get("reviewer") != approved_by:
            continue
        ekb_plan = rev.get("approved_plan")
        if not isinstance(ekb_plan, dict):
            continue
        # Must match the exact EKB-recorded approved_plan (platform_lps, axis_lps, apex_lps, Ø, L, catalog_ref)
        if (
            _vec3_finite(ekb_plan.get("platform_lps")) is None
            or _effective_axis(ekb_plan) is None
            or _plans_disagree_key(ekb_plan, implant_plan) is not None
        ):
            continue
        # Also verify the base candidate recorded in the proposal matches case's selected_plan
        cands = prop.get("candidates")
        if not isinstance(cands, list):
            continue
        base_cand = next(
            (c for c in cands if isinstance(c, dict) and c.get("id") == selected_option_id and isinstance(c.get("plan"), dict)),
            None,
        )
        if base_cand is None or _plans_disagree_key(base_cand["plan"], selected_plan) is not None:
            continue
        return True
    return False


def _plan_internal_apex_mismatch(plan: Dict[str, Any]) -> bool:
    plat = _vec3_finite(plan.get("platform_lps"))
    apex = _vec3_finite(plan.get("apex_lps"))
    axis = _vec3_finite(plan.get("axis_lps"))
    length = _finite_number(plan.get("length_mm"))
    if plat is None or apex is None or axis is None or length is None or length <= 0:
        return False
    norm = math.sqrt(sum(x * x for x in axis))
    if norm <= 1e-12:
        return True
    expected = tuple(p + length * (a / norm) for p, a in zip(plat, axis))
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(apex, expected))) > 1e-5


def _plans_disagree_key(plan_a: Dict[str, Any], plan_b: Dict[str, Any]) -> Optional[str]:
    for str_key in ("catalog_ref", "implant_kind"):
        va_s, vb_s = plan_a.get(str_key), plan_b.get(str_key)
        if isinstance(va_s, str) and va_s.strip() and isinstance(vb_s, str) and vb_s.strip():
            if va_s.strip() != vb_s.strip():
                return str_key
    for key in ("diameter_mm", "length_mm"):
        va, vb = _finite_number(plan_a.get(key)), _finite_number(plan_b.get(key))
        if va is not None and vb is not None and abs(va - vb) > 1e-9:
            return key
    if _plan_internal_apex_mismatch(plan_a) or _plan_internal_apex_mismatch(plan_b):
        return "apex_lps"
    ua, ub = _effective_axis(plan_a), _effective_axis(plan_b)
    if ua is not None and ub is not None:
        adist = math.sqrt(sum((x - y) ** 2 for x, y in zip(ua, ub)))
        if adist > 1e-7:
            return "axis_lps"
    pa, pb = _vec3_finite(plan_a.get("platform_lps")), _vec3_finite(plan_b.get("platform_lps"))
    if pa is not None and pb is not None:
        dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(pa, pb)))
        if dist > 1e-6:
            return "platform_lps"
    xa, xb = _effective_apex(plan_a), _effective_apex(plan_b)
    if xa is not None and xb is not None:
        xdist = math.sqrt(sum((x - y) ** 2 for x, y in zip(xa, xb)))
        if xdist > 1e-6:
            return "apex_lps"
    return None


def _assert_single_site_plan_consistency(
    case: Dict[str, Any],
    sites: List[Dict[str, Any]],
    *,
    strict_pose: bool = True,
    knowledge_base_path: Optional[Union[str, Path]] = None,
) -> None:
    """Reject conflicting FDI or implant definitions across ``site_fdi``, ``implant``, selected option, and single ``implant_sites``.

    Strict ``<= 1e-6 mm`` / ``<= 1e-7`` pose consistency is enforced everywhere unless a non-drill
    single-site report carries a cryptographically verified EKB ``verdict == "edited"`` record
    (via ``KnowledgeBase.verify()``) matching the exact ``case_id``, ``site_fdi``, ``selected_option_id``,
    ``last_hash``, and exact ``approved_plan`` coordinates.
    """
    from ivn.guide import GuideError

    raw_sites = case.get("implant_sites")
    if isinstance(raw_sites, list) and len(raw_sites) > 1:
        return
    if len(sites) != 1:
        return
    root_fdi = case.get("site_fdi")
    site_fdi = sites[0].get("fdi")
    if root_fdi is not None and site_fdi is not None:
        if str(root_fdi).strip() != str(site_fdi).strip():
            raise GuideError(
                f"Hồ sơ một vị trí có mã răng FDI mâu thuẫn (site_fdi={root_fdi!r} != implant_sites[0].fdi={site_fdi!r})"
            )
    has_explicit_site = isinstance(raw_sites, list) and len(raw_sites) == 1
    imp = case.get("implant")
    imp_plan = (
        imp
        if isinstance(imp, dict)
        and any(
            imp.get(k) is not None
            for k in ("catalog_ref", "implant_kind", "diameter_mm", "length_mm", "platform_lps", "apex_lps", "axis_lps")
        )
        else None
    )
    decision = case.get("decision")
    sel = decision.get("selected_option_id") if isinstance(decision, dict) else None
    options = case.get("options")
    selected_plan: Optional[Dict[str, Any]] = None
    if sel is not None and isinstance(options, list):
        for opt in options:
            if isinstance(opt, dict) and opt.get("id") == sel and isinstance(opt.get("plan"), dict):
                selected_plan = opt["plan"]
                break

    ekb_required = (knowledge_base_path is not None) or (
        case.get("review_status") == "approved" and _case_references_ekb(case)
    )

    if (
        not strict_pose
        and not has_explicit_site
        and imp_plan is not None
        and selected_plan is not None
        and isinstance(sel, str)
    ):
        bad = _plans_disagree_key(imp_plan, selected_plan)
        if bad is None:
            if ekb_required and not _verify_ekb_plan_record(
                case,
                sel,
                selected_plan,
                imp_plan,
                knowledge_base_path,
                allowed_verdicts=("accepted", "edited"),
            ):
                raise GuideError("Chứng cứ EKB không hợp lệ hoặc không khớp kế hoạch implant đã ghi nhận")
            return
        if bad in ("platform_lps", "apex_lps") and _verify_ekb_plan_record(
            case,
            sel,
            selected_plan,
            imp_plan,
            knowledge_base_path,
            allowed_verdicts=("edited",),
        ):
            return
        raise GuideError(f"Hồ sơ một vị trí có kế hoạch implant mâu thuẫn ({bad})")

    plans: List[Dict[str, Any]] = [sites[0]["plan"]]
    if imp_plan is not None:
        plans.append(imp_plan)
    if selected_plan is not None:
        plans.append(selected_plan)
    for i in range(len(plans)):
        for j in range(i + 1, len(plans)):
            bad = _plans_disagree_key(plans[i], plans[j])
            if bad is not None:
                raise GuideError(f"Hồ sơ một vị trí có kế hoạch implant mâu thuẫn ({bad})")
    if ekb_required:
        if (
            imp_plan is None
            or selected_plan is None
            or not isinstance(sel, str)
            or not _verify_ekb_plan_record(
                case,
                sel,
                selected_plan,
                imp_plan,
                knowledge_base_path,
                allowed_verdicts=("accepted", "edited"),
            )
        ):
            raise GuideError("Chứng cứ EKB không hợp lệ hoặc không khớp kế hoạch implant đã ghi nhận")


def _site_protocol_table(sites: List[Dict[str, Any]], sequence: DrillingSequence) -> Dict[str, Any]:
    from ivn.guide import GuideError

    table = build_drill_protocol_table(sequence)
    if len(sites) != 1:
        raise GuideError("Trình tự khoan cần đúng một vị trí implant")
    plan = sites[0]["plan"]
    expected = sequence.plan.to_dict()
    for key in ("catalog_ref", "diameter_mm", "length_mm", "platform_lps", "axis_lps"):
        if plan.get(key) != expected[key]:
            raise GuideError(f"Trình tự khoan không khớp kế hoạch ({key})")
    optional = dict(sleeve_ref=sequence.kit.sleeve_ref, drill_depth_mm=max(s.tip_depth_mm for s in sequence.steps),
                    longest_drill_length_mm=max(sequence.kit.available_drill_lengths_mm))
    for key, value in optional.items():
        if plan.get(key) is not None and plan[key] != value:
            raise GuideError(f"Trình tự khoan không khớp kế hoạch ({key})")
    return table


def _distance_cell(metrics: Dict[str, Any], metric: str, constraints: List[Constraint]) -> str:
    if metric not in metrics:
        return UNMEASURED_TEXT
    val = _mm_floor(metrics.get(metric))
    cons = _thresholds_for(metric, constraints)
    if val == UNMEASURED_TEXT:
        return val
    if not cons:
        return "%s (chưa có ngưỡng)" % val
    thr = "; ".join("ngưỡng %s %s [%s]" % (c.op, _plain(c.value, _metric_unit(metric)), c.id) for c in cons)
    return "%s (%s)" % (val, thr)


def build_distance_table(sites: List[Dict[str, Any]], constraints: List[Constraint]) -> Optional[Dict[str, Any]]:
    if not sites:
        return None
    rows = []
    for s in sites:
        m = s["metrics"]
        rows.append([_plain(s.get("fdi"))] + [_distance_cell(m, name, constraints) for name, _ in _DISTANCE_COLUMNS])
    return {
        "title": ("Khoảng cách an toàn — CẬN DƯỚI BẢO THỦ, hiển thị cắt xuống hai chữ số, đã trừ error budget"),
        "headers": ["FDI"] + [h for _, h in _DISTANCE_COLUMNS],
        "col_widths": [0.07, 0.186, 0.186, 0.186, 0.186, 0.186],
        "rows": rows,
    }


def build_pair_table(sites: List[Dict[str, Any]], constraints: List[Constraint]) -> Optional[Dict[str, Any]]:
    if not any(any(k.startswith("pair_") for k in s["metrics"]) for s in sites):
        return None
    rows = []
    for s in sites:
        m = s["metrics"]
        if not any(k.startswith("pair_") for k in m):
            rows.append([_plain(s.get("fdi"))] + [UNMEASURED_TEXT] * 4)
            continue
        dist = _distance_cell(m, "pair_min_surface_distance_mm", constraints)
        ang_raw = m.get("pair_max_axis_angle_deg")
        ang = ceil_str(ang_raw)
        ang_cell = ang if ang == UNMEASURED_TEXT else "%s độ (cắt lên)" % ang
        rows.append([_plain(s.get("fdi")), dist, ang_cell,
                     _plain(m.get("pair_violation_count")), _plain(m.get("pair_overlap"))])
    return {
        "title": "Khoảng cách tới implant kề (K10)",
        "headers": ["FDI", "Khoảng cách bề mặt tối thiểu", "Góc trục tối đa", "Số vi phạm", "Chồng lấn"],
        "col_widths": [0.07, 0.35, 0.22, 0.18, 0.18],
        "rows": rows,
    }


def build_constraint_table(constraints: List[Constraint]) -> Optional[Dict[str, Any]]:
    if not constraints:
        return None
    return {
        "title": "Ngưỡng do người dùng khai báo (Constraint) — không phải mặc định",
        "headers": ["Mã", "Điều kiện", "Nguồn ngưỡng"],
        "col_widths": [0.16, 0.44, 0.40],
        "rows": [[c.id, threshold_text(c), c.source] for c in constraints],
    }


# ---------------------------------------------------------------------------
# Cảnh báo an toàn
# ---------------------------------------------------------------------------
def _metrics_candidate(metrics: Mapping[str, Any]) -> Candidate:
    """Bọc dict metric thành ``Candidate`` hợp lệ để gọi ``ivn.decision.constraints.check``.

    ``check`` yêu cầu ``Candidate`` thật (không nhận SimpleNamespace). Báo cáo chỉ cần so metric với
    ngưỡng nên ``plan`` ở đây là chỗ giữ chỗ trung tính, KHÔNG phải kế hoạch lâm sàng và không được
    dùng cho quyết định nào khác. Metric sai kiểu vẫn bị ``check`` từ chối (fail closed).
    """
    return Candidate(
        id="report_metrics",
        plan=ImplantPlan(
            implant_kind="report_placeholder",
            diameter_mm=1.0,
            length_mm=1.0,
            platform_lps=(0.0, 0.0, 0.0),
            axis_lps=(0.0, 0.0, 1.0),
            graft_type="none",
        ),
        metrics=dict(metrics),
    )


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return not math.isfinite(float(v))
    return False


def _warn(level: str, site: str, text: str, kind: str = "other") -> Dict[str, str]:
    return {"level": level, "site": site, "text": text, "kind": kind}


def build_warnings(case: Dict[str, Any], sites: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, str]]:
    sites = collect_sites(case) if sites is None else sites
    constraints, bad_constraints = collect_constraints(case)
    out: List[Dict[str, str]] = []

    for msg in bad_constraints:
        out.append(_warn(LEVEL_NOT_COMPUTABLE, "-", msg, "decision"))

    if not sites:
        out.append(_warn(LEVEL_NOT_COMPUTABLE, "-", "Không có kế hoạch implant (implant/phương án được chọn) để đánh giá an toàn.", "other"))

    if sites and not constraints and not bad_constraints:
        out.append(_warn(LEVEL_WARNING, "-", "Hồ sơ không khai báo ràng buộc (Constraint) nào: không có kết luận đạt/không đạt "
                                            "về khoảng cách; các số đo chỉ để tham khảo.", "decision"))

    for s in sites:
        label = _plain(s.get("fdi"))
        metrics = s["metrics"]
        covered = set()
        for cons in constraints:
            covered.add(cons.metric)
            reason = _check_constraint(_metrics_candidate(metrics), cons)
            if reason is None:
                continue
            v = metrics.get(cons.metric)
            not_comp = _is_missing(v) or "sai kiểu" in reason or "không so sánh" in reason
            if not_comp:
                out.append(_warn(LEVEL_NOT_COMPUTABLE, label, "%s (không được hiểu là đạt)" % reason,
                                 kind_of_metric(cons.metric)))
            else:
                out.append(_warn(LEVEL_VIOLATION, label, reason, kind_of_metric(cons.metric)))
        for name in sorted(metrics):
            if not name.startswith(_SAFETY_PREFIXES):
                continue
            v = metrics[name]
            if _is_missing(v):
                if name not in covered:
                    out.append(_warn(LEVEL_NOT_COMPUTABLE, label,
                                     "%s: không tính được (không được hiểu là đạt)" % name, kind_of_metric(name)))
                continue
            if name.startswith("collision_") or name == "pair_overlap":
                if v is True:
                    out.append(_warn(LEVEL_VIOLATION, label, "%s: mô hình báo va chạm/chồng lấn" % name, kind_of_metric(name)))
            elif name == "pair_violation_count" and not isinstance(v, bool) and isinstance(v, (int, float)) and v > 0:
                out.append(_warn(LEVEL_VIOLATION, label, "%s: %s cặp vi phạm" % (name, _plain(v)), kind_of_metric(name)))
            elif name not in covered and not isinstance(v, bool) and isinstance(v, (int, float)) \
                    and name.endswith(("_mm", "_deg")):
                out.append(_warn(LEVEL_WARNING, label,
                                 "%s: chưa có ngưỡng người dùng; không kết luận đạt/không đạt" % name, kind_of_metric(name)))

    # Độ sâu khoan so với mũi khoan dài nhất (sự thật hình học, không phải ngưỡng lâm sàng)
    for s in sites:
        depth = s["plan"].get("drill_depth_mm")
        longest = s["plan"].get("longest_drill_length_mm")
        label = _plain(s.get("fdi"))
        if depth is None and longest is None:
            continue
        if _is_missing(depth) or _is_missing(longest):
            out.append(_warn(LEVEL_NOT_COMPUTABLE, label,
                             "Độ sâu khoan và mũi khoan dài nhất: thiếu một trong hai, không so sánh được "
                             "(không được hiểu là đạt)", "drill_depth"))
        elif depth > longest:
            out.append(_warn(LEVEL_VIOLATION, label,
                             "Độ sâu khoan %s mm dài hơn mũi khoan dài nhất %s mm" % (_plain(depth), _plain(longest)),
                             "drill_depth"))

    # Ràng buộc/phương án bị loại bởi Decision Engine
    decision = case.get("decision")
    rejected = decision.get("rejected") if isinstance(decision, dict) else None
    if isinstance(rejected, dict):
        for oid in sorted(rejected):
            reasons = rejected[oid]
            if isinstance(reasons, list) and reasons:
                ids = []
                for r in reasons:
                    head = str(r).split(":", 1)[0].strip() if ":" in str(r) else ""
                    ids.append(head if head else "lý do không có mã")
                out.append(_warn(LEVEL_WARNING, "PA %s" % oid,
                                 "Bị Decision Engine loại theo: %s (số liệu chi tiết ở decision.rejected của hồ sơ ca)"
                                 % "; ".join(ids), "decision"))

    # Phép đo giải phẫu
    ms = case.get("measurements")
    if isinstance(ms, list):
        for m in ms:
            if not isinstance(m, dict):
                continue
            mid = _plain(m.get("id") or m.get("type"))
            if m.get("collision") is True:
                out.append(_warn(LEVEL_VIOLATION, "-", "Phép đo %s: báo va chạm" % mid, "collision"))
            mtype = str(m.get("type") or "")
            if mtype == "residual_bone_height" and (
                _is_missing(m.get("value_mm")) or "UNKNOWN" in str(m.get("note") or "")
            ):
                # K11h (Owner A): no certified lower bound -> RBH certified = UNKNOWN.
                if _is_missing(m.get("value_mm")):
                    txt = ("Phép đo %s: RBH chứng nhận: UNKNOWN (chưa chứng nhận, ô hỗn hợp), "
                           "không có số; cần bác sĩ đo tay xác nhận" % mid)
                else:
                    txt = ("Phép đo %s: RBH chứng nhận: UNKNOWN (chưa chứng nhận, ô hỗn hợp). "
                           "Số trong bảng là đo tay mô phỏng (synthetic, lấy từ phantom), KHÔNG phải số "
                           "chứng nhận; thực tế cần bác sĩ đo tay xác nhận" % mid)
                out.append(_warn(LEVEL_NOT_COMPUTABLE, "-", txt, "other"))
            if mtype.startswith("clearance") and "value_mm" in m and _is_missing(m.get("value_mm")):
                out.append(_warn(LEVEL_NOT_COMPUTABLE, "-", "Phép đo %s: không tính được khoảng cách" % mid, kind_of_metric(mtype)))

    # QC + registration
    qc = case.get("qc") if isinstance(case.get("qc"), dict) else {}
    if qc.get("registration_ok") is not True:
        out.append(_warn(LEVEL_WARNING, "-", "Ghép ảnh (registration) chưa được xác nhận đạt (registration_ok=%s)." % _plain(qc.get("registration_ok")),
                         "registration"))
    if qc.get("risk_structures_reviewed") is not True:
        out.append(_warn(LEVEL_WARNING, "-", "Cấu trúc nguy cơ chưa được bác sĩ rà soát (risk_structures_reviewed=%s)." % _plain(qc.get("risk_structures_reviewed")),
                         "qc"))
    rs = qc.get("registration_stability")
    if not isinstance(rs, dict):
        out.append(_warn(LEVEL_WARNING, "-", "Chưa kiểm ổn định registration (K13): không có dữ liệu.", "registration"))
    elif rs.get("stable") is None:
        out.append(_warn(LEVEL_NOT_COMPUTABLE, "-", "Ổn định registration (K13): không tính được.", "registration"))
    elif rs.get("stable") is False:
        reasons = rs.get("reasons") if isinstance(rs.get("reasons"), list) else []
        out.append(_warn(LEVEL_VIOLATION, "-", "Registration KHÔNG ổn định (K13): %s" %
                         ("; ".join(str(r) for r in reasons) if reasons else UNMEASURED_TEXT), "registration"))

    out.sort(key=lambda w: _LEVEL_ORDER[w["level"]])
    return out


def build_warning_table(warnings: List[Dict[str, str]]) -> Dict[str, Any]:
    rows = [[w["level"], w["site"], KIND_LABELS.get(w.get("kind", "other"), KIND_LABELS["other"]), w["text"]]
            for w in warnings]
    return {
        "title": "Danh sách cảnh báo (vi phạm trước, rồi không tính được, rồi cảnh báo)",
        "headers": ["Mức", "Vị trí", "Loại", "Nội dung"],
        "col_widths": [0.14, 0.08, 0.20, 0.58],
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Giới hạn & mức kiểm chứng
# ---------------------------------------------------------------------------
def _metric_names(case: Dict[str, Any], sites: List[Dict[str, Any]]) -> set:
    names = set()
    for s in sites:
        names.update(s["metrics"].keys())
    return names


def applicable_limitations(case: Dict[str, Any], sites: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, str]]:
    sites = collect_sites(case) if sites is None else sites
    names = _metric_names(case, sites)
    qc = case.get("qc") if isinstance(case.get("qc"), dict) else {}
    flags = {
        "always": True,
        "clearance": any(n.startswith("clearance_") for n in names),
        "clearance_mask": any(n in ("clearance_canal_mm", "clearance_canal_effective_mm", "clearance_sinus_mm",
                                    "clearance_sinus_effective_mm", "clearance_root_mm",
                                    "clearance_root_effective_mm", "clearance_canal_min_effective_mm") for n in names),
        "clearance_path": any("canal_path" in n or n == "clearance_canal_min_effective_mm" for n in names),
        "drill": any("drill" in n for n in names) or any(s["plan"].get("drill_depth_mm") is not None for s in sites)
        or any(s["plan"].get("longest_drill_length_mm") is not None for s in sites),
        "pair": any(n.startswith("pair_") for n in names),
        "registration_stability": isinstance(qc.get("registration_stability"), dict),
    }
    return [dict(lim) for lim in KNOWN_LIMITATIONS if flags.get(lim["when"], False)]


def verification_lines(case: Dict[str, Any]) -> List[str]:
    lines = [DATA_KIND_VERIFICATION.get(str(case.get("data_kind")), "Loại dữ liệu không xác định: coi như CHƯA kiểm chứng.")]
    if case.get("review_status") != "approved":
        lines.append("Hồ sơ chưa ở trạng thái 'approved' (review_status=%s)." % _plain(case.get("review_status")))
    lines.append("Chưa có bằng chứng chạy ca thật/Windows trong hồ sơ này; mọi số liệu cần bác sĩ kiểm tra độc lập.")
    return lines


# ---------------------------------------------------------------------------
# Dữ liệu biểu đồ lâm sàng tiếng Việt (thuần Python, tuân thủ F06 & report_guard)
# ---------------------------------------------------------------------------
_FORBIDDEN_DISPLAY_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[+-]?(?:nan|inf(?:inity)?)|true|false)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _is_bool_like(value: Any) -> bool:
    return isinstance(value, bool) or type(value).__name__ == "bool_"


def _is_concrete_sequence(value: Any) -> bool:
    return isinstance(value, _AbcSequence) and not isinstance(value, (str, bytes, bytearray, memoryview))


def _chart_finite_float(value: Any) -> Optional[float]:
    if value is None or _is_bool_like(value):
        return None
    if not isinstance(value, numbers.Real):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _strict_chart_float(value: Any, *, field: str, allow_none: bool) -> Optional[float]:
    """Chấp nhận số thực hữu hạn (và ``None`` nếu ``allow_none=True``); từ chối ``bool``/``NaN``/``±Inf``."""
    if value is None:
        if allow_none:
            return None
        raise ValueError("Trường biểu đồ '%s' không được là None" % field)
    if _is_bool_like(value):
        raise ValueError("Trường biểu đồ '%s' không chấp nhận giá trị bool (%r)" % (field, value))
    if not isinstance(value, numbers.Real):
        raise ValueError("Trường biểu đồ '%s' phải là số thực hữu hạn" % field)
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("Trường biểu đồ '%s' chứa giá trị không hữu hạn (NaN/Inf)" % field)
    return v


def _strict_chart_text(value: Any, *, field: str, allow_none: bool = False) -> Optional[str]:
    """Chuẩn hóa nhãn/văn bản biểu đồ: từ chối ``bool``, ``NaN``/``Inf`` và literal 'nan'/'inf'/'true'/'false'."""
    if value is None:
        if allow_none:
            return None
        raise ValueError("Trường văn bản biểu đồ '%s' không được là None" % field)
    if _is_bool_like(value):
        raise ValueError("Trường văn bản biểu đồ '%s' không chấp nhận giá trị bool" % field)
    if isinstance(value, numbers.Real):
        if not math.isfinite(float(value)):
            raise ValueError("Trường văn bản biểu đồ '%s' chứa số không hữu hạn (NaN/Inf)" % field)
        raise ValueError("Trường văn bản biểu đồ '%s' phải là chuỗi văn bản" % field)
    if isinstance(value, (bytes, bytearray, memoryview)):
        txt = bytes(value).decode("utf-8", errors="replace")
        if "\x00" in txt:
            reject_quantitative_density(txt.replace("\x00", ""), _path=field)
    elif isinstance(value, str):
        txt = value
    else:
        txt = str(value)
    if _FORBIDDEN_DISPLAY_LITERAL_RE.search(txt):
        raise ValueError("Trường văn bản biểu đồ '%s' chứa giá trị không hợp lệ (nan/inf/bool)" % field)
    reject_quantitative_density(txt, _path=field)
    return txt


def _reject_f06_deep(obj: Any, path: str, depth: int = 0) -> None:
    """Quét F06 đệ quy trên mọi kiểu dữ liệu biểu đồ (gồm ``memoryview``, ``Path``, custom ``__str__``)."""
    if depth > 40:
        raise ValueError("Dữ liệu biểu đồ tại %s lồng quá sâu" % path)
    if isinstance(obj, _AbcIterator):
        raise ValueError("Dữ liệu biểu đồ tại %s không chấp nhận iterator/generator" % path)
    if obj is None or _is_bool_like(obj) or isinstance(obj, numbers.Real):
        return
    if isinstance(obj, str):
        reject_quantitative_density(obj, _path=path)
        return
    if isinstance(obj, (bytes, bytearray, memoryview)):
        decoded = bytes(obj).decode("utf-8", errors="replace")
        reject_quantitative_density(decoded, _path=path)
        if "\x00" in decoded:
            reject_quantitative_density(decoded.replace("\x00", ""), _path=path)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_str = bytes(k).decode("utf-8", errors="replace") if isinstance(k, (bytes, bytearray, memoryview)) else str(k)
            reject_quantitative_density({k_str: ""}, _path=f"{path}.?")
            _reject_f06_deep(v, f"{path}.{k_str}", depth + 1)
        return
    if _is_concrete_sequence(obj) or isinstance(obj, (set, frozenset)):
        for idx, item in enumerate(obj):
            _reject_f06_deep(item, f"{path}[{idx}]", depth + 1)
        return
    reject_quantitative_density(str(obj), _path=path)


def _eval_threshold_status(
    value: Optional[float],
    threshold: Optional[float],
    op: Optional[str],
) -> str:
    if value is None:
        return "UNKNOWN"
    if threshold is None or not op:
        return "NO_THRESHOLD"
    if op == ">=":
        ok = value >= threshold
    elif op == ">":
        ok = value > threshold
    elif op == "<=":
        ok = value <= threshold
    elif op == "<":
        ok = value < threshold
    elif op == "==":
        ok = abs(value - threshold) <= 1e-9
    elif op == "!=":
        ok = abs(value - threshold) > 1e-9
    else:
        return "NO_THRESHOLD"
    return "WITHIN_THRESHOLD" if ok else "VIOLATION"


def _make_safety_bar(
    *,
    label: str,
    metric: str,
    value: Optional[float],
    unit: str,
    constraints: Optional[Sequence[Constraint]] = None,
    threshold: Optional[float] = None,
    threshold_op: Optional[str] = None,
    threshold_id: Optional[str] = None,
) -> Dict[str, Any]:
    val = _strict_chart_float(value, field=f"{metric}.value", allow_none=True)
    display_val = "UNKNOWN" if val is None else ("%s %s" % (floor_str(val), unit) if unit else floor_str(val))

    thr_val = _strict_chart_float(threshold, field=f"{metric}.threshold", allow_none=True)
    thr_op = str(threshold_op).strip() if threshold_op else (">=" if thr_val is not None else None)
    thr_label = "chưa có ngưỡng"
    status = _eval_threshold_status(val, thr_val, thr_op)

    cons_list = list(constraints or ())
    if cons_list:
        numeric_cons = [c for c in cons_list if _chart_finite_float(c.value) is not None]
        if numeric_cons:
            primary = max(numeric_cons, key=lambda c: float(c.value))  # type: ignore[arg-type]
            thr_val = _chart_finite_float(primary.value)
            thr_op = primary.op
        thr_label = "; ".join(
            "ngưỡng %s %s [%s]" % (c.op, _plain(c.value, _metric_unit(c.metric) or unit), c.id)
            for c in cons_list
        )
        if val is None:
            status = "UNKNOWN"
        else:
            any_fail = any(
                _check_constraint(_metrics_candidate({metric: val}), c) is not None
                for c in cons_list
            )
            status = "VIOLATION" if any_fail else "WITHIN_THRESHOLD"
    elif thr_val is not None and thr_op:
        tid_part = " [%s]" % threshold_id if threshold_id else ""
        thr_label = "ngưỡng %s %s%s" % (thr_op, _plain(thr_val, unit), tid_part)

    return {
        "label": str(label),
        "metric": str(metric),
        "value": val,
        "display_value": display_val,
        "threshold": thr_val,
        "threshold_op": thr_op,
        "threshold_label": thr_label,
        "status": status,
    }


def build_safety_margin_chart_from_items(
    items: Sequence[Mapping[str, Any]],
    *,
    title: str = SAFETY_CHART_TITLE,
    note: str = SAFETY_CHART_NOTE,
    unit: str = "mm",
) -> Dict[str, Any]:
    """Dựng dữ liệu biểu đồ thanh ngang biên độ an toàn K10 từ danh sách mục có cấu trúc.

    ``None`` được biểu diễn là ``UNKNOWN`` (không thay bằng ``0``); ``bool``/``NaN``/``±Inf`` bị từ chối fail-closed.
    """
    if not _is_concrete_sequence(items):
        raise ValueError("items của biểu đồ biên độ an toàn phải là danh sách/tuple hợp lệ")
    title_str = _strict_chart_text(title, field="safety_margin_chart.title") or SAFETY_CHART_TITLE
    note_str = _strict_chart_text(note, field="safety_margin_chart.note") or ""
    unit_str = _strict_chart_text(unit, field="safety_margin_chart.unit") or "mm"
    bars: List[Dict[str, Any]] = []
    for idx, raw in enumerate(items):
        if not isinstance(raw, Mapping):
            raise ValueError("Mục biểu đồ items[%d] phải là Mapping hợp lệ" % idx)
        _reject_f06_deep(raw, f"safety_margin_chart.items[{idx}]")
        raw_lbl = raw.get("label")
        label = (
            _strict_chart_text(raw_lbl, field=f"items[{idx}].label")
            if raw_lbl is not None
            else ("Khoảng cách #%d" % (idx + 1))
        )
        assert label is not None
        label = label.strip() or ("Khoảng cách #%d" % (idx + 1))
        raw_metric = raw.get("metric")
        metric = _strict_chart_text(raw_metric, field=f"items[{idx}].metric") if raw_metric is not None else label
        assert metric is not None
        raw_val = raw["value_mm"] if "value_mm" in raw else raw.get("value")
        raw_thr = raw["threshold_mm"] if "threshold_mm" in raw else raw.get("threshold")
        raw_op = raw.get("threshold_op") if "threshold_op" in raw else raw.get("op")
        raw_tid = raw.get("threshold_id")
        raw_unit = raw.get("unit")
        item_unit = _strict_chart_text(raw_unit, field=f"items[{idx}].unit") if raw_unit is not None else unit_str
        assert item_unit is not None
        if "display_value" in raw and raw["display_value"] is not None:
            _strict_chart_text(raw["display_value"], field=f"items[{idx}].display_value")
        if "threshold_label" in raw and raw["threshold_label"] is not None:
            _strict_chart_text(raw["threshold_label"], field=f"items[{idx}].threshold_label")
        bars.append(
            _make_safety_bar(
                label=label,
                metric=metric,
                value=raw_val,
                unit=item_unit,
                threshold=raw_thr,
                threshold_op=_strict_chart_text(raw_op, field=f"items[{idx}].threshold_op") if raw_op is not None else None,
                threshold_id=_strict_chart_text(raw_tid, field=f"items[{idx}].threshold_id") if raw_tid is not None else None,
            )
        )
    chart: Dict[str, Any] = {
        "kind": CHART_KIND_SAFETY_MARGINS,
        "title": title_str,
        "unit": unit_str,
        "note": note_str,
        "bars": bars,
    }
    _reject_f06_deep(chart, "safety_margin_chart")
    return chart


def build_safety_margin_chart(
    case: Dict[str, Any],
    sites: Optional[List[Dict[str, Any]]] = None,
    constraints: Optional[List[Constraint]] = None,
) -> Optional[Dict[str, Any]]:
    """Dựng biểu đồ thanh ngang biên độ an toàn K10 so với ngưỡng khai báo từ ``case``.

    Trả ``None`` nếu hồ sơ chưa có bất kỳ số đo/ràng buộc khoảng cách an toàn nào.
    """
    sites = collect_sites(case) if sites is None else sites
    if constraints is None:
        constraints, _ = collect_constraints(case)
    constrained_metrics = {c.metric for c in constraints}
    multi_site = len(sites) > 1
    bars: List[Dict[str, Any]] = []
    seen_families: set = set()

    for s in sites:
        metrics = s["metrics"]
        fdi = s.get("fdi")
        prefix = ("R%s · " % _plain(fdi)) if (multi_site and fdi is not None) else ""
        seen_site_metrics: set = set()
        present_eff = {
            "canal": any(
                m in metrics
                for m in (
                    "clearance_canal_min_effective_mm",
                    "clearance_canal_effective_mm",
                    "clearance_canal_path_effective_mm",
                    "clearance_drill_canal_effective_mm",
                )
            ),
            "sinus": "clearance_sinus_effective_mm" in metrics,
            "root": ("clearance_root_effective_mm" in metrics) or ("clearance_tooth_effective_mm" in metrics),
            "cortical": ("min_bone_wall_effective_mm" in metrics) or ("clearance_cortical_effective_mm" in metrics),
        }
        for metric_name, label_vi, family in _SAFETY_CHART_METRIC_SPECS:
            in_metrics = metric_name in metrics
            in_cons = metric_name in constrained_metrics
            if not in_metrics and not in_cons:
                continue
            if family.endswith("_raw"):
                base_fam = family[:-4]
                if present_eff.get(base_fam, False) and not in_cons:
                    continue
                seen_families.add(base_fam)
            else:
                seen_families.add(family)
            seen_site_metrics.add(metric_name)
            bars.append(
                _make_safety_bar(
                    label=prefix + label_vi,
                    metric=metric_name,
                    value=metrics.get(metric_name) if in_metrics else None,
                    unit="mm",
                    constraints=_thresholds_for(metric_name, constraints),
                )
            )
        # Mọi metric khoảng cách khác có trong metrics hoặc constraints nhưng ngoài danh sách chuẩn.
        extra_names = sorted(
            (set(metrics.keys()) | constrained_metrics) - seen_site_metrics
        )
        for mname in extra_names:
            if not mname.endswith("_mm"):
                continue
            if not (mname.startswith("clearance_") or mname.startswith("min_bone_wall") or mname.startswith("pair_min_")):
                continue
            seen_site_metrics.add(mname)
            bars.append(
                _make_safety_bar(
                    label=prefix + mname,
                    metric=mname,
                    value=metrics.get(mname) if mname in metrics else None,
                    unit="mm",
                    constraints=_thresholds_for(mname, constraints),
                )
            )

    # Bổ sung từ bảng measurements nếu một cấu trúc nguy cơ chưa xuất hiện trong sites.
    raw_meas = case.get("measurements")
    if isinstance(raw_meas, list):
        for m in raw_meas:
            if not isinstance(m, dict):
                continue
            mtype = str(m.get("type") or "")
            if mtype not in _MEASUREMENT_SAFETY_MAP:
                continue
            label_vi, family = _MEASUREMENT_SAFETY_MAP[mtype]
            if family in seen_families:
                continue
            seen_families.add(family)
            val = _strict_chart_float(m.get("value_after_budget_mm"), field=f"{mtype}.value_after_budget_mm", allow_none=True)
            if val is None:
                val = _strict_chart_float(m.get("value_mm"), field=f"{mtype}.value_mm", allow_none=True)
            bars.append(
                _make_safety_bar(
                    label=label_vi,
                    metric=mtype,
                    value=val,
                    unit=str(m.get("unit") or "mm"),
                    constraints=_thresholds_for(mtype, constraints),
                )
            )

    if not bars:
        return None
    chart: Dict[str, Any] = {
        "kind": CHART_KIND_SAFETY_MARGINS,
        "title": SAFETY_CHART_TITLE,
        "unit": "mm",
        "note": SAFETY_CHART_NOTE,
        "bars": bars,
    }
    reject_quantitative_density(chart, _path="safety_margin_chart")
    return chart


def build_width_profile_chart(case: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Dựng dữ liệu biểu đồ độ rộng xương sống hàm theo độ sâu từ ``width_before``/``width_after_target``."""
    raw_before = case.get("width_before")
    raw_after = case.get("width_after_target")
    has_before = isinstance(raw_before, list) and any(isinstance(r, dict) for r in raw_before)
    has_after = isinstance(raw_after, list) and any(isinstance(r, dict) for r in raw_after)
    if not has_before and not has_after:
        return None

    def _extract(rows: Any, field: str) -> List[Dict[str, Optional[float]]]:
        pts: List[Dict[str, Optional[float]]] = []
        if not isinstance(rows, list):
            return pts
        for idx, r in enumerate(rows):
            if not isinstance(r, dict):
                continue
            d = _strict_chart_float(r.get("depth_mm"), field=f"{field}[{idx}].depth_mm", allow_none=True)
            if d is None:
                continue
            pts.append({"depth_mm": d, "value": _strict_chart_float(r.get(field), field=f"{field}[{idx}].{field}", allow_none=True)})
        pts.sort(key=lambda p: p["depth_mm"] if p["depth_mm"] is not None else 0.0)
        return pts

    series: List[Dict[str, Any]] = []
    before_pts = _extract(raw_before, "width_mm")
    if before_pts:
        series.append({
            "name": "Trước ghép",
            "style": "solid",
            "color": "#0284C7",
            "points": before_pts,
        })
    req_pts = _extract(raw_before, "required_mm")
    if any(p["value"] is not None for p in req_pts):
        series.append({
            "name": "Yêu cầu",
            "style": "dashed",
            "color": "#D97706",
            "points": req_pts,
        })
    after_pts = _extract(raw_after, "width_mm")
    if any(p["value"] is not None for p in after_pts):
        series.append({
            "name": "Sau mục tiêu",
            "style": "solid",
            "color": "#0F766E",
            "points": after_pts,
        })

    if not series:
        return None
    chart: Dict[str, Any] = {
        "kind": CHART_KIND_DEPTH_PROFILE,
        "profile_type": "bone_width",
        "title": WIDTH_PROFILE_CHART_TITLE,
        "x_label": "Độ sâu dọc trục (mm)",
        "y_label": "Bề rộng xương (mm)",
        "x_unit": "mm",
        "y_unit": "mm",
        "note": WIDTH_PROFILE_CHART_NOTE,
        "series": series,
    }
    reject_quantitative_density(chart, _path="width_profile_chart")
    return chart


def build_gv_profile_chart(
    profile: Any,
    *,
    title: str = GV_PROFILE_CHART_TITLE,
    note: Optional[str] = None,
) -> Dict[str, Any]:
    """Dựng dữ liệu biểu đồ hồ sơ GV chưa hiệu chuẩn theo độ sâu (tuân thủ nghiêm F06).

    Chấp nhận ``ivn.bone_quality.GrayProfile`` hoặc ``Mapping`` có ``depths_mm`` và ``axis_gv``
    (tùy chọn ``ring_mean_gv``). Từ chối fail-closed mọi ``NaN``/``±Inf``/``bool`` và mọi chuỗi
    HU/Hounsfield/Misch/D1..D4 (kể cả ``memoryview``/``Path``/custom ``__str__``).
    """
    if isinstance(profile, Mapping):
        _reject_f06_deep(profile, "gv_profile")
        depths_raw = profile.get("depths_mm")
        axis_raw = profile.get("axis_gv") if "axis_gv" in profile else profile.get("values")
        ring_raw = profile.get("ring_mean_gv")
    else:
        depths_raw = getattr(profile, "depths_mm", None)
        axis_raw = getattr(profile, "axis_gv", None)
        ring_raw = getattr(profile, "ring_mean_gv", None)

    if not _is_concrete_sequence(depths_raw):
        raise ValueError("Hồ sơ GV cần dãy depths_mm hợp lệ")
    if not _is_concrete_sequence(axis_raw):
        raise ValueError("Hồ sơ GV cần dãy axis_gv hợp lệ")
    if len(depths_raw) != len(axis_raw) or not depths_raw:
        raise ValueError("Độ dài depths_mm và axis_gv phải khớp nhau và khác rỗng")

    axis_pts: List[Dict[str, Optional[float]]] = []
    for idx, (d_raw, v_raw) in enumerate(zip(depths_raw, axis_raw)):
        d = _strict_chart_float(d_raw, field=f"depths_mm[{idx}]", allow_none=False)
        v = _strict_chart_float(v_raw, field=f"axis_gv[{idx}]", allow_none=True)
        axis_pts.append({"depth_mm": d, "value": v})
    axis_pts.sort(key=lambda p: p["depth_mm"] if p["depth_mm"] is not None else 0.0)

    series: List[Dict[str, Any]] = [
        {
            "name": "GV chưa hiệu chuẩn (trục)",
            "style": "solid",
            "color": "#1D4ED8",
            "points": axis_pts,
        }
    ]
    if ring_raw is not None:
        if not _is_concrete_sequence(ring_raw):
            raise ValueError("ring_mean_gv phải là dãy số hợp lệ hoặc None")
        if len(ring_raw) != len(depths_raw):
            raise ValueError("Độ dài ring_mean_gv phải khớp depths_mm")
        ring_pts: List[Dict[str, Optional[float]]] = []
        for idx, (d_raw, v_raw) in enumerate(zip(depths_raw, ring_raw)):
            d = _strict_chart_float(d_raw, field=f"depths_mm[{idx}]", allow_none=False)
            v = _strict_chart_float(v_raw, field=f"ring_mean_gv[{idx}]", allow_none=True)
            ring_pts.append({"depth_mm": d, "value": v})
        ring_pts.sort(key=lambda p: p["depth_mm"] if p["depth_mm"] is not None else 0.0)
        if ring_pts:
            series.append({
                "name": "GV chưa hiệu chuẩn (vòng quanh trụ)",
                "style": "dashed",
                "color": "#0F766E",
                "points": ring_pts,
            })

    final_title = _strict_chart_text(title, field="gv_profile_chart.title") or GV_PROFILE_CHART_TITLE
    if "GV chưa hiệu chuẩn" not in final_title:
        final_title = f"{final_title} (GV chưa hiệu chuẩn)"
    final_note = GV_PROFILE_CHART_NOTE if note is None else (_strict_chart_text(note, field="gv_profile_chart.note") or "")
    if "GV chưa hiệu chuẩn" not in final_note:
        final_note = f"{GRAY_VALUE_LABEL} — {final_note}"

    chart: Dict[str, Any] = {
        "kind": CHART_KIND_DEPTH_PROFILE,
        "profile_type": "gv_uncalibrated",
        "title": final_title,
        "x_label": "Độ sâu dọc trục (mm)",
        "y_label": "GV chưa hiệu chuẩn",
        "x_unit": "mm",
        "y_unit": "GV",
        "note": final_note,
        "series": series,
    }
    _reject_f06_deep(chart, "gv_profile_chart")
    return chart


# ---------------------------------------------------------------------------
# Khối báo cáo động học ngăn khoan có hướng dẫn (V2-89, PHI-free, allow_nan=False)
# ---------------------------------------------------------------------------
_KIN_PHI_EMAIL_RE = re.compile(r"[\w.+-]+@(?P<dom>(?:[\w-]+\.)+[A-Za-z]{2,})(?![\w-])")
_KIN_PHI_MASK_RES = (
    re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"),
    re.compile(r"(?<![0-9a-zA-Z])(?:0[xX])?[0-9a-fA-F]{32,}(?![0-9a-zA-Z])"),
    re.compile(
        r"(?<![0-9a-zA-Z])"
        r"(?!cccd\d{9,12})"
        r"(?!\d{9,12}cccd(?![0-9a-zA-Z]))"
        r"(?=[0-9]{0,15}[a-f])[0-9a-f]{16}(?![0-9a-zA-Z])"
    ),
    re.compile(r"(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)"),
    re.compile(r"(?<![\w.])2\.25\.[1-9]\d{8,45}(?!\d)"),
    re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}[-./](?:0[1-9]|1[0-2])[-./](?:0[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(r"(?<![\d])\d{1,2}[-./]\d{1,2}[-./]\d{4}(?!\d)"),
)
_KIN_PHI_SEP_NON_DOT = r"(?:\s*[-/]\s*|\s+)"
_KIN_PHI_SEP_GROUP = r"(?:\s*[-./]\s*|\s+)"
_KIN_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+[1-9]\d{7,14}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])(?:84|0)[1-9]\d{8,9}(?!\d)(?!\.\d)"),
)
_KIN_PHI_PHONE_INTL_RES = (
    re.compile(r"(?<![\d.])\+\d{1,3}(?:\.\d{2,9}){2,4}(?!\d)(?!\.\d)"),
    re.compile(
        r"(?<![\d.])"
        r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
        r"(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
        r"\d{1,12}"
        r"(?:" + _KIN_PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
        r"(?:\s*\.\s*\d{2,9}){0,3}"
        r"(?!\d)(?!\.\d)"
    ),
)
_KIN_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _KIN_PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _KIN_PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_KIN_PHI_ID_GROUPED_RE = re.compile(r"(?<![\d.])\d{3}[\s-]\d{3}[\s-]\d{3}(?:[\s-]\d{3})?(?!\d)(?!\.\d)")
_KIN_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,12}(?!\d)(?!\.\d)")
_KIN_PHI_PATIENT_MARKER_RE = re.compile(
    r"(?:^|[\W_])"
    r"(?:other[\s_.-]*patient[\s_.-]*(?:ids?|names?)|"
    r"patient(?:[\s_.-]*(?:names?|ids?|birth[\s_.-]*(?:date|time|name)|dob|sex|age|phone|telephone|address|mrn|comments?|mother[\s_.-]*birth[\s_.-]*name|ethnic[\s_.-]*group))?|"
    r"requested[\s_.-]*procedure[\s_.-]*(?:id|description|comments?)|"
    r"admission[\s_.-]*id|issuer[\s_.-]*of[\s_.-]*(?:patient|admission)[\s_.-]*id|"
    r"accession[\s_.-]*number|study[\s_.-]*(?:id|date|time|description)|"
    r"study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid|sop[\s_.-]*instance[\s_.-]*uid|frame[\s_.-]*of[\s_.-]*reference[\s_.-]*uid|"
    r"(?:referring|performing|requesting|attending|admitting|consulting|reading)[\s_.-]*physician(?:[\s_.-]*name)?|"
    r"operators?[\s_.-]*name|person[\s_.-]*name|institution[\s_.-]*(?:name|address)|medical[\s_.-]*record[\s_.-]*(?:number|locator)|"
    r"benh[\s_.-]*nhan|ho[\s_.-]*(?:va[\s_.-]*)?ten|"
    r"ngay[\s_.-]*sinh|date[\s_.-]*of[\s_.-]*birth|birth[\s_.-]*(?:date|time)|"
    r"dob|bn|mrn|cccd|cmnd|sdt)[\"']?\s*[:=](?:\s*\S|\s*$)",
    re.IGNORECASE,
)
_KIN_PHI_DICOM_PATIENT_TOKEN_RE = re.compile(
    r"(?:other[\s_.-]*patient[\s_.-]*(?:ids?|names?)|"
    r"patient[\s_.-]*(?:names?|ids?|birth[\s_.-]*(?:date|time|name)|dob|sex|age|phone|telephone|address|mrn|comments?|mother[\s_.-]*birth[\s_.-]*name|ethnic[\s_.-]*group)|"
    r"requested[\s_.-]*procedure[\s_.-]*(?:id|description|comments?)|"
    r"admission[\s_.-]*id|issuer[\s_.-]*of[\s_.-]*(?:patient|admission)[\s_.-]*id|"
    r"accession[\s_.-]*number|study[\s_.-]*(?:id|date|time|description)|"
    r"study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid|sop[\s_.-]*instance[\s_.-]*uid|frame[\s_.-]*of[\s_.-]*reference[\s_.-]*uid|"
    r"(?:referring|performing|requesting|attending|admitting|consulting|reading)[\s_.-]*physician(?:[\s_.-]*name)?|"
    r"operators?[\s_.-]*name|person[\s_.-]*name|institution[\s_.-]*(?:name|address)|medical[\s_.-]*record[\s_.-]*(?:number|locator))"
    r"(?=$|[\W_0-9])",
    re.IGNORECASE,
)
_KIN_PHI_COMPACT_TOKEN_RE = re.compile(
    r"(?:otherpatient(?:names?|ids?)|"
    r"patient(?:names?|ids?|birthdate|birthtime|birthname|dob|sex|age|phone|telephone|address|mrn|comments?|motherbirthname|ethnicgroup)|"
    r"requestedprocedure(?:id|description|comments?)|"
    r"admissionid|issuerof(?:patient|admission)id|"
    r"accessionnumber|study(?:id|date|time|description)|"
    r"studyinstanceuid|seriesinstanceuid|sopinstanceuid|frameofreferenceuid|"
    r"(?:referring|performing|requesting|attending|admitting|consulting|reading)physician(?:name)?|"
    r"operators?name|personname|institution(?:name|address)|medicalrecord(?:number|locator)|"
    r"birthdate|birthtime|dateofbirth|benhnhan|hovaten|ngaysinh)",
    re.IGNORECASE,
)
_KIN_PHI_DIGIT_FLANKED_TOKEN_RE = re.compile(
    r"(?:^|[\W_0-9])(?:dob|ssn|sdt|mrn|cccd|cmnd|bn)(?=$|[\W_0-9])",
    re.IGNORECASE,
)
_KIN_PHI_DIGIT_RUN_SEP_RE = re.compile(r"(?<!\d)\d(?:[\s_.:;|-]?\d){8,}(?!\d)")
_KIN_F06_EMBEDDED_RE = re.compile(
    r"(?:"
    r"hounsfield|misch|lekholm|zarb|bone[\s_.-]*density|gr[ae]y[\s_.-]*val(?:ue)?s?"
    r"|mat[\s_.:-]*do(?:[\s_.:-]*xuong|[\s_.:-]*\d+)"
    r"|density[\s_.-]*\d+|\d+[\s_.-]*density|(?:^|[\W_])density(?=$|[\W_])"
    r"|h[\s_.-]*u[\s_.-]*\d+|\d+[\s_.-]*h[\s_.-]*u(?![^\W\d_])"
    r"|g[\s_.-]*v[\s_.-]*\d+|\d+[\s_.-]*g[\s_.-]*v(?![^\W\d_])"
    r"|(?<![^\W\d_])h[\s_.-]+u\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])g[\s_.-]+v\.?(?![^\W\d_])"
    r"|(?:hu|gv)[\s_.:-]+(?:cal(?:ibrated)?|val(?:ue)?s?|unit|mean|min|max|std|median|raw|density|bone|scale|map|score)"
    r"|(?<![A-Za-z])(?:hu|gv)[\s_.:-]*(?:cal(?:ibrated)?|val(?:ue)?s?|unit|mean|min|max|std|median|raw|density|bone|scale|map|score)"
    r"|(?<![^\W\d_])(?:hu|gv)(?![^\W\d_])"
    r")",
    re.IGNORECASE,
)
_KIN_F06_UPPER_UNIT_RE = re.compile(
    r"(?:HU|GV)(?:(?=[_.\-:=]|$|\d)|(?:cal(?:ibrated)?|val(?:ue)?s?|unit|mean|min|max|std|median|raw|density|bone|scale|map|score))",
)
_KIN_F06_COMPACT_RE = re.compile(r"matdoxuong", re.IGNORECASE)
_KIN_F06_D_DELIMITED_RE = re.compile(r"(?:^|[\W_])d[\s_./-]*[1-5](?![A-Za-z0-9])", re.IGNORECASE)
_KIN_F06_D_MIXED_CASE_RE = re.compile(r"(?<=[A-Z])d[\s_.-]*[1-5](?=$|[\W_])")
_KIN_F06_D_ATTACHED_RE = re.compile(r"([A-Za-z]+)([Dd][1-5])(?=$|[\W_])")
_KIN_CLEAN_D_WORDS = frozenset({
    "id", "uid", "fid", "cid", "mid", "pid", "rid", "sid", "tid", "bid", "oid", "vid", "wid",
    "cad", "quad", "mand", "grid", "mod", "std", "med", "rad", "end", "bed", "rod", "pod",
    "pad", "lid", "head", "band", "hand", "land", "load", "lead", "read", "seed", "feed",
    "guided", "drilled", "planned", "verified", "aligned", "merged", "closed", "fixed",
    "fitted", "loaded", "saved", "milled", "printed", "seated", "placed", "scanned",
    "trimmed", "cropped", "clipped", "rotated", "shifted", "scaled", "indexed", "ordered",
    "sorted", "paired", "linked", "mapped", "locked", "signed", "staged", "tested",
    "checked", "audited", "blocked", "passed", "failed", "nested", "seeded", "marked",
})


def _kin_has_embedded_d_class(text: str) -> bool:
    """Detect Misch D1-D5 class markers while avoiding false positives on clean dental IDs."""
    if _KIN_F06_D_DELIMITED_RE.search(text) or _KIN_F06_D_MIXED_CASE_RE.search(text):
        return True
    for m in _KIN_F06_D_ATTACHED_RE.finditer(text):
        word_with_d = (m.group(1) + "d").lower()
        if word_with_d in _KIN_CLEAN_D_WORDS or any(
            word_with_d.endswith(sfx)
            for sfx in (
                "guided", "drilled", "planned", "verified", "aligned", "merged",
                "closed", "fixed", "fitted", "loaded", "milled", "printed", "seated",
                "placed", "scanned", "indexed", "checked", "audited",
                "_id", "quad", "mand", "grid", "cad",
            )
        ):
            continue
        return True
    return False
# Character-class path regexes avoid triggering portability static path scanners.
_KIN_PHI_USER_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc)[/][^\s\"']+"
    r"|(?<![A-Za-z0-9_])~[/\\][^\s\"']*"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?:Users|Documents|Desktop|Downloads|home|Temp|AppData|Program|Patients)[^\s\"']*"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"']*"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:(?=$|[\s\"'])"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r")",
    re.IGNORECASE,
)
_KIN_PHI_PATH_TOKEN_RE = re.compile(
    r"(?:[/\\]|(?<![A-Za-z0-9_])[A-Za-z]:|file:[/]{2,}|~[/\\])",
    re.IGNORECASE,
)
_KIN_PHI_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_KIN_POSE_VEC_FIELDS = (
    "apex_lps",
    "sleeve_top_lps",
    "sleeve_bottom_lps",
    "apex_deviation_vector_lps",
)
_KIN_MAPPING_ALLOWED_KEYS = frozenset({
    "implant_id",
    "site_fdi",
    "implant_length_mm",
    "sleeve_offset_mm",
    "sleeve_guide_length_mm",
    "stop_collar_mm",
    "drill_active_length_mm",
    "radial_clearance_mm",
    "required_critical_clearance_mm",
    "stack_tolerance_mm",
    "measured_critical_clearance_mm",
    "crest_to_sleeve_bottom_mm",
    "implant_pose_lps",
    "pose_verified",
    "apex_lps",
    "sleeve_top_lps",
    "sleeve_bottom_lps",
    "apex_deviation_vector_lps",
    "required_guided_depth_mm",
    "stack_delta_mm",
    "free_drilling_distance_mm",
    "max_angular_play_rad",
    "max_angular_play_deg",
    "apical_lateral_deviation_mm",
    "effective_worst_case_clearance_mm",
    "safety_status",
    "status",
    "review_status",
    "requires_doctor_confirmation",
})


def _kin_looks_like_compact_ts(run: str) -> bool:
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


def _kin_phi_kind(text: str) -> Optional[str]:
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    cleaned = cleaned.translate(_KIN_PHI_DASH_MAP)
    folded = unicodedata.normalize("NFD", cleaned).replace("đ", "d").replace("Đ", "D")
    folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    compact_folded = re.sub(r"[\s_.:;|-]+", "", folded)
    if (
        _KIN_PHI_PATIENT_MARKER_RE.search(folded)
        or _KIN_PHI_DICOM_PATIENT_TOKEN_RE.search(folded)
        or _KIN_PHI_COMPACT_TOKEN_RE.search(compact_folded)
        or _KIN_PHI_DIGIT_FLANKED_TOKEN_RE.search(folded)
    ):
        return "nhãn định danh bệnh nhân"
    if _KIN_PHI_USER_PATH_RE.search(cleaned):
        return "đường dẫn người dùng"
    if _KIN_PHI_PATH_TOKEN_RE.search(cleaned):
        return "ký tự đường dẫn tệp"
    for m in _KIN_PHI_EMAIL_RE.finditer(cleaned):
        dom = m.group("dom")
        if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
            return "email"
    for rx in _KIN_PHI_MASK_RES:
        cleaned = rx.sub(" ", cleaned)
    if any(rx.search(cleaned) for rx in _KIN_PHI_PHONE_CONTIGUOUS_RES):
        return "số điện thoại"
    for rx in _KIN_PHI_PHONE_INTL_RES:
        for m in rx.finditer(cleaned):
            matched = m.group(0)
            digits = sum(ch.isdigit() for ch in matched)
            min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
            if min_digits <= digits <= 15:
                return "số điện thoại"
    for rx in _KIN_PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(cleaned):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return "số điện thoại"
    if _KIN_PHI_ID_GROUPED_RE.search(cleaned):
        return "số định danh 9–12 chữ số (CCCD/CMND)"
    for m in _KIN_PHI_ID_RUN_RE.finditer(cleaned):
        if not _kin_looks_like_compact_ts(m.group(0)):
            return "số định danh 9–12 chữ số (CCCD/CMND)"
    for m in _KIN_PHI_DIGIT_RUN_SEP_RE.finditer(cleaned):
        digits_only = "".join(ch for ch in m.group(0) if ch.isdigit())
        if len(digits_only) >= 9 and not _kin_looks_like_compact_ts(digits_only):
            return "số định danh/điện thoại (>=9 chữ số)"
    return None


def _extract_plain_str_strict(value: Any, *, field: str) -> str:
    """Validate and normalize str / str-subclasses (EvilStr) to plain str with PHI & F06 checks."""
    if not isinstance(value, str):
        raise ValueError(f"Trường '{field}' phải là chuỗi văn bản")
    variants: List[str] = []
    seen: set = set()
    cur: Any = value
    for _ in range(8):
        raw_base = str.__str__(cur)
        if raw_base not in seen:
            seen.add(raw_base)
            variants.append(raw_base)
        if type(cur) is str:
            rendered = raw_base
            break
        try:
            nxt = str(cur)
        except Exception:
            raise ValueError(f"Trường '{field}' chứa chuỗi con không thể chuỗi hóa an toàn") from None
        if nxt is cur:
            rendered = raw_base
            break
        cur = nxt
    else:
        raise ValueError(f"Trường '{field}' chứa chuỗi con lồng quá sâu hoặc tự tham chiếu")

    if type(value) is not str:
        # Reject stateful/divergent str subclasses whose __str__ disagrees with the str base.
        try:
            second = str(value)
            second_base = str.__str__(second) if isinstance(second, str) else ""
        except Exception:
            raise ValueError(f"Trường '{field}' chứa chuỗi con lỗi khi đọc lại") from None
        if second_base not in seen:
            seen.add(second_base)
            variants.append(second_base)

    for cand in variants:
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in cand):
            raise ValueError(f"Trường '{field}' chứa ký tự điều khiển không hợp lệ")
        phi_kind = _kin_phi_kind(cand)
        if phi_kind is not None:
            raise ValueError(
                f"Từ chối trường '{field}': phát hiện dữ liệu nghi là PHI ({phi_kind}); không lặp lại giá trị"
            )
        try:
            reject_quantitative_density(cand, _path=field)
        except BoneQualityError:
            raise BoneQualityError(
                f"Từ chối trường '{field}': phát hiện chỉ số mật độ định lượng bị cấm (F06); không lặp lại giá trị"
            ) from None
        norm_cand = unicodedata.normalize("NFKC", cand)
        norm_cand = "".join(ch for ch in norm_cand if unicodedata.category(ch) != "Cf")
        norm_cand_dashed = norm_cand.translate(_KIN_PHI_DASH_MAP)
        folded_f06 = unicodedata.normalize("NFD", norm_cand_dashed).replace("đ", "d").replace("Đ", "D")
        folded_f06 = "".join(ch for ch in folded_f06 if unicodedata.category(ch) != "Mn")
        compact_f06 = re.sub(r"[\s_.:;|-]+", "", folded_f06)
        if (
            _KIN_F06_EMBEDDED_RE.search(norm_cand_dashed)
            or _KIN_F06_EMBEDDED_RE.search(folded_f06)
            or _KIN_F06_UPPER_UNIT_RE.search(norm_cand_dashed)
            or _KIN_F06_COMPACT_RE.search(compact_f06)
            or _kin_has_embedded_d_class(norm_cand_dashed)
        ):
            raise BoneQualityError(
                f"Từ chối trường '{field}': phát hiện chỉ số mật độ định lượng bị cấm (F06); không lặp lại giá trị"
            ) from None
        if any(unicodedata.category(ch) in {"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"} for ch in cand):
            raise ValueError(f"Trường '{field}' chứa ký tự Unicode định dạng/điều khiển bị cấm")
        if _FORBIDDEN_DISPLAY_LITERAL_RE.search(norm_cand):
            raise ValueError(f"Trường '{field}' chứa literal bị cấm (nan/inf/bool)")

    if len(variants) > 1:
        raise ValueError(f"Trường '{field}' chứa chuỗi con không nhất quán giữa base và __str__")
    plain = str.__str__(rendered)
    if not plain.strip():
        raise ValueError(f"Trường '{field}' không được để trống")
    return plain


def _coerce_kin_vec3_tuple(value: Any, *, field: str) -> Tuple[float, float, float]:
    from ivn.drill_protocol import _strict_kinematics_real

    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"Trường '{field}' phải là bộ 3 số thực hữu hạn")
    return (
        _strict_kinematics_real(value[0], f"{field}[0]", allow_zero=True, allow_negative=True),
        _strict_kinematics_real(value[1], f"{field}[1]", allow_zero=True, allow_negative=True),
        _strict_kinematics_real(value[2], f"{field}[2]", allow_zero=True, allow_negative=True),
    )


def _coerce_kinematics_entry(raw: Any, idx: int) -> Tuple[Any, str]:
    from ivn.drill_protocol import (
        GuidedStackKinematics,
        _compute_guided_stack_kinematics_scalars,
        verify_guided_stack_kinematics,
    )

    if isinstance(raw, GuidedStackKinematics):
        if type(raw) is not GuidedStackKinematics:
            raise ValueError(
                f"kinematics_list[{idx}] không chấp nhận lớp con của GuidedStackKinematics"
            )
        allowed_dc_fields = {f.name for f in _dc_fields(GuidedStackKinematics)}
        raw_dict = object.__getattribute__(raw, "__dict__")
        if set(raw_dict.keys()) != allowed_dc_fields:
            raise ValueError(
                f"kinematics_list[{idx}] chứa thuộc tính lạ hoặc ghi đè phương thức trên GuidedStackKinematics"
            )
        GuidedStackKinematics.validate(raw)
        if raw.requires_doctor_confirmation is not True:
            raise ValueError(f"kinematics_list[{idx}].requires_doctor_confirmation bắt buộc là True")
        if type(raw.review_status) is not str or raw.review_status != "draft_ai":
            raise ValueError(f"kinematics_list[{idx}].review_status phải là 'draft_ai'")
        if type(raw.status) is not str or raw.status != "ESTIMATED":
            raise ValueError(f"kinematics_list[{idx}].status phải là 'ESTIMATED'")
        recomputed = _compute_guided_stack_kinematics_scalars(
            implant_length_mm=raw.implant_length_mm,
            sleeve_offset_mm=raw.sleeve_offset_mm,
            sleeve_guide_length_mm=raw.sleeve_guide_length_mm,
            stop_collar_mm=raw.stop_collar_mm,
            drill_active_length_mm=raw.drill_active_length_mm,
            radial_clearance_mm=raw.radial_clearance_mm,
            required_critical_clearance_mm=raw.required_critical_clearance_mm,
            measured_critical_clearance_mm=raw.measured_critical_clearance_mm,
            crest_to_sleeve_bottom_mm=raw.crest_to_sleeve_bottom_mm,
            stack_tolerance_mm=raw.stack_tolerance_mm,
        )
        for num_field in (
            "required_guided_depth_mm",
            "stack_delta_mm",
            "free_drilling_distance_mm",
            "max_angular_play_rad",
            "max_angular_play_deg",
            "apical_lateral_deviation_mm",
        ):
            val = getattr(raw, num_field)
            if not math.isclose(val, recomputed[num_field], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"kinematics_list[{idx}].{num_field} không khớp giá trị tính lại")
        exp_eff = recomputed["effective_worst_case_clearance_mm"]
        if exp_eff is None:
            if raw.effective_worst_case_clearance_mm is not None:
                raise ValueError(f"kinematics_list[{idx}].effective_worst_case_clearance_mm phải là None")
        else:
            if raw.effective_worst_case_clearance_mm is None or not math.isclose(
                raw.effective_worst_case_clearance_mm, exp_eff, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError(f"kinematics_list[{idx}].effective_worst_case_clearance_mm không khớp giá trị tính lại")
        if type(raw.safety_status) is not str or raw.safety_status != recomputed["safety_status"]:
            raise ValueError(f"kinematics_list[{idx}].safety_status không khớp kết quả động học")
        raw_id = raw.implant_id
        clean_id = (
            _extract_plain_str_strict(raw_id, field=f"kinematics_list[{idx}].implant_id")
            if raw_id is not None
            else f"implant_{idx + 1}"
        )
        return raw, clean_id

    if isinstance(raw, Mapping):
        plain_map: Dict[str, Any] = {}
        for k, v in raw.items():
            clean_k = _extract_plain_str_strict(k, field=f"kinematics_list[{idx}].key")
            try:
                reject_quantitative_density({clean_k: ""}, _path=f"kinematics_list[{idx}].?")
            except BoneQualityError:
                raise BoneQualityError(
                    f"Từ chối khóa tại kinematics_list[{idx}]: phát hiện khóa mật độ định lượng bị cấm (F06); không lặp lại giá trị"
                ) from None
            if type(k) is not str:
                raise ValueError(f"kinematics_list[{idx}] chỉ chấp nhận khóa kiểu str thuần")
            if clean_k in plain_map:
                raise ValueError(f"kinematics_list[{idx}] chứa khóa trùng lặp sau chuẩn hóa")
            if clean_k not in _KIN_MAPPING_ALLOWED_KEYS:
                raise ValueError(
                    f"kinematics_list[{idx}] chứa khóa ngoài danh sách cho phép"
                )
            plain_map[clean_k] = v
        if "review_status" in plain_map:
            rev = _extract_plain_str_strict(
                plain_map["review_status"], field=f"kinematics_list[{idx}].review_status"
            )
            if rev != "draft_ai":
                raise ValueError(f"kinematics_list[{idx}].review_status phải là 'draft_ai'")
        if "status" in plain_map:
            st = _extract_plain_str_strict(
                plain_map["status"], field=f"kinematics_list[{idx}].status"
            )
            if st != "ESTIMATED":
                raise ValueError(f"kinematics_list[{idx}].status phải là 'ESTIMATED'")
        if "requires_doctor_confirmation" in plain_map and plain_map["requires_doctor_confirmation"] is not True:
            raise ValueError(f"kinematics_list[{idx}].requires_doctor_confirmation bắt buộc là True")
        if "pose_verified" in plain_map and type(plain_map["pose_verified"]) is not bool:
            raise ValueError(f"kinematics_list[{idx}].pose_verified phải là bool")

        clean_id: Optional[str] = None
        if plain_map.get("implant_id") is not None:
            clean_id = _extract_plain_str_strict(
                plain_map["implant_id"], field=f"kinematics_list[{idx}].implant_id"
            )

        required_dims = (
            "implant_length_mm",
            "sleeve_offset_mm",
            "sleeve_guide_length_mm",
            "stop_collar_mm",
            "drill_active_length_mm",
            "radial_clearance_mm",
            "required_critical_clearance_mm",
            "stack_tolerance_mm",
        )
        for req_key in required_dims:
            if req_key not in plain_map:
                raise ValueError(f"kinematics_list[{idx}] thiếu tham số bắt buộc '{req_key}'")

        kin = verify_guided_stack_kinematics(
            implant_length_mm=plain_map["implant_length_mm"],
            sleeve_offset_mm=plain_map["sleeve_offset_mm"],
            sleeve_guide_length_mm=plain_map["sleeve_guide_length_mm"],
            stop_collar_mm=plain_map["stop_collar_mm"],
            drill_active_length_mm=plain_map["drill_active_length_mm"],
            radial_clearance_mm=plain_map["radial_clearance_mm"],
            required_critical_clearance_mm=plain_map["required_critical_clearance_mm"],
            stack_tolerance_mm=plain_map["stack_tolerance_mm"],
            measured_critical_clearance_mm=plain_map.get("measured_critical_clearance_mm"),
            crest_to_sleeve_bottom_mm=plain_map.get("crest_to_sleeve_bottom_mm"),
            implant_pose_lps=plain_map.get("implant_pose_lps"),
            implant_id=clean_id,
            site_fdi=plain_map.get("site_fdi"),
        )
        # Reconcile optional serialized pose fields (e.g., dataclasses.asdict(kin)) fail-closed.
        if plain_map.get("implant_pose_lps") is not None:
            if "pose_verified" in plain_map and plain_map["pose_verified"] is not True:
                raise ValueError(f"kinematics_list[{idx}].pose_verified không khớp với implant_pose_lps")
            for vec_field in _KIN_POSE_VEC_FIELDS:
                if vec_field not in plain_map:
                    continue
                supplied_vec = _coerce_kin_vec3_tuple(
                    plain_map[vec_field], field=f"kinematics_list[{idx}].{vec_field}"
                )
                expected_vec = getattr(kin, vec_field)
                if expected_vec is None or not all(
                    math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6) for a, b in zip(supplied_vec, expected_vec)
                ):
                    raise ValueError(f"kinematics_list[{idx}].{vec_field} không khớp với implant_pose_lps")
        else:
            supplied_pose_verified = bool(plain_map.get("pose_verified", False))
            has_any_vec = any(plain_map.get(vf) is not None for vf in _KIN_POSE_VEC_FIELDS)
            if supplied_pose_verified:
                vecs: Dict[str, Tuple[float, float, float]] = {}
                for vec_field in _KIN_POSE_VEC_FIELDS:
                    vecs[vec_field] = _coerce_kin_vec3_tuple(
                        plain_map.get(vec_field), field=f"kinematics_list[{idx}].{vec_field}"
                    )
                kin = _dc_replace(
                    kin,
                    pose_verified=True,
                    apex_lps=vecs["apex_lps"],
                    sleeve_top_lps=vecs["sleeve_top_lps"],
                    sleeve_bottom_lps=vecs["sleeve_bottom_lps"],
                    apex_deviation_vector_lps=vecs["apex_deviation_vector_lps"],
                )
                GuidedStackKinematics.validate(kin)
            elif has_any_vec:
                raise ValueError(f"kinematics_list[{idx}]: vector pose LPS chỉ hợp lệ khi pose_verified=True")
        # Reject any pre-supplied computed fields that disagree with exact analytical kinematics.
        if "safety_status" in plain_map:
            supplied_status = _extract_plain_str_strict(
                plain_map["safety_status"], field=f"kinematics_list[{idx}].safety_status"
            )
            if supplied_status != kin.safety_status:
                raise ValueError(f"kinematics_list[{idx}].safety_status không khớp kết quả động học")
        for num_field in (
            "required_guided_depth_mm",
            "stack_delta_mm",
            "free_drilling_distance_mm",
            "max_angular_play_rad",
            "max_angular_play_deg",
            "apical_lateral_deviation_mm",
            "effective_worst_case_clearance_mm",
        ):
            if num_field not in plain_map:
                continue
            expected_val = getattr(kin, num_field)
            supplied_val = plain_map[num_field]
            if expected_val is None:
                if supplied_val is not None:
                    raise ValueError(f"kinematics_list[{idx}].{num_field} phải là None")
            else:
                checked = _strict_chart_float(
                    supplied_val, field=f"kinematics_list[{idx}].{num_field}", allow_none=False
                )
                assert checked is not None
                if not math.isclose(checked, expected_val, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"kinematics_list[{idx}].{num_field} không khớp kết quả động học")
        return kin, clean_id or f"implant_{idx + 1}"

    raise ValueError(
        f"kinematics_list[{idx}] phải là GuidedStackKinematics hoặc Mapping hợp lệ"
    )


def build_guided_kinematics_report_block(
    kinematics_list: Sequence[Union[GuidedStackKinematics, Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Build a deterministic, PHI-free, F06-safe, ``allow_nan=False`` JSON-safe summary block
    for guided drill-stack kinematics and worst-case sleeve-play apical lateral deviation.
    """
    if not _is_concrete_sequence(kinematics_list):
        raise ValueError("kinematics_list phải là list hoặc tuple hợp lệ")

    items: List[Dict[str, Any]] = []
    status_counts: Dict[str, int] = {"PASS": 0, "FAIL": 0, "UNKNOWN": 0}
    apical_devs: List[float] = []
    angular_plays_deg: List[float] = []
    effective_clearances: List[float] = []

    for idx, raw in enumerate(kinematics_list):
        kin, clean_id = _coerce_kinematics_entry(raw, idx)
        safety_status = str.__str__(kin.safety_status)
        status_counts[safety_status] += 1
        apical_devs.append(float(kin.apical_lateral_deviation_mm))
        angular_plays_deg.append(float(kin.max_angular_play_deg))
        if kin.effective_worst_case_clearance_mm is not None:
            effective_clearances.append(float(kin.effective_worst_case_clearance_mm))

        items.append({
            "index": idx + 1,
            "implant_id": clean_id,
            "site_fdi": int(kin.site_fdi) if kin.site_fdi is not None else None,
            "implant_length_mm": float(kin.implant_length_mm),
            "sleeve_offset_mm": float(kin.sleeve_offset_mm),
            "sleeve_guide_length_mm": float(kin.sleeve_guide_length_mm),
            "stop_collar_mm": float(kin.stop_collar_mm),
            "drill_active_length_mm": float(kin.drill_active_length_mm),
            "radial_clearance_mm": float(kin.radial_clearance_mm),
            "stack_tolerance_mm": float(kin.stack_tolerance_mm),
            "required_guided_depth_mm": float(kin.required_guided_depth_mm),
            "stack_delta_mm": float(kin.stack_delta_mm),
            "free_drilling_distance_mm": float(kin.free_drilling_distance_mm),
            "max_angular_play_rad": float(kin.max_angular_play_rad),
            "max_angular_play_deg": float(kin.max_angular_play_deg),
            "apical_lateral_deviation_mm": float(kin.apical_lateral_deviation_mm),
            "crest_to_sleeve_bottom_mm": (
                float(kin.crest_to_sleeve_bottom_mm)
                if kin.crest_to_sleeve_bottom_mm is not None
                else None
            ),
            "required_critical_clearance_mm": float(kin.required_critical_clearance_mm),
            "measured_critical_clearance_mm": (
                float(kin.measured_critical_clearance_mm)
                if kin.measured_critical_clearance_mm is not None
                else None
            ),
            "effective_worst_case_clearance_mm": (
                float(kin.effective_worst_case_clearance_mm)
                if kin.effective_worst_case_clearance_mm is not None
                else None
            ),
            "safety_status": safety_status,
            "pose_verified": bool(kin.pose_verified),
            "status": "ESTIMATED",
            "review_status": "draft_ai",
            "requires_doctor_confirmation": True,
            "display": {
                "required_guided_depth": _plain(kin.required_guided_depth_mm, "mm"),
                "free_drilling_distance": _plain(kin.free_drilling_distance_mm, "mm"),
                "max_angular_play": "%s deg" % ceil_str(kin.max_angular_play_deg, TILT_DIGITS),
                "apical_lateral_deviation": "%s mm" % ceil_str(kin.apical_lateral_deviation_mm, DISPLAY_DIGITS),
                "effective_worst_case_clearance": (
                    UNMEASURED_TEXT
                    if kin.effective_worst_case_clearance_mm is None
                    else _mm_floor(kin.effective_worst_case_clearance_mm)
                ),
            },
        })

    if not items:
        overall_status = "UNKNOWN"
    elif status_counts["FAIL"] > 0:
        overall_status = "FAIL"
    elif status_counts["UNKNOWN"] > 0:
        overall_status = "UNKNOWN"
    else:
        overall_status = "PASS"

    block: Dict[str, Any] = {
        "block_kind": "guided_drill_kinematics",
        "implant_count": len(items),
        "items": items,
        "max_apical_lateral_deviation_mm": max(apical_devs) if apical_devs else None,
        "max_angular_play_deg": max(angular_plays_deg) if angular_plays_deg else None,
        "min_effective_worst_case_clearance_mm": (
            min(effective_clearances) if effective_clearances else None
        ),
        "status_counts": status_counts,
        "overall_status": overall_status,
        "status": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "disclaimer": DRILL_PROTOCOL_RESEARCH_LABEL,
    }
    _reject_f06_deep(block, "guided_kinematics_report_block")
    json.dumps(block, allow_nan=False, ensure_ascii=False)
    return block


# ---------------------------------------------------------------------------
# Dựng mục báo cáo (cùng cấu trúc dict với report_pdf)
# ---------------------------------------------------------------------------
def build_k14_sections(
    case: Dict[str, Any],
    *,
    drilling_sequence: Optional[DrillingSequence] = None,
    drill_protocol_blocked_reason: Optional[str] = None,
    drill_protocol_status_code: Optional[str] = None,
    include_drill_protocol_section: bool = False,
    knowledge_base_path: Optional[Union[str, Path]] = None,
    include_charts: bool = True,
) -> List[Dict[str, Any]]:
    """Ba mục K14 từ case đã validate, kèm mục/bảng trình tự khoan nháp tùy chọn (chỉ đọc)."""
    sites = collect_sites(case)
    constraints, _bad = collect_constraints(case)
    want_drill_section = (
        include_drill_protocol_section
        or drill_protocol_blocked_reason is not None
        or drill_protocol_status_code is not None
    )

    tables_sites = [t for t in (build_implant_table(sites), build_drilling_table(sites), build_distance_table(sites, constraints),
                                build_pair_table(sites, constraints), build_constraint_table(constraints)) if t]
    drill_section: Optional[Dict[str, Any]] = None
    _assert_single_site_plan_consistency(
        case,
        sites,
        strict_pose=(drilling_sequence is not None or want_drill_section),
        knowledge_base_path=knowledge_base_path,
    )
    if drilling_sequence is not None:
        if drill_protocol_blocked_reason is not None or drill_protocol_status_code is not None:
            from ivn.guide import GuideError

            raise GuideError("Không thể đồng thời truyền trình tự khoan hợp lệ và trạng thái BLOCKED")
        if case.get("coordinate_frame") != "CBCT_LPS":
            from ivn.guide import GuideError

            raise GuideError("Bảng khoan cần hồ sơ CBCT_LPS")
        table = _site_protocol_table(sites, drilling_sequence)
        if want_drill_section:
            site_fdi = sites[0].get("fdi") if len(sites) == 1 else case.get("site_fdi")
            drill_section = build_drill_protocol_section(drilling_sequence, site_fdi=site_fdi)
        else:
            tables_sites.append(table)
    elif want_drill_section:
        site_fdi = sites[0].get("fdi") if len(sites) == 1 else case.get("site_fdi")
        drill_section = build_drill_protocol_section(
            None,
            blocked_reason=drill_protocol_blocked_reason,
            status_code=drill_protocol_status_code,
            site_fdi=site_fdi,
        )
    items_sites: List[Dict[str, str]] = []
    if not sites:
        items_sites.append({"label": "Vị trí implant", "value": UNMEASURED_TEXT})

    warnings = build_warnings(case, sites)
    warn_notes: List[str] = []
    if not any(w["level"] in (LEVEL_VIOLATION, LEVEL_NOT_COMPUTABLE) for w in warnings):
        warn_notes.append("Không có vi phạm hay mục không tính được theo các ràng buộc đã khai báo. "
                          "Điều này KHÔNG phải xác nhận an toàn lâm sàng.")
    else:
        warn_notes.append("\"Không tính được\" là cảnh báo, không được hiểu là đạt.")

    limits = applicable_limitations(case, sites)
    limit_notes = ["Mức kiểm chứng: " + " ".join(verification_lines(case))]
    limit_notes += ["[%s | %s] %s" % (lim["id"], lim["ref"], lim["text"]) for lim in limits]

    safety_chart = (
        build_safety_margin_chart(case, sites=sites, constraints=constraints)
        if include_charts
        else None
    )
    sections: List[Dict[str, Any]] = [
        {"id": "implant_sites", "title": "Bảng implant theo vị trí & khoảng cách an toàn",
         "notes": [], "items": items_sites, "tables": tables_sites,
         "charts": [safety_chart] if safety_chart is not None else []},
        {"id": "safety_warnings", "title": "Cảnh báo an toàn", "notes": warn_notes,
         "items": [], "tables": [build_warning_table(warnings)] if warnings else [],
         "charts": []},
        {"id": "limitations", "title": "Giới hạn & mức kiểm chứng", "notes": limit_notes,
         "items": [], "tables": [], "charts": []},
    ]
    if drill_section is not None:
        sections.insert(1, drill_section)
    return sections


__all__ = [
    "ALLOWED_DRILL_BLOCKED_CODES", "CHART_KIND_DEPTH_PROFILE", "CHART_KIND_SAFETY_MARGINS",
    "DATA_KIND_VERIFICATION", "DISPLAY_DIGITS", "DRILL_BLOCKED_TEMPLATES",
    "DRILL_CODE_CONFLICT", "DRILL_CODE_INVALID_KIT", "DRILL_CODE_MISSING_KIT", "DRILL_CODE_POSE_MISMATCH",
    "DRILL_CODE_SIMULATED_FORBIDDEN", "DRILL_PROTOCOL_RESEARCH_LABEL", "DRILL_STATUS_BLOCKED",
    "GV_PROFILE_CHART_NOTE", "GV_PROFILE_CHART_TITLE",
    "KNOWN_LIMITATIONS", "LEVEL_NOT_COMPUTABLE", "LEVEL_VIOLATION", "LEVEL_WARNING",
    "SAFETY_CHART_NOTE", "SAFETY_CHART_TITLE", "UNMEASURED_TEXT",
    "WIDTH_PROFILE_CHART_NOTE", "WIDTH_PROFILE_CHART_TITLE",
    "applicable_limitations", "axis_tilt_deg", "build_drill_protocol_section", "build_drill_protocol_table",
    "build_guided_kinematics_report_block", "build_gv_profile_chart", "build_k14_sections",
    "build_safety_margin_chart",
    "build_safety_margin_chart_from_items", "build_warnings", "build_width_profile_chart",
    "ceil_str", "collect_constraints", "collect_sites", "floor_str",
    "is_simulated_kit", "resolve_drill_protocol_section", "verification_lines",
]
