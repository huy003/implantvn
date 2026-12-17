"""Đo hiệu chỉnh của chuyên gia: sửa gì, sửa bao nhiêu. Lý do do người nhập (xem store.py).

Tất cả tọa độ LPS mm, góc độ. Không có ngưỡng "đáng kể" mặc định: so khớp dùng `PlanTolerance`
có người duyệt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ivn.decision.model import (
    _BOOL_TYPES,
    DecisionError,
    ImplantPlan,
    _finite_number,
    _validate_reviewer,
)

REASON_CODES = ("bone_volume", "anatomy_clearance", "prosthetic_axis", "soft_tissue", "implant_stock",
                "patient_preference", "cost", "surgeon_experience", "measurement_error", "other")


def _safe_finite(raw: object, label: str, *, err_cls=ValueError) -> float:
    if isinstance(raw, _BOOL_TYPES):
        raise err_cls(f"{label} phải là số thực hữu hạn, không nhận bool")
    try:
        return _finite_number(raw, label)
    except DecisionError as exc:
        if issubclass(err_cls, DecisionError):
            raise
        raise err_cls(str(exc)) from None
    except (TypeError, ValueError, OverflowError):
        raise err_cls(f"{label} phải là số thực hữu hạn trong miền float64") from None


@dataclass(frozen=True)
class PlanTolerance:
    """Sai khác nhỏ hơn hoặc bằng ngưỡng này thì coi là "cùng phương án". Bắt buộc có người duyệt."""
    position_mm: float
    angle_deg: float
    diameter_mm: float
    length_mm: float
    approved_by: str

    def __post_init__(self):
        _validate_reviewer(
            self.approved_by,
            err_cls=DecisionError,
            context="ngưỡng so khớp PlanTolerance approved_by",
        )
        for field_name in ("position_mm", "angle_deg", "diameter_mm", "length_mm"):
            raw = getattr(self, field_name)
            val = _safe_finite(raw, f"PlanTolerance.{field_name}", err_cls=DecisionError)
            if val < 0.0:
                raise DecisionError(f"ngưỡng so khớp {field_name} phải >= 0")
            object.__setattr__(self, field_name, val)


def _unit_vec3(v, name: str) -> tuple[float, float, float]:
    if isinstance(v, (str, bytes)) or not hasattr(v, "__len__") or len(v) != 3:
        raise ValueError(f"{name} phải là vector 3D")
    coords = [_safe_finite(c, name, err_cls=ValueError) for c in v]
    n = math.hypot(coords[0], coords[1], coords[2])
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError(f"{name} là vector suy biến (độ dài ≈ 0)")
    return (coords[0] / n, coords[1] / n, coords[2] / n)


def angle_deg(a, b) -> float:
    """Góc (độ) giữa hai vector 3D hữu hạn khác 0, dùng atan2(|a×b|, a·b) để ổn định gần 0°."""
    ua = _unit_vec3(a, "a")
    ub = _unit_vec3(b, "b")
    cx = ua[1] * ub[2] - ua[2] * ub[1]
    cy = ua[2] * ub[0] - ua[0] * ub[2]
    cz = ua[0] * ub[1] - ua[1] * ub[0]
    cross_norm = math.hypot(cx, cy, cz)
    dot = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2]
    return math.degrees(math.atan2(cross_norm, dot))


def _vec3_finite(v, name: str) -> tuple[float, float, float]:
    if isinstance(v, (str, bytes)) or not hasattr(v, "__len__") or len(v) != 3:
        raise ValueError(f"{name} phải là tọa độ 3D")
    return (
        _safe_finite(v[0], name, err_cls=ValueError),
        _safe_finite(v[1], name, err_cls=ValueError),
        _safe_finite(v[2], name, err_cls=ValueError),
    )


def plan_deltas(ai: ImplantPlan, approved: ImplantPlan) -> dict:
    """Độ lệch có dấu (approved - ai) cho số, bool cho loại. Thể tích ghép None nếu một bên chưa tính."""
    ai_plat = _vec3_finite(ai.platform_lps, "ai.platform_lps")
    ap_plat = _vec3_finite(approved.platform_lps, "approved.platform_lps")
    ai_apex = _vec3_finite(ai.apex_lps, "ai.apex_lps")
    ap_apex = _vec3_finite(approved.apex_lps, "approved.apex_lps")
    ai_d = _safe_finite(ai.diameter_mm, "ai.diameter_mm", err_cls=ValueError)
    ap_d = _safe_finite(approved.diameter_mm, "approved.diameter_mm", err_cls=ValueError)
    ai_l = _safe_finite(ai.length_mm, "ai.length_mm", err_cls=ValueError)
    ap_l = _safe_finite(approved.length_mm, "approved.length_mm", err_cls=ValueError)

    gv = None
    if ai.graft_volume_mm3 is not None and approved.graft_volume_mm3 is not None:
        ai_gv = _safe_finite(ai.graft_volume_mm3, "ai.graft_volume_mm3", err_cls=ValueError)
        ap_gv = _safe_finite(approved.graft_volume_mm3, "approved.graft_volume_mm3", err_cls=ValueError)
        gv = ap_gv - ai_gv
        if not math.isfinite(gv):
            raise ValueError("graft_volume_mm3 delta không hữu hạn")
    elif ai.graft_volume_mm3 is not None:
        _safe_finite(ai.graft_volume_mm3, "ai.graft_volume_mm3", err_cls=ValueError)
    elif approved.graft_volume_mm3 is not None:
        _safe_finite(approved.graft_volume_mm3, "approved.graft_volume_mm3", err_cls=ValueError)

    plat_shift = math.dist(ap_plat, ai_plat)
    apex_shift = math.dist(ap_apex, ai_apex)
    diam_delta = ap_d - ai_d
    len_delta = ap_l - ai_l
    if not (
        math.isfinite(plat_shift)
        and math.isfinite(apex_shift)
        and math.isfinite(diam_delta)
        and math.isfinite(len_delta)
    ):
        raise ValueError("plan_deltas tràn miền số thực hữu hạn")

    gv_changed = (
        (ai.graft_volume_mm3 is None) != (approved.graft_volume_mm3 is None)
        or (gv is not None and abs(gv) > 1e-9)
    )
    return {
        "platform_shift_mm": plat_shift,
        "apex_shift_mm": apex_shift,
        "axis_angle_deg": angle_deg(ai.axis_lps, approved.axis_lps),
        "diameter_mm": diam_delta,
        "length_mm": len_delta,
        "implant_kind_changed": approved.implant_kind != ai.implant_kind,
        "graft_type_changed": approved.graft_type != ai.graft_type,
        "graft_volume_mm3": gv,
        "graft_volume_changed": gv_changed,
        "catalog_ref_changed": approved.catalog_ref != ai.catalog_ref,
    }


def changed_fields(d: dict) -> list[str]:
    """Các mục có thay đổi khác 0 (chính xác, không dùng ngưỡng). Mỗi mục cần một lý do."""
    if not isinstance(d, dict):
        raise ValueError("deltas phải là dict")
    out: list[str] = []
    gv_val = d.get("graft_volume_mm3")
    gv_numeric_changed = False
    if gv_val is not None:
        if isinstance(gv_val, _BOOL_TYPES):
            raise ValueError("graft_volume_mm3 không nhận bool")
        gv_f = _safe_finite(gv_val, "graft_volume_mm3", err_cls=ValueError)
        gv_numeric_changed = abs(gv_f) > 1e-9
    for k, v in d.items():
        if k == "graft_volume_changed" and gv_numeric_changed:
            continue
        is_bool_key = isinstance(k, str) and k.endswith("_changed")
        if isinstance(v, _BOOL_TYPES):
            if not is_bool_key:
                raise ValueError(f"{k} là trường số, không nhận bool")
            if bool(v):
                out.append(k)
        elif v is not None:
            if is_bool_key:
                raise ValueError(f"{k} phải là bool")
            vf = _safe_finite(v, str(k), err_cls=ValueError)
            if abs(vf) > 1e-9:
                out.append(k)
    return out


def same_plan(a: ImplantPlan, b: ImplantPlan, tol: PlanTolerance) -> bool:
    d = plan_deltas(a, b)
    return (d["platform_shift_mm"] <= tol.position_mm and d["apex_shift_mm"] <= tol.position_mm
            and d["axis_angle_deg"] <= tol.angle_deg and abs(d["diameter_mm"]) <= tol.diameter_mm
            and abs(d["length_mm"]) <= tol.length_mm
            and not d["implant_kind_changed"] and not d["graft_type_changed"])
