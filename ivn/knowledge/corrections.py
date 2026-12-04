"""Đo hiệu chỉnh của chuyên gia: sửa gì, sửa bao nhiêu. Lý do do người nhập (xem store.py).

Tất cả tọa độ LPS mm, góc độ. Không có ngưỡng "đáng kể" mặc định: so khớp dùng `PlanTolerance`
có người duyệt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ivn.decision.model import DecisionError, ImplantPlan, _is_ai

REASON_CODES = ("bone_volume", "anatomy_clearance", "prosthetic_axis", "soft_tissue", "implant_stock",
                "patient_preference", "cost", "surgeon_experience", "measurement_error", "other")


@dataclass(frozen=True)
class PlanTolerance:
    """Sai khác nhỏ hơn hoặc bằng ngưỡng này thì coi là "cùng phương án". Bắt buộc có người duyệt."""
    position_mm: float
    angle_deg: float
    diameter_mm: float
    length_mm: float
    approved_by: str

    def __post_init__(self):
        if _is_ai(self.approved_by):
            raise DecisionError("ngưỡng so khớp phải do người duyệt")
        if min(self.position_mm, self.angle_deg, self.diameter_mm, self.length_mm) < 0:
            raise DecisionError("ngưỡng so khớp phải ≥ 0")


def angle_deg(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def plan_deltas(ai: ImplantPlan, approved: ImplantPlan) -> dict:
    """Độ lệch có dấu (approved - ai) cho số, bool cho loại. Thể tích ghép None nếu một bên chưa tính."""
    gv = None
    if ai.graft_volume_mm3 is not None and approved.graft_volume_mm3 is not None:
        gv = float(approved.graft_volume_mm3) - float(ai.graft_volume_mm3)
    return {
        "platform_shift_mm": float(np.linalg.norm(np.subtract(approved.platform_lps, ai.platform_lps))),
        "apex_shift_mm": float(np.linalg.norm(np.subtract(approved.apex_lps, ai.apex_lps))),
        "axis_angle_deg": angle_deg(ai.axis_lps, approved.axis_lps),
        "diameter_mm": approved.diameter_mm - ai.diameter_mm,
        "length_mm": approved.length_mm - ai.length_mm,
        "implant_kind_changed": approved.implant_kind != ai.implant_kind,
        "graft_type_changed": approved.graft_type != ai.graft_type,
        "graft_volume_mm3": gv,
    }


def changed_fields(d: dict) -> list[str]:
    """Các mục có thay đổi khác 0 (chính xác, không dùng ngưỡng). Mỗi mục cần một lý do."""
    out = []
    for k, v in d.items():
        if isinstance(v, bool):
            if v:
                out.append(k)
        elif v is not None and abs(v) > 1e-9:
            out.append(k)
    return out


def same_plan(a: ImplantPlan, b: ImplantPlan, tol: PlanTolerance) -> bool:
    d = plan_deltas(a, b)
    return (d["platform_shift_mm"] <= tol.position_mm and d["apex_shift_mm"] <= tol.position_mm
            and d["axis_angle_deg"] <= tol.angle_deg and abs(d["diameter_mm"]) <= tol.diameter_mm
            and abs(d["length_mm"]) <= tol.length_mm
            and not d["implant_kind_changed"] and not d["graft_type_changed"])
