"""Mô hình dữ liệu của Decision Engine.

Nguyên tắc:
- Tọa độ LPS mm (frame `CBCT_LPS`). Không đổi dấu ở đây; đổi frame chỉ qua `ivn.frames`.
- Không ngưỡng lâm sàng mặc định. Ràng buộc cứng và mục tiêu đến từ `DecisionConfig`
  có người duyệt (AGENTS.md luật 6). AI/agent không được là người duyệt.
- Không có trọng số: engine trả tập Pareto, bác sĩ chọn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SENSES = ("min", "max")
OPS = ("<=", ">=", "<", ">", "==", "!=")


class DecisionError(Exception):
    pass


def _is_ai(who: str) -> bool:
    w = (who or "").strip().lower()
    return not w or w == "ai" or w.startswith("agent") or w in {"claude", "gemini", "system"}


@dataclass(frozen=True)
class ImplantPlan:
    """Một phương án hình học cho một vị trí răng. Trục hướng từ platform về apex."""
    implant_kind: str                     # "standard", "short", "narrow"... theo catalog
    diameter_mm: float
    length_mm: float
    platform_lps: tuple[float, float, float]
    axis_lps: tuple[float, float, float]  # vector đơn vị, chiều platform -> apex
    graft_type: str                       # "none", "gbr", "sinus_lift_crestal", "sinus_lift_lateral"...
    graft_volume_mm3: float | None = None  # None = chưa tính, KHÔNG phải 0
    catalog_ref: str | None = None

    def __post_init__(self):
        if not (self.diameter_mm > 0 and self.length_mm > 0):
            raise DecisionError("đường kính và chiều dài implant phải > 0")
        if len(self.platform_lps) != 3 or len(self.axis_lps) != 3:
            raise DecisionError("platform_lps và axis_lps phải có 3 thành phần")
        a = np.asarray(self.axis_lps, float)
        n = float(np.linalg.norm(a))
        if not math.isfinite(n) or n < 1e-9:
            raise DecisionError("trục implant suy biến")
        object.__setattr__(self, "axis_lps", tuple(float(x) for x in a / n))
        object.__setattr__(self, "platform_lps", tuple(float(x) for x in self.platform_lps))
        if self.graft_type == "none" and self.graft_volume_mm3 not in (None, 0, 0.0):
            raise DecisionError("graft_type='none' nhưng có thể tích ghép")

    @property
    def apex_lps(self) -> tuple[float, float, float]:
        return tuple(float(x) for x in np.add(self.platform_lps, np.multiply(self.axis_lps, self.length_mm)))

    def to_dict(self) -> dict:
        return {"implant_kind": self.implant_kind, "diameter_mm": self.diameter_mm,
                "length_mm": self.length_mm, "platform_lps": list(self.platform_lps),
                "axis_lps": list(self.axis_lps), "graft_type": self.graft_type,
                "graft_volume_mm3": self.graft_volume_mm3, "catalog_ref": self.catalog_ref}

    @classmethod
    def from_dict(cls, d: dict) -> "ImplantPlan":
        return cls(implant_kind=d["implant_kind"], diameter_mm=float(d["diameter_mm"]),
                   length_mm=float(d["length_mm"]), platform_lps=tuple(d["platform_lps"]),
                   axis_lps=tuple(d["axis_lps"]), graft_type=d["graft_type"],
                   graft_volume_mm3=d.get("graft_volume_mm3"), catalog_ref=d.get("catalog_ref"))


@dataclass(frozen=True)
class Candidate:
    """Phương án ứng viên + các chỉ số đã đo (từ ivn.geom, ivn.cost...).

    Chỉ số None/NaN nghĩa là KHÔNG tính được. Engine coi đó là không đạt (fail closed).
    """
    id: str
    plan: ImplantPlan
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        # NaN (không tính được) lưu thành null để JSON hợp lệ; ý nghĩa giữ nguyên
        m = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in self.metrics.items()}
        return {"id": self.id, "plan": self.plan.to_dict(), "metrics": m}

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        return cls(id=d["id"], plan=ImplantPlan.from_dict(d["plan"]), metrics=dict(d.get("metrics", {})))


@dataclass(frozen=True)
class Constraint:
    """Ràng buộc chuyên môn cứng: metric <op> value. Vi phạm -> loại, không cân đo."""
    id: str
    metric: str
    op: str
    value: object
    source: str            # tài liệu/quyết định nào đặt ngưỡng này (bắt buộc)

    def __post_init__(self):
        if self.op not in OPS:
            raise DecisionError(f"ràng buộc {self.id}: toán tử {self.op!r} không hỗ trợ")
        if not (self.source or "").strip():
            raise DecisionError(f"ràng buộc {self.id}: thiếu nguồn ngưỡng")
        if self.op in ("<=", ">=", "<", ">") and (isinstance(self.value, bool)
                                                   or not isinstance(self.value, (int, float))):
            raise DecisionError(f"ràng buộc {self.id}: {self.op} cần ngưỡng số")


@dataclass(frozen=True)
class Objective:
    """Một tiêu chí so sánh. Không có trọng số."""
    metric: str
    sense: str              # "min" | "max"
    label: str = ""

    def __post_init__(self):
        if self.sense not in SENSES:
            raise DecisionError(f"mục tiêu {self.metric}: sense phải là min/max")


@dataclass(frozen=True)
class DecisionConfig:
    version: str
    approved_by: str
    constraints: tuple[Constraint, ...]
    objectives: tuple[Objective, ...]

    def __post_init__(self):
        if _is_ai(self.approved_by):
            raise DecisionError("config ràng buộc/mục tiêu phải do người có chuyên môn duyệt, không phải AI/agent")
        if not self.objectives:
            raise DecisionError("cần ít nhất một mục tiêu")
        ms = [o.metric for o in self.objectives]
        if len(set(ms)) != len(ms):
            raise DecisionError("mục tiêu bị trùng metric")
        ids = [c.id for c in self.constraints]
        if len(set(ids)) != len(ids):
            raise DecisionError("id ràng buộc bị trùng")

    @classmethod
    def from_dict(cls, raw: dict) -> "DecisionConfig":
        for k in ("version", "approved_by", "constraints", "objectives"):
            if k not in raw:
                raise DecisionError(f"config thiếu khóa {k!r}")
        return cls(version=str(raw["version"]), approved_by=str(raw["approved_by"]),
                   constraints=tuple(Constraint(**c) for c in raw["constraints"]),
                   objectives=tuple(Objective(**o) for o in raw["objectives"]))

    def to_dict(self) -> dict:
        return {"version": self.version, "approved_by": self.approved_by,
                "constraints": [vars(c) for c in self.constraints],
                "objectives": [vars(o) for o in self.objectives]}
