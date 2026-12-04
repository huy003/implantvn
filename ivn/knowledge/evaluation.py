"""Đánh giá Decision Engine từ Expert Knowledge Base.

Chỉ số (theo quyết định Owner 04/12/2026):
- Top-1 / Top-3 agreement: phương án chuyên gia duyệt khớp (theo PlanTolerance) một trong k phương án đầu.
- Tỷ lệ vi phạm ràng buộc chuyên môn: phương án đã trình bày bị chuyên gia đánh dấu vi phạm.
- Tỷ lệ được chấp nhận: accepted / edited / rejected_all.
- Mức hiệu chỉnh: trung vị và p90 của độ dời platform/apex, góc trục, đường kính, chiều dài.
- Thời gian lập kế hoạch: có engine so với phương pháp thông thường (khi có baseline).

Độ đồng thuận giữa hai chuyên gia là MỐC THAM CHIẾU, không phải giới hạn trên của engine.
Engine có thể vượt mốc này; báo cáo không cắt hay chuẩn hóa điểm theo nó.
"""
from __future__ import annotations

import numpy as np

from ivn.decision.model import ImplantPlan

from .corrections import PlanTolerance, same_plan


def _reviewed(records):
    return [r for r in records if r.get("proposal") and r.get("review")]


def _rate(num: int, den: int) -> dict:
    return {"n": den, "count": num, "rate": (num / den) if den else None}   # None, không phải 0


def agreement_at_k(records, k: int, tol: PlanTolerance) -> dict:
    """Mẫu số: các ca đã review và có phương án được duyệt (kể cả rejected_all có kế hoạch riêng)."""
    if k < 1:
        raise ValueError("k ≥ 1")
    hit = den = 0
    for r in _reviewed(records):
        ap = r["review"]["approved_plan"]
        if ap is None:
            continue
        den += 1
        plans = {c["id"]: ImplantPlan.from_dict(c["plan"]) for c in r["proposal"]["candidates"]}
        top = r["proposal"]["result"]["presented"][:k]
        if any(same_plan(plans[i], ImplantPlan.from_dict(ap), tol) for i in top):
            hit += 1
    return {"k": k, **_rate(hit, den)}


def constraint_violation_rate(records) -> dict:
    flagged = shown = 0
    for r in _reviewed(records):
        shown += len(r["proposal"]["result"]["presented"])
        flagged += len(r["review"]["flagged_violation_ids"])
    return _rate(flagged, shown)


def acceptance(records) -> dict:
    rs = _reviewed(records)
    out = {v: _rate(sum(r["review"]["verdict"] == v for r in rs), len(rs))
           for v in ("accepted", "edited", "rejected_all")}
    out["override_of_rejected"] = _rate(sum(bool(r["review"]["override_of_rejected"]) for r in rs), len(rs))
    return out


def correction_magnitude(records) -> dict:
    keys = ("platform_shift_mm", "apex_shift_mm", "axis_angle_deg", "diameter_mm", "length_mm")
    vals = {k: [] for k in keys}
    for r in _reviewed(records):
        d = r["review"]["deltas"]
        if d:
            for k in keys:
                vals[k].append(abs(d[k]))
    return {k: ({"n": len(v), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
                if v else {"n": 0, "median": None, "p90": None}) for k, v in vals.items()}


def planning_time(records) -> dict:
    pairs = [(r["review"]["planning_minutes"], r["review"]["baseline_minutes"]) for r in _reviewed(records)
             if r["review"]["planning_minutes"] and r["review"]["baseline_minutes"]]
    if not pairs:
        return {"n": 0, "median_engine_min": None, "median_baseline_min": None, "median_ratio": None}
    e, b = np.array(pairs, float).T
    return {"n": len(pairs), "median_engine_min": float(np.median(e)),
            "median_baseline_min": float(np.median(b)), "median_ratio": float(np.median(e / b))}


def inter_expert_reference(pairs, tol: PlanTolerance) -> dict:
    """pairs: [(plan_chuyên_gia_1, plan_chuyên_gia_2)] trên cùng ca. Mốc tham chiếu, không phải trần."""
    return {**_rate(sum(same_plan(a, b, tol) for a, b in pairs), len(pairs)),
            "role": "reference_not_ceiling"}


def evaluation_report(records, tol: PlanTolerance, *, ks=(1, 3), expert_pairs=None) -> dict:
    rep = {"n_reviewed": len(_reviewed(records)),
           "agreement": {f"top{k}": agreement_at_k(records, k, tol) for k in ks},
           "constraint_violation": constraint_violation_rate(records),
           "acceptance": acceptance(records),
           "correction": correction_magnitude(records),
           "planning_time": planning_time(records),
           "tolerance": vars(tol)}
    if expert_pairs is not None:
        rep["inter_expert_reference"] = inter_expert_reference(expert_pairs, tol)
    return rep
