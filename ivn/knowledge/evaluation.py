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

import math

import numpy as np

from ivn.decision.model import _BOOL_TYPES, ImplantPlan

from .corrections import PlanTolerance, same_plan
from .store import KnowledgeError


def _reviewed(records):
    return [r for r in records if r.get("proposal") and r.get("review")]


def _rate(num: int, den: int) -> dict:
    return {"n": den, "count": num, "rate": (num / den) if den else None}   # None, không phải 0


def _validate_k(k) -> int:
    if isinstance(k, _BOOL_TYPES) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k phải là số nguyên dương, không nhận {k!r}")
    k_int = int(k)
    if k_int < 1:
        raise ValueError("k >= 1")
    return k_int


def agreement_at_k(records, k: int, tol: PlanTolerance) -> dict:
    """Mẫu số: các ca đã review có phương án duyệt HOẶC verdict=='rejected_all' (tính là không khớp)."""
    k_int = _validate_k(k)
    recs = list(records)
    hit = den = 0
    for r in _reviewed(recs):
        rev = r["review"]
        ap = rev.get("approved_plan")
        if ap is None:
            if rev.get("verdict") == "rejected_all":
                den += 1
            continue
        den += 1
        plans = {c["id"]: ImplantPlan.from_dict(c["plan"]) for c in r["proposal"]["candidates"]}
        top = r["proposal"]["result"]["presented"][:k_int]
        approved = ImplantPlan.from_dict(ap)
        if any(i in plans and same_plan(plans[i], approved, tol) for i in top):
            hit += 1
    return {"k": k_int, **_rate(hit, den)}


def constraint_violation_rate(records) -> dict:
    recs = list(records)
    flagged = shown = 0
    for r in _reviewed(recs):
        presented = list(dict.fromkeys(r["proposal"]["result"]["presented"]))
        presented_set = set(presented)
        shown += len(presented)
        unique_flagged = {fid for fid in r["review"]["flagged_violation_ids"] if fid in presented_set}
        flagged += len(unique_flagged)
    return _rate(flagged, shown)


def acceptance(records) -> dict:
    rs = _reviewed(list(records))
    out = {v: _rate(sum(r["review"]["verdict"] == v for r in rs), len(rs))
           for v in ("accepted", "edited", "rejected_all")}
    out["override_of_rejected"] = _rate(sum(bool(r["review"]["override_of_rejected"]) for r in rs), len(rs))
    return out


def _strict_finite_delta(raw: object, field_name: str) -> float:
    if isinstance(raw, _BOOL_TYPES) or not isinstance(raw, (int, float, np.integer, np.floating)):
        raise KnowledgeError(f"{field_name} phải là số thực hữu hạn, không nhận bool hoặc kiểu khác")
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise KnowledgeError(f"{field_name} vượt giới hạn số thực float64") from None
    if not math.isfinite(val):
        raise KnowledgeError(f"{field_name} không được là NaN/Inf")
    return val


def _strict_optional_positive_minutes(raw: object, field_name: str) -> float | None:
    if raw is None:
        return None
    val = _strict_finite_delta(raw, field_name)
    if not val > 0.0:
        raise KnowledgeError(f"{field_name} phải > 0 hoặc None")
    return val


def _safe_quantile(vals: list[float], q: float, field_name: str) -> float:
    """Overflow-safe linear-interpolation quantile/median matching NumPy's default linear method."""
    if not vals:
        raise KnowledgeError(f"{field_name}: không thể tính phân vị trên dãy rỗng")
    s = sorted(float(x) for x in vals)
    n = len(s)
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    a = s[lo]
    b = s[hi]
    if lo == hi:
        out = a
    else:
        t = pos - lo
        diff = b - a
        if math.isfinite(diff):
            out = a + diff * t
        else:
            out = a * (1.0 - t) + b * t
    if not math.isfinite(out):
        raise KnowledgeError(f"{field_name}: kết quả thống kê không hữu hạn")
    return float(out)


def correction_magnitude(records) -> dict:
    recs = list(records)
    keys = ("platform_shift_mm", "apex_shift_mm", "axis_angle_deg", "diameter_mm", "length_mm")
    vals = {k: [] for k in keys}
    for r in _reviewed(recs):
        d = r["review"]["deltas"]
        if d is not None:
            if not isinstance(d, dict):
                raise KnowledgeError("deltas trong review phải là dict hoặc None")
            for k in keys:
                if k not in d:
                    raise KnowledgeError(f"deltas thiếu khóa {k}")
                vals[k].append(abs(_strict_finite_delta(d[k], f"deltas.{k}")))
    return {
        k: (
            {
                "n": len(v),
                "median": _safe_quantile(v, 0.5, f"correction.{k}.median"),
                "p90": _safe_quantile(v, 0.9, f"correction.{k}.p90"),
            }
            if v
            else {"n": 0, "median": None, "p90": None}
        )
        for k, v in vals.items()
    }


def planning_time(records) -> dict:
    pairs: list[tuple[float, float]] = []
    for r in _reviewed(list(records)):
        rev = r["review"]
        if not isinstance(rev, dict):
            raise KnowledgeError("review phải là dict")
        pm = _strict_optional_positive_minutes(rev.get("planning_minutes"), "planning_minutes")
        bm = _strict_optional_positive_minutes(rev.get("baseline_minutes"), "baseline_minutes")
        if pm is not None and bm is not None:
            pairs.append((pm, bm))
    if not pairs:
        return {"n": 0, "median_engine_min": None, "median_baseline_min": None, "median_ratio": None}
    e, b = np.array(pairs, dtype=np.float64).T
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ratios = e / b
    if not bool(np.all(np.isfinite(ratios))):
        raise KnowledgeError("tỷ số planning_minutes / baseline_minutes không hữu hạn")
    return {
        "n": len(pairs),
        "median_engine_min": _safe_quantile(e.tolist(), 0.5, "planning_time.median_engine_min"),
        "median_baseline_min": _safe_quantile(b.tolist(), 0.5, "planning_time.median_baseline_min"),
        "median_ratio": _safe_quantile(ratios.tolist(), 0.5, "planning_time.median_ratio"),
    }


def inter_expert_reference(pairs, tol: PlanTolerance) -> dict:
    """pairs: [(plan_chuyên_gia_1, plan_chuyên_gia_2)] trên cùng ca. Mốc tham chiếu, không phải trần."""
    pairs_list = list(pairs)
    return {**_rate(sum(same_plan(a, b, tol) for a, b in pairs_list), len(pairs_list)),
            "role": "reference_not_ceiling"}


def evaluation_report(records, tol: PlanTolerance, *, ks=(1, 3), expert_pairs=None) -> dict:
    recs = list(records)
    ks_list = list(ks)
    rep = {"n_reviewed": len(_reviewed(recs)),
           "agreement": {f"top{_validate_k(k)}": agreement_at_k(recs, k, tol) for k in ks_list},
           "constraint_violation": constraint_violation_rate(recs),
           "acceptance": acceptance(recs),
           "correction": correction_magnitude(recs),
           "planning_time": planning_time(recs),
           "tolerance": vars(tol)}
    if expert_pairs is not None:
        rep["inter_expert_reference"] = inter_expert_reference(expert_pairs, tol)
    return rep
