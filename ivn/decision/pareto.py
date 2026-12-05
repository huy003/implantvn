"""Bước 2 của Decision Engine: tập Pareto (không trọng số).

A trội hơn B khi A không tệ hơn B ở mọi mục tiêu và tốt hơn hẳn ở ít nhất một mục tiêu.
Front 1 = các phương án không bị phương án nào trội hơn. Có thể có nhiều phương án,
không có "tốt nhất tuyệt đối"; bác sĩ chọn theo tình trạng và nhu cầu bệnh nhân.
"""
from __future__ import annotations

from .model import Candidate, DecisionError, _finite_number


def _validate_vector(vec: tuple[float, ...], label: str) -> tuple[float, ...]:
    if isinstance(vec, (str, bytes)) or not hasattr(vec, "__len__"):
        raise DecisionError(f"{label}: vector mục tiêu không hợp lệ")
    out = []
    for x in vec:
        val = _finite_number(x, label)
        out.append(0.0 if val == 0.0 else val)
    return tuple(out)


def _dominates_unchecked(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    strictly_better = False
    for x, y in zip(a, b):
        if x > y:
            return False
        if x < y:
            strictly_better = True
    return strictly_better


def objective_vector(c: Candidate, objectives) -> tuple[float, ...]:
    """Đổi về dạng 'càng nhỏ càng tốt'. Thiếu, sai kiểu, hoặc không hữu hạn -> lỗi (không đoán)."""
    out = []
    for o in objectives:
        v = c.metrics.get(o.metric)
        val = _finite_number(v, f"{c.id}: thiếu hoặc sai chỉ số mục tiêu {o.metric}")
        signed = val if o.sense == "min" else -val
        out.append(0.0 if signed == 0.0 else signed)
    return tuple(out)


def dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    va = _validate_vector(a, "dominates(a)")
    vb = _validate_vector(b, "dominates(b)")
    if len(va) != len(vb):
        raise DecisionError(f"độ dài vector mục tiêu không khớp: {len(va)} != {len(vb)}")
    return _dominates_unchecked(va, vb)


def non_dominated_sort(vectors: dict[str, tuple[float, ...]]) -> tuple[list[list[str]], dict[str, list[str]]]:
    """Trả (các front theo thứ tự, {id: danh sách id trội hơn nó}).

    Kiểm tra hữu hạn và đồng nhất chiều trước khi xếp front (fail closed).
    """
    if not vectors:
        return [], {}
    validated: dict[str, tuple[float, ...]] = {}
    dim: int | None = None
    for cid, vec in vectors.items():
        v = _validate_vector(vec, f"vector mục tiêu của {cid}")
        if dim is None:
            dim = len(v)
        elif len(v) != dim:
            raise DecisionError(f"vector mục tiêu của {cid} có độ dài {len(v)} != {dim}")
        validated[cid] = v

    ids = list(validated)
    dominated_by = {
        i: sorted(j for j in ids if j != i and _dominates_unchecked(validated[j], validated[i]))
        for i in ids
    }
    remaining, fronts = list(ids), []
    while remaining:
        rest = set(remaining)
        front = [i for i in remaining if not any(j in rest for j in dominated_by[i])]
        front_set = set(front)
        fronts.append(front)
        remaining = [i for i in remaining if i not in front_set]
    return fronts, dominated_by
