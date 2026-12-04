"""Bước 2 của Decision Engine: tập Pareto (không trọng số).

A trội hơn B khi A không tệ hơn B ở mọi mục tiêu và tốt hơn hẳn ở ít nhất một mục tiêu.
Front 1 = các phương án không bị phương án nào trội hơn. Có thể có nhiều phương án,
không có "tốt nhất tuyệt đối"; bác sĩ chọn theo tình trạng và nhu cầu bệnh nhân.
"""
from __future__ import annotations

import math

from .model import Candidate, DecisionError


def objective_vector(c: Candidate, objectives) -> tuple[float, ...]:
    """Đổi về dạng 'càng nhỏ càng tốt'. Thiếu chỉ số -> lỗi (không đoán)."""
    out = []
    for o in objectives:
        v = c.metrics.get(o.metric)
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v):
            raise DecisionError(f"{c.id}: thiếu hoặc sai chỉ số mục tiêu {o.metric}={v!r}")
        out.append(float(v) if o.sense == "min" else -float(v))
    return tuple(out)


def dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def non_dominated_sort(vectors: dict[str, tuple[float, ...]]) -> tuple[list[list[str]], dict[str, list[str]]]:
    """Trả (các front theo thứ tự, {id: danh sách id trội hơn nó}). Giữ thứ tự chèn trong mỗi front."""
    ids = list(vectors)
    dominated_by = {i: [j for j in ids if j != i and dominates(vectors[j], vectors[i])] for i in ids}
    remaining, fronts = list(ids), []
    while remaining:
        rest = set(remaining)
        front = [i for i in remaining if not any(j in rest for j in dominated_by[i])]
        fronts.append(front)
        remaining = [i for i in remaining if i not in front]
    return fronts, dominated_by
