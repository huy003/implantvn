"""Bước 1 của Decision Engine: loại phương án vi phạm ràng buộc chuyên môn cứng.

Fail closed: chỉ số thiếu, None, NaN, ±Inf hoặc sai kiểu -> coi là vi phạm (loại ứng viên đó,
không làm sập toàn bộ lần chạy). Một phương án không chứng minh được là đạt thì không được đưa
lên cho bác sĩ như phương án hợp lệ.
"""
from __future__ import annotations

import math
import operator

from .model import (
    _BOOL_TYPES,
    _REAL_NUM_TYPES,
    Candidate,
    Constraint,
    DecisionError,
    _to_py_number,
)

_CMP = {"<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt,
        "==": operator.eq, "!=": operator.ne}


def _missing(v: object) -> bool:
    if v is None:
        return True
    if not isinstance(v, _BOOL_TYPES) and isinstance(v, _REAL_NUM_TYPES):
        try:
            return not math.isfinite(float(v))
        except (TypeError, ValueError, OverflowError):
            return True
    return False


def check(c: Candidate, cons: Constraint) -> str | None:
    """Trả None nếu đạt, ngược lại trả lý do (tiếng Việt, có số). Không raise vì ứng viên sai kiểu."""
    v = c.metrics.get(cons.metric)
    if _missing(v):
        return f"{cons.id}: không tính được {cons.metric}"

    if cons.op in ("<=", ">=", "<", ">"):
        try:
            num_v = _to_py_number(v, cons.metric)
            num_t = _to_py_number(cons.value, cons.id)
        except DecisionError:
            return f"{cons.id}: {cons.metric}={v!r} sai kiểu cho phép so sánh {cons.op} {cons.value}"
        if _CMP[cons.op](num_v, num_t):
            return None
        return f"{cons.id}: {cons.metric}={num_v} vi phạm {cons.op} {cons.value}"

    # == / != : ép kiểu nghiêm ngặt (bool chỉ so với bool, số chỉ so với số hữu hạn, str với str)
    target = cons.value
    if isinstance(target, _BOOL_TYPES):
        if not isinstance(v, _BOOL_TYPES):
            return f"{cons.id}: {cons.metric}={v!r} sai kiểu (cần bool cho {cons.op} {target})"
        if _CMP[cons.op](bool(v), bool(target)):
            return None
        return f"{cons.id}: {cons.metric}={bool(v)} vi phạm {cons.op} {bool(target)}"

    if isinstance(target, _REAL_NUM_TYPES):
        try:
            num_v = _to_py_number(v, cons.metric)
            num_t = _to_py_number(target, cons.id)
        except DecisionError:
            return f"{cons.id}: {cons.metric}={v!r} sai kiểu (cần số hữu hạn cho {cons.op} {target})"
        if _CMP[cons.op](num_v, num_t):
            return None
        return f"{cons.id}: {cons.metric}={num_v} vi phạm {cons.op} {target}"

    if isinstance(target, str):
        if not isinstance(v, str):
            return f"{cons.id}: {cons.metric}={v!r} sai kiểu (cần chuỗi cho {cons.op} {target!r})"
        if _CMP[cons.op](v, target):
            return None
        return f"{cons.id}: {cons.metric}={v!r} vi phạm {cons.op} {target!r}"

    return f"{cons.id}: không so sánh được {cons.metric}={v!r} với {target!r}"


def violations(c: Candidate, constraints) -> list[str]:
    return [r for r in (check(c, k) for k in constraints) if r is not None]


def filter_feasible(cands, constraints) -> tuple[list[Candidate], dict[str, list[str]]]:
    """Tách (đạt, {id: lý do loại}). Giữ thứ tự đầu vào."""
    cons = tuple(constraints)
    ok, rejected = [], {}
    for c in cands:
        v = violations(c, cons)
        if v:
            rejected[c.id] = v
        else:
            ok.append(c)
    return ok, rejected
