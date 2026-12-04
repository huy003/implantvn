"""Bước 1 của Decision Engine: loại phương án vi phạm ràng buộc chuyên môn cứng.

Fail closed: chỉ số thiếu, None hoặc NaN -> coi là vi phạm, kèm lý do "không tính được".
Một phương án không chứng minh được là đạt thì không được đưa lên cho bác sĩ như phương án hợp lệ.
"""
from __future__ import annotations

import math
import operator

from .model import Candidate, Constraint, DecisionError

_CMP = {"<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt,
        "==": operator.eq, "!=": operator.ne}


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def check(c: Candidate, cons: Constraint) -> str | None:
    """Trả None nếu đạt, ngược lại trả lý do (tiếng Việt, có số)."""
    v = c.metrics.get(cons.metric)
    if _missing(v):
        return f"{cons.id}: không tính được {cons.metric}"
    if cons.op in ("<=", ">=", "<", ">") and (isinstance(v, bool) or not isinstance(v, (int, float))):
        raise DecisionError(f"{c.id}: {cons.metric}={v!r} không phải số")
    if _CMP[cons.op](v, cons.value):
        return None
    return f"{cons.id}: {cons.metric}={v} vi phạm {cons.op} {cons.value}"


def violations(c: Candidate, constraints) -> list[str]:
    return [r for r in (check(c, k) for k in constraints) if r is not None]


def filter_feasible(cands, constraints) -> tuple[list[Candidate], dict[str, list[str]]]:
    """Tách (đạt, {id: lý do loại}). Giữ thứ tự đầu vào."""
    ok, rejected = [], {}
    for c in cands:
        v = violations(c, constraints)
        if v:
            rejected[c.id] = v
        else:
            ok.append(c)
    return ok, rejected
