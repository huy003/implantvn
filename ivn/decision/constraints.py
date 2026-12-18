"""Bước 1 của Decision Engine: loại phương án vi phạm ràng buộc chuyên môn cứng.

Fail closed: chỉ số thiếu, None, NaN, ±Inf hoặc sai kiểu -> coi là vi phạm (loại ứng viên đó,
không làm sập toàn bộ lần chạy). Một phương án không chứng minh được là đạt thì không được đưa
lên cho bác sĩ như phương án hợp lệ.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import operator

from .model import (
    _BOOL_TYPES,
    _EXACT_BOOL_TYPES,
    _EXACT_INT_TYPES,
    _EXACT_REAL_NUM_TYPES,
    _MAX_DECISION_ITEMS,
    Candidate,
    Constraint,
    DecisionError,
    _materialize_iterable_tuple,
    _snapshot_candidate,
    _snapshot_metrics_dict,
    _to_py_number,
)

_CMP = {"<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt,
        "==": operator.eq, "!=": operator.ne}


# Lý do loại đi vào ``DecisionResult.rejected`` rồi vào EKB, nơi cổng PHI chặn dãy >= 9 chữ số liền và
# thẻ DICOM 8 ký tự hex (vd. "00100010", "1.0010500e" -> "0010500e"). Vì vậy mọi số trong thông báo có
# tối đa 7 chữ số liền ở dạng thường, hoặc dạng khoa học ".6e"/".5e" (<= 6 chữ số thập phân + "e" = 7 ký tự
# hex), không bao giờ đủ 8 ký tự hex liền nhau. Chỉ đổi chữ hiển thị; phép so sánh vẫn dùng giá trị gốc.
_MSG_MAX_DIGITS = 7


def _fmt_msg_num(x: object, sig: int = 6) -> str:
    if type(x) in _EXACT_INT_TYPES:
        i = int(x)  # type: ignore[call-overload]
        if abs(i) < 10 ** _MSG_MAX_DIGITS:
            return str(i)
    f = float(x)  # type: ignore[arg-type]
    if not math.isfinite(f):
        return repr(f)
    if f.is_integer() and abs(f) < 10.0 ** (_MSG_MAX_DIGITS - 1):
        return repr(f)  # float nguyên giữ ".0" (vd. "1.0"), <= 6 + 1 chữ số
    s = format(f, f".{sig}g")
    if sum(ch.isdigit() for ch in s.split("e")[0]) > _MSG_MAX_DIGITS:
        s = format(f, f".{sig - 1}e")
    return s


def _fmt_msg_pair(value: object, target: object) -> tuple[str, str]:
    """(giá trị, ngưỡng) dạng chữ ngắn; nếu làm tròn khiến hai số trông bằng nhau thì hiện 7 chữ số có nghĩa."""
    sv, st = _fmt_msg_num(value), _fmt_msg_num(target)
    v, t = float(value), float(target)  # type: ignore[arg-type]
    if sv == st and v != t:
        sv, st = format(v, ".6e"), format(t, ".6e")
        if sv == st:
            sv = f"{sv} (sát ngưỡng, lệch dưới độ phân giải hiển thị)"
    return sv, st


def _fmt_msg_val(x: object) -> str:
    """Giá trị sai kiểu trong thông báo: bool/số hiển thị an toàn, kiểu khác chỉ nêu tên kiểu (không lặp nội dung)."""
    if type(x) in _EXACT_BOOL_TYPES:
        return str(bool(x))
    if type(x) in _EXACT_REAL_NUM_TYPES:
        try:
            return _fmt_msg_num(x)
        except (TypeError, ValueError, OverflowError):
            pass
    return f"<{type(x).__name__}>"


def _missing(v: object) -> bool:
    if v is None:
        return True
    if type(v) in _EXACT_REAL_NUM_TYPES:
        try:
            return not math.isfinite(float(v))  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            return True
    return False


def _check_metrics(metrics: dict[str, object], cons: Constraint) -> str | None:
    if not isinstance(cons, Constraint):
        raise DecisionError(f"ràng buộc phải là Constraint, nhận {type(cons).__name__}")
    if type(cons.op) is not str or cons.op not in _CMP:
        raise DecisionError(f"ràng buộc {cons.id}: toán tử {cons.op!r} không hỗ trợ")
    if type(cons.metric) is not str:
        raise DecisionError(f"ràng buộc {cons.id}: tên metric phải là str thuần")

    v = dict.get(metrics, cons.metric)
    if _missing(v):
        return f"{cons.id}: không tính được {cons.metric}"

    if cons.op in ("<=", ">=", "<", ">"):
        try:
            num_v = _to_py_number(v, cons.metric)
            num_t = _to_py_number(cons.value, cons.id)
        except DecisionError:
            return f"{cons.id}: {cons.metric}={_fmt_msg_val(v)} sai kiểu cho phép so sánh {cons.op} {_fmt_msg_val(cons.value)}"
        if _CMP[cons.op](num_v, num_t):
            return None
        sv, st = _fmt_msg_pair(num_v, num_t)
        return f"{cons.id}: {cons.metric}={sv} vi phạm {cons.op} {st}"

    # == / != : ép kiểu nghiêm ngặt (bool thuần chỉ so với bool thuần, số thực thuần chỉ so với số hữu hạn, str thuần với str thuần)
    target = cons.value
    if type(target) in _EXACT_BOOL_TYPES:
        if type(v) not in _EXACT_BOOL_TYPES:
            return f"{cons.id}: {cons.metric}={_fmt_msg_val(v)} sai kiểu (cần bool cho {cons.op} {bool(target)})"
        if _CMP[cons.op](bool(v), bool(target)):
            return None
        return f"{cons.id}: {cons.metric}={bool(v)} vi phạm {cons.op} {bool(target)}"

    if type(target) in _EXACT_REAL_NUM_TYPES:
        try:
            num_v = _to_py_number(v, cons.metric)
            num_t = _to_py_number(target, cons.id)
        except DecisionError:
            return f"{cons.id}: {cons.metric}={_fmt_msg_val(v)} sai kiểu (cần số hữu hạn cho {cons.op} {_fmt_msg_val(target)})"
        if _CMP[cons.op](num_v, num_t):
            return None
        sv, st = _fmt_msg_pair(num_v, num_t)
        return f"{cons.id}: {cons.metric}={sv} vi phạm {cons.op} {st}"

    if type(target) is str:
        if type(v) is not str:
            return f"{cons.id}: {cons.metric}={_fmt_msg_val(v)} sai kiểu (cần chuỗi cho {cons.op} {target!r})"
        if _CMP[cons.op](v, target):
            return None
        return f"{cons.id}: {cons.metric}={_fmt_msg_val(v)} vi phạm {cons.op} {target!r}"

    return f"{cons.id}: không so sánh được {cons.metric}={_fmt_msg_val(v)} với {_fmt_msg_val(target)}"


def _materialize_constraints(constraints: object) -> tuple[Constraint, ...]:
    raw_items = _materialize_iterable_tuple(constraints, "constraints")
    cons_list: list[Constraint] = []
    for item in raw_items:
        if not isinstance(item, Constraint):
            raise DecisionError(
                f"mọi phần tử trong constraints phải là Constraint, nhận {type(item).__name__}"
            )
        cons_list.append(item)
    return tuple(cons_list)


def check(c: Candidate, cons: Constraint) -> str | None:
    """Trả None nếu đạt, ngược lại trả lý do (tiếng Việt, có số). Không raise vì ứng viên sai kiểu."""
    if not isinstance(c, Candidate):
        raise DecisionError(f"c phải là Candidate, nhận {type(c).__name__}")
    snap = _snapshot_metrics_dict(c.metrics)
    return _check_metrics(snap, cons)


def violations(c: Candidate, constraints) -> list[str]:
    snap_c = _snapshot_candidate(c)
    cons = _materialize_constraints(constraints)
    out: list[str] = []
    for k in cons:
        r = _check_metrics(snap_c.metrics, k)
        if r is not None:
            out.append(r)
    return out


def filter_feasible(cands, constraints) -> tuple[list[Candidate], dict[str, list[str]]]:
    """Tách (đạt, {id: lý do loại}). Giữ thứ tự đầu vào."""
    cons = _materialize_constraints(constraints)
    if (
        cands is None
        or isinstance(cands, (*_BOOL_TYPES, str, bytes, bytearray, Mapping))
        or not hasattr(cands, "__iter__")
    ):
        raise DecisionError("cands phải là dãy các Candidate")
    try:
        it = iter(cands)
    except TypeError as exc:
        raise DecisionError(f"cands phải là dãy các Candidate: {exc}") from exc

    # Chụp bản sao từng Candidate ngay khi kéo khỏi iterator (trước khi tiến generator).
    snapshots: list[Candidate] = []
    for raw_cand in it:
        snapshots.append(_snapshot_candidate(raw_cand))
        if len(snapshots) > _MAX_DECISION_ITEMS:
            raise DecisionError(f"cands vượt quá giới hạn số phần tử ({_MAX_DECISION_ITEMS})")

    ok: list[Candidate] = []
    rejected: dict[str, list[str]] = {}
    for snap_c in snapshots:
        v: list[str] = []
        for k in cons:
            r = _check_metrics(snap_c.metrics, k)
            if r is not None:
                v.append(r)
        if v:
            rejected[snap_c.id] = v
        else:
            ok.append(snap_c)
    return ok, rejected
