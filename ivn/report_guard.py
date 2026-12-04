"""Chặn LLM bịa số: mọi con số trong văn bản phải khớp một giá trị trong case JSON đã duyệt.

Dùng trước khi render bất kỳ đoạn văn nào do LLM viết vào PDF/UI.
"""
from __future__ import annotations

import re

_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:[.\s]\d{3})+|\d+(?:[.,]\d+)?)\s*(mm³|mm3|mm|cm³|cm3|%|triệu|VND|đ)?", re.I)


def _norm(token: str) -> float:
    t = token.strip()
    if re.fullmatch(r"\d{1,3}(?:[.\s]\d{3})+", t):     # 25.000.000 / 25 000 000
        return float(re.sub(r"[.\s]", "", t))
    return float(t.replace(",", "."))


def allowed_values(case: dict) -> set[float]:
    vals: set[float] = set()

    def walk(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            vals.add(round(float(x), 2))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk(case)
    return vals


def check_text(text: str, case: dict, *, ignore_small_ints: int = 3) -> list[str]:
    """Trả danh sách số 'lạ'. Rỗng = OK. Số nguyên nhỏ (đếm 'phương án 1, 2') bỏ qua tới ignore_small_ints;
    FDI hai chữ số phải có trong case (site_fdi)."""
    allowed = allowed_values(case)
    bad = []
    for m in _NUM.finditer(text):
        tok = m.group(1)
        try:
            v = _norm(tok)
        except ValueError:
            bad.append(tok)
            continue
        if v.is_integer() and v <= ignore_small_ints and not m.group(2):
            continue
        if round(v, 2) not in allowed:
            bad.append(m.group(0).strip())
    return bad


def guard(text: str, case: dict, fallback: str) -> tuple[str, list[str]]:
    bad = check_text(text, case)
    return (fallback, bad) if bad else (text, [])
