"""Mô hình dữ liệu của Decision Engine.

Nguyên tắc:
- Tọa độ LPS mm (frame `CBCT_LPS`). Không đổi dấu ở đây; đổi frame chỉ qua `ivn.frames`.
- Không ngưỡng lâm sàng mặc định. Ràng buộc cứng và mục tiêu đến từ `DecisionConfig`
  có người duyệt (AGENTS.md luật 6). AI/agent không được là người duyệt.
- Không có trọng số: engine trả tập Pareto, bác sĩ chọn.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ivn.phi_f06_guard import _CONFUSABLE_MAP, _has_non_latin_script_letter

SENSES = ("min", "max")
OPS = ("<=", ">=", "<", ">", "==", "!=")

_EXACT_BOOL_TYPES = frozenset({bool, np.bool_})
_EXACT_NP_INT_TYPES = frozenset({
    np.byte,
    np.short,
    np.intc,
    np.int_,
    np.longlong,
    np.intp,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.ubyte,
    np.ushort,
    np.uintc,
    np.uint,
    np.ulonglong,
    np.uintp,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    *(
        cls
        for cls in (*np.signedinteger.__subclasses__(), *np.unsignedinteger.__subclasses__())
        if cls is not np.timedelta64 and cls.__module__ == "numpy"
    ),
})
_EXACT_NP_FLOAT_TYPES = frozenset({
    np.half,
    np.single,
    np.double,
    np.longdouble,
    np.float16,
    np.float32,
    np.float64,
    *(
        cls
        for cls in np.floating.__subclasses__()
        if cls.__module__ == "numpy"
    ),
})
_EXACT_INT_TYPES = frozenset({int}) | _EXACT_NP_INT_TYPES
_EXACT_FLOAT_TYPES = frozenset({float}) | _EXACT_NP_FLOAT_TYPES
_EXACT_REAL_NUM_TYPES = _EXACT_INT_TYPES | _EXACT_FLOAT_TYPES

_BOOL_TYPES = (bool, np.bool_)
_REAL_NUM_TYPES = tuple(_EXACT_REAL_NUM_TYPES)
_MAX_DECISION_ITEMS = 1_000_000
_MAX_METRIC_NESTING_DEPTH = 32


class _InvalidMetricSentinel:
    """Singleton đánh dấu giá trị metric không hợp lệ (giữ nguyên định danh qua copy/deepcopy)."""

    __slots__ = ()

    def __copy__(self) -> "_InvalidMetricSentinel":
        return self

    def __deepcopy__(self, memo: object) -> "_InvalidMetricSentinel":
        return self

    def __repr__(self) -> str:
        return "<INVALID_METRIC_VALUE>"


_UNCOPYABLE_METRIC_VALUE = _InvalidMetricSentinel()

_REVIEWERS_PATH = Path(__file__).resolve().parents[2] / "config" / "reviewers.json"

_AI_EXACT_TOKENS = frozenset({
    "ai",
    "llm",
    "bot",
    "chatbot",
    "gpt",
    "chatgpt",
    "openai",
    "anthropic",
    "claude",
    "gemini",
    "copilot",
    "codex",
    "agent",
    "subagent",
    "system",
    "auto",
    "autogen",
    "autogpt",
    "assistant",
    "neon",
    "carbon",
    "hydrogen",
    "antigravity",
    "deepseek",
    "llama",
    "mistral",
    "sonnet",
    "opus",
    "haiku",
    "none",
    "null",
    "nan",
    "automated",
})
_AI_MODEL_VERSIONED = re.compile(
    r"(?:%s)\d\w*" % "|".join(sorted(_AI_EXACT_TOKENS - {"none", "null", "nan"}, key=len, reverse=True))
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TRAILING_DIGITS_RE = re.compile(r"\d+\Z")


_FORBIDDEN_DISPLAY_METRICS = frozenset({
    "residual_bone_height_display_mm",
    "residual_bone_height_display_uncertified_mm",
    "rbh_display_mm",
    "rbh_display_uncertified_mm",
})
_FORBIDDEN_DISPLAY_METRICS_STRIPPED = frozenset({
    "residualboneheightdisplaymm",
    "residualboneheightdisplayuncertifiedmm",
    "rbhdisplaymm",
    "rbhdisplayuncertifiedmm",
})
_RESERVED_OPTIONAL_SAFETY_METRICS = frozenset({
    "clearance_canal_path_mm",
    "clearance_canal_path_effective_mm",
    "collision_canal_path",
    "clearance_drill_canal_mm",
    "clearance_drill_canal_effective_mm",
    "collision_drill_canal",
    "clearance_canal_min_effective_mm",
    "pair_min_surface_distance_mm",
    "pair_max_axis_angle_deg",
    "pair_violation_count",
    "pair_overlap",
})
_CANONICAL_ADAPTER_METRICS = frozenset({
    "clearance_canal_mm",
    "clearance_canal_effective_mm",
    "collision_canal",
    "clearance_sinus_mm",
    "clearance_sinus_effective_mm",
    "collision_sinus",
    "clearance_root_mm",
    "clearance_root_effective_mm",
    "collision_root",
    "residual_bone_height_mm",
    "residual_bone_height_effective_mm",
    "residual_bone_height_display_uncertified_mm",
    "min_ridge_width_mm",
    "max_width_deficit_mm",
    "planned_graft_volume_mm3",
    "sinus_lift_mm",
    "prosthetic_angle_deg",
    "platform_offset_mm",
    "intervention_level",
    "estimated_cost_vnd",
    "cost_has_uncertain_components",
    "in_catalog",
    "discretization_uncertainty_mm",
})
_RESERVED_METRIC_NAMES = _RESERVED_OPTIONAL_SAFETY_METRICS | _CANONICAL_ADAPTER_METRICS

_STRIP_METRIC_UNICODE_CATS = frozenset({"Mn", "Mc", "Me", "Cf", "Cc", "Zs", "Zl", "Zp"})
_STRIP_MODIFIER_UNICODE_CATS = _STRIP_METRIC_UNICODE_CATS | frozenset({"Lm", "Sk"})
_CANONICAL_METRIC_ID_RE = re.compile(r"\A[A-Za-z][A-Za-z0-9_]*\Z", re.ASCII)
_NON_ALNUM_ASCII_RE = re.compile(r"[^a-z0-9]+")
_METRIC_CONFUSABLE_MAP = {
    **_CONFUSABLE_MAP,
    **str.maketrans({
        "\u0131": "i", "\u0142": "l", "\u0141": "L",
        "\u03bc": "u", "\u00b5": "u", "\u03c3": "c", "\u03c2": "c", "\u03b4": "d",
        "\u0433": "r", "\u043f": "n", "\u0438": "u", "\u0446": "u",
        "\u0299": "b", "\u1d04": "c", "\u1d05": "d", "\u1d07": "e", "\ua730": "f",
        "\u0262": "g", "\u029c": "h", "\u026a": "i", "\u1d0a": "j", "\u1d0b": "k",
        "\u029f": "l", "\u1d0d": "m", "\u0274": "n", "\u1d0f": "o", "\u1d18": "p",
        "\u0280": "r", "\ua731": "s", "\u1d1b": "t", "\u1d1c": "u", "\u1d20": "v",
        "\u1d21": "w", "\u028f": "y", "\u1d22": "z",
    }),
}
_ASCII_LOOKALIKE_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "l": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "8": "b",
    "2": "z",
})


def _bounded_edit_distance(a: str, b: str, max_dist: int) -> int:
    if abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        row_min = dp[0]
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            cost = 0 if ca == cb else 1
            val = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            dp[j] = val
            if val < row_min:
                row_min = val
            prev = cur
        if row_min > max_dist:
            return max_dist + 1
    return dp[-1]


def _normalize_metric_branch(metric: str, strip_cats: frozenset[str]) -> tuple[str, str, str]:
    pre = "".join(ch for ch in metric if unicodedata.category(ch) not in strip_cats)
    mapped = pre.translate(_METRIC_CONFUSABLE_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped).translate(_METRIC_CONFUSABLE_MAP)
    nfd = unicodedata.normalize("NFD", nfkc)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) not in strip_cats)
    no_marks = no_marks.replace("\u0111", "d").replace("\u0110", "D")
    low = no_marks.strip().casefold()
    stripped = _NON_ALNUM_ASCII_RE.sub("", low)
    skeleton = stripped.translate(_ASCII_LOOKALIKE_MAP)
    return low, stripped, skeleton


def _metric_skeletons(metric: str) -> tuple[str, ...]:
    _, _, sk_nfkc = _normalize_metric_branch(metric, _STRIP_METRIC_UNICODE_CATS)
    _, _, sk_no_mod = _normalize_metric_branch(metric, _STRIP_MODIFIER_UNICODE_CATS)
    return (sk_nfkc,) if sk_nfkc == sk_no_mod else (sk_nfkc, sk_no_mod)


_UNCERTIFIED_SKELETON = "uncertified".translate(_ASCII_LOOKALIKE_MAP)
_DISPLAY_SKELETON = "display".translate(_ASCII_LOOKALIKE_MAP)
_FORBIDDEN_DISPLAY_SKELETONS = tuple(
    s.translate(_ASCII_LOOKALIKE_MAP) for s in _FORBIDDEN_DISPLAY_METRICS_STRIPPED
)
_OPTIONAL_SAFETY_SKELETONS = tuple(
    s.replace("_", "").lower().translate(_ASCII_LOOKALIKE_MAP)
    for s in sorted(_RESERVED_OPTIONAL_SAFETY_METRICS)
)
_CANONICAL_ADAPTER_SKELETONS = frozenset(
    s.replace("_", "").lower().translate(_ASCII_LOOKALIKE_MAP)
    for s in _CANONICAL_ADAPTER_METRICS
)


def _is_uncertified_display_metric(metric: str) -> bool:
    """K11h: chặn mọi metric hiển thị / chưa chứng nhận (kể cả dấu tổ hợp, đồng hình, chữ số giả dạng, dấu tách)."""
    if not isinstance(metric, str):
        return False
    for strip_cats in (_STRIP_METRIC_UNICODE_CATS, _STRIP_MODIFIER_UNICODE_CATS):
        low, stripped, skel = _normalize_metric_branch(metric, strip_cats)
        if (
            "uncertified" in low
            or "uncertified" in stripped
            or low in _FORBIDDEN_DISPLAY_METRICS
            or stripped in _FORBIDDEN_DISPLAY_METRICS_STRIPPED
            or _UNCERTIFIED_SKELETON in skel
            or _DISPLAY_SKELETON in skel
        ):
            return True
        for f_skel in _FORBIDDEN_DISPLAY_SKELETONS:
            if _bounded_edit_distance(skel, f_skel, 2) <= 2:
                return True
        u_len = len(_UNCERTIFIED_SKELETON)
        for win_len in (u_len - 1, u_len, u_len + 1):
            if len(skel) >= win_len:
                for idx in range(len(skel) - win_len + 1):
                    if _bounded_edit_distance(skel[idx : idx + win_len], _UNCERTIFIED_SKELETON, 1) <= 1:
                        return True
    return False


def _is_noncanonical_reserved_lookalike(metric: str) -> bool:
    """Chặn mọi khóa viết lệch/đồng hình của metric an toàn K10 hoặc metric chuẩn của adapter."""
    if metric in _RESERVED_METRIC_NAMES:
        return False
    for skel in _metric_skeletons(metric):
        if skel in _CANONICAL_ADAPTER_SKELETONS:
            return True
        for safety_skel in _OPTIONAL_SAFETY_SKELETONS:
            if _bounded_edit_distance(skel, safety_skel, 1) <= 1:
                return True
    return False


class DecisionError(Exception):
    pass


def _finite_number(x: object, label: str = "giá trị") -> float:
    """Chuyển x sang Python float hữu hạn; chỉ nhận kiểu số thực thuần chính xác (không bool/timedelta64/lớp con).

    Thông báo lỗi có thể vào ``DecisionResult.rejected`` rồi vào EKB: không dùng "/" (bị cổng PHI coi là đường dẫn).
    """
    if type(x) not in _EXACT_REAL_NUM_TYPES:
        raise DecisionError(f"{label}: {x!r} phải là số hữu hạn (không nhận bool, lớp con hay kiểu khác)")
    try:
        val = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecisionError(f"{label}: giá trị tràn miền float64 (OverflowError)") from exc
    if not math.isfinite(val):
        raise DecisionError(f"{label}: {x!r} không hữu hạn (NaN hoặc Inf)")
    return val


def _to_py_number(x: object, label: str = "giá trị") -> int | float:
    """Kiểm tra số hữu hạn chính xác (không bool/timedelta64/lớp con) và đưa về int/float thuần của Python."""
    val = _finite_number(x, label)
    if type(x) in _EXACT_INT_TYPES:
        return int(x)  # type: ignore[arg-type]
    return float(val)


def _materialize_iterable_tuple(
    seq: object,
    label: str,
    *,
    max_items: int = _MAX_DECISION_ITEMS,
) -> tuple[object, ...]:
    """Đọc iterable thành tuple bằng vòng lặp tường minh (không gọi __len__/__length_hint__)."""
    if (
        seq is None
        or isinstance(seq, (bool, np.bool_, str, bytes, bytearray, Mapping))
        or not hasattr(seq, "__iter__")
    ):
        raise DecisionError(f"{label} phải là dãy hợp lệ")
    try:
        it = iter(seq)  # type: ignore[arg-type]
    except TypeError as exc:
        raise DecisionError(f"{label} không hợp lệ: {exc}") from exc
    out: list[object] = []
    for item in it:
        out.append(item)
        if len(out) > max_items:
            raise DecisionError(f"{label} vượt quá giới hạn số phần tử ({max_items})")
    return tuple(out)


def _validate_metric_identifier(
    metric: object,
    *,
    missing_msg: str,
    k11h_msg: str,
    noncanonical_msg: str,
) -> str:
    if type(metric) is not str or not metric.strip():
        raise DecisionError(missing_msg)
    if _is_uncertified_display_metric(metric):
        raise DecisionError(k11h_msg)
    if (
        metric != metric.strip()
        or _has_non_latin_script_letter(metric)
        or _CANONICAL_METRIC_ID_RE.fullmatch(metric) is None
        or _is_noncanonical_reserved_lookalike(metric)
    ):
        raise DecisionError(noncanonical_msg)
    return metric


def _validate_candidate_metric_key(key: object) -> str:
    if type(key) is not str or not key.strip():
        raise DecisionError("Khóa trong Candidate.metrics phải là str thuần không rỗng")
    if (
        key != key.strip()
        or _has_non_latin_script_letter(key)
        or _CANONICAL_METRIC_ID_RE.fullmatch(key) is None
    ):
        raise DecisionError(f"Khóa trong Candidate.metrics không chuẩn tắc: {key!r}")
    if _is_noncanonical_reserved_lookalike(key):
        raise DecisionError(
            f"Khóa trong Candidate.metrics {key!r} giả dạng hoặc viết lệch tên metric an toàn/chuẩn đã đăng ký"
        )
    return key


class _CyclicMetricError(Exception):
    """Báo hiệu cấu trúc lồng tự quy chiếu trong Candidate.metrics."""


def _snapshot_metric_value_inner(
    v: object,
    seen: set[int],
    depth: int,
) -> object:
    if v is _UNCOPYABLE_METRIC_VALUE:
        return _UNCOPYABLE_METRIC_VALUE
    t = type(v)
    if v is None or t is bool or t is int or t is float or t is str:
        return v
    if t is np.bool_:
        return bool(v)
    if t in _EXACT_NP_INT_TYPES:
        return int(v)  # type: ignore[arg-type]
    if t in _EXACT_NP_FLOAT_TYPES:
        try:
            return float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            return _UNCOPYABLE_METRIC_VALUE
    if depth >= _MAX_METRIC_NESTING_DEPTH:
        raise _CyclicMetricError()
    if t is list or t is tuple:
        vid = id(v)
        if vid in seen:
            raise _CyclicMetricError()
        seen.add(vid)
        try:
            seq_it = list.__iter__(v) if t is list else tuple.__iter__(v)  # type: ignore[arg-type]
            copied_items = [_snapshot_metric_value_inner(item, seen, depth + 1) for item in seq_it]
        finally:
            seen.discard(vid)
        return copied_items if t is list else tuple(copied_items)
    if t is dict:
        vid = id(v)
        if vid in seen:
            raise _CyclicMetricError()
        seen.add(vid)
        try:
            copied_dict: dict[str, object] = {}
            for dk, dv in dict.items(v):  # type: ignore[arg-type]
                if type(dk) is not str:
                    return _UNCOPYABLE_METRIC_VALUE
                copied_dict[dk] = _snapshot_metric_value_inner(dv, seen, depth + 1)
        finally:
            seen.discard(vid)
        return copied_dict
    return _UNCOPYABLE_METRIC_VALUE


def _snapshot_metric_value(v: object) -> object:
    try:
        return _snapshot_metric_value_inner(v, set(), 0)
    except _CyclicMetricError:
        return _UNCOPYABLE_METRIC_VALUE


def _snapshot_metrics_dict(metrics: object) -> dict[str, object]:
    """Chụp bản sao dict thuần cho Candidate.metrics (từ chối lớp con dict / khóa lệch chuẩn)."""
    if type(metrics) is not dict:
        raise DecisionError("Candidate.metrics phải là dict thuần (không nhận lớp con của dict)")
    out: dict[str, object] = {}
    for k, v in dict.items(metrics):
        valid_k = _validate_candidate_metric_key(k)
        out[valid_k] = _snapshot_metric_value(v)
    return out


def _iter_actor_tokens(text: str):
    """Tách từ Unicode + CamelCase (giữ nguyên cả từ gốc để chặn kiểu xen kẽ chữ hoa/thường như CoDeX)."""
    for word in _WORD_RE.findall(text):
        yield word
        start = 0
        for i in range(1, len(word)):
            if word[i].isupper() and (
                word[i - 1].islower()
                or word[i - 1].isdigit()
                or (word[i - 1].isupper() and word[i + 1 : i + 2].islower())
            ):
                yield word[start:i]
                start = i
        if start:
            yield word[start:]


def _is_ai(who: object) -> bool:
    """Lớp chặn thứ hai chống AI/agent/rỗng làm người duyệt, tránh báo nhầm tên Việt.

    AUDIT-V244R P2-1: chuẩn hóa đồng bộ với ``ivn.review.is_ai_actor`` và ``workflow_gate.is_ai_actor``
    (NFKC, bỏ ký tự định dạng ẩn ``Cf``, gập chữ I có chấm, giữ nguyên từ gốc cho kiểu xen kẽ chữ
    hoa/thường ``CoDeX``/``CLaUdE``, tách CamelCase Unicode ``BácSĩCodex2``, hậu tố phiên bản ``codex7b``).
    """
    if not isinstance(who, str):
        return True
    cleaned = "".join(ch for ch in unicodedata.normalize("NFKC", who) if unicodedata.category(ch) != "Cf")
    identified = False
    for raw in _iter_actor_tokens(cleaned):
        identified = True
        tok = raw.casefold().replace("i\u0307", "i")
        stem = _TRAILING_DIGITS_RE.sub("", tok)
        if (
            tok in _AI_EXACT_TOKENS
            or (bool(stem) and stem in _AI_EXACT_TOKENS)
            or _AI_MODEL_VERSIONED.fullmatch(tok) is not None
            or tok.startswith(("agent", "subagent"))
        ):
            return True
    return not identified


def _load_reviewers(path: Path | str | None = None) -> frozenset[str]:
    """Đọc danh sách người duyệt từ config/reviewers.json (fail closed nếu thiếu/hỏng)."""
    if path is None:
        target = _REVIEWERS_PATH
    elif isinstance(path, (str, Path)):
        if isinstance(path, str) and not path.strip():
            raise DecisionError(f"đường dẫn danh sách người duyệt không hợp lệ: {path!r}")
        target = Path(path)
    else:
        raise DecisionError(f"đường dẫn danh sách người duyệt không hợp lệ: {path!r}")
    try:
        raw_text = target.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise DecisionError(f"không đọc được danh sách người duyệt {target.name}: {exc}") from exc
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DecisionError(f"danh sách người duyệt {target.name} có JSON không hợp lệ: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("reviewers"), list):
        raise DecisionError(f"danh sách người duyệt {target.name} thiếu mảng 'reviewers' hợp lệ")
    reviewers: list[str] = []
    for item in payload["reviewers"]:
        if not isinstance(item, str) or not item.strip() or item != item.strip():
            raise DecisionError(f"mục người duyệt không hợp lệ trong {target.name}: {item!r}")
        if _is_ai(item):
            raise DecisionError(f"mục người duyệt trong {target.name} bị chặn bởi danh sách cấm AI: {item!r}")
        reviewers.append(item)
    if not reviewers:
        raise DecisionError(f"danh sách người duyệt {target.name} rỗng")
    return frozenset(reviewers)


def _validate_reviewer(
    who: object,
    *,
    err_cls=DecisionError,
    context: str = "người duyệt",
    reviewers_path: Path | str | None = None,
) -> str:
    """Kiểm tra người duyệt theo cả 2 lớp: danh sách cấm AI và allowlist config/reviewers.json."""
    if type(who) is not str or not who.strip() or who != who.strip():
        raise err_cls(f"{context} phải là tên người duyệt hợp lệ (không rỗng, không phải AI/agent)")
    if _is_ai(who):
        raise err_cls(f"{context} {who!r} bị từ chối: AI/agent không được duyệt")
    try:
        allowed = _load_reviewers(reviewers_path)
    except DecisionError as exc:
        raise err_cls(str(exc)) from exc
    if who not in allowed:
        raise err_cls(f"{context} {who!r} không có trong danh sách người duyệt (config/reviewers.json)")
    return who


def _json_safe_value(v: object) -> object:
    """Chuẩn hóa metric về kiểu JSON hợp lệ; NaN/±Inf/kiểu không hỗ trợ -> None (không tính được)."""
    if v is _UNCOPYABLE_METRIC_VALUE or v is None:
        return None
    t = type(v)
    if t is bool or t is int or t is str:
        return v
    if t is np.bool_:
        return bool(v)
    if t in _EXACT_NP_INT_TYPES:
        return int(v)  # type: ignore[arg-type]
    if t is float or t in _EXACT_NP_FLOAT_TYPES:
        try:
            fv = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            return None
        return None if not math.isfinite(fv) else fv
    if t is dict:
        if any(type(k) is not str for k in dict.keys(v)):  # type: ignore[arg-type]
            return None
        return {k: _json_safe_value(val) for k, val in dict.items(v)}  # type: ignore[arg-type]
    if t is list or t is tuple:
        seq_it = list.__iter__(v) if t is list else tuple.__iter__(v)  # type: ignore[arg-type]
        return [_json_safe_value(val) for val in seq_it]
    return None


def _vec3_floats(v: object, name: str) -> tuple[float, float, float]:
    if v is None or isinstance(v, (bool, np.bool_, str, bytes, bytearray, Mapping)):
        raise DecisionError(f"{name} phải có 3 thành phần")
    if isinstance(v, np.ndarray):
        if v.dtype == np.dtype(bool) or v.dtype.kind == "b" or np.iscomplexobj(v) or v.shape != (3,):
            raise DecisionError(f"{name} phải có 3 thành phần")
        raw_items = v.tolist()
    else:
        try:
            it = iter(v)  # type: ignore[arg-type]
        except TypeError as exc:
            raise DecisionError(f"{name} phải có 3 thành phần") from exc
        raw_items = []
        for item in it:
            raw_items.append(item)
            if len(raw_items) > 3:
                raise DecisionError(f"{name} phải có 3 thành phần")
    if len(raw_items) != 3:
        raise DecisionError(f"{name} phải có 3 thành phần")
    return (
        _finite_number(raw_items[0], name),
        _finite_number(raw_items[1], name),
        _finite_number(raw_items[2], name),
    )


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
    platform_diameter_mm: float | None = None
    collar_height_mm: float | None = None
    apex_diameter_mm: float | None = None
    apical_dome_height_mm: float | None = None

    def __post_init__(self):
        if type(self.implant_kind) is not str or not self.implant_kind.strip():
            raise DecisionError("implant_kind phải là chuỗi không rỗng")
        if type(self.graft_type) is not str or not self.graft_type.strip():
            raise DecisionError("graft_type phải là chuỗi không rỗng")
        if self.catalog_ref is not None and (type(self.catalog_ref) is not str or not self.catalog_ref.strip()):
            raise DecisionError("catalog_ref phải là chuỗi không rỗng hoặc None")

        d_mm = _finite_number(self.diameter_mm, "diameter_mm")
        l_mm = _finite_number(self.length_mm, "length_mm")
        if not (d_mm > 0.0 and l_mm > 0.0):
            raise DecisionError("đường kính và chiều dài implant phải > 0")
        object.__setattr__(self, "diameter_mm", d_mm)
        object.__setattr__(self, "length_mm", l_mm)

        plat = _vec3_floats(self.platform_lps, "platform_lps")
        ax_raw = _vec3_floats(self.axis_lps, "axis_lps")
        n = math.hypot(ax_raw[0], ax_raw[1], ax_raw[2])
        if not math.isfinite(n) or n < 1e-9:
            raise DecisionError("trục implant suy biến")
        ax_unit = ax_raw if abs(n - 1.0) <= 1e-15 else (ax_raw[0] / n, ax_raw[1] / n, ax_raw[2] / n)
        object.__setattr__(self, "axis_lps", ax_unit)
        object.__setattr__(self, "platform_lps", plat)

        if self.graft_volume_mm3 is not None:
            gv = _finite_number(self.graft_volume_mm3, "graft_volume_mm3")
            if gv < 0.0:
                raise DecisionError("thể tích ghép phải >= 0")
            if self.graft_type == "none":
                raise DecisionError("graft_type='none' nhưng có thể tích ghép")
            object.__setattr__(self, "graft_volume_mm3", gv)

        plat_d: float | None = None
        if self.platform_diameter_mm is not None:
            plat_d = _finite_number(self.platform_diameter_mm, "platform_diameter_mm")
            if not (plat_d > 0.0):
                raise DecisionError("platform_diameter_mm phải > 0")
            object.__setattr__(self, "platform_diameter_mm", plat_d)

        collar_h: float | None = None
        if self.collar_height_mm is not None:
            collar_h = _finite_number(self.collar_height_mm, "collar_height_mm")
            if collar_h < 0.0:
                raise DecisionError("collar_height_mm phải >= 0")
            collar_h = 0.0 if collar_h == 0.0 else collar_h
            if collar_h >= l_mm or not (l_mm - collar_h > 0.0):
                raise DecisionError("collar_height_mm phải nhỏ hơn length_mm")
            object.__setattr__(self, "collar_height_mm", collar_h)

        apex_d: float | None = None
        if self.apex_diameter_mm is not None:
            apex_d = _finite_number(self.apex_diameter_mm, "apex_diameter_mm")
            if not (apex_d > 0.0):
                raise DecisionError("apex_diameter_mm phải > 0")
            object.__setattr__(self, "apex_diameter_mm", apex_d)

        dome_h: float | None = None
        if self.apical_dome_height_mm is not None:
            dome_h = _finite_number(self.apical_dome_height_mm, "apical_dome_height_mm")
            if dome_h < 0.0:
                raise DecisionError("apical_dome_height_mm phải >= 0")
            dome_h = 0.0 if dome_h == 0.0 else dome_h
            if dome_h >= l_mm:
                raise DecisionError("apical_dome_height_mm phải nhỏ hơn length_mm")
            object.__setattr__(self, "apical_dome_height_mm", dome_h)

        eff_collar = 0.0 if collar_h is None else collar_h
        eff_dome = 0.0 if dome_h is None else dome_h
        if collar_h is not None or dome_h is not None:
            z_dome = l_mm - eff_dome
            body_h = z_dome - eff_collar
            if eff_collar + eff_dome >= l_mm or not (math.isfinite(body_h) and body_h > 0.0):
                raise DecisionError("collar_height_mm + apical_dome_height_mm phải nhỏ hơn length_mm")
            if eff_dome > 0.0 and not (eff_collar < z_dome < l_mm):
                raise DecisionError("apical_dome_height_mm suy biến theo độ chính xác float64")
        if plat_d is not None and plat_d != d_mm and (collar_h is None or collar_h <= 0.0):
            raise DecisionError("collar_height_mm phải > 0 khi platform_diameter_mm khác diameter_mm")

    @property
    def apical_diameter_mm(self) -> float | None:
        return self.apex_diameter_mm

    @property
    def implant_spec(self):
        if (
            self.platform_diameter_mm is None
            and self.collar_height_mm is None
            and self.apex_diameter_mm is None
            and self.apical_dome_height_mm is None
        ):
            return None
        eff_apex = self.diameter_mm if self.apex_diameter_mm is None else self.apex_diameter_mm
        if eff_apex > self.diameter_mm:
            return None
        from ivn.catalog_select import ParametricImplantSpec
        return ParametricImplantSpec(
            diameter_mm=self.diameter_mm,
            apical_diameter_mm=eff_apex,
            length_mm=self.length_mm,
            collar_height_mm=0.0 if self.collar_height_mm is None else self.collar_height_mm,
            platform_diameter_mm=(
                self.diameter_mm if self.platform_diameter_mm is None else self.platform_diameter_mm
            ),
            apical_dome_height_mm=(
                0.0 if self.apical_dome_height_mm is None else self.apical_dome_height_mm
            ),
            catalog_ref=self.catalog_ref,
        )

    @property
    def apex_lps(self) -> tuple[float, float, float]:
        return (
            self.platform_lps[0] + self.axis_lps[0] * self.length_mm,
            self.platform_lps[1] + self.axis_lps[1] * self.length_mm,
            self.platform_lps[2] + self.axis_lps[2] * self.length_mm,
        )

    def to_dict(self) -> dict:
        out = {
            "implant_kind": self.implant_kind,
            "diameter_mm": self.diameter_mm,
            "length_mm": self.length_mm,
            "platform_lps": list(self.platform_lps),
            "axis_lps": list(self.axis_lps),
            "graft_type": self.graft_type,
            "graft_volume_mm3": self.graft_volume_mm3,
            "catalog_ref": self.catalog_ref,
        }
        if self.platform_diameter_mm is not None:
            out["platform_diameter_mm"] = self.platform_diameter_mm
        if self.collar_height_mm is not None:
            out["collar_height_mm"] = self.collar_height_mm
        if self.apex_diameter_mm is not None:
            out["apex_diameter_mm"] = self.apex_diameter_mm
        if self.apical_dome_height_mm is not None:
            out["apical_dome_height_mm"] = self.apical_dome_height_mm
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "ImplantPlan":
        if type(d) is not dict:
            raise DecisionError("ImplantPlan phải là dict thuần")
        try:
            plat = dict.__getitem__(d, "platform_lps")
            ax = dict.__getitem__(d, "axis_lps")
            if isinstance(plat, (str, bytes)) or isinstance(ax, (str, bytes)):
                raise DecisionError("platform_lps và axis_lps phải là danh sách 3 số")
            return cls(
                implant_kind=dict.__getitem__(d, "implant_kind"),
                diameter_mm=dict.__getitem__(d, "diameter_mm"),
                length_mm=dict.__getitem__(d, "length_mm"),
                platform_lps=_vec3_floats(plat, "platform_lps"),
                axis_lps=_vec3_floats(ax, "axis_lps"),
                graft_type=dict.__getitem__(d, "graft_type"),
                graft_volume_mm3=dict.get(d, "graft_volume_mm3"),
                catalog_ref=dict.get(d, "catalog_ref"),
                platform_diameter_mm=dict.get(d, "platform_diameter_mm"),
                collar_height_mm=dict.get(d, "collar_height_mm"),
                apex_diameter_mm=dict.get(d, "apex_diameter_mm"),
                apical_dome_height_mm=dict.get(d, "apical_dome_height_mm"),
            )
        except DecisionError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise DecisionError(f"ImplantPlan không hợp lệ: {exc}") from exc


@dataclass(frozen=True)
class Candidate:
    """Phương án ứng viên + các chỉ số đã đo (từ ivn.geom, ivn.cost...).

    Chỉ số None/NaN/±Inf nghĩa là KHÔNG tính được. Engine coi đó là không đạt (fail closed).
    """
    id: str
    plan: ImplantPlan
    metrics: dict = field(default_factory=dict)

    def __post_init__(self):
        if type(self.id) is not str or not self.id.strip():
            raise DecisionError("Candidate.id phải là chuỗi không rỗng")
        if not isinstance(self.plan, ImplantPlan):
            raise DecisionError("Candidate.plan phải là ImplantPlan")
        object.__setattr__(self, "metrics", _snapshot_metrics_dict(self.metrics))

    def to_dict(self) -> dict:
        # NaN/±Inf (không tính được) lưu thành null để JSON hợp lệ; ý nghĩa giữ nguyên
        snap = _snapshot_metrics_dict(self.metrics)
        m = {k: _json_safe_value(v) for k, v in dict.items(snap)}
        return {"id": str(self.id), "plan": self.plan.to_dict(), "metrics": m}

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        if type(d) is not dict:
            raise DecisionError("Candidate phải là dict")
        try:
            raw_metrics = d.get("metrics", {})
            if type(raw_metrics) is not dict:
                raise DecisionError("Candidate.metrics phải là dict thuần")
            return cls(
                id=d["id"],
                plan=ImplantPlan.from_dict(d["plan"]),
                metrics=_snapshot_metrics_dict(raw_metrics),
            )
        except DecisionError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise DecisionError(f"Candidate không hợp lệ: {exc}") from exc


def _snapshot_candidate(c: object) -> Candidate:
    """Xác thực Candidate và chụp bản sao độc lập của metrics ngay tại thời điểm duyệt."""
    if not isinstance(c, Candidate):
        raise DecisionError(
            f"mọi phần tử trong cands phải là Candidate, nhận {type(c).__name__}"
        )
    if type(c.id) is not str or not c.id.strip():
        raise DecisionError("Candidate.id phải là chuỗi không rỗng")
    if not isinstance(c.plan, ImplantPlan):
        raise DecisionError("Candidate.plan phải là ImplantPlan")
    return Candidate(id=c.id, plan=c.plan, metrics=_snapshot_metrics_dict(c.metrics))


@dataclass(frozen=True)
class Constraint:
    """Ràng buộc chuyên môn cứng: metric <op> value. Vi phạm -> loại, không cân đo."""
    id: str
    metric: str
    op: str
    value: object
    source: str            # tài liệu/quyết định nào đặt ngưỡng này (bắt buộc)

    def __post_init__(self):
        if type(self.id) is not str or not self.id.strip():
            raise DecisionError("ràng buộc thiếu id")
        _validate_metric_identifier(
            self.metric,
            missing_msg=f"ràng buộc {self.id}: thiếu metric",
            k11h_msg=(
                f"ràng buộc {self.id}: metric {self.metric!r} là số hiển thị CHƯA chứng nhận, "
                "không được dùng làm cổng an toàn"
            ),
            noncanonical_msg=f"ràng buộc {self.id}: tên metric {self.metric!r} không chuẩn tắc",
        )
        if type(self.op) is not str or self.op not in OPS:
            raise DecisionError(f"ràng buộc {self.id}: toán tử {self.op!r} không hỗ trợ")
        if type(self.source) is not str or not self.source.strip():
            raise DecisionError(f"ràng buộc {self.id}: thiếu nguồn ngưỡng")
        if self.op in ("<=", ">=", "<", ">"):
            try:
                py_val = _to_py_number(self.value, f"ràng buộc {self.id}")
            except DecisionError as exc:
                raise DecisionError(f"ràng buộc {self.id}: {self.op} cần ngưỡng số hữu hạn") from exc
            object.__setattr__(self, "value", py_val)
        else:
            # == / != : chấp nhận bool thuần, số hữu hạn thuần (không bool/timedelta64/lớp con), hoặc str thuần
            if type(self.value) in _EXACT_BOOL_TYPES:
                object.__setattr__(self, "value", bool(self.value))
            elif type(self.value) in _EXACT_REAL_NUM_TYPES:
                py_val = _to_py_number(self.value, f"ràng buộc {self.id}")
                object.__setattr__(self, "value", py_val)
            elif type(self.value) is str:
                pass
            else:
                raise DecisionError(
                    f"ràng buộc {self.id}: {self.op} chỉ nhận ngưỡng bool, số hữu hạn hoặc str, không nhận {self.value!r}"
                )

    def to_dict(self) -> dict:
        val = self.value
        if type(val) in _EXACT_BOOL_TYPES:
            out_val: object = bool(val)
        elif type(val) in _EXACT_INT_TYPES:
            out_val = int(val)  # type: ignore[arg-type]
        elif type(val) in _EXACT_FLOAT_TYPES:
            out_val = float(val)  # type: ignore[arg-type]
        elif type(val) is str:
            out_val = str(val)
        else:
            raise DecisionError(f"ràng buộc {self.id}: ngưỡng không hợp lệ {val!r}")
        return {
            "id": str(self.id),
            "metric": str(self.metric),
            "op": str(self.op),
            "value": out_val,
            "source": str(self.source),
        }


@dataclass(frozen=True)
class Objective:
    """Một tiêu chí so sánh. Không có trọng số."""
    metric: str
    sense: str              # "min" | "max"
    label: str = ""

    def __post_init__(self):
        _validate_metric_identifier(
            self.metric,
            missing_msg="mục tiêu thiếu metric",
            k11h_msg=(
                f"mục tiêu {self.metric!r} là số hiển thị CHƯA chứng nhận, "
                "không được dùng để xếp hạng phương án"
            ),
            noncanonical_msg=f"mục tiêu {self.metric!r}: tên metric không chuẩn tắc",
        )
        if type(self.sense) is not str or self.sense not in SENSES:
            raise DecisionError(f"mục tiêu {self.metric}: sense phải là min/max")
        if type(self.label) is not str:
            raise DecisionError(f"mục tiêu {self.metric}: label phải là chuỗi str")

    def to_dict(self) -> dict:
        return {
            "metric": str(self.metric),
            "sense": str(self.sense),
            "label": str(self.label),
        }


@dataclass(frozen=True)
class DecisionConfig:
    version: str
    approved_by: str
    constraints: tuple[Constraint, ...]
    objectives: tuple[Objective, ...]

    def __post_init__(self):
        if type(self.version) is not str or not self.version.strip():
            raise DecisionError("config version phải là chuỗi không rỗng")
        _validate_reviewer(
            self.approved_by,
            err_cls=DecisionError,
            context="config ràng buộc/mục tiêu approved_by",
        )
        cons_raw = _materialize_iterable_tuple(self.constraints, "config constraints")
        objs_raw = _materialize_iterable_tuple(self.objectives, "config objectives")

        cons_list: list[Constraint] = []
        for c in cons_raw:
            if not isinstance(c, Constraint):
                raise DecisionError(
                    f"mọi phần tử trong constraints phải là Constraint, nhận {type(c).__name__}"
                )
            cons_list.append(c)
        objs_list: list[Objective] = []
        for o in objs_raw:
            if not isinstance(o, Objective):
                raise DecisionError(
                    f"mọi phần tử trong objectives phải là Objective, nhận {type(o).__name__}"
                )
            objs_list.append(o)

        cons_tuple = tuple(cons_list)
        objs_tuple = tuple(objs_list)
        object.__setattr__(self, "constraints", cons_tuple)
        object.__setattr__(self, "objectives", objs_tuple)

        if not objs_tuple:
            raise DecisionError("cần ít nhất một mục tiêu")
        ms = [o.metric for o in objs_tuple]
        if len(set(ms)) != len(ms):
            raise DecisionError("mục tiêu bị trùng metric")
        ids = [c.id for c in cons_tuple]
        if len(set(ids)) != len(ids):
            raise DecisionError("id ràng buộc bị trùng")

    @classmethod
    def from_dict(cls, raw: dict) -> "DecisionConfig":
        if type(raw) is not dict:
            raise DecisionError("config phải là dict thuần")
        for k in ("version", "approved_by", "constraints", "objectives"):
            if not dict.__contains__(raw, k):
                raise DecisionError(f"config thiếu khóa {k!r}")
        version = dict.__getitem__(raw, "version")
        if type(version) is not str or not version.strip():
            raise DecisionError("config version phải là chuỗi không rỗng")
        approved_by = dict.__getitem__(raw, "approved_by")
        if type(approved_by) is not str:
            raise DecisionError("config approved_by phải là chuỗi tên người duyệt, không phải None/kiểu khác")
        raw_constraints = dict.__getitem__(raw, "constraints")
        raw_objectives = dict.__getitem__(raw, "objectives")
        if not isinstance(raw_constraints, (list, tuple)) or not isinstance(raw_objectives, (list, tuple)):
            raise DecisionError("config constraints và objectives phải là danh sách")
        cons_items = _materialize_iterable_tuple(raw_constraints, "config constraints")
        objs_items = _materialize_iterable_tuple(raw_objectives, "config objectives")
        try:
            constraints_built: list[Constraint] = []
            for c in cons_items:
                if type(c) is not dict:
                    raise DecisionError("mỗi mục trong constraints phải là dict thuần")
                constraints_built.append(Constraint(**dict(dict.items(c))))
            objectives_built: list[Objective] = []
            for o in objs_items:
                if type(o) is not dict:
                    raise DecisionError("mỗi mục trong objectives phải là dict thuần")
                objectives_built.append(Objective(**dict(dict.items(o))))
        except DecisionError:
            raise
        except (TypeError, ValueError) as exc:
            raise DecisionError(f"config constraints/objectives không hợp lệ: {exc}") from exc
        return cls(
            version=version,
            approved_by=approved_by,
            constraints=tuple(constraints_built),
            objectives=tuple(objectives_built),
        )

    def to_dict(self) -> dict:
        return {
            "version": str(self.version),
            "approved_by": str(self.approved_by),
            "constraints": [c.to_dict() for c in self.constraints],
            "objectives": [o.to_dict() for o in self.objectives],
        }
