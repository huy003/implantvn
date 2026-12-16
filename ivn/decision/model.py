"""Mô hình dữ liệu của Decision Engine.

Nguyên tắc:
- Tọa độ LPS mm (frame `CBCT_LPS`). Không đổi dấu ở đây; đổi frame chỉ qua `ivn.frames`.
- Không ngưỡng lâm sàng mặc định. Ràng buộc cứng và mục tiêu đến từ `DecisionConfig`
  có người duyệt (AGENTS.md luật 6). AI/agent không được là người duyệt.
- Không có trọng số: engine trả tập Pareto, bác sĩ chọn.
"""
from __future__ import annotations

import copy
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

_BOOL_TYPES = (bool, np.bool_)
_REAL_NUM_TYPES = (int, float, np.integer, np.floating)
_MAX_DECISION_ITEMS = 1_000_000
_UNCOPYABLE_METRIC_VALUE = object()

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
_STRIP_METRIC_UNICODE_CATS = frozenset({"Mn", "Mc", "Me", "Cf", "Cc"})
_CANONICAL_METRIC_ID_RE = re.compile(r"\A[A-Za-z][A-Za-z0-9_]*\Z", re.ASCII)
_NON_ALNUM_ASCII_RE = re.compile(r"[^a-z0-9]+")
_METRIC_CONFUSABLE_MAP = {
    **_CONFUSABLE_MAP,
    **str.maketrans({
        "\u03bc": "u", "\u00b5": "u", "\u03c3": "c", "\u03c2": "c", "\u03b4": "d",
        "\u0433": "r", "\u043f": "n", "\u0438": "u", "\u0446": "u",
        "\u1d04": "c", "\u1d05": "d", "\u1d07": "e", "\ua730": "f",
        "\u0274": "n", "\u1d1b": "t", "\u1d1c": "u",
    }),
}


def _is_uncertified_display_metric(metric: str) -> bool:
    """K11h: chặn mọi metric hiển thị / chưa chứng nhận (kể cả dấu tổ hợp, đồng hình, dấu tách)."""
    pre = "".join(ch for ch in metric if unicodedata.category(ch) not in _STRIP_METRIC_UNICODE_CATS)
    mapped = pre.translate(_METRIC_CONFUSABLE_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped).translate(_METRIC_CONFUSABLE_MAP)
    nfd = unicodedata.normalize("NFD", nfkc)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) not in _STRIP_METRIC_UNICODE_CATS)
    no_marks = no_marks.replace("\u0111", "d").replace("\u0110", "D")
    low = no_marks.strip().casefold()
    stripped = _NON_ALNUM_ASCII_RE.sub("", low)
    return (
        "uncertified" in low
        or "uncertified" in stripped
        or low in _FORBIDDEN_DISPLAY_METRICS
        or stripped in _FORBIDDEN_DISPLAY_METRICS_STRIPPED
    )


class DecisionError(Exception):
    pass


def _finite_number(x: object, label: str = "giá trị") -> float:
    """Chuyển x sang Python float hữu hạn; từ chối bool, không phải số, tràn float, NaN và ±Inf."""
    if isinstance(x, _BOOL_TYPES) or not isinstance(x, _REAL_NUM_TYPES):
        raise DecisionError(f"{label}: {x!r} phải là số hữu hạn (không nhận bool/kiểu khác)")
    try:
        val = float(x)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecisionError(f"{label}: giá trị tràn miền float64 (OverflowError)") from exc
    if not math.isfinite(val):
        raise DecisionError(f"{label}: {x!r} không hữu hạn (NaN/Inf)")
    return val


def _to_py_number(x: object, label: str = "giá trị") -> int | float:
    """Kiểm tra số hữu hạn (không bool) và đưa về int/float thuần của Python."""
    val = _finite_number(x, label)
    if isinstance(x, (int, np.integer)):
        return int(x)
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
    ):
        raise DecisionError(noncanonical_msg)
    return metric


def _snapshot_metric_value(v: object) -> object:
    t = type(v)
    if v is None or t is bool or t is int or t is float or t is str:
        return v
    if isinstance(v, _BOOL_TYPES):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        try:
            return int(v)
        except Exception:
            return _UNCOPYABLE_METRIC_VALUE
    if isinstance(v, (float, np.floating)):
        try:
            return float(v)
        except Exception:
            return _UNCOPYABLE_METRIC_VALUE
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, str):
        return _UNCOPYABLE_METRIC_VALUE
    try:
        return copy.deepcopy(v)
    except Exception:
        return _UNCOPYABLE_METRIC_VALUE


def _snapshot_metrics_dict(metrics: object) -> dict[str, object]:
    """Chụp bản sao dict thuần cho Candidate.metrics (từ chối lớp con dict / khóa lớp con str)."""
    if type(metrics) is not dict:
        raise DecisionError("Candidate.metrics phải là dict thuần (không nhận lớp con của dict)")
    out: dict[str, object] = {}
    for k, v in dict.items(metrics):
        if type(k) is not str:
            raise DecisionError("Khóa trong Candidate.metrics phải là str thuần")
        out[k] = _snapshot_metric_value(v)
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
    """Chuẩn hóa metric về kiểu JSON hợp lệ; NaN/±Inf -> None (không tính được)."""
    if v is _UNCOPYABLE_METRIC_VALUE:
        return None
    if isinstance(v, np.bool_):
        return bool(v)
    if type(v) is bool:
        return v
    if isinstance(v, (int, np.integer)) and not isinstance(v, _BOOL_TYPES):
        return int(v)
    if isinstance(v, (float, np.floating)):
        try:
            fv = float(v)
        except OverflowError:
            return None
        return None if not math.isfinite(fv) else fv
    if type(v) is str or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _json_safe_value(val) for k, val in dict.items(v)}
    if isinstance(v, (list, tuple)):
        return [_json_safe_value(val) for val in v]
    return copy.deepcopy(v)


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
        object.__setattr__(self, "axis_lps", (ax_raw[0] / n, ax_raw[1] / n, ax_raw[2] / n))
        object.__setattr__(self, "platform_lps", plat)

        if self.graft_volume_mm3 is not None:
            gv = _finite_number(self.graft_volume_mm3, "graft_volume_mm3")
            if gv < 0.0:
                raise DecisionError("thể tích ghép phải >= 0")
            if self.graft_type == "none":
                raise DecisionError("graft_type='none' nhưng có thể tích ghép")
            object.__setattr__(self, "graft_volume_mm3", gv)

    @property
    def apex_lps(self) -> tuple[float, float, float]:
        return (
            self.platform_lps[0] + self.axis_lps[0] * self.length_mm,
            self.platform_lps[1] + self.axis_lps[1] * self.length_mm,
            self.platform_lps[2] + self.axis_lps[2] * self.length_mm,
        )

    def to_dict(self) -> dict:
        return {"implant_kind": self.implant_kind, "diameter_mm": self.diameter_mm,
                "length_mm": self.length_mm, "platform_lps": list(self.platform_lps),
                "axis_lps": list(self.axis_lps), "graft_type": self.graft_type,
                "graft_volume_mm3": self.graft_volume_mm3, "catalog_ref": self.catalog_ref}

    @classmethod
    def from_dict(cls, d: dict) -> "ImplantPlan":
        if not isinstance(d, dict):
            raise DecisionError("ImplantPlan phải là dict")
        try:
            plat = d["platform_lps"]
            ax = d["axis_lps"]
            if isinstance(plat, (str, bytes)) or isinstance(ax, (str, bytes)):
                raise DecisionError("platform_lps và axis_lps phải là danh sách 3 số")
            return cls(
                implant_kind=d["implant_kind"],
                diameter_mm=d["diameter_mm"],
                length_mm=d["length_mm"],
                platform_lps=_vec3_floats(plat, "platform_lps"),
                axis_lps=_vec3_floats(ax, "axis_lps"),
                graft_type=d["graft_type"],
                graft_volume_mm3=d.get("graft_volume_mm3"),
                catalog_ref=d.get("catalog_ref"),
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
            # == / != : chấp nhận bool, số hữu hạn (không bool), hoặc str thuần
            if isinstance(self.value, _BOOL_TYPES):
                object.__setattr__(self, "value", bool(self.value))
            elif isinstance(self.value, _REAL_NUM_TYPES):
                py_val = _to_py_number(self.value, f"ràng buộc {self.id}")
                object.__setattr__(self, "value", py_val)
            elif type(self.value) is str:
                pass
            else:
                raise DecisionError(
                    f"ràng buộc {self.id}: {self.op} chỉ nhận ngưỡng bool, số hữu hạn hoặc str, không nhận {self.value!r}"
                )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "metric": str(self.metric),
            "op": str(self.op),
            "value": copy.deepcopy(self.value),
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
        if not isinstance(raw, dict):
            raise DecisionError("config phải là dict")
        for k in ("version", "approved_by", "constraints", "objectives"):
            if k not in raw:
                raise DecisionError(f"config thiếu khóa {k!r}")
        version = raw["version"]
        if type(version) is not str or not version.strip():
            raise DecisionError("config version phải là chuỗi không rỗng")
        approved_by = raw["approved_by"]
        if type(approved_by) is not str:
            raise DecisionError("config approved_by phải là chuỗi tên người duyệt, không phải None/kiểu khác")
        raw_constraints = raw["constraints"]
        raw_objectives = raw["objectives"]
        if not isinstance(raw_constraints, (list, tuple)) or not isinstance(raw_objectives, (list, tuple)):
            raise DecisionError("config constraints và objectives phải là danh sách")
        cons_items = _materialize_iterable_tuple(raw_constraints, "config constraints")
        objs_items = _materialize_iterable_tuple(raw_objectives, "config objectives")
        try:
            constraints_built: list[Constraint] = []
            for c in cons_items:
                if not isinstance(c, dict):
                    raise DecisionError("mỗi mục trong constraints phải là dict")
                constraints_built.append(Constraint(**c))
            objectives_built: list[Objective] = []
            for o in objs_items:
                if not isinstance(o, dict):
                    raise DecisionError("mỗi mục trong objectives phải là dict")
                objectives_built.append(Objective(**o))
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
