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

SENSES = ("min", "max")
OPS = ("<=", ">=", "<", ">", "==", "!=")

_BOOL_TYPES = (bool, np.bool_)
_REAL_NUM_TYPES = (int, float, np.integer, np.floating)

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


def _is_uncertified_display_metric(metric: str) -> bool:
    """K11h: chặn mọi metric hiển thị / chưa chứng nhận (không phân biệt hoa thường)."""
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFKC", metric) if unicodedata.category(ch) != "Cf"
    )
    low = cleaned.strip().lower().replace("i\u0307", "i").replace("\u0131", "i")
    return "uncertified" in low or low in _FORBIDDEN_DISPLAY_METRICS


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
    _finite_number(x, label)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x  # type: ignore[return-value]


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
    if not isinstance(who, str) or not who.strip() or who != who.strip():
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
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, bool):
        return v
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        try:
            fv = float(v)
        except OverflowError:
            return None
        return None if not math.isfinite(fv) else fv
    if isinstance(v, dict):
        return {k: _json_safe_value(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe_value(val) for val in v]
    return v


def _vec3_floats(v: object, name: str) -> tuple[float, float, float]:
    if isinstance(v, (str, bytes)) or not hasattr(v, "__len__") or len(v) != 3:  # type: ignore[arg-type]
        raise DecisionError(f"{name} phải có 3 thành phần")
    return tuple(_finite_number(c, name) for c in v)  # type: ignore[return-value, union-attr]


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
        if not isinstance(self.implant_kind, str) or not self.implant_kind.strip():
            raise DecisionError("implant_kind phải là chuỗi không rỗng")
        if not isinstance(self.graft_type, str) or not self.graft_type.strip():
            raise DecisionError("graft_type phải là chuỗi không rỗng")
        if self.catalog_ref is not None and (not isinstance(self.catalog_ref, str) or not self.catalog_ref.strip()):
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
                platform_lps=tuple(plat),
                axis_lps=tuple(ax),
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
        if not isinstance(self.id, str) or not self.id.strip():
            raise DecisionError("Candidate.id phải là chuỗi không rỗng")
        if not isinstance(self.plan, ImplantPlan):
            raise DecisionError("Candidate.plan phải là ImplantPlan")
        if not isinstance(self.metrics, dict):
            raise DecisionError("Candidate.metrics phải là dict")

    def to_dict(self) -> dict:
        # NaN/±Inf (không tính được) lưu thành null để JSON hợp lệ; ý nghĩa giữ nguyên
        m = {k: _json_safe_value(v) for k, v in self.metrics.items()}
        return {"id": self.id, "plan": self.plan.to_dict(), "metrics": m}

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        if not isinstance(d, dict):
            raise DecisionError("Candidate phải là dict")
        try:
            return cls(id=d["id"], plan=ImplantPlan.from_dict(d["plan"]), metrics=dict(d.get("metrics", {})))
        except DecisionError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise DecisionError(f"Candidate không hợp lệ: {exc}") from exc


@dataclass(frozen=True)
class Constraint:
    """Ràng buộc chuyên môn cứng: metric <op> value. Vi phạm -> loại, không cân đo."""
    id: str
    metric: str
    op: str
    value: object
    source: str            # tài liệu/quyết định nào đặt ngưỡng này (bắt buộc)

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise DecisionError("ràng buộc thiếu id")
        if not isinstance(self.metric, str) or not self.metric.strip():
            raise DecisionError(f"ràng buộc {self.id}: thiếu metric")
        if self.op not in OPS:
            raise DecisionError(f"ràng buộc {self.id}: toán tử {self.op!r} không hỗ trợ")
        # K11h: a display / uncertified number must never gate a decision (fail closed).
        if _is_uncertified_display_metric(self.metric):
            raise DecisionError(
                f"ràng buộc {self.id}: metric {self.metric!r} là số hiển thị CHƯA chứng nhận, "
                "không được dùng làm cổng an toàn"
            )
        if not isinstance(self.source, str) or not self.source.strip():
            raise DecisionError(f"ràng buộc {self.id}: thiếu nguồn ngưỡng")
        if self.op in ("<=", ">=", "<", ">"):
            try:
                py_val = _to_py_number(self.value, f"ràng buộc {self.id}")
            except DecisionError as exc:
                raise DecisionError(f"ràng buộc {self.id}: {self.op} cần ngưỡng số hữu hạn") from exc
            object.__setattr__(self, "value", py_val)
        else:
            # == / != : chấp nhận bool, số hữu hạn (không bool), hoặc str
            if isinstance(self.value, _BOOL_TYPES):
                object.__setattr__(self, "value", bool(self.value))
            elif isinstance(self.value, _REAL_NUM_TYPES):
                py_val = _to_py_number(self.value, f"ràng buộc {self.id}")
                object.__setattr__(self, "value", py_val)
            elif isinstance(self.value, str):
                pass
            else:
                raise DecisionError(
                    f"ràng buộc {self.id}: {self.op} chỉ nhận ngưỡng bool, số hữu hạn hoặc str, không nhận {self.value!r}"
                )


@dataclass(frozen=True)
class Objective:
    """Một tiêu chí so sánh. Không có trọng số."""
    metric: str
    sense: str              # "min" | "max"
    label: str = ""

    def __post_init__(self):
        if not isinstance(self.metric, str) or not self.metric.strip():
            raise DecisionError("mục tiêu thiếu metric")
        # K11h: uncertified / display-only metrics must never rank or optimize candidates.
        if _is_uncertified_display_metric(self.metric):
            raise DecisionError(
                f"mục tiêu {self.metric!r} là số hiển thị CHƯA chứng nhận, "
                "không được dùng để xếp hạng phương án"
            )
        if self.sense not in SENSES:
            raise DecisionError(f"mục tiêu {self.metric}: sense phải là min/max")


@dataclass(frozen=True)
class DecisionConfig:
    version: str
    approved_by: str
    constraints: tuple[Constraint, ...]
    objectives: tuple[Objective, ...]

    def __post_init__(self):
        if not isinstance(self.version, str) or not self.version.strip():
            raise DecisionError("config version phải là chuỗi không rỗng")
        _validate_reviewer(
            self.approved_by,
            err_cls=DecisionError,
            context="config ràng buộc/mục tiêu approved_by",
        )
        if isinstance(self.constraints, (str, bytes, bytearray, Mapping)) or not hasattr(
            self.constraints, "__iter__"
        ):
            raise DecisionError("config constraints phải là dãy các Constraint")
        if isinstance(self.objectives, (str, bytes, bytearray, Mapping)) or not hasattr(
            self.objectives, "__iter__"
        ):
            raise DecisionError("config objectives phải là dãy các Objective")
        try:
            cons_tuple = tuple(self.constraints)
            objs_tuple = tuple(self.objectives)
        except TypeError as exc:
            raise DecisionError(f"config constraints/objectives không hợp lệ: {exc}") from exc
        object.__setattr__(self, "constraints", cons_tuple)
        object.__setattr__(self, "objectives", objs_tuple)

        for c in cons_tuple:
            if not isinstance(c, Constraint):
                raise DecisionError(
                    f"mọi phần tử trong constraints phải là Constraint, nhận {type(c).__name__}"
                )
        for o in objs_tuple:
            if not isinstance(o, Objective):
                raise DecisionError(
                    f"mọi phần tử trong objectives phải là Objective, nhận {type(o).__name__}"
                )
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
        if not isinstance(version, str) or not version.strip():
            raise DecisionError("config version phải là chuỗi không rỗng")
        approved_by = raw["approved_by"]
        if not isinstance(approved_by, str):
            raise DecisionError("config approved_by phải là chuỗi tên người duyệt, không phải None/kiểu khác")
        raw_constraints = raw["constraints"]
        raw_objectives = raw["objectives"]
        if not isinstance(raw_constraints, (list, tuple)) or not isinstance(raw_objectives, (list, tuple)):
            raise DecisionError("config constraints và objectives phải là danh sách")
        try:
            constraints = tuple(Constraint(**c) for c in raw_constraints)
            objectives = tuple(Objective(**o) for o in raw_objectives)
        except DecisionError:
            raise
        except (TypeError, ValueError) as exc:
            raise DecisionError(f"config constraints/objectives không hợp lệ: {exc}") from exc
        return cls(
            version=version,
            approved_by=approved_by,
            constraints=constraints,
            objectives=objectives,
        )

    def to_dict(self) -> dict:
        return {"version": self.version, "approved_by": self.approved_by,
                "constraints": [vars(c) for c in self.constraints],
                "objectives": [vars(o) for o in self.objectives]}
