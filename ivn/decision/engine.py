"""Decision Engine: ràng buộc cứng -> tập Pareto -> bác sĩ chọn.

Engine KHÔNG chọn thay bác sĩ và không gộp các tiêu chí bằng trọng số.
Thứ tự trình bày (dùng cho Top-k agreement) là tạm thời, không dùng trọng số và tất định:
front trước, trong cùng front xếp theo số phương án mà nó trội hơn (giảm dần), rồi theo Candidate.id.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib, hmac, json, math, os, time
import numpy as np

from .constraints import filter_feasible
from .model import (
    _BOOL_TYPES,
    _MAX_DECISION_ITEMS,
    _RESERVED_OPTIONAL_SAFETY_METRICS,
    Candidate,
    DecisionConfig,
    DecisionError,
    _snapshot_candidate,
)
from .pareto import non_dominated_sort, objective_vector

ENGINE_VERSION = "de-0.1"
ORDERING_RULE = "front_then_dominance_count_then_id"
_DECISION_HMAC_KEY: bytes = os.urandom(32)


def _norm_dec(v: object) -> object:
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        return ({"__nf__": "nan" if math.isnan(fv) else ("inf" if fv > 0 else "-inf")} if not math.isfinite(fv) else (0.0 if fv == 0.0 else fv))
    if isinstance(v, Mapping):
        return {str(k): _norm_dec(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_norm_dec(x) for x in v]
    raise TypeError(type(v).__name__)


def _dec_dumps(obj: object) -> bytes:
    return json.dumps(_norm_dec(obj), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _dec_seal(res: "DecisionResult") -> str:
    doc = {
        "engine_version": res.engine_version, "config_version": res.config_version, "ordering_rule": ORDERING_RULE,
        "objectives": res.objectives, "rejected": res.rejected, "fronts": res.fronts,
        "dominated_by": {k: sorted(v) for k, v in res.dominated_by.items()}, "presented": res.presented,
        "config_digest": res._bound_config_digest, "constraints": list(res._bound_constraints),
        "candidates_digest": res._bound_candidates_digest, "decided_ns": res._bound_decided_ns,
    }
    return hmac.new(_DECISION_HMAC_KEY, _dec_dumps(doc), hashlib.sha256).hexdigest()


def verify_decision_provenance(
    result: "DecisionResult", candidates: Sequence[Candidate], config: DecisionConfig | None = None,
) -> tuple[bool, str]:
    """Xác minh DecisionResult khớp cấu hình ràng buộc và ứng viên lúc decide()."""
    if not isinstance(result, DecisionResult):
        return False, "DecisionResult không hợp lệ"
    is_hex64 = lambda s: type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s)
    if not (is_hex64(result._decision_seal) and is_hex64(result._bound_config_digest) and is_hex64(result._bound_candidates_digest)
            and type(result._bound_constraints) is tuple and type(result._bound_decided_ns) is int and result._bound_decided_ns > 0):
        return False, "DecisionResult thiếu dấu niêm phong nguồn gốc tại thời điểm quyết định"
    try:
        if not hmac.compare_digest(result._decision_seal, _dec_seal(result)):
            return False, "DecisionResult đã bị sửa đổi sau khi chạy Decision Engine"
        cands_digest = hashlib.sha256(_dec_dumps([{"id": c.id, "plan": c.plan.to_dict(), "metrics": dict(c.metrics)} for c in sorted(candidates, key=lambda x: x.id)])).hexdigest()
        if not hmac.compare_digest(cands_digest, result._bound_candidates_digest):
            return False, "Kế hoạch hoặc số đo của Candidate đã thay đổi so với thời điểm chạy Decision Engine"
        if config is not None:
            if not isinstance(config, DecisionConfig) or not hmac.compare_digest(hashlib.sha256(_dec_dumps(config.to_dict())).hexdigest(), result._bound_config_digest):
                return False, "DecisionConfig không khớp cấu hình ràng buộc/mục tiêu lúc chạy Decision Engine"
    except (TypeError, ValueError):
        return False, "Dữ liệu không hợp lệ khi xác minh nguồn gốc DecisionResult"
    return True, ""


@dataclass
class DecisionResult:
    engine_version: str
    config_version: str
    rejected: dict[str, list[str]]          # id -> lý do loại (ràng buộc cứng hoặc thiếu chỉ số mục tiêu)
    fronts: list[list[str]]                 # fronts[0] = tập Pareto
    dominated_by: dict[str, list[str]]
    presented: list[str]                    # thứ tự trình bày cho bác sĩ
    objectives: list[dict] = field(default_factory=list)
    _bound_config_digest: str = field(default="", repr=False, compare=False)
    _bound_constraints: tuple[dict, ...] = field(default=(), repr=False, compare=False)
    _bound_candidates_digest: str = field(default="", repr=False, compare=False)
    _bound_decided_ns: int = field(default=0, repr=False, compare=False)
    _decision_seal: str = field(default="", repr=False, compare=False)

    @property
    def pareto(self) -> list[str]:
        return self.fronts[0] if self.fronts else []

    @property
    def no_feasible(self) -> bool:
        return not self.fronts

    def to_dict(self) -> dict:
        return {
            "engine_version": str(self.engine_version),
            "config_version": str(self.config_version),
            "ordering_rule": ORDERING_RULE,
            "objectives": [dict(o) for o in self.objectives],
            "rejected": {str(k): list(v) for k, v in self.rejected.items()},
            "fronts": [list(f) for f in self.fronts],
            "dominated_by": {str(k): list(v) for k, v in self.dominated_by.items()},
            "presented": list(self.presented),
        }


def decide(cands: Iterable[Candidate], config: DecisionConfig) -> DecisionResult:
    if not isinstance(config, DecisionConfig):
        raise DecisionError("config phải là DecisionConfig hợp lệ")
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

    # P0-2 & P2-1: chụp bản sao độc lập của metrics ngay khi từng phần tử rời iterator
    # (trước khi tiến generator sang lần yield kế tiếp) và không bao giờ gọi __len__.
    snapshots: list[Candidate] = []
    for raw_cand in it:
        snapshots.append(_snapshot_candidate(raw_cand))
        if len(snapshots) > _MAX_DECISION_ITEMS:
            raise DecisionError(f"cands vượt quá giới hạn số phần tử ({_MAX_DECISION_ITEMS})")
    candidates = tuple(snapshots)

    ids = [c.id for c in candidates]
    if len(set(ids)) != len(ids):
        raise DecisionError("id phương án bị trùng")
    # K10: metric an toàn opt-in (ống/mũi khoan/cặp implant) đã có trong ứng viên thì BẮT BUỘC có
    # Constraint do người dùng cấp; nếu không, số đo chỉ để hiển thị và ứng viên vẫn "đạt" (fail-open).
    from ivn.safety_link import OPTIONAL_SAFETY_METRIC_NAMES, SafetyLinkError, require_constraints_for

    if _RESERVED_OPTIONAL_SAFETY_METRICS != OPTIONAL_SAFETY_METRIC_NAMES:
        raise DecisionError("Danh mục metric an toàn K10 không đồng bộ với ivn.safety_link")

    present = sorted(
        {
            k
            for c in candidates
            for k in dict.keys(c.metrics)
            if k in OPTIONAL_SAFETY_METRIC_NAMES
        }
    )
    if present:
        try:
            require_constraints_for(present, config.constraints)
        except SafetyLinkError as e:
            raise DecisionError(str(e)) from e
    feasible, rejected = filter_feasible(candidates, config.constraints)

    vectors = {}
    for c in feasible:
        try:
            vectors[c.id] = objective_vector(c, config.objectives)
        except DecisionError as e:          # không so sánh được -> không trình bày như phương án hợp lệ
            rejected[c.id] = [str(e)]

    fronts, dominated_by = non_dominated_sort(vectors)
    n_dominates = {i: 0 for i in vectors}
    for doms in dominated_by.values():
        for dom_id in doms:
            n_dominates[dom_id] += 1
    fronts = [sorted(f, key=lambda i: (-n_dominates[i], i)) for f in fronts]
    res = DecisionResult(
        engine_version=ENGINE_VERSION, config_version=config.version, rejected=rejected,
        fronts=fronts, dominated_by=dominated_by, presented=[i for f in fronts for i in f],
        objectives=[{"metric": o.metric, "sense": o.sense} for o in config.objectives])
    try:
        res._bound_config_digest = hashlib.sha256(_dec_dumps(config.to_dict())).hexdigest()
        res._bound_constraints = tuple(dict(vars(c)) for c in config.constraints)
        res._bound_candidates_digest = hashlib.sha256(_dec_dumps([{"id": c.id, "plan": c.plan.to_dict(), "metrics": dict(c.metrics)} for c in sorted(candidates, key=lambda x: x.id)])).hexdigest()
        res._bound_decided_ns = time.perf_counter_ns()
        res._decision_seal = _dec_seal(res)
    except (TypeError, ValueError):
        pass
    return res
