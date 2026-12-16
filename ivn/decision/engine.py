"""Decision Engine: ràng buộc cứng -> tập Pareto -> bác sĩ chọn.

Engine KHÔNG chọn thay bác sĩ và không gộp các tiêu chí bằng trọng số.
Thứ tự trình bày (dùng cho Top-k agreement) là tạm thời, không dùng trọng số và tất định:
front trước, trong cùng front xếp theo số phương án mà nó trội hơn (giảm dần), rồi theo Candidate.id.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from .constraints import filter_feasible
from .model import Candidate, DecisionConfig, DecisionError
from .pareto import non_dominated_sort, objective_vector

ENGINE_VERSION = "de-0.1"
ORDERING_RULE = "front_then_dominance_count_then_id"


@dataclass
class DecisionResult:
    engine_version: str
    config_version: str
    rejected: dict[str, list[str]]          # id -> lý do loại (ràng buộc cứng hoặc thiếu chỉ số mục tiêu)
    fronts: list[list[str]]                 # fronts[0] = tập Pareto
    dominated_by: dict[str, list[str]]
    presented: list[str]                    # thứ tự trình bày cho bác sĩ
    objectives: list[dict] = field(default_factory=list)

    @property
    def pareto(self) -> list[str]:
        return self.fronts[0] if self.fronts else []

    @property
    def no_feasible(self) -> bool:
        return not self.fronts

    def to_dict(self) -> dict:
        return {"engine_version": self.engine_version, "config_version": self.config_version,
                "ordering_rule": ORDERING_RULE, "objectives": self.objectives,
                "rejected": self.rejected, "fronts": self.fronts,
                "dominated_by": self.dominated_by, "presented": self.presented}


def decide(cands: Iterable[Candidate], config: DecisionConfig) -> DecisionResult:
    if not isinstance(config, DecisionConfig):
        raise DecisionError("config phải là DecisionConfig hợp lệ")
    if isinstance(cands, (str, bytes, bytearray, Mapping)) or not hasattr(cands, "__iter__"):
        raise DecisionError("cands phải là dãy các Candidate")
    try:
        candidates = tuple(cands)
    except TypeError as exc:
        raise DecisionError(f"cands phải là dãy các Candidate: {exc}") from exc
    for c in candidates:
        if not isinstance(c, Candidate):
            raise DecisionError(
                f"mọi phần tử trong cands phải là Candidate, nhận {type(c).__name__}"
            )
    ids = [c.id for c in candidates]
    if len(set(ids)) != len(ids):
        raise DecisionError("id phương án bị trùng")
    # K10: metric an toàn opt-in (ống/mũi khoan/cặp implant) đã có trong ứng viên thì BẮT BUỘC có
    # Constraint do người dùng cấp; nếu không, số đo chỉ để hiển thị và ứng viên vẫn "đạt" (fail-open).
    from ivn.safety_link import OPTIONAL_SAFETY_METRIC_NAMES, SafetyLinkError, require_constraints_for

    present = sorted({k for c in candidates for k in c.metrics if k in OPTIONAL_SAFETY_METRIC_NAMES})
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
    return DecisionResult(
        engine_version=ENGINE_VERSION, config_version=config.version, rejected=rejected,
        fronts=fronts, dominated_by=dominated_by, presented=[i for f in fronts for i in f],
        objectives=[{"metric": o.metric, "sense": o.sense} for o in config.objectives])
