"""Decision Engine: ràng buộc cứng -> tập Pareto -> bác sĩ chọn.

Engine KHÔNG chọn thay bác sĩ và không gộp các tiêu chí bằng trọng số.
Thứ tự trình bày (dùng cho Top-k agreement) là tạm thời và không dùng trọng số:
front trước, trong cùng front xếp theo số phương án mà nó trội hơn (giảm dần), rồi theo thứ tự đầu vào.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .constraints import filter_feasible
from .model import Candidate, DecisionConfig, DecisionError
from .pareto import non_dominated_sort, objective_vector

ENGINE_VERSION = "de-0.1"
ORDERING_RULE = "front_then_dominance_count_then_input"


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


def decide(cands: list[Candidate], config: DecisionConfig) -> DecisionResult:
    ids = [c.id for c in cands]
    if len(set(ids)) != len(ids):
        raise DecisionError("id phương án bị trùng")
    feasible, rejected = filter_feasible(cands, config.constraints)

    vectors = {}
    for c in feasible:
        try:
            vectors[c.id] = objective_vector(c, config.objectives)
        except DecisionError as e:          # không so sánh được -> không trình bày như phương án hợp lệ
            rejected[c.id] = [str(e)]

    fronts, dominated_by = non_dominated_sort(vectors)
    order = {i: k for k, i in enumerate(ids)}
    n_dominates = {i: sum(i in dominated_by[j] for j in vectors) for i in vectors}
    fronts = [sorted(f, key=lambda i: (-n_dominates[i], order[i])) for f in fronts]
    return DecisionResult(
        engine_version=ENGINE_VERSION, config_version=config.version, rejected=rejected,
        fronts=fronts, dominated_by=dominated_by, presented=[i for f in fronts for i in f],
        objectives=[{"metric": o.metric, "sense": o.sense} for o in config.objectives])
