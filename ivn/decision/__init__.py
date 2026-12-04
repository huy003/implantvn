"""Decision Engine — lõi nghiên cứu riêng của ImplantVN.

Luồng: ứng viên (planner F09) -> loại theo ràng buộc cứng -> tập Pareto -> bác sĩ chọn/hiệu chỉnh
-> ghi vào Expert Knowledge Base (`ivn.knowledge`). Hỗ trợ quyết định, không dùng điều trị thật.
"""
from .engine import DecisionResult, decide
from .model import Candidate, Constraint, DecisionConfig, DecisionError, ImplantPlan, Objective

__all__ = ["Candidate", "Constraint", "DecisionConfig", "DecisionError", "DecisionResult",
           "ImplantPlan", "Objective", "decide"]
