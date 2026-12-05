"""Pure-Python session coordinator for ImplantVN Slicer shell.

Delegates all calculations and state rules to ``ivn.*`` and ``logic/*``.
Zero geometry, decision, or cost calculations are implemented here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ivn.cost import CostError, load_price_catalog, present_options
from ivn.report_guard import guard as report_guard_text

from .env_check import EnvCheckResult, run_env_check
from .layers import LayerManager, LayerState
from .reslice import ReslicePlanes, compute_reslice_matrices
from .workflow_gate import CLINICAL_DISCLAIMER_VI, StepStatus, WorkflowGate, WorkflowGateError


class ShellSession:
    """Headless-testable coordinator backing ``ImplantVNLogic``."""

    def __init__(
        self,
        *,
        case_id: str = "",
        site_fdi: Optional[int] = None,
        pathway: str = "mandible",
        case_dir: Optional[Path] = None,
        safety_margin_mm: Optional[float] = None,
        safety_margin_approved_by: Optional[str] = None,
    ) -> None:
        self.case_id = case_id
        self.site_fdi = site_fdi
        self.case_dir = Path(case_dir) if case_dir is not None else None
        self.gate = WorkflowGate(pathway=pathway)
        self.layers = LayerManager(
            safety_margin_mm=safety_margin_mm,
            approved_by=safety_margin_approved_by,
        )
        self.current_step: int = 1
        self.last_reslice: Optional[ReslicePlanes] = None
        self.env_status: Optional[EnvCheckResult] = None

    def check_environment(self, *, check_slicer: bool = False) -> EnvCheckResult:
        self.env_status = run_env_check(check_slicer=check_slicer)
        return self.env_status

    def disclaimer(self) -> str:
        return CLINICAL_DISCLAIMER_VI

    def select_step(self, step_idx: int) -> StepStatus:
        if not self.gate.can_open_step(step_idx):
            status = self.gate.step_status(step_idx)
            raise WorkflowGateError(
                f"Bước {step_idx} bị khóa: {'; '.join(status.blocked_reasons)}"
            )
        self.current_step = step_idx
        return self.gate.step_status(step_idx)

    def switch_mode(self, mode: str) -> Dict[str, LayerState]:
        self.layers.set_mode(mode, gate=self.gate)
        return self.layers.get_effective_layers(self.gate)

    def effective_layers(self) -> Dict[str, LayerState]:
        return self.layers.get_effective_layers(self.gate)

    def align_reslice_to_implant(
        self,
        platform_lps: Sequence[float],
        axis_lps: Sequence[float],
        bl_dir_lps: Optional[Sequence[float]] = None,
        *,
        depth_mm: float = 0.0,
    ) -> ReslicePlanes:
        planes = compute_reslice_matrices(
            platform_lps=platform_lps,
            axis_lps=axis_lps,
            bl_dir_lps=bl_dir_lps,
            depth_mm=depth_mm,
        )
        self.last_reslice = planes
        return planes

    def guard_patient_explanation(
        self,
        llm_text: str,
        approved_case_json: Dict[str, Any],
        fallback_text: str,
    ) -> Dict[str, Any]:
        """Filter explanation text strictly through ``ivn.report_guard.guard``."""
        safe_text, flagged = report_guard_text(llm_text, approved_case_json, fallback_text)
        return {
            "text": safe_text,
            "flagged_numbers": flagged,
            "used_fallback": bool(flagged),
        }

    def prepare_patient_cost_options(
        self,
        priced_options: List[Dict[str, Any]],
        budget_vnd: Optional[int],
        *,
        catalog_raw: Optional[Dict[str, Any]] = None,
        today: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Delegate approved-option cost presentation strictly to ``ivn.cost``."""
        if not self.gate.can_enter_patient_mode():
            raise CostError("Chưa duyệt toàn chuỗi điều trị — không thể trình bày chi phí cho bệnh nhân")
        if catalog_raw is not None and today is not None:
            load_price_catalog(catalog_raw, today)
        return present_options(priced_options, budget_vnd)
