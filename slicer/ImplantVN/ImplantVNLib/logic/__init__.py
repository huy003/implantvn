"""Pure-Python decoupled logic modules for the ImplantVN 3D Slicer shell."""
from __future__ import annotations

from .env_check import EnvCheckError, EnvCheckResult, ensure_ivn_importable, run_env_check
from .layers import LAYER_SPECS, LayerManager, LayerSpec, LayerState, VIEW_MODES
from .mrml_bridge import ijk_lps_to_ijk_ras, ijk_ras_to_ijk_lps
from .reslice import (
    ImplantFrame,
    ReslicePlanes,
    build_implant_frame,
    compute_reslice_matrices,
)
from .shell_logic import ShellSession
from .workflow_gate import (
    CLINICAL_DISCLAIMER_VI,
    STEPS,
    StepSpec,
    StepStatus,
    WorkflowGate,
    WorkflowGateError,
)

__all__ = [
    "CLINICAL_DISCLAIMER_VI",
    "EnvCheckError",
    "EnvCheckResult",
    "ImplantFrame",
    "LAYER_SPECS",
    "LayerManager",
    "LayerSpec",
    "LayerState",
    "ReslicePlanes",
    "STEPS",
    "ShellSession",
    "StepSpec",
    "StepStatus",
    "VIEW_MODES",
    "WorkflowGate",
    "WorkflowGateError",
    "build_implant_frame",
    "compute_reslice_matrices",
    "ensure_ivn_importable",
    "ijk_lps_to_ijk_ras",
    "ijk_ras_to_ijk_lps",
    "run_env_check",
]
