"""10-layer visualization state & Clinician vs Patient mode visibility rules.

Enforces WP03_slicer_shell_SPEC.md sections 4 and 5.1:
- Exact 10 anatomical/planning layers with colors, opacity, and MRML node types.
- NO hardcoded clinical safety margin default (e.g. never default to 2.0 mm);
  when unconfigured, ``safety_margin_mm`` is ``None`` and marked ``THAM_SO_MO``.
- In ``patient_consultation`` mode, editing is disabled and any layer whose
  backing artifact(s) are not ``approved`` is strictly hidden (fail-closed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ivn.geom.dicom_io import DensityWindow, density_window

from .workflow_gate import WorkflowGate, is_ai_actor

VIEW_MODES = ("clinician", "patient_consultation")
AUGMENTATION_PHASES = ("before", "after")
AUGMENTATION_DISCLAIMER_VI = (
    "Mô phỏng hình học dự kiến để giải thích phương án — "
    "không dự đoán lành thương hay lượng vật liệu thực"
)


class LayerError(ValueError):
    """Raised on invalid layer configuration, mode transition, or unapproved margin."""


def apply_density_window(display_node, *, center: int, width: int) -> DensityWindow:
    """Set only MRML scalar display properties. A collapsed range leaves the previous display intact."""
    window = density_window(center, width)
    lo, hi = window.bounds
    if lo == hi:
        return window
    if not callable(getattr(display_node, "IsA", None)) or not display_node.IsA("vtkMRMLScalarVolumeDisplayNode"):
        raise LayerError("Cần nút hiển thị thể tích vô hướng MRML")
    previous = display_node.StartModify()
    try:
        display_node.AutoWindowLevelOff()
        display_node.SetWindowLevel(hi - lo, window.center)
    finally:
        display_node.EndModify(previous)
    return window


@dataclass(frozen=True)
class LayerSpec:
    """Static metadata for one of the 10 visualization layers."""

    layer_id: str
    title_vi: str
    mrml_class: str
    color_rgb: Tuple[float, float, float]
    default_opacity: float
    default_visible: bool
    artifact_ids: Tuple[str, ...]
    patient_artifact_ids: Tuple[str, ...]
    provenance_note_vi: str = ""


@dataclass
class LayerState:
    """Mutable runtime state for a visualization layer."""

    spec: LayerSpec
    visible: bool
    opacity: float
    editable: bool
    provenance_badge: str = "[AI tạo]"
    approved: bool = False


LAYER_SPECS: Tuple[LayerSpec, ...] = (
    LayerSpec(
        layer_id="cbct_volume",
        title_vi="Ảnh CBCT gốc",
        mrml_class="vtkMRMLScalarVolumeNode",
        color_rgb=(1.0, 1.0, 1.0),
        default_opacity=1.0,
        default_visible=True,
        artifact_ids=("case_intake",),
        patient_artifact_ids=("case_intake",),
        provenance_note_vi="CBCT gray value ≠ calibrated HU",
    ),
    LayerSpec(
        layer_id="bone",
        title_vi="Xương hàm (CurrentBone)",
        mrml_class="vtkMRMLSegmentationNode",
        color_rgb=(0.89, 0.87, 0.56),
        default_opacity=0.45,
        default_visible=True,
        artifact_ids=("anatomy_bone",),
        patient_artifact_ids=("anatomy_bone",),
    ),
    LayerSpec(
        layer_id="canal",
        title_vi="Ống thần kinh hàm dưới (IAN)",
        mrml_class="vtkMRMLSegmentationNode",
        color_rgb=(0.85, 0.40, 0.31),
        default_opacity=1.0,
        default_visible=True,
        artifact_ids=("anatomy_canal",),
        patient_artifact_ids=("anatomy_canal",),
    ),
    LayerSpec(
        layer_id="sinus",
        title_vi="Xoang hàm & Đáy xoang",
        mrml_class="vtkMRMLSegmentationNode",
        color_rgb=(0.20, 0.80, 0.85),
        default_opacity=0.65,
        default_visible=True,
        artifact_ids=("anatomy_sinus",),
        patient_artifact_ids=("anatomy_sinus",),
    ),
    LayerSpec(
        layer_id="teeth",
        title_vi="Răng & Chân răng kế cận",
        mrml_class="vtkMRMLSegmentationNode",
        color_rgb=(0.92, 0.87, 0.71),
        default_opacity=0.75,
        default_visible=True,
        artifact_ids=("anatomy_teeth",),
        patient_artifact_ids=("anatomy_teeth",),
    ),
    LayerSpec(
        layer_id="ios",
        title_vi="Scan trong miệng (IOS trên/dưới)",
        mrml_class="vtkMRMLModelNode",
        color_rgb=(0.75, 0.85, 0.95),
        default_opacity=0.80,
        default_visible=True,
        artifact_ids=("registration",),
        patient_artifact_ids=("registration",),
    ),
    LayerSpec(
        layer_id="bite",
        title_vi="Bite scan (Khớp cắn tĩnh)",
        mrml_class="vtkMRMLModelNode",
        color_rgb=(0.65, 0.78, 0.88),
        default_opacity=0.65,
        default_visible=False,
        artifact_ids=("registration",),
        patient_artifact_ids=("registration",),
    ),
    LayerSpec(
        layer_id="virtual_crown",
        title_vi="Mão phục hình ảo",
        mrml_class="vtkMRMLModelNode",
        color_rgb=(0.98, 0.96, 0.90),
        default_opacity=0.70,
        default_visible=True,
        artifact_ids=("prosthetic_plan",),
        patient_artifact_ids=("prosthetic_plan",),
    ),
    LayerSpec(
        layer_id="implant_envelope",
        title_vi="Hình bao Implant & Vùng an toàn",
        mrml_class="vtkMRMLModelNode",
        color_rgb=(0.20, 0.65, 0.95),
        default_opacity=0.90,
        default_visible=True,
        artifact_ids=("implant_candidates",),
        patient_artifact_ids=("approved_plan",),
    ),
    LayerSpec(
        layer_id="planned_augmentation",
        title_vi="Vùng ghép xương / Nâng xoang dự kiến",
        mrml_class="vtkMRMLSegmentationNode",
        color_rgb=(0.35, 0.82, 0.45),
        default_opacity=0.55,
        default_visible=False,
        artifact_ids=("augmentation_plan",),
        patient_artifact_ids=("augmentation_plan",),
        provenance_note_vi=AUGMENTATION_DISCLAIMER_VI,
    ),
)

_SPEC_BY_ID: Dict[str, LayerSpec] = {spec.layer_id: spec for spec in LAYER_SPECS}


class LayerManager:
    """Manages layer visibility, opacity, safety margin config, and mode rules."""

    def __init__(self, safety_margin_mm: Optional[float] = None, *, approved_by: Optional[str] = None) -> None:
        self._mode: str = "clinician"
        self._augmentation_phase: str = "after"
        self._safety_margin_mm: Optional[float] = None
        self._safety_margin_approved_by: Optional[str] = None
        self._states: Dict[str, LayerState] = {
            spec.layer_id: LayerState(
                spec=spec,
                visible=spec.default_visible,
                opacity=spec.default_opacity,
                editable=True,
            )
            for spec in LAYER_SPECS
        }
        if safety_margin_mm is not None:
            self.configure_safety_margin(safety_margin_mm, approved_by=approved_by or "")

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def augmentation_phase(self) -> str:
        return self._augmentation_phase

    @property
    def safety_margin_mm(self) -> Optional[float]:
        return self._safety_margin_mm

    @property
    def safety_margin_status(self) -> str:
        if self._safety_margin_mm is None:
            return "THAM_SO_MO"
        return f"approved:{self._safety_margin_approved_by}"

    @property
    def safety_margin_visible(self) -> bool:
        """Safety envelope cannot render until an approved margin is configured."""
        return self._safety_margin_mm is not None

    def configure_safety_margin(self, margin_mm: float, *, approved_by: str) -> None:
        """Set safety margin radius from clinician-approved config (NO default)."""
        if is_ai_actor(approved_by):
            raise LayerError("Ngưỡng safety_margin_mm phải do chuyên gia duyệt, không phải AI/agent")
        if isinstance(margin_mm, bool) or not isinstance(margin_mm, (int, float)):
            raise LayerError(f"safety_margin_mm phải là số thực, nhận {margin_mm!r}")
        val = float(margin_mm)
        if not math.isfinite(val) or val <= 0.0:
            raise LayerError(f"safety_margin_mm phải > 0, nhận {margin_mm!r}")
        self._safety_margin_mm = val
        self._safety_margin_approved_by = str(approved_by).strip()

    def clear_safety_margin(self) -> None:
        self._safety_margin_mm = None
        self._safety_margin_approved_by = None

    def set_mode(self, mode: str, gate: Optional[WorkflowGate] = None) -> None:
        """Switch between ``clinician`` and ``patient_consultation`` modes.

        Switching to ``patient_consultation`` fails closed if *gate* is provided
        and ``gate.can_enter_patient_mode()`` is ``False``.
        """
        if mode not in VIEW_MODES:
            raise LayerError(f"Chế độ không hợp lệ: {mode!r}, phải thuộc {VIEW_MODES}")
        if mode == "patient_consultation" and gate is not None and not gate.can_enter_patient_mode():
            raise LayerError(
                "Chưa thể vào Chế độ Tư vấn Bệnh nhân: kế hoạch chưa được bác sĩ duyệt (approved)"
            )
        self._mode = mode

    def set_layer_visibility(self, layer_id: str, visible: bool) -> None:
        state = self._require_layer(layer_id)
        if self._mode == "patient_consultation" and not state.approved and visible:
            raise LayerError(f"Không thể bật lớp chưa duyệt '{layer_id}' ở Chế độ Bệnh nhân")
        state.visible = bool(visible)

    def set_layer_opacity(self, layer_id: str, opacity: float) -> None:
        state = self._require_layer(layer_id)
        if isinstance(opacity, bool) or not isinstance(opacity, (int, float)):
            raise LayerError(f"opacity phải là số thực trong [0, 1], nhận {opacity!r}")
        val = float(opacity)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise LayerError(f"opacity phải nằm trong [0.0, 1.0], nhận {opacity!r}")
        state.opacity = val

    def set_augmentation_phase(self, phase: str) -> str:
        """Toggle Before/After augmentation display and return mandatory disclaimer."""
        if phase not in AUGMENTATION_PHASES:
            raise LayerError(f"phase phải thuộc {AUGMENTATION_PHASES}, nhận {phase!r}")
        self._augmentation_phase = phase
        return AUGMENTATION_DISCLAIMER_VI

    def _require_layer(self, layer_id: str) -> LayerState:
        if layer_id not in self._states:
            raise LayerError(f"Không tìm thấy lớp hiển thị: {layer_id!r}")
        return self._states[layer_id]

    def _is_layer_approved(self, spec: LayerSpec, gate: Optional[WorkflowGate], target_ids: Tuple[str, ...]) -> bool:
        if gate is None:
            return False
        if gate.is_intake_blocked:
            return False
        relevant = [aid for aid in target_ids if aid in gate.graph.a]
        if not relevant:
            return False
        return all(gate.is_artifact_approved(aid) for aid in relevant)

    def get_effective_layers(self, gate: Optional[WorkflowGate] = None) -> Dict[str, LayerState]:
        """Return effective layer states applying mode, approval, and Before/After rules."""
        is_patient = self._mode == "patient_consultation"
        effective: Dict[str, LayerState] = {}

        for spec in LAYER_SPECS:
            base = self._states[spec.layer_id]
            target_aids = spec.patient_artifact_ids if is_patient else spec.artifact_ids
            approved = self._is_layer_approved(spec, gate, target_aids)

            badge = "[AI tạo]"
            if gate is not None:
                present_aids = [aid for aid in spec.artifact_ids if aid in gate.graph.a]
                if present_aids and any(gate.provenance_badge(aid) == "[Bác sĩ đã sửa]" for aid in present_aids):
                    badge = "[Bác sĩ đã sửa]"

            visible = base.visible
            if spec.layer_id == "planned_augmentation" and self._augmentation_phase == "before":
                visible = False

            if is_patient:
                # Strict fail-closed Patient Consultation rule: only approved artifacts render, read-only
                if not approved:
                    visible = False
                editable = False
            else:
                editable = True

            effective[spec.layer_id] = LayerState(
                spec=spec,
                visible=visible,
                opacity=base.opacity,
                editable=editable,
                provenance_badge=badge,
                approved=approved,
            )

        return effective
