"""A10-01: bác sĩ chỉnh tay vị trí/kích thước implant ở Bước 7 (thuần Python; Slicer/Qt nạp lười).

Lõi (headless-testable, KHÔNG có công thức lâm sàng mới):
- :class:`EditPose` + phép hình học tối thiểu (xoay trục, ma trận cứng base->pose) để nối tay kéo của
  Slicer (``vtkMRMLTransformNode``) với số đo.
- :func:`evaluate_pose` chạy lại ĐÚNG các hàm đo của ``ivn`` (``ivn.decision.adapter.build_candidate``
  cho khoảng cách ống/xoang/chân răng; ``ivn.geom.geometry.bone_wall_profile`` + ``width_profile``
  cho thành xương; ``ivn.geom.batch.surface_containment_ratio``) rồi so với CÁC RÀNG BUỘC CÓ SẴN trong
  config đã duyệt của ca (``DecisionConfig.constraints``) bằng ``ivn.decision.constraints.check``.
  Không có ngưỡng mặc định: không có ràng buộc trong config = chỉ hiển thị số, không PASS/FAIL.
- Fail closed: không tính được -> UNKNOWN (không bao giờ 0 hay PASS). K11 phương án A: RBH chứng nhận
  = UNKNOWN ("bác sĩ đo tay xác nhận") và hàng RBH không bao giờ tự PASS.
- :class:`PlacementEditor`: lịch sử hoàn tác, debounce, ghi version mới vào cổng duyệt
  (``WorkflowGate.record_placement_edit``), "khôi phục đề xuất AI".

100% PHANTOM TỔNG HỢP khi chạy ca demo — KHÔNG DÙNG LÂM SÀNG.
"""
from __future__ import annotations

import dataclasses
import json
import math
import numbers
import time
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.bone_audit import (
    ENVELOPE_UNKNOWN_REASONS,
    MAX_ENVELOPE_ANGLES,
    MAX_ENVELOPE_DEPTHS,
    MAX_ENVELOPE_PROBE_STEPS,
    MIN_ENVELOPE_ANGLES,
    MIN_ENVELOPE_DEPTHS,
    SECTOR_NAMES,
    BoneAuditError,
    PeriImplantBoneEnvelope,
    PeriImplantSectorAudit,
    validate_envelope_sample_budget,
)
from ivn.decision.adapter import AdapterError, AdapterMeasurementConfig, build_candidate
from ivn.decision.constraints import check as check_constraint
from ivn.decision.model import Candidate, DecisionError, ImplantPlan
from ivn.frames import FrameError, assert_rigid
from ivn.geom.batch import BatchClearanceEvaluator, surface_containment_ratio
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import (
    Implant,
    bone_wall_profile,
    implant_surface_points,
    width_profile,
)
from ivn.geom.grid import GeometryError, LabelMap
from ivn.planner import MeasurementConfig

from .demo_scene import build_implant_cylinder_mesh
from .workflow_gate import WorkflowGateError

ARTIFACT_ID = "implant_candidates"
STEP_INDEX = 7
LABEL_MANUAL_EDIT_VI = "bác sĩ chỉnh tay"
LABEL_AI_RESTORE_VI = "khôi phục đề xuất AI"
LABEL_SEED_RESTORE_VI = "khôi phục vị trí ban đầu (L8)"
ESTIMATED_POSE_VI = "ESTIMATED / CHƯA DUYỆT"
RBH_MANUAL_VI = "bác sĩ đo tay xác nhận"
DEFAULT_DEBOUNCE_MS = 350
# Khóa ``ShellSession.real_inputs`` mà panel Bước 3 đăng ký để Bước 7 đọc ống bác sĩ vẽ (P1-1).
CLINICIAN_CANAL_INPUT = "clinician_canal"
# Wave20 maxilla sinus gate: Step 3 sinus panel registers the clinician-run (seeded) sinus air
# mask provider here; ``edit_context_for_session`` attaches it as ``masks["maxillary_sinus"]``.
CLINICIAN_SINUS_INPUT = "clinician_sinus"

PASS, FAIL, UNKNOWN = "PASS", "FAIL", "UNKNOWN"
_STATUS_VI = {PASS: "PASS (ĐẠT)", FAIL: "FAIL (KHÔNG ĐẠT)", UNKNOWN: "UNKNOWN (CHƯA XÁC ĐỊNH)"}

# Tham số lấy mẫu hình học: mặc định của chính ``ivn.planner.MeasurementConfig`` (không phải ngưỡng lâm sàng).
_MEAS_DEFAULTS = {f.name: f.default for f in dataclasses.fields(MeasurementConfig) if f.default is not dataclasses.MISSING}
_DEPTH_STEP_MM = float(_MEAS_DEFAULTS["depth_sample_step_mm"])
_SURFACE_STEP_MM = float(_MEAS_DEFAULTS["surface_step_mm"])
_WIDTH_STEP_MM = float(_MEAS_DEFAULTS["width_step_mm"])
_WIDTH_MAX_HALF_MM = float(_MEAS_DEFAULTS["width_max_half_mm"])

_POS_TOL_MM = 1e-6
_AXIS_TOL = 1e-9


class PlacementEditError(RuntimeError):
    """Chỉnh tay bị từ chối (fail closed): thiếu bác sĩ, bước khóa, hay dữ liệu không đủ."""


# ---------------------------------------------------------------------------
# Hình học tối thiểu (đáp án giải tích ở tests/test_implant_edit.py)
# ---------------------------------------------------------------------------


def _unit(v: Sequence[float]) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(a))
    if not math.isfinite(n) or n < 1e-12:
        raise PlacementEditError("Trục implant suy biến (độ dài 0)")
    return a / n


def perpendicular_basis(axis: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Hai vector đơn vị (u, v) trực giao với ``axis`` (cùng quy ước với ``build_implant_cylinder_mesh``)."""
    a = _unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - a * float(np.dot(ref, a))
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return u, v


def tilt_axis(axis0: Sequence[float], theta_deg: float, phi_deg: float) -> np.ndarray:
    """Trục nghiêng ``theta`` độ so với ``axis0``, hướng nghiêng ``phi`` độ trong mặt phẳng (u, v)."""
    a0 = _unit(axis0)
    u, v = perpendicular_basis(a0)
    th, ph = math.radians(theta_deg), math.radians(phi_deg)
    return _unit(math.cos(th) * a0 + math.sin(th) * (math.cos(ph) * u + math.sin(ph) * v))


def axis_tilt_deg(axis0: Sequence[float], axis: Sequence[float]) -> Tuple[float, float]:
    """Nghịch đảo của :func:`tilt_axis`: ``(theta, phi)`` độ; ``phi = 0`` khi ``theta`` ~ 0."""
    a0, a = _unit(axis0), _unit(axis)
    u, v = perpendicular_basis(a0)
    c = max(-1.0, min(1.0, float(np.dot(a, a0))))
    theta = math.degrees(math.acos(c))
    pu, pv = float(np.dot(a, u)), float(np.dot(a, v))
    if math.hypot(pu, pv) < 1e-12:
        return theta, 0.0
    return theta, math.degrees(math.atan2(pv, pu))


def rotation_between(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """Ma trận quay 3x3 nhỏ nhất đưa hướng ``a`` về hướng ``b`` (Rodrigues; xử lý a ~ -b)."""
    ua, ub = _unit(a), _unit(b)
    c = float(np.dot(ua, ub))
    v = np.cross(ua, ub)
    s = float(np.linalg.norm(v))
    if s <= np.finfo(float).eps:
        if c >= 0:
            return np.eye(3)
        u, _v = perpendicular_basis(ua)
        return 2.0 * np.outer(u, u) - np.eye(3)  # quay 180 độ quanh u (u vuông góc a)
    # Do not round small final tilts to identity or divide by 1 + cos near pi.
    v /= s
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _validate_implant_kind(kind: Any) -> str:
    if isinstance(kind, bool) or not isinstance(kind, str):
        raise PlacementEditError("Loại implant phải là chuỗi không rỗng")
    cleaned = kind.strip()
    if not cleaned:
        raise PlacementEditError("Loại implant phải là chuỗi không rỗng")
    return cleaned


def _explicit_implant_kind(obj: Any) -> Optional[str]:
    if isinstance(obj, EditPose):
        return obj._implant_kind
    raw = getattr(obj, "implant_kind", None)
    if raw is None:
        return None
    return _validate_implant_kind(raw)


@dataclass(frozen=True, init=False, eq=False)
class EditPose:
    """Implant một răng: platform, trục (platform -> apex, đơn vị), đường kính, chiều dài (CBCT_LPS, mm)."""

    platform_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    diameter_mm: float
    length_mm: float
    catalog_ref: Optional[str] = None
    graft_type: str = "none"

    def __init__(
        self,
        platform_lps: Sequence[float],
        axis_lps: Sequence[float],
        diameter_mm: float,
        length_mm: float,
        catalog_ref: Optional[str] = None,
        graft_type: str = "none",
        implant_kind: Optional[str] = None,
    ) -> None:
        plat = tuple(float(x) for x in platform_lps)
        ax = tuple(float(x) for x in _unit(axis_lps))
        if len(plat) != 3 or not all(math.isfinite(x) for x in plat):
            raise PlacementEditError("Vị trí platform phải gồm 3 số hữu hạn")
        d, ln = float(diameter_mm), float(length_mm)
        if not (math.isfinite(d) and math.isfinite(ln) and d > 0.0 and ln > 0.0):
            raise PlacementEditError("Đường kính và chiều dài phải là số hữu hạn > 0")
        stored_kind = None if implant_kind is None else _validate_implant_kind(implant_kind)
        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "axis_lps", ax)
        object.__setattr__(self, "diameter_mm", d)
        object.__setattr__(self, "length_mm", ln)
        object.__setattr__(self, "catalog_ref", catalog_ref)
        object.__setattr__(self, "graft_type", graft_type)
        object.__setattr__(self, "_implant_kind", stored_kind)

    @property
    def implant_kind(self) -> str:
        """Loại implant thật (mặc định ``"custom"`` khi caller cũ không truyền ``implant_kind``)."""
        return "custom" if self._implant_kind is None else self._implant_kind

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EditPose):
            return NotImplemented
        return (
            self.platform_lps == other.platform_lps
            and self.axis_lps == other.axis_lps
            and self.diameter_mm == other.diameter_mm
            and self.length_mm == other.length_mm
            and self.catalog_ref == other.catalog_ref
            and self.graft_type == other.graft_type
            and self.implant_kind == other.implant_kind
        )

    def __hash__(self) -> int:
        return hash((
            self.platform_lps,
            self.axis_lps,
            self.diameter_mm,
            self.length_mm,
            self.catalog_ref,
            self.graft_type,
            self.implant_kind,
        ))

    @property
    def apex_lps(self) -> Tuple[float, float, float]:
        p, a = np.asarray(self.platform_lps), np.asarray(self.axis_lps)
        t = p + a * self.length_mm
        return (float(t[0]), float(t[1]), float(t[2]))

    @classmethod
    def from_pose(cls, pose: Any) -> "EditPose":
        """Từ ``ImplantPose`` / ``ImplantPlan`` / ``OptionRow`` của bundle (bảo toàn ``implant_kind`` thật)."""
        raw_kind = pose._implant_kind if isinstance(pose, EditPose) else getattr(pose, "implant_kind", None)
        return cls(
            tuple(pose.platform_lps),
            tuple(pose.axis_lps),
            float(pose.diameter_mm),
            float(pose.length_mm),
            getattr(pose, "catalog_ref", None),
            str(getattr(pose, "graft_type", "none")),
            implant_kind=raw_kind,
        )

    def same_as(self, other: "EditPose", *, pos_tol_mm: float = _POS_TOL_MM) -> bool:
        sk = _explicit_implant_kind(self)
        ok = _explicit_implant_kind(other)
        return (
            float(np.linalg.norm(np.subtract(self.platform_lps, other.platform_lps))) <= pos_tol_mm
            and float(np.linalg.norm(np.subtract(self.axis_lps, other.axis_lps))) <= 1e-7
            and abs(self.diameter_mm - other.diameter_mm) <= 1e-9
            and abs(self.length_mm - other.length_mm) <= 1e-9
            and self.catalog_ref == other.catalog_ref
            and self.graft_type == other.graft_type
            and (sk is None or ok is None or sk == ok)
        )

    def replaced(self, **changes: Any) -> "EditPose":
        kind = changes.pop("implant_kind", self._implant_kind)
        base_vals: Dict[str, Any] = {
            "platform_lps": self.platform_lps,
            "axis_lps": self.axis_lps,
            "diameter_mm": self.diameter_mm,
            "length_mm": self.length_mm,
            "catalog_ref": self.catalog_ref,
            "graft_type": self.graft_type,
        }
        for key in changes:
            if key not in base_vals:
                raise TypeError(f"EditPose.replaced() got an unexpected keyword argument {key!r}")
        base_vals.update(changes)
        return type(self)(**base_vals, implant_kind=kind)

    def to_plan(self, kind: Optional[str] = None) -> ImplantPlan:
        resolved_kind = self.implant_kind if kind is None else _validate_implant_kind(kind)
        return ImplantPlan(
            implant_kind=resolved_kind,
            diameter_mm=self.diameter_mm,
            length_mm=self.length_mm,
            platform_lps=self.platform_lps,
            axis_lps=self.axis_lps,
            graft_type=self.graft_type,
            catalog_ref=self.catalog_ref,
        )

    def summary_vi(self) -> str:
        p, a = self.platform_lps, self.axis_lps
        return (
            f"D{self.diameter_mm:.2f} x L{self.length_mm:.2f} mm; platform LPS "
            f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}); trục ({a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f})"
        )


def transform_between(base: EditPose, target: EditPose) -> np.ndarray:
    """Ma trận cứng 4x4 (LPS) đưa ``base`` về ``target`` (platform -> platform, trục -> trục)."""
    rot = rotation_between(base.axis_lps, target.axis_lps)
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = np.asarray(target.platform_lps) - rot @ np.asarray(base.platform_lps)
    assert_rigid(m, name="implant_edit")
    return m


def apply_transform(m_lps: np.ndarray, base: EditPose) -> EditPose:
    """Pose sau khi áp ma trận cứng ``m_lps`` (LPS) lên ``base``; D, L, catalog giữ nguyên."""
    m = np.asarray(m_lps, dtype=float)
    if m.shape != (4, 4) or not np.all(np.isfinite(m)):
        raise PlacementEditError("Ma trận biến đổi phải là 4x4 hữu hạn")
    try:
        assert_rigid(m, name="implant_edit")
    except FrameError as exc:
        raise PlacementEditError(f"Biến đổi không cứng: {exc}") from exc
    rot = m[:3, :3]
    plat = rot @ np.asarray(base.platform_lps) + m[:3, 3]
    axis = rot @ np.asarray(base.axis_lps)
    return base.replaced(platform_lps=tuple(float(x) for x in plat), axis_lps=tuple(float(x) for x in axis))


def estimated_view_pose(bundle: Any) -> EditPose:
    """Đặt mô hình xem thử tại tâm voxel của CBCT, dùng kích thước minh họa của ô nhập L8."""
    center_ijk = (np.asarray(bundle.volume_data.shape[::-1], dtype=float) - 1.0) / 2.0
    affine = np.asarray(bundle.volume_affine_lps, dtype=float)
    if center_ijk.shape != (3,) or np.any(center_ijk < 0) or affine.shape != (4, 4):
        raise PlacementEditError("Chưa xác định được tâm thể tích CBCT")
    center_lps = affine[:3, :3] @ center_ijk + affine[:3, 3]
    axis = (0.0, 0.0, -1.0 if bundle.pathway == "mandible" else 1.0)
    return EditPose(tuple(center_lps), axis, 4.0, 10.0)


def autoplan_preview_key(session: Any, editor: Optional[PlacementEditor]) -> Optional[tuple]:
    """Identify the exact demo preview that may receive a read-only suggestion."""
    from .real_sample import is_real_key

    bundle = session.demo_bundle
    if (editor is None or not editor.preview_only or not session.demo_mode or session.real_seed is not None
            or session.current_step != STEP_INDEX or not session.is_real_case()
            or not is_real_key(getattr(bundle, "case_key", None))
            or editor.gate is not session.gate or editor.ctx.pathway != bundle.pathway
            or editor.ctx.volume.data is not bundle.volume_data
            or not np.array_equal(editor.ctx.volume.affine, bundle.volume_affine_lps)
            or not editor.report_is_current or editor.edit_blocker() is not None):
        return None
    return (id(bundle), id(editor), editor.current_pose, id(bundle.volume_data),
            tuple((name, id(mask)) for name, mask in (bundle.masks or {}).items()))


def prepare_autoplan(session: Any, editor: PlacementEditor, *, cancelled=None) -> Callable[[], dict]:
    """Capture the immutable pose and array references on the UI thread, without Qt/MRML objects."""
    if autoplan_preview_key(session, editor) is None:
        raise PlacementEditError("Gợi ý chỉ dành cho vị trí xem thử hiện tại ở Bước 7, trước khi đặt L8.")
    bundle = session.demo_bundle
    vol = dataclasses.replace(editor.ctx.volume, affine=editor.ctx.volume.affine.copy())
    inputs = SimpleNamespace(pathway=bundle.pathway, volume_affine_lps=vol.affine, masks=dict(bundle.masks or {}))
    return partial(_preview_autoplan, inputs, vol, editor.current_pose, cancelled)


def preview_autoplan(session: Any, editor: PlacementEditor) -> dict:
    """Synchronous entry for PythonSlicer. The Qt panel schedules the same job on a worker."""
    return prepare_autoplan(session, editor)()


def _gap_md_bounds_mm(
    teeth: Any,
    origin: np.ndarray,
    basis: Tuple[np.ndarray, np.ndarray, np.ndarray],
    pose: EditPose,
    config: Any,
    vns_cfg: Any,
) -> Optional[Tuple[float, float]]:
    """Estimate SE(3)-invariant mesiodistal gap corridor ``(md_lo, md_hi)`` from segmented teeth."""
    pts = np.asarray(teeth, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 10 or not np.all(np.isfinite(pts)):
        return None
    bl, md, axis = basis
    rel = pts - origin
    t_bl = rel @ bl
    t_md = rel @ md
    t_ax = rel @ axis
    corridor = (
        (np.abs(t_bl) <= max(4.0, float(pose.diameter_mm) + 1.0))
        & (t_ax >= -6.0)
        & (t_ax <= float(pose.length_mm))
    )
    neg = t_md[corridor & (t_md < -0.5)]
    pos = t_md[corridor & (t_md > 0.5)]
    if not neg.size and not pos.size:
        return None
    cap = float(max(config.max_abs_offset_mm[2], vns_cfg.pos_large_mm) + config.max_abs_offset_mm[2])
    md_lo = min(0.0, float(neg.max()) + 0.1) if neg.size else -cap
    md_hi = max(0.0, float(pos.min()) - 0.1) if pos.size else cap
    return (max(-cap, md_lo), min(cap, md_hi))


def _preview_autoplan(bundle, vol: Volume, pose: EditPose, cancelled) -> dict:
    from ivn.plan_default import build_bsr_vns_config, build_refine_config, load_planning_presets
    from ivn.vns_refine import preview_pose_vns
    from .reg_step import load_registration_preset, teeth_target_from_bundle

    presets = load_planning_presets()
    config = build_refine_config(presets, bundle.pathway)
    vns_cfg = build_bsr_vns_config(presets)
    lower = bundle.pathway == "mandible"
    bone_key = "mandible" if lower else "maxilla_skull"
    if not bundle.masks or bone_key not in bundle.masks or (lower and "mandibular_canal" not in bundle.masks):
        raise PlacementEditError("Thiếu phân đoạn xương hoặc ống thần kinh.")
    bone = LabelMap(bundle.masks[bone_key], vol.affine)
    # Radial direction relative to this jaw, projected into the seed plane.
    # No FDI inference and no grey-value orientation.
    teeth, _, _ = teeth_target_from_bundle(bundle, load_registration_preset())
    axis = np.asarray(pose.axis_lps)
    origin = np.asarray(pose.platform_lps, dtype=float)
    radial = origin - teeth.mean(axis=0)
    bl = _unit(radial - axis * (radial @ axis))
    basis = (bl, np.cross(axis, bl), axis)
    md_bounds = _gap_md_bounds_mm(teeth, origin, basis, pose, config, vns_cfg)
    structures = {}
    for key, name in (("mandibular_canal", "canal"), ("maxillary_sinus", "sinus"), ("adjacent_roots", "root")):
        if key not in bundle.masks or (name == "canal" and not lower) or (name == "sinus" and lower):
            continue
        structures[name] = BatchClearanceEvaluator(
            LabelMap(bundle.masks[key], vol.affine), vol, ((0, 0, 0), vol.data.shape[::-1]), structure_name=key)
    depths = _sampling_depths(pose.length_mm, _DEPTH_STEP_MM)

    def measure(platform, direction):
        if cancelled is not None and cancelled.is_set():
            raise CancelledError()
        implant = Implant(tuple(platform), tuple(platform + direction * pose.length_mm), pose.diameter_mm)
        try:
            rows = bone_wall_profile(bone, vol, implant, bl, depths,
                                     step_mm=_WIDTH_STEP_MM, max_half_mm=_WIDTH_MAX_HALF_MM)
            if not rows or any(row["min_wall_mm"] is None for row in rows):
                return {}
            if not _implant_inside_volume_fov(vol, implant):
                return {}
            points = implant_surface_points(implant, step_mm=_SURFACE_STEP_MM)
            ijk = vol.lps_to_index(points)
            if not np.all((ijk >= 0) & (ijk <= np.array(vol.data.shape[::-1]) - 1)):
                return {}
            metrics = {"min_bone_wall_mm": min(row["min_wall_mm"] for row in rows),
                       "min_ridge_width_mm": min(row["buccal_bone_mm"] + row["lingual_bone_mm"] for row in rows)}
            for name, evaluator in structures.items():
                # Only the raw K7 lower bound. No effective or certified measurement.
                measured = evaluator.measure(implant, error_budget_mm=0., surface_pts=points,
                                             ijk_pts=ijk, surface_step_mm=_SURFACE_STEP_MM)
                metrics[f"collision_{name}"] = measured["collision"]
                metrics[f"clearance_{name}_mm"] = measured["value_mm"]
            return metrics
        except GeometryError:
            return {}

    return preview_pose_vns(pose.platform_lps, basis, measure, config, vns_cfg, md_bounds_mm=md_bounds)


# ---------------------------------------------------------------------------
# Bối cảnh + báo cáo an toàn
# ---------------------------------------------------------------------------

LABELS_VI: Dict[str, str] = {
    "clearance_canal_mm": "Khoảng cách tới ống thần kinh",
    "clearance_canal_effective_mm": "Khoảng cách tới ống thần kinh (sau sai số)",
    "collision_canal": "Va chạm ống thần kinh",
    "clearance_root_mm": "Khoảng cách tới chân răng kề",
    "clearance_root_effective_mm": "Khoảng cách tới chân răng kề (sau sai số)",
    "collision_root": "Va chạm chân răng kề",
    "clearance_sinus_mm": "Khoảng cách tới đáy xoang",
    "clearance_sinus_effective_mm": "Khoảng cách tới đáy xoang (sau sai số)",
    "collision_sinus": "Chạm/thủng đáy xoang",
    "residual_bone_height_mm": "Chiều cao xương còn lại (RBH chứng nhận)",
    "sinus_lift_mm": "Mức nâng xoang (cận trên)",
    "min_bone_wall_mm": "Thành xương tối thiểu (thủng vỏ xương nếu âm)",
    "min_bone_wall_effective_mm": "Thành xương tối thiểu (sau sai số)",
    "buccal_wall_mm": "Thành xương phía ngoài",
    "lingual_wall_mm": "Thành xương phía trong",
    "bone_containment_ratio": "Tỷ lệ bề mặt implant nằm trong xương",
    "min_ridge_width_mm": "Bề rộng sống hàm tối thiểu",
    "max_width_deficit_mm": "Thiếu hụt bề rộng tối đa",
    "in_catalog": "Kích thước thuộc catalog",
}
_UNIT = {"collision_canal": "", "collision_root": "", "collision_sinus": "", "in_catalog": "", "bone_containment_ratio": ""}


@dataclass(frozen=True)
class CheckRow:
    """Một dòng kết quả kiểm tra an toàn."""

    key: str
    label_vi: str
    value: Any
    status: str
    threshold_vi: str
    reason_vi: str
    gating: bool

    def line_vi(self) -> str:
        val = "không tính được" if self.value is None else _fmt_value(self.key, self.value)
        parts = [f"[{_STATUS_VI[self.status]}] {self.label_vi}: {val}"]
        if self.threshold_vi:
            parts.append(f"(ngưỡng config: {self.threshold_vi})")
        if self.reason_vi:
            parts.append(f"— {self.reason_vi}")
        if not self.gating:
            parts.append("[chỉ tham khảo]")
        return " ".join(parts)


def _fmt_value(key: str, value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "CÓ" if value else "không"
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            return "không tính được"
        return f"{f:.3f}" if key == "bone_containment_ratio" else f"{f:.2f} mm"
    return str(value)


@dataclass(frozen=True)
class SafetyReport:
    """Kết quả kiểm tra an toàn cho một pose: từng dòng + kết luận (fail closed)."""

    rows: Tuple[CheckRow, ...]
    verdict: str
    metrics: Dict[str, Any]
    reasons: Dict[str, str]

    @property
    def verdict_vi(self) -> str:
        return _STATUS_VI[self.verdict]

    def lines_vi(self) -> List[str]:
        return [f"KẾT LUẬN: {self.verdict_vi}"] + [r.line_vi() for r in self.rows]

    def row(self, key: str) -> Optional[CheckRow]:
        return next((r for r in self.rows if r.key == key), None)


@dataclass
class EditContext:
    """Dữ liệu cố định của ca để đo lại: volume, mask, ràng buộc + tham số đo từ config đã duyệt."""

    volume: Volume
    masks: Dict[str, LabelMap]
    graft_bone: Optional[LabelMap]
    constraints: Tuple[Any, ...]
    pathway: str
    error_budget_mm: Optional[float]
    min_wall_mm: Optional[float]
    bl_dir_lps: Optional[Tuple[float, float, float]]
    catalog: Tuple[Any, ...] = ()
    notes: List[str] = field(default_factory=list)
    # P1-1: ống thần kinh bác sĩ vẽ/sửa ở Bước 3 (``ivn.canal.CanalPath``, CBCT_LPS mm). ``None`` = chưa vẽ tay
    # (dùng mask AI như cũ). ``clinician_canal_error``: có điểm nhưng ống chưa hợp lệ -> số đo ống UNKNOWN.
    clinician_canal: Any = None
    clinician_canal_error: Optional[str] = None
    bl_dir_error: Optional[str] = None
    # Wave20: nguồn xoang bác sĩ chạy ở Bước 3 đọc lỗi -> số đo xoang bắt buộc UNKNOWN (chặn duyệt).
    clinician_sinus_error: Optional[str] = None
    # Wave20 R2: mask xoang bác sĩ chạy đang gắn (None = chưa gắn) + mask AI gốc của ca để khôi phục khi
    # nguồn Bước 3 bị gỡ/lỗi (bất biến: khi ``clinician_sinus`` khác None, ``ai_sinus_mask`` là mask AI gốc).
    clinician_sinus: Optional[LabelMap] = None
    ai_sinus_mask: Optional[LabelMap] = None

    @classmethod
    def from_bundle(cls, bundle: Any, catalog: Sequence[Any] = (), approved: Any = None,
                    *, preview_only: bool = False) -> "EditContext":
        """Dựng từ ``DemoCaseBundle``; tham số đo lấy từ ``bundle.measurement_params`` (config đã duyệt)."""
        if getattr(bundle, "is_real", False):
            return cls._from_real_bundle(bundle, catalog, approved, preview_only=preview_only)
        affine = np.asarray(bundle.volume_affine_lps, dtype=float)
        data = np.asarray(bundle.volume_data, dtype=np.float32)
        spacing = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))
        vol = Volume(data=data, affine=affine, spacing=spacing, series_uid="ivn-edit-bundle", provenance={})
        masks: Dict[str, LabelMap] = {}
        for key, mask in bundle.masks.items():
            masks[key] = LabelMap(np.asarray(mask.data, dtype=bool), np.asarray(mask.affine_ijk_to_lps, dtype=float))
        graft = masks.pop("planned_graft", None)
        graft_bone = None
        if graft is not None and "bone" in masks:
            graft_bone = LabelMap(masks["bone"].data | graft.data, masks["bone"].affine)
        params = dict(getattr(bundle, "measurement_params", {}) or {})
        bl = params.get("bl_dir_lps")
        bl_parsed = _parse_valid_bl_dir_lps(bl)
        bl_err = "hướng má-lưỡi (bl_dir_lps) không hợp lệ hoặc suy biến" if (bl is not None and bl_parsed is None) else None
        ctx = cls(
            volume=vol,
            masks=masks,
            graft_bone=graft_bone,
            constraints=tuple(bundle.decision_config.constraints),
            pathway=str(bundle.pathway),
            error_budget_mm=_opt_float(params.get("error_budget_mm")),
            min_wall_mm=_opt_float(params.get("min_wall_mm")),
            bl_dir_lps=bl_parsed,
            catalog=tuple(catalog),
            bl_dir_error=bl_err,
        )
        for name, val in (("error_budget_mm", ctx.error_budget_mm), ("min_wall_mm", ctx.min_wall_mm), ("bl_dir_lps", ctx.bl_dir_lps)):
            if val is None:
                ctx.notes.append(f"thiếu tham số đo {name} trong config của ca -> các số đo phụ thuộc báo UNKNOWN")
        return ctx

    @classmethod
    def _from_real_bundle(cls, bundle: Any, catalog: Sequence[Any] = (), approved: Any = None,
                         *, preview_only: bool = False) -> "EditContext":
        """Ca THẬT: mask AI nháp; error_budget_mm / min_wall_mm / ràng buộc CHỈ lấy từ giá trị bác sĩ đã duyệt
        (``approved`` = ``real_unlock.ApprovedValues``). Thiếu thì giữ None/() -> số an toàn UNKNOWN, không đoán."""
        if not preview_only and not getattr(bundle, "masks", None):
            raise PlacementEditError("Ca thật chưa có phân đoạn (chạy scripts/run_real_segmentation.py)")
        affine = np.array(bundle.volume_affine_lps, dtype=float, copy=True)
        spacing = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))
        vol = Volume(data=np.asarray(bundle.volume_data, dtype=None if preview_only else np.float32),
                     affine=affine, spacing=spacing,
                     series_uid="ivn-edit-real", provenance={})
        if preview_only:
            return cls(vol, {}, None, (), str(bundle.pathway), None, None, None)
        bone_key = "mandible" if bundle.pathway == "mandible" else "maxilla_skull"
        masks: Dict[str, LabelMap] = {}
        for src, dst in (
            (bone_key, "bone"),
            ("mandibular_canal", "mandibular_canal"),
            ("adjacent_roots", "adjacent_roots"),
            ("maxillary_sinus", "maxillary_sinus"),
        ):
            raw = bundle.masks.get(src)
            if raw is None:
                continue
            arr = np.asarray(getattr(raw, "data", raw), dtype=bool)
            if arr.any():
                m_aff = getattr(raw, "affine_ijk_to_lps", getattr(raw, "affine", affine))
                masks[dst] = LabelMap(arr, np.asarray(m_aff, dtype=float))
        bl_raw = (getattr(bundle, "measurement_params", None) or {}).get("bl_dir_lps")
        if bl_raw is None:
            bl_raw = (getattr(bundle, "meta", None) or {}).get("bl_dir_lps")
        bl_dir: Optional[Tuple[float, float, float]] = _parse_valid_bl_dir_lps(bl_raw)
        bl_err: Optional[str] = (
            "hướng má-lưỡi (bl_dir_lps) không hợp lệ hoặc suy biến"
            if (bl_raw is not None and bl_dir is None)
            else None
        )
        budget = wall = None
        constraints: Tuple[Any, ...] = ()
        if approved is not None:
            from .real_unlock import constraints_from_approved

            budget = approved.get("measurement.error_budget_mm")
            wall = approved.get("measurement.min_wall_mm")
            constraints = constraints_from_approved(approved, str(bundle.pathway))
        ctx = cls(volume=vol, masks=masks, graft_bone=None, constraints=constraints, pathway=str(bundle.pathway),
                  error_budget_mm=budget, min_wall_mm=wall, bl_dir_lps=bl_dir, catalog=tuple(catalog),
                  bl_dir_error=bl_err)
        if bl_err is not None:
            ctx.notes.append(f"ca thật: {bl_err} -> số đo thành xương/sống hàm UNKNOWN")
        if budget is None or wall is None:
            ctx.notes.append("ca thật: error_budget_mm/min_wall_mm chưa được bác sĩ duyệt -> số an toàn UNKNOWN")
        if not constraints:
            ctx.notes.append("ca thật: chưa có ràng buộc đã duyệt -> kết luận UNKNOWN (không PASS)")
        return ctx

    def catalog_ref_for(self, diameter_mm: float, length_mm: float) -> Optional[str]:
        for item in self.catalog:
            if abs(float(item.diameter_mm) - diameter_mm) < 1e-6 and abs(float(item.length_mm) - length_mm) < 1e-6:
                return str(item.ref)
        return None

    def kind_for(self, catalog_ref: Optional[str], *, default: str = "custom") -> str:
        for item in self.catalog:
            if catalog_ref is not None and item.ref == catalog_ref:
                return str(item.kind)
        return default


def _contains_bool_like(value: Any, _depth: int = 0) -> bool:
    if _depth > 8:
        return True
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, memoryview):
        if value.format == "?":
            return True
        try:
            arr_mv = np.asarray(value)
        except Exception:  # noqa: BLE001
            return True
        return bool(arr_mv.dtype == np.dtype(bool) or (
            arr_mv.dtype == np.dtype(object) and any(isinstance(x, (bool, np.bool_)) for x in arr_mv.flat)
        ))
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool):
            return True
        if value.dtype == np.dtype(object):
            return any(isinstance(x, (bool, np.bool_)) for x in value.flat)
        return False
    if hasattr(value, "__array__") or hasattr(value, "__array_interface__"):
        try:
            arr_custom = np.asarray(value)
        except Exception:  # noqa: BLE001
            return True
        if arr_custom.dtype == np.dtype(bool):
            return True
        if arr_custom.dtype == np.dtype(object) and any(isinstance(x, (bool, np.bool_)) for x in arr_custom.flat):
            return True
    if isinstance(value, (str, bytes, bytearray)):
        return False
    if isinstance(value, Sequence):
        return any(_contains_bool_like(item, _depth + 1) for item in value)
    return False


def _parse_valid_bl_dir_lps(bl_raw: Any) -> Optional[Tuple[float, float, float]]:
    """Validate and unit-normalize ``bl_dir_lps``; reject bools, overflows, NaN/Inf, zero, and 1e200 norms."""
    if bl_raw is None or isinstance(bl_raw, (str, bytes, bytearray)) or np.ma.isMaskedArray(bl_raw):
        return None
    try:
        if _contains_bool_like(bl_raw):
            return None
        if not isinstance(bl_raw, np.ndarray):
            obj_arr = np.asarray(bl_raw, dtype=object)
            if obj_arr.shape != (3,) or any(
                isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))
                for x in obj_arr.flat
            ):
                return None
        raw_arr = np.asarray(bl_raw)
        if raw_arr.shape != (3,) or raw_arr.dtype == np.dtype(bool) or raw_arr.dtype.kind not in "iuf":
            return None
        vec = np.asarray(raw_arr, dtype=np.float64)
        if vec.shape != (3,) or not np.all(np.isfinite(vec)):
            return None
        norm = float(np.linalg.norm(vec))
        if not math.isfinite(norm) or norm <= 1e-9:
            return None
        unit_bl = vec / norm
        if not np.all(np.isfinite(unit_bl)):
            return None
        return (float(unit_bl[0]), float(unit_bl[1]), float(unit_bl[2]))
    except (TypeError, ValueError, OverflowError, NotImplementedError):
        return None


def _usable_bl_dir_for_axis(
    bl_dir_lps: Any,
    axis_lps: Sequence[float],
) -> Tuple[Optional[Tuple[float, float, float]], Optional[str]]:
    """Return ``(unit_bl_dir, None)`` if valid and non-parallel to ``axis_lps``, else ``(None, reason_vi)``."""
    if bl_dir_lps is None:
        return None, None
    bl_vec = _parse_valid_bl_dir_lps(bl_dir_lps)
    if bl_vec is None:
        return None, "hướng má-lưỡi (bl_dir_lps) không hợp lệ hoặc suy biến"
    axis_arr = _unit(axis_lps)
    bl_arr = np.asarray(bl_vec, dtype=np.float64)
    bl_perp = bl_arr - float(np.dot(bl_arr, axis_arr)) * axis_arr
    bl_perp_norm = float(np.linalg.norm(bl_perp))
    if not math.isfinite(bl_perp_norm) or bl_perp_norm <= 1e-9:
        return None, "hướng má-lưỡi (bl_dir_lps) song song với trục implant"
    return bl_vec, None


def _opt_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _sampling_depths(length_mm: float, step_mm: float) -> List[float]:
    n = int(math.floor(length_mm / step_mm))
    depths = [i * step_mm for i in range(n + 1) if i * step_mm < length_mm - 1e-9]
    depths.append(float(length_mm))
    return depths


def _perp_dummy(axis: Sequence[float]) -> Tuple[float, float, float]:
    u, _ = perpendicular_basis(axis)
    return (float(u[0]), float(u[1]), float(u[2]))


def _implant_inside_volume_fov(vol: Volume, imp: Implant, *, tol_ijk: float = 1e-9) -> bool:
    """Exact SE(3)-invariant analytic cylinder-in-voxel-center-box FOV containment check."""
    aff = np.asarray(vol.affine, dtype=np.float64)
    if aff.shape != (4, 4) or not np.all(np.isfinite(aff)):
        return False
    try:
        inv_linear = np.linalg.inv(aff[:3, :3])
    except np.linalg.LinAlgError:
        return False
    if not np.all(np.isfinite(inv_linear)):
        return False
    origin = aff[:3, 3]
    p0 = np.asarray(imp.entry_lps, dtype=np.float64)
    p1 = np.asarray(imp.apex_lps, dtype=np.float64)
    axis = np.asarray(imp.axis, dtype=np.float64)
    radius = 0.5 * float(imp.diameter_mm)
    center_ijk = inv_linear @ (0.5 * (p0 + p1) - origin)
    half_axis_ijk = inv_linear @ (0.5 * (p1 - p0))
    nk, nj, ni = vol.data.shape
    hi = (float(ni - 1), float(nj - 1), float(nk - 1))
    for d in range(3):
        m_d = inv_linear[d]
        m_perp = m_d - float(np.dot(m_d, axis)) * axis
        rho_d = radius * float(np.linalg.norm(m_perp))
        ext = abs(float(half_axis_ijk[d])) + rho_d
        lo_d = float(center_ijk[d]) - ext
        hi_d = float(center_ijk[d]) + ext
        if not (math.isfinite(lo_d) and math.isfinite(hi_d)):
            return False
        if lo_d < -tol_ijk or hi_d > hi[d] + tol_ijk:
            return False
    return True


def _walls_and_containment(
    ctx: EditContext, pose: EditPose, metrics: Dict[str, Any], reasons: Dict[str, str]
) -> None:
    """Thành xương + tỷ lệ chứa trong xương: cùng công thức/hàm với ``ivn.planner`` (bone_wall_profile...)."""
    keys = ("buccal_wall_mm", "lingual_wall_mm", "min_bone_wall_mm", "min_bone_wall_effective_mm", "bone_containment_ratio")
    for k in keys:
        metrics[k] = None
    imp = Implant(entry_lps=pose.platform_lps, apex_lps=pose.apex_lps, diameter_mm=pose.diameter_mm, catalog_ref=pose.catalog_ref)
    vol = ctx.volume
    if not _implant_inside_volume_fov(vol, imp):
        for k in keys:
            reasons[k] = "implant nằm (một phần) ngoài phạm vi ảnh CBCT"
        return
    bone = ctx.graft_bone if (pose.graft_type != "none" and ctx.graft_bone is not None) else ctx.masks.get("bone")
    if bone is None or not bool(bone.data.any()):
        for k in keys:
            reasons[k] = "thiếu mask xương"
        return
    try:
        surf = implant_surface_points(imp, step_mm=_SURFACE_STEP_MM)
        ijk = vol.lps_to_index(surf)
    except (GeometryError, ValueError) as exc:
        for k in keys:
            reasons[k] = "không dựng được bề mặt implant: %s" % exc
        return
    nk, nj, ni = vol.data.shape
    shape_ijk = np.array([ni, nj, nk], dtype=float)
    if not bool(np.all(ijk >= -1e-9) and np.all(ijk <= shape_ijk - 1.0 + 1e-9)):
        for k in keys:
            reasons[k] = "implant nằm (một phần) ngoài phạm vi ảnh CBCT"
        return
    ijk = np.clip(ijk, 0.0, shape_ijk - 1.0)
    try:
        metrics["bone_containment_ratio"] = float(surface_containment_ratio(bone, vol, imp, ijk_pts=ijk))
    except GeometryError as exc:
        reasons["bone_containment_ratio"] = str(exc)
    usable_bl, bl_err = _usable_bl_dir_for_axis(ctx.bl_dir_lps, pose.axis_lps)
    eff_bl_err = getattr(ctx, "bl_dir_error", None) or bl_err
    if eff_bl_err is not None or usable_bl is None or ctx.error_budget_mm is None:
        why_wall = eff_bl_err or "thiếu hướng má-lưỡi hoặc sai số đo trong config của ca"
        for k in keys[:4]:
            reasons[k] = why_wall
        return
    depths = _sampling_depths(imp.length_mm, _DEPTH_STEP_MM)
    try:
        rows = bone_wall_profile(bone, vol, imp, usable_bl, depths, step_mm=_WIDTH_STEP_MM, max_half_mm=_WIDTH_MAX_HALF_MM)
        if not rows or any(
            r.get("axis_in_bone") is False
            or r["buccal_bone_mm"] is None
            or r["lingual_bone_mm"] is None
            or r["buccal_wall_mm"] is None
            or r["lingual_wall_mm"] is None
            or r["min_wall_mm"] is None
            for r in rows
        ):
            raise GeometryError("trục implant ra ngoài xương hoặc thiếu thành xương ở một độ sâu")
        prof = width_profile(bone, vol, imp, usable_bl, depths, step_mm=_WIDTH_STEP_MM, max_half_mm=_WIDTH_MAX_HALF_MM)
        if any(r["width_mm"] is None or r.get("axis_in_bone") is False for r in prof):
            raise GeometryError("không đo được bề rộng xương ở một độ sâu")
    except GeometryError as exc:
        for k in keys[:4]:
            reasons[k] = "không đo được thành xương: %s" % exc
        return
    radius = 0.5 * pose.diameter_mm
    buccal = float(min(float(r["buccal_bone_mm"]) for r in rows) - radius)
    lingual = float(min(float(r["lingual_bone_mm"]) for r in rows) - radius)
    wall = float(min(buccal, lingual))
    metrics["buccal_wall_mm"] = buccal
    metrics["lingual_wall_mm"] = lingual
    metrics["min_bone_wall_mm"] = wall
    metrics["min_bone_wall_effective_mm"] = float(wall - ctx.error_budget_mm)


_RIDGE_BL_KEYS = ("min_ridge_width_mm", "max_width_deficit_mm")
_SINUS_LIFT_GRAFT_TYPES = ("sinus_lift_crestal", "sinus_lift_lateral")


def measure_pose(ctx: EditContext, pose: EditPose) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Đo mọi metric an toàn cho ``pose``. Giá trị ``None`` = không tính được (lý do ở dict thứ hai)."""
    metrics: Dict[str, Any] = {}
    reasons: Dict[str, str] = {}
    plan = pose.to_plan(ctx.kind_for(pose.catalog_ref, default=pose.implant_kind))
    usable_bl, bl_err = _usable_bl_dir_for_axis(ctx.bl_dir_lps, pose.axis_lps)
    eff_bl_err = getattr(ctx, "bl_dir_error", None) or bl_err

    names: List[str] = ["in_catalog"]
    ai_canal = "mandibular_canal" in ctx.masks
    clinician_canal = ctx.clinician_canal is not None or ctx.clinician_canal_error is not None
    if ai_canal or clinician_canal:
        names += list(_CANAL_KEYS)
    if "adjacent_roots" in ctx.masks:
        names += ["clearance_root_mm", "clearance_root_effective_mm", "collision_root"]
    if ctx.pathway == "maxilla" or "maxillary_sinus" in ctx.masks:
        names += ["clearance_sinus_mm", "clearance_sinus_effective_mm", "collision_sinus", "residual_bone_height_mm", "sinus_lift_mm"]
    if (ctx.bl_dir_lps is not None or eff_bl_err is not None) and ctx.min_wall_mm is not None:
        names += list(_RIDGE_BL_KEYS)

    if ctx.error_budget_mm is None or ctx.min_wall_mm is None:
        for n in names:
            metrics[n] = True if n == "in_catalog" and pose.catalog_ref else (False if n == "in_catalog" else None)
            if metrics[n] is None:
                reasons[n] = "thiếu error_budget_mm/min_wall_mm trong config của ca"
    else:
        use_ridge_bl = usable_bl is not None and eff_bl_err is None
        bl = usable_bl if use_ridge_bl else _perp_dummy(pose.axis_lps)
        cand_masks = dict(ctx.masks)
        if (
            pose.graft_type in _SINUS_LIFT_GRAFT_TYPES
            and ctx.graft_bone is not None
            and "maxillary_sinus" in cand_masks
        ):
            sinus_lm = cand_masks["maxillary_sinus"]
            if sinus_lm.data.shape == ctx.graft_bone.data.shape and np.allclose(
                sinus_lm.affine, ctx.graft_bone.affine, atol=1e-4, rtol=0.0
            ):
                cand_masks["maxillary_sinus"] = LabelMap(
                    sinus_lm.data & ~ctx.graft_bone.data,
                    sinus_lm.affine,
                )
        try:
            acfg = AdapterMeasurementConfig(
                error_budget_mm=ctx.error_budget_mm,
                min_wall_mm=ctx.min_wall_mm,
                bl_dir_lps=bl,
                depths_mm=tuple(_sampling_depths(pose.length_mm, _DEPTH_STEP_MM)),
            )
            cand_metric_names = tuple(
                n for n in names
                if (ai_canal or n not in _CANAL_KEYS) and (use_ridge_bl or n not in _RIDGE_BL_KEYS)
            )
            cand = build_candidate(
                "ivn-edit",
                plan,
                ctx.volume,
                cand_masks,
                metric_names=cand_metric_names,
                config=acfg,
                site_fdi=None,
            )
            metrics.update(cand.metrics)
            if not use_ridge_bl:
                for rk in _RIDGE_BL_KEYS:
                    if rk in names:
                        metrics[rk] = None
                        reasons[rk] = eff_bl_err or "thiếu hướng má-lưỡi trong config của ca"
            for n in names:
                if metrics.get(n) is None and n not in reasons:
                    reasons[n] = "không đo được (implant ngoài ảnh, mask thiếu/rỗng hoặc không chứng nhận được)"
        except (AdapterError, GeometryError, DecisionError, ValueError) as exc:
            for n in names:
                metrics[n] = False if n == "in_catalog" and not pose.catalog_ref else (True if n == "in_catalog" else None)
                if metrics[n] is None:
                    reasons[n] = "lỗi đo: %s" % exc

    if clinician_canal:
        _apply_clinician_canal(ctx, plan, metrics, reasons, ai_canal=ai_canal)
    sinus_err = getattr(ctx, "clinician_sinus_error", None)
    if sinus_err is not None:
        # Wave20 R2 (P3): phân đoạn xoang Bước 3 lỗi -> KHÔNG hiển thị số đo xoang AI cũ; UNKNOWN + lý do.
        why = sinus_err if isinstance(sinus_err, str) and sinus_err.strip() else "phân đoạn xoang bác sĩ chạy chưa hợp lệ"
        for key in _SINUS_KEYS:
            if key in metrics:
                metrics[key] = None
                reasons[key] = why
    _walls_and_containment(ctx, pose, metrics, reasons)
    return metrics, reasons


_SINUS_KEYS = (
    "clearance_sinus_mm",
    "clearance_sinus_effective_mm",
    "collision_sinus",
    "residual_bone_height_mm",
    "sinus_lift_mm",
)


_CANAL_KEYS = ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal")


def _apply_clinician_canal(
    ctx: EditContext, plan: ImplantPlan, metrics: Dict[str, Any], reasons: Dict[str, str], *, ai_canal: bool
) -> None:
    """P1-1: đưa ống bác sĩ vẽ vào số đo an toàn Bước 7, bảo thủ theo ``safety_link`` (K10).

    Cùng hàm đo với nhãn Bước 3 (``CanalDraft.implant_gap_mm``): cận dưới thân implant ↔ ống. Có cả mask AI
    và ống bác sĩ -> lấy ``min`` (va chạm = OR); nguồn đã cấp mà không đo được -> ``None`` (UNKNOWN),
    không bao giờ lấy số của nguồn còn lại để báo PASS.
    """

    def unknown(why: str) -> None:
        for key in _CANAL_KEYS:
            metrics[key] = None
            reasons[key] = why

    if ctx.clinician_canal is None or ctx.clinician_canal_error is not None:
        unknown("ống thần kinh bác sĩ vẽ ở Bước 3 chưa hợp lệ: %s"
                % (ctx.clinician_canal_error or "thiếu đường ống"))
        return
    if ctx.error_budget_mm is None or ctx.min_wall_mm is None:
        unknown("thiếu error_budget_mm/min_wall_mm trong config của ca")
        return
    from ivn import safety_link

    paths = ctx.clinician_canal if isinstance(ctx.clinician_canal, tuple) else (ctx.clinician_canal,)
    if not paths:
        unknown("Thiếu đường ống.")
        return
    measurements = []
    for path in paths:
        try:
            config = safety_link.SafetyLinkConfig(canal=safety_link.CanalSafetyConfig(path))
            result = safety_link.measure_safety(plan, config, error_budget_mm=ctx.error_budget_mm)
        except (safety_link.SafetyLinkError, GeometryError, DecisionError, ValueError) as exc:
            unknown("không đo được khoảng cách tới ống bác sĩ vẽ: %s" % exc)
            return
        gap = result.metrics.get("clearance_canal_path_mm")
        eff = result.metrics.get("clearance_canal_path_effective_mm")
        collides = result.metrics.get("collision_canal_path")
        if gap is None or eff is None or collides is None or not (math.isfinite(gap) and math.isfinite(eff)):
            unknown("không đo được khoảng cách tới ống bác sĩ vẽ: %s"
                    % result.reasons.get("clearance_canal_path_mm", "thiếu số đo"))
            return
        measurements.append((float(gap), float(eff), bool(collides)))
    gaps, effective, collisions = zip(*measurements)
    gap, eff, collides = min(gaps), min(effective), any(collisions)
    if ai_canal:
        ai = [metrics.get(key) for key in _CANAL_KEYS]
        if any(value is None for value in ai):
            return  # mask AI đã cấp nhưng không đo được: giữ UNKNOWN + lý do của mask
        gap, eff = min(gap, float(ai[0])), min(eff, float(ai[1]))
        collides = collides or bool(ai[2])
    metrics.update(clearance_canal_mm=gap, clearance_canal_effective_mm=eff, collision_canal=collides)
    for key in _CANAL_KEYS:
        reasons.pop(key, None)


def _read_clinician_canal(session: Any) -> Tuple[Any, Optional[str], bool]:
    """(CanalPath|None, error_str|None, is_fault).

    ``is_fault=True`` chỉ khi đọc/đồng bộ nguồn ống ném ngoại lệ hoặc panel giữ lỗi đồng bộ chưa
    khắc phục (khác với lỗi hình học đã đọc được như < 2 điểm / ngoài FOV).
    """
    from ivn.canal import CanalPath

    inputs = getattr(session, "real_inputs", None)
    provider = inputs.get(CLINICIAN_CANAL_INPUT) if isinstance(inputs, dict) else None
    if provider is None:
        return None, None, False
    try:
        value = provider()
    except Exception as exc:  # noqa: BLE001 - panel lỗi = không biết ống, không dùng mask AI để PASS
        return None, "không đọc được ống bác sĩ vẽ (%s)" % type(exc).__name__, True
    owner = getattr(provider, "__self__", None)
    if owner is not None:
        sync_err = getattr(owner, "_sync_error", None)
        if sync_err:
            return None, str(sync_err), True
        startup_err = getattr(owner, "_startup_error", None)
        if startup_err:
            same_bundle = (not hasattr(owner, "_bundle")) or (
                getattr(owner, "_bundle", None) is getattr(session, "demo_bundle", None)
            )
            eligible = (not callable(getattr(owner, "_eligible", None))) or bool(owner._eligible())
            if same_bundle and eligible:
                return None, "không khởi tạo được trình vẽ ống thần kinh: %s" % startup_err, True
    if value is None:
        return None, None, False
    if isinstance(value, CanalPath) or (
        isinstance(value, tuple) and 1 <= len(value) <= 19 and all(isinstance(p, CanalPath) for p in value)
    ):
        return value, None, False
    return None, str(value) or "ống bác sĩ vẽ chưa hợp lệ", False


def clinician_canal_for(session: Any) -> Tuple[Any, Optional[str]]:
    """(CanalPath, None) | (None, lý do ống tay chưa hợp lệ) | (None, None) khi chưa vẽ tay.

    Panel Bước 3 đăng ký ``session.real_inputs[CLINICIAN_CANAL_INPUT]``; đọc lỗi -> fail closed (UNKNOWN).
    """
    path, error, _fault = _read_clinician_canal(session)
    return path, error


def sync_clinician_canal_checked(session: Any) -> Tuple[bool, Optional[str]]:
    """Đồng bộ ống Bước 3 vào editor Bước 7; trả ``(updated, fault_error)`` (fail-closed khi đọc lỗi)."""
    editor = getattr(session, "plan_edit", None)
    before = getattr(editor, "canal_version", None) if editor is not None else None
    path, error, is_fault = _read_clinician_canal(session)
    if editor is None or getattr(editor, "preview_only", True) or not hasattr(editor, "set_clinician_canal"):
        return False, (error if is_fault else None)
    updated = editor.set_clinician_canal(path, error)
    changed = bool(updated or (before is not None and getattr(editor, "canal_version", None) != before))
    return changed, (error if is_fault else None)


def sync_clinician_canal(session: Any) -> bool:
    """Đồng bộ ống Bước 3 vào editor Bước 7 đang mở; True nếu đã đo lại."""
    updated, _fault = sync_clinician_canal_checked(session)
    return updated


def _read_clinician_sinus(session: Any) -> Tuple[Optional[LabelMap], Optional[str], bool]:
    """(LabelMap|None, error|None, is_fault). ``is_fault=True`` chỉ khi provider ném ngoại lệ
    (vd. hạt giống xoang đã đổi sau khi phân đoạn) — giống ``_read_clinician_canal``."""
    inputs = getattr(session, "real_inputs", None)
    provider = inputs.get(CLINICIAN_SINUS_INPUT) if isinstance(inputs, dict) else None
    if provider is None:
        return None, None, False
    try:
        value = provider()
    except Exception as exc:  # noqa: BLE001 - panel lỗi = không biết xoang, không để PASS
        return None, "không đọc được phân đoạn xoang bác sĩ chạy (%s)" % type(exc).__name__, True
    if value is None:
        return None, None, False
    try:
        data = np.array(getattr(value, "data"), dtype=bool, copy=True)
        affine = np.array(getattr(value, "affine"), dtype=float, copy=True)
        lm = LabelMap(data, affine)
    except (AttributeError, GeometryError, TypeError, ValueError):
        return None, "phân đoạn xoang bác sĩ chạy không hợp lệ", False
    if not bool(lm.data.any()):
        return None, "phân đoạn xoang bác sĩ chạy rỗng", False
    return lm, None, False


def clinician_sinus_for(session: Any) -> Tuple[Optional[LabelMap], Optional[str]]:
    """(LabelMap, None) | (None, lý do) | (None, None) khi Bước 3 chưa có phân đoạn xoang bác sĩ chạy.

    Panel xoang Bước 3 đăng ký ``session.real_inputs[CLINICIAN_SINUS_INPUT]`` (callable trả ``LabelMap``
    khoang khí xoang hoặc ``None``). Trả bản sao mới (không chia sẻ mảng với panel/bundle). Đọc lỗi, mask
    rỗng hoặc sai cấu trúc -> lỗi (fail closed: số đo xoang bắt buộc UNKNOWN, chặn duyệt).
    """
    mask, error, _fault = _read_clinician_sinus(session)
    return mask, error


def _same_sinus_mask(a: Optional[LabelMap], b: Optional[LabelMap]) -> bool:
    """Cùng nguồn xoang theo NỘI DUNG (provider trả bản sao mới mỗi lần đọc)."""
    if a is None or b is None:
        return a is b
    if a is b:
        return True
    return (
        a.data.shape == b.data.shape
        and bool(np.array_equal(a.affine, b.affine))
        and bool(np.array_equal(a.data, b.data))
    )


def sync_clinician_sinus_checked(session: Any) -> Tuple[bool, Optional[str]]:
    """Wave20 R2: đồng bộ phân đoạn xoang Bước 3 vào editor Bước 7 đang mở; ``(updated, fault_error)``.

    Mirror ``sync_clinician_canal_checked``: nguồn đổi/lỗi -> báo cáo đệm của editor hết hiệu lực ngay.
    """
    editor = getattr(session, "plan_edit", None)
    before = getattr(editor, "sinus_version", None) if editor is not None else None
    mask, error, is_fault = _read_clinician_sinus(session)
    if editor is None or getattr(editor, "preview_only", True) or not hasattr(editor, "set_clinician_sinus"):
        return False, (error if is_fault else None)
    updated = editor.set_clinician_sinus(mask, error)
    changed = bool(updated or (before is not None and getattr(editor, "sinus_version", None) != before))
    return changed, (error if is_fault else None)


def sync_clinician_sinus(session: Any) -> bool:
    """Đồng bộ phân đoạn xoang Bước 3 vào editor Bước 7 đang mở; True nếu đã đo lại."""
    updated, _fault = sync_clinician_sinus_checked(session)
    return updated


def edit_context_for_session(session: Any, *, preview_only: Optional[bool] = None) -> EditContext:
    """P1-1a: MỘT hàm dựng ``EditContext`` theo session cho Bước 7, Bước 8 và báo cáo PDF.

    Cùng volume/mask/catalog/giá trị đã duyệt và LUÔN gắn ``clinician_canal`` +
    ``clinician_canal_error`` đọc trực tiếp từ panel Bước 3 (kể cả khi editor Bước 7 chưa được tạo,
    hoặc ống tay đang lỗi -> UNKNOWN). ``preview_only=None``: theo quy tắc của editor (ca thật chưa có L8).
    """
    bundle = getattr(session, "demo_bundle", None)
    if bundle is None:
        raise PlacementEditError("Chưa nạp ca")
    real = bool(getattr(bundle, "is_real", False))
    preview = (real and getattr(session, "real_seed", None) is None) if preview_only is None else bool(preview_only)
    ctx = EditContext.from_bundle(
        bundle,
        () if preview else load_catalog_for_bundle(bundle),
        session.approved_values() if real and not preview else None,
        preview_only=preview,
    )
    if not preview:
        ctx.clinician_canal, ctx.clinician_canal_error = clinician_canal_for(session)
        sinus_lm, sinus_err = clinician_sinus_for(session)
        ctx.ai_sinus_mask = ctx.masks.get("maxillary_sinus")
        if sinus_lm is not None:
            # Dict MỚI: không sửa ``bundle.masks``; mask bác sĩ chạy thay mask AI (nếu có) cho số đo xoang.
            masks = dict(ctx.masks)
            masks["maxillary_sinus"] = sinus_lm
            ctx.masks = masks
            ctx.clinician_sinus = sinus_lm
            ctx.notes.append("xoang hàm trên: dùng phân đoạn xoang bác sĩ chạy ở Bước 3 (draft_ai / ESTIMATED)")
        ctx.clinician_sinus_error = sinus_err
    return ctx


_BOOL_METRIC_KEYS = frozenset({
    "in_catalog",
    "cost_has_uncertain_components",
    "collision_canal",
    "collision_root",
    "collision_sinus",
    "collision_canal_path",
    "collision_drill_canal",
    "collision_implant_pair",
})


def _is_bool_metric_key(key: Any) -> bool:
    return type(key) is str and (key in _BOOL_METRIC_KEYS or key.startswith("collision_"))


def _is_finite_real_metric(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    try:
        fv = float(val)
    except OverflowError:
        return False
    return math.isfinite(fv)


def _is_valid_metric_value(key: Any, val: Any) -> bool:
    if type(key) is not str:
        return False
    if val is None:
        return True
    if _is_bool_metric_key(key):
        return isinstance(val, (bool, np.bool_))
    return _is_finite_real_metric(val)


def _is_true_collision(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_)) and bool(val)


def _has_nonfinite_number(val: Any) -> bool:
    if val is None or isinstance(val, (bool, np.bool_)):
        return False
    if isinstance(val, (int, float, np.integer, np.floating)):
        try:
            fv = float(val)
        except OverflowError:
            return True
        return not math.isfinite(fv)
    return False


def _is_bone_wall_failure_reason(msg: Any) -> bool:
    return isinstance(msg, str) and (
        "không đo được thành xương" in msg
        or "thiếu mask xương" in msg
        or "không dựng được bề mặt implant" in msg
        or "hướng má-lưỡi (bl_dir_lps)" in msg
    )


def safety_report_blocker(report: Optional["SafetyReport"], ctx: Any = None) -> Optional[str]:
    """P1-1b: lý do KHÔNG được duyệt Bước 7/8/9 hay xuất báo cáo theo kết quả an toàn HIỆN TẠI.

    Không phụ thuộc pose có được chỉnh tay hay không: FAIL, va chạm ống/chân răng/xoang, ngoài FOV,
    nằm ngoài xương, hoặc số đo bắt buộc không đo được -> chặn. None = không chặn.
    """
    if report is None or not isinstance(report, SafetyReport):
        return "Chưa có kết quả kiểm tra an toàn cho vị trí implant hiện tại: không duyệt"
    if type(report.verdict) is not str or report.verdict not in {PASS, FAIL, UNKNOWN}:
        return "Kết quả kiểm tra an toàn có trạng thái kết luận không hợp lệ: không duyệt, không xuất báo cáo"
    if not isinstance(report.metrics, dict) or not isinstance(report.reasons, dict) or not isinstance(report.rows, tuple):
        return "Kết quả kiểm tra an toàn không đúng cấu trúc: không duyệt, không xuất báo cáo"
    for r in report.rows:
        if not isinstance(r, CheckRow) or type(r.status) is not str or r.status not in {PASS, FAIL, UNKNOWN}:
            return "Kết quả kiểm tra an toàn chứa dòng trạng thái không hợp lệ: không duyệt, không xuất báo cáo"
        if _has_nonfinite_number(r.value):
            return "Kết quả kiểm tra an toàn chứa chỉ số không hữu hạn (NaN/Inf): không duyệt, không xuất báo cáo"
        if not _is_valid_metric_value(r.key, r.value):
            return "Kết quả kiểm tra an toàn chứa kiểu dữ liệu chỉ số không hợp lệ: không duyệt, không xuất báo cáo"
    for mkey, mval in report.metrics.items():
        if _has_nonfinite_number(mval):
            return "Kết quả kiểm tra an toàn chứa chỉ số không hữu hạn (NaN/Inf): không duyệt, không xuất báo cáo"
        if not _is_valid_metric_value(mkey, mval):
            return "Kết quả kiểm tra an toàn chứa kiểu dữ liệu chỉ số không hợp lệ: không duyệt, không xuất báo cáo"

    gating_rows = [r for r in report.rows if bool(r.gating)]
    failed_gating = [r for r in gating_rows if r.status == FAIL]
    if report.verdict == FAIL or failed_gating:
        failed = ", ".join(r.label_vi for r in failed_gating)
        return ("Vị trí implant hiện tại KHÔNG ĐẠT kiểm tra an toàn (FAIL%s): không duyệt, không xuất báo cáo; "
                "chỉnh lại implant ở Bước 7 hoặc ống thần kinh ở Bước 3" % (": " + failed if failed else ""))
    if report.verdict == PASS and (not gating_rows or any(r.status != PASS for r in gating_rows)):
        return "Kết luận PASS không khớp với các dòng ràng buộc kiểm tra an toàn: không duyệt, không xuất báo cáo"

    if _is_true_collision(report.metrics.get("collision_canal")):
        return "Implant giao với ống thần kinh (va chạm): không duyệt, không xuất báo cáo"
    if _is_true_collision(report.metrics.get("collision_root")):
        return "Implant giao với chân răng kề (va chạm): không duyệt, không xuất báo cáo"
    if _is_true_collision(report.metrics.get("collision_sinus")):
        return "Implant giao với xoang hàm trên (va chạm): không duyệt, không xuất báo cáo"

    ctx_canal_err = getattr(ctx, "clinician_canal_error", None)
    if ctx_canal_err is not None:
        why = (
            ctx_canal_err
            if isinstance(ctx_canal_err, str) and ctx_canal_err.strip()
            else "ống thần kinh bác sĩ vẽ chưa hợp lệ"
        )
        return "Thiếu số đo ống thần kinh bắt buộc (%s): không duyệt, không xuất báo cáo" % why

    missing = [r for r in report.rows if r.gating and r.key in _CANAL_KEYS and r.status == UNKNOWN]
    if missing:
        why = missing[0].reason_vi or "không tính được"
        return ("Thiếu số đo ống thần kinh bắt buộc (%s): không duyệt, không xuất báo cáo" % why)

    def _is_fov_reason(msg: Any) -> bool:
        return isinstance(msg, str) and (
            "ngoài phạm vi ảnh CBCT" in msg
            or "ngoài phạm vi ảnh" in msg
            or "ngoài FOV" in msg
        )

    if any(_is_fov_reason(v) for v in report.reasons.values()) or any(
        _is_fov_reason(r.reason_vi) for r in report.rows if r.status == UNKNOWN
    ):
        return "Implant nằm (một phần) ngoài phạm vi ảnh CBCT (out-of-FOV): không duyệt, không xuất báo cáo"

    ctx_masks = getattr(ctx, "masks", None) or {}
    containment_val = report.metrics.get("bone_containment_ratio")
    if "bone_containment_ratio" in report.metrics and containment_val is not None:
        if not _is_finite_real_metric(containment_val):
            return "Kết quả kiểm tra an toàn có tỷ lệ chứa trong xương không hợp lệ: không duyệt, không xuất báo cáo"
        c_ratio = float(containment_val)
        if c_ratio <= 0.0:
            return "Implant nằm hoàn toàn ngoài xương (tỷ lệ chứa trong xương = 0): không duyệt, không xuất báo cáo"
        if c_ratio > 1.0 + 1e-6:
            return "Kết quả kiểm tra an toàn có tỷ lệ chứa trong xương vượt quá 1.0: không duyệt, không xuất báo cáo"

    missing_containment = [
        r for r in report.rows if r.gating and r.key == "bone_containment_ratio" and r.status == UNKNOWN
    ]
    if missing_containment:
        why = missing_containment[0].reason_vi or "không tính được"
        return "Thiếu số đo tỷ lệ chứa trong xương bắt buộc (%s): không duyệt, không xuất báo cáo" % why
    if not _is_finite_real_metric(containment_val) and (
        "bone" in ctx_masks
        or "bone_containment_ratio" in report.metrics
        or any(isinstance(v, str) and "thiếu mask xương" in v for v in report.reasons.values())
    ):
        why = report.reasons.get("bone_containment_ratio") or "thiếu mask xương hoặc không đo được"
        return "Thiếu số đo tỷ lệ chứa trong xương bắt buộc (%s): không duyệt, không xuất báo cáo" % why

    wall_reason = report.reasons.get("min_bone_wall_effective_mm") or report.reasons.get("min_bone_wall_mm")
    ctx_bl_err = getattr(ctx, "bl_dir_error", None)
    if ctx_bl_err or _is_bone_wall_failure_reason(wall_reason):
        why = ctx_bl_err or wall_reason or "không đo được thành xương"
        return "Không đo được thành xương bắt buộc (%s): không duyệt, không xuất báo cáo" % why
    missing_wall_rows = [
        r for r in report.rows
        if r.gating and r.key in ("min_bone_wall_effective_mm", "min_bone_wall_mm")
        and r.status == UNKNOWN and _is_bone_wall_failure_reason(r.reason_vi)
    ]
    if missing_wall_rows:
        why = missing_wall_rows[0].reason_vi or "không đo được thành xương"
        return "Không đo được thành xương bắt buộc (%s): không duyệt, không xuất báo cáo" % why

    has_canal_source = (
        "mandibular_canal" in ctx_masks
        or getattr(ctx, "clinician_canal", None) is not None
        or ctx_canal_err is not None
    )
    if has_canal_source:
        missing_canal_row = next(
            (
                r for r in report.rows
                if r.key == "clearance_canal_effective_mm"
                and (not _is_finite_real_metric(r.value) or (r.gating and r.status == UNKNOWN))
            ),
            None,
        )
        if (
            missing_canal_row is not None
            or not isinstance(report.metrics.get("collision_canal"), (bool, np.bool_))
            or not _is_finite_real_metric(report.metrics.get("clearance_canal_effective_mm"))
        ):
            why = (
                report.reasons.get("clearance_canal_effective_mm")
                or (missing_canal_row.reason_vi if missing_canal_row is not None else "")
                or "không tính được"
            )
            return "Thiếu số đo ống thần kinh bắt buộc (%s): không duyệt, không xuất báo cáo" % why

    if "adjacent_roots" in ctx_masks:
        missing_root_row = next(
            (
                r for r in report.rows
                if r.key == "clearance_root_effective_mm"
                and (not _is_finite_real_metric(r.value) or (r.gating and r.status == UNKNOWN))
            ),
            None,
        )
        if (
            missing_root_row is not None
            or not isinstance(report.metrics.get("collision_root"), (bool, np.bool_))
            or not _is_finite_real_metric(report.metrics.get("clearance_root_effective_mm"))
        ):
            why = (
                report.reasons.get("clearance_root_effective_mm")
                or (missing_root_row.reason_vi if missing_root_row is not None else "")
                or "không tính được"
            )
            return "Thiếu số đo chân răng kề bắt buộc (%s): không duyệt, không xuất báo cáo" % why

    ctx_sinus_err = getattr(ctx, "clinician_sinus_error", None)
    if ctx_sinus_err is not None:
        why = (
            ctx_sinus_err
            if isinstance(ctx_sinus_err, str) and ctx_sinus_err.strip()
            else "phân đoạn xoang bác sĩ chạy chưa hợp lệ"
        )
        return "Thiếu số đo xoang hàm trên bắt buộc (%s): không duyệt, không xuất báo cáo" % why

    if "maxillary_sinus" in ctx_masks:
        missing_sinus_row = next(
            (
                r for r in report.rows
                if r.key == "clearance_sinus_effective_mm"
                and (not _is_finite_real_metric(r.value) or (r.gating and r.status == UNKNOWN))
            ),
            None,
        )
        if (
            missing_sinus_row is not None
            or not isinstance(report.metrics.get("collision_sinus"), (bool, np.bool_))
            or not _is_finite_real_metric(report.metrics.get("clearance_sinus_effective_mm"))
        ):
            why = (
                report.reasons.get("clearance_sinus_effective_mm")
                or (missing_sinus_row.reason_vi if missing_sinus_row is not None else "")
                or "không tính được"
            )
            return "Thiếu số đo xoang hàm trên bắt buộc (%s): không duyệt, không xuất báo cáo" % why
        # Wave20 (OPUS-E2E-SAFETY-AUDIT-1 P2-1): khoảng cách xoang SAU sai số âm (nằm trong biên sai số,
        # vd. -0.2 mm) = có thể chạm/thủng đáy xoang -> chặn, kể cả khi collision_sinus=False.
        if float(report.metrics["clearance_sinus_effective_mm"]) < 0.0:
            return (
                "Khoảng cách tới đáy xoang sau sai số âm (%.3g mm): implant có thể chạm/thủng đáy xoang trong "
                "biên sai số — không duyệt, không xuất báo cáo" % float(report.metrics["clearance_sinus_effective_mm"])
            )
    return None


def _threshold_text(cons: Any) -> str:
    return f"{cons.op} {cons.value}"


def evaluate_pose(ctx: EditContext, pose: EditPose) -> SafetyReport:
    """Đo lại + so với ràng buộc của config. PASS/FAIL/UNKNOWN; không ngưỡng mặc định; fail closed."""
    metrics, reasons = measure_pose(ctx, pose)
    plan = pose.to_plan(ctx.kind_for(pose.catalog_ref, default=pose.implant_kind))
    cand = Candidate(id="ivn-edit", plan=plan, metrics=dict(metrics))
    rows: List[CheckRow] = []
    seen: set = set()
    for cons in ctx.constraints:
        key = cons.metric
        seen.add(key)
        label = LABELS_VI.get(key, key)
        if key not in metrics:
            rows.append(CheckRow(key, label, None, UNKNOWN, _threshold_text(cons), "chưa tính lại được ở chế độ chỉnh tay", True))
            continue
        value = metrics[key]
        if value is None:
            rows.append(CheckRow(key, label, None, UNKNOWN, _threshold_text(cons), reasons.get(key, "không tính được"), True))
            continue
        violation = check_constraint(cand, cons)
        if violation is None:
            rows.append(CheckRow(key, label, value, PASS, _threshold_text(cons), "", True))
        else:
            rows.append(CheckRow(key, label, value, FAIL, _threshold_text(cons), violation, True))

    # K11 phương án A: RBH chứng nhận = UNKNOWN; không bao giờ tự PASS, kể cả khi mọi thứ khác đạt.
    if "residual_bone_height_mm" in metrics:
        rbh = metrics["residual_bone_height_mm"]
        cons_rbh = [c for c in ctx.constraints if c.metric == "residual_bone_height_mm"]
        rows = [r for r in rows if r.key != "residual_bone_height_mm"]
        if rbh is not None and cons_rbh and check_constraint(cand, cons_rbh[0]) is not None:
            rows.append(CheckRow("residual_bone_height_mm", LABELS_VI["residual_bone_height_mm"], rbh, FAIL, _threshold_text(cons_rbh[0]), "cận dưới RBH vi phạm ngưỡng config", True))
        else:
            rows.append(
                CheckRow(
                    "residual_bone_height_mm",
                    LABELS_VI["residual_bone_height_mm"],
                    rbh,
                    UNKNOWN,
                    "" if not cons_rbh else _threshold_text(cons_rbh[0]),
                    "RBH chưa được chứng nhận: " + RBH_MANUAL_VI,
                    True,
                )
            )
        if "sinus_lift_mm" in metrics:  # phụ thuộc RBH: không tự PASS
            rows.append(CheckRow("sinus_lift_mm", LABELS_VI["sinus_lift_mm"], metrics["sinus_lift_mm"], UNKNOWN, "", "phụ thuộc RBH: " + RBH_MANUAL_VI, False))

    # Số đo tham khảo (không có ràng buộc trong config -> không PASS/FAIL, không tính vào kết luận).
    for key in (
        "clearance_canal_effective_mm",
        "clearance_root_effective_mm",
        "clearance_sinus_effective_mm",
        "min_bone_wall_effective_mm",
        "bone_containment_ratio",
        "min_ridge_width_mm",
        "max_width_deficit_mm",
    ):
        if key in seen or key not in metrics:
            continue
        rows.append(CheckRow(key, LABELS_VI.get(key, key), metrics[key], UNKNOWN, "", "chưa có ngưỡng trong config: chỉ hiển thị số" if metrics[key] is not None else reasons.get(key, "không tính được"), False))

    gating = [r for r in rows if r.gating]
    if not gating:
        verdict = UNKNOWN  # không có ràng buộc nào để kết luận -> không PASS
    elif any(r.status == FAIL for r in gating):
        verdict = FAIL
    elif any(r.status == UNKNOWN for r in gating):
        verdict = UNKNOWN
    else:
        verdict = PASS
    return SafetyReport(tuple(rows), verdict, dict(metrics), dict(reasons))


# ---------------------------------------------------------------------------
# Debounce + bộ điều khiển chỉnh tay
# ---------------------------------------------------------------------------


class Debouncer:
    """Gộp nhiều thay đổi liên tiếp thành MỘT lần gọi sau ``delay_ms``.

    ``timer_factory()`` trả đối tượng kiểu ``QTimer`` (``setSingleShot``, ``timeout.connect``, ``start``,
    ``stop``): Qt thật trong Slicer, bản giả trong test. Không có factory -> chạy ngay (đồng bộ).
    """

    def __init__(self, callback: Callable[[], None], delay_ms: int = DEFAULT_DEBOUNCE_MS, timer_factory: Optional[Callable[[], Any]] = None) -> None:
        self._callback = callback
        self.delay_ms = int(delay_ms)
        self._timer = None
        if timer_factory is not None:
            self._timer = timer_factory()
            self._timer.setSingleShot(True)
            self._timer.timeout.connect(self._fire)
        self.pending = False

    def schedule(self) -> None:
        self.pending = True
        if self._timer is None:
            self._fire()
        else:
            self._timer.start(self.delay_ms)

    def _fire(self) -> None:
        if not self.pending:
            return
        self.pending = False
        self._callback()

    def flush(self) -> None:
        if self.pending:
            if self._timer is not None:
                self._timer.stop()
            self._fire()

    def cancel(self) -> None:
        self.pending = False
        if self._timer is not None:
            self._timer.stop()


@dataclass(frozen=True)
class EditLedgerEntry:
    """Một dòng lịch sử phiên bản chỉnh tay."""

    version: int
    label_vi: str
    actor: str
    time_iso: str
    pose_vi: str
    verdict: str

    def line_vi(self) -> str:
        return f"v{self.version} | {self.label_vi} | {self.actor} | {self.time_iso} | {self.pose_vi} | an toàn: {self.verdict}"


class PlacementEditor:
    """Điều khiển chỉnh tay: pose hiện tại, hoàn tác, debounce kiểm an toàn, ghi version vào cổng duyệt.

    ``scene``: bộ nối cảnh (tùy chọn) với ``show_pose(pose, rebuild)``, ``dispose()``; cảnh gọi ngược
    :meth:`on_scene_transform` khi bác sĩ kéo tay 3D/MPR.
    """

    def __init__(
        self,
        ctx: EditContext,
        gate: Any,
        ai_pose: EditPose,
        *,
        actor_provider: Callable[[], str],
        step_available: Callable[[int], bool],
        scene: Any = None,
        timer_factory: Optional[Callable[[], Any]] = None,
        delay_ms: int = DEFAULT_DEBOUNCE_MS,
        on_change: Optional[Callable[[], None]] = None,
        on_commit: Optional[Callable[[EditPose], None]] = None,
        preview_only: bool = False,
        initial_pose_is_ai: bool = True,
    ) -> None:
        self.ctx = ctx
        self.gate = gate
        self.ai_pose = ai_pose
        self.scene = scene
        self.preview_only = preview_only
        self._initial_pose_is_ai = initial_pose_is_ai
        self._actor_provider = actor_provider
        self._step_available = step_available
        self._on_change = on_change
        self._on_commit = on_commit
        self.current_pose = ai_pose
        self._committed = ai_pose
        self._history: List[EditPose] = [ai_pose]
        self.ledger: List[EditLedgerEntry] = []
        self.last_report: Optional[SafetyReport] = None
        self.report_pose: Optional[EditPose] = None
        self.last_error: str = ""
        # P1-1c: phiên bản nguồn ống tay; báo cáo chỉ "hiện hành" khi đo với đúng phiên bản này.
        self.canal_version = 0
        self._report_canal_version = -1
        # Wave20 R2: phiên bản nguồn xoang Bước 3 (giống canal_version).
        self.sinus_version = 0
        self._report_sinus_version = -1
        self._debounce = Debouncer(self._settle, delay_ms, timer_factory)
        self._dragging = False
        self._refresh_report(ai_pose)
        if scene is not None:
            try:
                scene.attach(self)
                scene.show_pose(ai_pose, rebuild=True)
            except Exception:
                scene.dispose()
                raise

    def _evaluate(self, pose: EditPose) -> SafetyReport:
        if self.preview_only:
            return SafetyReport((), UNKNOWN, {}, {})
        return evaluate_pose(self.ctx, pose)

    def _refresh_report(self, pose: EditPose) -> SafetyReport:
        """Đo lại ``pose`` với ctx hiện tại; ghi kèm pose + phiên bản ống đã dùng để đo."""
        self.last_report = self._evaluate(pose)
        self.report_pose = pose
        self._report_canal_version = self.canal_version
        self._report_sinus_version = self.sinus_version
        return self.last_report

    def set_clinician_canal(self, path: Any, error: Optional[str] = None) -> bool:
        """P1-1: ống Bước 3 đổi -> báo cáo cũ hết hiệu lực NGAY; đo lại khi không kéo/chờ debounce.

        Không ghi version, không duyệt. Đang kéo/chờ: ``report_is_current`` = False tới khi đo lại
        (cả nhánh chấp nhận lẫn từ chối kéo đều đo lại với phiên bản ống mới).
        """
        ctx = self.ctx
        if self.preview_only or not isinstance(ctx, EditContext) or (
                path is ctx.clinician_canal and error == ctx.clinician_canal_error):
            return False
        ctx.clinician_canal, ctx.clinician_canal_error = path, error
        self.canal_version += 1  # vô hiệu hóa báo cáo đệm (đo với nguồn ống cũ)
        if not self.pending:
            self._refresh_report(self.current_pose)
        return True

    def set_clinician_sinus(self, mask: Optional[LabelMap], error: Optional[str] = None) -> bool:
        """Wave20 R2: phân đoạn xoang Bước 3 đổi/lỗi -> báo cáo cũ hết hiệu lực NGAY; đo lại khi không kéo.

        ``mask`` mới thay ``masks["maxillary_sinus"]``; ``mask=None`` khôi phục mask AI gốc của ca (hoặc bỏ
        khóa nếu ca không có). Không ghi version, không duyệt. Dict ``masks`` luôn là bản MỚI.
        """
        ctx = self.ctx
        if self.preview_only or not isinstance(ctx, EditContext):
            return False
        cur = getattr(ctx, "clinician_sinus", None)
        if _same_sinus_mask(mask, cur) and error == getattr(ctx, "clinician_sinus_error", None):
            return False
        if cur is None:
            ctx.ai_sinus_mask = ctx.masks.get("maxillary_sinus")
        masks = dict(ctx.masks)
        if mask is not None:
            masks["maxillary_sinus"] = mask
        elif ctx.ai_sinus_mask is not None:
            masks["maxillary_sinus"] = ctx.ai_sinus_mask
        else:
            masks.pop("maxillary_sinus", None)
        ctx.masks = masks
        ctx.clinician_sinus = mask
        ctx.clinician_sinus_error = error
        self.sinus_version += 1  # vô hiệu hóa báo cáo đệm (đo với nguồn xoang cũ)
        if not self.pending:
            self._refresh_report(self.current_pose)
        return True

    # --- trạng thái ---------------------------------------------------
    @property
    def pending(self) -> bool:
        return self._dragging or self._debounce.pending

    @property
    def is_edited(self) -> bool:
        return not self._committed.same_as(self.ai_pose)

    @property
    def report_is_current(self) -> bool:
        return (
            not self.pending
            and self.last_report is not None
            and self.report_pose is not None
            and self.report_pose == self.current_pose == self._committed
            and self._report_canal_version == self.canal_version
            and self._report_sinus_version == self.sinus_version
        )

    def can_undo(self) -> bool:
        return self.pending or len(self._history) > 1

    def edit_blocker(self) -> Optional[str]:
        """Lý do KHÔNG được chỉnh (None = được). Fail closed: cần bác sĩ có mã và Bước 7 đã mở khóa."""
        if getattr(self.gate, "is_intake_blocked", False) is True:
            return "Hồ sơ ca đang bị khóa QC đầu vào (BLOCKED): không được chỉnh implant"
        if getattr(self.gate, "is_read_only", False) is True:
            return "Chế độ tư vấn bệnh nhân chỉ cho phép xem: không được chỉnh implant"
        if not self.preview_only and getattr(self.gate, "is_preview_mode", False) is True:
            return "Chế độ Trải nghiệm (demo) không được thay đổi ReviewGraph khi chỉnh implant"
        if not self._step_available(STEP_INDEX):
            return "Bước 7 đang khóa: duyệt các bước trước (1-6) rồi mới chỉnh implant"
        if self.preview_only:
            return None
        try:
            from .workflow_gate import assert_human_clinician

            assert_human_clinician(self._actor_provider(), action="chỉnh sửa")
        except WorkflowGateError:
            return "Nhập mã bác sĩ vào ô 'Bác sĩ thực hiện' trước khi chỉnh implant"
        return None

    def approval_blocker(self) -> Optional[str]:
        """Lý do chặn duyệt Bước 7/8/9 (None = không chặn). Chưa kiểm xong, FAIL, va chạm hoặc thiếu số đo
        ống bắt buộc -> chặn, KỂ CẢ khi pose là pose gốc / vừa khôi phục (P1-1b: lỗi do sửa ống Bước 3)."""
        if self.preview_only:
            return "Cần bác sĩ xác nhận mốc L8 ở Bước 5."
        if self.pending or not self.report_is_current:
            return "Kiểm tra an toàn sau chỉnh tay chưa chạy xong: chờ kết quả rồi mới duyệt"
        return safety_report_blocker(self.last_report, self.ctx)

    # --- thao tác chỉnh ----------------------------------------------
    def _require_allowed(self) -> str:
        reason = self.edit_blocker()
        if reason is not None:
            self.last_error = reason
            raise PlacementEditError(reason)
        self.last_error = ""
        return "" if self.preview_only else self._actor_provider().strip()

    def _apply(self, new_pose: EditPose, *, from_scene: bool = False, rebuild: bool = False) -> None:
        self._require_allowed()
        if new_pose == self.current_pose:
            return
        self.current_pose = new_pose
        if self.scene is not None and not from_scene:
            self.scene.show_pose(new_pose, rebuild=rebuild)
        if not self._dragging:
            self._debounce.schedule()
        if self._on_change is not None:
            self._on_change()

    def set_platform(self, xyz: Sequence[float]) -> None:
        self._apply(self.current_pose.replaced(platform_lps=tuple(float(x) for x in xyz)))

    def set_tip(self, xyz: Sequence[float]) -> None:
        """Đặt đỉnh (apex): xoay trục về phía điểm này, giữ platform và chiều dài."""
        direction = np.asarray([float(x) for x in xyz]) - np.asarray(self.current_pose.platform_lps)
        self._apply(self.current_pose.replaced(axis_lps=tuple(_unit(direction))))

    def set_tilt(self, theta_deg: float, phi_deg: float) -> None:
        """Nghiêng trục ``theta`` độ (hướng ``phi``) so với trục đề xuất AI; giữ platform."""
        self._apply(self.current_pose.replaced(axis_lps=tuple(tilt_axis(self.ai_pose.axis_lps, theta_deg, phi_deg))))

    def tilt_deg(self) -> Tuple[float, float]:
        return axis_tilt_deg(self.ai_pose.axis_lps, self.current_pose.axis_lps)

    def set_size(self, diameter_mm: float, length_mm: float) -> None:
        """Đổi đường kính/chiều dài: dựng lại mô hình. Khớp catalog -> gắn ``catalog_ref`` + ``implant_kind``."""
        ref = self.ctx.catalog_ref_for(float(diameter_mm), float(length_mm))
        kind = self.ctx.kind_for(ref) if ref is not None else "custom"
        self._apply(
            self.current_pose.replaced(
                diameter_mm=float(diameter_mm),
                length_mm=float(length_mm),
                catalog_ref=ref,
                implant_kind=kind,
            ),
            rebuild=True,
        )

    def pick_catalog(self, ref: str) -> None:
        for item in self.ctx.catalog:
            if item.ref == ref:
                self._apply(
                    self.current_pose.replaced(
                        diameter_mm=float(item.diameter_mm),
                        length_mm=float(item.length_mm),
                        catalog_ref=str(item.ref),
                        implant_kind=str(item.kind),
                    ),
                    rebuild=True,
                )
                return
        raise PlacementEditError(f"Không có hàng catalog {ref!r}")

    def on_scene_transform(self, m_lps: np.ndarray) -> None:
        """Gọi khi bác sĩ kéo/xoay tay 3D/MPR: ``m_lps`` là biến đổi (LPS) áp lên pose gốc của mô hình."""
        base = self.scene.base_pose
        self._apply(apply_transform(m_lps, base), from_scene=True)

    def begin_drag(self) -> None:
        """Interaction events delimit one edit even if the pointer pauses."""
        if not self._dragging:
            self.flush()
            self._dragging = True

    def end_drag(self, m_lps: np.ndarray) -> None:
        """Read the final world transform independently of DPI and preview cadence."""
        pose = apply_transform(m_lps, self.scene.base_pose)
        self._require_allowed()
        self._debounce.cancel()
        self._dragging = False
        self.current_pose = pose
        self._settle(sync_scene=True)

    def _reject_drag(self, error: Exception) -> None:
        self._dragging = False
        self._debounce.cancel()
        self.current_pose = self._committed
        self.last_error = str(error)
        self.scene.show_pose(self.current_pose, rebuild=False)
        # P1-1c: luôn đo lại. Ống Bước 3 có thể đã đổi trong lúc kéo dù pose khôi phục trùng pose cũ.
        self._refresh_report(self.current_pose)
        if self._on_change is not None:
            self._on_change()

    # --- debounce: đo lại + ghi version ------------------------------
    def flush(self) -> None:
        """Chạy ngay phần kiểm an toàn đang chờ debounce (dùng cho test/hoàn tác)."""
        if self._dragging:
            self._dragging = False
            self._settle(sync_scene=True)
        else:
            self._debounce.flush()

    def _settle(self, *, sync_scene: bool = False) -> None:
        # Snap numerical no-ops back to the exact stored pose, including the MRML transform.
        if self.current_pose.same_as(self._committed):
            sync_scene = sync_scene or self.current_pose != self._committed
            self.current_pose = self._committed
        pose = self.current_pose
        if self.scene is not None and sync_scene:
            self.scene.show_pose(pose, rebuild=False)
        self._refresh_report(pose)
        if not pose.same_as(self._committed):
            self._commit(pose, self.last_report)
        if self._on_change is not None:
            self._on_change()

    def _commit(self, pose: EditPose, report: SafetyReport) -> None:
        actor = self._require_allowed()
        restored = pose.same_as(self.ai_pose)
        if self.preview_only:
            self._record_pose(pose)
            return
        if restored and self._initial_pose_is_ai:
            self.gate.record_ai_restore(ARTIFACT_ID, actor)
            label = LABEL_AI_RESTORE_VI
        else:
            label = LABEL_SEED_RESTORE_VI if restored else LABEL_MANUAL_EDIT_VI
            self.gate.record_placement_edit(ARTIFACT_ID, actor, note=label)
        self._record_pose(pose)
        self.ledger.append(
            EditLedgerEntry(
                version=self.gate.graph.a[ARTIFACT_ID].version,
                label_vi=label,
                actor=actor,
                time_iso=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                pose_vi=pose.summary_vi(),
                verdict=report.verdict,
            )
        )
        if self._on_commit is not None:
            self._on_commit(pose)

    def _record_pose(self, pose: EditPose) -> None:
        self._committed = pose
        if not self._history[-1].same_as(pose):
            self._history.append(pose)

    def restore_pose(self, pose: EditPose) -> None:
        """Hiện một pose đã lưu (undo/redo/mở phiên) mà KHÔNG ghi version, KHÔNG gọi on_commit/on_change.

        Gate do lớp gọi (CADCommandStack) quản lý; ở đây chỉ đặt lại trạng thái editor + cảnh."""
        self._dragging = False
        self._debounce.cancel()
        self.current_pose = pose
        self._committed = pose
        self._history = [self.ai_pose] if pose.same_as(self.ai_pose) else [self.ai_pose, pose]
        if self.scene is not None:
            self.scene.show_pose(pose, rebuild=True)
        self._refresh_report(pose)
        self.last_error = ""

    def undo(self) -> bool:
        """Hoàn tác chỉnh sửa gần nhất (về pose đã ghi trước đó). Trả False nếu không còn gì để hoàn tác."""
        if not self.can_undo():
            return False
        self._require_allowed()
        # A pending preview was never committed. Do not publish it as an intermediate version.
        discard_preview = self.pending
        self._dragging = False
        self._debounce.cancel()
        if not discard_preview:
            self._history.pop()
        target = self._committed if discard_preview else self._history[-1]
        self.current_pose = target
        if self.scene is not None:
            self.scene.show_pose(target, rebuild=True)
        self._refresh_report(target)
        if not discard_preview:
            self._commit_after_undo(target)
        if self._on_change is not None:
            self._on_change()
        return True

    def _commit_after_undo(self, target: EditPose) -> None:
        saved = list(self._history)
        self._commit(target, self.last_report)  # type: ignore[arg-type]
        self._history = saved

    def restore_ai(self) -> None:
        """Nút 'khôi phục đề xuất AI': về pose AI gốc, version mới [AI tạo], cần rà soát lại."""
        self.flush()
        self._require_allowed()
        if self.current_pose.same_as(self.ai_pose) and self._committed.same_as(self.ai_pose):
            return
        self.current_pose = self.ai_pose
        if self.scene is not None:
            self.scene.show_pose(self.ai_pose, rebuild=True)
        self._refresh_report(self.ai_pose)
        self._history.append(self.ai_pose)
        self._commit(self.ai_pose, self.last_report)
        if self._on_change is not None:
            self._on_change()

    def dispose(self) -> None:
        self._dragging = False
        self._debounce.cancel()
        if self.scene is not None:
            self.scene.dispose()

    def history_lines_vi(self) -> List[str]:
        return [e.line_vi() for e in self.ledger]


# ---------------------------------------------------------------------------
# Bộ nối cảnh Slicer: vtkMRMLTransformNode + tay kéo (lazy import slicer/vtk)
# ---------------------------------------------------------------------------


class SlicerImplantScene:
    """Gắn ``vtkMRMLTransformNode`` có tay kéo (interaction handles) vào mô hình implant đã chọn.

    Tay kéo hiện ở 3D và trên lát cắt MPR (display node của transform). Mô hình giữ polydata của ``base_pose``;
    pose hiện tại = ``base_pose`` biến đổi bởi ma trận của transform. Đổi D/L hoặc hoàn tác -> dựng lại polydata
    và đặt transform về đơn vị.
    """

    TRANSFORM_NAME = "ImplantVN_ImplantEditTransform"

    def __init__(self, model_node: Any, axis_node: Any, base_pose: EditPose) -> None:
        self.model_node = model_node
        self.axis_node = axis_node
        self.base_pose = base_pose
        self.transform_node: Any = None
        self._observer_tag: Any = None
        self._interaction_tags: List[Tuple[Any, Any]] = []
        self._pointer_down = False
        self._last_preview = -math.inf
        self._updating = False
        self._owns_model = model_node is None
        self._shown_pose = False
        self._editor: Optional[PlacementEditor] = None

    def attach(self, editor: PlacementEditor) -> None:
        import slicer  # type: ignore

        self._editor = editor
        if self._owns_model:
            label = ESTIMATED_POSE_VI if editor.preview_only else "mốc L8"
            self.model_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", f"Implant ({label})")
            self.model_node.CreateDefaultDisplayNodes()
            self.model_node.GetDisplayNode().SetColor(0.20, 0.75, 0.95)
            self.model_node.SetSaveWithScene(False)
            self.axis_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", f"Trục implant ({label})")
            self.axis_node.CreateDefaultDisplayNodes()
            self.axis_node.SetLocked(True)
            self.axis_node.GetDisplayNode().SetPropertiesLabelVisibility(False)
            self.axis_node.GetDisplayNode().SetPointLabelsVisibility(False)
            self.axis_node.SetSaveWithScene(False)
        tf = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTransformNode", self.TRANSFORM_NAME)
        self.transform_node = tf
        tf.CreateDefaultDisplayNodes()
        if self._owns_model:
            tf.SetSaveWithScene(False)
        for node in (self.model_node, self.axis_node):
            if node is not None:
                node.SetAndObserveTransformNodeID(tf.GetID())
        self.set_handles_visible(True)
        disp = self.model_node.GetDisplayNode() if self.model_node is not None else None
        if disp is not None:
            disp.SetVisibility2D(True)
        self._observer_tag = tf.AddObserver(slicer.vtkMRMLTransformNode.TransformModifiedEvent, self._on_modified)
        for node in (tf, tf.GetDisplayNode()):
            if node is not None:
                for event in ("StartInteractionEvent", "EndInteractionEvent"):
                    self._interaction_tags.append((node, node.AddObserver(event, self._on_interaction)))
        # Some handles only emit TransformModifiedEvent. Observe release on the actual
        # 3D/MPR interactor as well, without converting screen coordinates to mm.
        manager = slicer.app.layoutManager()
        if manager is not None:
            views = [manager.sliceWidget(name).sliceView() for name in manager.sliceViewNames()]
            views.extend(manager.threeDWidget(i).threeDView() for i in range(manager.threeDViewCount))
            for view in views:
                interactor = view.interactor()
                if interactor is not None:
                    for event in ("LeftButtonPressEvent", "LeftButtonReleaseEvent"):
                        tag = interactor.AddObserver(event, self._on_pointer, 1.0)
                        self._interaction_tags.append((interactor, tag))

    def set_handles_visible(self, visible: bool) -> None:
        tf = self.transform_node
        if tf is None:
            return
        disp = tf.GetDisplayNode()
        if disp is None:
            tf.CreateDefaultDisplayNodes()
            disp = tf.GetDisplayNode()
        if disp is None:
            return
        for name, value in (
            ("SetEditorVisibility", visible),
            ("SetEditorVisibility3D", visible),
            ("SetEditorSliceIntersectionVisibility", visible),
            ("SetEditorTranslationEnabled", True),
            ("SetEditorRotationEnabled", True),
            ("SetEditorScalingEnabled", False),
            ("SetEditorTranslationSliceEnabled", True),
            ("SetEditorRotationSliceEnabled", True),
            ("SetEditorScalingSliceEnabled", False),
        ):
            if hasattr(disp, name):
                getattr(disp, name)(bool(value))

    def handles_visible(self) -> bool:
        disp = self.transform_node.GetDisplayNode() if self.transform_node is not None else None
        return bool(disp.GetEditorVisibility()) if disp is not None and hasattr(disp, "GetEditorVisibility") else False

    def set_model_visible(self, visible: bool) -> None:
        if self._owns_model:
            for node in (self.model_node, self.axis_node):
                node.GetDisplayNode().SetVisibility(visible)

    def _matrix_lps(self) -> np.ndarray:
        import slicer  # type: ignore
        import vtk  # type: ignore
        from .mrml_bridge import transform_ras_to_lps

        m = vtk.vtkMatrix4x4()
        if not self.transform_node.GetMatrixTransformToParent(m):
            raise PlacementEditError("Biến đổi implant phải tuyến tính và cứng")
        return transform_ras_to_lps(np.array(slicer.util.arrayFromVTKMatrix(m), dtype=float, copy=True), name="implant_edit")

    def _on_pointer(self, caller: Any, event: str) -> None:
        self._pointer_down = event == "LeftButtonPressEvent"
        if not self._pointer_down and self._editor is not None and self._editor._dragging:
            self._on_interaction(caller, "EndInteractionEvent")

    def _on_interaction(self, _caller: Any, event: str) -> None:
        if self._updating or self._editor is None:
            return
        if event == "StartInteractionEvent":
            self._last_preview = -math.inf
            self._editor.begin_drag()
        elif self._editor.pending:
            self._on_modified(_caller, event)

    def _on_modified(self, _caller: Any = None, _event: Any = None) -> None:
        if self._updating or self._editor is None:
            return
        before = self._editor.current_pose.platform_lps
        try:
            if _event == "EndInteractionEvent":
                self._editor.end_drag(self._matrix_lps())
                return
            if self._pointer_down and not self._editor._dragging:
                self._on_interaction(_caller, "StartInteractionEvent")
            self._editor.on_scene_transform(self._matrix_lps())
            # Throttle slice redraw only. Always feed the full LPS pose to dependent panels.
            now = time.monotonic()
            if self._editor.current_pose.platform_lps != before and (
                not self._editor._dragging or now - self._last_preview >= 1 / 60
            ):
                self._last_preview = now
                self._follow_platform(self._editor.current_pose)
        except Exception as exc:  # noqa: BLE001 — từ chối (chưa nhập bác sĩ, bước khóa, không cứng): trả mô hình về pose đang ghi
            self._editor._reject_drag(exc)

    def show_pose(self, pose: EditPose, *, rebuild: bool) -> None:
        from .mrml_bridge import set_linear_transform_from_lps

        self._updating = True
        try:
            if rebuild or abs(pose.diameter_mm - self.base_pose.diameter_mm) > 1e-9 or abs(pose.length_mm - self.base_pose.length_mm) > 1e-9:
                self._rebuild(pose)
                set_linear_transform_from_lps(self.transform_node, np.eye(4))
            else:
                set_linear_transform_from_lps(self.transform_node, transform_between(self.base_pose, pose))
        finally:
            self._updating = False
        self._follow_platform(pose, center=not self._shown_pose)
        self._shown_pose = True

    def _follow_platform(self, pose: EditPose, *, center: bool = False) -> None:
        """Đi theo nền implant, giữ pan trong mặt phẳng khi kéo tay MPR."""
        if not self._owns_model:
            return
        import slicer  # type: ignore
        from .mrml_bridge import points_lps_to_ras
        from .view_fit import SLICE_VIEWS

        lm = slicer.app.layoutManager()
        if lm is None:
            return
        point = points_lps_to_ras(pose.platform_lps)[0]
        for name in SLICE_VIEWS:
            sw = lm.sliceWidget(name)
            if sw is None:
                continue
            node = sw.sliceLogic().GetSliceNode()
            jump = node.JumpSliceByCentering if center else node.JumpSliceByOffsetting
            jump(*point)

    def _rebuild(self, pose: EditPose) -> None:
        import vtk  # type: ignore
        from .mrml_bridge import points_lps_to_ras
        from .demo_case import ImplantPose

        verts, faces = build_implant_cylinder_mesh(
            ImplantPose(pose.diameter_mm, pose.length_mm, pose.platform_lps, pose.axis_lps, pose.catalog_ref, pose.graft_type)
        )
        verts_ras = points_lps_to_ras(verts)
        points = vtk.vtkPoints()
        for x, y, z in verts_ras:
            points.InsertNextPoint(float(x), float(y), float(z))
        cells = vtk.vtkCellArray()
        for a, b, c in faces:
            cells.InsertNextCell(3)
            cells.InsertCellPoint(int(a))
            cells.InsertCellPoint(int(b))
            cells.InsertCellPoint(int(c))
        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetPolys(cells)
        self.model_node.SetAndObservePolyData(poly)
        if self.axis_node is not None:
            axis_ras = points_lps_to_ras([pose.platform_lps, pose.apex_lps])
            for i, point in enumerate(axis_ras):
                if i < self.axis_node.GetNumberOfControlPoints():
                    self.axis_node.SetNthControlPointPositionFromArray(i, point.tolist())
                elif self._owns_model:
                    self.axis_node.AddControlPoint(vtk.vtkVector3d(*point))
            if self._owns_model:
                self.transform_node.SetCenterOfTransformation(*axis_ras[0])
        self.base_pose = pose

    def dispose(self) -> None:
        import slicer  # type: ignore

        tf, self.transform_node = self.transform_node, None
        self._editor = None
        try:
            for node, tag in self._interaction_tags:
                node.RemoveObserver(tag)
            self._interaction_tags.clear()
            if tf is not None and self._observer_tag is not None:
                tf.RemoveObserver(self._observer_tag)
            for node in (self.model_node, self.axis_node):
                if node is not None and slicer.mrmlScene.IsNodePresent(node):
                    if self._owns_model:
                        self._remove_owned_node(node)
                    elif tf is not None:
                        node.SetAndObserveTransformNodeID(None)
            if tf is not None and slicer.mrmlScene.IsNodePresent(tf):
                self._remove_owned_node(tf)
        except Exception:  # noqa: BLE001 — cảnh đã bị đóng
            pass

    @staticmethod
    def _remove_owned_node(node: Any) -> None:
        scene = node.GetScene()
        display = node.GetDisplayNode()
        scene.RemoveNode(node)
        if display is not None and scene.IsNodePresent(display):
            scene.RemoveNode(display)


def load_catalog_for_bundle(bundle: Any, repo_root: Optional[Path] = None) -> Tuple[Any, ...]:
    """Catalog cho hàng chọn nhanh: chỉ ca phantom dùng ``config/catalogs/SYNTHETIC.json``; ca khác -> rỗng."""
    if getattr(bundle, "is_real", False):
        from .real_unlock import real_catalog_status

        return real_catalog_status(repo_root)[0]
    if str(getattr(bundle, "data_kind", "")) != "SYNTHETIC_PHANTOM":
        return ()
    try:
        from ivn.catalog import load_catalog
        from .demo_case import _find_repo_root

        root = repo_root if repo_root is not None else _find_repo_root()
        return tuple(load_catalog(Path(root) / "config" / "catalogs" / "SYNTHETIC.json"))
    except Exception:  # noqa: BLE001 — thiếu catalog: không có hàng chọn, vẫn chỉnh được D/L tay (in_catalog=False)
        return ()


def build_editor_for_session(
    session: Any,
    *,
    scene_factory: Optional[Callable[[Any, Any, EditPose], Any]] = None,
    timer_factory: Optional[Callable[[], Any]] = None,
    actor_provider: Callable[[], str],
    on_change: Optional[Callable[[], None]] = None,
    on_commit: Optional[Callable[[EditPose], None]] = None,
    delay_ms: int = DEFAULT_DEBOUNCE_MS,
) -> PlacementEditor:
    """Dựng editor Bước 7. Ca thật thiếu L8 chỉ có bản xem thử trong chế độ Trải nghiệm."""
    bundle = session.demo_bundle
    if bundle is None:
        raise PlacementEditError("Chưa nạp ca")
    real = bool(getattr(bundle, "is_real", False))
    preview = real and session.real_seed is None
    if real:
        if preview and not session.demo_mode:
            raise PlacementEditError("Chưa đặt nền và trục implant (mốc L8, Bước 5)")
        initial_pose = estimated_view_pose(bundle) if preview else EditPose.from_pose(session.real_seed)
    else:
        initial_pose = EditPose.from_pose(bundle.selected_implant)
    ctx = edit_context_for_session(session, preview_only=preview)
    scene = None
    refs = session.demo_scene
    if scene_factory is not None and refs is not None:
        if real and refs.volume_node is not None:
            scene = scene_factory(None, None, initial_pose)
        elif not real:
            model = refs.implant_nodes.get(bundle.selected_option_id)
            if model is not None:
                scene = scene_factory(model, refs.axis_node, initial_pose)
    def _can_edit_step(idx: int) -> bool:
        if getattr(getattr(session, "layers", None), "mode", "clinician") != "clinician":
            return False
        gate = getattr(session, "gate", None)
        if gate is not None and getattr(gate, "is_intake_blocked", False) is True:
            return False
        if not preview and bool(getattr(session, "demo_mode", False)):
            return False
        return bool(session.step_available(idx))

    return PlacementEditor(
        ctx,
        session.gate,
        initial_pose,
        actor_provider=actor_provider,
        step_available=_can_edit_step,
        scene=scene,
        timer_factory=timer_factory,
        delay_ms=delay_ms,
        on_change=on_change,
        on_commit=on_commit,
        preview_only=preview,
        initial_pose_is_ai=not real,
    )


ENVELOPE_SUMMARY_SCHEMA = "implantvn.peri_implant_bone_envelope/1"
_ALLOWED_ENVELOPE_STATUSES = frozenset({PASS, FAIL, UNKNOWN})


def _strict_exact_str(value: Any, name: str, allowed: Any) -> str:
    if type(value) is not str:
        raise PlacementEditError(f"{name}: phải là str thuần (từ chối lớp con/kiểu khác)")
    if value not in allowed:
        raise PlacementEditError(f"{name}: giá trị không nằm trong danh sách cho phép")
    return value


def _strict_exact_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise PlacementEditError(f"{name}: phải là bool thuần, nhận {type(value).__name__}")
    return value


def _strict_exact_int(value: Any, name: str, *, minimum: int = 0, maximum: Optional[int] = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PlacementEditError(f"{name}: phải là số nguyên, nhận {type(value).__name__}")
    iv = int(value)
    if iv < minimum:
        raise PlacementEditError(f"{name}: phải >= {minimum}")
    if maximum is not None and iv > maximum:
        raise PlacementEditError(f"{name}: phải <= {maximum}")
    return iv


def _strict_opt_finite_float(
    value: Any,
    name: str,
    *,
    allow_none: bool = True,
    min_value: float = 0.0,
    max_value: Optional[float] = None,
    strictly_positive: bool = False,
) -> Optional[float]:
    if value is None:
        if allow_none:
            return None
        raise PlacementEditError(f"{name}: không được là None")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise PlacementEditError(f"{name}: phải là số thực hữu hạn, nhận {type(value).__name__}")
    try:
        fv = float(value)
    except OverflowError as exc:
        raise PlacementEditError(f"{name}: vượt phạm vi float") from exc
    if not math.isfinite(fv):
        raise PlacementEditError(f"{name}: không chấp nhận NaN/Inf")
    if strictly_positive:
        if fv <= min_value:
            raise PlacementEditError(f"{name}: phải > {min_value}")
    elif fv < min_value:
        raise PlacementEditError(f"{name}: phải >= {min_value}")
    if max_value is not None and fv > max_value:
        raise PlacementEditError(f"{name}: phải <= {max_value}")
    return 0.0 if fv == 0.0 else fv


def implant_bone_envelope_summary(envelope: Any) -> Dict[str, Any]:
    """Tóm tắt không chứa PHI cho kết quả kiểm định vỏ xương quanh implant (``ESTIMATED``/``draft_ai``).

    - Chỉ đọc: không bao giờ sửa ``ReviewGraph`` hay tự phê duyệt (``approval_implied=False``,
      ``requires_doctor_confirmation=True``).
    - Fail closed (``PlacementEditError``) nếu nhận lớp con/giả mạo ``envelope``, ``bool``/``np.bool_``/
      ``NaN``/``Inf``/``EvilStr``, trường ngoài danh sách cho phép, hoặc bất kỳ mâu thuẫn nào giữa 4 vùng
      và tổng thể (không bao giờ lọt trạng thái ``PASS`` khi có vùng cụt FOV, khuyết xương hay sai ngưỡng).
    - Bảo đảm tuần tự hóa JSON thuần với ``allow_nan=False``.
    """
    if type(envelope) is not PeriImplantBoneEnvelope:
        raise PlacementEditError("envelope phải là đúng kiểu PeriImplantBoneEnvelope")

    status = _strict_exact_str(envelope.status, "status", _ALLOWED_ENVELOPE_STATUSES)
    frame = _strict_exact_str(envelope.frame, "frame", frozenset({"CBCT_LPS"}))
    label = _strict_exact_str(envelope.label, "label", frozenset({"ESTIMATED"}))
    review_status = _strict_exact_str(envelope.review_status, "review_status", frozenset({"draft_ai"}))
    req_confirm = _strict_exact_bool(envelope.requires_doctor_confirmation, "requires_doctor_confirmation")
    if req_confirm is not True:
        raise PlacementEditError("requires_doctor_confirmation bắt buộc là True")

    fov_truncated = _strict_exact_bool(envelope.fov_truncated, "fov_truncated")
    bone_mask_empty = _strict_exact_bool(envelope.bone_mask_empty, "bone_mask_empty")
    mask_certified = _strict_exact_bool(envelope.mask_certified, "mask_certified")

    if type(envelope.unknown_reasons) is not tuple:
        raise PlacementEditError("unknown_reasons phải là tuple thuần")
    reasons: List[str] = []
    for idx, reason in enumerate(envelope.unknown_reasons):
        reasons.append(_strict_exact_str(reason, f"unknown_reasons[{idx}]", ENVELOPE_UNKNOWN_REASONS))
    if len(set(reasons)) != len(reasons):
        raise PlacementEditError("unknown_reasons chứa lý do trùng lặp")

    expected_reasons = set()
    if not mask_certified:
        expected_reasons.add("mask_not_certified")
    if fov_truncated:
        expected_reasons.add("fov_truncated")
    if bone_mask_empty:
        expected_reasons.add("bone_mask_empty")
    if set(reasons) != expected_reasons:
        raise PlacementEditError("unknown_reasons không khớp với cờ mask_certified/fov_truncated/bone_mask_empty")

    min_wall_req = _strict_opt_finite_float(
        envelope.min_wall_thickness_mm, "min_wall_thickness_mm", allow_none=False, strictly_positive=True
    )
    max_probe = _strict_opt_finite_float(
        envelope.max_probe_mm, "max_probe_mm", allow_none=False, strictly_positive=True
    )
    step_mm = _strict_opt_finite_float(
        envelope.step_mm, "step_mm", allow_none=False, strictly_positive=True
    )
    assert min_wall_req is not None and max_probe is not None and step_mm is not None
    if max_probe < min_wall_req or step_mm > max_probe:
        raise PlacementEditError("Tham số dò max_probe_mm/min_wall_thickness_mm/step_mm không nhất quán")
    step_ratio = max_probe / step_mm
    if not math.isfinite(step_ratio) or step_ratio > float(MAX_ENVELOPE_PROBE_STEPS):
        raise PlacementEditError("Số bước dò trên mỗi tia vượt trần cho phép")

    n_angles = _strict_exact_int(
        envelope.n_angles, "n_angles", minimum=MIN_ENVELOPE_ANGLES, maximum=MAX_ENVELOPE_ANGLES
    )
    n_depths = _strict_exact_int(
        envelope.n_depths, "n_depths", minimum=MIN_ENVELOPE_DEPTHS, maximum=MAX_ENVELOPE_DEPTHS
    )
    total_rays = _strict_exact_int(envelope.total_rays, "total_rays", minimum=1)
    if total_rays != n_angles * n_depths:
        raise PlacementEditError("total_rays phải bằng n_angles * n_depths")
    try:
        validate_envelope_sample_budget(
            max_probe_mm=max_probe,
            step_mm=step_mm,
            n_angles=n_angles,
            n_depths=n_depths,
        )
    except BoneAuditError as exc:
        raise PlacementEditError(f"Ngân sách mẫu tia vượt trần cho phép: {exc}") from exc
    fov_truncated_rays = _strict_exact_int(envelope.fov_truncated_rays, "fov_truncated_rays", minimum=0)
    probe_saturated_rays = _strict_exact_int(envelope.probe_saturated_rays, "probe_saturated_rays", minimum=0)
    if fov_truncated_rays + probe_saturated_rays > total_rays:
        raise PlacementEditError("Tổng tia bị cắt FOV và bão hòa vượt quá total_rays")
    if (fov_truncated_rays > 0) != fov_truncated:
        raise PlacementEditError("fov_truncated không khớp fov_truncated_rays")
    if bone_mask_empty and (fov_truncated or fov_truncated_rays != 0 or probe_saturated_rays != 0):
        raise PlacementEditError("Mask rỗng không thể có tia cắt FOV hoặc bão hòa")

    min_wall_mm = _strict_opt_finite_float(
        envelope.min_wall_mm, "min_wall_mm", allow_none=True, min_value=0.0, max_value=max_probe + 1e-9
    )
    mean_wall_mm = _strict_opt_finite_float(
        envelope.mean_wall_mm, "mean_wall_mm", allow_none=True, min_value=0.0, max_value=max_probe + 1e-9
    )
    if min_wall_mm is not None and mean_wall_mm is not None and min_wall_mm > mean_wall_mm + 1e-9:
        raise PlacementEditError("min_wall_mm không được lớn hơn mean_wall_mm")
    deh_frac = _strict_opt_finite_float(
        envelope.dehiscence_fraction, "dehiscence_fraction", allow_none=True, min_value=0.0, max_value=1.0
    )
    fen_frac = _strict_opt_finite_float(
        envelope.fenestration_fraction, "fenestration_fraction", allow_none=True, min_value=0.0, max_value=1.0
    )
    df_frac = _strict_opt_finite_float(
        envelope.dehiscence_fenestration_fraction,
        "dehiscence_fenestration_fraction",
        allow_none=True,
        min_value=0.0,
        max_value=1.0,
    )
    below_frac = _strict_opt_finite_float(
        envelope.below_min_wall_fraction,
        "below_min_wall_fraction",
        allow_none=True,
        min_value=0.0,
        max_value=1.0,
    )

    if type(envelope.sectors) is not tuple or len(envelope.sectors) != len(SECTOR_NAMES):
        raise PlacementEditError("sectors phải là tuple thuần gồm đủ 4 vùng trực giao (+X, -X, +Y, -Y)")

    sectors_out: Dict[str, Dict[str, Any]] = {}
    ray_sum = 0
    trunc_sum = 0
    valid_sum = 0
    sector_sat_sum = 0
    any_sector_truncated_or_empty = False

    for idx, sec in enumerate(envelope.sectors):
        if type(sec) is not PeriImplantSectorAudit:
            raise PlacementEditError(f"sectors[{idx}] phải là đúng kiểu PeriImplantSectorAudit")
        sec_name = _strict_exact_str(sec.sector, f"sectors[{idx}].sector", frozenset(SECTOR_NAMES))
        if sec_name in sectors_out:
            raise PlacementEditError(f"Trùng vùng {sec_name!r} trong sectors")
        rc = _strict_exact_int(sec.ray_count, f"{sec_name}.ray_count", minimum=1)
        vc = _strict_exact_int(sec.valid_ray_count, f"{sec_name}.valid_ray_count", minimum=0)
        tc = _strict_exact_int(sec.fov_truncated_rays, f"{sec_name}.fov_truncated_rays", minimum=0)
        if bone_mask_empty:
            if vc != 0 or tc != 0:
                raise PlacementEditError(f"{sec_name}: mask rỗng phải có valid_ray_count=0 và fov_truncated_rays=0")
        elif vc + tc != rc:
            raise PlacementEditError(f"{sec_name}: valid_ray_count + fov_truncated_rays phải bằng ray_count")

        s_sat_raw = getattr(sec, "probe_saturated_rays", None)
        if s_sat_raw is None:
            raise PlacementEditError(f"{sec_name}: thiếu probe_saturated_rays theo vùng (không cho phép None)")
        s_sat = _strict_exact_int(s_sat_raw, f"{sec_name}.probe_saturated_rays", minimum=0)
        if bone_mask_empty and s_sat != 0:
            raise PlacementEditError(f"{sec_name}: mask rỗng phải có probe_saturated_rays=0")
        if s_sat > vc:
            raise PlacementEditError(f"{sec_name}: probe_saturated_rays vượt quá valid_ray_count")
        sector_sat_sum += s_sat

        s_min = _strict_opt_finite_float(
            sec.min_wall_mm, f"{sec_name}.min_wall_mm", allow_none=True, min_value=0.0, max_value=max_probe + 1e-9
        )
        s_mean = _strict_opt_finite_float(
            sec.mean_wall_mm, f"{sec_name}.mean_wall_mm", allow_none=True, min_value=0.0, max_value=max_probe + 1e-9
        )
        s_deh = _strict_opt_finite_float(
            sec.dehiscence_fraction, f"{sec_name}.dehiscence_fraction", allow_none=True, min_value=0.0, max_value=1.0
        )
        s_fen = _strict_opt_finite_float(
            sec.fenestration_fraction, f"{sec_name}.fenestration_fraction", allow_none=True, min_value=0.0, max_value=1.0
        )
        s_df = _strict_opt_finite_float(
            sec.dehiscence_fenestration_fraction,
            f"{sec_name}.dehiscence_fenestration_fraction",
            allow_none=True,
            min_value=0.0,
            max_value=1.0,
        )
        s_below = _strict_opt_finite_float(
            sec.below_min_wall_fraction,
            f"{sec_name}.below_min_wall_fraction",
            allow_none=True,
            min_value=0.0,
            max_value=1.0,
        )

        sec_metrics = (s_min, s_mean, s_deh, s_fen, s_df, s_below)
        if bone_mask_empty or tc > 0 or vc == 0:
            any_sector_truncated_or_empty = True
            if any(m is not None for m in sec_metrics):
                raise PlacementEditError(f"{sec_name}: vùng bị cắt FOV hoặc rỗng phải có mọi chỉ số là None")
        else:
            if any(m is None for m in sec_metrics):
                raise PlacementEditError(f"{sec_name}: vùng hợp lệ thiếu chỉ số đo")
            assert (
                s_min is not None
                and s_mean is not None
                and s_deh is not None
                and s_fen is not None
                and s_df is not None
                and s_below is not None
            )
            if s_min > s_mean + 1e-9:
                raise PlacementEditError(f"{sec_name}: min_wall_mm > mean_wall_mm")
            if abs((s_deh + s_fen) - s_df) > 1e-9:
                raise PlacementEditError(f"{sec_name}: dehiscence + fenestration không khớp tổng")
            if s_df > s_below + 1e-9:
                raise PlacementEditError(f"{sec_name}: tỷ lệ hở xương vượt quá tỷ lệ dưới ngưỡng")
            wall_tol = 1e-11 * max(1.0, min_wall_req)
            if s_min < min_wall_req - wall_tol and s_below <= 0.0:
                raise PlacementEditError(f"{sec_name}: min_wall_mm < ngưỡng nhưng below_min_wall_fraction == 0")
            if s_min >= min_wall_req - wall_tol and s_df == 0.0 and s_below > 0.0:
                raise PlacementEditError(f"{sec_name}: mọi tia đạt ngưỡng nhưng below_min_wall_fraction > 0")
            if s_min == 0.0 and s_df <= 0.0:
                raise PlacementEditError(f"{sec_name}: min_wall_mm == 0 nhưng dehiscence_fenestration_fraction == 0")
            if s_sat is not None:
                if s_sat == rc and (s_min < max_probe - 1e-9 or s_mean < max_probe - 1e-9):
                    raise PlacementEditError(
                        f"{sec_name}: probe_saturated_rays == ray_count mâu thuẫn với min/mean < max_probe_mm"
                    )
                if (s_min >= max_probe - 1e-9 or s_mean >= max_probe - 1e-9) and s_sat != rc:
                    raise PlacementEditError(
                        f"{sec_name}: min/mean đạt max_probe_mm nhưng probe_saturated_rays != ray_count"
                    )
                if s_sat > 0:
                    s_min_mean = (s_sat * max_probe + (rc - s_sat) * s_min) / float(rc)
                    if s_mean < s_min_mean - 1e-6:
                        raise PlacementEditError(
                            f"{sec_name}: probe_saturated_rays mâu thuẫn với mean_wall_mm và min_wall_mm"
                        )

        ray_sum += rc
        trunc_sum += tc
        valid_sum += vc
        sectors_out[sec_name] = {
            "ray_count": rc,
            "valid_ray_count": vc,
            "fov_truncated_rays": tc,
            "min_wall_mm": s_min,
            "mean_wall_mm": s_mean,
            "dehiscence_fraction": s_deh,
            "fenestration_fraction": s_fen,
            "dehiscence_fenestration_fraction": s_df,
            "below_min_wall_fraction": s_below,
        }

    if set(sectors_out.keys()) != set(SECTOR_NAMES) or ray_sum != total_rays:
        raise PlacementEditError("sectors không khớp 4 vùng chuẩn hoặc tổng số tia")
    if trunc_sum != fov_truncated_rays:
        raise PlacementEditError("Tổng fov_truncated_rays theo vùng không khớp tổng thể")
    if sector_sat_sum != probe_saturated_rays:
        raise PlacementEditError("Tổng probe_saturated_rays theo vùng không khớp tổng thể")
    if bone_mask_empty:
        if valid_sum != 0:
            raise PlacementEditError("Mask rỗng phải có tổng valid_ray_count == 0")
    elif valid_sum != total_rays - fov_truncated_rays:
        raise PlacementEditError("Tổng valid_ray_count theo vùng không khớp total_rays - fov_truncated_rays")

    top_metrics = (min_wall_mm, mean_wall_mm, deh_frac, fen_frac, df_frac, below_frac)
    if fov_truncated or bone_mask_empty or any_sector_truncated_or_empty:
        if any(m is not None for m in top_metrics):
            raise PlacementEditError("Kết quả bị cắt FOV hoặc mask rỗng phải có mọi chỉ số tổng là None")
        if status != UNKNOWN or not reasons:
            raise PlacementEditError("Trạng thái phải là UNKNOWN kèm unknown_reasons khi bị cắt FOV hoặc rỗng")
    else:
        if any(m is None for m in top_metrics):
            raise PlacementEditError("Kết quả không cắt FOV/không rỗng bị thiếu chỉ số tổng")
        assert (
            min_wall_mm is not None
            and mean_wall_mm is not None
            and deh_frac is not None
            and fen_frac is not None
            and df_frac is not None
            and below_frac is not None
        )
        if abs((deh_frac + fen_frac) - df_frac) > 1e-9:
            raise PlacementEditError("dehiscence_fraction + fenestration_fraction không khớp tổng")
        if df_frac > below_frac + 1e-9:
            raise PlacementEditError("dehiscence_fenestration_fraction vượt quá below_min_wall_fraction")
        if probe_saturated_rays == total_rays and (
            min_wall_mm < max_probe - 1e-9 or mean_wall_mm < max_probe - 1e-9
        ):
            raise PlacementEditError(
                "probe_saturated_rays == total_rays mâu thuẫn với min_wall_mm/mean_wall_mm < max_probe_mm"
            )
        # Reverse saturation implication: min_wall_mm == max_probe or mean_wall_mm == max_probe
        # implies ALL rays saturated (cannot erase saturation count to 0/N or < N).
        if (min_wall_mm >= max_probe - 1e-9 or mean_wall_mm >= max_probe - 1e-9) and (
            probe_saturated_rays != total_rays
        ):
            raise PlacementEditError(
                "min_wall_mm/mean_wall_mm đạt max_probe_mm nhưng probe_saturated_rays != total_rays"
            )
        min_sat_from_sectors = sum(
            int(sectors_out[n]["ray_count"])
            for n in SECTOR_NAMES
            if float(sectors_out[n]["min_wall_mm"]) >= max_probe - 1e-9
            or float(sectors_out[n]["mean_wall_mm"]) >= max_probe - 1e-9
        )
        if probe_saturated_rays < min_sat_from_sectors:
            raise PlacementEditError(
                "probe_saturated_rays nhỏ hơn số tia bão hòa tối thiểu suy ra từ các vùng"
            )
        if probe_saturated_rays > 0:
            min_possible_mean = (
                probe_saturated_rays * max_probe + (total_rays - probe_saturated_rays) * min_wall_mm
            ) / float(total_rays)
            if mean_wall_mm < min_possible_mean - 1e-6:
                raise PlacementEditError("probe_saturated_rays mâu thuẫn với mean_wall_mm và min_wall_mm")

        exp_min = min(float(sectors_out[n]["min_wall_mm"]) for n in SECTOR_NAMES)
        exp_mean = sum(float(sectors_out[n]["mean_wall_mm"]) * int(sectors_out[n]["ray_count"]) for n in SECTOR_NAMES) / float(total_rays)
        exp_deh = sum(float(sectors_out[n]["dehiscence_fraction"]) * int(sectors_out[n]["ray_count"]) for n in SECTOR_NAMES) / float(total_rays)
        exp_fen = sum(float(sectors_out[n]["fenestration_fraction"]) * int(sectors_out[n]["ray_count"]) for n in SECTOR_NAMES) / float(total_rays)
        exp_df = sum(float(sectors_out[n]["dehiscence_fenestration_fraction"]) * int(sectors_out[n]["ray_count"]) for n in SECTOR_NAMES) / float(total_rays)
        exp_below = sum(float(sectors_out[n]["below_min_wall_fraction"]) * int(sectors_out[n]["ray_count"]) for n in SECTOR_NAMES) / float(total_rays)

        if abs(min_wall_mm - exp_min) > 1e-9:
            raise PlacementEditError("min_wall_mm tổng không khớp giá trị nhỏ nhất của 4 vùng")
        if abs(mean_wall_mm - exp_mean) > 1e-6:
            raise PlacementEditError("mean_wall_mm tổng không khớp trung bình có trọng số của 4 vùng")
        if (
            abs(deh_frac - exp_deh) > 1e-9
            or abs(fen_frac - exp_fen) > 1e-9
            or abs(df_frac - exp_df) > 1e-9
            or abs(below_frac - exp_below) > 1e-9
        ):
            raise PlacementEditError("Tỷ lệ hở/dưới ngưỡng tổng không khớp tổng hợp từ 4 vùng")

        wall_tol = 1e-11 * max(1.0, min_wall_req)
        if not mask_certified:
            if status != UNKNOWN or not reasons:
                raise PlacementEditError("Mask chưa chứng nhận bắt buộc có status == UNKNOWN")
        elif status == UNKNOWN:
            raise PlacementEditError("status UNKNOWN không hợp lệ khi mask đã chứng nhận, không rỗng và không cắt FOV")
        elif status == PASS:
            if (
                reasons
                or min_wall_mm < min_wall_req - wall_tol
                or below_frac != 0.0
                or deh_frac != 0.0
                or fen_frac != 0.0
                or df_frac != 0.0
                or any(
                    float(sectors_out[n]["min_wall_mm"]) < min_wall_req - wall_tol
                    or float(sectors_out[n]["below_min_wall_fraction"]) != 0.0
                    or float(sectors_out[n]["dehiscence_fraction"]) != 0.0
                    or float(sectors_out[n]["fenestration_fraction"]) != 0.0
                    for n in SECTOR_NAMES
                )
            ):
                raise PlacementEditError("status PASS mâu thuẫn với số đo thành xương/hở xương")
        elif status == FAIL:
            if reasons or (min_wall_mm >= min_wall_req - wall_tol and df_frac == 0.0) or below_frac <= 0.0:
                raise PlacementEditError("status FAIL mâu thuẫn với số đo thành xương đạt ngưỡng")

    summary: Dict[str, Any] = {
        "schema": ENVELOPE_SUMMARY_SCHEMA,
        "frame": frame,
        "label": label,
        "review_status": review_status,
        "requires_doctor_confirmation": True,
        "approval_implied": False,
        "status": status,
        "min_wall_mm": min_wall_mm,
        "mean_wall_mm": mean_wall_mm,
        "dehiscence_fraction": deh_frac,
        "fenestration_fraction": fen_frac,
        "dehiscence_fenestration_fraction": df_frac,
        "below_min_wall_fraction": below_frac,
        "min_wall_thickness_mm": min_wall_req,
        "max_probe_mm": max_probe,
        "n_angles": n_angles,
        "n_depths": n_depths,
        "step_mm": step_mm,
        "total_rays": total_rays,
        "fov_truncated_rays": fov_truncated_rays,
        "probe_saturated_rays": probe_saturated_rays,
        "fov_truncated": fov_truncated,
        "bone_mask_empty": bone_mask_empty,
        "mask_certified": mask_certified,
        "unknown_reasons": reasons,
        "sectors": {name: sectors_out[name] for name in SECTOR_NAMES},
    }
    try:
        json.dumps(summary, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise PlacementEditError(f"Tóm tắt vỏ xương không tuần tự hóa được với allow_nan=False: {exc}") from exc
    return summary


__all__ = [
    "ARTIFACT_ID",
    "CheckRow",
    "Debouncer",
    "ENVELOPE_SUMMARY_SCHEMA",
    "EditContext",
    "EditLedgerEntry",
    "EditPose",
    "FAIL",
    "LABEL_AI_RESTORE_VI",
    "LABEL_MANUAL_EDIT_VI",
    "PASS",
    "PlacementEditError",
    "PlacementEditor",
    "RBH_MANUAL_VI",
    "SafetyReport",
    "SlicerImplantScene",
    "UNKNOWN",
    "apply_transform",
    "axis_tilt_deg",
    "build_editor_for_session",
    "clinician_canal_for",
    "clinician_sinus_for",
    "CLINICIAN_SINUS_INPUT",
    "edit_context_for_session",
    "implant_bone_envelope_summary",
    "safety_report_blocker",
    "sync_clinician_canal",
    "sync_clinician_canal_checked",
    "sync_clinician_sinus",
    "sync_clinician_sinus_checked",
    "autoplan_preview_key",
    "prepare_autoplan",
    "preview_autoplan",
    "evaluate_pose",
    "load_catalog_for_bundle",
    "measure_pose",
    "rotation_between",
    "tilt_axis",
    "transform_between",
]
