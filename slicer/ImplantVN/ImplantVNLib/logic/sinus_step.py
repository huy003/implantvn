"""Seeded sinus ROI preview and K11 measurements in CBCT_LPS millimetres."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from ivn import sinus, sinus_lift
from ivn.bone_audit import SocketAuditConfig
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import GeometryError, LabelMap
from ivn.graft_region import (
    GraftRegionError, PlatformSupport, RidgeProbe, platform_support, ridge_review_note,
)

from . import mrml_bridge

UNKNOWN_RBH = "UNKNOWN (không đủ dữ liệu xác nhận RBH)"
DRAFT_LABEL = "draft_ai / ESTIMATED"
DEFAULT_PRESET = Path(sinus.__file__).resolve().parents[1] / "config" / "presets" / "sinus_bsr_observed.json"


@dataclass(frozen=True)
class SinusPreset:
    preset_source: str
    requires_doctor_confirmation: bool
    note_vi: str
    roi_size_mm: tuple[float, float, float]
    air_threshold: float
    bone_threshold: float
    error_budget_mm: float
    ridge_config: SocketAuditConfig | None = None
    max_outlet_width_mm: float | None = None
    outlet_preset_source: str | None = None
    min_chamber_core_fraction: float | None = None

    def __post_init__(self) -> None:
        if self.preset_source not in ("bsr_observed", "ivn_synthetic_check"):
            raise sinus.SinusError("Preset xoang thiếu nguồn hợp lệ.")
        if self.requires_doctor_confirmation is not True:
            raise sinus.SinusError("Preset xoang phải yêu cầu bác sĩ xác nhận.")
        width = self.max_outlet_width_mm
        if width is not None:
            if type(width) not in (int, float) or not math.isfinite(width) or width <= 0:
                raise sinus.SinusError("Bề rộng cổ nối phải hữu hạn và lớn hơn 0 mm.")
            if self.outlet_preset_source != "ivn_synthetic_check":
                raise sinus.SinusError("Thiếu nguồn thông số cổ nối.")
            fraction = self.min_chamber_core_fraction
            if type(fraction) not in (int, float) or not 0 < fraction < 1:
                raise sinus.SinusError("Tỷ lệ thể tích lõi khoang phải nằm giữa 0 và 1.")
        size = _vec3(self.roi_size_mm, "Kích thước ROI")
        if min(size) <= 0:
            raise sinus.SinusError("Kích thước ROI phải lớn hơn 0 mm ở cả ba chiều.")
        object.__setattr__(self, "roi_size_mm", size)
        numbers = (self.air_threshold, self.bone_threshold, self.error_budget_mm)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in numbers):
            raise sinus.SinusError("Ngưỡng và sai số phải là số hữu hạn.")
        if self.bone_threshold <= self.air_threshold or self.error_budget_mm < 0:
            raise sinus.SinusError("Ngưỡng xương phải lớn hơn ngưỡng khí và sai số phải ≥ 0 mm.")


def load_sinus_preset(path: Path = DEFAULT_PRESET) -> SinusPreset:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("ridge_config") is not None:
        data["ridge_config"] = SocketAuditConfig(**data["ridge_config"])
    return SinusPreset(**data)


def _vec3(values: Any, label: str) -> tuple[float, float, float]:
    try:
        vector = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise sinus.SinusError(f"{label} phải gồm ba số hữu hạn.") from exc
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise sinus.SinusError(f"{label} phải gồm ba số hữu hạn.")
    return tuple(map(float, vector))


@dataclass(frozen=True)
class SinusStepResult:
    segmentation: sinus.SinusSegmentationResult
    rbh_display_uncertified_mm: float | None = None
    rbh_lower_bound_mm: float | None = None
    rbh_lower_bound_after_budget_mm: float | None = None
    rbh_reason: str | None = None
    protrusion_upper_bound_mm: float | None = None
    protrusion_error: str | None = None
    lift: sinus_lift.SinusLiftResult | None = None
    lift_error: str | None = None
    ridge_note: str | None = None

    @property
    def rbh_status(self) -> str:
        return "UNKNOWN" if self.rbh_lower_bound_mm is None else "CERTIFIED"

    def display_lines(self) -> list[str]:
        lines = [DRAFT_LABEL + " • Cần bác sĩ xác nhận."]
        if self.rbh_lower_bound_mm is None:
            lines.append(UNKNOWN_RBH)
        else:
            lines.append(f"Cận dưới RBH theo mặt nạ nháp (K11) {self.rbh_lower_bound_mm:.6g} mm")
        if self.rbh_reason:
            lines.append(self.rbh_reason)
        if self.rbh_display_uncertified_mm is not None:
            lines.append(f"RBH tham khảo (ESTIMATED) {self.rbh_display_uncertified_mm:.2f} mm")
        if self.protrusion_upper_bound_mm is not None:
            lines.append(f"Cận trên phần implant vượt đáy đầu tiên {self.protrusion_upper_bound_mm:.6g} mm")
        if self.protrusion_error:
            lines.append(f"Độ nhô implant UNKNOWN • {self.protrusion_error}")
        if self.lift is not None:
            lines.append(f"Thể tích mô phỏng nâng xoang (ESTIMATED) {self.lift.planned_volume_mm3:.1f} mm³")
            lines.append(self.lift.note)
        else:
            lines.append(self.ridge_note or ridge_review_note(None))
        if self.lift_error:
            lines.append(f"Mô phỏng nâng xoang UNKNOWN • {self.lift_error}")
        return lines


def _roi_slices(seg: sinus.SinusSegmentationResult) -> tuple[slice, slice, slice]:
    return tuple(slice(lo, hi) for lo, hi in seg.provenance["roi_voxel_bounds_kji"])


def _seeded_segmentation(
    vol: Volume, seed_lps: Any, preset: SinusPreset,
) -> sinus.SinusSegmentationResult:
    if seed_lps is None:
        raise sinus.SinusError("Đặt một hạt giống trong khoang khí xoang.")
    seed = _vec3(seed_lps, "Hạt giống LPS")
    half_size = np.asarray(preset.roi_size_mm) / 2
    roi_lps = (tuple(seed - half_size), tuple(seed + half_size))
    seg = sinus.segment_sinus_roi(
        vol, roi_lps, bone_threshold=preset.bone_threshold, air_threshold=preset.air_threshold,
    )
    seed_ijk = np.floor(vol.lps_to_index(seed)[0] + 0.5).astype(int)
    seed_kji = tuple(seed_ijk[::-1])
    air_mask = seg.air_mask
    if not air_mask[seed_kji]:
        # The core auto-selects a component. If the clinician picked another one,
        # select that exact 6-connected component on the same thresholded ROI.
        crop = _roi_slices(seg)
        k, j, i = np.ogrid[crop[0], crop[1], crop[2]]
        raw_air = vol.data[crop] <= preset.air_threshold
        for row, lo, hi in zip(seg.affine[:3], roi_lps[0], roi_lps[1]):
            xyz = row[0] * i + row[1] * j + row[2] * k + row[3]
            raw_air &= (xyz >= lo - 1e-9) & (xyz <= hi + 1e-9)
        local_seed = tuple(index - sl.start for index, sl in zip(seed_kji, crop))
        if not raw_air[local_seed]:
            raise sinus.SinusError("Voxel tại hạt giống nằm ngoài vùng khí của ROI. Chọn lại điểm hoặc ngưỡng khí.")
        # Propagate from the point without allocating a labelled volume of all components.
        start = np.zeros_like(raw_air)
        start[local_seed] = True
        component = ndimage.binary_propagation(start, mask=raw_air)
        air_mask[crop] = component

    return replace(
        seg,
        method="seeded_roi_region_growing",
        provenance={
            **seg.provenance,
            "air_seed_lps": seed,
            "air_voxel_count": int(np.count_nonzero(air_mask[_roi_slices(seg)])),
            "review_status": "draft_ai",
            "status": "ESTIMATED",
            "user_edited": True,
            "requires_doctor_confirmation": True,
            "preset_source": preset.preset_source,
            "max_outlet_width_mm": preset.max_outlet_width_mm,
            "outlet_preset_source": preset.outlet_preset_source,
            "min_chamber_core_fraction": preset.min_chamber_core_fraction,
            "error_budget_mm": preset.error_budget_mm,
        },
    )


def _inside_roi(points: Any, roi_lps: Any, pad: Any = 0.0) -> bool:
    lo, hi = map(np.asarray, roi_lps)
    xyz = np.asarray(points)
    return bool(np.all(xyz >= lo + pad) and np.all(xyz <= hi - pad))


def with_ridge_probe(
    spec: sinus_lift.SinusLiftPlanSpec, config: SocketAuditConfig | None, *,
    coronal_offset_mm: float, air_gv: float, cancellous_gv: float,
) -> sinus_lift.RidgeLiftPlanSpec:
    """Locate the survey on the implant axis without moving the lift or inventing GV references."""
    if config is None:
        raise ValueError("Thiếu cấu hình khảo sát mào xương trong bộ thông số.")
    if not math.isfinite(coronal_offset_mm) or coronal_offset_mm <= 0:
        raise ValueError("Khoảng lùi về phía thân răng phải hữu hạn và lớn hơn 0 mm.")
    try:
        probe = RidgeProbe(config, air_gv, cancellous_gv)
    except GraftRegionError as exc:
        raise ValueError(str(exc)) from exc
    origin = np.asarray(spec.site_lps) - coronal_offset_mm * np.asarray(spec.axis_lps)
    return sinus_lift.RidgeLiftPlanSpec(
        spec.site_lps, spec.axis_lps, spec.elevation_height_mm, spec.lift_radius_mm,
        spec.approach, spec.shape, spec.frame, ridge=probe, ridge_site_lps=tuple(origin),
    )


def _align_lift(spec, site, axis, seg):
    """Retain a caller's coronal origin while anchoring geometry to the current implant."""
    if isinstance(spec, sinus_lift.RidgeLiftPlanSpec):
        if not isinstance(spec.ridge, RidgeProbe):
            raise sinus_lift.SinusLiftError("Thiếu cấu hình khảo sát mào xương.")
        origin = _vec3(spec.site_lps if spec.ridge_site_lps is None else spec.ridge_site_lps,
                       "Điểm khảo sát mào xương")
        config = spec.ridge.config
        # Outside the thresholded ROI, unset voxels must not count as extraosseous space.
        end = origin + config.search_depth_mm * np.asarray(axis)
        pad = config.probe_radius_mm + np.abs(seg.affine[:3, :3]).sum(axis=1) / 2
        if not _inside_roi((origin, end), seg.roi_lps, pad):
            raise sinus_lift.SinusLiftError("Hộp ROI chưa phủ toàn bộ vùng khảo sát mào xương.")
        spec = replace(spec, ridge_site_lps=origin, bone_threshold=seg.bone_threshold)
    return replace(spec, site_lps=site, axis_lps=axis)


def run_sinus_step(
    vol: Volume,
    *,
    seed_lps: Any,
    preset: SinusPreset,
    site_lps: Any = None,
    implant: Any = None,
    lift_spec: sinus_lift.SinusLiftPlanSpec | None = None,
) -> SinusStepResult:
    """Build a draft from a clinician seed. An implant pose takes precedence over a crest point.

    The optional standalone ray points from the crest markup to the seed. A lift
    simulation requires an implant and explicit clinician dimensions and approach.
    Unavailable measurements retain None and leave the segmentation available.
    """
    seg = _seeded_segmentation(vol, seed_lps, preset)
    result = SinusStepResult(seg)
    if implant is None and site_lps is None:
        return replace(result, rbh_reason="Đặt điểm tại mào xương hoặc chọn implant để đo RBH.")

    if implant is None:
        site = _vec3(site_lps, "Điểm mào xương")
        direction = np.asarray(seg.provenance["air_seed_lps"]) - site
        length = np.linalg.norm(direction)
        if length == 0:
            return replace(result, rbh_reason="Điểm mào xương trùng hạt giống.")
        axis = tuple(direction / length)
    else:
        site = _vec3(implant.platform_lps, "Platform implant")
        axis = _vec3(implant.axis_lps, "Trục implant")

    bone = LabelMap(seg.bone_mask, seg.affine)
    cavity = LabelMap(seg.air_mask, seg.affine)
    outside_mask = False
    try:
        if not _inside_roi(site, seg.roi_lps):
            raise sinus.SinusError("Điểm đo nằm ngoài ROI. Mở rộng hộp ROI.")
        if implant is not None:
            support = platform_support(
                bone, vol, site, roi_lps=seg.roi_lps,
                air_threshold=seg.air_threshold, bone_threshold=seg.bone_threshold,
            )
            outside_mask = support is not PlatformSupport.BONE
            if outside_mask:
                result = replace(result, ridge_note=ridge_review_note(None, support=support))
        rbh = sinus.residual_bone_height(
            bone, cavity, vol, site_lps=site, axis_lps=axis, error_budget_mm=preset.error_budget_mm,
        )
        # A thresholded region edge can look like a crest or floor to interpolation.
        cell_extent = np.abs(seg.affine[:3, :3]).sum(axis=1)
        if not _inside_roi((rbh.crest_point_lps, rbh.sinus_floor_point_lps),
                           seg.roi_lps, cell_extent):
            raise sinus.SinusError("Mào hoặc đáy xoang quá sát biên ROI. Mở rộng hộp ROI.")
    except (sinus.SinusError, GraftRegionError) as exc:
        reason = "Chưa xác định được đáy xoang dọc trục implant."
        lift_error = reason if lift_spec is not None else None
        if lift_spec is not None and implant is not None:
            try:
                warning = sinus_lift.require_connected_air_in_fov(vol, seg)
            except sinus_lift.SinusFovError as fov:
                warning = str(fov)
            if warning:
                lift_error = f"{reason} {warning}"
        return replace(
            result,
            rbh_reason=str(exc),
            protrusion_error=reason if implant is not None else None,
            lift_error=lift_error,
        )

    result = replace(
        result,
        rbh_display_uncertified_mm=rbh.rbh_mm,
        rbh_lower_bound_mm=None if outside_mask else rbh.rbh_lower_bound_mm,
        rbh_lower_bound_after_budget_mm=None if outside_mask else rbh.rbh_lower_bound_after_budget_mm,
        rbh_reason=rbh.provenance.get("rbh_unknown_reason") if rbh.rbh_lower_bound_mm is None else None,
    )
    if implant is None:
        return result

    try:
        radius = float(implant.diameter_mm) / 2
        length = float(implant.length_mm)
        # K11g/K11h examine the cylinder with an extra voxel-cell diagonal.
        pad = radius + np.linalg.norm(vol.spacing)
        apex = np.asarray(site) + length * np.asarray(rbh.axis_lps)
        if not _inside_roi((site, apex), seg.roi_lps, pad):
            raise sinus.SinusError("Hộp ROI chưa phủ implant và vùng đệm kiểm tra K11.")
        protrusion = sinus.implant_sinus_first_floor_protrusion_upper_bound_mm(
            bone, vol, platform_lps=site, axis_lps=axis, length_mm=length, radius_mm=radius,
        )
        result = replace(result, protrusion_upper_bound_mm=protrusion)
    except sinus.SinusError as exc:
        result = replace(result, protrusion_error=str(exc))

    if lift_spec is None:
        return result
    try:
        lift = sinus_lift.simulate_sinus_lift(
            bone, seg, vol, _align_lift(lift_spec, site, rbh.axis_lps, seg),
            error_budget_mm=preset.error_budget_mm,
        )
    except (sinus_lift.SinusLiftError, sinus.SinusError, GeometryError) as exc:
        error = str(exc)
        ridge_note = getattr(exc, "ridge_note", None)
        if isinstance(exc.__cause__, GraftRegionError) and ridge_note is None:
            error = ("Không khảo sát được mào xương. Kiểm tra mốc GV, vùng ảnh và điểm bắt đầu "
                     "ngoài xương về phía thân răng.")
        if isinstance(lift_spec, sinus_lift.RidgeLiftPlanSpec) or isinstance(exc, sinus_lift.SinusFovError):
            return replace(result, lift_error=error, ridge_note=ridge_note or result.ridge_note,
                           rbh_lower_bound_mm=None, rbh_lower_bound_after_budget_mm=None)
        return replace(result, lift_error=error)
    if lift.rbh_status == "UNKNOWN":
        result = replace(result, rbh_lower_bound_mm=None, rbh_lower_bound_after_budget_mm=None)
    return replace(result, lift=lift)


def create_point_node(name: str) -> Any:
    import slicer

    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
    node.SetMaximumNumberOfControlPoints(1)
    node.SetRequiredNumberOfControlPoints(1)
    return node


def point_node_to_lps(node: Any) -> tuple[float, float, float] | None:
    if node is None or node.GetNumberOfDefinedControlPoints() == 0:
        return None
    if node.GetNumberOfDefinedControlPoints() != 1 or node.GetParentTransformNode() is not None:
        raise sinus.SinusError("Cần đúng một điểm đánh dấu trực tiếp trong hệ tọa độ CBCT.")
    ras = [0.0, 0.0, 0.0]
    if not node.GetNthControlPointPositionWorld(0, ras):
        raise sinus.SinusError("Không đọc được tọa độ điểm đánh dấu.")
    return _vec3(mrml_bridge.points_ras_to_lps([ras])[0], "Điểm đánh dấu")


def volume_from_mrml(node: Any) -> Volume:
    if node is None or node.GetImageData() is None:
        raise sinus.SinusError("Nạp ảnh CBCT để chọn vùng xoang.")
    data, affine = mrml_bridge.volume_node_to_array_and_affine_lps(node)
    spacing = tuple(np.linalg.norm(affine[:3, :3], axis=0))
    return Volume(data, affine, spacing, node.GetID())


def create_sinus_preview(result: SinusStepResult) -> Any:
    """Publish a compact binary labelmap and a VTK closed surface in world RAS."""
    import slicer

    seg = result.segmentation
    crop = _roi_slices(seg)
    origin_ijk = [sl.start for sl in reversed(crop)]
    affine = seg.affine.copy()
    affine[:3, 3] += affine[:3, :3] @ origin_ijk
    ijk_to_ras = mrml_bridge.ijk_lps_to_ijk_ras(affine)
    labelmap = slicer.vtkMRMLLabelMapVolumeNode()
    slicer.util.updateVolumeFromArray(labelmap, seg.air_mask[crop].astype(np.uint8))
    oriented = slicer.vtkOrientedImageData()
    oriented.ShallowCopy(labelmap.GetImageData())
    oriented.SetGeometryFromImageToWorldMatrix(slicer.util.vtkMatrixFromArray(ijk_to_ras))

    node = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLSegmentationNode", "ImplantVN • Xoang hàm (draft_ai / ESTIMATED)",
    )
    try:
        data = node.GetSegmentation()
        binary_labelmap = slicer.vtkSegmentationConverter.GetSegmentationBinaryLabelmapRepresentationName()
        data.SetSourceRepresentationName(binary_labelmap)
        segment_id = data.AddEmptySegment("ivn_maxillary_sinus", "Khoang khí xoang (ESTIMATED)")
        segment = data.GetSegment(segment_id)
        segment.SetColor(0.26, 0.72, 0.91)
        segment.AddRepresentation(binary_labelmap, oriented)
        if not node.CreateClosedSurfaceRepresentation():
            raise RuntimeError("Không dựng được bề mặt xem trước của xoang.")
        node.CreateDefaultDisplayNodes()
        node.GetDisplayNode().SetOpacity3D(0.45)
        for key in ("review_status", "status", "preset_source"):
            node.SetAttribute(key, seg.provenance[key])
        node.SetAttribute("user_edited", "true")
        node.SetAttribute("requires_doctor_confirmation", "true")
    except Exception:
        slicer.mrmlScene.RemoveNode(node)
        raise
    return node
