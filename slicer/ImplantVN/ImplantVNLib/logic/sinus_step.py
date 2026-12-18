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
from ivn.geom.geometry import CroppedMask, planned_augmentation, rasterize_occupancy
from ivn.geom.grid import GeometryError, LabelMap, assert_affine_matches
from ivn.graft_region import (
    GraftRegionError, PlatformSupport, RidgeProbe, platform_support, ridge_review_note,
)
from ivn.phi_f06_guard import (
    DICOM_FORBIDDEN_IDENTIFIER_TAGS as _GUARD_DICOM_TAGS,
    PhiF06GuardError as _PhiF06GuardError,
    validate_clean_identifier as _guard_validate_clean_identifier,
)

from . import mrml_bridge

UNKNOWN_RBH = "RBH = UNKNOWN (không đủ dữ liệu xác nhận RBH)"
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


def _has_bool_elements(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool):
            return True
        if obj.dtype == object:
            return any(_has_bool_elements(item) for item in obj.flat)
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_bool_elements(item) for item in obj)
    return False


def _vec3(values: Any, label: str) -> tuple[float, float, float]:
    if _has_bool_elements(values) or np.iscomplexobj(values):
        raise sinus.SinusError(f"{label} không chấp nhận kiểu boolean hoặc số phức.")
    try:
        vector = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise sinus.SinusError(f"{label} phải gồm ba số hữu hạn.") from exc
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise sinus.SinusError(f"{label} phải gồm ba số hữu hạn.")
    return tuple(map(float, vector))


def _positive(value: Any) -> bool:
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


@dataclass(frozen=True)
class LiftDraft:
    """Interactive envelope and axial allowance at its centre, both in mm."""
    spec: sinus_lift.SinusLiftPlanSpec
    membrane_mm: float

    def __post_init__(self) -> None:
        height = self.spec.elevation_height_mm
        if not all(_positive(v) for v in (height, self.spec.lift_radius_mm, self.membrane_mm)):
            raise ValueError("Chiều cao, bán kính và độ dày màng phải hữu hạn và lớn hơn 0 mm.")
        if self.membrane_mm >= height:
            raise ValueError("Độ dày màng tại đỉnh phải nhỏ hơn chiều cao nâng.")


def _has_bound(measurement: sinus.ResidualBoneHeightResult | sinus_lift.SinusLiftResult) -> bool:
    if isinstance(measurement, sinus_lift.SinusLiftResult):
        if (measurement.rbh_status != "CERTIFIED" or not _positive(measurement.residual_bone_height_mm)
                or not _positive(measurement.rbh_after_budget_mm)):
            return False
    elif measurement.provenance.get("rbh_status") != "CERTIFIED" or not _positive(measurement.rbh_mm):
        return False
    floor = measurement.sinus_floor_lower_bound_point_lps
    return (
        _positive(measurement.rbh_lower_bound_mm)
        and _positive(measurement.rbh_lower_bound_after_budget_mm)
        and floor is not None and np.shape(floor) == (3,) and np.isfinite(floor).all()
    )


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
    lift_graft: sinus_lift.SinusLiftResult | None = None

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
            lines.append(f"Thể tích mô phỏng nâng xoang (ESTIMATED) {self.lift.planned_volume_mm3:.3g} mm³")
            if self.lift_graft is not None:
                lines.append(f"Vùng ghép dưới màng (ESTIMATED) {self.lift_graft.planned_volume_mm3:.3g} mm³")
            lines.append(self.lift.note)
        else:
            lines.append(self.ridge_note or ridge_review_note(None))
        if self.lift_error:
            lines.append(f"Nâng xoang BLOCKED • {self.lift_error}")
        return lines


def accepted_sinus_labelmap(result: SinusStepResult | None) -> LabelMap | None:
    """Wave20: clinician-run seeded sinus air mask (draft_ai / ESTIMATED) for the Step 7/8/9 safety gate.

    Returns a fresh copy (never shares arrays with the panel result) on the CBCT voxel grid in LPS mm,
    or ``None`` when the step has not been run. Empty or malformed masks raise ``SinusError`` so the
    consumer (``implant_edit.clinician_sinus_for``) fails closed instead of silently skipping the gate.
    """
    if result is None:
        return None
    seg = result.segmentation
    air = np.array(seg.air_mask, dtype=bool, copy=True)
    if air.ndim != 3 or not air.any():
        raise sinus.SinusError("Phân đoạn xoang rỗng hoặc sai cấu trúc.")
    return LabelMap(air, np.array(seg.affine, dtype=float, copy=True))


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
    if not _positive(coronal_offset_mm):
        raise ValueError("Khoảng lùi về phía thân răng phải hữu hạn và lớn hơn 0 mm.")
    if _has_bool_elements(air_gv) or _has_bool_elements(cancellous_gv):
        raise ValueError("Giá trị mốc GV không chấp nhận kiểu boolean.")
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
    lift_spec: sinus_lift.SinusLiftPlanSpec | LiftDraft | None = None,
) -> SinusStepResult:
    """Build a draft from a clinician seed. An implant pose takes precedence over a crest point.

    The optional standalone ray points from the crest markup to the seed. A lift
    simulation requires an implant and explicit clinician dimensions and approach.
    The panel always passes LiftDraft, which requires K11 bounds before and
    after simulation. Bare specs retain the offline geometry API for audits.
    """
    seg = _seeded_segmentation(vol, seed_lps, preset)
    result = SinusStepResult(seg)
    if implant is None and lift_spec is not None:
        return replace(result, lift_error="Cần vị trí implant để mô phỏng nâng xoang.")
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
        if not _positive(implant.diameter_mm) or not _positive(implant.length_mm):
            raise sinus.SinusError("Đường kính và chiều dài implant phải là số hữu hạn dương (không nhận bool).")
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
    draft = lift_spec if isinstance(lift_spec, LiftDraft) else None
    if draft is not None:
        if outside_mask or not _has_bound(rbh):
            return replace(result, lift_error="Thiếu cận đáy xoang hoặc cận RBH dương sau sai số.",
                           rbh_display_uncertified_mm=None, rbh_lower_bound_mm=None,
                           rbh_lower_bound_after_budget_mm=None)
        lift_spec = draft.spec
        if max(lift_spec.lift_radius_mm, lift_spec.elevation_height_mm) > np.linalg.norm(preset.roi_size_mm):
            return replace(result, lift_error="Kích thước mô phỏng vượt hộp ROI.")
    graft = None
    try:
        aligned = _align_lift(lift_spec, site, rbh.axis_lps, seg)
        lift = sinus_lift.simulate_sinus_lift(
            bone, seg, vol, aligned, error_budget_mm=preset.error_budget_mm,
        )
        if draft is not None:
            # Validate the entire elevation first. Both domes follow the same
            # bony floor. The axial allowance tapers to zero at the rim.
            if not _has_bound(lift):
                return _blocked_lift(result, lift)
            inner = replace(aligned, elevation_height_mm=aligned.elevation_height_mm - draft.membrane_mm)
            graft = sinus_lift.simulate_sinus_lift(
                bone, seg, vol, inner, error_budget_mm=preset.error_budget_mm,
            )
            if not _has_bound(graft):
                return _blocked_lift(result, graft)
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
    return replace(result, lift=lift, lift_graft=graft)


def _blocked_lift(result: SinusStepResult, lift: sinus_lift.SinusLiftResult) -> SinusStepResult:
    return replace(result, lift_error=lift.rbh_unknown_reason or UNKNOWN_RBH, ridge_note=lift.note,
                   rbh_display_uncertified_mm=None, rbh_lower_bound_mm=None,
                   rbh_lower_bound_after_budget_mm=None)


@dataclass(frozen=True)
class RidgeGraft:
    graft_mask: CroppedMask
    planned_volume_mm3: float
    support: PlatformSupport
    note: str
    frame: str = "CBCT_LPS"
    status: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def display_lines(self) -> list[str]:
        support = ("Platform trong mặt nạ xương nháp." if self.support is PlatformSupport.BONE
                   else ridge_review_note(None, support=self.support))
        return [DRAFT_LABEL + " • Cần bác sĩ xác nhận.", support,
                f"Vùng ghép sống hàm {self.planned_volume_mm3:.3g} mm³", self.note,
                "RBH không được đo trong chế độ ghép sống hàm."]


def plan_ridge_graft(vol: Volume, bone: LabelMap, implant: Any, direction_lps: Any, *,
                     height_mm: float, thickness_mm: float, angle_deg: float) -> RidgeGraft:
    """Sector outside the fixture from platform towards apex, minus existing bone.

    The projected markup bisects the sector. No sinus measurement is inferred
    from the platform voxel or from the volume of this independent region.
    """
    if implant is None or direction_lps is None:
        raise ValueError("Cần implant và một mốc hướng ghép bên cạnh trụ.")
    if not all(_positive(v) for v in (height_mm, thickness_mm, angle_deg,
                                      implant.diameter_mm, implant.length_mm)):
        raise ValueError("Kích thước và góc phải hữu hạn và lớn hơn 0.")
    if height_mm > implant.length_mm or angle_deg >= 360:
        raise ValueError("Chiều cao không được vượt chiều dài trụ. Góc mở phải nhỏ hơn 360°.")
    if bone is None or bone.shape != vol.data.shape or not bone.data.any():
        raise ValueError("Thiếu mặt nạ xương trên cùng lưới CBCT.")
    assert_affine_matches(bone.affine, vol.affine, "Xương")
    site = np.array(_vec3(implant.platform_lps, "Platform"))
    axis = np.array(_vec3(implant.axis_lps, "Trục implant"))
    if not math.isclose(np.linalg.norm(axis), 1.0):
        raise ValueError("Cần trục implant đơn vị.")
    axis /= np.linalg.norm(axis)
    mark = np.array(_vec3(direction_lps, "Mốc hướng ghép"))
    direction = mark - site
    direction -= np.dot(direction, axis) * axis
    norm = np.linalg.norm(direction)
    if not math.isfinite(norm) or norm <= np.finfo(float).eps * max(1.0, np.linalg.norm(mark - site)):
        raise ValueError("Mốc hướng ghép nằm trên trục implant.")
    direction /= norm
    support = platform_support(bone, vol, site)
    inner = implant.diameter_mm / 2
    outer = inner + thickness_mm
    end = site + height_mm * axis
    # Bound the entire cylinder before rasterization, which otherwise clips
    # to the FOV. The conservative box also covers oblique implant poses.
    extent = outer * np.sqrt(np.maximum(0.0, 1.0 - axis ** 2))
    lo, hi = np.minimum(site, end) - extent, np.maximum(site, end) + extent
    corners = np.array(np.meshgrid(*zip(lo, hi))).reshape(3, -1).T
    ijk = vol.lps_to_index(np.vstack((corners, mark)))
    if not np.all((ijk >= 0) & (ijk <= np.array(vol.data.shape[::-1]) - 1)):
        raise ValueError("Mốc hoặc vùng ghép vượt biên ảnh CBCT.")
    cos_half = math.cos(math.radians(angle_deg / 2))

    def sector(x, y, z):
        dx, dy, dz = x - site[0], y - site[1], z - site[2]
        depth = dx * axis[0] + dy * axis[1] + dz * axis[2]
        r2 = dx * dx + dy * dy + dz * dz - depth * depth
        lateral = dx * direction[0] + dy * direction[1] + dz * direction[2]
        return ((depth >= 0) & (depth <= height_mm) & (r2 >= inner ** 2) & (r2 <= outer ** 2)
                & (lateral >= cos_half * np.sqrt(np.maximum(r2, 0))))

    occ = rasterize_occupancy(sector, vol, (lo, hi))
    mask, info = planned_augmentation(occ.union_with(bone), bone, vol)
    if not mask.any() or not _positive(info["planned_volume_mm3"]):
        raise ValueError("Vùng ghép rỗng sau khi trừ xương hoặc quá nhỏ trên lưới CBCT.")
    return RidgeGraft(mask, info["planned_volume_mm3"], support, info["note"])


def create_point_node(name: str) -> Any:
    import slicer

    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
    node.SetSaveWithScene(False)
    node.CreateDefaultDisplayNodes()
    node.GetDisplayNode().SetSaveWithScene(False)
    node.SetMaximumNumberOfControlPoints(1)
    node.SetRequiredNumberOfControlPoints(1)
    return node


def point_node_to_lps(node: Any) -> tuple[float, float, float] | None:
    if node is None or node.GetScene() is None:
        return None
    raw_def = node.GetNumberOfDefinedControlPoints()
    if isinstance(raw_def, (bool, np.bool_)) or not isinstance(raw_def, (int, np.integer)):
        raise sinus.SinusError("Số điểm đánh dấu xác định không hợp lệ.")
    n_def = int(raw_def)
    if n_def == 0:
        return None
    get_total = getattr(node, "GetNumberOfControlPoints", None)
    if not callable(get_total):
        raise sinus.SinusError("Node điểm đánh dấu thiếu GetNumberOfControlPoints khả gọi.")
    raw_tot = get_total()
    if (
        isinstance(raw_tot, (bool, np.bool_))
        or not isinstance(raw_tot, (int, np.integer))
        or n_def != 1
        or int(raw_tot) != 1
        or node.GetParentTransformNode() is not None
    ):
        raise sinus.SinusError("Cần đúng một điểm đánh dấu trực tiếp trong hệ tọa độ CBCT.")
    get_status = getattr(node, "GetNthControlPointPositionStatus", None)
    if callable(get_status):
        st = get_status(0)
        pos_defined = getattr(node, "PositionDefined", None)
        pos_undefined = getattr(node, "PositionUndefined", None)
        pos_preview = getattr(node, "PositionPreview", None)
        if isinstance(st, (bool, np.bool_)):
            raise sinus.SinusError("Trạng thái điểm đánh dấu không hợp lệ.")
        if pos_defined is not None:
            if (
                st != pos_defined
                or (pos_undefined is not None and st == pos_undefined)
                or (pos_preview is not None and st == pos_preview)
            ):
                raise sinus.SinusError("Điểm đánh dấu chưa ở trạng thái PositionDefined.")
        elif (
            not isinstance(st, (int, np.integer))
            or int(st) != 2
            or (pos_undefined is not None and st == pos_undefined)
            or (pos_preview is not None and st == pos_preview)
        ):
            raise sinus.SinusError("Điểm đánh dấu chưa ở trạng thái PositionDefined.")
    ras: list[Any] = [math.nan, math.nan, math.nan]
    ok = node.GetNthControlPointPositionWorld(0, ras)
    if (
        ok is False
        or (isinstance(ok, (int, np.integer)) and int(ok) == 0)
        or (ok is not True and not (isinstance(ok, (int, np.integer)) and int(ok) == 1))
    ):
        raise sinus.SinusError("Không đọc được tọa độ điểm đánh dấu.")
    ras_clean = _vec3(ras, "Điểm đánh dấu")
    return _vec3(mrml_bridge.points_ras_to_lps([ras_clean])[0], "Điểm đánh dấu")


def volume_from_mrml(node: Any) -> Volume:
    if node is None or node.GetImageData() is None:
        raise sinus.SinusError("Nạp ảnh CBCT để chọn vùng xoang.")
    data, affine = mrml_bridge.volume_node_to_array_and_affine_lps(node)
    spacing = tuple(np.linalg.norm(affine[:3, :3], axis=0))
    return Volume(data, affine, spacing, node.GetID())


def create_sinus_preview(result: SinusStepResult) -> Any:
    seg = result.segmentation
    crop = _roi_slices(seg)
    return _preview_mask(seg.air_mask[crop], seg.affine, tuple(sl.start for sl in crop),
                         "ivn_maxillary_sinus", "Khoang khí xoang", (0.26, 0.72, 0.91),
                         seg.provenance["preset_source"])


def create_graft_preview(mask: CroppedMask, *, membrane: bool = False) -> Any:
    return _preview_mask(mask.data, mask.affine, mask.offset_kji,
                         "ivn_lift" if membrane else "ivn_graft",
                         "Vòm nâng màng xoang" if membrane else "Vùng ghép xương",
                         (1.0, 0.65, 0.25) if membrane else (0.35, 0.82, 0.45))


def remove_draft_node(node: Any) -> None:
    """A display created for a transient markup/segmentation can outlive its owner."""
    if node is None or node.GetScene() is None:
        return
    scene, display = node.GetScene(), node.GetDisplayNode()
    scene.RemoveNode(node)
    if display is not None and scene.IsNodePresent(display):
        scene.RemoveNode(display)


def _preview_mask(data_kji, voxel_affine, offset_kji, key, title, color, preset_source=None):
    """Publish a transient cropped segmentation and a VTK surface in world RAS."""
    import slicer

    affine = voxel_affine.copy()
    affine[:3, 3] += affine[:3, :3] @ offset_kji[::-1]
    ijk_to_ras = mrml_bridge.ijk_lps_to_ijk_ras(affine)
    labelmap = slicer.vtkMRMLLabelMapVolumeNode()
    slicer.util.updateVolumeFromArray(labelmap, data_kji.astype(np.uint8))
    oriented = slicer.vtkOrientedImageData()
    oriented.ShallowCopy(labelmap.GetImageData())
    oriented.SetGeometryFromImageToWorldMatrix(slicer.util.vtkMatrixFromArray(ijk_to_ras))

    node = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLSegmentationNode", f"ImplantVN • {title} ({DRAFT_LABEL})",
    )
    try:
        node.SetSaveWithScene(False)
        data = node.GetSegmentation()
        binary_labelmap = slicer.vtkSegmentationConverter.GetSegmentationBinaryLabelmapRepresentationName()
        data.SetSourceRepresentationName(binary_labelmap)
        segment_id = data.AddEmptySegment(key, f"{title} (ESTIMATED)")
        segment = data.GetSegment(segment_id)
        segment.SetColor(*color)
        segment.AddRepresentation(binary_labelmap, oriented)
        if key != "ivn_maxillary_sinus":
            data.SetConversionParameter("Smoothing factor", "0")
        if not node.CreateClosedSurfaceRepresentation():
            raise RuntimeError("Không dựng được bề mặt xem trước.")
        node.CreateDefaultDisplayNodes()
        node.GetDisplayNode().SetSaveWithScene(False)
        opacity = {"ivn_lift": 0.25, "ivn_graft": 0.55, "ivn_maxillary_sinus": 0.45}
        node.GetDisplayNode().SetOpacity3D(opacity[key])
        node.SetAttribute("frame", "CBCT_LPS")
        node.SetAttribute("review_status", "draft_ai")
        node.SetAttribute("status", "ESTIMATED")
        if preset_source:
            node.SetAttribute("preset_source", preset_source)
        node.SetAttribute("user_edited", "true")
        node.SetAttribute("requires_doctor_confirmation", "true")
    except Exception:
        remove_draft_node(node)
        raise
    return node


class SinusAugmentationQCError(ValueError):
    """Invalid or inconsistent augmentation data at the draft display boundary."""


def sinus_and_graft_augmentation_summary(graft_estimate=None, tenting_qc=None, *, site_id=None) -> dict:
    """Return only validated scalar draft data. No scene or review state is consulted."""
    import re
    from ivn.graft_region import ParticulateGraftEstimate, _check_augmentation_id
    from ivn.sinus_lift import SinusLiftError, SinusMembraneTentingQC

    if graft_estimate is None and tenting_qc is None:
        raise SinusAugmentationQCError("Missing augmentation data")

    _sinus_blocked_compact_re = re.compile(
        r"(?:fullname|firstname|lastname|givenname|familyname|surname|nationalid|passport|"
        r"operatorsname|operatorname|deviceserialnumber|"
        r"requestedprocedureid|scheduledprocedurestepid|performedprocedurestepid|"
        r"procedurestepid|scheduledprocedurestep|performedprocedurestep|"
        r"giatrixam|giatridoxam|giatrianhxam|trungbinhxam|anhxam|dosangxam|"
        r"doxam|mucxam|mucdoxam|thangxam|thangdoxam|"
        r"cuongdoxam|chisoxam|matdoxam|matdodinhluong|donvihu|giatrihu|chisohu|"
        r"(?:gray|grey)scale[0-9]*|(?:gray|grey)[0-9]+|[0-9]+(?:gray|grey)(?![a-z]))",
        re.ASCII,
    )

    def _check_summary_id(val: object) -> None:
        _check_augmentation_id(val)
        if val is not None:
            try:
                _guard_validate_clean_identifier(
                    val,
                    field_name="identifier",
                    ascii_only=True,
                    max_len=64,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=False,
                )
            except _PhiF06GuardError:
                raise SinusAugmentationQCError("Invalid technical identifier") from None
            compact = re.sub(r"[^A-Za-z0-9]+", "", str(val)).lower()
            if _sinus_blocked_compact_re.search(compact) or any(
                tag.lower() in compact for tag in _GUARD_DICOM_TAGS
            ):
                raise SinusAugmentationQCError("Invalid technical identifier")

    def checked_copy(obj, cls):
        if obj is None:
            return None
        if type(obj) is not cls:
            raise SinusAugmentationQCError("Unexpected augmentation data")
        inst_dict = object.__getattribute__(obj, "__dict__")
        if (
            type(inst_dict) is not dict
            or "validate" in inst_dict
            or any(type(k) is not str for k in inst_dict)
            or inst_dict.keys() != cls.__dataclass_fields__.keys()
        ):
            raise SinusAugmentationQCError("Unexpected augmentation data")
        cls.validate(obj)
        # Recheck the snapshot that will be serialized, without copying any
        # user-defined attributes or calling instance validation hooks.
        return cls(**inst_dict)

    try:
        _check_summary_id(site_id)
        graft = checked_copy(graft_estimate, ParticulateGraftEstimate)
        qc = checked_copy(tenting_qc, SinusMembraneTentingQC)
        if graft is not None:
            _check_summary_id(graft.defect_id)
            g_pos = (
                graft.volume_mm3,
                graft.surface_area_mm2,
                graft.volume_cc,
                graft.bulk_packing_fraction,
                graft.overfill_factor,
                graft.vial_unit_cc,
                graft.dispensed_graft_cc,
                graft.particulate_solid_cc,
            )
            if (
                any(type(x) is not float or not math.isfinite(x) or x <= 0.0 for x in g_pos)
                or type(graft.void_space_cc) is not float
                or not math.isfinite(graft.void_space_cc)
                or graft.void_space_cc < 0.0
                or not (0.0 < graft.bulk_packing_fraction <= 1.0)
                or not (1.0 <= graft.overfill_factor <= 5.0)
                or type(graft.n_components) is not int
                or not (1 <= graft.n_components <= 4_000_000)
                or type(graft.euler_characteristic) is not int
                or graft.euler_characteristic % 2 != 0
                or graft.euler_characteristic > 2 * graft.n_components
                or abs(graft.euler_characteristic) > 16_000_000
                or type(graft.min_vials_required) is not int
                or not (1 <= graft.min_vials_required <= 1_000_000)
                or (
                    math.log(36.0 * math.pi) + 2.0 * math.log(graft.volume_mm3)
                    > 3.0 * math.log(graft.surface_area_mm2) + math.log(1.0 + 1e-6)
                )
            ):
                raise SinusAugmentationQCError("Inconsistent graft estimate")
            cc = graft.volume_mm3 / 1000.0
            dispensed = cc * graft.overfill_factor
            solid = dispensed * graft.bulk_packing_fraction
            void = dispensed - solid
            ratio_vials = dispensed / graft.vial_unit_cc
            if (
                not all(math.isfinite(x) for x in (cc, dispensed, solid, void, ratio_vials, ratio_vials - 1e-12))
                or ratio_vials <= 0.0
                or ratio_vials - 1e-12 > 1_000_000.0
                or graft.volume_cc != cc
                or graft.dispensed_graft_cc != dispensed
                or graft.particulate_solid_cc != solid
                or graft.void_space_cc != void
                or graft.min_vials_required != max(1, int(math.ceil(ratio_vials - 1e-12)))
            ):
                raise SinusAugmentationQCError("Inconsistent graft estimate")

        reasons: list[str] = []
        if qc is not None:
            if (
                type(qc.require_certified_rbh) is not bool
                or type(qc.rbh_status) is not str
                or qc.rbh_status not in ("CERTIFIED", "ESTIMATED", "UNCERTIFIED", "UNAVAILABLE", "UNKNOWN")
                or (qc.require_certified_rbh and qc.rbh_status != "CERTIFIED")
            ):
                raise SinusAugmentationQCError("Missing or inconsistent RBH certification")
            lim_vals = (
                qc.grid_spacing_u_mm,
                qc.grid_spacing_v_mm,
                qc.max_lift_height_mm,
                qc.max_membrane_slope_deg,
                qc.max_tenting_aspect_ratio,
            )
            meas_vals = (
                qc.peak_lift_mm,
                qc.max_slope_deg,
                qc.lifted_footprint_area_mm2,
                qc.effective_footprint_diameter_mm,
                qc.tenting_aspect_ratio,
                qc.lifted_volume_mm3,
                qc.lifted_volume_cc,
            )
            if (
                any(type(x) is not float or not math.isfinite(x) or x <= 0.0 for x in lim_vals)
                or qc.max_membrane_slope_deg >= 90.0
                or any(type(x) is not float or not math.isfinite(x) or x < 0.0 for x in meas_vals)
                or qc.max_slope_deg > 90.0
                or type(qc.n_lifted_cells) is not int
                or not (0 <= qc.n_lifted_cells <= 2048 ** 2)
                or type(qc.status) is not str
                or type(qc.failure_reasons) is not tuple
                or any(type(r) is not str for r in qc.failure_reasons)
            ):
                raise SinusAugmentationQCError("Invalid tenting measurements")
            cell_area = qc.grid_spacing_u_mm * qc.grid_spacing_v_mm
            min_area = 0.25 * qc.n_lifted_cells * cell_area
            max_area = qc.n_lifted_cells * cell_area
            area = qc.lifted_footprint_area_mm2
            diameter = 2.0 * math.sqrt(area / math.pi)
            ratio = qc.peak_lift_mm / diameter if diameter > 0.0 else 0.0
            vol_cc = qc.lifted_volume_mm3 / 1000.0
            max_vol = qc.peak_lift_mm * area * (1.0 + 1e-6)
            if (
                not all(math.isfinite(x) for x in (cell_area, min_area, max_area, diameter, ratio, vol_cc, max_vol))
                or cell_area <= 0.0
                or (qc.peak_lift_mm > 1e-6) != (qc.n_lifted_cells > 0)
                or (qc.n_lifted_cells > 0) != (area > 0.0)
                or (qc.n_lifted_cells > 0) != (qc.lifted_volume_mm3 > 0.0)
                or area < min_area * (1.0 - 1e-12)
                or area > max_area * (1.0 + 1e-12)
                or (qc.peak_lift_mm == 0.0 and qc.max_slope_deg != 0.0)
                or (1 <= qc.n_lifted_cells < 9 and qc.max_slope_deg <= 0.0)
                or qc.lifted_volume_mm3 > max_vol
                or (qc.lifted_volume_mm3 > 0.0 and qc.lifted_volume_cc == 0.0)
                or qc.effective_footprint_diameter_mm != diameter
                or qc.tenting_aspect_ratio != ratio
                or qc.lifted_volume_cc != vol_cc
            ):
                raise SinusAugmentationQCError("Inconsistent tenting geometry")
            if qc.n_lifted_cells > 0:
                lift_thr = max(1e-6, 1e-3 * qc.peak_lift_mm)
                drop = qc.peak_lift_mm - lift_thr
                du_qc, dv_qc = qc.grid_spacing_u_mm, qc.grid_spacing_v_mm
                if drop > 0.0:
                    if qc.n_lifted_cells == 1:
                        if not any(
                            math.isclose(area, w * cell_area, rel_tol=1e-12, abs_tol=1e-15)
                            for w in (0.25, 0.5, 1.0)
                        ) or not math.isclose(qc.lifted_volume_mm3, qc.peak_lift_mm * area, rel_tol=1e-12, abs_tol=1e-15):
                            raise SinusAugmentationQCError("Inconsistent single-cell tenting geometry")
                        min_slope_1 = math.degrees(math.atan(drop * math.hypot(1.0 / du_qc, 1.0 / dv_qc)))
                        if not math.isfinite(min_slope_1) or qc.max_slope_deg < min_slope_1 - 1e-9:
                            raise SinusAugmentationQCError("Tenting slope violates single-cell geometric bound")
                    else:
                        w_peak_min = max(0.25, area / cell_area - float(qc.n_lifted_cells - 1))
                        min_vol = qc.peak_lift_mm * (w_peak_min * cell_area) + lift_thr * max(0.0, area - w_peak_min * cell_area)
                        if not math.isfinite(min_vol) or qc.lifted_volume_mm3 < min_vol * (1.0 - 1e-9) - 1e-15:
                            raise SinusAugmentationQCError("Tenting volume below geometric lower bound")
                        cone_n, cone_area, cone_vol = sinus_lift._discrete_lipschitz_cone_min_bounds(
                            du_qc, dv_qc, qc.peak_lift_mm, qc.max_slope_deg, qc.n_lifted_cells, area
                        )
                        if (
                            qc.n_lifted_cells < cone_n
                            or not math.isfinite(cone_area)
                            or area < cone_area * (1.0 - 1e-9) - 1e-12
                            or not math.isfinite(cone_vol)
                            or qc.lifted_volume_mm3 < cone_vol * (1.0 - 1e-9) - 1e-12
                        ):
                            raise SinusAugmentationQCError("Tenting footprint or volume violates Lipschitz-cone bound")
                        max_step = max(du_qc, dv_qc)
                        diag_step = math.hypot(du_qc, dv_qc)
                        if qc.n_lifted_cells < 9:
                            denom_s = (
                                max_step if qc.n_lifted_cells == 2
                                else diag_step if qc.n_lifted_cells == 3
                                else 2.0 * max_step if qc.n_lifted_cells <= 5
                                else 3.0 * max_step if qc.n_lifted_cells <= 7
                                else 2.0 * diag_step
                            )
                            min_slope_n = math.degrees(math.atan(drop / denom_s))
                            if not math.isfinite(min_slope_n) or qc.max_slope_deg < min_slope_n - 1e-9:
                                raise SinusAugmentationQCError("Tenting slope violates small-footprint geometric bound")
                        else:
                            grad_cap = math.tan(math.radians(qc.max_slope_deg)) if qc.max_slope_deg < 90.0 else math.inf
                            max_drop_span = grad_cap * float((qc.n_lifted_cells // 3) + 1) * max_step
                            if math.isfinite(max_drop_span) and max_drop_span < drop * (1.0 - 1e-9):
                                min_full_vol = area * (qc.peak_lift_mm - max_drop_span)
                                if math.isfinite(min_full_vol) and qc.lifted_volume_mm3 < min_full_vol * (1.0 - 1e-6) - 1e-15:
                                    raise SinusAugmentationQCError("Tenting slope and volume violate geometric bound")
            if qc.peak_lift_mm > qc.max_lift_height_mm:
                reasons.append("excessive_lift_height")
            if qc.max_slope_deg > qc.max_membrane_slope_deg:
                reasons.append("excessive_membrane_slope")
            if ratio > qc.max_tenting_aspect_ratio:
                reasons.append("excessive_tenting_aspect_ratio")
        tenting_status = "FAIL" if reasons else "PASS"
        if qc is not None and (qc.status != tenting_status or qc.failure_reasons != tuple(reasons)):
            raise SinusAugmentationQCError("Inconsistent tenting outcome")
        rbh_certified = (qc.rbh_status == "CERTIFIED") if qc is not None else None
        if tenting_status == "FAIL":
            overall_status = "FAIL"
        elif qc is not None and qc.rbh_status != "CERTIFIED":
            overall_status = "UNKNOWN"
        else:
            overall_status = "PASS"

        out = {
            "site_id": site_id,
            "overall_status": overall_status,
            "rbh_certified": rbh_certified,
            "phi_free": True,
            "confidence_tier": "ESTIMATED",
            "evidence_source": "draft_ai",
            "requires_doctor_confirmation": True,
            "graft_estimate": dict(object.__getattribute__(graft, "__dict__")) if graft is not None else None,
            "tenting_qc": (
                dict(object.__getattribute__(qc, "__dict__"), failure_reasons=list(reasons))
                if qc is not None
                else None
            ),
        }
        json.dumps(out, allow_nan=False, sort_keys=True)
        return out
    except SinusAugmentationQCError:
        raise
    except (GraftRegionError, SinusLiftError, ArithmeticError, TypeError, ValueError, AttributeError):
        raise SinusAugmentationQCError("Invalid augmentation summary") from None
