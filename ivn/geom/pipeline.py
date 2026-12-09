"""End-to-end geometry pipeline trên một series: ingest -> mask -> đo -> deficit -> graft -> case JSON.

Segmentation ở đây là THRESHOLD trên phantom, đứng thay cho model AI. Trên CBCT thật,
bước này là DentalSegmentator/nnU-Net + bác sĩ sửa; phần còn lại của pipeline giữ nguyên.
"""
from __future__ import annotations

from scipy import ndimage
import numpy as np

from . import phantom as P
from .dicom_io import load_series
from .geometry import (
    Implant,
    clearance_to_structure,
    planned_augmentation,
    rasterize_occupancy,
    width_deficit,
    width_profile,
)
from .grid import LabelMap


class StandinRefusedError(RuntimeError):
    """run_case dùng ngưỡng cường độ stand-in (chỉ hợp lệ cho phantom synthetic) trên dữ liệu không đánh dấu synthetic."""


def run_case(dicom_dir, *, min_wall_mm: float, error_budget_mm: float,
             allow_threshold_standin: bool = False, series_uid: str | None = None,
             salt: bytes | None = None) -> dict:
    """Pipeline phantom. Ngưỡng 800/150/450 là stand-in cho phantom, KHÔNG phải ngưỡng lâm sàng.

    Fail closed: dữ liệu không mang dấu synthetic phantom (do ``write_phantom`` ghi) bị từ chối trừ khi
    ``allow_threshold_standin=True`` (chỉ cho test/demo; kết quả khi đó mang data_kind UNVERIFIED_THRESHOLD_STANDIN).
    Dấu synthetic chỉ là rào chắn chống dùng nhầm, không phải cơ chế bảo mật.
    """
    vol = load_series(dicom_dir, series_uid=series_uid, salt=salt)
    synthetic = bool(vol.provenance.get("synthetic_marker"))
    if not synthetic and not allow_threshold_standin:
        raise StandinRefusedError(
            "run_case dùng ngưỡng cường độ cố định (800/150/450) chỉ hợp lệ trên phantom synthetic; "
            "dữ liệu này không có dấu synthetic phantom (intensity_unit="
            f"{vol.provenance.get('intensity_unit')!r}). Truyền allow_threshold_standin=True nếu chỉ là test/demo."
        )
    bone = vol.data > 800
    canal = (vol.data > 150) & (vol.data < 450)
    canal = canal & ~bone
    # bỏ nhiễu lẻ: giữ thành phần liên thông lớn nhất của canal
    lab, n = ndimage.label(canal)
    if n > 1:
        sizes = ndimage.sum(canal, lab, range(1, n + 1))
        canal = lab == (1 + int(np.argmax(sizes)))

    bone_lm = LabelMap.from_volume(bone, vol)
    canal_lm = LabelMap.from_volume(canal, vol)

    imp = Implant(**P.IMPLANT, catalog_ref="SYNTHETIC-4.0x10")
    clr = clearance_to_structure(imp, canal_lm, vol, error_budget_mm=error_budget_mm, structure_name="mandibular_canal")
    prof = width_profile(bone_lm, vol, imp, bl_dir_lps=(1, 0, 0), depths_mm=[0, 1.5, 3, 4.5, 6, 8, 10])
    deficit = width_deficit(prof, imp.diameter_mm, min_wall_mm)

    # Bác sĩ vẽ target (mô phỏng bằng hàm giải tích trên khối ROI của volume — không cấp phát float toàn lưới)
    shape = vol.data.shape
    naive_occ = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=1)
    _, naive = planned_augmentation(naive_occ.union_with(bone_lm), bone_lm, vol)  # đếm theo tâm voxel (để so sánh)
    occ = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=5)
    aug_mask, aug = planned_augmentation(occ.union_with(bone_lm), bone_lm, vol)
    aug["naive_center_sampling_mm3"] = naive["planned_volume_mm3"]

    target = bone.copy()
    target[occ.bbox_slices] |= occ.data >= 0.5
    target_lm = LabelMap.from_volume(target, vol)

    # Đo lại trên xương mục tiêu (before/after)
    prof_after = width_profile(target_lm, vol, imp, bl_dir_lps=(1, 0, 0), depths_mm=[0, 1.5, 3, 4.5, 6, 8, 10])
    deficit_after = width_deficit(prof_after, imp.diameter_mm, min_wall_mm)

    return {
        "case_id": "IVN-SYNTH-001" if synthetic else "IVN-UNVERIFIED-STANDIN",
        "data_kind": "SYNTHETIC_PHANTOM" if synthetic else "UNVERIFIED_THRESHOLD_STANDIN",
        "source": {"cbct": vol.series_uid},
        # "volume" giữ đúng các khóa schema hiện hành (volume_spec, additionalProperties=false);
        # provenance ingest đầy đủ (intensity_unit, skipped_files...) ở khóa riêng chờ Lead mở rộng schema.
        "volume": {"spacing_mm": vol.spacing, "shape_kji": list(shape),
                   **{k: vol.provenance[k] for k in ("n_slices", "frame", "sorted_by", "gray_values")}},
        "_ingest_provenance": vol.provenance,
        "segmentation": {"method": "threshold stand-in (not AI)", "version": "phantom-threshold-v0", "review_status": "n/a synthetic" if synthetic else "UNVERIFIED_THRESHOLD_STANDIN"},
        "implant": {"diameter_mm": imp.diameter_mm, "length_mm": round(imp.length_mm, 3), "catalog_ref": imp.catalog_ref},
        "config": {"min_wall_mm": min_wall_mm, "error_budget_mm": error_budget_mm, "config_source": "DEMO VALUES — not clinical thresholds"},
        "measurements": [clr],
        "width_before": deficit,
        "width_after_target": deficit_after,
        "augmentation": aug,
        "_masks": {"bone": bone, "canal": canal, "target": target, "aug": aug_mask, "vol": vol},
    }
