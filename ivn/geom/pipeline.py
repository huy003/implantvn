"""End-to-end geometry pipeline trên một series: ingest -> mask -> đo -> deficit -> graft -> case JSON.

Segmentation ở đây là THRESHOLD trên phantom, đứng thay cho model AI. Trên CBCT thật,
bước này là DentalSegmentator/nnU-Net + bác sĩ sửa; phần còn lại của pipeline giữ nguyên.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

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


def run_case(dicom_dir, *, min_wall_mm: float, error_budget_mm: float) -> dict:
    vol = load_series(dicom_dir)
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

    # Bác sĩ vẽ target (mô phỏng bằng hàm giải tích trên lưới thật của volume)
    shape = vol.data.shape
    x, y, z = P.voxel_world(vol.affine, shape)
    naive_target_lm = LabelMap.from_volume(bone | P.graft_region_fn(x, y, z), vol)
    _, naive = planned_augmentation(naive_target_lm, bone_lm, vol)  # đếm theo tâm voxel (để so sánh)
    occ = rasterize_occupancy(P.graft_region_fn, vol, P.GRAFT_BBOX, supersample=5)
    aug_mask, aug = planned_augmentation(
        np.maximum(bone.astype(np.float32), occ),
        bone_lm,
        vol,
        target_affine=vol.affine.copy(),
    )
    aug["naive_center_sampling_mm3"] = naive["planned_volume_mm3"]
    target = bone | (occ >= 0.5)
    target_lm = LabelMap.from_volume(target, vol)

    # Đo lại trên xương mục tiêu (before/after)
    prof_after = width_profile(target_lm, vol, imp, bl_dir_lps=(1, 0, 0), depths_mm=[0, 1.5, 3, 4.5, 6, 8, 10])
    deficit_after = width_deficit(prof_after, imp.diameter_mm, min_wall_mm)

    return {
        "case_id": "IVN-SYNTH-001",
        "data_kind": "SYNTHETIC_PHANTOM",
        "source": {"cbct": vol.series_uid},
        "volume": {"spacing_mm": vol.spacing, "shape_kji": list(shape), **vol.provenance},
        "segmentation": {"method": "threshold stand-in (not AI)", "version": "phantom-threshold-v0", "review_status": "n/a synthetic"},
        "implant": {"diameter_mm": imp.diameter_mm, "length_mm": round(imp.length_mm, 3), "catalog_ref": imp.catalog_ref},
        "config": {"min_wall_mm": min_wall_mm, "error_budget_mm": error_budget_mm, "config_source": "DEMO VALUES — not clinical thresholds"},
        "measurements": [clr],
        "width_before": deficit,
        "width_after_target": deficit_after,
        "augmentation": aug,
        "_masks": {"bone": bone, "canal": canal, "target": target, "aug": aug_mask, "vol": vol},
    }
