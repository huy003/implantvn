"""Buoc 3 cho ca THAT: DentalSegmentator (AI) qua ``ivn.seg_runner``, luu mask vao bundle.

Chay NGOAI Slicer (can torch + nnunetv2 + weights CC BY 4.0), ket qua doc lai o UI qua
``seg.npz`` trong thu muc bundle (cung manifest sha256). Mask luon la ``draft_ai`` -> can bac si duyet.
Khong co xoang (DentalSegmentator khong phan doan xoang): RBH chung nhan = UNKNOWN (K11h, phuong an A).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .real_sample import RealSampleBundle, RealSampleError, load_real_bundle, real_bundle_dir

SEG_SOURCE_VI = "DentalSegmentator (AI, cần bác sĩ duyệt)"
SEG_DATASET = "Dataset112_DentalSegmentator_v100"
SEG_FILES = ("seg.npz", "seg_meta.json")
# nhan DentalSegmentator -> khoa mask trong bundle (khop SEGMENT_SPECS cua demo_case)
LABEL_TO_MASK_KEY: Dict[str, str] = {
    "maxilla_upper_skull": "maxilla_skull",
    "mandible": "mandible",
    "upper_teeth": "upper_teeth",
    "lower_teeth": "lower_teeth",
    "mandibular_canal": "mandibular_canal",
}


# Giới hạn bộ nhớ (không phải ngưỡng lâm sàng): CBCT > 20 triệu voxel làm nnU-Net bị OOM trên máy 16 GB dùng chung.
# Weights DentalSegmentator vốn chạy ở ~0.43/0.31/0.43 mm nên hạ về 0.4 mm đẳng hướng gần với bước gốc của mô hình.
MAX_DIRECT_VOXELS = 20_000_000
RESAMPLE_SPACING_MM = 0.4


def _downsample_volume(vol: Any, target_mm: float):
    from scipy import ndimage
    from ivn.geom.dicom_io import Volume

    shape = vol.data.shape
    sp_kji = (float(vol.spacing[2]), float(vol.spacing[1]), float(vol.spacing[0]))
    new_shape = tuple(max(2, int(round(n * s / target_mm))) for n, s in zip(shape, sp_kji))
    data = ndimage.zoom(np.asarray(vol.data, np.float32), [m / n for m, n in zip(new_shape, shape)],
                        order=1, grid_mode=True, mode="nearest")
    aff = np.array(vol.affine, float)
    new_aff = aff.copy()
    # grid_mode=True: mép voxel căn nhau -> bước mới = bước cũ x f, gốc dịch (f-1)/2 voxel cũ
    for ax_ijk, ax_kji in ((0, 2), (1, 1), (2, 0)):
        f = shape[ax_kji] / data.shape[ax_kji]
        new_aff[:3, ax_ijk] = aff[:3, ax_ijk] * f
        new_aff[:3, 3] = new_aff[:3, 3] + aff[:3, ax_ijk] * (f - 1.0) * 0.5
    sp_new = tuple(float(np.linalg.norm(new_aff[:3, i])) for i in range(3))
    nv = Volume(data=data, affine=new_aff, spacing=sp_new, series_uid=vol.series_uid,
                provenance={"source": "real_sample_bundle", "resampled_for_memory_mm": target_mm})
    return nv, shape


def _upsample_mask(mask: np.ndarray, shape_orig) -> np.ndarray:
    from scipy import ndimage

    out = ndimage.zoom(mask.astype(np.uint8), [o / n for o, n in zip(shape_orig, mask.shape)],
                       order=0, grid_mode=True, mode="nearest")
    if out.shape != tuple(shape_orig):
        raise SegmentationUnavailable(f"Phóng lại mask sai kích thước {out.shape} != {tuple(shape_orig)}")
    return out.astype(bool)


class SegmentationUnavailable(RealSampleError):
    """Thieu may phan doan / weights: Buoc 3 giu khoa (fail-closed)."""


def _segmentator_paths(seg_home: Path) -> Dict[str, Path]:
    exe = Path(seg_home) / "venv" / "bin" / "nnUNetv2_predict"
    results = Path(seg_home) / "nnUNet_results"
    if not exe.is_file():
        raise SegmentationUnavailable(f"Chưa cài nnU-Net: thiếu {exe} (xem docs/RUNBOOK_SLICER.md, mục DentalSegmentator).")
    if not (results / SEG_DATASET).is_dir():
        raise SegmentationUnavailable(f"Chưa có weights {SEG_DATASET} trong {results} (Zenodo 10829675, CC BY 4.0).")
    return {"exe": exe, "results": results}


def run_real_segmentation(case_key: str, *, seg_home: Path, device: str = "cpu", runner_fn: Any = None) -> Dict[str, Any]:
    from ivn.geom.dicom_io import Volume
    from ivn.seg_runner import SegRunnerConfig, run_segmentation

    bdir = real_bundle_dir(case_key)
    bundle = load_real_bundle(bdir)
    cache = Path(bdir) / "seg_cache"
    if runner_fn is None:
        paths = _segmentator_paths(Path(seg_home))
        cfg = SegRunnerConfig(
            device=device, backend="nnunet_cli", cache_dir=cache,
            model_version="DentalSegmentator@Zenodo10829675-v100",
            executable_path=paths["exe"], model_dir=paths["results"], dataset_name=SEG_DATASET,
            timeout_seconds=6 * 3600.0,
        )
    else:  # test: runner giả
        cfg = SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=cache, model_version="fake", dataset_name=SEG_DATASET)
    vol = Volume(
        data=np.asarray(bundle.volume_data, dtype=np.float32), affine=np.asarray(bundle.volume_affine_lps, float),
        spacing=tuple(float(s) for s in bundle.meta["spacing_mm"]), series_uid=bundle.case_id,
        provenance={"source": "real_sample_bundle"},
    )
    big = vol.data.size > MAX_DIRECT_VOXELS
    run_vol, shape_orig = (vol, None)
    if big:
        run_vol, shape_orig = _downsample_volume(vol, RESAMPLE_SPACING_MM)
    res = run_segmentation(run_vol, cfg, runner_fn=runner_fn)
    masks = {}
    for name, lm in res.labels.items():
        key = LABEL_TO_MASK_KEY.get(name)
        if key is None:
            raise SegmentationUnavailable(f"Nhãn lạ từ DentalSegmentator: {name!r} (từ chối, không đoán).")
        m = np.asarray(lm.data, dtype=bool)
        masks[key] = _upsample_mask(m, shape_orig) if big else m
    save_segmentation(bdir, masks, {
        "source": SEG_SOURCE_VI, "review_status": res.metadata.get("review_status"), "model_version": res.model_version,
        "device_used": res.device_used, "runtime_seconds": res.runtime_seconds,
        "voxels": {k: int(v.sum()) for k, v in masks.items()},
        "input_resampled_mm": RESAMPLE_SPACING_MM if big else None,
        "sinus": "KHÔNG có (DentalSegmentator không phân đoạn xoang) — RBH chứng nhận = UNKNOWN",
    })
    return json.loads((Path(bdir) / "seg_meta.json").read_text(encoding="utf-8"))


def save_segmentation(bundle_dir: Path, masks: Dict[str, np.ndarray], meta: Dict[str, Any]) -> None:
    d = Path(bundle_dir)
    np.savez_compressed(d / "seg.npz", **{f"mask__{k}": np.asarray(v, bool) for k, v in masks.items()})
    (d / "seg_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    man_path = d / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    for n in SEG_FILES:
        man["sha256"][n] = hashlib.sha256((d / n).read_bytes()).hexdigest()
    man_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")


def load_segmentation(bundle_dir: Path) -> Optional[Dict[str, Any]]:
    """None nếu chưa có phân đoạn; sai sha256 -> raise (không lặng lẽ bỏ qua)."""
    d = Path(bundle_dir)
    if not (d / "seg.npz").is_file():
        return None
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    for n in SEG_FILES:
        h = hashlib.sha256((d / n).read_bytes()).hexdigest()
        if man["sha256"].get(n) != h:
            raise RealSampleError(f"Phân đoạn ca thật {d}: sai sha256 ở {n}")
    with np.load(d / "seg.npz", allow_pickle=False) as npz:
        masks = {k[len("mask__"):]: npz[k].astype(bool) for k in npz.files}
    return {"masks": masks, "meta": json.loads((d / "seg_meta.json").read_text(encoding="utf-8"))}
