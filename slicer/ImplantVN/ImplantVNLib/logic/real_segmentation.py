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
    res = run_segmentation(vol, cfg, runner_fn=runner_fn)
    masks = {}
    for name, lm in res.labels.items():
        key = LABEL_TO_MASK_KEY.get(name)
        if key is None:
            raise SegmentationUnavailable(f"Nhãn lạ từ DentalSegmentator: {name!r} (từ chối, không đoán).")
        masks[key] = np.asarray(lm.data, dtype=bool)
    save_segmentation(bdir, masks, {
        "source": SEG_SOURCE_VI, "review_status": res.metadata.get("review_status"), "model_version": res.model_version,
        "device_used": res.device_used, "runtime_seconds": res.runtime_seconds,
        "voxels": {k: int(v.sum()) for k, v in masks.items()},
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
