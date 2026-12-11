"""A11-13 (ESTIMATED): dẫn xuất ``CropROI`` tự động từ đầu vào máng (hướng lắp, đường viền, điểm vào implant).

Hướng nhai ``up = -d`` (``d`` = hướng đặt miệng -> mô, như ``insertion``). ``points`` = đường viền máng + điểm
platform các implant + điểm vùng răng chống đỡ (tùy chọn). Độ sâu / vùng đệm lấy từ ``config/presets/ios_crop_ivn.json``
(nhãn ``ivn_default``, cần bác sĩ xác nhận; không tìm thấy giá trị BSR). Crop chỉ dùng khi đóng lưới không crop thất bại
với chẩn đoán đáy phẳng, hoặc khi người gọi đưa ROI tường minh.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ivn.ios_close import CropROI, IOSCloseError

FLAT_BASE_MARKER = "đáy phẳng không khả thi"


@dataclass(frozen=True)
class CropPreset:
    preset_source: str
    requires_doctor_confirmation: bool
    status: str
    depth_mm: float
    height_window_buffer_mm: float
    lateral_buffer_mm: Optional[float]
    path: str


def default_crop_preset_path() -> Path:
    return Path(__file__).resolve().parents[1] / "config" / "presets" / "ios_crop_ivn.json"


def load_crop_preset(path: Any = None) -> CropPreset:
    p = Path(path) if path is not None else default_crop_preset_path()
    d = json.loads(p.read_text(encoding="utf-8"))
    src = d.get("preset_source")
    if not isinstance(src, str) or not src.strip():
        raise IOSCloseError("preset crop cần preset_source")
    if d.get("requires_doctor_confirmation") is not True:
        raise IOSCloseError("preset crop phải có requires_doctor_confirmation = true")
    nums = {}
    for k in ("depth_mm", "height_window_buffer_mm"):
        x = d.get(k)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
            raise IOSCloseError(f"preset crop: {k} cần số hữu hạn > 0")
        nums[k] = float(x)
    lat = None
    if d.get("lateral_crop"):
        x = d.get("lateral_buffer_mm")
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
            raise IOSCloseError("preset crop: lateral_buffer_mm cần số hữu hạn > 0")
        lat = float(x)
    return CropPreset(src, True, str(d.get("status", "ESTIMATED")), nums["depth_mm"],
                      nums["height_window_buffer_mm"], lat, str(p.name))


def derive_crop_roi(insertion_direction_lps: Sequence[float], footprint_points_lps: Any,
                    implant_points_lps: Any = None, support_points_lps: Any = None,
                    preset: Optional[CropPreset] = None) -> CropROI:
    d = np.asarray(insertion_direction_lps, dtype=np.float64).reshape(-1)
    if d.shape != (3,) or not np.all(np.isfinite(d)) or float(np.linalg.norm(d)) <= 0.0:
        raise IOSCloseError("hướng lắp cho crop: cần vector 3 số khác 0")
    up = -d / float(np.linalg.norm(d))
    pts = [np.asarray(footprint_points_lps, dtype=np.float64).reshape(-1, 3)]
    for extra in (implant_points_lps, support_points_lps):
        if extra is not None:
            pts.append(np.asarray(extra, dtype=np.float64).reshape(-1, 3))
    allp = np.vstack(pts)
    if not np.all(np.isfinite(allp)):
        raise IOSCloseError("điểm crop phải hữu hạn")
    pr = preset or load_crop_preset()
    return CropROI(tuple(float(x) for x in up), pr.depth_mm, allp, pr.height_window_buffer_mm, pr.lateral_buffer_mm)


def crop_provenance(roi: CropROI, preset: CropPreset, trigger: str) -> Dict[str, Any]:
    return {
        "status": "ESTIMATED", "trigger": trigger, "preset_source": preset.preset_source,
        "requires_doctor_confirmation": True, "preset_file": preset.path,
        "depth_mm": float(roi.depth_mm), "height_window_buffer_mm": float(roi.buffer_mm),
        "lateral_buffer_mm": roi.lateral_buffer_mm, "up_lps": list(roi.up_lps),
        "n_roi_points": 0 if roi.points_lps is None else int(len(np.asarray(roi.points_lps))),
    }


def provenance_text(prov: Dict[str, Any]) -> str:
    lat = prov.get("lateral_buffer_mm")
    depth = prov.get("depth_mm")
    return (f"Crop IOS (ESTIMATED, {prov.get('preset_source', 'caller')}, cần bác sĩ xác nhận; "
            f"kích hoạt: {prov.get('trigger', '?')})"
            + (f": sâu {depth:g} mm" if depth else "") + (f", hộp bên ±{lat:g} mm" if lat else ""))
