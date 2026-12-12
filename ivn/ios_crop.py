"""A11-13 (ESTIMATED): dẫn xuất ``CropROI`` tự động từ đầu vào máng (hướng lắp, đường viền, điểm vào implant).

Hướng nhai ``up = -d`` (``d`` = hướng đặt miệng -> mô, như ``insertion``). ``points`` = đường viền máng + điểm
platform các implant + điểm vùng răng chống đỡ (tùy chọn). Độ sâu / vùng đệm lấy từ ``config/presets/ios_crop_ivn.json``
(nhãn ``ivn_default``, cần bác sĩ xác nhận; không tìm thấy giá trị BSR). Crop chỉ dùng khi đóng lưới không crop thất bại
với chẩn đoán đáy phẳng, hoặc khi người gọi đưa ROI tường minh.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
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
    depth_min_mm: Optional[float] = None     # A11-20: khoảng quét độ sâu khi mặt cắt chạm vành hở / tự cắt (None = không quét)
    depth_max_mm: Optional[float] = None
    depth_step_mm: Optional[float] = None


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
    sw = d.get("depth_sweep_mm")
    lo = hi = st = None
    if sw is not None:
        try:
            lo, hi, st = float(sw["min"]), float(sw["max"]), float(sw["step"])
        except (KeyError, TypeError, ValueError) as exc:
            raise IOSCloseError("preset crop: depth_sweep_mm cần min, max, step là số") from exc
        if not all(math.isfinite(x) for x in (lo, hi, st)) or not (0.0 < lo <= nums["depth_mm"] <= hi) or st <= 0.0:
            raise IOSCloseError("preset crop: depth_sweep_mm cần 0 < min <= depth_mm <= max và step > 0")
    return CropPreset(src, True, str(d.get("status", "ESTIMATED")), nums["depth_mm"],
                      nums["height_window_buffer_mm"], lat, str(p.name), lo, hi, st)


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


# --------------------------------------------------------------------------------------------------------------------
# A11-20: ứng viên mặt cắt (pháp tuyến x độ sâu) + đóng có quét
# --------------------------------------------------------------------------------------------------------------------

def depth_sweep(preset: CropPreset) -> list:
    """Độ sâu thử theo thứ tự: độ sâu preset trước, rồi xa dần (sâu hơn/nông hơn xen kẽ) trong khoảng của preset."""
    d0 = preset.depth_mm
    if preset.depth_step_mm is None:
        return [d0]
    out = [d0]
    k = 1
    while True:
        added = False
        for d in (d0 - k * preset.depth_step_mm, d0 + k * preset.depth_step_mm):
            if preset.depth_min_mm - 1e-9 <= d <= preset.depth_max_mm + 1e-9:
                out.append(float(d))
                added = True
        if not added:
            return out
        k += 1


def rim_up(vertices: Any, faces: Any, up_hint_lps: Sequence[float]) -> Optional[np.ndarray]:
    """Pháp tuyến mặt phẳng khớp nhất của vành hở lớn nhất của scan (hướng về phía ``up_hint``), hoặc None nếu lưới kín.

    Vành hở của scan IOS (đáy mở) gần như phẳng theo trục riêng của nó; mặt cắt vuông góc trục này không cắt vành, còn mặt cắt
    vuông góc trục nhai lấy từ CBCT (lệch tới ~16 độ trên scan hàm dưới thật) cắt qua vành và sinh vòng hỗn hợp (K28)."""
    from ivn.ios_close import _weld_exact, boundary_loops

    v, f, _ = _weld_exact(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64))
    loops = boundary_loops(f, v.shape[0])
    if not loops:
        return None
    lp = max(loops, key=len)
    if len(lp) < 20:
        return None
    pts = v[lp]
    ax = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)[2][2]
    if not np.all(np.isfinite(ax)):
        return None
    ax = ax / float(np.linalg.norm(ax))
    hint = np.asarray(up_hint_lps, dtype=np.float64)
    return ax if float(ax @ hint) >= 0.0 else -ax


def crop_plan(up_lps: Sequence[float], preset: CropPreset, vertices: Any = None, faces: Any = None) -> list:
    """Kế hoạch thử ``(nhãn, up_unit, độ_sâu)``: với mỗi độ sâu (xem :func:`depth_sweep`) thử pháp tuyến nhai (``up_lps``, CBCT) rồi
    pháp tuyến vành hở của scan (nếu lệch > 1 độ). ESTIMATED; ứng viên đầu tiên đóng được không tự cắt thắng."""
    up = np.asarray(up_lps, dtype=np.float64).reshape(-1)
    up = up / float(np.linalg.norm(up))
    normals = [("occlusal", up)]
    if vertices is not None and faces is not None:
        ru = rim_up(vertices, faces, up)
        if ru is not None and float(ru @ up) < math.cos(math.radians(1.0)):
            normals.append(("rim", ru))
    return [(f"{name}@{depth:g}", nrm, float(depth)) for depth in depth_sweep(preset) for name, nrm in normals]


def crop_candidates(up_lps: Sequence[float], points_lps: Any, preset: CropPreset, vertices: Any = None, faces: Any = None,
                    implant_points_lps: Any = None) -> list:
    """``[(nhãn, CropROI)]`` từ :func:`crop_plan` với cùng một tập điểm ROI."""
    return [(label, replace(derive_crop_roi(-nrm, points_lps, implant_points_lps, preset=preset), depth_mm=depth))
            for label, nrm, depth in crop_plan(up_lps, preset, vertices, faces)]


def close_with_crop_search(candidates: Sequence, close_fn, *, max_attempts: Optional[int] = None):
    """Thử lần lượt ``(nhãn, item)`` (``item`` thường là ``CropROI``); ``close_fn(item) -> (v, f, report_dict)`` raise ``IOSCloseError``
    khi không đóng được an toàn. Trả ``(v, f, report_dict, item, attempts)`` của ứng viên đầu tiên đạt (0 tự cắt thêm do ``close_fn``
    kiểm); không ứng viên nào đạt -> ``IOSCloseError`` (fail closed) kèm tóm tắt các lần thử."""
    attempts = []
    for label, item in list(candidates)[: max_attempts]:
        try:
            v, f, rep = close_fn(item)
        except IOSCloseError as exc:
            attempts.append({"candidate": label, "ok": False, "reason": str(exc)[:110]})
            continue
        attempts.append({"candidate": label, "ok": True})
        return v, f, rep, item, attempts
    raise IOSCloseError("không có mặt cắt crop nào đóng được không tự cắt (fail closed): "
                        + "; ".join(f"{a['candidate']}: {a['reason']}" for a in attempts))
