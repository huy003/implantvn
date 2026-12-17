"""A11-13 (ESTIMATED): dẫn xuất ``CropROI`` tự động từ đầu vào máng (hướng lắp, đường viền, điểm vào implant).

Hướng nhai ``up = -d`` (``d`` = hướng đặt miệng -> mô, như ``insertion``). ``points`` = đường viền máng + điểm
platform các implant + điểm vùng răng chống đỡ (tùy chọn). Độ sâu / vùng đệm lấy từ ``config/presets/ios_crop_ivn.json``
(nhãn ``ivn_default``, cần bác sĩ xác nhận; không tìm thấy giá trị BSR). Crop chỉ dùng khi đóng lưới không crop thất bại
với chẩn đoán đáy phẳng, hoặc khi người gọi đưa ROI tường minh.
"""
from __future__ import annotations

from collections.abc import Iterable as _Iterable, Mapping as _Mapping
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ivn.ios_close import CropROI, IOSCloseError

FLAT_BASE_MARKER = "đáy phẳng không khả thi"
_MAX_DEPTH_SWEEP_STEPS = 10_000
_MIN_DEPTH_STEP_MM = 1e-6


def _crop_pos_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise IOSCloseError(f"{name}: không nhận kiểu bool")
    if isinstance(val, np.ndarray):
        if val.ndim != 0 or val.dtype == bool or val.dtype.kind == "b":
            raise IOSCloseError(f"{name}: cần số thực vô hướng > 0")
        val = val.item()
        if isinstance(val, (bool, np.bool_)):
            raise IOSCloseError(f"{name}: không nhận kiểu bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise IOSCloseError(f"{name}: cần số hữu hạn > 0")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        raise IOSCloseError(f"{name}: vượt phạm vi float64") from None
    if not math.isfinite(out) or out <= 0.0:
        raise IOSCloseError(f"{name}: cần số hữu hạn > 0")
    return out


def _crop_seq_has_bool_or_invalid(obj: Any, *, _depth: int = 0) -> bool:
    if _depth > 8:
        raise IOSCloseError("dữ liệu crop lồng quá sâu")
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            return True
        if obj.dtype == object:
            return any(_crop_seq_has_bool_or_invalid(x, _depth=_depth + 1) for x in obj.flat)
        return False
    if isinstance(obj, (str, bytes, bytearray, memoryview, _Mapping, set, frozenset)):
        raise IOSCloseError("dữ liệu tọa độ crop không nhận chuỗi, dict hoặc tập hợp")
    if isinstance(obj, _Iterable):
        return any(_crop_seq_has_bool_or_invalid(x, _depth=_depth + 1) for x in obj)
    return False


def _crop_float_array(raw: Any, name: str, *, shape_tail: Optional[int] = None) -> np.ndarray:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _Mapping, set, frozenset)):
        raise IOSCloseError(f"{name}: cần mảng số thực hữu hạn (không nhận bool/chuỗi)")
    if not isinstance(raw, np.ndarray) and isinstance(raw, _Iterable) and not isinstance(raw, (list, tuple)):
        raw = [list(r) if (isinstance(r, _Iterable) and not isinstance(r, (str, bytes, np.ndarray))) else r for r in raw]
    if _crop_seq_has_bool_or_invalid(raw):
        raise IOSCloseError(f"{name}: không được chứa giá trị bool")
    try:
        arr = np.asarray(raw)
    except (TypeError, ValueError, OverflowError):
        raise IOSCloseError(f"{name}: không chuyển được sang mảng") from None
    if arr.dtype == bool or arr.dtype.kind == "b":
        raise IOSCloseError(f"{name}: không nhận kiểu bool")
    try:
        f = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise IOSCloseError(f"{name}: không chuyển được sang float64") from None
    if not bool(np.all(np.isfinite(f))):
        raise IOSCloseError(f"{name}: chứa giá trị NaN/Inf")
    if shape_tail is not None:
        if f.size == 0 or f.size % shape_tail != 0:
            raise IOSCloseError(f"{name}: cần kích thước chia hết cho {shape_tail} và khác rỗng")
        if f.ndim not in (1, 2) or (f.ndim == 2 and f.shape[1] != shape_tail) or (f.ndim == 1 and f.shape[0] != shape_tail):
            raise IOSCloseError(f"{name}: sai chiều tọa độ 3D")
    return f


def _strict_crop_json_loads(raw_text: str) -> Dict[str, Any]:
    def _reject_const(_tok: str) -> None:
        raise IOSCloseError("preset crop chứa hằng số JSON bị cấm (NaN/Inf)")

    def _strict_float(tok: str) -> float:
        try:
            v = float(tok)
        except (ValueError, OverflowError):
            raise IOSCloseError("preset crop có số thực tràn float64") from None
        if not math.isfinite(v):
            raise IOSCloseError("preset crop có số thực NaN/Inf")
        return v

    def _strict_int(tok: str) -> int:
        digits = tok.lstrip("+-")
        if len(digits) > 101:
            raise IOSCloseError("preset crop có số nguyên quá lớn")
        v = int(tok)
        if abs(v) > 10**100:
            raise IOSCloseError("preset crop có số nguyên quá lớn")
        return v

    def _no_dup(pairs: list) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if type(k) is not str or k in out:
                raise IOSCloseError("preset crop chứa khóa JSON trùng lặp")
            out[k] = v
        return out

    try:
        obj = json.loads(
            raw_text,
            parse_constant=_reject_const,
            parse_float=_strict_float,
            parse_int=_strict_int,
            object_pairs_hook=_no_dup,
        )
    except IOSCloseError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError):
        raise IOSCloseError("preset crop không phải JSON hợp lệ") from None
    if type(obj) is not dict:
        raise IOSCloseError("preset crop phải là JSON object")
    return obj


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

    def __post_init__(self) -> None:
        if not isinstance(self.preset_source, str) or not self.preset_source.strip():
            raise IOSCloseError("CropPreset.preset_source phải là chuỗi không rỗng")
        if type(self.requires_doctor_confirmation) is not bool:
            raise IOSCloseError("CropPreset.requires_doctor_confirmation phải là bool")
        if not isinstance(self.status, str) or not self.status.strip():
            raise IOSCloseError("CropPreset.status phải là chuỗi không rỗng")
        if not isinstance(self.path, str):
            raise IOSCloseError("CropPreset.path phải là chuỗi")
        d0 = _crop_pos_float(self.depth_mm, "CropPreset.depth_mm")
        buf = _crop_pos_float(self.height_window_buffer_mm, "CropPreset.height_window_buffer_mm")
        object.__setattr__(self, "depth_mm", d0)
        object.__setattr__(self, "height_window_buffer_mm", buf)
        if self.lateral_buffer_mm is not None:
            lat = _crop_pos_float(self.lateral_buffer_mm, "CropPreset.lateral_buffer_mm")
            object.__setattr__(self, "lateral_buffer_mm", lat)
        sweep_triplet = (self.depth_min_mm, self.depth_max_mm, self.depth_step_mm)
        if any(x is not None for x in sweep_triplet):
            if any(x is None for x in sweep_triplet):
                raise IOSCloseError("CropPreset: depth_min_mm, depth_max_mm, depth_step_mm phải cùng có hoặc cùng None")
            lo = _crop_pos_float(self.depth_min_mm, "CropPreset.depth_min_mm")
            hi = _crop_pos_float(self.depth_max_mm, "CropPreset.depth_max_mm")
            st = _crop_pos_float(self.depth_step_mm, "CropPreset.depth_step_mm")
            if not (0.0 < lo <= d0 <= hi) or st < _MIN_DEPTH_STEP_MM:
                raise IOSCloseError(
                    "CropPreset: cần 0 < depth_min_mm <= depth_mm <= depth_max_mm và depth_step_mm >= 1e-6"
                )
            with np.errstate(over="ignore", divide="ignore"):
                n_steps = ((hi - lo) + 2e-9) / st
            if not math.isfinite(n_steps) or n_steps > _MAX_DEPTH_SWEEP_STEPS:
                raise IOSCloseError("CropPreset: depth_step_mm quá nhỏ gây vượt giới hạn bước quét")
            object.__setattr__(self, "depth_min_mm", lo)
            object.__setattr__(self, "depth_max_mm", hi)
            object.__setattr__(self, "depth_step_mm", st)


def default_crop_preset_path() -> Path:
    return Path(__file__).resolve().parents[1] / "config" / "presets" / "ios_crop_ivn.json"


def load_crop_preset(path: Any = None) -> CropPreset:
    if isinstance(path, (bool, np.bool_)):
        raise IOSCloseError("đường dẫn preset crop không nhận bool")
    try:
        p = Path(path) if path is not None else default_crop_preset_path()
        raw_text = p.read_text(encoding="utf-8")
    except (TypeError, OSError, UnicodeDecodeError):
        raise IOSCloseError("không đọc được tệp preset crop") from None
    d = _strict_crop_json_loads(raw_text)
    src = d.get("preset_source")
    if not isinstance(src, str) or not src.strip():
        raise IOSCloseError("preset crop cần preset_source")
    if d.get("requires_doctor_confirmation") is not True:
        raise IOSCloseError("preset crop phải có requires_doctor_confirmation = true")
    status_val = d.get("status", "ESTIMATED")
    if not isinstance(status_val, str) or not status_val.strip():
        raise IOSCloseError("preset crop: status phải là chuỗi không rỗng")
    nums = {
        k: _crop_pos_float(d.get(k), f"preset crop: {k}")
        for k in ("depth_mm", "height_window_buffer_mm")
    }
    lat_flag = d.get("lateral_crop")
    if lat_flag is not None and type(lat_flag) is not bool:
        raise IOSCloseError("preset crop: lateral_crop phải là bool")
    lat = None
    if lat_flag is True:
        lat = _crop_pos_float(d.get("lateral_buffer_mm"), "preset crop: lateral_buffer_mm")
    sw = d.get("depth_sweep_mm")
    lo = hi = st = None
    if sw is not None:
        if type(sw) is not dict:
            raise IOSCloseError("preset crop: depth_sweep_mm phải là object")
        for req_k in ("min", "max", "step"):
            if req_k not in sw:
                raise IOSCloseError("preset crop: depth_sweep_mm cần đủ min, max, step")
        lo = _crop_pos_float(sw["min"], "preset crop: depth_sweep_mm.min")
        hi = _crop_pos_float(sw["max"], "preset crop: depth_sweep_mm.max")
        st = _crop_pos_float(sw["step"], "preset crop: depth_sweep_mm.step")
        if not (0.0 < lo <= nums["depth_mm"] <= hi) or st <= 0.0:
            raise IOSCloseError("preset crop: depth_sweep_mm cần 0 < min <= depth_mm <= max và step > 0")
    return CropPreset(src, True, status_val, nums["depth_mm"],
                      nums["height_window_buffer_mm"], lat, str(p.name), lo, hi, st)


def derive_crop_roi(insertion_direction_lps: Sequence[float], footprint_points_lps: Any,
                    implant_points_lps: Any = None, support_points_lps: Any = None,
                    preset: Optional[CropPreset] = None) -> CropROI:
    if preset is not None and not isinstance(preset, CropPreset):
        raise IOSCloseError("preset phải là CropPreset hoặc None")
    d_arr = _crop_float_array(insertion_direction_lps, "insertion_direction_lps")
    if d_arr.shape != (3,):
        raise IOSCloseError("hướng lắp cho crop: cần vector 3 số khác 0")
    d = d_arr.reshape(3)
    d_norm = float(np.linalg.norm(d))
    if not math.isfinite(d_norm) or d_norm <= 1e-12:
        raise IOSCloseError("hướng lắp cho crop: cần vector 3 số khác 0")
    up = -d / d_norm
    pts = [_crop_float_array(footprint_points_lps, "footprint_points_lps", shape_tail=3).reshape(-1, 3)]
    for extra_name, extra in (("implant_points_lps", implant_points_lps), ("support_points_lps", support_points_lps)):
        if extra is not None:
            pts.append(_crop_float_array(extra, extra_name, shape_tail=3).reshape(-1, 3))
    allp = np.vstack(pts)
    if not np.all(np.isfinite(allp)):
        raise IOSCloseError("điểm crop phải hữu hạn")
    pr = preset if preset is not None else load_crop_preset()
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
    if not isinstance(preset, CropPreset):
        raise IOSCloseError("depth_sweep cần CropPreset hợp lệ")
    d0 = _crop_pos_float(preset.depth_mm, "depth_mm")
    if preset.depth_step_mm is None:
        if preset.depth_min_mm is not None or preset.depth_max_mm is not None:
            raise IOSCloseError("depth_sweep: thiếu depth_step_mm khi có depth_min_mm/depth_max_mm")
        return [d0]
    if preset.depth_min_mm is None or preset.depth_max_mm is None:
        raise IOSCloseError("depth_sweep: cần đủ depth_min_mm và depth_max_mm")
    lo = _crop_pos_float(preset.depth_min_mm, "depth_min_mm")
    hi = _crop_pos_float(preset.depth_max_mm, "depth_max_mm")
    st = _crop_pos_float(preset.depth_step_mm, "depth_step_mm")
    if not (0.0 < lo <= d0 <= hi) or st < _MIN_DEPTH_STEP_MM:
        raise IOSCloseError(
            "depth_sweep: cần 0 < depth_min_mm <= depth_mm <= depth_max_mm và depth_step_mm >= 1e-6"
        )
    with np.errstate(over="ignore", divide="ignore"):
        max_steps = ((hi - lo) + 2e-9) / st
    if not math.isfinite(max_steps) or max_steps > _MAX_DEPTH_SWEEP_STEPS:
        raise IOSCloseError("depth_sweep: depth_step_mm quá nhỏ gây vượt giới hạn bước quét")
    if lo == hi:
        return [d0]
    out = [d0]
    for k in range(1, _MAX_DEPTH_SWEEP_STEPS + 2):
        added = False
        for d in (d0 - k * st, d0 + k * st):
            if lo - 1e-9 <= d <= hi + 1e-9:
                out.append(float(d))
                added = True
        if not added:
            return out
    raise IOSCloseError("depth_sweep vượt giới hạn bước quét an toàn")


def rim_up(vertices: Any, faces: Any, up_hint_lps: Sequence[float]) -> Optional[np.ndarray]:
    """Pháp tuyến mặt phẳng khớp nhất của vành hở lớn nhất của scan (hướng về phía ``up_hint``), hoặc None nếu lưới kín.

    Vành hở của scan IOS (đáy mở) gần như phẳng theo trục riêng của nó; mặt cắt vuông góc trục này không cắt vành, còn mặt cắt
    vuông góc trục nhai lấy từ CBCT (lệch tới ~16 độ trên scan hàm dưới thật) cắt qua vành và sinh vòng hỗn hợp (K28)."""
    from ivn.ios_close import _weld_exact, boundary_loops

    v_in = _crop_float_array(vertices, "vertices", shape_tail=3).reshape(-1, 3)
    if faces is None or isinstance(faces, (bool, np.bool_, str, bytes, bytearray, memoryview, _Mapping, set, frozenset)):
        raise IOSCloseError("faces không hợp lệ")
    if _crop_seq_has_bool_or_invalid(faces):
        raise IOSCloseError("faces không được chứa bool")
    try:
        f_raw = np.asarray(faces)
        if f_raw.dtype == bool or f_raw.dtype.kind not in "iu":
            raise IOSCloseError("faces phải là số nguyên")
        f_in = np.asarray(f_raw, dtype=np.int64)
    except IOSCloseError:
        raise
    except (TypeError, ValueError, OverflowError):
        raise IOSCloseError("faces không hợp lệ") from None
    if f_in.ndim != 2 or f_in.shape[1] != 3:
        raise IOSCloseError("faces phải có shape (M, 3)")
    if f_in.shape[0] > 0:
        if v_in.shape[0] < 1 or int(f_in.min()) < 0 or int(f_in.max()) >= v_in.shape[0]:
            raise IOSCloseError("chỉ số đỉnh trong faces nằm ngoài phạm vi vertices")
    hint = _crop_float_array(up_hint_lps, "up_hint_lps")
    if hint.shape != (3,):
        raise IOSCloseError("up_hint_lps cần đúng 3 số thực")
    if f_in.shape[0] == 0:
        return None
    v, f, _ = _weld_exact(v_in, f_in)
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
    return ax if float(ax @ hint) >= 0.0 else -ax


def crop_plan(up_lps: Sequence[float], preset: CropPreset, vertices: Any = None, faces: Any = None) -> list:
    """Kế hoạch thử ``(nhãn, up_unit, độ_sâu)``: với mỗi độ sâu (xem :func:`depth_sweep`) thử pháp tuyến nhai (``up_lps``, CBCT) rồi
    pháp tuyến vành hở của scan (nếu lệch > 1 độ). ESTIMATED; ứng viên đầu tiên đóng được không tự cắt thắng."""
    up_arr = _crop_float_array(up_lps, "up_lps")
    if up_arr.shape != (3,):
        raise IOSCloseError("up_lps cần vector 3 số khác 0")
    up = up_arr.reshape(3)
    n_up = float(np.linalg.norm(up))
    if not math.isfinite(n_up) or n_up <= 1e-12:
        raise IOSCloseError("up_lps cần vector 3 số khác 0")
    up = up / n_up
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
