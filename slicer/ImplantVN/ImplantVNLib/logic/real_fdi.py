"""Gợi ý AI vị trí mất răng (FDI) từ phân đoạn răng — CHỈ là gợi ý, bác sĩ phải xác nhận.

Không phân tách từng răng (DentalSegmentator chỉ cho nhãn ngữ nghĩa); thay vào đó đo độ lấp đầy
của mask răng dọc theo cung hàm trên mặt phẳng trục, tìm khoảng trống BÊN TRONG cung (không tính
hai đầu cung), rồi đổi khoảng cách từ đường giữa sang số FDI bằng bảng bề rộng gần-xa trung bình
của từng răng (Wheeler's Dental Anatomy — số tham khảo, không phải ngưỡng lâm sàng). Mọi kết quả
có kèm bằng chứng (vị trí, bề rộng khe, số voxel) và nhãn ``gợi ý AI``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

SUGGEST_LABEL_VI = "gợi ý AI — bác sĩ phải xác nhận"
# Bề rộng gần-xa trung bình (mm) từ răng cửa giữa ra sau, theo hàm (tham khảo Wheeler).
MESIODISTAL_MM = {
    "lower": (5.0, 5.5, 7.0, 7.0, 7.0, 11.0, 10.5, 10.0),
    "upper": (8.5, 6.5, 7.5, 7.0, 6.5, 10.0, 9.0, 8.5),
}
_MIN_GAP_MM = min(min(v) for v in MESIODISTAL_MM.values())  # khe nhỏ hơn răng nhỏ nhất: không phải mất răng
_BIN_DEG = 2.0


def _fdi(jaw: str, side: str, k: int) -> int:
    quadrant = {("upper", "right"): 1, ("upper", "left"): 2, ("lower", "left"): 3, ("lower", "right"): 4}[(jaw, side)]
    return quadrant * 10 + k + 1


def suggest_edentulous_site(teeth_mask: np.ndarray, affine_ijk_to_lps: np.ndarray, jaw: str) -> Dict[str, Any]:
    """Trả {'ok', 'gaps', 'suggested_fdi', 'evidence_vi'}; không đủ bằng chứng -> suggested_fdi=None (không đoán)."""
    if jaw not in MESIODISTAL_MM:
        raise ValueError(f"jaw phải là 'upper' hoặc 'lower', nhận {jaw!r}")
    mask = np.asarray(teeth_mask, dtype=bool)
    kji = np.argwhere(mask)
    if len(kji) < 1000:
        return {"ok": False, "gaps": [], "suggested_fdi": None,
                "evidence_vi": f"Mask răng quá nhỏ ({len(kji)} voxel): không đủ bằng chứng, không gợi ý."}
    ijk = kji[:, ::-1].astype(float)
    pts = (np.asarray(affine_ijk_to_lps) @ np.c_[ijk, np.ones(len(ijk))].T).T[:, :3]
    xy = pts[:, :2]
    c = xy.mean(axis=0)
    dx, dy = xy[:, 0] - c[0], xy[:, 1] - c[1]
    theta = np.arctan2(dx, -dy)  # 0 = phía trước (đường giữa); âm = bên phải bệnh nhân
    sel = np.abs(theta) < np.deg2rad(135)  # bỏ đầu mút sau của cung
    theta, xy = theta[sel], xy[sel]
    if len(theta) < 1000:
        return {"ok": False, "gaps": [], "suggested_fdi": None, "evidence_vi": "Cung hàm suy biến: không gợi ý."}
    nb = int(round(np.deg2rad(270) / np.deg2rad(_BIN_DEG)))
    ib = np.clip(((theta + np.deg2rad(135)) / np.deg2rad(_BIN_DEG)).astype(int), 0, nb - 1)
    cnt = np.bincount(ib, minlength=nb)
    sx = np.bincount(ib, weights=xy[:, 0], minlength=nb)
    sy = np.bincount(ib, weights=xy[:, 1], minlength=nb)
    occ = np.flatnonzero(cnt > 0)
    cen = np.c_[sx[occ] / cnt[occ], sy[occ] / cnt[occ]]  # trọng tâm mỗi bin góc, theo thứ tự quanh cung
    seg = np.linalg.norm(np.diff(cen, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]  # chiều dài cung (mm) theo polyline thật
    mid_bin = int(np.argmin(np.abs(occ - (nb // 2))))  # bin gần đường giữa nhất
    s_mid = arc[mid_bin]
    gaps: List[Dict[str, Any]] = []
    for n in range(len(occ) - 1):
        if occ[n + 1] - occ[n] <= 1:
            continue  # liên tục
        width = float(np.linalg.norm(cen[n + 1] - cen[n]))
        smid = 0.5 * (arc[n] + arc[n + 1]) - s_mid
        side = "right" if smid < 0 else "left"
        d = abs(smid)
        cum, k = 0.0, None
        for m_, w in enumerate(MESIODISTAL_MM[jaw]):
            if d < cum + w:
                k = m_
                break
            cum += w
        gaps.append({
            "side": side, "width_mm": round(width, 1), "distance_from_midline_mm": round(float(d), 1),
            "suggested_fdi": _fdi(jaw, side, k) if k is not None else None,
            "plausible_missing_tooth": bool(width >= _MIN_GAP_MM),
        })
    cands = [g for g in gaps if g["plausible_missing_tooth"] and g["suggested_fdi"] is not None]
    best = max(cands, key=lambda g: g["width_mm"]) if cands else None
    if best is None:
        ev = (f"Không thấy khe mất răng bên trong cung ({len(gaps)} khe nhỏ hơn răng nhỏ nhất {_MIN_GAP_MM:.1f} mm): "
              "bác sĩ tự chọn vị trí FDI.")
    else:
        ev = (f"Khe rộng {best['width_mm']} mm, cách đường giữa {best['distance_from_midline_mm']} mm về bên "
              f"{'phải' if best['side'] == 'right' else 'trái'} bệnh nhân -> FDI {best['suggested_fdi']} "
              f"({SUGGEST_LABEL_VI}; ước lượng theo bề rộng răng trung bình, sai lệch ±1 răng là khả dĩ).")
    return {"ok": best is not None, "gaps": gaps, "suggested_fdi": best["suggested_fdi"] if best else None,
            "evidence_vi": ev, "label_vi": SUGGEST_LABEL_VI, "voxels": int(len(kji)), "jaw": jaw}
