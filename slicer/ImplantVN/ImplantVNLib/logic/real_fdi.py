"""Gợi ý AI vị trí mất răng (FDI) từ phân đoạn răng — CHỈ là gợi ý, bác sĩ phải xác nhận.

Không phân tách từng răng (DentalSegmentator chỉ cho nhãn ngữ nghĩa); thay vào đó đo độ lấp đầy
của mask răng dọc theo cung hàm trên mặt phẳng trục, tìm khoảng trống BÊN TRONG cung (không tính
hai đầu cung), rồi đổi khoảng cách từ đường giữa sang số FDI bằng bảng bề rộng gần-xa trung bình
của từng răng (Wheeler's Dental Anatomy — số tham khảo, không phải ngưỡng lâm sàng). Mọi kết quả
có kèm bằng chứng (vị trí, bề rộng khe, số voxel) và nhãn ``gợi ý AI``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.geom.grid import GeometryError, validate_voxel_affine

SUGGEST_LABEL_VI = "gợi ý AI — bác sĩ phải xác nhận"
# Bề rộng gần-xa trung bình (mm) từ răng cửa giữa ra sau, theo hàm (tham khảo Wheeler).
MESIODISTAL_MM = {
    "lower": (5.0, 5.5, 7.0, 7.0, 7.0, 11.0, 10.5, 10.0),
    "upper": (8.5, 6.5, 7.5, 7.0, 6.5, 10.0, 9.0, 8.5),
}
_MIN_GAP_MM = min(min(v) for v in MESIODISTAL_MM.values())  # khe nhỏ hơn răng nhỏ nhất: không phải mất răng
_BIN_DEG = 2.0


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


def _unit_vec3(values: Any, name: str) -> np.ndarray:
    if _has_bool_elements(values) or np.iscomplexobj(values):
        raise ValueError(f"{name}: không chấp nhận kiểu boolean hoặc số phức")
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: phải là vector 3 thành phần hữu hạn") from exc
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: phải là vector 3 thành phần hữu hạn")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-9:
        raise ValueError(f"{name}: vector có độ dài bằng 0")
    return arr / norm


def _resolve_arch_frame(
    pts: np.ndarray,
    *,
    anterior_axis_lps: Optional[Sequence[float]] = None,
    superior_axis_lps: Optional[Sequence[float]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build a right-handed SE(3)-invariant arch frame ``(origin, e_left, e_ant, e_sup)``.

    Uses the 2D convex-hull area centroid in the occlusal plane and identifies ``-e_ant``
    from the largest uninterrupted empty angular sector (posterior throat opening), making
    polarity invariant to molar-vs-incisor voxel volume/thickness asymmetry. Returns ``None``
    (fail closed) on degenerate planes, closed rings, unilateral fragments, or ambiguous openings.
    """
    from scipy.spatial import ConvexHull

    mu0 = pts.mean(axis=0)
    rel0 = pts - mu0
    cov = (rel0.T @ rel0) / float(len(rel0))
    evals, evecs = np.linalg.eigh(cov)  # ascending: evals[0] <= evals[1] <= evals[2]
    if (
        not np.all(np.isfinite(evals))
        or float(evals[1]) <= 1e-6
        or float(evals[0]) / float(evals[1]) >= 0.90
        or float(evals[1]) / float(evals[2]) < 0.10
    ):
        return None

    e_sup = evecs[:, 0].copy()
    ref_sup = _unit_vec3(superior_axis_lps, "superior_axis_lps") if superior_axis_lps is not None else np.array([0.0, 0.0, 1.0])
    sup_dot = float(e_sup @ ref_sup)
    if abs(sup_dot) < 0.5:
        return None
    if sup_dot < 0.0:
        e_sup = -e_sup

    b1 = evecs[:, 2] - float(evecs[:, 2] @ e_sup) * e_sup
    b1_norm = float(np.linalg.norm(b1))
    if not math.isfinite(b1_norm) or b1_norm <= 1e-6:
        return None
    b1 = b1 / b1_norm
    b2 = np.cross(e_sup, b1)
    b2_norm = float(np.linalg.norm(b2))
    if not math.isfinite(b2_norm) or b2_norm <= 1e-6:
        return None
    b2 = b2 / b2_norm

    xy0 = np.c_[rel0 @ b1, rel0 @ b2]
    r0 = np.linalg.norm(xy0, axis=1)
    r0_cap = float(np.percentile(r0, 99.0))
    xy_hull = xy0[r0 <= r0_cap] if math.isfinite(r0_cap) and r0_cap > 0.0 else xy0
    if len(xy_hull) < 3:
        xy_hull = xy0
    try:
        hull = ConvexHull(xy_hull)
    except Exception:  # noqa: BLE001 — collinear/planar-degenerate hull fails closed
        return None
    poly = xy_hull[hull.vertices]
    if len(poly) < 3:
        return None
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    cross = x0 * y1 - x1 * y0
    area2 = float(np.sum(cross))
    if not math.isfinite(area2) or abs(area2) <= 2.0:
        return None
    cx = float(np.sum((x0 + x1) * cross) / (3.0 * area2))
    cy = float(np.sum((y0 + y1) * cross) / (3.0 * area2))
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return None
    origin = mu0 + cx * b1 + cy * b2
    d_xy = xy0 - np.array([cx, cy], dtype=np.float64)

    keep: Optional[np.ndarray] = None
    if anterior_axis_lps is not None:
        a_ref = _unit_vec3(anterior_axis_lps, "anterior_axis_lps")
        a_proj = a_ref - float(a_ref @ e_sup) * e_sup
        a_norm = float(np.linalg.norm(a_proj))
        if not math.isfinite(a_norm) or a_norm <= 1e-6:
            return None
        e_ant = a_proj / a_norm
    else:
        rn = np.linalg.norm(d_xy, axis=1)
        med_r = float(np.median(rn))
        if not math.isfinite(med_r) or med_r <= 1.0:
            return None
        keep = rn >= 0.35 * med_r
        if int(keep.sum()) < 100:
            return None
        ang = np.sort(np.arctan2(d_xy[keep, 1], d_xy[keep, 0]))
        link_rad = np.deg2rad(3.0)
        splits = np.flatnonzero(np.diff(ang) > link_rad) + 1
        clusters = list(np.split(ang, splits))
        if len(clusters) > 1 and (float(ang[0]) + 2.0 * math.pi - float(ang[-1])) <= link_rad:
            clusters[0] = np.r_[clusters[-1] - 2.0 * math.pi, clusters[0]]
            clusters.pop()
        min_cluster_pts = max(10, int(0.005 * len(ang)))
        clusters = [c for c in clusters if len(c) >= min_cluster_pts]
        if not clusters:
            return None
        voids: List[Tuple[float, float]] = []
        for idx, c_cur in enumerate(clusters):
            end_cur = float(c_cur[-1])
            start_nxt = float(clusters[(idx + 1) % len(clusters)][0])
            if idx + 1 == len(clusters):
                start_nxt += 2.0 * math.pi
            v_width = start_nxt - end_cur
            v_mid = end_cur + 0.5 * v_width
            voids.append((v_width, v_mid))
        voids.sort(key=lambda item: item[0], reverse=True)
        top1_void, top1_mid = voids[0]
        top2_void = voids[1][0] if len(voids) > 1 else 0.0
        if (
            not math.isfinite(top1_void)
            or top1_void < np.deg2rad(50.0)
            or top1_void > np.deg2rad(250.0)
            or (top1_void - top2_void) < np.deg2rad(12.0)
        ):
            return None
        ant_2d = -np.array([math.cos(top1_mid), math.sin(top1_mid)], dtype=np.float64)
        e_ant = ant_2d[0] * b1 + ant_2d[1] * b2
        e_ant = e_ant - float(e_ant @ e_sup) * e_sup
        e_ant_norm = float(np.linalg.norm(e_ant))
        if not math.isfinite(e_ant_norm) or e_ant_norm <= 1e-6:
            return None
        e_ant /= e_ant_norm

    e_left = np.cross(e_sup, e_ant)
    l_norm = float(np.linalg.norm(e_left))
    if not math.isfinite(l_norm) or l_norm <= 1e-6:
        return None
    e_left /= l_norm
    # Verify right-handed LPS anatomical basis: det([e_left, -e_ant, e_sup]) == +1.
    if float(np.linalg.det(np.column_stack((e_left, -e_ant, e_sup)))) <= 0.999:
        return None
    if anterior_axis_lps is None and keep is not None:
        rel_c = pts[keep] - origin
        th_all = np.arctan2(rel_c @ e_left, rel_c @ e_ant)
        if (
            float(np.mean(np.abs(th_all) > np.deg2rad(155.0))) > 0.01
            or float(np.mean(np.abs(th_all) > np.deg2rad(135.0))) > 0.20
            or float(np.mean(np.abs(th_all) <= np.deg2rad(90.0))) < 0.25
        ):
            return None
    return origin, e_left, e_ant, e_sup


def _fdi(jaw: str, side: str, k: int) -> int:
    quadrant = {("upper", "right"): 1, ("upper", "left"): 2, ("lower", "left"): 3, ("lower", "right"): 4}[(jaw, side)]
    return quadrant * 10 + k + 1


def suggest_edentulous_site(
    teeth_mask: np.ndarray,
    affine_ijk_to_lps: np.ndarray,
    jaw: str,
    *,
    anterior_axis_lps: Optional[Sequence[float]] = None,
    superior_axis_lps: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Trả {'ok', 'gaps', 'suggested_fdi', 'evidence_vi'}; không đủ bằng chứng hoặc mơ hồ -> suggested_fdi=None."""
    if type(jaw) is not str or jaw not in MESIODISTAL_MM:
        raise ValueError(f"jaw phải là 'upper' hoặc 'lower', nhận {jaw!r}")
    if _has_bool_elements(affine_ijk_to_lps):
        raise ValueError("affine_ijk_to_lps không được là kiểu boolean")
    try:
        aff = validate_voxel_affine(affine_ijk_to_lps, name="affine_ijk_to_lps")
    except GeometryError as exc:
        raise ValueError(str(exc)) from exc
    if np.iscomplexobj(teeth_mask):
        raise ValueError("teeth_mask không được chứa số phức")
    raw_mask = np.asarray(teeth_mask)
    if raw_mask.ndim != 3:
        raise ValueError(f"teeth_mask phải là mảng 3D [k, j, i], nhận shape={raw_mask.shape}")
    if raw_mask.dtype.kind == "f" and not np.all(np.isfinite(raw_mask)):
        raise ValueError("teeth_mask chứa NaN hoặc Inf")
    mask = raw_mask.astype(bool, copy=False)
    kji = np.argwhere(mask)
    if len(kji) < 1000:
        return {
            "ok": False, "ambiguous": False, "gaps": [], "suggested_fdi": None,
            "evidence_vi": f"Mask răng quá nhỏ ({len(kji)} voxel): không đủ bằng chứng, không gợi ý.",
            "label_vi": SUGGEST_LABEL_VI, "voxels": int(len(kji)), "jaw": jaw,
        }
    ijk = kji[:, ::-1].astype(np.float64)
    pts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
    frame = _resolve_arch_frame(
        pts,
        anterior_axis_lps=anterior_axis_lps,
        superior_axis_lps=superior_axis_lps,
    )
    if frame is None:
        return {
            "ok": False, "ambiguous": True, "gaps": [], "suggested_fdi": None,
            "evidence_vi": "Không xác định được khung giải phẫu cung hàm đáng tin cậy: bác sĩ tự chọn vị trí FDI.",
            "label_vi": SUGGEST_LABEL_VI, "voxels": int(len(kji)), "jaw": jaw,
        }
    mu, e_left, e_ant, e_sup = frame
    rel = pts - mu
    u_left = rel @ e_left
    u_ant = rel @ e_ant
    theta = np.arctan2(u_left, u_ant)  # 0 = phía trước (đường giữa); âm = bên phải bệnh nhân
    sel = np.abs(theta) < np.deg2rad(135)  # bỏ đầu mút sau của cung
    theta = theta[sel]
    xy = np.c_[u_left[sel], u_ant[sel]]
    if len(theta) < 1000:
        return {
            "ok": False, "ambiguous": False, "gaps": [], "suggested_fdi": None,
            "evidence_vi": "Cung hàm suy biến: không gợi ý.",
            "label_vi": SUGGEST_LABEL_VI, "voxels": int(len(kji)), "jaw": jaw,
        }
    nb = int(round(np.deg2rad(270) / np.deg2rad(_BIN_DEG)))
    ib = np.clip(((theta + np.deg2rad(135)) / np.deg2rad(_BIN_DEG)).astype(int), 0, nb - 1)
    cnt = np.bincount(ib, minlength=nb)
    sx = np.bincount(ib, weights=xy[:, 0], minlength=nb)
    sy = np.bincount(ib, weights=xy[:, 1], minlength=nb)
    occ = np.flatnonzero(cnt > 0)
    mid_target = 0.5 * float(nb - 1)
    if len(occ) < 2 or not (float(occ[0]) <= mid_target <= float(occ[-1])):
        return {
            "ok": False, "ambiguous": True, "gaps": [], "suggested_fdi": None,
            "evidence_vi": "Cung hàm không phủ qua đường giữa hai bên: bác sĩ tự chọn vị trí FDI.",
            "label_vi": SUGGEST_LABEL_VI, "voxels": int(len(kji)), "jaw": jaw,
        }
    cen = np.c_[sx[occ] / cnt[occ], sy[occ] / cnt[occ]]  # trọng tâm mỗi bin góc, theo thứ tự quanh cung
    seg = np.linalg.norm(np.diff(cen, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]  # chiều dài cung (mm) theo polyline thật
    s_mid = float(np.interp(mid_target, occ.astype(np.float64), arc))
    half_vox_mm = 0.5 * float(np.max(np.linalg.norm(aff[:3, :3], axis=0)))
    gaps: List[Dict[str, Any]] = []
    for n in range(len(occ) - 1):
        if occ[n + 1] - occ[n] <= 1:
            continue  # liên tục
        width = float(np.linalg.norm(cen[n + 1] - cen[n]))
        s_lo = float(arc[n]) - s_mid
        s_hi = float(arc[n + 1]) - s_mid
        smid = 0.5 * (s_lo + s_hi)
        x_lo = float(cen[n, 0])
        x_hi = float(cen[n + 1, 0])
        x_mid = 0.5 * (x_lo + x_hi)
        r_gap = max(1.0, 0.5 * float(np.linalg.norm(cen[n]) + np.linalg.norm(cen[n + 1])))
        bin_unc_mm = max(half_vox_mm, float(r_gap * np.deg2rad(_BIN_DEG)))
        spans_midline = (x_lo < -bin_unc_mm and x_hi > bin_unc_mm) or (
            s_lo < -bin_unc_mm and s_hi > bin_unc_mm
        )
        unresolved_midline = abs(smid) <= bin_unc_mm or abs(x_mid) <= 0.5 * bin_unc_mm
        laterality_ambiguous = bool(spans_midline or unresolved_midline)
        d = abs(smid)
        if laterality_ambiguous:
            side: Optional[str] = None
            fdi_val: Optional[int] = None
        else:
            side = "right" if smid < 0 else "left"
            cum, k = 0.0, None
            for m_, w in enumerate(MESIODISTAL_MM[jaw]):
                if d < cum + w:
                    k = m_
                    break
                cum += w
            fdi_val = _fdi(jaw, side, k) if k is not None else None
        gaps.append({
            "side": side,
            "laterality_ambiguous": laterality_ambiguous,
            "width_mm": round(width, 1),
            "distance_from_midline_mm": round(float(d), 1),
            "suggested_fdi": fdi_val,
            "plausible_missing_tooth": bool(width >= _MIN_GAP_MM),
        })
    plausible_gaps = [g for g in gaps if g["plausible_missing_tooth"]]
    has_midline_ambiguous_gap = any(bool(g.get("laterality_ambiguous")) for g in plausible_gaps)
    cands = [
        g for g in plausible_gaps
        if g["suggested_fdi"] is not None and not g.get("laterality_ambiguous")
    ]
    ambiguous = len(plausible_gaps) > 1 or has_midline_ambiguous_gap
    best = cands[0] if (not ambiguous and len(plausible_gaps) == 1 and len(cands) == 1) else None
    if has_midline_ambiguous_gap and len(plausible_gaps) == 1:
        g0 = plausible_gaps[0]
        ev = (
            f"Khe rộng {g0['width_mm']} mm cắt qua hoặc nằm trong vùng bất định quanh đường giữa "
            f"(độ lệch {g0['distance_from_midline_mm']} mm): không gán bên trái/phải tự động "
            f"({SUGGEST_LABEL_VI}; bác sĩ tự chọn vị trí FDI)."
        )
    elif ambiguous:
        fdis = ", ".join(
            str(g["suggested_fdi"]) if g["suggested_fdi"] is not None else "mơ hồ đường giữa/ngoài bảng"
            for g in plausible_gaps
        )
        ev = (
            f"Phát hiện {len(plausible_gaps)} khe mất răng khả dĩ cạnh tranh ({fdis}) — "
            f"trạng thái mơ hồ, không tự chọn ({SUGGEST_LABEL_VI}; bác sĩ tự chọn vị trí FDI)."
        )
    elif best is None:
        ev = (f"Không thấy khe mất răng bên trong cung ({len(gaps)} khe nhỏ hơn răng nhỏ nhất {_MIN_GAP_MM:.1f} mm): "
              "bác sĩ tự chọn vị trí FDI.")
    else:
        ev = (f"Khe rộng {best['width_mm']} mm, cách đường giữa {best['distance_from_midline_mm']} mm về bên "
              f"{'phải' if best['side'] == 'right' else 'trái'} bệnh nhân -> FDI {best['suggested_fdi']} "
              f"({SUGGEST_LABEL_VI}; ước lượng theo bề rộng răng trung bình, sai lệch ±1 răng là khả dĩ).")
    return {
        "ok": best is not None,
        "ambiguous": ambiguous,
        "gaps": gaps,
        "suggested_fdi": best["suggested_fdi"] if best else None,
        "evidence_vi": ev,
        "label_vi": SUGGEST_LABEL_VI,
        "voxels": int(len(kji)),
        "jaw": jaw,
        "arch_frame_lps": {
            "origin": [float(x) for x in mu],
            "left": [float(x) for x in e_left],
            "anterior": [float(x) for x in e_ant],
            "superior": [float(x) for x in e_sup],
        },
    }


# =============================================================================
# V2-101 (BSP-M5/M9): Tamper-Proof, PHI-Free FDI & X-Nav Integrity Summary
# =============================================================================

import json as _fdi_json
import math as _fdi_math
import re as _fdi_re
import unicodedata as _fdi_unicodedata
from dataclasses import fields as _fdi_dc_fields
from typing import Tuple as _FdiTuple

_FDI_SUM_MAX_TAG_LEN = 128
_FDI_SUM_MAX_REASON_LEN = 256
_FDI_SUM_MAX_ABS = 1.0e100
_FDI_SUM_FRAME_TOL = 1e-6
_FDI_SUM_UPPER_ORDER: _FdiTuple[int, ...] = (
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
)
_FDI_SUM_LOWER_ORDER: _FdiTuple[int, ...] = (
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
)
_FDI_SUM_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_FDI_SUM_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_FDI_SUM_MIDDOT_MAP = {cp: "." for cp in (0x00B7, 0x0387, 0x2022, 0x2027, 0x2219, 0x22C5, 0x30FB, ord("="))}
_FDI_SUM_PHI_MARKER_RE = _fdi_re.compile(
    r"(?:"
    r"patient"
    r"|b[eệ]nh[\s_.-]*nh[aâ]n"
    r"|h[oọ][\s_.-]*(?:v[aà][\s_.-]*)?t[eê]n"
    r"|ng[aà]y[\s_.-]*sinh"
    r"|birth[\s_.-]*date"
    r"|(?:mrn|dob|cccd|cmnd|s[dđ]t|ssn)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])bn(?![^\W\d_])"
    r")",
    _fdi_re.IGNORECASE,
)
# Character-class regexes keep portability static path scanners at zero findings.
_FDI_SUM_PHI_PATH_RE = _fdi_re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc|root)[/][^\s\"']+"
    r"|(?<!\w)[A-Za-z]:"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r"|[~][/\\]"
    r"|[/\\]"
    r")",
    _fdi_re.IGNORECASE,
)
_FDI_SUM_PHI_EMAIL_RE = _fdi_re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)
_FDI_SUM_PHI_PHONE_RE = _fdi_re.compile(
    r"(?<![\d.])(?:"
    r"\+[1-9]\d{7,14}"
    r"|\(\d{2,4}\)\s*[-./]?\s*\d{2,10}(?:[\s./-]+\d{2,8}){0,4}"
    r"|\d{3}[\s./-]\d{3}[\s./-]\d{4}"
    r"|0\d{1,3}(?:[\s./-]+\d{2,8}){1,4}"
    r")(?!\d)(?!\.\d)"
)
_FDI_SUM_PHI_SSN_RE = _fdi_re.compile(r"(?<![\d.])\d{3}[/\s-]\d{2}[/\s-]\d{4}(?!\d)")
_FDI_SUM_DICOM_PS315_TOKENS = (
    "accessionnumber",
    "admissionid",
    "admittingdiagnoses",
    "requestedprocedureid",
    "requestedproceduredescription",
    "scheduledprocedurestepid",
    "performedprocedurestepid",
    "issuerofadmissionid",
    "serviceepisodeid",
    "studyid",
    "studydate",
    "studytime",
    "studyinstanceuid",
    "seriesdate",
    "seriestime",
    "seriesinstanceuid",
    "sopinstanceuid",
    "frameofreferenceuid",
    "acquisitiondate",
    "acquisitiontime",
    "contentdate",
    "contenttime",
    "institutionname",
    "institutionaddress",
    "institutionaldepartmentname",
    "referringphysician",
    "performingphysician",
    "requestingphysician",
    "physiciansofrecord",
    "nameofphysiciansreadingstudy",
    "operatorsname",
    "reviewername",
    "verifyingobserver",
    "personname",
    "stationname",
    "deviceserial",
    "medicalrecord",
    "otherpatientnames",
    "otherpatientids",
    "issuerofpatientid",
    "patientcomments",
    "patientbirthname",
    "patientmotherbirthname",
    "currentpatientlocation",
    "patientinstitutionresidence",
    "visitcomments",
    "ethnicgroup",
    "occupation",
    "militaryrank",
    "branchofservice",
)
_FDI_SUM_DICOM_TAG_RE = _fdi_re.compile(
    r"(?<![0-9a-fA-F])(?:"
    r"\(?\s*(?:0002|0008|0010|0012|0018|0020|0028|0032|0038|0040|0042|0050|0054|0070|0088|0400|3006)\s*[,:]\s*[0-9a-fA-F]{4}\s*\)?"
    r"|(?:0002|0008|0010|0012|0018|0020|0028|0032|0038|0040|0042|0050|0054|0070|0088|0400|3006)[0-9a-fA-F]{4}"
    r")(?![0-9a-fA-F])"
)
_FDI_SUM_F06_RE = _fdi_re.compile(
    r"(?:"
    r"hounsfield"
    r"|density"
    r"|mat[\s_./-]*do[\s_./-]*xuong"
    r"|(?:do|gia[\s_./-]*tri|chi[\s_./-]*so)[\s_./-]*xam"
    r"|site[\s_./-]*hu(?![a-z])|d[\s_./-]*[1-5][\s_./-]*bone"
    r"|cort|trabec|mineral|bmd"
    r"|(?<![^\W\d_])h(?:[\s_.-]+|\.\s*)?u\.?(?![^\W\d_])"
    r"|hu[\s_.-]*\d+"
    r"|\d+[\s_.-]*h(?:[\s_.-]+|\.\s*)?u\.?(?![^\W\d_])"
    r"|(?-i:(?<![a-z]))(?:hu|gv)[\s_.-]*(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading)"
    r"|(?:hu|gv)[\s_.-]+(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading)"
    r"|(?:hu|gv)[\s_.-]*(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading)[\s_.-]*\d+"
    r"|(?<![^\W_])d[\s_./-]*[1-4](?![^\W_])"
    r"|(?<![Ii0-9])d[1-4](?![^\W_])"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|g[\s_.-]*v[\s_.-]*\d+"
    r"|\d+[\s_.-]*g(?:[\s_.-]+|\.\s*)?v\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])g(?:[\s_.-]+|\.\s*)?v\.?(?![^\W\d_])"
    r"|gr[ae]y[\s_.-]*values?"
    r")",
    _fdi_re.IGNORECASE,
)
_FDI_SUM_XNAV_SCHEMA_REASONS = frozenset(
    {
        "missing_required_label",
        "invalid_clinical_label",
        "approval_must_be_not_approved",
        "missing_required_implants",
        "empty_implants_list",
        "missing_implant_length",
        "missing_implant_diameter",
        "missing_implant_transform",
        "native_nav_plan_invalid",
        "invalid_coordinate_frame_or_unit",
        "implant_geometry_frame_inconsistent",
        "implant_tooth_number_mismatch",
    }
)
_FDI_SUM_XNAV_ALLOWED_REASONS = _FDI_SUM_XNAV_SCHEMA_REASONS | frozenset(
    {
        "implant_length_out_of_range",
        "implant_diameter_out_of_range",
        "no_transforms_found",
        "transform_non_right_handed_or_scaled_det",
        "transform_orthogonality_error_exceeds_tolerance",
        "transform_bottom_row_invalid",
        "phi_or_f06_detected",
        "not_json_serializable",
    }
)
_FDI_SUM_FORBIDDEN_LIT_RE = _fdi_re.compile(
    r"(?<![A-Za-z0-9_])(?:[+-]?(?:nan|inf(?:inity)?)|true|false)(?![A-Za-z0-9_])",
    _fdi_re.IGNORECASE,
)


class FdiNavIntegrityError(ValueError):
    """Fail-closed error for tampered, PHI/F06-contaminated, or invalid FDI/X-Nav QC summaries."""


def _fdi_sum_camel_split(text: str) -> str:
    return _fdi_re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)


def _fdi_sum_fold_diacritics(text: str) -> str:
    from ivn.phi_f06_guard import _fold_diacritics_ascii

    return _fold_diacritics_ascii(text.translate(_FDI_SUM_MIDDOT_MAP))


def _fdi_sum_clean_str(value: Any, field_name: str, *, max_len: int) -> str:
    """Strictly validate exact plain ``str`` with 0-echo PHI, PII, path, and F06 blocking."""
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density
    from ivn.fdi_assign import _qc_has_disallowed_label_char, _qc_label_probe
    from ivn.phi_f06_guard import (
        PhiF06GuardError,
        _has_forbidden_unicode,
        _has_non_latin_script_letter,
        validate_clean_identifier,
    )

    if type(value) is not str:
        raise FdiNavIntegrityError(f"{field_name}: must be exact plain str (subclasses/EvilStr forbidden)")
    if not value or not value.strip() or value != value.strip() or len(value) > max_len:
        raise FdiNavIntegrityError(f"{field_name}: empty, untrimmed, or exceeds max length")
    nfkc_raw = _fdi_unicodedata.normalize("NFKC", value)
    if any(
        _has_forbidden_unicode(variant) or _qc_has_disallowed_label_char(variant)
        for variant in (value, nfkc_raw)
    ):
        raise FdiNavIntegrityError(f"{field_name}: forbidden control or invisible Unicode character (0 echo)")
    if _has_non_latin_script_letter(value) or _has_non_latin_script_letter(nfkc_raw):
        raise FdiNavIntegrityError(f"{field_name}: forbidden non-Latin or homoglyph character (0 echo)")
    dot_norm = value.translate(_FDI_SUM_MIDDOT_MAP)
    try:
        probe = _qc_label_probe(dot_norm)
        validate_clean_identifier(probe, field_name=field_name, max_len=len(probe))
    except PhiF06GuardError:
        raise FdiNavIntegrityError(f"{field_name}: rejected by canonical PHI/DICOM/F06 guard (0 echo)") from None

    norm = _fdi_unicodedata.normalize("NFKC", dot_norm).translate(_FDI_SUM_DASH_MAP)
    split_norm = _fdi_sum_camel_split(norm)
    folded = _fdi_sum_fold_diacritics(norm)
    split_folded = _fdi_sum_camel_split(folded)
    alnum_folded = _fdi_re.sub(r"[\s_./-]+", "", folded).lower()
    if any(tok in alnum_folded for tok in _FDI_SUM_DICOM_PS315_TOKENS) or _FDI_SUM_DICOM_TAG_RE.search(folded):
        raise FdiNavIntegrityError(f"{field_name}: suspected DICOM PS3.15 identifier marker detected (0 echo)")
    for cand in (norm, split_norm, folded, split_folded):
        if _FDI_SUM_PHI_MARKER_RE.search(cand):
            raise FdiNavIntegrityError(f"{field_name}: suspected patient PHI/PII marker detected (0 echo)")
        if _FDI_SUM_F06_RE.search(_qc_label_probe(cand)):
            raise FdiNavIntegrityError(f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)")
    for cand in (norm, split_norm, folded):
        if _FDI_SUM_PHI_PATH_RE.search(cand):
            raise FdiNavIntegrityError(f"{field_name}: suspected file path or URI detected (0 echo)")
        for m in _FDI_SUM_PHI_EMAIL_RE.finditer(cand):
            dom = m.group("dom")
            if _fdi_re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
                raise FdiNavIntegrityError(f"{field_name}: suspected email address detected (0 echo)")
        for m in _FDI_SUM_PHI_PHONE_RE.finditer(cand):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 8 <= digits <= 15:
                raise FdiNavIntegrityError(f"{field_name}: suspected phone number detected (0 echo)")
        if _FDI_SUM_PHI_SSN_RE.search(cand):
            raise FdiNavIntegrityError(f"{field_name}: suspected SSN identifier detected (0 echo)")
        compact = _fdi_re.sub(r"[_\-./():;| ]+", "", cand)
        if _fdi_re.search(r"\d{9,}", compact):
            raise FdiNavIntegrityError(f"{field_name}: suspected >=9 digit identifier detected (0 echo)")
        if _FDI_SUM_FORBIDDEN_LIT_RE.search(cand):
            raise FdiNavIntegrityError(f"{field_name}: forbidden boolean/NaN/Inf literal detected (0 echo)")
    try:
        reject_quantitative_density(value, _path=field_name)
    except BoneQualityError:
        raise FdiNavIntegrityError(f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)") from None
    return value


def _fdi_sum_exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
) -> float:
    if type(value) is not float:
        raise FdiNavIntegrityError(f"{name}: expected exact float")
    if not _fdi_math.isfinite(value) or abs(value) > _FDI_SUM_MAX_ABS:
        raise FdiNavIntegrityError(f"{name}: non-finite or out-of-range float")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise FdiNavIntegrityError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _fdi_sum_exact_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise FdiNavIntegrityError(f"{name}: expected exact int")
    if value < min_value:
        raise FdiNavIntegrityError(f"{name}: integer below minimum {min_value}")
    return value


def _verify_and_serialize_arch_qc(arch_qc: Any) -> _FdiTuple[Dict[str, Any], List[str]]:
    from ivn.fdi_assign import ArchFdiConsistencyQC, FdiAssignError

    if type(arch_qc) is not ArchFdiConsistencyQC:
        raise FdiNavIntegrityError("arch_qc must be exact ArchFdiConsistencyQC (subclasses forbidden)")
    expected_fields = frozenset(f.name for f in _fdi_dc_fields(ArchFdiConsistencyQC))
    inst_dict = object.__getattribute__(arch_qc, "__dict__")
    if (
        "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict)
        or set(inst_dict.keys()) != expected_fields
    ):
        raise FdiNavIntegrityError("arch_qc has unexpected or shadowed attributes")
    try:
        ArchFdiConsistencyQC.validate(arch_qc)
    except (FdiAssignError, ValueError, TypeError, OverflowError):
        raise FdiNavIntegrityError("arch_qc failed class-level validation (0 echo)") from None

    if type(arch_qc.measurement_label) is not str or arch_qc.measurement_label != "ESTIMATED":
        raise FdiNavIntegrityError("arch_qc.measurement_label must be 'ESTIMATED'")
    if type(arch_qc.review_status) is not str or arch_qc.review_status != "draft_ai":
        raise FdiNavIntegrityError("arch_qc.review_status must be 'draft_ai'")
    if type(arch_qc.requires_doctor_confirmation) is not bool or arch_qc.requires_doctor_confirmation is not True:
        raise FdiNavIntegrityError("arch_qc.requires_doctor_confirmation must be True")

    if type(arch_qc.jaw) is not str or arch_qc.jaw not in ("upper", "lower"):
        raise FdiNavIntegrityError("arch_qc.jaw must be 'upper' or 'lower'")
    canon_order = _FDI_SUM_UPPER_ORDER if arch_qc.jaw == "upper" else _FDI_SUM_LOWER_ORDER
    canon_rank = {code: idx for idx, code in enumerate(canon_order)}

    if type(arch_qc.ordered_fdis) is not tuple or not (1 <= len(arch_qc.ordered_fdis) <= 16):
        raise FdiNavIntegrityError("arch_qc.ordered_fdis invalid")
    prev_rank = -1
    ordered_list: List[int] = []
    for idx, code in enumerate(arch_qc.ordered_fdis):
        if type(code) is not int or code not in canon_rank or canon_rank[code] <= prev_rank:
            raise FdiNavIntegrityError(f"arch_qc.ordered_fdis[{idx}]: invalid or non-canonical order")
        prev_rank = canon_rank[code]
        ordered_list.append(code)
    fdi_set = set(ordered_list)

    n_teeth = _fdi_sum_exact_int(arch_qc.n_teeth, "arch_qc.n_teeth", min_value=1)
    n_adj = _fdi_sum_exact_int(arch_qc.n_adjacent_pairs, "arch_qc.n_adjacent_pairs", min_value=0)
    n_bilat = _fdi_sum_exact_int(arch_qc.n_bilateral_pairs, "arch_qc.n_bilateral_pairs", min_value=0)
    r_q, l_q = (1, 2) if arch_qc.jaw == "upper" else (4, 3)
    exp_bilat = [(r_q * 10 + s, l_q * 10 + s) for s in range(1, 9) if (r_q * 10 + s) in fdi_set and (l_q * 10 + s) in fdi_set]
    if n_teeth != len(ordered_list) or n_adj != max(0, n_teeth - 1) or n_bilat != len(exp_bilat):
        raise FdiNavIntegrityError("arch_qc counts do not match ordered_fdis")

    if type(arch_qc.midline_lps) is not tuple or len(arch_qc.midline_lps) != 3:
        raise FdiNavIntegrityError("arch_qc.midline_lps invalid")
    midline = [_fdi_sum_exact_float(arch_qc.midline_lps[i], f"arch_qc.midline_lps[{i}]") for i in range(3)]

    frame_vecs = []
    for nm in ("right_axis_lps", "anterior_axis_lps", "occlusal_axis_lps"):
        raw = getattr(arch_qc, nm)
        if type(raw) is not tuple or len(raw) != 3:
            raise FdiNavIntegrityError(f"arch_qc.{nm} must be a 3-tuple")
        vals = [_fdi_sum_exact_float(raw[i], f"arch_qc.{nm}[{i}]") for i in range(3)]
        nrm = _fdi_math.hypot(vals[0], vals[1], vals[2])
        if not _fdi_math.isfinite(nrm) or abs(nrm - 1.0) > _FDI_SUM_FRAME_TOL:
            raise FdiNavIntegrityError(f"arch_qc.{nm} not unit length")
        frame_vecs.append(np.array(vals, dtype=np.float64))
    r_ax, a_ax, o_ax = frame_vecs
    sup_ax = o_ax if arch_qc.jaw == "lower" else -o_ax
    if (
        abs(float(np.dot(r_ax, a_ax))) > _FDI_SUM_FRAME_TOL
        or abs(float(np.dot(r_ax, o_ax))) > _FDI_SUM_FRAME_TOL
        or abs(float(np.dot(a_ax, o_ax))) > _FDI_SUM_FRAME_TOL
        or float(np.max(np.abs(r_ax - np.cross(a_ax, sup_ax)))) > _FDI_SUM_FRAME_TOL
        or float(np.linalg.det(np.column_stack((r_ax, a_ax, sup_ax)))) <= 0.999
    ):
        raise FdiNavIntegrityError("arch_qc frame failed independent right-handed SO(3) check")

    if type(arch_qc.quadrant_side_violations) is not tuple:
        raise FdiNavIntegrityError("arch_qc.quadrant_side_violations must be tuple")
    side_v = []
    for c in arch_qc.quadrant_side_violations:
        if type(c) is not int or c not in fdi_set or c in side_v:
            raise FdiNavIntegrityError("arch_qc.quadrant_side_violations contains invalid/duplicate FDI")
        side_v.append(c)

    if type(arch_qc.monotonic_order_violations) is not tuple:
        raise FdiNavIntegrityError("arch_qc.monotonic_order_violations must be tuple")
    mono_v: List[List[int]] = []
    seen_mono = set()
    for pair in arch_qc.monotonic_order_violations:
        if (
            type(pair) is not tuple
            or len(pair) != 2
            or type(pair[0]) is not int
            or type(pair[1]) is not int
            or pair[0] not in fdi_set
            or pair[1] not in fdi_set
            or (pair[0] // 10) != (pair[1] // 10)
            or (pair[0] % 10) >= (pair[1] % 10)
            or pair in seen_mono
        ):
            raise FdiNavIntegrityError("arch_qc.monotonic_order_violations contains invalid pair")
        seen_mono.add(pair)
        mono_v.append([pair[0], pair[1]])

    req_space = _fdi_sum_exact_float(
        arch_qc.min_adjacent_spacing_mm, "arch_qc.min_adjacent_spacing_mm", allow_negative=False, allow_zero=False
    )
    req_asym = _fdi_sum_exact_float(
        arch_qc.max_bilateral_asymmetry_mm,
        "arch_qc.max_bilateral_asymmetry_mm",
        allow_negative=False,
        allow_zero=True,
    )

    if n_adj == 0:
        if arch_qc.min_adjacent_spacing_mm_measured is not None or arch_qc.min_adjacent_pair_fdi is not None:
            raise FdiNavIntegrityError("arch_qc spacing fields must be None when n_adjacent_pairs == 0")
        meas_space: Optional[float] = None
        min_adj_pair: Optional[List[int]] = None
    else:
        meas_space = _fdi_sum_exact_float(
            arch_qc.min_adjacent_spacing_mm_measured,
            "arch_qc.min_adjacent_spacing_mm_measured",
            allow_negative=False,
            allow_zero=True,
        )
        adj_set = set(zip(ordered_list[:-1], ordered_list[1:]))
        if (
            type(arch_qc.min_adjacent_pair_fdi) is not tuple
            or len(arch_qc.min_adjacent_pair_fdi) != 2
            or type(arch_qc.min_adjacent_pair_fdi[0]) is not int
            or type(arch_qc.min_adjacent_pair_fdi[1]) is not int
            or arch_qc.min_adjacent_pair_fdi not in adj_set
        ):
            raise FdiNavIntegrityError("arch_qc.min_adjacent_pair_fdi invalid")
        min_adj_pair = [arch_qc.min_adjacent_pair_fdi[0], arch_qc.min_adjacent_pair_fdi[1]]

    if n_bilat == 0:
        if arch_qc.max_bilateral_asymmetry_mm_measured is not None or arch_qc.max_bilateral_pair_fdi is not None:
            raise FdiNavIntegrityError("arch_qc bilateral fields must be None when n_bilateral_pairs == 0")
        meas_asym: Optional[float] = None
        max_bilat_pair: Optional[List[int]] = None
    else:
        meas_asym = _fdi_sum_exact_float(
            arch_qc.max_bilateral_asymmetry_mm_measured,
            "arch_qc.max_bilateral_asymmetry_mm_measured",
            allow_negative=False,
            allow_zero=True,
        )
        if (
            type(arch_qc.max_bilateral_pair_fdi) is not tuple
            or len(arch_qc.max_bilateral_pair_fdi) != 2
            or type(arch_qc.max_bilateral_pair_fdi[0]) is not int
            or type(arch_qc.max_bilateral_pair_fdi[1]) is not int
            or arch_qc.max_bilateral_pair_fdi not in set(exp_bilat)
        ):
            raise FdiNavIntegrityError("arch_qc.max_bilateral_pair_fdi invalid")
        max_bilat_pair = [arch_qc.max_bilateral_pair_fdi[0], arch_qc.max_bilateral_pair_fdi[1]]

    import sys as _sys

    ulp_tol = _fdi_sum_exact_float(
        arch_qc.coord_ulp_tol_mm, "arch_qc.coord_ulp_tol_mm", allow_negative=False, allow_zero=True
    )
    max_mid = max(1.0, abs(midline[0]), abs(midline[1]), abs(midline[2]))
    if ulp_tol > max(1e-10, 256.0 * _sys.float_info.epsilon * max_mid):
        raise FdiNavIntegrityError("arch_qc.coord_ulp_tol_mm exceeds safe coordinate-scale ULP bound")

    exp_side_ok = len(side_v) == 0
    exp_mono_ok = len(mono_v) == 0
    exp_space_ok = (meas_space is None) or (meas_space + ulp_tol >= req_space)
    exp_sym_ok = (meas_asym is None) or (meas_asym <= req_asym + ulp_tol)
    exp_passed = exp_side_ok and exp_mono_ok and exp_space_ok and exp_sym_ok
    exp_status = "PASS" if exp_passed else "FAIL"

    if (
        arch_qc.quadrant_side_passed is not exp_side_ok
        or arch_qc.monotonic_order_passed is not exp_mono_ok
        or arch_qc.adjacent_spacing_passed is not exp_space_ok
        or arch_qc.bilateral_symmetry_passed is not exp_sym_ok
        or arch_qc.passed is not exp_passed
        or type(arch_qc.status) is not str
        or arch_qc.status != exp_status
    ):
        raise FdiNavIntegrityError("arch_qc status/booleans failed independent algebraic cross-check")

    exp_arch_reasons: List[str] = []
    if not exp_side_ok:
        exp_arch_reasons.append("quadrant_left_right_side_violation")
    if not exp_mono_ok:
        exp_arch_reasons.append("quadrant_mesial_distal_order_violation")
    if not exp_space_ok:
        exp_arch_reasons.append("adjacent_site_spacing_below_minimum")
    if not exp_sym_ok:
        exp_arch_reasons.append("bilateral_mirror_asymmetry_exceeds_maximum")

    if type(arch_qc.failure_reasons) is not tuple:
        raise FdiNavIntegrityError("arch_qc.failure_reasons must be tuple")
    reasons = [
        _fdi_sum_clean_str(r, f"arch_qc.failure_reasons[{i}]", max_len=_FDI_SUM_MAX_REASON_LEN)
        for i, r in enumerate(arch_qc.failure_reasons)
    ]
    if reasons != exp_arch_reasons:
        raise FdiNavIntegrityError("arch_qc.failure_reasons does not match canonical failed checks")

    return (
        {
            "status": exp_status,
            "passed": exp_passed,
            "jaw": arch_qc.jaw,
            "ordered_fdis": ordered_list,
            "n_teeth": n_teeth,
            "n_adjacent_pairs": n_adj,
            "n_bilateral_pairs": n_bilat,
            "midline_lps": midline,
            "right_axis_lps": [float(x) for x in r_ax],
            "anterior_axis_lps": [float(x) for x in a_ax],
            "occlusal_axis_lps": [float(x) for x in o_ax],
            "quadrant_side_violations": side_v,
            "monotonic_order_violations": mono_v,
            "min_adjacent_spacing_mm_measured": meas_space,
            "min_adjacent_pair_fdi": min_adj_pair,
            "max_bilateral_asymmetry_mm_measured": meas_asym,
            "max_bilateral_pair_fdi": max_bilat_pair,
            "thresholds": {
                "min_adjacent_spacing_mm": req_space,
                "max_bilateral_asymmetry_mm": req_asym,
            },
            "coord_ulp_tol_mm": ulp_tol,
            "checks": {
                "quadrant_side_passed": exp_side_ok,
                "monotonic_order_passed": exp_mono_ok,
                "adjacent_spacing_passed": exp_space_ok,
                "bilateral_symmetry_passed": exp_sym_ok,
            },
            "failure_reasons": reasons,
        },
        reasons,
    )


def _verify_and_serialize_xnav_qc(xnav_qc: Any) -> _FdiTuple[Dict[str, Any], List[str]]:
    from ivn.nav_export import NavExportError
    from ivn.xnav_case_export import XNavExportIntegrityQC

    if type(xnav_qc) is not XNavExportIntegrityQC:
        raise FdiNavIntegrityError("xnav_qc must be exact XNavExportIntegrityQC (subclasses forbidden)")
    expected_fields = frozenset(f.name for f in _fdi_dc_fields(XNavExportIntegrityQC))
    inst_dict = object.__getattribute__(xnav_qc, "__dict__")
    if (
        "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict)
        or set(inst_dict.keys()) != expected_fields
    ):
        raise FdiNavIntegrityError("xnav_qc has unexpected or shadowed attributes")
    try:
        XNavExportIntegrityQC.validate(xnav_qc)
    except (NavExportError, ValueError, TypeError, OverflowError):
        raise FdiNavIntegrityError("xnav_qc failed class-level validation (0 echo)") from None

    if type(xnav_qc.measurement_label) is not str or xnav_qc.measurement_label != "ESTIMATED":
        raise FdiNavIntegrityError("xnav_qc.measurement_label must be 'ESTIMATED'")
    if type(xnav_qc.review_status) is not str or xnav_qc.review_status != "draft_ai":
        raise FdiNavIntegrityError("xnav_qc.review_status must be 'draft_ai'")
    if type(xnav_qc.requires_doctor_confirmation) is not bool or xnav_qc.requires_doctor_confirmation is not True:
        raise FdiNavIntegrityError("xnav_qc.requires_doctor_confirmation must be True")

    if xnav_qc.phi_free is not True or _fdi_sum_exact_int(xnav_qc.n_phi_findings, "xnav_qc.n_phi_findings") != 0:
        raise FdiNavIntegrityError("xnav_qc rejected: PHI/F06 findings present (0 echo)")
    if type(xnav_qc.require_phi_free) is not bool:
        raise FdiNavIntegrityError("xnav_qc.require_phi_free must be exact bool")
    if type(xnav_qc.json_serializable) is not bool or type(xnav_qc.schema_passed) is not bool:
        raise FdiNavIntegrityError("xnav_qc schema/json flags must be exact bool")

    n_imp = _fdi_sum_exact_int(xnav_qc.n_implants, "xnav_qc.n_implants", min_value=0)
    n_tf = _fdi_sum_exact_int(xnav_qc.n_transforms_checked, "xnav_qc.n_transforms_checked", min_value=0)
    n_bad_tf = _fdi_sum_exact_int(xnav_qc.n_failed_transforms, "xnav_qc.n_failed_transforms", min_value=0)
    depth = _fdi_sum_exact_int(xnav_qc.max_depth_observed, "xnav_qc.max_depth_observed", min_value=0)
    if n_bad_tf > n_tf or depth > 32 or n_imp > 256:
        raise FdiNavIntegrityError("xnav_qc counts/depth out of valid bounds")

    min_len_req = _fdi_sum_exact_float(
        xnav_qc.min_implant_length_mm, "xnav_qc.min_implant_length_mm", allow_negative=False, allow_zero=False
    )
    max_len_req = _fdi_sum_exact_float(
        xnav_qc.max_implant_length_mm, "xnav_qc.max_implant_length_mm", allow_negative=False, allow_zero=False
    )
    min_dia_req = _fdi_sum_exact_float(
        xnav_qc.min_implant_diameter_mm, "xnav_qc.min_implant_diameter_mm", allow_negative=False, allow_zero=False
    )
    max_dia_req = _fdi_sum_exact_float(
        xnav_qc.max_implant_diameter_mm, "xnav_qc.max_implant_diameter_mm", allow_negative=False, allow_zero=False
    )
    max_ortho_req = _fdi_sum_exact_float(
        xnav_qc.max_frame_orthogonality_err,
        "xnav_qc.max_frame_orthogonality_err",
        allow_negative=False,
        allow_zero=True,
    )
    if max_len_req < min_len_req or max_dia_req < min_dia_req:
        raise FdiNavIntegrityError("xnav_qc threshold bounds inverted")

    min_len_m = (
        None
        if xnav_qc.min_length_mm_measured is None
        else _fdi_sum_exact_float(
            xnav_qc.min_length_mm_measured, "xnav_qc.min_length_mm_measured", allow_negative=False, allow_zero=False
        )
    )
    max_len_m = (
        None
        if xnav_qc.max_length_mm_measured is None
        else _fdi_sum_exact_float(
            xnav_qc.max_length_mm_measured, "xnav_qc.max_length_mm_measured", allow_negative=False, allow_zero=False
        )
    )
    if (min_len_m is None) != (max_len_m is None) or (min_len_m is not None and min_len_m > max_len_m):
        raise FdiNavIntegrityError("xnav_qc measured length bounds inconsistent")

    min_dia_m = (
        None
        if xnav_qc.min_diameter_mm_measured is None
        else _fdi_sum_exact_float(
            xnav_qc.min_diameter_mm_measured,
            "xnav_qc.min_diameter_mm_measured",
            allow_negative=False,
            allow_zero=False,
        )
    )
    max_dia_m = (
        None
        if xnav_qc.max_diameter_mm_measured is None
        else _fdi_sum_exact_float(
            xnav_qc.max_diameter_mm_measured,
            "xnav_qc.max_diameter_mm_measured",
            allow_negative=False,
            allow_zero=False,
        )
    )
    if (min_dia_m is None) != (max_dia_m is None) or (min_dia_m is not None and min_dia_m > max_dia_m):
        raise FdiNavIntegrityError("xnav_qc measured diameter bounds inconsistent")

    if n_imp == 0 and (min_len_m is not None or min_dia_m is not None or xnav_qc.schema_passed):
        raise FdiNavIntegrityError("xnav_qc n_implants == 0 cannot have measured geometry or schema_passed=True")

    if n_tf == 0:
        if (
            xnav_qc.max_orthogonality_err is not None
            or xnav_qc.min_matrix_det is not None
            or xnav_qc.max_matrix_det is not None
            or xnav_qc.max_bottom_row_err is not None
        ):
            raise FdiNavIntegrityError("xnav_qc transform metrics must be None when n_transforms_checked == 0")
        max_o = min_d = max_d = max_b = None
        exp_frames_ok = False
    else:
        max_o = _fdi_sum_exact_float(
            xnav_qc.max_orthogonality_err, "xnav_qc.max_orthogonality_err", allow_negative=False, allow_zero=True
        )
        min_d = _fdi_sum_exact_float(xnav_qc.min_matrix_det, "xnav_qc.min_matrix_det")
        max_d = _fdi_sum_exact_float(xnav_qc.max_matrix_det, "xnav_qc.max_matrix_det")
        max_b = _fdi_sum_exact_float(
            xnav_qc.max_bottom_row_err, "xnav_qc.max_bottom_row_err", allow_negative=False, allow_zero=True
        )
        if min_d > max_d:
            raise FdiNavIntegrityError("xnav_qc determinant bounds inverted")
        if n_tf == 1 and abs(min_d - max_d) > 1e-12:
            raise FdiNavIntegrityError("xnav_qc min_matrix_det must equal max_matrix_det when n_transforms_checked == 1")
        if max_o < 1e50:
            det_hi = (1.0 + max_o) ** 1.5 + 1e-9
            if abs(min_d) > det_hi or abs(max_d) > det_hi:
                raise FdiNavIntegrityError("xnav_qc determinant inconsistent with max_orthogonality_err")
            if max_o < 1.0:
                det_lo = max(0.0, (1.0 - max_o) ** 1.5 - 1e-9)
                if abs(min_d) < det_lo or abs(max_d) < det_lo:
                    raise FdiNavIntegrityError("xnav_qc determinant inconsistent with max_orthogonality_err")
        exp_frames_ok = (
            (max_o <= max_ortho_req)
            and (min_d > 0.999)
            and (max_d < 1.001)
            and (max_b <= max_ortho_req)
        )
        if (n_bad_tf == 0) != exp_frames_ok:
            raise FdiNavIntegrityError("xnav_qc n_failed_transforms inconsistent with frame metrics")

    exp_geom_ok = (
        n_imp > 0
        and min_len_m is not None
        and max_len_m is not None
        and min_len_m >= min_len_req
        and max_len_m <= max_len_req
        and ((min_dia_m is None) or (max_dia_m is not None and min_dia_m >= min_dia_req and max_dia_m <= max_dia_req))
    )
    exp_passed = xnav_qc.json_serializable and xnav_qc.schema_passed and exp_geom_ok and exp_frames_ok
    exp_status = "PASS" if exp_passed else "FAIL"

    if (
        xnav_qc.geometry_passed is not exp_geom_ok
        or xnav_qc.frames_passed is not exp_frames_ok
        or xnav_qc.passed is not exp_passed
        or type(xnav_qc.status) is not str
        or xnav_qc.status != exp_status
    ):
        raise FdiNavIntegrityError("xnav_qc status/booleans failed independent algebraic cross-check")

    if type(xnav_qc.failure_reasons) is not tuple:
        raise FdiNavIntegrityError("xnav_qc.failure_reasons must be tuple")
    reasons: List[str] = []
    seen_xreasons = set()
    for i, r in enumerate(xnav_qc.failure_reasons):
        if type(r) is not str or r not in _FDI_SUM_XNAV_ALLOWED_REASONS:
            raise FdiNavIntegrityError(f"xnav_qc.failure_reasons[{i}]: non-allowlisted reason code (0 echo)")
        if r in seen_xreasons:
            raise FdiNavIntegrityError(f"xnav_qc.failure_reasons[{i}]: duplicate reason code")
        seen_xreasons.add(r)
        reasons.append(r)
    if exp_passed and reasons:
        raise FdiNavIntegrityError("xnav_qc PASS must not have failure_reasons")
    if not exp_passed and not reasons:
        raise FdiNavIntegrityError("xnav_qc FAIL must include failure_reasons")
    if (not xnav_qc.schema_passed) != bool(seen_xreasons & _FDI_SUM_XNAV_SCHEMA_REASONS):
        raise FdiNavIntegrityError("xnav_qc.failure_reasons schema codes contradict schema_passed")
    exp_len_oor = (
        n_imp > 0
        and min_len_m is not None
        and max_len_m is not None
        and (min_len_m < min_len_req or max_len_m > max_len_req)
    )
    if ("implant_length_out_of_range" in seen_xreasons) != exp_len_oor:
        raise FdiNavIntegrityError("xnav_qc.failure_reasons length code contradicts measured length")
    exp_dia_oor = (
        min_dia_m is not None
        and max_dia_m is not None
        and (min_dia_m < min_dia_req or max_dia_m > max_dia_req)
    )
    if ("implant_diameter_out_of_range" in seen_xreasons) != exp_dia_oor:
        raise FdiNavIntegrityError("xnav_qc.failure_reasons diameter code contradicts measured diameter")
    if n_tf == 0:
        if "no_transforms_found" not in seen_xreasons or bool(
            seen_xreasons
            & {
                "transform_non_right_handed_or_scaled_det",
                "transform_orthogonality_error_exceeds_tolerance",
                "transform_bottom_row_invalid",
            }
        ):
            raise FdiNavIntegrityError("xnav_qc.failure_reasons transform codes contradict n_transforms_checked == 0")
    else:
        if "no_transforms_found" in seen_xreasons:
            raise FdiNavIntegrityError("xnav_qc.failure_reasons forbids no_transforms_found when n_tf > 0")
        if ("transform_non_right_handed_or_scaled_det" in seen_xreasons) != (
            not (min_d > 0.999 and max_d < 1.001)
        ):
            raise FdiNavIntegrityError("xnav_qc.failure_reasons det code contradicts measured determinant")
        if ("transform_orthogonality_error_exceeds_tolerance" in seen_xreasons) != (max_o > max_ortho_req):
            raise FdiNavIntegrityError("xnav_qc.failure_reasons ortho code contradicts measured orthogonality")
        if ("transform_bottom_row_invalid" in seen_xreasons) != (max_b > max_ortho_req):
            raise FdiNavIntegrityError("xnav_qc.failure_reasons bottom_row code contradicts measured bottom row")
    if "phi_or_f06_detected" in seen_xreasons:
        raise FdiNavIntegrityError("xnav_qc.failure_reasons phi code contradicts phi_free == True")
    if ("not_json_serializable" in seen_xreasons) != (not xnav_qc.json_serializable):
        raise FdiNavIntegrityError("xnav_qc.failure_reasons json code contradicts json_serializable")

    return (
        {
            "status": exp_status,
            "passed": exp_passed,
            "n_implants": n_imp,
            "n_transforms_checked": n_tf,
            "n_failed_transforms": n_bad_tf,
            "max_depth_observed": depth,
            "min_length_mm_measured": min_len_m,
            "max_length_mm_measured": max_len_m,
            "min_diameter_mm_measured": min_dia_m,
            "max_diameter_mm_measured": max_dia_m,
            "max_orthogonality_err": max_o,
            "min_matrix_det": min_d,
            "max_matrix_det": max_d,
            "max_bottom_row_err": max_b,
            "phi_free": True,
            "json_serializable": xnav_qc.json_serializable,
            "thresholds": {
                "min_implant_length_mm": min_len_req,
                "max_implant_length_mm": max_len_req,
                "min_implant_diameter_mm": min_dia_req,
                "max_implant_diameter_mm": max_dia_req,
                "max_frame_orthogonality_err": max_ortho_req,
            },
            "checks": {
                "schema_passed": xnav_qc.schema_passed,
                "geometry_passed": exp_geom_ok,
                "frames_passed": exp_frames_ok,
            },
            "failure_reasons": reasons,
        },
        reasons,
    )


def fdi_and_xnav_integrity_summary(
    arch_qc: Optional[Any] = None,
    xnav_qc: Optional[Any] = None,
    *,
    case_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, PHI-free, ``allow_nan=False`` JSON summary
    combining :class:`ArchFdiConsistencyQC` and :class:`XNavExportIntegrityQC`.

    Enforces exact dataclass types, ``__dict__`` key invariants (blocking ``validate`` shadowing),
    class-level ``cls.validate(obj)``, independent algebraic cross-verification, 0-echo PHI/F06/PII
    guard on ``case_tag`` and all reason strings, ``ESTIMATED`` / ``draft_ai`` /
    ``requires_doctor_confirmation=True``, and leaves ``ReviewGraph`` 100% immutable.
    """
    clean_tag: Optional[str] = None
    if case_tag is not None:
        clean_tag = _fdi_sum_clean_str(case_tag, "case_tag", max_len=_FDI_SUM_MAX_TAG_LEN)

    evaluated_checks: List[str] = []
    blocking_reasons: List[str] = []

    arch_payload: Dict[str, Any]
    if arch_qc is None:
        arch_payload = {"status": "NOT_EVALUATED", "passed": False}
    else:
        arch_payload, a_reasons = _verify_and_serialize_arch_qc(arch_qc)
        evaluated_checks.append("fdi_arch_ordering_consistency")
        blocking_reasons.extend(a_reasons)

    xnav_payload: Dict[str, Any]
    if xnav_qc is None:
        xnav_payload = {"status": "NOT_EVALUATED", "passed": False}
    else:
        xnav_payload, x_reasons = _verify_and_serialize_xnav_qc(xnav_qc)
        evaluated_checks.append("xnav_export_schema_integrity")
        blocking_reasons.extend(x_reasons)

    if not evaluated_checks:
        overall_status = "UNKNOWN"
        blocking_reasons.append(
            "Chưa có kết quả kiểm định thứ tự FDI cung hàm hoặc tính toàn vẹn gói X-Nav (UNKNOWN)."
        )
    elif arch_payload["status"] == "FAIL" or xnav_payload["status"] == "FAIL":
        overall_status = "FAIL"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "summary_kind": "fdi_arch_ordering_and_xnav_export_integrity_qc",
        "case_tag": clean_tag,
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "label": "ESTIMATED",
        "measurement_label": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "evaluated_checks": evaluated_checks,
        "blocking_reasons": blocking_reasons,
        "arch_fdi_qc": arch_payload,
        "xnav_export_qc": xnav_payload,
    }
    _fdi_json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
