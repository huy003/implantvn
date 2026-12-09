"""K19 - Đăng ký IOS -> CBCT chỉ trên đỉnh thân răng (OPT-IN, không đổi ``ivn.reg``).

Ý tưởng (SlicerAutomatedDentalTools@ceebe4e, AREG_IOSCBCT/AREG_IOSCBCT.py:545-576 ``_crown_points``,
3D Slicer License BSD-style): lợi trên IOS không có đối ứng trên mặt men răng của CBCT; các đỉnh lợi
nằm gần răng nhưng lệch bề mặt kéo ICP trượt lệch một lượng cỡ độ lệch lợi. Chỉ cho đỉnh thân răng
quyết định tư thế; ma trận cứng sau đó áp cho cả lưới (lợi theo răng). Code dưới đây viết độc lập
bằng numpy (không chép mã AREG), chỉ lấy ý tưởng chọn tập con thân răng.

Cách làm: cắt IOS thành lưới con chỉ gồm tam giác có CẢ BA đỉnh là thân răng (đánh lại chỉ số), rồi
gọi nguyên :func:`ivn.reg.register_ios_to_cbct` (không đổi dòng nào) trên lưới con. Do đó mọi cổng của
reg.py chạy y nguyên, nhưng trên tập điểm thân răng. Khác biệt cần biết: ``icp_fitness`` và
``surface_rms_mm`` đo trên điểm thân răng, không so trực tiếp với số đo toàn cung (lợi không thể khớp
nên fitness toàn cung thấp hơn); pháp tuyến đỉnh ở mép cắt tính trên lưới con (AREG tính trên lưới đủ).

Quy ước (THAM_SO_MO, Lead quyết 10/12): ``min_crown_share``, mặt nạ bool và BỘ NGƯỠNG RIÊNG thân răng
(``crown_min_icp_fitness``, ``crown_max_surface_rms_mm``) đều bắt buộc, không mặc định; thiếu/sai ->
:class:`ivn.reg.RegistrationError`. Ngưỡng fitness/RMS toàn cung của ``config`` KHÔNG áp cho số đo thân
răng: chế độ thân răng thay chúng bằng bộ ngưỡng riêng; spread, drift, chirality, LOO, scale, TRE giữ
nguyên; ngưỡng thân răng KHÔNG được lỏng hơn config (``crown_min_icp_fitness`` >= ``config.min_icp_fitness``,
``crown_max_surface_rms_mm`` <= ``config.max_surface_rms_mm``, vi phạm -> raise); mọi đỉnh phải hữu hạn kể cả
ngoài mặt nạ. Số đo toàn cung (fitness/RMS của mọi đỉnh IOS tại tư thế cuối) chỉ được BÁO trong
``GateReport.metrics`` (``wholearch_*``), không gate. ``registration_mode`` ghi trong metrics và
``provenance``: ``crown_only`` (pose nhận theo tiêu chí thân răng), ``full_arch_equivalent`` (mặt nạ toàn True) hoặc
``full_arch_fallback``; ngưỡng đã áp ghi trong metrics (``applied_*``), lỗi tính số đo toàn cung (nếu có) ở ``wholearch_error``. Chế độ chỉ
bật khi caller gọi hàm này; pipeline mặc định không gọi. Tỉ lệ thân răng < ``min_crown_share`` hoặc
lưới con suy biến -> gọi đăng ký mặc định trên toàn lưới với ``config`` nguyên bản.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Optional

import numpy as np
from scipy.spatial import cKDTree

from ivn.geom.dicom_io import Volume
from ivn.frames import apply as _apply
from ivn.reg import (
    _ICP_FINAL_MAX_DIST_MM,
    _MIN_NORMAL_AGREEMENT,
    GateReport,
    RegistrationConfig,
    RegistrationError,
    RegistrationResult,
    _compute_vertex_normals,
    _extract_cbct_surface_and_arch_probe,
    _require_finite_float,
    _validate_points,
    register_ios_to_cbct,
)

_MIN_SUBMESH_FACES = 4


@dataclass(frozen=True)
class CrownRegistrationResult:
    """Kết quả đăng ký theo thân răng (``result.transform_ios_to_cbct`` áp cho TOÀN lưới IOS)."""

    result: RegistrationResult
    used_crown_mask: bool
    crown_share: float
    n_crown_vertices: int
    n_crown_faces: int
    fallback_reason: Optional[str]
    provenance: dict = field(default_factory=dict)


def _wholearch_stats(vertices, faces, cbct, result, register_kwargs):
    """Fitness/RMS của MỌI đỉnh IOS tại tư thế cuối (chỉ để báo; thử cả hai dấu pháp tuyến)."""
    try:
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        n = _compute_vertex_normals(v, f)
        ok = np.linalg.norm(n, axis=1) > 1e-9
        t = result.transform_ios_to_cbct
        p_fin = _apply(t, v[ok])
        n_fin = n[ok] @ t[:3, :3].T
        if isinstance(cbct, Volume):
            kw = register_kwargs
            dst, dn, _, _, _ = _extract_cbct_surface_and_arch_probe(
                cbct, np.asarray(cbct.affine, dtype=np.float64), cbct.spacing,
                np.vstack((p_fin, np.asarray(kw["fit_landmarks_cbct"], dtype=np.float64))),
                np.asarray(kw["fit_landmarks_cbct"], dtype=np.float64), kw.get("metal_gray_threshold"),
            )
        else:
            cv = np.asarray(cbct[0], dtype=np.float64)
            cn = _compute_vertex_normals(cv, np.asarray(cbct[1], dtype=np.int64))
            good = np.linalg.norm(cn, axis=1) > 1e-9
            dst, dn = cv[good], cn[good]
        if len(dst) < 3:
            return None, None, "target_surface_too_small"
        d, idx = cKDTree(dst).query(p_fin, k=1)
        best = None
        for sign in (1.0, -1.0):
            cos = np.einsum("ij,ij->i", n_fin, sign * dn[idx])
            inl = (d < _ICP_FINAL_MAX_DIST_MM) & (cos >= _MIN_NORMAL_AGREEMENT)
            fit = float(inl.sum()) / float(len(p_fin))
            rms = float(np.sqrt(np.mean(d[inl] ** 2))) if int(inl.sum()) >= 3 else None
            if best is None or fit > best[0]:
                best = (fit, rms)
        return best[0], best[1], None
    except (RegistrationError, np.linalg.LinAlgError) as exc:
        # Chỉ các lỗi dự kiến (đầu vào/đại số suy biến); mọi lỗi khác để nổi lên.
        return None, None, "%s: %s" % (type(exc).__name__, exc)


def crown_submesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    crown_vertex_mask: np.ndarray,
) -> "tuple[np.ndarray, np.ndarray]":
    """Lưới con: tam giác có cả ba đỉnh thuộc ``crown_vertex_mask``; đỉnh đánh lại chỉ số, giữ thứ tự."""
    mask = np.asarray(crown_vertex_mask, dtype=bool)
    f = np.asarray(faces)
    keep_faces = mask[f].all(axis=1)
    f_keep = f[keep_faces]
    used = np.zeros(len(mask), dtype=bool)
    used[f_keep.ravel()] = True
    remap = -np.ones(len(mask), dtype=np.int64)
    remap[used] = np.arange(int(used.sum()), dtype=np.int64)
    return np.asarray(vertices)[used], remap[f_keep]


def register_ios_to_cbct_crowns(
    ios_vertices: np.ndarray,
    ios_faces: np.ndarray,
    cbct_volume_or_surface: Any,
    *,
    crown_vertex_mask: np.ndarray,
    min_crown_share: float,
    crown_min_icp_fitness: float,
    crown_max_surface_rms_mm: float,
    **register_kwargs: Any,
) -> CrownRegistrationResult:
    """Như :func:`ivn.reg.register_ios_to_cbct` nhưng ICP chỉ dùng đỉnh thân răng.

    ``register_kwargs`` chuyển nguyên cho ``register_ios_to_cbct`` (``config``, landmark, ...).
    Ma trận trả về đã ở hệ ``CBCT_LPS`` cho toàn lưới IOS gốc (biến đổi cứng không phụ thuộc tập con).
    """
    share_min = _require_finite_float(min_crown_share, "min_crown_share")
    if not (0.0 < share_min <= 1.0):
        raise RegistrationError(f"min_crown_share phải thuộc (0, 1], nhận {share_min}")
    cfit = _require_finite_float(crown_min_icp_fitness, "crown_min_icp_fitness")
    crms = _require_finite_float(crown_max_surface_rms_mm, "crown_max_surface_rms_mm")
    if not (0.0 < cfit <= 1.0):
        raise RegistrationError(f"crown_min_icp_fitness phải thuộc (0, 1], nhận {cfit}")
    if crms <= 0.0:
        raise RegistrationError(f"crown_max_surface_rms_mm phải > 0, nhận {crms}")
    config = register_kwargs.get("config")
    if not isinstance(config, RegistrationConfig):
        raise RegistrationError("thiếu config (RegistrationConfig)")
    if cfit < float(config.min_icp_fitness):
        raise RegistrationError(
            f"crown_min_icp_fitness {cfit} không được thấp hơn config.min_icp_fitness {config.min_icp_fitness}")
    if crms > float(config.max_surface_rms_mm):
        raise RegistrationError(
            f"crown_max_surface_rms_mm {crms} không được cao hơn config.max_surface_rms_mm {config.max_surface_rms_mm}")
    # F2: mọi đỉnh (kể cả ngoài mặt nạ) phải hữu hạn, như đăng ký mặc định
    _validate_points(ios_vertices, "ios_vertices", min_count=3)
    mask = np.asarray(crown_vertex_mask)
    verts = np.asarray(ios_vertices)
    if mask.dtype != np.bool_ or mask.ndim != 1:
        raise RegistrationError("crown_vertex_mask phải là mảng bool 1 chiều")
    if verts.ndim != 2 or len(mask) != len(verts):
        raise RegistrationError(f"crown_vertex_mask có {len(mask)} phần tử, lưới IOS có {len(verts)} đỉnh")
    faces = np.asarray(ios_faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0 or not np.issubdtype(faces.dtype, np.integer):
        raise RegistrationError("ios_faces phải là mảng nguyên (M, 3) không rỗng")
    if int(faces.min()) < 0 or int(faces.max()) >= len(verts):
        raise RegistrationError("Chỉ số đỉnh trong ios_faces vượt ngoài lưới IOS")

    share = float(np.mean(mask))
    sub_v, sub_f = crown_submesh(verts, faces, mask)
    reason: Optional[str] = None
    if not math.isfinite(share) or share < share_min:
        reason = "crown_share_below_min"
    elif len(sub_f) < _MIN_SUBMESH_FACES or len(sub_v) < 3:
        reason = "crown_submesh_degenerate"

    mode = "full_arch_fallback" if reason else ("full_arch_equivalent" if bool(mask.all()) else "crown_only")
    prov = {
        "registration_mode": mode,
        "applied_min_icp_fitness": cfit if not reason else float(config.min_icp_fitness),
        "applied_max_surface_rms_mm": crms if not reason else float(config.max_surface_rms_mm),
        "config_min_icp_fitness": float(config.min_icp_fitness),
        "config_max_surface_rms_mm": float(config.max_surface_rms_mm),
        "crown_share": share,
        "min_crown_share": share_min,
        "crown_min_icp_fitness": cfit,
        "crown_max_surface_rms_mm": crms,
        "fallback_reason": reason,
        "note": (
            "pose nhận theo tiêu chí THÂN RĂNG (fitness/RMS đo trên đỉnh răng, ngưỡng riêng); "
            "số đo toàn cung chỉ báo, không gate"
            if mode == "crown_only" else (
                "mặt nạ toàn True: tương đương toàn cung, ngưỡng áp >= config" if reason is None
                else "mặt nạ không dùng; cổng toàn cung mặc định")
        ),
    }
    if reason is not None:
        res = register_ios_to_cbct(verts, faces, cbct_volume_or_surface, **register_kwargs)
        res = _with_provenance(res, prov, None, None)
        return CrownRegistrationResult(res, False, share, int(mask.sum()), int(len(sub_f)), reason, prov)

    kw = dict(register_kwargs)
    kw["config"] = replace(kw["config"], min_icp_fitness=cfit, max_surface_rms_mm=crms)
    res = register_ios_to_cbct(sub_v, sub_f, cbct_volume_or_surface, **kw)
    w_fit, w_rms, w_err = _wholearch_stats(verts, faces, cbct_volume_or_surface, res, register_kwargs)
    prov["wholearch_error"] = w_err
    res = _with_provenance(res, prov, w_fit, w_rms)
    return CrownRegistrationResult(res, True, share, int(mask.sum()), int(len(sub_f)), None, prov)


def _with_provenance(res, prov, w_fit, w_rms):
    metrics = dict(res.gate.metrics)
    crown_like = prov["registration_mode"] != "full_arch_fallback"
    metrics.update({
        "applied_min_icp_fitness": prov["applied_min_icp_fitness"],
        "applied_max_surface_rms_mm": prov["applied_max_surface_rms_mm"],
        "config_min_icp_fitness": prov["config_min_icp_fitness"],
        "config_max_surface_rms_mm": prov["config_max_surface_rms_mm"],
        "wholearch_error": prov.get("wholearch_error"),
        "registration_mode": prov["registration_mode"],
        "crown_fitness": res.icp_fitness if crown_like else None,
        "crown_surface_rms_mm": res.surface_rms_mm if crown_like else None,
        "wholearch_icp_fitness": w_fit if crown_like else res.icp_fitness,
        "wholearch_surface_rms_mm": w_rms if crown_like else res.surface_rms_mm,
        "wholearch_gated": not crown_like,
        "crown_share": prov["crown_share"],
    })
    gate = GateReport(passed=res.gate.passed, failed_gates=res.gate.failed_gates, metrics=metrics)
    return replace(res, gate=gate)
