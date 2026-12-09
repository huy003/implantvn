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

Quy ước (THAM_SO_MO): ``min_crown_share`` bắt buộc, không có mặc định; mặt nạ bool bắt buộc. Thiếu/sai
-> :class:`ivn.reg.RegistrationError`. Tỉ lệ thân răng < ``min_crown_share`` hoặc lưới con suy biến ->
KHÔNG dùng mặt nạ, gọi đăng ký mặc định trên toàn lưới (``used_crown_mask=False``), tức là hành vi
và cổng mặc định chứ không lỏng hơn.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional

import numpy as np

from ivn.reg import (
    RegistrationError,
    RegistrationResult,
    _require_finite_float,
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
    **register_kwargs: Any,
) -> CrownRegistrationResult:
    """Như :func:`ivn.reg.register_ios_to_cbct` nhưng ICP chỉ dùng đỉnh thân răng.

    ``register_kwargs`` chuyển nguyên cho ``register_ios_to_cbct`` (``config``, landmark, ...).
    Ma trận trả về đã ở hệ ``CBCT_LPS`` cho toàn lưới IOS gốc (biến đổi cứng không phụ thuộc tập con).
    """
    share_min = _require_finite_float(min_crown_share, "min_crown_share")
    if not (0.0 < share_min <= 1.0):
        raise RegistrationError(f"min_crown_share phải thuộc (0, 1], nhận {share_min}")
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

    if reason is not None:
        res = register_ios_to_cbct(verts, faces, cbct_volume_or_surface, **register_kwargs)
        return CrownRegistrationResult(res, False, share, int(mask.sum()), int(len(sub_f)), reason)

    res = register_ios_to_cbct(sub_v, sub_f, cbct_volume_or_surface, **register_kwargs)
    return CrownRegistrationResult(res, True, share, int(mask.sum()), int(len(sub_f)), None)
