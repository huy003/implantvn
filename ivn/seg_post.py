"""Hậu xử lý + kiểm chất lượng (QC) mask segmentation (K8). Chỉ numpy/scipy, Python 3.9.

Mọi phép nhận ``ivn.geom.grid.LabelMap`` (mask bool 3D [k, j, i] + affine voxel->LPS) và trả
``LabelMap`` MỚI cùng shape/affine; ndarray trần bị từ chối (fail closed). Mọi ngưỡng
(thể tích tối thiểu, số thành phần giữ lại, bán kính mm, khoảng thể tích kỳ vọng) do NGƯỜI GỌI
cấp, không có mặc định lâm sàng. Module này KHÔNG đổi trạng thái review của bất kỳ artifact nào.

Căn cứ:
- Giữ thành phần liên thông lớn nhất / lọc theo thể tích: Isensee et al., Nat. Methods 18:203-211
  (2021), doi:10.1038/s41592-020-01008-z (hậu xử lý nnU-Net "remove all but the largest
  connected component"); DentalSegmentator: Dot et al. 2024 (xóa đảo nhỏ theo thể tích mm³).
- Gán nhãn thành phần liên thông và lấp lỗ: ``scipy.ndimage.label`` / ``binary_fill_holes``.
- Hình thái học toán học nhị phân với phần tử cấu trúc: Serra, "Image Analysis and Mathematical
  Morphology" (1982). Phần tử cấu trúc ở đây là ellipsoid theo mm (cầu vật lý) nên đúng cho
  lưới dị hướng.

Quy ước: ``connectivity`` 6/18/26 là độ liên kết của VẬT THỂ khi gán nhãn thành phần.
Thể tích voxel = |det(A[:3,:3])| (mm³) từ affine, không giả định spacing đẳng hướng.
Trục mảng [k, j, i] ứng với cột affine 2, 1, 0 (xem ``LabelMap.spacing`` = (sx, sy, sz)).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from .frames import assert_rigid
from .geom.grid import GeometryError, LabelMap

__all__ = [
    "SegPostError",
    "STRUCTURE_ROLES",
    "IslandReport",
    "FillReport",
    "MorphReport",
    "LabelExpectation",
    "LabelQC",
    "MaskQCReport",
    "filter_islands",
    "fill_holes",
    "morph",
    "mask_qc_report",
    "arch_support_roi",
    "slice_signal_seed",
    "nearest_seed_labels_2d",
]

_VOLUME_RTOL = 1e-9
_CONNECTIVITY_RANK = {6: 1, 18: 2, 26: 3}
_MORPH_OPS = ("dilate", "erode", "open", "close")
_FOV_FACES = ("k_min", "k_max", "j_min", "j_max", "i_min", "i_max")


class SegPostError(Exception):
    """Lỗi hậu xử lý/QC mask — fail closed."""


def nearest_seed_labels_2d(seed_mask: np.ndarray, labels: np.ndarray):
    """SP!1403da610, 2D isotropic attribute probe. Return (IDs, distance² in pixels).

    Empty support is unknown. Equal distances prefer the leftmost seed,
    then the greater row index (reverse vertical sweep). No signed distance
    or physical spacing is inferred from this slice.
    """
    mask, ids = np.asarray(seed_mask), np.asarray(labels)
    if (mask.ndim != 2 or mask.dtype != bool or ids.shape != mask.shape
            or ids.dtype.kind not in "iu" or (ids < 0).any()):
        raise SegPostError("Expected a boolean seed mask and matching non-negative integer IDs")
    if not mask.any():
        return None
    height, width = mask.shape
    # Avoid the original unsigned-short sentinel W+H and its overflow.
    y = np.arange(height, dtype=np.int64)[:, None]
    above = np.maximum.accumulate(np.where(mask, y, -height), axis=0)
    below = np.minimum.accumulate(np.where(mask, y, 2 * height)[::-1], axis=0)[::-1]
    row = np.where(y - above < below - y, above, below)
    d2 = (y - row) ** 2
    columns = np.flatnonzero(mask.any(axis=0)).tolist()
    x = np.arange(width, dtype=np.int64)
    if len(columns) == 1:
        col = columns[0]
        return np.broadcast_to(ids[row[:, col], col, None], mask.shape).copy(), (
            d2[:, col, None] + (x - col) ** 2)
    out = np.empty_like(ids)
    for j, costs in enumerate(d2):
        # Lower envelope of parabolas. The new column wins strictly
        # *after* the intersection, including for negative numerators.
        sites, starts = [], []
        for b in columns:
            while sites:
                a = sites[-1]
                delta = b*b + int(costs[b]) - a*a - int(costs[a])
                start = delta // (2 * (b - a)) + 1
                if start > starts[-1]:
                    break
                sites.pop()
                starts.pop()
            starts.append(start if sites else 0)
            sites.append(b)
        winner = np.asarray(sites)[np.searchsorted(starts, x, side="right") - 1]
        out[j] = ids[row[j, winner], winner]
        d2[j] = costs[winner] + (x - winner) ** 2
    return out, d2


# --------------------------------------------------------------------------- helpers
def _require_labelmap(lm: object, name: str = "labelmap") -> LabelMap:
    if not isinstance(lm, LabelMap):
        raise SegPostError(
            f"{name}: phải là ivn.geom.grid.LabelMap (kèm affine), nhận {type(lm).__name__}; "
            "ndarray trần bị từ chối để chặn lệch lưới."
        )
    return lm


STRUCTURE_ROLES = ("hazard", "support")


def _require_role(role: object) -> str:
    """``hazard`` = cấu trúc cần TRÁNH (ống thần kinh, xoang): mất voxel làm khoảng cách tăng giả
    (báo an toàn giả) -> cấm mọi phép có thể bớt voxel. ``support`` = xương, răng."""
    if role not in STRUCTURE_ROLES:
        raise SegPostError(f"structure_role: bắt buộc, chỉ nhận 'hazard' hoặc 'support', nhận {role!r}")
    return role  # type: ignore[return-value]


def _loss_warning(name: str, lost_vox: int, before_vox: int, vv: float, what: str) -> str:
    pct = 100.0 * lost_vox / before_vox if before_vox else 0.0
    return f"{name}: {what} làm MẤT {lost_vox * vv:.3f} mm³ ({pct:.2f}% thể tích) của cấu trúc; cần người duyệt."


def _require_label(label: object) -> str:
    if not isinstance(label, str) or not label.strip():
        raise SegPostError(f"label: phải là chuỗi tên nhãn không rỗng, nhận {label!r}")
    return label


def _positive_finite(value: object, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise SegPostError(f"{name}: phải là số thực hữu hạn, nhận {value!r}")
    v = float(value)
    if not math.isfinite(v) or v < 0.0 or (v == 0.0 and not allow_zero):
        raise SegPostError(f"{name}: phải hữu hạn và {'>= 0' if allow_zero else '> 0'}, nhận {value!r}")
    return v


def _voxel_volume_mm3(lm: LabelMap) -> float:
    return float(abs(np.linalg.det(lm.affine[:3, :3])))


def _array_spacing_kji(lm: LabelMap) -> Tuple[float, float, float]:
    sx, sy, sz = lm.spacing
    return (sz, sy, sx)  # trục mảng 0=k, 1=j, 2=i


def _array_metric_kji(lm: LabelMap) -> np.ndarray:
    """Ma trận metric đối xứng G = A_kji^T A_kji theo thứ tự trục mảng [k, j, i]."""
    a_kji = lm.affine[:3, [2, 1, 0]]
    g = a_kji.T @ a_kji
    return 0.5 * (g + g.T)


def _structure(connectivity: object) -> np.ndarray:
    if isinstance(connectivity, bool) or connectivity not in _CONNECTIVITY_RANK:
        raise SegPostError(f"connectivity: chỉ nhận 6, 18 hoặc 26, nhận {connectivity!r}")
    return ndi.generate_binary_structure(3, _CONNECTIVITY_RANK[connectivity])


def _bbox_slices(mask: np.ndarray, pad: int = 0) -> Optional[Tuple[slice, slice, slice]]:
    """Hộp bao của voxel True, nới ``pad`` voxel mỗi phía (kẹp vào biên mảng). None nếu rỗng."""
    objs = ndi.find_objects(mask.astype(np.uint8, copy=False))
    if not objs:
        return None
    sl = objs[0]
    return tuple(
        slice(max(0, s.start - pad), min(mask.shape[a], s.stop + pad)) for a, s in enumerate(sl)
    )  # type: ignore[return-value]


def _wrap(out: np.ndarray, src: LabelMap) -> LabelMap:
    if out.shape != src.data.shape or out.dtype != np.dtype(bool):
        raise SegPostError("Nội bộ: kết quả sai shape/dtype (bug)")
    res = LabelMap(out, src.affine.copy())
    if res.shape != src.shape or not np.array_equal(res.affine, src.affine):
        raise SegPostError("Nội bộ: affine/shape không được giữ nguyên (bug)")
    return res


def _label_components(mask: np.ndarray, structure: np.ndarray):
    """Trả (labeled_cropped, n, crop_slices, sizes[1..n]) hoặc (None, 0, None, [])."""
    bb = _bbox_slices(mask)
    if bb is None:
        return None, 0, None, np.zeros(0, dtype=np.int64)
    sub = mask[bb]
    labeled, n = ndi.label(sub, structure=structure)
    sizes = np.bincount(labeled.ravel(), minlength=n + 1)[1:]
    return labeled, int(n), bb, sizes


def slice_signal_seed(signal_ji: np.ndarray) -> Optional[Tuple[int, int]]:
    """R33-02 representative (i, j) on a raw segmentation tensor, never HU.

    140d74620 sums a half-open row and 140d76e50 truncates to int32.
    140d74840/140d76ee0 read a single float. Both loops in 140d749e0
    exclude the final index. A missing run has no representative.
    """
    if (not isinstance(signal_ji, np.ndarray) or signal_ji.ndim != 2
            or signal_ji.dtype.kind not in "bf"):
        raise SegPostError("Expected a 2D bool mask or floating segmentation signal")
    with np.errstate(over="ignore", invalid="ignore"):
        values = signal_ji[:-1, :-1].astype(np.float32, copy=False)
        if not values.size:
            return None
        sums = values.sum(axis=1, dtype=np.float32)
    if (not np.isfinite(sums).all() or np.any(sums >= 2**31)
            or np.any(sums < -(2**31))):
        raise SegPostError("Invalid segmentation row sum")
    # Strict increase from initial score 0, with row 0 as the fallback.
    j = int(np.maximum(sums.astype(np.int32), 0).argmax())
    above = values[j] > np.float32(0.1)
    edges = np.flatnonzero(np.diff(above, prepend=False, append=False))
    if not edges.size:
        return None
    starts, stops = edges[::2], edges[1::2]
    winner = int((stops - starts).argmax())
    return int((starts[winner] + stops[winner] - 1) // 2), j


def arch_support_roi(
    support: LabelMap, *, jaw: str, arch_lps: Optional[np.ndarray], structure_role: str,
) -> Tuple[LabelMap, dict]:
    """Compare a tentative base cut with the intact jaw on the SAME LPS grid.

    R15, 14147c4c0. Use the fitted R→L arch instead of assigning anatomical
    signs to PCA axes. Only a working ROI is returned, never a replacement
    for the source segmentation or evidence for numbering a tooth.
    """
    lm = _require_labelmap(support)
    if _require_role(structure_role) != "support":
        raise SegPostError("Base crop is forbidden for hazards")
    if jaw not in ("upper", "lower"):
        raise SegPostError("Expected one jaw")
    count = int(np.count_nonzero(lm.data))
    report = {"original_voxels": count, "roi_voxels": count, "status": "unchanged"}

    def unchanged(reason):
        return _wrap(lm.data.copy(), lm), {**report, "reason": reason}

    if arch_lps is None or not count:
        return unchanged("missing_arch_or_support")
    if (not isinstance(arch_lps, np.ndarray) or arch_lps.ndim != 2 or arch_lps.shape[1] != 3
            or len(arch_lps) < 3 or arch_lps.dtype.kind not in "fiu"
            or not np.isfinite(arch_lps).all()):
        raise SegPostError("Invalid CBCT_LPS arch")
    points = arch_lps.astype(float, copy=False)
    right, left = points[0], points[-1]
    chord = left - right
    if chord[0] <= 0:
        raise SegPostError("Arch must run from patient right to left in LPS")
    center = (right + left) / 2
    x = chord / np.linalg.norm(chord)
    # Fit an occlusal plane from posterior endpoints and the anterior bend.
    cross = np.cross(x, center - points)
    z = cross[np.argmax(np.linalg.norm(cross, axis=1))]
    if z[2] <= 0:
        return unchanged("ambiguous_plane")
    z = z / np.linalg.norm(z)
    frame = np.eye(4)
    frame[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    frame[:3, 3] = center
    assert_rigid(frame, name="arch_to_lps")

    # Project foreground centres only. No voxel is moved, mirrored or relabelled.
    kji = np.argwhere(lm.data)
    linear = frame[:3, :3].T @ lm.affine[:3, :3]
    xyz = kji[:, ::-1] @ linear.T + frame[:3, :3].T @ (lm.affine[:3, 3] - center)
    xy, height = xyz[:, :2], xyz[:, 2]
    depth = height.max() - height if jaw == "lower" else height - height.min()
    span = np.ptp(xy, axis=0)
    if np.any(span <= 0):
        return unchanged("degenerate_span")
    # Observed BSR cut search (mm), not a clinical margin. Retain all
    # components in the slab, using the largest only to verify its extent.
    required = np.minimum(50.0, 0.8 * span)
    lo, hi = 7.0, 20.0
    best = None
    for _ in range(5):
        trial = (lo + hi) / 2
        keep = depth <= trial
        indices = kji[keep]
        local = indices - indices.min(axis=0)
        slab = np.zeros(local.max(axis=0) + 1, dtype=bool)
        slab[tuple(local.T)] = True
        components, _ = ndi.label(slab)
        ids = components[tuple(local.T)]
        del components, slab
        largest = np.bincount(ids).argmax()
        region = xy[keep][ids == largest]
        if (np.all(np.ptp(region, axis=0) >= required)
                and region[:, 0].min() < 0 < region[:, 0].max()):
            best = trial, region
            hi = trial
        else:
            lo = trial
    if best is None:
        return unchanged("insufficient_bilateral_span")
    cut, region = best
    if cut >= depth.max():
        return unchanged("no_base")
    # A solid base can itself satisfy the span test. Require the observed
    # BSR horseshoe opening (>60° in 360 bins) on the proposed ROI, towards
    # posterior in the anchored frame. Never rotate an ambiguous mask to fit.
    centered = region - (region.min(axis=0) + region.max(axis=0)) / 2
    angles = np.degrees(np.arctan2(centered[:, 1], centered[:, 0])) % 360
    bins = np.unique(np.floor(angles).astype(int))
    gaps = np.diff(bins, append=bins[0] + 360) - 1
    gap = int(gaps.argmax())
    opening = (bins[gap] + 1 + gaps[gap] / 2) % 360
    if gaps[gap] <= 60 or not 0 < opening < 180 or np.count_nonzero(gaps == gaps[gap]) > 1:
        return unchanged("ambiguous_horseshoe")
    out = np.zeros(lm.shape, dtype=bool)
    out[tuple(kji[depth <= cut].T)] = True
    report.update(status="ESTIMATED", roi_voxels=int(out.sum()), depth_mm=cut,
                  preset_source="bsr_observed")
    return _wrap(out, lm), report


# --------------------------------------------------------------------------- filter_islands
@dataclass(frozen=True)
class IslandReport:
    label: str
    connectivity: int
    criterion: str  # "min_volume_mm3" | "keep_largest_n"
    criterion_value: float
    voxel_volume_mm3: float
    components_before: int
    components_after: int
    kept_volumes_mm3: Tuple[float, ...]
    removed_volumes_mm3: Tuple[float, ...]
    removed_voxels: int
    volume_before_mm3: float
    volume_after_mm3: float
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "label": self.label, "connectivity": self.connectivity, "criterion": self.criterion,
            "criterion_value": self.criterion_value, "voxel_volume_mm3": self.voxel_volume_mm3,
            "components_before": self.components_before, "components_after": self.components_after,
            "kept_volumes_mm3": list(self.kept_volumes_mm3),
            "removed_volumes_mm3": list(self.removed_volumes_mm3),
            "removed_voxels": self.removed_voxels, "volume_before_mm3": self.volume_before_mm3,
            "volume_after_mm3": self.volume_after_mm3, "warnings": list(self.warnings),
        }


def filter_islands(
    labelmap: LabelMap,
    label: str,
    *,
    structure_role: str,
    min_volume_mm3: Optional[float] = None,
    keep_largest_n: Optional[int] = None,
    connectivity: int = 26,
) -> Tuple[LabelMap, IslandReport]:
    """Bỏ thành phần liên thông nhỏ. BẮT BUỘC đúng một trong ``min_volume_mm3`` / ``keep_largest_n``.

    - ``min_volume_mm3``: giữ thành phần có thể tích >= ngưỡng (bằng đúng ngưỡng thì GIỮ; so sánh
      có dung sai tương đối 1e-9 cho sai số dấu phẩy động của spacing).
    - ``keep_largest_n``: giữ n thành phần lớn nhất (nnU-Net: n=1). Hòa kích thước: thành phần
      gặp trước theo thứ tự quét mảng (k, j, i) thắng — tất định.
    Mask rỗng hợp lệ (0 thành phần, kèm cảnh báo). Mask nguồn không bị sửa.
    """
    lm = _require_labelmap(labelmap)
    name = _require_label(label)
    role = _require_role(structure_role)
    if role == "hazard":
        raise SegPostError(
            f"filter_islands({name!r}): cấu trúc 'hazard' (ống thần kinh/xoang) không được bớt voxel "
            "(khoảng cách tới nó sẽ tăng giả); chỉ cho phép dilate/close/fill_holes."
        )
    if (min_volume_mm3 is None) == (keep_largest_n is None):
        raise SegPostError("Phải truyền đúng một trong min_volume_mm3 hoặc keep_largest_n.")
    structure = _structure(connectivity)
    if min_volume_mm3 is not None:
        thr = _positive_finite(min_volume_mm3, "min_volume_mm3")
        crit, crit_val = "min_volume_mm3", thr
    else:
        if isinstance(keep_largest_n, bool) or not isinstance(keep_largest_n, (int, np.integer)) or keep_largest_n < 1:
            raise SegPostError(f"keep_largest_n: phải là số nguyên >= 1, nhận {keep_largest_n!r}")
        crit, crit_val = "keep_largest_n", float(keep_largest_n)

    vv = _voxel_volume_mm3(lm)
    labeled, n, bb, sizes = _label_components(lm.data, structure)
    warns = []
    if n == 0:
        warns.append(f"{name}: mask rỗng, không có thành phần nào.")
        rep = IslandReport(name, connectivity, crit, crit_val, vv, 0, 0, (), (), 0, 0.0, 0.0, tuple(warns))
        return _wrap(lm.data.copy(), lm), rep

    if crit == "min_volume_mm3":
        keep = (sizes * vv) >= thr * (1.0 - _VOLUME_RTOL)
    else:
        order = np.argsort(-sizes, kind="stable")[: int(keep_largest_n)]
        keep = np.zeros(n, dtype=bool)
        keep[order] = True

    lut = np.zeros(n + 1, dtype=bool)
    lut[1:] = keep
    out = np.zeros(lm.data.shape, dtype=bool)
    out[bb] = lut[labeled]

    kept_v = tuple(float(s * vv) for s in sizes[keep])
    rem_v = tuple(float(s * vv) for s in sizes[~keep])
    total = int(sizes.sum())
    kept_vox = int(sizes[keep].sum())
    if not keep.any():
        warns.append(f"{name}: mọi thành phần đều bị loại (mask kết quả rỗng).")
    if total - kept_vox > 0:
        warns.append(_loss_warning(name, total - kept_vox, total, vv, "lọc đảo"))
    rep = IslandReport(
        name, connectivity, crit, crit_val, vv, n, int(keep.sum()), kept_v, rem_v,
        total - kept_vox, total * vv, kept_vox * vv, tuple(warns),
    )
    return _wrap(out, lm), rep


# --------------------------------------------------------------------------- fill_holes
@dataclass(frozen=True)
class FillReport:
    label: str
    mode: str
    background_connectivity: int
    voxels_before: int
    voxels_added: int
    volume_added_mm3: float
    added_fraction: float
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "label": self.label, "mode": self.mode,
            "background_connectivity": self.background_connectivity,
            "voxels_before": self.voxels_before, "voxels_added": self.voxels_added,
            "volume_added_mm3": self.volume_added_mm3, "added_fraction": self.added_fraction,
            "warnings": list(self.warnings),
        }


def _parse_fill_mode(mode: object) -> Optional[int]:
    if mode == "3d":
        return None
    if isinstance(mode, str) and mode.startswith("per_slice_axis="):
        try:
            ax = int(mode.split("=", 1)[1])
        except ValueError:
            ax = -1
        if ax in (0, 1, 2):
            return ax
    raise SegPostError(f"mode: chỉ nhận '3d' hoặc 'per_slice_axis=0|1|2' (trục mảng k,j,i), nhận {mode!r}")


def fill_holes(
    labelmap: LabelMap,
    label: str,
    *,
    structure_role: str,
    mode: str = "3d",
    background_connectivity: int = 6,
    max_added_fraction: Optional[float] = None,
) -> Tuple[LabelMap, FillReport]:
    """Lấp lỗ KÍN (phần nền không nối với biên mảng). Lỗ hở ra biên không bị lấp.

    ``mode="3d"``: nền được xem là nối thông khi liên kết ``background_connectivity`` (6 mặc
    định như ``scipy.ndimage.binary_fill_holes``; 26 = bảo thủ hơn, lấp ít hơn).
    ``mode="per_slice_axis=k"``: lấp riêng từng lát 2D vuông góc trục mảng k (0,1,2 = k,j,i);
    một lỗ chỉ cần kín trong lát đó. ``max_added_fraction`` (tùy chọn, người gọi cấp): vượt thì
    thêm CẢNH BÁO (không tự hoàn tác).
    """
    lm = _require_labelmap(labelmap)
    name = _require_label(label)
    _require_role(structure_role)
    axis = _parse_fill_mode(mode)
    if isinstance(background_connectivity, bool) or background_connectivity not in _CONNECTIVITY_RANK:
        raise SegPostError(f"background_connectivity: chỉ nhận 6, 18 hoặc 26, nhận {background_connectivity!r}")
    if max_added_fraction is not None:
        maxf = _positive_finite(max_added_fraction, "max_added_fraction", allow_zero=True)
    else:
        maxf = None

    struct = ndi.generate_binary_structure(3, _CONNECTIVITY_RANK[background_connectivity])
    if axis is not None:
        # Không cho nền lan giữa các lát: bỏ mọi phần tử cấu trúc lệch theo trục lát.
        struct = struct.copy()
        idx: list = [slice(None)] * 3
        idx[axis] = 0
        struct[tuple(idx)] = False
        idx[axis] = 2
        struct[tuple(idx)] = False

    before = int(np.count_nonzero(lm.data))
    bb = _bbox_slices(lm.data)
    out = lm.data.copy()
    if bb is not None:
        # Nới 1 voxel để nền bao quanh bbox nối với "biên" của vùng crop; biên mảng thật vẫn
        # là biên (kẹp), nên lỗ hở ra biên mảng không bị lấp.
        bbp = _bbox_slices(lm.data, pad=1)
        sub = lm.data[bbp]
        filled = ndi.binary_fill_holes(sub, structure=struct)
        out[bbp] = filled
    added = int(np.count_nonzero(out)) - before
    vv = _voxel_volume_mm3(lm)
    frac = (added / before) if before else 0.0
    warns = []
    if before == 0:
        warns.append(f"{name}: mask rỗng, không có gì để lấp.")
    if added > 0:
        warns.append(
            f"{name}: lấp lỗ THÊM {added} voxel ({added * vv:.3f} mm³, {100.0 * frac:.2f}% thể tích); "
            "có thể đổi topology (vd khoang kín thật); cần người duyệt."
        )
    if maxf is not None and frac > maxf:
        warns.append(f"{name}: lấp thêm {frac:.4f} tỉ lệ thể tích, vượt ngưỡng người gọi cấp {maxf:.4f}; cần duyệt.")
    rep = FillReport(name, mode, background_connectivity, before, added, added * vv, frac, tuple(warns))
    return _wrap(out, lm), rep


# --------------------------------------------------------------------------- morph
@dataclass(frozen=True)
class MorphReport:
    label: str
    op: str
    radius_mm: float
    structure_shape_kji: Tuple[int, int, int]
    radius_voxels_kji: Tuple[int, int, int]
    voxels_before: int
    voxels_after: int
    voxels_added: int
    voxels_removed: int
    volume_before_mm3: float
    volume_after_mm3: float
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        for k in ("structure_shape_kji", "radius_voxels_kji", "warnings"):
            d[k] = list(d[k])
        return d


def _ellipsoid_structure(
    radius_mm: float,
    spacing_kji: Sequence[float],
    *,
    metric_kji: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Phần tử cấu trúc: voxel có tâm cách tâm <= radius_mm (khoảng cách Euclid vật lý).

    Khi truyền ``metric_kji`` (G = A_kji^T A_kji), giữ đầy đủ hạng tử chéo của lưới affine
    và dùng biên tìm kiếm bảo thủ ``r * sqrt((G^-1)_aa)``.
    """
    if metric_kji is None:
        sp = np.asarray(spacing_kji, dtype=np.float64)
        g = np.diag(sp * sp)
    else:
        g = np.asarray(metric_kji, dtype=np.float64)
        g = 0.5 * (g + g.T)
    g_inv = np.linalg.inv(g)
    rv = [
        int(math.floor(radius_mm * math.sqrt(max(0.0, float(g_inv[a, a])) * (1.0 + 1e-9)) + 1e-9))
        for a in range(3)
    ]
    kk, jj, ii = np.meshgrid(
        *(np.arange(-r, r + 1, dtype=np.float64) / radius_mm for r in rv),
        indexing="ij",
    )
    d2 = (
        g[0, 0] * (kk * kk)
        + g[1, 1] * (jj * jj)
        + g[2, 2] * (ii * ii)
        + 2.0 * (g[0, 1] * (kk * jj) + g[0, 2] * (kk * ii) + g[1, 2] * (jj * ii))
    )
    st = d2 <= (1.0 + 1e-9)
    for ax in range(3):
        while rv[ax] > 0 and not st.take(0, axis=ax).any():
            sl = [slice(None)] * 3
            sl[ax] = slice(1, -1)
            st = st[tuple(sl)]
            rv[ax] -= 1
    return st, (rv[0], rv[1], rv[2])


def morph(
    labelmap: LabelMap,
    label: str,
    op: str,
    radius_mm: float,
    *,
    structure_role: str,
) -> Tuple[LabelMap, MorphReport]:
    """Giãn/co/mở/đóng bằng cầu vật lý bán kính ``radius_mm`` (mm), đúng với spacing dị hướng.

    Voxel nằm trong cầu nếu khoảng cách tâm-tâm (mm) <= bán kính; bán kính theo mỗi trục thực
    tế được lượng tử về bội nguyên của spacing trục đó (sai số < 1 voxel của trục). Biên mảng
    coi là nền (co ăn vào từ biên FOV; đóng có thể mòn ở biên FOV — xem K8.md). Nếu bán kính
    nhỏ hơn mọi spacing, phần tử là 1 voxel và phép toán không đổi gì (có cảnh báo).
    """
    lm = _require_labelmap(labelmap)
    name = _require_label(label)
    role = _require_role(structure_role)
    if op not in _MORPH_OPS:
        raise SegPostError(f"op: chỉ nhận {_MORPH_OPS}, nhận {op!r}")
    if role == "hazard" and op in ("erode", "open"):
        raise SegPostError(
            f"morph({name!r}, {op!r}): cấu trúc 'hazard' không được bớt voxel; chỉ cho dilate/close."
        )
    r_mm = _positive_finite(radius_mm, "radius_mm")
    sp = _array_spacing_kji(lm)
    st, rv = _ellipsoid_structure(r_mm, sp, metric_kji=_array_metric_kji(lm))
    warns = []
    if not st.any() or st.sum() == 1:
        warns.append(f"{name}: radius_mm={r_mm} nhỏ hơn mọi spacing {tuple(round(s,4) for s in sp)}; phép toán không đổi gì.")

    before = int(np.count_nonzero(lm.data))
    out = lm.data.copy()
    if before and st.sum() > 1:
        pad = 2 * max(rv) + 1
        bb = _bbox_slices(lm.data, pad=pad)
        sub = lm.data[bb]
        if op == "dilate":
            res = ndi.binary_dilation(sub, structure=st)
        elif op == "erode":
            res = ndi.binary_erosion(sub, structure=st, border_value=0)
        elif op == "open":
            res = ndi.binary_dilation(ndi.binary_erosion(sub, structure=st, border_value=0), structure=st)
        else:
            res = ndi.binary_erosion(ndi.binary_dilation(sub, structure=st), structure=st, border_value=0)
        out[bb] = res
    elif before == 0:
        warns.append(f"{name}: mask rỗng.")
    vv = _voxel_volume_mm3(lm)
    if role == "hazard":
        # close có thể mòn ở biên FOV (border_value=0): hazard luôn phải ⊇ mask gốc.
        lost = int(np.count_nonzero(lm.data & ~out))
        if lost:
            out |= lm.data
            warns.append(f"{name}: {lost} voxel biên FOV bị mòn bởi {op}; đã khôi phục (hazard không được bớt).")
    after = int(np.count_nonzero(out))
    added = int(np.count_nonzero(out & ~lm.data))
    removed = int(np.count_nonzero(lm.data & ~out))
    if removed:
        warns.append(_loss_warning(name, removed, before, vv, op))
    rep = MorphReport(
        name, op, r_mm, tuple(int(s) for s in st.shape), rv, before, after, added, removed,
        before * vv, after * vv, tuple(warns),
    )
    return _wrap(out, lm), rep


# --------------------------------------------------------------------------- QC
@dataclass(frozen=True)
class LabelExpectation:
    """Kỳ vọng do người gọi cấp (không có mặc định). Trường None = không kiểm trường đó."""

    volume_mm3_range: Optional[Tuple[float, float]] = None
    max_components: Optional[int] = None
    may_touch_fov: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.volume_mm3_range is not None:
            try:
                lo, hi = self.volume_mm3_range
            except (TypeError, ValueError):
                raise SegPostError("volume_mm3_range: phải là (min, max)")
            lo = _positive_finite(lo, "volume_mm3_range[0]", allow_zero=True)
            hi = _positive_finite(hi, "volume_mm3_range[1]", allow_zero=True)
            if lo > hi:
                raise SegPostError(f"volume_mm3_range: min {lo} > max {hi}")
            object.__setattr__(self, "volume_mm3_range", (lo, hi))
        if self.max_components is not None:
            if isinstance(self.max_components, bool) or not isinstance(self.max_components, (int, np.integer)) or self.max_components < 0:
                raise SegPostError(f"max_components: phải là số nguyên >= 0, nhận {self.max_components!r}")
        if self.may_touch_fov is not None and not isinstance(self.may_touch_fov, bool):
            raise SegPostError("may_touch_fov: phải là bool hoặc None")
        if self.volume_mm3_range is None and self.max_components is None and self.may_touch_fov is None:
            raise SegPostError("LabelExpectation rỗng: cần ít nhất một kỳ vọng")


@dataclass(frozen=True)
class LabelQC:
    name: str
    voxels: int
    volume_mm3: float
    components: int
    largest_component_mm3: float
    bbox_lps_min: Optional[Tuple[float, float, float]]
    bbox_lps_max: Optional[Tuple[float, float, float]]
    touches_fov_faces: Tuple[str, ...]


@dataclass(frozen=True)
class MaskQCReport:
    labels: Mapping[str, LabelQC]
    overlaps: Tuple[Tuple[str, str, int, float], ...]  # (a, b, voxels, mm3)
    warnings: Tuple[str, ...]
    unchecked_labels: Tuple[str, ...]  # nhãn không có expectation
    evaluated: bool  # True nếu người gọi cấp expectations (mới có kết luận pass/fail)
    passed: Optional[bool]  # None nếu chưa đánh giá
    review_effect: str = "none"  # báo cáo QC không bao giờ đổi trạng thái review

    def to_dict(self) -> dict:
        return {
            "labels": {k: {**v.__dict__, "touches_fov_faces": list(v.touches_fov_faces)} for k, v in self.labels.items()},
            "overlaps": [list(o) for o in self.overlaps],
            "warnings": list(self.warnings), "unchecked_labels": list(self.unchecked_labels),
            "evaluated": self.evaluated, "passed": self.passed, "review_effect": self.review_effect,
        }


def _fov_faces(mask: np.ndarray) -> Tuple[str, ...]:
    hits = []
    for ax, ch in enumerate("kji"):
        if mask.take(0, axis=ax).any():
            hits.append(f"{ch}_min")
        if mask.take(mask.shape[ax] - 1, axis=ax).any():
            hits.append(f"{ch}_max")
    return tuple(hits)


def mask_qc_report(
    masks: Mapping[str, LabelMap],
    *,
    expectations: Optional[Mapping[str, LabelExpectation]] = None,
    connectivity: int = 26,
) -> MaskQCReport:
    """Đo thể tích/số thành phần/bbox LPS/chạm biên FOV/chồng lấn cho từng nhãn.

    ``masks``: ``{tên_nhãn: LabelMap}`` (LabelMap là mask bool một nhãn; mọi mask phải cùng
    shape + affine). Không có ``expectations`` → chỉ đo, ``passed=None``. Có ``expectations``
    → cảnh báo cho mỗi vi phạm (``passed`` = không có cảnh báo). Chồng lấn giữa hai nhãn luôn
    được báo như cảnh báo. KHÔNG đụng tới trạng thái review (draft_ai vẫn là draft_ai).
    """
    if not isinstance(masks, Mapping) or not masks:
        raise SegPostError("masks: phải là Mapping[str, LabelMap] không rỗng")
    structure = _structure(connectivity)
    items = []
    for nm, lm in masks.items():
        _require_label(nm)
        items.append((nm, _require_labelmap(lm, f"masks[{nm!r}]")))
    ref = items[0][1]
    for nm, lm in items[1:]:
        if lm.shape != ref.shape or float(np.max(np.abs(lm.affine - ref.affine))) > 1e-5:
            raise SegPostError(f"masks[{nm!r}]: khác shape/affine với {items[0][0]!r} (lệch lưới)")
    exp_items = None
    if expectations is not None:
        if not isinstance(expectations, Mapping):
            raise SegPostError("expectations: phải là Mapping[str, LabelExpectation] không rỗng hoặc None")
        exp_items = list(expectations.items())
        if not exp_items:
            raise SegPostError(
                "expectations: mapping rỗng không hợp lệ (0 tiêu chí QC); "
                "truyền None nếu chỉ đo không đánh giá"
            )
        for k, v in exp_items:
            _require_label(k)
            if not isinstance(v, LabelExpectation):
                raise SegPostError(f"expectations[{k!r}]: phải là LabelExpectation")

    vv = _voxel_volume_mm3(ref)
    stats = {}
    for nm, lm in items:
        nvox = int(np.count_nonzero(lm.data))
        bb = _bbox_slices(lm.data)
        _, ncomp, _, sizes = _label_components(lm.data, structure)
        if bb is None:
            bmin = bmax = None
        else:
            lo = [s.start for s in bb]  # k, j, i
            hi = [s.stop - 1 for s in bb]
            corners = np.array(
                [[i, j, k, 1.0] for k, j, i in itertools.product((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2]))]
            )
            pts = (lm.affine @ corners.T).T[:, :3]
            bmin = tuple(float(x) for x in pts.min(axis=0))
            bmax = tuple(float(x) for x in pts.max(axis=0))
        stats[nm] = LabelQC(
            nm, nvox, nvox * vv, ncomp, float(sizes.max() * vv) if ncomp else 0.0,
            bmin, bmax, _fov_faces(lm.data) if nvox else (),
        )

    warns = []
    overlaps = []
    for (na, a), (nb, b) in itertools.combinations(items, 2):
        ov = int(np.count_nonzero(a.data & b.data))
        if ov:
            overlaps.append((na, nb, ov, ov * vv))
            warns.append(f"Chồng lấn {na} / {nb}: {ov} voxel ({ov * vv:.3f} mm³).")

    unchecked = []
    checks_run = 0
    if exp_items is not None:
        exp_map = dict(exp_items)
        for k, _ in exp_items:
            if k not in stats:
                warns.append(f"Thiếu nhãn kỳ vọng {k!r} trong masks.")
                checks_run += 1
        for nm, st in stats.items():
            ex = exp_map.get(nm)
            if ex is None:
                unchecked.append(nm)
                continue
            if ex.volume_mm3_range is not None:
                checks_run += 1
                lo_v, hi_v = ex.volume_mm3_range
                if not (lo_v <= st.volume_mm3 <= hi_v):
                    warns.append(f"{nm}: thể tích {st.volume_mm3:.3f} mm³ ngoài khoảng kỳ vọng [{lo_v}, {hi_v}].")
            if ex.max_components is not None:
                checks_run += 1
                if st.components > ex.max_components:
                    warns.append(f"{nm}: {st.components} thành phần > tối đa kỳ vọng {ex.max_components}.")
            if ex.may_touch_fov is not None:
                checks_run += 1
                if ex.may_touch_fov is False and st.touches_fov_faces:
                    warns.append(f"{nm}: chạm biên FOV ({', '.join(st.touches_fov_faces)}) trong khi không được phép (có thể bị cắt cụt).")
        if checks_run == 0:
            raise SegPostError("expectations: không có tiêu chí QC nào được thực thi")
    evaluated = exp_items is not None and checks_run > 0
    passed = (len(warns) == 0) if evaluated else None
    return MaskQCReport(
        dict(stats), tuple(overlaps), tuple(warns), tuple(unchecked) if evaluated else tuple(stats),
        evaluated, passed,
    )
