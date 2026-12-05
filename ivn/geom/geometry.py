"""Geometry core: clearance, ridge width, deficit, planned augmentation volume.

Nguyên tắc:
- Đầu vào là mask mang affine (``LabelMap``, ``CroppedOccupancy``, hoặc ``ndarray`` kèm
  ``*_affine`` tường minh) trên CÙNG lưới với Volume (cùng shape + affine). Truyền
  ``ndarray`` trần không kèm affine bị từ chối bằng ``GeometryError`` (fail-closed).
- Tọa độ implant là LPS mm. Không có hằng số lâm sàng mặc định: độ dày thành
  xương tối thiểu và ngân sách sai số là tham số BẮT BUỘC do bác sĩ cấu hình.
- Mọi phép tính nặng (EDT, occupancy, planned augmentation, width profile) chỉ cấp phát
  trong khối ROI/lát cắt thay vì toàn volume để chạy an toàn trên máy 16 GB với CBCT 600³.
- Kết quả luôn mang theo định nghĩa phép đo và sai số rời rạc hóa.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .dicom_io import Volume
from .grid import GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine

_EDT_INITIAL_MARGIN_MM = 6.0
_MAX_EDT_VOXELS = 1_000_000    # ~47 MiB peak cho SciPy 3D EDT (~49 B/voxel)
_SLAB_MAX_VOXELS = 2_000_000   # ~2 MiB bool / ~8 MiB float32 mỗi lát cắt z
_OCC_SLAB_VOXELS = 200_000     # ~14 MiB peak float64 tạm trong rasterize_occupancy


@dataclass(frozen=True)
class Implant:
    entry_lps: tuple[float, float, float]   # tâm platform
    apex_lps: tuple[float, float, float]    # tâm đáy
    diameter_mm: float
    catalog_ref: str | None = None          # None = không thuộc catalog thật -> không được đề xuất

    @property
    def length_mm(self) -> float:
        return float(np.linalg.norm(np.subtract(self.apex_lps, self.entry_lps)))

    @property
    def axis(self) -> np.ndarray:
        v = np.subtract(self.apex_lps, self.entry_lps)
        return v / np.linalg.norm(v)


def _validate_cropped_meta(
    data: np.ndarray,
    offset_kji: tuple[int, int, int],
    full_shape: tuple[int, int, int],
    affine: object,
    class_name: str,
) -> tuple[tuple[int, int, int], tuple[int, int, int], np.ndarray]:
    if not isinstance(data, np.ndarray) or data.ndim != 3:
        raise GeometryError(f"{class_name}.data: phải là numpy.ndarray 3D [k, j, i]")
    if len(full_shape) != 3 or any(int(d) <= 0 for d in full_shape):
        raise GeometryError(f"{class_name}.full_shape: phải gồm 3 chiều > 0, nhận {full_shape}")
    if len(offset_kji) != 3:
        raise GeometryError(f"{class_name}.offset_kji: phải gồm 3 chỉ số (k, j, i)")
    shape_t = (int(full_shape[0]), int(full_shape[1]), int(full_shape[2]))
    off_t = (int(offset_kji[0]), int(offset_kji[1]), int(offset_kji[2]))
    for ax in range(3):
        if off_t[ax] < 0 or off_t[ax] + int(data.shape[ax]) > shape_t[ax]:
            raise GeometryError(
                f"{class_name}: khối cắt offset={off_t}, shape={data.shape} "
                f"vượt ngoài full_shape={shape_t}"
            )
    validated_affine = validate_voxel_affine(affine, name=f"{class_name}.affine")
    validated_affine.setflags(write=False)
    return off_t, shape_t, validated_affine


def _slice_cropped_bool_3d(
    data: np.ndarray,
    offset_kji: tuple[int, int, int],
    full_shape: tuple[int, int, int],
    key,
):
    """Cắt lát ``CroppedMask`` không cấp phát mảng 3D toàn volume cho truy cập int/slice."""
    keys = key if isinstance(key, tuple) else (key,)
    if len(keys) > 3:
        return None
    for k in keys:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer, slice)):
            return None

    padded = keys + (slice(None),) * (3 - len(keys))
    out_shape: list[int] = []
    src_axes: list[object] = []
    dst_axes: list[object] = []
    empty_hit = False
    has_fancy = False

    for ax in range(3):
        k = padded[ax]
        dim = full_shape[ax]
        o = offset_kji[ax]
        n = data.shape[ax]
        if isinstance(k, (int, np.integer)):
            idx = int(k)
            if idx < 0:
                idx += dim
            if idx < 0 or idx >= dim:
                raise IndexError(f"index {k} is out of bounds for axis {ax} with size {dim}")
            if o <= idx < o + n:
                src_axes.append(idx - o)
            else:
                src_axes.append(0)
                empty_hit = True
            dst_axes.append(None)
        else:
            start, stop, step = k.indices(dim)
            out_len = len(range(start, stop, step))
            out_shape.append(out_len)
            if n == 0 or out_len == 0:
                empty_hit = True
                src_axes.append(slice(0, 0))
                dst_axes.append(slice(0, 0))
            elif step == 1:
                ov_lo = max(start, o)
                ov_hi = min(stop, o + n)
                if ov_lo < ov_hi:
                    src_axes.append(slice(ov_lo - o, ov_hi - o))
                    dst_axes.append(slice(ov_lo - start, ov_hi - start))
                else:
                    empty_hit = True
                    src_axes.append(slice(0, 0))
                    dst_axes.append(slice(0, 0))
            else:
                r = np.arange(start, stop, step, dtype=np.intp)
                hit = (r >= o) & (r < o + n)
                if hit.any():
                    has_fancy = True
                    src_axes.append(r[hit] - o)
                    dst_axes.append(np.flatnonzero(hit))
                else:
                    empty_hit = True
                    src_axes.append(slice(0, 0))
                    dst_axes.append(slice(0, 0))

    if not out_shape:
        if empty_hit:
            return np.bool_(False)
        return np.bool_(data[src_axes[0], src_axes[1], src_axes[2]])

    out = np.zeros(tuple(out_shape), dtype=bool)
    if empty_hit:
        return out

    if not has_fancy:
        dst_sel = tuple(d for d in dst_axes if d is not None)
        out[dst_sel] = data[tuple(src_axes)]
        return out

    # Step != 1 trên ít nhất một trục: chỉ cấp phát đúng kích thước lát đầu ra.
    src_block = data
    # Thu gọn các trục int trước, rồi lập chỉ mục từng trục slice tuần tự.
    out_ax = 0
    for ax in range(3):
        sel = src_axes[ax]
        if dst_axes[ax] is None:
            src_block = np.take(src_block, sel, axis=out_ax)
        elif isinstance(sel, slice):
            sl = [slice(None)] * src_block.ndim
            sl[out_ax] = sel
            src_block = src_block[tuple(sl)]
            out_ax += 1
        else:
            src_block = np.take(src_block, sel, axis=out_ax)
            out_ax += 1

    dst_parts = [d for d in dst_axes if d is not None]
    dst_idx_arrays = [
        np.arange(d.start, d.stop, dtype=np.intp) if isinstance(d, slice) else d
        for d in dst_parts
    ]
    out[np.ix_(*dst_idx_arrays)] = src_block
    return out


@dataclass(frozen=True, eq=False, repr=False)
class CroppedMask:
    """Mask nhị phân 3D ``bool`` chỉ lưu trong khối ROI cắt ``[k0:k1, j0:j1, i0:i1]``.

    Tránh cấp phát mảng ``bool`` toàn volume (~206 MiB trên CBCT 600³). Giữ nguyên
    ``full_shape`` và ``affine`` đã xác thực; tương thích ``np.asarray(m, dtype=bool)``,
    ``.shape``, ``.dtype``, ``.sum()``, ``.any()``, và cắt lát ``m[:, j, :]``.
    """

    data: np.ndarray
    offset_kji: tuple[int, int, int]
    full_shape: tuple[int, int, int]
    affine: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray) or self.data.dtype != np.dtype(bool):
            raise GeometryError(
                f"CroppedMask.data: phải là numpy.ndarray dtype bool, "
                f"nhận {type(self.data).__name__}"
            )
        off_t, shape_t, aff = _validate_cropped_meta(
            self.data, self.offset_kji, self.full_shape, self.affine, "CroppedMask"
        )
        object.__setattr__(self, "offset_kji", off_t)
        object.__setattr__(self, "full_shape", shape_t)
        object.__setattr__(self, "affine", aff)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.full_shape

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def bbox_slices(self) -> tuple[slice, slice, slice]:
        k0, j0, i0 = self.offset_kji
        dk, dj, di = self.data.shape
        return (slice(k0, k0 + dk), slice(j0, j0 + dj), slice(i0, i0 + di))

    def sum(self) -> int:
        return int(np.count_nonzero(self.data))

    def any(self) -> bool:
        return bool(self.data.any())

    def to_dense(self) -> np.ndarray:
        out = np.zeros(self.full_shape, dtype=bool)
        if self.data.size > 0:
            out[self.bbox_slices] = self.data
        return out

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self.to_dense()
        if dtype is not None and arr.dtype != np.dtype(dtype):
            arr = arr.astype(dtype)
        return arr

    def __getitem__(self, key):
        sliced = _slice_cropped_bool_3d(self.data, self.offset_kji, self.full_shape, key)
        if sliced is not None:
            return sliced
        return self.to_dense()[key]

    def __repr__(self) -> str:
        return (
            f"CroppedMask(full_shape={self.full_shape}, "
            f"crop_shape={self.data.shape}, offset_kji={self.offset_kji})"
        )


@dataclass(frozen=True, eq=False, repr=False)
class CroppedOccupancy:
    """Tỷ lệ chiếm chỗ ``float32`` trong ``[0, 1]`` chỉ lưu trong khối ROI cắt.

    Tránh cấp phát mảng ``float32`` toàn volume (~824 MiB trên CBCT 600³).
    Nếu ``base_mask`` khác ``None``, giá trị logic tại mọi voxel là
    ``max(base_mask, cropped_data)`` (1.0 trên ``base_mask``, ``data`` trong khối cắt).
    """

    data: np.ndarray
    offset_kji: tuple[int, int, int]
    full_shape: tuple[int, int, int]
    affine: np.ndarray
    base_mask: LabelMap | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray) or self.data.dtype != np.dtype(np.float32):
            raise GeometryError(
                f"CroppedOccupancy.data: phải là numpy.ndarray dtype float32, "
                f"nhận {type(self.data).__name__}"
            )
        off_t, shape_t, aff = _validate_cropped_meta(
            self.data, self.offset_kji, self.full_shape, self.affine, "CroppedOccupancy"
        )
        if self.data.size > 0:
            if (
                not np.all(np.isfinite(self.data))
                or float(self.data.min()) < 0.0
                or float(self.data.max()) > 1.0
            ):
                raise GeometryError("CroppedOccupancy.data: giá trị occupancy ngoài [0, 1]")
        if self.base_mask is not None:
            if not isinstance(self.base_mask, LabelMap):
                raise GeometryError(
                    f"CroppedOccupancy.base_mask: phải là LabelMap, "
                    f"nhận {type(self.base_mask).__name__}"
                )
            if self.base_mask.shape != shape_t:
                raise GeometryError(
                    f"CroppedOccupancy.base_mask: shape {self.base_mask.shape} "
                    f"khác full_shape {shape_t}"
                )
            assert_affine_matches(self.base_mask.affine, aff, "CroppedOccupancy.base_mask")
        object.__setattr__(self, "offset_kji", off_t)
        object.__setattr__(self, "full_shape", shape_t)
        object.__setattr__(self, "affine", aff)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.full_shape

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def bbox_slices(self) -> tuple[slice, slice, slice]:
        k0, j0, i0 = self.offset_kji
        dk, dj, di = self.data.shape
        return (slice(k0, k0 + dk), slice(j0, j0 + dj), slice(i0, i0 + di))

    @property
    def bbox_bounds(self) -> tuple[int, int, int, int, int, int]:
        k0, j0, i0 = self.offset_kji
        dk, dj, di = self.data.shape
        return (k0, k0 + dk, j0, j0 + dj, i0, i0 + di)

    def sum(self, dtype=None):
        if self.base_mask is None:
            return self.data.sum() if dtype is None else self.data.sum(dtype=dtype)
        total_base = _count_masked_chunked(
            self.base_mask.data, None, (0, self.full_shape[0], 0, self.full_shape[1], 0, self.full_shape[2])
        )
        base_sub = self.base_mask.data[self.bbox_slices]
        base_in_box = int(np.count_nonzero(base_sub))
        merged = np.maximum(base_sub.astype(np.float32), self.data)
        acc = float(total_base - base_in_box) + float(merged.sum(dtype=np.float64))
        target_dtype = np.dtype(np.float32 if dtype is None else dtype)
        return target_dtype.type(acc)

    def union_with(self, mask: LabelMap) -> CroppedOccupancy:
        """Trả ``CroppedOccupancy`` biểu diễn ``max(mask, self)`` không cấp phát toàn volume."""
        if not isinstance(mask, LabelMap):
            raise GeometryError(
                f"CroppedOccupancy.union_with: phải là LabelMap, nhận {type(mask).__name__}"
            )
        if mask.shape != self.full_shape:
            raise GeometryError(
                f"CroppedOccupancy.union_with: shape {mask.shape} khác {self.full_shape}"
            )
        assert_affine_matches(mask.affine, self.affine, "CroppedOccupancy.union_with")
        if self.base_mask is not None and self.base_mask.data is not mask.data:
            raise GeometryError(
                "CroppedOccupancy.union_with: không hỗ trợ ghép chồng hai base_mask khác nhau"
            )
        merged_block = np.maximum(mask.data[self.bbox_slices].astype(np.float32), self.data)
        return CroppedOccupancy(
            data=merged_block,
            offset_kji=self.offset_kji,
            full_shape=self.full_shape,
            affine=self.affine,
            base_mask=mask,
        )

    def to_dense(self) -> np.ndarray:
        if self.base_mask is None:
            out = np.zeros(self.full_shape, dtype=np.float32)
            if self.data.size > 0:
                out[self.bbox_slices] = self.data
            return out
        out = self.base_mask.data.astype(np.float32)
        if self.data.size > 0:
            sl = self.bbox_slices
            out[sl] = np.maximum(out[sl], self.data)
        return out

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self.to_dense()
        if dtype is not None and arr.dtype != np.dtype(dtype):
            arr = arr.astype(dtype)
        return arr

    def __ge__(self, other):
        if (
            self.base_mask is None
            and isinstance(other, (int, float, np.number))
            and float(other) > 0.0
        ):
            return CroppedMask(
                data=(self.data >= other),
                offset_kji=self.offset_kji,
                full_shape=self.full_shape,
                affine=self.affine,
            )
        return self.to_dense() >= other

    def __gt__(self, other):
        if (
            self.base_mask is None
            and isinstance(other, (int, float, np.number))
            and float(other) >= 0.0
        ):
            return CroppedMask(
                data=(self.data > other),
                offset_kji=self.offset_kji,
                full_shape=self.full_shape,
                affine=self.affine,
            )
        return self.to_dense() > other

    def __le__(self, other):
        return self.to_dense() <= other

    def __lt__(self, other):
        return self.to_dense() < other

    def __repr__(self) -> str:
        return (
            f"CroppedOccupancy(full_shape={self.full_shape}, "
            f"crop_shape={self.data.shape}, offset_kji={self.offset_kji})"
        )


def _unpack_mask(
    mask: LabelMap | np.ndarray,
    vol: Volume,
    name: str,
    mask_affine: np.ndarray | None = None,
    *,
    require_bool: bool = True,
) -> np.ndarray:
    """Giải gói mask (``LabelMap`` hoặc ``ndarray`` + ``mask_affine``) và xác thực lưới nghiêm ngặt.

    - Nếu ``mask`` là ``LabelMap``: kiểm tra ``mask.affine`` khớp ``vol.affine`` (và nếu
      ``mask_affine`` cũng được truyền thì phải hợp lệ và khớp ``mask.affine``).
    - Nếu ``mask`` là ``np.ndarray`` và có ``mask_affine``: kiểm tra ``mask_affine`` hợp lệ
      và khớp ``vol.affine``.
    - Nếu ``mask`` là ``np.ndarray`` trần không kèm ``mask_affine``: từ chối ngay bằng
      ``GeometryError`` (fail-closed, không có đường dự phòng).
    """
    if isinstance(mask, LabelMap):
        if mask_affine is not None:
            assert_affine_matches(mask_affine, mask.affine, f"{name} (mask_affine vs LabelMap)")
        assert_affine_matches(mask.affine, vol.affine, name)
        arr = mask.data
    elif isinstance(mask, np.ndarray):
        if mask_affine is None:
            raise GeometryError(
                f"{name}: ndarray trần không có affine bị từ chối — "
                "hãy bọc bằng LabelMap hoặc truyền *_affine tường minh."
            )
        assert_affine_matches(mask_affine, vol.affine, name)
        arr = mask
    else:
        raise GeometryError(
            f"{name}: phải là LabelMap hoặc numpy.ndarray, nhận {type(mask).__name__}"
        )

    if arr.shape != vol.data.shape:
        raise GeometryError(f"{name}: shape {arr.shape} khác volume {vol.data.shape}")
    if require_bool and arr.dtype != np.dtype(bool):
        raise GeometryError(f"{name}: phải là mask bool, nhận {arr.dtype}")
    return arr


def _slab_step(nk: int, nj: int, ni: int) -> int:
    return max(1, min(nk, _SLAB_MAX_VOXELS // max(1, nj * ni)))


def _mask_bbox_chunked(mask: np.ndarray) -> tuple[int, int, int, int, int, int] | None:
    """Tìm hộp bao khít ``(k0, k1, j0, j1, i0, i1)`` của các voxel True không cấp phát toàn volume."""
    nk, nj, ni = mask.shape
    slab_k = _slab_step(nk, nj, ni)
    k0, k1 = nk, 0
    j0, j1 = nj, 0
    i0, i1 = ni, 0
    found = False
    for ks in range(0, nk, slab_k):
        ke = min(nk, ks + slab_k)
        slab = mask[ks:ke]
        if not slab.any():
            continue
        found = True
        k_idx = np.flatnonzero(slab.any(axis=(1, 2)))
        lo_k = ks + int(k_idx[0])
        hi_k = ks + int(k_idx[-1]) + 1
        if lo_k < k0:
            k0 = lo_k
        if hi_k > k1:
            k1 = hi_k

        j_idx = np.flatnonzero(slab.any(axis=(0, 2)))
        lo_j = int(j_idx[0])
        hi_j = int(j_idx[-1]) + 1
        if lo_j < j0:
            j0 = lo_j
        if hi_j > j1:
            j1 = hi_j

        i_idx = np.flatnonzero(slab.any(axis=(0, 1)))
        lo_i = int(i_idx[0])
        hi_i = int(i_idx[-1]) + 1
        if lo_i < i0:
            i0 = lo_i
        if hi_i > i1:
            i1 = hi_i

    if not found:
        return None
    return (k0, k1, j0, j1, i0, i1)


def _count_masked_chunked(
    mask: np.ndarray,
    roi_mask: np.ndarray | None,
    bbox: tuple[int, int, int, int, int, int],
) -> int:
    """Đếm số voxel True của ``mask`` (giao ``roi_mask`` nếu có) trong ``bbox`` theo lát z."""
    k0, k1, j0, j1, i0, i1 = bbox
    if k1 <= k0 or j1 <= j0 or i1 <= i0:
        return 0
    slab_k = _slab_step(k1 - k0, j1 - j0, i1 - i0)
    total = 0
    for ks in range(k0, k1, slab_k):
        ke = min(k1, ks + slab_k)
        m_sub = mask[ks:ke, j0:j1, i0:i1]
        if roi_mask is None:
            total += int(np.count_nonzero(m_sub))
        else:
            r_sub = roi_mask[ks:ke, j0:j1, i0:i1]
            if r_sub.any() and m_sub.any():
                total += int(np.count_nonzero(m_sub & r_sub))
    return total


def _validate_numeric_occupancy_chunked(arr: np.ndarray) -> None:
    """Kiểm tra hữu hạn và nằm trong ``[0, 1]`` cho mảng occupancy dày theo lát z."""
    nk, nj, ni = arr.shape
    slab_k = _slab_step(nk, nj, ni)
    for ks in range(0, nk, slab_k):
        ke = min(nk, ks + slab_k)
        slab = arr[ks:ke]
        if slab.size == 0:
            continue
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(slab)):
            raise GeometryError("target_bone occupancy ngoài [0,1]")
        if float(slab.min()) < 0.0 or float(slab.max()) > 1.0:
            raise GeometryError("target_bone occupancy ngoài [0,1]")


def _intersect_bboxes(
    a: tuple[int, int, int, int, int, int],
    b: tuple[int, int, int, int, int, int],
) -> tuple[int, int, int, int, int, int] | None:
    k0, k1 = max(a[0], b[0]), min(a[1], b[1])
    j0, j1 = max(a[2], b[2]), min(a[3], b[3])
    i0, i1 = max(a[4], b[4]), min(a[5], b[5])
    if k1 <= k0 or j1 <= j0 or i1 <= i0:
        return None
    return (k0, k1, j0, j1, i0, i1)


def _dilated_overlap_count(
    aug_sub: np.ndarray,
    curr_mask: np.ndarray,
    k0: int,
    j0: int,
    i0: int,
) -> int:
    """Đếm ``aug_sub & binary_dilation(curr_mask)[k0:k1, j0:j1, i0:i1]`` chính xác bằng halo 1 voxel."""
    local_bbox = _mask_bbox_chunked(aug_sub)
    if local_bbox is None:
        return 0
    lk0, lk1, lj0, lj1, li0, li1 = local_bbox
    gk0, gk1 = k0 + lk0, k0 + lk1
    gj0, gj1 = j0 + lj0, j0 + lj1
    gi0, gi1 = i0 + li0, i0 + li1

    nk, nj, ni = curr_mask.shape
    hk0, hk1 = max(0, gk0 - 1), min(nk, gk1 + 1)
    hj0, hj1 = max(0, gj0 - 1), min(nj, gj1 + 1)
    hi0, hi1 = max(0, gi0 - 1), min(ni, gi1 + 1)

    dil_halo = ndimage.binary_dilation(curr_mask[hk0:hk1, hj0:hj1, hi0:hi1])
    dil_crop = dil_halo[
        (gk0 - hk0) : (gk1 - hk0),
        (gj0 - hj0) : (gj1 - hj0),
        (gi0 - hi0) : (gi1 - hi0),
    ]
    return int(np.count_nonzero(aug_sub[lk0:lk1, lj0:lj1, li0:li1] & dil_crop))


def _orthonormal(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def implant_surface_points(imp: Implant, step_mm: float = 0.1) -> np.ndarray:
    """Điểm mẫu trên bề mặt khối trụ bao (envelope) của implant: thân + đáy + mặt trên."""
    e, a, r = np.array(imp.entry_lps), np.array(imp.apex_lps), imp.diameter_mm / 2
    u, w = _orthonormal(imp.axis)
    n_ang = max(24, int(2 * np.pi * r / step_mm))
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w
    ts = np.linspace(0, 1, max(2, int(imp.length_mm / step_mm) + 1))
    side = (e + ts[:, None, None] * (a - e)) + r * ring[None]
    radii = np.linspace(0, r, max(2, int(r / step_mm) + 1))
    disk = radii[:, None, None] * ring[None]
    caps = np.concatenate([(a + disk).reshape(-1, 3), (e + disk).reshape(-1, 3)])
    return np.concatenate([side.reshape(-1, 3), caps])


def _slice_separable_edt_on_bbox(
    struct_mask: np.ndarray,
    q_k0: int,
    q_k1: int,
    q_j0: int,
    q_j1: int,
    q_i0: int,
    q_i1: int,
    spacing: tuple[float, float, float],
) -> np.ndarray:
    """Tính EDT 3D chính xác trên hộp truy vấn Q = [q_k0..q_k1, q_j0..q_j1, q_i0..q_i1] (inclusive).

    Khai thác tính tách biến của khoảng cách Euclid bình phương:
    ``min_{k'} ( ((k - k')*sz)^2 + EDT_2D(slice k')^2 )``.
    Không bao giờ cấp phát mảng 3D toàn volume (chỉ cấp phát từng lát 2D, ~6 MiB trên 600³).
    """
    sx, sy, sz = spacing
    nk = struct_mask.shape[0]
    qk_end, qj_end, qi_end = q_k1 + 1, q_j1 + 1, q_i1 + 1

    min_sq = np.full((qk_end - q_k0, qj_end - q_j0, qi_end - q_i0), np.inf, dtype=np.float64)
    jj, ii = np.meshgrid(
        np.arange(q_j0, qj_end, dtype=np.float64),
        np.arange(q_i0, qi_end, dtype=np.float64),
        indexing="ij",
    )
    kk = np.arange(q_k0, qk_end, dtype=np.float64)[:, None, None]

    ks = np.arange(nk, dtype=np.intp)
    k_dist = np.where(ks < q_k0, q_k0 - ks, np.where(ks > q_k1, ks - q_k1, 0))
    order = np.argsort(k_dist, kind="stable")

    for k_idx_np in order:
        k_idx = int(k_idx_np)
        dz_min = float(k_dist[k_idx]) * sz
        if dz_min * dz_min >= float(min_sq.max()):
            break
        sl = struct_mask[k_idx]
        if not sl.any():
            continue
        idx2d = ndimage.distance_transform_edt(
            ~sl, sampling=(sy, sx), return_distances=False, return_indices=True
        )
        dj = (jj - idx2d[0, q_j0:qj_end, q_i0:qi_end]) * sy
        di = (ii - idx2d[1, q_j0:qj_end, q_i0:qi_end]) * sx
        dk = (kk - float(k_idx)) * sz
        # Cộng theo thứ tự (k + j) + i giống vòng lặp C của SciPy distance_transform_edt.
        sq = (dk * dk + (dj * dj)[None, :, :]) + (di * di)[None, :, :]
        np.minimum(min_sq, sq, out=min_sq)

    np.sqrt(min_sq, out=min_sq)
    return min_sq


def _edt_distances_at_points(
    struct_mask: np.ndarray,
    ijk: np.ndarray,
    spacing: tuple[float, float, float],
    q_k0: int,
    q_k1: int,
    q_j0: int,
    q_j1: int,
    q_i0: int,
    q_i1: int,
) -> np.ndarray:
    """Tính ``map_coordinates(EDT(~struct_mask), ijk, order=1)`` chính xác không cấp phát toàn volume.

    Tầng 1 (nhanh): cắt ROI quanh hộp truy vấn ``Q`` với đệm ban đầu ``_EDT_INITIAL_MARGIN_MM``,
    kiểm chứng điều kiện tường cắt chính xác ``min_wall_gap > d.min() + cell_diag``; nếu chưa đạt
    thì mở rộng đúng 1 lần theo bán kính chứng nhận ``R_req``.
    Tầng 2 (cấu trúc rất xa hoặc hộp cắt vượt ``_MAX_EDT_VOXELS``): EDT tách lát 2D chính xác
    trực tiếp trên ``Q`` (~6 MiB peak ngay cả ở 600³).
    """
    sx, sy, sz = spacing
    nk, nj, ni = struct_mask.shape
    cell_diag = math.sqrt(sx * sx + sy * sy + sz * sz)

    def _cropped_box(margin_mm: float) -> tuple[int, int, int, int, int, int]:
        pk = int(math.ceil(margin_mm / sz))
        pj = int(math.ceil(margin_mm / sy))
        pi = int(math.ceil(margin_mm / sx))
        return (
            max(0, q_k0 - pk),
            min(nk, q_k1 + pk + 1),
            max(0, q_j0 - pj),
            min(nj, q_j1 + pj + 1),
            max(0, q_i0 - pi),
            min(ni, q_i1 + pi + 1),
        )

    def _min_wall_gap(k0: int, k1: int, j0: int, j1: int, i0: int, i1: int) -> float:
        gaps: list[float] = []
        if k0 > 0:
            gaps.append((q_k0 - k0 + 1) * sz)
        if k1 < nk:
            gaps.append((k1 - q_k1) * sz)
        if j0 > 0:
            gaps.append((q_j0 - j0 + 1) * sy)
        if j1 < nj:
            gaps.append((j1 - q_j1) * sy)
        if i0 > 0:
            gaps.append((q_i0 - i0 + 1) * sx)
        if i1 < ni:
            gaps.append((i1 - q_i1) * sx)
        return min(gaps) if gaps else float("inf")

    def _eval_3d_crop(k0: int, k1: int, j0: int, j1: int, i0: int, i1: int) -> np.ndarray:
        sub = struct_mask[k0:k1, j0:j1, i0:i1]
        dist_sub = ndimage.distance_transform_edt(~sub, sampling=(sz, sy, sx))
        coords = np.vstack((ijk[:, 2] - k0, ijk[:, 1] - j0, ijk[:, 0] - i0))
        return ndimage.map_coordinates(dist_sub, coords, order=1)

    # Tầng 1: thử hộp cắt khít ban đầu quanh implant.
    k0, k1, j0, j1, i0, i1 = _cropped_box(_EDT_INITIAL_MARGIN_MM)
    crop_voxels = (k1 - k0) * (j1 - j0) * (i1 - i0)
    if crop_voxels <= _MAX_EDT_VOXELS and struct_mask[k0:k1, j0:j1, i0:i1].any():
        d = _eval_3d_crop(k0, k1, j0, j1, i0, i1)
        r_req = float(d.min()) + cell_diag + 1e-9
        if _min_wall_gap(k0, k1, j0, j1, i0, i1) > r_req:
            return d

        # Điều kiện tường chưa đủ (bẫy góc vs mặt hoặc cấu trúc xa hơn đệm ban đầu):
        # mở rộng đúng 1 lần theo bán kính chứng nhận r_req (đảm bảo hội tụ tuyệt đối).
        k0_2, k1_2, j0_2, j1_2, i0_2, i1_2 = _cropped_box(r_req)
        if (k1_2 - k0_2) * (j1_2 - j0_2) * (i1_2 - i0_2) <= _MAX_EDT_VOXELS:
            del d
            return _eval_3d_crop(k0_2, k1_2, j0_2, j1_2, i0_2, i1_2)
        del d

    # Tầng 2: cấu trúc nằm ngoài đệm ban đầu hoặc hộp mở rộng quá lớn -> EDT tách lát 2D chính xác.
    dist_q = _slice_separable_edt_on_bbox(
        struct_mask, q_k0, q_k1, q_j0, q_j1, q_i0, q_i1, spacing
    )
    coords_q = np.vstack((ijk[:, 2] - q_k0, ijk[:, 1] - q_j0, ijk[:, 0] - q_i0))
    return ndimage.map_coordinates(dist_q, coords_q, order=1)


def clearance_to_structure(
    imp: Implant,
    structure: LabelMap | np.ndarray,
    vol: Volume,
    *,
    error_budget_mm: float,
    structure_name: str,
    mask_affine: np.ndarray | None = None,
) -> dict:
    """Khoảng cách nhỏ nhất từ bề mặt implant tới bề mặt cấu trúc (mm).

    ``structure`` phải là ``LabelMap`` (hoặc ``ndarray`` bool kèm ``mask_affine``) trên cùng
    lưới (shape + affine) với ``vol``. Lệch affine, thiếu affine, hoặc lệch shape sẽ raise
    ``GeometryError``.
    distance field = EDT (mm, theo spacing thật) tới tâm voxel thuộc cấu trúc, tính trên ROI cắt
    với điều kiện chứng nhận tường cắt (hoặc EDT tách lát 2D cho cấu trúc xa) đảm bảo trùng khớp
    bản toàn volume; trừ nửa voxel để xấp xỉ bề mặt mask. error_budget_mm là bắt buộc.
    """
    struct_mask = _unpack_mask(
        structure, vol, structure_name, mask_affine=mask_affine, require_bool=True
    )
    if not bool(struct_mask.any()):
        raise GeometryError(f"{structure_name}: mask rỗng — không thể đo, không được báo 'an toàn'")

    pts = implant_surface_points(imp)
    ijk = vol.lps_to_index(pts)
    nk, nj, ni = vol.data.shape
    shape = np.array([ni, nj, nk])
    if np.any(ijk < 0) or np.any(ijk > shape - 1):
        raise GeometryError("Implant nằm (một phần) ngoài FOV — không đo")

    q_k0 = max(0, int(np.floor(ijk[:, 2].min())))
    q_k1 = min(nk - 1, int(np.ceil(ijk[:, 2].max())))
    q_j0 = max(0, int(np.floor(ijk[:, 1].min())))
    q_j1 = min(nj - 1, int(np.ceil(ijk[:, 1].max())))
    q_i0 = max(0, int(np.floor(ijk[:, 0].min())))
    q_i1 = min(ni - 1, int(np.ceil(ijk[:, 0].max())))

    d = _edt_distances_at_points(
        struct_mask, ijk, vol.spacing, q_k0, q_k1, q_j0, q_j1, q_i0, q_i1
    )

    sub_q_u8 = struct_mask[q_k0 : q_k1 + 1, q_j0 : q_j1 + 1, q_i0 : q_i1 + 1].astype(np.uint8)
    coords_q = np.vstack((ijk[:, 2] - q_k0, ijk[:, 1] - q_j0, ijk[:, 0] - q_i0))
    surface_hit = bool(ndimage.map_coordinates(sub_q_u8, coords_q, order=0).any())
    interior_hit = _structure_inside_implant(imp, struct_mask, vol)
    collision = bool(surface_hit or interior_hit)
    half_voxel = 0.5 * max(vol.spacing)
    measured = 0.0 if collision else max(0.0, float(d.min() - half_voxel))
    k = int(np.argmin(d))
    return {
        "type": f"clearance_{structure_name}",
        "definition": "min distance implant envelope surface -> structure mask surface (EDT, LPS mm)",
        "value_mm": round(measured, 3),
        "collision": collision,
        "interior_overlap": bool(interior_hit),
        "contact_within_discretization": (not collision) and measured < half_voxel,
        "error_budget_mm": error_budget_mm,
        "value_after_budget_mm": round(measured - error_budget_mm, 3),
        "discretization_mm": round(half_voxel, 3),
        "closest_implant_point_lps": [round(float(x), 3) for x in pts[k]],
    }


def _structure_inside_implant(imp: Implant, structure: np.ndarray, vol: Volume) -> bool:
    """Có voxel cấu trúc nào nằm TRONG khối trụ implant không (bắt ca cấu trúc nhỏ nằm gọn trong thân,
    mà lấy mẫu bề mặt bỏ sót)."""
    e, a, r = np.array(imp.entry_lps), np.array(imp.apex_lps), imp.diameter_mm / 2
    corners = np.array([[x, y, z] for x in (min(e[0], a[0]) - r, max(e[0], a[0]) + r)
                        for y in (min(e[1], a[1]) - r, max(e[1], a[1]) + r)
                        for z in (min(e[2], a[2]) - r, max(e[2], a[2]) + r)])
    ijk = vol.lps_to_index(corners)
    lo = np.clip(np.floor(ijk.min(0)).astype(int) - 1, 0, None)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 2, np.array(structure.shape)[::-1])
    sub = structure[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    kk, jj, ii = np.nonzero(sub)
    if kk.size == 0:
        return False
    pts = vol.index_to_lps(np.c_[ii + lo[0], jj + lo[1], kk + lo[2]])
    ax = imp.axis
    t = (pts - e) @ ax
    radial = np.linalg.norm((pts - e) - np.outer(t, ax), axis=1)
    return bool(np.any((t >= 0) & (t <= imp.length_mm) & (radial <= r)))


def width_profile(
    bone: LabelMap | np.ndarray,
    vol: Volume,
    imp: Implant,
    bl_dir_lps,
    depths_mm,
    *,
    step_mm: float = 0.05,
    max_half_mm: float = 15.0,
    mask_affine: np.ndarray | None = None,
) -> list[dict]:
    """Chiều rộng xương theo hướng ngoài–trong (bl_dir), trực giao trục implant, tại nhiều độ sâu.

    ``bone`` phải là ``LabelMap`` (hoặc ``ndarray`` bool kèm ``mask_affine``) trùng lưới ``vol``.
    Fail closed: khi điểm trục tại một độ sâu nằm ngoài xương, trả ``width_mm=None`` và
    ``axis_in_bone=False`` (không bao giờ trả 0.0).
    """
    bone_mask = _unpack_mask(bone, vol, "bone", mask_affine=mask_affine, require_bool=True)
    bl = np.asarray(bl_dir_lps, float)
    bl = bl - np.dot(bl, imp.axis) * imp.axis   # chiếu về mặt phẳng trực giao trục
    norm_bl = float(np.linalg.norm(bl))
    if not np.isfinite(norm_bl) or norm_bl <= 1e-9:
        raise GeometryError("bl_dir_lps không hợp lệ hoặc song song trục implant")
    bl /= norm_bl

    nk, nj, ni = bone_mask.shape
    ts = np.arange(-max_half_mm, max_half_mm + step_mm / 2, step_mm)
    mid = len(ts) // 2
    out: list[dict] = []
    for dep in depths_mm:
        c = np.array(imp.entry_lps) + dep * imp.axis
        pts = c + ts[:, None] * bl
        ijk = vol.lps_to_index(pts)
        kc, jc, ic = ijk[:, 2], ijk[:, 1], ijk[:, 0]
        inb = (kc >= 0) & (kc <= nk - 1) & (jc >= 0) & (jc <= nj - 1) & (ic >= 0) & (ic <= ni - 1)
        vals = np.zeros(len(ts), dtype=np.uint8)
        if inb.any():
            k0 = max(0, int(np.floor(kc[inb].min())))
            k1 = min(nk, int(np.ceil(kc[inb].max())) + 1)
            j0 = max(0, int(np.floor(jc[inb].min())))
            j1 = min(nj, int(np.ceil(jc[inb].max())) + 1)
            i0 = max(0, int(np.floor(ic[inb].min())))
            i1 = min(ni, int(np.ceil(ic[inb].max())) + 1)
            sub_u8 = bone_mask[k0:k1, j0:j1, i0:i1].astype(np.uint8)
            coords = np.vstack((kc[inb] - k0, jc[inb] - j0, ic[inb] - i0))
            vals[inb] = ndimage.map_coordinates(sub_u8, coords, order=0, cval=0)
        if not vals[mid]:
            out.append({"depth_mm": dep, "width_mm": None, "axis_in_bone": False})
            continue
        lo = mid
        while lo > 0 and vals[lo - 1]:
            lo -= 1
        hi = mid
        while hi < len(vals) - 1 and vals[hi + 1]:
            hi += 1
        if lo == 0 or hi == len(vals) - 1:
            raise GeometryError("Đường đo chạm biên — tăng max_half_mm hoặc kiểm tra mask")
        out.append({"depth_mm": dep, "width_mm": round((hi - lo + 1) * step_mm, 3), "axis_in_bone": True})
    return out


def width_deficit(profile: list[dict], implant_diameter_mm: float, min_wall_mm: float) -> list[dict]:
    """Thiếu bao nhiêu mm chiều rộng so với yêu cầu hình học D + 2*wall.

    min_wall_mm KHÔNG có mặc định: phải do bác sĩ cấu hình theo hãng trụ/ca.
    Đây là thiếu hụt hình học so với một phương án, không phải chỉ định ghép.
    Fail closed: nếu ``width_mm`` là ``None`` thì ``deficit_mm`` là ``None``.
    """
    req = implant_diameter_mm + 2 * min_wall_mm
    out = []
    for p in profile:
        w = p["width_mm"]
        deficit = None if (w is None or p.get("axis_in_bone") is False) else round(max(0.0, req - w), 3)
        out.append({**p, "required_mm": req, "deficit_mm": deficit})
    return out


def rasterize_occupancy(
    region_fn,
    vol: Volume,
    bbox_lps,
    supersample: int = 5,
) -> CroppedOccupancy:
    """Tỷ lệ chiếm chỗ [0,1] của một vùng (hàm LPS -> bool) trong từng voxel, lấy mẫu s^3 điểm/voxel.

    Trả ``CroppedOccupancy`` chỉ cấp phát mảng ``float32`` trên hộp bao ``bbox_lps`` (không bao giờ
    cấp phát mảng ``float32`` toàn volume — an toàn trên máy 16 GB với CBCT 600³).
    """
    validate_voxel_affine(vol.affine, name="volume.affine")
    if not isinstance(supersample, (int, np.integer)) or isinstance(supersample, bool) or int(supersample) < 1:
        raise GeometryError(f"supersample phải là số nguyên >= 1, nhận {supersample!r}")
    ss = int(supersample)

    shape = vol.data.shape
    (x0, y0, z0), (x1, y1, z1) = bbox_lps
    corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    ijk = vol.lps_to_index(corners)
    lo = np.clip(np.floor(ijk.min(0)).astype(int) - 1, 0, None)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 2, np.array(shape)[::-1])
    if np.any(hi <= lo):
        raise GeometryError("bbox vùng ghép nằm ngoài volume")

    lo_k, hi_k = int(lo[2]), int(hi[2])
    lo_j, hi_j = int(lo[1]), int(hi[1])
    lo_i, hi_i = int(lo[0]), int(hi[0])
    dk, dj, di = hi_k - lo_k, hi_j - lo_j, hi_i - lo_i

    block = np.zeros((dk, dj, di), dtype=np.float32)
    offs = (np.arange(ss, dtype=np.float64) + 0.5) / ss - 0.5
    denom = float(ss ** 3)
    A = vol.affine

    slab_k = max(1, min(dk, _OCC_SLAB_VOXELS // max(1, dj * di)))
    j_vals = np.arange(lo_j, hi_j, dtype=np.float64)
    i_vals = np.arange(lo_i, hi_i, dtype=np.float64)

    for ks_rel in range(0, dk, slab_k):
        ke_rel = min(dk, ks_rel + slab_k)
        k_vals = np.arange(lo_k + ks_rel, lo_k + ke_rel, dtype=np.float64)
        kg, jg, ig = np.meshgrid(k_vals, j_vals, i_vals, indexing="ij")
        acc = np.zeros(kg.shape, dtype=np.float32)
        for oi in offs:
            for oj in offs:
                for ok in offs:
                    ii = ig + oi
                    jj = jg + oj
                    kk = kg + ok
                    x = A[0, 0] * ii + A[0, 1] * jj + A[0, 2] * kk + A[0, 3]
                    y = A[1, 0] * ii + A[1, 1] * jj + A[1, 2] * kk + A[1, 3]
                    z = A[2, 0] * ii + A[2, 1] * jj + A[2, 2] * kk + A[2, 3]
                    acc += region_fn(x, y, z)
        block[ks_rel:ke_rel] = acc / denom

    return CroppedOccupancy(
        data=block,
        offset_kji=(lo_k, lo_j, lo_i),
        full_shape=(int(shape[0]), int(shape[1]), int(shape[2])),
        affine=vol.affine,
    )


def _build_aug_result(
    aug_mask: CroppedMask,
    vol: Volume,
    voxel_count: int,
    frac_sum: float,
    edge_count: int,
    removed_count: int,
) -> tuple[CroppedMask, dict]:
    sx, sy, sz = vol.spacing
    vv = sx * sy * sz
    mm3 = float(frac_sum) * vv
    unc = 0.5 * float(edge_count) * vv
    return aug_mask, {
        "voxel_count": int(voxel_count),
        "voxel_volume_mm3": vv,
        "planned_volume_mm3": round(mm3, 3),
        "planned_volume_cm3": round(mm3 / 1000.0, 6),
        "discretization_uncertainty_mm3": round(unc, 3),
        "target_removes_existing_bone_voxels": int(removed_count),
        "not_a_biological_prediction": True,
        "note": "Thể tích hình học dự kiến; không phải lượng vật liệu, không dự đoán tiêu/tái tạo xương.",
    }


def _empty_cropped_mask(vol: Volume) -> CroppedMask:
    nk, nj, ni = vol.data.shape
    return CroppedMask(
        data=np.zeros((0, 0, 0), dtype=bool),
        offset_kji=(0, 0, 0),
        full_shape=(int(nk), int(nj), int(ni)),
        affine=vol.affine,
    )


def _assemble_cropped_mask(
    fragments: list[tuple[int, int, int, np.ndarray]],
    vol: Volume,
) -> CroppedMask:
    if not fragments:
        return _empty_cropped_mask(vol)
    ak0 = min(f[0] for f in fragments)
    ak1 = max(f[0] + f[3].shape[0] for f in fragments)
    aj0 = min(f[1] for f in fragments)
    aj1 = max(f[1] + f[3].shape[1] for f in fragments)
    ai0 = min(f[2] for f in fragments)
    ai1 = max(f[2] + f[3].shape[2] for f in fragments)
    out = np.zeros((ak1 - ak0, aj1 - aj0, ai1 - ai0), dtype=bool)
    for fk0, fj0, fi0, sub in fragments:
        dk, dj, di = sub.shape
        out[
            (fk0 - ak0) : (fk0 - ak0 + dk),
            (fj0 - aj0) : (fj0 - aj0 + dj),
            (fi0 - ai0) : (fi0 - ai0 + di),
        ] = sub
    nk, nj, ni = vol.data.shape
    return CroppedMask(
        data=out,
        offset_kji=(ak0, aj0, ai0),
        full_shape=(int(nk), int(nj), int(ni)),
        affine=vol.affine,
    )


def _planned_aug_on_cropped_occ(
    occ: CroppedOccupancy,
    curr_mask: np.ndarray,
    roi_mask: np.ndarray | None,
    roi_bbox: tuple[int, int, int, int, int, int] | None,
    vol: Volume,
) -> tuple[CroppedMask, dict]:
    """Đường cắt ROI siêu nhẹ khi ``target_bone`` là ``CroppedOccupancy``."""
    nk, nj, ni = vol.data.shape
    full_bbox = (0, nk, 0, nj, 0, ni)
    occ_bbox = occ.bbox_bounds
    ok0, ok1, oj0, oj1, oi0, oi1 = occ_bbox

    # Nếu base_mask được đặt nhưng khác curr_mask -> xử lý theo lát z trên toàn vùng hiệu lực.
    if occ.base_mask is not None and occ.base_mask.data is not curr_mask:
        active = roi_bbox if roi_mask is not None else full_bbox
        if active is None:
            return _build_aug_result(_empty_cropped_mask(vol), vol, 0, 0.0, 0, 0)
        return _planned_aug_slab_loop(
            target_arr=occ.base_mask.data,
            curr_mask=curr_mask,
            roi_mask=roi_mask,
            active_bbox=active,
            vol=vol,
            overlay_occ=occ,
        )

    # Tại đây ngoài occ_bbox: target == 0 (base_mask is None) hoặc target == curr_mask.
    if roi_mask is not None:
        if roi_bbox is None:
            return _build_aug_result(_empty_cropped_mask(vol), vol, 0, 0.0, 0, 0)
        inter = _intersect_bboxes(occ_bbox, roi_bbox)
    else:
        inter = occ_bbox

    # Tính số voxel xương bị xóa ngoài occ_bbox (chỉ có khi base_mask is None).
    removed_outside = 0
    if occ.base_mask is None:
        count_bbox = roi_bbox if roi_mask is not None else full_bbox
        total_curr = _count_masked_chunked(curr_mask, roi_mask, count_bbox)
        curr_in_inter = _count_masked_chunked(curr_mask, roi_mask, inter) if inter is not None else 0
        removed_outside = total_curr - curr_in_inter

    if inter is None:
        return _build_aug_result(_empty_cropped_mask(vol), vol, 0, 0.0, 0, removed_outside)

    ik0, ik1, ij0, ij1, ii0, ii1 = inter
    slab_k = _slab_step(ik1 - ik0, ij1 - ij0, ii1 - ii0)
    frac_sum = 0.0
    voxel_count = 0
    edge_count = 0
    removed_inside = 0
    fragments: list[tuple[int, int, int, np.ndarray]] = []

    for ks in range(ik0, ik1, slab_k):
        ke = min(ik1, ks + slab_k)
        tgt_sub = occ.data[
            (ks - ok0) : (ke - ok0),
            (ij0 - oj0) : (ij1 - oj0),
            (ii0 - oi0) : (ii1 - oi0),
        ]
        curr_sub = curr_mask[ks:ke, ij0:ij1, ii0:ii1]
        if roi_mask is not None:
            roi_sub = roi_mask[ks:ke, ij0:ij1, ii0:ii1]
            frac_sub = tgt_sub * (~curr_sub) * roi_sub
            removed_inside += int(np.count_nonzero(curr_sub & roi_sub & (tgt_sub < 0.5)))
        else:
            frac_sub = tgt_sub * (~curr_sub)
            removed_inside += int(np.count_nonzero(curr_sub & (tgt_sub < 0.5)))

        frac_sum += float(frac_sub.sum(dtype=np.float64))
        aug_sub = frac_sub >= 0.5
        if aug_sub.any():
            voxel_count += int(np.count_nonzero(aug_sub))
            edge_count += _dilated_overlap_count(aug_sub, curr_mask, ks, ij0, ii0)
            lb = _mask_bbox_chunked(aug_sub)
            if lb is not None:
                lk0, lk1, lj0, lj1, li0, li1 = lb
                fragments.append(
                    (ks + lk0, ij0 + lj0, ii0 + li0, aug_sub[lk0:lk1, lj0:lj1, li0:li1].copy())
                )

    aug_mask = _assemble_cropped_mask(fragments, vol)
    return _build_aug_result(
        aug_mask, vol, voxel_count, frac_sum, edge_count, removed_outside + removed_inside
    )


def _planned_aug_slab_loop(
    target_arr: np.ndarray,
    curr_mask: np.ndarray,
    roi_mask: np.ndarray | None,
    active_bbox: tuple[int, int, int, int, int, int],
    vol: Volume,
    overlay_occ: CroppedOccupancy | None = None,
) -> tuple[CroppedMask, dict]:
    """Tính planned augmentation theo lát z trong ``active_bbox`` (<= ~15 MiB ngay cả trên 600³)."""
    bk0, bk1, bj0, bj1, bi0, bi1 = active_bbox
    slab_k = _slab_step(bk1 - bk0, bj1 - bj0, bi1 - bi0)
    is_bool_target = (target_arr.dtype == np.dtype(bool)) and (overlay_occ is None)

    frac_sum = 0.0
    voxel_count = 0
    edge_count = 0
    removed_count = 0
    fragments: list[tuple[int, int, int, np.ndarray]] = []

    for ks in range(bk0, bk1, slab_k):
        ke = min(bk1, ks + slab_k)
        curr_sub = curr_mask[ks:ke, bj0:bj1, bi0:bi1]
        roi_sub = roi_mask[ks:ke, bj0:bj1, bi0:bi1] if roi_mask is not None else None
        if roi_sub is not None and not roi_sub.any():
            continue

        if is_bool_target:
            tgt_bool = target_arr[ks:ke, bj0:bj1, bi0:bi1]
            if roi_sub is not None:
                aug_sub = tgt_bool & (~curr_sub) & roi_sub
                removed_count += int(np.count_nonzero(curr_sub & (~tgt_bool) & roi_sub))
            else:
                aug_sub = tgt_bool & (~curr_sub)
                removed_count += int(np.count_nonzero(curr_sub & (~tgt_bool)))
            cnt = int(np.count_nonzero(aug_sub))
            if cnt > 0:
                frac_sum += float(cnt)
                voxel_count += cnt
                edge_count += _dilated_overlap_count(aug_sub, curr_mask, ks, bj0, bi0)
                lb = _mask_bbox_chunked(aug_sub)
                if lb is not None:
                    lk0, lk1, lj0, lj1, li0, li1 = lb
                    fragments.append(
                        (ks + lk0, bj0 + lj0, bi0 + li0, aug_sub[lk0:lk1, lj0:lj1, li0:li1].copy())
                    )
        else:
            tgt_sub = target_arr[ks:ke, bj0:bj1, bi0:bi1].astype(
                np.float32, copy=(overlay_occ is not None)
            )
            if overlay_occ is not None:
                inter = _intersect_bboxes((ks, ke, bj0, bj1, bi0, bi1), overlay_occ.bbox_bounds)
                if inter is not None:
                    ik0, ik1, ij0, ij1, ii0, ii1 = inter
                    ok0, oj0, oi0 = overlay_occ.offset_kji
                    tgt_slice = tgt_sub[
                        (ik0 - ks) : (ik1 - ks),
                        (ij0 - bj0) : (ij1 - bj0),
                        (ii0 - bi0) : (ii1 - bi0),
                    ]
                    occ_slice = overlay_occ.data[
                        (ik0 - ok0) : (ik1 - ok0),
                        (ij0 - oj0) : (ij1 - oj0),
                        (ii0 - oi0) : (ii1 - oi0),
                    ]
                    np.maximum(tgt_slice, occ_slice, out=tgt_slice)

            if roi_sub is not None:
                frac_sub = tgt_sub * (~curr_sub) * roi_sub
                removed_count += int(np.count_nonzero(curr_sub & roi_sub & (tgt_sub < 0.5)))
            else:
                frac_sub = tgt_sub * (~curr_sub)
                removed_count += int(np.count_nonzero(curr_sub & (tgt_sub < 0.5)))

            frac_sum += float(frac_sub.sum(dtype=np.float64))
            aug_sub = frac_sub >= 0.5
            if aug_sub.any():
                voxel_count += int(np.count_nonzero(aug_sub))
                edge_count += _dilated_overlap_count(aug_sub, curr_mask, ks, bj0, bi0)
                lb = _mask_bbox_chunked(aug_sub)
                if lb is not None:
                    lk0, lk1, lj0, lj1, li0, li1 = lb
                    fragments.append(
                        (ks + lk0, bj0 + lj0, bi0 + li0, aug_sub[lk0:lk1, lj0:lj1, li0:li1].copy())
                    )

    aug_mask = _assemble_cropped_mask(fragments, vol)
    return _build_aug_result(aug_mask, vol, voxel_count, frac_sum, edge_count, removed_count)


def planned_augmentation(
    target_bone: CroppedOccupancy | LabelMap | np.ndarray,
    current_bone: LabelMap | np.ndarray,
    vol: Volume,
    roi: LabelMap | np.ndarray | None = None,
    *,
    target_affine: np.ndarray | None = None,
    current_affine: np.ndarray | None = None,
    roi_affine: np.ndarray | None = None,
) -> tuple[CroppedMask, dict]:
    """PlannedAugmentation = TargetBone \\ CurrentBone (trong ROI).

    ``target_bone``: ``CroppedOccupancy`` (từ ``rasterize_occupancy``), ``LabelMap`` bool,
    hoặc mảng occupancy float/int ``[0, 1]`` kèm ``target_affine`` tường minh.
    ``current_bone``: ``LabelMap`` bool (hoặc ``ndarray`` bool kèm ``current_affine``).
    ``roi``: tùy chọn, ``LabelMap`` bool (hoặc ``ndarray`` bool kèm ``roi_affine``).
    Trả về ``(CroppedMask, dict)`` không cấp phát mảng toàn volume (an toàn trên CBCT 600³).
    """
    curr_mask = _unpack_mask(
        current_bone, vol, "current_bone", mask_affine=current_affine, require_bool=True
    )

    roi_mask: np.ndarray | None = None
    if roi is not None:
        roi_mask = _unpack_mask(roi, vol, "roi", mask_affine=roi_affine, require_bool=True)
    elif roi_affine is not None:
        raise GeometryError("roi_affine được truyền nhưng roi là None")

    if isinstance(target_bone, CroppedOccupancy):
        if target_affine is not None:
            assert_affine_matches(
                target_affine, target_bone.affine, "target_bone (target_affine vs CroppedOccupancy)"
            )
        assert_affine_matches(target_bone.affine, vol.affine, "target_bone")
        if target_bone.full_shape != vol.data.shape:
            raise GeometryError(
                f"target_bone: shape {target_bone.full_shape} khác volume {vol.data.shape}"
            )
        if target_bone.data.size > 0 and (
            not np.all(np.isfinite(target_bone.data))
            or float(target_bone.data.min()) < 0.0
            or float(target_bone.data.max()) > 1.0
        ):
            raise GeometryError("target_bone occupancy ngoài [0,1]")
        roi_bbox = _mask_bbox_chunked(roi_mask) if roi_mask is not None else None
        return _planned_aug_on_cropped_occ(target_bone, curr_mask, roi_mask, roi_bbox, vol)

    target_arr = _unpack_mask(
        target_bone, vol, "target_bone", mask_affine=target_affine, require_bool=False
    )
    if not (
        target_arr.dtype == np.dtype(bool)
        or np.issubdtype(target_arr.dtype, np.floating)
        or np.issubdtype(target_arr.dtype, np.integer)
    ):
        raise GeometryError(
            f"target_bone: phải là mask bool hoặc occupancy số thực [0, 1], nhận {target_arr.dtype}"
        )
    if target_arr.dtype != np.dtype(bool):
        _validate_numeric_occupancy_chunked(target_arr)

    nk, nj, ni = vol.data.shape
    if roi_mask is not None:
        roi_bbox = _mask_bbox_chunked(roi_mask)
        if roi_bbox is None:
            return _build_aug_result(_empty_cropped_mask(vol), vol, 0, 0.0, 0, 0)
        active_bbox = roi_bbox
    else:
        active_bbox = (0, nk, 0, nj, 0, ni)

    return _planned_aug_slab_loop(
        target_arr=target_arr,
        curr_mask=curr_mask,
        roi_mask=roi_mask,
        active_bbox=active_bbox,
        vol=vol,
    )
