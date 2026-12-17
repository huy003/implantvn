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

from collections.abc import Callable, Mapping
import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .dicom_io import Volume
from .grid import (
    _EXACT_INT_TYPES,
    _EXACT_REAL_NUM_TYPES,
    GeometryError,
    LabelMap,
    assert_affine_matches,
    validate_voxel_affine,
)

_EDT_INITIAL_MARGIN_MM = 6.0
_MAX_EDT_VOXELS = 1_000_000    # ~20 MiB peak với _edt_3d_low_mem (~20 B/voxel)
_SLAB_MAX_VOXELS = 1_000_000   # ~1 MiB bool / ~4 MiB float32 mỗi lát cắt z
_OCC_SLAB_VOXELS = 200_000     # ~14 MiB peak float64 tạm trong rasterize_occupancy
_SLICE_EDT_VEC_MAX_VOXELS = 200_000
_MAX_GEOM_SEQ_ITEMS = 2_000_000
_MAX_SURFACE_SAMPLE_POINTS = 10_000_000
_MAX_CROPPED_AXIS_DIM = 65_536
_MAX_CROPPED_TOTAL_VOXELS = 1_000_000_000
_FOV_INDEX_EPS = 1e-6


def _lps_to_index_affine(aff: np.ndarray, xyz: object) -> np.ndarray:
    """Chiếu tọa độ LPS mm sang chỉ số voxel [i, j, k] bằng ma trận affine float64 đã xác thực."""
    pts = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
    inv_aff = np.linalg.inv(aff)
    h = np.c_[pts, np.ones(len(pts), dtype=np.float64)]
    return (inv_aff @ h.T).T[:, :3]


def _index_to_lps_affine(aff: np.ndarray, ijk: object) -> np.ndarray:
    """Chiếu chỉ số voxel [i, j, k] sang tọa độ LPS mm bằng ma trận affine float64 đã xác thực."""
    idx = np.atleast_2d(np.asarray(ijk, dtype=np.float64))
    h = np.c_[idx, np.ones(len(idx), dtype=np.float64)]
    return (aff @ h.T).T[:, :3]


def _take_exact_items(value: object, expected_len: int, name: str) -> list[object]:
    """Đọc đúng expected_len phần tử bằng vòng lặp tường minh (không gọi __len__/__length_hint__)."""
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping, bool, np.bool_)):
        raise GeometryError(
            f"{name}: cần dãy {expected_len} phần tử, nhận {type(value).__name__}"
        )
    try:
        it = iter(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise GeometryError(
            f"{name}: cần dãy {expected_len} phần tử, nhận {type(value).__name__}"
        ) from exc
    out: list[object] = []
    for item in it:
        out.append(item)
        if len(out) > expected_len:
            raise GeometryError(
                f"{name}: cần đúng {expected_len} phần tử, nhận nhiều hơn {expected_len}"
            )
    if len(out) != expected_len:
        raise GeometryError(f"{name}: cần đúng {expected_len} phần tử, nhận {len(out)}")
    return out


def _materialize_geom_list(
    value: object,
    name: str,
    *,
    max_items: int = _MAX_GEOM_SEQ_ITEMS,
) -> list[object]:
    """Đọc iterable sang list bằng vòng lặp tường minh (tránh OverflowError từ __len__ lớn)."""
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping, bool, np.bool_)):
        raise GeometryError(f"{name}: cần dãy hợp lệ, nhận {type(value).__name__}")
    try:
        it = iter(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise GeometryError(f"{name}: cần iterable hợp lệ, nhận {type(value).__name__}") from exc
    out: list[object] = []
    for item in it:
        out.append(item)
        if len(out) > max_items:
            raise GeometryError(f"{name}: số phần tử vượt giới hạn an toàn ({max_items})")
    return out


@dataclass(frozen=True)
class Implant:
    entry_lps: tuple[float, float, float]   # tâm platform
    apex_lps: tuple[float, float, float]    # tâm đáy
    diameter_mm: float
    catalog_ref: str | None = None          # None = không thuộc catalog thật -> không được đề xuất

    @property
    def length_mm(self) -> float:
        entry = _validate_vec3(self.entry_lps, "Implant.entry_lps")
        apex = _validate_vec3(self.apex_lps, "Implant.apex_lps")
        with np.errstate(over="ignore", invalid="ignore"):
            length = float(np.linalg.norm(apex - entry))
        if not math.isfinite(length):
            raise GeometryError("Implant.length_mm: chiều dài implant tràn miền số thực hữu hạn")
        return length

    @property
    def axis(self) -> np.ndarray:
        entry = _validate_vec3(self.entry_lps, "Implant.entry_lps")
        apex = _validate_vec3(self.apex_lps, "Implant.apex_lps")
        with np.errstate(over="ignore", invalid="ignore"):
            diff = apex - entry
            length = float(np.linalg.norm(diff))
        if not math.isfinite(length) or length <= 1e-9:
            raise GeometryError("Implant.axis: trục implant suy biến hoặc tràn miền hữu hạn")
        return diff / length


def _validate_int_vec3(value: object, name: str) -> tuple[int, int, int]:
    """Kiểm tra bộ 3 số nguyên thuần (int/np.integer, từ chối bool/float/chuỗi)."""
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping, bool, np.bool_)):
        raise GeometryError(f"{name}: phải gồm 3 số nguyên (không nhận bool/float), nhận {type(value).__name__}")
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool) or value.dtype.kind == "b":
            raise GeometryError(f"{name}: không chấp nhận mảng bool")
        if value.shape != (3,):
            raise GeometryError(f"{name}: cần shape (3,), nhận {value.shape}")
        seq = value.tolist()
    else:
        seq = _take_exact_items(value, 3, name)
    out: list[int] = []
    for idx, item in enumerate(seq):
        if type(item) not in _EXACT_INT_TYPES:
            raise GeometryError(
                f"{name}[{idx}]: phải là số nguyên thuần (không nhận bool/float/timedelta64/lớp con), nhận {item!r}"
            )
        out.append(int(item))  # type: ignore[arg-type]
    return (out[0], out[1], out[2])


def _validate_cropped_meta(
    data: np.ndarray,
    offset_kji: tuple[int, int, int],
    full_shape: tuple[int, int, int],
    affine: object,
    class_name: str,
) -> tuple[tuple[int, int, int], tuple[int, int, int], np.ndarray]:
    if not isinstance(data, np.ndarray) or data.ndim != 3:
        raise GeometryError(f"{class_name}.data: phải là numpy.ndarray 3D [k, j, i]")
    shape_t = _validate_int_vec3(full_shape, f"{class_name}.full_shape")
    if (
        any(d <= 0 or d > _MAX_CROPPED_AXIS_DIM for d in shape_t)
        or (shape_t[0] * shape_t[1] * shape_t[2] > _MAX_CROPPED_TOTAL_VOXELS)
    ):
        raise GeometryError(
            f"{class_name}.full_shape: kích thước lưới không hợp lệ hoặc vượt giới hạn biểu diễn, nhận {shape_t}"
        )
    off_t = _validate_int_vec3(offset_kji, f"{class_name}.offset_kji")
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
        if type(k) not in _EXACT_INT_TYPES and not isinstance(k, slice):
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
        if type(k) in _EXACT_INT_TYPES:
            idx = int(k)  # type: ignore[arg-type]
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
            try:
                start, stop, step = k.indices(dim)  # type: ignore[union-attr]
                out_len = len(range(start, stop, step))
            except (OverflowError, ValueError) as exc:
                raise GeometryError("CroppedMask: chỉ số cắt lát tràn giới hạn biểu diễn") from exc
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

    try:
        out = np.zeros(tuple(out_shape), dtype=bool)
    except (OverflowError, ValueError, MemoryError) as exc:
        raise GeometryError("CroppedMask: lát cắt vượt giới hạn bộ nhớ biểu diễn") from exc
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
        try:
            out = np.zeros(self.full_shape, dtype=bool)
        except (OverflowError, ValueError, MemoryError) as exc:
            raise GeometryError("CroppedMask.to_dense: full_shape vượt giới hạn cấp phát") from exc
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
        extra = float(self.data[~base_sub].sum(dtype=np.float64)) if self.data.size > 0 else 0.0
        acc = float(total_base) + extra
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
        merged_block = np.where(mask.data[self.bbox_slices], np.float32(1.0), self.data)
        return CroppedOccupancy(
            data=merged_block,
            offset_kji=self.offset_kji,
            full_shape=self.full_shape,
            affine=self.affine,
            base_mask=mask,
        )

    def to_dense(self) -> np.ndarray:
        if self.base_mask is None:
            try:
                out = np.zeros(self.full_shape, dtype=np.float32)
            except (OverflowError, ValueError, MemoryError) as exc:
                raise GeometryError("CroppedOccupancy.to_dense: full_shape vượt giới hạn cấp phát") from exc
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

    @staticmethod
    def _coerce_cmp_scalar(other: object) -> float | None:
        if type(other) in _EXACT_REAL_NUM_TYPES:
            try:
                return float(other)  # type: ignore[arg-type]
            except OverflowError:
                return -math.inf if int(other) < 0 else math.inf  # type: ignore[arg-type]
        return None

    def __ge__(self, other):
        val = self._coerce_cmp_scalar(other)
        if val is not None:
            if self.base_mask is None and val > 0.0:
                return CroppedMask(
                    data=(self.data >= val),
                    offset_kji=self.offset_kji,
                    full_shape=self.full_shape,
                    affine=self.affine,
                )
            if self.base_mask is not None and 0.0 < val <= 1.0:
                out = self.base_mask.data.copy()
                if self.data.size > 0:
                    out[self.bbox_slices] |= self.data >= val
                return out
            return self.to_dense() >= val
        try:
            return self.to_dense() >= other
        except OverflowError as exc:
            raise GeometryError("CroppedOccupancy.__ge__: giá trị so sánh tràn miền số thực") from exc

    def __gt__(self, other):
        val = self._coerce_cmp_scalar(other)
        if val is not None:
            if self.base_mask is None and val >= 0.0:
                return CroppedMask(
                    data=(self.data > val),
                    offset_kji=self.offset_kji,
                    full_shape=self.full_shape,
                    affine=self.affine,
                )
            if self.base_mask is not None and 0.0 <= val < 1.0:
                out = self.base_mask.data.copy()
                if self.data.size > 0:
                    out[self.bbox_slices] |= self.data > val
                return out
            return self.to_dense() > val
        try:
            return self.to_dense() > other
        except OverflowError as exc:
            raise GeometryError("CroppedOccupancy.__gt__: giá trị so sánh tràn miền số thực") from exc

    def __le__(self, other):
        val = self._coerce_cmp_scalar(other)
        if val is not None:
            return self.to_dense() <= val
        try:
            return self.to_dense() <= other
        except OverflowError as exc:
            raise GeometryError("CroppedOccupancy.__le__: giá trị so sánh tràn miền số thực") from exc

    def __lt__(self, other):
        val = self._coerce_cmp_scalar(other)
        if val is not None:
            return self.to_dense() < val
        try:
            return self.to_dense() < other
        except OverflowError as exc:
            raise GeometryError("CroppedOccupancy.__lt__: giá trị so sánh tràn miền số thực") from exc

    def __repr__(self) -> str:
        return (
            f"CroppedOccupancy(full_shape={self.full_shape}, "
            f"crop_shape={self.data.shape}, offset_kji={self.offset_kji})"
        )


class _TruncatedSinusMask(np.ndarray):
    """Zero-copy marker retained through the batch EDT cache and its ROI views.

    Only a witnessed intersection is conclusive on this mask. Wait for the
    implant pose before refusing clearance, so other poses can still be checked.
    """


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
    _validate_volume_grid(vol, "vol")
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
    # Shared with BatchClearanceEvaluator. Check the acquisition faces before
    # the planner creates any EDT crop. Empty masks retain K7's null handling.
    if "sinus" in name.casefold() and arr.any() and _touches_fov(arr, vol):
        return arr.view(_TruncatedSinusMask)
    return arr


def _touches_fov(arr: np.ndarray, vol: Volume) -> bool:
    from ivn.bone_audit import audit_sinus_fov

    return audit_sinus_fov(LabelMap(arr, vol.affine)).truncated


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


def _validate_finite_float(value: object, name: str) -> float:
    """Kiểm tra số thực hữu hạn chính xác (không bool/timedelta64/lớp con), trả ``float``."""
    if isinstance(value, (bool, np.bool_)):
        raise GeometryError(f"{name}: không chấp nhận giá trị bool ({value!r})")
    if type(value) in _EXACT_REAL_NUM_TYPES:
        try:
            out = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError) as exc:
            raise GeometryError(f"{name}: giá trị tràn miền float64") from exc
    else:
        raise GeometryError(f"{name}: cần số thực hữu hạn, nhận {type(value).__name__}")
    if not math.isfinite(out):
        raise GeometryError(f"{name}: giá trị phải hữu hạn, nhận {value!r}")
    return out


def _validate_positive_float(value: object, name: str) -> float:
    out = _validate_finite_float(value, name)
    if out <= 0.0:
        raise GeometryError(f"{name}: giá trị phải > 0, nhận {out}")
    return out


def _validate_non_negative_float(value: object, name: str) -> float:
    out = _validate_finite_float(value, name)
    if out < 0.0:
        raise GeometryError(f"{name}: giá trị phải >= 0, nhận {out}")
    return out


def _validate_vec3(value: object, name: str) -> np.ndarray:
    """Kiểm tra vector 3 phần tử thực hữu hạn (không bool/complex) và trả ndarray float64 (3,)."""
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping, bool, np.bool_)):
        raise GeometryError(f"{name}: cần vector 3 phần tử, nhận {type(value).__name__}")
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool) or value.dtype.kind == "b" or np.iscomplexobj(value):
            raise GeometryError(f"{name}: không chấp nhận mảng bool hoặc số phức")
        if value.shape != (3,):
            raise GeometryError(f"{name}: cần shape (3,), nhận {value.shape}")
        raw = value.tolist()
        items = (raw[0], raw[1], raw[2])
    else:
        seq = _take_exact_items(value, 3, name)
        items = (seq[0], seq[1], seq[2])
    return np.array(
        [
            _validate_finite_float(items[0], f"{name}[0]"),
            _validate_finite_float(items[1], f"{name}[1]"),
            _validate_finite_float(items[2], f"{name}[2]"),
        ],
        dtype=np.float64,
    )


def _validate_spacing_vec3(spacing: object, name: str = "spacing") -> tuple[float, float, float]:
    """Kiểm tra bộ 3 spacing (sx, sy, sz) dương hữu hạn (> 1e-6 mm, không bool/complex/tràn float)."""
    vec = _validate_vec3(spacing, name)
    sx, sy, sz = float(vec[0]), float(vec[1]), float(vec[2])
    if sx <= 1e-6 or sy <= 1e-6 or sz <= 1e-6:
        raise GeometryError(f"{name}: mọi thành phần spacing phải > 1e-6 mm, nhận {(sx, sy, sz)}")
    return (sx, sy, sz)


def _validate_volume_grid(
    vol: Volume,
    name: str = "vol",
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Xác thực Volume: data 3D dương, affine trực chuẩn thuận tay phải, vol.spacing khớp ||affine[:3, j]||_2."""
    if not isinstance(vol, Volume):
        raise GeometryError(f"{name}: cần Volume, nhận {type(vol).__name__}")
    if (
        not isinstance(vol.data, np.ndarray)
        or vol.data.ndim != 3
        or any(int(d) <= 0 for d in vol.data.shape)
    ):
        raise GeometryError(f"{name}.data: phải là numpy.ndarray 3D có mọi chiều > 0")
    aff = validate_voxel_affine(vol.affine, name=f"{name}.affine")
    sp = _validate_spacing_vec3(vol.spacing, name=f"{name}.spacing")
    aff_norms = np.linalg.norm(aff[:3, :3], axis=0)
    if not np.allclose(sp, aff_norms, rtol=1e-3, atol=1e-5):
        raise GeometryError(
            f"{name}.spacing {sp} không khớp độ dài cột {name}.affine {aff_norms.tolist()}"
        )
    return aff, sp


def _validate_implant(imp: Implant) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Xác thực ``Implant`` fail-closed (tránh chia 0 khi ``entry_lps == apex_lps``)."""
    if not isinstance(imp, Implant):
        raise GeometryError(f"imp: cần Implant, nhận {type(imp).__name__}")
    entry = _validate_vec3(imp.entry_lps, "imp.entry_lps")
    apex = _validate_vec3(imp.apex_lps, "imp.apex_lps")
    diameter = _validate_positive_float(imp.diameter_mm, "imp.diameter_mm")
    with np.errstate(over="ignore", invalid="ignore"):
        diff = apex - entry
        length = float(np.linalg.norm(diff))
    if not math.isfinite(length) or length <= 1e-9:
        raise GeometryError("imp: chiều dài implant phải > 0 (entry_lps trùng apex_lps)")
    axis = diff / length
    return entry, apex, axis, length, diameter


def _sample_mask_order0_cropped(
    mask: np.ndarray,
    kc: np.ndarray,
    jc: np.ndarray,
    ic: np.ndarray,
    inb: np.ndarray,
) -> np.ndarray:
    """Lấy mẫu ``order=0`` trực tiếp ``O(N)`` trên mask bool (0 cấp phát khối 3D).

    Khớp tuyệt đối ``ndimage.map_coordinates(mask.astype(uint8), coords, order=0, cval=0)``
    với mọi điểm trong ``inb`` nhờ quy tắc làm tròn nửa lên ``floor(c + 0.5)``.
    """
    nk, nj, ni = mask.shape
    vals = np.zeros(kc.shape[0], dtype=np.uint8)
    idx_in = np.flatnonzero(inb)
    if idx_in.size == 0:
        return vals

    ks = np.clip(kc[idx_in], 0.0, float(nk - 1))
    js = np.clip(jc[idx_in], 0.0, float(nj - 1))
    is_ = np.clip(ic[idx_in], 0.0, float(ni - 1))
    kk = np.clip(np.floor(ks + 0.5).astype(np.intp), 0, nk - 1)
    jj = np.clip(np.floor(js + 0.5).astype(np.intp), 0, nj - 1)
    ii = np.clip(np.floor(is_ + 0.5).astype(np.intp), 0, ni - 1)
    vals[idx_in] = mask[kk, jj, ii].astype(np.uint8)
    return vals


def _sample_mask_order0_hit(mask: np.ndarray, ijk: np.ndarray) -> bool:
    """Kiểm tra ``map_coordinates(mask.astype(uint8), ijk[:, ::-1].T, order=0).any()`` (0 copy 3D)."""
    nk, nj, ni = mask.shape
    kk = np.clip(np.floor(ijk[:, 2] + 0.5).astype(np.intp), 0, nk - 1)
    jj = np.clip(np.floor(ijk[:, 1] + 0.5).astype(np.intp), 0, nj - 1)
    ii = np.clip(np.floor(ijk[:, 0] + 0.5).astype(np.intp), 0, ni - 1)
    return bool(mask[kk, jj, ii].any())


def _edt_3d_low_mem(
    struct_sub: np.ndarray,
    spacing: tuple[float, float, float],
) -> np.ndarray:
    """Tính 3D EDT ``float64`` trùng bit-for-bit với ``distance_transform_edt(~struct_sub)``.

    ``scipy.ndimage.distance_transform_edt(..., return_distances=True)`` cấp phát đồng thời
    ``ft`` (int32, 12 B/voxel), ``np.indices`` (12 B/voxel), hiệu ``int32`` (12 B/voxel) và
    mảng bình phương ``float64`` 3 kênh (24 B/voxel) — đỉnh ~49 B/voxel.
    Hàm này chỉ gọi ``return_distances=False, return_indices=True`` (chỉ ``ft``, 12 B/voxel)
    rồi tính từng lát z theo đúng thứ tự cộng ``(dk^2 + dj^2) + di^2``, giảm đỉnh bộ nhớ ~2.4×
    xuống ~20 B/voxel với kết quả trùng tuyệt đối từng bit (``max_abs_diff == 0.0``).
    """
    sx, sy, sz = _validate_spacing_vec3(spacing, "spacing")
    ft = ndimage.distance_transform_edt(
        ~struct_sub,
        sampling=(sz, sy, sx),
        return_distances=False,
        return_indices=True,
    )
    dk_n, dj_n, di_n = struct_sub.shape
    dist = np.empty((dk_n, dj_n, di_n), dtype=np.float64)
    jj = np.arange(dj_n, dtype=np.float64)[:, None]
    ii = np.arange(di_n, dtype=np.float64)[None, :]
    for k in range(dk_n):
        dk = (ft[0, k] - float(k)) * sz
        dj = (ft[1, k] - jj) * sy
        di = (ft[2, k] - ii) * sx
        sq = (dk * dk + dj * dj) + di * di
        np.sqrt(sq, out=dist[k])
    del ft
    return dist


def _sample_mask_trilinear(mask: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    """Nội suy tam tuyến tính ``O(N)`` trực tiếp trên mask bool ``[k, j, i]`` (0 cấp phát 3D)."""
    nk, nj, ni = mask.shape
    ii = np.clip(ijk[:, 0], 0.0, float(ni - 1))
    jj = np.clip(ijk[:, 1], 0.0, float(nj - 1))
    kk = np.clip(ijk[:, 2], 0.0, float(nk - 1))

    i0 = np.floor(ii).astype(np.intp)
    j0 = np.floor(jj).astype(np.intp)
    k0 = np.floor(kk).astype(np.intp)
    i1 = np.minimum(i0 + 1, ni - 1)
    j1 = np.minimum(j0 + 1, nj - 1)
    k1 = np.minimum(k0 + 1, nk - 1)

    wi = ii - i0
    wj = jj - j0
    wk = kk - k0
    w0i = 1.0 - wi
    w0j = 1.0 - wj
    w0k = 1.0 - wk

    return (
        w0k * w0j * w0i * mask[k0, j0, i0]
        + w0k * w0j * wi * mask[k0, j0, i1]
        + w0k * wj * w0i * mask[k0, j1, i0]
        + w0k * wj * wi * mask[k0, j1, i1]
        + wk * w0j * w0i * mask[k1, j0, i0]
        + wk * w0j * wi * mask[k1, j0, i1]
        + wk * wj * w0i * mask[k1, j1, i0]
        + wk * wj * wi * mask[k1, j1, i1]
    )


def _sample_mask_nearest(mask: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    """Lấy mẫu lân cận gần nhất ``O(N)`` trực tiếp trên mask bool ``[k, j, i]``."""
    nk, nj, ni = mask.shape
    ii = np.clip(np.rint(ijk[:, 0]).astype(np.intp), 0, ni - 1)
    jj = np.clip(np.rint(ijk[:, 1]).astype(np.intp), 0, nj - 1)
    kk = np.clip(np.rint(ijk[:, 2]).astype(np.intp), 0, nk - 1)
    return mask[kk, jj, ii]


def _orthonormal(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic right-handed orthonormal plane basis ``(u, w)`` perpendicular to unit ``axis``.

    Uses ``cross(axis, e_x)`` everywhere outside a tight ``1e-12`` squared-sine cone around ``(+-1, 0, 0)``
    (preserving exact sign-flip equivariance under axis-aligned DICOM flips ``diag(+-1, +-1, +-1)`` and
    bit-exact compatibility for all standard/tilted axes; covariant cylinder clearance additionally
    refines azimuth continuously via 1-Lipschitz branch-and-bound so clearance is basis-independent
    across all unit axes on S^2).
    """
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n > 0.0 and n != 1.0:
        ax = ax / n
    yz2 = float(ax[1] * ax[1] + ax[2] * ax[2])
    helper = np.array([1.0, 0.0, 0.0], dtype=np.float64) if yz2 > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(ax, helper)
    u /= float(np.linalg.norm(u))
    return u, np.cross(ax, u)


_DEFAULT_SURFACE_STEP_MM = 0.1
_SURFACE_COUNT_ULP_EPS = 1e-9
_FOV_INDEX_TOL = 1e-12
_AZIMUTH_BLEND_LO_YZ2 = 0.05
_AZIMUTH_BLEND_HI_YZ2 = 0.25


def _azimuth_refinement_weight(ax_vox: np.ndarray) -> float:
    """C^1 smooth partition-of-unity weight in ``[0, 1]`` gluing the polar continuous-azimuth chart
    (``yz2 <= 0.05``, weight 1) to the smooth ``cross(ax, e_x)`` chart (``yz2 >= 0.25``, weight 0).

    Eliminates all ring-basis discontinuities everywhere on S^2 (zero derivative at both endpoints,
    zero Hairy-Ball branch cut, and bit-exact preservation for all axes with ``yz2 >= 0.25``).
    """
    yz2 = float(ax_vox[1] * ax_vox[1] + ax_vox[2] * ax_vox[2])
    if yz2 <= _AZIMUTH_BLEND_LO_YZ2:
        return 1.0
    if yz2 >= _AZIMUTH_BLEND_HI_YZ2:
        return 0.0
    t = (_AZIMUTH_BLEND_HI_YZ2 - yz2) / (_AZIMUTH_BLEND_HI_YZ2 - _AZIMUTH_BLEND_LO_YZ2)
    return float(t * t * (3.0 - 2.0 * t))


def _implant_surface_grid_counts(length: float, radius: float, step: float) -> tuple[int, int, int]:
    """ULP-stabilized length count + exact scalar radial/angular counts shared by sampling and K7 bound."""
    try:
        n_ang = max(24, int(2.0 * np.pi * radius / step))
        n_len = max(2, int(math.floor(length / step + _SURFACE_COUNT_ULP_EPS)) + 1)
        n_rad = max(2, int(radius / step) + 1)
    except OverflowError as exc:
        raise GeometryError("implant_surface_points: mật độ lấy mẫu tràn giới hạn số nguyên") from exc
    return n_ang, n_len, n_rad


def _voxel_rotation_and_origin(
    aff: np.ndarray,
    sp: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    r_vox = aff[:3, :3] / np.asarray(sp, dtype=np.float64)[None, :]
    return r_vox, aff[:3, 3]


def _covariant_cylinder_frame(
    imp: Implant,
    aff: np.ndarray,
    sp: tuple[float, float, float],
    step_mm: float = _DEFAULT_SURFACE_STEP_MM,
    *,
    exact_axis_lps: tuple[float, float, float] | None = None,
    exact_length_mm: float | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    int,
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute validated translation-free SE(3)-covariant cylinder frame and sampling counts."""
    e, a, axis, length, diameter = _validate_implant(imp)
    step = _validate_positive_float(step_mm, "step_mm")
    r = diameter * 0.5
    r_vox, vol_origin = _voxel_rotation_and_origin(aff, sp)
    e_vox = r_vox.T @ (e - vol_origin)
    if exact_axis_lps is not None and exact_length_mm is not None:
        eff_len = _validate_positive_float(exact_length_mm, "exact_length_mm")
        ax_vec = _validate_vec3(exact_axis_lps, "exact_axis_lps")
        ax_norm = float(np.linalg.norm(ax_vec))
        if not math.isfinite(ax_norm) or ax_norm <= 1e-9:
            raise GeometryError("exact_axis_lps: trục implant suy biến")
        ax_vox = r_vox.T @ (ax_vec / ax_norm)
        ax_vox = ax_vox / float(np.linalg.norm(ax_vox))
        diff_vox = eff_len * ax_vox
        a_vox = e_vox + diff_vox
    else:
        eff_len = length
        a_vox = r_vox.T @ (a - vol_origin)
        diff_vox = a_vox - e_vox
        ax_vox = r_vox.T @ axis
        ax_vox = ax_vox / float(np.linalg.norm(ax_vox))

    n_ang, n_len, n_rad = _implant_surface_grid_counts(eff_len, r, step)
    if n_ang * (n_len + 2 * n_rad) > _MAX_SURFACE_SAMPLE_POINTS:
        raise GeometryError("implant_surface_points: step_mm quá nhỏ vượt giới hạn điểm lấy mẫu")
    u_vox, w_vox = _orthonormal(ax_vox)
    return e_vox, a_vox, diff_vox, ax_vox, eff_len, r, n_ang, n_len, n_rad, u_vox, w_vox, r_vox, vol_origin


_BOX_EDGE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def _covariant_cylinder_analytic_ijk_bounds(
    e_vox: np.ndarray,
    a_vox: np.ndarray,
    ax_vox: np.ndarray,
    r: float,
    sp: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form continuous-cylinder extents ``(lo_ijk, hi_ijk)`` in voxel indices (basis-independent)."""
    sp_arr = np.asarray(sp, dtype=np.float64)
    sin_axes = np.array(
        [
            math.hypot(float(ax_vox[1]), float(ax_vox[2])),
            math.hypot(float(ax_vox[0]), float(ax_vox[2])),
            math.hypot(float(ax_vox[0]), float(ax_vox[1])),
        ],
        dtype=np.float64,
    )
    ext_vox = float(r) * sin_axes
    lo_ijk = (np.minimum(e_vox, a_vox) - ext_vox) / sp_arr
    hi_ijk = (np.maximum(e_vox, a_vox) + ext_vox) / sp_arr
    return lo_ijk, hi_ijk


def _assert_covariant_cylinder_in_fov(
    e_vox: np.ndarray,
    a_vox: np.ndarray,
    ax_vox: np.ndarray,
    r: float,
    sp: tuple[float, float, float],
    shape_max: np.ndarray,
    ijk: np.ndarray,
) -> None:
    """Fail closed if exact analytic cylinder extents (or surface samples) extend outside volume FOV."""
    lo_ijk, hi_ijk = _covariant_cylinder_analytic_ijk_bounds(e_vox, a_vox, ax_vox, r, sp)
    if (
        not np.all(np.isfinite(lo_ijk))
        or not np.all(np.isfinite(hi_ijk))
        or not np.all(np.isfinite(ijk))
        or np.any(lo_ijk < -_FOV_INDEX_TOL)
        or np.any(hi_ijk > shape_max + _FOV_INDEX_TOL)
        or np.any(ijk < -_FOV_INDEX_TOL)
        or np.any(ijk > shape_max + _FOV_INDEX_TOL)
    ):
        raise GeometryError("Implant nằm (một phần) ngoài FOV — không đo")


def _covariant_cylinder_q_bounds(
    e_vox: np.ndarray,
    a_vox: np.ndarray,
    ax_vox: np.ndarray,
    r: float,
    sp: tuple[float, float, float],
    shape_kji: tuple[int, int, int],
    ijk: np.ndarray,
) -> tuple[int, int, int, int, int, int]:
    """Exact analytic continuous-cylinder integer index bounding box (basis-independent)."""
    nk, nj, ni = shape_kji
    shape_max = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)
    raw_lo, raw_hi = _covariant_cylinder_analytic_ijk_bounds(e_vox, a_vox, ax_vox, r, sp)
    lo_ijk = np.clip(raw_lo, 0.0, shape_max)
    hi_ijk = np.clip(raw_hi, 0.0, shape_max)
    q_k0 = max(0, min(int(math.floor(float(lo_ijk[2]))), int(np.floor(ijk[:, 2].min()))))
    q_k1 = min(nk - 1, max(int(math.ceil(float(hi_ijk[2]))), int(np.ceil(ijk[:, 2].max()))))
    q_j0 = max(0, min(int(math.floor(float(lo_ijk[1]))), int(np.floor(ijk[:, 1].min()))))
    q_j1 = min(nj - 1, max(int(math.ceil(float(hi_ijk[1]))), int(np.ceil(ijk[:, 1].max()))))
    q_i0 = max(0, min(int(math.floor(float(lo_ijk[0]))), int(np.floor(ijk[:, 0].min()))))
    q_i1 = min(ni - 1, max(int(math.ceil(float(hi_ijk[0]))), int(np.ceil(ijk[:, 0].max()))))
    return q_k0, q_k1, q_j0, q_j1, q_i0, q_i1


def _dist_origin_to_seg2d(ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    denom = dx * dx + dy * dy
    if denom <= 0.0:
        return math.hypot(ax, ay)
    t = -(ax * dx + ay * dy) / denom
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(ax + t * dx, ay + t * dy)


def _box_intersects_cylinder_exact(
    lo: np.ndarray,
    hi: np.ndarray,
    e_vox: np.ndarray,
    ax_vox: np.ndarray,
    eff_len: float,
    r: float,
    u_vox: np.ndarray,
    w_vox: np.ndarray,
) -> bool:
    """Exact basis-independent intersection between axis-aligned voxel box ``[lo, hi]`` and closed cylinder."""
    x0, x1 = float(lo[0] - e_vox[0]), float(hi[0] - e_vox[0])
    y0, y1 = float(lo[1] - e_vox[1]), float(hi[1] - e_vox[1])
    z0, z1 = float(lo[2] - e_vox[2]), float(hi[2] - e_vox[2])
    corners = np.array(
        [
            [x0, y0, z0], [x1, y0, z0],
            [x0, y1, z0], [x1, y1, z0],
            [x0, y0, z1], [x1, y0, z1],
            [x0, y1, z1], [x1, y1, z1],
        ],
        dtype=np.float64,
    )
    ts = corners @ ax_vox
    if float(ts.max()) < 0.0 or float(ts.min()) > eff_len:
        return False
    pts: list[np.ndarray] = []
    for idx in range(8):
        ti = float(ts[idx])
        if 0.0 <= ti <= eff_len:
            pts.append(corners[idx])
    for a_idx, b_idx in _BOX_EDGE_PAIRS:
        ta, tb = float(ts[a_idx]), float(ts[b_idx])
        if ta == tb:
            continue
        for plane_t in (0.0, eff_len):
            if (ta < plane_t < tb) or (tb < plane_t < ta):
                alpha = (plane_t - ta) / (tb - ta)
                pts.append(corners[a_idx] + alpha * (corners[b_idx] - corners[a_idx]))
    if not pts:
        return False
    poly = np.asarray(pts, dtype=np.float64)
    pu = poly @ u_vox
    pw = poly @ w_vox
    r2 = r * r
    if float(np.min(pu * pu + pw * pw)) <= r2:
        return True
    raw = sorted({(float(px), float(py)) for px, py in zip(pu, pw)})
    if len(raw) == 1:
        return math.hypot(raw[0][0], raw[0][1]) <= r
    if len(raw) == 2:
        return _dist_origin_to_seg2d(raw[0][0], raw[0][1], raw[1][0], raw[1][1]) <= r

    lower: list[tuple[float, float]] = []
    for p in raw:
        while len(lower) >= 2 and (
            (lower[-1][0] - lower[-2][0]) * (p[1] - lower[-2][1])
            - (lower[-1][1] - lower[-2][1]) * (p[0] - lower[-2][0])
        ) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(raw):
        while len(upper) >= 2 and (
            (upper[-1][0] - upper[-2][0]) * (p[1] - upper[-2][1])
            - (upper[-1][1] - upper[-2][1]) * (p[0] - upper[-2][0])
        ) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    n = len(hull)
    if n == 1:
        return math.hypot(hull[0][0], hull[0][1]) <= r
    if n == 2:
        return _dist_origin_to_seg2d(hull[0][0], hull[0][1], hull[1][0], hull[1][1]) <= r
    inside = True
    for idx in range(n):
        ha = hull[idx]
        hb = hull[(idx + 1) % n]
        if (hb[0] - ha[0]) * (-ha[1]) - (hb[1] - ha[1]) * (-ha[0]) < 0.0:
            inside = False
        if _dist_origin_to_seg2d(ha[0], ha[1], hb[0], hb[1]) <= r:
            return True
    return inside


def _cylinder_intersects_mask_voxels(
    struct_mask: np.ndarray,
    e_vox: np.ndarray,
    ax_vox: np.ndarray,
    eff_len: float,
    r: float,
    sp: tuple[float, float, float],
    u_vox: np.ndarray,
    w_vox: np.ndarray,
    q_bounds: tuple[int, int, int, int, int, int],
) -> bool:
    """Exact basis-independent intersection between closed cylinder and any mask voxel Voronoi cell."""
    nk, nj, ni = struct_mask.shape
    q_k0, q_k1, q_j0, q_j1, q_i0, q_i1 = q_bounds
    sub = struct_mask[q_k0 : q_k1 + 1, q_j0 : q_j1 + 1, q_i0 : q_i1 + 1]
    if not bool(sub.any()):
        return False
    kk, jj, ii = np.nonzero(sub)
    ii = ii + q_i0
    jj = jj + q_j0
    kk = kk + q_k0
    sx, sy, sz = sp
    sp_arr = np.asarray(sp, dtype=np.float64)
    max_vox = np.array([float(ni - 1) * sx, float(nj - 1) * sy, float(nk - 1) * sz], dtype=np.float64)
    ijk_fg = np.c_[ii, jj, kk].astype(np.float64)
    lo_all = np.maximum(0.0, (ijk_fg - 0.5) * sp_arr[None, :])
    hi_all = np.minimum(max_vox[None, :], (ijk_fg + 0.5) * sp_arr[None, :])
    mid_all = 0.5 * (lo_all + hi_all)
    he_all = 0.5 * (hi_all - lo_all)

    rel = mid_all - e_vox[None, :]
    t = rel @ ax_vox
    slab_half = he_all @ np.abs(ax_vox)
    rad = np.linalg.norm(rel - np.outer(t, ax_vox), axis=1)
    he_norm = np.linalg.norm(he_all, axis=1)
    cand = (t + slab_half >= 0.0) & (t - slab_half <= eff_len) & (rad <= r + he_norm)
    if not bool(np.any(cand)):
        return False
    if bool(np.any((t[cand] >= 0.0) & (t[cand] <= eff_len) & (rad[cand] <= r))):
        return True
    for c_i in np.flatnonzero(cand):
        if _box_intersects_cylinder_exact(
            lo_all[c_i], hi_all[c_i], e_vox, ax_vox, eff_len, r, u_vox, w_vox
        ):
            return True
    return False


def _refine_cylinder_rings_min_edt(
    eval_ijk: Callable[[np.ndarray], np.ndarray],
    e_vox: np.ndarray,
    a_vox: np.ndarray,
    diff_vox: np.ndarray,
    r: float,
    n_ang: int,
    n_len: int,
    n_rad: int,
    u_vox: np.ndarray,
    w_vox: np.ndarray,
    ijk_coarse: np.ndarray,
    d_coarse: np.ndarray,
    sp: tuple[float, float, float],
    shape_max: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Basis-independent global continuous-azimuth minimum of trilinear EDT over cylinder rings.

    Uses exact 1-Lipschitz branch-and-bound on ``theta in [0, 2*pi)`` starting from the coarse
    ``n_ang`` samples, removing any ``_orthonormal(ax_vox)`` roll-phase discontinuity for every
    unit axis on S^2 across arbitrary rigid SE(3) poses.
    """
    sp_arr = np.asarray(sp, dtype=np.float64)
    vals = np.asarray(d_coarse, dtype=np.float64)
    idx0 = int(np.argmin(vals))
    d_best = float(vals[idx0])
    best_vox = ijk_coarse[idx0] * sp_arr
    if d_best <= 0.0:
        return 0.0, best_vox

    ts = np.linspace(0.0, 1.0, n_len)
    radii_cap = np.linspace(0.0, r, n_rad)
    centers = np.concatenate(
        [
            e_vox[None, :] + ts[:, None] * diff_vox[None, :],
            np.repeat(a_vox[None, :], n_rad, axis=0),
            np.repeat(e_vox[None, :], n_rad, axis=0),
        ],
        axis=0,
    )
    radii = np.concatenate(
        [
            np.full(n_len, r, dtype=np.float64),
            radii_cap,
            radii_cap,
        ]
    )
    n_rings = int(centers.shape[0])
    ang0 = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    half_w = math.pi / float(n_ang)
    ring_idx = np.repeat(np.arange(n_rings, dtype=np.intp), n_ang)
    thetas = np.tile(ang0, n_rings)
    r_act = radii[ring_idx]
    keep = (r_act > 0.0) & ((vals - r_act * half_w) <= (d_best + 1e-11))
    sub_off = np.array([-2.0 / 3.0, 0.0, 2.0 / 3.0], dtype=np.float64)

    for _ in range(16):
        if not bool(np.any(keep)):
            break
        ring_idx = ring_idx[keep]
        thetas = thetas[keep]
        vals_k = vals[keep]
        r_k = radii[ring_idx]
        if float((r_k * half_w).max()) <= 1e-8:
            break
        if ring_idx.size > 2048:
            lb = vals_k - r_k * half_w
            sel = np.argpartition(lb, 2048)[:2048]
            ring_idx = ring_idx[sel]
            thetas = thetas[sel]
        ring_idx = np.repeat(ring_idx, 3)
        thetas = (thetas[:, None] + (sub_off * half_w)[None, :]).ravel()
        half_w /= 3.0
        c_act = centers[ring_idx]
        r_act = radii[ring_idx]
        pts_act = (
            c_act
            + (r_act * np.cos(thetas))[:, None] * u_vox[None, :]
            + (r_act * np.sin(thetas))[:, None] * w_vox[None, :]
        )
        ijk_act = np.clip(pts_act / sp_arr[None, :], 0.0, shape_max)
        vals = eval_ijk(ijk_act)
        idx_min = int(np.argmin(vals))
        cur_min = float(vals[idx_min])
        if cur_min < d_best:
            d_best = cur_min
            best_vox = pts_act[idx_min].copy()
            if d_best <= 0.0:
                return 0.0, best_vox
        keep = (vals - r_act * half_w) <= (d_best + 1e-11)

    return d_best, best_vox


def _covariant_implant_surface_in_volume(
    imp: Implant,
    aff: np.ndarray,
    sp: tuple[float, float, float],
    step_mm: float = _DEFAULT_SURFACE_STEP_MM,
    *,
    exact_axis_lps: tuple[float, float, float] | None = None,
    exact_length_mm: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample cylinder surface in translation-free SE(3)-covariant voxel frame ``r_vox``.

    Bit-identical to ``implant_surface_points(imp, step_mm)`` on axis-aligned zero-origin grids,
    while eliminating ring-basis rotation and 1000 mm translation drift across SE(3) poses.
    """
    (
        e_vox,
        a_vox,
        diff_vox,
        _ax_vox,
        _eff_len,
        r,
        n_ang,
        n_len,
        n_rad,
        u_vox,
        w_vox,
        r_vox,
        vol_origin,
    ) = _covariant_cylinder_frame(
        imp,
        aff,
        sp,
        step_mm,
        exact_axis_lps=exact_axis_lps,
        exact_length_mm=exact_length_mm,
    )
    ang = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
    ring_vox = np.cos(ang)[:, None] * u_vox + np.sin(ang)[:, None] * w_vox
    ts = np.linspace(0.0, 1.0, n_len)
    side_vox = (e_vox + ts[:, None, None] * diff_vox) + r * ring_vox[None]
    radii = np.linspace(0.0, r, n_rad)
    disk_vox = radii[:, None, None] * ring_vox[None]
    caps_vox = np.concatenate([(a_vox + disk_vox).reshape(-1, 3), (e_vox + disk_vox).reshape(-1, 3)])
    pts_vox = np.concatenate([side_vox.reshape(-1, 3), caps_vox], axis=0)
    ijk = pts_vox / np.asarray(sp, dtype=np.float64)
    pts_lps = (pts_vox @ r_vox.T) + vol_origin
    return pts_lps, ijk


def _collar_frustum_grid_counts(
    platform_radius_mm: float,
    body_radius_mm: float,
    collar_height_mm: float,
    step_mm: float,
) -> tuple[int, int, int, float, float]:
    """Shared sampling counts (n_ang, n_z, n_rad, max_r, slant_len) for collar frustum surface & K7 bound."""
    max_r = max(platform_radius_mm, body_radius_mm)
    n_ang = max(24, int(math.ceil(2.0 * math.pi * max_r / step_mm)))
    slant_len = math.hypot(collar_height_mm, platform_radius_mm - body_radius_mm)
    n_z = max(2, int(math.ceil(slant_len / step_mm)) + 1)
    n_rad = max(2, int(math.ceil(platform_radius_mm / step_mm)) + 1)
    return n_ang, n_z, n_rad, max_r, slant_len


def _collar_frustum_sampling_bound_mm(
    platform_radius_mm: float,
    body_radius_mm: float,
    collar_height_mm: float,
    *,
    step_mm: float,
) -> float:
    """Exact K7 upper bound (mm) from any point on collar frustum sidewall or platform cap to nearest sample."""
    n_ang, n_z, n_rad, max_r, slant_len = _collar_frustum_grid_counts(
        platform_radius_mm, body_radius_mm, collar_height_mm, step_mm
    )
    max_arc = 2.0 * math.pi * max_r / n_ang
    slant_step = slant_len / (n_z - 1)
    top_rad_step = platform_radius_mm / (n_rad - 1)
    return float(
        max(
            0.5 * math.hypot(slant_step, max_arc),
            0.5 * math.hypot(top_rad_step, max_arc),
        )
    )


def _collar_frustum_surface_points_and_ijk(
    entry_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    platform_radius_mm: float,
    body_radius_mm: float,
    collar_height_mm: float,
    *,
    step_mm: float,
    vol_origin: np.ndarray,
    r_vox: np.ndarray,
    spacing: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Sample tapered coronal collar frustum in translation-free SE(3)-covariant voxel-local coordinates."""
    e = np.asarray(entry_lps, dtype=np.float64)
    ax = np.asarray(axis_lps, dtype=np.float64)
    ax_norm = float(np.linalg.norm(ax))
    if ax_norm > 0.0 and ax_norm != 1.0:
        ax = ax / ax_norm
    e_vox = r_vox.T @ (e - vol_origin)
    ax_vox = r_vox.T @ ax
    ax_vox = ax_vox / float(np.linalg.norm(ax_vox))
    u_vox, w_vox = _orthonormal(ax_vox)
    n_ang, n_z, n_rad, _max_r, _slant_len = _collar_frustum_grid_counts(
        platform_radius_mm, body_radius_mm, collar_height_mm, step_mm
    )
    ang = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    ring_vox = np.cos(ang)[:, None] * u_vox + np.sin(ang)[:, None] * w_vox
    zs = np.linspace(0.0, collar_height_mm, n_z)
    rs = platform_radius_mm + (body_radius_mm - platform_radius_mm) * (zs / collar_height_mm)
    side_vox = (e_vox + zs[:, None, None] * ax_vox[None, None, :]) + rs[:, None, None] * ring_vox[None, :, :]
    radii = np.linspace(0.0, platform_radius_mm, n_rad)
    top_disk_vox = (e_vox + radii[:, None, None] * ring_vox[None, :, :]).reshape(-1, 3)
    pts_vox = np.concatenate([side_vox.reshape(-1, 3), top_disk_vox], axis=0)
    c_ijk = pts_vox / np.asarray(spacing, dtype=np.float64)
    c_pts = (pts_vox @ r_vox.T) + vol_origin
    return c_pts, c_ijk


def _collar_frustum_contains_mask(
    entry_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    platform_radius_mm: float,
    body_radius_mm: float,
    collar_height_mm: float,
    structure_mask: np.ndarray,
    vol: Volume,
) -> bool:
    """Exact vectorized interior overlap test between mask voxels and the tapered coronal collar frustum."""
    e = np.asarray(entry_lps, dtype=np.float64)
    ax = np.asarray(axis_lps, dtype=np.float64)
    ax_norm = float(np.linalg.norm(ax))
    if ax_norm > 0.0 and ax_norm != 1.0:
        ax = ax / ax_norm
    c_end = e + collar_height_mm * ax
    max_r = max(platform_radius_mm, body_radius_mm)
    corners = np.array(
        [
            [x, y, z]
            for x in (min(e[0], c_end[0]) - max_r, max(e[0], c_end[0]) + max_r)
            for y in (min(e[1], c_end[1]) - max_r, max(e[1], c_end[1]) + max_r)
            for z in (min(e[2], c_end[2]) - max_r, max(e[2], c_end[2]) + max_r)
        ],
        dtype=np.float64,
    )
    ijk = vol.lps_to_index(corners)
    lo = np.clip(np.floor(ijk.min(0)).astype(int) - 1, 0, None)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 2, np.array(structure_mask.shape)[::-1])
    sub = structure_mask[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]]
    kk, jj, ii = np.nonzero(sub)
    if kk.size == 0:
        return False
    vol_aff = np.asarray(vol.affine, dtype=np.float64)
    sp = np.asarray(vol.spacing, dtype=np.float64)
    r_vox = vol_aff[:3, :3] / sp[None, :]
    e_vox = r_vox.T @ (e - vol_aff[:3, 3])
    ax_vox = r_vox.T @ ax
    ax_vox = ax_vox / float(np.linalg.norm(ax_vox))
    pts_vox = np.c_[ii + lo[0], jj + lo[1], kk + lo[2]].astype(np.float64) * sp[None, :]
    rel = pts_vox - e_vox
    t = rel @ ax_vox
    radial = np.linalg.norm(rel - np.outer(t, ax_vox), axis=1)
    in_z = (t >= -1e-12) & (t <= collar_height_mm + 1e-12)
    if not bool(np.any(in_z)):
        return False
    t_in = np.clip(t[in_z], 0.0, collar_height_mm)
    r_at_t = platform_radius_mm + (body_radius_mm - platform_radius_mm) * (t_in / collar_height_mm)
    return bool(np.any(radial[in_z] <= r_at_t))


def _collar_frustum_clearance_to_structure(
    entry_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    platform_radius_mm: float,
    body_radius_mm: float,
    collar_height_mm: float,
    structure: LabelMap | np.ndarray,
    vol: Volume,
    *,
    error_budget_mm: float,
    structure_name: str,
    surface_step_mm: float = _DEFAULT_SURFACE_STEP_MM,
    mask_affine: np.ndarray | None = None,
) -> dict:
    """Single-source-of-truth K7 clearance/collision for a tapered coronal collar frustum against a risk mask."""
    aff, sp = _validate_volume_grid(vol, "vol")
    budget = _validate_non_negative_float(error_budget_mm, "error_budget_mm")
    step = _validate_positive_float(surface_step_mm, "surface_step_mm")
    if not isinstance(structure_name, str) or not structure_name.strip():
        raise GeometryError("structure_name: phải là chuỗi không rỗng")
    struct_mask = _unpack_mask(
        structure, vol, structure_name, mask_affine=mask_affine, require_bool=True
    )
    if not bool(struct_mask.any()):
        raise GeometryError(f"{structure_name}: mask rỗng — không thể đo, không được báo 'an toàn'")
    r_vox, vol_origin = _voxel_rotation_and_origin(aff, sp)
    _c_pts, c_ijk = _collar_frustum_surface_points_and_ijk(
        entry_lps,
        axis_lps,
        platform_radius_mm,
        body_radius_mm,
        collar_height_mm,
        step_mm=step,
        vol_origin=vol_origin,
        r_vox=r_vox,
        spacing=sp,
    )
    nk, nj, ni = vol.data.shape
    shape = np.array([ni, nj, nk], dtype=np.float64)
    shape_max = shape - 1.0
    c_e = np.asarray(entry_lps, dtype=np.float64)
    c_ax = np.asarray(axis_lps, dtype=np.float64)
    c_ax_n = float(np.linalg.norm(c_ax))
    if c_ax_n > 0.0 and c_ax_n != 1.0:
        c_ax = c_ax / c_ax_n
    c_e_vox = r_vox.T @ (c_e - vol_origin)
    c_ax_vox = r_vox.T @ c_ax
    c_ax_vox = c_ax_vox / float(np.linalg.norm(c_ax_vox))
    c_end_vox = c_e_vox + float(collar_height_mm) * c_ax_vox
    c_sin = np.array(
        [
            math.hypot(float(c_ax_vox[1]), float(c_ax_vox[2])),
            math.hypot(float(c_ax_vox[0]), float(c_ax_vox[2])),
            math.hypot(float(c_ax_vox[0]), float(c_ax_vox[1])),
        ],
        dtype=np.float64,
    )
    sp_arr_c = np.asarray(sp, dtype=np.float64)
    c_lo_ijk = np.minimum(c_e_vox - float(platform_radius_mm) * c_sin, c_end_vox - float(body_radius_mm) * c_sin) / sp_arr_c
    c_hi_ijk = np.maximum(c_e_vox + float(platform_radius_mm) * c_sin, c_end_vox + float(body_radius_mm) * c_sin) / sp_arr_c
    if (
        not np.all(np.isfinite(c_lo_ijk))
        or not np.all(np.isfinite(c_hi_ijk))
        or not np.all(np.isfinite(c_ijk))
        or np.any(c_lo_ijk < -_FOV_INDEX_TOL)
        or np.any(c_hi_ijk > shape_max + _FOV_INDEX_TOL)
        or np.any(c_ijk < -_FOV_INDEX_TOL)
        or np.any(c_ijk > shape_max + _FOV_INDEX_TOL)
    ):
        raise GeometryError("Collar frustum nằm (một phần) ngoài FOV — không đo")
    c_ijk = np.clip(c_ijk, 0.0, shape_max)
    half_voxel = 0.5 * max(sp)
    c_disc = float(round(half_voxel, 3))

    surface_hit = _sample_mask_order0_hit(struct_mask, c_ijk)
    interior_hit = _collar_frustum_contains_mask(
        entry_lps, axis_lps, platform_radius_mm, body_radius_mm, collar_height_mm, struct_mask, vol
    )
    if surface_hit or interior_hit:
        return {
            "value_mm": 0.0,
            "value_after_budget_mm": float(round(0.0 - budget, 3)),
            "collision": True,
            "discretization_mm": c_disc,
        }
    if isinstance(struct_mask, _TruncatedSinusMask):
        raise GeometryError("truncated_sinus: không xác định khoảng hở khi mask chạm biên FOV")

    q_k0 = max(0, int(np.floor(c_ijk[:, 2].min())))
    q_k1 = min(nk - 1, int(np.ceil(c_ijk[:, 2].max())))
    q_j0 = max(0, int(np.floor(c_ijk[:, 1].min())))
    q_j1 = min(nj - 1, int(np.ceil(c_ijk[:, 1].max())))
    q_i0 = max(0, int(np.floor(c_ijk[:, 0].min())))
    q_i1 = min(ni - 1, int(np.ceil(c_ijk[:, 0].max())))
    d = _edt_distances_at_points(struct_mask, c_ijk, sp, q_k0, q_k1, q_j0, q_j1, q_i0, q_i1)
    bound = mask_discretization_bound_mm(sp) + _collar_frustum_sampling_bound_mm(
        platform_radius_mm, body_radius_mm, collar_height_mm, step_mm=step
    )
    measured = max(0.0, float(float(d.min()) - bound))
    return {
        "value_mm": float(round(measured, 3)),
        "value_after_budget_mm": float(round(measured - budget, 3)),
        "collision": False,
        "discretization_mm": c_disc,
    }


def _surface_containment_ratio_from_ijk(
    bone: LabelMap | np.ndarray,
    vol: Volume,
    ijk_pts: np.ndarray,
    *,
    mask_affine: np.ndarray | None = None,
) -> float:
    """Nearest-voxel bone containment fraction from validated voxel-local IJK coordinates."""
    _validate_volume_grid(vol, "vol")
    bone_mask = _unpack_mask(bone, vol, "bone", mask_affine=mask_affine, require_bool=True)
    ijk = np.asarray(ijk_pts, dtype=np.float64)
    if ijk.ndim != 2 or ijk.shape[0] == 0 or ijk.shape[1] != 3 or not bool(np.all(np.isfinite(ijk))):
        raise GeometryError("ijk_pts: phải là mảng (N, 3) hữu hạn")
    nk, nj, ni = bone_mask.shape
    shape = np.array([ni, nj, nk], dtype=np.float64)
    if np.any(ijk < -_FOV_INDEX_TOL) or np.any(ijk > (shape - 1.0) + _FOV_INDEX_TOL):
        raise GeometryError("Implant nằm (một phần) ngoài FOV — không đo")
    ijk = np.clip(ijk, 0.0, shape - 1.0)
    kk = np.clip(np.floor(ijk[:, 2] + 0.5).astype(np.intp), 0, nk - 1)
    jj = np.clip(np.floor(ijk[:, 1] + 0.5).astype(np.intp), 0, nj - 1)
    ii = np.clip(np.floor(ijk[:, 0] + 0.5).astype(np.intp), 0, ni - 1)
    return float(round(float(np.mean(bone_mask[kk, jj, ii])), 6))


def _eval_covariant_clearance_with_cache(
    evaluator: object,
    imp: Implant,
    *,
    error_budget_mm: float,
    surface_step_mm: float = _DEFAULT_SURFACE_STEP_MM,
    exact_axis_lps: tuple[float, float, float] | None = None,
    exact_length_mm: float | None = None,
) -> dict:
    """Evaluate SE(3)-covariant K7 clearance reusing ``BatchClearanceEvaluator`` certified EDT caches.

    Preserves live affine/mask revalidation, exact requested ``surface_step_mm`` across all cache/fallback
    tiers, basis-independent continuous-azimuth refinement across all unit axes on S^2, and
    ``_FOV_INDEX_TOL`` flush-boundary tolerance across arbitrary SE(3) 1000 mm poses.
    """
    live_vol_aff, live_vol_sp = evaluator._revalidate_live_grid()  # type: ignore[attr-defined]
    evaluator._refresh_mask_cache_if_edited()  # type: ignore[attr-defined]
    _validate_implant(imp)
    budget = _validate_non_negative_float(error_budget_mm, "error_budget_mm")
    step = _validate_positive_float(surface_step_mm, "surface_step_mm")
    if evaluator._is_empty:  # type: ignore[attr-defined]
        raise GeometryError(
            f"{evaluator._structure_name}: mask rỗng — không thể đo, không được báo 'an toàn'"  # type: ignore[attr-defined]
        )

    (
        e_vox,
        a_vox,
        diff_vox,
        ax_vox,
        eff_len,
        r,
        n_ang,
        n_len,
        n_rad,
        u_vox,
        w_vox,
        r_vox,
        vol_origin,
    ) = _covariant_cylinder_frame(
        imp,
        live_vol_aff,
        live_vol_sp,
        step,
        exact_axis_lps=exact_axis_lps,
        exact_length_mm=exact_length_mm,
    )
    sp_arr = np.asarray(live_vol_sp, dtype=np.float64)
    ang = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
    ring_vox = np.cos(ang)[:, None] * u_vox + np.sin(ang)[:, None] * w_vox
    ts = np.linspace(0.0, 1.0, n_len)
    side_vox = (e_vox + ts[:, None, None] * diff_vox) + r * ring_vox[None]
    radii = np.linspace(0.0, r, n_rad)
    disk_vox = radii[:, None, None] * ring_vox[None]
    caps_vox = np.concatenate([(a_vox + disk_vox).reshape(-1, 3), (e_vox + disk_vox).reshape(-1, 3)])
    pts_vox = np.concatenate([side_vox.reshape(-1, 3), caps_vox], axis=0)
    ijk = pts_vox / sp_arr

    nk, nj, ni = evaluator._init_vol_shape  # type: ignore[attr-defined]
    shape = np.array([ni, nj, nk], dtype=np.float64)
    shape_max = shape - 1.0
    _assert_covariant_cylinder_in_fov(e_vox, a_vox, ax_vox, r, live_vol_sp, shape_max, ijk)
    ijk = np.clip(ijk, 0.0, shape_max)

    q_bounds = _covariant_cylinder_q_bounds(
        e_vox, a_vox, ax_vox, r, live_vol_sp, (nk, nj, ni), ijk
    )
    q_k0, q_k1, q_j0, q_j1, q_i0, q_i1 = q_bounds
    sx, sy, sz = live_vol_sp
    cell_diag = float(evaluator._cell_diag)  # type: ignore[attr-defined]

    def _try_cached_refined(
        edt: np.ndarray,
        bounds_kji: tuple[int, int, int, int, int, int],
    ) -> tuple[dict | None, float | None]:
        lo_k, hi_k, lo_j, hi_j, lo_i, hi_i = bounds_kji
        if not (
            q_k0 >= lo_k
            and q_k1 < hi_k
            and q_j0 >= lo_j
            and q_j1 < hi_j
            and q_i0 >= lo_i
            and q_i1 < hi_i
        ):
            return None, None

        def _eval_ijk(pts_ijk: np.ndarray) -> np.ndarray:
            coords = np.vstack((pts_ijk[:, 2] - lo_k, pts_ijk[:, 1] - lo_j, pts_ijk[:, 0] - lo_i))
            return ndimage.map_coordinates(edt, coords, order=1)

        d_coarse = _eval_ijk(ijk)
        gaps: list[float] = []
        if lo_k > 0:
            gaps.append((q_k0 - lo_k + 1) * sz)
        if hi_k < nk:
            gaps.append((hi_k - q_k1) * sz)
        if lo_j > 0:
            gaps.append((q_j0 - lo_j + 1) * sy)
        if hi_j < nj:
            gaps.append((hi_j - q_j1) * sy)
        if lo_i > 0:
            gaps.append((q_i0 - lo_i + 1) * sx)
        if hi_i < ni:
            gaps.append((hi_i - q_i1) * sx)
        min_wall_gap = min(gaps) if gaps else float("inf")
        idx_coarse = int(np.argmin(d_coarse))
        d_coarse_min = float(d_coarse[idx_coarse])
        if min_wall_gap <= d_coarse_min + cell_diag + 1e-9:
            return None, d_coarse_min

        blend_w = _azimuth_refinement_weight(ax_vox)
        struct_mask = evaluator._struct_mask  # type: ignore[attr-defined]
        bound = conservative_clearance_bound_mm(imp, live_vol_sp, step)
        if blend_w > 0.0:
            d_cont, best_vox = _refine_cylinder_rings_min_edt(
                _eval_ijk,
                e_vox,
                a_vox,
                diff_vox,
                r,
                n_ang,
                n_len,
                n_rad,
                u_vox,
                w_vox,
                ijk,
                d_coarse,
                live_vol_sp,
                shape_max,
            )
            if blend_w >= 1.0:
                d_min = d_cont
                closest_vox = best_vox
            else:
                d_min = (1.0 - blend_w) * d_coarse_min + blend_w * d_cont
                closest_vox = (1.0 - blend_w) * pts_vox[idx_coarse] + blend_w * best_vox
        else:
            d_min = d_coarse_min
            closest_vox = pts_vox[idx_coarse]
        best_lps = (closest_vox @ r_vox.T) + vol_origin
        if d_coarse_min > bound + 1e-6:
            surface_hit = False
        else:
            surface_hit = _cylinder_intersects_mask_voxels(
                struct_mask, e_vox, ax_vox, eff_len, r, live_vol_sp, u_vox, w_vox, q_bounds
            )
        interior_hit = _structure_inside_implant(
            imp, struct_mask, evaluator._vol, aff=live_vol_aff  # type: ignore[attr-defined]
        )
        collision = bool(surface_hit or interior_hit)
        half_voxel = 0.5 * max(live_vol_sp)
        measured = 0.0 if collision else max(0.0, float(d_min - bound))
        return (
            {
                "type": f"clearance_{evaluator._structure_name}",  # type: ignore[attr-defined]
                "definition": (
                    "conservative lower bound of min distance implant envelope surface -> structure mask "
                    "(EDT minus ||spacing|| minus surface-sampling bound, LPS mm)"
                ),
                "value_mm": round(measured, 3),
                "collision": collision,
                "interior_overlap": bool(interior_hit),
                "contact_within_discretization": (not collision) and measured < half_voxel,
                "error_budget_mm": budget,
                "value_after_budget_mm": round(measured - budget, 3),
                "discretization_mm": round(half_voxel, 3),
                "closest_implant_point_lps": [round(float(x), 3) for x in best_lps],
            },
            d_min,
        )

    if evaluator._sub_edt is not None:  # type: ignore[attr-defined]
        res, _ = _try_cached_refined(evaluator._sub_edt, evaluator._roi_bounds_kji)  # type: ignore[attr-defined]
        if res is not None:
            return res
    elif evaluator._max_edt_voxels > 0:  # type: ignore[attr-defined]
        if evaluator._lazy_edt is not None and evaluator._lazy_bounds_kji is not None:  # type: ignore[attr-defined]
            res, _ = _try_cached_refined(evaluator._lazy_edt, evaluator._lazy_bounds_kji)  # type: ignore[attr-defined]
            if res is not None:
                return res
        lazy_cap = min(evaluator._max_edt_voxels, 600_000)  # type: ignore[attr-defined]
        bounds = evaluator._cropped_box_around_q(q_bounds, 8.0)  # type: ignore[attr-defined]
        n_vox = (bounds[1] - bounds[0]) * (bounds[3] - bounds[2]) * (bounds[5] - bounds[4])
        if n_vox > lazy_cap:
            bounds = evaluator._cropped_box_around_q(q_bounds, _EDT_INITIAL_MARGIN_MM)  # type: ignore[attr-defined]
            n_vox = (bounds[1] - bounds[0]) * (bounds[3] - bounds[2]) * (bounds[5] - bounds[4])
        if n_vox <= lazy_cap:
            lo_k, hi_k, lo_j, hi_j, lo_i, hi_i = bounds
            sub = evaluator._struct_mask[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]  # type: ignore[attr-defined]
            if bool(sub.any()):
                evaluator._lazy_edt = None  # type: ignore[attr-defined]
                evaluator._lazy_bounds_kji = None  # type: ignore[attr-defined]
                edt = _edt_3d_low_mem(sub, live_vol_sp)
                res, d_min = _try_cached_refined(edt, bounds)
                if res is not None:
                    evaluator._lazy_edt = edt  # type: ignore[attr-defined]
                    evaluator._lazy_bounds_kji = bounds  # type: ignore[attr-defined]
                    return res
                del edt
                if d_min is not None:
                    r_req = d_min + cell_diag + 1e-9
                    bounds2 = evaluator._cropped_box_around_q(q_bounds, r_req)  # type: ignore[attr-defined]
                    n_vox2 = (
                        (bounds2[1] - bounds2[0])
                        * (bounds2[3] - bounds2[2])
                        * (bounds2[5] - bounds2[4])
                    )
                    if n_vox2 <= lazy_cap:
                        lo2_k, hi2_k, lo2_j, hi2_j, lo2_i, hi2_i = bounds2
                        edt2 = _edt_3d_low_mem(
                            evaluator._struct_mask[lo2_k:hi2_k, lo2_j:hi2_j, lo2_i:hi2_i],  # type: ignore[attr-defined]
                            live_vol_sp,
                        )
                        res2, _ = _try_cached_refined(edt2, bounds2)
                        if res2 is not None:
                            evaluator._lazy_edt = edt2  # type: ignore[attr-defined]
                            evaluator._lazy_bounds_kji = bounds2  # type: ignore[attr-defined]
                            return res2
                        del edt2

    return clearance_to_structure(
        imp,
        evaluator._structure_lm,  # type: ignore[attr-defined]
        evaluator._vol,  # type: ignore[attr-defined]
        error_budget_mm=budget,
        structure_name=evaluator._structure_name,  # type: ignore[attr-defined]
        surface_step_mm=step,
        covariant=True,
        exact_axis_lps=exact_axis_lps,
        exact_length_mm=exact_length_mm,
    )


def implant_surface_points(imp: Implant, step_mm: float = 0.1) -> np.ndarray:
    """Điểm mẫu trên bề mặt khối trụ bao (envelope) của implant: thân + đáy + mặt trên."""
    e, a, axis, length, diameter = _validate_implant(imp)
    step = _validate_positive_float(step_mm, "step_mm")
    r = diameter / 2.0
    u, w = _orthonormal(axis)
    n_ang, n_len, n_rad = _implant_surface_grid_counts(length, r, step)
    if n_ang * (n_len + 2 * n_rad) > _MAX_SURFACE_SAMPLE_POINTS:
        raise GeometryError("implant_surface_points: step_mm quá nhỏ vượt giới hạn điểm lấy mẫu")
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w
    ts = np.linspace(0, 1, n_len)
    side = (e + ts[:, None, None] * (a - e)) + r * ring[None]
    radii = np.linspace(0, r, n_rad)
    disk = radii[:, None, None] * ring[None]
    caps = np.concatenate([(a + disk).reshape(-1, 3), (e + disk).reshape(-1, 3)])
    return np.concatenate([side.reshape(-1, 3), caps])


def implant_surface_sampling_bound_mm(imp: Implant, step_mm: float = _DEFAULT_SURFACE_STEP_MM) -> float:
    """Cận trên (mm) khoảng cách từ MỌI điểm trên bề mặt envelope tới điểm mẫu gần nhất của
    ``implant_surface_points(imp, step_mm)``.

    Tính đúng theo lưới lấy mẫu thật (không dùng ``step_mm`` suông): thân trụ có bước dọc trục
    ``aL = L / (nL - 1)`` và cung chu vi ``2*pi*r / n_ang``; mặt đáy/mặt trên có bước hướng kính
    ``r / (nr - 1)`` và cung chu vi ngoài cùng. Một điểm bất kỳ trên ô lưới lệch nhiều nhất nửa
    mỗi bước theo hai hướng, khoảng cách Euclid <= ``sqrt((a/2)^2 + (arc/2)^2)`` (dây cung <= cung).
    Vì khoảng cách tới bất kỳ tập nào là 1-Lipschitz, min trên mẫu vượt min trên bề mặt thật
    không quá cận này.
    """
    step = _validate_positive_float(step_mm, "step_mm")
    _, _, _, length, diameter = _validate_implant(imp)
    r = diameter / 2.0
    n_ang, n_len, n_rad = _implant_surface_grid_counts(length, r, step)
    arc = 2.0 * np.pi * r / n_ang
    a_len = length / (n_len - 1)
    a_rad = r / (n_rad - 1)
    side = 0.5 * math.hypot(a_len, arc)
    cap = 0.5 * math.hypot(a_rad, arc)
    return float(max(side, cap))


def mask_discretization_bound_mm(spacing: tuple[float, float, float]) -> float:
    """Cận rời rạc hóa (mm) trừ khỏi khoảng cách EDT-nội-suy để được cận dưới bảo thủ.

    ``K = ||spacing|| = 2 * (1/2 * ||spacing||)`` gồm hai nửa-đường-chéo-voxel ``rho``:
    1. Biên mask: mỗi voxel mask là ô hộp bán kính ngoại tiếp ``rho`` quanh tâm, nên khoảng cách
       tới hợp các ô ``>= d_tâm - rho`` (``d_tâm`` = khoảng cách tới tâm voxel gần nhất).
    2. Nội suy tam tuyến tính EDT: ``E`` (EDT tại tâm voxel) là 1-Lipschitz nên
       ``P(p) = sum w_i E(v_i) <= d_tâm(p) + sum w_i |p - v_i|`` và
       ``sum w_i |p - v_i| <= sqrt(sum w_i |p - v_i|^2) = sqrt(sum_a t_a (1 - t_a) s_a^2) <= rho``
       (Jensen; ``t_a(1 - t_a) <= 1/4``). Vậy ``d_tâm(p) >= P(p) - rho``.
    """
    sx, sy, sz = _validate_spacing_vec3(spacing, "spacing")
    diag = math.sqrt(sx * sx + sy * sy + sz * sz)
    if not math.isfinite(diag):
        raise GeometryError("spacing: đường chéo voxel không hữu hạn")
    return float(diag)


def conservative_clearance_bound_mm(
    imp: Implant,
    spacing: tuple[float, float, float],
    step_mm: float = _DEFAULT_SURFACE_STEP_MM,
) -> float:
    """Tổng cận trừ khỏi ``min(EDT nội suy)`` trên mẫu bề mặt: rời rạc hóa mask + lấy mẫu implant.

    ``value = min(D_P(mẫu)) - K - s_c <= khoảng cách thật tới hợp ô voxel của mask`` (xem
    ``mask_discretization_bound_mm`` và ``implant_surface_sampling_bound_mm``). Một nguồn sự thật
    dùng chung cho ``clearance_to_structure`` và ``ivn.geom.batch.BatchClearanceEvaluator``.
    """
    return float(
        mask_discretization_bound_mm(spacing) + implant_surface_sampling_bound_mm(imp, step_mm)
    )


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
    sx, sy, sz = _validate_spacing_vec3(spacing, "spacing")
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
        dj2 = dj * dj
        di2 = di * di
        if min_sq.size <= _SLICE_EDT_VEC_MAX_VOXELS:
            dk = (kk - float(k_idx)) * sz
            # Cộng theo thứ tự (k + j) + i giống vòng lặp C của SciPy distance_transform_edt.
            sq = (dk * dk + dj2[None, :, :]) + di2[None, :, :]
            np.minimum(min_sq, sq, out=min_sq)
        else:
            for k_rel in range(qk_end - q_k0):
                dk_val = (float(q_k0 + k_rel) - float(k_idx)) * sz
                sq2d = (dk_val * dk_val + dj2) + di2
                np.minimum(min_sq[k_rel], sq2d, out=min_sq[k_rel])

    np.sqrt(min_sq, out=min_sq)
    return min_sq


def _build_certified_edt_evaluator(
    struct_mask: np.ndarray,
    ijk: np.ndarray,
    spacing: tuple[float, float, float],
    q_k0: int,
    q_k1: int,
    q_j0: int,
    q_j1: int,
    q_i0: int,
    q_i1: int,
) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Tính ``map_coordinates(EDT(~struct_mask), ijk, order=1)`` chính xác và trả kèm hàm truy vấn EDT đã chứng nhận.

    Chứng minh chính xác toán học cho ``min(d)`` và ``argmin(d)`` (sai số = 0, ``<= 1e-9``):
    1. **Đẳng cự với affine xiên trực chuẩn & spacing dị hướng:** ``validate_voxel_affine`` đảm bảo
       ``A[:3, :3] = R @ diag(sx, sy, sz)`` với ``R^T R = I`` và ``sx, sy, sz > 0``. Do ``R`` trực
       giao, ``||A[:3, :3](u - v)||_2 = ||diag(sx, sy, sz)(u - v)||_2``, nên EDT trên lưới voxel
       với ``sampling=(sz, sy, sx)`` bằng chính xác khoảng cách Euclid trong ``CBCT_LPS`` mm.
    2. **Tính đơn điệu của EDT cắt:** Với hộp cắt ``C = [k0, k1) x [j0, j1) x [i0, i1)`` chứa ít
       nhất một voxel cấu trúc (``S_C = S ∩ C != ∅``), vì ``S_C ⊆ S`` nên ``E_full(v) <= E_C(v)``
       tại mọi ``v ∈ C``. Nội suy tam tuyến tính là tổ hợp lồi của 8 đỉnh ô đơn vị ``cell(p) ⊆ Q``,
       suy ra ``D_full(p) <= D_C(p)`` với mọi điểm ``p`` và ``d_full_min <= d_C_min``.
    3. **Cận dưới tường cắt (gồm cả biên FOV):** Mọi đỉnh ``v ∈ Q = [q_k0..q_k1] x [q_j0..q_j1] x
       [q_i0..q_i1]`` cách mọi voxel ngoài hộp ``s ∈ V \\ C`` ít nhất ``g = _min_wall_gap(C)``:
       mặt thấp ``a0 > 0`` có ``s_a <= a0 - 1`` nên ``(v_a - s_a) s_a >= (q_a0 - a0 + 1) s_a``;
       mặt cao ``a1 < n_a`` có ``s_a >= a1`` nên ``(s_a - v_a) s_a >= (a1 - q_a1) s_a``;
       mặt chạm biên FOV (``a0 == 0`` hoặc ``a1 == n_a``) không có voxel ngoài ``V \\ C`` nên
       không tạo cận (tương đương ``+inf``; nếu cả 6 mặt chạm biên thì ``C = V``, ``g = +inf``).
       Vậy mọi ``v ∈ Q`` thỏa ``E_full(v) < g`` chắc chắn có voxel gần nhất trong ``S_C``, suy ra
       ``E_C(v) == E_full(v)`` trùng từng bit.
    4. **Chứng nhận 1-Lipschitz theo đường chéo ô (``cell_diag``):** ``E_full`` là hàm 1-Lipschitz
       nên mọi đỉnh ``v ∈ cell(p)`` thỏa ``E_full(v) <= D_full(p) + cell_diag`` với
       ``cell_diag = sqrt(sx^2 + sy^2 + sz^2)``. Khi ``g > d_C_min + cell_diag + 1e-9``, mọi điểm
       đạt cực tiểu ``p*`` của ``D_full`` thỏa ``E_full(v) <= d_full_min + cell_diag <= d_C_min +
       cell_diag < g`` trên cả 8 đỉnh ``cell(p*)``, nên ``D_C(p*) == D_full(p*)``. Ngược lại mọi
       điểm ``D_full(p) > d_full_min`` có ``D_C(p) >= D_full(p) > d_full_min = d_C_min``. Suy ra
       ``min(D_C) == min(D_full)`` và tập ``argmin`` trùng khớp tuyệt đối.
    5. **Hội tụ 1 bước & Tầng 2 tách lát chính xác:** Khi hộp ban đầu (đệm ``_EDT_INITIAL_MARGIN_MM``)
       không đạt ``g > r_req``, ta có ``r_req >= g_1 > _EDT_INITIAL_MARGIN_MM``, nên hộp mở rộng
       ``C_2 = _cropped_box(r_req)`` thỏa ``C_2 ⊇ C_1`` (chứa ``S_C1 != ∅``, ``d_2_min <= d_C_min``)
       và ``g_2 >= r_req + min(sx, sy, sz) > r_req >= d_2_min + cell_diag + 1e-9`` — đảm bảo chứng
       nhận chính xác sau đúng 1 lần mở rộng. Nếu ``C_2`` vượt ``_MAX_EDT_VOXELS`` hoặc ``S_C1 = ∅``,
       Tầng 2 dùng đồng nhất thức tách biến chính xác ``E_full(k,j,i)^2 = min_{k'} [((k-k')sz)^2 +
       EDT_2D(slice k')(j,i)^2]`` trực tiếp trên ``Q`` (chỉ cấp phát lát 2D, ~4–6 MiB trên 600³).
    """
    sx, sy, sz = _validate_spacing_vec3(spacing, "spacing")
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

    def _make_crop_eval(
        dist_arr: np.ndarray, k0: int, j0: int, i0: int
    ) -> Callable[[np.ndarray], np.ndarray]:
        def _eval(pts_ijk: np.ndarray) -> np.ndarray:
            coords = np.vstack((pts_ijk[:, 2] - k0, pts_ijk[:, 1] - j0, pts_ijk[:, 0] - i0))
            return ndimage.map_coordinates(dist_arr, coords, order=1)

        return _eval

    # Tầng 1: thử hộp cắt khít ban đầu quanh implant.
    k0, k1, j0, j1, i0, i1 = _cropped_box(_EDT_INITIAL_MARGIN_MM)
    crop_voxels = (k1 - k0) * (j1 - j0) * (i1 - i0)
    if crop_voxels <= _MAX_EDT_VOXELS and struct_mask[k0:k1, j0:j1, i0:i1].any():
        dist_sub = _edt_3d_low_mem(struct_mask[k0:k1, j0:j1, i0:i1], spacing)
        eval1 = _make_crop_eval(dist_sub, k0, j0, i0)
        d = eval1(ijk)
        r_req = float(d.min()) + cell_diag + 1e-9
        if _min_wall_gap(k0, k1, j0, j1, i0, i1) > r_req:
            return d, eval1
        del dist_sub, eval1

        # Điều kiện tường chưa đủ (bẫy góc vs mặt hoặc cấu trúc xa hơn đệm ban đầu):
        # mở rộng đúng 1 lần theo bán kính chứng nhận r_req (đảm bảo hội tụ tuyệt đối).
        k0_2, k1_2, j0_2, j1_2, i0_2, i1_2 = _cropped_box(r_req)
        if (k1_2 - k0_2) * (j1_2 - j0_2) * (i1_2 - i0_2) <= _MAX_EDT_VOXELS:
            del d
            dist_sub2 = _edt_3d_low_mem(struct_mask[k0_2:k1_2, j0_2:j1_2, i0_2:i1_2], spacing)
            eval2 = _make_crop_eval(dist_sub2, k0_2, j0_2, i0_2)
            return eval2(ijk), eval2
        del d

    # Tầng 2: cấu trúc nằm ngoài đệm ban đầu hoặc hộp mở rộng quá lớn -> EDT tách lát 2D chính xác.
    dist_q = _slice_separable_edt_on_bbox(
        struct_mask, q_k0, q_k1, q_j0, q_j1, q_i0, q_i1, spacing
    )
    eval_q = _make_crop_eval(dist_q, q_k0, q_j0, q_i0)
    return eval_q(ijk), eval_q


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
    """Tính ``map_coordinates(EDT(~struct_mask), ijk, order=1)`` chính xác không cấp phát toàn volume."""
    d, _ = _build_certified_edt_evaluator(
        struct_mask, ijk, spacing, q_k0, q_k1, q_j0, q_j1, q_i0, q_i1
    )
    return d


@dataclass(frozen=True)
class CanalContinuity:
    """Equally spaced stations on the original mask, before centreline interpolation.

    Each station records -1 (right), +1 (left) or 0 (absent). The site index
    may be fractional. The caller supplies both physical limits from config.
    """

    sides: tuple[int, ...]
    step_mm: float
    site_index: float
    site_side: int
    window_mm: float
    max_gap_mm: float

    def require_continuous(self) -> float:
        step = _validate_positive_float(self.step_mm, "step_mm")
        site = _validate_non_negative_float(self.site_index, "site_index")
        window = _validate_non_negative_float(self.window_mm, "window_mm")
        limit = _validate_non_negative_float(self.max_gap_mm, "max_gap_mm")
        if not isinstance(self.sides, tuple) or any(
            type(s) not in _EXACT_INT_TYPES or int(s) not in (-1, 0, 1)  # type: ignore[arg-type]
            for s in (self.site_side, *self.sides)
        ) or int(self.site_side) == 0:
            raise GeometryError("canal_side: expected -1 or +1, 0 only for absent samples")
        stations = np.flatnonzero(np.asarray(self.sides) == self.site_side)
        if len(stations) < 2 or not stations[0] <= site <= stations[-1]:
            raise GeometryError("canal_terminal: missing side or site outside its measured extent")
        longest = 0.0
        for a, b in zip(stations, stations[1:]):
            if b == a + 1:
                continue
            # Intersect the window with the full missing interval, including
            # half a sample at each end. Never clip the measured run length.
            if (a + 0.5 - site) * step <= window and (site - b + 0.5) * step <= window:
                longest = max(longest, float(b - a - 1) * step)
        # Allow one rounding unit for the product (e.g. 3 * 0.1 vs 0.3).
        if longest > limit and (limit == 0 or longest - limit > math.ulp(limit)):
            raise GeometryError(f"canal_gap: {longest} mm exceeds {limit} mm")
        return longest


def _check_canal(canal: CanalContinuity | None) -> float | None:
    if canal is None:
        return None
    if not isinstance(canal, CanalContinuity):
        raise GeometryError("canal_continuity requires CanalContinuity")
    return canal.require_continuous()


def clearance_to_structure(
    imp: Implant,
    structure: LabelMap | np.ndarray,
    vol: Volume,
    *,
    error_budget_mm: float,
    structure_name: str,
    mask_affine: np.ndarray | None = None,
    inward_p95_mm: float = 0.0,
    canal_continuity: CanalContinuity | None = None,
    surface_step_mm: float = _DEFAULT_SURFACE_STEP_MM,
    covariant: bool = False,
    exact_axis_lps: tuple[float, float, float] | None = None,
    exact_length_mm: float | None = None,
) -> dict:
    """Khoảng cách nhỏ nhất từ bề mặt implant tới bề mặt cấu trúc (mm, ``CBCT_LPS``).

    ``structure`` phải là ``LabelMap`` (hoặc ``ndarray`` bool kèm ``mask_affine``) trên cùng
    lưới (shape + affine) với ``vol``. Lệch affine, thiếu affine (``ndarray`` trần), hoặc lệch
    shape sẽ raise ``GeometryError`` (fail closed). ``error_budget_mm`` là tham số bắt buộc.

    Inward p95 là phần trừ bổ sung do caller hiệu chuẩn theo model và cấu trúc.
    Không thay cận rời rạc K7, không phải bảo đảm sai số cực đại.

    Chứng minh chính xác khi cắt ROI (trùng khớp bản EDT toàn volume ``<= 1e-9``, không bao giờ
    cấp phát mảng float toàn volume):
    - **Affine xiên & spacing dị hướng:** Vì ``vol.affine[:3, :3] = R @ diag(sx, sy, sz)`` trực
      chuẩn thuận tay phải (``R^T R = I``), khoảng cách Euclid trong ``CBCT_LPS`` mm bằng đúng
      khoảng cách có trọng số ``(sz, sy, sx)`` trên lưới voxel.
    - **Chứng nhận hộp cắt + lề tường:** Gọi ``Q = [q_k0..q_k1] x [q_j0..q_j1] x [q_i0..q_i1]``
      là hộp chỉ số nguyên bao trọn 8 đỉnh nội suy tam tuyến tính của mọi điểm bề mặt implant,
      ``C = [k0, k1) x [j0, j1) x [i0, i1)`` là hộp cắt chứa ít nhất một voxel cấu trúc
      (``S_C = S ∩ C != ∅``), và ``g = min_wall_gap(C)`` là khoảng cách vật lý nhỏ nhất từ ``Q``
      tới mọi voxel ngoài ``C`` thuộc volume ``V \\ C`` (mặt chạm biên FOV ``a0 == 0`` hoặc
      ``a1 == n_a`` không có voxel ngoài nên đóng góp ``+inf``). Vì ``S_C ⊆ S``, ta có
      ``E_full <= E_C`` và ``D_full <= D_C`` trên ``Q``. Do ``E_full`` là 1-Lipschitz với đường
      chéo ô ``cell_diag = sqrt(sx^2 + sy^2 + sz^2)``, mọi đỉnh ``v`` của ô chứa điểm cực tiểu
      ``p*`` của ``D_full`` đều thỏa ``E_full(v) <= d_full_min + cell_diag <= d_C_min + cell_diag``.
      Do đó khi ``g > d_C_min + cell_diag + 1e-9``, không có voxel nào ngoài ``C`` có thể là điểm
      gần nhất của bất kỳ đỉnh nào quanh ``p*`` — suy ra ``E_C == E_full`` trên cả 8 đỉnh của
      ``cell(p*)``, nên ``min(D_C) == min(D_full)`` và ``argmin(D_C) == argmin(D_full)`` tuyệt đối.
    - **Mở rộng 1 bước & Tầng 2 tách lát:** Nếu đệm ban đầu không đạt ``g > r_req``, mở rộng một
      lần theo ``r_req = d_C_min + cell_diag + 1e-9`` luôn cho ``C_2 ⊇ C_1`` và
      ``g_2 >= r_req + min(sx, sy, sz) > d_2_min + cell_diag + 1e-9``. Khi hộp vượt
      ``_MAX_EDT_VOXELS`` hoặc cấu trúc ở xa ngoài đệm ban đầu (gồm cấu trúc sát biên FOV đối
      diện), Tầng 2 tính ``E_full(k,j,i)^2 = min_{k'} [((k-k')sz)^2 + EDT_2D(slice k')(j,i)^2]``
      chính xác trên ``Q`` với bộ đệm chỉ 2D (~4–6 MiB ngay cả trên CBCT 600³).
    """
    aff, sp = _validate_volume_grid(vol, "vol")
    _validate_implant(imp)
    budget = _validate_non_negative_float(error_budget_mm, "error_budget_mm")
    inward = _validate_non_negative_float(inward_p95_mm, "inward_p95_mm")
    step = _validate_positive_float(surface_step_mm, "surface_step_mm")
    if not isinstance(structure_name, str) or not structure_name.strip():
        raise GeometryError("structure_name: phải là chuỗi không rỗng")
    struct_mask = _unpack_mask(
        structure, vol, structure_name, mask_affine=mask_affine, require_bool=True
    )
    if not bool(struct_mask.any()):
        raise GeometryError(f"{structure_name}: mask rỗng — không thể đo, không được báo 'an toàn'")

    gap = _check_canal(canal_continuity)
    nk, nj, ni = vol.data.shape
    shape = np.array([ni, nj, nk], dtype=np.float64)
    shape_max = shape - 1.0
    if covariant:
        (
            e_vox,
            a_vox,
            diff_vox,
            ax_vox,
            eff_len,
            r,
            n_ang,
            n_len,
            n_rad,
            u_vox,
            w_vox,
            r_vox,
            vol_origin,
        ) = _covariant_cylinder_frame(
            imp,
            aff,
            sp,
            step,
            exact_axis_lps=exact_axis_lps,
            exact_length_mm=exact_length_mm,
        )
        sp_arr = np.asarray(sp, dtype=np.float64)
        ang = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
        ring_vox = np.cos(ang)[:, None] * u_vox + np.sin(ang)[:, None] * w_vox
        ts = np.linspace(0.0, 1.0, n_len)
        side_vox = (e_vox + ts[:, None, None] * diff_vox) + r * ring_vox[None]
        radii = np.linspace(0.0, r, n_rad)
        disk_vox = radii[:, None, None] * ring_vox[None]
        caps_vox = np.concatenate([(a_vox + disk_vox).reshape(-1, 3), (e_vox + disk_vox).reshape(-1, 3)])
        pts_vox = np.concatenate([side_vox.reshape(-1, 3), caps_vox], axis=0)
        ijk = pts_vox / sp_arr
        _assert_covariant_cylinder_in_fov(e_vox, a_vox, ax_vox, r, sp, shape_max, ijk)
        ijk = np.clip(ijk, 0.0, shape_max)
        q_bounds = _covariant_cylinder_q_bounds(
            e_vox, a_vox, ax_vox, r, sp, (nk, nj, ni), ijk
        )
        q_k0, q_k1, q_j0, q_j1, q_i0, q_i1 = q_bounds
        d_coarse, eval_edt = _build_certified_edt_evaluator(
            struct_mask, ijk, sp, q_k0, q_k1, q_j0, q_j1, q_i0, q_i1
        )
        idx_coarse = int(np.argmin(d_coarse))
        d_coarse_min = float(d_coarse[idx_coarse])
        blend_w = _azimuth_refinement_weight(ax_vox)
        bound_cov = conservative_clearance_bound_mm(imp, sp, step)
        if blend_w > 0.0:
            d_cont, best_vox = _refine_cylinder_rings_min_edt(
                eval_edt,
                e_vox,
                a_vox,
                diff_vox,
                r,
                n_ang,
                n_len,
                n_rad,
                u_vox,
                w_vox,
                ijk,
                d_coarse,
                sp,
                shape_max,
            )
            del eval_edt
            if blend_w >= 1.0:
                d_min = d_cont
                closest_vox = best_vox
            else:
                d_min = (1.0 - blend_w) * d_coarse_min + blend_w * d_cont
                closest_vox = (1.0 - blend_w) * pts_vox[idx_coarse] + blend_w * best_vox
        else:
            del eval_edt
            d_min = d_coarse_min
            closest_vox = pts_vox[idx_coarse]
        closest_pt = (closest_vox @ r_vox.T) + vol_origin
        if d_coarse_min > bound_cov + 1e-6:
            surface_hit = False
        else:
            surface_hit = _cylinder_intersects_mask_voxels(
                struct_mask, e_vox, ax_vox, eff_len, r, sp, u_vox, w_vox, q_bounds
            )
    else:
        pts = implant_surface_points(imp, step_mm=step)
        ijk = _lps_to_index_affine(aff, pts)
        if (
            not np.all(np.isfinite(ijk))
            or np.any(ijk < -_FOV_INDEX_TOL)
            or np.any(ijk > shape_max + _FOV_INDEX_TOL)
        ):
            raise GeometryError("Implant nằm (một phần) ngoài FOV — không đo")
        ijk = np.clip(ijk, 0.0, shape_max)
        q_k0 = max(0, int(np.floor(ijk[:, 2].min())))
        q_k1 = min(nk - 1, int(np.ceil(ijk[:, 2].max())))
        q_j0 = max(0, int(np.floor(ijk[:, 1].min())))
        q_j1 = min(nj - 1, int(np.ceil(ijk[:, 1].max())))
        q_i0 = max(0, int(np.floor(ijk[:, 0].min())))
        q_i1 = min(ni - 1, int(np.ceil(ijk[:, 0].max())))
        d = _edt_distances_at_points(
            struct_mask, ijk, sp, q_k0, q_k1, q_j0, q_j1, q_i0, q_i1
        )
        d_min = float(d.min())
        surface_hit = _sample_mask_order0_hit(struct_mask, ijk)
        closest_pt = pts[int(np.argmin(d))]

    interior_hit = _structure_inside_implant(imp, struct_mask, vol, aff=aff)
    collision = bool(surface_hit or interior_hit)
    half_voxel = 0.5 * max(sp)  # đại lượng báo cáo (không đổi); phần trừ thật là cận bảo thủ
    bound = conservative_clearance_bound_mm(imp, sp, step)
    measured = 0.0 if collision else max(0.0, float(d_min - bound))
    return {
        "type": f"clearance_{structure_name}",
        "definition": (
            "conservative lower bound of min distance implant envelope surface -> structure mask "
            "(EDT minus ||spacing|| minus surface-sampling bound, LPS mm)"
        ),
        "value_mm": round(measured, 3),
        "collision": collision,
        "interior_overlap": bool(interior_hit),
        "contact_within_discretization": (not collision) and measured < half_voxel,
        "error_budget_mm": budget,
        "value_after_budget_mm": (measured - budget - inward if inward else round(measured - budget, 3)),
        **({"inward_p95_mm": inward} if inward else {}),
        **({"canal_gap_mm": gap} if gap is not None else {}),
        "discretization_mm": round(half_voxel, 3),
        "closest_implant_point_lps": [round(float(x), 3) for x in closest_pt],
    }


def clearance_to_adjacent_roots(
    imp: Implant,
    roots: LabelMap,
    vol: Volume,
    *,
    error_budget_mm: float,
    inward_p95_mm: float = 0.0,
) -> dict:
    """Khoảng cách nhỏ nhất từ bề mặt trụ implant tới chân răng kế cận (mm, CBCT_LPS).

    Ủy quyền trực tiếp cho ``clearance_to_structure`` (một nguồn sự thật duy nhất,
    EDT cắt ROI `< 100 MiB` trên CBCT 600³). ``roots`` phải là ``LabelMap`` khớp lưới
    ``vol``; ``error_budget_mm`` là tham số bắt buộc không âm (không có ngưỡng lâm sàng
    mặc định).
    """
    if not isinstance(vol, Volume):
        raise GeometryError(f"vol: cần Volume, nhận {type(vol).__name__}")
    _validate_implant(imp)
    budget = _validate_non_negative_float(error_budget_mm, "error_budget_mm")
    return clearance_to_structure(
        imp,
        roots,
        vol,
        error_budget_mm=budget,
        structure_name="adjacent_roots",
        inward_p95_mm=inward_p95_mm,
    )


def _structure_inside_implant(
    imp: Implant,
    structure: np.ndarray,
    vol: Volume,
    *,
    aff: np.ndarray | None = None,
) -> bool:
    """Có voxel cấu trúc nào nằm TRONG khối trụ implant không (bắt ca cấu trúc nhỏ nằm gọn trong thân,
    mà lấy mẫu bề mặt bỏ sót)."""
    hit = _contains_structure_voxel(imp, structure, vol, aff=aff)
    if not hit and isinstance(structure, _TruncatedSinusMask):
        raise GeometryError("truncated_sinus: không xác định khoảng hở khi mask chạm biên FOV")
    return hit


def _contains_structure_voxel(
    imp: Implant,
    structure: np.ndarray,
    vol: Volume,
    *,
    aff: np.ndarray | None = None,
) -> bool:
    valid_aff = validate_voxel_affine(vol.affine, name="vol.affine") if aff is None else aff
    e, a, r = np.array(imp.entry_lps), np.array(imp.apex_lps), imp.diameter_mm / 2
    corners = np.array([[x, y, z] for x in (min(e[0], a[0]) - r, max(e[0], a[0]) + r)
                        for y in (min(e[1], a[1]) - r, max(e[1], a[1]) + r)
                        for z in (min(e[2], a[2]) - r, max(e[2], a[2]) + r)])
    ijk = _lps_to_index_affine(valid_aff, corners)
    lo = np.clip(np.floor(ijk.min(0)).astype(int) - 1, 0, None)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 2, np.array(structure.shape)[::-1])
    sub = structure[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    kk, jj, ii = np.nonzero(sub)
    if kk.size == 0:
        return False
    pts = _index_to_lps_affine(valid_aff, np.c_[ii + lo[0], jj + lo[1], kk + lo[2]])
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
    Fail closed: khi điểm trục tại một độ sâu nằm ngoài xương (trong FOV), trả ``width_mm=None`` và
    ``axis_in_bone=False`` (không bao giờ trả 0.0); khi điểm trục nằm ngoài FOV hoặc đường đo
    trong xương chạm biên ``±max_half_mm`` hay biên FOV thì raise ``GeometryError``.
    """
    aff, _ = _validate_volume_grid(vol, "vol")
    bone_mask = _unpack_mask(bone, vol, "bone", mask_affine=mask_affine, require_bool=True)
    entry, _apex, axis, _length, _diameter = _validate_implant(imp)
    step = _validate_positive_float(step_mm, "step_mm")
    max_half = _validate_positive_float(max_half_mm, "max_half_mm")
    ratio = max_half / step
    if not math.isfinite(ratio):
        raise GeometryError("max_half_mm / step_mm không hữu hạn")
    try:
        n_half = int(math.floor(ratio + 1e-9))
    except OverflowError as exc:
        raise GeometryError("max_half_mm / step_mm tràn giới hạn số nguyên") from exc
    if n_half < 1:
        raise GeometryError(f"max_half_mm ({max_half}) phải >= step_mm ({step})")
    if n_half > _MAX_GEOM_SEQ_ITEMS:
        raise GeometryError("max_half_mm / step_mm vượt quá giới hạn điểm lấy mẫu an toàn")

    bl_raw = _validate_vec3(bl_dir_lps, "bl_dir_lps")
    bl = bl_raw - float(np.dot(bl_raw, axis)) * axis   # chiếu về mặt phẳng trực giao trục
    norm_bl = float(np.linalg.norm(bl))
    if not np.isfinite(norm_bl) or norm_bl <= 1e-9:
        raise GeometryError("bl_dir_lps không hợp lệ hoặc song song trục implant")
    bl /= norm_bl

    raw_depths = _materialize_geom_list(depths_mm, "depths_mm")
    dep_values: list[float] = []
    for dep in raw_depths:
        dep_values.append(_validate_finite_float(dep, "depths_mm"))

    nk, nj, ni = bone_mask.shape
    max_idx = np.array([ni - 1, nj - 1, nk - 1], dtype=np.float64)
    ts = np.arange(-n_half, n_half + 1, dtype=np.float64) * step
    mid = n_half
    out: list[dict] = []
    for dep_f in dep_values:
        c = entry + dep_f * axis
        c_ijk = _lps_to_index_affine(aff, c[None, :])[0]
        if (
            not np.all(np.isfinite(c_ijk))
            or np.any(c_ijk < -_FOV_INDEX_EPS)
            or np.any(c_ijk > max_idx + _FOV_INDEX_EPS)
        ):
            raise GeometryError(f"Điểm trục tại độ sâu {dep_f} mm nằm ngoài FOV")
        pts = c + ts[:, None] * bl
        ijk = _lps_to_index_affine(aff, pts)
        kc, jc, ic = ijk[:, 2], ijk[:, 1], ijk[:, 0]
        inb = (
            (kc >= -_FOV_INDEX_EPS)
            & (kc <= float(nk - 1) + _FOV_INDEX_EPS)
            & (jc >= -_FOV_INDEX_EPS)
            & (jc <= float(nj - 1) + _FOV_INDEX_EPS)
            & (ic >= -_FOV_INDEX_EPS)
            & (ic <= float(ni - 1) + _FOV_INDEX_EPS)
        )
        vals = _sample_mask_order0_cropped(bone_mask, kc, jc, ic, inb)
        if not vals[mid]:
            out.append({"depth_mm": dep_f, "width_mm": None, "axis_in_bone": False})
            continue
        lo = mid
        while lo > 0 and vals[lo - 1]:
            lo -= 1
        hi = mid
        while hi < len(vals) - 1 and vals[hi + 1]:
            hi += 1
        if lo == 0 or hi == len(vals) - 1 or not bool(inb[lo - 1]) or not bool(inb[hi + 1]):
            raise GeometryError("Đường đo chạm biên — tăng max_half_mm hoặc kiểm tra mask")
        out.append({"depth_mm": dep_f, "width_mm": round((hi - lo + 1) * step, 3), "axis_in_bone": True})
    return out


def bone_wall_profile(
    bone: LabelMap,
    vol: Volume,
    imp: Implant,
    bl_dir_lps,
    depths_mm,
    *,
    step_mm: float = 0.05,
    max_half_mm: float = 15.0,
) -> list[dict]:
    """Độ dày xương và thành xương còn lại theo hướng ngoài (+bl) và trong (-bl) tại từng độ sâu.

    ``bone`` phải là ``LabelMap`` không rỗng trùng lưới (shape + affine) với ``vol``.
    Không có ngưỡng thành xương tối thiểu mặc định. Không bao giờ chặn giá trị thành
    xương về 0: ``buccal_wall_mm`` / ``lingual_wall_mm`` âm biểu thị implant nhô khỏi
    vỏ xương (``protrusion=True``). Fail closed: điểm trục nằm ngoài xương trả ``None``
    cho toàn bộ trường số đo và ``protrusion``; điểm trục ngoài FOV, mask rỗng, tia chạm
    biên ``±max_half_mm`` hoặc biên FOV trong xương → ``GeometryError``.
    """
    aff, _ = _validate_volume_grid(vol, "vol")
    bone_mask = _unpack_mask(bone, vol, "bone", require_bool=True)
    if not bool(bone_mask.any()):
        raise GeometryError("bone: mask rỗng — không thể đo thành xương")

    entry, _apex, axis, _length, diameter = _validate_implant(imp)
    step = _validate_positive_float(step_mm, "step_mm")
    max_half = _validate_positive_float(max_half_mm, "max_half_mm")
    ratio = max_half / step
    if not math.isfinite(ratio):
        raise GeometryError("max_half_mm / step_mm không hữu hạn")
    try:
        n_half = int(math.floor(ratio + 1e-9))
    except OverflowError as exc:
        raise GeometryError("max_half_mm / step_mm tràn giới hạn số nguyên") from exc
    if n_half < 1:
        raise GeometryError(f"max_half_mm ({max_half}) phải >= step_mm ({step})")
    if n_half > _MAX_GEOM_SEQ_ITEMS:
        raise GeometryError("max_half_mm / step_mm vượt quá giới hạn điểm lấy mẫu an toàn")

    bl_raw = _validate_vec3(bl_dir_lps, "bl_dir_lps")
    bl = bl_raw - float(np.dot(bl_raw, axis)) * axis
    norm_bl = float(np.linalg.norm(bl))
    if not math.isfinite(norm_bl) or norm_bl <= 1e-9:
        raise GeometryError("bl_dir_lps không hợp lệ hoặc song song trục implant")
    bl /= norm_bl

    raw_depths = _materialize_geom_list(depths_mm, "depths_mm")
    dep_values: list[float] = []
    for dep in raw_depths:
        dep_values.append(_validate_finite_float(dep, "depths_mm"))

    nk, nj, ni = bone_mask.shape
    max_idx = np.array([ni - 1, nj - 1, nk - 1], dtype=np.float64)
    ts = np.arange(-n_half, n_half + 1, dtype=np.float64) * step
    mid = n_half
    r = diameter / 2.0

    out: list[dict] = []
    for dep_f in dep_values:
        c = entry + dep_f * axis
        c_ijk = _lps_to_index_affine(aff, c[None, :])[0]
        if np.any(c_ijk < -_FOV_INDEX_EPS) or np.any(c_ijk > max_idx + _FOV_INDEX_EPS):
            raise GeometryError(f"Điểm trục tại độ sâu {dep_f} mm nằm ngoài FOV")

        pts = c + ts[:, None] * bl
        ijk = _lps_to_index_affine(aff, pts)
        kc, jc, ic = ijk[:, 2], ijk[:, 1], ijk[:, 0]
        inb = (
            (kc >= -_FOV_INDEX_EPS)
            & (kc <= float(nk - 1) + _FOV_INDEX_EPS)
            & (jc >= -_FOV_INDEX_EPS)
            & (jc <= float(nj - 1) + _FOV_INDEX_EPS)
            & (ic >= -_FOV_INDEX_EPS)
            & (ic <= float(ni - 1) + _FOV_INDEX_EPS)
        )
        vals = _sample_mask_order0_cropped(bone_mask, kc, jc, ic, inb)

        if not bool(vals[mid]):
            out.append(
                {
                    "depth_mm": dep_f,
                    "axis_in_bone": False,
                    "buccal_bone_mm": None,
                    "lingual_bone_mm": None,
                    "buccal_wall_mm": None,
                    "lingual_wall_mm": None,
                    "min_wall_mm": None,
                    "protrusion": None,
                }
            )
            continue

        lo = mid
        while lo > 0 and bool(vals[lo - 1]):
            lo -= 1
        hi = mid
        while hi < vals.size - 1 and bool(vals[hi + 1]):
            hi += 1
        if lo == 0 or hi == vals.size - 1 or not bool(inb[lo - 1]) or not bool(inb[hi + 1]):
            raise GeometryError("Đường đo thành xương chạm biên — tăng max_half_mm hoặc kiểm tra mask")

        buccal_bone = round((hi - mid + 0.5) * step, 3)
        lingual_bone = round((mid - lo + 0.5) * step, 3)
        buccal_wall = round(buccal_bone - r, 3) + 0.0
        lingual_wall = round(lingual_bone - r, 3) + 0.0
        min_wall = min(buccal_wall, lingual_wall)
        protrusion = bool(buccal_wall < 0.0 or lingual_wall < 0.0)
        out.append(
            {
                "depth_mm": dep_f,
                "axis_in_bone": True,
                "buccal_bone_mm": buccal_bone,
                "lingual_bone_mm": lingual_bone,
                "buccal_wall_mm": buccal_wall,
                "lingual_wall_mm": lingual_wall,
                "min_wall_mm": min_wall,
                "protrusion": protrusion,
            }
        )
    return out


@dataclass(frozen=True)
class _AxialBoneTraceResult:
    """Internal result returned by the shared axial bone-height ray-casting core."""

    height_mm: float
    height_after_budget_mm: float
    error_budget_mm: float
    discretization_mm: float
    crest_point_lps: tuple[float, float, float]
    end_point_lps: tuple[float, float, float]
    t_crest_mm: float
    t_end_mm: float
    t_bone_exit_mm: float
    t_struct_hit_mm: float
    struct_contact_t_mm: float


def _trace_axial_bone_height(
    bone_mask: np.ndarray,
    struct_mask: np.ndarray,
    vol: Volume,
    origin_lps: np.ndarray,
    axis_unit: np.ndarray,
    *,
    error_budget_mm: float,
    structure_name: str,
    step_mm: float = 0.05,
    walk_back_to_crest: bool,
    stop_at_struct_entry: bool,
) -> _AxialBoneTraceResult:
    """Single shared O(N) ray-casting core for axial bone height & maxillary sinus RBH.

    Both :func:`axial_height_to_structure` and
    :func:`ivn.sinus.residual_bone_height` delegate strictly to this function so
    that ray parameterization, trilinear/nearest sampling, and 0.5 iso-surface
    crossing refinement have a single source of truth.

    Conventions selected by the two boolean flags:
    - ``walk_back_to_crest=False`` (``axial_height_to_structure``): when
      ``origin_lps`` lies inside ``bone_mask``, start measurement at
      ``origin_lps`` (``t_crest = 0``).
    - ``walk_back_to_crest=True`` (``residual_bone_height``): when
      ``origin_lps`` lies inside ``bone_mask``, walk backward along
      ``-axis_unit`` to the alveolar crestal bone entry surface so full
      anatomical crest-to-floor RBH is measured.
    - ``stop_at_struct_entry=True`` (``axial_height_to_structure``): stop at
      ``t_end = min(t_bone_exit, t_struct_hit)`` where ``t_struct_hit`` searches
      ``struct_tri >= 0.5`` across the entire ``start_idx:next_bone_idx`` window
      (falling back to ``ts[first_struct_idx]`` only if ``struct_tri`` never
      reaches ``0.5`` anywhere in that window).
    - ``stop_at_struct_entry=False`` (``residual_bone_height``): require
      ``struct_mask`` to face the bony exit along ``+axis_unit`` (after
      ``end_bone_idx`` before any subsequent bone segment, or explicitly
      labeling ``end_bone_idx`` for a 1-voxel floor surface mask) and stop
      strictly at the bony cortical exit ``t_end = t_bone_exit``.

    Rounding policy (R1): returns unrounded floats for heights, margins,
    discretization uncertainty, and LPS coordinates; display rounding belongs
    strictly to UI/PDF formatting layers.
    """
    aff, sp = _validate_volume_grid(vol, "vol")
    if not isinstance(structure_name, str) or not structure_name.strip():
        raise GeometryError("structure_name: phải là chuỗi không rỗng")
    struct_name = structure_name.strip()
    if not isinstance(walk_back_to_crest, bool):
        raise GeometryError(
            f"walk_back_to_crest: phải là bool, nhận {type(walk_back_to_crest).__name__}"
        )
    if not isinstance(stop_at_struct_entry, bool):
        raise GeometryError(
            f"stop_at_struct_entry: phải là bool, nhận {type(stop_at_struct_entry).__name__}"
        )

    if (
        not isinstance(bone_mask, np.ndarray)
        or bone_mask.shape != vol.data.shape
        or bone_mask.dtype != np.dtype(bool)
    ):
        raise GeometryError("bone_mask: phải là mảng bool 3D khớp shape volume")
    if (
        not isinstance(struct_mask, np.ndarray)
        or struct_mask.shape != vol.data.shape
        or struct_mask.dtype != np.dtype(bool)
    ):
        raise GeometryError(f"{struct_name}: phải là mảng bool 3D khớp shape volume")
    if not bool(bone_mask.any()):
        raise GeometryError("bone: mask rỗng — không thể đo chiều cao xương")
    if not bool(struct_mask.any()):
        raise GeometryError(f"{struct_name}: mask rỗng — không thể đo chiều cao xương")

    origin = _validate_vec3(origin_lps, "origin_lps")
    axis_raw = _validate_vec3(axis_unit, "axis_unit")
    axis_norm = float(np.linalg.norm(axis_raw))
    if not math.isfinite(axis_norm) or abs(axis_norm - 1.0) > 1e-3:
        raise GeometryError(
            f"axis_unit phải là vector đơn vị (|norm - 1| <= 1e-3), nhận norm={axis_norm:.6g}"
        )
    axis = axis_raw / axis_norm

    budget = _validate_non_negative_float(error_budget_mm, "error_budget_mm")
    step = _validate_positive_float(step_mm, "step_mm")

    nk, nj, ni = vol.data.shape
    max_idx = np.array([ni - 1, nj - 1, nk - 1], dtype=np.float64)
    inv_aff = np.linalg.inv(aff)
    origin_ijk = inv_aff[:3, :3] @ origin + inv_aff[:3, 3]
    d_ijk = inv_aff[:3, :3] @ axis

    if np.any(origin_ijk < -_FOV_INDEX_EPS) or np.any(origin_ijk > max_idx + _FOV_INDEX_EPS):
        raise GeometryError("Điểm xuất phát nằm ngoài FOV — không đo chiều cao xương")

    # Giao điểm tia với hộp chỉ số FOV [0, ni-1] x [0, nj-1] x [0, nk-1].
    t_fov_min = -math.inf
    t_fov_max = math.inf
    for dim in range(3):
        origin_d = float(origin_ijk[dim])
        dir_d = float(d_ijk[dim])
        hi_d = float(max_idx[dim])
        if abs(dir_d) < 1e-12:
            if origin_d < -_FOV_INDEX_EPS or origin_d > hi_d + _FOV_INDEX_EPS:
                raise GeometryError("Điểm xuất phát nằm ngoài FOV — không đo chiều cao xương")
        else:
            t1 = (0.0 - origin_d) / dir_d
            t2 = (hi_d - origin_d) / dir_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_fov_min = max(t_fov_min, t1)
            t_fov_max = min(t_fov_max, t2)

    if not (math.isfinite(t_fov_min) and math.isfinite(t_fov_max)) or t_fov_max < t_fov_min - 1e-9:
        raise GeometryError("Tia qua điểm xuất phát không giao với FOV")
    if t_fov_max <= 1e-9:
        raise GeometryError("Tia từ điểm xuất phát không có đoạn dương trong FOV")

    # Lưới tham số tia neo chính xác tại t = 0.0 (chỉ số idx0); nửa tia tiến t >= 0
    # trùng khớp bit-for-bit giữa hai chế độ walk_back_to_crest=False/True.
    pos_ratio = max(0.0, t_fov_max) / step
    neg_ratio = max(0.0, -t_fov_min) / step if walk_back_to_crest else 0.0
    if not (math.isfinite(pos_ratio) and math.isfinite(neg_ratio)):
        raise GeometryError("step_mm quá nhỏ gây tràn số điểm lấy mẫu dọc tia")
    try:
        n_pos = int(math.floor(pos_ratio))
        n_neg = int(math.floor(neg_ratio)) if walk_back_to_crest else 0
    except OverflowError as exc:
        raise GeometryError("step_mm quá nhỏ gây tràn số điểm lấy mẫu dọc tia") from exc
    if n_pos + n_neg > _MAX_GEOM_SEQ_ITEMS:
        raise GeometryError(
            f"step_mm ({step}) quá nhỏ: số điểm lấy mẫu ({n_pos + n_neg + 1}) vượt giới hạn an toàn"
        )
    if walk_back_to_crest:
        ts = np.arange(-n_neg, n_pos + 1, dtype=np.float64) * step
        idx0 = n_neg
        if t_fov_min < ts[0] - 1e-9:
            ts = np.concatenate((np.array([t_fov_min], dtype=np.float64), ts))
            idx0 += 1
    else:
        ts = np.arange(0, n_pos + 1, dtype=np.float64) * step
        idx0 = 0
    if t_fov_max > ts[-1] + 1e-9:
        ts = np.concatenate((ts, np.array([t_fov_max], dtype=np.float64)))
    if ts.size < 2:
        raise GeometryError("Đoạn tia trong FOV quá ngắn để đo chiều cao xương")

    ijk_pts = origin_ijk[None, :] + ts[:, None] * d_ijk[None, :]
    bone_tri = _sample_mask_trilinear(bone_mask, ijk_pts)
    struct_tri = _sample_mask_trilinear(struct_mask, ijk_pts)
    struct_near = _sample_mask_nearest(struct_mask, ijk_pts)

    in_bone = bone_tri >= 0.5
    in_struct = (struct_tri >= 0.5) | struct_near

    if bool(in_bone[idx0]):
        if not walk_back_to_crest:
            if bool(in_struct[idx0]) or float(struct_tri[idx0]) > 0.0:
                raise GeometryError(
                    f"Điểm xuất phát nằm trong hoặc sát trực tiếp cấu trúc '{struct_name}' — không thể đo"
                )
            start_idx = idx0
            t_crest = 0.0
        else:
            start_idx = idx0
            while start_idx > 0 and bool(in_bone[start_idx - 1]):
                start_idx -= 1
            if start_idx == 0:
                raise GeometryError(
                    "Điểm vào mào xương chạm biên FOV — không thể đo đầy đủ chiều cao xương"
                )
            if (
                bool(in_struct[start_idx])
                or bool(in_struct[start_idx - 1])
                or float(struct_tri[start_idx]) > 0.0
                or float(struct_tri[start_idx - 1]) > 0.0
            ):
                raise GeometryError(
                    f"Điểm vào mào xương chạm cấu trúc '{struct_name}' — không thể đo"
                )
            v_before = float(bone_tri[start_idx - 1])
            v_enter = float(bone_tri[start_idx])
            frac_enter = (0.5 - v_before) / (v_enter - v_before) if v_enter > v_before else 0.5
            t_crest = float(ts[start_idx - 1] + frac_enter * (ts[start_idx] - ts[start_idx - 1]))
    else:
        if bool(in_struct[idx0]):
            raise GeometryError(
                f"Điểm xuất phát nằm bên trong cấu trúc '{struct_name}' — không thể đo"
            )
        ahead_bone = np.flatnonzero(in_bone[idx0 + 1 :])
        if ahead_bone.size == 0:
            raise GeometryError("Tia dọc trục không đi vào mask xương")
        start_idx = idx0 + 1 + int(ahead_bone[0])
        if bool(np.any(in_struct[idx0:start_idx])):
            raise GeometryError(
                f"Tia gặp cấu trúc '{struct_name}' trước khi đi vào xương — không thể đo"
            )
        if (
            bool(in_struct[start_idx])
            or bool(in_struct[start_idx - 1])
            or float(struct_tri[start_idx]) > 0.0
            or float(struct_tri[start_idx - 1]) > 0.0
        ):
            raise GeometryError(
                f"Điểm vào xương đã chạm cấu trúc '{struct_name}' — không đo được chiều cao dương"
            )
        v_before = float(bone_tri[start_idx - 1])
        v_enter = float(bone_tri[start_idx])
        frac_enter = (0.5 - v_before) / (v_enter - v_before) if v_enter > v_before else 0.5
        t_crest = float(ts[start_idx - 1] + frac_enter * (ts[start_idx] - ts[start_idx - 1]))

    after_start_nonbone = np.flatnonzero(~in_bone[start_idx:])
    if after_start_nonbone.size > 0:
        end_bone_idx = start_idx + int(after_start_nonbone[0]) - 1
    else:
        end_bone_idx = int(ts.size) - 1

    if end_bone_idx + 1 < ts.size:
        tail_bone = np.flatnonzero(in_bone[end_bone_idx + 1 :])
        next_bone_idx = (
            end_bone_idx + 1 + int(tail_bone[0]) if tail_bone.size > 0 else int(ts.size)
        )
    else:
        next_bone_idx = int(ts.size)

    if stop_at_struct_entry:
        struct_window = in_struct[start_idx:next_bone_idx]
        if not bool(struct_window.any()):
            raise GeometryError(
                f"Tia không gặp cấu trúc '{struct_name}' trước khi gặp đoạn xương kế tiếp hoặc biên FOV"
            )

        first_struct_idx = start_idx + int(np.argmax(struct_window))
        if first_struct_idx == start_idx:
            raise GeometryError(
                f"Điểm vào xương đã chạm cấu trúc '{struct_name}' — không đo được chiều cao dương"
            )

        if end_bone_idx + 1 < ts.size:
            v_exit = float(bone_tri[end_bone_idx])
            v_after = float(bone_tri[end_bone_idx + 1])
            frac_exit = (v_exit - 0.5) / (v_exit - v_after) if v_exit > v_after else 0.5
            t_bone_exit = float(
                ts[end_bone_idx] + frac_exit * (ts[end_bone_idx + 1] - ts[end_bone_idx])
            )
        else:
            t_bone_exit = float(ts[end_bone_idx])

        # Tìm điểm cắt mặt đẳng trị struct_tri >= 0.5 trên TOÀN cửa sổ
        # start_idx:next_bone_idx (tránh lỗi nhấp nháy struct_near tại góc voxel
        # kéo sớm t_struct_hit vào trong xương); chỉ fallback về ts[first_struct_idx]
        # khi struct_tri không bao giờ đạt 0.5 trong toàn cửa sổ.
        tri_hits = np.flatnonzero(struct_tri[start_idx:next_bone_idx] >= 0.5)
        if tri_hits.size > 0:
            tri_idx = start_idx + int(tri_hits[0])
            if tri_idx > 0 and float(struct_tri[tri_idx - 1]) < 0.5:
                v_prev = float(struct_tri[tri_idx - 1])
                v_curr = float(struct_tri[tri_idx])
                frac_hit = (0.5 - v_prev) / (v_curr - v_prev) if v_curr > v_prev else 0.5
                t_struct_hit = float(ts[tri_idx - 1] + frac_hit * (ts[tri_idx] - ts[tri_idx - 1]))
            else:
                t_struct_hit = float(ts[tri_idx])
        else:
            t_struct_hit = float(ts[first_struct_idx])

        struct_contact_t = float(ts[first_struct_idx])
        t_end = min(t_bone_exit, t_struct_hit)
    else:
        if end_bone_idx >= ts.size - 1:
            raise GeometryError(
                f"Đoạn xương chạm biên FOV mà chưa tới ranh giới '{struct_name}'"
            )

        v_exit = float(bone_tri[end_bone_idx])
        v_after = float(bone_tri[end_bone_idx + 1])
        frac_exit = (v_exit - 0.5) / (v_exit - v_after) if v_exit > v_after else 0.5
        t_bone_exit = float(
            ts[end_bone_idx] + frac_exit * (ts[end_bone_idx + 1] - ts[end_bone_idx])
        )

        post_struct = in_struct[end_bone_idx + 1 : next_bone_idx]
        if bool(post_struct.any()):
            struct_hit_idx = end_bone_idx + 1 + int(np.argmax(post_struct))
            struct_contact_t = float(ts[struct_hit_idx])
        else:
            # Cho phép mask bề mặt đáy xoang mỏng 1 voxel gắn nhãn lớp vỏ thoát xương
            # CHỈ KHI lớp cấu trúc nằm hẳn ở nửa thoát xương (đỉnh struct_tri ở nửa thoát,
            # mặt vào xương hoàn toàn không chạm struct_tri > 0 đã kiểm ở trên, chạm in_struct
            # trong vòng <= 1 voxel trước end_bone_idx, và struct_tri[end_bone_idx] > 0).
            exit_hits = np.flatnonzero(in_struct[start_idx + 1 : end_bone_idx + 1])
            seg_tri = struct_tri[start_idx : end_bone_idx + 1]
            peak_idx = start_idx + int(np.argmax(seg_tri))
            t_mid = 0.5 * (t_crest + t_bone_exit)
            if (
                exit_hits.size > 0
                and float(struct_tri[end_bone_idx]) > 0.0
                and float(ts[peak_idx]) >= t_mid - 1e-9
                and (
                    float(ts[end_bone_idx]) - float(ts[start_idx + 1 + int(exit_hits[-1])])
                    <= float(max(sp))
                )
            ):
                struct_contact_t = float(ts[start_idx + 1 + int(exit_hits[-1])])
            else:
                raise GeometryError(
                    f"Tia rời khỏi mask xương mà không gặp '{struct_name}' dọc hướng trục"
                )

        t_struct_hit = struct_contact_t
        t_end = t_bone_exit

    height_mm = float(t_end - t_crest)
    if not math.isfinite(height_mm) or height_mm <= 0.0:
        raise GeometryError(
            f"Chiều cao xương tới '{struct_name}' không dương ({height_mm}) — fail closed"
        )

    crest_pt = origin + t_crest * axis
    end_pt = origin + t_end * axis
    discretization_mm = float(0.5 * max(sp))
    height_after_budget_mm = float(height_mm - budget)

    return _AxialBoneTraceResult(
        height_mm=height_mm,
        height_after_budget_mm=height_after_budget_mm,
        error_budget_mm=budget,
        discretization_mm=discretization_mm,
        crest_point_lps=(
            float(crest_pt[0]) + 0.0,
            float(crest_pt[1]) + 0.0,
            float(crest_pt[2]) + 0.0,
        ),
        end_point_lps=(
            float(end_pt[0]) + 0.0,
            float(end_pt[1]) + 0.0,
            float(end_pt[2]) + 0.0,
        ),
        t_crest_mm=t_crest,
        t_end_mm=t_end,
        t_bone_exit_mm=t_bone_exit,
        t_struct_hit_mm=t_struct_hit,
        struct_contact_t_mm=struct_contact_t,
    )


def axial_height_to_structure(
    bone: LabelMap,
    structure: LabelMap,
    vol: Volume,
    imp: Implant,
    *,
    error_budget_mm: float,
    structure_name: str,
    step_mm: float = 0.05,
    inward_p95_mm: float = 0.0,
    canal_continuity: CanalContinuity | None = None,
) -> dict:
    """Chiều cao xương khả dụng dọc theo ``imp.axis`` từ ``imp.entry_lps`` tới ranh giới cấu trúc.

    Ủy quyền cho lõi bắn tia dùng chung :func:`_trace_axial_bone_height` với
    ``walk_back_to_crest=False`` và ``stop_at_struct_entry=True`` (lấy mẫu ``O(N)``,
    0 cấp phát mảng 3D toàn volume, độc lập với ``imp.length_mm``).

    Quy ước đo (cách đọc lâm sàng & khác biệt có chủ đích với ``ivn.sinus.residual_bone_height``):
    - **Điểm bắt đầu (``crest_point_lps``):**
      - Nếu ``imp.entry_lps`` nằm **bên trong** ``bone`` (vd. đặt platform dưới mào xương),
        đo chiều cao xương khả dụng tính **từ đúng ``imp.entry_lps`` tiến về chóp** (``t_crest = 0``),
        KHÔNG đi lùi về mào xương.
      - Nếu ``imp.entry_lps`` nằm phía thân răng/ngang mào (ngoài ``bone``), đo từ điểm vào
        mào xương đầu tiên gặp trên tia ``+imp.axis``.
    - **Điểm dừng (``structure_hit_lps``):** dừng tại ``min(t_bone_exit, t_struct_hit)`` —
      ranh giới nào gặp trước giữa mặt thoát đoạn xương liên tục và mặt đẳng trị ``0.5`` khi
      đi vào ``structure``. Nhờ đó:
      - Với cấu trúc nằm gọn trong khối xương đặc (vd. ống thần kinh hàm dưới trong ``bone_solid``
        ở ca R46), phép đo dừng đúng tại thành trên ống thần kinh.
      - Với xoang hàm trên có niêm mạc dày ở ca R16 (``structure`` là mask khí xoang rời ``bone``),
        phép đo dừng đúng tại mặt thoát vỏ xương đáy xoang (``t_bone_exit``), KHÔNG đo xuyên qua
        niêm mạc tới lòng khí.
    - **Vì sao số đo có thể khác ``ivn.sinus.residual_bone_height`` trên cùng một tia:**
      Trên tia xuất phát phía mào/ngoài xương với mask xương và mask xoang/khí rời nhau, hai hàm
      trả kết quả trùng khớp tới sai số số thực (``<= 1e-12 mm``). Hai hàm khác nhau có chủ đích
      trong hai tình huống:
      1. *Đặt platform dưới mào (trong xương):* ``residual_bone_height`` đi lùi về mào xương để
         báo toàn bộ chiều cao xương giải phẫu RBH (mào → đáy xoang), còn
         ``axial_height_to_structure`` chỉ báo phần xương còn lại phía chóp kể từ platform.
      2. *Mask bề mặt đáy xoang mỏng 1 voxel chồng lên vỏ xương thoát (``floor_bone_side``):*
         ``axial_height_to_structure`` dừng khi vừa chạm mặt vào của lớp mask 1 voxel đó
         (ngắn hơn tối đa 1 voxel), còn ``residual_bone_height`` đo trọn bề dày xương tới mặt
         ngoài vỏ đáy xoang ``t_bone_exit``.

    Chính sách làm tròn (R1): trả ``float`` KHÔNG làm tròn cho ``height_mm``,
    ``height_after_budget_mm``, ``discretization_mm`` và tọa độ LPS; việc làm tròn chỉ thực
    hiện ở tầng hiển thị UI/PDF. Fail closed bằng ``GeometryError`` khi đầu vào không hợp lệ,
    lệch affine/shape, mask rỗng, tia xuất phát trong cấu trúc, gặp đoạn xương thứ hai trước
    cấu trúc hoặc ra khỏi FOV mà không gặp cấu trúc.
    """
    if not isinstance(vol, Volume):
        raise GeometryError(f"vol: cần Volume, nhận {type(vol).__name__}")
    if not isinstance(structure_name, str) or not structure_name.strip():
        raise GeometryError("structure_name: phải là chuỗi không rỗng")
    struct_name = structure_name.strip()

    bone_mask = _unpack_mask(bone, vol, "bone", require_bool=True)
    struct_mask = _unpack_mask(structure, vol, struct_name, require_bool=True)
    inward = _validate_non_negative_float(inward_p95_mm, "inward_p95_mm")
    gap = _check_canal(canal_continuity)
    if isinstance(struct_mask, _TruncatedSinusMask):
        raise GeometryError("truncated_sinus: mask xoang chạm biên FOV")
    entry, _apex, axis, _length, _diameter = _validate_implant(imp)

    trace = _trace_axial_bone_height(
        bone_mask,
        struct_mask,
        vol,
        entry,
        axis,
        error_budget_mm=error_budget_mm,
        structure_name=struct_name,
        step_mm=step_mm,
        walk_back_to_crest=False,
        stop_at_struct_entry=True,
    )

    return {
        "type": f"axial_height_{struct_name}",
        "definition": (
            "available contiguous bone height along implant axis from crest/entry "
            "to first bone exit or critical structure boundary (CBCT_LPS mm)"
        ),
        "structure_name": struct_name,
        "height_mm": trace.height_mm,
        "error_budget_mm": trace.error_budget_mm,
        "height_after_budget_mm": trace.height_after_budget_mm - inward,
        **({"inward_p95_mm": inward} if inward else {}),
        **({"canal_gap_mm": gap} if gap is not None else {}),
        "discretization_mm": trace.discretization_mm,
        "crest_point_lps": [
            trace.crest_point_lps[0],
            trace.crest_point_lps[1],
            trace.crest_point_lps[2],
        ],
        "structure_hit_lps": [
            trace.end_point_lps[0],
            trace.end_point_lps[1],
            trace.end_point_lps[2],
        ],
    }


def width_deficit(profile: list[dict], implant_diameter_mm: float, min_wall_mm: float) -> list[dict]:
    """Thiếu bao nhiêu mm chiều rộng so với yêu cầu hình học D + 2*wall.

    min_wall_mm KHÔNG có mặc định: phải do bác sĩ cấu hình theo hãng trụ/ca.
    Đây là thiếu hụt hình học so với một phương án, không phải chỉ định ghép.
    Fail closed: nếu ``width_mm`` là ``None`` thì ``deficit_mm`` là ``None``.
    """
    diam = _validate_positive_float(implant_diameter_mm, "implant_diameter_mm")
    wall = _validate_non_negative_float(min_wall_mm, "min_wall_mm")
    req = diam + 2.0 * wall
    if not math.isfinite(req):
        raise GeometryError("required_mm vượt miền số thực hữu hạn")
    if profile is None or isinstance(profile, (str, bytes, bytearray, Mapping, bool, np.bool_)):
        raise GeometryError(f"profile: cần dãy hợp lệ, nhận {type(profile).__name__}")
    try:
        it = iter(profile)
    except TypeError as exc:
        raise GeometryError(f"profile: cần iterable hợp lệ, nhận {type(profile).__name__}") from exc

    out = []
    for idx, p in enumerate(it):
        if idx >= _MAX_GEOM_SEQ_ITEMS:
            raise GeometryError(f"profile: số phần tử vượt giới hạn an toàn ({_MAX_GEOM_SEQ_ITEMS})")
        if type(p) is not dict:
            raise GeometryError(
                f"profile[{idx}]: phải là dict thuần chứa khóa 'width_mm', nhận {type(p).__name__}"
            )
        row_snap = dict(dict.items(p))
        if any(type(k) is not str for k in dict.keys(row_snap)) or "width_mm" not in row_snap:
            raise GeometryError(f"profile[{idx}]: phải là dict thuần có khóa str chứa 'width_mm'")
        if "depth_mm" in row_snap and row_snap["depth_mm"] is not None:
            _validate_finite_float(row_snap["depth_mm"], f"profile[{idx}].depth_mm")
        has_axis = "axis_in_bone" in row_snap
        axis_in_bone = row_snap["axis_in_bone"] if has_axis else None
        if has_axis and axis_in_bone is not None and type(axis_in_bone) not in (bool, np.bool_):
            raise GeometryError(f"profile[{idx}].axis_in_bone: phải là bool hoặc None")
        w = row_snap["width_mm"]
        w_val: float | None = None
        if w is not None:
            w_val = _validate_non_negative_float(w, f"profile[{idx}].width_mm")
        axis_outside_bone = axis_in_bone is not None and (bool(axis_in_bone) is False)
        deficit = None if (w_val is None or axis_outside_bone) else round(max(0.0, req - w_val), 3)
        out.append({**row_snap, "required_mm": req, "deficit_mm": deficit})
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
    A, _ = _validate_volume_grid(vol, "vol")
    if (
        type(supersample) not in _EXACT_INT_TYPES
        or int(supersample) < 1
        or int(supersample) > 256
    ):
        raise GeometryError(f"supersample phải là số nguyên trong [1, 256], nhận {supersample!r}")
    ss = int(supersample)

    if isinstance(bbox_lps, np.ndarray) and (
        bbox_lps.dtype == np.dtype(bool) or bbox_lps.dtype.kind == "b"
    ):
        raise GeometryError("bbox_lps: không chấp nhận mảng bool")
    bbox_seq = _take_exact_items(bbox_lps, 2, "bbox_lps")
    p0 = _validate_vec3(bbox_seq[0], "bbox_lps[0]")
    p1 = _validate_vec3(bbox_seq[1], "bbox_lps[1]")
    x0, y0, z0 = float(p0[0]), float(p0[1]), float(p0[2])
    x1, y1, z1 = float(p1[0]), float(p1[1]), float(p1[2])

    shape = vol.data.shape
    corners = np.array(
        [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)],
        dtype=np.float64,
    )
    ijk = _lps_to_index_affine(A, corners)
    if not np.all(np.isfinite(ijk)):
        raise GeometryError("bbox_lps chứa giá trị không hữu hạn (NaN/Inf)")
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
    _, (sx, sy, sz) = _validate_volume_grid(vol, "vol")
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
    nk, nj, ni = vol.data.shape
    if len(fragments) == 1:
        fk0, fj0, fi0, sub = fragments[0]
        return CroppedMask(
            data=sub,
            offset_kji=(fk0, fj0, fi0),
            full_shape=(int(nk), int(nj), int(ni)),
            affine=vol.affine,
        )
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
            removed_inside += int(np.count_nonzero(curr_sub & roi_sub & (tgt_sub < 0.5)))
            keep_mask = (~curr_sub) & roi_sub
        else:
            removed_inside += int(np.count_nonzero(curr_sub & (tgt_sub < 0.5)))
            keep_mask = ~curr_sub
        frac_sub = np.where(keep_mask, tgt_sub, np.float32(0.0))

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
            owns_tgt = (overlay_occ is not None) or (target_arr.dtype != np.dtype(np.float32))
            tgt_sub = target_arr[ks:ke, bj0:bj1, bi0:bi1].astype(
                np.float32, copy=owns_tgt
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
                removed_count += int(np.count_nonzero(curr_sub & roi_sub & (tgt_sub < 0.5)))
                keep_mask = (~curr_sub) & roi_sub
            else:
                removed_count += int(np.count_nonzero(curr_sub & (tgt_sub < 0.5)))
                keep_mask = ~curr_sub
            if owns_tgt:
                tgt_sub[~keep_mask] = np.float32(0.0)
                frac_sub = tgt_sub
            else:
                frac_sub = np.where(keep_mask, tgt_sub, np.float32(0.0))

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
    _validate_volume_grid(vol, "vol")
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
