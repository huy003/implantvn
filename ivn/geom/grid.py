"""Voxel grid contract: validated 4x4 voxel-to-LPS affine and immutable LabelMap.

Mọi mask giải phẫu trong ImplantVN phải mang theo ma trận affine 4x4 (voxel [i, j, k, 1]
-> DICOM LPS mm) thay vì ndarray trần chỉ có shape, nhằm chặn hoàn toàn lỗi lệch lưới
(cùng shape nhưng khác origin, spacing, xoay hoặc lật trục) theo nguyên tắc fail-closed.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np

from .dicom_io import Volume


_EYE3 = np.eye(3, dtype=np.float64)
_EXACT_NP_INT_TYPES = frozenset({
    np.byte,
    np.short,
    np.intc,
    np.int_,
    np.longlong,
    np.intp,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.ubyte,
    np.ushort,
    np.uintc,
    np.uint,
    np.ulonglong,
    np.uintp,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    *(
        cls
        for cls in (*np.signedinteger.__subclasses__(), *np.unsignedinteger.__subclasses__())
        if cls is not np.timedelta64 and cls.__module__ == "numpy"
    ),
})
_EXACT_NP_FLOAT_TYPES = frozenset({
    np.half,
    np.single,
    np.double,
    np.longdouble,
    np.float16,
    np.float32,
    np.float64,
    *(
        cls
        for cls in np.floating.__subclasses__()
        if cls.__module__ == "numpy"
    ),
})
_EXACT_INT_TYPES = frozenset({int}) | _EXACT_NP_INT_TYPES
_EXACT_FLOAT_TYPES = frozenset({float}) | _EXACT_NP_FLOAT_TYPES
_EXACT_REAL_NUM_TYPES = _EXACT_INT_TYPES | _EXACT_FLOAT_TYPES


class GeometryError(Exception):
    """Lỗi hình học hoặc bất đồng nhất lưới voxel — fail closed."""


def _take_exact_seq(seq: object, expected_len: int, label: str) -> list[object]:
    """Đọc đúng expected_len phần tử bằng vòng lặp tường minh (không gọi __len__/__length_hint__)."""
    try:
        it = iter(seq)  # type: ignore[arg-type]
    except TypeError as exc:
        raise GeometryError(f"{label}: không thể duyệt các phần tử: {exc}") from exc
    out: list[object] = []
    for item in it:
        out.append(item)
        if len(out) > expected_len:
            raise GeometryError(
                f"{label}: cần đúng {expected_len} phần tử, nhận nhiều hơn {expected_len}"
            )
    if len(out) != expected_len:
        raise GeometryError(f"{label}: cần đúng {expected_len} phần tử, nhận {len(out)}")
    return out


def _validate_affine_scalar(cell: object, name: str) -> float:
    """Kiểm tra đệ quy phần tử vô hướng affine (chặn mảng 0-D bool / object lồng bool / tràn float)."""
    cur = cell
    for _ in range(8):
        if isinstance(cur, (bool, np.bool_)):
            raise GeometryError(f"{name}: affine không được chứa phần tử bool")
        if isinstance(cur, np.ndarray):
            if cur.dtype == np.dtype(bool) or cur.dtype.kind == "b":
                raise GeometryError(f"{name}: affine không được chứa mảng bool")
            if cur.dtype.kind in ("c", "U", "S", "V", "M", "m"):
                raise GeometryError(f"{name}: affine chứa phần tử có dtype không hợp lệ ({cur.dtype})")
            if cur.ndim != 0:
                raise GeometryError(
                    f"{name}: phần tử affine phải là vô hướng số thực, nhận mảng shape={cur.shape}"
                )
            cur = cur.item()
            continue
        break
    else:
        raise GeometryError(f"{name}: phần tử affine lồng quá sâu")

    if isinstance(cur, (bool, np.bool_, complex, np.complexfloating)):
        raise GeometryError(f"{name}: affine không được chứa phần tử bool hoặc số phức")
    if type(cur) not in _EXACT_REAL_NUM_TYPES:
        raise GeometryError(
            f"{name}: phần tử affine phải là số thực hữu hạn, nhận {type(cur).__name__}"
        )
    try:
        val = float(cur)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError(f"{name}: không thể chuyển thành ma trận float64 4x4: {exc}") from exc
    if not math.isfinite(val):
        raise GeometryError(f"{name}: affine chứa giá trị NaN hoặc Inf")
    return val


def validate_voxel_affine(affine: object, name: str = "affine") -> np.ndarray:
    """Kiểm tra ma trận affine voxel->LPS 4x4 trực chuẩn thuận tay phải và trả bản sao float64.

    Điều kiện bắt buộc:
    - Chuyển được sang ``np.ndarray`` thực float64 có shape ``(4, 4)``.
    - Mọi phần tử hữu hạn (không NaN/Inf).
    - Hàng cuối đồng nhất ``[0, 0, 0, 1]`` (``atol=1e-6``).
    - Độ dài 3 cột trục tuyến tính ``A[:3, :3]`` đều ``> 1e-6`` mm (spacing dương).
    - Sau chuẩn hóa cột, ma trận hướng ``R`` trực chuẩn (``R.T @ R ≈ I``, ``atol=1e-3``)
      và thuận tay phải (``det(R) > 0.999``).
    """
    if affine is None or isinstance(
        affine, (bool, np.bool_, str, bytes, bytearray, Mapping)
    ):
        raise GeometryError(f"{name}: affine phải là ma trận số thực 4x4 (không nhận bool/chuỗi)")
    if isinstance(affine, (complex, np.complexfloating)):
        raise GeometryError(f"{name}: affine không được chứa số phức")
    if isinstance(affine, np.ndarray):
        if affine.dtype == np.dtype(bool) or affine.dtype.kind == "b":
            raise GeometryError(f"{name}: affine không được có dtype bool")
        if affine.dtype.kind in ("c", "U", "S", "V", "M", "m"):
            raise GeometryError(f"{name}: affine có dtype không hợp lệ ({affine.dtype})")
        if affine.shape != (4, 4):
            raise GeometryError(f"{name}: affine phải có shape (4, 4), nhận {affine.shape}")
        if affine.dtype == np.dtype(object) or affine.dtype.kind == "O":
            arr = np.empty((4, 4), dtype=np.float64)
            for r_idx in range(4):
                for c_idx in range(4):
                    arr[r_idx, c_idx] = _validate_affine_scalar(affine[r_idx, c_idx], name)
        else:
            try:
                arr = np.array(affine, dtype=np.float64, copy=True)
            except (TypeError, ValueError, OverflowError) as exc:
                raise GeometryError(
                    f"{name}: không thể chuyển thành ma trận float64 4x4: {exc}"
                ) from exc
    else:
        raw_rows = _take_exact_seq(affine, 4, name)
        arr = np.empty((4, 4), dtype=np.float64)
        for r_idx, row in enumerate(raw_rows):
            if row is None or isinstance(row, (bool, np.bool_, str, bytes, bytearray, Mapping)):
                raise GeometryError(f"{name}[{r_idx}]: hàng affine không hợp lệ")
            if isinstance(row, np.ndarray):
                if row.dtype == np.dtype(bool) or row.dtype.kind == "b":
                    raise GeometryError(f"{name}[{r_idx}]: affine không được chứa hàng dtype bool")
                if row.dtype.kind in ("c", "U", "S", "V", "M", "m") or row.ndim != 1:
                    raise GeometryError(f"{name}[{r_idx}]: hàng affine không hợp lệ")
            cols = _take_exact_seq(row, 4, f"{name}[{r_idx}]")
            for c_idx, cell in enumerate(cols):
                arr[r_idx, c_idx] = _validate_affine_scalar(cell, name)

    if arr.shape != (4, 4):
        raise GeometryError(f"{name}: affine phải có shape (4, 4), nhận {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise GeometryError(f"{name}: affine chứa giá trị NaN hoặc Inf")
    if (
        abs(float(arr[3, 0])) > 1e-6
        or abs(float(arr[3, 1])) > 1e-6
        or abs(float(arr[3, 2])) > 1e-6
        or abs(float(arr[3, 3]) - 1.0) > 1e-6
    ):
        raise GeometryError(
            f"{name}: hàng cuối affine phải là [0, 0, 0, 1], nhận {arr[3].tolist()}"
        )

    a3 = arr[:3, :3]
    norms = np.linalg.norm(a3, axis=0)
    if np.any(norms <= 1e-6):
        raise GeometryError(
            f"{name}: độ dài cột trục (spacing) phải > 1e-6 mm, nhận {norms.tolist()}"
        )

    rot = a3 / norms
    if float(np.max(np.abs(rot.T @ rot - _EYE3))) > 1e-3:
        raise GeometryError(
            f"{name}: các trục voxel không trực chuẩn (có shear hoặc suy biến)"
        )

    det = float(np.linalg.det(rot))
    if det <= 0.999:
        raise GeometryError(
            f"{name}: affine không thuận tay phải (det(R)={det:.6f} <= 0.999)"
        )

    return arr


def assert_affine_matches(
    affine: object,
    target_affine: object,
    name: str,
    *,
    atol: float = 1e-5,
) -> None:
    """Xác nhận ``affine`` hợp lệ và trùng ``target_affine`` trong sai số tuyệt đối ``atol``.

    Chặn mọi lệch lưới: tịnh tiến (kể cả 0.5 voxel), xoay, lật trục, hay đổi spacing.
    """
    if type(atol) not in _EXACT_REAL_NUM_TYPES:
        raise GeometryError(f"{name}: atol phải là số thực không âm (không nhận bool/kiểu khác), nhận {atol!r}")
    try:
        atol_f = float(atol)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError(f"{name}: atol không hợp lệ") from exc
    if not math.isfinite(atol_f) or atol_f < 0.0:
        raise GeometryError(f"{name}: atol không hợp lệ ({atol})")
    src = validate_voxel_affine(affine, name=f"{name}.affine")
    tgt = validate_voxel_affine(target_affine, name="target_affine")
    max_diff = float(np.max(np.abs(src - tgt)))
    if max_diff > atol_f:
        raise GeometryError(
            f"{name}: affine lưới không khớp volume "
            f"(max_abs_diff={max_diff:.6g}, atol={atol_f:.6g})"
        )


@dataclass(frozen=True, eq=False, repr=False)
class LabelMap:
    """Mask nhị phân 3D [k, j, i] gắn chặt với ma trận affine voxel->LPS (mm) của lưới.

    ``data`` phải là ``numpy.ndarray`` 3D dtype ``bool`` có mọi chiều > 0.
    ``affine`` được xác thực qua ``validate_voxel_affine`` và lưu thành bản sao float64
    chỉ đọc (không bị ảnh hưởng nếu caller sửa mảng gốc).
    """

    data: np.ndarray
    affine: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray):
            raise GeometryError(
                f"LabelMap.data: phải là numpy.ndarray, nhận {type(self.data).__name__}"
            )
        if self.data.ndim != 3:
            raise GeometryError(
                f"LabelMap.data: phải là mảng 3D [k, j, i], nhận ndim={self.data.ndim} "
                f"(shape={self.data.shape})"
            )
        if self.data.dtype != np.dtype(bool):
            raise GeometryError(
                f"LabelMap.data: phải có dtype bool, nhận {self.data.dtype}"
            )
        if any(dim <= 0 for dim in self.data.shape):
            raise GeometryError(
                f"LabelMap.data: mọi chiều phải > 0, nhận shape={self.data.shape}"
            )

        validated_affine = validate_voxel_affine(self.affine, name="LabelMap.affine")
        validated_affine.setflags(write=False)
        object.__setattr__(self, "affine", validated_affine)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Kích thước mảng [nk, nj, ni] của mask."""
        return (int(self.data.shape[0]), int(self.data.shape[1]), int(self.data.shape[2]))

    @property
    def spacing(self) -> tuple[float, float, float]:
        """Khoảng cách voxel (sx, sy, sz) tính theo mm từ độ dài 3 cột đầu của affine."""
        norms = np.linalg.norm(self.affine[:3, :3], axis=0)
        return (float(norms[0]), float(norms[1]), float(norms[2]))

    @classmethod
    def from_volume(cls, data: np.ndarray, vol: Volume) -> LabelMap:
        """Tạo ``LabelMap`` mang bản sao affine của ``vol`` và kiểm tra khớp shape."""
        lm = cls(data, vol.affine.copy())
        if lm.data.shape != vol.data.shape:
            raise GeometryError(
                f"LabelMap.from_volume: shape {lm.data.shape} khác volume {vol.data.shape}"
            )
        return lm

    def __repr__(self) -> str:
        sp = tuple(round(s, 4) for s in self.spacing)
        return f"LabelMap(shape={self.shape}, spacing_mm={sp})"
