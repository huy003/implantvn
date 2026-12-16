"""Voxel grid contract: validated 4x4 voxel-to-LPS affine and immutable LabelMap.

Mọi mask giải phẫu trong ImplantVN phải mang theo ma trận affine 4x4 (voxel [i, j, k, 1]
-> DICOM LPS mm) thay vì ndarray trần chỉ có shape, nhằm chặn hoàn toàn lỗi lệch lưới
(cùng shape nhưng khác origin, spacing, xoay hoặc lật trục) theo nguyên tắc fail-closed.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import itertools
import math

import numpy as np

from .dicom_io import Volume


_EYE3 = np.eye(3, dtype=np.float64)


class GeometryError(Exception):
    """Lỗi hình học hoặc bất đồng nhất lưới voxel — fail closed."""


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
    if np.iscomplexobj(affine):
        raise GeometryError(f"{name}: affine không được chứa số phức")
    if isinstance(affine, np.ndarray):
        if affine.dtype == np.dtype(bool) or affine.dtype.kind == "b":
            raise GeometryError(f"{name}: affine không được có dtype bool")
        if affine.dtype.kind in ("c", "U", "S", "V", "M", "m"):
            raise GeometryError(f"{name}: affine có dtype không hợp lệ ({affine.dtype})")
        if affine.shape != (4, 4):
            raise GeometryError(f"{name}: affine phải có shape (4, 4), nhận {affine.shape}")
        if affine.dtype == np.dtype(object):
            for item in affine.flat:
                if isinstance(item, (bool, np.bool_)) or np.iscomplexobj(item):
                    raise GeometryError(f"{name}: affine không được chứa phần tử bool hoặc số phức")
        try:
            arr = np.array(affine, dtype=np.float64, copy=True)
        except (TypeError, ValueError, OverflowError) as exc:
            raise GeometryError(f"{name}: không thể chuyển thành ma trận float64 4x4: {exc}") from exc
    else:
        try:
            raw_rows = list(itertools.islice(affine, 5))  # type: ignore[arg-type]
        except TypeError as exc:
            raise GeometryError(f"{name}: không thể chuyển thành ma trận float64 4x4: {exc}") from exc
        if len(raw_rows) != 4:
            raise GeometryError(f"{name}: affine phải có shape (4, 4), nhận {len(raw_rows)} hàng")
        parsed_rows: list[list[object]] = []
        for r_idx, row in enumerate(raw_rows):
            if row is None or isinstance(row, (bool, np.bool_, str, bytes, bytearray, Mapping)):
                raise GeometryError(f"{name}[{r_idx}]: hàng affine không hợp lệ")
            if isinstance(row, np.ndarray) and (row.dtype == np.dtype(bool) or row.dtype.kind == "b"):
                raise GeometryError(f"{name}[{r_idx}]: affine không được chứa hàng dtype bool")
            try:
                cols = list(itertools.islice(row, 5))
            except TypeError as exc:
                raise GeometryError(f"{name}[{r_idx}]: hàng affine không hợp lệ: {exc}") from exc
            if len(cols) != 4:
                raise GeometryError(
                    f"{name}: affine phải có shape (4, 4), hàng {r_idx} có {len(cols)} cột"
                )
            for cell in cols:
                if isinstance(cell, (bool, np.bool_)) or np.iscomplexobj(cell):
                    raise GeometryError(f"{name}: affine không được chứa phần tử bool hoặc số phức")
            parsed_rows.append(cols)
        try:
            arr = np.array(parsed_rows, dtype=np.float64, copy=True)
        except (TypeError, ValueError, OverflowError) as exc:
            raise GeometryError(f"{name}: không thể chuyển thành ma trận float64 4x4: {exc}") from exc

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
    if isinstance(atol, (bool, np.bool_)) or not isinstance(
        atol, (int, float, np.integer, np.floating)
    ):
        raise GeometryError(f"{name}: atol phải là số thực không âm (không nhận bool), nhận {atol!r}")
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
