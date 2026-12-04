"""DICOM CBCT ingestion with fail-closed checks.

Mọi phép đo của ImplantVN chạy trong hệ tọa độ bệnh nhân DICOM (LPS, mm).
Module này đọc một series, sắp lát theo vị trí vật lý (không theo tên file
hay InstanceNumber), dựng affine voxel -> LPS và TỪ CHỐI volume nếu hình học
không nhất quán. Không có "đoán" spacing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom


class IngestError(Exception):
    """Volume không đủ điều kiện đo — fail closed."""


@dataclass
class Volume:
    data: np.ndarray            # [k, j, i] = [slice, row, col], float32 (đã rescale)
    affine: np.ndarray          # 4x4: [i, j, k, 1] -> LPS mm
    spacing: tuple[float, float, float]   # (sx=col, sy=row, sz=slice) mm
    series_uid: str
    provenance: dict = field(default_factory=dict)

    def index_to_lps(self, ijk: np.ndarray) -> np.ndarray:
        ijk = np.atleast_2d(ijk).astype(float)
        h = np.c_[ijk, np.ones(len(ijk))]
        return (self.affine @ h.T).T[:, :3]

    def lps_to_index(self, xyz: np.ndarray) -> np.ndarray:
        xyz = np.atleast_2d(xyz).astype(float)
        h = np.c_[xyz, np.ones(len(xyz))]
        return (np.linalg.inv(self.affine) @ h.T).T[:, :3]


def load_series(folder: str | Path, *, rel_tol: float = 0.01) -> Volume:
    files = sorted(p for p in Path(folder).iterdir() if p.is_file())
    if not files:
        raise IngestError("Không có file DICOM")
    dss = []
    for p in files:
        try:
            dss.append(pydicom.dcmread(p))
        except Exception as e:  # noqa: BLE001
            raise IngestError(f"Không đọc được {p.name}: {e}") from e

    uids = {ds.SeriesInstanceUID for ds in dss}
    if len(uids) != 1:
        raise IngestError(f"Thư mục chứa {len(uids)} series khác nhau")

    iop = np.array(dss[0].ImageOrientationPatient, float)
    for ds in dss:
        if not np.allclose(ds.ImageOrientationPatient, iop, atol=1e-4):
            raise IngestError("ImageOrientationPatient không đồng nhất giữa các lát")
    row_dir, col_dir = iop[:3], iop[3:]          # row_dir: hướng tăng cột (i); col_dir: hướng tăng hàng (j)
    if not np.all(np.isfinite(iop)):
        raise IngestError("ImageOrientationPatient chứa giá trị không hợp lệ")
    if abs(np.linalg.norm(row_dir) - 1) > 1e-3 or abs(np.linalg.norm(col_dir) - 1) > 1e-3:
        raise IngestError("ImageOrientationPatient không phải vector đơn vị")
    if abs(np.dot(row_dir, col_dir)) > 1e-4:
        raise IngestError("Hướng hàng/cột không trực giao")
    normal = np.cross(row_dir, col_dir)

    ps = np.array(dss[0].PixelSpacing, float)    # DICOM: [khoảng cách giữa hàng, giữa cột]
    sy, sx = float(ps[0]), float(ps[1])
    if not (np.isfinite([sx, sy]).all() and sx > 0 and sy > 0):
        raise IngestError(f"PixelSpacing không hợp lệ: {ps}")
    shape0 = (dss[0].Rows, dss[0].Columns)
    for ds in dss:
        if not np.allclose(ds.PixelSpacing, ps) or (ds.Rows, ds.Columns) != shape0:
            raise IngestError("PixelSpacing hoặc kích thước lát không đồng nhất")

    # Sắp xếp theo vị trí dọc pháp tuyến — không tin tên file / InstanceNumber.
    pos = np.array([ds.ImagePositionPatient for ds in dss], float)
    d = pos @ normal
    order = np.argsort(d)
    d, pos, dss = d[order], pos[order], [dss[i] for i in order]
    gaps = np.diff(d)
    if len(gaps) == 0:
        raise IngestError("Chỉ có 1 lát — không phải volume")
    if np.any(gaps < 1e-6):
        raise IngestError("Lát trùng vị trí")
    sz = float(np.median(gaps))
    if np.max(np.abs(gaps - sz)) > rel_tol * sz:
        raise IngestError(
            f"Khoảng cách lát không đều (min {gaps.min():.3f}, max {gaps.max():.3f} mm) — thiếu lát hoặc spacing thay đổi"
        )
    # Kiểm tra gantry tilt/shear: các origin phải nằm trên một đường song song pháp tuyến.
    lateral = (pos - pos[0]) - np.outer(d - d[0], normal)
    if np.max(np.linalg.norm(lateral, axis=1)) > 0.01:
        raise IngestError("Origin lát lệch khỏi pháp tuyến (gantry tilt/shear) — cần resample trước")

    data = np.stack([
        ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1))
        + float(getattr(ds, "RescaleIntercept", 0))
        for ds in dss
    ])

    affine = np.eye(4)
    affine[:3, 0] = row_dir * sx
    affine[:3, 1] = col_dir * sy
    affine[:3, 2] = normal * sz
    affine[:3, 3] = pos[0]
    R = affine[:3, :3] / np.array([sx, sy, sz])
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0.999:
        raise IngestError("Affine không trực chuẩn hoặc không thuận tay phải")

    return Volume(
        data=data,
        affine=affine,
        spacing=(sx, sy, sz),
        series_uid=next(iter(uids)),
        provenance={
            "n_slices": len(dss),
            "frame": "DICOM LPS (mm)",
            "sorted_by": "ImagePositionPatient · normal",
            "gray_values": "rescaled stored values; CBCT gray value ≠ calibrated HU",
        },
    )
