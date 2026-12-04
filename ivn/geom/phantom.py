"""Synthetic CBCT phantom with analytic ground truth. 100% SYNTHETIC — không phải dữ liệu bệnh nhân.

Sống hàm dưới kiểu R46 đơn giản hóa (LPS mm):
- x = ngoài–trong, y = gần–xa, z = trên–dưới (+z = superior).
- Xương: thiết diện hình thang, rộng 7.0 mm ở z <= -27, thu hẹp tuyến tính còn 4.0 mm ở đỉnh z = -21.
- Ống thần kinh: trụ dọc trục y tại x=0, z=-37, bán kính 1.25 mm.
- Implant tham chiếu: entry (0,0,-21) -> apex (0,0,-31), Ø4.0, L10.
  => clearance giải tích apex->bề mặt ống = -31 - (-37 + 1.25) = 4.75 mm
- Target bone (bác sĩ vẽ, mô phỏng): bù hai bên tới rộng 7.0 mm cho z ∈ [-27,-21], |y| <= 4
  => thể tích bổ sung giải tích = 2 * (0.5*1.5*6) * 8 = 72 mm³
"""
from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

BOX_MIN = np.array([-20.0, -20.0, -45.0])
BOX_MAX = np.array([20.0, 20.0, -15.0])
CANAL_X, CANAL_Z, CANAL_R = 0.0, -37.0, 1.25
CREST_Z, BASE_Z, KNEE_Z = -21.0, -43.0, -27.0
GT_CLEARANCE_MM = 4.75
GT_AUG_MM3 = 72.0
IMPLANT = dict(entry_lps=(0.0, 0.0, -21.0), apex_lps=(0.0, 0.0, -31.0), diameter_mm=4.0)


def ridge_width(z):
    z = np.asarray(z, float)
    w = np.where(z <= KNEE_Z, 7.0, 7.0 - 3.0 * (z - KNEE_Z) / (CREST_Z - KNEE_Z))
    return np.where((z >= BASE_Z) & (z <= CREST_Z), w, 0.0)


def bone_fn(x, y, z):
    return np.abs(x) <= ridge_width(z) / 2


def canal_fn(x, y, z):
    return (x - CANAL_X) ** 2 + (z - CANAL_Z) ** 2 <= CANAL_R ** 2


GRAFT_BBOX = ((-3.5, -4.0, KNEE_Z), (3.5, 4.0, CREST_Z))


def graft_region_fn(x, y, z):
    """Vùng bác sĩ vẽ thêm (mô phỏng). TargetBone = CurrentBone ∪ vùng này."""
    return (np.abs(x) <= 3.5) & (z >= KNEE_Z) & (z <= CREST_Z) & (np.abs(y) <= 4.0)


def make_grid(row_dir, col_dir, spacing):
    """Trả affine sao cho lưới phủ hộp BOX bất kể hướng (trục song song trục tọa độ)."""
    row_dir, col_dir = np.asarray(row_dir, float), np.asarray(col_dir, float)
    normal = np.cross(row_dir, col_dir)
    sx, sy, sz = spacing
    origin = BOX_MIN.copy()
    for v in (row_dir, col_dir, normal):
        ax = int(np.argmax(np.abs(v)))
        if v[ax] < 0:
            origin[ax] = BOX_MAX[ax]
    ext = BOX_MAX - BOX_MIN
    n = [int(round(ext[int(np.argmax(np.abs(v)))] / s)) + 1 for v, s in ((row_dir, sx), (col_dir, sy), (normal, sz))]
    aff = np.eye(4)
    aff[:3, 0], aff[:3, 1], aff[:3, 2], aff[:3, 3] = row_dir * sx, col_dir * sy, normal * sz, origin
    return aff, (n[2], n[1], n[0])  # shape [k, j, i]


def voxel_world(aff, shape):
    k, j, i = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    ijk1 = np.stack([i, j, k, np.ones_like(i)], -1).reshape(-1, 4).T
    xyz = (aff @ ijk1)[:3].T.reshape(*shape, 3)
    return xyz[..., 0], xyz[..., 1], xyz[..., 2]


def write_phantom(out_dir, *, row_dir=(1, 0, 0), col_dir=(0, 1, 0), spacing=(0.30, 0.25, 0.40),
                  noise_sd=30.0, seed=0, drop_slice: int | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    aff, shape = make_grid(row_dir, col_dir, spacing)
    x, y, z = voxel_world(aff, shape)
    img = np.zeros(shape, np.float32)
    img[bone_fn(x, y, z)] = 1200.0
    img[canal_fn(x, y, z) & bone_fn(x, y, z)] = 300.0
    img += np.random.default_rng(seed).normal(0, noise_sd, shape).astype(np.float32)
    img = np.clip(np.round(img), -1024, 3000).astype(np.int16)

    series_uid, study_uid, for_uid = generate_uid(), generate_uid(), generate_uid()
    sx, sy, sz = spacing
    for k in range(shape[0]):
        if drop_slice is not None and k == drop_slice:
            continue
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.PatientName, ds.PatientID = "SYNTHETIC^PHANTOM", "IVN-SYNTH-001"
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, for_uid
        ds.SeriesDescription = "SYNTHETIC PHANTOM - NOT PATIENT DATA"
        ds.InstanceNumber = int(shape[0] - k)  # cố tình đảo để chứng minh không sắp theo InstanceNumber
        ds.ImageOrientationPatient = [float(v) for v in (*row_dir, *col_dir)]
        ds.ImagePositionPatient = [float(v) for v in (aff @ np.array([0, 0, k, 1.0]))[:3]]
        ds.PixelSpacing = [sy, sx]  # [row spacing, column spacing]
        ds.SliceThickness = sz
        ds.Rows, ds.Columns = shape[1], shape[2]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = 1, 0
        ds.PixelData = img[k].tobytes()
        pydicom.dcmwrite(out / f"{uuid.uuid4().hex}.dcm", ds, enforce_file_format=True)
    return {"affine": aff, "shape": shape, "spacing": spacing}
