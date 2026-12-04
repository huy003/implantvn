"""Synthetic maxillary sinus CBCT phantom with analytic ground truth.

100% SYNTHETIC — NOT patient data.

Geometry in CBCT_LPS (mm), modeled after a posterior maxillary edentulous site (e.g., R16):
- ``+x`` / ``-x``: buccolingual (LPS Left/Right), ``y``: mesiodistal (Posterior/Anterior),
  ``+z``: inferior -> superior.
- Alveolar crestal bone plane at ``z = CREST_Z`` (5.0 mm).
- Bony maxillary sinus floor at ``sinus_floor_z(x, y) = SINUS_FLOOR_Z + 0.05*x**2 + 0.02*y**2``,
  with minimum at site ``(0.0, 0.0)`` equal to ``SINUS_FLOOR_Z = 10.0`` mm.
  => Exact analytic Residual Bone Height at ``(x, y)`` is
     ``analytic_rbh_mm(x, y) = sinus_floor_z(x, y) - CREST_Z``
     (``GT_RBH_MM = 5.0`` mm at ``(0.0, 0.0)``, ``5.80`` mm at ``(4.0, 0.0)``).
- Enclosed maxillary sinus cavity above ``sinus_floor_z(x, y)`` up to ``SINUS_ROOF_Z = 26.0`` mm,
  surrounded by buccal/palatal cortical walls (``SINUS_HALF_W_X = 6.0`` inside ``8.5`` mm),
  anterior/posterior walls (``SINUS_HALF_L_Y = 13.0`` inside ``16.0`` mm), and roof bone
  (up to ``MAXILLA_TOP_Z = 29.0`` mm).
- Optional thickened Schneiderian mucosa layer of thickness ``mucosa_thickness_mm`` sitting
  directly on top of ``sinus_floor_z(x, y)`` inside the sinus cavity with soft-tissue gray value
  (``MUCOSA_VALUE = 80.0``), shifting the air boundary upward by ``mucosa_thickness_mm`` while
  leaving the bony sinus floor and ``analytic_rbh_mm`` completely unchanged.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from .phantom import voxel_world

# Bounding box chosen so z voxel centers at default sz=0.40 mm (-5.1 + 0.4*k)
# fall on odd tenths (.1/.3/.5/.7/.9) and avoid analytic boundaries (.0).
BOX_MIN = np.array([-20.0, -20.0, -5.1])
BOX_MAX = np.array([20.0, 20.0, 30.9])

CREST_Z = 5.0
SINUS_FLOOR_Z = 10.0
SINUS_ROOF_Z = 26.0
MAXILLA_TOP_Z = 29.0

RIDGE_CREST_HALF_W_X = 6.0
RIDGE_OUTER_HALF_W_X = 8.5
MAXILLA_HALF_L_Y = 16.0
SINUS_HALF_W_X = 6.0
SINUS_HALF_L_Y = 13.0

FLOOR_CURVATURE_X = 0.05
FLOOR_CURVATURE_Y = 0.02

BONE_VALUE = 1200.0
MUCOSA_VALUE = 80.0
AIR_VALUE = -1000.0
BACKGROUND_VALUE = 0.0

SITE_LPS = (0.0, 0.0, CREST_Z)
AXIS_LPS = (0.0, 0.0, 1.0)
ROI_LPS = ((-10.0, -10.0, 2.0), (10.0, 10.0, 23.0))
GT_RBH_MM = SINUS_FLOOR_Z - CREST_Z  # 5.0 mm at (0.0, 0.0)


def sinus_floor_z(x, y):
    """Analytic bony sinus floor z-coordinate (mm, CBCT_LPS) at (x, y)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    return SINUS_FLOOR_Z + FLOOR_CURVATURE_X * (x_arr ** 2) + FLOOR_CURVATURE_Y * (y_arr ** 2)


def analytic_rbh_mm(x: float = 0.0, y: float = 0.0) -> float:
    """Exact analytic Residual Bone Height (mm) from crest to bony sinus floor at (x, y).

    Independent of ``mucosa_thickness_mm``.
    """
    if abs(x) > SINUS_HALF_W_X or abs(y) > SINUS_HALF_L_Y:
        raise ValueError(
            f"Point ({x}, {y}) is outside sinus footprint "
            f"|x|<={SINUS_HALF_W_X}, |y|<={SINUS_HALF_L_Y}"
        )
    return float(sinus_floor_z(x, y) - CREST_Z)


def ridge_half_width(z):
    """Outer buccolingual half-width (mm) of the synthetic maxilla envelope."""
    z_arr = np.asarray(z, dtype=float)
    t = np.clip((z_arr - CREST_Z) / (SINUS_FLOOR_Z - CREST_Z), 0.0, 1.0)
    w = RIDGE_CREST_HALF_W_X + (RIDGE_OUTER_HALF_W_X - RIDGE_CREST_HALF_W_X) * t
    return np.where((z_arr >= CREST_Z) & (z_arr <= MAXILLA_TOP_Z), w, 0.0)


def maxilla_envelope_fn(x, y, z):
    """Outer solid maxilla envelope (alveolar bone + cortical sinus walls + roof)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    return (
        (z_arr >= CREST_Z)
        & (z_arr <= MAXILLA_TOP_Z)
        & (np.abs(y_arr) <= MAXILLA_HALF_L_Y)
        & (np.abs(x_arr) <= ridge_half_width(z_arr))
    )


def sinus_cavity_fn(x, y, z):
    """Total maxillary sinus cavity above the bony floor (air + any mucosa)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    floor = sinus_floor_z(x_arr, y_arr)
    return (
        (np.abs(x_arr) <= SINUS_HALF_W_X)
        & (np.abs(y_arr) <= SINUS_HALF_L_Y)
        & (z_arr > floor)
        & (z_arr <= SINUS_ROOF_Z)
    )


def bone_fn(x, y, z):
    """True maxillary bone mask (subantral ridge + cortical walls + roof)."""
    return maxilla_envelope_fn(x, y, z) & (~sinus_cavity_fn(x, y, z))


def mucosa_fn(x, y, z, mucosa_thickness_mm: float = 0.0):
    """Thickened Schneiderian mucosa sitting on top of the bony sinus floor."""
    if mucosa_thickness_mm <= 0.0:
        return np.zeros(np.broadcast(x, y, z).shape, dtype=bool)
    floor = sinus_floor_z(x, y)
    return sinus_cavity_fn(x, y, z) & (np.asarray(z, dtype=float) <= floor + mucosa_thickness_mm)


def air_fn(x, y, z, mucosa_thickness_mm: float = 0.0):
    """Air-filled lumen of the maxillary sinus above any mucosal layer."""
    return sinus_cavity_fn(x, y, z) & (~mucosa_fn(x, y, z, mucosa_thickness_mm))


def make_grid(row_dir, col_dir, spacing):
    """Build axis-aligned right-handed voxel->LPS affine and [k, j, i] shape covering BOX_MIN..BOX_MAX."""
    row_dir = np.asarray(row_dir, dtype=float)
    col_dir = np.asarray(col_dir, dtype=float)
    if row_dir.shape != (3,) or col_dir.shape != (3,):
        raise ValueError("row_dir and col_dir must be 3-element vectors")
    if not (np.all(np.isfinite(row_dir)) and np.all(np.isfinite(col_dir))):
        raise ValueError("row_dir and col_dir must be finite")
    if abs(np.linalg.norm(row_dir) - 1.0) > 1e-6 or abs(np.linalg.norm(col_dir) - 1.0) > 1e-6:
        raise ValueError("row_dir and col_dir must be unit vectors")
    if abs(float(np.dot(row_dir, col_dir))) > 1e-6:
        raise ValueError("row_dir and col_dir must be orthogonal")
    normal = np.cross(row_dir, col_dir)
    for name, v in (("row_dir", row_dir), ("col_dir", col_dir), ("normal", normal)):
        ax = int(np.argmax(np.abs(v)))
        expected = np.zeros(3, dtype=float)
        expected[ax] = np.sign(v[ax])
        if not np.allclose(v, expected, atol=1e-6):
            raise ValueError(f"{name} must be axis-aligned for make_grid, got {v.tolist()}")
    spacing_arr = np.asarray(spacing, dtype=float)
    if spacing_arr.shape != (3,) or not np.all(np.isfinite(spacing_arr)) or np.any(spacing_arr <= 0):
        raise ValueError(f"spacing must be 3 finite positive numbers, got {spacing}")
    sx, sy, sz = (float(spacing_arr[0]), float(spacing_arr[1]), float(spacing_arr[2]))

    origin = BOX_MIN.copy()
    for v in (row_dir, col_dir, normal):
        ax = int(np.argmax(np.abs(v)))
        if v[ax] < 0:
            origin[ax] = BOX_MAX[ax]
    ext = BOX_MAX - BOX_MIN
    n = [
        int(round(ext[int(np.argmax(np.abs(v)))] / s)) + 1
        for v, s in ((row_dir, sx), (col_dir, sy), (normal, sz))
    ]
    aff = np.eye(4)
    aff[:3, 0] = row_dir * sx
    aff[:3, 1] = col_dir * sy
    aff[:3, 2] = normal * sz
    aff[:3, 3] = origin
    return aff, (n[2], n[1], n[0])


def write_sinus_phantom(
    out_dir: str | Path,
    *,
    mucosa_thickness_mm: float = 0.0,
    spacing: tuple[float, float, float] = (0.30, 0.25, 0.40),
    row_dir: tuple[float, float, float] = (1, 0, 0),
    col_dir: tuple[float, float, float] = (0, 1, 0),
    noise_sd: float = 25.0,
    seed: int = 0,
) -> dict:
    """Write a 100% synthetic maxillary sinus CBCT DICOM series and return ground truth metadata."""
    max_corner_floor = float(sinus_floor_z(SINUS_HALF_W_X, SINUS_HALF_L_Y))
    if not np.isfinite(mucosa_thickness_mm) or mucosa_thickness_mm < 0.0:
        raise ValueError(f"mucosa_thickness_mm must be >= 0, got {mucosa_thickness_mm}")
    if SINUS_FLOOR_Z + mucosa_thickness_mm >= SINUS_ROOF_Z or max_corner_floor + mucosa_thickness_mm >= SINUS_ROOF_Z:
        raise ValueError(
            f"mucosa_thickness_mm={mucosa_thickness_mm} leaves no air space at sinus corners"
        )
    if not np.isfinite(noise_sd) or noise_sd < 0.0:
        raise ValueError(f"noise_sd must be >= 0, got {noise_sd}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    aff, shape = make_grid(row_dir, col_dir, spacing)
    x, y, z = voxel_world(aff, shape)

    bone_mask = bone_fn(x, y, z)
    mucosa_mask = mucosa_fn(x, y, z, mucosa_thickness_mm)
    air_mask = air_fn(x, y, z, mucosa_thickness_mm)
    sinus_cavity_mask = sinus_cavity_fn(x, y, z)

    img = np.full(shape, BACKGROUND_VALUE, dtype=np.float32)
    img[bone_mask] = BONE_VALUE
    img[mucosa_mask] = MUCOSA_VALUE
    img[air_mask] = AIR_VALUE
    if noise_sd > 0.0:
        img += np.random.default_rng(seed).normal(0.0, noise_sd, shape).astype(np.float32)
    img = np.clip(np.round(img), -1024, 3000).astype(np.int16)

    series_uid, study_uid, for_uid = generate_uid(), generate_uid(), generate_uid()
    sx, sy, sz = (float(v) for v in spacing)
    for k in range(shape[0]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.PatientName = "SYNTHETIC^SINUS^PHANTOM"
        ds.PatientID = "IVN-SYNTH-SINUS-001"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = for_uid
        ds.SeriesDescription = "SYNTHETIC MAXILLARY SINUS PHANTOM - NOT PATIENT DATA"
        # Intentionally reversed InstanceNumber so load_series must sort by physical position.
        ds.InstanceNumber = int(shape[0] - k)
        ds.ImageOrientationPatient = [float(v) for v in (*row_dir, *col_dir)]
        ds.ImagePositionPatient = [float(v) for v in (aff @ np.array([0.0, 0.0, float(k), 1.0]))[:3]]
        ds.PixelSpacing = [sy, sx]
        ds.SliceThickness = sz
        ds.Rows, ds.Columns = shape[1], shape[2]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = 1
        ds.RescaleIntercept = 0
        ds.PixelData = img[k].tobytes()
        pydicom.dcmwrite(out / f"{uuid.uuid4().hex}.dcm", ds, enforce_file_format=True)

    return {
        "gt_rbh_mm": float(GT_RBH_MM),
        "mucosa_thickness_mm": float(mucosa_thickness_mm),
        "site_lps": SITE_LPS,
        "axis_lps": AXIS_LPS,
        "roi_lps": ROI_LPS,
        "crest_z_mm": float(CREST_Z),
        "sinus_floor_z_mm": float(SINUS_FLOOR_Z),
        "air_boundary_z_mm": float(SINUS_FLOOR_Z + mucosa_thickness_mm),
        "bone_mask": bone_mask,
        "air_mask": air_mask,
        "mucosa_mask": mucosa_mask,
        "sinus_cavity_mask": sinus_cavity_mask,
        "affine": aff,
        "shape": shape,
        "spacing": (sx, sy, sz),
    }
