"""Cross-version DICOM writer compatible with pydicom 2.4.x and pydicom >= 3.0."""
from __future__ import annotations

import inspect
import os
from pathlib import Path

import pydicom
from pydicom.dataset import Dataset


def _dcmwrite_format_kwargs() -> dict[str, bool]:
    """Select the Part-10 file format flag supported by the installed pydicom."""
    params = inspect.signature(pydicom.dcmwrite).parameters
    if "enforce_file_format" in params:
        return {"enforce_file_format": True}
    if "write_like_original" in params:
        return {"write_like_original": False}
    return {}


def write_dicom(path: str | os.PathLike[str], ds: Dataset) -> None:
    """Write *ds* as a standard Part-10 DICOM file to *path*."""
    target = Path(path)
    pydicom.dcmwrite(target, ds, **_dcmwrite_format_kwargs())


def write_multiframe_ct(
    path: str | os.PathLike[str],
    frames,
    *,
    positions,
    orientation=(1, 0, 0, 0, 1, 0),
    pixel_spacing=(0.3, 0.3),
    slice_thickness: float = 0.4,
    rescale_slope=1.0,
    rescale_intercept=0.0,
    rescale_type: str | None = "HU",
    per_frame_rescale: bool = False,
    photometric: str = "MONOCHROME2",
    bits_stored: int = 16,
    series_uid: str | None = None,
    synthetic: bool = True,
) -> str:
    """Ghi MỘT file Enhanced CT (multi-frame) synthetic với Shared/Per-frame Functional Groups.

    ``frames``: mảng int [n, rows, cols] (giá trị LƯU TRỮ, ghi nguyên như đưa vào).
    ``positions``: n vector ImagePositionPatient (đặt trong PerFrame PlanePositionSequence).
    ``orientation``/``pixel_spacing``: đặt trong Shared (PlaneOrientation, PixelMeasures).
    ``rescale_*``: vô hướng -> Shared PixelValueTransformation; ``per_frame_rescale=True`` và
    rescale_* là chuỗi n phần tử -> đặt trong từng frame. Trả SeriesInstanceUID.
    Chỉ dùng cho test/phantom; tương thích pydicom 2.4 và >= 3.
    """
    import numpy as np
    from pydicom.dataset import FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    arr = np.asarray(frames)
    if arr.ndim != 3 or arr.dtype.kind not in "iu" or arr.dtype.itemsize != 2:
        raise ValueError("frames phải là mảng int16/uint16 [n, rows, cols]")
    n, rows, cols = arr.shape
    if len(positions) != n:
        raise ValueError("positions phải có n phần tử")
    sop_class = "1.2.840.10008.5.1.4.1.1.2.1"  # Enhanced CT Image Storage
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.PatientName = "SYNTHETIC^PHANTOM"
    ds.PatientID = "IVN-SYNTH-001" if synthetic else "NOT-SYNTH"
    ds.StudyInstanceUID = generate_uid()
    sid = series_uid or generate_uid()
    ds.SeriesInstanceUID = sid
    ds.FrameOfReferenceUID = generate_uid()
    ds.SeriesDescription = "SYNTHETIC PHANTOM - NOT PATIENT DATA" if synthetic else "TEST SERIES"
    ds.InstanceNumber = 1
    ds.NumberOfFrames = n
    ds.Rows, ds.Columns = rows, cols
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    signed = arr.dtype.kind == "i"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, bits_stored, bits_stored - 1
    ds.PixelRepresentation = 1 if signed else 0

    def _pvt(slope, icpt):
        it = Dataset()
        it.RescaleIntercept, it.RescaleSlope = float(icpt), float(slope)
        if rescale_type is not None:
            it.RescaleType = rescale_type
        return Sequence([it])

    shared = Dataset()
    po = Dataset()
    po.ImageOrientationPatient = [float(v) for v in orientation]
    shared.PlaneOrientationSequence = Sequence([po])
    pm = Dataset()
    pm.PixelSpacing = [float(v) for v in pixel_spacing]
    pm.SliceThickness = float(slice_thickness)
    shared.PixelMeasuresSequence = Sequence([pm])
    if not per_frame_rescale:
        shared.PixelValueTransformationSequence = _pvt(rescale_slope, rescale_intercept)
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    per = []
    for f in range(n):
        pf = Dataset()
        pp = Dataset()
        pp.ImagePositionPatient = [float(v) for v in positions[f]]
        pf.PlanePositionSequence = Sequence([pp])
        if per_frame_rescale:
            pf.PixelValueTransformationSequence = _pvt(rescale_slope[f], rescale_intercept[f])
        per.append(pf)
    ds.PerFrameFunctionalGroupsSequence = Sequence(per)
    ds.PixelData = np.ascontiguousarray(arr).tobytes()
    write_dicom(path, ds)
    return str(sid)
