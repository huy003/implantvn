"""Cross-version DICOM writer compatible with pydicom 2.4.x and pydicom >= 3.0."""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pydicom
from pydicom.dataset import Dataset

from ivn.atomic_io import atomic_replace_with_retry


def _is_macos_root_alias(parent: Path) -> bool:
    """Allow traversal of macOS system root symlinks (/var, /tmp, /etc -> /private/*) only."""
    return sys.platform == "darwin" and parent.is_absolute() and str(parent) in ("/var", "/tmp", "/etc")


def _assert_safe_dicom_output_target(target: Path) -> None:
    """Fail closed if *target* or any user parent directory is a symbolic link or non-regular file."""
    try:
        if target.is_symlink():
            raise ValueError("Đường dẫn ghi DICOM không được là symlink")
        for parent in target.parents:
            if parent == Path(".") or parent == Path(".."):
                continue
            if not _is_macos_root_alias(parent) and parent.is_symlink():
                raise ValueError("Thư mục cha của đường dẫn ghi DICOM không được là symlink")
        if not target.is_absolute():
            anchored = Path.cwd() / target
            if anchored.is_symlink():
                raise ValueError("Đường dẫn ghi DICOM không được là symlink")
            for parent in anchored.parents:
                if not _is_macos_root_alias(parent) and parent.is_symlink():
                    raise ValueError("Thư mục cha của đường dẫn ghi DICOM không được là symlink")
        if target.exists() and not target.is_file():
            raise ValueError("Đường dẫn ghi DICOM không phải tệp thường")
        if not target.parent.exists() or not target.parent.is_dir():
            raise ValueError("Thư mục đích ghi DICOM không tồn tại")
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(f"Đường dẫn ghi DICOM không hợp lệ hoặc không truy cập được: {exc}") from exc


def _normalize_dicom_output_path(path: str | os.PathLike[str]) -> Path:
    if path is None or isinstance(path, bool) or not isinstance(path, (str, os.PathLike)):
        raise ValueError("path phải là chuỗi hoặc PathLike hợp lệ")
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("path không được rỗng")
    target = Path(raw)
    _assert_safe_dicom_output_target(target)
    return target


def _dcmwrite_format_kwargs() -> dict[str, bool]:
    """Select the Part-10 file format flag supported by the installed pydicom."""
    params = inspect.signature(pydicom.dcmwrite).parameters
    if "enforce_file_format" in params:
        return {"enforce_file_format": True}
    if "write_like_original" in params:
        return {"write_like_original": False}
    return {}


def write_dicom(path: str | os.PathLike[str], ds: Dataset) -> None:
    """Write *ds* atomically as a standard Part-10 DICOM file to *path*, rejecting symlinks."""
    target = _normalize_dicom_output_path(path)
    if not isinstance(ds, Dataset):
        raise ValueError("ds phải là pydicom.dataset.Dataset")
    fmt_kwargs = _dcmwrite_format_kwargs()
    with TemporaryDirectory(prefix=".ivn-dcm-", dir=target.parent) as tmp_dir:
        staged = Path(tmp_dir) / "staged.dcm"
        pydicom.dcmwrite(staged, ds, **fmt_kwargs)
        _assert_safe_dicom_output_target(target)
        atomic_replace_with_retry(staged, target)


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
    rescale_type: str | None = "US",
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

    target = _normalize_dicom_output_path(path)
    if not isinstance(synthetic, bool):
        raise ValueError("synthetic phải là bool")
    if not isinstance(per_frame_rescale, bool):
        raise ValueError("per_frame_rescale phải là bool")
    if rescale_type is not None and (not isinstance(rescale_type, str) or not rescale_type.strip()):
        raise ValueError("rescale_type phải là chuỗi không rỗng hoặc None")

    arr = np.asarray(frames)
    if (
        arr.ndim != 3
        or arr.dtype.kind not in "iu"
        or arr.dtype.itemsize != 2
        or any(d <= 0 for d in arr.shape)
    ):
        raise ValueError("frames phải là mảng int16/uint16 [n, rows, cols] không rỗng")
    n, rows, cols = arr.shape
    if positions is None or isinstance(positions, (str, bytes, bytearray)):
        raise ValueError("positions phải có n phần tử")
    try:
        pos_it = iter(positions)
    except TypeError as exc:
        raise ValueError("positions phải có n phần tử") from exc
    pos_list = []
    for p_item in pos_it:
        pos_list.append(p_item)
        if len(pos_list) > n:
            raise ValueError("positions phải có n phần tử")
    if len(pos_list) != n:
        raise ValueError("positions phải có n phần tử")
    sop_class = "1.2.840.10008.5.1.4.1.1.2.1"  # Enhanced CT Image Storage
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    if int(pydicom.__version__.split(".")[0]) < 3:
        ds.is_little_endian, ds.is_implicit_VR = True, False
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.PatientName = "SYNTHETIC^PHANTOM" if synthetic else ""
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
        pp.ImagePositionPatient = [float(v) for v in pos_list[f]]
        pf.PlanePositionSequence = Sequence([pp])
        if per_frame_rescale:
            pf.PixelValueTransformationSequence = _pvt(rescale_slope[f], rescale_intercept[f])
        per.append(pf)
    ds.PerFrameFunctionalGroupsSequence = Sequence(per)
    le_dtype = np.dtype("<i2") if signed else np.dtype("<u2")
    ds.PixelData = np.ascontiguousarray(arr, dtype=le_dtype).tobytes()
    write_dicom(target, ds)
    return str(sid)
