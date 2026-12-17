"""DICOM CBCT ingestion with fail-closed checks.

Mọi phép đo của ImplantVN chạy trong hệ tọa độ bệnh nhân DICOM (LPS, mm).
Module này đọc một series, sắp lát theo vị trí vật lý (không theo tên file
hay InstanceNumber), dựng affine voxel -> LPS và TỪ CHỐI volume nếu hình học
không nhất quán. Không có "đoán" spacing.

Phạm vi (WP K1):
- Thư mục có thể lẫn file không phải ảnh (DICOMDIR, SR, PR, PDF, .DS_Store...): bị bỏ qua
  có ghi lý do vào ``provenance["skipped_files"]``. Thư mục nhiều series: ``list_series`` liệt kê,
  ``load_series(series_uid=...)`` chọn; không truyền mà có >1 series ảnh thì từ chối (không tự đoán).
- Series nhiều file (CT Image Storage) và một file nhiều frame (Enhanced CT, đọc qua
  Shared/Per-frame Functional Groups) đi chung một đường kiểm hình học.
- Gantry nghiêng chỉ được hiệu chỉnh khi tag và hình học khớp. Ghi vùng giao và sai số
  vào provenance, từ chối shear chưa kiểm được.

Căn cứ chuẩn: DICOM PS3.3 C.7.6.2 (Image Plane), C.7.6.3 (Image Pixel), C.8.15 (CT),
C.7.6.16 (Multi-frame Functional Groups), C.11.1 (Modality LUT); PS3.5 8.1.1/8.2 (pixel data).
"""
from __future__ import annotations

import hashlib
import hmac
import math
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
from pydicom.multival import MultiValue


class IngestError(Exception):
    """Volume không đủ điều kiện đo — fail closed."""


class DicomError(IngestError):
    """Lỗi hình học, hướng lát, gantry tilt hoặc hiệu chuẩn DICOM — fail closed."""


DISPLAY_RANGE = (-1500, 7000)  # bsr_observed, EXE!1409e05b0, display only


@dataclass(frozen=True)
class DensityWindow:
    """Display metadata only. The voxel pipeline never clips to this range."""

    center: int
    width: int
    preset_source: str = field(default="bsr_observed", init=False)

    @property
    def bounds(self) -> tuple[int, int]:
        return self.center - self.width // 2, self.center + self.width // 2


def density_window(center: int, width: int) -> DensityWindow:
    """EXE!1409e05b0 and 1409e0a60. Preserve the clamped center, shrink both ends."""
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in (center, width)):
        raise ValueError("integer display center and width required")
    low, high = DISPLAY_RANGE
    c = min(high, max(low, int(center)))
    return DensityWindow(c, min(max(0, int(width)), 2 * (c - low), 2 * (high - c)))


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


@dataclass(frozen=True)
class SeriesInfo:
    """Mô tả một series ảnh tìm thấy trong thư mục (không chứa dữ liệu bệnh nhân định danh)."""
    uid: str
    description: str
    modality: str
    n_slices: int               # số lát (tổng frame nếu multi-frame)
    rows: int
    columns: int
    n_files: int
    multiframe: bool
    sop_class_uid: str
    transfer_syntax_uid: str
    files: tuple = ()           # Path tuyệt đối của các file thuộc series


# --- hằng số theo chuẩn DICOM ------------------------------------------------
_DICOMDIR_SOP = "1.2.840.10008.1.3.10"                     # Media Storage Directory Storage
_IMAGE_SOP_CLASSES = {
    "1.2.840.10008.5.1.4.1.1.2": "CT Image Storage",
    "1.2.840.10008.5.1.4.1.1.2.1": "Enhanced CT Image Storage",
    "1.2.840.10008.5.1.4.1.1.2.2": "Legacy Converted Enhanced CT Image Storage",
}
_NON_IMAGE_PREFIXES = (
    ("1.2.840.10008.5.1.4.1.1.88.", "Structured Report"),
    ("1.2.840.10008.5.1.4.1.1.11.", "Presentation State"),
    ("1.2.840.10008.5.1.4.1.1.104.", "Encapsulated Document (PDF/CDA/...)"),
    ("1.2.840.10008.5.1.4.1.1.481.", "RT object"),
    ("1.2.840.10008.5.1.4.1.1.9.", "Waveform"),
    ("1.2.840.10008.5.1.4.1.1.66", "Raw Data / Spatial Registration / Segmentation"),
)
_DICOM_EXTS = frozenset({".dcm", ".dicom", ".ima"})
_SUPPORTED_BITS = (8, 16)
# Chỉ parse các thẻ cần để phân loại/nhóm series ở lượt quét đầu (nhanh hơn đọc cả header).
_HDR_TAGS = ["SOPClassUID", "SeriesInstanceUID", "Rows", "Columns", "NumberOfFrames", "SeriesDescription", "Modality"]


# --- tiện ích lỗi / giá trị ---------------------------------------------------
def _fmt_series(infos) -> str:
    return "; ".join(
        f"[uid={s.uid} | {s.modality} | {s.n_slices} lát | {s.rows}x{s.columns}]"
        for s in infos
    )


def _skipped_summary(skipped: list) -> str:
    if not skipped:
        return "không có file nào bị bỏ qua"
    reasons: dict = {}
    for s in skipped:
        reasons[s["reason"]] = reasons.get(s["reason"], 0) + 1
    return "đã bỏ qua " + ", ".join(f"{n} file ({r})" for r, n in reasons.items())


def _need(ds, kw: str, name: str):
    if kw not in ds:
        raise IngestError(f"{name}: thiếu tag bắt buộc {kw}")
    return ds[kw].value


def _floats(value, n: int, what: str, name: str) -> np.ndarray:
    try:
        items = list(value)
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"{name}: {what} không phải dãy số hợp lệ ({e})") from e
    if any(isinstance(x, (bool, np.bool_)) for x in items):
        raise IngestError(f"{name}: {what} không được chứa giá trị bool")
    try:
        arr = np.array([float(x) for x in items], float)
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"{name}: {what} không phải số hợp lệ ({e})") from e
    if arr.shape != (n,):
        raise IngestError(f"{name}: {what} phải có {n} giá trị, nhận {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise IngestError(f"{name}: {what} chứa giá trị không hữu hạn")
    return arr


def _int_tag(ds, kw: str, name: str) -> int:
    v = _need(ds, kw, name)
    try:
        return int(v)
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"{name}: {kw} không phải số nguyên ({v!r})") from e


def _transfer_syntax(ds) -> str:
    fm = getattr(ds, "file_meta", None)
    return str(getattr(fm, "TransferSyntaxUID", "") or "")


def _sop_class(ds) -> str:
    sop = ds.get("SOPClassUID", None)
    if not sop:
        fm = getattr(ds, "file_meta", None)
        sop = getattr(fm, "MediaStorageSOPClassUID", "") if fm is not None else ""
    return str(sop or "")


def _non_image_reason(sop: str):
    if sop == _DICOMDIR_SOP:
        return "DICOMDIR (Media Storage Directory)"
    for prefix, label in _NON_IMAGE_PREFIXES:
        if sop.startswith(prefix):
            return label
    return None


# --- quét thư mục ------------------------------------------------------------
def _iter_files(root: Path):
    if root.is_file():
        yield root
        return
    for p in sorted(root.rglob("*")):
        if p.is_file():
            yield p


def _path_digest(rel: str, salt) -> str:
    """sha256 của đường dẫn tương đối (HMAC-SHA256 nếu có salt theo ca, như case_store A8-02)."""
    data = rel.encode("utf-8")
    if salt:
        return hmac.new(bytes(salt), data, hashlib.sha256).hexdigest()
    return hashlib.sha256(data).hexdigest()


_KNOWN_EXTS = frozenset({".dcm", ".dicom", ".ima", ".dc3", ".txt", ".xml", ".pdf", ".json", ".csv", ".log",
                         ".jpg", ".jpeg", ".png", ".zip", ".html", ".htm", ".ini", ".db", ".md"})
_APPLEDOUBLE_MAGIC = b"\x00\x05\x16\x07"


def _safe_ext(p: Path) -> str:
    """Đuôi file chỉ khi thuộc danh sách biết trước (phần sau dấu chấm cuối của tên có thể chứa PHI)."""
    ext = p.suffix.lower()
    if not ext:
        return ""
    return ext if ext in _KNOWN_EXTS else "other"


def _safe_err(e: Exception, p: Path, label: str) -> str:
    """Thông điệp lỗi không chứa đường dẫn/tên file (có thể chứa PHI)."""
    if isinstance(e, OSError):
        return f"{label}: lỗi hệ thống tệp ({type(e).__name__}, errno={e.errno})"
    msg = str(e).replace(str(p), label).replace(p.name, label)
    return f"{label}: {type(e).__name__}: {msg[:200]}"


def _scan(folder, salt=None) -> tuple:
    """Trả (series: dict uid -> list[(path, header, info)], skipped: list[dict], n_files).

    Tên file gốc có thể chứa PHI nên KHÔNG vào thông điệp lỗi/provenance: dùng nhãn ``file#N(.ext)``,
    chỉ số thứ tự, đuôi file (whitelist) và sha256 đường dẫn tương đối. Mục skipped có khóa riêng
    ``_uid`` (SeriesInstanceUID nếu đọc được) để load_series phát hiện file bị bỏ qua thuộc series được chọn.
    """
    root = Path(folder)
    if not root.exists():
        raise IngestError("Đường dẫn đầu vào không tồn tại")
    base = root.parent if root.is_file() else root
    series: dict = {}
    skipped: list = []
    n_files = 0

    for p in _iter_files(root):
        idx = n_files
        n_files += 1
        rel = p.relative_to(base).as_posix()
        ext = _safe_ext(p)
        label = f"file#{idx}({ext or 'no-ext'})"

        def skip(reason: str, uid=None) -> None:
            skipped.append({"index": idx, "ext": ext, "path_sha256": _path_digest(rel, salt), "reason": reason,
                            "_uid": uid})

        if p.name.startswith("."):
            skip("tệp ẩn / AppleDouble (tên bắt đầu bằng '.')")
            continue
        forced = False
        try:
            hdr = pydicom.dcmread(p, stop_before_pixels=True, specific_tags=_HDR_TAGS)
        except InvalidDicomError:
            try:
                with open(p, "rb") as fh:
                    magic = fh.read(4)
            except OSError as e:
                raise IngestError(_safe_err(e, p, label)) from None
            if magic == _APPLEDOUBLE_MAGIC:
                skip("AppleDouble (resource fork)")
                continue
            # Không có preamble 'DICM': thử đọc ép; chỉ nhận nếu parse ra dataset có SOPClassUID và Rows/Columns.
            hdr = _force_header(p)
            if hdr is None:
                if p.suffix.lower() in _DICOM_EXTS:
                    raise IngestError(f"{label}: có đuôi DICOM nhưng không parse được thành dataset DICOM") from None
                skip("không phải file DICOM (không parse được thành dataset có SOPClassUID)", _forced_uid(p))
                continue
            forced = True
        except Exception as e:  # noqa: BLE001
            raise IngestError(_safe_err(e, p, label)) from e

        uid0 = str(hdr.get("SeriesInstanceUID", "") or "") or None
        sop = _sop_class(hdr)
        reason = _non_image_reason(sop)
        if reason:
            skip(reason, uid0)
            continue
        if not sop:
            if "Rows" in hdr:
                raise IngestError(f"{label}: thiếu SOPClassUID")
            skip("không có SOP Class UID và không có thông số ảnh", uid0)
            continue
        if sop not in _IMAGE_SOP_CLASSES:
            skip(f"SOP Class {sop} không phải CT image được hỗ trợ", uid0)
            continue
        for kw in ("SeriesInstanceUID", "Rows", "Columns"):
            if kw not in hdr:
                raise IngestError(f"{label}: file ảnh CT thiếu tag bắt buộc {kw}")
        info = {"label": label, "forced": forced, "reldir": Path(rel).parent.as_posix()}
        series.setdefault(str(hdr.SeriesInstanceUID), []).append((p, hdr, info))
    return series, skipped, n_files


def _force_header(p: Path):
    try:
        hdr = pydicom.dcmread(p, stop_before_pixels=True, force=True, specific_tags=_HDR_TAGS)
        sop = _sop_class(hdr)
        if sop and ("Rows" in hdr or _non_image_reason(sop)):
            return hdr
    except Exception:  # noqa: BLE001
        pass
    return None


def _forced_uid(p: Path):
    try:
        hdr = pydicom.dcmread(p, stop_before_pixels=True, force=True, specific_tags=["SeriesInstanceUID"])
        v = str(hdr.get("SeriesInstanceUID", "") or "")
        return v if v and all(c in "0123456789." for c in v) else None
    except Exception:  # noqa: BLE001
        return None


def _encoding(ds):
    """(is_implicit_VR, is_little_endian) mà pydicom đã dùng khi đọc (2.4 và >= 3)."""
    oe = getattr(ds, "original_encoding", None)
    if oe is not None:
        return bool(oe[0]), bool(oe[1])
    return bool(getattr(ds, "read_implicit_vr", getattr(ds, "is_implicit_VR", False))), \
        bool(getattr(ds, "read_little_endian", getattr(ds, "is_little_endian", True)))


def _read_full(p: Path, forced: bool, label: str):
    if not forced:
        return pydicom.dcmread(p)
    # File không có File Meta: KHÔNG gán Transfer Syntax mù. Chỉ nhận khi chắc chắn little endian
    # (Implicit hoặc Explicit VR) và độ dài PixelData khớp Rows*Columns*Frames*Bits/8.
    ds = pydicom.dcmread(p, force=True)
    implicit, little = _encoding(ds)
    if not little:
        raise IngestError(f"{label}: file không có File Meta và không xác định được little endian "
                          "(big-endian hoặc mơ hồ) — không nhận (fail closed)")
    try:
        rows, cols, bits = int(ds.Rows), int(ds.Columns), int(ds.BitsAllocated)
        spp = int(ds.get("SamplesPerPixel", 1))
        nfr = int(ds.get("NumberOfFrames", 1) or 1)
        pd_el = ds["PixelData"]
    except Exception:  # noqa: BLE001
        raise IngestError(f"{label}: file không có File Meta thiếu Rows/Columns/BitsAllocated/PixelData hợp lệ") from None
    if bits not in _SUPPORTED_BITS or not (1 <= rows <= 65535 and 1 <= cols <= 65535) or pd_el.is_undefined_length:
        raise IngestError(f"{label}: file không có File Meta với thông số ảnh không hợp lý — không nhận")
    expect = rows * cols * nfr * spp * bits // 8
    n = len(pd_el.value)
    if n not in (expect, expect + 1):
        raise IngestError(f"{label}: file không có File Meta, độ dài PixelData {n} ≠ kỳ vọng {expect} "
                          "(mã hóa mơ hồ) — không nhận")
    from pydicom.dataset import FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian if implicit else ExplicitVRLittleEndian
    return ds


def _series_infos(series: dict) -> list:
    infos = []
    for uid, items in series.items():
        h0 = items[0][1]
        nfr = 0
        multi = False
        for _, h, _i in items:
            nf = int(h.get("NumberOfFrames", 1) or 1)
            multi = multi or nf > 1
            nfr += nf
        infos.append(SeriesInfo(
            uid=uid,
            description=str(h0.get("SeriesDescription", "") or ""),
            modality=str(h0.get("Modality", "") or ""),
            n_slices=nfr,
            rows=int(h0.Rows),
            columns=int(h0.Columns),
            n_files=len(items),
            multiframe=multi,
            sop_class_uid=_sop_class(h0),
            transfer_syntax_uid=_transfer_syntax(h0),
            files=tuple(p for p, _, _i in items),
        ))
    return infos


def list_series(folder, *, salt=None) -> list:
    """Liệt kê các series ảnh CT trong thư mục (đệ quy). File không phải ảnh bị bỏ qua.

    Không đọc pixel data. Trả list ``SeriesInfo``; rỗng nếu không có series ảnh.
    """
    series, _, _ = _scan(folder, salt)
    return _series_infos(series)


# --- giải mã pixel -----------------------------------------------------------
_TS_HINTS = {
    "1.2.840.10008.1.2.4.90": "JPEG 2000 cần cài pylibjpeg-openjpeg (cùng pylibjpeg) hoặc python-gdcm hoặc pillow có JPEG 2000",
    "1.2.840.10008.1.2.4.91": "JPEG 2000 cần cài pylibjpeg-openjpeg (cùng pylibjpeg) hoặc python-gdcm hoặc pillow có JPEG 2000",
    "1.2.840.10008.1.2.4.80": "JPEG-LS cần cài pylibjpeg-libjpeg hoặc pyjpegls hoặc python-gdcm",
    "1.2.840.10008.1.2.4.81": "JPEG-LS cần cài pylibjpeg-libjpeg hoặc pyjpegls hoặc python-gdcm",
    "1.2.840.10008.1.2.4.50": "JPEG cần cài pylibjpeg-libjpeg hoặc python-gdcm hoặc pillow",
    "1.2.840.10008.1.2.4.51": "JPEG cần cài pylibjpeg-libjpeg hoặc python-gdcm hoặc pillow",
    "1.2.840.10008.1.2.4.57": "JPEG Lossless cần cài pylibjpeg-libjpeg hoặc python-gdcm",
    "1.2.840.10008.1.2.4.70": "JPEG Lossless cần cài pylibjpeg-libjpeg hoặc python-gdcm",
}


def _ts_name(uid: str) -> str:
    try:
        return str(pydicom.uid.UID(uid).name)
    except Exception:  # noqa: BLE001
        return uid or "không rõ"


def _pixel_error(ds, name: str, exc: Exception) -> str:
    ts = _transfer_syntax(ds)
    detail = f"{type(exc).__name__}: {str(exc)[:200]}"
    try:
        compressed = bool(pydicom.uid.UID(ts).is_compressed) if ts else False
    except Exception:  # noqa: BLE001
        compressed = False
    if compressed:
        hint = _TS_HINTS.get(ts, "cần cài codec giải nén tương ứng (pylibjpeg-* hoặc python-gdcm)")
        return (f"{name}: không giải mã được pixel data, Transfer Syntax {_ts_name(ts)} [{ts}]. "
                f"{hint} (hệ thống không tự cài gói). Chi tiết: {detail}")
    return f"{name}: không đọc được pixel data (Transfer Syntax {_ts_name(ts)}): {detail}"


_RLE = "1.2.840.10008.1.2.5"
_JLS = {"1.2.840.10008.1.2.4.80", "1.2.840.10008.1.2.4.81"}
_J2K = {"1.2.840.10008.1.2.4.90", "1.2.840.10008.1.2.4.91"}


def _check_compressed(ds, ts, n_frames):
    """Reject incomplete encapsulation before passing bytes to native codecs."""
    from pydicom import encaps

    if hasattr(encaps, "generate_frames"):
        frames = encaps.generate_frames(ds.PixelData, number_of_frames=n_frames)
    else:  # Slicer 5.8 / pydicom 2.4
        frames = encaps.generate_pixel_data_frame(ds.PixelData, nr_frames=n_frames)
    count = 0
    for count, frame in enumerate(frames, 1):
        if ts == _RLE:
            segments = int(ds.BitsAllocated) // 8
            offsets = np.frombuffer(frame, dtype="<u4", count=16)
            if (offsets[0] != segments or offsets[1] != 64
                    or offsets[segments] >= len(frame)
                    or (segments == 2 and offsets[2] <= offsets[1])):
                raise ValueError("invalid RLE segments")
        else:
            start = b"\xff\x4f\xff\x51" if ts in _J2K else b"\xff\xd8"
            if not frame.startswith(start) or not frame.endswith((b"\xff\xd9", b"\xff\xd9\x00")):
                raise ValueError("incomplete compressed frame")
    if count != n_frames:
        raise ValueError("compressed frame count mismatch")


def _decode_via_sitk(ds):
    """GDCM pixel-only adapter. Never let ITK apply a LUT, invert or sort frames.

    A private temporary Part-10 object carries only the compressed pixel module.
    In particular no patient tags, rescale or functional groups are copied.
    Geometry and per-frame modality conversion remain exclusively in load_series.
    """
    import SimpleITK as sitk
    from .dicom_write import write_dicom

    raw = pydicom.dataset.Dataset()
    raw.file_meta = pydicom.dataset.FileMetaDataset()
    raw.file_meta.TransferSyntaxUID = _transfer_syntax(ds)
    if int(pydicom.__version__.split(".")[0]) < 3:
        raw.is_little_endian, raw.is_implicit_VR = True, False
    raw.SOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
    raw.SOPInstanceUID = pydicom.uid.generate_uid()
    raw.PhotometricInterpretation = "MONOCHROME2"
    for key in ("Rows", "Columns", "BitsAllocated", "BitsStored", "HighBit",
                "SamplesPerPixel", "PixelRepresentation", "NumberOfFrames"):
        if key in ds:
            setattr(raw, key, ds.get(key))
    raw.PixelData = ds.PixelData
    raw["PixelData"].VR = "OB"
    raw["PixelData"].is_undefined_length = True
    with tempfile.TemporaryDirectory(prefix="ivn_decode_") as tmp:
        path = Path(tmp) / "pixels.dcm"
        write_dicom(path, raw)
        image = sitk.ReadImage(str(path), imageIO="GDCMImageIO")
        return sitk.GetArrayFromImage(image)


def _decode(ds, name: str, n_frames: int, decoders: set) -> np.ndarray:
    if "PixelData" not in ds:
        raise IngestError(f"{name}: không có PixelData")
    ts = _transfer_syntax(ds)
    supported = ts == _RLE or ts in _JLS or ts in _J2K
    try:
        if supported:
            _check_compressed(ds, ts, n_frames)
        try:
            arr = ds.pixel_array
            decoders.add("pydicom")
        except (RuntimeError, ImportError, NotImplementedError):
            if not supported:
                raise
            arr = _decode_via_sitk(ds)
            decoders.add("SimpleITK/GDCM")
    except Exception as e:  # noqa: BLE001
        raise IngestError(_pixel_error(ds, name, e)) from e
    rows, cols = int(ds.Rows), int(ds.Columns)
    arr = np.asarray(arr)
    if n_frames == 1 and arr.shape == (1, rows, cols):
        arr = arr[0]
    expect = (rows, cols) if n_frames == 1 else (n_frames, rows, cols)
    if arr.shape != expect:
        raise IngestError(f"{name}: pixel_array có shape {arr.shape}, kỳ vọng {expect} theo Rows/Columns/NumberOfFrames")
    if (arr.dtype.kind != ("i" if ds.PixelRepresentation else "u")
            or arr.dtype.itemsize * 8 != ds.BitsAllocated):
        raise IngestError(f"{name}: pixel_array kiểu {arr.dtype} không khớp định dạng lưu trữ")
    return arr


class _PixelFmt:
    """Định dạng Image Pixel đã kiểm của một dataset (PS3.3 C.7.6.3)."""

    def __init__(self, ds, name: str):
        spp = _int_tag(ds, "SamplesPerPixel", name)
        if spp != 1:
            raise IngestError(f"{name}: SamplesPerPixel={spp} (chỉ hỗ trợ ảnh xám 1 mẫu/điểm)")
        pi = str(_need(ds, "PhotometricInterpretation", name)).strip().upper()
        if pi not in ("MONOCHROME1", "MONOCHROME2"):
            raise IngestError(f"{name}: PhotometricInterpretation={pi!r} không hỗ trợ (chỉ MONOCHROME1/MONOCHROME2)")
        self.photometric = pi
        self.bits_alloc = _int_tag(ds, "BitsAllocated", name)
        self.bits_stored = _int_tag(ds, "BitsStored", name)
        self.high_bit = _int_tag(ds, "HighBit", name)
        self.pixrep = _int_tag(ds, "PixelRepresentation", name)
        if self.bits_alloc not in _SUPPORTED_BITS:
            raise IngestError(f"{name}: BitsAllocated={self.bits_alloc} chưa hỗ trợ (chỉ 8 hoặc 16)")
        if not (1 <= self.bits_stored <= self.bits_alloc):
            raise IngestError(f"{name}: BitsStored={self.bits_stored} không hợp lệ so với BitsAllocated={self.bits_alloc}")
        if self.high_bit != self.bits_stored - 1:
            raise IngestError(f"{name}: HighBit={self.high_bit} khác BitsStored-1={self.bits_stored - 1} (chưa hỗ trợ)")
        if self.pixrep not in (0, 1):
            raise IngestError(f"{name}: PixelRepresentation={self.pixrep} không hợp lệ")
        if "PlanarConfiguration" in ds and int(ds.PlanarConfiguration) not in (0, 1):
            raise IngestError(f"{name}: PlanarConfiguration không hợp lệ")
        if "ModalityLUTSequence" in ds and len(ds.ModalityLUTSequence) > 0:
            raise IngestError(f"{name}: Modality LUT Sequence (LUT phi tuyến) chưa hỗ trợ — chỉ hỗ trợ Rescale Slope/Intercept")

    def key(self):
        return (self.photometric, self.bits_alloc, self.bits_stored, self.pixrep)

    def to_float(self, arr: np.ndarray) -> np.ndarray:
        """Stored values -> float32 trong miền lưu trữ (cắt bit không dùng; không đảo MONOCHROME1)."""
        signed = self.pixrep == 1
        if self.bits_stored < self.bits_alloc:
            if signed:
                sh = self.bits_alloc - self.bits_stored
                arr = (arr << sh) >> sh                      # mở rộng dấu từ bit BitsStored-1
            else:
                arr = arr & ((1 << self.bits_stored) - 1)
        # PS3.3 C.7.6.3.1.2: Photometric Interpretation chỉ ảnh hưởng hiển thị; Modality LUT cho giá trị
        # định lượng bất kể MONOCHROME1/2 -> KHÔNG đảo giá trị đo.
        return arr.astype(np.float32)


# --- bản ghi từng lát --------------------------------------------------------
class _Rec:
    __slots__ = ("name", "ipp", "iop", "ps", "slope", "intercept", "rtype", "has_rescale", "frame", "ds")

    def __init__(self, name, ipp, iop, ps, slope, intercept, rtype, has_rescale, frame, ds):
        self.name, self.ipp, self.iop, self.ps = name, ipp, iop, ps
        self.slope, self.intercept, self.rtype, self.has_rescale = slope, intercept, rtype, has_rescale
        self.frame, self.ds = frame, ds


def _rescale_of(get, name: str):
    s, b, t = get("RescaleSlope"), get("RescaleIntercept"), get("RescaleType")
    if isinstance(s, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        raise IngestError(f"{name}: RescaleSlope/Intercept không được là bool")
    try:
        slope = 1.0 if s is None else float(s)
        icpt = 0.0 if b is None else float(b)
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"{name}: RescaleSlope/Intercept không phải số ({e})") from e
    if not (math.isfinite(slope) and math.isfinite(icpt)) or slope <= 0.0:
        raise IngestError(f"{name}: RescaleSlope/Intercept không hợp lệ (slope={slope}, intercept={icpt})")
    if t is None:
        rtype = None
    elif isinstance(t, (MultiValue, list, tuple)):
        rt_parts: list[str] = []
        seen_rt: set[str] = set()
        for item in t:
            if type(item) is not str:
                raise IngestError(f"{name}: RescaleType chứa phần tử không phải str thuần")
            tok = item.strip().upper()
            if tok and tok not in seen_rt:
                seen_rt.add(tok)
                rt_parts.append(tok)
        rtype = " ".join(rt_parts) or None
    elif type(t) is str:
        rtype = t.strip().upper() or None
    else:
        rtype = str(t).strip().upper() or None
    return slope, icpt, rtype, (s is not None and b is not None)


def _rec_single(ds, name: str) -> _Rec:
    ipp = _floats(_need(ds, "ImagePositionPatient", name), 3, "ImagePositionPatient", name)
    iop = _floats(_need(ds, "ImageOrientationPatient", name), 6, "ImageOrientationPatient", name)
    ps = _floats(_need(ds, "PixelSpacing", name), 2, "PixelSpacing", name)
    slope, icpt, rtype, has = _rescale_of(lambda k: ds[k].value if k in ds else None, name)
    return _Rec(name, ipp, iop, ps, slope, icpt, rtype, has, None, ds)


def _fg_value(kw_seq: str, kw: str, per_frame, shared, top, allow_top: bool):
    for grp in (per_frame, shared):
        if grp is not None and kw_seq in grp and len(grp[kw_seq].value) > 0:
            item = grp[kw_seq].value[0]
            if kw in item:
                return item[kw].value
    if allow_top and kw in top:
        return top[kw].value
    return None


def _recs_multiframe(ds, name: str, n_frames: int) -> list:
    """Dựng bản ghi từng frame từ Shared/Per-frame Functional Groups (PS3.3 C.7.6.16)."""
    if "PerFrameFunctionalGroupsSequence" not in ds:
        raise IngestError(f"{name}: multi-frame {n_frames} frame nhưng thiếu PerFrameFunctionalGroupsSequence — "
                          "không đủ thông tin vị trí từng frame để dựng volume")
    per = ds.PerFrameFunctionalGroupsSequence
    if len(per) != n_frames:
        raise IngestError(f"{name}: PerFrameFunctionalGroupsSequence có {len(per)} mục ≠ NumberOfFrames={n_frames}")
    shared = ds.SharedFunctionalGroupsSequence[0] if "SharedFunctionalGroupsSequence" in ds and len(ds.SharedFunctionalGroupsSequence) else None
    recs = []
    for f in range(n_frames):
        pf = per[f]
        fname = f"{name}[frame {f}]"
        ipp = _fg_value("PlanePositionSequence", "ImagePositionPatient", pf, shared, ds, False)
        iop = _fg_value("PlaneOrientationSequence", "ImageOrientationPatient", pf, shared, ds, True)
        ps = _fg_value("PixelMeasuresSequence", "PixelSpacing", pf, shared, ds, True)
        for label, v in (("PlanePositionSequence/ImagePositionPatient", ipp),
                         ("PlaneOrientationSequence/ImageOrientationPatient", iop),
                         ("PixelMeasuresSequence/PixelSpacing", ps)):
            if v is None:
                raise IngestError(f"{fname}: thiếu {label} trong Functional Groups (cả per-frame lẫn shared)")

        def get(k, pf=pf):
            return _fg_value("PixelValueTransformationSequence", k, pf, shared, ds, True)

        slope, icpt, rtype, has = _rescale_of(get, fname)
        recs.append(_Rec(
            fname,
            _floats(ipp, 3, "ImagePositionPatient", fname),
            _floats(iop, 6, "ImageOrientationPatient", fname),
            _floats(ps, 2, "PixelSpacing", fname),
            slope, icpt, rtype, has, f, ds,
        ))
    return recs


def _gantry_angle(recs) -> float:
    """Require a consistent nominal tilt, including Enhanced CT (PS3.3 C.8.15.3.3)."""
    angles = set()
    for r in recs:
        sources = [r.ds]
        if r.frame is not None:
            groups = [r.ds.PerFrameFunctionalGroupsSequence[r.frame]]
            groups.extend(r.ds.get("SharedFunctionalGroupsSequence", []))
            for group in groups:
                sources.extend(group.get("CTAcquisitionDetailsSequence", []))
        values = [s.get("GantryDetectorTilt") for s in sources if "GantryDetectorTilt" in s]
        for value in values or [None]:
            try:
                angle = 0.0 if value is None else float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise IngestError(f"{r.name}: GantryDetectorTilt không hợp lệ") from exc
            if not math.isfinite(angle) or abs(angle) >= 90:
                raise IngestError(f"{r.name}: GantryDetectorTilt ngoài miền hiệu chỉnh")
            angles.add(angle)
    if len(angles) != 1:
        raise IngestError("GantryDetectorTilt không đồng nhất giữa các lát")
    return angles.pop()


_POSITION_TOL_MM = 0.01  # existing K1 maximum transverse position error


def _gantry_grid(recs, pos, shape_ji, affine, angle):
    """Inverse map from the common rectilinear FOV to each original plane.

    IPP determines the direction and magnitude. The nominal angle is only a
    cross-check. No padding, extrapolation, or interpolation across slices.
    """
    from ivn.frames import FrameError, assert_rigid

    steps = affine[:3, :3]
    spacing = np.linalg.norm(steps, axis=0)
    rotation = np.eye(4)
    rotation[:3, :3] = steps / spacing
    try:
        assert_rigid(rotation, name="gantry tilt")
    except FrameError as exc:
        raise IngestError(str(exc)) from exc
    if len(recs) < 3 or np.any(spacing <= 1e-6):
        raise IngestError("gantry tilt: không đủ dữ liệu để kiểm affine")
    span = pos[-1] - pos[0]
    delta_ij = span @ rotation[:3, :2]
    expected = math.tan(math.radians(abs(angle))) * (len(recs) - 1) * spacing[2]
    if abs(np.linalg.norm(delta_ij) - expected) > _POSITION_TOL_MM:
        raise IngestError("GantryDetectorTilt không khớp ImagePositionPatient")

    # Only use lattice centres covered by every plane. Remove floating-point
    # noise at an integral endpoint before rounding the intersection inward.
    drift = np.round(delta_ij / spacing[:2], 10)
    size = np.array(shape_ji[::-1]) - np.ceil(np.abs(drift))
    if not np.all(np.isfinite(size)) or np.any(size < 2):
        raise IngestError("gantry tilt: không đủ vùng giao giữa các lát")
    size = size.astype(int)
    start = np.ceil(np.maximum(drift, 0))
    output = affine.copy()
    output[:3, 3] += steps[:, :2] @ start
    offsets = start - np.linspace(np.zeros(2), drift, len(recs))

    # Disagreement is affine over each plane, so the corner maximum bounds
    # the entire rectangle, including effects of IOP and PixelSpacing drift.
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * (size - 1)
    worst = 0.0
    for k, r in enumerate(recs):
        src = r.iop.reshape(2, 3) * r.ps[::-1, None]
        original = r.ipp + (corners + offsets[k]) @ src
        target = output[:3, 3] + k * steps[:, 2] + corners @ steps[:, :2].T
        error = np.linalg.norm(original - target, axis=1).max()
        if not np.isfinite(error) or error > _POSITION_TOL_MM:
            raise IngestError("gantry tilt: sai số affine vượt giới hạn K1")
        worst = max(worst, float(error))
    report = {
        "angle_deg": angle, "drift_ij_voxels": drift.tolist(),
        "source_shape_ji": list(shape_ji), "start_ij": start.tolist(),
        "max_position_error_mm": worst, "method": "bilinear_common_fov",
    }
    return output, tuple(size[::-1]), offsets[:, ::-1], report


# --- nạp series --------------------------------------------------------------
def load_series(folder, *, rel_tol: float = 0.01, series_uid: str | None = None, salt: bytes | None = None) -> Volume:
    """Nạp một series CBCT thành ``Volume`` (fail closed).

    ``folder``: thư mục (đệ quy) hoặc một file multi-frame. Nếu có >1 series ảnh mà không truyền
    ``series_uid`` -> IngestError liệt kê các series (không tự đoán).
    """
    series, skipped, n_scanned = _scan(folder, salt)
    infos = _series_infos(series)
    if not infos:
        raise IngestError(f"Không có series ảnh CT nào để nạp ({_skipped_summary(skipped)})")
    if series_uid is None:
        if len(infos) > 1:
            raise IngestError(
                f"Thư mục chứa {len(infos)} series ảnh khác nhau — cần chỉ định series_uid=...: {_fmt_series(infos)}"
            )
        chosen = infos[0]
    else:
        match = [s for s in infos if s.uid == series_uid]
        if not match:
            raise IngestError(f"Không có series_uid={series_uid!r} trong thư mục. Các series có: {_fmt_series(infos)}")
        chosen = match[0]
    uid = chosen.uid
    orphans = [x for x in skipped if x.get("_uid") == uid]
    if orphans:
        reasons = sorted({x["reason"] for x in orphans})
        raise IngestError(
            f"{len(orphans)} file bị bỏ qua mang cùng SeriesInstanceUID với series được chọn ({'; '.join(reasons)}) — "
            "volume có thể thiếu lát; kiểm tra thư mục trước khi nạp"
        )
    skipped = [{k: v for k, v in x.items() if k != "_uid"} for x in skipped]

    dss = []
    for p, _, info in series[uid]:
        try:
            dss.append((info["label"], _read_full(p, info["forced"], info["label"])))
        except IngestError:
            raise
        except Exception as e:  # noqa: BLE001
            raise IngestError(_safe_err(e, p, info["label"])) from e
    reldirs = sorted({info["reldir"] for _, _, info in series[uid]})
    n_forced = sum(1 for _, _, info in series[uid] if info["forced"])

    nframes = [int(_need(ds, "NumberOfFrames", n)) if "NumberOfFrames" in ds else 1 for n, ds in dss]
    if min(nframes) < 1:
        raise IngestError("NumberOfFrames không hợp lệ")
    multiframe = any(nf > 1 for nf in nframes)
    if multiframe:
        if len(dss) != 1:
            raise IngestError(f"Series có {len(dss)} file trong đó có file multi-frame — chỉ hỗ trợ 1 file multi-frame hoặc nhiều file 1 frame")
        name, ds = dss[0]
        recs = _recs_multiframe(ds, name, nframes[0])
    else:
        recs = [_rec_single(ds, n) for n, ds in dss]

    # Image Pixel: nhất quán và hợp lệ trên mọi dataset
    fmt = None
    for n, ds in dss:
        f = _PixelFmt(ds, n)
        if fmt is None:
            fmt = f
        elif f.key() != fmt.key():
            raise IngestError(f"{n}: định dạng pixel (Photometric/Bits/PixelRepresentation) không đồng nhất giữa các lát")
    shapes = {(int(ds.Rows), int(ds.Columns)) for _, ds in dss}
    if len(shapes) != 1:
        raise IngestError("PixelSpacing hoặc kích thước lát không đồng nhất")
    shape0 = shapes.pop()
    if shape0[0] < 1 or shape0[1] < 1:
        raise IngestError(f"Rows/Columns không hợp lệ: {shape0}")

    iop = recs[0].iop
    for r in recs:
        if not np.allclose(r.iop, iop, atol=1e-4):
            raise IngestError("ImageOrientationPatient không đồng nhất giữa các lát")
    row_dir, col_dir = iop[:3], iop[3:]          # row_dir: hướng tăng cột (i); col_dir: hướng tăng hàng (j)
    if abs(np.linalg.norm(row_dir) - 1) > 1e-3 or abs(np.linalg.norm(col_dir) - 1) > 1e-3:
        raise IngestError("ImageOrientationPatient không phải vector đơn vị")
    if abs(np.dot(row_dir, col_dir)) > 1e-4:
        raise IngestError("Hướng hàng/cột không trực giao")
    angle = _gantry_angle(recs)
    if angle:
        # Make the output exactly orthogonal. Check against the original
        # direction cosines at all four corners in _gantry_grid.
        row_dir = row_dir / np.linalg.norm(row_dir)
        col_dir = col_dir - row_dir * np.dot(row_dir, col_dir)
        col_dir = col_dir / np.linalg.norm(col_dir)
    normal = np.cross(row_dir, col_dir)

    ps = recs[0].ps                               # DICOM: [khoảng cách giữa hàng, giữa cột]
    sy, sx = float(ps[0]), float(ps[1])
    if not (np.isfinite([sx, sy]).all() and sx > 0 and sy > 0):
        raise IngestError(f"PixelSpacing không hợp lệ: {ps}")
    for r in recs:
        if not np.allclose(r.ps, ps):
            raise IngestError("PixelSpacing hoặc kích thước lát không đồng nhất")

    # Sắp xếp theo vị trí dọc pháp tuyến — không tin tên file / InstanceNumber.
    pos = np.array([r.ipp for r in recs], float)
    d = pos @ normal
    order = np.argsort(d, kind="stable")
    d, pos, recs = d[order], pos[order], [recs[i] for i in order]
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
    # Gantry tilt/shear: bước vị trí giữa các lát phải song song pháp tuyến lát.
    lateral = (pos - pos[0]) - np.outer(d - d[0], normal)
    lat_max = float(np.max(np.linalg.norm(lateral, axis=1)))
    if not np.isfinite(lat_max) or not math.isfinite(sz):
        raise IngestError("Hình học lát không hữu hạn")
    if angle and lat_max <= _POSITION_TOL_MM:
        raise IngestError("GantryDetectorTilt khác 0 nhưng không xác minh được độ nghiêng")
    if not angle and lat_max > _POSITION_TOL_MM:
        step = pos[-1] - pos[0]
        cosv = abs(float(step @ normal)) / max(float(np.linalg.norm(step)), 1e-12)
        tilt = math.degrees(math.acos(min(1.0, cosv)))
        raise IngestError(
            f"Phát hiện gantry tilt / lát không vuông góc với hướng xếp lát: pháp tuyến lát lệch hướng bước vị trí "
            f"{tilt:.2f}° (độ lệch ngang tối đa {lat_max:.3f} mm). Không resample ngầm — "
            "cần hiệu chỉnh tilt (resample) bằng công cụ chuyên dụng trước khi nạp"
        )

    affine = np.eye(4)
    affine[:3, 0] = row_dir * sx
    affine[:3, 1] = col_dir * sy
    affine[:3, 2] = normal * sz
    affine[:3, 3] = pos[0]
    R = affine[:3, :3] / np.array([sx, sy, sz])
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0.999:
        raise IngestError("Affine không trực chuẩn hoặc không thuận tay phải")

    gantry = {}
    if angle:
        from scipy.ndimage import affine_transform

        affine, shape0, offsets, gantry = _gantry_grid(recs, pos, shape0, affine, angle)

    # MONOCHROME1 only affects display. Apply modality rescale once per frame.
    n = len(recs)
    decoders = set()
    syntaxes = sorted({_transfer_syntax(ds) for _, ds in dss})
    lossy = (any(ts in _TS_HINTS and ts.endswith((".50", ".51", ".81", ".91")) for ts in syntaxes)
             or any(str(ds.get("LossyImageCompression", "")) == "01" for _, ds in dss))
    try:
        data = np.empty((n, shape0[0], shape0[1]), np.float32)
    except MemoryError as exc:
        raise IngestError("Không đủ bộ nhớ cho volume") from exc
    cache: dict = {}
    for k, r in enumerate(recs):
        if multiframe:
            if "arr" not in cache:
                cache["arr"] = _decode(r.ds, r.name.split("[")[0], nframes[0], decoders)
            arr = cache["arr"][r.frame]
        else:
            arr = _decode(r.ds, r.name, 1, decoders)
        v = fmt.to_float(arr)
        if r.slope != 1.0:
            v *= r.slope
        if r.intercept != 0.0:
            v += r.intercept
        if not np.isfinite(v).all():
            raise IngestError(f"{r.name}: giá trị sau rescale không hữu hạn")
        if angle:
            affine_transform(v, np.eye(2), offset=offsets[k], output_shape=shape0,
                             output=data[k], order=1, cval=np.nan, prefilter=False)
            if not np.isfinite(data[k]).all():
                raise IngestError("gantry tilt: nội suy ngoài vùng ảnh")
        else:
            data[k] = v

    slopes = [r.slope for r in recs]
    icpts = [r.intercept for r in recs]
    rtypes = sorted({r.rtype or "" for r in recs})
    rescale_all = all(r.has_rescale for r in recs)
    modality = str(dss[0][1].get("Modality", "") or "").strip().upper()
    unit, basis = "unknown", ""
    if modality != "CT":
        basis = f"Modality={modality or 'thiếu'} không phải CT"
    elif rtypes == ["HU"]:
        unit, basis = "HU", "Modality CT và RescaleType=HU (theo khai báo của máy, chưa hiệu chuẩn độc lập)"
    elif rtypes == [""] and rescale_all:
        unit, basis = "HU", "Modality CT, không có RescaleType nhưng có RescaleSlope/Intercept (theo quy ước CT, chưa hiệu chuẩn độc lập)"
    elif rtypes == [""]:
        basis = "thiếu RescaleSlope/Intercept trên ít nhất một lát"
    else:
        basis = f"RescaleType={'/'.join(t or '(thiếu)' for t in rtypes)} không phải HU hoặc không đồng nhất"
    synthetic = all(
        str(ds.get("PatientID", "")).startswith("IVN-SYNTH") and "SYNTHETIC PHANTOM" in str(ds.get("SeriesDescription", ""))
        for _, ds in dss
    )

    from ivn.bone_quality import (
        INTENSITY_UNIT_GV_UNCALIBRATED,
        _is_cbct_modality_text,
        classify_intensity_calibration,
        detect_cbct_vendor_family,
    )

    slice_mfr_pairs: list[tuple[str | None, str | None]] = []
    slice_cal_mods: list[str | None] = []
    for _, ds in dss:
        raw_mfr = (
            _qc_strict_opt_str(ds["Manufacturer"].value, "load_series.Manufacturer")
            if "Manufacturer" in ds
            else None
        )
        raw_mdl = (
            _qc_strict_opt_str(ds["ManufacturerModelName"].value, "load_series.ManufacturerModelName")
            if "ManufacturerModelName" in ds
            else None
        )
        slice_mfr_pairs.append((
            raw_mfr.strip() if (raw_mfr is not None and raw_mfr.strip()) else None,
            raw_mdl.strip() if (raw_mdl is not None and raw_mdl.strip()) else None,
        ))
        if "Modality" in ds:
            mod_v = _qc_strict_opt_str(ds["Modality"].value, "load_series.Modality")
            slice_cal_mods.append(mod_v.strip() if (mod_v is not None and mod_v.strip()) else None)
        else:
            slice_cal_mods.append(None)

    present_cal_mods = [m for m in slice_cal_mods if m is not None]
    if any(_is_cbct_modality_text(m) for m in present_cal_mods):
        cal_modality = "CBCT"
    elif (
        present_cal_mods
        and all(m is not None for m in slice_cal_mods)
        and len({m.upper() for m in present_cal_mods}) == 1
    ):
        cal_modality = present_cal_mods[0]
    else:
        cal_modality = ""
    cal_rtype = rtypes[0] if (rescale_all and len(rtypes) == 1 and rtypes[0]) else None
    vendor_family, cal_prov = _reduce_series_vendor_and_calibration(
        slice_mfr_pairs,
        modality=cal_modality,
        rescale_type=cal_rtype,
        rescale_slope=float(min(slopes)),
        rescale_intercept=float(min(icpts)),
    )
    if (
        cal_prov.is_cbct_device
        or cal_prov.reason_code == "NON_ASCII_MANUFACTURER_UNVERIFIED"
        or (cal_prov.reason_code == "NON_CT_MODALITY" and unit == "HU")
    ):
        unit = INTENSITY_UNIT_GV_UNCALIBRATED
        basis = (
            f"CBCT/thiết bị chưa xác minh hiệu chuẩn ({cal_prov.vendor_family}, "
            f"{cal_prov.reason_code}); giá trị xám chưa hiệu chuẩn HU"
        )

    return Volume(
        data=data,
        affine=affine,
        spacing=(sx, sy, sz),
        series_uid=uid,
        provenance={
            "n_slices": n,
            "frame": "DICOM LPS (mm)",
            "sorted_by": "ImagePositionPatient · normal",
            "gray_values": "rescaled stored values; CBCT gray value ≠ calibrated HU",
            "source_kind": "multi_frame" if multiframe else "multi_file",
            "sop_class_uid": chosen.sop_class_uid,
            "transfer_syntax_uid": chosen.transfer_syntax_uid,
            "transfer_syntax_uids": syntaxes,
            "pixel_decoder": "+".join(sorted(decoders)),
            "lossy": lossy,
            "warnings": (["LOSSY_COMPRESSION"] if lossy else [])
                        + (["GANTRY_TILT_RESAMPLED_COMMON_FOV"] if angle else []),
            **({"gantry_tilt": gantry} if angle else {}),
            "modality": modality,
            "vendor_family": vendor_family,
            "right_handed_lps": True,
            "affine_det": float(np.linalg.det(affine[:3, :3])),
            "photometric_interpretation": fmt.photometric,
            "display_inverted": fmt.photometric == "MONOCHROME1",   # chỉ cho UI; giá trị đo không đảo
            "bits_allocated": fmt.bits_alloc,
            "bits_stored": fmt.bits_stored,
            "pixel_representation": fmt.pixrep,
            "rescale": {
                "present_on_all_slices": rescale_all,
                "slope_min": float(min(slopes)), "slope_max": float(max(slopes)),
                "intercept_min": float(min(icpts)), "intercept_max": float(max(icpts)),
                "rescale_pairs": [
                    [float(s), float(ic)]
                    for s, ic in sorted({(float(s), float(ic)) for s, ic in zip(slopes, icpts)})
                ],
                "varies_per_slice": bool(min(slopes) != max(slopes) or min(icpts) != max(icpts)),
                "rescale_type": [t for t in rtypes if t] or None,
            },
            "intensity_unit": unit,
            "intensity_unit_basis": basis,
            "calibration_provenance": cal_prov.to_dict(),
            "n_series_in_folder": len(infos),
            "n_files_scanned": n_scanned,
            "skipped_files": skipped,
            "n_skipped_files": len(skipped),
            "series_subdirs": [{"is_root": d == ".", "path_sha256": _path_digest(d, salt)} for d in reldirs],
            "headerless_files_accepted": n_forced,
            "synthetic_marker": bool(synthetic),
        },
    )


# ---------------------------------------------------------------------------
# Multi-vendor CBCT DICOM orientation, gantry-tilt & F06 calibration QC (V2-86)
# ---------------------------------------------------------------------------

KNOWN_CBCT_VENDORS: tuple[str, ...] = (
    "planmeca",
    "carestream",
    "newtom",
    "morita",
    "vatech",
    "icat",
)

_QC_HEADER_KEYS: tuple[str, ...] = (
    "ImagePositionPatient",
    "ImageOrientationPatient",
    "PixelSpacing",
    "GantryDetectorTilt",
    "RescaleSlope",
    "RescaleIntercept",
    "RescaleType",
    "Modality",
    "Manufacturer",
    "ManufacturerModelName",
    "SliceThickness",
    "InstanceNumber",
    "Rows",
    "Columns",
    "PhotometricInterpretation",
)


def _qc_strict_float(
    value: Any,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise DicomError(f"{name}: không chấp nhận giá trị bool/np.bool_")
    if isinstance(value, (complex, np.complexfloating)):
        raise DicomError(f"{name}: không chấp nhận số phức")
    if not isinstance(value, (int, float, Decimal, np.integer, np.floating)):
        raise DicomError(f"{name}: phải là số thực hữu hạn, nhận {type(value).__name__}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DicomError(f"{name}: không chuyển được sang float hợp lệ") from exc
    if not math.isfinite(out):
        raise DicomError(f"{name}: chứa giá trị không hữu hạn (NaN/Inf)")
    if strictly_positive and out <= 0.0:
        raise DicomError(f"{name}: phải > 0, nhận {out}")
    if non_negative and out < 0.0:
        raise DicomError(f"{name}: phải >= 0, nhận {out}")
    return out


def _qc_strict_vec(value: Any, n: int, name: str, *, strictly_positive: bool = False) -> np.ndarray:
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping, bool, np.bool_)):
        raise DicomError(f"{name}: phải là chuỗi {n} số thực hữu hạn")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("b", "c", "U", "S"):
            raise DicomError(f"{name}: mảng numpy kiểu {value.dtype} không hợp lệ")
        if value.ndim != 1:
            raise DicomError(f"{name}: mảng phải 1 chiều có {n} phần tử, nhận shape={value.shape}")
        items = list(value)
    elif isinstance(value, Iterable):
        items = list(value)
    else:
        raise DicomError(f"{name}: phải là dãy {n} số thực hữu hạn")
    if len(items) != n:
        raise DicomError(f"{name}: phải có đúng {n} phần tử, nhận {len(items)}")
    parsed = [
        _qc_strict_float(item, f"{name}[{idx}]", strictly_positive=strictly_positive)
        for idx, item in enumerate(items)
    ]
    return np.asarray(parsed, dtype=np.float64)


_QC_STR_HEADER_KEYS: frozenset[str] = frozenset({
    "Modality",
    "RescaleType",
    "Manufacturer",
    "ManufacturerModelName",
})


def _qc_strict_opt_str(value: Any, name: str, *, allow_multi: bool = True) -> str | None:
    if value is None:
        return None
    if type(value) is str:
        return value
    if allow_multi and isinstance(value, (MultiValue, list, tuple)):
        parts: list[str] = []
        for idx, elem in enumerate(value):
            if type(elem) is not str:
                raise DicomError(
                    f"{name}[{idx}]: phải là chuỗi str thuần (từ chối lớp con str/bool/số), nhận {type(elem).__name__}"
                )
            tok = elem.strip()
            if tok:
                parts.append(tok)
        return " ".join(parts)
    raise DicomError(
        f"{name}: phải là chuỗi str thuần (từ chối lớp con str/bool/số), nhận {type(value).__name__}"
    )


def _canonical_vendor_text(
    slice_mfr_pairs: Sequence[tuple[str | None, str | None]],
) -> str | None:
    """Combine deduplicated whole Manufacturer/ManufacturerModelName phrases in deterministic sorted order."""
    phrases: set[str] = set()
    for mfr_i, mdl_i in slice_mfr_pairs:
        for text_part in (mfr_i, mdl_i):
            if text_part:
                phrases.add(text_part)
    return " ".join(sorted(phrases)) if phrases else None


def _reduce_series_vendor_and_calibration(
    slice_mfr_pairs: Sequence[tuple[str | None, str | None]],
    *,
    modality: str,
    rescale_type: str | None,
    rescale_slope: float,
    rescale_intercept: float,
) -> tuple[str, Any]:
    """Order-independent per-slice vendor & F06 calibration reduction shared by loader and QC.

    Resolves EVERY intact per-slice ``(Manufacturer, ManufacturerModelName)`` pair before
    aggregation so file/slice order can never interpose another slice's model between a vendor
    prefix and model code (e.g. ``("CS", "8100")`` amidst ``("CS", "X")``). Any CBCT vendor,
    unverified non-ASCII manufacturer, or CBCT device evidence on ANY slice vetoes
    ``HU_calibrated_CT`` regardless of file order.
    """
    from ivn.bone_quality import (
        BoneQualityError,
        classify_intensity_calibration,
        detect_cbct_vendor_family,
    )

    unique_pairs = sorted(
        {(mfr_i, mdl_i) for mfr_i, mdl_i in slice_mfr_pairs},
        key=lambda p: (p[0] or "", p[1] or ""),
    )

    known_cbct_hits: list[tuple[str, Any]] = []
    non_ascii_hits: list[Any] = []
    generic_cbct_hits: list[Any] = []

    for mfr_i, mdl_i in unique_pairs:
        pair_text = " ".join(p for p in (mfr_i, mdl_i) if p) or None
        try:
            vfam_i = detect_cbct_vendor_family(mfr_i, mdl_i)
            cal_i = classify_intensity_calibration(
                modality=modality,
                rescale_type=rescale_type,
                phantom_calibrated=False,
                manufacturer=pair_text,
                rescale_slope=rescale_slope,
                rescale_intercept=rescale_intercept,
            )
        except BoneQualityError as exc:
            raise DicomError(str(exc)) from exc

        eff_vfam = cal_i.vendor_family if cal_i.vendor_family != "unknown" else vfam_i
        if eff_vfam != "unknown":
            known_cbct_hits.append((eff_vfam, cal_i))
        elif cal_i.reason_code == "NON_ASCII_MANUFACTURER_UNVERIFIED":
            non_ascii_hits.append(cal_i)
        elif cal_i.is_cbct_device:
            generic_cbct_hits.append(cal_i)

    if known_cbct_hits:
        known_cbct_hits.sort(key=lambda item: item[0])
        return known_cbct_hits[0]

    combined_text = _canonical_vendor_text(unique_pairs)
    try:
        vfam_comb = detect_cbct_vendor_family(combined_text)
        cal_comb = classify_intensity_calibration(
            modality=modality,
            rescale_type=rescale_type,
            phantom_calibrated=False,
            manufacturer=combined_text,
            rescale_slope=rescale_slope,
            rescale_intercept=rescale_intercept,
        )
    except BoneQualityError as exc:
        raise DicomError(str(exc)) from exc

    if cal_comb.vendor_family != "unknown":
        return cal_comb.vendor_family, cal_comb
    if vfam_comb != "unknown":
        return vfam_comb, cal_comb
    if non_ascii_hits:
        return "unknown", non_ascii_hits[0]
    if generic_cbct_hits:
        return "unknown", generic_cbct_hits[0]
    return cal_comb.vendor_family, cal_comb


def _qc_strict_affine4x4(
    value: Any,
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Xác thực chặt ma trận affine 4x4 float64 thuận tay phải (từ chối bool/np.bool_/Overflow/NaN/Inf)."""
    from ivn.frames import FrameError, assert_rigid

    if value is None or isinstance(value, (str, bytes, bytearray, Mapping, bool, np.bool_, complex, np.complexfloating)):
        raise DicomError(f"{name}: phải là ma trận 4x4 float64 hợp lệ")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("b", "c", "U", "S", "V", "M", "m"):
            raise DicomError(f"{name}: mảng numpy kiểu {value.dtype} không hợp lệ")
        if value.shape != (4, 4):
            raise DicomError(f"{name}: phải có kích thước (4, 4), nhận {value.shape}")
        if value.dtype == object:
            parsed = [
                [_qc_strict_float(value[r, c], f"{name}[{r},{c}]") for c in range(4)]
                for r in range(4)
            ]
            aff = np.asarray(parsed, dtype=np.float64)
        else:
            try:
                aff = np.array(value, dtype=np.float64, copy=True)
            except (TypeError, ValueError, OverflowError) as exc:
                raise DicomError(f"{name}: không chuyển được sang ma trận 4x4 float64") from exc
    elif isinstance(value, Iterable):
        rows = list(value)
        if len(rows) != 4:
            raise DicomError(f"{name}: phải có đúng 4 hàng, nhận {len(rows)}")
        parsed_rows: list[list[float]] = []
        for r, row in enumerate(rows):
            if row is None or isinstance(row, (str, bytes, bytearray, Mapping, bool, np.bool_)) or not isinstance(row, Iterable):
                raise DicomError(f"{name}[{r}]: hàng affine không hợp lệ")
            cols = list(row)
            if len(cols) != 4:
                raise DicomError(f"{name}[{r}]: phải có đúng 4 cột, nhận {len(cols)}")
            parsed_rows.append([_qc_strict_float(cols[c], f"{name}[{r},{c}]") for c in range(4)])
        aff = np.asarray(parsed_rows, dtype=np.float64)
    else:
        raise DicomError(f"{name}: phải là ma trận 4x4 float64 hợp lệ")

    if aff.shape != (4, 4) or not np.all(np.isfinite(aff)):
        raise DicomError(f"{name}: phải là ma trận 4x4 hữu hạn")
    if not np.allclose(aff[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9, rtol=0.0):
        raise DicomError(f"{name}: hàng cuối phải là [0, 0, 0, 1]")
    col_norms = np.linalg.norm(aff[:3, :3], axis=0)
    if not np.all(np.isfinite(col_norms)) or np.any(col_norms <= 1e-6):
        raise DicomError(f"{name}: có spacing suy biến")
    rot4 = np.eye(4, dtype=np.float64)
    rot4[:3, :3] = aff[:3, :3] / col_norms
    try:
        assert_rigid(rot4, name=name)
    except FrameError as exc:
        raise DicomError(str(exc)) from exc
    aff_det = float(np.linalg.det(aff[:3, :3]))
    rot_det = float(np.linalg.det(rot4[:3, :3]))
    if not math.isfinite(aff_det) or not math.isfinite(rot_det) or aff_det <= 0.0 or rot_det <= 0.999:
        raise DicomError(f"{name}: không thuận tay phải (det <= 0)")
    aff.setflags(write=False)
    return aff, col_norms, rot4[:3, :3], aff_det, rot_det


def _is_empty_optional_ds_value(val: Any) -> bool:
    return val is None or (type(val) is str and val == "")


def normalize_cbct_vendor(
    manufacturer: str | None,
    model_name: str | None = None,
) -> str:
    """Chuẩn hóa hãng CBCT nha khoa sang mã enum an toàn (0 PHI)."""
    from ivn.bone_quality import BoneQualityError, detect_cbct_vendor_family

    try:
        return detect_cbct_vendor_family(manufacturer, model_name)
    except BoneQualityError as exc:
        raise DicomError(str(exc)) from exc


def _extract_multiframe_qc_headers(ds: pydicom.Dataset) -> list[dict[str, Any]]:
    if "NumberOfFrames" not in ds:
        raise DicomError("Dataset đơn khung (< 2 lát) — cần ít nhất 2 lát để kiểm hình học")
    try:
        n_frames_raw = ds["NumberOfFrames"].value
    except (TypeError, ValueError, OverflowError) as exc:
        raise DicomError("NumberOfFrames không đọc được giá trị hợp lệ") from exc
    n_frames_f = _qc_strict_float(n_frames_raw, "NumberOfFrames", strictly_positive=True)
    try:
        n_frames = int(n_frames_f)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DicomError(f"NumberOfFrames không hợp lệ: {n_frames_raw!r}") from exc
    if n_frames != n_frames_f or n_frames < 2:
        raise DicomError(f"Cần ít nhất 2 frame trong Enhanced CT, nhận {n_frames_raw!r}")
    if "PerFrameFunctionalGroupsSequence" not in ds:
        raise DicomError("Multi-frame DICOM thiếu PerFrameFunctionalGroupsSequence")
    per = ds.PerFrameFunctionalGroupsSequence
    if len(per) != n_frames:
        raise DicomError(
            f"PerFrameFunctionalGroupsSequence có {len(per)} mục khác NumberOfFrames={n_frames}"
        )
    shared = (
        ds.SharedFunctionalGroupsSequence[0]
        if "SharedFunctionalGroupsSequence" in ds and len(ds.SharedFunctionalGroupsSequence) > 0
        else None
    )
    top_mod = _qc_strict_opt_str(ds["Modality"].value, "Modality") if "Modality" in ds else None
    top_mfr = _qc_strict_opt_str(ds["Manufacturer"].value, "Manufacturer") if "Manufacturer" in ds else None
    top_mdl = (
        _qc_strict_opt_str(ds["ManufacturerModelName"].value, "ManufacturerModelName")
        if "ManufacturerModelName" in ds
        else None
    )
    out: list[dict[str, Any]] = []
    for f in range(n_frames):
        pf = per[f]
        tilt_vals: list[Any] = []
        if "GantryDetectorTilt" in ds:
            top_tilt = ds["GantryDetectorTilt"].value
            if not _is_empty_optional_ds_value(top_tilt):
                tilt_vals.append(top_tilt)
        for grp in (pf, shared):
            if grp is not None and "CTAcquisitionDetailsSequence" in grp:
                for item in grp.CTAcquisitionDetailsSequence:
                    if "GantryDetectorTilt" in item:
                        item_tilt = item["GantryDetectorTilt"].value
                        if not _is_empty_optional_ds_value(item_tilt):
                            tilt_vals.append(item_tilt)
        tilt_val: Any = None
        if tilt_vals:
            parsed_tilts = [_qc_strict_float(tv, f"frame[{f}].GantryDetectorTilt") for tv in tilt_vals]
            if max(parsed_tilts) - min(parsed_tilts) > 1e-6:
                raise DicomError(f"frame[{f}]: GantryDetectorTilt xung đột giữa top-level và Functional Groups")
            tilt_val = parsed_tilts[0]
        raw_rt = _fg_value("PixelValueTransformationSequence", "RescaleType", pf, shared, ds, True)
        hdr: dict[str, Any] = {
            "ImagePositionPatient": _fg_value("PlanePositionSequence", "ImagePositionPatient", pf, shared, ds, False),
            "ImageOrientationPatient": _fg_value("PlaneOrientationSequence", "ImageOrientationPatient", pf, shared, ds, True),
            "PixelSpacing": _fg_value("PixelMeasuresSequence", "PixelSpacing", pf, shared, ds, True),
            "GantryDetectorTilt": tilt_val,
            "RescaleSlope": _fg_value("PixelValueTransformationSequence", "RescaleSlope", pf, shared, ds, True),
            "RescaleIntercept": _fg_value("PixelValueTransformationSequence", "RescaleIntercept", pf, shared, ds, True),
            "RescaleType": _qc_strict_opt_str(raw_rt, f"frame[{f}].RescaleType"),
            "Modality": top_mod,
            "Manufacturer": top_mfr,
            "ManufacturerModelName": top_mdl,
        }
        out.append(hdr)
    return out


def extract_dicom_slice_headers(headers_or_slices: Any) -> list[dict[str, Any]]:
    """Trích xuất danh sách header hình học/hiệu chuẩn sạch (0 PHI) từ nhiều dạng đầu vào DICOM.

    Hỗ trợ: danh sách ``pydicom.Dataset`` (Planmeca, Carestream, NewTom, Morita, Vatech, i-CAT),
    1 ``pydicom.Dataset`` Enhanced CT đa khung, danh sách ``dict``/``Mapping``, hoặc đối tượng
    có thuộc tính thẻ DICOM. Tuyệt đối không trích PatientName/PatientID/UID/đường dẫn file.
    """
    if isinstance(headers_or_slices, pydicom.Dataset):
        return _extract_multiframe_qc_headers(headers_or_slices)
    if (
        headers_or_slices is None
        or isinstance(headers_or_slices, (str, bytes, bytearray, Mapping, bool, np.bool_, int, float, np.ndarray))
        or not isinstance(headers_or_slices, Iterable)
    ):
        raise DicomError("headers_or_slices phải là chuỗi các lát cắt DICOM (>= 2 lát) hoặc Enhanced CT đa khung")
    raw_items = list(headers_or_slices)
    if len(raw_items) == 1 and isinstance(raw_items[0], pydicom.Dataset):
        ds0 = raw_items[0]
        if "PerFrameFunctionalGroupsSequence" in ds0:
            return _extract_multiframe_qc_headers(ds0)
        if "NumberOfFrames" in ds0:
            try:
                nf_raw = ds0["NumberOfFrames"].value
            except (TypeError, ValueError, OverflowError) as exc:
                raise DicomError("NumberOfFrames không đọc được giá trị hợp lệ") from exc
            if not _is_empty_optional_ds_value(nf_raw):
                nf_f = _qc_strict_float(nf_raw, "NumberOfFrames", strictly_positive=True)
                try:
                    nf_int = int(nf_f)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise DicomError(f"NumberOfFrames không hợp lệ: {nf_raw!r}") from exc
                if nf_int != nf_f:
                    raise DicomError(f"NumberOfFrames phải là số nguyên dương, nhận {nf_raw!r}")
                if nf_int > 1:
                    return _extract_multiframe_qc_headers(ds0)
    if len(raw_items) < 2:
        raise DicomError(f"Cần ít nhất 2 lát cắt DICOM, nhận {len(raw_items)}")

    extracted: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        hdr: dict[str, Any] = {}
        if isinstance(item, pydicom.Dataset):
            if "PerFrameFunctionalGroupsSequence" in item:
                raise DicomError(f"slice[{idx}]: không trộn lẫn file multi-frame trong chuỗi nhiều file")
            if "NumberOfFrames" in item:
                try:
                    nf_raw = item["NumberOfFrames"].value
                except (TypeError, ValueError, OverflowError) as exc:
                    raise DicomError(f"slice[{idx}].NumberOfFrames không đọc được giá trị hợp lệ") from exc
                if not _is_empty_optional_ds_value(nf_raw):
                    nf_f = _qc_strict_float(nf_raw, f"slice[{idx}].NumberOfFrames", strictly_positive=True)
                    try:
                        nf_int = int(nf_f)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise DicomError(f"slice[{idx}].NumberOfFrames không hợp lệ: {nf_raw!r}") from exc
                    if nf_int != nf_f or nf_int > 1:
                        raise DicomError(
                            f"slice[{idx}]: phát hiện multi-frame (NumberOfFrames={nf_raw!r}) trong chuỗi nhiều file"
                        )
            for kw in _QC_HEADER_KEYS:
                if kw in item:
                    raw_val = item[kw].value
                    if kw in _QC_STR_HEADER_KEYS:
                        hdr[kw] = _qc_strict_opt_str(raw_val, f"slice[{idx}].{kw}")
                    elif kw == "GantryDetectorTilt" and _is_empty_optional_ds_value(raw_val):
                        hdr[kw] = None
                    else:
                        hdr[kw] = raw_val
        elif isinstance(item, Mapping):
            if "PerFrameFunctionalGroupsSequence" in item and item["PerFrameFunctionalGroupsSequence"] is not None:
                raise DicomError(f"slice[{idx}]: không trộn lẫn multi-frame trong chuỗi nhiều lát cắt")
            if "NumberOfFrames" in item and not _is_empty_optional_ds_value(item["NumberOfFrames"]):
                nf_raw = item["NumberOfFrames"]
                nf_f = _qc_strict_float(nf_raw, f"slice[{idx}].NumberOfFrames", strictly_positive=True)
                try:
                    nf_int = int(nf_f)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise DicomError(f"slice[{idx}].NumberOfFrames không hợp lệ: {nf_raw!r}") from exc
                if nf_int != nf_f or nf_int > 1:
                    raise DicomError(
                        f"slice[{idx}]: phát hiện multi-frame (NumberOfFrames={nf_raw!r}) trong chuỗi nhiều lát cắt"
                    )
            for kw in _QC_HEADER_KEYS:
                if kw in item:
                    hdr[kw] = item[kw]
        elif item is not None and not isinstance(item, (str, bytes, bytearray, bool, np.bool_, int, float)):
            if getattr(item, "PerFrameFunctionalGroupsSequence", None) is not None:
                raise DicomError(f"slice[{idx}]: không trộn lẫn multi-frame trong chuỗi nhiều lát cắt")
            nf_attr = getattr(item, "NumberOfFrames", None)
            if not _is_empty_optional_ds_value(nf_attr):
                nf_f = _qc_strict_float(nf_attr, f"slice[{idx}].NumberOfFrames", strictly_positive=True)
                try:
                    nf_int = int(nf_f)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise DicomError(f"slice[{idx}].NumberOfFrames không hợp lệ: {nf_attr!r}") from exc
                if nf_int != nf_f or nf_int > 1:
                    raise DicomError(
                        f"slice[{idx}]: phát hiện multi-frame (NumberOfFrames={nf_attr!r}) trong chuỗi nhiều lát cắt"
                    )
            found_any = False
            for kw in _QC_HEADER_KEYS:
                if hasattr(item, kw):
                    hdr[kw] = getattr(item, kw)
                    found_any = True
            if not found_any:
                raise DicomError(f"slice[{idx}]: đối tượng không chứa thẻ hình học DICOM hợp lệ")
        else:
            raise DicomError(f"slice[{idx}]: kiểu header không hợp lệ ({type(item).__name__})")
        extracted.append(hdr)
    return extracted


def validate_dicom_geometry_qc(qc: DicomGeometryQC) -> dict[str, Any]:
    """Xác thực toàn bộ bất biến hình học, affine và F06 trên DicomGeometryQC (chống giả mạo & object.__setattr__)."""
    from ivn.bone_quality import (
        ALLOWED_CALIBRATION_MODALITIES,
        ALLOWED_CALIBRATION_REASON_CODES,
        ALLOWED_RESCALE_TYPES,
        ALLOWED_VENDOR_FAMILIES,
        INTENSITY_UNIT_GV_UNCALIBRATED,
        VALID_CALIBRATION_INTENSITY_UNITS,
    )

    if type(qc) is not DicomGeometryQC:
        raise DicomError("Thiếu DicomGeometryQC chính xác (từ chối lớp con hoặc đối tượng giả mạo)")

    if isinstance(qc.n_slices, (bool, np.bool_)) or not isinstance(qc.n_slices, (int, np.integer)):
        raise DicomError("DicomGeometryQC.n_slices phải là số nguyên >= 2")
    n_sl = int(qc.n_slices)
    if n_sl < 2:
        raise DicomError("DicomGeometryQC.n_slices phải >= 2")

    sp = _qc_strict_vec(qc.spacing_mm, 3, "spacing_mm", strictly_positive=True)
    org = _qc_strict_vec(qc.origin_lps_mm, 3, "origin_lps_mm")
    rdir = _qc_strict_vec(qc.row_dir_lps, 3, "row_dir_lps")
    cdir = _qc_strict_vec(qc.col_dir_lps, 3, "col_dir_lps")
    ndir = _qc_strict_vec(qc.slice_normal_lps, 3, "slice_normal_lps")

    aff, col_norms, rot3, aff_det, rot_det = _qc_strict_affine4x4(qc.affine, "DicomGeometryQC.affine")

    if not np.allclose(sp, col_norms, rtol=1e-4, atol=1e-7):
        raise DicomError("DicomGeometryQC.spacing_mm không khớp độ dài cột của affine")
    if not np.allclose(org, aff[:3, 3], rtol=1e-4, atol=1e-6):
        raise DicomError("DicomGeometryQC.origin_lps_mm không khớp cột tịnh tiến của affine")
    if not np.allclose(rdir, rot3[:, 0], rtol=1e-4, atol=1e-4):
        raise DicomError("DicomGeometryQC.row_dir_lps không khớp trục hàng của affine")
    if not np.allclose(cdir, rot3[:, 1], rtol=1e-4, atol=1e-4):
        raise DicomError("DicomGeometryQC.col_dir_lps không khớp trục cột của affine")
    if not np.allclose(ndir, rot3[:, 2], rtol=1e-4, atol=1e-4):
        raise DicomError("DicomGeometryQC.slice_normal_lps không khớp pháp tuyến lát của affine")

    det_val = _qc_strict_float(qc.affine_det, "affine_det", strictly_positive=True)
    if not math.isclose(det_val, aff_det, rel_tol=1e-4, abs_tol=1e-9):
        raise DicomError("DicomGeometryQC.affine_det không khớp định thức ma trận affine")
    rdet_val = _qc_strict_float(qc.rotation_det, "rotation_det", strictly_positive=True)
    if rdet_val <= 0.999 or not math.isclose(rdet_val, rot_det, rel_tol=1e-4, abs_tol=1e-6):
        raise DicomError("DicomGeometryQC.rotation_det không khớp định thức xoay của affine")
    ortho_err = _qc_strict_float(qc.orthonormality_error, "orthonormality_error", non_negative=True)
    tilt_deg = _qc_strict_float(qc.gantry_tilt_deg, "gantry_tilt_deg")
    if abs(tilt_deg) >= 90.0:
        raise DicomError("DicomGeometryQC.gantry_tilt_deg ngoài miền (-90, 90)")
    shear_val = _qc_strict_float(qc.max_shear_cos, "max_shear_cos", non_negative=True)
    lat_val = _qc_strict_float(qc.max_lateral_drift_mm, "max_lateral_drift_mm", non_negative=True)
    jit_val = _qc_strict_float(qc.spacing_rel_jitter, "spacing_rel_jitter", non_negative=True)
    smin = _qc_strict_float(qc.rescale_slope_min, "rescale_slope_min", strictly_positive=True)
    smax = _qc_strict_float(qc.rescale_slope_max, "rescale_slope_max", strictly_positive=True)
    if smax < smin:
        raise DicomError("rescale_slope_max không được nhỏ hơn rescale_slope_min")
    imin = _qc_strict_float(qc.rescale_intercept_min, "rescale_intercept_min")
    imax = _qc_strict_float(qc.rescale_intercept_max, "rescale_intercept_max")
    if imax < imin:
        raise DicomError("rescale_intercept_max không được nhỏ hơn rescale_intercept_min")

    raw_rpairs = getattr(qc, "rescale_pairs", ())
    if type(raw_rpairs) is not tuple:
        raise DicomError("rescale_pairs phải là tuple thuần các cặp (slope, intercept)")
    norm_rpairs_list: list[tuple[float, float]] = []
    for p_idx, pair in enumerate(raw_rpairs):
        if type(pair) is not tuple or len(pair) != 2:
            raise DicomError(f"rescale_pairs[{p_idx}] phải là tuple 2 phần tử (slope, intercept)")
        ps_v = _qc_strict_float(pair[0], f"rescale_pairs[{p_idx}][0]", strictly_positive=True)
        pi_v = _qc_strict_float(pair[1], f"rescale_pairs[{p_idx}][1]")
        norm_rpairs_list.append((ps_v, pi_v))
    if norm_rpairs_list:
        rp_smin = min(p[0] for p in norm_rpairs_list)
        rp_smax = max(p[0] for p in norm_rpairs_list)
        rp_imin = min(p[1] for p in norm_rpairs_list)
        rp_imax = max(p[1] for p in norm_rpairs_list)
        if (
            not math.isclose(rp_smin, smin, rel_tol=1e-9, abs_tol=1e-9)
            or not math.isclose(rp_smax, smax, rel_tol=1e-9, abs_tol=1e-9)
            or not math.isclose(rp_imin, imin, rel_tol=1e-9, abs_tol=1e-9)
            or not math.isclose(rp_imax, imax, rel_tol=1e-9, abs_tol=1e-9)
        ):
            raise DicomError("rescale_pairs không khớp rescale_slope_min/max hoặc rescale_intercept_min/max")
        if (not math.isclose(smin, smax, rel_tol=1e-9, abs_tol=1e-9) or not math.isclose(imin, imax, rel_tol=1e-9, abs_tol=1e-9)) and len(set(norm_rpairs_list)) < 2:
            raise DicomError("rescale_pairs mâu thuẫn với biên dao động slope/intercept")
    norm_rpairs = tuple(norm_rpairs_list)

    if (
        not isinstance(qc.slice_order, tuple)
        or len(qc.slice_order) != n_sl
        or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, int) for i in qc.slice_order)
        or sorted(qc.slice_order) != list(range(n_sl))
    ):
        raise DicomError("slice_order phải là hoán vị hợp lệ của 0..n_slices-1")

    for bname in (
        "was_reordered",
        "was_reversed",
        "rescale_present_all_slices",
        "allows_misch_hu_classification",
        "requires_cbct_gv_disclaimer",
        "right_handed_lps",
        "requires_doctor_confirmation",
    ):
        if type(getattr(qc, bname)) is not bool:
            raise DicomError(f"{bname} phải là bool thuần")
    if qc.right_handed_lps is not True:
        raise DicomError("right_handed_lps bắt buộc phải True")
    if qc.requires_doctor_confirmation is not True:
        raise DicomError("requires_doctor_confirmation bắt buộc phải True")

    expected_reordered = qc.slice_order != tuple(range(n_sl))
    expected_reversed = qc.slice_order == tuple(range(n_sl - 1, -1, -1))
    if qc.was_reordered is not expected_reordered:
        raise DicomError("was_reordered mâu thuẫn với slice_order thực tế")
    if qc.was_reversed is not expected_reversed:
        raise DicomError("was_reversed mâu thuẫn với slice_order thực tế")

    mod = _qc_strict_opt_str(qc.modality, "modality", allow_multi=False)
    if mod is None or mod not in ALLOWED_CALIBRATION_MODALITIES:
        raise DicomError(f"modality không hợp lệ: {mod!r}")
    rt = _qc_strict_opt_str(qc.rescale_type, "rescale_type", allow_multi=False)
    if rt is not None and rt not in ALLOWED_RESCALE_TYPES:
        raise DicomError(f"rescale_type không hợp lệ: {rt!r}")
    vfam = _qc_strict_opt_str(qc.vendor_family, "vendor_family", allow_multi=False)
    if vfam is None or vfam not in ALLOWED_VENDOR_FAMILIES:
        raise DicomError(f"vendor_family không hợp lệ: {vfam!r}")
    iunit = _qc_strict_opt_str(qc.intensity_unit, "intensity_unit", allow_multi=False)
    if iunit is None or iunit not in VALID_CALIBRATION_INTENSITY_UNITS:
        raise DicomError(f"intensity_unit không hợp lệ: {iunit!r}")
    rcode = _qc_strict_opt_str(qc.calibration_reason_code, "calibration_reason_code", allow_multi=False)
    if rcode is None or rcode not in ALLOWED_CALIBRATION_REASON_CODES:
        raise DicomError(f"calibration_reason_code không hợp lệ: {rcode!r}")
    rstat = _qc_strict_opt_str(qc.review_status, "review_status", allow_multi=False)
    if rstat != "draft_ai":
        raise DicomError("review_status bắt buộc phải là 'draft_ai'")

    if iunit == INTENSITY_UNIT_GV_UNCALIBRATED:
        if qc.allows_misch_hu_classification or not qc.requires_cbct_gv_disclaimer:
            raise DicomError("Bất biến F06 bị vi phạm trên DicomGeometryQC (GV_uncalibrated)")
        if rcode in ("CT_HU_TAG_CONFIRMED", "CT_PHANTOM_CALIBRATED"):
            raise DicomError(f"Bất biến F06 bị vi phạm trên DicomGeometryQC: reason_code={rcode!r}")
    else:
        if (
            mod != "CT"
            or vfam != "unknown"
            or rt != "HU"
            or qc.rescale_present_all_slices is not True
            or qc.allows_misch_hu_classification is not True
            or qc.requires_cbct_gv_disclaimer is not False
            or rcode != "CT_HU_TAG_CONFIRMED"
        ):
            raise DicomError(
                "Bất biến F06 bị vi phạm trên DicomGeometryQC: HU_calibrated_CT chỉ hợp lệ cho "
                "CT không phải CBCT có RescaleType=HU đầy đủ trên mọi lát"
            )

    return {
        "n_slices": n_sl,
        "spacing_mm": (float(sp[0]), float(sp[1]), float(sp[2])),
        "origin_lps_mm": (float(org[0]), float(org[1]), float(org[2])),
        "row_dir_lps": (float(rdir[0]), float(rdir[1]), float(rdir[2])),
        "col_dir_lps": (float(cdir[0]), float(cdir[1]), float(cdir[2])),
        "slice_normal_lps": (float(ndir[0]), float(ndir[1]), float(ndir[2])),
        "affine": aff,
        "affine_det": det_val,
        "rotation_det": rdet_val,
        "orthonormality_error": ortho_err,
        "gantry_tilt_deg": tilt_deg,
        "max_shear_cos": shear_val,
        "max_lateral_drift_mm": lat_val,
        "spacing_rel_jitter": jit_val,
        "rescale_slope_min": smin,
        "rescale_slope_max": smax,
        "rescale_intercept_min": imin,
        "rescale_intercept_max": imax,
        "rescale_pairs": norm_rpairs,
        "modality": mod,
        "rescale_type": rt,
        "vendor_family": vfam,
        "intensity_unit": iunit,
        "calibration_reason_code": rcode,
    }


@dataclass(frozen=True, eq=False)
class DicomGeometryQC:
    """Kết quả QC hình học và hiệu chuẩn cường độ DICOM CBCT/CT (không chứa PHI)."""

    n_slices: int
    spacing_mm: tuple[float, float, float]
    origin_lps_mm: tuple[float, float, float]
    row_dir_lps: tuple[float, float, float]
    col_dir_lps: tuple[float, float, float]
    slice_normal_lps: tuple[float, float, float]
    affine: np.ndarray
    affine_det: float
    rotation_det: float
    orthonormality_error: float
    gantry_tilt_deg: float
    max_shear_cos: float
    max_lateral_drift_mm: float
    spacing_rel_jitter: float
    slice_order: tuple[int, ...]
    was_reordered: bool
    was_reversed: bool
    rescale_slope_min: float
    rescale_slope_max: float
    rescale_intercept_min: float
    rescale_intercept_max: float
    rescale_present_all_slices: bool
    modality: str
    rescale_type: str | None
    vendor_family: str
    intensity_unit: str
    allows_misch_hu_classification: bool
    requires_cbct_gv_disclaimer: bool
    calibration_reason_code: str
    right_handed_lps: bool = True
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    rescale_pairs: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        norm = validate_dicom_geometry_qc(self)
        object.__setattr__(self, "n_slices", norm["n_slices"])
        object.__setattr__(self, "spacing_mm", norm["spacing_mm"])
        object.__setattr__(self, "origin_lps_mm", norm["origin_lps_mm"])
        object.__setattr__(self, "row_dir_lps", norm["row_dir_lps"])
        object.__setattr__(self, "col_dir_lps", norm["col_dir_lps"])
        object.__setattr__(self, "slice_normal_lps", norm["slice_normal_lps"])
        object.__setattr__(self, "affine", norm["affine"])
        object.__setattr__(self, "affine_det", norm["affine_det"])
        object.__setattr__(self, "rotation_det", norm["rotation_det"])
        object.__setattr__(self, "orthonormality_error", norm["orthonormality_error"])
        object.__setattr__(self, "gantry_tilt_deg", norm["gantry_tilt_deg"])
        object.__setattr__(self, "max_shear_cos", norm["max_shear_cos"])
        object.__setattr__(self, "max_lateral_drift_mm", norm["max_lateral_drift_mm"])
        object.__setattr__(self, "rescale_pairs", norm["rescale_pairs"])
        object.__setattr__(self, "spacing_rel_jitter", norm["spacing_rel_jitter"])
        object.__setattr__(self, "rescale_slope_min", norm["rescale_slope_min"])
        object.__setattr__(self, "rescale_slope_max", norm["rescale_slope_max"])
        object.__setattr__(self, "rescale_intercept_min", norm["rescale_intercept_min"])
        object.__setattr__(self, "rescale_intercept_max", norm["rescale_intercept_max"])

    @property
    def affine_ijk_to_lps(self) -> np.ndarray:
        """Read-only 4x4 voxel [i, j, k, 1] -> CBCT_LPS (mm) affine matrix."""
        return self.affine

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DicomGeometryQC):
            return NotImplemented
        return (
            self.n_slices == other.n_slices
            and self.spacing_mm == other.spacing_mm
            and self.origin_lps_mm == other.origin_lps_mm
            and self.row_dir_lps == other.row_dir_lps
            and self.col_dir_lps == other.col_dir_lps
            and self.slice_normal_lps == other.slice_normal_lps
            and np.array_equal(self.affine, other.affine)
            and self.affine_det == other.affine_det
            and self.rotation_det == other.rotation_det
            and self.orthonormality_error == other.orthonormality_error
            and self.gantry_tilt_deg == other.gantry_tilt_deg
            and self.max_shear_cos == other.max_shear_cos
            and self.max_lateral_drift_mm == other.max_lateral_drift_mm
            and self.spacing_rel_jitter == other.spacing_rel_jitter
            and self.slice_order == other.slice_order
            and self.was_reordered == other.was_reordered
            and self.was_reversed == other.was_reversed
            and self.rescale_slope_min == other.rescale_slope_min
            and self.rescale_slope_max == other.rescale_slope_max
            and self.rescale_intercept_min == other.rescale_intercept_min
            and self.rescale_intercept_max == other.rescale_intercept_max
            and self.rescale_present_all_slices == other.rescale_present_all_slices
            and self.modality == other.modality
            and self.rescale_type == other.rescale_type
            and self.vendor_family == other.vendor_family
            and self.intensity_unit == other.intensity_unit
            and self.allows_misch_hu_classification == other.allows_misch_hu_classification
            and self.requires_cbct_gv_disclaimer == other.requires_cbct_gv_disclaimer
            and self.calibration_reason_code == other.calibration_reason_code
            and self.right_handed_lps == other.right_handed_lps
            and self.review_status == other.review_status
            and self.requires_doctor_confirmation == other.requires_doctor_confirmation
        )


def inspect_dicom_geometry_and_calibration(
    headers_or_slices: Any,
    *,
    max_spacing_rel_tol: float,
    max_orthonormality_tol: float = 1e-3,
    max_gantry_tilt_deg: float = 0.5,
    max_shear_cos: float = 1e-2,
) -> DicomGeometryQC:
    """Kiểm định hình học đa hãng CBCT (hướng lát, gantry tilt, shear, spacing) và hiệu chuẩn F06.

    Fail closed (``DicomError``) với mọi lát cắt có:
    - ít hơn 2 lát, hoặc thiếu thẻ bắt buộc (IPP, IOP, PixelSpacing);
    - ``ImageOrientationPatient`` không trực chuẩn hoặc không đồng nhất giữa các lát;
    - ``GantryDetectorTilt`` vượt ``max_gantry_tilt_deg`` hoặc xung đột giữa các lát;
    - dịch ngang giữa các lát liên tiếp so với bước pháp tuyến vượt ``max_shear_cos``;
    - lát trùng/bằng 0 hoặc độ dao động khoảng cách lát tương đối vượt ``max_spacing_rel_tol``;
    - ``PixelSpacing <= 0``, ``RescaleSlope <= 0``, ``NaN``/``Inf``/``bool``/``np.bool_`` hoặc lớp con ``str``.
    """
    from ivn.bone_quality import (
        BoneQualityError,
        _is_cbct_modality_text,
        classify_intensity_calibration,
        detect_cbct_vendor_family,
    )
    from ivn.frames import FrameError, assert_rigid

    sp_tol = _qc_strict_float(max_spacing_rel_tol, "max_spacing_rel_tol", non_negative=True)
    ortho_tol = _qc_strict_float(max_orthonormality_tol, "max_orthonormality_tol", non_negative=True)
    if ortho_tol >= 0.5:
        raise DicomError(f"max_orthonormality_tol phải < 0.5, nhận {ortho_tol}")
    tilt_tol = _qc_strict_float(max_gantry_tilt_deg, "max_gantry_tilt_deg", non_negative=True)
    if tilt_tol >= 90.0:
        raise DicomError(f"max_gantry_tilt_deg phải < 90, nhận {tilt_tol}")
    shear_tol = _qc_strict_float(max_shear_cos, "max_shear_cos", non_negative=True)
    if shear_tol >= 1.0:
        raise DicomError(f"max_shear_cos phải < 1.0, nhận {shear_tol}")

    headers = extract_dicom_slice_headers(headers_or_slices)
    n_slices = len(headers)

    iops: list[np.ndarray] = []
    ipps: list[np.ndarray] = []
    pss: list[np.ndarray] = []
    tilts: list[float] = []
    slopes: list[float] = []
    intercepts: list[float] = []
    has_rescale_list: list[bool] = []
    rescale_types: list[str | None] = []
    slice_modalities: list[str | None] = []
    slice_mfr_pairs: list[tuple[str | None, str | None]] = []

    max_ortho_err = 0.0
    for idx, hdr in enumerate(headers):
        prefix = f"slice[{idx}]"
        if hdr.get("ImagePositionPatient") is None:
            raise DicomError(f"{prefix}: thiếu ImagePositionPatient")
        if hdr.get("ImageOrientationPatient") is None:
            raise DicomError(f"{prefix}: thiếu ImageOrientationPatient")
        if hdr.get("PixelSpacing") is None:
            raise DicomError(f"{prefix}: thiếu PixelSpacing")

        ipp = _qc_strict_vec(hdr["ImagePositionPatient"], 3, f"{prefix}.ImagePositionPatient")
        iop = _qc_strict_vec(hdr["ImageOrientationPatient"], 6, f"{prefix}.ImageOrientationPatient")
        ps = _qc_strict_vec(hdr["PixelSpacing"], 2, f"{prefix}.PixelSpacing", strictly_positive=True)

        row_v, col_v = iop[:3], iop[3:]
        row_norm = float(np.linalg.norm(row_v))
        col_norm = float(np.linalg.norm(col_v))
        dot_rc = float(np.dot(row_v, col_v))
        ortho_err = max(abs(row_norm - 1.0), abs(col_norm - 1.0), abs(dot_rc))
        if not math.isfinite(ortho_err) or ortho_err > ortho_tol:
            raise DicomError(
                f"{prefix}: ImageOrientationPatient không trực chuẩn (sai số={ortho_err:.4g} > {ortho_tol:.4g})"
            )
        max_ortho_err = max(max_ortho_err, ortho_err)

        raw_tilt = hdr.get("GantryDetectorTilt")
        if raw_tilt is None:
            tilt_val = 0.0
        else:
            tilt_val = _qc_strict_float(raw_tilt, f"{prefix}.GantryDetectorTilt")
            if abs(tilt_val) >= 90.0:
                raise DicomError(f"{prefix}: GantryDetectorTilt={tilt_val}° ngoài miền hợp lệ")
            if abs(tilt_val) > tilt_tol:
                raise DicomError(
                    f"{prefix}: từ chối gantry tilt |{tilt_val:.3f}°| > {tilt_tol:.3f}°"
                )

        raw_slope = hdr.get("RescaleSlope")
        raw_icpt = hdr.get("RescaleIntercept")
        slope_val = 1.0 if raw_slope is None else _qc_strict_float(
            raw_slope, f"{prefix}.RescaleSlope", strictly_positive=True
        )
        icpt_val = 0.0 if raw_icpt is None else _qc_strict_float(
            raw_icpt, f"{prefix}.RescaleIntercept"
        )
        raw_rt = _qc_strict_opt_str(hdr.get("RescaleType"), f"{prefix}.RescaleType")
        raw_mod = _qc_strict_opt_str(hdr.get("Modality"), f"{prefix}.Modality")
        raw_mfr = _qc_strict_opt_str(hdr.get("Manufacturer"), f"{prefix}.Manufacturer")
        raw_mdl = _qc_strict_opt_str(hdr.get("ManufacturerModelName"), f"{prefix}.ManufacturerModelName")

        slice_modalities.append(raw_mod.strip() if (raw_mod is not None and raw_mod.strip()) else None)
        slice_mfr_pairs.append((
            raw_mfr.strip() if (raw_mfr is not None and raw_mfr.strip()) else None,
            raw_mdl.strip() if (raw_mdl is not None and raw_mdl.strip()) else None,
        ))
        try:
            detect_cbct_vendor_family(raw_mfr, raw_mdl)
        except BoneQualityError as exc:
            raise DicomError(str(exc)) from exc

        ipps.append(ipp)
        iops.append(iop)
        pss.append(ps)
        tilts.append(tilt_val)
        slopes.append(slope_val)
        intercepts.append(icpt_val)
        has_rescale_list.append(raw_slope is not None and raw_icpt is not None)
        rescale_types.append(raw_rt.strip() if (raw_rt is not None and raw_rt.strip()) else None)

    # Permutation-invariant pairwise max spread checks for IOP and PixelSpacing
    iop_arr = np.asarray(iops, dtype=np.float64)
    iop_spread = float(np.max(np.max(iop_arr, axis=0) - np.min(iop_arr, axis=0)))
    if not math.isfinite(iop_spread) or iop_spread > ortho_tol:
        raise DicomError(
            f"ImageOrientationPatient không đồng nhất giữa các lát (độ lệch tối đa={iop_spread:.4g} > {ortho_tol:.4g})"
        )

    ps_arr = np.asarray(pss, dtype=np.float64)
    ps_min = np.min(ps_arr, axis=0)
    ps_max = np.max(ps_arr, axis=0)
    if not np.all(ps_max - ps_min <= 1e-8 + 1e-5 * ps_min):
        raise DicomError("PixelSpacing không đồng nhất giữa các lát")

    if max(tilts) - min(tilts) > 1e-3:
        raise DicomError("GantryDetectorTilt không đồng nhất giữa các lát")
    gantry_tilt_deg = float(max(tilts, key=lambda t: (abs(t), t)))

    present_mods = [m for m in slice_modalities if m is not None]
    if present_mods:
        norm_mods = {m.upper() for m in present_mods}
        if len(norm_mods) > 1:
            raise DicomError("Modality không đồng nhất giữa các lát cắt trong cùng series")
        if all(m is not None for m in slice_modalities):
            effective_modality = present_mods[0]
        elif any(_is_cbct_modality_text(m) for m in present_mods):
            effective_modality = "CBCT"
        else:
            # Fail closed: missing Modality on any slice cannot certify HU_calibrated_CT
            effective_modality = ""
    else:
        effective_modality = ""

    # Bit-exact permutation-invariant reference IOP & PixelSpacing via coordinate-wise median
    iop_ref = np.median(iop_arr, axis=0)
    ps_ref = np.median(ps_arr, axis=0)

    # Orthonormal right-handed basis (r_u, c_u, n_u = cross(r_u, c_u))
    r_u = iop_ref[:3] / float(np.linalg.norm(iop_ref[:3]))
    c_proj = iop_ref[3:] - float(np.dot(iop_ref[3:], r_u)) * r_u
    c_norm = float(np.linalg.norm(c_proj))
    if not math.isfinite(c_norm) or c_norm <= 1e-6:
        raise DicomError("Hướng hàng/cột trong ImageOrientationPatient suy biến")
    c_u = c_proj / c_norm
    n_u = np.cross(r_u, c_u)
    n_norm = float(np.linalg.norm(n_u))
    if not math.isfinite(n_norm) or n_norm <= 1e-6:
        raise DicomError("Không tính được pháp tuyến lát hợp lệ từ cross(row, col)")
    n_u = n_u / n_norm

    rot4 = np.eye(4, dtype=np.float64)
    rot4[:3, 0] = r_u
    rot4[:3, 1] = c_u
    rot4[:3, 2] = n_u
    try:
        assert_rigid(rot4, name="dicom_orientation_lps")
    except FrameError as exc:
        raise DicomError(str(exc)) from exc
    rot_det = float(np.linalg.det(rot4[:3, :3]))
    if rot_det <= 0.999:
        raise DicomError(f"Cơ sở hướng lát không thuận tay phải (det={rot_det:.6f})")

    # Project IPP along slice normal n_u using permutation-invariant median origin to avoid cancellation
    pos = np.asarray(ipps, dtype=np.float64)
    pos_ref = np.median(pos, axis=0)
    rel_proj = (pos - pos_ref) @ n_u
    order_arr = np.argsort(rel_proj, kind="stable")
    slice_order = tuple(int(i) for i in order_arr)
    pos_sorted = pos[order_arr]

    step_vecs = np.diff(pos_sorted, axis=0)
    dz_steps = step_vecs @ n_u
    if not np.all(np.isfinite(dz_steps)) or np.any(dz_steps <= 1e-6):
        raise DicomError("Phát hiện lát cắt trùng vị trí hoặc khoảng cách lát <= 0 mm")

    median_dz = float(np.median(dz_steps))
    if not math.isfinite(median_dz) or median_dz <= 1e-6:
        raise DicomError("Khoảng cách lát trung vị không hợp lệ")
    rel_jitters = np.abs(dz_steps - median_dz) / median_dz
    spacing_rel_jitter = float(np.max(rel_jitters))
    if not math.isfinite(spacing_rel_jitter) or spacing_rel_jitter > sp_tol:
        raise DicomError(
            f"Khoảng cách lát không đồng đều (dao động tương đối {spacing_rel_jitter:.4g} > {sp_tol:.4g}, "
            f"min={float(dz_steps.min()):.4f} mm, max={float(dz_steps.max()):.4f} mm)"
        )

    transverse = step_vecs - np.outer(dz_steps, n_u)
    t_norms = np.linalg.norm(transverse, axis=1)
    shear_ratios = t_norms / dz_steps
    observed_shear = float(np.max(shear_ratios))
    if not math.isfinite(observed_shear) or observed_shear > shear_tol:
        raise DicomError(
            f"Phát hiện biến dạng trượt (shear/oblique stack): tỷ số lệch ngang/bước lát "
            f"{observed_shear:.4g} > {shear_tol:.4g}"
        )

    rel_sorted = pos_sorted - pos_sorted[0]
    lat_all = rel_sorted - np.outer(rel_sorted @ n_u, n_u)
    max_lateral_drift_mm = float(np.max(np.linalg.norm(lat_all, axis=1)))
    if not math.isfinite(max_lateral_drift_mm):
        raise DicomError("Độ lệch ngang giữa các lát không hữu hạn")

    # PixelSpacing in DICOM is [row_spacing (dy), col_spacing (dx)]
    sy, sx = float(ps_ref[0]), float(ps_ref[1])
    sz = median_dz
    affine = np.eye(4, dtype=np.float64)
    affine[:3, 0] = r_u * sx
    affine[:3, 1] = c_u * sy
    affine[:3, 2] = n_u * sz
    affine[:3, 3] = pos_sorted[0]
    affine_det = float(np.linalg.det(affine[:3, :3]))
    if not math.isfinite(affine_det) or affine_det <= 0.0:
        raise DicomError(f"Affine voxel->LPS không thuận tay phải (det={affine_det:.6g})")

    rescale_present_all = all(has_rescale_list)
    unique_rts = {rt for rt in rescale_types if rt is not None}
    if rescale_present_all and len(unique_rts) == 1 and all(rt is not None for rt in rescale_types):
        effective_rt: str | None = rescale_types[0]
    else:
        effective_rt = None

    # Order-independent per-slice vendor & F06 calibration reduction (shared with load_series)
    _vfam, cal = _reduce_series_vendor_and_calibration(
        slice_mfr_pairs,
        modality=effective_modality,
        rescale_type=effective_rt,
        rescale_slope=float(min(slopes)),
        rescale_intercept=float(min(intercepts)),
    )
    unique_rescale_pairs = tuple(
        sorted({(float(s), float(ic)) for s, ic in zip(slopes, intercepts)})
    )

    identity_order = tuple(range(n_slices))
    reversed_order = tuple(range(n_slices - 1, -1, -1))

    return DicomGeometryQC(
        n_slices=n_slices,
        spacing_mm=(sx, sy, sz),
        origin_lps_mm=(float(pos_sorted[0, 0]), float(pos_sorted[0, 1]), float(pos_sorted[0, 2])),
        row_dir_lps=(float(r_u[0]), float(r_u[1]), float(r_u[2])),
        col_dir_lps=(float(c_u[0]), float(c_u[1]), float(c_u[2])),
        slice_normal_lps=(float(n_u[0]), float(n_u[1]), float(n_u[2])),
        affine=affine,
        affine_det=affine_det,
        rotation_det=rot_det,
        orthonormality_error=max_ortho_err,
        gantry_tilt_deg=gantry_tilt_deg,
        max_shear_cos=observed_shear,
        max_lateral_drift_mm=max_lateral_drift_mm,
        spacing_rel_jitter=spacing_rel_jitter,
        slice_order=slice_order,
        was_reordered=(slice_order != identity_order),
        was_reversed=(slice_order == reversed_order),
        rescale_slope_min=float(min(slopes)),
        rescale_slope_max=float(max(slopes)),
        rescale_intercept_min=float(min(intercepts)),
        rescale_intercept_max=float(max(intercepts)),
        rescale_present_all_slices=rescale_present_all,
        modality=cal.modality,
        rescale_type=cal.rescale_type,
        vendor_family=cal.vendor_family,
        intensity_unit=cal.intensity_unit,
        allows_misch_hu_classification=cal.allows_misch_hu_classification,
        requires_cbct_gv_disclaimer=cal.requires_cbct_gv_disclaimer,
        calibration_reason_code=cal.reason_code,
        right_handed_lps=True,
        review_status="draft_ai",
        requires_doctor_confirmation=True,
        rescale_pairs=unique_rescale_pairs,
    )
