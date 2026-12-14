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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError


class IngestError(Exception):
    """Volume không đủ điều kiện đo — fail closed."""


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
        arr = np.array([float(x) for x in value], float)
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
    try:
        slope = 1.0 if s is None else float(s)
        icpt = 0.0 if b is None else float(b)
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"{name}: RescaleSlope/Intercept không phải số ({e})") from e
    if not (math.isfinite(slope) and math.isfinite(icpt)) or slope == 0.0:
        raise IngestError(f"{name}: RescaleSlope/Intercept không hợp lệ (slope={slope}, intercept={icpt})")
    rtype = None if t is None else str(t).strip().upper() or None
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
            "photometric_interpretation": fmt.photometric,
            "display_inverted": fmt.photometric == "MONOCHROME1",   # chỉ cho UI; giá trị đo không đảo
            "bits_allocated": fmt.bits_alloc,
            "bits_stored": fmt.bits_stored,
            "pixel_representation": fmt.pixrep,
            "rescale": {
                "present_on_all_slices": rescale_all,
                "slope_min": float(min(slopes)), "slope_max": float(max(slopes)),
                "intercept_min": float(min(icpts)), "intercept_max": float(max(icpts)),
                "varies_per_slice": bool(min(slopes) != max(slopes) or min(icpts) != max(icpts)),
                "rescale_type": [t for t in rtypes if t] or None,
            },
            "intensity_unit": unit,
            "intensity_unit_basis": basis,
            "n_series_in_folder": len(infos),
            "n_files_scanned": n_scanned,
            "skipped_files": skipped,
            "n_skipped_files": len(skipped),
            "series_subdirs": [{"is_root": d == ".", "path_sha256": _path_digest(d, salt)} for d in reldirs],
            "headerless_files_accepted": n_forced,
            "synthetic_marker": bool(synthetic),
        },
    )
