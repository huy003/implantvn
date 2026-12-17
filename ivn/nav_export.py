"""K22 - xuất/đọc kế hoạch navigation TRUNG LẬP (JSON có schema version), RESEARCH ONLY.

NGHIÊN CỨU, KHÔNG DÙNG ĐỂ DẪN ĐƯỜNG PHẪU THUẬT. Không tái tạo định dạng độc quyền (XNav/Navident/...): đây là
định dạng của ImplantVN, tự mô tả, để một công cụ khác (hoặc người) đọc lại và kiểm tra.

Quy ước (khai báo trong file, và đọc lại bị kiểm):
- Hệ tọa độ ``CBCT_LPS``, đơn vị mm (``ivn.frames``); tay phải. File ghi RAS hoặc đơn vị khác -> từ chối.
- Mỗi implant: ``platform_lps`` (tâm mặt nền, đầu coronal) và ``apex_lps`` (chóp); trục đơn vị
  ``axis_lps = (apex - platform) / |apex - platform|`` (platform -> apex, cùng ``ImplantPlan``).
- ``matrix_4x4`` (hàng chính, ánh xạ tọa độ cục bộ implant -> CBCT_LPS): các CỘT là (x, y, z, t) với z = axis_lps,
  y = hướng vuông góc z (mặc định chọn tất định từ ``y_hint``), x = y × z (nên x × y = z, tay phải, det = +1),
  t = platform. Cột là trực chuẩn.
- Hash thể tích nguồn: SHA-256 của (dtype, shape, byte C-liền) của mảng voxel — KHÔNG chứa dữ liệu bệnh nhân,
  không tên/ID/ngày. Trường ảnh chỉ là whitelist kỹ thuật.
- Provenance + nhãn RESEARCH ONLY + ``approval = "not_approved"`` bất biến (AI không bao giờ duyệt; AGENTS.md luật 7).

Fail closed (``NavExportError``) khi ghi và khi đọc: NaN/Inf, ma trận không trực chuẩn / det != +1 / x != y × z /
cột z != axis / t != platform, axis != chuẩn hóa(apex - platform), length_mm != |apex - platform|, hệ tọa độ hoặc
đơn vị sai, FDI không hợp lệ, khóa lạ, phiên bản schema lạ, trùng id/FDI.

Dung sai số học (``NavTolerances``) là dung sai làm tròn số thực, KHÔNG phải ngưỡng lâm sàng.
Đọc lại -> ghi lại là bit-identical (JSON float64 repr khứ hồi chính xác; thứ tự khóa cố định).

P-02 (G02/G05, K22 §3, §8): thêm đường xuất kiểu XNav NGHIÊN CỨU (``xnav_*``): hoán trục C = M·B đã giải mã, bảng FDI -> Universal,
bộ mã hóa protobuf wire (stdlib) cho các trường ĐÃ giải mã, và đóng gói tar (ustar) KHÔNG mã hóa. Trường/bước chưa giải mã
bị từ chối rõ ràng (``XNavUndecodedError``), không đoán. Mọi đầu ra gắn nhãn RESEARCH ONLY.

V2-13: ``gpi_dumps`` / ``gpi_loads`` đối chiếu cổ và chóp theo marker trên dữ liệu tổng hợp.
Schema nghiên cứu riêng của ImplantVN. Không suy ra frame CT của hãng hoặc hiệu chuẩn thiết bị.

Python 3.9, numpy; không GPU.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import re
import struct
import tarfile
import io
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ivn import frames
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

SCHEMA_NAME = "implantvn.nav_plan"
SCHEMA_VERSION = "1.0.0"
RESEARCH_LABEL = "RESEARCH ONLY - NOT FOR CLINICAL USE"
COORDINATE_SYSTEM = "CBCT_LPS"
UNIT = "mm"
GENERATOR = "ivn.nav_export"

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_TOP_KEYS = {"schema", "schema_version", "label", "coordinate_system", "unit", "handedness", "image", "implants",
             "provenance"}
_IMAGE_KEYS = {"modality", "volume_sha256", "shape_ijk", "spacing_mm", "origin_lps_mm", "direction_lps"}
_IMPLANT_KEYS = {"id", "fdi", "platform_lps", "apex_lps", "axis_lps", "matrix_4x4", "length_mm", "diameter_mm",
                 "manufacturer", "model", "drill", "sleeve"}
_DRILL_KEYS = {"diameter_mm", "length_mm", "depth_from_platform_mm"}
_SLEEVE_KEYS = {"inner_diameter_mm", "outer_diameter_mm", "height_mm", "offset_from_platform_mm"}
_PROV_KEYS = {"generator", "generator_version", "created_utc", "source", "approval"}
_PERMANENT_FDI = frozenset(q * 10 + n for q in (1, 2, 3, 4) for n in range(1, 9))


class NavExportError(ValueError):
    """Dữ liệu kế hoạch navigation không hợp lệ (fail closed)."""


@dataclass(frozen=True)
class NavTolerances:
    """Dung sai làm tròn số thực (không lâm sàng)."""

    ortho: float = 1e-9        # |R^T R - I|, |x - y×z|, |z - axis|, |det - 1|
    axis: float = 1e-9         # |axis - chuẩn hóa(apex - platform)|
    translation_mm: float = 1e-9
    length_mm: float = 1e-6    # |length_mm - |apex - platform||

    def __post_init__(self) -> None:
        _tol(self.ortho, "tol.ortho", max_val=0.1)
        _tol(self.axis, "tol.axis", max_val=0.1)
        _tol(self.translation_mm, "tol.translation_mm", max_val=1.0)
        _tol(self.length_mm, "tol.length_mm", max_val=1.0)


@dataclass(frozen=True)
class NavImage:
    volume_sha256: str
    modality: Optional[str] = None
    shape_ijk: Optional[Tuple[int, int, int]] = None
    spacing_mm: Optional[Tuple[float, float, float]] = None
    origin_lps_mm: Optional[Tuple[float, float, float]] = None
    direction_lps: Optional[Tuple[Tuple[float, ...], ...]] = None


@dataclass(frozen=True)
class NavImplant:
    id: str
    fdi: int
    platform_lps: Tuple[float, float, float]
    apex_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    matrix_4x4: Tuple[Tuple[float, ...], ...]
    length_mm: float
    diameter_mm: float
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    drill: Optional[Dict[str, float]] = None
    sleeve: Optional[Dict[str, float]] = None


@dataclass(frozen=True)
class NavPlan:
    image: NavImage
    implants: Tuple[NavImplant, ...]
    provenance: Dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ helpers


def _fail(msg: str) -> "NavExportError":
    return NavExportError(msg)


def _frame_guard(fn: Any) -> Any:
    """V2-66 (Carbon/Sonnet P2): frames/float64 failures are an export failure, never a raw FrameError."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except NavExportError:
            raise
        except (frames.FrameError, OverflowError, FloatingPointError, np.linalg.LinAlgError) as exc:
            raise _fail(f"{fn.__name__}: {exc}") from exc

    return wrapper


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _num(x: Any, name: str, *, positive: bool = False) -> float:
    if not _is_num(x):
        raise _fail(f"{name}: {x!r} phải là số")
    try:
        v = float(x)
    except OverflowError as exc:
        raise _fail(f"{name}: ngoài miền float64") from exc
    if not math.isfinite(v):
        raise _fail(f"{name}: NaN/Inf")
    if positive and v <= 0.0:
        raise _fail(f"{name}: phải > 0")
    return v


def _float_array(x: Any, name: str) -> np.ndarray:
    """Mảng float64 từ đầu vào KHÔNG ép kiểu ngầm: từ chối bool/chuỗi/phức (kể cả lẫn trong list số)."""
    try:
        arr = x if isinstance(x, np.ndarray) else np.asarray(x, dtype=object)
        if arr.dtype.kind == "O":
            if not all(_is_num(v) for v in arr.ravel()):
                raise _fail(f"{name}: chỉ nhận số thực (không bool/chuỗi)")
        elif arr.dtype.kind not in "iuf":
            raise _fail(f"{name}: chỉ nhận số thực (không bool/chuỗi), nhận dtype {arr.dtype}")
        return arr.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _fail(f"{name}: cần ma trận số hữu hạn") from exc


def _vec3(x: Any, name: str) -> Tuple[float, float, float]:
    try:
        seq = list(x)
    except TypeError as exc:
        raise _fail(f"{name}: cần 3 số") from exc
    if len(seq) != 3:
        raise _fail(f"{name}: cần 3 số")
    return (_num(seq[0], name), _num(seq[1], name), _num(seq[2], name))


def _tol(x: Any, name: str, *, allow_zero: bool = True, max_val: Optional[float] = None) -> float:
    if not _is_num(x):
        raise _fail(f"{name}: phải là số thực không âm hữu hạn (không bool)")
    try:
        v = float(x)
    except OverflowError as exc:
        raise _fail(f"{name}: ngoài miền float64") from exc
    if not math.isfinite(v) or (v < 0.0 if allow_zero else v <= 0.0):
        raise _fail(f"{name}: dung sai phải hữu hạn và {'>= 0' if allow_zero else '> 0'}")
    if max_val is not None and v > max_val:
        raise _fail(f"{name}: dung sai vượt giới hạn an toàn {max_val:g}")
    return v


def _safe_unit(v: np.ndarray, name: str) -> np.ndarray:
    """Chuẩn hóa vector 3D bằng chia max-abs trước để không tràn float64 ở biên độ 1e200."""
    if not np.all(np.isfinite(v)):
        raise _fail(f"{name}: chứa NaN/Inf")
    m = float(np.max(np.abs(v)))
    if not math.isfinite(m) or m <= 1e-12:
        raise _fail(f"{name}: vector 0/không hữu hạn")
    s = v / m
    n = float(np.linalg.norm(s))
    if not math.isfinite(n) or n <= 0.0:
        raise _fail(f"{name}: vector 0/không hữu hạn")
    u = s / n
    if not np.all(np.isfinite(u)):
        raise _fail(f"{name}: chuẩn hóa không hữu hạn")
    return u


def _safe_norm(v: np.ndarray, name: str) -> float:
    if not np.all(np.isfinite(v)):
        raise _fail(f"{name}: chứa NaN/Inf")
    m = float(np.max(np.abs(v)))
    if not math.isfinite(m):
        raise _fail(f"{name}: tràn miền float64")
    if m == 0.0:
        return 0.0
    n = m * float(np.linalg.norm(v / m))
    if not math.isfinite(n):
        raise _fail(f"{name}: độ dài vượt miền float64")
    return n


_NAV_RAW_DICOM_GROUP_TAG_RE = re.compile(
    r"(?:\(\s*00(?:08|10|20|32|38|40)\s*,\s*[0-9a-fA-F]{4}\s*\)"
    r"|(?<![0-9a-fA-F])00(?:08|10|20|32|38|40)\s*,\s*[0-9a-fA-F]{4}(?![0-9a-fA-F])"
    r"|(?<![0-9a-fA-F])00(?:08|10|20|32|38|40)[0-9a-fA-F]{4}(?![0-9a-fA-F]))"
)
_NAV_EXTRA_DICOM_WORKFLOW_RE = re.compile(
    r"(?:requested[\s_.-]*procedure[\s_.-]*(?:id|description|comments?)"
    r"|admission[\s_.-]*id|issuer[\s_.-]*of[\s_.-]*admission[\s_.-]*id"
    r"|sop[\s_.-]*instance[\s_.-]*uid|frame[\s_.-]*of[\s_.-]*reference[\s_.-]*uid"
    r"|attending[\s_.-]*physician|scheduled[\s_.-]*procedure[\s_.-]*step[\s_.-]*id"
    r"|performed[\s_.-]*procedure[\s_.-]*step[\s_.-]*id)",
    re.IGNORECASE,
)
_NAV_F06_SEP = r"[\s_.,:;|\-+*/=^~!#?\u00b7\u22c5\u2022\u2027\u2010-\u2015\u2212]"
_NAV_EXTRA_F06_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z])(?:hu|gv)(?:val(?:ue)?s?|mean|min|max|std|median|raw|cal(?:ibrated)?|unit|density|scale|score|map)\d*"
    r"|(?:^|[^A-Za-z])(?:hu|gv)[\s_.-]*\d+"
    r"|(?<![A-Za-z])h" + _NAV_F06_SEP + r"{0,3}u(?![A-Za-z])"
    r"|(?<![A-Za-z])g" + _NAV_F06_SEP + r"{0,3}v(?![A-Za-z])"
    r"|(?<![A-Za-z])d" + _NAV_F06_SEP + r"{1,3}[1-5](?![A-Za-z0-9])"
    r")",
    re.IGNORECASE,
)
_NAV_EXTRA_VN_F06_COMPACT_RE = re.compile(
    r"(?:giatrixam|damdoxuong|dodamxuong|matdoxuong|giatrimauxam|thangxam)"
)
_NAV_IPA_SMALLCAP_MAP = str.maketrans(
    {
        "\u029c": "h",
        "\u1d1c": "u",
        "\u0262": "g",
        "\u1d20": "v",
        "\u1d05": "d",
        "\u1d00": "a",
        "\u1d07": "e",
        "\u1d0d": "m",
        "\u1d0f": "o",
        "\u1d18": "p",
        "\u1d1b": "t",
        "\u026a": "i",
        "\u0280": "r",
        "\u0299": "b",
        "\u1d04": "c",
        "\u1d0b": "k",
        "\u1d0c": "l",
        "\u0274": "n",
        "\ua731": "s",
        "\u1d22": "z",
    }
)
# Match Windows drive references (C:\..., D:/..., C:file, C:) while preserving Unicode
# Vietnamese/clinical colon labels ("Hàm dưới: răng 46", "Site A: tooth 46").
_NAV_WIN_DRIVE_RE = re.compile(r"(?<!\w)[A-Za-z]:(?![ \t]+\S)")
_NAV_PROSE_LETTER_COLON_RE = re.compile(r"(?<!\w)([A-Za-z]):([ \t]+)")
_NAV_FORBIDDEN_LIT_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|inf|infinity|true|false)(?![A-Za-z0-9_])", re.IGNORECASE)
_NAV_CLEAN_D_WORDS = frozenset(
    {
        "id", "uid", "fid", "cid", "mid", "pid", "rid", "sid", "tid", "bid", "oid", "vid", "wid",
        "cad", "quad", "mand", "grid", "mod", "std", "med", "rad", "end", "bed", "rod", "pod",
        "pad", "lid", "head", "band", "hand", "land", "load", "lead", "read", "seed", "feed",
        "field", "build", "guided", "drilled", "planned", "verified", "aligned", "merged",
        "closed", "fixed", "fitted", "loaded", "saved", "milled", "printed", "seated", "placed",
        "scanned", "trimmed", "cropped", "clipped", "rotated", "shifted", "scaled", "indexed",
        "ordered", "sorted", "paired", "linked", "mapped", "locked", "signed", "staged",
        "tested", "checked", "audited", "blocked", "passed", "failed", "nested", "marked",
    }
)
_NAV_CLEAN_D_ATTACHED_RE = re.compile(r"(?<![A-Za-z])([A-Za-z]+)([Dd])([1-5])(?![A-Za-z0-9])")


def _rewrite_clean_d_words_for_guard(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        stem_d = (m.group(1) + m.group(2)).lower()
        if stem_d in _NAV_CLEAN_D_WORDS or any(
            stem_d.endswith(sfx)
            for sfx in ("guided", "drilled", "planned", "verified", "aligned", "merged", "closed", "fixed", "fitted", "loaded", "milled", "printed", "seated", "placed", "scanned", "quad", "mand", "grid", "cad")
        ):
            return f"{m.group(1)}{m.group(2)}_{m.group(3)}"
        return m.group(0)

    return _NAV_CLEAN_D_ATTACHED_RE.sub(_repl, text)


def _fold_nav_text(text: str) -> str:
    mapped = text.translate(_NAV_IPA_SMALLCAP_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfd = unicodedata.normalize("NFD", nfkc)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    return no_marks.replace("\u0111", "d").replace("\u0110", "D")


def _validate_clean_nav_str(
    value: Any,
    name: str,
    *,
    ascii_only: bool = False,
    max_len: int = 128,
    allow_iso_utc: bool = False,
) -> str:
    """Zero-echo PHI / DICOM PS3.15 / F06 identifier guard backed by canonical ``ivn.phi_f06_guard``."""
    if type(value) is not str:
        raise _fail(f"{name}: phải là chuỗi str thuần (từ chối lớp con)")
    if not value or value != value.strip() or len(value) > max_len:
        raise _fail(f"{name}: chuỗi rỗng, dư khoảng trắng hoặc vượt {max_len} ký tự")
    if _NAV_WIN_DRIVE_RE.search(value) is not None:
        raise _fail(f"{name} bị từ chối: vi phạm quy tắc bảo vệ PHI/DICOM/F06 (0 PHI echo)")
    scan_val = _rewrite_clean_d_words_for_guard(value)
    if not allow_iso_utc:
        scan_val = _NAV_PROSE_LETTER_COLON_RE.sub(r"\1 - ", scan_val)
    try:
        validate_clean_identifier(
            scan_val,
            field_name=name,
            ascii_only=ascii_only,
            max_len=max_len + 32,
            allow_iso_utc=allow_iso_utc,
        )
    except PhiF06GuardError:
        raise _fail(f"{name} bị từ chối: vi phạm quy tắc bảo vệ PHI/DICOM/F06 (0 PHI echo)") from None
    folded = _fold_nav_text(value)
    compact = re.sub(r"[^a-z0-9]+", "", folded.lower())
    if (
        _NAV_RAW_DICOM_GROUP_TAG_RE.search(value) is not None
        or _NAV_RAW_DICOM_GROUP_TAG_RE.search(folded) is not None
        or _NAV_EXTRA_DICOM_WORKFLOW_RE.search(value) is not None
        or _NAV_EXTRA_DICOM_WORKFLOW_RE.search(folded) is not None
        or _NAV_EXTRA_DICOM_WORKFLOW_RE.search(compact) is not None
        or _NAV_EXTRA_F06_RE.search(value) is not None
        or _NAV_EXTRA_F06_RE.search(folded) is not None
        or _NAV_EXTRA_VN_F06_COMPACT_RE.search(compact) is not None
        or _NAV_WIN_DRIVE_RE.search(folded) is not None
        or _NAV_FORBIDDEN_LIT_RE.search(value) is not None
        or _NAV_FORBIDDEN_LIT_RE.search(folded) is not None
    ):
        raise _fail(f"{name} bị từ chối: vi phạm quy tắc bảo vệ PHI/DICOM/F06 (0 PHI echo)")
    return value


def _str(x: Any, name: str) -> str:
    if not isinstance(x, str) or not x or len(x) > 128 or any(ord(c) < 32 for c in x):
        raise _fail(f"{name}: cần chuỗi không rỗng, <= 128 ký tự, không ký tự điều khiển")
    return x


def validate_fdi(fdi: Any) -> int:
    """FDI răng vĩnh viễn 11-18, 21-28, 31-38, 41-48. Không nhận 0, None, bool, số thực lẻ."""
    if isinstance(fdi, (bool, np.bool_)) or not isinstance(fdi, (int, np.integer)):
        raise _fail(f"fdi: {fdi!r} phải là số nguyên")
    v = int(fdi)
    if v not in _PERMANENT_FDI:
        raise _fail(f"fdi: {v} không phải FDI răng vĩnh viễn hợp lệ")
    return v


def volume_sha256(volume: Any) -> str:
    """SHA-256 của mảng voxel (dtype + shape + byte C-liền). Không chứa metadata bệnh nhân."""
    a = np.ascontiguousarray(np.asarray(volume))
    if a.dtype.kind not in "iuf" or a.ndim != 3 or a.size == 0:
        raise _fail("volume: cần mảng 3D số không rỗng")
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{','.join(str(s) for s in a.shape)}|".encode("ascii"))
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def implant_matrix(platform_lps: Any, axis_lps: Any, y_hint: Any = None) -> np.ndarray:
    """Ma trận 4x4 (cột x, y, z, t): z = trục, y ⟂ z (từ ``y_hint``), x = y × z, t = platform."""
    p = np.asarray(_vec3(platform_lps, "platform_lps"), float)
    z = _safe_unit(np.asarray(_vec3(axis_lps, "axis_lps"), float), "axis_lps")
    if y_hint is None:
        y_hint = (0.0, 1.0, 0.0) if abs(z[1]) < 0.9 else (1.0, 0.0, 0.0)
    h = _safe_unit(np.asarray(_vec3(y_hint, "y_hint"), float), "y_hint")
    y = h - float(h @ z) * z
    ny = _safe_norm(y, "y_hint")
    if ny <= 1e-9:
        raise _fail("y_hint song song trục implant")
    y = y / ny
    x = _safe_unit(np.cross(y, z), "implant_matrix.x")
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, p
    if not np.all(np.isfinite(m)):
        raise _fail("implant_matrix: ma trận không hữu hạn")
    return m


def _mat4(x: Any, name: str) -> Tuple[Tuple[float, ...], ...]:
    try:
        rows = [list(r) for r in x]
    except TypeError as exc:
        raise _fail(f"{name}: cần 4x4") from exc
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise _fail(f"{name}: cần 4x4")
    return tuple(tuple(_num(v, name) for v in r) for r in rows)


def _check_implant(im: NavImplant, tol: NavTolerances) -> None:
    # NavPlan cũng có thể được dựng trực tiếp, không qua make_implant hoặc loads.
    if type(tol) is not NavTolerances:
        raise _fail("tol phải là NavTolerances thuần")
    t_ortho = _tol(tol.ortho, "tol.ortho", max_val=0.1)
    t_axis = _tol(tol.axis, "tol.axis", max_val=0.1)
    t_trans = _tol(tol.translation_mm, "tol.translation_mm", max_val=1.0)
    t_len = _tol(tol.length_mm, "tol.length_mm", max_val=1.0)
    _validate_clean_nav_str(im.id, "id")
    if im.manufacturer is not None:
        _validate_clean_nav_str(im.manufacturer, "manufacturer")
    if im.model is not None:
        _validate_clean_nav_str(im.model, "model")
    p = np.asarray(_vec3(im.platform_lps, "platform_lps"))
    a = np.asarray(_vec3(im.apex_lps, "apex_lps"))
    z = np.asarray(_vec3(im.axis_lps, "axis_lps"))
    _num(im.diameter_mm, "diameter_mm", positive=True)
    length = _num(im.length_mm, "length_mm", positive=True)
    d = a - p
    n = _safe_norm(d, "apex - platform")
    if n <= 1e-9:
        raise _fail(f"implant {im.id}: platform trùng apex")
    z_norm = _safe_norm(z, "axis_lps")
    if abs(z_norm - 1.0) > t_axis:
        raise _fail(f"implant {im.id}: axis không đơn vị")
    if float(np.max(np.abs(z - d / n))) > t_axis:
        raise _fail(f"implant {im.id}: axis != chuẩn hóa(apex - platform)")
    if abs(length - n) > t_len:
        raise _fail(f"implant {im.id}: length_mm {im.length_mm} != |apex - platform| {n}")
    m = np.asarray(_mat4(im.matrix_4x4, "matrix_4x4"))
    if not np.allclose(m[3], [0, 0, 0, 1], atol=0.0, rtol=0.0):
        raise _fail(f"implant {im.id}: hàng cuối ma trận phải là (0,0,0,1)")
    R = m[:3, :3]
    if float(np.max(np.abs(R.T @ R - np.eye(3)))) > t_ortho:
        raise _fail(f"implant {im.id}: ma trận không trực chuẩn")
    det = float(np.linalg.det(R))
    if abs(det - 1.0) > t_ortho:
        raise _fail(f"implant {im.id}: det = {det!r} != +1 (phản chiếu hoặc scale)")
    cx, cy, cz = R[:, 0], R[:, 1], R[:, 2]
    if float(np.max(np.abs(cx - np.cross(cy, cz)))) > t_ortho:
        raise _fail(f"implant {im.id}: x != y × z")
    if float(np.max(np.abs(cz - z))) > t_ortho:
        raise _fail(f"implant {im.id}: cột z != axis")
    if float(np.max(np.abs(m[:3, 3] - p))) > t_trans:
        raise _fail(f"implant {im.id}: tịnh tiến != platform")
    if im.drill is not None:
        _opt_dict(im.drill, _DRILL_KEYS, "drill", ("diameter_mm",))
    if im.sleeve is not None:
        slv = _opt_dict(im.sleeve, _SLEEVE_KEYS, "sleeve", ("inner_diameter_mm", "outer_diameter_mm", "height_mm"))
        assert slv is not None
        if not slv["outer_diameter_mm"] > slv["inner_diameter_mm"]:
            raise _fail(f"implant {im.id}: sleeve outer_diameter_mm phải > inner_diameter_mm")
    try:
        frames.assert_rigid(m, name=f"implant {im.id}")
    except frames.FrameError as exc:
        raise _fail(str(exc)) from exc


def _opt_dict(x: Any, keys: set, name: str, required: Sequence[str]) -> Optional[Dict[str, float]]:
    if x is None:
        return None
    if not isinstance(x, dict):
        raise _fail(f"{name}: cần object")
    extra = set(x) - keys
    if extra:
        raise _fail(f"{name}: khóa lạ {sorted(extra)}")
    for k in required:
        if k not in x:
            raise _fail(f"{name}: thiếu {k}")
    out = {}
    for k in sorted(x):
        out[k] = _num(x[k], f"{name}.{k}", positive=True)
    return out


# ------------------------------------------------------------------ build / export


def make_implant(*, id: str, fdi: int, platform_lps: Any, apex_lps: Any, diameter_mm: float,
                 length_mm: Optional[float] = None, manufacturer: Optional[str] = None, model: Optional[str] = None,
                 drill: Optional[Dict[str, float]] = None, sleeve: Optional[Dict[str, float]] = None,
                 y_hint: Any = None, tol: NavTolerances = NavTolerances()) -> NavImplant:
    """Tạo ``NavImplant`` nhất quán từ platform/apex (axis, ma trận, length suy ra). ``length_mm`` nếu cho phải khớp."""
    p = _vec3(platform_lps, "platform_lps")
    a = _vec3(apex_lps, "apex_lps")
    d = np.asarray(a) - np.asarray(p)
    n = _safe_norm(d, "apex - platform")
    if n <= 1e-9:
        raise _fail("platform trùng apex")
    axis = d / n
    ln = n if length_mm is None else _num(length_mm, "length_mm", positive=True)
    m = implant_matrix(p, axis, y_hint)
    im = NavImplant(
        id=_validate_clean_nav_str(id, "id"), fdi=validate_fdi(fdi), platform_lps=p, apex_lps=a,
        axis_lps=(float(axis[0]), float(axis[1]), float(axis[2])),
        matrix_4x4=tuple(tuple(float(v) for v in r) for r in m),
        length_mm=ln, diameter_mm=_num(diameter_mm, "diameter_mm", positive=True),
        manufacturer=None if manufacturer is None else _validate_clean_nav_str(manufacturer, "manufacturer"),
        model=None if model is None else _validate_clean_nav_str(model, "model"),
        drill=_opt_dict(drill, _DRILL_KEYS, "drill", ("diameter_mm",)),
        sleeve=_opt_dict(sleeve, _SLEEVE_KEYS, "sleeve", ("inner_diameter_mm", "outer_diameter_mm", "height_mm")),
    )
    _check_implant(im, tol)
    return im


def make_image(*, volume_sha256: str, modality: Optional[str] = None, shape_ijk: Any = None, spacing_mm: Any = None,
               origin_lps_mm: Any = None, direction_lps: Any = None) -> NavImage:
    if not isinstance(volume_sha256, str) or not _SHA_RE.match(volume_sha256):
        raise _fail("volume_sha256: cần 64 ký tự hex thường")
    shp = None
    if shape_ijk is not None:
        s = list(shape_ijk)
        if len(s) != 3 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0
                              for v in s):
            raise _fail("shape_ijk: cần 3 số nguyên dương")
        shp = (int(s[0]), int(s[1]), int(s[2]))
    sp = None if spacing_mm is None else _vec3(spacing_mm, "spacing_mm")
    if sp is not None and min(sp) <= 0:
        raise _fail("spacing_mm: phải > 0")
    org = None if origin_lps_mm is None else _vec3(origin_lps_mm, "origin_lps_mm")
    dirm = None
    if direction_lps is not None:
        rows = [list(r) for r in direction_lps]
        if len(rows) != 3 or any(len(r) != 3 for r in rows):
            raise _fail("direction_lps: cần 3x3")
        dirm = tuple(tuple(_num(v, "direction_lps") for v in r) for r in rows)
        D = np.asarray(dirm)
        if float(np.max(np.abs(D.T @ D - np.eye(3)))) > 1e-6 or abs(float(np.linalg.det(D)) - 1.0) > 1e-6:
            raise _fail("direction_lps: không phải ma trận xoay (trực chuẩn, det +1)")
    return NavImage(volume_sha256, None if modality is None else _validate_clean_nav_str(modality, "modality"), shp, sp, org, dirm)


def make_plan(image: NavImage, implants: Sequence[NavImplant], *, source: Optional[str] = None,
              created_utc: Optional[str] = None, generator_version: str = SCHEMA_VERSION,
              tol: NavTolerances = NavTolerances()) -> NavPlan:
    prov = {"generator": GENERATOR, "generator_version": _validate_clean_nav_str(generator_version, "generator_version"),
            "created_utc": None if created_utc is None else _validate_clean_nav_str(created_utc, "created_utc", allow_iso_utc=True),
            "source": None if source is None else _validate_clean_nav_str(source, "source"), "approval": "not_approved"}
    plan = NavPlan(image, tuple(implants), prov)
    _check_plan(plan, tol)
    return plan


def _check_plan(plan: NavPlan, tol: NavTolerances) -> None:
    if not isinstance(plan.image, NavImage) or not _SHA_RE.match(plan.image.volume_sha256):
        raise _fail("image: thiếu hash thể tích hợp lệ")
    if plan.image.modality is not None:
        _validate_clean_nav_str(plan.image.modality, "modality")
    if len(plan.implants) == 0:
        raise _fail("implants: rỗng")
    ids, fdis = set(), set()
    for im in plan.implants:
        _check_implant(im, tol)
        validate_fdi(im.fdi)
        if im.id in ids:
            raise _fail(f"trùng id {im.id}")
        if im.fdi in fdis:
            raise _fail(f"trùng FDI {im.fdi}")
        ids.add(im.id)
        fdis.add(im.fdi)
    if type(plan.provenance) is not dict or set(plan.provenance) != _PROV_KEYS:
        raise _fail("provenance: phải là dict thuần đúng tập khóa hợp lệ")
    if type(plan.provenance.get("approval")) is not str or plan.provenance.get("approval") != "not_approved":
        raise _fail("provenance.approval phải là 'not_approved' (AI không duyệt)")
    _validate_clean_nav_str(plan.provenance.get("generator"), "generator")
    if plan.provenance.get("source") is not None:
        _validate_clean_nav_str(plan.provenance.get("source"), "source")
    if plan.provenance.get("created_utc") is not None:
        _validate_clean_nav_str(plan.provenance.get("created_utc"), "created_utc", allow_iso_utc=True)
    _validate_clean_nav_str(plan.provenance.get("generator_version"), "generator_version")


def _f(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_f(x) for x in v]
    return v


def plan_to_dict(plan: NavPlan) -> Dict[str, Any]:
    im = plan.image
    img = {"modality": im.modality, "volume_sha256": im.volume_sha256, "shape_ijk": _f(im.shape_ijk),
           "spacing_mm": _f(im.spacing_mm), "origin_lps_mm": _f(im.origin_lps_mm),
           "direction_lps": _f(im.direction_lps)}
    imps = []
    for i in plan.implants:
        imps.append({"id": i.id, "fdi": i.fdi, "platform_lps": _f(i.platform_lps), "apex_lps": _f(i.apex_lps),
                     "axis_lps": _f(i.axis_lps), "matrix_4x4": _f(i.matrix_4x4), "length_mm": i.length_mm,
                     "diameter_mm": i.diameter_mm, "manufacturer": i.manufacturer, "model": i.model,
                     "drill": None if i.drill is None else dict(sorted(i.drill.items())),
                     "sleeve": None if i.sleeve is None else dict(sorted(i.sleeve.items()))})
    return {"schema": SCHEMA_NAME, "schema_version": SCHEMA_VERSION, "label": RESEARCH_LABEL,
            "coordinate_system": COORDINATE_SYSTEM, "unit": UNIT, "handedness": "right", "image": img,
            "implants": imps, "provenance": {k: plan.provenance[k] for k in sorted(plan.provenance)}}


def dumps(plan: NavPlan, *, tol: NavTolerances = NavTolerances()) -> str:
    """Tuần tự hóa tất định (thứ tự khóa cố định, float64 repr khứ hồi chính xác). Kiểm nhất quán trước khi ghi."""
    _check_plan(plan, tol)
    try:
        text = json.dumps(plan_to_dict(plan), indent=2, allow_nan=False) + "\n"
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise _fail(f"không tuần tự hóa được: {exc}") from exc
    loads(text, tol=tol)   # cùng kiểm tra như khi đọc (image, drill, sleeve, kiểu dữ liệu): không ghi thứ đọc không lọt
    return text


def write_nav_plan(path: "str | Path", plan: NavPlan, *, tol: NavTolerances = NavTolerances()) -> int:
    text = dumps(plan, tol=tol)
    data = text.encode("utf-8")
    Path(path).write_bytes(data)
    return len(data)


# ------------------------------------------------------------------ read


def _no_const(tok: str) -> Any:
    raise _fail(f"JSON chứa hằng không hợp lệ {tok}")


def _no_dup(pairs: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise _fail(f"khóa JSON trùng {k!r}")
        d[k] = v
    return d


def _max_depth(text: str) -> int:
    depth = best = 0
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
            best = max(best, depth)
        elif ch in "]}":
            depth -= 1
    return best


def _json_object(text: "str | bytes", max_bytes: int, max_depth: int) -> Dict[str, Any]:
    if isinstance(text, bytes):
        try:
            text = text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _fail("không phải UTF-8") from exc
    if not isinstance(text, str):
        raise _fail("cần str/bytes")
    if len(text) > max_bytes:
        raise _fail(f"JSON lớn hơn {max_bytes} ký tự")
    if _max_depth(text) > max_depth:
        raise _fail(f"JSON lồng sâu hơn {max_depth}")
    try:
        d = json.loads(text, parse_constant=_no_const, object_pairs_hook=_no_dup)
    except NavExportError:
        raise
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise _fail(f"JSON hỏng: {exc}") from exc
    if not isinstance(d, dict):
        raise _fail("gốc phải là object")
    return d


def loads(text: "str | bytes", *, tol: NavTolerances = NavTolerances(), max_bytes: int = 8_000_000,
          max_depth: int = 16) -> NavPlan:
    """Đọc + kiểm. ``max_bytes``/``max_depth`` giới hạn kích thước và độ sâu lồng (chống tài nguyên cạn)."""
    d = _json_object(text, max_bytes, max_depth)
    extra = set(d) - _TOP_KEYS
    miss = _TOP_KEYS - set(d)
    if extra or miss:
        raise _fail(f"khóa gốc lạ {sorted(extra)} / thiếu {sorted(miss)}")
    if d["schema"] != SCHEMA_NAME:
        raise _fail(f"schema {d['schema']!r} != {SCHEMA_NAME!r}")
    if d["schema_version"] != SCHEMA_VERSION:
        raise _fail(f"schema_version {d['schema_version']!r} không được hỗ trợ (chỉ {SCHEMA_VERSION})")
    if d["label"] != RESEARCH_LABEL:
        raise _fail("thiếu nhãn RESEARCH ONLY")
    if d["coordinate_system"] != COORDINATE_SYSTEM:
        raise _fail(f"hệ tọa độ {d['coordinate_system']!r} != {COORDINATE_SYSTEM!r}")
    if d["unit"] != UNIT:
        raise _fail(f"đơn vị {d['unit']!r} != {UNIT!r}")
    if d["handedness"] != "right":
        raise _fail("handedness phải là 'right'")
    img = d["image"]
    if not isinstance(img, dict) or set(img) - _IMAGE_KEYS or "volume_sha256" not in img:
        raise _fail("image: khóa lạ hoặc thiếu volume_sha256")
    image = make_image(**{k: img.get(k) for k in _IMAGE_KEYS})
    prov = d["provenance"]
    if not isinstance(prov, dict) or set(prov) != _PROV_KEYS:
        raise _fail("provenance: khóa sai")
    if prov["generator"] is None or not isinstance(prov["generator"], str):
        raise _fail("provenance.generator")
    for k in ("generator_version",):
        _str(prov[k], f"provenance.{k}")
    for k in ("created_utc", "source"):
        if prov[k] is not None:
            _str(prov[k], f"provenance.{k}")
    _str(prov["generator"], "provenance.generator")
    if prov["approval"] != "not_approved":
        raise _fail("provenance.approval phải là 'not_approved'")
    raw = d["implants"]
    if not isinstance(raw, list) or not raw:
        raise _fail("implants: cần danh sách không rỗng")
    imps: List[NavImplant] = []
    for r in raw:
        if not isinstance(r, dict) or set(r) != _IMPLANT_KEYS:
            raise _fail("implant: khóa sai")
        imps.append(NavImplant(
            id=_str(r["id"], "id"), fdi=validate_fdi(r["fdi"]),
            platform_lps=_vec3(r["platform_lps"], "platform_lps"), apex_lps=_vec3(r["apex_lps"], "apex_lps"),
            axis_lps=_vec3(r["axis_lps"], "axis_lps"), matrix_4x4=_mat4(r["matrix_4x4"], "matrix_4x4"),
            length_mm=_num(r["length_mm"], "length_mm", positive=True),
            diameter_mm=_num(r["diameter_mm"], "diameter_mm", positive=True),
            manufacturer=None if r["manufacturer"] is None else _str(r["manufacturer"], "manufacturer"),
            model=None if r["model"] is None else _str(r["model"], "model"),
            drill=_opt_dict(r["drill"], _DRILL_KEYS, "drill", ("diameter_mm",)),
            sleeve=_opt_dict(r["sleeve"], _SLEEVE_KEYS, "sleeve",
                             ("inner_diameter_mm", "outer_diameter_mm", "height_mm")),
        ))
    plan = NavPlan(image, tuple(imps), dict(prov))
    _check_plan(plan, tol)
    return plan


def read_nav_plan(path: "str | Path", *, tol: NavTolerances = NavTolerances(), max_bytes: int = 8_000_000,
                  max_depth: int = 16) -> NavPlan:
    try:
        if Path(path).stat().st_size > max_bytes * 4:
            raise _fail("file quá lớn")
        data = Path(path).read_bytes()
    except OSError as exc:
        raise _fail(f"không đọc được file: {exc}") from exc
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _fail("file không phải UTF-8") from exc
    return loads(text, tol=tol, max_bytes=max_bytes, max_depth=max_depth)


# -------------------------------------------------------- R11-COORD-EXPORT (EXE!1404d3ec0)

GPI_SCHEMA_NAME = "implantvn.gpi_research"
GPI_SCHEMA_VERSION = "1.0.0"
_GPI_HEADER = {"schema": GPI_SCHEMA_NAME, "schema_version": GPI_SCHEMA_VERSION,
               "status": "ESTIMATED", "label": RESEARCH_LABEL, "approval": "not_approved",
               "calibration": None}


def _gpi_frame(frame: Any) -> Tuple[np.ndarray, np.ndarray]:
    if not isinstance(frame, dict) or set(frame) != {"source", "target", "unit", "matrix_4x4", "marker_ids"}:
        raise _fail("GPI frame: thiếu hoặc sai khóa")
    if frame["source"] != COORDINATE_SYSTEM or frame["target"] != "GPI_MARKER" or frame["unit"] != UNIT:
        raise _fail("GPI frame: cần CBCT_LPS → GPI_MARKER (mm)")
    ids = frame["marker_ids"]
    if not isinstance(ids, list) or len(ids) < 3:
        raise _fail("GPI frame: cần ít nhất 3 marker có ID")
    for marker_id in ids:
        _validate_clean_nav_str(marker_id, "marker_id")
    if len(set(ids)) != len(ids):
        raise _fail("GPI frame: trùng ID marker")
    m = np.asarray(_mat4(frame["matrix_4x4"], "GPI frame"))
    try:
        inverse = frames.inverse_rigid(m, name="GPI frame")
    except frames.FrameError as exc:
        raise _fail(str(exc)) from exc
    _m33_check(m[:3, :3], "GPI frame", NavTolerances().ortho)
    return m, inverse


def _gpi_markers(markers: Any, ids: List[str], m: np.ndarray, inverse: np.ndarray) -> List[Dict[str, Any]]:
    """Mỗi ID của mẫu phải có đúng một cặp điểm đo độc lập. Không tự ghép hay fit lại."""
    if not isinstance(markers, list) or len(markers) != len(ids):
        raise _fail("GPI: số marker không khớp với frame")
    pairs = {}
    for row in markers:
        if not isinstance(row, dict) or set(row) != {"id", "lps_mm", "gpi_mm"}:
            raise _fail("GPI: thiếu hoặc sai trường marker")
        key = _validate_clean_nav_str(row["id"], "marker_id")
        if key in pairs:
            raise _fail("GPI: trùng ID marker")
        pairs[key] = {"id": key, "lps_mm": _vec3(row["lps_mm"], "lps_mm"),
                      "gpi_mm": _vec3(row["gpi_mm"], "gpi_mm")}
    if set(pairs) != set(ids):
        raise _fail("GPI: ID marker không khớp với frame")
    ordered = [pairs[key] for key in ids]
    lps = np.array([p["lps_mm"] for p in ordered])
    gpi = np.array([p["gpi_mm"] for p in ordered])
    atol = NavTolerances().translation_mm
    for pts in (lps, gpi):
        with np.errstate(over="ignore"):
            delta = pts - pts[0]
        if not np.isfinite(delta).all() or len(np.unique(pts, axis=0)) != len(ids):
            raise _fail("GPI: marker trùng hoặc hiệu tọa độ tràn")
        # Dùng cả sai số tuyệt đối theo mm và ngưỡng hạng số mặc định của numpy.matrix_rank.
        try:
            s = np.linalg.svd(delta, compute_uv=False)
        except np.linalg.LinAlgError as exc:
            raise _fail("GPI: không xác định được hạng tập marker") from exc
        if not np.isfinite(s).all() or s[1] <= max(atol, s[0] * np.finfo(float).eps * max(delta.shape)):
            raise _fail("GPI: marker trùng hoặc thẳng hàng")
    if not (np.allclose(frames.apply(m, lps), gpi, rtol=0, atol=atol)
            and np.allclose(frames.apply(inverse, gpi), lps, rtol=0, atol=atol)):
        raise _fail("GPI: tọa độ marker không khớp với frame")
    return ordered


@_frame_guard
def gpi_dumps(plan: NavPlan, *, frame: Dict[str, Any], markers: List[Dict[str, Any]]) -> str:
    """JSON nghiên cứu với transform cột CBCT_LPS → GPI_MARKER, theo mm.

    Frame khai báo source, target, unit, matrix_4x4 và marker_ids theo thứ tự mẫu.
    Mỗi marker gồm id, lps_mm và gpi_mm. Cả hai tọa độ phải có từ trước.
    """
    _check_plan(plan, NavTolerances())
    m, inverse = _gpi_frame(frame)
    rows = _gpi_markers(markers, frame["marker_ids"], m, inverse)
    implants = []
    for im in plan.implants:
        source = [im.platform_lps, im.apex_lps]
        ends = frames.apply(m, source)
        if not np.allclose(frames.apply(inverse, ends), source, rtol=0, atol=NavTolerances().translation_mm):
            raise _fail("GPI: mất chính xác khi đổi frame")
        implants.append({"id": _str(im.id, "id"), "fdi": validate_fdi(im.fdi),
                         "cervical_gpi_mm": ends[0].tolist(), "apical_gpi_mm": ends[1].tolist()})
    data = {**_GPI_HEADER, "volume_sha256": plan.image.volume_sha256,
            "frame": {**frame, "matrix_4x4": m.tolist()}, "markers": rows, "implants": implants}
    try:
        return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
    except (TypeError, ValueError) as exc:
        raise _fail(f"GPI: không ghi được JSON: {exc}") from exc


@_frame_guard
def gpi_loads(text: "str | bytes", *, plan: NavPlan) -> Dict[str, Any]:
    """Đọc độc lập với đường ghi. Dùng nghịch đảo đối chiếu mỗi đầu mút với kế hoạch gốc."""
    d = _json_object(text, 8_000_000, 16)
    if set(d) != set(_GPI_HEADER) | {"volume_sha256", "frame", "markers", "implants"} or any(
            d[k] != v for k, v in _GPI_HEADER.items()):
        raise _fail("GPI: schema hoặc nhãn nghiên cứu sai")
    _check_plan(plan, NavTolerances())
    if d["volume_sha256"] != plan.image.volume_sha256:
        raise _fail("GPI: sai thể tích nguồn")
    m, inverse = _gpi_frame(d["frame"])
    _gpi_markers(d["markers"], d["frame"]["marker_ids"], m, inverse)
    expected = {im.id: im for im in plan.implants}
    if not isinstance(d["implants"], list) or len(d["implants"]) != len(expected):
        raise _fail("GPI: số implant sai")
    for row in d["implants"]:
        if not isinstance(row, dict) or set(row) != {"id", "fdi", "cervical_gpi_mm", "apical_gpi_mm"}:
            raise _fail("GPI: trường implant sai")
        im = expected.pop(_str(row["id"], "id"), None)
        if im is None or validate_fdi(row["fdi"]) != im.fdi:
            raise _fail("GPI: implant không khớp")
        ends = [_vec3(row[k], k) for k in ("cervical_gpi_mm", "apical_gpi_mm")]
        if not np.allclose(frames.apply(inverse, ends), [im.platform_lps, im.apex_lps],
                           rtol=0, atol=NavTolerances().translation_mm):
            raise _fail("GPI: tọa độ implant không khớp với kế hoạch gốc")
    return d


# ======================================================================================================
# P-02 / G02 + G05 - đường xuất kiểu XNav (RESEARCH ONLY). Xem docs/knowledge/K22.md §3, §8.
# ======================================================================================================

XNAV_RESEARCH_LABEL = "RESEARCH ONLY - NOT FOR CLINICAL USE - NOT A VALIDATED XNAV/XGUIDE/MININAVIDENT FILE"

# B giải mã từ byte hằng của bộ xuất XNav (R_H_verification K15; K22 §3, §8): C = M·B, B hàng chính (row-major).
# Hàng: (1,0,0,0), (0,0,1,0), (0,-1,0,0), (0,0,0,1)  =>  C = [x | -z | y | t] khi M = [x | y | z | t] (theo cột).
XNAV_AXIS_SWAP_B: Tuple[Tuple[float, ...], ...] = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


class XNavUndecodedError(NavExportError):
    """Trường/bước của định dạng XNav chưa được giải mã: từ chối thay vì đoán."""


def _m33_check(R: np.ndarray, name: str, tol: float) -> None:
    if not np.all(np.isfinite(R)):
        raise _fail(f"{name}: NaN/Inf")
    if float(np.max(np.abs(R.T @ R - np.eye(3)))) > tol or abs(float(np.linalg.det(R)) - 1.0) > tol:
        raise _fail(f"{name}: không trực chuẩn tay phải (det != +1)")


def bsp_matrix(origin: Any, yaxis: Any, zaxis: Any, image_position: Any) -> np.ndarray:
    """Ma trận implant M kiểu BSP (R_H_verification K14): x = y × z, các cột [x | y | z | t], t = origin + imageposition.
    KHÔNG chuẩn hóa (đúng như giải mã). ``yaxis`` là trục implant của BSP (chiều từ chóp về phía thân răng theo
    cách NavidentExport dựng Collar/Apex: chóp = Collar - (P1 - Collar)·Length với P1 = M·(0,1,0))."""
    o = np.asarray(_vec3(origin, "origin"), float)
    y = np.asarray(_vec3(yaxis, "yaxis"), float)
    z = np.asarray(_vec3(zaxis, "zaxis"), float)
    ip = np.asarray(_vec3(image_position, "image_position"), float)
    x = np.array([y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0]])
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, o + ip
    return m


def xnav_matrix(m: Any) -> np.ndarray:
    """C = M·B (hoán trục XNav: trục y của BSP thành trục z của XNav, trục z thành -y). Tích 4x4 chuẩn (out = A·B)."""
    M = np.asarray(m, dtype=float)
    if M.shape != (4, 4) or not np.all(np.isfinite(M)):
        raise _fail("xnav_matrix: cần ma trận 4x4 hữu hạn")
    return M @ np.asarray(XNAV_AXIS_SWAP_B, dtype=float)


def xnav_row_major(c: Any) -> Tuple[float, ...]:
    """16 double theo hàng chính (cách bộ xuất ghi RowMajorMatrixPB 4x4)."""
    C = np.asarray(c, dtype=float)
    if C.shape != (4, 4) or not np.all(np.isfinite(C)):
        raise _fail("xnav_row_major: cần ma trận 4x4 hữu hạn")
    return tuple(float(v) for v in C.reshape(-1))


def fdi_to_universal(fdi: Any) -> int:
    """FDI -> Universal (1..32), công thức theo góc phần tư 1..4: 9-n, 8+n, 25-n, 24+n (bảng 32 cặp XN đã đối chiếu 32/32)."""
    f = validate_fdi(fdi)
    q, n = divmod(f, 10)
    return {1: 9 - n, 2: 8 + n, 3: 25 - n, 4: 24 + n}[q]


@_frame_guard
def xnav_implant_matrix(im: NavImplant, *, image_position: Any, tol: float = 1e-9) -> np.ndarray:
    """Ma trận XNav cho một implant ImplantVN: dựng M kiểu BSP rồi C = M·B.

    Ánh xạ trục (quy ước của module này, dựa trên cách NavidentExport tính chóp): y_bsp = -axis_lps (hướng chóp -> thân,
    vì chóp nằm theo -y), z_bsp = cột y của ``matrix_4x4`` (⟂ trục), x_bsp = y_bsp × z_bsp; origin = platform_lps.
    ``image_position`` BẮT BUỘC (cộng vào origin như bộ phân tích BSP); phép tương đương giữa hệ tọa độ bệnh nhân của BSP
    và CBCT_LPS CHƯA giải mã nên không có mặc định. Kết quả: cột 2 của C (trục z XNav) = y_bsp = -axis_lps."""
    M = _bsp_implant_matrix(im, image_position, tol)
    return xnav_matrix(M)


def _bsp_implant_matrix(im: NavImplant, image_position: Any, tol: float = 1e-9) -> np.ndarray:
    """M kiểu BSP của một implant (dùng chung cho đường XNav và Navident). V2-48: ``image_position`` hữu hạn bắt buộc,
    M phải là SE(3) đúng nghĩa (det > 0, scale = 1, trực chuẩn); suy biến/phản chiếu/scale/NaN -> ``NavExportError``."""
    tol_f = _tol(tol, "tol", allow_zero=True, max_val=0.1)
    ip = validate_image_position(image_position)
    A = validate_se3(im.matrix_4x4, "matrix_4x4", tol=max(tol_f, 1e-9))
    ax = np.asarray(_vec3(im.axis_lps, "axis_lps"), dtype=float)
    plat = np.asarray(_vec3(im.platform_lps, "platform_lps"), dtype=float)
    chk_tol = max(tol_f, 1e-9)
    if abs(abs(float(A[:3, 2] @ ax)) - 1.0) > chk_tol:
        raise _fail("xnav_implant_matrix: cột z của matrix_4x4 không đồng trục với axis_lps")
    if float(np.max(np.abs(A[:3, 3] - plat))) > chk_tol:
        raise _fail("xnav_implant_matrix: tịnh tiến của matrix_4x4 không khớp platform_lps")
    y = -ax
    z = A[:3, 1]
    M = bsp_matrix(im.platform_lps, y, z, ip)
    validate_se3(M, "xnav_implant_matrix", tol=chk_tol)
    return M


@_frame_guard
def xnav_export_dict(plan: NavPlan, *, image_position: Any) -> Dict[str, Any]:
    """Danh sách implant đã hoán trục theo bố cục ImplantPB ĐÃ giải mã (identifier = Universal; transform 4x4 hàng chính;
    length). Các trường chưa có dữ liệu tương ứng hoặc chưa giải mã KHÔNG được điền (apicalDiam/occlusalDiam: ImplantVN chỉ có
    một ``diameter_mm``; stlFile/uuid/...: ngoài phạm vi). Chỉ để nghiên cứu."""
    _check_plan(plan, NavTolerances())
    ip = validate_image_position(image_position)
    out = []
    for im in plan.implants:
        C = xnav_implant_matrix(im, image_position=ip)
        out.append({"identifier": fdi_to_universal(im.fdi),
                    "transform": {"row": 4, "col": 4, "data": list(xnav_row_major(C))},
                    "length": float(im.length_mm), "source_id": im.id})
    result = _xnav_dict_body(out)
    # V2-48: tự kiểm vòng lặp ngược (platform/apex/trục tái tạo từ chính gói vừa dựng); lệch -> fail closed, không ghi.
    xnav_roundtrip_report(plan, result, image_position=ip)
    return result


def _xnav_dict_body(out: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"label": XNAV_RESEARCH_LABEL, "frame_status": "ESTIMATED", "approval": "not_approved", "implants": out,
            "not_populated": ["apicalDiam", "occlusalDiam", "color", "stlFile", "manufacturer", "abutment", "uuid",
                              "interactorTransform", "generalImplant", "modelType", "deepestDrilledDepth", "isLocked",
                              "offset", "virtualToothUUID", "tooltipError", "initialAxialRotationInDeg",
                              "angledProjection", "favoritesDescription", "subIdentifier", "subDescription"]}


# ------------------------------------------------------------------ V2-48: SE(3), image_position, roundtrip, Navident, DICOM
#
# Tất cả là kiểm tra hình học trên dữ liệu ĐÃ có; không hiệu chuẩn thiết bị đích, không suy ra frame CT của hãng.
# Dung sai 1e-6 mm / 1e-6 deg là ngưỡng khứ hồi số học (làm tròn float64), KHÔNG phải ngưỡng lâm sàng.

XNAV_ROUNDTRIP_TOL_MM = 1e-6
XNAV_ROUNDTRIP_TOL_DEG = 1e-6
IMAGE_POSITION_MAX_ABS_MM = 1.0e5            # chặn tràn độ chính xác float64 (eps ~ 1.5e-11 mm ở 1e5 mm)
IMAGE_AFFINE_ORTHO_TOL = 1e-4                # IOP DICOM ghi dạng text <= 16 chữ số; dung sai số học, không lâm sàng
NAVIDENT_RESEARCH_LABEL = "RESEARCH ONLY - NOT FOR CLINICAL USE - NOT A VALIDATED NAVIDENT FILE"


def validate_image_position(image_position: Any, name: str = "image_position") -> Tuple[float, float, float]:
    """``image_position`` (mm) phải có mặt, đúng 3 số hữu hạn (không bool, không NaN/Inf) và |giá trị| <= 1e5 mm.
    Thiếu -> lỗi (UNKNOWN), không bao giờ ngầm thành 0."""
    if image_position is None:
        raise _fail(f"{name}: thiếu (UNKNOWN, không đoán 0)")
    v = _vec3(image_position, name)
    if max(abs(c) for c in v) > IMAGE_POSITION_MAX_ABS_MM:
        raise _fail(f"{name}: |giá trị| > {IMAGE_POSITION_MAX_ABS_MM:g} mm (mất độ chính xác khứ hồi)")
    return v


@_frame_guard
def validate_se3(m: Any, name: str = "matrix", *, tol: float = 1e-9) -> np.ndarray:
    """Ma trận 4x4 phải là SE(3) đúng nghĩa: hữu hạn, hàng cuối (0,0,0,1), không suy biến, det > 0 (không phản chiếu),
    scale = 1 (các giá trị suy biến = 1), trực chuẩn. Vi phạm -> ``NavExportError`` nêu rõ lý do. Trả mảng float64 4x4."""
    tol_f = _tol(tol, "tol", allow_zero=True, max_val=0.1)
    a = _float_array(m, name)
    if a.shape != (4, 4):
        raise _fail(f"{name}: cần 4x4, nhận {a.shape}")
    if not np.all(np.isfinite(a)):
        raise _fail(f"{name}: NaN/Inf")
    if float(np.max(np.abs(a[3] - np.array([0.0, 0.0, 0.0, 1.0])))) > tol_f:
        raise _fail(f"{name}: hàng cuối phải là (0,0,0,1)")
    R = a[:3, :3]
    s = np.linalg.svd(R, compute_uv=False)
    if s[-1] <= 1e-12 * max(1.0, float(s[0])):
        raise _fail(f"{name}: suy biến (hạng < 3)")
    det = float(np.linalg.det(R))
    if not math.isfinite(det) or det <= 0.0:
        raise _fail(f"{name}: det = {det!r} <= 0 (phản chiếu hoặc suy biến)")
    if float(np.max(np.abs(s - 1.0))) > tol_f:
        raise _fail(f"{name}: scale != 1 (giá trị suy biến {s.tolist()})")
    if float(np.max(np.abs(R.T @ R - np.eye(3)))) > tol_f:
        raise _fail(f"{name}: không trực chuẩn (shear)")
    if abs(det - 1.0) > max(tol_f * 10.0, 1e-9):
        raise _fail(f"{name}: det = {det!r} != +1 (không thuộc SO(3))")
    return a


def axis_angle_deg(a: Any, b: Any) -> float:
    """Góc (độ) giữa hai vector bằng atan2(|u×v|, u·v) sau chuẩn hóa max-abs (ổn định ở góc nhỏ và 1e200)."""
    u = _safe_unit(np.asarray(_vec3(a, "a"), dtype=float), "a")
    v = _safe_unit(np.asarray(_vec3(b, "b"), dtype=float), "b")
    ang = float(np.degrees(np.arctan2(float(np.linalg.norm(np.cross(u, v))), float(u @ v))))
    if not math.isfinite(ang):
        raise _fail("axis_angle_deg: góc không hữu hạn")
    return ang


def _unit(v: np.ndarray, name: str) -> np.ndarray:
    return _safe_unit(np.asarray(v, dtype=float), name)


@_frame_guard
def xnav_decode_matrix(data16: Any, *, image_position: Any, length_mm: Any, tol: float = 1e-9) -> Dict[str, Tuple[float, ...]]:
    """Giải ngược ``transform.data`` (16 double hàng chính) của gói XNav: M = C·Bᵀ (B trực giao nên B⁻¹ = Bᵀ),
    platform = M.t - image_position, trục = -M.y (cột 1 của M là y_bsp = -axis), apex = platform + trục·length."""
    tol_f = _tol(tol, "tol", allow_zero=True, max_val=0.1)
    try:
        vals = [_num(v, "transform.data") for v in data16]
    except TypeError as exc:
        raise _fail("transform.data: cần danh sách 16 số") from exc
    if len(vals) != 16:
        raise _fail("transform.data: cần 16 số")
    ip = np.asarray(validate_image_position(image_position))
    length = _num(length_mm, "length", positive=True)
    C = np.asarray(vals, dtype=float).reshape(4, 4)
    M = C @ np.asarray(XNAV_AXIS_SWAP_B, dtype=float).T
    validate_se3(M, "xnav transform", tol=max(tol_f, 1e-9))
    with np.errstate(over="ignore", invalid="ignore"):
        platform = M[:3, 3] - ip
        axis = -M[:3, 1]
        apex = platform + axis * length
    if not (np.all(np.isfinite(platform)) and np.all(np.isfinite(axis)) and np.all(np.isfinite(apex))):
        raise _fail("xnav_decode_matrix: tọa độ tái tạo tràn miền float64 (NaN/Inf)")
    return {"platform_lps": tuple(float(x) for x in platform), "axis_lps": tuple(float(x) for x in axis),
            "apex_lps": tuple(float(x) for x in apex)}


@_frame_guard
def navident_collar_apex(m_bsp: Any, length_mm: Any, inverse_volume_transform: Any = None) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Collar/Apex đúng cách NavidentExport (BSR NV!1401208c0/140110bc0): R = A·M với A = inversevolumetransform (mặc định đơn vị)
    và M dựng KHÔNG có imageposition; Collar = R·(0,0,0), P1 = R·(0,1,0), Apex = Collar - (P1 - Collar)·Length.
    ``m_bsp`` và A phải là SE(3)."""
    M = validate_se3(m_bsp, "navident M")
    A = validate_se3(np.eye(4) if inverse_volume_transform is None else inverse_volume_transform, "inversevolumetransform")
    length = _num(length_mm, "length", positive=True)
    with np.errstate(over="ignore", invalid="ignore"):
        R = A @ M
        collar = R[:3, 3]
        axis_neg = R[:3, 1]
        apex = collar - axis_neg * length
    if not (np.all(np.isfinite(collar)) and np.all(np.isfinite(apex))):
        raise _fail("navident_collar_apex: tọa độ tràn miền float64 (NaN/Inf)")
    return tuple(float(x) for x in collar), tuple(float(x) for x in apex)


@_frame_guard
def navident_research_dict(plan: NavPlan, *, inverse_volume_transform: Any = None) -> Dict[str, Any]:
    """Collar/Apex theo NavidentExport: R = A·M, A = inversevolumetransform (mặc định đơn vị, GIẢ ĐỊNH ghi rõ), M không cộng
    imageposition. RESEARCH ONLY, ESTIMATED, chưa hiệu chuẩn thiết bị đích."""
    _check_plan(plan, NavTolerances())
    A = validate_se3(np.eye(4) if inverse_volume_transform is None else inverse_volume_transform, "inversevolumetransform")
    rows = []
    for im in plan.implants:
        collar, apex = navident_collar_apex(_bsp_implant_matrix(im, (0.0, 0.0, 0.0)), im.length_mm, A)
        rows.append({"id": im.id, "fdi": validate_fdi(im.fdi), "collar_mm": list(collar), "apex_mm": list(apex)})
    return {"label": NAVIDENT_RESEARCH_LABEL, "frame_status": "ESTIMATED", "approval": "not_approved",
            "calibration": None, "unit": UNIT, "inverse_volume_transform_4x4": A.tolist(),
            "frame": "A·M (A = inversevolumetransform, mặc định đơn vị = giả định; M không cộng imageposition)",
            "implants": rows}


def _expect_labels(d: Any, name: str, label_key: str, label_value: str) -> None:
    if not isinstance(d, dict):
        raise _fail(f"{name}: cần object")
    if d.get("frame_status") != "ESTIMATED" or d.get("approval") != "not_approved" or d.get(label_key) != label_value:
        raise _fail(f"{name}: thiếu nhãn RESEARCH ONLY / ESTIMATED / not_approved")


@_frame_guard
def xnav_roundtrip_report(plan: NavPlan, xnav: Dict[str, Any], navident: Optional[Dict[str, Any]] = None, *,
                          image_position: Any, tol_mm: float = XNAV_ROUNDTRIP_TOL_MM,
                          tol_deg: float = XNAV_ROUNDTRIP_TOL_DEG) -> Dict[str, Any]:
    """Tái tạo platform/apex/trục từ gói XNav (và Navident nếu có) rồi so với kế hoạch LPS đầu vào.

    Sai số > ``tol_mm`` hoặc ``tol_deg`` (mặc định 1e-6) -> ``NavExportError``. Nhãn thiếu -> lỗi. Dữ liệu hãng/thiết bị đích
    không dùng: chỉ kiểm tính nhất quán số học của chính gói xuất ImplantVN."""
    _check_plan(plan, NavTolerances())
    ip = validate_image_position(image_position)
    tmm, tdeg = _num(tol_mm, "tol_mm", positive=True), _num(tol_deg, "tol_deg", positive=True)
    _expect_labels(xnav, "xnav", "label", XNAV_RESEARCH_LABEL)
    if "unit" in xnav and (type(xnav["unit"]) is not str or xnav["unit"] != UNIT):
        raise _fail(f"xnav: unit phải là {UNIT!r}")
    rows = xnav.get("implants")
    if not isinstance(rows, list) or len(rows) != len(plan.implants):
        raise _fail("xnav: số implant không khớp kế hoạch")
    by_id: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("source_id"), str) or r["source_id"] in by_id:
            raise _fail("xnav: implant thiếu/trùng source_id")
        by_id[r["source_id"]] = r
    nav_by_id: Optional[Dict[str, Dict[str, Any]]] = None
    if navident is not None:
        _expect_labels(navident, "navident", "label", NAVIDENT_RESEARCH_LABEL)
        if type(navident.get("unit")) is not str or navident.get("unit") != UNIT:
            raise _fail(f"navident: unit phải là {UNIT!r}")
        nrows = navident.get("implants")
        if (
            navident.get("calibration") is not None
            or type(navident.get("unit")) is not str
            or navident.get("unit") != UNIT
            or not isinstance(nrows, list)
            or len(nrows) != len(plan.implants)
        ):
            raise _fail("navident: unit phải là 'mm', calibration phải là null và số implant phải khớp kế hoạch")
        nav_by_id = {}
        A_inv = frames.inverse_rigid(validate_se3(navident.get("inverse_volume_transform_4x4"), "inversevolumetransform"),
                                     name="inversevolumetransform")

        def inv_a(pt: Any) -> np.ndarray:
            return frames.apply(A_inv, [pt])[0]
        for r in nrows:
            if not isinstance(r, dict) or not isinstance(r.get("id"), str) or r["id"] in nav_by_id:
                raise _fail("navident: implant thiếu/trùng id")
            nav_by_id[r["id"]] = r
    worst = {"platform_mm": 0.0, "apex_mm": 0.0, "axis_deg": 0.0, "navident_platform_mm": 0.0,
             "navident_apex_mm": 0.0, "navident_axis_deg": 0.0}

    def _update_worst(k: str, val: float) -> None:
        if not math.isfinite(val):
            raise _fail(f"roundtrip {k}: giá trị không hữu hạn ({val!r})")
        if val > worst[k]:
            worst[k] = val

    def compare(key: str, platform: np.ndarray, apex: np.ndarray, p0: np.ndarray, a0: np.ndarray, u0: np.ndarray) -> None:
        pre = "navident_" if key == "navident" else ""
        _update_worst(pre + "platform_mm", float(np.linalg.norm(platform - p0)))
        _update_worst(pre + "apex_mm", float(np.linalg.norm(apex - a0)))
        _update_worst(pre + "axis_deg", axis_angle_deg(_unit(apex - platform, "axis"), u0))

    for im in plan.implants:
        r = by_id.pop(im.id, None)
        if r is None or isinstance(r.get("identifier"), bool) or r.get("identifier") != fdi_to_universal(im.fdi):
            raise _fail(f"xnav: implant {im.id} thiếu hoặc sai identifier Universal")
        t = r.get("transform")
        if (not isinstance(t, dict) or isinstance(t.get("row"), bool) or isinstance(t.get("col"), bool)
                or t.get("row") != 4 or t.get("col") != 4 or not isinstance(t.get("data"), list)):
            raise _fail(f"xnav: implant {im.id} sai khối transform")
        p0, a0 = np.asarray(im.platform_lps, float), np.asarray(im.apex_lps, float)
        u0 = _unit(a0 - p0, "plan axis")
        dec = xnav_decode_matrix(t["data"], image_position=ip, length_mm=r.get("length"))
        compare("xnav", np.asarray(dec["platform_lps"]), np.asarray(dec["apex_lps"]), p0, a0, u0)
        _update_worst("axis_deg", axis_angle_deg(dec["axis_lps"], u0))
        # Full SO(3) rotation comparison catches 180-deg axial roll flips around Z (anti-rotation hex).
        R_exp = xnav_implant_matrix(im, image_position=ip)[:3, :3]
        R_dec = np.asarray(t["data"], dtype=float).reshape(4, 4)[:3, :3]
        R_rel = R_exp.T @ R_dec
        skew_vec = np.array(
            [R_rel[2, 1] - R_rel[1, 2], R_rel[0, 2] - R_rel[2, 0], R_rel[1, 0] - R_rel[0, 1]],
            dtype=float,
        )
        rot_deg = float(math.degrees(math.atan2(0.5 * float(np.linalg.norm(skew_vec)), 0.5 * (float(np.trace(R_rel)) - 1.0))))
        _update_worst("axis_deg", rot_deg)
        if nav_by_id is not None:
            nr = nav_by_id.pop(im.id, None)
            if nr is None or isinstance(nr.get("fdi"), bool) or nr.get("fdi") != im.fdi:
                raise _fail(f"navident: implant {im.id} thiếu hoặc sai FDI")
            collar, apex = _vec3(nr.get("collar_mm"), "collar_mm"), _vec3(nr.get("apex_mm"), "apex_mm")
            compare("navident", inv_a(collar), inv_a(apex), p0, a0, u0)
    if by_id or nav_by_id:
        raise _fail("xnav/navident: implant thừa ngoài kế hoạch")
    if any((not math.isfinite(worst[k])) or worst[k] > tmm for k in worst if k.endswith("_mm")) or any(
        (not math.isfinite(worst[k])) or worst[k] > tdeg for k in worst if k.endswith("_deg")
    ):
        raise _fail(f"roundtrip vượt dung sai ({tmm:g} mm / {tdeg:g} deg): {worst}")
    return {"status": "ESTIMATED", "label": RESEARCH_LABEL, "n_implants": len(plan.implants),
            "navident_checked": navident is not None, "tol_mm": tmm, "tol_deg": tdeg, **worst, "passed": True}


@_frame_guard
def gpi_roundtrip_error_mm(text: "str | bytes", *, plan: NavPlan) -> float:
    """Sai số lớn nhất (mm) khi đổi cổ/chóp GPI ngược về CBCT_LPS so với kế hoạch. Đọc qua ``gpi_loads`` (đã kiểm schema)."""
    d = gpi_loads(text, plan=plan)
    inverse = frames.inverse_rigid(np.asarray(d["frame"]["matrix_4x4"], float), name="GPI frame")
    by_id = {im.id: im for im in plan.implants}
    err = 0.0
    for row in d["implants"]:
        im = by_id[row["id"]]
        back = frames.apply(inverse, [_vec3(row["cervical_gpi_mm"], "cervical_gpi_mm"), _vec3(row["apical_gpi_mm"], "apical_gpi_mm")])
        err = max(err, float(np.max(np.abs(back - np.array([im.platform_lps, im.apex_lps])))))
    return err


@_frame_guard
def dicom_geometry_from_affine(affine: Any, *, tol: float = IMAGE_AFFINE_ORTHO_TOL) -> Dict[str, Any]:
    """Affine ijk -> CBCT_LPS (mm) -> hình học DICOM: ImagePositionPatient, ImageOrientationPatient (6 cosin: hướng chỉ số cột i,
    rồi hướng chỉ số hàng j), PixelSpacing [hàng, cột], khoảng cách lát. Fail closed: NaN/Inf, suy biến (spacing <= 1e-9),
    không trực chuẩn/shear > ``tol``, hoặc det(hướng) <= 0 (ijk tay trái -> từ chối, không tự lật)."""
    tol_f = _tol(tol, "tol", allow_zero=True, max_val=0.1)
    a = _float_array(affine, "image_affine")
    if a.shape != (4, 4):
        raise _fail(f"image_affine: cần 4x4, nhận {a.shape}")
    if not np.all(np.isfinite(a)):
        raise _fail("image_affine: NaN/Inf")
    if float(np.max(np.abs(a[3] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1e-9:
        raise _fail("image_affine: hàng cuối phải là (0,0,0,1)")
    spacing = np.linalg.norm(a[:3, :3], axis=0)
    if float(np.min(spacing)) <= 1e-9:
        raise _fail("image_affine: suy biến (spacing <= 0)")
    D = a[:3, :3] / spacing
    if float(np.max(np.abs(D.T @ D - np.eye(3)))) > tol_f:
        raise _fail("image_affine: hướng không trực chuẩn (shear/gantry nghiêng chưa được resample)")
    det = float(np.linalg.det(D))
    if det <= 0.0:
        raise _fail(f"image_affine: det hướng = {det!r} <= 0 (ijk tay trái)")
    r, c, n = D[:, 0], D[:, 1], D[:, 2]
    return {"image_position_patient_mm": [float(x) for x in a[:3, 3]],
            "image_orientation_patient": [float(x) for x in np.concatenate([r, c])],
            "pixel_spacing_mm": [float(spacing[1]), float(spacing[0])], "slice_spacing_mm": float(spacing[2]),
            "spacing_ijk_mm": [float(x) for x in spacing], "slice_normal_lps": [float(x) for x in n],
            "normal_deviation": float(np.linalg.norm(n - np.cross(r, c)))}


@_frame_guard
def affine_from_dicom_geometry(geometry: Dict[str, Any], *, tol: float = IMAGE_AFFINE_ORTHO_TOL) -> np.ndarray:
    """Ngược lại: IPP + IOP + PixelSpacing + khoảng cách lát -> affine 4x4 (pháp tuyến lát = hàng × cột theo chuẩn DICOM)."""
    tol_f = _tol(tol, "tol", allow_zero=True, max_val=0.1)
    if not isinstance(geometry, dict):
        raise _fail("dicom geometry: cần object")
    ipp = np.asarray(_vec3(geometry.get("image_position_patient_mm"), "image_position_patient_mm"))
    iop = geometry.get("image_orientation_patient")
    if not isinstance(iop, (list, tuple)) or len(iop) != 6:
        raise _fail("image_orientation_patient: cần 6 số")
    r = np.asarray([_num(v, "image_orientation_patient") for v in iop[:3]])
    c = np.asarray([_num(v, "image_orientation_patient") for v in iop[3:]])
    if abs(float(np.linalg.norm(r)) - 1.0) > tol_f or abs(float(np.linalg.norm(c)) - 1.0) > tol_f or abs(float(r @ c)) > tol_f:
        raise _fail("image_orientation_patient: hai cosin hướng phải đơn vị và vuông góc")
    # IOP DICOM là text làm tròn: trực chuẩn hóa lại nhiễu <= tol (Gram-Schmidt) để affine ra đúng SO(3).
    r = r / float(np.linalg.norm(r))
    c = c - float(c @ r) * r
    c = c / float(np.linalg.norm(c))
    ps = geometry.get("pixel_spacing_mm")
    if not isinstance(ps, (list, tuple)) or len(ps) != 2:
        raise _fail("pixel_spacing_mm: cần [hàng, cột]")
    row_sp, col_sp = _num(ps[0], "pixel_spacing_mm", positive=True), _num(ps[1], "pixel_spacing_mm", positive=True)
    slice_sp = _num(geometry.get("slice_spacing_mm"), "slice_spacing_mm", positive=True)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r * col_sp, c * row_sp, np.cross(r, c) * slice_sp, ipp
    return m


# ------------------------------------------------------------------ protobuf wire (stdlib), chỉ trường đã giải mã

# R-13-02, XN!1405daadd: ImplantPB có 23 trường. 3–5 (length, apicalDiam, occlusalDiam) đều double.
# XN!1405e2192: PlanPB có 47 trường tới tag 49, khuyết 21 và 27. protoVersion (12) required sint32.
# Khai báo không bảo đảm có payload. 14015f760 chỉ ghi tag 9 nếu có bit 0x10 và count dương.
# JSON nghiên cứu có length. Encoder thử nghiệm bên dưới chỉ phát ImplantPB 1,2 và không phát PlanPB.
XNAV_UNDECODED = (
    "RowMajorMatrixPB: nhánh thử uint không khớp row/col sint32 ZigZag (XN!1405e3959)",
    "frame CT, dữ liệu fiducial, hiệu chuẩn và validity của thiết bị",
    "quy tắc điền các trường tùy chọn của gói hãng",
    "tên tệp pat_/case_/plan_/surgery_ .dat: phần định danh",
    "bọc zip/mã hóa XGuide (Crypto++ ECDSA/SHA256) và khóa",
)


# Bộ đọc một tầng cho hai DescriptorProto và payload tổng hợp. Không dùng bộ ghi ở dưới.
_PB_TYPES = {1: "double", 8: "bool", 9: "string", 11: "message", 14: "enum", 17: "sint32", 18: "sint64"}
_PB_LABELS = {1: "optional", 2: "required", 3: "repeated"}


@dataclass(frozen=True)
class XNavField:
    name: str
    kind: str
    label: str
    type_name: str = ""


def _pb_fields(data: bytes) -> Iterator[Tuple[int, int, Any]]:
    """Wire types dùng trong hai descriptor. Giới hạn mỗi đầu vào nghiên cứu ở 1 MiB."""
    if not isinstance(data, bytes) or len(data) > 1 << 20:
        raise _fail("protobuf: cần bytes, tối đa 1 MiB")
    pos = 0

    def read_varint() -> int:
        nonlocal pos
        value = 0
        for shift in range(0, 64, 7):
            if pos == len(data):
                raise _fail("protobuf: thiếu byte varint")
            b = data[pos]
            pos += 1
            value |= (b & 127) << shift
            if b < 128 and value < 1 << 64:
                return value
        raise _fail("protobuf: varint tràn")

    while pos < len(data):
        tag, wire = divmod(read_varint(), 8)
        if not 1 <= tag < 1 << 29 or wire not in (0, 1, 2):
            raise _fail("protobuf: tag hoặc wire type không hỗ trợ")
        if wire == 0:
            yield tag, wire, read_varint()
        else:
            size = 8 if wire == 1 else read_varint()
            if size > len(data) - pos:
                raise _fail("protobuf: payload bị cắt")
            yield tag, wire, data[pos:pos + size]
            pos += size


def _pb_text(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _fail("protobuf: chuỗi sai UTF-8") from exc


def read_xnav_descriptor(data: bytes) -> Tuple[str, Dict[int, XNavField]]:
    """Kiểm tên message, tập tag và các trường đối chiếu R-13-02 của một DescriptorProto."""
    name = None
    fields: Dict[int, XNavField] = {}
    names = set()
    for tag, wire, raw in _pb_fields(data):
        if tag == 1 and wire == 2 and name is None:
            name = _pb_text(raw)
            continue
        if tag != 2 or wire != 2 or len(fields) >= 47:
            raise _fail("DescriptorProto: trường sai hoặc trùng")
        props = {}
        for key, kind, value in _pb_fields(raw):
            # FieldDescriptorProto: name, number, label, type, type_name và default_value.
            if key in props or kind != {1: 2, 3: 0, 4: 0, 5: 0, 6: 2, 7: 2}.get(key):
                raise _fail("FieldDescriptorProto: trường sai hoặc trùng")
            props[key] = _pb_text(value) if kind == 2 else value
        try:
            number = props[3]
            spec = XNavField(_str(props[1], "name"), _PB_TYPES[props[5]], _PB_LABELS[props[4]], props.get(6, ""))
        except KeyError as exc:
            raise _fail("FieldDescriptorProto: thiếu trường hoặc sai kiểu") from exc
        if number in fields or spec.name in names or bool(spec.type_name) != (spec.kind in ("message", "enum")):
            raise _fail("FieldDescriptorProto: trùng tag/tên hoặc sai type_name")
        fields[number] = spec
        names.add(spec.name)

    if name == "ImplantPB":
        tags = set(range(1, 24))
        check = {1: XNavField("identifier", "sint32", "optional"),
                 2: XNavField("transform", "message", "optional", ".xnav.RowMajorMatrixPB"),
                 3: XNavField("length", "double", "optional"),
                 4: XNavField("apicalDiam", "double", "optional"),
                 5: XNavField("occlusalDiam", "double", "optional")}
    elif name == "PlanPB":
        tags = set(range(1, 50)) - {21, 27}
        check = {5: XNavField("implants", "message", "repeated", ".xnav.ImplantPB"),
                 9: XNavField("fiducialData", "message", "repeated", ".xnav.FiducialsDataPB"),
                 12: XNavField("protoVersion", "sint32", "required"),
                 49: XNavField("activeQuadStripMaxilla", "string", "optional")}
    else:
        raise _fail("DescriptorProto: chỉ hỗ trợ ImplantPB và PlanPB")
    if set(fields) != tags or any(fields[k] != v for k, v in check.items()):
        raise _fail(f"{name}: descriptor khác R-13-02")
    return name, fields


def inspect_xnav_payload(descriptor: bytes, payload: bytes) -> Dict[str, Any]:
    """Phân biệt khai báo với trường có mặt trên wire, kể cả giá trị 0.

    Message lồng chỉ được đếm. Không kiểm nội dung ma trận, validity hay hiệu chuẩn.
    Không điền giá trị mặc định cho trường vắng mặt.
    """
    name, fields = read_xnav_descriptor(descriptor)
    emitted: Dict[int, int] = {}
    doubles = {}
    for tag, wire, value in _pb_fields(payload):
        spec = fields.get(tag)
        if spec is None or (tag in emitted and spec.label != "repeated"):
            raise _fail(f"{name}: tag {tag} lạ hoặc trùng")
        if wire != {"double": 1, "message": 2, "string": 2}.get(spec.kind, 0):
            raise _fail(f"{name}: sai wire type cho {spec.name}")
        if spec.kind == "double":
            doubles[tag] = _num(struct.unpack("<d", value)[0], spec.name)
        elif spec.kind == "string":
            _pb_text(value)
        elif (spec.kind == "sint32" and value >= 1 << 32) or (spec.kind == "bool" and value > 1):
            raise _fail(f"{name}: giá trị ngoài miền cho {spec.name}")
        emitted[tag] = emitted.get(tag, 0) + 1
    if any(f.label == "required" and k not in emitted for k, f in fields.items()):
        raise _fail(f"{name}: thiếu trường bắt buộc")
    return {"message": name, "declared": fields, "emitted_counts": emitted, "doubles": doubles}


def _varint(n: int) -> bytes:
    if n < 0:
        raise _fail("varint âm (chỉ dùng cho số không âm; sint dùng zigzag)")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _zigzag32(n: int) -> int:
    if not -(1 << 31) <= n < (1 << 31):
        raise _fail("sint32 ngoài miền")
    return ((n << 1) ^ (n >> 31)) & 0xFFFFFFFF


def pb_sint32(field: int, value: int) -> bytes:
    """Trường sint32 (wire type 0, zigzag)."""
    return _varint(field << 3) + _varint(_zigzag32(int(value)))


def pb_uint(field: int, value: int) -> bytes:
    """Trường số nguyên không âm kiểu varint (int32/uint32/int64 mã hóa giống nhau với giá trị không âm; KHÔNG dùng cho sint)."""
    return _varint(field << 3) + _varint(int(value))


def pb_double(field: int, value: float) -> bytes:
    """Trường double (wire type 1, little-endian IEEE 754)."""
    return _varint((field << 3) | 1) + struct.pack("<d", _num(value, "double"))


def pb_message(field: int, payload: bytes) -> bytes:
    """Trường message/bytes (wire type 2, độ dài + nội dung)."""
    return _varint((field << 3) | 2) + _varint(len(payload)) + payload


def pb_packed_doubles(field: int, values: Sequence[float]) -> bytes:
    """repeated double dạng packed (wire type 2): proto3 mặc định."""
    return pb_message(field, b"".join(struct.pack("<d", _num(v, "double")) for v in values))


def encode_row_major_matrix_pb(data16: Sequence[float], *, packed_doubles: Optional[bool] = None,
                               row_col_as_varint: bool = False) -> bytes:
    """Probe cũ, mặc định chặn. R-13-01 yêu cầu hai sint32 và repeated double packed.
    Nhánh ép uint ghi 4, giải ZigZag thành 2. Chỉ giữ để kiểm sai khác trên dữ liệu tổng hợp."""
    if packed_doubles is None or not row_col_as_varint:
        raise XNavUndecodedError(XNAV_UNDECODED[0])
    vals = [_num(v, "data") for v in data16]
    if len(vals) != 16:
        raise _fail("data: cần 16 số")
    body = pb_uint(1, 4) + pb_uint(2, 4)
    body += pb_packed_doubles(3, vals) if packed_doubles else b"".join(pb_double(3, v) for v in vals)
    return body


def encode_implant_pb(identifier_universal: int, data16: Sequence[float], *, packed_doubles: Optional[bool] = None,
                      row_col_as_varint: bool = False) -> bytes:
    """Probe chỉ phát identifier (1, sint32) và transform (2, RowMajorMatrixPB thử nghiệm).
    Các trường 3–5 là double tùy chọn, không phát ở đây. Kết quả không dùng cho thiết bị."""
    uid = int(identifier_universal)
    if not 1 <= uid <= 32:
        raise _fail("identifier Universal phải trong 1..32")
    return pb_sint32(1, uid) + pb_message(2, encode_row_major_matrix_pb(
        data16, packed_doubles=packed_doubles, row_col_as_varint=row_col_as_varint))


# ------------------------------------------------------------------ đóng gói tar (ustar), KHÔNG mã hóa

_XNAV_TAR_LABEL_NAME = "RESEARCH_ONLY.txt"


def mininavident_style_tar(files: Dict[str, bytes], *, mtime: int = 0) -> bytes:
    """Gói tar ustar (định dạng container của MininavidentExport, chế độ không mã hóa) từ ``files`` {tên: byte}, thứ tự tên
    tăng dần, mtime cố định (tất định), thêm ``RESEARCH_ONLY.txt``. KHÔNG mã hóa: container ``Salted__``/EVP_BytesToKey của
    BSR dùng mật khẩu cứng và tham số cipher/digest chưa ghi nhận (chính sách: không sao chép khóa) -> chưa triển khai.
    Nội dung planning.xml (cách lồng phần tử/thuộc tính), thuật toán checksum và định dạng tiêu đề ảnh chưa giải mã đủ để
    sinh: người gọi tự cung cấp byte từng tệp."""
    if not files:
        raise _fail("tar rỗng")
    members = dict(files)
    if _XNAV_TAR_LABEL_NAME in members:
        raise _fail(f"tên tệp dành riêng: {_XNAV_TAR_LABEL_NAME}")
    members[_XNAV_TAR_LABEL_NAME] = (XNAV_RESEARCH_LABEL + "\n").encode("ascii")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for name in sorted(members):
            if not isinstance(name, str) or not name or name.startswith("/") or ".." in name.split("/") or "\\" in name:
                raise _fail(f"tên tệp không hợp lệ trong tar: {name!r}")
            data = members[name]
            if not isinstance(data, (bytes, bytearray)):
                raise _fail(f"{name}: nội dung phải là bytes")
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mtime = int(mtime)
            ti.mode = 0o644
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            tf.addfile(ti, io.BytesIO(bytes(data)))
    return buf.getvalue()


def mininavident_encrypted_tar(*_a: Any, **_k: Any) -> bytes:
    """Chưa triển khai có chủ ý: xem docstring của :func:`mininavident_style_tar`."""
    raise XNavUndecodedError("Salted__/EVP_BytesToKey: mật khẩu và tham số cipher/digest chưa giải mã/không sao chép; "
                             "stdlib không có AES; chỉ hỗ trợ gói không mã hóa")


# ------------------------------------------------------------------ V2-95: Pre-export Dynamic-Nav TRE QC (PHI-free)

_NAV_TRE_SCHEMA_NAME = "implantvn.nav_tre_qc"
_NAV_TRE_SCHEMA_VERSION = "1.0.0"
_NAV_TRE_MAX_COORD_MM = 1.0e100
_NAV_TRE_ID_MAX_LEN = 128

_NAV_TRE_REAL_SCALAR_TYPES = frozenset(
    {
        int,
        float,
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.longlong,
        np.ulonglong,
    }
)


def _validate_nav_tre_implant_id(implant_id: Any) -> Optional[str]:
    """Strict ASCII plain-str + canonical zero-echo PHI/DICOM/F06 guard via ``ivn.phi_f06_guard``."""
    if implant_id is None:
        return None
    return _validate_clean_nav_str(
        implant_id,
        "implant_id",
        ascii_only=True,
        max_len=_NAV_TRE_ID_MAX_LEN,
        allow_iso_utc=False,
    )


def _strict_nav_tre_real(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise _fail(f"{name}: phải là số thực hữu hạn (không bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise _fail(f"{name}: phải là số vô hướng thực")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise _fail(f"{name}: phải là số thực hữu hạn (không bool)")
    if type(value) not in _NAV_TRE_REAL_SCALAR_TYPES:
        raise _fail(f"{name}: phải là số int/float hoặc scalar numpy tiêu chuẩn")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise _fail(f"{name}: tràn miền float64") from None
    if type(out) is not float or not math.isfinite(out) or abs(out) > _NAV_TRE_MAX_COORD_MM:
        raise _fail(f"{name}: NaN/Inf hoặc ngoài miền số học")
    if positive and out <= 0.0:
        raise _fail(f"{name}: phải > 0")
    return out


def _strict_nav_tre_vec3(raw: Any, name: str) -> Tuple[float, float, float]:
    """Recursively reject bool/np.bool_/overflow across ndarray/UserList/deque/Iterable."""
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set)):
        raise _fail(f"{name}: cần vector 3 tọa độ thực")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 1 or raw.shape[0] != 3:
            raise _fail(f"{name}: cần mảng 1D 3 số thực (không bool)")
        if raw.dtype == object:
            vals = [_strict_nav_tre_real(v, name) for v in raw]
        elif raw.dtype.kind in "iuf":
            vals = [_strict_nav_tre_real(v, name) for v in raw.tolist()]
        else:
            raise _fail(f"{name}: cần kiểu số thực")
        return (vals[0], vals[1], vals[2])
    if not isinstance(raw, Iterable):
        raise _fail(f"{name}: cần iterable 3 số thực")
    vals = []
    for idx, item in enumerate(raw):
        if idx >= 3:
            raise _fail(f"{name}: cần đúng 3 số thực")
        vals.append(_strict_nav_tre_real(item, name))
    if len(vals) != 3:
        raise _fail(f"{name}: cần đúng 3 số thực")
    return (vals[0], vals[1], vals[2])


@_frame_guard
def verify_nav_fiducial_lever_arm_tre(
    fiducials_lps: Any,
    implant_platform_lps: Any,
    implant_apex_lps: Any,
    *,
    fle_rms_mm: float,
    max_allowed_apex_tre_mm: float,
    min_principal_radius_mm: float,
    implant_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Tamper-proof, PHI-free pre-export Fitzpatrick (1998) dynamic-nav lever-arm TRE QC.

    Evaluates exact rigid-body Target Registration Error at both ``implant_platform_lps``
    and ``implant_apex_lps`` (``CBCT_LPS``, mm) given dynamic-navigation fiducials
    ``fiducials_lps`` and caller-supplied ``fle_rms_mm``, ``max_allowed_apex_tre_mm``,
    and ``min_principal_radius_mm`` (zero hardcoded clinical thresholds).

    Returns an ``allow_nan=False`` JSON-safe QC dict with ``status="PASS"|"FAIL"``,
    ``platform_tre_mm``, ``apex_tre_mm``, ``expected_fre_mm``, ``lever_arm_ratio``,
    ``review_status="draft_ai"``, and ``requires_doctor_confirmation=True`` (never
    ``approved``, 0 PHI echo). Fails closed with :class:`NavExportError` on degenerate /
    collinear / invalid inputs.
    """
    from ivn.reg import RegistrationError
    from ivn.reg_stability import (
        FiducialTREPrediction,
        StabilityError,
        predict_fitzpatrick_target_registration_error,
    )

    clean_id = _validate_nav_tre_implant_id(implant_id)
    fle = _strict_nav_tre_real(fle_rms_mm, "fle_rms_mm", positive=True)
    max_allowed = _strict_nav_tre_real(max_allowed_apex_tre_mm, "max_allowed_apex_tre_mm", positive=True)
    min_r = _strict_nav_tre_real(min_principal_radius_mm, "min_principal_radius_mm", positive=True)

    platform = _strict_nav_tre_vec3(implant_platform_lps, "implant_platform_lps")
    apex = _strict_nav_tre_vec3(implant_apex_lps, "implant_apex_lps")

    dx = apex[0] - platform[0]
    dy = apex[1] - platform[1]
    dz = apex[2] - platform[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise _fail("implant platform/apex delta overflow")
    implant_length_mm = math.hypot(dx, math.hypot(dy, dz))
    if not math.isfinite(implant_length_mm) or implant_length_mm <= 1e-9:
        raise _fail("implant_platform_lps trùng implant_apex_lps (chiều dài implant <= 0)")

    try:
        pred = predict_fitzpatrick_target_registration_error(
            fiducials_lps,
            (platform, apex),
            fle_rms_mm=fle,
            max_allowed_tre_mm=max_allowed,
            min_principal_radius_mm=min_r,
        )
    except (StabilityError, RegistrationError, TypeError, ValueError, OverflowError) as exc:
        raise _fail(f"nav TRE prediction failed: {exc}") from exc

    if type(pred) is not FiducialTREPrediction:
        raise _fail("Unexpected prediction type from predict_fitzpatrick_target_registration_error")
    try:
        FiducialTREPrediction.validate(pred)
    except (StabilityError, RegistrationError, TypeError, ValueError) as exc:
        raise _fail(f"Prediction cross-verification failed: {exc}") from exc

    if len(pred.target_tre_mm) != 2:
        raise _fail("Prediction must contain exact platform and apex TRE values")

    platform_tre = float(pred.target_tre_mm[0])
    apex_tre = float(pred.target_tre_mm[1])
    expected_fre = float(pred.rms_fre_mm)
    max_tre = max(platform_tre, apex_tre)
    lever_arm_ratio = max_tre / fle
    apex_to_platform_ratio = apex_tre / platform_tre

    for label_k, val in (
        ("platform_tre_mm", platform_tre),
        ("apex_tre_mm", apex_tre),
        ("expected_fre_mm", expected_fre),
        ("max_tre_mm", max_tre),
        ("lever_arm_ratio", lever_arm_ratio),
        ("apex_to_platform_tre_ratio", apex_to_platform_ratio),
        ("implant_length_mm", implant_length_mm),
    ):
        if not math.isfinite(val) or val <= 0.0:
            raise _fail(f"{label_k}: kết quả không hữu hạn")

    # Guard math.isfinite BEFORE every classification so NaN never falls into PASS.
    reasons: List[str] = []
    if not (math.isfinite(apex_tre) and apex_tre <= max_allowed):
        reasons.append("apex_tre_exceeds_max_allowed")
    if not (math.isfinite(platform_tre) and platform_tre <= max_allowed):
        reasons.append("platform_tre_exceeds_max_allowed")
    passed = (
        len(reasons) == 0
        and math.isfinite(max_tre)
        and max_tre <= max_allowed
        and pred.status == "PASS"
    )
    status = "PASS" if passed else "FAIL"
    if not passed and not reasons:
        reasons.append("tre_qc_failed")

    out: Dict[str, Any] = {
        "schema": _NAV_TRE_SCHEMA_NAME,
        "schema_version": _NAV_TRE_SCHEMA_VERSION,
        "label": RESEARCH_LABEL,
        "coordinate_system": COORDINATE_SYSTEM,
        "unit": UNIT,
        "status": status,
        "passed": passed,
        "reasons": reasons,
        "implant_id": clean_id,
        "n_fiducials": int(pred.n_fiducials),
        "fle_rms_mm": float(fle),
        "max_allowed_apex_tre_mm": float(max_allowed),
        "min_principal_radius_mm": float(min_r),
        "principal_radii_mm": [float(r) for r in pred.principal_radii_mm],
        "expected_fre_mm": expected_fre,
        "platform_tre_mm": platform_tre,
        "apex_tre_mm": apex_tre,
        "max_tre_mm": max_tre,
        "lever_arm_ratio": lever_arm_ratio,
        "apex_to_platform_tre_ratio": apex_to_platform_ratio,
        "implant_length_mm": float(implant_length_mm),
        "phi_free": True,
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
    }
    try:
        json.dumps(out, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _fail(f"nav TRE QC payload không tuần tự hóa JSON an toàn: {exc}") from exc
    return out
