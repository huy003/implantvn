"""S3-DOD1: Real-world clinic CBCT DICOM & IOS mesh preflight / auto-repair engine.

Pure Python + NumPy + SciPy implementation (optional lazy ``pydicom`` helper only).
Zero Qt, VTK, or network imports. Python 3.9+ AST clean.

Design invariants:
- Standard coordinate frame: ``CBCT_LPS`` (mm), right-handed orthogonal basis verified
  via ``ivn.frames.assert_rigid``.
- Zero-PHI guarantee: ``DicomSliceHeader``, ``CbctSeriesPreflightReport``,
  ``IosPreflightReport``, and all raised ``ClinicIntakeError`` messages never store or
  echo patient identifiers, raw DICOM UIDs, or host filesystem paths.
- F06 bone-density safety: dental CBCT manufacturers (including NFKD/homoglyph-folded
  names and supplemental ``HDX``/``PointNix`` signatures) and non-CT modalities are
  strictly locked to ``UNVERIFIED_CBCT_GRAYSCALE`` (``hu_calibrated=False``,
  ``f06_block_quantitative_hu=True``). Even conventional medical CT series are only
  flagged as ``CALIBRATED_MEDICAL_CT_CANDIDATE`` and still require explicit phantom
  verification before any clinical HU / Misch D1–D4 claim.
- Non-destructive IOS repair: caller arrays are never mutated. Closed meshes with
  negative signed volume are auto-flipped (recorded via ``winding_flipped=True``).
  Open scans are never flipped blindly. Split arches exceeding ``max_removed_area_ratio``
  and extreme unit-scale errors fail closed.
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import json
import math
import os
import re
import stat
import sys
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ivn import bone_quality, frames, phi_f06_guard
from ivn.mesh_ops import MeshOpsError, mesh_topology_report
from ivn.mesh_selfint import self_intersections as _self_intersections

__all__ = [
    "ClinicIntakeError",
    "DicomSliceHeader",
    "CbctSeriesCandidate",
    "CbctSeriesPreflightReport",
    "IosPreflightReport",
    "DENTAL_CBCT_MANUFACTURER_TOKENS",
    "hash_series_uid",
    "slice_header_from_pydicom",
    "read_dicom_bytes_safe",
    "list_cbct_series_candidates",
    "audit_cbct_dicom_series",
    "preflight_and_repair_ios_mesh",
]

# Default thresholds matching DoD #1 specification (configurable via keyword args).
DEFAULT_MAX_GANTRY_TILT_DEG: float = 1.0
DEFAULT_MAX_ORTHONORMALITY_TOL: float = 1e-3
DEFAULT_MAX_SHEAR_COS: float = 1e-2
DEFAULT_DUPLICATE_DZ_MM: float = 1e-3
DEFAULT_MAX_GAP_RATIO: float = 1.25
DEFAULT_MIN_STEP_RATIO: float = 0.75
DEFAULT_ANISOTROPY_WARNING_RATIO: float = 2.5
DEFAULT_MAX_DICOM_READ_BYTES: int = 256 * 1024 * 1024
DEFAULT_AREA_TOL_MM2: float = 1e-12
DEFAULT_MAX_REMOVED_AREA_RATIO: float = 0.25
DEFAULT_MIN_IOS_BBOX_MM: float = 10.0
DEFAULT_MAX_IOS_BBOX_MM: float = 300.0
DEFAULT_MIN_TYPICAL_VOXEL_MM: float = 0.05
DEFAULT_MAX_TYPICAL_VOXEL_MM: float = 5.0
DEFAULT_HIGH_MEMORY_BYTES: int = 2 * 1024 * 1024 * 1024
_MAX_SAFE_ABS_COORD: float = 1e100
_MIN_CT_CANDIDATE_INTERCEPT: float = -500.0
_ALLOWED_PHOTOMETRIC: FrozenSet[str] = frozenset({"MONOCHROME1", "MONOCHROME2"})
_ALLOWED_RESCALE_TYPES_CLOSED: FrozenSet[str] = frozenset({"HU", "US", "OD"})
_LOSSY_TRANSFER_SYNTAXES: FrozenSet[str] = frozenset(
    {
        "1.2.840.10008.1.2.4.50",
        "1.2.840.10008.1.2.4.51",
        "1.2.840.10008.1.2.4.81",
        "1.2.840.10008.1.2.4.91",
    }
)
_SUPPORTED_BITS_ALLOCATED: FrozenSet[int] = frozenset({8, 16})

# Dental CBCT signatures covering all DoD #1 manufacturers plus generic cone-beam tokens.
# Combined with ivn.bone_quality.detect_cbct_vendor_family() (which also covers homoglyphs).
DENTAL_CBCT_MANUFACTURER_TOKENS: Tuple[str, ...] = (
    "vatech",
    "planmeca",
    "carestream",
    "morita",
    "newtom",
    "sirona",
    "kavo",
    "acteon",
    "myray",
    "hdx",
    "pointnix",
    "genoray",
    "cbct",
    "conebeam",
    "dental",
    "galileos",
    "orthophos",
    "promax",
    "accuitomo",
    "veraview",
    "rayscan",
    "papaya",
    "dentri",
    "dentsply",
    "dexis",
    "gendex",
    "cefla",
    "owandy",
    "prexion",
    "largev",
    "woodpecker",
    "eighteeth",
    "dynact",
    "artis",
    "carm",
    "oarm",
    "fdct",
    "flatpanel",
    "xoran",
    "minicat",
    "villasistemi",
    "asahiroentgen",
    "point3d",
)

# Extra homoglyph maps (aligned with bone_quality confusable tables) for supplemental tokens.
_VENDOR_HOMOGLYPH_BASE: Dict[int, str] = {
    0x0130: "i", 0x0131: "i", 0x0141: "l", 0x0142: "l",
    0x00D8: "o", 0x00F8: "o", 0x0110: "d", 0x0111: "d",
    0x00DF: "ss", 0x017F: "s",
    0x0410: "a", 0x0430: "a", 0x0412: "b", 0x0432: "b",
    0x0421: "c", 0x0441: "c", 0x0415: "e", 0x0435: "e",
    0x0401: "e", 0x0451: "e", 0x0454: "e",
    0x041D: "h", 0x043D: "h", 0x04BA: "h", 0x04BB: "h",
    0x0406: "i", 0x0456: "i", 0x0407: "i", 0x0457: "i",
    0x0419: "i", 0x0439: "i", 0x0408: "j", 0x0458: "j",
    0x041A: "k", 0x043A: "k", 0x049A: "k", 0x049B: "k",
    0x041C: "m", 0x043C: "m", 0x041E: "o", 0x043E: "o",
    0x0420: "p", 0x0440: "p", 0x0405: "s", 0x0455: "s",
    0x0422: "t", 0x0442: "t", 0x0423: "y", 0x0443: "y",
    0x04AE: "y", 0x04AF: "y", 0x0425: "x", 0x0445: "x",
    0x0474: "v", 0x0475: "v", 0x04CF: "l", 0x04C0: "i",
    0x0501: "d", 0x051B: "q", 0x051D: "w",
    0x0391: "a", 0x03B1: "a", 0x0392: "b", 0x03B2: "b",
    0x0395: "e", 0x03B5: "e", 0x0396: "z", 0x03B6: "z",
    0x0397: "h", 0x03B7: "n", 0x0399: "i", 0x03B9: "i",
    0x039A: "k", 0x03BA: "k", 0x039C: "m", 0x03BC: "m",
    0x039D: "n", 0x03BD: "v", 0x039F: "o", 0x03BF: "o",
    0x03A1: "p", 0x03C1: "p", 0x03A4: "t", 0x03C4: "t",
    0x03A5: "u", 0x03C5: "u", 0x03A7: "x", 0x03C7: "x",
    0x03F2: "c", 0x03F9: "c", 0x03F3: "j", 0x03C3: "s", 0x03C2: "s",
    0x0561: "a", 0x0570: "h", 0x0575: "j", 0x0578: "n", 0x057D: "u", 0x0585: "o",
}
_VENDOR_HOMOGLYPH_MAP = str.maketrans(_VENDOR_HOMOGLYPH_BASE)
_VENDOR_HOMOGLYPH_MAP_ALT = str.maketrans(
    {
        **_VENDOR_HOMOGLYPH_BASE,
        0x04CF: "i",
        0x04C0: "l",
        0x0406: "l",
        0x0456: "l",
        0x0399: "l",
        0x03B9: "l",
        0x03B7: "h",
        0x03BD: "n",
    }
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_HEX64_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
_DOTTED_UID_RE = re.compile(r"\A\d+(?:\.\d+){3,}\Z")
_EMBEDDED_DOTTED_UID_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+){3,}(?![A-Za-z0-9])")
_FORBIDDEN_UNICODE_CATS: FrozenSet[str] = frozenset(
    {"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"}
)
_PATH_DELIMITER_HOMOGLYPH_MAP = str.maketrans(
    {
        0x02D0: ":", 0x02F8: ":", 0x0589: ":", 0x05C3: ":", 0x1365: ":",
        0x1366: ":", 0x1804: ":", 0x205A: ":", 0x205D: ":", 0x2236: ":",
        0x2982: ":", 0x2AF6: ":", 0xA789: ":", 0xFE13: ":", 0xFE55: ":",
        0xFF1A: ":",
        0x2044: "/", 0x2215: "/", 0x29F8: "/", 0xFF0F: "/",
        0x2216: "\\", 0x29F5: "\\", 0x29F9: "\\", 0xFF3C: "\\",
    }
)
_FILE_EXT_PATH_RE = re.compile(
    r"\.(?:dcm|dicom|nii|gz|stl|obj|ply|vtk|vtp|nrrd|mha|mhd|zip|7z|pdf|csv|json|txt|exe|dll|py)\Z",
    re.IGNORECASE,
)
_EXPLICIT_PATH_VALUE_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc)[/]"
    r"|(?<!\w)[~][/\\]"
    r"|(?<!\w)[A-Za-z]:[/\\]"
    r"|\\\\[A-Za-z0-9._-]+\\"
    r"|file:[/]{2,}"
    r")",
    re.IGNORECASE,
)

# Forbidden key hints (zero-echo classification of disallowed dict keys).
_DICOM_FORBIDDEN_KEYS_FOLDED: FrozenSet[str] = frozenset(
    _NON_ALNUM_RE.sub("", tag.lower()) for tag in phi_f06_guard.DICOM_FORBIDDEN_IDENTIFIER_TAGS
)
_EXTRA_PHI_KEY_TOKENS: Tuple[str, ...] = (
    "patient",
    "dob",
    "birthdate",
    "birth",
    "accession",
    "studydate",
    "seriesdate",
    "acquisitiondate",
    "contentdate",
    "filepath",
    "filename",
    "hostpath",
    "localpath",
    "sourcefile",
    "sourcepath",
    "folder",
    "directory",
    "dir",
    "path",
    "phone",
    "email",
    "address",
    "cccd",
    "cmnd",
    "bhyt",
    "mrn",
    "ssn",
    "hoten",
    "benhnhan",
    "ngaysinh",
    "sdt",
    "dienthoai",
    "diachi",
    "mabenhan",
    "sohoso",
    "bacsi",
    "uid",
)

_SLICE_HEADER_FIELDS: FrozenSet[str] = frozenset(
    {
        "instance_number",
        "image_position_patient_mm",
        "image_orientation_patient",
        "pixel_spacing_mm",
        "slice_thickness_mm",
        "rows",
        "cols",
        "modality",
        "manufacturer",
        "rescale_slope",
        "rescale_intercept",
        "gantry_tilt_deg",
        "series_uid_hash",
        "manufacturer_model_name",
        "rescale_type",
        "photometric_interpretation",
        "lossy_compression",
    }
)
_REQUIRED_SLICE_HEADER_KEYS: FrozenSet[str] = frozenset(
    {
        "image_position_patient_mm",
        "image_orientation_patient",
        "pixel_spacing_mm",
        "rows",
        "cols",
        "modality",
        "manufacturer",
    }
)

_ALLOWED_CALIBRATION_STATUSES: FrozenSet[str] = frozenset(
    {
        "UNVERIFIED_CBCT_GRAYSCALE",
        "CALIBRATED_MEDICAL_CT_CANDIDATE",
    }
)
_ALLOWED_IOS_STATUSES: FrozenSet[str] = frozenset({"PASS", "WARN"})
_REPARSE_ATTR = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
_READ_CHUNK_BYTES: int = 1024 * 1024
_CBCT_SERIES_CANDIDATE_FIELDS: FrozenSet[str] = frozenset(
    {
        "series_uid_hash",
        "has_consistent_uid",
        "n_slices",
        "rows",
        "cols",
        "modality",
        "vendor_family",
        "pixel_spacing_mm",
        "estimated_volume_bytes_f32",
        "is_3d_candidate",
        "phi_free",
        "review_status",
        "requires_doctor_confirmation",
    }
)
_CBCT_REPORT_FIELDS: FrozenSet[str] = frozenset(
    {
        "n_slices",
        "rows",
        "cols",
        "sorted_indices",
        "was_reordered",
        "was_reversed",
        "spacing_mm",
        "min_dz_mm",
        "max_dz_mm",
        "median_dz_mm",
        "max_gap_ratio",
        "spacing_rel_jitter",
        "anisotropy_ratio",
        "max_orthonormality_error",
        "gantry_tilt_deg",
        "max_shear_cos",
        "origin_lps_mm",
        "row_dir_lps",
        "col_dir_lps",
        "slice_normal_lps",
        "affine_ijk_to_lps",
        "modality",
        "vendor_family",
        "rescale_present_all_slices",
        "rescale_slope_range",
        "rescale_intercept_range",
        "intensity_calibration_status",
        "intensity_unit",
        "hu_calibrated",
        "f06_block_quantitative_hu",
        "requires_phantom_verification",
        "series_uid_hash",
        "warnings",
        "warnings_vi",
        "phi_free",
        "frame",
        "review_status",
        "requires_doctor_confirmation",
    }
)
_IOS_REPORT_FIELDS: FrozenSet[str] = frozenset(
    {
        "status",
        "status_vi",
        "input_vertices",
        "input_faces",
        "output_vertices",
        "output_faces",
        "removed_nonfinite_vertices",
        "removed_nonfinite_faces",
        "removed_degenerate_faces",
        "removed_repeated_vertex_faces",
        "removed_zero_area_faces",
        "n_components_initial",
        "removed_fragments_count",
        "removed_area_ratio",
        "non_manifold_edges",
        "inconsistent_edges",
        "n_boundary_edges",
        "n_boundary_loops",
        "is_watertight",
        "is_oriented",
        "winding_flipped",
        "signed_volume_mm3",
        "surface_area_mm2",
        "self_intersection_count",
        "bbox_min_mm",
        "bbox_max_mm",
        "bbox_size_mm",
        "warnings",
        "warnings_vi",
        "phi_free",
        "frame",
        "review_status",
        "requires_doctor_confirmation",
    }
)


class ClinicIntakeError(ValueError):
    """Fail-closed clinic intake error with closed ``reason_code`` and zero PHI/path echo."""

    def __init__(self, reason_code: str, message: str) -> None:
        safe_code = reason_code if (type(reason_code) is str and reason_code) else "INTAKE_ERROR"
        safe_msg = message if (type(message) is str and message) else safe_code
        self.reason_code: str = safe_code
        super().__init__(f"{safe_code}: {safe_msg}")


def _is_variation_selector(ch: str) -> bool:
    cp = ord(ch)
    return (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF)


def _has_forbidden_unicode(text: str) -> bool:
    return any(
        ord(ch) < 32
        or ord(ch) == 127
        or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
        or _is_variation_selector(ch)
        for ch in text
    )


def _strict_int(
    value: Any,
    label: str,
    *,
    allow_none: bool = False,
    min_value: Optional[int] = None,
    reason_code: str = "INVALID_SLICE_HEADER",
) -> Optional[int]:
    if value is None:
        if allow_none:
            return None
        raise ClinicIntakeError(reason_code, f"{label} thiếu giá trị số nguyên bắt buộc")
    if isinstance(value, (bool, np.bool_)):
        raise ClinicIntakeError(reason_code, f"{label} không chấp nhận kiểu bool")
    if type(value) is not int and not isinstance(value, np.integer):
        raise ClinicIntakeError(reason_code, f"{label} phải là số nguyên")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ClinicIntakeError(reason_code, f"{label} phải >= {min_value}")
    return ival


def _strict_float(
    value: Any,
    label: str,
    *,
    allow_none: bool = False,
    strictly_positive: bool = False,
    non_negative: bool = False,
    reason_code: str = "INVALID_SLICE_HEADER",
) -> Optional[float]:
    if value is None:
        if allow_none:
            return None
        raise ClinicIntakeError(reason_code, f"{label} thiếu giá trị số thực bắt buộc")
    if isinstance(value, (bool, np.bool_)):
        raise ClinicIntakeError(reason_code, f"{label} không chấp nhận kiểu bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise ClinicIntakeError(reason_code, f"{label} không chấp nhận số phức")
    if type(value) not in (int, float, Decimal) and not isinstance(value, (np.integer, np.floating)):
        raise ClinicIntakeError(reason_code, f"{label} phải là số thực hữu hạn")
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError, InvalidOperation):
        raise ClinicIntakeError(reason_code, f"{label} không chuyển đổi được sang float64") from None
    if not math.isfinite(fval):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", f"{label} chứa NaN hoặc vô cực")
    if strictly_positive and fval <= 0.0:
        raise ClinicIntakeError(reason_code, f"{label} phải > 0")
    if non_negative and fval < 0.0:
        raise ClinicIntakeError(reason_code, f"{label} phải >= 0")
    return fval


def _strict_float_tuple(
    value: Any,
    expected_len: int,
    label: str,
    *,
    strictly_positive: bool = False,
    reason_code: str = "INVALID_SLICE_HEADER",
) -> Tuple[float, ...]:
    if value is None or isinstance(value, (str, bytes, bytearray, dict, set, frozenset, bool, np.bool_)):
        raise ClinicIntakeError(reason_code, f"{label} phải là dãy gồm đúng {expected_len} số thực")
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.shape[0] != expected_len or value.dtype == bool or value.dtype.kind not in "fiu":
            raise ClinicIntakeError(reason_code, f"{label} phải là vector 1D gồm đúng {expected_len} số thực")
        items: List[Any] = list(value.tolist())
    elif isinstance(value, (list, tuple)):
        if len(value) != expected_len:
            raise ClinicIntakeError(reason_code, f"{label} phải gồm đúng {expected_len} số thực")
        items = list(value)
    else:
        raise ClinicIntakeError(reason_code, f"{label} phải là tuple/list/ndarray gồm {expected_len} số thực")
    out: List[float] = []
    for idx, item in enumerate(items):
        fval = _strict_float(
            item,
            f"{label}[{idx}]",
            allow_none=False,
            strictly_positive=strictly_positive,
            reason_code=reason_code,
        )
        assert fval is not None
        out.append(fval)
    return tuple(out)


def _fold_path_delimiters(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_PATH_DELIMITER_HOMOGLYPH_MAP)


def _has_embedded_dotted_uid(text: str) -> bool:
    folded = unicodedata.normalize("NFKC", text)
    return _EMBEDDED_DOTTED_UID_RE.search(folded) is not None


def _has_disallowed_manufacturer_path(folded: str) -> bool:
    if "\\" in folded:
        return True
    if "/" not in folded:
        return False
    if folded.startswith("/") or folded.endswith("/") or "//" in folded:
        return True
    if folded.count("/") >= 2:
        return True
    if folded == ".." or "../" in folded or "/.." in folded or "./" in folded or "/." in folded:
        return True
    for part in folded.split("/"):
        if _FILE_EXT_PATH_RE.search(part.strip()):
            return True
    return False


def _reject_path_or_phi_text(text: str, label: str, *, allow_slash_separator: bool = False) -> None:
    nfkc = unicodedata.normalize("NFKC", text)
    if _has_forbidden_unicode(text) or _has_forbidden_unicode(nfkc):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", f"{label} chứa ký tự điều khiển hoặc Unicode bị cấm")
    folded_delim = _fold_path_delimiters(text)
    if _EXPLICIT_PATH_VALUE_RE.search(text) or _EXPLICIT_PATH_VALUE_RE.search(folded_delim):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", f"{label} chứa đường dẫn tệp bị cấm")
    if not allow_slash_separator:
        if "/" in folded_delim or "\\" in folded_delim:
            raise ClinicIntakeError("PHI_FIELD_REJECTED", f"{label} chứa dấu phân tách đường dẫn bị cấm")
    elif _has_disallowed_manufacturer_path(folded_delim):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", f"{label} chứa đường dẫn tệp bị cấm")
    if _has_embedded_dotted_uid(text):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", f"{label} chứa DICOM UID thô bị cấm")
    if phi_f06_guard.has_explicit_phi_text(text) or phi_f06_guard.has_dicom_numeric_tag(text):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", f"{label} chứa thông tin định danh PHI bị cấm")


def _validate_modality(value: Any) -> str:
    if type(value) is not str:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "modality phải là chuỗi str thuần")
    if _has_forbidden_unicode(value) or _has_forbidden_unicode(unicodedata.normalize("NFKC", value)):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", "modality chứa ký tự điều khiển hoặc Unicode bị cấm")
    stripped = value.strip()
    if not stripped or len(stripped) > 32:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "modality rỗng hoặc vượt giới hạn độ dài")
    _reject_path_or_phi_text(stripped, "modality", allow_slash_separator=False)
    return stripped


def _validate_manufacturer(value: Any) -> str:
    if value is None:
        return ""
    if type(value) is not str:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "manufacturer phải là chuỗi str thuần")
    if len(value) > 128:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "manufacturer vượt giới hạn độ dài")
    if _has_forbidden_unicode(value) or _has_forbidden_unicode(unicodedata.normalize("NFKC", value)):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", "manufacturer chứa ký tự điều khiển hoặc Unicode bị cấm")
    stripped = value.strip()
    if not stripped:
        return ""
    _reject_path_or_phi_text(stripped, "manufacturer", allow_slash_separator=True)
    return stripped


def _validate_opt_manufacturer_model(value: Any) -> Optional[str]:
    if value is None:
        return None
    cleaned = _validate_manufacturer(value)
    return cleaned or None


def _validate_opt_rescale_type(value: Any) -> Optional[str]:
    if value is None:
        return None
    if type(value) is not str:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "rescale_type phải là chuỗi str thuần hoặc None")
    if len(value) > 32:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "rescale_type vượt giới hạn độ dài")
    if _has_forbidden_unicode(value) or _has_forbidden_unicode(unicodedata.normalize("NFKC", value)):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", "rescale_type chứa ký tự điều khiển hoặc Unicode bị cấm")
    stripped = value.strip()
    if not stripped:
        return None
    _reject_path_or_phi_text(stripped, "rescale_type", allow_slash_separator=False)
    upper = stripped.upper()
    if stripped.isascii() and upper in _ALLOWED_RESCALE_TYPES_CLOSED:
        return upper
    return "OTHER"


def _validate_opt_photometric(value: Any) -> Optional[str]:
    if value is None:
        return None
    if type(value) is not str:
        raise ClinicIntakeError("UNSUPPORTED_PIXEL_FORMAT", "photometric_interpretation phải là str thuần hoặc None")
    if _has_forbidden_unicode(value) or _has_forbidden_unicode(unicodedata.normalize("NFKC", value)):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", "photometric_interpretation chứa ký tự Unicode bị cấm")
    stripped = value.strip()
    if not stripped:
        return None
    if not stripped.isascii() or stripped.upper() not in _ALLOWED_PHOTOMETRIC:
        raise ClinicIntakeError(
            "UNSUPPORTED_PIXEL_FORMAT",
            "PhotometricInterpretation không được hỗ trợ (chỉ chấp nhận MONOCHROME1/MONOCHROME2)",
        )
    return stripped.upper()


def _validate_series_uid_hash(value: Any) -> Optional[str]:
    if value is None:
        return None
    if type(value) is not str:
        raise ClinicIntakeError("PHI_FIELD_REJECTED", "series_uid_hash phải là chuỗi str thuần hoặc None")
    stripped = value.strip()
    if not stripped or stripped != value or len(stripped) > 128:
        raise ClinicIntakeError("PHI_FIELD_REJECTED", "series_uid_hash không hợp lệ")
    if _has_forbidden_unicode(stripped):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", "series_uid_hash chứa ký tự Unicode bị cấm")
    if _DOTTED_UID_RE.fullmatch(stripped):
        raise ClinicIntakeError("PHI_FIELD_REJECTED", "từ chối DICOM UID thô; chỉ nhận mã băm series_uid_hash")
    if _EXPLICIT_PATH_VALUE_RE.search(stripped) or "/" in stripped or "\\" in stripped or "." in stripped:
        raise ClinicIntakeError("PHI_FIELD_REJECTED", "series_uid_hash chứa ký tự đường dẫn hoặc UID thô")
    if _HEX64_RE.fullmatch(stripped):
        return stripped.lower()
    try:
        return phi_f06_guard.validate_pseudonymous_id(
            stripped, field_name="series_uid_hash", max_len=128, allow_dot=False
        )
    except phi_f06_guard.PhiF06GuardError:
        raise ClinicIntakeError("PHI_FIELD_REJECTED", "series_uid_hash không đạt chuẩn ẩn danh") from None


def _is_forbidden_phi_key(key: str) -> bool:
    if _has_forbidden_unicode(key) or _has_forbidden_unicode(unicodedata.normalize("NFKC", key)):
        return True
    folded = _fold_vendor_compact(unicodedata.normalize("NFKC", key))
    if folded in _DICOM_FORBIDDEN_KEYS_FOLDED:
        return True
    if any(tok in folded for tok in _EXTRA_PHI_KEY_TOKENS):
        return True
    if phi_f06_guard.has_explicit_phi_text(key) or phi_f06_guard.has_dicom_numeric_tag(key):
        return True
    return False


def _contains_nested_phi_or_spoof(value: Any) -> bool:
    """Recursively inspect unknown-field values to classify hidden/nested PHI as PHI_FIELD_REJECTED."""
    max_depth = 32
    max_nodes = 2000
    stack: List[Tuple[Any, int]] = [(value, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > max_nodes or depth > max_depth:
            return True
        if cur is None:
            continue
        cur_type = type(cur)
        if cur_type is bool or cur_type is int:
            continue
        if cur_type is float:
            if not math.isfinite(cur):
                return True
            continue
        if cur_type is str:
            if (
                _has_forbidden_unicode(cur)
                or _has_forbidden_unicode(unicodedata.normalize("NFKC", cur))
                or _has_embedded_dotted_uid(cur)
                or _EXPLICIT_PATH_VALUE_RE.search(_fold_path_delimiters(cur))
                or phi_f06_guard.has_explicit_phi_text(cur)
                or phi_f06_guard.has_dicom_numeric_tag(cur)
            ):
                return True
            continue
        if cur_type is bytes or cur_type is bytearray:
            try:
                decoded = bytes(cur).decode("utf-8", errors="ignore")
            except (TypeError, ValueError):
                return True
            if decoded and (
                _has_embedded_dotted_uid(decoded)
                or _EXPLICIT_PATH_VALUE_RE.search(_fold_path_delimiters(decoded))
                or phi_f06_guard.has_explicit_phi_text(decoded)
                or phi_f06_guard.has_dicom_numeric_tag(decoded)
            ):
                return True
            continue
        if cur_type is dict:
            for k, v in cur.items():
                if type(k) is not str or _is_forbidden_phi_key(k):
                    return True
                stack.append((v, depth + 1))
            continue
        if cur_type is list or cur_type is tuple or cur_type is set or cur_type is frozenset:
            for item in cur:
                stack.append((item, depth + 1))
            continue
        # Reject subclass spoofing (EvilStr, EvilDict, EvilList, EvilFloat, etc.) under unknown keys.
        if isinstance(cur, (str, bytes, bytearray, dict, list, tuple, set, frozenset)):
            return True
    return False


def _fold_vendor_variants_compact(text: str) -> Tuple[str, ...]:
    no_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    nfkd = unicodedata.normalize("NFKD", no_cf)
    stripped_mn = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    out: List[str] = []
    for cmap in (_VENDOR_HOMOGLYPH_MAP, _VENDOR_HOMOGLYPH_MAP_ALT):
        mapped = stripped_mn.translate(cmap).lower()
        cleaned = "".join(ch for ch in unicodedata.normalize("NFKD", mapped) if unicodedata.category(ch) != "Mn")
        compact = _NON_ALNUM_RE.sub("", cleaned)
        if compact not in out:
            out.append(compact)
    return tuple(out)


def _fold_vendor_compact(text: str) -> str:
    return _fold_vendor_variants_compact(text)[0]


def _is_dental_cbct_manufacturer(
    manufacturer: str,
    model_name: Optional[str] = None,
) -> Tuple[bool, str]:
    """Return ``(is_cbct, vendor_family_enum)`` combining ``bone_quality`` + DoD #1 tokens."""
    parts = [p for p in (manufacturer, model_name) if p]
    if not parts:
        return False, "unknown"
    try:
        vfam = bone_quality.detect_cbct_vendor_family(manufacturer or None, model_name or None)
    except bone_quality.BoneQualityError:
        return True, "cbct_other"
    if vfam != "unknown":
        return True, vfam
    combined = " ".join(parts)
    for compact in _fold_vendor_variants_compact(combined):
        for tok in DENTAL_CBCT_MANUFACTURER_TOKENS:
            if tok in compact:
                return True, "cbct_other"
    return False, "unknown"


@dataclass(frozen=True)
class DicomSliceHeader:
    """Zero-PHI metadata for a single DICOM CT/CBCT slice in ``CBCT_LPS``."""

    instance_number: Optional[int]
    image_position_patient_mm: Tuple[float, float, float]
    image_orientation_patient: Tuple[float, float, float, float, float, float]
    pixel_spacing_mm: Tuple[float, float]
    slice_thickness_mm: Optional[float]
    rows: int
    cols: int
    modality: str
    manufacturer: str
    rescale_slope: Optional[float]
    rescale_intercept: Optional[float]
    gantry_tilt_deg: Optional[float] = 0.0
    series_uid_hash: Optional[str] = None
    manufacturer_model_name: Optional[str] = None
    rescale_type: Optional[str] = None
    photometric_interpretation: Optional[str] = None
    lossy_compression: bool = False

    def __post_init__(self) -> None:
        try:
            phi_f06_guard.validate_strict_dataclass_dict(
                self, _SLICE_HEADER_FIELDS, label="slice_header", expected_type=DicomSliceHeader
            )
        except phi_f06_guard.PhiF06GuardError:
            raise ClinicIntakeError("PHI_FIELD_REJECTED", "DicomSliceHeader chứa trường lạ hoặc sai cấu trúc") from None

        inst = _strict_int(self.instance_number, "instance_number", allow_none=True)
        ipp = _strict_float_tuple(self.image_position_patient_mm, 3, "image_position_patient_mm")
        iop = _strict_float_tuple(self.image_orientation_patient, 6, "image_orientation_patient")
        ps = _strict_float_tuple(
            self.pixel_spacing_mm,
            2,
            "pixel_spacing_mm",
            strictly_positive=True,
            reason_code="INVALID_PIXEL_SPACING",
        )
        thick = _strict_float(
            self.slice_thickness_mm, "slice_thickness_mm", allow_none=True, strictly_positive=True
        )
        rows = _strict_int(self.rows, "rows", allow_none=False, min_value=1)
        cols = _strict_int(self.cols, "cols", allow_none=False, min_value=1)
        mod = _validate_modality(self.modality)
        mfr = _validate_manufacturer(self.manufacturer)
        mdl = _validate_opt_manufacturer_model(self.manufacturer_model_name)
        rtype = _validate_opt_rescale_type(self.rescale_type)
        photo = _validate_opt_photometric(self.photometric_interpretation)
        if type(self.lossy_compression) is not bool:
            raise ClinicIntakeError("INVALID_SLICE_HEADER", "lossy_compression phải là bool thuần")
        slope = _strict_float(
            self.rescale_slope,
            "rescale_slope",
            allow_none=True,
            strictly_positive=True,
            reason_code="INVALID_RESCALE",
        )
        icpt = _strict_float(
            self.rescale_intercept,
            "rescale_intercept",
            allow_none=True,
            reason_code="INVALID_RESCALE",
        )
        tilt = _strict_float(
            self.gantry_tilt_deg,
            "gantry_tilt_deg",
            allow_none=True,
            reason_code="GANTRY_TILT_UNSUPPORTED",
        )
        if tilt is not None and abs(tilt) >= 90.0:
            raise ClinicIntakeError("GANTRY_TILT_UNSUPPORTED", "gantry_tilt_deg ngoài miền (-90, 90)")
        uid_hash = _validate_series_uid_hash(self.series_uid_hash)

        object.__setattr__(self, "instance_number", inst)
        object.__setattr__(self, "image_position_patient_mm", (ipp[0], ipp[1], ipp[2]))
        object.__setattr__(
            self, "image_orientation_patient", (iop[0], iop[1], iop[2], iop[3], iop[4], iop[5])
        )
        object.__setattr__(self, "pixel_spacing_mm", (ps[0], ps[1]))
        object.__setattr__(self, "slice_thickness_mm", thick)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "cols", cols)
        object.__setattr__(self, "modality", mod)
        object.__setattr__(self, "manufacturer", mfr)
        object.__setattr__(self, "manufacturer_model_name", mdl)
        object.__setattr__(self, "rescale_type", rtype)
        object.__setattr__(self, "photometric_interpretation", photo)
        object.__setattr__(self, "lossy_compression", self.lossy_compression)
        object.__setattr__(self, "rescale_slope", slope)
        object.__setattr__(self, "rescale_intercept", icpt)
        object.__setattr__(self, "gantry_tilt_deg", 0.0 if tilt is None else tilt)
        object.__setattr__(self, "series_uid_hash", uid_hash)


def _coerce_slice_header(record: Any) -> DicomSliceHeader:
    if type(record) is DicomSliceHeader:
        try:
            phi_f06_guard.validate_strict_dataclass_dict(
                record, _SLICE_HEADER_FIELDS, label="slice_header", expected_type=DicomSliceHeader
            )
        except phi_f06_guard.PhiF06GuardError:
            raise ClinicIntakeError("PHI_FIELD_REJECTED", "DicomSliceHeader bị sửa đổi hoặc chứa trường lạ") from None
        # Re-construct to guarantee invariants even if caller bypassed __init__ / used object.__setattr__.
        return DicomSliceHeader(
            instance_number=record.instance_number,
            image_position_patient_mm=record.image_position_patient_mm,
            image_orientation_patient=record.image_orientation_patient,
            pixel_spacing_mm=record.pixel_spacing_mm,
            slice_thickness_mm=record.slice_thickness_mm,
            rows=record.rows,
            cols=record.cols,
            modality=record.modality,
            manufacturer=record.manufacturer,
            rescale_slope=record.rescale_slope,
            rescale_intercept=record.rescale_intercept,
            gantry_tilt_deg=record.gantry_tilt_deg,
            series_uid_hash=record.series_uid_hash,
            manufacturer_model_name=record.manufacturer_model_name,
            rescale_type=record.rescale_type,
            photometric_interpretation=record.photometric_interpretation,
            lossy_compression=record.lossy_compression,
        )

    if type(record) is not dict:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "Mỗi header lát cắt phải là DicomSliceHeader hoặc dict thuần")

    for k in record.keys():
        if type(k) is not str:
            raise ClinicIntakeError("INVALID_SLICE_HEADER", "Khóa header lát cắt phải là str thuần")
        if k not in _SLICE_HEADER_FIELDS:
            if _is_forbidden_phi_key(k) or _contains_nested_phi_or_spoof(record[k]):
                raise ClinicIntakeError(
                    "PHI_FIELD_REJECTED",
                    "Phát hiện trường định danh PHI hoặc đường dẫn bị cấm trong header DICOM",
                )
            raise ClinicIntakeError("UNKNOWN_HEADER_FIELD", "Header lát cắt chứa trường không thuộc danh mục cho phép")

    missing = _REQUIRED_SLICE_HEADER_KEYS - set(record.keys())
    if missing:
        raise ClinicIntakeError(
            "INVALID_SLICE_HEADER",
            "Thiếu trường hình học bắt buộc trong header DICOM: " + ", ".join(sorted(missing)),
        )

    return DicomSliceHeader(
        instance_number=record.get("instance_number"),
        image_position_patient_mm=record["image_position_patient_mm"],
        image_orientation_patient=record["image_orientation_patient"],
        pixel_spacing_mm=record["pixel_spacing_mm"],
        slice_thickness_mm=record.get("slice_thickness_mm"),
        rows=record["rows"],
        cols=record["cols"],
        modality=record["modality"],
        manufacturer=record["manufacturer"],
        rescale_slope=record.get("rescale_slope"),
        rescale_intercept=record.get("rescale_intercept"),
        gantry_tilt_deg=record.get("gantry_tilt_deg", 0.0),
        series_uid_hash=record.get("series_uid_hash"),
        manufacturer_model_name=record.get("manufacturer_model_name"),
        rescale_type=record.get("rescale_type"),
        photometric_interpretation=record.get("photometric_interpretation"),
        lossy_compression=record.get("lossy_compression", False),
    )


def hash_series_uid(raw_series_uid: str, *, salt: Optional[bytes] = None) -> str:
    """Compute a deterministic zero-PHI SHA-256 / HMAC-SHA256 digest of a DICOM SeriesInstanceUID."""
    if type(raw_series_uid) is not str or not raw_series_uid.strip():
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "SeriesInstanceUID đầu vào rỗng hoặc sai kiểu")
    payload = raw_series_uid.strip().encode("utf-8")
    if salt is not None:
        if type(salt) is not bytes or not salt:
            raise ClinicIntakeError("INVALID_SLICE_HEADER", "salt phải là bytes không rỗng hoặc None")
        return hmac.new(salt, payload, hashlib.sha256).hexdigest()
    return hashlib.sha256(payload).hexdigest()


def slice_header_from_pydicom(ds: Any, *, series_uid_salt: Optional[bytes] = None) -> DicomSliceHeader:
    """Extract a strictly zero-PHI ``DicomSliceHeader`` from a pydicom Dataset (optional dependency)."""
    if ds is None or not hasattr(ds, "get"):
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "Đối tượng DICOM dataset không hợp lệ")

    raw_uid = ds.get("SeriesInstanceUID", None)
    if raw_uid is None:
        uid_hash: Optional[str] = None
    elif isinstance(raw_uid, str):
        uid_s = str.__str__(raw_uid)
        uid_hash = hash_series_uid(uid_s, salt=series_uid_salt) if uid_s != "" else None
    else:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "SeriesInstanceUID phải là chuỗi str hoặc None")
    raw_inst = ds.get("InstanceNumber", None)
    raw_thick = ds.get("SliceThickness", None)
    raw_slope = ds.get("RescaleSlope", None)
    raw_icpt = ds.get("RescaleIntercept", None)
    raw_tilt = ds.get("GantryDetectorTilt", None)
    raw_mod = ds.get("Modality", "")
    raw_mfr = ds.get("Manufacturer", "")
    if raw_mod is None:
        mod_str = ""
    elif isinstance(raw_mod, str):
        mod_str = str.__str__(raw_mod)
    else:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "Modality phải là chuỗi str hoặc None")
    if raw_mfr is None:
        mfr_str = ""
    elif isinstance(raw_mfr, str):
        mfr_str = str.__str__(raw_mfr)
    else:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "Manufacturer phải là chuỗi str hoặc None")
    raw_ipp = ds.get("ImagePositionPatient", None)
    raw_iop = ds.get("ImageOrientationPatient", None)
    raw_ps = ds.get("PixelSpacing", None)
    raw_rows = ds.get("Rows", None)
    raw_cols = ds.get("Columns", None)

    def _to_seq_floats(val: Any, count: int, label: str) -> Tuple[float, ...]:
        if val is None or isinstance(val, (str, bytes, bytearray, dict, set, frozenset, bool, np.bool_)):
            raise ClinicIntakeError("INVALID_SLICE_HEADER", f"Tag DICOM bắt buộc {label} không phải dãy số")
        try:
            seq = list(val)
        except TypeError:
            raise ClinicIntakeError("INVALID_SLICE_HEADER", f"Tag DICOM {label} không phải dãy số") from None
        if len(seq) != count:
            raise ClinicIntakeError("INVALID_SLICE_HEADER", f"Tag DICOM {label} phải có {count} phần tử")
        vals: List[float] = []
        for idx, elem in enumerate(seq):
            if isinstance(elem, (bool, np.bool_, bytes, bytearray, complex, np.complexfloating)):
                raise ClinicIntakeError("INVALID_SLICE_HEADER", f"Tag DICOM {label}[{idx}] không hợp lệ")
            try:
                f = float(elem)
            except (TypeError, ValueError, OverflowError, InvalidOperation):
                raise ClinicIntakeError("INVALID_SLICE_HEADER", f"Tag DICOM {label}[{idx}] không phải số") from None
            vals.append(f)
        return tuple(vals)

    def _to_opt_float(val: Any, label: str) -> Optional[float]:
        if val is None or (isinstance(val, str) and not val.strip()):
            return None
        if isinstance(val, (bool, np.bool_, bytes, bytearray, complex, np.complexfloating)):
            raise ClinicIntakeError("INVALID_SLICE_HEADER", f"Tag DICOM {label} không hợp lệ")
        try:
            return float(val)
        except (TypeError, ValueError, OverflowError, InvalidOperation):
            raise ClinicIntakeError("INVALID_SLICE_HEADER", f"Tag DICOM {label} không phải số") from None

    def _to_opt_int(val: Any, label: str) -> Optional[int]:
        if val is None or (isinstance(val, str) and not val.strip()):
            return None
        if isinstance(val, (bool, np.bool_, bytes, bytearray, float, Decimal, np.floating, complex, np.complexfloating)):
            raise ClinicIntakeError("INVALID_SLICE_HEADER", f"Tag DICOM {label} phải là số nguyên")
        try:
            return int(val)
        except (TypeError, ValueError, OverflowError):
            raise ClinicIntakeError("INVALID_SLICE_HEADER", f"Tag DICOM {label} không phải số nguyên") from None

    # Reject multi-frame / Enhanced CT cleanly (use ivn.geom.dicom_io.load_series for multi-frame).
    pffg = ds.get("PerFrameFunctionalGroupsSequence", None)
    if pffg is not None:
        try:
            if len(pffg) > 0:
                raise ClinicIntakeError(
                    "MULTIFRAME_UNSUPPORTED",
                    "Không hỗ trợ DICOM multi-frame/Enhanced CT trong preflight đơn khung",
                )
        except TypeError:
            raise ClinicIntakeError(
                "MULTIFRAME_UNSUPPORTED",
                "PerFrameFunctionalGroupsSequence không hợp lệ trong DICOM dataset",
            ) from None
    raw_nf = ds.get("NumberOfFrames", None)
    nf_val = _to_opt_int(raw_nf, "NumberOfFrames")
    if nf_val is not None and nf_val != 1:
        raise ClinicIntakeError(
            "MULTIFRAME_UNSUPPORTED",
            "NumberOfFrames != 1; không hỗ trợ multi-frame trong preflight đơn khung",
        )

    # Pixel format safety checks (K1 §4 #3, R-32: reject BitsStored=0, non-grayscale, ModalityLUTSequence).
    spp = _to_opt_int(ds.get("SamplesPerPixel", None), "SamplesPerPixel")
    if spp is not None and spp != 1:
        raise ClinicIntakeError("UNSUPPORTED_PIXEL_FORMAT", "Chỉ hỗ trợ ảnh xám SamplesPerPixel=1")

    raw_photo = ds.get("PhotometricInterpretation", None)
    if raw_photo is None:
        photo_str: Optional[str] = None
    elif isinstance(raw_photo, str):
        photo_str = _validate_opt_photometric(str.__str__(raw_photo))
    else:
        raise ClinicIntakeError("UNSUPPORTED_PIXEL_FORMAT", "PhotometricInterpretation phải là chuỗi str hoặc None")

    bits_alloc = _to_opt_int(ds.get("BitsAllocated", None), "BitsAllocated")
    if bits_alloc is not None and bits_alloc not in _SUPPORTED_BITS_ALLOCATED:
        raise ClinicIntakeError("UNSUPPORTED_PIXEL_FORMAT", "BitsAllocated không được hỗ trợ (chỉ 8 hoặc 16)")
    bits_stored = _to_opt_int(ds.get("BitsStored", None), "BitsStored")
    if bits_stored is not None:
        max_bits = bits_alloc if bits_alloc is not None else 16
        if not (1 <= bits_stored <= max_bits):
            raise ClinicIntakeError("UNSUPPORTED_PIXEL_FORMAT", "BitsStored không hợp lệ (từ chối 0 hoặc > BitsAllocated)")
    high_bit = _to_opt_int(ds.get("HighBit", None), "HighBit")
    if high_bit is not None:
        if high_bit < 0 or (bits_stored is not None and high_bit != bits_stored - 1):
            raise ClinicIntakeError("UNSUPPORTED_PIXEL_FORMAT", "HighBit phải bằng BitsStored - 1")
    pix_rep = _to_opt_int(ds.get("PixelRepresentation", None), "PixelRepresentation")
    if pix_rep is not None and pix_rep not in (0, 1):
        raise ClinicIntakeError("UNSUPPORTED_PIXEL_FORMAT", "PixelRepresentation phải là 0 hoặc 1")
    mlut = ds.get("ModalityLUTSequence", None)
    if mlut is not None:
        try:
            has_mlut = len(mlut) > 0
        except TypeError:
            has_mlut = True
        if has_mlut:
            raise ClinicIntakeError("UNSUPPORTED_PIXEL_FORMAT", "Không hỗ trợ ModalityLUTSequence phi tuyến")

    # Read ManufacturerModelName and RescaleType without exposing raw untrusted tags.
    raw_mdl = ds.get("ManufacturerModelName", None)
    if raw_mdl is None:
        mdl_str: Optional[str] = None
    elif isinstance(raw_mdl, str):
        mdl_str = str.__str__(raw_mdl)
    else:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "ManufacturerModelName phải là chuỗi str hoặc None")

    raw_rt = ds.get("RescaleType", None)
    if raw_rt is None:
        rt_str: Optional[str] = None
    elif isinstance(raw_rt, str):
        rt_str = str.__str__(raw_rt)
    elif isinstance(raw_rt, (list, tuple)):
        rt_parts: List[str] = []
        for elem in raw_rt:
            if not isinstance(elem, str):
                raise ClinicIntakeError("INVALID_SLICE_HEADER", "RescaleType chứa phần tử không phải str")
            tok = str.__str__(elem).strip()
            if tok and tok not in rt_parts:
                rt_parts.append(tok)
        rt_str = " ".join(rt_parts) or None
    else:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "RescaleType phải là chuỗi str hoặc dãy str")

    # Lossy compression detection (never stores raw TransferSyntaxUID in header/report).
    lossy_flag = False
    raw_lossy = ds.get("LossyImageCompression", None)
    if isinstance(raw_lossy, str) and str.__str__(raw_lossy).strip() == "01":
        lossy_flag = True
    file_meta = getattr(ds, "file_meta", None)
    if file_meta is not None:
        ts_uid = getattr(file_meta, "TransferSyntaxUID", None)
        if ts_uid is not None and str(ts_uid).strip() in _LOSSY_TRANSFER_SYNTAXES:
            lossy_flag = True

    ipp = _to_seq_floats(raw_ipp, 3, "ImagePositionPatient")
    iop = _to_seq_floats(raw_iop, 6, "ImageOrientationPatient")
    ps = _to_seq_floats(raw_ps, 2, "PixelSpacing")
    rows = _to_opt_int(raw_rows, "Rows")
    cols = _to_opt_int(raw_cols, "Columns")
    if rows is None or cols is None:
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "Thiếu Rows hoặc Columns trong DICOM dataset")

    return DicomSliceHeader(
        instance_number=_to_opt_int(raw_inst, "InstanceNumber"),
        image_position_patient_mm=(ipp[0], ipp[1], ipp[2]),
        image_orientation_patient=(iop[0], iop[1], iop[2], iop[3], iop[4], iop[5]),
        pixel_spacing_mm=(ps[0], ps[1]),
        slice_thickness_mm=_to_opt_float(raw_thick, "SliceThickness"),
        rows=rows,
        cols=cols,
        modality=mod_str,
        manufacturer=mfr_str,
        rescale_slope=_to_opt_float(raw_slope, "RescaleSlope"),
        rescale_intercept=_to_opt_float(raw_icpt, "RescaleIntercept"),
        gantry_tilt_deg=_to_opt_float(raw_tilt, "GantryDetectorTilt"),
        series_uid_hash=uid_hash,
        manufacturer_model_name=mdl_str,
        rescale_type=rt_str,
        photometric_interpretation=photo_str,
        lossy_compression=lossy_flag,
    )


def _is_macos_root_alias(parent: Path) -> bool:
    """Allow macOS system root symlinks (/var, /tmp, /etc -> /private/*) only."""
    return sys.platform == "darwin" and parent.is_absolute() and str(parent) in ("/var", "/tmp", "/etc")


def _is_symlink_or_reparse(path: Path) -> bool:
    """Detect symlinks, NTFS junctions, and Windows reparse points without following links."""
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    is_junction_fn = getattr(path, "is_junction", None)
    if callable(is_junction_fn):
        try:
            if bool(is_junction_fn()):
                return True
        except OSError:
            return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    if attrs & _REPARSE_ATTR:
        return True
    return stat.S_ISLNK(st.st_mode)


def _assert_no_symlink_or_reparse_in_chain(target: Path) -> None:
    if _is_symlink_or_reparse(target):
        raise ClinicIntakeError(
            "SYMLINK_OR_REPARSE_POINT_REJECTED",
            "Từ chối đọc tệp qua symlink hoặc reparse point",
        )
    for parent in target.parents:
        if parent == Path(".") or parent == Path(".."):
            continue
        if _is_macos_root_alias(parent):
            continue
        if _is_symlink_or_reparse(parent):
            raise ClinicIntakeError(
                "SYMLINK_OR_REPARSE_POINT_REJECTED",
                "Từ chối đọc tệp có thư mục cha là symlink hoặc reparse point",
            )


def _open_nofollow_posix(candidate: Path) -> Any:
    """Open ``candidate`` step-by-step via ``dir_fd`` + ``O_NOFOLLOW`` without collapsing ``..`` first."""
    o_nofollow = int(getattr(os, "O_NOFOLLOW", 0))
    o_directory = int(getattr(os, "O_DIRECTORY", 0))
    o_nonblock = int(getattr(os, "O_NONBLOCK", 0))
    parts = candidate.parts
    if not parts:
        raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn rỗng")
    if candidate.is_absolute():
        root = parts[0]
        rest = parts[1:]
        fd_stack: List[int] = [os.open(root, os.O_RDONLY | o_directory)]
    else:
        rest = parts
        fd_stack = [os.open(".", os.O_RDONLY | o_directory)]
    if not rest:
        os.close(fd_stack[0])
        raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn không phải tệp thường")
    try:
        for seg in rest[:-1]:
            if seg == ".":
                continue
            if seg == "..":
                if len(fd_stack) > 1:
                    os.close(fd_stack.pop())
                elif not candidate.is_absolute():
                    next_fd = os.open("..", os.O_RDONLY | o_directory | o_nofollow, dir_fd=fd_stack[-1])
                    os.close(fd_stack[0])
                    fd_stack[0] = next_fd
                continue
            if (
                candidate.is_absolute()
                and sys.platform == "darwin"
                and len(fd_stack) == 1
                and seg in ("var", "tmp", "etc")
            ):
                next_fd = os.open(f"/private/{seg}", os.O_RDONLY | o_directory | o_nofollow)
            else:
                next_fd = os.open(seg, os.O_RDONLY | o_directory | o_nofollow, dir_fd=fd_stack[-1])
            fd_stack.append(next_fd)
        final_seg = rest[-1]
        if final_seg in ("", ".", ".."):
            raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn không phải tệp thường")
        file_fd = os.open(final_seg, os.O_RDONLY | o_nofollow | o_nonblock, dir_fd=fd_stack[-1])
    finally:
        for dir_fd in reversed(fd_stack):
            os.close(dir_fd)
    return os.fdopen(file_fd, "rb")


def _read_stream_bounded(fh: Any, max_b: int) -> bytes:
    """Read up to ``max_b + 1`` bytes in bounded chunks (safe for huge ``max_bytes`` values)."""
    chunks: List[bytes] = []
    total = 0
    while total <= max_b:
        to_read = min(_READ_CHUNK_BYTES, max_b - total + 1)
        chunk = fh.read(to_read)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > max_b:
            raise ClinicIntakeError("FILE_TOO_LARGE", "Kích thước tệp vượt giới hạn an toàn cho phép")
    return b"".join(chunks)


def read_dicom_bytes_safe(
    path: Union[str, os.PathLike],
    *,
    max_bytes: int = DEFAULT_MAX_DICOM_READ_BYTES,
) -> bytes:
    """Safely read raw DICOM bytes with zero path echoing and symlink/reparse rejection.

    Handles non-ASCII / Vietnamese folder names on Windows and macOS cleanly while
    rejecting symlinks (including uncollapsed ``symlink/../target`` chains), NTFS
    junctions / reparse points, trailing slashes, non-regular files, and oversized
    inputs without ever echoing any part of the path in error messages.
    """
    max_b = _strict_int(
        max_bytes, "max_bytes", allow_none=False, min_value=1, reason_code="UNSAFE_PATH_REJECTED"
    )
    assert max_b is not None

    try:
        raw = os.fspath(path)
    except TypeError:
        raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Kiểu đường dẫn không hợp lệ") from None
    if isinstance(raw, bytes):
        raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn phải là chuỗi Unicode str hoặc PathLike[str]")
    if type(raw) is not str:
        raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn phải là str thuần hoặc PathLike[str]")
    if not raw or not raw.strip() or "\x00" in raw or _has_forbidden_unicode(raw):
        raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn rỗng hoặc chứa ký tự điều khiển/Unicode bị cấm")
    if raw.endswith(("/", "\\")):
        raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn không phải tệp thường")

    candidate = Path(raw)
    _assert_no_symlink_or_reparse_in_chain(candidate)
    if not candidate.is_absolute():
        _assert_no_symlink_or_reparse_in_chain(Path.cwd() / candidate)

    try:
        st_before = os.lstat(candidate)
    except FileNotFoundError:
        raise ClinicIntakeError("FILE_NOT_FOUND", "Không tìm thấy tệp DICOM") from None
    except PermissionError:
        raise ClinicIntakeError("FILE_ACCESS_DENIED", "Không có quyền truy cập tệp DICOM") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ClinicIntakeError(
                "SYMLINK_OR_REPARSE_POINT_REJECTED",
                "Từ chối đọc tệp qua symlink hoặc reparse point",
            ) from None
        raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Không thể truy cập metadata tệp DICOM") from None

    attrs = int(getattr(st_before, "st_file_attributes", 0) or 0)
    if stat.S_ISLNK(st_before.st_mode) or (attrs & _REPARSE_ATTR):
        raise ClinicIntakeError(
            "SYMLINK_OR_REPARSE_POINT_REJECTED",
            "Từ chối đọc tệp qua symlink hoặc reparse point",
        )
    if not stat.S_ISREG(st_before.st_mode):
        raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn không phải tệp thường")
    if st_before.st_size > max_b:
        raise ClinicIntakeError("FILE_TOO_LARGE", "Kích thước tệp vượt giới hạn an toàn cho phép")

    use_dir_fd = (
        hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "supports_dir_fd")
        and (os.open in os.supports_dir_fd)
    )
    try:
        opener = _open_nofollow_posix(candidate) if use_dir_fd else candidate.open("rb")
        with opener as fh:
            st_open = os.fstat(fh.fileno())
            if not stat.S_ISREG(st_open.st_mode):
                raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Tệp mở không phải tệp thường")
            if (st_open.st_dev, st_open.st_ino) != (st_before.st_dev, st_before.st_ino):
                raise ClinicIntakeError(
                    "SYMLINK_OR_REPARSE_POINT_REJECTED",
                    "Tệp bị thay đổi trong khi mở (TOCTOU)",
                )
            if st_open.st_size > max_b:
                raise ClinicIntakeError("FILE_TOO_LARGE", "Kích thước tệp vượt giới hạn an toàn cho phép")
            data = _read_stream_bounded(fh, max_b)
    except ClinicIntakeError:
        raise
    except FileNotFoundError:
        raise ClinicIntakeError("FILE_NOT_FOUND", "Không tìm thấy tệp DICOM") from None
    except PermissionError:
        raise ClinicIntakeError("FILE_ACCESS_DENIED", "Không có quyền đọc tệp DICOM") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ClinicIntakeError(
                "SYMLINK_OR_REPARSE_POINT_REJECTED",
                "Từ chối đọc tệp qua symlink hoặc reparse point",
            ) from None
        if exc.errno == errno.ENOTDIR:
            raise ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn không phải tệp thường") from None
        raise ClinicIntakeError("FILE_READ_FAILED", "Lỗi hệ thống tệp khi đọc dữ liệu nhị phân") from None

    if len(data) > max_b:
        raise ClinicIntakeError("FILE_TOO_LARGE", "Kích thước tệp vượt giới hạn an toàn cho phép")
    return data


@dataclass(frozen=True)
class CbctSeriesPreflightReport:
    """Frozen JSON-serializable, strictly zero-PHI CBCT/CT series preflight report."""

    n_slices: int
    rows: int
    cols: int
    sorted_indices: Tuple[int, ...]
    was_reordered: bool
    was_reversed: bool
    spacing_mm: Tuple[float, float, float]
    min_dz_mm: float
    max_dz_mm: float
    median_dz_mm: float
    max_gap_ratio: float
    spacing_rel_jitter: float
    anisotropy_ratio: float
    max_orthonormality_error: float
    gantry_tilt_deg: float
    max_shear_cos: float
    origin_lps_mm: Tuple[float, float, float]
    row_dir_lps: Tuple[float, float, float]
    col_dir_lps: Tuple[float, float, float]
    slice_normal_lps: Tuple[float, float, float]
    affine_ijk_to_lps: Tuple[Tuple[float, float, float, float], ...]
    modality: str
    vendor_family: str
    rescale_present_all_slices: bool
    rescale_slope_range: Optional[Tuple[float, float]]
    rescale_intercept_range: Optional[Tuple[float, float]]
    intensity_calibration_status: str
    intensity_unit: str
    hu_calibrated: bool
    f06_block_quantitative_hu: bool
    requires_phantom_verification: bool
    series_uid_hash: Optional[str]
    warnings: Tuple[str, ...]
    warnings_vi: Tuple[str, ...]
    phi_free: bool = True
    frame: str = "CBCT_LPS"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        try:
            phi_f06_guard.validate_strict_dataclass_dict(
                self,
                _CBCT_REPORT_FIELDS,
                label="cbct_report",
                expected_type=CbctSeriesPreflightReport,
            )
        except phi_f06_guard.PhiF06GuardError:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "CbctSeriesPreflightReport bị sửa đổi hoặc chứa trường lạ") from None
        if self.phi_free is not True or self.frame != "CBCT_LPS":
            raise ClinicIntakeError("INVARIANT_VIOLATION", "CbctSeriesPreflightReport bắt buộc phi_free=True, frame=CBCT_LPS")
        if self.review_status != "draft_ai" or self.requires_doctor_confirmation is not True:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "Báo cáo preflight bắt buộc draft_ai và cần bác sĩ xác nhận")
        if self.intensity_calibration_status not in _ALLOWED_CALIBRATION_STATUSES:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "intensity_calibration_status không hợp lệ")
        if self.intensity_unit != bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED:
            raise ClinicIntakeError("F06_VIOLATION", "intensity_unit bắt buộc khóa về GV_uncalibrated")
        if self.modality not in bone_quality.ALLOWED_CALIBRATION_MODALITIES:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "modality trong báo cáo không thuộc danh mục chuẩn")
        if self.vendor_family not in bone_quality.ALLOWED_VENDOR_FAMILIES:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "vendor_family trong báo cáo không thuộc danh mục chuẩn")
        _validate_series_uid_hash(self.series_uid_hash)
        if self.hu_calibrated is not False or self.f06_block_quantitative_hu is not True:
            raise ClinicIntakeError("F06_VIOLATION", "Không được mở khóa HU định lượng khi chưa xác minh phantom")
        if self.requires_phantom_verification is not True:
            raise ClinicIntakeError("F06_VIOLATION", "requires_phantom_verification bắt buộc phải True")

    def to_dict(self) -> Dict[str, Any]:
        self.__post_init__()
        payload: Dict[str, Any] = {
            "frame": self.frame,
            "phi_free": self.phi_free,
            "review_status": self.review_status,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
            "n_slices": int(self.n_slices),
            "rows": int(self.rows),
            "cols": int(self.cols),
            "sorted_indices": list(self.sorted_indices),
            "was_reordered": bool(self.was_reordered),
            "was_reversed": bool(self.was_reversed),
            "spacing_mm": list(self.spacing_mm),
            "min_dz_mm": float(self.min_dz_mm),
            "max_dz_mm": float(self.max_dz_mm),
            "median_dz_mm": float(self.median_dz_mm),
            "max_gap_ratio": float(self.max_gap_ratio),
            "spacing_rel_jitter": float(self.spacing_rel_jitter),
            "anisotropy_ratio": float(self.anisotropy_ratio),
            "max_orthonormality_error": float(self.max_orthonormality_error),
            "gantry_tilt_deg": float(self.gantry_tilt_deg),
            "max_shear_cos": float(self.max_shear_cos),
            "origin_lps_mm": list(self.origin_lps_mm),
            "row_dir_lps": list(self.row_dir_lps),
            "col_dir_lps": list(self.col_dir_lps),
            "slice_normal_lps": list(self.slice_normal_lps),
            "affine_ijk_to_lps": [list(row) for row in self.affine_ijk_to_lps],
            "modality": self.modality,
            "vendor_family": self.vendor_family,
            "rescale_present_all_slices": bool(self.rescale_present_all_slices),
            "rescale_slope_range": None if self.rescale_slope_range is None else list(self.rescale_slope_range),
            "rescale_intercept_range": (
                None if self.rescale_intercept_range is None else list(self.rescale_intercept_range)
            ),
            "intensity_calibration_status": self.intensity_calibration_status,
            "intensity_unit": self.intensity_unit,
            "hu_calibrated": bool(self.hu_calibrated),
            "f06_block_quantitative_hu": bool(self.f06_block_quantitative_hu),
            "requires_phantom_verification": bool(self.requires_phantom_verification),
            "series_uid_hash": self.series_uid_hash,
            "warnings": list(self.warnings),
            "warnings_vi": list(self.warnings_vi),
        }
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
        return payload


def _normalize_modality_enum(raw_modality: str) -> str:
    mod_upper = raw_modality.upper()
    mod_compact = _fold_vendor_compact(raw_modality)
    if raw_modality.isascii() and mod_upper == "CT":
        return "CT"
    if "cbct" in mod_compact or "conebeam" in mod_compact:
        return "CBCT"
    if raw_modality.isascii() and mod_upper in bone_quality.ALLOWED_CALIBRATION_MODALITIES:
        return mod_upper
    return "OTHER_NON_CT"


@dataclass(frozen=True)
class CbctSeriesCandidate:
    """Zero-PHI summary of one DICOM series candidate for explicit multi-series selection."""

    series_uid_hash: Optional[str]
    has_consistent_uid: bool
    n_slices: int
    rows: int
    cols: int
    modality: str
    vendor_family: str
    pixel_spacing_mm: Optional[Tuple[float, float]]
    estimated_volume_bytes_f32: int
    is_3d_candidate: bool
    phi_free: bool = True
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        try:
            phi_f06_guard.validate_strict_dataclass_dict(
                self,
                _CBCT_SERIES_CANDIDATE_FIELDS,
                label="cbct_series_candidate",
                expected_type=CbctSeriesCandidate,
            )
        except phi_f06_guard.PhiF06GuardError:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "CbctSeriesCandidate chứa trường lạ hoặc sai cấu trúc") from None
        if self.phi_free is not True or self.review_status != "draft_ai" or self.requires_doctor_confirmation is not True:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "CbctSeriesCandidate bắt buộc phi_free=True, draft_ai")
        if self.modality not in bone_quality.ALLOWED_CALIBRATION_MODALITIES:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "modality trong CbctSeriesCandidate không hợp lệ")
        if self.vendor_family not in bone_quality.ALLOWED_VENDOR_FAMILIES:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "vendor_family trong CbctSeriesCandidate không hợp lệ")
        _validate_series_uid_hash(self.series_uid_hash)

    def to_dict(self) -> Dict[str, Any]:
        self.__post_init__()
        payload: Dict[str, Any] = {
            "series_uid_hash": self.series_uid_hash,
            "has_consistent_uid": bool(self.has_consistent_uid),
            "n_slices": int(self.n_slices),
            "rows": int(self.rows),
            "cols": int(self.cols),
            "modality": self.modality,
            "vendor_family": self.vendor_family,
            "pixel_spacing_mm": None if self.pixel_spacing_mm is None else list(self.pixel_spacing_mm),
            "estimated_volume_bytes_f32": int(self.estimated_volume_bytes_f32),
            "is_3d_candidate": bool(self.is_3d_candidate),
            "phi_free": self.phi_free,
            "review_status": self.review_status,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
        }
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
        return payload


def list_cbct_series_candidates(
    headers: Sequence[Union[DicomSliceHeader, Mapping[str, Any]]],
) -> Tuple[CbctSeriesCandidate, ...]:
    """Group validated zero-PHI DICOM slice headers into selectable series summaries.

    Never auto-selects a series; callers/clinicians must choose explicitly via
    ``audit_cbct_dicom_series(..., selected_series_uid_hash=...)``.
    """
    if isinstance(headers, (str, bytes, bytearray, dict)) or not isinstance(headers, Sequence):
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "headers phải là dãy các DicomSliceHeader hoặc dict")
    if len(headers) == 0:
        raise ClinicIntakeError("INSUFFICIENT_SLICES", "Không có header lát cắt DICOM nào để liệt kê series")
    parsed: List[DicomSliceHeader] = [_coerce_slice_header(rec) for rec in headers]
    groups: Dict[Optional[str], List[DicomSliceHeader]] = {}
    for h in parsed:
        groups.setdefault(h.series_uid_hash, []).append(h)

    summaries: List[CbctSeriesCandidate] = []
    for uid_hash, items in groups.items():
        n_sl = len(items)
        rows0, cols0 = items[0].rows, items[0].cols
        uniform_shape = all(h.rows == rows0 and h.cols == cols0 for h in items[1:])
        ps_arr = np.asarray([h.pixel_spacing_mm for h in items], dtype=np.float64)
        ps_min = np.min(ps_arr, axis=0)
        ps_max = np.max(ps_arr, axis=0)
        uniform_ps = bool(np.all(ps_max - ps_min <= 1e-8 + 1e-5 * ps_min))
        ps_val: Optional[Tuple[float, float]] = (
            (float(np.median(ps_arr[:, 0])), float(np.median(ps_arr[:, 1])))
            if (uniform_ps and bool(np.all(np.isfinite(ps_arr))))
            else None
        )
        mod_set = {_normalize_modality_enum(h.modality) for h in items}
        mod_enum = next(iter(mod_set)) if len(mod_set) == 1 else "OTHER_NON_CT"
        cbct_fams = set()
        for h in items:
            is_c, vfam = _is_dental_cbct_manufacturer(h.manufacturer, h.manufacturer_model_name)
            if is_c:
                cbct_fams.add(vfam)
        vfam_enum = next(iter(cbct_fams)) if len(cbct_fams) == 1 else ("cbct_other" if cbct_fams else "unknown")
        est_bytes = sum(h.rows * h.cols for h in items) * 4
        is_cand = bool(
            uid_hash is not None
            and n_sl >= 2
            and uniform_shape
            and uniform_ps
            and mod_enum in ("CT", "CBCT")
        )
        summaries.append(
            CbctSeriesCandidate(
                series_uid_hash=uid_hash,
                has_consistent_uid=(uid_hash is not None),
                n_slices=n_sl,
                rows=rows0,
                cols=cols0,
                modality=mod_enum,
                vendor_family=vfam_enum,
                pixel_spacing_mm=ps_val,
                estimated_volume_bytes_f32=est_bytes,
                is_3d_candidate=is_cand,
                phi_free=True,
                review_status="draft_ai",
                requires_doctor_confirmation=True,
            )
        )
    summaries.sort(key=lambda s: (-s.n_slices, s.series_uid_hash is None, s.series_uid_hash or ""))
    return tuple(summaries)


def audit_cbct_dicom_series(
    headers: Sequence[Union[DicomSliceHeader, Mapping[str, Any]]],
    *,
    selected_series_uid_hash: Optional[str] = None,
    max_gantry_tilt_deg: float = DEFAULT_MAX_GANTRY_TILT_DEG,
    max_orthonormality_tol: float = DEFAULT_MAX_ORTHONORMALITY_TOL,
    max_shear_cos: float = DEFAULT_MAX_SHEAR_COS,
    duplicate_dz_mm: float = DEFAULT_DUPLICATE_DZ_MM,
    max_gap_ratio: float = DEFAULT_MAX_GAP_RATIO,
    min_step_ratio: float = DEFAULT_MIN_STEP_RATIO,
    anisotropy_warning_ratio: float = DEFAULT_ANISOTROPY_WARNING_RATIO,
) -> CbctSeriesPreflightReport:
    """Audit CBCT/CT DICOM slice headers for geometry, ordering, zero-PHI, and F06 calibration.

    Sorts slices strictly by projection of ``image_position_patient_mm`` onto the exact
    right-handed slice normal ``row x col`` (never trusts ``instance_number`` alone).
    Fails closed via ``ClinicIntakeError`` on PHI leaks, inconsistent matrix/spacing/IOP,
    gantry tilt, non-orthonormal IOP, duplicate slices, missing slice gaps, or shear.
    """
    tilt_tol = _strict_float(max_gantry_tilt_deg, "max_gantry_tilt_deg", non_negative=True)
    ortho_tol = _strict_float(max_orthonormality_tol, "max_orthonormality_tol", non_negative=True)
    shear_tol = _strict_float(max_shear_cos, "max_shear_cos", non_negative=True)
    dup_tol = _strict_float(duplicate_dz_mm, "duplicate_dz_mm", strictly_positive=True)
    gap_tol = _strict_float(max_gap_ratio, "max_gap_ratio", strictly_positive=True)
    min_step_tol = _strict_float(min_step_ratio, "min_step_ratio", strictly_positive=True)
    aniso_tol = _strict_float(anisotropy_warning_ratio, "anisotropy_warning_ratio", strictly_positive=True)
    assert tilt_tol is not None and ortho_tol is not None and shear_tol is not None
    assert dup_tol is not None and gap_tol is not None and min_step_tol is not None and aniso_tol is not None
    if (
        tilt_tol >= 90.0
        or ortho_tol >= 0.5
        or shear_tol >= 1.0
        or gap_tol <= 1.0
        or min_step_tol >= 1.0
        or aniso_tol < 1.0
    ):
        raise ClinicIntakeError("INVALID_PARAMETER", "Tham số ngưỡng kiểm định DICOM ngoài miền hợp lệ")

    sel_hash = _validate_series_uid_hash(selected_series_uid_hash)
    if isinstance(headers, (str, bytes, bytearray, dict)) or not isinstance(headers, Sequence):
        raise ClinicIntakeError("INVALID_SLICE_HEADER", "headers phải là dãy các DicomSliceHeader hoặc dict")
    if sel_hash is None and len(headers) < 2:
        raise ClinicIntakeError("INSUFFICIENT_SLICES", "Cần ít nhất 2 lát cắt DICOM để kiểm định hình học 3D")

    # Always validate ALL headers first so PHI in an unselected series never slips past.
    parsed: List[DicomSliceHeader] = [_coerce_slice_header(rec) for rec in headers]
    if sel_hash is not None:
        parsed = [h for h in parsed if h.series_uid_hash == sel_hash]
        if not parsed:
            raise ClinicIntakeError("SERIES_NOT_FOUND", "Không tìm thấy series_uid_hash đã chọn trong tập lát cắt")
    if len(parsed) < 2:
        raise ClinicIntakeError("INSUFFICIENT_SLICES", "Cần ít nhất 2 lát cắt DICOM để kiểm định hình học 3D")
    n_slices = len(parsed)

    warnings: List[str] = []
    warnings_vi: List[str] = []

    # 1. Check consistent matrix size, PixelSpacing, IOP, gantry tilt, modality, photometric, and series hash.
    rows0, cols0 = parsed[0].rows, parsed[0].cols
    if any(h.rows != rows0 or h.cols != cols0 for h in parsed[1:]):
        raise ClinicIntakeError(
            "INCONSISTENT_SLICE_GEOMETRY",
            "Kích thước ma trận ảnh (rows/cols) không đồng nhất giữa các lát cắt",
        )

    present_uid_hashes = {h.series_uid_hash for h in parsed if h.series_uid_hash is not None}
    if len(present_uid_hashes) > 1:
        raise ClinicIntakeError(
            "INCONSISTENT_SLICE_GEOMETRY",
            "Phát hiện trộn lẫn nhiều series (series_uid_hash không đồng nhất)",
        )
    if present_uid_hashes and any(h.series_uid_hash is None for h in parsed):
        raise ClinicIntakeError(
            "INCONSISTENT_SLICE_GEOMETRY",
            "Phát hiện lát cắt thiếu series_uid_hash trong series có định danh",
        )
    series_uid_hash: Optional[str] = next(iter(present_uid_hashes)) if present_uid_hashes else None

    present_photos = {h.photometric_interpretation for h in parsed if h.photometric_interpretation is not None}
    if len(present_photos) > 1 or (present_photos and any(h.photometric_interpretation is None for h in parsed)):
        raise ClinicIntakeError(
            "INCONSISTENT_SLICE_GEOMETRY",
            "PhotometricInterpretation không đồng nhất giữa các lát cắt trong cùng series",
        )
    if "MONOCHROME1" in present_photos:
        warnings.append("MONOCHROME1_DISPLAY_INVERTED")
        warnings_vi.append("Ảnh có PhotometricInterpretation=MONOCHROME1 (hiển thị đảo; không đảo giá trị đo).")

    if any(h.lossy_compression for h in parsed):
        warnings.append("LOSSY_COMPRESSION")
        warnings_vi.append("Phát hiện nén lossy trên ít nhất một lát cắt DICOM — cần thận trọng khi đo lường.")

    iop_arr = np.asarray([h.image_orientation_patient for h in parsed], dtype=np.float64)
    ps_arr = np.asarray([h.pixel_spacing_mm for h in parsed], dtype=np.float64)
    ipp_arr = np.asarray([h.image_position_patient_mm for h in parsed], dtype=np.float64)
    tilts = [float(h.gantry_tilt_deg or 0.0) for h in parsed]

    # Per-slice IOP orthonormality & gantry tilt checks (fail closed).
    max_ortho_err = 0.0
    for idx, (iop, tilt) in enumerate(zip(iop_arr, tilts)):
        row_v, col_v = iop[:3], iop[3:]
        row_norm = float(np.linalg.norm(row_v))
        col_norm = float(np.linalg.norm(col_v))
        dot_rc = float(np.dot(row_v, col_v))
        ortho_err = max(abs(row_norm - 1.0), abs(col_norm - 1.0), abs(dot_rc))
        if not math.isfinite(ortho_err) or ortho_err > ortho_tol:
            raise ClinicIntakeError(
                "INVALID_IOP",
                f"Lát #{idx}: ImageOrientationPatient không trực chuẩn (sai số={ortho_err:.4g} > {ortho_tol:.4g})",
            )
        max_ortho_err = max(max_ortho_err, ortho_err)
        if abs(tilt) > tilt_tol:
            raise ClinicIntakeError(
                "GANTRY_TILT_UNSUPPORTED",
                f"Lát #{idx}: góc gantry tilt |{tilt:.3f}°| vượt ngưỡng {tilt_tol:.3f}°",
            )

    iop_spread = float(np.max(np.max(iop_arr, axis=0) - np.min(iop_arr, axis=0)))
    if not math.isfinite(iop_spread) or iop_spread > ortho_tol:
        raise ClinicIntakeError(
            "INCONSISTENT_SLICE_GEOMETRY",
            f"Hướng lát ImageOrientationPatient không đồng nhất giữa các lát (lệch={iop_spread:.4g})",
        )

    ps_min = np.min(ps_arr, axis=0)
    ps_max = np.max(ps_arr, axis=0)
    if not np.all(ps_max - ps_min <= 1e-8 + 1e-5 * ps_min):
        raise ClinicIntakeError(
            "INCONSISTENT_SLICE_GEOMETRY",
            "Khoảng cách điểm ảnh PixelSpacing không đồng nhất giữa các lát",
        )

    if max(tilts) - min(tilts) > 1e-3:
        raise ClinicIntakeError(
            "INCONSISTENT_SLICE_GEOMETRY",
            "Góc gantry tilt không đồng nhất giữa các lát cắt",
        )
    gantry_tilt_deg = float(max(tilts, key=lambda t: (abs(t), t)))

    norm_modalities = {h.modality.upper() for h in parsed}
    if len(norm_modalities) > 1:
        raise ClinicIntakeError(
            "INCONSISTENT_SLICE_GEOMETRY",
            "Modality không đồng nhất giữa các lát cắt trong cùng series",
        )
    report_modality = _normalize_modality_enum(parsed[0].modality)

    # 2. Construct exact permutation-invariant right-handed CBCT_LPS basis (row x col).
    with np.errstate(over="ignore", invalid="ignore"):
        iop_ref = np.median(iop_arr, axis=0)
        ps_ref = np.median(ps_arr, axis=0)
    if not bool(np.all(np.isfinite(iop_ref))) or not bool(np.all(np.isfinite(ps_ref))):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Trung vị hướng lát hoặc PixelSpacing tràn giới hạn float64")

    r_u = iop_ref[:3] / float(np.linalg.norm(iop_ref[:3]))
    c_proj = iop_ref[3:] - float(np.dot(iop_ref[3:], r_u)) * r_u
    c_norm = float(np.linalg.norm(c_proj))
    if not math.isfinite(c_norm) or c_norm <= 1e-6:
        raise ClinicIntakeError("INVALID_IOP", "Vector hàng/cột trong ImageOrientationPatient suy biến")
    c_u = c_proj / c_norm
    n_u = np.cross(r_u, c_u)
    n_norm = float(np.linalg.norm(n_u))
    if not math.isfinite(n_norm) or n_norm <= 1e-6:
        raise ClinicIntakeError("INVALID_IOP", "Không tính được pháp tuyến lát hợp lệ từ row x col")
    n_u = n_u / n_norm

    rot4 = np.eye(4, dtype=np.float64)
    rot4[:3, 0] = r_u
    rot4[:3, 1] = c_u
    rot4[:3, 2] = n_u
    try:
        frames.assert_rigid(rot4, name="cbct_orientation_lps")
    except frames.FrameError:
        raise ClinicIntakeError("INVALID_IOP", "Ma trận hướng lát không thuận tay phải hoặc không trực chuẩn") from None

    # 3. Project IPP onto exact slice normal n_u and sort strictly by physical position.
    pos_ref = np.median(ipp_arr, axis=0)
    rel_proj = (ipp_arr - pos_ref) @ n_u
    if not np.all(np.isfinite(rel_proj)):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Phép chiếu ImagePositionPatient lên pháp tuyến không hữu hạn")

    order_arr = np.argsort(rel_proj, kind="stable")
    sorted_indices = tuple(int(i) for i in order_arr)
    identity_order = tuple(range(n_slices))
    reversed_order = tuple(range(n_slices - 1, -1, -1))
    was_reordered = sorted_indices != identity_order
    was_reversed = sorted_indices == reversed_order

    if was_reordered:
        warnings.append("SLICES_REORDERED_BY_PROJECTED_Z")
        warnings_vi.append("Đã sắp xếp lại thứ tự lát cắt theo vị trí vật lý chiếu lên pháp tuyến row×col.")

    inst_nums = [parsed[i].instance_number for i in sorted_indices]
    if all(v is not None for v in inst_nums) and len(set(inst_nums)) == n_slices:
        inst_ints = [int(v) for v in inst_nums if v is not None]
        is_monotonic_asc = all(inst_ints[i] < inst_ints[i + 1] for i in range(n_slices - 1))
        is_monotonic_desc = all(inst_ints[i] > inst_ints[i + 1] for i in range(n_slices - 1))
        if not (is_monotonic_asc or is_monotonic_desc):
            warnings.append("INSTANCE_NUMBER_ORDER_MISMATCH")
            warnings_vi.append(
                "InstanceNumber không khớp thứ tự Z vật lý; đã bỏ qua InstanceNumber và sắp theo tọa độ IPP."
            )
    else:
        warnings.append("INSTANCE_NUMBER_NON_UNIQUE_OR_MISSING")
        warnings_vi.append("InstanceNumber bị thiếu hoặc trùng; đã sắp lát thuần theo tọa độ IPP.")

    pos_sorted = ipp_arr[order_arr]
    step_vecs = np.diff(pos_sorted, axis=0)
    dz_steps = step_vecs @ n_u
    if not np.all(np.isfinite(dz_steps)):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Khoảng cách giữa các lát cắt không hữu hạn")
    if bool(np.any(dz_steps < dup_tol)):
        raise ClinicIntakeError(
            "DUPLICATE_SLICE_POSITION",
            f"Phát hiện lát cắt trùng vị trí hoặc dz < {dup_tol:.4g} mm",
        )

    min_dz = float(np.min(dz_steps))
    max_dz = float(np.max(dz_steps))
    median_dz = float(np.median(dz_steps))
    if not math.isfinite(median_dz) or median_dz <= 0.0:
        raise ClinicIntakeError("DUPLICATE_SLICE_POSITION", "Khoảng cách lát trung vị không hợp lệ")

    max_gap = max_dz / median_dz
    min_ratio = min_dz / median_dz
    spacing_rel_jitter = float(np.max(np.abs(dz_steps - median_dz) / median_dz))
    if not math.isfinite(max_gap) or max_gap > gap_tol:
        raise ClinicIntakeError(
            "MISSING_SLICE_GAP",
            f"Phát hiện thiếu lát cắt / hở bước lát (max_dz/median_dz={max_gap:.3f} > {gap_tol:.3f})",
        )
    if not math.isfinite(min_ratio) or min_ratio < min_step_tol:
        raise ClinicIntakeError(
            "NON_UNIFORM_SLICE_SPACING",
            f"Bước lát cắt không đồng đều (min_dz/median_dz={min_ratio:.3f} < {min_step_tol:.3f})",
        )
    if spacing_rel_jitter > 0.05:
        warnings.append("MINOR_SPACING_JITTER_WARNING")
        warnings_vi.append(
            f"Khoảng cách lát có dao động nhỏ (jitter={spacing_rel_jitter * 100.0:.1f}%); cần kiểm tra khi đo."
        )

    # Shear / lateral drift relative to slice normal row x col.
    with np.errstate(over="ignore", invalid="ignore"):
        transverse = step_vecs - np.outer(dz_steps, n_u)
        shear_ratios = np.linalg.norm(transverse, axis=1) / dz_steps
        observed_shear = float(np.max(shear_ratios))
    if not math.isfinite(observed_shear) or observed_shear > shear_tol:
        raise ClinicIntakeError(
            "GANTRY_TILT_UNSUPPORTED",
            f"Phát hiện nghiêng/trượt (shear) giữa các lát vượt ngưỡng ({observed_shear:.4g} > {shear_tol:.4g})",
        )
    if abs(gantry_tilt_deg) > 0.1 and observed_shear < 0.25 * math.tan(math.radians(abs(gantry_tilt_deg))):
        warnings.append("GANTRY_TILT_TAG_GEOMETRY_MISMATCH")
        warnings_vi.append("GantryDetectorTilt khác 0 nhưng độ trượt IPP quan sát được thấp hơn nhiều.")

    # PixelSpacing DICOM convention: [row_spacing (sy), col_spacing (sx)].
    sy, sx, sz = float(ps_ref[0]), float(ps_ref[1]), median_dz
    with np.errstate(over="ignore", invalid="ignore"):
        anisotropy_ratio = max(sx, sy, sz) / min(sx, sy, sz)
    if not math.isfinite(anisotropy_ratio):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Tỷ số bất đẳng hướng voxel không hữu hạn")
    if anisotropy_ratio > aniso_tol:
        warnings.append("ANISOTROPIC_SPACING_WARNING")
        warnings_vi.append(
            f"Voxel bất đẳng hướng cao (tỷ số {anisotropy_ratio:.2f} > {aniso_tol:.2f}); "
            "cần lưu ý sai số tái tạo đa mặt phẳng."
        )
    if min(sx, sy, sz) < DEFAULT_MIN_TYPICAL_VOXEL_MM or max(sx, sy, sz) > DEFAULT_MAX_TYPICAL_VOXEL_MM:
        warnings.append("VOXEL_SPACING_OUT_OF_TYPICAL_BOUNDS")
        warnings_vi.append(
            f"Kích thước voxel ngoài miền CBCT/CT thường gặp [{DEFAULT_MIN_TYPICAL_VOXEL_MM}, "
            f"{DEFAULT_MAX_TYPICAL_VOXEL_MM}] mm — kiểm tra lại đơn vị DICOM."
        )
    if n_slices * rows0 * cols0 * 4 > DEFAULT_HIGH_MEMORY_BYTES:
        warnings.append("HIGH_MEMORY_VOLUME_WARNING")
        warnings_vi.append("Ước lượng bộ nhớ volume float32 > 2 GiB; cân nhắc cắt ROI trước khi nạp toàn bộ.")

    thicknesses = [h.slice_thickness_mm for h in parsed if h.slice_thickness_mm is not None]
    if thicknesses:
        if len(thicknesses) < n_slices:
            warnings.append("PARTIAL_SLICE_THICKNESS_MISSING")
            warnings_vi.append("Thiếu SliceThickness trên một số lát cắt trong series.")
        med_thick = float(np.median(thicknesses))
        min_thick = float(min(thicknesses))
        max_thick = float(max(thicknesses))
        if len(thicknesses) >= 2 and (max_thick - min_thick) > 1e-6 + 0.05 * med_thick:
            warnings.append("VARIABLE_SLICE_THICKNESS_WARNING")
            warnings_vi.append("SliceThickness thay đổi giữa các lát cắt trong cùng series.")
        if abs(med_thick - sz) / sz > 0.25 or max(abs(t - sz) for t in thicknesses) / sz > 0.25:
            warnings.append("SLICE_THICKNESS_SPACING_MISMATCH")
            warnings_vi.append("SliceThickness khác biệt >25% so với bước lát vật lý đo được từ IPP.")

    with np.errstate(over="ignore", invalid="ignore"):
        affine = np.eye(4, dtype=np.float64)
        affine[:3, 0] = r_u * sx
        affine[:3, 1] = c_u * sy
        affine[:3, 2] = n_u * sz
        affine[:3, 3] = pos_sorted[0]
        affine_det = float(np.linalg.det(affine[:3, :3]))
    if not bool(np.all(np.isfinite(affine))) or not math.isfinite(affine_det):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Ma trận affine voxel->LPS tràn giới hạn float64")
    if affine_det <= 0.0:
        raise ClinicIntakeError("INVALID_IOP", "Affine voxel->LPS không thuận tay phải")

    # 4. Strict F06 CBCT vs Medical CT Candidate classification across ALL slices.
    rescale_present_all = all(h.rescale_slope is not None and h.rescale_intercept is not None for h in parsed)
    slopes = [float(h.rescale_slope) for h in parsed if h.rescale_slope is not None]
    icpts = [float(h.rescale_intercept) for h in parsed if h.rescale_intercept is not None]
    slope_range: Optional[Tuple[float, float]] = (min(slopes), max(slopes)) if slopes else None
    icpt_range: Optional[Tuple[float, float]] = (min(icpts), max(icpts)) if icpts else None

    if not rescale_present_all:
        warnings.append("MISSING_RESCALE_TAGS")
        warnings_vi.append("Thiếu RescaleSlope hoặc RescaleIntercept trên ít nhất một lát cắt.")
    rescale_uniform = (
        rescale_present_all
        and slope_range is not None
        and icpt_range is not None
        and math.isclose(slope_range[0], slope_range[1], rel_tol=1e-6, abs_tol=1e-9)
        and math.isclose(icpt_range[0], icpt_range[1], rel_tol=1e-6, abs_tol=1e-9)
    )
    if rescale_present_all and not rescale_uniform:
        warnings.append("VARIABLE_RESCALE_TAGS")
        warnings_vi.append("RescaleSlope/RescaleIntercept thay đổi giữa các lát cắt trong series.")

    any_cbct_vendor = False
    any_non_ascii_mfr = False
    any_empty_mfr = False
    cbct_families = set()
    non_empty_mfrs: List[str] = []
    present_rtypes = [h.rescale_type for h in parsed if h.rescale_type is not None]
    rescale_type_ok = (len(present_rtypes) == 0) or (
        len(present_rtypes) == n_slices and all(rt == "HU" for rt in present_rtypes)
    )
    if not rescale_type_ok:
        warnings.append("NON_HU_OR_MIXED_RESCALE_TYPE")
        warnings_vi.append("RescaleType không phải 'HU' hoặc không đồng nhất giữa các lát — khóa về GV chưa hiệu chuẩn.")

    for h in parsed:
        mfr = h.manufacturer
        mdl = h.manufacturer_model_name
        if not mfr:
            any_empty_mfr = True
        else:
            non_empty_mfrs.append(mfr)
            if not mfr.isascii():
                any_non_ascii_mfr = True
        if mdl and not mdl.isascii():
            any_non_ascii_mfr = True
        if mfr or mdl:
            is_cbct_mfr, vfam = _is_dental_cbct_manufacturer(mfr, mdl)
            if is_cbct_mfr:
                any_cbct_vendor = True
                cbct_families.add(vfam)

    vendor_family = next(iter(cbct_families)) if len(cbct_families) == 1 else ("cbct_other" if cbct_families else "unknown")

    if any_non_ascii_mfr:
        warnings.append("NON_ASCII_MANUFACTURER_UNVERIFIED")
        warnings_vi.append("Tên nhà sản xuất/model chứa ký tự non-ASCII chưa xác minh — khóa về GV chưa hiệu chuẩn.")

    unique_non_empty_mfrs = {m.upper() for m in non_empty_mfrs}
    if not any_cbct_vendor and len(unique_non_empty_mfrs) > 1:
        raise ClinicIntakeError(
            "INCONSISTENT_SLICE_GEOMETRY",
            "Phát hiện trộn lẫn nhiều nhà sản xuất máy quét khác nhau trong cùng series",
        )
    if len(unique_non_empty_mfrs) > 1:
        warnings.append("MIXED_MANUFACTURERS_DETECTED")
        warnings_vi.append("Phát hiện trộn lẫn nhiều nhà sản xuất máy quét — khóa toàn bộ series về GV chưa hiệu chuẩn.")

    is_exact_ct_modality = report_modality == "CT"
    is_verified_medical_ct_vendor = False
    if (
        is_exact_ct_modality
        and not any_cbct_vendor
        and not any_non_ascii_mfr
        and not any_empty_mfr
        and rescale_uniform
        and rescale_type_ok
        and slope_range is not None
        and icpt_range is not None
        and slope_range[0] > 0.0
        and icpt_range[1] <= _MIN_CT_CANDIDATE_INTERCEPT
    ):
        probe_mfr = non_empty_mfrs[0]
        unique_mdls = sorted({h.manufacturer_model_name for h in parsed if h.manufacturer_model_name})
        probe_mdl = " ".join(unique_mdls) if unique_mdls else None
        probe_label = f"{probe_mfr} {probe_mdl}".strip() if probe_mdl else probe_mfr
        # Probe ivn.bone_quality public API without modifying it or claiming HU calibration.
        probe = bone_quality.classify_intensity_calibration(
            modality="CT",
            rescale_type="HU",
            phantom_calibrated=False,
            manufacturer=probe_label,
            rescale_slope=slope_range[0],
            rescale_intercept=icpt_range[0],
        )
        is_verified_medical_ct_vendor = probe.reason_code == "CT_HU_TAG_CONFIRMED"

    if is_verified_medical_ct_vendor:
        intensity_calibration_status = "CALIBRATED_MEDICAL_CT_CANDIDATE"
        warnings.append("PHANTOM_VERIFICATION_REQUIRED")
        warnings_vi.append(
            "Ứng viên CT y khoa (cần xác minh phantom và RescaleType='HU' trước khi khẳng định HU / Misch D1–D4)."
        )
    else:
        intensity_calibration_status = "UNVERIFIED_CBCT_GRAYSCALE"
        warnings.append("F06_CBCT_GRAYSCALE_UNCALIBRATED")
        warnings_vi.append(bone_quality.GRAY_VALUE_LABEL)

    affine_tuple = tuple(tuple(float(v) for v in row) for row in affine.tolist())
    return CbctSeriesPreflightReport(
        n_slices=n_slices,
        rows=rows0,
        cols=cols0,
        sorted_indices=sorted_indices,
        was_reordered=was_reordered,
        was_reversed=was_reversed,
        spacing_mm=(sx, sy, sz),
        min_dz_mm=min_dz,
        max_dz_mm=max_dz,
        median_dz_mm=median_dz,
        max_gap_ratio=max_gap,
        spacing_rel_jitter=spacing_rel_jitter,
        anisotropy_ratio=anisotropy_ratio,
        max_orthonormality_error=max_ortho_err,
        gantry_tilt_deg=gantry_tilt_deg,
        max_shear_cos=observed_shear,
        origin_lps_mm=(float(pos_sorted[0, 0]), float(pos_sorted[0, 1]), float(pos_sorted[0, 2])),
        row_dir_lps=(float(r_u[0]), float(r_u[1]), float(r_u[2])),
        col_dir_lps=(float(c_u[0]), float(c_u[1]), float(c_u[2])),
        slice_normal_lps=(float(n_u[0]), float(n_u[1]), float(n_u[2])),
        affine_ijk_to_lps=affine_tuple,
        modality=report_modality,
        vendor_family=vendor_family,
        rescale_present_all_slices=rescale_present_all,
        rescale_slope_range=slope_range,
        rescale_intercept_range=icpt_range,
        intensity_calibration_status=intensity_calibration_status,
        intensity_unit=bone_quality.INTENSITY_UNIT_GV_UNCALIBRATED,
        hu_calibrated=False,
        f06_block_quantitative_hu=True,
        requires_phantom_verification=True,
        series_uid_hash=series_uid_hash,
        warnings=tuple(warnings),
        warnings_vi=tuple(warnings_vi),
        phi_free=True,
        frame="CBCT_LPS",
        review_status="draft_ai",
        requires_doctor_confirmation=True,
    )


def _reject_nested_bools(obj: Any, *, _depth: int = 0) -> None:
    if _depth > 8:
        raise ClinicIntakeError("INVALID_MESH_INPUT", "Cấu trúc mảng lưới lồng quá sâu")
    if isinstance(obj, (bool, np.bool_)):
        raise ClinicIntakeError("INVALID_MESH_INPUT", "vertices/faces không chấp nhận giá trị bool")
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            raise ClinicIntakeError("INVALID_MESH_INPUT", "vertices/faces không chấp nhận dtype bool")
        if obj.dtype == object:
            for item in obj.flat:
                _reject_nested_bools(item, _depth=_depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_nested_bools(item, _depth=_depth + 1)


def _copy_and_validate_mesh_inputs(vertices: Any, faces: Any) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(vertices, (str, bytes, bytearray, dict)) or isinstance(faces, (str, bytes, bytearray, dict)):
        raise ClinicIntakeError("INVALID_MESH_INPUT", "vertices/faces không nhận chuỗi hoặc dict")
    _reject_nested_bools(vertices)
    _reject_nested_bools(faces)
    try:
        raw_v = np.asarray(vertices)
        raw_f = np.asarray(faces)
    except (TypeError, ValueError, OverflowError):
        raise ClinicIntakeError("INVALID_MESH_INPUT", "Không chuyển đổi được vertices/faces sang mảng NumPy") from None

    if raw_v.dtype == bool or raw_v.dtype.kind not in "fiu":
        raise ClinicIntakeError("INVALID_MESH_INPUT", "vertices phải là mảng số thực/nguyên (không nhận bool)")
    if raw_f.dtype == bool or raw_f.dtype.kind not in "iu":
        raise ClinicIntakeError("INVALID_MESH_INPUT", "faces phải là mảng số nguyên (không nhận bool)")
    if raw_v.ndim != 2 or raw_v.shape[1] != 3 or len(raw_v) == 0:
        raise ClinicIntakeError("INVALID_MESH_INPUT", "vertices phải có shape (N, 3) với N >= 1")
    if raw_f.ndim != 2 or raw_f.shape[1] != 3 or len(raw_f) == 0:
        raise ClinicIntakeError("INVALID_MESH_INPUT", "faces phải có shape (M, 3) với M >= 1")

    if int(raw_f.min()) < 0 or int(raw_f.max()) >= len(raw_v):
        raise ClinicIntakeError("INVALID_FACE_INDEX", "Chỉ số đỉnh trong faces nằm ngoài phạm vi [0, N-1]")

    # Always allocate fresh contiguous copies so caller arrays are NEVER mutated.
    v_copy = np.array(raw_v, dtype=np.float64, copy=True, order="C")
    f_copy = np.array(raw_f, dtype=np.int64, copy=True, order="C")
    return v_copy, f_copy


def _scale_safe_triangle_areas(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        e1 = v[f[:, 1]] - v[f[:, 0]]
        e2 = v[f[:, 2]] - v[f[:, 0]]
        if not (bool(np.all(np.isfinite(e1))) and bool(np.all(np.isfinite(e2)))):
            raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Cạnh tam giác tràn giới hạn float64")
        edge_scale = np.maximum(np.max(np.abs(e1), axis=1), np.max(np.abs(e2), axis=1))
        safe_scale = np.where(edge_scale > 0.0, edge_scale, 1.0)
        u1 = e1 / safe_scale[:, None]
        u2 = e2 / safe_scale[:, None]
        areas = 0.5 * np.linalg.norm(np.cross(u1, u2), axis=1) * (edge_scale * edge_scale)
    if not bool(np.all(np.isfinite(areas))):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Diện tích tam giác tràn giới hạn float64")
    return areas


def _edge_connected_components(faces: np.ndarray, n_vertices: int) -> Tuple[int, np.ndarray]:
    """Group faces into connected components via shared undirected edges (handles non-manifold edges)."""
    n_faces = len(faces)
    if n_faces <= 1:
        return n_faces, np.zeros(n_faces, dtype=np.int64)
    a = faces.reshape(-1)
    b = np.roll(faces, -1, axis=1).reshape(-1)
    u = np.minimum(a, b)
    w = np.maximum(a, b)
    if n_vertices < (1 << 32):
        keys = (u.astype(np.uint64) << np.uint64(32)) | w.astype(np.uint64)
        order = np.argsort(keys, kind="stable")
        ks = keys[order]
        same = ks[1:] == ks[:-1]
    else:
        order = np.lexsort((w, u))
        same = (u[order][1:] == u[order][:-1]) & (w[order][1:] == w[order][:-1])
    if not bool(np.any(same)):
        return n_faces, np.arange(n_faces, dtype=np.int64)
    f1 = order[:-1][same] // 3
    f2 = order[1:][same] // 3
    adj = sparse.coo_matrix((np.ones(len(f1), dtype=np.int8), (f1, f2)), shape=(n_faces, n_faces))
    n_comp, labels = connected_components(adj, directed=False)
    return int(n_comp), labels.astype(np.int64, copy=False)


def _weld_coincident_vertices(
    v: np.ndarray,
    f: np.ndarray,
    *,
    rel_tol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """SE(3)-invariant coincident-vertex welding (handles un-welded STL triangle soups & seams).

    Computes distances in two-pass centered, scale-normalized coordinates so translation
    and extreme valid coordinates cannot overflow ``cKDTree``. Exact-only duplicates keep
    original vertex coordinates bit-identical; near-coincident clusters use the mean.
    """
    n_v = int(len(v))
    if n_v <= 1:
        return v, f, 0
    with np.errstate(over="ignore", invalid="ignore"):
        v_min = v.min(axis=0)
        v_max = v.max(axis=0)
        ext = v_max - v_min
        max_ext = float(np.max(ext))
        scale = max(1.0, max_ext)
        v_scaled_in = v / scale
        c0 = v_scaled_in.mean(axis=0, dtype=np.float64)
        c_scaled = c0 + (v_scaled_in - c0).mean(axis=0, dtype=np.float64)
        v_unit = v_scaled_in - c_scaled
    if not (math.isfinite(max_ext) and bool(np.all(np.isfinite(v_unit)))):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Tọa độ lưới không hữu hạn khi hàn đỉnh trùng")

    uniq_unit, first_idx, inv_exact = np.unique(v_unit, axis=0, return_index=True, return_inverse=True)
    n_uniq = int(len(uniq_unit))
    query_r = rel_tol * (1.0 + 1e-12)
    if n_uniq <= 1:
        # Degenerate single point (will fail unit-scale check cleanly).
        return v[first_idx[:1]].copy(), inv_exact[f].astype(np.int64, copy=False), n_v - n_uniq

    from scipy.spatial import cKDTree

    pairs = cKDTree(uniq_unit).query_pairs(r=query_r, output_type="ndarray")
    if len(pairs) == 0:
        if n_uniq == n_v:
            return v, f, 0
        # Exact duplicates only: preserve coordinates bit-identically.
        return (
            np.ascontiguousarray(v[first_idx], dtype=np.float64),
            np.ascontiguousarray(inv_exact[f], dtype=np.int64),
            n_v - n_uniq,
        )

    with np.errstate(over="ignore", invalid="ignore"):
        dists = np.linalg.norm(uniq_unit[pairs[:, 0]] - uniq_unit[pairs[:, 1]], axis=1)
    if not bool(np.all(np.isfinite(dists))):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Khoảng cách đỉnh không hữu hạn khi hàn đỉnh trùng")
    pairs = pairs[dists <= query_r]
    if len(pairs) == 0:
        if n_uniq == n_v:
            return v, f, 0
        return (
            np.ascontiguousarray(v[first_idx], dtype=np.float64),
            np.ascontiguousarray(inv_exact[f], dtype=np.int64),
            n_v - n_uniq,
        )

    parent = np.arange(n_uniq, dtype=np.int64)

    def _find(x: int) -> int:
        root = x
        while int(parent[root]) != root:
            root = int(parent[root])
        cur = x
        while cur != root:
            nxt = int(parent[cur])
            parent[cur] = root
            cur = nxt
        return root

    for a_raw, b_raw in pairs:
        ra = _find(int(a_raw))
        rb = _find(int(b_raw))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    roots_uniq = np.array([_find(i) for i in range(n_uniq)], dtype=np.int64)
    uniq_roots, inv_roots = np.unique(roots_uniq, return_inverse=True)
    n_out = int(len(uniq_roots))
    inv_all = inv_roots[inv_exact]

    # Order-independent cluster centroid computed in normalized coordinates to prevent overflow.
    counts = np.bincount(inv_all, minlength=n_out).astype(np.float64)
    v_sum = np.zeros((n_out, 3), dtype=np.float64)
    np.add.at(v_sum, inv_all, v_unit)
    with np.errstate(over="ignore", invalid="ignore"):
        v_welded = (v_sum / counts[:, None] + c_scaled) * scale
    if not bool(np.all(np.isfinite(v_welded))):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Tọa độ lưới sau khi hàn đỉnh trùng không hữu hạn")
    return (
        np.ascontiguousarray(v_welded, dtype=np.float64),
        np.ascontiguousarray(inv_all[f], dtype=np.int64),
        n_v - n_out,
    )


def _compact_mesh(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    used = np.unique(f)
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    v_out = np.ascontiguousarray(v[used], dtype=np.float64)
    f_out = np.ascontiguousarray(remap[f], dtype=np.int64)
    return v_out, f_out


@dataclass(frozen=True)
class IosPreflightReport:
    """Frozen JSON-serializable, strictly zero-PHI IOS mesh preflight & repair report."""

    status: str
    status_vi: str
    input_vertices: int
    input_faces: int
    output_vertices: int
    output_faces: int
    removed_nonfinite_vertices: int
    removed_nonfinite_faces: int
    removed_degenerate_faces: int
    removed_repeated_vertex_faces: int
    removed_zero_area_faces: int
    n_components_initial: int
    removed_fragments_count: int
    removed_area_ratio: float
    non_manifold_edges: int
    inconsistent_edges: int
    n_boundary_edges: int
    n_boundary_loops: int
    is_watertight: bool
    is_oriented: bool
    winding_flipped: bool
    signed_volume_mm3: Optional[float]
    surface_area_mm2: float
    self_intersection_count: Optional[int]
    bbox_min_mm: Tuple[float, float, float]
    bbox_max_mm: Tuple[float, float, float]
    bbox_size_mm: Tuple[float, float, float]
    warnings: Tuple[str, ...]
    warnings_vi: Tuple[str, ...]
    phi_free: bool = True
    frame: str = "CBCT_LPS"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        try:
            phi_f06_guard.validate_strict_dataclass_dict(
                self,
                _IOS_REPORT_FIELDS,
                label="ios_report",
                expected_type=IosPreflightReport,
            )
        except phi_f06_guard.PhiF06GuardError:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "IosPreflightReport bị sửa đổi hoặc chứa trường lạ") from None
        if self.status not in _ALLOWED_IOS_STATUSES:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "status của IosPreflightReport không hợp lệ")
        if self.phi_free is not True or self.frame != "CBCT_LPS":
            raise ClinicIntakeError("INVARIANT_VIOLATION", "IosPreflightReport bắt buộc phi_free=True, frame=CBCT_LPS")
        if self.review_status != "draft_ai" or self.requires_doctor_confirmation is not True:
            raise ClinicIntakeError("INVARIANT_VIOLATION", "Báo cáo preflight bắt buộc draft_ai và cần bác sĩ xác nhận")
        if not (0.0 <= self.removed_area_ratio <= 1.0) or not math.isfinite(self.removed_area_ratio):
            raise ClinicIntakeError("INVARIANT_VIOLATION", "removed_area_ratio ngoài miền [0, 1]")

    def to_dict(self) -> Dict[str, Any]:
        self.__post_init__()
        payload: Dict[str, Any] = {
            "status": self.status,
            "status_vi": self.status_vi,
            "frame": self.frame,
            "phi_free": self.phi_free,
            "review_status": self.review_status,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
            "input_vertices": int(self.input_vertices),
            "input_faces": int(self.input_faces),
            "output_vertices": int(self.output_vertices),
            "output_faces": int(self.output_faces),
            "removed_nonfinite_vertices": int(self.removed_nonfinite_vertices),
            "removed_nonfinite_faces": int(self.removed_nonfinite_faces),
            "removed_degenerate_faces": int(self.removed_degenerate_faces),
            "removed_repeated_vertex_faces": int(self.removed_repeated_vertex_faces),
            "removed_zero_area_faces": int(self.removed_zero_area_faces),
            "n_components_initial": int(self.n_components_initial),
            "removed_fragments_count": int(self.removed_fragments_count),
            "removed_area_ratio": float(self.removed_area_ratio),
            "non_manifold_edges": int(self.non_manifold_edges),
            "inconsistent_edges": int(self.inconsistent_edges),
            "n_boundary_edges": int(self.n_boundary_edges),
            "n_boundary_loops": int(self.n_boundary_loops),
            "is_watertight": bool(self.is_watertight),
            "is_oriented": bool(self.is_oriented),
            "winding_flipped": bool(self.winding_flipped),
            "signed_volume_mm3": None if self.signed_volume_mm3 is None else float(self.signed_volume_mm3),
            "surface_area_mm2": float(self.surface_area_mm2),
            "self_intersection_count": (
                None if self.self_intersection_count is None else int(self.self_intersection_count)
            ),
            "bbox_min_mm": list(self.bbox_min_mm),
            "bbox_max_mm": list(self.bbox_max_mm),
            "bbox_size_mm": list(self.bbox_size_mm),
            "warnings": list(self.warnings),
            "warnings_vi": list(self.warnings_vi),
        }
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
        return payload


def preflight_and_repair_ios_mesh(
    vertices: Any,
    faces: Any,
    *,
    area_tol_mm2: float = DEFAULT_AREA_TOL_MM2,
    max_removed_area_ratio: float = DEFAULT_MAX_REMOVED_AREA_RATIO,
    min_bbox_extent_mm: float = DEFAULT_MIN_IOS_BBOX_MM,
    max_bbox_extent_mm: float = DEFAULT_MAX_IOS_BBOX_MM,
    check_self_intersections: bool = True,
) -> Tuple[IosPreflightReport, np.ndarray, np.ndarray]:
    """Preflight and non-destructively repair an intraoral scan (IOS) triangle mesh.

    Returns ``(report, repaired_vertices_mm, repaired_faces)`` without mutating caller arrays.
    Steps:
    1. Drop NaN/Inf vertices and faces referencing them.
    2. Drop repeated-vertex and zero-area degenerate triangles.
    3. Keep the largest edge-connected component by surface area; fail closed
       (``REMOVED_AREA_RATIO_EXCEEDED``) if removed area exceeds ``max_removed_area_ratio``.
    4. Check bounding-box scale in mm; fail closed (``SUSPECT_UNIT_SCALE_NOT_MM``) if
       ``max_extent < min_bbox_extent_mm`` or ``max_extent > max_bbox_extent_mm``.
    5. Diagnose non-manifold edges, inconsistent winding, boundary loops, and signed volume;
       auto-flip winding ONLY for closed manifold meshes with negative signed volume.
    6. Detect self-intersections using pure-NumPy ``self_intersections(..., backend="numpy")``.
    """
    tol_area = _strict_float(area_tol_mm2, "area_tol_mm2", non_negative=True, reason_code="INVALID_PARAMETER")
    max_rm_ratio = _strict_float(
        max_removed_area_ratio, "max_removed_area_ratio", non_negative=True, reason_code="INVALID_PARAMETER"
    )
    min_ext = _strict_float(
        min_bbox_extent_mm, "min_bbox_extent_mm", strictly_positive=True, reason_code="INVALID_PARAMETER"
    )
    max_ext = _strict_float(
        max_bbox_extent_mm, "max_bbox_extent_mm", strictly_positive=True, reason_code="INVALID_PARAMETER"
    )
    if type(check_self_intersections) is not bool:
        raise ClinicIntakeError("INVALID_PARAMETER", "check_self_intersections phải là bool thuần")
    assert tol_area is not None and max_rm_ratio is not None and min_ext is not None and max_ext is not None
    if max_rm_ratio >= 1.0 or not (min_ext < max_ext):
        raise ClinicIntakeError("INVALID_PARAMETER", "Tham số biên repair IOS không hợp lệ")

    v_in, f_in = _copy_and_validate_mesh_inputs(vertices, faces)
    input_vertices = int(len(v_in))
    input_faces = int(len(f_in))

    warnings: List[str] = []
    warnings_vi: List[str] = []

    # 1. Remove NaN/Inf vertices & faces referencing them.
    finite_v_mask = np.all(np.isfinite(v_in), axis=1)
    removed_nonfinite_vertices = int(np.sum(~finite_v_mask))
    valid_f_finite = np.all(finite_v_mask[f_in], axis=1)
    removed_nonfinite_faces = int(np.sum(~valid_f_finite))
    f_cur = f_in[valid_f_finite]
    if len(f_cur) == 0:
        raise ClinicIntakeError("EMPTY_REPAIRED_MESH", "Không còn tam giác hợp lệ sau khi loại đỉnh NaN/Inf")

    # Guard against extreme coordinate overflow on surviving vertices.
    surv_v_idx = np.unique(f_cur)
    surv_max_abs = float(np.max(np.abs(v_in[surv_v_idx])))
    if not math.isfinite(surv_max_abs) or surv_max_abs > _MAX_SAFE_ABS_COORD:
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Tọa độ lưới vượt giới hạn số học an toàn (|x| <= 1e100)")

    pre_deg_size = v_in[surv_v_idx].max(axis=0) - v_in[surv_v_idx].min(axis=0)
    pre_deg_max_ext = float(np.max(pre_deg_size))

    if removed_nonfinite_vertices > 0 or removed_nonfinite_faces > 0:
        warnings.append("NONFINITE_ELEMENTS_REMOVED")
        warnings_vi.append(
            f"Đã loại bỏ {removed_nonfinite_vertices} đỉnh và {removed_nonfinite_faces} mặt chứa NaN/Inf."
        )

    # 2. Remove repeated-vertex and zero-area degenerate triangles.
    dup_idx = (f_cur[:, 0] == f_cur[:, 1]) | (f_cur[:, 1] == f_cur[:, 2]) | (f_cur[:, 0] == f_cur[:, 2])
    areas_all = _scale_safe_triangle_areas(v_in, f_cur)
    zero_area = areas_all <= tol_area
    deg_mask = dup_idx | zero_area
    removed_repeated_vertex_faces = int(np.sum(dup_idx))
    removed_zero_area_faces = int(np.sum(~dup_idx & zero_area))
    removed_degenerate_faces = int(np.sum(deg_mask))

    f_clean = f_cur[~deg_mask]
    areas_clean = areas_all[~deg_mask]
    if len(f_clean) == 0:
        # Distinguish a meter/sub-mm scaled mesh whose tiny triangles fell below area_tol_mm2.
        if math.isfinite(pre_deg_max_ext) and 0.0 < pre_deg_max_ext < min_ext:
            raise ClinicIntakeError(
                "SUSPECT_UNIT_SCALE_NOT_MM",
                f"Kích thước hộp bao {pre_deg_max_ext:.4g} < {min_ext:g} mm — nghi sai đơn vị (mét/cm/inch)",
            )
        raise ClinicIntakeError("EMPTY_REPAIRED_MESH", "Không còn tam giác hợp lệ sau khi loại mặt suy biến")

    if removed_degenerate_faces > 0:
        warnings.append("DEGENERATE_FACES_REMOVED")
        warnings_vi.append(
            f"Đã loại bỏ {removed_degenerate_faces} mặt suy biến "
            f"(trùng đỉnh: {removed_repeated_vertex_faces}, diện tích=0: {removed_zero_area_faces})."
        )

    # Compact to referenced finite vertices and weld coincident STL/seam duplicates (SE(3)-invariant).
    v_comp, f_comp = _compact_mesh(v_in, f_clean)
    v_comp, f_comp, n_welded_vertices = _weld_coincident_vertices(v_comp, f_comp)
    if n_welded_vertices > 0:
        warnings.append("DUPLICATE_VERTICES_WELDED")
        warnings_vi.append(
            f"Đã hàn {n_welded_vertices} đỉnh trùng/gần trùng (phổ biến với tệp STL rời cạnh)."
        )
        # Re-check for sliver triangles collapsed by welding.
        dup_post = (f_comp[:, 0] == f_comp[:, 1]) | (f_comp[:, 1] == f_comp[:, 2]) | (f_comp[:, 0] == f_comp[:, 2])
        areas_post = _scale_safe_triangle_areas(v_comp, f_comp)
        zero_post = areas_post <= tol_area
        deg_post = dup_post | zero_post
        if bool(np.any(deg_post)):
            add_rep = int(np.sum(dup_post))
            add_zero = int(np.sum(~dup_post & zero_post))
            add_deg = int(np.sum(deg_post))
            removed_repeated_vertex_faces += add_rep
            removed_zero_area_faces += add_zero
            removed_degenerate_faces += add_deg
            deg_msg_vi = (
                f"Đã loại bỏ {removed_degenerate_faces} mặt suy biến "
                f"(trùng đỉnh: {removed_repeated_vertex_faces}, diện tích=0: {removed_zero_area_faces})."
            )
            if "DEGENERATE_FACES_REMOVED" not in warnings:
                warnings.append("DEGENERATE_FACES_REMOVED")
                warnings_vi.append(deg_msg_vi)
            else:
                deg_idx = warnings.index("DEGENERATE_FACES_REMOVED")
                warnings_vi[deg_idx] = deg_msg_vi
            f_comp = f_comp[~deg_post]
            areas_clean = areas_post[~deg_post]
            if len(f_comp) == 0:
                if math.isfinite(pre_deg_max_ext) and 0.0 < pre_deg_max_ext < min_ext:
                    raise ClinicIntakeError(
                        "SUSPECT_UNIT_SCALE_NOT_MM",
                        f"Kích thước hộp bao {pre_deg_max_ext:.4g} < {min_ext:g} mm — nghi sai đơn vị (mét/cm/inch)",
                    )
                raise ClinicIntakeError("EMPTY_REPAIRED_MESH", "Không còn tam giác hợp lệ sau khi hàn đỉnh trùng")
            v_comp, f_comp = _compact_mesh(v_comp, f_comp)
        else:
            areas_clean = areas_post

    # 3. Connected components: keep largest edge-connected arch component by surface area.
    n_components_initial, labels = _edge_connected_components(f_comp, len(v_comp))
    lbl_order = np.argsort(labels, kind="stable")
    lbl_sorted = labels[lbl_order]
    areas_sorted = areas_clean[lbl_order]
    splits = np.flatnonzero(lbl_sorted[1:] != lbl_sorted[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(lbl_sorted)]))
    comp_areas = [
        math.fsum(float(a) for a in areas_sorted[int(s):int(e)])
        for s, e in zip(starts, ends)
    ]
    total_area = math.fsum(comp_areas)
    if not math.isfinite(total_area) or total_area <= 0.0:
        raise ClinicIntakeError("EMPTY_REPAIRED_MESH", "Tổng diện tích lưới không hợp lệ hoặc bằng 0")

    best_cid = int(max(range(n_components_initial), key=lambda cid: (comp_areas[cid], -cid)))
    best_area = comp_areas[best_cid]
    removed_area = max(0.0, total_area - best_area)
    removed_area_ratio = float(removed_area / total_area)
    removed_fragments_count = n_components_initial - 1

    if removed_area_ratio > max_rm_ratio:
        raise ClinicIntakeError(
            "REMOVED_AREA_RATIO_EXCEEDED",
            f"Mảnh rời bị loại chiếm {removed_area_ratio * 100.0:.1f}% diện tích "
            f"(> {max_rm_ratio * 100.0:.1f}%) — nghi cung răng bị tách đôi",
        )

    if removed_fragments_count > 0:
        keep_mask = labels == best_cid
        f_kept = f_comp[keep_mask]
        v_rep, f_rep = _compact_mesh(v_comp, f_kept)
        warnings.append("STRAY_FRAGMENTS_REMOVED")
        warnings_vi.append(
            f"Đã tách {removed_fragments_count} mảnh rời nhỏ ({removed_area_ratio * 100.0:.2f}% diện tích) "
            "và giữ lại cung răng chính."
        )
    else:
        v_rep, f_rep = v_comp, f_comp

    # 4. Bounding-box scale check (fail closed if units do not look like mm).
    bbox_min = v_rep.min(axis=0)
    bbox_max = v_rep.max(axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        bbox_size = bbox_max - bbox_min
    if not bool(np.all(np.isfinite(bbox_min))) or not bool(np.all(np.isfinite(bbox_max))) or not bool(np.all(np.isfinite(bbox_size))):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Hộp bao lưới IOS không hữu hạn")
    max_extent = float(np.max(bbox_size))
    if not math.isfinite(max_extent) or max_extent <= 0.0:
        raise ClinicIntakeError("SUSPECT_UNIT_SCALE_NOT_MM", "Kích thước hộp bao lưới suy biến về 0")
    if max_extent < min_ext:
        raise ClinicIntakeError(
            "SUSPECT_UNIT_SCALE_NOT_MM",
            f"Kích thước hộp bao tối đa {max_extent:.4g} < {min_ext:g} mm — nghi xuất nhầm đơn vị (mét/cm/inch)",
        )
    if max_extent > max_ext:
        raise ClinicIntakeError(
            "SUSPECT_UNIT_SCALE_NOT_MM",
            f"Kích thước hộp bao tối đa {max_extent:.4g} > {max_ext:g} mm — nghi xuất nhầm đơn vị (micromet)",
        )

    # 5. Topology inspection & safe inward-winding auto-flip on closed manifold meshes only.
    try:
        topo = mesh_topology_report(v_rep, f_rep, area_tol_mm2=tol_area)
    except MeshOpsError:
        raise ClinicIntakeError("TOPOLOGY_CHECK_FAILED", "Không thể phân tích tô-pô lưới IOS") from None

    non_manifold_edges = int(topo.n_nonmanifold_edges)
    inconsistent_edges = int(topo.n_inconsistent_edges)
    n_boundary_edges = int(topo.n_boundary_edges)
    n_boundary_loops = int(len(topo.boundary_loops))
    is_watertight = bool(topo.is_watertight)
    is_oriented = bool(topo.is_oriented and non_manifold_edges == 0)
    surface_area_mm2 = float(topo.surface_area)
    signed_volume_mm3: Optional[float] = None if topo.signed_volume is None else float(topo.signed_volume)
    winding_flipped = False

    if (
        topo.is_closed_manifold
        and non_manifold_edges == 0
        and signed_volume_mm3 is not None
        and signed_volume_mm3 < 0.0
    ):
        f_rep = np.ascontiguousarray(f_rep[:, [0, 2, 1]], dtype=np.int64)
        winding_flipped = True
        try:
            topo_after = mesh_topology_report(v_rep, f_rep, area_tol_mm2=tol_area)
        except MeshOpsError:
            raise ClinicIntakeError("TOPOLOGY_CHECK_FAILED", "Lỗi kiểm chứng tô-pô sau khi đảo hướng mặt") from None
        if (
            not topo_after.is_closed_manifold
            or topo_after.signed_volume is None
            or not math.isfinite(float(topo_after.signed_volume))
            or float(topo_after.signed_volume) <= 0.0
        ):
            raise ClinicIntakeError("TOPOLOGY_CHECK_FAILED", "Kiểm chứng tô-pô sau khi đảo hướng mặt thất bại")
        signed_volume_mm3 = float(topo_after.signed_volume)
        warnings.append("CLOSED_MESH_WINDING_FLIPPED")
        warnings_vi.append("Lưới kín có thể tích âm — đã tự động đảo chiều pháp tuyến hướng ra ngoài.")

    if not math.isfinite(surface_area_mm2) or (
        signed_volume_mm3 is not None and not math.isfinite(signed_volume_mm3)
    ):
        raise ClinicIntakeError("NON_FINITE_GEOMETRY", "Diện tích hoặc thể tích lưới IOS không hữu hạn")

    if non_manifold_edges > 0:
        warnings.append("NON_MANIFOLD_EDGES_DETECTED")
        warnings_vi.append(f"Phát hiện {non_manifold_edges} cạnh non-manifold (>2 mặt dùng chung cạnh).")
    if int(topo.n_pinch_vertices) > 0 or (int(topo.n_nonmanifold_vertices) > 0 and non_manifold_edges == 0):
        warnings.append("NON_MANIFOLD_VERTICES_DETECTED")
        warnings_vi.append(
            f"Phát hiện {int(topo.n_nonmanifold_vertices)} đỉnh non-manifold (pinch vertex)."
        )
    # Detect duplicate unordered faces (e.g., doubled/opposite-wound sheets) without silently deleting them.
    sorted_faces = np.sort(f_rep, axis=1)
    if len(sorted_faces) > 1:
        f_order = np.lexsort((sorted_faces[:, 2], sorted_faces[:, 1], sorted_faces[:, 0]))
        sf_ord = sorted_faces[f_order]
        n_dup_faces = int(np.sum(np.all(sf_ord[1:] == sf_ord[:-1], axis=1)))
        if n_dup_faces > 0:
            warnings.append("DUPLICATE_FACES_DETECTED")
            warnings_vi.append(f"Phát hiện {n_dup_faces} cặp mặt tam giác trùng lặp trên cùng bộ đỉnh.")
    if float(np.min(bbox_size)) <= 1e-6:
        warnings.append("DEGENERATE_FLAT_BBOX_WARNING")
        warnings_vi.append("Lưới bị dẹt 2D (một chiều hộp bao <= 1e-6 mm) — kiểm tra dữ liệu scan.")
    if inconsistent_edges > 0:
        warnings.append("INCONSISTENT_WINDING_DETECTED")
        warnings_vi.append(f"Phát hiện {inconsistent_edges} cạnh có hướng mặt mâu thuẫn.")
    if n_boundary_loops > 0:
        warnings.append("OPEN_MESH_BOUNDARY_LOOPS")
        warnings_vi.append(
            f"Lưới IOS đang hở với {n_boundary_loops} vòng biên ({n_boundary_edges} cạnh biên); "
            "cần đóng đế trước khi xuất máng."
        )
    if topo.is_closed_manifold and signed_volume_mm3 is not None and signed_volume_mm3 <= 0.0:
        warnings.append("DEGENERATE_ZERO_VOLUME_WARNING")
        warnings_vi.append("Lưới kín có thể tích có dấu <= 0 sau kiểm tra — cần bác sĩ kiểm tra.")

    # 6. Pure-NumPy self-intersection check (never fabricate 0 if uncomputed or failed).
    si_count: Optional[int]
    if not check_self_intersections:
        si_count = None
        warnings.append("SELF_INTERSECTION_CHECK_SKIPPED")
        warnings_vi.append("Chưa kiểm tra tự giao lưới (si=None).")
    else:
        try:
            si_res = _self_intersections(
                v_rep,
                f_rep,
                check_patch=True,
                backend="numpy",
                return_pairs=False,
            )
            si_count = int(si_res[0])
        except Exception:  # noqa: BLE001 - fail closed to None rather than fabricating 0
            si_count = None
            warnings.append("SELF_INTERSECTION_CHECK_FAILED")
            warnings_vi.append("Không kiểm tra được tự giao lưới (fail closed: si=None).")

    if si_count is not None and si_count > 0:
        warnings.append("SELF_INTERSECTIONS_DETECTED")
        warnings_vi.append(f"Phát hiện {si_count} cặp tam giác tự giao cắt.")

    is_clean_pass = (
        not warnings
        and is_watertight
        and is_oriented
        and bool(topo.is_closed_manifold)
        and non_manifold_edges == 0
        and inconsistent_edges == 0
        and signed_volume_mm3 is not None
        and signed_volume_mm3 > 0.0
        and si_count == 0
    )
    if is_clean_pass:
        status = "PASS"
        status_vi = "Lưới IOS sạch, kín, hướng ra ngoài, không tự giao — sẵn sàng kiểm tra bác sĩ."
    else:
        status = "WARN"
        status_vi = "Lưới IOS đã qua tiền xử lý/kiểm tra nhưng còn cảnh báo hình học — cần bác sĩ xác nhận."

    v_out = np.ascontiguousarray(v_rep, dtype=np.float64)
    f_out = np.ascontiguousarray(f_rep, dtype=np.int64)
    report = IosPreflightReport(
        status=status,
        status_vi=status_vi,
        input_vertices=input_vertices,
        input_faces=input_faces,
        output_vertices=int(len(v_out)),
        output_faces=int(len(f_out)),
        removed_nonfinite_vertices=removed_nonfinite_vertices,
        removed_nonfinite_faces=removed_nonfinite_faces,
        removed_degenerate_faces=removed_degenerate_faces,
        removed_repeated_vertex_faces=removed_repeated_vertex_faces,
        removed_zero_area_faces=removed_zero_area_faces,
        n_components_initial=n_components_initial,
        removed_fragments_count=removed_fragments_count,
        removed_area_ratio=removed_area_ratio,
        non_manifold_edges=non_manifold_edges,
        inconsistent_edges=inconsistent_edges,
        n_boundary_edges=n_boundary_edges,
        n_boundary_loops=n_boundary_loops,
        is_watertight=is_watertight,
        is_oriented=is_oriented,
        winding_flipped=winding_flipped,
        signed_volume_mm3=signed_volume_mm3,
        surface_area_mm2=surface_area_mm2,
        self_intersection_count=si_count,
        bbox_min_mm=(float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2])),
        bbox_max_mm=(float(bbox_max[0]), float(bbox_max[1]), float(bbox_max[2])),
        bbox_size_mm=(float(bbox_size[0]), float(bbox_size[1]), float(bbox_size[2])),
        warnings=tuple(warnings),
        warnings_vi=tuple(warnings_vi),
        phi_free=True,
        frame="CBCT_LPS",
        review_status="draft_ai",
        requires_doctor_confirmation=True,
    )
    return report, v_out, f_out
