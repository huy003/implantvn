"""S3-DOD6: Zero-dependency printable Vietnamese surgical drill-sheet & FDI implant-map exporter.

Provides Blue Sky Plan Surgical Drill Report parity (DoD #6) using only the Python
standard library and NumPy (Python 3.9+ AST clean, zero matplotlib/Qt/VTK/network imports):

- Strict frozen input dataclasses (``SurgicalCardInput``, ``SurgicalImplantRow``,
  ``DrillStepRow``, ``QcSummaryItem``) with fail-closed zero-echo PHI, DICOM tag,
  filesystem-path, external-URL, and F06 uncalibrated CBCT HU guards reusing
  ``ivn.phi_f06_guard`` and ``ivn.report_guard``.
- Pure well-formed vector SVG generators (``render_fdi_arch_svg`` and
  ``render_drill_depth_svg``) verified via ``xml.etree.ElementTree.fromstring`` with
  strict ``html.escape(..., quote=True)`` on every dynamic string.
- Self-contained offline printable A4 Vietnamese HTML drill sheet
  (``render_surgical_card_html``) with unmistakable demo/research watermarks when
  synthetic/research-only, QC traffic-light checklist, and mandatory clinician sign-off.
- Atomic cross-platform bundle export (``export_surgical_card``) via ``ivn.atomic_io``
  rejecting symlinks and Windows NTFS reparse points and returning SHA-256 digests.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union
import unicodedata
import xml.etree.ElementTree as ET

import numpy as np

from ivn.atomic_io import atomic_replace_with_retry
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    has_dicom_numeric_tag,
    has_explicit_phi_text,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_pseudonymous_id,
    validate_strict_dataclass_dict,
)
from ivn.report_guard import (
    check_narrative_approval_claims,
    check_narrative_f06,
    check_narrative_phi,
)

__all__ = [
    "ALLOWED_CATALOG_PROVENANCE",
    "ALLOWED_QC_STATUSES",
    "ALLOWED_REVIEW_STATUSES",
    "CATALOG_PROVENANCE_SYNTHETIC",
    "CATALOG_PROVENANCE_VERIFIED",
    "CLINICIAN_SIGNOFF_LABEL",
    "DEMO_WATERMARK_TEXT",
    "DrillStepRow",
    "LOWER_FDI_ORDER",
    "QcSummaryItem",
    "SCHEMA_VERSION",
    "SURGICAL_CARD_HEADER_TITLE",
    "SurgicalCardError",
    "SurgicalCardExportResult",
    "SurgicalCardInput",
    "SurgicalImplantRow",
    "UNMEASURED_TEXT",
    "UPPER_FDI_ORDER",
    "VALID_FDI_TEETH",
    "export_surgical_card",
    "render_drill_depth_svg",
    "render_fdi_arch_svg",
    "render_surgical_card_html",
]


class SurgicalCardError(ValueError):
    """Fail-closed domain error for surgical drill-card validation, rendering, and export.

    Never echoes rejected PHI, DICOM tags, filesystem paths, or F06 claims.
    """


SCHEMA_VERSION = "dibix.surgical_card.v1"

CATALOG_PROVENANCE_VERIFIED = "VERIFIED_VENDOR"
CATALOG_PROVENANCE_SYNTHETIC = "SYNTHETIC_DEMO_ONLY"
ALLOWED_CATALOG_PROVENANCE: FrozenSet[str] = frozenset(
    {CATALOG_PROVENANCE_VERIFIED, CATALOG_PROVENANCE_SYNTHETIC}
)

ALLOWED_QC_STATUSES: FrozenSet[str] = frozenset({"PASS", "WARN", "BLOCK"})
ALLOWED_REVIEW_STATUSES: FrozenSet[str] = frozenset({"draft_ai", "reviewed", "approved"})

UPPER_FDI_ORDER: Tuple[int, ...] = (
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
)
LOWER_FDI_ORDER: Tuple[int, ...] = (
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
)
VALID_FDI_TEETH: FrozenSet[int] = frozenset(UPPER_FDI_ORDER + LOWER_FDI_ORDER)

DEMO_WATERMARK_TEXT = "BẢN DEMO / NGHIÊN CỨU — KHÔNG DÙNG TRÊN BỆNH NHÂN"
SURGICAL_CARD_HEADER_TITLE = "DIBIX Studio · DIBIX Implant — Phiếu Phẫu Thuật & Bản Đồ Mũi Khoan"
CLINICIAN_SIGNOFF_LABEL = "Bác sĩ phụ trách ký xác nhận trước phẫu thuật"
UNMEASURED_TEXT = "không đo được"

_EXPORT_HTML_FILENAME = "surgical_drill_card.html"
_EXPORT_SVG_FILENAME = "fdi_arch_map.svg"
_EXPORT_MANIFEST_FILENAME = "surgical_card_manifest.json"

_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_IO_REPARSE_TAG_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
_IO_REPARSE_TAG_SYMLINK = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
_LINK_REPARSE_TAGS: Tuple[int, int] = (_IO_REPARSE_TAG_MOUNT_POINT, _IO_REPARSE_TAG_SYMLINK)

_FORBIDDEN_UNICODE_CATS: FrozenSet[str] = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_EXTERNAL_URL_RE = re.compile(
    r"(?:(?:https?|ftp|file|smb|cifs|sftp|javascript|vbscript)\s*:"
    r"|\bdata\s*:\s*(?:(?:text|image|application|audio|video)/|base64))",
    re.IGNORECASE,
)
_LOCAL_REL_MEDIA_PATH_RE = re.compile(
    r"(?:^|(?<=[\s\"'=:(\[{<,|;]))[A-Za-z0-9._-]+/[A-Za-z0-9._/-]+\.(?:dcm|dicom|nii(?:\.gz)?|nrrd|mhd|mha|stl|ply|obj)\b",
    re.IGNORECASE,
)
_CSS_IMPORT_RE = re.compile(r"@import\b", re.IGNORECASE)
_FORBIDDEN_HTML_OUTPUT_RE = re.compile(
    r"(?:https?://|<script\b|@import\b|\bdata\s*:\s*(?:text|image|application|audio|video)/)",
    re.IGNORECASE,
)
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_GRID_TOL = Decimal("1e-9")


# ---------------------------------------------------------------------------
# Strict zero-echo validation helpers
# ---------------------------------------------------------------------------
def _safe_field(name: str) -> str:
    if type(name) is str and name.strip() and len(name) <= 64 and name.isascii():
        return name.strip()
    return "field"


def _is_bool_like(value: object) -> bool:
    return isinstance(value, (bool, np.bool_)) or type(value).__name__ == "bool_"


def _require_bool(value: object, field_name: str) -> bool:
    sf = _safe_field(field_name)
    if type(value) is not bool:
        raise SurgicalCardError(f"{sf}: INVALID_BOOL_TYPE")
    return value


def _require_int(
    value: object,
    field_name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    sf = _safe_field(field_name)
    if _is_bool_like(value) or type(value) not in (int, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32):
        raise SurgicalCardError(f"{sf}: INVALID_INT_TYPE")
    iv = int(value)  # type: ignore[arg-type]
    if min_value is not None and iv < min_value:
        raise SurgicalCardError(f"{sf}: INT_BELOW_MIN")
    if max_value is not None and iv > max_value:
        raise SurgicalCardError(f"{sf}: INT_ABOVE_MAX")
    return iv


def _require_finite_float(
    value: object,
    field_name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    sf = _safe_field(field_name)
    if _is_bool_like(value):
        raise SurgicalCardError(f"{sf}: INVALID_NUMBER_TYPE")
    if type(value) not in (int, float, np.int8, np.int16, np.int32, np.int64, np.float16, np.float32, np.float64):
        raise SurgicalCardError(f"{sf}: INVALID_NUMBER_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        raise SurgicalCardError(f"{sf}: NUMBER_OVERFLOW") from None
    if not math.isfinite(fv):
        raise SurgicalCardError(f"{sf}: NON_FINITE_NUMBER")
    if strictly_positive and fv <= 0.0:
        raise SurgicalCardError(f"{sf}: NON_POSITIVE_NUMBER")
    if min_value is not None and fv < min_value:
        raise SurgicalCardError(f"{sf}: NUMBER_BELOW_MIN")
    if max_value is not None and fv > max_value:
        raise SurgicalCardError(f"{sf}: NUMBER_ABOVE_MAX")
    return 0.0 if fv == 0.0 else fv


def _require_fdi(value: object, field_name: str = "site_fdi") -> int:
    sf = _safe_field(field_name)
    fdi = _require_int(value, sf)
    if fdi not in VALID_FDI_TEETH:
        raise SurgicalCardError(f"{sf}: INVALID_FDI_TOOTH")
    return fdi


def _has_forbidden_chars(text: str, *, allow_newlines: bool) -> bool:
    for ch in text:
        if allow_newlines and ch in ("\n", "\t"):
            continue
        code = ord(ch)
        if code < 32 or code == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS:
            return True
    return False


def _require_pseudonymous_id(value: object, field_name: str, *, max_len: int = 128) -> str:
    sf = _safe_field(field_name)
    if type(value) is not str:
        raise SurgicalCardError(f"{sf}: INVALID_ID_TYPE")
    try:
        return validate_pseudonymous_id(value, field_name=sf, max_len=max_len, allow_dot=True)
    except PhiF06GuardError as exc:
        # Preserve only the sanitized field/reason code (already zero-echo).
        raise SurgicalCardError(str(exc)) from None


def _require_clean_text(
    value: object,
    field_name: str,
    *,
    allow_empty: bool = False,
    allow_newlines: bool = False,
    max_len: int = 256,
    check_approval_review_status: Optional[str] = None,
) -> str:
    """Validate clinical display text against PHI, DICOM tags, paths, URLs, and F06 claims (zero echo)."""
    sf = _safe_field(field_name)
    if type(value) is not str:
        raise SurgicalCardError(f"{sf}: INVALID_TEXT_TYPE")
    if len(value) > max_len:
        raise SurgicalCardError(f"{sf}: TEXT_TOO_LONG")
    if not value:
        if allow_empty:
            return ""
        raise SurgicalCardError(f"{sf}: EMPTY_TEXT")
    if not value.strip():
        if allow_empty:
            return ""
        raise SurgicalCardError(f"{sf}: EMPTY_TEXT")
    if not allow_newlines and value != value.strip():
        raise SurgicalCardError(f"{sf}: LEADING_OR_TRAILING_WHITESPACE")

    if _has_forbidden_chars(value, allow_newlines=allow_newlines):
        raise SurgicalCardError(f"{sf}: FORBIDDEN_UNICODE_CATEGORY")
    nfkc = unicodedata.normalize("NFKC", value)
    if _has_forbidden_chars(nfkc, allow_newlines=allow_newlines):
        raise SurgicalCardError(f"{sf}: FORBIDDEN_UNICODE_CATEGORY")

    if _EXTERNAL_URL_RE.search(value) or _EXTERNAL_URL_RE.search(nfkc):
        raise SurgicalCardError(f"{sf}: EXTERNAL_URL_DETECTED")
    if _LOCAL_REL_MEDIA_PATH_RE.search(value) or _LOCAL_REL_MEDIA_PATH_RE.search(nfkc):
        raise SurgicalCardError(f"{sf}: PHI_PATH_DETECTED")
    if _CSS_IMPORT_RE.search(value) or _CSS_IMPORT_RE.search(nfkc):
        raise SurgicalCardError(f"{sf}: DISALLOWED_CSS_DIRECTIVE")

    # 1. Explicit DICOM numeric tags (e.g. (0010,0010), 0010|0020, 00100010)
    if has_dicom_numeric_tag(value):
        raise SurgicalCardError(f"{sf}: PHI_DICOM_IDENTIFIER_DETECTED")

    # 2. Narrative PHI / DICOM / local path / email / phone / SSN / long-digit-run scan
    phi_reasons = check_narrative_phi(value)
    if phi_reasons:
        raise SurgicalCardError(f"{sf}: {phi_reasons[0]}")

    # 3. Canonical zero-echo explicit PHI scan (VN/EN person names, DICOM PN '^', spaced acronyms, paths)
    if has_explicit_phi_text(value):
        raise SurgicalCardError(f"{sf}: PHI_MARKER_DETECTED")

    # 4. Canonical F06 quantitative bone density / uncalibrated CBCT HU check (report_guard -> bone_quality)
    f06_reasons = check_narrative_f06(value)
    if f06_reasons:
        raise SurgicalCardError(f"{sf}: {f06_reasons[0]}")

    # 5. Dual-pass canonical phi_f06_guard probe (catches homoglyphs, Vietnamese density phrases, backslashes)
    # Benign '/' (e.g. "Hàm trên / Hàm dưới" or HTML tags escaped later) and 'Ø'/'ø' are normalized only
    # AFTER explicit path/URL checks above have passed; backslashes remain untouched and rejected.
    probe = (
        value.replace("\u00d8", "O")
        .replace("\u00f8", "o")
        .replace("/", " ")
        .replace("\n", " ")
        .replace("\t", " ")
        .strip()
    )
    if probe:
        try:
            validate_clean_identifier(
                probe,
                field_name=sf,
                ascii_only=False,
                max_len=max_len,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except PhiF06GuardError as exc:
            raise SurgicalCardError(str(exc)) from None

    # 6. Prevent unapproved clinical notes from asserting clinician approval / ready-for-surgery claims
    if check_approval_review_status is not None and check_approval_review_status != "approved":
        app_reasons = check_narrative_approval_claims(
            value, {"review_status": check_approval_review_status}
        )
        if app_reasons:
            raise SurgicalCardError(f"{sf}: {app_reasons[0]}")

    return value


def _require_iso_utc(value: Optional[object], field_name: str = "created_utc") -> Optional[str]:
    sf = _safe_field(field_name)
    if value is None:
        return None
    if type(value) is not str:
        raise SurgicalCardError(f"{sf}: INVALID_TIMESTAMP_TYPE")
    try:
        checked = validate_clean_identifier(
            value,
            field_name=sf,
            ascii_only=True,
            max_len=64,
            allow_iso_utc=True,
            allow_dicom_geometry_keys=False,
        )
    except PhiF06GuardError as exc:
        raise SurgicalCardError(str(exc)) from None
    # Enforce strict ISO-8601 UTC format (validate_clean_identifier allows non-ISO IDs too)
    if not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?(?:Z|\+00:00)",
        checked,
    ):
        raise SurgicalCardError(f"{sf}: INVALID_ISO_UTC_TIMESTAMP")
    return checked


def _coerce_strict_tuple(value: object, field_name: str, item_type: type) -> Tuple[Any, ...]:
    sf = _safe_field(field_name)
    if type(value) is list:
        out = tuple(value)
    elif type(value) is tuple:
        out = value
    else:
        raise SurgicalCardError(f"{sf}: INVALID_SEQUENCE_TYPE")
    for item in out:
        if type(item) is not item_type:
            raise SurgicalCardError(f"{sf}: INVALID_ITEM_TYPE")
    return out


# ---------------------------------------------------------------------------
# Conservative display formatters
# ---------------------------------------------------------------------------
def _fmt_mm(value: float, digits: int = 1) -> str:
    """Format finite mechanical dimensions without rounding away sub-0.1 mm specs (e.g. 3.75, 11.25)."""
    v = float(value)
    if v == 0.0:
        return f"{0.0:.{digits}f}"
    exact = Decimal(str(v))
    rounded_6 = Decimal(f"{v:.6f}")
    if rounded_6 != 0 and abs(exact - rounded_6) <= _GRID_TOL:
        exact = rounded_6
    txt = format(exact, "f")
    if "." in txt:
        int_part, frac_part = txt.split(".", 1)
        frac_part = frac_part.rstrip("0")
        if len(frac_part) < digits:
            frac_part = frac_part.ljust(digits, "0")
        return f"{int_part}.{frac_part}" if frac_part else int_part
    return f"{txt}.{'0' * digits}" if digits > 0 else txt


def _fmt_clearance_floor(value: Optional[float], unit: str = "mm") -> str:
    """Conservative downward-truncated display for safety clearances; None -> 'không đo được'."""
    if value is None or not math.isfinite(value):
        return UNMEASURED_TEXT
    q = Decimal("0.01")
    exact = Decimal(float(value))
    nearest = exact.quantize(q)
    d = nearest if abs(exact - nearest) <= _GRID_TOL else exact.quantize(q, rounding=ROUND_FLOOR)
    if d == 0:
        d = abs(d)
    num_txt = format(d, "f")
    return f"{num_txt} {unit}" if unit else num_txt


def _esc(text: str) -> str:
    """Strict HTML/XML escape on every dynamic string (zero XSS / XML injection)."""
    return html.escape(text, quote=True)


# ---------------------------------------------------------------------------
# Strict Input Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DrillStepRow:
    """Single guided drilling step in the operating-room drill protocol table."""

    step_index: int
    drill_ref: str
    role: str
    drill_diameter_mm: float
    working_length_mm: float
    stop_depth_mm: float
    collar_height_mm: float = 0.0
    tip_depth_mm: Optional[float] = None
    rpm_max: Optional[int] = None
    irrigation: str = "Tưới nước muối sinh lý liên tục"
    site_fdi: Optional[int] = None
    notes: str = ""

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        try:
            validate_strict_dataclass_dict(
                self, _DRILL_STEP_FIELDS, label="drill_step", expected_type=DrillStepRow
            )
        except PhiF06GuardError as exc:
            raise SurgicalCardError(str(exc)) from None
        _require_int(self.step_index, "step_index", min_value=1, max_value=99)
        _require_clean_text(self.drill_ref, "drill_ref", max_len=128)
        _require_clean_text(self.role, "role", max_len=64)
        _require_finite_float(self.drill_diameter_mm, "drill_diameter_mm", strictly_positive=True, max_value=25.0)
        _require_finite_float(self.working_length_mm, "working_length_mm", strictly_positive=True, max_value=100.0)
        stop_d = _require_finite_float(self.stop_depth_mm, "stop_depth_mm", strictly_positive=True, max_value=100.0)
        _require_finite_float(self.collar_height_mm, "collar_height_mm", min_value=0.0, max_value=50.0)
        if self.tip_depth_mm is not None:
            tip_d = _require_finite_float(self.tip_depth_mm, "tip_depth_mm", strictly_positive=True, max_value=110.0)
            if tip_d + 1e-9 < stop_d:
                raise SurgicalCardError("tip_depth_mm: TIP_SHALLOW_THAN_STOP")
        if self.rpm_max is not None:
            _require_int(self.rpm_max, "rpm_max", min_value=1, max_value=50000)
        _require_clean_text(self.irrigation, "irrigation", allow_empty=True, max_len=160)
        if self.site_fdi is not None:
            _require_fdi(self.site_fdi, "site_fdi")
        _require_clean_text(self.notes, "notes", allow_empty=True, max_len=256)

    @classmethod
    def from_drilling_step(
        cls,
        step: Any,
        *,
        site_fdi: Optional[int] = None,
        rpm_max: Optional[int] = None,
        irrigation: str = "Tưới nước muối sinh lý liên tục",
        notes: str = "",
    ) -> "DrillStepRow":
        """Convert an ``ivn.drill_protocol.DrillingStep`` into a validated ``DrillStepRow``."""
        return cls(
            step_index=step.step_index,
            drill_ref=step.drill_ref,
            role=step.role,
            drill_diameter_mm=step.drill_diameter_mm,
            working_length_mm=step.working_length_mm,
            stop_depth_mm=step.drill_stop_depth_mm,
            collar_height_mm=step.collar_height_mm,
            tip_depth_mm=step.tip_depth_mm,
            rpm_max=rpm_max,
            irrigation=irrigation,
            site_fdi=site_fdi,
            notes=notes,
        )


_DRILL_STEP_FIELDS: FrozenSet[str] = frozenset(f.name for f in fields(DrillStepRow))


@dataclass(frozen=True)
class SurgicalImplantRow:
    """Single planned implant site on the surgical drill card and FDI dental arch map."""

    site_fdi: int
    implant_id: str
    manufacturer: str
    catalog_ref: str
    diameter_mm: float
    length_mm: float
    sleeve_offset_mm: float = 0.0
    sleeve_ref: str = ""
    mua_angle_deg: float = 0.0
    abutment_ref: str = ""
    axis_tilt_deg: Optional[float] = None
    drill_steps: Tuple[DrillStepRow, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if type(self.drill_steps) is list:
            object.__setattr__(self, "drill_steps", tuple(self.drill_steps))
        self.validate()

    @property
    def total_drilling_depth_mm(self) -> float:
        """Total guided drilling depth = ``length_mm + sleeve_offset_mm`` (mm)."""
        return float(Decimal(str(float(self.length_mm))) + Decimal(str(float(self.sleeve_offset_mm))))

    def validate(self) -> None:
        try:
            validate_strict_dataclass_dict(
                self, _IMPLANT_ROW_FIELDS, label="implant_row", expected_type=SurgicalImplantRow
            )
        except PhiF06GuardError as exc:
            raise SurgicalCardError(str(exc)) from None
        fdi = _require_fdi(self.site_fdi, "site_fdi")
        _require_pseudonymous_id(self.implant_id, "implant_id", max_len=64)
        _require_clean_text(self.manufacturer, "manufacturer", max_len=128)
        _require_clean_text(self.catalog_ref, "catalog_ref", max_len=128)
        _require_finite_float(self.diameter_mm, "diameter_mm", strictly_positive=True, max_value=20.0)
        length = _require_finite_float(self.length_mm, "length_mm", strictly_positive=True, max_value=80.0)
        offset = _require_finite_float(self.sleeve_offset_mm, "sleeve_offset_mm", min_value=0.0, max_value=40.0)
        if not math.isfinite(length + offset) or (length + offset) <= 0.0:
            raise SurgicalCardError("total_drilling_depth_mm: NON_FINITE_NUMBER")
        _require_clean_text(self.sleeve_ref, "sleeve_ref", allow_empty=True, max_len=128)
        _require_finite_float(self.mua_angle_deg, "mua_angle_deg", min_value=0.0, max_value=60.0)
        _require_clean_text(self.abutment_ref, "abutment_ref", allow_empty=True, max_len=128)
        if self.axis_tilt_deg is not None:
            _require_finite_float(self.axis_tilt_deg, "axis_tilt_deg", min_value=0.0, max_value=90.0)
        steps = _coerce_strict_tuple(self.drill_steps, "drill_steps", DrillStepRow)
        prev_idx = 0
        for step in steps:
            step.validate()
            if step.step_index <= prev_idx:
                raise SurgicalCardError("drill_steps: STEP_INDEX_NOT_STRICTLY_INCREASING")
            if step.site_fdi is not None and step.site_fdi != fdi:
                raise SurgicalCardError("drill_steps: SITE_FDI_MISMATCH")
            prev_idx = step.step_index
        _require_clean_text(self.notes, "notes", allow_empty=True, max_len=256)


_IMPLANT_ROW_FIELDS: FrozenSet[str] = frozenset(f.name for f in fields(SurgicalImplantRow))


@dataclass(frozen=True)
class QcSummaryItem:
    """Traffic-light clinical safety QC checklist row (PASS / WARN / BLOCK)."""

    check_id: str
    label: str
    status: str
    measured_mm: Optional[float] = None
    threshold_mm: Optional[float] = None
    unit: str = "mm"
    site_fdi: Optional[int] = None
    detail: str = ""

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        try:
            validate_strict_dataclass_dict(
                self, _QC_ITEM_FIELDS, label="qc_item", expected_type=QcSummaryItem
            )
        except PhiF06GuardError as exc:
            raise SurgicalCardError(str(exc)) from None
        _require_pseudonymous_id(self.check_id, "check_id", max_len=64)
        _require_clean_text(self.label, "label", max_len=200)
        if type(self.status) is not str or self.status not in ALLOWED_QC_STATUSES:
            raise SurgicalCardError("status: INVALID_QC_STATUS")
        if self.measured_mm is not None:
            _require_finite_float(self.measured_mm, "measured_mm", min_value=-1000.0, max_value=1000.0)
        if self.threshold_mm is not None:
            _require_finite_float(self.threshold_mm, "threshold_mm", min_value=-1000.0, max_value=1000.0)
        _require_clean_text(self.unit, "unit", allow_empty=True, max_len=24)
        if self.site_fdi is not None:
            _require_fdi(self.site_fdi, "site_fdi")
        _require_clean_text(self.detail, "detail", allow_empty=True, max_len=256)


_QC_ITEM_FIELDS: FrozenSet[str] = frozenset(f.name for f in fields(QcSummaryItem))


@dataclass(frozen=True)
class SurgicalCardInput:
    """Validated top-level payload for generating a surgical drill card and FDI implant map."""

    case_code: str
    implants: Tuple[SurgicalImplantRow, ...]
    drill_steps: Tuple[DrillStepRow, ...] = ()
    qc_items: Tuple[QcSummaryItem, ...] = ()
    catalog_provenance_status: str = CATALOG_PROVENANCE_SYNTHETIC
    is_demo_or_synthetic: bool = True
    research_only: bool = True
    kit_ref: str = ""
    guide_ref: str = ""
    arch_label: str = ""
    created_utc: Optional[str] = None
    review_status: str = "draft_ai"
    clinical_notes: str = ""

    def __post_init__(self) -> None:
        if type(self.implants) is list:
            object.__setattr__(self, "implants", tuple(self.implants))
        if type(self.drill_steps) is list:
            object.__setattr__(self, "drill_steps", tuple(self.drill_steps))
        if type(self.qc_items) is list:
            object.__setattr__(self, "qc_items", tuple(self.qc_items))
        self.validate()

    @property
    def requires_demo_watermark(self) -> bool:
        """True whenever demo/synthetic, research-only, or non-verified catalog provenance."""
        return bool(
            self.is_demo_or_synthetic
            or self.research_only
            or self.catalog_provenance_status != CATALOG_PROVENANCE_VERIFIED
        )

    def validate(self) -> None:
        try:
            validate_strict_dataclass_dict(
                self, _CARD_INPUT_FIELDS, label="surgical_card_input", expected_type=SurgicalCardInput
            )
        except PhiF06GuardError as exc:
            raise SurgicalCardError(str(exc)) from None

        _require_pseudonymous_id(self.case_code, "case_code", max_len=64)

        implants = _coerce_strict_tuple(self.implants, "implants", SurgicalImplantRow)
        if not implants:
            raise SurgicalCardError("implants: EMPTY_IMPLANTS")
        seen_fdi: set[int] = set()
        seen_ids: set[str] = set()
        for imp in implants:
            imp.validate()
            if imp.site_fdi in seen_fdi:
                raise SurgicalCardError("implants: DUPLICATE_SITE_FDI")
            if imp.implant_id in seen_ids:
                raise SurgicalCardError("implants: DUPLICATE_IMPLANT_ID")
            seen_fdi.add(imp.site_fdi)
            seen_ids.add(imp.implant_id)

        steps = _coerce_strict_tuple(self.drill_steps, "drill_steps", DrillStepRow)
        for step in steps:
            step.validate()

        qc_items = _coerce_strict_tuple(self.qc_items, "qc_items", QcSummaryItem)
        seen_qc: set[str] = set()
        for item in qc_items:
            item.validate()
            if item.check_id in seen_qc:
                raise SurgicalCardError("qc_items: DUPLICATE_CHECK_ID")
            seen_qc.add(item.check_id)

        if (
            type(self.catalog_provenance_status) is not str
            or self.catalog_provenance_status not in ALLOWED_CATALOG_PROVENANCE
        ):
            raise SurgicalCardError("catalog_provenance_status: INVALID_PROVENANCE_STATUS")
        _require_bool(self.is_demo_or_synthetic, "is_demo_or_synthetic")
        _require_bool(self.research_only, "research_only")

        _require_clean_text(self.kit_ref, "kit_ref", allow_empty=True, max_len=128)
        _require_clean_text(self.guide_ref, "guide_ref", allow_empty=True, max_len=128)
        _require_clean_text(self.arch_label, "arch_label", allow_empty=True, max_len=128)
        _require_iso_utc(self.created_utc, "created_utc")

        if type(self.review_status) is not str or self.review_status not in ALLOWED_REVIEW_STATUSES:
            raise SurgicalCardError("review_status: INVALID_REVIEW_STATUS")

        _require_clean_text(
            self.clinical_notes,
            "clinical_notes",
            allow_empty=True,
            allow_newlines=True,
            max_len=1000,
            check_approval_review_status=self.review_status,
        )


_CARD_INPUT_FIELDS: FrozenSet[str] = frozenset(f.name for f in fields(SurgicalCardInput))


@dataclass(frozen=True)
class SurgicalCardExportResult:
    """Atomic export result containing output file paths, SHA-256 digests, and manifest."""

    out_dir: Path
    html_path: Path
    svg_path: Path
    manifest_path: Path
    sha256: Dict[str, str]
    manifest: Dict[str, Any]


# ---------------------------------------------------------------------------
# Internal helpers for arch geometry and XML verification
# ---------------------------------------------------------------------------
def _require_card_input(card_input: object) -> SurgicalCardInput:
    if type(card_input) is not SurgicalCardInput:
        raise SurgicalCardError("card_input: INVALID_CARD_INPUT_TYPE")
    card_input.validate()
    return card_input


def _verify_well_formed_svg(svg_text: str) -> str:
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        raise SurgicalCardError(f"svg: INVALID_XML_OUTPUT ({exc.code})") from None
    tag = root.tag.rsplit("}", 1)[-1]
    if tag != "svg":
        raise SurgicalCardError("svg: INVALID_ROOT_TAG")
    return svg_text


def _derive_arch_label(card_input: SurgicalCardInput) -> str:
    if card_input.arch_label:
        return card_input.arch_label
    has_upper = any(imp.site_fdi in UPPER_FDI_ORDER for imp in card_input.implants)
    has_lower = any(imp.site_fdi in LOWER_FDI_ORDER for imp in card_input.implants)
    if has_upper and has_lower:
        return "Hai hàm (Hàm trên & Hàm dưới)"
    if has_upper:
        return "Hàm trên (Maxilla)"
    return "Hàm dưới (Mandible)"


def _collect_all_drill_rows(card_input: SurgicalCardInput) -> List[Tuple[Optional[int], DrillStepRow]]:
    """Collect per-implant drill steps followed by any card-level drill steps."""
    rows: List[Tuple[Optional[int], DrillStepRow]] = []
    for imp in card_input.implants:
        for step in imp.drill_steps:
            rows.append((imp.site_fdi, step))
    for step in card_input.drill_steps:
        rows.append((step.site_fdi, step))
    return rows


# ---------------------------------------------------------------------------
# 1. Vector SVG FDI Dental Arch Map
# ---------------------------------------------------------------------------
def render_fdi_arch_svg(card_input: SurgicalCardInput, *, standalone: bool = True) -> str:
    """Render a pure vector XML/SVG FDI dental arch map (upper 18..11|21..28, lower 48..41|31..38).

    Highlights planned implant sites with diameter x length badges and MUA angle tags (> 0 deg),
    stamps a demo/research watermark when required, escapes all dynamic strings with
    ``html.escape(..., quote=True)``, and verifies well-formed XML via ``ET.fromstring``.
    """
    card = _require_card_input(card_input)
    _require_bool(standalone, "standalone")

    implant_by_fdi: Dict[int, SurgicalImplantRow] = {imp.site_fdi: imp for imp in card.implants}

    width = 940
    height = 414
    center_x = width / 2.0
    slot_step = 51.0
    midline_gap = 18.0

    # Gentle anatomical parabolic arch offsets computed cleanly via NumPy
    idx_offsets = np.arange(8, dtype=np.float64)
    arch_curve = 22.0 * (idx_offsets / 7.0) ** 2  # 0 px at central incisors -> 22 px at 3rd molars

    ns_attr = ' xmlns="http://www.w3.org/2000/svg"' if standalone else ""
    parts: List[str] = [
        f'<svg{ns_attr} viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{_esc("Sơ đồ cung răng FDI — " + card.case_code)}">',
        "<title>" + _esc(f"Sơ đồ cung răng FDI — {card.case_code}") + "</title>",
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" '
        'fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        # Top title strip
        f'<rect x="1" y="1" width="{width - 2}" height="38" rx="10" fill="#f1f5f9"/>',
        f'<rect x="1" y="25" width="{width - 2}" height="14" fill="#f1f5f9"/>',
        f'<line x1="1" y1="39" x2="{width - 1}" y2="39" stroke="#cbd5e1" stroke-width="1"/>',
        '<text x="18" y="25" font-family="Arial, Helvetica, sans-serif" font-size="13.5" '
        'font-weight="700" fill="#0f172a">'
        + _esc("SƠ ĐỒ CUNG RĂNG FDI & VỊ TRÍ CẤY IMPLANT")
        + "</text>",
        f'<text x="{width - 18}" y="25" text-anchor="end" font-family="Arial, Helvetica, sans-serif" '
        'font-size="12" font-weight="600" fill="#334155">'
        + _esc(f"Mã hồ sơ: {card.case_code} · Số trụ: {len(card.implants)}")
        + "</text>",
        # Quadrant orientation headers & midline divider
        '<text x="24" y="60" font-family="Arial, Helvetica, sans-serif" font-size="11" '
        'font-weight="700" fill="#475569">' + _esc("PHẢI (Q1 · 18–11)") + "</text>",
        f'<text x="{width - 24}" y="60" text-anchor="end" font-family="Arial, Helvetica, sans-serif" '
        'font-size="11" font-weight="700" fill="#475569">' + _esc("TRÁI (Q2 · 21–28)") + "</text>",
        f'<line x1="{center_x:.1f}" y1="48" x2="{center_x:.1f}" y2="356" '
        'stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="5 4"/>',
        f'<line x1="24" y1="204" x2="{width - 24}" y2="204" '
        'stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3 3"/>',
        f'<text x="{center_x:.1f}" y="200" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" '
        'font-size="10" font-weight="700" fill="#64748b">' + _esc("ĐƯỜNG GIỮA · MẶT PHẲNG NHAI") + "</text>",
        '<text x="24" y="352" font-family="Arial, Helvetica, sans-serif" font-size="11" '
        'font-weight="700" fill="#475569">' + _esc("PHẢI (Q4 · 48–41)") + "</text>",
        f'<text x="{width - 24}" y="352" text-anchor="end" font-family="Arial, Helvetica, sans-serif" '
        'font-size="11" font-weight="700" fill="#475569">' + _esc("TRÁI (Q3 · 31–38)") + "</text>",
    ]

    def _render_tooth(fdi: int, is_upper: bool, quadrant_pos: int, is_right_side: bool) -> None:
        # quadrant_pos: 0 = central incisor (x1), 7 = third molar (x8)
        sign = -1.0 if is_right_side else 1.0
        cx = center_x + sign * (midline_gap + 23.0 + quadrant_pos * slot_step)
        curve_dy = float(arch_curve[quadrant_pos])
        cy = (132.0 + curve_dy) if is_upper else (276.0 - curve_dy)

        # Slightly wider crown box for molars (pos 5..7)
        tooth_w = 40.0 if quadrant_pos >= 5 else (36.0 if quadrant_pos >= 3 else 33.0)
        tooth_h = 38.0
        x0 = cx - tooth_w / 2.0
        y0 = cy - tooth_h / 2.0

        imp = implant_by_fdi.get(fdi)
        planned = imp is not None
        fill = "#0f4c81" if planned else "#f8fafc"
        stroke = "#0f172a" if planned else "#cbd5e1"
        stroke_w = "2.2" if planned else "1.1"
        num_fill = "#ffffff" if planned else "#64748b"

        parts.append(
            f'<g data-fdi="{fdi}" data-planned="{"true" if planned else "false"}">'
        )
        if planned and imp is not None:
            tip_text = (
                f"FDI {fdi} · {imp.implant_id} · {imp.manufacturer} {imp.catalog_ref} · "
                f"Ø{_fmt_mm(imp.diameter_mm)}×{_fmt_mm(imp.length_mm)} mm"
            )
            parts.append(f"<title>{_esc(tip_text)}</title>")
        parts.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{tooth_w:.1f}" height="{tooth_h:.1f}" '
            f'rx="7" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w}"/>'
        )
        if planned and imp is not None:
            # Draw stylized implant screw vector glyph inside the tooth box
            pin_y1 = y0 + (4.0 if is_upper else tooth_h - 14.0)
            pin_y2 = pin_y1 + 10.0
            parts.append(
                f'<line x1="{cx:.1f}" y1="{pin_y1:.1f}" x2="{cx:.1f}" y2="{pin_y2:.1f}" '
                'stroke="#38bdf8" stroke-width="2.4" stroke-linecap="round"/>'
            )
            parts.append(
                f'<line x1="{cx - 5.0:.1f}" y1="{pin_y1 + 3.0:.1f}" x2="{cx + 5.0:.1f}" y2="{pin_y1 + 3.0:.1f}" '
                'stroke="#bae6fd" stroke-width="1.2"/>'
            )
            parts.append(
                f'<line x1="{cx - 4.0:.1f}" y1="{pin_y1 + 6.5:.1f}" x2="{cx + 4.0:.1f}" y2="{pin_y1 + 6.5:.1f}" '
                'stroke="#bae6fd" stroke-width="1.2"/>'
            )

        num_y = cy + (6.0 if (planned and is_upper) else (-2.0 if (planned and not is_upper) else 4.5))
        parts.append(
            f'<text x="{cx:.1f}" y="{num_y:.1f}" text-anchor="middle" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="12" '
            f'font-weight="{"700" if planned else "600"}" fill="{num_fill}">{fdi}</text>'
        )

        if planned and imp is not None:
            dim_txt = f"Ø{_fmt_mm(imp.diameter_mm)}×{_fmt_mm(imp.length_mm)}"
            dim_fs = "7.1" if len(dim_txt) >= 11 else ("7.6" if len(dim_txt) >= 10 else "8.2")
            badge_y = (y0 - 24.0) if is_upper else (y0 + tooth_h + 6.0)
            # Callout dimension pill
            parts.append(
                f'<rect x="{cx - 24.0:.1f}" y="{badge_y:.1f}" width="48" height="17" rx="4" '
                'fill="#e0f2fe" stroke="#0284c7" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{cx:.1f}" y="{badge_y + 11.8:.1f}" text-anchor="middle" '
                f'font-family="Arial, Helvetica, sans-serif" font-size="{dim_fs}" font-weight="700" fill="#0c4a6e">'
                + _esc(dim_txt)
                + "</text>"
            )
            if imp.mua_angle_deg > 0.0:
                mua_txt = f"MUA {_fmt_mm(imp.mua_angle_deg)}°"
                mua_fs = "7.2" if len(mua_txt) >= 10 else "8.0"
                mua_y = (badge_y - 18.0) if is_upper else (badge_y + 19.5)
                parts.append(
                    f'<rect x="{cx - 24.0:.1f}" y="{mua_y:.1f}" width="48" height="15" rx="4" '
                    'fill="#fef3c7" stroke="#d97706" stroke-width="1"/>'
                )
                parts.append(
                    f'<text x="{cx:.1f}" y="{mua_y + 10.6:.1f}" text-anchor="middle" '
                    f'font-family="Arial, Helvetica, sans-serif" font-size="{mua_fs}" font-weight="700" fill="#92400e">'
                    + _esc(mua_txt)
                    + "</text>"
                )
        parts.append("</g>")

    # Upper arch: Q1 right (18..11 -> quadrant_pos 7..0), Q2 left (21..28 -> quadrant_pos 0..7)
    for fdi in UPPER_FDI_ORDER:
        if fdi < 20:
            _render_tooth(fdi, is_upper=True, quadrant_pos=fdi - 11, is_right_side=True)
        else:
            _render_tooth(fdi, is_upper=True, quadrant_pos=fdi - 21, is_right_side=False)

    # Lower arch: Q4 right (48..41 -> quadrant_pos 7..0), Q3 left (31..38 -> quadrant_pos 0..7)
    for fdi in LOWER_FDI_ORDER:
        if fdi >= 40:
            _render_tooth(fdi, is_upper=False, quadrant_pos=fdi - 41, is_right_side=True)
        else:
            _render_tooth(fdi, is_upper=False, quadrant_pos=fdi - 31, is_right_side=False)

    # Bottom legend strip
    parts.extend(
        [
            f'<line x1="18" y1="368" x2="{width - 18}" y2="368" stroke="#e2e8f0" stroke-width="1"/>',
            '<rect x="20" y="380" width="14" height="14" rx="3" fill="#0f4c81" stroke="#0f172a" stroke-width="1.2"/>',
            '<text x="40" y="391" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="#1e293b">'
            + _esc("Vị trí cấy implant (Ø×L mm)")
            + "</text>",
            '<rect x="235" y="380" width="14" height="14" rx="3" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>',
            '<text x="255" y="391" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="#475569">'
            + _esc("Răng không can thiệp")
            + "</text>",
            '<rect x="410" y="380" width="14" height="14" rx="3" fill="#fef3c7" stroke="#d97706" stroke-width="1.1"/>',
            '<text x="430" y="391" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="#92400e">'
            + _esc("Nhãn MUA (> 0°)")
            + "</text>",
        ]
    )
    prov_label = (
        "Catalog hãng đã xác thực (VERIFIED_VENDOR)"
        if card.catalog_provenance_status == CATALOG_PROVENANCE_VERIFIED
        else "Catalog mô phỏng / demo (SYNTHETIC_DEMO_ONLY)"
    )
    prov_color = "#0f766e" if card.catalog_provenance_status == CATALOG_PROVENANCE_VERIFIED else "#b91c1c"
    parts.append(
        f'<text x="{width - 20}" y="391" text-anchor="end" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="11" font-weight="700" fill="{prov_color}">'
        + _esc(prov_label)
        + "</text>"
    )

    if card.requires_demo_watermark:
        parts.append(
            f'<g data-watermark="demo" transform="translate({center_x:.1f} {height / 2.0:.1f}) rotate(-18)">'
            '<text x="0" y="0" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" '
            'font-size="23" font-weight="700" fill="#dc2626" fill-opacity="0.22" letter-spacing="1">'
            + _esc(DEMO_WATERMARK_TEXT)
            + "</text></g>"
        )

    parts.append("</svg>")
    return _verify_well_formed_svg("\n".join(parts))


# ---------------------------------------------------------------------------
# 2. Vector SVG Visual Drill-Depth Bar Diagram
# ---------------------------------------------------------------------------
def render_drill_depth_svg(card_input: SurgicalCardInput, *, standalone: bool = True) -> str:
    """Render a proportional vector SVG drill-depth bar chart distinguishing sleeve offset vs bone depth.

    For every planned implant site, displays:
      ``total_drilling_depth_mm = length_mm + sleeve_offset_mm``
    with stacked proportional segments for sleeve/tissue offset (coronal) and implant bone
    osteotomy depth (apical) against a shared millimeter ruler scale.
    """
    card = _require_card_input(card_input)
    _require_bool(standalone, "standalone")

    n_rows = len(card.implants)
    width = 940
    row_h = 46
    top_pad = 64
    bottom_pad = 62
    height = top_pad + n_rows * row_h + bottom_pad

    plot_x = 185.0
    plot_w = 575.0
    max_total = max(imp.total_drilling_depth_mm for imp in card.implants)
    scale_max_mm = max(20.0, float(math.ceil(max_total / 5.0) * 5))
    px_per_mm = plot_w / scale_max_mm

    ns_attr = ' xmlns="http://www.w3.org/2000/svg"' if standalone else ""
    parts: List[str] = [
        f'<svg{ns_attr} viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{_esc("Biểu đồ độ sâu khoan có cữ — " + card.case_code)}">',
        "<title>" + _esc(f"Biểu đồ độ sâu khoan có cữ — {card.case_code}") + "</title>",
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" '
        'fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<rect x="1" y="1" width="{width - 2}" height="36" rx="10" fill="#f1f5f9"/>',
        f'<rect x="1" y="23" width="{width - 2}" height="14" fill="#f1f5f9"/>',
        f'<line x1="1" y1="37" x2="{width - 1}" y2="37" stroke="#cbd5e1" stroke-width="1"/>',
        '<text x="18" y="24" font-family="Arial, Helvetica, sans-serif" font-size="13" '
        'font-weight="700" fill="#0f172a">'
        + _esc("BIỂU ĐỒ TỈ LỆ ĐỘ SÂU KHOAN (TỔNG CỮ = CHIỀU DÀI IMPLANT + OFFSET ỐNG DẪN)")
        + "</text>",
    ]

    # Calibrated vertical gridlines every 5 mm
    tick_step = 5.0 if scale_max_mm <= 45.0 else 10.0
    tick_vals = np.arange(0.0, scale_max_mm + 0.5 * tick_step, tick_step)
    axis_top = top_pad - 8
    axis_bot = top_pad + n_rows * row_h + 2
    for tv in tick_vals:
        mm_val = float(tv)
        if mm_val > scale_max_mm + 1e-6:
            continue
        gx = plot_x + mm_val * px_per_mm
        parts.append(
            f'<line x1="{gx:.2f}" y1="{axis_top}" x2="{gx:.2f}" y2="{axis_bot}" '
            f'stroke="{"#94a3b8" if mm_val == 0.0 else "#e2e8f0"}" '
            f'stroke-width="{"1.5" if mm_val == 0.0 else "1"}"/>'
        )
        parts.append(
            f'<text x="{gx:.2f}" y="{axis_top - 4}" text-anchor="middle" '
            'font-family="Arial, Helvetica, sans-serif" font-size="10" fill="#475569">'
            + _esc(f"{int(round(mm_val))} mm")
            + "</text>"
        )

    for idx, imp in enumerate(card.implants):
        y_top = top_pad + idx * row_h + 8.0
        bar_h = 24.0
        sleeve_mm = float(imp.sleeve_offset_mm)
        bone_mm = float(imp.length_mm)
        total_mm = imp.total_drilling_depth_mm

        sleeve_w = sleeve_mm * px_per_mm
        bone_w = bone_mm * px_per_mm
        total_w = total_mm * px_per_mm

        parts.append(
            f'<g data-site-fdi="{imp.site_fdi}" '
            f'data-implant-length-mm="{bone_mm:.3f}" '
            f'data-sleeve-offset-mm="{sleeve_mm:.3f}" '
            f'data-total-depth-mm="{total_mm:.3f}">'
        )
        # Left site label
        parts.append(
            f'<text x="18" y="{y_top + 11.0:.1f}" font-family="Arial, Helvetica, sans-serif" '
            'font-size="11.5" font-weight="700" fill="#0f172a">'
            + _esc(f"FDI {imp.site_fdi} · {imp.implant_id}")
            + "</text>"
        )
        parts.append(
            f'<text x="18" y="{y_top + 24.0:.1f}" font-family="Arial, Helvetica, sans-serif" '
            'font-size="9.5" fill="#64748b">'
            + _esc(f"Ø{_fmt_mm(imp.diameter_mm)}×{_fmt_mm(imp.length_mm)} mm")
            + "</text>"
        )

        # Segment 1: Sleeve / tissue height (coronal offset)
        if sleeve_w > 0.0:
            parts.append(
                f'<rect data-segment="sleeve_offset" x="{plot_x:.2f}" y="{y_top:.2f}" '
                f'width="{sleeve_w:.2f}" height="{bar_h:.2f}" rx="3" '
                'fill="#f59e0b" fill-opacity="0.82" stroke="#b45309" stroke-width="1"/>'
            )
            if sleeve_w >= 40.0:
                parts.append(
                    f'<text x="{plot_x + sleeve_w / 2.0:.2f}" y="{y_top + 15.5:.2f}" '
                    'text-anchor="middle" font-family="Arial, Helvetica, sans-serif" '
                    'font-size="9.5" font-weight="700" fill="#451a03">'
                    + _esc(f"+{_fmt_mm(sleeve_mm)}")
                    + "</text>"
                )

        # Segment 2: Bone osteotomy depth (implant length)
        bone_x = plot_x + sleeve_w
        parts.append(
            f'<rect data-segment="bone_osteotomy" x="{bone_x:.2f}" y="{y_top:.2f}" '
            f'width="{bone_w:.2f}" height="{bar_h:.2f}" rx="3" '
            'fill="#0f766e" stroke="#134e4a" stroke-width="1"/>'
        )
        if bone_w >= 48.0:
            parts.append(
                f'<text x="{bone_x + bone_w / 2.0:.2f}" y="{y_top + 15.5:.2f}" '
                'text-anchor="middle" font-family="Arial, Helvetica, sans-serif" '
                'font-size="10" font-weight="700" fill="#ffffff">'
                + _esc(f"{_fmt_mm(bone_mm)} mm")
                + "</text>"
            )

        # Stop-depth marker cap at end of bar
        end_x = plot_x + total_w
        parts.append(
            f'<line x1="{end_x:.2f}" y1="{y_top - 3.0:.2f}" x2="{end_x:.2f}" y2="{y_top + bar_h + 3.0:.2f}" '
            'stroke="#0f172a" stroke-width="2.2"/>'
        )

        # Right-side exact total readout
        parts.append(
            f'<text x="{plot_x + plot_w + 14.0:.1f}" y="{y_top + 11.5:.1f}" '
            'font-family="Arial, Helvetica, sans-serif" font-size="11.5" font-weight="700" fill="#0f172a">'
            + _esc(f"Tổng: {_fmt_mm(total_mm)} mm")
            + "</text>"
        )
        parts.append(
            f'<text x="{plot_x + plot_w + 14.0:.1f}" y="{y_top + 24.0:.1f}" '
            'font-family="Arial, Helvetica, sans-serif" font-size="9.5" fill="#475569">'
            + _esc(f"(Xương {_fmt_mm(bone_mm)} + Ống {_fmt_mm(sleeve_mm)})")
            + "</text>"
        )
        parts.append("</g>")

    # Legend at bottom
    leg_y = height - 30
    parts.extend(
        [
            f'<line x1="18" y1="{leg_y - 16}" x2="{width - 18}" y2="{leg_y - 16}" stroke="#e2e8f0" stroke-width="1"/>',
            f'<rect x="20" y="{leg_y - 6}" width="14" height="12" rx="2" fill="#f59e0b" fill-opacity="0.82" stroke="#b45309"/>',
            f'<text x="40" y="{leg_y + 4}" font-family="Arial, Helvetica, sans-serif" font-size="10.5" fill="#334155">'
            + _esc("Chiều cao ống dẫn / mô mềm (sleeve offset)")
            + "</text>",
            f'<rect x="330" y="{leg_y - 6}" width="14" height="12" rx="2" fill="#0f766e" stroke="#134e4a"/>',
            f'<text x="350" y="{leg_y + 4}" font-family="Arial, Helvetica, sans-serif" font-size="10.5" fill="#334155">'
            + _esc("Độ sâu tạo lỗ xương / chiều dài implant")
            + "</text>",
            f'<line x1="640" y1="{leg_y - 7}" x2="640" y2="{leg_y + 7}" stroke="#0f172a" stroke-width="2.2"/>',
            f'<text x="650" y="{leg_y + 4}" font-family="Arial, Helvetica, sans-serif" font-size="10.5" fill="#0f172a">'
            + _esc("Mốc dừng cữ khoan tổng (mm)")
            + "</text>",
        ]
    )

    if card.requires_demo_watermark:
        parts.append(
            f'<g data-watermark="demo" transform="translate({width / 2.0:.1f} {height / 2.0:.1f}) rotate(-10)">'
            '<text x="0" y="0" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" '
            'font-size="19" font-weight="700" fill="#dc2626" fill-opacity="0.18">'
            + _esc(DEMO_WATERMARK_TEXT)
            + "</text></g>"
        )

    parts.append("</svg>")
    return _verify_well_formed_svg("\n".join(parts))


# ---------------------------------------------------------------------------
# 3. Self-Contained Printable Vietnamese A4 HTML Drill Sheet
# ---------------------------------------------------------------------------
_HTML_CSS = """
@page {
  size: A4 portrait;
  margin: 11mm;
}
* {
  box-sizing: border-box;
}
body {
  margin: 0;
  padding: 14px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  font-size: 11.5px;
  line-height: 1.42;
  color: #0f172a;
  background: #ffffff;
}
.sheet {
  max-width: 960px;
  margin: 0 auto;
  position: relative;
}
.watermark-banner {
  background: #fef2f2;
  border: 2px solid #dc2626;
  color: #991b1b;
  padding: 8px 12px;
  text-align: center;
  font-weight: 800;
  font-size: 13px;
  letter-spacing: 0.4px;
  border-radius: 6px;
  margin-bottom: 10px;
}
.watermark-overlay {
  position: fixed;
  top: 46%;
  left: 50%;
  transform: translate(-50%, -50%) rotate(-30deg);
  font-size: 30px;
  font-weight: 800;
  color: rgba(220, 38, 38, 0.13);
  white-space: nowrap;
  pointer-events: none;
  z-index: 999;
}
.header {
  border-bottom: 2.5px solid #0f4c81;
  padding-bottom: 8px;
  margin-bottom: 12px;
}
.header h1 {
  margin: 0 0 6px 0;
  font-size: 16px;
  color: #0f4c81;
}
.meta-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 6px 14px;
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  padding: 8px 10px;
  font-size: 11px;
}
.meta-label {
  color: #475569;
  font-weight: 600;
}
.meta-val {
  color: #0f172a;
  font-weight: 700;
}
.section {
  margin-top: 12px;
  break-inside: avoid;
}
.section h2 {
  margin: 0 0 6px 0;
  font-size: 12.5px;
  color: #0f4c81;
  border-left: 4px solid #0f4c81;
  padding-left: 8px;
  text-transform: uppercase;
  letter-spacing: 0.3px;
}
.svg-wrap {
  margin: 6px 0 10px 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 10.8px;
}
th, td {
  border: 1px solid #cbd5e1;
  padding: 5px 6px;
  text-align: left;
  vertical-align: top;
}
th {
  background: #e2e8f0;
  color: #0f172a;
  font-weight: 700;
}
tr:nth-child(even) td {
  background: #f8fafc;
}
.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.center {
  text-align: center;
}
.badge {
  display: inline-block;
  padding: 1px 6px;
  border-radius: 4px;
  font-weight: 700;
  font-size: 10px;
  white-space: nowrap;
}
.badge-pass {
  background: #dcfce7;
  color: #166534;
  border: 1px solid #86efac;
}
.badge-warn {
  background: #fef3c7;
  color: #92400e;
  border: 1px solid #fcd34d;
}
.badge-block {
  background: #fee2e2;
  color: #991b1b;
  border: 1px solid #fca5a5;
}
.badge-mua {
  background: #fef3c7;
  color: #92400e;
  border: 1px solid #d97706;
}
.badge-verified {
  background: #ccfbf1;
  color: #115e59;
  border: 1px solid #5eead4;
}
.badge-synthetic {
  background: #fee2e2;
  color: #991b1b;
  border: 1px solid #f87171;
}
.qc-pills {
  margin-bottom: 6px;
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}
.notice-box {
  background: #fffbeb;
  border: 1px solid #f59e0b;
  color: #78350f;
  padding: 7px 10px;
  border-radius: 5px;
  font-size: 10.8px;
}
.notes-box {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  padding: 8px 10px;
  border-radius: 5px;
  white-space: pre-wrap;
}
.signoff {
  margin-top: 14px;
  border: 1.8px solid #0f172a;
  border-radius: 6px;
  padding: 10px 12px;
  background: #ffffff;
  break-inside: avoid;
}
.signoff-title {
  font-weight: 800;
  font-size: 12px;
  color: #0f172a;
  margin-bottom: 8px;
  text-transform: uppercase;
}
.signoff-grid {
  display: grid;
  grid-template-columns: 1.4fr 1fr;
  gap: 12px 18px;
  margin-top: 8px;
}
.sig-line {
  border-bottom: 1px dashed #475569;
  height: 26px;
  margin-bottom: 4px;
}
.footer-note {
  margin-top: 10px;
  font-size: 9.8px;
  color: #475569;
  border-top: 1px solid #e2e8f0;
  padding-top: 6px;
}
@media print {
  body {
    padding: 0;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }
}
"""


def render_surgical_card_html(card_input: SurgicalCardInput) -> str:
    """Render a self-contained offline printable Vietnamese A4 HTML surgical drill sheet.

    Contains zero external URLs (no ``http://``, ``https://``, ``<script``, or ``@import``),
    embeds vector SVG FDI arch & drill-depth diagrams, applies ``html.escape(..., quote=True)``
    to every dynamic string, and always includes the mandatory clinician sign-off block.
    """
    card = _require_card_input(card_input)

    arch_svg = render_fdi_arch_svg(card, standalone=False)
    depth_svg = render_drill_depth_svg(card, standalone=False)
    arch_label = _derive_arch_label(card)

    prov_badge_cls = (
        "badge-verified"
        if card.catalog_provenance_status == CATALOG_PROVENANCE_VERIFIED
        else "badge-synthetic"
    )
    prov_text = (
        "VERIFIED_VENDOR (Catalog hãng đã xác thực)"
        if card.catalog_provenance_status == CATALOG_PROVENANCE_VERIFIED
        else "SYNTHETIC_DEMO_ONLY (Catalog mô phỏng / demo)"
    )

    review_map = {
        "draft_ai": "Bản nháp AI (chưa bác sĩ duyệt)",
        "reviewed": "Đã rà soát sơ bộ (chưa ký duyệt)",
        "approved": "Đã được bác sĩ phê duyệt",
    }
    review_text = review_map[card.review_status]

    watermark_html = ""
    if card.requires_demo_watermark:
        wm_esc = _esc(DEMO_WATERMARK_TEXT)
        watermark_html = (
            f'<div class="watermark-overlay" aria-hidden="true">{wm_esc}</div>\n'
            f'<div class="watermark-banner" role="alert">{wm_esc}</div>\n'
        )

    # 1. Implant summary table rows
    imp_rows_html: List[str] = []
    for imp in card.implants:
        mua_cell = (
            f'<span class="badge badge-mua">MUA {_esc(_fmt_mm(imp.mua_angle_deg))}°</span>'
            if imp.mua_angle_deg > 0.0
            else "0° (Thẳng)"
        )
        tilt_txt = f"{_fmt_mm(imp.axis_tilt_deg)}°" if imp.axis_tilt_deg is not None else "—"
        sleeve_abut_parts = [p for p in (imp.sleeve_ref, imp.abutment_ref) if p]
        sleeve_abut = " / ".join(sleeve_abut_parts) if sleeve_abut_parts else "—"
        imp_rows_html.append(
            "<tr>"
            f'<td class="center"><strong>{imp.site_fdi}</strong></td>'
            f"<td>{_esc(imp.implant_id)}</td>"
            f"<td>{_esc(imp.manufacturer)}<br/><small>{_esc(imp.catalog_ref)}</small></td>"
            f'<td class="num">Ø{_esc(_fmt_mm(imp.diameter_mm))} × {_esc(_fmt_mm(imp.length_mm))}</td>'
            f'<td class="center">{mua_cell}</td>'
            f'<td class="num">{_esc(_fmt_mm(imp.sleeve_offset_mm))} mm</td>'
            f'<td class="num"><strong>{_esc(_fmt_mm(imp.total_drilling_depth_mm))} mm</strong></td>'
            f'<td class="num">{_esc(tilt_txt)}</td>'
            f"<td>{_esc(sleeve_abut)}</td>"
            f"<td>{_esc(imp.notes) if imp.notes else '—'}</td>"
            "</tr>"
        )

    # 2. Drill protocol table rows
    all_drill_rows = _collect_all_drill_rows(card)
    if all_drill_rows:
        drill_rows_html: List[str] = []
        for fdi_opt, step in all_drill_rows:
            fdi_txt = str(fdi_opt) if fdi_opt is not None else "—"
            tip_txt = (
                f"{_fmt_mm(step.tip_depth_mm)} mm"
                if step.tip_depth_mm is not None
                else UNMEASURED_TEXT
            )
            rpm_txt = f"{step.rpm_max} RPM" if step.rpm_max is not None else "Theo hãng"
            note_parts = [p for p in (step.irrigation, step.notes) if p]
            note_txt = " · ".join(note_parts) if note_parts else "—"
            drill_rows_html.append(
                "<tr>"
                f'<td class="center"><strong>{_esc(fdi_txt)}</strong></td>'
                f'<td class="center">{step.step_index}</td>'
                f"<td>{_esc(step.drill_ref)}</td>"
                f"<td>{_esc(step.role)}</td>"
                f'<td class="num">Ø{_esc(_fmt_mm(step.drill_diameter_mm))}</td>'
                f'<td class="num">{_esc(_fmt_mm(step.working_length_mm))} mm</td>'
                f'<td class="num"><strong>{_esc(_fmt_mm(step.stop_depth_mm))} mm</strong></td>'
                f'<td class="num">{_esc(tip_txt)}</td>'
                f'<td class="num">{_esc(_fmt_mm(step.collar_height_mm))} mm</td>'
                f'<td class="num">{_esc(rpm_txt)}</td>'
                f"<td>{_esc(note_txt)}</td>"
                "</tr>"
            )
        drill_section_body = (
            "<table><thead><tr>"
            '<th class="center">FDI</th>'
            '<th class="center">Bước</th>'
            "<th>Mã mũi khoan</th>"
            "<th>Vai trò</th>"
            '<th class="num">Ø (mm)</th>'
            '<th class="num">Dài làm việc</th>'
            '<th class="num">Độ sâu cữ</th>'
            '<th class="num">Sâu tới chóp</th>'
            '<th class="num">Cao cữ</th>'
            '<th class="num">Tốc độ</th>'
            "<th>Tưới rửa / Ghi chú</th>"
            "</tr></thead><tbody>"
            + "\n".join(drill_rows_html)
            + "</tbody></table>"
        )
    else:
        drill_section_body = (
            '<div class="notice-box">'
            + _esc(
                "CHƯA CÓ TRÌNH TỰ MŨI KHOAN CHI TIẾT — Hệ thống không tự ý suy diễn mã mũi hoặc chiều dài "
                "làm việc. Bác sĩ cần đối chiếu trực tiếp bộ kit phẫu thuật của hãng trước khi khoan."
            )
            + "</div>"
        )

    # 3. QC checklist table
    qc_counts = {"PASS": 0, "WARN": 0, "BLOCK": 0}
    for item in card.qc_items:
        qc_counts[item.status] += 1

    qc_pills_html = (
        '<div class="qc-pills">'
        f'<span class="badge badge-pass">PASS: {qc_counts["PASS"]}</span>'
        f'<span class="badge badge-warn">WARN: {qc_counts["WARN"]}</span>'
        f'<span class="badge badge-block">BLOCK: {qc_counts["BLOCK"]}</span>'
        "</div>"
    )
    if card.qc_items:
        qc_rows_html: List[str] = []
        status_cls = {"PASS": "badge-pass", "WARN": "badge-warn", "BLOCK": "badge-block"}
        for item in card.qc_items:
            meas_txt = _fmt_clearance_floor(item.measured_mm, item.unit)
            thr_txt = (
                _fmt_clearance_floor(item.threshold_mm, item.unit)
                if item.threshold_mm is not None
                else "—"
            )
            fdi_txt = str(item.site_fdi) if item.site_fdi is not None else "—"
            qc_rows_html.append(
                "<tr>"
                f"<td>{_esc(item.check_id)}</td>"
                f"<td>{_esc(item.label)}</td>"
                f'<td class="center">{_esc(fdi_txt)}</td>'
                f'<td class="num"><strong>{_esc(meas_txt)}</strong></td>'
                f'<td class="num">{_esc(thr_txt)}</td>'
                f'<td class="center"><span class="badge {status_cls[item.status]}">{_esc(item.status)}</span></td>'
                f"<td>{_esc(item.detail) if item.detail else '—'}</td>"
                "</tr>"
            )
        qc_section_body = (
            qc_pills_html
            + "<table><thead><tr>"
            "<th>Mã QC</th>"
            "<th>Hạng mục kiểm soát an toàn</th>"
            '<th class="center">FDI</th>'
            '<th class="num">Giá trị đo (cận dưới)</th>'
            '<th class="num">Ngưỡng khai báo</th>'
            '<th class="center">Trạng thái</th>'
            "<th>Chi tiết</th>"
            "</tr></thead><tbody>"
            + "\n".join(qc_rows_html)
            + "</tbody></table>"
        )
    else:
        qc_section_body = (
            qc_pills_html
            + '<div class="notice-box">'
            + _esc(
                "Chưa có hạng mục kiểm soát an toàn (QC) định lượng đính kèm. Bác sĩ bắt buộc kiểm tra "
                "trực tiếp khoảng cách tới ống thần kinh, xoang hàm, răng kế cận và vỏ xương trên lát cắt CBCT."
            )
            + "</div>"
        )

    notes_section_html = ""
    if card.clinical_notes:
        notes_section_html = (
            '<section class="section">'
            "<h2>5. Ghi chú lâm sàng</h2>"
            f'<div class="notes-box">{_esc(card.clinical_notes)}</div>'
            "</section>"
        )

    created_txt = card.created_utc if card.created_utc is not None else "Không khai báo"
    kit_txt = card.kit_ref if card.kit_ref else "Chưa chỉ định"
    guide_txt = card.guide_ref if card.guide_ref else "Chưa chỉ định"

    doc = (
        "<!DOCTYPE html>\n"
        '<html lang="vi">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        f"<title>{_esc(SURGICAL_CARD_HEADER_TITLE)} — {_esc(card.case_code)}</title>\n"
        f"<style>{_HTML_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="sheet">\n'
        f"{watermark_html}"
        '<header class="header">\n'
        f"<h1>{_esc(SURGICAL_CARD_HEADER_TITLE)}</h1>\n"
        '<div class="meta-grid">\n'
        f'<div><span class="meta-label">Mã hồ sơ ẩn danh: </span><span class="meta-val">{_esc(card.case_code)}</span></div>\n'
        f'<div><span class="meta-label">Cung hàm: </span><span class="meta-val">{_esc(arch_label)}</span></div>\n'
        f'<div><span class="meta-label">Thời điểm xuất (UTC): </span><span class="meta-val">{_esc(created_txt)}</span></div>\n'
        f'<div><span class="meta-label">Bộ kit phẫu thuật: </span><span class="meta-val">{_esc(kit_txt)}</span></div>\n'
        f'<div><span class="meta-label">Máng hướng dẫn: </span><span class="meta-val">{_esc(guide_txt)}</span></div>\n'
        f'<div><span class="meta-label">Trạng thái duyệt: </span><span class="meta-val">{_esc(review_text)}</span></div>\n'
        f'<div style="grid-column: 1 / -1;"><span class="meta-label">Nguồn gốc catalog: </span>'
        f'<span class="badge {prov_badge_cls}">{_esc(prov_text)}</span></div>\n'
        "</div>\n"
        "</header>\n"
        '<section class="section">\n'
        "<h2>1. Bản đồ cung răng FDI &amp; Biểu đồ độ sâu cữ khoan</h2>\n"
        f'<div class="svg-wrap">{arch_svg}</div>\n'
        f'<div class="svg-wrap">{depth_svg}</div>\n'
        "</section>\n"
        '<section class="section">\n'
        "<h2>2. Bảng tổng hợp vị trí Implant</h2>\n"
        "<table><thead><tr>"
        '<th class="center">FDI</th>'
        "<th>Mã trụ</th>"
        "<th>Hãng / Catalog</th>"
        '<th class="num">Ø × L (mm)</th>'
        '<th class="center">MUA</th>'
        '<th class="num">Offset ống dẫn</th>'
        '<th class="num">Tổng sâu khoan</th>'
        '<th class="num">Góc nghiêng</th>'
        "<th>Ống dẫn / Abutment</th>"
        "<th>Ghi chú</th>"
        "</tr></thead><tbody>\n"
        + "\n".join(imp_rows_html)
        + "\n</tbody></table>\n"
        "</section>\n"
        '<section class="section">\n'
        "<h2>3. Trình tự mũi khoan theo vị trí</h2>\n"
        f"{drill_section_body}\n"
        "</section>\n"
        '<section class="section">\n'
        "<h2>4. Danh mục kiểm soát an toàn (QC Checklist)</h2>\n"
        f"{qc_section_body}\n"
        "</section>\n"
        f"{notes_section_html}\n"
        '<section class="signoff">\n'
        f'<div class="signoff-title">{_esc(CLINICIAN_SIGNOFF_LABEL)}</div>\n'
        "<div>"
        + _esc(
            "☐ Đã kiểm tra khớp máng hướng dẫn trên mẫu hàm / miệng và cửa sổ kiểm tra độ khít."
        )
        + "</div>\n"
        "<div>"
        + _esc(
            "☐ Đã đối chiếu đúng mã implant, chiều dài mũi khoan, cữ dừng và vị trí giải phẫu nguy hiểm."
        )
        + "</div>\n"
        '<div class="signoff-grid">\n'
        "<div>"
        '<div class="sig-line"></div>'
        '<small>Bác sĩ phụ trách (Ký &amp; ghi rõ họ tên)</small>'
        "</div>\n"
        "<div>"
        '<div class="sig-line"></div>'
        '<small>Ngày / giờ xác nhận (DD/MM/YYYY · HH:MM)</small>'
        "</div>\n"
        "</div>\n"
        "</section>\n"
        '<footer class="footer-note">'
        + _esc(
            "Tài liệu hỗ trợ lập kế hoạch DIBIX Studio · Không chứa thông tin định danh cá nhân (0-PHI) "
            "và không suy diễn mật độ xương định lượng từ giá trị xám CBCT (0-F06). Khoảng cách an toàn "
            "được cắt xuống theo hướng bảo thủ; quyết định điều trị thuộc về bác sĩ phẫu thuật."
        )
        + "</footer>\n"
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )

    if _FORBIDDEN_HTML_OUTPUT_RE.search(doc):
        raise SurgicalCardError("html: FORBIDDEN_EXTERNAL_OR_SCRIPT_CONTENT")
    return doc


# ---------------------------------------------------------------------------
# 4. Symlink / Reparse-Point Guard & Atomic Bundle Exporter
# ---------------------------------------------------------------------------
def _is_symlink_or_reparse(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    if file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
        return True
    reparse_tag = int(getattr(st, "st_reparse_tag", 0) or 0)
    if reparse_tag in _LINK_REPARSE_TAGS:
        return True
    return False


def _is_os_root_symlink(path: Path) -> bool:
    if len(path.parts) != 2 or path.parts[0] != "/":
        return False
    if sys.platform == "darwin":
        return path.parts[1] in ("var", "tmp", "etc")
    if sys.platform.startswith("linux"):
        return path.parts[1] in ("bin", "sbin", "lib", "lib64")
    return False


def _has_symlink_or_reparse_in_chain(path: Path) -> bool:
    abs_path = Path(os.path.abspath(os.fspath(path)))
    for cur in [abs_path, *abs_path.parents]:
        if _is_os_root_symlink(cur):
            continue
        if _is_symlink_or_reparse(cur):
            return True
    return False


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_files_atomic(dest_dir: Path, payloads: Dict[str, bytes]) -> Dict[str, Path]:
    if _is_symlink_or_reparse(dest_dir) or _has_symlink_or_reparse_in_chain(dest_dir):
        raise SurgicalCardError("out_dir: SYMLINK_OR_REPARSE_POINT_REJECTED")
    if dest_dir.exists() and not dest_dir.is_dir():
        raise SurgicalCardError("out_dir: NOT_A_DIRECTORY")

    targets = {name: dest_dir / name for name in payloads}
    for tgt in targets.values():
        if _is_symlink_or_reparse(tgt):
            raise SurgicalCardError("out_dir: TARGET_SYMLINK_OR_REPARSE_POINT_REJECTED")
        if tgt.exists() and tgt.is_dir():
            raise SurgicalCardError("out_dir: TARGET_IS_DIRECTORY")

    dest_dir.mkdir(parents=True, exist_ok=True)
    if _is_symlink_or_reparse(dest_dir) or _has_symlink_or_reparse_in_chain(dest_dir):
        raise SurgicalCardError("out_dir: SYMLINK_OR_REPARSE_POINT_REJECTED")

    staged: Dict[str, Path] = {}
    try:
        for name, data in payloads.items():
            tgt = targets[name]
            if _is_symlink_or_reparse(tgt) or (tgt.exists() and tgt.is_dir()):
                raise SurgicalCardError("out_dir: TARGET_SYMLINK_OR_REPARSE_POINT_REJECTED")
            fd, tmp_str = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=os.fspath(dest_dir))
            tmp_path = Path(tmp_str)
            staged[name] = tmp_path
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())

        for name, tmp_path in list(staged.items()):
            tgt = targets[name]
            if _is_symlink_or_reparse(tgt) or (tgt.exists() and tgt.is_dir()):
                raise SurgicalCardError("out_dir: TARGET_SYMLINK_OR_REPARSE_POINT_REJECTED")
            atomic_replace_with_retry(tmp_path, tgt)
            del staged[name]
    finally:
        for tmp_path in staged.values():
            try:
                tmp_path.unlink()
            except OSError:
                continue

    return targets


def export_surgical_card(
    card_input: SurgicalCardInput,
    out_dir: Union[str, os.PathLike],
) -> SurgicalCardExportResult:
    """Atomically export ``surgical_drill_card.html``, ``fdi_arch_map.svg``, and ``surgical_card_manifest.json``.

    Rejects symlinks and Windows NTFS reparse points on ``out_dir``, its parent chain, and any
    pre-existing target files, writes all files atomically via ``ivn.atomic_io``, and returns
    exact SHA-256 digests for all three exported artifacts.
    """
    card = _require_card_input(card_input)
    if not isinstance(out_dir, (str, os.PathLike)):
        raise SurgicalCardError("out_dir: INVALID_OUT_DIR_TYPE")
    raw_dir = os.fspath(out_dir)
    if type(raw_dir) is not str or not raw_dir.strip() or "\x00" in raw_dir:
        raise SurgicalCardError("out_dir: INVALID_OUT_DIR_PATH")
    dest_dir = Path(raw_dir)

    html_text = render_surgical_card_html(card)
    svg_text = render_fdi_arch_svg(card, standalone=True)
    html_bytes = html_text.encode("utf-8")
    svg_bytes = svg_text.encode("utf-8")
    html_sha = _sha256_bytes(html_bytes)
    svg_sha = _sha256_bytes(svg_bytes)

    if not (_SHA256_HEX_RE.fullmatch(html_sha) and _SHA256_HEX_RE.fullmatch(svg_sha)):
        raise SurgicalCardError("manifest: INVALID_SHA256_DIGEST")

    created_utc = card.created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    qc_summary = {"PASS": 0, "WARN": 0, "BLOCK": 0}
    for item in card.qc_items:
        qc_summary[item.status] += 1

    manifest_core: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "case_code": card.case_code,
        "created_utc": created_utc,
        "catalog_provenance_status": card.catalog_provenance_status,
        "is_demo_or_synthetic": card.is_demo_or_synthetic,
        "research_only": card.research_only,
        "watermark_applied": card.requires_demo_watermark,
        "review_status": card.review_status,
        "implant_count": len(card.implants),
        "fdi_sites": [imp.site_fdi for imp in card.implants],
        "qc_summary": qc_summary,
    }
    # Defense-in-depth zero-PHI/F06 check on manifest metadata before attaching raw SHA-256 digests
    try:
        validate_clean_nested_payload(
            manifest_core,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=True,
        )
    except PhiF06GuardError as exc:
        raise SurgicalCardError(str(exc)) from None

    manifest: Dict[str, Any] = {
        **manifest_core,
        "files": {
            _EXPORT_HTML_FILENAME: {
                "sha256": html_sha,
                "size_bytes": len(html_bytes),
            },
            _EXPORT_SVG_FILENAME: {
                "sha256": svg_sha,
                "size_bytes": len(svg_bytes),
            },
        },
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    manifest_sha = _sha256_bytes(manifest_bytes)

    targets = _write_files_atomic(
        dest_dir,
        {
            _EXPORT_HTML_FILENAME: html_bytes,
            _EXPORT_SVG_FILENAME: svg_bytes,
            _EXPORT_MANIFEST_FILENAME: manifest_bytes,
        },
    )

    return SurgicalCardExportResult(
        out_dir=dest_dir,
        html_path=targets[_EXPORT_HTML_FILENAME],
        svg_path=targets[_EXPORT_SVG_FILENAME],
        manifest_path=targets[_EXPORT_MANIFEST_FILENAME],
        sha256={
            _EXPORT_HTML_FILENAME: html_sha,
            _EXPORT_SVG_FILENAME: svg_sha,
            _EXPORT_MANIFEST_FILENAME: manifest_sha,
        },
        manifest=json.loads(manifest_bytes.decode("utf-8")),
    )
