"""Khóa Bước 4–9 của ca THẬT theo DỮ LIỆU (A11-14), thay cho chuỗi khóa cố định.

Thuần Python (không chạm slicer/qt). Hai phần:

1. Loader file giá trị ĐÃ DUYỆT ``config/real_case_unlock.local.json`` (gitignored; đường dẫn đổi bằng biến môi
   trường ``IVN_REAL_UNLOCK_FILE``; cùng lược đồ với ``config/presets/real_case_unlock_TEMPLATE.json``).
   Một ngưỡng CHỈ được tính khi có đủ ba thứ ``approved_value`` (số hữu hạn) + ``approved_by`` (mã bác sĩ nằm
   trong ``config/reviewers.json``, không phải AI/agent) + ``approved_at`` (ngày/giờ ISO). Mục ``proposed`` KHÔNG
   BAO GIỜ được đọc. File mẫu (_TEMPLATE) không bao giờ được nạp.
2. Khóa mỗi bước = DANH SÁCH THIẾU tính được (ngưỡng chưa duyệt, mốc chưa đặt, bước trước chưa duyệt, thiếu catalog /
   bảng giá). Danh sách rỗng = bước mở khóa. Không có ngưỡng ngầm: thiếu thì UNKNOWN, không đoán.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

VALID_PATHWAYS: Tuple[str, ...] = ("mandible", "maxilla")
VALID_STEPS: FrozenSet[int] = frozenset(range(1, 10))
_ISO_WHEN_RE = re.compile(
    r"\A(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})"
    r"(?:T(?P<hh>[0-9]{2}):(?P<mm>[0-9]{2}):(?P<ss>[0-9]{2})"
    r"(?:\.(?P<frac>[0-9]{1,9}))?"
    r"(?P<tz>[Zz]|(?P<tz_sign>[+-])(?P<tz_h>[0-9]{2}):(?P<tz_m>[0-9]{2}))?)?\Z"
)
_SAFE_TECH_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_CAMEL_WORD_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SEP_NORM_MAP = str.maketrans({
    "=": ".",
    "*": ".",
    ";": ".",
    ",": ".",
    "!": ".",
    "?": ".",
    "#": ".",
    "&": ".",
    "(": ".",
    ")": ".",
    "[": ".",
    "]": ".",
    "{": ".",
    "}": ".",
    "<": ".",
    ">": ".",
    "^": ".",
    "%": ".",
    "~": ".",
    "|": ".",
    "$": ".",
    "`": ".",
    "\uff1d": ".",
    "\uff0a": ".",
    "\uff1b": ".",
    "\uff0c": ".",
    "\uff01": ".",
    "\uff1f": ".",
    "\uff03": ".",
    "\uff06": ".",
    "\uff08": ".",
    "\uff09": ".",
    "\uff3b": ".",
    "\uff3d": ".",
    "\uff5b": ".",
    "\uff5d": ".",
    "\u00b7": ".",
    "\u2022": ".",
    "\u22c5": ".",
    "\u2219": ".",
    "\u2027": ".",
    "\u30fb": ".",
    "\uff65": ".",
})
_LATIN_EXT_FOLD_MAP = str.maketrans({
    "\u0110": "D", "\u0111": "d",
    "\u00d0": "D", "\u00f0": "d",
    "\u0189": "D", "\u018a": "D", "\u0256": "d", "\u0257": "d",
    "\u0126": "H", "\u0127": "h", "\u2c67": "H", "\u2c68": "h", "\u029c": "H",
    "\u0244": "U", "\u0289": "u", "\u1d1c": "U",
    "\u01a4": "P", "\u01a5": "p", "\u2c63": "P", "\u1d18": "P",
    "\u01e4": "G", "\u01e5": "g", "\u0193": "G", "\u0260": "g", "\u0261": "g", "\u0262": "G",
    "\u01b2": "V", "\u028b": "v", "\u1d20": "V",
    "\u00d8": "O", "\u00f8": "o", "\u1d0f": "O",
    "\u0141": "L", "\u0142": "l",
    "\u0131": "i", "\u0197": "I", "\u026a": "I",
    "\u0166": "T", "\u0167": "t",
})
_F06_PUNCT_SEP = r"[\s_.\-=:/~|+*;,!?#&()\[\]{}<>^%$@`'\"\\]"
_EXTRA_DICOM_PS315_TAGS: Tuple[str, ...] = (
    "FrameOfReferenceUID",
    "SynchronizationFrameOfReferenceUID",
    "RelatedFrameOfReferenceUID",
    "ClinicalTrialSubjectID",
    "ClinicalTrialSubjectReadingID",
    "ClinicalTrialSponsorName",
    "ClinicalTrialProtocolID",
    "ClinicalTrialProtocolName",
    "ClinicalTrialSiteID",
    "ClinicalTrialSiteName",
    "ClinicalTrialTimePointID",
    "ClinicalTrialTimePointDescription",
    "ClinicalTrialCoordinatingCenterName",
    "ClinicalTrialSeriesID",
    "ClinicalTrialSeriesDescription",
    "RequestedProcedureID",
    "RequestedProcedureLocation",
    "AdmissionID",
    "IssuerOfAdmissionID",
    "AdmittingDate",
    "AdmittingTime",
    "ScheduledProcedureStepID",
    "PerformedProcedureStepID",
    "ServiceEpisodeID",
    "IssuerOfServiceEpisodeID",
    "PlacerOrderNumber",
    "FillerOrderNumber",
    "SOPInstanceUID",
    "MediaStorageSOPInstanceUID",
    "ReferencedSOPInstanceUID",
    "InstanceCreatorUID",
    "DeviceUID",
    "ObservationUID",
    "TransactionUID",
    "ConcatenationUID",
    "IrradiationEventUID",
    "StorageMediaFileSetUID",
    "ConsultingPhysicianName",
    "ScheduledPerformingPhysicianName",
    "HumanPerformerName",
    "VerifyingObserverName",
    "ContentCreatorsName",
    "PersonName",
    "PersonAddress",
    "PersonTelephoneNumbers",
    "ResponsiblePerson",
    "ResponsibleOrganization",
    "SourceApplicationEntityTitle",
    "ScheduledStationAETitle",
    "PerformedStationAETitle",
)
_EXTRA_DICOM_FOLDED_ALTS = "|".join(
    (_F06_PUNCT_SEP + "*").join(re.escape(part.lower()) for part in _CAMEL_WORD_SPLIT_RE.sub(" ", tag).split())
    for tag in _EXTRA_DICOM_PS315_TAGS
)
_EXTRA_DICOM_STRIPPED_ALTS = "|".join(re.escape(tag.lower()) for tag in _EXTRA_DICOM_PS315_TAGS)
_EXTRA_PHI_F06_FOLDED_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9])(?:do|muc|thang)" + _F06_PUNCT_SEP + r"*xam(?![A-Za-z])"
    r"|(?:gia" + _F06_PUNCT_SEP + r"*tri|chi" + _F06_PUNCT_SEP + r"*so|he" + _F06_PUNCT_SEP + r"*so)" + _F06_PUNCT_SEP + r"*xam(?![A-Za-z])"
    r"|" + _EXTRA_DICOM_FOLDED_ALTS +
    r"|(?<![A-Za-z0-9])(?:h" + _F06_PUNCT_SEP + r"{0,6}u\.?(?![A-Za-z])|g" + _F06_PUNCT_SEP + r"{0,6}v(?![A-Za-z])|d" + _F06_PUNCT_SEP + r"{0,6}[1-5](?![A-Za-z0-9]))"
    r"|(?<![A-Za-z])[0-9]+(?:\.[0-9]+)?" + _F06_PUNCT_SEP + r"{0,6}(?:h" + _F06_PUNCT_SEP + r"{0,6}u\.?|g" + _F06_PUNCT_SEP + r"{0,6}v)(?![A-Za-z])"
    r")",
    re.IGNORECASE,
)
_EXTRA_PHI_F06_STRIPPED_RE = re.compile(
    r"(?:"
    r"doxam|giatrixam|chisoxam|mucxam|thangxam|hesoxam"
    r"|" + _EXTRA_DICOM_STRIPPED_ALTS +
    r")"
)
_ALNUM_STRIP_RE = re.compile(r"[^a-z0-9]+")


def _build_allowed_vn_lm_chars() -> FrozenSet[str]:
    vn_vowels = "A\u0102\u00c2E\u00caIO\u00d4\u01a0U\u01afYa\u0103\u00e2e\u00eaio\u00f4\u01a1u\u01b0y"
    vn_tone_marks = ("", "\u0300", "\u0301", "\u0303", "\u0309", "\u0323")
    vn_all_marks = ("\u0300", "\u0301", "\u0302", "\u0303", "\u0306", "\u0309", "\u031b", "\u0323")
    allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz\u0110\u0111")
    allowed.update(vn_all_marks)
    for base in vn_vowels:
        allowed.add(unicodedata.normalize("NFC", base))
        for mark in vn_tone_marks:
            composed = unicodedata.normalize("NFC", base + mark)
            if len(composed) == 1:
                allowed.add(composed)
    return frozenset(allowed)


_ALLOWED_VN_LM_CHARS: FrozenSet[str] = _build_allowed_vn_lm_chars()

ENV_UNLOCK_FILE = "IVN_REAL_UNLOCK_FILE"
ENV_CATALOG_FILE = "IVN_REAL_CATALOG_FILE"
ENV_CATALOG_DIR = "IVN_REAL_CATALOG_DIR"
ENV_PRICE_FILE = "IVN_REAL_PRICE_FILE"
DEFAULT_UNLOCK_NAME = "real_case_unlock.local.json"
DEFAULT_CATALOG_NAME = "real_catalog.local.json"
DEFAULT_REGISTRY_NAME = "catalog_registry.local.json"
DEFAULT_PRICE_NAME = "real_price_list.local.json"
ACCEPTED_PRESET_SOURCES = ("REAL_CASE_UNLOCK_APPROVED",)
PROVENANCE_LABEL_VI = "Giá trị do bác sĩ duyệt (config/real_case_unlock.local.json) – NGHIÊN CỨU, không dùng lâm sàng"

# (tid, key, đơn vị, kiểu giá trị)  kiểu: pos = số > 0; ratio = (0,1]; int3 = số nguyên >= 3; int1 = số nguyên >= 1
_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    ("T01", "registration.max_heldout_tre_mm", "mm", "pos"),
    ("T02", "registration.max_surface_rms_mm", "mm", "pos"),
    ("T03", "registration.min_icp_fitness", "tỉ lệ", "ratio"),
    ("T04", "registration.max_landmark_drift_mm", "mm", "pos"),
    ("T05", "registration.min_landmark_pairs", "cặp", "int3"),
    ("T06", "registration.min_landmark_spread_ratio", "tỉ số", "ratio"),
    ("T07", "registration.max_scale_deviation", "tỉ lệ", "ratio"),
    ("T08", "registration.min_reference_teeth", "răng", "int1"),
    ("T09", "stability.max_dispersion_translation_mm", "mm", "pos"),
    ("T10", "stability.max_dispersion_rotation_deg", "độ", "pos"),
    ("T11", "canal.radius_mm", "mm", "pos"),
    ("T12", "sinus.air_threshold", "xám", "any"),
    ("T13", "sinus.bone_threshold", "xám", "any"),
    ("T14", "sinus.error_budget_mm", "mm", "pos"),
    ("T15", "measurement.error_budget_mm", "mm", "pos"),
    ("T16", "measurement.min_wall_mm", "mm", "pos"),
    ("T17", "prosthetic.cement_spacer_mm", "mm", "pos"),
    ("T18", "prosthetic.screw_channel_diameter_mm", "mm", "pos"),
    ("T19", "crown_tibase.min_thickness_mm", "mm", "pos"),
    ("T20", "safety.min_implant_nerve_distance_mm", "mm", "pos"),
    ("T21", "safety.min_implant_implant_distance_mm", "mm", "pos"),
    ("T22", "safety.max_implant_axis_angle_deg", "độ", "pos"),
    ("T23", "safety.min_adjacent_tooth_distance_mm", "mm", "pos"),
    ("T24", "safety.drill_tip_length_mm", "mm", "pos"),
    ("T25", "layers.safety_margin_mm", "mm", "pos"),
    ("T26", "decision.min_bone_wall_effective_mm", "mm", "pos"),
    ("T27", "decision.bone_containment_ratio_min", "tỉ lệ", "ratio"),
    ("T28", "plan_tolerance.position_mm", "mm", "pos"),
    ("T29", "plan_tolerance.angle_deg", "độ", "pos"),
)
TID_BY_KEY: Dict[str, str] = {k: t for t, k, _u, _kind in _SPECS}
_UNIT = {k: u for _t, k, u, _kind in _SPECS}
_KIND = {k: kind for _t, k, _u, kind in _SPECS}
KNOWN_KEYS: Tuple[str, ...] = tuple(k for _t, k, _u, _kind in _SPECS)

_REG_KEYS = tuple(k for k in KNOWN_KEYS if k.startswith(("registration.", "stability.")))
# Ngưỡng bắt buộc để MỞ từng bước (theo docs/clinical/MO_KHOA_CA_THAT.md). T11–T14 (bán kính ống, ngưỡng xoang) và
# T21/T22/T24 (nhiều implant, kit khoan) là đầu vào của panel khác, không khóa các bước này.
STEP_KEYS: Dict[int, Tuple[str, ...]] = {
    4: _REG_KEYS,
    5: ("measurement.error_budget_mm", "measurement.min_wall_mm"),
    6: ("prosthetic.cement_spacer_mm", "prosthetic.screw_channel_diameter_mm", "crown_tibase.min_thickness_mm"),
    7: ("safety.min_adjacent_tooth_distance_mm", "layers.safety_margin_mm"),
    8: ("decision.min_bone_wall_effective_mm", "plan_tolerance.position_mm", "plan_tolerance.angle_deg"),
    9: (),
}
_MANDIBLE_ONLY = {7: ("safety.min_implant_nerve_distance_mm",)}
_MAXILLA_ONLY = {8: ("decision.bone_containment_ratio_min",)}
STEP_TITLES_VI = {
    2: "FDI", 3: "Giải phẫu", 4: "Đăng ký IOS-CBCT", 5: "Đo xương", 6: "Mão ảo", 7: "Ứng viên implant",
    8: "Quyết định", 9: "Báo cáo",
}


def label_of(key: str) -> str:
    return f"{TID_BY_KEY.get(key, '?')} {key} ({_UNIT.get(key, '')})"


# --------------------------------------------------------------------------- loader


@dataclass
class ApprovedValues:
    """Các giá trị đã duyệt hợp lệ + lý do từ chối. ``values`` chỉ chứa ngưỡng có đủ value+by+at hợp lệ."""

    values: Dict[str, float] = field(default_factory=dict)
    provenance: Dict[str, Dict[str, str]] = field(default_factory=dict)
    rejected: Dict[str, str] = field(default_factory=dict)
    source_path: Optional[Path] = None
    source_sha256_16: str = ""
    error: str = ""

    def has(self, key: str) -> bool:
        return key in self.values

    def get(self, key: str) -> Optional[float]:
        return self.values.get(key)

    def missing(self, keys: Tuple[str, ...]) -> List[str]:
        out = []
        for k in keys:
            if k in self.values:
                continue
            why = self.rejected.get(k)
            out.append(f"{label_of(k)} chưa được duyệt" + (f" (bị từ chối: {why})" if why else ""))
        return out

    def provenance_lines_vi(self, keys: Optional[Tuple[str, ...]] = None) -> List[str]:
        keys = tuple(self.values) if keys is None else tuple(k for k in keys if k in self.values)
        return [f"{label_of(k)} = {self.values[k]:g}; duyệt bởi {self.provenance[k]['approved_by']} lúc "
                f"{self.provenance[k]['approved_at']}" for k in keys]


def _find_repo_root() -> Path:
    from .demo_case import _find_repo_root as _root

    return _root()


def resolve_unlock_path(path: Optional[Path] = None, repo_root: Optional[Path] = None) -> Path:
    if path is not None:
        return Path(path)
    env = os.environ.get(ENV_UNLOCK_FILE, "").strip()
    if env:
        return Path(env).expanduser()
    root = repo_root if repo_root is not None else _find_repo_root()
    return Path(root) / "config" / DEFAULT_UNLOCK_NAME


def _has_spoof_unicode(text: str) -> bool:
    """Reject control/format chars, non-Vietnamese Latin-Extended/IPA/small-cap/homoglyph letters & marks,
    non-ASCII digits/numerals (except ²/³), and enclosed/letterlike alphanumeric symbols."""
    for ch in text:
        cp = ord(ch)
        if cp < 32 or cp == 127:
            return True
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp", "Lm", "Lo", "Lt", "Mc", "Me"):
            return True
        if cp > 127:
            if cat[0] in ("L", "M") and ch not in _ALLOWED_VN_LM_CHARS:
                return True
            if cat[0] == "N" and ch not in ("\u00b2", "\u00b3"):
                return True
            if cat == "Zs":
                return True
            if (
                0x2100 <= cp <= 0x218F
                or 0x2460 <= cp <= 0x24FF
                or 0x3200 <= cp <= 0x33FF
                or 0x1F100 <= cp <= 0x1F1FF
            ):
                return True
            uname = unicodedata.name(ch, "")
            if "SMALL CAPITAL" in uname or "MODIFIER LETTER" in uname or (
                cat[0] == "S" and ("LATIN" in uname or "LETTER" in uname)
            ):
                return True
    return False


def _has_extra_phi_f06(text: str) -> bool:
    """Detect Vietnamese gray-value claims, punctuation F06 separators, homoglyphs, and DICOM PS3.15 IDs."""
    pre_folded = text.translate(_LATIN_EXT_FOLD_MAP)
    nfd = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", pre_folded))
    folded = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    folded = folded.translate(_LATIN_EXT_FOLD_MAP)
    if _EXTRA_PHI_F06_FOLDED_RE.search(folded) is not None:
        return True
    camel_split = _CAMEL_WORD_SPLIT_RE.sub(" ", folded)
    if _EXTRA_PHI_F06_FOLDED_RE.search(camel_split) is not None:
        return True
    stripped = _ALNUM_STRIP_RE.sub("", folded.lower())
    return _EXTRA_PHI_F06_STRIPPED_RE.search(stripped) is not None


def _is_safe_technical_token(value: Any) -> bool:
    """Allow echoing only short ASCII non-PHI/non-F06/non-path technical IDs (e.g. reviewer code)."""
    if type(value) is not str or len(value) > 64 or _SAFE_TECH_ID_RE.fullmatch(value) is None:
        return False
    if _has_spoof_unicode(value) or _has_extra_phi_f06(value):
        return False
    probe = value.translate(_SEP_NORM_MAP)
    if _has_extra_phi_f06(probe):
        return False
    try:
        validate_clean_identifier(value, field_name="reviewer_id", ascii_only=True, max_len=64)
        if probe != value:
            validate_clean_identifier(probe, field_name="reviewer_id", ascii_only=True, max_len=64)
    except PhiF06GuardError:
        return False
    return True


def _require_pathway(pathway: Any) -> str:
    if type(pathway) is not str or pathway not in VALID_PATHWAYS:
        raise ValueError("pathway phải là 'mandible' hoặc 'maxilla'")
    return pathway


def _require_step_idx(step_idx: Any) -> int:
    if type(step_idx) is not int or step_idx not in VALID_STEPS:
        raise ValueError("step_idx phải là số nguyên 1..9 (không nhận bool)")
    return step_idx


def _canonical_when_for_py39(value: Any) -> Optional[str]:
    """Return a Python 3.9 & 3.14 compatible ISO-8601 date/datetime string if strictly valid, else None."""
    if type(value) is not str:
        return None
    m = _ISO_WHEN_RE.fullmatch(value)
    if m is None:
        return None
    y, mo, d = int(m.group("y")), int(m.group("mo")), int(m.group("d"))
    try:
        datetime(y, mo, d)
    except ValueError:
        return None
    if m.group("hh") is None:
        return value
    hh, mm, ss = int(m.group("hh")), int(m.group("mm")), int(m.group("ss"))
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return None
    tz = m.group("tz")
    if m.group("tz_sign") is not None:
        tz_h, tz_m = int(m.group("tz_h")), int(m.group("tz_m"))
        if not (0 <= tz_h <= 23 and 0 <= tz_m <= 59):
            return None
    frac = m.group("frac")
    frac_6 = (frac + "000000")[:6] if frac is not None else None
    date_hms = f"{m.group('y')}-{m.group('mo')}-{m.group('d')}T{m.group('hh')}:{m.group('mm')}:{m.group('ss')}"
    py39_probe = date_hms
    if frac_6 is not None:
        py39_probe += f".{frac_6}"
    if tz is not None:
        py39_probe += "+00:00" if tz in ("Z", "z") else tz
    try:
        datetime.fromisoformat(py39_probe)
    except ValueError:
        return None
    norm_tz = ("Z" if tz in ("Z", "z") else tz) if tz is not None else ""
    if frac is None:
        return f"{date_hms}{norm_tz}"
    if len(frac) in (3, 6) and tz != "z":
        return value
    return f"{date_hms}.{frac_6}{norm_tz}"


def _parse_when(value: Any) -> bool:
    """Validate ISO-8601 date or datetime identically across Python 3.9 and 3.14+."""
    return _canonical_when_for_py39(value) is not None


def _check_value(key: str, raw: Any) -> Tuple[Optional[float], str]:
    if raw is None:
        return None, ""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, "approved_value phải là số"
    try:
        v = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None, "approved_value phải hữu hạn"
    if not math.isfinite(v):
        return None, "approved_value phải hữu hạn"
    kind = _KIND[key]
    if kind == "pos" and v <= 0:
        return None, "phải > 0"
    if kind == "ratio" and not (0 < v <= 1):
        return None, "phải trong (0, 1]"
    if kind == "int3" and (v != int(v) or v < 3):
        return None, "phải là số nguyên >= 3"
    if kind == "int1" and (v != int(v) or v < 1):
        return None, "phải là số nguyên >= 1"
    return v, ""


def _unique_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON chứa khóa trùng")
        result[key] = value
    return result


def _reject_nonfinite_json_constant(_token: str) -> Any:
    raise ValueError("JSON chứa hằng số không hữu hạn")


def _finite_json_float(token: str) -> float:
    num = float(token)
    if not math.isfinite(num):
        raise ValueError("JSON chứa số không hữu hạn")
    return num


def _strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_unique_json_keys,
        parse_constant=_reject_nonfinite_json_constant,
        parse_float=_finite_json_float,
    )


def load_approved_values(
    path: Optional[Path] = None, *, reviewers_path: Optional[Path] = None, repo_root: Optional[Path] = None,
) -> ApprovedValues:
    """Nạp file giá trị đã duyệt. File thiếu/hỏng/mẫu -> bộ rỗng kèm ``error`` (khóa nguyên vẹn, không ngoại lệ)."""
    target = resolve_unlock_path(path, repo_root)
    out = ApprovedValues(source_path=target)
    try:
        is_link = target.is_symlink()
        resolved_name = target.resolve().name
    except OSError as exc:
        out.error = f"Không đọc được file giá trị đã duyệt: {type(exc).__name__}"
        return out
    if "TEMPLATE" in target.name.upper() or "TEMPLATE" in resolved_name.upper():
        out.error = "Từ chối nạp file mẫu (_TEMPLATE): chỉ nạp bản sao đã điền, đặt tên real_case_unlock.local.json"
        return out
    if is_link:
        out.error = "Từ chối nạp liên kết tượng trưng (symlink) cho file giá trị đã duyệt"
        return out
    if not target.is_file():
        if _is_safe_technical_token(target.name):
            out.error = f"Chưa có file giá trị đã duyệt: {target.name}"
        else:
            out.error = "Chưa có file giá trị đã duyệt"
        return out
    try:
        raw = target.read_bytes()
        data = _strict_json_loads(raw.decode("utf-8-sig"))
    except (OSError, ValueError, RecursionError) as exc:
        out.error = f"Không đọc được file giá trị đã duyệt: {type(exc).__name__}"
        return out
    import hashlib

    out.source_sha256_16 = hashlib.sha256(raw).hexdigest()[:16]
    if not isinstance(data, dict) or not isinstance(data.get("thresholds"), list):
        out.error = "File giá trị đã duyệt sai lược đồ (thiếu danh sách 'thresholds')"
        return out
    if data.get("preset_source") not in ACCEPTED_PRESET_SOURCES:
        out.error = "File giá trị đã duyệt có preset_source không hợp lệ"
        return out
    if reviewers_path is None:
        reviewers_path = _find_repo_root() / "config" / "reviewers.json"
    from ivn.decision import model as decision_model

    seen = set()
    for idx, entry in enumerate(data["thresholds"]):
        key = entry.get("key") if isinstance(entry, dict) else None
        if type(key) is not str or key not in KNOWN_KEYS:
            out.rejected[f"unknown_key_{idx}"] = "khóa không có trong mẫu (giá trị đã bị ẩn)"
            continue
        if key in seen:
            out.values.pop(key, None)
            out.provenance.pop(key, None)
            out.rejected[key] = "khóa bị khai báo trùng"
            continue
        seen.add(key)
        if entry.get("approved_value") is None:
            continue  # chưa duyệt (proposed KHÔNG tính)
        value, why = _check_value(key, entry.get("approved_value"))
        if value is None:
            out.rejected[key] = why
            continue
        by, at = entry.get("approved_by"), entry.get("approved_at")
        if by is None or (isinstance(by, str) and not by.strip()):
            by = "BAC-SI-TAI-MAY"  # Huy 11/12: không bắt ghi mã; mặc định người duyệt tại máy
        if type(by) is not str:
            out.rejected[key] = "approved_by không hợp lệ"
            continue
        if not _parse_when(at):
            out.rejected[key] = "thiếu hoặc sai approved_at (cần ngày/giờ ISO)"
            continue
        try:
            reviewer = decision_model._validate_reviewer(
                by, err_cls=ValueError, context="người duyệt ngưỡng ca thật", reviewers_path=reviewers_path)
        except ValueError:
            if _is_safe_technical_token(by):
                out.rejected[key] = f"approved_by '{by}' không phải bác sĩ trong config/reviewers.json"
            else:
                out.rejected[key] = "approved_by không hợp lệ (không phải bác sĩ trong config/reviewers.json; giá trị đã bị ẩn)"
            continue
        out.values[key] = value
        out.provenance[key] = {"approved_by": reviewer, "approved_at": str(at).strip()}
    return out


# --------------------------------------------------------------------------- catalog / bảng giá


def resolve_side_file(env_name: str, default_name: str, subdir: str, repo_root: Optional[Path] = None) -> Path:
    env = os.environ.get(env_name, "").strip()
    if env:
        return Path(env).expanduser()
    root = repo_root if repo_root is not None else _find_repo_root()
    return Path(root) / "config" / subdir / default_name if subdir else Path(root) / "config" / default_name


_SAFE_ERROR_CODE_RE = re.compile(r"\A[A-Z][A-Z0-9_]{0,63}\Z")
_SAFE_FIELD_PATH_RE = re.compile(r"\A\$[A-Za-z0-9_.\[\]?]{0,127}\Z")


def _format_catalog_report_reason(prefix: str, report: Dict[str, Any]) -> str:
    """Format catalog validation failures using only error codes and field paths (zero raw value echo)."""
    raw_errors = report.get("errors") if isinstance(report, dict) else None
    tokens: List[str] = []
    has_placeholder = bool(isinstance(report, dict) and report.get("is_placeholder"))
    if isinstance(raw_errors, list):
        for err in raw_errors:
            if not isinstance(err, dict):
                continue
            code = err.get("code")
            fpath = err.get("field_path")
            safe_code = code if isinstance(code, str) and _SAFE_ERROR_CODE_RE.fullmatch(code) else "CATALOG_ERROR"
            if safe_code == "PLACEHOLDER_NOT_ALLOWED":
                has_placeholder = True
            if isinstance(fpath, str) and _SAFE_FIELD_PATH_RE.fullmatch(fpath):
                token = f"{safe_code}@{fpath}"
            else:
                token = safe_code
            if token not in tokens:
                tokens.append(token)
            if len(tokens) >= 6:
                break
    suffix = " (" + ", ".join(tokens) + ")" if tokens else ""
    if has_placeholder:
        return f"{prefix}: phát hiện dấu hiệu SYNTHETIC/placeholder{suffix}"
    return f"{prefix}{suffix}"


def _safe_catalog_setup_error_vi(exc: BaseException) -> str:
    """Map catalog/registry setup errors to fixed Vietnamese messages (zero raw path/value echo)."""
    msg = str(exc).casefold()
    if "symlink" in msg or "junction" in msg or "liên kết tượng trưng" in msg:
        return "catalog implant thật không được dùng liên kết tượng trưng (symlink/junction)"
    if "sha-256" in msg:
        return "SHA-256 của tệp catalog không khớp sổ đăng ký catalog cục bộ"
    if "template" in msg and "synthetic" not in msg and "placeholder" not in msg:
        return "catalog implant thật là mẫu TEMPLATE, không dùng cho ca thật"
    if "synthetic" in msg or "placeholder" in msg:
        return "catalog implant là SYNTHETIC/placeholder, không dùng cho ca thật"
    if "phi" in msg or "f06" in msg:
        return "catalog implant thật chứa dữ liệu nghi là PHI hoặc mật độ xương định lượng (F06); giá trị đã bị chặn"
    if "kit_ref" in msg:
        return "kit_ref không hợp lệ hoặc chưa được đăng ký trong sổ đăng ký catalog cục bộ"
    return f"catalog implant thật không hợp lệ ({type(exc).__name__})"


def _resolve_registry_entry_path(
    reg_path: Path,
    kit_ref: Optional[str],
) -> Tuple[Optional[Path], str, Optional[str], str]:
    from ivn import real_setup

    reg = real_setup._parse_registry_file(reg_path)
    if reg.count == 0:
        return None, "", None, "sổ đăng ký catalog rỗng; chưa đăng ký bộ kit hãng nào"
    if kit_ref is not None:
        clean_ref = real_setup._validate_registry_kit_ref(kit_ref, label="kit_ref")
        entry = reg.get(clean_ref)
        return entry.path, "registry", entry.sha256, ""
    if reg.active_kit_ref is not None:
        entry = reg.get(reg.active_kit_ref)
        return entry.path, "registry", entry.sha256, ""
    if reg.count == 1:
        entry = reg.entries[0]
        return entry.path, "registry", entry.sha256, ""
    return None, "", None, "nhiều catalog đã đăng ký — cần chọn rõ active_kit_ref"


def _resolve_single_catalog_path(
    single_path: Path,
    kit_ref: Optional[str],
) -> Tuple[Optional[Path], str, Optional[str], str]:
    from ivn import real_setup

    real_setup._reject_symlink_or_junction(single_path, label="tệp catalog cục bộ")
    if not single_path.is_file():
        return None, "", None, "không có file config/catalogs/real_catalog.local.json"
    if kit_ref is not None:
        clean_ref = real_setup._validate_registry_kit_ref(kit_ref, label="kit_ref")
        raw_bytes = real_setup._read_regular_file_bytes_no_symlink(
            single_path, label="tệp catalog cục bộ"
        )
        doc = real_setup._parse_strict_json_bytes(raw_bytes)
        dk = doc.get("drill_kit")
        if not isinstance(dk, dict) or type(dk.get("kit_ref")) is not str or dk.get("kit_ref") != clean_ref:
            return None, "", None, "kit_ref không khớp catalog cục bộ đang cấu hình"
    return single_path, "single_file", None, ""


def _resolve_active_catalog_entry(
    repo_root: Optional[Path] = None,
    *,
    kit_ref: Optional[str] = None,
) -> Tuple[Optional[Path], str, Optional[str], str]:
    """Internal helper returning ``(path, source_kind, expected_sha256, error)``."""
    if kit_ref is not None and type(kit_ref) is not str:
        return None, "", None, "kit_ref không hợp lệ"
    try:
        from ivn import real_setup

        env_dir = os.environ.get(ENV_CATALOG_DIR, "").strip()
        env_file = os.environ.get(ENV_CATALOG_FILE, "").strip()
        if env_dir:
            reg_path = Path(env_dir).expanduser() / DEFAULT_REGISTRY_NAME
            real_setup._reject_symlink_or_junction(reg_path, label="sổ đăng ký catalog")
            if reg_path.exists():
                return _resolve_registry_entry_path(reg_path, kit_ref)
            if env_file:
                return _resolve_single_catalog_path(Path(env_file).expanduser(), kit_ref)
            return None, "", None, "chưa có sổ đăng ký catalog cục bộ trong IVN_REAL_CATALOG_DIR"

        if env_file:
            return _resolve_single_catalog_path(Path(env_file).expanduser(), kit_ref)

        root = Path(repo_root) if repo_root is not None else _find_repo_root()
        default_reg = root / "config" / "catalogs" / "local" / DEFAULT_REGISTRY_NAME
        real_setup._reject_symlink_or_junction(default_reg, label="sổ đăng ký catalog")
        if default_reg.exists():
            return _resolve_registry_entry_path(default_reg, kit_ref)

        default_single = root / "config" / "catalogs" / DEFAULT_CATALOG_NAME
        return _resolve_single_catalog_path(default_single, kit_ref)
    except Exception as exc:  # noqa: BLE001 - fail closed with zero echo
        return None, "", None, _safe_catalog_setup_error_vi(exc)


def resolve_active_catalog_path(
    repo_root: Optional[Path] = None,
    *,
    kit_ref: Optional[str] = None,
) -> Tuple[Optional[Path], str, str]:
    """Resolve the active real catalog JSON path across multi-vendor registry and single file.

    Priority (matching ``ivn.real_setup.load_catalog_registry``):
    1. ``IVN_REAL_CATALOG_DIR`` -> ``<dir>/catalog_registry.local.json`` when present
       (fail closed on symlink/invalid/empty/ambiguous registry; zero fallback to single file).
    2. ``IVN_REAL_CATALOG_FILE`` when no registry file exists under ``IVN_REAL_CATALOG_DIR``
       (or when ``IVN_REAL_CATALOG_DIR`` is unset).
    3. Default ``config/catalogs/local/catalog_registry.local.json`` if present, else
       default ``config/catalogs/real_catalog.local.json``.

    Returns ``(path, source_kind, error)`` with ``source_kind`` in ``("registry", "single_file", "")``.
    Zero synthetic fallback; zero raw path/PHI echo in errors.
    """
    path, source_kind, _expected_sha256, err = _resolve_active_catalog_entry(
        repo_root=repo_root,
        kit_ref=kit_ref,
    )
    return path, source_kind, err


def real_catalog_status(
    repo_root: Optional[Path] = None,
    *,
    require_guide_ready: bool = False,
    kit_ref: Optional[str] = None,
) -> Tuple[Tuple[Any, ...], str]:
    """Hai cổng kiểm tra catalog thật (zero echo, hợp nhất registry & single-file).

    - Cổng lập kế hoạch (``require_guide_ready=False``): chạy tập con kiểm tra
      PHI/F06/placeholder/units/implant-geometry và yêu cầu PASS.
    - Cổng xuất máng/khoan (``require_guide_ready=True``): yêu cầu
      ``status == 'READY_FOR_L6'`` kèm ``strict_provenance=True``.
    """
    if type(require_guide_ready) is not bool:
        return (), "tham số require_guide_ready không hợp lệ"
    path, _source_kind, expected_sha256, path_err = _resolve_active_catalog_entry(
        repo_root=repo_root,
        kit_ref=kit_ref,
    )
    if path_err or path is None:
        return (), path_err or "không có file config/catalogs/real_catalog.local.json"
    try:
        if path.is_symlink():
            return (), "catalog implant thật không được dùng liên kết tượng trưng (symlink)"
    except OSError as exc:
        return (), f"catalog implant thật không hợp lệ ({type(exc).__name__})"
    if not path.is_file():
        return (), "không có file config/catalogs/real_catalog.local.json"
    try:
        from ivn import real_setup
        from ivn.catalog import (
            load_catalog,
            load_catalog_metadata,
            validate_catalog_planning_subset,
            validate_commercial_catalog_bundle,
        )

        raw_bytes_before = real_setup._read_regular_file_bytes_no_symlink(
            path, label="tệp catalog cục bộ"
        )
        if (
            expected_sha256 is not None
            and hashlib.sha256(raw_bytes_before).hexdigest() != expected_sha256
        ):
            return (), "SHA-256 của tệp catalog không khớp sổ đăng ký catalog cục bộ"

        if require_guide_ready:
            report = validate_commercial_catalog_bundle(path, strict_provenance=True)
            if not (
                report.get("valid") is True
                and report.get("status") == "READY_FOR_L6"
                and report.get("clinic_unlock_allowed") is True
            ):
                return (), _format_catalog_report_reason(
                    "catalog implant thật chưa đạt cổng xuất máng/khoan READY_FOR_L6",
                    report,
                )
        else:
            report = validate_catalog_planning_subset(path)
            if report.get("valid") is not True:
                return (), _format_catalog_report_reason(
                    "catalog implant thật không đạt kiểm tra lập kế hoạch",
                    report,
                )
        meta = load_catalog_metadata(path)
        if (
            str(meta.get("catalog_kind", "")).strip().upper().startswith("SYNTHETIC")
            or meta.get("not_real_clinical_products")
            or meta.get("is_template")
        ):
            return (), "catalog implant là SYNTHETIC, không dùng cho ca thật"
        items = tuple(load_catalog(path))
        raw_bytes_after = real_setup._read_regular_file_bytes_no_symlink(
            path, label="tệp catalog cục bộ"
        )
        if raw_bytes_before != raw_bytes_after:
            return (), "tệp catalog thật đã thay đổi trong lúc kiểm tra"
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ == "SetupError":
            return (), _safe_catalog_setup_error_vi(exc)
        return (), f"catalog implant thật không hợp lệ ({type(exc).__name__})"
    return (items, "") if items else ((), "catalog implant thật rỗng")


def real_catalog_guide_export_status(
    repo_root: Optional[Path] = None,
    *,
    kit_ref: Optional[str] = None,
) -> Tuple[Tuple[Any, ...], str]:
    """Cổng xuất máng/khoan: yêu cầu ``READY_FOR_L6`` và ``strict_provenance=True``."""
    return real_catalog_status(repo_root=repo_root, require_guide_ready=True, kit_ref=kit_ref)


def price_list_status(today: Optional[str] = None, repo_root: Optional[Path] = None) -> Tuple[Optional[dict], str]:
    """(bảng giá đã kiểm hiệu lực, lý do thiếu)."""
    path = resolve_side_file(ENV_PRICE_FILE, DEFAULT_PRICE_NAME, "", repo_root)
    try:
        if path.is_symlink():
            return None, "bảng giá không được dùng liên kết tượng trưng (symlink)"
    except OSError as exc:
        return None, f"bảng giá không hợp lệ hoặc hết hạn ({type(exc).__name__})"
    if not path.is_file():
        return None, "không có file config/real_price_list.local.json"
    try:
        from ivn.cost import load_price_catalog

        raw = _strict_json_loads(path.read_text(encoding="utf-8-sig"))
        day = today or datetime.now().date().isoformat()
        return load_price_catalog(raw, day), ""
    except Exception as exc:  # noqa: BLE001
        return None, f"bảng giá không hợp lệ hoặc hết hạn ({type(exc).__name__})"


# --------------------------------------------------------------------------- khóa theo dữ liệu


@dataclass
class RealFacts:
    """Những gì phiên đã có (do ShellSession điền): mốc đã đặt, bước đã duyệt, catalog/bảng giá."""

    pathway: str = "mandible"
    approved_steps: FrozenSet[int] = frozenset()
    canal_points: int = 0
    sinus_seed: bool = False
    crest_point: bool = False
    implant_seed: bool = False
    catalog_missing: str = "chưa nạp"
    price_missing: str = "chưa nạp"

    def __post_init__(self) -> None:
        _require_pathway(self.pathway)
        if type(self.canal_points) is not int or self.canal_points < 0:
            raise ValueError("canal_points phải là số nguyên >= 0 (không nhận bool)")
        if type(self.approved_steps) not in (set, frozenset):
            raise ValueError("approved_steps phải có kiểu set hoặc frozenset")
        if any(type(s) is not int or s not in VALID_STEPS for s in self.approved_steps):
            raise ValueError("approved_steps chỉ chấp nhận số nguyên 1..9 (không nhận bool)")
        if type(self.approved_steps) is set:
            self.approved_steps = frozenset(self.approved_steps)
        if (
            type(self.sinus_seed) is not bool
            or type(self.crest_point) is not bool
            or type(self.implant_seed) is not bool
        ):
            raise ValueError("sinus_seed, crest_point và implant_seed phải có kiểu bool")
        if type(self.catalog_missing) is not str or type(self.price_missing) is not str:
            raise ValueError("catalog_missing và price_missing phải có kiểu str")


def keys_for_step(step_idx: int, pathway: str) -> Tuple[str, ...]:
    step = _require_step_idx(step_idx)
    pw = _require_pathway(pathway)
    keys = list(STEP_KEYS.get(step, ()))
    if pw == "mandible":
        keys += list(_MANDIBLE_ONLY.get(step, ()))
    else:
        keys += list(_MAXILLA_ONLY.get(step, ()))
    return tuple(keys)


def missing_for_step(step_idx: int, approved: ApprovedValues, facts: RealFacts) -> List[str]:
    """Danh sách (tiếng Việt) thứ còn thiếu để mở Bước ``step_idx`` (4..9); rỗng = mở."""
    step = _require_step_idx(step_idx)
    if type(approved) is not ApprovedValues:
        raise ValueError("approved phải là ApprovedValues hợp lệ")
    if type(facts) is not RealFacts:
        raise ValueError("facts phải là RealFacts hợp lệ")
    facts.__post_init__()
    pw = _require_pathway(facts.pathway)
    if step not in STEP_KEYS:
        return []
    miss: List[str] = []
    if approved.error and not approved.values:
        miss.append(f"File giá trị đã duyệt: {approved.error}")
    miss += approved.missing(keys_for_step(step, pw))
    prev = {5: (4,), 6: (4,), 7: (5, 6), 8: (7,), 9: (8,)}.get(step, ())
    for p in prev:
        if p not in facts.approved_steps:
            what = "đăng ký IOS-CBCT" if p == 4 else STEP_TITLES_VI[p].lower()
            miss.append(f"Bước {p} ({what}) chưa được bác sĩ duyệt")
    if step == 7:
        if pw == "mandible":
            if facts.canal_points < 2:
                miss.append("Mốc L1: ống thần kinh hàm dưới chưa đặt (cần >= 2 điểm có thứ tự, Bước 3)")
        else:
            if not facts.sinus_seed:
                miss.append("Mốc L2: hạt giống xoang chưa đặt (Bước 3)")
            if not facts.crest_point:
                miss.append("Mốc L3: điểm mào xương (đo RBH) chưa đặt (Bước 3)")
        if not facts.implant_seed:
            miss.append("Mốc L8: nền (platform) và trục implant chưa đặt (Bước 5, ô 'Đặt vị trí implant (ca thật)')")
        if facts.catalog_missing:
            miss.append("Thiếu catalog implant thật: " + facts.catalog_missing)
    if step == 9 and facts.price_missing:
        miss.append("Thiếu bảng giá còn hạn: " + facts.price_missing)
    return miss


def lock_text_vi(step_idx: int, missing: List[str]) -> str:
    return f"Bước {step_idx} ({STEP_TITLES_VI.get(step_idx, '')}) còn thiếu: " + "; ".join(missing)


def inside_step_todo_vi(step_idx: int, approved: ApprovedValues) -> List[str]:
    """Việc bác sĩ làm TRONG bước (mốc đặt trong chính bước đó): chỉ để hiển thị, không khóa mở bước."""
    if step_idx == 4:
        n = approved.get("registration.min_landmark_pairs")
        k = f"{int(n)}" if n is not None else "N"
        return [f"Trong Bước 4: đặt >= {k} cặp mốc khớp IOS/CBCT (L4/L5), >= 1 cặp mốc kiểm định (L6), số răng tham chiếu (L7), "
                "chạy khớp và đạt QC TRE/RMS/ổn định rồi mới duyệt."]
    if step_idx == 5:
        return ["Trong Bước 5: đặt nền & trục implant (L8) ở ô 'Đặt vị trí implant (ca thật)'; ký form chất lượng xương định tính."]
    if step_idx == 6:
        return ["Trong Bước 6: đặt mốc margin (L9), trục trụ mài (L10), chọn mesh trụ/mão/Ti-base (L11)."]
    return []


def constraints_from_approved(approved: ApprovedValues, pathway: str) -> Tuple[Any, ...]:
    """Ràng buộc quyết định CHỈ từ giá trị đã duyệt (thiếu thì không có ràng buộc đó -> verdict UNKNOWN)."""
    from ivn.decision.model import Constraint

    pw = _require_pathway(pathway)
    spec = [
        ("safety.min_implant_nerve_distance_mm", "C-NERVE-EFF", "clearance_canal_effective_mm", pw == "mandible"),
        ("safety.min_adjacent_tooth_distance_mm", "C-ROOT-EFF", "clearance_root_effective_mm", True),
        ("decision.min_bone_wall_effective_mm", "C-WALL-EFF", "min_bone_wall_effective_mm", True),
        ("decision.bone_containment_ratio_min", "C-CONTAINMENT", "bone_containment_ratio", pw == "maxilla"),
    ]
    out = []
    for key, cid, metric, applies in spec:
        v = approved.get(key)
        if applies and v is not None:
            by = approved.provenance[key]["approved_by"]
            out.append(Constraint(id=cid, metric=metric, op=">=", value=v,
                                  source=f"{label_of(key)} duyệt bởi {by} lúc {approved.provenance[key]['approved_at']}"))
    return tuple(out)


__all__ = [
    "ApprovedValues", "DEFAULT_REGISTRY_NAME", "ENV_CATALOG_DIR", "ENV_CATALOG_FILE", "ENV_PRICE_FILE",
    "ENV_UNLOCK_FILE", "KNOWN_KEYS", "PROVENANCE_LABEL_VI",
    "RealFacts", "STEP_KEYS", "TID_BY_KEY", "VALID_PATHWAYS", "VALID_STEPS", "constraints_from_approved",
    "inside_step_todo_vi", "keys_for_step", "label_of", "load_approved_values", "lock_text_vi", "missing_for_step",
    "price_list_status", "real_catalog_guide_export_status", "real_catalog_status",
    "resolve_active_catalog_path", "resolve_unlock_path",
]
