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
_SEP_NORM_MAP = str.maketrans({
    "=": ".",
    "\uff1d": ".",
    "\u00b7": ".",
    "\u2022": ".",
    "\u22c5": ".",
    "\u2219": ".",
    "\u2027": ".",
    "\u30fb": ".",
    "\uff65": ".",
})
_EXTRA_PHI_F06_FOLDED_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9])(?:do|muc|thang)[\s_.\-=:/]*xam(?![A-Za-z])"
    r"|(?:gia[\s_.\-=:/]*tri|chi[\s_.\-=:/]*so|he[\s_.\-=:/]*so)[\s_.\-=:/]*xam"
    r"|requested[\s_.\-=:/]*procedure[\s_.\-=:/]*id"
    r"|admission[\s_.\-=:/]*id"
    r"|scheduled[\s_.\-=:/]*procedure[\s_.\-=:/]*step[\s_.\-=:/]*id"
    r"|performed[\s_.\-=:/]*procedure[\s_.\-=:/]*step[\s_.\-=:/]*id"
    r"|service[\s_.\-=:/]*episode[\s_.\-=:/]*id"
    r"|(?:placer|filler)[\s_.\-=:/]*order[\s_.\-=:/]*number"
    r"|sop[\s_.\-=:/]*instance[\s_.\-=:/]*uid"
    r"|(?<![A-Za-z])(?:h\s*[:=~|+]{1,2}\s*u\.?|g\s*[:=~|+]{1,2}\s*v|d\s*[:=~|+]{1,2}\s*[1-5])(?![A-Za-z])"
    r"|(?<![A-Za-z])[0-9]+(?:\.[0-9]+)?[\s_.\-]*h\s*[:=~|+]{1,2}\s*u\.?(?![A-Za-z])"
    r")",
    re.IGNORECASE,
)
_EXTRA_PHI_F06_STRIPPED_RE = re.compile(
    r"(?:"
    r"doxam|giatrixam|chisoxam|mucxam|thangxam|hesoxam"
    r"|requestedprocedureid|admissionid|scheduledprocedurestepid"
    r"|performedprocedurestepid|serviceepisodeid|placerordernumber"
    r"|fillerordernumber|sopinstanceuid"
    r")"
)
_ALNUM_STRIP_RE = re.compile(r"[^a-z0-9]+")

ENV_UNLOCK_FILE = "IVN_REAL_UNLOCK_FILE"
ENV_CATALOG_FILE = "IVN_REAL_CATALOG_FILE"
ENV_PRICE_FILE = "IVN_REAL_PRICE_FILE"
DEFAULT_UNLOCK_NAME = "real_case_unlock.local.json"
DEFAULT_CATALOG_NAME = "real_catalog.local.json"
DEFAULT_PRICE_NAME = "real_price_list.local.json"
ACCEPTED_PRESET_SOURCES = ("TEMPLATE_NOT_FOR_LOADING", "REAL_CASE_UNLOCK_APPROVED")  # bản sao mẫu đã điền / đặt tên mới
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
    """Reject control characters, IPA/Phonetic/Latin-Ext-D/E spoofs, small capitals, and modifier/non-cased letters."""
    for ch in text:
        cp = ord(ch)
        if cp < 32 or cp == 127:
            return True
        if 0x0250 <= cp <= 0x02FF or 0x1D00 <= cp <= 0x1DBF or 0xA720 <= cp <= 0xA7FF or 0xAB30 <= cp <= 0xAB6F:
            return True
        cat = unicodedata.category(ch)
        if cat in ("Lm", "Lo"):
            return True
        if cp > 127:
            uname = unicodedata.name(ch, "")
            if "SMALL CAPITAL" in uname or "MODIFIER LETTER" in uname:
                return True
    return False


def _has_extra_phi_f06(text: str) -> bool:
    """Detect Vietnamese gray-value claims, equals/colon F06 separators, and extra DICOM PS3.15 IDs."""
    nfd = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    folded = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    folded = folded.replace("\u0111", "d").replace("\u0110", "D")
    if _EXTRA_PHI_F06_FOLDED_RE.search(folded) is not None:
        return True
    stripped = _ALNUM_STRIP_RE.sub("", folded.lower())
    return _EXTRA_PHI_F06_STRIPPED_RE.search(stripped) is not None


def _is_safe_technical_token(value: Any) -> bool:
    """Allow echoing only short ASCII non-PHI/non-F06/non-path technical IDs (e.g. reviewer code)."""
    if type(value) is not str or _SAFE_TECH_ID_RE.fullmatch(value) is None:
        return False
    if _has_spoof_unicode(value) or _has_extra_phi_f06(value):
        return False
    probe = value.translate(_SEP_NORM_MAP)
    if _has_extra_phi_f06(probe):
        return False
    try:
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


def load_approved_values(
    path: Optional[Path] = None, *, reviewers_path: Optional[Path] = None, repo_root: Optional[Path] = None,
) -> ApprovedValues:
    """Nạp file giá trị đã duyệt. File thiếu/hỏng/mẫu -> bộ rỗng kèm ``error`` (khóa nguyên vẹn, không ngoại lệ)."""
    target = resolve_unlock_path(path, repo_root)
    out = ApprovedValues(source_path=target)
    if "TEMPLATE" in target.name.upper():
        out.error = "Từ chối nạp file mẫu (_TEMPLATE): chỉ nạp bản sao đã điền, đặt tên real_case_unlock.local.json"
        return out
    if not target.is_file():
        if _is_safe_technical_token(target.name):
            out.error = f"Chưa có file giá trị đã duyệt: {target.name}"
        else:
            out.error = "Chưa có file giá trị đã duyệt"
        return out
    try:
        raw = target.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
    except (OSError, ValueError) as exc:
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


def real_catalog_status(repo_root: Optional[Path] = None) -> Tuple[Tuple[Any, ...], str]:
    """(mục catalog, lý do thiếu). Catalog thật do phòng khám cung cấp; catalog SYNTHETIC không bao giờ được dùng."""
    path = resolve_side_file(ENV_CATALOG_FILE, DEFAULT_CATALOG_NAME, "catalogs", repo_root)
    if not path.is_file():
        return (), "không có file config/catalogs/real_catalog.local.json"
    try:
        from ivn.catalog import load_catalog, load_catalog_metadata

        meta = load_catalog_metadata(path)
        if str(meta.get("catalog_kind", "")).upper().startswith("SYNTHETIC") or meta.get("not_real_clinical_products"):
            return (), "catalog implant là SYNTHETIC, không dùng cho ca thật"
        items = tuple(load_catalog(path))
    except Exception as exc:  # noqa: BLE001
        return (), f"catalog implant thật không hợp lệ ({type(exc).__name__})"
    return (items, "") if items else ((), "catalog implant thật rỗng")


def price_list_status(today: Optional[str] = None, repo_root: Optional[Path] = None) -> Tuple[Optional[dict], str]:
    """(bảng giá đã kiểm hiệu lực, lý do thiếu)."""
    path = resolve_side_file(ENV_PRICE_FILE, DEFAULT_PRICE_NAME, "", repo_root)
    if not path.is_file():
        return None, "không có file config/real_price_list.local.json"
    try:
        from ivn.cost import load_price_catalog

        raw = json.loads(path.read_text(encoding="utf-8-sig"))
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
        if any(type(s) is not int or s not in VALID_STEPS for s in self.approved_steps):
            raise ValueError("approved_steps chỉ chấp nhận số nguyên 1..9 (không nhận bool)")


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
    if not isinstance(facts, RealFacts):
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
    "ApprovedValues", "ENV_CATALOG_FILE", "ENV_PRICE_FILE", "ENV_UNLOCK_FILE", "KNOWN_KEYS", "PROVENANCE_LABEL_VI",
    "RealFacts", "STEP_KEYS", "TID_BY_KEY", "VALID_PATHWAYS", "VALID_STEPS", "constraints_from_approved",
    "inside_step_todo_vi", "keys_for_step", "label_of", "load_approved_values", "lock_text_vi", "missing_for_step",
    "price_list_status", "real_catalog_status", "resolve_unlock_path",
]
