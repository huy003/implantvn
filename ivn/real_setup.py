"""Validate and install clinic-supplied research settings. Never infer approvals."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
import tempfile
import unicodedata
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .atomic_io import atomic_replace_with_retry
from .phi_f06_guard import PhiF06GuardError, validate_clean_identifier
from .catalog import (
    COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
    COMMERCIAL_UNVERIFIED_LABEL,
    REQUIRED_ITEM_FIELDS,
    CatalogError,
    CatalogItem,
    HandpiecePreset,
    _validate_commercial_dicts,
    generate_commercial_catalog_template,
    review_catalog,
    scan_catalog_phi,
    scan_placeholder_markers,
    validate_commercial_catalog_bundle,
)
from .decision.model import _validate_reviewer
from .guide import DrillKitSpec, GuideError

__all__ = [
    "APPROVED_SOURCE",
    "CONFIG",
    "Check",
    "SetupError",
    "TEMPLATE",
    "WARNING",
    "catalog_path",
    "check_pair",
    "generate_commercial_catalog_template",
    "install",
    "read_json",
    "save_catalog",
    "save_unlock",
    "unlock_checks",
    "unlock_path",
    "validate_catalog",
    "validate_commercial_catalog_bundle",
    "validate_unlock",
    "write_templates",
]

CONFIG = Path(__file__).resolve().parents[1] / "config"
TEMPLATE = CONFIG / "presets" / "real_case_unlock_TEMPLATE.json"
APPROVED_SOURCE = "REAL_CASE_UNLOCK_APPROVED"
WARNING = "NGHIÊN CỨU — BÁC SĨ TỰ CHỊU TRÁCH NHIỆM PHÊ DUYỆT"


class SetupError(ValueError):
    """Invalid input or a destination that cannot be used by the real loader."""


def catalog_path() -> Path:
    override = os.environ.get("IVN_REAL_CATALOG_FILE", "").strip()
    return Path(override).expanduser() if override else CONFIG / "catalogs" / "real_catalog.local.json"


def unlock_path() -> Path:
    override = os.environ.get("IVN_REAL_UNLOCK_FILE", "").strip()
    return Path(override).expanduser() if override else CONFIG / "real_case_unlock.local.json"


def _unique(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise SetupError("Trùng khóa JSON trong tệp cấu hình")
        result[key] = value
    return result


def _finite_float(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise SetupError("JSON chứa số không hữu hạn")
    return number


def read_json(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique,
                          parse_constant=_finite_float, parse_float=_finite_float)
    except (ValueError, RecursionError) as exc:
        raise SetupError(f"JSON UTF-8 không hợp lệ ({exc})") from exc
    if not isinstance(data, dict):
        raise SetupError("Cần một đối tượng JSON")
    return data


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _finite(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _check_labels(value: Any, field: str = "catalog") -> None:
    if isinstance(value, str) and "synthetic" in value.casefold():
        raise SetupError(f"{field} mang nhãn SYNTHETIC")
    if isinstance(value, dict):
        if value.get("not_real_clinical_products", False) is not False:
            raise SetupError("Không nhận catalog SYNTHETIC hoặc sản phẩm thử")
        if value.get("is_template", False) is not False:
            raise SetupError("Không nhận catalog mẫu TEMPLATE chưa điền thông số thương mại")
        for name, child in value.items():
            _check_labels(child, name)
    elif isinstance(value, list):
        for child in value:
            _check_labels(child, field)


def _check_clinic_catalog_guards(data: dict) -> None:
    """Block synthetic/template placeholders and PHI before clinic unlock (zero PHI echo)."""
    _check_labels(data)
    phi_findings = scan_catalog_phi(data, target="catalog")
    if phi_findings:
        codes = ", ".join(sorted({item["code"] for item in phi_findings}))
        raise SetupError(f"Catalog chứa dữ liệu nghi là PHI ({codes}); giá trị đã bị chặn")
    placeholder_findings = scan_placeholder_markers(data, target="catalog")
    if placeholder_findings:
        raise SetupError(
            "Catalog vẫn còn nhãn mẫu TEMPLATE_PLACEHOLDER_NOT_CLINICAL / UNVERIFIED_EXAMPLE; "
            "từ chối mở khóa phòng khám"
        )


_DRILL_KIT_SPEC_KEYS = (
    "kit_ref",
    "compatible_implant_refs",
    "drill_tip_length_mm",
    "available_drill_lengths_mm",
    "handpiece",
)
_DRILL_KIT_EXTRA_ALLOWED_KEYS = frozenset({
    "drill_protocol",
    "drill_stop",
    "units",
    "catalog_version",
    "template_status",
    "verification_status",
    "not_real_clinical_products",
    "is_template",
})


def _check_kit(data: dict, refs: set) -> None:
    kit = data.get("drill_kit")
    if not isinstance(kit, dict) or not isinstance(kit.get("handpiece"), dict):
        raise SetupError("Thiếu drill_kit hoặc tay khoan handpiece")
    unknown = [
        k for k in kit
        if k not in _DRILL_KIT_SPEC_KEYS and k not in _DRILL_KIT_EXTRA_ALLOWED_KEYS and not str(k).startswith("_")
    ]
    if unknown:
        raise SetupError("drill_kit chứa trường không được hỗ trợ")
    if not _finite(kit.get("drill_tip_length_mm")) or kit["drill_tip_length_mm"] <= 0:
        raise SetupError("drill_kit.drill_tip_length_mm phải hữu hạn và > 0")
    lengths = kit.get("available_drill_lengths_mm")
    if lengths is not None and not isinstance(lengths, list):
        raise SetupError("available_drill_lengths_mm phải là danh sách")
    try:
        hp = HandpiecePreset(**kit["handpiece"])
        spec_kwargs = {k: kit[k] for k in _DRILL_KIT_SPEC_KEYS if k in kit and k != "handpiece"}
        spec = DrillKitSpec(handpiece=hp, **spec_kwargs)
    except (TypeError, CatalogError, GuideError) as exc:
        raise SetupError(f"drill_kit không hợp lệ ({exc})") from exc
    compatible = spec.compatible_implant_refs
    if set(compatible) != refs or len(kit["compatible_implant_refs"]) != len(compatible):
        raise SetupError("compatible_implant_refs phải khớp từng ref implant của kit, không trùng")
    if "drill_protocol" in kit or "drill_stop" in kit:
        report = _validate_commercial_dicts(data, None, bundle_mode="combined", catalog_provided=True, kit_provided=False)
        if not report["valid"]:
            codes = ", ".join(report["summary"]["error_codes"])
            raise SetupError(f"drill_kit / drill_protocol thương mại không hợp lệ ({codes})")


def validate_catalog(data: dict) -> dict:
    """Check one versioned kit. Normalize component names for V2-03 without altering the input."""
    if not isinstance(data, dict):
        raise SetupError("Catalog phải là đối tượng JSON")
    _check_clinic_catalog_guards(data)
    for key in ("manufacturer", "system", "source_note", "catalog_version"):
        if not _text(data.get(key)):
            raise SetupError(f"Thiếu hoặc sai {key}")
    if data.get("units") != "mm":
        raise SetupError("Cần units = mm")
    items = data.get("items")
    if not isinstance(items, list) or not items:
        raise SetupError("Thiếu danh sách items")
    refs = set()
    for index, row in enumerate(items):
        if not isinstance(row, dict) or row.get("manufacturer") != data["manufacturer"]:
            raise SetupError(f"items[{index}].manufacturer không khớp nguồn hãng")
        if row.get("system", data["system"]) != data["system"]:
            raise SetupError(f"items[{index}].system không khớp")
        try:
            CatalogItem(**{k: row.get(k) for k in REQUIRED_ITEM_FIELDS},
                        apex_diameter_mm=row.get("apex_diameter_mm"))
        except CatalogError as exc:
            raise SetupError(f"items[{index}] {exc}") from exc
        refs.add(row["ref"])

    aliases = {"drill_sleeve": "sleeve", "model_pin": "pin"}
    components = data.get("components")
    if not isinstance(components, list):
        raise SetupError("Thiếu components với ống dẫn khoan (sleeve)")
    parts = []
    for index, row in enumerate(components):
        if not isinstance(row, dict) or not _text(row.get("component")):
            raise SetupError(f"Thiếu components[{index}].component")
        kind = aliases.get(row["component"], row["component"])
        if kind == "implant":
            raise SetupError("Implant phải khai báo trong items")
        parts.append(dict(row, component=kind))
    catalog = dict(data, components=parts)
    # Reuse V2-03 field and geometry checks. This is a schema projection only,
    # never evidence of a match with an actual patient plan.
    entries = [dict(row, catalog_ref=row["ref"], component="implant") for row in items]
    entries.extend(dict(row, catalog_ref=row.get("ref")) for row in parts)
    snapshot = dict(schema_version=11, catalog_version=data["catalog_version"],
                    units="mm", components=entries)
    try:
        review = review_catalog(snapshot, catalog)
        review.require_match()
    except CatalogError as exc:
        raise SetupError(str(exc)) from exc
    if not review.sleeves:
        raise SetupError("Thiếu ống dẫn khoan (sleeve)")
    _check_kit(data, refs)
    return catalog


_ISO_DATE_ONLY_RE = re.compile(r"\A(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})\Z")
_ISO_AWARE_DT_RE = re.compile(
    r"\A(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})[T ]"
    r"(?P<h>[0-9]{2}):(?P<mi>[0-9]{2})(?::(?P<s>[0-9]{2})(?:\.(?P<frac>[0-9]{1,9}))?)?"
    r"(?P<tz>Z|[+-][0-9]{2}:[0-9]{2})\Z"
)
_SETUP_CLINICIAN_TITLE_RE = re.compile(
    r"\A(?:BS(?:CKI{1,2})?\.?|TS\.?|PGS\.?|GS\.?|ThS\.?|Dr\.?)\s+\S",
    re.IGNORECASE,
)
_SETUP_SUPP_F06_HU_GV_RE = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s*[hg][\W_]*[uv]\.?(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])[hg][\s_./\u00b7\u2022*:|~+-]+[uv]\.?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_SETUP_SUPP_F06_D_CLASS_RE = re.compile(
    r"(?<![A-Za-z0-9])d[\s_./\u00b7\u2022*:|~+-]*[1-5](?![A-Za-z0-9])",
    re.IGNORECASE,
)
_SETUP_SUPP_F06_VN_GREY_RE = re.compile(
    r"(?<![a-z0-9])(?:do|gia[\s_.-]*tri|muc|chi[\s_.-]*so)[\s_.-]*xam(?![a-z])"
)
_SETUP_SUPP_DICOM_TAG_RE = re.compile(
    r"\(\s*00(?:08|10|12|16|20|32|38|40)\s*[,;.:/_-]\s*[0-9a-f]{4}\s*\)"
    r"|(?<![0-9a-f])00(?:08|10|12|16|20|32|38|40)\s*,\s*[0-9a-f]{4}(?![0-9a-f])"
    r"|(?<![0-9a-f])0010[\s_.:-]*[0-9a-f]{4}(?![0-9a-f])"
    r"|(?<![0-9a-f])(?:0008[\s_.:-]*(?:0018|002[0-3]|003[0-3]|0050|008[01]|009[0246]|1030|104[08]|1050|1060|1070|1080|1155)"
    r"|0020[\s_.:-]*(?:000[de]|0010)|0032[\s_.:-]*1032|0038[\s_.:-]*0010)(?![0-9a-f])",
    re.IGNORECASE,
)
_SETUP_SUPP_SPACED_PHI_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"d[\W_]+o[\W_]+b"
    r"|m[\W_]+r[\W_]+n"
    r"|c[\W_]+c[\W_]+c[\W_]+d"
    r"|c[\W_]+m[\W_]+n[\W_]+d"
    r"|s[\W_]+d[\W_]+t"
    r"|s[\W_]+s[\W_]+n"
    r"|b[\W_]+h[\W_]+y[\W_]+t"
    r")(?![a-z0-9])"
)
_SETUP_VN_SURNAMES_TC = (
    r"(?:Nguyen|Tran|Le|Pham|Hoang|Huynh|Phan|Vu|Vo|Dang|Bui|Do|Ho|Ngo|Duong|Ly|Truong|Dinh|Luu|Trinh|Mai)"
)
_SETUP_VN_MIDDLES_TC = (
    r"(?:Van|Thi|Minh|Hoang|Duc|Ngoc|Thanh|Quoc|Phu|Huu|Gia|Bao|Khanh|Anh|Tuan|Hai|Xuan|Thu|Thuy|Hong|Quang|Dinh|Bich|Phuong|Lan)"
)
_SETUP_VN_SURNAMES_SAFE_LOWER = r"(?:pham|hoang|huynh|bui|ngo)"
_SETUP_VN_SURNAMES_NO_DO_LOWER = (
    r"(?:nguyen|tran|le|pham|hoang|huynh|phan|vu|vo|dang|bui|ho|ngo|duong|ly|truong|dinh|luu|trinh|mai)"
)
_SETUP_VN_MIDDLES_SAFE_LOWER = r"(?:van|thi|minh|hoang|duc|ngoc|quoc|tuan|khanh|xuan|thuy|bich|quang)"
_SETUP_VN_MIDDLES_NO_THI_LOWER = r"(?:van|minh|hoang|duc|ngoc|quoc|tuan|khanh|xuan|thuy|bich|quang)"
_SETUP_VN_MIDDLES_NGUYEN_LOWER = (
    r"(?:van|thi|minh|hoang|duc|ngoc|thanh|quoc|phu|huu|bao|khanh|anh|tuan|hai|xuan|thu|thuy|hong|quang|dinh|bich|phuong|lan)"
)
_SETUP_SUPP_VN_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9])" + _SETUP_VN_SURNAMES_TC + r"[\s_.-]+" + _SETUP_VN_MIDDLES_TC + r"[\s_.-]+[A-Z][A-Za-z]{0,24}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])" + _SETUP_VN_SURNAMES_TC.upper() + r"[\s_.-]+" + _SETUP_VN_MIDDLES_TC.upper() + r"[\s_.-]+[A-Z]{1,24}(?![A-Za-z0-9])"
    r"|(?i:(?<![a-z0-9])" + _SETUP_VN_SURNAMES_TC + r"[_.-]+" + _SETUP_VN_MIDDLES_TC + r"[_.-]+[a-z]{1,24}(?![a-z0-9]))"
)
_SETUP_SUPP_VN_NAME_LOWER_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    + _SETUP_VN_SURNAMES_SAFE_LOWER + r"\s+" + _SETUP_VN_MIDDLES_TC.lower() + r"\s+[a-z]{1,24}"
    + r"|nguyen\s+" + _SETUP_VN_MIDDLES_NGUYEN_LOWER + r"\s+[a-z]{1,24}"
    + r"|" + _SETUP_VN_SURNAMES_NO_DO_LOWER + r"\s+" + _SETUP_VN_MIDDLES_SAFE_LOWER + r"\s+[a-z]{1,24}"
    + r"|do\s+" + _SETUP_VN_MIDDLES_NO_THI_LOWER + r"\s+[a-z]{1,24}"
    + r"|(?:mr|mrs|ms|miss)\.?\s+" + _SETUP_VN_SURNAMES_TC.lower()
    + r")(?![a-z0-9])"
)


def _parse_iso_approved_at(at: object) -> bool:
    """Validate ISO-8601 date (YYYY-MM-DD) or timezone-aware timestamp across Python 3.9–3.14.

    Rejects naive timestamps (missing Z / +/-HH:MM) and normalizes 1..9 fractional-second
    digits identically across Python 3.9 and 3.14 without relying on Python 3.11+ fromisoformat.
    """
    if type(at) is not str:
        return False
    m_date = _ISO_DATE_ONLY_RE.fullmatch(at)
    if m_date is not None:
        try:
            datetime(int(m_date.group("y")), int(m_date.group("mo")), int(m_date.group("d")))
        except ValueError:
            return False
        return True
    m_dt = _ISO_AWARE_DT_RE.fullmatch(at)
    if m_dt is None:
        return False
    tz_raw = m_dt.group("tz")
    if tz_raw == "Z":
        tz_info = timezone.utc
    else:
        sign = 1 if tz_raw[0] == "+" else -1
        tz_h = int(tz_raw[1:3])
        tz_m = int(tz_raw[4:6])
        if tz_h > 23 or tz_m > 59:
            return False
        tz_info = timezone(sign * timedelta(hours=tz_h, minutes=tz_m))
    sec = int(m_dt.group("s")) if m_dt.group("s") is not None else 0
    frac_raw = m_dt.group("frac") or ""
    micro = int((frac_raw + "000000")[:6]) if frac_raw else 0
    try:
        datetime(
            int(m_dt.group("y")),
            int(m_dt.group("mo")),
            int(m_dt.group("d")),
            int(m_dt.group("h")),
            int(m_dt.group("mi")),
            sec,
            micro,
            tzinfo=tz_info,
        )
    except ValueError:
        return False
    return True


def _fold_setup_ascii(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text)
    nfd = unicodedata.normalize("NFD", nfkc)
    out = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    return out.replace("\u0111", "d").replace("\u0110", "D")


def _setup_has_forbidden_non_ascii_letter(text: str) -> bool:
    for ch in text:
        if unicodedata.category(ch) == "Lm":
            return True
    folded = _fold_setup_ascii(text)
    for ch in folded:
        if ord(ch) > 127 and unicodedata.category(ch).startswith("L"):
            return True
    return False


def _check_clean_unlock_text(text: object, *, is_key: bool, allow_clinician: bool = False) -> None:
    if type(text) is not str:
        raise SetupError("Cấu hình mở khóa chứa chuỗi không hợp lệ")
    if is_key:
        if not text or not text.strip() or text != text.strip():
            raise SetupError("Cấu hình mở khóa chứa khóa rỗng hoặc có khoảng trắng thừa")
        probe = text
    else:
        for ch in text:
            code = ord(ch)
            if (code < 32 and ch not in ("\n", "\t")) or code == 127:
                raise SetupError("Cấu hình mở khóa chứa ký tự điều khiển bị cấm (0 echo)")
            if unicodedata.category(ch) in ("Cf", "Cs", "Co", "Cn"):
                raise SetupError("Cấu hình mở khóa chứa ký tự Unicode ẩn bị cấm (0 echo)")
        if text == "":
            return
        probe = re.sub(r"[\t\n]+", " ", text).strip()
        if not probe:
            return
    if _setup_has_forbidden_non_ascii_letter(probe):
        raise SetupError(
            "Cấu hình mở khóa chứa ký tự chữ cái Unicode không hợp lệ (nghi homoglyph PHI/F06); giá trị đã bị chặn"
        )
    try:
        validate_clean_identifier(
            probe,
            field_name="unlock_key" if is_key else "unlock_val",
            max_len=4096,
        )
    except PhiF06GuardError:
        raise SetupError(
            "Cấu hình mở khóa chứa dữ liệu định danh (PHI/DICOM) hoặc mật độ xương định lượng (F06); giá trị đã bị chặn"
        ) from None

    folded = _fold_setup_ascii(probe)
    camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", folded)
    camel = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", camel)
    fl = folded.lower()
    if (
        _SETUP_SUPP_F06_HU_GV_RE.search(folded)
        or _SETUP_SUPP_F06_HU_GV_RE.search(camel)
        or _SETUP_SUPP_F06_D_CLASS_RE.search(folded)
        or _SETUP_SUPP_F06_VN_GREY_RE.search(fl)
        or _SETUP_SUPP_DICOM_TAG_RE.search(fl)
        or _SETUP_SUPP_SPACED_PHI_RE.search(fl)
    ):
        raise SetupError(
            "Cấu hình mở khóa chứa dữ liệu định danh (PHI/DICOM) hoặc mật độ xương định lượng (F06); giá trị đã bị chặn"
        )
    if not (allow_clinician and _SETUP_CLINICIAN_TITLE_RE.match(folded.strip())):
        if (
            _SETUP_SUPP_VN_NAME_RE.search(folded)
            or _SETUP_SUPP_VN_NAME_RE.search(camel)
            or _SETUP_SUPP_VN_NAME_LOWER_RE.search(fl)
        ):
            raise SetupError(
                "Cấu hình mở khóa chứa dữ liệu nghi là tên bệnh nhân (PHI); giá trị đã bị chặn"
            )


def _scan_unlock_phi_f06(data: dict) -> None:
    """Recursively guard unlock JSON against raw PHI/DICOM/F06 in keys and values (0 echo)."""
    tpl = read_json(TEMPLATE)
    tpl_readme = tpl.get("_README")
    tpl_source_labels = tpl.get("proposed_source_labels")
    tpl_by_key = {
        row["key"]: row
        for row in tpl.get("thresholds", [])
        if isinstance(row, dict) and isinstance(row.get("key"), str)
    }
    worksheet_readme = (
        "Mẫu nghiên cứu. Điền approved_value và approved_at (ngày hoặc ngày giờ ISO) ở từng mục. "
        "Không dùng proposed thay cho approved_value. Khi bác sĩ đã duyệt đủ 29 mục, "
        f"đặt preset_source = {APPROVED_SOURCE} trên bản sao."
    )

    def _walk(node: Any, *, depth: int = 0, parent_key: str | None = None, tpl_row: dict | None = None) -> None:
        if depth > 32:
            raise SetupError("Cấu hình mở khóa lồng quá sâu")
        if node is None or type(node) is bool:
            return
        if type(node) in (int, float):
            if type(node) is int and abs(node) > 10**100:
                raise SetupError("Cấu hình mở khóa chứa số nguyên vượt giới hạn")
            if not _finite(node):
                raise SetupError("Cấu hình mở khóa chứa số không hữu hạn")
            return
        if isinstance(node, str):
            if type(node) is not str:
                raise SetupError("Cấu hình mở khóa chỉ nhận chuỗi str thuần")
            if depth == 1 and parent_key == "_README" and node in (tpl_readme, worksheet_readme):
                return
            if tpl_row is not None:
                if parent_key == "unit" and node == tpl_row.get("unit"):
                    return
                if parent_key == "defined_at" and node == tpl_row.get("defined_at"):
                    return
            if parent_key == "approved_at" and _parse_iso_approved_at(node):
                return
            _check_clean_unlock_text(
                node,
                is_key=False,
                allow_clinician=(parent_key == "approved_by"),
            )
            return
        if isinstance(node, dict):
            if type(node) is not dict:
                raise SetupError("Cấu hình mở khóa chỉ nhận dict JSON thuần")
            if depth == 1 and parent_key == "proposed_source_labels" and node == tpl_source_labels:
                return
            if tpl_row is not None and parent_key == "proposed" and node == tpl_row.get("proposed"):
                return
            for k, v in node.items():
                if type(k) is not str:
                    raise SetupError("Khóa cấu hình mở khóa phải là chuỗi")
                _check_clean_unlock_text(k, is_key=True)
                _walk(v, depth=depth + 1, parent_key=k, tpl_row=tpl_row)
            return
        if isinstance(node, list):
            if type(node) is not list:
                raise SetupError("Cấu hình mở khóa chỉ nhận danh sách JSON thuần")
            for item in node:
                row_tpl = None
                if depth == 1 and parent_key == "thresholds" and type(item) is dict:
                    rk = item.get("key")
                    if type(rk) is str and rk in tpl_by_key:
                        row_tpl = tpl_by_key[rk]
                _walk(item, depth=depth + 1, parent_key=parent_key, tpl_row=row_tpl or tpl_row)
            return
        raise SetupError("Cấu hình mở khóa chứa kiểu dữ liệu không phải JSON hợp lệ")

    _walk(data, depth=0)


@dataclass(frozen=True)
class Check:
    key: str
    status: str
    detail: str = ""


def _check_threshold(key: str, entry: dict) -> Check:
    value, at = entry.get("approved_value"), entry.get("approved_at")
    if value is None:
        return Check(key, "Thiếu", "Cần approved_value do bác sĩ nhập")
    if not _finite(value):
        return Check(key, "Lỗi", "approved_value phải là số hữu hạn")
    # T12/T13 are signed image intensities. Match real_unlock._KIND even
    # when the scanner's origin makes both grey levels negative.
    if key not in {"sinus.air_threshold", "sinus.bone_threshold"} and value <= 0:
        return Check(key, "Lỗi", "approved_value phải > 0")
    if key in {"registration.min_icp_fitness", "registration.min_landmark_spread_ratio",
               "registration.max_scale_deviation", "decision.bone_containment_ratio_min"} and value > 1:
        return Check(key, "Lỗi", "Tỉ lệ phải thuộc (0, 1]")
    minimum = {"registration.min_landmark_pairs": 3, "registration.min_reference_teeth": 1}.get(key)
    if minimum and (value < minimum or int(value) != value):
        return Check(key, "Lỗi", f"Cần số nguyên ≥ {minimum}")
    if at is None or at == "":
        return Check(key, "Thiếu", "Cần approved_at cho từng mục")
    if not _parse_iso_approved_at(at):
        return Check(
            key,
            "Lỗi",
            "approved_at phải là ngày YYYY-MM-DD hoặc ngày giờ ISO-8601 có múi giờ (Z hoặc ±HH:MM)",
        )
    reviewer = entry.get("approved_by")
    if reviewer is None or (isinstance(reviewer, str) and not reviewer.strip()):
        reviewer = "BAC-SI-TAI-MAY"
    try:
        _validate_reviewer(reviewer, err_cls=ValueError)
    except ValueError:
        return Check(key, "Lỗi", "approved_by không hợp lệ hoặc không thuộc danh sách bác sĩ duyệt")
    return Check(key, "Hợp lệ", f"{value} · {at} · {reviewer}")


def unlock_checks(data: dict) -> list[Check]:
    """Report every template key, including omissions, independently of input order."""
    specs = read_json(TEMPLATE)["thresholds"]
    expected = {row["key"]: row["unit"] for row in specs}
    if len(expected) != 29 or len(specs) != len(expected):
        raise SetupError("Mẫu gốc phải có đúng 29 khóa khác nhau")
    if not isinstance(data, dict) or not isinstance(data.get("thresholds"), list):
        raise SetupError("Thiếu danh sách thresholds")
    checks = []
    if data.get("preset_source") != APPROVED_SOURCE:
        checks.append(Check("preset_source", "Lỗi", f"Cần {APPROVED_SOURCE}"))
    rows = {}
    for i, entry in enumerate(data["thresholds"]):
        key = entry.get("key") if isinstance(entry, dict) else None
        if not isinstance(key, str) or key not in expected:
            checks.append(Check(f"thresholds[{i}]", "Lỗi", "Khóa ngoài mẫu"))
        elif key in rows:
            rows[key] = None
        else:
            rows[key] = entry
    for key, unit in expected.items():
        row = rows.get(key)
        if key not in rows:
            checks.append(Check(key, "Thiếu", "Chưa khai báo"))
        elif row is None:
            checks.append(Check(key, "Lỗi", "Trùng khóa"))
        elif row.get("unit", unit) != unit:
            checks.append(Check(key, "Lỗi", f"Đơn vị phải là {unit}"))
        else:
            checks.append(_check_threshold(key, row))
    air_row = rows.get("sinus.air_threshold")
    bone_row = rows.get("sinus.bone_threshold")
    if (
        isinstance(air_row, dict)
        and isinstance(bone_row, dict)
        and _finite(air_row.get("approved_value"))
        and _finite(bone_row.get("approved_value"))
        and float(air_row["approved_value"]) >= float(bone_row["approved_value"])
    ):
        checks.append(
            Check(
                "sinus.threshold_order",
                "Lỗi",
                "sinus.air_threshold phải nhỏ hơn nghiêm ngặt sinus.bone_threshold (từ chối ngưỡng xoang đảo ngược)",
            )
        )
    return checks


def validate_unlock(data: dict) -> dict:
    if not isinstance(data, dict):
        raise SetupError("Cấu hình mở khóa phải là đối tượng JSON")
    _scan_unlock_phi_f06(data)
    checks = unlock_checks(data)
    errors = [f"{c.key} — {c.detail}" for c in checks if c.status != "Hợp lệ"]
    if errors:
        raise SetupError("\n".join(errors))
    by_key = {
        row["key"]: row["approved_value"]
        for row in data["thresholds"]
        if isinstance(row, dict) and isinstance(row.get("key"), str)
    }
    air_thr = by_key["sinus.air_threshold"]
    bone_thr = by_key["sinus.bone_threshold"]
    if float(air_thr) >= float(bone_thr):
        raise SetupError(
            "sinus.air_threshold phải nhỏ hơn nghiêm ngặt sinus.bone_threshold (từ chối ngưỡng xoang đảo ngược)"
        )
    return data


def check_pair(catalog: dict, unlock: dict) -> None:
    """Cross-check already validated documents, without deriving T24 from the kit."""
    tip = next(row["approved_value"] for row in unlock["thresholds"]
               if row["key"] == "safety.drill_tip_length_mm")
    if catalog["drill_kit"]["drill_tip_length_mm"] != tip:
        raise SetupError("T24 safety.drill_tip_length_mm không khớp drill_kit của hãng")


def _stage(path: Path, payload: bytes, suffix: str = ".tmp") -> Path:
    """Close the synced sibling before replacing a destination on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ivn-", suffix=suffix, delete=False)
    try:
        with tmp:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        return Path(tmp.name)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def _make_writable(path: Path) -> int | None:
    """Clear a copied read-only bit on Windows without following backup links."""
    try:
        mode = path.lstat().st_mode
        if stat.S_ISREG(mode) and not mode & stat.S_IWUSR:
            os.chmod(path, 0o600)
            return stat.S_IMODE(mode)
    except OSError:
        # Still attempt the actual rename/unlink (e.g. on POSIX).
        pass
    return None


def _restore_backup(backup: Path, path: Path) -> None:
    original_mode = _make_writable(backup)
    published_mode = _make_writable(path)
    try:
        atomic_replace_with_retry(backup, path)
    except BaseException:
        # Keep the backup for recovery and preserve the rollback exception.
        for file, mode in ((backup, original_mode), (path, published_mode)):
            if mode is not None:
                with suppress(OSError):
                    os.chmod(file, mode)
        raise
    if original_mode is not None:
        os.chmod(path, original_mode)


def _write_files(pending: list[tuple[Path, dict]]) -> list[Path]:
    staged = {}
    backups = {}
    replaced = []
    try:
        for path, data in pending:
            payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
            staged[path] = _stage(path, payload.encode("utf-8"))
        if len(pending) > 1:
            for path, tmp in staged.items():
                if path.is_symlink():
                    # replace() replaces the link itself, including a dangling link.
                    link = tmp.with_suffix(".bak")
                    link.symlink_to(os.readlink(path))
                    backups[path] = link
                elif path.exists():
                    backups[path] = _stage(path, path.read_bytes(), ".bak")
                    shutil.copystat(path, backups[path])
        for path, tmp in staged.items():
            atomic_replace_with_retry(tmp, path)
            replaced.append(path)
        return replaced
    except BaseException:
        rollback_error: BaseException | None = None
        for path in reversed(replaced):
            # If restoration itself fails, retain the last good copy for recovery
            # and still attempt to restore all remaining replaced files (AUDIT-V216 P2-1).
            backup = backups.pop(path, None)
            try:
                if backup is None:
                    _make_writable(path)
                    path.unlink(missing_ok=True)
                else:
                    _restore_backup(backup, path)
            except BaseException as exc:
                if rollback_error is None:
                    rollback_error = exc
        if rollback_error is not None:
            raise rollback_error
        raise
    finally:
        for tmp in (*staged.values(), *backups.values()):
            if tmp.suffix == ".bak":
                _make_writable(tmp)
            tmp.unlink(missing_ok=True)


def install(*, catalog: dict | None = None, unlock: dict | None = None,
            catalog_file: Path | None = None, unlock_file: Path | None = None) -> list[Path]:
    """Validate and stage both files, rolling back earlier replacements on errors.

    Each rename is atomic. Concurrent readers and power loss between renames
    would require a shared transaction mechanism with the loaders.
    """
    if catalog is None and unlock is None:
        raise SetupError("Chưa chọn cấu hình cần lưu")
    cat = Path(catalog_file) if catalog_file is not None else catalog_path()
    thresholds = Path(unlock_file) if unlock_file is not None else unlock_path()
    if cat.resolve() == thresholds.resolve():
        raise SetupError("Catalog và cấu hình mở khóa phải dùng hai file riêng")
    if "TEMPLATE" in thresholds.name.upper():
        raise SetupError("Bộ đọc Slicer từ chối file mở khóa mang tên TEMPLATE")
    for target in (cat, thresholds):
        resolved = target.resolve()
        if CONFIG in resolved.parents and not resolved.name.endswith(".local.json"):
            raise SetupError("Chỉ lưu file *.local.json trong config để bảo vệ cấu hình mặc định")
        if target.is_dir():
            raise SetupError(f"Đích là thư mục {target}")

    pending = []
    if catalog is not None:
        catalog = validate_catalog(catalog)
        pending.append((cat, catalog))
    elif cat.exists():
        catalog = validate_catalog(read_json(cat))
    if unlock is not None:
        unlock = validate_unlock(unlock)
        pending.append((thresholds, unlock))
    elif thresholds.exists():
        unlock = validate_unlock(read_json(thresholds))
    if catalog is not None and unlock is not None:
        check_pair(catalog, unlock)
    return _write_files(pending)


def save_catalog(data: dict, path: Path | None = None) -> Path:
    return install(catalog=data, catalog_file=path)[0]


def save_unlock(data: dict, path: Path | None = None) -> Path:
    return install(unlock=data, unlock_file=path)[0]


def write_templates(directory: Path) -> tuple[Path, Path]:
    """Produce blank, non-loadable worksheets, never overwrite a clinic's edits."""
    catalog = Path(directory) / "real_catalog_TEMPLATE.json"
    unlock = Path(directory) / TEMPLATE.name
    if catalog.exists() or unlock.exists():
        raise SetupError("Thư mục đã có file mẫu. Chọn thư mục khác để giữ bản đã nhập.")
    blank = dict(_README="Một hãng, một hệ, một phiên bản và một kit. Dùng ref duy nhất cho từng loại. "
                 "Liệt kê đủ ref implant trong compatible_implant_refs. Chỉ nhập thông số từ tài liệu hãng.",
                 template_status=COMMERCIAL_TEMPLATE_PLACEHOLDER_LABEL,
                 verification_status=COMMERCIAL_UNVERIFIED_LABEL,
                 not_real_clinical_products=True,
                 is_template=True,
                 units="mm", catalog_version="", manufacturer="", system="", source_note="",
                 items=[dict(manufacturer="", model="", ref="", kind="", platform="",
                             diameter_mm=None, apex_diameter_mm=None, length_mm=None)],
                 components=[dict(component="sleeve", ref="", inner_diameter_mm=None,
                                  outer_diameter_mm=None, height_mm=None, offset_mm=None)],
                 drill_kit=dict(kit_ref="", compatible_implant_refs=[], drill_tip_length_mm=None,
                                available_drill_lengths_mm=[],
                                handpiece=dict(ref="", kit_ref="", short_mm=None, long_mm=None, source="")))
    worksheet = read_json(TEMPLATE)
    worksheet["_README"] = (
        "Mẫu nghiên cứu. Điền approved_value và approved_at (ngày hoặc ngày giờ ISO) ở từng mục. "
        "Không dùng proposed thay cho approved_value. Khi bác sĩ đã duyệt đủ 29 mục, "
        f"đặt preset_source = {APPROVED_SOURCE} trên bản sao."
    )
    for row in worksheet["thresholds"]:
        row.update(approved_value=None, approved_at=None, approved_by=None)
    _write_files([(catalog, blank), (unlock, worksheet)])
    return catalog, unlock
