"""Validate and install clinic-supplied research settings. Never infer approvals."""
from __future__ import annotations

import hashlib
import json
import math
import ntpath
import os
import re
import shutil
import stat
import sys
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
    _tip_error,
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
    "CATALOG_REGISTRY_FILENAME",
    "CATALOG_REGISTRY_SCHEMA_VERSION",
    "CONFIG",
    "CatalogRegistry",
    "Check",
    "ENV_CATALOG_DIR",
    "RegisteredCatalog",
    "SetupError",
    "T24_KEY",
    "TEMPLATE",
    "WARNING",
    "catalog_dir",
    "catalog_path",
    "catalog_registry_path",
    "check_pair",
    "check_registry_unlock",
    "generate_commercial_catalog_template",
    "install",
    "load_catalog_registry",
    "read_json",
    "register_catalog",
    "registered_catalog_count",
    "resolve_t24_for_kit",
    "save_catalog",
    "save_catalog_registry",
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
ENV_CATALOG_DIR = "IVN_REAL_CATALOG_DIR"
CATALOG_REGISTRY_FILENAME = "catalog_registry.local.json"
CATALOG_REGISTRY_SCHEMA_VERSION = 1
T24_KEY = "safety.drill_tip_length_mm"

_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_MAX_CONFIG_FILE_BYTES = 16 * 1024 * 1024
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_REGISTRY_TOP_KEYS = frozenset({"schema_version", "catalogs", "active_kit_ref"})
_REGISTRY_ENTRY_KEYS = frozenset({"kit_ref", "path", "sha256"})
_FORBIDDEN_T24_SENTINELS = frozenset({
    "per_catalog",
    "all",
    "*",
    "default",
    "global",
    "auto",
    "any",
})


class SetupError(ValueError):
    """Invalid input or a destination that cannot be used by the real loader."""


def catalog_path() -> Path:
    override = os.environ.get("IVN_REAL_CATALOG_FILE", "").strip()
    return Path(override).expanduser() if override else CONFIG / "catalogs" / "real_catalog.local.json"


def catalog_dir() -> Path:
    override = os.environ.get(ENV_CATALOG_DIR, "").strip()
    return Path(override).expanduser() if override else CONFIG / "catalogs" / "local"


def catalog_registry_path() -> Path:
    return catalog_dir() / CATALOG_REGISTRY_FILENAME


def unlock_path() -> Path:
    override = os.environ.get("IVN_REAL_UNLOCK_FILE", "").strip()
    return Path(override).expanduser() if override else CONFIG / "real_case_unlock.local.json"


def _is_symlink_or_junction(path: Path) -> bool:
    is_junction = getattr(os.path, "isjunction", None)
    try:
        if callable(is_junction) and is_junction(os.fspath(path)):
            return True
    except OSError:
        return True
    try:
        st = os.lstat(os.fspath(path))
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _is_os_root_symlink(p: Path) -> bool:
    if len(p.parts) != 2 or p.parts[0] != "/":
        return False
    if sys.platform == "darwin":
        return p.parts[1] in ("var", "tmp", "etc")
    if sys.platform.startswith("linux"):
        return p.parts[1] in ("bin", "sbin", "lib", "lib64")
    return False


def _has_symlink_in_chain(path: Path) -> bool:
    """Walk every component prefix without collapsing ``symdir/..`` before checking."""
    raw = Path(os.fspath(path))
    if not raw.is_absolute():
        base = Path(os.getcwd())
        anchor = base.anchor
        parts = list(base.parts[1:] if anchor else base.parts) + list(raw.parts)
    else:
        anchor = raw.anchor
        parts = list(raw.parts[1:] if anchor else raw.parts)

    current_parts: list[str] = []
    if anchor:
        root = Path(anchor)
        if not _is_os_root_symlink(root) and _is_symlink_or_junction(root):
            return True
    for part in parts:
        if not part or part == ".":
            continue
        if part == "..":
            # Every prefix visited prior to ".." has already been lstat/junction-checked.
            if current_parts:
                current_parts.pop()
            continue
        current_parts.append(part)
        cur = Path(anchor, *current_parts) if anchor else Path(*current_parts)
        if _is_os_root_symlink(cur):
            continue
        if _is_symlink_or_junction(cur):
            return True
    return False


def _reject_symlink_or_junction(path: Path, label: str = "đường dẫn cấu hình") -> None:
    if _is_symlink_or_junction(path) or _has_symlink_in_chain(path):
        raise SetupError(f"Từ chối {label} đi qua liên kết tượng trưng (symlink/junction)")


def _parse_strict_json_bytes(raw_bytes: bytes) -> dict:
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SetupError(f"JSON UTF-8 không hợp lệ ({exc})") from exc
    try:
        data = json.loads(
            text,
            object_pairs_hook=_unique,
            parse_constant=_finite_float,
            parse_float=_finite_float,
        )
    except (ValueError, RecursionError) as exc:
        raise SetupError(f"JSON UTF-8 không hợp lệ ({exc})") from exc
    if not isinstance(data, dict):
        raise SetupError("Cần một đối tượng JSON")
    return data


def _read_regular_file_bytes_no_symlink(path: Path, *, label: str = "tệp cấu hình") -> bytes:
    _reject_symlink_or_junction(path, label=label)
    if not path.is_file():
        raise SetupError(f"Không tìm thấy {label} hợp lệ")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        raise SetupError(f"Không mở được {label} ({type(exc).__name__})") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SetupError(f"{label} phải là tệp thường")
        if st.st_size > _MAX_CONFIG_FILE_BYTES:
            raise SetupError(f"{label} vượt giới hạn kích thước cho phép")
        chunks = []
        total_read = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > _MAX_CONFIG_FILE_BYTES:
                raise SetupError(f"{label} vượt giới hạn kích thước cho phép")
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as exc:
        raise SetupError(f"Không đọc được {label} ({type(exc).__name__})") from exc
    finally:
        os.close(fd)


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
    "guidance_type", "key_od_mm", "key_id_mm", "key_height_mm", "stopper_diameter_mm",
    "allow_two_step_protocol", "two_step_rationale",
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
    if _tip_error(kit.get("drill_tip_length_mm")):
        raise SetupError("INVALID_DRILL_TIP_LENGTH: drill_kit.drill_tip_length_mm phải trong [0.05, 10] mm")
    raw_kit_ref = kit.get("kit_ref")
    if isinstance(raw_kit_ref, str) and raw_kit_ref.strip().casefold() in _FORBIDDEN_T24_SENTINELS:
        raise SetupError("drill_kit.kit_ref không được dùng giá trị đại diện chung (per_catalog/all/*)")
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
    if any(k in kit for k in ("drill_protocol", "drill_stop", "guidance_type", "allow_two_step_protocol",
                              "two_step_rationale", "key_od_mm", "key_id_mm", "key_height_mm", "stopper_diameter_mm")):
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
_SETUP_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})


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


def _check_clean_unlock_text(text: object, *, is_key: bool, allow_clinician: bool = False) -> None:
    if type(text) is not str:
        raise SetupError("Cấu hình mở khóa chứa chuỗi không hợp lệ")
    if is_key:
        if not text or not text.strip(" \t\n") or text != text.strip():
            raise SetupError("Cấu hình mở khóa chứa khóa rỗng hoặc có khoảng trắng thừa")
        probe = text
    else:
        for variant in (text, unicodedata.normalize("NFKC", text)):
            for ch in variant:
                if ch in ("\n", "\t"):
                    continue
                code = ord(ch)
                if code < 32 or code == 127 or unicodedata.category(ch) in _SETUP_FORBIDDEN_UNICODE_CATS:
                    raise SetupError("Cấu hình mở khóa chứa ký tự điều khiển hoặc Unicode ẩn bị cấm (0 echo)")
        if text == "":
            return
        probe = re.sub(r"[\t\n]+", " ", text).strip(" \t\n")
        if not probe:
            return
    try:
        validate_clean_identifier(
            probe,
            field_name="unlock_key" if is_key else "unlock_val",
            max_len=4096,
            allow_clinician_title=(not is_key) and allow_clinician,
        )
    except PhiF06GuardError:
        raise SetupError(
            "Cấu hình mở khóa chứa dữ liệu định danh (PHI/DICOM) hoặc mật độ xương định lượng (F06); giá trị đã bị chặn"
        ) from None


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
class RegisteredCatalog:
    """One verified vendor catalog registered in the local multi-catalog registry."""

    kit_ref: str
    path: Path
    sha256: str
    catalog: dict
    manufacturer: str
    system: str
    catalog_version: str
    provenance_revision: str = ""
    provenance_pdf_sha256: str = ""


@dataclass(frozen=True)
class CatalogRegistry:
    """Verified multi-vendor local catalog registry (or single-file legacy view)."""

    entries: tuple[RegisteredCatalog, ...]
    active_kit_ref: str | None
    source_kind: str  # "registry" | "single_file" | "empty"
    source_path: Path | None = None

    @property
    def count(self) -> int:
        return len(self.entries)

    @property
    def by_kit_ref(self) -> dict[str, RegisteredCatalog]:
        return {entry.kit_ref: entry for entry in self.entries}

    def get(self, kit_ref: object) -> RegisteredCatalog:
        if not _text(kit_ref):
            raise SetupError("Thiếu kit_ref hợp lệ khi tra cứu sổ đăng ký catalog")
        for entry in self.entries:
            if entry.kit_ref == kit_ref:
                return entry
        raise SetupError("kit_ref chưa được đăng ký trong sổ đăng ký catalog cục bộ")


def _extract_provenance_summary(catalog: dict) -> tuple[str, str]:
    prov = catalog.get("provenance")
    if not isinstance(prov, dict):
        return "", ""
    raw_rev = prov.get("revision")
    rev = raw_rev.strip() if isinstance(raw_rev, str) and raw_rev.strip() else ""
    raw_pdf = prov.get("pdf_sha256")
    pdf_sha = raw_pdf.strip().lower() if isinstance(raw_pdf, str) and raw_pdf.strip() else ""
    return rev, pdf_sha


def _is_same_path(a: Path, b: Path) -> bool:
    if os.path.normcase(os.path.abspath(os.fspath(a))) == os.path.normcase(os.path.abspath(os.fspath(b))):
        return True
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        return False
    return False


def _is_strictly_inside_dir(candidate: Path, base_dir: Path) -> bool:
    """Check symlink-free containment of *candidate* strictly inside *base_dir*."""
    base_res = Path(os.path.normcase(os.fspath(base_dir.resolve())))
    cand_res = Path(os.path.normcase(os.fspath(candidate.resolve())))
    if cand_res == base_res:
        return False
    try:
        cand_res.relative_to(base_res)
    except ValueError:
        return False
    return True


def _is_under_config_dir(target: Path) -> bool:
    cfg_res = Path(os.path.normcase(os.fspath(CONFIG.resolve())))
    tgt_res = Path(os.path.normcase(os.fspath(target.resolve())))
    try:
        tgt_res.relative_to(cfg_res)
    except ValueError:
        return False
    return tgt_res != cfg_res


def _validate_registry_kit_ref(kit_ref: Any, label: str = "kit_ref") -> str:
    if type(kit_ref) is not str or not _text(kit_ref):
        raise SetupError(f"{label} không hợp lệ trong sổ đăng ký")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in kit_ref):
        raise SetupError(f"{label} chứa ký tự điều khiển bị cấm")
    low = unicodedata.normalize("NFKC", kit_ref).casefold()
    if "synthetic" in low or low in _FORBIDDEN_T24_SENTINELS:
        raise SetupError(f"{label} không hợp lệ trong sổ đăng ký")
    return kit_ref


def _resolve_registry_entry_path(raw_path: Any, base_dir: Path) -> Path:
    if type(raw_path) is not str or not _text(raw_path):
        raise SetupError("Đường dẫn tệp catalog trong sổ đăng ký không hợp lệ")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        raise SetupError("Đường dẫn tệp catalog trong sổ đăng ký chứa ký tự điều khiển")
    if raw_path.casefold().startswith("file:") or raw_path.startswith(("\\\\", "//")):
        raise SetupError("Đường dẫn tệp catalog trong sổ đăng ký không hợp lệ")
    for seg in re.split(r"[\\/]", raw_path):
        if seg == "..":
            raise SetupError("Đường dẫn trong sổ đăng ký không được chứa '..'")
    drive, tail = ntpath.splitdrive(raw_path)
    if drive and (os.name != "nt" or not tail.startswith(("/", "\\"))):
        raise SetupError("Đường dẫn tệp catalog trong sổ đăng ký không hợp lệ")
    _reject_symlink_or_junction(base_dir, label="thư mục sổ đăng ký catalog")
    p = Path(raw_path)
    candidate = p if p.is_absolute() else base_dir / p
    _reject_symlink_or_junction(candidate, label="tệp catalog trong sổ đăng ký")
    if not _is_strictly_inside_dir(candidate, base_dir):
        raise SetupError("Đường dẫn tệp catalog trong sổ đăng ký phải nằm trong thư mục sổ đăng ký (không cho phép thoát thư mục)")
    if not candidate.is_file():
        raise SetupError("Không tìm thấy tệp catalog đã đăng ký")
    return candidate


def _load_single_catalog_entry(
    cat_path: Path,
    *,
    expected_kit_ref: str | None = None,
    expected_sha256: str | None = None,
) -> RegisteredCatalog:
    raw_bytes = _read_regular_file_bytes_no_symlink(cat_path, label="tệp catalog")
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not _SHA256_HEX_RE.fullmatch(expected_sha256):
            raise SetupError("Trường sha256 trong sổ đăng ký phải gồm đúng 64 ký tự hex thường")
        if actual_sha256 != expected_sha256:
            raise SetupError("SHA-256 của tệp catalog không khớp sổ đăng ký")
    doc = _parse_strict_json_bytes(raw_bytes)
    validated = validate_catalog(doc)
    kit_ref = validated["drill_kit"]["kit_ref"]
    if expected_kit_ref is not None and kit_ref != expected_kit_ref:
        raise SetupError("kit_ref trong sổ đăng ký không khớp drill_kit.kit_ref của catalog")
    prov_rev, prov_pdf_sha = _extract_provenance_summary(validated)
    return RegisteredCatalog(
        kit_ref=kit_ref,
        path=cat_path,
        sha256=actual_sha256,
        catalog=validated,
        manufacturer=validated["manufacturer"],
        system=validated["system"],
        catalog_version=validated["catalog_version"],
        provenance_revision=prov_rev,
        provenance_pdf_sha256=prov_pdf_sha,
    )


def load_catalog_registry(
    *,
    registry_file: Path | None = None,
    catalog_file: Path | None = None,
) -> CatalogRegistry:
    """Load verified local multi-vendor catalog registry with single-file backward compatibility.

    Resolution priority:
    1. Explicit ``registry_file`` argument (strict registry mode).
    2. Explicit ``catalog_file`` argument (strict single-file legacy mode).
    3. ``IVN_REAL_CATALOG_DIR`` env var -> ``<dir>/catalog_registry.local.json``.
    4. ``IVN_REAL_CATALOG_FILE`` env var (single-file legacy override).
    5. Default ``config/catalogs/local/catalog_registry.local.json`` if present (or symlink),
       else default single file ``config/catalogs/real_catalog.local.json``.

    Symlinks and junctions are rejected fail-closed at every step; SHA-256 is verified
    for every catalog listed in ``catalog_registry.local.json``.
    """
    if registry_file is not None and catalog_file is not None:
        raise SetupError("Chỉ truyền registry_file hoặc catalog_file, không truyền đồng thời cả hai")

    if registry_file is not None:
        reg_path = Path(registry_file)
        _reject_symlink_or_junction(reg_path, label="sổ đăng ký catalog")
        if not reg_path.exists():
            return CatalogRegistry(entries=(), active_kit_ref=None, source_kind="empty", source_path=reg_path)
        return _parse_registry_file(reg_path)

    if catalog_file is not None:
        cat_path = Path(catalog_file)
        _reject_symlink_or_junction(cat_path, label="tệp catalog cục bộ")
        if not cat_path.exists():
            return CatalogRegistry(entries=(), active_kit_ref=None, source_kind="empty", source_path=cat_path)
        entry = _load_single_catalog_entry(cat_path)
        return CatalogRegistry(
            entries=(entry,),
            active_kit_ref=entry.kit_ref,
            source_kind="single_file",
            source_path=cat_path,
        )

    env_dir = os.environ.get(ENV_CATALOG_DIR, "").strip()
    env_file = os.environ.get("IVN_REAL_CATALOG_FILE", "").strip()

    if env_dir:
        reg_path = Path(env_dir).expanduser() / CATALOG_REGISTRY_FILENAME
        _reject_symlink_or_junction(reg_path, label="sổ đăng ký catalog")
        if reg_path.exists():
            return _parse_registry_file(reg_path)
        if env_file:
            cat_path = Path(env_file).expanduser()
            _reject_symlink_or_junction(cat_path, label="tệp catalog cục bộ")
            if cat_path.exists():
                entry = _load_single_catalog_entry(cat_path)
                return CatalogRegistry(
                    entries=(entry,),
                    active_kit_ref=entry.kit_ref,
                    source_kind="single_file",
                    source_path=cat_path,
                )
        return CatalogRegistry(entries=(), active_kit_ref=None, source_kind="empty", source_path=reg_path)

    if env_file:
        cat_path = Path(env_file).expanduser()
        _reject_symlink_or_junction(cat_path, label="tệp catalog cục bộ")
        if not cat_path.exists():
            return CatalogRegistry(entries=(), active_kit_ref=None, source_kind="empty", source_path=cat_path)
        entry = _load_single_catalog_entry(cat_path)
        return CatalogRegistry(
            entries=(entry,),
            active_kit_ref=entry.kit_ref,
            source_kind="single_file",
            source_path=cat_path,
        )

    default_reg = CONFIG / "catalogs" / "local" / CATALOG_REGISTRY_FILENAME
    _reject_symlink_or_junction(default_reg, label="sổ đăng ký catalog")
    if default_reg.exists():
        return _parse_registry_file(default_reg)

    default_single = CONFIG / "catalogs" / "real_catalog.local.json"
    _reject_symlink_or_junction(default_single, label="tệp catalog cục bộ")
    if default_single.exists():
        entry = _load_single_catalog_entry(default_single)
        return CatalogRegistry(
            entries=(entry,),
            active_kit_ref=entry.kit_ref,
            source_kind="single_file",
            source_path=default_single,
        )
    return CatalogRegistry(entries=(), active_kit_ref=None, source_kind="empty", source_path=default_reg)


def _parse_registry_file(reg_path: Path) -> CatalogRegistry:
    raw_bytes = _read_regular_file_bytes_no_symlink(reg_path, label="sổ đăng ký catalog")
    data = _parse_strict_json_bytes(raw_bytes)
    unknown_top = set(data.keys()) - _REGISTRY_TOP_KEYS
    if unknown_top:
        raise SetupError("Sổ đăng ký catalog chứa khóa không được hỗ trợ")
    schema_ver = data.get("schema_version")
    if type(schema_ver) is not int or schema_ver != CATALOG_REGISTRY_SCHEMA_VERSION:
        raise SetupError(f"schema_version của sổ đăng ký catalog phải là {CATALOG_REGISTRY_SCHEMA_VERSION}")
    raw_catalogs = data.get("catalogs")
    if type(raw_catalogs) is not list:
        raise SetupError("Sổ đăng ký catalog thiếu danh sách 'catalogs'")
    entries: list[RegisteredCatalog] = []
    seen_kits: set[str] = set()
    base_dir = reg_path.parent
    for idx, item in enumerate(raw_catalogs):
        if type(item) is not dict:
            raise SetupError(f"catalogs[{idx}] trong sổ đăng ký phải là đối tượng JSON")
        if set(item.keys()) - _REGISTRY_ENTRY_KEYS:
            raise SetupError(f"catalogs[{idx}] trong sổ đăng ký chứa khóa không được hỗ trợ")
        kit_ref = _validate_registry_kit_ref(item.get("kit_ref"), label=f"catalogs[{idx}].kit_ref")
        if kit_ref in seen_kits:
            raise SetupError("Trùng kit_ref trong sổ đăng ký catalog")
        seen_kits.add(kit_ref)
        expected_sha = item.get("sha256")
        if type(expected_sha) is not str or not _SHA256_HEX_RE.fullmatch(expected_sha):
            raise SetupError(f"catalogs[{idx}].sha256 phải gồm đúng 64 ký tự hex thường")
        cat_path = _resolve_registry_entry_path(item.get("path"), base_dir)
        if _is_same_path(cat_path, reg_path):
            raise SetupError("Tệp catalog không được trùng với sổ đăng ký catalog")
        entry = _load_single_catalog_entry(
            cat_path,
            expected_kit_ref=kit_ref,
            expected_sha256=expected_sha,
        )
        entries.append(entry)

    active_kit_ref = data.get("active_kit_ref")
    if active_kit_ref is not None:
        if type(active_kit_ref) is not str or not _text(active_kit_ref):
            raise SetupError("active_kit_ref trong sổ đăng ký phải là chuỗi không rỗng")
        if active_kit_ref not in seen_kits:
            raise SetupError("active_kit_ref không nằm trong danh sách catalog đã đăng ký")
    elif len(entries) == 1:
        active_kit_ref = entries[0].kit_ref

    return CatalogRegistry(
        entries=tuple(entries),
        active_kit_ref=active_kit_ref,
        source_kind="registry",
        source_path=reg_path,
    )


def _active_registry_for_env() -> CatalogRegistry | None:
    """Return active multi-catalog registry following ``load_catalog_registry`` priority."""
    env_dir = os.environ.get(ENV_CATALOG_DIR, "").strip()
    env_file = os.environ.get("IVN_REAL_CATALOG_FILE", "").strip()
    if env_dir:
        reg_path = Path(env_dir).expanduser() / CATALOG_REGISTRY_FILENAME
        _reject_symlink_or_junction(reg_path, label="sổ đăng ký catalog")
        if reg_path.exists():
            return _parse_registry_file(reg_path)
        return None
    if env_file:
        return None
    default_reg = CONFIG / "catalogs" / "local" / CATALOG_REGISTRY_FILENAME
    _reject_symlink_or_junction(default_reg, label="sổ đăng ký catalog")
    if default_reg.exists():
        return _parse_registry_file(default_reg)
    return None


def _effective_registered_catalog_count(registered_catalog_count: int | None) -> int:
    if registered_catalog_count is not None:
        return _validate_registered_catalog_count(registered_catalog_count)
    active = _active_registry_for_env()
    return active.count if active is not None else 1


def registered_catalog_count(
    *,
    registry_file: Path | None = None,
    catalog_file: Path | None = None,
) -> int:
    return load_catalog_registry(registry_file=registry_file, catalog_file=catalog_file).count


def save_catalog_registry(
    entries: list[dict],
    *,
    registry_file: Path | None = None,
    active_kit_ref: str | None = None,
) -> Path:
    """Validate and atomically write ``catalog_registry.local.json`` without symlinks/junctions."""
    reg_path = Path(registry_file) if registry_file is not None else catalog_registry_path()
    _reject_symlink_or_junction(reg_path, label="sổ đăng ký catalog")
    if reg_path.exists() and reg_path.is_dir():
        raise SetupError("Đường dẫn sổ đăng ký catalog không được là thư mục")
    if _is_under_config_dir(reg_path) and not reg_path.name.endswith(".local.json"):
        raise SetupError("Chỉ lưu sổ đăng ký *.local.json trong config để bảo vệ cấu hình mặc định")
    if type(entries) is not list:
        raise SetupError("Danh sách entries sổ đăng ký phải là list")

    base_dir = reg_path.parent
    seen_kits: set[str] = set()
    normalized_entries: list[dict] = []
    for idx, row in enumerate(entries):
        if type(row) is not dict:
            raise SetupError(f"entries[{idx}] phải là đối tượng JSON")
        if set(row.keys()) - _REGISTRY_ENTRY_KEYS:
            raise SetupError(f"entries[{idx}] chứa khóa không được hỗ trợ")
        kit_ref = _validate_registry_kit_ref(row.get("kit_ref"), label=f"entries[{idx}].kit_ref")
        if kit_ref in seen_kits:
            raise SetupError("Trùng kit_ref trong sổ đăng ký catalog")
        seen_kits.add(kit_ref)
        raw_path = row.get("path")
        cat_path = _resolve_registry_entry_path(raw_path, base_dir)
        if _is_same_path(cat_path, reg_path):
            raise SetupError("Tệp catalog không được trùng với sổ đăng ký catalog")
        expected_sha = row.get("sha256")
        verified = _load_single_catalog_entry(
            cat_path,
            expected_kit_ref=kit_ref,
            expected_sha256=expected_sha if expected_sha is not None else None,
        )
        canonical_rel = verified.path.resolve().relative_to(base_dir.resolve()).as_posix()
        normalized_entries.append(
            {
                "kit_ref": verified.kit_ref,
                "path": canonical_rel,
                "sha256": verified.sha256,
            }
        )

    if active_kit_ref is not None:
        if type(active_kit_ref) is not str or not _text(active_kit_ref) or active_kit_ref not in seen_kits:
            raise SetupError("active_kit_ref không nằm trong danh sách catalog đã đăng ký")
    elif len(normalized_entries) == 1:
        active_kit_ref = normalized_entries[0]["kit_ref"]

    payload: dict[str, Any] = {
        "schema_version": CATALOG_REGISTRY_SCHEMA_VERSION,
        "catalogs": normalized_entries,
    }
    if active_kit_ref is not None:
        payload["active_kit_ref"] = active_kit_ref

    reg_path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_or_junction(reg_path, label="sổ đăng ký catalog")
    _write_files([(reg_path, payload)])
    return reg_path


def register_catalog(
    catalog: dict,
    *,
    catalog_file: Path | None = None,
    registry_file: Path | None = None,
    set_active: bool = False,
) -> RegisteredCatalog:
    """Validate, atomically save a vendor catalog JSON, and register its SHA-256 in the registry."""
    validated = validate_catalog(catalog)
    kit_ref = _validate_registry_kit_ref(validated["drill_kit"]["kit_ref"], label="kit_ref")

    reg_path = Path(registry_file) if registry_file is not None else catalog_registry_path()
    _reject_symlink_or_junction(reg_path, label="sổ đăng ký catalog")
    if reg_path.exists() and reg_path.is_dir():
        raise SetupError("Đường dẫn sổ đăng ký catalog không được là thư mục")
    if _is_under_config_dir(reg_path) and not reg_path.name.endswith(".local.json"):
        raise SetupError("Chỉ lưu sổ đăng ký *.local.json trong config để bảo vệ cấu hình mặc định")

    if catalog_file is not None:
        cat_path = Path(catalog_file)
    else:
        safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", kit_ref).strip("._-") or "kit"
        kit_digest = hashlib.sha256(kit_ref.encode("utf-8")).hexdigest()[:8]
        cat_path = reg_path.parent / f"{safe_slug}_{kit_digest}.local.json"
    _reject_symlink_or_junction(reg_path.parent, label="thư mục sổ đăng ký catalog")
    _reject_symlink_or_junction(cat_path, label="tệp catalog")
    if not _is_strictly_inside_dir(cat_path, reg_path.parent):
        raise SetupError("Tệp catalog đăng ký phải nằm trong thư mục sổ đăng ký catalog")
    if cat_path.exists() and cat_path.is_dir():
        raise SetupError("Đường dẫn tệp catalog không được là thư mục")
    if _is_under_config_dir(cat_path) and not cat_path.name.endswith(".local.json"):
        raise SetupError("Chỉ lưu file *.local.json trong config để bảo vệ cấu hình mặc định")
    if _is_same_path(cat_path, reg_path):
        raise SetupError("Tệp catalog và sổ đăng ký catalog phải dùng hai file riêng")

    existing_entries: list[dict] = []
    existing_active: str | None = None
    if reg_path.exists():
        existing_reg = _parse_registry_file(reg_path)
        existing_active = existing_reg.active_kit_ref
        for entry in existing_reg.entries:
            if entry.kit_ref == kit_ref:
                continue
            if _is_same_path(entry.path, cat_path):
                raise SetupError("Tệp catalog trùng đường dẫn với một kit khác đã đăng ký")
            entry_path_str = entry.path.resolve().relative_to(reg_path.parent.resolve()).as_posix()
            existing_entries.append(
                {
                    "kit_ref": entry.kit_ref,
                    "path": entry_path_str,
                    "sha256": entry.sha256,
                }
            )

    cat_payload_bytes = (json.dumps(validated, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    cat_sha256 = hashlib.sha256(cat_payload_bytes).hexdigest()
    stored_path = cat_path.resolve().relative_to(reg_path.parent.resolve()).as_posix()
    existing_entries.append(
        {
            "kit_ref": kit_ref,
            "path": stored_path,
            "sha256": cat_sha256,
        }
    )

    new_active = kit_ref if set_active else existing_active
    if new_active is None and len(existing_entries) == 1:
        new_active = kit_ref

    reg_payload: dict[str, Any] = {
        "schema_version": CATALOG_REGISTRY_SCHEMA_VERSION,
        "catalogs": existing_entries,
    }
    if new_active is not None:
        reg_payload["active_kit_ref"] = new_active

    cat_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_or_junction(cat_path, label="tệp catalog")
    _reject_symlink_or_junction(reg_path, label="sổ đăng ký catalog")
    _write_files([(cat_path, validated), (reg_path, reg_payload)])
    return _load_single_catalog_entry(cat_path, expected_kit_ref=kit_ref, expected_sha256=cat_sha256)


@dataclass(frozen=True)
class Check:
    key: str
    status: str
    detail: str = ""


def _validate_registered_catalog_count(registered_catalog_count: Any) -> int:
    if type(registered_catalog_count) is not int or registered_catalog_count < 0:
        raise SetupError("registered_catalog_count phải là số nguyên >= 0")
    return registered_catalog_count


def _validate_t24_scope(scope: Any) -> str:
    if type(scope) is not dict:
        raise SetupError("scope của T24 phải là đối tượng JSON chứa đúng khóa kit_ref")
    if set(scope.keys()) != {"kit_ref"}:
        raise SetupError("scope của T24 chỉ được chứa đúng khóa kit_ref")
    kit_ref = scope.get("kit_ref")
    if type(kit_ref) is not str or not _text(kit_ref):
        raise SetupError("scope.kit_ref của T24 phải là chuỗi không rỗng")
    low = kit_ref.casefold()
    if low in _FORBIDDEN_T24_SENTINELS:
        raise SetupError("Cấm dùng giá trị đại diện chung (như per_catalog/all/*) cho scope.kit_ref của T24")
    if "synthetic" in low:
        raise SetupError("scope.kit_ref không được mang nhãn SYNTHETIC")
    return kit_ref


def _check_threshold(key: str, entry: dict) -> Check:
    value, at = entry.get("approved_value"), entry.get("approved_at")
    if value is None:
        return Check(key, "Thiếu", "Cần approved_value do bác sĩ nhập")
    if isinstance(value, str) and value.strip().casefold() in _FORBIDDEN_T24_SENTINELS:
        return Check(key, "Lỗi", "Cấm dùng chuỗi đại diện như 'per_catalog'; phải nhập số thực do bác sĩ duyệt")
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
    if isinstance(reviewer, str) and "synthetic" in unicodedata.normalize("NFKC", reviewer).casefold():
        return Check(key, "Lỗi", "approved_by không được mang nhãn SYNTHETIC cho mở khóa ca thật")
    try:
        _validate_reviewer(reviewer, err_cls=ValueError)
    except ValueError:
        return Check(key, "Lỗi", "approved_by không hợp lệ hoặc không thuộc danh sách bác sĩ duyệt")
    return Check(key, "Hợp lệ", f"{value} · {at} · {reviewer}")


def unlock_checks(data: dict, *, registered_catalog_count: int | None = None) -> list[Check]:
    """Report every template key, including omissions, independently of input order.

    R-CAT3-1:
    - ``safety.drill_tip_length_mm`` (T24) supports per-kit rows with
      ``scope: {"kit_ref": "<kit_ref>"}``, each independently approved by a human reviewer.
    - Legacy unscoped T24 is valid ONLY when ``registered_catalog_count <= 1``.
      When ``registered_catalog_count >= 2``, an unscoped T24 row fails closed.
    """
    reg_count = _effective_registered_catalog_count(registered_catalog_count)
    specs = read_json(TEMPLATE)["thresholds"]
    expected = {row["key"]: row["unit"] for row in specs}
    if len(expected) != 29 or len(specs) != len(expected):
        raise SetupError("Mẫu gốc phải có đúng 29 khóa khác nhau")
    if not isinstance(data, dict) or not isinstance(data.get("thresholds"), list):
        raise SetupError("Thiếu danh sách thresholds")
    checks = []
    if data.get("preset_source") != APPROVED_SOURCE:
        checks.append(Check("preset_source", "Lỗi", f"Cần {APPROVED_SOURCE}"))
    rows: dict[str, dict | None] = {}
    t24_entries: list[dict] = []
    for i, entry in enumerate(data["thresholds"]):
        key = entry.get("key") if isinstance(entry, dict) else None
        if not isinstance(key, str) or key not in expected:
            checks.append(Check(f"thresholds[{i}]", "Lỗi", "Khóa ngoài mẫu"))
        elif key == T24_KEY:
            t24_entries.append(entry)
        elif key in rows:
            rows[key] = None
        else:
            rows[key] = entry

    for key, unit in expected.items():
        if key == T24_KEY:
            checks.extend(_check_t24_entries(t24_entries, unit=unit, registered_catalog_count=reg_count))
            continue
        row = rows.get(key)
        if key not in rows:
            checks.append(Check(key, "Thiếu", "Chưa khai báo"))
        elif row is None:
            checks.append(Check(key, "Lỗi", "Trùng khóa"))
        elif "scope" in row:
            checks.append(Check(key, "Lỗi", "Chỉ khóa T24 safety.drill_tip_length_mm mới hỗ trợ scope.kit_ref"))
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


def _check_t24_entries(
    entries: list[dict],
    *,
    unit: str,
    registered_catalog_count: int,
) -> list[Check]:
    if not entries:
        return [Check(T24_KEY, "Thiếu", "Chưa khai báo")]
    unscoped = [row for row in entries if "scope" not in row]
    scoped = [row for row in entries if "scope" in row]
    if unscoped and scoped:
        return [
            Check(
                T24_KEY,
                "Lỗi",
                "Không được trộn dòng T24 không có scope với dòng T24 có scope.kit_ref",
            )
        ]
    if unscoped:
        if len(unscoped) > 1:
            return [Check(T24_KEY, "Lỗi", "Trùng khóa")]
        if registered_catalog_count >= 2:
            return [
                Check(
                    T24_KEY,
                    "Lỗi",
                    "Khi đăng ký >= 2 catalog, T24 bắt buộc khai báo riêng theo scope.kit_ref cho từng kit",
                )
            ]
        row = unscoped[0]
        if row.get("unit", unit) != unit:
            return [Check(T24_KEY, "Lỗi", f"Đơn vị phải là {unit}")]
        return [_check_threshold(T24_KEY, row)]

    results: list[Check] = []
    seen_kit_refs: set[str] = set()
    for row in scoped:
        try:
            kit_ref = _validate_t24_scope(row.get("scope"))
        except SetupError as exc:
            results.append(Check(T24_KEY, "Lỗi", str(exc)))
            continue
        if kit_ref in seen_kit_refs:
            results.append(Check(T24_KEY, "Lỗi", "Trùng khóa T24 cho cùng một scope.kit_ref"))
            continue
        seen_kit_refs.add(kit_ref)
        if row.get("unit", unit) != unit:
            results.append(Check(T24_KEY, "Lỗi", f"Đơn vị phải là {unit}"))
            continue
        chk = _check_threshold(T24_KEY, row)
        if chk.status == "Hợp lệ":
            results.append(Check(T24_KEY, "Hợp lệ", f"[{kit_ref}] {chk.detail}"))
        else:
            results.append(chk)
    return results


def validate_unlock(data: dict, *, registered_catalog_count: int | None = None) -> dict:
    reg_count = _effective_registered_catalog_count(registered_catalog_count)
    if not isinstance(data, dict):
        raise SetupError("Cấu hình mở khóa phải là đối tượng JSON")
    _scan_unlock_phi_f06(data)
    checks = unlock_checks(data, registered_catalog_count=reg_count)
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


def resolve_t24_for_kit(
    unlock: dict,
    kit_ref: Any,
    *,
    registered_catalog_count: int | None = None,
) -> float:
    """Resolve the independently approved T24 drill tip length (mm) for *kit_ref*.

    R-CAT3-1 & R-CAT3-2:
    - Never accepts a ``"per_catalog"`` sentinel or catalog-derived fallback.
    - Never falls back to another kit's T24 row.
    - Legacy unscoped T24 is accepted ONLY when ``registered_catalog_count <= 1``.
    - Each matched row must independently pass ``_check_threshold`` (including
      ``_validate_reviewer`` and rejecting ``SYNTHETIC*`` / AI strings).
    """
    reg_count = _effective_registered_catalog_count(registered_catalog_count)
    if type(kit_ref) is not str or not _text(kit_ref):
        raise SetupError("Thiếu kit_ref hợp lệ khi tra cứu T24")
    if kit_ref.casefold() in _FORBIDDEN_T24_SENTINELS or "synthetic" in kit_ref.casefold():
        raise SetupError("kit_ref không hợp lệ khi tra cứu T24")
    if not isinstance(unlock, dict) or not isinstance(unlock.get("thresholds"), list):
        raise SetupError("Cấu hình mở khóa không hợp lệ khi tra cứu T24")
    if unlock.get("preset_source") != APPROVED_SOURCE:
        raise SetupError(f"Cấu hình mở khóa cần preset_source = {APPROVED_SOURCE}")

    t24_rows = [
        row for row in unlock["thresholds"]
        if isinstance(row, dict) and row.get("key") == T24_KEY
    ]
    if not t24_rows:
        raise SetupError("Thiếu ngưỡng T24 safety.drill_tip_length_mm trong cấu hình mở khóa")

    unscoped = [row for row in t24_rows if "scope" not in row]
    scoped = [row for row in t24_rows if "scope" in row]
    if unscoped and scoped:
        raise SetupError("Không được trộn dòng T24 không có scope với dòng T24 có scope.kit_ref")

    if unscoped:
        if len(unscoped) != 1:
            raise SetupError("Trùng dòng T24 safety.drill_tip_length_mm")
        if reg_count >= 2:
            raise SetupError(
                "Khi đăng ký >= 2 catalog, cấm dùng dòng T24 không có scope.kit_ref; "
                "phải duyệt riêng từng kit"
            )
        row = unscoped[0]
        if row.get("unit", "mm") != "mm":
            raise SetupError("Đơn vị T24 safety.drill_tip_length_mm phải là mm")
        chk = _check_threshold(T24_KEY, row)
        if chk.status != "Hợp lệ":
            raise SetupError(f"T24 không hợp lệ: {chk.detail}")
        return row["approved_value"]

    by_kit: dict[str, dict] = {}
    for row in scoped:
        row_kit = _validate_t24_scope(row.get("scope"))
        if row_kit in by_kit:
            raise SetupError("Trùng dòng T24 cho cùng một scope.kit_ref")
        raw_val = row.get("approved_value")
        if isinstance(raw_val, str) and raw_val.strip().casefold() in _FORBIDDEN_T24_SENTINELS:
            raise SetupError("Cấm dùng chuỗi đại diện như 'per_catalog' trong dòng T24")
        raw_by = row.get("approved_by")
        if isinstance(raw_by, str) and "synthetic" in unicodedata.normalize("NFKC", raw_by).casefold():
            raise SetupError("approved_by không được mang nhãn SYNTHETIC trên dòng T24")
        by_kit[row_kit] = row

    matched = by_kit.get(kit_ref)
    if matched is None:
        raise SetupError(
            "Thiếu dòng T24 safety.drill_tip_length_mm được bác sĩ duyệt riêng cho kit đã chọn"
        )
    if matched.get("unit", "mm") != "mm":
        raise SetupError("Đơn vị T24 safety.drill_tip_length_mm phải là mm")
    chk = _check_threshold(T24_KEY, matched)
    if chk.status != "Hợp lệ":
        raise SetupError(f"T24 theo kit không hợp lệ: {chk.detail}")
    return matched["approved_value"]


def check_pair(catalog: dict, unlock: dict, *, registered_catalog_count: int | None = None) -> None:
    """Cross-check already validated documents, without deriving T24 from the kit.

    R-CAT3-1 & R-CAT3-2: resolves T24 for ``catalog["drill_kit"]["kit_ref"]`` using
    exact comparison (``!=``); rejects unscoped T24 when ``registered_catalog_count >= 2``;
    missing kit row raises ``SetupError`` with zero fallback.
    """
    reg_count = _effective_registered_catalog_count(registered_catalog_count)
    if not isinstance(catalog, dict) or not isinstance(catalog.get("drill_kit"), dict):
        raise SetupError("Thiếu drill_kit trong catalog khi đối chiếu T24")
    kit = catalog["drill_kit"]
    kit_tip = kit.get("drill_tip_length_mm")
    if _tip_error(kit_tip):
        raise SetupError("INVALID_DRILL_TIP_LENGTH: drill_kit.drill_tip_length_mm phải trong [0.05, 10] mm")
    tip = resolve_t24_for_kit(
        unlock,
        kit.get("kit_ref"),
        registered_catalog_count=reg_count,
    )
    if kit_tip != tip:
        raise SetupError("T24 safety.drill_tip_length_mm không khớp drill_kit của hãng")


def check_registry_unlock(registry: CatalogRegistry, unlock: dict) -> None:
    """Verify every registered catalog against its independent per-kit T24 row in *unlock*."""
    if not isinstance(registry, CatalogRegistry):
        raise SetupError("Cần đối tượng CatalogRegistry hợp lệ")
    if registry.count == 0:
        raise SetupError("Sổ đăng ký catalog rỗng; chưa có hệ thống hãng nào được đăng ký")
    validate_unlock(unlock, registered_catalog_count=registry.count)
    for entry in registry.entries:
        check_pair(entry.catalog, unlock, registered_catalog_count=registry.count)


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
            catalog_file: Path | None = None, unlock_file: Path | None = None,
            registered_catalog_count: int | None = None) -> list[Path]:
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

    active_registry: CatalogRegistry | None = None
    if catalog_file is None:
        active_registry = _active_registry_for_env()

    if registered_catalog_count is not None:
        reg_count = _validate_registered_catalog_count(registered_catalog_count)
        if active_registry is not None and active_registry.count > reg_count:
            reg_count = active_registry.count
    elif active_registry is not None and active_registry.count > 0:
        reg_count = active_registry.count
    else:
        reg_count = 1

    pending = []
    if catalog is not None:
        catalog = validate_catalog(catalog)
        pending.append((cat, catalog))
    elif active_registry is None and cat.exists():
        raw_cat = _read_regular_file_bytes_no_symlink(cat, label="tệp catalog cục bộ")
        catalog = validate_catalog(_parse_strict_json_bytes(raw_cat))
    elif active_registry is None and _is_symlink_or_junction(cat):
        raise SetupError("Từ chối đọc tệp catalog cục bộ đi qua liên kết tượng trưng (symlink/junction)")
    if unlock is not None:
        unlock = validate_unlock(unlock, registered_catalog_count=reg_count)
        pending.append((thresholds, unlock))
    elif thresholds.exists():
        raw_unl = _read_regular_file_bytes_no_symlink(thresholds, label="cấu hình mở khóa")
        unlock = validate_unlock(_parse_strict_json_bytes(raw_unl), registered_catalog_count=reg_count)
    elif _is_symlink_or_junction(thresholds):
        raise SetupError("Từ chối đọc cấu hình mở khóa đi qua liên kết tượng trưng (symlink/junction)")
    if unlock is not None:
        if active_registry is not None and active_registry.count > 0:
            check_registry_unlock(active_registry, unlock)
        if catalog is not None:
            check_pair(catalog, unlock, registered_catalog_count=reg_count)
    return _write_files(pending)


def save_catalog(data: dict, path: Path | None = None) -> Path:
    return install(catalog=data, catalog_file=path)[0]


def save_unlock(data: dict, path: Path | None = None) -> Path:
    return install(unlock=data, unlock_file=path)[0]


def write_templates(directory: Path) -> tuple[Path, Path]:
    """Produce blank, non-loadable worksheets, never overwrite a clinic's edits."""
    catalog = Path(directory) / "real_catalog_TEMPLATE.json"
    unlock = Path(directory) / TEMPLATE.name
    _reject_symlink_or_junction(catalog, label="tệp mẫu catalog")
    _reject_symlink_or_junction(unlock, label="tệp mẫu mở khóa")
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
