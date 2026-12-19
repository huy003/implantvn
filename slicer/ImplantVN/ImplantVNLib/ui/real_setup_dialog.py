"""Slicer/PythonQt dialog for inspecting and installing clinician-authored JSON."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ivn import clinic_intake_hardening as cih
from ivn import real_setup as setup
from ..logic import real_unlock
from ..logic.real_unlock_editor import RealUnlockEditor
from .chairside_panel import _sanitize_ui_status_text
from .mesh_io_panel import (
    IMPORT_FILTER,
    PREFLIGHT_SECTION_TITLE,
    _PREFLIGHT_CARD_STYLE,
    _PREFLIGHT_SECURITY_BLOCK_CODES,
    _PREFLIGHT_VERDICT_STYLES,
    IntakePreflightVerdict,
    _qt_combo_current_data,
    _qt_configure_compact_combo,
    _qt_connect_signal,
    _qt_safe_call,
    _qt_set_collapsed,
    _safe_candidate_line_vi,
    _safe_series_uid_hash_for_data,
    format_intake_block_verdict,
    format_ios_preflight_verdict,
    idle_preflight_verdict,
    load_ios_mesh_for_preflight,
    preflight_dicom_folder,
    preflight_dicom_headers,
    preflight_ios_mesh_arrays,
)

_DEMO_MARKER_TOKENS: Tuple[str, ...] = ("synthetic", "demo", "template", "placeholder")
_DEMO_STRICT_KEYS = frozenset(
    {
        "catalog_kind",
        "preset_source",
        "manufacturer",
        "system",
        "catalog_version",
        "labels",
        "model",
        "ref",
        "kit_ref",
    }
)
_DEMO_NOTE_KEYS = frozenset({"note", "source_note", "source"})
_DEMO_NOTE_TOKENS: Tuple[str, ...] = ("synthetic", "demo", "placeholder")
_WARNING_DEMO_VI = (
    "CẢNH BÁO: BỘ DEMO / PLACEHOLDER — CHƯA MỞ KHÓA PHÒNG KHÁM (CHỈ DÙNG NGHIÊN CỨU)"
)
_WARNING_LOCKED_VI = (
    "CẢNH BÁO: CHƯA MỞ KHÓA PHÒNG KHÁM — CẦN ĐỦ CATALOG HÃNG VÀ 29 NGƯỠNG DUYỆT"
)


@dataclass(frozen=True)
class CatalogSpecSummary:
    """Read-only pure-numeric technical summary of an implant/sleeve/kit catalog."""

    total_implants: int
    counts_by_kind: Tuple[Tuple[str, int], ...]
    diameter_range_mm: Optional[Tuple[float, float]]
    length_range_mm: Optional[Tuple[float, float]]
    apex_diameter_range_mm: Optional[Tuple[float, float]]
    sleeve_count: int
    sleeve_inner_diameter_range_mm: Optional[Tuple[float, float]]
    sleeve_outer_diameter_range_mm: Optional[Tuple[float, float]]
    sleeve_height_range_mm: Optional[Tuple[float, float]]
    sleeve_offset_range_mm: Optional[Tuple[float, float]]
    sleeve_wall_range_mm: Optional[Tuple[float, float]]
    sleeve_seat_diameter_range_mm: Optional[Tuple[float, float]]
    sleeve_seat_shoulder_range_mm: Optional[Tuple[float, float]]
    sleeve_lip_count: int
    sleeve_lip_height_range_mm: Optional[Tuple[float, float]]
    kit_count: int
    drill_tip_length_range_mm: Optional[Tuple[float, float]]
    drill_lengths_mm: Tuple[float, ...]
    handpiece_range_mm: Optional[Tuple[float, float]]
    is_demo_or_placeholder: bool
    clinic_unlocked: bool
    warning_badge_vi: str
    invalid_item_count: int = 0

    @property
    def counts_by_kind_dict(self) -> Dict[str, int]:
        return dict(self.counts_by_kind)

    def format_summary_vi(self) -> str:
        """Render pure numeric technical metrics in Vietnamese without fabricating vendor specs."""
        lines: List[str] = []
        if self.warning_badge_vi:
            lines.append(self.warning_badge_vi)
        if self.total_implants == 0:
            lines.append("Implant: 0 trụ hợp lệ (chưa có dữ liệu kích thước).")
        else:
            kind_str = " · ".join(f"{kind}: {count}" for kind, count in self.counts_by_kind)
            lines.append(f"Implant: {self.total_implants} trụ ({kind_str})")
            diam = _fmt_range_mm(self.diameter_range_mm)
            length = _fmt_range_mm(self.length_range_mm)
            dim_line = f"Kích thước trụ: Ø {diam} · L {length}"
            if self.apex_diameter_range_mm is not None:
                dim_line += f" · Ø chóp {_fmt_range_mm(self.apex_diameter_range_mm)}"
            lines.append(dim_line)

        if self.sleeve_count == 0:
            lines.append("Sleeve / Seat / Wall: Chưa có thông số sleeve trong catalog.")
        else:
            parts = [
                f"{self.sleeve_count} ống",
                f"ID {_fmt_range_mm(self.sleeve_inner_diameter_range_mm)}",
                f"OD {_fmt_range_mm(self.sleeve_outer_diameter_range_mm)}",
                f"H {_fmt_range_mm(self.sleeve_height_range_mm)}",
                f"Offset/Seat {_fmt_range_mm(self.sleeve_offset_range_mm)}",
                f"Wall {_fmt_range_mm(self.sleeve_wall_range_mm)}",
            ]
            if self.sleeve_seat_diameter_range_mm is not None:
                parts.append(f"Seat Ø {_fmt_range_mm(self.sleeve_seat_diameter_range_mm)}")
            if self.sleeve_seat_shoulder_range_mm is not None:
                parts.append(f"Vai {_fmt_range_mm(self.sleeve_seat_shoulder_range_mm)}")
            if self.sleeve_lip_count > 0:
                parts.append(f"Lip {self.sleeve_lip_count} ({_fmt_range_mm(self.sleeve_lip_height_range_mm)})")
            lines.append("Sleeve / Seat / Wall: " + " · ".join(parts))

        if self.kit_count == 0:
            lines.append("Kit khoan: Chưa khai báo thông số kit khoan.")
        else:
            kit_parts = [
                f"{self.kit_count} bộ",
                f"Đầu mũi {_fmt_range_mm(self.drill_tip_length_range_mm)}",
            ]
            if self.drill_lengths_mm:
                lengths_txt = ", ".join(f"{val:g}" for val in self.drill_lengths_mm)
                kit_parts.append(f"Chiều dài mũi: {lengths_txt} mm")
            if self.handpiece_range_mm is not None:
                kit_parts.append(f"Tay khoan {_fmt_range_mm(self.handpiece_range_mm)}")
            lines.append("Kit khoan: " + " · ".join(kit_parts))

        if self.invalid_item_count > 0:
            lines.append(f"Mục không hợp lệ/bỏ qua: {self.invalid_item_count}")
        return "\n".join(lines)


def _fmt_range_mm(bounds: Optional[Tuple[float, float]]) -> str:
    if bounds is None:
        return "—"
    lo, hi = bounds
    return f"{lo:g} mm" if lo == hi else f"{lo:g}–{hi:g} mm"


def _strict_finite_float(value: Any, *, allow_zero: bool = False) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        num = float(value)
    except OverflowError:
        return None
    if not math.isfinite(num):
        return None
    if allow_zero:
        return num if num >= 0.0 else None
    return num if num > 0.0 else None


def _range_of(values: Sequence[float]) -> Optional[Tuple[float, float]]:
    if not values:
        return None
    return (float(min(values)), float(max(values)))


def _has_demo_marker(
    value: Any,
    _depth: int = 0,
    _strict_key: bool = False,
    _note_key: bool = False,
) -> bool:
    if _depth > 8 or value is None:
        return False
    if isinstance(value, str):
        low = str.__str__(value).casefold()
        if "synthetic" in low:
            return True
        if _strict_key:
            return any(tok in low for tok in _DEMO_MARKER_TOKENS)
        if _note_key:
            return any(tok in low for tok in _DEMO_NOTE_TOKENS)
        return False
    if isinstance(value, Mapping):
        if value.get("not_real_clinical_products", False) not in (False, None):
            return True
        for k, v in value.items():
            key_str = str.__str__(k) if isinstance(k, str) else ""
            if _has_demo_marker(
                v,
                _depth + 1,
                _strict_key=(key_str in _DEMO_STRICT_KEYS),
                _note_key=(key_str in _DEMO_NOTE_KEYS),
            ):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(
            _has_demo_marker(elem, _depth + 1, _strict_key=_strict_key, _note_key=_note_key)
            for elem in value
        )
    return False


def _clean_kind_token(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    tok = str.__str__(raw).strip().lower()
    if not tok or len(tok) > 24:
        return None
    if not (tok[0].isascii() and tok[0].isalpha()):
        return None
    if not all(ch.isascii() and (ch.isalnum() or ch in ("_", "-")) for ch in tok):
        return None
    return tok


def _extract_item_field(item: Any, field: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(field)
    return getattr(item, field, None)


def summarize_catalog_specs(
    catalog: Any,
    *,
    clinic_unlocked: Optional[bool] = None,
) -> CatalogSpecSummary:
    """Summarize implant/sleeve/kit numeric specs strictly read-only without fabricating data.

    Accepts ``None``, a raw catalog JSON ``Mapping`` (clinic, template, or demo),
    or a read-only ``Sequence`` of ``CatalogItem`` / dict entries. Never mutates
    *catalog* and never relaxes clinic unlock gates.
    """
    if catalog is None or (isinstance(catalog, Mapping) and len(catalog) == 0):
        return CatalogSpecSummary(
            total_implants=0,
            counts_by_kind=(),
            diameter_range_mm=None,
            length_range_mm=None,
            apex_diameter_range_mm=None,
            sleeve_count=0,
            sleeve_inner_diameter_range_mm=None,
            sleeve_outer_diameter_range_mm=None,
            sleeve_height_range_mm=None,
            sleeve_offset_range_mm=None,
            sleeve_wall_range_mm=None,
            sleeve_seat_diameter_range_mm=None,
            sleeve_seat_shoulder_range_mm=None,
            sleeve_lip_count=0,
            sleeve_lip_height_range_mm=None,
            kit_count=0,
            drill_tip_length_range_mm=None,
            drill_lengths_mm=(),
            handpiece_range_mm=None,
            is_demo_or_placeholder=True,
            clinic_unlocked=False,
            warning_badge_vi=_WARNING_DEMO_VI,
            invalid_item_count=0,
        )

    is_mapping = isinstance(catalog, Mapping)
    is_seq = isinstance(catalog, Sequence) and not isinstance(catalog, (str, bytes, bytearray))
    if not is_mapping and not is_seq:
        return summarize_catalog_specs(None, clinic_unlocked=False)

    raw_items: Any = catalog.get("items") if is_mapping else catalog
    items_list = list(raw_items) if isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes)) else []

    counts: Dict[str, int] = {}
    diameters: List[float] = []
    lengths: List[float] = []
    apexes: List[float] = []
    invalid_count = 0
    item_demo_hit = False

    for entry in items_list:
        if entry is None:
            invalid_count += 1
            continue
        if isinstance(entry, Mapping):
            if _has_demo_marker(entry):
                item_demo_hit = True
        else:
            for attr in ("manufacturer", "model", "ref"):
                if _has_demo_marker(getattr(entry, attr, None), _strict_key=True):
                    item_demo_hit = True
        d_val = _strict_finite_float(_extract_item_field(entry, "diameter_mm"))
        l_val = _strict_finite_float(_extract_item_field(entry, "length_mm"))
        if d_val is None or l_val is None:
            invalid_count += 1
            continue
        raw_kind = _extract_item_field(entry, "implant_kind")
        if raw_kind is None or (isinstance(raw_kind, str) and not str.__str__(raw_kind).strip()):
            raw_kind = _extract_item_field(entry, "kind")
        kind = _clean_kind_token(raw_kind) or "custom"
        counts[kind] = counts.get(kind, 0) + 1
        diameters.append(d_val)
        lengths.append(l_val)
        apex_val = _strict_finite_float(_extract_item_field(entry, "apex_diameter_mm"))
        if apex_val is not None:
            apexes.append(apex_val)

    total_implants = sum(counts.values())

    raw_components = catalog.get("components") if is_mapping else None
    comp_list = (
        list(raw_components)
        if isinstance(raw_components, Sequence) and not isinstance(raw_components, (str, bytes))
        else []
    )

    sleeve_count = 0
    sleeve_ids: List[float] = []
    sleeve_ods: List[float] = []
    sleeve_heights: List[float] = []
    sleeve_offsets: List[float] = []
    sleeve_walls: List[float] = []
    seat_diameters: List[float] = []
    seat_shoulders: List[float] = []
    lip_count = 0
    lip_heights: List[float] = []

    for comp in comp_list:
        if not isinstance(comp, Mapping):
            continue
        comp_kind = comp.get("component")
        if not isinstance(comp_kind, str):
            continue
        if str.__str__(comp_kind).strip().lower() not in ("sleeve", "drill_sleeve"):
            continue
        inner = _strict_finite_float(comp.get("inner_diameter_mm"))
        outer = _strict_finite_float(comp.get("outer_diameter_mm"))
        height = _strict_finite_float(comp.get("height_mm"))
        offset = _strict_finite_float(comp.get("offset_mm"), allow_zero=True)
        if inner is None and outer is None and height is None and offset is None:
            invalid_count += 1
            continue
        if inner is not None and outer is not None and outer <= inner:
            invalid_count += 1
            continue
        sleeve_count += 1
        if inner is not None:
            sleeve_ids.append(inner)
        if outer is not None:
            sleeve_ods.append(outer)
        if height is not None:
            sleeve_heights.append(height)
        if offset is not None:
            sleeve_offsets.append(offset)
        explicit_wall = (
            _strict_finite_float(comp.get("wall_mm"))
            or _strict_finite_float(comp.get("wall_thickness_mm"))
            or _strict_finite_float(comp.get("sw_tube_wall_mm"))
        )
        if explicit_wall is not None:
            sleeve_walls.append(explicit_wall)
        elif inner is not None and outer is not None and outer > inner:
            sleeve_walls.append(round((outer - inner) / 2.0, 6))

        seat_diam = _strict_finite_float(comp.get("seat_diameter_mm"))
        seat_shoulder = _strict_finite_float(comp.get("seat_shoulder_mm"), allow_zero=True)
        seat_obj = comp.get("seat")
        if isinstance(seat_obj, Mapping):
            if seat_diam is None:
                seat_diam = _strict_finite_float(seat_obj.get("seat_diameter_mm"))
            if seat_shoulder is None:
                seat_shoulder = _strict_finite_float(
                    seat_obj.get("shoulder_from_bottom_mm"), allow_zero=True
                )
        if seat_diam is not None:
            seat_diameters.append(seat_diam)
        if seat_shoulder is not None:
            seat_shoulders.append(seat_shoulder)

        lip_obj = comp.get("lip")
        if isinstance(lip_obj, Mapping):
            lip_h = _strict_finite_float(lip_obj.get("height_mm"))
            lip_d = _strict_finite_float(lip_obj.get("diameter_mm"))
            if lip_h is not None and lip_d is not None and (outer is None or lip_d > outer):
                lip_count += 1
                lip_heights.append(lip_h)

    kits_raw: List[Mapping[str, Any]] = []
    if is_mapping:
        single_kit = catalog.get("drill_kit")
        if isinstance(single_kit, Mapping):
            kits_raw.append(single_kit)
        multi_kits = catalog.get("drill_kits")
        if isinstance(multi_kits, Sequence) and not isinstance(multi_kits, (str, bytes)):
            kits_raw.extend(k for k in multi_kits if isinstance(k, Mapping))

    kit_count = 0
    tip_lengths: List[float] = []
    drill_lengths_set = set()
    hp_vals: List[float] = []
    kit_demo_hit = False

    for kit in kits_raw:
        if _has_demo_marker(kit):
            kit_demo_hit = True
        tip = _strict_finite_float(kit.get("drill_tip_length_mm"), allow_zero=True)
        lengths_raw = kit.get("available_drill_lengths_mm")
        valid_lengths: List[float] = []
        if isinstance(lengths_raw, Sequence) and not isinstance(lengths_raw, (str, bytes)):
            for lv in lengths_raw:
                fv = _strict_finite_float(lv)
                if fv is not None:
                    valid_lengths.append(fv)
        hp = kit.get("handpiece")
        hp_short = _strict_finite_float(hp.get("short_mm")) if isinstance(hp, Mapping) else None
        hp_long = _strict_finite_float(hp.get("long_mm")) if isinstance(hp, Mapping) else None
        valid_hp = hp_short is not None and hp_long is not None and hp_short < hp_long
        if tip is None and not valid_lengths and not valid_hp:
            continue
        kit_count += 1
        if tip is not None:
            tip_lengths.append(tip)
        for fv in valid_lengths:
            drill_lengths_set.add(fv)
        if valid_hp:
            hp_vals.append(hp_short)  # type: ignore[arg-type]
            hp_vals.append(hp_long)  # type: ignore[arg-type]

    has_provenance = False
    if is_mapping:
        has_provenance = (
            catalog.get("units") == "mm"
            and all(
                isinstance(catalog.get(k), str) and bool(str.__str__(catalog.get(k)).strip())
                for k in ("manufacturer", "system", "source_note", "catalog_version")
            )
        )

    is_demo_or_placeholder = (
        total_implants == 0
        or item_demo_hit
        or kit_demo_hit
        or (is_mapping and _has_demo_marker(catalog))
        or (is_mapping and not has_provenance)
    )
    has_complete_clinic_spec = (
        is_mapping
        and not is_demo_or_placeholder
        and has_provenance
        and total_implants > 0
        and sleeve_count > 0
        and kit_count > 0
    )
    effective_unlocked = bool(clinic_unlocked is True and has_complete_clinic_spec)
    if is_demo_or_placeholder:
        warning_badge_vi = _WARNING_DEMO_VI
    elif not effective_unlocked:
        warning_badge_vi = _WARNING_LOCKED_VI
    else:
        warning_badge_vi = ""

    return CatalogSpecSummary(
        total_implants=total_implants,
        counts_by_kind=tuple(sorted(counts.items())),
        diameter_range_mm=_range_of(diameters),
        length_range_mm=_range_of(lengths),
        apex_diameter_range_mm=_range_of(apexes),
        sleeve_count=sleeve_count,
        sleeve_inner_diameter_range_mm=_range_of(sleeve_ids),
        sleeve_outer_diameter_range_mm=_range_of(sleeve_ods),
        sleeve_height_range_mm=_range_of(sleeve_heights),
        sleeve_offset_range_mm=_range_of(sleeve_offsets),
        sleeve_wall_range_mm=_range_of(sleeve_walls),
        sleeve_seat_diameter_range_mm=_range_of(seat_diameters),
        sleeve_seat_shoulder_range_mm=_range_of(seat_shoulders),
        sleeve_lip_count=lip_count,
        sleeve_lip_height_range_mm=_range_of(lip_heights),
        kit_count=kit_count,
        drill_tip_length_range_mm=_range_of(tip_lengths),
        drill_lengths_mm=tuple(sorted(drill_lengths_set)),
        handpiece_range_mm=_range_of(hp_vals),
        is_demo_or_placeholder=is_demo_or_placeholder,
        clinic_unlocked=effective_unlocked,
        warning_badge_vi=warning_badge_vi,
        invalid_item_count=invalid_count,
    )


@dataclass(frozen=True)
class RegisteredCatalogRow:
    """Read-only display row for one locally registered vendor catalog system."""

    kit_ref: str
    manufacturer: str
    system: str
    catalog_version: str
    drill_tip_length_mm: Optional[float]
    provenance_revision: str = ""
    provenance_pdf_sha256_prefix: str = ""
    file_sha256_prefix: str = ""
    is_active: bool = False

    def format_line_vi(self) -> str:
        parts = [
            f"{self.manufacturer} · {self.system}",
            f"Kit {self.kit_ref}",
            f"v{self.catalog_version}",
        ]
        if self.drill_tip_length_mm is not None:
            parts.append(f"T24 {self.drill_tip_length_mm:g} mm")
        if self.provenance_revision:
            parts.append(f"rev {self.provenance_revision}")
        if self.provenance_pdf_sha256_prefix:
            parts.append(f"PDF {self.provenance_pdf_sha256_prefix}")
        elif self.file_sha256_prefix:
            parts.append(f"SHA {self.file_sha256_prefix}")
        return " · ".join(parts)


@dataclass(frozen=True)
class CatalogRegistrySummary:
    """Read-only summary of all locally registered vendor catalog systems."""

    entries: Tuple[RegisteredCatalogRow, ...]
    active_kit_ref: Optional[str]
    source_kind: str
    error_vi: str = ""

    def format_summary_vi(self) -> str:
        if self.error_vi:
            return f"Sổ đăng ký catalog cục bộ: LỖI — {self.error_vi}"
        if not self.entries:
            return "Sổ đăng ký catalog cục bộ: Chưa đăng ký hệ thống hãng nào (0 catalog)."
        header = f"Sổ đăng ký catalog cục bộ ({len(self.entries)} hệ thống hãng)"
        if len(self.entries) >= 2:
            header += " · T24 bắt buộc duyệt riêng theo scope.kit_ref"
        lines = [header + ":"]
        for row in self.entries:
            marker = "[Đang chọn] " if row.is_active else ""
            lines.append(f"- {marker}{row.format_line_vi()}")
        return "\n".join(lines)


def _clean_registry_token(raw: Any, fallback: str = "") -> str:
    if not isinstance(raw, str):
        return fallback
    text = raw.strip()
    if not text:
        return fallback
    return _sanitize_ui_status_text(text)


def summarize_catalog_registry(
    registry: Any = None,
    *,
    registry_file: Optional[Path] = None,
    catalog_file: Optional[Path] = None,
    selected_kit_ref: Optional[str] = None,
) -> CatalogRegistrySummary:
    """Summarize locally registered vendor catalogs without leaking host paths or relaxing gates."""
    loaded: Any = registry
    if loaded is None:
        try:
            loaded = setup.load_catalog_registry(
                registry_file=registry_file,
                catalog_file=catalog_file,
            )
        except (setup.SetupError, OSError) as exc:
            return CatalogRegistrySummary(
                entries=(),
                active_kit_ref=None,
                source_kind="error",
                error_vi=_sanitize_ui_status_text(str(exc)),
            )
    if not isinstance(loaded, setup.CatalogRegistry):
        return CatalogRegistrySummary(
            entries=(),
            active_kit_ref=None,
            source_kind="error",
            error_vi="Đối tượng sổ đăng ký catalog không hợp lệ",
        )
    active_ref = selected_kit_ref if selected_kit_ref in loaded.by_kit_ref else loaded.active_kit_ref
    rows: List[RegisteredCatalogRow] = []
    for entry in loaded.entries:
        kit_obj = entry.catalog.get("drill_kit") if isinstance(entry.catalog, Mapping) else None
        tip = _strict_finite_float(kit_obj.get("drill_tip_length_mm")) if isinstance(kit_obj, Mapping) else None
        raw_pdf_sha = entry.provenance_pdf_sha256.lower() if isinstance(entry.provenance_pdf_sha256, str) else ""
        pdf_prefix = raw_pdf_sha[:12] if setup._SHA256_HEX_RE.fullmatch(raw_pdf_sha) else ""
        raw_file_sha = entry.sha256.lower() if isinstance(entry.sha256, str) else ""
        file_prefix = raw_file_sha[:12] if setup._SHA256_HEX_RE.fullmatch(raw_file_sha) else ""
        rows.append(
            RegisteredCatalogRow(
                kit_ref=_clean_registry_token(entry.kit_ref, "UNKNOWN"),
                manufacturer=_clean_registry_token(entry.manufacturer, "UNKNOWN"),
                system=_clean_registry_token(entry.system, "UNKNOWN"),
                catalog_version=_clean_registry_token(entry.catalog_version, "—"),
                drill_tip_length_mm=tip,
                provenance_revision=_clean_registry_token(entry.provenance_revision, ""),
                provenance_pdf_sha256_prefix=pdf_prefix,
                file_sha256_prefix=file_prefix,
                is_active=(entry.kit_ref == active_ref),
            )
        )
    return CatalogRegistrySummary(
        entries=tuple(rows),
        active_kit_ref=active_ref,
        source_kind=loaded.source_kind,
        error_vi="",
    )


class RealSetupDialog:
    def __init__(self, parent=None) -> None:
        import qt

        self.editor = RealUnlockEditor()
        self.widget = qt.QDialog(parent)
        self.widget.setWindowTitle("Thiết lập catalog và mở khóa ca thật")
        self.widget.setModal(True)
        self.widget.resize(850, 640)
        layout = qt.QVBoxLayout(self.widget)
        warning = qt.QLabel(setup.WARNING)
        warning.setStyleSheet("font-weight:bold; color:#a34400; background:#fff2d8; padding:6px;")
        layout.addWidget(warning)
        help_text = qt.QLabel(
            "Chọn catalog có nguồn hãng và bản sao đã được bác sĩ duyệt. Mỗi mục cần approved_value "
            "và approved_at (ISO). Chỉ dùng preset_source = REAL_CASE_UNLOCK_APPROVED sau khi duyệt. "
            "Đề xuất không được tính. Không dùng để điều trị.")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.selected_registry_kit_ref: Optional[str] = None
        self.last_registry_summary: Optional[CatalogRegistrySummary] = None
        self._last_registry: Optional[setup.CatalogRegistry] = None
        self._registry_catalogs: Dict[str, dict] = {}
        self.registry_selector: Any = None
        combo_cls = getattr(qt, "QComboBox", None)
        if combo_cls is not None:
            reg_row = qt.QHBoxLayout()
            reg_lbl = qt.QLabel("Hệ thống catalog đã đăng ký:")
            reg_lbl.setTextFormat(qt.Qt.PlainText)
            reg_row.addWidget(reg_lbl)
            self.registry_selector = combo_cls()
            self.registry_selector.setObjectName("ivnCatalogRegistrySelector")
            changed_sig = getattr(self.registry_selector, "currentIndexChanged", None)
            if changed_sig is not None and hasattr(changed_sig, "connect"):
                changed_sig.connect(self._on_registry_index_changed)
            reg_row.addWidget(self.registry_selector, 1)
            layout.addLayout(reg_row)
        self.registry_summary = qt.QLabel()
        self.registry_summary.setObjectName("ivnCatalogRegistrySummary")
        self.registry_summary.setTextFormat(qt.Qt.PlainText)
        self.registry_summary.setWordWrap(True)
        self.registry_summary.setStyleSheet(
            "font-size:11px; padding:6px; border:1px solid #cbd5e1; border-radius:4px; background:#f8fafc;"
        )
        layout.addWidget(self.registry_summary)
        self.files = {}
        for key, label in (("catalog", "Chọn catalog và kit…"), ("unlock", "Chọn 29 ngưỡng…")):
            row = qt.QHBoxLayout()
            button = qt.QPushButton(label)
            button.clicked.connect(lambda _checked=False, name=key: self._choose(name))
            row.addWidget(button)
            self.files[key] = qt.QLabel()
            self.files[key].setTextFormat(qt.Qt.PlainText)
            row.addWidget(self.files[key], 1)
            layout.addLayout(row)
        self.catalog_warning_badge = qt.QLabel()
        self.catalog_warning_badge.setObjectName("ivnCatalogWarningBadge")
        self.catalog_warning_badge.setTextFormat(qt.Qt.PlainText)
        self.catalog_warning_badge.setWordWrap(True)
        self.catalog_warning_badge.setStyleSheet(
            "font-weight:bold; color:#ffffff; background:#991b1b; padding:5px 8px; border-radius:4px;"
        )
        layout.addWidget(self.catalog_warning_badge)
        self.catalog_summary = qt.QLabel()
        self.catalog_summary.setObjectName("ivnCatalogSpecSummary")
        self.catalog_summary.setTextFormat(qt.Qt.PlainText)
        self.catalog_summary.setWordWrap(True)
        self.catalog_summary.setStyleSheet(
            "font-size:11px; padding:6px; border:1px solid #cbd5e1; border-radius:4px;"
        )
        layout.addWidget(self.catalog_summary)
        self.last_catalog_summary: Optional[CatalogSpecSummary] = None
        self.table = qt.QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Mục", "Trạng thái", "Chi tiết kiểm tra"])
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.setColumnWidth(0, 328)
        self.table.setColumnWidth(1, 95)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)
        self.status = qt.QLabel()
        self.status.setTextFormat(qt.Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._init_preflight_state()
        self._build_preflight_section(layout, qt)
        footer = qt.QHBoxLayout()
        templates = qt.QPushButton("Tạo hai file mẫu…")
        templates.clicked.connect(self._templates)
        footer.addWidget(templates)
        footer.addStretch(1)
        self.save_button = qt.QPushButton("Lưu cấu hình cục bộ…")
        self.save_button.clicked.connect(self._save)
        footer.addWidget(self.save_button)
        close = qt.QPushButton("Đóng")
        close.clicked.connect(self.widget.reject)
        footer.addWidget(close)
        layout.addLayout(footer)
        self.refresh()

    def _init_preflight_state(self) -> None:
        self.preflight_dicom_provider: Optional[Callable[[], Optional[str]]] = None
        self.preflight_ios_provider: Optional[Callable[[], Optional[str]]] = None
        self.preflight_expanded: bool = False
        self.last_preflight_verdict: Optional[IntakePreflightVerdict] = idle_preflight_verdict()
        self.last_cbct_preflight: Optional[cih.CbctSeriesPreflightReport] = None
        self.last_ios_preflight: Optional[cih.IosPreflightReport] = None
        self.last_repaired_mesh: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._preflight_preview: Optional[Tuple[cih.IosPreflightReport, np.ndarray, np.ndarray]] = None
        self._preflight_series_headers: Optional[List[cih.DicomSliceHeader]] = None
        self._preflight_series_candidates: Tuple[Any, ...] = ()
        self._preflight_selected_series_hash: Optional[str] = None
        self._preflight_repaired_applied: bool = False
        self.preflight_box: Any = None
        self.preflight_toggle_button: Any = None
        self.preflight_body: Any = None
        self.preflight_badge_label: Any = None
        self.preflight_summary_label: Any = None
        self.preflight_dicom_button: Any = None
        self.preflight_series_combo: Any = None
        self.preflight_ios_button: Any = None
        self.preflight_apply_repair_button: Any = None
        self.preflight_revert_repair_button: Any = None

    def _build_preflight_section(self, layout: Any, qt: Any) -> None:
        """Build default-collapsed, 374px wrap-safe CBCT/IOS preflight card without relaxing gates."""
        try:
            import ctk  # type: ignore
        except ImportError:
            ctk = None  # type: ignore

        body_widgets: List[Any] = []
        if ctk is not None and hasattr(ctk, "ctkCollapsibleButton"):
            pf_box = ctk.ctkCollapsibleButton()
            pf_box.text = PREFLIGHT_SECTION_TITLE
            _qt_set_collapsed(pf_box, True)
            _qt_connect_signal(pf_box, "toggled", lambda checked=False: self.set_preflight_expanded(bool(checked)))
            body_lay = qt.QVBoxLayout(pf_box)
            self.preflight_box = pf_box
            self.preflight_body = pf_box
            layout.addWidget(pf_box)
        elif hasattr(qt, "QGroupBox"):
            pf_box = qt.QGroupBox(PREFLIGHT_SECTION_TITLE)
            if callable(getattr(pf_box, "setCheckable", None)):
                pf_box.setCheckable(True)
            _qt_set_collapsed(pf_box, True)
            _qt_connect_signal(pf_box, "toggled", lambda checked=False: self.set_preflight_expanded(bool(checked)))
            outer_lay = qt.QVBoxLayout(pf_box)
            body = qt.QWidget(pf_box) if hasattr(qt, "QWidget") else None
            if body is not None:
                body.setVisible(False)
                outer_lay.addWidget(body)
                body_lay = qt.QVBoxLayout(body)
                self.preflight_body = body
            else:
                body_lay = outer_lay
                self.preflight_body = pf_box
            self.preflight_box = pf_box
            layout.addWidget(pf_box)
        else:
            toggle = qt.QPushButton(f"▸ {PREFLIGHT_SECTION_TITLE}")
            if callable(getattr(toggle, "setObjectName", None)):
                toggle.setObjectName("ivnPreflightToggleButton")
            _qt_connect_signal(
                toggle,
                "clicked",
                lambda _c=False: self.set_preflight_expanded(not bool(getattr(self, "preflight_expanded", False))),
            )
            layout.addWidget(toggle)
            self.preflight_toggle_button = toggle
            self.preflight_box = toggle
            body_lay = layout
            self.preflight_body = None

        self.preflight_badge_label = qt.QLabel()
        self.preflight_badge_label.setObjectName("ivnPreflightVerdictBadge")
        self.preflight_badge_label.setTextFormat(qt.Qt.PlainText)
        self.preflight_badge_label.setWordWrap(True)
        body_lay.addWidget(self.preflight_badge_label)
        body_widgets.append(self.preflight_badge_label)

        self.preflight_dicom_button = qt.QPushButton("Kiểm tra DICOM (CBCT)…")
        self.preflight_dicom_button.setObjectName("ivnPreflightDicomBtn")
        _qt_connect_signal(self.preflight_dicom_button, "clicked", lambda _c=False: self.run_dicom_preflight())
        body_lay.addWidget(self.preflight_dicom_button)
        body_widgets.append(self.preflight_dicom_button)

        combo_cls = getattr(qt, "QComboBox", None)
        if combo_cls is not None:
            self.preflight_series_combo = combo_cls()
            self.preflight_series_combo.setObjectName("ivnPreflightSeriesCombo")
            _qt_configure_compact_combo(self.preflight_series_combo, qt)
            self.preflight_series_combo.setVisible(False)
            _qt_connect_signal(self.preflight_series_combo, "currentIndexChanged", self._on_preflight_series_changed)
            body_lay.addWidget(self.preflight_series_combo)
            body_widgets.append(self.preflight_series_combo)

        self.preflight_ios_button = qt.QPushButton("Kiểm tra và xem trước sửa IOS…")
        self.preflight_ios_button.setObjectName("ivnPreflightIosBtn")
        _qt_connect_signal(self.preflight_ios_button, "clicked", lambda _c=False: self.run_ios_preflight_file())
        body_lay.addWidget(self.preflight_ios_button)
        body_widgets.append(self.preflight_ios_button)

        self.preflight_apply_repair_button = qt.QPushButton("Áp dụng bản sửa (không phá hủy)")
        self.preflight_apply_repair_button.setObjectName("ivnPreflightApplyBtn")
        self.preflight_apply_repair_button.setEnabled(False)
        _qt_connect_signal(
            self.preflight_apply_repair_button,
            "clicked",
            lambda _c=False: self.apply_ios_repair_preview(),
        )
        body_lay.addWidget(self.preflight_apply_repair_button)
        body_widgets.append(self.preflight_apply_repair_button)

        self.preflight_revert_repair_button = qt.QPushButton("Xóa bản xem trước")
        self.preflight_revert_repair_button.setObjectName("ivnPreflightRevertBtn")
        self.preflight_revert_repair_button.setEnabled(False)
        _qt_connect_signal(
            self.preflight_revert_repair_button,
            "clicked",
            lambda _c=False: self.clear_preflight(),
        )
        body_lay.addWidget(self.preflight_revert_repair_button)
        body_widgets.append(self.preflight_revert_repair_button)

        self.preflight_summary_label = qt.QLabel()
        self.preflight_summary_label.setObjectName("ivnPreflightSummary")
        self.preflight_summary_label.setTextFormat(qt.Qt.PlainText)
        self.preflight_summary_label.setWordWrap(True)
        self.preflight_summary_label.setStyleSheet(_PREFLIGHT_CARD_STYLE)
        body_lay.addWidget(self.preflight_summary_label)
        body_widgets.append(self.preflight_summary_label)

        self._preflight_inline_widgets = tuple(body_widgets) if self.preflight_body is None else ()
        if self._preflight_inline_widgets:
            for w in self._preflight_inline_widgets:
                if callable(getattr(w, "setVisible", None)):
                    w.setVisible(False)
        self._sync_preflight_view()

    def set_preflight_expanded(self, expanded: bool) -> None:
        self.preflight_expanded = bool(expanded)
        pf_box = getattr(self, "preflight_box", None)
        toggle = getattr(self, "preflight_toggle_button", None)
        body = getattr(self, "preflight_body", None)
        if toggle is not None:
            glyph = "▾" if self.preflight_expanded else "▸"
            _qt_safe_call(toggle, "setText", f"{glyph} {PREFLIGHT_SECTION_TITLE}")
        elif pf_box is not None:
            _qt_set_collapsed(pf_box, not self.preflight_expanded)
        if body is not None and body is not pf_box:
            _qt_safe_call(body, "setVisible", self.preflight_expanded)
        inline_ws = getattr(self, "_preflight_inline_widgets", ())
        for w in inline_ws:
            if w is getattr(self, "preflight_series_combo", None):
                show_combo = self.preflight_expanded and len(getattr(self, "_preflight_series_candidates", ())) >= 2
                _qt_safe_call(w, "setVisible", show_combo)
            else:
                _qt_safe_call(w, "setVisible", self.preflight_expanded)

    def _sync_preflight_view(self) -> None:
        badge = getattr(self, "preflight_badge_label", None)
        summary = getattr(self, "preflight_summary_label", None)
        if badge is None and summary is None:
            return
        verdict = getattr(self, "last_preflight_verdict", None) or idle_preflight_verdict()
        if badge is not None:
            _qt_safe_call(badge, "setText", verdict.format_badge_text())
            _qt_safe_call(
                badge,
                "setStyleSheet",
                _PREFLIGHT_VERDICT_STYLES.get(verdict.verdict, _PREFLIGHT_VERDICT_STYLES["BLOCK"]),
            )
        if summary is not None:
            _qt_safe_call(summary, "setText", verdict.format_card_text())

        cands = tuple(getattr(self, "_preflight_series_candidates", ()) or ())
        selected_hash = getattr(self, "_preflight_selected_series_hash", None)
        combo = getattr(self, "preflight_series_combo", None)
        if combo is not None:
            show_combo = len(cands) >= 2 and (
                getattr(self, "preflight_body", None) is not None or bool(getattr(self, "preflight_expanded", False))
            )
            _qt_safe_call(combo, "blockSignals", True)
            try:
                _qt_safe_call(combo, "clear")
                active_idx = -1
                if len(cands) >= 2:
                    for idx, cand in enumerate(cands):
                        uh = _safe_series_uid_hash_for_data(getattr(cand, "series_uid_hash", None))
                        label = _safe_candidate_line_vi(cand, selected_hash=selected_hash)
                        _qt_safe_call(combo, "addItem", label, uh)
                        if uh and uh == selected_hash:
                            active_idx = idx
                _qt_safe_call(combo, "setCurrentIndex", active_idx)
                _qt_safe_call(combo, "setVisible", show_combo)
            finally:
                _qt_safe_call(combo, "blockSignals", False)

        apply_btn = getattr(self, "preflight_apply_repair_button", None)
        if apply_btn is not None:
            _qt_safe_call(apply_btn, "setEnabled", getattr(self, "_preflight_preview", None) is not None)
        revert_btn = getattr(self, "preflight_revert_repair_button", None)
        if revert_btn is not None:
            has_any = (
                getattr(self, "_preflight_preview", None) is not None
                or getattr(self, "last_repaired_mesh", None) is not None
                or verdict.verdict != "IDLE"
            )
            _qt_safe_call(revert_btn, "setEnabled", has_any)

    def _on_preflight_series_changed(self, _index: int = -1) -> None:
        combo = getattr(self, "preflight_series_combo", None)
        if combo is None:
            return
        uh = _qt_combo_current_data(combo, None)
        if isinstance(uh, str) and uh and uh != getattr(self, "_preflight_selected_series_hash", None):
            self.select_preflight_series(uh)

    def select_preflight_series(self, series_uid_hash: str) -> Optional[IntakePreflightVerdict]:
        """Explicitly select a DICOM series candidate hash and re-audit (never auto-unlocks)."""
        headers = getattr(self, "_preflight_series_headers", None)
        cands = getattr(self, "_preflight_series_candidates", ())
        if not headers:
            return None
        valid_hashes = {getattr(c, "series_uid_hash", None) for c in cands}
        if not isinstance(series_uid_hash, str) or series_uid_hash not in valid_hashes:
            return None
        self._preflight_selected_series_hash = series_uid_hash
        verdict, report = preflight_dicom_headers(headers, selected_series_uid_hash=series_uid_hash)
        if verdict.verdict == "BLOCK" and verdict.reason_code in _PREFLIGHT_SECURITY_BLOCK_CODES:
            self._preflight_series_headers = None
            self._preflight_series_candidates = ()
            self._preflight_selected_series_hash = None
        self.last_preflight_verdict = verdict
        self.last_cbct_preflight = report
        self.last_ios_preflight = None
        self._sync_preflight_view()
        return verdict

    def run_dicom_headers_preflight(
        self,
        headers: Any,
        *,
        selected_series_uid_hash: Optional[str] = None,
    ) -> IntakePreflightVerdict:
        """Audit pre-extracted zero-PHI DICOM slice headers inside Step 1 setup dialog."""
        self._preflight_preview = None
        self.last_repaired_mesh = None
        self._preflight_repaired_applied = False
        verdict, report = preflight_dicom_headers(
            headers,
            selected_series_uid_hash=selected_series_uid_hash,
        )
        if verdict.verdict == "BLOCK":
            self._preflight_series_headers = None
            self._preflight_series_candidates = ()
            self._preflight_selected_series_hash = None
        else:
            self._preflight_series_headers = (
                list(headers)
                if isinstance(headers, Sequence) and not isinstance(headers, (str, bytes, bytearray))
                else None
            )
            self._preflight_series_candidates = verdict.series_candidates
            self._preflight_selected_series_hash = (
                report.series_uid_hash if report is not None else selected_series_uid_hash
            )
        self.last_preflight_verdict = verdict
        self.last_cbct_preflight = report
        self.last_ios_preflight = None
        self._sync_preflight_view()
        return verdict

    def run_dicom_preflight(
        self,
        folder_path: Optional[Any] = None,
        *,
        selected_series_uid_hash: Optional[str] = None,
    ) -> Optional[IntakePreflightVerdict]:
        """Inspect a DICOM folder safely (zero symlink/path/PHI echo; never unlocks clinic gate)."""
        chosen = folder_path
        if chosen is None:
            provider = getattr(self, "preflight_dicom_provider", None)
            if callable(provider):
                chosen = provider()
            else:
                try:
                    import qt  # type: ignore
                except ImportError:
                    return None
                qfd = getattr(qt, "QFileDialog", None)
                if qfd is None:
                    return None
                chosen = _qt_safe_call(qfd, "getExistingDirectory", self.widget, "Chọn thư mục DICOM (CBCT)")
        if not chosen:
            return None
        self._preflight_preview = None
        self.last_repaired_mesh = None
        self._preflight_repaired_applied = False
        verdict, report, headers = preflight_dicom_folder(
            chosen,
            selected_series_uid_hash=selected_series_uid_hash,
        )
        if verdict.verdict == "BLOCK":
            self._preflight_series_headers = None
            self._preflight_series_candidates = ()
            self._preflight_selected_series_hash = None
        else:
            self._preflight_series_headers = headers if headers else None
            self._preflight_series_candidates = verdict.series_candidates
            self._preflight_selected_series_hash = (
                report.series_uid_hash if report is not None else selected_series_uid_hash
            )
        self.last_preflight_verdict = verdict
        self.last_cbct_preflight = report
        self.last_ios_preflight = None
        self._sync_preflight_view()
        return verdict

    def run_ios_preflight_arrays(
        self,
        vertices: Any,
        faces: Any,
        *,
        check_self_intersections: bool = True,
    ) -> IntakePreflightVerdict:
        """Preview non-destructive IOS preflight/repair on in-memory arrays."""
        self._preflight_series_headers = None
        self._preflight_series_candidates = ()
        self._preflight_selected_series_hash = None
        self.last_cbct_preflight = None
        self.last_repaired_mesh = None
        self._preflight_repaired_applied = False
        verdict, report, rep_v, rep_f = preflight_ios_mesh_arrays(
            vertices,
            faces,
            check_self_intersections=check_self_intersections,
            is_preview=True,
        )
        self.last_preflight_verdict = verdict
        self.last_ios_preflight = report
        if report is not None and rep_v is not None and rep_f is not None:
            self._preflight_preview = (report, rep_v, rep_f)
        else:
            self._preflight_preview = None
        self._sync_preflight_view()
        return verdict

    def run_ios_preflight_file(self, path: Optional[Any] = None) -> Optional[IntakePreflightVerdict]:
        """Load an IOS mesh file non-strictly and preview safe non-destructive repair."""
        chosen = path
        if chosen is None:
            provider = getattr(self, "preflight_ios_provider", None)
            if callable(provider):
                chosen = provider()
            else:
                try:
                    import qt  # type: ignore
                except ImportError:
                    return None
                qfd = getattr(qt, "QFileDialog", None)
                if qfd is None:
                    return None
                chosen = _qt_safe_call(
                    qfd,
                    "getOpenFileName",
                    self.widget,
                    "Chọn tệp lưới IOS để kiểm preflight",
                    "",
                    IMPORT_FILTER,
                )
        if not chosen:
            return None
        try:
            verts, faces = load_ios_mesh_for_preflight(chosen)
        except Exception as exc:
            self._preflight_series_headers = None
            self._preflight_series_candidates = ()
            self._preflight_selected_series_hash = None
            self._preflight_preview = None
            self.last_repaired_mesh = None
            self._preflight_repaired_applied = False
            self.last_cbct_preflight = None
            self.last_ios_preflight = None
            verdict = format_intake_block_verdict(exc, kind="ios")
            self.last_preflight_verdict = verdict
            self._sync_preflight_view()
            return verdict
        return self.run_ios_preflight_arrays(verts, faces, check_self_intersections=True)

    def apply_ios_repair_preview(self) -> bool:
        """Keep a separate repaired copy without mutating source files, inputs, or unlock gates."""
        preview = getattr(self, "_preflight_preview", None)
        if preview is None:
            return False
        report, rep_v, rep_f = preview
        self.last_repaired_mesh = (
            np.array(rep_v, dtype=np.float64, copy=True),
            np.array(rep_f, dtype=np.int64, copy=True),
        )
        self._preflight_repaired_applied = True
        self.last_ios_preflight = report
        self.last_preflight_verdict = format_ios_preflight_verdict(report, applied=True, is_preview=False)
        self._sync_preflight_view()
        return True

    def clear_preflight(self) -> None:
        """Reset all preflight diagnostics and previewed/applied repaired mesh buffers."""
        self.last_preflight_verdict = idle_preflight_verdict()
        self.last_cbct_preflight = None
        self.last_ios_preflight = None
        self.last_repaired_mesh = None
        self._preflight_preview = None
        self._preflight_series_headers = None
        self._preflight_series_candidates = ()
        self._preflight_selected_series_hash = None
        self._preflight_repaired_applied = False
        self._sync_preflight_view()

    def _refresh_registry_view(self) -> Optional[setup.CatalogRegistry]:
        selected = getattr(self, "selected_registry_kit_ref", None)
        reg_catalogs: Dict[str, dict] = {}
        loaded_obj: Optional[setup.CatalogRegistry] = None
        try:
            loaded = setup.load_catalog_registry()
            loaded_obj = loaded
            for entry in loaded.entries:
                reg_catalogs[entry.kit_ref] = entry.catalog
            if selected not in reg_catalogs:
                selected = loaded.active_kit_ref
            reg_summary = summarize_catalog_registry(loaded, selected_kit_ref=selected)
        except (setup.SetupError, OSError) as exc:
            selected = None
            loaded_obj = None
            reg_summary = CatalogRegistrySummary(
                entries=(),
                active_kit_ref=None,
                source_kind="error",
                error_vi=_sanitize_ui_status_text(str(exc)),
            )
        self._last_registry = loaded_obj
        self._registry_catalogs = reg_catalogs
        self.selected_registry_kit_ref = selected
        self.last_registry_summary = reg_summary

        reg_label = getattr(self, "registry_summary", None)
        if reg_label is not None:
            reg_label.setText(reg_summary.format_summary_vi())

        selector = getattr(self, "registry_selector", None)
        if selector is not None:
            block = getattr(selector, "blockSignals", None)
            if callable(block):
                block(True)
            try:
                if hasattr(selector, "clear"):
                    selector.clear()
                active_idx = -1
                for idx, row in enumerate(reg_summary.entries):
                    if hasattr(selector, "addItem"):
                        selector.addItem(row.format_line_vi(), row.kit_ref)
                    if row.kit_ref == selected:
                        active_idx = idx
                if hasattr(selector, "setCurrentIndex"):
                    selector.setCurrentIndex(active_idx if active_idx >= 0 else -1)
                if hasattr(selector, "setEnabled"):
                    selector.setEnabled(bool(reg_summary.entries))
            finally:
                if callable(block):
                    block(False)
        return loaded_obj

    def select_registered_kit(self, kit_ref: str) -> bool:
        """Select a locally registered vendor catalog by *kit_ref* for read-only inspection."""
        reg_catalogs = getattr(self, "_registry_catalogs", {})
        if not isinstance(kit_ref, str) or kit_ref not in reg_catalogs:
            return False
        self.selected_registry_kit_ref = kit_ref
        self.refresh()
        return True

    def _on_registry_index_changed(self, _index: int = -1) -> None:
        selector = getattr(self, "registry_selector", None)
        if selector is None:
            return
        raw_data = getattr(selector, "currentData", None)
        kit_ref = raw_data() if callable(raw_data) else raw_data
        if isinstance(kit_ref, str) and kit_ref and kit_ref != getattr(self, "selected_registry_kit_ref", None):
            self.select_registered_kit(kit_ref)

    def refresh(self) -> None:
        import qt

        for key, label in self.files.items():
            source, target = self.editor.sources[key], self.editor.targets[key]
            label.setText(source.name + ("  ·  Chưa lưu" if key in self.editor.pending else ""))
            label.setToolTip(f"Nguồn: {source.name}\nĐích cấu hình cục bộ: {target.name}")
        rows = list(self.editor.checks())
        loaded_registry = self._refresh_registry_view()
        reg_summary = getattr(self, "last_registry_summary", None)
        registry_ok = True
        if reg_summary is not None and reg_summary.source_kind == "error":
            registry_ok = False
            rows.append(setup.Check("Sổ đăng ký catalog", "Lỗi", reg_summary.error_vi))
        elif (
            loaded_registry is not None
            and loaded_registry.count >= 2
            and "unlock" in self.editor._documents
        ):
            try:
                setup.check_registry_unlock(loaded_registry, self.editor._documents["unlock"])
            except setup.SetupError as exc:
                registry_ok = False
                rows.append(
                    setup.Check(
                        "Đối chiếu sổ đăng ký T24",
                        "Lỗi",
                        _sanitize_ui_status_text(str(exc)),
                    )
                )
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            title = real_unlock.label_of(row.key) if row.key in real_unlock.TID_BY_KEY else row.key
            safe_detail = _sanitize_ui_status_text(str(row.detail))
            for col, text in enumerate((title, row.status, safe_detail)):
                item = qt.QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(index, col, item)
        self.table.resizeRowsToContents()
        self.save_button.setEnabled(bool(self.editor.can_save() and registry_ok))
        errors = sum(row.status != "Hợp lệ" for row in rows)
        catalog_doc = self.editor._documents.get("catalog")
        unlocked_now = (
            registry_ok
            and len(self.editor._documents) == 2
            and errors == 0
            and not self.editor.pending
        )
        selected_ref = getattr(self, "selected_registry_kit_ref", None)
        reg_catalogs = getattr(self, "_registry_catalogs", {})
        if (
            selected_ref
            and selected_ref in reg_catalogs
            and "catalog" not in self.editor.pending
            and (
                catalog_doc is None
                or (
                    isinstance(catalog_doc, Mapping)
                    and isinstance(catalog_doc.get("drill_kit"), Mapping)
                    and catalog_doc["drill_kit"].get("kit_ref") != selected_ref
                )
            )
        ):
            catalog_doc = reg_catalogs[selected_ref]
            unlocked_now = False
        summary = summarize_catalog_specs(catalog_doc, clinic_unlocked=unlocked_now)
        self.last_catalog_summary = summary
        self.catalog_warning_badge.setText(summary.warning_badge_vi)
        self.catalog_warning_badge.setVisible(bool(summary.warning_badge_vi))
        self.catalog_summary.setText(summary.format_summary_vi())
        self.status.setText(
            f"Còn {errors} mục thiếu hoặc lỗi. Cần đủ hai file hợp lệ để lưu." if errors else
            "Hai file hợp lệ về cấu trúc. Việc lưu không phê duyệt kế hoạch hoặc các bước của ca.")
        self._sync_preflight_view()

    def _choose(self, name: str) -> None:
        import qt

        path = qt.QFileDialog.getOpenFileName(self.widget, "Chọn cấu hình", "", "JSON (*.json)")
        if path:
            self.editor.load(name, Path(path))
            self.refresh()

    def _templates(self) -> None:
        import qt

        folder = qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu mẫu chưa duyệt")
        if folder:
            try:
                setup.write_templates(Path(folder))
                self.status.setText("Đã tạo hai mẫu chưa duyệt. Điền trên bản sao rồi chọn lại từng file.")
            except (ValueError, OSError) as exc:
                self.status.setText(_sanitize_ui_status_text(str(exc)))

    def _save(self) -> None:
        import qt

        reg_summary = getattr(self, "last_registry_summary", None)
        if reg_summary is not None and reg_summary.source_kind == "error":
            self.status.setText(_sanitize_ui_status_text(f"Không thể lưu do lỗi sổ đăng ký catalog: {reg_summary.error_vi}"))
            return
        destinations = "\n".join(f"- {self.editor.targets[k].name}" for k in sorted(self.editor.pending))
        answer = qt.QMessageBox.question(
            self.widget, "Xác nhận lưu", "Ghi cấu hình đã kiểm tra vào thư mục cấu hình cục bộ và thay thế tệp nếu có?\n" + destinations,
            qt.QMessageBox.Yes | qt.QMessageBox.No, qt.QMessageBox.No)
        if answer != qt.QMessageBox.Yes:
            return
        try:
            self.editor.save()
        except (ValueError, OSError) as exc:
            self.refresh()
            self.status.setText(_sanitize_ui_status_text(f"Lỗi khi lưu. Kiểm tra lại từng file. {exc}"))
        else:
            self.refresh()
            self.status.setText("Đã lưu. Mở lại ca để nạp cấu hình và rà soát các bước.")
