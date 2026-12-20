"""Multi-vendor Implant x Sleeve x Drill-Stop x Mouth-Opening Compatibility Matrix (DoD #8).

Pure-stdlib exact rational (``fractions.Fraction``) compatibility engine for guided
implant surgery. Zero Qt, VTK, NumPy, filesystem, or network imports. Zero fabricated
manufacturer dimensions.

Safety & fail-closed guarantees:
- Accepts caller-supplied vendor catalog bundle dicts only (never ships real specs).
- Rejects ``SYNTHETIC`` / placeholder / template / unverified bundles with
  ``KitCompatibilityError(code="SYNTHETIC_CATALOG_BLOCKED")`` whenever
  ``require_verified_vendor=True`` (default). Setting ``require_verified_vendor=False``
  permits sandbox/demo inspection only and stamps ``demo_only=True`` and
  ``evidence_tier="DEMO_ONLY_UNVERIFIED"``.
- Scans input bundles and serialized output for PHI / DICOM / user-path leaks with
  zero-echo errors (reuses ``ivn.catalog.scan_catalog_phi`` and
  ``ivn.phi_f06_guard`` Unicode/confusable guards).
- Evaluates every ``(implant_ref, sleeve_ref, kit_ref)`` triple using exact
  ``fractions.Fraction`` arithmetic (no binary floating-point rounding drift):
  vendor & kit membership, direct-drill or drill-key radial bore clearance,
  vertical stack-up & drill stop tolerance, posterior mouth-opening feasibility,
  and partial-depth role blocking (``cortical`` / ``countersink``, consistent with
  ``R-CAT1-1``).
- Aligns structurally with BSR-observed specs (clean-room, zero BSR defaults or ``-1``
  sentinels hardcoded): ``R-08 §5.3`` ``BSP!0x140973210`` depth stack-up
  (``offset + implant_length + sleeve_height + lip_height + drill_tip_length``),
  ``R-08 §5.4`` (no ``-1`` unknown sentinel), ``R-20 §1`` (driver ``short_mm``/``long_mm``
  never conflated with ``lip`` or ``handpiece_head_height_mm``), ``R-26 §2.2``
  ``BSP!0x1407ebe50`` (no 32-slot cap, no silent current-kit fallback), ``R-27 §3``
  ``BP 140970a70`` drill-stop wall & seating (``outer >= inner + 2 * min_wall``,
  ``inner < contact``, ``outer > sleeve_id``), ``R-31`` (``BlueSkyPlan4_handpieces.xml``
  lacks head height -> fail closed), and ``config/presets/guide_bsr_observed.json``
  (diametral tube gap ``0.2 mm`` = ``0.10 mm`` radial and ``R-02 §3.2`` cylinder-to-stop
  ``0.1 mm`` radial, both inside ``0.05..0.30 mm``).
- Cross-checked clean-room against OSS (no GPL/code/vendor figures copied):
  ``Dental-CBCT-Viewer@3251032`` (MIT) ``src/core/guideValidate.ts`` (diametral
  ``channelTolMm`` -> radial ``/2``; lacks kit/stop/opening checks),
  ``Slicer-FSP@e016978`` (Apache-2.0 per README/CFF) ``GenericImplCreator`` JSON
  schema (per-size variable ``Offset``; fixation pins also carry ring fields, so
  never infer implant/sleeve compatibility from ring fields alone), and
  ``dentistry-implant-planner@4934dc0`` (MIT) ``dentistry/implants.py`` (generic
  size envelope only, no drilling protocol or vendor compatibility). The remaining
  10 cloned OSS repos contain no kit-compatibility / drill-stop matrix logic.
- Never auto-approves clinical artifacts (``review_status="draft_ai"``,
  ``requires_doctor_confirmation=True`` always).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import re
from typing import Any, Dict, FrozenSet, List, Optional, Tuple
import unicodedata

from .catalog import (
    ALLOWED_GUIDANCE_TYPES,
    REQUIRED_UNIT,
    VENDOR_STOP_TYPES,
    _PLACEHOLDER_TOKENS,
    _protocol_audit_error,
    scan_catalog_f06,
    scan_catalog_phi,
    scan_placeholder_markers,
)
from .phi_f06_guard import (
    _CONFUSABLE_MAP,
    _FORBIDDEN_UNICODE_CATS,
)

__all__ = [
    "MATRIX_SCHEMA",
    "DEFAULT_MIN_RADIAL_CLEARANCE_MM",
    "DEFAULT_MAX_RADIAL_CLEARANCE_MM",
    "DEFAULT_STOP_TOLERANCE_MM",
    "DEFAULT_MAX_INTERINCISAL_OPENING_MM",
    "DEFAULT_POSTERIOR_WARNING_MARGIN_MM",
    "COMPATIBILITY_REASON_CODES",
    "COMPATIBILITY_REASON_VI",
    "COMPATIBILITY_WARNING_CODES",
    "COMPATIBILITY_WARNING_VI",
    "PARTIAL_DEPTH_BLOCKED_ROLES",
    "KitCompatibilityError",
    "CompatibilityCombo",
    "KitCompatibilityMatrix",
    "build_kit_compatibility_matrix",
]

MATRIX_SCHEMA = "implantvn.kit_compatibility_matrix/1"

# Explicit, caller-overridable engineering defaults exposed verbatim in matrix.to_dict()["thresholds"].
DEFAULT_MIN_RADIAL_CLEARANCE_MM = Fraction(5, 100)   # 0.05 mm radial (0.10 mm diametral)
DEFAULT_MAX_RADIAL_CLEARANCE_MM = Fraction(3, 10)    # 0.30 mm radial (0.60 mm diametral)
DEFAULT_STOP_TOLERANCE_MM = Fraction(1, 2)           # 0.50 mm max over-length stop slack (zero under-drilling)
DEFAULT_MAX_INTERINCISAL_OPENING_MM = Fraction(40)   # 40.0 mm default patient interincisal opening
DEFAULT_POSTERIOR_WARNING_MARGIN_MM = Fraction(5)    # warn if total vertical clearance > max_opening - 5.0 mm

_MAX_SCAN_DEPTH = 40
_MAX_ABS_MM = Fraction(10_000)

_KNOWN_DRILL_ROLES: FrozenSet[str] = frozenset(
    {
        "initial",
        "lance",
        "pilot",
        "twist",
        "cortical",
        "countersink",
        "shaping",
        "tap",
        "final",
    }
)
PARTIAL_DEPTH_BLOCKED_ROLES: FrozenSet[str] = frozenset({"cortical", "countersink"})

_DRILL_ROLE_STAGE: Dict[str, int] = {
    "initial": 0,
    "lance": 0,
    "pilot": 1,
    "twist": 2,
    "shaping": 3,
    "cortical": 3,
    "countersink": 3,
    "tap": 4,
    "final": 4,
}

_UNVERIFIED_STATUS_TOKENS: Tuple[str, ...] = (
    "unverified",
    "synthetic",
    "placeholder",
    "template",
    "draft",
    "example",
    "demo",
)
_EXPLICIT_VERIFIED_STATUSES: FrozenSet[str] = frozenset(
    {
        "verified",
        "human_verified",
        "ifu_verified",
        "vendor_verified",
        "clinic_verified",
    }
)
_AI_ACTOR_TOKENS: FrozenSet[str] = frozenset(
    {
        "ai",
        "claude",
        "gemini",
        "gpt",
        "chatgpt",
        "codex",
        "agent",
        "bot",
        "llm",
        "copilot",
        "openai",
        "anthropic",
        "deepseek",
        "antigravity",
        "assistant",
        "autogenerated",
    }
)
_WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TRAILING_DIGITS_RE = re.compile(r"[0-9]+$")
_UNVERIFIED_WORD_RE = re.compile(r"unverified", re.IGNORECASE)
_DECIMAL_STR_RE = re.compile(r"\A[+-]?[0-9]+(?:\.[0-9]+)?\Z")
_FRACTION_STR_RE = re.compile(r"\A[+-]?[0-9]+(?:/[1-9][0-9]*)?\Z")

COMPATIBILITY_REASON_CODES: Tuple[str, ...] = (
    "CROSS_KIT_MISMATCH",
    "MISSING_DRILL_PROTOCOL",
    "MISSING_GUIDANCE_TYPE",
    "MISSING_DRILL_STOP",
    "INVALID_DRILL_ROLE",
    "UNMODELLED_PARTIAL_DEPTH_ROLE",
    "DRILL_PROTOCOL_INVALID",
    "DRILL_EXCEEDS_SLEEVE_ID",
    "DRILL_EXCEEDS_SLEEVE_BORE",
    "STOPPER_CANNOT_SEAT_ON_SLEEVE",
    "INVALID_KEY_GEOMETRY",
    "INVALID_KEY_HEIGHT",
    "KEY_EXCEEDS_SLEEVE_ID",
    "DRILL_EXCEEDS_KEY_ID",
    "DRILL_EXCEEDS_STOP_BORE",
    "DRILL_STOP_SEAT_MISMATCH",
    "RADIAL_CLEARANCE_TOO_TIGHT",
    "RADIAL_CLEARANCE_TOO_LOOSE",
    "MISSING_DRILL_LENGTHS",
    "DRILL_LENGTH_INSUFFICIENT",
    "DRILL_LENGTH_OUT_OF_STOP_TOLERANCE",
    "HANDPIECE_HEAD_HEIGHT_MISSING",
    "MOUTH_OPENING_INSUFFICIENT",
)

COMPATIBILITY_REASON_VI: Dict[str, str] = {
    "DRILL_EXCEEDS_SLEEVE_BORE": "Mũi khoan chạm hoặc vượt lỗ trong ống dẫn.",
    "STOPPER_CANNOT_SEAT_ON_SLEEVE": "Cữ tích hợp không tựa được trên ống dẫn.",
    "INVALID_KEY_GEOMETRY": "Thiếu hoặc sai đường kính trong và ngoài của thìa dẫn hướng.",
    "INVALID_KEY_HEIGHT": "Thiếu chiều cao thìa dẫn hướng trên ống.",
    "CROSS_KIT_MISMATCH": (
        "Tổ hợp implant / ống dẫn (sleeve) / bộ mũi khoan (kit) không cùng hãng hoặc không "
        "được khai báo đồng thời trong danh sách tương thích của kit."
    ),
    "MISSING_DRILL_PROTOCOL": (
        "Bộ mũi khoan thiếu quy trình khoan (drill_protocol) khớp cặp implant và sleeve này "
        "hoặc thiếu đường kính mũi khoan cuối."
    ),
    "MISSING_GUIDANCE_TYPE": (
        "Bộ mũi khoan không khai báo kiểu cữ dừng (guidance_type) — chỉ hiển thị kích thước "
        "để đối chiếu, không kết luận độ sâu khoan."
    ),
    "MISSING_DRILL_STOP": (
        "Kiểu cữ rời (c_stop) nhưng thiếu thông số cữ dừng (drill_stop)."
    ),
    "INVALID_DRILL_ROLE": (
        "Vai trò bước khoan không hợp lệ hoặc bị bỏ trống trong quy trình khoan."
    ),
    "UNMODELLED_PARTIAL_DEPTH_ROLE": (
        "Từ chối mũi khoan vai trò cortical/countersink do chưa mô hình hóa cữ dừng một phần "
        "(nhất quán R-CAT1-1)."
    ),
    "DRILL_PROTOCOL_INVALID": (
        "Quy trình khoan không hợp lệ (trùng mã mũi, đường kính không tăng dần, vượt đường "
        "kính implant, thiếu chiều dài làm việc của bước khoan hoặc cao cữ khai báo khác W - R)."
    ),
    "DRILL_EXCEEDS_SLEEVE_ID": (
        "Đường kính mũi khoan cuối lớn hơn hoặc bằng lỗ trong ống dẫn (sleeve ID) — nguy cơ "
        "kẹt mũi hoặc phá hủy ống dẫn."
    ),
    "KEY_EXCEEDS_SLEEVE_ID": (
        "Đường kính ngoài của thìa/key dẫn hướng lớn hơn hoặc bằng lỗ trong ống dẫn (sleeve ID)."
    ),
    "DRILL_EXCEEDS_KEY_ID": (
        "Đường kính mũi khoan cuối lớn hơn hoặc bằng lỗ trong của thìa/key dẫn hướng."
    ),
    "DRILL_EXCEEDS_STOP_BORE": (
        "Đường kính mũi khoan cuối lớn hơn hoặc bằng lỗ trong của cữ dừng (drill stop)."
    ),
    "DRILL_STOP_SEAT_MISMATCH": (
        "Cữ dừng (drill stop) không tựa an toàn trên vành/mặt trên ống dẫn (lỗ trong >= "
        "đường kính tựa hoặc đường kính ngoài <= lỗ trong ống dẫn)."
    ),
    "RADIAL_CLEARANCE_TOO_TIGHT": (
        "Khe hở hướng kính giữa mũi/key và lỗ ống dẫn nhỏ hơn ngưỡng tối thiểu — nguy cơ bó "
        "cứng, kẹt hoặc sinh nhiệt khi khoan."
    ),
    "RADIAL_CLEARANCE_TOO_LOOSE": (
        "Khe hở hướng kính giữa mũi/key và lỗ ống dẫn vượt ngưỡng tối đa — nguy cơ lệch trục "
        "và sai số vị trí chóp implant."
    ),
    "MISSING_DRILL_LENGTHS": (
        "Bộ mũi khoan không khai báo danh sách chiều dài mũi làm việc (available_drill_lengths_mm)."
    ),
    "DRILL_LENGTH_INSUFFICIENT": (
        "Không có mũi khoan nào đạt đủ chiều dài yêu cầu (implant + offset + chiều cao sleeve "
        "+ vành lip + đầu mũi) — nguy cơ khoan thiếu độ sâu."
    ),
    "DRILL_LENGTH_OUT_OF_STOP_TOLERANCE": (
        "Không có mũi khoan nào khớp chiều dài yêu cầu trong phạm vi dung sai cữ dừng cho phép."
    ),
    "HANDPIECE_HEAD_HEIGHT_MISSING": (
        "Thiếu thông số chiều cao đầu tay khoan (handpiece_head_height_mm) nên không thể kiểm "
        "tra độ há miệng."
    ),
    "MOUTH_OPENING_INSUFFICIENT": (
        "Tổng chiều cao dọc trục (chiều dài khoan yêu cầu + đầu tay khoan) vượt độ há miệng tối "
        "đa giữa hai răng cửa — không thể đưa dụng cụ vào."
    ),
}

COMPATIBILITY_WARNING_CODES: Tuple[str, ...] = (
    "POSTERIOR_MOLAR_ACCESS_WARNING",
    "CROSS_VENDOR_EXPLICIT_DECLARATION",
    "DEMO_ONLY_UNVERIFIED_CATALOG",
    "SELECTED_DRILL_EXCEEDS_OPENING",
)

COMPATIBILITY_WARNING_VI: Dict[str, str] = {
    "POSTERIOR_MOLAR_ACCESS_WARNING": (
        "Cảnh báo tiếp cận vùng răng hàm sau: tổng chiều cao dọc trục sát giới hạn há miệng "
        "(vượt max_interincisal_opening_mm - posterior_warning_margin_mm)."
    ),
    "CROSS_VENDOR_EXPLICIT_DECLARATION": (
        "Tổ hợp chéo hãng được kit khai báo tường minh — bắt buộc bác sĩ xác nhận lại từ IFU "
        "chính hãng trước khi sử dụng."
    ),
    "DEMO_ONLY_UNVERIFIED_CATALOG": (
        "Dữ liệu CHỈ DÙNG MINH HỌA/THỬ NGHIỆM (demo_only=True), chưa xác minh nguồn hãng — "
        "tuyệt đối không dùng lâm sàng."
    ),
    "SELECTED_DRILL_EXCEEDS_OPENING": (
        "Mũi khoan thực tế được chọn dài hơn độ sâu danh định làm tổng chiều cao thực tế vượt "
        "độ há miệng tối đa."
    ),
}


class KitCompatibilityError(ValueError):
    """Fail-closed zero-echo error raised by the multi-vendor compatibility matrix engine."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class _ParsedImplant:
    bundle_index: int
    manufacturer: str
    system: str
    catalog_version: str
    ref: str
    diameter_mm: Fraction
    length_mm: Fraction


@dataclass(frozen=True)
class _ParsedSleeve:
    bundle_index: int
    manufacturer: str
    system: str
    catalog_version: str
    ref: str
    inner_diameter_mm: Fraction
    outer_diameter_mm: Fraction
    height_mm: Fraction
    offset_mm: Fraction
    lip_height_mm: Fraction
    lip_diameter_mm: Optional[Fraction]
    key_od_mm: Optional[Fraction]
    key_id_mm: Optional[Fraction]
    key_height_mm: Optional[Fraction]
    stopper_diameter_mm: Optional[Fraction]


@dataclass(frozen=True)
class _ParsedStep:
    drill_ref: str
    role: str
    diameter_mm: Fraction
    working_length_mm: Optional[Fraction]
    collar_height_mm: Optional[Fraction]
    is_countersink: bool
    tip_length_mm: Fraction


@dataclass(frozen=True)
class _ParsedProtocol:
    implant_ref: Optional[str]
    sleeve_ref: Optional[str]
    steps: Tuple[_ParsedStep, ...]
    key_od_mm: Optional[Fraction]
    key_id_mm: Optional[Fraction]
    flat_mode: bool
    key_height_mm: Optional[Fraction] = None
    stopper_diameter_mm: Optional[Fraction] = None


@dataclass(frozen=True)
class _ParsedKit:
    bundle_index: int
    manufacturer: str
    system: str
    catalog_version: str
    kit_ref: str
    compatible_implant_refs: FrozenSet[str]
    compatible_sleeve_refs: FrozenSet[str]
    sleeve_refs_explicit: bool
    available_drill_lengths_mm: Tuple[Fraction, ...]
    drill_tip_length_mm: Fraction
    handpiece_head_height_mm: Optional[Fraction]
    key_od_mm: Optional[Fraction]
    key_id_mm: Optional[Fraction]
    drill_stop_inner_mm: Optional[Fraction]
    drill_stop_outer_mm: Optional[Fraction]
    protocols: Tuple[_ParsedProtocol, ...]
    has_structured_protocols: bool
    final_drill_diameter_mm: Optional[Fraction]
    extra_roles: Tuple[str, ...]
    guidance_type: Optional[str]  # None: not declared. Never defaulted.
    key_height_mm: Optional[Fraction]
    stopper_diameter_mm: Optional[Fraction]


@dataclass(frozen=True)
class CompatibilityCombo:
    """Single evaluated ``(implant_ref, sleeve_ref, kit_ref)`` compatibility record."""

    implant_ref: str
    implant_manufacturer: str
    implant_system: str
    implant_diameter_mm: float
    implant_length_mm: float
    sleeve_ref: str
    sleeve_manufacturer: str
    sleeve_system: str
    sleeve_id_mm: float
    sleeve_height_mm: float
    sleeve_offset_mm: float
    sleeve_lip_height_mm: float
    kit_ref: str
    kit_manufacturer: str
    kit_system: str
    compatible: bool
    clearance_mode: str
    final_drill_diameter_mm: Optional[float]
    key_od_mm: Optional[float]
    key_id_mm: Optional[float]
    radial_clearance_mm: Optional[float]
    radial_clearance_exact: Optional[str]
    drill_to_key_radial_clearance_mm: Optional[float]
    drill_to_key_radial_clearance_exact: Optional[str]
    required_drill_length_mm: float
    required_drill_length_exact: str
    drill_tip_length_mm: float
    required_reach_with_tip_mm: float
    required_reach_with_tip_exact: str
    matched_drill_length_mm: Optional[float]
    matched_drill_length_exact: Optional[str]
    stop_collar_height_mm: Optional[float]
    stop_collar_height_exact: Optional[str]
    handpiece_head_height_mm: Optional[float]
    total_vertical_clearance_mm: Optional[float]
    total_vertical_clearance_exact: Optional[str]
    actual_vertical_clearance_mm: Optional[float]
    free_drilling_distance_mm: float
    max_apical_lateral_deviation_mm: Optional[float]
    mouth_opening_feasibility: str
    posterior_access_warning: bool
    cross_vendor_explicit: bool
    reason_codes: Tuple[str, ...]
    reason_vi: str
    warning_codes: Tuple[str, ...]
    warnings_vi: Tuple[str, ...]
    actual_vertical_clearance_exact: Optional[str] = None
    requires_doctor_confirmation: bool = True
    key_height_mm: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return a strictly JSON-serializable dict representation."""
        return {
            "implant_ref": self.implant_ref,
            "implant_manufacturer": self.implant_manufacturer,
            "implant_system": self.implant_system,
            "implant_diameter_mm": self.implant_diameter_mm,
            "implant_length_mm": self.implant_length_mm,
            "sleeve_ref": self.sleeve_ref,
            "sleeve_manufacturer": self.sleeve_manufacturer,
            "sleeve_system": self.sleeve_system,
            "sleeve_id_mm": self.sleeve_id_mm,
            "sleeve_height_mm": self.sleeve_height_mm,
            "sleeve_offset_mm": self.sleeve_offset_mm,
            "sleeve_lip_height_mm": self.sleeve_lip_height_mm,
            "kit_ref": self.kit_ref,
            "kit_manufacturer": self.kit_manufacturer,
            "kit_system": self.kit_system,
            "compatible": self.compatible,
            "clearance_mode": self.clearance_mode,
            "final_drill_diameter_mm": self.final_drill_diameter_mm,
            "key_od_mm": self.key_od_mm,
            "key_id_mm": self.key_id_mm,
            "key_height_mm": self.key_height_mm,
            "radial_clearance_mm": self.radial_clearance_mm,
            "radial_clearance_exact": self.radial_clearance_exact,
            "drill_to_key_radial_clearance_mm": self.drill_to_key_radial_clearance_mm,
            "drill_to_key_radial_clearance_exact": self.drill_to_key_radial_clearance_exact,
            "required_drill_length_mm": self.required_drill_length_mm,
            "required_drill_length_exact": self.required_drill_length_exact,
            "drill_tip_length_mm": self.drill_tip_length_mm,
            "required_reach_with_tip_mm": self.required_reach_with_tip_mm,
            "required_reach_with_tip_exact": self.required_reach_with_tip_exact,
            "matched_drill_length_mm": self.matched_drill_length_mm,
            "matched_drill_length_exact": self.matched_drill_length_exact,
            "stop_collar_height_mm": self.stop_collar_height_mm,
            "stop_collar_height_exact": self.stop_collar_height_exact,
            "handpiece_head_height_mm": self.handpiece_head_height_mm,
            "total_vertical_clearance_mm": self.total_vertical_clearance_mm,
            "total_vertical_clearance_exact": self.total_vertical_clearance_exact,
            "actual_vertical_clearance_mm": self.actual_vertical_clearance_mm,
            "actual_vertical_clearance_exact": self.actual_vertical_clearance_exact,
            "free_drilling_distance_mm": self.free_drilling_distance_mm,
            "max_apical_lateral_deviation_mm": self.max_apical_lateral_deviation_mm,
            "mouth_opening_feasibility": self.mouth_opening_feasibility,
            "posterior_access_warning": self.posterior_access_warning,
            "cross_vendor_explicit": self.cross_vendor_explicit,
            "reason_codes": list(self.reason_codes),
            "reason_vi": self.reason_vi,
            "warning_codes": list(self.warning_codes),
            "warnings_vi": list(self.warnings_vi),
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
        }


@dataclass(frozen=True)
class KitCompatibilityMatrix:
    """Frozen multi-vendor compatibility matrix across caller-supplied catalog bundles."""

    schema: str
    demo_only: bool
    verified_vendor_required: bool
    requires_doctor_confirmation: bool
    review_status: str
    evidence_tier: str
    max_interincisal_opening_mm: float
    posterior_warning_margin_mm: float
    min_radial_clearance_mm: float
    max_radial_clearance_mm: float
    stop_tolerance_mm: float
    bundle_count: int
    implant_count: int
    sleeve_count: int
    kit_count: int
    compatible_combos: Tuple[CompatibilityCombo, ...]
    blocked_combos: Tuple[CompatibilityCombo, ...]

    def lookup_compatible_kits(
        self,
        implant_ref: str,
        max_opening_mm: Optional[Any] = None,
    ) -> Tuple[CompatibilityCombo, ...]:
        """Return compatible combos matching ``implant_ref`` and optional patient opening cap.

        Uses exact ``fractions.Fraction`` comparison against ``total_vertical_clearance_exact``.
        """
        clean_ref = _require_clean_str(
            implant_ref,
            field_name="implant_ref",
            check_phi=True,
            check_f06=True,
        )
        opening_cap: Optional[Fraction] = None
        if max_opening_mm is not None:
            opening_cap = _to_exact_fraction(
                max_opening_mm,
                field_name="max_opening_mm",
                allow_zero=False,
                allow_negative=False,
                allow_str=True,
            )

        matches: List[CompatibilityCombo] = []
        for combo in self.compatible_combos:
            if combo.implant_ref != clean_ref:
                continue
            if opening_cap is not None:
                if combo.total_vertical_clearance_exact is None:
                    continue
                eff_clearance = Fraction(combo.total_vertical_clearance_exact)
                if combo.actual_vertical_clearance_exact is not None:
                    actual_f = Fraction(combo.actual_vertical_clearance_exact)
                    if actual_f > eff_clearance:
                        eff_clearance = actual_f
                if eff_clearance > opening_cap:
                    continue
            matches.append(combo)

        def _sort_key(c: CompatibilityCombo) -> Tuple[bool, Fraction, str, str]:
            if c.total_vertical_clearance_exact is None:
                return (True, Fraction(0), c.kit_ref, c.sleeve_ref)
            eff = Fraction(c.total_vertical_clearance_exact)
            if c.actual_vertical_clearance_exact is not None:
                actual_f = Fraction(c.actual_vertical_clearance_exact)
                if actual_f > eff:
                    eff = actual_f
            return (False, eff, c.kit_ref, c.sleeve_ref)

        matches.sort(key=_sort_key)
        return tuple(matches)

    def to_dict(self) -> Dict[str, Any]:
        """Export a strictly JSON-serializable, zero-PHI dictionary representation."""
        payload: Dict[str, Any] = {
            "schema": self.schema,
            "demo_only": self.demo_only,
            "verified_vendor_required": self.verified_vendor_required,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
            "review_status": self.review_status,
            "evidence_tier": self.evidence_tier,
            "thresholds": {
                "max_interincisal_opening_mm": self.max_interincisal_opening_mm,
                "posterior_warning_margin_mm": self.posterior_warning_margin_mm,
                "min_radial_clearance_mm": self.min_radial_clearance_mm,
                "max_radial_clearance_mm": self.max_radial_clearance_mm,
                "stop_tolerance_mm": self.stop_tolerance_mm,
            },
            "summary": {
                "bundle_count": self.bundle_count,
                "implant_count": self.implant_count,
                "sleeve_count": self.sleeve_count,
                "kit_count": self.kit_count,
                "total_combos": len(self.compatible_combos) + len(self.blocked_combos),
                "compatible_count": len(self.compatible_combos),
                "blocked_count": len(self.blocked_combos),
            },
            "compatible_combos": [combo.to_dict() for combo in self.compatible_combos],
            "blocked_combos": [combo.to_dict() for combo in self.blocked_combos],
        }
        phi_hits = scan_catalog_phi(payload, target="matrix")
        if phi_hits:
            raise KitCompatibilityError("PHI_DETECTED", "Serialized matrix failed zero-PHI validation.")
        # Re-check all dynamic fields in serialized combos for prohibited F06 claims
        # (module-owned static Vietnamese templates reason_vi/warnings_vi are excluded
        # because their literal text describes blocked cortical roles and demo notices).
        f06_dynamic_view = [
            {k: v for k, v in combo_dict.items() if k not in ("reason_vi", "warnings_vi")}
            for combo_dict in payload["compatible_combos"] + payload["blocked_combos"]
        ]
        if scan_catalog_f06(f06_dynamic_view, target="matrix"):
            raise KitCompatibilityError(
                "F06_DENSITY_CLAIM_DETECTED",
                "Serialized matrix failed zero-echo F06 validation.",
            )
        # Guarantee strict RFC-8259 JSON serializability without NaN/Infinity.
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


# ---------------------------------------------------------------------------
# Strict normalization, exact rational conversion, PHI & placeholder guards
# ---------------------------------------------------------------------------

def _fold_confusable_text(text: str) -> str:
    """Normalize NFKC, strip format/control/combining marks, fold homoglyphs, and casefold."""
    mapped = text.translate(_CONFUSABLE_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfd = unicodedata.normalize("NFD", nfkc)
    stripped = "".join(
        ch for ch in nfd if unicodedata.category(ch) not in ("Cf", "Mn", "Mc", "Me")
    )
    return stripped.replace("\u0111", "d").replace("\u0110", "D").casefold()


def _has_forbidden_unicode(text: str) -> bool:
    return any(unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS for ch in text)


def _require_clean_str(
    value: Any,
    *,
    field_name: str,
    check_phi: bool = True,
    check_f06: bool = False,
    max_len: int = 128,
) -> str:
    if type(value) is not str:
        raise KitCompatibilityError("INVALID_FIELD_TYPE", f"Field '{field_name}' must be an exact str.")
    if not value or value != value.strip() or len(value) > max_len or _has_forbidden_unicode(value):
        raise KitCompatibilityError("INVALID_IDENTIFIER", f"Field '{field_name}' is empty, padded, or contains forbidden characters.")
    if check_phi and scan_catalog_phi({"value": value}, target="catalog"):
        raise KitCompatibilityError("PHI_DETECTED", f"Field '{field_name}' rejected by zero-echo PHI/path guard.")
    if check_f06 and scan_catalog_f06({"value": value}, target="catalog"):
        raise KitCompatibilityError("F06_DENSITY_CLAIM_DETECTED", f"Field '{field_name}' rejected by zero-echo F06 guard.")
    return value


def _to_exact_fraction(
    value: Any,
    *,
    field_name: str,
    allow_zero: bool = False,
    allow_negative: bool = False,
    allow_str: bool = False,
    max_abs: Fraction = _MAX_ABS_MM,
) -> Fraction:
    """Convert exact scalar to ``fractions.Fraction`` without binary float rounding drift."""
    vtype = type(value)
    if vtype is bool:
        raise KitCompatibilityError("INVALID_NUMERIC_TYPE", f"Field '{field_name}' must not be a bool.")
    if vtype is Fraction:
        frac = value
    elif vtype is int:
        if abs(value) > int(max_abs):
            raise KitCompatibilityError("NUMERIC_OUT_OF_RANGE", f"Field '{field_name}' exceeds safe magnitude bound.")
        frac = Fraction(value)
    elif vtype is float:
        if not math.isfinite(value):
            raise KitCompatibilityError("NON_FINITE_NUMBER", f"Field '{field_name}' must be finite.")
        if value == 0.0:
            frac = Fraction(0)
        else:
            frac = Fraction(str(value))
    elif allow_str and vtype is str:
        if len(value) > 64:
            raise KitCompatibilityError("NUMERIC_OUT_OF_RANGE", f"Field '{field_name}' numeric string exceeds safe length.")
        if _DECIMAL_STR_RE.fullmatch(value):
            frac = Fraction(value)
        elif _FRACTION_STR_RE.fullmatch(value):
            frac = Fraction(value)
        else:
            raise KitCompatibilityError("INVALID_NUMERIC_TYPE", f"Field '{field_name}' is not a valid decimal or rational string.")
    else:
        raise KitCompatibilityError("INVALID_NUMERIC_TYPE", f"Field '{field_name}' must be an exact int, float, or Fraction.")

    if abs(frac) > max_abs:
        raise KitCompatibilityError("NUMERIC_OUT_OF_RANGE", f"Field '{field_name}' exceeds safe magnitude bound.")
    if not allow_negative and frac < 0:
        raise KitCompatibilityError("INVALID_DIMENSION", f"Field '{field_name}' must be >= 0.")
    if not allow_zero and frac == 0:
        raise KitCompatibilityError("INVALID_DIMENSION", f"Field '{field_name}' must be strictly > 0.")
    return frac


def _frac_to_float(frac: Fraction) -> float:
    out = float(frac)
    if not math.isfinite(out):
        raise KitCompatibilityError("NON_FINITE_NUMBER", "Rational value overflowed float64.")
    return 0.0 if out == 0.0 else out


def _frac_to_exact_str(frac: Fraction) -> str:
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def _format_reasons_vi(codes: Sequence[str]) -> str:
    if not codes:
        return ""
    return " | ".join(COMPATIBILITY_REASON_VI[c] for c in codes)


def _format_warnings_vi(codes: Sequence[str]) -> Tuple[str, ...]:
    return tuple(COMPATIBILITY_WARNING_VI[c] for c in codes)


def _is_ai_actor(text: str) -> bool:
    folded = _fold_confusable_text(text)
    tokens: set[str] = set()
    for m in _WORD_TOKEN_RE.finditer(folded):
        tok = m.group(0)
        tokens.add(tok)
        stripped = _TRAILING_DIGITS_RE.sub("", tok)
        if stripped:
            tokens.add(stripped)
    return bool(tokens & _AI_ACTOR_TOKENS)


def _contains_synthetic_or_placeholder(text: str) -> bool:
    folded = _fold_confusable_text(text)
    if any(tok in folded for tok in _PLACEHOLDER_TOKENS):
        return True
    if _UNVERIFIED_WORD_RE.search(folded):
        return True
    return False


def _scan_confusable_placeholders(obj: Any, *, depth: int = 0) -> bool:
    """Recursively catch NFKC/Cf/homoglyph-obfuscated synthetic or placeholder strings."""
    if depth > _MAX_SCAN_DEPTH:
        return True
    otype = type(obj)
    if otype is str:
        return _contains_synthetic_or_placeholder(obj)
    if otype is dict:
        for k, v in obj.items():
            if depth == 0 and k in ("_FIELD_GUIDE", "_README") and type(v) is str:
                continue
            if type(k) is str and _contains_synthetic_or_placeholder(k):
                return True
            if _scan_confusable_placeholders(v, depth=depth + 1):
                return True
        return False
    if otype is list or otype is tuple:
        return any(_scan_confusable_placeholders(item, depth=depth + 1) for item in obj)
    return False


def _scan_nested_unverified_flags(obj: Any, *, prefix: str, depth: int = 0) -> None:
    """Fail closed on nested synthetic/template/demo/unverified flags or status tokens."""
    if depth > _MAX_SCAN_DEPTH:
        raise KitCompatibilityError("SYNTHETIC_CATALOG_BLOCKED", f"{prefix} nesting exceeds safe verification depth.")
    otype = type(obj)
    if otype is dict:
        for k, v in obj.items():
            if depth == 0 and k in ("_FIELD_GUIDE", "_README") and type(v) is str:
                continue
            if k in ("is_template", "not_real_clinical_products", "is_synthetic", "demo_only"):
                if v is not False:
                    raise KitCompatibilityError(
                        "SYNTHETIC_CATALOG_BLOCKED",
                        f"{prefix}.{k} must be exact false or omitted for verified vendor catalogs.",
                    )
            elif k == "human_verified":
                if v is not True:
                    raise KitCompatibilityError(
                        "SYNTHETIC_CATALOG_BLOCKED",
                        f"{prefix}.human_verified must be exact true for verified vendor catalogs.",
                    )
            elif k in ("verification_status", "template_status"):
                if type(v) is not str:
                    raise KitCompatibilityError(
                        "SYNTHETIC_CATALOG_BLOCKED",
                        f"{prefix}.{k} must be an exact string for verified vendor catalogs.",
                    )
                norm_status = _fold_confusable_text(v).strip().replace("-", "_").replace(" ", "_")
                if any(tok in norm_status for tok in _UNVERIFIED_STATUS_TOKENS) or norm_status not in _EXPLICIT_VERIFIED_STATUSES:
                    raise KitCompatibilityError(
                        "SYNTHETIC_CATALOG_BLOCKED",
                        f"{prefix}.{k} does not declare verified vendor status.",
                    )
            _scan_nested_unverified_flags(v, prefix=prefix, depth=depth + 1)
    elif otype is list or otype is tuple:
        for item in obj:
            _scan_nested_unverified_flags(item, prefix=prefix, depth=depth + 1)


def _sanitize_bundle_for_f06(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize only exact folded ``'cortical'`` drill-role labels before F06 scanning.

    Leaves every other field and value untouched so any real F06 bone-density, HU,
    or Misch claim anywhere (including ``source_note``, ``drill_ref``, or a dirty
    ``role`` string like ``'cortical bone'``) fails closed with zero echo.
    """
    def _clean_kit(kit_val: Any) -> Any:
        if type(kit_val) is not dict:
            return kit_val
        copied_kit = dict(kit_val)
        if type(copied_kit.get("drill_roles")) is list:
            copied_kit["drill_roles"] = [
                "" if (type(item) is str and _normalize_drill_role(item) == "cortical") else item
                for item in copied_kit["drill_roles"]
            ]
        proto_val = copied_kit.get("drill_protocol")
        if type(proto_val) is list and proto_val:
            new_proto: List[Any] = []
            for entry in proto_val:
                if type(entry) is dict:
                    copied_entry = dict(entry)
                    if (
                        "steps" not in copied_entry
                        and ("drill_ref" in copied_entry or "diameter_mm" in copied_entry)
                        and type(copied_entry.get("role")) is str
                        and _normalize_drill_role(copied_entry["role"]) == "cortical"
                    ):
                        copied_entry["role"] = "cortical"
                    elif type(copied_entry.get("steps")) is list:
                        new_steps: List[Any] = []
                        for st in copied_entry["steps"]:
                            if (
                                type(st) is dict
                                and type(st.get("role")) is str
                                and _normalize_drill_role(st["role"]) == "cortical"
                            ):
                                st_copy = dict(st)
                                st_copy["role"] = "cortical"
                                new_steps.append(st_copy)
                            else:
                                new_steps.append(st)
                        copied_entry["steps"] = new_steps
                    new_proto.append(copied_entry)
                else:
                    new_proto.append(entry)
            copied_kit["drill_protocol"] = new_proto
        return copied_kit

    out = dict(bundle)
    if "drill_kit" in out and out["drill_kit"] is not None:
        out["drill_kit"] = _clean_kit(out["drill_kit"])
    if type(out.get("drill_kits")) is list:
        out["drill_kits"] = [_clean_kit(item) for item in out["drill_kits"]]
    return out


def _assert_exact_json_container_types(obj: Any, *, depth: int = 0, field_name: str = "bundle") -> None:
    """Reject dict/list/str subclasses and non-finite floats before parsing."""
    if depth > _MAX_SCAN_DEPTH:
        raise KitCompatibilityError("MAX_DEPTH_EXCEEDED", f"{field_name} nesting exceeds maximum safe depth.")
    otype = type(obj)
    if obj is None or otype is bool or otype is int or otype is str or otype is Fraction:
        return
    if otype is float:
        if not math.isfinite(obj):
            raise KitCompatibilityError("NON_FINITE_NUMBER", f"{field_name} contains NaN or Infinity.")
        return
    if otype is dict:
        for k, v in obj.items():
            if type(k) is not str:
                raise KitCompatibilityError("INVALID_FIELD_TYPE", f"{field_name} object keys must be exact str.")
            _assert_exact_json_container_types(v, depth=depth + 1, field_name=field_name)
        return
    if otype is list or otype is tuple:
        for item in obj:
            _assert_exact_json_container_types(item, depth=depth + 1, field_name=field_name)
        return
    raise KitCompatibilityError("INVALID_FIELD_TYPE", f"{field_name} contains unsupported value or subclass type.")


def _scan_units_mm(obj: Any, *, include_root: bool = True, depth: int = 0) -> None:
    if depth > _MAX_SCAN_DEPTH:
        raise KitCompatibilityError("MAX_DEPTH_EXCEEDED", "Bundle nesting exceeds maximum safe depth.")
    otype = type(obj)
    if otype is dict:
        for k, v in obj.items():
            if depth == 0 and k in ("_FIELD_GUIDE", "_README") and type(v) is str:
                continue
            if k == "units" and (depth > 0 or include_root):
                if type(v) is not str or v != REQUIRED_UNIT:
                    raise KitCompatibilityError("INVALID_UNITS", "All 'units' fields must be exact string 'mm'.")
            _scan_units_mm(v, include_root=True, depth=depth + 1)
    elif otype is list or otype is tuple:
        for item in obj:
            _scan_units_mm(item, include_root=True, depth=depth + 1)


def _check_verified_vendor_bundle(bundle: Dict[str, Any], *, bundle_index: int) -> None:
    """Fail closed with ``SYNTHETIC_CATALOG_BLOCKED`` on any synthetic, placeholder, or unverified bundle."""
    prefix = f"bundle[{bundle_index}]"

    # 1. Reuse canonical ivn.catalog placeholder scanner + confusable/homoglyph scanner.
    if scan_placeholder_markers(bundle, target="catalog") or _scan_confusable_placeholders(bundle):
        raise KitCompatibilityError(
            "SYNTHETIC_CATALOG_BLOCKED",
            f"{prefix} contains synthetic, placeholder, template, or unverified markers.",
        )

    # 2. Recursive negative boolean flags & status tokens (root and nested).
    _scan_nested_unverified_flags(bundle, prefix=prefix)

    # 3. Require explicit human verification with non-empty, clean, non-AI verified_by & verified_at.
    has_provenance = "provenance" in bundle and bundle["provenance"] is not None
    prov = bundle.get("provenance")
    root_hv = bundle.get("human_verified")

    if has_provenance:
        if type(prov) is not dict:
            raise KitCompatibilityError(
                "SYNTHETIC_CATALOG_BLOCKED",
                f"{prefix}.provenance must be a dict object.",
            )
        if prov.get("human_verified") is not True:
            raise KitCompatibilityError(
                "SYNTHETIC_CATALOG_BLOCKED",
                f"{prefix}.provenance.human_verified must be exact true.",
            )
        v_by = prov.get("verified_by")
        v_at = prov.get("verified_at")
    elif root_hv is True:
        v_by = bundle.get("verified_by")
        v_at = bundle.get("verified_at")
    else:
        raise KitCompatibilityError(
            "SYNTHETIC_CATALOG_BLOCKED",
            f"{prefix} lacks explicit human verification (provenance.human_verified=true or human_verified=true).",
        )

    if (
        type(v_by) is not str
        or not v_by
        or v_by != v_by.strip()
        or _has_forbidden_unicode(v_by)
        or _contains_synthetic_or_placeholder(v_by)
        or _is_ai_actor(v_by)
    ):
        raise KitCompatibilityError(
            "SYNTHETIC_CATALOG_BLOCKED",
            f"{prefix}.verified_by must be a clean non-AI, non-synthetic human reviewer ID.",
        )

    if (
        type(v_at) is not str
        or not v_at
        or v_at != v_at.strip()
        or _has_forbidden_unicode(v_at)
        or _contains_synthetic_or_placeholder(v_at)
    ):
        raise KitCompatibilityError(
            "SYNTHETIC_CATALOG_BLOCKED",
            f"{prefix}.verified_at must be a clean non-empty verified timestamp string.",
        )

    if "verified_by" in bundle and bundle["verified_by"] is not None:
        r_vby = bundle["verified_by"]
        if (
            type(r_vby) is not str
            or not r_vby
            or r_vby != r_vby.strip()
            or _has_forbidden_unicode(r_vby)
            or _contains_synthetic_or_placeholder(r_vby)
            or _is_ai_actor(r_vby)
        ):
            raise KitCompatibilityError(
                "SYNTHETIC_CATALOG_BLOCKED",
                f"{prefix}.verified_by must be a clean non-AI, non-synthetic reviewer ID.",
            )


def _normalize_drill_role(raw_role: Any) -> str:
    if type(raw_role) is not str:
        return ""
    return _fold_confusable_text(raw_role).strip()


def _parse_key_dims(
    mapping: Dict[str, Any],
    *,
    field_prefix: str,
) -> Tuple[Optional[Fraction], Optional[Fraction]]:
    key_od: Optional[Fraction] = None
    key_id: Optional[Fraction] = None
    if "key_od_mm" in mapping and mapping["key_od_mm"] is not None:
        key_od = _to_exact_fraction(mapping["key_od_mm"], field_name=f"{field_prefix}.key_od_mm")
    if "key_id_mm" in mapping and mapping["key_id_mm"] is not None:
        key_id = _to_exact_fraction(mapping["key_id_mm"], field_name=f"{field_prefix}.key_id_mm")
    if key_od is not None and key_id is not None and key_id >= key_od:
        raise KitCompatibilityError(
            "INVALID_KEY_GEOMETRY",
            f"{field_prefix}: key_id_mm must be strictly less than key_od_mm.",
        )
    return key_od, key_id


def _parse_ref_list(raw: Any, *, field_name: str) -> FrozenSet[str]:
    if type(raw) is not list:
        raise KitCompatibilityError("INVALID_FIELD_TYPE", f"{field_name} must be a list of clean strings.")
    refs: List[str] = []
    for idx, item in enumerate(raw):
        refs.append(_require_clean_str(item, field_name=f"{field_name}[{idx}]"))
    return frozenset(refs)


def _optional_dimension(record: dict, field: str) -> Optional[Fraction]:
    if field not in record:
        return None
    return _to_exact_fraction(record[field], field_name=field)


def _declares_step_tip(protocols: Any) -> bool:
    """Check the whole kit, including protocols other than the current pairing."""
    if type(protocols) is list:
        for entry in protocols:
            if type(entry) is dict:
                steps = entry.get("steps", [entry])
                if type(steps) is list and any(type(s) is dict and "tip_length_mm" in s for s in steps):
                    return True
    return False


def _parse_tip(raw: Any, *, nominal_only: bool = False) -> Fraction:
    try:
        tip = _to_exact_fraction(raw, field_name="tip_length_mm", allow_zero=nominal_only)
    except KitCompatibilityError:
        raise KitCompatibilityError("INVALID_DRILL_TIP_LENGTH", "A finite drill tip is required.") from None
    if not (nominal_only and tip == 0) and not Fraction("0.05") <= tip <= 10:
        raise KitCompatibilityError("INVALID_DRILL_TIP_LENGTH", "Tip must be in [0.05, 10] mm.")
    return tip


def _parse_steps(raw_steps: Any, *, field_prefix: str, audit: dict, kit_tip: Fraction) -> Tuple[_ParsedStep, ...]:
    if type(raw_steps) is not list or len(raw_steps) < 2:
        raise KitCompatibilityError("INVALID_DRILL_PROTOCOL", f"{field_prefix} needs at least two drill steps.")
    allow = audit.get("allow_two_step_protocol", False)
    error = _protocol_audit_error(allow, audit.get("two_step_rationale"))
    if error:
        raise KitCompatibilityError(error, "Invalid two-step protocol audit.")
    if len(raw_steps) == 2 and not allow:
        raise KitCompatibilityError("SHORT_DRILL_PROTOCOL", "Two-step protocol needs explicit authorization.")
    parsed: List[_ParsedStep] = []
    for idx, entry in enumerate(raw_steps):
        sp = f"{field_prefix}[{idx}]"
        if type(entry) is not dict:
            raise KitCompatibilityError("INVALID_DRILL_STEP", f"{sp} must be a dict object.")
        if "guidance_type" in entry:
            raise KitCompatibilityError("INVALID_GUIDANCE_TYPE", "Only drill_kit can set guidance_type.")
        if "allow_two_step_protocol" in entry or "two_step_rationale" in entry:
            raise KitCompatibilityError("INVALID_DRILL_PROTOCOL", "Two-step audit belongs on the protocol.")
        tip = kit_tip if "tip_length_mm" not in entry else _parse_tip(entry["tip_length_mm"])
        if tip > kit_tip:
            raise KitCompatibilityError("DRILL_STEP_TIP_EXCEEDS_KIT_ENVELOPE", "Step tip exceeds kit envelope.")
        drill_ref = _require_clean_str(entry.get("drill_ref"), field_name=f"{sp}.drill_ref")
        role = _normalize_drill_role(entry.get("role"))
        diam = _to_exact_fraction(entry.get("diameter_mm"), field_name=f"{sp}.diameter_mm")
        wl: Optional[Fraction] = None
        if "working_length_mm" in entry and entry["working_length_mm"] is not None:
            wl = _to_exact_fraction(entry["working_length_mm"], field_name=f"{sp}.working_length_mm")
        collar: Optional[Fraction] = None
        if "collar_height_mm" in entry and entry["collar_height_mm"] is not None:
            collar = _to_exact_fraction(
                entry["collar_height_mm"],
                field_name=f"{sp}.collar_height_mm",
                allow_zero=True,
            )
        is_csk_raw = entry.get("is_countersink", False)
        if type(is_csk_raw) is not bool:
            raise KitCompatibilityError("INVALID_FIELD_TYPE", f"{sp}.is_countersink must be an exact bool.")
        parsed.append(
            _ParsedStep(
                drill_ref=drill_ref,
                role=role,
                diameter_mm=diam,
                working_length_mm=wl,
                collar_height_mm=collar,
                is_countersink=is_csk_raw,
                tip_length_mm=tip,
            )
        )
    if len(parsed) == 2 and (parsed[0].role not in ("initial", "pilot") or parsed[1].role != "final"):
        raise KitCompatibilityError("DRILL_PROTOCOL_BAD_ROLE_ORDER", "Expected initial/pilot followed by final.")
    return tuple(parsed)


def _parse_kit(
    kit_obj: Dict[str, Any],
    *,
    bundle_index: int,
    default_manufacturer: str,
    default_system: str,
    default_catalog_version: str,
    bundle_sleeve_refs: FrozenSet[str],
    field_prefix: str,
) -> _ParsedKit:
    kit_ref = _require_clean_str(kit_obj.get("kit_ref"), field_name=f"{field_prefix}.kit_ref")
    manufacturer = (
        _require_clean_str(kit_obj["manufacturer"], field_name=f"{field_prefix}.manufacturer")
        if "manufacturer" in kit_obj and kit_obj["manufacturer"] is not None
        else default_manufacturer
    )
    system = (
        _require_clean_str(kit_obj["system"], field_name=f"{field_prefix}.system")
        if "system" in kit_obj and kit_obj["system"] is not None
        else default_system
    )
    catalog_version = (
        _require_clean_str(kit_obj["catalog_version"], field_name=f"{field_prefix}.catalog_version")
        if "catalog_version" in kit_obj and kit_obj["catalog_version"] is not None
        else default_catalog_version
    )

    compat_implants = (
        _parse_ref_list(kit_obj["compatible_implant_refs"], field_name=f"{field_prefix}.compatible_implant_refs")
        if "compatible_implant_refs" in kit_obj and kit_obj["compatible_implant_refs"] is not None
        else frozenset()
    )

    sleeve_refs_explicit = "compatible_sleeve_refs" in kit_obj and kit_obj["compatible_sleeve_refs"] is not None
    explicit_sleeves = (
        _parse_ref_list(kit_obj["compatible_sleeve_refs"], field_name=f"{field_prefix}.compatible_sleeve_refs")
        if sleeve_refs_explicit
        else frozenset()
    )

    avail_raw = kit_obj.get("available_drill_lengths_mm")
    avail_lengths: List[Fraction] = []
    if avail_raw is not None:
        if type(avail_raw) is not list:
            raise KitCompatibilityError(
                "INVALID_FIELD_TYPE",
                f"{field_prefix}.available_drill_lengths_mm must be a list of numbers.",
            )
        seen_len: set[Fraction] = set()
        for idx, lv in enumerate(avail_raw):
            lf = _to_exact_fraction(lv, field_name=f"{field_prefix}.available_drill_lengths_mm[{idx}]")
            if lf not in seen_len:
                seen_len.add(lf)
                avail_lengths.append(lf)
        avail_lengths.sort()

    # An absent guidance_type stays None: the row is still parsed so its
    # dimensions can be shown, and _stop_decision blocks every combination.
    mode: Optional[str] = None
    if "guidance_type" in kit_obj:
        mode = kit_obj["guidance_type"]
        if type(mode) is not str or mode not in ALLOWED_GUIDANCE_TYPES:
            raise KitCompatibilityError("INVALID_GUIDANCE_TYPE", "Unknown drill kit guidance type.")
        if mode != "c_stop" and kit_obj.get("drill_stop") is not None:
            raise KitCompatibilityError("CONFLICTING_GUIDANCE_FIELDS", "Only c_stop permits a separate drill_stop.")
    # Only such an undeclared, display-only row may omit the tip envelope.
    proto_raw = kit_obj.get("drill_protocol")
    nominal_only = mode is None and not _declares_step_tip(proto_raw)
    raw_tip = kit_obj.get("drill_tip_length_mm", 0 if nominal_only else None)
    drill_tip_mm = _parse_tip(raw_tip, nominal_only=nominal_only)

    hp_head_mm: Optional[Fraction] = None
    hp_head_candidates: List[Fraction] = []
    if "handpiece_head_height_mm" in kit_obj and kit_obj["handpiece_head_height_mm"] is not None:
        hp_head_candidates.append(
            _to_exact_fraction(
                kit_obj["handpiece_head_height_mm"],
                field_name=f"{field_prefix}.handpiece_head_height_mm",
            )
        )
    if "handpiece" in kit_obj and kit_obj["handpiece"] is not None:
        hp = kit_obj["handpiece"]
        if type(hp) is not dict:
            raise KitCompatibilityError("INVALID_HANDPIECE", f"{field_prefix}.handpiece must be a dict object.")
        if "kit_ref" in hp and hp["kit_ref"] is not None:
            hp_kit_ref = _require_clean_str(hp["kit_ref"], field_name=f"{field_prefix}.handpiece.kit_ref")
            if hp_kit_ref != kit_ref:
                raise KitCompatibilityError(
                    "INVALID_HANDPIECE",
                    f"{field_prefix}.handpiece.kit_ref does not match drill kit ref.",
                )
        for key_name in ("handpiece_head_height_mm", "head_height_mm"):
            if key_name in hp and hp[key_name] is not None:
                hp_head_candidates.append(
                    _to_exact_fraction(hp[key_name], field_name=f"{field_prefix}.handpiece.{key_name}")
                )
    if hp_head_candidates:
        first_hp = hp_head_candidates[0]
        if any(cand != first_hp for cand in hp_head_candidates[1:]):
            raise KitCompatibilityError(
                "INVALID_HANDPIECE",
                f"{field_prefix}: conflicting handpiece head height declarations.",
            )
        hp_head_mm = first_hp

    key_od, key_id = _parse_key_dims(kit_obj, field_prefix=field_prefix)

    stop_inner_mm: Optional[Fraction] = None
    stop_outer_mm: Optional[Fraction] = None
    stop_obj = kit_obj.get("drill_stop")
    if stop_obj is not None:
        if type(stop_obj) is not dict:
            raise KitCompatibilityError("INVALID_DRILL_STOP", f"{field_prefix}.drill_stop must be a dict object.")
        s_in = _to_exact_fraction(stop_obj.get("inner_diameter_mm"), field_name=f"{field_prefix}.drill_stop.inner_diameter_mm")
        s_out = _to_exact_fraction(stop_obj.get("outer_diameter_mm"), field_name=f"{field_prefix}.drill_stop.outer_diameter_mm")
        s_wall = _to_exact_fraction(stop_obj.get("min_wall_mm"), field_name=f"{field_prefix}.drill_stop.min_wall_mm")
        s_ang = _to_exact_fraction(stop_obj.get("opening_angle_deg"), field_name=f"{field_prefix}.drill_stop.opening_angle_deg")
        if s_out <= s_in or (s_out - s_in) < 2 * s_wall or s_ang >= Fraction(360):
            raise KitCompatibilityError("INVALID_DRILL_STOP", f"{field_prefix}.drill_stop geometry violates physical invariants.")
        stop_inner_mm = s_in
        stop_outer_mm = s_out

    final_drill_diam: Optional[Fraction] = None
    if "final_drill_diameter_mm" in kit_obj and kit_obj["final_drill_diameter_mm"] is not None:
        final_drill_diam = _to_exact_fraction(
            kit_obj["final_drill_diameter_mm"],
            field_name=f"{field_prefix}.final_drill_diameter_mm",
        )

    extra_roles: List[str] = []
    if "drill_roles" in kit_obj and kit_obj["drill_roles"] is not None:
        if type(kit_obj["drill_roles"]) is not list:
            raise KitCompatibilityError("INVALID_FIELD_TYPE", f"{field_prefix}.drill_roles must be a list of strings.")
        for r_item in kit_obj["drill_roles"]:
            extra_roles.append(_normalize_drill_role(r_item))

    protocols: List[_ParsedProtocol] = []
    has_structured_protocols = False
    if proto_raw is not None:
        if type(proto_raw) is not list:
            raise KitCompatibilityError("INVALID_DRILL_PROTOCOL", f"{field_prefix}.drill_protocol must be a list.")
        if proto_raw:
            is_flat = all(
                type(x) is dict and "steps" not in x and ("drill_ref" in x or "diameter_mm" in x)
                for x in proto_raw
            )
            if is_flat:
                steps = _parse_steps(proto_raw, field_prefix=f"{field_prefix}.drill_protocol",
                                     audit=kit_obj, kit_tip=drill_tip_mm)
                protocols.append(
                    _ParsedProtocol(
                        implant_ref=None,
                        sleeve_ref=None,
                        steps=steps,
                        key_od_mm=None,
                        key_id_mm=None,
                        flat_mode=True,
                    )
                )
            else:
                has_structured_protocols = True
                if "allow_two_step_protocol" in kit_obj or "two_step_rationale" in kit_obj:
                    raise KitCompatibilityError("INVALID_DRILL_PROTOCOL", "Structured audit belongs on each protocol.")
                seen_pairs: set[Tuple[str, str]] = set()
                for p_idx, p_entry in enumerate(proto_raw):
                    pp = f"{field_prefix}.drill_protocol[{p_idx}]"
                    if type(p_entry) is not dict:
                        raise KitCompatibilityError("INVALID_DRILL_PROTOCOL", f"{pp} must be a dict object.")
                    p_imp = _require_clean_str(p_entry.get("implant_ref"), field_name=f"{pp}.implant_ref")
                    p_slv = _require_clean_str(p_entry.get("sleeve_ref"), field_name=f"{pp}.sleeve_ref")
                    pair = (p_imp, p_slv)
                    if pair in seen_pairs:
                        raise KitCompatibilityError(
                            "DUPLICATE_PROTOCOL",
                            f"{pp} duplicates an existing (implant_ref, sleeve_ref) protocol entry.",
                        )
                    seen_pairs.add(pair)
                    if "guidance_type" in p_entry:
                        raise KitCompatibilityError("INVALID_GUIDANCE_TYPE", "Only drill_kit can set guidance_type.")
                    p_steps = _parse_steps(p_entry.get("steps"), field_prefix=f"{pp}.steps",
                                           audit=p_entry, kit_tip=drill_tip_mm)
                    p_kod, p_kid = _parse_key_dims(p_entry, field_prefix=pp)
                    protocols.append(
                        _ParsedProtocol(
                            implant_ref=p_imp,
                            sleeve_ref=p_slv,
                            steps=p_steps,
                            key_od_mm=p_kod,
                            key_id_mm=p_kid,
                            flat_mode=False,
                            key_height_mm=_optional_dimension(p_entry, "key_height_mm"),
                            stopper_diameter_mm=_optional_dimension(p_entry, "stopper_diameter_mm"),
                        )
                    )

    if sleeve_refs_explicit:
        compat_sleeves = explicit_sleeves
    elif has_structured_protocols:
        # Without explicit compatible_sleeve_refs, only same-bundle sleeves referenced in drill_protocol qualify.
        compat_sleeves = frozenset(
            p.sleeve_ref
            for p in protocols
            if p.sleeve_ref is not None and p.sleeve_ref in bundle_sleeve_refs
        )
    else:
        compat_sleeves = frozenset()

    return _ParsedKit(
        bundle_index=bundle_index,
        manufacturer=manufacturer,
        system=system,
        catalog_version=catalog_version,
        kit_ref=kit_ref,
        compatible_implant_refs=compat_implants,
        compatible_sleeve_refs=compat_sleeves,
        sleeve_refs_explicit=sleeve_refs_explicit,
        available_drill_lengths_mm=tuple(avail_lengths),
        drill_tip_length_mm=drill_tip_mm,
        handpiece_head_height_mm=hp_head_mm,
        key_od_mm=key_od,
        key_id_mm=key_id,
        drill_stop_inner_mm=stop_inner_mm,
        drill_stop_outer_mm=stop_outer_mm,
        protocols=tuple(protocols),
        has_structured_protocols=has_structured_protocols,
        final_drill_diameter_mm=final_drill_diam,
        extra_roles=tuple(extra_roles),
        guidance_type=mode,
        key_height_mm=_optional_dimension(kit_obj, "key_height_mm"),
        stopper_diameter_mm=_optional_dimension(kit_obj, "stopper_diameter_mm"),
    )


def _stop_decision(
    guidance_type: Optional[str],
    working: Optional[Fraction],
    reach: Fraction,
    stop_tolerance: Fraction,
    declared_collar: Optional[Fraction] = None,
) -> Tuple[Tuple[str, ...], Optional[Fraction]]:
    """The one depth rule for a drill step: ``(block reasons, collar)``.

    ``collar`` is ``W - R`` and is returned only with no block reason. A
    combination is compatible only when this clears its final step, so no
    data source can reach ``compatible=True`` by another route. Exact
    Fractions, no tolerance at the boundary:

    * guidance type absent or unknown -> block;
    * W absent -> block, W is never taken from another length or from R;
    * W < R -> block;
    * W == R -> block for ``c_stop``; a vendor stop passes with collar 0;
    * W > R -> collar is W - R;
    * a declared collar must equal W - R (absent is also accepted).
    """
    if type(guidance_type) is not str or guidance_type not in ALLOWED_GUIDANCE_TYPES:
        return ("MISSING_GUIDANCE_TYPE",), None
    if working is None:
        return ("DRILL_PROTOCOL_INVALID",), None
    gap = working - reach
    reasons: List[str] = []
    if gap < 0 or (gap == 0 and guidance_type not in VENDOR_STOP_TYPES):
        reasons.append("DRILL_LENGTH_INSUFFICIENT")
    elif gap > stop_tolerance:
        reasons.append("DRILL_LENGTH_OUT_OF_STOP_TOLERANCE")
    if declared_collar is not None and declared_collar != gap:
        reasons.append("DRILL_PROTOCOL_INVALID")
    return (tuple(reasons), None) if reasons else ((), gap)


def _evaluate_combo(
    implant: _ParsedImplant,
    sleeve: _ParsedSleeve,
    kit: _ParsedKit,
    *,
    min_radial_clearance: Fraction,
    max_radial_clearance: Fraction,
    stop_tolerance: Fraction,
    max_opening: Fraction,
    posterior_margin: Fraction,
    demo_only: bool,
) -> CompatibilityCombo:
    reason_codes: List[str] = []
    warning_codes: List[str] = []

    def add_reason(code: str) -> None:
        if code not in reason_codes:
            reason_codes.append(code)

    def add_warning(code: str) -> None:
        if code not in warning_codes:
            warning_codes.append(code)

    if demo_only:
        add_warning("DEMO_ONLY_UNVERIFIED_CATALOG")

    # 1. Vendor & Kit Membership Match
    imp_mfg = _fold_confusable_text(implant.manufacturer)
    slv_mfg = _fold_confusable_text(sleeve.manufacturer)
    kit_mfg = _fold_confusable_text(kit.manufacturer)
    is_cross_vendor = not (imp_mfg == kit_mfg and slv_mfg == kit_mfg)

    imp_declared = implant.ref in kit.compatible_implant_refs
    slv_declared = sleeve.ref in kit.compatible_sleeve_refs
    same_vendor_version_mismatch = (
        not is_cross_vendor
        and (
            implant.catalog_version != kit.catalog_version
            or sleeve.catalog_version != kit.catalog_version
        )
    )

    cross_vendor_explicit = False
    if not imp_declared or not slv_declared or same_vendor_version_mismatch:
        add_reason("CROSS_KIT_MISMATCH")
    elif is_cross_vendor:
        if kit.sleeve_refs_explicit:
            cross_vendor_explicit = True
            add_warning("CROSS_VENDOR_EXPLICIT_DECLARATION")
        else:
            add_reason("CROSS_KIT_MISMATCH")

    # 2. Match protocol & inspect roles (including strict cortical/countersink partial-depth guard)
    matched_proto: Optional[_ParsedProtocol] = None
    if kit.has_structured_protocols:
        for proto in kit.protocols:
            if proto.implant_ref == implant.ref and proto.sleeve_ref == sleeve.ref:
                matched_proto = proto
                break
        if matched_proto is None:
            add_reason("MISSING_DRILL_PROTOCOL")
    elif kit.protocols:
        matched_proto = kit.protocols[0]

    for extra_role in kit.extra_roles:
        if extra_role in PARTIAL_DEPTH_BLOCKED_ROLES:
            add_reason("UNMODELLED_PARTIAL_DEPTH_ROLE")
        elif extra_role not in _KNOWN_DRILL_ROLES:
            add_reason("INVALID_DRILL_ROLE")

    final_drill_diam: Optional[Fraction] = None
    if matched_proto is not None:
        seen_d_refs: set[str] = set()
        prev_diam: Optional[Fraction] = None
        prev_stage = -1
        for step in matched_proto.steps:
            if step.drill_ref in seen_d_refs:
                add_reason("DRILL_PROTOCOL_INVALID")
            seen_d_refs.add(step.drill_ref)

            if step.role in PARTIAL_DEPTH_BLOCKED_ROLES or step.is_countersink:
                add_reason("UNMODELLED_PARTIAL_DEPTH_ROLE")
            elif step.role not in _KNOWN_DRILL_ROLES:
                add_reason("INVALID_DRILL_ROLE")
            else:
                stage = _DRILL_ROLE_STAGE[step.role]
                if stage < prev_stage:
                    add_reason("DRILL_PROTOCOL_INVALID")
                prev_stage = stage

            if prev_diam is not None and step.diameter_mm <= prev_diam:
                add_reason("DRILL_PROTOCOL_INVALID")
            prev_diam = step.diameter_mm

            if step.diameter_mm > implant.diameter_mm:
                add_reason("DRILL_PROTOCOL_INVALID")

        full_depth_diams = [
            st.diameter_mm
            for st in matched_proto.steps
            if not st.is_countersink and st.role not in PARTIAL_DEPTH_BLOCKED_ROLES
        ]
        if full_depth_diams:
            final_drill_diam = max(full_depth_diams)
        elif matched_proto.steps:
            final_drill_diam = max(st.diameter_mm for st in matched_proto.steps)
        if kit.final_drill_diameter_mm is not None and final_drill_diam is not None:
            if final_drill_diam > kit.final_drill_diameter_mm:
                add_reason("DRILL_PROTOCOL_INVALID")
    elif kit.final_drill_diameter_mm is not None:
        final_drill_diam = kit.final_drill_diameter_mm
        if final_drill_diam > implant.diameter_mm:
            add_reason("DRILL_PROTOCOL_INVALID")
    elif not kit.has_structured_protocols:
        add_reason("MISSING_DRILL_PROTOCOL")

    # 3. Radial Bore Clearance (exact Fraction — direct drill or declared drill-key sleeve)
    eff_key_od: Optional[Fraction] = None
    eff_key_id: Optional[Fraction] = None
    if matched_proto is not None and (matched_proto.key_od_mm is not None or matched_proto.key_id_mm is not None):
        eff_key_od = matched_proto.key_od_mm
        eff_key_id = matched_proto.key_id_mm
    elif sleeve.key_od_mm is not None or sleeve.key_id_mm is not None:
        eff_key_od = sleeve.key_od_mm
        eff_key_id = sleeve.key_id_mm
    elif kit.key_od_mm is not None or kit.key_id_mm is not None:
        eff_key_od = kit.key_od_mm
        eff_key_id = kit.key_id_mm

    if eff_key_id is not None and eff_key_od is None:
        add_reason("DRILL_PROTOCOL_INVALID")
    if eff_key_od is not None and eff_key_id is not None and eff_key_id >= eff_key_od:
        add_reason("DRILL_PROTOCOL_INVALID")

    sleeve_id = sleeve.inner_diameter_mm
    key_height = Fraction(0)
    sources = (matched_proto, sleeve, kit)
    if kit.guidance_type == "sleeve_in_sleeve":
        if eff_key_od is None or eff_key_id is None:
            add_reason("INVALID_KEY_GEOMETRY")
        height = next((s.key_height_mm for s in sources if s and s.key_height_mm is not None), None)
        if height is None:
            add_reason("INVALID_KEY_HEIGHT")
        else:
            key_height = height
    elif kit.guidance_type == "integrated_collar":
        eff_key_od = eff_key_id = None
        stopper = next((s.stopper_diameter_mm for s in sources if s and s.stopper_diameter_mm is not None), None)
        if stopper is None or stopper <= sleeve_id:
            add_reason("STOPPER_CANNOT_SEAT_ON_SLEEVE")
    radial_clearance: Optional[Fraction] = None
    drill_to_key_radial: Optional[Fraction] = None
    clearance_mode = "missing"

    if kit.guidance_type == "c_stop" and kit.drill_stop_inner_mm is None:
        add_reason("MISSING_DRILL_STOP")
    if kit.drill_stop_inner_mm is not None and kit.drill_stop_outer_mm is not None:
        contact_diam = sleeve.lip_diameter_mm if sleeve.lip_diameter_mm is not None else sleeve.outer_diameter_mm
        if kit.drill_stop_inner_mm >= contact_diam or kit.drill_stop_outer_mm <= sleeve_id:
            add_reason("DRILL_STOP_SEAT_MISMATCH")

    if final_drill_diam is not None:
        # Never permit a drill wider than or equal to the sleeve inner diameter.
        if final_drill_diam >= sleeve_id:
            add_reason("DRILL_EXCEEDS_SLEEVE_ID")
            if kit.guidance_type == "integrated_collar":
                add_reason("DRILL_EXCEEDS_SLEEVE_BORE")
        if kit.drill_stop_inner_mm is not None and final_drill_diam >= kit.drill_stop_inner_mm:
            add_reason("DRILL_EXCEEDS_STOP_BORE")

    if eff_key_od is not None:
        clearance_mode = "drill_key"
        if eff_key_od >= sleeve_id:
            add_reason("KEY_EXCEEDS_SLEEVE_ID")
        radial_clearance = (sleeve_id - eff_key_od) / 2
        if radial_clearance > 0:
            if radial_clearance < min_radial_clearance:
                add_reason("RADIAL_CLEARANCE_TOO_TIGHT")
            elif radial_clearance > max_radial_clearance:
                add_reason("RADIAL_CLEARANCE_TOO_LOOSE")
        elif radial_clearance == 0:
            add_reason("KEY_EXCEEDS_SLEEVE_ID")

        if eff_key_id is not None and final_drill_diam is not None:
            if final_drill_diam >= eff_key_id:
                add_reason("DRILL_EXCEEDS_KEY_ID")
            else:
                drill_to_key_radial = (eff_key_id - final_drill_diam) / 2
                if drill_to_key_radial < min_radial_clearance:
                    add_reason("RADIAL_CLEARANCE_TOO_TIGHT")
                elif drill_to_key_radial > max_radial_clearance:
                    add_reason("RADIAL_CLEARANCE_TOO_LOOSE")
        elif eff_key_id is None and final_drill_diam is not None and final_drill_diam >= eff_key_od:
            # Physically impossible for a drill >= key outer diameter to pass through the key.
            add_reason("DRILL_EXCEEDS_KEY_ID")
    elif final_drill_diam is not None:
        clearance_mode = "direct_drill"
        radial_clearance = (sleeve_id - final_drill_diam) / 2
        if radial_clearance > 0:
            if radial_clearance < min_radial_clearance:
                add_reason("RADIAL_CLEARANCE_TOO_TIGHT")
            elif radial_clearance > max_radial_clearance:
                add_reason("RADIAL_CLEARANCE_TOO_LOOSE")

    # 4. Vertical Stack-Up & Total Drilling Depth Budget (exact Fraction)
    required_drill_len = (
        implant.length_mm + sleeve.offset_mm + sleeve.height_mm + sleeve.lip_height_mm + key_height
    )
    # The displayed reach, working length and collar must describe the same
    # drill. Mouth opening below still accounts for the entire sequence.
    steps = matched_proto.steps if matched_proto else ()
    final_tip = steps[-1].tip_length_mm if steps else kit.drill_tip_length_mm
    required_reach_with_tip = required_drill_len + final_tip
    free_drilling_dist = sleeve.offset_mm + implant.length_mm

    max_apical_dev: Optional[float] = None
    drill_fits_bore = (
        "DRILL_EXCEEDS_SLEEVE_ID" not in reason_codes
        and "KEY_EXCEEDS_SLEEVE_ID" not in reason_codes
        and "DRILL_EXCEEDS_KEY_ID" not in reason_codes
    )
    if drill_fits_bore and radial_clearance is not None and radial_clearance > 0:
        total_radial_play = radial_clearance
        if eff_key_od is not None and eff_key_id is not None:
            if drill_to_key_radial is None or drill_to_key_radial <= 0:
                total_radial_play = Fraction(0)
            else:
                total_radial_play = radial_clearance + drill_to_key_radial
        if total_radial_play > 0:
            dev_frac = total_radial_play + free_drilling_dist * (
                (2 * total_radial_play) / sleeve.height_mm
            )
            max_apical_dev = _frac_to_float(dev_frac)

    matched_drill_len: Optional[Fraction] = None
    stop_collar_h: Optional[Fraction] = None
    max_step_working_len: Optional[Fraction] = None
    avail_set = set(kit.available_drill_lengths_mm)
    if not avail_set:
        add_reason("MISSING_DRILL_LENGTHS")

    # Every step, from every data source, goes through _stop_decision. A kit
    # with no steps has no final W, and available lengths never stand in for it.
    final_working: Optional[Fraction] = None
    final_reasons, final_collar = _stop_decision(kit.guidance_type, None, required_reach_with_tip, stop_tolerance)
    for step in steps:
        working = step.working_length_mm
        final_working = working
        final_reasons, final_collar = _stop_decision(
            kit.guidance_type, working, required_drill_len + step.tip_length_mm,
            stop_tolerance, step.collar_height_mm,
        )
        for code in final_reasons:
            add_reason(code)
        if working is None:
            continue
        if max_step_working_len is None or working > max_step_working_len:
            max_step_working_len = working
        if avail_set and working not in avail_set:
            add_reason("DRILL_LENGTH_OUT_OF_STOP_TOLERANCE")
    for code in final_reasons:
        add_reason(code)
    if final_collar is not None and final_working in avail_set:
        matched_drill_len = final_working
        stop_collar_h = final_collar

    # 5. Posterior Mouth-Opening Feasibility (exact Fraction, including drill tip length)
    hp_head_h = kit.handpiece_head_height_mm
    total_vertical_clearance: Optional[Fraction] = None
    actual_frac: Optional[Fraction] = None
    actual_vertical_clearance: Optional[float] = None
    mouth_feasibility = "UNKNOWN"
    posterior_warning = False

    if hp_head_h is None:
        add_reason("HANDPIECE_HEAD_HEIGHT_MISSING")
    else:
        longest_tip = max((s.tip_length_mm for s in steps), default=kit.drill_tip_length_mm)
        total_vertical_clearance = required_drill_len + longest_tip + hp_head_h
        effective_selected_len: Optional[Fraction] = matched_drill_len
        if max_step_working_len is not None:
            if effective_selected_len is None or max_step_working_len > effective_selected_len:
                effective_selected_len = max_step_working_len
        if effective_selected_len is not None:
            actual_frac = effective_selected_len + hp_head_h
            actual_vertical_clearance = _frac_to_float(actual_frac)
        warn_cutoff = max_opening - posterior_margin
        if total_vertical_clearance > max_opening:
            mouth_feasibility = "INSUFFICIENT_OPENING"
            posterior_warning = True
            add_reason("MOUTH_OPENING_INSUFFICIENT")
            add_warning("POSTERIOR_MOLAR_ACCESS_WARNING")
        elif actual_frac is not None and actual_frac > max_opening:
            mouth_feasibility = "INSUFFICIENT_OPENING"
            posterior_warning = True
            add_warning("SELECTED_DRILL_EXCEEDS_OPENING")
            add_reason("MOUTH_OPENING_INSUFFICIENT")
            add_warning("POSTERIOR_MOLAR_ACCESS_WARNING")
        elif total_vertical_clearance > warn_cutoff or (actual_frac is not None and actual_frac > warn_cutoff):
            mouth_feasibility = "POSTERIOR_MOLAR_ACCESS_WARNING"
            posterior_warning = True
            add_warning("POSTERIOR_MOLAR_ACCESS_WARNING")
        else:
            mouth_feasibility = "CLEAR"

    if stop_collar_h is None and not reason_codes:
        add_reason("DRILL_PROTOCOL_INVALID")
    compatible = len(reason_codes) == 0 and stop_collar_h is not None
    if not compatible:
        # Retain the opening diagnostics above, but never recommend a blocked drill or stop.
        matched_drill_len = stop_collar_h = None
    return CompatibilityCombo(
        implant_ref=implant.ref,
        implant_manufacturer=implant.manufacturer,
        implant_system=implant.system,
        implant_diameter_mm=_frac_to_float(implant.diameter_mm),
        implant_length_mm=_frac_to_float(implant.length_mm),
        sleeve_ref=sleeve.ref,
        sleeve_manufacturer=sleeve.manufacturer,
        sleeve_system=sleeve.system,
        sleeve_id_mm=_frac_to_float(sleeve.inner_diameter_mm),
        sleeve_height_mm=_frac_to_float(sleeve.height_mm),
        sleeve_offset_mm=_frac_to_float(sleeve.offset_mm),
        sleeve_lip_height_mm=_frac_to_float(sleeve.lip_height_mm),
        kit_ref=kit.kit_ref,
        kit_manufacturer=kit.manufacturer,
        kit_system=kit.system,
        compatible=compatible,
        clearance_mode=clearance_mode,
        final_drill_diameter_mm=_frac_to_float(final_drill_diam) if final_drill_diam is not None else None,
        key_od_mm=_frac_to_float(eff_key_od) if eff_key_od is not None else None,
        key_id_mm=_frac_to_float(eff_key_id) if eff_key_id is not None else None,
        key_height_mm=_frac_to_float(key_height) if key_height else None,
        radial_clearance_mm=_frac_to_float(radial_clearance) if radial_clearance is not None else None,
        radial_clearance_exact=_frac_to_exact_str(radial_clearance) if radial_clearance is not None else None,
        drill_to_key_radial_clearance_mm=(
            _frac_to_float(drill_to_key_radial) if drill_to_key_radial is not None else None
        ),
        drill_to_key_radial_clearance_exact=(
            _frac_to_exact_str(drill_to_key_radial) if drill_to_key_radial is not None else None
        ),
        required_drill_length_mm=_frac_to_float(required_drill_len),
        required_drill_length_exact=_frac_to_exact_str(required_drill_len),
        drill_tip_length_mm=_frac_to_float(kit.drill_tip_length_mm),
        required_reach_with_tip_mm=_frac_to_float(required_reach_with_tip),
        required_reach_with_tip_exact=_frac_to_exact_str(required_reach_with_tip),
        matched_drill_length_mm=_frac_to_float(matched_drill_len) if matched_drill_len is not None else None,
        matched_drill_length_exact=_frac_to_exact_str(matched_drill_len) if matched_drill_len is not None else None,
        stop_collar_height_mm=_frac_to_float(stop_collar_h) if stop_collar_h is not None else None,
        stop_collar_height_exact=_frac_to_exact_str(stop_collar_h) if stop_collar_h is not None else None,
        handpiece_head_height_mm=_frac_to_float(hp_head_h) if hp_head_h is not None else None,
        total_vertical_clearance_mm=(
            _frac_to_float(total_vertical_clearance) if total_vertical_clearance is not None else None
        ),
        total_vertical_clearance_exact=(
            _frac_to_exact_str(total_vertical_clearance) if total_vertical_clearance is not None else None
        ),
        actual_vertical_clearance_mm=actual_vertical_clearance,
        actual_vertical_clearance_exact=_frac_to_exact_str(actual_frac) if actual_frac is not None else None,
        free_drilling_distance_mm=_frac_to_float(free_drilling_dist),
        max_apical_lateral_deviation_mm=max_apical_dev,
        mouth_opening_feasibility=mouth_feasibility,
        posterior_access_warning=posterior_warning,
        cross_vendor_explicit=cross_vendor_explicit,
        reason_codes=tuple(reason_codes),
        reason_vi=_format_reasons_vi(reason_codes),
        warning_codes=tuple(warning_codes),
        warnings_vi=_format_warnings_vi(warning_codes),
        requires_doctor_confirmation=True,
    )


def build_kit_compatibility_matrix(
    catalog_bundles: Sequence[Dict[str, Any]],
    *,
    require_verified_vendor: bool = True,
    max_interincisal_opening_mm: Any = DEFAULT_MAX_INTERINCISAL_OPENING_MM,
    posterior_warning_margin_mm: Any = DEFAULT_POSTERIOR_WARNING_MARGIN_MM,
    min_radial_clearance_mm: Any = DEFAULT_MIN_RADIAL_CLEARANCE_MM,
    max_radial_clearance_mm: Any = DEFAULT_MAX_RADIAL_CLEARANCE_MM,
    stop_tolerance_mm: Any = DEFAULT_STOP_TOLERANCE_MM,
) -> KitCompatibilityMatrix:
    """Build an exact-rational multi-vendor compatibility matrix from caller-supplied bundles.

    Args:
        catalog_bundles: Sequence of vendor catalog bundle dicts (``units="mm"``).
        require_verified_vendor: When ``True`` (default), rejects any bundle carrying
            synthetic/placeholder/template markers or lacking explicit human verification
            with ``KitCompatibilityError(code="SYNTHETIC_CATALOG_BLOCKED")``. When
            ``False``, allows sandbox/demo inspection strictly stamped ``demo_only=True``.
        max_interincisal_opening_mm: Patient max interincisal opening (default ``40.0 mm``).
        posterior_warning_margin_mm: Warning margin below max opening (default ``5.0 mm``).
        min_radial_clearance_mm: Minimum radial clearance per side (default ``0.05 mm``).
        max_radial_clearance_mm: Maximum radial clearance per side (default ``0.30 mm``).
        stop_tolerance_mm: Maximum positive drill-stop over-length slack (default ``0.50 mm``;
            under-drilling is never permitted).

    Returns:
        Frozen :class:`KitCompatibilityMatrix`.
    """
    if type(require_verified_vendor) is not bool:
        raise KitCompatibilityError("INVALID_PARAMETER", "require_verified_vendor must be an exact bool.")

    if isinstance(catalog_bundles, (str, bytes)) or not isinstance(catalog_bundles, Sequence) or not catalog_bundles:
        raise KitCompatibilityError("EMPTY_BUNDLES", "catalog_bundles must be a non-empty sequence of bundle dicts.")

    max_opening_f = _to_exact_fraction(
        max_interincisal_opening_mm,
        field_name="max_interincisal_opening_mm",
        allow_str=True,
    )
    post_margin_f = _to_exact_fraction(
        posterior_warning_margin_mm,
        field_name="posterior_warning_margin_mm",
        allow_zero=True,
        allow_str=True,
    )
    if post_margin_f >= max_opening_f:
        raise KitCompatibilityError(
            "INVALID_PARAMETER",
            "posterior_warning_margin_mm must be strictly less than max_interincisal_opening_mm.",
        )
    min_rad_f = _to_exact_fraction(
        min_radial_clearance_mm,
        field_name="min_radial_clearance_mm",
        allow_zero=False,
        allow_str=True,
    )
    max_rad_f = _to_exact_fraction(
        max_radial_clearance_mm,
        field_name="max_radial_clearance_mm",
        allow_zero=False,
        allow_str=True,
    )
    if max_rad_f < min_rad_f:
        raise KitCompatibilityError(
            "INVALID_PARAMETER",
            "max_radial_clearance_mm must be >= min_radial_clearance_mm.",
        )
    stop_tol_f = _to_exact_fraction(
        stop_tolerance_mm,
        field_name="stop_tolerance_mm",
        allow_zero=True,
        allow_str=True,
    )

    demo_only = not require_verified_vendor
    implants: List[_ParsedImplant] = []
    sleeves: List[_ParsedSleeve] = []
    kits: List[_ParsedKit] = []
    seen_implant_refs: set[str] = set()
    seen_sleeve_refs: set[str] = set()
    seen_kit_refs: set[str] = set()

    for b_idx, bundle in enumerate(catalog_bundles):
        bp = f"bundle[{b_idx}]"
        if type(bundle) is not dict:
            raise KitCompatibilityError("INVALID_BUNDLE", f"{bp} must be an exact dict object.")
        if "guidance_type" in bundle:
            raise KitCompatibilityError("INVALID_GUIDANCE_TYPE", "Only drill_kit can set guidance_type.")
        _assert_exact_json_container_types(bundle, field_name=bp)

        # Zero-echo PHI & F06 scans ALWAYS run (even in demo_only mode).
        phi_hits = scan_catalog_phi(bundle, target="catalog")
        if phi_hits:
            raise KitCompatibilityError("PHI_DETECTED", f"{bp} rejected by zero-echo PHI/path guard.")
        f06_hits = scan_catalog_f06(_sanitize_bundle_for_f06(bundle), target="catalog")
        if f06_hits:
            raise KitCompatibilityError("F06_DENSITY_CLAIM_DETECTED", f"{bp} rejected by zero-echo F06 guard.")

        # Units MUST always be exact 'mm' (root and nested).
        if type(bundle.get("units")) is not str or bundle.get("units") != REQUIRED_UNIT:
            raise KitCompatibilityError("INVALID_UNITS", f"{bp}.units must be exact string 'mm'.")
        _scan_units_mm(bundle, include_root=False)

        # Block SYNTHETIC / placeholder / template / unverified bundles when require_verified_vendor=True.
        if require_verified_vendor:
            _check_verified_vendor_bundle(bundle, bundle_index=b_idx)

        manufacturer = _require_clean_str(bundle.get("manufacturer"), field_name=f"{bp}.manufacturer")
        system = _require_clean_str(bundle.get("system"), field_name=f"{bp}.system")
        catalog_version = _require_clean_str(bundle.get("catalog_version"), field_name=f"{bp}.catalog_version")

        # Parse implants (items).
        items_raw = bundle.get("items", [])
        if type(items_raw) is not list:
            raise KitCompatibilityError("INVALID_FIELD_TYPE", f"{bp}.items must be a list.")
        for i_idx, entry in enumerate(items_raw):
            ip = f"{bp}.items[{i_idx}]"
            if type(entry) is not dict:
                raise KitCompatibilityError("INVALID_ITEM", f"{ip} must be a dict object.")
            if "component" in entry and (type(entry["component"]) is not str or entry["component"] != "implant"):
                raise KitCompatibilityError("INVALID_ITEM", f"{ip}.component must be 'implant' when specified.")
            i_ref = _require_clean_str(entry.get("ref"), field_name=f"{ip}.ref")
            if "catalog_ref" in entry and entry["catalog_ref"] is not None:
                i_cref = _require_clean_str(entry["catalog_ref"], field_name=f"{ip}.catalog_ref")
                if i_cref != i_ref:
                    raise KitCompatibilityError("INVALID_ITEM", f"{ip}.catalog_ref must match ref.")
            if i_ref in seen_implant_refs:
                raise KitCompatibilityError("DUPLICATE_COMPONENT_REF", f"Duplicate implant ref detected in {ip}.")
            seen_implant_refs.add(i_ref)
            i_mfg = (
                _require_clean_str(entry["manufacturer"], field_name=f"{ip}.manufacturer")
                if "manufacturer" in entry and entry["manufacturer"] is not None
                else manufacturer
            )
            i_sys = (
                _require_clean_str(entry["system"], field_name=f"{ip}.system")
                if "system" in entry and entry["system"] is not None
                else system
            )
            i_diam = _to_exact_fraction(entry.get("diameter_mm"), field_name=f"{ip}.diameter_mm")
            i_len = _to_exact_fraction(entry.get("length_mm"), field_name=f"{ip}.length_mm")
            implants.append(
                _ParsedImplant(
                    bundle_index=b_idx,
                    manufacturer=i_mfg,
                    system=i_sys,
                    catalog_version=catalog_version,
                    ref=i_ref,
                    diameter_mm=i_diam,
                    length_mm=i_len,
                )
            )

        # Parse sleeves (components).
        comps_raw = bundle.get("components", [])
        if type(comps_raw) is not list:
            raise KitCompatibilityError("INVALID_FIELD_TYPE", f"{bp}.components must be a list.")
        bundle_sleeve_refs: List[str] = []
        for c_idx, row in enumerate(comps_raw):
            cp = f"{bp}.components[{c_idx}]"
            if type(row) is not dict:
                raise KitCompatibilityError("INVALID_COMPONENT", f"{cp} must be a dict object.")
            comp_kind = row.get("component")
            if comp_kind not in ("sleeve", "drill_sleeve"):
                continue
            s_ref = _require_clean_str(row.get("ref"), field_name=f"{cp}.ref")
            if "catalog_ref" in row and row["catalog_ref"] is not None:
                s_cref = _require_clean_str(row["catalog_ref"], field_name=f"{cp}.catalog_ref")
                if s_cref != s_ref:
                    raise KitCompatibilityError("INVALID_COMPONENT", f"{cp}.catalog_ref must match ref.")
            if s_ref in seen_sleeve_refs:
                raise KitCompatibilityError("DUPLICATE_COMPONENT_REF", f"Duplicate sleeve ref detected in {cp}.")
            seen_sleeve_refs.add(s_ref)
            bundle_sleeve_refs.append(s_ref)
            s_mfg = (
                _require_clean_str(row["manufacturer"], field_name=f"{cp}.manufacturer")
                if "manufacturer" in row and row["manufacturer"] is not None
                else manufacturer
            )
            s_sys = (
                _require_clean_str(row["system"], field_name=f"{cp}.system")
                if "system" in row and row["system"] is not None
                else system
            )
            s_in = _to_exact_fraction(row.get("inner_diameter_mm"), field_name=f"{cp}.inner_diameter_mm")
            s_out = _to_exact_fraction(row.get("outer_diameter_mm"), field_name=f"{cp}.outer_diameter_mm")
            if s_out <= s_in:
                raise KitCompatibilityError("INVALID_SLEEVE_GEOMETRY", f"{cp}: outer_diameter_mm must be > inner_diameter_mm.")
            s_h = _to_exact_fraction(row.get("height_mm"), field_name=f"{cp}.height_mm")
            s_off = _to_exact_fraction(row.get("offset_mm"), field_name=f"{cp}.offset_mm", allow_zero=True)
            lip_h = Fraction(0)
            lip_d: Optional[Fraction] = None
            lip_obj = row.get("lip")
            if lip_obj is not None:
                if type(lip_obj) is not dict:
                    raise KitCompatibilityError("INVALID_SLEEVE_LIP", f"{cp}.lip must be a dict object or null.")
                l_diam = _to_exact_fraction(lip_obj.get("diameter_mm"), field_name=f"{cp}.lip.diameter_mm")
                lip_h = _to_exact_fraction(lip_obj.get("height_mm"), field_name=f"{cp}.lip.height_mm")
                if l_diam <= s_out:
                    raise KitCompatibilityError("INVALID_SLEEVE_LIP", f"{cp}.lip.diameter_mm must be > outer_diameter_mm.")
                lip_d = l_diam
            s_kod, s_kid = _parse_key_dims(row, field_prefix=cp)
            if "guidance_type" in row:
                raise KitCompatibilityError("INVALID_GUIDANCE_TYPE", "Only drill_kit can set guidance_type.")
            sleeves.append(
                _ParsedSleeve(
                    bundle_index=b_idx,
                    manufacturer=s_mfg,
                    system=s_sys,
                    catalog_version=catalog_version,
                    ref=s_ref,
                    inner_diameter_mm=s_in,
                    outer_diameter_mm=s_out,
                    height_mm=s_h,
                    offset_mm=s_off,
                    lip_height_mm=lip_h,
                    lip_diameter_mm=lip_d,
                    key_od_mm=s_kod,
                    key_id_mm=s_kid,
                    key_height_mm=_optional_dimension(row, "key_height_mm"),
                    stopper_diameter_mm=_optional_dimension(row, "stopper_diameter_mm"),
                )
            )

        # Parse kits (drill_kit singular and/or drill_kits list).
        raw_kits: List[Tuple[str, Any]] = []
        if "drill_kit" in bundle and bundle["drill_kit"] is not None:
            raw_kits.append((f"{bp}.drill_kit", bundle["drill_kit"]))
        if "drill_kits" in bundle and bundle["drill_kits"] is not None:
            if type(bundle["drill_kits"]) is not list:
                raise KitCompatibilityError("INVALID_FIELD_TYPE", f"{bp}.drill_kits must be a list.")
            for k_idx, k_item in enumerate(bundle["drill_kits"]):
                raw_kits.append((f"{bp}.drill_kits[{k_idx}]", k_item))
        bundle_sleeve_set = frozenset(bundle_sleeve_refs)
        for kp, k_obj in raw_kits:
            if type(k_obj) is not dict:
                raise KitCompatibilityError("INVALID_KIT", f"{kp} must be a dict object.")
            parsed_kit = _parse_kit(
                k_obj,
                bundle_index=b_idx,
                default_manufacturer=manufacturer,
                default_system=system,
                default_catalog_version=catalog_version,
                bundle_sleeve_refs=bundle_sleeve_set,
                field_prefix=kp,
            )
            if parsed_kit.kit_ref in seen_kit_refs:
                raise KitCompatibilityError("DUPLICATE_COMPONENT_REF", f"Duplicate kit_ref detected in {kp}.")
            seen_kit_refs.add(parsed_kit.kit_ref)
            kits.append(parsed_kit)

    if not implants:
        raise KitCompatibilityError("EMPTY_IMPLANTS", "At least one implant item is required across loaded bundles.")
    if not sleeves:
        raise KitCompatibilityError("EMPTY_SLEEVES", "At least one drill sleeve is required across loaded bundles.")
    if not kits:
        raise KitCompatibilityError("EMPTY_KITS", "At least one drill kit is required across loaded bundles.")

    # Sort deterministically by ref so matrix order is invariant to bundle/list shuffling.
    implants.sort(key=lambda x: x.ref)
    sleeves.sort(key=lambda x: x.ref)
    kits.sort(key=lambda x: x.kit_ref)

    compatible: List[CompatibilityCombo] = []
    blocked: List[CompatibilityCombo] = []
    for implant in implants:
        for sleeve in sleeves:
            for kit in kits:
                combo = _evaluate_combo(
                    implant,
                    sleeve,
                    kit,
                    min_radial_clearance=min_rad_f,
                    max_radial_clearance=max_rad_f,
                    stop_tolerance=stop_tol_f,
                    max_opening=max_opening_f,
                    posterior_margin=post_margin_f,
                    demo_only=demo_only,
                )
                if combo.compatible:
                    compatible.append(combo)
                else:
                    blocked.append(combo)

    return KitCompatibilityMatrix(
        schema=MATRIX_SCHEMA,
        demo_only=demo_only,
        verified_vendor_required=require_verified_vendor,
        requires_doctor_confirmation=True,
        review_status="draft_ai",
        evidence_tier="DEMO_ONLY_UNVERIFIED" if demo_only else "CALLER_VERIFIED_VENDOR_CATALOG",
        max_interincisal_opening_mm=_frac_to_float(max_opening_f),
        posterior_warning_margin_mm=_frac_to_float(post_margin_f),
        min_radial_clearance_mm=_frac_to_float(min_rad_f),
        max_radial_clearance_mm=_frac_to_float(max_rad_f),
        stop_tolerance_mm=_frac_to_float(stop_tol_f),
        bundle_count=len(catalog_bundles),
        implant_count=len(implants),
        sleeve_count=len(sleeves),
        kit_count=len(kits),
        compatible_combos=tuple(compatible),
        blocked_combos=tuple(blocked),
    )
