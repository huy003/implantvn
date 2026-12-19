"""Read-only S7 multi-site drafts. Worker inputs are in CBCT_LPS, mm, never MRML."""
from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, fields as _dc_fields, replace
from fractions import Fraction
from itertools import combinations
import json
import logging
import math
from pathlib import Path
import re
from threading import Event
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from ivn import frames, planner, real_setup, safety_link
from ivn.bone_quality import reject_quantitative_density
from ivn.phi_f06_guard import (
    DICOM_FORBIDDEN_IDENTIFIER_TAGS as _GUARD_DICOM_TAGS,
    PhiF06GuardError as _PhiF06GuardError,
    _CONFUSABLE_MAP as _GUARD_CONFUSABLE_MAP,
    _FORBIDDEN_UNICODE_CATS as _GUARD_FORBIDDEN_CATS,
    _has_non_latin_script_letter as _guard_has_non_latin_letter,
    validate_clean_identifier as _guard_validate_clean_identifier,
)
from ivn.bridge import (
    BridgeCollisionSettings,
    BridgeConnectorBiomechanics,
    BridgeDesign,
    BridgeSupport,
)
from ivn.canal import CanalPath
from ivn.catalog import HandpiecePreset, review_catalog
from ivn.crown import CollisionSettings, VirtualCrownSpec, generate_virtual_crown
from ivn.crown_eval import CrownEvalConfig
from ivn.crown_tibase import TiBaseSeatingQC, load_crown_tibase_params
from ivn.decision.model import DecisionError
from ivn.fdi_assign import _ARCH_FDI
from ivn.geom.grid import GeometryError, LabelMap
from ivn.guide import DrillDepth, DrillKitSpec, LipSpec, SleeveSpec, drill_depth_mm
from ivn.multi_implant import EXACT, CommonPathCheck, ImplantSite, check_common_insertion_path

from .implant_edit import CLINICIAN_CANAL_INPUT, EditPose, _unit, clinician_canal_for, perpendicular_basis

MAX_MULTI_SITES = 8
_LOG = logging.getLogger(__name__)
_GUIDE_BSR_PRESET_PATH = (
    Path(__file__).resolve().parents[4]
    / "config"
    / "presets"
    / "guide_bsr_observed.json"
)


DEFAULT_BRIDGE_BIOMECHANICS_PRESET = (
    Path(__file__).resolve().parents[4]
    / "config"
    / "presets"
    / "bridge_biomechanics_ivn.json"
)
_BRIDGE_PRESET_TOKEN_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_BRIDGE_PRESET_TOP_KEYS = frozenset({
    "preset_id",
    "preset_source",
    "requires_doctor_confirmation",
    "evidence_tier",
    "review_mode",
    "status_label",
    "disclaimer_vi",
    "parameters",
})
_BRIDGE_PRESET_PARAM_KEYS = frozenset({
    "min_connector_area_mm2",
    "min_section_modulus_mm3",
    "min_occluso_gingival_height_mm",
    "max_pontic_compression_mm",
    "n_stations",
})


def _reject_non_finite_json_constant(_token: str) -> Any:
    raise ValueError("bridge_biomechanics_preset: non-finite JSON constant not allowed")


def _reject_duplicate_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError("bridge_biomechanics_preset: duplicate JSON key")
        out[key] = val
    return out


def _preset_require_finite_number(
    val: Any,
    key: str,
    *,
    strictly_positive: bool,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{key}: expected finite number")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{key}: expected finite number")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{key}: expected positive number")
    if not strictly_positive and fval < 0.0:
        raise ValueError(f"{key}: expected non-negative number")
    return fval


def load_bridge_biomechanics_preset(
    preset_path: Optional[Path] = None,
) -> planner.BridgeBiomechanicsLimits:
    """Fail-closed, F06 zero-echo loader for ``config/presets/bridge_biomechanics_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_BRIDGE_BIOMECHANICS_PRESET
    elif isinstance(preset_path, (Path, str)):
        path = Path(preset_path)
    else:
        raise ValueError("preset_path: expected Path or None")

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise ValueError("bridge_biomechanics_preset: unreadable preset file") from None

    try:
        raw = json.loads(
            text,
            parse_constant=_reject_non_finite_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except json.JSONDecodeError:
        raise ValueError("bridge_biomechanics_preset: invalid JSON syntax") from None

    if type(raw) is not dict:
        raise ValueError("bridge_biomechanics_preset: expected JSON object")

    raw_keys = set(raw.keys())
    missing = sorted(_BRIDGE_PRESET_TOP_KEYS - raw_keys)
    if missing:
        raise ValueError(f"{missing[0]}: missing required key")
    if raw_keys - _BRIDGE_PRESET_TOP_KEYS:
        raise ValueError("bridge_biomechanics_preset: unexpected unknown key")

    preset_id = raw["preset_id"]
    if type(preset_id) is not str or not _BRIDGE_PRESET_TOKEN_RE.match(preset_id):
        raise ValueError("preset_id: expected clean ASCII str")

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or not _BRIDGE_PRESET_TOKEN_RE.match(preset_source):
        raise ValueError("preset_source: expected clean ASCII str")

    if raw["requires_doctor_confirmation"] is not True:
        raise ValueError("requires_doctor_confirmation: expected bool True")
    if raw["evidence_tier"] != "ESTIMATED":
        raise ValueError("evidence_tier: expected str 'ESTIMATED'")
    if raw["review_mode"] != "draft_ai":
        raise ValueError("review_mode: expected str 'draft_ai'")
    if raw["status_label"] != "ESTIMATED":
        raise ValueError("status_label: expected str 'ESTIMATED'")
    disclaimer = raw["disclaimer_vi"]
    if type(disclaimer) is not str or not disclaimer.strip():
        raise ValueError("disclaimer_vi: expected non-empty str")

    params = raw["parameters"]
    if type(params) is not dict:
        raise ValueError("parameters: expected JSON object")

    param_keys = set(params.keys())
    missing_p = sorted(_BRIDGE_PRESET_PARAM_KEYS - param_keys)
    if missing_p:
        raise ValueError(f"{missing_p[0]}: missing required key")
    if param_keys - _BRIDGE_PRESET_PARAM_KEYS:
        raise ValueError("parameters: unexpected unknown key")

    min_area = _preset_require_finite_number(
        params["min_connector_area_mm2"],
        "min_connector_area_mm2",
        strictly_positive=True,
    )
    min_modulus = _preset_require_finite_number(
        params["min_section_modulus_mm3"],
        "min_section_modulus_mm3",
        strictly_positive=True,
    )
    min_height = _preset_require_finite_number(
        params["min_occluso_gingival_height_mm"],
        "min_occluso_gingival_height_mm",
        strictly_positive=True,
    )
    max_comp = _preset_require_finite_number(
        params["max_pontic_compression_mm"],
        "max_pontic_compression_mm",
        strictly_positive=False,
    )

    n_st = params["n_stations"]
    if type(n_st) is not int or not (1 <= n_st <= 1024):
        raise ValueError("n_stations: expected int in 1..1024")

    return planner.BridgeBiomechanicsLimits(
        source=preset_id,
        preset_source=preset_source,
        min_connector_area_mm2=min_area,
        min_section_modulus_mm3=min_modulus,
        min_occluso_gingival_height_mm=min_height,
        max_pontic_compression_mm=max_comp,
        n_stations=n_st,
    )


def arch(pathway):
    if pathway == "mandible":
        return _ARCH_FDI[16:]
    if pathway == "maxilla":
        return _ARCH_FDI[:16]
    raise ValueError("Cần chọn đúng một hàm")


def span(pathway, fdis):
    """Keep the first two supports' direction, including pontics across the midline."""
    order = arch(pathway)
    indices = [order.index(fdi) for fdi in fdis]
    if not 2 <= len(indices) <= MAX_MULTI_SITES or len(set(indices)) != len(indices):
        raise ValueError(f"Cần 2–{MAX_MULTI_SITES} trụ FDI khác nhau trên cùng hàm")
    teeth = order[min(indices):max(indices)+1]
    return teeth if indices[0] < indices[1] else teeth[::-1]


def insertion_frame(points):
    """Independent landmarks: origin, apical direction (+Z), mesiodistal reference (+X)."""
    origin, apical, lateral = np.asarray(points, dtype=float)
    z = _unit(apical - origin)
    y = _unit(np.cross(z, lateral - origin))
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((np.cross(y, z), y, z))
    pose[:3, 3] = origin
    frames.assert_rigid(pose)
    return pose


def auto_insertion_frame(poses: Sequence[EditPose]) -> np.ndarray:
    """Compute a rigid CBCT_LPS insertion frame from the normalized mean implant axis (+Z = apical).

    Used as the default chairside insertion path when no external 3-point Markups node is provided.
    Fail closed if poses are empty, degenerate, or have canceling axes.
    """
    pose_list = tuple(poses)
    if len(pose_list) < 2:
        raise ValueError("Cần ít nhất 2 trụ để tính hướng lắp tự động")
    axes = np.asarray([_unit(p.axis_lps) for p in pose_list], dtype=float)
    platforms = np.asarray([p.platform_lps for p in pose_list], dtype=float)
    if not (np.all(np.isfinite(axes)) and np.all(np.isfinite(platforms))):
        raise ValueError("Tọa độ hoặc trục trụ không hữu hạn")
    z = _unit(np.sum(axes, axis=0))
    origin = np.mean(platforms, axis=0)
    span_vec = platforms[-1] - platforms[0]
    x_proj = span_vec - z * float(np.dot(span_vec, z))
    if float(np.linalg.norm(x_proj)) < 1e-6:
        x_proj, _ = perpendicular_basis(z)
    x = _unit(x_proj)
    y = _unit(np.cross(z, x))
    x = _unit(np.cross(y, z))
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = np.column_stack((x, y, z))
    pose[:3, 3] = origin
    frames.assert_rigid(pose, name="auto_insertion_frame")
    return pose


def load_multi_limits_bsr_preset(preset_path: Optional[Path] = None) -> Dict[str, Any]:
    """Return ESTIMATED multi-implant limit suggestions with per-field source provenance.

    Reads ``guide.tube_gap_g_mm`` (BSR GuideTubeDistance -> ``sleeve``) and ``guide.offset_mm``
    (BSR SurgicalGuideOffset -> ``budget``) from ``config/presets/guide_bsr_observed.json`` when
    available; the other 6 defaults come from the IVN V2-21 bench (``ivn_bench_v2_21``).
    On missing/corrupt preset JSON, logs the exception class name (zero path echo) and falls back
    honestly with ``preset_source='ivn_default'``.
    """
    path = _GUIDE_BSR_PRESET_PATH if preset_path is None else Path(preset_path)
    sleeve_gap = 0.2
    budget_mm = 0.2
    sleeve_source = "ivn_default"
    budget_source = "ivn_default"
    bsr_loaded = False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("preset_root_not_dict")
        vals = raw.get("values")
        if not isinstance(vals, dict):
            raise ValueError("preset_values_not_dict")
        g_gap = (vals.get("guide.tube_gap_g_mm") or {}).get("value")
        g_off = (vals.get("guide.offset_mm") or {}).get("value")
        if isinstance(g_gap, (int, float)) and not isinstance(g_gap, bool) and math.isfinite(g_gap) and g_gap > 0:
            sleeve_gap = float(g_gap)
            sleeve_source = "bsr_observed"
            bsr_loaded = True
        if isinstance(g_off, (int, float)) and not isinstance(g_off, bool) and math.isfinite(g_off) and g_off > 0:
            budget_mm = float(g_off)
            budget_source = "bsr_observed"
            bsr_loaded = True
    except Exception as exc:
        _LOG.warning("load_multi_limits_bsr_preset: falling back to ivn_default (%s)", type(exc).__name__)
        sleeve_source = "ivn_default"
        budget_source = "ivn_default"
        bsr_loaded = False
    return {
        "preset_source": "bsr_observed" if bsr_loaded else "ivn_default",
        "evidence_tier": "ESTIMATED",
        "requires_doctor_confirmation": True,
        "values": {
            "surface": 2.0,
            "angle": 15.0,
            "correction": 8.0,
            "sleeve": sleeve_gap,
            "canal": 1.0,
            "sinus": 1.0,
            "bone": 1.0,
            "budget": budget_mm,
        },
        "value_sources": {
            "surface": "ivn_bench_v2_21",
            "angle": "ivn_bench_v2_21",
            "correction": "ivn_bench_v2_21",
            "sleeve": sleeve_source,
            "canal": "ivn_bench_v2_21",
            "sinus": "ivn_bench_v2_21",
            "bone": "ivn_bench_v2_21",
            "budget": budget_source,
        },
        "source_mapping": {
            "sleeve": "guide.tube_gap_g_mm (GuideTubeDistance)" if sleeve_source == "bsr_observed" else "ivn_default",
            "budget": "guide.offset_mm (SurgicalGuideOffset)" if budget_source == "bsr_observed" else "ivn_default",
        },
    }


def parse_multi_limit_fields(
    raw_fields: Dict[str, Any],
    labels: Dict[str, str],
) -> Tuple[Dict[str, Optional[float]], Tuple[str, ...]]:
    """Parse clinician limit inputs without ever coercing empty/None fields to 0.0.

    Empty or None entries remain ``None`` and are returned in ``missing_keys`` so callers report
    ``UNKNOWN`` (Rule 5 fail-closed honesty). Invalid non-empty text raises ``ValueError``.
    """
    parsed: Dict[str, Optional[float]] = {}
    missing: List[str] = []
    for key, label in labels.items():
        raw = raw_fields.get(key)
        if raw is None:
            parsed[key] = None
            missing.append(key)
            continue
        text = str(raw).strip()
        if not text:
            parsed[key] = None
            missing.append(key)
            continue
        try:
            val = float(text.replace(",", "."))
        except ValueError:
            raise ValueError(f"Kiểm tra ô {label}") from None
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Kiểm tra ô {label}")
        parsed[key] = val
    return parsed, tuple(missing)


def resolve_clinician_canal(
    pathway: str,
    *,
    session: Any = None,
    ctx: Any = None,
) -> Tuple[Any, Optional[str]]:
    """V2-54: resolve live Step-3 clinician canal via V2-50's shared ``clinician_canal_for``.

    Runs on the UI/caller thread (before submitting work to the background thread) so MRML
    reads never cross thread boundaries. Returns ``(CanalPath, None)`` when valid,
    ``(None, reason)`` when invalid/unreadable (fail-closed), or ``(None, None)`` when no
    clinician canal was traced (or for maxilla cases).
    """
    if pathway != "mandible":
        return None, None
    if session is not None:
        inputs = getattr(session, "real_inputs", None)
        if isinstance(inputs, dict) and CLINICIAN_CANAL_INPUT in inputs:
            return clinician_canal_for(session)
    if ctx is not None:
        path = getattr(ctx, "clinician_canal", None)
        error = getattr(ctx, "clinician_canal_error", None)
        if path is not None or error is not None:
            return path, (None if error is None else str(error))
    return None, None


def _merge_violations(
    existing: Tuple[str, ...],
    *,
    drop: Tuple[str, ...] = (),
    add: Tuple[str, ...] = (),
) -> Tuple[str, ...]:
    out = [v for v in existing if v not in drop]
    for v in add:
        if v not in out:
            out.append(v)
    return tuple(out)


def _apply_clinician_canal_clearances(
    sites: Sequence[ImplantSite],
    review: Any,
    clearances: Tuple[planner.SiteClearances, ...],
    limits: planner.MultiImplantLimits,
    *,
    ai_canal_supplied: bool,
    clinician_canal: Any,
    clinician_canal_error: Optional[str],
) -> Tuple[planner.SiteClearances, ...]:
    """V2-54: merge Step-3 clinician canal clearance with AI mask using V2-50 conservative rules.

    - Invalid/unreadable clinician canal -> fail closed (``canal_mm=None``, ``canal_unknown``);
      never silently fall back to an optimistic AI mask PASS.
    - Valid clinician canal + valid AI mask -> conservative ``min(clin_eff, ai_eff)`` + OR violations.
    - Valid clinician canal without AI mask -> clinician canal supplies ``canal_mm`` and clearance gate.
    """
    updated = []
    for site, current in zip(sites, clearances):
        if "outside_fov" in current.violations:
            updated.append(current)
            continue
        if clinician_canal_error is not None or not isinstance(clinician_canal, CanalPath):
            violations = _merge_violations(
                current.violations, drop=("canal_clearance",), add=("canal_unknown",)
            )
            updated.append(replace(current, canal_mm=None, violations=violations))
            continue
        try:
            cfg = safety_link.SafetyLinkConfig(
                canal=safety_link.CanalSafetyConfig(clinician_canal),
                catalog_review=review,
            )
            measured = safety_link.measure_safety(
                site.plan, cfg, error_budget_mm=limits.error_budget_mm
            )
            eff = measured.metrics.get("clearance_canal_path_effective_mm")
            collides = measured.metrics.get("collision_canal_path")
        except (safety_link.SafetyLinkError, GeometryError, DecisionError, ValueError):
            eff, collides = None, None
        if eff is None or collides is None or not math.isfinite(float(eff)):
            violations = _merge_violations(
                current.violations, drop=("canal_clearance",), add=("canal_unknown",)
            )
            updated.append(replace(current, canal_mm=None, violations=violations))
            continue
        eff_val = float(eff)
        collides_flag = bool(collides)
        clin_violates = collides_flag or eff_val <= 0.0 or eff_val - 0.0005 < limits.min_canal_mm
        if ai_canal_supplied:
            if current.canal_mm is None:
                add_v = ("canal_unknown", "canal_clearance") if clin_violates else ("canal_unknown",)
                violations = _merge_violations(current.violations, add=add_v)
                updated.append(replace(current, canal_mm=None, violations=violations))
            else:
                merged_eff = min(eff_val, float(current.canal_mm))
                violates = (
                    clin_violates
                    or "canal_clearance" in current.violations
                    or merged_eff <= 0.0
                    or merged_eff - 0.0005 < limits.min_canal_mm
                )
                violations = _merge_violations(
                    current.violations,
                    drop=("canal_unknown", "canal_clearance"),
                    add=("canal_clearance",) if violates else (),
                )
                updated.append(replace(current, canal_mm=merged_eff, violations=violations))
        else:
            violations = _merge_violations(
                current.violations,
                drop=("canal_unknown", "canal_clearance"),
                add=("canal_clearance",) if clin_violates else (),
            )
            updated.append(replace(current, canal_mm=eff_val, violations=violations))
    return tuple(updated)


def anatomy(bundle, ctx):
    """A demo editor intentionally has no masks. Use only the loaded, named segmentations.

    Note (V2-54): live Step-3 clinician-traced ``CanalPath`` is resolved via
    ``resolve_clinician_canal(pathway, session=..., ctx=...)`` and passed into
    ``AssessmentRequest`` so multi-implant clearance never silently ignores clinician edits.
    """
    if bundle.pathway != ctx.pathway:
        raise ValueError("Sai hàm của bộ ảnh")
    lower = bundle.pathway == "mandible"

    def mask(name):
        if not getattr(bundle, "is_real", False):
            return ctx.masks.get(name)
        source = ("mandible" if lower else "maxilla_skull") if name == "bone" else name
        data = bundle.masks.get(source)
        return None if data is None else LabelMap(data, bundle.volume_affine_lps)

    return planner.AnatomyMasks(mask("bone"),
                                mandibular_canal=mask("mandibular_canal") if lower else None,
                                maxillary_sinus=None if lower else mask("maxillary_sinus"))


def local_catalog_registry(registry_file: Optional[Path] = None) -> real_setup.CatalogRegistry:
    """Load verified local multi-vendor catalog registry (or legacy single-file view)."""
    return real_setup.load_catalog_registry(registry_file=registry_file)


def local_catalogs_by_kit(registry_file: Optional[Path] = None) -> Dict[str, dict]:
    """Return mapping ``kit_ref -> validated catalog`` from the local registry."""
    registry = local_catalog_registry(registry_file=registry_file)
    return {entry.kit_ref: entry.catalog for entry in registry.entries}


def local_catalog(kit_ref: Optional[str] = None, *, registry_file: Optional[Path] = None) -> dict:
    """Resolve one validated local catalog (multi-catalog registry or legacy single-file)."""
    registry = real_setup.load_catalog_registry(registry_file=registry_file)
    if kit_ref is not None:
        return registry.get(kit_ref).catalog
    if registry.count > 0:
        if registry.active_kit_ref is not None:
            return registry.get(registry.active_kit_ref).catalog
        if registry.count == 1:
            return registry.entries[0].catalog
        raise ValueError("Nhiều catalog đã đăng ký — cần chọn rõ kit_ref hoạt động")
    if registry_file is not None or registry.source_kind == "registry":
        raise real_setup.SetupError("Sổ đăng ký catalog rỗng hoặc chưa tồn tại")
    raw_bytes = real_setup._read_regular_file_bytes_no_symlink(
        real_setup.catalog_path(), label="tệp catalog cục bộ"
    )
    return real_setup.validate_catalog(real_setup._parse_strict_json_bytes(raw_bytes))


def _canonical_simulation_catalog() -> dict:
    """Canonical V2-21 demo-only catalog used for construction and explicit simulation checks."""
    return dict(
        units="mm", catalog_version="V2-21 simulation",
        items=[dict(ref="sim-I", diameter_mm=4., apex_diameter_mm=3.5, length_mm=10.)],
        components=[dict(component="sleeve", ref="sim-S", inner_diameter_mm=3.,
                         outer_diameter_mm=6., height_mm=4., offset_mm=4.)],
        drill_kit=dict(kit_ref="sim-kit", drill_tip_length_mm=.5, available_drill_lengths_mm=[20, 25],
                       compatible_implant_refs=["sim-I"],
                       handpiece=dict(ref="sim-handpiece", kit_ref="sim-kit", short_mm=18,
                                      long_mm=31, source="V2-21 simulation")),
    )


def simulation_catalog():
    """Explicit demo choice only. Same bench objects as scripts/bench_v2_21_multi_implant.py."""
    return _canonical_simulation_catalog()


@dataclass(frozen=True)
class Draft:
    fdi: int
    pose: EditPose
    kit_ref: str
    sleeve_ref: str


@dataclass(frozen=True)
class SiteKitT24Resolution:
    """Verified per-site kit + T24 drill-tip depth & optional canal-margin calculation (R-CAT3-3)."""

    fdi: int
    kit_ref: str
    drill_tip_length_mm: float
    osteotomy_tip_depth_mm: float
    drill_depth: DrillDepth
    tip_canal_clearance_mm: Optional[float] = None
    tip_canal_effective_mm: Optional[float] = None
    selected_drill_canal_effective_mm: Optional[float] = None


def _build_drill_kit_spec(kit_data: dict) -> DrillKitSpec:
    hp = HandpiecePreset(**kit_data["handpiece"])
    spec_kwargs = {
        k: kit_data[k]
        for k in real_setup._DRILL_KIT_SPEC_KEYS
        if k in kit_data and k != "handpiece"
    }
    return DrillKitSpec(handpiece=hp, **spec_kwargs)


def _is_single_catalog_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("drill_kit"), dict) and isinstance(obj.get("items"), list)


def _strict_json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        if type(left) is not dict or type(right) is not dict or left.keys() != right.keys():
            return False
        return all(_strict_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        if type(left) is not list or type(right) is not list or len(left) != len(right):
            return False
        return all(_strict_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if type(left) not in (int, float) or type(right) not in (int, float):
            return False
        return math.isfinite(left) and math.isfinite(right) and left == right
    return type(left) is type(right) and left == right


def _is_simulation_catalog_dict(catalog: Any) -> bool:
    """Return True only for the exact canonical ``simulation_catalog()`` demo kit."""
    return type(catalog) is dict and _strict_json_equal(catalog, _canonical_simulation_catalog())


def _resolve_unlock_for_catalog(catalog: Any, unlock: Optional[dict]) -> Optional[dict]:
    """Fail-closed unlock lookup: only the canonical simulation kit may omit unlock."""
    if unlock is not None:
        return unlock
    if _is_simulation_catalog_dict(catalog):
        return None
    return _load_unlock_doc(None)


def _load_unlock_doc(unlock: Optional[dict], unlock_file: Optional[Path] = None) -> dict:
    if unlock is not None:
        return unlock
    u_path = Path(unlock_file) if unlock_file is not None else real_setup.unlock_path()
    raw_bytes = real_setup._read_regular_file_bytes_no_symlink(u_path, label="cấu hình mở khóa")
    return real_setup._parse_strict_json_bytes(raw_bytes)


def _effective_multi_reg_count(
    source: Any,
    reg_count: Optional[int],
    explicit_count: Optional[int],
) -> int:
    if explicit_count is not None:
        return real_setup._validate_registered_catalog_count(explicit_count)
    env_count = real_setup._effective_registered_catalog_count(None)
    if isinstance(source, real_setup.CatalogRegistry):
        return max(source.count, env_count)
    if reg_count is None:
        return env_count
    return max(reg_count, env_count)


def _resolve_catalog_source(
    catalog: Any,
    rows: Sequence[Draft],
    *,
    registered_catalog_count: Optional[int] = None,
) -> Tuple[dict, Optional[int]]:
    """Resolve the active catalog from the bound ``kit_ref`` on *rows* (fail closed if unbound)."""
    row_list = tuple(rows)
    if not row_list:
        raise ValueError("Cần ít nhất một trụ implant có kit_ref hợp lệ")
    kit_refs: List[str] = []
    for row in row_list:
        kref = getattr(row, "kit_ref", None)
        if not isinstance(kref, str) or not kref.strip() or kref != kref.strip():
            raise ValueError(f"R{row.fdi}: thiếu kit_ref gắn với trụ implant")
        kit_refs.append(kref)
    unique_kits = set(kit_refs)
    if len(unique_kits) != 1:
        raise ValueError("Các trụ trong cùng một đánh giá phải gắn cùng một kit_ref")
    active_kit_ref = kit_refs[0]

    if isinstance(catalog, real_setup.CatalogRegistry):
        reg_count: Optional[int] = catalog.count if registered_catalog_count is None else registered_catalog_count
        entry = catalog.get(active_kit_ref)
        return entry.catalog, reg_count

    if _is_single_catalog_dict(catalog):
        cat_kit_ref = catalog["drill_kit"].get("kit_ref")
        if cat_kit_ref != active_kit_ref:
            raise ValueError(f"R{row_list[0].fdi} không khớp kit, implant hoặc sleeve đã chọn")
        return catalog, registered_catalog_count

    if isinstance(catalog, dict):
        reg_count = len(catalog) if registered_catalog_count is None else registered_catalog_count
        matched = catalog.get(active_kit_ref)
        if not _is_single_catalog_dict(matched):
            raise ValueError(f"R{row_list[0].fdi}: kit_ref chưa được đăng ký trong sổ đăng ký catalog")
        if matched["drill_kit"].get("kit_ref") != active_kit_ref:
            raise ValueError(f"R{row_list[0].fdi}: kit_ref không khớp drill_kit của catalog đã đăng ký")
        return matched, reg_count

    raise ValueError("Catalog hoặc sổ đăng ký catalog không hợp lệ")


def resolve_row_kit_and_t24(
    row: Draft,
    catalog: Any = None,
    *,
    unlock: Optional[dict] = None,
    registry_file: Optional[Path] = None,
    unlock_file: Optional[Path] = None,
    registered_catalog_count: Optional[int] = None,
) -> Tuple[dict, DrillKitSpec, float]:
    """Resolve an implant row's bound catalog, ``DrillKitSpec``, and verified per-kit T24 (R-CAT3-3).

    Fails closed when ``row.kit_ref`` is missing/unbound, when unlock has an unscoped T24
    under >= 2 registered catalogs, or when the kit's T24 row is missing or mismatched.
    """
    source = local_catalog_registry(registry_file=registry_file) if catalog is None else catalog
    active_catalog, reg_count = _resolve_catalog_source(
        source,
        (row,),
        registered_catalog_count=registered_catalog_count,
    )
    if not isinstance(source, real_setup.CatalogRegistry):
        active_catalog = real_setup.validate_catalog(active_catalog)
    unlock_doc = _load_unlock_doc(unlock, unlock_file)
    eff_reg_count = _effective_multi_reg_count(source, reg_count, registered_catalog_count)
    real_setup.check_pair(active_catalog, unlock_doc, registered_catalog_count=eff_reg_count)
    t24_val = float(
        real_setup.resolve_t24_for_kit(
            unlock_doc,
            row.kit_ref,
            registered_catalog_count=eff_reg_count,
        )
    )
    kit = _build_drill_kit_spec(active_catalog["drill_kit"])
    return active_catalog, kit, t24_val


def checked_sites(
    rows,
    catalog,
    max_correction,
    *,
    unlock: Optional[dict] = None,
    registered_catalog_count: Optional[int] = None,
):
    active_catalog, reg_count = _resolve_catalog_source(
        catalog,
        rows,
        registered_catalog_count=registered_catalog_count,
    )
    unlock_doc = _resolve_unlock_for_catalog(catalog, unlock)
    if unlock_doc is not None:
        if not isinstance(catalog, real_setup.CatalogRegistry):
            active_catalog = real_setup.validate_catalog(active_catalog)
        eff_reg_count = _effective_multi_reg_count(catalog, reg_count, registered_catalog_count)
        real_setup.check_pair(active_catalog, unlock_doc, registered_catalog_count=eff_reg_count)
    kit_data = active_catalog["drill_kit"]
    kit = _build_drill_kit_spec(kit_data)
    items = {i["ref"]: i for i in active_catalog["items"]}
    sleeves = {s["ref"]: s for s in active_catalog["components"] if s["component"] == "sleeve"}
    components = []
    for row in rows:
        if row.kit_ref != kit.kit_ref or row.pose.catalog_ref not in items or row.sleeve_ref not in sleeves:
            raise ValueError(f"R{row.fdi} không khớp kit, implant hoặc sleeve đã chọn")
        components.extend((
            dict(items[row.pose.catalog_ref], component="implant", catalog_ref=row.pose.catalog_ref,
                 diameter_mm=row.pose.diameter_mm, length_mm=row.pose.length_mm),
            dict(sleeves[row.sleeve_ref], catalog_ref=row.sleeve_ref),
        ))
    saved = dict(schema_version=11, catalog_version=active_catalog["catalog_version"], units="mm",
                 components=components, kit_ref=kit.kit_ref, handpiece=kit_data["handpiece"])
    review = review_catalog(saved, active_catalog)
    review.require_match()
    sites = []
    for row, item in zip(rows, review.sleeves):
        sleeve = SleeveSpec(*item.dimensions, lip=LipSpec(*item.lip) if item.lip else None)
        sites.append(ImplantSite(row.fdi, row.pose.to_plan(), sleeve, max_correction))
    return tuple(sites), review, kit


def resolve_site_drill_canal_margin(
    row: Draft,
    catalog: Any = None,
    *,
    unlock: Optional[dict] = None,
    canal_path: Optional[CanalPath] = None,
    error_budget_mm: float = 0.0,
    registry_file: Optional[Path] = None,
    unlock_file: Optional[Path] = None,
    registered_catalog_count: Optional[int] = None,
) -> SiteKitT24Resolution:
    """Resolve active kit T24 for *row* and compute drill-tip depth + canal safety margin (R-CAT3-3)."""
    source = local_catalog_registry(registry_file=registry_file) if catalog is None else catalog
    unlock_doc = _load_unlock_doc(unlock, unlock_file)
    sites, review, kit = checked_sites(
        (row,),
        source,
        0.0,
        unlock=unlock_doc,
        registered_catalog_count=registered_catalog_count,
    )
    site = sites[0]
    dd = drill_depth_mm(site.plan, site.sleeve, kit)
    osteotomy_tip_depth_mm = float(site.plan.length_mm) + float(kit.drill_tip_length_mm)

    tip_clearance: Optional[float] = None
    tip_effective: Optional[float] = None
    selected_effective: Optional[float] = None
    if canal_path is not None:
        if not isinstance(canal_path, CanalPath):
            raise ValueError("canal_path phải là CanalPath hợp lệ")
        # Exact nominal osteotomy depth = implant.length_mm + kit.drill_tip_length_mm (T24).
        nominal_kit = DrillKitSpec(
            kit_ref=kit.kit_ref,
            compatible_implant_refs=kit.compatible_implant_refs,
            drill_tip_length_mm=kit.drill_tip_length_mm,
            available_drill_lengths_mm=None,
            handpiece=kit.handpiece,
        )
        cfg_tip = safety_link.SafetyLinkConfig(
            canal=safety_link.CanalSafetyConfig(
                canal_path,
                drill=safety_link.DrillSafetyConfig(site.sleeve, nominal_kit),
            ),
            catalog_review=review,
        )
        m_tip = safety_link.measure_safety(site.plan, cfg_tip, error_budget_mm=error_budget_mm)
        raw_clear = m_tip.metrics.get("clearance_drill_canal_mm")
        raw_eff = m_tip.metrics.get("clearance_drill_canal_effective_mm")
        if raw_clear is not None and math.isfinite(float(raw_clear)):
            tip_clearance = float(raw_clear)
        if raw_eff is not None and math.isfinite(float(raw_eff)):
            tip_effective = float(raw_eff)

        if kit.available_drill_lengths_mm is not None:
            cfg_sel = safety_link.SafetyLinkConfig(
                canal=safety_link.CanalSafetyConfig(
                    canal_path,
                    drill=safety_link.DrillSafetyConfig(site.sleeve, kit),
                ),
                catalog_review=review,
            )
            m_sel = safety_link.measure_safety(site.plan, cfg_sel, error_budget_mm=error_budget_mm)
            sel_eff = m_sel.metrics.get("clearance_drill_canal_effective_mm")
            if sel_eff is not None and math.isfinite(float(sel_eff)):
                selected_effective = float(sel_eff)

    return SiteKitT24Resolution(
        fdi=row.fdi,
        kit_ref=kit.kit_ref or row.kit_ref,
        drill_tip_length_mm=float(kit.drill_tip_length_mm),
        osteotomy_tip_depth_mm=osteotomy_tip_depth_mm,
        drill_depth=dd,
        tip_canal_clearance_mm=tip_clearance,
        tip_canal_effective_mm=tip_effective,
        selected_drill_canal_effective_mm=selected_effective,
    )


@dataclass(frozen=True)
class WaxUp:
    centers: np.ndarray
    inner_samples: np.ndarray
    gingiva: tuple
    opposing: tuple
    neighbours: tuple
    confirmed: bool

    def prepare(self, frame, teeth, fdis, values):
        if self.confirmed is not True or len(self.centers) != len(teeth):
            raise ValueError("Kiểm tra và xác nhận từng tâm mão theo thứ tự FDI")
        x, y, axis = frame[:3, :3].T
        units = []
        for fdi, center in zip(teeth, self.centers):
            spec = VirtualCrownSpec(fdi, tuple(center), tuple(axis), values["bl"], values["md"],
                                    values["height"], tuple(y))
            if fdi not in fdis:
                units.append(spec)
                continue
            mesh = generate_virtual_crown(spec)
            # Same flat cervical plane as the V2-21 bench. Keep its entire boundary
            # (vertices shared with side faces), not the interior of the cap.
            v, faces = mesh
            cap = np.isclose((v-center) @ axis, spec.height_mm/2, atol=1e-9, rtol=0)
            side_faces = faces[~cap[faces].all(axis=1)]
            rim = v[np.intersect1d(np.flatnonzero(cap), side_faces)]
            units.append(BridgeSupport(fdi, center, mesh, rim, self.confirmed))
        design = BridgeDesign(tuple(units), values["width"], values["link_height"],
                              self.gingiva, self.opposing, self.neighbours)
        # V2-21 sampling parameters. The contact bands never authorize penetration.
        cfg = CrownEvalConfig((0., values["contact"]), (0., values["contact"]), values["region"],
                              values["cluster"], 3, 0., values["margin"], values["wall"], 512)
        tibase = load_crown_tibase_params(gap_mm=values["cement"], min_thickness_mm=values["wall"])
        settings = BridgeCollisionSettings(
            CollisionSettings(-axis, self.inner_samples, cfg, mesiodistal_lps=x),
            replace(tibase, spacing_mm=values["spacing"]),
            values["gingival"], values["occlusal"], values["proximal"])
        settings.validate()
        return design, settings


class _Cancellable(Sequence):
    """Check between sites, supports and collision contexts in the unmodified V2-21 loops."""

    def __init__(self, items, cancel):
        self.items = items
        self.cancel = cancel

    def __len__(self):
        return len(self.items)

    def __getitem__(self, key):
        if self.cancel.is_set():
            raise CancelledError()
        return self.items[key]


def _check_common_path_extended(
    rows: Tuple[Draft, ...],
    catalog: Any,
    max_correction: float,
    frame: np.ndarray,
    limits: planner.MultiImplantLimits,
    cancel: Event,
    *,
    unlock: Optional[dict] = None,
    registered_catalog_count: Optional[int] = None,
) -> CommonPathCheck:
    """Delegate 7..MAX_MULTI_SITES evaluation pairwise to unmodified ``check_common_insertion_path``."""
    n = len(rows)
    if not (2 <= n <= MAX_MULTI_SITES):
        raise ValueError(f"Cần 2–{MAX_MULTI_SITES} trụ FDI khác nhau trên cùng hàm")
    deviations: List[Optional[float]] = [None] * n
    depths: List[Any] = [None] * n
    site_violations: List[List[str]] = [[] for _ in range(n)]
    pair_violations: List[str] = []
    pairs = []
    jaw = None
    insertion_axis = None
    for i, j in combinations(range(n), 2):
        if cancel.is_set():
            raise CancelledError()
        pair_rows = (rows[i], rows[j])
        pair_sites, pair_review, pair_kit = checked_sites(
            pair_rows,
            catalog,
            max_correction,
            unlock=unlock,
            registered_catalog_count=registered_catalog_count,
        )
        sub = check_common_insertion_path(
            pair_sites,
            catalog_review=pair_review,
            kit=pair_kit,
            insertion_pose_lps=frame,
            min_surface_distance_mm=limits.min_surface_distance_mm,
            max_axis_angle_deg=limits.max_axis_angle_deg,
            min_sleeve_gap_mm=limits.min_sleeve_gap_mm,
        )
        if jaw is None:
            jaw = sub.jaw
            insertion_axis = sub.insertion_axis_lps
        for local_idx, global_idx in ((0, i), (1, j)):
            if deviations[global_idx] is None:
                deviations[global_idx] = sub.deviations_deg[local_idx]
                depths[global_idx] = sub.drill_depths[local_idx]
                prefix = f"R{rows[global_idx].fdi}:"
                for v in sub.violations:
                    if v.startswith(prefix) and v not in site_violations[global_idx]:
                        site_violations[global_idx].append(v)
        pair_obj = sub.pairs[0]
        pairs.append(pair_obj)
        pair_prefix = f"R{pair_obj.implant.id_a}/R{pair_obj.implant.id_b}:"
        for v in sub.violations:
            if v.startswith(pair_prefix):
                pair_violations.append(v)
    all_violations: List[str] = []
    for sv in site_violations:
        all_violations.extend(sv)
    all_violations.extend(pair_violations)
    return CommonPathCheck(
        str(jaw),
        tuple(insertion_axis),
        tuple(float(d) for d in deviations),
        tuple(depths),
        tuple(pairs),
        tuple(all_violations),
    )


@dataclass(frozen=True)
class AssessmentRequest:
    pathway: str
    rows: Tuple[Draft, ...]
    catalog: Any
    frame: np.ndarray
    volume: planner.Volume
    masks: planner.AnatomyMasks
    values: dict
    wax_up: Optional[WaxUp] = None
    clinician_canal: Any = None
    clinician_canal_error: Optional[str] = None
    bridge_qc_preset_path: Optional[Path] = None
    unlock: Optional[dict] = None
    registered_catalog_count: Optional[int] = None

    @classmethod
    def for_session(
        cls,
        session: Any,
        bundle: Any,
        ctx: Any,
        rows: Tuple[Draft, ...],
        catalog: Any,
        frame: np.ndarray,
        values: dict,
        wax_up: Optional[WaxUp] = None,
        bridge_qc_preset_path: Optional[Path] = None,
        unlock: Optional[dict] = None,
        registered_catalog_count: Optional[int] = None,
    ) -> "AssessmentRequest":
        """Build a worker-safe request binding live Step-3 clinician canal from *session*/*ctx*."""
        masks = anatomy(bundle, ctx)
        canal_path, canal_error = resolve_clinician_canal(bundle.pathway, session=session, ctx=ctx)
        return cls(
            bundle.pathway, rows, catalog, frame, ctx.volume, masks, values, wax_up,
            clinician_canal=canal_path, clinician_canal_error=canal_error,
            bridge_qc_preset_path=bridge_qc_preset_path,
            unlock=unlock,
            registered_catalog_count=registered_catalog_count,
        )

    def evaluate(self, cancel):
        if cancel.is_set():
            raise CancelledError()
        frames.assert_rigid(self.frame)
        fdis = tuple(r.fdi for r in self.rows)
        teeth = span(self.pathway, fdis)
        v = self.values
        active_catalog, reg_count = _resolve_catalog_source(
            self.catalog,
            self.rows,
            registered_catalog_count=self.registered_catalog_count,
        )
        unlock_doc = _resolve_unlock_for_catalog(self.catalog, self.unlock)
        eff_reg_count = (
            _effective_multi_reg_count(self.catalog, reg_count, self.registered_catalog_count)
            if unlock_doc is not None
            else reg_count
        )
        limits = planner.MultiImplantLimits("S7 · " + active_catalog["catalog_version"], v["surface"],
                                            v["angle"], v["sleeve"], v["canal"], v["sinus"],
                                            v["bone"], v["budget"])
        sites, review, kit = checked_sites(
            self.rows,
            self.catalog,
            v["correction"],
            unlock=unlock_doc,
            registered_catalog_count=eff_reg_count,
        )
        sites = _Cancellable(sites, cancel)
        args = dict(catalog_review=review, kit=kit, insertion_pose_lps=self.frame)
        if self.wax_up is None:
            # The combined API requires confirmed supports. For the implants-only
            # button run its same two measurements, with no placeholder bridge.
            if len(self.rows) <= 6:
                path = check_common_insertion_path(sites, **args, min_surface_distance_mm=limits.min_surface_distance_mm,
                                                   max_axis_angle_deg=limits.max_axis_angle_deg,
                                                   min_sleeve_gap_mm=limits.min_sleeve_gap_mm)
            else:
                path = _check_common_path_extended(
                    self.rows,
                    self.catalog,
                    v["correction"],
                    self.frame,
                    limits,
                    cancel,
                    unlock=unlock_doc,
                    registered_catalog_count=eff_reg_count,
                )
            if cancel.is_set():
                raise CancelledError()
            distances = planner._site_clearances(sites, path.jaw, review, self.volume, self.masks, limits)
            result = planner.MultiImplantAssessment(path, tuple(distances), None)
        else:
            if len(self.rows) > 6:
                raise ValueError("Cầu ảo chỉ hỗ trợ 2–6 trụ; với 7–8 trụ hãy dùng đánh giá trụ hoặc All-on-X Bar + MUA.")
            bridge_qc_limits = load_bridge_biomechanics_preset(self.bridge_qc_preset_path)
            if cancel.is_set():
                raise CancelledError()
            design, settings = self.wax_up.prepare(self.frame, teeth, fdis, v)
            design = replace(design, units=_Cancellable(design.units, cancel),
                             adjacent_meshes=_Cancellable(design.adjacent_meshes, cancel))
            result = planner.evaluate_multi_implant_plan(
                sites, **args, volume=self.volume, masks=self.masks, limits=limits,
                bridge_design=design, collision_settings=settings,
                bridge_qc_limits=bridge_qc_limits)
        if cancel.is_set():
            raise CancelledError()
        if self.pathway == "mandible" and (self.clinician_canal is not None or self.clinician_canal_error is not None):
            clearances = _apply_clinician_canal_clearances(
                sites, review, result.clearances, limits,
                ai_canal_supplied=self.masks.mandibular_canal is not None,
                clinician_canal=self.clinician_canal,
                clinician_canal_error=self.clinician_canal_error,
            )
            result = replace(result, clearances=clearances)
        if cancel.is_set():
            raise CancelledError()
        return result


# An EDT already in native code can outlive its panel. Keep the single worker
# across panel lifetimes so reopening never overlaps it or waits on the Qt thread.
_ASSESSMENTS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="multi-implant")


class MultiImplantStep:
    """Owner-thread state. Each submission has its own cancellation event."""

    def __init__(self):
        self._disposed = False
        self._cancel = Event()
        self.future = None
        self.result = None

    def invalidate(self):
        self._cancel.set()
        if self.future is not None:
            self.future.cancel()
        self.future = self.result = None

    def start(self, request):
        if self._disposed:
            raise RuntimeError("Ngăn đa trụ đã đóng")
        self.invalidate()
        self._cancel = Event()
        self.future = _ASSESSMENTS.submit(request.evaluate, self._cancel)

    def collect(self):
        job = self.future
        if job is None or not job.done():
            return None
        self.future = None
        if not self._cancel.is_set():
            self.result = job.result()
        return self.result

    def dispose(self):
        self._disposed = True
        self.invalidate()


def describe(result):
    def mm(value):
        return "UNKNOWN" if value is None else f"{value:.3f} mm"

    def gap(measurement, distance):
        if measurement.overlap:
            return f"{mm(distance)} · VA CHẠM (độ xuyên {mm(measurement.penetration_depth_mm)})"
        return ("" if measurement.exactness == EXACT else "cận dưới ") + mm(distance)

    path = result.path
    lines = ["ESTIMATED · " + ("BLOCKED" if result.blocked else "Cần bác sĩ kiểm tra")]
    for pair in path.pairs:
        p = pair.implant
        lines.append(f"R{p.id_a}–R{p.id_b} · nền {mm(pair.platform_distance_mm)} · "
                     f"trục {mm(pair.center_distance_mm)} · mép {gap(p, p.surface_distance_mm)} · "
                     f"phân kỳ {p.axis_angle_deg:.2f}° · sleeve {gap(pair.sleeve, pair.sleeve.distance_mm)}")
    for c, angle in zip(result.clearances, path.deviations_deg):
        lines.append(f"R{c.site_fdi} · lệch hướng lắp {angle:.2f}° · xương {mm(c.bone_wall_mm)} · "
                     f"ống {mm(c.canal_mm)} · xoang {mm(c.sinus_mm)} " + ", ".join(c.violations))
    lines.extend(path.violations)
    b = result.bridge
    if b is None:
        lines.append("Chưa có cầu kiểm tra va chạm.")
    else:
        lines.append(f"Cầu · {b.n_components} mảnh · Euler {b.euler_characteristic} · "
                     f"nướu {mm(b.gingival_gap_mm)} · đối {mm(b.occlusal_gap_mm)}")
        lines.extend(f"R{c.sites[0]}–R{c.sites[1]} · {c.area_mm2:.2f} mm²" for c in b.connectors)
    bridge_qc = getattr(result, "bridge_qc", None)
    bridge_qc_error = getattr(result, "bridge_qc_error", None)
    if bridge_qc is not None or bridge_qc_error is not None:
        summary = bridge_and_tibase_biomechanics_summary(bridge_qc=bridge_qc or None)
        preset_src = getattr(result, "bridge_qc_preset_source", None) or "UNKNOWN"
        if bridge_qc_error is not None or summary["overall_status"] == "UNKNOWN":
            lines.append(
                f"QC cầu: UNKNOWN (không chứng nhận được) · nguồn {preset_src} · cần bác sĩ xác nhận"
            )
        else:
            qc_line = (
                f"QC cầu: {summary['bridge_status']} · nguồn {preset_src} · cần bác sĩ xác nhận · "
                f"A_min {summary['min_connector_area_mm2']:.2f} mm² · "
                f"Z_min {summary['min_section_modulus_mm3']:.2f} mm³ · "
                f"h_min {summary['min_occluso_gingival_height_mm']:.2f} mm"
            )
            if summary["max_pontic_compression_mm"] is not None:
                qc_line += f" · nén nhịp {summary['max_pontic_compression_mm']:.2f} mm"
            lines.append(qc_line)
            if summary["violations"]:
                lines.append("Vi phạm QC cầu: " + ", ".join(summary["violations"]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# V2-91 (BSP-M7-04/05): Tamper-proof, PHI-free Bridge & Ti-Base Biomechanics Summary
# ---------------------------------------------------------------------------

_SUM_MAX_ITEMS = 1024
_SUM_BRIDGE_FIELDS = frozenset(f.name for f in _dc_fields(BridgeConnectorBiomechanics))
_SUM_TIBASE_FIELDS = frozenset(f.name for f in _dc_fields(TiBaseSeatingQC))
_SUM_DISCLAIMER = "ESTIMATED · RESEARCH ONLY — cần bác sĩ kiểm tra và xác nhận lâm sàng."

_SUM_PHI_EMAIL_RE = re.compile(r"[\w.+-]+@(?P<dom>(?:[\w-]+\.)+[A-Za-z]{2,})(?![\w-])")
_SUM_PHI_MASK_RES = (
    re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"),
    re.compile(r"(?<![0-9a-zA-Z])(?:0[xX])?[0-9a-fA-F]{32,}(?![0-9a-zA-Z])"),
    re.compile(
        r"(?<![0-9a-zA-Z])"
        r"(?!cccd\d{9,12})"
        r"(?!\d{9,12}cccd(?![0-9a-zA-Z]))"
        r"(?=[0-9]{0,15}[a-f])[0-9a-f]{16}(?![0-9a-zA-Z])"
    ),
    re.compile(r"(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)"),
    re.compile(r"(?<![\w.])2\.25\.[1-9]\d{8,45}(?!\d)"),
    re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}[-./](?:0[1-9]|1[0-2])[-./](?:0[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(r"(?<![\d])\d{1,2}[-./]\d{1,2}[-./]\d{4}(?!\d)"),
)
_SUM_PHI_SEP_NON_DOT = r"(?:\s*[-/]\s*|\s+)"
_SUM_PHI_SEP_GROUP = r"(?:\s*[-./]\s*|\s+)"
_SUM_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+[1-9]\d{7,14}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])(?:84|0)[1-9]\d{8,9}(?!\d)(?!\.\d)"),
)
_SUM_PHI_PHONE_INTL_RES = (
    re.compile(r"(?<![\d.])\+\d{1,3}(?:\.\d{2,9}){2,4}(?!\d)(?!\.\d)"),
    re.compile(
        r"(?<![\d.])"
        r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
        r"(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
        r"\d{1,12}"
        r"(?:" + _SUM_PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
        r"(?:\s*\.\s*\d{2,9}){0,3}"
        r"(?!\d)(?!\.\d)"
    ),
)
_SUM_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _SUM_PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _SUM_PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_SUM_PHI_ID_GROUPED_RE = re.compile(r"(?<![\d.])\d{3}[\s-]\d{3}[\s-]\d{3}(?:[\s-]\d{3})?(?!\d)(?!\.\d)")
_SUM_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,12}(?!\d)(?!\.\d)")
_SUM_PHI_PATIENT_MARKER_RE = re.compile(
    r"(?:^|[^\w]|_)(?:"
    r"patient(?:[\s_-]*(?:name|id))?"
    r"|b[eệ]nh[\s_-]*nh[aâ]n"
    r"|h[oọ][\s_-]*(?:v[aà][\s_-]*)?t[eê]n"
    r"|ng[aà]y[\s_-]*sinh"
    r"|dob"
    r"|bn|mrn|cccd|cmnd|s[dđ]t"
    r")\s*[:=](?:\s*\S|\s*$)",
    re.IGNORECASE,
)
# Character classes prevent false positives in static portability path scanners.
_SUM_PHI_USER_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc)[/][^\s\"']+"
    r"|(?<!\w)~[/\\][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:[\\/](?:Users|Documents|Desktop|Downloads|home|Temp|AppData|Program|Patients)[^\s\"']*"
    r"|(?<!\w)[A-Za-z]:[\\/][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:(?=$|[\s\"'])"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r")",
    re.IGNORECASE,
)
_SUM_PHI_PATH_TOKEN_RE = re.compile(
    r"(?:[/\\]|(?<!\w)[A-Za-z]:|file:[/]{2,}|~[/\\])",
    re.IGNORECASE,
)
_SUM_FORBIDDEN_LITERAL_RE = re.compile(
    r"\b(?:nan|inf|infinity|true|false|none|null)\b",
    re.IGNORECASE,
)
_SUM_PHI_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_SUM_PHI_COLON_SLASH_MAP: Dict[int, str] = {
    0x02D0: ":",
    0x02F8: ":",
    0x0589: ":",
    0x05C3: ":",
    0x1365: ":",
    0x1366: ":",
    0x1804: ":",
    0x205A: ":",
    0x205D: ":",
    0x2236: ":",
    0x2982: ":",
    0x2AF6: ":",
    0xA789: ":",
    0xFE13: ":",
    0xFE55: ":",
    0xFF1A: ":",
    0x2044: "/",
    0x2215: "/",
    0x29F8: "/",
    0x2216: "\\",
    0x29F5: "\\",
    0x29F9: "\\",
}
_SUM_CONFUSABLE_MAP: Dict[int, int] = {
    **_GUARD_CONFUSABLE_MAP,
    **str.maketrans(
        {
            "\u019f": "O",
            "\u0250": "a",
            "\u0262": "G",
            "\u0274": "N",
            "\u028f": "Y",
            "\u1d00": "A",
            "\u1d04": "C",
            "\u1d05": "D",
            "\u1d07": "E",
            "\u1d0a": "J",
            "\u1d0b": "K",
            "\u1d0c": "L",
            "\u1d0d": "M",
            "\u1d0f": "O",
            "\u1d18": "P",
            "\u1d1b": "T",
            "\u1d1c": "U",
            "\u1d20": "V",
            "\u1d21": "W",
            "\u1d22": "Z",
        }
    ),
}


def _sum_looks_like_compact_ts(run: str) -> bool:
    if len(run) not in (10, 12, 14) or run[:2] not in ("19", "20"):
        return False
    month, day, hour = int(run[4:6]), int(run[6:8]), int(run[8:10])
    if not (1 <= month <= 12 and 1 <= day <= 31 and hour <= 23):
        return False
    if len(run) >= 12 and int(run[10:12]) > 59:
        return False
    if len(run) == 14 and int(run[12:14]) > 59:
        return False
    return True


_SUM_EXTRA_DICOM_ALTS = "|".join(re.escape(t.lower()) for t in sorted(_GUARD_DICOM_TAGS))
_SUM_PHI_COMPACT_RE = re.compile(
    r"(?:"
    + _SUM_EXTRA_DICOM_ALTS
    + r"|patient|mrn|dob|birthdate|birthtime|dateofbirth|"
    r"fullname|firstname|lastname|givenname|familyname|surname|nationalid|passport|"
    r"accessionnumber|accessionnum|accession|studyid|studyinstanceuid|"
    r"seriesinstanceuid|sopinstanceuid|issuerofpatientid|"
    r"referringphysician|performingphysician|institutionname|medicalrecord|"
    r"operatorsname|operatorname|deviceserialnumber|"
    r"requestedprocedureid|scheduledprocedurestepid|performedprocedurestepid|"
    r"procedurestepid|scheduledprocedurestep|performedprocedurestep|admissionid|"
    r"ngaysinh|hovaten|hoten|benhnhan|tenbn|sobenhan|benhan|sohoso|"
    r"sodienthoai|dienthoai|diachi|cancuoc|chungminh|bhyt|"
    r"cccd|cmnd|sdt|ssn|phone|email|address|bn\d+)",
    re.ASCII,
)
_SUM_PHI_DATE_RE = re.compile(
    r"(?<!\d)(?:(?:19|20)\d{2}[-_./\s](?:0?[1-9]|1[0-2])[-_./\s](?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])[-_./\s](?:0?[1-9]|1[0-2])[-_./\s](?:19|20)\d{2})(?!\d)",
    re.ASCII,
)
_SUM_DICOM_TAG_RE = re.compile(
    r"(?<![0-9])(?:0008|0010|0012|0018|0020|0028|0032|0038|0040|0042)[,:._\-/\s]{0,2}[0-9a-f]{4}(?![0-9a-f])",
    re.IGNORECASE | re.ASCII,
)
_SUM_F06_COMPACT_RE = re.compile(
    r"(?:hounsfield|misch|lekholm|zarb|calibrated|bonedensity|matdoxuong|tytrongxuong|"
    r"giatrixam|giatridoxam|giatrianhxam|trungbinhxam|anhxam|dosangxam|"
    r"doxam|mucxam|mucdoxam|thangxam|thangdoxam|cuongdoxam|chisoxam|matdoxam|"
    r"matdodinhluong|donvihu|giatrihu|chisohu|"
    r"density[0-9]+|"
    r"(?:gray|grey)scale[0-9]*|(?:gray|grey)[0-9]+|[0-9]+(?:gray|grey)(?![a-z])|"
    r"(?:gray|grey)(?:value|val|mean|min|max|std|median|avg|score|raw)[0-9]*|"
    r"(?:hu|gv)(?:value|val|mean|min|max|std|median|avg|score|raw)[0-9]*|"
    r"(?:value|val|mean|min|max|std|median|avg|score|raw)(?:hu|gv)[0-9]*|"
    r"(?:hu|gv)[0-9]+|[0-9]+(?:hu|gv)(?![a-z]))",
    re.ASCII,
)
_SUM_F06_FOLDED_RE = re.compile(
    r"(?:^|[^A-Za-z])(?:hu|gv)(?![A-Za-z])|h[-_.]+u(?![A-Za-z])"
    r"|(?:^|[^A-Za-z0-9])xam[-_.\s]*[0-9]+"
    r"|(?:^|[^A-Za-z0-9])d[-_.\s]*[1-5](?![A-Za-z0-9])|(?<![0-9])d[1-5](?![A-Za-z0-9])",
    re.IGNORECASE | re.ASCII,
)


def _sum_fold_unicode_digits(text: str) -> str:
    out: List[str] = []
    for ch in text:
        if not ch.isascii() and unicodedata.category(ch) == "Nd":
            out.append(str(unicodedata.decimal(ch)))
        else:
            out.append(ch)
    return "".join(out)


def _sum_fold_ascii(text: str) -> str:
    mapped = text.translate(_SUM_CONFUSABLE_MAP).translate(_SUM_PHI_COLON_SLASH_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfkc = "".join(ch for ch in nfkc if unicodedata.category(ch) not in ("Cf", "Mc", "Me"))
    nfkc = _sum_fold_unicode_digits(nfkc)
    nfkc = nfkc.translate(_SUM_PHI_DASH_MAP).translate(_SUM_PHI_COLON_SLASH_MAP).replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", nfkc)
    return "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me")).replace("đ", "d").replace("Đ", "D")


def _sum_phi_kind(text: str) -> Optional[str]:
    mapped = text.translate(_SUM_CONFUSABLE_MAP).translate(_SUM_PHI_COLON_SLASH_MAP)
    cleaned = unicodedata.normalize("NFKC", mapped)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    cleaned = _sum_fold_unicode_digits(cleaned)
    cleaned = cleaned.translate(_SUM_PHI_DASH_MAP).translate(_SUM_PHI_COLON_SLASH_MAP)
    if _SUM_PHI_PATIENT_MARKER_RE.search(cleaned):
        return "patient_marker"
    ascii_folded = _sum_fold_ascii(text)
    compact = re.sub(r"[^A-Za-z0-9]+", "", ascii_folded).lower()
    if _SUM_PHI_COMPACT_RE.search(compact):
        return "patient_marker"
    if _SUM_DICOM_TAG_RE.search(ascii_folded):
        return "patient_marker"
    if _SUM_PHI_DATE_RE.search(ascii_folded):
        return "birth_date"
    if re.search(r"\d{9,}", compact):
        return "national_id"
    if _SUM_PHI_USER_PATH_RE.search(cleaned):
        return "user_path"
    if _SUM_PHI_PATH_TOKEN_RE.search(cleaned):
        return "path_token"
    if _SUM_PHI_EMAIL_RE.search(cleaned) or _SUM_PHI_EMAIL_RE.search(ascii_folded):
        return "email"
    for rx in _SUM_PHI_MASK_RES:
        cleaned = rx.sub(" ", cleaned)
    if any(rx.search(cleaned) for rx in _SUM_PHI_PHONE_CONTIGUOUS_RES):
        return "phone"
    for rx in _SUM_PHI_PHONE_INTL_RES:
        for m in rx.finditer(cleaned):
            matched = m.group(0)
            digits = sum(ch.isdigit() for ch in matched)
            min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
            if min_digits <= digits <= 15:
                return "phone"
    for rx in _SUM_PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(cleaned):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return "phone"
    if _SUM_PHI_ID_GROUPED_RE.search(cleaned):
        return "national_id"
    for m in _SUM_PHI_ID_RUN_RE.finditer(cleaned):
        if not _sum_looks_like_compact_ts(m.group(0)):
            return "national_id"
    return None


def _sum_validate_plain_id(value: Any, field_name: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{field_name} must be an exact plain str")
    if not value.strip() or len(value) > 128:
        raise ValueError(f"{field_name} must be a non-empty identifier (<= 128 chars)")
    if any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _GUARD_FORBIDDEN_CATS for ch in value):
        raise ValueError(f"{field_name} contains disallowed control or format characters")
    if any(ch in value for ch in ('"', "'", "=")):
        raise ValueError(f"{field_name} contains disallowed delimiter characters")
    phi_kind = _sum_phi_kind(value)
    if phi_kind is not None:
        raise ValueError(f"{field_name} rejected: suspected PHI or file path ({phi_kind})")
    norm = unicodedata.normalize("NFKC", value.translate(_SUM_CONFUSABLE_MAP))
    if any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _GUARD_FORBIDDEN_CATS for ch in norm):
        raise ValueError(f"{field_name} contains disallowed control or format characters")
    if _SUM_FORBIDDEN_LITERAL_RE.search(norm):
        raise ValueError(f"{field_name} contains forbidden literal token")
    ascii_folded = _sum_fold_ascii(value)
    compact = re.sub(r"[^A-Za-z0-9]+", "", ascii_folded).lower()
    if _SUM_F06_COMPACT_RE.search(compact) or _SUM_F06_FOLDED_RE.search(ascii_folded):
        raise ValueError(f"{field_name} rejected: disallowed quantitative bone density label")
    try:
        reject_quantitative_density(value, _path=field_name)
        reject_quantitative_density(ascii_folded, _path=field_name)
    except Exception:
        raise ValueError(f"{field_name} rejected: disallowed quantitative bone density label") from None
    raw_nfkc = unicodedata.normalize("NFKC", value)
    raw_nfd = unicodedata.normalize("NFD", raw_nfkc)
    raw_folded = "".join(
        ch for ch in raw_nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me")
    ).replace("đ", "d").replace("Đ", "D")
    if (
        _guard_has_non_latin_letter(value)
        or _guard_has_non_latin_letter(raw_nfkc)
        or any(unicodedata.category(ch).startswith("L") and not ch.isascii() for ch in raw_folded)
    ):
        raise ValueError(f"{field_name} rejected: disallowed non-ASCII Unicode letter or homoglyph")
    if any(unicodedata.category(ch) == "Nd" and not ch.isascii() for ch in value) or any(
        unicodedata.category(ch).startswith("N") and not ch.isascii() for ch in raw_nfkc
    ):
        raise ValueError(f"{field_name} rejected: disallowed non-ASCII Unicode digit or numeric character")
    if any(ord(ch) in _SUM_PHI_COLON_SLASH_MAP for ch in value) or any(
        ord(ch) in _SUM_PHI_COLON_SLASH_MAP for ch in raw_nfkc
    ):
        raise ValueError(f"{field_name} rejected: disallowed Unicode delimiter homoglyph")
    try:
        _guard_validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PhiF06GuardError:
        raise ValueError(f"{field_name} rejected: suspected PHI, path, or disallowed label") from None
    return value


def _sum_require_finite_float(
    val: Any,
    label: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = True,
) -> float:
    if type(val) is not float or not math.isfinite(val):
        raise ValueError(f"{label} must be a finite float")
    if not allow_negative and val < 0.0:
        raise ValueError(f"{label} must be non-negative")
    if not allow_zero and val == 0.0:
        raise ValueError(f"{label} must be strictly positive")
    return val


def _sum_unpack_qc_items(raw: Any, expected_cls: type, label: str) -> List[Any]:
    if raw is None:
        return []
    if type(raw) is expected_cls:
        return [raw]
    if type(raw) in (list, tuple):
        if len(raw) == 0:
            raise ValueError(f"{label} must not be an empty sequence (pass None if omitted)")
        if len(raw) > _SUM_MAX_ITEMS:
            raise ValueError(f"{label} exceeds maximum item bound ({_SUM_MAX_ITEMS})")
        items: List[Any] = []
        for idx, elem in enumerate(raw):
            if type(elem) is not expected_cls:
                raise ValueError(f"{label}[{idx}] must be an exact {expected_cls.__name__}")
            items.append(elem)
        return items
    raise ValueError(f"{label} must be None, an exact {expected_cls.__name__}, or a list/tuple thereof")


def _sum_verify_and_serialize_bridge(item: Any, idx: int) -> Dict[str, Any]:
    if type(item) is not BridgeConnectorBiomechanics:
        raise ValueError(f"bridge_qc[{idx}] must be an exact BridgeConnectorBiomechanics")
    raw_dict = object.__getattribute__(item, "__dict__")
    if set(raw_dict.keys()) != _SUM_BRIDGE_FIELDS:
        raise ValueError(f"bridge_qc[{idx}] contains unexpected or shadowed attributes")
    # Non-polymorphic validation call (immune to instance-shadowed validate).
    BridgeConnectorBiomechanics.validate(item)

    get = object.__getattribute__
    span_len = _sum_require_finite_float(get(item, "span_length_mm"), "span_length_mm", allow_zero=False, allow_negative=False)
    n_st = get(item, "n_stations")
    bn_idx = get(item, "bottleneck_station_index")
    if type(n_st) is not int or not (1 <= n_st <= _SUM_MAX_ITEMS):
        raise ValueError(f"bridge_qc[{idx}].n_stations invalid")
    if type(bn_idx) is not int or not (0 <= bn_idx < n_st):
        raise ValueError(f"bridge_qc[{idx}].bottleneck_station_index invalid")
    bn_frac = _sum_require_finite_float(get(item, "bottleneck_station_fraction"), "bottleneck_station_fraction", allow_zero=False, allow_negative=False)
    if not (0.0 < bn_frac < 1.0) or abs(bn_frac * float(n_st + 1) - float(bn_idx + 1)) > 1.0 + 1e-9:
        raise ValueError(f"bridge_qc[{idx}].bottleneck_station_fraction mismatch")

    centroid = get(item, "bottleneck_centroid_lps")
    if type(centroid) is not tuple or len(centroid) != 3:
        raise ValueError(f"bridge_qc[{idx}].bottleneck_centroid_lps invalid")
    centroid_out = [_sum_require_finite_float(c, f"bridge_qc[{idx}].centroid") for c in centroid]

    min_area = _sum_require_finite_float(get(item, "min_area_mm2"), "min_area_mm2", allow_zero=False, allow_negative=False)
    min_i = _sum_require_finite_float(get(item, "min_second_moment_mm4"), "min_second_moment_mm4", allow_zero=False, allow_negative=False)
    min_z = _sum_require_finite_float(get(item, "min_section_modulus_mm3"), "min_section_modulus_mm3", allow_zero=False, allow_negative=False)
    min_h = _sum_require_finite_float(get(item, "min_occluso_gingival_height_mm"), "min_occluso_gingival_height_mm", allow_zero=False, allow_negative=False)
    min_w = _sum_require_finite_float(get(item, "min_bucco_lingual_width_mm"), "min_bucco_lingual_width_mm", allow_zero=False, allow_negative=False)

    bn_area = _sum_require_finite_float(get(item, "bottleneck_area_mm2"), "bottleneck_area_mm2", allow_zero=False, allow_negative=False)
    bn_i = _sum_require_finite_float(get(item, "bottleneck_second_moment_mm4"), "bottleneck_second_moment_mm4", allow_zero=False, allow_negative=False)
    bn_z = _sum_require_finite_float(get(item, "bottleneck_section_modulus_mm3"), "bottleneck_section_modulus_mm3", allow_zero=False, allow_negative=False)
    bn_h = _sum_require_finite_float(get(item, "bottleneck_height_mm"), "bottleneck_height_mm", allow_zero=False, allow_negative=False)
    bn_w = _sum_require_finite_float(get(item, "bottleneck_width_mm"), "bottleneck_width_mm", allow_zero=False, allow_negative=False)

    req_area = _sum_require_finite_float(get(item, "required_connector_area_mm2"), "required_connector_area_mm2", allow_zero=False, allow_negative=False)
    req_z = _sum_require_finite_float(get(item, "required_section_modulus_mm3"), "required_section_modulus_mm3", allow_zero=False, allow_negative=False)
    req_h = _sum_require_finite_float(get(item, "required_occluso_gingival_height_mm"), "required_occluso_gingival_height_mm", allow_zero=False, allow_negative=False)
    concavity = _sum_require_finite_float(get(item, "pontic_basal_concavity_mm"), "pontic_basal_concavity_mm", allow_zero=True, allow_negative=False)

    if (
        min_area > bn_area + 1e-12
        or min_i > bn_i + 1e-12
        or min_z > bn_z + 1e-12
        or min_h > bn_h + 1e-12
        or min_w > bn_w + 1e-12
    ):
        raise ValueError(f"bridge_qc[{idx}] global minima inconsistent with bottleneck station")
    if n_st == 1 and not (
        math.isclose(min_area, bn_area, rel_tol=1e-12, abs_tol=1e-12)
        and math.isclose(min_i, bn_i, rel_tol=1e-12, abs_tol=1e-12)
        and math.isclose(min_z, bn_z, rel_tol=1e-12, abs_tol=1e-12)
        and math.isclose(min_h, bn_h, rel_tol=1e-12, abs_tol=1e-12)
        and math.isclose(min_w, bn_w, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise ValueError(f"bridge_qc[{idx}] single-station minima inconsistent with bottleneck station")
    f_bn_a, f_bn_i, f_bn_z = Fraction(bn_area), Fraction(bn_i), Fraction(bn_z)
    f_bn_h, f_bn_w = Fraction(bn_h), Fraction(bn_w)
    tol_up = Fraction(1_000_000_001, 1_000_000_000)
    tol_abs = Fraction(1, 10**12)
    if f_bn_a > f_bn_h * f_bn_w * tol_up + tol_abs:
        raise ValueError(f"bridge_qc[{idx}] bottleneck area exceeds height * width bounding box")
    if f_bn_i > (f_bn_a * f_bn_h * f_bn_h / 4) * tol_up + tol_abs:
        raise ValueError(f"bridge_qc[{idx}] bottleneck second moment exceeds centroidal variance bound A*h^2/4")
    if f_bn_i > (f_bn_w * f_bn_h * f_bn_h * f_bn_h / 12) * tol_up + tol_abs:
        raise ValueError(f"bridge_qc[{idx}] bottleneck second moment exceeds containing-rectangle bound w*h^3/12")
    f_zh = f_bn_z * f_bn_h
    if (
        f_zh < f_bn_i * Fraction(999_999_999, 1_000_000_000) - tol_abs
        or f_zh > f_bn_i * Fraction(2_000_000_002, 1_000_000_000) + tol_abs
    ):
        raise ValueError(f"bridge_qc[{idx}] section modulus violates physical I_occ/height bounds")

    f_g_ratio = min(Fraction(min_area) / Fraction(req_area), Fraction(min_z) / Fraction(req_z), Fraction(min_h) / Fraction(req_h))
    f_bn_ratio = min(f_bn_a / Fraction(req_area), f_bn_z / Fraction(req_z), f_bn_h / Fraction(req_h))
    if f_bn_ratio > f_g_ratio * Fraction(1_000_000_000_010, 1_000_000_000_000) + Fraction(1, 10**12):
        raise ValueError(f"bridge_qc[{idx}] bottleneck ratio inconsistent with global minima")
    if f_g_ratio < 1 and f_bn_ratio >= 1:
        raise ValueError(f"bridge_qc[{idx}] failing global minima inconsistent with passing bottleneck")

    # Independently cross-verify all pass/fail flags, statuses, and violations.
    exp_a_ok = bool(min_area >= req_area)
    exp_z_ok = bool(min_z >= req_z)
    exp_h_ok = bool(min_h >= req_h)
    if (
        get(item, "connector_area_ok") is not exp_a_ok
        or get(item, "section_modulus_ok") is not exp_z_ok
        or get(item, "occluso_gingival_height_ok") is not exp_h_ok
    ):
        raise ValueError(f"bridge_qc[{idx}] connector check flags tampered")

    exp_conn_status = "PASS" if (exp_a_ok and exp_z_ok and exp_h_ok) else "FAIL"
    conn_status = get(item, "connector_status")
    if type(conn_status) is not str or conn_status != exp_conn_status:
        raise ValueError(f"bridge_qc[{idx}].connector_status tampered")

    p_checked = get(item, "pontic_gingiva_checked")
    p_rl = get(item, "pontic_ridge_lap_overhang")
    if type(p_checked) is not bool or type(p_rl) is not bool:
        raise ValueError(f"bridge_qc[{idx}] pontic boolean flags invalid")
    if p_rl and concavity <= 1e-6:
        raise ValueError(f"bridge_qc[{idx}] ridge_lap_overhang inconsistent with zero basal concavity")

    exp_violations: List[str] = []
    if not exp_a_ok:
        exp_violations.append("connector_area_below_min")
    if not exp_z_ok:
        exp_violations.append("section_modulus_below_min")
    if not exp_h_ok:
        exp_violations.append("occluso_gingival_height_below_min")

    p_clear = get(item, "pontic_min_basal_clearance_mm")
    p_comp = get(item, "pontic_max_compression_mm")
    p_limit = get(item, "max_pontic_compression_mm")
    if not p_checked:
        if p_clear is not None or p_comp is not None or p_limit is not None or p_rl is not False:
            raise ValueError(f"bridge_qc[{idx}] pontic fields tampered while unchecked")
        exp_p_status = "NOT_EVALUATED"
    else:
        p_clear = _sum_require_finite_float(p_clear, "pontic_min_basal_clearance_mm")
        p_comp = _sum_require_finite_float(p_comp, "pontic_max_compression_mm", allow_zero=True, allow_negative=False)
        p_limit = _sum_require_finite_float(p_limit, "max_pontic_compression_mm", allow_zero=True, allow_negative=False)
        if not math.isclose(p_comp, max(0.0, -p_clear), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"bridge_qc[{idx}] pontic compression inconsistent with clearance")
        if p_comp > p_limit:
            exp_violations.append("pontic_compression_exceeds_limit")
        if p_rl:
            exp_violations.append("pontic_ridge_lap_overhang")
        exp_p_status = "PASS" if (p_comp <= p_limit and not p_rl) else "FAIL"

    p_status = get(item, "pontic_status")
    if type(p_status) is not str or p_status != exp_p_status:
        raise ValueError(f"bridge_qc[{idx}].pontic_status tampered")

    exp_overall = "PASS" if (exp_conn_status == "PASS" and exp_p_status in ("PASS", "NOT_EVALUATED")) else "FAIL"
    overall = get(item, "overall_status")
    if type(overall) is not str or overall != exp_overall:
        raise ValueError(f"bridge_qc[{idx}].overall_status tampered")

    violations = get(item, "violations")
    if type(violations) is not tuple or any(type(v) is not str for v in violations) or violations != tuple(exp_violations):
        raise ValueError(f"bridge_qc[{idx}].violations tampered")

    if (
        type(get(item, "frame")) is not str
        or get(item, "frame") != "CBCT_LPS"
        or type(get(item, "status")) is not str
        or get(item, "status") != "ESTIMATED"
        or type(get(item, "review_status")) is not str
        or get(item, "review_status") != "draft_ai"
        or get(item, "requires_doctor_confirmation") is not True
    ):
        raise ValueError(f"bridge_qc[{idx}] metadata tampered")

    raw_bid = get(item, "bridge_id")
    clean_bid = _sum_validate_plain_id(raw_bid, f"bridge_qc[{idx}].bridge_id") if raw_bid is not None else f"bridge_{idx + 1}"

    return {
        "bridge_id": clean_bid,
        "span_length_mm": span_len,
        "n_stations": n_st,
        "min_area_mm2": min_area,
        "min_second_moment_mm4": min_i,
        "min_section_modulus_mm3": min_z,
        "min_occluso_gingival_height_mm": min_h,
        "min_bucco_lingual_width_mm": min_w,
        "bottleneck_station_index": bn_idx,
        "bottleneck_station_fraction": bn_frac,
        "bottleneck_centroid_lps": centroid_out,
        "bottleneck_area_mm2": bn_area,
        "bottleneck_second_moment_mm4": bn_i,
        "bottleneck_section_modulus_mm3": bn_z,
        "bottleneck_height_mm": bn_h,
        "bottleneck_width_mm": bn_w,
        "required_connector_area_mm2": req_area,
        "required_section_modulus_mm3": req_z,
        "required_occluso_gingival_height_mm": req_h,
        "connector_area_ok": exp_a_ok,
        "section_modulus_ok": exp_z_ok,
        "occluso_gingival_height_ok": exp_h_ok,
        "connector_status": exp_conn_status,
        "pontic_gingiva_checked": p_checked,
        "pontic_min_basal_clearance_mm": p_clear,
        "pontic_max_compression_mm": p_comp,
        "max_pontic_compression_mm": p_limit,
        "pontic_basal_concavity_mm": concavity,
        "pontic_ridge_lap_overhang": p_rl,
        "pontic_status": exp_p_status,
        "overall_status": exp_overall,
        "violations": list(exp_violations),
        "frame": "CBCT_LPS",
        "status": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
    }


def _sum_verify_and_serialize_tibase(item: Any, idx: int) -> Dict[str, Any]:
    if type(item) is not TiBaseSeatingQC:
        raise ValueError(f"tibase_qc[{idx}] must be an exact TiBaseSeatingQC")
    raw_dict = object.__getattribute__(item, "__dict__")
    if set(raw_dict.keys()) != _SUM_TIBASE_FIELDS:
        raise ValueError(f"tibase_qc[{idx}] contains unexpected or shadowed attributes")
    # Non-polymorphic validation call (immune to instance-shadowed validate).
    TiBaseSeatingQC.validate(item)

    get = object.__getattribute__
    ch_rad = _sum_require_finite_float(get(item, "chimney_radius_mm"), "chimney_radius_mm", allow_zero=False, allow_negative=False)
    ch_h = _sum_require_finite_float(get(item, "chimney_height_mm"), "chimney_height_mm", allow_zero=False, allow_negative=False)
    min_r = _sum_require_finite_float(get(item, "min_radial_distance_mm"), "min_radial_distance_mm")
    min_rad_wall = _sum_require_finite_float(get(item, "min_radial_wall_mm_measured"), "min_radial_wall_mm_measured")
    min_occ_cap = _sum_require_finite_float(get(item, "min_occlusal_cap_mm_measured"), "min_occlusal_cap_mm_measured")
    seat_gap = _sum_require_finite_float(get(item, "axial_seating_gap_mm"), "axial_seating_gap_mm", allow_zero=True, allow_negative=False)
    rad_interf = _sum_require_finite_float(get(item, "socket_radial_interference_mm"), "socket_radial_interference_mm", allow_zero=True, allow_negative=False)
    req_rad = _sum_require_finite_float(get(item, "required_radial_wall_mm"), "required_radial_wall_mm", allow_zero=True, allow_negative=False)
    req_occ = _sum_require_finite_float(get(item, "required_occlusal_cap_mm"), "required_occlusal_cap_mm", allow_zero=True, allow_negative=False)

    f_diff = Fraction(min_r) - Fraction(ch_rad)
    f_wall = Fraction(min_rad_wall)
    f_req = Fraction(req_rad)
    f_tol = max(Fraction(1, 10**12) * max(abs(f_wall), abs(f_diff)), Fraction(1, 10**12))
    if abs(f_wall - f_diff) > f_tol:
        raise ValueError(f"tibase_qc[{idx}] radial wall arithmetic tampered")
    if (f_diff < 0) != (min_rad_wall < 0.0):
        raise ValueError(f"tibase_qc[{idx}] radial wall sign tampered")
    if (f_diff >= f_req) != (f_wall >= f_req):
        raise ValueError(f"tibase_qc[{idx}] radial wall threshold verdict tampered")

    occ_cov = get(item, "occlusal_disk_covered")
    if type(occ_cov) is not bool:
        raise ValueError(f"tibase_qc[{idx}].occlusal_disk_covered invalid")

    exp_seat_gap = bool(seat_gap > 1e-6)
    exp_rad_interf = bool(rad_interf > 1e-6)
    exp_seated = bool((not exp_seat_gap) and (not exp_rad_interf))
    exp_rad_perf = bool(min_rad_wall < 0.0)
    exp_occ_perf = bool((min_occ_cap < 0.0) or (not occ_cov))
    exp_perf = bool(exp_rad_perf or exp_occ_perf)
    exp_rad_ok = bool((not exp_rad_perf) and (min_rad_wall >= req_rad))
    exp_occ_ok = bool((not exp_occ_perf) and (min_occ_cap >= req_occ))

    if seat_gap > ch_h and not exp_perf:
        raise ValueError(f"tibase_qc[{idx}] seating gap exceeds chimney height without perforation")

    if (
        get(item, "axial_seated") is not exp_seated
        or get(item, "chimney_perforated") is not exp_perf
        or get(item, "radial_wall_ok") is not exp_rad_ok
        or get(item, "occlusal_cap_ok") is not exp_occ_ok
    ):
        raise ValueError(f"tibase_qc[{idx}] boolean flags tampered")

    exp_violations: List[str] = []
    if exp_seat_gap:
        exp_violations.append("axial_seating_gap")
    if exp_rad_interf:
        exp_violations.append("socket_radial_interference")
    if exp_rad_perf:
        exp_violations.append("chimney_radial_perforation")
    elif not exp_rad_ok:
        exp_violations.append("radial_wall_below_min")
    if exp_occ_perf:
        exp_violations.append("chimney_occlusal_perforation")
    elif not exp_occ_ok:
        exp_violations.append("occlusal_cap_below_min")

    exp_overall = "PASS" if (exp_seated and not exp_perf and exp_rad_ok and exp_occ_ok) else "FAIL"
    overall = get(item, "overall_status")
    if type(overall) is not str or overall != exp_overall:
        raise ValueError(f"tibase_qc[{idx}].overall_status tampered")

    violations = get(item, "violations")
    if type(violations) is not tuple or any(type(v) is not str for v in violations) or violations != tuple(exp_violations):
        raise ValueError(f"tibase_qc[{idx}].violations tampered")

    if (
        type(get(item, "frame")) is not str
        or get(item, "frame") != "CBCT_LPS"
        or type(get(item, "status")) is not str
        or get(item, "status") != "ESTIMATED"
        or type(get(item, "review_status")) is not str
        or get(item, "review_status") != "draft_ai"
        or get(item, "requires_doctor_confirmation") is not True
    ):
        raise ValueError(f"tibase_qc[{idx}] metadata tampered")

    raw_cid = get(item, "crown_id")
    clean_cid = _sum_validate_plain_id(raw_cid, f"tibase_qc[{idx}].crown_id") if raw_cid is not None else f"tibase_{idx + 1}"

    return {
        "crown_id": clean_cid,
        "chimney_radius_mm": ch_rad,
        "chimney_height_mm": ch_h,
        "min_radial_distance_mm": min_r,
        "min_radial_wall_mm_measured": min_rad_wall,
        "min_occlusal_cap_mm_measured": min_occ_cap,
        "axial_seating_gap_mm": seat_gap,
        "socket_radial_interference_mm": rad_interf,
        "required_radial_wall_mm": req_rad,
        "required_occlusal_cap_mm": req_occ,
        "axial_seated": exp_seated,
        "occlusal_disk_covered": occ_cov,
        "chimney_perforated": exp_perf,
        "radial_wall_ok": exp_rad_ok,
        "occlusal_cap_ok": exp_occ_ok,
        "overall_status": exp_overall,
        "violations": list(exp_violations),
        "frame": "CBCT_LPS",
        "status": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
    }


def bridge_and_tibase_biomechanics_summary(
    bridge_qc: Any = None,
    tibase_qc: Any = None,
) -> Dict[str, Any]:
    """Tamper-proof, PHI-free, ``allow_nan=False`` biomechanics QC summary (ESTIMATED / draft_ai).

    Independently cross-verifies exact runtime types, attributes, finite numeric bounds, child
    items vs top-level status/aggregates, and PHI/path hygiene without touching ``ReviewGraph``.
    """
    bridge_raw = _sum_unpack_qc_items(bridge_qc, BridgeConnectorBiomechanics, "bridge_qc")
    tibase_raw = _sum_unpack_qc_items(tibase_qc, TiBaseSeatingQC, "tibase_qc")

    bridge_items = [_sum_verify_and_serialize_bridge(item, idx) for idx, item in enumerate(bridge_raw)]
    tibase_items = [_sum_verify_and_serialize_tibase(item, idx) for idx, item in enumerate(tibase_raw)]

    if not bridge_items:
        bridge_status = "NOT_EVALUATED"
    elif any(item["overall_status"] != "PASS" for item in bridge_items):
        bridge_status = "FAIL"
    else:
        bridge_status = "PASS"

    if not tibase_items:
        tibase_status = "NOT_EVALUATED"
    elif any(item["overall_status"] != "PASS" for item in tibase_items):
        tibase_status = "FAIL"
    else:
        tibase_status = "PASS"

    blocking_reasons: List[str] = []
    all_violations: List[str] = []
    for item in bridge_items:
        bid = item["bridge_id"]
        for v in item["violations"]:
            tag = f"bridge:{bid}:{v}"
            all_violations.append(tag)
            blocking_reasons.append(f"Cầu {bid}: vi phạm kiểm định cơ sinh học ({v}).")
    for item in tibase_items:
        cid = item["crown_id"]
        for v in item["violations"]:
            tag = f"tibase:{cid}:{v}"
            all_violations.append(tag)
            blocking_reasons.append(f"Mão Ti-base {cid}: vi phạm độ khít/thành ống khói ({v}).")

    if not bridge_items and not tibase_items:
        overall_status = "UNKNOWN"
        blocking_reasons.append(
            "Chưa có kết quả kiểm định cơ sinh học cầu răng hoặc Ti-base (UNKNOWN)."
        )
    elif bridge_status == "FAIL" or tibase_status == "FAIL":
        overall_status = "FAIL"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "summary_kind": "bridge_and_tibase_biomechanics_qc",
        "overall_status": overall_status,
        "bridge_status": bridge_status,
        "tibase_status": tibase_status,
        "bridge_count": len(bridge_items),
        "tibase_count": len(tibase_items),
        "bridge_items": bridge_items,
        "tibase_items": tibase_items,
        "bridge": bridge_items[0] if len(bridge_items) == 1 else None,
        "tibase": tibase_items[0] if len(tibase_items) == 1 else None,
        "min_connector_area_mm2": min((x["min_area_mm2"] for x in bridge_items), default=None),
        "min_section_modulus_mm3": min((x["min_section_modulus_mm3"] for x in bridge_items), default=None),
        "min_occluso_gingival_height_mm": min((x["min_occluso_gingival_height_mm"] for x in bridge_items), default=None),
        "max_pontic_compression_mm": max(
            (x["pontic_max_compression_mm"] for x in bridge_items if x["pontic_max_compression_mm"] is not None),
            default=None,
        ),
        "min_tibase_radial_wall_mm": min((x["min_radial_wall_mm_measured"] for x in tibase_items), default=None),
        "min_tibase_occlusal_cap_mm": min((x["min_occlusal_cap_mm_measured"] for x in tibase_items), default=None),
        "any_chimney_perforated": any(x["chimney_perforated"] for x in tibase_items),
        "any_ridge_lap_overhang": any(x["pontic_ridge_lap_overhang"] for x in bridge_items),
        "blocking_reasons": blocking_reasons,
        "violations": all_violations,
        "frame": "CBCT_LPS",
        "status": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "disclaimer": _SUM_DISCLAIMER,
    }
    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
