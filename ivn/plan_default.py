"""A11-12: đường lập kế hoạch MẶC ĐỊNH nối ba cổng BSR (A06 VNS, A12 chọn catalog) sau lưới planner.

NGHIÊN CỨU, KHÔNG DÙNG ĐIỀU TRỊ. Kết quả chỉ là NHÁP (``draft_ai``, ESTIMATED), không bao giờ tự duyệt.

Luồng (``plan_default``):

1. **A12** ``ivn.catalog_select.select_catalog_refs`` (mặc định ``bsr_euclid``: khoảng cách Euclid tương đối, ``<`` nghiêm ngặt,
   sắp D tăng / L tăng) xếp catalog theo kích thước kế hoạch (D*, L*) do người gọi đưa vào. Mục đầu = implant catalog được chọn.
   ``subset_top_n`` (preset) tùy chọn mới cắt lưới planner; mặc định KHÔNG cắt (không lọc ngầm).
2. Lưới planner (``plan_with_diagnostics``) đo mọi ứng viên như trước.
3. **A06** ``ivn.vns_refine.refine_candidates_vns(method="bsr_vns")`` tinh chỉnh vài seed (ưu tiên seed có ``catalog_ref`` = mục
   đã chọn ở bước 1; VNS có thể đổi mức đường kính trong cùng hãng/dòng/chiều dài). Cổng
   ``ivn.plan_refine.safety_guard_ok`` (kể cả metric K10 cặp implant/đường khoan) áp dụng TRONG ``refine_candidates`` và được
   kiểm lại một lần nữa ở đây cho từng ứng viên tinh chỉnh (phòng thủ chiều sâu).

Mọi tham số đến từ preset có nhãn trong ``config/presets/`` (``planning_vns_bsr_observed`` = ``bsr_observed``;
``planning_refine_ivn`` = tham số ImplantVN; ``planning_demo_synthetic`` = kích thước kế hoạch của ca demo). Thiếu/hỏng preset
hoặc thiếu kích thước kế hoạch -> trạng thái ``UNKNOWN_*`` trong provenance và ứng viên lưới giữ nguyên (không bịa mặc định,
không trả 0). Biến thể cũ vẫn gọi được để A/B: ``catalog_method="ivn_maxscore"``, ``refine_method`` ``"ivn_k6_vns"`` / ``"k6"`` /
``"none"``.

R15: EXE!1406d5470 → 14143b0e0(1) → 141439880 → 1414368c0. Giữ VNS,
dùng độ dư K15 (mm), loại hẳn phạt voxel 14144e590 → 141487f40 → 141487840.
Nhánh 141438510 (R11) chỉ chạy riêng qua ``vns_refine.compare_r11``.

Đối chiếu OSS (``opensource/``): ``dentistry-implant-planner/dentistry/implants.py`` coi catalog là "menu, không phải cổng",
không có thuật toán chọn theo kích thước hay tinh chỉnh VNS (chỉ lưới cố định) và ``plan_safety.py`` giữ biên 3.0 mm
giữa implant, 1.5 mm tới răng kề (ở ImplantVN việc đó nằm trong cổng K10); ``Dental-CBCT-Viewer/src/core/implantGeometry.ts`` mô tả
implant bằng điểm vào + trục đơn vị (cùng quy ước ``ImplantPlan``). Khác biệt ghi ở ``docs/knowledge/K15.md`` / ``K24.md``.

Python 3.9, numpy; không GPU.
"""
from __future__ import annotations

import dataclasses
import json
import math
import numbers
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .catalog_select import (
    METHOD_BSR as CATALOG_METHOD_BSR,
    CatalogSelectError,
    catalog_subset_refs,
    select_catalog_refs,
)
from .decision.model import Candidate
from .plan_refine import (
    RefineConfig,
    RefineError,
    SlackTerm,
    improves_seed,
    refine_candidates,
    select_seed_candidates,
)
from .planner import PlannerError, PlannerInput, _extract_catalog_items, plan_with_diagnostics
from .vns_refine import METHOD_BSR as REFINE_METHOD_BSR
from .vns_refine import METHOD_IVN as REFINE_METHOD_IVN
from .vns_refine import BsrVnsConfig, VnsConfig, refine_candidates_vns

PLAN_DEFAULT_VERSION = "V2-10-1"
PRESET_DIR = Path(__file__).resolve().parents[1] / "config" / "presets"
PRESET_VNS = "planning_vns_bsr_observed.json"
PRESET_REFINE = "planning_refine_ivn.json"
PRESET_DEMO = "planning_demo_synthetic.json"

LABEL = "ESTIMATED / draft_ai - cần bác sĩ xác nhận; RESEARCH ONLY, không dùng điều trị"
REFINE_METHODS = (REFINE_METHOD_BSR, REFINE_METHOD_IVN, "k6", "none")

STATUS_OK = "ok"
STATUS_UNKNOWN_CONFIG = "UNKNOWN_CONFIG_MISSING"
STATUS_UNKNOWN_SIZE = "UNKNOWN_NO_PLANNED_SIZE"
STATUS_SKIPPED = "skipped"


class PlanningPresetError(Exception):
    """Preset kế hoạch thiếu/hỏng/thiếu nhãn nguồn (fail closed)."""


# ---------------------------------------------------------------------------- preset


@dataclass(frozen=True)
class PlanningPresets:
    """Ba preset đã kiểm nhãn. ``vns``/``refine``/``demo`` là dict ``khóa -> giá trị``; ``meta`` ghi nguồn từng file."""

    vns: Dict[str, Any]
    refine: Dict[str, Any]
    demo: Dict[str, Any]
    meta: Dict[str, Dict[str, Any]]


def _load_one(path: Path, expect_source: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PlanningPresetError(f"không đọc được preset {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise PlanningPresetError(f"{path.name}: gốc phải là object")
    if data.get("preset_source") != expect_source:
        raise PlanningPresetError(f"{path.name}: preset_source phải là {expect_source!r}, nhận {data.get('preset_source')!r}")
    if data.get("requires_doctor_confirmation") is not True:
        raise PlanningPresetError(f"{path.name}: phải có requires_doctor_confirmation=true")
    vals = data.get("values")
    if not isinstance(vals, dict) or not vals:
        raise PlanningPresetError(f"{path.name}: thiếu 'values'")
    out: Dict[str, Any] = {}
    for key, rec in vals.items():
        if not isinstance(rec, dict) or "value" not in rec or not rec.get("source"):
            raise PlanningPresetError(f"{path.name}: khóa {key!r} thiếu value/source (mọi giá trị phải kèm nguồn)")
        out[key] = rec["value"]
    meta = {"preset_id": data.get("preset_id"), "preset_source": data["preset_source"],
            "requires_doctor_confirmation": True, "status_label": data.get("status_label"), "file": path.name}
    return out, meta


def load_planning_presets(preset_dir: "Optional[Path | str]" = None) -> PlanningPresets:
    """Nạp ba preset; bất kỳ lỗi nào -> ``PlanningPresetError`` (người gọi quyết định ``UNKNOWN``)."""
    d = Path(preset_dir) if preset_dir is not None else PRESET_DIR
    vns, m1 = _load_one(d / PRESET_VNS, "bsr_observed")
    refine, m2 = _load_one(d / PRESET_REFINE, "ivn_engineering_default")
    demo, m3 = _load_one(d / PRESET_DEMO, "synthetic_demo")
    return PlanningPresets(vns, refine, demo, {"vns": m1, "refine": m2, "demo": m3})


def _need(vals: Dict[str, Any], key: str, name: str) -> Any:
    if key not in vals:
        raise PlanningPresetError(f"preset {name} thiếu khóa {key!r}")
    return vals[key]


def build_bsr_vns_config(presets: PlanningPresets) -> BsrVnsConfig:
    v = presets.vns
    try:
        return BsrVnsConfig(
            rng_seed=_need(presets.refine, "rng_seed", PRESET_REFINE),
            kmax=_need(v, "vns.kmax", PRESET_VNS),
            max_stall_rounds=_need(v, "vns.max_stall_rounds", PRESET_VNS),
            epsilon=_need(v, "vns.epsilon", PRESET_VNS),
            pos_large_mm=_need(v, "vns.pos_large_mm", PRESET_VNS),
            pos_small_mm=_need(v, "vns.pos_small_mm", PRESET_VNS),
            ang_large_deg=_need(v, "vns.ang_large_deg", PRESET_VNS),
            ang_small_deg=_need(v, "vns.ang_small_deg", PRESET_VNS),
            shake_pos_mm=_need(v, "vns.shake_pos_mm", PRESET_VNS),
            shake_ang_deg=_need(v, "vns.shake_ang_deg", PRESET_VNS),
        )
    except RefineError as exc:
        raise PlanningPresetError(f"preset VNS không hợp lệ: {exc}") from exc


def build_ivn_vns_config(presets: PlanningPresets) -> VnsConfig:
    raw = _need(presets.refine, "ivn_k6_vns", PRESET_REFINE)
    try:
        return VnsConfig(**raw)
    except (TypeError, RefineError) as exc:
        raise PlanningPresetError(f"preset ivn_k6_vns không hợp lệ: {exc}") from exc


def build_refine_config(presets: PlanningPresets, pathway: str) -> RefineConfig:
    if pathway not in ("mandible", "maxilla"):
        raise PlanningPresetError(f"pathway {pathway!r} không hợp lệ")
    r = presets.refine
    try:
        step = _need(r, "refine.step", PRESET_REFINE)
        terms = _need(r, f"refine.slack_terms.{pathway}", PRESET_REFINE)
        return RefineConfig(
            slack_terms=tuple(SlackTerm(t["metric"], t["required"]) for t in terms),
            max_abs_offset_mm=tuple(_need(r, "refine.max_abs_offset_mm", PRESET_REFINE)),
            max_tilt_deg=_need(r, "refine.max_tilt_deg", PRESET_REFINE),
            max_evaluations=_need(r, "refine.max_evaluations_per_seed", PRESET_REFINE),
            max_total_evaluations=_need(r, "refine.max_total_evaluations", PRESET_REFINE),
            initial_step_mm=step["initial_step_mm"], initial_step_deg=step["initial_step_deg"],
            min_step_mm=step["min_step_mm"], min_step_deg=step["min_step_deg"],
            forbidden_true_flags=tuple(_need(r, f"refine.forbidden_true_flags.{pathway}", PRESET_REFINE)),
        )
    except (KeyError, TypeError, RefineError) as exc:
        raise PlanningPresetError(f"preset refine không hợp lệ: {exc!r}") from exc


def planned_size_for_fdi(presets: PlanningPresets, fdi: int) -> Optional[Tuple[float, float]]:
    """Kích thước kế hoạch DEMO (D*, L*) của vị trí ``fdi``; ``None`` nếu preset demo không có (-> UNKNOWN)."""
    rec = presets.demo.get(f"planned_size.fdi{int(fdi)}")
    if not isinstance(rec, dict):
        return None
    if "diameter_mm" not in rec or "length_mm" not in rec:
        raise PlanningPresetError(f"preset planned_size.fdi{int(fdi)} thiếu diameter_mm/length_mm")
    return _validate_planned_size_pair((rec["diameter_mm"], rec["length_mm"]))


def pathway_for_fdi(fdi: int) -> str:
    q = int(fdi) // 10
    if q in (1, 2):
        return "maxilla"
    if q in (3, 4):
        return "mandible"
    raise PlanningPresetError(f"FDI {fdi!r} không hợp lệ")


# ---------------------------------------------------------------------------- kết quả


@dataclass(frozen=True)
class DefaultPlanResult:
    """``candidates`` = lưới planner + ứng viên tinh chỉnh (không xếp hạng, không nhãn "tốt nhất")."""

    candidates: Tuple[Candidate, ...]
    grid_candidates: Tuple[Candidate, ...]
    refined: Tuple[Candidate, ...]
    provenance: Dict[str, Any] = field(default_factory=dict)


def _base_provenance(presets: Optional[PlanningPresets]) -> Dict[str, Any]:
    return {
        "module": "ivn.plan_default", "version": PLAN_DEFAULT_VERSION, "label": LABEL,
        "review_status": "draft_ai", "requires_doctor_confirmation": True, "auto_approved": False,
        "safety_gate": "ivn.plan_refine.safety_guard_ok (bắt buộc, không tắt được; gồm metric K10 cặp implant/đường khoan)",
        "presets": None if presets is None else {k: dict(v) for k, v in presets.meta.items()},
    }


# ---------------------------------------------------------------------------- A12


def _eligible_catalog_by_ref(
    planner_input: PlannerInput,
    *,
    apply_subset: bool = True,
) -> Dict[str, Any]:
    """Single source of truth for eligible catalog items via planner's kind & subset filters (P1-08)."""
    grid = planner_input.config.search_grid
    if not apply_subset and grid.catalog_subset_refs is not None:
        grid = dataclasses.replace(grid, catalog_subset_refs=None)
    return {
        it.ref: it
        for it in _extract_catalog_items(planner_input.catalog, grid)
    }


def _validate_planned_size_pair(planned_size: Any) -> Tuple[float, float]:
    """Validate explicit ``planned_size = (D*, L*)`` strictly; reject bool/str/NaN/Inf/<=0 (P2-18)."""
    if (
        isinstance(planned_size, (str, bytes, bytearray))
        or not isinstance(planned_size, (tuple, list))
        or len(planned_size) != 2
    ):
        raise PlanningPresetError(
            f"planned_size phải là cặp (diameter_mm, length_mm) gồm 2 số thực hữu hạn > 0, nhận {planned_size!r}"
        )
    vals: List[float] = []
    for label, raw in (("diameter_mm", planned_size[0]), ("length_mm", planned_size[1])):
        if isinstance(raw, bool) or type(raw).__name__ == "bool_" or not isinstance(raw, numbers.Real):
            raise PlanningPresetError(
                f"planned_size.{label} phải là số thực hữu hạn > 0 (không nhận bool/chuỗi), nhận {raw!r}"
            )
        try:
            fval = float(raw)
        except (OverflowError, TypeError, ValueError) as exc:
            raise PlanningPresetError(
                f"planned_size.{label} vượt phạm vi số thực hữu hạn, nhận {raw!r}"
            ) from exc
        if not math.isfinite(fval) or fval <= 0.0:
            raise PlanningPresetError(
                f"planned_size.{label} phải là số thực hữu hạn > 0, nhận {raw!r}"
            )
        vals.append(fval)
    return vals[0], vals[1]


def _catalog_items(planner_input: PlannerInput) -> List[Any]:
    try:
        eligible = _extract_catalog_items(planner_input.catalog, planner_input.config.search_grid)
    except PlannerError as exc:
        raise CatalogSelectError(str(exc)) from exc
    return [
        SimpleNamespace(
            ref=it.ref,
            diameter_mm=it.diameter_mm,
            length_mm=it.length_mm,
            manufacturer=it.manufacturer,
            model=it.model,
            kind=it.implant_kind,
            component=it.component,
            apex_diameter_mm=it.apex_diameter_mm,
            platform_diameter_mm=it.platform_diameter_mm,
            collar_height_mm=it.collar_height_mm,
        )
        for it in eligible
    ]


def _select_catalog(planner_input: PlannerInput, planned_size: Optional[Tuple[float, float]],
                    presets: Optional[PlanningPresets], method: str,
                    catalog_kwargs: Optional[Dict[str, Any]]) -> Tuple[PlannerInput, Dict[str, Any]]:
    info: Dict[str, Any] = {"method": method, "status": STATUS_OK, "planned_size_mm": None, "selected_ref": None,
                            "ranked": [], "subset_top_n": None, "subset_applied": False}
    validated_size: Optional[Tuple[float, float]] = None
    if planned_size is not None:
        validated_size = _validate_planned_size_pair(planned_size)
    if presets is None:
        info["status"] = STATUS_UNKNOWN_CONFIG
        return planner_input, info
    if validated_size is None:
        info["status"] = STATUS_UNKNOWN_SIZE
        info["reason"] = "không có kích thước kế hoạch (D*, L*): không chọn catalog, lưới planner giữ nguyên"
        return planner_input, info
    d_star, l_star = validated_size
    info["planned_size_mm"] = {"diameter_mm": d_star, "length_mm": l_star}
    try:
        ranked = select_catalog_refs(_catalog_items(planner_input), d_star, l_star, method=method,
                                     **(catalog_kwargs or {}))
    except CatalogSelectError as exc:
        info["status"] = "UNKNOWN_SELECTION_FAILED"
        info["reason"] = str(exc)
        return planner_input, info
    info["selected_ref"] = ranked[0].ref
    info["ranked"] = [{"ref": m.ref, "diameter_mm": m.diameter_mm, "length_mm": m.length_mm,
                       "score": m.score, "within_tolerance": m.within_tolerance} for m in ranked]
    top_n = presets.vns.get("catalog_select.subset_top_n")
    info["subset_top_n"] = top_n
    if top_n is None:
        # Chỉ ivn_maxscore lọc cứng: ref không đạt không còn trong ranked; bsr_euclid trả toàn catalog.
        refs = catalog_subset_refs(ranked)
        if method == CATALOG_METHOD_BSR:
            return planner_input, info
    else:
        refs = catalog_subset_refs(ranked, top_n=top_n)
    grid = dataclasses.replace(planner_input.config.search_grid, catalog_subset_refs=tuple(refs))
    info["subset_applied"] = True
    info["subset_refs"] = list(refs)
    new_cfg = dataclasses.replace(planner_input.config, search_grid=grid)
    return dataclasses.replace(planner_input, config=new_cfg), info


# ---------------------------------------------------------------------------- A06


def _refine(planner_input: PlannerInput, grid: Sequence[Candidate], presets: Optional[PlanningPresets], pathway: str,
            method: str, selected_ref: Optional[str], vns_override: Any,
            refine_config: Optional[RefineConfig]) -> Tuple[List[Candidate], Dict[str, Any]]:
    info: Dict[str, Any] = {"method": method, "status": STATUS_OK, "evaluations": 0, "seconds": 0.0, "n_seeds": 0,
                            "n_refined": 0, "guard_rejected": 0, "seed_pool": None, "reports": []}
    if method not in REFINE_METHODS:
        raise PlanningPresetError(f"refine_method: phải là một trong {REFINE_METHODS}, nhận {method!r}")
    if method == "none":
        info["status"] = STATUS_SKIPPED
        return [], info
    if presets is None:
        info["status"] = STATUS_UNKNOWN_CONFIG
        return [], info
    t0 = time.perf_counter()
    try:
        cfg = refine_config if refine_config is not None else build_refine_config(presets, pathway)
        if method == REFINE_METHOD_BSR:
            vns: Any = vns_override if vns_override is not None else build_bsr_vns_config(presets)
        elif method == REFINE_METHOD_IVN:
            vns = vns_override if vns_override is not None else build_ivn_vns_config(presets)
        else:
            vns = None
        max_seeds = int(_need(presets.refine, "refine.max_seeds", PRESET_REFINE))
    except PlanningPresetError as exc:
        info["status"] = STATUS_UNKNOWN_CONFIG
        info["reason"] = str(exc)
        return [], info

    pool = [c for c in grid if selected_ref is not None and c.plan.catalog_ref == selected_ref]
    seeds = select_seed_candidates(pool, cfg, max_seeds) if pool else []
    info["seed_pool"] = "selected_ref" if seeds else None
    if not seeds:
        seeds = select_seed_candidates(grid, cfg, max_seeds)
        info["seed_pool"] = "all_refs_fallback" if seeds else None
    info["n_seeds"] = len(seeds)
    if not seeds:
        info["status"] = "NO_MEASURABLE_SEED"
        info["seconds"] = round(time.perf_counter() - t0, 3)
        return [], info
    try:
        if method == "k6":
            res = refine_candidates(planner_input, seeds, cfg)
        else:
            res = refine_candidates_vns(planner_input, seeds, cfg, vns, method=method)
    except RefineError as exc:
        info["status"] = "UNKNOWN_REFINE_FAILED"
        info["reason"] = str(exc)
        info["seconds"] = round(time.perf_counter() - t0, 3)
        return [], info

    eligible_by_ref = _eligible_catalog_by_ref(planner_input, apply_subset=True)
    kind_eligible_by_ref = _eligible_catalog_by_ref(planner_input, apply_subset=False)
    explicit_radius_refs = (
        frozenset(vns.radius_candidate_refs)
        if isinstance(vns, BsrVnsConfig) and vns.radius_candidate_refs is not None
        else None
    )
    by_seed = {s.id: s for s in seeds}
    kept: List[Candidate] = []
    id_to_seed = {r.refined_id: r.seed_id for r in res.reports if r.refined_id and r.status == "improved"}
    pose_changes = {}
    for cand in res.refined:
        seed = by_seed.get(id_to_seed.get(cand.id, ""))
        # Recompute geometric improvement, safety, and catalog eligibility (P1-08) even if the
        # optimizer reports success. A voxel score cannot break a tie or replace a metric.
        cand_ref = cand.plan.catalog_ref
        if explicit_radius_refs is not None and cand_ref in explicit_radius_refs:
            eligible_item = kind_eligible_by_ref.get(cand_ref)
        else:
            eligible_item = eligible_by_ref.get(cand_ref) if cand_ref is not None else None
        if (
            seed is None
            or eligible_item is None
            or cand.plan.implant_kind != eligible_item.implant_kind
            or not improves_seed(cand.metrics, seed.metrics, cfg)
        ):
            info["guard_rejected"] += 1
            continue
        kept.append(cand)
        # Unit vectors: the chord length gives the angle even near zero.
        chord = math.dist(seed.plan.axis_lps, cand.plan.axis_lps)
        pose_changes[cand.id] = {
            "platform_shift_mm": math.dist(seed.plan.platform_lps, cand.plan.platform_lps),
            "axis_change_deg": math.degrees(2 * math.asin(min(1.0, chord / 2))),
        }
    info["seconds"] = round(time.perf_counter() - t0, 3)
    info["evaluations"] = int(res.provenance.get("total_evaluations", sum(r.evaluations for r in res.reports)))
    info["n_refined"] = len(kept)
    info["algorithm"] = res.provenance.get("algorithm")
    info["objective"] = res.provenance.get("objective")
    info["slack_terms"] = res.provenance.get("slack_terms")
    info["density_penalty_applied"] = res.provenance.get("density_penalty_applied")
    if "vns" in res.provenance:
        info["vns_params"] = res.provenance["vns"]
        info["vns_method"] = res.provenance.get("vns_method")
        info["bsr_source"] = res.provenance.get("bsr_source")
    info["reports"] = [
        {"seed_id": r.seed_id, "status": r.status, "slack_before": r.slack_before, "slack_after": r.slack_after,
         "evaluations": r.evaluations, "termination": r.termination, "refined_id": r.refined_id,
         "retained": r.refined_id in pose_changes, "pose_change": pose_changes.get(r.refined_id)}
        for r in res.reports
    ]
    return kept, info


# ---------------------------------------------------------------------------- API


def plan_default(
    planner_input: PlannerInput,
    *,
    planned_size: Optional[Tuple[float, float]] = None,
    presets: Optional[PlanningPresets] = None,
    pathway: Optional[str] = None,
    catalog_method: str = CATALOG_METHOD_BSR,
    catalog_kwargs: Optional[Dict[str, Any]] = None,
    refine_method: str = REFINE_METHOD_BSR,
    vns_override: Any = None,
    refine_config: Optional[RefineConfig] = None,
    preset_dir: "Optional[Path | str]" = None,
) -> DefaultPlanResult:
    """Lưới planner + chọn catalog BSR + tinh chỉnh VNS BSR; tham số lấy từ preset có nhãn.

    ``planned_size`` = (D*, L*) mm do người gọi đưa vào (ca thật: bác sĩ; demo: ``planning_demo_synthetic``). Không có ->
    chọn catalog ``UNKNOWN`` (lưới giữ nguyên). Preset thiếu/hỏng -> ``UNKNOWN_CONFIG_MISSING`` ở provenance và chỉ có ứng viên
    lưới. Biến thể cũ để A/B: ``catalog_method="ivn_maxscore"`` (kèm ``catalog_kwargs`` dung sai),
    ``refine_method in ("ivn_k6_vns", "k6", "none")``.
    """
    if not isinstance(planner_input, PlannerInput):
        raise PlanningPresetError("planner_input: phải là PlannerInput")
    t_all = time.perf_counter()
    cfg_error: Optional[str] = None
    if presets is None:
        try:
            presets = load_planning_presets(preset_dir)
        except PlanningPresetError as exc:
            cfg_error = str(exc)
    prov = _base_provenance(presets)
    if cfg_error is not None:
        prov["config_error"] = cfg_error
    path = pathway if pathway is not None else pathway_for_fdi(planner_input.prosthetic.site_fdi)
    prov["pathway"] = path

    pi2, cat_info = _select_catalog(planner_input, planned_size, presets, catalog_method, catalog_kwargs)
    t_grid = time.perf_counter()
    grid = tuple(plan_with_diagnostics(pi2).candidates)
    prov["grid_seconds"] = round(time.perf_counter() - t_grid, 3)
    prov["grid_candidates"] = len(grid)
    refined, ref_info = _refine(pi2, grid, presets, path, refine_method, cat_info.get("selected_ref"),
                                vns_override, refine_config)
    prov["catalog_select"] = cat_info
    prov["refine"] = ref_info
    # Keep the V2-12 provenance key. No R11 sampling, even after refinement:
    # failure of a gain-dependent experiment must not abort the UI path.
    prov["r11_comparison"] = {"ui_method": refine_method, "applied": False, "status": STATUS_SKIPPED}
    prov["total_seconds"] = round(time.perf_counter() - t_all, 3)
    # JSON-an toàn (provenance đi vào bundle/meta.json)
    prov = json.loads(json.dumps(prov, allow_nan=False, default=_json_default))
    return DefaultPlanResult(grid + tuple(refined), grid, tuple(refined), prov)


def _json_default(o: Any) -> Any:
    if isinstance(o, (tuple, set)):
        return list(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"không tuần tự hóa được {type(o).__name__}")


def provenance_summary_vi(prov: Optional[Dict[str, Any]]) -> List[str]:
    """Các dòng tiếng Việt (Bước 7): catalog được chọn + provenance VNS. Thiếu dữ liệu -> UNKNOWN, không đoán."""
    if not prov:
        return ["Chọn catalog / tinh chỉnh VNS: UNKNOWN (bundle không có provenance kế hoạch)"]
    cat = prov.get("catalog_select") or {}
    ref = prov.get("refine") or {}
    size = cat.get("planned_size_mm")
    size_txt = "UNKNOWN" if not size else f"D*{size['diameter_mm']:g} x L*{size['length_mm']:g} mm"
    lines = [
        f"Catalog ({cat.get('method', '?')}): ref chọn = {cat.get('selected_ref') or 'UNKNOWN'} "
        f"[{cat.get('status', 'UNKNOWN')}; kích thước kế hoạch {size_txt}]",
    ]
    if ref.get("status") == STATUS_OK:
        lines.append(
            f"Tinh chỉnh ({ref.get('method')}): {ref.get('evaluations', 0)} lượt đo, {ref.get('seconds', 0.0):.2f} s; "
            f"{ref.get('n_refined', 0)} ứng viên mới / {ref.get('n_seeds', 0)} seed; "
            f"bị cổng an toàn loại thêm {ref.get('guard_rejected', 0)}"
        )
    else:
        lines.append(f"Tinh chỉnh ({ref.get('method', '?')}): {ref.get('status', 'UNKNOWN')}")
    if ref.get("objective") == "maximin_slack" and ref.get("density_penalty_applied") is False:
        lines.append("Độ dư hình học (mm). Không dùng mật độ CBCT để chọn hoặc duyệt vị trí.")
    comparison = prov.get("r11_comparison")
    if comparison and comparison.get("ridge"):  # older bundles with an R11 measurement
        offset = comparison["ridge"]["offset_mm"]
        angle = (comparison["inclination"] or {}).get("angle_deg")
        shift = "chưa đủ hai giao" if offset is None else f"dịch ngoài–trong {offset:+.2f} mm"
        tilt = "chưa rõ góc" if angle is None else f"nghiêng {angle:g}°"
        lines.append(f"R11 ESTIMATED · {shift}, {tilt}. Phụ thuộc gain, chưa áp dụng. Bác sĩ cần kiểm tra.")
    lines.append(f"Nhãn: {prov.get('label', LABEL)}")
    return lines


__all__ = [
    "PLAN_DEFAULT_VERSION", "LABEL", "REFINE_METHODS", "PlanningPresetError", "PlanningPresets", "DefaultPlanResult",
    "load_planning_presets", "build_bsr_vns_config", "build_ivn_vns_config", "build_refine_config",
    "planned_size_for_fdi", "pathway_for_fdi", "plan_default", "provenance_summary_vi",
]
