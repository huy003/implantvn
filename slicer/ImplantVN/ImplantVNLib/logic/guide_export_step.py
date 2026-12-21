"""Step 7 adapter for research guide export, importable outside Slicer."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields as dc_fields, replace
import json
import logging
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ivn import frames, guide_pipeline as gp, insertion, ios_close, ios_crop, mesh_ops, mesh_selfint
from ivn.catalog import HandpiecePreset, review_catalog
from ivn.decision.model import ImplantPlan
from ivn.drill_protocol import DrillSpec, DrillStopSpec, ProtocolKitSpec
from ivn.guide import (
    FixationPinClearanceItem,
    FixationPinClearanceReport,
    FixationPinSpec,
    GuideError,
    SleevePlacement,
    SleeveSpec,
    _CLEARANCE_TOL_MM,
    _seg_seg_dist_endpoints,
    _seg_seg_dist_polyseg,
    _seg_seg_dist_rel,
    _validate_pin_runtime,
    evaluate_fixation_pin_clearances,
    place_sleeve,
)
from ivn.guide_body import DecimateSpec, WindowSpec
from ivn.guide_hug import Hugger, bsr_observed_hug_params
from ivn.guide_pipeline import GuidePipelineError, GuidePipelineResult, run_guide_pipeline
from ivn.guide_window import (GingivalCurve, check_window_clearance, insert_point_on_subdivided_curve,
                              load_guide_preset, suggest_guide_curve, try_close_open_curve)
from ivn.mesh_offset import unsigned_distance_to_mesh, validate_closed_mesh
from ivn.mesh_qc import MeshError

from .mrml_bridge import _parent_world_matrix_ras

_LOGGER = logging.getLogger(__name__)
STEP_INDEX = 7
STATUS_TEXT = "RESEARCH ONLY · ESTIMATED · Bản nháp cần bác sĩ xác nhận"
UNDERCUT_HEATMAP_NAME = "ESTIMATED · Bản đồ màu vùng lẹm 3D · RESEARCH ONLY"
_UNDERCUT_COLOR_NODE_NAME = "IVN_UndercutHeatmapLUT"


@dataclass(frozen=True)
class GuideOptions:
    """Snapshot for one job. Never share the mutable Hugger between jobs."""

    decimate: bool = False
    hugging: bool = False
    gingival_curve: Optional[GingivalCurve] = None
    edited_rim: Optional[np.ndarray] = None
    insertion_direction: Optional[tuple[float, float, float]] = None

    gingiva_amount_mm: float = 0.0
    gingiva_labels: Optional[np.ndarray] = None

    @property
    def active(self) -> bool:
        return (self.decimate or self.hugging or self.gingival_curve is not None
                or self.edited_rim is not None or self.insertion_direction is not None
                or self.gingiva_amount_mm > 0.0)

    def require_supported_gingiva(self) -> None:
        """Keep the selected amount until XF-12 can apply it before the IOS crop."""
        if self.gingiva_amount_mm != 0.0:
            if self.gingiva_labels is None:
                raise GuidePipelineError("UNKNOWN — Thiếu nhãn răng–nướu theo mặt IOS để dựng máng có đệm.")
            raise GuidePipelineError("BLOCKED — Đệm nướu đã chọn chưa được tích hợp vào luồng dựng máng.")

    def postprocess(self, spacing: float, preset: Any, *, direction_applied=False) -> dict:
        self.require_supported_gingiva()
        # The separate inspection-window builder still uses its own automatic
        # crop. Do not silently replace a selected axis in that workflow.
        if self.insertion_direction is not None and not direction_applied:
            raise GuidePipelineError("Chọn hướng lắp tự động trước khi dựng máng có cửa sổ kiểm tra.")
        # V2-08 real-scan probes, not clinical limits. The builder checks
        # actual deviation plus grid error against the current gap again.
        inputs, metadata = {}, {}
        if self.decimate:
            spec = DecimateSpec(keep_fraction=.975, max_error_mm=.0001)
            inputs["decimate"] = spec
            metadata["decimate_parameters"] = asdict(spec)
        if self.hugging:
            if not np.isfinite(spacing) or spacing <= 0:
                raise GuidePipelineError("Bước lưới CAD phải hữu hạn và dương")
            gap = preset.value("guide.offset_mm")
            params = bsr_observed_hug_params(1 / spacing, preset.value("guide.thickness_mm"), gap)
            params = replace(params, reach_mm=gap + .005)
            inputs["hugging"] = Hugger(params, require_converged=False)
            metadata["hugging_parameters"] = dict(asdict(params), require_converged=False)
        if metadata:
            inputs["extra_metadata"] = metadata
        return inputs


def multi_site_from_poses(
    teeth_points_lps: Any,
    params: Any,
    up: Any,
    anchor_points_lps: Sequence[Any],
    *,
    extra_radial_mm: float = 0.0,
    window_points_lps: Sequence[Any] = (),
) -> gp.ArchSite:
    """Build an annulus arch footprint covering one or more implant/window anchors in CBCT_LPS."""
    anchors = [np.asarray(pt, dtype=np.float64).reshape(-1) for pt in anchor_points_lps]
    win_pts = [np.asarray(pt, dtype=np.float64).reshape(-1) for pt in window_points_lps]
    if not anchors or any(a.shape != (3,) or not np.all(np.isfinite(a)) for a in (*anchors, *win_pts)):
        raise GuidePipelineError("anchor_points_lps phải gồm các điểm 3D hữu hạn")
    if len(anchors) == 1 and not win_pts:
        return gp.site_from_pose(teeth_points_lps, params, up, anchors[0])
    P = np.asarray(teeth_points_lps, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 1000 or not np.all(np.isfinite(P)):
        raise GuidePipelineError("Điểm răng cần (N>=1000, 3) hữu hạn")
    band_hw, margin, step_deg = gp._validate_arch_site_geom(params, need_implant_diameter=True)
    up_u = gp._unit_vec3(up, "up")
    e1, e2 = gp._basis(up_u)
    cen3 = P.mean(axis=0)
    all_pts = np.vstack([*anchors, *win_pts])
    rel = all_pts - cen3
    a_vals = rel @ e1
    b_vals = rel @ e2
    radii = np.hypot(a_vals, b_vals)
    r_g = float(np.median(radii[:len(anchors)]))
    if not math.isfinite(r_g) or r_g < 5.0:
        raise GuidePipelineError("Vị trí các trụ quá gần tâm cung hàm: không dựng được footprint theo cung")
    n_imp = len(anchors)
    all_angles = np.degrees(np.arctan2(b_vals, a_vals))
    # Unwrap all angles around the circular mean of the implant anchors.
    ref_rad = math.atan2(float(np.mean(b_vals[:n_imp])), float(np.mean(a_vals[:n_imp])))
    ref_deg = math.degrees(ref_rad)
    rel_angles = ((all_angles - ref_deg + 180.0) % 360.0) - 180.0
    gap_w = float(params.implant_diameter_mm)
    imp_pad_deg = 0.5 * math.degrees(gap_w / r_g) + math.degrees(margin / r_g)
    win_pad_deg = math.degrees(5.0 / r_g)
    lo_bound = float(np.min(rel_angles[:n_imp])) - imp_pad_deg
    hi_bound = float(np.max(rel_angles[:n_imp])) + imp_pad_deg
    if win_pts:
        lo_bound = min(lo_bound, float(np.min(rel_angles[n_imp:])) - win_pad_deg)
        hi_bound = max(hi_bound, float(np.max(rel_angles[n_imp:])) + win_pad_deg)
    th_g = ref_deg + 0.5 * (lo_bound + hi_bound)
    half = 0.5 * (hi_bound - lo_bound)
    rad_spread = float(np.max(np.abs(radii - r_g)))
    eff_band_hw = max(band_hw, rad_spread + max(float(extra_radial_mm), 0.5 * gap_w + 1.5))
    center, poly = gp._build_annulus_footprint(cen3, e1, e2, r_g, th_g, half, eff_band_hw, step_deg)
    return gp.ArchSite(
        center,
        up_u,
        float(th_g),
        float(r_g),
        gap_w,
        poly,
        label="ESTIMATED / RESEARCH ONLY: footprint đa trụ/cửa sổ quanh vị trí bác sĩ đặt, cần bác sĩ xác nhận",
    )


def _radial_near_anchor(
    vertices: np.ndarray, anchor_lps: np.ndarray, normal_lps: np.ndarray, radius_mm: float
) -> np.ndarray:
    dv = vertices - anchor_lps
    dv_perp = dv - np.outer(dv @ normal_lps, normal_lps)
    return vertices[np.linalg.norm(dv_perp, axis=1) <= radius_mm]


def _adjust_multi_site_levels(
    site: Any,
    vertices: np.ndarray,
    surfaces: Sequence[np.ndarray],
    shell: float,
    prm: Any,
    cap_h: Optional[float],
    pts: np.ndarray,
    ext: float,
    levels: Dict[str, Any],
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Keep multi-site footprint apical_end_h below every implant anchor's local occlusal peak."""
    if len(surfaces) <= 1 or cap_h is None:
        return pts, ext, levels
    anchor_occ_heights: list[float] = []
    for anchor in surfaces:
        near = _radial_near_anchor(vertices, anchor, site.up_lps, prm.occlusal_radius_mm)
        if len(near):
            anchor_occ_heights.append(float(site.height_of(near).max()))
    if not anchor_occ_heights:
        return pts, ext, levels
    min_anchor_occ_h = min(anchor_occ_heights)
    if float(levels["apical_end_h"]) > min_anchor_occ_h - 0.25 * shell:
        h_apical = max(float(cap_h) - 0.2 * shell, min_anchor_occ_h - 0.5 * shell)
        h_mouth = max(float(levels["mouth_end_h"]), h_apical + 2.0 * shell)
        mid = 0.5 * (h_mouth + h_apical)
        ext = max(0.5 * (h_mouth - h_apical), float(shell))
        base_h = site.height_of(site.footprint_points_lps)
        pts = site.footprint_points_lps + (mid - base_h)[:, None] * site.up_lps
        levels = {
            **levels,
            "mouth_end_h": h_mouth,
            "apical_end_h": h_apical,
            "w_half_height_mm": float(ext),
        }
    return pts, float(ext), levels


def _multi_site_lateral_buffer_mm(cp: ios_crop.CropPreset, shell: float) -> Optional[float]:
    """Bound multi-site lateral crop margin to >2x guide_body's SDF box pad.

    guide_body.build_guide_body expands the footprint by offset + thickness + 3 * spacing
    (~4.5 mm at 0.38 mm preview). Because multi_site_from_poses already spans all implant
    anchors plus extra_radial_mm, applying the full single-site 15 mm buffer includes distant
    arch regions that inflate strict self-intersection checks and can graze unrelated rims.
    """
    if cp.lateral_buffer_mm is None:
        return None
    return min(float(cp.lateral_buffer_mm), max(2.0 * float(shell) + 3.0, 10.0))


def _close_multi_site_research_scan(
    site_factory: Any,
    up_lps: Any,
    vertices: np.ndarray,
    faces: np.ndarray,
    shell: float,
    prm: Any,
    surfaces: Sequence[np.ndarray],
) -> gp.ResearchClosure:
    """Multi-site strict_cut closure enforcing apical_margin_mm clearance at every implant anchor."""
    cp_params = ios_close.load_preset(ios_close.default_preset_path())
    cp = ios_crop.load_crop_preset()
    plan = list(ios_crop.crop_plan(up_lps, cp, vertices, faces))
    lat_buf = _multi_site_lateral_buffer_mm(cp, shell)

    sites: dict[Tuple[float, ...], Any] = {}
    cands: list[Tuple[str, Tuple[Any, Any]]] = []
    for label, nrm, depth in plan:
        nrm_arr = np.asarray(nrm, dtype=np.float64)
        skey = tuple(np.round(nrm_arr, 9))
        if skey not in sites:
            sites[skey] = site_factory(nrm_arr)
        st = sites[skey]
        pts = np.vstack([st.footprint_points_lps, st.center_lps[None, :]])
        base_roi = ios_crop.derive_crop_roi(-nrm_arr, pts, None, preset=cp)
        roi = replace(base_roi, depth_mm=depth, lateral_buffer_mm=lat_buf)
        cands.append((label, (roi, st)))

    def close_candidate(it: Tuple[Any, Any]):
        roi_, st_ = it
        n_, level_ = ios_close._roi_cut_level(vertices, faces, roi_)
        check_points = (st_.center_lps, *surfaces)
        for anchor in check_points:
            near = _radial_near_anchor(vertices, anchor, n_, prm.occlusal_radius_mm)
            surf = float((near @ n_).max()) if len(near) else -np.inf
            clear = surf - level_
            if not clear >= prm.apical_margin_mm:
                raise ios_close.IOSCloseError(
                    f"nắp crop chỉ thấp hơn mô quanh khe {max(clear, 0.0):.1f} mm < {prm.apical_margin_mm:.1f} mm"
                )
        return gp._close_scan(vertices, faces, cp_params, roi_, strict_cut=True)

    try:
        v, f, rep, (roi, st), attempts = ios_crop.close_with_crop_search(cands, close_candidate)
    except ios_close.IOSCloseError as exc:
        raise GuidePipelineError(f"Đóng lưới IOS có crop — {exc}") from exc
    cap_h = gp.crop_cap_height(st, roi, vertices, faces, v)
    pts, ext, levels = gp.footprint_with_levels(st, vertices, shell, prm, crop_cap_h=cap_h)
    pts, ext, levels = _adjust_multi_site_levels(st, vertices, surfaces, shell, prm, cap_h, pts, ext, levels)
    prov = {
        **ios_crop.crop_provenance(roi, cp, "research_site_crop"),
        "attempts": attempts,
        "cap_h_mm": cap_h,
        "plane_normal_source": attempts[-1]["candidate"].split("@")[0],
    }
    return gp.ResearchClosure(v, f, {**rep, "crop": prov}, roi, st, cap_h, pts, ext, levels, attempts)


def prepare_poses(
    mesh,
    plans: Sequence[ImplantPlan],
    teeth,
    jaw,
    preset,
    *,
    preview=False,
    direction=None,
    reference_up_lps=None,
    extra_anchor_points_lps: Sequence[Any] = (),
    site_params: Any = None,
):
    """Prepare closed IOS ROI and footprint for one or more implant poses (plus optional window anchors)."""
    plan_list = tuple(plans)
    if not plan_list:
        raise GuidePipelineError("Cần ít nhất một vị trí implant để dựng máng")
    if any(getattr(p, "catalog_ref", None) is not None for p in plan_list):
        raise GuidePipelineError("Cần đối chiếu catalog, sleeve và kit đã lưu.")
    ref_up = (
        reference_up_lps
        if reference_up_lps is not None
        else {"lower": (0.0, 0.0, 1.0), "upper": (0.0, 0.0, -1.0)}.get(jaw)
    )
    check = gp.check_jaw_orientation(
        jaw, [p.axis_lps for p in plan_list], teeth_points_lps=teeth, reference_up_lps=ref_up
    )
    if check.status != "CONSISTENT" or check.occlusal_up_lps is None:
        raise GuidePipelineError(check.warning or "UNKNOWN — Thiếu hướng hàm")
    up = check.occlusal_up_lps
    if direction is not None:
        for p in plan_list:
            direction = checked_direction(direction, jaw, p.axis_lps)
        if not np.dot(direction, up) < 0:
            raise GuidePipelineError("Hướng lắp phải đi từ mặt nhai vào mô.")
        up = -np.asarray(direction)
    vertices, faces = ios_close._check_input(*mesh)
    prm = site_params if site_params is not None else gp.default_arch_site_params()
    surfaces = [gp.axis_point_at_surface(p.platform_lps, p.axis_lps, vertices, prm) for p in plan_list]
    win_pts = [np.asarray(pt, dtype=np.float64) for pt in extra_anchor_points_lps]
    offset = gp.PREVIEW_SPACING_MM if preview else preset.value("guide.offset_mm")
    shell = preset.value("guide.thickness_mm") + offset
    extra_radial_mm = 0.0
    if len(surfaces) > 1 or win_pts:
        extra_radial_mm = 0.5 * prm.implant_diameter_mm + 2.0

    def _site(normal):
        return multi_site_from_poses(
            teeth, prm, normal, surfaces, extra_radial_mm=extra_radial_mm, window_points_lps=win_pts,
        )

    if direction is not None:
        if len(surfaces) > 1:
            return _close_fixed_direction(vertices, faces, _site(up), shell, prm, surfaces=surfaces)
        return _close_fixed_direction(vertices, faces, _site(up), shell, prm)
    if len(surfaces) > 1:
        return _close_multi_site_research_scan(_site, up, vertices, faces, shell, prm, surfaces)
    return gp.close_research_scan(_site, up, vertices, faces, shell, prm)


def prepare_pose(mesh, plan, teeth, jaw, preset, *, preview=False, direction=None, reference_up_lps=None):
    """Use the same jaw, axis and strict ROI checks as run_guide_from_pose."""
    return prepare_poses(
        mesh, (plan,), teeth, jaw, preset,
        preview=preview, direction=direction, reference_up_lps=reference_up_lps,
    )


def _close_fixed_direction(vertices, faces, site, shell, prm, surfaces=()):
    """Same strict cut as close_research_scan, sweeping depth only.

    Supplying the mesh to crop_candidates would allow a second, unrelated
    rim normal. The cap must stay perpendicular to the selected direction.
    """
    preset = ios_crop.load_crop_preset()
    params = ios_close.load_preset(ios_close.default_preset_path())
    points = np.vstack((site.footprint_points_lps, site.center_lps))
    candidates = ios_crop.crop_candidates(site.up_lps, points, preset)
    if len(surfaces) > 1:
        lat_buf = _multi_site_lateral_buffer_mm(preset, shell)
        candidates = [(lbl, replace(roi, lateral_buffer_mm=lat_buf)) for lbl, roi in candidates]
    check_anchors = (site.center_lps, *tuple(surfaces)) if len(surfaces) > 1 else (site.center_lps,)

    def close(roi):
        normal, level = ios_close._roi_cut_level(vertices, faces, roi)
        for anchor in check_anchors:
            near = _radial_near_anchor(vertices, anchor, normal, prm.occlusal_radius_mm)
            clearance = float((near @ normal).max()) - level if len(near) else None
            if clearance is None or not np.isfinite(clearance) or clearance < prm.apical_margin_mm:
                raise ios_close.IOSCloseError("Mặt cắt quá sát vùng đặt implant.")
        return gp._close_scan(vertices, faces, params, roi, strict_cut=True)

    try:
        v, f, report, roi, attempts = ios_crop.close_with_crop_search(candidates, close)
    except ios_close.IOSCloseError as exc:
        raise GuidePipelineError(f"Không đóng được IOS theo hướng đã chọn. {exc}") from exc
    cap = gp.crop_cap_height(site, roi, vertices, faces, v)
    rim, extent, levels = gp.footprint_with_levels(site, vertices, shell, prm, crop_cap_h=cap)
    rim, extent, levels = _adjust_multi_site_levels(site, vertices, surfaces, shell, prm, cap, rim, extent, levels)
    crop = dict(ios_crop.crop_provenance(roi, preset, "research_site_crop"), attempts=attempts,
                cap_h_mm=cap, plane_normal_source="selected_direction")
    return gp.ResearchClosure(v, f, dict(report, crop=crop), roi, site, cap, rim, extent, levels, attempts)


def _require_intact_roi(report):
    # The open scan base is cut and capped by close_research_scan. A patched
    # hole in the remaining IOS cannot serve as evidence for a gingival rim.
    if report.get("n_boundary_loops") != 0 or not report.get("is_closed"):
        raise GuidePipelineError("IOS có lỗ trong vùng dựng máng. Kiểm tra lại bản quét.")


def checked_direction(vector, jaw, implant_axis):
    """CBCT_LPS, mouth to tissue. Never flip or substitute an invalid input."""
    sign = insertion.insertion_direction_sign_check(vector, jaw)
    if sign.status != "PASS":
        raise GuidePipelineError(sign.reason)
    direction = insertion._unit(vector, "Hướng lắp")
    if not direction @ np.asarray(implant_axis) > 0:
        raise GuidePipelineError("Hướng lắp ngược hoặc vuông góc với trục implant.")
    return tuple(float(c) for c in direction)


def _pose_footprint(closed, options):
    if options.gingival_curve is not None:
        _require_intact_roi(closed.report)
    rim = options.edited_rim
    if rim is None and options.gingival_curve is None:
        rim = closed.footprint_points_lps
    return -closed.site.up_lps, rim


@dataclass(frozen=True)
class SleeveOffsetDiagnostic:
    """Step 7 diagnostic-only sleeve offset & model clearance check in CBCT_LPS (mm).

    Purely informational: never bypasses or replaces the CAD/export safety gates.
    """

    sleeve_offset_mm: Optional[float]
    sleeve_height_mm: Optional[float]
    sleeve_outer_diameter_mm: Optional[float]
    sleeve_inner_diameter_mm: Optional[float]
    tissue_thickness_along_axis_mm: Optional[float]
    sleeve_clearance_mm: Optional[float]
    min_signed_mm: Optional[float]
    lower_bound_mm: Optional[float]
    clearance_status: str
    reason: str
    source: str
    requires_doctor_confirmation: bool = True


def _oral_ray_submersion_veto(
    placement: Any,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> Optional[gp.SleeveModelCheck]:
    """Veto any sleeve whose oral-side (`-axis`) cylinder intersects IOS triangles.

    Uses exact continuous triangle-to-slab distance (`min_rho_clipped`, zero sampling gaps)
    along `up = -axis` from each sleeve piece bottom up to the mesh oral bound. Call only
    after `_surface_gap` has excluded direct surface contact/intersection (`status == 'CLEAR'`).
    """
    o = np.asarray(placement.bottom_center_lps, dtype=np.float64)
    up = -np.asarray(placement.axis_lps, dtype=np.float64)
    up_norm = float(np.linalg.norm(up))
    if not math.isfinite(up_norm) or up_norm <= 0.0:
        raise GuideError("Trục ống dẫn suy biến")
    up = up / up_norm
    s = placement.sleeve
    scale = max(1.0, float(np.max(np.linalg.norm(vertices - o, axis=1))), float(s.total_height_mm))
    eps = 1e-12 * scale + 32.0 * float(np.spacing(max(1.0, float(np.abs(vertices).max()))))
    if not math.isfinite(eps):
        raise GuideError("Tọa độ vượt miền đo")
    t_vals = (vertices - o) @ up
    t_max = float(t_vals.max())
    pieces = [(0.0, float(s.height_mm), float(s.outer_diameter_mm) / 2.0)]
    if s.lip is not None:
        pieces.append((float(s.height_mm), float(s.total_height_mm), float(s.lip.diameter_mm) / 2.0))
    for start, end, radius in pieces:
        if t_max < start - eps:
            continue
        t_hi = max(t_max, end) + 1.0
        rho = gp.min_rho_clipped(vertices, faces, o, up, start - eps, t_hi)
        if math.isnan(rho) or rho < 0.0:
            raise GuideError("Không đo được tia phía miệng tới lưới IOS")
        if rho <= radius + eps:
            center = ((o + np.asarray(placement.top_center_lps, dtype=np.float64)) / 2.0)[None]
            depth = float(gp.min_unsigned_distance_to_mesh(vertices, faces, center))
            if not math.isfinite(depth) or depth <= 0.0:
                raise GuideError("Không đo được độ sâu ống dẫn dưới bề mặt IOS")
            return gp.SleeveModelCheck(
                "COLLISION",
                -depth,
                None,
                "Ống dẫn chìm dưới bề mặt IOS (tia phía miệng cắt mô hình)",
            )
    return None


def inspect_pose_sleeve_offset(
    mesh: Any,
    plan: Any,
    *,
    offset_override_mm: Optional[float] = None,
    closed_mesh: Optional[tuple] = None,
    preset_path: Any = None,
    strict: bool = False,
) -> SleeveOffsetDiagnostic:
    """Inspect ``sleeve.offset_mm`` and geometric ``sleeve_clearance_mm`` against the registered IOS.

    Fail-closed on unmeasurable geometry or unclosed open IOS (`ivn/guide_pipeline.py:302` invariant —
    open IOS can only veto `COLLISION`/`CONTACT`, never certify `CLEAR`): returns
    ``clearance_status="UNKNOWN"`` and ``sleeve_clearance_mm=None`` (never ``0.0`` or ``"CLEAR"``).
    When ``strict=True``, raises :class:`GuidePipelineError` on invalid inputs.
    """
    try:
        if not isinstance(plan, ImplantPlan):
            raise GuidePipelineError("Cần ImplantPlan để kiểm tra sleeve offset")
        vertices, faces = ios_close._check_input(*mesh)
        prm = gp.default_arch_site_params()
        _, _, tissue = gp._pose_tissue_along(plan.platform_lps, plan.axis_lps, vertices, prm)
        sleeve_in = gp.sleeve_input_for_pose(
            plan.platform_lps, plan.axis_lps, plan.diameter_mm, plan.length_mm, vertices, prm, preset_path,
        )
        sleeve = sleeve_in.sleeve
        source = "auto_pose_bsr_observed"
        if offset_override_mm is not None:
            sleeve = SleeveSpec(
                sleeve.inner_diameter_mm,
                sleeve.outer_diameter_mm,
                sleeve.height_mm,
                offset_override_mm,
                sleeve.lip,
            )
            source = "manual_offset_override"
        placement = place_sleeve(plan, sleeve)
        if closed_mesh is not None:
            if not isinstance(closed_mesh, (tuple, list)) or len(closed_mesh) != 2:
                raise GuidePipelineError("closed_mesh phải là bộ (vertices_lps, faces)")
            cv, cf, _ = validate_closed_mesh(closed_mesh[0], closed_mesh[1])
            mc = gp.check_sleeve_model(placement, cv, cf, original_scan=(vertices, faces))
            has_closed_solid = True
        else:
            try:
                validate_closed_mesh(vertices, faces)
            except MeshError:
                mc = gp._surface_gap(placement, vertices, faces)
                has_closed_solid = False
            else:
                mc = gp.check_sleeve_model(placement, vertices, faces)
                has_closed_solid = True
        if mc.status == "CLEAR":
            veto = _oral_ray_submersion_veto(placement, vertices, faces)
            if veto is not None:
                mc = veto
            elif not has_closed_solid:
                if float(sleeve.offset_mm) < float(tissue):
                    reason = (
                        f"Đáy ống dẫn (offset {float(sleeve.offset_mm):.2f} mm) thấp hơn đỉnh mô IOS dọc trục "
                        f"({float(tissue):.2f} mm) trên lưới IOS hở chưa đóng kín"
                    )
                else:
                    reason = (
                        "Lưới IOS hở chưa đóng kín thành khối đặc "
                        "(chỉ có quyền phủ quyết va chạm, chưa đủ cơ sở xác nhận khe hở an toàn)"
                    )
                mc = gp.SleeveModelCheck("UNKNOWN", None, None, reason)
        if mc.status == "CLEAR":
            clearance_mm = mc.lower_bound_mm
        elif mc.status in ("CONTACT", "COLLISION"):
            clearance_mm = mc.min_signed_mm
        else:
            clearance_mm = None
        return SleeveOffsetDiagnostic(
            sleeve_offset_mm=float(sleeve.offset_mm),
            sleeve_height_mm=float(sleeve.height_mm),
            sleeve_outer_diameter_mm=float(sleeve.outer_diameter_mm),
            sleeve_inner_diameter_mm=float(sleeve.inner_diameter_mm),
            tissue_thickness_along_axis_mm=float(tissue),
            sleeve_clearance_mm=None if clearance_mm is None else float(clearance_mm),
            min_signed_mm=None if mc.min_signed_mm is None else float(mc.min_signed_mm),
            lower_bound_mm=None if mc.lower_bound_mm is None else float(mc.lower_bound_mm),
            clearance_status=str(mc.status),
            reason=str(mc.reason),
            source=source,
            requires_doctor_confirmation=True,
        )
    except (GuideError, MeshError, frames.FrameError, ValueError, TypeError) as exc:
        if strict:
            raise GuidePipelineError(str(exc)) from exc
        return SleeveOffsetDiagnostic(
            None, None, None, None, None, None, None, None,
            "UNKNOWN", str(exc), "unknown", True,
        )


def format_sleeve_diagnostic(diag: Optional[SleeveOffsetDiagnostic]) -> str:
    """Human-readable Vietnamese diagnostic line for Step 7 UI (always tagged ESTIMATED/WARNING/UNKNOWN)."""
    if diag is None or diag.sleeve_offset_mm is None:
        reason = "Chưa có dữ liệu" if diag is None else diag.reason
        return f"UNKNOWN · Chưa xác định khe hở ống dẫn: {reason}"
    src_note = "nhập tay" if diag.source == "manual_offset_override" else "tự động theo chuẩn"
    tissue_txt = (
        ""
        if diag.tissue_thickness_along_axis_mm is None
        else f", mô dọc trục {diag.tissue_thickness_along_axis_mm:.2f} mm"
    )
    if diag.clearance_status == "UNKNOWN" or (diag.clearance_status == "CLEAR" and diag.sleeve_clearance_mm is None):
        return (
            f"UNKNOWN · Sleeve offset {diag.sleeve_offset_mm:.2f} mm ({src_note}{tissue_txt}) · "
            f"Chưa xác định khe hở ống dẫn: {diag.reason} · Cần bác sĩ kiểm tra."
        )
    if diag.clearance_status == "CLEAR" and diag.sleeve_clearance_mm is not None:
        return (
            f"ESTIMATED · Sleeve offset {diag.sleeve_offset_mm:.2f} mm ({src_note}{tissue_txt}, "
            f"cao {diag.sleeve_height_mm:.2f} mm, Øngoài {diag.sleeve_outer_diameter_mm:.2f} mm) · "
            f"Khe hở ống dẫn (sleeve_clearance_mm) >= {diag.sleeve_clearance_mm:.3f} mm (CLEAR) · "
            "Cần bác sĩ xác nhận."
        )
    val_txt = "" if diag.sleeve_clearance_mm is None else f" ({diag.sleeve_clearance_mm:+.3f} mm)"
    return (
        f"WARNING · Sleeve offset {diag.sleeve_offset_mm:.2f} mm ({src_note}{tissue_txt}) · "
        f"Khe hở ống dẫn {diag.clearance_status}{val_txt}: {diag.reason} · Cần bác sĩ kiểm tra."
    )


def _strict_heatmap_faces(faces: Any, n_vertices: int) -> np.ndarray:
    """Strictly validate integer triangle indices `(M >= 1, 3)` without coercing `bool`/`float`."""
    if faces is None or isinstance(faces, (bool, np.bool_, str, bytes, dict)):
        raise GuidePipelineError("Mặt lưới bản đồ vùng lẹm phải là mảng nguyên (M>=1, 3)")
    if not isinstance(faces, np.ndarray):
        try:
            f_obj = np.asarray(faces, dtype=object)
        except (TypeError, ValueError) as exc:
            raise GuidePipelineError("Mặt lưới bản đồ vùng lẹm phải là mảng nguyên (M>=1, 3)") from exc
        if f_obj.ndim != 2 or f_obj.shape[1] != 3 or len(f_obj) < 1:
            raise GuidePipelineError("Mặt lưới bản đồ vùng lẹm phải là mảng nguyên (M>=1, 3)")
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in f_obj.flat):
            raise GuidePipelineError("Mặt lưới bản đồ vùng lẹm không chấp nhận phần tử bool/float")
    try:
        f_arr = np.asarray(faces)
    except (TypeError, ValueError) as exc:
        raise GuidePipelineError("Mặt lưới bản đồ vùng lẹm phải là mảng nguyên (M>=1, 3)") from exc
    if (
        f_arr.dtype == object
        or f_arr.dtype.kind not in "iu"
        or f_arr.ndim != 2
        or f_arr.shape[1] != 3
        or len(f_arr) < 1
    ):
        raise GuidePipelineError("Mặt lưới bản đồ vùng lẹm phải là mảng nguyên (M>=1, 3)")
    if f_arr.dtype == np.uint64 and np.any(f_arr > np.iinfo(np.int64).max):
        raise GuidePipelineError("Chỉ số mặt lưới bản đồ vùng lẹm vượt giới hạn int64")
    tris = np.ascontiguousarray(f_arr, dtype=np.int64)
    if int(tris.min()) < 0 or int(tris.max()) >= n_vertices:
        raise GuidePipelineError("Mặt lưới bản đồ vùng lẹm không hợp lệ")
    return tris


def build_undercut_heatmap_polydata_ras(
    vertices_lps: Any,
    faces: Any,
    undercut_scalars: insertion.UndercutMap,
    *,
    scalar_mode: str = "undercut_angle_deg",
) -> tuple[Any, Any, tuple[float, float], str]:
    """Build a RAS ``vtkPolyData`` + ``vtkLookupTable`` carrying per-vertex & per-face undercut scalars.

    Uses only ``vtkmodules`` and ``ivn.frames.lps_to_ras_points`` (importable in headless ``PythonSlicer``
    without opening Slicer GUI).
    """
    if not isinstance(scalar_mode, str) or scalar_mode not in ("undercut_angle_deg", "depth_mm"):
        raise GuidePipelineError("scalar_mode phải là 'undercut_angle_deg' hoặc 'depth_mm'")
    if not isinstance(undercut_scalars, insertion.UndercutMap):
        raise GuidePipelineError("Cần insertion.UndercutMap để dựng bản đồ màu vùng lẹm")
    verts = gp._strict_points_3d(vertices_lps, min_points=3, name="Đỉnh lưới bản đồ vùng lẹm")
    tris = _strict_heatmap_faces(faces, len(verts))
    is_u = np.asarray(undercut_scalars.is_undercut)
    if is_u.dtype.kind != "b" or is_u.shape != (len(verts),):
        raise GuidePipelineError("Kích thước mảng vô hướng undercut không khớp số đỉnh lưới")
    if scalar_mode == "depth_mm" and undercut_scalars.depth_mm is None:
        raise GuidePipelineError("UndercutMap thiếu mảng depth_mm cho scalar_mode='depth_mm'")
    if undercut_scalars.depth_mm is not None:
        dep_chk = np.asarray(undercut_scalars.depth_mm)
        if dep_chk.dtype == object or dep_chk.dtype.kind not in "fiu" or dep_chk.shape != (len(verts),):
            raise GuidePipelineError("Mảng depth_mm của bản đồ vùng lẹm không hợp lệ")
        if np.any(np.isinf(dep_chk)):
            raise GuidePipelineError("Mảng depth_mm chứa giá trị vô cực không hợp lệ")
    if undercut_scalars.undercut_angle_deg is not None:
        ang_chk = np.asarray(undercut_scalars.undercut_angle_deg)
        if ang_chk.dtype == object or ang_chk.dtype.kind not in "fiu" or ang_chk.shape != (len(verts),):
            raise GuidePipelineError("Mảng undercut_angle_deg của bản đồ vùng lẹm không hợp lệ")
        if np.any(np.isinf(ang_chk)):
            raise GuidePipelineError("Mảng undercut_angle_deg chứa giá trị vô cực không hợp lệ")
    if undercut_scalars.above_limit is not None:
        lim_chk = np.asarray(undercut_scalars.above_limit)
        if lim_chk.dtype.kind != "b" or lim_chk.shape != (len(verts),):
            raise GuidePipelineError("Mảng above_limit của bản đồ vùng lẹm không hợp lệ")
    if undercut_scalars.face_undercut_angle_deg is not None:
        fang_chk = np.asarray(undercut_scalars.face_undercut_angle_deg)
        if fang_chk.dtype == object or fang_chk.dtype.kind not in "fiu" or fang_chk.shape != (len(tris),):
            raise GuidePipelineError("Mảng face_undercut_angle_deg của bản đồ vùng lẹm không hợp lệ")
        if np.any(np.isinf(fang_chk)):
            raise GuidePipelineError("Mảng face_undercut_angle_deg chứa giá trị vô cực không hợp lệ")
    if undercut_scalars.depth_limit_mm is not None:
        dlim = undercut_scalars.depth_limit_mm
        if (
            isinstance(dlim, (bool, np.bool_))
            or not isinstance(dlim, (int, float, np.integer, np.floating))
            or not math.isfinite(float(dlim))
            or float(dlim) < 0.0
        ):
            raise GuidePipelineError("depth_limit_mm của bản đồ vùng lẹm phải là số không âm hữu hạn")

    from vtkmodules.util import numpy_support as ns
    from vtkmodules.vtkCommonCore import vtkLookupTable, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

    verts_ras = np.ascontiguousarray(frames.lps_to_ras_points(verts), dtype=np.float64)
    poly = vtkPolyData()
    pts = vtkPoints()
    pts.SetData(ns.numpy_to_vtk(verts_ras, deep=True))
    poly.SetPoints(pts)
    conn = np.hstack([np.full((len(tris), 1), 3, dtype=np.int64), tris]).ravel()
    ca = vtkCellArray()
    ca.ImportLegacyFormat(ns.numpy_to_vtkIdTypeArray(conn, deep=True))
    poly.SetPolys(ca)

    pd = poly.GetPointData()
    ang = undercut_scalars.undercut_angle_deg
    if ang is None:
        ang = np.where(undercut_scalars.is_undercut, 45.0, 0.0)
    ang_disp = np.where(np.isfinite(ang), ang, 90.0).astype(np.float32)
    arr_ang = ns.numpy_to_vtk(ang_disp, deep=True)
    arr_ang.SetName("undercut_angle_deg")
    pd.AddArray(arr_ang)

    vmax_depth = max(0.5, float(undercut_scalars.depth_limit_mm or 0.2) * 2.5)
    if undercut_scalars.depth_mm is not None:
        dep = np.asarray(undercut_scalars.depth_mm, dtype=np.float64)
        finite_pos = dep[np.isfinite(dep) & (dep > 0.0)]
        if finite_pos.size:
            vmax_depth = max(vmax_depth, float(finite_pos.max()))
        dep_disp = np.where(
            ~undercut_scalars.is_undercut,
            0.0,
            np.where(np.isfinite(dep), dep, vmax_depth),
        ).astype(np.float32)
        arr_dep = ns.numpy_to_vtk(dep_disp, deep=True)
        arr_dep.SetName("undercut_depth_mm")
        pd.AddArray(arr_dep)

    arr_u = ns.numpy_to_vtk(np.asarray(undercut_scalars.is_undercut, dtype=np.uint8), deep=True)
    arr_u.SetName("is_undercut")
    pd.AddArray(arr_u)

    if undercut_scalars.above_limit is not None:
        arr_lim = ns.numpy_to_vtk(np.asarray(undercut_scalars.above_limit, dtype=np.uint8), deep=True)
        arr_lim.SetName("undercut_above_limit")
        pd.AddArray(arr_lim)

    if undercut_scalars.face_undercut_angle_deg is not None and len(undercut_scalars.face_undercut_angle_deg) == len(tris):
        f_ang = np.where(
            np.isfinite(undercut_scalars.face_undercut_angle_deg),
            undercut_scalars.face_undercut_angle_deg,
            90.0,
        ).astype(np.float32)
        arr_fang = ns.numpy_to_vtk(f_ang, deep=True)
        arr_fang.SetName("face_undercut_angle_deg")
        poly.GetCellData().AddArray(arr_fang)

    if scalar_mode == "depth_mm":
        if undercut_scalars.depth_mm is None:
            raise GuidePipelineError("UndercutMap thiếu mảng depth_mm cho scalar_mode='depth_mm'")
        active_name = "undercut_depth_mm"
        vmax = float(vmax_depth)
    else:
        active_name = "undercut_angle_deg"
        finite_ang = ang_disp[ang_disp > 0.0]
        vmax = max(30.0, float(finite_ang.max())) if finite_ang.size else 45.0
    pd.SetActiveScalars(active_name)

    lut = vtkLookupTable()
    lut.SetNumberOfTableValues(256)
    lut.SetRange(0.0, vmax)
    lut.Build()
    lut.SetTableValue(0, 0.30, 0.78, 0.48, 1.0)  # 0 deg / 0 mm: vùng thoát khuôn an toàn (xanh dịu)
    for idx in range(1, 256):
        t = idx / 255.0
        if t < 0.5:
            s = t / 0.5
            r = 0.30 + s * (0.98 - 0.30)
            g = 0.78 + s * (0.76 - 0.78)
            b = 0.48 + s * (0.14 - 0.48)
        else:
            s = (t - 0.5) / 0.5
            r = 0.98 + s * (0.88 - 0.98)
            g = 0.76 + s * (0.14 - 0.76)
            b = 0.14 + s * (0.14 - 0.14)
        lut.SetTableValue(idx, r, g, b, 1.0)
    return poly, lut, (0.0, vmax), active_name


_UNDERCUT_HEATMAP_LIFT_MM = 0.06


def _offset_vertices_along_outward_normals(
    vertices_lps: np.ndarray,
    faces: np.ndarray,
    offset_mm: float = _UNDERCUT_HEATMAP_LIFT_MM,
) -> np.ndarray:
    """Displace closed-mesh overlay vertices slightly outward to eliminate 3D coplanar Z-fighting."""
    verts = np.asarray(vertices_lps, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0:
        return verts
    if not math.isfinite(offset_mm) or offset_mm <= 0.0:
        return verts
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    # Orient outward for consistently wound closed meshes using signed volume sign.
    vol6 = float(np.sum(np.einsum("ij,ij->i", v0, fn)))
    if math.isfinite(vol6) and vol6 < 0.0:
        fn = -fn
    vnorm = np.zeros_like(verts)
    np.add.at(vnorm, tris[:, 0], fn)
    np.add.at(vnorm, tris[:, 1], fn)
    np.add.at(vnorm, tris[:, 2], fn)
    lens = np.linalg.norm(vnorm, axis=1)
    good = np.isfinite(lens) & (lens > 1e-12)
    out = verts.copy()
    out[good] += (vnorm[good] / lens[good, None]) * float(offset_mm)
    return out


def _apply_per_mapper_polygon_offset(
    disp: Any,
    *,
    factor: float = -1.0,
    units: float = -1.0,
) -> int:
    """Apply VTK 9.2 relative per-mapper polygon offset without mutating global static vtkMapper state."""
    if disp is None:
        return 0
    mappers: list[Any] = []
    seen_ids: set[int] = set()
    get_mapper = getattr(disp, "GetMapper", None)
    if callable(get_mapper):
        try:
            m = get_mapper()
            if m is not None and id(m) not in seen_ids:
                seen_ids.add(id(m))
                mappers.append(m)
        except Exception as exc:  # noqa: BLE001 - optional stub/VTK bridge
            _LOGGER.debug("publish_undercut_heatmap_node: disp.GetMapper skipped (%s)", type(exc).__name__)
    get_disp_id = getattr(disp, "GetID", None)
    disp_id = get_disp_id() if callable(get_disp_id) else None
    if disp_id:
        try:
            import slicer as _slicer

            app = getattr(_slicer, "app", None)
            lm_fn = getattr(app, "layoutManager", None)
            lm = lm_fn() if callable(lm_fn) else None
            count_fn = getattr(lm, "threeDViewCount", None) if lm is not None else None
            n_views = int(count_fn() if callable(count_fn) else (count_fn or 0)) if count_fn is not None else 0
            widget_fn = getattr(lm, "threeDWidget", None) if lm is not None else None
            if callable(widget_fn):
                for idx in range(max(0, n_views)):
                    w3 = widget_fn(idx)
                    view_fn = getattr(w3, "threeDView", None) if w3 is not None else None
                    view = view_fn() if callable(view_fn) else None
                    dm_fn = getattr(view, "displayableManagerByClassName", None) if view is not None else None
                    dm = dm_fn("vtkMRMLModelDisplayableManager") if callable(dm_fn) else None
                    get_actor = getattr(dm, "GetActorByID", None) if dm is not None else None
                    actor = get_actor(disp_id) if callable(get_actor) else None
                    act_mapper = actor.GetMapper() if actor is not None and callable(getattr(actor, "GetMapper", None)) else None
                    if act_mapper is not None and id(act_mapper) not in seen_ids:
                        seen_ids.add(id(act_mapper))
                        mappers.append(act_mapper)
        except Exception as exc:  # noqa: BLE001 - headless/no-3D-view fallback
            _LOGGER.debug("publish_undercut_heatmap_node: 3D view mapper lookup skipped (%s)", type(exc).__name__)

    applied = 0
    for mapper in mappers:
        set_rel = getattr(mapper, "SetRelativeCoincidentTopologyPolygonOffsetParameters", None)
        if not callable(set_rel):
            continue
        try:
            set_rel(float(factor), float(units))
            applied += 1
        except Exception as exc:  # noqa: BLE001 - non-fatal VTK runtime variation
            _LOGGER.debug(
                "publish_undercut_heatmap_node: SetRelativeCoincidentTopologyPolygonOffsetParameters skipped (%s)",
                type(exc).__name__,
            )
    return applied


def publish_undercut_heatmap_node(
    vertices_lps: Any,
    faces: Any,
    undercut_scalars: insertion.UndercutMap,
    *,
    name: str = UNDERCUT_HEATMAP_NAME,
    scalar_mode: str = "undercut_angle_deg",
    opacity: float = 0.92,
    normal_offset_mm: float = _UNDERCUT_HEATMAP_LIFT_MM,
) -> Any:
    """Publish a non-persistent MRML 3D scalar heatmap model node for Step 7 undercut inspection."""
    import slicer

    verts_disp = vertices_lps
    if normal_offset_mm and float(normal_offset_mm) > 0.0:
        try:
            v_chk = gp._strict_points_3d(vertices_lps, min_points=3, name="Đỉnh lưới bản đồ vùng lẹm")
            f_chk = _strict_heatmap_faces(faces, len(v_chk))
            verts_disp = _offset_vertices_along_outward_normals(v_chk, f_chk, float(normal_offset_mm))
        except GuidePipelineError:
            verts_disp = vertices_lps
    poly, lut, srange, active_name = build_undercut_heatmap_polydata_ras(
        verts_disp, faces, undercut_scalars, scalar_mode=scalar_mode,
    )
    scene = slicer.mrmlScene
    color_node = scene.GetFirstNodeByName(_UNDERCUT_COLOR_NODE_NAME) if hasattr(scene, "GetFirstNodeByName") else None
    if color_node is None and hasattr(scene, "AddNewNodeByClass"):
        try:
            color_node = scene.AddNewNodeByClass("vtkMRMLColorTableNode", _UNDERCUT_COLOR_NODE_NAME)
            if color_node is not None:
                color_node.SetSaveWithScene(False)
                if hasattr(color_node, "SetHideFromEditors"):
                    color_node.SetHideFromEditors(True)
                if hasattr(color_node, "SetTypeToUser"):
                    color_node.SetTypeToUser()
                if hasattr(color_node, "SetNumberOfColors"):
                    color_node.SetNumberOfColors(256)
        except Exception as exc:  # noqa: BLE001 - fallback to display-node default LUT in minimal MRML stubs
            _LOGGER.debug("publish_undercut_heatmap_node: color table fallback (%s)", type(exc).__name__)
            color_node = None
    if color_node is not None and hasattr(color_node, "GetLookupTable") and color_node.GetLookupTable() is not None:
        target_lut = color_node.GetLookupTable()
        target_lut.DeepCopy(lut)

    node = scene.AddNewNodeByClass("vtkMRMLModelNode", name)
    node.SetSaveWithScene(False)
    if hasattr(node, "SetAttribute"):
        node.SetAttribute("ImplantVN.Provenance", STATUS_TEXT)
    node.SetAndObservePolyData(poly)
    node.CreateDefaultDisplayNodes()
    disp = node.GetDisplayNode()
    if disp is not None:
        if color_node is not None and hasattr(disp, "SetAndObserveColorNodeID") and hasattr(color_node, "GetID"):
            disp.SetAndObserveColorNodeID(color_node.GetID())
        if hasattr(disp, "SetScalarVisibility"):
            disp.SetScalarVisibility(True)
        if hasattr(disp, "SetActiveScalarName"):
            disp.SetActiveScalarName(active_name)
        if hasattr(disp, "SetActiveScalar"):
            disp.SetActiveScalar(active_name, 0)
        if hasattr(disp, "SetScalarRangeFlag") and hasattr(disp, "UseManualScalarRange"):
            disp.SetScalarRangeFlag(disp.UseManualScalarRange)
        if hasattr(disp, "SetScalarRange"):
            disp.SetScalarRange(float(srange[0]), float(srange[1]))
        if hasattr(disp, "SetOpacity"):
            disp.SetOpacity(float(opacity))
        _apply_per_mapper_polygon_offset(disp, factor=-1.0, units=-1.0)
    return node


@dataclass(frozen=True)
class InsertionEstimate:
    check: insertion.InsertionCheck
    requires_doctor_confirmation: bool = True
    undercut_scalars: Optional[insertion.UndercutMap] = None
    closed_vertices_lps: Optional[np.ndarray] = None
    closed_faces: Optional[np.ndarray] = None
    sleeve_diagnostic: Optional[SleeveOffsetDiagnostic] = None

    @property
    def status(self):
        return "ESTIMATED" if self.check.passed else "BLOCKED"


def _valid_surface_model(model_node: Any) -> bool:
    if model_node is None:
        return False
    get_pd = getattr(model_node, "GetPolyData", None)
    pd = get_pd() if callable(get_pd) else None
    if pd is None:
        return False
    get_npts = getattr(pd, "GetNumberOfPoints", None)
    if not callable(get_npts):
        return False
    try:
        return int(get_npts()) >= 3
    except (TypeError, ValueError):
        return False


def bind_curve_surface_constraint(curve_node: Any, ios_model_node: Any) -> bool:
    """Bind Slicer 5.x shortest-distance-on-surface constraint without reparenting the curve.

    Returns True only when a valid surface model (>= 3 points) is attached to the curve.
    When ``ios_model_node`` is missing or invalid, clears any constraint and falls back
    to linear freehand mode (returning False).
    """
    if curve_node is None:
        return False
    observe_fn = getattr(curve_node, "SetAndObserveSurfaceConstraintNode", None)
    linear_fn = getattr(curve_node, "SetCurveTypeToLinear", None)
    if not _valid_surface_model(ios_model_node):
        if callable(observe_fn):
            observe_fn(None)
        if callable(linear_fn):
            linear_fn()
        return False
    shortest_fn = getattr(curve_node, "SetCurveTypeToShortestDistanceOnSurface", None)
    bound = False
    if callable(shortest_fn):
        try:
            shortest_fn(ios_model_node)
            bound = True
        except TypeError:
            shortest_fn()
            if callable(observe_fn):
                observe_fn(ios_model_node)
                bound = True
    elif callable(observe_fn):
        observe_fn(ios_model_node)
        bound = True
    if not bound:
        if callable(observe_fn):
            observe_fn(None)
        if callable(linear_fn):
            linear_fn()
    return bound


CUSTOM_RIM_MAX_PINHOLE_DIAM_MM = 2.0  # ESTIMATED: sagitta r^2/(2R) ~ 0.1 mm for R >= 5 mm (<= guide.offset_mm); needs doctor confirmation
_CUSTOM_RIM_LAT_BUFS_MM: Tuple[float, ...] = (5.0, 6.5, 8.0, 3.5)
_CUSTOM_RIM_BASE_DROP_MM = 4.0
_CUSTOM_RIM_SMOOTH_ITERS: Tuple[int, ...] = (0, 10, 30, 100)


def _strict_axis_3d(axis_lps: Any, name: str = "Trục hướng lắp") -> np.ndarray:
    """Validate a finite non-zero 3D vector strictly (rejects bool/object/NaN/Inf/>1e150)."""
    if axis_lps is None or isinstance(axis_lps, (bool, np.bool_, str, bytes, dict)):
        raise GuidePipelineError(f"{name} không hợp lệ — cần vector 3D hữu hạn (UNKNOWN).")
    if not isinstance(axis_lps, np.ndarray):
        try:
            obj = np.asarray(axis_lps, dtype=object)
        except (TypeError, ValueError) as exc:
            raise GuidePipelineError(f"{name} không hợp lệ — cần vector 3D hữu hạn (UNKNOWN).") from exc
        if any(isinstance(x, (bool, np.bool_)) for x in obj.flat):
            raise GuidePipelineError(f"{name} không chấp nhận giá trị bool (UNKNOWN).")
    try:
        arr = np.asarray(axis_lps)
    except (TypeError, ValueError) as exc:
        raise GuidePipelineError(f"{name} không hợp lệ — cần vector 3D hữu hạn (UNKNOWN).") from exc
    if arr.dtype == object or arr.dtype.kind not in "fiu":
        raise GuidePipelineError(f"{name} không hợp lệ — cần vector số hữu hạn (UNKNOWN).")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        vec = np.asarray(arr, dtype=np.float64).reshape(-1)
        if (
            vec.shape != (3,)
            or not np.all(np.isfinite(vec))
            or float(np.max(np.abs(vec))) > gp._MAX_CURVE_COORD_MM
        ):
            raise GuidePipelineError(f"{name} không hợp lệ — cần vector 3D hữu hạn (UNKNOWN).")
        scale = float(np.max(np.abs(vec)))
        if not math.isfinite(scale) or scale <= 0.0:
            raise GuidePipelineError(f"{name} không hợp lệ — cần vector khác 0 (UNKNOWN).")
        scaled = vec / scale
        norm = float(np.linalg.norm(scaled))
        if not math.isfinite(norm) or norm <= 0.0:
            raise GuidePipelineError(f"{name} không hợp lệ — cần vector khác 0 (UNKNOWN).")
        return scaled / norm


def _strict_custom_rim_points(edited_rim: Any) -> np.ndarray:
    """Strictly validate edited_rim as >=3 finite 3D points (strips duplicate closing endpoint)."""
    pts = gp._strict_points_3d(edited_rim, min_points=3, name="Đường viền tự vẽ")
    if len(pts) > 1 and np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        raise GuidePipelineError("Đường viền tự vẽ cần tối thiểu 3 điểm phân biệt.")
    return pts


def custom_rim_footprint(edited_rim: Any, direction: Any, mid_w: float) -> np.ndarray:
    """Place the selected rim on the ROI's midplane along the insertion axis."""
    points = _strict_custom_rim_points(edited_rim)
    axis = np.asarray(direction, dtype=np.float64)
    if (axis.shape != (3,) or not np.isfinite(axis).all() or not math.isfinite(mid_w)
            or not math.isclose(math.hypot(*axis), 1.0, rel_tol=0.0, abs_tol=1e-6)):
        raise GuidePipelineError("Thiếu mặt phẳng chiếu đường viền máng hợp lệ.")
    depth = (points - points.mean(axis=0)) @ axis
    return points + (mid_w - depth)[:, None] * axis


def _orient2d_scalar(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _point_on_segment_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> bool:
    return (
        min(float(a[0]), float(b[0])) - tol <= float(p[0]) <= max(float(a[0]), float(b[0])) + tol
        and min(float(a[1]), float(b[1])) - tol <= float(p[1]) <= max(float(a[1]), float(b[1])) + tol
    )


def _segments_intersect_closed_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    """Return True if closed 2D segments [a, b] and [c, d] intersect (crossing, overlap, or touch)."""
    if (
        max(float(a[0]), float(b[0])) < min(float(c[0]), float(d[0])) - 1e-12
        or max(float(c[0]), float(d[0])) < min(float(a[0]), float(b[0])) - 1e-12
        or max(float(a[1]), float(b[1])) < min(float(c[1]), float(d[1])) - 1e-12
        or max(float(c[1]), float(d[1])) < min(float(a[1]), float(b[1])) - 1e-12
    ):
        return False
    lab = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    lcd = float(np.hypot(d[0] - c[0], d[1] - c[1]))
    o1 = _orient2d_scalar(a, b, c)
    o2 = _orient2d_scalar(a, b, d)
    o3 = _orient2d_scalar(c, d, a)
    o4 = _orient2d_scalar(c, d, b)
    t1 = 1e-12 * max(1.0, lab * max(lcd, 1.0))
    t2 = 1e-12 * max(1.0, lcd * max(lab, 1.0))
    if ((o1 > t1 and o2 < -t1) or (o1 < -t1 and o2 > t1)) and (
        (o3 > t2 and o4 < -t2) or (o3 < -t2 and o4 > t2)
    ):
        return True
    if abs(o1) <= t1 and _point_on_segment_2d(c, a, b):
        return True
    if abs(o2) <= t1 and _point_on_segment_2d(d, a, b):
        return True
    if abs(o3) <= t2 and _point_on_segment_2d(a, c, d):
        return True
    if abs(o4) <= t2 and _point_on_segment_2d(b, c, d):
        return True
    return False


def _assert_simple_nondegenerate_rim_2d(xy: np.ndarray) -> None:
    """Reject degenerate or self-intersecting 2D rim polygons without modifying the rim."""
    n = int(xy.shape[0])
    if n < 3 or xy.shape[1] != 2 or not np.all(np.isfinite(xy)):
        raise GuidePipelineError("Đường viền tự vẽ suy biến — chưa hỗ trợ.")
    edges = np.roll(xy, -1, axis=0) - xy
    lens = np.hypot(edges[:, 0], edges[:, 1])
    if np.any(lens <= 1e-9):
        raise GuidePipelineError("Đường viền tự vẽ có cạnh bằng 0 hoặc đỉnh trùng — chưa hỗ trợ.")
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.hypot(xy[i, 0] - xy[j, 0], xy[i, 1] - xy[j, 1])) <= 1e-9:
                raise GuidePipelineError("Đường viền tự vẽ có đỉnh trùng nhau — chưa hỗ trợ.")
    area2 = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
    if not math.isfinite(area2) or abs(area2) <= 1e-9:
        raise GuidePipelineError("Đường viền tự vẽ suy biến (diện tích chiếu bằng 0) — chưa hỗ trợ.")
    # Reject collinear reversal between adjacent edges.
    for i in range(n):
        e0 = edges[i]
        e1 = edges[(i + 1) % n]
        cross = float(e0[0] * e1[1] - e0[1] * e1[0])
        dot = float(e0[0] * e1[0] + e0[1] * e1[1])
        if dot < 0.0 and abs(cross) <= 1e-12 * float(lens[i] * lens[(i + 1) % n]):
            raise GuidePipelineError("Đường viền tự vẽ tự gập ngược/chồng cạnh — chưa hỗ trợ.")
    if ios_close._polygon_crossings(xy) > 0:
        raise GuidePipelineError("Đường viền tự vẽ tự cắt trong mặt phẳng chiếu — chưa hỗ trợ.")
    for i in range(n - 2):
        j_end = n if i > 0 else n - 1
        a = xy[i]
        b = xy[(i + 1) % n]
        for j in range(i + 2, j_end):
            c = xy[j]
            d = xy[(j + 1) % n]
            if _segments_intersect_closed_2d(a, b, c, d):
                raise GuidePipelineError("Đường viền tự vẽ tự cắt hoặc tự chạm cạnh — chưa hỗ trợ.")


def _signed_poly_area_2d(xy: np.ndarray) -> float:
    return 0.5 * float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))


def _loop_max_pairwise_diam_3d(verts: np.ndarray, loop: np.ndarray) -> float:
    """Exact maximum 3D Euclidean distance between any pair of vertices on ``loop``."""
    pts = verts[loop]
    n = int(pts.shape[0])
    if n < 2:
        return 0.0
    max_d2 = 0.0
    chunk = 256
    for i0 in range(0, n, chunk):
        pa = pts[i0:i0 + chunk]
        for j0 in range(i0, n, chunk):
            pb = pts[j0:j0 + chunk]
            diff = pa[:, None, :] - pb[None, :, :]
            d2 = float(np.einsum("ijk,ijk->ij", diff, diff).max())
            if d2 > max_d2:
                max_d2 = d2
    return float(math.sqrt(max(max_d2, 0.0)))


def _point_to_poly_edges_min_dist_2d(pts_2d: np.ndarray, poly_2d: np.ndarray) -> np.ndarray:
    if len(pts_2d) == 0:
        return np.empty(0, dtype=np.float64)
    a = poly_2d
    b = np.roll(poly_2d, -1, axis=0)
    ab = b - a
    l2 = np.einsum("ij,ij->i", ab, ab)
    safe_l2 = np.where(l2 > 1e-24, l2, 1.0)
    min_d2 = np.full(len(pts_2d), np.inf, dtype=np.float64)
    for k in range(len(poly_2d)):
        rel = pts_2d - a[k]
        if l2[k] <= 1e-24:
            d2 = np.einsum("ij,ij->i", rel, rel)
        else:
            t = np.clip((rel @ ab[k]) / safe_l2[k], 0.0, 1.0)
            diff = rel - t[:, None] * ab[k]
            d2 = np.einsum("ij,ij->i", diff, diff)
        np.minimum(min_d2, d2, out=min_d2)
    return np.sqrt(np.maximum(min_d2, 0.0))


def _points_within_poly_expanded_2d(pts_2d: np.ndarray, poly_2d: np.ndarray, margin: float) -> np.ndarray:
    if len(pts_2d) == 0:
        return np.zeros(0, dtype=bool)
    inside = gp._point_in_closed_polygon(pts_2d, poly_2d)
    outside_idx = np.flatnonzero(~inside)
    if outside_idx.size and margin >= 0.0:
        dists = _point_to_poly_edges_min_dist_2d(pts_2d[outside_idx], poly_2d)
        inside[outside_idx] = dists <= float(margin) + 1e-9
    return inside


def _edge_connected_face_components(faces: np.ndarray, n_verts: int) -> List[np.ndarray]:
    """Partition faces into components connected via shared undirected edges (never merges pinch vertices)."""
    nf = int(faces.shape[0])
    if nf == 0:
        return []
    et = mesh_ops._build_edge_table(faces, n_verts)
    same = et.sorted_key[1:] == et.sorted_key[:-1]
    if not np.any(same):
        return [np.array([i], dtype=np.int64) for i in range(nf)]
    f1 = et.order[:-1][same] // 3
    f2 = et.order[1:][same] // 3
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    g = coo_matrix(
        (np.ones(len(f1), dtype=np.int8), (f1, f2)),
        shape=(nf, nf),
    )
    n_comp, labels = connected_components(g, directed=False)
    order = np.argsort(labels, kind="stable")
    ls = labels[order]
    brk = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1], True])
    return [order[brk[k]:brk[k + 1]] for k in range(n_comp)]


def _split_pinch_vertices_zero_offset(
    verts: np.ndarray, faces: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Split non-manifold pinch vertices into edge-adjacent triangle fans with 0.0 mm displacement."""
    nv = int(verts.shape[0])
    nf = int(faces.shape[0])
    if nf == 0:
        return verts, faces, 0
    et = mesh_ops._build_edge_table(faces, nv)
    same = et.sorted_key[1:] == et.sorted_key[:-1]
    h1 = et.order[:-1][same]
    h2 = et.order[1:][same]
    s1, s2 = h1, h2
    e1 = 3 * (h1 // 3) + ((h1 % 3) + 1) % 3
    e2 = 3 * (h2 // 3) + ((h2 % 3) + 1) % 3
    aligned = et.a[h1] == et.a[h2]
    u = np.where(aligned, s2, e2)
    w = np.where(aligned, e2, s2)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rows = np.concatenate([s1, e1])
    cols = np.concatenate([u, w])
    g = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(3 * nf, 3 * nf))
    n_comp, comp_lab = connected_components(g, directed=False)
    f_flat = faces.reshape(-1)
    pair_key = f_flat.astype(np.int64) * np.int64(n_comp) + comp_lab.astype(np.int64)
    uniq_pairs = np.unique(pair_key)
    u_v = uniq_pairs // np.int64(n_comp)
    u_c = uniq_pairs % np.int64(n_comp)
    fan_counts = np.bincount(u_v, minlength=nv)
    pinch_verts = np.flatnonzero(fan_counts > 1)
    if pinch_verts.size == 0:
        return verts, faces, 0
    is_pinch_pair = fan_counts[u_v] > 1
    pv = u_v[is_pinch_pair]
    pc = u_c[is_pinch_pair]
    order = np.lexsort((pc, pv))
    pv, pc = pv[order], pc[order]
    new_v_list: List[np.ndarray] = []
    f_new = faces.reshape(-1).copy()
    pinch_map: Dict[Tuple[int, int], int] = {}
    prev_v = -1
    next_id = nv
    for vv_i, cc_i in zip(pv.tolist(), pc.tolist()):
        if vv_i != prev_v:
            prev_v = vv_i
            continue
        pinch_map[(vv_i, cc_i)] = next_id
        new_v_list.append(verts[vv_i].copy())  # exact 0.0 mm offset
        next_id += 1
    pinch_mask_corners = fan_counts[f_flat] > 1
    for corner_idx in np.flatnonzero(pinch_mask_corners).tolist():
        mapped = pinch_map.get((int(f_flat[corner_idx]), int(comp_lab[corner_idx])))
        if mapped is not None:
            f_new[corner_idx] = mapped
    v_out = np.vstack([verts, np.asarray(new_v_list, dtype=np.float64)]) if new_v_list else verts
    f_out = np.ascontiguousarray(f_new.reshape(nf, 3), dtype=np.int64)
    if ios_close._has_pinch(f_out, int(v_out.shape[0])):
        raise GuidePipelineError("Lưới vẫn còn đỉnh thắt (bowtie) sau khi tách quạt 0.0 mm.")
    return v_out, f_out, int(pinch_verts.size)


def _smooth_polygon_pinned(xy: np.ndarray, pinned: np.ndarray, iters: int, lam: float = 0.5) -> np.ndarray:
    """2D Laplacian smoothing preserving pinned endpoint coordinates."""
    q = xy.copy()
    if iters <= 0 or np.all(pinned):
        return q
    free = ~pinned
    for _ in range(int(iters)):
        avg = 0.5 * (np.roll(q, 1, axis=0) + np.roll(q, -1, axis=0))
        q[free] = q[free] + lam * (avg[free] - q[free])
    return q


def _clip_poly_halfspace_w(poly: np.ndarray, w_vals: np.ndarray, bound: float, *, keep_ge: bool) -> Tuple[np.ndarray, np.ndarray]:
    if len(poly) == 0:
        return poly, w_vals
    signed = (w_vals - bound) if keep_ge else (bound - w_vals)
    out_p: List[np.ndarray] = []
    out_w: List[float] = []
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        si, sj = float(signed[i]), float(signed[j])
        in_i = si >= -1e-12
        in_j = sj >= -1e-12
        if in_i:
            out_p.append(poly[i])
            out_w.append(float(w_vals[i]))
        if in_i != in_j:
            denom = si - sj
            if abs(denom) > 1e-15:
                t = max(0.0, min(1.0, si / denom))
                out_p.append(poly[i] + t * (poly[j] - poly[i]))
                out_w.append(float(w_vals[i] + t * (w_vals[j] - w_vals[i])))
    if not out_p:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.asarray(out_p, dtype=np.float64), np.asarray(out_w, dtype=np.float64)


def _point_seg_dist_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    abx = float(b[0] - a[0])
    aby = float(b[1] - a[1])
    l2 = abx * abx + aby * aby
    if l2 <= 1e-24:
        return float(math.hypot(float(p[0] - a[0]), float(p[1] - a[1])))
    t = max(0.0, min(1.0, ((float(p[0] - a[0]) * abx) + (float(p[1] - a[1]) * aby)) / l2))
    dx = float(p[0] - (a[0] + t * abx))
    dy = float(p[1] - (a[1] + t * aby))
    return float(math.hypot(dx, dy))


def _seg_seg_dist_2d(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> float:
    """Exact minimum Euclidean distance between closed 2D segments [p0, p1] and [q0, q1]."""
    if _segments_intersect_closed_2d(p0, p1, q0, q1):
        return 0.0
    return min(
        _point_seg_dist_2d(p0, q0, q1),
        _point_seg_dist_2d(p1, q0, q1),
        _point_seg_dist_2d(q0, p0, p1),
        _point_seg_dist_2d(q1, p0, p1),
    )


def _poly_within_poly_expanded_2d(poly_q: np.ndarray, rim_2d: np.ndarray, margin: float) -> bool:
    """Return True iff 2D convex/simple polygon ``poly_q`` intersects ``rim_2d`` expanded by ``margin``."""
    if len(poly_q) == 0:
        return False
    if np.any(_points_within_poly_expanded_2d(poly_q, rim_2d, margin)):
        return True
    if len(poly_q) >= 3 and np.any(gp._point_in_closed_polygon(rim_2d, poly_q)):
        return True
    tol = float(margin) + 1e-9
    nq = len(poly_q)
    nr = len(rim_2d)
    for i in range(nq):
        p0 = poly_q[i]
        p1 = poly_q[(i + 1) % nq]
        for j in range(nr):
            q0 = rim_2d[j]
            q1 = rim_2d[(j + 1) % nr]
            if _seg_seg_dist_2d(p0, p1, q0, q1) <= tol:
                return True
    return False


def _assert_no_artificial_in_support_zone(
    verts: np.ndarray,
    faces: np.ndarray,
    art_indices: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    d: np.ndarray,
    origin: np.ndarray,
    rim_2d: np.ndarray,
    shell_mm: float,
    w_lo: float,
    w_hi: float,
) -> None:
    if art_indices.size == 0:
        return
    tris = verts[faces[art_indices]]
    rel = tris - origin
    ws = np.einsum("ijk,k->ij", rel, d)
    in_slab = (ws.max(axis=1) >= w_lo - 1e-9) & (ws.min(axis=1) <= w_hi + 1e-9)
    if not np.any(in_slab):
        return
    tris = tris[in_slab]
    ws = ws[in_slab]
    pad = float(shell_mm) + 1e-6
    rmin = rim_2d.min(axis=0) - pad
    rmax = rim_2d.max(axis=0) + pad
    p1 = tris @ e1
    p2 = tris @ e2
    bbox_ok = (
        (p1.max(axis=1) >= rmin[0])
        & (p1.min(axis=1) <= rmax[0])
        & (p2.max(axis=1) >= rmin[1])
        & (p2.min(axis=1) <= rmax[1])
    )
    for idx in np.flatnonzero(bbox_ok).tolist():
        poly3, wv = _clip_poly_halfspace_w(tris[idx], ws[idx], w_lo, keep_ge=True)
        poly3, wv = _clip_poly_halfspace_w(poly3, wv, w_hi, keep_ge=False)
        if len(poly3) == 0:
            continue
        q2 = np.column_stack((poly3 @ e1, poly3 @ e2))
        if _poly_within_poly_expanded_2d(q2, rim_2d, shell_mm):
            raise GuidePipelineError(
                "Mặt tường/màn đùn/nắp đáy nhân tạo lọt vào vùng tựa máng quanh đường viền tự vẽ."
            )


def _close_custom_rim_candidate(
    v_in: np.ndarray,
    f_in: np.ndarray,
    anchor_pts: np.ndarray,
    edited_rim: np.ndarray,
    d: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    origin: np.ndarray,
    rim_2d: np.ndarray,
    lat_buf: float,
    shell_mm: float,
    apical_margin_mm: float,
    min_component_faces: int,
    preset_source: str,
) -> Tuple[np.ndarray, np.ndarray, dict, float, float, float, float, float]:
    """Clip to 4 vertical walls around ``anchor_pts ± lat_buf`` and close via shared-vertex extrusion."""
    a_lo = float((anchor_pts @ e1).min()) - float(lat_buf)
    a_hi = float((anchor_pts @ e1).max()) + float(lat_buf)
    b_lo = float((anchor_pts @ e2).min()) - float(lat_buf)
    b_hi = float((anchor_pts @ e2).max()) + float(lat_buf)
    wall_planes = (
        (e1, a_lo),
        (-e1, -a_hi),
        (e2, b_lo),
        (-e2, -b_hi),
    )
    v_clip = v_in
    f_clip = f_in
    n_drop = 0
    for nrm, lev in wall_planes:
        v_clip, f_clip = ios_close.clip_below_plane(v_clip, f_clip, nrm, lev)
        if f_clip.shape[0] == 0:
            raise GuidePipelineError("Hộp cắt đứng quanh đường viền tự vẽ loại hết lưới IOS.")
        f_clip, nd = ios_close._drop_small_components(v_clip, f_clip, int(min_component_faces))
        n_drop += int(nd)
    if ios_close._has_duplicate_directed_edges(f_clip, int(v_clip.shape[0])):
        raise GuidePipelineError("Lưới IOS đã cắt chứa cạnh có hướng lặp (không đa tạp).")
    # Step B (LOCK 3): validate rim strictly on UNPATCHED clipped IOS triangles.
    assert_rim_within_cropped_mesh(edited_rim, v_clip, f_clip, d)

    # Compute unpatched IOS axial minimum inside the rim for LOCK 5 w_min.
    used_clip = ios_close._used_vertices(f_clip, int(v_clip.shape[0]))
    v_used_2d = np.column_stack((v_clip[used_clip] @ e1, v_clip[used_clip] @ e2))
    in_rim_mask = gp._point_in_closed_polygon(v_used_2d, rim_2d)
    if np.any(in_rim_mask):
        v_in_rim = v_clip[used_clip[in_rim_mask]]
    else:
        rmin = rim_2d.min(axis=0)
        rmax = rim_2d.max(axis=0)
        tris_c = v_clip[f_clip]
        t1 = tris_c @ e1
        t2 = tris_c @ e2
        ov = (
            (t1.max(axis=1) >= rmin[0])
            & (t1.min(axis=1) <= rmax[0])
            & (t2.max(axis=1) >= rmin[1])
            & (t2.min(axis=1) <= rmax[1])
        )
        if not np.any(ov):
            raise GuidePipelineError("Không có bề mặt IOS chưa vá trong đường viền tự vẽ.")
        v_in_rim = v_clip[ios_close._used_vertices(f_clip[ov], int(v_clip.shape[0]))]
    w_min = float(((v_in_rim - origin) @ d).min()) - (float(shell_mm) + 1.0)

    def _classify_loops(verts_cur: np.ndarray, faces_cur: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        comps = _edge_connected_face_components(faces_cur, int(verts_cur.shape[0]))
        pinholes: List[np.ndarray] = []
        outers: List[np.ndarray] = []
        for comp_faces in comps:
            lps = ios_close.boundary_loops(faces_cur[comp_faces], int(verts_cur.shape[0]))
            if not lps:
                continue
            infos = []
            for lp in lps:
                p_lp = verts_cur[lp]
                xy_lp = np.column_stack((p_lp @ e1, p_lp @ e2))
                touch_wall = bool(
                    np.any(
                        (np.abs(xy_lp[:, 0] - a_lo) < 1e-5)
                        | (np.abs(xy_lp[:, 0] - a_hi) < 1e-5)
                        | (np.abs(xy_lp[:, 1] - b_lo) < 1e-5)
                        | (np.abs(xy_lp[:, 1] - b_hi) < 1e-5)
                    )
                )
                diam = _loop_max_pairwise_diam_3d(verts_cur, lp)
                area_abs = abs(_signed_poly_area_2d(xy_lp))
                infos.append((lp, xy_lp, touch_wall, diam, area_abs))
            if len(infos) == 1:
                lp, _xy, touch_wall, diam, _ar = infos[0]
                if not touch_wall and diam <= CUSTOM_RIM_MAX_PINHOLE_DIAM_MM:
                    pinholes.append(lp)
                else:
                    outers.append(lp)
                continue
            wall_infos = [item for item in infos if item[2]]
            outer_item = max(wall_infos if wall_infos else infos, key=lambda item: item[4])
            outers.append(outer_item[0])
            for item in infos:
                if item is outer_item:
                    continue
                lp, xy_lp, _tw, diam, _ar = item
                if diam <= CUSTOM_RIM_MAX_PINHOLE_DIAM_MM:
                    pinholes.append(lp)
                elif np.any(_points_within_poly_expanded_2d(xy_lp, rim_2d, shell_mm)):
                    raise GuidePipelineError(
                        f"HARD_STOP: Lỗ hổng nội tại ({diam:.2f} mm > {CUSTOM_RIM_MAX_PINHOLE_DIAM_MM:.1f} mm) "
                        "nằm trong vùng tựa máng quanh đường viền tự vẽ."
                    )
                else:
                    raise _LatBufRetryError(
                        f"Lỗ hổng nội tại ({diam:.2f} mm > {CUSTOM_RIM_MAX_PINHOLE_DIAM_MM:.1f} mm) ngoài vùng tựa trong hộp cắt."
                    )
        return pinholes, outers

    # Step 2 (LOCK 6 & LOCK 7): patch pinholes <= 2.0 mm FIRST, BEFORE pinch check.
    v_cur = v_clip
    f_cur = f_clip
    labels_cur = np.zeros(int(f_cur.shape[0]), dtype=np.int64)  # 0=ios_orig, 1=pinhole_patch, 2=curtain, 3=bottom_cap
    n_pinholes_patched = 0
    max_pinhole_diam = 0.0
    pinholes, _ = _classify_loops(v_cur, f_cur)
    if pinholes:
        diam_vals = [_loop_max_pairwise_diam_3d(v_cur, lp) for lp in pinholes]
        max_pinhole_diam = max(diam_vals)
        n_before = int(f_cur.shape[0])
        try:
            v_cur, f_cur = ios_close._fill_small_loops(v_cur, f_cur, pinholes)
        except ios_close.IOSCloseError as exc:
            raise _LatBufRetryError(f"Không vá được lỗ kim <= {CUSTOM_RIM_MAX_PINHOLE_DIAM_MM:.1f} mm: {exc}") from exc
        n_added = int(f_cur.shape[0]) - n_before
        labels_cur = np.concatenate([labels_cur, np.ones(n_added, dtype=np.int64)])
        n_pinholes_patched = len(pinholes)

    # Step 3 (LOCK 7): check _has_pinch AFTER pinhole patching; split outside rim+shell with 0.0 mm offset.
    n_pinch_split = 0
    if ios_close._has_pinch(f_cur, int(v_cur.shape[0])):
        pinch_mask = mesh_ops._pinch_vertices(
            f_cur, mesh_ops._build_edge_table(f_cur, int(v_cur.shape[0])), int(v_cur.shape[0])
        )
        pinch_pts = v_cur[pinch_mask]
        pinch_2d = np.column_stack((pinch_pts @ e1, pinch_pts @ e2))
        if np.any(_points_within_poly_expanded_2d(pinch_2d, rim_2d, shell_mm)):
            raise GuidePipelineError(
                "HARD_STOP: Đỉnh thắt nơ (bowtie) nằm trong vùng tựa máng quanh đường viền tự vẽ."
            )
        v_cur, f_cur, n_pinch_split = _split_pinch_vertices_zero_offset(v_cur, f_cur)

    # Re-extract clean simple boundary loops by edge adjacency (NEVER re-weld after split!).
    rem_pinholes, outer_loops = _classify_loops(v_cur, f_cur)
    if rem_pinholes:
        raise _LatBufRetryError("Vẫn còn lỗ kim sau bước tách đỉnh thắt.")

    used_cur = ios_close._used_vertices(f_cur, int(v_cur.shape[0]))
    w_base = float((v_cur[used_cur] @ d).max()) + _CUSTOM_RIM_BASE_DROP_MM
    w_max = min(
        float(((edited_rim - origin) @ d).max()) + float(apical_margin_mm),
        float(w_base - float(origin @ d)) - 2.0,
    )
    if not (math.isfinite(w_min) and math.isfinite(w_max) and w_max > w_min):
        raise _LatBufRetryError("Dải trục [w_min, w_max] quanh đường viền tự vẽ không hợp lệ.")
    mid_w = 0.5 * (w_min + w_max)
    ext = max(0.5 * (w_max - w_min), float(shell_mm))
    # LOCK 5: skip lat_buf == 3.5 when lat_buf <= extension_mm + shell_mm.
    if abs(float(lat_buf) - 3.5) <= 1e-12 and float(lat_buf) <= ext + float(shell_mm):
        raise _LatBufRetryError(
            f"Bỏ lat_buf=3.5 mm vì <= extension_mm + shell_mm ({ext + float(shell_mm):.2f} mm)."
        )
    check_w_lo = min(w_min, mid_w - ext)
    check_w_hi = max(w_max, mid_w + ext)

    # Step 4 (LOCK 4): build shared-vertex vertical walls (in wall plane (t_k, w)),
    # +d curtains (on open non-wall runs), and flat bottom cap at w_base (0 T-junction).
    last_err = ""
    smooth_used = 0
    for iters in _CUSTOM_RIM_SMOOTH_ITERS:
        v_try = v_cur
        f_parts: List[np.ndarray] = [f_cur]
        lab_new_parts: List[np.ndarray] = []
        failed_iter = False
        for lp in outer_loops:
            p_lp = v_try[lp]
            aa_lp = p_lp @ e1
            bb_lp = p_lp @ e2
            ww_lp = p_lp @ d
            n_lp = len(lp)
            on_wall = np.stack(
                [
                    np.abs(aa_lp - a_lo) < 1e-5,
                    np.abs(aa_lp - a_hi) < 1e-5,
                    np.abs(bb_lp - b_lo) < 1e-5,
                    np.abs(bb_lp - b_hi) < 1e-5,
                ],
                axis=1,
            )
            edge_w = np.full(n_lp, -1, dtype=np.int64)
            for idx_e in range(n_lp):
                nxt_e = (idx_e + 1) % n_lp
                both = np.flatnonzero(on_wall[idx_e] & on_wall[nxt_e])
                if both.size:
                    edge_w[idx_e] = int(both[0])

            if np.all(edge_w == edge_w[0]) and int(edge_w[0]) < 0:
                # Purely interior loop (e.g. analytic patch strictly inside box): single curtain + cap.
                xy_raw = np.column_stack((aa_lp, bb_lp))
                pinned = np.zeros(n_lp, dtype=bool)
                xs = xy_raw if iters == 0 else _smooth_polygon_pinned(xy_raw, pinned, iters)
                if ios_close._polygon_crossings(xs) > 0:
                    last_err = f"vòng đáy tự cắt (smooth={iters})"
                    failed_iter = True
                    break
                try:
                    cap_local = ios_close.triangulate_polygon(xs)
                except ios_close.IOSCloseError as exc:
                    last_err = f"cắt tai nắp đáy lỗi (smooth={iters}): {exc}"
                    failed_iter = True
                    break
                q_pts = xs[:, 0:1] * e1[None, :] + xs[:, 1:2] * e2[None, :] + w_base * d[None, :]
                nv_now = int(v_try.shape[0])
                qi = nv_now + np.arange(n_lp, dtype=np.int64)
                curtain_tris = np.vstack(
                    [
                        np.stack([lp, np.roll(lp, -1), np.roll(qi, -1)], axis=1),
                        np.stack([lp, np.roll(qi, -1), qi], axis=1),
                    ]
                )
                cap_tris = qi[cap_local]
                v_try = np.vstack([v_try, q_pts])
                f_parts.append(curtain_tris)
                f_parts.append(cap_tris)
                lab_new_parts.append(np.full(len(curtain_tris), 3, dtype=np.int64))
                lab_new_parts.append(np.full(len(cap_tris), 4, dtype=np.int64))
                continue

            # Split cycle into maximal contiguous wall-plane / open-rim runs.
            if not np.all(edge_w == edge_w[0]):
                brk = int(np.flatnonzero(edge_w != np.roll(edge_w, 1))[0])
                lp_r = np.roll(lp, -brk)
                ew_r = np.roll(edge_w, -brk)
                aa_r = np.roll(aa_lp, -brk)
                bb_r = np.roll(bb_lp, -brk)
                ww_r = np.roll(ww_lp, -brk)
                runs: List[Tuple[int, int, int]] = []
                s_run = 0
                for idx_r in range(1, n_lp):
                    if ew_r[idx_r] != ew_r[s_run]:
                        runs.append((int(ew_r[s_run]), s_run, idx_r))
                        s_run = idx_r
                runs.append((int(ew_r[s_run]), s_run, n_lp))
            else:
                lp_r, ew_r, aa_r, bb_r, ww_r = lp, edge_w, aa_lp, bb_lp, ww_lp
                runs = [(int(ew_r[0]), 0, n_lp)]

            nv_now = int(v_try.shape[0])
            new_v_list: List[np.ndarray] = []
            b_node: List[int] = []
            for _k, i0, _i1 in runs:
                b_node.append(nv_now + len(new_v_list))
                new_v_list.append(aa_r[i0] * e1 + bb_r[i0] * e2 + w_base * d)

            loop_wall_parts: List[np.ndarray] = []
            loop_curtain_parts: List[np.ndarray] = []
            bottom_loop: List[int] = []
            for r_idx, (k_wall, i0, i1) in enumerate(runs):
                r_nxt = (r_idx + 1) % len(runs)
                b_start = b_node[r_idx]
                b_end = b_node[r_nxt]
                idxs = [i % n_lp for i in range(i0, i1 + 1)]
                v_run = lp_r[idxs]
                if k_wall >= 0:
                    t_wall = bb_r[idxs] if k_wall in (0, 1) else aa_r[idxs]
                    w_wall = ww_r[idxs]
                    poly_wall = np.vstack(
                        [
                            np.column_stack([t_wall, w_wall]),
                            [[t_wall[-1], w_base]],
                            [[t_wall[0], w_base]],
                        ]
                    )
                    if ios_close._polygon_crossings(poly_wall) > 0:
                        last_err = f"tường đứng {k_wall} tự cắt trong mặt phẳng (t,w) (smooth={iters})"
                        failed_iter = True
                        break
                    try:
                        tri_loc = ios_close.triangulate_polygon(poly_wall)
                    except ios_close.IOSCloseError as exc:
                        last_err = f"cắt tai tường đứng {k_wall} lỗi (smooth={iters}): {exc}"
                        failed_iter = True
                        break
                    g_ids = np.concatenate([v_run, [b_end, b_start]])
                    loop_wall_parts.append(g_ids[tri_loc])
                    bottom_loop.append(b_start)
                else:
                    m_seg = len(idxs) - 1
                    xy_seg = np.column_stack([aa_r[idxs], bb_r[idxs]])
                    if iters > 0 and m_seg > 1:
                        for _ in range(int(iters)):
                            avg = 0.5 * (xy_seg[:-2] + xy_seg[2:])
                            xy_seg[1:-1] = xy_seg[1:-1] + 0.5 * (avg - xy_seg[1:-1])
                    q_ids: List[int] = [b_start]
                    for j_seg in range(1, m_seg):
                        q_ids.append(nv_now + len(new_v_list))
                        new_v_list.append(
                            xy_seg[j_seg, 0] * e1 + xy_seg[j_seg, 1] * e2 + w_base * d
                        )
                    q_ids.append(b_end)
                    q_arr = np.asarray(q_ids, dtype=np.int64)
                    loop_curtain_parts.append(
                        np.vstack(
                            [
                                np.stack([v_run[:-1], v_run[1:], q_arr[1:]], axis=1),
                                np.stack([v_run[:-1], q_arr[1:], q_arr[:-1]], axis=1),
                            ]
                        )
                    )
                    bottom_loop.extend(q_ids[:-1])
            if failed_iter:
                break
            v_try = np.vstack([v_try, np.asarray(new_v_list, dtype=np.float64)])
            bl_arr = np.asarray(bottom_loop, dtype=np.int64)
            bl_xy = np.column_stack([v_try[bl_arr] @ e1, v_try[bl_arr] @ e2])
            if ios_close._polygon_crossings(bl_xy) > 0:
                last_err = f"vòng đáy tự cắt (smooth={iters})"
                failed_iter = True
                break
            try:
                cap_local = ios_close.triangulate_polygon(bl_xy)
            except ios_close.IOSCloseError as exc:
                last_err = f"cắt tai nắp đáy lỗi (smooth={iters}): {exc}"
                failed_iter = True
                break
            for wp in loop_wall_parts:
                f_parts.append(wp)
                lab_new_parts.append(np.full(len(wp), 2, dtype=np.int64))
            for cp in loop_curtain_parts:
                f_parts.append(cp)
                lab_new_parts.append(np.full(len(cp), 3, dtype=np.int64))
            cap_tris = bl_arr[cap_local]
            f_parts.append(cap_tris)
            lab_new_parts.append(np.full(len(cap_tris), 4, dtype=np.int64))
        if failed_iter:
            continue
        start_ext = int(f_cur.shape[0])
        if lab_new_parts:
            f_all = np.vstack(f_parts)
            lab_new = np.concatenate(lab_new_parts)
            v_try, f_try, lab_new = ios_close.refine_long_interior_edges(
                v_try, f_all, start_ext, ios_close.CAP_MAX_EDGE_MM, lab_new
            )
            lab_try = np.concatenate([labels_cur, lab_new])
        else:
            f_try = f_cur.copy()
            lab_try = labels_cur.copy()
        try:
            chi, vol = ios_close._validate_closed(v_try, f_try)
        except ios_close.IOSCloseError as exc:
            last_err = f"lưới chưa kín/đa tạp (smooth={iters}): {exc}"
            continue
        ta, tb, tc = v_try[f_try[:, 0]], v_try[f_try[:, 1]], v_try[f_try[:, 2]]
        n_zero = int(np.count_nonzero(np.linalg.norm(np.cross(tb - ta, tc - ta), axis=1) <= 0.0))
        if n_zero:
            last_err = f"còn {n_zero} mặt diện tích 0 (smooth={iters})"
            continue
        if not math.isfinite(vol) or vol == 0.0:
            last_err = f"thể tích có dấu không hợp lệ: {vol}"
            continue
        flipped = False
        if vol < 0.0:
            f_try = f_try[:, ::-1].copy()
            vol = -vol
            flipped = True
        new_face_ids = np.flatnonzero(lab_try > 0)
        if new_face_ids.size:
            n_si = int(
                mesh_selfint.self_intersections(v_try, f_try, query=new_face_ids, check_patch=True)[0]
            )
            if n_si > 0:
                last_err = f"tự cắt ở mặt thêm ({n_si} cặp, smooth={iters})"
                continue
        # Step 5 (LOCK 5): forbid wall/curtain/bottom_cap faces inside rim+shell across axial slab.
        non_pinhole_art = np.flatnonzero((lab_try == 2) | (lab_try == 3) | (lab_try == 4))
        try:
            _assert_no_artificial_in_support_zone(
                v_try,
                f_try,
                non_pinhole_art,
                e1,
                e2,
                d,
                origin,
                rim_2d,
                shell_mm,
                check_w_lo,
                check_w_hi,
            )
        except GuidePipelineError as exc:
            last_err = str(exc)
            continue
        smooth_used = int(iters)
        # Compact unreferenced vertices ONLY (preserves distinct split bowtie indices; NEVER re-welds!).
        used_out = ios_close._used_vertices(f_try, int(v_try.shape[0]))
        remap = -np.ones(int(v_try.shape[0]), dtype=np.int64)
        remap[used_out] = np.arange(len(used_out), dtype=np.int64)
        v_out = np.ascontiguousarray(v_try[used_out], dtype=np.float64)
        f_out = np.ascontiguousarray(remap[f_try], dtype=np.int64)
        rep = {
            "status": "ESTIMATED",
            "requires_doctor_confirmation": True,
            "preset_source": preset_source,
            "method": "custom_rim_vertical_box_extrusion",
            "is_closed": True,
            "n_boundary_loops": 0,
            "euler_characteristic": int(chi),
            "signed_volume_mm3": float(vol),
            "flipped_orientation": bool(flipped),
            "n_self_intersections_added": 0,
            "base_smooth_iterations": smooth_used,
            "n_pinholes_patched": int(n_pinholes_patched),
            "max_pinhole_diam_mm": float(max_pinhole_diam),
            "pinhole_max_threshold_mm": float(CUSTOM_RIM_MAX_PINHOLE_DIAM_MM),
            "pinhole_threshold_status": "ESTIMATED",
            "n_pinch_vertices_split": int(n_pinch_split),
            "pinch_split_offset_mm": 0.0,
            "n_faces_in": int(f_in.shape[0]),
            "n_faces_out": int(f_out.shape[0]),
            "n_components_dropped": int(n_drop),
            "lat_buf_mm": float(lat_buf),
            "w_base_mm": float(w_base),
            "w_min_mm": float(w_min),
            "w_max_mm": float(w_max),
            "artificial_face_labels": {
                "pinhole_patch": int(np.count_nonzero(lab_try == 1)),
                "wall": int(np.count_nonzero(lab_try == 2)),
                "curtain": int(np.count_nonzero(lab_try == 3)),
                "bottom_cap": int(np.count_nonzero(lab_try == 4)),
            },
        }
        return v_out, f_out, rep, float(w_base), float(w_min), float(w_max), float(mid_w), float(ext)
    raise _LatBufRetryError(last_err or "Không đóng được hộp cắt đứng không tự cắt.")


class _LatBufRetryError(RuntimeError):
    """Internal sentinel indicating the current ``lat_buf`` candidate failed (safe to try next)."""


def _closed_for_options(
    mesh: Any,
    plan: ImplantPlan,
    teeth: Any,
    jaw: str,
    preset: Any,
    options: GuideOptions,
    *,
    preview: bool = False,
    reference_up_lps: Any = None,
    extra_plans: Sequence[ImplantPlan] = (),
    windows: Sequence[Any] = (),
    site_params: Any = None,
) -> gp.ResearchClosure:
    """Shared closure path for ``options.edited_rim is not None`` across measure and export."""
    if options.edited_rim is None:
        return prepare_pose(
            mesh, plan, teeth, jaw, preset,
            preview=preview, direction=options.insertion_direction, reference_up_lps=reference_up_lps,
        )
    if extra_plans:
        raise GuidePipelineError("Đường viền tự vẽ chưa hỗ trợ nhiều vị trí implant (multi-site).")
    if windows:
        raise GuidePipelineError("Đường viền tự vẽ chưa hỗ trợ cửa sổ kiểm tra.")
    if getattr(plan, "catalog_ref", None) is not None:
        raise GuidePipelineError("Cần đối chiếu catalog, sleeve và kit đã lưu.")
    edited_rim = _strict_custom_rim_points(options.edited_rim)
    v_raw, f_raw = ios_close._check_input(*mesh)
    prm = site_params if site_params is not None else gp.default_arch_site_params()
    ref_up = (
        reference_up_lps
        if reference_up_lps is not None
        else {"lower": (0.0, 0.0, 1.0), "upper": (0.0, 0.0, -1.0)}.get(jaw)
    )
    check = gp.check_jaw_orientation(jaw, [plan.axis_lps], teeth_points_lps=teeth, reference_up_lps=ref_up)
    if check.status != "CONSISTENT" or check.occlusal_up_lps is None:
        raise GuidePipelineError(check.warning or "UNKNOWN — Thiếu hướng hàm")
    occlusal_up = np.asarray(check.occlusal_up_lps, dtype=np.float64)
    if options.insertion_direction is not None:
        d = np.asarray(checked_direction(options.insertion_direction, jaw, plan.axis_lps), dtype=np.float64)
        if not float(np.dot(d, occlusal_up)) < 0.0:
            raise GuidePipelineError("Hướng lắp phải đi từ mặt nhai vào mô.")
    else:
        # LOCK 2: strictly -occlusal_up (no -rim_up candidate).
        d = -occlusal_up / float(np.linalg.norm(occlusal_up))
    up = -d
    e1, e2 = ios_close._roi_basis(d)
    rim_2d = np.column_stack((edited_rim @ e1, edited_rim @ e2))
    _assert_simple_nondegenerate_rim_2d(rim_2d)

    # Step A (LOCK 3): validate rim strictly on UNPATCHED raw IOS triangles.
    assert_rim_within_cropped_mesh(edited_rim, v_raw, f_raw, d)

    cp_params = ios_close.load_preset(ios_close.default_preset_path())
    v0, f0, n_deg = ios_close._weld_exact(v_raw, f_raw)
    if ios_close._has_duplicate_directed_edges(f0, int(v0.shape[0])):
        raise GuidePipelineError("Lưới IOS đầu vào chứa cạnh có hướng lặp (không đa tạp).")
    f0, n_drop0 = ios_close._drop_small_components(v0, f0, int(cp_params.min_component_faces))

    offset = gp.PREVIEW_SPACING_MM if preview else float(preset.value("guide.offset_mm"))
    shell_mm = float(preset.value("guide.thickness_mm")) + offset
    origin = edited_rim.mean(axis=0)
    plat = np.asarray(plan.platform_lps, dtype=np.float64).reshape(3)
    anchor_pts = np.vstack([edited_rim, plat[None, :]])

    attempts: List[dict] = []
    chosen = None
    for lat_buf in _CUSTOM_RIM_LAT_BUFS_MM:
        try:
            res = _close_custom_rim_candidate(
                v0,
                f0,
                anchor_pts,
                edited_rim,
                d,
                e1,
                e2,
                origin,
                rim_2d,
                lat_buf,
                shell_mm,
                float(prm.apical_margin_mm),
                int(cp_params.min_component_faces),
                cp_params.preset_source,
            )
            attempts.append({"lat_buf_mm": float(lat_buf), "status": "OK"})
            chosen = (lat_buf, *res)
            break
        except _LatBufRetryError as exc:
            attempts.append({"lat_buf_mm": float(lat_buf), "status": "RETRY", "reason": str(exc)})
            continue
    if chosen is None:
        reasons = "; ".join(f"{a['lat_buf_mm']}mm: {a.get('reason', '')}" for a in attempts)
        raise GuidePipelineError(f"Không đóng được vùng IOS cho đường viền tự vẽ ({reasons}).")

    lat_buf, v_out, f_out, rep, w_base, w_min, w_max, mid_w, ext = chosen
    rep["n_faces_in"] = int(f_raw.shape[0])
    rep["n_degenerate_faces_removed"] = int(n_deg)
    rep["n_components_dropped"] = int(rep.get("n_components_dropped", 0)) + int(n_drop0)
    shifted_rim = custom_rim_footprint(edited_rim, d, mid_w)
    cap_h = float(-(w_base - float(origin @ d)))
    depth_est = max(1.0, float((v_raw @ up).max() - (-w_base)))
    roi = ios_close.CropROI(
        up_lps=tuple(float(x) for x in up),
        depth_mm=depth_est,
        points_lps=anchor_pts,
        lateral_buffer_mm=float(lat_buf),
    )
    site = gp.ArchSite(
        origin,
        up,
        0.0,
        0.0,
        0.0,
        shifted_rim,
        label="ESTIMATED / RESEARCH ONLY: footprint từ đường viền tự vẽ, cần bác sĩ xác nhận",
    )
    levels = {
        "w_min_mm": float(w_min),
        "w_max_mm": float(w_max),
        "w_base_mm": float(w_base),
        "w_half_height_mm": float(ext),
        "mid_w_mm": float(mid_w),
        "mouth_end_h": float(-w_min),
        "apical_end_h": float(-w_max),
        "crop_cap_h": float(cap_h),
    }
    rep["crop"] = {
        "status": "ESTIMATED",
        "requires_doctor_confirmation": True,
        "trigger": "custom_edited_rim",
        "lateral_buffer_mm": float(lat_buf),
        "cap_h_mm": float(cap_h),
        "attempts": attempts,
        "plane_normal_source": "custom_rim_direction",
    }
    return gp.ResearchClosure(v_out, f_out, rep, roi, site, cap_h, shifted_rim, float(ext), levels, attempts)


def assert_rim_within_cropped_mesh(
    rim_lps: Any,
    vertices_lps: Any,
    faces: Any,
    axis_lps: Any,
) -> None:
    """Fail closed if any custom rim point or closed edge segment leaves the cropped IOS triangles."""
    eps = 1e-6
    gap_tol = 1e-12
    dw_tol = 1e-15
    oob_msg = (
        "Đường viền tự vẽ vượt ra ngoài vùng lưới IOS đã cắt quanh vị trí trụ — "
        "không thể đo vùng lẹm chính xác (UNKNOWN)."
    )
    rim = gp._strict_points_3d(rim_lps, min_points=3, name="Đường viền tự vẽ")
    verts = gp._strict_points_3d(vertices_lps, min_points=3, name="Lưới IOS đã cắt")
    tris = _strict_heatmap_faces(faces, len(verts))
    w = _strict_axis_3d(axis_lps, name="Trục hướng lắp")
    ref = (
        np.array((1.0, 0.0, 0.0), dtype=np.float64)
        if abs(w[0]) < 0.9
        else np.array((0.0, 1.0, 0.0), dtype=np.float64)
    )
    u = np.cross(ref, w)
    u /= float(np.linalg.norm(u))
    v = np.cross(w, u)
    v2 = np.column_stack((verts @ u, verts @ v))
    p2 = np.column_stack((rim @ u, rim @ v))
    a = v2[tris[:, 0]]
    b = v2[tris[:, 1]]
    c = v2[tris[:, 2]]
    ab = b - a
    bc = c - b
    ca = a - c
    area2 = ab[:, 0] * (c[:, 1] - a[:, 1]) - ab[:, 1] * (c[:, 0] - a[:, 0])
    nondeg = np.abs(area2) > 1e-18
    if not np.any(nondeg):
        raise GuidePipelineError(oob_msg)
    a = a[nondeg]
    b = b[nondeg]
    c = c[nondeg]
    ab = ab[nondeg]
    bc = bc[nondeg]
    ca = ca[nondeg]
    sign = np.where(area2[nondeg] >= 0.0, 1.0, -1.0)
    tol0 = eps * np.hypot(ab[:, 0], ab[:, 1])
    tol1 = eps * np.hypot(bc[:, 0], bc[:, 1])
    tol2 = eps * np.hypot(ca[:, 0], ca[:, 1])
    tmin_x = np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0]) - eps
    tmax_x = np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0]) + eps
    tmin_y = np.minimum(np.minimum(a[:, 1], b[:, 1]), c[:, 1]) - eps
    tmax_y = np.maximum(np.maximum(a[:, 1], b[:, 1]), c[:, 1]) + eps
    n_rim = int(p2.shape[0])
    edge_defs = ((a, ab, tol0), (b, bc, tol1), (c, ca, tol2))
    for i in range(n_rim):
        p0x, p0y = float(p2[i, 0]), float(p2[i, 1])
        p1x, p1y = float(p2[(i + 1) % n_rim, 0]), float(p2[(i + 1) % n_rim, 1])
        smin_x = min(p0x, p1x) - eps
        smax_x = max(p0x, p1x) + eps
        smin_y = min(p0y, p1y) - eps
        smax_y = max(p0y, p1y) + eps
        cand = (tmin_x <= smax_x) & (tmax_x >= smin_x) & (tmin_y <= smax_y) & (tmax_y >= smin_y)
        if not np.any(cand):
            raise GuidePipelineError(oob_msg)
        idx = np.flatnonzero(cand)
        csgn = sign[idx]
        t_lo = np.zeros(idx.size, dtype=np.float64)
        t_hi = np.ones(idx.size, dtype=np.float64)
        alive = np.ones(idx.size, dtype=bool)
        for v_start, e_vec, tol_k in edge_defs:
            vs = v_start[idx]
            ev = e_vec[idx]
            tk = tol_k[idx]
            w0 = csgn * (ev[:, 0] * (p0y - vs[:, 1]) - ev[:, 1] * (p0x - vs[:, 0]))
            w1 = csgn * (ev[:, 0] * (p1y - vs[:, 1]) - ev[:, 1] * (p1x - vs[:, 0]))
            dw = w1 - w0
            const_mask = np.abs(dw) < dw_tol
            alive &= (~const_mask) | ((w0 + tk >= 0.0) & (w1 + tk >= 0.0))
            pos_mask = (~const_mask) & (dw > 0.0)
            neg_mask = (~const_mask) & (dw < 0.0)
            if np.any(pos_mask):
                t_enter = -(w0[pos_mask] + tk[pos_mask]) / dw[pos_mask]
                t_lo[pos_mask] = np.maximum(t_lo[pos_mask], t_enter)
            if np.any(neg_mask):
                t_exit = -(w0[neg_mask] + tk[neg_mask]) / dw[neg_mask]
                t_hi[neg_mask] = np.minimum(t_hi[neg_mask], t_exit)
            alive &= t_hi >= t_lo - gap_tol
            if not np.any(alive):
                break
        if not np.any(alive):
            raise GuidePipelineError(oob_msg)
        los = np.clip(t_lo[alive], 0.0, 1.0)
        his = np.clip(t_hi[alive], 0.0, 1.0)
        order = np.argsort(los, kind="stable")
        covered = 0.0
        if float(los[order[0]]) > gap_tol:
            raise GuidePipelineError(oob_msg)
        for lo_val, hi_val in zip(los[order].tolist(), his[order].tolist()):
            if lo_val > covered + gap_tol:
                raise GuidePipelineError(oob_msg)
            if hi_val > covered:
                covered = hi_val
            if covered >= 1.0 - gap_tol:
                break
        if covered < 1.0 - gap_tol:
            raise GuidePipelineError(oob_msg)


def measure_pose_insertion(mesh, plan, teeth, jaw, options, max_fraction, eps, *, sleeve_offset_mm=None):
    """Measure only the registered draft footprint. CAD recomputes its own check."""
    options.require_supported_gingiva()
    preset = load_guide_preset()
    if options.edited_rim is not None:
        closed = _closed_for_options(mesh, plan, teeth, jaw, preset, options, preview=True)
        direction = -closed.site.up_lps
        rim = closed.footprint_points_lps
    else:
        closed = prepare_pose(mesh, plan, teeth, jaw, preset, preview=True,
                              direction=options.insertion_direction)
        direction, rim = _pose_footprint(closed, options)
        if rim is None:
            rim, _ = suggest_guide_curve(options.gingival_curve, insertion_direction=direction)
    footprint = gp._footprint(gp._footprint_points(rim), direction, closed.extension_mm)
    check = insertion.insertion_direction_check(
        (closed.vertices, closed.faces), footprint.insertion_axis_lps, jaw=jaw, footprint=footprint,
        max_undercut_fraction=max_fraction, eps=eps, backend="auto")
    limit_mm = float(preset.value("guide.offset_mm"))
    cap_mm = max(2.0, 2.0 * limit_mm)
    res_mm = min(max(float(eps), 0.005), cap_mm)
    scalars = insertion.undercut_map(
        (closed.vertices, closed.faces),
        footprint.insertion_axis_lps,
        eps,
        depth_cap_mm=cap_mm,
        depth_resolution_mm=res_mm,
        depth_limit_mm=limit_mm,
        footprint=footprint,
        include_faces=True,
        backend="auto",
    )
    sleeve_diag = inspect_pose_sleeve_offset(
        mesh,
        plan,
        offset_override_mm=sleeve_offset_mm,
        closed_mesh=(closed.vertices, closed.faces),
        strict=False,
    )
    return InsertionEstimate(
        check,
        requires_doctor_confirmation=True,
        undercut_scalars=scalars,
        closed_vertices_lps=closed.vertices,
        closed_faces=closed.faces,
        sleeve_diagnostic=sleeve_diag,
    )


def simulated_drill_inputs(plan, teeth, jaw, *, reference_up_lps=None):
    """V2-03 fixture used in bench_v2_29_drill_protocol. Never change the guide's plan or sleeve."""
    if plan.catalog_ref is not None or (plan.diameter_mm, plan.length_mm) != (4., 10.):
        raise GuidePipelineError("Kit mô phỏng chỉ dành cho trụ ngoài catalog Ø4 × 10 mm.")
    ref_up = (
        reference_up_lps
        if reference_up_lps is not None
        else {"lower": (0.0, 0.0, 1.0), "upper": (0.0, 0.0, -1.0)}.get(jaw)
    )
    orientation = gp.check_jaw_orientation(jaw, [plan.axis_lps], teeth_points_lps=teeth, reference_up_lps=ref_up)
    if orientation.status != "CONSISTENT" or orientation.occlusal_up_lps is None:
        raise GuidePipelineError(orientation.warning or "Thiếu hướng hàm")
    opening = np.subtract(plan.platform_lps, np.mean(teeth, axis=0))
    demo = replace(plan, catalog_ref="sim-I")
    sleeve = SleeveSpec(4.95, 6.95, 4, 3)
    hp = HandpiecePreset("sim-H", "sim-K", 19, 31, "V2-03 synthetic")
    implant = dict(component="implant", catalog_ref=demo.catalog_ref, diameter_mm=4,
                   length_mm=10, apex_diameter_mm=3)
    tube = dict(component="sleeve", catalog_ref="sim-S", **asdict(sleeve))
    saved = dict(schema_version=11, units="mm", catalog_version="simulation", components=[implant, tube],
                 kit_ref=hp.kit_ref, handpiece=asdict(hp))
    catalog = dict(units="mm", catalog_version="simulation", items=[dict(implant, ref="sim-I")],
                   components=[dict(tube, ref="sim-S")])
    defaults = load_guide_preset().value("drill.defaults")
    wall = defaults["drill_stop_min_thickness_mm"]
    bore = sleeve.inner_diameter_mm
    stop = DrillStopSpec(bore, max(sleeve.outer_diameter_mm, bore + 2 * wall), wall,
                         defaults["drill_stop_opening_angle_deg"])
    kit = ProtocolKitSpec(
        .5, (18, 26), hp.kit_ref, (demo.catalog_ref,), hp,
        implant_ref=demo.catalog_ref, sleeve_ref="sim-S", catalog_version="simulation",
        source="Mô phỏng V2-03 · Ø mẫu tham khảo · cữ tham khảo kỹ thuật",
        drills=(DrillSpec("sim-P", "pilot", 2, 18), DrillSpec("sim-T", "twist", 2.5, 26),
                DrillSpec("sim-F", "final", 3, 26)), guidance_type="c_stop", drill_stop=stop)
    return demo, sleeve, kit, review_catalog(saved, catalog), opening


def gingival_suggestion(mesh, closed, points, fdi, jaw, margins):
    """One ordered buccal/lingual pair per station, without inferring adjacent tooth IDs."""
    _require_intact_roi(closed.report)
    if not isinstance(fdi, int) or (fdi < 30) != (jaw == "upper"):
        raise GuidePipelineError("Cần vị trí FDI đúng hàm để gợi ý đường nướu")
    if len(points) < 4 or len(points) % 2:
        raise GuidePipelineError("Chấm ít nhất hai cặp mốc má – lưỡi trên IOS")
    # MRML model vertices may be float32. Allow only coordinate roundoff,
    # never project a missing landmark across a scan hole.
    distances = unsigned_distance_to_mesh(*mesh, points)
    precision = np.finfo(np.float32).eps * np.linalg.norm(mesh[0], axis=1).max()
    if not np.all(distances <= precision):
        raise GuidePipelineError("Mốc nướu không nằm trên IOS đã ghép")
    up = closed.site.up_lps
    origin = closed.footprint_points_lps[0]
    plane = points - np.outer((points - origin) @ up, up)
    plane.setflags(write=False)
    curve = GingivalCurve((fdi,) * (len(plane) // 2), plane[::2], plane[1::2],
                          fdi, 0, 0, *margins)
    ring, _ = suggest_guide_curve(curve, insertion_direction=-up)
    return curve, ring


def extract_active_implant_plans(
    primary_plan: ImplantPlan,
    multi_implant_drafts: Any,
) -> Tuple[ImplantPlan, ...]:
    """Combine primary plan with active secondary drafts from ``session.multi_implant_drafts``.

    Accepts canonical ``(fdi, EditPose, kit_ref, sleeve_ref)`` tuples (or draft objects with
    ``.pose``) and deduplicates any entry whose pose matches an already-collected plan.
    """
    from .implant_edit import EditPose

    plans: list[ImplantPlan] = [primary_plan]
    seen_poses = [EditPose.from_pose(primary_plan)]
    if not multi_implant_drafts or isinstance(multi_implant_drafts, (str, bytes, dict)):
        return tuple(plans)
    try:
        entries = tuple(multi_implant_drafts)
    except TypeError:
        return tuple(plans)
    for entry in entries:
        raw_pose = None
        if isinstance(entry, (tuple, list)) and len(entry) >= 2:
            raw_pose = entry[1]
        elif hasattr(entry, "pose"):
            raw_pose = getattr(entry, "pose", None)
        if raw_pose is None:
            continue
        if isinstance(raw_pose, ImplantPlan):
            cand_plan = raw_pose
        elif callable(getattr(raw_pose, "to_plan", None)):
            cand_plan = raw_pose.to_plan()
        else:
            cand_plan = EditPose.from_pose(raw_pose).to_plan()
        cand_pose = EditPose.from_pose(cand_plan)
        if any(prev.same_as(cand_pose) for prev in seen_poses):
            continue
        seen_poses.append(cand_pose)
        plans.append(cand_plan)
    return tuple(plans)


def stamp_secondary_implants_unapproved(result: Any) -> Any:
    """Stamp ``secondary_implants_unapproved=True`` onto a published multi-sleeve research guide."""
    md = getattr(result, "metadata", None)
    if type(md) is not dict:
        return result
    stamped = dict(md)
    stamped["secondary_implants_unapproved"] = True
    md_path = getattr(result, "metadata_path", None)
    if md_path is not None:
        path = Path(md_path)
        if path.is_file() and not path.is_symlink():
            tmp = path.with_name(f".{path.name}.tmp")
            tmp.write_text(
                json.dumps(stamped, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp.replace(path)
    return replace(result, metadata=stamped)


def build_irrigation_site_stackups(
    result: Any,
    plans: Sequence[ImplantPlan] = (),
    *,
    drilling_sequence: Any = None,
) -> Tuple[Dict[str, float], ...]:
    """Derive nominal per-sleeve stackup dicts for #213 (always paired with kit_stackup_verified=False)."""
    md = getattr(result, "metadata", None)
    if type(md) is not dict:
        raise GuidePipelineError("Thiếu metadata máng để tính stackup mũi khoan")
    sleeves_md = md.get("sleeves")
    if not isinstance(sleeves_md, list) or not sleeves_md:
        raise GuidePipelineError("Thiếu thông tin sleeve để tính stackup mũi khoan")
    sleeve_sources = md.get("sleeve_sources")
    seq_tip = None
    seq_bevel = None
    if drilling_sequence is not None:
        kit = getattr(drilling_sequence, "kit", None)
        steps = getattr(drilling_sequence, "steps", None)
        if kit is not None and steps:
            raw_bevel = getattr(kit, "drill_tip_length_mm", None)
            if raw_bevel is not None:
                if isinstance(raw_bevel, (bool, np.bool_)) or not isinstance(
                    raw_bevel, (int, float, np.integer, np.floating)
                ):
                    raise GuidePipelineError("drill_tip_length_mm phải là số thực hữu hạn >= 0 (chặn bool)")
                bevel_cand = float(raw_bevel)
                if not math.isfinite(bevel_cand) or bevel_cand < 0.0:
                    raise GuidePipelineError("drill_tip_length_mm phải hữu hạn và >= 0")
                seq_bevel = bevel_cand
            tip_vals: list[float] = []
            has_none_tip = False
            for s in steps:
                raw_tip = getattr(s, "tip_depth_mm", None)
                if raw_tip is None:
                    has_none_tip = True
                    continue
                if isinstance(raw_tip, (bool, np.bool_)) or not isinstance(
                    raw_tip, (int, float, np.integer, np.floating)
                ):
                    raise GuidePipelineError("tip_depth_mm phải là số thực hữu hạn > 0 (chặn bool)")
                tip_val = float(raw_tip)
                if not math.isfinite(tip_val) or tip_val <= 0.0:
                    raise GuidePipelineError("tip_depth_mm phải hữu hạn và > 0")
                tip_vals.append(tip_val)
            if tip_vals and not has_none_tip:
                seq_tip = max(tip_vals)
    out: list[Dict[str, float]] = []
    for idx, entry in enumerate(sleeves_md):
        slv = entry["sleeve"]
        inner_d = float(slv["inner_diameter_mm"])
        height_mm = float(slv["height_mm"])
        offset_mm = float(slv["offset_mm"])
        lip = slv.get("lip")
        lip_h = float(lip["height_mm"]) if isinstance(lip, dict) else 0.0
        coronal_to_crest = offset_mm + height_mm + lip_h
        planned_depth = float(plans[idx].length_mm) if idx < len(plans) else 10.0
        key_h = 0.0
        bevel = seq_bevel if (seq_bevel is not None and idx == 0) else 0.5
        nominal_tip = key_h + coronal_to_crest + planned_depth + bevel
        stop_to_tip = (
            seq_tip
            if (seq_tip is not None and idx == 0 and seq_tip >= coronal_to_crest + planned_depth)
            else nominal_tip
        )
        row: Dict[str, float] = {
            "planned_osteotomy_depth_mm": planned_depth,
            "drill_stop_to_tip_mm": stop_to_tip,
            "drill_key_height_mm": key_h,
            "drill_tip_bevel_mm": bevel,
            "guide_seating_axial_tol_mm": 0.20,
            "sleeve_bonding_axial_tol_mm": 0.10,
            "key_and_stop_machining_tol_mm": 0.10,
            "sleeve_radial_play_mm": 0.02,
            "planned_apical_vital_clearance_mm": 2.0,
        }
        if (
            isinstance(sleeve_sources, list)
            and idx < len(sleeve_sources)
            and isinstance(sleeve_sources[idx], dict)
            and sleeve_sources[idx].get("sleeve_ref") is not None
        ):
            row["guided_sleeve_height_mm"] = height_mm
            row["sleeve_inner_radius_mm"] = 0.5 * inner_d
        out.append(row)
    return tuple(out)


def _coerce_window_specs(windows: Sequence[Any]) -> Tuple[WindowSpec, ...]:
    specs: list[WindowSpec] = []
    for item in windows or ():
        if isinstance(item, WindowSpec):
            specs.append(item)
        elif callable(getattr(item, "spec", None)):
            specs.append(item.spec())
        else:
            raise GuidePipelineError("Cửa sổ kiểm tra máng không hợp lệ")
    return tuple(specs)


def run_pose_with_options(
    mesh,
    plan,
    teeth,
    settings,
    output_dir,
    preset_path,
    publish,
    options,
    *,
    reference_up_lps=None,
    extra_plans: Sequence[ImplantPlan] = (),
    windows: Sequence[Any] = (),
    preview: bool = False,
    site_params: Any = None,
):
    """The pose shortcut fixes its own footprint. Supply V2-08, multi-sleeve & windows at the common CAD entry."""
    start = perf_counter()
    options = options or GuideOptions()
    options.require_supported_gingiva()
    preset = load_guide_preset(preset_path)
    prm = site_params if site_params is not None else gp.default_arch_site_params()
    ref_up = (
        reference_up_lps
        if reference_up_lps is not None
        else {"lower": (0.0, 0.0, 1.0), "upper": (0.0, 0.0, -1.0)}.get(settings.jaw)
    )
    all_plans = (plan, *tuple(extra_plans))
    sleeves = tuple(
        gp.sleeve_input_for_pose(
            p.platform_lps, p.axis_lps, p.diameter_mm, p.length_mm, mesh[0], prm, preset_path
        )
        for p in all_plans
    )
    window_specs = _coerce_window_specs(windows)
    window_centers: list[np.ndarray] = []
    if window_specs:
        placements = tuple(place_sleeve(s.plan, s.sleeve) for s in sleeves)
        for spec in window_specs:
            check_window_clearance(spec, placements, 0.0)
            window_centers.append(np.asarray(spec.matrix_lps[:3, 3], dtype=np.float64))
    if options.edited_rim is not None:
        closed = _closed_for_options(
            mesh,
            plan,
            teeth,
            settings.jaw,
            preset,
            options,
            preview=preview,
            reference_up_lps=ref_up,
            extra_plans=extra_plans,
            windows=window_specs,
            site_params=prm,
        )
        direction = -closed.site.up_lps
        rim = closed.footprint_points_lps
    else:
        closed = prepare_poses(
            mesh,
            all_plans,
            teeth,
            settings.jaw,
            preset,
            preview=preview,
            direction=options.insertion_direction,
            reference_up_lps=ref_up,
            extra_anchor_points_lps=window_centers,
            site_params=prm,
        )
        direction, rim = _pose_footprint(closed, options)
    site = closed.site
    inputs = options.postprocess(settings.spacing_mm, preset, direction_applied=True)
    metadata = inputs.setdefault("extra_metadata", {})
    metadata.update(
        label_pose=gp.POSE_LABEL, pose_source="doctor_placed_or_dragged", pose_status="ESTIMATED",
        arch_site=dict(theta_deg=site.theta_deg, radius_mm=site.radius_mm, up_lps=site.up_lps.tolist(),
                       label=site.label, levels=closed.levels, cap_h_mm=closed.cap_h),
        crop_attempts=closed.attempts, site_params=asdict(prm))
    if options.gingival_curve is not None:
        metadata["gingival_input"] = dict(source="registered_ios_markups", status="ESTIMATED",
                                           site_fdi=options.gingival_curve.site_fdi, edited=rim is not None)
    result = run_guide_pipeline(
        *mesh, footprint_points_lps=rim, gingival_curve=options.gingival_curve,
        sleeves=sleeves, windows=window_specs, settings=settings, output_dir=output_dir,
        insertion_direction=direction, footprint_extension_mm=closed.extension_mm,
        prepared_scan=(closed.vertices, closed.faces, closed.report), teeth_points_lps=teeth,
        reference_up_lps=ref_up, extra_timings_s={"research_prepare": perf_counter() - start},
        guide_preset_path=preset_path, prepare_only=not publish, **inputs)
    if publish and len(sleeves) > 1:
        result = stamp_secondary_implants_unapproved(result)
    return result


def _model_or_markup_transform(node: Any) -> Optional[np.ndarray]:
    if node.GetParentTransformNode() is None:
        return None
    try:
        transform = _parent_world_matrix_ras(node)
    except frames.FrameError as exc:
        raise GuidePipelineError(str(exc)) from exc
    if not np.all(np.isfinite(transform)):
        raise GuidePipelineError("Transform MRML chứa tọa độ không hữu hạn")
    return transform


def mesh_from_model_node(node: Any) -> tuple[np.ndarray, np.ndarray]:
    """Read a registered model's triangles and apply its rigid world pose."""
    if node is None or node.GetPolyData() is None or node.GetPolyData().GetNumberOfPoints() == 0:
        raise GuidePipelineError("Chọn model IOS đã đăng ký với CBCT")
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkFiltersCore import vtkTriangleFilter

    raw_poly = node.GetPolyData()
    mesh = None
    try:
        n_polys = int(raw_poly.GetNumberOfPolys())
        if (
            n_polys > 0
            and int(raw_poly.GetNumberOfStrips()) == 0
            and int(raw_poly.GetNumberOfLines()) == 0
            and int(raw_poly.GetNumberOfVerts()) == 0
        ):
            polys = raw_poly.GetPolys()
            conn = polys.GetConnectivityArray() if polys is not None else None
            offs = polys.GetOffsetsArray() if polys is not None else None
            if (
                conn is not None
                and offs is not None
                and int(conn.GetNumberOfTuples()) == 3 * n_polys
                and int(offs.GetNumberOfTuples()) == n_polys + 1
            ):
                off_np = vtk_to_numpy(offs)
                if np.all(np.diff(off_np) == 3):
                    mesh = raw_poly
    except (AttributeError, TypeError, ValueError) as exc:
        _LOGGER.debug("mesh_from_model_node: direct triangle fast-path skipped (%s)", type(exc).__name__)
        mesh = None
    if mesh is None:
        triangles = vtkTriangleFilter()
        triangles.SetInputData(raw_poly)
        triangles.PassLinesOff()
        triangles.PassVertsOff()
        triangles.Update()
        mesh = triangles.GetOutput()
    if mesh.GetNumberOfPolys() == 0:
        raise GuidePipelineError("Model IOS không có mặt tam giác")
    vertices = vtk_to_numpy(mesh.GetPoints().GetData())
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    transform = _model_or_markup_transform(node)
    if transform is not None:
        vertices = frames.apply(transform, vertices)
    return frames.ras_to_lps_points(vertices), faces


def points_from_markups_node(node: Any, *, minimum: int = 3) -> np.ndarray:
    """Read placed world points through the single RAS-to-LPS conversion."""
    if node is None:
        raise GuidePipelineError("Chọn đường viền máng")
    _model_or_markup_transform(node)
    points = []
    for index in range(node.GetNumberOfControlPoints()):
        if node.GetNthControlPointPositionStatus(index) != node.PositionDefined:
            continue
        point = [0.0, 0.0, 0.0]
        if not node.GetNthControlPointPositionWorld(index, point):
            raise GuidePipelineError("Không đọc được tọa độ điểm markups")
        points.append(point)
    if len(points) < minimum:
        raise GuidePipelineError(f"Cần ít nhất {minimum} điểm markups đã đặt")
    return frames.ras_to_lps_points(points)


def guide_rim_from_markups_node(node: Any) -> np.ndarray:
    """Read a fully placed closed rim for existing backend polygon validation."""
    get_closed = getattr(node, "GetCurveClosed", None)
    if callable(get_closed) and not get_closed():
        raise GuidePipelineError("Khép đường viền máng trước khi dựng.")
    points = points_from_markups_node(node)
    if len(points) != node.GetNumberOfControlPoints():
        raise GuidePipelineError("Đường viền máng có điểm chưa đặt.")
    return points


def closed_rim_after_drag(node: Any, before_lps: np.ndarray) -> Optional[np.ndarray]:
    """Return closure geometry after a drag moved exactly one endpoint."""
    if node.GetCurveClosed():
        return None
    points = points_from_markups_node(node)
    if points.shape != before_lps.shape or len(points) != node.GetNumberOfControlPoints():
        return None
    moved = np.flatnonzero(np.any(points != before_lps, axis=1))
    if len(moved) == 1:
        rim, closed = try_close_open_curve(points, int(moved[0]))
        if closed:
            return rim
    return None


def insert_rim_control_point(node: Any, position_lps: np.ndarray) -> bool:
    """Insert onto the displayed MRML path (surface paths have nonuniform samples)."""
    controls = points_from_markups_node(node, minimum=2)
    if len(controls) != node.GetNumberOfControlPoints():
        return False
    samples = node.GetCurvePointsWorld()
    if samples is None or not samples.GetNumberOfPoints():
        return False
    from vtkmodules.util.numpy_support import vtk_to_numpy

    hit = insert_point_on_subdivided_curve(
        controls, position_lps, closed=bool(node.GetCurveClosed()),
        sampled_points=frames.ras_to_lps_points(vtk_to_numpy(samples.GetData())),
        control_starts=[node.GetCurvePointIndexFromControlPointIndex(i) for i in range(len(controls))],
    )
    if hit is None:
        return False
    index, point = hit
    return bool(node.InsertControlPointWorld(index, frames.lps_to_ras_points([point])[0].tolist()))


def ios_gingiva_face_labels(node: Any) -> Optional[np.ndarray]:
    """Read explicit teethRegionsProp on a triangular IOS without guessing a label convention."""
    get_poly = getattr(node, "GetPolyData", None)
    poly = get_poly() if callable(get_poly) else None
    if poly is None or not callable(getattr(poly, "GetCellData", None)):
        return None
    array = poly.GetCellData().GetArray("teethRegionsProp")
    if array is None or array.GetNumberOfComponents() != 1:
        return None
    if not poly.GetNumberOfPolys() or poly.GetNumberOfPolys() != poly.GetNumberOfCells() or poly.GetPolys().IsHomogeneous() != 3:
        return None
    from vtkmodules.util.numpy_support import vtk_to_numpy

    labels = vtk_to_numpy(array)
    if (labels.shape != (poly.GetNumberOfPolys(),) or labels.dtype.kind != "i"
            or not np.any(labels == -1) or not np.any(labels >= 0)):
        return None
    return labels.copy()


def registered_ios_key(model: Any) -> Any:
    """Identify both the registered mesh and its world pose without copying triangles."""
    transform = model.GetParentTransformNode() if model is not None else None
    if transform is None:
        return None
    import vtk

    matrix = vtk.vtkMatrix4x4()
    if not transform.GetMatrixTransformToWorld(matrix):
        return None
    values = tuple(matrix.GetElement(i, j) for i in range(4) for j in range(4))
    mesh = model.GetPolyData() if hasattr(model, "GetPolyData") else None
    return model.GetID(), mesh.GetMTime() if mesh is not None else None, values


class GuideExportStep:
    def __init__(self) -> None:
        self.last_result: Optional[GuidePipelineResult] = None

    def reset(self) -> None:
        self.last_result = None

    def export(
        self,
        vertices: Any,
        faces: Any,
        *,
        footprint_node: Any = None,
        footprint_points_lps: Any = None,
        **pipeline_inputs: Any,
    ) -> GuidePipelineResult:
        self.reset()
        if footprint_node is not None:
            if footprint_points_lps is not None:
                raise GuidePipelineError("Chỉ chọn một đường viền Closed Curve hoặc danh sách điểm LPS")
            footprint_points_lps = guide_rim_from_markups_node(footprint_node)
        elif footprint_points_lps is None:
            if pipeline_inputs.get("gingival_curve") is None:
                raise GuidePipelineError("Chọn đường viền máng hoặc gợi ý đường nướu")
            prepared = pipeline_inputs.get("prepared_scan")
            if prepared is not None:
                _require_intact_roi(prepared[2])
            else:
                try:
                    validate_closed_mesh(vertices, faces)
                except MeshError as exc:
                    raise GuidePipelineError("IOS có lỗ hoặc chưa cắt và đóng vùng dựng máng") from exc
        self.last_result = run_guide_pipeline(
            vertices, faces, footprint_points_lps=footprint_points_lps, **pipeline_inputs,
        )
        return self.last_result


def register_guide_export_step(session: Any) -> GuideExportStep:
    """Register the Step 7 logic on the shell session for the UI attachment."""
    step = getattr(session, "guide_export_step", None)
    if step is None:
        step = session.guide_export_step = GuideExportStep()
    return step


_PIN_TARGET_KINDS = ("implant", "pin", "sleeve", "canal", "root", "bone_engagement")
_PIN_ITEM_STATUSES = ("PASS", "BELOW_THRESHOLD", "COLLISION", "INSUFFICIENT_BONE", "UNKNOWN")
_PIN_OVERALL_STATUSES = ("PASS", "FAIL", "COLLISION", "UNKNOWN")
_DIAG_CLEARANCE_TOL_MM = 1e-12


def _strict_diag_str(value: object, name: str, allowed: Optional[Sequence[str]] = None) -> str:
    if type(value) is not str:
        raise GuidePipelineError(f"{name}: phải là chuỗi str thuần")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise GuidePipelineError(f"{name}: chứa ký tự điều khiển không hợp lệ")
    if allowed is not None and value not in allowed:
        raise GuidePipelineError(f"{name}: giá trị không nằm trong danh sách cho phép")
    return value


def _strict_diag_id(value: object, name: str, *, forbid_slashes: bool = False) -> str:
    text = _strict_diag_str(value, name)
    if not text or text != text.strip():
        raise GuidePipelineError(f"{name}: phải là chuỗi định danh không rỗng, không khoảng trắng đầu/cuối")
    if forbid_slashes and ("/" in text or "\\" in text):
        raise GuidePipelineError(f"{name}: không được chứa ký tự đường dẫn '/' hoặc '\\\\'")
    return text


def _strict_diag_float(value: object, name: str, *, allow_none: bool = False, non_negative: bool = False) -> Optional[float]:
    if value is None:
        if allow_none:
            return None
        raise GuidePipelineError(f"{name}: không được None")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise GuidePipelineError(f"{name}: phải là số hữu hạn (chặn bool/np.bool_)")
    try:
        out = float(value)
    except (OverflowError, ValueError) as exc:
        raise GuidePipelineError(f"{name}: số vượt phạm vi float") from exc
    if not math.isfinite(out):
        raise GuidePipelineError(f"{name}: không hữu hạn")
    if non_negative and out < 0.0:
        raise GuidePipelineError(f"{name}: phải >= 0")
    return out


def _strict_diag_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise GuidePipelineError(f"{name}: phải là bool thuần (chặn np.bool_)")
    return value


def evaluate_guide_fixation_pins(
    pins: Sequence[FixationPinSpec],
    *,
    implants: Sequence[ImplantPlan] = (),
    sleeves: Sequence[Any] = (),
    canal_polylines: Sequence[Any] = (),
    root_targets: Sequence[Any] = (),
    min_pin_to_implant_mm: float,
    min_pin_to_pin_mm: float,
    min_pin_to_canal_mm: float,
    min_pin_to_sleeve_mm: float,
    min_pin_to_root_clearance_mm: Optional[float] = None,
    min_bone_engagement_mm: Optional[float] = None,
    bone_mask: Any = None,
    bone_affine: Any = None,
) -> FixationPinClearanceReport:
    """Step 7 read-only fixation-pin clearance & bone-engagement evaluator (CBCT_LPS, mm).

    Strictly diagnostic: never mutates ``ReviewGraph``, never bypasses ``CS-2`` export locks,
    and never writes STL/PDF/sidecar files. Accepts either ``SleevePlacement`` or
    ``ivn.guide_pipeline.SleeveInput`` in ``sleeves`` and fails closed with
    :class:`GuidePipelineError` (subclass of :class:`GuideError`) on invalid inputs.
    """
    if sleeves is None or isinstance(sleeves, (str, bytes, bytearray, dict, bool, np.bool_)):
        raise GuidePipelineError("sleeves: phải là dãy SleevePlacement hoặc SleeveInput")
    try:
        raw_sleeves = tuple(sleeves)
    except TypeError as exc:
        raise GuidePipelineError("sleeves: phải là dãy SleevePlacement hoặc SleeveInput") from exc

    resolved_sleeves = []
    for idx, item in enumerate(raw_sleeves):
        if isinstance(item, SleevePlacement):
            resolved_sleeves.append(item)
        elif isinstance(item, gp.SleeveInput):
            try:
                resolved_sleeves.append(place_sleeve(item.plan, item.sleeve))
            except GuideError as exc:
                raise GuidePipelineError(f"sleeves[{idx}]: {exc}") from exc
        else:
            raise GuidePipelineError(f"sleeves[{idx}]: phải là SleevePlacement hoặc SleeveInput")

    try:
        return evaluate_fixation_pin_clearances(
            pins,
            implants=implants,
            sleeves=tuple(resolved_sleeves),
            canal_polylines=canal_polylines,
            root_targets=root_targets,
            min_pin_to_implant_mm=min_pin_to_implant_mm,
            min_pin_to_pin_mm=min_pin_to_pin_mm,
            min_pin_to_canal_mm=min_pin_to_canal_mm,
            min_pin_to_sleeve_mm=min_pin_to_sleeve_mm,
            min_pin_to_root_clearance_mm=min_pin_to_root_clearance_mm,
            min_bone_engagement_mm=min_bone_engagement_mm,
            bone_mask=bone_mask,
            bone_affine=bone_affine,
        )
    except GuideError as exc:
        raise GuidePipelineError(str(exc)) from exc


def fixation_pin_diagnostics(report: FixationPinClearanceReport) -> dict[str, Any]:
    """Return a strictly PHI-free, JSON-safe (``allow_nan=False``) Step 7 diagnostic dict.

    Enforces exact ``FixationPinClearanceReport``/``FixationPinClearanceItem``/``tuple`` types,
    ``ESTIMATED`` / ``draft_ai`` / ``requires_doctor_confirmation=True`` governance invariants,
    full item-to-report mathematical cross-verification (thresholds, margins, statuses, minimums,
    and aggregate flags), blocks ``bool``/``np.bool_``/``NaN``/``Inf``/``EvilStr``/forgeries,
    never echoes raw ``pin_id``/``target_id``/``catalog_ref``/paths, and leaves ``ReviewGraph``
    and ``CS-2`` export locks 100% untouched.
    """
    if type(report) is not FixationPinClearanceReport:
        raise GuidePipelineError("report phải là đúng kiểu FixationPinClearanceReport")
    expected_rep_keys = {f.name for f in dc_fields(FixationPinClearanceReport) if f.init}
    if set(object.__getattribute__(report, "__dict__").keys()) != expected_rep_keys:
        raise GuidePipelineError("report chứa thuộc tính lạ hoặc bị ghi đè phương thức")

    frame = _strict_diag_str(report.frame, "report.frame", allowed=("CBCT_LPS",))
    prov = _strict_diag_str(report.provenance_status, "report.provenance_status", allowed=("ESTIMATED",))
    rev = _strict_diag_str(report.review_status, "report.review_status", allowed=("draft_ai",))
    req_doc = _strict_diag_bool(report.requires_doctor_confirmation, "report.requires_doctor_confirmation")
    if req_doc is not True:
        raise GuidePipelineError("requires_doctor_confirmation phải luôn là True")

    overall_status = _strict_diag_str(report.overall_status, "report.overall_status", allowed=_PIN_OVERALL_STATUSES)
    passed = _strict_diag_bool(report.passed, "report.passed")
    has_collision = _strict_diag_bool(report.has_collision, "report.has_collision")
    has_unknown = _strict_diag_bool(report.has_unknown, "report.has_unknown")

    if type(report.pins) is not tuple or not report.pins:
        raise GuidePipelineError("report.pins phải là tuple không rỗng")
    expected_pin_keys = {f.name for f in dc_fields(FixationPinSpec)}
    pin_index_map: dict[str, int] = {}
    parsed_pins_diag: list[tuple[str, np.ndarray, np.ndarray, float, float]] = []
    for idx, pin in enumerate(report.pins):
        if type(pin) is not FixationPinSpec:
            raise GuidePipelineError(f"report.pins[{idx}] phải là đúng kiểu FixationPinSpec")
        if set(object.__getattribute__(pin, "__dict__").keys()) != expected_pin_keys:
            raise GuidePipelineError(f"report.pins[{idx}] chứa thuộc tính lạ hoặc bị ghi đè")
        pid = _strict_diag_id(pin.pin_id, f"report.pins[{idx}].pin_id", forbid_slashes=True)
        if pid in pin_index_map:
            raise GuidePipelineError("report.pins chứa pin_id trùng lặp")
        if pin.catalog_ref is not None:
            _strict_diag_id(pin.catalog_ref, f"report.pins[{idx}].catalog_ref")
        try:
            parsed_pins_diag.append(_validate_pin_runtime(pin, idx))
        except GuideError as exc:
            raise GuidePipelineError(f"report.pins[{idx}] hình học không hợp lệ: {exc}") from exc
        pin_index_map[pid] = idx

    expected_pin_pairs: dict[frozenset[str], tuple[float, float]] = {}
    for i in range(len(parsed_pins_diag)):
        pid_a, a_entry, a_axis, a_rad, a_len = parsed_pins_diag[i]
        for j in range(i + 1, len(parsed_pins_diag)):
            pid_b, b_entry, b_axis, b_rad, b_len = parsed_pins_diag[j]
            try:
                c_dist = _seg_seg_dist_endpoints(a_entry, a_axis, a_len, b_entry, b_axis, b_len)
            except GuideError as exc:
                raise GuidePipelineError(f"Không tính lại được khoảng cách cặp chốt: {exc}") from exc
            clr_val = c_dist - a_rad - b_rad
            if -_CLEARANCE_TOL_MM <= clr_val < 0.0:
                clr_val = 0.0
            expected_pin_pairs[frozenset((pid_a, pid_b))] = (float(c_dist), float(clr_val))

    if type(report.root_target_manifest) is not tuple:
        raise GuidePipelineError("report.root_target_manifest phải là tuple thuần")
    parsed_roots_diag: list[tuple[str, np.ndarray, tuple[float, ...]]] = []
    manifest_root_ids: set[str] = set()
    for r_idx, raw_r in enumerate(report.root_target_manifest):
        if type(raw_r) is not tuple or len(raw_r) != 3:
            raise GuidePipelineError(f"report.root_target_manifest[{r_idx}] phải là tuple 3 phần tử")
        r_id = _strict_diag_id(raw_r[0], f"report.root_target_manifest[{r_idx}].root_id")
        if r_id in manifest_root_ids:
            raise GuidePipelineError("report.root_target_manifest chứa root_id trùng lặp")
        manifest_root_ids.add(r_id)
        raw_pts, raw_rads = raw_r[1], raw_r[2]
        if type(raw_pts) is not tuple or len(raw_pts) < 2 or type(raw_rads) is not tuple or len(raw_rads) != len(raw_pts) - 1:
            raise GuidePipelineError(f"report.root_target_manifest[{r_idx}] hình học không hợp lệ")
        pts_list: list[tuple[float, float, float]] = []
        for p_idx, pt in enumerate(raw_pts):
            if type(pt) is not tuple or len(pt) != 3:
                raise GuidePipelineError(f"report.root_target_manifest[{r_idx}].pts[{p_idx}] phải là tuple 3 số")
            pts_list.append((
                _strict_diag_float(pt[0], f"root_manifest[{r_idx}].pts[{p_idx}][0]"),
                _strict_diag_float(pt[1], f"root_manifest[{r_idx}].pts[{p_idx}][1]"),
                _strict_diag_float(pt[2], f"root_manifest[{r_idx}].pts[{p_idx}][2]"),
            ))
        rads_list = tuple(
            _strict_diag_float(rv, f"root_manifest[{r_idx}].radii[{k_idx}]", non_negative=True)
            for k_idx, rv in enumerate(raw_rads)
        )
        if any(rv <= 0.0 for rv in rads_list):
            raise GuidePipelineError(f"report.root_target_manifest[{r_idx}].radii phải dương")
        parsed_roots_diag.append((r_id, np.asarray(pts_list, dtype=np.float64), rads_list))

    expected_root_pairs: dict[tuple[str, str], tuple[float, float]] = {}
    for pid_p, p_entry, p_axis, p_rad, p_len in parsed_pins_diag:
        for r_id, r_pts, r_rads in parsed_roots_diag:
            best_clr = math.inf
            best_center = math.inf
            for k_idx, seg_rad in enumerate(r_rads):
                try:
                    c_dist = _seg_seg_dist_polyseg(p_entry, p_axis, p_len, r_pts[k_idx], r_pts[k_idx + 1])
                except GuideError as exc:
                    raise GuidePipelineError(f"Không tính lại được khoảng cách chốt-chân răng: {exc}") from exc
                clr_val = c_dist - p_rad - seg_rad
                if clr_val < best_clr:
                    best_clr = clr_val
                    best_center = c_dist
            if -_CLEARANCE_TOL_MM <= best_clr < 0.0:
                best_clr = 0.0
            expected_root_pairs[(pid_p, r_id)] = (float(best_center), float(best_clr))

    if type(report.items) is not tuple:
        raise GuidePipelineError("report.items phải là đúng kiểu tuple")
    if type(report.violations) is not tuple:
        raise GuidePipelineError("report.violations phải là đúng kiểu tuple")
    for idx, viol in enumerate(report.violations):
        _strict_diag_str(viol, f"report.violations[{idx}]")

    thresholds_mm = {
        "min_pin_to_implant_mm": _strict_diag_float(report.min_pin_to_implant_mm, "min_pin_to_implant_mm", non_negative=True),
        "min_pin_to_pin_mm": _strict_diag_float(report.min_pin_to_pin_mm, "min_pin_to_pin_mm", non_negative=True),
        "min_pin_to_canal_mm": _strict_diag_float(report.min_pin_to_canal_mm, "min_pin_to_canal_mm", non_negative=True),
        "min_pin_to_sleeve_mm": _strict_diag_float(report.min_pin_to_sleeve_mm, "min_pin_to_sleeve_mm", non_negative=True),
        "min_pin_to_root_clearance_mm": _strict_diag_float(
            report.min_pin_to_root_clearance_mm, "min_pin_to_root_clearance_mm", allow_none=True, non_negative=True,
        ),
        "min_bone_engagement_mm": _strict_diag_float(
            report.min_bone_engagement_mm, "min_bone_engagement_mm", allow_none=True, non_negative=True,
        ),
    }
    expected_thr_by_kind = {
        "implant": thresholds_mm["min_pin_to_implant_mm"],
        "pin": thresholds_mm["min_pin_to_pin_mm"],
        "sleeve": thresholds_mm["min_pin_to_sleeve_mm"],
        "canal": thresholds_mm["min_pin_to_canal_mm"],
        "root": thresholds_mm["min_pin_to_root_clearance_mm"],
        "bone_engagement": thresholds_mm["min_bone_engagement_mm"],
    }

    expected_item_keys = {f.name for f in dc_fields(FixationPinClearanceItem)}
    seen_pin_pairs: set[frozenset[str]] = set()
    seen_root_pairs: set[tuple[str, str]] = set()
    seen_target_coverage: dict[tuple[str, str], set[str]] = {}
    counts_by_kind = {k: 0 for k in _PIN_TARGET_KINDS}
    counts_by_status = {s: 0 for s in _PIN_ITEM_STATUSES}
    clearances_by_kind: dict[str, list[Optional[float]]] = {k: [] for k in _PIN_TARGET_KINDS}
    diag_items = []
    if parsed_roots_diag and thresholds_mm["min_pin_to_root_clearance_mm"] is None:
        raise GuidePipelineError("report có root_target_manifest nhưng thiếu min_pin_to_root_clearance_mm")
    if not parsed_roots_diag and thresholds_mm["min_pin_to_root_clearance_mm"] is not None:
        raise GuidePipelineError("report có min_pin_to_root_clearance_mm nhưng root_target_manifest rỗng")
    for idx, it in enumerate(report.items):
        if type(it) is not FixationPinClearanceItem:
            raise GuidePipelineError(f"report.items[{idx}] phải là đúng kiểu FixationPinClearanceItem")
        if set(object.__getattribute__(it, "__dict__").keys()) != expected_item_keys:
            raise GuidePipelineError(f"report.items[{idx}] chứa thuộc tính lạ hoặc bị ghi đè")
        pid = _strict_diag_id(it.pin_id, f"report.items[{idx}].pin_id", forbid_slashes=True)
        if pid not in pin_index_map:
            raise GuidePipelineError(f"report.items[{idx}].pin_id không thuộc danh sách chốt")
        kind = _strict_diag_str(it.target_kind, f"report.items[{idx}].target_kind", allowed=_PIN_TARGET_KINDS)
        tid = _strict_diag_id(it.target_id, f"report.items[{idx}].target_id", forbid_slashes=(kind == "pin"))
        if kind == "pin" and (tid not in pin_index_map or tid == pid):
            raise GuidePipelineError(f"report.items[{idx}].target_id không phải mã chốt đích hợp lệ")
        _strict_diag_str(it.reason, f"report.items[{idx}].reason")
        item_status = _strict_diag_str(it.status, f"report.items[{idx}].status", allowed=_PIN_ITEM_STATUSES)
        item_passed = _strict_diag_bool(it.passed, f"report.items[{idx}].passed")

        exp_thr = expected_thr_by_kind[kind]
        if exp_thr is None:
            raise GuidePipelineError(f"report.items[{idx}]: có hạng mục {kind} nhưng thiếu ngưỡng tương ứng")
        thr = _strict_diag_float(it.threshold_mm, f"report.items[{idx}].threshold_mm", non_negative=True)
        if abs(thr - exp_thr) > 1e-12 * max(1.0, abs(exp_thr)):
            raise GuidePipelineError(f"report.items[{idx}].threshold_mm không khớp ngưỡng của báo cáo")

        clr = _strict_diag_float(it.clearance_mm, f"report.items[{idx}].clearance_mm", allow_none=True)
        margin = _strict_diag_float(it.margin_mm, f"report.items[{idx}].margin_mm", allow_none=True)
        cdist = _strict_diag_float(
            it.centerline_distance_mm,
            f"report.items[{idx}].centerline_distance_mm",
            allow_none=(kind == "bone_engagement"),
            non_negative=True,
        )
        if kind == "bone_engagement" and cdist is not None:
            raise GuidePipelineError(f"report.items[{idx}]: bone_engagement không được mang centerline_distance_mm")
        if kind == "pin":
            pair_key = frozenset((pid, tid))
            if pair_key in seen_pin_pairs or pair_key not in expected_pin_pairs:
                raise GuidePipelineError(f"report.items[{idx}]: cặp chốt trùng lặp hoặc không hợp lệ")
            seen_pin_pairs.add(pair_key)
            exp_cdist, exp_clr = expected_pin_pairs[pair_key]
            # Classify exact recomputed distance BEFORE tolerance comparison (prevents threshold-crossing forgery).
            exp_clr_norm = 0.0 if -_DIAG_CLEARANCE_TOL_MM <= exp_clr < 0.0 else exp_clr
            if exp_clr_norm < 0.0:
                recomp_status, recomp_passed = "COLLISION", False
            elif exp_clr_norm < thr - _DIAG_CLEARANCE_TOL_MM:
                recomp_status, recomp_passed = "BELOW_THRESHOLD", False
            else:
                recomp_status, recomp_passed = "PASS", True
            if item_status != recomp_status or item_passed != recomp_passed:
                raise GuidePipelineError(
                    f"report.items[{idx}]: phân loại cặp chốt mâu thuẫn với hình học thực tế của report.pins"
                )
            if (
                clr is None
                or cdist is None
                or abs(cdist - exp_cdist) > 1e-9 * max(1.0, abs(exp_cdist))
                or abs(clr - exp_clr) > 1e-9 * max(1.0, abs(exp_clr))
            ):
                raise GuidePipelineError(
                    f"report.items[{idx}]: khoảng cách cặp chốt không khớp hình học thực của report.pins"
                )
        else:
            cov_key = (kind, tid)
            cov_set = seen_target_coverage.setdefault(cov_key, set())
            if pid in cov_set:
                raise GuidePipelineError(f"report.items[{idx}]: trùng lặp cặp ({pid}, {kind}, {tid})")
            cov_set.add(pid)
            if kind == "root":
                rpair_key = (pid, tid)
                if not expected_root_pairs:
                    raise GuidePipelineError(
                        f"report.items[{idx}]: có hạng mục root nhưng thiếu root_target_manifest để đối chiếu"
                    )
                if rpair_key in seen_root_pairs or rpair_key not in expected_root_pairs:
                    raise GuidePipelineError(f"report.items[{idx}]: cặp chốt-chân răng trùng lặp hoặc ngoài manifest")
                seen_root_pairs.add(rpair_key)
                exp_cdist, exp_clr = expected_root_pairs[rpair_key]
                exp_clr_norm = 0.0 if -_DIAG_CLEARANCE_TOL_MM <= exp_clr < 0.0 else exp_clr
                if exp_clr_norm < 0.0:
                    recomp_status, recomp_passed = "COLLISION", False
                elif exp_clr_norm < thr - _DIAG_CLEARANCE_TOL_MM:
                    recomp_status, recomp_passed = "BELOW_THRESHOLD", False
                else:
                    recomp_status, recomp_passed = "PASS", True
                if item_status != recomp_status or item_passed != recomp_passed:
                    raise GuidePipelineError(
                        f"report.items[{idx}]: phân loại chốt-chân răng mâu thuẫn với hình học thực tế trong manifest"
                    )
                if (
                    clr is None
                    or cdist is None
                    or abs(cdist - exp_cdist) > 1e-9 * max(1.0, abs(exp_cdist))
                    or abs(clr - exp_clr) > 1e-9 * max(1.0, abs(exp_clr))
                ):
                    raise GuidePipelineError(
                        f"report.items[{idx}]: khoảng cách chốt-chân răng không khớp hình học thực trong manifest"
                    )

        # Kiểm chéo nghiêm ngặt status, passed và margin_mm theo (target_kind, clearance_mm, threshold_mm).
        if clr is None:
            exp_status = "UNKNOWN"
            exp_passed = False
            if margin is not None:
                raise GuidePipelineError(f"report.items[{idx}]: clearance_mm=None bắt buộc margin_mm=None")
        else:
            if margin is None:
                raise GuidePipelineError(f"report.items[{idx}]: thiếu margin_mm khi clearance_mm hữu hạn")
            exp_margin = clr - thr
            if not math.isfinite(exp_margin) or abs(margin - exp_margin) > 1e-9 * max(1.0, abs(clr), abs(thr)):
                raise GuidePipelineError(f"report.items[{idx}].margin_mm không khớp clearance_mm - threshold_mm")
            if kind == "bone_engagement":
                if clr < 0.0:
                    raise GuidePipelineError(f"report.items[{idx}]: độ neo xương clearance_mm không được âm")
                if clr < thr - _DIAG_CLEARANCE_TOL_MM:
                    exp_status = "INSUFFICIENT_BONE"
                    exp_passed = False
                else:
                    exp_status = "PASS"
                    exp_passed = True
            else:
                if clr < 0.0:
                    exp_status = "COLLISION"
                    exp_passed = False
                elif clr < thr - _DIAG_CLEARANCE_TOL_MM:
                    exp_status = "BELOW_THRESHOLD"
                    exp_passed = False
                else:
                    exp_status = "PASS"
                    exp_passed = True

        if item_status != exp_status or item_passed != exp_passed:
            raise GuidePipelineError(
                f"report.items[{idx}]: status/passed giả mạo hoặc không khớp dữ liệu hình học"
            )

        counts_by_kind[kind] += 1
        counts_by_status[item_status] += 1
        clearances_by_kind[kind].append(clr)
        diag_items.append({
            "pin_index": int(pin_index_map[pid]),
            "target_kind": kind,
            "clearance_mm": clr,
            "threshold_mm": thr,
            "margin_mm": margin,
            "centerline_distance_mm": cdist,
            "passed": item_passed,
            "status": item_status,
        })

    if seen_pin_pairs != set(expected_pin_pairs.keys()):
        raise GuidePipelineError("report.items thiếu kiểm tra khoảng cách cặp chốt so với report.pins")
    if seen_root_pairs != set(expected_root_pairs.keys()):
        raise GuidePipelineError("report.items thiếu kiểm tra khoảng cách chốt-chân răng so với root_target_manifest")
    all_pin_ids = set(pin_index_map.keys())
    for (cov_kind, cov_tid), cov_pins in seen_target_coverage.items():
        if cov_pins != all_pin_ids:
            raise GuidePipelineError(
                f"report.items thiếu phủ đủ mọi chốt cho mục tiêu {cov_kind} (phát hiện bỏ sót hàng)"
            )

    min_clearances_mm = {
        "implant": _strict_diag_float(report.min_implant_clearance_mm, "min_implant_clearance_mm", allow_none=True),
        "pin": _strict_diag_float(report.min_pin_clearance_mm, "min_pin_clearance_mm", allow_none=True),
        "sleeve": _strict_diag_float(report.min_sleeve_clearance_mm, "min_sleeve_clearance_mm", allow_none=True),
        "canal": _strict_diag_float(report.min_canal_clearance_mm, "min_canal_clearance_mm", allow_none=True),
        "root": _strict_diag_float(report.min_root_clearance_mm, "min_root_clearance_mm", allow_none=True),
        "bone_engagement": _strict_diag_float(
            report.min_measured_bone_engagement_mm,
            "min_measured_bone_engagement_mm",
            allow_none=True,
            non_negative=True,
        ),
    }
    for kind in _PIN_TARGET_KINDS:
        vals = clearances_by_kind[kind]
        reported_min = min_clearances_mm[kind]
        if not vals or any(v is None for v in vals):
            if reported_min is not None:
                raise GuidePipelineError(f"min_{kind}_clearance_mm không khớp danh sách items (kỳ vọng None)")
        else:
            exp_min = float(min(v for v in vals if v is not None))
            if reported_min is None or abs(reported_min - exp_min) > 1e-12 * max(1.0, abs(exp_min)):
                raise GuidePipelineError(f"min_{kind}_clearance_mm không khớp giá trị nhỏ nhất của items")

    expected_collision = counts_by_status["COLLISION"] > 0
    no_evaluated_items = len(diag_items) == 0
    expected_unknown = no_evaluated_items or (counts_by_status["UNKNOWN"] > 0)
    expected_passed = (not no_evaluated_items) and (not expected_unknown) and (counts_by_status["PASS"] == len(diag_items))
    expected_overall = (
        "COLLISION" if expected_collision else ("UNKNOWN" if expected_unknown else ("PASS" if expected_passed else "FAIL"))
    )
    if (
        has_collision != expected_collision
        or has_unknown != expected_unknown
        or passed != expected_passed
        or overall_status != expected_overall
    ):
        raise GuidePipelineError("report: cờ tổng hợp không nhất quán với danh sách items")

    payload: dict[str, Any] = {
        "status": prov,
        "review_status": rev,
        "requires_doctor_confirmation": True,
        "frame": frame,
        "overall_status": overall_status,
        "passed": passed,
        "has_collision": has_collision,
        "has_unknown": has_unknown,
        "n_pins": int(len(report.pins)),
        "n_items": int(len(diag_items)),
        "n_passed": int(counts_by_status["PASS"]),
        "n_failed": int(len(diag_items) - counts_by_status["PASS"]),
        "n_collisions": int(counts_by_status["COLLISION"]),
        "n_unknown": int(counts_by_status["UNKNOWN"]),
        "thresholds_mm": thresholds_mm,
        "min_clearances_mm": min_clearances_mm,
        "counts_by_kind": counts_by_kind,
        "counts_by_status": counts_by_status,
        "items": diag_items,
    }
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise GuidePipelineError(f"Chẩn đoán chốt cố định không tuần tự hóa JSON hợp lệ: {exc}") from exc
    return payload
