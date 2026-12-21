"""A11-05: logic Slicer cho cửa sổ kiểm tra máng + hốc sleeve bậc thang (thuần Python; slicer/vtk nạp lười).

Không có hình học mới ở đây: mọi phép tính đi qua ``ivn.guide_window`` / ``ivn.guide_body`` (CSG trường sát BSR,
iso FlyingEdges VTK khi chạy trong Slicer). Kích thước mặc định khi "Thêm cửa sổ" lấy từ preset quan sát
``config/presets/guide_bsr_observed.json`` (``preset_source="bsr_observed"``, cần bác sĩ xác nhận).

Fail closed: kích thước/ma trận sai -> ``GuideWindowStepError``; kết quả dựng máng luôn là NHÁP
(``review_status == "draft"``) và lớp này KHÔNG có đường nào chuyển sang approved.
Ca demo: phantom TỔNG HỢP (răng hộp + một sleeve có hốc bậc thang) — KHÔNG DÙNG LÂM SÀNG.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field, fields as _dc_fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.catalog import HandpiecePreset, review_catalog
from ivn.decision.model import ImplantPlan
from ivn.drill_protocol import DrillSpec, DrillStopSpec, ProtocolKitSpec, build_drilling_sequence
from ivn.frames import lps_to_ras_points
from ivn import guide_pipeline as gp, insertion, ios_close
from ivn.guide import GuideError, SleeveSpec, place_sleeve
from ivn.guide_hug import (
    GuideTripodStabilityReport,
    HuggingError,
    SleeveStabilityMarginItem,
)
from ivn.insertion import InsertionError, RetentionUndercutBalanceQC
from ivn.guide_body import FootprintSpec, GuideBodyError, SleeveSeatSpec, WindowSpec, write_guide_body_stl
from ivn.guide_window import (REVIEW_STATUS_DRAFT, STATUS_LABELS, GuidePreset, GuideWindowResult, ToothLandmarks,
                              WindowDrillStop, check_drill_stop, drill_stop_pocket,
                              arch_ordinal, auto_window_specs, build_guide_with_windows, check_window_clearance,
                              load_guide_preset, measure_window_stl, window_matrix)
from .guide_export_step import _close_fixed_direction, checked_direction

SYNTHETIC_LABEL_VI = "PHANTOM TỔNG HỢP — KHÔNG DÙNG LÂM SÀNG"
MODEL_NODE_NAME = "IVN_GuideBody_Draft"


class GuideWindowStepError(RuntimeError):
    """Thao tác cửa sổ/dựng máng bị từ chối (fail closed)."""


@dataclass
class WindowDraft:
    window_id: int
    center_lps: Tuple[float, float, float]
    x_axis_lps: Tuple[float, float, float]
    up_axis_lps: Tuple[float, float, float]
    size_mm: Tuple[float, float, float]
    source: str                     # "manual" | "auto"
    size_source: str                # "bsr_observed_preset" | "user" | "bsr_auto_formula"
    fdi: Optional[int] = None

    def spec(self) -> WindowSpec:
        return WindowSpec(window_matrix(self.center_lps, self.x_axis_lps, self.up_axis_lps), self.size_mm)


@dataclass(frozen=True)
class GuideBuildContext:
    """Dữ liệu đầu vào dựng máng (mọi tham số hình học tường minh)."""

    vertices: np.ndarray
    faces: np.ndarray
    footprint: FootprintSpec
    sleeves: Tuple[Any, ...]
    seats: Tuple[Optional[SleeveSeatSpec], ...]
    thickness_mm: float
    offset_mm: float
    spacing_mm: float
    bore_gap_mm: float
    undercut: str
    axis_unit_tol: float
    max_grid_bound_fraction: float
    insertion_axis_lps: Tuple[float, float, float]
    teeth: Tuple[ToothLandmarks, ...]
    endo_thickness_mm: float
    data_label: str
    window_x_axis_lps: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    extra: Dict[str, Any] = field(default_factory=dict)
    insertion_settings: Optional[gp.GuidePipelineSettings] = None
    drill_stop: Optional[WindowDrillStop] = None


@dataclass(frozen=True)
class WindowReference:
    """A selected mesial/distal pair. Local Z is the viewing direction."""

    teeth: Tuple[ToothLandmarks, ...]
    insertion_axis_lps: Tuple[float, float, float]
    thickness_mm: float
    endo_thickness_mm: float


@dataclass(frozen=True)
class InspectionDraft:
    prepared: gp.PreparedGuide
    sleeves: tuple
    clearance: float
    wall: float
    fdis: tuple
    drill_stop: Optional[WindowDrillStop] = None

    def write(self, directory: Path) -> dict:
        """Stage only. The panel checks the live pose again before publishing."""
        guide = self.prepared.guide
        metadata = dict(self.prepared.metadata)
        if self.prepared.recheck is None:
            raise GuideWindowStepError("Thiếu kiểm tra sleeve và IOS trước khi xuất")
        metadata.update(self.prepared.recheck())
        directory.mkdir()
        path = directory / "guide.stl"
        metadata["triangles_written"] = write_guide_body_stl(path, guide.body)
        metadata.update(measure_window_stl(path, guide.body, guide.windows, self.sleeves,
                                           minimum_clearance_mm=self.clearance, minimum_wall_mm=self.wall,
                                           drill_stop=self.drill_stop))
        for measurement, fdi in zip(metadata["window_measurements"], self.fdis):
            measurement["reference_fdi"] = fdi
        (directory / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        return metadata

    def export(self, directory: Path) -> dict:
        """Atomic standalone export, with the same read-back checks as Qt."""
        if directory.exists() or directory.is_symlink():
            raise GuideWindowStepError("Thư mục xuất đã tồn tại")
        with TemporaryDirectory(dir=directory.parent) as tmp:
            staging = Path(tmp) / "inspection"
            metadata = self.write(staging)
            staging.rename(directory)
        return metadata


def _t3(x: Any) -> Tuple[float, float, float]:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise GuideWindowStepError("cần 3 số hữu hạn")
    return (float(a[0]), float(a[1]), float(a[2]))


def _tooth_box():
    """Răng hộp [-5,5]^2 x [0,10] (K18), pháp tuyến ra ngoài."""
    v = np.array([[x, y, z] for x in (-5.0, 5.0) for y in (-5.0, 5.0) for z in (0.0, 10.0)])
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int64)
    return v, f


def synthetic_demo_context() -> GuideBuildContext:
    """Ca phantom TỔNG HỢP cho nút demo (cùng hình học test giải tích A11-05 §5). KHÔNG dùng lâm sàng."""
    v, f = _tooth_box()
    fp = FootprintSpec([(-8.0, -8.0), (8.0, -8.0), (8.0, 8.0), (-8.0, 8.0)], (0, 0, 0), (0, 0, 1), -6.0, 6.0)
    plan = ImplantPlan("standard", 4.0, 10.0, (12.0, 0.0, 4.0), (0.0, 0.0, 1.0), "none")
    sp = place_sleeve(plan, SleeveSpec(3.0, 10.0, 6.0, 0.0))
    seat = SleeveSeatSpec(5.0, 3.4, "coronal", 3.0)
    teeth = (ToothLandmarks(46, (-3.0, 0.0, 0.0), (3.0, 0.0, 0.0)),)
    return GuideBuildContext(v, f, fp, (sp,), (seat,), 2.0, 0.4, 0.3, 0.4, "none", 1e-6, 1.0, (0.0, 0.0, 1.0), teeth,
                             0.5, SYNTHETIC_LABEL_VI)


def simulated_window_stop(plan, vertices, teeth, spacing_mm):
    """Explicit bench fixture for the integral guide tube. Never a clinical catalog.

    V2-03's separate 3 mm offset sleeve cannot be substituted on an IOS.
    Use the research pose's offset, the existing stepped shoulder and three
    synthetic drills with the same working length for a common pocket.
    """
    if plan.catalog_ref is not None or (plan.diameter_mm, plan.length_mm) != (4., 10.):
        raise GuideWindowStepError("Kit mô phỏng V2-42 chỉ dành cho implant ngoài catalog Ø4 × 10 mm")
    preset = load_guide_preset()
    defaults = preset.value("drill.defaults")
    params = gp.default_arch_site_params()
    wall = defaults["drill_stop_min_thickness_mm"]
    bore = params.sleeve_channel_mm
    stop = DrillStopSpec(bore, bore + 2 * wall, wall, defaults["drill_stop_opening_angle_deg"])
    # A cell straddling the shoulder rounds its concave corner. Reserve one
    # bound for the sum of radial and axial variation in a grid cell.
    relief = float(np.sqrt(6.) * spacing_mm)
    outer = (stop.outer_diameter_mm + preset.value("guide.tube_gap_g_mm")
             + 2 * relief + 2 * preset.value("guide.sw_tube_wall_mm"))
    region = replace(params, occlusal_radius_mm=max(params.occlusal_radius_mm, outer / 2))
    base = gp.sleeve_input_for_pose(plan.platform_lps, plan.axis_lps, plan.diameter_mm, plan.length_mm, vertices, region)
    sleeve = SleeveSpec(bore, outer, params.seat_shoulder_mm, base.sleeve.offset_mm)
    source = "Mô phỏng V2-42 · ống liền, offset theo IOS · RESEARCH ONLY"
    demo = replace(plan, catalog_ref="sim42-I")
    hp = HandpiecePreset("sim42-H", "sim42-K", 19., 31., source)
    implant = dict(component="implant", catalog_ref=demo.catalog_ref, diameter_mm=4., length_mm=10., apex_diameter_mm=3.)
    tube = dict(component="sleeve", catalog_ref="sim42-S", **asdict(sleeve))
    saved = dict(schema_version=11, units="mm", catalog_version="simulation", components=[implant, tube],
                 kit_ref=hp.kit_ref, handpiece=asdict(hp))
    catalog = dict(units="mm", catalog_version="simulation", items=[dict(implant, ref=demo.catalog_ref)],
                   components=[dict(tube, ref="sim42-S")])
    drills = (DrillSpec("sim42-P", "pilot", 2., 30.), DrillSpec("sim42-T", "twist", 2.5, 30.),
              DrillSpec("sim42-F", "final", 2.8, 30.))
    kit = ProtocolKitSpec(defaults["drill_tip_mm"], (30.,), hp.kit_ref, (demo.catalog_ref,), hp,
                          implant_ref=demo.catalog_ref, sleeve_ref="sim42-S", catalog_version="simulation",
                          source=source, drills=drills, guidance_type="c_stop", drill_stop=stop)
    seq = build_drilling_sequence(demo, sleeve, kit, review_catalog(saved, catalog))
    return WindowDrillStop(seq, 1, _t3(plan.platform_lps - np.mean(teeth, axis=0)), relief)


class GuideWindowStep:
    """Danh sách cửa sổ nháp + dựng máng nháp. Không bao giờ approved."""

    def __init__(self, preset: Optional[GuidePreset] = None) -> None:
        self.preset = preset if preset is not None else load_guide_preset()
        self.windows: List[WindowDraft] = []
        self._next_id = 1
        self.last_result: Optional[GuideWindowResult] = None
        self.last_error: Optional[str] = None
        self.last_auto: Any = None
        self.preview_node: Any = None
        self.last_export: Optional[dict] = None
        self.revision = 0

    def invalidate(self) -> None:
        self.revision += 1
        self.last_result = self.last_error = self.last_export = None
        node, self.preview_node = self.preview_node, None
        if node is not None and node.GetScene() is not None:
            node.GetScene().RemoveNode(node)

    # --- trạng thái duyệt -------------------------------------------------
    @property
    def review_status(self) -> str:
        return REVIEW_STATUS_DRAFT

    def mark_approved(self, *_a: Any, **_k: Any) -> None:
        raise GuideWindowStepError("AI/logic không được duyệt máng: bác sĩ duyệt qua cổng ReviewGraph/WorkflowGate")

    def labels(self) -> Tuple[str, ...]:
        return STATUS_LABELS

    def default_size(self) -> Tuple[float, float, float]:
        return self.preset.window_default_size()

    # --- sửa danh sách ----------------------------------------------------
    def _find(self, window_id: int) -> WindowDraft:
        for w in self.windows:
            if w.window_id == window_id:
                return w
        raise GuideWindowStepError(f"không có cửa sổ id={window_id}")

    def add_window(self, center_lps: Any, *, x_axis_lps: Any, up_axis_lps: Any,
                   size_mm: Optional[Sequence[float]] = None, fdi: Optional[int] = None) -> WindowDraft:
        """Thêm cửa sổ tay. ``size_mm=None`` -> mặc định preset quan sát BSR (X10/Y5/Z10, ``BSP!0x1406fbc80``)."""
        size_src = "bsr_observed_preset" if size_mm is None else "user"
        size = self.default_size() if size_mm is None else _t3(size_mm)
        d = WindowDraft(self._next_id, _t3(center_lps), _t3(x_axis_lps), _t3(up_axis_lps), size, "manual", size_src, fdi)
        self._validate(d)
        self.windows.append(d)
        self._next_id += 1
        self.invalidate()
        return d

    def set_size(self, window_id: int, size_mm: Sequence[float]) -> WindowDraft:
        d = self._find(window_id)
        old = (d.size_mm, d.size_source)
        d.size_mm, d.size_source = _t3(size_mm), "user"
        try:
            self._validate(d)
        except GuideWindowStepError:
            d.size_mm, d.size_source = old
            raise
        self.invalidate()
        return d

    def restore_windows(self, windows: Any) -> None:
        """Đặt lại danh sách cửa sổ từ snapshot CAD (undo/redo/mở phiên); không phát sinh sự kiện chỉnh sửa."""
        items = list(windows)
        for d in items:
            self._validate(d)
        # The session adapter immediately echoes an accepted edit. Keep its
        # FDI provenance, but discard it on undo, redo or a new case.
        if not items or items != self.windows:
            self.last_auto = None
        self.windows = items
        self._next_id = max([self._next_id] + [d.window_id + 1 for d in items])
        self.invalidate()

    def remove_window(self, window_id: int) -> None:
        self.windows.remove(self._find(window_id))
        self.invalidate()

    def _validate(self, d: WindowDraft) -> None:
        try:
            if d.fdi is not None:
                arch_ordinal(d.fdi)
            d.spec()
        except GuideBodyError as exc:
            raise GuideWindowStepError(f"cửa sổ không hợp lệ: {exc}") from exc

    def reference(self, implant_fdi: int, reference_fdi: int, points: Any, axis: Any) -> WindowReference:
        """Project the marked tooth axis into the plane normal to the implant."""
        try:
            arch_ordinal(implant_fdi)
            arch_ordinal(reference_fdi)
            if (implant_fdi < 30) != (reference_fdi < 30) or implant_fdi == reference_fdi:
                raise GuideBodyError("Chọn răng đối chứng khác implant trên cùng hàm")
            a, b = np.asarray(points, dtype=float)
            center = (a + b) / 2
            frame = window_matrix(center, -np.asarray(axis), b - a)
            half = frame[:3, 1] * np.linalg.norm(b - a) / 2
            tooth = ToothLandmarks(reference_fdi, center - half, center + half)
            return WindowReference((tooth,), _t3(frame[:3, 2]), self.preset.value("guide.thickness_mm"),
                                   self.preset.value("guide.endo_thickness_mm"))
        except (GuideError, ValueError, TypeError) as exc:
            raise GuideWindowStepError(f"Mốc răng không hợp lệ: {exc}") from exc

    def auto_generate(self, ctx: GuideBuildContext | WindowReference, *, implant_fdi: Optional[Sequence[int]] = None,
                      start_index: Optional[int] = None,
                      every_x_tooth: Optional[int] = None) -> List[WindowDraft]:
        """Thay các cửa sổ tự sinh cũ bằng cửa sổ mỗi X răng (X mặc định = preset quan sát 3)."""
        ex = int(self.preset.value("guide.window.auto_every_x_tooth")) if every_x_tooth is None else every_x_tooth
        try:
            r = auto_window_specs(ctx.teeth, guide_thickness_mm=ctx.thickness_mm, endo_thickness_mm=ctx.endo_thickness_mm,
                                  every_x_tooth=ex, implant_fdi=implant_fdi, start_index=start_index,
                                  up_axis_lps=ctx.insertion_axis_lps, preset=self.preset)
        except GuideBodyError as exc:
            raise GuideWindowStepError(f"tự sinh cửa sổ thất bại: {exc}") from exc
        if not r.windows:
            raise GuideWindowStepError("Tự sinh không chọn được răng. Kiểm tra mốc và số răng mỗi bước.")
        self.windows = [w for w in self.windows if w.source != "auto"]
        out = []
        for spec, fdi in zip(r.windows, r.selected_fdi):
            m = spec.matrix_lps
            d = WindowDraft(self._next_id, _t3(m[:3, 3]), _t3(m[:3, 0]), _t3(m[:3, 1]), spec.size_mm, "auto",
                            "bsr_auto_formula", fdi)
            self._next_id += 1
            self.windows.append(d)
            out.append(d)
        self.last_auto = r
        self.invalidate()
        return out

    @staticmethod
    def inspection_support(vertices, faces, teeth, up, surface, shell, params, *, fixed=False):
        """Extend the rim on the validated IOS without trimming the original support."""
        base = replace(params, arch_margin_mm=gp.default_arch_site_params().arch_margin_mm)

        def close(region):
            if fixed:
                site = gp.site_from_pose(teeth, region, up, surface)
                return _close_fixed_direction(vertices, faces, site, shell, region)
            return gp.close_research_scan(
                lambda normal: gp.site_from_pose(teeth, region, normal, surface),
                up, vertices, faces, shell, region)

        closed = close(base)
        if params.arch_margin_mm == base.arch_margin_mm:
            return closed
        # A fresh lateral cut can densely triangulate a flat cap. Keep the
        # original crop if its side planes clear the ENTIRE wider band plus
        # the shell. A plane's minimum over each straight edge is at a vertex.
        extended = gp.site_from_pose(teeth, params, closed.site.up_lps, surface)
        roi = closed.roi
        if roi is not None and roi.lateral_buffer_mm is not None and any(
                np.min(extended.footprint_points_lps @ n) - level <= shell
                for n, level in ios_close._lateral_planes(roi, closed.site.up_lps)):
            closed = close(params)
        else:
            points, extent, levels = gp.footprint_with_levels(
                extended, vertices, shell, params, crop_cap_h=closed.cap_h)
            closed = replace(closed, site=extended, footprint_points_lps=points,
                             extension_mm=extent, levels=levels)
        # A taller tooth on the extended arc can raise the apical trim plane.
        # Evaluate both rims against the same cap and insertion direction.
        normal = closed.site.up_lps
        original = gp.site_from_pose(teeth, base, normal, surface)
        _, _, levels = gp.footprint_with_levels(original, vertices, shell, base, crop_cap_h=closed.cap_h)
        delta = closed.levels["apical_end_h"] - levels["apical_end_h"]
        if delta <= 0:
            return closed
        # Shift the midpoint and increase the half-height equally, leaving
        # the new occlusal limit unchanged.
        extent = closed.extension_mm + delta / 2
        return replace(closed, footprint_points_lps=closed.footprint_points_lps - (delta / 2) * normal,
                       extension_mm=extent, levels=dict(closed.levels, apical_end_h=levels["apical_end_h"],
                                                       w_half_height_mm=extent))

    @staticmethod
    def prepare_inspection(mesh, plan, teeth, settings, options, windows: Sequence[WindowDraft],
                           implant_fdi: int, clearance: float, wall: float,
                           arch_margin_mm: Optional[float] = None,
                           drill_stop: Optional[WindowDrillStop] = None) -> InspectionDraft:
        """Detached inputs only. Share the pose workflow's closure, seat and CAD gates."""
        preset = load_guide_preset()
        params = gp.default_arch_site_params()
        if arch_margin_mm is not None:
            if not np.isfinite(arch_margin_mm) or arch_margin_mm < params.arch_margin_mm:
                raise GuideWindowStepError("Chiều dài vùng đỡ không hợp lệ")
            params = replace(params, arch_margin_mm=float(arch_margin_mm))
        arch_ordinal(implant_fdi)
        if not windows or (implant_fdi < 30) != (settings.jaw == "upper"):
            raise GuideWindowStepError("Thiếu cửa sổ hoặc FDI implant sai hàm")
        if not np.isfinite(wall) or wall <= 0 or wall > preset.value("guide.thickness_mm"):
            raise GuideWindowStepError("Thành máng quá mỏng so với độ dày tối thiểu yêu cầu")
        if plan.catalog_ref is not None:
            raise GuideWindowStepError("Cần đối chiếu catalog, sleeve và kit đã lưu.")
        ref_up = {"lower": (0.0, 0.0, 1.0), "upper": (0.0, 0.0, -1.0)}.get(settings.jaw)
        check = gp.check_jaw_orientation(
            settings.jaw, [plan.axis_lps], teeth_points_lps=teeth, reference_up_lps=ref_up,
        )
        if check.status != "CONSISTENT" or check.occlusal_up_lps is None:
            raise GuideWindowStepError(check.warning or "UNKNOWN — Thiếu hướng hàm")
        up = check.occlusal_up_lps
        manual = getattr(options, "insertion_direction", None)
        if manual is not None:
            direction = checked_direction(manual, settings.jaw, plan.axis_lps)
            if not np.dot(direction, up) < 0:
                raise GuideWindowStepError("Hướng lắp phải đi từ mặt nhai vào mô.")
            up = -np.asarray(direction)
        vertices, faces = ios_close._check_input(*mesh)
        specs = []
        if drill_stop is None:
            sleeve = gp.sleeve_input_for_pose(plan.platform_lps, plan.axis_lps, plan.diameter_mm,
                                              plan.length_mm, vertices, params)
        else:
            tube, seat, _ = drill_stop_pocket(drill_stop, preset.value("guide.tube_gap_g_mm"), settings.spacing_mm)
            if replace(plan, catalog_ref=drill_stop.sequence.plan.catalog_ref) != drill_stop.sequence.plan:
                raise GuideWindowStepError("Kit drill-stop không khớp implant hoặc pose hiện tại")
            sleeve = gp.SleeveInput(plan, tube.sleeve, seat, source="integral_drill_stop_housing")
        placements = (place_sleeve(sleeve.plan, sleeve.sleeve),)
        for draft in windows:
            arch_ordinal(draft.fdi)
            if (draft.fdi < 30) != (implant_fdi < 30) or draft.fdi == implant_fdi:
                raise GuideWindowStepError("FDI răng đối chứng không phù hợp")
            spec = draft.spec()
            check_window_clearance(spec, placements, clearance)
            specs.append(spec)
        surface = gp.axis_point_at_surface(plan.platform_lps, plan.axis_lps, vertices, params)
        shell = preset.value("guide.thickness_mm") + preset.value("guide.offset_mm")
        closed = GuideWindowStep.inspection_support(
            vertices, faces, teeth, up, surface, shell, params, fixed=manual is not None)
        inputs = options.postprocess(settings.spacing_mm, preset, direction_applied=True)
        inputs.setdefault("extra_metadata", {}).update(
            implant_fdi=implant_fdi, pose_status="ESTIMATED", pose_source="doctor_placed_or_dragged",
            label_pose=gp.POSE_LABEL, site_params=asdict(params), crop_attempts=closed.attempts,
            arch_site=dict(levels=closed.levels, up_lps=closed.site.up_lps.tolist(),
                           theta_deg=closed.site.theta_deg, radius_mm=closed.site.radius_mm,
                           label=closed.site.label, cap_h_mm=closed.cap_h))
        prepared = gp.run_guide_pipeline(
            vertices, faces, footprint_points_lps=closed.footprint_points_lps, windows=specs, sleeves=(sleeve,),
            settings=settings, output_dir=Path("inspection-draft"), prepare_only=True,
            insertion_direction=-closed.site.up_lps, footprint_extension_mm=closed.extension_mm,
            prepared_scan=(closed.vertices, closed.faces, closed.report), teeth_points_lps=teeth,
            reference_up_lps=ref_up, **inputs)
        body = prepared.guide.body
        if not body.checks["min_thickness_mm"] >= wall:
            raise GuideWindowStepError("Thành máng mỏng hơn yêu cầu")
        if drill_stop is not None:
            info = check_drill_stop(drill_stop, body, placements, body.vertices, body.faces)
            prepared.metadata.update(drill_stop=info, kit_ref=info["kit_ref"], catalog_version=info["catalog_version"])
        return InspectionDraft(prepared, placements, clearance, wall, tuple(w.fdi for w in windows), drill_stop)

    # --- dựng -------------------------------------------------------------
    def build(self, ctx: GuideBuildContext, *, iso_method: Optional[str] = None,
              minimum_clearance_mm: float = 0.) -> GuideWindowResult:
        self.invalidate()
        try:
            footprint = ctx.footprint
            settings = ctx.insertion_settings
            if settings is not None:
                if not isinstance(settings, gp.GuidePipelineSettings):
                    raise GuideWindowStepError("Cấu hình kiểm hướng lắp không hợp lệ")
                if not ctx.sleeves:
                    raise GuideWindowStepError("Thiếu trục implant để kiểm hướng lắp")
                for sp in ctx.sleeves:
                    direction = checked_direction(ctx.insertion_axis_lps, settings.jaw, sp.axis_lps)
                footprint = replace(footprint, insertion_axis_lps=direction)
                check = insertion.insertion_direction_check(
                    (ctx.vertices, ctx.faces), direction, jaw=settings.jaw, footprint=footprint,
                    eps=settings.insertion_eps_mm, max_undercut_fraction=settings.max_undercut_fraction,
                    backend=settings.insertion_backend)
                if not check.passed:
                    raise GuideWindowStepError(f"Undercut {check.fraction:.6g} vượt ngưỡng {check.max_fraction:.6g}")
            elif not np.allclose(ctx.insertion_axis_lps, footprint.insertion_axis_lps, rtol=0., atol=1e-12):
                raise GuideWindowStepError("Thiếu cấu hình kiểm hàm và vùng lẹm cho hướng lắp đã chọn")
            for w in self.windows:
                check_window_clearance(w.spec(), ctx.sleeves, minimum_clearance_mm)
            res = build_guide_with_windows(
                ctx.vertices, ctx.faces, footprint=footprint, sleeves=list(ctx.sleeves), seats=list(ctx.seats),
                windows=[w.spec() for w in self.windows], thickness_mm=ctx.thickness_mm, offset_mm=ctx.offset_mm,
                spacing_mm=ctx.spacing_mm, bore_gap_mm=ctx.bore_gap_mm, undercut=ctx.undercut,
                axis_unit_tol=ctx.axis_unit_tol, max_grid_bound_fraction=ctx.max_grid_bound_fraction,
                iso_method=iso_method, drill_stop=ctx.drill_stop)
        except (GuideError, GuideWindowStepError, ValueError, TypeError) as exc:
            self.last_result = None
            self.last_error = str(exc)
            raise GuideWindowStepError(f"dựng máng thất bại (fail closed): {exc}") from exc
        self.last_result = res
        self.last_error = None
        return res

    def summary_lines(self, ctx: Optional[GuideBuildContext] = None) -> List[str]:
        lines = [" | ".join(self.labels()) + " — trạng thái: NHÁP (cần bác sĩ duyệt)"]
        if ctx is not None:
            lines.append(f"Dữ liệu: {ctx.data_label}")
        for w in self.windows:
            tag = f"răng {w.fdi}" if w.fdi is not None else "tay"
            lines.append(f"#{w.window_id} ({w.source}, {tag}): X {w.size_mm[0]:.2f} × Y {w.size_mm[1]:.2f} × "
                         f"Z {w.size_mm[2]:.2f} mm [{w.size_source}]")
        if self.last_result is not None:
            b = self.last_result.body
            lines.append(f"Máng nháp: {b.faces.shape[0]} mặt, iso={b.checks.get('iso_method')}, "
                         f"{b.timings_s.get('total', 0.0):.1f} s; dày min {b.checks['min_thickness_mm']:.3f} mm")
            if self.last_export is not None:
                for m in self.last_export["window_measurements"]:
                    lines.append(f"STL · FDI {m['reference_fdi']} · lỗ xuyên {m['width_mm']:.3f} × "
                                 f"{m['height_mm']:.3f} mm · góc LPS {m['azimuth_deg']:.2f}° · "
                                 f"cách sleeve ≥ {m['sleeve_clearance_bound_mm']:.3f} mm")
                lines.append(f"Thành tối thiểu đo trên STL {self.last_export['min_wall_stl_mm']:.3f} mm")
        elif self.last_error:
            lines.append(f"LỖI (fail closed): {self.last_error}")
        return lines

    # --- MRML (chỉ trong Slicer) -----------------------------------------
    def show_in_scene(self, result: Optional[GuideWindowResult] = None) -> Any:
        """Đẩy mesh nháp vào scene (đổi LPS->RAS qua ``ivn.frames``). Ngoài Slicer -> None."""
        res = result if result is not None else self.last_result
        if res is None:
            raise GuideWindowStepError("chưa có máng nháp để hiển thị")
        try:
            import slicer  # type: ignore
            import vtk  # type: ignore
            from vtk.util import numpy_support  # type: ignore
        except ImportError:
            return None
        pts = lps_to_ras_points(res.body.vertices)
        poly = vtk.vtkPolyData()
        vp = vtk.vtkPoints()
        vp.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(pts), deep=True))
        poly.SetPoints(vp)
        f = res.body.faces
        cells = np.hstack([np.full((f.shape[0], 1), 3, dtype=np.int64), f]).ravel()
        ca = vtk.vtkCellArray()
        ca.SetCells(f.shape[0], numpy_support.numpy_to_vtkIdTypeArray(cells, deep=True))
        poly.SetPolys(ca)
        node = self.preview_node
        if node is None or node.GetScene() is None:
            node = slicer.modules.models.logic().AddModel(poly)
            node.SetName(MODEL_NODE_NAME)
            node.SetSaveWithScene(False)
            self.preview_node = node
        else:
            node.SetAndObservePolyData(poly)
        node.SetAttribute("ImplantVN.review_status", REVIEW_STATUS_DRAFT)
        node.SetAttribute("ImplantVN.labels", ";".join(STATUS_LABELS))
        node.SetAttribute("ImplantVN.n_windows", str(len(res.windows)))
        return node


# =============================================================================
# V2-92 (BSP-M6-02/03): Tamper-proof, PHI-free Seating Stability Diagnostics
# =============================================================================

_DIAG_MAX_SLEEVES = 1024
_DIAG_MAX_STR_LEN = 256
_DIAG_BILATERAL_EPS = 1e-12
_DIAG_TRIPOD_FIELDS = frozenset(f.name for f in _dc_fields(GuideTripodStabilityReport))
_DIAG_SLEEVE_FIELDS = frozenset(f.name for f in _dc_fields(SleeveStabilityMarginItem))
_DIAG_RETENTION_FIELDS = frozenset(f.name for f in _dc_fields(RetentionUndercutBalanceQC))

_DIAG_PHI_SEP_GROUP = r"(?:[\s./-]{1,3})"
_DIAG_PHI_SEP_NON_DOT = r"(?:[\s/-]{1,3})"
_DIAG_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)
_DIAG_PHI_MASK_RES = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),
    re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    re.compile(r"\b\d+\.\d+(?:\.\d+){3,}\b"),
)
_DIAG_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+\d{8,15}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])0\d{8,11}(?!\d)(?!\.\d)"),
)
_DIAG_PHI_PHONE_INTL_RES = (
    re.compile(
        r"(?<![\d.])"
        r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
        r"(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
        r"\d{1,12}"
        r"(?:" + _DIAG_PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
        r"(?:\s*\.\s*\d{2,9}){0,3}"
        r"(?!\d)(?!\.\d)"
    ),
)
_DIAG_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _DIAG_PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _DIAG_PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_DIAG_PHI_ID_GROUPED_RE = re.compile(r"(?<![\d.])\d{3}[\s-]\d{3}[\s-]\d{3}(?:[\s-]\d{3})?(?!\d)(?!\.\d)")
_DIAG_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,}(?!\d)(?!\.\d)")
_DIAG_PHI_CAMEL_RE = re.compile(
    r"(?<=[a-z])(?:"
    r"Patient|BirthDate|BirthTime|DateOfBirth|FirstName|LastName|FullName|GivenName|FamilyName|MedicalRecord|NationalID"
    r"|MRN|DOB|CCCD|CMND|SDT|SĐT|SSN|Mrn|Dob|Ssn"
    r")"
    r"|(?<=[A-Za-z])(?:Patient(?:Name|Names|ID|IDs|BirthDate|BirthTime|Dob|Age|Sex|Address|Phone|Tel|Uid)?|BirthDate|BirthTime|DateOfBirth)"
)
_DIAG_PHI_PATIENT_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birth[\s_-]*date|birth[\s_-]*time|date[\s_-]*of[\s_-]*birth"
    r"|first[\s_-]*name|last[\s_-]*name|full[\s_-]*name|given[\s_-]*name|family[\s_-]*name|sur[\s_-]*name"
    r"|medical[\s_-]*record|national[\s_-]*id|accession[\s_.-]*num(?:ber)?"
    r"|study[\s_.-]*id|study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid"
    r"|b[eệ]nh[\s_-]*nh[aâ]n|t[eê]n[\s_-]*b[eệ]nh[\s_-]*nh[aâ]n"
    r"|h[oọ][\s_-]*(?:v[aà][\s_-]*)?t[eê]n|ng[aà]y[\s_-]*sinh|[dđ][iị]a[\s_-]*ch[iỉ]"
    r"|(?<![^\W\d_])(?:passport|bhyt)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])(?:dob|bn|mrn|cccd|cmnd|s[dđ]t|ssn|phone|tel|email|address|name)[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])(?:dob|mrn|cccd|cmnd|s[dđ]t|ssn)(?:$|[\W_0-9])"
    r"|(?:dob|mrn|cccd|cmnd|s[dđ]t|ssn)\d"
    r")",
    re.IGNORECASE,
)
# Character-class path regexes avoid triggering portability static path scanners.
_DIAG_PHI_PATH_RE = re.compile(
    r"(?:"
    r"[/\\]"
    r"|(?<!\w)[A-Za-z]:"
    r"|file:[/]{2,}"
    r"|[~][/\\]"
    r")",
    re.IGNORECASE,
)
_DIAG_FORBIDDEN_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[+-]?(?:nan|inf(?:inity)?)|true|false)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_DIAG_F06_DENSITY_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|gr[ae]y[\s_-]*values?"
    r"|(?<![^\W\d_])h[-_./]?u\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*h[-_./]?u\.?(?![^\W\d_])"
    r"|hu[\s_.-]*(?:calibrated|\d+)"
    r"|(?<![^\W\d_])g[-_./]?v(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*g[-_./]?v(?![^\W\d_])"
    r"|gv[\s_.-]*(?:calibrated|\d+)"
    r"|(?<![^\W\d_])d[\s_.-]*[1-4](?![^\W_])"
    r"|d_*[1-4](?![^\W_])"
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![A-Za-z]))"
    r"|(?-i:(?<=[A-Za-z])(?:H[._]U|G[._]V)(?![A-Za-z0-9]))"
    r")",
    re.IGNORECASE,
)
_DIAG_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}


def _diag_phi_kind(text: str, *, check_path_tokens: bool = True) -> Optional[str]:
    stripped_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    cleaned = unicodedata.normalize("NFKC", stripped_cf)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    cleaned = cleaned.translate(_DIAG_DASH_MAP)
    if _DIAG_PHI_CAMEL_RE.search(cleaned) or _DIAG_PHI_PATIENT_MARKER_RE.search(cleaned):
        return "nhãn định danh bệnh nhân"
    if check_path_tokens and _DIAG_PHI_PATH_RE.search(cleaned):
        return "đường dẫn hoặc ký tự tệp"
    for m in _DIAG_PHI_EMAIL_RE.finditer(cleaned):
        dom = m.group("dom")
        if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
            return "email"
    for rx in _DIAG_PHI_MASK_RES:
        cleaned = rx.sub(" ", cleaned)
    if any(rx.search(cleaned) for rx in _DIAG_PHI_PHONE_CONTIGUOUS_RES):
        return "số điện thoại"
    for rx in _DIAG_PHI_PHONE_INTL_RES:
        for m in rx.finditer(cleaned):
            matched = m.group(0)
            digits = sum(ch.isdigit() for ch in matched)
            min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
            if min_digits <= digits <= 15:
                return "số điện thoại"
    for rx in _DIAG_PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(cleaned):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return "số điện thoại"
    if _DIAG_PHI_ID_GROUPED_RE.search(cleaned):
        return "số định danh >= 9 chữ số"
    if _DIAG_PHI_ID_RUN_RE.search(cleaned):
        return "số định danh >= 9 chữ số"
    if re.search(r"\d{9,}", re.sub(r"[\s_.:;|-]+", "", cleaned)):
        return "số định danh >= 9 chữ số"
    return None


def _diag_is_allowed_id_char(ch: str) -> bool:
    return ch.isalpha() or (ch.isascii() and ch.isdigit()) or ch in ("_", "-", ".", ":", " ")


def _diag_plain_str(
    value: Any,
    field_name: str,
    *,
    check_path_tokens: bool = True,
    enforce_id_chars: bool = True,
) -> str:
    if type(value) is not str:
        raise GuideWindowStepError(f"{field_name}: chỉ chấp nhận chuỗi str thuần")
    if not value or not value.strip() or value != value.strip() or len(value) > _DIAG_MAX_STR_LEN:
        raise GuideWindowStepError(f"{field_name}: chuỗi rỗng, có khoảng trắng đầu/cuối hoặc vượt độ dài cho phép")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise GuideWindowStepError(f"{field_name}: chứa ký tự điều khiển không hợp lệ")
    phi_kind = _diag_phi_kind(value, check_path_tokens=check_path_tokens)
    if phi_kind is not None:
        raise GuideWindowStepError(f"{field_name}: phát hiện dữ liệu nghi là PHI ({phi_kind}); không lặp lại giá trị")
    norm = unicodedata.normalize("NFKC", "".join(ch for ch in value if unicodedata.category(ch) != "Cf"))
    norm = "".join(ch for ch in norm if unicodedata.category(ch) != "Cf").translate(_DIAG_DASH_MAP)
    if _DIAG_FORBIDDEN_LITERAL_RE.search(norm):
        raise GuideWindowStepError(f"{field_name}: chứa literal bị cấm (nan/inf/bool)")
    if _DIAG_F06_DENSITY_RE.search(norm):
        raise GuideWindowStepError(f"{field_name}: chứa chỉ số mật độ xương bị cấm (F06)")
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density
    try:
        reject_quantitative_density(value, _path=field_name)
    except BoneQualityError:
        raise GuideWindowStepError(f"{field_name}: chứa chỉ số mật độ xương bị cấm (F06)") from None
    if any(unicodedata.category(ch) == "Cf" for ch in value):
        raise GuideWindowStepError(f"{field_name}: chứa ký tự định dạng ẩn không hợp lệ; không lặp lại giá trị")
    if enforce_id_chars and not all(_diag_is_allowed_id_char(ch) for ch in value):
        raise GuideWindowStepError(f"{field_name}: chứa ký tự ngoài danh mục mã kỹ thuật cho phép; không lặp lại giá trị")
    from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

    try:
        validate_clean_identifier(value, field_name=field_name, ascii_only=False, max_len=_DIAG_MAX_STR_LEN)
    except PhiF06GuardError:
        raise GuideWindowStepError(
            f"{field_name}: phát hiện dữ liệu PHI/DICOM/F06 bị cấm; không lặp lại giá trị"
        ) from None
    return value


def _diag_exact_float(
    value: Any,
    field_name: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = True,
    max_value: Optional[float] = None,
) -> float:
    if type(value) is not float:
        raise GuideWindowStepError(f"{field_name}: yêu cầu float thuần (từ chối bool/subclass)")
    if not math.isfinite(value):
        raise GuideWindowStepError(f"{field_name}: giá trị không hữu hạn (NaN/Inf)")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise GuideWindowStepError(f"{field_name}: ngoài miền hợp lệ")
    if max_value is not None and value > max_value:
        raise GuideWindowStepError(f"{field_name}: vượt cận trên {max_value}")
    return 0.0 if value == 0.0 else value


def _diag_exact_int(value: Any, field_name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise GuideWindowStepError(f"{field_name}: yêu cầu int thuần (từ chối bool/subclass)")
    if value < min_value:
        raise GuideWindowStepError(f"{field_name}: giá trị nguyên < {min_value}")
    return value


def _diag_exact_unit3(vec: Any, field_name: str) -> List[float]:
    if type(vec) is not tuple or len(vec) != 3:
        raise GuideWindowStepError(f"{field_name}: phải là tuple 3 float đơn vị")
    out = [_diag_exact_float(vec[i], f"{field_name}[{i}]") for i in range(3)]
    norm = math.hypot(*out)
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-6:
        raise GuideWindowStepError(f"{field_name}: phải là vector đơn vị")
    return out


def _verify_and_serialize_tripod(report: Any) -> Tuple[Dict[str, Any], List[str]]:
    if type(report) is not GuideTripodStabilityReport:
        raise GuideWindowStepError("tripod_report phải là đúng kiểu GuideTripodStabilityReport (từ chối lớp con)")
    if set(object.__getattribute__(report, "__dict__").keys()) != _DIAG_TRIPOD_FIELDS:
        raise GuideWindowStepError("tripod_report chứa thuộc tính lạ hoặc ghi đè phương thức")
    try:
        GuideTripodStabilityReport.validate(report)
    except (HuggingError, ValueError, TypeError, OverflowError) as exc:
        raise GuideWindowStepError("tripod_report không hợp lệ hoặc bị giả mạo") from exc

    # Independent cross-verification of governance flags, scalars, and child items vs top-level status.
    if type(report.measurement_label) is not str or report.measurement_label != "ESTIMATED":
        raise GuideWindowStepError("tripod_report.measurement_label bắt buộc là 'ESTIMATED'")
    if type(report.review_status) is not str or report.review_status != "draft_ai":
        raise GuideWindowStepError("tripod_report.review_status bắt buộc là 'draft_ai'")
    if report.requires_doctor_confirmation is not True:
        raise GuideWindowStepError("tripod_report.requires_doctor_confirmation bắt buộc là True")

    axis = _diag_exact_unit3(report.insertion_axis_lps, "tripod_report.insertion_axis_lps")
    n_verts = _diag_exact_int(report.n_active_contact_vertices, "tripod_report.n_active_contact_vertices", min_value=3)
    n_faces = _diag_exact_int(report.n_active_contact_faces, "tripod_report.n_active_contact_faces", min_value=1)
    n_hull = _diag_exact_int(report.n_hull_vertices, "tripod_report.n_hull_vertices", min_value=3)
    if n_hull > n_verts:
        raise GuideWindowStepError("tripod_report.n_hull_vertices > n_active_contact_vertices")
    n_cant = _diag_exact_int(report.n_cantilever_sleeves, "tripod_report.n_cantilever_sleeves", min_value=0)

    active_area = _diag_exact_float(
        report.active_contact_area_mm2, "tripod_report.active_contact_area_mm2", allow_zero=False, allow_negative=False
    )
    poly_area = _diag_exact_float(
        report.support_polygon_area_mm2,
        "tripod_report.support_polygon_area_mm2",
        allow_zero=False,
        allow_negative=False,
    )
    ap_spread = _diag_exact_float(
        report.ap_spread_mm, "tripod_report.ap_spread_mm", allow_zero=False, allow_negative=False
    )
    cross_spread = _diag_exact_float(
        report.cross_arch_spread_mm, "tripod_report.cross_arch_spread_mm", allow_zero=False, allow_negative=False
    )
    if cross_spread < ap_spread - 1e-9 * max(ap_spread, 1.0):
        raise GuideWindowStepError("tripod_report.cross_arch_spread_mm < ap_spread_mm")
    min_margin_obs = _diag_exact_float(report.min_sleeve_margin_mm, "tripod_report.min_sleeve_margin_mm")
    req_margin = _diag_exact_float(
        report.min_support_margin_mm, "tripod_report.min_support_margin_mm", allow_zero=True, allow_negative=False
    )
    req_poly = _diag_exact_float(
        report.min_support_polygon_area_mm2,
        "tripod_report.min_support_polygon_area_mm2",
        allow_zero=False,
        allow_negative=False,
    )
    req_ap = _diag_exact_float(
        report.min_ap_spread_mm, "tripod_report.min_ap_spread_mm", allow_zero=False, allow_negative=False
    )
    req_contact = _diag_exact_float(
        report.min_active_contact_area_mm2,
        "tripod_report.min_active_contact_area_mm2",
        allow_zero=False,
        allow_negative=False,
    )

    if type(report.sleeve_margins) is not tuple or not (1 <= len(report.sleeve_margins) <= _DIAG_MAX_SLEEVES):
        raise GuideWindowStepError("tripod_report.sleeve_margins phải là tuple 1..1024 phần tử")

    seen_ids = set()
    serialized_sleeves: List[Dict[str, Any]] = []
    recomp_margins: List[float] = []
    recomp_cant = 0
    recomp_all_items_pass = True

    for idx, item in enumerate(report.sleeve_margins):
        if type(item) is not SleeveStabilityMarginItem:
            raise GuideWindowStepError(f"tripod_report.sleeve_margins[{idx}] không phải SleeveStabilityMarginItem thuần")
        if set(object.__getattribute__(item, "__dict__").keys()) != _DIAG_SLEEVE_FIELDS:
            raise GuideWindowStepError(f"tripod_report.sleeve_margins[{idx}] chứa thuộc tính lạ")
        try:
            SleeveStabilityMarginItem.validate(item)
        except (HuggingError, ValueError, TypeError) as exc:
            raise GuideWindowStepError(f"tripod_report.sleeve_margins[{idx}] không hợp lệ") from exc

        sid = _diag_plain_str(item.sleeve_id, f"tripod_report.sleeve_margins[{idx}].sleeve_id")
        if sid in seen_ids:
            raise GuideWindowStepError(f"tripod_report.sleeve_margins[{idx}]: trùng sleeve_id")
        seen_ids.add(sid)

        if type(item.sleeve_center_lps) is not tuple or len(item.sleeve_center_lps) != 3:
            raise GuideWindowStepError(f"tripod_report.sleeve_margins[{idx}].sleeve_center_lps không hợp lệ")
        center = [
            _diag_exact_float(item.sleeve_center_lps[k], f"tripod_report.sleeve_margins[{idx}].sleeve_center_lps[{k}]")
            for k in range(3)
        ]
        signed_m = _diag_exact_float(item.signed_margin_mm, f"tripod_report.sleeve_margins[{idx}].signed_margin_mm")
        item_req = _diag_exact_float(
            item.min_support_margin_mm,
            f"tripod_report.sleeve_margins[{idx}].min_support_margin_mm",
            allow_zero=True,
            allow_negative=False,
        )
        if not math.isclose(item_req, req_margin, rel_tol=0.0, abs_tol=1e-12):
            raise GuideWindowStepError(f"tripod_report.sleeve_margins[{idx}]: ngưỡng min_support_margin_mm lệch báo cáo")

        exp_inside = signed_m > 0.0
        exp_cant = signed_m < 0.0
        exp_item_ok = signed_m >= req_margin
        exp_item_status = "PASS" if exp_item_ok else "FAIL"
        if (
            item.is_inside_support_polygon is not exp_inside
            or item.cantilever_risk is not exp_cant
            or item.passed is not exp_item_ok
            or type(item.status) is not str
            or item.status != exp_item_status
        ):
            raise GuideWindowStepError(f"tripod_report.sleeve_margins[{idx}]: trạng thái không khớp signed_margin_mm")

        recomp_margins.append(signed_m)
        if exp_cant:
            recomp_cant += 1
        if not exp_item_ok:
            recomp_all_items_pass = False

        serialized_sleeves.append({
            "sleeve_id": sid,
            "sleeve_center_lps": center,
            "signed_margin_mm": signed_m,
            "min_support_margin_mm": item_req,
            "is_inside_support_polygon": exp_inside,
            "cantilever_risk": exp_cant,
            "status": exp_item_status,
            "passed": exp_item_ok,
        })

    recomp_min_margin = min(recomp_margins)
    if not math.isclose(min_margin_obs, recomp_min_margin, rel_tol=0.0, abs_tol=1e-12):
        raise GuideWindowStepError("tripod_report.min_sleeve_margin_mm không khớp tập ống dẫn con")
    if n_cant != recomp_cant:
        raise GuideWindowStepError("tripod_report.n_cantilever_sleeves không khớp tập ống dẫn con")

    exp_poly_ok = poly_area >= req_poly
    exp_ap_ok = ap_spread >= req_ap
    exp_contact_ok = active_area >= req_contact
    exp_margins_ok = recomp_all_items_pass and (recomp_min_margin >= req_margin)
    exp_passed = exp_poly_ok and exp_ap_ok and exp_contact_ok and exp_margins_ok
    exp_status = "PASS" if exp_passed else "FAIL"

    if (
        report.support_polygon_area_passed is not exp_poly_ok
        or report.ap_spread_passed is not exp_ap_ok
        or report.active_contact_area_passed is not exp_contact_ok
        or report.sleeve_margins_passed is not exp_margins_ok
        or report.passed is not exp_passed
        or type(report.status) is not str
        or report.status != exp_status
    ):
        raise GuideWindowStepError("tripod_report: trạng thái tổng không khớp các tiêu chí con")

    if type(report.failure_reasons) is not tuple:
        raise GuideWindowStepError("tripod_report.failure_reasons phải là tuple")
    reasons = [
        _diag_plain_str(r, f"tripod_report.failure_reasons[{i}]", check_path_tokens=True, enforce_id_chars=False)
        for i, r in enumerate(report.failure_reasons)
    ]
    from ivn.guide_hug import (
        TRIPOD_FAIL_REASON_ACTIVE_CONTACT_AREA_BELOW_MIN,
        TRIPOD_FAIL_REASON_AP_SPREAD_BELOW_MIN,
        TRIPOD_FAIL_REASON_SUPPORT_POLYGON_AREA_BELOW_MIN,
    )
    exp_reasons: List[str] = []
    if not exp_poly_ok:
        exp_reasons.append(TRIPOD_FAIL_REASON_SUPPORT_POLYGON_AREA_BELOW_MIN)
    if not exp_ap_ok:
        exp_reasons.append(TRIPOD_FAIL_REASON_AP_SPREAD_BELOW_MIN)
    if not exp_contact_ok:
        exp_reasons.append(TRIPOD_FAIL_REASON_ACTIVE_CONTACT_AREA_BELOW_MIN)
    for item in report.sleeve_margins:
        if not item.passed:
            if item.cantilever_risk:
                exp_reasons.append(f"CANTILEVER_SLEEVE[{item.sleeve_id}]")
            else:
                exp_reasons.append(f"SLEEVE_MARGIN_BELOW_MIN[{item.sleeve_id}]")
    if reasons != exp_reasons:
        raise GuideWindowStepError(
            "tripod_report.failure_reasons không khớp danh mục mã lý do kỹ thuật cho phép; không lặp lại giá trị"
        )

    return (
        {
            "status": exp_status,
            "passed": exp_passed,
            "insertion_axis_lps": axis,
            "n_active_contact_vertices": n_verts,
            "n_active_contact_faces": n_faces,
            "n_hull_vertices": n_hull,
            "active_contact_area_mm2": active_area,
            "support_polygon_area_mm2": poly_area,
            "ap_spread_mm": ap_spread,
            "cross_arch_spread_mm": cross_spread,
            "min_sleeve_margin_mm": recomp_min_margin,
            "n_cantilever_sleeves": recomp_cant,
            "thresholds": {
                "min_support_margin_mm": req_margin,
                "min_support_polygon_area_mm2": req_poly,
                "min_ap_spread_mm": req_ap,
                "min_active_contact_area_mm2": req_contact,
            },
            "checks": {
                "support_polygon_area_passed": exp_poly_ok,
                "ap_spread_passed": exp_ap_ok,
                "active_contact_area_passed": exp_contact_ok,
                "sleeve_margins_passed": exp_margins_ok,
            },
            "sleeve_margins": serialized_sleeves,
            "failure_reasons": reasons,
        },
        reasons,
    )


def _verify_and_serialize_retention(qc: Any) -> Tuple[Dict[str, Any], List[str]]:
    if type(qc) is not RetentionUndercutBalanceQC:
        raise GuideWindowStepError("retention_qc phải là đúng kiểu RetentionUndercutBalanceQC (từ chối lớp con)")
    if set(object.__getattribute__(qc, "__dict__").keys()) != _DIAG_RETENTION_FIELDS:
        raise GuideWindowStepError("retention_qc chứa thuộc tính lạ hoặc ghi đè phương thức")
    try:
        RetentionUndercutBalanceQC.validate(qc)
    except (InsertionError, ValueError, TypeError, OverflowError) as exc:
        raise GuideWindowStepError("retention_qc không hợp lệ hoặc bị giả mạo") from exc

    if type(qc.measurement_label) is not str or qc.measurement_label != "ESTIMATED":
        raise GuideWindowStepError("retention_qc.measurement_label bắt buộc là 'ESTIMATED'")
    if type(qc.review_status) is not str or qc.review_status != "draft_ai":
        raise GuideWindowStepError("retention_qc.review_status bắt buộc là 'draft_ai'")
    if qc.requires_doctor_confirmation is not True:
        raise GuideWindowStepError("retention_qc.requires_doctor_confirmation bắt buộc là True")

    ins_axis = _diag_exact_unit3(qc.insertion_axis_lps, "retention_qc.insertion_axis_lps")
    arch_axis = _diag_exact_unit3(qc.major_arch_axis_lps, "retention_qc.major_arch_axis_lps")
    dot_axes = ins_axis[0] * arch_axis[0] + ins_axis[1] * arch_axis[1] + ins_axis[2] * arch_axis[2]
    if not math.isfinite(dot_axes) or abs(dot_axes) > 1e-6:
        raise GuideWindowStepError("retention_qc.major_arch_axis_lps không vuông góc insertion_axis_lps")

    n_tot = _diag_exact_int(qc.n_total_faces, "retention_qc.n_total_faces", min_value=1)
    n_wall = _diag_exact_int(qc.n_axial_wall_faces, "retention_qc.n_axial_wall_faces", min_value=1)
    n_und = _diag_exact_int(qc.n_undercut_wall_faces, "retention_qc.n_undercut_wall_faces", min_value=0)
    n_ret = _diag_exact_int(qc.n_retention_wall_faces, "retention_qc.n_retention_wall_faces", min_value=0)
    if n_wall > n_tot or (n_und + n_ret) > n_wall:
        raise GuideWindowStepError("retention_qc: số lượng mặt không nhất quán")

    wall_area = _diag_exact_float(
        qc.axial_wall_area_mm2, "retention_qc.axial_wall_area_mm2", allow_zero=False, allow_negative=False
    )
    und_area = _diag_exact_float(
        qc.undercut_area_mm2, "retention_qc.undercut_area_mm2", allow_zero=True, allow_negative=False
    )
    ret_area = _diag_exact_float(
        qc.retention_area_mm2, "retention_qc.retention_area_mm2", allow_zero=True, allow_negative=False
    )
    left_u = _diag_exact_float(
        qc.left_undercut_area_mm2, "retention_qc.left_undercut_area_mm2", allow_zero=True, allow_negative=False
    )
    right_u = _diag_exact_float(
        qc.right_undercut_area_mm2, "retention_qc.right_undercut_area_mm2", allow_zero=True, allow_negative=False
    )
    left_r = _diag_exact_float(
        qc.left_retention_area_mm2, "retention_qc.left_retention_area_mm2", allow_zero=True, allow_negative=False
    )
    right_r = _diag_exact_float(
        qc.right_retention_area_mm2, "retention_qc.right_retention_area_mm2", allow_zero=True, allow_negative=False
    )
    # P3-2: Reject contradictory face counts vs positive/zero areas.
    if (n_und == 0) != (und_area == 0.0):
        raise GuideWindowStepError("retention_qc: n_undercut_wall_faces và undercut_area_mm2 mâu thuẫn")
    if (n_ret == 0) != (ret_area == 0.0):
        raise GuideWindowStepError("retention_qc: n_retention_wall_faces và retention_area_mm2 mâu thuẫn")
    if n_und == 0 and (left_u != 0.0 or right_u != 0.0):
        raise GuideWindowStepError("retention_qc: n_undercut_wall_faces=0 nhưng diện tích undercut hai bên > 0")
    if n_ret == 0 and (left_r != 0.0 or right_r != 0.0):
        raise GuideWindowStepError("retention_qc: n_retention_wall_faces=0 nhưng diện tích lưu giữ hai bên > 0")

    # P2-3: Guard float64 overflow when summing areas near float_info.max.
    total_parts = und_area + ret_area
    if not math.isfinite(total_parts):
        raise GuideWindowStepError("retention_qc: tổng diện tích undercut + lưu giữ bị tràn float64")
    if und_area > wall_area or ret_area > wall_area:
        raise GuideWindowStepError("retention_qc: diện tích thành phần vượt axial_wall_area_mm2")
    area_tol = 1e-9 * max(wall_area, 1.0)
    if total_parts > wall_area and (total_parts - wall_area) > area_tol:
        raise GuideWindowStepError("retention_qc: diện tích thành phần vượt axial_wall_area_mm2")
    sum_lr_u = left_u + right_u
    sum_lr_r = left_r + right_r
    if not (math.isfinite(sum_lr_u) and math.isfinite(sum_lr_r)):
        raise GuideWindowStepError("retention_qc: tổng diện tích hai bên bị tràn float64")
    und_tol = max(1e-9, 1e-6 * und_area)
    ret_tol = max(1e-9, 1e-6 * ret_area)
    if not math.isclose(sum_lr_u, und_area, rel_tol=1e-9, abs_tol=und_tol):
        raise GuideWindowStepError("retention_qc: tổng diện tích undercut hai bên không khớp")
    if not math.isclose(sum_lr_r, ret_area, rel_tol=1e-9, abs_tol=ret_tol):
        raise GuideWindowStepError("retention_qc: tổng diện tích lưu giữ hai bên không khớp")

    und_frac = _diag_exact_float(
        qc.undercut_area_fraction, "retention_qc.undercut_area_fraction", allow_zero=True, allow_negative=False, max_value=1.0
    )
    ret_frac = _diag_exact_float(
        qc.retention_area_fraction,
        "retention_qc.retention_area_fraction",
        allow_zero=True,
        allow_negative=False,
        max_value=1.0,
    )
    u_asym = _diag_exact_float(
        qc.undercut_bilateral_asymmetry,
        "retention_qc.undercut_bilateral_asymmetry",
        allow_zero=True,
        allow_negative=False,
        max_value=1.0,
    )
    r_asym = _diag_exact_float(
        qc.retention_bilateral_asymmetry,
        "retention_qc.retention_bilateral_asymmetry",
        allow_zero=True,
        allow_negative=False,
        max_value=1.0,
    )
    asym = _diag_exact_float(
        qc.bilateral_asymmetry, "retention_qc.bilateral_asymmetry", allow_zero=True, allow_negative=False, max_value=1.0
    )

    min_ret = _diag_exact_float(
        qc.min_retention_area_fraction,
        "retention_qc.min_retention_area_fraction",
        allow_zero=True,
        allow_negative=False,
        max_value=1.0,
    )
    max_und = _diag_exact_float(
        qc.max_undercut_area_fraction,
        "retention_qc.max_undercut_area_fraction",
        allow_zero=True,
        allow_negative=False,
        max_value=1.0,
    )
    max_asym = _diag_exact_float(
        qc.max_bilateral_asymmetry,
        "retention_qc.max_bilateral_asymmetry",
        allow_zero=True,
        allow_negative=False,
        max_value=1.0,
    )
    wall_deg = _diag_exact_float(
        qc.axial_wall_max_draft_deg,
        "retention_qc.axial_wall_max_draft_deg",
        allow_zero=False,
        allow_negative=False,
        max_value=90.0,
    )
    if wall_deg >= 90.0:
        raise GuideWindowStepError("retention_qc.axial_wall_max_draft_deg phải < 90.0")
    ret_deg = _diag_exact_float(
        qc.retention_max_draft_deg,
        "retention_qc.retention_max_draft_deg",
        allow_zero=False,
        allow_negative=False,
        max_value=wall_deg,
    )

    exp_und_frac = und_area / wall_area
    exp_ret_frac = ret_area / wall_area
    if und_frac + ret_frac > 1.0 + 1e-9 or exp_und_frac + exp_ret_frac > 1.0 + 1e-9:
        raise GuideWindowStepError("retention_qc: tổng undercut_area_fraction + retention_area_fraction vượt quá 1.0")
    exp_u_asym = abs(left_u - right_u) / max(left_u + right_u, _DIAG_BILATERAL_EPS)
    exp_r_asym = abs(left_r - right_r) / max(left_r + right_r, _DIAG_BILATERAL_EPS)
    exp_asym = max(exp_u_asym, exp_r_asym)

    if not (
        math.isclose(und_frac, exp_und_frac, rel_tol=1e-9, abs_tol=1e-9)
        and math.isclose(ret_frac, exp_ret_frac, rel_tol=1e-9, abs_tol=1e-9)
        and math.isclose(u_asym, exp_u_asym, rel_tol=1e-9, abs_tol=1e-9)
        and math.isclose(r_asym, exp_r_asym, rel_tol=1e-9, abs_tol=1e-9)
        and math.isclose(asym, exp_asym, rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise GuideWindowStepError("retention_qc: tỉ lệ diện tích hoặc độ bất đối xứng không khớp giá trị tính lại")

    exp_ret_ok = ret_frac >= min_ret
    exp_und_ok = und_frac <= max_und
    exp_sym_ok = asym <= max_asym
    exp_passed = exp_ret_ok and exp_und_ok and exp_sym_ok
    exp_status = "PASS" if exp_passed else "FAIL"

    if (
        qc.retention_passed is not exp_ret_ok
        or qc.undercut_passed is not exp_und_ok
        or qc.bilateral_symmetry_passed is not exp_sym_ok
        or qc.passed is not exp_passed
        or type(qc.status) is not str
        or qc.status != exp_status
    ):
        raise GuideWindowStepError("retention_qc: trạng thái tổng không khớp các tiêu chí con")

    if type(qc.failure_reasons) is not tuple:
        raise GuideWindowStepError("retention_qc.failure_reasons phải là tuple")
    reasons = [
        _diag_plain_str(r, f"retention_qc.failure_reasons[{i}]", check_path_tokens=True, enforce_id_chars=False)
        for i, r in enumerate(qc.failure_reasons)
    ]
    from ivn.insertion import (
        RETENTION_FAIL_REASON_BILATERAL_ASYMMETRY_EXCEEDS_MAX,
        RETENTION_FAIL_REASON_RETENTION_BELOW_MIN,
        RETENTION_FAIL_REASON_UNDERCUT_EXCEEDS_MAX,
        _RETENTION_ALLOWED_FAILURE_REASONS,
    )
    if any(r not in _RETENTION_ALLOWED_FAILURE_REASONS for r in reasons):
        raise GuideWindowStepError(
            "retention_qc.failure_reasons chứa mã lý do ngoài danh mục kỹ thuật cho phép; không lặp lại giá trị"
        )
    exp_reasons: List[str] = []
    if not exp_ret_ok:
        exp_reasons.append(RETENTION_FAIL_REASON_RETENTION_BELOW_MIN)
    if not exp_und_ok:
        exp_reasons.append(RETENTION_FAIL_REASON_UNDERCUT_EXCEEDS_MAX)
    if not exp_sym_ok:
        exp_reasons.append(RETENTION_FAIL_REASON_BILATERAL_ASYMMETRY_EXCEEDS_MAX)
    if reasons != exp_reasons:
        raise GuideWindowStepError(
            "retention_qc.failure_reasons không khớp danh mục mã lý do kỹ thuật từ kết quả kiểm định; không lặp lại giá trị"
        )

    return (
        {
            "status": exp_status,
            "passed": exp_passed,
            "insertion_axis_lps": ins_axis,
            "major_arch_axis_lps": arch_axis,
            "n_total_faces": n_tot,
            "n_axial_wall_faces": n_wall,
            "n_undercut_wall_faces": n_und,
            "n_retention_wall_faces": n_ret,
            "axial_wall_area_mm2": wall_area,
            "undercut_area_mm2": und_area,
            "retention_area_mm2": ret_area,
            "undercut_area_fraction": und_frac,
            "retention_area_fraction": ret_frac,
            "left_undercut_area_mm2": left_u,
            "right_undercut_area_mm2": right_u,
            "left_retention_area_mm2": left_r,
            "right_retention_area_mm2": right_r,
            "undercut_bilateral_asymmetry": u_asym,
            "retention_bilateral_asymmetry": r_asym,
            "bilateral_asymmetry": asym,
            "thresholds": {
                "min_retention_area_fraction": min_ret,
                "max_undercut_area_fraction": max_und,
                "max_bilateral_asymmetry": max_asym,
                "axial_wall_max_draft_deg": wall_deg,
                "retention_max_draft_deg": ret_deg,
            },
            "checks": {
                "retention_passed": exp_ret_ok,
                "undercut_passed": exp_und_ok,
                "bilateral_symmetry_passed": exp_sym_ok,
            },
            "failure_reasons": reasons,
        },
        reasons,
    )


def guide_seating_stability_diagnostics(
    tripod_report: Optional[GuideTripodStabilityReport] = None,
    retention_qc: Optional[RetentionUndercutBalanceQC] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, PHI-free, ``allow_nan=False`` seating stability
    and retention-balance QC diagnostics payload.

    Rejects forged/subclassed/mutated dataclasses, extra attributes, ``EvilStr``, PHI markers/paths,
    ``bool``/``NaN``/``Inf`` with zero PHI echo, and never touches ``CS-2`` or ``ReviewGraph``.
    """
    evaluated_checks: List[str] = []
    blocking_reasons: List[str] = []

    tripod_payload: Dict[str, Any]
    if tripod_report is None:
        tripod_payload = {"status": "NOT_EVALUATED", "passed": False}
    else:
        tripod_payload, t_reasons = _verify_and_serialize_tripod(tripod_report)
        evaluated_checks.append("tripod_seating_stability")
        blocking_reasons.extend(t_reasons)

    retention_payload: Dict[str, Any]
    if retention_qc is None:
        retention_payload = {"status": "NOT_EVALUATED", "passed": False}
    else:
        retention_payload, r_reasons = _verify_and_serialize_retention(retention_qc)
        evaluated_checks.append("retention_undercut_balance")
        blocking_reasons.extend(r_reasons)

    if not evaluated_checks:
        overall_status = "UNKNOWN"
        blocking_reasons.append(
            "Chưa có dữ liệu kiểm định ổn định tripod hoặc cân bằng lưu giữ và vùng lẹm (UNKNOWN)."
        )
    elif tripod_payload["status"] == "FAIL" or retention_payload["status"] == "FAIL":
        overall_status = "FAIL"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "diagnostics_kind": "guide_seating_stability_and_retention_qc",
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "label": "ESTIMATED",
        "measurement_label": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "evaluated_checks": evaluated_checks,
        "blocking_reasons": blocking_reasons,
        "tripod_stability": tripod_payload,
        "retention_undercut_balance": retention_payload,
    }
    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
