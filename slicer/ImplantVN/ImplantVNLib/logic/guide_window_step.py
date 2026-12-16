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
from dataclasses import asdict, dataclass, field, replace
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
                          source=source, drills=drills, drill_stop=stop)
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
