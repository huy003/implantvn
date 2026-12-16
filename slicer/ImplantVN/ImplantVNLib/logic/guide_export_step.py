"""Step 7 adapter for research guide export, importable outside Slicer."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from time import perf_counter
from typing import Any, Optional

import numpy as np

from ivn import frames, guide_pipeline as gp, insertion, ios_close, ios_crop
from ivn.catalog import HandpiecePreset, review_catalog
from ivn.drill_protocol import DrillSpec, DrillStopSpec, ProtocolKitSpec
from ivn.guide import SleeveSpec
from ivn.guide_body import DecimateSpec
from ivn.guide_hug import Hugger, bsr_observed_hug_params
from ivn.guide_pipeline import GuidePipelineError, GuidePipelineResult, run_guide_pipeline
from ivn.guide_window import GingivalCurve, load_guide_preset, suggest_guide_curve
from ivn.mesh_offset import unsigned_distance_to_mesh, validate_closed_mesh
from ivn.mesh_qc import MeshError

from .mrml_bridge import _parent_world_matrix_ras

STEP_INDEX = 7
STATUS_TEXT = "RESEARCH ONLY · ESTIMATED · Bản nháp cần bác sĩ xác nhận"


@dataclass(frozen=True)
class GuideOptions:
    """Snapshot for one job. Never share the mutable Hugger between jobs."""

    decimate: bool = False
    hugging: bool = False
    gingival_curve: Optional[GingivalCurve] = None
    edited_rim: Optional[np.ndarray] = None
    insertion_direction: Optional[tuple[float, float, float]] = None

    @property
    def active(self) -> bool:
        return (self.decimate or self.hugging or self.gingival_curve is not None
                or self.edited_rim is not None or self.insertion_direction is not None)

    def postprocess(self, spacing: float, preset: Any, *, direction_applied=False) -> dict:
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


def prepare_pose(mesh, plan, teeth, jaw, preset, *, preview=False, direction=None, reference_up_lps=None):
    """Use the same jaw, axis and strict ROI checks as run_guide_from_pose."""
    if plan.catalog_ref is not None:
        raise GuidePipelineError("Cần đối chiếu catalog, sleeve và kit đã lưu.")
    ref_up = (
        reference_up_lps
        if reference_up_lps is not None
        else {"lower": (0.0, 0.0, 1.0), "upper": (0.0, 0.0, -1.0)}.get(jaw)
    )
    check = gp.check_jaw_orientation(jaw, [plan.axis_lps], teeth_points_lps=teeth, reference_up_lps=ref_up)
    if check.status != "CONSISTENT" or check.occlusal_up_lps is None:
        raise GuidePipelineError(check.warning or "UNKNOWN — Thiếu hướng hàm")
    up = check.occlusal_up_lps
    if direction is not None:
        direction = checked_direction(direction, jaw, plan.axis_lps)
        if not np.dot(direction, up) < 0:
            raise GuidePipelineError("Hướng lắp phải đi từ mặt nhai vào mô.")
        up = -np.asarray(direction)
    vertices, faces = ios_close._check_input(*mesh)
    prm = gp.default_arch_site_params()
    surface = gp.axis_point_at_surface(plan.platform_lps, plan.axis_lps, vertices, prm)
    # The draft uses a one-voxel gap, including when measuring its footprint.
    offset = gp.PREVIEW_SPACING_MM if preview else preset.value("guide.offset_mm")
    shell = preset.value("guide.thickness_mm") + offset
    if direction is not None:
        site = gp.site_from_pose(teeth, prm, up, surface)
        return _close_fixed_direction(vertices, faces, site, shell, prm)
    return gp.close_research_scan(
        lambda normal: gp.site_from_pose(teeth, prm, normal, surface), up, vertices, faces, shell, prm)


def _close_fixed_direction(vertices, faces, site, shell, prm):
    """Same strict cut as close_research_scan, sweeping depth only.

    Supplying the mesh to crop_candidates would allow a second, unrelated
    rim normal. The cap must stay perpendicular to the selected direction.
    """
    preset = ios_crop.load_crop_preset()
    params = ios_close.load_preset(ios_close.default_preset_path())
    points = np.vstack((site.footprint_points_lps, site.center_lps))
    candidates = ios_crop.crop_candidates(site.up_lps, points, preset)
    near = vertices[site.radial_of(vertices) <= prm.occlusal_radius_mm]

    def close(roi):
        normal, level = ios_close._roi_cut_level(vertices, faces, roi)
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
class InsertionEstimate:
    check: insertion.InsertionCheck
    requires_doctor_confirmation: bool = True

    @property
    def status(self):
        return "ESTIMATED" if self.check.passed else "BLOCKED"


def measure_pose_insertion(mesh, plan, teeth, jaw, options, max_fraction, eps):
    """Measure only the registered draft footprint. CAD recomputes its own check."""
    closed = prepare_pose(mesh, plan, teeth, jaw, load_guide_preset(), preview=True,
                          direction=options.insertion_direction)
    direction, rim = _pose_footprint(closed, options)
    if rim is None:
        rim, _ = suggest_guide_curve(options.gingival_curve, insertion_direction=direction)
    footprint = gp._footprint(gp._footprint_points(rim), direction, closed.extension_mm)
    check = insertion.insertion_direction_check(
        (closed.vertices, closed.faces), footprint.insertion_axis_lps, jaw=jaw, footprint=footprint,
        max_undercut_fraction=max_fraction, eps=eps, backend="auto")
    return InsertionEstimate(check)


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
        source="Mô phỏng V2-03 · Ø mẫu Blue Sky Bio · cữ bsr_observed",
        drills=(DrillSpec("sim-P", "pilot", 2, 18), DrillSpec("sim-T", "twist", 2.5, 26),
                DrillSpec("sim-F", "final", 3, 26)), drill_stop=stop)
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


def run_pose_with_options(
    mesh, plan, teeth, settings, output_dir, preset_path, publish, options, *, reference_up_lps=None,
):
    """The pose shortcut fixes its own footprint. Supply V2-08 at the common CAD entry instead."""
    start = perf_counter()
    preset = load_guide_preset(preset_path)
    prm = gp.default_arch_site_params()
    ref_up = (
        reference_up_lps
        if reference_up_lps is not None
        else {"lower": (0.0, 0.0, 1.0), "upper": (0.0, 0.0, -1.0)}.get(settings.jaw)
    )
    sleeve = gp.sleeve_input_for_pose(plan.platform_lps, plan.axis_lps, plan.diameter_mm,
                                      plan.length_mm, mesh[0], prm, preset_path)
    closed = prepare_pose(
        mesh, plan, teeth, settings.jaw, preset, direction=options.insertion_direction, reference_up_lps=ref_up,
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
    return run_guide_pipeline(
        *mesh, footprint_points_lps=rim, gingival_curve=options.gingival_curve,
        sleeves=(sleeve,), settings=settings, output_dir=output_dir,
        insertion_direction=direction, footprint_extension_mm=closed.extension_mm,
        prepared_scan=(closed.vertices, closed.faces, closed.report), teeth_points_lps=teeth,
        reference_up_lps=ref_up, extra_timings_s={"research_prepare": perf_counter() - start},
        guide_preset_path=preset_path, prepare_only=not publish, **inputs)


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

    triangles = vtkTriangleFilter()
    triangles.SetInputData(node.GetPolyData())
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
            footprint_points_lps = points_from_markups_node(footprint_node)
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
