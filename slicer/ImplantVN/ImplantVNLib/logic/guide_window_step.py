"""A11-05: logic Slicer cho cửa sổ kiểm tra máng + hốc sleeve bậc thang (thuần Python; slicer/vtk nạp lười).

Không có hình học mới ở đây: mọi phép tính đi qua ``ivn.guide_window`` / ``ivn.guide_body`` (CSG trường sát BSR,
iso FlyingEdges VTK khi chạy trong Slicer). Kích thước mặc định khi "Thêm cửa sổ" lấy từ preset quan sát
``config/presets/guide_bsr_observed.json`` (``preset_source="bsr_observed"``, cần bác sĩ xác nhận).

Fail closed: kích thước/ma trận sai -> ``GuideWindowStepError``; kết quả dựng máng luôn là NHÁP
(``review_status == "draft"``) và lớp này KHÔNG có đường nào chuyển sang approved.
Ca demo: phantom TỔNG HỢP (răng hộp + một sleeve có hốc bậc thang) — KHÔNG DÙNG LÂM SÀNG.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.decision.model import ImplantPlan
from ivn.frames import lps_to_ras_points
from ivn.guide import SleeveSpec, place_sleeve
from ivn.guide_body import FootprintSpec, GuideBodyError, SleeveSeatSpec, WindowSpec
from ivn.guide_window import (REVIEW_STATUS_DRAFT, STATUS_LABELS, GuidePreset, GuideWindowResult, ToothLandmarks,
                              auto_window_specs, build_guide_with_windows, load_guide_preset, window_matrix)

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


class GuideWindowStep:
    """Danh sách cửa sổ nháp + dựng máng nháp. Không bao giờ approved."""

    def __init__(self, preset: Optional[GuidePreset] = None) -> None:
        self.preset = preset if preset is not None else load_guide_preset()
        self.windows: List[WindowDraft] = []
        self._next_id = 1
        self.last_result: Optional[GuideWindowResult] = None
        self.last_error: Optional[str] = None
        self.last_auto: Any = None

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
                   size_mm: Optional[Sequence[float]] = None) -> WindowDraft:
        """Thêm cửa sổ tay. ``size_mm=None`` -> mặc định preset quan sát BSR (X10/Y5/Z10, ``BSP!0x1406fbc80``)."""
        size_src = "bsr_observed_preset" if size_mm is None else "user"
        size = self.default_size() if size_mm is None else _t3(size_mm)
        d = WindowDraft(self._next_id, _t3(center_lps), _t3(x_axis_lps), _t3(up_axis_lps), size, "manual", size_src)
        self._validate(d)
        self.windows.append(d)
        self._next_id += 1
        self.last_result = None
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
        self.last_result = None
        return d

    def restore_windows(self, windows: Any) -> None:
        """Đặt lại danh sách cửa sổ từ snapshot CAD (undo/redo/mở phiên); không phát sinh sự kiện chỉnh sửa."""
        items = list(windows)
        for d in items:
            self._validate(d)
        self.windows = items
        self._next_id = max([self._next_id] + [d.window_id + 1 for d in items])
        self.last_result = None

    def remove_window(self, window_id: int) -> None:
        self.windows.remove(self._find(window_id))
        self.last_result = None

    def _validate(self, d: WindowDraft) -> None:
        try:
            d.spec()
        except GuideBodyError as exc:
            raise GuideWindowStepError(f"cửa sổ không hợp lệ: {exc}") from exc

    def auto_generate(self, ctx: GuideBuildContext, *, start_index: int,
                      every_x_tooth: Optional[int] = None) -> List[WindowDraft]:
        """Thay các cửa sổ tự sinh cũ bằng cửa sổ mỗi X răng (X mặc định = preset quan sát 3)."""
        ex = int(self.preset.value("guide.window.auto_every_x_tooth")) if every_x_tooth is None else every_x_tooth
        try:
            r = auto_window_specs(ctx.teeth, guide_thickness_mm=ctx.thickness_mm, endo_thickness_mm=ctx.endo_thickness_mm,
                                  every_x_tooth=ex, start_index=start_index, up_axis_lps=ctx.insertion_axis_lps)
        except GuideBodyError as exc:
            raise GuideWindowStepError(f"tự sinh cửa sổ thất bại: {exc}") from exc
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
        self.last_result = None
        return out

    # --- dựng -------------------------------------------------------------
    def build(self, ctx: GuideBuildContext, *, iso_method: Optional[str] = None) -> GuideWindowResult:
        try:
            res = build_guide_with_windows(
                ctx.vertices, ctx.faces, footprint=ctx.footprint, sleeves=list(ctx.sleeves), seats=list(ctx.seats),
                windows=[w.spec() for w in self.windows], thickness_mm=ctx.thickness_mm, offset_mm=ctx.offset_mm,
                spacing_mm=ctx.spacing_mm, bore_gap_mm=ctx.bore_gap_mm, undercut=ctx.undercut,
                axis_unit_tol=ctx.axis_unit_tol, max_grid_bound_fraction=ctx.max_grid_bound_fraction,
                iso_method=iso_method)
        except GuideBodyError as exc:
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
        node = slicer.mrmlScene.GetFirstNodeByName(MODEL_NODE_NAME)
        if node is None:
            node = slicer.modules.models.logic().AddModel(poly)
            node.SetName(MODEL_NODE_NAME)
        else:
            node.SetAndObservePolyData(poly)
        node.SetAttribute("ImplantVN.review_status", REVIEW_STATUS_DRAFT)
        node.SetAttribute("ImplantVN.labels", ";".join(STATUS_LABELS))
        return node
