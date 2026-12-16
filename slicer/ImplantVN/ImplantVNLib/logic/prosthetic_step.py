"""A11-06: bước phục hình trong Slicer (K21 margin -> K23 đáy mão -> mão trên Ti-base + kênh vít, WP-B).

Tách hai lớp:
- Lớp thuần Python (không Qt/Slicer, test offline): :class:`ProstheticStepPresenter`, ``default_screw_channel``,
  ``axis_from_points``, ``mesh_arrays_to_lps``. Mọi hình học đi qua ``ivn.margin_line`` / ``ivn.crown_bottom`` /
  ``ivn.crown_tibase``; không có công thức hay ngưỡng lâm sàng trong file này.
- Cầu nối MRML (nhập lười ``slicer``/``vtk``): ``extract_mesh_from_model_node``, ``extract_points_from_markups``,
  ``publish_mesh``.

Nhãn bắt buộc cho mọi kết quả: ESTIMATED / RESEARCH ONLY / preset bsr_observed / cần bác sĩ duyệt. Kết quả là NHÁP:
panel không bao giờ duyệt bước (``ReviewGraph`` giữ fail-closed). Tham số bắt buộc (khe xi măng, D kênh) không có
giá trị mặc định: thiếu -> ``ProstheticStepError``. Mọi tọa độ trong CBCT_LPS (mm); đổi RAS<->LPS chỉ qua ``ivn.frames``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.crown_bottom import (
    DEFAULT_STEEP_DIHEDRAL_WARNING_DEG,
    CrownBottomError,
    CrownBottomResult,
    _edge_graph,
    assess_steep_surface,
    closest_on_mesh,
    crown_bottom_from_margin,
    geodesic_from_margin,
)
from ivn.crown_tibase import (
    BACKENDS,
    CHIMNEY_REACHES,
    DEFAULT_TIBASE_PRESET,
    CrownTiBaseError,
    CrownTiBaseResult,
    EmergenceProfileSpec,
    ScrewChannelSpec,
    build_crown_on_tibase,
    cylinder_mesh,
    load_crown_tibase_params,
)
from ivn.frames import lps_to_ras_points, ras_to_lps_points
from ivn.margin_line import MarginLineResult, trace_margin_line
from ivn.mesh_qc import MeshError
from ivn.prosthetic import DEFAULT_PRESET, ProstheticError, _load_params

__all__ = [
    "PROSTHETIC_LABELS_VI",
    "ProstheticStepError",
    "MarginPreviewResult",
    "ProstheticStepPresenter",
    "axis_from_points",
    "default_screw_channel",
    "extract_mesh_from_model_node",
    "extract_points_from_markups",
    "mesh_arrays_to_lps",
    "publish_mesh",
    "publish_closed_curve",
    "snap_margin_curve_geodesic",
    "morphology_mesh",
    "solve_draft_crown",
    "draft_print_model",
]

PROSTHETIC_LABELS_VI = (
    "ESTIMATED — RESEARCH ONLY — preset bsr_observed — cần bác sĩ duyệt (NHÁP, chưa qua ReviewGraph; không dùng điều trị)"
)


class ProstheticStepError(RuntimeError):
    """Lỗi fail-closed của bước phục hình trong Slicer (thông điệp tiếng Việt cho bác sĩ)."""


def _positive(name_vi: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)) or value is None:
        raise ProstheticStepError(f"{name_vi}: cần số > 0 (bắt buộc, không có mặc định)")
    x = float(value)
    if not math.isfinite(x) or x <= 0.0:
        raise ProstheticStepError(f"{name_vi}: cần số > 0 (bắt buộc, không có mặc định), nhận {value!r}")
    return x


def mesh_arrays_to_lps(vertices: Any, faces: Any, *, frame: str, name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Kiểm (N,3) hữu hạn + (M,3) chỉ số; ``frame`` ``SLICER_RAS`` -> ``CBCT_LPS`` qua ``ivn.frames``."""
    if frame not in ("CBCT_LPS", "SLICER_RAS"):
        raise ProstheticStepError(f"{name}: frame phải là CBCT_LPS hoặc SLICER_RAS")
    try:
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise ProstheticStepError(f"{name}: mảng đỉnh/mặt không hợp lệ") from exc
    if v.ndim != 2 or v.shape[1] != 3 or v.shape[0] < 4 or not np.all(np.isfinite(v)):
        raise ProstheticStepError(f"{name}: đỉnh cần (N>=4, 3) hữu hạn")
    if f.ndim != 2 or f.shape[1] != 3 or f.shape[0] < 4 or f.min() < 0 or f.max() >= v.shape[0]:
        raise ProstheticStepError(f"{name}: mặt cần (M>=4, 3) tam giác với chỉ số hợp lệ")
    return (ras_to_lps_points(v) if frame == "SLICER_RAS" else v), f


def axis_from_points(p0_lps: Any, p1_lps: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Trục từ hai điểm (p0 -> p1) trong CBCT_LPS; trả (trục đơn vị, gốc = p0)."""
    p0 = np.asarray(p0_lps, dtype=np.float64).reshape(-1)
    p1 = np.asarray(p1_lps, dtype=np.float64).reshape(-1)
    if p0.shape != (3,) or p1.shape != (3,) or not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1))):
        raise ProstheticStepError("trục: cần hai điểm 3D hữu hạn")
    d = p1 - p0
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        raise ProstheticStepError("trục: hai điểm trùng nhau")
    return d / n, p0


def draft_tibase_inputs(ios_vertices_lps: Any, pose: Any, *, site_fdi: int) -> Tuple[tuple, tuple]:
    """Mão ảo và Ti-base minh họa ở platform, giới hạn chiều cao theo IOS đã ghép."""
    from ivn.crown import CrownError, VirtualCrownSpec, generate_virtual_crown
    from ivn.guide_pipeline import GuidePipelineError, axis_point_at_surface, default_arch_site_params

    from .demo_case import DEMO_CROWN_BUCCOLINGUAL_MM, DEMO_CROWN_MESIODISTAL_MM

    origin = np.asarray(pose.platform_lps)
    axis = np.asarray(pose.axis_lps)
    try:
        occlusal = axis_point_at_surface(origin, axis, ios_vertices_lps, default_arch_site_params())
    except GuidePipelineError as exc:
        raise ProstheticStepError(f"Không xác định được mức mặt nhai từ IOS: {exc}") from exc
    height = float((origin - occlusal) @ axis)
    if height <= 0:
        raise ProstheticStepError("Không có khoảng phục hình dọc trục implant")
    spec = VirtualCrownSpec(
        site_fdi=site_fdi, center_lps=tuple((origin + occlusal) / 2.0), axis_lps=pose.axis_lps,
        buccolingual_mm=DEMO_CROWN_BUCCOLINGUAL_MM,
        mesiodistal_mm=DEMO_CROWN_MESIODISTAL_MM, height_mm=height,
    )
    # Anchor to the selected platform and axis, never the volume origin.
    try:
        crown = generate_virtual_crown(spec, reference_center_lps=tuple(origin - axis * (height / 2.0)))
    except CrownError as exc:
        raise ProstheticStepError(f"Không tạo được mão ESTIMATED: {exc}") from exc
    # Hình trụ minh họa: đường kính platform, chiều cao bằng nửa khoảng phục hình đo từ IOS.
    base = cylinder_mesh(pose.diameter_mm / 2.0, height / 2.0, origin - axis * (height / 4.0), -axis)
    return crown, base


def default_screw_channel(tibase_vertices_lps: Any, crown_vertices_lps: Any, axis: Any, axis_origin: Any, *, diameter_mm: Any,
                          extension_mm: float) -> ScrewChannelSpec:
    """Đặt trụ kênh vít theo trục abutment: từ đỉnh Ti-base tới đỉnh mão + ``extension_mm`` (đặt chỗ của ImplantVN, truyền tường
    minh vào ``ivn.crown_tibase``; BSR lấy chiều dài L từ khung label của implant/abutment)."""
    d = _positive("Đường kính kênh vít", diameter_mm)
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    a = a / np.linalg.norm(a)
    o = np.asarray(axis_origin, dtype=np.float64).reshape(3)
    h = float(((np.asarray(tibase_vertices_lps, dtype=np.float64) - o) @ a).max())
    top = float(((np.asarray(crown_vertices_lps, dtype=np.float64) - o) @ a).max()) + float(extension_mm)
    if top <= h:
        raise ProstheticStepError("đỉnh mão không cao hơn đỉnh Ti-base theo trục: không đặt được kênh vít")
    c = o + a * (0.5 * (h + top))
    return ScrewChannelSpec(d, top - h, (float(c[0]), float(c[1]), float(c[2])), (float(a[0]), float(a[1]), float(a[2])))


@dataclass(frozen=True)
class MarginPreviewResult:
    """Kết quả xem trước vòng margin bám trắc địa K21/V2-49 trên bề mặt IOS/trụ mài (NHÁP, không duyệt ReviewGraph)."""

    control_points_lps: np.ndarray
    curve_points_lps: np.ndarray
    vertex_ids: np.ndarray
    control_vertex_ids: np.ndarray
    leg_geodesic_lengths_mm: Tuple[float, ...]
    total_length_mm: float
    geodesic_method: str
    steep_surface_warning: bool
    max_dihedral_deg: float
    closed: bool = True
    status: str = field(init=False, default="ESTIMATED")
    label: str = field(init=False, default="RESEARCH ONLY")
    requires_doctor_confirmation: bool = field(init=False, default=True)
    review_status: str = field(init=False, default="draft")
    frame: str = field(init=False, default="CBCT_LPS")


def _extract_geodesic_leg(graph: Any, w: np.ndarray, src: int, dst: int) -> List[int]:
    """Lần ngược đường trắc địa dốc nhất từ ``dst`` về ``src`` trên đồ thị cạnh theo trường V2-49 ``w``."""
    indptr = graph.indptr
    indices = graph.indices
    data = graph.data
    n = len(w)
    cur = int(dst)
    path_rev = [cur]
    visited = {cur}
    while cur != src:
        s0, s1 = int(indptr[cur]), int(indptr[cur + 1])
        nbs = indices[s0:s1]
        lens = data[s0:s1]
        w_cur = float(w[cur])
        best_nb = -1
        best_score = -math.inf
        best_w = math.inf
        for k in range(len(nbs)):
            nb = int(nbs[k])
            elen = float(lens[k])
            if nb == src and w_cur <= elen + 1e-9:
                best_nb = src
                break
            if nb in visited:
                continue
            w_nb = float(w[nb])
            if not math.isfinite(w_nb) or w_nb >= w_cur - 1e-12:
                continue
            slope = (w_cur - w_nb) / max(elen, 1e-15)
            if (slope > best_score + 1e-12
                    or (abs(slope - best_score) <= 1e-12 and (w_nb < best_w - 1e-12 or (abs(w_nb - best_w) <= 1e-12 and nb < best_nb)))):
                best_score = slope
                best_w = w_nb
                best_nb = nb
        if best_nb < 0 or len(path_rev) >= n:
            raise ProstheticStepError("Không lần ngược được đường trắc địa K21 liên tục giữa hai mốc")
        path_rev.append(best_nb)
        visited.add(best_nb)
        cur = best_nb
    path_rev.reverse()
    return path_rev


def snap_margin_curve_geodesic(
    vertices: Any,
    faces: Any,
    control_points: Any,
    *,
    frame: str = "CBCT_LPS",
    max_control_distance_mm: float = 5.0,
    roi_padding_mm: Optional[float] = None,
    steep_dihedral_deg: float = DEFAULT_STEEP_DIHEDRAL_WARNING_DEG,
) -> MarginPreviewResult:
    """Bám vòng điểm điều khiển margin (>= 3 mốc) lên mặt lưới IOS/trụ mài bằng trắc địa nội tại V2-49 ``geodesic_from_margin``.

    Trích ROI cục bộ quanh vòng mốc (nhanh trên IOS thật > 300k mặt mà không hàn/sửa đỉnh gốc),
    loại bỏ tam giác diện tích 0 cục bộ, bám từng mốc lên đỉnh gần nhất của mặt gần nhất, nối các
    đoạn liên tiếp theo trường trắc địa ``dijkstra_ks`` và kiểm cảnh báo mặt gấp gắt ``AUDIT-V207R``.
    Fail-closed cho mọi đầu vào lỗi; kết quả mang nhãn ``ESTIMATED / RESEARCH ONLY / draft``.
    """
    v_all, f_all = mesh_arrays_to_lps(vertices, faces, frame=frame, name="bề mặt margin")
    max_dist = _positive("Khoảng cách bám tối đa", max_control_distance_mm)
    if roi_padding_mm is not None:
        pad_override: Optional[float] = _positive("Biên ROI bám margin", roi_padding_mm)
    else:
        pad_override = None
    if (isinstance(steep_dihedral_deg, (bool, np.bool_, str, bytes))
            or not isinstance(steep_dihedral_deg, (int, float, np.integer, np.floating))
            or not (math.isfinite(float(steep_dihedral_deg)) and 0.0 < float(steep_dihedral_deg) < 180.0)):
        raise ProstheticStepError("Ngưỡng góc nhị diện cảnh báo phải nằm trong (0, 180)")
    try:
        raw_ctrl = np.asarray(control_points, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ProstheticStepError("Điểm điều khiển margin không hợp lệ") from exc
    if raw_ctrl.ndim != 2 or raw_ctrl.shape[1] != 3 or raw_ctrl.shape[0] < 3 or not np.all(np.isfinite(raw_ctrl)):
        raise ProstheticStepError("Vòng xem trước margin cần >= 3 điểm điều khiển 3D hữu hạn")
    ctrl = ras_to_lps_points(raw_ctrl) if frame == "SLICER_RAS" else raw_ctrl

    chords = np.linalg.norm(np.roll(ctrl, -1, axis=0) - ctrl, axis=1)
    if np.any(chords <= 1e-9):
        raise ProstheticStepError("Các điểm điều khiển margin liên tiếp bị trùng nhau")

    pad = pad_override if pad_override is not None else max(3.0, 1.5 * float(chords.max()) + max_dist)
    lo = ctrl.min(axis=0) - pad
    hi = ctrl.max(axis=0) + pad
    v_in = (
        (v_all[:, 0] >= lo[0]) & (v_all[:, 0] <= hi[0])
        & (v_all[:, 1] >= lo[1]) & (v_all[:, 1] <= hi[1])
        & (v_all[:, 2] >= lo[2]) & (v_all[:, 2] <= hi[2])
    )
    f_mask = v_in[f_all[:, 0]] | v_in[f_all[:, 1]] | v_in[f_all[:, 2]]
    f_cand = f_all[f_mask]
    if f_cand.shape[0] < 4:
        raise ProstheticStepError("Không có bề mặt lưới trong vùng lân cận điểm điều khiển margin")

    a, b, c = v_all[f_cand[:, 0]], v_all[f_cand[:, 1]], v_all[f_cand[:, 2]]
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    f_cand = f_cand[np.isfinite(area2) & (area2 > 0.0)]
    if f_cand.shape[0] < 4:
        raise ProstheticStepError("Vùng lân cận điểm điều khiển margin không có tam giác hợp lệ")

    orig_vids = np.unique(f_cand)
    roi_v = v_all[orig_vids]
    roi_f = np.searchsorted(orig_vids, f_cand)

    try:
        surf_dist, tri_ids, _ = closest_on_mesh(roi_v, roi_f, ctrl)
    except CrownBottomError as exc:
        raise ProstheticStepError(f"Không chiếu được điểm margin lên bề mặt: {exc}") from exc
    if float(surf_dist.max()) > max_dist:
        raise ProstheticStepError(
            f"Điểm điều khiển margin cách mặt lưới {float(surf_dist.max()):.2f} mm > giới hạn {max_dist:.2f} mm"
        )

    ctrl_roi_vids: List[int] = []
    for i in range(len(ctrl)):
        tri_verts = roi_f[int(tri_ids[i])]
        dists = np.linalg.norm(roi_v[tri_verts] - ctrl[i], axis=1)
        ctrl_roi_vids.append(int(tri_verts[int(np.argmin(dists))]))
    if len(set(ctrl_roi_vids)) != len(ctrl_roi_vids):
        raise ProstheticStepError("Hai điểm điều khiển margin bám vào cùng một đỉnh trên lưới")

    graph, _ = _edge_graph(roi_v, roi_f)
    loop_roi: List[int] = []
    leg_lengths: List[float] = []
    n_ctrl = len(ctrl_roi_vids)
    for k in range(n_ctrl):
        u = ctrl_roi_vids[k]
        dst = ctrl_roi_vids[(k + 1) % n_ctrl]
        chord = float(np.linalg.norm(roi_v[dst] - roi_v[u]))
        w: Optional[np.ndarray] = None
        for cut in (max(2.0 * chord + 1.0, 3.0), max(4.0 * chord + 2.0, 12.0)):
            try:
                w_cand = geodesic_from_margin(roi_v, roi_f, [u], cutoff_mm=cut, method="dijkstra_ks")
            except CrownBottomError as exc:
                raise ProstheticStepError(f"Trắc địa K21 trên bề mặt thất bại: {exc}") from exc
            if math.isfinite(float(w_cand[dst])):
                w = w_cand
                break
        if w is None:
            raise ProstheticStepError("Không tìm được đường trắc địa K21 khép kín giữa các mốc trên mặt lưới")
        leg = _extract_geodesic_leg(graph, w, u, dst)
        loop_roi.extend(leg[:-1])
        leg_lengths.append(float(w[dst]))

    if len(loop_roi) < 3:
        raise ProstheticStepError("Vòng margin sau bám trắc địa có ít hơn 3 đỉnh")
    roi_loop_arr = np.asarray(loop_roi, dtype=np.int64)
    orig_loop_vids = orig_vids[roi_loop_arr]
    orig_ctrl_vids = orig_vids[np.asarray(ctrl_roi_vids, dtype=np.int64)]
    curve_pts = v_all[orig_loop_vids]
    ctrl_snapped = v_all[orig_ctrl_vids]
    total_len = float(np.linalg.norm(np.roll(curve_pts, -1, axis=0) - curve_pts, axis=1).sum())
    if not math.isfinite(total_len) or total_len <= 0.0:
        raise ProstheticStepError("Vòng margin có chiều dài không hợp lệ")

    try:
        steep = assess_steep_surface(
            roi_v,
            roi_f,
            np.unique(roi_loop_arr),
            cutoff_mm=min(1.5, max(0.5, total_len / 6.0)),
            steep_dihedral_deg=float(steep_dihedral_deg),
        )
    except CrownBottomError as exc:
        raise ProstheticStepError(f"Kiểm độ gập bề mặt margin thất bại: {exc}") from exc

    return MarginPreviewResult(
        control_points_lps=ctrl_snapped,
        curve_points_lps=curve_pts,
        vertex_ids=orig_loop_vids,
        control_vertex_ids=orig_ctrl_vids,
        leg_geodesic_lengths_mm=tuple(leg_lengths),
        total_length_mm=total_len,
        geodesic_method="dijkstra_ks",
        steep_surface_warning=bool(steep["steep_surface_warning"]),
        max_dihedral_deg=float(steep["max_dihedral_deg"]),
    )


@dataclass
class ProstheticStepState:
    prep_vertices_lps: Optional[np.ndarray] = None
    prep_faces: Optional[np.ndarray] = None
    control_points_lps: Optional[np.ndarray] = None
    axis_lps: Optional[np.ndarray] = None
    axis_origin_lps: Optional[np.ndarray] = None
    margin: Optional[MarginLineResult] = None
    margin_preview: Optional[MarginPreviewResult] = None
    crown_bottom: Optional[CrownBottomResult] = None
    crown_tibase: Optional[CrownTiBaseResult] = None
    messages: List[str] = field(default_factory=list)
    review_status: str = "draft"


class ProstheticStepPresenter:
    """Điều phối ba nút: "Vẽ đường viền (margin)" (K21), "Tạo đáy mão" (K23), "Tạo mão trên Ti-base" (WP-B)."""

    def __init__(self, *, preset_path: Path = DEFAULT_PRESET, tibase_preset_path: Path = DEFAULT_TIBASE_PRESET) -> None:
        self.preset_path = Path(preset_path)
        self.tibase_preset_path = Path(tibase_preset_path)
        self.state = ProstheticStepState()

    # --- nạp đầu vào ---
    def set_prep_mesh(self, vertices: Any, faces: Any, *, frame: str = "CBCT_LPS") -> None:
        v, f = mesh_arrays_to_lps(vertices, faces, frame=frame, name="mesh trụ mài")
        self.state.prep_vertices_lps, self.state.prep_faces = v, f
        self.state.margin = self.state.margin_preview = self.state.crown_bottom = self.state.crown_tibase = None

    def set_control_points(self, points: Any, *, frame: str = "CBCT_LPS") -> None:
        p = np.asarray(points, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] < 1 or not np.all(np.isfinite(p)):
            raise ProstheticStepError("điểm điều khiển margin: cần (n>=1, 3) hữu hạn")
        self.state.control_points_lps = ras_to_lps_points(p) if frame == "SLICER_RAS" else p
        self.state.margin = self.state.margin_preview = self.state.crown_bottom = None

    def set_axis(self, axis: Any, origin: Any, *, frame: str = "CBCT_LPS") -> None:
        a = np.asarray(axis, dtype=np.float64).reshape(-1)
        o = np.asarray(origin, dtype=np.float64).reshape(-1)
        if a.shape != (3,) or o.shape != (3,) or not (np.all(np.isfinite(a)) and np.all(np.isfinite(o))) or np.linalg.norm(a) < 1e-9:
            raise ProstheticStepError("trục: cần vectơ khác 0 và gốc 3D hữu hạn")
        if frame == "SLICER_RAS":
            a, o = ras_to_lps_points(a)[0], ras_to_lps_points(o)[0]
        self.state.axis_lps, self.state.axis_origin_lps = a / np.linalg.norm(a), o
        self.state.margin = self.state.crown_bottom = None

    # --- nút 1: K21 ---
    def trace_margin(self, *, cement_spacer_mm: Any) -> MarginLineResult:
        st = self.state
        gap = _positive("Khe xi măng", cement_spacer_mm)
        if st.prep_vertices_lps is None:
            raise ProstheticStepError("Chưa chọn mesh trụ mài (prep)")
        if st.control_points_lps is None:
            raise ProstheticStepError("Chưa có điểm điều khiển margin (đặt điểm trên đường viền theo thứ tự đi quanh)")
        if st.axis_lps is None:
            raise ProstheticStepError("Chưa có trục trụ mài (đường 2 điểm); không tự suy trục")
        try:
            margin_params, _ = _load_params(self.preset_path, gap)
            st.margin = trace_margin_line(st.prep_vertices_lps, st.prep_faces, st.control_points_lps, margin_params,
                                          axis=st.axis_lps, axis_origin=st.axis_origin_lps)
        except (ProstheticError, MeshError) as exc:
            st.margin = None
            raise ProstheticStepError(f"Vẽ đường viền (K21) thất bại: {exc}") from exc
        st.crown_bottom = None
        st.messages = [f"Margin: {len(st.margin.vertex_ids)} đỉnh, chu vi {st.margin.length_mm:.2f} mm — " + PROSTHETIC_LABELS_VI]
        return st.margin

    def preview_margin_curve(
        self,
        control_points: Any,
        *,
        vertices: Optional[Any] = None,
        faces: Optional[Any] = None,
        frame: str = "CBCT_LPS",
        max_control_distance_mm: float = 5.0,
        steep_dihedral_deg: float = DEFAULT_STEEP_DIHEDRAL_WARNING_DEG,
    ) -> MarginPreviewResult:
        """Xem trước vòng margin bám trắc địa K21/V2-49 khi kéo mốc trên IOS hoặc trụ mài (NHÁP, không chạm ReviewGraph)."""
        st = self.state
        if vertices is None or faces is None:
            if st.prep_vertices_lps is None or st.prep_faces is None:
                raise ProstheticStepError("Chưa có bề mặt IOS/trụ mài để bám vòng margin")
            surf_v, surf_f, surf_frame = st.prep_vertices_lps, st.prep_faces, "CBCT_LPS"
            ctrl_pts = ras_to_lps_points(control_points) if frame == "SLICER_RAS" else control_points
        else:
            surf_v, surf_f, surf_frame = vertices, faces, frame
            ctrl_pts = control_points
        res = snap_margin_curve_geodesic(
            surf_v,
            surf_f,
            ctrl_pts,
            frame=surf_frame,
            max_control_distance_mm=max_control_distance_mm,
            steep_dihedral_deg=steep_dihedral_deg,
        )
        st.margin_preview = res
        st.messages = [
            f"Xem trước margin K21: {len(res.vertex_ids)} đỉnh ({len(res.control_vertex_ids)} mốc), "
            f"chu vi {res.total_length_mm:.2f} mm — " + PROSTHETIC_LABELS_VI
        ]
        if res.steep_surface_warning:
            st.messages.append(
                f"CẢNH BÁO: Bề mặt quanh margin có vùng gấp gắt (góc nhị diện {res.max_dihedral_deg:.1f}°); "
                "cần kiểm tra bước nội suy KS."
            )
        return res

    # --- nút 2: K23 ---
    def build_crown_bottom(self, *, cement_spacer_mm: Any) -> CrownBottomResult:
        st = self.state
        gap = _positive("Khe xi măng", cement_spacer_mm)
        if st.margin is None:
            raise ProstheticStepError("Cần vẽ đường viền (margin) trước khi tạo đáy mão")
        try:
            _, bottom_params = _load_params(self.preset_path, gap)
            st.crown_bottom = crown_bottom_from_margin(st.margin, bottom_params)
        except (ProstheticError, MeshError) as exc:
            st.crown_bottom = None
            raise ProstheticStepError(f"Tạo đáy mão (K23) thất bại: {exc}") from exc
        vf = st.crown_bottom.verification
        st.messages = [f"Đáy mão: {st.crown_bottom.faces.shape[0]} mặt — " + PROSTHETIC_LABELS_VI]
        if isinstance(vf, dict) and vf:
            st.messages.append("Kiểm tra: " + ", ".join(f"{k}={v}" for k, v in list(vf.items())[:6]))
            if vf.get("steep_surface_warning"):
                steep_info = vf.get("steep_surface") or {}
                st.messages.append(
                    f"CẢNH BÁO: Bề mặt đáy mão gấp gắt (góc nhị diện {steep_info.get('max_dihedral_deg', 0.0):.1f}°); "
                    "cần bác sĩ kiểm tra bước nội suy KS (AUDIT-V207R)."
                )
        return st.crown_bottom

    # --- nút 3: WP-B ---
    def build_crown_tibase(self, crown_vertices: Any, crown_faces: Any, tibase_vertices: Any, tibase_faces: Any, *,
                           cement_spacer_mm: Any, screw_channel_enabled: bool, screw_channel_diameter_mm: Any = None,
                           min_thickness_mm: Optional[float] = None, chimney_reach: Optional[str] = None,
                           backend: Optional[str] = None, frame: str = "CBCT_LPS",
                           tibase_diameter_mm: Optional[float] = None,
                           emergence_profile: Optional[EmergenceProfileSpec] = None) -> CrownTiBaseResult:
        st = self.state
        gap = _positive("Khe xi măng", cement_spacer_mm)
        if st.axis_lps is None:
            raise ProstheticStepError("Chưa có trục abutment (đường 2 điểm); không tự suy trục")
        if backend is not None and backend not in BACKENDS:
            raise ProstheticStepError(f"backend phải thuộc {BACKENDS}")
        if chimney_reach is not None and chimney_reach not in CHIMNEY_REACHES:
            raise ProstheticStepError(f"ống khói phải thuộc {CHIMNEY_REACHES}")
        cv, cf = mesh_arrays_to_lps(crown_vertices, crown_faces, frame=frame, name="mão ngoài")
        tv, tf = mesh_arrays_to_lps(tibase_vertices, tibase_faces, frame=frame, name="Ti-base")
        try:
            params = load_crown_tibase_params(
                self.tibase_preset_path,
                gap_mm=gap,
                backend=backend,
                chimney_reach=chimney_reach,
                min_thickness_mm=min_thickness_mm,
                screw_channel_enabled=bool(screw_channel_enabled),
                tibase_diameter_mm=tibase_diameter_mm,
                emergence_profile=emergence_profile,
            )
            spec = None
            if params.screw_channel_enabled:
                spec = default_screw_channel(tv, cv, st.axis_lps, st.axis_origin_lps, diameter_mm=screw_channel_diameter_mm,
                                             extension_mm=params.chimney_extension_mm)
            st.crown_tibase = build_crown_on_tibase(cv, cf, tv, tf, axis_lps=st.axis_lps, axis_origin_lps=st.axis_origin_lps,
                                                    params=params, screw_channel=spec)
        except CrownTiBaseError as exc:
            st.crown_tibase = None
            raise ProstheticStepError(f"Tạo mão trên Ti-base thất bại: {exc}") from exc
        r = st.crown_tibase
        st.messages = [
            f"Mão trên Ti-base: {r.faces.shape[0]} mặt, thể tích {r.volume_mm3:.1f} mm³, backend {r.backend}/{r.iso_method}, "
            f"{r.timings_s.get('total', 0.0):.1f} s — " + PROSTHETIC_LABELS_VI,
        ] + [f"CẢNH BÁO: {w}" for w in r.warnings]
        return r

    # --- hiển thị ---
    def status_lines_vi(self) -> List[str]:
        st = self.state
        lines = [PROSTHETIC_LABELS_VI, f"Trạng thái duyệt: {st.review_status} (panel không duyệt bước)"]
        lines += st.messages
        if st.crown_tibase is not None:
            lines += [f"L2 còn mở: {x}" for x in st.crown_tibase.unresolved_l2]
        return lines


# --------------------------------------------------------------------------------------------------
# Cầu nối MRML (nhập lười)
# --------------------------------------------------------------------------------------------------
def extract_mesh_from_model_node(model_node: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Đỉnh (CBCT_LPS) + mặt tam giác của ``vtkMRMLModelNode``. Có transform cha -> từ chối (harden trước)."""
    if model_node is None:
        raise ProstheticStepError("Chưa chọn model")
    if getattr(model_node, "GetParentTransformNode", None) is not None and model_node.GetParentTransformNode() is not None:
        raise ProstheticStepError("Model có transform cha: hãy Harden transform trước (tránh sai lệch hình học)")
    try:
        from vtkmodules.util import numpy_support as ns
        from vtkmodules.vtkFiltersCore import vtkTriangleFilter
    except Exception as exc:  # noqa: BLE001
        raise ProstheticStepError(f"cần VTK (runtime Slicer): {exc}") from exc
    poly = model_node.GetPolyData()
    if poly is None or poly.GetNumberOfPoints() == 0:
        raise ProstheticStepError("Model rỗng")
    tri = vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()
    out = tri.GetOutput()
    v = ns.vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
    f = ns.vtk_to_numpy(out.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    return mesh_arrays_to_lps(v, f, frame="SLICER_RAS", name=str(getattr(model_node, "GetName", lambda: "model")()))


def extract_points_from_markups(markups_node: Any, *, min_points: int = 1) -> np.ndarray:
    """Điểm điều khiển của node markups (thế giới RAS) -> CBCT_LPS (ivn.frames)."""
    if markups_node is None:
        raise ProstheticStepError("Chưa chọn node markups")
    n = int(markups_node.GetNumberOfControlPoints())
    if n < min_points:
        raise ProstheticStepError(f"Node markups cần >= {min_points} điểm (hiện {n})")
    pts = []
    for i in range(n):
        pos = [0.0, 0.0, 0.0]
        markups_node.GetNthControlPointPositionWorld(i, pos)
        pts.append(pos)
    return ras_to_lps_points(np.asarray(pts, dtype=np.float64))


def publish_mesh(vertices_lps: Any, faces: Any, *, name: str, color_rgb: Sequence[float], opacity: float = 1.0) -> Any:
    """Thêm mesh kết quả vào scene (model node mới; nháp, không ghi đè dữ liệu gốc)."""
    from .mrml_bridge import model_node_from_mesh_lps

    return model_node_from_mesh_lps(vertices_lps, faces, name=name, color_rgb=color_rgb, opacity=opacity)


def publish_closed_curve(
    points_lps: Any,
    *,
    name: str,
    color_rgb: Sequence[float] = (1.0, 0.2, 0.2),
    node: Any = None,
    save_with_scene: bool = False,
) -> Any:
    """Tạo hoặc cập nhật ``vtkMRMLMarkupsClosedCurveNode`` xem trước vòng margin (CBCT_LPS -> SLICER_RAS qua ``ivn.frames``)."""
    try:
        pts = np.asarray(points_lps, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ProstheticStepError("Đỉnh vòng margin không hợp lệ") from exc
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3 or not np.all(np.isfinite(pts)):
        raise ProstheticStepError("Vòng margin cần mảng (N>=3, 3) hữu hạn")
    pts_ras = lps_to_ras_points(pts)
    try:
        import slicer  # type: ignore
        import vtk  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise ProstheticStepError(f"Cần runtime Slicer/VTK để hiển thị vtkMRMLMarkupsClosedCurveNode: {exc}") from exc

    curve = node
    if curve is None or (getattr(curve, "GetScene", None) is not None and curve.GetScene() is None):
        curve = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsClosedCurveNode", name)
    if getattr(curve, "SetSaveWithScene", None) is not None:
        curve.SetSaveWithScene(bool(save_with_scene))
    if getattr(curve, "SetAttribute", None) is not None:
        curve.SetAttribute("ImplantVN.Provenance", PROSTHETIC_LABELS_VI)
    if getattr(curve, "SetCurveTypeToLinear", None) is not None:
        curve.SetCurveTypeToLinear()
    mod = curve.StartModify() if getattr(curve, "StartModify", None) is not None else None
    try:
        if getattr(curve, "RemoveAllControlPoints", None) is not None:
            curve.RemoveAllControlPoints()
        for pt in pts_ras:
            curve.AddControlPointWorld(vtk.vtkVector3d(float(pt[0]), float(pt[1]), float(pt[2])))
    finally:
        if mod is not None and getattr(curve, "EndModify", None) is not None:
            curve.EndModify(mod)
    display = curve.GetDisplayNode() if getattr(curve, "GetDisplayNode", None) is not None else None
    if display is not None:
        r, g, b = (float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2]))
        if getattr(display, "SetSelectedColor", None) is not None:
            display.SetSelectedColor(r, g, b)
        if getattr(display, "SetColor", None) is not None:
            display.SetColor(r, g, b)
        if getattr(display, "SetSaveWithScene", None) is not None:
            display.SetSaveWithScene(bool(save_with_scene))
    return curve


def morphology_mesh(spec, shape: str):
    """Illustrative outlines in the same BL/MD/apical frame as VirtualCrownSpec."""
    from ivn.crown import _validate_spec, generate_virtual_crown
    from ivn.frames import assert_rigid
    from ivn.mesh_selfint import self_intersections

    if shape not in ("square", "oval", "triangle"):
        raise ProstheticStepError("Hình thái mão không hợp lệ")
    center, bl, md, axis, width, length, _ = _validate_spec(spec)
    frame = np.eye(4)
    frame[:3, :3] = np.column_stack((bl, md, axis))
    frame[:3, 3] = center
    assert_rigid(frame)
    v, f = generate_virtual_crown(spec)
    local = (v - center) @ frame[:3, :3]
    x, y = local[:, 0] / (width / 2), local[:, 1] / (length / 2)
    if shape == "oval":
        # Elliptical grid mapping preserves the straight cervical plane.
        local[:, 0] *= np.sqrt(1 - y*y/2)
        local[:, 1] *= np.sqrt(1 - x*x/2)
    elif shape == "triangle":
        # Lingual taper. Retain the full specified MD span on the facial side.
        local[:, 1] *= (2 + x) / 3
    v = local @ frame[:3, :3].T + center
    if self_intersections(v, f, check_patch=True)[0]:
        raise ProstheticStepError("Mão tự giao")
    return v, f


def solve_draft_crown(pose, ios_vertices_lps, *, site_fdi, shape, md_mm, bl_mm, height_mm,
                      min_wall_mm, opposing_gap_mm, proximal_gap_mm=0.25):
    """Solve against two illustrative neighbours and an opposing template.

    The registered arch supplies the radial BL reference. The three proxies
    are illustrations, never evidence of actual bite or proximal clearance.
    """
    from tempfile import TemporaryDirectory

    from ivn.crown import (CollisionSettings, VirtualCrownSpec, analyze_crown_contacts,
                           generate_virtual_crown, _validate_spec)
    from ivn.crown_eval import CrownEvalConfig, ThicknessProfile
    from ivn.ios_close import boundary_loops
    from ivn.mesh_io import write_mesh
    from ivn.mesh_selfint import self_intersections

    origin = np.asarray(pose.platform_lps, dtype=float)
    axis = np.asarray(pose.axis_lps, dtype=float)
    ios = np.asarray(ios_vertices_lps, dtype=float)
    if ios.ndim != 2 or ios.shape[1] != 3 or len(ios) < 3 or not np.isfinite(ios).all():
        raise ProstheticStepError("Cần IOS đã ghép để xác định hướng B-L")
    height = _positive("Chiều cao mão", height_mm)
    wall = _positive("Bề dày tối thiểu", min_wall_mm)
    center = origin - axis * height / 2
    spec = VirtualCrownSpec(site_fdi, tuple(center), tuple(axis), bl_mm, md_mm, height,
                            buccolingual_dir_lps=tuple(origin - ios.mean(axis=0)))
    crown = morphology_mesh(spec, shape)
    _, bl, md, axis, width, length, _ = _validate_spec(spec)
    for gap, span in ((opposing_gap_mm, height), (proximal_gap_mm, length)):
        if isinstance(gap, (bool, np.bool_)) or not math.isfinite(gap) or gap <= -span:
            raise ProstheticStepError("Khe minh họa không hợp lệ")

    def proxy(position, direction):
        return generate_virtual_crown(VirtualCrownSpec(
            site_fdi, tuple(position), tuple(direction), width, length, height, tuple(bl)))

    # Negative gaps deliberately exercise the corresponding collision mode.
    offset = md * (length + proximal_gap_mm)
    meshes = dict(crown=crown, mesial=proxy(center + offset, axis), distal=proxy(center - offset, axis),
                  opposing=proxy(center - (height + opposing_gap_mm) * axis, -axis))
    # Only min_wall and zero cervical movement enter this solve. Other
    # required config fields describe exact touch and no allowed penetration.
    config = CrownEvalConfig(occlusal_band_mm=(0., 0.), proximal_band_mm=(0., 0.),
                             occlusal_region_max_gap_mm=0., cluster_radius_mm=wall,
                             cluster_min_samples=1, max_penetration_mm=0., max_margin_gap_mm=0.,
                             min_wall_mm=wall, surface_sample_count=len(crown[0]))
    # Extract the ordered perimeter of the cervical plane, which is
    # known exactly for these parametric templates.
    basal = np.isclose((crown[0] - origin) @ axis, 0., atol=1e-10)
    cap = crown[1][basal[crown[1]].all(axis=1)]
    ring, = boundary_loops(cap, len(crown[0]))
    profile = ThicknessProfile(crown[0][ring], -axis, wall, wall, wall, wall)
    settings = CollisionSettings(direction_lps=-axis, mesiodistal_lps=md, config=config, profile=profile,
                                 inner_wall_lps=center + (crown[0] - center) / 2)
    # The public analysis API validates indexed files and invokes
    # resolve_collisions_bsr before measuring all three resulting contacts.
    with TemporaryDirectory(prefix="ivn-crown-") as folder:
        paths = {role: Path(folder) / (role + ".ply") for role in meshes}
        for role, mesh in meshes.items():
            write_mesh(paths[role], *mesh)
        result = analyze_crown_contacts(
            paths["crown"], paths["opposing"], mesial_mesh_path=paths["mesial"],
            distal_mesh_path=paths["distal"], spec=spec, contact_tolerance_mm=0.,
            min_size_mm=min(width, length, height) / 2, max_size_mm=2 * (width + length + height),
            collision_settings=settings)
    contacts = (result.mesial_contact, result.distal_contact, result.occlusal_contact)
    if any(c is None or c.penetrating or not np.isfinite(c.min_signed_distance_mm) for c in contacts):
        raise ProstheticStepError("Còn va chạm hoặc thiếu số đo sau hiệu chỉnh")
    if self_intersections(result.crown_vertices, result.crown_faces, check_patch=True)[0]:
        raise ProstheticStepError("Mão tự giao sau hiệu chỉnh")
    return result


def draft_print_model(vertices_lps, faces, wall_mm, *, smooth_iterations=1, decimate_fraction=0.05):
    from ivn.print_model import hollow_print_model

    return hollow_print_model(vertices_lps, faces, wall_mm=wall_mm, prepare_open_ios=True,
                              smooth_iterations=smooth_iterations, decimate_fraction=decimate_fraction)
