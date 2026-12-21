"""A11-05 (WP-A, dossier R-02): điều phối thân máng có cửa sổ kiểm tra + hốc sleeve bậc thang.

NGHIÊN CỨU, KHÔNG DÙNG LÀM MÁNG PHẪU THUẬT. Kết quả luôn là NHÁP (``review_status == "draft"``) cần bác sĩ duyệt;
module này KHÔNG có đường nào đánh dấu approved (cổng duyệt ``ReviewGraph``/``WorkflowGate`` giữ quyền đó).

Thành phần (sát BSR, ``docs/research/R-02_R-03_bsr_dossier.md``):
- :func:`build_guide_with_windows` — gọi ``guide_body.build_guide_body`` với ``windows``/``seats`` (cửa sổ = hộp có hướng
  trừ ở mức trường, ``guide::CBoxGenerator``; hốc = trụ trừ cứng ``+0x4e8``), backend iso FlyingEdges VTK khi có.
  Hốc cữ chỉ dùng kích thước từ trình tự khoan đã đối chiếu, không suy diễn trường +400h của BSP!0x140b595d0.
- :func:`bsr_window_auto_size` — kích thước cửa sổ tự sinh ``BSP!0x140b540e0`` [L3]: X = 0.9·w_t, Y = 1.5·T + 5.0,
  Z = max(2.0, 3.0·T), T = max(endo, guide thickness) (``BSP!0x140279680``).
- :func:`select_window_teeth` — quy tắc chọn răng "mỗi X răng" của BSR (``BSP!0x140b532d0`` + ``0x140b51fb0``, đối chiếu
  pseudocode + assembly): KHÔNG có "chỉ số bắt đầu", neo vào các răng implant.
- :func:`auto_window_specs` — cửa sổ tự sinh. ``implant_fdi`` -> quy tắc BSR; răng có khung ``frame_lps`` -> vị trí hộp
  ``BSP!0x140b53a30`` (nhóm thứ tự {3,4,11,12}: hằng ở preset; nghĩa nhóm và hướng khung [S]), không có khung -> tâm =
  trung điểm hai mốc (ESTIMATED). ``start_index`` (cũ, KHÔNG phải BSR) còn giữ cho caller chưa nối răng implant, có
  ``DeprecationWarning``.
- :func:`load_guide_preset` — preset quan sát ``config/presets/guide_bsr_observed.json`` (``preset_source="bsr_observed"``,
  ``requires_doctor_confirmation=true``); preset sai nhãn -> lỗi.
"""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.catalog import CatalogError
from ivn.drill_protocol import DrillingSequence, _collar_frame, _require_c_stop, build_drill_stop_mesh
from ivn.frames import FrameError, assert_rigid
from ivn.gingiva_inflate import load_gingiva_preset
from ivn.guide import GuideError, check_catalog_guide, place_sleeve
from ivn.guide_body import (GuideBodyError, GuideBodyResult, SleeveSeatSpec, WindowSpec, build_guide_body,
                            min_rho_clipped, min_wall_thickness, seat_spec_bsr)
from ivn.mesh_io import MeshIOError, load_mesh
from ivn.mesh_ops import _brush_intersection_count, mesh_topology_report

__all__ = [
    "GingivalCurve", "suggest_guide_curve", "try_close_open_curve", "pick_curve_point",
    "pick_curve_segment", "insert_point_on_subdivided_curve",
    "check_window_clearance", "measure_window_stl", "WindowDrillStop", "drill_stop_pocket", "check_drill_stop",
    "GuideWindowError", "GuidePreset", "ToothLandmarks", "AutoWindowResult", "GuideWindowResult",
    "PRESET_PATH", "REVIEW_STATUS_DRAFT", "STATUS_LABELS", "load_guide_preset", "bsr_window_auto_size",
    "window_matrix", "auto_window_specs", "select_window_teeth", "arch_ordinal", "bsr_window_local_offset", "build_guide_with_windows", "seat_spec_bsr",
]

PRESET_PATH = Path(__file__).resolve().parents[1] / "config" / "presets" / "guide_bsr_observed.json"
REVIEW_STATUS_DRAFT = "draft"
STATUS_LABELS = ("ESTIMATED", "bsr_observed", "cần bác sĩ duyệt", "RESEARCH ONLY")
_DBL_MIN = 2.2250738585072014e-308   # BSP!0x140b540e0: w_t^2 < DBL_MIN -> vector rỗng


class GuideWindowError(GuideBodyError):
    """Đầu vào cửa sổ/hốc/preset không hợp lệ hoặc tính năng chưa đủ dữ liệu BSR (fail closed)."""


# ---------------------------------------------------------------------------- preset


@dataclass(frozen=True)
class GuidePreset:
    """Preset quan sát BSR (đã kiểm nhãn). ``values[key]["value"]`` + ``["source"]`` (địa chỉ nhị phân)."""

    values: Dict[str, Dict[str, Any]]
    preset_source: str
    requires_doctor_confirmation: bool
    path: str

    def value(self, key: str) -> Any:
        if key not in self.values or "value" not in self.values[key]:
            raise GuideWindowError(f"preset thiếu khóa {key!r}")
        return self.values[key]["value"]

    def source(self, key: str) -> str:
        return str(self.values.get(key, {}).get("source", ""))

    def window_default_size(self) -> Tuple[float, float, float]:
        v = self.value("guide.window.default_size_mm")
        return (float(v[0]), float(v[1]), float(v[2]))


def load_guide_preset(path: Optional[Path] = None) -> GuidePreset:
    p = Path(path) if path is not None else PRESET_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GuideWindowError(f"không đọc được preset {p.name}: {exc}") from exc
    if data.get("preset_source") != "bsr_observed":
        raise GuideWindowError("preset phải có preset_source='bsr_observed'")
    if data.get("requires_doctor_confirmation") is not True:
        raise GuideWindowError("preset phải có requires_doctor_confirmation=true")
    vals = data.get("values")
    if not isinstance(vals, dict) or not vals:
        raise GuideWindowError("preset thiếu 'values'")
    for k, rec in vals.items():
        if not isinstance(rec, dict) or "value" not in rec or not rec.get("source"):
            raise GuideWindowError(f"preset: khóa {k!r} thiếu value/source (mọi giá trị phải kèm địa chỉ nguồn)")
    return GuidePreset(vals, "bsr_observed", True, p.name)


# ---------------------------------------------------------------------------- cửa sổ tự sinh


def _pos(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_, str, bytes)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise GuideWindowError(f"{name}: {x!r} phải là số")
    v = float(x)
    if not math.isfinite(v) or v <= 0.0:
        raise GuideWindowError(f"{name}: {v} phải hữu hạn > 0")
    return v


def bsr_window_auto_size(tooth_width_mm: float, guide_thickness_mm: float,
                         endo_thickness_mm: float) -> Tuple[float, float, float]:
    """``BSP!0x140b540e0``: (0.9·w_t, 1.5·T + 5.0, max(2.0, 3.0·T)), T = max(endo, guide). Tham số bắt buộc."""
    w = _pos(tooth_width_mm, "tooth_width_mm")
    T = max(_pos(guide_thickness_mm, "guide_thickness_mm"), _pos(endo_thickness_mm, "endo_thickness_mm"))
    return (0.9 * w, 1.5 * T + 5.0, max(2.0, 3.0 * T))


def window_matrix(center_lps: Any, x_axis_lps: Any, up_axis_lps: Any) -> np.ndarray:
    """Ma trận cứng 4x4: X = x_axis chuẩn hóa, Y = up chiếu vuông góc X, Z = X × Y, tâm = center."""
    c = np.asarray(center_lps, dtype=np.float64).reshape(-1)
    x = np.asarray(x_axis_lps, dtype=np.float64).reshape(-1)
    up = np.asarray(up_axis_lps, dtype=np.float64).reshape(-1)
    if c.shape != (3,) or x.shape != (3,) or up.shape != (3,) or not (np.all(np.isfinite(c)) and np.all(np.isfinite(x))
                                                                      and np.all(np.isfinite(up))):
        raise GuideWindowError("window_matrix: cần 3 vector 3 số hữu hạn")
    nx = float(np.linalg.norm(x))
    if nx <= 1e-9:
        raise GuideWindowError("window_matrix: trục X suy biến")
    x = x / nx
    y = up - (up @ x) * x
    ny = float(np.linalg.norm(y))
    if ny <= 1e-6 * max(1.0, float(np.linalg.norm(up))):
        raise GuideWindowError("window_matrix: up_axis song song trục X")
    y = y / ny
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, np.cross(x, y), c
    assert_rigid(m, name="window_lps")
    return m


@dataclass(frozen=True)
class ToothLandmarks:
    """Răng có hai điểm mốc (BSR: hai vector 3D ``+0xc0..+0xe8`` của bản ghi răng; [S] gần–xa). LPS mm."""

    fdi: int
    mesial_lps: Any
    distal_lps: Any
    frame_lps: Any = None   # 4x4 cứng: khung răng (cục bộ -> LPS); None = chưa có khung (vị trí cửa sổ ESTIMATED theo mốc)


@dataclass(frozen=True)
class AutoWindowResult:
    windows: Tuple[WindowSpec, ...]
    selected_fdi: Tuple[int, ...]
    skipped: Tuple[Tuple[int, str], ...]
    provenance: Dict[str, Any]
    labels: Tuple[str, ...] = STATUS_LABELS


def arch_ordinal(fdi: int) -> int:
    """Thứ tự răng 0..15 trong cung: 18..11,21..28 (hàm trên) / 48..41,31..38 (hàm dưới). Chiều đếm của BSR là [S]."""
    if isinstance(fdi, (bool, np.bool_)) or not isinstance(fdi, (int, np.integer)):
        raise GuideWindowError(f"FDI phải là số nguyên, nhận {fdi!r}")
    q, n = divmod(int(fdi), 10)
    if q not in (1, 2, 3, 4) or not 1 <= n <= 8:
        raise GuideWindowError(f"FDI {fdi} không phải răng vĩnh viễn (11..48)")
    return 8 - n if q in (1, 4) else 7 + n


@dataclass(frozen=True)
class GingivalCurve:
    """Ordered pairs of gingival landmarks, including the edentulous site.

    A tooth may have multiple consecutive samples. The site FDI identifies
    the supplied ridge landmarks, not a claim that a tooth is present there.
    EXE!140276f50 exposes two margins and two tooth counts. All are explicit.
    """

    fdi: Sequence[int]
    buccal_lps: Any
    lingual_lps: Any
    site_fdi: int
    mesial_teeth: int
    distal_teeth: int
    buccal_margin_mm: float
    lingual_margin_mm: float
    smoothing: float = 0.0


_MAX_CURVE_COORD_MM = 1e150  # AUDIT-V266 P2-3: guard squared norms/polygon cross-products against float64 overflow


def suggest_guide_curve(curve: GingivalCurve, *, insertion_direction: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Draft LPS rim. Extend only as far as the supplied arch, never wrap around.

    V2-66 (Sonnet P2-12) & V2-69 (AUDIT-V266 P2-3): malformed or overflowing numeric input
    raises ``GuideWindowError`` with zero ``RuntimeWarning``.
    """
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return _suggest_guide_curve(curve, insertion_direction=insertion_direction)
    except GuideWindowError:
        raise
    except (ValueError, TypeError, OverflowError, FloatingPointError, FrameError, np.linalg.LinAlgError) as exc:
        if isinstance(exc, GuideBodyError):
            raise
        raise GuideWindowError(f"Đầu vào đường viền nướu không hợp lệ: {exc}") from exc


def _suggest_guide_curve(curve: GingivalCurve, *, insertion_direction: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Draft LPS rim. Extend only as far as the supplied arch, never wrap around."""
    from ivn.guide_body import _validate_polygon
    from ivn.margin_line import filter_margin_pairs

    if not isinstance(curve, GingivalCurve):
        raise GuideWindowError("Cần mốc nướu cho đường viền máng")
    site = arch_ordinal(curve.site_fdi)
    ranks = np.array([arch_ordinal(i) for i in curve.fdi])
    if (site not in ranks or any((i < 30) != (curve.site_fdi < 30) for i in curve.fdi)
            or not (np.all(np.diff(ranks) >= 0) or np.all(np.diff(ranks) <= 0))):
        raise GuideWindowError("Thiếu mốc vị trí mất răng hoặc sai thứ tự FDI trong cung hàm")
    for count in (curve.mesial_teeth, curve.distal_teeth):
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0:
            raise GuideWindowError("Số răng mở rộng phải là số nguyên không âm")
    for value in (curve.buccal_margin_mm, curve.lingual_margin_mm, curve.smoothing):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value) or value < 0 or value > _MAX_CURVE_COORD_MM):
            raise GuideWindowError("Biên nướu và hệ số làm trơn phải hữu hạn, không âm")
    if curve.smoothing > 1:
        raise GuideWindowError("Hệ số làm trơn phải nằm trong [0,1]")
    b, l, w = map(np.asarray, (curve.buccal_lps, curve.lingual_lps, insertion_direction))
    if (b.shape != (len(ranks), 3) or l.shape != b.shape or w.shape != (3,)
            or any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (b, l, w))):
        raise GuideWindowError("Cần từng cặp mốc nướu LPS và hướng lắp hữu hạn")
    b, l, w = b.astype(float), l.astype(float), w.astype(float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if np.max(np.abs(b)) > _MAX_CURVE_COORD_MM or np.max(np.abs(l)) > _MAX_CURVE_COORD_MM:
            raise GuideWindowError("Tọa độ mốc nướu vượt ngưỡng an toàn số học")
        norm = np.linalg.norm(w)
        if not np.isfinite(norm) or norm == 0:
            raise GuideWindowError("Hướng lắp không hợp lệ")
        w /= norm
        across = b - l
        if not np.all(np.isfinite(across)):
            raise GuideWindowError("Tọa độ mốc nướu tràn số khi tính bề rộng cung")
        across -= np.outer(across @ w, w)
        widths = np.linalg.norm(across, axis=1)
        if not np.all(np.isfinite(widths)) or np.any(widths <= 1e-12):
            raise GuideWindowError("Cặp mốc nướu trùng khi chiếu dọc trục lắp")
        directions = across / widths[:, None]
        basis = np.column_stack((directions[0], np.cross(w, directions[0]), w))
        transform = np.eye(4)
        transform[:3, :3] = basis
        assert_rigid(transform, name="gingival_curve_lps")

        def checked(outer, inner):
            ring = np.vstack((outer, inner[::-1]))
            if not np.all(np.isfinite(ring)):
                raise GuideWindowError("Đường viền nướu sinh tọa độ không hữu hạn")
            uv = (ring - ring[0]) @ basis[:, :2]
            if not np.all(np.isfinite(uv)):
                raise GuideWindowError("Hình chiếu đường viền nướu không hữu hạn")
            _validate_polygon(uv)
            return ring

        checked(b, l)  # a crop or a short edge filter must not hide a crossing
        arch = sorted(set(ranks))
        center = arch.index(site)
        # Moving toward the midline increases rank on quadrants 1 and 4 only.
        left, right = int(curve.distal_teeth), int(curve.mesial_teeth)
        if site >= 8:
            left, right = right, left
        selected = np.isin(ranks, arch[max(0, center - left):center + right + 1])
        b, l, directions = b[selected], l[selected], directions[selected]
        checked(b, l)
        checked(b + curve.buccal_margin_mm * directions, l - curve.lingual_margin_mm * directions)

        def side(points, margin):
            pairs = filter_margin_pairs(points, directions, preserve_endpoints=True)
            if len(pairs.points) < 2:
                raise GuideWindowError("Không đủ mốc để giữ hai đầu đường viền nướu")
            return pairs.points + margin * pairs.vectors, np.flatnonzero(selected)[pairs.point_ids].tolist()

        outer, outer_ids = side(b, curve.buccal_margin_mm)
        inner, inner_ids = side(l, -float(curve.lingual_margin_mm))
        ring = checked(outer, inner)
        if curve.smoothing:
            # One Jacobi pass per flank. Preserve terminal landmarks and end caps.
            for flank in (outer, inner):
                flank[1:-1] += curve.smoothing * ((flank[:-2] + flank[2:]) * 0.5 - flank[1:-1])
            ring = checked(outer, inner)
    return ring, dict(source="gingival", status="ESTIMATED", site_fdi=int(curve.site_fdi),
                      selected_fdi=list(dict.fromkeys(int(i) for i in np.asarray(curve.fdi)[selected])),
                      buccal_ids=outer_ids, lingual_ids=inner_ids, smoothing=float(curve.smoothing),
                      mesial_teeth=int(curve.mesial_teeth), distal_teeth=int(curve.distal_teeth),
                      buccal_margin_mm=float(curve.buccal_margin_mm), lingual_margin_mm=float(curve.lingual_margin_mm))


def _curve_edit_points(points: Any) -> np.ndarray:
    # A sequence can mix bool and numbers, which ordinary array inference
    # would coerce to the same numeric type before validation.
    raw = np.asarray(points) if isinstance(points, np.ndarray) else np.asarray(points, dtype=object)
    if (raw.ndim != 2 or raw.shape[1] != 3
            or (raw.dtype.kind == "O" and any(isinstance(value, (bool, np.bool_)) for value in raw.flat))
            or raw.dtype.kind not in "fiuO"):
        raise GuideWindowError("Đường viền cần tọa độ 3D hữu hạn")
    try:
        points = raw.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GuideWindowError("Đường viền cần tọa độ 3D hữu hạn") from exc
    if not np.isfinite(points).all() or np.any(np.abs(points) > _MAX_CURVE_COORD_MM):
        raise GuideWindowError("Đường viền cần tọa độ 3D hữu hạn trong giới hạn số học")
    return points


def try_close_open_curve(points: Any, moved_index: int, *, closed: bool = False) -> Tuple[np.ndarray, bool]:
    """CAD!180186240/180187110: snap only a dragged endpoint, then drop the last point."""
    curve = _curve_edit_points(points)
    if isinstance(moved_index, (bool, np.bool_)) or not isinstance(moved_index, (int, np.integer)):
        raise GuideWindowError("Chỉ số điểm điều khiển phải là số nguyên")
    preset = load_gingiva_preset()["curve"]
    last = len(curve) - 1
    if closed or len(curve) < preset["minimum_close_points"] or moved_index not in (0, last):
        return curve.copy(), closed
    difference = curve[last] - curve[0]
    if difference @ difference <= preset["pick_radius_mm"]**2:
        return curve[:-1].copy(), True
    return curve.copy(), False


def pick_curve_point(points: Any, position: Any) -> Optional[int]:
    """CAD!180186240: nearest control point within the CAD pick radius."""
    curve = _curve_edit_points(points)
    point = _curve_edit_points([position])[0]
    if not len(curve):
        return None
    difference = curve - point
    distance2 = np.einsum("ij,ij->i", difference, difference)
    index = int(np.argmin(distance2))
    radius = load_gingiva_preset()["curve"]["pick_radius_mm"]
    return index if distance2[index] <= radius**2 else None


def pick_curve_segment(points: Any, position: Any, *, closed: bool = False) -> Optional[Tuple[int, np.ndarray]]:
    """CAD!1804a7610: closest interior projection with inclusive t and distance bounds.

    Skip zero-length segments because they have no insertion interval.
    """
    curve = _curve_edit_points(points)
    point = _curve_edit_points([position])[0]
    if len(curve) < 2:
        return None
    if closed:
        curve = np.concatenate((curve, curve[:1]))
    start = curve[:-1]
    edges = np.diff(curve, axis=0)
    length2 = np.einsum("ij,ij->i", edges, edges)
    dot = np.einsum("ij,ij->i", point - start, edges)
    # The BSR overflow branch yields t outside [0, 1] and cannot be picked.
    valid = (length2 > 0) & (dot >= 0) & (dot <= length2)
    t = np.divide(dot, length2, out=np.zeros_like(dot), where=valid)
    projected = start + t[:, None] * edges
    difference = point - projected
    distance2 = np.einsum("ij,ij->i", difference, difference)
    radius = load_gingiva_preset()["curve"]["pick_radius_mm"]
    candidates = np.flatnonzero(valid & (distance2 <= radius**2))
    if not len(candidates):
        return None
    # CAD keeps the later segment on an exact tie.
    best = candidates[::-1][np.argmin(distance2[candidates[::-1]])]
    return int(best), projected[best]


def insert_point_on_subdivided_curve(points: Any, position: Any, *, closed: bool = False,
                                     sampled_points: Any = None, control_starts: Any = None
                                     ) -> Optional[Tuple[int, np.ndarray]]:
    """CAD!180186240: return (floor(i/11)+1, projected point).

    Slicer surface paths may have irregular subdivisions. With explicit sample
    starts, map each picked segment to the corresponding MRML control interval.
    """
    controls = _curve_edit_points(points)
    if len(controls) < 2 or pick_curve_point(controls, position) is not None:
        return None
    subdivisions = load_gingiva_preset()["curve"]["subsegments_per_control_span"]
    if sampled_points is None:
        vertices = np.concatenate((controls, controls[:1])) if closed else controls
        fraction = np.arange(subdivisions) / subdivisions
        samples = vertices[:-1, None] + np.diff(vertices, axis=0)[:, None] * fraction[None, :, None]
        sampled_points = samples.reshape(-1, 3)
        if not closed:
            sampled_points = np.concatenate((sampled_points, controls[-1:]))
    samples = _curve_edit_points(sampled_points)
    hit = pick_curve_segment(samples, position, closed=closed)
    if hit is None:
        return None
    segment, projected = hit
    if control_starts is None:
        index = segment // subdivisions + 1
    else:
        starts = np.asarray(control_starts)
        if (starts.shape != (len(controls),) or starts[0] != 0
                or starts[-1] >= len(samples) or np.any(np.diff(starts) <= 0)):
            return None
        index = int(np.searchsorted(starts, segment, side="right"))
    if not 1 <= index <= len(controls) - int(not closed):
        return None
    return index, projected


def select_window_teeth(present: Sequence[int], implants: Sequence[int], every_x_tooth: int) -> Tuple[int, ...]:
    """Thứ tự răng cần cửa sổ theo ``BSP!0x140b532d0`` -> ``0x140b51fb0``.

    ``present``/``implants``: thứ tự răng (số nguyên, tăng theo cung). S = hợp hai tập, đánh rank 0..N-1; ô implant = 'o'.
    Trước implant đầu: p0 - k*X; sau implant cuối: p_last + k*X; giữa hai implant a < b, mid = (a+b)//2: từ a đi +X khi
    ``< mid``, từ b đi -X khi ``> mid``; cuối cùng ô mid (nếu còn trống) nhận cửa sổ khi khoảng hở tới cửa sổ/implant GẦN NHẤT
    mỗi bên >= 0.5*X - 1 (assembly: thanh ghi a, b được ghi đè bằng vị trí đánh dấu cuối). Không có implant -> rỗng."""
    if isinstance(every_x_tooth, (bool, np.bool_)) or not isinstance(every_x_tooth, (int, np.integer)) or every_x_tooth < 1:
        raise GuideWindowError("every_x_tooth phải là số nguyên >= 1")
    for x in list(present) + list(implants):
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
            raise GuideWindowError(f"thứ tự răng phải là số nguyên, nhận {x!r}")
    x = int(every_x_tooth)
    ids = sorted(set(int(i) for i in present) | set(int(i) for i in implants))
    imp = set(int(i) for i in implants)
    n = len(ids)
    pos = [r for r, t in enumerate(ids) if t in imp]
    if not pos:
        return ()
    mark = set()
    mark.update(range(pos[0] - x, -1, -x))
    mark.update(range(pos[-1] + x, n, x))
    half = 0.5 * x - 1.0
    for a, b in zip(pos, pos[1:]):
        mid = (a + b) // 2
        left, right = a, b
        for r in range(a + x, mid, x):
            mark.add(r)
            left = r
        for r in range(b - x, mid, -x):
            mark.add(r)
            right = r
        if mid not in pos and mid not in mark and mid - left - 1 >= half and right - mid - 1 >= half:
            mark.add(mid)
    return tuple(ids[r] for r in sorted(mark) if ids[r] not in imp)


def bsr_window_local_offset(ordinal: int, size_mm: Sequence[float], preset: GuidePreset) -> np.ndarray:
    """``BSP!0x140b53a30``: tâm hộp trong khung răng = (0, delta - 0.5*H, 0.5*D - c), tức Y thuộc [delta-H, delta], Z thuộc
    [-c, D-c]; delta = delta_group cho thứ tự răng trong nhóm, ngược lại delta_default (preset quan sát)."""
    cfg = preset.value("guide.window.position")
    delta = float(cfg["delta_group_mm"] if int(ordinal) in cfg["group_ordinals"] else cfg["delta_default_mm"])
    _, h, d = (float(x) for x in size_mm)
    return np.array([0.0, delta - 0.5 * h, 0.5 * d - float(cfg["c_mm"])])


def auto_window_specs(teeth: Sequence[ToothLandmarks], *, guide_thickness_mm: float, endo_thickness_mm: float,
                      every_x_tooth: int, up_axis_lps: Any, implant_fdi: Optional[Sequence[int]] = None,
                      start_index: Optional[int] = None, preset: Optional[GuidePreset] = None) -> AutoWindowResult:
    """Cửa sổ tự sinh "mỗi ``every_x_tooth`` răng".

    ``implant_fdi`` (đường BSR): danh sách FDI răng đặt implant (cùng hàm với ``teeth``) -> :func:`select_window_teeth`. Không
    có implant -> không có cửa sổ (như BSR). ``start_index`` (CŨ, không phải BSR, ``DeprecationWarning``): chỉ số start_index,
    +X, +2X... theo thứ tự ``teeth``. Phải cho đúng một trong hai. Răng có w_t^2 < DBL_MIN bị bỏ (như BSR) và ghi vào
    ``skipped``; mọi răng được chọn đều suy biến -> ``GuideWindowError``.
    """
    if isinstance(teeth, (str, bytes)) or not hasattr(teeth, "__len__") or len(teeth) == 0:
        raise GuideWindowError("teeth: cần dãy ToothLandmarks không rỗng")
    for i, t in enumerate(teeth):
        if not isinstance(t, ToothLandmarks):
            raise GuideWindowError(f"teeth[{i}]: phải là ToothLandmarks")
    if isinstance(every_x_tooth, bool) or not isinstance(every_x_tooth, (int, np.integer)) or every_x_tooth < 1:
        raise GuideWindowError("every_x_tooth phải là số nguyên >= 1")
    if (implant_fdi is None) == (start_index is None):
        raise GuideWindowError("cần đúng một trong implant_fdi (quy tắc BSR) hoặc start_index (cũ)")
    ordinals: Dict[int, int] = {}
    if implant_fdi is not None:
        if isinstance(implant_fdi, (str, bytes)) or not hasattr(implant_fdi, "__len__") or len(implant_fdi) == 0:
            raise GuideWindowError("implant_fdi: cần dãy FDI không rỗng (BSR cần >= 1 implant)")
        ordinals = {int(t.fdi): arch_ordinal(t.fdi) for t in teeth}
        if len(ordinals) != len(teeth):
            raise GuideWindowError("teeth: FDI trùng nhau")
        impl = [arch_ordinal(x) for x in implant_fdi]
        if len({int(x) // 10 <= 2 for x in list(ordinals) + list(implant_fdi)}) != 1:
            raise GuideWindowError("teeth và implant_fdi phải cùng một hàm")
        by_ord = {ordinals[int(t.fdi)]: t for t in teeth}
        chosen = [by_ord[o] for o in select_window_teeth(list(by_ord), impl, int(every_x_tooth))]
        rule = "BSP!0x140b532d0 + 0x140b51fb0 (L3): neo vào răng implant; thứ tự răng theo FDI [S]"
    else:
        if isinstance(start_index, bool) or not isinstance(start_index, (int, np.integer)) or not 0 <= start_index < len(teeth):
            raise GuideWindowError(f"start_index phải là số nguyên trong [0, {len(teeth) - 1}]")
        warnings.warn("auto_window_specs(start_index=...) không phải quy tắc BSR; truyền implant_fdi", DeprecationWarning,
                      stacklevel=2)
        chosen = [teeth[i] for i in range(int(start_index), len(teeth), int(every_x_tooth))]
        rule = "CŨ (không phải BSR): start_index do người gọi chọn; quy tắc BSR cần implant_fdi — caller này chưa nối [CXM]"
    wins: List[WindowSpec] = []
    sel: List[int] = []
    skipped: List[Tuple[int, str]] = []
    framed: List[int] = []
    for t in chosen:
        a = np.asarray(t.mesial_lps, dtype=np.float64).reshape(-1)
        b = np.asarray(t.distal_lps, dtype=np.float64).reshape(-1)
        if a.shape != (3,) or b.shape != (3,) or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise GuideWindowError(f"răng {t.fdi}: mốc phải là 3 số hữu hạn")
        d = b - a
        w2 = float(d @ d)
        if w2 < _DBL_MIN:
            skipped.append((int(t.fdi), "w_t^2 < DBL_MIN (BSP!0x140b540e0 trả rỗng)"))
            continue
        size = bsr_window_auto_size(math.sqrt(w2), guide_thickness_mm, endo_thickness_mm)
        if implant_fdi is not None and t.frame_lps is not None:
            try:
                assert_rigid(np.asarray(t.frame_lps, dtype=np.float64), name=f"frame_lps răng {t.fdi}")
            except (FrameError, TypeError, ValueError) as exc:
                raise GuideWindowError(str(exc)) from exc
            frame = np.array(t.frame_lps, dtype=np.float64)
            local = bsr_window_local_offset(ordinals[int(t.fdi)], size, preset if preset is not None else load_guide_preset())
            m = frame.copy()
            m[:3, 3] = frame[:3, 3] + frame[:3, :3] @ local
            framed.append(int(t.fdi))
        else:
            m = window_matrix(0.5 * (a + b), d, up_axis_lps)
        wins.append(WindowSpec(m, size))
        sel.append(int(t.fdi))
    if chosen and not wins:
        raise GuideWindowError("không sinh được cửa sổ nào (mọi răng được chọn đều suy biến)")
    prov = {"size_formula": "BSP!0x140b540e0 (L3)", "every_x_tooth_source": "GuideWindowGeneratedEveryXTooth BSP!0x140279680",
            "selection_rule": rule,
            "placement": "răng có frame_lps: BSP!0x140b53a30 (hướng khung [S]); còn lại: tâm = trung điểm mốc, X dọc mốc, Y dọc up_axis (ESTIMATED)",
            "bsr_placed_fdi": tuple(framed), "every_x_tooth": int(every_x_tooth),
            "start_index": None if start_index is None else int(start_index),
            "implant_fdi": None if implant_fdi is None else tuple(int(x) for x in implant_fdi)}
    return AutoWindowResult(tuple(wins), tuple(sel), tuple(skipped), prov)


# The corner order follows WindowSpec.corners_lps (binary XYZ, Z varies fastest).
_BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                       [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def check_window_clearance(window: WindowSpec, sleeves: Sequence[Any], minimum_mm: float, *,
                           inflation_mm: Optional[Sequence[float]] = None, tolerance_mm: float = 0.) -> float:
    """Conservative clearance to the entire sleeve axis, including lip and CAD reinforcement.

    A box can straddle the axis even when *all* corners are clear. Minimize over
    its triangles, not just the vertices. Reserve grid error on both surfaces.
    """
    def nonnegative(v):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not (
                math.isfinite(v) and v >= 0):
            raise GuideWindowError("Khoảng cách sleeve phải hữu hạn và không âm")
        return float(v)

    required = nonnegative(minimum_mm)
    error = nonnegative(tolerance_mm)
    if inflation_mm is None:
        inflation_mm = [0.] * len(sleeves)
    if not sleeves or len(sleeves) != len(inflation_mm) or not isinstance(window, WindowSpec):
        raise GuideWindowError("Thiếu cửa sổ hoặc dữ liệu sleeve")
    box = window.corners_lps()
    gaps = []
    for sp, extra in zip(sleeves, inflation_mm):
        axis = np.asarray(sp.axis_lps, dtype=float)
        origin = np.asarray(sp.bottom_center_lps, dtype=float)
        if not np.isfinite(origin).all() or not np.isfinite(axis).all() or not np.linalg.norm(axis):
            raise GuideWindowError("Trục sleeve không hợp lệ")
        axis = axis / np.linalg.norm(axis)
        t = (box - origin) @ axis
        rho = min_rho_clipped(box, _BOX_FACES, origin, axis, float(t.min()), float(t.max()))
        diameter = sp.sleeve.outer_diameter_mm
        if sp.sleeve.lip is not None:
            diameter = max(diameter, sp.sleeve.lip.diameter_mm)
        gap = rho - _pos(diameter, "sleeve") / 2 - nonnegative(extra) - 2 * error
        if not math.isfinite(gap) or gap <= 0 or gap < required:
            raise GuideWindowError(f"Cửa sổ chạm sleeve hoặc thiếu khoảng cách ({gap:.3f} mm, cần {required:g} mm)")
        gaps.append(gap)
    return float(min(gaps))


_APERTURE_Z_EPS_MM = 1e-8  # V2-80 (AUDIT-V242 P2-1): SE(3) 1000 mm float64 slack covering +-1e-14..+-1e-9 mm
_APERTURE_XY_EPS_MM = 1e-9  # V2-98 (XA-W11W13 M): SE(3) 1000 mm float64 XY slack at tolerance=0
_APERTURE_MIN_AREA2 = 1e-24  # ||(p1-p0) x (p2-p0)||^2 > 1e-24 (drops degenerate zero-area triangles)


def _clip_aperture_z(tri, depth):
    """Clip straddlers before projection. A Z-range prefilter alone leaves
    the far end of an oblique triangle in both the SAT and the sections.
    """
    if (
        tri is None
        or isinstance(tri, (bool, np.bool_, str, bytes))
        or isinstance(depth, (bool, np.bool_, str, bytes))
    ):
        raise GuideWindowError("_clip_aperture_z: cần mảng tam giác (M, 3, 3) và độ sâu hữu hạn >= 0")
    arr = np.asarray(tri)
    if arr.dtype == np.dtype(bool) or np.iscomplexobj(arr) or arr.dtype.kind not in "fiu":
        raise GuideWindowError("_clip_aperture_z: tam giác phải có kiểu số thực")
    if arr.ndim != 3 or arr.shape[1:] != (3, 3):
        raise GuideWindowError(f"_clip_aperture_z: cần shape (M, 3, 3), nhận {arr.shape}")
    try:
        d_val = float(depth)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GuideWindowError("_clip_aperture_z: depth không hợp lệ") from exc
    if not math.isfinite(d_val) or d_val < 0.0:
        raise GuideWindowError("_clip_aperture_z: depth phải hữu hạn và >= 0")
    tri_f = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(tri_f)):
        raise GuideWindowError("_clip_aperture_z: tọa độ tam giác chứa NaN/Inf")
    if len(tri_f) == 0:
        return np.empty((0, 3, 3), dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z = tri_f[:, :, 2]
        # AUDIT-V242 P2-1 / V2-80: clip both `inside` and `crossing` against the same
        # `slack = depth + _APERTURE_Z_EPS_MM` plane so vertices within +-1e-14..+-1e-9 mm
        # never flip decision across SE(3) ||t|| = 1000 mm transforms (~1e-13..3e-12 mm roundoff).
        slack = d_val + _APERTURE_Z_EPS_MM
        inside = (np.abs(z) <= slack).all(axis=1)
        crossing = ~inside & (z.min(axis=1) <= slack) & (z.max(axis=1) >= -slack)
        pieces = []
        for polygon in tri_f[crossing]:
            for sign in (-1.0, 1.0):
                clipped = []
                for i, end in enumerate(polygon):
                    start = polygon[i - 1]
                    a = sign * float(start[2]) - slack
                    b = sign * float(end[2]) - slack
                    if (a < 0.0 and b > 0.0) or (a > 0.0 and b < 0.0):
                        denom = a - b
                        t_clip = min(max(a / denom, 0.0), 1.0) if denom != 0.0 else 0.5
                        clipped.append(start + t_clip * (end - start))
                    if b <= 0.0:
                        clipped.append(end)
                polygon = clipped
            for i in range(2, len(polygon)):
                p0, p1, p2 = polygon[0], polygon[i - 1], polygon[i]
                area2 = np.cross(p1 - p0, p2 - p0)
                if float(np.dot(area2, area2)) > _APERTURE_MIN_AREA2:
                    pieces.append((p0, p1, p2))
        in_tri = tri_f[inside]
        if len(in_tri) > 0:
            in_cr = np.cross(in_tri[:, 1] - in_tri[:, 0], in_tri[:, 2] - in_tri[:, 0])
            in_tri = in_tri[np.einsum("ij,ij->i", in_cr, in_cr) > _APERTURE_MIN_AREA2]
        return np.concatenate((in_tri, np.asarray(pieces, dtype=np.float64).reshape(-1, 3, 3)))


def _opening_profile(vertices, faces, window, tolerance):
    """Measure the unobstructed aperture projected along local Z, in mm.

    Test the full inner rectangle against every projected triangle with the
    separating axis theorem. This catches slivers and bridges between sections.
    The section endpoints below come from intersections with STL edges.
    """
    if not isinstance(window, WindowSpec):
        raise GuideWindowError("_opening_profile: cần WindowSpec")
    if isinstance(tolerance, (bool, np.bool_, str, bytes)) or not isinstance(
        tolerance, (int, float, np.integer, np.floating)
    ):
        raise GuideWindowError(f"tolerance: {tolerance!r} phải là số")
    tol_f = float(tolerance)
    if not math.isfinite(tol_f) or tol_f < 0.0:
        raise GuideWindowError(f"tolerance: {tol_f} phải hữu hạn >= 0")
    tol = 0.0 if tol_f == 0.0 else _pos(tolerance, "tolerance")
    v_arr = np.asarray(vertices)
    f_arr = np.asarray(faces)
    if (
        v_arr.dtype == np.dtype(bool)
        or np.iscomplexobj(v_arr)
        or v_arr.dtype.kind not in "fiu"
        or v_arr.ndim != 2
        or v_arr.shape[1] != 3
        or len(v_arr) == 0
    ):
        raise GuideWindowError("_opening_profile: vertices không hợp lệ")
    if (
        f_arr.dtype == np.dtype(bool)
        or np.iscomplexobj(f_arr)
        or f_arr.dtype.kind not in "iu"
        or f_arr.ndim != 2
        or f_arr.shape[1] != 3
        or len(f_arr) == 0
    ):
        raise GuideWindowError("_opening_profile: faces không hợp lệ")
    vertices = np.ascontiguousarray(v_arr, dtype=np.float64)
    faces = np.ascontiguousarray(f_arr, dtype=np.int64)
    if not np.all(np.isfinite(vertices)) or int(faces.min()) < 0 or int(faces.max()) >= len(vertices):
        raise GuideWindowError("_opening_profile: tọa độ hoặc chỉ số mặt không hợp lệ")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        q = window.local(vertices)
        if not np.all(np.isfinite(q)):
            raise GuideWindowError("_opening_profile: tọa độ cục bộ cửa sổ tràn số")
        half = window.half_mm
        inner = half[:2] - tol
        if np.any(inner <= 0):
            raise GuideWindowError("Không phân giải được mép cửa sổ")
        tri = q[faces]
        near = (tri[:, :, :2].min(axis=1) <= half[:2] + tol + _APERTURE_XY_EPS_MM).all(axis=1)
        near &= (tri[:, :, :2].max(axis=1) >= -half[:2] - tol - _APERTURE_XY_EPS_MM).all(axis=1)
        tri = _clip_aperture_z(tri[near], float(half[2]))
        xy = tri[:, :, :2]
        inner_sat = np.maximum(inner - _APERTURE_XY_EPS_MM, 0.0)
        overlap = (xy.min(axis=1) < inner_sat).all(axis=1) & (xy.max(axis=1) > -inner_sat).all(axis=1)
        for i in range(3):
            edge = xy[:, i] - xy[:, i-1]
            normal = np.column_stack((-edge[:, 1], edge[:, 0]))
            radius = abs(normal) @ inner_sat
            dots = np.einsum("ijk,ik->ij", xy, normal)
            overlap &= (radius == 0) | ((dots.min(axis=1) < radius) & (dots.max(axis=1) > -radius))
        if overlap.any():
            raise GuideWindowError("Cửa sổ bị bít hoặc không xuyên hết thân máng")

        a, b = tri.reshape(-1, 3), np.roll(tri, 1, axis=1).reshape(-1, 3)

        def section(axis, position):
            j = 1 - axis
            use = (a[:, j] <= position) & (b[:, j] >= position) & (a[:, j] != b[:, j])
            use |= (a[:, j] >= position) & (b[:, j] <= position) & (a[:, j] != b[:, j])
            start, delta = a[use], b[use] - a[use]
            points = start + ((position - start[:, j]) / delta[:, j])[:, None] * delta
            sides = []
            for sign in (-1, 1):
                side = points[points[:, axis] * sign > 0]
                if not len(side):
                    raise GuideWindowError("Thiếu mép cửa sổ trên STL")
                tip = side[np.argmin(side[:, axis] * sign)]
                if abs(tip[axis] * sign - half[axis]) > tol + _APERTURE_XY_EPS_MM or abs(tip[2]) > half[2] + tol + _APERTURE_Z_EPS_MM:
                    raise GuideWindowError("Mép cửa sổ STL sai vị trí hoặc vượt cận lưới")
                sides.append(tip)
            return np.array(sides)

        horizontal, vertical = section(0, 0.), section(1, 0.)
        # Measure the width axis using the midpoints between the two height edges.
        left, right = (section(1, sign * inner[0] / 2).mean(axis=0) for sign in (-1, 1))
        for sign in (-1, 1):
            section(0, sign * inner[1] / 2)
        frame = window.matrix_lps
        x_direction = frame[:3, :2] @ (right - left)[:2]
        x_norm = float(np.linalg.norm(x_direction))
        if not math.isfinite(x_norm) or x_norm <= 1e-12:
            raise GuideWindowError("Hướng trục X cửa sổ trên STL suy biến")
        center = np.array([horizontal[:, 0].mean(), vertical[:, 1].mean(),
                           np.concatenate((horizontal, vertical))[:, 2].mean()])
        # Nearest actual STL corner vertices, counterclockwise in the aperture plane.
        corners = []
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            distance = np.max(abs(q[:, :2] - half[:2] * [sx, sy]), axis=1)
            distance[abs(q[:, 2]) > half[2] + _APERTURE_Z_EPS_MM] = np.inf
            k = int(np.argmin(distance))
            if distance[k] > tol + _APERTURE_XY_EPS_MM:
                raise GuideWindowError("Không xác định được bốn góc cửa sổ trên STL")
            corners.append(vertices[k].tolist())
        return dict(width_mm=float(horizontal[1, 0] - horizontal[0, 0]),
                    height_mm=float(vertical[1, 1] - vertical[0, 1]),
                    center_lps=(frame[:3, :3] @ center + frame[:3, 3]).tolist(),
                    corners_lps=corners, x_axis_lps=(x_direction / x_norm).tolist(),
                    azimuth_deg=math.degrees(math.atan2(x_direction[1], x_direction[0])),
                    source="STL", through=True)


@dataclass(frozen=True)
class WindowDrillStop:
    """One explicitly selected removable collar on the integral guide tube."""

    sequence: DrillingSequence
    step_index: int
    opening_direction_lps: Tuple[float, float, float]
    radial_relief_mm: float = 0.


def drill_stop_pocket(request: WindowDrillStop, gap_mm: float, spacing_mm: float):
    """Extend the tube coronally, keeping the kit shoulder at its original LPS plane.

    The guide gets a circular counterbore. The removable C-shaped collar is
    validated independently and is never fused into the guide STL.
    """
    if not isinstance(request, WindowDrillStop) or not isinstance(request.sequence, DrillingSequence):
        raise GuideWindowError("drill-stop cần kit, sleeve và trình tự khoan đã đối chiếu")
    seq = request.sequence
    try:
        stop = _require_c_stop(seq)
        collar = build_drill_stop_mesh(seq, step_index=request.step_index,
                                       opening_direction_lps=request.opening_direction_lps)
        check_catalog_guide(seq.catalog_review, (seq.plan,), (seq.sleeve,), seq.kit)
    except (CatalogError, GuideError, ValueError, TypeError, ArithmeticError) as exc:
        raise GuideWindowError(f"drill-stop không hợp lệ: {exc}") from exc
    gap = _pos(gap_mm, "Khe đường kính cữ")
    step = seq.steps[request.step_index - 1]
    base = seq.sleeve
    if base.lip is not None:
        raise GuideWindowError("drill-stop cần ống liền không vành, không được xóa vành sleeve")
    if step.collar_height_mm < 2 * _pos(spacing_mm, "spacing_mm"):
        raise GuideWindowError("Lưới quá thô để phân giải chiều cao hốc drill-stop")
    relief = request.radial_relief_mm
    if (isinstance(relief, (bool, np.bool_)) or not isinstance(relief, (float, int, np.floating, np.integer))
            or not math.isfinite(relief) or relief < 0):
        raise GuideWindowError("drill-stop cần khoảng bù bán kính hữu hạn không âm")
    # Match guide_body._condition_iso_nodes. A sample very close to zero
    # can move the interpolated floor towards the collar by this amount.
    # Keep the kit reference plane unchanged for the actual collision test.
    axial = float(spacing_mm * np.finfo(np.float32).eps ** .25)
    if base.height_mm <= axial:
        raise GuideWindowError("Chiều cao ống quá nhỏ cho vai hốc drill-stop")
    seat = SleeveSeatSpec(stop.outer_diameter_mm + gap + 2 * relief, base.inner_diameter_mm + gap,
                          "coronal", base.height_mm - axial)
    if stop.outer_diameter_mm <= seat.channel_diameter_mm:
        raise GuideWindowError("Cữ drill-stop không tựa được trên vai hốc")
    wall = (base.outer_diameter_mm - seat.seat_diameter_mm) / 2
    if wall < stop.min_wall_mm:
        raise GuideWindowError("Thành quanh hốc drill-stop quá mỏng theo kit")
    housing = replace(base, height_mm=base.height_mm + step.collar_height_mm)
    info = dict(kit_ref=seq.kit.kit_ref, sleeve_ref=seq.kit.sleeve_ref, implant_ref=seq.kit.implant_ref,
                source=seq.kit.source, catalog_version=seq.kit.catalog_version, step=asdict(step),
                stop=asdict(stop), sleeve=asdict(base), opening_direction_lps=list(request.opening_direction_lps),
                collar_euler=collar.euler_characteristic, collar_self_intersections=collar.self_intersections,
                pocket=asdict(seat), radial_relief_mm=relief, axial_relief_mm=axial,
                nominal_wall_mm=wall, status="ESTIMATED",
                requires_doctor_confirmation=True)
    return place_sleeve(seq.plan, housing), seat, info


def check_drill_stop(request, body, sleeves, vertices, faces):
    """Recheck the kit and the entire radial envelope on the preview or rounded STL."""
    stop = _require_c_stop(getattr(request, "sequence", None))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        tube, seat, info = drill_stop_pocket(request, body.params["bore_gap_mm"], body.params["spacing_mm"])
        if tuple(sleeves) != (tube,) or body.params["seats"] != [asdict(seat)]:
            raise GuideWindowError("Hốc drill-stop không khớp sleeve hoặc pose")
        expected = body.params["n_windows"] + 1
        if body.checks["genus"] != expected:
            raise GuideWindowError(f"Máng có cữ cần {expected} lỗ xuyên, đo được {body.checks['genus']}")
        raw_axis = -np.asarray(tube.axis_lps, dtype=np.float64)
        ax_norm = float(np.linalg.norm(raw_axis))
        if not math.isfinite(ax_norm) or ax_norm <= 1e-12:
            raise GuideWindowError("Trục ống drill-stop không hợp lệ")
        axis = raw_axis / ax_norm
        origin = np.asarray(tube.bottom_center_lps, dtype=np.float64)
        v_arr = np.ascontiguousarray(np.asarray(vertices, dtype=np.float64))
        f_arr = np.ascontiguousarray(np.asarray(faces, dtype=np.int64))
        if not np.all(np.isfinite(v_arr)) or not np.all(np.isfinite(origin)):
            raise GuideWindowError("Tọa độ kiểm tra drill-stop không hữu hạn")
        shoulder = request.sequence.sleeve.height_mm
        top = tube.sleeve.height_mm
        # Exact triangle minimum over the collar span, including the shoulder.
        rho = min_rho_clipped(v_arr, f_arr, origin, axis, shoulder, top)
        gap = rho - stop.outer_diameter_mm / 2
        if not math.isfinite(gap) or gap <= 0 or rho > seat.seat_diameter_mm / 2 + body.checks["tolerance_mm"]:
            raise GuideWindowError(f"Cữ chạm thành hoặc không đo được hốc drill-stop (khe {gap:.6g} mm)")
        tolerance = body.checks["tolerance_mm"]
        channel = min_rho_clipped(v_arr, f_arr, origin, axis, 0., shoulder)
        if not math.isfinite(channel) or channel <= max(s.drill_diameter_mm for s in request.sequence.steps) / 2:
            raise GuideWindowError("Kênh drill-stop bị hẹp hoặc chạm mũi")
        # Finding #8: intersect shoulder triangles with the oriented SOLID C-shaped collar footprint
        # (explicitly excluding the angular opening sector |theta| < half_gap around local +X_collar).
        collar_pose = _collar_frame(request.sequence, request.opening_direction_lps)
        x_c = collar_pose[:3, 0]
        y_c = collar_pose[:3, 1]
        z_c = collar_pose[:3, 2]
        if float(np.dot(z_c, axis)) < 1.0 - 1e-6:
            raise GuideWindowError("Khung cữ drill-stop không đồng trục với ống dẫn")
        half_gap = math.radians(stop.opening_angle_deg) / 2.0
        solid_span = math.tau - 2.0 * half_gap
        if not math.isfinite(solid_span) or solid_span <= 0.0:
            raise GuideWindowError("Góc mở cữ drill-stop không hợp lệ")

        r_in = max(seat.channel_diameter_mm, stop.inner_diameter_mm) / 2.0
        r_out = stop.outer_diameter_mm / 2.0
        if r_out <= r_in:
            raise GuideWindowError("Bán kính vành tựa cữ drill-stop không dương")
        tol_z = tolerance + _APERTURE_Z_EPS_MM
        spacing = float(body.params["spacing_mm"])

        local = v_arr - origin
        coords_c = np.column_stack((local @ x_c, local @ y_c, local @ z_c))
        tri_c = coords_c[f_arr]
        tri_h = tri_c[:, :, 2]
        e01 = tri_c[:, 1] - tri_c[:, 0]
        e02 = tri_c[:, 2] - tri_c[:, 0]
        tri_cross = np.cross(e01, e02)
        tri_area2 = np.linalg.norm(tri_cross, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            tri_nz = np.where(tri_area2 > 1e-18, tri_cross[:, 2] / np.where(tri_area2 > 1e-18, tri_area2, 1.0), 0.0)
        flat_cand_mask = (
            (tri_h.min(axis=1) <= shoulder + tol_z)
            & (tri_h.max(axis=1) >= shoulder - tol_z)
            & (tri_nz >= 0.707)
            & (tri_area2 > 1e-18)
        )
        if not np.any(flat_cand_mask):
            raise GuideWindowError("Không đo được mặt vai tựa drill-stop hướng về phía miệng đúng chiều cao")

        # AUDIT-V2121R P1-1: exact fine 2D polar Z-buffer over the solid C-collar footprint
        # [r_in, r_out] x [half_gap, 2*pi - half_gap]. Include all upward-facing surfaces up to
        # the pocket top so steeper surfaces properly occlude anything beneath them and multi-layer
        # stacked overhangs record max_z once per polar pixel (union XY area <= 100% guaranteed).
        zbuf_mask = (
            (tri_h.min(axis=1) <= max(top, shoulder + tol_z))
            & (tri_h.max(axis=1) >= shoulder - tol_z)
            & (tri_nz > 1e-6)
            & (tri_area2 > 1e-18)
        )
        cand_tri = tri_c[zbuf_mask]
        cand_nz = tri_nz[zbuf_mask]
        cand_det = tri_cross[zbuf_mask, 2]

        n_bins = 24
        n_r = max(64, min(320, int(math.ceil((r_out - r_in) / 0.01))))
        bin_arc = r_out * (solid_span / float(n_bins))
        n_th_per_bin = max(6, min(48, int(math.ceil(bin_arc / 0.02))))
        n_th = n_bins * n_th_per_bin

        r_edges = np.linspace(r_in, r_out, n_r + 1)
        dr = (r_out - r_in) / float(n_r)
        dtheta = solid_span / float(n_th)
        r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
        th_centers = half_gap + (np.arange(n_th, dtype=np.float64) + 0.5) * dtheta
        px = r_centers[:, None] * np.cos(th_centers)[None, :]
        py = r_centers[:, None] * np.sin(th_centers)[None, :]
        pixel_area_r = 0.5 * (r_edges[1:] ** 2 - r_edges[:-1] ** 2) * dtheta

        xy = cand_tri[:, :, :2]
        r_verts = np.hypot(xy[:, :, 0], xy[:, :, 1])
        r_tri_max = r_verts.max(axis=1)
        x0_all, y0_all = xy[:, 0, 0], xy[:, 0, 1]
        dx1_all, dy1_all = xy[:, 1, 0] - x0_all, xy[:, 1, 1] - y0_all
        dx2_all, dy2_all = xy[:, 2, 0] - x0_all, xy[:, 2, 1] - y0_all
        inv_det_all = 1.0 / cand_det
        u_org = (-dy2_all * x0_all + dx2_all * y0_all) * inv_det_all
        v_org = (dy1_all * x0_all - dx1_all * y0_all) * inv_det_all
        contains_org = (u_org >= -1e-9) & (v_org >= -1e-9) & (u_org + v_org <= 1.0 + 1e-9)
        r_edge_min = r_verts.min(axis=1)
        for ea, eb in ((0, 1), (1, 2), (2, 0)):
            pa = xy[:, ea, :]
            seg = xy[:, eb, :] - pa
            seg_len2 = np.einsum("ij,ij->i", seg, seg)
            t_seg = np.where(
                seg_len2 > 1e-24,
                np.clip(-np.einsum("ij,ij->i", pa, seg) / np.where(seg_len2 > 1e-24, seg_len2, 1.0), 0.0, 1.0),
                0.0,
            )
            closest = pa + t_seg[:, None] * seg
            r_edge_min = np.minimum(r_edge_min, np.hypot(closest[:, 0], closest[:, 1]))
        r_tri_min = np.where(contains_org, 0.0, r_edge_min)

        ann_keep = (r_tri_max >= r_in - 1e-9) & (r_tri_min <= r_out + 1e-9)
        if not np.any(ann_keep):
            raise GuideWindowError(
                "Không đo được vai tựa drill-stop trên vùng vành cữ đặc (loại trừ góc mở cữ)"
            )
        cand_tri = cand_tri[ann_keep]
        cand_nz = cand_nz[ann_keep]
        inv_det = inv_det_all[ann_keep]
        r_tri_min = r_tri_min[ann_keep]
        r_tri_max = r_tri_max[ann_keep]

        ir0_arr = np.clip(np.floor((r_tri_min - r_in) / dr).astype(np.int64) - 1, 0, n_r)
        ir1_arr = np.clip(np.ceil((r_tri_max - r_in) / dr).astype(np.int64) + 1, 0, n_r)
        xmin_arr = cand_tri[:, :, 0].min(axis=1)
        xmax_arr = cand_tri[:, :, 0].max(axis=1)
        ymin_arr = cand_tri[:, :, 1].min(axis=1)
        ymax_arr = cand_tri[:, :, 1].max(axis=1)
        # atan2(y, x) mod 2*pi is smooth & edge-monotone on any bbox avoiding {(x, 0): x >= 0}.
        no_cut = (ymin_arr > 0.0) | (ymax_arr < 0.0) | (xmax_arr < 0.0)
        it0_arr = np.zeros(len(cand_tri), dtype=np.int64)
        it1_arr = np.full(len(cand_tri), n_th, dtype=np.int64)
        if np.any(no_cut):
            nc_idx = np.flatnonzero(no_cut)
            c_ths = np.stack(
                [
                    np.mod(np.arctan2(ymin_arr[nc_idx], xmin_arr[nc_idx]), math.tau) - half_gap,
                    np.mod(np.arctan2(ymin_arr[nc_idx], xmax_arr[nc_idx]), math.tau) - half_gap,
                    np.mod(np.arctan2(ymax_arr[nc_idx], xmin_arr[nc_idx]), math.tau) - half_gap,
                    np.mod(np.arctan2(ymax_arr[nc_idx], xmax_arr[nc_idx]), math.tau) - half_gap,
                ],
                axis=1,
            )
            it0_arr[nc_idx] = np.clip(np.floor(c_ths.min(axis=1) / dtheta).astype(np.int64) - 1, 0, n_th)
            it1_arr[nc_idx] = np.clip(np.ceil(c_ths.max(axis=1) / dtheta).astype(np.int64) + 1, 0, n_th)

        z_buf = np.full((n_r, n_th), -np.inf, dtype=np.float64)
        nz_buf = np.zeros((n_r, n_th), dtype=np.float64)
        bary_eps = 1e-9
        z_tie_eps = 1e-7
        for k_tri in range(len(cand_tri)):
            r0_i, r1_i = int(ir0_arr[k_tri]), int(ir1_arr[k_tri])
            t0_i, t1_i = int(it0_arr[k_tri]), int(it1_arr[k_tri])
            if r1_i <= r0_i or t1_i <= t0_i:
                continue
            tri_k = cand_tri[k_tri]
            x0_k, y0_k, z0_k = float(tri_k[0, 0]), float(tri_k[0, 1]), float(tri_k[0, 2])
            dx1_k = float(tri_k[1, 0]) - x0_k
            dy1_k = float(tri_k[1, 1]) - y0_k
            dz1_k = float(tri_k[1, 2]) - z0_k
            dx2_k = float(tri_k[2, 0]) - x0_k
            dy2_k = float(tri_k[2, 1]) - y0_k
            dz2_k = float(tri_k[2, 2]) - z0_k
            idet_k = float(inv_det[k_tri])
            nz_k = float(cand_nz[k_tri])

            sub_x = px[r0_i:r1_i, t0_i:t1_i] - x0_k
            sub_y = py[r0_i:r1_i, t0_i:t1_i] - y0_k
            u_b = (dy2_k * sub_x - dx2_k * sub_y) * idet_k
            v_b = (-dy1_k * sub_x + dx1_k * sub_y) * idet_k
            hit = (u_b >= -bary_eps) & (v_b >= -bary_eps) & (u_b + v_b <= 1.0 + bary_eps)
            if not np.any(hit):
                continue
            u_cl = np.maximum(u_b[hit], 0.0)
            v_cl = np.maximum(v_b[hit], 0.0)
            uv_sum = u_cl + v_cl
            over = uv_sum > 1.0
            if np.any(over):
                u_cl[over] /= uv_sum[over]
                v_cl[over] /= uv_sum[over]
            z_i = z0_k + u_cl * dz1_k + v_cl * dz2_k

            z_sub = z_buf[r0_i:r1_i, t0_i:t1_i]
            nz_sub = nz_buf[r0_i:r1_i, t0_i:t1_i]
            z_cur = z_sub[hit]
            nz_cur = nz_sub[hit]
            higher = z_i > z_cur + z_tie_eps
            tie_flatter = (np.abs(z_i - z_cur) <= z_tie_eps) & (nz_k > nz_cur)
            if np.any(higher) or np.any(tie_flatter):
                z_sub[hit] = np.where(higher, z_i, z_cur)
                nz_sub[hit] = np.where(higher | tie_flatter, nz_k, nz_cur)

        valid_pix = (nz_buf >= 0.707) & (np.abs(z_buf - shoulder) <= tol_z)
        if not np.any(valid_pix):
            raise GuideWindowError(
                "Không đo được vai tựa drill-stop trên vùng vành cữ đặc (loại trừ góc mở cữ)"
            )

        col_areas = (valid_pix * pixel_area_r[:, None]).sum(axis=0)
        bin_areas = col_areas.reshape(n_bins, n_th_per_bin).sum(axis=1)
        bearing_area = float(bin_areas.sum())

        r_margin = min(tolerance, 0.25 * (r_out - r_in))
        r_lo_req = r_in + r_margin
        r_hi_req = r_out - r_margin
        nominal_inner_area = 0.5 * max(0.0, r_hi_req * r_hi_req - r_lo_req * r_lo_req) * solid_span
        if nominal_inner_area <= 0.0:
            nominal_inner_area = 0.5 * (r_out * r_out - r_in * r_in) * solid_span
        if not math.isfinite(bearing_area) or bearing_area < 0.5 * nominal_inner_area:
            raise GuideWindowError(
                f"Diện tích tựa vai drill-stop trên vùng vành cữ đặc quá nhỏ "
                f"({bearing_area:.3f} mm² < 50% vùng chuẩn {nominal_inner_area:.3f} mm²)"
            )

        half_nominal_area = 0.5 * nominal_inner_area
        wing_area_floor = 0.5 * half_nominal_area
        left_wing_area = float(bin_areas[: n_bins // 2].sum())
        right_wing_area = float(bin_areas[n_bins // 2 :].sum())
        if left_wing_area < wing_area_floor or right_wing_area < wing_area_floor:
            raise GuideWindowError(
                f"Diện tích tựa vai drill-stop không đối xứng giữa hai cánh vành cữ đặc "
                f"(trái={left_wing_area:.3f} mm², phải={right_wing_area:.3f} mm², "
                f"mỗi cánh cần >= {wing_area_floor:.3f} mm²)"
            )

        bin_area_floor = 0.25 * (nominal_inner_area / float(n_bins))
        covered_mask = bin_areas >= bin_area_floor
        n_covered = int(np.count_nonzero(covered_mask))
        coverage_frac = n_covered / float(n_bins)
        left_wing = int(np.count_nonzero(covered_mask[: n_bins // 2]))
        right_wing = int(np.count_nonzero(covered_mask[n_bins // 2 :]))
        if coverage_frac < 0.80 or left_wing < int(0.75 * (n_bins // 2)) or right_wing < int(0.75 * (n_bins // 2)):
            raise GuideWindowError(
                f"Phân bố góc tựa vai drill-stop trên vành cữ đặc không đủ "
                f"({n_covered}/{n_bins} cung đạt diện tích tối thiểu, trái={left_wing}, phải={right_wing})"
            )

        thickness = _pos(body.checks["min_thickness_mm"], "Thành đo được")
        if thickness < stop.min_wall_mm:
            raise GuideWindowError("Thành máng có cữ mỏng hơn ngưỡng kit")
        return dict(
            info,
            radial_clearance_mm=gap,
            shoulder_measured_mm=float(z_buf[valid_pix].max()),
            solid_bearing_area_mm2=bearing_area,
            solid_angular_coverage=coverage_frac,
        )


def measure_window_stl(path: Path, body: GuideBodyResult, windows: Sequence[WindowSpec],
                       sleeves: Sequence[Any], *, minimum_clearance_mm: float, minimum_wall_mm: float,
                       drill_stop: Optional[WindowDrillStop] = None) -> dict:
    """Reopen the binary draft. Any missing evidence blocks publication."""
    if drill_stop is not None:
        stop = _require_c_stop(getattr(drill_stop, "sequence", None))
    try:
        v, f = load_mesh(path, strict=True)
    except MeshIOError as exc:
        raise GuideWindowError(f"STL không hợp lệ: {exc}") from exc
    params, checks = body.params, body.checks
    if not windows or len(windows) != params["n_windows"] or len(sleeves) != params["n_sleeves"]:
        raise GuideWindowError("Số cửa sổ hoặc sleeve không khớp")
    topology = mesh_topology_report(v, f)
    if (not topology.is_closed_manifold or topology.n_components != 1 or topology.n_zero_area_faces
            or topology.signed_volume is None or topology.signed_volume <= 0
            or topology.genus != len(windows) + len(sleeves)):
        raise GuideWindowError(f"STL phải kín một mảnh và đúng số lỗ xuyên (Euler={topology.euler_characteristic})")
    tolerance = _pos(checks["tolerance_mm"], "tolerance_mm")
    inflation = (checks.get("thin_opening") or {}).get("housing_inflate_mm")
    measurements = []
    for window in windows:
        gap = check_window_clearance(window, sleeves, minimum_clearance_mm, inflation_mm=inflation,
                                     tolerance_mm=tolerance)
        measurements.append(dict(_opening_profile(v, f, window, tolerance), sleeve_clearance_bound_mm=gap))
    if _brush_intersection_count(v, f):
        raise GuideWindowError("STL tự giao")
    thickness = _pos(params["thickness_mm"], "thickness_mm")
    spacing = _pos(params["spacing_mm"], "spacing_mm")
    minimum = max(_pos(minimum_wall_mm, "Thành tối thiểu"), thickness - checks["thickness_tolerance_mm"])
    extra = {}
    if drill_stop is not None:
        extra["drill_stop"] = check_drill_stop(drill_stop, body, sleeves, v, f)
        minimum = max(minimum, stop.min_wall_mm)
    stats = {}
    measured, _ = min_wall_thickness(v, f, cap_mm=thickness, spacing_mm=spacing, sample_spacing_mm=spacing,
                                     fail_below_mm=minimum, stats=stats, fail_fast=True)
    if stats["n_invalid"] or not math.isfinite(measured) or measured < minimum:
        raise GuideWindowError(f"Thành STL mỏng hoặc không đo được ({measured:.3f} mm, cần {minimum:.3f} mm)")
    return dict(n_windows=len(windows), window_measurements=measurements, min_wall_stl_mm=float(measured),
                required_wall_mm=minimum, required_clearance_mm=minimum_clearance_mm,
                closed_manifold=True, n_components=topology.n_components, n_boundary_edges=topology.n_boundary_edges,
                euler_characteristic=topology.euler_characteristic, self_intersections=0, **extra)


# ---------------------------------------------------------------------------- điều phối


@dataclass(frozen=True)
class GuideWindowResult:
    body: GuideBodyResult
    windows: Tuple[WindowSpec, ...]
    seats: Tuple[Optional[SleeveSeatSpec], ...]
    provenance: Dict[str, Any]
    labels: Tuple[str, ...] = STATUS_LABELS
    review_status: str = REVIEW_STATUS_DRAFT
    requires_doctor_confirmation: bool = True
    timings_s: Dict[str, float] = field(default_factory=dict)


def _verify_window_opening(
    vertices: np.ndarray,
    faces: np.ndarray,
    window: WindowSpec,
    tol: float,
) -> dict:
    """Verify unobstructed window opening and closed 4-edge rim (Finding #7)."""
    try:
        return _opening_profile(vertices, faces, window, tol)
    except GuideWindowError:
        if float(window.size_mm[1]) <= float(window.size_mm[2]):
            raise
        # BSR/occlusal windows with Y > Z orient Y along occlusal +up; on a horizontal roof
        # the through-hole runs along local Y with a closed 4-edge rim in local XZ.
        rot_y_to_z = np.array(
            [[1.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.0],
             [0.0, -1.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        alt_window = WindowSpec(
            window.matrix_lps @ rot_y_to_z,
            (window.size_mm[0], window.size_mm[2], window.size_mm[1]),
        )
        return _opening_profile(vertices, faces, alt_window, tol)


def _obb_sat_separated(wi: WindowSpec, wj: WindowSpec, tol: float) -> bool:
    """Exact 15-axis 3D Separating Axis Theorem (SAT) OBB-OBB separation test (P2-1 / P3-1)."""
    if not isinstance(wi, WindowSpec) or not isinstance(wj, WindowSpec):
        raise GuideWindowError("_obb_sat_separated: cần hai WindowSpec hợp lệ")
    if (
        isinstance(tol, (bool, np.bool_, str, bytes))
        or not isinstance(tol, (int, float, np.integer, np.floating))
    ):
        raise GuideWindowError(f"tol: {tol!r} phải là số hữu hạn >= 0")
    req = float(tol)
    if not math.isfinite(req) or req < 0.0:
        raise GuideWindowError(f"tol: {tol!r} phải là số hữu hạn >= 0")

    mi = wi.matrix_lps
    mj = wj.matrix_lps
    ui = mi[:3, :3]
    uj = mj[:3, :3]
    ei = 0.5 * np.asarray(wi.size_mm, dtype=np.float64)
    ej = 0.5 * np.asarray(wj.size_mm, dtype=np.float64)
    d = mj[:3, 3] - mi[:3, 3]
    coord_scale = max(
        1.0,
        float(np.linalg.norm(mi[:3, 3])),
        float(np.linalg.norm(mj[:3, 3])),
        float(np.linalg.norm(d)),
        float(ei.max()),
        float(ej.max()),
    )
    roundoff_guard = 1e-12 * coord_scale

    axes: List[np.ndarray] = [
        ui[:, 0], ui[:, 1], ui[:, 2],
        uj[:, 0], uj[:, 1], uj[:, 2],
    ]
    for a in range(3):
        ua = ui[:, a]
        for b in range(3):
            c = np.cross(ua, uj[:, b])
            cn = float(np.linalg.norm(c))
            if cn > 1e-9:
                axes.append(c / cn)

    for axis in axes:
        ra = float(np.sum(ei * np.abs(ui.T @ axis)))
        rb = float(np.sum(ej * np.abs(uj.T @ axis)))
        gap = abs(float(np.dot(d, axis))) - (ra + rb)
        if gap > req + roundoff_guard:
            return True
    return False


def _check_window_pair_separation(windows: Sequence[WindowSpec], tol: float) -> None:
    """Ensure distinct windows do not overlap or collapse the bridge between cuts (15-axis 3D SAT)."""
    for i in range(len(windows)):
        for j in range(i + 1, len(windows)):
            if not _obb_sat_separated(windows[i], windows[j], tol):
                raise GuideWindowError(f"Cửa sổ {i} và {j} chồng lấn hoặc không còn cầu vật liệu ngăn cách")


def build_guide_with_windows(vertices: Any, faces: Any, *, footprint: Any, sleeves: Sequence[Any],
                             seats: Optional[Sequence[Optional[SleeveSeatSpec]]], windows: Sequence[WindowSpec],
                             thickness_mm: float, offset_mm: float, spacing_mm: float, bore_gap_mm: float,
                             undercut: str, axis_unit_tol: float, max_grid_bound_fraction: float,
                             drill_stop: Optional[WindowDrillStop] = None, iso_method: Optional[str] = None,
                             **post: Any) -> GuideWindowResult:
    """Đường dựng máng mặc định khi có sleeve/cửa sổ. Mọi tham số hình học bắt buộc (``seats``/``windows`` phải được
    truyền tường minh: None/[] nghĩa là "không có", không có giá trị ngầm). ``post``: smooth/decimate/hugging/max_voxels/
    max_pair_evals chuyển thẳng cho ``build_guide_body``. Kết quả là NHÁP cần bác sĩ duyệt.
    """
    if drill_stop is not None:
        tube, seat, _ = drill_stop_pocket(drill_stop, bore_gap_mm, spacing_mm)
        seq = drill_stop.sequence
        if tuple(sleeves) != (place_sleeve(seq.plan, seq.sleeve),) or (seats is not None and tuple(seats) != (None,)):
            raise GuideWindowError("drill-stop không khớp pose/sleeve hoặc đã có hốc khác")
        sleeves, seats = (tube,), (seat,)
    if windows is None or isinstance(windows, (str, bytes)):
        raise GuideWindowError("windows: bắt buộc (dùng [] khi không có cửa sổ)")
    wins = tuple(windows)
    allowed = {
        "smooth", "decimate", "hugging", "max_voxels", "max_pair_evals",
        "opening_radius_mm", "final_opening",
    }
    bad = set(post) - allowed
    if bad:
        raise GuideWindowError(f"tham số lạ: {sorted(bad)}")
    for window in wins:
        check_window_clearance(window, sleeves, 0.)
    if len(wins) > 1:
        _check_window_pair_separation(wins, 0.0)
    body = build_guide_body(vertices, faces, footprint=footprint, sleeves=sleeves, thickness_mm=thickness_mm,
                            offset_mm=offset_mm, spacing_mm=spacing_mm, bore_gap_mm=bore_gap_mm, undercut=undercut,
                            axis_unit_tol=axis_unit_tol, max_grid_bound_fraction=max_grid_bound_fraction,
                            windows=list(wins), seats=seats, iso_method=iso_method, **post)
    # Finding #7: ALWAYS require exact through-hole topology AND per-window closed rim / opening
    # checks before returning a draft (independent of morphological opening mode), including on
    # the float32-rounded STL geometry.
    if wins:
        expected_genus = len(wins) + len(sleeves)
        if body.checks["genus"] != expected_genus:
            raise GuideWindowError(
                f"Cửa sổ không tạo đủ lỗ xuyên kín (genus={body.checks['genus']}, kỳ vọng {expected_genus})"
            )
        tol = float(body.checks["tolerance_mm"])
        if len(wins) > 1:
            _check_window_pair_separation(wins, tol)
        v_stl = body.vertices.astype(np.float32).astype(np.float64)
        topo_stl = mesh_topology_report(v_stl, body.faces)
        if (
            not topo_stl.is_closed_manifold
            or topo_stl.n_components != 1
            or topo_stl.n_zero_area_faces
            or topo_stl.signed_volume is None
            or topo_stl.signed_volume <= 0.0
            or topo_stl.genus != expected_genus
        ):
            raise GuideWindowError(
                f"Lưới STL làm tròn mất lỗ xuyên cửa sổ hoặc hỏng đa tạp (genus={topo_stl.genus}, kỳ vọng {expected_genus})"
            )
        window_profiles = []
        for window in wins:
            _verify_window_opening(body.vertices, body.faces, window, tol)
            window_profiles.append(
                _verify_window_opening(v_stl, body.faces, window, tol)
            )
    else:
        window_profiles = []
    seat_t = tuple(seats) if seats is not None else tuple(None for _ in sleeves)
    prov = {"window_csg": "trừ ở mức trường trước iso (guide::CBoxGenerator, BSP!0x140b14680 slot 17; BSP!0x140df77c0 bước 2)",
            "seat_csg": "trụ trừ cứng +0x4e8 (BSP!0x140df77c0 bước 1; BSP!0x140b13140)",
            "iso_method": body.checks.get("iso_method"), "sdf_backend": body.checks.get("sdf_backend"), "preset_source": "bsr_observed",
            "verification": "ESTIMATED — hình học nháp, cần bác sĩ kiểm tra"}
    if window_profiles:
        prov["window_profiles"] = window_profiles
    if drill_stop is not None:
        prov["drill_stop"] = check_drill_stop(drill_stop, body, sleeves, body.vertices, body.faces)
    return GuideWindowResult(body, wins, seat_t, prov, timings_s=dict(body.timings_s))
