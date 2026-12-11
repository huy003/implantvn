"""Research guide CAD and export in CBCT_LPS millimetres."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from ivn import insertion, ios_close, ios_crop as ios_crop_mod, mesh_io
from ivn.decision.model import ImplantPlan
from ivn.frames import FrameError, assert_rigid
from ivn.guide import GuideError, SleeveSpec, place_sleeve
from ivn.guide_body import FootprintSpec, SleeveSeatSpec, WindowSpec, seat_spec_bsr
from ivn.guide_window import (
    REVIEW_STATUS_DRAFT,
    GuideWindowResult,
    ToothLandmarks,
    auto_window_specs,
    build_guide_with_windows,
    load_guide_preset,
)
from ivn.mesh_offset import validate_closed_mesh
from ivn.mesh_qc import MeshError


class GuidePipelineError(GuideError):
    """The guide could not pass a required stage or be exported."""


@dataclass(frozen=True)
class GuidePipelineSettings:
    jaw: str
    max_undercut_fraction: float
    insertion_eps_mm: float
    spacing_mm: float
    axis_unit_tol: float
    max_grid_bound_fraction: float
    undercut_mode: str = "block"
    insertion_backend: str = "auto"   # A11-18: "auto" (VTK C++ nếu có) | "vtk" | "numpy"; ghi vào metadata.insertion.backend


@dataclass(frozen=True)
class SleeveInput:
    """Sleeve geometry and implant pose, with an optional stepped pocket."""

    plan: ImplantPlan
    sleeve: SleeveSpec
    seat: Optional[SleeveSeatSpec] = None


@dataclass(frozen=True)
class InsertionSearch:
    center_direction_lps: Sequence[float]
    max_tilt_deg: float
    n_rings: int
    n_azimuth: int


@dataclass(frozen=True)
class AutoWindows:
    teeth: Sequence[ToothLandmarks]
    start_index: int


@dataclass(frozen=True)
class GuidePipelineResult:
    guide: GuideWindowResult
    stl_path: Path
    metadata_path: Path
    metadata: dict[str, Any]


def _footprint_points(points: Any) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    if p.ndim == 2 and p.shape[1] == 3 and len(p) > 1 and np.array_equal(p[0], p[-1]):
        p = p[:-1]
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.all(np.isfinite(p)):
        raise GuidePipelineError("Đường viền máng cần ít nhất 3 điểm LPS hữu hạn")
    return p


def _footprint(points: np.ndarray, direction: Any, extension_mm: float) -> FootprintSpec:
    w = np.asarray(direction, dtype=np.float64)
    if w.shape != (3,) or not np.all(np.isfinite(w)):
        raise GuidePipelineError("Hướng lắp cần 3 thành phần hữu hạn")
    scale = np.max(np.abs(w))
    if scale == 0:
        raise GuidePipelineError("Hướng lắp cần vector khác 0")
    w = w / scale
    w /= np.linalg.norm(w)
    u = np.cross(np.eye(3)[int(np.argmin(np.abs(w)))], w)
    u /= np.linalg.norm(u)
    transform = np.eye(4)
    origin = points.mean(axis=0)
    transform[:3, :3] = np.column_stack((u, np.cross(w, u), w))
    transform[:3, 3] = origin
    assert_rigid(transform, name="guide_footprint_lps")
    local = (points - origin) @ transform[:3, :3]
    # Offset shell support on both sides of the marked rim, including planar rims.
    return FootprintSpec(
        local[:, :2], origin, w, float(local[:, 2].min() - extension_mm),
        float(local[:, 2].max() + extension_mm), u,
    )


def _prepare_scan(vertices: Any, faces: Any, params: ios_close.IOSCloseParams,
                  crop_roi: Optional[ios_close.CropROI] = None, auto_crop=None):
    """``auto_crop``: ``None`` hoặc hàm ``() -> (CropROI, provenance)`` chỉ gọi khi đóng không crop thất bại do đáy phẳng."""
    try:
        v, f, _ = validate_closed_mesh(vertices, faces)
    except MeshError:
        def close(roi):
            # The closure module validates topology, welds exact duplicates and checks
            # the filled surface before it can be used by insertion and guide CAD.
            actual = params
            if params.backend == "auto" and ios_close.vtk_available():
                actual = replace(params, backend="vtk")
            try:
                v, f, report = ios_close.close_open_scan(vertices, faces, params=actual, crop_roi=roi)
            except ios_close.IOSCloseError:
                if actual is params:
                    raise
                v, f, report = ios_close.close_open_scan(vertices, faces, params=params, crop_roi=roi)
                return v, f, {**report.as_dict(), "vtk_retry_used": True}
            return v, f, report.as_dict()

        if crop_roi is not None:
            v, f, rep = close(crop_roi)
            rep["crop"] = {"status": "ESTIMATED", "trigger": "supplied_roi", "provenance": "caller",
                           "requires_doctor_confirmation": True}
            return v, f, rep
        try:
            return close(None)
        except ios_close.IOSCloseError as exc:
            if auto_crop is None or ios_crop_mod.FLAT_BASE_MARKER not in str(exc):
                raise
            roi, prov = auto_crop()
            v, f, rep = close(roi)
            rep["crop"] = prov
            rep["no_crop_failure"] = str(exc)
            return v, f, rep
    return v, f, {
        "status": "NOT_NEEDED",
        "preset_source": params.preset_source,
        "requires_doctor_confirmation": params.requires_doctor_confirmation,
    }


def _export(output_dir: Path, guide: GuideWindowResult, metadata: dict[str, Any], started: float) -> GuidePipelineResult:
    if output_dir.exists() or output_dir.is_symlink():
        raise GuidePipelineError("Thư mục xuất đã tồn tại. Chọn thư mục mới cho mỗi lần xuất.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Publish both files with one directory rename. A failed write cannot expose
    # an STL without its review metadata or overwrite an earlier export.
    with TemporaryDirectory(prefix=".guide-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        metadata["triangles_written"] = mesh_io.write_stl_binary(
            staging / "guide.stl", guide.body.vertices, guide.body.faces, note="ESTIMATED",
        )
        metadata["timings_s"]["total"] = perf_counter() - started
        (staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
        )
        staging.rename(output_dir)
    return GuidePipelineResult(guide, output_dir / "guide.stl", output_dir / "metadata.json", metadata)


def run_guide_pipeline(
    vertices: Any,
    faces: Any,
    *,
    footprint_points_lps: Any,
    sleeves: Sequence[SleeveInput],
    settings: GuidePipelineSettings,
    output_dir: Path,
    insertion_direction: Optional[Sequence[float]] = None,
    insertion_search: Optional[InsertionSearch] = None,
    windows: Sequence[WindowSpec] | WindowSpec = (),
    auto_windows: Optional[AutoWindows] = None,
    guide_preset_path: Optional[Path] = None,
    ios_close_preset_path: Optional[Path] = None,
    iso_method: Optional[str] = None,
    ios_crop: Optional[ios_close.CropROI] = None,
    auto_ios_crop: bool = True,
    ios_crop_preset_path: Optional[Path] = None,
    footprint_extension_mm: Optional[float] = None,
) -> GuidePipelineResult:
    """Close the IOS, check insertion, build the guide and export into a new directory.

    Polygon points follow the outline in order. Explicit windows can be omitted,
    or generated from ordered tooth landmarks and a caller-selected start index.
    Exactly one of a fixed insertion direction and a cone search is required.
    The metadata and STL are emitted only after the geometry checks succeed.
    """
    started = perf_counter()
    stage = "Đầu vào máng"
    try:
        points = _footprint_points(footprint_points_lps)
        if not sleeves or any(not isinstance(s, SleeveInput) for s in sleeves):
            raise GuidePipelineError("Thiếu thông số sleeve và vị trí implant")
        for entry in sleeves:
            if not isinstance(entry.sleeve, SleeveSpec) or (
                entry.seat is not None and not isinstance(entry.seat, SleeveSeatSpec)
            ):
                raise GuidePipelineError("Cần SleeveSpec và thông số hốc SleeveSeatSpec nếu có")
        placements = tuple(place_sleeve(s.plan, s.sleeve) for s in sleeves)
        if (insertion_direction is None) == (insertion_search is None):
            raise GuidePipelineError("Chọn một hướng lắp hoặc cấu hình tìm hướng lắp")
        if not isinstance(settings, GuidePipelineSettings):
            raise GuidePipelineError("Cần cấu hình kiểm hướng lắp và lưới CAD")
        if isinstance(windows, WindowSpec):
            windows = (windows,)
        if auto_windows is not None and windows:
            raise GuidePipelineError("Chọn cửa sổ chỉ định hoặc cấu hình tự sinh")
        output_dir = Path(output_dir)
        if output_dir.exists() or output_dir.is_symlink():
            raise GuidePipelineError("Thư mục xuất đã tồn tại. Chọn thư mục mới cho mỗi lần xuất.")

        stage = "Preset CAD"
        preset = load_guide_preset(guide_preset_path)
        close_params = ios_close.load_preset(ios_close_preset_path or ios_close.default_preset_path())
        if not isinstance(close_params.preset_source, str) or not close_params.preset_source.strip():
            raise GuidePipelineError("Preset đóng IOS cần nhãn preset_source")
        thickness_mm = preset.value("guide.thickness_mm")
        offset_mm = preset.value("guide.offset_mm")
        if type(thickness_mm) not in (float, int) or not math.isfinite(thickness_mm) or thickness_mm <= 0:
            raise GuidePipelineError("Chiều dày máng trong preset phải là số hữu hạn dương")
        if type(offset_mm) not in (float, int) or not math.isfinite(offset_mm) or offset_mm < 0:
            raise GuidePipelineError("Khe hở máng trong preset phải là số hữu hạn không âm")
        extension_mm = thickness_mm + offset_mm
        if footprint_extension_mm is not None:   # A11-13: bề dày w của khối footprint >= thickness+offset (địa hình thật có độ lồi lõm lớn hơn vỏ)
            if type(footprint_extension_mm) not in (float, int) or not math.isfinite(footprint_extension_mm) \
                    or footprint_extension_mm < extension_mm:
                raise GuidePipelineError("footprint_extension_mm phải là số hữu hạn >= thickness + offset")
            extension_mm = float(footprint_extension_mm)
        if not math.isfinite(extension_mm) or extension_mm <= 0:
            raise GuidePipelineError("Tổng chiều dày và khe hở máng phải hữu hạn và dương")

        stage = "Chuẩn bị lưới IOS"
        t0 = perf_counter()
        auto_crop = None
        if auto_ios_crop and ios_crop is None:
            crop_dir = insertion_search.center_direction_lps if insertion_search is not None else insertion_direction

            def auto_crop():
                cp = ios_crop_mod.load_crop_preset(ios_crop_preset_path)
                roi = ios_crop_mod.derive_crop_roi(
                    crop_dir, points, [p.platform_lps for p in placements], preset=cp)
                return roi, ios_crop_mod.crop_provenance(roi, cp, "no_crop_flat_base_failure")

        v, f, close_report = _prepare_scan(vertices, faces, close_params, ios_crop, auto_crop)
        timings = {"ios_close": perf_counter() - t0}

        stage = "Kiểm hướng lắp"
        t0 = perf_counter()
        direction = insertion_search.center_direction_lps if insertion_search is not None else insertion_direction
        footprint = _footprint(points, direction, extension_mm)
        direction = footprint.insertion_axis_lps
        search = None
        if insertion_search is not None:
            search = insertion.search_insertion_direction(
                (v, f), direction, eps=settings.insertion_eps_mm, footprint=footprint,
                max_tilt_deg=insertion_search.max_tilt_deg, n_rings=insertion_search.n_rings,
                n_azimuth=insertion_search.n_azimuth, backend=settings.insertion_backend,
            )
            direction = search.direction
            footprint = _footprint(points, direction, extension_mm)
        check = insertion.insertion_direction_check(
            (v, f), direction, eps=settings.insertion_eps_mm, max_undercut_fraction=settings.max_undercut_fraction,
            jaw=settings.jaw, footprint=footprint, backend=settings.insertion_backend,
        )
        if not check.ratio_passed:
            raise GuidePipelineError(f"Undercut {check.fraction:.6g} vượt ngưỡng {check.max_fraction:.6g}")
        if not check.passed:
            sign = insertion.insertion_direction_sign_check(direction, settings.jaw)
            raise GuidePipelineError(sign.reason)
        timings["insertion"] = perf_counter() - t0

        stage = "Dựng thân máng, cửa sổ và sleeve"
        generated = None
        if auto_windows is not None:
            generated = auto_window_specs(
                auto_windows.teeth, guide_thickness_mm=thickness_mm,
                endo_thickness_mm=preset.value("guide.endo_thickness_mm"),
                every_x_tooth=preset.value("guide.window.auto_every_x_tooth"),
                start_index=auto_windows.start_index, up_axis_lps=check.direction,
            )
            windows = generated.windows
        guide = build_guide_with_windows(
            v, f, footprint=footprint, sleeves=placements, seats=tuple(s.seat for s in sleeves),
            windows=windows, thickness_mm=thickness_mm, offset_mm=offset_mm,
            spacing_mm=settings.spacing_mm, bore_gap_mm=preset.value("guide.tube_gap_g_mm"),
            undercut=settings.undercut_mode, axis_unit_tol=settings.axis_unit_tol,
            max_grid_bound_fraction=settings.max_grid_bound_fraction, iso_method=iso_method,
        )
        timings["build"] = guide.timings_s["total"]
        metadata = {
            "label": mesh_io.STL_RESEARCH_LABEL,
            "status": "ESTIMATED",
            "review_status": REVIEW_STATUS_DRAFT,
            "frame": "CBCT_LPS",
            "units": "mm",
            "stl_file": "guide.stl",
            "preset_source": preset.preset_source,
            "requires_doctor_confirmation": preset.requires_doctor_confirmation,
            "guide_preset": preset.path,
            "ios_close": close_report,
            "footprint_points_lps": points.tolist(),
            "insertion": {**asdict(check), "eps_mm": float(settings.insertion_eps_mm)},
            "insertion_search_tilt_deg": None if search is None else search.tilt_deg,
            "iso_method": guide.body.checks["iso_method"],
            "guide_parameters": guide.body.params,
            "axis_unit_tol": guide.body.checks["axis_unit_tol"],
            "max_grid_bound_fraction": guide.body.checks["max_grid_bound_fraction"],
            "sleeves": [asdict(s) for s in placements],
            "windows": [{"matrix_lps": w.matrix_lps.tolist(), "size_mm": w.size_mm} for w in guide.windows],
            "auto_windows": None if generated is None else {
                **generated.provenance, "selected_fdi": generated.selected_fdi, "skipped": generated.skipped,
            },
            "timings_s": timings,
        }
        stage = "Xuất STL và metadata"
        return _export(output_dir, guide, metadata, started)
    except (GuideError, FrameError, MeshError, mesh_io.MeshIOError, ValueError, TypeError, OSError) as exc:
        raise GuidePipelineError(f"{stage} — {exc}") from exc


# --------------------------------------------------------------------------------------------------------------------
# A11-18: vị trí mất răng + footprint ôm cung hàm + pose implant nghiên cứu (ESTIMATED / RESEARCH ONLY)
# --------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ArchSiteParams:
    """Tham số tìm khe mất răng và dựng footprint; TẤT CẢ bắt buộc (không mặc định lâm sàng, nhãn ``ivn_default``)."""

    bin_deg: float                 # bề rộng bin góc quanh cung
    arc_limit_deg: float           # chỉ xét |theta| < giá trị này (bỏ đầu mút sau của cung)
    gap_fraction: float            # bin có số điểm < gap_fraction * median(các bin có răng) là "trống"
    band_half_width_mm: float      # nửa bề rộng dải footprint theo hướng ngoài-trong (vuông góc cung)
    arch_margin_mm: float          # kéo dài dải footprint mỗi bên khe (theo cung) để ôm răng kề
    arc_step_deg: float            # bước góc khi lấy mẫu đường viền footprint
    apical_margin_mm: float        # lăng trụ footprint kéo về phía mô quá đỉnh IOS xa nhất trong dải bấy nhiêu mm (không cắt vỏ bằng mặt phẳng nướu: tránh nêm mỏng)
    bone_window_mm: float          # bán kính cột voxel để tìm đỉnh xương quanh vị trí
    implant_diameter_mm: float
    implant_length_mm: float
    sleeve_channel_mm: float       # d2: đường kính kênh khoan (SleeveSpec.inner_diameter_mm)
    sleeve_seat_mm: float          # d1: đường kính trong của sleeve (hốc seat = d1 + g + 2*lip theo BSR; ống ngoài = hốc + 2*sw_tube_wall)
    sleeve_height_mm: float
    occlusal_radius_mm: float      # bán kính (xy) quanh tâm khe để đo đường bao mô/răng dưới ống (>= outer/2 + 0.3 ≈ 6.2 với ống Ø11,6): đáy ống đặt ngay trên đỉnh đường bao đó
    sleeve_occlusal_gap_mm: float  # đáy sleeve cách mặt nhai răng kề dọc trục (phía miệng); sleeve nằm trong bề dày máng phủ mặt nhai
    seat_shoulder_mm: float        # vai hốc, đo từ đáy sleeve về phía miệng


def default_arch_site_params() -> ArchSiteParams:
    """Giá trị IVN tự thử (preset_source=ivn_default; bác sĩ/Owner chỉnh và xác nhận). Sleeve: kênh 3.0, seat 5.0 (+g+2*lip theo preset BSR), ống ngoài = hốc + 2*2.7 (BSR sw_tube_wall)."""
    return ArchSiteParams(
        bin_deg=2.0, arc_limit_deg=135.0, gap_fraction=0.25, band_half_width_mm=7.0, arch_margin_mm=9.0,
        arc_step_deg=2.0, apical_margin_mm=1.0, bone_window_mm=2.0, implant_diameter_mm=4.0, implant_length_mm=10.0,
        sleeve_channel_mm=3.0, sleeve_seat_mm=5.0, sleeve_height_mm=8.0, occlusal_radius_mm=6.2, sleeve_occlusal_gap_mm=0.5,
        seat_shoulder_mm=3.0,
    )


def occlusal_axis(teeth_points_lps: Any, jaw: str) -> np.ndarray:
    """Hướng nhai ``up`` (đơn vị, từ chân răng tới mặt nhai) = pháp tuyến mặt phẳng cung hàm (trục PCA nhỏ nhất của bề mặt răng
    CBCT). Hàm dưới: ``up_z > 0``; hàm trên: ``up_z < 0`` (mặt nhai hướng xuống). Hướng lắp máng d = -up. ESTIMATED."""
    P = np.asarray(teeth_points_lps, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 1000 or not np.all(np.isfinite(P)):
        raise GuidePipelineError("Điểm răng cần (N>=1000, 3) hữu hạn")
    if jaw not in ("upper", "lower"):
        raise GuidePipelineError("jaw phải là upper|lower")
    w, v = np.linalg.eigh(np.cov((P - P.mean(axis=0)).T))
    n = v[:, 0]
    if abs(n[2]) < 0.5:
        raise GuidePipelineError("Pháp tuyến cung hàm lệch quá xa trục z (PCA không tin cậy)")
    want_pos = jaw == "lower"
    if (n[2] > 0) != want_pos:
        n = -n
    return n / np.linalg.norm(n)


def _basis(up: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(e1, e2) vuông góc ``up``: e2 = hướng trước (-y của LPS chiếu lên mặt phẳng), e1 = up x e2 (hàm dưới up=+z: e1=+x)."""
    front = np.array([0.0, -1.0, 0.0])
    e2 = front - (front @ up) * up
    e2 /= np.linalg.norm(e2)
    return np.cross(up, e2), e2


@dataclass(frozen=True)
class ArchSite:
    """Khe mất răng trên cung + hình học footprint (LPS, mm), khung theo hướng nhai ``up``. ``label`` luôn ESTIMATED."""

    center_lps: np.ndarray              # điểm trên đường dọc ``up`` qua tâm khe (độ cao tham chiếu = trọng tâm răng)
    up_lps: np.ndarray                  # hướng nhai (chân răng -> mặt nhai)
    theta_deg: float
    radius_mm: float
    gap_width_mm: float
    footprint_points_lps: np.ndarray    # đường viền đa giác (độ cao = trọng tâm răng; xem footprint_with_levels)
    label: str = "ESTIMATED / RESEARCH ONLY: khe mất răng từ phân đoạn răng AI (draft_ai), cần bác sĩ xác nhận"

    def height_of(self, pts: Any) -> np.ndarray:
        return (np.asarray(pts, dtype=np.float64) - self.center_lps) @ self.up_lps

    def radial_of(self, pts: Any) -> np.ndarray:
        d = np.asarray(pts, dtype=np.float64) - self.center_lps
        return np.linalg.norm(d - (d @ self.up_lps)[:, None] * self.up_lps, axis=1)


def find_arch_site(teeth_points_lps: Any, params: ArchSiteParams, up: Any) -> ArchSite:
    """Khe mất răng BÊN TRONG cung (không tính hai đầu mút) từ điểm bề mặt răng, theo góc quanh trọng tâm trong mặt phẳng
    vuông góc ``up`` (hướng nhai, :func:`occlusal_axis`). Không thấy khe -> ``GuidePipelineError`` (không đoán).

    Trả đường viền dải footprint: hai cung đồng tâm bán kính ``r_gap ± band_half_width_mm`` kéo từ ``theta_gap ± (nửa khe +
    arch_margin)``; đa giác đơn (không tự cắt).
    """
    P = np.asarray(teeth_points_lps, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 1000 or not np.all(np.isfinite(P)):
        raise GuidePipelineError("Điểm răng cần (N>=1000, 3) hữu hạn")
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    e1, e2 = _basis(up)
    cen3 = P.mean(axis=0)
    d = P - cen3
    a, b, h = d @ e1, d @ e2, d @ up
    th = np.degrees(np.arctan2(a, b))
    rad = np.hypot(a, b)
    sel = np.abs(th) < params.arc_limit_deg
    th, rad = th[sel], rad[sel]
    nb = int(round(2 * params.arc_limit_deg / params.bin_deg))
    ib = np.clip(((th + params.arc_limit_deg) / params.bin_deg).astype(int), 0, nb - 1)
    cnt = np.bincount(ib, minlength=nb).astype(float)
    nz = cnt[cnt > 0]
    if len(nz) < 10:
        raise GuidePipelineError("Cung hàm suy biến: không tìm được khe")
    thresh = params.gap_fraction * float(np.median(nz))
    occupied = np.flatnonzero(cnt >= thresh)
    first, last = int(occupied.min()), int(occupied.max())
    low = np.flatnonzero(cnt[first:last + 1] < thresh) + first
    if low.size == 0:
        raise GuidePipelineError("Không thấy khe mất răng bên trong cung: bác sĩ tự chỉ định vị trí")
    runs = np.split(low, np.flatnonzero(np.diff(low) > 1) + 1)
    run = max(runs, key=len)                       # khe lớn nhất
    a0, a1 = int(run[0]), int(run[-1])
    th_lo = -params.arc_limit_deg + a0 * params.bin_deg
    th_hi = -params.arc_limit_deg + (a1 + 1) * params.bin_deg
    th_g = 0.5 * (th_lo + th_hi)
    flank = (ib == a0 - 1) | (ib == a1 + 1)
    if int(flank.sum()) < 10:
        raise GuidePipelineError("Răng kề khe quá ít điểm")
    r_g = float(np.median(rad[flank]))
    gap_w = float(np.radians(th_hi - th_lo) * r_g)
    half = 0.5 * (th_hi - th_lo) + np.degrees(params.arch_margin_mm / r_g)
    ths = np.arange(th_g - half, th_g + half + 1e-9, params.arc_step_deg)
    if len(ths) < 3:
        raise GuidePipelineError("Footprint quá ngắn")
    ang = np.radians(ths)
    ro, ri = r_g + params.band_half_width_mm, max(r_g - params.band_half_width_mm, 1.0)

    def ring(r, angs):
        return cen3 + r * (np.sin(angs)[:, None] * e1 + np.cos(angs)[:, None] * e2)

    poly = np.vstack([ring(ro, ang), ring(ri, ang[::-1])])
    center = cen3 + r_g * (np.sin(np.radians(th_g)) * e1 + np.cos(np.radians(th_g)) * e2)
    return ArchSite(center, up, float(th_g), r_g, gap_w, poly)


def footprint_with_levels(site: ArchSite, ios_vertices_lps: Any, shell_mm: float, params: ArchSiteParams,
                          crop_cap_h: Optional[float] = None):
    """Đặt khung footprint theo mô/răng thật: lăng trụ (trục ``up``) phủ từ mặt nhai cực trị của IOS trong dải (cộng
    ``shell_mm`` + 1 mm biên, phía miệng) tới ``apical_margin_mm`` quá đỉnh IOS xa phía mô nhất trong dải.

    Trả ``(points_lps, extension_mm, levels)``: các điểm đặt ở độ cao giữa; ``extension_mm`` = nửa chiều cao (>= shell_mm)
    để :func:`run_guide_pipeline` (``footprint_extension_mm``) dựng khoảng w đúng như vậy.
    """
    V = np.asarray(ios_vertices_lps, dtype=np.float64)
    from ivn.insertion import _point_in_polygon
    e1, e2 = _basis(site.up_lps)
    rel = V - site.center_lps
    poly2 = np.column_stack([(site.footprint_points_lps - site.center_lps) @ e1, (site.footprint_points_lps - site.center_lps) @ e2])
    inside = _point_in_polygon(np.column_stack([rel @ e1, rel @ e2]), poly2)
    if not inside.any():
        raise GuidePipelineError("Không có đỉnh IOS trong footprint")
    hh = rel @ site.up_lps
    h_occ = float(hh[inside].max())
    h_mouth = h_occ + shell_mm + 1.0
    if crop_cap_h is not None:
        # mặt cắt crop (nắp phẳng) tại độ cao crop_cap_h: mặt phẳng apical của lăng trụ nằm PHÍA TRÊN nắp quá bề dày vỏ, để
        # (i) không cắt tấm vỏ nằm ngang trên nắp (nêm mỏng), (ii) cắt vuông góc qua thân răng thẳng đứng (hở đáy, một mảnh)
        h_apical = float(crop_cap_h) + shell_mm + params.apical_margin_mm
    else:
        h_apical = float(hh[inside].min()) - params.apical_margin_mm
    h_mouth = max(h_mouth, h_apical + 2.0 * shell_mm)   # pipeline yêu cầu nửa chiều cao >= bề dày vỏ
    mid, ext = 0.5 * (h_mouth + h_apical), 0.5 * (h_mouth - h_apical)
    base_h = site.height_of(site.footprint_points_lps)       # đưa độ cao các điểm về ``mid``
    pts = site.footprint_points_lps + (mid - base_h)[:, None] * site.up_lps
    return pts, float(ext), {"crop_cap_h": crop_cap_h, "occlusal_extreme_h": h_occ, "mouth_end_h": h_mouth, "apical_end_h": h_apical,
                             "w_half_height_mm": float(ext)}


def research_crop(site: ArchSite, footprint_points_lps: Any, ios_vertices_lps: Any, ios_faces: Any,
                  crop_preset_path: Optional[Path] = None, depth_mm: Optional[float] = None):
    """Crop IOS tường minh (ESTIMATED, preset ``ios_crop_ivn``) quanh footprint: trả ``(CropROI, cap_h)``; ``cap_h`` = độ cao
    (dọc ``up``, gốc ``site.center_lps``) của nắp phẳng, dùng cho ``footprint_with_levels(crop_cap_h=...)``."""
    cp = ios_crop_mod.load_crop_preset(crop_preset_path)
    pts = np.vstack([np.asarray(footprint_points_lps, dtype=np.float64), site.center_lps[None, :]])
    roi = ios_crop_mod.derive_crop_roi(-site.up_lps, pts, None, preset=cp)
    if depth_mm is not None:                    # ghi đè độ sâu preset (vd. để chừa thân răng cao hơn cho máng ôm); ghi vào provenance
        roi = replace(roi, depth_mm=float(depth_mm))
    _, level = ios_close._roi_cut_level(np.asarray(ios_vertices_lps, dtype=np.float64), np.asarray(ios_faces, dtype=np.int64), roi)
    return roi, float(level - site.center_lps @ site.up_lps), {**ios_crop_mod.crop_provenance(roi, cp, "research_site_crop"), "depth_override": depth_mm is not None}


def bone_crest_height(mask: Any, affine_lps: Any, site: ArchSite, window_mm: float) -> float:
    """Độ cao (dọc ``up``, gốc = ``site.center_lps``) của điểm xương hàm gần mặt nhai nhất trong ống bán kính ``window_mm``
    quanh đường dọc tâm khe. Rỗng -> ``GuidePipelineError`` (không trả 0)."""
    m = np.asarray(mask)
    aff = np.asarray(affine_lps, dtype=np.float64)
    if m.ndim != 3 or m.dtype != bool or aff.shape != (4, 4):
        raise GuidePipelineError("mask bool 3D [k,j,i] và affine 4x4")
    kji = np.argwhere(m)
    pts = kji[:, ::-1].astype(np.float64) @ aff[:3, :3].T + aff[:3, 3]
    near = site.radial_of(pts) <= window_mm
    if not near.any():
        raise GuidePipelineError("Không có xương dưới vị trí khe (mask rỗng quanh cột)")
    return float(site.height_of(pts[near]).max())


def occlusal_level_h(ios_vertices_lps: Any, site: ArchSite, params: ArchSiteParams) -> float:
    """Độ cao (dọc ``up``) của đường bao mô/răng IOS cao nhất trong ống bán kính ``occlusal_radius_mm`` quanh tâm khe."""
    V = np.asarray(ios_vertices_lps, dtype=np.float64)
    near = site.radial_of(V) <= params.occlusal_radius_mm
    if not near.any():
        raise GuidePipelineError("Không có đỉnh IOS quanh khe")
    return float(site.height_of(V[near]).max())


def research_sleeve_input(site: ArchSite, crest_h: float, occlusal_h: float, params: ArchSiteParams,
                          guide_preset_path: Optional[Path] = None) -> "SleeveInput":
    """Pose implant nghiên cứu: platform tại đỉnh xương dưới tâm khe, trục dọc ``-up`` (platform -> apex); đáy sleeve ngay
    phía miệng đường bao ``occlusal_h`` (:func:`occlusal_level_h`). Kích thước ống/hốc theo BSR (preset ``guide.*``): hốc =
    d1 + g + 2*lip, ống ngoài = hốc + 2*sw_tube_wall. ESTIMATED, KHÔNG phải kế hoạch lâm sàng; bác sĩ phải chỉnh/duyệt (K26)."""
    axis = tuple(float(x) for x in -site.up_lps)
    platform = site.center_lps + float(crest_h) * site.up_lps
    plan = ImplantPlan("standard", params.implant_diameter_mm, params.implant_length_mm,
                       tuple(float(x) for x in platform), axis, "none")
    tissue = float(occlusal_h) - float(crest_h)
    if not math.isfinite(tissue) or tissue < 0:
        raise GuidePipelineError("occlusal_h/crest_h không hợp lệ")
    preset = load_guide_preset(guide_preset_path)
    g, lip, wall = (preset.value("guide.tube_gap_g_mm"), preset.value("guide.lip_width_mm"),
                    preset.value("guide.sw_tube_wall_mm"))
    seat = seat_spec_bsr(params.sleeve_seat_mm, params.sleeve_channel_mm, g, lip, opening_side="coronal",
                         shoulder_from_bottom_mm=params.seat_shoulder_mm)
    outer = seat.seat_diameter_mm + 2.0 * wall          # thành ống >= sw_tube_wall (BSR): đạt cổng độ dày thân
    sleeve = SleeveSpec(params.sleeve_channel_mm, outer, params.sleeve_height_mm, tissue + params.sleeve_occlusal_gap_mm)
    return SleeveInput(plan, sleeve, seat)
