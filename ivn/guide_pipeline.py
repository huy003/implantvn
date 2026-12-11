"""Research guide CAD and export in CBCT_LPS millimetres."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Optional, Sequence

import numpy as np

from ivn import insertion, ios_close, ios_crop as ios_crop_mod, mesh_io
from ivn.decision.model import ImplantPlan
from ivn.frames import FrameError, assert_rigid
from ivn.guide import GuideError, SleeveSpec, place_sleeve
from ivn.guide_body import FootprintSpec, SleeveSeatSpec, WindowSpec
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
                n_azimuth=insertion_search.n_azimuth,
            )
            direction = search.direction
            footprint = _footprint(points, direction, extension_mm)
        check = insertion.insertion_direction_check(
            (v, f), direction, eps=settings.insertion_eps_mm, max_undercut_fraction=settings.max_undercut_fraction,
            jaw=settings.jaw, footprint=footprint,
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
