"""V2-46 (BSP-M8-01): Nhập/Xuất & QC lưới đa định dạng STL / PLY / OBJ (thuần Python).

Thuần Python ở mức module (không ``import slicer``/``vtk``/``qt`` ở top-level) để kiểm thử
độc lập ngoài Slicer. Mọi chuyển đổi hệ tọa độ RAS <-> CBCT_LPS đi duy nhất qua ``ivn.frames``.
Mọi kiểm tra hình học/tô-pô giữ nguyên cổng QC của ``ivn.mesh_qc`` / ``ivn.mesh_ops`` /
``ivn.mesh_selfint``, fail-closed với tệp hỏng/rỗng/mặt suy biến/non-manifold (kể cả đỉnh thắt)/
hướng mặt mâu thuẫn/NaN/Inf/định dạng lạ/symlink, xuất nguyên tử qua thư mục tạm trước khi
công bố bằng ``os.replace``, đối chiếu chính xác ảnh float32 cho STL và chặn khi phát sinh
tự giao mới hoặc suy giảm QC, giữ nhãn ``ESTIMATED / RESEARCH ONLY`` và KHÔNG chạm ``ReviewGraph``.
"""
from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path, PurePath
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn import frames
from ivn.mesh_io import (
    STL_RESEARCH_LABEL,
    SUPPORTED_EXTENSIONS,
    MeshIOError,
    _assert_safe_output_target,
    _normalize_output_path,
    load_mesh,
    write_mesh,
)
from ivn.mesh_qc import DEFAULT_AREA_TOL_MM2, MeshError, check_mesh, summarize_mesh_qc

from .mrml_bridge import _parent_world_matrix_ras

SUPPORTED_FORMATS: Tuple[str, ...] = (".stl", ".ply", ".obj")
RESEARCH_LABEL: str = "ESTIMATED / RESEARCH ONLY"
STATUS_ESTIMATED: str = "ESTIMATED"
LABEL_VI: str = (
    "ESTIMATED / RESEARCH ONLY — Nhập/Xuất & QC lưới đa định dạng STL / PLY / OBJ; "
    "cần bác sĩ xác nhận, không dùng lâm sàng"
)

_LOSSLESS_FORMATS = frozenset({".ply", ".obj"})
_PATH_TOKEN_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]|~[/\\]|[/\\])[^\s'\",;:()\[\]{}]+|[^\s'\",;:()\[\]{}]+\.(?:stl|ply|obj|vtk|off|txt)",
    re.IGNORECASE,
)
_WINDOWS_RESERVED_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)


class MeshIOStepError(RuntimeError):
    """Lỗi fail-closed khi nhập, xuất, kiểm QC hoặc đối chiếu roundtrip lưới."""


def sanitize_error_text(text: str) -> str:
    """Ẩn đường dẫn cục bộ và tên tệp có thể chứa định danh khỏi thông báo lỗi sao chép được."""
    cleaned = _PATH_TOKEN_RE.sub("<tệp đã chọn>", str(text))
    cleaned = cleaned.replace("\r", " ").replace("\n", " ").strip()
    return cleaned or "Lỗi không xác định khi xử lý lưới."


def _safe_source_label(label: Any, fallback: str = "Mesh_Internal") -> str:
    """Chuẩn hóa nhãn nguồn nội bộ không chứa đường dẫn hệ thống."""
    raw = str(label or "").strip()
    if not raw or "/" in raw or "\\" in raw or ":" in raw or "~" in raw or "\x00" in raw:
        return fallback
    return raw[:64]


def validate_single_segment_stem(stem: Any) -> str:
    """Chặn đường dẫn thoát thư mục (``../outside``, ``/``, ``\\``, ``:``, tên thiết bị Windows)."""
    if not isinstance(stem, str):
        raise MeshIOStepError("Tên gốc tệp (stem) phải là chuỗi hợp lệ.")
    clean = stem.strip()
    if (
        not clean
        or clean in (".", "..")
        or ".." in clean
        or "/" in clean
        or "\\" in clean
        or ":" in clean
        or "\x00" in clean
        or Path(clean).name != clean
        or len(Path(clean).parts) != 1
        or clean.upper() in _WINDOWS_RESERVED_STEMS
    ):
        raise MeshIOStepError("Tên gốc tệp (stem) phải là một đoạn tên hợp lệ, không chứa đường dẫn hay '..'.")
    return clean


def validate_mesh_extension(path: str | os.PathLike[str] | PurePath) -> str:
    """Xác thực đường dẫn không rỗng và có đuôi ``.stl``, ``.ply`` hoặc ``.obj``."""
    if isinstance(path, Path):
        raw = str(path)
        suffix = path.suffix.lower()
    elif isinstance(path, PurePath):
        raw = str(path)
        suffix = path.suffix.lower()
    elif isinstance(path, os.PathLike):
        raw = os.fspath(path)
        suffix = Path(raw).suffix.lower()
    elif isinstance(path, str):
        raw = path.strip()
        if not raw:
            raise MeshIOStepError("Đường dẫn tệp lưới không được để trống.")
        suffix = Path(raw).suffix.lower()
    else:
        raise MeshIOStepError(f"Kiểu đường dẫn không hợp lệ: {type(path).__name__}")

    if not raw.strip():
        raise MeshIOStepError("Đường dẫn tệp lưới không được để trống.")
    if suffix not in SUPPORTED_EXTENSIONS:
        raise MeshIOStepError(
            f"Định dạng lưới không được hỗ trợ ({suffix or 'không có đuôi'}); "
            f"chỉ hỗ trợ {', '.join(SUPPORTED_FORMATS)}."
        )
    return suffix


def _format_number(value: Optional[float], *, unit: str = "", digits: int = 3) -> str:
    if value is None:
        return "N/A (lưới hở)"
    suffix = f" {unit}" if unit else ""
    return f"{value:.{digits}f}{suffix}"


def _expected_stl_triangles(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Ảnh chính xác các góc tam giác sau mã hóa float32 và chuẩn hóa -0.0 -> +0.0."""
    tri = vertices[faces].astype(np.float32).astype(np.float64)
    tri[tri == 0.0] = 0.0
    return tri


def _expected_stl_vertex_count(vertices: np.ndarray, faces: np.ndarray) -> int:
    """Số đỉnh duy nhất sau chuẩn hóa float32 và gộp đỉnh trùng khi ghi/đọc STL."""
    tri = _expected_stl_triangles(vertices, faces).reshape(-1, 3)
    return int(len(np.unique(tri, axis=0)))


def _triangles_surface_area(tri: np.ndarray) -> float:
    return float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())


def _triangles_signed_volume(tri: np.ndarray) -> float:
    center = tri.reshape(-1, 3).mean(axis=0)
    p0 = tri[:, 0] - center
    p1 = tri[:, 1] - center
    p2 = tri[:, 2] - center
    return float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0)


@dataclass(frozen=True)
class MeshQCResult:
    """Kết quả nạp hoặc kiểm tra QC của một lưới tam giác trong ``CBCT_LPS`` (mm)."""

    source_name: str
    file_path: Optional[str]
    format_ext: Optional[str]
    vertices_lps: np.ndarray
    faces: np.ndarray
    qc: Dict[str, Any]
    strict: bool
    status: str = STATUS_ESTIMATED
    research_label: str = RESEARCH_LABEL
    requires_doctor_confirmation: bool = True
    warnings: Tuple[str, ...] = ()

    def qc_table_rows(self) -> List[Tuple[str, str]]:
        """Các dòng bảng QC cho UI (Euler, boundary, components, nmV, orientation, self-int, area, volume, CAD)."""
        q = self.qc
        bbox = q["bbox_mm"]["size"]
        si = q["self_intersections"]
        si_text = "CHƯA KIỂM (si=None)" if si is None else str(int(si))
        vol_text = _format_number(q["signed_volume_mm3"], unit="mm³", digits=3)
        area_text = _format_number(q["surface_area_mm2"], unit="mm²", digits=3)
        basic_verdict = (
            "ĐẠT (0 suy biến, 0 cạnh non-manifold)"
            if q["ok"]
            else f"KHÔNG ĐẠT ({q['degenerate_faces']} suy biến, {q['non_manifold_edges']} cạnh non-manifold)"
        )
        orient_map = {
            "POSITIVE_OUTWARD": "Nhất quán, thể tích dương (hướng ngoài)",
            "INVERTED_NEGATIVE_VOLUME": "CẢNH BÁO: đảo hướng mặt (thể tích âm)",
            "INCONSISTENT": f"LỖI: {q['inconsistent_edges']} cạnh ngược hướng",
            "OPEN_UNVERIFIED": "Lưới hở (chưa xác định thể tích/hướng kín)",
        }
        orient_text = orient_map.get(str(q.get("orientation_status")), str(q.get("orientation_status", "UNKNOWN")))
        units_text = (
            "mm (trong miền cung răng 15–200 mm)"
            if q.get("units_verified_mm")
            else "CHƯA XÁC NHẬN (ngoài miền cung răng 15–200 mm; không tự nhân hệ số)"
        )
        geom_text = (
            "ĐẠT (kín, manifold, hướng dương, 0 tự giao)"
            if q.get("geometry_manifold_ok")
            else "CHƯA ĐẠT"
        )
        blockers = q.get("cad_blockers") or []
        cad_text = (
            "ĐẠT (sẵn sàng CAD nghiên cứu)"
            if q.get("strict_cad_ok")
            else "CHƯA ĐẠT — " + "; ".join(blockers)
        )
        return [
            ("Mã nguồn nội bộ", self.source_name),
            ("Định dạng", (self.format_ext or "MRML/RAM").upper()),
            ("Số đỉnh (tổng / tham chiếu)", f"{q['n_vertices']} / {q['n_referenced_vertices']}"),
            ("Số mặt (tam giác)", str(q["n_faces"])),
            ("Mặt suy biến (degenerate)", str(q["degenerate_faces"])),
            ("Cạnh non-manifold (nmE)", str(q["non_manifold_edges"])),
            ("Đỉnh non-manifold / đỉnh thắt (nmV)", f"{q['non_manifold_vertices']} (đỉnh thắt: {q['pinch_vertices']})"),
            ("Cạnh biên (boundary edges)", f"{q['n_boundary_edges']} ({q['n_boundary_loops']} vòng)"),
            ("Số thành phần (components)", str(q["n_components"])),
            ("Đặc trưng Euler (χ)", str(q["euler_characteristic"])),
            ("Kín (watertight)", "Có" if q["is_watertight"] else "Không (lưới hở)"),
            ("Hướng mặt (orientation)", orient_text),
            ("Tự giao (self-intersections)", si_text),
            ("Diện tích bề mặt", area_text),
            ("Thể tích có dấu", vol_text),
            ("Kích thước bao (mm)", f"{bbox[0]:.2f} × {bbox[1]:.2f} × {bbox[2]:.2f}"),
            ("Đơn vị đo", units_text),
            ("Kiểm tra QC cơ bản", basic_verdict),
            ("Hình học manifold kín", geom_text),
            ("Kết luận CAD (strict_cad_ok)", cad_text),
            ("Nhãn", f"{self.research_label} · cần bác sĩ xác nhận"),
        ]

    def summary_dict(self) -> Dict[str, Any]:
        """Tóm tắt JSON-safe không chứa đường dẫn cục bộ hay tên tệp gốc."""
        return {
            "source_name": self.source_name,
            "format_ext": self.format_ext,
            "strict": self.strict,
            "status": self.status,
            "research_label": self.research_label,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
            "warnings": list(self.warnings),
            "qc": dict(self.qc),
        }


@dataclass(frozen=True)
class FormatEquivalenceReport:
    """Kết quả đối chiếu bảo toàn mã hóa VÀ chất lượng QC hình học sau khi xuất rồi đọc lại."""

    format_ext: str
    encoding_preserved: bool
    geometry_qc_preserved: bool
    vertices_preserved: bool
    faces_preserved: bool
    euler_preserved: bool
    boundary_edges_preserved: bool
    components_preserved: bool
    degenerate_preserved: bool
    non_manifold_preserved: bool
    non_manifold_vertices_preserved: bool
    self_intersections_preserved: bool
    cad_quality_preserved: bool
    area_abs_diff_mm2: float
    area_rel_diff: float
    area_preserved: bool
    volume_abs_diff_mm3: Optional[float]
    volume_rel_diff: Optional[float]
    volume_preserved: bool
    encoding_diff_mm: float
    max_vertex_diff_mm: float
    expected_vertices: int
    actual_vertices: int
    self_intersections_delta: Optional[int]
    passed: bool
    reasons: Tuple[str, ...]
    notes: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {
            "format_ext": self.format_ext,
            "encoding_preserved": self.encoding_preserved,
            "geometry_qc_preserved": self.geometry_qc_preserved,
            "vertices_preserved": self.vertices_preserved,
            "faces_preserved": self.faces_preserved,
            "euler_preserved": self.euler_preserved,
            "boundary_edges_preserved": self.boundary_edges_preserved,
            "components_preserved": self.components_preserved,
            "degenerate_preserved": self.degenerate_preserved,
            "non_manifold_preserved": self.non_manifold_preserved,
            "non_manifold_vertices_preserved": self.non_manifold_vertices_preserved,
            "self_intersections_preserved": self.self_intersections_preserved,
            "cad_quality_preserved": self.cad_quality_preserved,
            "area_abs_diff_mm2": self.area_abs_diff_mm2,
            "area_rel_diff": self.area_rel_diff,
            "area_preserved": self.area_preserved,
            "volume_abs_diff_mm3": self.volume_abs_diff_mm3,
            "volume_rel_diff": self.volume_rel_diff,
            "volume_preserved": self.volume_preserved,
            "encoding_diff_mm": self.encoding_diff_mm,
            "max_vertex_diff_mm": self.max_vertex_diff_mm,
            "expected_vertices": self.expected_vertices,
            "actual_vertices": self.actual_vertices,
            "self_intersections_delta": self.self_intersections_delta,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class MeshExportResult:
    """Kết quả xuất lưới ra STL/PLY/OBJ kèm kiểm chứng đọc lại nguyên tử."""

    output_path: Path
    format_ext: str
    triangles_written: int
    source: MeshQCResult
    reloaded: MeshQCResult
    equivalence: FormatEquivalenceReport
    status: str = STATUS_ESTIMATED
    research_label: str = RESEARCH_LABEL
    requires_doctor_confirmation: bool = True


@dataclass(frozen=True)
class CrossFormatComparisonResult:
    """Kết quả đối chiếu đồng thời 3 định dạng ``.stl``, ``.ply``, ``.obj``."""

    results_by_format: Dict[str, MeshExportResult]
    ply_obj_bit_exact: bool
    all_equivalent: bool
    reasons: Tuple[str, ...]
    status: str = STATUS_ESTIMATED
    research_label: str = RESEARCH_LABEL
    requires_doctor_confirmation: bool = True


def compare_roundtrip(
    source: MeshQCResult,
    reloaded: MeshQCResult,
    format_ext: str,
) -> FormatEquivalenceReport:
    """So sánh độc lập bảo toàn mã hóa (float64 cho PLY/OBJ, ảnh float32 chính xác cho STL)
    và bảo toàn QC hình học (Euler, biên, thành phần, đỉnh non-manifold, tự giao, CAD).
    """
    ext = format_ext.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise MeshIOStepError(f"Định dạng không hỗ trợ khi đối chiếu: {format_ext!r}")

    sq, rq = source.qc, reloaded.qc
    reasons: List[str] = []
    notes: List[str] = []

    faces_ok = int(rq["n_faces"]) == int(sq["n_faces"])
    if not faces_ok:
        reasons.append(f"Số mặt lệch: nguồn={sq['n_faces']}, đọc lại={rq['n_faces']}")

    euler_ok = int(rq["euler_characteristic"]) == int(sq["euler_characteristic"])
    if not euler_ok:
        reasons.append(f"Euler χ lệch: nguồn={sq['euler_characteristic']}, đọc lại={rq['euler_characteristic']}")

    bnd_ok = int(rq["n_boundary_edges"]) == int(sq["n_boundary_edges"])
    if not bnd_ok:
        reasons.append(f"Cạnh biên lệch: nguồn={sq['n_boundary_edges']}, đọc lại={rq['n_boundary_edges']}")

    comp_ok = int(rq["n_components"]) == int(sq["n_components"])
    if not comp_ok:
        reasons.append(f"Số thành phần lệch: nguồn={sq['n_components']}, đọc lại={rq['n_components']}")

    deg_ok = int(rq["degenerate_faces"]) == int(sq["degenerate_faces"])
    if not deg_ok:
        reasons.append(f"Mặt suy biến lệch: nguồn={sq['degenerate_faces']}, đọc lại={rq['degenerate_faces']}")

    nm_ok = int(rq["non_manifold_edges"]) == int(sq["non_manifold_edges"])
    if not nm_ok:
        reasons.append(f"Cạnh non-manifold lệch: nguồn={sq['non_manifold_edges']}, đọc lại={rq['non_manifold_edges']}")

    nmv_ok = (
        int(rq["non_manifold_vertices"]) == int(sq["non_manifold_vertices"])
        and int(rq["pinch_vertices"]) == int(sq["pinch_vertices"])
        and int(rq["inconsistent_edges"]) == int(sq["inconsistent_edges"])
    )
    if not nmv_ok:
        reasons.append(
            f"Đỉnh non-manifold/hướng cạnh lệch: nguồn=(nmV={sq['non_manifold_vertices']}, "
            f"pinch={sq['pinch_vertices']}, incons={sq['inconsistent_edges']}), "
            f"đọc lại=(nmV={rq['non_manifold_vertices']}, pinch={rq['pinch_vertices']}, "
            f"incons={rq['inconsistent_edges']})"
        )

    # 1. Đối chiếu bảo toàn mã hóa chính xác (không chấp nhận dịch giả kể cả 1 ULP).
    if ext in _LOSSLESS_FORMATS:
        expected_v = int(sq["n_vertices"])
        actual_v = int(rq["n_vertices"])
        if faces_ok and actual_v == expected_v:
            encoding_diff = float(np.max(np.abs(reloaded.vertices_lps - source.vertices_lps)))
            v_diff = encoding_diff
            exact_idx = bool(np.array_equal(reloaded.faces, source.faces))
            exact_coords = bool(np.array_equal(reloaded.vertices_lps, source.vertices_lps))
            verts_ok = exact_idx and exact_coords
            if not exact_coords:
                reasons.append(f"Tọa độ float64 {ext} không khớp chính xác (max_diff={encoding_diff:.3e} mm)")
            if not exact_idx:
                reasons.append(f"Chỉ số mặt {ext} không khớp chính xác")
        else:
            encoding_diff = float("inf")
            v_diff = float("inf")
            verts_ok = False
            if actual_v != expected_v:
                reasons.append(f"Số đỉnh {ext} lệch: nguồn={expected_v}, đọc lại={actual_v}")
        expected_area_ref = float(sq["surface_area_mm2"])
        expected_vol_ref = sq["signed_volume_mm3"]
        metric_rel_tol = 1e-9
    else:
        # STL là triangle-soup float32: so trực tiếp góc tam giác đọc lại với ảnh float32 của nguồn!
        expected_tri = _expected_stl_triangles(source.vertices_lps, source.faces)
        expected_v = int(len(np.unique(expected_tri.reshape(-1, 3), axis=0)))
        actual_v = int(rq["n_vertices"])
        if faces_ok:
            rel_tri = reloaded.vertices_lps[reloaded.faces].copy()
            rel_tri[rel_tri == 0.0] = 0.0
            encoding_diff = float(np.max(np.abs(rel_tri - expected_tri)))
            exact_f32 = bool(np.array_equal(rel_tri, expected_tri))
            v_diff = float(np.max(np.abs(rel_tri - source.vertices_lps[source.faces])))
        else:
            encoding_diff = float("inf")
            exact_f32 = False
            v_diff = float("inf")
        verts_ok = (actual_v == expected_v) and exact_f32
        if actual_v != expected_v:
            reasons.append(f"Số đỉnh tham chiếu STL lệch: kỳ vọng={expected_v}, đọc lại={actual_v}")
        if not exact_f32:
            reasons.append(
                f"Góc tam giác STL không khớp ảnh float32 của nguồn (encoding_diff={encoding_diff:.3e} mm)"
            )
        if v_diff > 0.0 and exact_f32:
            notes.append(f"STL làm tròn float64→float32 (lệch lượng tử hóa tối đa {v_diff:.3e} mm).")
        expected_area_ref = _triangles_surface_area(expected_tri)
        expected_vol_ref = (
            _triangles_signed_volume(expected_tri)
            if (sq["signed_volume_mm3"] is not None)
            else None
        )
        metric_rel_tol = 1e-9

    encoding_preserved = bool(verts_ok and faces_ok)

    # Diện tích so với tham chiếu mã hóa chính xác (1e-9) và lưu sai khác so với nguồn float64.
    src_area = float(sq["surface_area_mm2"])
    rel_area = float(rq["surface_area_mm2"])
    area_abs = abs(rel_area - src_area)
    area_rel = area_abs / max(abs(src_area), 1.0)
    area_enc_rel = abs(rel_area - expected_area_ref) / max(abs(expected_area_ref), 1.0)
    area_ok = area_enc_rel <= metric_rel_tol and (area_rel <= (1e-9 if ext in _LOSSLESS_FORMATS else 1e-5))
    if not area_ok:
        reasons.append(f"Diện tích lệch: nguồn={src_area:.6f}, đọc lại={rel_area:.6f} (rel={area_rel:.3e})")

    src_vol = sq["signed_volume_mm3"]
    rel_vol = rq["signed_volume_mm3"]
    if src_vol is None and rel_vol is None:
        vol_abs = None
        vol_rel = None
        vol_ok = True
    elif src_vol is None or rel_vol is None:
        vol_abs = None
        vol_rel = None
        vol_ok = False
        reasons.append(f"Trạng thái thể tích lệch: nguồn={src_vol}, đọc lại={rel_vol}")
    else:
        vol_abs = abs(float(rel_vol) - float(src_vol))
        vol_rel = vol_abs / max(abs(float(src_vol)), 1.0)
        vol_enc_rel = (
            abs(float(rel_vol) - float(expected_vol_ref)) / max(abs(float(expected_vol_ref)), 1.0)
            if expected_vol_ref is not None
            else float("inf")
        )
        vol_ok = vol_enc_rel <= metric_rel_tol and (vol_rel <= (1e-9 if ext in _LOSSLESS_FORMATS else 1e-5))
        if not vol_ok:
            reasons.append(f"Thể tích lệch: nguồn={src_vol:.6f}, đọc lại={rel_vol:.6f} (rel={vol_rel:.3e})")

    # 2. Đối chiếu chất lượng QC hình học (chặn khi phát sinh tự giao mới hoặc hạ cấp strict_cad_ok).
    src_si = sq.get("self_intersections")
    rel_si = rq.get("self_intersections")
    if src_si is not None and rel_si is not None:
        si_delta: Optional[int] = int(rel_si) - int(src_si)
    else:
        si_delta = None

    si_ok = True
    if src_si is not None and rel_si is None:
        si_ok = False
        reasons.append("Mất kết quả kiểm tra tự giao khi đọc lại.")
    elif si_delta is not None and si_delta > 0:
        si_ok = False
        reasons.append(
            f"Định dạng {ext.upper()} phát sinh tự giao mới sau ghi/đọc: {src_si} -> {rel_si} (+{si_delta})"
        )
    elif si_delta is not None and si_delta < 0:
        notes.append(
            f"Lưu trữ {ext.upper()} trên IOS thô làm thay đổi số cặp tự giao do gộp đỉnh trùng: {src_si} -> {rel_si}."
        )

    cad_degraded = (
        (bool(sq.get("strict_cad_ok")) and not bool(rq.get("strict_cad_ok")))
        or (bool(sq.get("geometry_manifold_ok")) and not bool(rq.get("geometry_manifold_ok")))
        or (bool(sq.get("is_closed_manifold")) and not bool(rq.get("is_closed_manifold")))
        or (bool(sq.get("is_oriented")) and not bool(rq.get("is_oriented")))
    )
    cad_ok = not cad_degraded
    if cad_degraded:
        reasons.append(
            f"Chất lượng CAD suy giảm sau xuất {ext.upper()} "
            f"(strict_cad_ok: {sq.get('strict_cad_ok')} -> {rq.get('strict_cad_ok')}, "
            f"geometry_manifold_ok: {sq.get('geometry_manifold_ok')} -> {rq.get('geometry_manifold_ok')})"
        )

    geometry_qc_preserved = bool(
        euler_ok and bnd_ok and comp_ok and deg_ok and nm_ok and nmv_ok and area_ok and vol_ok and si_ok and cad_ok
    )
    passed = bool(encoding_preserved and geometry_qc_preserved)

    return FormatEquivalenceReport(
        format_ext=ext,
        encoding_preserved=encoding_preserved,
        geometry_qc_preserved=geometry_qc_preserved,
        vertices_preserved=verts_ok,
        faces_preserved=faces_ok,
        euler_preserved=euler_ok,
        boundary_edges_preserved=bnd_ok,
        components_preserved=comp_ok,
        degenerate_preserved=deg_ok,
        non_manifold_preserved=nm_ok,
        non_manifold_vertices_preserved=nmv_ok,
        self_intersections_preserved=si_ok,
        cad_quality_preserved=cad_ok,
        area_abs_diff_mm2=area_abs,
        area_rel_diff=area_rel,
        area_preserved=area_ok,
        volume_abs_diff_mm3=vol_abs,
        volume_rel_diff=vol_rel,
        volume_preserved=vol_ok,
        encoding_diff_mm=encoding_diff,
        max_vertex_diff_mm=v_diff,
        expected_vertices=expected_v,
        actual_vertices=actual_v,
        self_intersections_delta=si_delta,
        passed=passed,
        reasons=tuple(reasons),
        notes=tuple(notes),
    )


def mesh_from_mrml_model_node(node: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Đọc lưới tam giác từ ``vtkMRMLModelNode`` giữ nguyên ``float64`` và đổi RAS -> CBCT_LPS."""
    if node is None:
        raise MeshIOStepError("Chưa chọn node lưới MRML để xuất.")
    poly = node.GetPolyData() if hasattr(node, "GetPolyData") else None
    if poly is None or poly.GetNumberOfPoints() == 0:
        raise MeshIOStepError("Node lưới MRML rỗng (không có đỉnh).")

    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkFiltersCore import vtkTriangleFilter

    tri_filter = vtkTriangleFilter()
    tri_filter.SetInputData(poly)
    tri_filter.PassLinesOff()
    tri_filter.PassVertsOff()
    tri_filter.Update()
    mesh = tri_filter.GetOutput()
    if mesh is None or mesh.GetNumberOfPolys() == 0:
        raise MeshIOStepError("Node lưới MRML không có mặt tam giác.")

    points_obj = mesh.GetPoints()
    if points_obj is None or points_obj.GetData() is None:
        raise MeshIOStepError("Node lưới MRML thiếu mảng tọa độ đỉnh.")

    vertices_ras = np.ascontiguousarray(vtk_to_numpy(points_obj.GetData()), dtype=np.float64)
    if vertices_ras.ndim != 2 or vertices_ras.shape[1] != 3 or len(vertices_ras) == 0:
        raise MeshIOStepError(f"Mảng đỉnh MRML sai kích thước: {vertices_ras.shape}")
    if not np.all(np.isfinite(vertices_ras)):
        raise MeshIOStepError("Node lưới MRML chứa tọa độ NaN hoặc vô cực.")

    conn = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray())
    n_polys = int(mesh.GetNumberOfPolys())
    if conn is None or conn.size != n_polys * 3:
        raise MeshIOStepError("Mảng kết nối tam giác MRML không hợp lệ.")
    faces = np.ascontiguousarray(conn, dtype=np.int64).reshape(n_polys, 3)

    if hasattr(node, "GetParentTransformNode") and node.GetParentTransformNode() is not None:
        try:
            transform_ras = _parent_world_matrix_ras(node)
        except frames.FrameError as exc:
            raise MeshIOStepError(f"Transform cha MRML không hợp lệ: {exc}") from exc
        if transform_ras is not None:
            if not np.all(np.isfinite(transform_ras)):
                raise MeshIOStepError("Transform MRML chứa giá trị không hữu hạn.")
            vertices_ras = np.ascontiguousarray(frames.apply(transform_ras, vertices_ras), dtype=np.float64)

    vertices_lps = np.ascontiguousarray(frames.ras_to_lps_points(vertices_ras), dtype=np.float64)
    return vertices_lps, faces


def mesh_to_mrml_model_node(
    vertices_lps: np.ndarray,
    faces: np.ndarray,
    *,
    name: str = "ImplantVN_Mesh_IO_ESTIMATED",
    color: Sequence[float] = (0.72, 0.86, 0.94),
    opacity: float = 0.85,
    save_with_scene: bool = False,
) -> Any:
    """Tạo ``vtkMRMLModelNode`` trong Slicer RAS từ ``CBCT_LPS`` giữ nguyên độ chính xác ``float64``."""
    import slicer  # type: ignore
    import vtk  # type: ignore
    from vtk.util import numpy_support  # type: ignore

    safe_name = _safe_source_label(name, fallback="ImplantVN_Mesh_IO_ESTIMATED")
    verts = np.ascontiguousarray(vertices_lps, dtype=np.float64)
    tris = np.ascontiguousarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0 or not np.all(np.isfinite(verts)):
        raise MeshIOStepError(f"{safe_name}: đỉnh CBCT_LPS phải có dạng (N, 3) hữu hạn và khác rỗng.")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0 or int(tris.min()) < 0 or int(tris.max()) >= len(verts):
        raise MeshIOStepError(f"{safe_name}: mặt tam giác không hợp lệ.")

    # Giữ float64 (bài học V2-30/V2-37): vtkPoints mặc định làm tròn float32 có thể tạo tự giao giả.
    ras = np.ascontiguousarray(frames.lps_to_ras_points(verts), dtype=np.float64)
    points = vtk.vtkPoints()
    points.SetDataTypeToDouble()
    points.SetData(numpy_support.numpy_to_vtk(ras, deep=True))

    conn = np.hstack([np.full((len(tris), 1), 3, dtype=np.int64), tris]).ravel()
    cells = vtk.vtkCellArray()
    cells.SetCells(len(tris), numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))

    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)

    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", safe_name)
    node.SetAndObservePolyData(poly)
    node.SetSaveWithScene(bool(save_with_scene))
    node.SetAttribute("ImplantVN.Status", STATUS_ESTIMATED)
    node.SetAttribute("ImplantVN.ResearchLabel", RESEARCH_LABEL)
    node.SetAttribute("ImplantVN.RequiresDoctorConfirmation", "True")
    node.SetAttribute("ImplantVN.CoordinateFrame", "CBCT_LPS_via_RAS")
    node.CreateDefaultDisplayNodes()
    disp = node.GetDisplayNode()
    if disp is not None:
        disp.SetSaveWithScene(bool(save_with_scene))
        disp.SetColor(*[float(c) for c in color])
        disp.SetOpacity(float(opacity))
        if hasattr(disp, "SetVisibility2D"):
            disp.SetVisibility2D(True)
    return node


def _build_qc_warnings(qc: Dict[str, Any], extra_warnings: Sequence[str] = ()) -> Tuple[str, ...]:
    notes = list(extra_warnings)
    if not qc["ok"]:
        notes.append(
            f"CẢNH BÁO QC: {qc['degenerate_faces']} mặt suy biến, "
            f"{qc['non_manifold_edges']} cạnh non-manifold (chế độ lưu trữ/kiểm tra IOS thô; "
            "KHÔNG đạt chuẩn CAD chặt)."
        )
    if qc["non_manifold_vertices"] > 0:
        notes.append(
            f"Phát hiện {qc['non_manifold_vertices']} đỉnh non-manifold (đỉnh thắt: {qc['pinch_vertices']})."
        )
    if qc["inconsistent_edges"] > 0:
        notes.append(f"Phát hiện {qc['inconsistent_edges']} cạnh có hướng mặt mâu thuẫn.")
    if qc.get("orientation_status") == "INVERTED_NEGATIVE_VOLUME":
        notes.append("Cảnh báo hướng mặt: thể tích có dấu âm (có thể đảo pháp tuyến toàn lưới).")
    if qc["units_warning"]:
        notes.append(f"Cảnh báo đơn vị: {qc['units_warning']}")
    if qc["self_intersections"] is None:
        notes.append("Chưa kiểm tra tự giao (self_intersections=None).")
    elif qc["self_intersections"] > 0:
        notes.append(f"Phát hiện {qc['self_intersections']} cặp mặt tự giao.")
    return tuple(notes)


def _apply_precomputed_si(qc: Dict[str, Any], precomputed_si: Optional[int]) -> Dict[str, Any]:
    """Gắn lại kết quả tự giao đã tính cho lưới khớp từng bit và cập nhật nhất quán CAD blockers."""
    updated = dict(qc)
    updated["self_intersections"] = None if precomputed_si is None else int(precomputed_si)
    geom_ok = bool(
        updated["ok"]
        and updated["is_closed_manifold"]
        and bool(updated["positive_signed_volume"])
        and (updated["self_intersections"] == 0 if updated["self_intersections"] is not None else False)
    )
    blockers = [b for b in updated.get("cad_blockers", []) if "tự giao" not in b]
    if updated["self_intersections"] is None:
        blockers.append("chưa kiểm tra tự giao (si=None)")
    elif updated["self_intersections"] > 0:
        blockers.append(f"{updated['self_intersections']} cặp mặt tự giao")
    updated["geometry_manifold_ok"] = geom_ok
    updated["strict_cad_ok"] = bool(geom_ok and updated["units_verified_mm"])
    updated["cad_blockers"] = blockers
    return updated


class MeshIOStep:
    """Bộ xử lý thuần Python cho Nhập/Xuất & QC lưới STL / PLY / OBJ.

    Không bao giờ thay đổi ``ReviewGraph`` hay tự chuyển trạng thái sang ``approved``.
    """

    def __init__(self) -> None:
        self.last_import: Optional[MeshQCResult] = None
        self.last_export: Optional[MeshExportResult] = None
        self._import_seq: int = 0

    def clear(self) -> None:
        """Xóa sạch kết quả nhập/xuất tạm khi đổi ca, đóng ca hoặc khi thao tác mới thất bại."""
        self.last_import = None
        self.last_export = None

    def _next_internal_import_name(self, ext: str) -> str:
        self._import_seq += 1
        tag = ext.lstrip(".").upper()
        return f"ImportedMesh_{tag}_{self._import_seq:03d}"

    def inspect_mesh(
        self,
        vertices_lps: Any,
        faces: Any,
        *,
        source_name: str = "Mesh_Internal",
        file_path: Optional[str] = None,
        format_ext: Optional[str] = None,
        strict: bool = True,
        area_tol_mm2: float = DEFAULT_AREA_TOL_MM2,
        check_self_intersections: bool = True,
        self_intersection_check_patch: bool = True,
        self_intersection_backend: str = "auto",
        extra_warnings: Sequence[str] = (),
        _precomputed_si: Optional[int] = None,
    ) -> MeshQCResult:
        """Chạy ``check_mesh`` + ``summarize_mesh_qc`` và chặn fail-closed nếu không đạt."""
        try:
            raw_v = np.asarray(vertices_lps)
            if raw_v.dtype == bool or raw_v.dtype.kind not in "fiu":
                raise MeshError(f"vertices phải là mảng số thực (không phải bool), nhận {raw_v.dtype}")
            raw_f = np.asarray(faces)
            if raw_f.dtype == bool or raw_f.dtype.kind not in "iu":
                raise MeshError(f"faces phải là mảng số nguyên (không phải bool), nhận {raw_f.dtype}")
            v = np.ascontiguousarray(raw_v, dtype=np.float64)
            f = np.ascontiguousarray(raw_f, dtype=np.int64)
            base_qc = check_mesh(v, f, area_tol_mm2=area_tol_mm2)
        except MeshError as exc:
            raise MeshIOStepError(f"Lưới không hợp lệ: {exc}") from exc

        if base_qc["degenerate_faces"] >= base_qc["n_faces"]:
            raise MeshIOStepError(
                f"Từ chối fail-closed: toàn bộ {base_qc['n_faces']} mặt của lưới đều suy biến."
            )
        if strict and base_qc["degenerate_faces"] > 0:
            raise MeshIOStepError(
                f"Từ chối fail-closed: phát hiện {base_qc['degenerate_faces']} mặt suy biến "
                f"(diện tích <= {area_tol_mm2:g} mm² hoặc trùng chỉ số đỉnh)."
            )
        if strict and base_qc["non_manifold_edges"] > 0:
            raise MeshIOStepError(
                f"Từ chối fail-closed: phát hiện {base_qc['non_manifold_edges']} cạnh non-manifold."
            )

        run_si = bool(check_self_intersections) and (_precomputed_si is None)
        try:
            qc = summarize_mesh_qc(
                v,
                f,
                area_tol_mm2=area_tol_mm2,
                check_self_intersections=run_si,
                self_intersection_check_patch=self_intersection_check_patch,
                self_intersection_backend=self_intersection_backend,
            )
        except MeshError as exc:
            raise MeshIOStepError(f"Không tính được QC lưới: {exc}") from exc

        if _precomputed_si is not None and check_self_intersections:
            qc = _apply_precomputed_si(qc, _precomputed_si)

        if strict and qc["non_manifold_vertices"] > 0:
            raise MeshIOStepError(
                f"Từ chối fail-closed: phát hiện {qc['non_manifold_vertices']} đỉnh non-manifold "
                f"(đỉnh thắt: {qc['pinch_vertices']})."
            )
        if strict and qc["inconsistent_edges"] > 0:
            raise MeshIOStepError(
                f"Từ chối fail-closed: phát hiện {qc['inconsistent_edges']} cạnh có hướng mặt mâu thuẫn."
            )

        notes = _build_qc_warnings(qc, extra_warnings)
        return MeshQCResult(
            source_name=_safe_source_label(source_name),
            file_path=file_path,
            format_ext=format_ext,
            vertices_lps=v,
            faces=f,
            qc=qc,
            strict=bool(strict),
            warnings=notes,
        )

    def import_mesh(
        self,
        path: str | os.PathLike[str] | PurePath,
        *,
        strict: bool = True,
        area_tol_mm2: float = DEFAULT_AREA_TOL_MM2,
        check_self_intersections: bool = True,
        self_intersection_check_patch: bool = True,
        self_intersection_backend: str = "auto",
    ) -> MeshQCResult:
        """Nạp lưới từ ``.stl``, ``.ply`` hoặc ``.obj`` và kiểm QC fail-closed (ẩn đường dẫn cục bộ)."""
        ext = validate_mesh_extension(path)
        caught: List[str] = []
        try:
            with warnings.catch_warnings(record=True) as wlog:
                warnings.simplefilter("always", RuntimeWarning)
                vertices, faces = load_mesh(path, strict=strict)
                caught = [sanitize_error_text(str(w.message)) for w in wlog]
        except MeshIOError as exc:
            raise MeshIOStepError(f"Không nạp được tệp lưới ({ext}): {sanitize_error_text(str(exc))}") from exc

        internal_name = self._next_internal_import_name(ext)
        result = self.inspect_mesh(
            vertices,
            faces,
            source_name=internal_name,
            file_path=None,
            format_ext=ext,
            strict=strict,
            area_tol_mm2=area_tol_mm2,
            check_self_intersections=check_self_intersections,
            self_intersection_check_patch=self_intersection_check_patch,
            self_intersection_backend=self_intersection_backend,
            extra_warnings=caught,
        )
        self.last_import = result
        return result

    def export_mesh(
        self,
        vertices_lps: Any,
        faces: Any,
        output_path: str | os.PathLike[str] | PurePath,
        *,
        source_name: str = "Mesh_Internal",
        strict: bool = True,
        verify_roundtrip: bool = True,
        area_tol_mm2: float = DEFAULT_AREA_TOL_MM2,
        check_self_intersections: bool = True,
        self_intersection_check_patch: bool = True,
        self_intersection_backend: str = "auto",
        note: str = "V2-46 ESTIMATED",
    ) -> MeshExportResult:
        """Xuất nguyên tử lưới ``CBCT_LPS`` qua thư mục tạm -> đọc lại kiểm QC -> mới ``os.replace`` công bố.

        Nếu kiểm tra trước ghi hoặc sau ghi thất bại, tệp tạm bị xóa và tệp đích cũ (nếu có)
        được bảo toàn nguyên vẹn. Từ chối symlink ở đích và thư mục cha.
        """
        ext = validate_mesh_extension(output_path)
        try:
            dest = _normalize_output_path(output_path, require_supported_ext=True)
        except MeshIOError as exc:
            raise MeshIOStepError(f"Đường dẫn xuất không hợp lệ ({ext}): {sanitize_error_text(str(exc))}") from exc

        safe_src = _safe_source_label(source_name)
        source = self.inspect_mesh(
            vertices_lps,
            faces,
            source_name=safe_src,
            format_ext=None,
            strict=strict,
            area_tol_mm2=area_tol_mm2,
            check_self_intersections=check_self_intersections,
            self_intersection_check_patch=self_intersection_check_patch,
            self_intersection_backend=self_intersection_backend,
        )

        # Ghi và kiểm chứng hoàn chỉnh trong vùng tạm cùng thư mục đích trước khi công bố.
        try:
            with TemporaryDirectory(prefix=".ivn-export-", dir=dest.parent) as tmp_dir:
                staged = Path(tmp_dir) / f"staged{ext}"
                try:
                    with warnings.catch_warnings(record=True):
                        warnings.simplefilter("always", RuntimeWarning)
                        n_written = write_mesh(staged, source.vertices_lps, source.faces, strict=strict, note=note)
                except MeshIOError as exc:
                    raise MeshIOStepError(
                        f"Không ghi được tệp lưới ({ext}): {sanitize_error_text(str(exc))}"
                    ) from exc

                caught_reload: List[str] = []
                try:
                    with warnings.catch_warnings(record=True) as wlog:
                        warnings.simplefilter("always", RuntimeWarning)
                        rel_v, rel_f = load_mesh(staged, strict=strict)
                        caught_reload = [sanitize_error_text(str(w.message)) for w in wlog]
                except MeshIOError as exc:
                    raise MeshIOStepError(
                        f"Kiểm chứng đọc lại tệp tạm ({ext}) thất bại: {sanitize_error_text(str(exc))}"
                    ) from exc

                bit_exact_lossless = (
                    ext in _LOSSLESS_FORMATS
                    and np.array_equal(rel_v, source.vertices_lps)
                    and np.array_equal(rel_f, source.faces)
                )
                reloaded = self.inspect_mesh(
                    rel_v,
                    rel_f,
                    source_name=f"{safe_src}_{ext.lstrip('.').upper()}",
                    file_path=None,
                    format_ext=ext,
                    strict=strict,
                    area_tol_mm2=area_tol_mm2,
                    check_self_intersections=check_self_intersections,
                    self_intersection_check_patch=self_intersection_check_patch,
                    self_intersection_backend=self_intersection_backend,
                    extra_warnings=caught_reload,
                    _precomputed_si=source.qc["self_intersections"] if bit_exact_lossless else None,
                )

                equivalence = compare_roundtrip(source, reloaded, ext)
                if verify_roundtrip and not equivalence.passed:
                    raise MeshIOStepError(
                        f"Kiểm chứng roundtrip {ext.upper()} thất bại: {'; '.join(equivalence.reasons)}"
                    )

                _assert_safe_output_target(dest)
                os.replace(staged, dest)
        except MeshIOStepError:
            raise
        except (MeshIOError, OSError) as exc:
            raise MeshIOStepError(f"Không thể công bố tệp lưới ({ext}): {sanitize_error_text(str(exc))}") from exc

        export_result = MeshExportResult(
            output_path=dest,
            format_ext=ext,
            triangles_written=int(n_written),
            source=source,
            reloaded=reloaded,
            equivalence=equivalence,
        )
        self.last_export = export_result
        return export_result

    def export_mrml_model_node(
        self,
        node: Any,
        output_path: str | os.PathLike[str] | PurePath,
        *,
        strict: bool = True,
        verify_roundtrip: bool = True,
        area_tol_mm2: float = DEFAULT_AREA_TOL_MM2,
        check_self_intersections: bool = True,
        self_intersection_check_patch: bool = True,
        self_intersection_backend: str = "auto",
        note: str = "V2-46 ESTIMATED",
    ) -> MeshExportResult:
        """Trích xuất lưới từ MRML (RAS -> CBCT_LPS), xuất tệp nguyên tử và kiểm chứng đọc lại."""
        vertices_lps, faces = mesh_from_mrml_model_node(node)
        node_name = node.GetName() if hasattr(node, "GetName") and node.GetName() else "MRML_Model"
        return self.export_mesh(
            vertices_lps,
            faces,
            output_path,
            source_name=_safe_source_label(node_name, fallback="MRML_Model"),
            strict=strict,
            verify_roundtrip=verify_roundtrip,
            area_tol_mm2=area_tol_mm2,
            check_self_intersections=check_self_intersections,
            self_intersection_check_patch=self_intersection_check_patch,
            self_intersection_backend=self_intersection_backend,
            note=note,
        )

    def import_mesh_to_mrml(
        self,
        path: str | os.PathLike[str] | PurePath,
        *,
        node_name: Optional[str] = None,
        strict: bool = True,
        area_tol_mm2: float = DEFAULT_AREA_TOL_MM2,
        check_self_intersections: bool = True,
        self_intersection_check_patch: bool = True,
        self_intersection_backend: str = "auto",
        save_with_scene: bool = False,
    ) -> Tuple[MeshQCResult, Any]:
        """Nạp tệp STL/PLY/OBJ + QC fail-closed, sau đó tạo node MRML giữ ``float64`` (tên sinh nội bộ)."""
        qc_res = self.import_mesh(
            path,
            strict=strict,
            area_tol_mm2=area_tol_mm2,
            check_self_intersections=check_self_intersections,
            self_intersection_check_patch=self_intersection_check_patch,
            self_intersection_backend=self_intersection_backend,
        )
        title = _safe_source_label(node_name, fallback=f"ImplantVN_{qc_res.source_name}_ESTIMATED") if node_name else f"ImplantVN_{qc_res.source_name}_ESTIMATED"
        node = mesh_to_mrml_model_node(
            qc_res.vertices_lps,
            qc_res.faces,
            name=title,
            save_with_scene=save_with_scene,
        )
        return qc_res, node

    def compare_formats(
        self,
        vertices_lps: Any,
        faces: Any,
        output_dir: str | os.PathLike[str],
        stem: str = "mesh",
        *,
        source_name: str = "Mesh_Internal",
        strict: bool = True,
        check_self_intersections: bool = True,
        self_intersection_check_patch: bool = True,
        self_intersection_backend: str = "auto",
    ) -> CrossFormatComparisonResult:
        """Xuất và đối chiếu đồng thời 3 định dạng ``.stl``, ``.ply``, ``.obj`` trong ``output_dir``."""
        out_dir = Path(output_dir)
        if out_dir.is_symlink() or not out_dir.is_dir():
            raise MeshIOStepError("Thư mục đầu ra không tồn tại hoặc là symbolic link.")
        clean_stem = validate_single_segment_stem(stem)
        resolved_dir = out_dir.resolve()

        results: Dict[str, MeshExportResult] = {}
        for ext in SUPPORTED_FORMATS:
            target = out_dir / f"{clean_stem}{ext}"
            if target.parent.resolve() != resolved_dir:
                raise MeshIOStepError("Đường dẫn đích thoát khỏi thư mục đầu ra.")
            results[ext] = self.export_mesh(
                vertices_lps,
                faces,
                target,
                source_name=source_name,
                strict=strict,
                verify_roundtrip=True,
                check_self_intersections=check_self_intersections,
                self_intersection_check_patch=self_intersection_check_patch,
                self_intersection_backend=self_intersection_backend,
            )

        ply_res = results[".ply"].reloaded
        obj_res = results[".obj"].reloaded
        ply_obj_exact = bool(
            np.array_equal(ply_res.vertices_lps, obj_res.vertices_lps)
            and np.array_equal(ply_res.faces, obj_res.faces)
        )
        reasons: List[str] = []
        if not ply_obj_exact:
            reasons.append("Lưới đọc lại từ PLY và OBJ không khớp từng bit float64/int64.")
        for ext, res in results.items():
            if not res.equivalence.passed:
                reasons.append(f"{ext}: {'; '.join(res.equivalence.reasons)}")

        all_eq = ply_obj_exact and all(r.equivalence.passed for r in results.values())
        return CrossFormatComparisonResult(
            results_by_format=results,
            ply_obj_bit_exact=ply_obj_exact,
            all_equivalent=all_eq,
            reasons=tuple(reasons),
        )


__all__ = [
    "CrossFormatComparisonResult",
    "FormatEquivalenceReport",
    "LABEL_VI",
    "MeshExportResult",
    "MeshIOStep",
    "MeshIOStepError",
    "MeshQCResult",
    "RESEARCH_LABEL",
    "STATUS_ESTIMATED",
    "STL_RESEARCH_LABEL",
    "SUPPORTED_FORMATS",
    "compare_roundtrip",
    "mesh_from_mrml_model_node",
    "mesh_to_mrml_model_node",
    "sanitize_error_text",
    "validate_mesh_extension",
    "validate_single_segment_stem",
]
