"""V2-46 (BSP-M8-01): Nhập/Xuất & QC lưới đa định dạng STL / PLY / OBJ (thuần Python).

Thuần Python ở mức module (không ``import slicer``/``vtk``/``qt`` ở top-level) để kiểm thử
độc lập ngoài Slicer. Mọi chuyển đổi hệ tọa độ RAS <-> CBCT_LPS đi duy nhất qua ``ivn.frames``.
Mọi kiểm tra hình học/tô-pô giữ nguyên cổng QC của ``ivn.mesh_qc`` / ``ivn.mesh_ops`` /
``ivn.mesh_selfint``, fail-closed với tệp hỏng/rỗng/mặt suy biến/NaN/Inf/định dạng lạ,
giữ nhãn ``ESTIMATED / RESEARCH ONLY`` và KHÔNG chạm ``ReviewGraph``.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn import frames
from ivn.mesh_io import (
    STL_RESEARCH_LABEL,
    SUPPORTED_EXTENSIONS,
    MeshIOError,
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


class MeshIOStepError(RuntimeError):
    """Lỗi fail-closed khi nhập, xuất, kiểm QC hoặc đối chiếu roundtrip lưới."""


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


def _expected_stl_vertex_count(vertices: np.ndarray, faces: np.ndarray) -> int:
    """Số đỉnh duy nhất sau chuẩn hóa float32 và gộp đỉnh trùng khi ghi/đọc STL."""
    tri = vertices[faces].reshape(-1, 3).astype(np.float32).astype(np.float64)
    tri[tri == 0.0] = 0.0
    return int(len(np.unique(tri, axis=0)))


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
        """Các dòng bảng QC cho UI (Euler, boundary edges, components, self-int, area, volume...)."""
        q = self.qc
        bbox = q["bbox_mm"]["size"]
        si = q["self_intersections"]
        si_text = "Chưa kiểm" if si is None else str(int(si))
        vol_text = _format_number(q["signed_volume_mm3"], unit="mm³", digits=3)
        area_text = _format_number(q["surface_area_mm2"], unit="mm²", digits=3)
        verdict = "ĐẠT (OK)" if q["ok"] else "KHÔNG ĐẠT (có mặt suy biến / non-manifold)"
        return [
            ("Nguồn lưới", self.source_name),
            ("Định dạng", (self.format_ext or "MRML/RAM").upper()),
            ("Số đỉnh (tổng / tham chiếu)", f"{q['n_vertices']} / {q['n_referenced_vertices']}"),
            ("Số mặt (tam giác)", str(q["n_faces"])),
            ("Mặt suy biến (degenerate)", str(q["degenerate_faces"])),
            ("Cạnh non-manifold", str(q["non_manifold_edges"])),
            ("Cạnh biên (boundary edges)", f"{q['n_boundary_edges']} ({q['n_boundary_loops']} vòng)"),
            ("Số thành phần (components)", str(q["n_components"])),
            ("Đặc trưng Euler (χ)", str(q["euler_characteristic"])),
            ("Kín (watertight)", "Có" if q["is_watertight"] else "Không (lưới hở)"),
            ("Tự giao (self-intersections)", si_text),
            ("Diện tích bề mặt", area_text),
            ("Thể tích có dấu", vol_text),
            ("Kích thước bao (mm)", f"{bbox[0]:.2f} × {bbox[1]:.2f} × {bbox[2]:.2f}"),
            ("Kiểm tra QC cơ bản", verdict),
            ("Nhãn", f"{self.research_label} · cần bác sĩ xác nhận"),
        ]

    def summary_dict(self) -> Dict[str, Any]:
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
    """Kết quả đối chiếu bảo toàn hình học/tô-pô sau khi xuất rồi đọc lại."""

    format_ext: str
    vertices_preserved: bool
    faces_preserved: bool
    euler_preserved: bool
    boundary_edges_preserved: bool
    components_preserved: bool
    degenerate_preserved: bool
    non_manifold_preserved: bool
    area_abs_diff_mm2: float
    area_rel_diff: float
    area_preserved: bool
    volume_abs_diff_mm3: Optional[float]
    volume_rel_diff: Optional[float]
    volume_preserved: bool
    max_vertex_diff_mm: float
    expected_vertices: int
    actual_vertices: int
    passed: bool
    reasons: Tuple[str, ...]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "format_ext": self.format_ext,
            "vertices_preserved": self.vertices_preserved,
            "faces_preserved": self.faces_preserved,
            "euler_preserved": self.euler_preserved,
            "boundary_edges_preserved": self.boundary_edges_preserved,
            "components_preserved": self.components_preserved,
            "degenerate_preserved": self.degenerate_preserved,
            "non_manifold_preserved": self.non_manifold_preserved,
            "area_abs_diff_mm2": self.area_abs_diff_mm2,
            "area_rel_diff": self.area_rel_diff,
            "area_preserved": self.area_preserved,
            "volume_abs_diff_mm3": self.volume_abs_diff_mm3,
            "volume_rel_diff": self.volume_rel_diff,
            "volume_preserved": self.volume_preserved,
            "max_vertex_diff_mm": self.max_vertex_diff_mm,
            "expected_vertices": self.expected_vertices,
            "actual_vertices": self.actual_vertices,
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class MeshExportResult:
    """Kết quả xuất lưới ra STL/PLY/OBJ kèm kiểm chứng đọc lại."""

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
    """So sánh lưới nguồn và lưới đọc lại sau xuất theo đặc tính từng định dạng."""
    ext = format_ext.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise MeshIOStepError(f"Định dạng không hỗ trợ khi đối chiếu: {format_ext!r}")

    sq, rq = source.qc, reloaded.qc
    reasons: List[str] = []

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

    if ext in _LOSSLESS_FORMATS:
        expected_v = int(sq["n_vertices"])
        actual_v = int(rq["n_vertices"])
        if faces_ok and actual_v == expected_v:
            v_diff = float(np.max(np.abs(reloaded.vertices_lps - source.vertices_lps)))
            exact_idx = bool(np.array_equal(reloaded.faces, source.faces))
            exact_coords = bool(np.array_equal(reloaded.vertices_lps, source.vertices_lps))
            verts_ok = exact_idx and exact_coords
            if not exact_coords:
                reasons.append(f"Tọa độ float64 {ext} không khớp chính xác (max_diff={v_diff:.3e} mm)")
            if not exact_idx:
                reasons.append(f"Chỉ số mặt {ext} không khớp chính xác")
        else:
            v_diff = float("inf")
            verts_ok = False
            if actual_v != expected_v:
                reasons.append(f"Số đỉnh {ext} lệch: nguồn={expected_v}, đọc lại={actual_v}")
        metric_rel_tol = 1e-9
    else:
        # STL là triangle-soup float32: không lưu đỉnh không tham chiếu và gộp đỉnh trùng tọa độ.
        expected_v = _expected_stl_vertex_count(source.vertices_lps, source.faces)
        actual_v = int(rq["n_vertices"])
        max_coord = float(max(np.max(np.abs(source.vertices_lps)), 1.0))
        coord_tol = max(1e-5 * max_coord, 1e-6)
        if faces_ok:
            src_tri = source.vertices_lps[source.faces]
            rel_tri = reloaded.vertices_lps[reloaded.faces]
            v_diff = float(np.max(np.abs(rel_tri - src_tri)))
        else:
            v_diff = float("inf")
        verts_ok = (actual_v == expected_v) and (v_diff <= coord_tol)
        if actual_v != expected_v:
            reasons.append(f"Số đỉnh tham chiếu STL lệch: kỳ vọng={expected_v}, đọc lại={actual_v}")
        if v_diff > coord_tol:
            reasons.append(f"Lệch tọa độ STL vượt dung sai float32: {v_diff:.3e} > {coord_tol:.3e} mm")
        metric_rel_tol = 1e-5

    src_area = float(sq["surface_area_mm2"])
    rel_area = float(rq["surface_area_mm2"])
    area_abs = abs(rel_area - src_area)
    area_rel = area_abs / max(abs(src_area), 1.0)
    area_ok = area_rel <= metric_rel_tol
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
        vol_ok = vol_rel <= metric_rel_tol
        if not vol_ok:
            reasons.append(f"Thể tích lệch: nguồn={src_vol:.6f}, đọc lại={rel_vol:.6f} (rel={vol_rel:.3e})")

    passed = (
        verts_ok
        and faces_ok
        and euler_ok
        and bnd_ok
        and comp_ok
        and deg_ok
        and nm_ok
        and area_ok
        and vol_ok
    )
    return FormatEquivalenceReport(
        format_ext=ext,
        vertices_preserved=verts_ok,
        faces_preserved=faces_ok,
        euler_preserved=euler_ok,
        boundary_edges_preserved=bnd_ok,
        components_preserved=comp_ok,
        degenerate_preserved=deg_ok,
        non_manifold_preserved=nm_ok,
        area_abs_diff_mm2=area_abs,
        area_rel_diff=area_rel,
        area_preserved=area_ok,
        volume_abs_diff_mm3=vol_abs,
        volume_rel_diff=vol_rel,
        volume_preserved=vol_ok,
        max_vertex_diff_mm=v_diff,
        expected_vertices=expected_v,
        actual_vertices=actual_v,
        passed=passed,
        reasons=tuple(reasons),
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
    name: str = "ImplantVN_Mesh_IO",
    color: Sequence[float] = (0.72, 0.86, 0.94),
    opacity: float = 0.85,
    save_with_scene: bool = False,
) -> Any:
    """Tạo ``vtkMRMLModelNode`` trong Slicer RAS từ ``CBCT_LPS`` giữ nguyên độ chính xác ``float64``."""
    import slicer  # type: ignore
    import vtk  # type: ignore
    from vtk.util import numpy_support  # type: ignore

    verts = np.ascontiguousarray(vertices_lps, dtype=np.float64)
    tris = np.ascontiguousarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0 or not np.all(np.isfinite(verts)):
        raise MeshIOStepError(f"{name}: đỉnh CBCT_LPS phải có dạng (N, 3) hữu hạn và khác rỗng.")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0 or int(tris.min()) < 0 or int(tris.max()) >= len(verts):
        raise MeshIOStepError(f"{name}: mặt tam giác không hợp lệ.")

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

    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", str(name))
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


class MeshIOStep:
    """Bộ xử lý thuần Python cho Nhập/Xuất & QC lưới STL / PLY / OBJ.

    Không bao giờ thay đổi ``ReviewGraph`` hay tự chuyển trạng thái sang ``approved``.
    """

    def __init__(self) -> None:
        self.last_import: Optional[MeshQCResult] = None
        self.last_export: Optional[MeshExportResult] = None

    def inspect_mesh(
        self,
        vertices_lps: Any,
        faces: Any,
        *,
        source_name: str = "mesh",
        file_path: Optional[str] = None,
        format_ext: Optional[str] = None,
        strict: bool = True,
        area_tol_mm2: float = DEFAULT_AREA_TOL_MM2,
        check_self_intersections: bool = True,
        self_intersection_check_patch: bool = True,
        self_intersection_backend: str = "auto",
        extra_warnings: Sequence[str] = (),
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

        try:
            qc = summarize_mesh_qc(
                v,
                f,
                area_tol_mm2=area_tol_mm2,
                check_self_intersections=check_self_intersections,
                self_intersection_check_patch=self_intersection_check_patch,
                self_intersection_backend=self_intersection_backend,
            )
        except MeshError as exc:
            raise MeshIOStepError(f"Không tính được QC lưới: {exc}") from exc

        notes = list(extra_warnings)
        if not qc["ok"]:
            notes.append(
                f"CẢNH BÁO QC: {qc['degenerate_faces']} mặt suy biến, "
                f"{qc['non_manifold_edges']} cạnh non-manifold (chế độ lưu trữ/kiểm tra IOS thô; "
                "KHÔNG đạt chuẩn CAD chặt)."
            )
        if qc["units_warning"]:
            notes.append(f"Cảnh báo đơn vị: {qc['units_warning']}")
        if qc["self_intersections"]:
            notes.append(f"Phát hiện {qc['self_intersections']} cặp mặt tự giao.")

        return MeshQCResult(
            source_name=str(source_name),
            file_path=file_path,
            format_ext=format_ext,
            vertices_lps=v,
            faces=f,
            qc=qc,
            strict=bool(strict),
            warnings=tuple(notes),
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
        """Nạp lưới từ ``.stl``, ``.ply`` hoặc ``.obj`` và kiểm QC fail-closed."""
        ext = validate_mesh_extension(path)
        caught: List[str] = []
        try:
            with warnings.catch_warnings(record=True) as wlog:
                warnings.simplefilter("always", RuntimeWarning)
                vertices, faces = load_mesh(path, strict=strict)
                caught = [str(w.message) for w in wlog]
        except MeshIOError as exc:
            raise MeshIOStepError(f"Không nạp được tệp lưới ({ext}): {exc}") from exc

        resolved = Path(str(path))
        result = self.inspect_mesh(
            vertices,
            faces,
            source_name=resolved.name,
            file_path=str(resolved),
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
        source_name: str = "mesh",
        strict: bool = True,
        verify_roundtrip: bool = True,
        area_tol_mm2: float = DEFAULT_AREA_TOL_MM2,
        check_self_intersections: bool = True,
        self_intersection_check_patch: bool = True,
        self_intersection_backend: str = "auto",
        note: str = "V2-46 ESTIMATED",
    ) -> MeshExportResult:
        """Xuất lưới ``CBCT_LPS`` ra ``.stl``/``.ply``/``.obj``, rồi đọc lại xác nhận tương đương."""
        ext = validate_mesh_extension(output_path)
        source = self.inspect_mesh(
            vertices_lps,
            faces,
            source_name=source_name,
            format_ext=None,
            strict=strict,
            area_tol_mm2=area_tol_mm2,
            check_self_intersections=check_self_intersections,
            self_intersection_check_patch=self_intersection_check_patch,
            self_intersection_backend=self_intersection_backend,
        )
        dest = Path(os.fspath(output_path)) if isinstance(output_path, os.PathLike) else Path(str(output_path))
        if dest.exists() and not dest.is_file():
            raise MeshIOStepError(f"Đường dẫn xuất là thư mục hoặc không phải tệp thường: {dest}")
        if not dest.parent.exists():
            raise MeshIOStepError(f"Thư mục đích không tồn tại: {dest.parent}")

        try:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always", RuntimeWarning)
                n_written = write_mesh(dest, source.vertices_lps, source.faces, strict=strict, note=note)
        except MeshIOError as exc:
            raise MeshIOStepError(f"Không ghi được tệp lưới ({ext}): {exc}") from exc

        # Đọc lại từ đĩa và kiểm QC độc lập (khắc phục điểm yếu CAD!180171850 của BSR không kiểm kết quả ghi).
        # Với PLY/OBJ lossless, nếu đỉnh & mặt khớp từng bit thì dùng lại số tự giao của nguồn để tránh quét trùng,
        # còn STL (float32) luôn kiểm lại tự giao khi check_self_intersections=True (bài học V2-30).
        caught_reload: List[str] = []
        try:
            with warnings.catch_warnings(record=True) as wlog:
                warnings.simplefilter("always", RuntimeWarning)
                rel_v, rel_f = load_mesh(dest, strict=strict)
                caught_reload = [str(w.message) for w in wlog]
        except MeshIOError as exc:
            raise MeshIOStepError(f"Kiểm chứng đọc lại tệp {dest.name} thất bại: {exc}") from exc

        bit_exact_lossless = (
            ext in _LOSSLESS_FORMATS
            and np.array_equal(rel_v, source.vertices_lps)
            and np.array_equal(rel_f, source.faces)
        )
        recheck_si = bool(check_self_intersections) and not bit_exact_lossless
        reloaded = self.inspect_mesh(
            rel_v,
            rel_f,
            source_name=dest.name,
            file_path=str(dest),
            format_ext=ext,
            strict=strict,
            area_tol_mm2=area_tol_mm2,
            check_self_intersections=recheck_si,
            self_intersection_check_patch=self_intersection_check_patch,
            self_intersection_backend=self_intersection_backend,
            extra_warnings=caught_reload,
        )
        if bit_exact_lossless and check_self_intersections:
            reloaded.qc["self_intersections"] = source.qc["self_intersections"]
            reloaded.qc["strict_cad_ok"] = source.qc["strict_cad_ok"]

        equivalence = compare_roundtrip(source, reloaded, ext)
        if verify_roundtrip and not equivalence.passed:
            raise MeshIOStepError(
                f"Kiểm chứng roundtrip {ext.upper()} thất bại: {'; '.join(equivalence.reasons)}"
            )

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
        """Trích xuất lưới từ MRML (RAS -> CBCT_LPS), xuất tệp và kiểm chứng đọc lại."""
        vertices_lps, faces = mesh_from_mrml_model_node(node)
        node_name = node.GetName() if hasattr(node, "GetName") and node.GetName() else "MRML_Model"
        return self.export_mesh(
            vertices_lps,
            faces,
            output_path,
            source_name=str(node_name),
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
        """Nạp tệp STL/PLY/OBJ + QC fail-closed, sau đó tạo node MRML giữ ``float64``."""
        qc_res = self.import_mesh(
            path,
            strict=strict,
            area_tol_mm2=area_tol_mm2,
            check_self_intersections=check_self_intersections,
            self_intersection_check_patch=self_intersection_check_patch,
            self_intersection_backend=self_intersection_backend,
        )
        title = node_name or f"{Path(qc_res.source_name).stem}_ESTIMATED"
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
        source_name: str = "mesh",
        strict: bool = True,
        check_self_intersections: bool = True,
        self_intersection_check_patch: bool = True,
        self_intersection_backend: str = "auto",
    ) -> CrossFormatComparisonResult:
        """Xuất và đối chiếu đồng thời 3 định dạng ``.stl``, ``.ply``, ``.obj``."""
        out_dir = Path(output_dir)
        if not out_dir.is_dir():
            raise MeshIOStepError(f"Thư mục đầu ra không tồn tại: {out_dir}")
        clean_stem = str(stem).strip()
        if not clean_stem:
            raise MeshIOStepError("Tên gốc tệp (stem) không được rỗng.")

        results: Dict[str, MeshExportResult] = {}
        for ext in SUPPORTED_FORMATS:
            target = out_dir / f"{clean_stem}{ext}"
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
    "validate_mesh_extension",
]
