"""V2-46 (BSP-M8-01): Nhập/Xuất & QC lưới đa định dạng STL / PLY / OBJ (thuần Python).

Thuần Python ở mức module (không ``import slicer``/``vtk``/``qt`` ở top-level) để kiểm thử
độc lập ngoài Slicer. Mọi chuyển đổi hệ tọa độ RAS <-> CBCT_LPS đi duy nhất qua ``ivn.frames``.
Mọi kiểm tra hình học/tô-pô giữ nguyên cổng QC của ``ivn.mesh_qc`` / ``ivn.mesh_ops`` /
``ivn.mesh_selfint``, fail-closed với tệp hỏng/rỗng/mặt suy biến/non-manifold (kể cả đỉnh thắt)/
hướng mặt đảo hoặc mâu thuẫn/NaN/Inf/định dạng lạ/symlink, xuất nguyên tử qua thư mục tạm trước
khi công bố bằng ``os.replace``, đối chiếu chính xác ảnh float32 cho STL + hiệu tập cặp tự giao
``pairs_after - pairs_before`` (chặn mọi cặp tự giao mới kể cả khi tổng không đổi), yêu cầu đo
tự giao cho STL chặt, giữ nhãn ``ESTIMATED / RESEARCH ONLY`` và KHÔNG chạm ``ReviewGraph``.
"""
from __future__ import annotations

import json
import math
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path, PurePath
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn import frames
from ivn.atomic_io import atomic_replace_with_retry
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
_STATIC_INTERNAL_LABELS = frozenset(
    {
        "Mesh_Internal",
        "MRML_Model",
        "Bundle_Mesh",
        *(f"{base}_{tag}" for base in ("Mesh_Internal", "MRML_Model", "Bundle_Mesh") for tag in ("STL", "PLY", "OBJ")),
    }
)
_INTERNAL_LABEL_RE = re.compile(
    r"^(?:ImportedMesh_(?:STL|PLY|OBJ)_(?:0*[1-9][0-9]*)(?:_(?:STL|PLY|OBJ))?|"
    r"ImplantVN_ImportedMesh_(?:STL|PLY|OBJ)_(?:0*[1-9][0-9]*)_ESTIMATED)$",
    re.ASCII,
)
_QUOTED_PATH_RE = re.compile(
    r"['\"][^'\"]*?(?:[/\\]|\.(?:stl|ply|obj|vtk|off|txt))[^'\"]*['\"]",
    re.IGNORECASE,
)
_PATH_TOKEN_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]|~[/\\]|[/\\])[^\s'\",;:()\[\]{}]+|[^\s'\",;:()\[\]{}]+\.(?:stl|ply|obj|vtk|off|txt)",
    re.IGNORECASE,
)
_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
        "COM\u00b9",
        "COM\u00b2",
        "COM\u00b3",
        "LPT\u00b9",
        "LPT\u00b2",
        "LPT\u00b3",
    }
)
_WINDOWS_ILLEGAL_STEM_CHARS = frozenset('<>:"/\\|?*')


def _has_bool_elements(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool):
            return True
        if obj.dtype == object:
            return any(_has_bool_elements(item) for item in obj.flat)
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_bool_elements(item) for item in obj)
    return False


class MeshIOStepError(RuntimeError):
    """Lỗi fail-closed khi nhập, xuất, kiểm QC hoặc đối chiếu roundtrip lưới."""


class ModelBuilderQCError(MeshIOStepError, ValueError):
    """Lỗi fail-closed cho báo cáo tổng hợp QC mẫu in rỗng & cùi rời (V2-90)."""


_STRICT_LAB_CODE_RE = re.compile(r"\A[A-Z0-9_-]{1,16}\Z", re.ASCII)
_LAB_CODE_PHI_DIGITS_RE = re.compile(r"\d{9,}", re.ASCII)
_LAB_CODE_PHI_UNANCHORED_RE = re.compile(
    r"(?:PATIENT|MRN|HOUNSFIELD|MISCH|LEKHOLM|ZARB|CCCD|CMND|BENH[_-]?NHAN|HO[_-]?(?:VA[_-]?)?TEN|NGAY[_-]?SINH|BIRTH[_-]?DATE|ACCESSION|STUDY[_-]?ID|EMAIL|PHONE|GRAY[_-]?VAL|GRAYVALUE)",
    re.ASCII,
)
_LAB_CODE_PHI_DELIMITED_RE = re.compile(
    r"(?:^|[\W_0-9])(?:HU|BN|DOB|SDT|SSN|MRN|CCCD|CMND|GV)(?:$|[\W_0-9])|(?:^|[\W_0-9])D[_-]*[1-4](?:$|[\W_0-9])",
    re.ASCII,
)
_LAB_CODE_FORBIDDEN_LITERALS = frozenset({"NAN", "INF", "INFINITY", "TRUE", "FALSE", "NONE", "NULL"})


def _validate_lab_code(lab_code: Optional[Any]) -> Optional[str]:
    """Xác thực mã lab chặt chẽ ^[A-Z0-9_-]{1,16}$ (từ chối EvilStr/PHI/F06/đường dẫn, 0 echo)."""
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density

    if lab_code is None:
        return None
    if type(lab_code) is not str:
        raise ModelBuilderQCError("Mã lab (lab_code) phải là chuỗi str thuần hợp lệ.")
    if _STRICT_LAB_CODE_RE.fullmatch(lab_code) is None:
        raise ModelBuilderQCError(
            "Mã lab (lab_code) không hợp lệ; chỉ chấp nhận ^[A-Z0-9_-]{1,16}$ và không chứa PHI hoặc đường dẫn."
        )
    stripped_digits = re.sub(r"[_-]", "", lab_code)
    if (
        lab_code in _LAB_CODE_FORBIDDEN_LITERALS
        or _LAB_CODE_PHI_DIGITS_RE.search(stripped_digits) is not None
        or _LAB_CODE_PHI_UNANCHORED_RE.search(lab_code) is not None
        or _LAB_CODE_PHI_DELIMITED_RE.search(lab_code) is not None
    ):
        raise ModelBuilderQCError("Mã lab (lab_code) bị từ chối bởi chính sách chống PHI/F06.")
    try:
        reject_quantitative_density(lab_code, _path="lab_code")
    except BoneQualityError:
        raise ModelBuilderQCError("Mã lab (lab_code) bị từ chối bởi chính sách chống mật độ định lượng F06.") from None
    return lab_code


def sanitize_error_text(text: str) -> str:
    """Ẩn hoàn toàn đường dẫn cục bộ và tên tệp (kể cả chứa khoảng trắng) khỏi thông báo lỗi."""
    raw = str(text).replace("\r", " ").replace("\n", " ").strip()
    low = raw.lower()
    if "mesh file not found" in low:
        return "Không tìm thấy tệp lưới đã chọn."
    if "file name too long" in low or "errno 63" in low or "enametoolong" in low or "invalid or inaccessible" in low:
        return "Đường dẫn hoặc tên tệp lưới không hợp lệ hoặc quá dài."
    if "not a regular file" in low:
        return "Đường dẫn đã chọn không phải tệp thường."
    if "symbolic link" in low:
        return "Từ chối đường dẫn hoặc thư mục cha là symbolic link."
    if "parent directory does not exist" in low:
        return "Thư mục đích không tồn tại."
    if "backslashes on posix" in low:
        return "Đường dẫn xuất chứa dấu gạch chéo ngược không hợp lệ trên hệ POSIX."
    if "empty stl file" in low or "empty ply file" in low or "empty obj file" in low or "empty ascii stl" in low:
        return "Tệp lưới rỗng."
    if "invalid utf-8" in low or "non-utf-8" in low:
        return "Tệp lưới sai mã hóa UTF-8."
    if "unsupported mesh extension" in low:
        return "Đuôi tệp lưới không được hỗ trợ (chỉ nhận .stl, .ply, .obj)."
    if "contains 0 vertices" in low or "contains 0 faces" in low or "contains 0 triangles" in low:
        return "Tệp lưới không có đỉnh hoặc mặt tam giác hợp lệ."
    if "truncated" in low or "corrupt" in low or "payload differs" in low:
        return "Tệp lưới bị cắt cụt hoặc hỏng cấu trúc."
    if "out of bounds" in low:
        return "Chỉ số đỉnh trong mặt tam giác nằm ngoài phạm vi."
    if "nan or infinite" in low or "non-finite" in low:
        return "Lưới chứa tọa độ NaN hoặc vô cực."
    if "degenerate" in low:
        return "Lưới chứa mặt tam giác suy biến."
    if "self-intersecting polygon" in low or "triangulat" in low or "polygon face" in low:
        return "Đa giác không hợp lệ hoặc tự cắt, không thể tam giác hóa."

    cleaned = _QUOTED_PATH_RE.sub("<tệp đã chọn>", raw)
    cleaned = _PATH_TOKEN_RE.sub("<tệp đã chọn>", cleaned)
    return cleaned or "Lỗi không xác định khi xử lý lưới."


def _safe_source_label(
    label: Any,
    fallback: str = "Mesh_Internal",
    *,
    issued_labels: Optional[set[str]] = None,
) -> str:
    """Chỉ giữ nhãn nội bộ tĩnh hoặc nhãn động đã được chính ``MeshIOStep`` phát hành (ASCII, >= 1)."""
    raw = str(label or "").strip()
    if raw in _STATIC_INTERNAL_LABELS:
        return raw
    if issued_labels is not None:
        if raw in issued_labels and _INTERNAL_LABEL_RE.fullmatch(raw):
            return raw[:64]
        return fallback
    if _INTERNAL_LABEL_RE.fullmatch(raw):
        return raw[:64]
    return fallback


def validate_single_segment_stem(stem: Any) -> str:
    """Chặn đường dẫn thoát thư mục, ký tự cấm Windows (``* ? < > | " : / \\``), ký tự điều khiển, tên thiết bị."""
    if not isinstance(stem, str):
        raise MeshIOStepError("Tên gốc tệp (stem) phải là chuỗi hợp lệ.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in stem):
        raise MeshIOStepError("Tên gốc tệp (stem) không được chứa ký tự điều khiển ASCII.")
    if stem != stem.rstrip():
        raise MeshIOStepError("Tên gốc tệp (stem) không được kết thúc bằng khoảng trắng.")
    clean = stem.strip()
    base_before_dot = clean.split(".", 1)[0].rstrip(" .").upper() if clean else ""
    if (
        not clean
        or clean in (".", "..")
        or ".." in clean
        or clean.endswith(".")
        or any(ch in _WINDOWS_ILLEGAL_STEM_CHARS for ch in clean)
        or Path(clean).name != clean
        or len(Path(clean).parts) != 1
        or clean.upper() in _WINDOWS_RESERVED_STEMS
        or base_before_dot in _WINDOWS_RESERVED_STEMS
    ):
        raise MeshIOStepError("Tên gốc tệp (stem) phải là một đoạn tên hợp lệ, không chứa ký tự cấm hay '..'.")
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
            f"Định dạng lưới không được hỗ trợ; chỉ hỗ trợ {', '.join(SUPPORTED_FORMATS)}."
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
            "POSITIVE_OUTWARD": "Nhất quán, mọi vỏ kín hướng ngoài (thể tích dương)",
            "INVERTED_NEGATIVE_VOLUME": "CẢNH BÁO: đảo hướng mặt (thể tích âm)",
            "MIXED_COMPONENT_ORIENTATION": (
                f"LỖI: có {q.get('n_inverted_components', 1)}/{q['n_components']} vỏ kín bị đảo hướng"
            ),
            "NESTED_OR_UNDETERMINED": "CHƯA XÁC ĐỊNH: nhiều vỏ kín chồng hộp bao (chưa phân giải chứa nhau)",
            "INCONSISTENT": f"LỖI: {q['inconsistent_edges']} cạnh ngược hướng",
            "OPEN_UNVERIFIED": "Lưới hở (chưa xác định thể tích/hướng kín)",
        }
        orient_text = orient_map.get(str(q.get("orientation_status")), str(q.get("orientation_status", "UNKNOWN")))
        units_text = (
            "mm (AABB trong miền gợi ý cung răng 15–200 mm)"
            if q.get("units_verified_mm")
            else "CẢNH BÁO: AABB ngoài miền cung răng 15–200 mm (không tự nhân hệ số)"
        )
        geom_text = (
            "ĐẠT (kín, manifold, mọi vỏ hướng dương, 0 tự giao)"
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
            ("Đơn vị / kích thước", units_text),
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
    self_intersections_checked: bool
    self_intersections_preserved: bool
    cad_quality_preserved: bool
    area_abs_diff_mm2: float
    area_rel_diff: float
    area_preserved: bool
    volume_abs_diff_mm3: Optional[float]
    volume_rel_diff: Optional[float]
    volume_preserved: bool
    encoding_diff_mm: Optional[float]
    max_vertex_diff_mm: Optional[float]
    expected_vertices: int
    actual_vertices: int
    self_intersections_delta: Optional[int]
    self_intersections_gained: Optional[Tuple[Tuple[int, int], ...]]
    self_intersections_lost: Optional[Tuple[Tuple[int, int], ...]]
    passed: bool
    reasons: Tuple[str, ...]
    notes: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        out = {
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
            "self_intersections_checked": self.self_intersections_checked,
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
            "self_intersections_gained": (
                None if self.self_intersections_gained is None else [list(p) for p in self.self_intersections_gained]
            ),
            "self_intersections_lost": (
                None if self.self_intersections_lost is None else [list(p) for p in self.self_intersections_lost]
            ),
            "passed": self.passed,
            "reasons": list(self.reasons),
            "notes": list(self.notes),
        }
        try:
            json.dumps(out, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise MeshIOStepError("Báo cáo đối chiếu lưới chứa giá trị không tương thích JSON (NaN/Inf).") from exc
        return out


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


def _pair_set(raw_pairs: Any) -> Optional[set[Tuple[int, int]]]:
    if raw_pairs is None:
        return None
    out: set[Tuple[int, int]] = set()
    for p in raw_pairs:
        a, b = int(p[0]), int(p[1])
        out.add((a, b) if a <= b else (b, a))
    return out


def compare_roundtrip(
    source: MeshQCResult,
    reloaded: MeshQCResult,
    format_ext: str,
) -> FormatEquivalenceReport:
    """So sánh bảo toàn mã hóa (float64 cho PLY/OBJ, ảnh float32 chính xác cho STL) và QC hình học.

    Đối chiếu hiệu tập chỉ số cặp tự giao ``pairs_after - pairs_before`` để chặn mọi cặp tự giao
    mới phát sinh (kể cả khi một cặp cũ biến mất làm tổng không đổi). Với STL chặt (``strict=True``),
    bắt buộc phải có phép đo tự giao ở cả nguồn lẫn đích.
    """
    ext = format_ext.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise MeshIOStepError(f"Định dạng không hỗ trợ khi đối chiếu: {format_ext!r}")
    if not np.all(np.isfinite(source.vertices_lps)) or not np.all(np.isfinite(reloaded.vertices_lps)):
        raise MeshIOStepError("Lưới nguồn hoặc đọc lại chứa tọa độ NaN/Inf.")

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
    encoding_diff: Optional[float]
    v_diff: Optional[float]
    if ext in _LOSSLESS_FORMATS:
        expected_v = int(sq["n_vertices"])
        actual_v = int(rq["n_vertices"])
        if faces_ok and actual_v == expected_v:
            encoding_diff = float(np.max(np.abs(reloaded.vertices_lps - source.vertices_lps)))
            if not math.isfinite(encoding_diff):
                raise MeshIOStepError("Sai lệch tọa độ không hữu hạn (NaN/Inf).")
            v_diff = encoding_diff
            exact_idx = bool(np.array_equal(reloaded.faces, source.faces))
            exact_coords = bool(np.array_equal(reloaded.vertices_lps, source.vertices_lps))
            verts_ok = exact_idx and exact_coords
            if not exact_coords:
                reasons.append(f"Tọa độ float64 {ext} không khớp chính xác (max_diff={encoding_diff:.3e} mm)")
            if not exact_idx:
                reasons.append(f"Chỉ số mặt {ext} không khớp chính xác")
        else:
            encoding_diff = None
            v_diff = None
            verts_ok = False
            if actual_v != expected_v:
                reasons.append(f"Số đỉnh {ext} lệch: nguồn={expected_v}, đọc lại={actual_v}")
        expected_area_ref = float(sq["surface_area_mm2"])
        expected_vol_ref = sq["signed_volume_mm3"]
        metric_rel_tol = 1e-9
    else:
        expected_tri = _expected_stl_triangles(source.vertices_lps, source.faces)
        expected_v = int(len(np.unique(expected_tri.reshape(-1, 3), axis=0)))
        actual_v = int(rq["n_vertices"])
        if faces_ok:
            rel_tri = reloaded.vertices_lps[reloaded.faces].copy()
            rel_tri[rel_tri == 0.0] = 0.0
            encoding_diff = float(np.max(np.abs(rel_tri - expected_tri)))
            exact_f32 = bool(np.array_equal(rel_tri, expected_tri))
            v_diff = float(np.max(np.abs(rel_tri - source.vertices_lps[source.faces])))
            if not math.isfinite(encoding_diff) or not math.isfinite(v_diff):
                raise MeshIOStepError("Sai lệch tam giác STL không hữu hạn (NaN/Inf).")
        else:
            encoding_diff = None
            exact_f32 = False
            v_diff = None
        verts_ok = (actual_v == expected_v) and exact_f32
        if actual_v != expected_v:
            reasons.append(f"Số đỉnh tham chiếu STL lệch: kỳ vọng={expected_v}, đọc lại={actual_v}")
        if not exact_f32:
            diff_label = "không so sánh được (khác số mặt)" if encoding_diff is None else f"{encoding_diff:.3e} mm"
            reasons.append(
                f"Góc tam giác STL không khớp ảnh float32 của nguồn (encoding_diff={diff_label})"
            )
        if v_diff is not None and v_diff > 0.0 and exact_f32:
            notes.append(f"STL làm tròn float64→float32 (lệch lượng tử hóa tối đa {v_diff:.3e} mm).")
        expected_area_ref = _triangles_surface_area(expected_tri)
        expected_vol_ref = (
            _triangles_signed_volume(expected_tri)
            if (sq["signed_volume_mm3"] is not None)
            else None
        )
        metric_rel_tol = 1e-9

    encoding_preserved = bool(verts_ok and faces_ok)

    src_area = float(sq["surface_area_mm2"])
    rel_area = float(rq["surface_area_mm2"])
    if not math.isfinite(src_area) or not math.isfinite(rel_area) or not math.isfinite(expected_area_ref):
        raise MeshIOStepError("Diện tích lưới chứa NaN/Inf.")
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
        src_vf = float(src_vol)
        rel_vf = float(rel_vol)
        if not math.isfinite(src_vf) or not math.isfinite(rel_vf):
            raise MeshIOStepError("Thể tích lưới chứa NaN/Inf.")
        vol_abs = abs(rel_vf - src_vf)
        vol_rel = vol_abs / max(abs(src_vf), 1.0)
        if expected_vol_ref is not None and math.isfinite(float(expected_vol_ref)):
            vol_enc_rel = abs(rel_vf - float(expected_vol_ref)) / max(abs(float(expected_vol_ref)), 1.0)
            vol_ok = vol_enc_rel <= metric_rel_tol and (vol_rel <= (1e-9 if ext in _LOSSLESS_FORMATS else 1e-5))
        else:
            vol_ok = False
        if not vol_ok:
            reasons.append(f"Thể tích lệch: nguồn={src_vol:.6f}, đọc lại={rel_vol:.6f} (rel={vol_rel:.3e})")

    # 2. Đối chiếu tập cặp tự giao (pairs_after - pairs_before) và yêu cầu SI cho STL chặt.
    src_si = sq.get("self_intersections")
    rel_si = rq.get("self_intersections")
    src_pairs = _pair_set(sq.get("self_intersection_pairs"))
    rel_pairs = _pair_set(rq.get("self_intersection_pairs"))
    si_checked = (src_si is not None) and (rel_si is not None) and (src_pairs is not None) and (rel_pairs is not None)

    gained: Optional[Tuple[Tuple[int, int], ...]] = None
    lost: Optional[Tuple[Tuple[int, int], ...]] = None
    si_delta: Optional[int] = (int(rel_si) - int(src_si)) if (src_si is not None and rel_si is not None) else None

    if si_checked:
        assert src_pairs is not None and rel_pairs is not None
        gained = tuple(sorted(rel_pairs - src_pairs))
        lost = tuple(sorted(src_pairs - rel_pairs))
        if gained:
            si_ok = False
            reasons.append(
                f"Định dạng {ext.upper()} phát sinh {len(gained)} cặp tự giao mới "
                f"(gained={list(gained[:5])}, lost={len(lost)}, tổng {src_si}->{rel_si})"
            )
        else:
            si_ok = True
            if lost:
                notes.append(
                    f"Lưu trữ {ext.upper()} làm giảm {len(lost)} cặp tự giao do gộp đỉnh trùng "
                    f"(gained=0, {src_si} -> {rel_si})."
                )
    else:
        if src_si is not None and rel_si is None:
            si_ok = False
            reasons.append("Mất kết quả kiểm tra tự giao khi đọc lại.")
        elif ext == ".stl" and source.strict:
            si_ok = False
            reasons.append("Xuất STL ở chế độ chặt (strict=True) bắt buộc kiểm tra tự giao (không được tắt SI).")
        elif ext == ".stl":
            si_ok = False
            notes.append("Lưu thô STL khi tắt kiểm tra tự giao (si=None): chưa xác nhận tự giao.")
        else:
            # PLY/OBJ lossless bit-exact: không đổi tọa độ/mặt, nhưng vẫn ghi rõ chưa chạy đo SI.
            si_ok = bool(encoding_preserved)
            notes.append(f"Chưa kiểm tra tự giao khi đối chiếu {ext.upper()} (si=None).")

    orient_degraded = (
        sq.get("orientation_status") == "POSITIVE_OUTWARD"
        and rq.get("orientation_status") != "POSITIVE_OUTWARD"
    )
    cad_degraded = (
        (bool(sq.get("strict_cad_ok")) and not bool(rq.get("strict_cad_ok")))
        or (bool(sq.get("geometry_manifold_ok")) and not bool(rq.get("geometry_manifold_ok")))
        or (bool(sq.get("is_closed_manifold")) and not bool(rq.get("is_closed_manifold")))
        or (bool(sq.get("is_oriented")) and not bool(rq.get("is_oriented")))
        or orient_degraded
    )
    cad_ok = not cad_degraded
    if cad_degraded:
        reasons.append(
            f"Chất lượng CAD suy giảm sau xuất {ext.upper()} "
            f"(strict_cad_ok: {sq.get('strict_cad_ok')} -> {rq.get('strict_cad_ok')}, "
            f"orientation: {sq.get('orientation_status')} -> {rq.get('orientation_status')})"
        )

    base_topo_ok = bool(euler_ok and bnd_ok and comp_ok and deg_ok and nm_ok and nmv_ok and area_ok and vol_ok and cad_ok)
    if ext == ".stl" and not source.strict and not si_checked:
        # Lưu thô STL không bật SI: cho phép lưu nếu mã hóa & tô-pô khớp, NHƯNG geometry_qc_preserved=False!
        geometry_qc_preserved = False
        passed = bool(encoding_preserved and base_topo_ok)
    else:
        geometry_qc_preserved = bool(base_topo_ok and si_ok and (si_checked if ext == ".stl" else True))
        passed = bool(encoding_preserved and base_topo_ok and si_ok)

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
        self_intersections_checked=si_checked,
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
        self_intersections_gained=gained,
        self_intersections_lost=lost,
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
    safe_name = _safe_source_label(name, fallback="ImplantVN_Mesh_IO_ESTIMATED")
    if _has_bool_elements(vertices_lps) or np.iscomplexobj(vertices_lps):
        raise MeshIOStepError(f"{safe_name}: đỉnh CBCT_LPS không chấp nhận kiểu boolean hoặc số phức.")
    if _has_bool_elements(faces) or np.iscomplexobj(faces):
        raise MeshIOStepError(f"{safe_name}: mặt tam giác không chấp nhận kiểu boolean hoặc số phức.")
    try:
        verts = np.ascontiguousarray(vertices_lps, dtype=np.float64)
        raw_faces = np.asarray(faces)
    except (TypeError, ValueError) as exc:
        raise MeshIOStepError(f"{safe_name}: không chuyển đổi được mảng đỉnh/mặt hợp lệ.") from exc
    if raw_faces.dtype.kind not in "iu":
        raise MeshIOStepError(f"{safe_name}: chỉ số mặt tam giác phải là số nguyên (không nhận float).")
    tris = np.ascontiguousarray(raw_faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0 or not np.all(np.isfinite(verts)):
        raise MeshIOStepError(f"{safe_name}: đỉnh CBCT_LPS phải có dạng (N, 3) hữu hạn và khác rỗng.")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0 or int(tris.min()) < 0 or int(tris.max()) >= len(verts):
        raise MeshIOStepError(f"{safe_name}: mặt tam giác không hợp lệ.")
    if _has_bool_elements(color) or _has_bool_elements(opacity) or np.iscomplexobj(color) or np.iscomplexobj(opacity):
        raise MeshIOStepError(f"{safe_name}: color/opacity không chấp nhận kiểu boolean hoặc số phức.")
    try:
        rgb = np.asarray(color, dtype=np.float64)
        op_val = float(opacity)
    except (TypeError, ValueError) as exc:
        raise MeshIOStepError(f"{safe_name}: color/opacity phải là số thực hữu hạn.") from exc
    if rgb.shape != (3,) or not np.all(np.isfinite(rgb)) or not math.isfinite(op_val):
        raise MeshIOStepError(f"{safe_name}: color/opacity phải hữu hạn.")

    import slicer  # type: ignore
    import vtk  # type: ignore
    from vtk.util import numpy_support  # type: ignore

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
    orient = qc.get("orientation_status")
    if orient == "INVERTED_NEGATIVE_VOLUME":
        notes.append("Cảnh báo hướng mặt: thể tích có dấu âm (đảo pháp tuyến toàn lưới).")
    elif orient == "MIXED_COMPONENT_ORIENTATION":
        notes.append(
            f"Cảnh báo hướng mặt: có {qc.get('n_inverted_components', 1)}/{qc['n_components']} "
            "vỏ kín bị đảo hướng (thể tích thành phần âm)."
        )
    elif orient == "OPEN_WITH_INVERTED_CLOSED_COMPONENT":
        notes.append(
            f"Cảnh báo hướng mặt: lưới có kèm {qc.get('n_inverted_components', 1)} "
            "vỏ kín bị đảo hướng (thể tích thành phần âm)."
        )
    elif orient == "NESTED_OR_UNDETERMINED":
        notes.append("Cảnh báo hướng mặt: nhiều vỏ kín chồng hộp bao, chưa phân giải quan hệ chứa nhau.")
    if qc["units_warning"]:
        notes.append(f"Cảnh báo kích thước AABB: {qc['units_warning']}")
    if qc["self_intersections"] is None:
        notes.append("Chưa kiểm tra tự giao (self_intersections=None).")
    elif qc["self_intersections"] > 0:
        notes.append(f"Phát hiện {qc['self_intersections']} cặp mặt tự giao.")
    return tuple(notes)


def _apply_precomputed_si(
    qc: Dict[str, Any],
    precomputed_si: Optional[int],
    precomputed_pairs: Optional[List[List[int]]],
) -> Dict[str, Any]:
    """Gắn lại kết quả tự giao (cả số cặp và tập chỉ số) cho lưới khớp từng bit."""
    updated = dict(qc)
    updated["self_intersections"] = None if precomputed_si is None else int(precomputed_si)
    updated["self_intersection_pairs"] = None if precomputed_pairs is None else [list(p) for p in precomputed_pairs]
    geom_ok = bool(
        updated["ok"]
        and updated["is_closed_manifold"]
        and (updated.get("orientation_status") == "POSITIVE_OUTWARD")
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
        self.last_qc: Optional[MeshQCResult] = None
        self._import_seq: int = 0
        self._issued_labels: set[str] = set()

    def clear(self) -> None:
        """Xóa sạch kết quả nhập/xuất/QC tạm khi đổi ca, đóng ca hoặc khi thao tác mới thất bại."""
        self.last_import = None
        self.last_export = None
        self.last_qc = None
        self._issued_labels.clear()

    def _next_internal_import_name(self, ext: str) -> str:
        self._import_seq += 1
        tag = ext.lstrip(".").upper()
        name = f"ImportedMesh_{tag}_{self._import_seq:03d}"
        self._issued_labels.add(name)
        for out_tag in ("STL", "PLY", "OBJ"):
            self._issued_labels.add(f"{name}_{out_tag}")
        self._issued_labels.add(f"ImplantVN_{name}_ESTIMATED")
        return name

    def _resolve_source_label(self, label: Any, fallback: str = "Mesh_Internal") -> str:
        return _safe_source_label(label, fallback=fallback, issued_labels=self._issued_labels)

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
        _precomputed_si_pairs: Optional[List[List[int]]] = None,
    ) -> MeshQCResult:
        """Chạy ``check_mesh`` + ``summarize_mesh_qc`` và chặn fail-closed nếu không đạt."""
        self.last_qc = None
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
        except MeshIOStepError:
            raise
        except Exception as exc:
            raise MeshIOStepError(f"Lưới không hợp lệ: {sanitize_error_text(str(exc))}") from exc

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
        except MeshIOStepError:
            raise
        except Exception as exc:
            raise MeshIOStepError(f"Không tính được QC lưới: {sanitize_error_text(str(exc))}") from exc

        if _precomputed_si is not None and check_self_intersections:
            qc = _apply_precomputed_si(qc, _precomputed_si, _precomputed_si_pairs)

        if strict and qc["non_manifold_vertices"] > 0:
            raise MeshIOStepError(
                f"Từ chối fail-closed: phát hiện {qc['non_manifold_vertices']} đỉnh non-manifold "
                f"(đỉnh thắt: {qc['pinch_vertices']})."
            )
        if strict and qc["inconsistent_edges"] > 0:
            raise MeshIOStepError(
                f"Từ chối fail-closed: phát hiện {qc['inconsistent_edges']} cạnh có hướng mặt mâu thuẫn."
            )
        if strict and (
            int(qc.get("n_inverted_components") or 0) > 0
            or qc.get("orientation_status") in (
                "MIXED_COMPONENT_ORIENTATION",
                "INVERTED_NEGATIVE_VOLUME",
                "OPEN_WITH_INVERTED_CLOSED_COMPONENT",
            )
        ):
            raise MeshIOStepError(
                f"Từ chối fail-closed: hướng mặt vỏ kín không hợp lệ hoặc có vỏ thể tích âm chưa phân giải "
                f"({qc.get('orientation_status')}; số vỏ bị đảo: {qc.get('n_inverted_components')})."
            )

        notes = _build_qc_warnings(qc, extra_warnings)
        qc_res = MeshQCResult(
            source_name=self._resolve_source_label(source_name),
            file_path=file_path,
            format_ext=format_ext,
            vertices_lps=v,
            faces=f,
            qc=qc,
            strict=bool(strict),
            warnings=notes,
        )
        self.last_qc = qc_res
        return qc_res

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
        self.clear()
        ext = validate_mesh_extension(path)
        caught: List[str] = []
        try:
            with warnings.catch_warnings(record=True) as wlog:
                warnings.simplefilter("always", RuntimeWarning)
                vertices, faces = load_mesh(path, strict=strict)
                caught = [sanitize_error_text(str(w.message)) for w in wlog]
        except (MeshIOError, OSError) as exc:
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

        Xuất STL chặt (``strict=True``) bắt buộc kiểm tra tự giao (``check_self_intersections=True``)
        và đối chiếu hiệu tập cặp tự giao ``pairs_after - pairs_before``. Nếu thất bại ở bất kỳ bước nào,
        tệp tạm bị xóa và tệp đích cũ (nếu có) được bảo toàn nguyên vẹn.
        """
        self.last_export = None
        self.last_qc = None
        ext = validate_mesh_extension(output_path)
        if ext == ".stl" and strict:
            if not check_self_intersections:
                raise MeshIOStepError(
                    "Xuất STL ở chế độ QC chặt (strict=True) bắt buộc bật kiểm tra tự giao (check_self_intersections=True)."
                )
            if not verify_roundtrip:
                raise MeshIOStepError(
                    "Xuất STL ở chế độ QC chặt (strict=True) bắt buộc bật kiểm chứng roundtrip (verify_roundtrip=True)."
                )
            if not self_intersection_check_patch:
                raise MeshIOStepError(
                    "Xuất STL ở chế độ QC chặt (strict=True) bắt buộc bật kiểm tra chồng mặt đồng phẳng (self_intersection_check_patch=True)."
                )
        try:
            dest = _normalize_output_path(output_path, require_supported_ext=True)
        except (MeshIOError, OSError) as exc:
            raise MeshIOStepError(f"Đường dẫn xuất không hợp lệ ({ext}): {sanitize_error_text(str(exc))}") from exc

        safe_src = self._resolve_source_label(source_name)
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
                    _precomputed_si_pairs=source.qc["self_intersection_pairs"] if bit_exact_lossless else None,
                )

                equivalence = compare_roundtrip(source, reloaded, ext)
                if verify_roundtrip and not equivalence.passed:
                    raise MeshIOStepError(
                        f"Kiểm chứng roundtrip {ext.upper()} thất bại: {'; '.join(equivalence.reasons)}"
                    )

                _assert_safe_output_target(dest)
                atomic_replace_with_retry(staged, dest)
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
        return self.export_mesh(
            vertices_lps,
            faces,
            output_path,
            source_name="MRML_Model",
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
        title = (
            self._resolve_source_label(node_name, fallback=f"ImplantVN_{qc_res.source_name}_ESTIMATED")
            if node_name
            else f"ImplantVN_{qc_res.source_name}_ESTIMATED"
        )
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
        """Xuất và đối chiếu đồng thời 3 định dạng ``.stl``, ``.ply``, ``.obj`` trong ``output_dir``.

        Tiền kiểm hợp lệ (stem, symlink, đường dẫn đích) cho cả 3 tệp trước khi ghi tệp đầu tiên
        để không tạo tệp nửa chừng khi một đích không hợp lệ. Mỗi tệp được công bố nguyên tử bằng ``os.replace``.
        """
        out_dir = Path(output_dir)
        if out_dir.is_symlink() or not out_dir.is_dir():
            raise MeshIOStepError("Thư mục đầu ra không tồn tại hoặc là symbolic link.")
        clean_stem = validate_single_segment_stem(stem)
        resolved_dir = out_dir.resolve()

        # Tiền kiểm cả 3 đường dẫn đích trước khi chạm đĩa.
        targets: Dict[str, Path] = {}
        for ext in SUPPORTED_FORMATS:
            candidate = out_dir / f"{clean_stem}{ext}"
            try:
                norm_target = _normalize_output_path(candidate, require_supported_ext=True)
            except MeshIOError as exc:
                raise MeshIOStepError(
                    f"Tiền kiểm đường dẫn đích ({ext}) thất bại: {sanitize_error_text(str(exc))}"
                ) from exc
            if norm_target.parent.resolve() != resolved_dir:
                raise MeshIOStepError("Đường dẫn đích thoát khỏi thư mục đầu ra.")
            targets[ext] = norm_target

        results: Dict[str, MeshExportResult] = {}
        for ext in SUPPORTED_FORMATS:
            results[ext] = self.export_mesh(
                vertices_lps,
                faces,
                targets[ext],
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


def _verify_and_serialize_print_qc(print_qc: Any) -> Dict[str, Any]:
    from ivn.print_model import (
        ArticulatorMountSpec,
        DrainHoleSpec,
        HollowPrintReadinessQC,
        PrintModelError,
        _HOLLOW_PRINT_QC_FIELDS,
        _base_planar_dist_3d,
    )

    if type(print_qc) is not HollowPrintReadinessQC:
        raise ModelBuilderQCError("print_qc phải là thực thể chính xác HollowPrintReadinessQC (cấm lớp con/giả mạo).")
    if set(print_qc.__dict__.keys()) != _HOLLOW_PRINT_QC_FIELDS:
        raise ModelBuilderQCError("print_qc chứa thuộc tính lạ hoặc thiếu trường bắt buộc.")
    try:
        HollowPrintReadinessQC.validate(print_qc)
    except PrintModelError as exc:
        raise ModelBuilderQCError("print_qc không đạt kiểm tra tính toàn vẹn nội tại.") from exc

    # Độc lập đối chiếu lại mọi mục con, khoảng cách hình học và trạng thái tổng hợp
    n_hat = np.asarray(print_qc.build_plate_normal_lps, dtype=np.float64)
    n_norm = float(np.linalg.norm(n_hat))
    if not math.isfinite(n_norm) or abs(n_norm - 1.0) > 1e-6:
        raise ModelBuilderQCError("Vector pháp tuyến bàn in trong print_qc không hợp lệ.")

    mount_items: List[Dict[str, Any]] = []
    seen_mids = set()
    for ms in print_qc.articulator_mounts:
        if type(ms) is not ArticulatorMountSpec:
            raise ModelBuilderQCError("Phần tử articulator_mounts không đúng kiểu ArticulatorMountSpec.")
        try:
            ArticulatorMountSpec.validate(ms)
        except PrintModelError as exc:
            raise ModelBuilderQCError("Thông số khớp cắn articulator không hợp lệ.") from exc
        mid = _validate_lab_code(ms.mount_id)
        if mid is None or mid in seen_mids:
            raise ModelBuilderQCError("Mã articulator_mount bị trùng hoặc không hợp lệ.")
        seen_mids.add(mid)
        mount_items.append(
            {
                "mount_id": mid,
                "center_lps": [float(c) for c in ms.center_lps],
                "radius_mm": float(ms.radius_mm),
            }
        )

    drain_items: List[Dict[str, Any]] = []
    seen_dids = set()
    for dh in print_qc.drain_holes:
        if type(dh) is not DrainHoleSpec:
            raise ModelBuilderQCError("Phần tử drain_holes không đúng kiểu DrainHoleSpec.")
        try:
            DrainHoleSpec.validate(dh)
        except PrintModelError as exc:
            raise ModelBuilderQCError("Thông số lỗ thoát nhựa không hợp lệ.") from exc
        did = _validate_lab_code(dh.hole_id)
        if did is None or did in seen_dids:
            raise ModelBuilderQCError("Mã lỗ thoát nhựa bị trùng hoặc không hợp lệ.")
        seen_dids.add(did)
        drain_items.append(
            {
                "hole_id": did,
                "center_lps": [float(c) for c in dh.center_lps],
                "radius_mm": float(dh.radius_mm),
                "axis_lps": None if dh.axis_lps is None else [float(c) for c in dh.axis_lps],
                "depth_mm": None if dh.depth_mm is None else float(dh.depth_mm),
            }
        )

    # Đối chiếu chéo số cặp trùng khớp cắn & lỗ thoát chạm khớp cắn
    re_mount_overlaps = 0
    for i in range(len(print_qc.articulator_mounts)):
        ma = print_qc.articulator_mounts[i]
        for j in range(i + 1, len(print_qc.articulator_mounts)):
            mb = print_qc.articulator_mounts[j]
            if _base_planar_dist_3d(ma.center_lps, mb.center_lps, n_hat) <= (ma.radius_mm + mb.radius_mm):
                re_mount_overlaps += 1
    if re_mount_overlaps != print_qc.mount_overlap_pair_count:
        raise ModelBuilderQCError("Số cặp khớp cắn trùng nhau không khớp dữ liệu con.")

    re_dm_overlaps = 0
    re_eligible_drains = 0
    for dh in print_qc.drain_holes:
        has_conflict = False
        for ms in print_qc.articulator_mounts:
            if _base_planar_dist_3d(dh.center_lps, ms.center_lps, n_hat) <= (dh.radius_mm + ms.radius_mm):
                re_dm_overlaps += 1
                has_conflict = True
        if (not has_conflict) and (dh.radius_mm >= print_qc.min_drain_radius_mm):
            re_eligible_drains += 1
    if re_dm_overlaps != print_qc.drain_mount_overlap_count:
        raise ModelBuilderQCError("Số lỗ thoát chạm khớp cắn không khớp dữ liệu con.")
    if print_qc.valid_drain_hole_count > re_eligible_drains:
        raise ModelBuilderQCError("Số lỗ thoát hợp lệ vượt quá số lỗ thoát đạt bán kính và không va chạm.")
    if (
        type(print_qc.cavity_count) is not int
        or type(print_qc.vented_cavity_count) is not int
        or print_qc.cavity_count < 0
        or print_qc.vented_cavity_count < 0
        or print_qc.vented_cavity_count > print_qc.cavity_count
        or print_qc.vented_cavity_count > print_qc.valid_drain_hole_count
        or (print_qc.valid_drain_hole_count > 0 and print_qc.vented_cavity_count < 1)
        or ((not print_qc.is_hollow) and (print_qc.valid_drain_hole_count != 0 or print_qc.vented_cavity_count != 0))
        or (print_qc.is_hollow and print_qc.cavity_count < 1)
    ):
        raise ModelBuilderQCError("Số khoang rỗng hoặc số khoang có lỗ thoát không nhất quán.")

    if len(mount_items) > 0:
        if print_qc.base_face_count == 0 and print_qc.mount_all_on_base is True:
            raise ModelBuilderQCError("mount_all_on_base không thể True khi base_face_count bằng 0.")
        if (
            print_qc.min_mount_edge_margin_measured_mm is None
            or (print_qc.min_mount_edge_margin_measured_mm < 0.0 and print_qc.mount_all_on_base is True)
        ):
            raise ModelBuilderQCError("mount_all_on_base mâu thuẫn với biên khoảng cách khớp cắn đo được.")

    # Đối chiếu chéo 6 cờ con và trạng thái tổng
    checks = {
        "base_planarity": (print_qc.base_face_count > 0)
        and (print_qc.base_planarity_error_mm <= print_qc.max_base_planarity_tol_mm),
        "base_contact_area": (print_qc.base_face_count > 0)
        and (print_qc.base_contact_area_mm2 >= print_qc.min_base_contact_area_mm2),
        "wall_thickness": print_qc.measured_min_wall_thickness_mm >= print_qc.min_wall_thickness_mm,
        "suction_cup_relief": (
            (
                print_qc.valid_drain_hole_count >= 1
                and print_qc.vented_cavity_count == print_qc.cavity_count
                and re_dm_overlaps == 0
            )
            if print_qc.is_hollow
            else (re_dm_overlaps == 0)
        ),
        "mount_pairwise_non_overlap": re_mount_overlaps == 0,
        "mount_edge_margin": (
            True
            if len(mount_items) == 0
            else (
                print_qc.mount_all_on_base
                and print_qc.min_mount_edge_margin_measured_mm is not None
                and print_qc.min_mount_edge_margin_measured_mm >= print_qc.min_mount_edge_margin_mm
            )
        ),
    }
    expected_failed = [name for name, ok in checks.items() if not ok]
    expected_overall = "PASS" if not expected_failed else "FAIL"
    if (
        type(print_qc.failed_checks) is not tuple
        or not all(type(x) is str for x in print_qc.failed_checks)
        or list(print_qc.failed_checks) != expected_failed
        or print_qc.overall_status != expected_overall
    ):
        raise ModelBuilderQCError("Trạng thái tổng hợp của print_qc mâu thuẫn với các kiểm tra con.")
    if (
        print_qc.status != STATUS_ESTIMATED
        or print_qc.review_status != "draft_ai"
        or print_qc.requires_doctor_confirmation is not True
    ):
        raise ModelBuilderQCError("Cờ quản trị ESTIMATED/draft_ai của print_qc bị thay đổi trái phép.")

    return {
        "overall_status": expected_overall,
        "failed_checks": expected_failed,
        "is_hollow": bool(print_qc.is_hollow),
        "base_face_count": int(print_qc.base_face_count),
        "base_contact_area_mm2": float(print_qc.base_contact_area_mm2),
        "min_base_contact_area_mm2": float(print_qc.min_base_contact_area_mm2),
        "base_planarity_error_mm": float(print_qc.base_planarity_error_mm),
        "max_base_planarity_tol_mm": float(print_qc.max_base_planarity_tol_mm),
        "measured_min_wall_thickness_mm": float(print_qc.measured_min_wall_thickness_mm),
        "min_wall_thickness_mm": float(print_qc.min_wall_thickness_mm),
        "drain_hole_count": len(drain_items),
        "valid_drain_hole_count": int(print_qc.valid_drain_hole_count),
        "cavity_count": int(print_qc.cavity_count),
        "vented_cavity_count": int(print_qc.vented_cavity_count),
        "min_drain_radius_mm": float(print_qc.min_drain_radius_mm),
        "drain_mount_overlap_count": int(re_dm_overlaps),
        "articulator_mount_count": len(mount_items),
        "mount_overlap_pair_count": int(re_mount_overlaps),
        "min_mount_pair_clearance_mm": (
            None if print_qc.min_mount_pair_clearance_mm is None else float(print_qc.min_mount_pair_clearance_mm)
        ),
        "min_mount_edge_margin_measured_mm": (
            None
            if print_qc.min_mount_edge_margin_measured_mm is None
            else float(print_qc.min_mount_edge_margin_measured_mm)
        ),
        "min_mount_edge_margin_mm": float(print_qc.min_mount_edge_margin_mm),
        "mount_all_on_base": bool(print_qc.mount_all_on_base),
        "drain_holes": drain_items,
        "articulator_mounts": mount_items,
        "checks": checks,
        "status": STATUS_ESTIMATED,
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
    }


def _verify_and_serialize_die_qc(die_qc: Any) -> Dict[str, Any]:
    from ivn.tooth_isolate import (
        IsolatedDieInsertionQC,
        ToothIsolationError,
        _ISOLATED_DIE_QC_FIELDS,
    )

    if type(die_qc) is not IsolatedDieInsertionQC:
        raise ModelBuilderQCError("die_qc phải là thực thể chính xác IsolatedDieInsertionQC (cấm lớp con/giả mạo).")
    if set(die_qc.__dict__.keys()) != _ISOLATED_DIE_QC_FIELDS:
        raise ModelBuilderQCError("die_qc chứa thuộc tính lạ hoặc thiếu trường bắt buộc.")
    try:
        IsolatedDieInsertionQC.validate(die_qc)
    except ToothIsolationError as exc:
        raise ModelBuilderQCError("die_qc không đạt kiểm tra tính toàn vẹn nội tại.") from exc

    re_frac = die_qc.undercut_area_mm2 / die_qc.evaluated_surface_area_mm2
    if not math.isfinite(re_frac) or abs(die_qc.undercut_area_fraction - re_frac) > 1e-12:
        raise ModelBuilderQCError("Tỉ lệ diện tích undercut trong die_qc mâu thuẫn với diện tích đo được.")
    if die_qc.undercut_face_count == die_qc.evaluated_face_count:
        if abs(die_qc.undercut_area_mm2 - die_qc.evaluated_surface_area_mm2) > 1e-6 * die_qc.evaluated_surface_area_mm2 + 1e-9:
            raise ModelBuilderQCError("Toàn bộ mặt đều undercut nhưng diện tích undercut không khớp tổng diện tích.")

    checks = {
        "undercut": re_frac <= die_qc.max_undercut_area_fraction,
        "margin_smoothness": die_qc.max_margin_turn_deg_measured <= die_qc.max_margin_turn_deg,
    }
    expected_failed = [name for name, ok in checks.items() if not ok]
    expected_overall = "PASS" if not expected_failed else "FAIL"
    if (
        type(die_qc.failed_checks) is not tuple
        or not all(type(x) is str for x in die_qc.failed_checks)
        or list(die_qc.failed_checks) != expected_failed
        or die_qc.overall_status != expected_overall
    ):
        raise ModelBuilderQCError("Trạng thái tổng hợp của die_qc mâu thuẫn với các kiểm tra con.")
    if (
        die_qc.status != STATUS_ESTIMATED
        or die_qc.review_status != "draft_ai"
        or die_qc.requires_doctor_confirmation is not True
    ):
        raise ModelBuilderQCError("Cờ quản trị ESTIMATED/draft_ai của die_qc bị thay đổi trái phép.")

    return {
        "overall_status": expected_overall,
        "failed_checks": expected_failed,
        "evaluated_face_count": int(die_qc.evaluated_face_count),
        "undercut_face_count": int(die_qc.undercut_face_count),
        "evaluated_surface_area_mm2": float(die_qc.evaluated_surface_area_mm2),
        "undercut_area_mm2": float(die_qc.undercut_area_mm2),
        "undercut_area_fraction": float(die_qc.undercut_area_fraction),
        "max_undercut_area_fraction": float(die_qc.max_undercut_area_fraction),
        "margin_vertex_count": int(die_qc.margin_vertex_count),
        "margin_length_mm": float(die_qc.margin_length_mm),
        "max_margin_turn_deg_measured": float(die_qc.max_margin_turn_deg_measured),
        "mean_margin_turn_deg_measured": float(die_qc.mean_margin_turn_deg_measured),
        "max_margin_turn_deg": float(die_qc.max_margin_turn_deg),
        "checks": checks,
        "status": STATUS_ESTIMATED,
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
    }


def print_model_and_die_qc_summary(
    print_qc: Optional[Any] = None,
    die_qc: Optional[Any] = None,
    *,
    lab_code: Optional[str] = None,
) -> Dict[str, Any]:
    """Tạo bản tóm tắt QC mẫu in rỗng & cùi rời chống giả mạo, không chứa PHI và ``allow_nan=False``.

    Chỉ đọc thuần túy (KHÔNG chạm ``ReviewGraph``), yêu cầu đúng kiểu runtime gốc của
    ``HollowPrintReadinessQC`` / ``IsolatedDieInsertionQC``, đối chiếu độc lập toàn bộ mục con,
    kiểm ``lab_code`` chặt theo ``^[A-Z0-9_-]{1,16}$`` (0 phản hồi PHI) và luôn gắn nhãn
    ``ESTIMATED`` / ``draft_ai`` / ``requires_doctor_confirmation=True``.
    """
    clean_lab_code = _validate_lab_code(lab_code)
    print_section = None if print_qc is None else _verify_and_serialize_print_qc(print_qc)
    die_section = None if die_qc is None else _verify_and_serialize_die_qc(die_qc)

    combined_failed: List[str] = []
    if print_section is not None:
        combined_failed.extend(f"print:{name}" for name in print_section["failed_checks"])
    if die_section is not None:
        combined_failed.extend(f"die:{name}" for name in die_section["failed_checks"])

    if print_section is None and die_section is None:
        overall_status = "UNKNOWN"
    elif combined_failed:
        overall_status = "FAIL"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "summary_kind": "model_builder_print_and_die_qc",
        "lab_code": clean_lab_code,
        "overall_status": overall_status,
        "failed_checks": combined_failed,
        "print_readiness": print_section,
        "die_insertion": die_section,
        "status": STATUS_ESTIMATED,
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "disclaimer": RESEARCH_LABEL,
    }
    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ModelBuilderQCError("Bản tóm tắt QC chứa giá trị không thể tuần tự hóa JSON hữu hạn.") from exc
    return payload


__all__ = [
    "CrossFormatComparisonResult",
    "FormatEquivalenceReport",
    "LABEL_VI",
    "MeshExportResult",
    "MeshIOStep",
    "MeshIOStepError",
    "MeshQCResult",
    "ModelBuilderQCError",
    "RESEARCH_LABEL",
    "STATUS_ESTIMATED",
    "STL_RESEARCH_LABEL",
    "SUPPORTED_FORMATS",
    "compare_roundtrip",
    "mesh_from_mrml_model_node",
    "mesh_to_mrml_model_node",
    "print_model_and_die_qc_summary",
    "sanitize_error_text",
    "validate_mesh_extension",
    "validate_single_segment_stem",
]
