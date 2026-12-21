"""Step 2 (F02) Pano & FDI presenter + thin Qt widget for ImplantVN 3D Slicer shell.

Cleanly separated into:
- Pure-Python headless layer (zero Qt/VTK/Slicer imports required):
  ``PanoStepPresenter``, ``PanoStepState``, ``FdiTableRow``, ``PanoStepError``,
  ``convert_control_points_to_lps``, and ``extract_markups_control_points_lps``.
- Thin Qt presentation layer (guarded ``qt`` / ``ctk`` import): ``PanoStepWidget``.

Invariants enforced:
- Zero duplicated geometric, CPR, segmentation, or FDI numbering math: strictly
  delegates to ``ivn.pano`` (``fit_arch_curve``, ``render_panoramic``,
  ``assign_fdi_numbers``, ``validate_pano_fdi_detections``).
- Coordinate frame discipline: ``SLICER_RAS`` -> ``CBCT_LPS`` conversions go
  exclusively through ``ivn.frames.ras_to_lps_points`` (never inline sign-flips).
- Zero hardcoded clinical thresholds (``THAM_SO_MO``): ``PanoConfig`` MUST be
  provided explicitly by the caller/config.
- Fail-closed ``needs_manual_selection`` workflow: never auto-selects a tooth
  when manual selection is required; ``review_status`` is always ``"draft_ai"``
  (never ``"approved"``).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

import ivn.decision.model as _decision_model
from ivn.fdi_assign import FdiAssignConfig
from ivn.frames import ras_to_lps_points
from ivn.geom.dicom_io import DISPLAY_RANGE, Volume
from ivn.planner import suggest_ct_site
from ivn.pano import (
    ArchCurve,
    FdiNumberingResult,
    FdiToothDetection,
    MissingSiteCandidate,
    PanoConfig,
    PanoError,
    PanoramicResult,
    _check_points_in_volume_fov,
    _trilinear_sample,
    assign_fdi_numbers,
    compare_arch_control,
    fit_arch_curve,
    render_panoramic,
    validate_pano_fdi_detections,
)

try:
    import ctk  # type: ignore  # noqa: F401
    import qt  # type: ignore

    _HAS_QT = True
except ImportError:
    ctk = None  # type: ignore
    qt = None  # type: ignore
    _HAS_QT = False

__all__ = [
    "CBCT_DOMAIN_SHIFT_WARNING_VI",
    "FdiTableRow",
    "INPUT_FRAMES",
    "PANO_WIDTH_WARNING_VI",
    "PanoStepError",
    "PanoStepPresenter",
    "PanoStepState",
    "PanoStepWidget",
    "QUADRANT_LABELS_VI",
    "THIRD_MOLAR_FDI",
    "VALID_PERMANENT_FDI",
    "convert_control_points_to_lps",
    "extract_markups_control_points_lps",
    "load_pano_bsr_preset",
]

INPUT_FRAMES: Tuple[str, ...] = ("CBCT_LPS", "SLICER_RAS")

VALID_PERMANENT_FDI = frozenset(
    q * 10 + slot for q in (1, 2, 3, 4) for slot in range(1, 9)
)
THIRD_MOLAR_FDI = frozenset({18, 28, 38, 48})

QUADRANT_LABELS_VI: Dict[int, str] = {
    1: "Hàm trên phải (Q1)",
    2: "Hàm trên trái (Q2)",
    3: "Hàm dưới trái (Q3)",
    4: "Hàm dưới phải (Q4)",
}

PANO_WIDTH_WARNING_VI = (
    "Không dùng pano để đo chiều rộng ngoài–trong (buccolingual width) "
    "hoặc khoảng an toàn implant 3D."
)
CBCT_DOMAIN_SHIFT_WARNING_VI = (
    "Cảnh báo chuyển miền (cbct_reconstruction): Ảnh toàn cảnh tái tạo cong từ CBCT (CPR) "
    "khác với phim 2D OPG chuẩn — bác sĩ cần kiểm tra và xác nhận lại bảng răng FDI."
)

_FLAG_REASONS_VI: Dict[str, str] = {
    "missing_teeth_mask": "Thiếu mặt nạ phân đoạn răng",
    "no_usable_teeth_mask": "Mặt nạ không có thành phần răng phù hợp",
    "missing_fdi_config": "Thiếu cấu hình đánh số răng FDI",
    "ambiguous_jaw": "Không xác định được hàm của các thành phần răng",
    "unresolved_tooth_labels": "Không xác định được số FDI của một hoặc nhiều thành phần răng",
    "multiple_missing_sites": "Phát hiện nhiều vị trí mất răng ứng viên — cần bác sĩ chọn đúng 1 vị trí mục tiêu",
    "duplicate_fdi": "Trùng số răng FDI (duplicate_fdi)",
    "anatomy_order_violation": "Vi phạm thứ tự giải phẫu dọc cung răng (anatomy_order_violation)",
    "partial_fov_suspected": "FOV giới hạn / thiếu đối xứng hai bên đường giữa (partial_fov_suspected)",
    "midline_ambiguous": "Răng gần đường giữa chưa rõ phân chia Trái/Phải (midline_ambiguous)",
    "slot_overflow": "Vượt số lượng slot trong cung phần tư (slot_overflow)",
    "jaw_mismatch": "Răng phát hiện không khớp hàm đang chọn (jaw_mismatch)",
    "narrow_unconfirmed_gap": "Khoảng trống hẹp chưa đủ tỷ lệ xác nhận mất răng (narrow_unconfirmed_gap)",
    "low_confidence_detections": "Có răng độ tin cậy thấp (low_confidence_detections)",
    "unbounded_distal_absence": "Thiếu răng phía xa không có răng giới hạn phía xa (unbounded_distal_absence)",
    "domain_shift_cbct_reconstruction": "Ảnh toàn cảnh tái tạo cong từ CBCT (cbct_reconstruction)",
}


class PanoStepError(PanoError):
    """Fail-closed error raised by the F02 Pano & FDI Slicer step."""


@dataclass(frozen=True)
class FdiTableRow:
    """Single row prepared for the F02 FDI UI table."""

    fdi: int
    quadrant: int
    quadrant_label_vi: str
    s_mm: float
    confidence: float
    flags: Tuple[str, ...]
    status: str
    status_label_vi: str
    centroid_lps: Optional[Tuple[float, float, float]]
    pano_col_px: Optional[float]
    pano_row_px: Optional[float]
    voxel_count: Optional[int]
    mesiodistal_width_mm: Optional[float]


@dataclass(frozen=True)
class PanoStepState:
    """Immutable UI snapshot for Step 2 (F02 Panoramic Arch & FDI Numbering)."""

    arch_curve: Optional[ArchCurve]
    panoramic: Optional[PanoramicResult]
    pano_image: Optional[np.ndarray]
    pano_metadata: Dict[str, Any]
    fdi_result: Optional[FdiNumberingResult]
    fdi_table_rows: Tuple[FdiTableRow, ...]
    third_molar_absent_info: Tuple[int, ...]
    missing_site_candidates: Tuple[MissingSiteCandidate, ...]
    status: str
    requires_manual_selection: bool
    manual_selection_warning_vi: Optional[str]
    domain_shift_warning_vi: Optional[str]
    pano_width_warning_vi: str
    suggested_target_fdi: Optional[int]
    selected_target_fdi: Optional[int]
    confirmed_target_fdi: Optional[int]
    confirmed_by: Optional[str]
    step_confirmed: bool
    can_proceed: bool
    base_manual_selection_warning_vi: Optional[str] = None
    review_status: str = "draft_ai"
    frame: str = "CBCT_LPS"


def _empty_state() -> PanoStepState:
    base_msg = "Chưa chạy bước F02 Pano & FDI."
    return PanoStepState(
        arch_curve=None,
        panoramic=None,
        pano_image=None,
        pano_metadata={},
        fdi_result=None,
        fdi_table_rows=(),
        third_molar_absent_info=(),
        missing_site_candidates=(),
        status="not_run",
        requires_manual_selection=True,
        manual_selection_warning_vi=base_msg,
        domain_shift_warning_vi=None,
        pano_width_warning_vi=PANO_WIDTH_WARNING_VI,
        suggested_target_fdi=None,
        selected_target_fdi=None,
        confirmed_target_fdi=None,
        confirmed_by=None,
        step_confirmed=False,
        can_proceed=False,
        base_manual_selection_warning_vi=base_msg,
        review_status="draft_ai",
        frame="CBCT_LPS",
    )


def _contains_bool(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool):
            return True
        if obj.dtype == np.dtype(object):
            return any(_contains_bool(x) for x in obj.flat)
        return False
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(x) for x in obj)
    return False


def convert_control_points_to_lps(
    control_points: Any,
    *,
    input_frame: str = "CBCT_LPS",
) -> np.ndarray:
    """Validate control points and convert ``SLICER_RAS`` -> ``CBCT_LPS`` via ``ivn.frames``."""
    if not isinstance(input_frame, str) or input_frame not in INPUT_FRAMES:
        raise PanoStepError(
            f"input_frame không hợp lệ: {input_frame!r}; chỉ chấp nhận {INPUT_FRAMES}"
        )
    if control_points is None or isinstance(control_points, (str, bytes)):
        raise PanoStepError("control_points không hợp lệ hoặc bị thiếu")

    raw_input: Any = control_points
    if not isinstance(raw_input, np.ndarray):
        try:
            raw_input = list(raw_input)
        except TypeError as exc:
            raise PanoStepError(f"Không đọc được mảng control_points: {exc}") from exc

    if _contains_bool(raw_input):
        raise PanoStepError("control_points không được chứa giá trị boolean")

    try:
        arr = np.asarray(raw_input)
    except Exception as exc:
        raise PanoStepError(f"Không đọc được mảng control_points: {exc}") from exc

    if arr.dtype == np.dtype(bool) or np.iscomplexobj(arr):
        raise PanoStepError("control_points không được là kiểu boolean hoặc số phức")
    try:
        pts = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PanoStepError(f"control_points phải chứa giá trị số thực: {exc}") from exc

    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise PanoStepError(
            f"control_points phải có shape (N, 3) với N >= 1, nhận {pts.shape}"
        )
    if not np.all(np.isfinite(pts)):
        raise PanoStepError("control_points chứa NaN hoặc Inf")

    if input_frame == "SLICER_RAS":
        return np.array(ras_to_lps_points(pts), dtype=np.float64, copy=True)
    return np.array(pts, dtype=np.float64, copy=True)


def extract_markups_control_points_lps(markups_node: Any) -> np.ndarray:
    """Extract control points from a Slicer Markups node (RAS) into ``CBCT_LPS``."""
    if markups_node is None:
        raise PanoStepError("markups_node không được là None")
    get_count = getattr(markups_node, "GetNumberOfControlPoints", None)
    if not callable(get_count):
        raise PanoStepError("markups_node thiếu phương thức GetNumberOfControlPoints khả gọi")

    raw_n = get_count()
    if isinstance(raw_n, (bool, np.bool_)) or not isinstance(raw_n, (int, np.integer)):
        raise PanoStepError(
            f"GetNumberOfControlPoints phải trả về số nguyên (không nhận bool): {raw_n!r}"
        )
    n_pts = int(raw_n)
    if n_pts < 1:
        raise PanoStepError("markups_node chưa có điểm cung hàm nào")

    get_defined_count = getattr(markups_node, "GetNumberOfDefinedControlPoints", None)
    if callable(get_defined_count):
        raw_def = get_defined_count()
        if isinstance(raw_def, (bool, np.bool_)) or not isinstance(raw_def, (int, np.integer)):
            raise PanoStepError("GetNumberOfDefinedControlPoints phải trả về số nguyên hợp lệ")
        if int(raw_def) != n_pts:
            raise PanoStepError(
                f"markups_node có điểm chưa xác định tọa độ ({int(raw_def)}/{n_pts})"
            )

    get_parent = getattr(markups_node, "GetParentTransformNode", None)
    parent_tf = get_parent() if callable(get_parent) else None

    get_world = getattr(markups_node, "GetNthControlPointPositionWorld", None)
    get_local = getattr(markups_node, "GetNthControlPointPosition", None)
    if callable(get_world):
        getter = get_world
        if parent_tf is not None:
            try:
                from .mrml_bridge import _parent_world_matrix_ras

                _parent_world_matrix_ras(markups_node)
            except Exception as exc:
                raise PanoStepError(f"Parent transform của markups_node không hợp lệ: {exc}") from exc
    elif callable(get_local):
        if parent_tf is not None:
            raise PanoStepError(
                "markups_node có parent transform nhưng thiếu GetNthControlPointPositionWorld "
                "— từ chối đọc tọa độ cục bộ chưa biến đổi"
            )
        getter = get_local
    else:
        raise PanoStepError(
            "markups_node thiếu phương thức đọc tọa độ điểm khả gọi (GetNthControlPointPositionWorld)"
        )

    get_status = getattr(markups_node, "GetNthControlPointPositionStatus", None)
    pos_defined = getattr(markups_node, "PositionDefined", None)
    pos_undefined = getattr(markups_node, "PositionUndefined", None)
    pos_preview = getattr(markups_node, "PositionPreview", None)

    pts_ras: List[List[Any]] = []
    for idx in range(n_pts):
        if callable(get_status):
            st = get_status(idx)
            if isinstance(st, (bool, np.bool_)):
                raise PanoStepError(f"Trạng thái điểm thứ {idx} không hợp lệ (boolean)")
            if pos_defined is not None:
                if (
                    st != pos_defined
                    or (pos_undefined is not None and st == pos_undefined)
                    or (pos_preview is not None and st == pos_preview)
                ):
                    raise PanoStepError(f"Điểm thứ {idx} chưa ở trạng thái PositionDefined")
            else:
                if (
                    not isinstance(st, (int, np.integer))
                    or int(st) != 2
                    or (pos_undefined is not None and st == pos_undefined)
                    or (pos_preview is not None and st == pos_preview)
                ):
                    raise PanoStepError(f"Điểm thứ {idx} chưa ở trạng thái PositionDefined (mã={st!r})")
        pos: List[Any] = [math.nan, math.nan, math.nan]
        try:
            ok = getter(idx, pos)
        except Exception as exc:
            raise PanoStepError(f"Không đọc được tọa độ điểm thứ {idx}: {exc}") from exc
        if ok is False or (isinstance(ok, (int, np.integer)) and int(ok) == 0):
            raise PanoStepError(f"Không đọc được tọa độ thế giới của điểm thứ {idx} (trả về False)")
        if ok is not None and ok is not True and not (isinstance(ok, (int, np.integer)) and int(ok) == 1):
            raise PanoStepError(f"Giá trị trả về đọc tọa độ điểm thứ {idx} không hợp lệ")
        if len(pos) != 3 or any(
            isinstance(c, (bool, np.bool_))
            or not isinstance(c, (int, float, np.integer, np.floating))
            or not math.isfinite(float(c))
            for c in pos
        ):
            raise PanoStepError(f"Điểm thứ {idx} có tọa độ không hữu hạn hoặc chưa được ghi")
        pts_ras.append([float(pos[0]), float(pos[1]), float(pos[2])])

    return convert_control_points_to_lps(pts_ras, input_frame="SLICER_RAS")


def _preview_config(volume: Volume, points: np.ndarray, slab_mm: float) -> PanoConfig:
    """Display sampling only. Centre the 48 mm preview at the manual arch."""
    # Bound world Z by the voxel centres, including oblique / reversed stacks.
    extent = volume.affine[2, :3] * (np.array(volume.data.shape[::-1]) - 1)
    origin = volume.affine[2, 3]
    z = float(np.median(points[:, 2]))
    vol_z_min = float(origin + np.minimum(extent, 0).sum())
    vol_z_max = float(origin + np.maximum(extent, 0).sum())
    # V2-66 (Opus55 #63): render_panoramic (PN-4) reads any window containing 0 as
    # arch-relative and adds the arch height. Express the 48 mm world window
    # [max(z-24, vol_min), min(z+24, vol_max)] directly relative to z so that
    # the interpretation is identical at every arch height.
    z_min_rel = max(-24.0, vol_z_min - z)
    z_max_rel = min(24.0, vol_z_max - z)
    if not (np.isfinite(z_min_rel) and np.isfinite(z_max_rel)
            and z_min_rel <= 0.0 <= z_max_rel and z_min_rel < z_max_rel):
        raise PanoStepError("Cung nằm ngoài phạm vi Z của thể tích CBCT.")
    # Display pitch and unused, mandatory FDI fields follow scripts/slicer_smoke.py.
    # No tooth mask enters the preview, so none of the FDI thresholds are applied.
    return PanoConfig(
        min_control_points=3, curve_samples=256,
        pixel_spacing_s_mm=0.4, pixel_spacing_z_mm=0.4,
        slab_thickness_mm=slab_mm, slab_step_mm=0.5,
        z_min_mm=z_min_rel,
        z_max_mm=z_max_rel,
        projection_mode="mip", min_tooth_voxels=25, min_confidence_threshold=0.60,
        missing_gap_ratio_threshold=1.55, midline_tolerance_mm=2.0, max_arch_offset_mm=8.0,
    )


def load_pano_bsr_preset(path: Path | None = None) -> dict[str, Any]:
    """Load the observed CCurvedSlice slab default (BP!140de23a0)."""
    if path is None:
        path = Path(__file__).resolve().parents[4] / "config" / "presets" / "pano_bsr_observed.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PanoStepError("Không đọc được preset Pano BSR") from exc
    if not isinstance(payload, dict):
        raise PanoStepError("Preset Pano phải là một đối tượng JSON")
    if (
        payload.get("preset_source") != "bsr_observed"
        or payload.get("bsr_va") != "BP!140de23a0"
        or payload.get("requires_doctor_confirmation") is not True
        or payload.get("status_label") != "ESTIMATED"
    ):
        raise PanoStepError("Preset Pano thiếu nguồn BSR đã xác minh")
    slab = payload.get("slab_thickness_mm")
    if (
        isinstance(slab, bool)
        or not isinstance(slab, (int, float))
        or not 1.0 <= slab <= 40.0
    ):
        raise PanoStepError("Bề dày slab trong preset Pano không hợp lệ")
    return payload


def cpr_section(volume: Volume, pano: PanoramicResult, index: int) -> np.ndarray:
    """Vertical section at a uniform arc sample. Left to right is lingual to buccal."""
    arch = pano.arch
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(arch.sample_s_mm):
        raise PanoStepError("Vị trí lát cắt nằm ngoài cung.")
    # Use the exact fitted normal and row coordinates. Do not extrapolate outside
    # the FOV (the shared trilinear sampler clips at the voxel boundary).
    half = int(np.floor(0.5 * pano.slab_thickness_mm / pano.pixel_spacing_s_mm))
    offsets = np.arange(-half, half + 1) * pano.pixel_spacing_s_mm
    plane = (arch.sample_points_lps[index] +
             offsets[:, None] * arch.sample_buccal_normals_lps[index])
    grid = np.broadcast_to(plane, (len(pano.z_mm_coords), len(plane), 3)).copy()
    grid[:, :, 2] = pano.z_mm_coords[:, None]
    corners = grid[[0, 0, -1, -1], [0, -1, 0, -1]]
    _check_points_in_volume_fov(corners, np.linalg.inv(volume.affine), volume.data.shape, label="CPR")
    i, j, k = volume.lps_to_index(grid.reshape(-1, 3)).T
    image = _trilinear_sample(volume.data, k, j, i).reshape(grid.shape[:2])
    if not np.isfinite(image).all():
        raise PanoStepError("Giá trị CBCT không hợp lệ trên lát cắt.")
    return image.astype(np.float32)


def _validate_reviewer_id(
    reviewer: Any,
    reviewers_path: Optional[Union[Path, str]] = None,
) -> str:
    """Delegate clinician allowlist + AI/agent validation strictly to ``ivn.decision.model._validate_reviewer``."""
    return _decision_model._validate_reviewer(
        reviewer,
        err_cls=PanoStepError,
        context="người duyệt F02",
        reviewers_path=reviewers_path,
    )


def _validate_fdi_choice(fdi: Any) -> int:
    """Validate manual permanent FDI tooth number in ``{11..18, 21..28, 31..38, 41..48}``."""
    if isinstance(fdi, (bool, np.bool_)) or not isinstance(fdi, (int, np.integer)):
        raise PanoStepError(f"Mã răng FDI phải là số nguyên (không nhận bool): {fdi!r}")
    fdi_int = int(fdi)
    if fdi_int not in VALID_PERMANENT_FDI:
        raise PanoStepError(
            f"Mã răng FDI không hợp lệ: {fdi_int} "
            "(chỉ chấp nhận răng vĩnh viễn 11..18, 21..28, 31..38, 41..48)"
        )
    return fdi_int


def _build_fdi_table_rows(detections: Sequence[FdiToothDetection]) -> Tuple[FdiTableRow, ...]:
    rows: List[FdiTableRow] = []
    for det in detections:
        flags = tuple(det.flags)
        is_flagged = len(flags) > 0
        rows.append(
            FdiTableRow(
                fdi=int(det.fdi),
                quadrant=int(det.quadrant),
                quadrant_label_vi=QUADRANT_LABELS_VI.get(int(det.quadrant), f"Q{det.quadrant}"),
                s_mm=float(det.s_mm),
                confidence=float(det.confidence),
                flags=flags,
                status="flagged" if is_flagged else "ok",
                status_label_vi="Cần kiểm tra" if is_flagged else "Đạt",
                centroid_lps=det.centroid_lps,
                pano_col_px=det.pano_col_px,
                pano_row_px=det.pano_row_px,
                voxel_count=det.voxel_count,
                mesiodistal_width_mm=det.mesiodistal_width_mm,
            )
        )
    return tuple(rows)


def _build_domain_shift_warning(fdi_result: FdiNumberingResult) -> Optional[str]:
    if fdi_result.domain_shift_warning == "cbct_reconstruction":
        return CBCT_DOMAIN_SHIFT_WARNING_VI
    if fdi_result.domain_shift_warning:
        return f"Cảnh báo chuyển miền: {fdi_result.domain_shift_warning}"
    return None


def _build_manual_selection_warning(
    fdi_result: FdiNumberingResult,
    requires_manual: bool,
) -> Optional[str]:
    if not requires_manual:
        return None

    reasons: List[str] = []

    def _add(msg: str) -> None:
        if msg and msg not in reasons:
            reasons.append(msg)

    if fdi_result.duplicate_fdi:
        dup_str = ", ".join(str(x) for x in fdi_result.duplicate_fdi)
        _add(f"Trùng mã FDI (duplicate_fdi): {dup_str}")
    if fdi_result.anatomy_order_violation:
        _add("Vi phạm thứ tự giải phẫu dọc cung hàm (anatomy_order_violation)")
    if fdi_result.partial_fov_suspected:
        _add("FOV giới hạn / thiếu đối xứng hai bên đường giữa (partial_fov_suspected)")
    if len(fdi_result.missing_site_candidates) > 1:
        cands = ", ".join(str(c.fdi) for c in fdi_result.missing_site_candidates)
        _add(f"Nhiều vị trí mất răng ứng viên ({cands})")
    elif (
        fdi_result.status == "ok"
        and fdi_result.target_site_fdi is None
        and not fdi_result.missing_site_candidates
    ):
        _add(
            "Không phát hiện khoảng mất răng ứng viên "
            "(cung hàm đủ răng hoặc chỉ vắng răng khôn 18/28/38/48)"
        )

    for flag in fdi_result.flags:
        if flag == "domain_shift_cbct_reconstruction":
            continue
        _add(_FLAG_REASONS_VI.get(flag, f"Cờ cảnh báo: {flag}"))

    if fdi_result.domain_shift_warning is not None:
        _add(f"Nguồn ảnh chuyển miền ({fdi_result.domain_shift_warning})")

    if not reasons:
        _add("Trạng thái cần bác sĩ kiểm tra và chọn vị trí mất răng thủ công")

    return (
        "CẦN BÁC SĨ CHỌN THỦ CÔNG (needs_manual_selection): "
        + "; ".join(reasons)
        + ". Hệ thống không tự động chọn răng."
    )


def _build_pano_metadata(
    arch_curve: Optional[ArchCurve],
    panoramic: Optional[PanoramicResult],
    fdi_result: FdiNumberingResult,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "frame": fdi_result.frame,
        "review_status": "draft_ai",
        "pano_source": fdi_result.pano_source,
        "domain_shift_warning": fdi_result.domain_shift_warning,
        "pano_width_warning_vi": PANO_WIDTH_WARNING_VI,
    }
    if arch_curve is not None:
        meta["arch_jaw"] = arch_curve.arch_jaw
        meta["arc_length_mm"] = float(arch_curve.arc_length_mm)
        meta["midline_s_mm"] = float(arch_curve.midline_s_mm)
    if panoramic is not None:
        meta["image_shape"] = tuple(int(dim) for dim in panoramic.image.shape)
        meta["pixel_spacing_s_mm"] = float(panoramic.pixel_spacing_s_mm)
        meta["pixel_spacing_z_mm"] = float(panoramic.pixel_spacing_z_mm)
        meta["slab_thickness_mm"] = float(panoramic.slab_thickness_mm)
        meta["projection_mode"] = str(panoramic.projection_mode)
    return meta


def _assert_draft_ai_only(
    arch_curve: Optional[ArchCurve],
    panoramic: Optional[PanoramicResult],
    fdi_result: FdiNumberingResult,
) -> None:
    if arch_curve is not None and arch_curve.review_status != "draft_ai":
        raise PanoStepError(
            f"arch_curve.review_status phải là 'draft_ai', nhận {arch_curve.review_status!r}"
        )
    if panoramic is not None and panoramic.review_status != "draft_ai":
        raise PanoStepError(
            f"panoramic.review_status phải là 'draft_ai', nhận {panoramic.review_status!r}"
        )
    if fdi_result.review_status != "draft_ai":
        raise PanoStepError(
            f"fdi_result.review_status phải là 'draft_ai', nhận {fdi_result.review_status!r}"
        )


def _build_state(
    *,
    arch_curve: Optional[ArchCurve],
    panoramic: Optional[PanoramicResult],
    fdi_result: FdiNumberingResult,
    comparison: Optional[dict] = None,
    ct_teeth: Optional[Sequence[FdiToothDetection]] = None,
) -> PanoStepState:
    _assert_draft_ai_only(arch_curve, panoramic, fdi_result)

    requires_manual = (
        fdi_result.status == "needs_manual_selection"
        or fdi_result.target_site_fdi is None
        or "low_confidence_detections" in fdi_result.flags
    )
    step_status = fdi_result.status
    if requires_manual and step_status == "ok":
        step_status = "needs_manual_selection"
    suggested = None if requires_manual else int(fdi_result.target_site_fdi)  # type: ignore[arg-type]
    # Never auto-pick when manual selection is required; never auto-confirm in any case.
    selected = None if requires_manual else suggested
    base_warning = _build_manual_selection_warning(fdi_result, requires_manual)
    meta = _build_pano_metadata(arch_curve, panoramic, fdi_result)
    if comparison is not None:
        meta["arch_comparison"] = comparison
    if (suggested is not None and fdi_result.pano_source == "cbct_reconstruction"
            and not fdi_result.duplicate_fdi and not fdi_result.anatomy_order_violation
            and not fdi_result.partial_fov_suspected):
        # Keep input order for external labels. Never let sorting repair a reversed CT list.
        detections = fdi_result.detections if ct_teeth is None else ct_teeth
        jaw = [d for d in detections if (d.fdi < 30) == (suggested < 30)]
        meta["ct_site"] = suggest_ct_site(suggested, jaw)
        if ct_teeth is not None and meta["ct_site"]["center_lps"] is None:
            suggested = selected = None
            requires_manual = True
            step_status = "needs_manual_selection"
            base_warning = "Nhãn CT hoặc bề rộng khe chưa đủ rõ. Bác sĩ cần chọn thủ công (needs_manual_selection)."

    return PanoStepState(
        arch_curve=arch_curve,
        panoramic=panoramic,
        pano_image=panoramic.image if panoramic is not None else None,
        pano_metadata=meta,
        fdi_result=fdi_result,
        fdi_table_rows=_build_fdi_table_rows(fdi_result.detections),
        third_molar_absent_info=tuple(int(x) for x in fdi_result.third_molar_absent_info),
        missing_site_candidates=tuple(fdi_result.missing_site_candidates),
        status=step_status,
        requires_manual_selection=requires_manual,
        manual_selection_warning_vi=base_warning,
        domain_shift_warning_vi=_build_domain_shift_warning(fdi_result),
        pano_width_warning_vi=PANO_WIDTH_WARNING_VI,
        suggested_target_fdi=suggested,
        selected_target_fdi=selected,
        confirmed_target_fdi=None,
        confirmed_by=None,
        step_confirmed=False,
        can_proceed=False,
        base_manual_selection_warning_vi=base_warning,
        review_status="draft_ai",
        frame="CBCT_LPS",
    )


class PanoStepPresenter:
    """Headless-testable presenter for Step 2 (F02 Panoramic Arch & FDI Numbering)."""

    def __init__(self) -> None:
        self._state: PanoStepState = _empty_state()

    @property
    def state(self) -> PanoStepState:
        return self._state

    def reset(self) -> PanoStepState:
        self._state = _empty_state()
        return self._state

    def preview_from_markups(self, node: Any, volume: Volume, slab_mm: float) -> PanoStepState:
        """Rebuild a display-only draft without any tooth selection or review action."""
        self.reset()
        get_def = getattr(node, "GetNumberOfDefinedControlPoints", None)
        get_tot = getattr(node, "GetNumberOfControlPoints", None)
        if callable(get_def) and callable(get_tot) and get_def() != get_tot():
            raise PanoStepError("Cần đặt xong các điểm trên cung.")
        points = extract_markups_control_points_lps(node)
        state = self.run(points, volume, None, config=_preview_config(volume, points, slab_mm))
        self._state = replace(state, pano_metadata=dict(
            state.pano_metadata, label="ESTIMATED", requires_doctor_confirmation=True,
        ))
        return self._state

    def run(
        self,
        control_points: Any,
        volume: Volume,
        teeth_mask: Any,
        *,
        config: PanoConfig,
        fdi_config: Optional[FdiAssignConfig] = None,
        input_frame: str = "CBCT_LPS",
        arch_jaw: str = "combined",
        teeth_affine: Optional[np.ndarray] = None,
        pano_source: str = "cbct_reconstruction",
        render_cpr: bool = True,
    ) -> PanoStepState:
        """Run F02 via ``ivn.pano`` with a tooth mask or post-processed SegmentationResult."""
        if not isinstance(config, PanoConfig):
            raise PanoStepError(
                f"Thiếu PanoConfig hợp lệ (không dùng ngưỡng mặc định): nhận {type(config).__name__}"
            )
        if not isinstance(volume, Volume):
            raise PanoStepError(
                f"volume phải là ivn.geom.dicom_io.Volume, nhận {type(volume).__name__}"
            )

        control_points_lps = convert_control_points_to_lps(
            control_points, input_frame=input_frame
        )

        arch_curve = fit_arch_curve(
            control_points_lps,
            config=config,
            arch_jaw=arch_jaw,
            volume=volume,
        )
        panoramic = (
            render_panoramic(volume, arch_curve, config=config) if render_cpr else None
        )
        fdi_result = assign_fdi_numbers(
            teeth_mask,
            volume,
            arch_curve,
            config=config,
            fdi_config=fdi_config,
            panoramic=panoramic,
            teeth_affine=teeth_affine,
            pano_source=pano_source,
        )

        self._state = _build_state(
            arch_curve=arch_curve,
            panoramic=panoramic,
            fdi_result=fdi_result,
            comparison=compare_arch_control(volume, control_points_lps)
            if pano_source == "cbct_reconstruction" and len(control_points_lps) >= 3 else None,
        )
        return self._state

    def run_from_markups_node(
        self,
        markups_node: Any,
        volume: Volume,
        teeth_mask: Any,
        *,
        config: PanoConfig,
        fdi_config: Optional[FdiAssignConfig] = None,
        arch_jaw: str = "combined",
        teeth_affine: Optional[np.ndarray] = None,
        pano_source: str = "cbct_reconstruction",
        render_cpr: bool = True,
    ) -> PanoStepState:
        """Read Slicer Markups control points (RAS -> CBCT_LPS) and run Step 2."""
        pts_lps = extract_markups_control_points_lps(markups_node)
        return self.run(
            pts_lps,
            volume,
            teeth_mask,
            config=config,
            fdi_config=fdi_config,
            input_frame="CBCT_LPS",
            arch_jaw=arch_jaw,
            teeth_affine=teeth_affine,
            pano_source=pano_source,
            render_cpr=render_cpr,
        )

    def run_from_detections(
        self,
        detections: Sequence[FdiToothDetection],
        *,
        config: PanoConfig,
        pano_source: str = "radiograph",
        arch: Optional[ArchCurve] = None,
        arch_jaw: str = "combined",
        panoramic: Optional[PanoramicResult] = None,
    ) -> PanoStepState:
        """Validate 2D OPG or external FDI detections strictly via ``ivn.pano``."""
        if not isinstance(config, PanoConfig):
            raise PanoStepError(
                f"Thiếu PanoConfig hợp lệ (không dùng ngưỡng mặc định): nhận {type(config).__name__}"
            )
        fdi_result = validate_pano_fdi_detections(
            detections,
            config=config,
            pano_source=pano_source,
            arch=arch,
            arch_jaw=arch_jaw,
        )
        self._state = _build_state(
            arch_curve=arch,
            panoramic=panoramic,
            fdi_result=fdi_result,
            ct_teeth=detections,
        )
        return self._state

    def select_missing_site(
        self,
        fdi: Any,
        *,
        reviewer: str,
        reviewers_path: Optional[Union[Path, str]] = None,
    ) -> PanoStepState:
        """Record explicit clinician selection/confirmation of the target missing FDI tooth."""
        if self._state.fdi_result is None:
            raise PanoStepError("Chưa có kết quả F02 để chọn vị trí mất răng")
        clinician = _validate_reviewer_id(reviewer, reviewers_path=reviewers_path)
        fdi_int = _validate_fdi_choice(fdi)

        base_warning = self._state.base_manual_selection_warning_vi
        warning_vi = base_warning
        if fdi_int in THIRD_MOLAR_FDI:
            third_note = (
                f"Lưu ý: Bác sĩ đã chọn răng khôn FDI {fdi_int} "
                "(mặc định không gợi ý ghép implant)."
            )
            warning_vi = f"{base_warning} {third_note}".strip() if base_warning else third_note

        self._state = replace(
            self._state,
            selected_target_fdi=fdi_int,
            confirmed_target_fdi=fdi_int,
            confirmed_by=clinician,
            manual_selection_warning_vi=warning_vi,
            step_confirmed=True,
            can_proceed=True,
            review_status="draft_ai",
        )
        return self._state

    def confirm_suggested_site(
        self,
        *,
        reviewer: str,
        reviewers_path: Optional[Union[Path, str]] = None,
    ) -> PanoStepState:
        """Explicitly confirm the unambiguous AI-suggested missing FDI site."""
        if self._state.fdi_result is None:
            raise PanoStepError("Chưa có kết quả F02 để xác nhận vị trí mất răng")
        if self._state.requires_manual_selection or self._state.suggested_target_fdi is None:
            raise PanoStepError(
                "Trạng thái needs_manual_selection — bác sĩ bắt buộc chọn thủ công mã FDI "
                "qua select_missing_site()."
            )
        return self.select_missing_site(
            self._state.suggested_target_fdi,
            reviewer=reviewer,
            reviewers_path=reviewers_path,
        )


class PanoStepWidget:
    """Thin Qt presentation widget for Step 2 (F02 Pano & FDI)."""

    def __init__(
        self,
        presenter: PanoStepPresenter,
        parent: Any = None,
        *,
        reviewer_provider: Optional[Callable[[], str]] = None,
        reviewers_path: Optional[Union[Path, str]] = None,
        display_node: Any = None,
        preview_only: bool = False,
    ) -> None:
        self.presenter = presenter
        self.parent = parent
        self._reviewer_provider = reviewer_provider
        self._reviewers_path = reviewers_path
        self._display_node = display_node
        self._preview_only = preview_only
        self._pending_error_text: str = ""
        self.widget: Any = None
        self._width_warning_label: Any = None
        self._domain_warning_label: Any = None
        self._manual_warning_label: Any = None
        self._summary_label: Any = None
        self._fdi_table: Any = None
        self._fdi_combo: Any = None
        self._confirm_btn: Any = None
        self._status_label: Any = None

        if _HAS_QT:
            self._build_ui()
            self.refresh()

    def _build_ui(self) -> None:
        root = qt.QWidget(self.parent)
        layout = qt.QVBoxLayout(root)
        if self._preview_only:
            layout.setContentsMargins(0, 0, 0, 0)

        self._width_warning_label = qt.QLabel(PANO_WIDTH_WARNING_VI)
        self._width_warning_label.setWordWrap(True)
        self._width_warning_label.setStyleSheet(
            "background-color: #78350f; color: #ffffff; padding: 4px; font-weight: bold;"
        )
        layout.addWidget(self._width_warning_label)

        if self._display_node is not None:
            # The caller owns the binding. Never pick an arbitrary scene volume.
            row = qt.QHBoxLayout()
            self._level = qt.QSpinBox()
            self._level.setRange(*DISPLAY_RANGE)
            self._level.setValue(round(self._display_node.GetLevel()))
            self._window = qt.QSpinBox()
            self._window.setRange(0, DISPLAY_RANGE[1] - DISPLAY_RANGE[0])
            self._window.setValue(round(self._display_node.GetWindow()))
            self._window_button = qt.QPushButton("Áp dụng cửa sổ CBCT")
            self._window_button.clicked.connect(self._apply_window)
            for item in (qt.QLabel("Tâm"), self._level, qt.QLabel("Độ rộng"), self._window):
                row.addWidget(item)
            layout.addLayout(row)
            layout.addWidget(self._window_button)

        if self._preview_only:
            self._status_label = qt.QLabel("")
            self._status_label.setWordWrap(True)
            layout.addWidget(self._status_label)
            self.widget = root
            return

        self._domain_warning_label = qt.QLabel("")
        self._domain_warning_label.setWordWrap(True)
        self._domain_warning_label.setVisible(False)
        layout.addWidget(self._domain_warning_label)

        self._manual_warning_label = qt.QLabel("")
        self._manual_warning_label.setWordWrap(True)
        self._manual_warning_label.setStyleSheet("color: #b91c1c; font-weight: bold;")
        layout.addWidget(self._manual_warning_label)

        self._summary_label = qt.QLabel("")
        self._summary_label.setWordWrap(True)
        layout.addWidget(self._summary_label)

        self._fdi_table = qt.QTableWidget()
        self._fdi_table.setColumnCount(6)
        self._fdi_table.setHorizontalHeaderLabels(
            ["FDI", "Cung phần tư", "s (mm)", "Độ tin cậy", "Cờ", "Trạng thái"]
        )
        self._fdi_table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        layout.addWidget(self._fdi_table)

        select_row = qt.QHBoxLayout()
        select_row.addWidget(qt.QLabel("Vị trí mất răng FDI:"))
        self._fdi_combo = qt.QComboBox()
        self._fdi_combo.addItem("-- Chọn mã FDI --", None)
        for fdi in sorted(VALID_PERMANENT_FDI):
            self._fdi_combo.addItem(f"FDI {fdi}", fdi)
        select_row.addWidget(self._fdi_combo)

        self._confirm_btn = qt.QPushButton("Xác nhận vị trí mất răng")
        self._confirm_btn.clicked.connect(self._on_confirm_clicked)
        select_row.addWidget(self._confirm_btn)
        layout.addLayout(select_row)

        self._status_label = qt.QLabel("")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        self.widget = root

    def dispose(self) -> None:
        """Disconnect PythonQt callbacks before the owning scene is released."""
        if self.widget is None:
            return
        if self._confirm_btn is not None:
            self._confirm_btn.clicked.disconnect(self._on_confirm_clicked)
        if self._display_node is not None:
            self._window_button.clicked.disconnect(self._apply_window)
            self._display_node = None
        self.widget.close()
        self.widget.deleteLater()
        self.widget = None

    def _apply_window(self) -> None:
        from .layers import apply_density_window
        result = apply_density_window(self._display_node, center=self._level.value, width=self._window.value)
        lo, hi = result.bounds
        if lo == hi:
            self._status_label.setText("Hai biên trùng nhau, giữ nguyên hiển thị.")
            return
        self._window.setValue(hi - lo)
        self._status_label.setText(f"Chỉ đổi hiển thị CBCT từ {lo} đến {hi}.")

    def _on_confirm_clicked(self) -> None:
        if not _HAS_QT or self._fdi_combo is None:
            return
        selected = self._fdi_combo.currentData
        reviewer = self._reviewer_provider() if self._reviewer_provider is not None else ""
        try:
            self.presenter.select_missing_site(
                selected,
                reviewer=reviewer,
                reviewers_path=self._reviewers_path,
            )
            self._pending_error_text = ""
        except Exception as exc:  # noqa: BLE001
            self._pending_error_text = f"BLOCKED: {exc}"
        self.refresh()

    def refresh(self) -> None:
        if not _HAS_QT or self.widget is None:
            return
        st = self.presenter.state

        if self._domain_warning_label is not None:
            if st.domain_shift_warning_vi:
                self._domain_warning_label.setText(st.domain_shift_warning_vi)
                self._domain_warning_label.setVisible(True)
            else:
                self._domain_warning_label.setText("")
                self._domain_warning_label.setVisible(False)

        if self._manual_warning_label is not None:
            self._manual_warning_label.setText(st.manual_selection_warning_vi or "")
            self._manual_warning_label.setVisible(bool(st.manual_selection_warning_vi))

        if self._summary_label is not None:
            cands = ", ".join(str(c.fdi) for c in st.missing_site_candidates) or "không có"
            m3 = ", ".join(str(x) for x in st.third_molar_absent_info) or "không có"
            confirmed = str(st.confirmed_target_fdi) if st.confirmed_target_fdi is not None else "chưa xác nhận"
            note = ""
            comparison = st.pano_metadata.get("arch_comparison")
            if comparison:
                distances = []
                for key, label in (("median", "trung vị"), ("mip", "tâm MIP")):
                    mm = comparison[f"{key}_to_manual_mm"]
                    distances.append(f"{label} {mm:.2f} mm" if mm is not None else f"{label} chưa rõ")
                note = "\nESTIMATED · So với mốc tay: " + ", ".join(distances) + ". Chưa xác minh hiệu chuẩn."
            site = st.pano_metadata.get("ct_site")
            if site:
                message = "có gợi ý, cần kiểm tra" if site["center_lps"] else "mơ hồ, không tự đặt"
                note += f"\nESTIMATED · Vị trí CT {message}. Bảng bề rộng chưa xác minh theo hàm."
            self._summary_label.setText(
                f"Ứng viên mất răng: {cands} | Răng khôn vắng (không gợi ý): {m3} | "
                f"Đã xác nhận: {confirmed} | Trạng thái: {st.review_status}{note}"
            )

        if self._fdi_table is not None:
            rows = st.fdi_table_rows
            self._fdi_table.setRowCount(len(rows))
            for r_idx, row in enumerate(rows):
                vals = (
                    str(row.fdi),
                    row.quadrant_label_vi,
                    f"{row.s_mm:.2f}",
                    f"{row.confidence:.2f}",
                    ", ".join(row.flags) if row.flags else "-",
                    row.status_label_vi,
                )
                for c_idx, text in enumerate(vals):
                    self._fdi_table.setItem(r_idx, c_idx, qt.QTableWidgetItem(text))

        if self._fdi_combo is not None:
            target = st.confirmed_target_fdi if st.confirmed_target_fdi is not None else st.selected_target_fdi
            idx = self._fdi_combo.findData(target) if target is not None else 0
            self._fdi_combo.blockSignals(True)
            self._fdi_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self._fdi_combo.blockSignals(False)

        if self._status_label is not None:
            if self._pending_error_text:
                self._status_label.setText(self._pending_error_text)
                self._pending_error_text = ""
            elif st.step_confirmed and st.confirmed_target_fdi is not None:
                self._status_label.setText(
                    f"Đã xác nhận vị trí mất răng FDI {st.confirmed_target_fdi} "
                    "(nháp chờ duyệt bước 2)."
                )
            else:
                self._status_label.setText("")
