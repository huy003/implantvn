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

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

import ivn.decision.model as _decision_model
from ivn.frames import ras_to_lps_points
from ivn.geom.dicom_io import Volume
from ivn.pano import (
    ArchCurve,
    FdiNumberingResult,
    FdiToothDetection,
    MissingSiteCandidate,
    PanoConfig,
    PanoError,
    PanoramicResult,
    assign_fdi_numbers,
    fit_arch_curve,
    render_panoramic,
    validate_pano_fdi_detections,
)

from .workflow_gate import assert_human_clinician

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
    review_status: str = "draft_ai"
    frame: str = "CBCT_LPS"


def _empty_state() -> PanoStepState:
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
        manual_selection_warning_vi="Chưa chạy bước F02 Pano & FDI.",
        domain_shift_warning_vi=None,
        pano_width_warning_vi=PANO_WIDTH_WARNING_VI,
        suggested_target_fdi=None,
        selected_target_fdi=None,
        confirmed_target_fdi=None,
        confirmed_by=None,
        step_confirmed=False,
        can_proceed=False,
        review_status="draft_ai",
        frame="CBCT_LPS",
    )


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

    try:
        arr = np.asarray(control_points)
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
    if not hasattr(markups_node, "GetNumberOfControlPoints"):
        raise PanoStepError("markups_node thiếu phương thức GetNumberOfControlPoints")

    n_pts = int(markups_node.GetNumberOfControlPoints())
    if n_pts < 1:
        raise PanoStepError("markups_node chưa có điểm cung hàm nào")

    has_world = hasattr(markups_node, "GetNthControlPointPositionWorld")
    has_local = hasattr(markups_node, "GetNthControlPointPosition")
    if not (has_world or has_local):
        raise PanoStepError(
            "markups_node thiếu phương thức đọc tọa độ điểm (GetNthControlPointPositionWorld)"
        )

    pts_ras: List[List[float]] = []
    for idx in range(n_pts):
        pos = [0.0, 0.0, 0.0]
        if has_world:
            markups_node.GetNthControlPointPositionWorld(idx, pos)
        else:
            markups_node.GetNthControlPointPosition(idx, pos)
        pts_ras.append([float(pos[0]), float(pos[1]), float(pos[2])])

    return convert_control_points_to_lps(pts_ras, input_frame="SLICER_RAS")


def _validate_reviewer_id(
    reviewer: Any,
    reviewers_path: Optional[Union[Path, str]] = None,
) -> str:
    """Reject AI/agent/empty actors; enforce allowlist if ``reviewers_path`` is provided."""
    if not isinstance(reviewer, str):
        raise PanoStepError(f"reviewer phải là chuỗi hợp lệ, nhận {type(reviewer).__name__}")
    if _decision_model._is_ai(reviewer):
        raise PanoStepError(f"AI/agent không được phép xác nhận vị trí răng mất: {reviewer!r}")
    clinician = assert_human_clinician(reviewer, action="xác nhận vị trí răng mất")
    if reviewers_path is not None:
        try:
            _decision_model._validate_reviewer(clinician, reviewers_path=Path(reviewers_path))
        except Exception as exc:
            raise PanoStepError(f"Người duyệt không hợp lệ: {exc}") from exc
    return clinician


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
) -> PanoStepState:
    _assert_draft_ai_only(arch_curve, panoramic, fdi_result)

    requires_manual = (
        fdi_result.status == "needs_manual_selection"
        or fdi_result.target_site_fdi is None
    )
    step_status = "needs_manual_selection" if requires_manual else "ok"
    suggested = None if requires_manual else int(fdi_result.target_site_fdi)  # type: ignore[arg-type]
    # Never auto-pick when manual selection is required; never auto-confirm in any case.
    selected = None if requires_manual else suggested

    return PanoStepState(
        arch_curve=arch_curve,
        panoramic=panoramic,
        pano_image=panoramic.image if panoramic is not None else None,
        pano_metadata=_build_pano_metadata(arch_curve, panoramic, fdi_result),
        fdi_result=fdi_result,
        fdi_table_rows=_build_fdi_table_rows(fdi_result.detections),
        third_molar_absent_info=tuple(int(x) for x in fdi_result.third_molar_absent_info),
        missing_site_candidates=tuple(fdi_result.missing_site_candidates),
        status=step_status,
        requires_manual_selection=requires_manual,
        manual_selection_warning_vi=_build_manual_selection_warning(fdi_result, requires_manual),
        domain_shift_warning_vi=_build_domain_shift_warning(fdi_result),
        pano_width_warning_vi=PANO_WIDTH_WARNING_VI,
        suggested_target_fdi=suggested,
        selected_target_fdi=selected,
        confirmed_target_fdi=None,
        confirmed_by=None,
        step_confirmed=False,
        can_proceed=False,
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

    def run(
        self,
        control_points: Any,
        volume: Volume,
        teeth_mask: Any,
        *,
        config: PanoConfig,
        input_frame: str = "CBCT_LPS",
        arch_jaw: str = "combined",
        teeth_affine: Optional[np.ndarray] = None,
        pano_source: str = "cbct_reconstruction",
        render_cpr: bool = True,
    ) -> PanoStepState:
        """Run F02 arch fit, curved panoramic CPR, and FDI numbering via ``ivn.pano``."""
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
            panoramic=panoramic,
            teeth_affine=teeth_affine,
            pano_source=pano_source,
        )

        self._state = _build_state(
            arch_curve=arch_curve,
            panoramic=panoramic,
            fdi_result=fdi_result,
        )
        return self._state

    def run_from_markups_node(
        self,
        markups_node: Any,
        volume: Volume,
        teeth_mask: Any,
        *,
        config: PanoConfig,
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

        warning_vi = self._state.manual_selection_warning_vi
        if fdi_int in THIRD_MOLAR_FDI:
            third_note = (
                f"Lưu ý: Bác sĩ đã chọn răng khôn FDI {fdi_int} "
                "(mặc định không gợi ý ghép implant)."
            )
            warning_vi = f"{warning_vi} {third_note}".strip() if warning_vi else third_note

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
    ) -> None:
        self.presenter = presenter
        self.parent = parent
        self._reviewer_provider = reviewer_provider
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

        self._width_warning_label = qt.QLabel(PANO_WIDTH_WARNING_VI)
        self._width_warning_label.setWordWrap(True)
        self._width_warning_label.setStyleSheet(
            "background-color: #78350f; color: #ffffff; padding: 4px; font-weight: bold;"
        )
        layout.addWidget(self._width_warning_label)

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

    def _on_confirm_clicked(self) -> None:
        if not _HAS_QT or self._fdi_combo is None:
            return
        selected = self._fdi_combo.currentData
        reviewer = self._reviewer_provider() if self._reviewer_provider is not None else ""
        try:
            self.presenter.select_missing_site(selected, reviewer=reviewer)
            if self._status_label is not None:
                self._status_label.setText(
                    f"Đã xác nhận vị trí mất răng FDI {selected} (nháp chờ duyệt bước 2)."
                )
        except Exception as exc:  # noqa: BLE001
            if self._status_label is not None:
                self._status_label.setText(f"BLOCKED: {exc}")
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
            self._summary_label.setText(
                f"Ứng viên mất răng: {cands} | Răng khôn vắng (không gợi ý): {m3} | "
                f"Đã xác nhận: {confirmed} | Trạng thái: {st.review_status}"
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
