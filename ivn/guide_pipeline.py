"""Research guide CAD and export in CBCT_LPS millimetres."""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from ivn import guide as guide_geometry, insertion, ios_close, ios_crop as ios_crop_mod, mesh_io
from ivn.catalog import CatalogError, CatalogReview
from ivn.decision.model import ImplantPlan
from ivn.frames import FrameError, assert_rigid
from ivn.guide import (
    DrillKitSpec, GuideError, LipHeight, SleevePlacement, SleeveSpec, check_catalog_guide, place_sleeve, resolve_sleeve,
)
from ivn.guide_body import (
    DecimateSpec, FootprintSpec, GuideBodyError, GuideBodyResult, HuggingContext, SleeveSeatSpec, WindowSpec,
    _axis_probe_points, _mesh_sha256, _validate_polygon, _winding_numbers, bore_diameter_mm, clear_sdf_cache,
    default_opening_radius, min_rho_clipped, seat_spec_bsr,
)
from ivn.guide_window import (
    REVIEW_STATUS_DRAFT,
    STATUS_LABELS,
    GingivalCurve,
    GuideWindowResult,
    ToothLandmarks,
    _verify_window_opening,
    auto_window_specs,
    build_guide_with_windows,
    load_guide_preset,
    suggest_guide_curve,
)
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_offset import (
    _bisect_big_triangles,
    closest_point_on_triangles,
    min_unsigned_distance_to_mesh,
    validate_closed_mesh,
)
from ivn.mesh_qc import MeshError


PREVIEW_SPACING_MM = 0.38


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
    thin_opening: bool = False        # A11-20: mở hình thái bán kính thickness/2 - nửa cận lưới trước khi iso (K28); bật cho ca thật
    insertion_backend: str = "auto"   # A11-18/S3-PERF-17: "auto" (ưu tiên native_bvh nếu có, rồi VTK C++, rồi numpy) | "native_bvh" | "vtk" | "numpy"; ghi vào metadata.insertion.backend


@dataclass(frozen=True)
class SleeveInput:
    """Sleeve geometry and implant pose, with an optional stepped pocket."""

    plan: ImplantPlan
    sleeve: SleeveSpec
    seat: Optional[SleeveSeatSpec] = None
    lip_height: Optional[LipHeight] = None
    source: str = "explicit"

    @classmethod
    def from_records(cls, plan: ImplantPlan, *, saved: Optional[SleeveSpec], catalog: Optional[SleeveSpec],
                     per_implant: bool, wall_mm: float, lip_height: Optional[LipHeight] = None) -> SleeveInput:
        sleeve, source = resolve_sleeve(saved=saved, catalog=catalog, per_implant=per_implant, wall_mm=wall_mm)
        return cls(plan, sleeve, lip_height=lip_height, source=source)


@dataclass(frozen=True)
class InsertionSearch:
    center_direction_lps: Sequence[float]
    max_tilt_deg: float
    n_rings: int
    n_azimuth: int


@dataclass(frozen=True)
class AutoWindows:
    """Cấu hình tự sinh cửa sổ kiểm tra trong ``run_guide_pipeline``.

    Đường chuẩn BSR (``BSP!0x140b532d0`` + ``0x140b51fb0`` + ``0x140b53a30``): truyền ``implant_fdi`` (kích hoạt
    đặt hộp theo ``ToothLandmarks.frame_lps``, không phát ``DeprecationWarning``). ``start_index`` chỉ giữ cho
    caller cũ chưa nối FDI implant.
    """

    teeth: Sequence[ToothLandmarks]
    start_index: Optional[int] = None
    implant_fdi: Optional[Sequence[int]] = None


@dataclass(frozen=True)
class PreparedGuide:
    """Checked geometry and provenance in memory. No STL or sidecar has been written."""

    guide: GuideWindowResult
    metadata: dict[str, Any]
    recheck: Optional[Callable[[], dict]] = field(default=None, repr=False, compare=False)
    _verify_submitted: Optional[Callable[[GuideWindowResult, Optional[dict[str, Any]]], None]] = field(
        default=None, repr=False, compare=False
    )


def _kit_max_drill_diameter_mm(kit: Optional[DrillKitSpec]) -> float:
    """Return the largest drill diameter declared on *kit* (0.0 if kit has no drill list)."""
    if kit is None:
        return 0.0
    drills = getattr(kit, "drills", None)
    if not drills:
        return 0.0
    max_d = 0.0
    for idx, drill in enumerate(drills):
        d_raw = getattr(drill, "diameter_mm", None)
        if isinstance(d_raw, (bool, np.bool_)) or not isinstance(d_raw, (int, float, np.integer, np.floating)):
            raise GuidePipelineError(f"kit.drills[{idx}].diameter_mm không hợp lệ")
        d_val = float(d_raw)
        if not math.isfinite(d_val) or d_val <= 0.0:
            raise GuidePipelineError(f"kit.drills[{idx}].diameter_mm phải hữu hạn dương")
        if d_val > max_d:
            max_d = d_val
    return max_d


def _validate_seats_and_kit_bore(
    inputs: Sequence[SleeveInput],
    kit: Optional[DrillKitSpec],
    bore_gap_mm: float,
) -> float:
    """Finding #4: bind seat channel to reviewed sleeve and kit drill envelope BEFORE CSG."""
    max_drill_d = _kit_max_drill_diameter_mm(kit)
    gap = float(bore_gap_mm)
    for idx, entry in enumerate(inputs):
        sleeve_inner = float(entry.sleeve.inner_diameter_mm)
        if entry.seat is not None:
            ch_d = float(entry.seat.channel_diameter_mm)
            if ch_d < sleeve_inner - 1e-12:
                raise GuidePipelineError(
                    f"Sleeve[{idx}]: đường kính kênh seat {ch_d:.4g} mm < "
                    f"đường kính trong sleeve {sleeve_inner:.4g} mm (không khớp sleeve đã duyệt)"
                )
            eff_channel_d = ch_d
        else:
            eff_channel_d = float(bore_diameter_mm(sleeve_inner, gap))
        if max_drill_d > 0.0:
            if sleeve_inner <= max_drill_d:
                raise GuidePipelineError(
                    f"Sleeve[{idx}]: đường kính trong sleeve {sleeve_inner:.4g} mm <= "
                    f"mũi khoan lớn nhất của kit {max_drill_d:.4g} mm"
                )
            req_channel_d = max(sleeve_inner, max_drill_d + gap)
            if eff_channel_d < req_channel_d - 1e-12:
                raise GuidePipelineError(
                    f"Sleeve[{idx}]: đường kính kênh {eff_channel_d:.4g} mm < "
                    f"yêu cầu của kit/sleeve {req_channel_d:.4g} mm (mũi khoan tối đa {max_drill_d:.4g} mm)"
                )
    return max_drill_d


_HEX_CHARS = frozenset("0123456789abcdef")
_ALLOWED_RECHECK_KEYS = frozenset({"jaw_orientation", "sleeve_model"})
_FORBIDDEN_APPROVAL_KEY_TOKENS = (
    "approv",
    "sign_off",
    "signed_off",
    "signoff",
    "clinical_ready",
    "clinically_ready",
    "clinical_clearance",
    "clinical_use",
    "for_clinical",
    "clinical_release",
    "clinical_certified",
    "surgical_ready",
    "surgery_ready",
    "ready_for_surgery",
    "ready_for_clinical",
    "surgical_clearance",
    "surgical_release",
    "print_ready",
    "doctor_confirmed",
    "clinician_confirmed",
)


def _is_hex_sha256(val: Any) -> bool:
    return type(val) is str and len(val) == 64 and all(ch in _HEX_CHARS for ch in val)


def _normalize_governance_key(key: str) -> str:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key.strip())
    return re.sub(r"[^a-z0-9]+", "_", spaced.lower()).strip("_")


def _reject_forbidden_approval_claims(obj: Any) -> None:
    """Recursively reject approval/sign-off/clinical-ready keys across nested dicts/lists/tuples (P2-1)."""
    if type(obj) is dict:
        for k, v in obj.items():
            if type(k) is not str:
                raise GuidePipelineError("Metadata bản nháp chứa khóa không phải chuỗi thuần")
            kn = _normalize_governance_key(k)
            if kn == "approval_implied":
                if v is not False:
                    raise GuidePipelineError("Metadata bản nháp thiếu hoặc bị sửa đổi: approval_implied phải là False")
            elif kn == "requires_doctor_confirmation":
                if v is not True:
                    raise GuidePipelineError(
                        "Metadata bản nháp thiếu hoặc bị sửa đổi: requires_doctor_confirmation phải là True"
                    )
            elif kn == "review_status":
                if type(v) is not str or v != REVIEW_STATUS_DRAFT:
                    raise GuidePipelineError("Metadata bản nháp thiếu hoặc bị sửa đổi: review_status phải là draft")
            elif any(tok in kn for tok in _FORBIDDEN_APPROVAL_KEY_TOKENS):
                raise GuidePipelineError(f"Metadata bản nháp chứa tuyên bố phê duyệt không hợp lệ: {k}")
            _reject_forbidden_approval_claims(v)
    elif type(obj) in (list, tuple):
        for item in obj:
            _reject_forbidden_approval_claims(item)


def _canonical_json_value(obj: Any) -> Any:
    if obj is None or type(obj) is bool:
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if type(obj) is int:
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if type(obj) is float or isinstance(obj, np.floating):
        fv = float(obj)
        if not math.isfinite(fv):
            raise GuidePipelineError("Metadata/checks chứa số không hữu hạn (NaN/Inf)")
        return 0.0 if fv == 0.0 else fv
    if type(obj) is str:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _canonical_json_value(obj.tolist())
    if type(obj) is dict:
        out: Dict[str, Any] = {}
        for k in sorted(obj.keys()):
            if type(k) is not str:
                raise GuidePipelineError("Metadata/checks phải dùng khóa chuỗi thuần")
            out[k] = _canonical_json_value(obj[k])
        return out
    if type(obj) in (list, tuple):
        return [_canonical_json_value(x) for x in obj]
    raise GuidePipelineError(f"Kiểu dữ liệu không hợp lệ trong metadata/checks: {type(obj).__name__}")


def _canonical_json_sha256(obj: Any) -> str:
    canon = _canonical_json_value(obj)
    blob = json.dumps(canon, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _guide_governance_snapshot(guide: GuideWindowResult) -> Dict[str, Any]:
    return {
        "checks": guide.body.checks,
        "params": guide.body.params,
        "body_label": guide.body.label,
        "grid_shape": list(guide.body.grid_shape),
        "n_vertices_iso": guide.body.n_vertices_iso,
        "n_faces_iso": guide.body.n_faces_iso,
        "review_status": guide.review_status,
        "requires_doctor_confirmation": guide.requires_doctor_confirmation,
        "labels": list(guide.labels),
        "provenance": guide.provenance,
    }


def _validate_guide_object_governance(guide: Any) -> GuideWindowResult:
    if type(guide) is not GuideWindowResult or type(guide.body) is not GuideBodyResult:
        raise GuidePipelineError("Kết quả máng không phải GuideWindowResult/GuideBodyResult hợp lệ")
    body = guide.body
    if type(body.checks) is not dict or type(body.params) is not dict:
        raise GuidePipelineError("body.checks hoặc body.params phải là dict thuần hợp lệ trước khi xuất")
    if type(body.label) is not str or body.label != mesh_io.STL_RESEARCH_LABEL:
        raise GuidePipelineError("Nhãn GuideBodyResult.label không hợp lệ: phải khớp STL_RESEARCH_LABEL")
    if type(guide.review_status) is not str or guide.review_status != REVIEW_STATUS_DRAFT:
        raise GuidePipelineError("GuideWindowResult.review_status bị sửa đổi: phải là draft")
    if guide.requires_doctor_confirmation is not True:
        raise GuidePipelineError("GuideWindowResult.requires_doctor_confirmation bị sửa đổi: phải là True")
    if (
        type(guide.labels) is not tuple
        or guide.labels != STATUS_LABELS
        or any(type(lbl) is not str for lbl in guide.labels)
    ):
        raise GuidePipelineError("GuideWindowResult.labels bị sửa đổi: phải giữ nguyên STATUS_LABELS")
    if type(guide.provenance) is not dict:
        raise GuidePipelineError("GuideWindowResult.provenance phải là dict thuần hợp lệ")
    _canonical_json_value(guide.provenance)
    _reject_forbidden_approval_claims(guide.provenance)
    _canonical_json_value(body.checks)
    _reject_forbidden_approval_claims(body.checks)
    _canonical_json_value(body.params)
    _reject_forbidden_approval_claims(body.params)
    return guide


def _validate_draft_governance_metadata(metadata: Any, guide: Any) -> str:
    """Enforce unconditional GuideWindowResult/GuideBodyResult types & governance fields,
    read-only mesh SHA, mandatory draft/research metadata keys, and recursive absence of forged
    approval claims (P1-1 / P2-1 / P3-2).
    """
    if type(metadata) is not dict:
        raise GuidePipelineError("Metadata bản nháp phải là dict thuần hợp lệ")
    _validate_guide_object_governance(guide)
    body = guide.body
    if body.vertices.flags.writeable or body.faces.flags.writeable:
        raise GuidePipelineError("Mảng lưới máng phải ở chế độ chỉ đọc trước khi xuất")
    if not np.all(np.isfinite(body.vertices)):
        raise GuidePipelineError("Đỉnh lưới máng chứa giá trị không hữu hạn")

    body_sha = body.checks.get("mesh_sha256")
    if not _is_hex_sha256(body_sha):
        raise GuidePipelineError("Thiếu hoặc sai định dạng body.checks['mesh_sha256'] trước khi xuất")
    actual_sha = _mesh_sha256(body.vertices, body.faces)
    if not hmac.compare_digest(body_sha, actual_sha):
        raise GuidePipelineError("Lưới máng đã bị thay đổi/dịch chuyển sau bước kiểm tra hình học (sai mesh_sha256)")

    # Mandatory governance fields MUST be present with exact draft/research values (never skipped if popped!).
    if type(metadata.get("label")) is not str or metadata["label"] != mesh_io.STL_RESEARCH_LABEL:
        raise GuidePipelineError("Metadata bản nháp thiếu hoặc bị sửa đổi: label phải khớp STL_RESEARCH_LABEL")
    if "approval_implied" not in metadata or metadata["approval_implied"] is not False:
        raise GuidePipelineError("Metadata bản nháp thiếu hoặc bị sửa đổi: approval_implied phải là False")
    if (
        "review_status" not in metadata
        or type(metadata["review_status"]) is not str
        or metadata["review_status"] != REVIEW_STATUS_DRAFT
    ):
        raise GuidePipelineError("Metadata bản nháp thiếu hoặc bị sửa đổi: review_status phải là draft")
    if "requires_doctor_confirmation" not in metadata or metadata["requires_doctor_confirmation"] is not True:
        raise GuidePipelineError("Metadata bản nháp thiếu hoặc bị sửa đổi: requires_doctor_confirmation phải là True")
    if (
        "status" not in metadata
        or type(metadata["status"]) is not str
        or metadata["status"] not in ("ESTIMATED", "UNKNOWN")
    ):
        raise GuidePipelineError("Metadata bản nháp thiếu hoặc bị sửa đổi: status phải là ESTIMATED hoặc UNKNOWN")
    if "preview_only" in metadata and type(metadata["preview_only"]) is not bool:
        raise GuidePipelineError("Metadata bản nháp có cờ preview_only không phải bool")

    meta_sha = metadata.get("mesh_sha256")
    if not _is_hex_sha256(meta_sha) or not hmac.compare_digest(meta_sha, actual_sha):
        raise GuidePipelineError("Metadata bản nháp thiếu hoặc sai mesh_sha256 (lưới máng đã bị thay đổi)")
    if not _is_hex_sha256(metadata.get("prepared_digest")):
        raise GuidePipelineError("Metadata bản nháp thiếu hoặc sai prepared_digest")
    if type(metadata.get("timings_s")) is not dict:
        raise GuidePipelineError("Metadata bản nháp thiếu timings_s hợp lệ")

    _canonical_json_value(metadata)
    _reject_forbidden_approval_claims(metadata)
    return actual_sha


def _prepared_guide_digest(
    guide: GuideWindowResult,
    placements: Sequence[SleevePlacement],
    seats: Sequence[Optional[SleeveSeatSpec]],
    windows: Sequence[WindowSpec],
) -> str:
    """Finding #9 + P2-1: bind submitted mesh bytes, governance fields, sleeve poses, seats and windows into one SHA-256 digest."""
    _validate_guide_object_governance(guide)
    h = hashlib.sha256()
    h.update(_mesh_sha256(guide.body.vertices, guide.body.faces).encode("ascii"))
    payload = {
        "placements": [asdict(p) for p in placements],
        "seats": [None if st is None else asdict(st) for st in seats],
        "windows": [{"m": w.matrix_lps.tolist(), "s": list(w.size_mm)} for w in windows],
        "guide_seats": [None if st is None else asdict(st) for st in guide.seats],
        "guide_windows": [{"m": w.matrix_lps.tolist(), "s": list(w.size_mm)} for w in guide.windows],
        "body_label": guide.body.label,
        "review_status": guide.review_status,
        "requires_doctor_confirmation": guide.requires_doctor_confirmation,
        "labels": list(guide.labels),
        "provenance": _canonical_json_value(guide.provenance),
    }
    h.update(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class GuidePipelineResult:
    guide: GuideWindowResult
    stl_path: Path
    metadata_path: Path
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SleeveModelCheck:
    """Bounds on the gap to the solid outer envelope, including the lip (mm)."""

    status: str
    min_signed_mm: Optional[float]
    lower_bound_mm: Optional[float]
    reason: str


@dataclass(frozen=True)
class JawOrientationCheck:
    """R31-03 evidence in CBCT_LPS. No label or pose is edited by this check."""

    jaw: Optional[str]
    status: str
    implant_fraction: Optional[float]
    score: Optional[float]
    source: str
    occlusal_up_lps: Optional[Tuple[float, ...]]
    warning: str


def _jaw_model_fraction(vertices: Any, faces: Any) -> float:
    """1409eb110/1409d03e0. Area of normals with non-positive LPS Z, without synthetic caps."""
    v, f = np.asarray(vertices, dtype=float), np.asarray(faces)
    if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all() or
            f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu" or
            not len(f) or f.min() < 0 or f.max() >= len(v)):
        raise GuideError("Mô hình hàm không hợp lệ")
    a, b, c = v[f].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    area2 = np.linalg.norm(normals, axis=1)
    total = float(area2.sum())
    if not math.isfinite(total) or total <= 0:
        raise GuideError("Mô hình hàm thiếu diện tích")
    return float(area2[normals[:, 2] <= 0].sum()) / total


def check_jaw_orientation(jaw: Optional[str], implant_axes_lps: Any, *,
                          teeth_points_lps: Any = None, model_jaw: Optional[str] = None,
                          model_vertices_lps: Any = None, model_faces: Any = None,
                          teeth_faces: Any = None,
                          reference_up_lps: Optional[Sequence[float]] = None,
                          reference_is_measured: bool = False,
                          strict_per_implant: bool = False) -> JawOrientationCheck:
    """Compare the declared arch, occlusal axis and platform-to-apex axes (or rigid local +Z poses).

    EXE 140275540/140269860: strict z > 0.1, and the model breaks ties on
    the *closed* [0.3, 0.7] interval. These are observed orientation heuristics,
    never clinical limits or permission to reverse the declared jaw.
    With ``strict_per_implant=True``, every implant axis must individually agree
    with the declared jaw apical direction (``z > 0.1`` upper / ``z < -0.1`` lower,
    or projected along ``-reference_up_lps`` when supplied).
    """
    try:
        if not isinstance(reference_is_measured, (bool, np.bool_)):
            raise GuideError("reference_is_measured phải là bool")
        if bool(reference_is_measured) and reference_up_lps is None:
            raise GuideError("reference_is_measured=True cần truyền reference_up_lps")
        label = insertion._norm_jaw(jaw)
        if label is None:
            raise GuideError("Thiếu nhãn hàm trên/dưới")
        axes = np.asarray([] if implant_axes_lps is None else implant_axes_lps, dtype=float)
        if not axes.size:
            axes = np.empty((0, 3))
        if axes.shape == (3,):
            axes = axes[None]
        if axes.shape == (4, 4):
            axes = axes[None]
        if axes.ndim == 3 and axes.shape[1:] == (4, 4):
            for transform in axes:
                assert_rigid(transform, name="implant_to_cbct_lps")
            axes = axes[:, :3, 2]  # translation cancels when transforming a direction
        if axes.ndim != 2 or axes.shape[1] != 3 or not np.isfinite(axes).all():
            raise GuideError("Trục implant không hợp lệ")
        lengths = np.array([math.hypot(*axis) for axis in axes])
        if not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise GuideError("Trục implant suy biến")
        axes = axes / lengths[:, None]
        fraction = float(np.mean(axes[:, 2] > 0.1)) if len(axes) else None
        score, source = fraction, "implant"
        model_label = insertion._norm_jaw(model_jaw)
        if fraction is None or 0.3 <= fraction <= 0.7:
            if model_label is not None:
                score, source = float(model_label == "upper"), "model_label"
            elif model_vertices_lps is not None or model_faces is not None:
                score, source = _jaw_model_fraction(model_vertices_lps, model_faces), "model_area"
        if score is None:
            raise GuideError("Thiếu hướng implant và mô hình hàm")
        up = None
        conflict = ((label == "upper" and score < 0.3) or (label == "lower" and score > 0.7)
                    or (model_label is not None and model_label != label))
        if strict_per_implant and len(axes):
            if reference_up_lps is not None:
                ref_u = _unit_vec3(reference_up_lps, "reference_up_lps")
                if not np.all(axes @ (-ref_u) > 0.1):
                    conflict = True
            elif label == "upper":
                if not np.all(axes[:, 2] > 0.1):
                    conflict = True
            else:
                if not np.all(axes[:, 2] < -0.1):
                    conflict = True
        if teeth_points_lps is not None:
            normal = occlusal_axis(
                teeth_points_lps, label, faces=teeth_faces, reference_up_lps=reference_up_lps,
                reference_is_measured=bool(reference_is_measured),
            )
            up = tuple(float(x) for x in normal)
            # Occlusal up points away from every apex. A majority vote cannot
            # clear a single reversed, perpendicular, or >45 deg off-axis implant.
            if not np.all(axes @ normal <= -_IMPLANT_OCCLUSAL_MAX_CONE_COS):
                conflict = True
        warning = ""
        if conflict:
            warning = (f"Hướng implant hoặc mô hình không khớp hàm {label} (điểm {score:.4g}). "
                       "Bác sĩ cần xác nhận lại hàm và hướng trục implant trước khi xuất.")
        return JawOrientationCheck(label, "WARNING" if conflict else "CONSISTENT", fraction, score,
                                   source, up, warning)
    except (GuideError, ValueError, TypeError, FrameError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return JawOrientationCheck(jaw, "UNKNOWN", None, None, "unknown", None,
                                   f"UNKNOWN — {exc}. Bác sĩ cần xác nhận lại hàm và hướng implant.")


def _require_orientation(check: JawOrientationCheck) -> None:
    if check.warning:
        raise GuidePipelineError(check.warning)


def _slab_gap(placement: SleevePlacement, v: np.ndarray, f: np.ndarray, upper: float, eps: float) -> float:
    """Resolve ambiguous sampling bounds with the continuous K18 triangle/slab test.

    Expanding the radius and both ends by d contains the Euclidean d-offset.
    Conversely a point in the contracted cylinder is at least d inside.
    Bisect only when a single expanded slab cannot certify a positive gap.
    """
    o = np.asarray(placement.bottom_center_lps)
    up = -np.asarray(placement.axis_lps)
    s = placement.sleeve
    pieces = [(0., s.height_mm, s.outer_diameter_mm / 2)]
    if s.lip:
        pieces.append((s.height_mm, s.total_height_mm, s.lip.diameter_mm / 2))

    def separated(d: float) -> bool:
        for start, end, radius in pieces:
            if start - d > end + d or radius + d < 0:
                continue
            rho = min_rho_clipped(v, f, o, up, start - d, end + d)
            if math.isnan(rho) or rho < 0:
                raise GuideError("Không đo được khoảng cách đến trục sleeve")
            if rho <= radius + d:
                return False
        return True

    if separated(eps):
        d = max(upper, eps)
        while d > eps:
            if separated(d):
                return d
            d /= 2
        return eps
    if separated(-eps):
        return 0.
    lo, hi = -s.total_height_mm, -eps
    while hi - lo > eps:
        mid = (hi + lo) / 2
        if separated(mid):
            lo = mid
        else:
            hi = mid
    return hi


def check_sleeve_model(placement: SleevePlacement, vertices: Any, faces: Any, *,
                       original_scan: Optional[Tuple[Any, Any]] = None) -> SleeveModelCheck:
    """R16. Check the closed solid and any original surface excluded by a crop."""
    try:
        v, f, _ = validate_closed_mesh(vertices, faces)
        result = _solid_gap(placement, v, f)
        if result.status != "CLEAR":
            return result
        if original_scan is not None:
            raw_v, raw_f = ios_close._check_input(*original_scan)
            try:
                validate_closed_mesh(raw_v, raw_f)
            except MeshError:
                # Open IOS can veto, never replace the validated closed solid.
                raw = _surface_gap(placement, raw_v, raw_f)
            else:
                raw = _solid_gap(placement, raw_v, raw_f)
            if raw.status != "CLEAR":
                return raw
            result = replace(result, min_signed_mm=min(result.min_signed_mm, raw.min_signed_mm),
                             lower_bound_mm=min(result.lower_bound_mm, raw.lower_bound_mm))
        return result
    except Exception as exc:  # A failed/cancelled geometry backend must never preserve a previous measurement.
        return SleeveModelCheck("UNKNOWN", None, None, str(exc))


def _solid_gap(placement: SleevePlacement, v: np.ndarray, f: np.ndarray) -> SleeveModelCheck:
    result = _surface_gap(placement, v, f)
    if result.status != "CLEAR":
        return result
    # A closed model can contain the whole sleeve without crossing its surface.
    o = np.asarray(placement.bottom_center_lps)
    center = ((o + np.asarray(placement.top_center_lps)) / 2)[None]
    winding = float(_winding_numbers(center, v, f)[0])
    if not math.isfinite(winding):
        raise GuideError("Không xác định được phía trong mô hình")
    if abs(winding) > 0.5:
        depth = min_unsigned_distance_to_mesh(v, f, center)
        if not math.isfinite(depth) or depth <= 0:
            raise GuideError("Không đo được độ sâu tâm ống")
        return SleeveModelCheck("COLLISION", -depth, None, "Tâm ống dẫn nằm trong mô hình")
    return result


def _surface_gap(placement: SleevePlacement, v: np.ndarray, f: np.ndarray) -> SleeveModelCheck:
    sample = guide_geometry.sleeve_clearance_to_mesh(placement, v, faces=f)
    upper, lower = sample.min_signed_mm, sample.lower_bound_mm
    if lower is None or not math.isfinite(upper) or not math.isfinite(lower) or lower > upper:
        raise GuideError("Thiếu cận khoảng hở hữu hạn")
    # Keep K18's relative clipping uncertainty on the blocked side of zero.
    o = np.asarray(placement.bottom_center_lps)
    scale = max(1., float(np.max(np.linalg.norm(v - o, axis=1))), placement.sleeve.total_height_mm)
    eps = 1e-12 * scale + 32 * np.spacing(max(1., float(np.abs(v).max())))
    if not math.isfinite(eps):
        raise GuideError("Tọa độ vượt miền đo")
    if upper >= -eps and lower <= eps:
        gap = _slab_gap(placement, v, f, upper, eps)
        if gap < -eps:
            upper = min(upper, gap)
        elif gap > eps:
            lower = max(lower, min(gap, upper))
        elif gap <= 0:
            # An edge can touch the rim between samples. The expanded slab
            # intersects but no depth larger than clipping uncertainty was found.
            return SleeveModelCheck("CONTACT", 0., min(lower, 0.), "Ống dẫn chạm mô hình")
    if upper < -eps:
        return SleeveModelCheck("COLLISION", upper, lower, "Ống dẫn xuyên mô hình")
    if lower > eps:
        return SleeveModelCheck("CLEAR", upper, lower, "Có khoảng hở hình học")
    if abs(upper) <= eps:
        return SleeveModelCheck("CONTACT", 0., min(lower, 0.), "Ống dẫn chạm mô hình")
    raise GuideError("Không chứng minh được cận dưới khoảng hở dương")


_MAX_CURVE_COORD_MM = 1e150  # AUDIT-V271 P2-2: guard squared norms / means against float64 overflow


def _strict_points_3d(points: Any, *, min_points: int, name: str) -> np.ndarray:
    """Chuyển và kiểm nghiêm ngặt mảng điểm 3D ``(K >= min_points, 3)`` hữu hạn (từ chối ``bool``/``object``/``NaN``/``Inf``/``>1e150``)."""
    if points is None or isinstance(points, (bool, np.bool_, str, bytes, dict)):
        raise GuidePipelineError(f"{name} cần mảng số (N>={min_points}, 3) hữu hạn")
    if not isinstance(points, np.ndarray):
        try:
            obj = np.asarray(points, dtype=object)
        except (TypeError, ValueError) as exc:
            raise GuidePipelineError(f"{name} cần mảng số (N>={min_points}, 3) hữu hạn") from exc
        if any(isinstance(x, (bool, np.bool_)) for x in obj.flat):
            raise GuidePipelineError(f"{name} không chấp nhận phần tử bool")
    try:
        arr = np.asarray(points)
    except (TypeError, ValueError) as exc:
        raise GuidePipelineError(f"{name} cần mảng số (N>={min_points}, 3) hữu hạn") from exc
    if arr.dtype == object or arr.dtype.kind not in "fiu":
        raise GuidePipelineError(f"{name} cần tọa độ số thực/nguyên")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        pts = np.ascontiguousarray(arr, dtype=np.float64)
        if (
            pts.ndim != 2
            or pts.shape[1] != 3
            or len(pts) < min_points
            or not np.all(np.isfinite(pts))
            or float(np.max(np.abs(pts))) > _MAX_CURVE_COORD_MM
        ):
            raise GuidePipelineError(f"{name} cần ít nhất {min_points} điểm LPS 3D hữu hạn")
    return pts


def project_curve_to_mesh(
    points_lps: Any,
    vertices_lps: Any,
    faces: Any,
    *,
    max_distance_mm: Optional[float] = None,
    return_distances: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """Chiếu bám tập điểm đường cong ``points_lps`` lên bề mặt lưới tam giác IOS bằng khoảng cách điểm–tam giác chính xác.

    - Dùng cây ``cKDTree`` trên tâm tam giác (sau chia đôi tam giác lớn bảo toàn nguyên bề mặt) + cận an toàn hình học
      chính xác ``dist(p, T) >= ||p - c_T|| - R_T`` và ``closest_point_on_triangles`` trên toàn mặt + 3 cạnh đóng.
    - Khử tịnh tiến 2 lượt quanh tâm truy vấn trước khi tính khoảng cách để bất biến ``SE(3)`` tới độ chính xác máy
      kể cả ở ``||t|| >= 1000 mm``, và phá hòa tất định theo chỉ số tam giác.
    - Fail-closed (``GuidePipelineError``) cho đầu vào rỗng, ``bool``, ``NaN``/``Inf``, lưới suy biến diện tích 0, hoặc
      khi khoảng cách chiếu vượt ``max_distance_mm`` (nếu đặt).
    """
    if type(return_distances) is not bool:
        raise GuidePipelineError("return_distances phải là bool")
    pts = _strict_points_3d(points_lps, min_points=1, name="Đường cong cần chiếu")
    verts = _strict_points_3d(vertices_lps, min_points=3, name="Đỉnh lưới IOS")
    if faces is None or isinstance(faces, (bool, np.bool_, str, bytes, dict)):
        raise GuidePipelineError("Mặt lưới IOS phải là mảng nguyên (M>=1, 3)")
    if not isinstance(faces, np.ndarray):
        try:
            f_obj = np.asarray(faces, dtype=object)
        except (TypeError, ValueError) as exc:
            raise GuidePipelineError("Mặt lưới IOS phải là mảng nguyên (M>=1, 3)") from exc
        if any(isinstance(x, (bool, np.bool_)) for x in f_obj.flat):
            raise GuidePipelineError("Mặt lưới IOS không chấp nhận phần tử bool")
    f_arr = np.asarray(faces)
    if f_arr.dtype == object or f_arr.dtype.kind not in "iu" or f_arr.ndim != 2 or f_arr.shape[1] != 3 or len(f_arr) < 1:
        raise GuidePipelineError("Mặt lưới IOS phải là mảng nguyên (M>=1, 3)")
    tris = np.ascontiguousarray(f_arr, dtype=np.int64)
    if int(tris.min()) < 0 or int(tris.max()) >= len(verts):
        raise GuidePipelineError("Chỉ số mặt lưới IOS vượt phạm vi đỉnh")
    max_d: Optional[float] = None
    if max_distance_mm is not None:
        max_d = _finite_scalar(max_distance_mm, "max_distance_mm", allow_zero=True)
        if max_d > _MAX_CURVE_COORD_MM:
            raise GuidePipelineError("max_distance_mm vượt ngưỡng an toàn số học")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mu1 = pts.mean(axis=0)
        mu = mu1 + (pts - mu1).mean(axis=0)
        pts_c = pts - mu
        verts_c = verts - mu

        a0, b0, c0 = verts_c[tris[:, 0]], verts_c[tris[:, 1]], verts_c[tris[:, 2]]
        area2 = np.linalg.norm(np.cross(b0 - a0, c0 - a0), axis=1)
        if not np.all(np.isfinite(area2)) or float(area2.sum()) <= 0.0:
            raise GuidePipelineError("Lưới IOS suy biến (tổng diện tích tam giác bằng 0)")

        a, b, c = _bisect_big_triangles(a0, b0, c0)
        cent = (a + b + c) / 3.0
        rad = np.max(np.stack([np.linalg.norm(x - cent, axis=1) for x in (a, b, c)]), axis=0)
        if not np.all(np.isfinite(cent)) or not np.all(np.isfinite(rad)):
            raise GuidePipelineError("Tọa độ tam giác lưới IOS vượt miền an toàn số học")
        tree = cKDTree(cent)
        nt = len(a)
        k = min(8, nt)
        rmax = float(rad.max())

        proj_c = np.empty_like(pts_c)
        out_d2 = np.empty(len(pts_c), dtype=np.float64)
        step = 20000
        for s0 in range(0, len(pts_c), step):
            p = pts_c[s0:s0 + step]
            m = len(p)
            _, nn = tree.query(p, k=k)
            nn = np.asarray(nn, dtype=np.int64).reshape(m, k)
            best_d2 = np.full(m, np.inf, dtype=np.float64)
            best_q = np.empty_like(p)
            for j in range(k):
                t_idx = nn[:, j]
                cand_q = closest_point_on_triangles(p, a[t_idx], b[t_idx], c[t_idx])
                diff = p - cand_q
                d2 = np.einsum("ij,ij->i", diff, diff)
                better = d2 < best_d2
                if np.any(better):
                    best_q[better] = cand_q[better]
                    best_d2[better] = d2[better]
            ub = np.sqrt(np.maximum(best_d2, 0.0))
            if not np.all(np.isfinite(ub)):
                raise GuidePipelineError("Khoảng cách chiếu đường cong vượt miền an toàn số học")
            cand = tree.query_ball_point(p, r=ub + rmax + 1e-12, return_sorted=True)
            lens = np.fromiter((len(x) for x in cand), dtype=np.int64, count=len(cand))
            if int(lens.sum()) > 0:
                qi = np.repeat(np.arange(m, dtype=np.int64), lens)
                ti = np.concatenate([np.asarray(x, dtype=np.int64) for x in cand])
                keep = np.linalg.norm(p[qi] - cent[ti], axis=1) - rad[ti] <= ub[qi] + 1e-12
                qi, ti = qi[keep], ti[keep]
                if len(qi) > 0:
                    cq = closest_point_on_triangles(p[qi], a[ti], b[ti], c[ti])
                    diff = p[qi] - cq
                    cd2 = np.einsum("ij,ij->i", diff, diff)
                    order = np.lexsort((ti, cd2, qi))
                    qi_s = qi[order]
                    first = np.concatenate(([True], qi_s[1:] != qi_s[:-1]))
                    win_idx = order[first]
                    win_qi = qi[win_idx]
                    win_d2 = cd2[win_idx]
                    win_q = cq[win_idx]
                    better = win_d2 < best_d2[win_qi]
                    if np.any(better):
                        upd = win_qi[better]
                        best_d2[upd] = win_d2[better]
                        best_q[upd] = win_q[better]
            proj_c[s0:s0 + step] = best_q
            out_d2[s0:s0 + step] = best_d2

        proj = proj_c + mu
        dists = np.sqrt(np.maximum(out_d2, 0.0))
    if not np.all(np.isfinite(proj)) or not np.all(np.isfinite(dists)):
        raise GuidePipelineError("Kết quả chiếu đường cong lên lưới không hữu hạn")
    if max_d is not None and float(dists.max()) > max_d:
        raise GuidePipelineError(
            f"Đường cong lệch khỏi bề mặt IOS tối đa {float(dists.max()):.4g} mm vượt ngưỡng {max_d:.4g} mm"
        )
    if return_distances:
        return proj, dists
    return proj


def catmull_rom_closed_curve(
    control_points_lps: Any,
    *,
    samples_per_segment: int = 16,
    alpha: float = 0.5,
    mesh_lps: Optional[Tuple[Any, Any]] = None,
    max_projection_distance_mm: Optional[float] = None,
) -> np.ndarray:
    """Nội suy đường viền đóng ``Catmull-Rom`` (``BSR CModelCurve`` ``BSP!0x140a6c110`` / ``0x140a73690`` / ``0x140b22e00``).

    - Mặc định dùng tham số nút **centripetal** (``alpha = 0.5``, thuật toán tháp Barry–Goldman trong ``0x140a73690``,
      loại bỏ hoàn toàn điểm nhọn cusp và vòng tự cắt ngay cả khi khoảng cách điểm điều khiển lệch lớn hoặc có 3 điểm
      thẳng hàng); cũng hỗ trợ ``alpha = 0.0`` (dạng đều ``0.5 * [...]``) đến ``1.0`` (chordal).
    - Lấy mẫu đều ``samples_per_segment`` điểm trên từng đoạn vòng đóng ``[P_i, P_{(i+1) mod N})`` (mặc định 16 mẫu/đoạn
      khớp ``BSP!0x140b23a10``), đi chính xác qua mọi điểm điều khiển ``P_i`` tại chỉ số ``i * samples_per_segment``.
    - Khử tịnh tiến 2 lượt quanh trọng tâm để bảo toàn bất biến ``SE(3)`` (kể cả ``||t|| = 1000 mm``) và đối xứng vòng
      ``C_N`` (đối xứng chính xác ``C_4`` trên hình vuông 4 đỉnh).
    - Fail-closed (``GuidePipelineError``) cho ``< 3`` điểm, bất kỳ cặp điểm điều khiển trùng nhau, ``NaN``/``Inf``/``bool``.
    - Khi truyền ``mesh_lps=(vertices_lps, faces)``, tự động chiếu bám chính xác từng điểm mẫu lên bề mặt lưới IOS qua
      :func:`project_curve_to_mesh`.
    """
    pts = _strict_points_3d(control_points_lps, min_points=3, name="Điểm điều khiển Catmull-Rom")
    if (
        isinstance(samples_per_segment, (bool, np.bool_))
        or not isinstance(samples_per_segment, (int, np.integer))
        or int(samples_per_segment) < 1
    ):
        raise GuidePipelineError("samples_per_segment phải là số nguyên >= 1")
    m_samp = int(samples_per_segment)
    a_val = _finite_scalar(alpha, "alpha", allow_zero=True)
    if a_val < 0.0 or a_val > 1.0:
        raise GuidePipelineError("alpha của Catmull-Rom phải nằm trong [0, 1]")
    if mesh_lps is None and max_projection_distance_mm is not None:
        raise GuidePipelineError("max_projection_distance_mm cần truyền kèm mesh_lps=(vertices_lps, faces)")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mu1 = pts.mean(axis=0)
        mu = mu1 + (pts - mu1).mean(axis=0)
        q = pts - mu
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(mu)):
            raise GuidePipelineError("Tọa độ Catmull-Rom vượt miền an toàn số học")

        d_nn, _ = cKDTree(q).query(q, k=2)
        q_norms = np.linalg.norm(q, axis=1)
        if not np.all(np.isfinite(q_norms)):
            raise GuidePipelineError("Tọa độ Catmull-Rom vượt miền an toàn số học")
        scale = max(1.0, float(np.max(q_norms)))
        dup_tol = max(1e-9, 64.0 * np.finfo(np.float64).eps * scale)
        if not math.isfinite(dup_tol) or not np.all(np.isfinite(d_nn[:, 1])) or float(np.min(d_nn[:, 1])) <= dup_tol:
            raise GuidePipelineError("Đường cong Catmull-Rom chứa điểm điều khiển trùng nhau")

        q0 = np.roll(q, 1, axis=0)
        q1 = q
        q2 = np.roll(q, -1, axis=0)
        q3 = np.roll(q, -2, axis=0)
        tau = np.arange(m_samp, dtype=np.float64) / float(m_samp)

        if a_val <= 1e-12:
            t2 = tau * tau
            t3 = t2 * tau
            w0 = 0.5 * (-tau + 2.0 * t2 - t3)
            w1 = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
            w2 = 0.5 * (tau + 4.0 * t2 - 3.0 * t3)
            w3 = 0.5 * (-t2 + t3)
            seg = (
                w0[None, :, None] * q0[:, None, :]
                + w1[None, :, None] * q1[:, None, :]
                + w2[None, :, None] * q2[:, None, :]
                + w3[None, :, None] * q3[:, None, :]
            )
        else:
            dt01 = np.linalg.norm(q1 - q0, axis=1) ** a_val
            dt12 = np.linalg.norm(q2 - q1, axis=1) ** a_val
            dt23 = np.linalg.norm(q3 - q2, axis=1) ** a_val
            t0 = np.zeros(len(q), dtype=np.float64)
            t1 = dt01
            t2 = t1 + dt12
            t3 = t2 + dt23
            u = t1[:, None] + dt12[:, None] * tau[None, :]

            a1 = (
                ((t1[:, None] - u) / dt01[:, None])[..., None] * q0[:, None, :]
                + ((u - t0[:, None]) / dt01[:, None])[..., None] * q1[:, None, :]
            )
            a2 = (
                ((t2[:, None] - u) / dt12[:, None])[..., None] * q1[:, None, :]
                + ((u - t1[:, None]) / dt12[:, None])[..., None] * q2[:, None, :]
            )
            a3 = (
                ((t3[:, None] - u) / dt23[:, None])[..., None] * q2[:, None, :]
                + ((u - t2[:, None]) / dt23[:, None])[..., None] * q3[:, None, :]
            )
            dt02 = t2 - t0
            dt13 = t3 - t1
            b1 = (((t2[:, None] - u) / dt02[:, None])[..., None] * a1) + (
                ((u - t0[:, None]) / dt02[:, None])[..., None] * a2
            )
            b2 = (((t3[:, None] - u) / dt13[:, None])[..., None] * a2) + (
                ((u - t1[:, None]) / dt13[:, None])[..., None] * a3
            )
            seg = (((t2[:, None] - u) / dt12[:, None])[..., None] * b1) + (
                ((u - t1[:, None]) / dt12[:, None])[..., None] * b2
            )

        out_grid = seg + mu
        out_grid[:, 0, :] = pts
        curve = out_grid.reshape(-1, 3)
    if not np.all(np.isfinite(curve)):
        raise GuidePipelineError("Nội suy Catmull-Rom sinh tọa độ không hữu hạn")
    if mesh_lps is not None:
        if not isinstance(mesh_lps, (tuple, list)) or len(mesh_lps) != 2:
            raise GuidePipelineError("mesh_lps phải là bộ (vertices_lps, faces)")
        curve = project_curve_to_mesh(
            curve, mesh_lps[0], mesh_lps[1], max_distance_mm=max_projection_distance_mm
        )
    return curve


def _footprint_points(points: Any) -> np.ndarray:
    p = np.asarray(points)
    if p.dtype.kind not in "fiu":
        raise GuidePipelineError("Đường viền máng cần tọa độ số")
    p = p.astype(np.float64, copy=True)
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


def _close_scan(vertices: Any, faces: Any, params: ios_close.IOSCloseParams, roi: Optional[ios_close.CropROI] = None,
                strict_cut: bool = False):
    """Đóng lưới: VTK trước (nếu có), lùi numpy khi VTK không vá được; trả ``(v, f, report_dict)``."""
    # The closure module validates topology, welds exact duplicates and checks the filled surface before it can be
    # used by insertion and guide CAD.
    actual = params
    if params.backend == "auto" and ios_close.vtk_available():
        actual = replace(params, backend="vtk")
    try:
        v, f, report = ios_close.close_open_scan(vertices, faces, params=actual, crop_roi=roi, strict_cut=strict_cut)
    except ios_close.IOSCloseError:
        if actual is params:
            raise
        v, f, report = ios_close.close_open_scan(vertices, faces, params=params, crop_roi=roi, strict_cut=strict_cut)
        return v, f, {**report.as_dict(), "vtk_retry_used": True}
    return v, f, report.as_dict()


def _prepare_scan(vertices: Any, faces: Any, params: ios_close.IOSCloseParams,
                  crop_roi: Optional[ios_close.CropROI] = None, auto_crop=None):
    """``auto_crop``: ``None`` hoặc hàm ``(vertices, faces) -> (candidates, provenance_fn)`` chỉ gọi khi đóng không crop thất bại do
    đáy phẳng (A11-20: ứng viên = pháp tuyến x độ sâu, đóng với ``strict_cut``; ứng viên đầu tiên 0 tự cắt thêm thắng)."""
    try:
        v, f, _ = validate_closed_mesh(vertices, faces)
    except MeshError:
        if crop_roi is not None:
            v, f, rep = _close_scan(vertices, faces, params, crop_roi)
            rep["crop"] = {"status": "ESTIMATED", "trigger": "supplied_roi", "provenance": "caller",
                           "requires_doctor_confirmation": True}
            return v, f, rep
        try:
            return _close_scan(vertices, faces, params)
        except ios_close.IOSCloseError as exc:
            if auto_crop is None or ios_crop_mod.FLAT_BASE_MARKER not in str(exc):
                raise
            candidates, provenance = auto_crop(vertices, faces)
            v, f, rep, roi, attempts = ios_crop_mod.close_with_crop_search(
                candidates, lambda r: _close_scan(vertices, faces, params, r, strict_cut=True))
            rep["crop"] = {**provenance(roi), "attempts": attempts}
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
    if (
        isinstance(started, (bool, np.bool_))
        or not isinstance(started, (int, float, np.integer, np.floating))
        or not math.isfinite(float(started))
    ):
        raise GuidePipelineError("Thời điểm bắt đầu (started) phải là số hữu hạn")
    started_f = float(started)
    _validate_draft_governance_metadata(metadata, guide)
    if guide.windows:
        v32 = guide.body.vertices.astype(np.float32).astype(np.float64)
        topo32 = mesh_topology_report(v32, guide.body.faces)
        exp_genus = len(guide.windows) + int(guide.body.params["n_sleeves"])
        if (
            not topo32.is_closed_manifold
            or topo32.n_components != 1
            or topo32.n_zero_area_faces
            or topo32.signed_volume is None
            or topo32.signed_volume <= 0.0
            or topo32.genus != exp_genus
        ):
            raise GuidePipelineError(
                f"Lưới STL làm tròn không giữ nguyên lỗ xuyên cửa sổ (genus={topo32.genus}, kỳ vọng {exp_genus})"
            )
        tol_exp = float(guide.body.checks["tolerance_mm"])
        for win in guide.windows:
            _verify_window_opening(v32, guide.body.faces, win, tol_exp)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Publish both files with one directory rename. A failed write cannot expose
    # an STL without its review metadata or overwrite an earlier export.
    with TemporaryDirectory(prefix=".guide-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        note = "ESTIMATED"
        if metadata.get("preview_only") is True:
            spacing = metadata.get("guide_parameters", {}).get("spacing_mm", PREVIEW_SPACING_MM)
            note = f"DRAFT PREVIEW {float(spacing):g} mm - DO NOT PRINT"
            if len(mesh_io.STL_RESEARCH_LABEL + " | " + note) > 80:
                note = "DRAFT PREVIEW - DO NOT PRINT"
        metadata["triangles_written"] = mesh_io.write_stl_binary(
            staging / "guide.stl", guide.body.vertices, guide.body.faces, note=note,
        )
        metadata["timings_s"]["total"] = perf_counter() - started_f
        try:
            serialized = json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        except (ValueError, TypeError) as exc:
            raise GuidePipelineError(f"Metadata bản nháp không thể tuần tự hóa JSON hợp lệ: {exc}") from exc
        (staging / "metadata.json").write_text(serialized, encoding="utf-8")
        staging.rename(output_dir)
    return GuidePipelineResult(guide, output_dir / "guide.stl", output_dir / "metadata.json", metadata)


def export_guide_preview(output_dir: Path, prepared: PreparedGuide, *,
                         label: str, offset_source: str, started: float) -> GuidePipelineResult:
    """Publish a prepared draft and its provenance together, without a research export."""
    if not isinstance(prepared, PreparedGuide):
        raise GuidePipelineError("prepared phải là PreparedGuide hợp lệ")
    if type(prepared.guide) is not GuideWindowResult or type(prepared.guide.body) is not GuideBodyResult:
        raise GuidePipelineError("prepared.guide phải là GuideWindowResult với GuideBodyResult hợp lệ")
    if type(prepared.metadata) is not dict:
        raise GuidePipelineError("prepared.metadata phải là dict thuần hợp lệ")
    if type(label) is not str or not label.strip():
        raise GuidePipelineError("Nhãn xem thử (label) phải là chuỗi không rỗng hợp lệ")
    if type(offset_source) is not str or not offset_source.strip():
        raise GuidePipelineError("Nguồn offset (offset_source) phải là chuỗi không rỗng hợp lệ")
    if (
        isinstance(started, (bool, np.bool_))
        or not isinstance(started, (int, float, np.integer, np.floating))
        or not math.isfinite(float(started))
    ):
        raise GuidePipelineError("Thời điểm bắt đầu (started) phải là số hữu hạn")
    verify_submitted = getattr(prepared, "_verify_submitted", None)
    if not callable(verify_submitted):
        raise GuidePipelineError("UNKNOWN — Thiếu xác thực toàn vẹn lưới máng trước khi xem thử")
    recheck = getattr(prepared, "recheck", None)
    if not callable(recheck):
        raise GuidePipelineError("UNKNOWN — Thiếu mô hình để đo lại khoảng hở ống dẫn trước khi xem thử")

    pre_draft = copy.deepcopy(prepared.metadata)
    _validate_draft_governance_metadata(pre_draft, prepared.guide)
    verify_submitted(prepared.guide, pre_draft)

    recheck_out = recheck()
    if type(recheck_out) is not dict:
        raise GuidePipelineError("recheck phải trả về dict thuần hợp lệ")
    bad_recheck_keys = [k for k in recheck_out.keys() if type(k) is not str or k not in _ALLOWED_RECHECK_KEYS]
    if bad_recheck_keys:
        raise GuidePipelineError(
            f"recheck trả về khóa không được phép ghi đè metadata bản nháp: {bad_recheck_keys!r}"
        )
    _canonical_json_value(recheck_out)
    _reject_forbidden_approval_claims(recheck_out)

    # Re-verify prepared.guide and prepared.metadata AFTER recheck() to block side-effect tampering.
    _validate_draft_governance_metadata(prepared.metadata, prepared.guide)
    verify_submitted(prepared.guide, prepared.metadata)

    draft = copy.deepcopy(pre_draft)
    draft["timings_s"] = dict(draft["timings_s"])
    draft.update(copy.deepcopy(recheck_out))
    draft.update(preview_only=True, preview_label=label, offset_source=offset_source)
    if draft.get("preview_only") is not True:
        raise GuidePipelineError("Metadata xem thử bắt buộc có preview_only=True")
    _validate_draft_governance_metadata(draft, prepared.guide)
    return _export(output_dir, prepared.guide, draft, started)


def run_guide_pipeline(
    vertices: Any,
    faces: Any,
    *,
    footprint_points_lps: Any = None,
    gingival_curve: Optional[GingivalCurve] = None,
    decimate: Optional[DecimateSpec] = None,
    hugging: Optional[Callable[[np.ndarray, np.ndarray, HuggingContext], np.ndarray]] = None,
    sleeves: Sequence[SleeveInput],
    catalog_review: Optional[CatalogReview] = None,
    kit: Optional[DrillKitSpec] = None,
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
    prepared_scan: Optional[Tuple[Any, Any, dict]] = None,
    teeth_points_lps: Any = None,
    teeth_faces: Any = None,
    reference_up_lps: Optional[Sequence[float]] = None,
    reference_is_measured: bool = False,
    model_jaw: Optional[str] = None,
    extra_metadata: Optional[dict] = None,
    extra_timings_s: Optional[dict] = None,
    prepare_only: bool = False,
) -> GuidePipelineResult | PreparedGuide:
    """Close the IOS, check insertion, build the guide and export into a new directory.

    Explicit polygon points always take precedence over gingival suggestions.
    An invalid edit aborts the build, even if a valid suggestion is available.
    Windows can be generated from ordered tooth landmarks and a start index.
    Exactly one of a fixed insertion direction and a cone search is required.
    The metadata and STL are emitted only after the geometry checks succeed.
    With prepare_only, return the checked geometry in memory for draft publication.
    """
    started = perf_counter()
    stage = "Đầu vào máng"
    try:
        def resolve_curve(axis):
            if footprint_points_lps is not None or gingival_curve is None:
                return _footprint_points(footprint_points_lps), {"source": "explicit"}
            ring, info = suggest_guide_curve(gingival_curve, insertion_direction=axis)
            if insertion._norm_jaw(settings.jaw) != ("upper" if info["site_fdi"] < 30 else "lower"):
                raise GuidePipelineError("Mốc nướu khác hàm với máng")
            return ring, info

        if not sleeves or any(not isinstance(s, SleeveInput) for s in sleeves):
            raise GuidePipelineError("Thiếu thông số sleeve và vị trí implant")
        for entry in sleeves:
            if not isinstance(entry.sleeve, SleeveSpec) or (
                entry.seat is not None and not isinstance(entry.seat, SleeveSeatSpec)
            ):
                raise GuidePipelineError("Cần SleeveSpec và thông số hốc SleeveSeatSpec nếu có")
            if entry.lip_height is not None and not isinstance(entry.lip_height, LipHeight):
                raise GuidePipelineError("Cần LipHeight")
            if not isinstance(entry.plan, ImplantPlan):
                raise GuidePipelineError("Cần ImplantPlan")
        inputs = tuple(sleeves)
        plans = tuple(s.plan for s in inputs)
        if catalog_review is not None or kit is not None or any(p.catalog_ref is not None for p in plans):
            check_catalog_guide(catalog_review, plans, tuple(s.sleeve for s in sleeves), kit)
        placements = tuple(place_sleeve(s.plan, s.sleeve) for s in sleeves)
        if (insertion_direction is None) == (insertion_search is None):
            raise GuidePipelineError("Chọn một hướng lắp hoặc cấu hình tìm hướng lắp")
        if not isinstance(settings, GuidePipelineSettings):
            raise GuidePipelineError("Cần cấu hình kiểm hướng lắp và lưới CAD")
        direction = insertion_search.center_direction_lps if insertion_search is not None else insertion_direction
        points, curve_info = resolve_curve(direction)
        if isinstance(windows, WindowSpec):
            windows = (windows,)
        if auto_windows is not None and windows:
            raise GuidePipelineError("Chọn cửa sổ chỉ định hoặc cấu hình tự sinh")
        output_dir = Path(output_dir)
        if output_dir.exists() or output_dir.is_symlink():
            raise GuidePipelineError("Thư mục xuất đã tồn tại. Chọn thư mục mới cho mỗi lần xuất.")
        if extra_metadata is not None:
            if type(extra_metadata) is not dict:
                raise GuidePipelineError("extra_metadata phải là dict thuần hợp lệ")
            _canonical_json_value(extra_metadata)
            _reject_forbidden_approval_claims(extra_metadata)
            if "preview_only" in extra_metadata:
                raise GuidePipelineError("extra_metadata không được ghi đè cờ preview_only")

        stage = "Preset CAD"
        preset = load_guide_preset(guide_preset_path)
        close_params = ios_close.load_preset(ios_close_preset_path or ios_close.default_preset_path())
        if not isinstance(close_params.preset_source, str) or not close_params.preset_source.strip():
            raise GuidePipelineError("Preset đóng IOS cần nhãn preset_source")
        thickness_mm = preset.value("guide.thickness_mm")
        offset_mm = preset.value("guide.offset_mm")
        bore_gap_mm = preset.value("guide.tube_gap_g_mm")
        if type(thickness_mm) not in (float, int) or not math.isfinite(thickness_mm) or thickness_mm <= 0:
            raise GuidePipelineError("Chiều dày máng trong preset phải là số hữu hạn dương")
        if type(offset_mm) not in (float, int) or not math.isfinite(offset_mm) or offset_mm < 0:
            raise GuidePipelineError("Khe hở máng trong preset phải là số hữu hạn không âm")
        kit_max_drill_d = _validate_seats_and_kit_bore(inputs, kit, bore_gap_mm)
        extension_mm = thickness_mm + offset_mm
        if footprint_extension_mm is not None:   # A11-13: bề dày w của khối footprint >= thickness+offset (địa hình thật có độ lồi lõm lớn hơn vỏ)
            if type(footprint_extension_mm) not in (float, int) or not math.isfinite(footprint_extension_mm) \
                    or footprint_extension_mm < extension_mm:
                raise GuidePipelineError("footprint_extension_mm phải là số hữu hạn >= thickness + offset")
            extension_mm = float(footprint_extension_mm)
        if not math.isfinite(extension_mm) or extension_mm <= 0:
            raise GuidePipelineError("Tổng chiều dày và khe hở máng phải hữu hạn và dương")

        footprint = _footprint(points, direction, extension_mm)
        stage = "Chuẩn bị lưới IOS (khoảng hở UNKNOWN)"
        t0 = perf_counter()
        auto_crop = None
        if auto_ios_crop and ios_crop is None:
            crop_dir = insertion_search.center_direction_lps if insertion_search is not None else insertion_direction

            def auto_crop(vs, fs):
                cp = ios_crop_mod.load_crop_preset(ios_crop_preset_path)
                cands = ios_crop_mod.crop_candidates(
                    -np.asarray(crop_dir, dtype=np.float64), points, cp, vs, fs, [p.platform_lps for p in placements])
                return cands, (lambda roi: ios_crop_mod.crop_provenance(roi, cp, "no_crop_flat_base_failure"))

        if prepared_scan is not None:       # A11-20: lưới đã đóng sẵn bởi plan_research_guide (cùng đường crop)
            v, f, close_report = prepared_scan
        else:
            v, f, close_report = _prepare_scan(vertices, faces, close_params, ios_crop, auto_crop)
        timings = {"ios_close": perf_counter() - t0}

        def recheck() -> dict:
            """No cached result or UI warning flag participates in the export decision."""
            if tuple(sleeves) != inputs:
                raise GuidePipelineError("UNKNOWN — Pose hoặc ống dẫn đã đổi, cần dựng lại máng")
            if catalog_review is not None or kit is not None or any(p.catalog_ref is not None for p in plans):
                check_catalog_guide(catalog_review, plans, tuple(s.sleeve for s in sleeves), kit)
            orientation = check_jaw_orientation(
                settings.jaw, [p.axis_lps for p in placements], teeth_points_lps=teeth_points_lps,
                teeth_faces=teeth_faces, reference_up_lps=reference_up_lps,
                reference_is_measured=reference_is_measured,
                model_jaw=model_jaw, model_vertices_lps=vertices, model_faces=faces,
            )
            _require_orientation(orientation)
            _verify_open_ios_orientation(
                vertices, faces, orientation.jaw, orientation.occlusal_up_lps, reference_up_lps,
            )
            # The aggregate R31 score can follow the model even for a split
            # vote. Check each actual sleeve, including manual plans without PCA.
            for index, placement in enumerate(placements):
                sign = insertion.insertion_direction_sign_check(placement.axis_lps, orientation.jaw)
                if sign.status != "PASS":
                    raise GuidePipelineError(
                        f"Sleeve[{index}] — {sign.reason}. Bác sĩ cần xác nhận lại hướng trục implant.")
            original = None if v is vertices and f is faces else (vertices, faces)
            checks = [check_sleeve_model(p, v, f, original_scan=original) for p in placements]
            for index, result in enumerate(checks):
                if result.status != "CLEAR":
                    value = "" if result.min_signed_mm is None else f" ({result.min_signed_mm:.6g} mm)"
                    raise GuidePipelineError(f"Sleeve[{index}] {result.status} — {result.reason}{value}")
            return {"jaw_orientation": asdict(orientation), "sleeve_model": [asdict(c) for c in checks]}

        stage = "Kiểm hàm và khoảng hở ống dẫn"
        t0 = perf_counter()
        measurements = recheck()
        timings["sleeve_model"] = perf_counter() - t0

        stage = "Kiểm hướng lắp"
        t0 = perf_counter()
        direction = footprint.insertion_axis_lps
        search = None
        if insertion_search is not None:
            search = insertion.search_insertion_direction(
                (v, f), direction, eps=settings.insertion_eps_mm, footprint=footprint,
                max_tilt_deg=insertion_search.max_tilt_deg, n_rings=insertion_search.n_rings,
                n_azimuth=insertion_search.n_azimuth, backend=settings.insertion_backend,
            )
            direction = search.direction
            points, curve_info = resolve_curve(direction)
            footprint = _footprint(points, direction, extension_mm)
        # Use the selected insertion direction, which can differ from the cone
        # centre. As in check_common_insertion_path, zero is not apical.
        for index, placement in enumerate(placements):
            if not np.dot(placement.axis_lps, footprint.insertion_axis_lps) > 0.:
                raise GuidePipelineError(
                    f"Sleeve[{index}] — Trục implant không cùng hướng lắp. Bác sĩ cần xác nhận lại.")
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
            if not isinstance(auto_windows, AutoWindows):
                raise GuidePipelineError("auto_windows phải là AutoWindows")
            aw_implant_fdi = auto_windows.implant_fdi
            aw_start_index = auto_windows.start_index
            if aw_implant_fdi is None and aw_start_index is None and gingival_curve is not None:
                aw_implant_fdi = (int(gingival_curve.site_fdi),)
            # check.direction là hướng lắp (miệng -> mô = -up); trục hướng nhai là +up = -check.direction.
            up_axis_lps = tuple(float(c) for c in -np.asarray(check.direction, dtype=np.float64))
            generated = auto_window_specs(
                auto_windows.teeth, guide_thickness_mm=thickness_mm,
                endo_thickness_mm=preset.value("guide.endo_thickness_mm"),
                every_x_tooth=preset.value("guide.window.auto_every_x_tooth"),
                implant_fdi=aw_implant_fdi, start_index=aw_start_index,
                up_axis_lps=up_axis_lps, preset=preset,
            )
            windows = generated.windows
        def build(final_opening: bool):
            return build_guide_with_windows(
                v, f, footprint=footprint, sleeves=placements, seats=tuple(s.seat for s in sleeves),
                windows=windows, thickness_mm=thickness_mm, offset_mm=offset_mm,
                spacing_mm=settings.spacing_mm, bore_gap_mm=bore_gap_mm,
                undercut=settings.undercut_mode, axis_unit_tol=settings.axis_unit_tol,
                max_grid_bound_fraction=settings.max_grid_bound_fraction, iso_method=iso_method,
                decimate=decimate, hugging=hugging,
                **({"opening_radius_mm": default_opening_radius(thickness_mm, settings.spacing_mm), "final_opening": final_opening}
                   if settings.thin_opening else {}),
            )

        opening_attempts: List[Dict[str, Any]] = []
        if settings.thin_opening:
            # Quét cấu hình mở (K28): mở cả trường cuối trước (loại nêm đáy ống/vành lỗ), rồi chỉ mở vỏ; cấu hình đầu tiên qua MỌI cổng của guide_body thắng.
            # Cổng không đổi; không cấu hình nào qua -> lỗi của cấu hình cuối (fail closed).
            guide = None
            for mode in (True, False):
                try:
                    guide = build(mode)
                    opening_attempts.append({"final_opening": mode, "ok": True})
                    break
                except GuideError as exc:
                    opening_attempts.append({"final_opening": mode, "ok": False, "reason": str(exc)[:120]})
                    if not mode:
                        raise
        else:
            guide = build(True)
        # Finding #4: independently compare continuous final bore minimum against reviewed sleeve & kit drills.
        final_bore_exact = guide.body.checks["bore_rho_exact_min_mm"]
        final_tol = float(guide.body.checks["tolerance_mm"])
        for idx, entry in enumerate(inputs):
            rho_i = float(final_bore_exact[idx])
            if not math.isfinite(rho_i):
                raise GuidePipelineError(f"Sleeve[{idx}]: không đo được bán kính lỗ khoan cuối cùng")
            if kit_max_drill_d > 0.0 and rho_i <= 0.5 * kit_max_drill_d:
                raise GuidePipelineError(
                    f"Sleeve[{idx}]: lỗ khoan thực đo {rho_i:.4f} mm <= bán kính mũi khoan kit {0.5 * kit_max_drill_d:.4f} mm"
                )
            if rho_i < 0.5 * float(entry.sleeve.inner_diameter_mm) - final_tol:
                raise GuidePipelineError(
                    f"Sleeve[{idx}]: lỗ khoan thực đo {rho_i:.4f} mm hẹp hơn đường kính trong sleeve"
                )

        # Finding #9 + P1-1 + P2-1: bind cryptographic digests of mesh, immutable checks/params/governance snapshot,
        # critical metadata snapshot, and continuous bore alignment before publication.
        _validate_guide_object_governance(guide)
        seats_tuple = tuple(s.seat for s in inputs)
        windows_tuple = tuple(guide.windows)
        bound_digest = _prepared_guide_digest(guide, placements, seats_tuple, windows_tuple)
        bound_mesh_sha = _mesh_sha256(guide.body.vertices, guide.body.faces)
        bound_checks_sha = _canonical_json_sha256(_guide_governance_snapshot(guide))
        bound_bore_nom = tuple(float(x) for x in guide.body.checks["bore_radius_nominal_mm"])
        bound_tol = float(guide.body.checks["tolerance_mm"])
        bound_metadata_sha_box: List[Optional[str]] = [None]

        def verify_submitted_guide(
            submitted: GuideWindowResult,
            submitted_metadata: Optional[dict[str, Any]] = None,
        ) -> None:
            _validate_guide_object_governance(submitted)
            if submitted.body.vertices.flags.writeable or submitted.body.faces.flags.writeable:
                raise GuidePipelineError("Mảng lưới máng phải ở chế độ chỉ đọc trước khi xuất")
            if not np.all(np.isfinite(submitted.body.vertices)):
                raise GuidePipelineError("Đỉnh lưới máng chứa giá trị không hữu hạn")
            sub_body_sha = submitted.body.checks.get("mesh_sha256")
            if not _is_hex_sha256(sub_body_sha) or not hmac.compare_digest(bound_mesh_sha, sub_body_sha):
                raise GuidePipelineError("body.checks['mesh_sha256'] đã bị thay đổi hoặc xóa sau khi dựng máng")
            cur_mesh_sha = _mesh_sha256(submitted.body.vertices, submitted.body.faces)
            if not hmac.compare_digest(bound_mesh_sha, cur_mesh_sha):
                raise GuidePipelineError(
                    "Lưới máng đã bị thay đổi/dịch chuyển sau khi kiểm tra pose (cần dựng lại máng)"
                )
            cur_checks_sha = _canonical_json_sha256(_guide_governance_snapshot(submitted))
            if not hmac.compare_digest(bound_checks_sha, cur_checks_sha):
                raise GuidePipelineError(
                    "body.checks, body.params hoặc trường quản trị máng đã bị thay đổi sau khi dựng máng (cần dựng lại máng)"
                )
            cur_digest = _prepared_guide_digest(submitted, placements, seats_tuple, windows_tuple)
            if not hmac.compare_digest(bound_digest, cur_digest):
                raise GuidePipelineError(
                    "Lưới máng hoặc cấu hình đã bị thay đổi/dịch chuyển sau khi kiểm tra pose (cần dựng lại máng)"
                )
            if submitted_metadata is not None:
                _validate_draft_governance_metadata(submitted_metadata, submitted)
                if not hmac.compare_digest(bound_digest, submitted_metadata["prepared_digest"]):
                    raise GuidePipelineError("Metadata prepared_digest đã bị thay đổi so với bản nháp đã xác thực")
                expected_meta_sha = bound_metadata_sha_box[0]
                if expected_meta_sha is None:
                    raise GuidePipelineError("Thiếu chữ ký metadata đã khóa cho bản nháp máng")
                cur_meta_sha = _canonical_json_sha256(submitted_metadata)
                if not hmac.compare_digest(expected_meta_sha, cur_meta_sha):
                    raise GuidePipelineError(
                        "Metadata bản nháp đã bị thay đổi sau bước dựng máng (cần dựng lại máng)"
                    )
            vv_sub, ff_sub = submitted.body.vertices, submitted.body.faces
            for idx_s, sp_s in enumerate(placements):
                a_s = np.asarray(sp_s.axis_lps, dtype=np.float64)
                p0_s = np.asarray(sp_s.bottom_center_lps, dtype=np.float64)
                tproj_s = (vv_sub - p0_s) @ a_s
                rho_sub = float(min_rho_clipped(vv_sub, ff_sub, p0_s, a_s, float(tproj_s.min()) - 1.0, float(tproj_s.max()) + 1.0))
                nom_r = bound_bore_nom[idx_s]
                if not math.isfinite(rho_sub) or rho_sub < nom_r - bound_tol:
                    raise GuidePipelineError(
                        f"Sleeve[{idx_s}]: lỗ khoan trên lưới sắp xuất bị lệch hoặc chặn trục (rho={rho_sub:.4f} mm)"
                    )
                if kit_max_drill_d > 0.0 and rho_sub <= 0.5 * kit_max_drill_d:
                    raise GuidePipelineError(
                        f"Sleeve[{idx_s}]: lỗ khoan trên lưới sắp xuất chạm mũi khoan kit (rho={rho_sub:.4f} mm)"
                    )
                probe_s = _axis_probe_points(sp_s, vv_sub, 0.5 * max(nom_r - bound_tol, 0.0), float(settings.spacing_mm))
                wn_s = _winding_numbers(probe_s, vv_sub, ff_sub)
                if float(np.abs(wn_s).max()) > 0.5:
                    raise GuidePipelineError(
                        f"Sleeve[{idx_s}]: trục khoan bị vật liệu máng chắn trước khi xuất"
                    )

        timings["build"] = guide.timings_s["total"]
        metadata = {
            "label": mesh_io.STL_RESEARCH_LABEL,
            "status": "ESTIMATED",
            "approval_implied": False,
            "review_status": REVIEW_STATUS_DRAFT,
            "frame": "CBCT_LPS",
            "units": "mm",
            "stl_file": "guide.stl",
            "preset_source": preset.preset_source,
            "requires_doctor_confirmation": preset.requires_doctor_confirmation,
            "guide_preset": preset.path,
            "ios_close": close_report,
            "footprint_points_lps": points.tolist(),
            "guide_curve": curve_info,
            "surface_stages": guide.body.checks.get("surface_stages"),
            "components": guide.body.checks.get("components"),
            "decimation": guide.body.checks.get("decimation"),
            "hugging": guide.body.checks.get("hugging"),
            "post_process_dev_mm": guide.body.checks.get("post_process_dev_mm"),
            "insertion": {**asdict(check), "eps_mm": float(settings.insertion_eps_mm)},
            "insertion_search_tilt_deg": None if search is None else search.tilt_deg,
            "iso_method": guide.body.checks["iso_method"],
            "thin_opening": guide.body.checks.get("thin_opening"),
            "opening_attempts": opening_attempts,
            "min_thickness_mm": guide.body.checks["min_thickness_mm"],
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
        if extra_metadata is not None:
            if type(extra_metadata) is not dict:
                raise GuidePipelineError("extra_metadata phải là dict thuần hợp lệ")
            _canonical_json_value(extra_metadata)
            _reject_forbidden_approval_claims(extra_metadata)
            if "preview_only" in extra_metadata:
                raise GuidePipelineError("extra_metadata không được ghi đè cờ preview_only")
            if extra_metadata:
                metadata = {**copy.deepcopy(extra_metadata), **metadata}
        metadata["catalog_version"] = catalog_review.catalog_version if catalog_review else None
        metadata["kit_ref"] = kit.kit_ref if kit else None
        metadata["handpiece"] = asdict(kit.handpiece) if kit else None
        metadata["sleeve_sources"] = [
            {"catalog_ref": s.plan.catalog_ref, "source": s.source,
             "sleeve_ref": catalog_review.sleeves[i].ref if catalog_review else None,
             "lip_height": s.lip_height.to_dict() if s.lip_height else None,
             "seat": asdict(s.seat) if s.seat else None} for i, s in enumerate(sleeves)
        ]
        if extra_timings_s:
            timings.update({k: float(x) for k, x in extra_timings_s.items()})
        stage = "Xuất STL và metadata"
        if prepare_only:
            metadata.update(measurements)
            metadata["mesh_sha256"] = bound_mesh_sha
            metadata["prepared_digest"] = bound_digest
            _validate_draft_governance_metadata(metadata, guide)
            bound_metadata_sha_box[0] = _canonical_json_sha256(metadata)

            def recheck_bound() -> dict:
                verify_submitted_guide(guide)
                return recheck()

            return PreparedGuide(guide, copy.deepcopy(metadata), recheck_bound, verify_submitted_guide)
        t0 = perf_counter()
        verify_submitted_guide(guide)
        metadata.update(recheck())
        metadata["mesh_sha256"] = bound_mesh_sha
        metadata["prepared_digest"] = bound_digest
        timings["sleeve_model"] += perf_counter() - t0
        return _export(output_dir, guide, metadata, started)
    except (CatalogError, GuideError, FrameError, MeshError, mesh_io.MeshIOError, ValueError, TypeError, OSError) as exc:
        raise GuidePipelineError(f"{stage} — {exc}") from exc
    finally:
        clear_sdf_cache()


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


def _unit_vec3(vec: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(vec)
    except (TypeError, ValueError) as exc:
        raise GuidePipelineError(f"{name} phải là vector 3 số hữu hạn") from exc
    if arr.dtype.kind not in "fiu":
        raise GuidePipelineError(f"{name} phải là vector 3 số hữu hạn")
    v = arr.astype(np.float64, copy=False).reshape(-1)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise GuidePipelineError(f"{name} phải là vector 3 số hữu hạn")
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise GuidePipelineError(f"{name} không được là vector 0")
    return v / norm


def _finite_scalar(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise GuidePipelineError(f"{name} phải là số hữu hạn")
    v = float(value)
    if not math.isfinite(v) or (v < 0.0 if allow_zero else v <= 0.0):
        op = ">= 0" if allow_zero else "> 0"
        raise GuidePipelineError(f"{name} phải hữu hạn và {op}")
    return v


def _validate_arch_site_geom(params: ArchSiteParams, *, need_implant_diameter: bool = False) -> Tuple[float, float, float]:
    if not isinstance(params, ArchSiteParams):
        raise GuidePipelineError("params phải là ArchSiteParams")
    band_hw = _finite_scalar(params.band_half_width_mm, "band_half_width_mm", allow_zero=False)
    margin = _finite_scalar(params.arch_margin_mm, "arch_margin_mm", allow_zero=True)
    step = _finite_scalar(params.arc_step_deg, "arc_step_deg", allow_zero=False)
    if step >= 180.0:
        raise GuidePipelineError("arc_step_deg phải nhỏ hơn 180 độ")
    if need_implant_diameter:
        _finite_scalar(params.implant_diameter_mm, "implant_diameter_mm", allow_zero=False)
    return band_hw, margin, step


def _build_annulus_footprint(
    cen3: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    r_g: float,
    th_g: float,
    half_deg: float,
    band_hw: float,
    arc_step_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dựng đa giác vành khăn đơn (CCW trong khung thuận tay phải ``(e1, e2)``, không tự cắt, không quấn > 360°)."""
    ro = r_g + band_hw
    ri = max(r_g - band_hw, 1.0)
    if not (math.isfinite(ro) and math.isfinite(ri) and ro > ri + 1e-6):
        raise GuidePipelineError("Bán kính footprint không hợp lệ (r_outer <= r_inner)")
    # Chặn góc nửa quét < pi - 0.05 rad để hai đầu dải luôn tách rõ, không tự chồng đè > 360°.
    max_half_deg = math.degrees(math.pi - 0.05)
    half = min(float(half_deg), max_half_deg)
    if not math.isfinite(half) or half <= 1e-6:
        raise GuidePipelineError("Footprint quá ngắn")
    # Đảm bảo dây cung vòng ngoài không cắt vào vòng trong (ro * cos(dtheta / 2) > ri).
    ratio = min(ri / ro, 1.0 - 1e-12)
    safe_chord_deg = max(0.05, math.degrees(2.0 * math.acos(ratio)) * 0.5)
    eff_step = min(arc_step_deg, safe_chord_deg, 30.0)
    n_pts = max(3, int(math.ceil(2.0 * half / eff_step)) + 1)
    ths = np.linspace(th_g - half, th_g + half, n_pts, dtype=np.float64)
    ang = np.radians(ths)

    def ring(r: float, angs: np.ndarray) -> np.ndarray:
        return cen3 + r * (np.cos(angs)[:, None] * e1 + np.sin(angs)[:, None] * e2)

    poly = np.vstack([ring(ro, ang), ring(ri, ang[::-1])])
    center = cen3 + r_g * (math.cos(math.radians(th_g)) * e1 + math.sin(math.radians(th_g)) * e2)
    rel = poly - center
    uv = np.column_stack([rel @ e1, rel @ e2])
    try:
        _validate_polygon(uv)
    except GuideBodyError as exc:
        raise GuidePipelineError(f"Footprint không tạo thành đa giác đơn: {exc}") from exc
    return center, poly


_IMPLANT_OCCLUSAL_MAX_CONE_COS = math.cos(math.radians(45.0))
_OCCLUSAL_MAX_TILT_COS = math.cos(math.radians(35.0))
_OCCLUSAL_MIN_REL_SEP = 0.15                                 # V2-66 #64: tách trị riêng tương đối tối thiểu |w[k*]-w[j]|/max(w[k*],w[j]) (bất biến theo chiều dài cung w[2])
_OCCLUSAL_UNVERIFIED_CROSS_SEP = 0.25                        # V2-76 Opus55 P2-1: tách tương đối mặt cắt (w[1]-w[0])/w[1] khi chưa có tham chiếu đo độc lập
_OCCLUSAL_MAX_TAPER_SKEW = 0.16                              # V2-76 Opus55 P2-1: cận bất đối xứng thuôn bậc 3 |E[u_i^2 u_j]| bất biến SE(3)
_OCCLUSAL_MAX_ICA_SHEAR = 0.21                               # V2-76 R2 P1-2/P3-2: chuẩn trượt ICA max(|sin(4*phi)|, sin^2(2*phi)) trên đám mây điểm
_OCCLUSAL_MAX_EXACT_MESH_SHEAR = 0.08                        # V2-76 R2 P3-2: ngưỡng chuẩn trượt ICA cho tích phân thể tích lưới kín giải tích (không nhiễu lấy mẫu)
_ARCH_MAX_TILT_COS = math.cos(math.radians(14.0))           # Toàn cung không có reference_up_lps đo độc lập (CBCT_LPS chuẩn <= 14°)
_CURVED_ARCH_MAX_TILT_COS = math.cos(math.radians(22.0))    # Cung cong bán phần không có reference_up_lps đo độc lập (<= 22°)
_PLANAR_MAX_TILT_COS = math.cos(math.radians(40.0))         # Vỏ/mặt phẳng mỏng w0 <= 1e-3*w1 (không mơ hồ tráo trục 3D; giữ tương thích mặt nghiêng 3-4-5 = 36.87°)
_OPEN_IOS_OCCLUSAL_MAX_TILT_COS = math.cos(math.radians(25.0))


def _verify_open_ios_orientation(
    vertices: np.ndarray,
    faces: np.ndarray,
    jaw: str,
    occlusal_up_lps: Optional[Tuple[float, float, float]],
    reference_up_lps: Optional[Sequence[float]],
) -> None:
    """Phòng thủ chiều sâu tại ``run_guide_pipeline`` & ``run_guide_from_pose``: nếu lưới IOS ``(vertices, faces)``
    là lưới hở (tích phân Stokes khác 0), xác minh chiều quấn hướng ra ngoài, luôn đối chiếu với tham chiếu giải phẫu
    độc lập (``<= 35°``) VÀ khi có ``occlusal_up_lps`` đối chiếu thêm với hướng nhai từ răng CBCT (``<= 25°``).
    """
    if len(faces) == 0 or len(vertices) < 4:
        return
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    cr = np.cross(b - a, c - a)
    area2 = np.linalg.norm(cr, axis=1)
    total_area2 = float(area2.sum())
    if not math.isfinite(total_area2) or total_area2 <= 0.0:
        return
    net = cr.sum(axis=0)
    net_norm = float(np.linalg.norm(net))
    if net_norm <= 1e-3 * total_area2:
        return  # Lưới kín: không có pháp tuyến Stokes toàn cục
    ios_up = net / net_norm
    _open_mesh_outward_check(vertices, faces, a, cr, area2, total_area2, ios_up)
    ref_target = (
        _unit_vec3(reference_up_lps, "reference_up_lps")
        if reference_up_lps is not None
        else np.array([0.0, 0.0, 1.0 if jaw == "lower" else -1.0], dtype=np.float64)
    )
    if float(ios_up @ ref_target) < _OCCLUSAL_MAX_TILT_COS:
        raise GuidePipelineError(
            "Pháp tuyến lưới IOS hở lệch quá 35° hoặc ngược chiều trục giải phẫu tham chiếu — bác sĩ cần xác nhận lại"
        )
    if occlusal_up_lps is not None:
        target_up = _unit_vec3(occlusal_up_lps, "occlusal_up_lps")
        if float(ios_up @ target_up) < _OPEN_IOS_OCCLUSAL_MAX_TILT_COS:
            raise GuidePipelineError(
                "Pháp tuyến lưới IOS hở lệch quá 25° so với hướng nhai từ răng CBCT — bác sĩ cần xác nhận lại"
            )


def _undirected_boundary_edges(F: np.ndarray, nv: int) -> np.ndarray:
    """Directed orientations of undirected edges with total multiplicity == 1 (no ``_unique_hash``)."""
    nf = int(F.shape[0])
    if nf == 0:
        return np.empty((0, 2), dtype=np.int64)
    m = 3 * nf
    in_range = nv > 0 and int(F.min()) >= 0 and int(F.max()) < nv
    if in_range and nv < 0x7FFFFFFF and m <= 0x7FFFFFFF and nv <= max(65536, 4 * m):
        try:
            from scipy.sparse import csr_matrix
            u = np.empty(m, dtype=np.int32)
            v = np.empty(m, dtype=np.int32)
            u[:nf], v[:nf] = F[:, 0], F[:, 1]
            u[nf:2 * nf], v[nf:2 * nf] = F[:, 1], F[:, 2]
            u[2 * nf:], v[2 * nf:] = F[:, 2], F[:, 0]
            lo = np.minimum(u, v)
            hi = np.maximum(u, v)
            # Pack forward count (u<=v) in low 32 bits and reverse count (u>v) in high 32 bits;
            # m <= INT32_MAX guarantees neither lane can overflow or carry.
            packed = np.where(u <= v, np.int64(1), np.int64(1) << 32)
            mat = csr_matrix((packed, (lo, hi)), shape=(nv, nv)).tocoo()
            fwd_c = mat.data & np.int64(0xFFFFFFFF)
            rev_c = (mat.data >> 32) & np.int64(0xFFFFFFFF)
            sel = (fwd_c + rev_c) == 1
            if not np.any(sel):
                return np.empty((0, 2), dtype=np.int64)
            r = mat.row[sel].astype(np.int64, copy=False)
            c = mat.col[sel].astype(np.int64, copy=False)
            fwd = fwd_c[sel] == 1
            out = np.empty((r.size, 2), dtype=np.int64)
            out[:, 0] = np.where(fwd, r, c)
            out[:, 1] = np.where(fwd, c, r)
            return out
        except Exception:  # noqa: BLE001 - fall back to pure NumPy
            pass
    edges = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    if in_range and nv <= 3_037_000_499:
        nv64 = np.int64(nv)
        e0 = edges[:, 0].astype(np.int64, copy=False)
        e1 = edges[:, 1].astype(np.int64, copy=False)
        uk = np.minimum(e0, e1) * nv64 + np.maximum(e0, e1)
        order = np.argsort(uk)
        us = uk[order]
        eq = np.empty(us.size, dtype=bool)
        eq[0] = False
        eq[1:] = us[1:] == us[:-1]
        eq_r = np.empty(us.size, dtype=bool)
        eq_r[-1] = False
        eq_r[:-1] = eq[1:]
        return edges[order[~(eq | eq_r)]]
    undir = np.sort(edges, axis=1)
    _, idx, counts = np.unique(undir, axis=0, return_index=True, return_counts=True)
    return edges[idx[counts == 1]]


def _open_mesh_outward_check(
    P: np.ndarray,
    F: np.ndarray,
    a: np.ndarray,
    cr: np.ndarray,
    area2: np.ndarray,
    total_area2: float,
    n: np.ndarray,
) -> None:
    """Xác minh lưới hở có chiều quấn hướng ra ngoài theo từng vòng biên (bất biến SE(3)).

    Đóng từng vòng biên riêng biệt bằng quạt từ tâm vòng ``c_L`` và tính thể tích có dấu tổng
    ``6*V = sum((a - o)·cr) - sum_L((c_L - o)·A_L)``. Lưới đảo chiều quấn (kể cả cắt hở mặt nhai + đảo
    ``F[:, ::-1]``) hoặc mặt phẳng suy biến đều cho ``v_closed6 <= 0`` -> fail closed.
    """
    b_edges = _undirected_boundary_edges(F, int(P.shape[0]))
    if len(b_edges) == 0:
        raise GuidePipelineError("Lưới hở thiếu cạnh biên hợp lệ để xác minh chiều quấn")

    out_map: Dict[int, List[int]] = {}
    in_deg: Dict[int, int] = {}
    out_deg: Dict[int, int] = {}
    for row in b_edges:
        u_i, v_i = int(row[0]), int(row[1])
        out_map.setdefault(u_i, []).append(v_i)
        out_deg[u_i] = out_deg.get(u_i, 0) + 1
        in_deg[v_i] = in_deg.get(v_i, 0) + 1
    for v_id in set(in_deg) | set(out_deg):
        if in_deg.get(v_id, 0) != out_deg.get(v_id, 0):
            raise GuidePipelineError("Biên lưới hở không khép kín thành vòng (không xác minh được chiều quấn)")
    for nbrs in out_map.values():
        nbrs.sort()

    o = P.mean(axis=0)
    surf_term = float(np.einsum("ij,ij->", a - o, cr))
    cap_term = 0.0
    n_closed_loops = 0
    for start in sorted(out_map.keys()):
        while out_map[start]:
            cur = start
            loop_u: List[int] = []
            loop_v: List[int] = []
            while out_map.get(cur):
                nxt = out_map[cur].pop()
                loop_u.append(cur)
                loop_v.append(nxt)
                cur = nxt
                if cur == start:
                    break
            if cur != start or len(loop_u) < 3:
                raise GuidePipelineError("Vành biên lưới hở không tạo thành vòng đóng hợp lệ")
            p0 = P[np.asarray(loop_u, dtype=np.int64)] - o
            p1 = P[np.asarray(loop_v, dtype=np.int64)] - o
            elens = np.linalg.norm(p1 - p0, axis=1)
            tot_len = float(elens.sum())
            if not math.isfinite(tot_len) or tot_len <= 0.0:
                raise GuidePipelineError("Vành biên lưới hở suy biến")
            c_l = (elens[:, None] * (0.5 * (p0 + p1))).sum(axis=0) / tot_len
            a_l = np.cross(p0 - c_l, p1 - c_l).sum(axis=0)
            cap_term += float(c_l @ a_l)
            n_closed_loops += 1

    if n_closed_loops == 0:
        raise GuidePipelineError("Lưới hở thiếu vòng biên đóng hợp lệ để xác minh chiều quấn")
    v_closed6 = surf_term - cap_term
    scale = max(1e-6, math.sqrt(total_area2))
    if not math.isfinite(v_closed6) or v_closed6 <= 1e-9 * (scale ** 3):
        raise GuidePipelineError("Lưới răng hở có chiều quấn đảo vào trong hoặc phẳng mơ hồ — không xác định được hướng nhai")


def _per_arm_tip_ratio(x: np.ndarray, yb: np.ndarray) -> float:
    """Tỷ lệ bề rộng hai đầu mút sau so với bề rộng lớn nhất từng nhánh (loại chữ C quặp ngược vào trong)."""
    yb_span = float(np.ptp(yb))
    if not math.isfinite(yb_span) or yb_span <= 1e-6:
        return 0.0
    ratios: List[float] = []
    for mask in (x < 0.0, x > 0.0):
        if int(np.sum(mask)) < 20:
            continue
        xa = np.abs(x[mask])
        ya = yb[mask]
        max_xa = float(np.percentile(xa, 98.0))
        if max_xa <= 1e-6:
            continue
        ya_top = float(np.percentile(ya, 98.0))
        tip = ya >= (ya_top - 0.15 * yb_span)
        if np.any(tip):
            ratios.append(float(np.median(xa[tip])) / max_xa)
    return min(ratios) if ratios else 0.0


def _curved_arch_plane(pts_centered: np.ndarray, v: np.ndarray) -> Tuple[bool, bool, Optional[np.ndarray]]:
    """Ước lượng mặt phẳng cung cong 3D bất biến SE(3) qua hồi quy bậc hai dọc hai trục chính ``v[:, 2]`` và ``v[:, 1]``.

    Trả ``(is_curved, is_valid_dental_arch, n_arch)``:
    - ``is_curved=True`` khi đám mây cong rõ thành cung/chữ U (``R^2 >= 0.35``, độ võng ``>= 8 mm``, dây cung ``>= 28 mm``).
    - ``is_valid_dental_arch=True`` chỉ khi mang hình học cung răng thật: ``R^2 >= 0.45``, bề dày theo pháp tuyến cung
      ``>= 11.5 mm`` (chiều cao răng+chân CBCT, loại chữ U mặt phẳng vành dày ``7 mm``) và đầu mút không quặp ngược
      vào trong (``min_tip_r >= 0.74``, loại chữ C khép cổ ``phi ∈ [-0.78π, 0.78π]``).
    """
    best: Optional[Tuple[float, float, float, float, float, np.ndarray]] = None
    for idx in (2, 1):
        axis_x = v[:, idx]
        other = [j for j in (0, 1, 2) if j != idx]
        x = pts_centered @ axis_x
        x_sp = float(np.ptp(x))
        if not math.isfinite(x_sp) or x_sp <= 1e-6:
            continue
        x_lin = np.column_stack([np.ones_like(x), x])
        x2 = x * x
        coef, _, _, _ = np.linalg.lstsq(x_lin, x2, rcond=None)
        u = x2 - x_lin @ coef
        u2 = float(u @ u)
        if not math.isfinite(u2) or u2 <= 1e-12:
            continue
        b_vec = sum((float(u @ (pts_centered @ v[:, j])) / u2) * v[:, j] for j in other)
        bn = float(np.linalg.norm(b_vec))
        if not math.isfinite(bn) or bn <= 1e-12:
            continue
        b_hat = b_vec / bn
        yb = pts_centered @ b_hat
        var_yb = float(np.var(yb))
        if var_yb <= 1e-12:
            continue
        yb_pred = (float(u @ yb) / u2) * u
        r2 = float(np.var(yb_pred) / var_yb)
        sag = float(np.ptp(yb_pred))
        n_q = np.cross(axis_x, b_hat)
        nn = float(np.linalg.norm(n_q))
        if not math.isfinite(nn) or nn <= 1e-12:
            continue
        n_q = n_q / nn
        z_n = pts_centered @ n_q
        p_n = float(np.percentile(z_n, 98.0) - np.percentile(z_n, 2.0))
        tip_r = _per_arm_tip_ratio(x, yb)
        if best is None or r2 > best[0]:
            best = (r2, sag, x_sp, p_n, tip_r, n_q)
    if best is None:
        return False, False, None
    r2, sag, x_sp, p_n, tip_r, n_q = best
    is_curved = r2 >= 0.35 and sag >= 8.0 and x_sp >= 28.0
    is_valid = is_curved and r2 >= 0.45 and p_n >= 13.0 and tip_r >= 0.74
    return is_curved, is_valid, n_q


def _is_hollow_dental_arch(pts_centered: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> bool:
    """Kiểm tra bất biến SE(3) & SO(2) trong mặt phẳng ``(v1, v2)``: toàn cung răng móng ngựa thật mở rộng về sau.

    Quét đều 24 hướng trong ``(v1, v2)`` để hỗ trợ cả cung hẹp ``AP > LR`` lẫn Kennedy II (mất răng sau 1 bên),
    đồng thời loại chữ U mặt phẳng vành mỏng (``ptp(v0) < 11.5 mm``) hoặc quặp cổ khép hẹp (``phi ∈ [-0.78π, 0.78π]``).
    """
    z0 = pts_centered @ v0
    p0 = float(np.percentile(z0, 98.0) - np.percentile(z0, 2.0))
    a1 = pts_centered @ v1
    a2 = pts_centered @ v2
    span1 = float(np.ptp(a1))
    span2 = float(np.ptp(a2))
    if not (math.isfinite(p0) and math.isfinite(span1) and math.isfinite(span2)):
        return False
    if p0 < 13.0 or max(span1, span2) < 28.0 or min(span1, span2) < 15.0:
        return False
    r2 = np.hypot(a1, a2)
    rmed = float(np.median(r2))
    if not math.isfinite(rmed) or rmed <= 1e-6:
        return False
    p05_ratio = float(np.percentile(r2, 5.0)) / rmed
    in45 = float(np.mean(r2 < 0.45 * rmed))
    if p05_ratio < 0.45 or in45 > 0.02:
        return False
    # Kiểm góc bao quanh tâm hình học hộp bao không quấn tròn như chữ C khép cổ (> 250°).
    angles = np.arctan2(a2, a1)
    occ = np.zeros(24, dtype=bool)
    occ[np.floor((angles + math.pi) / (2.0 * math.pi) * 24.0).astype(np.int64) % 24] = True
    if int(occ.sum()) < 10 or bool(occ.all()):
        return False
    start = int(np.argmax(occ))
    empty_runs: List[int] = []
    run = 0
    for i in range(24):
        if not occ[(start + i) % 24]:
            run += 1
        elif run:
            empty_runs.append(run)
            run = 0
    if run:
        empty_runs.append(run)
    if max(empty_runs, default=0) < 2 or sum(1 for r in empty_runs if r >= 3) > 1:
        return False

    # Quét SO(2) 24 hướng tìm trục mở sau +u (trước -u có răng, sau +u họng trống, đầu mút sau không quặp vào trong).
    min_front = max(20, int(0.03 * len(a1)))
    for k in range(24):
        phi = 2.0 * math.pi * k / 24.0
        cp, sp = math.cos(phi), math.sin(phi)
        u = cp * a1 + sp * a2
        t = -sp * a1 + cp * a2
        sp_t = float(np.ptp(t))
        if sp_t < 28.0:
            continue
        mid = np.abs(t) <= 0.30 * (0.5 * sp_t)
        n_front = int(np.sum(mid & (u < 0.0)))
        n_back = int(np.sum(mid & (u > 0.0)))
        if n_front < min_front or n_back > 0.05 * n_front:
            continue
        if _per_arm_tip_ratio(t, u) < 0.74:
            continue
        # Kiểm bề rộng khoảng mở giữa 2 đầu mút sau >= 50% bề rộng lớn nhất của cung.
        u_span = float(np.ptp(u))
        if u_span <= 1e-6:
            continue
        left_m = t < 0.0
        right_m = t > 0.0
        if int(np.sum(left_m)) >= 20 and int(np.sum(right_m)) >= 20:
            tl = t[left_m]
            ul = u[left_m]
            tr = t[right_m]
            ur = u[right_m]
            tip_l = float(np.median(tl[ul >= float(np.percentile(ul, 98.0)) - 0.15 * u_span]))
            tip_r = float(np.median(tr[ur >= float(np.percentile(ur, 98.0)) - 0.15 * u_span]))
            if (tip_r - tip_l) / sp_t < 0.50:
                continue
        return True
    return False


def _pca_skew_and_ica_shear(
    w: np.ndarray,
    v: np.ndarray,
    q_mom: Optional[np.ndarray],
    w_mom: Optional[np.ndarray],
    tet_verts: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], float]]:
    """Tính bất đối xứng thuôn bậc 3 và chuẩn trượt ICA bậc 4 bất biến SE(3) trên mọi cặp trục ``(i, j)``.

    Trên lưới kín dùng tích phân đa thức giải tích chính xác trên thể tích tứ diện có dấu ``(0, a_t, b_t, c_t)``
    (bất biến tuyệt đối với cách chia chéo tam giác mặt hộp: hộp kín không trượt cho ``0.0`` chính xác).
    Kết hợp ``(|E[u_i^3 u_j]| + |E[u_j^3 u_i]|) / 1.2`` và ``max(0, 1 - E[u_i^2 u_j^2]) / 0.6`` để đơn điệu
    tới ``|sin(2*phi)|`` (không bị triệt tiêu tại ``phi = 45°`` khi ``shear = 0.5..0.8`` hay trên trụ elip trượt).
    """
    sd = np.sqrt(np.maximum(w, 1e-12))
    skews: Dict[Tuple[int, int], float] = {}
    shears: Dict[Tuple[int, int], float] = {}
    if tet_verts is not None:
        ta, tb, tc, wts_t = tet_verts
        ua = (ta @ v) / sd
        ub = (tb @ v) / sd
        uc = (tc @ v) / sd

        def _tet_e21(i: int, j: int) -> float:
            x1, x2, x3 = ua[:, i], ub[:, i], uc[:, i]
            y1, y2, y3 = ua[:, j], ub[:, j], uc[:, j]
            sx = x1 + x2 + x3
            sy = y1 + y2 + y3
            val = (
                2.0 * (x1 * x1 * y1 + x2 * x2 * y2 + x3 * x3 * y3)
                + (x1 * x1 + x2 * x2 + x3 * x3) * sy
                + 2.0 * (x1 * y1 + x2 * y2 + x3 * y3) * sx
                + sx * sx * sy
            ) / 120.0
            return abs(float(wts_t @ val))

        def _tet_e31(i: int, j: int) -> float:
            x1, x2, x3 = ua[:, i], ub[:, i], uc[:, i]
            y1, y2, y3 = ua[:, j], ub[:, j], uc[:, j]
            p10 = x1 + x2 + x3
            p01 = y1 + y2 + y3
            p20 = x1 * x1 + x2 * x2 + x3 * x3
            p11 = x1 * y1 + x2 * y2 + x3 * y3
            p30 = x1 * x1 * x1 + x2 * x2 * x2 + x3 * x3 * x3
            p21 = x1 * x1 * y1 + x2 * x2 * y2 + x3 * x3 * y3
            val = (2.0 * (p10 ** 3) * p01 + 4.0 * p30 * p01 + 12.0 * p21 * p10 + 6.0 * p20 * p11) / 840.0
            return float(wts_t @ val)

        def _tet_e22(i: int, j: int) -> float:
            x1, x2, x3 = ua[:, i], ub[:, i], uc[:, i]
            y1, y2, y3 = ua[:, j], ub[:, j], uc[:, j]
            p10 = x1 + x2 + x3
            p01 = y1 + y2 + y3
            p20 = x1 * x1 + x2 * x2 + x3 * x3
            p02 = y1 * y1 + y2 * y2 + y3 * y3
            p11 = x1 * y1 + x2 * y2 + x3 * y3
            p21 = x1 * x1 * y1 + x2 * x2 * y2 + x3 * x3 * y3
            p12 = x1 * y1 * y1 + x2 * y2 * y2 + x3 * y3 * y3
            val = (
                2.0 * (p10 ** 2) * (p01 ** 2)
                + 2.0 * p20 * p02
                + 4.0 * (p11 ** 2)
                + 8.0 * p21 * p01
                + 8.0 * p12 * p10
            ) / 840.0
            return float(wts_t @ val)

        for i in range(3):
            for j in range(3):
                if i != j:
                    skews[(i, j)] = _tet_e21(i, j)
        for i in range(3):
            for j in range(i + 1, 3):
                e31 = abs(_tet_e31(i, j))
                e13 = abs(_tet_e31(j, i))
                e22 = _tet_e22(i, j)
                shears[(i, j)] = math.hypot((e31 + e13) / 1.2, max(0.0, 1.0 - e22) / 0.6)
        return skews, shears

    assert q_mom is not None
    u_pca = (q_mom @ v) / sd
    for i in range(3):
        for j in range(3):
            if i != j:
                term21 = (u_pca[:, i] ** 2) * u_pca[:, j]
                skews[(i, j)] = abs(float(w_mom @ term21) if w_mom is not None else float(np.mean(term21)))
    for i in range(3):
        for j in range(i + 1, 3):
            t31 = (u_pca[:, i] ** 3) * u_pca[:, j]
            t13 = (u_pca[:, j] ** 3) * u_pca[:, i]
            t22 = (u_pca[:, i] ** 2) * (u_pca[:, j] ** 2)
            if w_mom is not None:
                e31 = abs(float(w_mom @ t31))
                e13 = abs(float(w_mom @ t13))
                e22 = float(w_mom @ t22)
            else:
                e31 = abs(float(np.mean(t31)))
                e13 = abs(float(np.mean(t13)))
                e22 = float(np.mean(t22))
            shears[(i, j)] = math.hypot((e31 + e13) / 1.2, max(0.0, 1.0 - e22) / 0.6)
    return skews, shears


def occlusal_axis(
    teeth_points_lps: Any,
    jaw: str,
    *,
    faces: Any = None,
    reference_up_lps: Optional[Sequence[float]] = None,
    reference_is_measured: bool = False,
) -> np.ndarray:
    """Hướng nhai ``up`` (đơn vị, từ chân răng tới mặt nhai). ESTIMATED.

    - Mọi nhánh đều kiểm định góc lệch so với tham chiếu hiệu dụng ``ref`` (``reference_up_lps`` nếu được truyền,
      hoặc cực giải phẫu chuẩn ``CBCT_LPS`` ``+Z`` hàm dưới / ``-Z`` hàm trên): bắt buộc ``n · ref >= cos(35°)``
      (fail closed ``GuidePipelineError`` nếu nghiêng quá lớn hoặc ngược cực).
    - ``reference_is_measured=False`` (mặc định an toàn): coi ``reference_up_lps`` (vd cực mặc định ``(0, 0, ±1)``)
      là hướng định cực chưa đo lâm sàng độc lập — giữ nguyên các cổng bất định hình học (``14°/22°``, đa đảo rời rạc,
      mode A/B và chặn khối trượt/thuôn làm xoay trục riêng PCA) theo các bất biến ``SE(3)``. Chỉ khi caller xác nhận
      ``reference_is_measured=True`` kèm ``reference_up_lps`` độc lập thì mới mở cổng góc nghiêng tới ``35°``.
    - Nếu truyền lưới hở ``faces`` có tổng vector pháp tuyến diện tích khác 0 (tích phân Stokes trên vành hở):
      luôn kiểm cực ``n · ref >= cos(35°)`` (không bao giờ tự đảo dấu) VÀ kiểm thể tích đóng theo từng vòng biên
      dương (chặn lưới đảo winding ``F[:, ::-1]``, lưới cắt hở mặt nhai ``open_occlusal`` và lưới phẳng mơ hồ).
    - Trên đám mây điểm / lưới kín: dùng hiệp phương sai hai lượt (bất biến tịnh tiến ``SE(3)`` ở ``||t||=1000 mm``).
    """
    if jaw not in ("upper", "lower"):
        raise GuidePipelineError("jaw phải là upper|lower")
    if not isinstance(reference_is_measured, (bool, np.bool_)):
        raise GuidePipelineError("reference_is_measured phải là bool")
    measured_ref = bool(reference_is_measured)
    if measured_ref and reference_up_lps is None:
        raise GuidePipelineError("reference_is_measured=True cần truyền reference_up_lps")
    try:
        arr = np.asarray(teeth_points_lps)
    except (TypeError, ValueError) as exc:
        raise GuidePipelineError("Điểm răng cần (N>=1000, 3) hữu hạn") from exc
    if arr.dtype.kind not in "fiu":
        raise GuidePipelineError("Điểm răng cần (N>=1000, 3) hữu hạn")
    P = arr.astype(np.float64, copy=False)
    min_pts = 4 if faces is not None else 1000
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < min_pts or not np.all(np.isfinite(P)):
        raise GuidePipelineError("Điểm răng cần (N>=1000, 3) hữu hạn")
    ref = (
        _unit_vec3(reference_up_lps, "reference_up_lps")
        if reference_up_lps is not None
        else np.array([0.0, 0.0, 1.0 if jaw == "lower" else -1.0], dtype=np.float64)
    )

    cov: Optional[np.ndarray] = None
    pts_eval: Optional[np.ndarray] = None
    q_mom: Optional[np.ndarray] = None
    w_mom: Optional[np.ndarray] = None
    tet_verts: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
    if faces is not None:
        F = np.asarray(faces)
        if F.ndim != 2 or F.shape[1] != 3 or F.dtype.kind not in "iu" or len(F) == 0:
            raise GuidePipelineError("faces phải là mảng nguyên (M>=1, 3)")
        if int(F.min()) < 0 or int(F.max()) >= len(P):
            raise GuidePipelineError("Chỉ số mặt vượt phạm vi đỉnh")
        a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
        cr = np.cross(b - a, c - a)
        area2 = np.linalg.norm(cr, axis=1)
        total_area2 = float(area2.sum())
        if not math.isfinite(total_area2) or total_area2 <= 0.0:
            raise GuidePipelineError("Lưới răng thiếu diện tích")
        net = cr.sum(axis=0)
        net_norm = float(np.linalg.norm(net))
        if net_norm > 1e-3 * total_area2:
            n = net / net_norm
            if float(n @ ref) < _OCCLUSAL_MAX_TILT_COS:
                raise GuidePipelineError(
                    "Pháp tuyến lưới răng hở lệch quá 35° hoặc ngược chiều trục tham chiếu (kiểm chiều quấn/vùng cắt hoặc truyền reference_up_lps)"
                )
            _open_mesh_outward_check(P, F, a, cr, area2, total_area2, n)
            return n
        # Lưới kín (tích phân pháp tuyến triệt tiêu): dùng tích phân thể tích tứ diện có dấu chính xác
        # (bất biến tuyệt đối với cách chia tam giác chéo trên mặt hộp và tịnh tiến SE(3) ||t|| >= 1000 mm).
        o = P.mean(axis=0)
        a0, b0, c0 = a - o, b - o, c - o
        v6 = np.einsum("ij,ij->i", a0, cr)
        tot_v6 = float(v6.sum())
        scale_m = max(1e-6, math.sqrt(total_area2))
        if math.isfinite(tot_v6) and abs(tot_v6) > 1e-9 * (scale_m ** 3):
            wts_tet = v6 / tot_v6
            mu1 = wts_tet @ ((a0 + b0 + c0) / 4.0)
            ta, tb, tc = a0 - mu1, b0 - mu1, c0 - mu1
            mu2 = wts_tet @ ((ta + tb + tc) / 4.0)
            ta, tb, tc = ta - mu2, tb - mu2, tc - mu2
            ts = ta + tb + tc
            cov = np.einsum(
                "m,mij->ij",
                wts_tet,
                (
                    ta[:, :, None] * ta[:, None, :]
                    + tb[:, :, None] * tb[:, None, :]
                    + tc[:, :, None] * tc[:, None, :]
                    + ts[:, :, None] * ts[:, None, :]
                )
                / 20.0,
            )
            cov = 0.5 * (cov + cov.T)
            tet_verts = (ta, tb, tc, wts_tet)
            p_centered = (P - o) - mu1 - mu2
            pts_eval = np.vstack(
                [p_centered, (ta + tb + tc) / 3.0, 0.5 * (ta + tb), 0.5 * (tb + tc), 0.5 * (tc + ta)]
            )
        else:
            # Lưới gập phẳng thể tích 0: tích phân bề mặt chính xác bậc 2 qua 3 trung điểm cạnh tam giác.
            wts = area2 / total_area2
            centroids0 = (a0 + b0 + c0) / 3.0
            mu_s = wts @ centroids0
            sa, sb, sc = a0 - mu_s, b0 - mu_s, c0 - mu_s
            mu_s2 = wts @ ((sa + sb + sc) / 3.0)
            sa, sb, sc = sa - mu_s2, sb - mu_s2, sc - mu_s2
            m1, m2, m3 = 0.5 * (sa + sb), 0.5 * (sb + sc), 0.5 * (sc + sa)
            cov = np.einsum(
                "m,mij->ij",
                wts,
                (
                    m1[:, :, None] * m1[:, None, :]
                    + m2[:, :, None] * m2[:, None, :]
                    + m3[:, :, None] * m3[:, None, :]
                )
                / 3.0,
            )
            cov = 0.5 * (cov + cov.T)
            q_mom = np.vstack([m1, m2, m3])
            w_mom = np.tile(wts / 3.0, 3)
            p_centered = (P - o) - mu_s - mu_s2
            pts_eval = np.vstack([p_centered, (sa + sb + sc) / 3.0, m1, m2, m3])

    if cov is None:
        # Khử trung bình 2 lượt để bảo toàn bất biến tịnh tiến SE(3) ở ||t|| >= 1000 mm.
        Q = P - P.mean(axis=0)
        Q = Q - Q.mean(axis=0)
        cov = (Q.T @ Q) / float(len(Q) - 1)
        pts_eval = Q
        q_mom = Q

    w, v = np.linalg.eigh(cov)
    if not np.isfinite(w).all() or w[2] <= 0.0:
        raise GuidePipelineError("Không xác định được pháp tuyến PCA duy nhất")

    eps_sep = max(1e-6, np.finfo(float).eps * 3.0) * float(w[2])
    if w[0] <= 1e-3 * w[1]:
        # Mặt phẳng / vỏ mỏng: trục riêng nhỏ nhất v[:, 0] là pháp tuyến hình học duy nhất.
        if float(w[1] - w[0]) <= eps_sep:
            raise GuidePipelineError("Không xác định được pháp tuyến PCA duy nhất")
        n = v[:, 0]
        if abs(float(n @ ref)) < _PLANAR_MAX_TILT_COS:
            raise GuidePipelineError("Pháp tuyến mặt phẳng cung hàm lệch quá 40° so với trục tham chiếu (PCA không tin cậy)")
    elif _is_hollow_dental_arch(pts_eval, v[:, 0], v[:, 1], v[:, 2]):
        # Toàn cung răng 3D hình móng ngựa thật (bất biến SE(3) & SO(2): gồm cả AP > LR và Kennedy II): v[:, 0] là pháp tuyến mặt nhai.
        if float(w[1] - w[0]) <= eps_sep:
            raise GuidePipelineError("Không xác định được pháp tuyến PCA duy nhất")
        n = v[:, 0]
        min_cos = _OCCLUSAL_MAX_TILT_COS if measured_ref else _ARCH_MAX_TILT_COS
        if abs(float(n @ ref)) < min_cos:
            raise GuidePipelineError("Pháp tuyến toàn cung hàm lệch quá ngưỡng so với trục tham chiếu (cần reference_up_lps đo độc lập)")
    else:
        if not measured_ref:
            # Chặn đám mây đa đảo rời rạc có khe trống lớn dọc trục chính v[:, 2] (vd: 2 nhóm răng sau mất toàn bộ răng cửa).
            z2_sorted = np.sort(pts_eval @ v[:, 2])
            p2_span = float(z2_sorted[-1] - z2_sorted[0])
            if p2_span > 1e-6 and float(np.max(np.diff(z2_sorted))) > max(12.5, 0.38 * p2_span):
                raise GuidePipelineError(
                    "Đám mây răng có khoảng trống rời rạc lớn dọc cung hàm — cần reference_up_lps đo độc lập"
                )

        def _is_upright_hemi_arch_v1() -> bool:
            """Chế độ B2: bán hàm 1 bên chữ J thẳng đứng theo tham chiếu hiệu dụng ``ref``."""
            p0_h = float(np.ptp(pts_eval @ v[:, 0]))
            p1_h = float(np.ptp(pts_eval @ v[:, 1]))
            p2_h = float(np.ptp(pts_eval @ v[:, 2]))
            return (
                p2_h >= 45.0
                and p1_h >= 22.0
                and 13.0 <= p0_h <= 21.0
                and abs(float(v[:, 1] @ ref)) >= math.cos(math.radians(20.0))
            )

        is_curved, is_valid_curved, n_curved = _curved_arch_plane(pts_eval, v)
        if is_curved:
            if is_valid_curved and n_curved is not None:
                min_curved_cos = _OCCLUSAL_MAX_TILT_COS if measured_ref else _CURVED_ARCH_MAX_TILT_COS
                if abs(float(n_curved @ ref)) < min_curved_cos:
                    raise GuidePipelineError(
                        "Pháp tuyến cung răng cong bán phần lệch quá ngưỡng so với trục tham chiếu"
                    )
                n = n_curved
            elif not measured_ref and _is_upright_hemi_arch_v1():
                # Bán hàm 1 bên chữ J thẳng đứng (is_curved nhưng không đối xứng 2 nhánh): chọn v[:, 1] khi tách rõ.
                sep1 = min(abs(float(w[1] - w[0])), abs(float(w[2] - w[1])))
                if sep1 <= eps_sep:
                    raise GuidePipelineError("Không xác định được pháp tuyến PCA duy nhất")
                n = v[:, 1]
            elif reference_up_lps is None:
                raise GuidePipelineError(
                    "Cung răng cong bán phần không đủ phân biệt mặt phẳng nhai (cần reference_up_lps)"
                )
            else:
                n = None  # Kiểm tiếp qua cổng PCA bên dưới
        else:
            n = None

        if n is None:
            # Đoạn răng thẳng bán phần hoặc có tham chiếu giải phẫu.
            dots = np.abs(v.T @ ref)
            order = np.argsort(dots)
            k_star = int(order[2])
            k_second = int(order[1])
            if float(dots[k_star]) < _OCCLUSAL_MAX_TILT_COS or float(dots[k_star] - dots[k_second]) < 0.05:
                raise GuidePipelineError("Pháp tuyến cung hàm mơ hồ hoặc lệch quá 35° so với trục tham chiếu (PCA không tin cậy)")
            sep = min(abs(float(w[k_star] - w[j])) for j in range(3) if j != k_star)
            # V2-66 (Opus55 #64): a nearly degenerate eigenvalue pair (isotropic or square
            # prism, e.g. 25x8x8 mm) makes any in-plane rotation of v[:, k_star]
            # equally valid, so the PCA axis is arbitrary even with a reference.
            pair_rel_sep = min(
                (abs(float(w[k_star] - w[j])) / max(float(w[k_star]), float(w[j])))
                if max(float(w[k_star]), float(w[j])) > 0.0
                else 0.0
                for j in range(3)
                if j != k_star
            )
            if sep <= eps_sep or pair_rel_sep <= _OCCLUSAL_MIN_REL_SEP:
                raise GuidePipelineError("Không xác định được pháp tuyến PCA duy nhất")
            if not measured_ref:
                s0, s1 = math.sqrt(float(w[0])), math.sqrt(float(w[1]))
                p0 = float(np.ptp(pts_eval @ v[:, 0]))
                p1 = float(np.ptp(pts_eval @ v[:, 1]))
                p2 = float(np.ptp(pts_eval @ v[:, 2]))
                skew_map, shear_map = _pca_skew_and_ica_shear(w, v, q_mom, w_mom, tet_verts)
                shear_lim = _OCCLUSAL_MAX_EXACT_MESH_SHEAR if tet_verts is not None else _OCCLUSAL_MAX_ICA_SHEAR
                thin_slab_clean = (
                    max(skew_map[(0, 1)], skew_map[(1, 0)]) < _OCCLUSAL_MAX_TAPER_SKEW
                    and shear_map[(0, 1)] < shear_lim
                    and (is_curved or max(shear_map.values()) < shear_lim)
                )
                mode_a = (
                    s0 > 1e-9
                    and p0 <= 8.5
                    and p1 >= 16.5
                    and (s1 / s0) >= 2.15
                    and thin_slab_clean
                )
                mode_b1 = (
                    s0 > 1e-9
                    and abs(float(v[:, 1] @ ref)) >= _CURVED_ARCH_MAX_TILT_COS
                    and p0 <= 11.5
                    and p1 >= 19.5
                    and p2 >= 28.0
                    and (s1 / s0) >= 2.15
                    and (p0 > 8.5 or thin_slab_clean)
                )
                mode_b2 = _is_upright_hemi_arch_v1()
                is_anatomical_mode = (k_star == 1) and (mode_a or mode_b1 or mode_b2)
                if reference_up_lps is None:
                    # Không có tham chiếu độc lập trên đoạn thẳng 3D bán phần:
                    if k_star == 0:
                        raise GuidePipelineError(
                            "Đoạn răng 3D bán phần không đủ phân biệt trục nhai với trục ngoài–trong (cần reference_up_lps)"
                        )
                    if k_star == 2:
                        raise GuidePipelineError(
                            "Đoạn răng 3D bán phần theo trục dài nhất cần reference_up_lps để phân biệt trục nhai với trục gần–xa"
                        )
                    if not is_anatomical_mode:
                        raise GuidePipelineError(
                            "Đoạn thân răng 3D bán phần không đủ hình học phân biệt trục nhai (cần reference_up_lps)"
                        )
                elif not is_anatomical_mode:
                    # V2-76 R2 (Opus55 P2-1 & AUDIT-V276 P1-2/P3-2): reference_up_lps chưa đo độc lập
                    # (vd cực mặc định (0, 0, ±1)) không được tắt cổng 14° và không được nhận đoạn thân răng
                    # 3 răng ngắn tiết diện dày (kể cả elip 25x10x8 / 25x12x8 bị trượt) hay thanh 3 răng lật dọc 90°.
                    if float(dots[k_star]) < _ARCH_MAX_TILT_COS:
                        raise GuidePipelineError(
                            "Đoạn răng 3D bán phần lệch quá 14° so với trục tham chiếu chưa kiểm chứng (cần reference_is_measured=True)"
                        )
                    allow_unmeasured_k0 = (k_star == 0) and (
                        (
                            p2 >= 45.0
                            and float(w[1]) > 0.0
                            and (float(w[1] - w[0]) / float(w[1])) > _OCCLUSAL_UNVERIFIED_CROSS_SEP
                        )
                        or (p2 >= 28.0 and s0 > 1e-9 and (s1 / s0) >= 2.15)
                    )
                    allow_unmeasured_k2 = (
                        k_star == 2
                        and 16.5 <= p2 <= 23.5
                        and p1 <= 8.8
                        and p0 <= 7.5
                        and float(w[1]) > 0.0
                        and (float(w[1] - w[0]) / float(w[1])) > _OCCLUSAL_UNVERIFIED_CROSS_SEP
                    )
                    if not (allow_unmeasured_k0 or allow_unmeasured_k2):
                        raise GuidePipelineError(
                            "Đoạn răng 3D bán phần mơ hồ trục nhai khi thiếu tham chiếu đo độc lập (cần reference_is_measured=True)"
                        )
                    if (
                        max(skew_map.values()) >= _OCCLUSAL_MAX_TAPER_SKEW
                        or max(shear_map.values()) >= shear_lim
                    ):
                        raise GuidePipelineError(
                            "Đoạn răng 3D bị trượt/thuôn làm lệch trục PCA khi thiếu tham chiếu đo độc lập (cần reference_is_measured=True)"
                        )
            n = v[:, k_star]

    if float(n @ ref) < 0.0:
        n = -n
    return n / float(np.linalg.norm(n))


def _basis(up: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Khung trực chuẩn thuận tay phải ``(e1, e2)`` vuông góc ``up`` (``det([e1, e2, up]) = +1``).

    Ưu tiên ``e1`` theo hướng trước (``-Y`` của LPS chiếu lên mặt phẳng vuông góc ``up``), ``e2 = up x e1``
    (hàm dưới ``up=+z``: ``e1=-y``, ``e2=+x``). Khi ``up`` gần song song ``±Y`` (kỳ dị ``SO(3)``), chuyển sang
    trục trực giao nhỏ nhất của ``|up|`` để không bao giờ chia 0 → ``NaN``.
    """
    u = _unit_vec3(up, "up")
    front = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    e1 = front - float(front @ u) * u
    n1 = float(np.linalg.norm(e1))
    if n1 < 1e-6:
        ref = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(u)))]
        e1 = np.cross(u, ref)
        n1 = float(np.linalg.norm(e1))
    e1 = e1 / n1
    e2 = np.cross(u, e1)
    e2 = e2 / float(np.linalg.norm(e2))
    return e1, e2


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
    band_hw, margin, step_deg = _validate_arch_site_geom(params, need_implant_diameter=True)
    bin_deg = _finite_scalar(params.bin_deg, "bin_deg", allow_zero=False)
    arc_limit_deg = _finite_scalar(params.arc_limit_deg, "arc_limit_deg", allow_zero=False)
    if arc_limit_deg > 180.0:
        raise GuidePipelineError("arc_limit_deg phải <= 180 độ")
    gap_fraction = _finite_scalar(params.gap_fraction, "gap_fraction", allow_zero=True)
    up = _unit_vec3(up, "up")
    e1, e2 = _basis(up)
    cen3 = P.mean(axis=0)
    d = P - cen3
    a, b, h = d @ e1, d @ e2, d @ up
    th = np.degrees(np.arctan2(b, a))
    rad = np.hypot(a, b)
    sel = np.abs(th) < arc_limit_deg
    th, rad = th[sel], rad[sel]
    nb = int(round(2 * arc_limit_deg / bin_deg))
    if nb < 3:
        raise GuidePipelineError("Cung hàm suy biến: quá ít bin góc")
    ib = np.clip(((th + arc_limit_deg) / bin_deg).astype(int), 0, nb - 1)
    cnt = np.bincount(ib, minlength=nb).astype(float)
    nz = cnt[cnt > 0]
    if len(nz) < 10:
        raise GuidePipelineError("Cung hàm suy biến: không tìm được khe")
    thresh = gap_fraction * float(np.median(nz))
    occupied = np.flatnonzero(cnt >= thresh)
    if occupied.size == 0:
        raise GuidePipelineError("Cung hàm suy biến: không tìm được khe")
    first, last = int(occupied.min()), int(occupied.max())
    low = np.flatnonzero(cnt[first:last + 1] < thresh) + first
    if low.size == 0:
        raise GuidePipelineError("Không thấy khe mất răng bên trong cung: bác sĩ tự chỉ định vị trí")
    runs = np.split(low, np.flatnonzero(np.diff(low) > 1) + 1)
    run = max(runs, key=len)                       # khe lớn nhất
    a0, a1 = int(run[0]), int(run[-1])
    th_lo = -arc_limit_deg + a0 * bin_deg
    th_hi = -arc_limit_deg + (a1 + 1) * bin_deg
    th_g = 0.5 * (th_lo + th_hi)
    flank = (ib == a0 - 1) | (ib == a1 + 1)
    if int(flank.sum()) < 10:
        raise GuidePipelineError("Răng kề khe quá ít điểm")
    r_g = float(np.median(rad[flank]))
    if not math.isfinite(r_g) or r_g <= 1.0:
        raise GuidePipelineError("Bán kính cung quanh khe quá nhỏ")
    gap_w = float(np.radians(th_hi - th_lo) * r_g)
    half = 0.5 * (th_hi - th_lo) + math.degrees(margin / r_g)
    center, poly = _build_annulus_footprint(cen3, e1, e2, r_g, th_g, half, band_hw, step_deg)
    return ArchSite(center, up, float(th_g), r_g, gap_w, poly)


def _point_in_closed_polygon(points_2d: np.ndarray, poly_2d: np.ndarray) -> np.ndarray:
    """Điểm nằm trong HOẶC trên biên đoạn cạnh đóng của đa giác 2D (bất biến quay SO(2) tại mọi cạnh biên)."""
    from ivn.insertion import _point_in_polygon

    pts = np.asarray(points_2d, dtype=np.float64)
    poly = np.asarray(poly_2d, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    inside = np.asarray(_point_in_polygon(pts, poly), dtype=bool).copy()
    scale = max(1.0, float(np.max(np.abs(poly))) if len(poly) else 1.0)
    tol2 = (1e-11 * scale) ** 2
    n_v = len(poly)
    for i in range(n_v):
        a = poly[i]
        b = poly[(i + 1) % n_v]
        ab = b - a
        l2 = float(ab @ ab)
        rel = pts - a
        if l2 <= 1e-24:
            d2 = np.einsum("ij,ij->i", rel, rel)
        else:
            t = np.clip((rel @ ab) / l2, 0.0, 1.0)
            diff = rel - t[:, None] * ab
            d2 = np.einsum("ij,ij->i", diff, diff)
        inside |= d2 <= tol2
    return inside


def footprint_with_levels(site: ArchSite, ios_vertices_lps: Any, shell_mm: float, params: ArchSiteParams,
                          crop_cap_h: Optional[float] = None):
    """Đặt khung footprint theo mô/răng thật: lăng trụ (trục ``up``) phủ từ mặt nhai cực trị của IOS trong dải (cộng
    ``shell_mm`` + 1 mm biên, phía miệng) tới ``apical_margin_mm`` quá đỉnh IOS xa phía mô nhất trong dải.

    Trả ``(points_lps, extension_mm, levels)``: các điểm đặt ở độ cao giữa; ``extension_mm`` = nửa chiều cao (>= shell_mm)
    để :func:`run_guide_pipeline` (``footprint_extension_mm``) dựng khoảng w đúng như vậy.
    """
    V = np.asarray(ios_vertices_lps, dtype=np.float64)
    e1, e2 = _basis(site.up_lps)
    rel = V - site.center_lps
    poly2 = np.column_stack([(site.footprint_points_lps - site.center_lps) @ e1, (site.footprint_points_lps - site.center_lps) @ e2])
    inside = _point_in_closed_polygon(np.column_stack([rel @ e1, rel @ e2]), poly2)
    if not inside.any():
        raise GuidePipelineError("Không có đỉnh IOS trong footprint")
    hh = rel @ site.up_lps
    h_occ = float(hh[inside].max())
    h_mouth = h_occ + shell_mm + 1.0
    if crop_cap_h is not None:
        # mặt cắt crop (nắp phẳng) tại độ cao crop_cap_h: mặt phẳng apical của lăng trụ nằm PHÍA TRÊN nắp quá bề dày vỏ, để
        # (i) không cắt tấm vỏ nằm ngang trên nắp (nêm mỏng), (ii) cắt vuông góc qua thân răng thẳng đứng (hở đáy, một mảnh)
        h_apical = float(crop_cap_h) + shell_mm + params.apical_margin_mm
        # ca thật: mô phẳng trong footprint chỉ cao hơn nắp vài mm (< bề dày vỏ + biên) thì mặt apical ở trên sẽ nằm TRÊN bề mặt nhai và loại cả vỏ;
        # hạ mặt apical xuống ``h_occ - biên`` (vẫn trên tấm vỏ phía đáy nắp; nêm mỏng do cắt xiên đã có phép mở hình thái xử lý)
        if h_apical > h_occ - 0.25 * shell_mm:          # chỉ khi mặt apical sát/trên bề mặt nhai (sống hàm thấp); ca sống hàm cao giữ công thức A11-13
            # Nắp phẳng nằm ở crop_cap_h (vỏ đáy nằm DƯỚI crop_cap_h); giữ tối đa apical_margin_mm trên nắp thay vì cắt quá sát đỉnh múi làm mất ôm răng kề.
            h_apical = min(h_occ - 0.5 * shell_mm, float(crop_cap_h) + params.apical_margin_mm)
        h_apical = max(h_apical, float(crop_cap_h) - 0.2 * shell_mm)   # không hạ sát/ dưới tấm vỏ đáy nắp (nằm ở [cap - shell - ..., cap - offset])
    else:
        h_apical = float(hh[inside].min()) - params.apical_margin_mm
    h_mouth = max(h_mouth, h_apical + 2.0 * shell_mm)   # pipeline yêu cầu nửa chiều cao >= bề dày vỏ
    mid, ext = 0.5 * (h_mouth + h_apical), max(0.5 * (h_mouth - h_apical), float(shell_mm))   # max: sai số làm tròn không được kéo ext dưới shell_mm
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


def crop_cap_height(site: ArchSite, roi: ios_close.CropROI, ios_vertices_lps: Any, ios_faces: Any,
                    closed_vertices_lps: Any = None) -> float:
    """Độ cao CAO NHẤT (dọc ``site.up_lps``, gốc ``site.center_lps``) của NẮP crop nằm trong đa giác footprint.

    Mặt cắt vuông góc ``site.up_lps`` -> hằng số (như :func:`research_crop`). Mặt cắt theo trục vành hở (nghiêng tới ~16 độ so với trục
    nhai, K28) -> độ cao đổi theo vị trí: lấy đỉnh nắp (đỉnh của lưới đã đóng nằm trên mặt phẳng cắt) bên trong hoặc trên biên đóng
    của đa giác, để mặt apical của lăng trụ nằm phía trên mọi chỗ của nắp (bất biến quay SO(3)). Không có đỉnh nắp -> tại tâm khe."""
    V = np.asarray(ios_vertices_lps, dtype=np.float64)
    n, level = ios_close._roi_cut_level(V, np.asarray(ios_faces, dtype=np.int64), roi)
    u = site.up_lps
    denom = float(n @ u)
    if denom <= 1e-6:
        raise GuidePipelineError("mặt cắt crop song song hướng nhai: không đặt được mặt apical của footprint")
    if closed_vertices_lps is not None:
        C = np.asarray(closed_vertices_lps, dtype=np.float64)
        C = C[np.abs(C @ n - level) < 1e-5]
        if len(C):
            e1, e2 = _basis(u)
            rel = C - site.center_lps
            P = site.footprint_points_lps - site.center_lps
            inside = _point_in_closed_polygon(np.column_stack([rel @ e1, rel @ e2]), np.column_stack([P @ e1, P @ e2]))
            if inside.any():
                return float(site.height_of(C[inside]).max())
    t = (level - site.center_lps @ n) / denom             # tại tâm khe: n.(c + t u) = level
    return float(t)


@dataclass(frozen=True)
class ResearchClosure:
    """Kết quả :func:`close_research_scan`: lưới đóng + mặt cắt thắng + khe/footprint khớp mặt cắt đó (ESTIMATED)."""

    vertices: np.ndarray
    faces: np.ndarray
    report: dict
    roi: ios_close.CropROI
    site: ArchSite                     # khung nhai của ứng viên thắng (trục nhai CBCT, hoặc trục vành hở của scan)
    cap_h: float
    footprint_points_lps: np.ndarray
    extension_mm: float
    levels: dict
    attempts: list


def close_research_scan(site_factory, up_lps: Any, ios_vertices_lps: Any, ios_faces: Any, shell_mm: float, params: ArchSiteParams, *,
                        close_preset_path: Optional[Path] = None, crop_preset_path: Optional[Path] = None) -> ResearchClosure:
    """Một đường duy nhất cho ca thật (A11-20, K28): ``ios_crop.crop_plan`` (preset ``ios_crop_ivn``: quét độ sâu x pháp tuyến nhai/vành
    hở) -> với mỗi ứng viên dựng lại khe/footprint trong khung nhai của nó (``site_factory(up) -> ArchSite``), đóng ``strict_cut``
    (vòng cắt phải phẳng, đơn giản, không chạm vành hở) -> ứng viên đầu tiên 0 tự cắt thêm thắng -> footprint ``footprint_with_levels``
    đặt trên nắp thật. Không ứng viên nào đạt -> ``GuidePipelineError`` (fail closed, kèm lý do từng lần).
    Hướng lắp của máng PHẢI là ``-closure.site.up_lps`` (nắp vuông góc trục lắp)."""
    V = np.asarray(ios_vertices_lps, dtype=np.float64)
    F = np.asarray(ios_faces, dtype=np.int64)
    cp_params = ios_close.load_preset(close_preset_path or ios_close.default_preset_path())
    cp = ios_crop_mod.load_crop_preset(crop_preset_path)
    plan = ios_crop_mod.crop_plan(up_lps, cp, V, F)
    sites: dict = {}
    cands = []
    for label, nrm, depth in plan:
        key = tuple(np.round(nrm, 9))
        if key not in sites:
            sites[key] = site_factory(nrm)
        st = sites[key]
        pts = np.vstack([st.footprint_points_lps, st.center_lps[None, :]])
        roi = replace(ios_crop_mod.derive_crop_roi(-nrm, pts, None, preset=cp), depth_mm=depth)
        cands.append((label, (roi, st)))
    def close_candidate(it):
        roi_, st_ = it
        # Nắp crop phải nằm DƯỚI mô quanh khe ít nhất ``apical_margin_mm``: nếu mặt phẳng cắt cao tới mức xóa luôn mô/răng quanh vị trí implant (mô ở đây thấp
        # hơn đỉnh răng kề trong ROI) thì máng không còn gì để ôm và ống sleeve đứng lơ lửng (thân 2 mảnh). Kiểm trước khi đóng (rẻ), thử độ sâu khác.
        n_, level_ = ios_close._roi_cut_level(V, F, roi_)
        near = st_.radial_of(V) <= params.occlusal_radius_mm
        surf = float((V[near] @ n_).max()) if near.any() else -np.inf
        clear = surf - level_
        if not clear >= params.apical_margin_mm:
            raise ios_close.IOSCloseError(f"nắp crop chỉ thấp hơn mô quanh khe {max(clear, 0.0):.1f} mm < {params.apical_margin_mm:.1f} mm")
        return _close_scan(V, F, cp_params, roi_, strict_cut=True)

    try:
        v, f, rep, (roi, st), attempts = ios_crop_mod.close_with_crop_search(cands, close_candidate)
    except ios_close.IOSCloseError as exc:
        raise GuidePipelineError(f"Đóng lưới IOS có crop — {exc}") from exc
    cap_h = crop_cap_height(st, roi, V, F, v)
    pts, ext, levels = footprint_with_levels(st, V, shell_mm, params, crop_cap_h=cap_h)
    prov = {**ios_crop_mod.crop_provenance(roi, cp, "research_site_crop"), "attempts": attempts, "cap_h_mm": cap_h,
            "plane_normal_source": attempts[-1]["candidate"].split("@")[0]}
    return ResearchClosure(v, f, {**rep, "crop": prov}, roi, st, cap_h, pts, ext, levels, attempts)


def site_from_pose(teeth_points_lps: Any, params: ArchSiteParams, up: Any, platform_lps: Any) -> ArchSite:
    """Khe/footprint quanh VỊ TRÍ IMPLANT do bác sĩ đặt (platform) thay vì tự tìm khe: cùng khung góc quanh cung và cùng đường viền
    hai cung đồng tâm như :func:`find_arch_site`; nửa khe = đường kính implant / 2 + ``arch_margin_mm`` (độ rộng khe = đường kính).
    ESTIMATED: bác sĩ phải xác nhận đường viền."""
    P = np.asarray(teeth_points_lps, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 1000 or not np.all(np.isfinite(P)):
        raise GuidePipelineError("Điểm răng cần (N>=1000, 3) hữu hạn")
    band_hw, margin, step_deg = _validate_arch_site_geom(params, need_implant_diameter=True)
    up = _unit_vec3(up, "up")
    try:
        plat_arr = np.asarray(platform_lps)
    except (TypeError, ValueError) as exc:
        raise GuidePipelineError("platform_lps phải là 3 số hữu hạn") from exc
    if plat_arr.dtype.kind not in "fiu":
        raise GuidePipelineError("platform_lps phải là 3 số hữu hạn")
    plat = plat_arr.astype(np.float64, copy=False).reshape(-1)
    if plat.shape != (3,) or not np.all(np.isfinite(plat)):
        raise GuidePipelineError("platform_lps phải là 3 số hữu hạn")
    e1, e2 = _basis(up)
    cen3 = P.mean(axis=0)
    d = plat - cen3
    a, b = float(d @ e1), float(d @ e2)
    r_g = math.hypot(a, b)
    if not math.isfinite(r_g) or r_g < 5.0:
        raise GuidePipelineError("Vị trí implant quá gần tâm cung hàm: không dựng được footprint theo cung")
    th_g = math.degrees(math.atan2(b, a))
    gap_w = float(params.implant_diameter_mm)
    half = 0.5 * math.degrees(gap_w / r_g) + math.degrees(margin / r_g)
    center, poly = _build_annulus_footprint(cen3, e1, e2, r_g, th_g, half, band_hw, step_deg)
    return ArchSite(center, up, float(th_g), float(r_g), gap_w, poly,
                    label="ESTIMATED / RESEARCH ONLY: footprint quanh vị trí implant do bác sĩ đặt/kéo, cần bác sĩ xác nhận")


def _pose_tissue_along(pose_platform_lps: Any, pose_axis_lps: Any, ios_vertices_lps: Any, params: ArchSiteParams):
    """``(platform, axis_đơn_vị, tissue)``: ``tissue`` = độ dài dọc trục (về phía miệng) từ platform tới điểm IOS cao nhất trong ống bán kính
    ``occlusal_radius_mm`` quanh trục implant (mô/răng che trục)."""
    axis = _unit_vec3(pose_axis_lps, "pose_axis_lps")
    try:
        plat_arr = np.asarray(pose_platform_lps)
    except (TypeError, ValueError) as exc:
        raise GuidePipelineError("pose_platform_lps phải là 3 số hữu hạn") from exc
    if plat_arr.dtype.kind not in "fiu":
        raise GuidePipelineError("pose_platform_lps phải là 3 số hữu hạn")
    plat = plat_arr.astype(np.float64, copy=False).reshape(-1)
    if plat.shape != (3,) or not np.all(np.isfinite(plat)):
        raise GuidePipelineError("pose_platform_lps phải là 3 số hữu hạn")
    V = np.asarray(ios_vertices_lps, dtype=np.float64)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) == 0 or not np.all(np.isfinite(V)):
        raise GuidePipelineError("Đỉnh IOS phải là (N>=1, 3) hữu hạn")
    rel = V - plat
    along = rel @ (-axis)                                   # dọc trục về phía miệng
    rad = np.linalg.norm(rel - (rel @ axis)[:, None] * axis, axis=1)
    near = (rad <= params.occlusal_radius_mm) & (along > -2.0)
    if not near.any():
        raise GuidePipelineError("Không có đỉnh IOS quanh trục implant (vị trí có nằm trong vùng quét?)")
    tissue = float(along[near].max())
    if not math.isfinite(tissue) or tissue < 0:
        raise GuidePipelineError("Platform nằm phía miệng của đường bao IOS: kiểm lại vị trí implant")
    return plat, axis, tissue


def axis_point_at_surface(pose_platform_lps: Any, pose_axis_lps: Any, ios_vertices_lps: Any, params: ArchSiteParams) -> np.ndarray:
    """Điểm trên TRỤC implant ở mức mô/răng (:func:`_pose_tissue_along`). Footprint/khe phải đặt quanh điểm này chứ không phải quanh platform: trục
    nghiêng so với hướng lắp (tới ~16 độ ở hàm dưới, K28) nên ở mức mô ống sleeve lệch ngang vài mm khỏi hình chiếu của platform."""
    plat, axis, tissue = _pose_tissue_along(pose_platform_lps, pose_axis_lps, ios_vertices_lps, params)
    return plat + tissue * (-axis)


def sleeve_input_for_pose(pose_platform_lps: Any, pose_axis_lps: Any, diameter_mm: float, length_mm: float,
                          ios_vertices_lps: Any, params: ArchSiteParams, guide_preset_path: Optional[Path] = None) -> "SleeveInput":
    """Sleeve cho pose implant TÙY Ý của bác sĩ (``axis`` = platform -> chóp): đáy ống ngay phía miệng đường bao IOS cao nhất (dọc trục
    implant) trong ống bán kính ``occlusal_radius_mm`` quanh trục; kích thước ống/hốc theo BSR như :func:`research_sleeve_input`."""
    implant_d = _finite_scalar(diameter_mm, "diameter_mm", allow_zero=False)
    implant_l = _finite_scalar(length_mm, "length_mm", allow_zero=False)
    plat, axis, tissue = _pose_tissue_along(pose_platform_lps, pose_axis_lps, ios_vertices_lps, params)
    plan = ImplantPlan("standard", implant_d, implant_l, tuple(float(x) for x in plat),
                       tuple(float(x) for x in axis), "none")
    preset = load_guide_preset(guide_preset_path)
    g, lip, wall = (preset.value("guide.tube_gap_g_mm"), preset.value("guide.lip_width_mm"),
                    preset.value("guide.sw_tube_wall_mm"))
    seat = seat_spec_bsr(params.sleeve_seat_mm, params.sleeve_channel_mm, g, lip, opening_side="coronal",
                         shoulder_from_bottom_mm=params.seat_shoulder_mm)
    outer = seat.seat_diameter_mm + 2.0 * wall
    sleeve = SleeveSpec(params.sleeve_channel_mm, outer, params.sleeve_height_mm, tissue + params.sleeve_occlusal_gap_mm)
    return SleeveInput(plan, sleeve, seat, source="research_stepped_seat")


def _convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain convex hull (CCW) cho tập điểm 2D hữu hạn nhỏ (<= 8 đỉnh)."""
    uniq = np.unique(np.round(pts, 12), axis=0)
    if len(uniq) <= 2:
        return uniq
    order = np.lexsort((uniq[:, 1], uniq[:, 0]))
    p = uniq[order]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: List[np.ndarray] = []
    for pt in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 1e-12:
            lower.pop()
        lower.append(pt)
    upper: List[np.ndarray] = []
    for pt in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 1e-12:
            upper.pop()
        upper.append(pt)
    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=np.float64) if hull else p[:1]


def _dist_points_to_convex_poly_2d(q: np.ndarray, hull: np.ndarray) -> np.ndarray:
    """Khoảng cách Euclid chính xác từ từng điểm 2D ``q`` tới đa giác lồi CCW ``hull`` (0 nếu bên trong)."""
    n_q = len(q)
    k = len(hull)
    if k == 0 or n_q == 0:
        return np.full(n_q, np.inf, dtype=np.float64)
    if k == 1:
        return np.linalg.norm(q - hull[0], axis=1)
    if k == 2:
        a, b = hull[0], hull[1]
        ab = b - a
        l2 = float(ab @ ab)
        if l2 <= 1e-24:
            return np.linalg.norm(q - a, axis=1)
        t = np.clip(((q - a) @ ab) / l2, 0.0, 1.0)
        return np.linalg.norm(q - (a + t[:, None] * ab), axis=1)
    inside = np.ones(n_q, dtype=bool)
    min_d2 = np.full(n_q, np.inf, dtype=np.float64)
    for i in range(k):
        a = hull[i]
        b = hull[(i + 1) % k]
        ab = b - a
        rel = q - a
        inside &= (ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) >= -1e-12
        l2 = float(ab @ ab)
        if l2 <= 1e-24:
            d2 = np.einsum("ij,ij->i", rel, rel)
        else:
            t = np.clip((rel @ ab) / l2, 0.0, 1.0)
            diff = rel - t[:, None] * ab
            d2 = np.einsum("ij,ij->i", diff, diff)
        np.minimum(min_d2, d2, out=min_d2)
    return np.where(inside, 0.0, np.sqrt(np.maximum(min_d2, 0.0)))


def bone_crest_height(
    mask: Any,
    affine_lps: Any,
    site: ArchSite,
    window_mm: float,
    *,
    include_voxel_half_extent: bool = False,
) -> float:
    """Độ cao (dọc ``up``, gốc = ``site.center_lps``) của xương hàm gần mặt nhai nhất giao với ống trụ bán kính
    ``window_mm`` quanh đường dọc tâm khe.

    Fail closed (``GuidePipelineError``) khi ``affine_lps`` suy biến/phản chiếu gương (``det <= 0``)/không hữu hạn/
    sai hàng đồng nhất ``[0,0,0,1]``, ``window_mm <= 0`` hoặc không có ô voxel xương nào giao với ống trụ.
    Kiểm giao chính xác ô voxel 3D–hình trụ (bất biến ``SE(3)``) nên không bỏ sót xương đặc trên lưới dị hướng XY.
    """
    m = np.asarray(mask)
    if m.ndim != 3 or m.dtype != bool or any(dim <= 0 for dim in m.shape):
        raise GuidePipelineError("mask bool 3D [k,j,i] và affine 4x4")
    try:
        aff = np.asarray(affine_lps, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise GuidePipelineError("mask bool 3D [k,j,i] và affine 4x4") from exc
    if aff.shape != (4, 4) or not np.all(np.isfinite(aff)):
        raise GuidePipelineError("affine 4x4 phải hữu hạn")
    if not np.allclose(aff[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9, rtol=0.0):
        raise GuidePipelineError("affine 4x4 phải có hàng đồng nhất [0, 0, 0, 1]")
    lin = aff[:3, :3]
    det = float(np.linalg.det(lin))
    if not math.isfinite(det) or det <= 1e-12:
        raise GuidePipelineError("affine 4x4 suy biến hoặc phản chiếu gương (det <= 0)")
    sv = np.linalg.svd(lin, compute_uv=False)
    if not np.all(np.isfinite(sv)) or float(sv[-1]) <= 1e-9:
        raise GuidePipelineError("affine 4x4 suy biến (giá trị kỳ dị gần 0)")
    win = _finite_scalar(window_mm, "window_mm", allow_zero=False)
    if not isinstance(site, ArchSite):
        raise GuidePipelineError("site phải là ArchSite")
    cen = np.asarray(site.center_lps, dtype=np.float64).reshape(-1)
    if cen.shape != (3,) or not np.all(np.isfinite(cen)):
        raise GuidePipelineError("site.center_lps phải là 3 số hữu hạn")
    u = _unit_vec3(site.up_lps, "site.up_lps")

    e1, e2 = _basis(u)
    h_vecs = 0.5 * np.column_stack([lin.T @ e1, lin.T @ e2])  # (3, 2)
    signs = np.array(
        [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    )
    corners_2d = signs @ h_vecs
    hull = _convex_hull_2d(corners_2d)
    rho_perp = float(np.linalg.norm(corners_2d, axis=1).max())

    # Cắt hộp bao IJK theo hình trụ (bất biến SE(3), tránh cấp phát toàn bộ np.argwhere(m)).
    try:
        inv_lin = np.linalg.inv(lin)
    except np.linalg.LinAlgError as exc:
        raise GuidePipelineError("affine 4x4 không khả nghịch") from exc
    q0 = inv_lin @ (cen - aff[:3, 3])
    d_ijk = inv_lin @ u
    d_norm = float(np.linalg.norm(d_ijk))
    if not math.isfinite(d_norm) or d_norm <= 1e-12:
        raise GuidePipelineError("affine 4x4 suy biến theo hướng nhai")
    n_ijk = (m.shape[2], m.shape[1], m.shape[0])  # (ni, nj, nk)
    r_eff = win + rho_perp
    pads = np.empty(3, dtype=np.float64)
    t_lo, t_hi = -math.inf, math.inf
    for ax in range(3):
        row_perp = inv_lin[ax] - float(inv_lin[ax] @ u) * u
        pad_ax = r_eff * float(np.linalg.norm(row_perp)) + 1e-6
        pads[ax] = pad_ax
        lo_b = -pad_ax
        hi_b = float(n_ijk[ax] - 1) + pad_ax
        da = float(d_ijk[ax])
        if abs(da) <= 1e-15 * d_norm:
            if q0[ax] < lo_b or q0[ax] > hi_b:
                raise GuidePipelineError("Không có xương dưới vị trí khe (mask rỗng quanh cột)")
        else:
            t1 = (lo_b - q0[ax]) / da
            t2 = (hi_b - q0[ax]) / da
            t_lo = max(t_lo, min(t1, t2))
            t_hi = min(t_hi, max(t1, t2))
    if not (math.isfinite(t_lo) and math.isfinite(t_hi)) or t_lo > t_hi:
        raise GuidePipelineError("Không có xương dưới vị trí khe (mask rỗng quanh cột)")

    lo_idx = [0, 0, 0]
    hi_idx = [0, 0, 0]
    for ax in range(3):
        v1 = float(q0[ax] + t_lo * d_ijk[ax])
        v2 = float(q0[ax] + t_hi * d_ijk[ax])
        lo_idx[ax] = max(0, int(math.floor(min(v1, v2) - pads[ax])))
        hi_idx[ax] = min(n_ijk[ax] - 1, int(math.ceil(max(v1, v2) + pads[ax])))
        if lo_idx[ax] > hi_idx[ax]:
            raise GuidePipelineError("Không có xương dưới vị trí khe (mask rỗng quanh cột)")

    sub = m[lo_idx[2]:hi_idx[2] + 1, lo_idx[1]:hi_idx[1] + 1, lo_idx[0]:hi_idx[0] + 1]
    kji_local = np.argwhere(sub)
    if len(kji_local) == 0:
        raise GuidePipelineError("Không có xương dưới vị trí khe (mask rỗng quanh cột)")
    ijk = np.column_stack([
        kji_local[:, 2] + lo_idx[0],
        kji_local[:, 1] + lo_idx[1],
        kji_local[:, 0] + lo_idx[2],
    ]).astype(np.float64)
    pts = ijk @ lin.T + aff[:3, 3]
    rel = pts - cen
    q2 = np.column_stack([rel @ e1, rel @ e2])
    r_center = np.hypot(q2[:, 0], q2[:, 1])
    near = r_center <= win + 1e-12
    maybe = (~near) & (r_center <= win + rho_perp + 1e-12)
    if maybe.any():
        d_vox = _dist_points_to_convex_poly_2d(-q2[maybe], hull)
        near[maybe] = d_vox <= win + 1e-12
    if not near.any():
        raise GuidePipelineError("Không có xương dưới vị trí khe (mask rỗng quanh cột)")
    crest = float((rel[near] @ u).max())
    if include_voxel_half_extent:
        crest += 0.5 * float(np.sum(np.abs(lin.T @ u)))
    return crest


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
    implant_d = _finite_scalar(params.implant_diameter_mm, "implant_diameter_mm", allow_zero=False)
    implant_l = _finite_scalar(params.implant_length_mm, "implant_length_mm", allow_zero=False)
    axis = tuple(float(x) for x in -site.up_lps)
    platform = site.center_lps + float(crest_h) * site.up_lps
    plan = ImplantPlan("standard", implant_d, implant_l,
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
    return SleeveInput(plan, sleeve, seat, source="research_stepped_seat")


# --------------------------------------------------------------------------------------------------------------------
# A11-20: máng từ vị trí implant do bác sĩ đặt/kéo (ESTIMATED / RESEARCH ONLY, không ngụ ý duyệt)
# --------------------------------------------------------------------------------------------------------------------

POSE_LABEL = ("ESTIMATED / RESEARCH ONLY: máng dựng từ vị trí implant bác sĩ đặt/kéo trên ca thật; footprint, sleeve, crop IOS và ghép IOS-CBCT "
              "đều ước lượng, CHƯA được duyệt, KHÔNG dùng lâm sàng")


def run_guide_from_pose(vertices_lps: Any, faces: Any, *, platform_lps: Any, axis_lps: Any, diameter_mm: float, length_mm: float,
                        teeth_points_lps: Any, jaw: str, output_dir: Path, max_undercut_fraction: float = 0.5,
                        insertion_eps_mm: float = 0.05, spacing_mm: float = 0.23, site_params: Optional[ArchSiteParams] = None,
                        thin_opening: bool = True, iso_method: Optional[str] = None,
                        crop_preset_path: Optional[Path] = None, guide_preset_path: Optional[Path] = None,
                        saved_input: Optional[SleeveInput] = None,
                        catalog_review: Optional[CatalogReview] = None, kit: Optional[DrillKitSpec] = None,
                        teeth_faces: Any = None, reference_up_lps: Optional[Sequence[float]] = None,
                        reference_is_measured: bool = False,
                        prepare_only: bool = False) -> GuidePipelineResult | PreparedGuide:
    """Đường dựng máng từ pose implant của bác sĩ (``platform -> chóp`` = ``axis_lps``) + IOS ĐÃ ĐĂNG KÝ (LPS của CBCT) + điểm bề mặt răng CBCT.

    ``occlusal_axis`` (PCA) -> ``close_research_scan`` (cùng đường crop ``ios_crop``, quét độ sâu/pháp tuyến, nắp phẳng chỉ khi vòng cắt đơn giản và
    0 tự cắt thêm) -> ``site_from_pose`` + ``footprint_with_levels`` quanh pose -> sleeve theo trục implant -> ``run_guide_pipeline`` với mở hình thái
    (``thin_opening``). Hướng lắp = ``-up`` của mặt cắt thắng. Mọi cổng an toàn của ``guide_body`` (thân mỏng, khe hở, lỗ khoan, kín/một mảnh)
    và cổng undercut giữ nguyên; thất bại -> ``GuidePipelineError`` (không xuất STL)."""
    from time import perf_counter as clock

    t0 = clock()
    prm = site_params or default_arch_site_params()
    preset = load_guide_preset(guide_preset_path)
    shell_mm = float(preset.value("guide.thickness_mm")) + float(preset.value("guide.offset_mm"))
    try:
        implant_d = _finite_scalar(diameter_mm, "diameter_mm", allow_zero=False)
        implant_l = _finite_scalar(length_mm, "length_mm", allow_zero=False)
        if saved_input is not None or catalog_review is not None or kit is not None:
            if not isinstance(saved_input, SleeveInput) or not isinstance(saved_input.plan, ImplantPlan):
                raise GuidePipelineError("Thiếu pose và sleeve đã lưu")
            if catalog_review is None:
                raise GuidePipelineError("Thiếu đối chiếu catalog (catalog_review) khi dùng saved_input")
            sleeve = saved_input
            check_catalog_guide(catalog_review, (sleeve.plan,), (sleeve.sleeve,), kit)
            # Saved poses are already normalized. A changed pose requires
            # an explicit new selection before any IOS or CAD work.
            if (not np.array_equal(sleeve.plan.platform_lps, platform_lps) or
                    not np.array_equal(sleeve.plan.axis_lps, axis_lps) or
                    (implant_d, implant_l) != (sleeve.plan.diameter_mm, sleeve.plan.length_mm)):
                raise GuidePipelineError("Pose hoặc kích thước implant lệch plan đã lưu")
        orientation = check_jaw_orientation(
            jaw, [axis_lps], teeth_points_lps=teeth_points_lps,
            teeth_faces=teeth_faces, reference_up_lps=reference_up_lps,
            reference_is_measured=reference_is_measured,
        )
        _require_orientation(orientation)
        if orientation.occlusal_up_lps is None:
            raise GuidePipelineError("UNKNOWN — Thiếu điểm răng CBCT để kiểm hướng hàm")
        up = np.asarray(orientation.occlusal_up_lps)
        V, F = ios_close._check_input(vertices_lps, faces)
        _verify_open_ios_orientation(V, F, orientation.jaw, orientation.occlusal_up_lps, reference_up_lps)
        if saved_input is None:
            sleeve = sleeve_input_for_pose(platform_lps, axis_lps, implant_d, implant_l, V, prm, guide_preset_path)
        q_surface = axis_point_at_surface(platform_lps, axis_lps, V, prm)
        closure = close_research_scan(lambda u: site_from_pose(teeth_points_lps, prm, u, q_surface), up, V, F, shell_mm, prm,
                                      crop_preset_path=crop_preset_path)
    except (CatalogError, GuideError, FrameError, MeshError, ValueError, TypeError) as exc:
        raise GuidePipelineError(f"Chuẩn bị máng từ pose (khoảng hở UNKNOWN) — {exc}") from exc
    t_prep = clock() - t0
    settings = GuidePipelineSettings(jaw, max_undercut_fraction, insertion_eps_mm, spacing_mm, 1e-6, 1.0, thin_opening=thin_opening)
    meta = {
        "label_pose": POSE_LABEL, "pose_source": "doctor_placed_or_dragged", "pose_status": "ESTIMATED",
        "approval_implied": False,
        "arch_site": {"theta_deg": closure.site.theta_deg, "radius_mm": closure.site.radius_mm, "up_lps": closure.site.up_lps.tolist(),
                      "label": closure.site.label, "levels": closure.levels, "cap_h_mm": closure.cap_h},
        "crop_attempts": closure.attempts,
        "site_params": asdict(prm),
    }
    return run_guide_pipeline(
        V, F, footprint_points_lps=closure.footprint_points_lps, sleeves=(sleeve,), settings=settings, output_dir=output_dir,
        catalog_review=catalog_review, kit=kit,
        insertion_direction=tuple(-closure.site.up_lps), footprint_extension_mm=closure.extension_mm, iso_method=iso_method,
        prepared_scan=(closure.vertices, closure.faces, closure.report), teeth_points_lps=teeth_points_lps,
        teeth_faces=teeth_faces, reference_up_lps=reference_up_lps,
        reference_is_measured=reference_is_measured, extra_metadata=meta,
        extra_timings_s={"research_prepare": t_prep}, guide_preset_path=guide_preset_path, prepare_only=prepare_only,
    )
