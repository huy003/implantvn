"""Single-tooth drafts for Slicer. Only the UI thread should consume results.

Bind set_context to case and FDI changes, cancel to clearing the selection,
and close to module cleanup. Workers do not access MRML or ReviewGraph.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
from threading import Event, RLock
from typing import Any, Optional

import numpy as np

from ivn.seg_runner import check_cancelled
from ivn.tooth_isolate import ToothIsolation, ToothIsolationError, isolate_tooth, validate_target


def _finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ToothIsolationError(f"{field_name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ToothIsolationError(f"{field_name} must be finite (got NaN/Inf)")
    return out


def _has_bool_elements(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool):
            return True
        if obj.dtype == object:
            return any(_has_bool_elements(item) for item in obj.flat)
        return False
    if isinstance(obj, (str, bytes, bytearray)):
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_bool_elements(item) for item in obj)
    if hasattr(obj, "__len__") and hasattr(obj, "__getitem__"):
        try:
            return any(_has_bool_elements(obj[i]) for i in range(len(obj)))
        except Exception:  # noqa: BLE001
            return False
    return False


def _finite_vec3(value: Any, field_name: str) -> list:
    if (
        value is None
        or isinstance(value, (str, bytes, bytearray))
        or _has_bool_elements(value)
        or np.iscomplexobj(value)
    ):
        raise ToothIsolationError(f"{field_name} must be a finite 3-vector (booleans forbidden)")
    raw = np.asarray(value)
    if raw.dtype == np.dtype(bool):
        raise ToothIsolationError(f"{field_name} must not be boolean")
    if raw.dtype == object and any(_has_bool_elements(x) for x in raw.flat):
        raise ToothIsolationError(f"{field_name} must not contain booleans")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ToothIsolationError(f"{field_name} must be a finite 3-vector") from exc
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ToothIsolationError(f"{field_name} must be a finite 3-vector")
    return [float(arr[0]), float(arr[1]), float(arr[2])]


def _strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ToothIsolationError(f"{field_name} must be an integer")
    return int(value)


def tooth_measurements(tooth: ToothIsolation) -> dict:
    """JSON-compatible review metrics. A missing cervical waist stays null."""
    vol_mm3 = _finite_float(tooth.volume_mm3, "volume_mm3")
    mesh_vol_mm3 = _finite_float(tooth.mesh_volume_mm3, "mesh_volume_mm3")
    void_mm3 = _finite_float(tooth.enclosed_void_mm3, "enclosed_void_mm3")
    axis_lps = _finite_vec3(tooth.axis_lps, "axis_lps")
    apex_lps = _finite_vec3(tooth.apex_lps, "apex_lps")
    crown_tip_lps = _finite_vec3(tooth.crown_tip_lps, "crown_tip_lps")
    neck_lps = None if tooth.neck_lps is None else _finite_vec3(tooth.neck_lps, "neck_lps")
    out = dict(
        frame="CBCT_LPS", units="mm", target_fdi=_strict_int(tooth.target_fdi, "target_fdi"), jaw=tooth.jaw,
        status=tooth.status, review_status=tooth.review_status,
        requires_doctor_confirmation=bool(tooth.requires_doctor_confirmation),
        volume_mm3=vol_mm3, mesh_volume_mm3=mesh_vol_mm3,
        enclosed_void_mm3=void_mm3,
        axis_lps=axis_lps, apex_lps=apex_lps,
        crown_tip_lps=crown_tip_lps,
        neck_lps=neck_lps,
        neck_method=tooth.neck_method, mesh_method=tooth.mesh_method,
        n_components=_strict_int(tooth.n_components, "n_components"),
        euler_characteristic=_strict_int(tooth.euler_characteristic, "euler_characteristic"),
        self_intersections=(
            None if tooth.self_intersections is None else _strict_int(tooth.self_intersections, "self_intersections")
        ),
        warning_vi=("Ước lượng từ mask. Kiểm tra răng dính nhãn, FDI và trục. "
                    "Mốc cổ ước lượng theo tiếp xúc xương hoặc eo hình học. Cần bác sĩ xác nhận."),
    )
    try:
        json.dumps(out, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ToothIsolationError("Tooth measurements are not strict-JSON serializable") from exc
    return out


class ToothSegStep:
    """One live draft per selection, including when a previous runner ignores cancellation."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tooth")
        self._lock = RLock()
        self._context = None
        self._stop = Event()
        self._future: Optional[Future] = None
        self._result: Optional[ToothIsolation] = None
        self._closed = False

    def cancel(self) -> None:
        with self._lock:
            self._stop.set()
            self._result = None
            pending, self._future = self._future, None
            if pending is not None:
                pending.cancel()

    def set_context(self, case_id: str, target_fdi: int, jaw: str) -> None:
        """Invalidate even on an invalid new selection (e.g. a cleared FDI)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Tooth step is closed")
            try:
                if not isinstance(case_id, str) or not case_id.strip():
                    raise ToothIsolationError("A case identifier is required")
                context = (case_id, validate_target(target_fdi, jaw), jaw)
            except ToothIsolationError:
                self.cancel()
                self._context = None
                raise
            if self._context != context:
                self.cancel()
                self._context = context

    def submit(self, *, case_id: str, target_fdi: int, jaw: str, affine_lps_mm,
               seed_lps, labels=None, instances=None, instance_fdi=None,
               occlusal_direction_lps=None, runner_fn=None) -> Future:
        """Snapshot the grid and clicks before handing control back to Slicer."""
        with self._lock:
            self.set_context(case_id, target_fdi, jaw)
            self.cancel()
            stop = self._stop = Event()
            args = dict(
                labels=None if labels is None else np.array(labels, copy=True),
                instances=None if instances is None else np.array(instances, copy=True),
                instance_fdi=None if instance_fdi is None else dict(instance_fdi),
                affine_lps_mm=np.array(affine_lps_mm, copy=True),
                seed_lps=np.array(seed_lps, copy=True), target_fdi=target_fdi, jaw=jaw,
                occlusal_direction_lps=(None if occlusal_direction_lps is None
                                        else np.array(occlusal_direction_lps, copy=True)),
                runner_fn=runner_fn, cancel_requested=stop.is_set,
            )

            def work():
                tooth = isolate_tooth(**args)
                with self._lock:
                    # Each submission owns its event, even for A -> B -> A.
                    check_cancelled(stop.is_set)
                    self._result = tooth
                return tooth

            self._future = self._executor.submit(work)
            return self._future

    @property
    def result(self) -> Optional[ToothIsolation]:
        with self._lock:
            return self._result

    def measurements(self) -> Optional[dict]:
        with self._lock:
            return None if self._result is None else tooth_measurements(self._result)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ==================================================================================================
# V2-100 (BSP-M7): Read-Only Tamper-Proof Emergence & Margin-Line QC Summary (ReviewGraph immutable)
# ==================================================================================================
import json as _json_em
import math as _math_em
import re as _re_em_ui
import unicodedata as _unicodedata_ui
from typing import Any as _Any_em, Dict as _Dict_em, List as _List_em, Tuple as _Tuple_em

from ivn.bone_quality import (
    BoneQualityError as _BoneQualityError_ui,
    reject_quantitative_density as _reject_quantitative_density_ui,
)
from ivn.crown_bottom import CrownBottomError, EmergenceProfileQC
from ivn.margin_line import MarginLineContinuityQC, MarginLineError


class EmergenceMarginQCError(RuntimeError):
    """Lỗi xác thực tóm tắt QC emergence profile & đường hoàn tất margin (fail-closed, 0 PHI echo)."""


_UI_MAX_FINITE_MAGNITUDE = 1e30
_UI_EMERGENCE_FIELDS = frozenset(
    {
        "crown_id",
        "max_emergence_angle_deg_measured",
        "mean_emergence_angle_deg_measured",
        "max_emergence_angle_deg_threshold",
        "max_margin_gap_mm_measured",
        "rms_margin_gap_mm_measured",
        "max_margin_gap_mm_threshold",
        "cervical_collar_height_mm_measured",
        "min_cervical_collar_height_mm_threshold",
        "emergence_zone_height_mm",
        "n_margin_samples",
        "n_emergence_samples",
        "status",
        "passed",
        "failure_reasons",
        "measurement_label",
        "review_status",
        "requires_doctor_confirmation",
    }
)
_UI_MARGIN_FIELDS = frozenset(
    {
        "n_points",
        "perimeter_mm",
        "max_segment_length_mm_measured",
        "max_segment_length_mm_threshold",
        "max_curvature_inv_mm_measured",
        "mean_curvature_inv_mm_measured",
        "max_curvature_inv_mm_threshold",
        "min_loop_perimeter_mm_threshold",
        "max_vertical_step_mm_measured",
        "max_vertical_step_mm_threshold",
        "status",
        "passed",
        "failure_reasons",
        "measurement_label",
        "review_status",
        "requires_doctor_confirmation",
    }
)
_UI_EMERGENCE_REASONS = frozenset(
    {
        "emergence_angle_exceeds_max",
        "margin_gap_exceeds_max",
        "cervical_collar_height_below_min",
    }
)
_UI_MARGIN_REASONS = frozenset(
    {
        "segment_length_exceeds_max",
        "curvature_exceeds_max",
        "loop_perimeter_below_min",
        "vertical_step_exceeds_max",
    }
)

_UI_CAMEL_SPLIT_RE = _re_em_ui.compile(
    r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])"
)
_UI_PATH_OR_META_RE = _re_em_ui.compile(
    r"[/\\]|file:[/]{2,}|[~][/\\]|(?<!\w)[A-Za-z]:|\.\.|[@{}\[\]<>\"'`:;|=]"
)
_UI_DIGIT_STRIP_RE = _re_em_ui.compile(r"[_.\-\s()+,:;|/]+")
_UI_NINE_DIGITS_RE = _re_em_ui.compile(r"\d{9,}")
_UI_LATIN_FOLD_MAP = str.maketrans(
    {
        "\u0110": "D",
        "\u0111": "d",
        "\u0130": "I",
        "\u0131": "i",
        "\u0141": "L",
        "\u0142": "l",
        "\u00d8": "O",
        "\u00f8": "o",
        "\u00df": "ss",
        "\u017f": "s",
    }
)
_UI_SUBSTR_PHI_F06_RE = _re_em_ui.compile(
    r"patientname|patientid|otherpatientnames|dateofbirth|birthdate|patientsex|patientage"
    r"|accessionnumber|accession|studyid|studyinstanceuid|seriesinstanceuid|sopinstanceuid"
    r"|referringphysician|institutionname"
    r"|benhnhan|ngaysinh|sodienthoai|diachi|hoten|cccd|cmnd|mrn|ssn"
    r"|hounsfield|lekholm|misch|zarb|gr[ae]y|density|trabec|mineral|calibrat",
    _re_em_ui.IGNORECASE,
)
_UI_FORBIDDEN_LITERALS = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "true", "false", "null", "none"}
)
_UI_PHI_MARKER_RE = _re_em_ui.compile(
    r"(?:^|[\W_])(?:"
    r"patient(?:[\s_-]*(?:name|id|ref|code|info|dob|mrn|ssn|phone|email|addr|address))?"
    r"|first[\s_-]*name|last[\s_-]*name|full[\s_-]*name|given[\s_-]*name|family[\s_-]*name|surname"
    r"|accession(?:[\s_-]*number)?|study[\s_-]*id|study[\s_-]*instance[\s_-]*uid|series[\s_-]*instance[\s_-]*uid"
    r"|dob|date[\s_-]*of[\s_-]*birth|birth[\s_-]*date|birthday|birth"
    r"|mrn|ssn|cccd|cmnd|passport|national[\s_-]*id|insurance[\s_-]*id"
    r"|phone|mobile|tel|telephone|email|e[\s_-]*mail|address"
    r"|benh[\s_-]*nhan|ho[\s_-]*ten|ngay[\s_-]*sinh|so[\s_-]*dien[\s_-]*thoai|dia[\s_-]*chi|bn"
    r")(?:$|[\W_])"
    r"|(?:^|[\W_0-9]|[a-z])dob(?=\d|[\W_]|$)",
    _re_em_ui.IGNORECASE,
)
_UI_PHI_DELIM_RE = _re_em_ui.compile(
    r"(?:"
    r"patient(?:name|id)?|firstname|lastname|fullname|birthdate|dateofbirth|birth"
    r"|accession(?:number)?|study(?:instanceuid|id)?|series(?:instanceuid)?"
    r"|benhnhan|hoten|ngaysinh|sodienthoai|diachi|mrn|ssn|cccd|cmnd|dob|bn|name|email|phone|tel"
    r")[\"']?\s*[:=]",
    _re_em_ui.IGNORECASE,
)
_UI_F06_DENSITY_CI_RE = _re_em_ui.compile(
    r"(?:^|[\W_])(?:"
    r"h[\s._-]*u\.?|g[\s._-]*v\.?|bmd|cort(?:ical)?|trabec(?:ular)?|mineral|calibrat(?:ed|ion)?"
    r"|hounsfield|misch|lekholm|zarb|gr[ae]y(?:[\s._-]*values?)?|density|d[\s._-]*[1-4]"
    r")(?:$|[\W_])"
    r"|\d+[\s._-]*(?:hu|gv)(?:$|[\W_])"
    r"|(?:^|[\W_])(?:hu|gv)[\s._-]*\d+"
    r"|(?:hu|gv)\d{2,}(?:$|[\W_])"
    r"|[A-Za-z]+d[1-4](?:$|[\W_])",
    _re_em_ui.IGNORECASE,
)
_UI_F06_DENSITY_CS_RE = _re_em_ui.compile(
    r"(?<=[a-z])(?:HU|GV|Hu|Gv)(?:$|[\W_\d])"
    r"|(?<=[A-Z]{2})(?:HU|GV|hu|gv|Hu|Gv)(?:$|[\W_\d])"
    r"|(?<=[A-Z]{2})d[\s._-]*[1-4](?:$|[\W_])"
)
_UI_PHI_CS_RE = _re_em_ui.compile(r"(?<=[A-Z])BN(?=\d|[\W_]|$)")


def _ui_fold_crown_id_unicode(raw: str) -> str:
    """Xác thực ký tự Latin/tiếng Việt in được (chặn Cc/Cf/bidi/homoglyph ngoài Latin) và gấp về ASCII để quét PHI/F06."""
    for ch in raw:
        cat = _unicodedata_ui.category(ch)
        if cat in ("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp") or ord(ch) < 32 or ord(ch) == 127:
            raise EmergenceMarginQCError("crown_id chứa ký tự điều khiển, ẩn hoặc định dạng bị cấm")
        if ch.isspace() and ch != " ":
            raise EmergenceMarginQCError("crown_id chứa ký tự khoảng trắng không hợp lệ")
        if ord(ch) > 126:
            if cat == "Mn":
                if not (0x0300 <= ord(ch) <= 0x036F):
                    raise EmergenceMarginQCError("crown_id chứa dấu tổ hợp ngoài phạm vi Latin")
                continue
            cname = _unicodedata_ui.name(ch, "")
            if (
                not cat.startswith("L")
                or "LATIN" not in cname
                or "FULLWIDTH" in cname
                or "HALFWIDTH" in cname
                or _unicodedata_ui.normalize("NFKC", ch) != _unicodedata_ui.normalize("NFC", ch)
            ):
                raise EmergenceMarginQCError("crown_id chứa ký tự ngoài bảng chữ cái Latin/ASCII bị cấm")
    nfkd = _unicodedata_ui.normalize("NFKD", raw)
    stripped = "".join(ch for ch in nfkd if _unicodedata_ui.category(ch) != "Mn")
    folded = stripped.translate(_UI_LATIN_FOLD_MAP)
    if not folded.isascii():
        raise EmergenceMarginQCError("crown_id chứa ký tự không chuyển chuẩn hóa được sang Latin/ASCII")
    return folded


def _ui_validate_crown_id(crown_id: _Any_em) -> Optional[str]:
    if crown_id is None:
        return None
    if type(crown_id) is not str:
        raise EmergenceMarginQCError("crown_id phải là chuỗi str thuần")
    if not crown_id or crown_id != crown_id.strip() or len(crown_id) > 64:
        raise EmergenceMarginQCError("crown_id rỗng, có khoảng trắng đầu/cuối hoặc vượt 64 ký tự")
    folded = _ui_fold_crown_id_unicode(crown_id)
    if folded.lower() in _UI_FORBIDDEN_LITERALS:
        raise EmergenceMarginQCError("crown_id không được là từ khóa đặc biệt")
    compact = _UI_DIGIT_STRIP_RE.sub("", folded)
    if _UI_NINE_DIGITS_RE.search(compact) is not None:
        raise EmergenceMarginQCError("crown_id chứa chuỗi >= 9 chữ số nghi ngờ PII/PHI")
    split_norm = _UI_CAMEL_SPLIT_RE.sub(" ", folded)
    if (
        _UI_SUBSTR_PHI_F06_RE.search(folded) is not None
        or _UI_SUBSTR_PHI_F06_RE.search(compact) is not None
        or _UI_PHI_DELIM_RE.search(folded) is not None
        or _UI_PHI_MARKER_RE.search(folded) is not None
        or _UI_PHI_MARKER_RE.search(split_norm) is not None
        or _UI_PHI_CS_RE.search(folded) is not None
    ):
        raise EmergenceMarginQCError("crown_id chứa dấu hiệu định danh bệnh nhân hoặc từ khóa bị cấm (PHI/F06)")
    if (
        _UI_F06_DENSITY_CI_RE.search(folded) is not None
        or _UI_F06_DENSITY_CI_RE.search(split_norm) is not None
        or _UI_F06_DENSITY_CS_RE.search(folded) is not None
    ):
        raise EmergenceMarginQCError("crown_id chứa từ khóa mật độ xương định lượng bị cấm (F06)")
    if _UI_PATH_OR_META_RE.search(folded) is not None:
        raise EmergenceMarginQCError("crown_id chứa ký tự đường dẫn, email hoặc siêu ký tự bị cấm")
    try:
        _reject_quantitative_density_ui(crown_id)
        _reject_quantitative_density_ui(folded)
        _reject_quantitative_density_ui(split_norm)
    except _BoneQualityError_ui:
        raise EmergenceMarginQCError("crown_id chứa từ khóa mật độ xương định lượng bị cấm (F06)") from None
    return crown_id


def _ui_req_float(val: _Any_em, name: str) -> float:
    if type(val) is not float or not _math_em.isfinite(val) or abs(val) > _UI_MAX_FINITE_MAGNITUDE:
        raise EmergenceMarginQCError(f"{name}: phải là float hữu hạn thuần")
    return val


def _ui_req_int(val: _Any_em, name: str) -> int:
    if type(val) is not int or val < 0 or val > 10_000_000:
        raise EmergenceMarginQCError(f"{name}: phải là int thuần trong phạm vi hợp lệ")
    return val


def _ui_verify_emergence_qc(obj: _Any_em) -> _Tuple_em[_Dict_em[str, _Any_em], bool, _List_em[str], Optional[str]]:
    if type(obj) is not EmergenceProfileQC:
        raise EmergenceMarginQCError("emergence_qc phải có đúng kiểu EmergenceProfileQC")
    inst_dict = object.__getattribute__(obj, "__dict__")
    if (
        "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict.keys())
        or set(inst_dict.keys()) != _UI_EMERGENCE_FIELDS
    ):
        raise EmergenceMarginQCError("emergence_qc bị giả mạo thuộc tính, khóa không phải str thuần hoặc ghi đè validate")
    try:
        EmergenceProfileQC.validate(obj)
    except CrownBottomError:
        raise EmergenceMarginQCError("emergence_qc không vượt qua kiểm định nội tại") from None

    cid = _ui_validate_crown_id(inst_dict["crown_id"])
    max_em = _ui_req_float(inst_dict["max_emergence_angle_deg_measured"], "max_emergence_angle_deg_measured")
    mean_em = _ui_req_float(inst_dict["mean_emergence_angle_deg_measured"], "mean_emergence_angle_deg_measured")
    max_em_thr = _ui_req_float(inst_dict["max_emergence_angle_deg_threshold"], "max_emergence_angle_deg_threshold")
    max_gap = _ui_req_float(inst_dict["max_margin_gap_mm_measured"], "max_margin_gap_mm_measured")
    rms_gap = _ui_req_float(inst_dict["rms_margin_gap_mm_measured"], "rms_margin_gap_mm_measured")
    max_gap_thr = _ui_req_float(inst_dict["max_margin_gap_mm_threshold"], "max_margin_gap_mm_threshold")
    collar_h = _ui_req_float(inst_dict["cervical_collar_height_mm_measured"], "cervical_collar_height_mm_measured")
    min_collar_thr = _ui_req_float(
        inst_dict["min_cervical_collar_height_mm_threshold"], "min_cervical_collar_height_mm_threshold"
    )
    zone_h = _ui_req_float(inst_dict["emergence_zone_height_mm"], "emergence_zone_height_mm")
    n_m = _ui_req_int(inst_dict["n_margin_samples"], "n_margin_samples")
    n_e = _ui_req_int(inst_dict["n_emergence_samples"], "n_emergence_samples")

    if not (0.0 <= max_em <= 90.0 and 0.0 <= mean_em <= max_em + 1e-9 and 0.0 < max_em_thr < 90.0):
        raise EmergenceMarginQCError("Số đo góc emergence trong emergence_qc không nhất quán")
    if max_gap < 0.0 or rms_gap < 0.0 or rms_gap > max_gap + 1e-9 or max_gap_thr <= 0.0:
        raise EmergenceMarginQCError("Số đo khe hở margin trong emergence_qc không nhất quán")
    if collar_h < 0.0 or min_collar_thr < 0.0 or zone_h <= 0.0 or n_m < 6 or n_e < 3:
        raise EmergenceMarginQCError("Số đo cổ răng hoặc số mẫu trong emergence_qc không nhất quán")

    reasons = inst_dict["failure_reasons"]
    if type(reasons) is not tuple:
        raise EmergenceMarginQCError("failure_reasons của emergence_qc phải là tuple")
    for r in reasons:
        if type(r) is not str or r not in _UI_EMERGENCE_REASONS:
            raise EmergenceMarginQCError("failure_reasons của emergence_qc chứa mã bị cấm")

    exp_reasons: _List_em[str] = []
    if max_em > max_em_thr:
        exp_reasons.append("emergence_angle_exceeds_max")
    if max_gap > max_gap_thr:
        exp_reasons.append("margin_gap_exceeds_max")
    if collar_h < min_collar_thr:
        exp_reasons.append("cervical_collar_height_below_min")
    exp_passed = len(exp_reasons) == 0
    exp_status = "PASS" if exp_passed else "FAIL"
    if (
        reasons != tuple(exp_reasons)
        or inst_dict["passed"] is not exp_passed
        or type(inst_dict["status"]) is not str
        or inst_dict["status"] != exp_status
    ):
        raise EmergenceMarginQCError("Trạng thái PASS/FAIL của emergence_qc mâu thuẫn với số đo")
    if (
        type(inst_dict["measurement_label"]) is not str
        or inst_dict["measurement_label"] != "ESTIMATED"
        or type(inst_dict["review_status"]) is not str
        or inst_dict["review_status"] != "draft_ai"
        or inst_dict["requires_doctor_confirmation"] is not True
    ):
        raise EmergenceMarginQCError("Nhãn an toàn lâm sàng của emergence_qc bị giả mạo")

    summary_dict: _Dict_em[str, _Any_em] = {
        "crown_id": cid,
        "max_emergence_angle_deg_measured": max_em,
        "mean_emergence_angle_deg_measured": mean_em,
        "max_emergence_angle_deg_threshold": max_em_thr,
        "max_margin_gap_mm_measured": max_gap,
        "rms_margin_gap_mm_measured": rms_gap,
        "max_margin_gap_mm_threshold": max_gap_thr,
        "cervical_collar_height_mm_measured": collar_h,
        "min_cervical_collar_height_mm_threshold": min_collar_thr,
        "emergence_zone_height_mm": zone_h,
        "n_margin_samples": n_m,
        "n_emergence_samples": n_e,
        "status": exp_status,
        "passed": exp_passed,
        "failure_reasons": list(exp_reasons),
        "measurement_label": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
    }
    return summary_dict, exp_passed, exp_reasons, cid


def _ui_verify_margin_qc(obj: _Any_em) -> _Tuple_em[_Dict_em[str, _Any_em], bool, _List_em[str]]:
    if type(obj) is not MarginLineContinuityQC:
        raise EmergenceMarginQCError("margin_qc phải có đúng kiểu MarginLineContinuityQC")
    inst_dict = object.__getattribute__(obj, "__dict__")
    if (
        "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict.keys())
        or set(inst_dict.keys()) != _UI_MARGIN_FIELDS
    ):
        raise EmergenceMarginQCError("margin_qc bị giả mạo thuộc tính, khóa không phải str thuần hoặc ghi đè validate")
    try:
        MarginLineContinuityQC.validate(obj)
    except MarginLineError:
        raise EmergenceMarginQCError("margin_qc không vượt qua kiểm định nội tại") from None

    n_pts = _ui_req_int(inst_dict["n_points"], "n_points")
    perim = _ui_req_float(inst_dict["perimeter_mm"], "perimeter_mm")
    max_seg = _ui_req_float(inst_dict["max_segment_length_mm_measured"], "max_segment_length_mm_measured")
    max_seg_thr = _ui_req_float(inst_dict["max_segment_length_mm_threshold"], "max_segment_length_mm_threshold")
    max_kap = _ui_req_float(inst_dict["max_curvature_inv_mm_measured"], "max_curvature_inv_mm_measured")
    mean_kap = _ui_req_float(inst_dict["mean_curvature_inv_mm_measured"], "mean_curvature_inv_mm_measured")
    max_kap_thr = _ui_req_float(inst_dict["max_curvature_inv_mm_threshold"], "max_curvature_inv_mm_threshold")
    min_perim_thr = _ui_req_float(inst_dict["min_loop_perimeter_mm_threshold"], "min_loop_perimeter_mm_threshold")
    max_vstep = _ui_req_float(inst_dict["max_vertical_step_mm_measured"], "max_vertical_step_mm_measured")
    max_vstep_thr = _ui_req_float(inst_dict["max_vertical_step_mm_threshold"], "max_vertical_step_mm_threshold")

    if n_pts < 3 or perim <= 0.0 or max_seg <= 0.0:
        raise EmergenceMarginQCError("Số đo vòng margin trong margin_qc không hợp lệ")
    if max_seg > 0.5 * perim + max(1e-9, 1e-9 * perim) or perim > float(n_pts) * max_seg + max(1e-9, 1e-9 * perim):
        raise EmergenceMarginQCError("Quan hệ chu vi và độ dài đoạn trong margin_qc vi phạm bất đẳng thức tam giác hoặc mâu thuẫn")
    if max_vstep < 0.0 or max_vstep > max_seg + max(1e-9, 1e-9 * max_seg):
        raise EmergenceMarginQCError("Bước nhảy trục nhai vượt quá độ dài đoạn trong margin_qc")
    if max_kap < 0.0 or mean_kap < 0.0 or mean_kap > max_kap + max(1e-9, 1e-9 * max_kap):
        raise EmergenceMarginQCError("Độ cong Menger trong margin_qc mâu thuẫn")
    if max_seg_thr <= 0.0 or max_kap_thr <= 0.0 or min_perim_thr <= 0.0 or max_vstep_thr < 0.0:
        raise EmergenceMarginQCError("Ngưỡng đánh giá trong margin_qc không hợp lệ")

    reasons = inst_dict["failure_reasons"]
    if type(reasons) is not tuple:
        raise EmergenceMarginQCError("failure_reasons của margin_qc phải là tuple")
    for r in reasons:
        if type(r) is not str or r not in _UI_MARGIN_REASONS:
            raise EmergenceMarginQCError("failure_reasons của margin_qc chứa mã bị cấm")

    exp_reasons: _List_em[str] = []
    if max_seg > max_seg_thr:
        exp_reasons.append("segment_length_exceeds_max")
    if max_kap > max_kap_thr:
        exp_reasons.append("curvature_exceeds_max")
    if perim < min_perim_thr:
        exp_reasons.append("loop_perimeter_below_min")
    if max_vstep > max_vstep_thr:
        exp_reasons.append("vertical_step_exceeds_max")
    exp_passed = len(exp_reasons) == 0
    exp_status = "PASS" if exp_passed else "FAIL"
    if (
        reasons != tuple(exp_reasons)
        or inst_dict["passed"] is not exp_passed
        or type(inst_dict["status"]) is not str
        or inst_dict["status"] != exp_status
    ):
        raise EmergenceMarginQCError("Trạng thái PASS/FAIL của margin_qc mâu thuẫn với số đo")
    if (
        type(inst_dict["measurement_label"]) is not str
        or inst_dict["measurement_label"] != "ESTIMATED"
        or type(inst_dict["review_status"]) is not str
        or inst_dict["review_status"] != "draft_ai"
        or inst_dict["requires_doctor_confirmation"] is not True
    ):
        raise EmergenceMarginQCError("Nhãn an toàn lâm sàng của margin_qc bị giả mạo")

    summary_dict: _Dict_em[str, _Any_em] = {
        "n_points": n_pts,
        "perimeter_mm": perim,
        "max_segment_length_mm_measured": max_seg,
        "max_segment_length_mm_threshold": max_seg_thr,
        "max_curvature_inv_mm_measured": max_kap,
        "mean_curvature_inv_mm_measured": mean_kap,
        "max_curvature_inv_mm_threshold": max_kap_thr,
        "min_loop_perimeter_mm_threshold": min_perim_thr,
        "max_vertical_step_mm_measured": max_vstep,
        "max_vertical_step_mm_threshold": max_vstep_thr,
        "status": exp_status,
        "passed": exp_passed,
        "failure_reasons": list(exp_reasons),
        "measurement_label": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
    }
    return summary_dict, exp_passed, exp_reasons


def emergence_and_margin_qc_summary(
    emergence_qc: Optional[EmergenceProfileQC] = None,
    margin_qc: Optional[MarginLineContinuityQC] = None,
) -> _Dict_em[str, _Any_em]:
    """Tổng hợp QC emergence profile & đường hoàn tất margin chỉ-đọc, chống giả mạo và 0 PHI.

    KHÔNG thay đổi ReviewGraph/WorkflowGate; bắt buộc xác thực lớp gốc (không chấp nhận lớp con,
    thuộc tính bổ sung, ghi đè validate, PHI/F06/PII, hay trạng thái PASS/FAIL mâu thuẫn số đo).
    """
    em_dict: Optional[_Dict_em[str, _Any_em]] = None
    ml_dict: Optional[_Dict_em[str, _Any_em]] = None
    combined_reasons: _List_em[str] = []
    cid: Optional[str] = None
    statuses: _List_em[bool] = []

    if emergence_qc is not None:
        em_dict, em_passed, em_reasons, cid = _ui_verify_emergence_qc(emergence_qc)
        statuses.append(em_passed)
        combined_reasons.extend(em_reasons)

    if margin_qc is not None:
        ml_dict, ml_passed, ml_reasons = _ui_verify_margin_qc(margin_qc)
        statuses.append(ml_passed)
        combined_reasons.extend(ml_reasons)

    if not statuses:
        overall_status = "UNKNOWN"
        overall_passed = False
    elif all(statuses):
        overall_status = "PASS"
        overall_passed = True
    else:
        overall_status = "FAIL"
        overall_passed = False

    payload: _Dict_em[str, _Any_em] = {
        "frame": "CBCT_LPS",
        "units": "mm",
        "crown_id": cid,
        "overall_status": overall_status,
        "passed": overall_passed,
        "failure_reasons": combined_reasons,
        "emergence_qc": em_dict,
        "margin_qc": ml_dict,
        "label": "ESTIMATED",
        "measurement_label": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "not_for_clinical_use": True,
    }
    try:
        _json_em.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise EmergenceMarginQCError("Kết quả tóm tắt QC không thể tuần tự hóa JSON sạch (allow_nan=False)") from exc
    return payload
