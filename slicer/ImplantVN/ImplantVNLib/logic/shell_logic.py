"""Session coordinator for ImplantVN Slicer shell, importable without Qt.

Delegates all calculations and state rules to ``ivn.*`` and ``logic/*``.
Zero geometry, decision, or cost calculations are implemented here.
"""
from __future__ import annotations

import html
import math
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ivn.cost import CostError, load_price_catalog, present_options
from ivn.report_guard import guard as report_guard_text

from .env_check import EnvCheckResult, run_env_check
from .layers import LayerManager, LayerState
from .reslice import ReslicePlanes, compute_reslice_matrices
from .workflow_gate import CLINICAL_DISCLAIMER_VI, STEPS, StepStatus, WorkflowGate, WorkflowGateError, is_ai_actor


WORKFLOW_MODES = ("audit", "demo")
DEMO_MODE_BADGE_VI = "NHÁP / NGHIÊN CỨU — CHƯA DUYỆT"
DRAFT_REPORT_STAMP_VI = "BẢN NHÁP TRẢI NGHIỆM — CHƯA DUYỆT — GIÁ: CHƯA ĐỊNH (UNKNOWN)"
EXPORT_BLOCKED_DEMO_VI = (
    "Chế độ Trải nghiệm: xuất PDF/XNav chính thức vẫn cần duyệt đủ chuỗi 9 bước "
    "(chuyển sang 'Kiểm định chặt' để rà soát và duyệt)."
)


def _draft_measurement_items(bundle: Any, pose: Any) -> List[Dict[str, str]]:
    import numpy as np

    from ivn.geom.batch import surface_containment_ratio
    from ivn.geom.geometry import GeometryError, Implant, LabelMap, clearance_to_structure

    from .implant_edit import EditContext

    vol = EditContext.from_bundle(bundle, (), preview_only=True).volume
    implant = Implant(pose.platform_lps, pose.apex_lps, pose.diameter_mm)
    lower = bundle.pathway == "mandible"
    measures = (
        ("mandibular_canal", "Khoảng cách tới ống thần kinh") if lower else ("maxillary_sinus", "Khoảng cách tới xoang"),
        ("adjacent_roots", "Khoảng cách tới chân răng kề"),
        ("mandible" if lower else "maxilla_skull", "Bề mặt trụ nằm trong xương"),
    )
    items = []
    for key, label in measures:
        mask = bundle.masks.get(key)
        value = "UNKNOWN (thiếu phân đoạn)"
        if mask is not None:
            try:
                data = np.asarray(mask, dtype=bool)
                if not data.any():
                    raise GeometryError("phân đoạn rỗng")
                structure = LabelMap(data, vol.affine)
                if key in ("mandible", "maxilla_skull"):
                    ratio = surface_containment_ratio(structure, vol, implant)
                    value = f"{ratio:.1%} (ước lượng)"
                    if ratio < 1.0:
                        value += " — có điểm bề mặt trụ ngoài mask xương"
                else:
                    # Chỉ đọc số đo hình học thô. Không sử dụng số sau ngân sách sai số.
                    measured = clearance_to_structure(implant, structure, vol, error_budget_mm=0.0, structure_name=key)
                    value = f"{measured['value_mm']:.2f} mm (cận dưới trích từ mask)"
                    if measured["collision"]:
                        value += " — CẢNH BÁO: implant giao với mask cấu trúc"
                    elif measured["contact_within_discretization"]:
                        value += " — CẢNH BÁO: trong giới hạn phân giải voxel"
            except GeometryError as exc:
                value = f"UNKNOWN ({exc})"
        items.append({"label": label, "value": value})
    return items


def _draft_drill_protocol_section(
    session: Any,
    pose: Any,
    *,
    drilling_sequence: Any = None,
    drill_protocol_inputs: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Resolve draft drill protocol table for ``export_draft_report``.

    Enforces one uniform gate across all three sources (auto-lookup, explicit
    ``drilling_sequence``, explicit ``drill_protocol_inputs``): simulated kits are
    allowed ONLY when ``demo_mode=True``, ``data_kind == REAL_ANONYMIZED_CBCT``,
    and ``case_key in ("real_lower", "real_upper")``.
    """
    from ivn.catalog import CatalogError
    from ivn.guide import GuideError
    from ivn.reg import RegistrationError
    from ivn.report_data import (
        DRILL_CODE_CONFLICT,
        DRILL_CODE_INVALID_KIT,
        DRILL_CODE_MISSING_KIT,
        DRILL_CODE_POSE_MISMATCH,
        build_drill_protocol_section,
        is_simulated_kit,
        resolve_drill_protocol_section,
    )

    from .real_plan import _plan_matches_pose, _validate_sequence_for_pose, _verify_real_catalog_match
    from .real_sample import REAL_DATA_KIND, is_real_key
    from .real_unlock import real_catalog_status

    fdi = session.real_fdi_confirmed
    b = session.demo_bundle
    sim_allowed = (
        bool(session.demo_mode)
        and bool(session.is_real_case())
        and not bool(session.is_clinic_case())
        and is_real_key(getattr(b, "case_key", None))
        and getattr(b, "data_kind", None) == REAL_DATA_KIND
    )

    if drilling_sequence is not None and drill_protocol_inputs is not None:
        return build_drill_protocol_section(
            None,
            status_code=DRILL_CODE_CONFLICT,
            site_fdi=fdi,
        )

    if drilling_sequence is not None:
        sim = is_simulated_kit(getattr(drilling_sequence, "kit", None))
        if sim and not sim_allowed:
            return build_drill_protocol_section(
                None,
                status_code=DRILL_CODE_MISSING_KIT,
                site_fdi=fdi,
            )
        err = _validate_sequence_for_pose(
            pose,
            drilling_sequence,
            allow_uncataloged_pose=(sim and sim_allowed),
        )
        if err is not None:
            code = (
                DRILL_CODE_POSE_MISMATCH
                if ("vị trí" in err or "catalog_ref" in err)
                else DRILL_CODE_INVALID_KIT
            )
            return build_drill_protocol_section(None, status_code=code, site_fdi=fdi)
        if not (sim and sim_allowed):
            cat_err = _verify_real_catalog_match(pose, drilling_sequence)
            if cat_err is not None:
                cat_items, status_err = real_catalog_status()
                code = DRILL_CODE_MISSING_KIT if (status_err or not cat_items or "Thiếu" in cat_err) else DRILL_CODE_INVALID_KIT
                return build_drill_protocol_section(None, status_code=code, site_fdi=fdi)
        return build_drill_protocol_section(drilling_sequence, site_fdi=fdi)

    if drill_protocol_inputs is not None:
        if not isinstance(drill_protocol_inputs, (tuple, list)) or len(drill_protocol_inputs) != 4:
            return build_drill_protocol_section(
                None,
                status_code=DRILL_CODE_MISSING_KIT,
                site_fdi=fdi,
            )
        plan, sleeve, kit, review = drill_protocol_inputs
        if kit is None or plan is None or sleeve is None or review is None:
            return build_drill_protocol_section(
                None,
                status_code=DRILL_CODE_MISSING_KIT,
                site_fdi=fdi,
            )
        sim = is_simulated_kit(kit)
        if sim and not sim_allowed:
            return build_drill_protocol_section(
                None,
                status_code=DRILL_CODE_MISSING_KIT,
                site_fdi=fdi,
            )
        err = _plan_matches_pose(pose, plan, allow_uncataloged_pose=(sim and sim_allowed))
        if err is not None:
            return build_drill_protocol_section(
                None,
                status_code=DRILL_CODE_INVALID_KIT,
                site_fdi=fdi,
            )
        if not (sim and sim_allowed):
            from ivn.drill_protocol import build_drilling_sequence

            try:
                built_seq = build_drilling_sequence(plan, sleeve, kit, review)
            except (GuideError, CatalogError, TypeError, ValueError):
                return build_drill_protocol_section(
                    None,
                    status_code=DRILL_CODE_INVALID_KIT,
                    site_fdi=fdi,
                )
            cat_err = _verify_real_catalog_match(pose, built_seq)
            if cat_err is not None:
                cat_items, status_err = real_catalog_status()
                code = DRILL_CODE_MISSING_KIT if (status_err or not cat_items or "Thiếu" in cat_err) else DRILL_CODE_INVALID_KIT
                return build_drill_protocol_section(None, status_code=code, site_fdi=fdi)
            return build_drill_protocol_section(built_seq, site_fdi=fdi)
        sec = resolve_drill_protocol_section(plan, sleeve, kit, review, site_fdi=fdi)
        if not sec.get("blocked") and sec.get("status_code") == "SIMULATED_KIT" and not sim_allowed:
            return build_drill_protocol_section(
                None,
                status_code=DRILL_CODE_MISSING_KIT,
                site_fdi=fdi,
            )
        return sec

    if not sim_allowed:
        return build_drill_protocol_section(
            None,
            status_code=DRILL_CODE_MISSING_KIT,
            site_fdi=fdi,
        )

    try:
        from . import guide_export_step, reg_step

        jaw = {"mandible": "lower", "maxilla": "upper"}.get(getattr(b, "pathway", None))
        if jaw is None:
            raise GuideError("Chưa xác định hàm trên hay hàm dưới.")
        teeth, _normals, _info = reg_step.teeth_target_from_bundle(b, reg_step.load_registration_preset())
        demo_plan, sleeve, kit, review, _opening = guide_export_step.simulated_drill_inputs(
            pose.to_plan(), teeth, jaw
        )
    except (GuideError, CatalogError, RegistrationError, ValueError, KeyError, RuntimeError, TypeError):
        return build_drill_protocol_section(
            None,
            status_code=DRILL_CODE_MISSING_KIT,
            site_fdi=fdi,
        )
    return resolve_drill_protocol_section(demo_plan, sleeve, kit, review, site_fdi=fdi)


_IMPLANT_DIM_RE = re.compile(r"\bD\d+(?:\.\d+)?\s*[×x]\s*L\d+(?:\.\d+)?\s*mm\b")


def _strip_implant_dims(obj: Any, *, _depth: int = 0) -> Any:
    if _depth > 40:
        raise WorkflowGateError("Nội dung PDF nháp lồng nhau quá sâu")
    if type(obj) is str:
        return _IMPLANT_DIM_RE.sub("", obj)
    if type(obj) is dict:
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if type(k) is not str:
                raise WorkflowGateError("Vi phạm F06 / kiểu dữ liệu trong nội dung PDF nháp: khóa phải là str thuần")
            out[k] = _strip_implant_dims(v, _depth=_depth + 1)
        return out
    if type(obj) is list:
        return [_strip_implant_dims(v, _depth=_depth + 1) for v in obj]
    if type(obj) is tuple:
        return tuple(_strip_implant_dims(v, _depth=_depth + 1) for v in obj)
    if obj is None or type(obj) in (bool, int):
        return obj
    if type(obj) is float:
        if not math.isfinite(obj):
            raise WorkflowGateError("Nội dung PDF nháp chứa giá trị số thực không hữu hạn")
        return obj
    raise WorkflowGateError(
        "Vi phạm F06 / kiểu dữ liệu trong nội dung PDF nháp: chỉ chấp nhận str/số thuần (từ chối lớp con str hoặc đối tượng lạ)"
    )


def _render_draft_pdf(sections: List[Dict[str, Any]], case_id: str, target: Path) -> Path:
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density
    from ivn.report_pdf import _coerce_pdf_text, _reject_phi_in_sections, render_sections_pdf

    _reject_phi_in_sections(sections, case_id)
    if type(case_id) is not str:
        raise WorkflowGateError("Vi phạm F06 / kiểu dữ liệu trong nội dung PDF nháp: case_id phải là str thuần")
    stripped_payload = _strip_implant_dims({"case_id": case_id, "sections": sections})
    try:
        reject_quantitative_density(
            stripped_payload,
            _path="draft_pdf",
        )
    except BoneQualityError:
        raise WorkflowGateError(
            "Vi phạm F06 trong nội dung PDF nháp: phát hiện thuật ngữ mật độ xương định lượng (HU/Misch D1–D4) bị cấm"
        ) from None

    try:
        import qt
    except ImportError:
        qt = None
    if qt is None or not (hasattr(qt, "QPrinter") and hasattr(qt, "QTextDocument") and hasattr(qt, "QFont")):
        return render_sections_pdf(sections, case_id, target, allow_fallback=True)

    case_id_text = _coerce_pdf_text(case_id, path="case_id")

    # QPrinter có sẵn trong Slicer 5.8.1, kể cả khi chưa cài matplotlib.
    escape = html.escape
    txt = _coerce_pdf_text
    markup = ['<meta charset="utf-8"><h1 style="margin:0">DIBIX Studio · Báo cáo ca mẫu</h1>']
    for section in sections:
        markup.append(f'<h2 style="margin:10px 0 4px">{escape(txt(section["title"]))}</h2>')
        for note in section.get("notes", ()):
            markup.append(f'<p style="margin:3px 0; color:#8a3000; background-color:#fff0ce"><b>{escape(txt(note))}</b></p>')
        for item in section.get("items", ()):
            markup.append(f'<p style="margin:2px 0"><b>{escape(txt(item["label"]))}</b> · {escape(txt(item["value"]))}</p>')
        for table in section.get("tables", ()):
            t_title = table.get("title")
            if t_title:
                markup.append(f'<p style="margin:6px 0 2px"><b>{escape(txt(t_title))}</b></p>')
            headers = table.get("headers", ())
            rows = table.get("rows", ())
            markup.append(
                '<table border="1" cellspacing="0" cellpadding="3" width="100%" '
                'style="border-collapse:collapse; font-size:8pt;">'
            )
            if headers:
                markup.append(
                    '<thead><tr style="background-color:#cbd5e1">'
                    + "".join(f'<th align="left">{escape(txt(h))}</th>' for h in headers)
                    + "</tr></thead>"
                )
            markup.append("<tbody>")
            for idx, row in enumerate(rows):
                bg = ' style="background-color:#f8fafc"' if idx % 2 == 1 else ""
                markup.append(
                    f"<tr{bg}>" + "".join(f"<td>{escape(txt(cell))}</td>" for cell in row) + "</tr>"
                )
            markup.append("</tbody></table>")
    from ivn.atomic_io import atomic_replace_with_retry

    if target.exists() and target.is_dir():
        raise WorkflowGateError("Đường dẫn đích là thư mục, không phải tệp PDF.")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".implantvn-draft-", dir=target.parent) as work:
            staged = Path(work) / "draft.pdf"
            printer = qt.QPrinter()
            printer.setPageSize(qt.QPrinter.A4)
            printer.setOutputFormat(qt.QPrinter.PdfFormat)
            printer.setOutputFileName(str(staged))
            printer.setDocName(f"{DRAFT_REPORT_STAMP_VI} — {case_id_text}")
            doc = qt.QTextDocument()
            doc.setDefaultFont(qt.QFont("Arial", 10))
            doc.setHtml("".join(markup))
            doc.print_(printer)
            with staged.open("rb") as stream:
                if stream.read(5) != b"%PDF-":
                    raise WorkflowGateError("Qt không ghi được báo cáo PDF")
            atomic_replace_with_retry(staged, target)
    except WorkflowGateError:
        raise
    except OSError as exc:
        parts = [type(exc).__name__]
        if exc.errno is not None:
            parts.append(f"errno={exc.errno}")
        winerr = getattr(exc, "winerror", None)
        if isinstance(winerr, int):
            parts.append(f"winerror={winerr}")
        raise WorkflowGateError(
            f"Không thể ghi báo cáo PDF nháp ({', '.join(parts)}). "
            "Kiểm tra tệp không đang mở bởi ứng dụng khác và quyền ghi thư mục."
        ) from exc
    return target


class ShellSession:
    """Headless-testable coordinator backing ``ImplantVNLogic``.

    ``workflow_mode``: ``"audit"`` (mặc định cho mọi test/đường kiểm định) = khóa + duyệt từng bước (A11-14);
    ``"demo"`` = điều hướng tự do 9 bước để xem/thử, KHÔNG duyệt gì, KHÔNG đổi ReviewGraph; xuất chính thức vẫn qua cổng duyệt.
    """

    def __init__(
        self,
        *,
        case_id: str = "",
        site_fdi: Optional[int] = None,
        pathway: str = "mandible",
        case_dir: Optional[Path] = None,
        safety_margin_mm: Optional[float] = None,
        safety_margin_approved_by: Optional[str] = None,
        workflow_mode: str = "audit",
    ) -> None:
        if workflow_mode not in WORKFLOW_MODES:
            raise WorkflowGateError(f"Chế độ quy trình không hợp lệ: {workflow_mode!r}")
        self.workflow_mode = workflow_mode
        self.case_id = case_id
        self.site_fdi = site_fdi
        self.case_dir = Path(case_dir) if case_dir is not None else None
        self.gate = WorkflowGate(pathway=pathway)
        self.gate.set_preview_mode(self.demo_mode)
        self.layers = LayerManager(
            safety_margin_mm=safety_margin_mm,
            approved_by=safety_margin_approved_by,
        )
        self.current_step: int = 1
        self.last_reslice: Optional[ReslicePlanes] = None
        self.env_status: Optional[EnvCheckResult] = None
        self.demo_bundle: Any = None
        self.demo_scene: Any = None
        self._demo_panel_actor: Optional[str] = None
        self._decision_inputs = None
        self.real_fdi_confirmed: Optional[int] = None
        self.real_fdi_confirmed_by: Optional[str] = None
        self._plan_edit: Any = None
        self.on_plan_edit_attached: Optional[Callable[[Any], None]] = None
        self.registration_enabled = False
        self.registration_panel: Any = None
        self.registration_qc: Any = None
        # A11-14: khóa ca thật theo dữ liệu
        self._approved: Any = None
        self.real_inputs: Dict[str, Callable[[], Any]] = {}  # panel đăng ký: canal_points / sinus_seed / crest_point
        self.real_seed: Any = None  # mốc L8: ImplantPose do bác sĩ đặt
        self.draft_implant_pose: Any = None
        self.multi_implant_drafts: Tuple[Any, ...] = ()
        self.guide_export_step: Any = None
        self.real_decision_pose: Any = None

    @property
    def demo_mode(self) -> bool:
        return self.workflow_mode == "demo"

    def _sync_gate_preview_mode(self, bundle: Any = None) -> None:
        active_bundle = self.demo_bundle if bundle is None else bundle
        self.gate.set_preview_mode(self.demo_mode and not self.is_clinic_case(active_bundle))

    def set_workflow_mode(self, mode: str) -> None:
        """Đổi chế độ quy trình. Không chạm vào ReviewGraph/cổng duyệt (không duyệt, không hủy duyệt)."""
        if mode not in WORKFLOW_MODES:
            raise WorkflowGateError(f"Chế độ quy trình không hợp lệ: {mode!r}")
        if self.workflow_mode != mode and self.guide_export_step is not None:
            self.guide_export_step.reset()
        self.workflow_mode = mode
        self._sync_gate_preview_mode()
        if not self.demo_mode:
            self.draft_implant_pose = None
        if mode == "audit" and not self.step_available_strict(self.current_step):
            self.current_step = 1  # chế độ chặt: về bước đang mở hợp lệ

    @property
    def plan_edit(self) -> Any:
        """Editor tạo lười ở Bước 7."""
        return self._plan_edit

    @plan_edit.setter
    def plan_edit(self, editor: Any) -> None:
        if editor is not None and self.on_plan_edit_attached is not None:
            self.on_plan_edit_attached(editor)
        self._plan_edit = editor

    def drop_plan_edit(self) -> None:
        editor, self.plan_edit = self.plan_edit, None
        if editor is not None:
            editor.dispose()

    def clear_decision(self) -> None:
        self._demo_panel_actor = self._decision_inputs = self.real_decision_pose = None

    def decision_inputs(self) -> tuple:
        graph = self.gate.graph
        upstream = graph.upstream("approved_plan")
        if self.is_real_case():
            pose = self.current_real_pose()
        elif self.plan_edit is not None:
            pose = self.plan_edit.current_pose
        else:
            raw = getattr(self.demo_bundle, "selected_implant", None)
            if raw is not None:
                from .implant_edit import EditPose

                pose = EditPose.from_pose(raw)
            else:
                pose = None
        return (id(graph), self.site_fdi, pose, self.workflow_mode,
                tuple((k, a.version, a.state) for k, a in graph.a.items() if k in upstream))

    def close_case(self) -> None:
        """Detach the closed scene without replacing the session bound to the UI."""
        if self.guide_export_step is not None:
            self.guide_export_step.reset()
        self.drop_plan_edit()
        if self.registration_panel is not None:
            self.registration_panel.clear_scene()
        self.clear_decision()
        self.layers.set_mode("clinician", gate=self.gate)
        self.layers.clear_safety_margin()
        self.demo_scene = self.demo_bundle = self.last_reslice = None
        self.real_seed = self.draft_implant_pose = self.registration_qc = None
        self.multi_implant_drafts = ()
        self.site_fdi = self.real_fdi_confirmed = self.real_fdi_confirmed_by = None
        self._approved = self.case_dir = None
        self.case_id = ""
        self.gate = WorkflowGate()
        self.gate.set_preview_mode(self.demo_mode)
        self.gate.set_read_only_mode(False)
        self.current_step = 1

    def plan_is_hand_edited(self) -> bool:
        return self.plan_edit is not None and bool(self.plan_edit.is_edited)

    def approval_blocker(self, step_idx: int) -> Optional[str]:
        """Lý do chặn duyệt khi QC chưa hoàn tất hoặc phát hiện lỗi."""
        if step_idx >= 3 and self.demo_bundle is not None:
            from .implant_edit import sync_clinician_canal_checked, sync_clinician_sinus_checked

            _updated, fault = sync_clinician_canal_checked(self)
            if fault:
                return "Không đồng bộ được ống thần kinh (%s): không duyệt" % fault
            # Wave20 R2: editor Bước 7 đang mở phải đo với phân đoạn xoang Bước 3 hiện hành.
            _s_updated, s_fault = sync_clinician_sinus_checked(self)
            if s_fault:
                return "Không đồng bộ được phân đoạn xoang hàm trên (%s): không duyệt" % s_fault
        if step_idx == 4 and self.registration_enabled and self.is_real_case():
            if self.registration_qc is None or self.registration_qc.failed_checks:
                return "Bước 4: cần kết quả đăng ký với QC TRE, RMS và độ ổn định đạt yêu cầu."
        if step_idx in (7, 8, 9):
            return self.plan_safety_blocker()
        return None

    def plan_safety_blocker(self) -> Optional[str]:
        """P1-1b: kết quả an toàn HIỆN TẠI của vị trí implant chặn duyệt Bước 7/8/9 và xuất báo cáo.

        Không phụ thuộc pose có chỉnh tay hay không (lỗi có thể phát sinh chỉ vì sửa ống ở Bước 3). Editor
        Bước 7 đang mở: đồng bộ ống rồi dùng báo cáo của nó (phải hiện hành). Chưa có editor: đo lại bằng
        cùng hàm dựng ngữ cảnh. Không đo được -> chặn (fail closed).
        """
        from ivn.decision.model import DecisionError
        from .implant_edit import (
            EditPose,
            PlacementEditError,
            edit_context_for_session,
            evaluate_pose,
            safety_report_blocker,
            sync_clinician_canal,
            sync_clinician_sinus,
        )

        if self.demo_bundle is None:
            return None
        editor = self.plan_edit
        if editor is not None:
            sync_clinician_canal(self)
            sync_clinician_sinus(self)  # Wave20 R2: báo cáo đệm hết hiệu lực khi xoang Bước 3 đổi/lỗi
            return editor.approval_blocker()
        try:
            if self.is_real_case():
                from .real_plan import evaluate_current

                ctx, _pose, report = evaluate_current(self)
            else:
                ctx = edit_context_for_session(self, preview_only=False)
                report = evaluate_pose(ctx, EditPose.from_pose(self.demo_bundle.selected_implant))
        except WorkflowGateError as exc:
            return str(exc)
        except (PlacementEditError, DecisionError, AttributeError, KeyError, TypeError, ValueError) as exc:
            return "Không kiểm tra được an toàn vị trí implant hiện tại (%s): không duyệt" % exc
        return safety_report_blocker(report, ctx)

    def check_environment(self, *, check_slicer: bool = False) -> EnvCheckResult:
        self.env_status = run_env_check(check_slicer=check_slicer)
        return self.env_status

    def load_demo_bundle(self, bundle: Any, scene: Any = None) -> None:
        """Gắn ca demo: tạo cổng duyệt MỚI (mọi bước chưa duyệt, không tự approve)."""
        if self.is_clinic_case(bundle):
            from .clinic_case_import import validate_clinic_identity

            validate_clinic_identity(bundle)
        if self.guide_export_step is not None:
            self.guide_export_step.reset()
        self.drop_plan_edit()
        if self.registration_panel is not None:
            self.registration_panel.clear_scene()
        self.registration_qc = None
        self.case_dir = self.last_reslice = None
        self.case_id = bundle.case_id
        self.site_fdi = bundle.site_fdi
        self.demo_bundle = bundle
        self.demo_scene = scene
        self.gate = WorkflowGate(pathway=bundle.pathway)
        self._sync_gate_preview_mode(bundle)
        self.gate.set_read_only_mode(self.layers.mode != "clinician")
        self.current_step = 1
        self.clear_decision()
        self.real_fdi_confirmed = None
        self.real_fdi_confirmed_by = None
        self._approved = None  # nạp lại file giá trị đã duyệt cho ca mới
        self.real_seed = None
        self.draft_implant_pose = None
        self.multi_implant_drafts = ()
        self.real_decision_pose = None

    def sync_demo_scene(self) -> Dict[str, bool]:
        """Ẩn/hiện node MRML theo bước đã mở khóa (cổng duyệt quyết định)."""
        if self.registration_panel is not None:
            self.registration_panel.refresh()
        if self.demo_scene is None:
            return {}
        return self.demo_scene.apply_gate_visibility(self.step_available)

    def load_real_bundle(self, bundle: Any, scene: Any = None) -> None:
        """Gắn ca THẬT: cổng duyệt mới + khóa thêm các bước thiếu dữ liệu (chỉ siết chặt, không nới)."""
        self.load_demo_bundle(bundle, scene)
        ap = self.approved_values()
        if ap.has("layers.safety_margin_mm"):  # T25 đã duyệt -> vùng an toàn hiển thị
            self.layers.configure_safety_margin(ap.get("layers.safety_margin_mm"),
                                                approved_by=ap.provenance["layers.safety_margin_mm"]["approved_by"])
        else:
            self.layers.clear_safety_margin()

    def is_real_case(self) -> bool:
        return bool(getattr(self.demo_bundle, "is_real", False))

    def is_clinic_case(self, bundle: Any = None) -> bool:
        from .real_sample import CLINIC_DATA_KIND

        return getattr(self.demo_bundle if bundle is None else bundle, "data_kind", None) == CLINIC_DATA_KIND

    def needs_clinic_segmentation(self) -> bool:
        return self.is_clinic_case() and not self.demo_bundle.masks

    # --- A11-14: khóa theo dữ liệu (logic/real_unlock.py) ---------------------------------------
    def approved_values(self) -> Any:
        if self._approved is None:
            from .real_unlock import load_approved_values

            self._approved = load_approved_values()
        return self._approved

    def reload_approved_values(self) -> Any:
        self._approved = None
        return self.approved_values()

    def real_facts(self) -> Any:
        from .real_unlock import RealFacts, price_list_status, real_catalog_status

        def num(name: str) -> int:
            fn = self.real_inputs.get(name)
            try:
                return int(fn()) if fn is not None else 0
            except Exception:  # noqa: BLE001 - panel chưa sẵn sàng = chưa đặt
                return 0

        # P2 (AUDIT-V250R2): đọc các đầu vào có thể flush panel TRƯỚC khi đọc approved_steps
        # để canal_points và approved_steps luôn thuộc cùng một lát thời gian nhất quán.
        if "canal_points" not in self.real_inputs and self.demo_bundle is not None:
            from .implant_edit import sync_clinician_canal

            sync_clinician_canal(self)
        canal_points = num("canal_points")
        sinus_seed = bool(num("sinus_seed"))
        crest_point = bool(num("crest_point"))
        done = frozenset(i for i in range(1, 10) if self.gate.step_status(i).state == "approved")
        return RealFacts(
            pathway=str(self.demo_bundle.pathway), approved_steps=done, canal_points=canal_points,
            sinus_seed=sinus_seed, crest_point=crest_point, implant_seed=self.real_seed is not None,
            catalog_missing=real_catalog_status()[1], price_missing=price_list_status()[1],
        )

    def real_missing(self, step_idx: int) -> List[str]:
        from .real_unlock import missing_for_step

        if not self.is_real_case():
            return []
        return missing_for_step(step_idx, self.approved_values(), self.real_facts())

    def set_real_implant_seed(self, platform_lps: Sequence[float], axis_lps: Sequence[float], diameter_mm: float,
                              length_mm: float, actor: str) -> Any:
        """Mốc L8: bác sĩ đặt nền + trục implant (ca thật). AI/agent bị từ chối; đặt lại -> bỏ editor cũ."""
        from .demo_case import ImplantPose
        from .implant_edit import EditPose
        from .workflow_gate import assert_human_clinician

        if not self.is_real_case():
            raise WorkflowGateError("Chỉ dùng cho ca thật")
        assert_human_clinician(actor, action="đặt vị trí implant")
        if self.layers.mode != "clinician" or self.gate.is_intake_blocked or self.needs_clinic_segmentation():
            raise WorkflowGateError("Không được thay vị trí implant khi chỉ đọc hoặc hồ sơ bị khóa.")
        p = EditPose(tuple(platform_lps), tuple(axis_lps), diameter_mm, length_mm)
        if self.real_seed is not None and p != self.current_real_pose():
            self.gate.record_placement_edit("implant_candidates", actor, note="Đặt lại mốc L8")
        self.clear_decision()
        self.drop_plan_edit()
        if self.guide_export_step is not None:
            self.guide_export_step.reset()
        self.real_seed = ImplantPose(p.diameter_mm, p.length_mm, p.platform_lps, p.axis_lps, None, "none")
        self.draft_implant_pose = None
        return self.real_seed

    def current_real_pose(self) -> Any:
        """Pose dùng cho CAD và báo cáo nháp. Pose xem thử chỉ có hiệu lực trong demo."""
        from .implant_edit import EditPose

        if not self.is_real_case():
            return None
        if self.plan_edit is not None:
            return self.plan_edit.current_pose
        if self.demo_mode and not self.is_clinic_case() and self.draft_implant_pose is not None:
            return self.draft_implant_pose
        if self.real_seed is not None:
            return EditPose.from_pose(self.real_seed)
        return None

    def step_lock_reason(self, step_idx: int) -> Optional[str]:
        """Lý do khóa vì THIẾU DỮ LIỆU (ca thật); None nếu không có khóa này. Bước 4–9: danh sách thiếu tính được."""
        self.gate.step_spec(step_idx)
        if not self.is_real_case():
            return None
        if step_idx > 1 and self.needs_clinic_segmentation():
            return self.demo_bundle.locks[2]
        if step_idx >= 4:
            bundle = self.demo_bundle
            if step_idx == 4 and (not bundle.meshes or getattr(bundle, "volume_data", None) is None):
                return "Thiếu lưới IOS hoặc volume CBCT."
            from .real_unlock import lock_text_vi

            miss = self.real_missing(step_idx)
            return lock_text_vi(step_idx, miss) if miss else None
        return self.demo_bundle.locks.get(step_idx)

    def confirm_real_fdi(self, fdi: Any, actor: str) -> int:
        """Bác sĩ xác nhận FDI (ca thật). Gợi ý AI không tự có hiệu lực; AI/agent bị từ chối."""
        from .pano_step import _validate_fdi_choice, _validate_reviewer_id
        from .demo_case import _find_repo_root

        if not self.is_real_case() or not self.demo_bundle.fdi_suggestion:
            raise WorkflowGateError("Chưa có gợi ý FDI (cần ca thật đã phân đoạn)")
        clinician = _validate_reviewer_id(actor, _find_repo_root() / "config" / "reviewers.json")
        value = _validate_fdi_choice(fdi)
        if self.layers.mode != "clinician" or not self.step_available(2) or self.gate.is_intake_blocked:
            raise WorkflowGateError("Cần mở khóa bước chọn răng trong chế độ bác sĩ.")
        if (value // 10 in (1, 2)) != (self.demo_bundle.pathway == "maxilla"):
            raise WorkflowGateError("Mã FDI không thuộc hàm đang mở.")
        if self.real_fdi_confirmed is not None and value != self.real_fdi_confirmed:
            self.gate.record_placement_edit("fdi_site", clinician, note="Đổi răng FDI")
            self.drop_plan_edit()
            self.clear_decision()
            self.registration_qc = self.real_seed = self.draft_implant_pose = None
            if self.guide_export_step is not None:
                self.guide_export_step.reset()
        self.real_fdi_confirmed, self.real_fdi_confirmed_by = value, clinician
        self.site_fdi = value
        return value

    def step_precondition_message(self, step_idx: int) -> Optional[str]:
        """Điều kiện bắt buộc trước khi duyệt bước (ngoài cổng): Bước 2 ca thật cần bác sĩ xác nhận FDI."""
        if self.is_real_case() and step_idx == 2 and self.real_fdi_confirmed is None:
            return "Bước 2: chọn mã FDI và bấm 'Xác nhận vị trí mất răng' trước khi duyệt (gợi ý AI chưa có hiệu lực)."
        return None

    def step_available_strict(self, step_idx: int) -> bool:
        """Ngữ nghĩa kiểm định: cổng cho phép mở VÀ không bị khóa vì thiếu dữ liệu (dùng cho rà soát/duyệt)."""
        return self.gate.can_open_step(step_idx) and self.step_lock_reason(step_idx) is None

    def step_available(self, step_idx: int) -> bool:
        """Chế độ Trải nghiệm: mở xem mọi bước 1–9 (không duyệt). Chế độ kiểm định: như ``step_available_strict``."""
        self.gate.step_spec(step_idx)
        if self.gate.is_intake_blocked:
            return False
        if step_idx > 1 and self.needs_clinic_segmentation():
            return False
        if self.demo_mode:
            return True
        return self.step_available_strict(step_idx)

    def missing_note(self, step_idx: int) -> Optional[str]:
        """Chế độ Trải nghiệm: bước đang thiếu gì (dữ liệu/duyệt thượng nguồn) để panel báo thay vì lỗi; None nếu đủ."""
        if self.step_available_strict(step_idx):
            return None
        return self.locked_message(step_idx)

    def blocking_steps(self, step_idx: int) -> List[int]:
        """Các bước còn chặn *step_idx*, lấy từ phụ thuộc thật của cổng (không gán cứng)."""
        gate = self.gate
        owner = {aid: spec.index for spec in STEPS for aid in spec.artifacts}
        out = set()
        for dep in gate._step_upstream_deps(step_idx):
            if gate.graph.a[dep].state != "approved" and dep in owner:
                out.add(owner[dep])
        out.discard(step_idx)
        return sorted(out)

    def locked_message(self, step_idx: int) -> str:
        """Câu nói rõ vì sao bước đang khóa và cần duyệt bước nào trước."""
        reason = self.step_lock_reason(step_idx)
        if reason is not None:
            return f"Bước {step_idx} đang khóa vì thiếu dữ liệu: {reason}"
        blockers = self.blocking_steps(step_idx)
        if not blockers:
            status = self.gate.step_status(step_idx)
            return f"Bước {step_idx} đang khóa: {'; '.join(status.blocked_reasons)}"
        parts = ", ".join(f"Bước {b} ({STEPS[b - 1].title_vi})" for b in blockers)
        return f"Bước {step_idx} đang khóa: cần duyệt trước {parts}"

    def next_step_hint(self) -> str:
        """Dòng gợi ý bước kế tiếp: bước mở khóa đầu tiên chưa được duyệt."""
        if self.needs_clinic_segmentation():
            return self.demo_bundle.locks[2]
        if self.demo_mode:
            return "Chế độ Trải nghiệm: bấm bất kỳ bước nào để xem; chưa có gì được duyệt."
        for spec in STEPS:
            if self.step_available(spec.index) and self.gate.step_status(spec.index).state != "approved":
                return f"Bước tiếp theo cần làm: Bước {spec.index}"
        if self.is_real_case():
            first = next((i for i in range(2, 10) if self.step_lock_reason(i)), None)
            return f"Các bước còn lại đang khóa vì thiếu dữ liệu (bắt đầu từ Bước {first})." if first else "Đã duyệt xong."
        return "Đã duyệt xong cả 9 bước."

    def _decision_approval_guard(
        self, bound_inputs: tuple, bound_canal: tuple, bound_sinus: Optional[tuple] = None
    ) -> Callable[[], Optional[str]]:
        """P1-A (AUDIT-V250R2): đồng bộ ống & kiểm lại đầu vào/phụ thuộc/an toàn trước khi ghi KB/graph.

        Wave20 R2: cũng gắn + kiểm lại phân đoạn xoang Bước 3 (``bound_sinus``; None = gắn nguồn hiện hành
        lúc tạo guard) để chạy lại xoang / dời hạt giống sau khi nạp Bước 8 làm mất hiệu lực phê duyệt.
        """
        from .implant_edit import _same_sinus_mask, clinician_sinus_for

        bound_path, bound_error = bound_canal
        if bound_sinus is None:
            bound_sinus = clinician_sinus_for(self)
        bound_sinus_mask, bound_sinus_error = bound_sinus

        def check() -> Optional[str]:
            if self.demo_bundle is None:
                return "Chưa nạp ca: không thể phê duyệt phương án."
            if self.layers.mode != "clinician" or self.gate.is_read_only:
                return "Chế độ tư vấn bệnh nhân chỉ cho phép xem: không thể phê duyệt phương án."
            if self.gate.is_intake_blocked:
                return "Hồ sơ ca đang bị khóa QC đầu vào (BLOCKED): không thể phê duyệt phương án."
            if self.gate.is_preview_mode:
                return "Chế độ Trải nghiệm (demo) không cho phép phê duyệt phương án vào ReviewGraph."
            from .implant_edit import clinician_canal_for, sync_clinician_canal_checked

            _updated, fault = sync_clinician_canal_checked(self)
            if fault:
                return f"Không đồng bộ được ống thần kinh ({fault}): cần kiểm tra lại và nạp lại phương án Bước 8."
            live_path, live_error = clinician_canal_for(self)
            if live_path is not bound_path or live_error != bound_error:
                return "Đầu vào ống thần kinh đã thay đổi: cần kiểm tra lại an toàn và nạp lại phương án Bước 8."
            from .implant_edit import sync_clinician_sinus_checked

            _s_updated, s_fault = sync_clinician_sinus_checked(self)
            if s_fault:
                return f"Không đồng bộ được phân đoạn xoang hàm trên ({s_fault}): cần kiểm tra lại và nạp lại phương án Bước 8."
            live_sinus, live_sinus_error = clinician_sinus_for(self)
            if not _same_sinus_mask(live_sinus, bound_sinus_mask) or live_sinus_error != bound_sinus_error:
                return "Phân đoạn xoang hàm trên đã thay đổi: cần kiểm tra lại an toàn và nạp lại phương án Bước 8."
            if self.decision_inputs() != bound_inputs:
                return "Đầu vào Bước 8 đã thay đổi: cần rà soát lại các bước trước và nạp lại phương án."
            if not self.step_available_strict(8):
                return "Bước 8 đang khóa (chưa duyệt đủ các bước trước): cần rà soát lại và nạp lại phương án."
            blocked = self.approval_blocker(8)
            if blocked:
                return f"Không thể phê duyệt Bước 8: {blocked}"
            return None

        return check

    def bind_demo_decision_panel(self, panel: Any, actor: str) -> bool:
        """Nối Bước 8 với ca demo khi Bước 8 đã mở khóa; trả True nếu vừa nối mới."""
        if (
            self.demo_bundle is None
            or type(actor) is not str
            or is_ai_actor(actor)
            or self.layers.mode != "clinician"
            or self.gate.is_read_only
            or self.gate.is_intake_blocked
        ):
            return False
        from dataclasses import replace as _dc_replace
        from .implant_edit import (
            clinician_canal_for,
            clinician_sinus_for,
            sync_clinician_canal_checked,
            sync_clinician_sinus_checked,
        )

        _updated, fault = sync_clinician_canal_checked(self)
        if fault:
            return False
        _s_updated, s_fault = sync_clinician_sinus_checked(self)
        if s_fault:
            return False
        inputs = self.decision_inputs()
        bound_canal = clinician_canal_for(self)
        bound_sinus = clinician_sinus_for(self)
        if self.is_real_case():
            if (
                self.gate.is_preview_mode
                or not self.step_available_strict(8)
                or (self._demo_panel_actor == actor and self._decision_inputs == inputs)
            ):
                return False
            from .real_plan import build_real_decision_context

            ctx = build_real_decision_context(self, actor)
            if ctx.before_approve is None:
                ctx = _dc_replace(ctx, before_approve=self._decision_approval_guard(inputs, bound_canal, bound_sinus))
            panel.bind_context(ctx)
            self._demo_panel_actor = actor
            self._decision_inputs = inputs
            return True
        if not (self.demo_mode or self.gate.can_open_step(8)) or (
            self._demo_panel_actor == actor and self._decision_inputs == inputs
        ):
            return False
        from .demo_case import build_decision_slot_context

        ctx = build_decision_slot_context(
            self.demo_bundle,
            clinician_id=actor,
            review_graph=self.gate.graph,
            upstream_approved=True,
        )
        ctx = _dc_replace(ctx, before_approve=self._decision_approval_guard(inputs, bound_canal, bound_sinus))
        panel.bind_context(ctx)
        self._demo_panel_actor = actor
        self._decision_inputs = inputs
        return True

    def demo_step_lines(self, step_idx: int) -> List[str]:
        if self.demo_bundle is None:
            return []
        if self.is_real_case():
            if step_idx == 4 and self.registration_enabled:
                return [self.demo_bundle.disclaimer_vi]
            from .real_sample import step_lines as real_step_lines

            lines = list(real_step_lines(self.demo_bundle, step_idx))
            if step_idx >= 4:
                from .real_unlock import PROVENANCE_LABEL_VI, inside_step_todo_vi

                miss = self.real_missing(step_idx)
                if miss:
                    lines += [f"BƯỚC {step_idx} ĐANG KHÓA, còn thiếu:"] + [f"- {m}" for m in miss]
                else:
                    lines.append(f"Bước {step_idx} đã đủ dữ liệu để mở. {PROVENANCE_LABEL_VI}")
                lines += inside_step_todo_vi(step_idx, self.approved_values())
            return lines
        from .demo_steps import step_lines

        lines = step_lines(self.demo_bundle, step_idx)
        if self.plan_is_hand_edited() and step_idx in (7, 8, 9):
            lines = list(lines) + [
                "CẢNH BÁO: implant đã được bác sĩ chỉnh tay. Bảng phương án/chi phí/PDF ở bước này vẫn tính "
                "từ đề xuất AI gốc, chưa gồm vị trí chỉnh tay: " + self.plan_edit.current_pose.summary_vi()
            ]
        return lines

    def export_demo_report(self, dest_dir: Path, actor: str) -> Path:
        """Chép PDF demo ra *dest_dir*; chỉ khi cổng Bước 9 cho phép và actor là bác sĩ."""
        if self.demo_bundle is None:
            raise WorkflowGateError("Chưa nạp ca demo")
        if self.layers.mode != "clinician":
            raise WorkflowGateError("Chế độ tư vấn bệnh nhân chỉ cho phép xem: không xuất báo cáo")
        if self.gate.is_intake_blocked:
            raise WorkflowGateError("Hồ sơ ca đang bị khóa QC đầu vào (BLOCKED): không xuất báo cáo")
        if self.is_real_case():
            from .real_plan import export_real_report

            return export_real_report(self, dest_dir, actor)
        if is_ai_actor(actor):
            raise WorkflowGateError("Cần mã bác sĩ để xuất báo cáo")
        if self.plan_is_hand_edited():
            raise WorkflowGateError(
                "Vị trí implant đã được bác sĩ chỉnh tay: PDF dựng sẵn là của đề xuất AI gốc, không xuất"
            )
        from .implant_edit import sync_clinician_canal_checked

        _updated, fault = sync_clinician_canal_checked(self)
        if fault:
            raise WorkflowGateError("Không xuất PDF: " + fault)
        if not self.gate.can_export_report():
            raise WorkflowGateError("Chưa duyệt toàn chuỗi (Bước 9): không xuất PDF")
        blocked = self.plan_safety_blocker()
        if blocked:
            raise WorkflowGateError("Không xuất PDF: " + blocked)
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / self.demo_bundle.pdf_path.name
        shutil.copy2(self.demo_bundle.pdf_path, out)
        return out

    def prepare_draft_report_payload(
        self,
        dest_dir: Path,
        *,
        drilling_sequence: Any = None,
        drill_protocol_inputs: Optional[Sequence[Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], str, Path]:
        """Pure-Python/NumPy draft PDF data builder (thread-safe; zero Qt calls)."""
        if self.layers.mode != "clinician":
            raise WorkflowGateError("Chế độ tư vấn bệnh nhân chỉ cho phép xem: không xuất PDF nháp")
        if self.gate.is_intake_blocked:
            raise WorkflowGateError("Hồ sơ ca đang bị khóa QC đầu vào (BLOCKED): không xuất PDF nháp")
        if not self.demo_mode or not self.is_real_case() or self.is_clinic_case():
            raise WorkflowGateError(
                "PDF nháp chỉ dành cho ca mẫu thật ở chế độ Trải nghiệm (không dùng cho ca phòng khám)"
            )
        pose = self.current_real_pose()
        if pose is None:
            raise WorkflowGateError("Mở Bước 7 để đặt vị trí implant trước khi xuất PDF nháp")

        if pose.catalog_ref is not None and type(pose.catalog_ref) is not str:
            raise WorkflowGateError(
                "Vi phạm F06 / kiểu dữ liệu trong nội dung PDF nháp: catalog_ref phải là str thuần hoặc None"
            )
        b = self.demo_bundle
        meta = b.meta
        fdi = self.real_fdi_confirmed
        source = "Vị trí xem thử ở Bước 7" if self.plan_edit is None and self.real_seed is None else "Mốc L8 / chỉnh sửa Bước 7"
        drill_section = _draft_drill_protocol_section(
            self,
            pose,
            drilling_sequence=drilling_sequence,
            drill_protocol_inputs=drill_protocol_inputs,
        )
        sections = [
            {"title": "Hồ sơ ca mẫu và trạng thái duyệt",
             "notes": [DRAFT_REPORT_STAMP_VI, b.disclaimer_vi],
             "items": [
                 {"label": "Mã hồ sơ", "value": b.case_id},
                 {"label": "Hàm", "value": "Hàm dưới" if b.pathway == "mandible" else "Hàm trên"},
                 {"label": "Loại dữ liệu", "value": b.data_kind},
                 {"label": "FDI đã xác nhận", "value": str(fdi) if fdi is not None else "UNKNOWN"},
                 {"label": "CBCT (I × J × K)", "value": " × ".join(map(str, b.volume_data.shape[::-1])) + " voxel"},
                 {"label": "Bước voxel", "value": " × ".join(f"{v:.3f}" for v in meta["spacing_mm"]) + " mm"
                  if meta.get("spacing_mm") else "UNKNOWN"},
                 {"label": "IOS đã nạp", "value": f"{len(b.meshes)} lưới"},
                 {"label": "Thời điểm xuất (UTC)", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")},
             ]},
            {"title": "Vị trí implant và kích thước",
             "notes": ["ESTIMATED — " + source],
             "items": [
                 {"label": "Implant", "value": pose.summary_vi()},
                 {"label": "Chóp trụ CBCT_LPS (mm)", "value": ", ".join(f"{x:.2f}" for x in pose.apex_lps)},
                 {"label": "Mã catalog", "value": pose.catalog_ref or "UNKNOWN"},
             ]},
            {"title": "Số đo tham khảo từ phân đoạn",
             "notes": ["ESTIMATED — Số đo từ mask nháp. Kết luận an toàn: UNKNOWN."],
             "items": _draft_measurement_items(b, pose)},
            drill_section,
        ]
        return sections, b.case_id, Path(dest_dir) / f"report_{b.case_key}_DRAFT.pdf"

    def export_draft_report(
        self,
        dest_dir: Path,
        *,
        drilling_sequence: Any = None,
        drill_protocol_inputs: Optional[Sequence[Any]] = None,
    ) -> Path:
        """PDF nháp ca thật, dùng pose hiện tại và không ghi trạng thái duyệt."""
        sections, case_id, target = self.prepare_draft_report_payload(
            dest_dir,
            drilling_sequence=drilling_sequence,
            drill_protocol_inputs=drill_protocol_inputs,
        )
        return _render_draft_pdf(sections, case_id, target)

    def export_xnav_research(self, dest_dir: Path, actor: str) -> Dict[str, Path]:
        """G02/G05: xuất gói XNav NGHIÊN CỨU (RESEARCH ONLY) của implant đã chọn; cùng cổng duyệt như xuất PDF."""
        if self.demo_bundle is None:
            raise WorkflowGateError("Chưa nạp ca demo")
        if self.layers.mode != "clinician":
            raise WorkflowGateError("Chế độ tư vấn bệnh nhân chỉ cho phép xem: không xuất XNav nghiên cứu")
        if self.gate.is_intake_blocked:
            raise WorkflowGateError("Hồ sơ ca đang bị khóa QC đầu vào (BLOCKED): không xuất XNav nghiên cứu")
        if self.is_real_case():
            from .real_plan import export_real_xnav

            return export_real_xnav(self, dest_dir, actor)
        if is_ai_actor(actor):
            raise WorkflowGateError("Cần mã bác sĩ để xuất XNav nghiên cứu")
        if self.plan_is_hand_edited():
            raise WorkflowGateError("Vị trí implant đã được bác sĩ chỉnh tay: gói XNav dựng từ đề xuất AI gốc, không xuất")
        from .implant_edit import sync_clinician_canal_checked

        _updated, fault = sync_clinician_canal_checked(self)
        if fault:
            raise WorkflowGateError("Không xuất XNav nghiên cứu: " + fault)
        if not self.gate.can_export_report():
            raise WorkflowGateError("Chưa duyệt toàn chuỗi (Bước 9): không xuất XNav nghiên cứu")
        b = self.demo_bundle
        imp = getattr(b, "selected_implant", None)
        if imp is None:
            raise WorkflowGateError("Không xuất XNav nghiên cứu: ca demo chưa có implant được chọn")
        if imp.catalog_ref is not None and type(imp.catalog_ref) is not str:
            raise WorkflowGateError(
                "Không xuất XNav nghiên cứu: catalog_ref phải là str thuần hoặc None"
            )
        blocked = self.plan_safety_blocker()
        if blocked:
            raise WorkflowGateError("Không xuất XNav nghiên cứu: " + blocked)
        from ivn.xnav_case_export import export_xnav_research

        return export_xnav_research(
            Path(dest_dir) / f"XNav_RESEARCH_ONLY_{b.case_key}", case_id=b.case_id, site_fdi=b.site_fdi,
            volume=b.volume_data, implant_id=b.selected_option_id, platform_lps=imp.platform_lps, axis_lps=imp.axis_lps,
            diameter_mm=imp.diameter_mm, length_mm=imp.length_mm, catalog_ref=imp.catalog_ref,
            image_affine_lps=b.volume_affine_lps,
        )

    def disclaimer(self) -> str:
        return CLINICAL_DISCLAIMER_VI

    def select_step(self, step_idx: int) -> StepStatus:
        if not self.step_available(step_idx):
            raise WorkflowGateError(self.locked_message(step_idx))
        self.current_step = step_idx
        return self.gate.step_status(step_idx)

    def switch_mode(self, mode: str) -> Dict[str, LayerState]:
        if mode == "patient_consultation" and self.demo_bundle is not None:
            from .implant_edit import sync_clinician_canal_checked
            from .layers import LayerError

            _updated, fault = sync_clinician_canal_checked(self)
            if fault:
                raise LayerError("Không thể chuyển sang chế độ Tư vấn Bệnh nhân: " + fault)
        self.layers.set_mode(mode, gate=self.gate)
        self.gate.set_read_only_mode(self.layers.mode != "clinician")
        return self.layers.get_effective_layers(self.gate)

    def effective_layers(self) -> Dict[str, LayerState]:
        return self.layers.get_effective_layers(self.gate)

    def align_reslice_to_implant(
        self,
        platform_lps: Sequence[float],
        axis_lps: Sequence[float],
        bl_dir_lps: Optional[Sequence[float]] = None,
        *,
        depth_mm: float = 0.0,
    ) -> ReslicePlanes:
        planes = compute_reslice_matrices(
            platform_lps=platform_lps,
            axis_lps=axis_lps,
            bl_dir_lps=bl_dir_lps,
            depth_mm=depth_mm,
        )
        self.last_reslice = planes
        return planes

    def guard_patient_explanation(
        self,
        llm_text: str,
        approved_case_json: Dict[str, Any],
        fallback_text: str,
    ) -> Dict[str, Any]:
        """Filter explanation text strictly through ``ivn.report_guard.guard``."""
        safe_text, flagged = report_guard_text(llm_text, approved_case_json, fallback_text)
        return {
            "text": safe_text,
            "flagged_numbers": flagged,
            "used_fallback": bool(flagged),
        }

    def prepare_patient_cost_options(
        self,
        priced_options: List[Dict[str, Any]],
        budget_vnd: Optional[int],
        *,
        catalog_raw: Optional[Dict[str, Any]] = None,
        today: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Delegate approved-option cost presentation strictly to ``ivn.cost``."""
        if self.demo_bundle is not None:
            from .implant_edit import sync_clinician_canal_checked

            _updated, fault = sync_clinician_canal_checked(self)
            if fault:
                raise CostError("Không thể trình bày chi phí cho bệnh nhân: " + fault)
        if not self.gate.can_enter_patient_mode():
            raise CostError("Chưa duyệt toàn chuỗi điều trị — không thể trình bày chi phí cho bệnh nhân")
        if catalog_raw is not None:
            effective_today = today if today is not None else datetime.now(timezone.utc).date().isoformat()
            load_price_catalog(catalog_raw, effective_today)
        return present_options(priced_options, budget_vnd)
