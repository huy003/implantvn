"""Four chairside pages backed by the nine technical steps in Slicer >= 5.8.

Strictly zero geometry, decision, or cost calculations in this module:
all state transitions, gate checks, coordinate conversions, and layer rules
are delegated to ``logic.shell_logic.ShellSession`` and ``ivn.*``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
import math
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import ctk  # type: ignore
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QWidget") and hasattr(ctk, "ctkCollapsibleButton")
except ImportError:
    ctk = None  # type: ignore
    qt = None  # type: ignore
    _HAS_QT = False

from ..decision_panel import DecisionPanelPlaceholder
from ..logic.demo_case import DEMO_DISCLAIMER_VI
from ..logic.real_sample import REAL_CASE_KEYS, REAL_COMBO_LABELS, real_samples_available
from ..logic.layers import AUGMENTATION_DISCLAIMER_VI, LAYER_SPECS
from ..logic.shell_logic import DEMO_MODE_BADGE_VI, EXPORT_BLOCKED_DEMO_VI, ShellSession
from ..logic.workflow_gate import CLINICAL_DISCLAIMER_VI, STEPS
from .chairside_panel import CaseReadinessSummary, _sanitize_ui_status_text, build_case_readiness_summary
from .implant_edit import ImplantEditPanel
from .guide_window_panel import GuideWindowPanel
from .ios_close_panel import IOSClosePanel

_LOGGER = logging.getLogger(__name__)


def build_verified_drilling_sequence_for_session(
    session: Any,
    *,
    selected_kit_ref: Optional[str] = None,
) -> Any:
    """Resolve a verified non-simulated vendor DrillingSequence from the active clinic catalog.

    Enforces the R-CAT1-13 export gate (``READY_FOR_L6`` + ``strict_provenance=True`` via
    ``real_catalog_guide_export_status``), unified multi-vendor ``CatalogRegistry`` / legacy
    single-file lookup (R-CAT3-5 / P3-4), declared drill order (``step_index`` +
    ``enforce_declared_order=True``, R-CAT1-6), and ``document_revision`` /
    ``document_pdf_sha256`` provenance binding (R-CAT1-14).

    Returns ``None`` (fail-closed -> ``MISSING_KIT``) whenever no real case/pose is active,
    no READY_FOR_L6 catalog with strict human-verified provenance is configured, no unique
    verified non-simulated protocol matches ``pose.catalog_ref``, or cross-verification
    against ``_verify_real_catalog_match`` fails. Never mutates ``ReviewGraph`` or falls
    back to simulated V2-03 kits.
    """
    try:
        from ..logic import real_plan as _rp
    except ImportError:  # bridge: CAT-5 impl may be absent
        _rp = None
    impl = getattr(_rp, "build_verified_drilling_sequence_for_session_impl", None) if _rp is not None else None
    if callable(impl):
        try:
            return impl(session, selected_kit_ref=selected_kit_ref)
        except Exception:  # noqa: BLE001 - fail-closed, no legacy fallback
            return None
    if session is None:
        return None
    is_real_fn = getattr(session, "is_real_case", None)
    if not (callable(is_real_fn) and is_real_fn()):
        return None
    pose_fn = getattr(session, "current_real_pose", None)
    pose = pose_fn() if callable(pose_fn) else None
    if pose is None:
        return None
    catalog_ref = getattr(pose, "catalog_ref", None)
    if not isinstance(catalog_ref, str) or not catalog_ref.strip():
        return None
    catalog_ref = catalog_ref.strip()
    if selected_kit_ref is not None:
        if type(selected_kit_ref) is not str or not selected_kit_ref.strip() or selected_kit_ref != selected_kit_ref.strip():
            return None

    try:
        from ivn import real_setup
        from ivn.catalog import (
            HandpiecePreset,
            _SHA256_LOWER_RE,
            load_catalog,
            load_catalog_metadata,
            review_catalog,
            validate_commercial_catalog_bundle,
        )
        from ivn.drill_protocol import (
            DrillSpec,
            DrillStopSpec,
            ProtocolKitSpec,
            build_drilling_sequence,
        )
        from ivn.guide import LipSpec, SleeveSpec
        from ivn.real_setup import _check_clinic_catalog_guards
        from ivn.report_data import is_simulated_kit, is_untrusted_kit_source

        from ..logic.real_plan import _strict_identifier, _verify_real_catalog_match
        from ..logic.real_unlock import (
            _resolve_active_catalog_entry,
            real_catalog_guide_export_status,
        )

        cat_items_gate, cat_err = real_catalog_guide_export_status(kit_ref=selected_kit_ref)
        if cat_err or not cat_items_gate:
            return None

        cat_path, _source_kind, expected_sha256, path_err = _resolve_active_catalog_entry(
            kit_ref=selected_kit_ref
        )
        if path_err or cat_path is None or not cat_path.is_file():
            return None
        raw_bytes_before = real_setup._read_regular_file_bytes_no_symlink(
            cat_path, label="tệp catalog cục bộ"
        )
        if (
            expected_sha256 is not None
            and hashlib.sha256(raw_bytes_before).hexdigest() != expected_sha256
        ):
            return None
        bundle_report = validate_commercial_catalog_bundle(cat_path, strict_provenance=True)
        meta = load_catalog_metadata(cat_path)
        cat_items = tuple(load_catalog(cat_path))
        raw_bytes_after = real_setup._read_regular_file_bytes_no_symlink(
            cat_path, label="tệp catalog cục bộ"
        )
        if raw_bytes_before != raw_bytes_after:
            return None
        if not cat_items:
            return None
        matched_items = [
            item
            for item in cat_items
            if str(getattr(item, "ref", "")) == catalog_ref
            and math.isclose(float(item.diameter_mm), float(pose.diameter_mm), rel_tol=0.0, abs_tol=1e-6)
            and math.isclose(float(item.length_mm), float(pose.length_mm), rel_tol=0.0, abs_tol=1e-6)
        ]
        if len(matched_items) != 1:
            return None
        matched = matched_items[0]

        if not (
            bundle_report.get("valid") is True
            and bundle_report.get("status") == "READY_FOR_L6"
            and bundle_report.get("clinic_unlock_allowed") is True
        ):
            return None
        prov_summary = bundle_report.get("provenance_summary")
        if not isinstance(prov_summary, dict):
            return None
        doc_rev = _strict_identifier(prov_summary.get("revision"))
        doc_pdf_sha = prov_summary.get("pdf_sha256")
        if (
            doc_rev is None
            or type(doc_pdf_sha) is not str
            or _SHA256_LOWER_RE.fullmatch(doc_pdf_sha) is None
        ):
            return None

        raw_catalog = real_setup._parse_strict_json_bytes(raw_bytes_before)
        _check_clinic_catalog_guards(raw_catalog)
        if "drill_kits" in meta:
            return None
        meta_ver = _strict_identifier(meta.get("catalog_version"))
        if meta_ver is None:
            return None

        kit_source = _strict_identifier(meta.get("source_note"))
        if kit_source is None or is_untrusted_kit_source(kit_source):
            return None

        dk = meta.get("drill_kit")
        if not isinstance(dk, dict):
            return None
        kit_ref = _strict_identifier(dk.get("kit_ref"))
        if kit_ref is None:
            return None
        if selected_kit_ref is not None and kit_ref != selected_kit_ref:
            return None
        compat_refs = dk.get("compatible_implant_refs")
        if (
            not isinstance(compat_refs, list)
            or any(_strict_identifier(r) is None for r in compat_refs)
            or catalog_ref not in compat_refs
        ):
            return None

        meta_comps = meta.get("components")
        if not isinstance(meta_comps, list):
            return None
        comp_aliases = {"drill_sleeve": "sleeve", "model_pin": "pin"}
        sleeves_by_ref: Dict[str, Dict[str, Any]] = {}
        for comp in meta_comps:
            if not isinstance(comp, dict):
                return None
            raw_kind = _strict_identifier(comp.get("component"))
            if raw_kind is None:
                return None
            norm_kind = comp_aliases.get(raw_kind, raw_kind)
            if norm_kind != "sleeve":
                continue
            s_ref = _strict_identifier(comp.get("ref"))
            if s_ref is None or s_ref in sleeves_by_ref:
                return None
            sleeves_by_ref[s_ref] = comp

        proto_raw = dk.get("drill_protocol")
        if not isinstance(proto_raw, list) or not proto_raw:
            return None
        is_flat = all(
            isinstance(x, dict) and "steps" not in x and ("drill_ref" in x or "diameter_mm" in x)
            for x in proto_raw
        )
        if is_flat:
            if len(cat_items) != 1 or len(sleeves_by_ref) != 1:
                return None
            sleeve_ref = next(iter(sleeves_by_ref.keys()))
            cat_drills = proto_raw
        else:
            matching_protos = [
                p
                for p in proto_raw
                if isinstance(p, dict)
                and _strict_identifier(p.get("implant_ref")) == catalog_ref
            ]
            if len(matching_protos) != 1:
                return None
            proto_entry = matching_protos[0]
            sleeve_ref = _strict_identifier(proto_entry.get("sleeve_ref"))
            cat_drills = proto_entry.get("steps")

        if sleeve_ref is None or sleeve_ref not in sleeves_by_ref:
            return None
        ms = sleeves_by_ref[sleeve_ref]
        cat_lip = ms.get("lip")
        lip = (
            LipSpec(float(cat_lip["diameter_mm"]), float(cat_lip["height_mm"]))
            if isinstance(cat_lip, dict)
            else None
        )
        sleeve = SleeveSpec(
            float(ms["inner_diameter_mm"]),
            float(ms["outer_diameter_mm"]),
            float(ms["height_mm"]),
            float(ms["offset_mm"]),
            lip=lip,
        )

        cat_hp = dk.get("handpiece")
        cat_stop = dk.get("drill_stop")
        cat_lengths = dk.get("available_drill_lengths_mm")
        if (
            not isinstance(cat_hp, dict)
            or not isinstance(cat_stop, dict)
            or not isinstance(cat_drills, list)
            or len(cat_drills) < 3
            or not isinstance(cat_lengths, list)
            or not cat_lengths
        ):
            return None
        hp_ref = _strict_identifier(cat_hp.get("ref"))
        hp_kit_ref = _strict_identifier(cat_hp.get("kit_ref"))
        hp_source = _strict_identifier(cat_hp.get("source"))
        if hp_ref is None or hp_kit_ref is None or hp_source is None or is_untrusted_kit_source(hp_source):
            return None
        hp = HandpiecePreset(
            hp_ref,
            hp_kit_ref,
            float(cat_hp["short_mm"]),
            float(cat_hp["long_mm"]),
            hp_source,
        )
        drill_stop = DrillStopSpec(
            float(cat_stop["inner_diameter_mm"]),
            float(cat_stop["outer_diameter_mm"]),
            float(cat_stop["min_wall_mm"]),
            float(cat_stop["opening_angle_deg"]),
        )
        drill_specs: List[DrillSpec] = []
        for st in cat_drills:
            if not isinstance(st, dict):
                return None
            raw_step_idx = st.get("step_index")
            if "step_index" in st and (type(raw_step_idx) is not int or raw_step_idx < 1):
                return None
            d_ref = _strict_identifier(st.get("drill_ref"))
            d_role = _strict_identifier(st.get("role"))
            if d_ref is None or d_role is None:
                return None
            drill_specs.append(
                DrillSpec(
                    d_ref,
                    d_role,
                    float(st["diameter_mm"]),
                    float(st["working_length_mm"]),
                    step_index=raw_step_idx if "step_index" in st else None,
                )
            )
        drills = tuple(drill_specs)
        kit = ProtocolKitSpec(
            float(dk["drill_tip_length_mm"]),
            tuple(float(x) for x in cat_lengths),
            kit_ref,
            tuple(compat_refs),
            hp,
            implant_ref=catalog_ref,
            sleeve_ref=sleeve_ref,
            source=kit_source,
            catalog_version=meta_ver,
            drills=drills,
            guidance_type=dk["guidance_type"],
            drill_stop=drill_stop,
            enforce_declared_order=True,
            document_revision=doc_rev,
            document_pdf_sha256=doc_pdf_sha,
        )
        if is_simulated_kit(kit):
            return None

        plan = pose.to_plan()
        apex_val = (
            float(matched.apex_diameter_mm)
            if getattr(matched, "apex_diameter_mm", None) is not None
            else float(matched.diameter_mm)
        )
        imp_saved = {
            "catalog_ref": catalog_ref,
            "component": "implant",
            "diameter_mm": float(matched.diameter_mm),
            "length_mm": float(matched.length_mm),
            "apex_diameter_mm": apex_val,
        }
        slv_saved = dict(catalog_ref=sleeve_ref, component="sleeve", **asdict(sleeve))
        saved_doc = {
            "schema_version": 11,
            "units": "mm",
            "catalog_version": meta_ver,
            "kit_ref": kit_ref,
            "handpiece": asdict(hp),
            "components": [imp_saved, slv_saved],
        }
        current_doc = {
            "units": "mm",
            "catalog_version": meta_ver,
            "items": [dict(imp_saved, ref=catalog_ref)],
            "components": [dict(slv_saved, ref=sleeve_ref)],
        }
        review = review_catalog(saved_doc, current_doc)
        seq = build_drilling_sequence(plan, sleeve, kit, review)
        if _verify_real_catalog_match(pose, seq) is not None:
            return None
        return seq
    except Exception:  # noqa: BLE001 - fail closed -> MISSING_KIT without crashing UI
        return None


ACTOR_REQUIRED_MESSAGE_VI = "Chưa xác định được người duyệt tại máy — không gọi cổng duyệt."
# Huy 11/12: bỏ ô nhập mã bác sĩ. Người duyệt = người đang ngồi máy (mã cố định trong config/reviewers.json);
# cổng duyệt tay từng bước giữ nguyên (người dùng vẫn phải tự bấm Duyệt), AI/agent vẫn bị chặn trong gate.
LOCAL_CLINICIAN_ID = "BAC-SI-TAI-MAY"

# A11-15: hai chế độ quy trình (mặc định Trải nghiệm trong Slicer; ShellSession tự nó mặc định "audit").
WORKFLOW_COMBO_ITEMS = (
    ("Trải nghiệm / Demo nội bộ", "demo"),
    ("Kiểm định chặt (Clinical Audit)", "audit"),
)
DEFAULT_CASE_KEY = "real_lower"
# Bề rộng panel trái: ưu tiên 28% cửa sổ, tối đa 30% (3D + 3 MPR chiếm >= 70%).
PANEL_PREFERRED_FRACTION = 0.26
PANEL_MAX_FRACTION = 0.30
PANEL_MIN_PX = 300
LINE_PX = 16  # chiều cao một dòng chữ 12px (xấp xỉ) để chặn chiều cao nhãn dài

PANEL_QSS = """
QWidget#ImplantVNPanelRoot { font-size: 12px; }
QLabel#ivnBadge { background-color: #92400e; color: #ffffff; font-weight: bold; font-size: 11px; padding: 2px 6px; border-radius: 3px; }
QLabel#ivnBadge[audit="true"] { background-color: #1e3a5f; }
QLabel#ivnHint { font-size: 11px; }
QLabel#ivnStepTitle { font-weight: bold; }
QLabel#ivnMissing { background-color: #fef3c7; color: #78350f; padding: 3px; border-radius: 3px; }
QPushButton { min-height: 24px; padding: 2px 6px; }
QPushButton#ivnStep { text-align: left; min-height: 22px; font-size: 11px; padding: 2px 6px; }
QPushButton#ivnStep:checked { background-color: #1d4ed8; color: #ffffff; font-weight: bold; }
"""


_BONE_SEGMENT_IDS = ("ivn_bone", "ivn_mandible", "ivn_maxilla")
_AUTO_TRANSLUCENT_BONE_STEPS = frozenset({3, 7})
_AUTO_TRANSLUCENT_BONE_OPACITY = 0.40
_DEFAULT_BONE_OPACITY = 0.45


def _format_clinician_gate_note(note_vi: str) -> str:
    """Replace slash/colon gate tokens (e.g. ``Gate C/D:``) with clean Vietnamese so zero ``phi_text`` regex hits."""
    text = str(note_vi or "")
    for raw, clean in (
        ("Gate C/D:", "Cổng C–D —"),
        ("Gate A:", "Cổng A —"),
        ("Gate B:", "Cổng B —"),
    ):
        text = text.replace(raw, clean)
    return text


def _chairside_step_subtitle(
    step: Any,
    bundle: Any = None,
    *,
    fdi: Any = None,
) -> str:
    """Clean clinician-facing subtitle for Step headers (no internal gate IDs, English 'canal', or phantom FDI)."""
    idx = getattr(step, "index", None)
    pathway = getattr(bundle, "pathway", None) if bundle is not None else None
    fdi_suffix = ""
    if isinstance(fdi, int) and not isinstance(fdi, bool) and fdi > 0:
        fdi_suffix = f" (vị trí răng R{fdi})"
    if idx == 3:
        if pathway == "mandible":
            return f"Rà soát xương hàm dưới, răng kế cận và ống thần kinh hàm dưới{fdi_suffix}."
        if pathway == "maxilla":
            return f"Rà soát xương hàm trên, răng kế cận và xoang hàm{fdi_suffix}."
        return f"Rà soát xương, răng kế cận và ống thần kinh hàm dưới hoặc xoang hàm{fdi_suffix}."
    if idx == 4:
        return "Kiểm tra độ khớp cứng giữa lưới IOS và CBCT trên ít nhất 3 vùng răng."
    if idx == 7:
        return f"Xác nhận phương án đặt trụ implant và kế hoạch ghép xương (nếu cần){fdi_suffix}."
    return _format_clinician_gate_note(getattr(step, "gate_note_vi", ""))


_CATALOG_PATH_WITH_FILE_RE = re.compile(
    r"\bfile\s+config/catalogs/real_catalog\.local\.json",
    re.IGNORECASE,
)

_CLINICAL_THRESHOLD_LABELS_VI: Tuple[Tuple[str, str], ...] = (
    ("registration.max_heldout_tre_mm", "sai số đích kiểm tra đăng ký tối đa (mm)"),
    ("registration.max_surface_rms_mm", "sai số bề mặt đăng ký tối đa (mm)"),
    ("registration.min_icp_fitness", "độ khớp bề mặt đăng ký tối thiểu"),
    ("registration.max_landmark_drift_mm", "độ lệch mốc đăng ký tối đa (mm)"),
    ("registration.min_landmark_pairs", "số cặp mốc đăng ký tối thiểu"),
    ("registration.min_landmark_spread_ratio", "độ phân bố mốc đăng ký tối thiểu"),
    ("registration.max_scale_deviation", "độ lệch tỷ lệ đăng ký tối đa"),
    ("registration.min_reference_teeth", "số răng tham chiếu tối thiểu"),
    ("stability.max_dispersion_translation_mm", "độ phân tán tịnh tiến tối đa (mm)"),
    ("stability.max_dispersion_rotation_deg", "độ phân tán góc xoay tối đa (độ)"),
    ("canal.radius_mm", "bán kính ống thần kinh (mm)"),
    ("sinus.air_threshold", "ngưỡng khí xoang hàm"),
    ("sinus.bone_threshold", "ngưỡng xương sàn xoang"),
    ("sinus.error_budget_mm", "ngân sách sai số đo xoang (mm)"),
    ("measurement.error_budget_mm", "ngân sách sai số đo xương (mm)"),
    ("measurement.min_wall_mm", "bề dày thành xương tối thiểu (mm)"),
    ("prosthetic.cement_spacer_mm", "khoảng hở xi măng mão sứ (mm)"),
    ("prosthetic.screw_channel_diameter_mm", "đường kính lỗ vít mão (mm)"),
    ("crown_tibase.min_thickness_mm", "độ dày tối thiểu mão trên Ti-base (mm)"),
    ("safety.min_implant_nerve_distance_mm", "khoảng cách an toàn implant – ống thần kinh (mm)"),
    ("safety.min_implant_implant_distance_mm", "khoảng cách tối thiểu giữa hai implant (mm)"),
    ("safety.max_implant_axis_angle_deg", "góc nghiêng trục implant tối đa (độ)"),
    ("safety.min_adjacent_tooth_distance_mm", "khoảng cách an toàn implant – răng kế cận (mm)"),
    ("safety.drill_tip_length_mm", "chiều dài đầu mũi khoan (mm)"),
    ("layers.safety_margin_mm", "biên an toàn hiển thị (mm)"),
    ("decision.min_bone_wall_effective_mm", "bề dày thành xương hiệu dụng tối thiểu (mm)"),
    ("decision.bone_containment_ratio_min", "tỷ lệ ôm xương tối thiểu"),
    ("plan_tolerance.position_mm", "dung sai vị trí kế hoạch (mm)"),
    ("plan_tolerance.angle_deg", "dung sai góc kế hoạch (độ)"),
)

_THRESHOLD_KEY_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = tuple(
    (
        re.compile(rf"(?:\bT\d{{2}}\s+)?{re.escape(key)}(?:\s*\([^)]*\))?", re.IGNORECASE),
        label_vi,
    )
    for key, label_vi in _CLINICAL_THRESHOLD_LABELS_VI
)

_AUDIT_STATE_BADGE_SHORT_VI: Dict[str, str] = {
    "Bị khóa": "Khóa",
    "Bản nháp AI": "AI",
    "AI tạo": "AI",
    "Đang rà soát": "Rà soát",
    "Bác sĩ đã sửa": "Đã sửa",
    "Đã chỉnh": "Đã sửa",
    "Đã duyệt": "Duyệt",
    "Từ chối": "Từ chối",
    "Bị từ chối": "Từ chối",
    "Cần rà soát lại": "Xem lại",
    "Lỗi thời": "Xem lại",
}

_AUDIT_LOG_STATE_VI: Dict[str, str] = {
    "": "Khởi tạo",
    "None": "Khởi tạo",
    "draft_ai": "Bản nháp AI",
    "in_review": "Đang rà soát",
    "clinician_edited": "Bác sĩ đã chỉnh",
    "approved": "Đã duyệt",
    "rejected": "Đã từ chối",
    "superseded": "Cần rà soát lại",
}

_AUDIT_ARTIFACT_VI: Dict[str, str] = {
    "cbct": "Dữ liệu CBCT",
    "ios": "Dữ liệu IOS",
    "segmentation": "Phân đoạn giải phẫu",
    "fdi": "Vị trí răng FDI",
    "canal": "Ống thần kinh",
    "sinus": "Xoang hàm",
    "registration": "Ghép IOS–CBCT",
    "bone_measure": "Đo xương",
    "prosthetic": "Phục hình / mão ảo",
    "implant_candidates": "Ứng viên implant",
    "guide": "Máng hướng dẫn",
    "decision": "Quyết định lâm sàng",
    "report": "Báo cáo tổng hợp",
}

_AUDIT_NOTE_VI: Dict[str, str] = {
    "create": "tạo mới",
    "begin_review": "bắt đầu rà soát",
    "clinician_edit": "bác sĩ chỉnh sửa",
    "approve": "phê duyệt",
    "reject": "từ chối",
    "supersede": "cần rà soát lại",
}


def _sanitize_catalog_path_note(text: str) -> str:
    """Replace raw local config paths & dotted threshold keys with clean Vietnamese copy."""
    out = text.replace(
        "Thiếu catalog implant tại máy: config/catalogs/real_catalog.local.json",
        "Thiếu catalog implant thật tại máy (cần nạp file cấu hình catalog hãng)",
    )
    out = _CATALOG_PATH_WITH_FILE_RE.sub(
        lambda m: f"{m.group(0)[:4]} cấu hình catalog hãng tại máy",
        out,
    )
    out = out.replace(
        "config/catalogs/real_catalog.local.json",
        "file cấu hình catalog hãng tại máy",
    )
    out = out.replace(
        "File giá trị đã duyệt: Chưa có file giá trị đã duyệt: real_case_unlock.local.json",
        "Chưa có bộ ngưỡng lâm sàng được bác sĩ duyệt",
    )
    out = out.replace(
        "Chưa có file giá trị đã duyệt: real_case_unlock.local.json",
        "Chưa có bộ ngưỡng lâm sàng được bác sĩ duyệt",
    )
    out = out.replace(
        "File giá trị đã duyệt: Chưa có file giá trị đã duyệt:",
        "Chưa có bộ ngưỡng lâm sàng được bác sĩ duyệt:",
    )
    for raw_path, clean_vi in (
        ("config/catalogs/catalog_registry.local.json", "danh bạ catalog hãng tại máy"),
        ("config\\catalogs\\catalog_registry.local.json", "danh bạ catalog hãng tại máy"),
        ("catalog_registry.local.json", "danh bạ catalog hãng tại máy"),
        ("config/catalogs/real_catalog.local.json", "file cấu hình catalog hãng tại máy"),
        ("config\\catalogs\\real_catalog.local.json", "file cấu hình catalog hãng tại máy"),
        ("config/real_case_unlock.local.json", "bộ ngưỡng lâm sàng đã duyệt tại máy"),
        ("config\\real_case_unlock.local.json", "bộ ngưỡng lâm sàng đã duyệt tại máy"),
        ("real_case_unlock.local.json", "bộ ngưỡng lâm sàng đã duyệt tại máy"),
        ("config/real_price_list.local.json", "bảng giá tại máy"),
        ("config\\real_price_list.local.json", "bảng giá tại máy"),
        ("real_price_list.local.json", "bảng giá tại máy"),
        ("real_catalog.local.json", "cấu hình catalog hãng tại máy"),
    ):
        out = out.replace(raw_path, clean_vi)
    for pat, label_vi in _THRESHOLD_KEY_PATTERNS:
        out = pat.sub(label_vi, out)
    return out


def _format_clinician_missing_note(step_idx: int, note: str) -> str:
    """Sanitize raw config paths/keys, deduplicate nested prefixes, and bullet multi-item lists."""
    text = str(note or "").strip()
    if not text:
        return ""
    text = _sanitize_catalog_path_note(text)
    dup_prefix = f"Bước {step_idx} đang khóa vì thiếu dữ liệu: "
    if text.startswith(dup_prefix):
        rest = text[len(dup_prefix):].strip()
        if rest.startswith(f"Bước {step_idx}"):
            text = rest
    if "; " in text:
        marker = "còn thiếu: "
        if marker in text:
            head, tail = text.split(marker, 1)
            items = [item.strip() for item in tail.split(";") if item.strip()]
            if len(items) >= 2:
                text = f"{head}{marker}\n• " + "\n• ".join(items)
        else:
            items = [item.strip() for item in text.split(";") if item.strip()]
            if len(items) >= 2:
                text = "\n• " + "\n• ".join(items)
    return "Thiếu để dùng đầy đủ: " + text


_AUDIT_STEP_SHORT_TITLES_VI: Dict[str, str] = {
    "Đo xương & Chất lượng xương định tính": "Đo & Chất lượng xương",
    "Thiết kế mão ảo & Khớp cắn tĩnh": "Mão ảo & Khớp cắn tĩnh",
    "Ứng viên Implant, Thiếu xương & Mô phỏng ghép": "Ứng viên trụ & Ghép xương",
    "So sánh phương án & Chốt kế hoạch": "So sánh & Chốt kế hoạch",
    "Tư vấn & Xuất báo cáo tiếng Việt": "Tư vấn & Xuất báo cáo",
}


def _format_audit_step_button_text(status: Any, available: bool) -> Tuple[str, str]:
    """Return compact button text + full tooltip for Audit-mode step buttons."""
    lock_prefix = "🔓" if available else "🔒"
    raw_title = str(getattr(status, "title_vi", "") or "").strip()
    mapped_title = _AUDIT_STEP_SHORT_TITLES_VI.get(raw_title)
    if mapped_title is not None:
        short_title = mapped_title
    elif len(raw_title) <= 29:
        short_title = raw_title
    else:
        head = raw_title[:28]
        if " " in head and not raw_title[28:29].isspace():
            head = head.rsplit(" ", 1)[0]
        short_title = head.rstrip(" ,;-–—·") + "…"
    state_label = str(getattr(status, "state_label_vi", "") or "").strip()
    short_badge = _AUDIT_STATE_BADGE_SHORT_VI.get(state_label, state_label)
    if not available and short_badge not in ("Khóa", "Từ chối"):
        short_badge = "Khóa"
    provenance = str(getattr(status, "provenance_badge", "") or "").strip()
    btn_text = _mn(f"{lock_prefix} {status.index}. {short_title} [{short_badge}]")
    tooltip = f"{status.index}. {raw_title} — [{state_label}] {provenance}".strip()
    return btn_text, tooltip


def _format_audit_log_entry_vi(ev: Any) -> str:
    """Format a ReviewGraph log event as readable clinician Vietnamese."""
    if not isinstance(ev, dict):
        return str(ev or "")
    ts = str(ev.get("t", "") or "")
    art_raw = str(ev.get("artifact", "") or "")
    art_vi = _AUDIT_ARTIFACT_VI.get(art_raw, art_raw)
    src_raw = "" if ev.get("from") is None else str(ev.get("from"))
    dst_raw = "" if ev.get("to") is None else str(ev.get("to"))
    src_vi = _AUDIT_LOG_STATE_VI.get(src_raw, src_raw)
    dst_vi = _AUDIT_LOG_STATE_VI.get(dst_raw, dst_raw)
    actor_raw = str(ev.get("by", "") or "")
    actor_vi = "Hệ thống" if actor_raw == "system" else (
        _sanitize_ui_status_text(_sanitize_catalog_path_note(actor_raw)) if actor_raw else "Chưa rõ"
    )
    note_raw = str(ev.get("note", "") or "")
    note_vi = _AUDIT_NOTE_VI.get(note_raw, note_raw)
    if note_vi and note_raw not in _AUDIT_NOTE_VI:
        note_vi = _sanitize_ui_status_text(_sanitize_catalog_path_note(note_vi))
    parts = [p for p in (ts, art_vi, f"{src_vi} → {dst_vi}", f"Người thực hiện: {actor_vi}") if p]
    if note_vi:
        parts.append(note_vi)
    return " | ".join(parts)


def _visible_fit_meshes(scene: Any) -> List[Any]:
    """Return only visible, registered IOS mesh nodes so floating raw arches do not skew 3D camera fit."""
    meshes = getattr(scene, "mesh_nodes", None) or ()
    selected: List[Any] = []
    for node in meshes:
        if node is None:
            continue
        get_parent = getattr(node, "GetParentTransformNode", None)
        if not callable(get_parent) or get_parent() is None:
            continue
        get_vis = getattr(node, "GetDisplayVisibility", None)
        if callable(get_vis) and not get_vis():
            continue
        selected.append(node)
    return selected


def _mn(text: str) -> str:
    """Thoát ký tự '&' (Qt coi là phím tắt và nuốt mất)."""
    return text.replace("&", "&&")


def show_phantom_enabled() -> bool:
    """Phantom R46/R16 chỉ hiện khi đặt IVN_SHOW_PHANTOM=1 (test/kiểm thử), hoặc khi không có ca thật nào."""
    return os.environ.get("IVN_SHOW_PHANTOM", "").strip() == "1"


def case_combo_entries(real_available: bool, show_phantom: bool) -> List[Any]:
    """Danh sách (nhãn, mã ca) cho ô chọn ca: ca thật luôn đứng đầu; phantom chỉ khi bật hoặc không có ca thật."""
    entries: List[Any] = []
    if real_available:
        entries += [(REAL_COMBO_LABELS[k], k) for k in REAL_CASE_KEYS]
    if show_phantom or not real_available:
        entries += [("R46 (phantom hàm dưới, ống thần kinh)", "r46"), ("R16 (phantom hàm trên, xoang)", "r16")]
    return entries


def panel_width_for(window_width: int) -> int:
    """Bề rộng panel trái (px) cho cửa sổ rộng ``window_width``: ~28%, không vượt 30%."""
    w = max(0, int(window_width))
    return int(max(min(PANEL_MIN_PX, PANEL_MAX_FRACTION * w), PANEL_PREFERRED_FRACTION * w))


class ImplantVNShellView:
    """Builds and refreshes the Vietnamese 9-step UI + mode toggle + 10-layer panel."""

    DEMO_STEPS = (1, 3, 4, 5, 6, 7, 9)

    def __init__(
        self,
        session: ShellSession,
        parent: Any = None,
        demo_loader: Optional[Callable[[str], Any]] = None,
        scene_loader: Optional[Callable[[Any], Any]] = None,
        scene_sync: Optional[Callable[[Any], None]] = None,
    ) -> None:
        self.session = session
        self._scene_loader = scene_loader  # A11-09: dựng cảnh MRML cho bundle khi mở phiên
        self._scene_sync = scene_sync
        self.session_adapter: Any = None
        self.session_panel: Any = None
        self.session_bundle_dir_provider: Optional[Callable[[Any], Path]] = None
        self.clinic_case_provider: Optional[Callable[[], Optional[tuple]]] = None
        self.parent = parent
        self.demo_loader = demo_loader
        self._demo_case_combo: Any = None
        self._demo_warning_label: Any = None
        self._badge_label: Any = None
        self._workflow_combo: Any = None
        self._tabs: Any = None
        self._load_btn: Any = None
        self._quick_buttons: Dict[str, Any] = {}
        self._missing_labels: Dict[int, Any] = {}
        self._review_controls: List[Any] = []
        self._review_boxes: List[Any] = []
        self._refresh_timer: Any = None
        self._refreshing = False
        self.chairside: Any = None
        self._loading = False
        self._closing = False
        self._shell_executor: Optional[ThreadPoolExecutor] = None
        self._load_gen: int = 0
        self._load_job: Any = None
        self._load_timer: Any = None
        self._load_stage_fn: Optional[Callable[[], None]] = None
        self._load_stage_timer: Any = None
        self._load_busy_held: bool = False
        self._pdf_gen: int = 0
        self._pdf_job: Any = None
        self._pdf_timer: Any = None
        self._pdf_busy_held: bool = False
        self._busy_depth: int = 0
        self._editor_pending_busy: bool = False
        self._last_max_main_thread_tick_ms: float = 0.0
        self._text_cache: Dict[int, str] = {}
        self._demo_texts: Dict[int, Any] = {}
        self._syncing_step_buttons = False
        self.root_widget: Any = None
        if _HAS_QT:
            self.decision_panel = DecisionPanelPlaceholder()
        else:
            try:
                self.decision_panel = DecisionPanelPlaceholder()
            except AttributeError:
                # Headless PythonSlicer ships a stub ``qt`` module lacking QWidget.
                panel = object.__new__(DecisionPanelPlaceholder)
                panel.context = None
                panel.read_only = False
                panel.presenter = None
                panel.panel_widget = None
                panel.widget = None
                panel._info_label = None
                panel._status_label = None
                self.decision_panel = panel
        self._step_buttons: Dict[int, Any] = {}
        self._step_gate_notes: Dict[int, Any] = {}
        self._last_stage_timings_ms: Dict[str, float] = {}
        self._step_stack: Any = None
        self._mode_combo: Any = None
        self._clinician_input: Any = None
        self._banner_label: Any = None
        self._status_label: Any = None
        self._busy_progress: Any = None
        self._busy_cursor_active: bool = False
        self._next_step_label: Any = None
        self._real_fdi_box: Any = None
        self._real_fdi_label: Any = None
        self._real_fdi_combo: Any = None
        self._real_fdi_btn: Any = None
        self._audit_text: Any = None
        self._layer_checkboxes: Dict[str, Any] = {}
        self._layer_sliders: Dict[str, Any] = {}
        self._edit_controls: List[Any] = []
        self._aug_phase_combo: Any = None
        self._margin_status_label: Any = None
        self.implant_edit_panel: Optional[ImplantEditPanel] = None
        self.guide_window_panel: Any = None
        self.canal_panel: Any = None  # A10-03
        self.reg_panel: Any = None  # A10-05
        self.sinus_panel: Any = None  # A10-08
        self.ai_studio_panel: Any = None
        self._ai_studio_bundle_ref: Any = None
        self.pano_box = self.pano_panel = None
        self.tooth_seg_box = self.tooth_seg_panel = None
        self.mesh_io_box = self.mesh_io_panel = None
        self.xnav_export_button: Any = None  # A11-12
        self.guide_export_panel: Any = None  # A10-06
        self.prosthetic_panel: Any = None
        self.pdf_export_button: Any = None
        self.pdf_output_dir = Path.home() / "ImplantVN_demo_reports"
        self.selected_drill_kit_ref: Optional[str] = None
        self.drilling_sequence_provider: Optional[Callable[[], Any]] = self._resolve_real_drilling_sequence
        self.reslice_measure_panel: Any = None  # A10-02
        self.ios_close_panel: Optional[IOSClosePanel] = None
        self.case_qc_dashboard: Any = None
        self.case_qc_state: Any = None
        self._case_picker: Any = None
        self._quick_row_widget: Any = None
        self._case_picker_toggle_btn: Any = None
        self._case_picker_expanded: bool = False
        self._bone_opacity_user_adjusted: bool = False
        self._refresh_listeners: List[Callable[[], None]] = []

        if _HAS_QT:
            self._build_ui()
            self.refresh()

    def _resolve_real_drilling_sequence(self) -> Any:
        return build_verified_drilling_sequence_for_session(
            self.session,
            selected_kit_ref=getattr(self, "selected_drill_kit_ref", None),
        )

    def _provide_drilling_sequence(self) -> Any:
        provider = getattr(self, "drilling_sequence_provider", None)
        return provider() if callable(provider) else None

    def add_refresh_listener(self, callback: Callable[[], None]) -> None:
        """Register an external UI chrome callback invoked after ``refresh()``."""
        if not any(cb is callback or cb == callback for cb in self._refresh_listeners):
            self._refresh_listeners.append(callback)

    def remove_refresh_listener(self, callback: Callable[[], None]) -> None:
        """Unregister an external UI chrome callback."""
        self._refresh_listeners = [
            cb for cb in self._refresh_listeners if cb is not callback and cb != callback
        ]

    def _build_ui(self) -> None:
        root = qt.QWidget(self.parent)
        root.setObjectName("ImplantVNPanelRoot")
        root.setStyleSheet(PANEL_QSS)
        root.setMinimumWidth(0)
        root.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        main_layout = qt.QVBoxLayout(root)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        # 1. MỘT huy hiệu mỏng (thay cho 2 banner đỏ) + chọn chế độ quy trình.
        self._badge_label = qt.QLabel("")
        self._badge_label.setObjectName("ivnBadge")
        self._badge_label.setWordWrap(True)
        main_layout.addWidget(self._badge_label)

        self._advanced = qt.QWidget()
        advanced = qt.QVBoxLayout(self._advanced)
        advanced.setContentsMargins(0, 0, 0, 0)
        wf_row = qt.QHBoxLayout()
        wf_row.addWidget(qt.QLabel("Chế độ:"))
        self._workflow_combo = qt.QComboBox()
        for label, key in WORKFLOW_COMBO_ITEMS:
            self._workflow_combo.addItem(label, key)
        self._workflow_combo.setCurrentIndex(max(0, self._workflow_combo.findData(self.session.workflow_mode)))
        self._workflow_combo.currentIndexChanged.connect(self._on_workflow_changed)
        wf_row.addWidget(self._workflow_combo, 1)
        advanced.addLayout(wf_row)

        # 2. Chọn ca: ca thật mặc định; nút mở nhanh hàm dưới/trên (tự thu gọn khi đã mở ca).
        self._demo_case_combo = qt.QComboBox()
        self._demo_case_combo.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        if hasattr(self._demo_case_combo, "setSizeAdjustPolicy") and hasattr(
            qt.QComboBox, "AdjustToMinimumContentsLengthWithIcon"
        ):
            self._demo_case_combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for label, key in case_combo_entries(real_samples_available(), show_phantom_enabled()):
            self._demo_case_combo.addItem(label, key)
        self._demo_case_combo.currentIndexChanged.connect(self._sync_combo_tooltip)
        self._sync_combo_tooltip()
        self._case_picker = qt.QWidget()
        picker = qt.QVBoxLayout(self._case_picker)
        picker.setContentsMargins(0, 0, 0, 0)
        picker.addWidget(self._demo_case_combo)
        self._quick_row_widget = qt.QWidget()
        quick = qt.QHBoxLayout(self._quick_row_widget)
        quick.setContentsMargins(0, 0, 0, 0)
        self._quick_buttons: Dict[str, Any] = {}
        for key, text in (("real_lower", "Mở Ca Mẫu Thật: Hàm dưới"), ("real_upper", "Mở Ca Mẫu Thật: Hàm trên")):
            b = qt.QPushButton(text)
            b.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            b.clicked.connect(lambda _c=False, k=key: self.open_case_async(k))
            quick.addWidget(b)
            self._quick_buttons[key] = b
            b.setVisible(self._demo_case_combo.findData(key) >= 0)
        self._case_picker_toggle_btn = qt.QPushButton("Chọn / Đổi ca…")
        self._case_picker_toggle_btn.setObjectName("ivnToggleCasePicker")
        self._case_picker_toggle_btn.setToolTip("Mở/thu gọn khu vực chọn ca mẫu hoặc ca DICOM + IOS.")
        self._case_picker_toggle_btn.clicked.connect(self._toggle_case_picker)
        self._case_picker_toggle_btn.setVisible(False)
        advanced.addWidget(self._case_picker_toggle_btn)
        advanced.addWidget(self._quick_row_widget)
        self._load_btn = qt.QPushButton("Nạp ca đã chọn")
        self._load_btn.clicked.connect(lambda _c=False: self._on_load_demo(allow_async=True))
        picker.addWidget(self._load_btn)
        advanced.addWidget(self._case_picker)

        self._status_label = qt.QLabel("")
        self._status_label.setWordWrap(True)
        self._status_label.setObjectName("ivnStatus")
        self._status_label.setAlignment(qt.Qt.AlignTop | qt.Qt.AlignLeft)
        advanced.addWidget(self._status_label)
        self._busy_progress = None
        if hasattr(qt, "QProgressBar"):
            busy_bar = qt.QProgressBar()
            busy_bar.setObjectName("ivnBusyProgress")
            busy_bar.setRange(0, 0)
            busy_bar.setTextVisible(False)
            if hasattr(busy_bar, "setMaximumHeight") and callable(busy_bar.setMaximumHeight):
                busy_bar.setMaximumHeight(6)
            busy_bar.setVisible(False)
            advanced.addWidget(busy_bar)
            self._busy_progress = busy_bar

        # 3. Hai tab: Quy trình | Kiểm định / Audit
        self._tabs = qt.QTabWidget()
        self._tabs.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        flow = qt.QWidget()
        flow_layout = qt.QVBoxLayout(flow)
        flow_layout.setContentsMargins(0, 4, 0, 0)
        flow_layout.setSpacing(4)

        # Danh sách bước: MỘT cột, mỗi bước một nút cao vừa phải.
        for step in STEPS:
            btn = qt.QPushButton(_mn(f"{step.index}. {step.title_vi}"))
            btn.setCheckable(True)
            btn.setObjectName("ivnStep")
            btn.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            # toggled (không phải clicked): AXPress/bàn phím/trình đọc màn hình chỉ gọi toggle().
            btn.toggled.connect(lambda checked, idx=step.index: self._on_step_toggled(idx, checked))
            flow_layout.addWidget(btn)
            self._step_buttons[step.index] = btn
        self._next_step_label = qt.QLabel("")
        self._next_step_label.setWordWrap(True)
        self._next_step_label.setObjectName("ivnHint")
        flow_layout.addWidget(self._next_step_label)

        self._step_stack = qt.QStackedWidget()
        self._step_stack.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        for step in STEPS:
            self._step_stack.addWidget(self._build_step_page(step))
        flow_layout.addWidget(self._step_stack)
        self._flow_layout = flow_layout

        # Lưu/Mở phiên + Hoàn tác/Làm lại (A11-09): nhóm gập, mặc định gập.
        sess_box = self._collapsible("Phiên ca: Lưu / Mở / Hoàn tác", collapsed=True)
        self._build_session_panel(sess_box.layout())
        flow_layout.addWidget(sess_box)

        # Chú giải lớp (10 lớp) + Trước/Sau ghép xương: gập sẵn.
        layers_box = self._collapsible(_mn("Lớp hiển thị 3D/MPR & Trước/Sau ghép xương"), collapsed=True)
        layers_layout = layers_box.layout()
        self._margin_status_label = qt.QLabel("")
        self._margin_status_label.setWordWrap(True)
        layers_layout.addWidget(self._margin_status_label)
        aug_bar = qt.QHBoxLayout()
        aug_bar.addWidget(qt.QLabel("Mô phỏng ghép xương:"))
        self._aug_phase_combo = qt.QComboBox()
        self._aug_phase_combo.addItem("Sau ghép (After)", "after")
        self._aug_phase_combo.addItem("Trước ghép (Before)", "before")
        self._aug_phase_combo.currentIndexChanged.connect(self._on_aug_phase_changed)
        aug_bar.addWidget(self._aug_phase_combo)
        layers_layout.addLayout(aug_bar)
        aug_note = qt.QLabel(AUGMENTATION_DISCLAIMER_VI)
        aug_note.setWordWrap(True)
        layers_layout.addWidget(aug_note)
        for spec in LAYER_SPECS:
            row = qt.QHBoxLayout()
            cb = qt.QCheckBox(spec.title_vi)
            cb.setChecked(spec.default_visible)
            cb.toggled.connect(lambda checked, lid=spec.layer_id: self._on_layer_toggled(lid, checked))
            slider = qt.QSlider(qt.Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(int(round(spec.default_opacity * 100)))
            slider.valueChanged.connect(lambda val, lid=spec.layer_id: self._on_layer_opacity(lid, val))
            row.addWidget(cb, 2)
            row.addWidget(slider, 1)
            layers_layout.addLayout(row)
            self._layer_checkboxes[spec.layer_id] = cb
            self._layer_sliders[spec.layer_id] = slider
        flow_layout.addWidget(layers_box)
        flow_layout.addStretch(1)
        self._tabs.addTab(flow, "Quy trình")

        # Tab phụ: kiểm định / audit / bảng gỡ lỗi.
        audit_tab = qt.QWidget()
        audit_layout = qt.QVBoxLayout(audit_tab)
        audit_layout.setContentsMargins(0, 4, 0, 0)
        view_row = qt.QHBoxLayout()
        view_row.addWidget(qt.QLabel("Chế độ xem:"))
        self._mode_combo = qt.QComboBox()
        self._mode_combo.addItem("Chế độ Bác sĩ", "clinician")
        self._mode_combo.addItem("Chế độ Tư vấn Bệnh nhân", "patient_consultation")
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        view_row.addWidget(self._mode_combo, 1)
        audit_layout.addLayout(view_row)
        self._banner_label = qt.QLabel(CLINICAL_DISCLAIMER_VI)
        self._banner_label.setWordWrap(True)
        audit_layout.addWidget(self._banner_label)
        self._demo_warning_label = qt.QLabel(DEMO_DISCLAIMER_VI)
        self._demo_warning_label.setWordWrap(True)
        audit_layout.addWidget(self._demo_warning_label)
        from .case_qc_dashboard import StudioCaseQcDashboard

        self.case_qc_dashboard = StudioCaseQcDashboard(
            on_navigate_step=self.go_step,
            on_refresh_requested=self._refresh_case_qc_dashboard,
            qt_module=qt,
            max_height=None,
            compact=True,
            use_inner_scroll=False,
        )
        audit_layout.addWidget(self.case_qc_dashboard.widget)
        audit_layout.addWidget(qt.QLabel("Lịch sử phiên bản & kiểm định:"))
        self._audit_text = qt.QPlainTextEdit()
        self._audit_text.setReadOnly(True)
        self._audit_text.setMinimumHeight(160)
        audit_layout.addWidget(self._audit_text)
        self._debug_layout = audit_layout
        audit_layout.addStretch(1)
        self._tabs.addTab(audit_tab, "Kiểm định")
        if hasattr(self._tabs, "setTabToolTip"):
            self._tabs.setTabToolTip(1, "Kiểm định / Audit")

        def _on_tab_changed(_i: int) -> None:
            self._refresh_audit_text()
            if getattr(self, "_closing", False):
                return
            cs = getattr(self, "chairside", None)
            if cs is not None and callable(getattr(cs, "reset_scroll", None)):
                cs.reset_scroll()

        self._tabs.currentChanged.connect(_on_tab_changed)

        # Tab 2 (sau Quy trình=0 và Kiểm định / Audit=1 — giữ nguyên tuyệt đối chỉ số 0/1).
        ai_tab = qt.QWidget()
        ai_layout = qt.QVBoxLayout(ai_tab)
        ai_layout.setContentsMargins(0, 4, 0, 0)
        from .ai_studio_panel import AIStudioPanel

        self.ai_studio_panel = AIStudioPanel(
            preview_only=self._ai_studio_preview_locked(),
            patient_consultation=(self.session.layers.mode != "clinician"),
            on_apply_proposal=self._apply_ai_studio_proposal,
            on_run_registration=self._run_ai_studio_registration,
            on_detect_sites=self._run_ai_studio_detect_sites,
            on_run_bone_profile=self._run_ai_studio_bone_profile,
            on_run_waxup=self._run_ai_studio_waxup,
            on_run_proposals=self._run_ai_studio_proposals,
            qt_module=qt,
        )
        ai_layout.addWidget(self.ai_studio_panel.widget)
        self._tabs.addTab(ai_tab, "AI Đề xuất (Nháp)")
        advanced.addWidget(self._tabs)
        from .chairside_panel import ChairsidePanel

        self.chairside = ChairsidePanel(self, main_layout)
        self.chairside.advanced.toggled.connect(self._refresh_pano)
        self.chairside.advanced.toggled.connect(self._drop_tooth_seg)
        self.guide_export_panel.on_change = self.chairside.refresh

        self._refresh_timer = qt.QTimer()
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(lambda: self.refresh())
        self.root_widget = root

    @staticmethod
    def _collapsible(title: str, collapsed: bool = True) -> Any:
        box = ctk.ctkCollapsibleButton()
        box.text = title
        box.collapsed = collapsed
        qt.QVBoxLayout(box)
        return box

    def _build_step_page(self, step: Any) -> Any:
        page = qt.QWidget()
        page.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        layout = qt.QVBoxLayout(page)
        layout.setContentsMargins(0, 2, 0, 0)
        title = qt.QLabel(f"Bước {step.index}: {step.title_vi}")
        if getattr(step, "f_codes", None) and hasattr(title, "setToolTip") and callable(title.setToolTip):
            title.setToolTip(f"Mã kiểm định: {', '.join(step.f_codes)}")
        title.setWordWrap(True)
        title.setObjectName("ivnStepTitle")
        note = qt.QLabel(_chairside_step_subtitle(step))
        note.setWordWrap(True)
        if hasattr(note, "setToolTip") and callable(note.setToolTip):
            note.setToolTip(_format_clinician_gate_note(step.gate_note_vi))
        if hasattr(self, "_step_gate_notes") and isinstance(self._step_gate_notes, dict):
            self._step_gate_notes[step.index] = note
        layout.addWidget(title)
        layout.addWidget(note)
        missing = qt.QLabel("")
        missing.setWordWrap(True)
        missing.setObjectName("ivnMissing")
        missing.setVisible(False)
        layout.addWidget(missing)
        self._missing_labels[step.index] = missing

        if step.index in self.DEMO_STEPS:
            box = self._collapsible("Chi tiết bước (bảng số liệu)", collapsed=True)
            text = qt.QPlainTextEdit()
            text.setReadOnly(True)
            text.setMinimumHeight(140)
            text.setPlainText(DEMO_DISCLAIMER_VI)
            box.layout().addWidget(text)
            layout.addWidget(box)
            self._demo_texts[step.index] = text
        if step.index == 2:
            self.pano_box = self._collapsible(_mn("Cung hàm & Pano / CPR · NHÁP"), collapsed=True)
            self.pano_box.toggled.connect(self._refresh_pano)
            layout.addWidget(self.pano_box)
            self._build_real_fdi_box(layout)
        if step.index == 9:
            export_btn = qt.QPushButton("Xuất báo cáo PDF (qua cổng duyệt)")
            export_btn.clicked.connect(lambda _c=False: self._on_export_pdf())
            layout.addWidget(export_btn)
            self._edit_controls.append(export_btn)
            self.pdf_export_button = export_btn
            xnav_btn = qt.QPushButton("Xuất XNav (NGHIÊN CỨU)")  # A11-12 G02/G05: RESEARCH ONLY, qua cổng duyệt như PDF
            xnav_btn.clicked.connect(lambda _c=False: self._on_export_xnav())
            layout.addWidget(xnav_btn)
            self._edit_controls.append(xnav_btn)
            self.xnav_export_button = xnav_btn
        if step.index == 7:  # A10-01: chỉnh tay implant (panel riêng ở ui/implant_edit.py)
            self.implant_edit_panel = ImplantEditPanel(
                self.session, self._actor_id, self._on_pose_change, on_commit=self._on_implant_commit
            )
            self.implant_edit_panel.on_pending_changed = self._sync_editor_pending_busy
            layout.addWidget(self.implant_edit_panel.widget)
            self.guide_window_panel = GuideWindowPanel(on_change=self._on_windows_changed)  # A11-05: cửa sổ máng + hốc bậc thang (nháp)
            layout.addWidget(self.guide_window_panel.widget)
            from .guide_export_panel import attach_guide_export_panel  # A10-06: luồng máng đầu-cuối -> STL (nháp)

            self.guide_export_panel = attach_guide_export_panel(
                layout,
                self.session,
                ios_provider=self._registered_ios_model,
                pose_provider=self.session.current_real_pose,
                actor_provider=self._actor_id,
                drilling_sequence_provider=self._provide_drilling_sequence,
            )
            self.guide_export_panel.on_preview_published = self._focus_3d_camera_on_pose
            self.guide_export_panel.on_busy_changed = self._on_child_panel_busy
        if step.index == 3:  # A10-03: sửa ống thần kinh hàm dưới (panel riêng ở ui/canal_panel.py)
            from .canal_panel import attach_canal_panel

            self.canal_panel = attach_canal_panel(layout, self.session, self._actor_id, self.request_refresh)
        if step.index == 3:  # A10-08: hạt giống xoang + ROI + RBH xem trước (ESTIMATED, đường hàm trên)
            from .sinus_panel import register_sinus_step

            self.sinus_panel = register_sinus_step(self.session, layout)
            if self.sinus_panel is not None:
                self.sinus_panel.on_result_applied = lambda _res: self._focus_3d_camera_on_step3_roi()
            self.tooth_seg_box = self._collapsible("Tách từng răng 3D · NHÁP", collapsed=True)
            self.tooth_seg_box.toggled.connect(self._refresh_tooth_seg)
            layout.addWidget(self.tooth_seg_box)
        if step.index == 5:  # A10-02/A10-04: MPR trục implant + đo xương thủ công
            from .reslice_measure_panel import attach_reslice_measure_panel

            from .real_seed_panel import RealSeedPanel  # A11-14: mốc L8 ca thật

            self.real_seed_panel = RealSeedPanel(self.session, self._actor_id, self.request_refresh)
            layout.addWidget(self.real_seed_panel.widget)
            self.reslice_measure_panel = attach_reslice_measure_panel(
                self, layout, pose_provider=lambda: self.session.real_seed if self.session.is_real_case() else None)
        if step.index == 4:  # A10-05/A11-02: đăng ký IOS-CBCT (QC chặn duyệt qua session.approval_blocker)
            from .reg_panel import attach_reg_panel

            self.reg_panel = attach_reg_panel(self, layout)
        if step.index == 4:  # A11-07: đóng lưới IOS hở (ESTIMATED) + V2-46: nhập/xuất & QC lưới tùy chọn
            self.ios_close_panel = IOSClosePanel(self.session, self.request_refresh)
            layout.addWidget(self.ios_close_panel.widget)
            self.mesh_io_box = self._collapsible(_mn("Nhập / Xuất & QC lưới (STL / PLY / OBJ · NHÁP)"), collapsed=True)
            self.mesh_io_box.toggled.connect(self._refresh_mesh_io)
            layout.addWidget(self.mesh_io_box)
        if step.index == 8 and self.decision_panel.widget is not None:
            layout.addWidget(self.decision_panel.widget)

        if step.index == 6:  # A11-06: phục hình (margin / đáy mão / mão trên Ti-base), panel riêng ở ui/prosthetic_panel.py
            from .prosthetic_panel import ProstheticPanel

            self.prosthetic_panel = ProstheticPanel(
                self.session, self._actor_id, self.request_refresh, ios_provider=self._registered_ios_model)
            layout.addWidget(self.prosthetic_panel.widget)

        # Rà soát/duyệt: chỉ cho chế độ "Kiểm định chặt" (ẩn trong chế độ Trải nghiệm).
        rbox = self._collapsible(_mn("Rà soát & duyệt bước (Kiểm định chặt)"), collapsed=False)
        grid = qt.QGridLayout()
        review_btn = qt.QPushButton("Bắt đầu rà soát")
        edit_btn = qt.QPushButton("Đánh dấu đã sửa")
        approve_btn = qt.QPushButton("Duyệt bước này")
        reject_btn = qt.QPushButton("Từ chối")

        review_btn.clicked.connect(lambda _c=False, idx=step.index: self._on_begin_review(idx))
        edit_btn.clicked.connect(lambda _c=False, idx=step.index: self._on_mark_edited(idx))
        approve_btn.clicked.connect(lambda _c=False, idx=step.index: self._on_approve_step(idx))
        reject_btn.clicked.connect(lambda _c=False, idx=step.index: self._on_reject_step(idx))

        for n, btn in enumerate((review_btn, edit_btn, approve_btn, reject_btn)):
            btn.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            grid.addWidget(btn, n // 2, n % 2)
            self._edit_controls.append(btn)
            self._review_controls.append(btn)
        rbox.layout().addLayout(grid)
        self._review_boxes.append(rbox)
        layout.addWidget(rbox)
        layout.addStretch(1)
        return page

    def _drop_pano(self) -> None:
        panel, self.pano_panel = getattr(self, "pano_panel", None), None
        if panel is not None:
            self.pano_box.layout().removeWidget(panel.widget)
            panel.dispose()
        box = getattr(self, "pano_box", None)
        if box is not None and not box.collapsed:
            box.collapsed = True

    def _refresh_pano(self, *_args: Any) -> None:
        box = getattr(self, "pano_box", None)
        if box is None:
            return
        if (self._closing or self._loading or self.session.current_step != 2
                or not self.chairside.advanced.checked):
            self._drop_pano()
            return
        from .pano_panel import PanoPanel

        allowed = PanoPanel.available(self.session)
        box.setEnabled(allowed)
        box.setToolTip("" if allowed else "Cần CBCT của ca đang mở và chế độ bác sĩ.")
        if box.collapsed or not allowed or (self.pano_panel is not None and not self.pano_panel.active()):
            self._drop_pano()
            return
        if self.pano_panel is None:
            self.pano_panel = PanoPanel(self.session)
            box.layout().addWidget(self.pano_panel.widget)
        self.pano_panel.refresh()

    def _drop_tooth_seg(self, *_args: Any) -> None:
        panel, self.tooth_seg_panel = getattr(self, "tooth_seg_panel", None), None
        if panel is not None:
            self.tooth_seg_box.layout().removeWidget(panel.widget)
            panel.dispose()
        if getattr(self, "tooth_seg_box", None) is not None:
            self.tooth_seg_box.collapsed = True

    def _refresh_tooth_seg(self, *_args: Any) -> None:
        box = getattr(self, "tooth_seg_box", None)
        if box is None:
            return
        if self._closing or self._loading or self.session.current_step != 3:
            if self.tooth_seg_panel is not None:
                self._drop_tooth_seg()
            return
        from .tooth_seg_panel import ToothSegPanel

        allowed = ToothSegPanel.available(self.session)
        box.setEnabled(allowed)
        box.setToolTip("" if allowed else "Cần phân đoạn răng của hàm đang mở ở Bước 3.")
        panel = self.tooth_seg_panel
        if panel is not None and (box.collapsed or not panel.active()):
            self._drop_tooth_seg()
        elif panel is None and allowed and not box.collapsed:
            self.tooth_seg_panel = ToothSegPanel(self.session)
            box.layout().addWidget(self.tooth_seg_panel.widget)

    def _drop_mesh_io(self, *_args: Any) -> None:
        panel, self.mesh_io_panel = getattr(self, "mesh_io_panel", None), None
        if panel is not None:
            if getattr(self, "mesh_io_box", None) is not None and panel.widget is not None:
                self.mesh_io_box.layout().removeWidget(panel.widget)
            panel.dispose()
        box = getattr(self, "mesh_io_box", None)
        if box is not None and not box.collapsed:
            box.collapsed = True

    def _refresh_mesh_io(self, *_args: Any) -> None:
        box = getattr(self, "mesh_io_box", None)
        if box is None:
            return
        if self._closing or self._loading or self.session.current_step != 4:
            if self.mesh_io_panel is not None:
                self._drop_mesh_io()
            return
        from .mesh_io_panel import MeshIOPanel

        allowed = MeshIOPanel.available(self.session)
        box.setEnabled(allowed)
        box.setToolTip("" if allowed else "Cần ca đang mở ở chế độ bác sĩ (không chỉ đọc) tại Bước 4.")
        panel = self.mesh_io_panel
        if panel is not None and (box.collapsed or not allowed or not panel.active()):
            self._drop_mesh_io()
        elif panel is None and allowed and not box.collapsed:
            self.mesh_io_panel = MeshIOPanel(self.session, self.request_refresh, parent=box)
            box.layout().addWidget(self.mesh_io_panel.widget)
        elif panel is not None:
            panel.refresh()

    # --- A11-09: phiên ca + Hoàn tác/Làm lại (logic ở ui/session_adapter.py) ---------
    def _build_session_panel(self, layout: Any) -> None:
        from .session_adapter import ShellSessionAdapter, default_bundle_dir
        from .session_panel import attach_session_panel

        self.session_adapter = ShellSessionAdapter(
            self.session,
            editor_provider=lambda: self.implant_edit_panel.ensure_editor() if self.implant_edit_panel else None,
            window_step_provider=lambda: self.guide_window_panel._ensure_step() if self.guide_window_panel else None,
            actor_provider=self._actor_id,
            status=self._set_status,
            refresh=self.refresh,
            scene_loader=self._scene_loader,
            scene_sync=self._scene_sync,
            bundle_dir_provider=lambda b: (self.session_bundle_dir_provider or default_bundle_dir)(b),
            on_applied=self._refresh_cad_panels,
            on_installed=self._after_session_install,
        )
        self.session_panel = attach_session_panel(layout, self.session_adapter.panel)

    def _bind_session_case(self) -> None:
        self._text_cache.clear()
        if self.session_adapter is not None:
            self.session_adapter.bind_case()

    def _ai_studio_preview_locked(self) -> bool:
        """Fail-closed lock check for applying AI Studio draft preview poses."""
        session = getattr(self, "session", None)
        if session is None or getattr(session, "demo_bundle", None) is None:
            return True
        layers = getattr(session, "layers", None)
        if layers is None or getattr(layers, "mode", None) != "clinician":
            return True
        gate = getattr(session, "gate", None)
        if gate is None or getattr(gate, "is_intake_blocked", None) is not False:
            return True
        if not bool(getattr(session, "demo_mode", False)):
            return True
        is_clinic_fn = getattr(session, "is_clinic_case", None)
        if callable(is_clinic_fn) and is_clinic_fn():
            return True
        return False

    @staticmethod
    def _ai_studio_mask_array(bundle: Any, key: str) -> Any:
        import numpy as np

        masks = getattr(bundle, "masks", None) or {}
        entry = masks.get(key)
        if entry is None:
            return None
        raw = getattr(entry, "data", entry)
        return np.asarray(raw)

    @staticmethod
    def _ai_studio_subsample_points(pts: Any, max_points: int) -> Any:
        import numpy as np

        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        finite = np.all(np.isfinite(arr), axis=1)
        arr = arr[finite]
        if len(arr) <= max_points:
            return arr
        idx = np.linspace(0, len(arr) - 1, int(max_points), dtype=np.int64)
        return arr[idx]

    @staticmethod
    def _ai_studio_unit_vec(vec: Any, fallback: Any) -> Any:
        import numpy as np

        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            arr = np.asarray(fallback, dtype=np.float64).reshape(3)
        nrm = float(np.linalg.norm(arr))
        if not math.isfinite(nrm) or nrm <= 1e-9:
            arr = np.asarray(fallback, dtype=np.float64).reshape(3)
            nrm = float(np.linalg.norm(arr))
        return arr / nrm

    def _ai_studio_require_bundle(self) -> Any:
        session = getattr(self, "session", None)
        if session is None:
            raise ValueError("Chưa có phiên làm việc ImplantVN.")
        layers = getattr(session, "layers", None)
        if layers is None or getattr(layers, "mode", None) != "clinician":
            raise ValueError("Chỉ đọc ở chế độ tư vấn bệnh nhân — chuyển về chế độ Bác sĩ để phân tích AI.")
        bundle = getattr(session, "demo_bundle", None)
        if bundle is None:
            raise ValueError("Chưa nạp ca nào — hãy mở ca mẫu hoặc ca CBCT trước.")
        return bundle

    def _ai_studio_arch_geometry(self, bundle: Any) -> Dict[str, Any]:
        """Compute canonical CBCT_LPS arch curve and site frame without allocating full float volumes."""
        import numpy as np

        arch = "lower" if getattr(bundle, "pathway", "mandible") == "mandible" else "upper"
        bone_key = "mandible" if arch == "lower" else "maxilla_skull"
        teeth_key = "lower_teeth" if arch == "lower" else "upper_teeth"
        hazard_key = "mandibular_canal" if arch == "lower" else "maxillary_sinus"
        aff = np.asarray(getattr(bundle, "volume_affine_lps", np.eye(4)), dtype=np.float64)
        vol = getattr(bundle, "volume_data", None)
        if vol is None or np.asarray(vol).ndim != 3 or aff.shape != (4, 4) or not np.all(np.isfinite(aff)):
            raise ValueError("Ca hiện tại thiếu dữ liệu CBCT 3D hoặc ma trận affine CBCT_LPS hợp lệ.")

        bone_mask = self._ai_studio_mask_array(bundle, bone_key)
        teeth_mask = self._ai_studio_mask_array(bundle, teeth_key)
        hazard_mask = self._ai_studio_mask_array(bundle, hazard_key)
        fdi_sug = getattr(bundle, "fdi_suggestion", None) or {}
        frame_raw = fdi_sug.get("arch_frame_lps") if isinstance(fdi_sug, dict) else None

        if isinstance(frame_raw, dict) and all(k in frame_raw for k in ("origin", "left", "anterior", "superior")):
            origin = np.asarray(frame_raw["origin"], dtype=np.float64)
            e_left = self._ai_studio_unit_vec(frame_raw["left"], (1.0, 0.0, 0.0))
            e_ant = self._ai_studio_unit_vec(frame_raw["anterior"], (0.0, -1.0, 0.0))
            e_sup = self._ai_studio_unit_vec(frame_raw["superior"], (0.0, 0.0, 1.0))
        else:
            origin = (aff[:3, :3] @ (np.asarray(vol.shape[::-1], dtype=np.float64) * 0.5)) + aff[:3, 3]
            e_left = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            e_ant = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            e_sup = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        o_hat = e_sup if arch == "lower" else -e_sup

        curve_pts = np.zeros((0, 3), dtype=np.float64)
        gap_center = None
        gap_tangent = e_left.copy()
        gap_width_mm = 8.0
        gap_fdi = (
            getattr(self.session, "real_fdi_confirmed", None)
            or getattr(bundle, "site_fdi", None)
            or (fdi_sug.get("suggested_fdi") if isinstance(fdi_sug, dict) else None)
        )

        if teeth_mask is not None and np.asarray(teeth_mask).ndim == 3:
            stride = max(1, min(6, int(max(teeth_mask.shape) // 128) or 1))
            sub = np.asarray(teeth_mask[::stride, ::stride, ::stride]) > 0
            kji = np.argwhere(sub)
            if len(kji) >= 20:
                ijk = (kji[:, ::-1] * stride).astype(np.float64)
                tpts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
                rel = tpts - origin[None, :]
                u_l = rel @ e_left
                u_a = rel @ e_ant
                u_s = rel @ e_sup
                theta = np.arctan2(u_l, u_a)
                sel = np.abs(theta) < math.radians(135.0)
                if int(sel.sum()) >= 20:
                    th_s = theta[sel]
                    ul_s, ua_s, us_s = u_l[sel], u_a[sel], u_s[sel]
                    bin_deg = 4.0
                    nb = int(round(270.0 / bin_deg))
                    ib = np.clip(((th_s + math.radians(135.0)) / math.radians(bin_deg)).astype(int), 0, nb - 1)
                    cnt = np.bincount(ib, minlength=nb)
                    occ = np.flatnonzero(cnt > 0)
                    if len(occ) >= 2:
                        sx = np.bincount(ib, weights=ul_s, minlength=nb)[occ] / cnt[occ]
                        sy = np.bincount(ib, weights=ua_s, minlength=nb)[occ] / cnt[occ]
                        sz = np.bincount(ib, weights=us_s, minlength=nb)[occ] / cnt[occ]
                        curve_pts = (
                            origin[None, :]
                            + sx[:, None] * e_left[None, :]
                            + sy[:, None] * e_ant[None, :]
                            + sz[:, None] * e_sup[None, :]
                        )
                        gap_candidates = []
                        for n in range(len(occ) - 1):
                            if occ[n + 1] - occ[n] > 1:
                                width = float(np.linalg.norm(curve_pts[n + 1] - curve_pts[n]))
                                gap_candidates.append((width, n))
                        if gap_candidates:
                            gap_candidates.sort(key=lambda item: item[0], reverse=True)
                            gap_width_mm, n_best = gap_candidates[0]
                            p_lo = curve_pts[n_best]
                            p_hi = curve_pts[n_best + 1]
                            gap_center = 0.5 * (p_lo + p_hi)
                            gap_tangent = self._ai_studio_unit_vec(p_hi - p_lo, e_left)
                            gap_width_mm = max(gap_width_mm, 5.0)
                        elif len(curve_pts) >= 3:
                            mid = len(curve_pts) // 2
                            gap_center = curve_pts[mid].copy()
                            gap_tangent = self._ai_studio_unit_vec(
                                curve_pts[min(len(curve_pts) - 1, mid + 1)] - curve_pts[max(0, mid - 1)],
                                e_left,
                            )

        sel_imp = getattr(bundle, "selected_implant", None)
        if gap_center is None and sel_imp is not None:
            gap_center = np.asarray(sel_imp.platform_lps, dtype=np.float64)
            imp_axis = self._ai_studio_unit_vec(sel_imp.axis_lps, -o_hat)
            o_hat = -imp_axis
            ref = e_left if abs(float(np.dot(e_left, o_hat))) < 0.9 else e_ant
            gap_tangent = self._ai_studio_unit_vec(ref - float(np.dot(ref, o_hat)) * o_hat, e_left)
        if gap_center is None:
            gap_center = origin.copy()

        # Snap site center onto alveolar bone crest within local 4.5 mm cylinder (read-only ROI slice).
        if bone_mask is not None and np.asarray(bone_mask).ndim == 3:
            b_roi_pts = self._ai_studio_sample_roi_mask_points(
                bone_mask, aff, gap_center, half_extent_mm=10.0, max_points=4000
            )
            if len(b_roi_pts) >= 20:
                rel_b = b_roi_pts - gap_center[None, :]
                along_o = rel_b @ o_hat
                perp = rel_b - along_o[:, None] * o_hat[None, :]
                in_cyl = np.linalg.norm(perp, axis=1) <= 4.5
                if int(in_cyl.sum()) >= 5:
                    crest_o = float(np.percentile(along_o[in_cyl], 95.0))
                    gap_center = gap_center + crest_o * o_hat

        b_hat = self._ai_studio_unit_vec(np.cross(gap_tangent, e_sup), e_ant)
        t_hat = self._ai_studio_unit_vec(np.cross(e_sup, b_hat), gap_tangent)
        if gap_fdi is None:
            gap_fdi = 46 if arch == "lower" else 16
        return {
            "arch": arch,
            "site_fdi": int(gap_fdi),
            "affine": aff,
            "volume": vol,
            "bone_mask": bone_mask,
            "teeth_mask": teeth_mask,
            "hazard_mask": hazard_mask,
            "e_left": e_left,
            "e_ant": e_ant,
            "e_sup": e_sup,
            "o_hat": o_hat,
            "t_hat": t_hat,
            "b_hat": b_hat,
            "center_lps": gap_center,
            "gap_width_mm": float(gap_width_mm),
            "curve_pts": curve_pts,
        }

    def _ai_studio_sample_roi_mask_points(
        self,
        mask: Any,
        aff: Any,
        center_lps: Any,
        *,
        half_extent_mm: float = 18.0,
        max_points: int = 5000,
    ) -> Any:
        import numpy as np

        arr = np.asarray(mask)
        if arr.ndim != 3:
            return np.zeros((0, 3), dtype=np.float64)
        inv_aff = np.linalg.inv(aff)
        c = np.asarray(center_lps, dtype=np.float64)
        corners = np.array(
            [
                [c[0] + dx, c[1] + dy, c[2] + dz, 1.0]
                for dx in (-half_extent_mm, half_extent_mm)
                for dy in (-half_extent_mm, half_extent_mm)
                for dz in (-half_extent_mm, half_extent_mm)
            ],
            dtype=np.float64,
        )
        ijk_c = (inv_aff @ corners.T).T[:, :3]
        ni, nj, nk = arr.shape[2], arr.shape[1], arr.shape[0]
        i0 = max(0, int(math.floor(float(np.min(ijk_c[:, 0])))))
        i1 = min(ni, int(math.ceil(float(np.max(ijk_c[:, 0])))) + 1)
        j0 = max(0, int(math.floor(float(np.min(ijk_c[:, 1])))))
        j1 = min(nj, int(math.ceil(float(np.max(ijk_c[:, 1])))) + 1)
        k0 = max(0, int(math.floor(float(np.min(ijk_c[:, 2])))))
        k1 = min(nk, int(math.ceil(float(np.max(ijk_c[:, 2])))) + 1)
        if i1 <= i0 or j1 <= j0 or k1 <= k0:
            return np.zeros((0, 3), dtype=np.float64)
        roi = arr[k0:k1, j0:j1, i0:i1] > 0
        stride = max(1, int(round((float(roi.size) / 250000.0) ** (1.0 / 3.0))))
        if stride > 1:
            roi = roi[::stride, ::stride, ::stride]
        kji = np.argwhere(roi)
        if len(kji) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        ijk = np.column_stack(
            [
                i0 + kji[:, 2] * stride,
                j0 + kji[:, 1] * stride,
                k0 + kji[:, 0] * stride,
            ]
        ).astype(np.float64)
        pts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
        return self._ai_studio_subsample_points(pts, max_points)

    def _ai_studio_crop_volume_roi(
        self,
        vol: Any,
        bone_mask: Any,
        aff: Any,
        center_lps: Any,
        *,
        half_extent_mm: float = 18.0,
    ) -> Any:
        import numpy as np

        inv_aff = np.linalg.inv(aff)
        c = np.asarray(center_lps, dtype=np.float64)
        corners = np.array(
            [
                [c[0] + dx, c[1] + dy, c[2] + dz, 1.0]
                for dx in (-half_extent_mm, half_extent_mm)
                for dy in (-half_extent_mm, half_extent_mm)
                for dz in (-half_extent_mm, half_extent_mm)
            ],
            dtype=np.float64,
        )
        ijk_c = (inv_aff @ corners.T).T[:, :3]
        vol_arr = np.asarray(vol)
        nk, nj, ni = vol_arr.shape
        i0 = max(0, int(math.floor(float(np.min(ijk_c[:, 0])))))
        i1 = min(ni, int(math.ceil(float(np.max(ijk_c[:, 0])))) + 1)
        j0 = max(0, int(math.floor(float(np.min(ijk_c[:, 1])))))
        j1 = min(nj, int(math.ceil(float(np.max(ijk_c[:, 1])))) + 1)
        k0 = max(0, int(math.floor(float(np.min(ijk_c[:, 2])))))
        k1 = min(nk, int(math.ceil(float(np.max(ijk_c[:, 2])))) + 1)
        if i1 <= i0 or j1 <= j0 or k1 <= k0:
            raise ValueError("ROI vùng mất răng nằm ngoài biên thể tích CBCT.")
        vol_roi = np.asarray(vol_arr[k0:k1, j0:j1, i0:i1], dtype=np.float64)
        mask_roi = (
            np.asarray(np.asarray(bone_mask)[k0:k1, j0:j1, i0:i1]) > 0
            if bone_mask is not None
            else None
        )
        aff_roi = aff.copy()
        aff_roi[:3, 3] = (aff[:3, :3] @ np.array([i0, j0, k0], dtype=np.float64)) + aff[:3, 3]
        return vol_roi, mask_roi, aff_roi

    def _run_ai_studio_registration(self) -> Any:
        import numpy as np
        from ivn.reg_global_init import global_init_rigid_icp

        bundle = self._ai_studio_require_bundle()
        ctx = self._ai_studio_arch_geometry(bundle)
        arch = ctx["arch"]
        ios_mesh = None
        meshes = getattr(bundle, "meshes", None) or ()
        if meshes:
            want_tokens = ("mandib", "lower", "_l") if arch == "lower" else ("maxil", "upper", "_u")
            ios_mesh = next(
                (m for m in meshes if any(tok in str(getattr(m, "name", "")).lower() for tok in want_tokens)),
                meshes[0],
            )
        else:
            ios_mesh = getattr(bundle, "ios_mesh", None)
        if ios_mesh is None:
            raise ValueError("Ca hiện tại không có lưới IOS để chạy đăng ký toàn cục.")
        src_pts = self._ai_studio_subsample_points(getattr(ios_mesh, "vertices_lps", ()), 1500)
        target_mask = ctx["teeth_mask"] if ctx["teeth_mask"] is not None else ctx["bone_mask"]
        if target_mask is None:
            raise ValueError("Ca hiện tại thiếu mặt nạ răng/xương CBCT để đăng ký toàn cục.")
        stride = max(1, min(6, int(max(target_mask.shape) // 100) or 1))
        kji = np.argwhere(np.asarray(target_mask[::stride, ::stride, ::stride]) > 0)
        ijk = (kji[:, ::-1] * stride).astype(np.float64)
        aff = ctx["affine"]
        tgt_pts = self._ai_studio_subsample_points((aff[:3, :3] @ ijk.T).T + aff[:3, 3], 2500)
        if len(src_pts) < 30 or len(tgt_pts) < 30:
            raise ValueError("Không đủ điểm bề mặt để chạy đăng ký toàn cục.")
        return global_init_rigid_icp(
            src_pts,
            tgt_pts,
            occlusal_up_hint_lps=tuple(float(v) for v in ctx["e_sup"]),
        )

    def _run_ai_studio_detect_sites(self) -> Any:
        from ivn.ai_bone_site_analyzer import EdentulousSite

        bundle = self._ai_studio_require_bundle()
        ctx = self._ai_studio_arch_geometry(bundle)
        site = EdentulousSite(
            site_id=f"SITE-{ctx['site_fdi']}",
            arch=ctx["arch"],
            missing_fdi=(int(ctx["site_fdi"]),),
            site_kind="single_bounded",
            center_lps_mm=tuple(float(v) for v in ctx["center_lps"]),
            arch_tangent_lps=tuple(float(v) for v in ctx["t_hat"]),
            buccal_normal_lps=tuple(float(v) for v in ctx["b_hat"]),
            occlusal_normal_lps=tuple(float(v) for v in ctx["o_hat"]),
            mesial_distal_span_mm=round(float(ctx["gap_width_mm"]), 2),
            mesial_fdi=None,
            distal_fdi=None,
            confidence_0_1=0.6 if getattr(bundle, "is_real", False) else 0.85,
            warnings_vi=(
                "Vị trí suy luận từ bản nháp AI (draft_ai) — bác sĩ bắt buộc xác nhận FDI trước khi chốt kế hoạch.",
            ),
            draft_ai=True,
            clinician_approval_required=True,
        )
        return (site,)

    def _run_ai_studio_bone_profile(self, site: Any) -> Any:
        from ivn.ai_bone_site_analyzer import analyze_site_bone_profile

        bundle = self._ai_studio_require_bundle()
        ctx = self._ai_studio_arch_geometry(bundle)
        center = site.center_lps_mm if site is not None else ctx["center_lps"]
        t_hat = site.arch_tangent_lps if site is not None else ctx["t_hat"]
        b_hat = site.buccal_normal_lps if site is not None else ctx["b_hat"]
        o_hat = site.occlusal_normal_lps if site is not None else ctx["o_hat"]
        vol_roi, mask_roi, aff_roi = self._ai_studio_crop_volume_roi(
            ctx["volume"], ctx["bone_mask"], ctx["affine"], center, half_extent_mm=18.0
        )
        hazard_pts = (
            self._ai_studio_sample_roi_mask_points(
                ctx["hazard_mask"], ctx["affine"], center, half_extent_mm=20.0, max_points=2500
            )
            if ctx["hazard_mask"] is not None
            else None
        )
        if hazard_pts is not None and len(hazard_pts) == 0:
            hazard_pts = None
        # Strict F06 fail-closed: CBCT intensity values are never treated as calibrated HU here.
        return analyze_site_bone_profile(
            vol_roi,
            aff_roi,
            center,
            t_hat,
            b_hat,
            o_hat,
            bone_mask=mask_roi,
            hazard_points_lps=hazard_pts,
            hu_calibrated=False,
        )

    def _run_ai_studio_waxup(self, mode: str, site: Any) -> Any:
        from ivn.ai_virtual_waxup import propose_virtual_waxup

        bundle = self._ai_studio_require_bundle()
        ctx = self._ai_studio_arch_geometry(bundle)
        if mode == "contralateral_mirror":
            raise ValueError("Chưa nạp lưới răng đối diện cho chế độ mirror — chọn chế độ parametric.")
        fdi = int(site.missing_fdi[0]) if (site is not None and site.missing_fdi) else int(ctx["site_fdi"])
        center = site.center_lps_mm if site is not None else ctx["center_lps"]
        t_hat = site.arch_tangent_lps if site is not None else ctx["t_hat"]
        b_hat = site.buccal_normal_lps if site is not None else ctx["b_hat"]
        o_hat = site.occlusal_normal_lps if site is not None else ctx["o_hat"]
        return propose_virtual_waxup(
            fdi,
            center,
            t_hat,
            b_hat,
            o_hat,
            mesiodistal_span_mm=float(site.mesial_distal_span_mm) if site is not None else float(ctx["gap_width_mm"]),
        )

    def _run_ai_studio_proposals(self, proposal_mode: str, site: Any) -> Any:
        import numpy as np
        from ivn.ai_allonx_optimizer import AllOnXRequest, propose_allonx_plans
        from ivn.ai_implant_pipeline import _extract_bone_surface_points_from_mask
        from ivn.ai_implant_proposer import AIProposerConfig, propose_implant_placements

        bundle = self._ai_studio_require_bundle()
        ctx = self._ai_studio_arch_geometry(bundle)
        arch = ctx["arch"]

        if proposal_mode in ("all_on_4", "all_on_6"):
            curve = ctx["curve_pts"]
            if len(curve) < 8:
                raise ValueError("Không đủ điểm cung hàm để tối ưu All-on-X (fail-closed).")
            idx_sample = np.linspace(0, len(curve) - 1, min(25, len(curve)), dtype=np.int64)
            cl = curve[idx_sample]
            heights = np.full(len(cl), 16.0, dtype=np.float64)
            widths = np.full(len(cl), 8.0, dtype=np.float64)
            haz_pts = None
            if ctx["hazard_mask"] is not None:
                stride = max(1, min(6, int(max(ctx["hazard_mask"].shape) // 100) or 1))
                kji = np.argwhere(np.asarray(ctx["hazard_mask"][::stride, ::stride, ::stride]) > 0)
                if len(kji) > 0:
                    ijk = (kji[:, ::-1] * stride).astype(np.float64)
                    aff = ctx["affine"]
                    haz_pts = self._ai_studio_subsample_points((aff[:3, :3] @ ijk.T).T + aff[:3, 3], 2500)
            req = AllOnXRequest(
                arch=arch,
                protocol=proposal_mode,
                ridge_centerline_lps_mm=cl,
                occlusal_normal_lps=tuple(float(v) for v in ctx["o_hat"]),
                ridge_bone_height_mm=heights,
                ridge_bone_width_mm=widths,
                hazard_points_lps_mm=haz_pts,
                posterior_prosthesis_end_lps_mm=(
                    tuple(float(v) for v in cl[0]),
                    tuple(float(v) for v in cl[-1]),
                ),
                hazard_radius_mm=1.25 if (arch == "lower" and haz_pts is not None) else 0.0,
            )
            return propose_allonx_plans(req)

        fdi = int(site.missing_fdi[0]) if (site is not None and site.missing_fdi) else int(ctx["site_fdi"])
        center = np.asarray(site.center_lps_mm if site is not None else ctx["center_lps"], dtype=np.float64)
        t_hat = np.asarray(site.arch_tangent_lps if site is not None else ctx["t_hat"], dtype=np.float64)
        b_hat = np.asarray(site.buccal_normal_lps if site is not None else ctx["b_hat"], dtype=np.float64)
        o_hat = np.asarray(site.occlusal_normal_lps if site is not None else ctx["o_hat"], dtype=np.float64)
        if ctx["bone_mask"] is None:
            raise ValueError("Ca hiện tại thiếu mặt nạ xương CBCT để đề xuất vị trí implant.")
        bone_pts = _extract_bone_surface_points_from_mask(
            ctx["bone_mask"],
            ctx["affine"],
            center,
            roi_radius_mm=20.0,
            max_points=4000,
        )
        if bone_pts is None or len(bone_pts) < 50:
            raise ValueError("Không đủ điểm xương quanh vùng mất răng để chạy đề xuất AI.")
        haz_pts = (
            self._ai_studio_sample_roi_mask_points(
                ctx["hazard_mask"], ctx["affine"], center, half_extent_mm=20.0, max_points=2500
            )
            if ctx["hazard_mask"] is not None
            else None
        )
        if haz_pts is not None and len(haz_pts) == 0:
            haz_pts = None
        adj_pts = None
        if ctx["teeth_mask"] is not None:
            t_roi = _extract_bone_surface_points_from_mask(
                ctx["teeth_mask"],
                ctx["affine"],
                center,
                roi_radius_mm=14.0,
                max_points=2000,
            )
            if t_roi is not None and len(t_roi) > 0:
                far = np.abs((t_roi - center[None, :]) @ t_hat) >= 3.5
                if int(far.sum()) > 0:
                    adj_pts = t_roi[far]

        # Hazard mask already encloses the segmented canal/sinus wall; keep canal_radius_mm=0.0
        # to avoid double-subtracting the radius while preserving the full safety margin.
        cfg = AIProposerConfig()
        report = propose_implant_placements(
            site_center_lps=tuple(float(v) for v in center),
            arch_tangent_lps=tuple(float(v) for v in t_hat),
            occlusal_up_lps=tuple(float(v) for v in o_hat),
            jaw=arch,
            site_fdi=fdi,
            implant_sizes=((3.5, 8.0), (4.0, 10.0), (4.5, 11.5)),
            bone_points_lps=bone_pts,
            canal_points_lps=haz_pts if arch == "lower" else None,
            sinus_points_lps=haz_pts if arch == "upper" else None,
            adjacent_roots_lps=adj_pts,
            buccal_dir_lps=tuple(float(v) for v in b_hat),
            config=cfg,
        )
        panel = getattr(self, "ai_studio_panel", None)
        if (
            panel is not None
            and not getattr(panel, "is_disposed", True)
            and len(ctx["curve_pts"]) >= 4
        ):
            try:
                panel.load_cross_section_arch(
                    control_points_lps=ctx["curve_pts"],
                    occlusal_up_lps=tuple(float(v) for v in ctx["e_sup"]),
                    step_mm=1.0,
                    implant=report.candidates[0].plan if report.candidates else None,
                )
            except (ValueError, RuntimeError) as exc:
                _LOGGER.debug("AI Studio cross-section sync skipped (%s)", type(exc).__name__)
        return report

    def _apply_ai_studio_proposal(self, proposal: Any) -> None:
        """Apply ONLY a confirmed draft single-implant preview pose; NEVER mutate ReviewGraph."""
        from .ai_studio_panel import AIStudioDraftProposal
        from .implant_edit import EditPose

        if self._ai_studio_preview_locked():
            raise ValueError(
                "Đã khóa áp dụng đề xuất AI: cần chế độ Trải nghiệm (demo), chế độ Bác sĩ, "
                "đã mở ca không bị khóa QC và không phải ca phòng khám."
            )
        if (
            not isinstance(proposal, AIStudioDraftProposal)
            or proposal.draft_ai is not True
            or proposal.clinician_approval_required is not True
            or proposal.approval_implied is not False
        ):
            raise ValueError("Đề xuất không đạt điều kiện quản trị draft_ai/clinician_approval_required.")
        if proposal.proposal_kind != "single_implant" or proposal.status != "SAFE_ESTIMATED":
            raise ValueError(
                "Chỉ hỗ trợ áp dụng xem trước cho đề xuất implant đơn lẻ SAFE_ESTIMATED "
                "(All-on-X giữ ở chế độ bản nháp chỉ đọc)."
            )
        plan = getattr(getattr(proposal, "payload", None), "plan", None)
        if plan is None:
            raise ValueError("Đề xuất AI thiếu đối tượng ImplantPlan hợp lệ.")
        pose = EditPose(
            platform_lps=plan.platform_lps,
            axis_lps=plan.axis_lps,
            diameter_mm=float(plan.diameter_mm),
            length_mm=float(plan.length_mm),
            catalog_ref=getattr(plan, "catalog_ref", None),
            graft_type=str(getattr(plan, "graft_type", "none")),
        )
        # Strictly update preview draft pose ONLY (never real_seed, real_decision_pose, or ReviewGraph).
        self.session.draft_implant_pose = pose
        self._set_status(
            f"Đã cập nhật vị trí implant xem trước (ESTIMATED / DRAFT_AI — chưa duyệt): {pose.summary_vi()}"
        )
        self.request_refresh()

    def _before_case_change(
        self,
        *,
        opening_clinic: bool = False,
        cancel_async: bool = True,
        reset_mpr: bool = True,
    ) -> None:
        if cancel_async:
            self._cancel_shell_async_jobs(include_open=True)
        self._sync_editor_pending_busy(False)
        self._bone_opacity_user_adjusted = False
        self._case_picker_expanded = False
        self._restore_unregistered_ios_from_step3()
        self._ai_studio_bundle_ref = None
        if self.ai_studio_panel is not None and hasattr(self.ai_studio_panel, "reset_case_state"):
            self.ai_studio_panel.reset_case_state()
        self._drop_pano()
        self._drop_tooth_seg()
        self._drop_mesh_io()
        # Clear panel observers/nodes on EVERY case switch/reopen (prevents stale MRML churn & leaks).
        guide = self.guide_export_panel
        if guide is not None:
            guide.clear_scene()
            if opening_clinic or self.session.is_clinic_case():
                for selector in (guide.ios, guide.rim, guide.implant_axis, guide.direction, guide.window):
                    selector.setCurrentNode(None)
        edit = self.implant_edit_panel
        if edit is not None and callable(getattr(edit, "_drop_editor", None)):
            edit._drop_editor()
        reg = self.reg_panel
        if reg is not None and callable(getattr(reg, "clear_scene", None)):
            reg._auto_cancelled_by_user = False
            reg.clear_scene()
        reslice = self.reslice_measure_panel
        if reslice is not None and callable(getattr(reslice, "_restore_views", None)):
            try:
                reslice._restore_views(reset_standard=reset_mpr)
            except TypeError:
                reslice._restore_views()
        if reset_mpr:
            self._reset_slice_orientations_safe()
        if self.chairside is not None:
            self.chairside.before_load()
        pro = self.prosthetic_panel
        if pro is not None and callable(getattr(pro, "dispose", None)):
            pro.dispose()
        if not (opening_clinic or self.session.is_clinic_case()):
            return
        # User-created markups may outlive their volume. Detach the selectors
        # without deleting unrelated nodes from the user's Slicer scene.
        if self.prosthetic_panel is not None:
            for selector in self.prosthetic_panel.combos.values():
                selector.setCurrentNode(None)
        if self.ios_close_panel is not None and self.ios_close_panel.report_text is not None:
            self.ios_close_panel.report_text.clear()

    @staticmethod
    def _reset_slice_orientations_safe() -> None:
        from .reslice_measure_panel import reset_slice_orientations_to_standard

        try:
            reset_slice_orientations_to_standard()
        except Exception as exc:  # noqa: BLE001 - best-effort orientation reset
            _LOGGER.debug("ImplantVNShellView: reset slice orientations skipped (%s)", type(exc).__name__)

    def _on_implant_commit(self, pose: Any) -> None:
        if self.session_adapter is not None:
            self.session_adapter.on_implant_commit(pose)

    def _registered_ios_model(self) -> Any:
        return getattr(getattr(self, "reg_panel", None), "_model", None)

    def _restore_unregistered_ios_from_step3(self) -> None:
        hidden = list(getattr(self, "_hidden_unreg_ios_step3", ()) or ())
        self._hidden_unreg_ios_step3 = []
        for entry in hidden:
            node, used_vis3d = entry
            if node is None:
                continue
            get_scene = getattr(node, "GetScene", None)
            if callable(get_scene) and get_scene() is None:
                continue
            if used_vis3d:
                get_disp = getattr(node, "GetDisplayNode", None)
                disp = get_disp() if callable(get_disp) else None
                if disp is not None and callable(getattr(disp, "SetVisibility3D", None)):
                    disp.SetVisibility3D(True)
            elif callable(getattr(node, "SetDisplayVisibility", None)):
                node.SetDisplayVisibility(True)

    def _hide_unregistered_ios_for_step3(self) -> None:
        """Hide unregistered raw IOS model nodes in 3D while inspecting Step 3 anatomy ROI."""
        self._restore_unregistered_ios_from_step3()
        reg_model = self._registered_ios_model()
        try:
            from ..logic.guide_export_step import registered_ios_key as _reg_key

            if _reg_key(reg_model) is not None:
                return
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("ImplantVNShellView: registered_ios_key check skipped (%s)", type(exc).__name__)
        candidates: List[Any] = []
        seen_ids: set = set()
        scene = getattr(getattr(self, "session", None), "demo_scene", None)
        for node in (getattr(scene, "mesh_nodes", None) or ()):
            if node is not None and id(node) not in seen_ids:
                seen_ids.add(id(node))
                candidates.append(node)
        if reg_model is not None and id(reg_model) not in seen_ids:
            seen_ids.add(id(reg_model))
            candidates.append(reg_model)
        hidden: List[Tuple[Any, bool]] = []
        for node in candidates:
            get_parent = getattr(node, "GetParentTransformNode", None)
            if callable(get_parent) and get_parent() is not None:
                continue  # already registered — keep visible!
            get_disp = getattr(node, "GetDisplayNode", None)
            disp = get_disp() if callable(get_disp) else None
            if disp is not None and callable(getattr(disp, "SetVisibility3D", None)):
                was_vis = True
                if callable(getattr(disp, "GetVisibility3D", None)):
                    try:
                        was_vis = bool(disp.GetVisibility3D())
                    except Exception:  # noqa: BLE001
                        was_vis = True
                if was_vis:
                    disp.SetVisibility3D(False)
                    hidden.append((node, True))
            elif callable(getattr(node, "SetDisplayVisibility", None)):
                was_vis = True
                if callable(getattr(node, "GetDisplayVisibility", None)):
                    try:
                        was_vis = bool(node.GetDisplayVisibility())
                    except Exception:  # noqa: BLE001
                        was_vis = True
                if was_vis:
                    node.SetDisplayVisibility(False)
                    hidden.append((node, False))
        self._hidden_unreg_ios_step3 = hidden

    def _focus_3d_camera_on_step3_roi(self) -> bool:
        """Frame the 3D camera onto the active jaw / canal / sinus segmentation ROI at Step 3."""
        try:
            import math
            import numpy as np
            import slicer as _slicer  # type: ignore

            lm_fn = getattr(getattr(_slicer, "app", None), "layoutManager", None)
            lm = lm_fn() if callable(lm_fn) else None
            w3 = lm.threeDWidget(0) if lm is not None and callable(getattr(lm, "threeDWidget", None)) else None
            view = w3.threeDView() if w3 is not None and callable(getattr(w3, "threeDView", None)) else None
            if view is None:
                return False
            ren = view.renderWindow().GetRenderers().GetFirstRenderer()
            cam = ren.GetActiveCamera() if ren is not None else None
            if ren is None or cam is None:
                return False

            bundle = getattr(getattr(self, "session", None), "demo_bundle", None)
            pathway = getattr(bundle, "pathway", None)
            scene = getattr(getattr(self, "session", None), "demo_scene", None)
            seg_node = getattr(scene, "segmentation_node", None) if scene is not None else None
            # Hide opposing-jaw 3D anatomy at Step 3 (including ivn_canal on maxilla) so Step 3
            # renders only the active jaw + nerve/sinus ROI without detached opposing tubes.
            if pathway in ("mandible", "maxilla") and seg_node is not None:
                get_disp = getattr(seg_node, "GetDisplayNode", None)
                sdisp = get_disp() if callable(get_disp) else None
                set_vis3d = getattr(sdisp, "SetSegmentVisibility3D", None) if sdisp is not None else None
                if callable(set_vis3d):
                    seg_obj = seg_node.GetSegmentation() if callable(getattr(seg_node, "GetSegmentation", None)) else None
                    s3_hide = ("ivn_upper_teeth", "ivn_maxilla") if pathway == "mandible" else ("ivn_lower_teeth", "ivn_mandible", "ivn_canal")
                    s3_show = ("ivn_lower_teeth", "ivn_mandible", "ivn_canal") if pathway == "mandible" else ("ivn_upper_teeth", "ivn_maxilla", "ivn_sinus")
                    for sid in s3_hide:
                        if seg_obj is not None and callable(getattr(seg_obj, "GetSegment", None)) and seg_obj.GetSegment(sid) is None:
                            continue
                        set_vis3d(sid, False)
                    for sid in s3_show:
                        if seg_obj is not None and callable(getattr(seg_obj, "GetSegment", None)) and seg_obj.GetSegment(sid) is None:
                            continue
                        set_vis3d(sid, True)
            sinus_bounds: List[List[float]] = []
            if pathway == "maxilla":
                sinus_panel = getattr(self, "sinus_panel", None)
                for attr in ("_preview", "_lift_preview", "_graft_preview"):
                    pnode = getattr(sinus_panel, attr, None) if sinus_panel is not None else None
                    if pnode is not None and callable(getattr(pnode, "GetRASBounds", None)):
                        sb = [0.0] * 6
                        pnode.GetRASBounds(sb)
                        if all(math.isfinite(x) for x in sb) and sb[1] > sb[0] and sb[3] > sb[2] and sb[5] > sb[4]:
                            sinus_bounds.append(sb)
            target_ids = (
                ("ivn_canal", "ivn_lower_teeth")
                if pathway == "mandible"
                else ("ivn_sinus", "ivn_upper_teeth")
            )
            fallback_ids = ("ivn_mandible",) if pathway == "mandible" else ("ivn_maxilla",)
            target_mask_keys = (
                ("mandibular_canal", "lower_teeth")
                if pathway == "mandible"
                else ("maxillary_sinus", "upper_teeth")
            )
            fallback_mask_keys = ("mandible",) if pathway == "mandible" else ("maxilla_skull",)

            def _valid_bbox(box: Any) -> bool:
                return (
                    box is not None
                    and len(box) == 6
                    and all(math.isfinite(float(x)) for x in box)
                    and float(box[1]) > float(box[0])
                    and float(box[3]) > float(box[2])
                    and float(box[5]) > float(box[4])
                )

            def _transform_bbox_ras(box: List[float], mat_4x4: Any) -> Optional[List[float]]:
                try:
                    corners = np.array(
                        [
                            [box[ix], box[iy], box[iz], 1.0]
                            for ix in (0, 1)
                            for iy in (2, 3)
                            for iz in (4, 5)
                        ],
                        dtype=np.float64,
                    )
                    pts = (np.asarray(mat_4x4, dtype=np.float64) @ corners.T).T[:, :3]
                    out_b = [
                        float(pts[:, 0].min()), float(pts[:, 0].max()),
                        float(pts[:, 1].min()), float(pts[:, 1].max()),
                        float(pts[:, 2].min()), float(pts[:, 2].max()),
                    ]
                    return out_b if _valid_bbox(out_b) else None
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.debug("ImplantVNShellView: bbox transform skipped (%s)", type(exc).__name__)
                    return None

            def _segment_bounds_ras(node: Any, sid: str) -> Optional[List[float]]:
                if node is None:
                    return None
                seg_obj = node.GetSegmentation() if callable(getattr(node, "GetSegmentation", None)) else None
                if seg_obj is not None and callable(getattr(seg_obj, "GetSegment", None)) and seg_obj.GetSegment(sid) is None:
                    return None
                parent_mat = None
                try:
                    from ..logic.mrml_bridge import _parent_world_matrix_ras

                    parent_mat = _parent_world_matrix_ras(node)
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.debug("ImplantVNShellView: parent matrix check skipped (%s)", type(exc).__name__)
                    parent_mat = None
                if callable(getattr(node, "GetSegmentBounds", None)):
                    b = [0.0] * 6
                    node.GetSegmentBounds(sid, b)
                    if _valid_bbox(b):
                        return _transform_bbox_ras(b, parent_mat) if parent_mat is not None else b
                get_cs = getattr(node, "GetClosedSurfaceInternalRepresentation", None)
                if callable(get_cs):
                    try:
                        poly = get_cs(sid)
                        if poly is not None and callable(getattr(poly, "GetBounds", None)):
                            b = [0.0] * 6
                            poly.GetBounds(b)
                            if _valid_bbox(b):
                                return _transform_bbox_ras(b, parent_mat) if parent_mat is not None else b
                    except Exception as exc:  # noqa: BLE001
                        _LOGGER.debug("ImplantVNShellView: closed surface bounds(%s) skipped (%s)", sid, type(exc).__name__)
                return None

            def _mask_bounds_ras(bnd: Any, mkey: str) -> Optional[List[float]]:
                masks = getattr(bnd, "masks", None)
                aff_raw = getattr(bnd, "volume_affine_lps", None)
                if not isinstance(masks, dict) or mkey not in masks or aff_raw is None:
                    return None
                try:
                    from ivn.frames import lps_to_ras_points

                    entry = masks[mkey]
                    arr = np.asarray(getattr(entry, "data", entry))
                    if arr.ndim != 3 or arr.size == 0:
                        return None
                    # Axis order is [k, j, i] matching volume_affine_lps.
                    ks = np.flatnonzero(arr.any(axis=(1, 2)))
                    if ks.size == 0:
                        return None
                    js = np.flatnonzero(arr.any(axis=(0, 2)))
                    is_ = np.flatnonzero(arr.any(axis=(0, 1)))
                    if js.size == 0 or is_.size == 0:
                        return None
                    aff = np.asarray(aff_raw, dtype=np.float64)
                    corners_ijk = np.array(
                        [
                            [float(ii), float(jj), float(kk), 1.0]
                            for ii in (is_[0], is_[-1])
                            for jj in (js[0], js[-1])
                            for kk in (ks[0], ks[-1])
                        ],
                        dtype=np.float64,
                    )
                    corners_lps = (aff @ corners_ijk.T).T[:, :3]
                    corners_ras = np.asarray(lps_to_ras_points(corners_lps), dtype=np.float64)
                    out_b = [
                        float(corners_ras[:, 0].min()), float(corners_ras[:, 0].max()),
                        float(corners_ras[:, 1].min()), float(corners_ras[:, 1].max()),
                        float(corners_ras[:, 2].min()), float(corners_ras[:, 2].max()),
                    ]
                    return out_b if _valid_bbox(out_b) else None
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.debug("ImplantVNShellView: mask bounds(%s) skipped (%s)", mkey, type(exc).__name__)
                    return None

            bounds_list: List[List[float]] = list(sinus_bounds)
            if not bounds_list and seg_node is not None:
                for id_group in (target_ids, fallback_ids):
                    for sid in id_group:
                        sb = _segment_bounds_ras(seg_node, sid)
                        if sb is not None:
                            bounds_list.append(sb)
                    if bounds_list:
                        break
            if not bounds_list and bundle is not None:
                for key_group in (target_mask_keys, fallback_mask_keys):
                    for mkey in key_group:
                        mb = _mask_bounds_ras(bundle, mkey)
                        if mb is not None:
                            bounds_list.append(mb)
                    if bounds_list:
                        break
            if bounds_list:
                xmin = min(b[0] for b in bounds_list)
                xmax = max(b[1] for b in bounds_list)
                ymin = min(b[2] for b in bounds_list)
                ymax = max(b[3] for b in bounds_list)
                zmin = min(b[4] for b in bounds_list)
                zmax = max(b[5] for b in bounds_list)
                center = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5], dtype=np.float64)
                span = max(xmax - xmin, ymax - ymin, zmax - zmin, 32.0 if sinus_bounds else 36.0)
                if sinus_bounds:
                    az = math.radians(32.0)
                    el = math.radians(-14.0)
                    dist = 0.85 * span
                    cam_dir = np.array(
                        [math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)],
                        dtype=np.float64,
                    )
                else:
                    # Oblique 3/4 anterior-lateral-occlusal framing targeting ~65% viewport occupancy
                    # on the active arch + canal/sinus ROI without cropping or distant ResetCamera fallback.
                    az = math.radians(38.0)
                    el = math.radians(22.0 if pathway == "mandible" else -14.0)
                    cam_dir = np.array(
                        [math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)],
                        dtype=np.float64,
                    )
                    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    cam_right = np.cross(-cam_dir, world_up)
                    r_norm = float(np.linalg.norm(cam_right))
                    cam_right = (cam_right / r_norm) if r_norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    cam_up = np.cross(cam_right, -cam_dir)
                    u_norm = float(np.linalg.norm(cam_up))
                    cam_up = (cam_up / u_norm) if u_norm > 1e-6 else world_up
                    corners = np.array(
                        [
                            [cx - center[0], cy - center[1], cz - center[2]]
                            for cx in (xmin, xmax)
                            for cy in (ymin, ymax)
                            for cz in (zmin, zmax)
                        ],
                        dtype=np.float64,
                    )
                    half_w = max(12.0, float(np.max(np.abs(corners @ cam_right))))
                    half_h = max(12.0, float(np.max(np.abs(corners @ cam_up))))
                    half_d = max(10.0, float(np.max(np.abs(corners @ cam_dir))))
                    view_angle_deg = 30.0
                    get_va = getattr(cam, "GetViewAngle", None)
                    if callable(get_va):
                        try:
                            raw_va = float(get_va())
                            if math.isfinite(raw_va) and 5.0 <= raw_va <= 120.0:
                                view_angle_deg = raw_va
                        except (TypeError, ValueError):
                            view_angle_deg = 30.0
                    aspect = 1.65
                    get_sz = getattr(ren, "GetSize", None)
                    if callable(get_sz):
                        try:
                            sz = get_sz()
                            if sz is not None and len(sz) == 2 and float(sz[0]) > 1.0 and float(sz[1]) > 1.0:
                                aspect = max(0.5, min(3.5, float(sz[0]) / float(sz[1])))
                        except (TypeError, ValueError):
                            aspect = 1.65
                    occ = 0.65
                    tan_half = math.tan(0.5 * math.radians(view_angle_deg))
                    dist = max(
                        half_h / (occ * tan_half) + half_d,
                        half_w / (occ * tan_half * aspect) + half_d,
                    )
                    get_pp = getattr(cam, "GetParallelProjection", None)
                    set_ps = getattr(cam, "SetParallelScale", None)
                    if callable(get_pp) and callable(set_ps):
                        try:
                            if bool(get_pp()):
                                set_ps(max(half_h, half_w / aspect) / occ)
                        except (TypeError, ValueError) as exc:
                            _LOGGER.debug("ImplantVNShellView: SetParallelScale skipped (%s)", type(exc).__name__)
                pos = center + dist * cam_dir
                cam.SetFocalPoint(float(center[0]), float(center[1]), float(center[2]))
                cam.SetPosition(float(pos[0]), float(pos[1]), float(pos[2]))
                cam.SetViewUp(0.0, 0.0, 1.0)
                ren.ResetCameraClippingRange()
            else:
                ren.ResetCamera()
                ren.ResetCameraClippingRange()
            force_render = getattr(view, "forceRender", None)
            if callable(force_render):
                force_render()
            return True
        except Exception as exc:  # noqa: BLE001 - pure UX framing
            _LOGGER.debug("ImplantVNShellView._focus_3d_camera_on_step3_roi skipped (%s)", type(exc).__name__)
            return False

    def _sync_step3_ios_and_camera(self, step_idx: int) -> None:
        if step_idx == 3:
            self._hide_unregistered_ios_for_step3()
            self._focus_3d_camera_on_step3_roi()
        else:
            self._restore_unregistered_ios_from_step3()

    def _focus_3d_camera_on_pose(self, pose: Any) -> bool:
        """Safely frame the 3D camera on the active implant platform at an oblique anterolateral-occlusal angle."""
        if pose is None:
            return False
        try:
            import math
            import numpy as np
            import slicer as _slicer  # type: ignore

            from ivn.frames import lps_to_ras_points

            plat_lps = np.asarray(getattr(pose, "platform_lps", None), dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(plat_lps)):
                return False
            lm_fn = getattr(getattr(_slicer, "app", None), "layoutManager", None)
            lm = lm_fn() if callable(lm_fn) else None
            if lm is None:
                return False
            w3_fn = getattr(lm, "threeDWidget", None)
            w3 = w3_fn(0) if callable(w3_fn) else None
            if w3 is None:
                return False
            view_fn = getattr(w3, "threeDView", None)
            view = view_fn() if callable(view_fn) else None
            if view is None:
                return False
            ren = view.renderWindow().GetRenderers().GetFirstRenderer()
            cam = ren.GetActiveCamera() if ren is not None else None
            if ren is None or cam is None:
                return False

            plat_ras = np.asarray(lps_to_ras_points([plat_lps])[0], dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(plat_ras)):
                return False
            side = 1.0 if float(plat_ras[0]) >= 0.0 else -1.0
            bundle = getattr(getattr(self, "session", None), "demo_bundle", None)
            pathway = getattr(bundle, "pathway", None)

            # Ghost/hide opposing-arch 3D segmentation so foreground antagonist teeth never
            # occlude the active jaw implant/collar/guide ROI (2D MPR slices remain untouched).
            if pathway in ("mandible", "maxilla"):
                scene = getattr(getattr(self, "session", None), "demo_scene", None)
                seg_node = getattr(scene, "segmentation_node", None) if scene is not None else None
                get_disp = getattr(seg_node, "GetDisplayNode", None) if seg_node is not None else None
                disp = get_disp() if callable(get_disp) else None
                if disp is not None:
                    get_seg = getattr(seg_node, "GetSegmentation", None)
                    seg = get_seg() if callable(get_seg) else None
                    hide_ids = (
                        ("ivn_upper_teeth", "ivn_maxilla")
                        if pathway == "mandible"
                        else ("ivn_lower_teeth", "ivn_mandible", "ivn_canal")
                    )
                    show_ids = (
                        ("ivn_lower_teeth", "ivn_mandible", "ivn_canal")
                        if pathway == "mandible"
                        else ("ivn_upper_teeth", "ivn_maxilla", "ivn_sinus")
                    )
                    set_vis3d = getattr(disp, "SetSegmentVisibility3D", None)
                    set_op3d = getattr(disp, "SetSegmentOpacity3D", None)
                    for sid in hide_ids:
                        if seg is not None and callable(getattr(seg, "GetSegment", None)) and seg.GetSegment(sid) is None:
                            continue
                        if callable(set_vis3d):
                            set_vis3d(sid, False)
                        elif callable(set_op3d):
                            set_op3d(sid, 0.0)
                    for sid in show_ids:
                        if seg is not None and callable(getattr(seg, "GetSegment", None)) and seg.GetSegment(sid) is None:
                            continue
                        if callable(set_vis3d):
                            set_vis3d(sid, True)

            elev_sign = -1.0 if pathway == "maxilla" else 1.0
            az_rad = math.radians(65.0)
            el_rad = math.radians(30.0)
            horiz = math.cos(el_rad)
            offset_dir = np.array(
                [horiz * side * math.sin(az_rad), horiz * math.cos(az_rad), elev_sign * math.sin(el_rad)],
                dtype=np.float64,
            )
            cam_pos = plat_ras + 105.0 * offset_dir
            cam.SetFocalPoint(float(plat_ras[0]), float(plat_ras[1]), float(plat_ras[2]))
            cam.SetPosition(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
            cam.SetViewUp(0.0, 0.0, 1.0)
            ren.ResetCameraClippingRange()
            force_render = getattr(view, "forceRender", None)
            if callable(force_render):
                force_render()
            return True
        except Exception as exc:  # noqa: BLE001 - camera focus is pure UX and must never fail workflow/headless mocks
            _LOGGER.debug("ImplantVNShellView._focus_3d_camera_on_pose skipped (%s)", type(exc).__name__)
            return False

    def _on_child_panel_busy(self, active: bool, message: Optional[str] = None) -> None:
        if active:
            self._begin_sync_busy(message)
        else:
            self._end_sync_busy()

    def _begin_sync_busy(self, message: Optional[str] = None) -> None:
        """Refcounted WaitCursor + painted busy bar for short synchronous UI operations (no processEvents)."""
        depth = int(getattr(self, "_sync_busy_depth", 0) or 0) + 1
        self._sync_busy_depth = depth
        if depth > 1:
            return
        bar = getattr(self, "_busy_progress", None)
        if bar is not None and callable(getattr(bar, "setVisible", None)):
            try:
                bar.setVisible(True)
                repaint_bar = getattr(bar, "repaint", None)
                if callable(repaint_bar):
                    repaint_bar()
            except (RuntimeError, ValueError) as exc:
                _LOGGER.debug("ImplantVNShellView._begin_sync_busy: setVisible skipped (%s)", type(exc).__name__)
        status_lbl = getattr(self, "_status_label", None)
        self._sync_busy_prev_status = None
        self._sync_busy_active_message = None
        if message and status_lbl is not None and callable(getattr(status_lbl, "setText", None)):
            try:
                raw_prev = getattr(status_lbl, "text", "")
                self._sync_busy_prev_status = str(raw_prev() if callable(raw_prev) else raw_prev or "")
                self._sync_busy_active_message = str(message)
                status_lbl.setText(str(message))
                repaint_lbl = getattr(status_lbl, "repaint", None)
                if callable(repaint_lbl):
                    repaint_lbl()
            except (RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("ImplantVNShellView._begin_sync_busy: status skipped (%s)", type(exc).__name__)
                self._sync_busy_prev_status = None
                self._sync_busy_active_message = None
        app = getattr(qt, "QApplication", None) if qt is not None else None
        qt_ns = getattr(qt, "Qt", None) if qt is not None else None
        wait_cursor = getattr(qt_ns, "WaitCursor", None)
        set_cursor = getattr(app, "setOverrideCursor", None)
        if wait_cursor is not None and callable(set_cursor):
            cursor_arg = wait_cursor
            qcursor_cls = getattr(qt, "QCursor", None)
            if callable(qcursor_cls):
                try:
                    cursor_arg = qcursor_cls(wait_cursor)
                except (RuntimeError, TypeError, ValueError):
                    cursor_arg = wait_cursor
            try:
                set_cursor(cursor_arg)
                self._sync_busy_cursor_set = True
            except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                _LOGGER.debug("ImplantVNShellView._begin_sync_busy: setOverrideCursor skipped (%s)", type(exc).__name__)

    def _end_sync_busy(self) -> None:
        depth = int(getattr(self, "_sync_busy_depth", 0) or 0)
        if depth <= 0:
            self._sync_busy_depth = 0
            return
        depth -= 1
        self._sync_busy_depth = depth
        if depth > 0:
            return
        prev_status = getattr(self, "_sync_busy_prev_status", None)
        active_msg = getattr(self, "_sync_busy_active_message", None)
        self._sync_busy_prev_status = None
        self._sync_busy_active_message = None
        if prev_status is not None and active_msg is not None:
            status_lbl = getattr(self, "_status_label", None)
            if status_lbl is not None and callable(getattr(status_lbl, "setText", None)):
                try:
                    raw_cur = getattr(status_lbl, "text", "")
                    cur_txt = str(raw_cur() if callable(raw_cur) else raw_cur or "")
                    if cur_txt == active_msg:
                        status_lbl.setText(prev_status)
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("ImplantVNShellView._end_sync_busy: restore status skipped (%s)", type(exc).__name__)
        app = getattr(qt, "QApplication", None) if qt is not None else None
        restore_cursor = getattr(app, "restoreOverrideCursor", None)
        if getattr(self, "_sync_busy_cursor_set", False) and callable(restore_cursor):
            try:
                restore_cursor()
            except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                _LOGGER.debug("ImplantVNShellView._end_sync_busy: restoreOverrideCursor skipped (%s)", type(exc).__name__)
            self._sync_busy_cursor_set = False
        if int(getattr(self, "_busy_depth", 0) or 0) == 0 and not getattr(self, "_editor_pending_busy", False):
            bar = getattr(self, "_busy_progress", None)
            if bar is not None and callable(getattr(bar, "setVisible", None)):
                try:
                    bar.setVisible(False)
                except (RuntimeError, ValueError) as exc:
                    _LOGGER.debug("ImplantVNShellView._end_sync_busy: setVisible skipped (%s)", type(exc).__name__)

    def _editor_is_pending(self) -> bool:
        panel = getattr(self, "implant_edit_panel", None)
        editor = getattr(panel, "editor", None) if panel is not None else None
        return getattr(editor, "pending", False) is True

    def _sync_editor_pending_busy(self, pending: bool) -> None:
        """Keep the shell busy progress bar truthfully visible while pose-drag debounce is pending."""
        active = bool(pending) and not bool(getattr(self, "_closing", False))
        bar = getattr(self, "_busy_progress", None)
        if active:
            self._editor_pending_busy = True
            if bar is not None and callable(getattr(bar, "setVisible", None)):
                try:
                    bar.setVisible(True)
                    repaint_bar = getattr(bar, "repaint", None)
                    if callable(repaint_bar):
                        repaint_bar()
                except (RuntimeError, ValueError) as exc:
                    _LOGGER.debug(
                        "ImplantVNShellView._sync_editor_pending_busy: setVisible(True) skipped (%s)",
                        type(exc).__name__,
                    )
            return
        if not getattr(self, "_editor_pending_busy", False):
            return
        self._editor_pending_busy = False
        if int(getattr(self, "_busy_depth", 0) or 0) == 0 and int(getattr(self, "_sync_busy_depth", 0) or 0) == 0:
            if bar is not None and callable(getattr(bar, "setVisible", None)):
                try:
                    bar.setVisible(False)
                except (RuntimeError, ValueError) as exc:
                    _LOGGER.debug(
                        "ImplantVNShellView._sync_editor_pending_busy: setVisible(False) skipped (%s)",
                        type(exc).__name__,
                    )

    def _on_pose_change(self) -> None:
        self._begin_sync_busy("Đang tính lại vùng an toàn sau khi chỉnh vị trí…")
        try:
            # Invalidate now, even if drag and Undo occur in the same Qt event loop.
            if self.session.is_real_case() and (
                self.session.real_decision_pose is not None
                or getattr(self.decision_panel, "context", None) is not None
            ):
                self.session.clear_decision()
                self.decision_panel.clear()
            if self.guide_export_panel is not None:
                self.guide_export_panel.refresh()
            # Re-lock window build/export before the deferred shell refresh.
            if getattr(self, "guide_window_panel", None) is not None:
                self.guide_window_panel.refresh()
            self._sync_editor_pending_busy(self._editor_is_pending())
            self.request_refresh()
        finally:
            self._end_sync_busy()

    def _on_windows_changed(self) -> None:
        if self.session_adapter is not None:
            self.session_adapter.on_windows_changed()

    def _refresh_cad_panels(self) -> None:
        if self.guide_window_panel is not None:
            self.guide_window_panel.refresh()
        if self.implant_edit_panel is not None:
            self.implant_edit_panel.refresh()
            self._sync_editor_pending_busy(self._editor_is_pending())

    def _after_session_install(self) -> None:
        self._drop_pano()
        self._drop_tooth_seg()
        self._drop_mesh_io()
        self.decision_panel.clear()  # ca mở lại: bỏ bảng quyết định cũ
        if self.chairside is not None:
            self.chairside.technical_step(self.session.current_step)
        if self._mode_combo is not None:
            self._mode_combo.blockSignals(True)
            self._mode_combo.setCurrentIndex(0)  # restore_shell_session đặt chế độ Bác sĩ
            self._mode_combo.blockSignals(False)

    def _build_real_fdi_box(self, layout: Any) -> None:
        """Ca thật: gợi ý AI + ô chọn FDI + nút xác nhận (ẩn khi không phải ca thật)."""
        box = qt.QWidget()
        v = qt.QVBoxLayout(box)
        self._real_fdi_label = qt.QLabel("")
        self._real_fdi_label.setWordWrap(True)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Răng mất"))
        self._real_fdi_combo = qt.QComboBox()
        self._real_fdi_combo.addItem("-- Chọn mã FDI --", None)
        for q in (1, 2, 3, 4):
            for n in range(1, 9):
                self._real_fdi_combo.addItem(f"FDI {q}{n}", q * 10 + n)
        self._real_fdi_btn = qt.QPushButton("Xác nhận vị trí mất răng (ca thật)")
        self._real_fdi_btn.clicked.connect(lambda _c=False: self._on_confirm_real_fdi())
        row.addWidget(self._real_fdi_combo)
        v.addWidget(self._real_fdi_label)
        v.addLayout(row)
        v.addWidget(self._real_fdi_btn)
        box.setVisible(False)
        self._real_fdi_box = box
        layout.addWidget(box)

    def _on_confirm_real_fdi(self) -> None:
        if self.session.layers.mode != "clinician" or not self.session.step_available(2):
            return
        actor = self._require_actor()
        if actor is None:
            return
        try:
            fdi = self.session.confirm_real_fdi(self._real_fdi_combo.currentData, actor)
            self._set_status(f"Bác sĩ {actor} đã xác nhận vị trí mất răng FDI {fdi} (gợi ý AI không tự có hiệu lực).")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _register_real_inputs(self) -> None:
        """A11-14: cho ShellSession biết mốc Bước 3 đã đặt (ống thần kinh, hạt giống xoang, mào xương) để tính khóa."""
        def canal() -> int:
            if self.canal_panel is not None:
                self.canal_panel.flush_pending()
            d = self.canal_panel.draft if self.canal_panel is not None else None
            return 0 if d is None else len(d.path.points)

        def sinus(kind: str) -> int:
            node = (getattr(self.sinus_panel, "_points", {}) or {}).get(kind) if self.sinus_panel is not None else None
            return 0 if node is None or node.GetScene() is None else int(node.GetNumberOfControlPoints() > 0)

        self.session.real_inputs.update(
            canal_points=canal, sinus_seed=lambda: sinus("seed"), crest_point=lambda: sinus("site"))

    def _actor_id(self) -> str:
        # Ô nhập mã đã bỏ; ``_clinician_input`` chỉ còn để test/script ghi đè người duyệt.
        if self._clinician_input is None:
            return LOCAL_CLINICIAN_ID
        return str(self._clinician_input.text).strip()

    def _require_actor(self) -> Optional[str]:
        """Trả mã bác sĩ nếu đã nhập; nếu trống thì báo hướng dẫn và trả None (không gọi gate)."""
        actor = self._actor_id()
        if not actor:
            self._set_status(ACTOR_REQUIRED_MESSAGE_VI)
            return None
        return actor

    def _step_open_or_explain(self, step_idx: int, strict: bool = False) -> bool:
        """True nếu bước đã mở khóa; nếu khóa thì nêu rõ bước còn chặn (trước khi gọi gate).

        ``strict=True`` (rà soát/duyệt) luôn dùng ngữ nghĩa kiểm định, kể cả khi chế độ Trải nghiệm mở xem mọi bước.
        """
        ok = self.session.step_available_strict(step_idx) if strict else self.session.step_available(step_idx)
        if ok:
            return True
        self._set_status(self.session.locked_message(step_idx))
        self.refresh()
        return False

    def _review_allowed(self) -> bool:
        """Rà soát/duyệt/từ chối chỉ ở chế độ Kiểm định chặt; chế độ Trải nghiệm không duyệt gì."""
        if self.session.layers.mode != "clinician":
            return False
        if self.session.demo_mode:
            self._set_status("Chế độ Trải nghiệm không duyệt bước. Chuyển sang 'Kiểm định chặt' để rà soát và duyệt.")
            return False
        return True

    # --- A11-15: chế độ quy trình, mở ca nhanh, làm mới gộp -----------------------------
    def _on_workflow_changed(self, _index: int = 0) -> None:
        if self._workflow_combo is None or self.session.layers.mode != "clinician":
            return
        mode = self._workflow_combo.currentData
        try:
            self.session.set_workflow_mode(mode)
            if mode == "demo":
                self._set_status("Chế độ Trải nghiệm: xem tự do 9 bước. " + DEMO_MODE_BADGE_VI + ".")
            else:
                self._set_status("Kiểm định chặt: khóa theo thứ tự và duyệt tay từng bước.")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def set_workflow_mode(self, mode: str) -> None:
        """Đặt chế độ quy trình qua ô chọn (dùng cho script/test)."""
        if self._workflow_combo is None:
            self.session.set_workflow_mode(mode)
            return
        idx = self._workflow_combo.findData(mode)
        if idx >= 0:
            self._workflow_combo.setCurrentIndex(idx)  # kích hoạt _on_workflow_changed

    def _adapter_open_busy(self) -> bool:
        adapter = getattr(self, "session_adapter", None)
        return bool(adapter is not None and getattr(adapter, "is_open_busy", False))

    def _record_main_thread_tick(self, elapsed_ms: float) -> None:
        cur = float(getattr(self, "_last_max_main_thread_tick_ms", 0.0) or 0.0)
        val = float(elapsed_ms)
        if val > cur:
            self._last_max_main_thread_tick_ms = val

    def _schedule_stage_callback(self, fn: Callable[[], None]) -> None:
        self._load_stage_fn = fn
        timer_cls = getattr(qt, "QTimer", None) if qt is not None else None
        single_shot = getattr(timer_cls, "singleShot", None) if timer_cls is not None else None
        if callable(single_shot):
            single_shot(0, fn)
            return
        if callable(timer_cls):
            t = getattr(self, "_load_stage_timer", None)
            if t is None:
                t = timer_cls(self.root_widget) if self.root_widget is not None else timer_cls()
                if hasattr(t, "setSingleShot"):
                    t.setSingleShot(True)
                if hasattr(t, "setInterval"):
                    t.setInterval(0)
                self._load_stage_timer = t
            try:
                t.timeout.disconnect()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("ImplantVNShellView: timer disconnect skipped (%s)", type(exc).__name__)
            t.timeout.connect(fn)
            t.start()

    def _set_load_busy(self, active: bool, message: Optional[str] = None) -> None:
        held = bool(getattr(self, "_load_busy_held", False))
        if active:
            if not held:
                self._load_busy_held = True
                self._set_busy_indicator(True, message)
        else:
            if held:
                self._load_busy_held = False
                self._set_busy_indicator(False)

    def _set_pdf_busy(self, active: bool, message: Optional[str] = None) -> None:
        held = bool(getattr(self, "_pdf_busy_held", False))
        if active:
            if not held:
                self._pdf_busy_held = True
                self._set_busy_indicator(True, message)
        else:
            if held:
                self._pdf_busy_held = False
                self._set_busy_indicator(False)

    @property
    def is_busy(self) -> bool:
        """True while an async case load, staged MRML install, session open, or draft PDF worker is in flight."""
        return bool(
            getattr(self, "_loading", False)
            or getattr(self, "_load_job", None) is not None
            or getattr(self, "_load_stage_fn", None) is not None
            or getattr(self, "_pdf_job", None) is not None
            or self._adapter_open_busy()
        )

    def _ensure_shell_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_shell_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ivn-shell")
            self._shell_executor = executor
        return executor

    def _can_run_shell_async(self) -> bool:
        return (
            qt is not None
            and callable(getattr(qt, "QTimer", None))
            and not getattr(self, "_closing", False)
        )

    def _cancel_shell_async_jobs(self, *, include_open: bool = True) -> None:
        self._load_gen = int(getattr(self, "_load_gen", 0)) + 1
        self._pdf_gen = int(getattr(self, "_pdf_gen", 0)) + 1
        stage_timer = getattr(self, "_load_stage_timer", None)
        if stage_timer is not None and callable(getattr(stage_timer, "stop", None)):
            stage_timer.stop()
        self._load_stage_fn = None
        for timer_attr, job_attr in (("_load_timer", "_load_job"), ("_pdf_timer", "_pdf_job")):
            timer = getattr(self, timer_attr, None)
            if timer is not None and callable(getattr(timer, "stop", None)):
                timer.stop()
            job = getattr(self, job_attr, None)
            setattr(self, job_attr, None)
            if job is not None:
                try:
                    job[0].cancel()
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.debug("ImplantVNShellView: cancel async job skipped (%s)", type(exc).__name__)
        if include_open:
            adapter = getattr(self, "session_adapter", None)
            cancel_open = getattr(adapter, "_cancel_open_job", None) if adapter is not None else None
            if callable(cancel_open):
                cancel_open()
        self._loading = False
        self._set_load_busy(False)
        self._set_pdf_busy(False)
        if include_open:
            try:
                self._set_busy_indicator(False, force_reset=True)
            except TypeError:
                self._set_busy_indicator(False)

    def wait_async(self, timeout_s: float = 180.0) -> None:
        """Wait for any in-flight async case load, staged install, session open, or draft PDF job."""
        import time

        deadline = time.monotonic() + max(0.0, float(timeout_s))
        adapter = getattr(self, "session_adapter", None)
        while (
            getattr(self, "_load_job", None) is not None
            or getattr(self, "_load_stage_fn", None) is not None
            or getattr(self, "_pdf_job", None) is not None
            or (adapter is not None and bool(getattr(adapter, "is_open_busy", False)))
        ):
            app = getattr(qt, "QApplication", None) if qt is not None else None
            proc = getattr(app, "processEvents", None) if app is not None else None
            if callable(proc):
                proc()
            if getattr(self, "_load_job", None) is not None:
                self._poll_load_demo()
            stage_fn = getattr(self, "_load_stage_fn", None)
            if stage_fn is not None and getattr(self, "_load_job", None) is None:
                self._load_stage_fn = None
                stage_fn()
            if getattr(self, "_pdf_job", None) is not None:
                self._poll_export_pdf()
            if adapter is not None and bool(getattr(adapter, "is_open_busy", False)):
                poll_open = getattr(adapter, "_poll_open_session", None)
                if callable(poll_open):
                    poll_open()
            if (
                getattr(self, "_load_job", None) is None
                and getattr(self, "_load_stage_fn", None) is None
                and getattr(self, "_pdf_job", None) is None
                and not (adapter is not None and bool(getattr(adapter, "is_open_busy", False)))
            ) or time.monotonic() >= deadline:
                break
            time.sleep(0.02)

    def open_case(self, key: str, *, async_load: Optional[bool] = None) -> None:
        """Nút mở nhanh: chọn ca trong ô rồi nạp (mặc định async khi có Qt; tránh nạp trùng ca đang mở)."""
        if self.is_busy or getattr(self, "_closing", False):
            return
        bundle = self.session.demo_bundle
        if bundle is not None and getattr(bundle, "case_key", None) == key:
            self._set_status("Ca này đang mở.")
            return
        self.select_demo_case(key)
        use_async = self._can_run_shell_async() if async_load is None else bool(async_load)
        self._on_load_demo(allow_async=use_async)

    def open_case_async(self, key: str) -> None:
        """Mở ca không chặn luồng UI (dùng ThreadPoolExecutor + QTimer khi sẵn sàng)."""
        self.open_case(key, async_load=True)

    def case_readiness_summary(self) -> CaseReadinessSummary:
        """Return a strictly PHI-safe DICOM/IOS & workflow readiness snapshot (read-only)."""
        chair = getattr(self, "chairside", None)
        if chair is not None and callable(getattr(chair, "case_readiness_summary", None)):
            return chair.case_readiness_summary()
        return build_case_readiness_summary(
            getattr(self, "session", None),
            reg_panel=getattr(self, "reg_panel", None),
            seg_running=False,
        )

    def readiness_card_text(self) -> str:
        """Return compact multi-line PHI-safe text for the quick case readiness card."""
        return self.case_readiness_summary().format_card_text()

    def request_refresh(self) -> None:
        """Gộp nhiều yêu cầu làm mới trong cùng một lượt sự kiện thành MỘT lần ``refresh()``."""
        if self._closing:
            return
        if self._refresh_timer is None:
            self.refresh()
        elif not self._refresh_timer.isActive():
            self._refresh_timer.start(0)

    def _refresh_audit_text(self) -> None:
        if self._audit_text is None:
            return
        if self._tabs is not None and self._tabs.currentIndex != 1:
            return  # chỉ dựng nhật ký khi tab Audit đang mở (giảm giật)
        lines = [_format_audit_log_entry_vi(ev) for ev in self.session.gate.graph.log]
        text = "\n".join(lines)
        if self._text_cache.get(-1) != text:
            self._text_cache[-1] = text
            self._audit_text.setPlainText(text)

    def _set_status(self, message: str) -> None:
        if self._status_label is not None:
            raw = _sanitize_catalog_path_note(str(message))
            text = _sanitize_ui_status_text(raw)
            if hasattr(self._status_label, "setToolTip"):
                self._status_label.setToolTip(text)
            self._status_label.setText(text)  # đã khử đường dẫn máy trạm/PHI; đủ chữ ở tooltip
            if self.chairside is not None:
                self.chairside.show_message(text)

    def _sync_combo_tooltip(self, *_args: Any) -> None:
        combo = getattr(self, "_demo_case_combo", None)
        if combo is None or not hasattr(combo, "setToolTip"):
            return
        cur_text = getattr(combo, "currentText", "")
        if callable(cur_text):
            cur_text = cur_text()
        combo.setToolTip(str(cur_text or ""))

    def _toggle_case_picker(self, *_args: Any) -> None:
        self._case_picker_expanded = not self._case_picker_expanded
        self.refresh()

    def _apply_bone_opacity_3d(self, opacity: float) -> None:
        scene = getattr(self.session, "demo_scene", None)
        seg_node = getattr(scene, "segmentation_node", None) if scene is not None else None
        if seg_node is None:
            return
        get_disp = getattr(seg_node, "GetDisplayNode", None)
        disp = get_disp() if callable(get_disp) else None
        set_seg_op = getattr(disp, "SetSegmentOpacity3D", None) if disp is not None else None
        if not callable(set_seg_op):
            return
        get_seg = getattr(seg_node, "GetSegmentation", None)
        seg = get_seg() if callable(get_seg) else None
        for sid in _BONE_SEGMENT_IDS:
            if seg is not None and callable(getattr(seg, "GetSegment", None)) and seg.GetSegment(sid) is None:
                continue
            try:
                set_seg_op(sid, float(opacity))
            except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                _LOGGER.debug("ImplantVNShellView._apply_bone_opacity_3d(%s) skipped (%s)", sid, type(exc).__name__)

    def _auto_adjust_bone_opacity_for_step(self, step_idx: int) -> None:
        if self._bone_opacity_user_adjusted or self.session.demo_bundle is None:
            return
        if self.session.layers.mode != "clinician":
            return
        target = _AUTO_TRANSLUCENT_BONE_OPACITY if step_idx in _AUTO_TRANSLUCENT_BONE_STEPS else _DEFAULT_BONE_OPACITY
        try:
            self.session.layers.set_layer_opacity("bone", target)
        except (ValueError, RuntimeError) as exc:
            _LOGGER.debug("ImplantVNShellView._auto_adjust_bone_opacity_for_step skipped (%s)", type(exc).__name__)
            return
        slider = self._layer_sliders.get("bone")
        if slider is not None:
            slider.blockSignals(True)
            slider.setValue(int(round(target * 100)))
            slider.blockSignals(False)
        self._apply_bone_opacity_3d(target)

    def _refresh_case_qc_dashboard(self) -> Any:
        from .case_qc_dashboard import build_case_qc_dashboard_state, collect_live_case_qc_inputs

        try:
            inputs = collect_live_case_qc_inputs(self)
            state = build_case_qc_dashboard_state(self.session, **inputs)
            self.case_qc_state = state
            if self.case_qc_dashboard is not None:
                self.case_qc_dashboard.apply_state(state)
            return state
        except Exception as exc:  # noqa: BLE001 - read-only QC refresh must never break shell
            _LOGGER.debug("ImplantVNShellView._refresh_case_qc_dashboard skipped (%s)", type(exc).__name__)
            return None

    def go_step(self, step_idx: int) -> bool:
        """Navigate to *step_idx* (1..9) strictly gated by ``session.step_available``."""
        if self._loading or self._closing or self.session.layers.mode != "clinician":
            return False
        if type(step_idx) is not int or not (1 <= step_idx <= len(STEPS)):
            return False
        if not self.session.step_available(step_idx):
            self._set_status(self.session.locked_message(step_idx))
            return False
        if self.chairside is not None and not self.chairside.advanced.checked:
            self.chairside.open_tool(step_idx)
            ok = self.session.current_step == step_idx
            if ok and callable(getattr(self.chairside, "reset_scroll", None)):
                self.chairside.reset_scroll()
            return ok
        if self._tabs is not None and hasattr(self._tabs, "setCurrentIndex"):
            self._tabs.setCurrentIndex(0)
        self._on_select_step(step_idx)
        ok = self.session.current_step == step_idx
        if ok and self.chairside is not None and callable(getattr(self.chairside, "reset_scroll", None)):
            self.chairside.reset_scroll()
        return ok

    def select_demo_case(self, key: str) -> None:
        """Đặt ô chọn ca theo mã ca (``r46``/``r16``) mà không kích hoạt nạp."""
        combo = self._demo_case_combo
        if combo is None:
            return
        idx = combo.findData(key)
        if idx >= 0 and combo.currentIndex != idx:
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    def load_selected_demo(self) -> None:
        """Hành vi của nút "Nạp ca demo" (dùng chung cho UI và script chụp ảnh)."""
        self._on_load_demo()

    def _loaded_disclaimer(self) -> str:
        bundle = self.session.demo_bundle
        return bundle.disclaimer_vi if bundle is not None else DEMO_DISCLAIMER_VI

    def _pick_clinic_case(self) -> Optional[tuple]:
        from ..logic import clinic_case_import

        folder = qt.QFileDialog.getExistingDirectory(self.root_widget, "Thư mục chứa một series DICOM CBCT")
        if not folder:
            return None
        suffixes = tuple(getattr(clinic_case_import, "CLINIC_IOS_SUFFIXES", (".stl", ".ply")))
        patterns = " ".join(f"*{s.lower()} *{s.upper()}" for s in suffixes)
        ios = qt.QFileDialog.getOpenFileName(
            self.root_widget, "Lưới IOS cùng ca (mm)", "", f"IOS ({patterns})"
        )
        if not ios:
            return None
        return self._pick_clinic_site(folder, ios)

    def _pick_clinic_site(self, folder: str, ios: str) -> Optional[tuple]:
        from ..logic import clinic_case_import

        dialog = qt.QDialog(self.root_widget)
        dialog.setObjectName("ivnClinicSite")
        dialog.setWindowTitle("Xác định hàm của IOS")
        form = qt.QFormLayout(dialog)
        jaw, fdi = qt.QComboBox(), qt.QComboBox()
        jaw.setObjectName("ivnClinicJaw")
        fdi.setObjectName("ivnClinicFDI")
        jaw.addItem("Chọn hàm…", None)
        jaw.addItem("Hàm dưới", "lower")
        jaw.addItem("Hàm trên", "upper")
        form.addRow("Hàm của IOS", jaw)
        form.addRow("FDI (tùy chọn, chưa xác nhận)", fdi)
        seg_state: Dict[str, Optional[str]] = {"dir": None}
        if callable(getattr(clinic_case_import, "attach_precomputed_segmentation", None)):
            seg_row = qt.QHBoxLayout()
            seg_label = qt.QLabel("Chưa chọn (chạy phân đoạn sau)")
            seg_label.setWordWrap(True)
            seg_btn = qt.QPushButton("Chọn thư mục phân đoạn IVN…")

            def _choose_seg(*_args: Any) -> None:
                picked = qt.QFileDialog.getExistingDirectory(
                    dialog, "Thư mục chứa seg.npz và seg_meta.json cùng ca"
                )
                if picked:
                    seg_state["dir"] = picked
                    seg_label.setText("Đã chọn thư mục phân đoạn IVN (sẽ kiểm khớp SHA-256).")

            seg_btn.clicked.connect(_choose_seg)
            seg_row.addWidget(seg_btn)
            seg_row.addWidget(seg_label, 1)
            form.addRow("Phân đoạn sẵn (tùy chọn)", seg_row)
        form.addRow(qt.QLabel("Chỉ lưu tại máy. Kiểm tra đúng ca và chiều trái/phải."))
        buttons = qt.QDialogButtonBox()
        buttons.setStandardButtons(qt.QDialogButtonBox.Ok | qt.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        def choose_jaw(*_args):
            selected = jaw.currentData in ("lower", "upper")
            buttons.button(qt.QDialogButtonBox.Ok).setEnabled(selected)
            fdi.clear()
            fdi.addItem("Chưa chọn", None)
            fdi.setEnabled(selected)
            if selected:
                for quadrant in ((3, 4) if jaw.currentData == "lower" else (1, 2)):
                    for tooth in range(1, 9):
                        code = 10 * quadrant + tooth
                        fdi.addItem(str(code), code)

        jaw.currentIndexChanged.connect(choose_jaw)
        choose_jaw()
        try:
            if not dialog.exec_():
                return None
            if seg_state["dir"]:
                return folder, ios, jaw.currentData, fdi.currentData, seg_state["dir"]
            return folder, ios, jaw.currentData, fdi.currentData
        finally:
            dialog.deleteLater()

    def open_clinic_case(self) -> None:
        """Keep the current case intact if selection is cancelled or either input fails QC."""
        from ..logic import clinic_case_import
        from ..logic.clinic_case_import import ClinicImportError, import_clinic_case

        if self._loading or self._closing or self.session.layers.mode != "clinician":
            return
        try:
            choice = (self.clinic_case_provider or self._pick_clinic_case)()
            if not choice or self._closing or self.session.layers.mode != "clinician":
                return
            seg_dir = choice[4] if len(choice) >= 5 else None
            bundle = import_clinic_case(*choice[:4])
            if seg_dir:
                attach_fn = getattr(clinic_case_import, "attach_precomputed_segmentation", None)
                if callable(attach_fn):
                    bundle = attach_fn(bundle, seg_dir)
        except ClinicImportError as exc:
            self._set_status(f"Không mở được ca mới. {exc}")
            return
        except Exception:
            self._set_status("Không mở được ca mới. Kiểm tra thư mục DICOM và tệp IOS.")
            return
        self.install_clinic_case(bundle)

    def install_clinic_case(self, bundle: Any) -> None:
        from ..logic.clinic_case_import import validate_clinic_identity
        from ..logic.view_fit import fit_views

        if self._loading or self._closing or self._adapter_open_busy() or self.session.layers.mode != "clinician":
            return
        validate_clinic_identity(bundle)
        self._loading = True
        scene = None
        loaded = False
        self._set_busy_indicator(True, "Đang nạp ca phòng khám…")
        try:
            if self._closing:
                return
            try:
                self._before_case_change(opening_clinic=True, cancel_async=True, reset_mpr=False)
            except TypeError:
                self._before_case_change(opening_clinic=True)
            scene = self._scene_loader(bundle) if self._scene_loader else None
            self.session.load_real_bundle(bundle, scene)
            self.decision_panel.clear()
            self._bind_session_case()
            if scene is not None and self._scene_sync is not None:
                self._scene_sync(scene)
            loaded = True
            self._set_status(f"Đã nạp ca phòng khám. {bundle.disclaimer_vi}")
        except Exception:
            # stageBundleScene may already have removed the previous volume.
            if scene is not None:
                scene.remove_all()
            if self.session_panel is not None:
                self.session_panel.unbind()
            self.session.close_case()
            self.decision_panel.clear()
            self._set_status("Không dựng được cảnh CBCT và IOS. Cần mở lại ca.")
        finally:
            self._loading = False
            self._set_busy_indicator(False)
        self.refresh()
        if loaded and scene is not None and getattr(scene, "volume_node", None) is not None and self._scene_sync is not None:
            self._flush_ui_events()
            if not self._closing:
                self._reset_slice_orientations_safe()
                fit_views(scene.volume_node, _visible_fit_meshes(scene))
        if loaded and self.chairside is not None:
            if callable(getattr(self.chairside, "reset_scroll", None)):
                self.chairside.reset_scroll()
        if self.chairside is not None and self.session.demo_bundle is bundle:
            self.chairside.prepare_masks()

    def _set_busy_indicator(
        self,
        active: bool,
        message: Optional[str] = None,
        *,
        force_reset: bool = False,
    ) -> None:
        depth = int(getattr(self, "_busy_depth", 0) or 0)
        if force_reset:
            self._busy_depth = 0
            self._editor_pending_busy = False
            active = False
        elif active:
            if getattr(self, "_closing", False):
                return
            depth += 1
            self._busy_depth = depth
            if message:
                self._set_status(message)
            if depth > 1:
                return
        else:
            if depth > 0:
                depth -= 1
                self._busy_depth = depth
                if depth > 0:
                    return
            else:
                self._busy_depth = 0
        bar = getattr(self, "_busy_progress", None)
        if bar is not None and callable(getattr(bar, "setVisible", None)):
            if active or not getattr(self, "_editor_pending_busy", False):
                try:
                    bar.setVisible(bool(active))
                except (RuntimeError, ValueError) as exc:
                    _LOGGER.debug("ImplantVNShellView._set_busy_indicator: setVisible skipped (%s)", type(exc).__name__)
        app = getattr(qt, "QApplication", None) if qt is not None else None
        qt_ns = getattr(qt, "Qt", None) if qt is not None else None
        if active:
            wait_cursor = getattr(qt_ns, "WaitCursor", None)
            set_cursor = getattr(app, "setOverrideCursor", None)
            if not getattr(self, "_busy_cursor_active", False) and wait_cursor is not None and callable(set_cursor):
                cursor_arg = wait_cursor
                qcursor_cls = getattr(qt, "QCursor", None)
                if callable(qcursor_cls):
                    try:
                        cursor_arg = qcursor_cls(wait_cursor)
                    except (RuntimeError, TypeError, ValueError):
                        cursor_arg = wait_cursor
                try:
                    set_cursor(cursor_arg)
                    self._busy_cursor_active = True
                except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                    _LOGGER.debug("ImplantVNShellView._set_busy_indicator: setOverrideCursor skipped (%s)", type(exc).__name__)
            self._flush_ui_events()
        else:
            restore_cursor = getattr(app, "restoreOverrideCursor", None)
            if getattr(self, "_busy_cursor_active", False) and callable(restore_cursor):
                try:
                    restore_cursor()
                except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                    _LOGGER.debug("ImplantVNShellView._set_busy_indicator: restoreOverrideCursor skipped (%s)", type(exc).__name__)
                self._busy_cursor_active = False

    def _flush_ui_events(self) -> None:
        status_label = getattr(self, "_status_label", None)
        if status_label is not None and callable(getattr(status_label, "repaint", None)):
            status_label.repaint()
        chair = getattr(self, "chairside", None)
        aux_targets = (
            getattr(self, "_busy_progress", None),
            getattr(chair, "message", None) if chair is not None else None,
            getattr(chair, "inline_status", None) if chair is not None else None,
        )
        for widget in aux_targets:
            if widget is not None and callable(getattr(widget, "repaint", None)):
                try:
                    widget.repaint()
                except (RuntimeError, ValueError) as exc:
                    _LOGGER.debug("ImplantVNShellView._flush_ui_events: repaint skipped (%s)", type(exc).__name__)
        app = getattr(qt, "QApplication", None) if qt is not None else None
        proc = getattr(app, "processEvents", None) if app is not None else None
        if callable(proc):
            event_loop = getattr(qt, "QEventLoop", None) if qt is not None else None
            flags = getattr(event_loop, "ExcludeUserInputEvents", None) if event_loop is not None else None
            if flags is not None:
                try:
                    proc(flags)
                    return
                except (TypeError, ValueError) as exc:
                    _LOGGER.debug("ImplantVNShellView._flush_ui_events: processEvents(flags) skipped (%s)", type(exc).__name__)
            proc()

    def _finalize_loaded_case(self, key: str, scene: Any) -> None:
        self.refresh()
        if scene is not None and getattr(scene, "volume_node", None) is not None:
            from ..logic.view_fit import fit_views

            try:
                self._flush_ui_events()
                if not self._closing:
                    self._reset_slice_orientations_safe()
                    fit_views(scene.volume_node, _visible_fit_meshes(scene))
            except ImportError as exc:
                _LOGGER.debug("ImplantVNShellView._finalize_loaded_case: fit_views skipped (%s)", type(exc).__name__)
        if self._closing:
            return
        if self.chairside is not None:
            if callable(getattr(self.chairside, "reset_scroll", None)):
                self.chairside.reset_scroll()
            self.chairside.prepare_masks()

    def _loaded_case_status(self, key: str) -> str:
        return (
            f"Đã nạp ca {str(key).upper()} — {self._loaded_disclaimer()}. "
            + (
                "Chế độ Trải nghiệm: bấm bước bất kỳ để xem; chưa có gì được duyệt."
                if self.session.demo_mode
                else "Mọi bước vẫn chờ bác sĩ rà soát và duyệt."
                + (" Các bước thiếu dữ liệu đang khóa (bấm bước để xem lý do)." if self.session.is_real_case() else "")
            )
        )

    def _build_staged_scene_steps(
        self,
        bundle: Any,
        scene_box: Dict[str, Any],
        *,
        loader: Optional[Callable[[Any], Any]] = None,
    ) -> List[Callable[[], None]]:
        """Split real Slicer MRML creation across short QTimer ticks (volume, meshes, seg, closed surface)."""
        import sys

        loader_fn = self._scene_loader if loader is None else loader
        slicer_mod = sys.modules.get("slicer")
        can_stage_mrml = (
            getattr(bundle, "is_real", False)
            and slicer_mod is not None
            and hasattr(slicer_mod, "mrmlScene")
            and getattr(loader_fn, "__name__", "") == "stageBundleScene"
            and getattr(bundle, "volume_data", None) is not None
            and getattr(bundle, "volume_affine_lps", None) is not None
        )
        if not can_stage_mrml:
            if loader_fn is None:
                return []
            return [lambda: scene_box.__setitem__("scene", loader_fn(bundle))]

        steps: List[Callable[[], None]] = []
        prefix = f"ImplantVN_{str(bundle.case_key).upper()}"

        def _step_clear_and_volume() -> None:
            from ..logic.mrml_bridge import array_and_affine_lps_to_volume_node
            from ..logic.real_sample_scene import RealSampleSceneRefs

            old_scene = getattr(self.session, "demo_scene", None)
            if old_scene is not None:
                old_scene.remove_all()
                if hasattr(old_scene, "segmentation_node"):
                    old_scene.segmentation_node = None
            refs = RealSampleSceneRefs(disclaimer=bundle.disclaimer_vi)
            scene_box["scene"] = refs
            refs.volume_node = array_and_affine_lps_to_volume_node(
                bundle.volume_data,
                bundle.volume_affine_lps,
                name=f"{prefix}_CBCT",
            )
            refs.groups = {"volume": [refs.volume_node], "meshes": list(refs.mesh_nodes)}

        steps.append(_step_clear_and_volume)

        for idx, mesh in enumerate(tuple(getattr(bundle, "meshes", ()) or ())):
            def _step_mesh(i: int = idx, m: Any = mesh) -> None:
                from ..logic.real_sample_scene import _COLORS, _fast_model_node

                refs = scene_box["scene"]
                node = _fast_model_node(
                    m.vertices_lps,
                    m.faces,
                    name=f"{prefix}_{m.name}_CHUA_DANG_KY",
                    color=_COLORS[i % len(_COLORS)],
                    opacity=0.7,
                )
                refs.mesh_nodes.append(node)
                refs.groups["meshes"] = list(refs.mesh_nodes)

            steps.append(_step_mesh)

        masks_dict = getattr(bundle, "masks", None) or {}
        if masks_dict:
            from ..logic.real_sample_scene import REAL_SEGMENT_SPECS

            valid_items = [(k, masks_dict[k]) for k in masks_dict if k in REAL_SEGMENT_SPECS]
            if valid_items:
                def _step_create_seg() -> None:
                    refs = scene_box["scene"]
                    seg_node = slicer_mod.mrmlScene.AddNewNodeByClass(
                        "vtkMRMLSegmentationNode",
                        f"{prefix}_Segmentation_DentalSegmentator_AI_NHAP",
                    )
                    seg_node.CreateDefaultDisplayNodes()
                    seg_node.SetReferenceImageGeometryParameterFromVolumeNode(refs.volume_node)
                    refs.segmentation_node = seg_node
                    refs.groups["segmentation"] = [seg_node]

                steps.append(_step_create_seg)

                for seg_key, seg_mask in valid_items:
                    def _step_add_segment(k: str = seg_key, mask_arr: Any = seg_mask) -> None:
                        import numpy as np

                        refs = scene_box["scene"]
                        spec = REAL_SEGMENT_SPECS[k]
                        seg_node = refs.segmentation_node
                        segmentation = seg_node.GetSegmentation()
                        segmentation.AddEmptySegment(spec.segment_id, spec.name_vi)
                        segment = segmentation.GetSegment(spec.segment_id)
                        segment.SetColor(*[float(c) for c in spec.color_rgb])
                        slicer_mod.util.updateSegmentBinaryLabelmapFromArray(
                            np.asarray(mask_arr, dtype=np.uint8),
                            seg_node,
                            spec.segment_id,
                            refs.volume_node,
                        )

                    steps.append(_step_add_segment)

                for seg_key, _seg_mask in valid_items:
                    def _step_segment_closed_surface(k: str = seg_key) -> None:
                        refs = scene_box["scene"]
                        seg_node = refs.segmentation_node
                        if seg_node is None:
                            return
                        spec = REAL_SEGMENT_SPECS[k]
                        segmentation = seg_node.GetSegmentation() if callable(getattr(seg_node, "GetSegmentation", None)) else None
                        if segmentation is None or not callable(getattr(segmentation, "GetSegment", None)):
                            return
                        segment = segmentation.GetSegment(spec.segment_id)
                        if segment is None:
                            return
                        try:
                            get_param = getattr(segmentation, "GetConversionParameter", None)
                            joint_val = str(get_param("Joint smoothing")) if callable(get_param) else ""
                            if joint_val in ("1", "true", "True"):
                                return
                            import vtkSegmentationCore  # type: ignore

                            closed_name = vtkSegmentationCore.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()
                            if callable(getattr(segment, "GetRepresentation", None)) and segment.GetRepresentation(closed_name) is not None:
                                return
                            rule = vtkSegmentationCore.vtkBinaryLabelmapToClosedSurfaceConversionRule()
                            set_param = getattr(rule, "SetConversionParameter", None)
                            if callable(get_param) and callable(set_param):
                                set_param("Joint smoothing", "0")
                                for pname in (
                                    "Decimation factor",
                                    "Smoothing factor",
                                    "Compute surface normals",
                                    "Oversampling factor",
                                    "Crop to reference image geometry",
                                    "Reference image geometry",
                                ):
                                    val = get_param(pname)
                                    if val:
                                        set_param(pname, val)
                            if callable(getattr(rule, "Convert", None)):
                                rule.Convert(segment)
                        except Exception as exc:  # noqa: BLE001 - fall back to CreateClosedSurfaceRepresentation in finalize step
                            _LOGGER.debug(
                                "ImplantVNShellView: per-segment closed surface(%s) skipped (%s)",
                                spec.segment_id,
                                type(exc).__name__,
                            )

                    steps.append(_step_segment_closed_surface)

                def _step_closed_surface() -> None:
                    refs = scene_box["scene"]
                    seg_node = refs.segmentation_node
                    if seg_node is None:
                        return
                    seg_obj = seg_node.GetSegmentation() if callable(getattr(seg_node, "GetSegmentation", None)) else None
                    all_ready = False
                    if (
                        seg_obj is not None
                        and callable(getattr(seg_obj, "GetSegment", None))
                    ):
                        try:
                            import vtkSegmentationCore  # type: ignore

                            closed_name = vtkSegmentationCore.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()
                            expected_ids = [REAL_SEGMENT_SPECS[k].segment_id for k, _ in valid_items]
                            all_ready = bool(expected_ids) and all(
                                (seg_obj.GetSegment(sid) is not None)
                                and callable(getattr(seg_obj.GetSegment(sid), "GetRepresentation", None))
                                and (seg_obj.GetSegment(sid).GetRepresentation(closed_name) is not None)
                                for sid in expected_ids
                            )
                        except Exception as exc:  # noqa: BLE001
                            _LOGGER.debug("ImplantVNShellView: closed-surface readiness check skipped (%s)", type(exc).__name__)
                    if not all_ready:
                        seg_node.CreateClosedSurfaceRepresentation()
                    else:
                        if callable(getattr(seg_node, "Modified", None)):
                            seg_node.Modified()
                        get_disp = getattr(seg_node, "GetDisplayNode", None)
                        disp = get_disp() if callable(get_disp) else None
                        if disp is not None and callable(getattr(disp, "Modified", None)):
                            disp.Modified()

                steps.append(_step_closed_surface)

        return steps

    def _install_real_bundle_on_main_thread(self, key: str, bundle: Any) -> Any:
        try:
            self._before_case_change(cancel_async=False, reset_mpr=False)
        except TypeError:
            self._before_case_change()
        scene = self._scene_loader(bundle)
        self.session.load_real_bundle(bundle, scene)
        if scene is not None:
            self._scene_sync(scene)
        self.decision_panel.clear()
        self._bind_session_case()
        self._set_status(self._loaded_case_status(key))
        return scene

    def _run_staged_real_load(self, key: str, bundle: Any, gen: int) -> None:
        import time

        scene_box: Dict[str, Any] = {"scene": None}
        steps: List[Callable[[], None]] = []

        def _step_before() -> None:
            try:
                self._before_case_change(cancel_async=False, reset_mpr=False)
            except TypeError:
                self._before_case_change()

        steps.append(_step_before)
        steps.extend(self._build_staged_scene_steps(bundle, scene_box, loader=self._scene_loader))

        def _step_bind() -> None:
            scene = scene_box["scene"]
            self.session.load_real_bundle(bundle, scene)
            if scene is not None:
                self._scene_sync(scene)
            self.decision_panel.clear()
            self._bind_session_case()
            self._set_status(self._loaded_case_status(key))

        steps.append(_step_bind)

        def _step_finalize_views() -> None:
            scene = scene_box["scene"]
            if scene is not None and getattr(scene, "volume_node", None) is not None:
                from ..logic.view_fit import fit_views

                try:
                    self._flush_ui_events()
                    if not self._closing and gen == int(getattr(self, "_load_gen", 0)):
                        self._reset_slice_orientations_safe()
                        fit_views(scene.volume_node, _visible_fit_meshes(scene))
                except ImportError as exc:
                    _LOGGER.debug("ImplantVNShellView._run_staged_real_load: fit_views skipped (%s)", type(exc).__name__)
            else:
                self._reset_slice_orientations_safe()

        steps.append(_step_finalize_views)

        def _step_prepare_chairside() -> None:
            if self._closing or gen != int(getattr(self, "_load_gen", 0)):
                return
            if self.chairside is not None:
                if callable(getattr(self.chairside, "reset_scroll", None)):
                    self.chairside.reset_scroll()
                self.chairside.prepare_masks()

        steps.append(_step_prepare_chairside)

        stage_timings: Dict[str, float] = {}
        self._last_stage_timings_ms = stage_timings
        step_counter = [0]

        def _pump_next() -> None:
            t0 = time.perf_counter()
            self._load_stage_fn = None
            if (
                gen != int(getattr(self, "_load_gen", 0))
                or self._closing
                or self.session.layers.mode != "clinician"
            ):
                steps.clear()
                self._loading = False
                self._set_load_busy(False)
                self._record_main_thread_tick((time.perf_counter() - t0) * 1000.0)
                return
            if not steps:
                self._loading = False
                self._set_load_busy(False)
                self.refresh()
                self._record_main_thread_tick((time.perf_counter() - t0) * 1000.0)
                return
            step = steps.pop(0)
            step_idx = step_counter[0]
            step_counter[0] += 1
            step_label = f"{step_idx}_{getattr(step, '__name__', 'stage')}"
            try:
                step()
            except Exception as exc:  # noqa: BLE001
                steps.clear()
                partial = scene_box.get("scene")
                if partial is not None and callable(getattr(partial, "remove_all", None)):
                    try:
                        partial.remove_all()
                    except Exception as cleanup_exc:  # noqa: BLE001
                        _LOGGER.debug("ImplantVNShellView: partial scene cleanup skipped (%s)", type(cleanup_exc).__name__)
                self._loading = False
                self._set_load_busy(False)
                self._set_status(f"BLOCKED: không nạp được ca demo: {exc}")
                self.refresh()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                stage_timings[step_label] = dt_ms
                self._record_main_thread_tick(dt_ms)
                return
            dt_ms = (time.perf_counter() - t0) * 1000.0
            stage_timings[step_label] = dt_ms
            if (
                gen != int(getattr(self, "_load_gen", 0))
                or self._closing
                or self.session.layers.mode != "clinician"
            ):
                steps.clear()
                self._loading = False
                self._set_load_busy(False)
                self._record_main_thread_tick(dt_ms)
                return
            if steps:
                self._schedule_stage_callback(_pump_next)
            else:
                self._loading = False
                self._set_load_busy(False)
                self.refresh()
            self._record_main_thread_tick(dt_ms)

        self._schedule_stage_callback(_pump_next)

    def _start_async_real_load(self, key: str) -> bool:
        from ..logic.real_sample import get_real_bundle, is_real_key

        if not (
            self._can_run_shell_async()
            and is_real_key(key)
            and callable(getattr(self, "_scene_loader", None))
            and callable(getattr(self, "_scene_sync", None))
            and getattr(self, "_load_job", None) is None
            and getattr(self, "_load_stage_fn", None) is None
            and not self._adapter_open_busy()
        ):
            return False
        self._last_max_main_thread_tick_ms = 0.0
        self._load_gen = int(getattr(self, "_load_gen", 0)) + 1
        gen = self._load_gen
        self._loading = True
        self._set_load_busy(True, f"Đang nạp ca {str(key).upper()}… (~10–20 giây)")
        self.refresh()
        if (
            self._closing
            or gen != int(getattr(self, "_load_gen", 0))
            or self.session.layers.mode != "clinician"
            or self._adapter_open_busy()
        ):
            self._loading = False
            self._set_load_busy(False)
            return True
        try:
            future = self._ensure_shell_executor().submit(get_real_bundle, key)
        except Exception as exc:  # noqa: BLE001
            self._load_job = None
            self._loading = False
            self._set_load_busy(False)
            self._set_status(f"BLOCKED: không nạp được ca demo: {exc}")
            self.refresh()
            return True
        self._load_job = (future, gen, key)
        timer = getattr(self, "_load_timer", None)
        if timer is None:
            timer = qt.QTimer(self.root_widget) if self.root_widget is not None else qt.QTimer()
            timer.setInterval(60)
            timer.timeout.connect(self._poll_load_demo)
            self._load_timer = timer
        timer.start()
        return True

    def _poll_load_demo(self) -> None:
        import time

        stage_fn = getattr(self, "_load_stage_fn", None)
        if stage_fn is not None and getattr(self, "_load_job", None) is None:
            self._load_stage_fn = None
            stage_fn()
            return
        job = getattr(self, "_load_job", None)
        if job is None:
            timer = getattr(self, "_load_timer", None)
            if timer is not None and callable(getattr(timer, "stop", None)):
                timer.stop()
            return
        t0 = time.perf_counter()
        try:
            future, gen, key = job
            if gen != int(getattr(self, "_load_gen", 0)) or self._closing or self.session.layers.mode != "clinician":
                self._load_job = None
                timer = getattr(self, "_load_timer", None)
                if timer is not None and callable(getattr(timer, "stop", None)):
                    timer.stop()
                self._loading = False
                self._set_load_busy(False)
                return
            if not future.done():
                return
            self._load_job = None
            timer = getattr(self, "_load_timer", None)
            if timer is not None and callable(getattr(timer, "stop", None)):
                timer.stop()
            try:
                bundle = future.result()
                self._run_staged_real_load(key, bundle, gen)
            except Exception as exc:  # noqa: BLE001
                self._loading = False
                self._set_load_busy(False)
                self._set_status(f"BLOCKED: không nạp được ca demo: {exc}")
                self.refresh()
        finally:
            self._record_main_thread_tick((time.perf_counter() - t0) * 1000.0)

    def _on_load_demo(self, *, allow_async: Optional[bool] = None) -> None:
        if (
            self._loading
            or self._closing
            or getattr(self, "_load_job", None) is not None
            or getattr(self, "_load_stage_fn", None) is not None
            or self._adapter_open_busy()
            or self.session.layers.mode != "clinician"
        ):
            return
        if self.demo_loader is None or self._demo_case_combo is None:
            self._set_status("BLOCKED: chưa cấu hình trình nạp ca demo.")
            return
        key = self._demo_case_combo.currentData
        use_async = self._can_run_shell_async() if allow_async is None else bool(allow_async)
        if use_async and self._start_async_real_load(str(key)):
            return
        self._loading = True
        loaded = False
        scene = None
        try:
            self._set_load_busy(True, f"Đang nạp ca {str(key).upper()}… (~10–20 giây)")
            if self._closing:
                return
            from ..logic.real_sample import get_real_bundle, is_real_key

            if (
                is_real_key(key)
                and callable(getattr(self, "_scene_loader", None))
                and callable(getattr(self, "_scene_sync", None))
            ):
                # Avoid duplicate fit_views() inside loadRealSampleCase + _finalize_loaded_case.
                bundle = get_real_bundle(str(key))
                scene = self._install_real_bundle_on_main_thread(str(key), bundle)
            else:
                try:
                    self._before_case_change(reset_mpr=False)
                except TypeError:
                    self._before_case_change()
                self.demo_loader(key)
                scene = getattr(self.session, "demo_scene", None)
                self.decision_panel.clear()  # ca mới: bỏ bảng quyết định của ca cũ
                self._bind_session_case()  # A11-09: lịch sử Hoàn tác mới cho ca vừa nạp
                self._set_status(self._loaded_case_status(str(key)))
            loaded = True
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: không nạp được ca demo: {exc}")
        finally:
            self._loading = False
            self._set_load_busy(False)
        if loaded:
            self._finalize_loaded_case(str(key), scene)
        else:
            self.refresh()

    def _export_blocked_text(self, exc: Exception) -> str:
        safe_exc = _sanitize_ui_status_text(str(exc))
        text = f"BLOCKED: {safe_exc}"
        return text + " | " + EXPORT_BLOCKED_DEMO_VI if self.session.demo_mode else text

    def open_drill_protocol(self) -> bool:
        """Open/focus the guarded Step 7 drill protocol panel (called by StudioTopBar)."""
        if self._loading or self._closing:
            return False
        prev_step = getattr(self.session, "current_step", None) if self.session is not None else None
        self._begin_sync_busy("Đang xử lý trình tự mũi khoan & cữ 3D…")
        try:
            if self.chairside is not None and hasattr(self.chairside, "open_drill_protocol"):
                opened = bool(self.chairside.open_drill_protocol())
                now_step = getattr(self.session, "current_step", None) if self.session is not None else None
                if (
                    opened
                    and not (prev_step != 7 and now_step == 7)
                    and callable(getattr(self.session, "current_real_pose", None))
                ):
                    self._focus_3d_camera_on_pose(self.session.current_real_pose())
                return opened
            if self.session is None or self.session.demo_bundle is None:
                self._set_status("Chưa mở ca: hãy mở ca mẫu hoặc ca phòng khám trước khi xem Bảng khoan.")
                return False
            if self.session.layers.mode != "clinician" or self.session.gate.is_intake_blocked is not False:
                self._set_status("Bảng khoan chỉ khả dụng ở chế độ bác sĩ khi hồ sơ không bị khóa QC.")
                return False
            self._on_select_step(7)
            if self.session.current_step != 7:
                return False
            guide = self.guide_export_panel
            if guide is not None:
                drill_avail_fn = getattr(guide, "_drill_available", None)
                can_drill = bool(drill_avail_fn()) if callable(drill_avail_fn) else False
                drill_box = getattr(guide, "drill_box", None)
                if can_drill and drill_box is not None:
                    drill_box.collapsed = False
                    refresh_drill = getattr(guide, "_refresh_drill", None)
                    if callable(refresh_drill) and getattr(guide, "drill_panel", None) is None:
                        refresh_drill()
                elif not can_drill:
                    self._set_status(
                        "Đã mở Bước 7 · Bảng khoan: ca phòng khám / kiểm định cần bộ kit hãng đã đối chiếu "
                        "(không tự kích hoạt kit mô phỏng V2-03)."
                    )
            if callable(getattr(self.session, "current_real_pose", None)):
                self._focus_3d_camera_on_pose(self.session.current_real_pose())
            return True
        finally:
            self._end_sync_busy()

    def _poll_export_pdf(self) -> None:
        import time

        job = getattr(self, "_pdf_job", None)
        if job is None:
            timer = getattr(self, "_pdf_timer", None)
            if timer is not None and callable(getattr(timer, "stop", None)):
                timer.stop()
            return
        t0 = time.perf_counter()
        try:
            future, gen, bundle_ref, pose_snap, fdi_snap = job
            live_pose_fn = getattr(self.session, "current_real_pose", None)
            live_pose = live_pose_fn() if callable(live_pose_fn) else None
            live_fdi = getattr(self.session, "real_fdi_confirmed", None)
            if (
                gen != int(getattr(self, "_pdf_gen", 0))
                or self._closing
                or self.session.demo_bundle is not bundle_ref
                or not self.session.demo_mode
                or self.session.layers.mode != "clinician"
                or getattr(self.session.gate, "is_intake_blocked", None) is not False
                or live_pose != pose_snap
                or live_fdi != fdi_snap
            ):
                self._pdf_job = None
                timer = getattr(self, "_pdf_timer", None)
                if timer is not None and callable(getattr(timer, "stop", None)):
                    timer.stop()
                self._loading = False
                self._set_pdf_busy(False)
                self.refresh()
                return
            if not future.done():
                return
            self._pdf_job = None
            timer = getattr(self, "_pdf_timer", None)
            if timer is not None and callable(getattr(timer, "stop", None)):
                timer.stop()
            try:
                from ..logic.shell_logic import _render_draft_pdf

                sections, case_id, target = future.result()
                out = _render_draft_pdf(sections, case_id, target)
                self._set_status(
                    self._format_draft_pdf_status_vi(
                        out,
                        bundle=getattr(self.session, "demo_bundle", None),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                self._set_status(self._export_blocked_text(exc))
            finally:
                self._loading = False
                self._set_pdf_busy(False)
                self.refresh()
        finally:
            self._record_main_thread_tick((time.perf_counter() - t0) * 1000.0)

    def _on_export_pdf(self) -> Optional[Path]:
        if (
            getattr(self, "_loading", False)
            or getattr(self, "_closing", False)
            or getattr(self, "_load_stage_fn", None) is not None
            or self._adapter_open_busy()
        ):
            return None
        if (
            self.session.layers.mode != "clinician"
            or getattr(self.session.gate, "is_intake_blocked", None) is not False
        ):
            self._set_status("BLOCKED: Cần chế độ bác sĩ và hồ sơ không bị khóa QC để xuất PDF.")
            return None
        is_draft_pdf = bool(self.session.demo_mode and self.session.is_real_case() and not self.session.is_clinic_case())
        busy_msg = "Đang xử lý xuất PDF nháp…" if is_draft_pdf else "Đang xử lý xuất báo cáo PDF…"
        if (
            is_draft_pdf
            and self._can_run_shell_async()
            and callable(getattr(self.session, "prepare_draft_report_payload", None))
            and getattr(self, "_pdf_job", None) is None
        ):
            self._last_max_main_thread_tick_ms = 0.0
            self._pdf_gen = int(getattr(self, "_pdf_gen", 0)) + 1
            gen = self._pdf_gen
            bundle_ref = getattr(self.session, "demo_bundle", None)
            pose_fn = getattr(self.session, "current_real_pose", None)
            pose_snap = pose_fn() if callable(pose_fn) else None
            fdi_snap = getattr(self.session, "real_fdi_confirmed", None)
            dest_dir = Path(self.pdf_output_dir)
            self._loading = True
            self._set_pdf_busy(True, busy_msg)
            self.refresh()
            live_pose = pose_fn() if callable(pose_fn) else None
            live_fdi = getattr(self.session, "real_fdi_confirmed", None)
            if (
                getattr(self, "_closing", False)
                or gen != int(getattr(self, "_pdf_gen", 0))
                or self._adapter_open_busy()
                or getattr(self.session, "demo_bundle", None) is not bundle_ref
                or not self.session.demo_mode
                or self.session.layers.mode != "clinician"
                or getattr(self.session.gate, "is_intake_blocked", None) is not False
                or live_pose != pose_snap
                or live_fdi != fdi_snap
            ):
                self._loading = False
                self._set_pdf_busy(False)
                self.refresh()
                return None
            try:
                future = self._ensure_shell_executor().submit(self.session.prepare_draft_report_payload, dest_dir)
            except Exception as exc:  # noqa: BLE001
                self._pdf_job = None
                self._loading = False
                self._set_pdf_busy(False)
                self._set_status(self._export_blocked_text(exc))
                self.refresh()
                return None
            self._pdf_job = (future, gen, bundle_ref, pose_snap, fdi_snap)
            timer = getattr(self, "_pdf_timer", None)
            if timer is None:
                timer = qt.QTimer(self.root_widget) if self.root_widget is not None else qt.QTimer()
                timer.setInterval(60)
                timer.timeout.connect(self._poll_export_pdf)
                self._pdf_timer = timer
            timer.start()
            return None
        self._loading = True
        try:
            self._set_pdf_busy(True, busy_msg)
            if getattr(self, "_closing", False):
                return None
            if is_draft_pdf:
                out = self.session.export_draft_report(self.pdf_output_dir)
                self._set_status(
                    self._format_draft_pdf_status_vi(
                        out,
                        bundle=getattr(self.session, "demo_bundle", None),
                    )
                )
                return out
            actor = self._actor_id()
            seq_provider = getattr(self, "drilling_sequence_provider", None)
            if self.session.is_real_case() and callable(seq_provider):
                from ..logic.real_plan import export_real_report

                out = export_real_report(
                    self.session,
                    self.pdf_output_dir,
                    actor,
                    drilling_sequence=seq_provider(),
                )
            else:
                out = self.session.export_demo_report(self.pdf_output_dir, actor)
            self._set_status(f"Đã xuất PDF: {Path(out).name}")
            return out
        except Exception as exc:  # noqa: BLE001
            self._set_status(self._export_blocked_text(exc))
            return None
        finally:
            self._loading = False
            self._set_pdf_busy(False)

    @staticmethod
    def _format_draft_pdf_status_vi(out_path: Any, bundle: Any = None) -> str:
        """Clinician-facing draft PDF status banner without leaking raw bundle slugs."""
        name_low = Path(out_path).name.lower() if out_path is not None else ""
        case_key = str(getattr(bundle, "case_key", "") or "").lower()
        pathway = str(getattr(bundle, "pathway", "") or "").lower()
        if case_key == "real_lower" or "real_lower" in name_low or pathway == "mandible":
            return "Đã xuất PDF Nháp (Ca mẫu hàm dưới · chưa duyệt)"
        if case_key == "real_upper" or "real_upper" in name_low or pathway == "maxilla":
            return "Đã xuất PDF Nháp (Ca mẫu hàm trên · chưa duyệt)"
        return "Đã xuất PDF Nháp (Trải nghiệm · chưa duyệt)"

    def _on_export_xnav(self) -> None:
        if (
            self.session.layers.mode != "clinician"
            or getattr(self.session.gate, "is_intake_blocked", None) is not False
        ):
            return
        try:
            dest = Path.home() / "ImplantVN_demo_reports"
            out = self.session.export_xnav_research(dest, self._actor_id())
            folder = next(iter(out.values())).parent
            self._set_status(f"Đã xuất XNav NGHIÊN CỨU (RESEARCH ONLY, không dùng dẫn đường): {folder.name}")
        except Exception as exc:  # noqa: BLE001
            self._set_status(self._export_blocked_text(exc))

    def _on_step_toggled(self, step_idx: int, checked: bool) -> None:
        """Chọn bước theo ``toggled``; không gọi đôi, không đệ quy, bấm lại nút đang chọn vẫn giữ chọn."""
        if self._syncing_step_buttons:
            return
        if not checked:
            # Bấm lại nút đang chọn làm nó tắt -> bật lại (không đổi bước).
            if step_idx == self.session.current_step:
                self._set_step_button_checked(step_idx, True)
                if self.chairside is not None:
                    self.chairside.technical_step(step_idx)
            return
        if step_idx == self.session.current_step:
            return
        self._on_select_step(step_idx)

    def _set_step_button_checked(self, step_idx: int, checked: bool) -> None:
        btn = self._step_buttons.get(step_idx)
        if btn is None:
            return
        self._syncing_step_buttons = True
        try:
            btn.setChecked(checked)
        finally:
            self._syncing_step_buttons = False

    def _on_select_step(self, step_idx: int, *, chairside: bool = False) -> None:
        if self.session.layers.mode != "clinician" or self._loading or self._closing:
            return
        if not self._step_open_or_explain(step_idx):
            return
        try:
            self.session.select_step(step_idx)
            self._auto_adjust_bone_opacity_for_step(step_idx)
            if not chairside and self.chairside is not None:
                self.chairside.technical_step(step_idx)
            if step_idx == 8:
                try:
                    self.session.bind_demo_decision_panel(self.decision_panel, self._actor_id())
                except Exception as bind_exc:  # noqa: BLE001
                    self._set_status(f"BLOCKED: không nối bảng quyết định: {bind_exc}")
                    self.refresh()
                    return
            if step_idx == 8 and not self._actor_id():
                self._set_status(ACTOR_REQUIRED_MESSAGE_VI)
            else:
                note = self.session.missing_note(step_idx) if self.session.demo_mode else None
                self._set_status(
                    f"Đang mở Bước {step_idx}."
                    + (" (xem tự do, còn thiếu dữ liệu; xem chi tiết bên dưới)" if note else "")
                )
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()
        if step_idx == 3:
            self._sync_step3_ios_and_camera(3)
        else:
            self._restore_unregistered_ios_from_step3()
        if step_idx == 7 and callable(getattr(self.session, "current_real_pose", None)):
            self._focus_3d_camera_on_pose(self.session.current_real_pose())

    def _on_begin_review(self, step_idx: int) -> None:
        if not self._review_allowed():
            return
        actor = self._require_actor()
        if actor is None or not self._step_open_or_explain(step_idx, strict=True):
            return
        try:
            for aid in self.session.gate.step_artifacts(step_idx):
                self.session.gate.begin_review(aid, actor=actor)
            self._set_status(f"Bước {step_idx}: đang rà soát bởi {actor}.")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_mark_edited(self, step_idx: int) -> None:
        if not self._review_allowed():
            return
        actor = self._require_actor()
        if actor is None or not self._step_open_or_explain(step_idx, strict=True):
            return
        try:
            hit_all: List[str] = []
            for aid in self.session.gate.step_artifacts(step_idx):
                hit_all.extend(self.session.gate.mark_clinician_edited(aid, actor=actor))
            msg = f"Đã ghi nhận chỉnh sửa thủ công tại Bước {step_idx}."
            if hit_all:
                msg += f" Các mục downstream chuyển superseded: {', '.join(hit_all)}"
            self._set_status(msg)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_approve_step(self, step_idx: int) -> None:
        if not self._review_allowed():
            return
        actor = self._require_actor()
        if actor is None:
            return
        if self.canal_panel is not None and step_idx >= 3:
            try:
                self.canal_panel.flush_pending()
            except Exception as exc:  # noqa: BLE001
                self._set_status(f"BLOCKED: {exc}")
                return
        if not self._step_open_or_explain(step_idx, strict=True):
            return
        blocked = self.session.approval_blocker(step_idx)
        if not blocked and step_idx == 3 and self.canal_panel is not None:
            blocked = self.canal_panel.approval_blocker()
        if blocked:
            self._set_status("BLOCKED: " + blocked)
            return
        try:
            pre = self.session.step_precondition_message(step_idx)
            if pre is not None:
                self._set_status(pre)
                return
            self.session.gate.approve_step(step_idx, actor=actor)
            self._set_status(f"Bước {step_idx} đã được bác sĩ '{actor}' duyệt.")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_reject_step(self, step_idx: int) -> None:
        if not self._review_allowed():
            return
        actor = self._require_actor()
        if actor is None or not self._step_open_or_explain(step_idx, strict=True):
            return
        try:
            for aid in self.session.gate.step_artifacts(step_idx):
                self.session.gate.reject_step(aid, actor=actor)
            self._set_status(f"Bước {step_idx} bị từ chối bởi '{actor}'.")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_mode_changed(self, _index: int) -> None:
        if self._mode_combo is None:
            return
        mode = self._mode_combo.currentData
        try:
            self.session.switch_mode(mode)
            if mode == "patient_consultation":
                self._set_status("Chế độ Tư vấn Bệnh nhân (chỉ đọc, chỉ hiển thị dữ liệu đã duyệt).")
            else:
                self._set_status("Chế độ Bác sĩ (đầy đủ kiểm soát & chỉnh sửa).")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
            # Revert combo back to clinician fail-closed
            self._mode_combo.blockSignals(True)
            self._mode_combo.setCurrentIndex(0)
            self._mode_combo.blockSignals(False)
        self.refresh()

    def _on_aug_phase_changed(self, _index: int) -> None:
        if self._aug_phase_combo is None:
            return
        phase = self._aug_phase_combo.currentData
        disclaimer = self.session.layers.set_augmentation_phase(phase)
        self._set_status(disclaimer)
        self.refresh()

    def _on_layer_toggled(self, layer_id: str, checked: bool) -> None:
        try:
            self.session.layers.set_layer_visibility(layer_id, checked)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_layer_opacity(self, layer_id: str, value: int) -> None:
        try:
            opacity = float(value) / 100.0
            self.session.layers.set_layer_opacity(layer_id, opacity)
            if layer_id == "bone":
                self._bone_opacity_user_adjusted = True
                self._apply_bone_opacity_3d(opacity)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")

    def scene_closing(self) -> None:
        self._closing = True
        self._cancel_shell_async_jobs()
        self._bone_opacity_user_adjusted = False
        self._case_picker_expanded = False
        self._restore_unregistered_ios_from_step3()
        self._ai_studio_bundle_ref = None
        if self.ai_studio_panel is not None and hasattr(self.ai_studio_panel, "reset_case_state"):
            self.ai_studio_panel.reset_case_state()
        self._drop_pano()
        self._drop_tooth_seg()
        self._drop_mesh_io()
        self._refresh_timer.stop()
        self.chairside.cancel()
        if self.guide_window_panel is not None and hasattr(self.guide_window_panel, "dispose"):
            self.guide_window_panel.dispose()
        self.guide_export_panel.clear_scene()
        self.reslice_measure_panel.dispose()
        self.implant_edit_panel.dispose()
        self.prosthetic_panel.dispose()
        self.canal_panel.dispose()
        self.reg_panel.clear_scene()
        self.decision_panel.clear()
        self.session_panel.unbind()
        self.session.close_case()

    def scene_closed(self) -> None:
        self._closing = False
        self._mode_combo.setCurrentIndex(0)
        self.refresh()

    def dispose_panels(self) -> None:
        """Gỡ node MRML/observer của các panel bước (gọi từ cleanup của module)."""
        self._closing = True
        self._sync_editor_pending_busy(False)
        try:
            from ..logic.reg_step import clear_teeth_target_cache

            clear_teeth_target_cache()
        except Exception as exc:  # noqa: BLE001 - cache clear must never break teardown
            _LOGGER.debug("ImplantVNShellView.dispose_panels: clear_teeth_target_cache skipped (%s)", type(exc).__name__)
        self._cancel_shell_async_jobs()
        executor = getattr(self, "_shell_executor", None)
        self._shell_executor = None
        if executor is not None:
            executor.shutdown(wait=False)
        adapter = getattr(self, "session_adapter", None)
        open_exec = getattr(adapter, "_open_executor", None) if adapter is not None else None
        if open_exec is not None:
            adapter._open_executor = None
            open_exec.shutdown(wait=False)
        self._drop_pano()
        self._drop_tooth_seg()
        self._drop_mesh_io()
        if self._refresh_timer is not None:
            self._refresh_timer.stop()
        if self.chairside is not None:
            if hasattr(self.chairside, "dispose"):
                self.chairside.dispose()
            else:
                self.chairside.cancel()
        if getattr(self, "guide_export_panel", None) is not None:
            self.guide_export_panel.on_busy_changed = None
        for name in ("case_qc_dashboard", "ai_studio_panel", "guide_window_panel", "guide_export_panel", "prosthetic_panel", "sinus_panel",
                     "reslice_measure_panel", "canal_panel", "implant_edit_panel"):
            panel = getattr(self, name, None)
            if panel is not None and hasattr(panel, "dispose"):
                try:
                    panel.dispose()
                except Exception as exc:  # noqa: BLE001 - dọn dẹp không được làm hỏng việc đóng module
                    _LOGGER.warning(
                        "ImplantVNShellView.cleanup: %s.dispose failed (%s)",
                        name,
                        type(exc).__name__,
                    )

    def refresh(self) -> None:
        """Synchronize UI buttons, read-only guards, layers, and audit log with state."""
        if not _HAS_QT or self._refreshing or self._closing:
            return
        self._refreshing = True
        try:
            self._refresh_impl()
        finally:
            self._refreshing = False

    def _set_text_if_changed(self, key: int, widget: Any, text: str) -> None:
        if self._text_cache.get(key) != text:
            self._text_cache[key] = text
            widget.setPlainText(text)

    def _refresh_impl(self) -> None:
        session = getattr(self, "session", None)
        if session is not None:
            try:
                setattr(session, "_shell_refreshing", True)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("ImplantVNShellView: set _shell_refreshing=True skipped (%s)", type(exc).__name__)
        try:
            self._refresh_impl_body()
        finally:
            if session is not None:
                try:
                    setattr(session, "_shell_refreshing", False)
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.debug("ImplantVNShellView: set _shell_refreshing=False skipped (%s)", type(exc).__name__)

    def _refresh_impl_body(self) -> None:
        demo = self.session.demo_mode
        is_patient = self.session.layers.mode == "patient_consultation"
        busy = self.is_busy
        if self.chairside is not None:
            # The portable session format accepts only phantoms and anonymized samples.
            # Never relabel local clinic volumes to make them exportable.
            save = self.session_panel._buttons["save"]
            clinic = self.session.is_clinic_case()
            save.setVisible(not clinic)
            self._load_btn.setText("Nạp ca mẫu đã chọn" if clinic else "Nạp ca đã chọn")
            if hasattr(self._load_btn, "setEnabled"):
                self._load_btn.setEnabled(not is_patient and not busy)
            for widget in (self._case_picker, self._workflow_combo, self._step_stack,
                           self.session_panel.widget, *self._quick_buttons.values()):
                widget.setEnabled(not is_patient and not busy)
        for ctrl in self._edit_controls:
            ctrl.setEnabled(not is_patient)
        for ctrl in self._review_controls:
            ctrl.setEnabled(not is_patient and not demo)  # chế độ Trải nghiệm: không duyệt gì
        for box in self._review_boxes:
            box.setVisible(not demo)
        if (self.session.is_real_case() and self.decision_panel.context is not None
                and self.session._decision_inputs != self.session.decision_inputs()):
            self.decision_panel.clear()
            self.session.clear_decision()
        self.decision_panel.set_read_only(is_patient or demo)

        if self._workflow_combo is not None:
            want = self._workflow_combo.findData(self.session.workflow_mode)
            if want >= 0 and self._workflow_combo.currentIndex != want:
                self._workflow_combo.blockSignals(True)
                self._workflow_combo.setCurrentIndex(want)
                self._workflow_combo.blockSignals(False)
        if self._badge_label is not None:
            if demo:
                self._badge_label.setText(DEMO_MODE_BADGE_VI + " · KHÔNG DÙNG LÂM SÀNG")
                self._badge_label.setStyleSheet("background-color:#92400e;color:#fff;font-weight:bold;font-size:11px;padding:2px 6px;")
            else:
                self._badge_label.setText("KIỂM ĐỊNH CHẶT · chỉ là gợi ý, bác sĩ quyết định · KHÔNG DÙNG LÂM SÀNG")
                self._badge_label.setStyleSheet("background-color:#1e3a5f;color:#fff;font-weight:bold;font-size:11px;padding:2px 6px;")
            bundle = self.session.demo_bundle
            self._badge_label.setToolTip(CLINICAL_DISCLAIMER_VI + (" | " + bundle.disclaimer_vi if bundle is not None else ""))

        for status in self.session.gate.all_step_statuses():
            btn = self._step_buttons.get(status.index)
            if btn is None:
                continue
            if demo:
                icon = "✓" if status.state == "approved" else "•"
                btn.setText(_mn(f"{icon} {status.index}. {status.title_vi}"))
                btn.setToolTip(f"[{status.state_label_vi}] {status.provenance_badge}")
            else:
                btn_text, btn_tip = _format_audit_step_button_text(
                    status,
                    bool(self.session.step_available(status.index)),
                )
                btn.setText(btn_text)
                btn.setToolTip(btn_tip)
            btn.setEnabled(not is_patient)  # bước khóa vẫn bấm được để hiện lý do; select_step vẫn từ chối
            self._set_step_button_checked(status.index, status.index == self.session.current_step)
            gate_note_lbl = getattr(self, "_step_gate_notes", {}).get(status.index)
            if gate_note_lbl is not None and callable(getattr(gate_note_lbl, "setText", None)):
                step_spec = STEPS[status.index - 1]
                sub_txt = _chairside_step_subtitle(
                    step_spec,
                    bundle=getattr(self.session, "demo_bundle", None),
                    fdi=getattr(self.session, "real_fdi_confirmed", None),
                )
                cur_sub = getattr(gate_note_lbl, "text", "")
                if callable(cur_sub):
                    cur_sub = cur_sub()
                if cur_sub != sub_txt:
                    gate_note_lbl.setText(sub_txt)
            lab = self._missing_labels.get(status.index)
            if lab is not None:
                note = self.session.missing_note(status.index) if demo else None
                lab.setVisible(bool(note))
                if note:
                    formatted = _format_clinician_missing_note(status.index, note)
                    lab.setText(formatted)
                    lab.setAlignment(qt.Qt.AlignTop | qt.Qt.AlignLeft)
                    lab.setToolTip(formatted)

        if self._next_step_label is not None:
            self._next_step_label.setText(self.session.next_step_hint())
        if self._real_fdi_box is not None:
            bundle = self.session.demo_bundle
            if getattr(self, "_fdi_bundle", None) is not bundle:
                self._fdi_bundle = bundle
                confirmed = self.session.real_fdi_confirmed
                if not confirmed and self.session.is_clinic_case():
                    confirmed = bundle.meta.get("requested_fdi")
                self._real_fdi_combo.setCurrentIndex(max(0, self._real_fdi_combo.findData(confirmed)) if confirmed else 0)
            real = bool(getattr(bundle, "fdi_suggestion", None)) and self.session.is_real_case()
            self._real_fdi_box.setVisible(real)
            if real:
                conf = self.session.real_fdi_confirmed
                self._real_fdi_label.setText(
                    "GỢI Ý AI: " + str(bundle.fdi_suggestion.get("evidence_vi", ""))
                    + (f" | Đã xác nhận: FDI {conf} bởi {self.session.real_fdi_confirmed_by}" if conf else " | Chưa xác nhận")
                )

        for idx, widget in self._demo_texts.items():
            if idx != self.session.current_step and idx in self._text_cache:
                continue  # chỉ dựng lại bảng của bước đang xem (giảm giật)
            lines = self.session.demo_step_lines(idx)
            self._set_text_if_changed(idx, widget, "\n".join(lines) if lines else DEMO_DISCLAIMER_VI)
        if self._demo_warning_label is not None:
            bundle = self.session.demo_bundle
            self._demo_warning_label.setText(bundle.disclaimer_vi if bundle is not None else DEMO_DISCLAIMER_VI)
        self.session.sync_demo_scene()
        if self.session.demo_bundle is not None:
            self.select_demo_case(self.session.demo_bundle.case_key)

        if self._step_stack is not None:
            self._step_stack.setCurrentIndex(max(0, self.session.current_step - 1))

        if self.implant_edit_panel is not None:
            self.implant_edit_panel.refresh()
            self._sync_editor_pending_busy(self._editor_is_pending())
        if self.guide_export_panel is not None:
            self.guide_export_panel.refresh()
        if self.guide_window_panel is not None and hasattr(self.guide_window_panel, "refresh"):
            self.guide_window_panel.refresh()
        if self.prosthetic_panel is not None:
            self.prosthetic_panel.refresh()
        if self.pdf_export_button is not None:
            self.pdf_export_button.setText(
                "Xuất PDF Nháp (Trải nghiệm)"
                if demo and self.session.is_real_case() and not self.session.is_clinic_case()
                else "Xuất báo cáo PDF (qua cổng duyệt)"
            )
        self._register_real_inputs()
        if getattr(self, "real_seed_panel", None) is not None:
            self.real_seed_panel.refresh()
        if self.canal_panel is not None:
            self.canal_panel.refresh()
        if self.sinus_panel is not None:
            self.sinus_panel.refresh()
        self._refresh_pano()
        self._refresh_tooth_seg()
        self._refresh_mesh_io()
        if self.ios_close_panel is not None:
            self.ios_close_panel.refresh()
        if self.reslice_measure_panel is not None:  # sau panel sửa implant (theo A10-02)
            self.reslice_measure_panel.refresh()

        if self._margin_status_label is not None:
            margin = self.session.layers.safety_margin_mm
            if margin is None:
                self._margin_status_label.setText(
                    "Vùng an toàn: Chưa cấu hình — ẩn cho tới khi bác sĩ duyệt bộ ngưỡng lâm sàng."
                )
            else:
                self._margin_status_label.setText(
                    f"Vùng an toàn: {margin:.2f} mm ({self.session.layers.safety_margin_status})"
                )

        effective = self.session.effective_layers()
        for lid, state in effective.items():
            cb = self._layer_checkboxes.get(lid)
            slider = self._layer_sliders.get(lid)
            if cb is not None:
                cb.blockSignals(True)
                cb.setChecked(state.visible)
                cb.setEnabled(not is_patient or state.approved)
                cb.blockSignals(False)
            if slider is not None:
                slider.setEnabled(not is_patient)

        self._refresh_audit_text()
        self._refresh_case_qc_dashboard()
        if self.ai_studio_panel is not None and not getattr(self.ai_studio_panel, "is_disposed", True):
            cur_bundle = self.session.demo_bundle
            if cur_bundle is not self._ai_studio_bundle_ref:
                self._ai_studio_bundle_ref = cur_bundle
                if hasattr(self.ai_studio_panel, "reset_case_state"):
                    self.ai_studio_panel.reset_case_state()
            self.ai_studio_panel.set_mode(
                preview_only=self._ai_studio_preview_locked(),
                patient_consultation=is_patient,
            )
        if self.chairside is not None:
            self.chairside.refresh()
        # Auto-collapse case picker in Full 9-step mode once a case is loaded (1-click expandable).
        has_case = self.session.demo_bundle is not None
        in_advanced = self.chairside is None or bool(self.chairside.advanced.checked)
        if self._case_picker_toggle_btn is not None:
            self._case_picker_toggle_btn.setVisible(has_case and in_advanced)
            self._case_picker_toggle_btn.setText(
                "Thu gọn chọn ca ▲" if self._case_picker_expanded else "Chọn / Đổi ca… ▼"
            )
        show_picker = (not in_advanced) or (not has_case) or self._case_picker_expanded
        if self._case_picker is not None:
            self._case_picker.setVisible(show_picker)
        if self._quick_row_widget is not None:
            self._quick_row_widget.setVisible((not has_case) or self._case_picker_expanded)
        self._auto_adjust_bone_opacity_for_step(self.session.current_step)
        for listener in list(self._refresh_listeners):
            try:
                listener()
            except Exception as exc:  # noqa: BLE001 - outer chrome must never break core shell refresh
                _LOGGER.warning(
                    "ImplantVNShellView._refresh_impl: refresh listener failed (%s)",
                    type(exc).__name__,
                )
