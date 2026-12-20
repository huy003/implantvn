"""Read-only preview. Call clear on a case/pose change and dispose before teardown."""
from __future__ import annotations

from collections.abc import Sequence as _AbcSequence
import errno
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ivn.catalog import ALLOWED_GUIDANCE_TYPES, _validate_commercial_dicts
from ivn.drill_protocol import build_drill_stop_mesh, build_drilling_sequence
from ivn.drill_sequence_qc import DrillSequenceQCError
from ivn.guide import GuideError
from ivn.kit_compatibility_matrix import (
    CompatibilityCombo,
    DEFAULT_MAX_INTERINCISAL_OPENING_MM,
    KitCompatibilityError,
    KitCompatibilityMatrix,
    build_kit_compatibility_matrix,
)
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier
from ivn.report_data import (
    build_drill_protocol_table,
    is_simulated_kit,
    is_untrusted_kit_source,
)
from ivn.surgical_card_export import (
    CATALOG_PROVENANCE_SYNTHETIC,
    CATALOG_PROVENANCE_VERIFIED,
    DEMO_WATERMARK_TEXT,
    DrillStepRow,
    LOWER_FDI_ORDER,
    QcSummaryItem,
    SurgicalCardError,
    SurgicalCardExportResult,
    SurgicalCardInput,
    SurgicalImplantRow,
    UPPER_FDI_ORDER,
    VALID_FDI_TEETH,
    export_surgical_card,
    render_fdi_arch_svg,
    render_surgical_card_html,
)
from ..logic.drill_sequence_qc_step import (
    DrillSequenceQCStepError,
    _UNKNOWN_QC_STATUS,
    evaluate_drilling_sequence_with_preset,
    format_drill_sequence_qc_status,
)
from ..logic.mrml_bridge import model_node_from_mesh_lps

_UNKNOWN_QC_PREFIX = _UNKNOWN_QC_STATUS.split(" (", 1)[0]

COMPAT_SECTION_TITLE = "Tương thích Implant – Ống dẫn – Bộ khoan"
COMPAT_SECTION_TOOLTIP = "Kiểm tra tương thích Implant – Ống dẫn – Bộ khoan"
COMPAT_BUTTON_TEXT = "Kiểm tra tương thích Implant – Ống dẫn – Bộ khoan"
LOAD_CATALOG_BUTTON_TEXT = "Nạp danh mục hãng (JSON)..."
CARD_SECTION_TITLE = "Xem trước và Xuất Phiếu khoan phẫu thuật (FDI)"
CARD_PREVIEW_BUTTON_TEXT = "Xem trước Phiếu khoan (FDI)"
CARD_EXPORT_BUTTON_TEXT = "Xem trước và Xuất Phiếu khoan phẫu thuật (FDI)"

COMPAT_TABLE_HEADERS: Tuple[str, ...] = (
    "TT",
    "Implant",
    "Ống dẫn",
    "Bộ khoan",
    "Offset/Dài (mm)",
    "Khe hở r (mm)",
    "Lý do / Cảnh báo",
)

DRILL_PROTOCOL_COMPACT_HEADERS: Dict[str, Tuple[str, str]] = {
    "Bước": ("#", "Bước khoan trong trình tự"),
    "Mã mũi": ("Mã", "Mã mũi khoan theo danh mục"),
    "Loại": ("Loại", "Loại / vai trò mũi khoan"),
    "Ø (mm)": ("Ø (mm)", "Đường kính mũi khoan (mm)"),
    "Dài làm việc (mm)": ("Dài", "Chiều dài làm việc của mũi khoan (mm)"),
    "Sâu danh định (mm)": ("Sâu", "Độ sâu khoan danh định qua ống dẫn (mm)"),
    "Sâu tới chóp mũi (mm)": ("Chóp", "Độ sâu tới chóp mũi khoan (mm)"),
    "Cao cữ (mm)": ("Cữ", "Chiều cao cữ dừng (mm)"),
    "RPM": ("RPM", "Tốc độ vòng quay khuyến nghị (vòng/phút)"),
}

DRILL_ROLE_LABELS_VI: Dict[str, str] = {
    "initial": "Mồi",
    "lance": "Mũi giáo",
    "pilot": "Dẫn",
    "twist": "Xoắn",
    "cortical": "Vỏ xương",
    "countersink": "Loe cổ",
    "shaping": "Tạo hình",
    "tap": "Taro",
    "final": "Cuối",
}


def format_drill_role_vi(role: Any) -> Tuple[str, Optional[str]]:
    """Map a catalog drill role code to a Vietnamese label and raw tooltip."""
    raw = str(role if role is not None else "")
    mapped = DRILL_ROLE_LABELS_VI.get(raw.strip().lower())
    if mapped is None:
        return raw, None
    return mapped, raw


def _find_drill_role_column(headers: Sequence[Any]) -> Optional[int]:
    """Locate the 'Loại' role column index strictly by header text."""
    for idx, header in enumerate(headers):
        if str(header if header is not None else "").strip() == "Loại":
            return idx
    return None

_DRILL_TABLE_MIN_HEIGHT_PX = 175
_COMPAT_TABLE_MIN_HEIGHT_PX = 150
_DRILL_TABLE_ROW_HEIGHT_PX = 26
_DRILL_TABLE_MIN_SECTION_PX = 38

_DRILL_DISPLAY_TOKEN_VI: Tuple[Tuple[str, str], ...] = (
    ("EMPTY_SEQUENCE", "chưa có bước khoan nào"),
    ("NON_MONOTONIC_DIAMETER", "đường kính mũi khoan không tăng dần"),
    ("DIAMETER_STEP_JUMP_EXCEEDED", "bước nhảy đường kính vượt ngưỡng"),
    ("FINAL_DIAMETER_OUT_OF_RANGE", "đường kính mũi cuối ngoài phạm vi"),
    ("TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET", "độ sâu khoan vượt giới hạn chiều dài implant"),
    ("SLEEVE_INTERFERENCE", "mũi khoan va chạm ống dẫn"),
    ("SLEEVE_EXCESSIVE_PLAY", "độ rơ giữa mũi khoan và ống dẫn quá lớn"),
    ("IRRIGATION_MISSING_OR_BLOCKED", "thiếu hoặc bị cản trở tưới nguội"),
    ("RPM_EXCEEDED", "tốc độ quay vượt ngưỡng"),
    ("DUPLICATE_STEP_INDEX", "trùng chỉ số bước khoan"),
    ("ivn_estimated_no_bsr_formula", "ước lượng nội bộ ImplantVN"),
    ("bsr_observed", "tham khảo BSR"),
    ("draft_ai", "bản nháp chưa duyệt"),
    ("V2-03 synthetic", "dữ liệu tổng hợp mô phỏng"),
    ("Kit sim-K", "Bộ khoan mô phỏng"),
    ("Kit sim-kit", "Bộ khoan mô phỏng"),
    ("Implant sim-I", "Implant mô phỏng"),
    ("Ống sim-S", "Ống dẫn mô phỏng"),
    ("Kit bộ khoan mô phỏng", "Bộ khoan mô phỏng"),
    ("Implant implant mô phỏng", "Implant mô phỏng"),
    ("Ống ống dẫn mô phỏng", "Ống dẫn mô phỏng"),
    ("Ông ống dẫn mô phỏng", "Ống dẫn mô phỏng"),
    ("sim-K", "bộ khoan mô phỏng"),
    ("sim-I", "implant mô phỏng"),
    ("sim-S", "ống dẫn mô phỏng"),
    ("sim-kit", "bộ khoan mô phỏng"),
    ("ΔØ_max", "ΔØ lớn nhất"),
    ("Ø_cuối", "Ø cuối"),
)


def _localize_drill_display_vi(text: str) -> str:
    """Replace raw simulation/provenance tokens with clinician-friendly Vietnamese labels."""
    out = str(text or "")
    for raw_tok, vi_tok in _DRILL_DISPLAY_TOKEN_VI:
        if raw_tok in out:
            out = out.replace(raw_tok, vi_tok)
    return out


def _format_compact_drill_status(
    title_vi: str,
    source_vi: str,
    qc_line_vi: str,
    qc: Any,
    diag: Any,
    preset: Any,
) -> Tuple[str, str]:
    """Return <=4-line scannable clinician status plus full provenance tooltip."""
    full_tooltip = f"{title_vi}\nNguồn: {source_vi}\n{qc_line_vi}"
    kit_summary = "Bộ khoan mô phỏng" if "mô phỏng" in source_vi.lower() else source_vi
    header_line = f"ESTIMATED · {kit_summary} · cần BS xác nhận"
    overall = diag.get("overall_status") if isinstance(diag, dict) else None
    qc_text = str(qc_line_vi or "")
    if qc_text.startswith("QC trình tự khoan: PASS"):
        canonical_status = "PASS"
    elif qc_text.startswith("QC trình tự khoan: FAIL"):
        canonical_status = "FAIL"
    else:
        canonical_status = "UNKNOWN"
    if (
        not qc_text.startswith(_UNKNOWN_QC_PREFIX)
        and canonical_status in ("PASS", "FAIL")
        and canonical_status == overall
        and qc is not None
        and preset is not None
    ):
        raw_rpm = getattr(preset, "nominal_rpm", None)
        if type(raw_rpm) is float and math.isfinite(raw_rpm):
            rpm_line = f"Giả định RPM {raw_rpm:.0f} & tưới nguội (chưa đo)"
        else:
            rpm_line = "Giả định RPM & tưới nguội (chưa đo)"
        if overall == "PASS":
            jump_val = getattr(qc, "max_diameter_step_jump_mm_measured", None)
            final_val = getattr(qc, "final_diameter_mm", None)
            jump_txt = f"{jump_val:.2f}" if type(jump_val) is float and math.isfinite(jump_val) else "—"
            final_txt = f"{final_val:.2f}" if type(final_val) is float and math.isfinite(final_val) else "—"
            qc_summary = f"QC trình tự khoan: PASS · ΔØ {jump_txt} · Ø {final_txt} mm"
        else:
            blocking = diag.get("blocking_reasons") if isinstance(diag, dict) else None
            codes_txt = ", ".join(str(c) for c in blocking) if isinstance(blocking, (list, tuple)) and blocking else "BLOCKED"
            qc_summary = f"QC trình tự khoan: FAIL ({codes_txt})"
        compact_text = "\n".join(
            (
                header_line,
                qc_summary,
                rpm_line,
                "CHƯA kiểm dẫn hướng (di chuột xem chi tiết)",
            )
        )
        return compact_text, full_tooltip
    compact_text = "\n".join(
        (
            header_line,
            "QC trình tự khoan: UNKNOWN (di chuột xem chi tiết)",
        )
    )
    return compact_text, full_tooltip


def _compact_drill_header(header_text: str) -> Tuple[str, str]:
    """Map verbose table headers to compact sidebar labels plus full Vietnamese tooltips."""
    raw = str(header_text or "").strip()
    mapped = DRILL_PROTOCOL_COMPACT_HEADERS.get(raw)
    if mapped is not None:
        return mapped
    if raw.upper() == "RPM":
        return DRILL_PROTOCOL_COMPACT_HEADERS["RPM"]
    return (raw, raw)


def _configure_table_for_sidebar(
    table: Any,
    qt_mod: Any,
    *,
    min_height: int,
    stretch_last: bool = False,
) -> None:
    """Keep protocol tables readable (>=4 rows, unclipped headers) inside a 374px sidebar."""
    if hasattr(table, "setMinimumHeight") and callable(table.setMinimumHeight):
        table.setMinimumHeight(int(min_height))
    qt_ns = getattr(qt_mod, "Qt", None)
    if qt_ns is not None:
        scroll_as_needed = getattr(qt_ns, "ScrollBarAsNeeded", None)
        if scroll_as_needed is not None and hasattr(table, "setHorizontalScrollBarPolicy"):
            table.setHorizontalScrollBarPolicy(scroll_as_needed)
        elide_none = getattr(qt_ns, "ElideNone", None)
        if elide_none is not None and hasattr(table, "setTextElideMode"):
            table.setTextElideMode(elide_none)
    abs_view = getattr(qt_mod, "QAbstractItemView", None)
    scroll_px = getattr(abs_view, "ScrollPerPixel", None) if abs_view is not None else None
    if scroll_px is not None and hasattr(table, "setHorizontalScrollMode"):
        table.setHorizontalScrollMode(scroll_px)
    if hasattr(table, "setWordWrap") and callable(table.setWordWrap):
        table.setWordWrap(False)
    if hasattr(table, "verticalHeader") and callable(table.verticalHeader):
        vheader = table.verticalHeader()
        if vheader is not None:
            if hasattr(vheader, "hide") and callable(vheader.hide):
                vheader.hide()
            if hasattr(vheader, "setDefaultSectionSize") and callable(vheader.setDefaultSectionSize):
                vheader.setDefaultSectionSize(_DRILL_TABLE_ROW_HEIGHT_PX)
    if hasattr(table, "horizontalHeader") and callable(table.horizontalHeader):
        header = table.horizontalHeader()
        if header is not None:
            if hasattr(header, "setStretchLastSection") and callable(header.setStretchLastSection):
                header.setStretchLastSection(bool(stretch_last))
            if hasattr(header, "setMinimumSectionSize") and callable(header.setMinimumSectionSize):
                header.setMinimumSectionSize(_DRILL_TABLE_MIN_SECTION_PX)
            if hasattr(header, "setDefaultAlignment") and qt_ns is not None:
                align = getattr(qt_ns, "AlignCenter", None)
                if align is not None:
                    header.setDefaultAlignment(align)
            hdr_view = getattr(qt_mod, "QHeaderView", None)
            resize_contents = getattr(hdr_view, "ResizeToContents", None) if hdr_view is not None else None
            if resize_contents is not None and hasattr(header, "setSectionResizeMode"):
                header.setSectionResizeMode(resize_contents)


def _apply_compact_drill_headers(table: Any, qt_mod: Any, raw_headers: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Apply compact Vietnamese labels and full descriptive tooltips to *table* headers."""
    short_labels: List[str] = []
    tooltips: List[str] = []
    for raw in raw_headers:
        short, tip = _compact_drill_header(raw)
        short_labels.append(short)
        tooltips.append(tip)
    table.setColumnCount(len(short_labels))
    table.setHorizontalHeaderLabels(short_labels)
    if hasattr(table, "setHorizontalHeaderItem") and hasattr(qt_mod, "QTableWidgetItem"):
        for col, (short, tip) in enumerate(zip(short_labels, tooltips)):
            item = qt_mod.QTableWidgetItem(short)
            if hasattr(item, "setToolTip") and callable(item.setToolTip):
                item.setToolTip(tip)
            table.setHorizontalHeaderItem(col, item)
    return short_labels, tooltips

_MAX_CATALOG_BYTES = 10 * 1024 * 1024
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_IO_REPARSE_TAG_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
_IO_REPARSE_TAG_SYMLINK = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
_LINK_REPARSE_TAGS: Tuple[int, int] = (_IO_REPARSE_TAG_MOUNT_POINT, _IO_REPARSE_TAG_SYMLINK)

_COMPAT_ERROR_VI: Dict[str, str] = {
    "SYNTHETIC_CATALOG_BLOCKED": (
        "Từ chối danh mục SYNTHETIC / mẫu chưa xác minh IFU hãng "
        "(chỉ kiểm tra thử khi bật chế độ demo_only)."
    ),
    "PHI_DETECTED": "Danh mục bị chặn bởi bộ lọc 0-PHI / đường dẫn nội bộ.",
    "F06_DENSITY_CLAIM_DETECTED": "Danh mục bị chặn bởi bộ lọc F06 (mật độ xương / HU).",
    "INVALID_UNITS": "Đơn vị danh mục bắt buộc là 'mm'.",
    "EMPTY_BUNDLES": "Chưa có danh mục hãng nào được nạp (không tự bịa thông số).",
    "EMPTY_IMPLANTS": "Danh mục thiếu khai báo implant.",
    "EMPTY_SLEEVES": "Danh mục thiếu khai báo ống dẫn (sleeve).",
    "EMPTY_KITS": "Danh mục thiếu khai báo bộ mũi khoan (drill_kit).",
    "CATALOG_FILE_REJECTED": "Không đọc được tệp danh mục JSON hợp lệ.",
    "CATALOG_SYMLINK_REJECTED": "Từ chối tệp danh mục là symlink hoặc reparse point.",
    "CATALOG_FILE_TOO_LARGE": "Tệp danh mục vượt giới hạn kích thước an toàn (10 MB).",
    "CATALOG_JSON_INVALID": "Tệp danh mục JSON sai cú pháp, chứa NaN/Infinity hoặc trùng khóa.",
    "MISSING_CATALOG_BUNDLE": "Chưa nạp danh mục hãng (JSON) — hệ thống không tự bịa thông số.",
    "INVALID_BUNDLE": "Cấu trúc danh mục JSON không hợp lệ (bắt buộc là dict).",
    "CATALOG_NOT_READY_FOR_L6": (
        "Danh mục chưa đạt cổng provenance nghiêm ngặt READY_FOR_L6 "
        "(thiếu document_code/revision/pdf_sha256/drill_stop/handpiece hoặc còn lỗi kiểm định; "
        "chỉ xem thử khi bật demo_only)."
    ),
}


def _is_symlink_or_reparse(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    if file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
        return True
    reparse_tag = int(getattr(st, "st_reparse_tag", 0) or 0)
    return reparse_tag in _LINK_REPARSE_TAGS


def _is_os_root_symlink(path: Path) -> bool:
    if len(path.parts) != 2 or path.parts[0] != "/":
        return False
    if sys.platform == "darwin":
        return path.parts[1] in ("var", "tmp", "etc")
    if sys.platform.startswith("linux"):
        return path.parts[1] in ("bin", "sbin", "lib", "lib64")
    return False


def _has_symlink_or_reparse_in_chain(path: Path) -> bool:
    abs_path = Path(os.path.abspath(os.fspath(path)))
    for cur in [abs_path, *abs_path.parents]:
        if _is_os_root_symlink(cur):
            continue
        if _is_symlink_or_reparse(cur):
            return True
    return False


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"NON_FINITE_JSON_TOKEN:{token}")


def _reject_duplicate_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("DUPLICATE_JSON_KEY")
        out[key] = value
    return out


def load_vendor_catalog_json(path: Union[str, Path]) -> Dict[str, Any]:
    """Load one caller-supplied vendor catalog JSON bundle safely (zero echo, no-follow, bounded)."""
    if not isinstance(path, (str, os.PathLike)):
        raise KitCompatibilityError("CATALOG_FILE_REJECTED", _COMPAT_ERROR_VI["CATALOG_FILE_REJECTED"])
    raw_path = os.fspath(path)
    if type(raw_path) is not str or not raw_path.strip():
        raise KitCompatibilityError("CATALOG_FILE_REJECTED", _COMPAT_ERROR_VI["CATALOG_FILE_REJECTED"])
    fpath = Path(raw_path)
    if _is_symlink_or_reparse(fpath) or _has_symlink_or_reparse_in_chain(fpath):
        raise KitCompatibilityError("CATALOG_SYMLINK_REJECTED", _COMPAT_ERROR_VI["CATALOG_SYMLINK_REJECTED"])
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(os.fspath(fpath), open_flags)
    except OSError as exc:
        if exc.errno is not None and exc.errno == getattr(errno, "ELOOP", -1):
            raise KitCompatibilityError(
                "CATALOG_SYMLINK_REJECTED", _COMPAT_ERROR_VI["CATALOG_SYMLINK_REJECTED"]
            ) from None
        raise KitCompatibilityError("CATALOG_FILE_REJECTED", _COMPAT_ERROR_VI["CATALOG_FILE_REJECTED"]) from None
    try:
        with os.fdopen(fd, "rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise KitCompatibilityError("CATALOG_FILE_REJECTED", _COMPAT_ERROR_VI["CATALOG_FILE_REJECTED"])
            if st.st_size > _MAX_CATALOG_BYTES:
                raise KitCompatibilityError(
                    "CATALOG_FILE_TOO_LARGE", _COMPAT_ERROR_VI["CATALOG_FILE_TOO_LARGE"]
                )
            chunks: List[bytes] = []
            total = 0
            while True:
                chunk = fh.read(min(65536, _MAX_CATALOG_BYTES + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > _MAX_CATALOG_BYTES:
                    raise KitCompatibilityError(
                        "CATALOG_FILE_TOO_LARGE", _COMPAT_ERROR_VI["CATALOG_FILE_TOO_LARGE"]
                    )
            raw_bytes = b"".join(chunks)
        text = raw_bytes.decode("utf-8")
        data = json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except KitCompatibilityError:
        raise
    except (OSError, UnicodeDecodeError):
        raise KitCompatibilityError("CATALOG_FILE_REJECTED", _COMPAT_ERROR_VI["CATALOG_FILE_REJECTED"]) from None
    except (json.JSONDecodeError, ValueError):
        raise KitCompatibilityError("CATALOG_JSON_INVALID", _COMPAT_ERROR_VI["CATALOG_JSON_INVALID"]) from None
    if type(data) is not dict:
        raise KitCompatibilityError("CATALOG_JSON_INVALID", _COMPAT_ERROR_VI["CATALOG_JSON_INVALID"])
    return data


def _validate_ready_for_l6_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Enforce strict READY_FOR_L6 provenance on a caller-supplied vendor bundle (zero echo)."""
    if type(bundle) is not dict:
        raise KitCompatibilityError("INVALID_BUNDLE", _COMPAT_ERROR_VI["INVALID_BUNDLE"])
    if "drill_kit" in bundle and "drill_kits" in bundle:
        raise KitCompatibilityError(
            "CATALOG_NOT_READY_FOR_L6", _COMPAT_ERROR_VI["CATALOG_NOT_READY_FOR_L6"]
        )
    if "drill_kits" in bundle:
        raise KitCompatibilityError(
            "CATALOG_NOT_READY_FOR_L6", _COMPAT_ERROR_VI["CATALOG_NOT_READY_FOR_L6"]
        )
    try:
        report = _validate_commercial_dicts(bundle, None, strict_provenance=True)
    except (TypeError, ValueError):
        raise KitCompatibilityError(
            "CATALOG_NOT_READY_FOR_L6", _COMPAT_ERROR_VI["CATALOG_NOT_READY_FOR_L6"]
        ) from None
    if report.get("phi_detected"):
        raise KitCompatibilityError("PHI_DETECTED", _COMPAT_ERROR_VI["PHI_DETECTED"])
    error_codes = set((report.get("summary") or {}).get("error_codes") or ())
    if any("F06" in str(code) or "BONE_QUALITY" in str(code) or "DENSITY" in str(code) for code in error_codes):
        raise KitCompatibilityError(
            "F06_DENSITY_CLAIM_DETECTED", _COMPAT_ERROR_VI["F06_DENSITY_CLAIM_DETECTED"]
        )
    if report.get("is_placeholder"):
        raise KitCompatibilityError(
            "SYNTHETIC_CATALOG_BLOCKED", _COMPAT_ERROR_VI["SYNTHETIC_CATALOG_BLOCKED"]
        )
    prov_summary = report.get("provenance_summary")
    if (
        report.get("valid") is not True
        or report.get("status") != "READY_FOR_L6"
        or report.get("clinic_unlock_allowed") is not True
        or type(prov_summary) is not dict
        or type(prov_summary.get("revision")) is not str
        or not prov_summary["revision"].strip()
        or type(prov_summary.get("pdf_sha256")) is not str
        or len(prov_summary["pdf_sha256"]) != 64
    ):
        raise KitCompatibilityError(
            "CATALOG_NOT_READY_FOR_L6", _COMPAT_ERROR_VI["CATALOG_NOT_READY_FOR_L6"]
        )
    return report


def _geom_close(a: Any, b: Any, *, tol: float = 1e-9) -> bool:
    return (
        type(a) in (int, float)
        and type(b) in (int, float)
        and math.isfinite(float(a))
        and math.isfinite(float(b))
        and abs(float(a) - float(b)) <= tol
    )


def _try_import_ctk() -> Any:
    try:
        import ctk  # type: ignore[import-not-found]
    except ImportError:
        return None
    return ctk if hasattr(ctk, "ctkCollapsibleButton") else None


def _make_collapsible_section(qt: Any, title: str) -> Any:
    """Create a default-collapsed ``ctkCollapsibleButton`` (falling back to QGroupBox without ctk)."""
    ctk_mod = _try_import_ctk()
    if ctk_mod is not None:
        box = ctk_mod.ctkCollapsibleButton()
        box.text = title
        box.collapsed = True
    else:
        box = qt.QGroupBox(title)
    _apply_wrap_safe(box, qt, vertical="Preferred")
    return box


def classify_compatibility_combo(combo: CompatibilityCombo, *, demo_only: bool = False) -> str:
    """Map an exact-Fraction ``CompatibilityCombo`` to ``PASS`` / ``WARN`` / ``FAIL``."""
    if not combo.compatible or combo.reason_codes:
        return "FAIL"
    if (
        demo_only
        or combo.warning_codes
        or combo.posterior_access_warning
        or combo.cross_vendor_explicit
    ):
        return "WARN"
    return "PASS"


def _fmt_clearance_cell(combo: CompatibilityCombo) -> str:
    if combo.radial_clearance_exact is None:
        return "—"
    dec_txt = f"{combo.radial_clearance_mm:.3f}" if combo.radial_clearance_mm is not None else "—"
    base = f"{combo.radial_clearance_exact} ({dec_txt})"
    if combo.drill_to_key_radial_clearance_exact is not None:
        base += f" | key:{combo.drill_to_key_radial_clearance_exact}"
    return base


def _fmt_offset_reach_cell(combo: CompatibilityCombo) -> str:
    return (
        f"off {combo.sleeve_offset_mm:g} + H {combo.sleeve_height_mm:g} "
        f"+ lip {combo.sleeve_lip_height_mm:g} -> {combo.required_reach_with_tip_exact}"
    )


def _fmt_short_rationale(combo: CompatibilityCombo, *, demo_only: bool = False) -> str:
    status = classify_compatibility_combo(combo, demo_only=demo_only)
    if status == "FAIL":
        codes = ", ".join(combo.reason_codes)
        return f"[{codes}] {combo.reason_vi}" if codes else combo.reason_vi
    if combo.warning_codes:
        wcodes = ", ".join(combo.warning_codes)
        return f"[{wcodes}] " + " | ".join(combo.warnings_vi)
    opening_txt = combo.total_vertical_clearance_exact or "—"
    return f"Khớp exact-Fraction · Tổng dọc trục: {opening_txt} mm"


def format_compatibility_combo_rationale(combo: CompatibilityCombo, *, demo_only: bool = False) -> str:
    """Return a wrap-friendly Vietnamese rationale string for one compatibility combo."""
    status = classify_compatibility_combo(combo, demo_only=demo_only)
    collar = combo.stop_collar_height_mm
    collar_text = "—" if collar is None else str(collar).removesuffix(".0")
    lines: List[str] = [
        f"Trạng thái: {status} ({'Tương thích' if combo.compatible else 'BỊ CHẶN'})",
        f"Tổ hợp: {combo.implant_ref} | {combo.sleeve_ref} | {combo.kit_ref}",
        f"Hãng: {combo.implant_manufacturer} / {combo.sleeve_manufacturer} / {combo.kit_manufacturer}",
        f"Chế độ khe hở: {combo.clearance_mode}",
        (
            f"Khe hở hướng kính (exact): {combo.radial_clearance_exact or '—'} mm"
            + (
                f" ({combo.radial_clearance_mm:.4f} mm)"
                if combo.radial_clearance_mm is not None
                else ""
            )
        ),
    ]
    if combo.drill_to_key_radial_clearance_exact is not None:
        lines.append(
            f"Khe hở mũi–key (exact): {combo.drill_to_key_radial_clearance_exact} mm"
        )
    lines.extend([
        (
            f"Stack-up dọc: offset {combo.sleeve_offset_mm:g} + H {combo.sleeve_height_mm:g} "
            f"+ lip {combo.sleeve_lip_height_mm:g} + L {combo.implant_length_mm:g} + key (nếu có) "
            f"= {combo.required_drill_length_exact} mm"
        ),
        (
            f"Độ sâu gồm đầu mũi ở bước cuối: "
            f"{combo.required_reach_with_tip_exact} mm"
        ),
        (
            f"Mũi khớp bước cuối: {combo.matched_drill_length_exact or '—'} mm · "
            f"Cao cữ dừng: {collar_text} mm"
        ),
        (
            f"Tổng dọc trục (há miệng): {combo.total_vertical_clearance_exact or '—'} mm "
            f"({combo.mouth_opening_feasibility})"
        ),
    ])
    if combo.actual_vertical_clearance_exact is not None:
        lines.append(f"Thực tế với mũi dài nhất đã chọn: {combo.actual_vertical_clearance_exact} mm")
    if combo.max_apical_lateral_deviation_mm is not None:
        lines.append(f"Sai lệch ngang chóp ước tính tối đa: {combo.max_apical_lateral_deviation_mm:.4f} mm")
    if combo.reason_codes:
        lines.append(f"Lý do chặn ({', '.join(combo.reason_codes)}): {combo.reason_vi}")
    if combo.warning_codes:
        lines.append(f"Cảnh báo ({', '.join(combo.warning_codes)}): {' | '.join(combo.warnings_vi)}")
    if demo_only:
        lines.append("Lưu ý: Dữ liệu DEMO_ONLY_UNVERIFIED — không dùng lâm sàng.")
    lines.append("Cần bác sĩ xác nhận trước khi sử dụng (review_status=draft_ai).")
    return "\n".join(lines)


def _table_row_count(table: Any) -> int:
    """Read QTableWidget rowCount strictly as a PythonQt property."""
    return int(table.rowCount)


def _table_col_count(table: Any) -> int:
    """Read QTableWidget columnCount strictly as a PythonQt property."""
    return int(table.columnCount)


def _apply_wrap_safe(widget: Any, qt_mod: Any, *, vertical: str = "Preferred") -> None:
    if hasattr(qt_mod, "QSizePolicy") and hasattr(widget, "setSizePolicy"):
        vpol = getattr(qt_mod.QSizePolicy, vertical, qt_mod.QSizePolicy.Preferred)
        widget.setSizePolicy(qt_mod.QSizePolicy.Ignored, vpol)


def _format_card_preview_summary(
    card_input: SurgicalCardInput,
    html_text: str,
    svg_text: str,
    export_result: Optional[SurgicalCardExportResult] = None,
) -> str:
    """Format a PHI-safe plain-text Vietnamese preview of a rendered surgical card."""
    wm_label = (
        f"BẬT ({DEMO_WATERMARK_TEXT})"
        if card_input.requires_demo_watermark
        else "TẮT"
    )
    qc_counts = {"PASS": 0, "WARN": 0, "BLOCK": 0}
    for item in card_input.qc_items:
        qc_counts[item.status] += 1
    lines: List[str] = [
        "PHIẾU KHOAN PHẪU THUẬT (FDI) — XEM TRƯỚC",
        f"Mã hồ sơ ẩn danh: {card_input.case_code}",
        f"Trạng thái duyệt: {card_input.review_status} (không tự động phê duyệt)",
        f"CS-2 Watermark: {wm_label}",
        f"Nguồn gốc catalog: {card_input.catalog_provenance_status}",
        f"Bộ lọc PHI / F06: PASS · Số vị trí implant: {len(card_input.implants)}",
        f"QC tóm tắt: PASS={qc_counts['PASS']} · WARN={qc_counts['WARN']} · BLOCK={qc_counts['BLOCK']}",
    ]
    for imp in card_input.implants:
        lines.append(
            f"• FDI {imp.site_fdi}: {imp.implant_id} · {imp.manufacturer} / {imp.catalog_ref} · "
            f"Ø{imp.diameter_mm:g}×{imp.length_mm:g} mm · Tổng cữ {imp.total_drilling_depth_mm:g} mm · "
            f"{len(imp.drill_steps)} bước khoan"
        )
    lines.append(
        f"Kích thước HTML offline: {len(html_text.encode('utf-8'))} byte · "
        f"SVG cung răng FDI: {len(svg_text.encode('utf-8'))} byte"
    )
    if export_result is not None:
        lines.append("ĐÃ XUẤT NGUYÊN TỬ:")
        for fname in sorted(export_result.sha256):
            lines.append(f"  {fname} · sha256={export_result.sha256[fname][:16]}…")
    return "\n".join(lines)


def _format_compat_error_vi(exc: KitCompatibilityError) -> str:
    detail = _COMPAT_ERROR_VI.get(exc.code, "Dữ liệu danh mục không hợp lệ hoặc không đạt kiểm tra an toàn.")
    return f"FAIL · [{exc.code}] {detail}"


class DrillProtocolPanel:
    _selection_signal = "currentCellChanged(int,int,int,int)"

    def __init__(self, parent=None, *, qc_preset_path=None):
        import qt

        self.widget = qt.QWidget(parent) if parent is not None else qt.QWidget()
        if hasattr(self.widget, "setObjectName") and callable(self.widget.setObjectName):
            self.widget.setObjectName("DrillProtocolPanelWidget")
        layout = qt.QVBoxLayout(self.widget)
        self._connections: List[Tuple[Any, str, Any]] = []
        self._qt = qt
        self.status = qt.QLabel()
        self.status.setTextFormat(qt.Qt.PlainText)
        self.status.setWordWrap(True)
        _apply_wrap_safe(self.status, qt, vertical="Preferred")
        self.table = qt.QTableWidget()
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.table.setSortingEnabled(False)
        _configure_table_for_sidebar(self.table, qt, min_height=_DRILL_TABLE_MIN_HEIGHT_PX)
        _apply_wrap_safe(self.table, qt, vertical="Expanding")
        _default_raw_headers = (
            "Bước",
            "Mã mũi",
            "Loại",
            "Ø (mm)",
            "Dài làm việc (mm)",
            "Sâu danh định (mm)",
            "Sâu tới chóp mũi (mm)",
            "Cao cữ (mm)",
        )
        _apply_compact_drill_headers(self.table, qt, _default_raw_headers)
        layout.addWidget(self.status)
        layout.addWidget(self.table)

        # Optional DoD #8 / DoD #6 sub-panels (skipped gracefully on minimal legacy Qt stubs).
        self._has_compat_card_ui = all(
            hasattr(qt, name)
            for name in (
                "QGroupBox",
                "QPushButton",
                "QDoubleSpinBox",
                "QCheckBox",
                "QLineEdit",
                "QComboBox",
                "QPlainTextEdit",
            )
        )
        self.compat_group = None
        self.load_catalog_btn = None
        self.max_opening_spin = None
        self.demo_catalog_checkbox = None
        self.compat_check_btn = None
        self.compat_status = None
        self.compat_table = None
        self.compat_detail = None

        self.card_group = None
        self.card_case_code_edit = None
        self.card_fdi_combo = None
        self.card_watermark_label = None
        self.card_preview_btn = None
        self.card_export_btn = None
        self.card_status = None
        self.card_preview_text = None

        if self._has_compat_card_ui:
            self._build_compat_section(qt, layout)
            self._build_card_section(qt, layout)

        self.preview_node = None
        self._qc_preset_path = qc_preset_path
        self._loaded_catalog_bundles: Tuple[Dict[str, Any], ...] = ()
        self._verified_bundle_bindings: Dict[Tuple[str, str, str], Dict[str, str]] = {}
        self.vendor_sequence = None
        self.compat_matrix: Optional[KitCompatibilityMatrix] = None
        self.compat_rows: Tuple[CompatibilityCombo, ...] = ()
        self.compat_error: Optional[str] = None
        self.last_card_input: Optional[SurgicalCardInput] = None
        self.last_card_html: Optional[str] = None
        self.last_card_svg: Optional[str] = None
        self.last_card_export_result: Optional[SurgicalCardExportResult] = None
        self.last_card_error: Optional[str] = None

        self.clear()
        self.table.connect(self._selection_signal, self._preview)
        self.widget.connect("destroyed(QObject*)", self._remove_preview)

    def _connect(self, obj: Any, signal: str, slot: Any) -> None:
        obj.connect(signal, slot)
        self._connections.append((obj, signal, slot))

    def _build_compat_section(self, qt: Any, parent_layout: Any) -> None:
        box = _make_collapsible_section(qt, COMPAT_SECTION_TITLE)
        if hasattr(box, "setToolTip") and callable(box.setToolTip):
            box.setToolTip(COMPAT_SECTION_TOOLTIP)
        lay = qt.QVBoxLayout(box)

        note = qt.QLabel(
            "Chỉ kiểm tra từ danh mục JSON do người dùng nạp (đơn vị mm). "
            "Không tự bịa thông số hãng; mọi kết quả là draft_ai chờ bác sĩ xác nhận."
        )
        note.setTextFormat(qt.Qt.PlainText)
        note.setWordWrap(True)
        _apply_wrap_safe(note, qt, vertical="Preferred")
        lay.addWidget(note)

        self.load_catalog_btn = qt.QPushButton(LOAD_CATALOG_BUTTON_TEXT)
        _apply_wrap_safe(self.load_catalog_btn, qt, vertical="Fixed")
        lay.addWidget(self.load_catalog_btn)

        opening_label = qt.QLabel("Độ há miệng tối đa giữa răng cửa (mm):")
        opening_label.setTextFormat(qt.Qt.PlainText)
        opening_label.setWordWrap(True)
        _apply_wrap_safe(opening_label, qt, vertical="Preferred")
        lay.addWidget(opening_label)

        self.max_opening_spin = qt.QDoubleSpinBox()
        self.max_opening_spin.setDecimals(1)
        self.max_opening_spin.setRange(10.0, 80.0)
        self.max_opening_spin.setSingleStep(0.5)
        self.max_opening_spin.setSuffix(" mm")
        self.max_opening_spin.setValue(float(DEFAULT_MAX_INTERINCISAL_OPENING_MM))
        _apply_wrap_safe(self.max_opening_spin, qt, vertical="Fixed")
        lay.addWidget(self.max_opening_spin)

        self.demo_catalog_checkbox = qt.QCheckBox(
            "Cho phép danh mục minh họa chưa xác minh (demo_only)"
        )
        self.demo_catalog_checkbox.setChecked(False)
        _apply_wrap_safe(self.demo_catalog_checkbox, qt, vertical="Fixed")
        lay.addWidget(self.demo_catalog_checkbox)

        self.compat_check_btn = qt.QPushButton(COMPAT_BUTTON_TEXT)
        _apply_wrap_safe(self.compat_check_btn, qt, vertical="Fixed")
        lay.addWidget(self.compat_check_btn)

        self.compat_status = qt.QLabel()
        self.compat_status.setTextFormat(qt.Qt.PlainText)
        self.compat_status.setWordWrap(True)
        _apply_wrap_safe(self.compat_status, qt, vertical="Preferred")
        lay.addWidget(self.compat_status)

        self.compat_table = qt.QTableWidget()
        self.compat_table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.compat_table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.compat_table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.compat_table.setSortingEnabled(False)
        _configure_table_for_sidebar(
            self.compat_table,
            qt,
            min_height=_COMPAT_TABLE_MIN_HEIGHT_PX,
            stretch_last=True,
        )
        self.compat_table.setColumnCount(len(COMPAT_TABLE_HEADERS))
        self.compat_table.setHorizontalHeaderLabels(list(COMPAT_TABLE_HEADERS))
        _apply_wrap_safe(self.compat_table, qt, vertical="Expanding")
        lay.addWidget(self.compat_table)

        self.compat_detail = qt.QPlainTextEdit()
        self.compat_detail.setReadOnly(True)
        if hasattr(self.compat_detail, "setLineWrapMode") and hasattr(qt.QPlainTextEdit, "WidgetWidth"):
            self.compat_detail.setLineWrapMode(qt.QPlainTextEdit.WidgetWidth)
        if hasattr(self.compat_detail, "setMaximumHeight"):
            self.compat_detail.setMaximumHeight(140)
        _apply_wrap_safe(self.compat_detail, qt, vertical="Fixed")
        lay.addWidget(self.compat_detail)

        self._connect(self.load_catalog_btn, "clicked(bool)", self._on_load_catalog_clicked)
        self._connect(self.compat_check_btn, "clicked(bool)", self._on_check_compat_clicked)
        self._connect(self.demo_catalog_checkbox, "toggled(bool)", self._on_compat_param_changed)
        self._connect(self.max_opening_spin, "valueChanged(double)", self._on_compat_param_changed)
        self._connect(self.compat_table, self._selection_signal, self._on_compat_row_changed)

        self.compat_group = box
        parent_layout.addWidget(box)

    def _build_card_section(self, qt: Any, parent_layout: Any) -> None:
        box = _make_collapsible_section(qt, CARD_SECTION_TITLE)
        lay = qt.QVBoxLayout(box)

        self.card_watermark_label = qt.QLabel(f"CS-2 Watermark: {DEMO_WATERMARK_TEXT}")
        self.card_watermark_label.setTextFormat(qt.Qt.PlainText)
        self.card_watermark_label.setWordWrap(True)
        _apply_wrap_safe(self.card_watermark_label, qt, vertical="Preferred")
        lay.addWidget(self.card_watermark_label)

        code_lbl = qt.QLabel("Mã hồ sơ ẩn danh (0-PHI):")
        code_lbl.setTextFormat(qt.Qt.PlainText)
        code_lbl.setWordWrap(True)
        _apply_wrap_safe(code_lbl, qt, vertical="Preferred")
        lay.addWidget(code_lbl)

        self.card_case_code_edit = qt.QLineEdit()
        self.card_case_code_edit.setText("CASE-DRAFT-001")
        if hasattr(self.card_case_code_edit, "setPlaceholderText"):
            self.card_case_code_edit.setPlaceholderText("VD: CASE-001 (không nhập tên/ID bệnh nhân)")
        _apply_wrap_safe(self.card_case_code_edit, qt, vertical="Fixed")
        lay.addWidget(self.card_case_code_edit)

        fdi_lbl = qt.QLabel("Vị trí răng FDI:")
        fdi_lbl.setTextFormat(qt.Qt.PlainText)
        fdi_lbl.setWordWrap(True)
        _apply_wrap_safe(fdi_lbl, qt, vertical="Preferred")
        lay.addWidget(fdi_lbl)

        self.card_fdi_combo = qt.QComboBox()
        self.card_fdi_combo.addItem("Chọn răng FDI", 0)
        for fdi in UPPER_FDI_ORDER + LOWER_FDI_ORDER:
            self.card_fdi_combo.addItem(f"Răng {fdi}", fdi)
        _apply_wrap_safe(self.card_fdi_combo, qt, vertical="Fixed")
        lay.addWidget(self.card_fdi_combo)

        self.card_preview_btn = qt.QPushButton(CARD_PREVIEW_BUTTON_TEXT)
        _apply_wrap_safe(self.card_preview_btn, qt, vertical="Fixed")
        lay.addWidget(self.card_preview_btn)

        self.card_export_btn = qt.QPushButton(CARD_EXPORT_BUTTON_TEXT)
        _apply_wrap_safe(self.card_export_btn, qt, vertical="Fixed")
        lay.addWidget(self.card_export_btn)

        self.card_status = qt.QLabel()
        self.card_status.setTextFormat(qt.Qt.PlainText)
        self.card_status.setWordWrap(True)
        _apply_wrap_safe(self.card_status, qt, vertical="Preferred")
        lay.addWidget(self.card_status)

        self.card_preview_text = qt.QPlainTextEdit()
        self.card_preview_text.setReadOnly(True)
        if hasattr(self.card_preview_text, "setLineWrapMode") and hasattr(qt.QPlainTextEdit, "WidgetWidth"):
            self.card_preview_text.setLineWrapMode(qt.QPlainTextEdit.WidgetWidth)
        if hasattr(self.card_preview_text, "setMaximumHeight"):
            self.card_preview_text.setMaximumHeight(160)
        _apply_wrap_safe(self.card_preview_text, qt, vertical="Fixed")
        lay.addWidget(self.card_preview_text)

        self._connect(self.card_case_code_edit, "textChanged(QString)", self._on_card_param_changed)
        self._connect(self.card_fdi_combo, "currentIndexChanged(int)", self._on_card_param_changed)
        self._connect(self.card_preview_btn, "clicked(bool)", self._on_preview_card_clicked)
        self._connect(self.card_export_btn, "clicked(bool)", self._on_export_card_clicked)

        self.card_group = box
        parent_layout.addWidget(box)

    def dispose(self):
        """Release PythonQt callbacks and detach immediately before deferred deletion."""
        w = self.widget
        if w is None:
            return
        self.widget = None
        for obj, signal, slot in reversed(self._connections):
            obj.disconnect(signal, slot)
        self._connections.clear()
        self.table.disconnect(self._selection_signal, self._preview)
        w.disconnect("destroyed(QObject*)", self._remove_preview)
        self.clear()
        parent_fn = getattr(w, "parentWidget", None)
        parent = parent_fn() if callable(parent_fn) else None
        lay_fn = getattr(parent, "layout", None) if parent is not None else None
        parent_lay = lay_fn() if callable(lay_fn) else None
        if parent_lay is not None and callable(getattr(parent_lay, "removeWidget", None)):
            parent_lay.removeWidget(w)
        if callable(getattr(w, "hide", None)):
            w.hide()
        if callable(getattr(w, "setVisible", None)):
            w.setVisible(False)
        if callable(getattr(w, "setParent", None)):
            w.setParent(None)
        if parent_lay is not None and callable(getattr(parent_lay, "activate", None)):
            parent_lay.activate()
        if callable(getattr(w, "deleteLater", None)):
            w.deleteLater()

    def _remove_preview(self, *_):
        node, self.preview_node = self.preview_node, None
        if node is not None and node.GetScene() is not None:
            node.GetScene().RemoveNode(node)

    def _clear_compat_state(
        self,
        *,
        clear_bundles: bool,
        reason: str = "Chưa kiểm tra tương thích danh mục hãng (không tự bịa thông số)",
    ) -> None:
        if clear_bundles:
            self._loaded_catalog_bundles = ()
        self._verified_bundle_bindings = {}
        self.compat_matrix = None
        self.compat_rows = ()
        self.compat_error = None
        if self.compat_table is not None:
            self.compat_table.setRowCount(0)
        if self.compat_detail is not None:
            self.compat_detail.setPlainText("")
        if self.compat_status is not None:
            self.compat_status.setText(f"BLOCKED · {reason}")

    def _clear_card_state(
        self,
        reason: str = "Chưa tạo bản xem trước phiếu khoan phẫu thuật (FDI)",
    ) -> None:
        self.last_card_input = None
        self.last_card_html = None
        self.last_card_svg = None
        self.last_card_export_result = None
        self.last_card_error = None
        if self.card_preview_text is not None:
            self.card_preview_text.setPlainText("")
        if self.card_watermark_label is not None:
            self.card_watermark_label.setText(f"CS-2 Watermark: {DEMO_WATERMARK_TEXT}")
        if self.card_status is not None:
            self.card_status.setText(f"BLOCKED · {reason}")

    def _clear_all(self, reason: str, *, clear_bundles: bool) -> None:
        self._preview_gen = int(getattr(self, "_preview_gen", 0)) + 1
        self._remove_preview()
        self.sequence = None
        self.vendor_sequence = None
        self.sequence_qc = None
        self.sequence_qc_diagnostics = None
        self.sequence_qc_error = None
        self._opening = None
        self.table.setRowCount(0)
        self.status.setText(f"BLOCKED · {reason}")
        if hasattr(self.status, "setToolTip") and callable(self.status.setToolTip):
            self.status.setToolTip("")
        self._clear_compat_state(clear_bundles=clear_bundles)
        self._clear_card_state()

    def clear(self, reason="Chưa có trình tự khoan"):
        self._clear_all(reason, clear_bundles=True)

    def refresh(
        self,
        plan,
        sleeve,
        kit,
        catalog_review,
        *,
        opening_direction_lps,
        qc_preset_path=None,
        defer_preview: bool = False,
    ):
        import qt

        self._clear_all("Chưa có trình tự khoan", clear_bundles=False)
        try:
            sequence = build_drilling_sequence(plan, sleeve, kit, catalog_review)
            data = build_drill_protocol_table(sequence)
            self._opening = tuple(opening_direction_lps)
        except (GuideError, TypeError) as exc:
            self._clear_all(str(exc), clear_bundles=False)
            return
        _apply_compact_drill_headers(self.table, qt, data["headers"])
        role_col = _find_drill_role_column(data["headers"])
        self.table.setRowCount(len(data["rows"]))
        for row, values in enumerate(data["rows"]):
            for col, value in enumerate(values):
                cell_text = str(value)
                tip_text: Optional[str] = None
                if role_col is not None and col == role_col:
                    cell_text, tip_text = format_drill_role_vi(value)
                item = qt.QTableWidgetItem(cell_text)
                if tip_text is not None and hasattr(item, "setToolTip") and callable(item.setToolTip):
                    item.setToolTip(tip_text)
                self.table.setItem(row, col, item)
        _configure_table_for_sidebar(self.table, qt, min_height=_DRILL_TABLE_MIN_HEIGHT_PX)
        if hasattr(self.table, "resizeColumnsToContents") and callable(self.table.resizeColumnsToContents):
            self.table.resizeColumnsToContents()
        if hasattr(self.table, "resizeRowsToContents") and callable(self.table.resizeRowsToContents):
            self.table.resizeRowsToContents()
        self.sequence = sequence
        eff_preset = qc_preset_path if qc_preset_path is not None else getattr(self, "_qc_preset_path", None)
        try:
            qc, diag, preset = evaluate_drilling_sequence_with_preset(sequence, preset_path=eff_preset)
        except (DrillSequenceQCStepError, DrillSequenceQCError, PhiF06GuardError, GuideError, TypeError, ValueError):
            self.sequence_qc = None
            self.sequence_qc_diagnostics = None
            self.sequence_qc_error = "QC_UNAVAILABLE"
            qc_line = format_drill_sequence_qc_status(None, None, None)
        else:
            self.sequence_qc = qc
            self.sequence_qc_diagnostics = diag
            self.sequence_qc_error = None
            qc_line = format_drill_sequence_qc_status(qc, diag, preset)
        title_vi = _localize_drill_display_vi(data["title"])
        source_vi = _localize_drill_display_vi(data["source"])
        qc_line_vi = _localize_drill_display_vi(qc_line)
        status_text, status_tooltip = _format_compact_drill_status(
            title_vi,
            source_vi,
            qc_line_vi,
            self.sequence_qc,
            self.sequence_qc_diagnostics,
            None if self.sequence_qc is None else preset,
        )
        self.status.setText(status_text)
        if hasattr(self.status, "setToolTip") and callable(self.status.setToolTip):
            self.status.setToolTip(status_tooltip)
        single_shot = getattr(getattr(qt, "QTimer", None), "singleShot", None)
        if defer_preview and callable(single_shot):
            gen = int(getattr(self, "_preview_gen", 0))
            block = getattr(self.table, "blockSignals", None)
            if callable(block):
                block(True)
            try:
                self.table.setCurrentCell(0, 0)
            finally:
                if callable(block):
                    block(False)

            def _deferred_preview() -> None:
                if self.widget is None or int(getattr(self, "_preview_gen", 0)) != gen or self.sequence is not sequence:
                    return
                self._preview(0, 0, -1, -1)

            single_shot(0, _deferred_preview)
        else:
            self.table.setCurrentCell(0, 0)

    def _preview(self, row, _col, previous, _previous_col):
        if self.sequence is None or row == previous:
            return
        self._remove_preview()
        if row < 0:
            return
        if getattr(getattr(self.sequence, "kit", None), "drill_stop", None) is None:
            msg = "Kit không dùng cữ C-stop rời"
            if hasattr(self, "status"):
                if hasattr(self.status, "setText"):
                    raw_cur = getattr(self.status, "text", "")
                    cur_val = raw_cur() if callable(raw_cur) else raw_cur
                    cur_text = cur_val if isinstance(cur_val, str) else ""
                    if msg not in cur_text:
                        lines = cur_text.splitlines() if cur_text else []
                        if len(lines) < 4:
                            lines.append(msg)
                        else:
                            lines[-1] = f"{lines[-1]} · {msg}"
                        self.status.setText("\n".join(lines))
                if hasattr(self.status, "setToolTip") and callable(self.status.setToolTip):
                    raw_tip = getattr(self.status, "toolTip", "")
                    tip_val = raw_tip() if callable(raw_tip) else raw_tip
                    cur_tip = tip_val if isinstance(tip_val, str) else ""
                    if msg not in cur_tip:
                        self.status.setToolTip(f"{cur_tip}\n{msg}" if cur_tip else msg)
            return
        try:
            mesh = build_drill_stop_mesh(self.sequence, step_index=row + 1, opening_direction_lps=self._opening)
            self.preview_node = model_node_from_mesh_lps(
                mesh.vertices_lps, mesh.faces, name=f"ESTIMATED · Cữ khoan bước {row + 1} · RESEARCH ONLY",
                color_rgb=(1., .65, .1),
            )
            self.preview_node.SetSaveWithScene(False)
        except (GuideError, RuntimeError) as exc:
            self.clear(str(exc))

    # ------------------------------------------------------------------
    # DoD #8: Multi-Vendor Drill Kit Compatibility Matrix wiring
    # ------------------------------------------------------------------

    def _on_card_param_changed(self, *_args) -> None:
        self._clear_card_state("Thông số phiếu khoan vừa thay đổi — cần xem trước lại")

    def _on_compat_param_changed(self, *_args) -> None:
        self._clear_compat_state(
            clear_bundles=False,
            reason="Tham số kiểm tra vừa thay đổi — bấm kiểm tra lại",
        )
        self._clear_card_state("Tình trạng xác minh danh mục thay đổi — cần xem trước lại")

    def _on_load_catalog_clicked(self, *_args) -> None:
        qt = self._qt
        if not hasattr(qt, "QFileDialog"):
            self._clear_compat_state(clear_bundles=False, reason="Không có hộp thoại chọn tệp JSON")
            return
        if hasattr(qt.QFileDialog, "getOpenFileNames"):
            picked = qt.QFileDialog.getOpenFileNames(
                self.widget, "Chọn danh mục hãng (JSON)", "", "JSON (*.json)"
            )
            paths = list(picked) if picked else []
        else:
            one = qt.QFileDialog.getOpenFileName(
                self.widget, "Chọn danh mục hãng (JSON)", "", "JSON (*.json)"
            )
            paths = [one] if one else []
        if not paths:
            return
        try:
            bundles = self.load_catalog_files(paths)
        except KitCompatibilityError as exc:
            self.compat_error = exc.code
            if self.compat_status is not None:
                self.compat_status.setText(_format_compat_error_vi(exc))
            return
        if self.compat_status is not None:
            self.compat_status.setText(
                f"Đã nạp {len(bundles)} danh mục JSON — bấm '{COMPAT_BUTTON_TEXT}' để kiểm tra."
            )

    def load_catalog_files(self, paths: Sequence[Union[str, Path]]) -> Tuple[Dict[str, Any], ...]:
        """Load one or more vendor JSON catalog bundles (zero echo, never fabricates specs)."""
        self._clear_compat_state(clear_bundles=True)
        self._clear_card_state("Danh mục hãng thay đổi — cần xem trước lại")
        if not paths:
            err = KitCompatibilityError("EMPTY_BUNDLES", _COMPAT_ERROR_VI["EMPTY_BUNDLES"])
            self.compat_error = err.code
            if self.compat_status is not None:
                self.compat_status.setText(_format_compat_error_vi(err))
            raise err
        loaded: List[Dict[str, Any]] = []
        try:
            for item in paths:
                loaded.append(load_vendor_catalog_json(item))
        except KitCompatibilityError as exc:
            self.compat_error = exc.code
            if self.compat_status is not None:
                self.compat_status.setText(_format_compat_error_vi(exc))
            raise
        self._loaded_catalog_bundles = tuple(loaded)
        return self._loaded_catalog_bundles

    def load_catalog_bundles(self, catalog_bundles: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Any], ...]:
        """Store caller-supplied catalog bundle dicts and invalidate any stale results."""
        self._clear_compat_state(clear_bundles=True)
        self._clear_card_state("Danh mục hãng thay đổi — cần xem trước lại")
        if (
            isinstance(catalog_bundles, (str, bytes, bytearray, memoryview, dict))
            or not isinstance(catalog_bundles, _AbcSequence)
            or not catalog_bundles
        ):
            err = KitCompatibilityError("EMPTY_BUNDLES", _COMPAT_ERROR_VI["EMPTY_BUNDLES"])
            self.compat_error = err.code
            if self.compat_status is not None:
                self.compat_status.setText(_format_compat_error_vi(err))
            raise err
        if any(type(item) is not dict for item in catalog_bundles):
            err = KitCompatibilityError("INVALID_BUNDLE", _COMPAT_ERROR_VI["INVALID_BUNDLE"])
            self.compat_error = err.code
            if self.compat_status is not None:
                self.compat_status.setText(_format_compat_error_vi(err))
            raise err
        self._loaded_catalog_bundles = tuple(catalog_bundles)
        return self._loaded_catalog_bundles

    def _on_check_compat_clicked(self, *_args) -> None:
        self.check_kit_compatibility()

    def _on_compat_row_changed(self, row: int, _col: int, _previous: int, _previous_col: int) -> None:
        if self.compat_detail is None or self.compat_table is None:
            return
        if (
            row < 0
            or row >= _table_row_count(self.compat_table)
            or _table_col_count(self.compat_table) < len(COMPAT_TABLE_HEADERS)
            or row >= len(self.compat_rows)
        ):
            self.compat_detail.setPlainText("")
            return
        demo_only = bool(self.compat_matrix.demo_only) if self.compat_matrix is not None else False
        self.compat_detail.setPlainText(
            format_compatibility_combo_rationale(self.compat_rows[row], demo_only=demo_only)
        )

    def _active_sequence(self) -> Any:
        return self.sequence if self.sequence is not None else self.vendor_sequence

    def check_kit_compatibility(
        self,
        catalog_bundles: Optional[Sequence[Dict[str, Any]]] = None,
        *,
        require_verified_vendor: Optional[bool] = None,
        max_interincisal_opening_mm: Any = None,
        posterior_warning_margin_mm: Any = None,
        min_radial_clearance_mm: Any = None,
        max_radial_clearance_mm: Any = None,
        stop_tolerance_mm: Any = None,
    ) -> Optional[KitCompatibilityMatrix]:
        """Evaluate exact-Fraction compatibility via ``ivn.kit_compatibility_matrix``."""
        if catalog_bundles is not None:
            if (
                isinstance(catalog_bundles, (str, bytes, bytearray, memoryview, dict))
                or not isinstance(catalog_bundles, _AbcSequence)
            ):
                self._loaded_catalog_bundles = ()
                bundles: Tuple[Dict[str, Any], ...] = ()
            else:
                self._loaded_catalog_bundles = tuple(catalog_bundles)
                bundles = self._loaded_catalog_bundles
        else:
            bundles = self._loaded_catalog_bundles
        self._clear_compat_state(clear_bundles=False)
        self._clear_card_state("Cần xem trước lại sau khi kiểm tra tương thích")

        if not bundles:
            self.compat_error = "MISSING_CATALOG_BUNDLE"
            if self.compat_status is not None:
                self.compat_status.setText(
                    f"FAIL · [MISSING_CATALOG_BUNDLE] {_COMPAT_ERROR_VI['MISSING_CATALOG_BUNDLE']}"
                )
            return None

        if require_verified_vendor is None:
            if self.demo_catalog_checkbox is not None:
                require_verified_vendor = not bool(self.demo_catalog_checkbox.checked)
            else:
                require_verified_vendor = True

        if max_interincisal_opening_mm is None:
            if self.max_opening_spin is not None:
                max_interincisal_opening_mm = self.max_opening_spin.value
            else:
                max_interincisal_opening_mm = DEFAULT_MAX_INTERINCISAL_OPENING_MM

        kwargs: Dict[str, Any] = {
            "require_verified_vendor": require_verified_vendor,
            "max_interincisal_opening_mm": max_interincisal_opening_mm,
        }
        if posterior_warning_margin_mm is not None:
            kwargs["posterior_warning_margin_mm"] = posterior_warning_margin_mm
        if min_radial_clearance_mm is not None:
            kwargs["min_radial_clearance_mm"] = min_radial_clearance_mm
        if max_radial_clearance_mm is not None:
            kwargs["max_radial_clearance_mm"] = max_radial_clearance_mm
        if stop_tolerance_mm is not None:
            kwargs["stop_tolerance_mm"] = stop_tolerance_mm

        pending_bindings: Dict[Tuple[str, str, str], Dict[str, str]] = {}
        try:
            if require_verified_vendor:
                for bundle in bundles:
                    l6_report = _validate_ready_for_l6_bundle(bundle)
                    prov_summary = l6_report["provenance_summary"]
                    b_ver = bundle["catalog_version"]
                    b_src = bundle["source_note"]
                    dk = bundle["drill_kit"]
                    dk_ref = dk["kit_ref"]
                    imp_refs = [it["ref"] for it in bundle["items"]]
                    slv_refs = [
                        c["ref"]
                        for c in bundle["components"]
                        if c.get("component") in ("sleeve", "drill_sleeve")
                    ]
                    for imp_r in imp_refs:
                        for slv_r in slv_refs:
                            pending_bindings[(dk_ref, imp_r, slv_r)] = {
                                "catalog_version": b_ver,
                                "revision": prov_summary["revision"],
                                "pdf_sha256": prov_summary["pdf_sha256"],
                                "source_note": b_src,
                            }
            matrix = build_kit_compatibility_matrix(bundles, **kwargs)
        except KitCompatibilityError as exc:
            self._verified_bundle_bindings = {}
            self.compat_matrix = None
            self.compat_rows = ()
            self.compat_error = exc.code
            if self.compat_status is not None:
                self.compat_status.setText(_format_compat_error_vi(exc))
            return None

        rows = tuple(matrix.compatible_combos) + tuple(matrix.blocked_combos)
        self._verified_bundle_bindings = pending_bindings if not matrix.demo_only else {}
        self.compat_matrix = matrix
        self.compat_rows = rows
        self.compat_error = None

        counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for combo in rows:
            counts[classify_compatibility_combo(combo, demo_only=matrix.demo_only)] += 1

        if self.compat_table is not None:
            qt = self._qt
            self.compat_table.setColumnCount(len(COMPAT_TABLE_HEADERS))
            self.compat_table.setHorizontalHeaderLabels(list(COMPAT_TABLE_HEADERS))
            self.compat_table.setRowCount(len(rows))
            for idx, combo in enumerate(rows):
                st = classify_compatibility_combo(combo, demo_only=matrix.demo_only)
                values = (
                    st,
                    combo.implant_ref,
                    combo.sleeve_ref,
                    combo.kit_ref,
                    _fmt_offset_reach_cell(combo),
                    _fmt_clearance_cell(combo),
                    _fmt_short_rationale(combo, demo_only=matrix.demo_only),
                )
                for col, val in enumerate(values):
                    self.compat_table.setItem(idx, col, qt.QTableWidgetItem(val))
            if hasattr(self.compat_table, "resizeColumnsToContents"):
                self.compat_table.resizeColumnsToContents()
            if rows and _table_row_count(self.compat_table) > 0:
                self.compat_table.setCurrentCell(0, 0)
                if self.compat_detail is not None:
                    self.compat_detail.setPlainText(
                        format_compatibility_combo_rationale(rows[0], demo_only=matrix.demo_only)
                    )

        tier_txt = "DEMO_ONLY_UNVERIFIED" if matrix.demo_only else "CALLER_VERIFIED_VENDOR_CATALOG"
        seq = self._active_sequence()
        seq_note = ""
        if seq is not None and getattr(seq, "kit", None) is not None:
            imp_ref = getattr(seq.kit, "implant_ref", None)
            if imp_ref:
                try:
                    safe_imp_ref = validate_clean_identifier(
                        imp_ref, field_name="implant_ref", ascii_only=False, max_len=128
                    )
                    matches = matrix.lookup_compatible_kits(
                        safe_imp_ref, max_opening_mm=max_interincisal_opening_mm
                    )
                except (KitCompatibilityError, PhiF06GuardError):
                    seq_note = "\nCảnh báo: không lọc được mã implant hiện tại."
                else:
                    seq_note = (
                        f"\nKhớp implant đang chọn ({safe_imp_ref}): {len(matches)} tổ hợp tương thích."
                    )
        summary_line = (
            f"Ma trận tương thích ({tier_txt}) · PASS: {counts['PASS']} · "
            f"WARN: {counts['WARN']} · FAIL: {counts['FAIL']}\n"
            f"Độ há miệng kiểm tra: {matrix.max_interincisal_opening_mm:g} mm · "
            f"review_status={matrix.review_status} · Cần bác sĩ xác nhận.{seq_note}"
        )
        if self.compat_status is not None:
            self.compat_status.setText(summary_line)
        return matrix

    # ------------------------------------------------------------------
    # DoD #6: Vietnamese Surgical Drill Card & FDI Arch Map wiring
    # ------------------------------------------------------------------

    def _find_matching_combo(self, seq: Any) -> Optional[CompatibilityCombo]:
        matrix = self.compat_matrix
        if matrix is None or seq is None or getattr(seq, "kit", None) is None:
            return None
        imp_ref = getattr(seq.kit, "implant_ref", None)
        slv_ref = getattr(seq.kit, "sleeve_ref", None)
        kit_ref = getattr(seq.kit, "kit_ref", None)
        for combo in self.compat_rows:
            if combo.implant_ref == imp_ref and combo.sleeve_ref == slv_ref and combo.kit_ref == kit_ref:
                return combo
        return None

    def _selected_fdi(self, site_fdi: Optional[int]) -> int:
        if site_fdi is not None:
            return site_fdi
        if self.card_fdi_combo is not None:
            idx = int(self.card_fdi_combo.currentIndex)
            if idx >= 0 and hasattr(self.card_fdi_combo, "itemData"):
                data = self.card_fdi_combo.itemData(idx)
                if type(data) is int and data in VALID_FDI_TEETH:
                    return data
        return 0

    def _selected_case_code(self, case_code: Optional[str]) -> str:
        if case_code is not None:
            return case_code
        if self.card_case_code_edit is not None:
            return str(self.card_case_code_edit.text).strip()
        return ""

    def build_surgical_card_input(
        self,
        *,
        case_code: Optional[str] = None,
        site_fdi: Optional[int] = None,
        implants: Optional[Sequence[SurgicalImplantRow]] = None,
        qc_items: Optional[Sequence[QcSummaryItem]] = None,
        clinical_notes: str = "",
        created_utc: Optional[str] = None,
        kit_ref: Optional[str] = None,
        guide_ref: Optional[str] = None,
        review_status: str = "draft_ai",
    ) -> SurgicalCardInput:
        """Build a strictly draft, CS-2 watermarked, PHI/F06-checked ``SurgicalCardInput``.

        Never auto-approves: any ``review_status != 'draft_ai'`` raises ``SurgicalCardError``.
        """
        if review_status != "draft_ai":
            raise SurgicalCardError("review_status: UI_AUTO_APPROVE_FORBIDDEN")

        eff_case_code = self._selected_case_code(case_code)
        seq = self._active_sequence()
        matched_combo = self._find_matching_combo(seq)
        key_height = None
        if seq is not None:
            mode = getattr(getattr(seq, "kit", None), "guidance_type", None)
            if mode is None:
                raise SurgicalCardError("MISSING_GUIDANCE_TYPE")
            if type(mode) is not str or mode not in ALLOWED_GUIDANCE_TYPES:
                raise SurgicalCardError("INVALID_GUIDANCE_TYPE")
            if mode == "sleeve_in_sleeve":
                key_height = getattr(seq.kit, "key_height_mm", None)
                if type(key_height) not in (int, float) or not 0 < key_height < math.inf:
                    raise SurgicalCardError("key_height_mm: INVALID_KEY_HEIGHT")

        # Provenance is VERIFIED_VENDOR only when backed by a non-demo READY_FOR_L6 matrix
        # whose strict provenance & geometry match the active non-simulated vendor sequence.
        # Panel always remains research_only=True & review_status='draft_ai'.
        verified_vendor_active = False
        if (
            self.compat_matrix is not None
            and not self.compat_matrix.demo_only
            and seq is not None
            and matched_combo is not None
            and matched_combo.compatible
            and getattr(seq, "kit", None) is not None
            and getattr(seq, "sleeve", None) is not None
            and getattr(seq, "plan", None) is not None
            and not is_simulated_kit(seq.kit)
            and not is_untrusted_kit_source(getattr(seq.kit, "source", None))
            and getattr(seq.kit, "enforce_declared_order", False) is True
        ):
            bind_key = (matched_combo.kit_ref, matched_combo.implant_ref, matched_combo.sleeve_ref)
            binding = self._verified_bundle_bindings.get(bind_key)
            if (
                binding is not None
                and getattr(seq.kit, "catalog_version", None) == binding["catalog_version"]
                and getattr(seq.kit, "document_revision", None) == binding["revision"]
                and getattr(seq.kit, "document_pdf_sha256", None) == binding["pdf_sha256"]
                and getattr(seq.kit, "source", None) == binding["source_note"]
                and _geom_close(seq.plan.diameter_mm, matched_combo.implant_diameter_mm)
                and _geom_close(seq.plan.length_mm, matched_combo.implant_length_mm)
                and _geom_close(seq.sleeve.inner_diameter_mm, matched_combo.sleeve_id_mm)
                and _geom_close(seq.sleeve.height_mm, matched_combo.sleeve_height_mm)
                and _geom_close(seq.sleeve.offset_mm, matched_combo.sleeve_offset_mm)
                and _geom_close(seq.sleeve.lip_height_mm, matched_combo.sleeve_lip_height_mm)
                and _geom_close(seq.kit.drill_tip_length_mm, matched_combo.drill_tip_length_mm)
                and key_height == matched_combo.key_height_mm
                and seq.steps and seq.steps[-1].drill_stop_depth_mm == matched_combo.required_drill_length_mm
            ):
                verified_vendor_active = True
        provenance_status = (
            CATALOG_PROVENANCE_VERIFIED
            if verified_vendor_active
            else CATALOG_PROVENANCE_SYNTHETIC
        )
        is_demo_or_synthetic = not verified_vendor_active

        if implants is not None:
            eff_implants = tuple(implants)
            eff_kit_ref = kit_ref or ""
        else:
            if seq is None:
                raise SurgicalCardError("implants: MISSING_DRILLING_SEQUENCE")
            eff_fdi = self._selected_fdi(site_fdi)
            if type(eff_fdi) is not int or eff_fdi not in VALID_FDI_TEETH:
                raise SurgicalCardError("site_fdi: INVALID_FDI_TOOTH")
            if matched_combo is not None and verified_vendor_active:
                manufacturer = matched_combo.implant_manufacturer
            elif getattr(seq.kit, "catalog_version", None) == "simulation":
                manufacturer = "SYNTHETIC_DEMO"
            else:
                manufacturer = "UNSPECIFIED_VENDOR"
            catalog_ref = (
                getattr(seq.kit, "implant_ref", None)
                or getattr(seq.plan, "catalog_ref", None)
                or "UNSPECIFIED"
            )
            sleeve_ref = getattr(seq.kit, "sleeve_ref", None) or ""
            avail_lengths = getattr(seq.kit, "available_drill_lengths_mm", ())
            longest_len = float(max(avail_lengths)) if avail_lengths else None
            drill_steps = tuple(
                DrillStepRow.from_drilling_step(step, site_fdi=eff_fdi)
                for step in seq.steps
            )
            eff_implants = (
                SurgicalImplantRow(
                    site_fdi=eff_fdi,
                    implant_id=f"IMP-{eff_fdi}",
                    manufacturer=manufacturer,
                    catalog_ref=catalog_ref,
                    diameter_mm=float(seq.plan.diameter_mm),
                    length_mm=float(seq.plan.length_mm),
                    sleeve_offset_mm=float(seq.sleeve.offset_mm),
                    sleeve_ref=sleeve_ref,
                    sleeve_height_mm=float(seq.sleeve.height_mm),
                    lip_height_mm=float(seq.sleeve.lip_height_mm),
                    key_height_mm=key_height if key_height is not None else 0.0,
                    drill_tip_length_mm=float(seq.kit.drill_tip_length_mm),
                    longest_drill_length_mm=longest_len,
                    drill_steps=drill_steps,
                ),
            )
            eff_kit_ref = kit_ref if kit_ref is not None else (getattr(seq.kit, "kit_ref", None) or "")

        eff_qc_items: List[QcSummaryItem] = list(qc_items) if qc_items is not None else []
        if qc_items is None:
            single_fdi = eff_implants[0].site_fdi if len(eff_implants) == 1 else None
            if self.sequence_qc is not None:
                seq_status_raw = str(getattr(self.sequence_qc, "status", "UNKNOWN"))
                qc_status = (
                    "PASS"
                    if seq_status_raw == "PASS"
                    else ("BLOCK" if seq_status_raw == "FAIL" else "WARN")
                )
                reasons = getattr(self.sequence_qc, "failure_reasons", ())
                qc_detail = (
                    ", ".join(str(r) for r in reasons)
                    if reasons
                    else "ESTIMATED — bác sĩ đối chiếu phác đồ hãng"
                )
                eff_qc_items.append(
                    QcSummaryItem(
                        check_id="DRILL-SEQ-QC",
                        label="Kiểm định bước khoan (ESTIMATED)",
                        status=qc_status,
                        site_fdi=single_fdi,
                        detail=qc_detail,
                    )
                )
            if self.compat_matrix is not None and matched_combo is not None:
                compat_tier = classify_compatibility_combo(
                    matched_combo, demo_only=self.compat_matrix.demo_only
                )
                qc_status = (
                    "PASS"
                    if compat_tier == "PASS"
                    else ("WARN" if compat_tier == "WARN" else "BLOCK")
                )
                detail_codes = list(matched_combo.reason_codes) + list(matched_combo.warning_codes)
                detail_txt = ", ".join(detail_codes) if detail_codes else "Exact-Fraction PASS"
                meas = matched_combo.radial_clearance_mm
                thr = self.compat_matrix.min_radial_clearance_mm if meas is not None else None
                eff_qc_items.append(
                    QcSummaryItem(
                        check_id="KIT-COMPAT-MATRIX",
                        label="Tương thích Implant – Ống dẫn – Bộ khoan",
                        status=qc_status,
                        measured_mm=meas,
                        threshold_mm=thr,
                        site_fdi=single_fdi,
                        detail=detail_txt,
                    )
                )

        return SurgicalCardInput(
            case_code=eff_case_code,
            implants=eff_implants,
            qc_items=tuple(eff_qc_items),
            catalog_provenance_status=provenance_status,
            is_demo_or_synthetic=is_demo_or_synthetic,
            research_only=True,
            kit_ref=eff_kit_ref,
            guide_ref=guide_ref or "",
            created_utc=created_utc,
            review_status="draft_ai",
            clinical_notes=clinical_notes,
        )

    def _on_preview_card_clicked(self, *_args) -> None:
        self.preview_surgical_card()

    def _on_export_card_clicked(self, *_args) -> None:
        qt = self._qt
        preview = self.preview_surgical_card()
        if preview is None:
            return
        if not hasattr(qt, "QFileDialog"):
            if self.card_status is not None:
                self.card_status.setText("BLOCKED · Không có hộp thoại chọn thư mục xuất.")
            return
        folder = qt.QFileDialog.getExistingDirectory(
            self.widget, "Chọn thư mục xuất Phiếu khoan phẫu thuật (FDI)"
        )
        if not folder:
            if self.card_status is not None:
                self.card_status.setText(
                    "Đã xem trước (chưa chọn thư mục — không ghi tệp ra đĩa)."
                )
            return
        self.export_surgical_card_bundle(folder, card_input=preview[0])

    def preview_surgical_card(
        self,
        *,
        case_code: Optional[str] = None,
        site_fdi: Optional[int] = None,
        implants: Optional[Sequence[SurgicalImplantRow]] = None,
        qc_items: Optional[Sequence[QcSummaryItem]] = None,
        clinical_notes: str = "",
        created_utc: Optional[str] = None,
        kit_ref: Optional[str] = None,
        guide_ref: Optional[str] = None,
        review_status: str = "draft_ai",
    ) -> Optional[Tuple[SurgicalCardInput, str, str]]:
        """Build and render the offline Vietnamese HTML surgical card & FDI SVG in memory."""
        self._clear_card_state()
        try:
            card_input = self.build_surgical_card_input(
                case_code=case_code,
                site_fdi=site_fdi,
                implants=implants,
                qc_items=qc_items,
                clinical_notes=clinical_notes,
                created_utc=created_utc,
                kit_ref=kit_ref,
                guide_ref=guide_ref,
                review_status=review_status,
            )
            html_text = render_surgical_card_html(card_input)
            svg_text = render_fdi_arch_svg(card_input, standalone=True)
        except (SurgicalCardError, PhiF06GuardError, GuideError, ValueError) as exc:
            err_code = (
                str(exc)
                if isinstance(exc, (SurgicalCardError, PhiF06GuardError))
                else "CARD_PREVIEW_FAILED"
            )
            self.last_card_error = err_code
            if self.card_status is not None:
                self.card_status.setText(f"BLOCKED · {err_code}")
            return None

        self.last_card_input = card_input
        self.last_card_html = html_text
        self.last_card_svg = svg_text
        self.last_card_export_result = None
        self.last_card_error = None

        summary = _format_card_preview_summary(card_input, html_text, svg_text)
        if self.card_preview_text is not None:
            self.card_preview_text.setPlainText(summary)
        if self.card_watermark_label is not None:
            wm_txt = (
                f"CS-2 Watermark: {DEMO_WATERMARK_TEXT}"
                if card_input.requires_demo_watermark
                else "CS-2 Watermark: TẮT"
            )
            self.card_watermark_label.setText(wm_txt)
        if self.card_status is not None:
            self.card_status.setText(
                f"XEM TRƯỚC OK · review_status={card_input.review_status} · "
                f"watermark={'BẬT' if card_input.requires_demo_watermark else 'TẮT'} · PHI/F06 PASS"
            )
        return card_input, html_text, svg_text

    def export_surgical_card_bundle(
        self,
        out_dir: Union[str, os.PathLike],
        *,
        card_input: Optional[SurgicalCardInput] = None,
        case_code: Optional[str] = None,
        site_fdi: Optional[int] = None,
        implants: Optional[Sequence[SurgicalImplantRow]] = None,
        qc_items: Optional[Sequence[QcSummaryItem]] = None,
        clinical_notes: str = "",
        created_utc: Optional[str] = None,
        kit_ref: Optional[str] = None,
        guide_ref: Optional[str] = None,
        review_status: str = "draft_ai",
    ) -> Optional[SurgicalCardExportResult]:
        """Atomically export the Vietnamese surgical card bundle via ``ivn.surgical_card_export``."""
        try:
            if card_input is not None:
                if type(card_input) is not SurgicalCardInput:
                    raise SurgicalCardError("card_input: INVALID_CARD_INPUT_TYPE")
                if card_input.review_status != "draft_ai":
                    raise SurgicalCardError("review_status: UI_AUTO_APPROVE_FORBIDDEN")
                if not card_input.research_only:
                    raise SurgicalCardError("research_only: UI_AUTO_RELEASE_FORBIDDEN")
                if (
                    card_input.catalog_provenance_status == CATALOG_PROVENANCE_VERIFIED
                    and (
                        self.compat_matrix is None
                        or self.compat_matrix.demo_only
                        or not self._verified_bundle_bindings
                    )
                ):
                    raise SurgicalCardError("catalog_provenance_status: UNVERIFIED_CARD_PROVENANCE")
                eff_card = card_input
            else:
                eff_card = self.build_surgical_card_input(
                    case_code=case_code,
                    site_fdi=site_fdi,
                    implants=implants,
                    qc_items=qc_items,
                    clinical_notes=clinical_notes,
                    created_utc=created_utc,
                    kit_ref=kit_ref,
                    guide_ref=guide_ref,
                    review_status=review_status,
                )
            html_text = render_surgical_card_html(eff_card)
            svg_text = render_fdi_arch_svg(eff_card, standalone=True)
            result = export_surgical_card(eff_card, out_dir)
        except (SurgicalCardError, PhiF06GuardError, GuideError, ValueError) as exc:
            err_code = (
                str(exc)
                if isinstance(exc, (SurgicalCardError, PhiF06GuardError))
                else "CARD_EXPORT_FAILED"
            )
            self._clear_card_state(err_code)
            self.last_card_error = err_code
            return None
        except OSError:
            self._clear_card_state("CARD_EXPORT_IO_ERROR")
            self.last_card_error = "CARD_EXPORT_IO_ERROR"
            return None

        self.last_card_input = eff_card
        self.last_card_html = html_text
        self.last_card_svg = svg_text
        self.last_card_export_result = result
        self.last_card_error = None
        if self.card_preview_text is not None:
            self.card_preview_text.setPlainText(
                _format_card_preview_summary(eff_card, html_text, svg_text, export_result=result)
            )
        if self.card_status is not None:
            self.card_status.setText(
                f"ĐÃ XUẤT · review_status={eff_card.review_status} · "
                f"watermark={'BẬT' if result.manifest.get('watermark_applied') else 'TẮT'} · "
                f"3 tệp (SHA-256 OK)"
            )
        return result
