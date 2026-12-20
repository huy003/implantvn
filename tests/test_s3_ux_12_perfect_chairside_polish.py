"""Focused unit tests for S3-UX-12 (Run #16 Vision P2-1..P2-3 & Opus #130 P3-1..P3-3)."""
from __future__ import annotations

from concurrent.futures import Future
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Dict, List

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_EXT = _ROOT / "slicer" / "ImplantVN"
if str(_EXT) not in sys.path:
    sys.path.insert(0, str(_EXT))


class _FakeWidget:
    def __init__(self, text: str = "", *_args: Any, **_kwargs: Any) -> None:
        self.text = str(text)
        self.toolTip = ""
        self.visible = True
        self.enabled = True
        self.min_height = 0
        self.max_height = 16777215
        self.word_wrap = False
        self.stylesheet = ""
        self.size_policy: Any = None
        self.margins: Any = None
        self.objectName = ""
        self.clicked = NS(connect=lambda _cb: None)

    def setText(self, text: str) -> None:  # noqa: N802
        self.text = str(text)

    def setToolTip(self, tip: str) -> None:  # noqa: N802
        self.toolTip = str(tip)

    def setObjectName(self, name: str) -> None:  # noqa: N802
        self.objectName = str(name)

    def setWordWrap(self, flag: bool) -> None:  # noqa: N802
        self.word_wrap = bool(flag)

    def setStyleSheet(self, css: str) -> None:  # noqa: N802
        self.stylesheet = str(css)

    def setContentsMargins(self, *args: int) -> None:  # noqa: N802
        self.margins = args

    def setMinimumHeight(self, h: int) -> None:  # noqa: N802
        self.min_height = int(h)

    def setMaximumHeight(self, h: int) -> None:  # noqa: N802
        self.max_height = int(h)

    def setSizePolicy(self, h: Any, v: Any) -> None:  # noqa: N802
        self.size_policy = (h, v)

    def setVisible(self, flag: bool) -> None:  # noqa: N802
        self.visible = bool(flag)

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)

    def setTextFormat(self, _fmt: Any) -> None:  # noqa: N802
        pass

    def font(self) -> Any:
        return object()

    def width(self) -> int:
        return 232

    def updateGeometry(self) -> None:  # noqa: N802
        pass

    def layout(self) -> Any:
        return None


class _FakeRect:
    def __init__(self, x: int, y: int, w: int, h: int) -> None:
        self.x, self.y, self.w, self.h = x, y, w, h

    def height(self) -> int:
        return self.h


# ---------------------------------------------------------------------------
# 1. Run #16 P2-1 & Opus #130 P3-2: case_qc_dashboard.py
# ---------------------------------------------------------------------------
def test_p2_1_qc_reason_dedup_and_hyphenated_f06_guard() -> None:
    from ivn.bone_quality import reject_quantitative_density
    from ImplantVNLib.ui import case_qc_dashboard as qcd

    # Canonical enum label stays untouched for v2_106 and audit tooltips
    raw = qcd.QC_REASON_LABELS_VI["DICOM_GV_UNCALIBRATED_LABELED"]
    assert raw == "Ảnh CBCT gắn nhãn giá trị xám chưa hiệu chuẩn đúng chuẩn F06"

    clean = qcd.format_clinician_qc_text(raw)
    assert clean == "Ảnh CBCT đã gắn nhãn giá trị xám chưa hiệu chuẩn"
    assert "F06" not in clean
    assert clean.lower().count("giá trị xám") == 1
    assert clean.lower().count("chưa hiệu chuẩn") == 1
    reject_quantitative_density(clean)

    # Opus #130 P3-2: hyphenated / identifier-attached F06 tokens are NOT mangled
    assert qcd.format_clinician_qc_text("Mã F06-B") == "Mã F06-B"
    assert qcd.format_clinician_qc_text("Nhóm A-F06") == "Nhóm A-F06"
    assert qcd.format_clinician_qc_text("F06_BLOCKED") == "F06_BLOCKED"
    assert qcd.format_clinician_qc_text("XF06") == "XF06"

    # Standalone / parenthesized F06 tokens are still sanitized
    assert "F06" not in qcd.format_clinician_qc_text("Quy tắc F06.")
    assert "F06" not in qcd.format_clinician_qc_text("Cảnh báo (F06)")


def test_p2_1_card_label_min_height_uses_qrect_and_24px_headroom() -> None:
    from ImplantVNLib.ui import case_qc_dashboard as qcd

    seen_calls: List[tuple] = []

    class _RectFM:
        def __init__(self, _font: Any) -> None:
            pass

        def boundingRect(self, *args: Any) -> _FakeRect:  # noqa: N802
            seen_calls.append(args)
            if len(args) == 3 and isinstance(args[0], _FakeRect):
                return _FakeRect(0, 0, args[0].w, 54)  # 3 lines * 18 px
            raise TypeError("unexpected overload")

    dash = object.__new__(qcd.StudioCaseQcDashboard)
    dash._qt = NS(Qt=NS(TextWordWrap=1), QFontMetrics=_RectFM, QRect=_FakeRect)
    lbl = _FakeWidget()
    h = dash._compute_card_label_min_height(lbl, "Dòng 1\nDòng 2\nDòng 3", avail_w=220)
    assert len(seen_calls) == 1
    assert isinstance(seen_calls[0][0], _FakeRect)
    assert seen_calls[0][0].w == 220
    assert seen_calls[0][0].h == 10000
    assert h == 54 + 24  # 4+4 margins + 4+4 css padding + 8 safety headroom

    # Graceful fallback to 6-arg overload when QRect is unavailable
    fallback_calls: List[tuple] = []

    class _SixArgFM:
        def __init__(self, _font: Any) -> None:
            pass

        def boundingRect(self, x: int, y: int, w: int, h: int, flags: int, text: str) -> _FakeRect:  # noqa: N802
            fallback_calls.append((x, y, w, h, flags, text))
            return _FakeRect(0, 0, w, 50)

    dash._qt = NS(Qt=NS(TextWordWrap=1), QFontMetrics=_SixArgFM)
    assert dash._compute_card_label_min_height(lbl, "Nội dung ba dòng", avail_w=220) == 50 + 24
    assert fallback_calls[0][:4] == (0, 0, 220, 10000)


# ---------------------------------------------------------------------------
# 2. Run #16 P2-2: main_shell.py Audit-mode concise step titles
# ---------------------------------------------------------------------------
def test_p2_2_audit_step_buttons_concise_without_ellipsis() -> None:
    from ImplantVNLib.logic.workflow_gate import STEPS
    from ImplantVNLib.ui import main_shell as ms

    for step in STEPS:
        st_locked = NS(
            index=step.index,
            title_vi=step.title_vi,
            state_label_vi="Bị khóa",
            provenance_badge="draft_ai",
        )
        txt, tip = ms._format_audit_step_button_text(st_locked, available=False)
        assert txt.startswith(f"🔒 {step.index}. ")
        assert txt.endswith("[Khóa]")
        assert "…" not in txt, (step.index, txt)
        assert len(txt) <= 42, (step.index, txt, len(txt))
        assert step.title_vi in tip
        assert "draft_ai" in tip

    # Unknown long non-canonical titles keep word-boundary truncation fallback
    custom = NS(
        index=7,
        title_vi="Một tiêu đề tùy chỉnh rất dài cho bước kiểm định nội bộ",
        state_label_vi="Bị khóa",
        provenance_badge="draft_ai",
    )
    txt_c, tip_c = ms._format_audit_step_button_text(custom, available=False)
    assert "…" in txt_c
    assert len(txt_c) <= 42
    assert custom.title_vi in tip_c


# ---------------------------------------------------------------------------
# 3. Run #16 P2-3: draft_ai / vector LPS / DrillProtocolPanel <=4 lines
# ---------------------------------------------------------------------------
def test_p2_3_primary_stability_and_sinus_localize_draft_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.ui import implant_edit as ie
    from ImplantVNLib.ui import sinus_panel as sp

    cleaned = ie._humanize_primary_stability_text(
        "QC độ ổn định sơ khởi: PASS · ESTIMATED · draft_ai · nguồn bsr_observed · "
        "Chế độ: một trụ đơn lẻ (single_unsplinted) · PARAFUNCTION_CONTRAINDICATION"
    )
    assert "draft_ai" not in cleaned
    assert "bản nháp chưa duyệt" in cleaned
    assert "PASS" in cleaned
    assert "PARAFUNCTION_CONTRAINDICATION" in cleaned

    sinus_src = (_EXT / "ImplantVNLib" / "ui" / "sinus_panel.py").read_text(encoding="utf-8")
    assert "ESTIMATED · draft_ai). Bề dày thành xương ngoài" not in sinus_src
    assert "ESTIMATED · bản nháp chưa duyệt). Bề dày thành xương ngoài" in sinus_src

    panel = object.__new__(sp.SinusPanel)
    panel._window_status = _FakeWidget()
    panel._set_lateral_window_qc_error("MISSING_CERTIFIED_FLOOR")
    assert "draft_ai" not in panel._window_status.text
    assert "bản nháp chưa duyệt" in panel._window_status.text
    assert "draft_ai" in panel._window_status.toolTip

    # run_lateral_window_qc localizes visible label while keeping raw tooltip
    panel._active = True
    panel.refresh = lambda: None
    panel._clear_lateral_window_qc = lambda *_a, **_kw: None
    panel._implant = lambda: object()
    panel._get_pathway = lambda: "maxilla"
    panel._certified_lateral_floor_point = lambda: (0.0, 0.0, 0.0)
    panel._window_width = NS(text="10")
    panel._window_height = NS(text="8")
    panel._window_corner_radius = NS(text="2")
    panel._window_wall_thickness = NS(text="1.5")
    panel._field_text = lambda w: w.text
    panel._points = {"window_center": object()}
    panel._lateral_window_qc_preset_path = None
    panel._reveal_window_status = lambda: None
    monkeypatch.setattr(sp.sinus_step, "point_node_to_lps", lambda _n: (1.0, 2.0, 3.0))
    monkeypatch.setattr(
        sp.lateral_sinus_window_step,
        "evaluate_draft_lateral_sinus_window_qc",
        lambda *_a, **_kw: {"qc": {"review_mode": "draft_ai"}, "diagnostics": {"status": "UNKNOWN"}},
    )
    monkeypatch.setattr(
        sp.lateral_sinus_window_step,
        "format_lateral_sinus_window_qc_status",
        lambda _b: "QC cửa sổ mở xoang bên: UNKNOWN · ESTIMATED · draft_ai · cần bác sĩ xác nhận",
    )
    panel.run_lateral_window_qc()
    assert "draft_ai" not in panel._window_status.text
    assert "bản nháp chưa duyệt" in panel._window_status.text
    assert "draft_ai" in panel._window_status.toolTip
    assert panel.last_lateral_window_qc == {"review_mode": "draft_ai"}


def test_p2_3_guide_insertion_and_drill_protocol_compact_status() -> None:
    from ImplantVNLib.ui import drill_protocol_panel as dpp
    from ImplantVNLib.ui import guide_export_panel as gep

    panel = object.__new__(gep.GuideExportPanel)
    panel._insertion_timer = NS(stop=lambda: None)
    panel._clear_insertion_busy_status = lambda: None
    panel._revision = 1
    panel._export_key = lambda: ("k", 1)
    panel._sync_undercut_heatmap = lambda: None
    panel._input_changed = lambda: None
    panel._clear_undercut_heatmap = lambda: None
    panel._reset = lambda: None
    panel.insertion_status = _FakeWidget()
    fut: Future = Future()
    check = NS(
        passed=True,
        fraction=0.01,
        undercut_area_mm2=1.0,
        region_area_mm2=100.0,
        max_fraction=0.05,
        direction=(0.1, 0.2, -0.97468),
    )
    fut.set_result(NS(check=check, sleeve_diagnostic=None, undercut_scalars=None))
    panel._insertion_job = (fut, 1, ("k", 1))
    panel._finish_insertion()
    assert "di chuột xem tọa độ trục hướng lắp" in panel.insertion_status.text
    assert "vector LPS" not in panel.insertion_status.text
    assert "LPS (đơn vị): (0.10000, 0.20000, -0.97468)" in panel.insertion_status.toolTip

    # DrillProtocolPanel compact formatter keeps <=4 crisp lines + inline warning + full tooltip
    full_qc = (
        "QC trình tự khoan: PASS · ESTIMATED · bản nháp chưa duyệt · ΔØ lớn nhất 0.50 mm · "
        "Giả định: RPM 800 & tưới nguội (không đo) · khe ống–mũi chỉ kiểm va chạm, "
        "CHƯA kiểm dẫn hướng (thiếu Ø thân/khoá mũi)"
    )
    txt, tip = dpp._format_compact_drill_status(
        "ESTIMATED · Bộ khoan mô phỏng · Implant mô phỏng · Ống dẫn mô phỏng",
        "dữ liệu tổng hợp mô phỏng",
        full_qc,
        NS(max_diameter_step_jump_mm_measured=0.5, final_diameter_mm=3.0),
        {"overall_status": "PASS"},
        NS(nominal_rpm=800.0),
    )
    lines = txt.splitlines()
    assert len(lines) <= 4
    assert all(len(ln) <= 48 for ln in lines), lines
    assert "draft_ai" not in txt
    assert "QC trình tự khoan: PASS" in txt
    assert "Giả định RPM 800 & tưới nguội (chưa đo)" in txt
    assert "CHƯA kiểm dẫn hướng" in txt
    assert full_qc in tip

    # UNKNOWN fallback stays compact
    u_txt, u_tip = dpp._format_compact_drill_status(
        "ESTIMATED · Kit", "dữ liệu tổng hợp mô phỏng", "QC trình tự khoan: UNKNOWN", None, None, None
    )
    assert len(u_txt.splitlines()) == 2
    assert "QC trình tự khoan: UNKNOWN" in u_txt
    assert "QC trình tự khoan: UNKNOWN" in u_tip


# ---------------------------------------------------------------------------
# 4. Opus #130 P3-1 & P3-3: opposing node name preservation & preview stage gen
# ---------------------------------------------------------------------------
def test_p3_1_ghost_opposing_preserves_name_and_removes_legend_attr() -> None:
    from ImplantVNLib.ui import multi_implant_panel as mip

    calls: List[tuple] = []

    class _Disp:
        def __init__(self) -> None:
            self.opacity = 1.0
            self.color = (1.0, 1.0, 1.0)
            self.repr = 2
            self.bf = False

        def GetOpacity(self) -> float:  # noqa: N802
            return self.opacity

        def SetOpacity(self, v: float) -> None:  # noqa: N802
            self.opacity = float(v)

        def GetColor(self) -> tuple:  # noqa: N802
            return self.color

        def SetColor(self, r: float, g: float, b: float) -> None:  # noqa: N802
            self.color = (float(r), float(g), float(b))

        def GetRepresentation(self) -> int:  # noqa: N802
            return self.repr

        def SetRepresentation(self, v: int) -> None:  # noqa: N802
            self.repr = int(v)

        def GetBackfaceCulling(self) -> bool:  # noqa: N802
            return self.bf

        def SetBackfaceCulling(self, v: bool) -> None:  # noqa: N802
            self.bf = bool(v)

    class _Opposing:
        def __init__(self, name: str) -> None:
            self.name = name
            self.attrs: Dict[str, str] = {}
            self.disp = _Disp()

        def GetScene(self) -> Any:  # noqa: N802
            return object()

        def GetDisplayNode(self) -> _Disp:  # noqa: N802
            return self.disp

        def GetName(self) -> str:  # noqa: N802
            return self.name

        def SetName(self, name: str) -> None:  # noqa: N802
            calls.append(("SetName", name))
            self.name = str(name)

        def SetAttribute(self, k: str, v: str) -> None:  # noqa: N802
            calls.append(("SetAttribute", k, v))
            self.attrs[k] = str(v)

        def RemoveAttribute(self, k: str) -> None:  # noqa: N802
            calls.append(("RemoveAttribute", k))
            self.attrs.pop(k, None)

    opp = _Opposing("IOS_HamDoi_Goc")
    mp = object.__new__(mip.MultiImplantPanel)
    mp.session = None
    mp.nodes = {"opposing": NS(currentNode=lambda: opp)}

    mp._ghost_opposing_node()
    assert opp.name == "IOS_HamDoi_Goc"
    assert not any(c[0] == "SetName" for c in calls)
    assert opp.attrs["ImplantVN.LegendVi"] == "Bao giới hạn hàm đối (NHÁP)"
    assert opp.disp.repr == 1

    mp._restore_opposing_node()
    assert opp.name == "IOS_HamDoi_Goc"
    assert "ImplantVN.LegendVi" not in opp.attrs
    assert ("RemoveAttribute", "ImplantVN.LegendVi") in calls
    assert opp.disp.repr == 2
    assert opp.disp.opacity == pytest.approx(1.0)


def test_p3_3_preview_stage_generation_blocks_stale_worker_overwrite(tmp_path: Path) -> None:
    from threading import Lock
    from ImplantVNLib.ui import guide_export_panel as gep

    panel = object.__new__(gep.GuideExportPanel)
    panel._preview_stage_lock = Lock()
    panel._preview_stage_gen = 0
    panel._preview_stage_text = ""
    panel._preview_stage_shown = ""
    panel._preview_timer = NS(stop=lambda: None)
    panel._preview_future = None
    panel._preview_dir = None
    panel.preview_node = None
    panel._restore_step6_drafts_for_preview = lambda: None
    panel._clear_sleeve_fit_qc = lambda: None
    panel._clear_print_support_qc = lambda: None
    panel._clear_extended_qc = lambda: None

    # Preview 1 starts at gen=1
    panel._clear_preview()
    gen1 = panel._preview_stage_gen
    panel._set_preview_stage("stage-1", gen=gen1)
    assert panel._get_preview_stage() == "stage-1"

    # Cancel / restart -> Preview 2 starts at gen=2
    panel._clear_preview()
    gen2 = panel._preview_stage_gen
    assert gen2 > gen1
    assert panel._get_preview_stage() == ""
    panel._set_preview_stage("stage-2", gen=gen2)
    assert panel._get_preview_stage() == "stage-2"

    # Late write from cancelled worker 1 must be ignored
    panel._set_preview_stage("stale-from-worker-1", gen=gen1)
    assert panel._get_preview_stage() == "stage-2"

    # Live worker 2 write still applies
    panel._set_preview_stage("stage-2-updated", gen=gen2)
    assert panel._get_preview_stage() == "stage-2-updated"

    # Worker entry point forwards preview_stage_gen so stale worker cannot clobber stage
    panel._run_preview = lambda *_a, **_kw: NS(metadata={})
    panel._compute_sleeve_qc_worker = lambda *_a, **_kw: None
    panel._compute_extended_guide_qc_worker = lambda *_a, **_kw: {}
    panel._run_preview_with_extended_qc(
        NS(extra_plans=()),
        object(),
        (),
        tmp_path,
        0.5,
        0.05,
        preview_stage_gen=gen1,
    )
    assert panel._get_preview_stage() == "stage-2-updated"
