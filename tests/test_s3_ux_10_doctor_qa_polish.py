"""Focused unit tests for S3-UX-10 (Opus #121/#120 follow-ups + Doctor-QA Run #12 polish)."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import replace
import logging
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, Callable, List, Tuple
from unittest.mock import Mock

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_EXT = _ROOT / "slicer" / "ImplantVN"
if str(_EXT) not in sys.path:
    sys.path.insert(0, str(_EXT))


class _FakeWidget:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.tooltip = ""
        self.styleSheet = ""
        self.visible = True
        self.enabled = True
        self.collapsed = True
        self.minimum_height = 0
        self.checked = False
        self.signals_blocked = False
        self.current_cell = (-1, -1)
        self.set_text_calls: List[str] = []

    def setText(self, val: str) -> None:  # noqa: N802
        self.text = str(val)
        self.set_text_calls.append(self.text)

    def setToolTip(self, val: str) -> None:  # noqa: N802
        self.tooltip = str(val)

    def setStyleSheet(self, val: str) -> None:  # noqa: N802
        self.styleSheet = str(val)

    def setVisible(self, flag: bool) -> None:  # noqa: N802
        self.visible = bool(flag)

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)

    def setMinimumHeight(self, px: int) -> None:  # noqa: N802
        self.minimum_height = int(px)

    def blockSignals(self, flag: bool) -> None:  # noqa: N802
        self.signals_blocked = bool(flag)

    def setCurrentCell(self, r: int, c: int) -> None:  # noqa: N802
        self.current_cell = (r, c)


# ---------------------------------------------------------------------------
# 1. Opus #121 P2-1 — Pin Export Footprint Span to Preview Span
# ---------------------------------------------------------------------------
def test_p2_1_pin_export_span_to_preview_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from ImplantVNLib.ui import guide_export_panel as gep

    monkeypatch.setattr(gep.GuideExportPanel, "_teeth_and_jaw", staticmethod(lambda _b, _p: (np.zeros((10, 3)), "lower")))
    plan = NS(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, -1.0), diameter_mm=4.0, length_mm=10.0)
    mesh = (np.zeros((3, 3)), np.array([[0, 1, 2]]))
    bundle = NS(pathway="mandible")

    # Preview falls back from (16.0, 8.5) to (14.0, 7.0) and reports the chosen span
    prev_calls: List[Tuple[float, float]] = []

    def fake_preview_run(_v, _f, *, site_params, output_dir, **_kw):
        prev_calls.append((site_params.arch_margin_mm, site_params.band_half_width_mm))
        if site_params.arch_margin_mm == 16.0:
            raise gep.GuidePipelineError("too wide at 16mm")
        return NS(stl_path=None, metadata_path=None, metadata={"site_params": {"arch_margin_mm": 14.0, "band_half_width_mm": 7.0}})

    monkeypatch.setattr(gep, "run_guide_from_pose", fake_preview_run)
    selected: list = []
    res = gep.GuideExportPanel._run_from_pose(
        bundle, plan, mesh, tmp_path / "prev", 0.5, 0.001, gep.PREVIEW_SPACING_MM,
        selected_site_params_out=selected,
    )
    assert res is not None
    assert prev_calls == [(16.0, 8.5), (14.0, 7.0)]
    assert len(selected) == 1
    assert (selected[0].arch_margin_mm, selected[0].band_half_width_mm) == (14.0, 7.0)
    assert gep._format_footprint_span_line(selected[0]) == "Biên độ máng: ±14.0 / ±7.0 mm"

    # Publish with pinned (14.0, 7.0) MUST NOT narrow to (13.0, 8.0) or default; must fail closed in Vietnamese
    pub_calls: List[Tuple[float, float]] = []

    def fake_publish_fail(_v, _f, *, site_params, output_dir, **_kw):
        pub_calls.append((site_params.arch_margin_mm, site_params.band_half_width_mm))
        raise gep.GuidePipelineError("fine mesh collision at 14mm")

    monkeypatch.setattr(gep, "run_guide_from_pose", fake_publish_fail)
    with pytest.raises(gep.GuidePipelineError, match=r"Biên độ máng: ±14\.0 / ±7\.0 mm.*không tự thu hẹp"):
        gep.GuideExportPanel._run_from_pose(
            bundle, plan, mesh, tmp_path / "pub", 0.5, 0.001, 0.23,
            publish=True, pinned_site_params=selected[0],
        )
    assert pub_calls == [(14.0, 7.0)]

    # Publish without prior preview keeps deterministic candidate retry
    noprev_calls: List[Tuple[float, float]] = []

    def fake_publish_noprev(_v, _f, *, site_params, output_dir, **_kw):
        noprev_calls.append((site_params.arch_margin_mm, site_params.band_half_width_mm))
        if len(noprev_calls) < 2:
            raise gep.GuidePipelineError("16mm failed")
        return NS(stl_path=None, metadata_path=None, metadata={})

    monkeypatch.setattr(gep, "run_guide_from_pose", fake_publish_noprev)
    gep.GuideExportPanel._run_from_pose(
        bundle, plan, mesh, tmp_path / "pub_noprev", 0.5, 0.001, 0.23, publish=True,
    )
    assert noprev_calls == [(16.0, 8.5), (14.0, 7.0)]

    # _clear_preview clears _preview_site_params immediately; _pinned_preview_site_params checks key match
    panel = object.__new__(gep.GuideExportPanel)
    panel._preview_timer = NS(stop=lambda: None)
    panel._preview_future = None
    panel._preview_dir = None
    panel.preview_node = None
    panel.last_preview = NS()
    panel._preview_inputs = ("key", 1)
    panel._preview_site_params = selected[0]
    panel._preview_key = lambda: ("key", 1)
    panel._restore_step6_drafts_for_preview = lambda: None
    panel._clear_sleeve_fit_qc = lambda **_kw: None
    panel._clear_print_support_qc = lambda **_kw: None
    panel._clear_extended_qc = lambda **_kw: None
    assert panel._pinned_preview_site_params() is selected[0]
    panel._preview_key = lambda: ("key", 2)
    assert panel._pinned_preview_site_params() is None
    panel._clear_preview()
    assert panel._preview_site_params is None


def test_p2_1_finish_preview_records_span_and_status(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.ui import guide_export_panel as gep
    from ImplantVNLib.logic import prosthetic_step

    chosen = replace(gep.default_arch_site_params(), arch_margin_mm=16.0, band_half_width_mm=8.5)
    fake_node = NS(SetAttribute=lambda *_a: None, SetSaveWithScene=lambda *_a: None)
    monkeypatch.setattr(prosthetic_step, "publish_mesh", lambda *_a, **_kw: fake_node)

    panel = object.__new__(gep.GuideExportPanel)
    fut: Future = Future()
    guide_res = NS(guide=NS(body=NS(vertices=np.zeros((3, 3)), faces=np.array([[0, 1, 2]]))), metadata={"site_params": {"arch_margin_mm": 16.0, "band_half_width_mm": 8.5}})
    fut.set_result(gep._GuideWorkerPayload(result=guide_res, selected_site_params=chosen))
    panel._preview_future = fut
    panel._preview_timer = NS(stop=lambda: None)
    panel._preview_inputs = ("k", 1)
    panel._preview_key = lambda: ("k", 1)
    panel._preview_site_params = None
    panel.session = NS(layers=NS(mode="clinician"), current_real_pose=lambda: None)
    panel._processing_flags = lambda: (False, False)
    panel._option_lines = lambda _m: []
    panel._hide_step6_drafts_for_preview = lambda: None
    panel._clear_preview = lambda: None
    panel._apply_sleeve_fit_qc_outcome = lambda *_a, **_kw: None
    panel._clear_print_support_qc = lambda **_kw: None
    panel._apply_extended_qc_outcomes = lambda *_a, **_kw: None
    panel.refresh = lambda: None
    panel.on_change = None
    panel.on_preview_published = None
    panel.status = _FakeWidget()

    monkeypatch.setattr(gep, "approval_required", lambda _s: False)
    monkeypatch.setattr(gep, "is_clinic_case", lambda _s: False)
    panel._finish_preview()

    assert panel._preview_site_params == chosen
    assert "Biên độ máng: ±16.0 / ±8.5 mm" in panel.status.text


# ---------------------------------------------------------------------------
# 2. Opus #121 P3-1 — Per-Mapper Polygon Offset & Debug Logging (No Bare Pass)
# ---------------------------------------------------------------------------
def test_p3_1_undercut_heatmap_uses_per_mapper_offset_and_logs_errors(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from ImplantVNLib.logic import guide_export_step as ges

    src = Path(ges.__file__).read_text(encoding="utf-8")
    assert "vtkMapper.SetResolveCoincidentTopologyToPolygonOffset" not in src
    assert "except Exception:  # noqa: BLE001 - optional in headless stubs" not in src

    calls: List[Tuple[str, Tuple[float, ...]]] = []

    class _FakeMapper:
        def SetRelativeCoincidentTopologyPolygonOffsetParameters(self, factor: float, units: float) -> None:  # noqa: N802
            calls.append(("rel", (factor, units)))

        def SetResolveCoincidentTopologyToPolygonOffset(self) -> None:  # noqa: N802
            calls.append(("global_forbidden", ()))

    shared_mapper = _FakeMapper()
    actor = NS(GetMapper=lambda: shared_mapper)
    dm = NS(GetActorByID=lambda disp_id: actor if disp_id == "disp_1" else None)
    view = NS(displayableManagerByClassName=lambda cls_name: dm if cls_name == "vtkMRMLModelDisplayableManager" else None)
    w3 = NS(threeDView=lambda: view)
    lm = NS(threeDViewCount=lambda: 1, threeDWidget=lambda _i: w3)

    disp = NS(
        GetID=lambda: "disp_1",
        GetMapper=lambda: shared_mapper,
        SetAndObserveColorNodeID=lambda _id: None,
        SetScalarVisibility=lambda _v: None,
        SetActiveScalarName=lambda _n: None,
        SetActiveScalar=lambda *_a: None,
        SetScalarRangeFlag=lambda _f: None,
        UseManualScalarRange=1,
        SetScalarRange=lambda *_a: None,
        SetOpacity=lambda _o: None,
    )
    assert ges._apply_per_mapper_polygon_offset(disp, factor=-1.0, units=-1.0) == 1
    assert calls == [("rel", (-1.0, -1.0))]

    # Failure in slicer lookup logs at DEBUG instead of silent pass
    bad_slicer = NS(app=NS(layoutManager=lambda: (_ for _ in ()).throw(RuntimeError("no lm"))))
    monkeypatch.setitem(sys.modules, "slicer", bad_slicer)
    disp_no_mapper = NS(GetID=lambda: "disp_2")
    with caplog.at_level(logging.DEBUG, logger=ges.__name__):
        assert ges._apply_per_mapper_polygon_offset(disp_no_mapper) == 0
    assert any("per_mapper" in r.message or "mapper lookup skipped" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# 3. Opus #121 P3-2 & Opus #120 P3-1 — Comments in ivn/guide_pipeline.py
# ---------------------------------------------------------------------------
def test_p3_2_and_perf17_p3_1_guide_pipeline_comments() -> None:
    src = (_ROOT / "ivn" / "guide_pipeline.py").read_text(encoding="utf-8")
    assert "ưu tiên native_bvh nếu có" in src
    assert "giữ tối đa apical_margin_mm trên nắp" in src
    assert "giữ tối thiểu apical_margin_mm trên nắp" not in src


# ---------------------------------------------------------------------------
# 4. Run #12 P2-1 — Reslice Checkbox Width & MultiImplant Drawers / Assumptions
# ---------------------------------------------------------------------------
def test_run12_p2_1_reslice_checkbox_and_multi_implant_assumptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import multi_implant_panel as mip

    rmp_src = (_EXT / "ImplantVNLib" / "ui" / "reslice_measure_panel.py").read_text(encoding="utf-8")
    assert '"Bám theo trục implant (gần–xa / ngoài–trong)"' in rmp_src
    assert 'setToolTip("Bám theo implant (gần–xa, ngoài–trong, ngang trục)")' in rmp_src

    mip_src = (_EXT / "ImplantVNLib" / "ui" / "multi_implant_panel.py").read_text(encoding="utf-8")
    assert "min-height: 24px" in mip_src
    assert "_style_collapsible_drawer(group)" in mip_src
    assert "_style_collapsible_drawer(self.bridge_box)" in mip_src
    assert '"Chi tiết giả định"' in mip_src

    full = (
        "QC mào xương: FAIL · ESTIMATED\n"
        "• Độ chìm bệ: 0.20 mm\n"
        "Giả định:\n"
        "• trụ ngang xương\n"
        "• chưa đo răng kế"
    )
    head, tail = mip._split_assumptions_vi(full)
    assert head == "QC mào xương: FAIL · ESTIMATED\n• Độ chìm bệ: 0.20 mm"
    assert tail == "• trụ ngang xương\n• chưa đo răng kế"
    assert mip._split_assumptions_vi("QC gai nướu: PASS") == ("QC gai nướu: PASS", "")

    # _publish_papilla splits assumptions into collapsed sub-drawer; _cancel_papilla hides/collapses it
    panel = object.__new__(mip.MultiImplantPanel)
    panel._papilla_cancel = None
    panel._papilla_prev_label_text = None
    panel.papilla_label = _FakeWidget()
    panel.papilla_assumptions_box = _FakeWidget()
    panel.papilla_assumptions_box.collapsed = True
    panel.papilla_assumptions_box.visible = False
    panel.papilla_assumptions_label = _FakeWidget()
    panel.session = NS(gate=NS(graph=None))
    panel._stop_timer_if_idle = lambda: None
    pf: Future = Future()
    pf.set_result({"status": "FAIL"})
    panel._papilla_future = pf
    monkeypatch.setattr(mip.papilla_step, "attach_papilla_platform_qc_diagnostics", lambda b, **_kw: b)
    monkeypatch.setattr(mip.papilla_step, "format_papilla_platform_qc_status", lambda _b, **_kw: full)
    panel._publish_papilla()
    assert "Giả định:" not in panel.papilla_label.text
    assert panel.papilla_assumptions_box.visible is True
    assert panel.papilla_assumptions_box.collapsed is True
    assert "trụ ngang xương" in panel.papilla_assumptions_label.text
    panel._cancel_papilla()
    assert panel.papilla_assumptions_box.visible is False
    assert panel.papilla_assumptions_label.text == ""


# ---------------------------------------------------------------------------
# 5. Run #12 P2-2 — Step 3 Camera Framing & Smaller Sinus Fiducial Pills
# ---------------------------------------------------------------------------
def test_run12_p2_2_sinus_scale_and_step3_camera_framing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import main_shell as ms
    from ImplantVNLib.ui import sinus_panel as sp

    assert sp.SINUS_POINT_TEXT_SCALE == pytest.approx(1.65)
    glyph_calls: List[float] = []
    bg_op_calls: List[float] = []
    tp = NS(
        SetColor=lambda *_a: None,
        SetBold=lambda _v: None,
        SetShadow=lambda _v: None,
        SetShadowOffset=lambda *_a: None,
        SetBackgroundColor=lambda *_a: None,
        SetBackgroundOpacity=lambda v: bg_op_calls.append(float(v)),
    )
    dn = NS(
        SetGlyphScale=lambda v: glyph_calls.append(float(v)),
        SetSelectedColor=lambda *_a: None,
        GetTextProperty=lambda: tp,
        Modified=lambda: None,
    )
    sp._apply_high_contrast_fiducial_text(dn)
    assert glyph_calls == [1.5]
    assert bg_op_calls == [0.45]

    # SinusPanel._apply_sinus_result triggers on_result_applied safely
    applied: List[Any] = []
    spanel = object.__new__(sp.SinusPanel)
    spanel._status = _FakeWidget()
    spanel._notify_sinus_change = lambda: None
    spanel.on_result_applied = lambda r: applied.append(r)
    monkeypatch.setattr(sp.sinus_step, "create_sinus_preview", lambda _r: object())
    monkeypatch.setattr(sp.sinus_step, "accepted_sinus_labelmap", lambda _r: object())
    fake_res = NS(display_lines=lambda: ["RBH UNKNOWN"], lift=None, lift_graft=None)
    spanel._apply_sinus_result(fake_res, seed=(0.0, 0.0, 0.0), site=None, implant_present=False, simulate=False, volume_node=object())
    assert applied == [fake_res]

    # main_shell._focus_3d_camera_on_step3_roi prefers sinus_panel._preview bounds on maxilla
    cam_calls: List[Tuple[str, Tuple[float, ...]]] = []
    cam = NS(
        SetFocalPoint=lambda *a: cam_calls.append(("focal", tuple(a))),
        SetPosition=lambda *a: cam_calls.append(("pos", tuple(a))),
        SetViewUp=lambda *a: cam_calls.append(("up", tuple(a))),
    )
    ren = NS(GetActiveCamera=lambda: cam, ResetCameraClippingRange=lambda: None, ResetCamera=lambda: None)
    view = NS(renderWindow=lambda: NS(GetRenderers=lambda: NS(GetFirstRenderer=lambda: ren)), forceRender=lambda: None)
    fake_slicer = NS(app=NS(layoutManager=lambda: NS(threeDWidget=lambda _i: NS(threeDView=lambda: view))))
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)

    def _sinus_bounds(out):
        out[:] = [10.0, 26.0, 0.0, 20.0, 5.0, 21.0]

    shell = object.__new__(ms.ImplantVNShellView)
    shell.session = NS(demo_bundle=NS(pathway="maxilla"), demo_scene=NS(segmentation_node=None))
    shell.sinus_panel = NS(_preview=NS(GetRASBounds=_sinus_bounds), _lift_preview=None, _graft_preview=None)
    assert shell._focus_3d_camera_on_step3_roi() is True
    focal = dict(cam_calls)["focal"]
    pos = dict(cam_calls)["pos"]
    assert focal == pytest.approx((18.0, 10.0, 13.0))
    dist = float(np.linalg.norm(np.array(pos) - np.array(focal)))
    assert dist == pytest.approx(0.85 * 32.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 6. Run #12 P2-3 — Pure Chairside Vietnamese Headings (Codes Moved to Tooltips)
# ---------------------------------------------------------------------------
def test_run12_p2_3_clean_chairside_vietnamese_headings() -> None:
    from ImplantVNLib.logic import workflow_gate as wg
    from ImplantVNLib.ui import studio_chrome as sc

    step8 = next(s for s in wg.STEPS if s.index == 8)
    assert "(I017)" not in step8.title_vi
    assert "(I017)" not in step8.gate_note_vi

    rsp_src = (_EXT / "ImplantVNLib" / "ui" / "real_seed_panel.py").read_text(encoding="utf-8")
    assert 'QGroupBox("Vị trí implant ban đầu")' in rsp_src
    assert 'QPushButton("Xác nhận vị trí ban đầu")' in rsp_src
    assert "(L8)" not in rsp_src

    ms_src = (_EXT / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    assert 'qt.QLabel(f"Bước {step.index}: {step.title_vi}")' in ms_src
    assert "Mã kiểm định:" in ms_src

    ie_src = (_EXT / "ImplantVNLib" / "ui" / "implant_edit.py").read_text(encoding="utf-8")
    assert "ở Bước 5 (L8)" not in ie_src

    cp_src = (_EXT / "ImplantVNLib" / "ui" / "chairside_panel.py").read_text(encoding="utf-8")
    assert '"Dùng vị trí này làm vị trí ban đầu"' in cp_src
    assert '"Dùng vị trí này làm mốc L8"' not in cp_src
    assert "processEvents" not in cp_src.split("def _open_drill_protocol_impl")[1].split("def go(")[0]

    assert "(CS-2)" not in sc.format_hud_status(None)
    fake_session = NS(
        demo_bundle=object(),
        layers=NS(mode="clinician"),
        current_step=3,
        demo_mode=True,
        gate=NS(step_status=lambda _i: NS(state="draft_ai")),
        is_clinic_case=lambda: False,
    )
    hud = sc.format_hud_status(fake_session, pdf_state=None)
    assert "PDF: Khóa" in hud
    assert "(CS-2)" not in hud


# ---------------------------------------------------------------------------
# 7. Run #12 P2-4 — Read-Only Teeth Cache & Deferred Drill Collar Preview
# ---------------------------------------------------------------------------
def test_run12_p2_4_teeth_target_cache_safety_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.logic import reg_step

    reg_step.clear_teeth_target_cache()
    calls: List[bool] = []

    def fake_extract(arr, _aff, *, bone_mask=None, **_kw):
        calls.append(bone_mask is not None)
        pts = np.array([[float(arr.sum()), 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)
        nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return pts, nrm, {"count": int(arr.sum())}

    monkeypatch.setattr(reg_step.reg_auto, "teeth_surface_from_mask", fake_extract)
    preset = NS(auto={"surface": {"step_mm": 1.0}}, surface_match_radius_mm=2.0)
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1, 1, 1] = True
    bundle = NS(pathway="mandible", masks={"lower_teeth": mask}, volume_affine_lps=np.eye(4), seg_meta={})

    pts1, nrm1, info1 = reg_step.teeth_target_from_bundle(bundle, preset)
    pts2, nrm2, info2 = reg_step.teeth_target_from_bundle(bundle, preset)
    assert len(calls) == 1
    assert pts1.flags.writeable is False
    assert nrm1.flags.writeable is False
    assert pts1 is pts2 and nrm1 is nrm2
    info1["count"] = -999
    assert info2["count"] == 1

    # In-place mutation of writeable mask MUST invalidate cache automatically via digest
    mask[2, 2, 2] = True
    pts3, _, _ = reg_step.teeth_target_from_bundle(bundle, preset)
    assert len(calls) == 2
    assert pts3[0, 0] == pytest.approx(2.0)

    # Clear cache releases entries and forces fresh extract
    reg_step.clear_teeth_target_cache()
    reg_step.teeth_target_from_bundle(bundle, preset)
    assert len(calls) == 3
    reg_step.clear_teeth_target_cache()


def test_run12_p2_4_drill_panel_defer_preview_skips_sync_collar_and_cancels_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import drill_protocol_panel as dpp

    scheduled: List[Tuple[int, Callable[[], Any]]] = []
    preview_calls: List[Tuple[int, int, int, int]] = []

    class _FakeTable(_FakeWidget):
        def setRowCount(self, _n: int) -> None:  # noqa: N802
            pass

        def setColumnCount(self, _n: int) -> None:  # noqa: N802
            pass

        def setHorizontalHeaderLabels(self, _h: Any) -> None:  # noqa: N802
            pass

        def setItem(self, *_a: Any) -> None:  # noqa: N802
            pass

        def setCurrentCell(self, r: int, c: int) -> None:  # noqa: N802
            self.current_cell = (r, c)
            if not self.signals_blocked:
                preview_calls.append((r, c, -1, -1))

    fake_qt = NS(
        QTableWidgetItem=lambda s: s,
        QTimer=NS(singleShot=lambda ms, cb: scheduled.append((ms, cb))),
    )
    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    monkeypatch.setattr(dpp, "build_drilling_sequence", lambda *_a: NS(steps=()))
    monkeypatch.setattr(dpp, "build_drill_protocol_table", lambda _s: {"headers": ["Bước"], "rows": [["1"]], "title": "T", "source": "S"})
    monkeypatch.setattr(dpp, "_apply_compact_drill_headers", lambda *_a: ([], []))
    monkeypatch.setattr(dpp, "_configure_table_for_sidebar", lambda *_a, **_kw: None)
    monkeypatch.setattr(dpp, "evaluate_drilling_sequence_with_preset", lambda *_a, **_kw: (None, None, None))
    monkeypatch.setattr(dpp, "format_drill_sequence_qc_status", lambda *_a: "QC: UNKNOWN")

    panel = object.__new__(dpp.DrillProtocolPanel)
    panel.widget = _FakeWidget()
    panel.table = _FakeTable()
    panel.status = _FakeWidget()
    panel.preview_node = None
    panel.compat_table = None
    panel.compat_detail = None
    panel.compat_status = None
    panel.card_preview_text = None
    panel.card_watermark_label = None
    panel.card_status = None
    panel._preview = lambda r, c, pr, pc: preview_calls.append((r, c, pr, pc))

    panel.refresh(None, None, None, None, opening_direction_lps=(0.0, 0.0, 1.0), defer_preview=True)
    assert preview_calls == []
    assert panel.table.current_cell == (0, 0)
    assert [ms for ms, _ in scheduled] == [0]

    # Deferred tick fires _preview(0, 0, -1, -1)
    scheduled[0][1]()
    assert preview_calls == [(0, 0, -1, -1)]

    # Clearing before tick 0 drops stale deferred preview
    preview_calls.clear()
    scheduled.clear()
    panel.refresh(None, None, None, None, opening_direction_lps=(0.0, 0.0, 1.0), defer_preview=True)
    panel._clear_all("reset", clear_bundles=False)
    scheduled[0][1]()
    assert preview_calls == []


# ---------------------------------------------------------------------------
# 8. S3-UX-10 R2 — Read-only masks, Step 4 cache warm, and editor.pending busy
# ---------------------------------------------------------------------------
def test_r2_attach_segmentation_freezes_masks_and_meta_ro_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    from ImplantVNLib.logic import real_sample as rs
    from ImplantVNLib.logic import reg_step

    monkeypatch.setattr(
        "ImplantVNLib.logic.real_fdi.suggest_edentulous_site",
        lambda *_a, **_kw: {"ok": False, "suggested_fdi": None, "gaps": [], "evidence_vi": "stub"},
    )
    owning = np.zeros((4, 4, 4), dtype=bool)
    owning[1, 1, 1] = True
    backing = np.zeros((8, 4, 4), dtype=np.uint8)
    view = backing[:4]
    view[2, 2, 2] = 1
    bundle = NS(
        case_key="real_lower",
        pathway="mandible",
        frames={},
        volume_affine_lps=np.eye(4),
        masks={},
        seg_meta={},
        fdi_suggestion={},
        locks={},
    )
    out = rs.attach_segmentation(
        bundle,
        {"masks": {"lower_teeth": owning, "mandible": view}, "meta": {"mask_sha256": "deadbeef"}},
    )
    assert out.masks["lower_teeth"] is owning
    assert out.masks["lower_teeth"].flags.writeable is False
    # Non-owning view is copied & frozen so mutating the caller's backing buffer cannot taint it
    assert out.masks["mandible"].flags.writeable is False
    assert not np.shares_memory(out.masks["mandible"], backing)
    backing[2, 2, 2] = 0
    assert int(out.masks["mandible"][2, 2, 2]) == 1
    with pytest.raises(ValueError):
        out.masks["lower_teeth"][0, 0, 0] = True

    # Read-only uint8 source whose .astype(bool, copy=False) yields a writable temp array still hits meta_ro
    temp_bool = out.masks["mandible"].astype(bool, copy=False)
    assert temp_bool.flags.writeable is True
    assert reg_step._mask_cache_digest(temp_bool, "deadbeef", source_writeable=False) == ("meta_ro", "deadbeef")
    assert reg_step._mask_cache_digest(owning, "deadbeef") == ("meta_ro", "deadbeef")

    # propose_auto_registration warms exposed_crowns_only=False cache entry for fast (< 5 ms) main-thread hits
    reg_step.clear_teeth_target_cache()
    extract_modes: List[bool] = []

    def fake_extract(arr, _aff, *, bone_mask=None, **_kw):
        extract_modes.append(bone_mask is not None)
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return pts, nrm, {"count": int(arr.sum())}

    monkeypatch.setattr(reg_step.reg_auto, "teeth_surface_from_mask", fake_extract)
    monkeypatch.setattr(reg_step.reg_auto, "AutoRegConfig", lambda **_kw: NS())
    monkeypatch.setattr(
        reg_step.reg_auto,
        "propose_ios_to_cbct",
        lambda *_a, **_kw: NS(seconds={}, metrics={}),
    )
    bundle.meshes = [NS(vertices_lps=np.zeros((3, 3)), faces=np.array([[0, 1, 2]]))]
    preset = NS(
        auto={"surface": {"step_mm": 1.0}, "config": {}, "triplet_overrides": {}},
        surface_match_radius_mm=2.0,
        registration={},
        stability={},
        triplet={},
    )
    reg_step.propose_auto_registration(bundle, 0, preset)
    assert extract_modes == [True, False]
    t0 = time.perf_counter()
    pts_ro, _, _ = reg_step.teeth_target_from_bundle(bundle, preset, False)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert pts_ro.flags.writeable is False
    assert extract_modes == [True, False]  # zero re-extraction on main thread
    assert dt_ms < 5.0
    reg_step.clear_teeth_target_cache()


def test_r2_editor_pending_keeps_busy_progress_visible_without_cursor_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import main_shell as ms

    cursor_ops: List[str] = []
    bar_vis: List[bool] = []
    repaints: List[int] = []

    class _FakeBar:
        def __init__(self) -> None:
            self.visible = False

        def setVisible(self, flag: bool) -> None:  # noqa: N802
            self.visible = bool(flag)
            bar_vis.append(self.visible)

        def repaint(self) -> None:
            repaints.append(1)

    fake_qt = NS(
        Qt=NS(WaitCursor=3),
        QCursor=lambda c: c,
        QApplication=NS(
            setOverrideCursor=lambda _c: cursor_ops.append("set"),
            restoreOverrideCursor=lambda: cursor_ops.append("restore"),
        ),
    )
    monkeypatch.setattr(ms, "qt", fake_qt)

    shell = object.__new__(ms.ImplantVNShellView)
    shell._closing = False
    shell._busy_depth = 0
    shell._sync_busy_depth = 0
    shell._sync_busy_cursor_set = False
    shell._busy_cursor_active = False
    shell._editor_pending_busy = False
    shell._busy_progress = _FakeBar()
    shell._status_label = _FakeWidget("")
    shell.session = NS(is_real_case=lambda: True, real_decision_pose=object(), clear_decision=Mock())
    shell.decision_panel = NS(context=object(), clear=Mock())
    shell.guide_export_panel = NS(refresh=Mock())
    shell.request_refresh = Mock()
    editor = NS(pending=True)
    shell.implant_edit_panel = NS(editor=editor)

    # Pose drag with editor.pending=True: invalidates immediately, restores cursor, keeps busy bar visible
    shell._on_pose_change()
    shell.session.clear_decision.assert_called_once()
    shell.decision_panel.clear.assert_called_once()
    shell.guide_export_panel.refresh.assert_called_once()
    assert cursor_ops == ["set", "restore"]
    assert shell._editor_pending_busy is True
    assert shell._busy_progress.visible is True
    assert repaints

    # Non-force _set_busy_indicator(False) must NOT prematurely hide bar while editor.pending is True
    shell._set_busy_indicator(False)
    assert shell._busy_progress.visible is True

    # Debounce settles (editor.pending=False): busy bar hides cleanly
    editor.pending = False
    shell._on_pose_change()
    assert shell._editor_pending_busy is False
    assert shell._busy_progress.visible is False

    # force_reset always clears _editor_pending_busy & hides bar
    shell._sync_editor_pending_busy(True)
    assert shell._busy_progress.visible is True
    shell._set_busy_indicator(False, force_reset=True)
    assert shell._editor_pending_busy is False
    assert shell._busy_progress.visible is False
    assert cursor_ops.count("set") == cursor_ops.count("restore")

    # _before_case_change and dispose_panels always clear pending busy
    shell._sync_editor_pending_busy(True)
    assert shell._busy_progress.visible is True
    shell._before_case_change = ms.ImplantVNShellView._before_case_change.__get__(shell)
    shell._cancel_shell_async_jobs = lambda **_kw: None
    shell._restore_unregistered_ios_from_step3 = lambda: None
    shell.ai_studio_panel = None
    shell._drop_pano = lambda: None
    shell._drop_tooth_seg = lambda: None
    shell._drop_mesh_io = lambda: None
    shell.guide_export_panel = None
    shell.implant_edit_panel = None
    shell.reg_panel = None
    shell.reslice_measure_panel = None
    shell.chairside = None
    shell.prosthetic_panel = None
    shell.ios_close_panel = None
    shell.session = NS(is_real_case=lambda: True, is_clinic_case=lambda: False, real_decision_pose=None, clear_decision=Mock())
    shell._before_case_change(reset_mpr=False)
    assert shell._editor_pending_busy is False
    assert shell._busy_progress.visible is False

    # dispose_panels also clears pending busy cleanly
    shell._sync_editor_pending_busy(True)
    assert shell._busy_progress.visible is True
    shell._refresh_timer = None
    shell.dispose_panels()
    assert shell._editor_pending_busy is False
    assert shell._busy_progress.visible is False

    # ImplantEditPanel._notify_pending delivers editor.pending safely to shell callback
    from ImplantVNLib.ui import implant_edit as ie

    seen: List[bool] = []
    iep = object.__new__(ie.ImplantEditPanel)
    iep.on_pending_changed = lambda flag: seen.append(bool(flag))
    iep._notify_pending(True)
    iep._notify_pending(False)
    assert seen == [True, False]

