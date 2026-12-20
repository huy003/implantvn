"""Focused regression tests for S3-UX-11 (Opus #128 P3-1/P3-2 + Blind Carbon Vision Run #14 P2-1/P2-2/P2-3)."""
from __future__ import annotations

from concurrent.futures import Future
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, Callable, Dict, List, Tuple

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
        self.object_name = ""
        self.word_wrap = False
        self.min_height = 0
        self.max_height = 16777215
        self.repaints = 0
        self.history: List[str] = []

    def setObjectName(self, name: str) -> None:  # noqa: N802
        self.object_name = str(name)

    def setText(self, val: str) -> None:  # noqa: N802
        self.text = str(val)
        self.history.append(self.text)

    def setPlainText(self, val: str) -> None:  # noqa: N802
        self.text = str(val)
        self.history.append(self.text)

    def setToolTip(self, val: str) -> None:  # noqa: N802
        self.tooltip = str(val)

    def setStyleSheet(self, val: str) -> None:  # noqa: N802
        self.styleSheet = str(val)

    def setWordWrap(self, flag: bool) -> None:  # noqa: N802
        self.word_wrap = bool(flag)

    def setVisible(self, flag: bool) -> None:  # noqa: N802
        self.visible = bool(flag)

    def setEnabled(self, flag: bool) -> None:  # noqa: N802
        self.enabled = bool(flag)

    def setMinimumHeight(self, h: int) -> None:  # noqa: N802
        self.min_height = int(h)

    def setMaximumHeight(self, h: int) -> None:  # noqa: N802
        self.max_height = int(h)

    def setContentsMargins(self, *_a: Any) -> None:  # noqa: N802
        pass

    def setSizePolicy(self, *_a: Any) -> None:  # noqa: N802
        pass

    def setAutoFillBackground(self, _flag: bool) -> None:  # noqa: N802
        pass

    def updateGeometry(self) -> None:  # noqa: N802
        pass

    def repaint(self) -> None:
        self.repaints += 1

    def clear(self) -> None:
        self.text = ""
        self.history.append("")


class _FakeSignal:
    def __init__(self) -> None:
        self.cbs: List[Callable[..., Any]] = []

    def connect(self, cb: Callable[..., Any]) -> None:
        self.cbs.append(cb)


class _FakeButton(_FakeWidget):
    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.clicked = _FakeSignal()


class _FakeLayout:
    def __init__(self, *_a: Any) -> None:
        self.items: List[Any] = []

    def setContentsMargins(self, *_a: Any) -> None:  # noqa: N802
        pass

    def setSpacing(self, *_a: Any) -> None:  # noqa: N802
        pass

    def addWidget(self, w: Any, *_a: Any) -> None:  # noqa: N802
        self.items.append(w)

    def addLayout(self, lay: Any, *_a: Any) -> None:  # noqa: N802
        self.items.append(lay)

    def addStretch(self, *_a: Any) -> None:  # noqa: N802
        pass

    def activate(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 1. Opus #128 P3-1 — _mask_cache_digest rejects read-only views of writable base
# ---------------------------------------------------------------------------
def test_p3_1_mask_cache_digest_rejects_readonly_view_and_detects_base_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.logic import reg_step

    # Direct bool read-only view over writable base MUST NOT take meta_ro shortcut
    base_bool = np.zeros((4, 4, 4), dtype=bool)
    view_bool = base_bool[:]
    view_bool.setflags(write=False)
    assert view_bool.flags.writeable is False
    assert view_bool.base is base_bool

    d1 = reg_step._mask_cache_digest(view_bool, "deadbeef")
    assert d1[0] == "blake2b"
    base_bool[1, 2, 3] = True
    d2 = reg_step._mask_cache_digest(view_bool, "deadbeef")
    assert d2[0] == "blake2b"
    assert d2 != d1

    # Explicit source_writeable=False still refuses shortcut when view_bool.base is not None
    assert reg_step._mask_cache_digest(view_bool, "deadbeef", source_writeable=False)[0] == "blake2b"

    # Owning read-only array still uses meta_ro fast-path
    owning_ro = np.zeros((4, 4, 4), dtype=bool)
    owning_ro.setflags(write=False)
    assert owning_ro.base is None
    assert reg_step._mask_cache_digest(owning_ro, "deadbeef") == ("meta_ro", "deadbeef")

    # End-to-end teeth_target_from_bundle with read-only uint8 view over writable base
    reg_step.clear_teeth_target_cache()
    extract_sums: List[int] = []

    def fake_extract(arr, _aff, *, bone_mask=None, **_kw):
        b_sum = int(bone_mask.sum()) if bone_mask is not None else -1
        extract_sums.append(int(arr.sum()) * 100 + b_sum)
        pts = np.array([[float(arr.sum()), 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)
        nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return pts, nrm, {"count": int(arr.sum())}

    monkeypatch.setattr(reg_step.reg_auto, "teeth_surface_from_mask", fake_extract)
    preset = NS(auto={"surface": {"step_mm": 1.0}}, surface_match_radius_mm=2.0)

    base_u8 = np.zeros((6, 4, 4), dtype=np.uint8)
    view_u8 = base_u8[:4]
    view_u8[0, 0, 0] = 1
    view_u8.setflags(write=False)
    assert view_u8.base is base_u8

    bone_base = np.zeros((6, 4, 4), dtype=np.uint8)
    bone_view = bone_base[:4]
    bone_view[0, 0, 1] = 1
    bone_view.setflags(write=False)
    assert bone_view.base is bone_base

    bundle = NS(
        pathway="mandible",
        masks={"lower_teeth": view_u8, "mandible": bone_view},
        volume_affine_lps=np.eye(4),
        seg_meta={"mask_sha256": "deadbeef"},
    )
    p1, _, _ = reg_step.teeth_target_from_bundle(bundle, preset, True)
    assert p1[0, 0] == pytest.approx(1.0)
    assert len(extract_sums) == 1

    # Mutate backing teeth buffer in place -> cache MUST invalidate
    base_u8[1, 1, 1] = 1
    p2, _, _ = reg_step.teeth_target_from_bundle(bundle, preset, True)
    assert p2[0, 0] == pytest.approx(2.0)
    assert len(extract_sums) == 2

    # Mutate backing bone buffer in place -> cache MUST invalidate
    bone_base[2, 2, 2] = 1
    reg_step.teeth_target_from_bundle(bundle, preset, True)
    assert len(extract_sums) == 3
    assert extract_sums[-1] == 202
    reg_step.clear_teeth_target_cache()


# ---------------------------------------------------------------------------
# 2. Vision Run #14 P2-1 — Clean Clinician Copy (no F06, gate IDs, canal, R46/R16)
# ---------------------------------------------------------------------------
def test_p2_1_clinician_qc_dashboard_and_step_subtitles_clean_vietnamese() -> None:
    from ivn.bone_quality import reject_quantitative_density
    from ImplantVNLib.logic.workflow_gate import STEPS
    from ImplantVNLib.ui import case_qc_dashboard as qcd
    from ImplantVNLib.ui import main_shell as ms

    # Canonical enums & dict labels remain untouched for schema/audit/v2_106 compatibility
    assert "F06" in qcd.QC_DOMAIN_TITLES_VI["imaging_f06"]
    assert "F06" in qcd.QC_REASON_LABELS_VI["DICOM_GV_UNCALIBRATED_LABELED"]
    assert "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" in qcd.BLOCKED_REASON_CODES

    # Clinician display formatter strips internal F06 token cleanly & passes bone_quality guard
    for raw in (
        qcd.QC_DOMAIN_TITLES_VI["imaging_f06"],
        qcd.QC_REASON_LABELS_VI["DICOM_GV_UNCALIBRATED_LABELED"],
        qcd.QC_REASON_LABELS_VI["F06_UNCALIBRATED_HU_CLAIM_BLOCKED"],
        qcd._INTENSITY_SUMMARY_VI["GV_UNCALIBRATED"],
        qcd._INTENSITY_SUMMARY_VI["F06_BLOCKED"],
    ):
        clean = qcd.format_clinician_qc_text(raw)
        assert "F06" not in clean
        assert ("giá trị xám" in clean.lower()) or ("chưa hiệu chuẩn" in clean.lower())
        reject_quantitative_density(clean)

    fake_qt = NS(
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeButton,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )
    dash = qcd.StudioCaseQcDashboard(qt_module=fake_qt, max_height=None, compact=True, use_inner_scroll=False)
    import dataclasses

    base_state = qcd.build_case_qc_dashboard_state(None, case_label="real_lower")
    new_cards = tuple(
        dataclasses.replace(
            c,
            status="PASS",
            severity="OK",
            reason_codes=("DICOM_GV_UNCALIBRATED_LABELED",),
            checked_count=1,
            passed_count=1,
        )
        if c.domain_key == "imaging_f06"
        else c
        for c in base_state.cards
    )
    state = dataclasses.replace(
        base_state,
        intensity_mode="GV_UNCALIBRATED",
        cards=new_cards,
        passed_domains=("imaging_f06",),
        unknown_domains=tuple(d for d in base_state.unknown_domains if d != "imaging_f06"),
        recommended_step_id=qcd._compute_recommended_step_id(new_cards),
    )
    dash.apply_state(state)

    # Visible Doctor-view labels contain ZERO F06 tokens; tooltips preserve canonical audit references
    assert "F06" not in dash.meta_label.text
    assert "F06" in dash.meta_label.tooltip
    for dk, widgets in dash.card_rows.items():
        assert "F06" not in widgets["domain_label"].text
        assert "F06" not in widgets["status_label"].text
        assert "Mã kiểm soát:" in widgets["status_label"].tooltip
        if dk == "imaging_f06":
            assert "F06" in widgets["domain_label"].tooltip
            assert "F06" in widgets["status_label"].tooltip

    # _format_clinician_gate_note keeps existing s2_3 behavior verbatim
    assert "Cổng A —" in ms._format_clinician_gate_note(STEPS[2].gate_note_vi)
    assert "Cổng B —" in ms._format_clinician_gate_note(STEPS[3].gate_note_vi)
    assert "Cổng C–D —" in ms._format_clinician_gate_note(STEPS[6].gate_note_vi)

    # _chairside_step_subtitle hides internal gate IDs, English 'canal', and phantom R46/R16 when FDI unconfirmed
    for step_idx in (3, 4, 7):
        step = STEPS[step_idx - 1]
        for bnd in (None, NS(pathway="mandible"), NS(pathway="maxilla")):
            sub = ms._chairside_step_subtitle(step, bundle=bnd, fdi=None)
            for forbidden in ("Gate ", "Cổng A", "Cổng B", "Cổng C", "canal", "R46", "R16", "ivn.frames"):
                assert forbidden not in sub, f"Step {step_idx} leaked {forbidden!r}: {sub!r}"
    assert "ống thần kinh hàm dưới" in ms._chairside_step_subtitle(STEPS[2], bundle=NS(pathway="mandible"))
    assert "xoang hàm" in ms._chairside_step_subtitle(STEPS[2], bundle=NS(pathway="maxilla"))
    assert "(vị trí răng R46)" in ms._chairside_step_subtitle(STEPS[2], bundle=NS(pathway="mandible"), fdi=46)


# ---------------------------------------------------------------------------
# 3. Vision Run #14 P2-2 — Step 3 Mandible Camera, Bridge Envelope & Sinus Readability
# ---------------------------------------------------------------------------
def test_p2_2_step3_mandible_camera_uses_closed_surface_and_mask_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import main_shell as ms

    def _make_cam_env(parallel: bool = False):
        calls: Dict[str, Any] = {}
        cam = NS(
            SetFocalPoint=lambda *a: calls.__setitem__("focal", tuple(a)),
            SetPosition=lambda *a: calls.__setitem__("pos", tuple(a)),
            SetViewUp=lambda *a: calls.__setitem__("up", tuple(a)),
            GetViewAngle=lambda: 30.0,
            GetParallelProjection=lambda: parallel,
            SetParallelScale=lambda s: calls.__setitem__("parallel_scale", float(s)),
        )
        ren = NS(
            GetActiveCamera=lambda: cam,
            GetSize=lambda: (660, 400),
            ResetCameraClippingRange=lambda: calls.__setitem__("clip", True),
            ResetCamera=lambda: calls.__setitem__("reset_cam", True),
        )
        view = NS(
            renderWindow=lambda: NS(GetRenderers=lambda: NS(GetFirstRenderer=lambda: ren)),
            forceRender=lambda: calls.__setitem__("rendered", True),
        )
        fake_slicer = NS(app=NS(layoutManager=lambda: NS(threeDWidget=lambda _i: NS(threeDView=lambda: view))))
        return fake_slicer, calls

    # Case A: real Slicer 5.8 has NO GetSegmentBounds, only GetClosedSurfaceInternalRepresentation
    fake_slicer, calls = _make_cam_env(parallel=False)
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    seg_bounds = {
        "ivn_canal": [-32.0, 32.0, -25.0, 15.0, -25.0, 5.0],
        "ivn_lower_teeth": [-30.0, 30.0, -10.0, 28.0, 0.0, 20.0],
    }

    def _get_cs(sid: str):
        if sid not in seg_bounds:
            return None
        return NS(GetBounds=lambda out, b=seg_bounds[sid]: out.__setitem__(slice(None), b))

    seg_node = NS(
        GetSegmentation=lambda: NS(GetSegment=lambda sid: object() if sid in seg_bounds else None),
        GetClosedSurfaceInternalRepresentation=_get_cs,
        GetDisplayNode=lambda: None,
    )
    shell = object.__new__(ms.ImplantVNShellView)
    shell.session = NS(demo_bundle=NS(pathway="mandible", masks={}, volume_affine_lps=np.eye(4)), demo_scene=NS(segmentation_node=seg_node))
    shell.sinus_panel = None
    assert shell._focus_3d_camera_on_step3_roi() is True
    assert "reset_cam" not in calls
    focal = np.array(calls["focal"], dtype=np.float64)
    pos = np.array(calls["pos"], dtype=np.float64)
    assert focal == pytest.approx((0.0, 1.5, -2.5))
    delta = pos - focal
    # Oblique anterior-lateral-occlusal 3/4 view (not straight-anterior X=0)
    assert abs(delta[0]) > 20.0
    assert delta[1] < -20.0
    assert delta[2] > 15.0
    # Distance frames bbox at ~65% viewport occupancy
    dist = float(np.linalg.norm(delta))
    assert 120.0 <= dist <= 260.0

    # Case B: no segmentation node -> falls back to bundle.masks + volume_affine_lps + parallelScale
    fake_slicer_b, calls_b = _make_cam_env(parallel=True)
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer_b)
    canal_mask = np.zeros((20, 20, 20), dtype=bool)
    canal_mask[2:10, 4:14, 3:18] = True
    shell_b = object.__new__(ms.ImplantVNShellView)
    shell_b.session = NS(
        demo_bundle=NS(pathway="mandible", masks={"mandibular_canal": canal_mask}, volume_affine_lps=np.diag([2.0, 2.0, 2.0, 1.0])),
        demo_scene=NS(segmentation_node=None),
    )
    shell_b.sinus_panel = None
    assert shell_b._focus_3d_camera_on_step3_roi() is True
    assert "reset_cam" not in calls_b
    assert calls_b["parallel_scale"] > 10.0


def test_p2_2_bridge_antagonist_wireframe_legend_and_translucent_implants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.ui import multi_implant_panel as mip

    class _Disp:
        def __init__(self, op: float, col: Tuple[float, float, float]) -> None:
            self.opacity = op
            self.color = col
            self.representation = 2
            self.backface_culling = False

        def GetOpacity(self) -> float:  # noqa: N802
            return self.opacity

        def SetOpacity(self, v: float) -> None:  # noqa: N802
            self.opacity = float(v)

        def GetColor(self) -> Tuple[float, float, float]:  # noqa: N802
            return self.color

        def SetColor(self, r: float, g: float, b: float) -> None:  # noqa: N802
            self.color = (float(r), float(g), float(b))

        def GetRepresentation(self) -> int:  # noqa: N802
            return self.representation

        def SetRepresentation(self, v: int) -> None:  # noqa: N802
            self.representation = int(v)

        def GetBackfaceCulling(self) -> bool:  # noqa: N802
            return self.backface_culling

        def SetBackfaceCulling(self, v: bool) -> None:  # noqa: N802
            self.backface_culling = bool(v)

    class _NamedNode:
        def __init__(self, name: str, disp: _Disp) -> None:
            self.name = name
            self.disp = disp
            self.attrs: Dict[str, str] = {}

        def GetDisplayNode(self) -> _Disp:  # noqa: N802
            return self.disp

        def GetScene(self) -> Any:  # noqa: N802
            return object()

        def GetName(self) -> str:  # noqa: N802
            return self.name

        def SetName(self, name: str) -> None:  # noqa: N802
            self.name = str(name)

        def SetAttribute(self, k: str, v: str) -> None:  # noqa: N802
            self.attrs[k] = str(v)

        def RemoveAttribute(self, k: str) -> None:  # noqa: N802
            self.attrs.pop(k, None)

    bone_op = {"ivn_mandible": 0.45}
    sdisp = NS(
        GetSegmentOpacity3D=lambda sid: bone_op[sid],
        SetSegmentOpacity3D=lambda sid, val: bone_op.__setitem__(sid, float(val)),
    )
    seg_node = NS(
        GetDisplayNode=lambda: sdisp,
        GetSegmentation=lambda: NS(GetSegment=lambda sid: object() if sid in bone_op else None),
    )
    opp_node = _NamedNode("opposing", _Disp(1.0, (1.0, 1.0, 1.0)))
    gin_node = _NamedNode("gingiva", _Disp(1.0, (0.8, 0.4, 0.4)))

    published_opacities: List[float] = []
    monkeypatch.setattr(
        mip,
        "model_node_from_mesh_lps",
        lambda _v, _f, *, name, color_rgb, opacity: (
            published_opacities.append(float(opacity))
            or NS(SetSaveWithScene=lambda _b: None, SetAttribute=lambda _k, _v2: None, GetScene=lambda: None)
        ),
    )
    monkeypatch.setattr(mip.multi, "describe", lambda _r: "Mô tả cầu ảo")

    mp = object.__new__(mip.MultiImplantPanel)
    mp.session = NS(demo_scene=NS(segmentation_node=seg_node))
    mp.nodes = {
        "opposing": NS(currentNode=lambda: opp_node),
        "gingiva": NS(currentNode=lambda: gin_node),
    }
    mp.kit = NS(currentData="simulation")
    mp.catalog = {}
    mp.report = _FakeWidget()
    mp.status = _FakeWidget()
    mp.preview_legend = _FakeWidget()
    mp.preview_legend.setVisible(False)
    mp._stop_timer_if_idle = lambda: None
    mp._sync = lambda: None
    mp.step = NS(
        collect=lambda: NS(
            blocked=True,
            bridge=NS(
                vertices_lps=np.zeros((3, 3)),
                faces=np.array([[0, 1, 2]]),
                status="ESTIMATED",
                requires_doctor_confirmation=True,
            ),
            bridge_qc=None,
            bridge_qc_error=None,
            path=NS(compatible=True),
        )
    )
    mp._publish()

    assert published_opacities == [pytest.approx(mip._BRIDGE_PREVIEW_OPACITY)]
    assert opp_node.disp.opacity == pytest.approx(0.16)
    assert opp_node.disp.representation == 1
    assert opp_node.disp.backface_culling is True
    assert opp_node.name == "opposing"
    assert opp_node.attrs["ImplantVN.LegendVi"] == "Bao giới hạn hàm đối (NHÁP)"
    assert gin_node.disp.opacity == pytest.approx(mip._GINGIVA_GHOST_OPACITY)
    assert bone_op["ivn_mandible"] == pytest.approx(mip._BRIDGE_PREVIEW_BONE_OPACITY)
    assert mp.preview_legend.visible is True
    assert "Bao giới hạn hàm đối (NHÁP)" in mp.preview_legend.text

    mp._restore_opposing_node()
    assert opp_node.disp.opacity == pytest.approx(1.0)
    assert opp_node.disp.representation == 2
    assert opp_node.disp.backface_culling is False
    assert opp_node.name == "opposing"
    assert "ImplantVN.LegendVi" not in opp_node.attrs
    assert gin_node.disp.opacity == pytest.approx(1.0)
    assert bone_op["ivn_mandible"] == pytest.approx(0.45)


def test_p2_2_sinus_fiducial_readability_keeps_scale_and_adds_3d_frame() -> None:
    from ImplantVNLib.ui import sinus_panel as sp

    assert sp.SINUS_POINT_TEXT_SCALE == pytest.approx(1.65)
    calls: Dict[str, Any] = {}
    tp = NS(
        SetColor=lambda *_a: None,
        SetBold=lambda _v: None,
        SetShadow=lambda _v: None,
        SetShadowOffset=lambda *a: calls.__setitem__("shadow_off", a),
        SetBackgroundColor=lambda *_a: None,
        SetBackgroundOpacity=lambda v: calls.__setitem__("bg_op", float(v)),
        SetFrame=lambda v: calls.__setitem__("frame", int(v)),
        SetFrameColor=lambda *a: calls.__setitem__("frame_col", tuple(a)),
        SetFrameWidth=lambda w: calls.__setitem__("frame_w", w),
    )
    dn = NS(
        SetGlyphScale=lambda v: calls.__setitem__("glyph", float(v)),
        SetOpacity=lambda v: calls.__setitem__("opacity", float(v)),
        SetOccludedVisibility=lambda v: calls.__setitem__("occ_vis", bool(v)),
        SetOccludedOpacity=lambda v: calls.__setitem__("occ_op", float(v)),
        SetSelectedColor=lambda *_a: None,
        GetTextProperty=lambda: tp,
        Modified=lambda: calls.__setitem__("modified", True),
    )
    sp._apply_high_contrast_fiducial_text(dn)
    assert calls["glyph"] == pytest.approx(1.5)
    assert calls["bg_op"] == pytest.approx(0.45)
    assert calls["opacity"] == pytest.approx(1.0)
    assert calls["occ_vis"] is True
    assert calls["occ_op"] == pytest.approx(0.90)
    assert calls["frame"] == 1
    assert type(calls["frame_w"]) is int
    assert calls["frame_w"] == 2


# ---------------------------------------------------------------------------
# 4. Vision Run #14 P2-3 + Opus #128 P3-2 — Staged Closed Surface, sleeve_check Busy, preview Stage Text
# ---------------------------------------------------------------------------
def test_p2_3_staged_scene_steps_convert_closed_surface_per_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.logic import mrml_bridge as mb
    from ImplantVNLib.logic import real_sample_scene as rss
    from ImplantVNLib.ui import main_shell as ms

    converted: List[str] = []
    full_create_calls: List[int] = []
    segments: Dict[str, Any] = {}
    reps: Dict[str, Dict[str, Any]] = {}

    class _FakeSeg:
        def __init__(self, sid: str) -> None:
            self.sid = sid
            reps[sid] = {}

        def SetColor(self, *_a: Any) -> None:  # noqa: N802
            pass

        def GetRepresentation(self, name: str) -> Any:  # noqa: N802
            return reps[self.sid].get(name)

    class _FakeSegmentation:
        def AddEmptySegment(self, sid: str, _name: str) -> None:  # noqa: N802
            segments[sid] = _FakeSeg(sid)

        def GetSegment(self, sid: str) -> Any:  # noqa: N802
            return segments.get(sid)

        def GetConversionParameter(self, _name: str) -> str:  # noqa: N802
            return "0"

    segmentation = _FakeSegmentation()
    seg_node = NS(
        CreateDefaultDisplayNodes=lambda: None,
        SetReferenceImageGeometryParameterFromVolumeNode=lambda _v: None,
        GetSegmentation=lambda: segmentation,
        CreateClosedSurfaceRepresentation=lambda: full_create_calls.append(1),
        GetDisplayNode=lambda: NS(Modified=lambda: None),
        Modified=lambda: None,
    )
    fake_slicer = NS(
        mrmlScene=NS(AddNewNodeByClass=lambda _cls, _name: seg_node),
        util=NS(updateSegmentBinaryLabelmapFromArray=lambda *_a: None),
    )

    class _FakeRule:
        def SetConversionParameter(self, *_a: Any) -> None:  # noqa: N802
            pass

        def Convert(self, segment: _FakeSeg) -> bool:  # noqa: N802
            converted.append(segment.sid)
            reps[segment.sid]["Closed surface"] = object()
            return True

    fake_vtk_seg = NS(
        vtkSegmentationConverter=NS(
            GetSegmentationClosedSurfaceRepresentationName=lambda: "Closed surface",
        ),
        vtkBinaryLabelmapToClosedSurfaceConversionRule=_FakeRule,
    )
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    monkeypatch.setitem(sys.modules, "vtkSegmentationCore", fake_vtk_seg)
    monkeypatch.setattr(mb, "array_and_affine_lps_to_volume_node", lambda *_a, **_kw: object())
    monkeypatch.setattr(rss, "_fast_model_node", lambda *_a, **_kw: object())

    def stageBundleScene(_bundle: Any) -> Any:  # noqa: N802
        return None

    shell = object.__new__(ms.ImplantVNShellView)
    shell.session = NS(demo_scene=None)
    bundle = NS(
        is_real=True,
        case_key="real_lower",
        disclaimer_vi="NHÁP",
        volume_data=np.zeros((2, 2, 2), dtype=np.int16),
        volume_affine_lps=np.eye(4),
        meshes=(),
        masks={
            "mandible": np.zeros((2, 2, 2), dtype=np.uint8),
            "lower_teeth": np.zeros((2, 2, 2), dtype=np.uint8),
            "mandibular_canal": np.zeros((2, 2, 2), dtype=np.uint8),
        },
    )
    scene_box: Dict[str, Any] = {"scene": None}
    steps = shell._build_staged_scene_steps(bundle, scene_box, loader=stageBundleScene)
    # 1 volume + 1 create_seg + 3 add_segment + 3 per-segment closed surface + 1 finalize = 9 separate ticks
    assert len(steps) == 9
    for st in steps:
        st()
    assert converted == ["ivn_mandible", "ivn_lower_teeth", "ivn_canal"]
    assert full_create_calls == []  # finalize skipped redundant whole-node recomputation


def test_p2_3_sleeve_check_busy_indicator_and_preview_stage_text(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from ImplantVNLib.ui import guide_export_panel as gep

    # 1. sleeve_check toggles on_busy_changed cleanly on BOTH success and error (never sticks!)
    busy_events: List[Tuple[bool, Any]] = []
    panel = object.__new__(gep.GuideExportPanel)
    panel._disposed = False
    panel._insertion_job = None
    panel._preview_future = None
    panel._clinician_allowed = lambda: True
    panel.refresh = lambda: None
    panel._registered_mesh = lambda: (np.zeros((3, 3)), np.array([[0, 1, 2]]))
    panel._implant_plan = lambda: NS()
    panel._manual_offset_override = lambda: None
    panel.last_insertion = None
    panel.sleeve_check_status = _FakeWidget()
    panel.on_busy_changed = lambda active, msg: busy_events.append((bool(active), msg))
    monkeypatch.setattr(gep, "inspect_pose_sleeve_offset", lambda *_a, **_kw: NS(clearance_status="PASS"))
    monkeypatch.setattr(gep, "format_sleeve_diagnostic", lambda _d: "PASS · sleeve ok")

    assert panel._on_check_sleeve_offset() is not None
    assert [e[0] for e in busy_events] == [True, False]
    assert panel.sleeve_check_status.repaints >= 1
    assert "Đang kiểm tra sleeve offset" in panel.sleeve_check_status.history[0]

    busy_events.clear()
    monkeypatch.setattr(gep, "inspect_pose_sleeve_offset", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("boom")))
    assert panel._on_check_sleeve_offset() is None
    assert [e[0] for e in busy_events] == [True, False]

    # 2. guide_preview worker updates thread-safe stage text; _finish_preview surfaces updates while running
    stages_seen: List[str] = []
    panel.status = _FakeWidget()
    panel._preview_stage_text = ""
    panel._preview_stage_shown = ""
    panel._preview_timer = NS(stop=lambda: None)
    panel._run_preview = lambda *_a, **_kw: (
        stages_seen.append(panel._get_preview_stage())
        or NS(guide=NS(body=NS(vertices=np.zeros((3, 3)), faces=np.array([[0, 1, 2]]))), metadata={})
    )
    panel._compute_sleeve_qc_worker = lambda *_a, **_kw: (stages_seen.append(panel._get_preview_stage()) or (None, None))
    panel._compute_extended_guide_qc_worker = lambda *_a, **_kw: (stages_seen.append(panel._get_preview_stage()) or {})

    fut: Future = Future()
    panel._preview_future = fut
    panel._set_preview_stage("Đang dựng máng xem trước — kiểm tra khít ống dẫn (sleeve QC)…")
    panel._finish_preview()
    assert "Đang dựng máng xem trước — kiểm tra khít ống dẫn (sleeve QC)…" in panel.status.text
    assert "Đang dựng máng" in panel.status.text

    payload = panel._run_preview_with_extended_qc(
        NS(extra_plans=()),
        NS(),
        (np.zeros((3, 3)), np.array([[0, 1, 2]])),
        tmp_path / "prev",
        0.5,
        0.001,
    )
    assert isinstance(payload, gep._GuideWorkerPayload)
    assert len(stages_seen) == 3
    assert stages_seen[0] != stages_seen[1] != stages_seen[2]
    assert all("Đang dựng máng" in st for st in stages_seen)
    assert "Đang dựng máng" in panel._get_preview_stage()
