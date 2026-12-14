"""AUDIT-V214: independent counterexample probes for team/V2-14 (f6ad4f1).

No product code is modified. Probes verify:
1. S7 advanced drawer defaults closed and all 3 options default OFF
   (``run_guide_from_pose`` keeps its default path and behavior).
2. Toggling ``gingival_curve`` / ``decimate`` / ``hugging`` ON then OFF in one
   event loop cleanly invalidates/cancels stale preview, suggestion, and package
   jobs; switching cases keeps options isolated and never auto-approves.
3. Manual curve priority: clinician-drawn or clinician-edited rims are never
   overwritten by gingival suggestion; fail-closed on incomplete pairs, wrong
   jaw/FDI, off-surface landmarks, or holes in the cropped ROI.
4. Metadata and export packages record decimation/hugging parameters + RMS,
   reject mismatched options, and never relax thin-wall / gap / self-int gates.
"""
from __future__ import annotations

import ast
import json
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from tests.test_guide_pipeline import guide_inputs  # noqa: F401

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_ROOT = _ROOT / "slicer" / "ImplantVN"


@pytest.fixture(autouse=True)
def _slicer_path(monkeypatch):
    monkeypatch.syspath_prepend(str(_SLICER_ROOT))


def _box_pairs():
    return np.array([[-3.0, 3.0, 0.0], [-3.0, -3.0, 0.0], [3.0, 3.0, 0.0], [3.0, -3.0, 0.0]])


def _closed_report(*, n_boundary_loops=0, is_closed=True):
    return NS(
        report={"is_closed": is_closed, "n_boundary_loops": n_boundary_loops},
        site=NS(up_lps=np.array([0.0, 0.0, 1.0]), center_lps=np.zeros(3)),
        footprint_points_lps=np.zeros((4, 3)),
        vertices=np.zeros((8, 3)),
        faces=np.zeros((12, 3), dtype=np.int64),
        levels=(),
        cap_h=0.0,
        attempts=(),
        extension_mm=2.0,
    )


def _observable_curve_node(points, node_id="curve-1"):
    class ObservableCurve:
        PositionDefined = 2
        PositionUndefined = 0
        PointModifiedEvent = 101
        PointAddedEvent = 102
        PointRemovedEvent = 103
        PointPositionDefinedEvent = 104
        PointPositionUndefinedEvent = 105

        def __init__(self, pts, nid):
            self.points = [list(map(float, p)) for p in pts]
            self.statuses = [self.PositionDefined] * len(self.points)
            self._id = nid
            self._callbacks = {}
            self._next_tag = 1
            self.visible = True
            self.scene = NS(RemoveNode=Mock())

        def GetID(self):
            return self._id

        @staticmethod
        def GetMTime():
            return 7

        @staticmethod
        def GetParentTransformNode():
            return None

        def GetScene(self):
            return self.scene

        def SetDisplayVisibility(self, flag):
            self.visible = bool(flag)

        def GetNumberOfControlPoints(self):
            return len(self.points)

        def GetNumberOfDefinedControlPoints(self):
            return sum(1 for s in self.statuses if s == self.PositionDefined)

        def GetNthControlPointPositionStatus(self, i):
            return self.statuses[i]

        def GetNthControlPointPositionWorld(self, i, out):
            out[:] = self.points[i]
            return 1

        def SetNthControlPointPositionWorld(self, i, x, y, z):
            self.points[i] = [float(x), float(y), float(z)]
            self.emit(self.PointModifiedEvent)

        def AddObserver(self, event, cb):
            tag = self._next_tag
            self._next_tag += 1
            self._callbacks[tag] = (event, cb)
            return tag

        def RemoveObserver(self, tag):
            self._callbacks.pop(tag, None)

        def emit(self, event):
            for ev, cb in list(self._callbacks.values()):
                if ev == event:
                    cb()

    return ObservableCurve(points, node_id)


def _bare_s7_panel(*, pathway="maxilla", fdi=16):
    from ImplantVNLib.logic.guide_export_step import GuideExportStep
    from ImplantVNLib.logic.implant_edit import EditPose
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel

    session = ShellSession(workflow_mode="demo")
    session.load_real_bundle(NS(
        case_id=f"audit-v214-{pathway}",
        case_key="real_upper" if pathway == "maxilla" else "real_lower",
        pathway=pathway,
        site_fdi=None,
        is_real=True,
        fdi_suggestion={"suggested_fdi": fdi},
        locks={},
        meshes=[1],
        volume_data=np.zeros((4, 4, 4), dtype=np.int16),
        volume_affine_lps=np.eye(4),
        masks={},
        seg_meta={"volume_sha256": "v1", "mask_sha256": "m1", "input_sha256": "i1"},
    ))
    session.draft_implant_pose = EditPose((0.0, 0.0, 2.0), (0.0, 0.0, 1.0), 4.0, 10.0)

    class Picker:
        def __init__(self, node=None, on_change=None):
            self._node = node
            self._on_change = on_change

        def currentNode(self):
            return self._node

        def setCurrentNode(self, node):
            self._node = node
            if self._on_change is not None:
                self._on_change()

    class Check:
        def __init__(self, on_change):
            self.checked = False
            self._on_change = on_change

        def setChecked(self, val):
            val = bool(val)
            if self.checked != val:
                self.checked = val
                self._on_change()

        def click(self):
            self.setChecked(not self.checked)

    class Spin:
        def __init__(self, on_change):
            self.value = 0.0
            self._on_change = on_change

        def setValue(self, val):
            val = float(val)
            if self.value != val:
                self.value = val
                self._on_change()

    panel = object.__new__(GuideExportPanel)
    panel.session = session
    panel.step = GuideExportStep()
    panel.ios_provider = None
    panel.pose_provider = lambda: session.draft_implant_pose
    panel.output_dir_provider = None
    panel.on_change = None
    panel._option_case_id = id(session.demo_bundle)
    panel._suggested_rim = None
    panel._suggestion = None
    panel._suggestion_job = None
    panel._preview_inputs = None
    panel._preview_future = None
    panel._preview_dir = None
    panel.preview_node = None
    panel.last_preview = None
    panel._package_job = None
    panel._observers = []
    panel._watched = ()
    panel._revision = 0
    panel._context = None
    panel._place = Mock()
    panel._preview_timer = Mock()
    panel._package_timer = Mock()
    panel._suggestion_timer = Mock()
    panel.preview_button = Mock()
    panel.export_button = Mock()
    panel.gingival_button = Mock()
    panel.status = NS(text="", setText=lambda t: setattr(panel.status, "text", t))
    panel.advanced = NS(collapsed=True, setEnabled=lambda _v: None)
    panel.ios = Picker(on_change=panel._input_changed)
    panel.rim = Picker(on_change=panel._input_changed)
    panel.implant_axis = Picker(on_change=panel._input_changed)
    panel.direction = Picker(on_change=panel._input_changed)
    panel.window = Picker(on_change=panel._input_changed)
    panel.gingival_marks = Picker(on_change=panel._input_changed)
    panel.margins = (Spin(panel._input_changed), Spin(panel._input_changed))
    panel.decimate_check = Check(panel._input_changed)
    panel.hugging_check = Check(panel._input_changed)
    panel.fields = {}
    panel.opening_side = None
    panel._executor = Mock()
    panel.refresh()
    return panel


# ---------------------------------------------------------------------------
# 1. Default collapsed drawer & default-OFF options preserve run_guide_from_pose
# ---------------------------------------------------------------------------
def test_s7_defaults_closed_and_options_off_keep_default_pose_path(monkeypatch, tmp_path):
    from ImplantVNLib.logic.guide_export_step import GuideOptions
    from ImplantVNLib.logic.implant_edit import EditPose
    from ImplantVNLib.ui import guide_export_panel as gep
    from ivn.guide_window import load_guide_preset

    panel_src = (_SLICER_ROOT / "ImplantVNLib" / "ui" / "guide_export_panel.py").read_text(encoding="utf-8")
    tree = ast.parse(panel_src)
    init_node = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    init_src = ast.get_source_segment(panel_src, init_node)
    assert "self.advanced.collapsed = True" in init_src
    assert 'qt.QCheckBox("Giảm mặt' in init_src
    assert 'qt.QCheckBox("Làm khít' in init_src

    opts = GuideOptions()
    assert not opts.decimate and not opts.hugging
    assert opts.gingival_curve is None and opts.edited_rim is None
    assert not opts.active
    assert opts.postprocess(0.23, load_guide_preset()) == {}

    called = {}

    def fake_default(*args, **kwargs):
        called["default"] = kwargs
        return "default-result"

    def fake_options(*args, **kwargs):
        called["options"] = kwargs
        return "options-result"

    monkeypatch.setattr(gep, "run_guide_from_pose", fake_default)
    monkeypatch.setattr(gep, "run_pose_with_options", fake_options)
    monkeypatch.setattr(gep.GuideExportPanel, "_teeth_and_jaw", staticmethod(lambda _b, _p: (np.zeros((10, 3)), "upper")))

    plan = EditPose((0.0, 0.0, 2.0), (0.0, 0.0, 1.0), 4.0, 10.0).to_plan()
    mesh = (np.zeros((4, 3)), np.zeros((2, 3), dtype=np.int64))
    res = gep.GuideExportPanel._run_from_pose(
        NS(), plan, mesh, tmp_path / "out", 0.5, 0.001, 0.23, options=GuideOptions(),
    )
    assert res == "default-result"
    assert "default" in called and "options" not in called


# ---------------------------------------------------------------------------
# 2. Toggle ON -> OFF in one event loop cancels preview/suggestion/package;
#    case switch isolates options & never auto-approves
# ---------------------------------------------------------------------------
def test_toggle_on_off_same_loop_cancels_all_three_options_and_case_switch_isolates(monkeypatch, tmp_path):
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel
    from ivn.guide_window import GingivalCurve

    monkeypatch.setitem(sys.modules, "qt", NS())

    panel = _bare_s7_panel()
    marks = _observable_curve_node(_box_pairs(), "marks-1")
    panel.gingival_marks.setCurrentNode(marks)
    curve = GingivalCurve([16, 16], _box_pairs()[:2], _box_pairs()[3:1:-1], 16, 0, 0, 0.0, 0.0)
    draft = _observable_curve_node(_box_pairs(), "draft-1")
    panel._suggested_rim = draft
    panel._suggestion = (panel._suggestion_key(), curve, panel._node_key(draft))
    panel.rim.setCurrentNode(draft)
    panel.refresh()

    for action in ("decimate", "hugging", "gingival_margin", "gingival_landmark", "rim_toggle"):
        key0 = panel._context
        rev0 = panel._revision
        preview_scene = NS(RemoveNode=Mock())
        preview_node = NS(GetScene=lambda s=preview_scene: s)
        panel.preview_node = preview_node
        panel._preview_inputs = key0
        panel.last_preview = object()
        panel.last_result = object()
        f_prev = panel._preview_future = Future()
        f_sugg, f_pkg = Future(), Future()
        pkg_mock = Mock()
        panel._suggestion_job = (f_sugg, rev0, key0)
        panel._package_job = (f_pkg, pkg_mock, key0, "clinician")

        if action == "decimate":
            panel.decimate_check.click()
            panel.decimate_check.click()
        elif action == "hugging":
            panel.hugging_check.click()
            panel.hugging_check.click()
        elif action == "gingival_margin":
            panel.margins[0].setValue(2.5)
            panel.margins[0].setValue(0.0)
        elif action == "gingival_landmark":
            marks.SetNthControlPointPositionWorld(0, -2.5, 3.0, 0.0)
            marks.SetNthControlPointPositionWorld(0, -3.0, 3.0, 0.0)
        elif action == "rim_toggle":
            panel.rim.setCurrentNode(None)
            panel.rim.setCurrentNode(draft)

        assert panel._context == key0
        assert panel._revision == rev0 + 2
        assert f_prev.cancelled() and f_sugg.cancelled() and f_pkg.cancelled()
        assert panel.last_preview is None and panel.preview_node is None
        assert panel._preview_inputs is None and panel.last_result is None
        preview_scene.RemoveNode.assert_called_once_with(preview_node)

    # After completed preview, toggling decimate ON then OFF must still require a fresh preview.
    monkeypatch.setattr(panel, "_preview_key", lambda: panel._export_key())
    panel.last_preview = object()
    panel._preview_inputs = panel._preview_key()
    panel.decimate_check.click()
    panel.decimate_check.click()
    panel.output_dir_provider = lambda: str(tmp_path)
    with pytest.raises(Exception, match="xem trước"):
        GuideExportPanel.start_package(panel, "SYNTHETIC-DOCTOR")

    # Changing landmark without editing rim must block stale suggestion in _options().
    panel.margins[0].setValue(1.5)
    with pytest.raises(Exception, match="đổi"):
        panel._options()
    panel.margins[0].setValue(0.0)

    # Clinician edits draft, then switches case -> isolated, hidden, not deleted, never auto-approved.
    draft.SetNthControlPointPositionWorld(0, -4.0, 4.0, 0.0)
    assert panel._rim_edited()
    panel.decimate_check.click()
    panel.hugging_check.click()
    panel.advanced.collapsed = False

    new_bundle = NS(
        case_id="audit-v214-lower",
        case_key="real_lower",
        pathway="mandible",
        site_fdi=None,
        is_real=True,
        fdi_suggestion={"suggested_fdi": 46},
        locks={},
        meshes=[1],
        volume_data=np.zeros((4, 4, 4), dtype=np.int16),
        volume_affine_lps=np.eye(4),
        masks={},
        seg_meta={"volume_sha256": "v2", "mask_sha256": "m2", "input_sha256": "i2"},
    )
    panel.session.load_real_bundle(new_bundle)
    panel.refresh()
    assert panel.advanced.collapsed is True
    assert not panel.decimate_check.checked and not panel.hugging_check.checked
    assert panel.gingival_marks.currentNode() is None
    assert tuple(s.value for s in panel.margins) == (0.0, 0.0)
    assert panel.rim.currentNode() is None
    assert panel._suggested_rim is None and panel._suggestion is None
    assert draft.visible is False
    draft.scene.RemoveNode.assert_not_called()
    assert not panel.session.gate.can_export_report()
    assert all(panel.session.gate.step_status(n).state != "approved" for n in range(1, 10))
    panel._watch(())


# ---------------------------------------------------------------------------
# 3. Manual rim priority & fail-closed gingival suggestion probes
# ---------------------------------------------------------------------------
def test_manual_rim_not_overwritten_by_gingival_button():
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel
    from ivn.guide_window import GingivalCurve

    panel = _bare_s7_panel()
    panel._registered_mesh = lambda: (np.zeros((4, 3)), np.zeros((2, 3), dtype=np.int64))

    # Case A: clinician already picked/drew a separate manual closed curve.
    manual = _observable_curve_node(_box_pairs(), "manual-rim")
    panel.rim.setCurrentNode(manual)
    marks = _observable_curve_node(_box_pairs(), "marks-1")
    panel.gingival_marks.setCurrentNode(marks)
    GuideExportPanel._suggest_gingival(panel)
    assert panel.rim.currentNode() is manual
    assert "sửa tay" in panel.status.text
    panel._executor.submit.assert_not_called()

    # Case B: clinician accepted suggestion and dragged a control point -> never overwrite.
    curve = GingivalCurve([16, 16], _box_pairs()[:2], _box_pairs()[3:1:-1], 16, 0, 0, 0.0, 0.0)
    draft = _observable_curve_node(_box_pairs(), "suggested-rim")
    panel._suggested_rim = draft
    panel._suggestion = (panel._suggestion_key(), curve, panel._node_key(draft))
    panel.rim.setCurrentNode(draft)
    draft.SetNthControlPointPositionWorld(0, -3.5, 3.5, 0.0)
    before_pts = [list(p) for p in draft.points]
    GuideExportPanel._suggest_gingival(panel)
    assert panel.rim.currentNode() is draft
    assert draft.points == before_pts
    assert "sửa tay" in panel.status.text
    panel._executor.submit.assert_not_called()
    panel._watch(())


def test_gingival_suggestion_fail_closed_counterexamples(guide_inputs, monkeypatch, tmp_path):
    from ImplantVNLib.logic.guide_export_step import (
        GuideExportStep,
        GuideOptions,
        gingival_suggestion,
        run_pose_with_options,
    )
    from ImplantVNLib.logic.implant_edit import EditPose
    from ImplantVNLib.logic import guide_export_step as ges
    from ivn.guide import GuideError
    from ivn.guide_pipeline import GuidePipelineError, GuidePipelineSettings

    v, f, cap, params = guide_inputs
    closed = _closed_report()

    # Odd points (incomplete pair), < 2 pairs, off-IOS (> float32 precision), wrong jaw, invalid FDI, self-crossing pairs.
    off_surface = _box_pairs() + np.array([0.0, 0.0, -0.05])
    bad_cases = [
        (_box_pairs()[:2], 16, "upper"),
        (_box_pairs()[:3], 16, "upper"),
        (off_surface, 16, "upper"),
        (_box_pairs(), 46, "upper"),
        (_box_pairs(), 16, "lower"),
        (_box_pairs(), None, "upper"),
        (_box_pairs(), 19, "upper"),
        (_box_pairs()[[0, 1, 3, 2]], 16, "upper"),
    ]
    for pts, fdi, jaw in bad_cases:
        with pytest.raises(GuideError):
            gingival_suggestion((v, f), closed, pts, fdi, jaw, (0.0, 0.0))

    # Patched or unclosed hole in ROI blocks both gingival_suggestion and run_pose_with_options.
    for bad_report in ({"is_closed": True, "n_boundary_loops": 1}, {"is_closed": False, "n_boundary_loops": 0}):
        bad_closed = _closed_report(**bad_report)
        with pytest.raises(GuidePipelineError, match="lỗ"):
            gingival_suggestion((v, f), bad_closed, _box_pairs(), 16, "upper", (0.0, 0.0))

    curve, _ = gingival_suggestion((v, f), closed, _box_pairs(), 16, "upper", (0.0, 0.0))
    patched_closed = _closed_report(n_boundary_loops=1, is_closed=True)
    monkeypatch.setattr(ges, "prepare_pose", lambda *_a, **_kw: patched_closed)
    monkeypatch.setattr(ges.gp, "sleeve_input_for_pose", lambda *_a, **_kw: params["sleeves"][0])
    plan = EditPose((7.0, 0.0, 2.0), (0.0, 0.0, 1.0), 4.0, 10.0).to_plan()
    with pytest.raises(GuidePipelineError, match="lỗ"):
        run_pose_with_options(
            (v, f), plan, np.zeros((1000, 3)), GuidePipelineSettings("upper", 0.0, 0.001, 0.35, 1e-6, 1.0),
            tmp_path / "hole-roi", params["guide_preset_path"], False, GuideOptions(gingival_curve=curve),
        )

    # Open mesh passed directly to GuideExportStep without prepared_scan also fails closed.
    params_no_rim = dict(params)
    params_no_rim.pop("footprint_points_lps")
    with pytest.raises(GuidePipelineError, match="lỗ"):
        GuideExportStep().export(v, f[~cap], gingival_curve=curve, **params_no_rim)

    # Invalid edited rim must abort rather than silently falling back to gingival_curve.
    step = GuideExportStep()
    invalid_edited = np.array([[-6.5, -6.5, 0.0], [6.5, 6.5, 0.0], [6.5, -6.5, 0.0], [-6.5, 6.5, 0.0]])
    with pytest.raises(GuidePipelineError):
        step.export(v, f, footprint_points_lps=invalid_edited, gingival_curve=curve, **params_no_rim)
    assert step.last_result is None


# ---------------------------------------------------------------------------
# 4. Metadata/package checks & gate non-relaxation (thin wall / gap / self-int)
# ---------------------------------------------------------------------------
def test_package_metadata_rms_rejection_and_gates_not_relaxed(guide_inputs, tmp_path):
    from ImplantVNLib.logic.chairside_export import validate_package
    from ImplantVNLib.logic.guide_export_step import GuideExportStep, GuideOptions
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel
    from ivn.guide_body import GuideBodyError
    from ivn.guide_hug import Hugger, bsr_observed_hug_params
    from ivn.guide_pipeline import GuidePipelineError
    from ivn.guide_window import GingivalCurve, load_guide_preset

    v, f, _, params = guide_inputs
    preset = load_guide_preset(params["guide_preset_path"])
    options = GuideOptions(decimate=True, hugging=True)
    job = options.postprocess(0.35, preset)
    rim = params.pop("footprint_points_lps")
    curve = GingivalCurve([16, 16], rim[:2], rim[3:1:-1], 16, 0, 0, 0.0, 0.0)

    result = GuideExportStep().export(v, f, gingival_curve=curve, **params, **job)
    md = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert md["approval_implied"] is False
    assert md["review_status"] == "draft"
    assert md["requires_doctor_confirmation"] is True
    assert md["decimation"]["requested_fraction"] == 0.975
    assert md["decimation"]["faces_after"] <= md["decimation"]["faces_before"]
    assert md["hugging_parameters"]["target_gap_mm"] == 0.4
    assert md["hugging_parameters"]["reach_mm"] == pytest.approx(0.405)
    assert np.isfinite(md["hugging"]["initial_rms_gap_mm"]) and np.isfinite(md["hugging"]["rms_gap_mm"])
    summary_text = " ".join(GuideExportPanel._option_lines(md))
    assert "RMS" in summary_text and ("hội tụ" in summary_text or "chưa hội tụ" in summary_text)

    # Warning text when hugging does not converge.
    unconv_md = json.loads(json.dumps(md))
    unconv_md["hugging"]["converged"] = False
    unconv_md["hugging"]["exit_reason"] = "max_iterations"
    assert "chưa hội tụ" in " ".join(GuideExportPanel._option_lines(unconv_md))

    pdf = result.stl_path.with_name("report.pdf")
    pdf.write_bytes(b"%PDF-1.7\n%%EOF")
    validate_package(pdf.parent, pdf, 0.35, options=GuideOptions(True, True, curve))

    # Reject mismatched options, wrong edited rim, or tampered approval/RMS metadata.
    for bad_opts in (
        GuideOptions(False, True, curve),
        GuideOptions(True, False, curve),
        GuideOptions(True, True, None),
        GuideOptions(True, True, curve, edited_rim=rim + np.array([0.2, 0.0, 0.0])),
    ):
        with pytest.raises(ValueError):
            validate_package(pdf.parent, pdf, 0.35, options=bad_opts)

    tampered_dir = tmp_path / "tampered"
    tampered_dir.mkdir()
    (tampered_dir / "guide.stl").write_bytes(result.stl_path.read_bytes())
    t_pdf = tampered_dir / "report.pdf"
    t_pdf.write_bytes(pdf.read_bytes())
    for patch in (
        {"approval_implied": True},
        {"review_status": "approved"},
        {"hugging_parameters": {**md["hugging_parameters"], "target_gap_mm": 0.1}},
    ):
        bad_md = {**md, **patch}
        (tampered_dir / "metadata.json").write_text(json.dumps(bad_md), encoding="utf-8")
        with pytest.raises(ValueError):
            validate_package(tampered_dir, t_pdf, 0.35, options=GuideOptions(True, True, curve))

    # Gap gate is NOT relaxed: hugging that tries to pull below target gap fails closed.
    bad_hug_params = bsr_observed_hug_params(1.0 / 0.35, 1.5, 0.2)
    with pytest.raises((GuideBodyError, GuidePipelineError), match="khe hở|gập"):
        GuideExportStep().export(
            v, f, gingival_curve=curve, **{**params, "output_dir": tmp_path / "gap-viol"},
            hugging=Hugger(bad_hug_params, require_converged=False),
        )

    # Thin-wall gate is NOT relaxed: coarse grid where 2*spacing >= thickness fails closed.
    with pytest.raises((GuideBodyError, GuidePipelineError), match="thickness_mm|độ dày|cận|khe hở"):
        GuideExportStep().export(
            v, f, gingival_curve=curve,
            **{
                **params,
                "output_dir": tmp_path / "thin-viol",
                "settings": params["settings"].__class__("upper", 0.0, 0.001, 0.9, 1e-6, 1.0),
            },
        )

    # Self-intersection gate is NOT relaxed: hugging callback creating self-intersections fails closed.
    def _self_intersect_hug(vv, _ff, _ctx):
        out = vv.copy()
        out[: min(50, len(out))] *= -1.0
        return out

    with pytest.raises((GuideBodyError, GuidePipelineError)):
        GuideExportStep().export(
            v, f, gingival_curve=curve, **{**params, "output_dir": tmp_path / "selfint-viol"},
            hugging=_self_intersect_hug,
        )
