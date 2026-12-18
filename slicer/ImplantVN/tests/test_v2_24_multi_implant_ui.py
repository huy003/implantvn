"""S7 multi-implant draft unit tests with analytical geometry and delayed jobs."""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic import multi_implant_step as multi
from ImplantVNLib.logic.implant_edit import EditPose, PlacementEditError
from ImplantVNLib.ui.multi_implant_panel import _CAD, _LIMITS, MultiImplantPanel
from ivn import frames
from ivn.catalog import CatalogError
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.planner import AnatomyMasks
from tests.test_crown_eval import box


def _request(n=2, step=8., upper=False):
    affine = np.eye(4)
    affine[:3, 3] = (-40., -25., -20.)
    volume = Volume(np.zeros((51, 51, 81), np.float32), affine, (1.,)*3, "phantom")
    _, y, _ = np.indices(volume.data.shape)
    bone = LabelMap(abs(y-25) < 10, affine)
    canal = LabelMap(y == 13, affine)
    masks = AnatomyMasks(bone, None if upper else canal)
    rows = tuple(multi.Draft((11 if upper else 41)+i,
                             EditPose(((i-(n-1)/2)*step, 0., 4.), (0., 0., 1.), 4., 10., "sim-I"),
                             "sim-kit", "sim-S") for i in range(n))
    values = {key: value for key, _, value in _LIMITS + _CAD}
    return multi.AssessmentRequest("maxilla" if upper else "mandible", rows, multi.simulation_catalog(),
                                   np.eye(4), volume, masks, values)


@pytest.mark.parametrize("count", range(2, 7))
def test_all_pairs_and_standalone_draft(count):
    result = _request(count).evaluate(Event())
    assert result.path.compatible and result.blocked and result.bridge is None
    assert len(result.path.pairs) == count*(count-1)//2
    for pair in result.path.pairs:
        distance = (int(pair.implant.id_b)-int(pair.implant.id_a))*8
        assert pair.center_distance_mm == pair.platform_distance_mm == distance
        assert pair.implant.surface_distance_mm == pytest.approx(distance-4.)
        assert pair.implant.axis_angle_deg == 0.
        assert pair.sleeve.distance_mm == pytest.approx(distance-6.)
    assert all(c.canal_mm is not None and not c.violations for c in result.clearances)
    text = multi.describe(result)
    assert "nền 8.000 mm" in text and "sleeve 2.000 mm" in text and "BLOCKED" in text


def test_sleeve_collision_and_unknown_sinus():
    result = _request(step=5., upper=True).evaluate(Event())
    assert result.path.pairs[0].sleeve.overlap and result.blocked
    assert "sleeve_collision" in result.path.pairs[0].violations
    text = multi.describe(result)
    assert "VA CHẠM" in text and text.count("xoang UNKNOWN") == text.count("sinus_unknown") == 2
    pair, = result.path.pairs
    pair = replace(pair, sleeve=replace(pair.sleeve, penetration_depth_mm=None))
    incomplete = replace(result, path=replace(result.path, pairs=(pair,)))
    assert "độ xuyên UNKNOWN" in multi.describe(incomplete)


@pytest.mark.parametrize("seed", [0, 21, 46])
def test_independent_insertion_frame(seed):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    pose[:3, 3] = [5., 7., 19.]
    landmarks = frames.apply(pose, [[0, 0, 0], [0, 0, 2], [3, 0, 1]])
    np.testing.assert_allclose(multi.insertion_frame(landmarks), pose, atol=1e-12)
    with pytest.raises(PlacementEditError):
        multi.insertion_frame(np.zeros((3, 3)))
    with pytest.raises(frames.FrameError):
        replace(_request(), frame=np.diag([1., 1., -1., 1.])).evaluate(Event())


def test_fdi_order_kit_and_size_are_bound():
    assert multi.MAX_MULTI_SITES == 8
    assert multi.span("maxilla", [14, 16]) == (14, 15, 16)
    assert multi.span("mandible", [42, 32]) == (42, 41, 31, 32)
    assert len(multi.span("mandible", list(range(41, 48)))) == 7
    assert len(multi.span("mandible", list(range(41, 49)))) == 8
    for ids in ([44], [44, 44], [44, 24], [44, 49], [48, 47, 46, 45, 44, 43, 42, 41, 31]):
        with pytest.raises(ValueError):
            multi.span("mandible", ids)
    req = _request()
    a, b = req.rows
    for row in (replace(a, kit_ref="old"), replace(a, sleeve_ref="other"),
                replace(a, pose=a.pose.replaced(diameter_mm=3.7))):
        with pytest.raises((ValueError, CatalogError)):
            replace(req, rows=(row, b)).evaluate(Event())


def test_masks_bound_to_current_jaw():
    req = _request()
    ctx = SimpleNamespace(pathway="maxilla", masks={})
    bundle = SimpleNamespace(pathway="maxilla", volume_affine_lps=req.volume.affine, is_real=True,
                             masks=dict(maxilla_skull=req.masks.bone.data,
                                        mandibular_canal=req.masks.mandibular_canal.data))
    masks = multi.anatomy(bundle, ctx)
    assert masks.maxillary_sinus is None and masks.mandibular_canal is None
    bundle.masks["maxillary_sinus"] = np.zeros_like(masks.bone.data)
    result = replace(_request(upper=True), masks=multi.anatomy(bundle, ctx)).evaluate(Event())
    assert all(c.sinus_mm is None and "sinus_unknown" in c.violations for c in result.clearances)
    bundle.pathway = "mandible"
    with pytest.raises(ValueError):
        multi.anatomy(bundle, ctx)


def test_confirmed_waxup_through_combined_planner():
    req = _request(step=14., upper=True)
    a, b = req.rows
    centers = np.array([[-7., 0., 0.], [0., 0., 0.], [7., 0., 0.]])
    wax = multi.WaxUp(centers, centers[::2], box((-12, -5, 4), (12, 5, 5)),
                      box((-12, -5, -5), (12, 5, -4)), (), True)
    req = replace(req, rows=(a, replace(b, fdi=13)), wax_up=wax, values=dict(req.values, height=5.))
    with pytest.raises(ValueError):
        replace(req, wax_up=replace(wax, confirmed=False)).evaluate(Event())
    design, settings = wax.prepare(req.frame, (11, 12, 13), (11, 13), req.values)
    assert settings.min_gingival_gap_mm == req.values["gingival"]
    for support in (design.units[0], design.units[-1]):
        # Analytical perimeter of the generator's 90% cervical rectangle.
        rim = support.margin_lps - support.center_lps
        assert len(rim) == 32
        assert np.allclose(rim[:, 2], 2.5)
        assert np.all(np.isclose(abs(rim[:, 0]), .45*req.values["md"])
                      | np.isclose(abs(rim[:, 1]), .45*req.values["bl"]))
    out = req.evaluate(Event())
    assert out.blocked and all("sinus_unknown" in c.violations for c in out.clearances)
    assert out.bridge.requires_doctor_confirmation and out.bridge.status == "ESTIMATED"
    assert out.bridge.euler_characteristic == 2 and out.bridge.n_components == 1
    assert [s.sites for s in out.bridge.connectors] == [(11, 12), (12, 13)]


def test_cancellation_checked_inside_site_iteration():
    flag = Event()
    sites = iter(multi._Cancellable(_request().rows, flag))
    assert next(sites).fdi == 41
    flag.set()
    with pytest.raises(CancelledError):
        next(sites)


def test_completed_job_dropped_before_timer_poll():
    step = multi.MultiImplantStep()
    try:
        step.start(SimpleNamespace(evaluate=lambda _: "old bridge"))
        assert step.future.result(timeout=5) == "old bridge"
        step.invalidate()
        assert step.collect() is None and step.result is None
    finally:
        step.dispose()


def test_cancelled_worker_ignoring_event_cannot_replace_next_result():
    entered, release = Event(), Event()

    def slow(cancel):
        entered.set()
        release.wait(5)
        return "stale"

    step = multi.MultiImplantStep()
    try:
        step.start(SimpleNamespace(evaluate=slow))
        assert entered.wait(5)
        first = step._cancel
        step.start(SimpleNamespace(evaluate=lambda _: "new"))
        assert first.is_set() and step.collect() is None
        release.set()
        assert step.future.result(timeout=5) == step.collect() == "new"
        step.invalidate()
        assert step.result is step.collect() is None
        with pytest.raises(CancelledError):
            _request().evaluate(step._cancel)
    finally:
        release.set()
        step.dispose()


@pytest.mark.parametrize("changed", ["bundle", "step", "mode", "consultation", "editor", "intake", "closed"])
def test_context_revoked_before_publish(changed):
    panel = MultiImplantPanel.__new__(MultiImplantPanel)
    panel._disposed = False
    panel.bundle = object()
    panel.mode = "demo"
    gate = SimpleNamespace(is_intake_blocked=False)
    panel.editor = SimpleNamespace(gate=gate, edit_blocker=lambda: None)
    panel.owner = SimpleNamespace(editor=panel.editor, multi_box=SimpleNamespace(collapsed=False))
    s = panel.session = SimpleNamespace(demo_bundle=panel.bundle, current_step=7, gate=gate,
                                        workflow_mode="demo", layers=SimpleNamespace(mode="clinician"))
    assert panel.active()
    obj, key, value = {
        "bundle": (s, "demo_bundle", object()), "step": (s, "current_step", 6),
        "mode": (s, "workflow_mode", "audit"), "consultation": (s.layers, "mode", "patient_consultation"),
        "editor": (panel.owner, "editor", None), "intake": (gate, "is_intake_blocked", True),
        "closed": (panel.owner.multi_box, "collapsed", True),
    }[changed]
    setattr(obj, key, value)
    calls = []
    panel.invalidate = lambda: calls.append("cancel")
    panel._publish = lambda: calls.append("stale")
    panel._finish()
    assert calls == ["cancel"]
