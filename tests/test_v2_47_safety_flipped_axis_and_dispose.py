"""V2-47. Directed implant axes in CBCT_LPS and S7 worker lifetime."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace

import numpy as np
import pytest

from ivn import guide_pipeline as gp
from tests.test_guide_pipeline import guide_inputs  # noqa: F401


@pytest.mark.parametrize("jaw,sign", [("upper", 1.), ("lower", -1.)])
@pytest.mark.parametrize("count,index", [(1, 0), (2, 1), (4, 0), (6, 3)])
def test_each_implant_must_oppose_occlusal_normal(jaw, sign, count, index):
    # Tilt a planar arch. The bad axis keeps the correct z vote, but its
    # projection onto the occlusal normal is +0.352 instead of -1.
    x, y = np.indices((40, 30)).reshape(2, -1)
    teeth = np.column_stack((.8*x, y, -.6*x)) + [8., -7., 21.]
    apical = sign * np.array([.6, 0., .8])
    axes = np.tile(apical, (count, 1))
    assert gp.check_jaw_orientation(jaw, axes, teeth_points_lps=teeth).status == "CONSISTENT"
    axes[index] = sign * np.array([-.96, 0., .28])
    check = gp.check_jaw_orientation(jaw, axes, teeth_points_lps=teeth)
    assert check.implant_fraction == (1. if sign > 0 else 0.)
    assert check.status == "WARNING" and check.jaw == jaw
    assert axes[index] @ check.occlusal_up_lps == pytest.approx(.352)


def test_perpendicular_axis_is_not_apical_even_with_a_valid_neighbour():
    x, y = np.indices((40, 30)).reshape(2, -1)
    teeth = np.column_stack((x, y, np.zeros_like(x)))
    axes = [(0., 0., -1.), (1., 0., 0.)]
    check = gp.check_jaw_orientation("lower", axes, teeth_points_lps=teeth)
    assert check.score == 0. and check.status == "WARNING"


@pytest.mark.parametrize("jaw,sign", [("upper", 1.), ("lower", -1.)])
@pytest.mark.parametrize("count", [1, 2, 4])
def test_no_pca_reversed_sleeve_blocks_before_clearance(guide_inputs, monkeypatch, jaw, sign, count):
    v, f, _, options = guide_inputs
    base, = options["sleeves"]
    sleeves = tuple(replace(base, plan=replace(
        base.plan, platform_lps=(7. + 12.*i, 0., 2.), axis_lps=(0., 0., -sign if i == 0 else sign)
    )) for i in range(count))
    options.update(sleeves=sleeves, settings=replace(options["settings"], jaw=jaw),
                   insertion_direction=(0., 0., sign), model_jaw=jaw)
    monkeypatch.setattr(gp, "check_sleeve_model", lambda *a, **kw: pytest.fail("invalid pose reached clearance"))
    with pytest.raises(gp.GuidePipelineError, match="xác nhận"):
        gp.run_guide_pipeline(v, f, **options)
    assert not options["output_dir"].exists()


@pytest.mark.parametrize("z", [0., .05])
def test_lower_axis_below_vote_threshold_still_needs_apical_sign(guide_inputs, z):
    v, f, _, options = guide_inputs
    base, = options["sleeves"]
    plan = replace(base.plan, axis_lps=(np.sqrt(1. - z*z), 0., z))
    # The axis agrees with this tilted insertion direction but not the jaw.
    options.update(sleeves=(replace(base, plan=plan),), insertion_direction=(.8, 0., -.6),
                   settings=replace(options["settings"], jaw="lower"))
    with pytest.raises(gp.GuidePipelineError, match=r"Sleeve\[0\].*xác nhận"):
        gp.run_guide_pipeline(v, f, prepare_only=True, **options)
    assert not options["output_dir"].exists()


@pytest.mark.parametrize("search", [False, True])
def test_sleeve_opposes_selected_insertion_despite_matching_z(guide_inputs, monkeypatch, search):
    v, f, _, options = guide_inputs
    base, = options["sleeves"]
    # Both z components are +0.6 but their dot product is -0.28.
    plan = replace(base.plan, platform_lps=(20., 0., 2.), axis_lps=(.8, 0., .6))
    options["sleeves"] = (replace(base, plan=plan),)
    direction = (-.8, 0., .6)
    if search:
        options["insertion_search"] = gp.InsertionSearch(options.pop("insertion_direction"), 60., 1, 4)
        monkeypatch.setattr(gp.insertion, "search_insertion_direction",
                            lambda *a, **kw: SimpleNamespace(direction=direction))
    else:
        options["insertion_direction"] = direction
    with pytest.raises(gp.GuidePipelineError, match="hướng lắp.*xác nhận"):
        gp.run_guide_pipeline(v, f, prepare_only=True, **options)
    assert not options["output_dir"].exists()


def test_dispose_reopen_serializes_native_work_and_drops_cancelled_results(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
    from ImplantVNLib.logic.multi_implant_step import MultiImplantStep

    entered, release, lock = Event(), Event(), Lock()
    active = peak = 0
    calls = []

    def request(name):
        def evaluate(cancel):
            nonlocal active, peak
            with lock:
                calls.append(name)
                active += 1
                peak = max(active, peak)
            try:
                if name == "old":
                    entered.set()
                    assert release.wait(5)  # simulate a native call ignoring cancellation
                    assert cancel.is_set()
                return name
            finally:
                with lock:
                    active -= 1
        return SimpleNamespace(evaluate=evaluate)

    old = MultiImplantStep()
    latest = None
    try:
        old.start(request("old"))
        running, token = old.future, old._cancel
        assert entered.wait(5)
        old.dispose()
        assert token.is_set() and not running.done()
        assert old.future is old.result is old.collect() is None
        with pytest.raises(RuntimeError):
            old.start(request("disposed"))
        for i in range(3):
            panel = MultiImplantStep()
            panel.start(request(i))
            queued, token = panel.future, panel._cancel
            panel.dispose()
            assert queued.cancelled() and token.is_set()
            assert panel.collect() is panel.result is None
        latest = MultiImplantStep()
        latest.start(request("new"))
        assert latest.collect() is None
        release.set()
        assert latest.future.result(timeout=5) == latest.collect() == "new"
        assert running.exception(timeout=5) is None
        assert old.collect() is old.result is None
        assert calls == ["old", "new"] and peak == 1
    finally:
        release.set()
        old.dispose()
        if latest is not None:
            latest.dispose()
