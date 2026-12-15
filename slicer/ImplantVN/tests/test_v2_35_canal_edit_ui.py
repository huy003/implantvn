"""V2-35 unit probes. The two-bundle Qt/MRML flow lives in slicer_canal_edit_check.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic.canal_step import CanalStepError, _check_fov, build_canal_draft
from ImplantVNLib.logic.implant_edit import EditPose
from ImplantVNLib.ui.canal_panel import _CanalTimer
from ivn import safety_link
from ivn.geom.grid import GeometryError


@pytest.mark.parametrize("axis,normal", [
    ((1, 0, 0), (0, 1, 0)),
    ((0, 0, -1), (1, 0, 0)),
    ((0.6, 0.8, 0), (0.8, -0.6, 0)),
])
def test_draft_gap_is_k10_lower_bound_after_drag_and_resize(axis, normal):
    implant = EditPose((1, -3, 4), axis, 4, 10)
    lateral = np.cross(axis, normal)
    middle = np.array(implant.platform_lps) + 5 * np.array(axis) + 6 * np.array(normal)
    points = [middle - 3 * lateral, middle.copy(), middle + 3 * lateral]
    original = build_canal_draft(points, 1.5, input_frame="CBCT_LPS")
    assert original.implant_gap_mm(None) is None
    assert original.implant_gap_mm(implant) == pytest.approx(6 - 2 - 1.5, abs=1e-9)

    # Equal chords. On the first half the normal offset is 6-u-u²+u³,
    # minimum 5 at u=1. max |C''|=4, hence 8 intervals at the K2 0.01 mm tolerance.
    points[1] -= normal
    for radius in (1.5, 2.2, 3.0, 3.4):
        draft = build_canal_draft(points, radius, input_frame="CBCT_LPS")
        expected = 5 - 2 - radius - 4 / (8 * 8**2)
        assert draft.implant_gap_mm(implant) == pytest.approx(expected, abs=1e-9)
        assert draft.status == "ESTIMATED" and draft.requires_doctor_confirmation
    assert original.implant_gap_mm(implant) == pytest.approx(2.5, abs=1e-9)


@pytest.mark.parametrize("metric", [None, np.nan, np.inf])
def test_unknown_k10_metric_cannot_become_a_clearance(monkeypatch, metric):
    def unknown(plan, config, *, error_budget_mm):
        assert config.canal.path is draft.path
        key = "clearance_canal_path_mm"
        return safety_link.SafetyMetrics({key: metric}, {key: "unavailable"})

    draft = build_canal_draft([[0, 0, 0], [0, 1, 0]], 1.5, input_frame="CBCT_LPS")
    monkeypatch.setattr(safety_link, "measure_safety", unknown)
    with pytest.raises(CanalStepError, match="unavailable"):
        draft.implant_gap_mm(EditPose((0, 0, 3), (0, 1, 0), 4, 10))


@pytest.mark.parametrize("radius", [-np.inf, -1, 0, np.nan, np.inf])
def test_invalid_radius_never_produces_a_draft(radius):
    with pytest.raises((CanalStepError, GeometryError)):
        build_canal_draft([[1, 0, 0], [4, 0, 0]], radius, input_frame="SLICER_RAS")


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("side", (0, 1))
def test_fov_uses_inclusive_voxel_extent_without_rounding(axis, side):
    # Non-zero extent, 90° rotation, translation and unequal spacing.
    affine = np.array([[0, -0.5, 0, 20], [0.25, 0, 0, -8], [0, 0, 2, 5], [0, 0, 0, 1]])
    extent = (2, 15, 3, 20, 6, 12)
    ijk = np.array([8., 9., 10.])
    ijk[axis] = extent[axis * 2 + side]
    inside = affine[:3, :3] @ ijk + affine[:3, 3]
    _check_fov(inside[None], affine, extent)
    ijk[axis] += 1e-6 if side else -1e-6
    outside = affine[:3, :3] @ ijk + affine[:3, 3]
    with pytest.raises(CanalStepError, match="2.*FOV"):
        _check_fov(np.stack([inside, outside]), affine, extent)


def test_timer_retired_callbacks_cannot_apply_or_consume_next_edit():
    queued, calls = [], []
    timer = _CanalTimer(lambda delay, callback: queued.append(callback))
    timer.timeout.connect(lambda: calls.append("draft"))
    timer.timeout.connect(lambda: calls.append("session"))
    timer.start(0)
    timer.stop()
    timer.start(0)
    timer.start(0)
    queued[0]()
    queued[1]()
    assert timer.pending and not calls
    queued[2]()
    queued[2]()
    assert not timer.pending and calls == ["draft", "session"]
    timer.start(0)
    timer.stop()
    queued[-1]()
    assert calls == ["draft", "session"]


def test_reentrant_dispose_stops_the_session_listener():
    queued = []
    timer = _CanalTimer(lambda delay, callback: queued.append(callback))
    timer.timeout.connect(timer.stop)
    timer.timeout.connect(lambda: pytest.fail("stale sync"))
    timer.start(0)
    queued.pop()()
