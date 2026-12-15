"""V2-30 unit probes. scripts/slicer_tooth_seg_check.py exercises actual Qt/MRML."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.logic.tooth_seg_step import ToothSegStep
from ImplantVNLib.ui.tooth_seg_panel import ToothSegPanel, _labels
from ivn import frames
from ivn.tooth_isolate import ToothIsolationError


def _bundle(jaw):
    teeth = np.zeros((21, 11, 11), dtype=bool)
    teeth[2:19, 3:8, 3:8] = True
    return NS(case_id="synthetic", is_real=True, pathway="mandible" if jaw == "lower" else "maxilla",
              site_fdi=None, masks={f"{jaw}_teeth": teeth}, locks={}, volume_data=np.zeros_like(teeth),
              volume_affine_lps=np.diag([.5, .75, 1.25, 1.]))


class _Seeds:
    PositionDefined = 2

    def __init__(self, lps):
        self.ras = frames.lps_to_ras_points(lps)
        self.defined = len(self.ras)

    def GetScene(self):
        return self

    def GetParentTransformNode(self):
        return None

    def GetNumberOfControlPoints(self):
        return len(self.ras)

    def GetNthControlPointPositionStatus(self, index):
        return self.PositionDefined if index < self.defined else 0

    def GetNthControlPointPositionWorld(self, index, point):
        point[:] = self.ras[index]
        return True


@pytest.fixture
def panel():
    panel = object.__new__(ToothSegPanel)
    panel.session = ShellSession(workflow_mode="demo")
    panel.bundle = _bundle("lower")
    panel.session.load_demo_bundle(panel.bundle)
    panel.session.select_step(3)
    panel.jaw = "lower"
    panel._disposed = False
    panel._previews = []
    panel.future = None
    panel.fdi = NS(currentIndex=1, currentData=46)
    panel.timer = NS(start=lambda: None, stop=lambda: None)
    panel._sync = panel._stop_placement = lambda: None
    panel.status = NS(setText=lambda text: setattr(panel.status, "text", text),
                      clear=lambda: setattr(panel.status, "text", ""))
    panel.node = _Seeds(frames.apply(panel.bundle.volume_affine_lps, [5, 5, 10]))
    panel.seeds = NS(currentNode=lambda: panel.node)
    panel.shown = []
    panel._show = panel.shown.append
    with ToothSegStep() as panel.step:
        yield panel


@pytest.mark.parametrize("jaw,bone_key,teeth_id,bone_id", [
    ("upper", "maxilla_skull", 3, 1), ("lower", "mandible", 4, 2),
])
def test_restore_dental_labels_without_altering_source(jaw, bone_key, teeth_id, bone_id):
    bundle = _bundle(jaw)
    teeth = bundle.masks[f"{jaw}_teeth"]
    bundle.masks[bone_key] = ~teeth
    labels = _labels(bundle, jaw)
    assert labels.dtype == np.uint8
    np.testing.assert_array_equal(labels, np.where(teeth, teeth_id, bone_id))
    labels.fill(0)
    assert teeth.sum() == 425
    bundle.masks[bone_key][3, 4, 4] = True
    with pytest.raises(ValueError, match="chồng lấn"):
        _labels(bundle, jaw)
    bundle.masks[bone_key] = teeth[:-1]
    with pytest.raises(ValueError, match="lưới CBCT"):
        _labels(bundle, jaw)


def test_single_click_draft_null_neck_and_review_unchanged(panel):
    graph = panel.session.gate.graph
    before = deepcopy(vars(graph))
    panel._submit()
    tooth = panel.future.result(timeout=10)
    assert not panel.shown
    panel._finish()
    assert panel.shown == [tooth]
    assert tooth.volume_mm3 == pytest.approx(425 * .5 * .75 * 1.25)
    assert tooth.neck_lps is None and "chưa xác định" in panel.status.text
    assert "ESTIMATED" in panel.status.text and "draft_ai" in panel.status.text
    panel.cancel()
    assert not panel.status.text and panel.step.measurements() is None
    assert panel.session.gate.graph is graph and vars(graph) == before


def test_incomplete_competitor_and_wrong_jaw_clear_draft(panel):
    panel.node = _Seeds(frames.apply(panel.bundle.volume_affine_lps, [[5, 5, 10], [6, 6, 10]]))
    panel.node.defined = 1
    panel._submit()
    assert panel.future is None and "chưa đặt" in panel.status.text
    panel.node.defined = 2
    panel.fdi.currentData = 24
    panel._submit()
    assert panel.future is None and not panel.shown
    panel.fdi.currentData = 46
    panel.node.ras[1] = panel.node.ras[0]
    panel._submit()
    with pytest.raises(ToothIsolationError):
        panel.future.result(timeout=10)
    panel._finish()
    assert "Không tách" in panel.status.text and not panel.shown and panel.step.result is None


@pytest.mark.parametrize("change", ["seed", "case", "step", "patient", "fdi", "blocked", "masks"])
def test_finished_worker_not_yet_collected_is_discarded(panel, change):
    panel._submit()
    panel.future.result(timeout=10)
    if change == "seed":
        panel._invalidate()
    elif change == "case":
        panel.session.demo_bundle = _bundle("lower")  # Same case ID, different bundle.
    elif change == "step":
        panel.session.select_step(2)
    elif change == "patient":
        panel.session.layers = NS(mode="patient_consultation")
    elif change == "fdi":
        panel.fdi.currentData = 47
    elif change == "blocked":
        panel.session.gate.set_intake_blocked(["probe"])
    else:
        panel.bundle.masks.clear()
    panel._finish()
    assert panel.step.result is None and panel.future is None and not panel.shown and not panel.status.text
