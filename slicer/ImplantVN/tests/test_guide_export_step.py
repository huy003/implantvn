"""Offline adapter tests using synthetic world-space markups and IOS geometry."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic import guide_export_step
from ImplantVNLib.ui.guide_export_panel import EXPORT_BUTTON_TEXT, attach_guide_export_panel
from ivn.frames import lps_to_ras_points
from ivn.guide_pipeline import AutoWindows, GuidePipelineError, InsertionSearch
from ivn.guide_window import ToothLandmarks
from tests.test_guide_pipeline import guide_inputs


class ClosedCurveNode:
    PositionDefined = 2

    def __init__(self, points_lps):
        self.ras = lps_to_ras_points(points_lps)

    def GetParentTransformNode(self):
        return None

    def GetCurveClosed(self):
        return True

    def GetNumberOfControlPoints(self):
        return len(self.ras)

    def GetNthControlPointPositionStatus(self, index):
        return self.PositionDefined if index < len(self.ras) else 0

    def GetNthControlPointPositionWorld(self, index, point):
        point[:] = self.ras[index]
        return True


def test_registered_step_exports_from_closed_curve_with_auto_window_and_searched_axis(guide_inputs):
    vertices, faces, _, params = guide_inputs
    session = SimpleNamespace()
    step = guide_export_step.register_guide_export_step(session)
    assert guide_export_step.register_guide_export_step(session) is step
    assert guide_export_step.STEP_INDEX == 7
    assert callable(attach_guide_export_panel) and "RESEARCH ONLY" in EXPORT_BUTTON_TEXT

    rim = ClosedCurveNode(params.pop("footprint_points_lps"))
    params.pop("windows")
    axis = params.pop("insertion_direction")
    result = step.export(
        vertices, faces, footprint_node=rim, insertion_search=InsertionSearch(axis, 0.0, 1, 1),
        auto_windows=AutoWindows((ToothLandmarks(16, (-1.1, 0.0, -1.1), (1.1, 0.0, -1.1)),), 0),
        **params,
    )
    assert step.last_result is result
    assert result.metadata["ios_close"]["status"] == "NOT_NEEDED"
    assert result.metadata["insertion_search_tilt_deg"] == 0.0
    assert result.metadata["insertion"]["direction"] == (0.0, 0.0, 1.0)
    assert result.metadata["auto_windows"]["selected_fdi"] == (16,)
    assert result.guide.windows[0].size_mm == pytest.approx((1.98, 7.25, 4.5))
    np.testing.assert_array_equal(result.guide.windows[0].matrix_lps[:3, 3], [0.0, 0.0, -1.1])
    assert result.stl_path.is_file() and result.metadata_path.is_file()

    params["output_dir"] = params["output_dir"].with_name("failed")
    with pytest.raises(GuidePipelineError, match="ít nhất 3 điểm"):
        step.export(vertices, faces, footprint_node=ClosedCurveNode([(1, 2, 3), (2, 2, 3)]), **params)
    assert step.last_result is None
    assert not params["output_dir"].exists()
