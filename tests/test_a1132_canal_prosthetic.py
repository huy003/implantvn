"""A11-32 — kiểm tra khoảng đứt trên mask gốc và vòng đời phục hình thủ công."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ivn.canal import CanalPath, canal_continuity_from_mask, centerline_from_mask
from ivn.decision import Constraint
from ivn.decision.adapter import AdapterMeasurementConfig, build_candidate
from ivn.decision.constraints import filter_feasible
from ivn.geom.geometry import CanalContinuity
from ivn.geom.grid import GeometryError, LabelMap
from ivn.guide import DrillKitSpec
from ivn.pano import ArchCurve
from ivn.planner import plan_with_diagnostics
from ivn.safety_link import (
    CanalSafetyConfig, DrillSafetyConfig, PairSafetyConfig, SafetyLinkConfig, SafetyLinkError, measure_safety,
)
from tests.test_safety_link import SLEEVE, _plan, _planner_input, _r46_safety, _solid, _straight_canal, r46

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))


def _stations(angle=0.0):
    # Cung thẳng cục bộ, bước 0.5 mm. Gốc LPS lệch xa đường giữa.
    c, s = np.cos(angle), np.sin(angle)
    affine = np.array([[0.5 * c, -s, 0, 50], [0.5 * s, c, 0, 20], [0, 0, 2, 3], [0, 0, 0, 1]])
    mask = np.zeros((4, 3, 21), bool)
    mask[1, 1, 1:9] = mask[1, 1, 13:20] = True
    mask[1, 1, 3:6] = False
    arc = np.arange(21) * 0.5
    points = np.column_stack((np.arange(21), np.ones(21), np.full(21, 3))) @ affine[:3, :3].T + affine[:3, 3]
    arch = ArchCurve(points, arc, points, np.tile([c, s, 0], (21, 1)),
                     np.tile([s, -c, 0], (21, 1)), 10.0, 5.0, "lower")
    return LabelMap(mask, affine), arch


@pytest.mark.parametrize("angle", [0, 0.7, -0.4])
def test_raw_mask_gap_and_sides_oblique(angle):
    mask, arch = _stations(angle)
    qc = canal_continuity_from_mask(mask, arch, site_s_mm=2.25, window_mm=0, max_gap_mm=1.5)
    assert qc.sides == (0, -1, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0)
    assert qc.site_index == 4.5 and qc.require_continuous() == 1.5
    left = canal_continuity_from_mask(mask, arch, site_s_mm=8, window_mm=10, max_gap_mm=0)
    assert left.site_side == 1 and left.require_continuous() == 0
    with pytest.raises(GeometryError, match="canal_terminal"):
        canal_continuity_from_mask(mask, arch, site_s_mm=6, window_mm=10, max_gap_mm=10).require_continuous()
    with pytest.raises(GeometryError, match="canal_gap"):
        # Hai đầu cùng ở một mảnh: Dijkstra cục bộ không phát hiện được mảnh còn thiếu.
        ends = arch.sample_points_lps[[1, 2]] - [0, 0, 4]
        centerline_from_mask(mask, *ends, canal_continuity=replace(qc, max_gap_mm=1.49))


def test_mask_gap_blocks_even_smooth_path_drill_and_finite_mask_but_not_pairs():
    mask, arch = _stations()
    # Smooth canal path aligned with the _stations() mask axis (x in [50..60], y=21, z=5, r=1)
    smooth_path = CanalPath(np.array([[50.0, 21.0, 5.0], [60.0, 21.0, 5.0]], dtype=np.float64), radii_mm=1.0)
    plan = _plan(platform=(51.0, 21.0, -9.0))
    canal = CanalSafetyConfig.from_mask(
        smooth_path, mask, arch, site_s_mm=1, window_mm=0.25, max_gap_mm=1.49,
        drill=DrillSafetyConfig(SLEEVE, DrillKitSpec(drill_tip_length_mm=3)),
    )
    pairs = PairSafetyConfig((_solid("other", (61.0, 21.0, -9.0)),), 7, 20)
    cfg = SafetyLinkConfig(canal, pairs)
    result = measure_safety(plan, cfg, error_budget_mm=0.2, mask_canal_supplied=True, mask_canal_effective_mm=4)
    for key in SafetyLinkConfig(canal).enabled_metric_names():
        assert result.metrics[key] is None and "canal_gap" in result.reasons[key]
    assert result.metrics["pair_min_surface_distance_mm"] == pytest.approx(6)
    # Ngoài cửa sổ, vẫn giữ cận dưới thân và mũi khoan như trước.
    outside = replace(canal, canal_continuity=replace(canal.canal_continuity, window_mm=0.24))
    measured = measure_safety(plan, SafetyLinkConfig(outside), error_budget_mm=0.2)
    assert measured.metrics["clearance_canal_path_effective_mm"] == pytest.approx(0.8)
    assert measured.metrics["clearance_canal_min_effective_mm"] == pytest.approx(-2.2)


def test_gap_rejects_candidates_in_both_planner_and_adapter(r46):
    vol, masks, _, _ = r46
    base = _r46_safety()
    evidence = CanalContinuity((-1, 0, 0, -1), 0.5, 1.5, -1, 0, 0.9)
    safety = replace(base, canal=replace(base.canal, canal_continuity=evidence))
    candidates = plan_with_diagnostics(_planner_input(r46, safety)).candidates
    assert candidates
    metric = "clearance_canal_min_effective_mm"
    constraint = Constraint("gap", metric, ">=", -100, source="synthetic-test")
    cfg = AdapterMeasurementConfig(error_budget_mm=1, min_wall_mm=1.5, bl_dir_lps=(1, 0, 0), depths_mm=(0.0,))
    for candidate in candidates:
        adapter = build_candidate(
            candidate.id, candidate.plan, vol, {"bone": masks.bone, "mandibular_canal": masks.mandibular_canal},
            metric_names=(metric,), config=cfg, safety=safety,
        )
        assert candidate.metrics[metric] is adapter.metrics[metric] is None
        assert not filter_feasible([candidate], [constraint])[0]
        assert not filter_feasible([adapter], [constraint])[0]


def test_invalid_and_empty_canal_samples_fail_closed():
    mask, arch = _stations()
    with pytest.raises(SafetyLinkError, match="canal_continuity"):
        CanalSafetyConfig(_straight_canal(), canal_continuity=False)
    bad_s = arch.sample_s_mm.copy()
    bad_s[1] += 0.2
    with pytest.raises(GeometryError, match="cách đều"):
        canal_continuity_from_mask(mask, replace(arch, sample_s_mm=bad_s), site_s_mm=1, window_mm=0, max_gap_mm=1)
    mask.data[:] = False
    cfg = CanalSafetyConfig.from_mask(_straight_canal(), mask, arch, site_s_mm=1, window_mm=0, max_gap_mm=1)
    result = measure_safety(_plan(), SafetyLinkConfig(cfg), error_budget_mm=0)
    assert all(v is None for v in result.metrics.values())
    assert "canal_terminal" in result.reasons["clearance_canal_min_effective_mm"]


def test_audit_keeps_manual_nodes_state_until_case_switch():
    from ImplantVNLib.ui.prosthetic_panel import ProstheticPanel

    session = SimpleNamespace(demo_bundle=object(), demo_mode=False, real_fdi_confirmed=None,
                              current_real_pose=Mock(return_value=None))
    panel = ProstheticPanel(session, lambda: "", lambda: None)
    presenter = panel.presenter
    margin, bottom = Mock(), Mock()
    presenter.state.margin, presenter.state.crown_bottom = margin, bottom
    nodes = [Mock(), Mock()]
    panel._nodes.extend(nodes)
    session.real_fdi_confirmed = 46
    panel.refresh()
    session.current_real_pose.return_value = object()
    panel.refresh()
    assert panel.presenter is presenter and panel._nodes == nodes
    assert presenter.state.margin is margin and presenter.state.crown_bottom is bottom
    for node in nodes:
        node.GetScene().RemoveNode.assert_not_called()
    session.demo_bundle = object()
    panel.refresh()
    assert panel.presenter is not presenter and not panel._nodes
    for node in nodes:
        node.GetScene().RemoveNode.assert_called_once_with(node)
