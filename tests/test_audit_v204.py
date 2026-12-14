"""AUDIT-V204: independent counterexample probes for team/V2-04 (a540aaa). Synthetic, CBCT_LPS mm.

Product code is not modified. ``xfail(strict=True)`` marks open findings (see docs/audit/AUDIT_V204.md).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ivn import guide, guide_pipeline as gp
from ivn.decision.model import ImplantPlan
from tests.test_guide_pipeline import guide_inputs  # noqa: F401 - pytest fixture

_TET = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])


def _place(lip, rotation=np.eye(3), translation=np.zeros(3)):
    plan = ImplantPlan("standard", 4., 10., tuple(translation), tuple(-rotation[:, 2]), "none")
    return guide.place_sleeve(plan, guide.SleeveSpec(2., 4., 4., 0., lip))


def _tet(v):
    a, b, c, d = v
    return v if np.dot(np.cross(b - a, c - a), d - a) > 0 else v[[0, 2, 1, 3]]


# (lip, rim radius, rim height, axial sign of the outward normal). Every rim is on the convex hull.
_RIMS = [(False, 2., 0., -1.), (False, 2., 4., 1.), (True, 2., 0., -1.), (True, 3., 4., -1.), (True, 3., 5., 1.)]


@pytest.mark.parametrize("rim", _RIMS)
@pytest.mark.parametrize("kind", ["face", "edge", "vertex"])
def test_supporting_plane_grazes_rim_touch_and_one_nanometre_band(rim, kind):
    """Exact rim contact, then +-1e-6 mm along the outward normal of a supporting plane."""
    has_lip, r, z, axial = rim
    lip = guide.LipSpec(6., 1.) if has_lip else None
    rng = np.random.default_rng([int(r), int(z), int(has_lip), len(kind)])
    for _ in range(4):
        theta = rng.uniform(0, 2 * np.pi)
        # Keep the plane supporting. The lip's lower rim is on the hull only below atan(1/4) from the bottom rim.
        angle = rng.uniform(.03, .22) if (r, z) == (3., 4.) else rng.uniform(.5, 1.1)
        radial = np.array([np.cos(theta), np.sin(theta), 0.])
        tangent = np.cross([0., 0., 1.], radial)
        normal = np.cos(angle) * radial + axial * np.sin(angle) * np.array([0., 0., 1.])
        point = r * radial + z * np.array([0., 0., 1.])
        second = np.cross(normal, tangent)
        size = rng.uniform(.5, 6.)
        if kind == "face":
            corner = point - size * (.3 * tangent + .4 * second)
            base = [corner, corner + 2 * size * tangent, corner + 2 * size * second]
        elif kind == "edge":
            base = [point - .37 * size * tangent, point + .63 * size * tangent, point + size * normal + .3 * size * second]
        else:
            base = [point, point + size * normal + .5 * size * tangent, point + size * normal + .5 * size * second]
        v = np.vstack([base, np.mean(base, axis=0) + size * normal])
        rotation, shift = Rotation.random(random_state=rng).as_matrix(), rng.uniform(-450, 450, 3)
        placement = _place(lip, rotation, shift)
        for delta, status in ((0., "CONTACT"), (-1e-6, "COLLISION"), (1e-6, "CLEAR")):
            model = _tet(v + delta * normal) @ rotation.T + shift
            check = gp.check_sleeve_model(placement, model, _TET)
            assert check.status == status, (delta, check)
            if delta > 0:
                assert 0 < check.lower_bound_mm <= delta + 1e-10


def _solid_cylinder(p, z0, z1, radius):
    q = np.stack([np.hypot(p[..., 0], p[..., 1]) - radius, np.abs(p[..., 2] - (z0 + z1) / 2) - (z1 - z0) / 2], -1)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def _reference_gap(v, pieces):
    """Independent oracle: the signed distance to one cylinder is convex on a triangle (grid + SLSQP)."""
    n = 16
    grid = np.array([(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)])
    best = np.inf
    for face in _TET:
        a, b, c = v[face]
        for z0, z1, radius in pieces:
            def f(x):
                return float(_solid_cylinder(a + x[0] * (b - a) + x[1] * (c - a), z0, z1, radius))
            values = _solid_cylinder(a + grid[:, :1] * (b - a) + grid[:, 1:] * (c - a), z0, z1, radius)
            x = minimize(f, grid[values.argmin()], method="SLSQP", bounds=[(0, 1)] * 2,
                         constraints=[{"type": "ineq", "fun": lambda x: 1 - x.sum()}], options={"ftol": 1e-13}).x
            x = np.clip(x, 0, 1)
            best = min(best, float(values.min()), f(x / max(1., x.sum())))
    return best


def test_random_tetrahedra_never_false_clear():
    rng = np.random.default_rng(20261214)
    seen = set()
    for index in range(160):
        lip = guide.LipSpec(6., 1.) if index % 2 else None
        pieces = [(0., 4., 2.)] + ([(4., 5., 3.)] if lip else [])
        v = _tet(rng.uniform([-4, -4, -2], [4, 4, 7]) + rng.normal(0, rng.uniform(.3, 3), (4, 3)))
        truth = _reference_gap(v, pieces)
        rotation, shift = Rotation.random(random_state=rng).as_matrix(), rng.uniform(-200, 200, 3)
        check = gp.check_sleeve_model(_place(lip, rotation, shift), v @ rotation.T + shift, _TET)
        seen.add(check.status)
        assert check.status != "UNKNOWN", check
        if check.status == "CLEAR":
            assert 0 < check.lower_bound_mm <= truth + 1e-6
        elif truth > 1e-6:  # only a sleeve enclosed by the model may be blocked while the surface is away
            assert check.status == "COLLISION" and "Tâm" in check.reason, (truth, check)
    assert {"CLEAR", "COLLISION"} <= seen


def test_interrupted_final_measurement_publishes_nothing(guide_inputs, monkeypatch):  # noqa: F811
    v, f, _, options = guide_inputs
    original, calls = guide.sleeve_clearance_to_mesh, []

    def measure(*args, **kwargs):
        calls.append(True)
        if len(calls) > 1:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(guide, "sleeve_clearance_to_mesh", measure)
    with pytest.raises(KeyboardInterrupt):
        gp.run_guide_pipeline(v, f, **options)
    assert not options["output_dir"].exists()


def test_prepared_preview_blocks_nan_model_and_mutated_sleeve_list(guide_inputs):  # noqa: F811
    v, f, _, options = guide_inputs
    sleeves = list(options["sleeves"])
    prepared = gp.run_guide_pipeline(v, f, prepare_only=True, **dict(options, sleeves=sleeves))

    def publish():
        gp.export_guide_preview(options["output_dir"], prepared, label="draft", offset_source="test",
                                started=perf_counter())

    entry = sleeves[0]
    sleeves[0] = replace(entry, sleeve=replace(entry.sleeve, outer_diameter_mm=8.2))
    with pytest.raises(gp.GuidePipelineError, match="UNKNOWN"):
        publish()
    sleeves[0] = entry
    v[0, 0] = np.nan
    with pytest.raises(gp.GuidePipelineError, match="UNKNOWN"):
        publish()
    assert not options["output_dir"].exists()


@pytest.mark.parametrize("count", [299, 300, 301, 699, 700, 701])
@pytest.mark.parametrize("jaw", ["upper", "lower"])
def test_fraction_boundaries_survive_random_rigid_poses(count, jaw):
    """BSR 140275540: warn only for upper < 0.3 or lower > 0.7 (strict), independent of pose translation/azimuth."""
    rng = np.random.default_rng(count)
    z = np.r_[rng.uniform(.11, 1., count), rng.uniform(-1., .09, 1000 - count)]
    phi = rng.uniform(0, 2 * np.pi, 1000)
    rho = np.sqrt(1 - z * z)
    axes = np.c_[rho * np.cos(phi), rho * np.sin(phi), z][rng.permutation(1000)] * rng.uniform(.1, 9, (1000, 1))
    check = gp.check_jaw_orientation(jaw, axes)
    assert check.score == count / 1000 and check.jaw == jaw
    assert bool(check.warning) == (count < 300 if jaw == "upper" else count > 700)


@pytest.mark.parametrize("label", [None, "", "  ", "auto", "unknown", "both", 1])
def test_unusable_jaw_label_is_unknown_and_never_defaults_to_upper(label, monkeypatch):
    for axis in ([0., 0., 1.], [0., 0., -1.]):
        check = gp.check_jaw_orientation(label, axis)
        assert check.status == "UNKNOWN" and check.warning and check.jaw == label
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel

    bundle = NS(pathway=label)
    with pytest.raises(gp.GuidePipelineError, match="UNKNOWN"):
        GuideExportPanel._run_from_pose(bundle, None, (), None, .5, .05, .23)
    assert bundle.pathway == label


@pytest.mark.xfail(strict=True, reason="AUDIT-V204 P2-1: PCA check uses any() so one valid axis hides a reversed one")
def test_one_reversed_implant_among_several_is_flagged():
    teeth = np.array([(x, y, 0.) for x in range(40) for y in range(30)])
    check = gp.check_jaw_orientation("upper", [[0., 0., 1.]] * 3 + [[0., 0., -1.]], teeth_points_lps=teeth)
    assert check.warning


@pytest.mark.xfail(strict=True, reason="AUDIT-V204 P2-2: moving a closed-curve point does not bump MTime (Slicer 5.8.1)")
def test_panel_key_follows_rim_control_points(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
    from ImplantVNLib.logic.guide_export_step import GuideExportStep
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel

    class Curve:  # observed in real Slicer: SetNthControlPointPosition leaves GetMTime unchanged
        PositionDefined = 2
        points = [[0., 0., 0.], [10., 0., 0.], [10., 10., 0.]]
        GetID = staticmethod(lambda: "rim")
        GetMTime = staticmethod(lambda: 7)
        GetParentTransformNode = staticmethod(lambda: None)

        def GetNumberOfControlPoints(self):
            return len(self.points)

        def GetNthControlPointPositionStatus(self, _i):
            return self.PositionDefined

        def GetNthControlPointPositionWorld(self, i, out):
            out[:] = self.points[i]
            return 1

    node = Curve()
    panel = object.__new__(GuideExportPanel)
    panel.step = GuideExportStep()
    panel.session = NS(demo_bundle=NS(pathway="mandible"), demo_mode=False, current_real_pose=lambda: None)
    panel.ios_provider = panel._preview_inputs = panel._preview_future = None
    panel.rim = NS(currentNode=lambda: node)
    panel.status, panel.preview_button = Mock(), Mock()
    panel.refresh()
    panel.last_result = object()
    node.points = [[0., 0., 0.], [25., 3., 0.], [10., 10., 0.]]
    panel.refresh()
    assert panel.last_result is None
