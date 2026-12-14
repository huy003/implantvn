"""R16 and R31-03. Synthetic geometry in CBCT_LPS millimetres."""
from __future__ import annotations

import math
from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames, guide, guide_pipeline as gp
from ivn.decision.model import ImplantPlan
from tests.test_guide_pipeline import guide_inputs
from tests.test_mesh_offset import box


def _placement(rotation, translation, lip=None):
    plan = ImplantPlan("standard", 4., 10., tuple(translation), tuple(-rotation[:, 2]), "none")
    return guide.place_sleeve(plan, guide.SleeveSpec(2., 4., 4., 0., lip))


@pytest.mark.parametrize("orientation", ["flank", "cap", "lip"])
@pytest.mark.parametrize("gap,status", [(0., "CONTACT"), (-0.125, "COLLISION"), (0.125, "CLEAR")])
def test_offset_large_faces_and_arbitrary_rigid_poses(orientation, gap, status):
    # No vertex in the sleeve. The near point is not a barycentric grid node.
    lip = None
    if orientation == "flank":
        v, f = box((2., 8., 7.))
        v += (4. + gap, .365, 1.77)
    elif orientation == "cap":
        v, f = box((8., 7., 2.))
        v += (.365, 1.77, -2. - gap)
    else:
        lip = guide.LipSpec(6., 1.)
        v, f = box((2., 7., .3))
        v += (5. + gap, .365, 4.5)
    rng = np.random.default_rng(164)
    for r in [np.eye(3), *Rotation.random(4, random_state=rng).as_matrix()]:
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = r, rng.uniform(-450, 450, size=3)
        frames.assert_rigid(transform)
        p = _placement(r, transform[:3, 3], lip)
        result = gp.check_sleeve_model(p, frames.apply(transform, v), f)
        assert result.status == status, result
        assert result.min_signed_mm == pytest.approx(gap, abs=2e-12)
        if gap > 0:
            assert 0 < result.lower_bound_mm <= gap + 2e-12


def test_enclosure_and_hidden_contact_after_crop():
    p = _placement(np.eye(3), np.zeros(3))
    v, f = box((12., 11., 10.))
    result = gp.check_sleeve_model(p, v, f)
    assert result.status == "COLLISION" and result.min_signed_mm == pytest.approx(-8.)
    original = (v + [14., 0., 0.], f[:-1])
    moved = v + [18., 0., 0.]
    assert gp.check_sleeve_model(p, moved, f).status == "CLEAR"
    assert gp.check_sleeve_model(p, moved, f, original_scan=original).status == "CONTACT"
    assert gp.check_sleeve_model(p, moved, f, original_scan=(v, f)).status == "COLLISION"


@pytest.mark.parametrize("failure", ["missing", "open", "collapsed", "nan", "reversed", "cancelled", "no_bound"])
def test_unavailable_measurement_is_unknown(failure, monkeypatch):
    p = _placement(np.eye(3), np.zeros(3))
    v, f = box((1., 2., 3.))
    v += 10
    if failure == "missing":
        v, f = None, None
    elif failure == "open":
        f = f[:-1]
    elif failure == "collapsed":
        f[0, 0] = f[0, 1]
    elif failure == "nan":
        v[0, 0] = np.nan
    elif failure == "reversed":
        f = f[:, ::-1]
    else:
        def fail(*args, **kwargs):
            if failure == "cancelled":
                raise RuntimeError("cancelled")
            return guide.SleeveClearance(100, (0, 0, 0), 1, 0, "vertices", None)
        monkeypatch.setattr(guide, "sleeve_clearance_to_mesh", fail)
    result = gp.check_sleeve_model(p, v, f)
    assert result.status == "UNKNOWN"
    assert result.min_signed_mm is result.lower_bound_mm is None


@pytest.mark.parametrize("n", [299, 300, 301, 699, 700, 701])
def test_strict_fraction_and_model_fallback(n):
    # Columns of rigid poses, not their translations. 1000 samples to probe 0.001 either side.
    axes = np.repeat(np.eye(4)[None], 1000, axis=0)
    axes[:, :3, 3] = np.arange(3000).reshape(-1, 3)
    axes[:n, :3, :3] = Rotation.from_rotvec([.4, .5, -.9]).as_matrix()
    axes[n:, :3, :3] = Rotation.from_rotvec([2.4, -.5, .3]).as_matrix()
    for jaw, conflict in (("upper", n < 300), ("lower", n > 700)):
        check = gp.check_jaw_orientation(jaw, axes)
        assert check.jaw == jaw
        assert check.score == check.implant_fraction == n / 1000
        assert bool(check.warning) == conflict
        with_model = gp.check_jaw_orientation(jaw, axes[:, :3, 2], model_jaw="lower")
        fallback = 300 <= n <= 700
        assert (with_model.source == "model_label") == fallback
        assert with_model.score == (0. if fallback else n / 1000)


def test_normalized_z_strictly_above_tenth_and_area_weighted_model():
    def axis(z):
        return (math.sqrt(1 - z*z), 0., z)
    axes = [axis(np.nextafter(.1, 0.)), axis(.1), axis(np.nextafter(.1, 1.))]
    assert gp.check_jaw_orientation("lower", axes).implant_fraction == 1 / 3
    # Opposite triangles of areas 4 and 1. The first points down.
    v = np.array([[0., 0., 0.], [0., 2., 0.], [4., 0., 0.], [1., 0., 0.]])
    f = np.array([[0, 1, 2], [0, 3, 1]])
    for evidence in (None, [], axes):
        check = gp.check_jaw_orientation("lower", evidence, model_vertices_lps=v, model_faces=f)
        assert check.score == .8 and check.source == "model_area" and check.warning
    assert gp.check_jaw_orientation("upper", []).status == "UNKNOWN"
    assert gp.check_jaw_orientation("upper", [0., 0., 1.], model_jaw="lower").warning
    assert gp.check_jaw_orientation("upper", [0., 0., 0.]).status == "UNKNOWN"
    assert gp.check_jaw_orientation("upper", np.diag([-1, 1, 1, 1])).status == "UNKNOWN"


@pytest.mark.parametrize("jaw,sign", [("upper", 1.), ("lower", -1.)])
def test_declared_jaw_retained_despite_axis_reversal(jaw, sign):
    rot = Rotation.from_rotvec([.4, -.35, .23]).as_matrix()
    points = np.array([(x, y, 0.) for x in range(40) for y in range(30)]) @ rot.T + [9., -7., 52.]
    axis = sign * rot[:, 2]
    ok = gp.check_jaw_orientation(jaw, axis, teeth_points_lps=points)
    reversed_axis = gp.check_jaw_orientation(jaw, -axis, teeth_points_lps=points)
    assert ok.status == "CONSISTENT" and not ok.warning
    assert reversed_axis.jaw == ok.jaw == jaw
    assert reversed_axis.status == "WARNING" and "xác nhận" in reversed_axis.warning
    np.testing.assert_allclose(ok.occlusal_up_lps, -axis)
    np.testing.assert_array_equal(reversed_axis.occlusal_up_lps, ok.occlusal_up_lps)
    assert gp.check_jaw_orientation(None, axis, teeth_points_lps=points).status == "UNKNOWN"
    assert gp.check_jaw_orientation(jaw, axis, teeth_points_lps=points*0).status == "UNKNOWN"
    # LPS z vote agrees but the implant points along the occlusal normal.
    tilted = np.array([-axis[0], -axis[1], .2 * sign])
    assert gp.check_jaw_orientation(jaw, tilted, teeth_points_lps=points).warning


def test_prepared_preview_remeasures_current_model(guide_inputs):
    v, f, _, options = guide_inputs
    prepared = gp.run_guide_pipeline(v, f, prepare_only=True, **options)
    assert prepared.metadata["sleeve_model"][0]["min_signed_mm"] == pytest.approx(.7)
    v[:, 0] += 1
    with pytest.raises(gp.GuidePipelineError, match="COLLISION"):
        gp.export_guide_preview(options["output_dir"], prepared, label="draft", offset_source="test",
                                started=perf_counter())
    assert not options["output_dir"].exists()


def test_unknown_on_final_measurement_blocks_stl_even_with_warnings_off(guide_inputs, monkeypatch):
    v, f, _, options = guide_inputs
    original = guide.sleeve_clearance_to_mesh
    calls = []

    def measure(*args, **kwargs):
        calls.append(True)
        if len(calls) > 1:
            raise RuntimeError("cancelled")
        return original(*args, **kwargs)

    monkeypatch.setattr(guide, "sleeve_clearance_to_mesh", measure)
    with pytest.raises(gp.GuidePipelineError, match="UNKNOWN.*cancelled"):
        gp.run_guide_pipeline(v, f, **options, extra_metadata={"warnings_enabled": False,
                              "sleeve_model": [{"status": "CLEAR"}]})
    assert len(calls) == 2
    assert not options["output_dir"].exists()


def test_pose_sleeve_or_jaw_change_disallows_reuse(guide_inputs):
    v, f, _, options = guide_inputs
    entry, = options["sleeves"]
    for changed, reason in (
        (replace(entry, plan=replace(entry.plan, platform_lps=(6.3, 0., 2.))), "CONTACT"),
        (replace(entry, sleeve=replace(entry.sleeve, outer_diameter_mm=8.2)), "COLLISION"),
    ):
        with pytest.raises(gp.GuidePipelineError, match=reason):
            gp.run_guide_pipeline(v, f, **dict(options, sleeves=(changed,)))
    for jaw in ("lower", None):
        with pytest.raises(gp.GuidePipelineError, match="xác nhận"):
            gp.run_guide_pipeline(v, f, **dict(options, settings=replace(options["settings"], jaw=jaw)))
    assert not options["output_dir"].exists()


def test_kit_change_invalidates_last_step_even_on_failure(guide_inputs, monkeypatch):
    from pathlib import Path
    from ivn.catalog import CatalogReview, HandpiecePreset, ReviewedImplant, ReviewedSleeve

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
    from ImplantVNLib.logic.guide_export_step import GuideExportStep

    step = GuideExportStep()
    v, f, _, opts = guide_inputs
    entry, = opts.pop("sleeves")
    plan = replace(entry.plan, catalog_ref="I")

    def select(ref, outer):
        hp = HandpiecePreset("H", ref, 19., 31., "synthetic")
        kit = guide.DrillKitSpec(.5, (18., 26.), ref, ("I",), hp)
        review = CatalogReview("1", (), (ReviewedImplant("I", 4., 3., 10.),),
                               (ReviewedSleeve("S", (2., outer, 4., 1.), None),), ref, hp)
        sleeve = replace(entry.sleeve, outer_diameter_mm=outer)
        return dict(sleeves=(replace(entry, plan=plan, sleeve=sleeve),), kit=kit, catalog_review=review)

    first, second = select("A", 6.6), select("B", 8.2)
    step.export(v, f, **opts, **first)
    assert step.last_result.metadata["kit_ref"] == "A"
    assert step.last_result.metadata["sleeve_model"][0]["status"] == "CLEAR"
    opts["output_dir"] = opts["output_dir"].with_name("next")
    with pytest.raises(gp.GuidePipelineError, match="kit"):
        step.export(v, f, **opts, **dict(first, kit=second["kit"]))
    assert step.last_result is None
    with pytest.raises(gp.GuidePipelineError, match="COLLISION"):
        step.export(v, f, **opts, **second)
    assert step.last_result is None and not opts["output_dir"].exists()


@pytest.mark.parametrize("delta,status", [(0., "CONTACT"), (-.01, "COLLISION"), (.01, "CLEAR")])
def test_slanted_face_touches_rim_between_samples(delta, status):
    # For cylinder rho <= 2, 0 <= z <= 4, x - z*tan(angle) <= 2,
    # equality only at (2, 0, 0). Moving the box by delta along X shifts
    # the supporting plane by delta*cos(angle).
    p = _placement(np.eye(3), np.zeros(3))
    v, f = box((1., 7., 7.))
    v[:, 0] += 1.
    transform = np.eye(4)
    transform[:3, 3] = [2. + delta, .237, 0.]
    for angle in (.2, .38, np.pi / 4, 1., 1.39):
        transform[:3, :3] = Rotation.from_rotvec([0., angle, 0.]).as_matrix()
        frames.assert_rigid(transform)
        model = frames.apply(transform, v)
        check = gp.check_sleeve_model(p, model, f)
        assert check.status == status, check
        if delta > 0:
            assert check.min_signed_mm == pytest.approx(delta * math.cos(angle), abs=1e-12)


def test_panel_blocks_unlabelled_jaw_and_invalidates_manual_inputs(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
    from ImplantVNLib.logic.guide_export_step import GuideExportStep
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel

    panel = object.__new__(GuideExportPanel)
    panel.step = GuideExportStep()
    bundle = NS(pathway="mandible")
    panel.session = NS(demo_bundle=bundle, demo_mode=False, current_real_pose=lambda: None)
    panel.ios_provider = panel._preview_inputs = panel._preview_future = None
    panel.fields = {"outer": (NS(text="6.6"), "outer")}
    panel.opening_side = NS(currentIndex=1)
    panel.status, panel.preview_button = Mock(), Mock()
    panel.refresh()
    for obj, field, value in [(panel.fields["outer"][0], "text", "7"), (panel.opening_side, "currentIndex", 2),
                              (bundle, "pathway", "maxilla"), (bundle, "pathway", None)]:
        panel.last_result = object()
        setattr(obj, field, value)
        panel._input_changed()
        assert panel.last_result is None
        panel.status.setText.assert_called_with("")
    for label in (None, "both", "other"):
        with pytest.raises(gp.GuidePipelineError, match="UNKNOWN.*xác nhận"):
            panel._run_from_pose(NS(pathway=label), None, (), None, .5, .05, .23)
