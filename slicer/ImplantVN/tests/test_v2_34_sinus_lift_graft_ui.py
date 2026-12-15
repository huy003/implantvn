"""Interactive sinus gate and editable ridge sectors, with synthetic CBCT grids only."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic import sinus_step as step
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import GeometryError, LabelMap
from ivn.graft_region import PlatformSupport
from ivn.sinus_lift import SinusLiftPlanSpec


@pytest.fixture
def plate():
    k, j, i = np.ogrid[:81, :81, :81]
    z = k * 0.5 - 16
    air = ((z > 5) & (z <= 12) & (abs(i - 40) <= 8) & (abs(j - 40) <= 8))
    bone = ((z >= 0) & (z <= 5)) | ((z >= 12.5) & (z <= 14))
    data = np.where(air, -850, np.where(bone, 950, 100)).astype(np.int16)
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    affine[:3, 3] = (-20, -20, -16)
    vol = Volume(data, affine, (0.5,) * 3, "synthetic")
    pose = SimpleNamespace(platform_lps=(0, 0, 1.5), axis_lps=(0, 0, 1), diameter_mm=2, length_mm=7)
    spec = SinusLiftPlanSpec(pose.platform_lps, pose.axis_lps, 2, 2, "crestal")
    return vol, dict(implant=pose, seed_lps=(0, 0, 8), preset=step.load_sinus_preset(),
                     lift_spec=step.LiftDraft(spec, 0.5))


@pytest.mark.parametrize("field", ["elevation_height_mm", "lift_radius_mm", "membrane_mm"])
@pytest.mark.parametrize("bad", [0, -0.1, float("nan"), float("inf"), -float("inf")])
def test_lift_dimensions(plate, field, bad):
    draft = plate[1]["lift_spec"]
    with pytest.raises(ValueError):
        if field == "membrane_mm":
            replace(draft, membrane_mm=bad)
        else:
            replace(draft, spec=replace(draft.spec, **{field: bad}))


def test_allowance_must_leave_space_for_graft(plate):
    with pytest.raises(ValueError):
        replace(plate[1]["lift_spec"], membrane_mm=2.0)


@pytest.mark.parametrize("missing", ["bound", "floor", "budget", "nonfinite", "implant", "bone", "status", "rbh"])
def test_unknown_never_calls_lift(plate, monkeypatch, missing):
    vol, args = plate
    measure = step.sinus.residual_bone_height

    def partial(*a, **kw):
        original = measure(*a, **kw)
        if missing == "bound":
            assert original.rbh_lower_bound_mm is None and original.rbh_mm > 0
            return original
        return replace(original, rbh_lower_bound_mm=np.nan if missing == "nonfinite" else 5.0,
                       rbh_mm=None if missing == "rbh" else original.rbh_mm,
                       provenance={"rbh_status": "UNKNOWN" if missing == "status" else "CERTIFIED"},
                       rbh_lower_bound_after_budget_mm=None if missing == "budget" else 4.5,
                       sinus_floor_lower_bound_point_lps=None if missing == "floor" else (0, 0, 5))

    if missing == "implant":
        args["implant"] = None
    if missing == "bone":
        vol.data[:44, 40, 40] = 100
    monkeypatch.setattr(step.sinus, "residual_bone_height", partial)
    monkeypatch.setattr(step.sinus_lift, "simulate_sinus_lift", lambda *a, **kw: pytest.fail("missing RBH"))
    result = step.run_sinus_step(vol, **args)
    assert result.rbh_status == "UNKNOWN"
    assert result.rbh_lower_bound_after_budget_mm is result.lift is result.lift_graft is None
    assert "BLOCKED" in "\n".join(result.display_lines())


def test_missing_air_seed(plate):
    vol, args = plate
    with pytest.raises(step.sinus.SinusError):
        step.run_sinus_step(vol, **dict(args, seed_lps=None))


def _known_plate_bound(monkeypatch):
    # Isolate the UI's positive branch with an analytic 5 mm interior slab.
    # Actual K11h abstains at mixed cells. No override on either demo case.
    measure = step.sinus.residual_bone_height

    def interval(*a, **kw):
        return replace(measure(*a, **kw), rbh_lower_bound_mm=5, rbh_lower_bound_after_budget_mm=4.5,
                       sinus_floor_lower_bound_point_lps=(0, 0, 5), provenance={"rbh_status": "CERTIFIED"})

    for module in (step.sinus, step.sinus_lift):
        monkeypatch.setattr(module, "residual_bone_height", interval)


def test_nested_domes_on_known_plate(plate, monkeypatch):
    _known_plate_bound(monkeypatch)
    vol, args = plate
    result = step.run_sinus_step(vol, **args)
    assert result.rbh_status == "CERTIFIED" and not result.lift_error
    for lift, h in ((result.lift, 2.0), (result.lift_graft, 1.5)):
        assert lift.planned_volume_mm3 == pytest.approx(np.pi * 2**2 * h / 2, abs=0.5)
        assert lift.frame == "CBCT_LPS" and lift.not_a_biological_prediction
    assert not (np.asarray(result.lift_graft.graft_mask) & ~np.asarray(result.lift.graft_mask)).any()


@pytest.mark.parametrize("drop_at", [1, 2])
def test_recheck_bound_before_publishing_either_dome(plate, monkeypatch, drop_at):
    _known_plate_bound(monkeypatch)
    simulate = step.sinus_lift.simulate_sinus_lift
    calls = []

    def revoke(*a, **kw):
        calls.append(True)
        result = simulate(*a, **kw)
        return replace(result, rbh_status="UNKNOWN") if len(calls) == drop_at else result

    monkeypatch.setattr(step.sinus_lift, "simulate_sinus_lift", revoke)
    result = step.run_sinus_step(plate[0], **plate[1])
    assert result.rbh_status == "UNKNOWN" and result.lift_error
    assert result.lift is result.lift_graft is None and len(calls) == drop_at


def _ridge(degrees=0):
    a = np.deg2rad(degrees)
    s, c = np.sin(a), np.cos(a)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    affine = np.eye(4)
    affine[:3, :3] = rotation * 0.25
    affine[:3, 3] = (8, -32, 4)
    data = np.zeros((65, 65, 65), dtype=np.int16)
    vol = Volume(data, affine, (0.25,) * 3, "synthetic")
    site = vol.index_to_lps([32, 32, 32.5])[0]
    pose = SimpleNamespace(platform_lps=site, axis_lps=rotation[:, 2], diameter_mm=4, length_mm=6)
    data[:, 32, 32] = 950
    return dict(vol=vol, bone=LabelMap(data > 0, affine), implant=pose,
                direction_lps=site + 5 * rotation[:, 0], height_mm=3, thickness_mm=2, angle_deg=90)


@pytest.mark.parametrize("degrees", [0, 35, 90, 148, 180])
def test_graft_sector_cbct_lps(degrees):
    args = _ridge(degrees)
    result = step.plan_ridge_graft(**args)
    assert result.planned_volume_mm3 == pytest.approx(np.pi * (4**2 - 2**2) * 3 / 4, abs=0.4)
    assert result.support is PlatformSupport.BONE
    assert result.frame == "CBCT_LPS" and result.status == "ESTIMATED"
    assert result.review_status == "draft_ai" and result.requires_doctor_confirmation
    assert np.argwhere(np.asarray(result.graft_mask))[:, 2].min() > 32
    args["bone"].data[:, :, 33:] = True
    with pytest.raises(ValueError, match="rỗng"):
        step.plan_ridge_graft(**args)


def test_graft_pose_direction_and_grid():
    args = _ridge()
    with pytest.raises(ValueError):
        step.plan_ridge_graft(**dict(args, direction_lps=args["implant"].platform_lps))
    with pytest.raises(ValueError):
        step.plan_ridge_graft(**dict(args, direction_lps=None))
    affine = args["bone"].affine.copy()
    affine[0, 3] += 0.125
    with pytest.raises(GeometryError):
        step.plan_ridge_graft(**dict(args, bone=LabelMap(args["bone"].data, affine)))
    args["implant"].axis_lps = (0, 0, 0)
    with pytest.raises(ValueError):
        step.plan_ridge_graft(**args)


@pytest.mark.parametrize("field, value", [("height_mm", 0), ("height_mm", 6.001), ("height_mm", np.inf),
                                         ("thickness_mm", np.nan), ("thickness_mm", 8), ("thickness_mm", -1),
                                         ("angle_deg", 360), ("angle_deg", np.nan), ("angle_deg", -1)])
def test_graft_invalid_inputs(field, value):
    with pytest.raises(ValueError):
        step.plan_ridge_graft(**dict(_ridge(), **{field: value}))
