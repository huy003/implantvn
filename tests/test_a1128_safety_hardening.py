"""A11-28 technical probes. All dimensions and budgets here are synthetic."""
from dataclasses import replace

import numpy as np
import pytest

from ivn import frames, reg, sinus
from ivn.geom import geometry as geom
from ivn.geom.batch import BatchClearanceEvaluator
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import GeometryError, LabelMap
from ivn.geom.phantom_ios import make_ios_cbct_phantom
from tests.contracts.test_wp07_reg import SYNTH_REG_CONFIG


def _arch():
    affine = np.array([[0, -0.5, 0, 20], [0.4, 0, 0, 30], [0, 0, 0.8, -7], [0, 0, 0, 1.]])
    v = Volume(np.zeros((36, 64, 80), np.float32), affine, (0.4, 0.5, 0.8), "")
    target = np.zeros_like(v.data, bool)
    other = target.copy()
    points = [(10, 10, 8), (40, 10, 8), (10, 40, 8), (40, 40, 8),
              (65, 40, 8), (10, 10, 22), (65, 10, 8), (-1, 10, 8)]
    for n, (i, j, k) in enumerate(points[:6]):
        box = np.s_[k-1:k+2, j-2:j+3, i-2:i+3]
        v.data[box] = 4000 if n == 4 else 900
        (other if n == 5 else target)[box] = True
    return v, v.index_to_lps(points), LabelMap(target, affine), LabelMap(other, affine)


def test_per_id_uses_physical_grid_and_does_not_guess_jaw_from_peak():
    v, points, target, other = _arch()
    ids = tuple("abcdefgh")
    for scale, offset in [(1, 0), (0.3, -4000)]:
        shifted = replace(v, data=scale * v.data + offset)
        qc = reg.landmark_enamel_support(shifted, points, landmark_ids=ids,
                                         target_teeth=target, opposing_teeth=other)
        assert [s.landmark_id for s in qc] == list(ids)
        assert [s.reason for s in qc] == ["target_enamel"] * 4 + [
            "metal", "opposing_enamel", "soft_tissue", "outside_fov"]
    assert all(s.supported is None for s in reg.landmark_enamel_support(None, points))
    assert reg.landmark_enamel_support(v, points)[5].reason == "intensity_only"
    assert reg.landmark_enamel_support(v, points, target_teeth=target,
                                       opposing_teeth=target)[0].reason == "ambiguous_jaw"
    with pytest.raises(reg.RegistrationError):
        reg.landmark_enamel_support(v, points, landmark_ids=("a",) * len(points))
    with pytest.raises(reg.RegistrationError):
        reg.landmark_enamel_support(v, points, target_teeth=LabelMap(target.data, np.eye(4)))


def test_filter_preserves_eval_even_outside_fov_and_rechecks_spread_and_count():
    v, points, target, other = _arch()
    mesh = make_ios_cbct_phantom(seed=0)
    vertices, faces = mesh["cbct_surface_vertices"], mesh["cbct_surface_faces"]
    kwargs = dict(config=SYNTH_REG_CONFIG, landmark_volume=v, target_teeth=target,
                  opposing_teeth=other, eval_landmarks_ios=points[6:],
                  eval_landmarks_cbct=points[6:] + [[0, 0, 0], [3, 4, 0]],
                  fixed_transform_ios_to_cbct=np.eye(4))

    def fit(pts):
        return reg.register_ios_to_cbct(vertices, faces, (vertices, faces),
                                        fit_landmarks_ios=pts, fit_landmarks_cbct=pts, **kwargs)

    result = fit(points)
    assert result.gate.metrics["landmark_pairs"] == 4
    assert result.gate.metrics["landmark_rms_pairs"] == 4
    assert result.heldout_tre_mm == pytest.approx(5 / np.sqrt(2))
    assert "heldout_tre_mm" in result.gate.failed_gates
    assert "landmark_pairs" in fit(points[1:]).gate.failed_gates
    # The only two additional supported points lie on the same row.
    line = np.vstack((points[:2], points[:2] + [0, 0.4, 0], points[4:]))
    assert "landmark_spread_ratio" in fit(line).gate.failed_gates


def test_two_competing_poses_equal_rms_do_not_waive_displacement_gate(monkeypatch):
    p = make_ios_cbct_phantom(noise_sd_mm=0, seed=4)
    reports = []
    svd = np.linalg.svd
    checked = []

    def bounded_svd(a, *args, **kwargs):
        if a.shape[0] > 3 and kwargs.get("compute_uv", True):
            assert kwargs.get("full_matrices") is False
            checked.append(len(a))
        return svd(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", bounded_svd)
    for sign in (1, -1):
        pose = p["gt_transform_ios_to_cbct"].copy()
        pose[0, 3] += sign * 1.25
        frames.assert_rigid(pose)
        fit = reg.register_ios_to_cbct(
            p["ios_vertices"], p["ios_faces"], (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
            fit_landmarks_ios=p["fit_landmarks_ios"], fit_landmarks_cbct=p["fit_landmarks_cbct"],
            config=SYNTH_REG_CONFIG, fixed_transform_ios_to_cbct=pose,
        )
        assert "landmark_drift_mm" in fit.gate.failed_gates
        assert fit.landmark_drift_mm == pytest.approx(1.25)
        assert fit.gate.metrics["landmark_enamel_evaluated"] is False
        reports.append(fit.gate.metrics["landmark_delta_rms_mm"])
    assert reports == pytest.approx([1.25, 1.25])
    assert len(p["ios_vertices"]) in checked


def test_icp_delta_uses_actual_seed_and_loo_subset_but_drift_keeps_kabsch_reference():
    p = make_ios_cbct_phantom(noise_sd_mm=0, seed=5)
    seed = p["gt_transform_ios_to_cbct"].copy()
    seed[:3, 3] += [0.3, 0.4, 0.]
    frames.assert_rigid(seed)
    dst = p["fit_landmarks_cbct"].copy()
    dst[1] += [0., 0., 7.]
    result = reg.register_ios_to_cbct(
        p["ios_vertices"], p["ios_faces"], (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=p["fit_landmarks_ios"], fit_landmarks_cbct=dst,
        config=SYNTH_REG_CONFIG, initial_transform_ios_to_cbct=seed,
    )
    assert result.gate.metrics["landmark_rms_pairs"] == len(dst) - 1
    assert result.gate.metrics["landmark_rms_before_mm"] == pytest.approx(0.5)
    assert result.gate.metrics["landmark_delta_rms_mm"] == pytest.approx(-0.5, abs=1e-7)
    assert result.landmark_drift_mm == pytest.approx(0, abs=1e-7)


def _slab():
    v = Volume(np.zeros((25, 25, 25), np.float32), np.eye(4), (1., 1., 1.), "")
    bone = np.zeros_like(v.data, bool)
    air = bone.copy()
    bone[5:12, 3:-3, 3:-3] = True
    air[12:19, 3:-3, 3:-3] = True
    return v, LabelMap(bone, v.affine), LabelMap(air, v.affine)


IMPLANT = geom.Implant((12., 12., 3.), (12., 12., 7.), 2.)


def _height(v, bone, air, inward=0.0):
    return sinus.residual_bone_height(bone, air, v, site_lps=IMPLANT.entry_lps,
                                      axis_lps=(0, 0, 1), error_budget_mm=0.25, inward_p95_mm=inward)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("side", [0, -1])
@pytest.mark.parametrize("label", ["bone", "sinus"])
def test_truncated_label_on_any_acquisition_face_cannot_certify_a_local_ray(axis, side, label):
    v, bone, air = _slab()
    mask = bone if label == "bone" else air
    np.moveaxis(mask.data, axis, 0)[side, 4, 4] = True
    r = _height(v, bone, air)
    assert r.provenance["truncated_" + label]
    assert r.provenance["rbh_status"] == "UNKNOWN"
    assert r.rbh_lower_bound_mm is None and r.rbh_lower_bound_after_budget_mm is None
    assert sinus.implant_sinus_protrusion_mm(r, IMPLANT.entry_lps, (0, 0, 1), 4) is None
    with pytest.raises(GeometryError):
        geom.axial_height_to_structure(bone, air, v, IMPLANT, error_budget_mm=0, structure_name="sinus")
    if label == "sinus":
        with pytest.raises(GeometryError):
            geom.clearance_to_structure(IMPLANT, air, v, error_budget_mm=0, structure_name="maxillary_sinus")
        batch = BatchClearanceEvaluator(air, v, ((1, 1, 1), (24, 24, 24)), structure_name="maxillary_sinus")
        with pytest.raises(GeometryError, match="truncated_sinus"):
            batch.measure(IMPLANT, error_budget_mm=0)
        overlap = replace(IMPLANT, apex_lps=(12., 12., 14.))
        assert batch.measure(overlap, error_budget_mm=0)["collision"]


def test_inward_is_additive_to_existing_bounds_before_rounding():
    v, bone, air = _slab()
    r = _height(v, bone, air, 0.46)
    assert r.rbh_mm == pytest.approx(7.)
    assert r.rbh_after_budget_mm == pytest.approx(6.29)
    # K11h cannot certify a mixed cell at the crest, even for a flat slab.
    assert r.rbh_lower_bound_mm is None and r.rbh_lower_bound_after_budget_mm is None
    axial = geom.axial_height_to_structure(bone, air, v, IMPLANT, structure_name="sinus",
                                           error_budget_mm=0.25, inward_p95_mm=0.46)
    assert axial["height_after_budget_mm"] == pytest.approx(6.29)
    result = geom.clearance_to_structure(IMPLANT, air, v, error_budget_mm=0.25,
                                         structure_name="sinus", inward_p95_mm=0.46)
    truth = 5 - geom.conservative_clearance_bound_mm(IMPLANT, v.spacing)
    assert result["value_after_budget_mm"] == pytest.approx(truth - 0.71, abs=1e-10)


@pytest.mark.parametrize("invalid", [-1, True, np.bool_(False), np.nan, np.inf, "1"])
def test_no_invalid_inward_or_gap_inputs(invalid):
    v, bone, air = _slab()
    with pytest.raises(sinus.SinusError):
        _height(v, bone, air, invalid)
    with pytest.raises(GeometryError):
        geom.clearance_to_structure(IMPLANT, air, v, error_budget_mm=0, structure_name="canal",
                                    inward_p95_mm=invalid)
    evidence = geom.CanalContinuity((1, 1, 1), 0.5, 1., 1, 1., 3.)
    for key in ("step_mm", "window_mm", "site_index", "max_gap_mm"):
        with pytest.raises(GeometryError):
            replace(evidence, **{key: invalid}).require_continuous()


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("side", [-1, 1])
def test_whole_run_in_window_side_aware_terminal_and_strict_threshold(direction, side):
    v, bone, air = _slab()
    for length in (6, 7):
        stations = (side, side) + (0,) * length + (side, side, 0, 0, -side, -side)
        site = 1 if direction == 1 else len(stations) - 2
        evidence = geom.CanalContinuity(stations[::direction], 0.5, site, side, 0.5, 3.0)
        kwargs = dict(error_budget_mm=0, structure_name="canal", canal_continuity=evidence)
        if length == 6:
            assert geom.clearance_to_structure(IMPLANT, air, v, **kwargs)["canal_gap_mm"] == 3
        else:
            with pytest.raises(GeometryError, match="canal_gap"):
                geom.clearance_to_structure(IMPLANT, air, v, **kwargs)
            with pytest.raises(GeometryError, match="canal_gap"):
                geom.axial_height_to_structure(bone, air, v, IMPLANT, **kwargs)
        with pytest.raises(GeometryError, match="terminal"):
            replace(evidence, site_side=-side).require_continuous()
    separate = geom.CanalContinuity((-1, -1, 0, 0, 1, 1), .5, 0, -1, 12., 0)
    assert separate.require_continuous() == 0
    with pytest.raises(GeometryError, match="terminal"):
        replace(separate, site_index=2).require_continuous()
