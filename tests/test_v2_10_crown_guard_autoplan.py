"""V2-10: generated crown guard and gain-independent pose suggestions (synthetic)."""
from dataclasses import replace
from concurrent.futures import CancelledError
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from threading import Event

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import crown_eval, plan_default as planning, vns_refine as vns
from ivn.crown import CrownError, VirtualCrownSpec, generate_virtual_crown
from ivn.crown_eval import check_generated_crown
from ivn.frames import FrameError, assert_rigid
from ivn.plan_refine import (
    RefineError, SlackTerm, improves_seed, refine_candidates, select_seed_candidates, slack_of_metrics,
)
from tests.test_plan_refine import env  # noqa: F401

_EXT = str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN")
if _EXT not in sys.path:
    sys.path.insert(0, _EXT)

from ImplantVNLib.logic import implant_edit as edit, prosthetic_step, reg_step  # noqa: E402
from ImplantVNLib.logic.demo_steps import step_lines  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui.implant_edit import ImplantEditPanel  # noqa: E402


SPEC = VirtualCrownSpec(46, (0., 0., 0.), (0., 0., -1.), 9., 10., 8.)


@pytest.mark.parametrize("index,field,lower,upper", [
    (0, "buccolingual_mm", 2.7, 25.2),  # BSR subtracts 0.2 from local x only
    (1, "mesiodistal_mm", 1., 20.),
    (2, "height_mm", 3., 25.),
])
@pytest.mark.parametrize("side", [-1, 1])
def test_local_extents_one_float_either_side_no_resize(index, field, lower, upper, side):
    limit = lower if side < 0 else upper
    for value in (limit, math.nextafter(limit, -side * math.inf)):
        spec = replace(SPEC, **{field: value})
        vertices, _ = generate_virtual_crown(spec)
        assert np.ptp(vertices[:, index]) == value
    with pytest.raises(CrownError, match=field):
        generate_virtual_crown(replace(SPEC, **{field: math.nextafter(limit, side * math.inf)}))


@pytest.mark.parametrize("seed", [7, 18, 26])
def test_local_frame_and_euclidean_center_shift(seed):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    pose[:3, 3] = (120., -60., 42.)
    assert_rigid(pose)
    center = pose[:3, 3]
    spec = replace(SPEC, center_lps=tuple(center), axis_lps=tuple(pose[:3, 2]),
                   buccolingual_dir_lps=tuple(pose[:3, 0]), mesiodistal_mm=20., height_mm=3.)
    ref = center - [9., 0., 12.]
    vertices, _ = generate_virtual_crown(spec, reference_center_lps=ref)
    local = (vertices - center) @ pose[:3, :3]
    np.testing.assert_allclose(np.ptp(local, axis=0), [9., 20., 3.], atol=1e-12, rtol=0)
    with pytest.raises(CrownError, match="shift"):
        generate_virtual_crown(spec, reference_center_lps=center - [9., 1., 12.])


def test_shift_boundary_and_observation_metadata():
    for d in (math.nextafter(15., 0.), 15.):
        spec = replace(SPEC, center_lps=(0., d, 0.))
        audit = check_generated_crown((9., 10., 8.), spec.center_lps, SPEC.center_lps)
        assert audit.shift_mm == d
        assert audit.checked_size_mm == (8.8, 10., 8.)
        assert audit.preset_source == "bsr_observed" and audit.requires_doctor_confirmation
        assert audit.label == "ESTIMATED"
    with pytest.raises(CrownError, match="shift"):
        generate_virtual_crown(SPEC, reference_center_lps=(0., math.nextafter(15., math.inf), 0.))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, True, "3", np.array("3"), 3+2j])
def test_invalid_size_center_and_reference_fail_closed(bad):
    with pytest.raises(CrownError):
        generate_virtual_crown(replace(SPEC, height_mm=bad))
    with pytest.raises(CrownError):
        generate_virtual_crown(replace(SPEC, center_lps=(0., bad, 0.)))
    with pytest.raises(CrownError):
        generate_virtual_crown(SPEC, reference_center_lps=(0., 0., bad))


@pytest.mark.parametrize("change", [
    {"preset_source": "unknown"}, {"requires_doctor_confirmation": False},
    {"max_shift_mm": True}, {"x_correction_mm": "0"}, {"status_label": "approved"},
    {"min_xyz_mm": [1., 2., False]}, {"max_xyz_mm": [1., 2., 2.]}, {"source": " "},
])
def test_no_fallback_for_missing_or_invalid_preset(change, tmp_path, monkeypatch):
    data = json.loads(crown_eval._SIZE_PRESET.read_text(encoding="utf-8"))
    path = tmp_path / "preset.json"
    monkeypatch.setattr(crown_eval, "_SIZE_PRESET", path)
    with pytest.raises(CrownError):
        generate_virtual_crown(SPEC)
    path.write_text(json.dumps({**data, **change}), encoding="utf-8")
    with pytest.raises(CrownError):
        generate_virtual_crown(SPEC)


def test_tibase_draft_guard_before_creation(monkeypatch):
    from ivn import guide_pipeline

    pose = edit.EditPose((0., 0., 0.), SPEC.axis_lps, 4., 10.)
    for surface, reason in [((0., 0., 25.1), "height_mm"), ((30.1, 0., 7.), "shift")]:
        monkeypatch.setattr(guide_pipeline, "axis_point_at_surface", lambda *args: np.array(surface))
        with pytest.raises(prosthetic_step.ProstheticStepError, match=reason):
            prosthetic_step.draft_tibase_inputs([], pose, site_fdi=46)


def _observed_inner_shell_probe(samples):
    """Offline R15 probe only. Low-density term at radius + 0.5 mm, dark corners.

    EXE!141439020 uses inclusive cumulative counts and the first winning
    400-wide histogram window. EXE!141487840 tests strictly below its start.
    """
    bins, counts = np.unique(np.trunc(samples / 100).astype(int) * 100, return_counts=True)
    cumulative = counts.cumsum()
    windows = []
    for i in range(1, len(bins) - 1):
        j = np.searchsorted(bins, bins[i] + 400)
        if cumulative[i] >= len(samples) // 4 and j < len(bins):
            windows.append((bins[i], cumulative[j] - cumulative[i]))
    threshold = max(windows, key=lambda pair: pair[1])[0]
    cost = 30 * (1.5 - 0.5 * 0.5) if samples[20] < threshold else 0.
    return threshold, cost


def test_ui_uses_k15_same_seed_across_gains_without_r11(env, monkeypatch):
    pi = env["inp"]
    grid = replace(pi.config.search_grid, buccolingual_offsets_mm=(0.,))
    pi = replace(pi, config=replace(pi.config, search_grid=grid))
    presets = planning.load_planning_presets()
    cfg = planning.build_refine_config(presets, "mandible")
    bsr = planning.build_bsr_vns_config(presets)
    seed = select_seed_candidates(planning.plan_with_diagnostics(pi).candidates, cfg, 1)
    reference = vns.refine_candidates_vns(pi, seed, cfg, bsr)
    assert reference.refined
    offline = vns.compare_r11(pi, reference.refined)
    assert not offline["applied"] and offline["label"] == "ESTIMATED"

    def forbidden(*args, **kwargs):
        pytest.fail("R11 executed in the UI path")

    monkeypatch.setattr(vns, "compare_inclinations", forbidden)
    monkeypatch.setattr(vns, "suggest_ridge_center", forbidden)
    grey = np.repeat([-500, 200, 400, 700, 900, 1000, 1300, 1600, 2000],
                     [20, 10, 10, 25, 14, 6, 6, 5, 4])
    for gain, expected in ((0.47, (0, 0.)), (1., (400, 37.5)), (2.6, (1000, 37.5))):
        data = np.resize(grey * gain, pi.volume.data.shape)
        assert _observed_inner_shell_probe(data.ravel()[:100]) == expected
        scaled = replace(pi, volume=replace(pi.volume, data=data))
        result = planning.plan_default(scaled, planned_size=(3., 10.))
        prov = result.provenance
        assert result.refined == reference.refined
        assert result.candidates == tuple(seed) + reference.refined
        assert prov["review_status"] == "draft_ai" and not prov["auto_approved"]
        assert prov["r11_comparison"]["status"] == "skipped"
        ref = prov["refine"]
        assert ref["method"] == "bsr_vns" and ref["vns_params"]["rng_seed"] == bsr.rng_seed
        assert ref["density_penalty_applied"] is False and ref["objective"] == "maximin_slack"
        report = ref["reports"][0]
        assert report["seed_id"] == seed[0].id and report["retained"]
        assert report["slack_after"] == reference.reports[0].slack_after
        assert report["pose_change"]["platform_shift_mm"] == pytest.approx(
            math.dist(seed[0].plan.platform_lps, reference.refined[0].plan.platform_lps))
        lines = step_lines(SimpleNamespace(disclaimer_vi="synthetic", options=(), planning_provenance=prov), 7)
        assert any("ESTIMATED" in line for line in lines)
        assert any("bsr_vns" in line for line in lines)
        assert any("Độ dư hình học" in line for line in lines)
        assert all("R11" not in line for line in lines)


def test_voxel_penalty_cannot_accept_tie_or_override_safety():
    cfg = planning.build_refine_config(planning.load_planning_presets(), "mandible")
    seed = dict(min_bone_wall_mm=0.3, clearance_canal_mm=3., collision_canal=False)
    with pytest.raises(RefineError):
        SlackTerm("density_penalty", 0.)
    for penalty in (-1e12, 1e12, math.nan):
        tie = dict(seed, density_penalty=penalty)
        assert not improves_seed(tie, seed, cfg)
        improved = dict(tie, min_bone_wall_mm=0.4)
        assert slack_of_metrics(improved, cfg) == 0.4 and improves_seed(improved, seed, cfg)
        for bad in (dict(collision_canal=True), dict(clearance_canal_mm=2.9),
                    dict(clearance_canal_mm=None), dict(min_bone_wall_mm=math.nan)):
            assert not improves_seed({**improved, **bad}, seed, cfg)


def test_ui_rechecks_geometry_even_for_claimed_improvement(env, monkeypatch):
    from ivn.plan_refine import RefineResult, SeedReport

    def claimed_improvement(pi, seeds, cfg, params, *, method):
        seed = seeds[0]
        candidate = replace(seed, id="optim", metrics=dict(seed.metrics, voxel_penalty=-1e9))
        report = SeedReport(seed.id, "improved", 0., 1e9, None, None, 1, "budget", candidate.id)
        return RefineResult((candidate,), (report,), {})

    monkeypatch.setattr(planning, "refine_candidates_vns", claimed_improvement)
    result = planning.plan_default(env["inp"], planned_size=(3., 10.))
    assert result.candidates == result.grid_candidates
    assert result.provenance["refine"]["guard_rejected"] == 1
    assert not result.provenance["refine"]["reports"][0]["retained"]


def test_composite_optimizer_score_cannot_veto_or_change_measured_improvement(env):
    pi = env["inp"]
    presets = planning.load_planning_presets()
    cfg = planning.build_refine_config(presets, "mandible")
    seed = select_seed_candidates(env["cands"], cfg, 1)
    ref = vns.refine_candidates_vns(pi, seed, cfg, planning.build_bsr_vns_config(presets))
    assert ref.refined
    candidate = ref.refined[0]
    # V2-125 (2711a46f, P1-07) validates optimizer payloads against the planner id/scenario format and
    # remeasures them live. A live optimizer returns planner-form candidates; the finished VNS output id
    # carries its own "__vns_bsr" suffix, so hand the same geometry back in planner form.
    assert candidate.id.endswith("__vns_bsr")
    payload = replace(candidate, id=candidate.id[: -len("__vns_bsr")])

    for score in (-1.e10, 1.e10):
        def optimizer(*args, **kwargs):
            return dict(payload=payload, value=score, q=ref.reports[0].q_after,
                        evaluations=1, termination="composite")

        result = refine_candidates(pi, seed, cfg, optimizer=optimizer)
        assert result.refined[0].plan == candidate.plan
        assert result.reports[0].slack_after == slack_of_metrics(candidate.metrics, cfg)

    # A payload whose id breaks the planner scenario format is still refused (fail closed).
    def forged(*args, **kwargs):
        return dict(payload=candidate, value=1.e10, q=ref.reports[0].q_after, evaluations=1, termination="composite")

    assert refine_candidates(pi, seed, cfg, optimizer=forged).refined == ()


def test_preview_rejects_reflected_basis_before_measurement():
    presets = planning.load_planning_presets()
    cfg = planning.build_refine_config(presets, "mandible")
    bsr = planning.build_bsr_vns_config(presets)
    with pytest.raises(FrameError):
        vns.preview_pose_vns((0., 0., 0.), np.diag([1., 1., -1.]),
                             lambda *_: pytest.fail("invalid basis passed to measure"), cfg, bsr)


def test_read_only_editor_preview_same_seed_as_k15(env, monkeypatch):
    pi = env["inp"]
    bundle = SimpleNamespace(
        case_key="real_lower", is_real=True, case_id="SYNTHETIC-STEP7", site_fdi=None,
        pathway="mandible", volume_data=pi.volume.data, volume_affine_lps=pi.volume.affine,
        masks={"mandible": env["bone"].data, "mandibular_canal": env["canal"].data},
    )
    # Analytic radial BL axis +x. The K15 phantom has a known 0.7 mm offset.
    monkeypatch.setattr(reg_step, "teeth_target_from_bundle", lambda *_: (np.zeros((1, 3)), None, {}))
    session = ShellSession(workflow_mode="demo")
    session.load_demo_bundle(bundle)
    session.select_step(7)
    panel = ImplantEditPanel(session, lambda: "", lambda: None)
    editor = panel._ensure_editor()
    pose = edit.EditPose(pi.prosthetic.ideal_platform_lps, pi.prosthetic.ideal_axis_lps, 3., 10.)
    editor.restore_pose(pose)
    graph = session.gate.graph
    before = {key: (a.state, a.version) for key, a in graph.a.items()}, len(graph.log)
    ref = edit.preview_autoplan(session, editor)
    assert ref["status"] == "ESTIMATED" and ref["safety"] == "UNKNOWN"
    assert editor.current_pose == pose and editor.approval_blocker() and editor.last_report.verdict == edit.UNKNOWN
    assert session.real_seed is None and session.plan_edit is None and not editor.ledger
    assert before == ({key: (a.state, a.version) for key, a in graph.a.items()}, len(graph.log))
    grid = replace(pi.config.search_grid, buccolingual_offsets_mm=(0.,))
    result = planning.plan_default(replace(pi, config=replace(pi.config, search_grid=grid)), planned_size=(3., 10.))
    assert ref["suggestion"]["platform_lps"] == pytest.approx(result.refined[0].plan.platform_lps)
    assert ref["suggestion"]["axis_lps"] == pytest.approx(result.refined[0].plan.axis_lps)
    assert ref["rng_seed"] == result.provenance["refine"]["vns_params"]["rng_seed"]
    key = edit.autoplan_preview_key(session, editor)
    cancelled = Event()
    job = edit.prepare_autoplan(session, editor, cancelled=cancelled)
    editor.restore_pose(pose.replaced(diameter_mm=4.))
    assert key is not None and edit.autoplan_preview_key(session, editor) != key
    cancelled.set()
    with pytest.raises(CancelledError):
        job()
    editor.restore_pose(pose)
    bundle.masks["mandible"] = np.zeros_like(bundle.masks["mandible"])
    assert edit.autoplan_preview_key(session, editor) != key
    bad = edit.preview_autoplan(session, editor)
    assert bad["suggestion"] is None and bad["safety"] == "UNKNOWN"
    bundle.volume_affine_lps = pi.volume.affine.copy()
    bundle.volume_affine_lps[1, 3] += 1.
    with pytest.raises(edit.PlacementEditError):
        edit.preview_autoplan(session, editor)
    bundle.volume_affine_lps = pi.volume.affine
    session.real_seed = pose
    with pytest.raises(edit.PlacementEditError):
        edit.preview_autoplan(session, editor)
    session.real_seed = None
    session.set_workflow_mode("audit")
    with pytest.raises(edit.PlacementEditError):
        edit.preview_autoplan(session, editor)
