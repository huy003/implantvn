"""Tests K6 ivn.plan_refine. 100% SYNTHETIC; moi nguong la THAM_SO_MO, khong phai nguong lam sang."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from ivn.catalog import load_catalog
from ivn.decision.adapter import AdapterMeasurementConfig, build_candidate
from ivn.geom import phantom as P
from ivn.geom.dicom_io import load_series
from ivn.geom.grid import LabelMap
from ivn.plan_refine import (
    RefineConfig, RefineError, SlackTerm, pattern_search_maximize, pose_axis, pose_from_plan,
    refine_candidates, select_seed_candidates, slack_of_metrics, tilt_to_theta_phi_deg,
)
from ivn.planner import (
    AnatomyMasks, CatalogMetadata, MeasurementConfig, PlannerConfig, PlannerInput,
    ProstheticTarget, SearchGridConfig, _build_local_basis, plan_with_diagnostics,
)

REPO = Path(__file__).resolve().parent.parent
REF = "SYNTH-3.0x10.0"


def _cfg(**kw):
    base = dict(
        slack_terms=(SlackTerm("min_bone_wall_mm", 0.0), SlackTerm("clearance_canal_mm", 1.0)),
        max_abs_offset_mm=(1.5, 1.5, 1.5), max_tilt_deg=10.0, max_evaluations=150,
        max_total_evaluations=600, initial_step_mm=0.5, initial_step_deg=2.0,
        min_step_mm=0.01, min_step_deg=0.05, forbidden_true_flags=("collision_canal",),
    )
    base.update(kw)
    return RefineConfig(**base)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("k6")
    P.write_phantom(d, noise_sd=0.0, seed=0)
    vol = load_series(d)
    x, y, z = P.voxel_world(vol.affine, vol.data.shape)
    bone = LabelMap.from_volume(P.bone_fn(x, y, z), vol)
    canal = LabelMap.from_volume(P.canal_fn(x, y, z), vol)
    meta = CatalogMetadata(catalog_id="SYNTH-CAT-01", version="2026.1-synth",
                           approved_by="SYNTHETIC-REVIEWER-1", source="config/catalogs/SYNTHETIC.json")
    meas = MeasurementConfig(config_version="MEAS-K6", approved_by="SYNTHETIC-REVIEWER-1",
                             min_wall_mm=1.0, error_budget_mm=0.2, roi_padding_mm=15.0)
    # Trong tam phuc hinh lech 0.7 mm so voi tam song ham (x=0): dap an giai tich db* = -0.7.
    pr = ProstheticTarget(site_fdi=46, ideal_platform_lps=(0.7, 0.0, P.CREST_Z),
                          ideal_axis_lps=(0.0, 0.0, -1.0), buccolingual_dir_lps=(1.0, 0.0, 0.0),
                          prosthetic_space_mm=9.5)
    grid = SearchGridConfig(apical_offsets_mm=(0.0,), buccolingual_offsets_mm=(-1.0, 0.0, 1.0),
                            mesiodistal_offsets_mm=(0.0,), tilt_angles_deg=(0.0,), tilt_azimuths_deg=(),
                            max_candidates=50, catalog_subset_refs=(REF,))
    inp = PlannerInput(case_ref="IVN-SYNTH-K6", volume=vol,
                       masks=AnatomyMasks(bone=bone, mandibular_canal=canal), prosthetic=pr,
                       catalog=load_catalog(REPO / "config" / "catalogs" / "SYNTHETIC.json"),
                       catalog_meta=meta, config=PlannerConfig(search_grid=grid, measurement=meas))
    return {"inp": inp, "vol": vol, "bone": bone, "canal": canal, "pr": pr, "meas": meas,
            "cands": plan_with_diagnostics(inp).candidates}


def test_tilt_mapping_analytic():
    assert tilt_to_theta_phi_deg(0.0, 0.0) == (0.0, 0.0)
    th, ph = tilt_to_theta_phi_deg(45.0, 0.0)
    assert th == pytest.approx(45.0) and ph == pytest.approx(0.0)
    th, ph = tilt_to_theta_phi_deg(0.0, 30.0)
    assert th == pytest.approx(30.0) and ph == pytest.approx(90.0)
    basis = _build_local_basis(ProstheticTarget(site_fdi=46, ideal_platform_lps=(0, 0, 0),
        ideal_axis_lps=(0, 0, -1.0), buccolingual_dir_lps=(1.0, 0, 0), prosthetic_space_mm=9.5))
    ax = pose_axis(basis, 45.0, 0.0)  # a=(0,0,-1), b=(1,0,0) => (1,0,-1)/sqrt2
    assert np.allclose(ax, (1 / math.sqrt(2), 0.0, -1 / math.sqrt(2)), atol=1e-12)


def test_pose_inverse_roundtrip_with_grid(env):
    inp = env["inp"]
    grid = SearchGridConfig(apical_offsets_mm=(0.3,), buccolingual_offsets_mm=(-0.4,),
                            mesiodistal_offsets_mm=(0.2,), tilt_angles_deg=(7.0,), tilt_azimuths_deg=(35.0,),
                            max_candidates=5, catalog_subset_refs=(REF,))
    import dataclasses
    inp2 = dataclasses.replace(inp, config=dataclasses.replace(inp.config, search_grid=grid))
    c = plan_with_diagnostics(inp2).candidates[0]
    da, db, dm, al, be = pose_from_plan(inp, c.plan.platform_lps, c.plan.axis_lps)
    assert (da, db, dm) == pytest.approx((0.3, -0.4, 0.2), abs=1e-9)
    th, ph = tilt_to_theta_phi_deg(al, be)
    assert th == pytest.approx(7.0, abs=1e-9) and ph == pytest.approx(35.0, abs=1e-9)
    with pytest.raises(RefineError):
        pose_from_plan(inp, (0, 0, 0), (0, 0, 1.0))  # nguoc huong phuc hinh


def test_pattern_search_analytic_optimum_and_determinism():
    f = lambda q: (-(abs(q[0] - 0.37) + (q[1] + 0.21) ** 2), None)
    kw = dict(max_evaluations=400)
    r1 = pattern_search_maximize(f, (0.0, 0.0), (-1, -1), (1, 1), (0.5, 0.5), (1e-4, 1e-4), **kw)
    r2 = pattern_search_maximize(f, (0.0, 0.0), (-1, -1), (1, 1), (0.5, 0.5), (1e-4, 1e-4), **kw)
    assert r1["q"] == r2["q"]
    assert r1["q"][0] == pytest.approx(0.37, abs=1e-3) and r1["q"][1] == pytest.approx(-0.21, abs=1e-3)


def test_pattern_search_respects_bounds_budget_and_invalid():
    r = pattern_search_maximize(lambda q: (q[0], None), (0.0,), (-1,), (0.25,), (0.5,), (1e-3,), max_evaluations=100)
    assert r["q"][0] == pytest.approx(0.25)  # dung bien, khong vuot
    r = pattern_search_maximize(lambda q: (q[0], None), (0.0,), (-1,), (50.0,), (0.5,), (1e-9,), max_evaluations=7)
    assert r["evaluations"] <= 7 and r["termination"] == "budget"
    # Vung khong hop le (-inf) khong bao gio duoc nhan
    g = lambda q: (-math.inf if q[0] > 0.1 else q[0], None)
    r = pattern_search_maximize(g, (0.0,), (-1,), (1,), (0.5,), (1e-3,), max_evaluations=200)
    assert r["q"][0] <= 0.1
    r = pattern_search_maximize(lambda q: (math.nan, None), (0.0,), (-1,), (1,), (0.5,), (1e-3,), max_evaluations=10)
    assert r["termination"] == "start_invalid"


def test_slack_fail_closed():
    cfg = _cfg()
    ok = {"min_bone_wall_mm": 0.5, "clearance_canal_mm": 4.0, "collision_canal": False}
    assert slack_of_metrics(ok, cfg) == pytest.approx(0.5)
    for bad in ({**ok, "min_bone_wall_mm": None}, {**ok, "clearance_canal_mm": float("nan")},
                {**ok, "collision_canal": True}, {**ok, "collision_canal": None}, {**ok, "min_bone_wall_mm": True}):
        assert slack_of_metrics(bad, cfg) == -math.inf


def test_config_validation():
    with pytest.raises(RefineError):
        _cfg(slack_terms=())
    with pytest.raises(RefineError):
        SlackTerm("khong_ton_tai", 0.0)
    with pytest.raises(RefineError):
        _cfg(max_tilt_deg=90.0)
    with pytest.raises(RefineError):
        _cfg(min_step_mm=1.0)
    with pytest.raises(RefineError):
        _cfg(contraction=1.0)
    with pytest.raises(TypeError):
        RefineConfig(slack_terms=(SlackTerm("min_bone_wall_mm", 0.0),))  # type: ignore  # thieu tham so bat buoc


def test_refine_reaches_analytic_center_and_beats_grid(env):
    cfg = _cfg()
    seeds = select_seed_candidates(env["cands"], cfg, 1)
    assert len(seeds) == 1
    res = refine_candidates(env["inp"], seeds, cfg)
    rep = res.reports[0]
    assert rep.status == "improved" and len(res.refined) == 1
    assert rep.slack_after > rep.slack_before
    # Dap an giai tich: x = ideal.x + db = 0 => db* = -0.7 (sai so ~ luoi voxel 0.1 mm do xap xi bien)
    assert rep.q_after[1] == pytest.approx(-0.7, abs=0.15)
    ref_c = res.refined[0]
    assert ref_c.id == seeds[0].id + "__refined"
    assert ref_c.metrics["min_bone_wall_mm"] > seeds[0].metrics["min_bone_wall_mm"]
    # seed khong bi sua / ung vien luoi con nguyen
    assert seeds[0] in env["cands"]
    again = refine_candidates(env["inp"], seeds, cfg)
    assert again.refined[0].plan == ref_c.plan and again.refined[0].metrics == ref_c.metrics  # tat dinh


def test_refined_metrics_parity_with_adapter(env):
    cfg = _cfg()
    res = refine_candidates(env["inp"], select_seed_candidates(env["cands"], cfg, 1), cfg)
    c = res.refined[0]
    meas = env["meas"]
    from ivn.planner import _sampling_depths
    from ivn.decision.adapter import CANONICAL_METRIC_NAMES as ADAPTER_NAMES
    depths = _sampling_depths(c.plan.length_mm, meas.depth_sample_step_mm)
    acfg = AdapterMeasurementConfig(error_budget_mm=meas.error_budget_mm, min_wall_mm=meas.min_wall_mm,
                                    bl_dir_lps=env["pr"].buccolingual_dir_lps, depths_mm=tuple(depths))
    ac = build_candidate(c.id, c.plan, env["vol"], {"bone": env["bone"], "mandibular_canal": env["canal"]},
                         metric_names=tuple(n for n in ("clearance_canal_mm", "clearance_canal_effective_mm", "collision_canal",
                                       "buccal_wall_mm", "lingual_wall_mm", "min_bone_wall_mm",
                                       "prosthetic_angle_deg", "platform_offset_mm") if n in ADAPTER_NAMES),
                         config=acfg, ideal_axis_lps=env["pr"].ideal_axis_lps,
                         ideal_entry_lps=env["pr"].ideal_platform_lps, site_fdi=46)
    for k, v in ac.metrics.items():
        assert v == pytest.approx(c.metrics[k], abs=1e-6), k


def test_never_worse_and_fail_closed_paths(env):
    cfg = _cfg(max_abs_offset_mm=(0.0, 0.0, 0.0), max_tilt_deg=0.0)
    seeds = select_seed_candidates(env["cands"], cfg, 3)
    res = refine_candidates(env["inp"], seeds, cfg)
    # hop thu ve 1 diem: khong the cai thien; seed ngoai hop bi bao cao, khong raise
    assert res.refined == ()
    assert {r.status for r in res.reports} <= {"no_improvement", "seed_outside_trust_region"}
    with pytest.raises(RefineError):
        refine_candidates(env["inp"], [], cfg)
    with pytest.raises(RefineError):
        refine_candidates(env["inp"], seeds, _cfg(max_total_evaluations=10))
    # seed gia (metric bi sua) => khong tai tao duoc => raise
    from ivn.decision import Candidate
    s = env["cands"][1]
    fake = Candidate(id=s.id, plan=s.plan, metrics={**s.metrics, "clearance_canal_mm": s.metrics["clearance_canal_mm"] + 1.0})
    with pytest.raises(RefineError):
        refine_candidates(env["inp"], [fake], _cfg())


def test_default_planner_output_unchanged_and_py39_syntax(env):
    again = plan_with_diagnostics(env["inp"]).candidates
    assert [c.id for c in again] == [c.id for c in env["cands"]]
    assert all(a.metrics == b.metrics for a, b in zip(again, env["cands"]))
    src = (REPO / "ivn" / "plan_refine.py").read_text(encoding="utf-8")
    ast.parse(src, feature_version=(3, 9))


# --- Hoi quy K6R (M1, M2, L1, L2) ---------------------------------------------------------------

def test_m2_slack_term_whitelist_rejects_wrong_direction_or_unit():
    for bad in ("prosthetic_angle_deg", "max_width_deficit_mm", "estimated_cost_vnd", "platform_offset_mm",
                "collision_canal"):
        with pytest.raises(RefineError):
            SlackTerm(bad, 0.0)
    with pytest.raises(RefineError):
        _cfg(absolute_floors=(SlackTerm("min_bone_wall_mm", 0.0), SlackTerm("min_bone_wall_mm", 0.1)))
    SlackTerm("residual_bone_height_mm", 1.0)


def test_m1_wall_only_slack_cannot_degrade_canal_clearance(env):
    """Tai hien K6R: chi slack min_bone_wall, hop lon, khong co co => clearance_canal khong duoc giam."""
    import dataclasses
    grid = SearchGridConfig(apical_offsets_mm=(0.0,), buccolingual_offsets_mm=(-1.0, 0.0, 1.0),
                            mesiodistal_offsets_mm=(0.0,), tilt_angles_deg=(0.0, 5.0),
                            tilt_azimuths_deg=(0.0, 180.0), max_candidates=100, catalog_subset_refs=(REF,))
    inp = dataclasses.replace(env["inp"], config=dataclasses.replace(env["inp"].config, search_grid=grid))
    cands = plan_with_diagnostics(inp).candidates
    cfg = _cfg(slack_terms=(SlackTerm("min_bone_wall_mm", 0.0),), forbidden_true_flags=(),
               max_abs_offset_mm=(4.0, 3.0, 3.0), max_tilt_deg=45.0, max_evaluations=250,
               max_total_evaluations=1000, initial_step_mm=1.0, initial_step_deg=5.0)
    seeds = select_seed_candidates(cands, cfg, 4)
    res = refine_candidates(inp, seeds, cfg)
    by = {c.id: c for c in cands}
    assert res.refined
    for rc in res.refined:
        s = by[rc.id[: -len("__refined")]]
        for k in ("clearance_canal_mm", "clearance_canal_effective_mm", "min_bone_wall_mm"):
            assert rc.metrics[k] >= s.metrics[k] - 1e-9, k
        assert rc.metrics["collision_canal"] is False


def test_m1_guard_unit_and_absolute_floor():
    from ivn.plan_refine import safety_guard_ok
    seed = {"collision_canal": False, "clearance_canal_mm": 4.0, "clearance_sinus_mm": None,
            "buccal_wall_mm": 1.0}
    cfg = _cfg()
    assert safety_guard_ok({**seed}, seed, cfg)
    assert not safety_guard_ok({**seed, "clearance_canal_mm": 3.9}, seed, cfg)
    assert not safety_guard_ok({**seed, "clearance_canal_mm": None}, seed, cfg)
    assert not safety_guard_ok({**seed, "collision_canal": True}, seed, cfg)
    assert not safety_guard_ok({**seed, "collision_canal": None}, seed, cfg)
    assert safety_guard_ok({**seed, "buccal_wall_mm": 0.2}, seed, cfg)  # thanh rieng khong bi chan
    assert safety_guard_ok({**seed, "clearance_sinus_mm": 1.0}, seed, cfg)  # khong do duoc o seed
    floored = _cfg(absolute_floors=(SlackTerm("clearance_canal_mm", 2.5),))
    assert safety_guard_ok({**seed, "clearance_canal_mm": 3.0}, seed, floored)  # duoi seed nhung >= san
    assert not safety_guard_ok({**seed, "clearance_canal_mm": 2.4}, seed, floored)
    assert not safety_guard_ok({**seed, "clearance_canal_mm": None}, seed, floored)


def test_l1_budget_exact_and_no_q0_reevaluation(env):
    calls = []
    def f(q):
        calls.append(q)
        return -abs(q[0] - 1.0), None
    r = pattern_search_maximize(f, (0.0,), (-5,), (5,), (1.0,), (1e-3,), max_evaluations=3,
                                start=(-1.0, None))
    assert r["evaluations"] == len(calls) <= 3 and (0.0,) not in calls
    r = pattern_search_maximize(f, (0.0,), (-5,), (5,), (1.0,), (1e-3,), max_evaluations=0, start=(-1.0, None))
    assert r["evaluations"] == 0
    cfg = _cfg(max_evaluations=1)
    seeds = select_seed_candidates(env["cands"], cfg, 1)
    res = refine_candidates(env["inp"], seeds, cfg)
    assert res.provenance["total_evaluations"] == 1 and res.reports[0].evaluations == 1


def test_l2_duplicate_refined_poses_are_merged(env):
    import dataclasses
    grid = SearchGridConfig(apical_offsets_mm=(0.0,), buccolingual_offsets_mm=(-1.0, -0.6, 0.0),
                            mesiodistal_offsets_mm=(0.0,), tilt_angles_deg=(0.0,), tilt_azimuths_deg=(),
                            max_candidates=50, catalog_subset_refs=(REF,))
    inp = dataclasses.replace(env["inp"], config=dataclasses.replace(env["inp"].config, search_grid=grid))
    cands = plan_with_diagnostics(inp).candidates
    cfg = _cfg(max_tilt_deg=0.0)
    res = refine_candidates(inp, cands, cfg)
    poses = [tuple(round(v, 6) for v in c.plan.platform_lps) for c in res.refined]
    assert len(poses) == len(set(poses))
    statuses = [r.status for r in res.reports]
    if statuses.count("improved") + statuses.count("improved_duplicate") > 1:
        assert any(r.duplicate_of for r in res.reports)
