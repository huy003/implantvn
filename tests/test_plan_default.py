"""A11-12: ivn.plan_default - đường mặc định nối A12 (catalog_select) + A06 (bsr_vns). 100% SYNTHETIC."""
from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

import ivn.plan_default as PD
from ivn.decision.model import Candidate
from ivn.plan_refine import RefineResult, SeedReport
from tests.test_plan_refine import REF, env  # noqa: F401  (fixture tái sử dụng)

SIZE = (3.0, 10.0)


def test_presets_are_labelled_and_values_carry_sources():
    p = PD.load_planning_presets()
    assert p.meta["vns"]["preset_source"] == "bsr_observed" and p.meta["vns"]["requires_doctor_confirmation"] is True
    assert p.meta["refine"]["preset_source"] == "ivn_engineering_default"
    cfg = PD.build_bsr_vns_config(p)
    assert (cfg.kmax, cfg.max_stall_rounds, cfg.epsilon) == (15, 5, 0.001)
    assert (cfg.pos_large_mm, cfg.pos_small_mm, cfg.ang_large_deg, cfg.ang_small_deg) == (2.0, 0.5, 4.0, 1.0)
    rc = PD.build_refine_config(p, "mandible")
    assert rc.forbidden_true_flags == ("collision_canal",)
    assert PD.planned_size_for_fdi(p, 46) == (3.0, 10.0) and PD.planned_size_for_fdi(p, 11) is None


def test_default_path_calls_bsr_vns_and_catalog_select_with_provenance(env, monkeypatch):  # noqa: F811
    calls = {"vns": [], "sel": []}
    real_vns, real_sel = PD.refine_candidates_vns, PD.select_catalog_refs

    def spy_vns(*a, **k):
        calls["vns"].append(k.get("method"))
        return real_vns(*a, **k)

    def spy_sel(*a, **k):
        calls["sel"].append(k.get("method", "bsr_euclid"))
        return real_sel(*a, **k)

    monkeypatch.setattr(PD, "refine_candidates_vns", spy_vns)
    monkeypatch.setattr(PD, "select_catalog_refs", spy_sel)
    res = PD.plan_default(env["inp"], planned_size=SIZE)
    assert calls["vns"] == ["bsr_vns"] and calls["sel"] == ["bsr_euclid"]
    pv = res.provenance
    assert pv["review_status"] == "draft_ai" and pv["auto_approved"] is False and pv["requires_doctor_confirmation"] is True
    assert "ESTIMATED" in pv["label"]
    assert pv["catalog_select"]["selected_ref"] == REF and pv["catalog_select"]["status"] == "ok"
    r = pv["refine"]
    assert r["status"] == "ok" and r["method"] == "bsr_vns" and r["evaluations"] > 0 and r["seconds"] >= 0.0
    assert r["algorithm"] == "bsr_vns_6var_5nbr_no_restart" and r["vns_params"]["kmax"] == 15
    assert len(res.candidates) == len(res.grid_candidates) + len(res.refined)
    json.dumps(pv, allow_nan=False)
    assert any("Catalog" in ln and REF in ln for ln in PD.provenance_summary_vi(pv))


def test_missing_config_is_unknown_not_zero(env, tmp_path):  # noqa: F811
    res = PD.plan_default(env["inp"], planned_size=SIZE, preset_dir=tmp_path)  # thư mục rỗng
    assert res.provenance["catalog_select"]["status"] == PD.STATUS_UNKNOWN_CONFIG
    assert res.provenance["refine"]["status"] == PD.STATUS_UNKNOWN_CONFIG
    assert res.refined == () and res.provenance["refine"]["evaluations"] == 0
    assert res.provenance["catalog_select"]["selected_ref"] is None  # UNKNOWN, không bịa
    assert "config_error" in res.provenance
    # preset hỏng nhãn -> cũng UNKNOWN
    d = tmp_path / "bad"
    d.mkdir()
    for name in (PD.PRESET_VNS, PD.PRESET_REFINE, PD.PRESET_DEMO):
        shutil.copy(PD.PRESET_DIR / name, d / name)
    data = json.loads((d / PD.PRESET_VNS).read_text(encoding="utf-8"))
    data["requires_doctor_confirmation"] = False
    (d / PD.PRESET_VNS).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PD.PlanningPresetError):
        PD.load_planning_presets(d)
    assert PD.plan_default(env["inp"], planned_size=SIZE, preset_dir=d).provenance["refine"]["status"] == PD.STATUS_UNKNOWN_CONFIG


def test_no_planned_size_leaves_catalog_unknown(env):  # noqa: F811
    res = PD.plan_default(env["inp"], planned_size=None, refine_method="none")
    assert res.provenance["catalog_select"]["status"] == PD.STATUS_UNKNOWN_SIZE
    assert res.provenance["catalog_select"]["selected_ref"] is None
    assert res.provenance["refine"]["status"] == PD.STATUS_SKIPPED and res.candidates == res.grid_candidates


def test_old_variants_still_callable_for_ab(env):  # noqa: F811
    a = PD.plan_default(env["inp"], planned_size=SIZE, catalog_method="ivn_maxscore", refine_method="ivn_k6_vns",
                        catalog_kwargs=dict(rel_tol_d=0.5, rel_tol_l=0.5, allow_wider=True, allow_longer=True))
    assert a.provenance["catalog_select"]["method"] == "ivn_maxscore" and a.provenance["refine"]["vns_method"] == "ivn_k6_vns"
    k6 = PD.plan_default(env["inp"], planned_size=SIZE, refine_method="k6")
    assert k6.provenance["refine"]["algorithm"] == "generalized_pattern_search_compass"
    with pytest.raises(PD.PlanningPresetError):
        PD.plan_default(env["inp"], planned_size=SIZE, refine_method="nope")


def test_safety_guard_still_rejects_worse_refined_candidate(env, monkeypatch):  # noqa: F811
    grid = env["cands"]
    seed = next(c for c in grid if isinstance(c.metrics.get("clearance_canal_mm"), float))
    bad_metrics = dict(seed.metrics)
    bad_metrics["clearance_canal_mm"] = seed.metrics["clearance_canal_mm"] - 0.5  # xấu hơn seed
    bad = Candidate(id=f"{seed.id}__vns_bsr", plan=seed.plan, metrics=bad_metrics)

    def fake(planner_input, seeds, cfg, vns, *, method="bsr_vns"):
        rep = SeedReport(seeds[0].id, "improved", 0.0, 1.0, None, None, 3, "budget", bad.id)
        return RefineResult((bad,), (rep,), {"total_evaluations": 3, "algorithm": "fake"})

    monkeypatch.setattr(PD, "refine_candidates_vns", fake)
    monkeypatch.setattr(PD, "select_seed_candidates", lambda pool, cfg, n: [seed])
    res = PD.plan_default(env["inp"], planned_size=SIZE)
    assert res.refined == () and res.provenance["refine"]["guard_rejected"] == 1
