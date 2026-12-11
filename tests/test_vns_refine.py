"""Tests K15 ivn.vns_refine. 100% SYNTHETIC; moi tham so la THAM_SO_MO, khong phai nguong lam sang."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from ivn.plan_refine import RefineError, pattern_search_maximize, refine_candidates, select_seed_candidates
from ivn.planner import plan_with_diagnostics
from ivn.vns_refine import VnsConfig, refine_candidates_vns, vns_maximize
from tests.test_plan_refine import _cfg, env  # noqa: F401  (fixture tai su dung)

REPO = Path(__file__).resolve().parent.parent
Q0 = (0.0, 0.0)
LO, HI = (-2.0, -2.0), (2.0, 2.0)


def _valley(q):
    """Nep gap: toi uu giai tich (1,1) f=0; moi diem tren duong cheo x=y la diem dung cua compass."""
    return -(10.0 * abs(q[0] - q[1]) + 0.1 * abs(q[0] + q[1] - 2.0)), None


def _vns(rng_seed=3, budget=400, ev=_valley):
    return vns_maximize(ev, Q0, LO, HI, (0.7, 0.7), (0.2, 0.2), (0.01, 0.01), kmax=2, max_stall_rounds=4,
                        local_max_evaluations=60, max_evaluations=budget, rng_seed=rng_seed)


def test_vns_beats_compass_on_valley_analytic_and_is_deterministic():
    base = pattern_search_maximize(_valley, Q0, LO, HI, (0.5, 0.5), (0.01, 0.01), max_evaluations=400)
    assert base["value"] == pytest.approx(-0.2)  # ket tai (0,0): f = -0.1*|0+0-2|
    r = _vns()
    assert r["value"] > base["value"] + 1e-6
    assert r["value"] <= 0.0 + 1e-12  # khong vuot dap an giai tich
    assert _vns() == r
    assert r["evaluations"] <= 400


def test_vns_budget_bounds_invalid_and_never_accepts_minus_inf():
    r = _vns(budget=7)
    assert r["evaluations"] <= 7
    seen = []

    def ev(q):
        seen.append(q)
        return (-math.inf if q[0] > 0.5 else -abs(q[0] - 3.0)), None

    r = vns_maximize(ev, Q0, LO, HI, (0.7, 0.7), (0.2, 0.2), (0.01, 0.01), kmax=3, max_stall_rounds=3,
                     local_max_evaluations=30, max_evaluations=200, rng_seed=1)
    assert r["q"][0] <= 0.5 and r["value"] > -math.inf
    assert all(-2.0 <= v <= 2.0 for q in seen for v in q)
    bad = vns_maximize(lambda q: (-math.inf, None), Q0, LO, HI, (0.7, 0.7), (0.2, 0.2), (0.01, 0.01), kmax=1,
                       max_stall_rounds=1, local_max_evaluations=5, max_evaluations=10, rng_seed=0)
    assert bad["termination"] == "start_invalid"
    with pytest.raises(RefineError):
        vns_maximize(_valley, Q0, LO, HI, (0.7,), (0.2, 0.2), (0.01, 0.01), kmax=1, max_stall_rounds=1,
                     local_max_evaluations=5, max_evaluations=10, rng_seed=0)


def test_vns_config_validation_fail_closed():
    ok = dict(shake_step_mm=0.4, shake_step_deg=1.5, kmax=3, max_stall_rounds=2, rng_seed=1, local_step_mm=0.2,
              local_step_deg=0.8, local_min_step_mm=0.02, local_min_step_deg=0.1, local_max_evaluations=20)
    VnsConfig(**ok)
    for k, v in (("kmax", 0), ("kmax", True), ("shake_step_mm", 0.0), ("shake_step_deg", float("nan")),
                 ("rng_seed", 1.5), ("rng_seed", True), ("local_min_step_mm", 0.5), ("max_stall_rounds", -1)):
        with pytest.raises(RefineError):
            VnsConfig(**{**ok, k: v})
    with pytest.raises(TypeError):
        VnsConfig()  # khong co mac dinh


def _vcfg():
    return VnsConfig(shake_step_mm=0.4, shake_step_deg=1.5, kmax=4, max_stall_rounds=2, rng_seed=15,
                     local_step_mm=0.2, local_step_deg=0.8, local_min_step_mm=0.02, local_min_step_deg=0.1,
                     local_max_evaluations=25)


def test_refine_vns_never_worse_than_k6_same_budget_and_parity(env):  # noqa: F811
    cfg = _cfg(max_evaluations=120, max_total_evaluations=1000)
    seeds = select_seed_candidates(env["cands"], cfg, 2)
    k6 = refine_candidates(env["inp"], seeds, cfg)
    vn = refine_candidates_vns(env["inp"], seeds, cfg, _vcfg(), method="ivn_k6_vns")
    again = refine_candidates_vns(env["inp"], seeds, cfg, _vcfg(), method="ivn_k6_vns")
    assert [(r.seed_id, r.slack_after, r.q_after) for r in vn.reports] == \
        [(r.seed_id, r.slack_after, r.q_after) for r in again.reports]
    for a, b in zip(k6.reports, vn.reports):
        assert b.evaluations <= cfg.max_evaluations
        sa = a.slack_after if a.slack_after is not None else -math.inf
        sb = b.slack_after if b.slack_after is not None else -math.inf
        assert sb >= sa - 1e-9
    assert vn.provenance["algorithm"] == "pattern_search_then_vns_shaking"
    assert all(c.id.endswith("__vns") for c in vn.refined)
    # parity R1: chi so cua ung vien tinh chinh do lai boi planner tai dung pose.
    for c in vn.refined:
        seed_metrics = next(s.metrics for s in seeds if c.id.startswith(s.id))
        for key in ("clearance_canal_mm", "min_bone_wall_mm", "min_ridge_width_mm"):
            if seed_metrics.get(key) is not None:
                assert c.metrics[key] >= seed_metrics[key] - 1e-9  # cong an toan khong cho xau di
        assert c.metrics["collision_canal"] is False


def test_default_refine_bit_identical_and_py39(env):  # noqa: F811
    cfg = _cfg()
    seeds = select_seed_candidates(env["cands"], cfg, 1)
    a = refine_candidates(env["inp"], seeds, cfg)
    b = refine_candidates(env["inp"], seeds, cfg, optimizer=pattern_search_maximize)
    assert a.reports == b.reports and [c.metrics for c in a.refined] == [c.metrics for c in b.refined]
    assert a.provenance["algorithm"] == "generalized_pattern_search_compass"
    assert [c.id for c in a.refined] == [f"{s.id}__refined" for s in seeds if a.refined]
    for f in ("vns_refine.py", "plan_refine.py"):
        ast.parse((REPO / "ivn" / f).read_text(encoding="utf-8"), feature_version=(3, 9))
    with pytest.raises(RefineError):
        refine_candidates_vns(env["inp"], seeds, cfg, "khong_phai_VnsConfig")  # type: ignore[arg-type]
    with pytest.raises(RefineError):
        refine_candidates_vns(env["inp"], seeds, cfg, "khong_phai_VnsConfig", method="ivn_k6_vns")  # type: ignore[arg-type]


def test_untrusted_optimizer_result_is_reverified_fail_closed(env):  # noqa: F811
    """LOW-1: optimizer gia tra pose ngoai hop / xau hon seed => giu seed (khong them ung vien)."""
    cfg = _cfg(max_evaluations=40, max_total_evaluations=400)
    seeds = select_seed_candidates(env["cands"], cfg, 1)
    base = refine_candidates(env["inp"], seeds, cfg)
    assert base.refined, "can seed co the cai thien de test"
    good = base.refined[0]

    def forged(payload, value=1e9):
        def opt(evaluator, q0, lower, upper, steps, mins, **kw):
            return {"q": q0, "value": value, "payload": payload, "evaluations": 1,
                    "termination": "forged", "moves": 1}
        return opt

    # (a) ung vien that nhung tu pose NGOAI hop tin cay (hop thu nho) => bi tu choi.
    tight = _cfg(max_evaluations=40, max_total_evaluations=400, max_abs_offset_mm=(1.5, 0.2, 1.5))
    far = base.refined[0]  # pose tinh chinh co |db| ~ 0.75 > 0.2
    res = refine_candidates(env["inp"], seeds, tight, optimizer=forged(far))
    assert res.refined == () and res.reports[0].status in ("optimizer_rejected", "seed_outside_trust_region")
    # (b) payload la chinh ung vien xau hon seed (seed co min_bone_wall 0.375 => gia dung cap san cao hon)
    worse = [c for c in env["cands"] if c.id != seeds[0].id and
             c.metrics["clearance_canal_mm"] < seeds[0].metrics["clearance_canal_mm"] - 1e-6]
    if worse:
        res = refine_candidates(env["inp"], seeds, cfg, optimizer=forged(worse[0]))
        assert res.refined == () and res.reports[0].status == "optimizer_rejected"
    # (c) value gia cao nhung metric that khong cai thien slack => bi tu choi
    res = refine_candidates(env["inp"], seeds, cfg, optimizer=forged(seeds[0]))
    assert res.refined == () and res.reports[0].status == "optimizer_rejected"
    assert good is not None
