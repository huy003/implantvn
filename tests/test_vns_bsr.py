"""P-01 / A06: VNS cấu trúc BSR (6 biến, 5 láng giềng cố định, không restart). Đáp án giải tích; 100% synthetic."""
from __future__ import annotations

import math

import pytest

from ivn.plan_refine import RefineError, pattern_search_maximize, refine_candidates, select_seed_candidates
from ivn.vns_refine import (
    BsrVnsConfig, VnsConfig, bsr_neighborhoods, refine_candidates_vns, vns_bsr_maximize, _radius_levels,
)
from tests.test_plan_refine import _cfg, env  # noqa: F401


def _rec(fn):
    seen = []

    def ev(q):
        seen.append(tuple(q))
        return fn(q), None
    return ev, seen


def test_config_defaults_are_decoded_constants_and_seed_required():
    c = BsrVnsConfig(rng_seed=1)
    assert (c.kmax, c.max_stall_rounds, c.epsilon) == (15, 5, 0.001)
    assert (c.pos_large_mm, c.pos_small_mm, c.ang_large_deg, c.ang_small_deg) == (2.0, 0.5, 4.0, 1.0)
    assert (c.shake_pos_mm, c.shake_ang_deg) == (0.5, 1.0)
    with pytest.raises(TypeError):
        BsrVnsConfig()
    for bad in (dict(kmax=0), dict(epsilon=0.0), dict(pos_small_mm=float("nan")), dict(rng_seed=1.5),
                dict(radius_candidate_refs="abc")):
        with pytest.raises(RefineError):
            BsrVnsConfig(**{"rng_seed": 1, **bad})


def test_five_neighbourhoods_in_fixed_order():
    nb = bsr_neighborhoods(BsrVnsConfig(rng_seed=1))
    assert nb == (((0, 1, 2), 2.0), ((0, 1, 2), 0.5), ((3, 4), 4.0), ((3, 4), 1.0), ((5,), 1.0))
    assert len(bsr_neighborhoods(BsrVnsConfig(rng_seed=1), with_radius=False)) == 4


def test_vnd_order_steps_and_no_restart_exact_trajectory():
    # f = -|x - 3| trên 1 biến, không lắc (s=0): quỹ đạo giải tích. Lân cận lớn bước 2 -> 2; lớn lại: 4 (-1) không tốt hơn;
    # lân cận nhỏ bước 0.5: 2.5 -> 3.0 (f=0); 3.5 không tốt hơn. KHÔNG quay lại lân cận lớn trong cùng VND.
    ev, seen = _rec(lambda q: -abs(q[0] - 3.0))
    r = vns_bsr_maximize(ev, (0.0,), (-10.0,), (10.0,), (((0,), 2.0), ((0,), 0.5)), (0.0,), kmax=1, max_stall_rounds=1,
                         epsilon=0.001, max_evaluations=100, rng_seed=0)
    assert [x[0] for x in seen[:8]] == [0.0, 2.0, -2.0, 4.0, 2.5, 1.5, 3.0, 3.5]
    assert r["q"] == (3.0,) and r["value"] == 0.0 and r["termination"] == "stalled"


def test_round_and_shake_counts_with_no_improvement():
    # Hàm hằng: không bao giờ cải thiện. Dừng sau > max_stall_rounds vòng thất bại liên tiếp => max_stall+1 vòng;
    # mỗi vòng k = 0..kmax => kmax lần lắc (k >= 1).
    ev, _ = _rec(lambda q: 0.0)
    r = vns_bsr_maximize(ev, (0.0, 0.0), (-9.0, -9.0), (9.0, 9.0), (((0, 1), 1.0),), (0.5, 0.5), kmax=15,
                         max_stall_rounds=5, epsilon=0.001, max_evaluations=10000, rng_seed=7)
    assert r["rounds"] == 6 and r["shakes"] == 6 * 15 and r["moves"] == 0 and r["termination"] == "stalled"


def test_zero_shake_coordinate_never_moves_and_box_respected():
    ev, seen = _rec(lambda q: -(q[0] - 0.4) ** 2 - (q[1] + 0.3) ** 2 - 100.0 * q[2] ** 2)
    r = vns_bsr_maximize(ev, (0.0, 0.0, 0.0), (-1.0, -1.0, 0.0), (1.0, 1.0, 0.0),
                         (((0, 1), 0.5), ((2,), 1.0)), (0.5, 0.5, 0.0), kmax=5, max_stall_rounds=2, epsilon=1e-6,
                         max_evaluations=500, rng_seed=3)
    assert all(abs(q[2]) == 0.0 for q in seen)                       # biên thứ 3 đóng băng (hộp [0,0], lắc 0)
    assert all(-1.0 <= q[0] <= 1.0 and -1.0 <= q[1] <= 1.0 for q in seen)
    # Điểm vượt hộp bị BỎ QUA (không kẹp): từ 0.5 đi +0.5 -> 1.0 (trong hộp) nhưng 1.5 không bao giờ được thử.
    assert r["value"] > -0.2


def test_epsilon_is_strict_improvement_threshold():
    f = lambda q: 0.0005 * q[0]                                         # noqa: E731
    for step, moved in ((2.0, False), (4.0, True)):                    # 0.0010 không > 0.001; 0.0020 > 0.001
        ev, _ = _rec(f)
        r = vns_bsr_maximize(ev, (0.0,), (-100.0,), (100.0,), (((0,), step),), (0.0,), kmax=1, max_stall_rounds=1,
                             epsilon=0.001, max_evaluations=100, rng_seed=0)
        assert (r["q"][0] > 0.0) is moved


def test_invalid_never_accepted_budget_and_start_invalid():
    ev, seen = _rec(lambda q: -math.inf if q[0] > 0.5 else -abs(q[0] - 3.0))
    r = vns_bsr_maximize(ev, (0.0,), (-2.0,), (9.0,), (((0,), 0.25),), (0.5,), kmax=3, max_stall_rounds=2, epsilon=1e-9,
                         max_evaluations=300, rng_seed=1)
    assert r["q"][0] <= 0.5 and r["value"] > -math.inf
    assert r["evaluations"] <= 300
    r = vns_bsr_maximize(ev, (0.0,), (-2.0,), (9.0,), (((0,), 0.25),), (0.5,), kmax=3, max_stall_rounds=2, epsilon=1e-9,
                         max_evaluations=4, rng_seed=1)
    assert r["evaluations"] <= 4 and r["termination"] == "budget"
    bad = vns_bsr_maximize(lambda q: (-math.inf, None), (0.0,), (-1.0,), (1.0,), (((0,), 0.5),), (0.5,), kmax=1,
                           max_stall_rounds=1, epsilon=0.1, max_evaluations=10, rng_seed=0)
    assert bad["termination"] == "start_invalid"
    with pytest.raises(RefineError):
        vns_bsr_maximize(ev, (0.0,), (-1.0,), (1.0,), (((3,), 0.5),), (0.5,), kmax=1, max_stall_rounds=1,
                         epsilon=0.1, max_evaluations=10, rng_seed=0)


def _valley(q):
    return -(10.0 * abs(q[0] - q[1]) + 0.1 * abs(q[0] + q[1] - 2.0)), None


def test_valley_compass_stuck_vns_escapes_deterministic_by_seed():
    base = pattern_search_maximize(_valley, (0.0, 0.0), (-2, -2), (2, 2), (0.5, 0.5), (0.01, 0.01), max_evaluations=400)
    assert base["value"] == pytest.approx(-0.2)
    vals = []
    for seed in range(8):
        a = vns_bsr_maximize(_valley, (0.0, 0.0), (-2, -2), (2, 2), (((0,), 0.5), ((1,), 0.5)), (0.7, 0.7), kmax=6,
                             max_stall_rounds=4, epsilon=1e-6, max_evaluations=2000, rng_seed=seed)
        b = vns_bsr_maximize(_valley, (0.0, 0.0), (-2, -2), (2, 2), (((0,), 0.5), ((1,), 0.5)), (0.7, 0.7), kmax=6,
                             max_stall_rounds=4, epsilon=1e-6, max_evaluations=2000, rng_seed=seed)
        assert a == b                                              # tất định theo hạt giống
        assert -0.2 - 1e-9 <= a["value"] <= 1e-12                    # không tệ hơn start, không vượt đáp án giải tích 0
        vals.append(a["value"])
    assert max(vals) > -0.2 + 1e-6                                  # ít nhất một hạt giống thoát nếp gấp


def test_radius_levels_adjacent_catalog_diameters_same_model_and_length(env):  # noqa: F811
    inp = env["inp"]
    refs, i0 = _radius_levels(inp, "SYNTH-3.0x10.0", BsrVnsConfig(rng_seed=1))
    assert refs == ("SYNTH-3.0x10.0",) and i0 == 0                    # lưới giới hạn catalog_subset_refs: không tự mở rộng
    wide = BsrVnsConfig(rng_seed=1, radius_candidate_refs=("SYNTH-5.0x10.0", "SYNTH-4.0x10.0", "SYNTH-4.0x8.5",
                                                           "SYNTH-4.5x10.0"))
    refs, i0 = _radius_levels(inp, "SYNTH-3.0x10.0", wide)
    assert refs == ("SYNTH-3.0x10.0", "SYNTH-4.0x10.0", "SYNTH-4.5x10.0", "SYNTH-5.0x10.0") and i0 == 0   # 4.0x8.5 khác chiều dài
    with pytest.raises(RefineError):
        _radius_levels(inp, "KHONG-CO", wide)


def _bcfg(**kw):
    return BsrVnsConfig(rng_seed=15, kmax=3, max_stall_rounds=1, epsilon=1e-6, **kw)


def test_refine_bsr_default_method_safety_parity_and_determinism(env):  # noqa: F811
    cfg = _cfg(max_evaluations=120, max_total_evaluations=1000)
    seeds = select_seed_candidates(env["cands"], cfg, 2)
    a = refine_candidates_vns(env["inp"], seeds, cfg, _bcfg())
    b = refine_candidates_vns(env["inp"], seeds, cfg, _bcfg())
    assert [(r.seed_id, r.slack_after, r.q_after) for r in a.reports] == [(r.seed_id, r.slack_after, r.q_after) for r in b.reports]
    assert a.provenance["algorithm"] == "bsr_vns_6var_5nbr_no_restart" and a.provenance["vns_method"] == "bsr_vns"
    assert all(c.id.endswith("__vns_bsr") for c in a.refined)
    for rep in a.reports:
        assert rep.evaluations <= cfg.max_evaluations
        if rep.slack_after is not None and rep.slack_before is not None:
            assert rep.slack_after >= rep.slack_before - 1e-9         # không tệ hơn seed
    for c in a.refined:
        sm = next(s.metrics for s in seeds if c.id.startswith(s.id))
        for key in ("clearance_canal_mm", "min_bone_wall_mm", "min_ridge_width_mm"):
            if sm.get(key) is not None:
                assert c.metrics[key] >= sm[key] - 1e-9                # cổng an toàn vẫn bắt buộc
        assert c.metrics["collision_canal"] is False


def test_refine_bsr_radius_moves_use_catalog_diameters_and_stay_guarded(env):  # noqa: F811
    cfg = _cfg(max_evaluations=150, max_total_evaluations=1000)
    seeds = select_seed_candidates(env["cands"], cfg, 1)
    wide = _bcfg(radius_candidate_refs=("SYNTH-4.0x10.0", "SYNTH-4.5x10.0", "SYNTH-5.0x10.0"))
    res = refine_candidates_vns(env["inp"], seeds, cfg, wide)
    allowed = {"SYNTH-3.0x10.0", "SYNTH-4.0x10.0", "SYNTH-4.5x10.0", "SYNTH-5.0x10.0"}
    for c in res.refined:
        assert c.plan.catalog_ref in allowed
        sm = seeds[0].metrics
        for key in ("clearance_canal_mm", "min_bone_wall_mm"):
            if sm.get(key) is not None:
                assert c.metrics[key] >= sm[key] - 1e-9
    assert all(len(r.q_after) == 6 for r in res.reports if r.q_after is not None and r.status != "seed_outside_trust_region")


def test_method_dispatch_and_type_errors(env):  # noqa: F811
    cfg = _cfg()
    seeds = select_seed_candidates(env["cands"], cfg, 1)
    with pytest.raises(RefineError):
        refine_candidates_vns(env["inp"], seeds, cfg, _bcfg(), method="khong_co")
    with pytest.raises(RefineError):
        refine_candidates_vns(env["inp"], seeds, cfg, _bcfg(), method="ivn_k6_vns")        # cấu hình sai loại
    old = VnsConfig(shake_step_mm=0.4, shake_step_deg=1.5, kmax=2, max_stall_rounds=1, rng_seed=1, local_step_mm=0.2,
                    local_step_deg=0.8, local_min_step_mm=0.02, local_min_step_deg=0.1, local_max_evaluations=10)
    with pytest.raises(RefineError):
        refine_candidates_vns(env["inp"], seeds, cfg, old)                                 # mặc định bsr cần BsrVnsConfig
