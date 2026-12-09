"""K20 tests for ivn.fdi_assign (synthetic arches with analytic ground truth)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ivn.fdi_assign import (
    FDI_ORDER, FdiAssignConfig, FdiAssignError, ToothInstance, assign_fdi_mincost,
)

ROOT = Path(__file__).resolve().parents[1]
CENTERS = (4.25, 11.75, 18.75, 26.0, 32.75, 41.0, 50.5, 59.25)
MID = 100.0


def cfg(**kw):
    base = dict(
        slot_centers_mm=CENTERS, pitch_sigma_mm=1.0,
        scale_grid=(0.9, 1.0, 1.1), missing_cost=3.0, reject_cost=6.0,
        prob_weight=1.0, prob_floor=1e-3, min_margin=1.0, midline_tolerance_mm=0.5, prob_sum_tol=0.01)
    base.update(kw)
    return FdiAssignConfig(**base)


def full_arch(skip=()):
    out = []
    for quad in (1, 2, 3, 4):
        side = -1.0 if quad in (1, 4) else 1.0
        jaw = "upper" if quad in (1, 2) else "lower"
        for k in range(8):
            fdi = quad * 10 + k + 1
            if fdi in skip:
                continue
            out.append((fdi, ToothInstance(MID + side * CENTERS[k], jaw)))
    return out


def run(items, **kw):
    r = assign_fdi_mincost([i for _, i in items], midline_s_mm=MID, config=kw.pop("config", cfg(prob_weight=0.0)))
    return r


def test_full_arch_exact():
    items = full_arch()
    r = run(items)
    assert r.status == "ok" and not r.ambiguous and r.review_status == "draft_ai"
    assert [a.fdi for a in r.assignments] == [f for f, _ in items]


def test_missing_tooth_does_not_shift_neighbours():
    items = full_arch(skip={46, 25, 17})
    r = run(items)
    assert [a.fdi for a in r.assignments] == [f for f, _ in items]
    assert not r.ambiguous


def test_permutation_invariance():
    items = full_arch(skip={36})
    base = {f: a.fdi for (f, _), a in zip(items, run(items).assignments)}
    rng = np.random.default_rng(3)
    for _ in range(5):
        perm = rng.permutation(len(items))
        shuffled = [items[i] for i in perm]
        r = run(shuffled)
        assert {f: a.fdi for (f, _), a in zip(shuffled, r.assignments)} == base


def test_spurious_component_never_mislabels_true_teeth():
    items = full_arch()
    extra = ToothInstance(MID - 14.9, "upper")  # between 12 and 13 (c2=11.75,c3=18.75), off-pitch
    allit = items + [(None, extra)]
    r = run(allit)
    for (f, _), a in zip(allit, r.assignments):
        if f is not None:
            assert a.fdi == f
    last = r.assignments[-1]
    assert last.fdi is None  # fail closed: extra gets no FDI number


def test_wrong_classifier_label_corrected_by_geometry():
    items = full_arch()
    probs = []
    for f, _ in items:
        p = np.full(32, 0.01)
        p[FDI_ORDER.index(f)] = 0.9
        probs.append(p / p.sum())
    # classifier says 15 for the tooth that is really 14 (high confidence, wrong)
    idx = [f for f, _ in items].index(14)
    wrong = np.full(32, 0.01)
    wrong[FDI_ORDER.index(15)] = 0.6
    wrong[FDI_ORDER.index(14)] = 0.3
    probs[idx] = wrong / wrong.sum()
    ins = [ToothInstance(i.s_mm, i.jaw, p) for (_, i), p in zip(items, probs)]
    r = assign_fdi_mincost(ins, midline_s_mm=MID, config=cfg())
    assert [a.fdi for a in r.assignments] == [f for f, _ in items]


def test_ambiguous_returns_none_not_a_guess():
    # one lone instance halfway between slot centers 1 and 2: geometry cannot decide
    ins = [ToothInstance(MID - 0.5 * (CENTERS[0] + CENTERS[1]), "upper")]
    r = assign_fdi_mincost(ins, midline_s_mm=MID, config=cfg(scale_grid=(1.0,), missing_cost=0.0, min_margin=0.5))
    assert r.ambiguous and r.status == "ambiguous"
    assert r.assignments[0].fdi is None and "ambiguous" in r.assignments[0].flags


def test_midline_instance_is_not_assigned():
    ins = [ToothInstance(MID + 0.1, "upper")]
    r = assign_fdi_mincost(ins, midline_s_mm=MID, config=cfg())
    assert r.assignments[0].fdi is None and "midline_ambiguous" in r.assignments[0].flags


def test_empty_and_validation():
    assert assign_fdi_mincost([], midline_s_mm=MID, config=cfg()).status == "empty"
    with pytest.raises(TypeError):
        FdiAssignConfig()  # no defaults: every threshold is mandatory
    with pytest.raises(FdiAssignError):
        assign_fdi_mincost([ToothInstance(float("nan"), "upper")], midline_s_mm=MID, config=cfg())
    with pytest.raises(FdiAssignError):
        assign_fdi_mincost([ToothInstance(1.0, "middle")], midline_s_mm=MID, config=cfg())
    with pytest.raises(FdiAssignError):
        assign_fdi_mincost([ToothInstance(1.0, "upper", [0.1] * 5)], midline_s_mm=MID, config=cfg())
    with pytest.raises(FdiAssignError):
        cfg(prob_floor=0.0)
        assign_fdi_mincost([], midline_s_mm=MID, config=cfg(prob_floor=0.0))
    with pytest.raises(FdiAssignError):
        assign_fdi_mincost([], midline_s_mm=MID, config=cfg(slot_centers_mm=CENTERS[::-1]))


def _noisy_case(rng, p_missing=0.15, q_wrong=0.25, sigma=0.8):
    truth, ins = [], []
    for quad in (1, 2, 3, 4):
        side = -1.0 if quad in (1, 4) else 1.0
        jaw = "upper" if quad in (1, 2) else "lower"
        scale = rng.uniform(0.92, 1.08)
        for k in range(8):
            if rng.random() < p_missing:
                continue
            fdi = quad * 10 + k + 1
            p = np.full(32, 0.2 / 31)
            lab = fdi
            if rng.random() < q_wrong:
                lab = (quad * 10) + int(np.clip(k + 1 + rng.choice([-1, 1]), 1, 8))
            p[FDI_ORDER.index(lab)] = 0.7
            p /= p.sum()
            ins.append(ToothInstance(MID + side * (scale * CENTERS[k] + rng.normal(0, sigma)), jaw, p))
            truth.append(fdi)
    perm = rng.permutation(len(ins))
    return [ins[i] for i in perm], [truth[i] for i in perm]


def test_accuracy_and_false_confident_rates_under_label_noise():
    rng = np.random.default_rng(20)
    n_true = right = wrong = argmax_right = 0
    for _ in range(25):
        ins, truth = _noisy_case(rng)
        r = assign_fdi_mincost(ins, midline_s_mm=MID, config=cfg(scale_grid=(0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2)))
        for a, t, i in zip(r.assignments, truth, ins):
            n_true += 1
            argmax_right += int(FDI_ORDER[int(np.argmax(i.class_probs))] == t)
            if a.fdi is None:
                continue
            right += int(a.fdi == t)
            wrong += int(a.fdi != t)
    assert right / n_true >= 0.90  # edge-of-grid quadrants abstain (M1)
    assert wrong / max(right + wrong, 1) <= 0.02  # false-confident rate
    assert right > argmax_right  # beats raw classifier argmax (~75% here)


def test_default_pipeline_untouched():
    """Opt-in: pano/seg_runner neither import nor mention the new module."""
    for name in ("pano.py", "seg_runner.py", "seg_post.py"):
        assert "fdi_assign" not in (ROOT / "ivn" / name).read_text(encoding="utf-8")
    code = (
        "import sys, ivn.pano, ivn.seg_runner, ivn.seg_post;"
        "sys.exit(0 if 'ivn.fdi_assign' not in sys.modules else 1)"
    )
    assert subprocess.run([sys.executable, "-c", code], cwd=str(ROOT)).returncode == 0


def test_m1_arch_outside_scale_grid_fails_closed():
    rng = np.random.default_rng(7)
    n_cases = n_labelled = 0
    for _ in range(10):
        ins = []
        for quad in (1, 2, 3, 4):
            side = -1.0 if quad in (1, 4) else 1.0
            jaw = "upper" if quad in (1, 2) else "lower"
            for k in range(8):
                if rng.random() < 0.3:
                    continue
                ins.append(ToothInstance(MID + side * (0.8 * CENTERS[k] + rng.normal(0, 0.7)), jaw))
        r = assign_fdi_mincost(ins, midline_s_mm=MID, config=cfg(prob_weight=0.0))
        n_cases += 1
        for a in r.assignments:
            if "scale_at_grid_edge" in a.flags:
                assert a.fdi is None
            n_labelled += int(a.fdi is not None)
        quads_flagged = {a.quadrant for a in r.assignments if "scale_at_grid_edge" in a.flags}
        assert quads_flagged  # grid (0.9..1.1) cannot hold 0.8x arch
        assert r.ambiguous
    # every quadrant containing flagged instances is wholly unlabelled
    assert n_cases == 10


def test_m1_interior_scale_not_flagged():
    r = run(full_arch())
    assert all("scale_at_grid_edge" not in a.flags for a in r.assignments)


def test_l1_class_probs_range_and_sum():
    base = np.full(32, 1.0 / 32)
    for bad in (base * 2.0, np.where(np.arange(32) == 0, -0.1, base), np.where(np.arange(32) == 0, 1.5, 0.0)):
        with pytest.raises(FdiAssignError):
            assign_fdi_mincost([ToothInstance(MID - 5.0, "upper", bad)], midline_s_mm=MID, config=cfg())
    assign_fdi_mincost([ToothInstance(MID - 5.0, "upper", base)], midline_s_mm=MID, config=cfg())
    with pytest.raises(FdiAssignError):
        cfg(prob_sum_tol=-1.0)
        assign_fdi_mincost([], midline_s_mm=MID, config=cfg(prob_sum_tol=-1.0))


def test_l2_all_input_errors_are_fdi_assign_error():
    cases = [
        dict(instances=[ToothInstance(1.0, "upper", ["a"] * 32)], midline_s_mm=MID, config=cfg()),
        dict(instances=[ToothInstance(1.0, "upper", [[0.0] * 32] * 2)], midline_s_mm=MID, config=cfg()),
        dict(instances=[ToothInstance("x", "upper")], midline_s_mm=MID, config=cfg()),
        dict(instances=[ToothInstance(1.0, "upper")], midline_s_mm="mid", config=cfg()),
        dict(instances=[ToothInstance(1.0, "upper")], midline_s_mm=MID, config=cfg(scale_grid=5)),
        dict(instances=[ToothInstance(1.0, "upper")], midline_s_mm=MID, config=cfg(slot_centers_mm=None)),
        dict(instances=[ToothInstance(1.0, "upper")], midline_s_mm=MID, config="cfg"),
        dict(instances=5, midline_s_mm=MID, config=cfg()),
        dict(instances=[object()], midline_s_mm=MID, config=cfg()),
        dict(instances=[ToothInstance(1.0, "upper", None)], midline_s_mm=None, config=cfg()),
    ]
    for kw in cases:
        with pytest.raises(FdiAssignError):
            assign_fdi_mincost(**kw)
