"""K11h (closing round): lateral walls inside mixed cells (Codex2 review of K11g e043443).

Rules (see docs/knowledge/K11.md, K11h): RBH lower bound is certified only if the ray reaches the
certified run through all-air cells (no mixed cell, no 1e-9 cell borrowing); the lift upper bound
returns L whenever a mixed cell lies in the padded cylinder window before the first certified run.
Every case must give a bound on the safe side of ground truth, or None / L. Synthetic parameters.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn import sinus as S
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import GeometryError

F = S.implant_sinus_first_floor_protrusion_upper_bound_mm


def _grid(sp, n, origin):
    sp = np.asarray(sp, float)
    aff = np.eye(4)
    aff[:3, :3] = np.diag(sp)
    aff[:3, 3] = origin
    vol = Volume(data=np.zeros((n[2], n[1], n[0]), np.float32), affine=aff, spacing=tuple(sp), series_uid="g")
    k, j, i = np.meshgrid(np.arange(n[2]), np.arange(n[1]), np.arange(n[0]), indexing="ij")
    P = np.stack([i * sp[0], j * sp[1], k * sp[2]], -1).astype(float) + np.asarray(origin, float)
    return vol, aff, P


def _lift_gt(p0, ax, L, r, fn):
    ts = np.linspace(0, L, int(L / 0.005) + 1)
    h = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(ax, h)
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    best = 0.0
    offs = [np.zeros(3)] + [
        rr * (math.cos(a) * u + math.sin(a) * v)
        for rr in r * np.sqrt(np.linspace(0.02, 1, 4))
        for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ]
    for o in offs:
        b = fn(p0 + o + ts[:, None] * ax)
        idx = np.flatnonzero(b)
        if idx.size == 0:
            g = L
        else:
            j = idx[0]
            while j < len(b) and b[j]:
                j += 1
            g = L - ts[j] if j < len(b) else 0.0
        best = max(best, g)
    return best


def _rbh_gt(site, ax, fn, dt=0.001):
    ts = np.arange(-3, 25, dt)
    b = fn(site + ts[:, None] * ax)
    i0 = int(round(3 / dt))
    if b[i0]:
        j = i0
        while j > 0 and b[j - 1]:
            j -= 1
    else:
        idx = np.flatnonzero(b[i0:])
        if idx.size == 0:
            return 0.0
        j = i0 + idx[0]
    k = j
    while k < len(b) - 1 and b[k + 1]:
        k += 1
    return float(ts[k] - ts[j])


def _hfun(x):
    return np.where(x < 0, 0.05, np.where(x < 11, 0.95, 2.95))


def _rbh(bm, sin, vol, aff, site, ax):
    return S.residual_bone_height(
        bm, sin, vol, site_lps=tuple(site), axis_lps=tuple(ax), error_budget_mm=0.0,
        bone_affine=aff, sinus_affine=aff, step_mm=0.05,
    ).rbh_lower_bound_mm


def test_case1_lift_lateral_wall_in_mixed_cell():
    vol, aff, P = _grid((0.25, 0.25, 1), (160, 96, 35), (-10.0, -12.0, -10.0))
    fn = lambda Q: Q[:, 2] >= _hfun(Q[:, 0])
    bm = fn(P.reshape(-1, 3)).reshape(P.shape[:3])
    ax = np.array([math.sqrt(0.91), 0, 0.3])
    p0 = np.array([-0.1, 0, 0.5])
    ub = F(bm, vol, platform_lps=tuple(p0), axis_lps=ax, length_mm=9, radius_mm=1, bone_affine=aff)
    assert ub >= _lift_gt(p0, ax, 9, 1, fn) - 1e-9
    assert ub == 9.0


def test_case2_rbh_t_crest_zero_exit_through_wall():
    vol, aff, P = _grid((0.25, 0.25, 1), (160, 96, 35), (-10.0, -12.0, -10.0))
    fn = lambda Q: (Q[:, 2] >= _hfun(Q[:, 0])) & (Q[:, 2] <= 12)
    Q = P.reshape(-1, 3)
    bm = fn(Q).reshape(P.shape[:3])
    sin = ((Q[:, 2] > 12) | ((Q[:, 0] >= 0) & (Q[:, 2] > 0.05) & (Q[:, 2] < _hfun(Q[:, 0])))).reshape(P.shape[:3])
    site, ax = np.array([-0.02, 0, 0.5]), np.array([0.1, 0, math.sqrt(0.99)])
    lb = _rbh(bm, sin, vol, aff, site, ax)
    assert lb is None or lb <= _rbh_gt(site, ax, fn) + 1e-9


def test_case3_rbh_eps_does_not_borrow_far_side_cell():
    vol, aff, P = _grid((1, 1, 1), (36, 36, 38), (-15.0, -15.0, -10.0))
    H = lambda x: np.where(x <= 1, 12.0, 2.0)
    fn = lambda Q: (Q[:, 2] >= 0) & (Q[:, 2] <= H(Q[:, 0]))
    Q = P.reshape(-1, 3)
    bm = fn(Q).reshape(P.shape[:3])
    sin = (Q[:, 2] > H(Q[:, 0])).reshape(P.shape[:3])
    site, ax = np.array([1 + 5e-10, 0.4, 0.5]), np.array([0, 0, 1.0])
    lb = _rbh(bm, sin, vol, aff, site, ax)
    assert lb is None or lb <= 2.0 + 1e-9


@pytest.mark.parametrize("seed", range(40))
def test_staircase_wall_tilted_axis_fuzz(seed):
    """Staircase wall (sub-voxel step) + tilted axis: lift ub >= GT, RBH lb None or <= GT."""
    rng = np.random.default_rng(1100 + seed)
    sp = (0.25, 0.25, 1.0) if seed % 2 == 0 else (0.5, 0.5, 0.5)
    n = (int(round(20 / sp[0])), int(round(16 / sp[1])), int(round(20 / sp[2])))
    vol, aff, P = _grid(sp, n, (-10.0, -8.0, -5.0))
    xw = float(rng.choice([0.0, rng.uniform(-1, 1)]))
    h1, h2 = rng.uniform(0.0, 1.0, 2) * sp[2]
    top = 9.0
    hf = lambda x: np.where(x < xw, h1, h2)
    fn = lambda Q: (Q[:, 2] >= hf(Q[:, 0])) & (Q[:, 2] <= top)
    Q = P.reshape(-1, 3)
    bm = fn(Q).reshape(P.shape[:3])
    sin = ((Q[:, 2] > top) | ((Q[:, 0] >= xw) & (Q[:, 2] < hf(Q[:, 0])) & (Q[:, 2] > min(h1, h2)))).reshape(P.shape[:3])
    ang = rng.uniform(0.0, 1.3)
    az = rng.uniform(0, 2 * np.pi)
    ax = np.array([math.sin(ang) * math.cos(az), math.sin(ang) * math.sin(az), math.cos(ang)])
    p0 = np.array([xw + rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5), rng.uniform(0.0, 1.0)])
    try:  # raising is a legal fail-closed outcome
        ub = F(bm, vol, platform_lps=tuple(p0), axis_lps=ax, length_mm=6.0, radius_mm=1.0, bone_affine=aff)
        assert ub >= _lift_gt(p0, ax, 6.0, 1.0, fn) - 1e-9
    except (S.SinusError, GeometryError):
        pass
    try:
        lb = _rbh(bm, sin, vol, aff, p0, ax)
        assert lb is None or lb <= _rbh_gt(p0, ax, fn) + 1e-9
    except (S.SinusError, GeometryError):
        pass


def test_report_data_warns_unknown_rbh_measurement():
    """Owner A: an RBH measurement flagged UNKNOWN (or with no value) shows the clinician-confirmation label."""
    from ivn.report_data import LEVEL_NOT_COMPUTABLE, build_warnings

    base = {"review_status": "approved", "decision": {"rejected": {}}, "qc": {}}
    for meas in (
        {"id": "m1", "type": "residual_bone_height", "value_mm": None},
        {"id": "m1", "type": "residual_bone_height", "value_mm": 5.0, "note": "UNKNOWN: đo tay"},
    ):
        w = build_warnings({**base, "measurements": [meas]})
        hits = [x for x in w if "cần bác sĩ đo tay xác nhận" in x["text"]]
        assert hits and hits[0]["level"] == LEVEL_NOT_COMPUTABLE
    w = build_warnings({**base, "measurements": [{"id": "m1", "type": "residual_bone_height", "value_mm": 5.0}]})
    assert not [x for x in w if "cần bác sĩ đo tay xác nhận" in x["text"]]


@pytest.mark.parametrize(
    "metric", ["residual_bone_height_display_uncertified_mm", "residual_bone_height_display_mm"]
)
def test_constraint_on_uncertified_display_rbh_raises(metric):
    """Owner A / K11hR MED: the uncertified display RBH can never be a decision gate."""
    from ivn.decision import Constraint
    from ivn.decision.model import DecisionError

    with pytest.raises(DecisionError):
        Constraint("C-BAD", metric, ">=", 4.0, source="synthetic-test")


def test_adapter_display_rbh_metric_is_renamed_uncertified():
    from ivn.decision import adapter

    src = open(adapter.__file__, encoding="utf-8").read()
    assert "residual_bone_height_display_uncertified_mm" in src
    assert '"residual_bone_height_display_mm"' not in src
