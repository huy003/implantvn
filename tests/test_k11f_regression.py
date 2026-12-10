"""K11f: regression set for the K11c bounds (counterexamples found during K11d/K11e research).

Deterministic phantoms (parameters fixed below; reproduced from the lfuzz generator seeds noted
in each name). None depends on the opt-in half-space mode. The default K11c bounds must stay
conservative on every case:
- mix348: a 1.3-voxel slanted step (H = 0.65 mm on a 0.5 mm grid) whose first floor sits ~0.3 mm
  below the platform; GT 10.77 mm (10.58 mm on the mask-nearest samples). A plane-consistent
  relaxation returned 6.16 here (K11e round 1/2), K11c returns L.
- cav294 / cav443: cavities near the crest that a nearest-voxel-sampling RBH rule accepted
  (lb 10.2 vs GT 1.46; 3.0 vs 0.62). K11c must return None or lb <= GT.
- cx1 (RBH hole), cx2 (lift step edge): original Codex counterexamples.
Synthetic parameters only, not clinical thresholds.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn import sinus as S
from ivn.geom.dicom_io import Volume

CASES = {'cav294': {'H': 2.0,
            'L': 6.550813990167706,
            'R': [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            'ax': [-0.029110913719122836, -0.4726217067812813, 0.8807844668144336],
            'c0': -0.3311941897896362,
            'c1': 10.613422039497976,
            'cav': [([0.44363162733871975, -3.0567549349447103, 1.7952153667259487],
                     [2.5207118239491293, 4.4837650794418025, 3.650548503411423],
                     0),
                    ([-1.7608887294943971, -4.048741134966532, 2.942820452778957],
                     [4.539425627646961, 2.5867663969639425, 3.5344153090459964],
                     0)],
            'nc': [0.03530267360522916, -0.4489912167710628, 0.8928385119934977],
            'nf': [0.2371463954507617, 0.33308775506227156, 0.9125865079828253],
            'origin': [-16.860961001935184, -17.174607052296476, -17.158828382459184],
            'p0': [-0.13392140447893372, -0.3596662201220232, -0.25036810271289206],
            'r': 1.8749333957461574,
            'rot': False,
            'shape': [34, 34, 34],
            'site': [-0.7333496269237253, -0.6644114884616118, 0.6033782413240647],
            'sp': [1.0, 1.0, 1.0],
            'use_step': False,
            'wall': [-0.4752507335963847, -0.07931496073349477, -0.876268153717766],
            'wc': -0.26919089422559883},
 'cav443': {'H': 0.5,
            'L': 9.553319038569887,
            'R': [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
            'ax': [-0.039396844678610224, -0.053949702587284286, 0.9977661640986394],
            'c0': 0.6096184331466652,
            'c1': 5.937654909006573,
            'cav': [([1.269484608221475, -1.6591194688939168, 1.3463954006463914],
                     [2.421372948605419, 1.4765780436920883, 2.2728061375997033],
                     0),
                    ([-2.2911625494913173, 3.9304835120588355, 4.012164423329647],
                     [1.4349792258672354, 0.7845844581898508, 0.5682579379641887],
                     1)],
            'nc': [-0.5953367475933586, 0.20274920031608717, 0.7774747061712997],
            'nf': [0.2674256748414786, 0.10489851541332453, 0.9578516638288312],
            'origin': [-16.906904645672814, -16.842969696964538, -17.09981373828495],
            'p0': [0.2702113337003058, -0.8092615319158749, -0.2596858475375423],
            'r': 2.462414270876646,
            'rot': False,
            'shape': [68, 68, 68],
            'site': [0.2702113337003058, -0.8092615319158749, -0.2596858475375423],
            'sp': [0.5, 0.5, 0.5],
            'use_step': False,
            'wall': [0.06842675908058256, -0.9612935858930586, 0.26689402459139605],
            'wc': -1.7864162507795962},
 'mix348': {'H': 0.65,
            'L': 10.872303043341569,
            'R': [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
            'ax': [0.033066392939765155, 0.031807561538821055, 0.9989468918250395],
            'c0': 0.6791576327847231,
            'c1': 6.649667454583168,
            'cav': [([-0.7244246571030717, -0.31432049804133716, 4.473172696996525],
                     [2.779534565041363, 1.5792759388649777, 2.964437524237569],
                     0)],
            'nc': [-0.03836072362665968, -0.03346543063985258, 0.998703419356782],
            'nf': [0.17046393858460576, -0.06918175734201353, 0.9829323120608532],
            'origin': [-17.049628971408737, -16.933382892601195, -16.879475344693525],
            'p0': [2.9305644037076948, -1.4830489757420278, 0.6782770501443607],
            'r': 1.4002922311981398,
            'rot': False,
            'shape': [68, 68, 68],
            'sp': [0.5, 0.5, 0.5],
            'use_step': True,
            'wall': [0.3726994116783082, 0.5535020866188721, 0.7448023822754579],
            'wc': 0.7835525344062844}}


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _vol(sp, n, origin):
    aff = np.eye(4)
    aff[:3, :3] = np.diag(np.asarray(sp, float))
    aff[:3, 3] = origin
    vol = Volume(data=np.zeros((n[2], n[1], n[0]), np.float32), affine=aff, spacing=tuple(sp), series_uid="k11f")
    k, j, i = np.meshgrid(np.arange(n[2]), np.arange(n[1]), np.arange(n[0]), indexing="ij")
    ijk = np.stack([i, j, k], -1).reshape(-1, 3).astype(float)
    return vol, aff, ((aff[:3, :3] @ ijk.T).T + aff[:3, 3]).reshape(n[2], n[1], n[0], 3)


def _build(name):
    c = CASES[name]
    vol, aff, P = _vol(c["sp"], (c["shape"][2], c["shape"][1], c["shape"][0]), c["origin"])
    nc, nf, wall = (np.array(c[k]) for k in ("nc", "nf", "wall"))

    def bone(pt):
        pt = pt.reshape(-1, 3)
        thr = c["c0"] + (c["H"] * (pt @ wall > c["wc"]) if c["use_step"] else 0.0)
        b = (pt @ nc >= thr) & (pt @ nf <= c["c1"])
        for ctr, dims, typ in c["cav"]:
            d = pt - np.array(ctr)
            dims = np.array(dims)
            inside = (np.abs(d) <= dims / 2).all(1) if typ == 0 else (((d / (dims / 2)) ** 2).sum(1) <= 1)
            b &= ~inside
        return b

    bm = bone(P).reshape(P.shape[:3])
    return c, vol, aff, P, bm, bone, nf


def _gt_lift(p0, ax, L, r, fn, nr=7, na=32):
    ts = np.linspace(0, L, int(L / 0.01) + 1)
    h = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
    u = _unit(np.cross(ax, h))
    v = np.cross(ax, u)
    best = 0.0
    offs = [np.zeros(3)] + [
        rr * (math.cos(a) * u + math.sin(a) * v)
        for rr in r * np.sqrt(np.linspace(0.04, 1, nr)) for a in np.linspace(0, 2 * np.pi, na, endpoint=False)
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


def _nearest_fn(bm, aff):
    inv = np.linalg.inv(aff)

    def fn(pt):
        ijk = np.rint((inv[:3, :3] @ pt.T).T + inv[:3, 3]).astype(int)
        nk, nj, ni = bm.shape
        ok = (ijk[:, 0] >= 0) & (ijk[:, 0] < ni) & (ijk[:, 1] >= 0) & (ijk[:, 1] < nj) & (ijk[:, 2] >= 0) & (ijk[:, 2] < nk)
        out = np.zeros(len(pt), bool)
        i = ijk[ok]
        out[ok] = bm[i[:, 2], i[:, 1], i[:, 0]]
        return out

    return fn


def _gt_rbh(site, ax, bone, tmax=40.0, dt=0.01):
    ts = np.arange(-12, tmax, dt)
    b = bone(site + ts[:, None] * ax)
    i0 = int(12 / dt)
    if b[i0]:
        j = i0
        while j > 0 and b[j - 1]:
            j -= 1
    else:
        idx = np.flatnonzero(b[i0:])
        if idx.size == 0:
            return None
        j = i0 + idx[0]
    k = j
    while k < len(b) - 1 and b[k + 1]:
        k += 1
    return ts[k] - ts[j]


def test_mix348_ground_truth_and_default_bound():
    c, vol, aff, P, bm, bone, nf = _build("mix348")
    p0, ax = np.array(c["p0"]), np.array(c["ax"])
    gt = _gt_lift(p0, ax, c["L"], c["r"], bone)
    gt_mask = _gt_lift(p0, ax, c["L"], c["r"], _nearest_fn(bm, aff))
    assert gt == pytest.approx(10.77, abs=0.05)
    assert gt_mask == pytest.approx(10.58, abs=0.05)
    ub = S.implant_sinus_first_floor_protrusion_upper_bound_mm(
        bm, vol, platform_lps=tuple(p0), axis_lps=ax, length_mm=c["L"], radius_mm=c["r"], bone_affine=aff)
    assert ub >= gt - 1e-6
    assert ub >= gt_mask - 1e-6


@pytest.mark.parametrize("name", ["cav294", "cav443"])
def test_cavity_rbh_never_above_ground_truth(name):
    c, vol, aff, P, bm, bone, nf = _build(name)
    sin = ((P @ nf) > c["c1"]) & ~bm
    site, ax = np.array(c["site"]), np.array(c["ax"])
    r = S.residual_bone_height(bm, sin, vol, site_lps=tuple(site), axis_lps=tuple(ax),
                               error_budget_mm=0.0, bone_affine=aff, sinus_affine=aff)
    gt = _gt_rbh(site, ax, bone)
    assert gt is not None
    assert r.rbh_lower_bound_mm is None or r.rbh_lower_bound_mm <= gt + 1e-6


def test_cx1_rbh_hole_is_not_skipped():
    vol, aff, _ = _vol((1, 1, 1), (12, 12, 18), np.array([-5.0, -5.0, -3.0]))
    bone = np.zeros((18, 12, 12), bool)
    bone[3:10] = True
    sin = np.zeros_like(bone)
    sin[10:] = True
    bone[4, 5, 5] = False
    sin[4, 5, 5] = True
    for site in [(0.49, 0.49, 0.0), (0.2, 0.1, 0.0)]:
        r = S.residual_bone_height(bone, sin, vol, site_lps=site, axis_lps=(0, 0, 1.0),
                                   error_budget_mm=0.0, bone_affine=aff, sinus_affine=aff)
        assert r.rbh_lower_bound_mm is None or r.rbh_lower_bound_mm <= 1.2


def test_cx2_step_edge_lift_not_underestimated():
    vol, aff, P = _vol((1, 1, 1), (32, 32, 32), np.array([-15.25, -15.0, -10.5]))
    bone = np.where(P[..., 0] < 0.25, P[..., 2] >= 0, P[..., 2] >= 1)
    ax = _unit([0.1, 0, math.sqrt(0.99)])

    def fn(pt):
        return np.where(pt[:, 0] < 0.25, pt[:, 2] >= 0, pt[:, 2] >= 1)

    gt = _gt_lift(np.zeros(3), ax, 9.0, 2.0, fn, nr=6, na=24)
    ub = S.implant_sinus_first_floor_protrusion_upper_bound_mm(
        bone, vol, platform_lps=(0, 0, 0), axis_lps=ax, length_mm=9, radius_mm=2, bone_affine=aff)
    assert gt > 8.0
    assert ub >= gt - 1e-6
