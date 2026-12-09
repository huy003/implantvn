"""K7: giá trị khoảng cách dùng để QUYẾT ĐỊNH phải là cận dưới bảo thủ so với đáp án giải tích.

Phantom giải tích (mặt phẳng, cầu, ống thẳng, ống cong) được rasterize bằng quy tắc tâm voxel
(``tâm trong cấu trúc`` -> voxel mask) trên lưới đẳng hướng / dị hướng, có/không xoay affine,
với implant lệch nửa voxel và nghiêng ngẫu nhiên. Đáp án = min khoảng cách Euclid giải tích từ
bề mặt implant (lấy mẫu mịn 0.03 mm, trừ cận lấy mẫu của chính lưới mịn) tới cấu trúc LIÊN TỤC.
Nguồn lý thuyết: docs/knowledge/K7.md.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from ivn.geom.batch import BatchClearanceEvaluator
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import (
    GeometryError,
    Implant,
    clearance_to_structure,
    conservative_clearance_bound_mm,
    implant_surface_points,
    implant_surface_sampling_bound_mm,
    mask_discretization_bound_mm,
)
from ivn.geom.grid import LabelMap

FINE_STEP = 0.03


def _rot(ax: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if ax == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    if ax == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# --- khoảng cách Euclid giải tích tới cấu trúc liên tục (dương = ngoài) ----------------------
def _f_plane(nrm, c):
    n = _unit(nrm)
    return lambda x: c - x @ n


def _f_sphere(ctr, r):
    ctr = np.asarray(ctr, float)
    return lambda x: np.linalg.norm(x - ctr, axis=1) - r


def _f_line(p0, d, r):
    p0, d = np.asarray(p0, float), _unit(d)

    def f(x):
        v = x - p0
        return np.linalg.norm(v - np.outer(v @ d, d), axis=1) - r

    return f


def _f_arc(R, r, c):
    c = np.asarray(c, float)

    def f(x):
        v = x - c
        ang = np.clip(np.arctan2(v[:, 1], v[:, 0]), 0.0, math.pi / 2)
        p = np.c_[R * np.cos(ang), R * np.sin(ang), np.zeros(len(x))]
        return np.linalg.norm(v - p, axis=1) - r

    return f


def _grid(sp, rot_m, ext=24.0, centre=(0.0, 0.0, 0.0)):
    sp = np.asarray(sp, float)
    n = np.ceil(ext / sp).astype(int)  # (ni, nj, nk)
    a = np.eye(4)
    a[:3, :3] = rot_m @ np.diag(sp)
    a[:3, 3] = np.asarray(centre, float) - a[:3, :3] @ ((n - 1) / 2.0)
    return a, n


def _rasterize(a, n, f) -> LabelMap:
    ni, nj, nk = (int(v) for v in n)
    k, j, i = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    ijk = np.stack([i.ravel(), j.ravel(), k.ravel()]).astype(float)
    xyz = (a[:3, :3] @ ijk).T + a[:3, 3]
    return LabelMap((f(xyz) <= 0).reshape(nk, nj, ni), a)


def _truth_lower_bound(imp: Implant, f) -> float:
    """Cận dưới chặt của khoảng cách thật: min mẫu mịn - cận lấy mẫu mịn (1-Lipschitz)."""
    pts = implant_surface_points(imp, step_mm=FINE_STEP)
    return float(f(pts).min()) - implant_surface_sampling_bound_mm(imp, FINE_STEP)


def _imp(entry, axis, length=9.0, dia=4.0) -> Implant:
    e = np.asarray(entry, float)
    return Implant(tuple(e), tuple(e + length * _unit(axis)), dia)


SPACINGS = {
    "iso0.2": (0.2, 0.2, 0.2),
    "iso0.3": (0.3, 0.3, 0.3),
    "iso0.5": (0.5, 0.5, 0.5),
    "aniso": (0.25, 0.25, 1.0),
}
ROTATIONS = {"axis": np.eye(3), "oblique": _rot("z", 23) @ _rot("x", 17)}


def _cases(sp):
    """(tên, f, centre lưới, danh sách implant). Mặt phẳng nằm đúng ngay sau một tâm voxel."""
    s = np.asarray(sp, float)
    rng = np.random.default_rng(1234)
    half = 0.5 * s  # lệch nửa voxel
    out = []

    def implants(base, ax0, plane_normal=None, plane_c=None):
        lst = []
        for k in range(4):
            off = half if k == 0 else rng.uniform(-1, 1, 3) * s
            ax = _rot("x", rng.uniform(-8, 8)) @ _rot("y", rng.uniform(-8, 8)) @ _unit(ax0)
            lst.append(_imp(np.asarray(base, float) + off, ax))
        return lst

    base = (0.0, 0.0, 4.0)
    out.append(("plane_x", _f_plane((1, 0, 0), 5.0 + 0.97 * s[0]), implants(base, (0, 0, -1))))
    for fr in (0.03, 0.52, 0.97):
        out.append((f"plane_z_cap{fr}", _f_plane((0, 0, -1), 7.5 + fr * s[2]), implants((0, 0, 3.0), (0, 0, -1))))
    out.append(("plane_oblique", _f_plane((1, 1, 0.5), 6.2), implants(base, (0, 0, -1))))
    out.append(("sphere", _f_sphere((6.5, 0.5, 0.0), 2.0), implants(base, (0, 0, -1))))
    out.append(("tube_line", _f_line((5.5, 0, 0), (0, 1, 0.3), 1.5), implants(base, (0, 0, -1))))
    out.append(("tube_arc", _f_arc(10.0, 1.8, (-6.5, -6.5, 0.0)), implants((2.0, 2.0, 4.0), (0, 0, -1))))
    return out


def _measure_all(lm: LabelMap, vol: Volume, imp: Implant, budget=0.0):
    ref = clearance_to_structure(imp, lm, vol, error_budget_mm=budget, structure_name="s")
    roi = ((0, 0, 0), (lm.shape[2], lm.shape[1], lm.shape[0]))
    ev = BatchClearanceEvaluator(lm, vol, roi, structure_name="s")
    bat = ev.measure(imp, error_budget_mm=budget)
    return ref, bat


@pytest.mark.parametrize("rot_name", list(ROTATIONS))
@pytest.mark.parametrize("sp_name", list(SPACINGS))
def test_decision_value_never_exceeds_analytic_distance(sp_name, rot_name):
    sp = SPACINGS[sp_name]
    a, n = _grid(sp, ROTATIONS[rot_name])
    vol_shape = (int(n[2]), int(n[1]), int(n[0]))
    n_checked = 0
    for name, f, imps in _cases(sp):
        lm = _rasterize(a, n, f)
        if not lm.data.any():
            continue
        vol = Volume(np.zeros(vol_shape, np.float32), a, tuple(float(x) for x in sp), "syn")
        for imp in imps:
            truth = _truth_lower_bound(imp, f)
            if truth < 0.3:
                continue
            try:
                ref, bat = _measure_all(lm, vol, imp, budget=0.4)
            except GeometryError:
                continue
            if ref["collision"]:
                continue
            tag = f"{name}/{sp_name}/{rot_name}"
            # cận dưới: giá trị quyết định (raw) và effective (raw - budget) <= khoảng cách thật
            assert ref["value_mm"] <= truth, tag
            assert ref["value_after_budget_mm"] <= truth - 0.4, tag
            # parity BatchClearanceEvaluator <-> clearance_to_structure (luật R1): bit-identical
            assert bat == ref, tag
            n_checked += 1
    assert n_checked >= 12


def test_sampling_bound_covers_every_surface_point():
    rng = np.random.default_rng(5)
    for step in (0.1, 0.25, 0.5):
        for dia, length in ((3.5, 8.0), (4.8, 13.0), (2.0, 6.5)):
            imp = _imp((0.3, -0.2, 1.0), rng.normal(size=3), length, dia)
            samples = implant_surface_points(imp, step_mm=step)
            bound = implant_surface_sampling_bound_mm(imp, step)
            dense = implant_surface_points(imp, step_mm=0.02)
            # mọi điểm mịn (cùng nằm trên bề mặt) cách mẫu thô gần nhất <= cận (+ cận lấy mẫu mịn)
            dist, _ = cKDTree(samples).query(dense)
            worst = float(dist.max())
            assert worst <= bound + 1e-9, (step, dia, length, worst, bound)


def test_bound_components_and_sampling_validation():
    sp = (0.25, 0.25, 1.0)
    imp = _imp((0, 0, 0), (0, 0, 1))
    assert mask_discretization_bound_mm(sp) == pytest.approx(math.sqrt(0.0625 * 2 + 1.0))
    total = conservative_clearance_bound_mm(imp, sp, 0.1)
    assert total == pytest.approx(
        mask_discretization_bound_mm(sp) + implant_surface_sampling_bound_mm(imp, 0.1)
    )
    with pytest.raises(GeometryError):
        implant_surface_sampling_bound_mm(imp, 0.0)
    with pytest.raises(GeometryError):
        implant_surface_sampling_bound_mm(imp, float("nan"))


def test_old_half_voxel_formula_was_not_conservative():
    """Bằng chứng hồi quy: mặt phẳng nằm ngay sau một tâm voxel (0.3 mm) -> công thức cũ
    ``EDT - 0.5*max(spacing)`` vượt đáp án; giá trị mới thì không."""
    sp = (0.3, 0.3, 0.3)
    a, n = _grid(sp, np.eye(3))
    f = _f_plane((1, 0, 0), 5.0 + 0.97 * 0.3)
    lm = _rasterize(a, n, f)
    vol = Volume(np.zeros((int(n[2]), int(n[1]), int(n[0])), np.float32), a, sp, "syn")
    imp = _imp((0.15, 0.0, 4.0), (0, 0, -1))
    truth = _truth_lower_bound(imp, f)
    new = clearance_to_structure(imp, lm, vol, error_budget_mm=0.0, structure_name="s")
    bound = conservative_clearance_bound_mm(imp, sp, 0.1)
    old_equiv = new["value_mm"] + bound - 0.5 * max(sp)  # EDT_min - half_voxel (không clamp)
    assert old_equiv > truth + 0.02      # cũ: báo an toàn giả
    assert new["value_mm"] <= truth      # mới: bảo thủ
