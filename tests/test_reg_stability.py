"""K13 tests - ivn/reg_stability.py. 100% SYNTHETIC. Mọi ngưỡng là biên test, KHÔNG phải ngưỡng lâm sàng."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.reg_stability import (
    StabilityConfig,
    StabilityError,
    check_registration_stability,
)


def _grid_mesh(fn, nu=48, nv=36):
    """Mặt tham số kín kiểu cầu: fn(theta, phi) -> điểm 3D, hướng ra ngoài."""
    th = np.linspace(0.0, np.pi, nv + 1)[1:-1]
    ph = np.linspace(0.0, 2 * np.pi, nu, endpoint=False)
    verts = [fn(0.0, 0.0)]
    for t in th:
        for p in ph:
            verts.append(fn(t, p))
    verts.append(fn(np.pi, 0.0))
    verts = np.array(verts, dtype=np.float64)
    faces = []
    last = len(verts) - 1
    for j in range(nu):
        faces.append([0, 1 + (j + 1) % nu, 1 + j])
    for i in range(nv - 2):
        for j in range(nu):
            a = 1 + i * nu + j
            b = 1 + i * nu + (j + 1) % nu
            c = 1 + (i + 1) * nu + j
            d = 1 + (i + 1) * nu + (j + 1) % nu
            faces.append([a, b, c])
            faces.append([b, d, c])
    base = 1 + (nv - 2) * nu
    for j in range(nu):
        faces.append([last, base + j, base + (j + 1) % nu])
    return verts, np.array(faces, dtype=np.int64)


def _asym_blob(scale=1.0):
    def fn(t, p):
        r = 1.0 + 0.25 * np.sin(2 * t) * np.cos(p) + 0.18 * np.cos(3 * p) * np.sin(t) ** 2 \
            + 0.2 * np.cos(t) + 0.12 * np.sin(p + 1.0) * np.sin(t)
        return scale * r * np.array([10.0 * np.sin(t) * np.cos(p), 7.0 * np.sin(t) * np.sin(p), 5.0 * np.cos(t)])
    return _grid_mesh(fn)


def _lathe():
    def fn(t, p):
        z = -12.0 * np.cos(t)
        r = 6.0 * np.sin(t) * (1.0 + 0.3 * np.sin(2.5 * t))
        return np.array([r * np.cos(p), r * np.sin(p), z])
    return _grid_mesh(fn)


def _pose(rot_deg=(5.0, -4.0, 9.0), trans=(3.0, -2.0, 1.5)):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("xyz", rot_deg, degrees=True).as_matrix()
    t[:3, 3] = trans
    return t


def _xf(v, t):
    return v @ t[:3, :3].T + t[:3, 3]


def _cfg(**kw):
    base = dict(
        n_starts=10, seed=7,
        max_perturb_translation_mm=1.0, max_perturb_rotation_deg=4.0,
        max_dispersion_translation_mm=0.1, max_dispersion_rotation_deg=0.3,
        competing_min_separation_mm=1.0, competing_fitness_margin=0.1, competing_rms_margin_mm=0.2,
        max_dispersion_poi_mm=0.15,
    )
    base.update(kw)
    return StabilityConfig(**base)


POI = np.array([[0.0, 0.0, -4.0], [3.0, 2.0, 0.0]])


def test_asymmetric_surface_stable():
    v, f = _asym_blob()
    t = _pose()
    rep = check_registration_stability(v, f, _xf(v, t), f, t, config=_cfg(), points_of_interest_ios=POI)
    assert rep.stable, rep.reasons
    assert rep.n_failed == 0
    assert rep.max_translation_dev_mm < 0.1 and rep.max_rotation_dev_deg < 0.3
    assert rep.max_poi_dev_mm < 0.15
    assert rep.baseline_fitness > 0.99 and rep.baseline_rms_mm < 1e-6


def test_surface_of_revolution_is_ambiguous():
    v, f = _lathe()
    t = _pose()
    poi = np.array([[5.0, 0.0, 0.0]])  # lệch trục
    rep = check_registration_stability(
        v, f, _xf(v, t), f, t,
        config=_cfg(max_perturb_translation_mm=0.0, max_perturb_rotation_deg=20.0),
        points_of_interest_ios=poi,
    )
    assert not rep.stable
    assert "rotation_dispersion" in rep.reasons or "competing_pose" in rep.reasons
    assert "poi_dispersion" in rep.reasons or "competing_pose" in rep.reasons


def test_two_repeated_patches_competing_pose():
    v, f = _asym_blob(scale=0.3)  # kích thước ~3 mm
    shift = np.array([9.0, 0.0, 0.0])
    tgt_v = np.vstack([v, v + shift])
    tgt_f = np.vstack([f, f + len(v)])
    rep = check_registration_stability(
        v, f, tgt_v, tgt_f, np.eye(4),
        config=_cfg(n_starts=24, max_perturb_translation_mm=6.0, max_perturb_rotation_deg=0.0,
                    max_dispersion_translation_mm=100.0, max_dispersion_rotation_deg=100.0,
                    max_dispersion_poi_mm=100.0),
        points_of_interest_ios=POI,
    )
    assert not rep.stable
    assert "competing_pose" in rep.reasons
    best = rep.runs[rep.best_competing_index]
    assert abs(best.translation_dev_mm - 9.0) < 0.5


def test_deterministic_same_seed():
    v, f = _asym_blob()
    t = _pose()
    a = check_registration_stability(v, f, _xf(v, t), f, t, config=_cfg(max_points=500), points_of_interest_ios=POI)
    b = check_registration_stability(v, f, _xf(v, t), f, t, config=_cfg(max_points=500), points_of_interest_ios=POI)
    assert a.n_points_ios == 500
    assert [r.transform_ios_to_cbct.tolist() for r in a.runs] == [r.transform_ios_to_cbct.tolist() for r in b.runs]
    assert a.max_poi_dev_mm == b.max_poi_dev_mm
    c = check_registration_stability(v, f, _xf(v, t), f, t, config=_cfg(max_points=500, seed=8), points_of_interest_ios=POI)
    assert [r.perturb_translation_mm for r in a.runs] != [r.perturb_translation_mm for r in c.runs]


@pytest.mark.parametrize("field", [
    "n_starts", "seed", "max_perturb_translation_mm", "max_perturb_rotation_deg",
    "max_dispersion_translation_mm", "max_dispersion_rotation_deg",
    "competing_min_separation_mm", "competing_fitness_margin", "competing_rms_margin_mm",
])
def test_missing_threshold_raises(field):
    v, f = _asym_blob()
    t = _pose()
    with pytest.raises(StabilityError):
        check_registration_stability(v, f, _xf(v, t), f, t, config=_cfg(**{field: None}), points_of_interest_ios=POI)


def test_poi_threshold_pairing_and_bad_values():
    v, f = _asym_blob()
    t = _pose()
    with pytest.raises(StabilityError):
        check_registration_stability(v, f, _xf(v, t), f, t, config=_cfg(max_dispersion_poi_mm=None), points_of_interest_ios=POI)
    with pytest.raises(StabilityError):
        check_registration_stability(v, f, _xf(v, t), f, t, config=_cfg())
    with pytest.raises(StabilityError):
        check_registration_stability(v, f, _xf(v, t), f, t, config=_cfg(max_dispersion_translation_mm=float("nan")), points_of_interest_ios=POI)
    with pytest.raises(StabilityError):
        check_registration_stability(v, f, _xf(v, t), f, t, config=_cfg(n_starts=True), points_of_interest_ios=POI)
    bad = t.copy(); bad[:3, :3] *= 1.1
    with pytest.raises(StabilityError):
        check_registration_stability(v, f, _xf(v, t), f, bad, config=_cfg(), points_of_interest_ios=POI)


def test_not_computable_is_not_zero():
    v, f = _asym_blob()
    t = _pose()
    far = t.copy(); far[:3, 3] += 500.0  # T* sai hoàn toàn
    rep = check_registration_stability(v, f, _xf(v, t), f, far, config=_cfg(), points_of_interest_ios=POI)
    assert not rep.stable and rep.reasons == ("baseline_not_computable",)
    assert rep.baseline_rms_mm is None and rep.max_translation_dev_mm is None
