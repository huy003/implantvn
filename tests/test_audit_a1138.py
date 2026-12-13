"""AUDIT-38: thanh tra độc lập A11-38 (RESEARCH ONLY, dữ liệu tổng hợp, CBCT_LPS mm).

``xfail(strict=True)`` = phát hiện P* trong docs/audit/AUDIT_A11_38.md; gỡ marker khi đã sửa.
"""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from ivn.crown import CollisionSettings, CrownError, resolve_collisions_bsr
from ivn.margin_line import MarginLineError
from ivn.prosthetic import DEFAULT_PRESET, _load_params
from tests.margin_line_meshes import resample, revolve, stump_with_shoulder
from tests.test_crown_eval import box, config
from tests.test_margin_line import bsr_params, dist_to_margin, trace

PARAMS = {"bsr": bsr_params(), "preset": _load_params(DEFAULT_PRESET, 0.1)[0]}


def _rot(points, degrees):
    a = np.radians(degrees)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return np.asarray(points, float) @ r.T


def _feather_shell(slope, intaglio_r):
    """Mão rỗng: thành ngoài r=5, intaglio r=intaglio_r, vát 62° so mặt ngang gặp nhau ở viền z=slope*x."""
    profile = [(intaglio_r, z) for z in np.linspace(6, 1.5, 19)]
    profile += [(intaglio_r + (4.2 - intaglio_r) * t, 1.5) for t in (0.5, 1)]
    profile += [(4.2 + 0.8 * t, 1.5 * (1 - t)) for t in np.linspace(0, 1, 9)[1:]]
    profile += [(5.0, z) for z in np.linspace(0, 8, 41)[1:]]
    v, f = revolve(np.array([(0, 6)] + profile + [(0, 8)], float), 96)
    rim = (np.abs(np.hypot(v[:, 0], v[:, 1]) - 5) < 1e-9) & (np.abs(v[:, 2]) < 1e-9)
    v = v.copy()
    v[:, 2] += np.clip(1 - v[:, 2] / 8, 0, 1) * slope * v[:, 0]
    return v, f, rim


def _resolve_shell(slope, intaglio_r, sample_r, neighbour_x):
    v, f, rim = _feather_shell(slope, intaglio_r)
    inner = [[sample_r, 0, 4], [0, sample_r, 4], [-sample_r, 0, 4], [0, -sample_r, 4.1], [0, 0, 7]]
    low = 5 * slope + 0.3
    neighbour = box((neighbour_x, -2, low), (9, 2, low + 1.5))
    settings = CollisionSettings([0, 0, 1], inner, config(min_wall_mm=0.3), mesiodistal_lps=[1, 0, 0])
    result = resolve_collisions_bsr((v, f), [neighbour], settings=settings)
    return result, np.linalg.norm(result.vertices_lps - v, axis=1)[rim].max()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="P1: viền thật dịch 0,035–0,42 mm nhưng max_margin_displacement_mm=0")
@pytest.mark.parametrize("slope,intaglio_r,sample_r,neighbour_x", [
    (0.1, 3.5, 4.3, 4.97), (0.2, 3.5, 4.3, 4.97), (0.4, 3.5, 4.3, 4.97),
    (0.1, 2.5, 3.3, 4.6), (0.4, 2.5, 3.3, 4.6),
])
def test_sloping_feather_margin_without_profile_never_moves_silently(slope, intaglio_r, sample_r, neighbour_x):
    try:
        result, moved = _resolve_shell(slope, intaglio_r, sample_r, neighbour_x)
    except CrownError:
        return
    assert moved <= 1e-9, f"viền dịch {moved:.3f}, báo {result.max_margin_displacement_mm:.3f}"


def _flat_solid(spike=0.0, tilt=0.0):
    profile = [(0, 0)] + [(r, 0) for r in np.linspace(0.2, 5, 25)]
    profile += [(5, z) for z in np.linspace(0, 8, 41)[1:]] + [(0, 8)]
    v, f = revolve(np.array(profile, float), 96)
    rim = (np.abs(np.hypot(v[:, 0], v[:, 1]) - 5) < 1e-9) & (np.abs(v[:, 2]) < 1e-9)
    v = v.copy()
    v[:, 2] += np.clip(1 - v[:, 2] / 8, 0, 1) * tilt * v[:, 0]
    v[np.argmin(np.linalg.norm(v, axis=1)), 2] -= spike
    return v, f, rim


def _resolve_solid(min_wall, spike=0.0, tilt=0.0):
    v, f, rim = _flat_solid(spike, tilt)
    inner = [[3, 0, 4], [0, 3, 4], [-3, 0, 4], [0, -3, 4.1], [0, 0, 6]]
    low = 5 * tilt + 0.8
    settings = CollisionSettings([0, 0, 1], inner, config(min_wall_mm=min_wall), mesiodistal_lps=[1, 0, 0])
    result = resolve_collisions_bsr((v, f), [box((4.97, -2, low), (9, 2, low + 1.5))], settings=settings)
    return result, np.linalg.norm(result.vertices_lps - v, axis=1)[rim].max()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="P1: một gai đáy hạ mốc min(z), cả viền phẳng được dời mà báo 0")
def test_single_basal_spike_does_not_release_the_margin():
    try:
        _, moved = _resolve_solid(0.7, spike=1.2)
    except CrownError:
        return
    assert moved <= 1e-9


@pytest.mark.parametrize("min_wall", [0.05, 0.3, 0.7, 1.5, 2.5])
@pytest.mark.parametrize("tilt", [0.0, 0.1, 0.3, 0.6])
def test_tilted_flat_base_without_profile_stays_fixed_or_fails_closed(tilt, min_wall):
    try:
        result, moved = _resolve_solid(min_wall, tilt=tilt)
    except CrownError:
        return
    assert moved == 0 and result.max_margin_displacement_mm == 0


def _noisy_click(h, noise, seed, params):
    v, f = stump_with_shoulder(h, 144, noise=noise, seed=seed, aligned=True)
    angle = seed * 37 % 360
    v = _rot(v, 7.3)  # xoay lẻ so với lưới θ
    click = _rot([[5 * np.cos(np.radians(angle)), 5 * np.sin(np.radians(angle)), 3]], 7.3)
    return trace(v, f, click, PARAMS[params])


@pytest.mark.parametrize("seed", range(100, 112))
@pytest.mark.parametrize("noise,h", [(0.03, 0.2), (0.04, 0.35), (0.04, 0.15)])
def test_heavy_noise_with_odd_rotation_never_returns_wrong_loop_on_preset(noise, h, seed):
    try:
        result = _noisy_click(h, noise, seed, "preset")
    except MarginLineError:
        return
    assert dist_to_margin(result.points).max() < 0.3


@pytest.mark.parametrize("depth", [2.0, 2.5, 3.0, 3.5])
@pytest.mark.parametrize("noise", [0.0, 0.01, 0.03])
@pytest.mark.parametrize("off", [0.0, 0.4])
def test_noisy_deep_fossa_click_never_returns_wrong_loop_on_preset(depth, noise, off):
    corners = np.array([[0, 0], [5, 0], [5, 3], [4, 3], [4, 7], [2, 7], [0, 7 - depth]], float)
    profile = np.vstack([resample(corners[i:i + 2], 0.2)[:-1 if i < len(corners) - 2 else None]
                         for i in range(len(corners) - 1)])
    v, f = revolve(profile, 144, noise, 0)
    try:
        result = trace(v, f, [[off, 0, 7 - depth + off * depth / 2]], PARAMS["preset"])
    except MarginLineError:
        return
    assert dist_to_margin(result.points).max() < 0.5


@pytest.mark.parametrize("params", PARAMS)
@pytest.mark.parametrize("wall,r_up", [(0.3, 4.7), (0.5, 4.0), (0.6, 4.0)])
def test_low_shoulder_walls_accept_the_rim_click(wall, r_up, params):
    v, f = stump_with_shoulder(0.2, 144, z_top=3 + wall, r_up=r_up, aligned=True)
    assert dist_to_margin(trace(v, f, [[5, 0, 3]], PARAMS[params]).points).max() < 0.1


def _warped_shoulder(kind, amount):
    def warp(points):
        p = np.array(points, float)
        theta = np.arctan2(p[:, 1], p[:, 0])
        reach = np.clip(np.hypot(p[:, 0], p[:, 1]) / 4, 0, 1)
        if kind == "squircle":
            p[:, :2] *= ((np.abs(np.cos(theta)) ** amount + np.abs(np.sin(theta)) ** amount) ** (-1 / amount))[:, None]
        else:  # bậc hộp bên
            p[:, 2] += amount * 0.5 * (1 + np.tanh((np.cos(theta) - 0.8) / 0.02)) * reach
        return p

    v, f = stump_with_shoulder(0.2, 144, aligned=True)
    t = np.linspace(0, 2 * np.pi, 4000)
    ring = warp(np.stack([5 * np.cos(t), 5 * np.sin(t), np.full(t.size, 3.0)], 1))
    return warp(v), f, ring


@pytest.mark.xfail(strict=True, raises=MarginLineError,
                   reason="P2: viền góc vuông/bậc hợp lệ bị từ chối 'deviates from the local ridge' (A11-36 đúng)")
@pytest.mark.parametrize("kind,amount", [("squircle", 10), ("step", 0.6)])
def test_cornered_or_stepped_margin_click_is_accepted(kind, amount):
    v, f, ring = _warped_shoulder(kind, amount)
    click = ring[np.argmin(np.abs(np.arctan2(ring[:, 1], ring[:, 0])))]
    result = trace(v, f, [click], PARAMS["preset"])
    assert cKDTree(ring).query(result.points)[0].max() < 0.3


@pytest.mark.parametrize("degrees", [0.0, 17.3])
def test_single_touching_face_still_collides_after_rotation(degrees):
    """M3: chạm khít một mặt (xuyên/hở 0,005) không hồi quy."""
    from ivn.crown import _overlaps
    from ivn.crown_eval import _mesh_query

    v, f = box((-1, -1, -1), (1, 1, 1))
    axes = tuple(_rot(np.eye(3), degrees))
    for shift, expected in ((1.995, True), (2.005, False)):
        other = v + [shift, 0, 0]
        a = _mesh_query((_rot(v, degrees), f), "a")
        b = _mesh_query((_rot(other, degrees), f), "b")
        assert _overlaps(a, b, axes[:2]) is expected
