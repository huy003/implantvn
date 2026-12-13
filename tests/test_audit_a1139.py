"""AUDIT-39: thanh tra độc lập A11-39 (RESEARCH ONLY, dữ liệu tổng hợp, CBCT_LPS mm).

``xfail(strict=True)`` = phát hiện P3 trong docs/audit/AUDIT_A11_39.md; gỡ marker khi đã sửa.
"""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from ivn.crown import CollisionSettings, CrownError, resolve_collisions_bsr
from ivn.margin_line import MarginLineError
from tests.margin_line_meshes import revolve
from tests.test_audit_a1138 import PARAMS, _flat_solid, _warped_shoulder
from tests.test_crown_eval import box, config
from tests.test_margin_line import trace

_INNER = [[3, 0, 4], [0, 3, 4], [-3, 0, 4], [0, -3, 4.1], [0, 0, 6]]


def _resolve(v, f, low, neighbour_x, gap=0.35):
    settings = CollisionSettings([0, 0, 1], _INNER, config(min_wall_mm=0.7, max_margin_gap_mm=gap),
                                 mesiodistal_lps=[1, 0, 0])
    return resolve_collisions_bsr((v, f), [box((neighbour_x, -2, low), (9, 2, low + 1.5))], settings=settings)


def _chamfered_solid():
    """Đáy phẳng r=4,2, mép vát 62° lên viền r=5 ở z=1,5: viền cao hơn mọi mặt đáy."""
    profile = [(0, 0)] + [(r, 0) for r in np.linspace(0.2, 4.2, 20)]
    profile += [(4.2 + 0.8 * t, 1.5 * t) for t in np.linspace(0, 1, 9)[1:]]
    profile += [(5, z) for z in np.linspace(1.5, 8, 33)[1:]] + [(0, 8)]
    v, f = revolve(np.array(profile, float), 96)
    rim = (np.abs(v[:, 2] - 1.5) < 1e-9) & (np.abs(np.hypot(v[:, 0], v[:, 1]) - 5) < 1e-9)
    return v, f, rim


def test_motion_of_a_chamfer_above_the_base_is_reported():
    """P1: A11-38 dời viền này 0,035 mm mà báo 0."""
    v, f, rim = _chamfered_solid()
    result = _resolve(v, f, 1.2, 4.97)
    moved = np.linalg.norm(result.vertices_lps - v, axis=1)[rim].max()
    assert moved > 0.01
    assert result.max_margin_displacement_mm >= moved - 1e-12


def test_motion_of_a_chamfer_above_the_base_obeys_the_seal_limit():
    v, f, _ = _chamfered_solid()
    with pytest.raises(CrownError, match="seal limit"):
        _resolve(v, f, 1.2, 4.97, gap=0.02)


@pytest.mark.parametrize("kind,amount", [("step", 0.6), ("step", 1.5), ("squircle", 20)])
def test_cornered_margin_clicks_all_round_never_return_a_wrong_loop(kind, amount):
    """A11-36 trả vòng lệch ≥0,3 mm khi click phía đối diện bậc; A11-39 phải từ chối hoặc đúng."""
    v, f, ring = _warped_shoulder(kind, amount)
    theta = np.arctan2(ring[:, 1], ring[:, 0])
    accepted = 0
    for degrees in range(0, 360, 30):
        click = ring[np.argmin(np.abs(np.angle(np.exp(1j * (theta - np.radians(degrees))))))]
        try:
            result = trace(v, f, [click], PARAMS["preset"])
        except MarginLineError:
            continue
        accepted += 1
        assert cKDTree(ring).query(result.points)[0].max() < 0.3
    assert accepted >= 8


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="P3 (có từ A11-38): bậc 0,205 mm tại đỉnh đáy cao nhất, không có dải chuyển tiếp")
def test_tilted_base_correction_leaves_no_ledge():
    v, f, _ = _flat_solid(tilt=0.3)
    result = _resolve(v, f, 5 * 0.3 + 0.8, 4.8)
    moved = np.linalg.norm(result.vertices_lps - v, axis=1)
    edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    assert np.abs(moved[edges[:, 0]] - moved[edges[:, 1]]).max() < 0.1
