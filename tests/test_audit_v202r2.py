"""AUDIT-V202R2: kiểm chéo V2-02 75bb75d (RESEARCH ONLY, dữ liệu tổng hợp, CBCT_LPS mm).

``xfail(strict=True)`` = giới hạn còn lại ghi trong docs/audit/AUDIT_V202R2.md; gỡ marker khi đã sửa.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.crown_eval import CrownEvalError, measure_mesh_contacts
from tests.test_crown_eval import box


def _measure(a, b):
    return measure_mesh_contacts(a, {1: b}, compute_contact={1: True}, offset_mm=0)[1]


def _separation(a, b):
    """SAT độc lập cho hai khối lồi: > 0 là khe, < 0 là chồng; trả kèm trục từ a sang b."""
    def directions(v, f):
        normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        edges = (v[np.roll(f, -1, 1)] - v[f]).reshape(-1, 3)
        return (normals / np.linalg.norm(normals, axis=1)[:, None],
                edges / np.linalg.norm(edges, axis=1)[:, None])

    (na, ea), (nb, eb) = directions(*a), directions(*b)
    axes = np.vstack((na, nb, np.cross(ea[:, None], eb[None]).reshape(-1, 3)))
    length = np.linalg.norm(axes, axis=1)
    axes = axes[length > 1e-7] / length[length > 1e-7, None]
    axes = np.vstack((axes, -axes))
    gaps = (axes @ b[0].T).min(axis=1) - (axes @ a[0].T).max(axis=1)
    return gaps.max(), axes[gaps.argmax()]


def _random_touching_boxes(seed):
    rng = np.random.default_rng(seed)

    def turned():
        half = rng.uniform(.4, 2.5, 3)
        v, f = box(tuple(-half), tuple(half))
        return v @ Rotation.random(random_state=rng).as_matrix().T, f

    a, (v, f) = turned(), turned()
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    low, high = 0.0, 30.0
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (low, middle) if _separation(a, (v + middle * direction, f))[0] > 0 else (middle, high)
    v = v + high * direction
    gap, axis = _separation(a, (v, f))
    return a, (v - gap * axis, f), axis


@pytest.mark.parametrize("seed", range(12))
def test_random_boxes_match_separating_axis_truth(seed):
    a, (v, f), axis = _random_touching_boxes(seed)
    for gap in (0.0, 1e-4):
        measured = _measure(a, (v + gap * axis, f))
        assert measured.signed_clearance_mm == pytest.approx(gap, abs=1e-8)
        assert measured.max_penetration_mm == 0
    assert _measure(a, (v - 1e-2 * axis, f)).max_penetration_mm > 0
    with pytest.raises(CrownEvalError):
        _measure(a, (v - 1e-9 * axis, f))


def _grooved_block():
    """Lăng trụ chữ U: đáy rãnh z=1, hai gờ cao z=3 (khối lõm, không mặt phẳng nào tách toàn lưới)."""
    profile = np.array([[-3, 0], [3, 0], [3, 3], [1, 3], [1, 1], [-1, 1], [-1, 3], [-3, 3]], float)
    cap = np.array([[0, 1, 4], [0, 4, 5], [1, 2, 3], [1, 3, 4], [0, 5, 6], [0, 6, 7]])
    n = len(profile)
    v = np.vstack([np.c_[profile[:, 0], np.full(n, y), profile[:, 1]] for y in (-1.0, 1.0)])
    sides = [t for i in range(n) for j in [(i + 1) % n] for t in ([i, i + n, j + n], [i, j + n, j])]
    f = np.vstack((cap, cap[:, ::-1] + n, sides))
    if np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) < 0:
        f = f[:, ::-1]
    return v, f


def test_box_above_groove_floor_measures_gap():
    measured = _measure(_grooved_block(), box((-.5, -.5, 1.1), (.5, .5, 2)))
    assert measured.signed_clearance_mm == pytest.approx(0.1, abs=1e-9)


@pytest.mark.xfail(strict=True, raises=CrownEvalError,
                   reason="P2: tiếp xúc đúng 0 mm trong chỗ lõm bị từ chối (01db266 trả depth 0)")
def test_box_resting_on_groove_floor_measures_zero():
    assert _measure(_grooved_block(), box((-.5, -.5, 1), (.5, .5, 2))).max_penetration_mm == 0
