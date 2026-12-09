"""K17 - test ivn/mesh_offset.py với đáp án giải tích (cầu, hộp bo góc). Synthetic, seed cố định."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn.mesh_offset import MeshOffsetError, offset_mesh, unsigned_distance_to_mesh


def icosphere(r, sub):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
                  (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    V /= np.linalg.norm(V, axis=1)[:, None]
    F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                  (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
                  (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for _ in range(sub):
        n = len(V)
        ed = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        u, inv = np.unique(ed, axis=0, return_inverse=True)
        m = V[u[:, 0]] + V[u[:, 1]]
        m /= np.linalg.norm(m, axis=1)[:, None]
        V = np.vstack([V, m])
        nf = len(F)
        ab, bc, ca = inv[:nf] + n, inv[nf:2 * nf] + n, inv[2 * nf:] + n
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        F = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1), np.stack([c, ca, bc], 1),
                            np.stack([ab, bc, ca], 1)])
    return V * r, F


def box(h):
    hx, hy, hz = h
    V = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], float)
    # đỉnh index = 4*ix + 2*iy + iz ; mặt hướng ra ngoài
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    F = []
    for a, b, c, d in q:
        F += [(a, b, c), (a, c, d)]
    F = np.array(F)
    # chuẩn hóa hướng bằng tâm
    cen = V.mean(axis=0)
    for i, (a, b, c) in enumerate(F):
        n = np.cross(V[b] - V[a], V[c] - V[a])
        if n @ (V[a] - cen) < 0:
            F[i] = (a, c, b)
    return V, F


def sdf_box(p, h):
    q = np.abs(p) - np.asarray(h)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)


def _volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)


@pytest.mark.parametrize("d,s", [(1.5, 0.3), (1.5, 0.15), (3.0, 0.25)])
def test_sphere_outward_offset(d, s):
    r = 6.0
    V, F = icosphere(r, 3)
    res = offset_mesh(V, F, offset_mm=d, spacing_mm=s)
    rad = np.linalg.norm(res.vertices, axis=1)
    assert np.max(np.abs(rad - (r + d))) <= s  # Hausdorff đỉnh -> cầu lý tưởng
    assert res.max_vertex_phi_error_mm <= res.vertex_phi_error_bound_mm + 1e-6
    assert res.vertex_phi_error_bound_mm == pytest.approx(math.sqrt(3.0) / 2.0 * s)
    assert res.is_closed and res.euler_characteristic == 2
    # thể tích ~ 4/3 pi (r+d)^3 (mesh nội tiếp icosphere nên nhỏ hơn chút)
    ideal = 4.0 / 3.0 * math.pi * (r + d) ** 3
    assert abs(res.signed_volume_mm3 - ideal) / ideal < 0.03
    # pháp tuyến hướng ra ngoài
    a, b, c = (res.vertices[res.faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    cen = (a + b + c) / 3
    keep = np.linalg.norm(n, axis=1) > 1e-12
    assert np.all(np.einsum("ij,ij->i", n[keep], cen[keep]) > 0)


def test_sphere_hausdorff_both_directions():
    r, d, s = 6.0, 2.0, 0.25
    V, F = icosphere(r, 3)
    res = offset_mesh(V, F, offset_mm=d, spacing_mm=s)
    rng = np.random.default_rng(17)
    P = rng.normal(size=(3000, 3))
    P = P / np.linalg.norm(P, axis=1)[:, None] * (r + d)  # điểm trên mặt lý tưởng
    dist = unsigned_distance_to_mesh(res.vertices, res.faces, P)
    assert dist.max() <= s


def test_sphere_inward_offset():
    r, d, s = 8.0, -2.0, 0.25
    V, F = icosphere(r, 3)
    res = offset_mesh(V, F, offset_mm=d, spacing_mm=s, allow_negative=True)
    rad = np.linalg.norm(res.vertices, axis=1)
    assert np.max(np.abs(rad - (r + d))) <= s
    assert res.signed_volume_mm3 > 0 and res.euler_characteristic == 2


def test_box_offset_gives_rounded_box():
    h = (5.0, 3.0, 2.0)
    d, s = 1.5, 0.2
    V, F = box(h)
    res = offset_mesh(V, F, offset_mm=d, spacing_mm=s)
    err = np.abs(sdf_box(res.vertices, h) - d)
    assert err.max() <= s
    assert res.is_closed and res.euler_characteristic == 2
    # thể tích hộp bo góc (Steiner): V + A d + L d^2 + 4/3 pi d^3
    a, b, c = (2 * x for x in h)
    ideal = a * b * c + 2 * (a * b + b * c + a * c) * d + math.pi * (a + b + c) * d ** 2 + 4.0 / 3.0 * math.pi * d ** 3
    assert abs(res.signed_volume_mm3 - ideal) / ideal < 0.03
    # khoảng cách từ mặt hộp gốc tới mặt offset: mọi đỉnh cách hộp ~ d
    assert np.max(np.abs(unsigned_distance_to_mesh(V, F, res.vertices) - d)) <= s


def test_box_inward_offset():
    h = (5.0, 4.0, 3.0)
    d, s = -1.0, 0.2
    V, F = box(h)
    res = offset_mesh(V, F, offset_mm=d, spacing_mm=s, allow_negative=True)
    assert np.max(np.abs(sdf_box(res.vertices, h) - d)) <= s
    ideal = 8 * 4.0 * 3.0 * 2.0
    assert abs(res.signed_volume_mm3 - ideal) / ideal < 0.03


def test_deterministic():
    V, F = icosphere(5.0, 2)
    a = offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.3, verify=False)
    b = offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.3, verify=False)
    assert a.vertices.tobytes() == b.vertices.tobytes() and a.faces.tobytes() == b.faces.tobytes()


def test_unsigned_distance_matches_bruteforce():
    V, F = icosphere(4.0, 2)
    rng = np.random.default_rng(17)
    P = rng.uniform(-7, 7, (300, 3))
    got = unsigned_distance_to_mesh(V, F, P)
    from ivn.mesh_offset import _point_tri_dist2

    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    want = np.array([np.sqrt(_point_tri_dist2(np.tile(p, (len(F), 1)), a, b, c).min()) for p in P])
    assert np.max(np.abs(got - want)) < 1e-12
    # đáp án giải tích độc lập: điểm trên trục z xa mesh -> khoảng cách tới đỉnh cực (icosphere có đỉnh gần trục)
    far = np.array([[0.0, 0.0, 10.0]])
    assert unsigned_distance_to_mesh(V, F, far)[0] == pytest.approx(10.0 - 4.0, abs=0.4)


def test_fail_closed():
    V, F = icosphere(5.0, 2)
    with pytest.raises(TypeError):
        offset_mesh(V, F)  # thiếu tham số bắt buộc
    with pytest.raises(MeshOffsetError):
        offset_mesh(V, F, offset_mm=-1.0, spacing_mm=0.3)  # âm khi chưa cho phép
    with pytest.raises(MeshOffsetError):
        offset_mesh(V, F, offset_mm=0.0, spacing_mm=0.3, allow_negative=True)
    for bad in (float("nan"), float("inf"), True, "1", 0.0, -0.3):
        with pytest.raises(MeshOffsetError):
            offset_mesh(V, F, offset_mm=1.0, spacing_mm=bad)
    with pytest.raises(MeshOffsetError):
        offset_mesh(V, F, offset_mm=float("nan"), spacing_mm=0.3)
    Vn = V.copy()
    Vn[3, 1] = np.nan
    with pytest.raises(MeshOffsetError):
        offset_mesh(Vn, F, offset_mm=1.0, spacing_mm=0.3)
    with pytest.raises(MeshOffsetError):  # mesh hở
        offset_mesh(V, F[1:], offset_mm=1.0, spacing_mm=0.3)
    with pytest.raises(MeshOffsetError):  # pháp tuyến hướng vào trong
        offset_mesh(V, F[:, ::-1], offset_mm=1.0, spacing_mm=0.3)
    with pytest.raises(MeshOffsetError):  # lưới vượt bộ nhớ
        offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.3, max_voxels=1000)
    with pytest.raises(MeshOffsetError):  # offset âm vượt bề dày -> rỗng
        offset_mesh(V, F, offset_mm=-9.0, spacing_mm=0.3, allow_negative=True)
    with pytest.raises(MeshOffsetError):
        offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.3, max_pair_evals=10)


def test_fail_closed_extra_limits():
    V, F = icosphere(5.0, 2)
    for bad in (float("nan"), float("inf"), True, "5", 0, -3, 2.5):
        with pytest.raises(MeshOffsetError):
            offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.5, max_voxels=bad)
        with pytest.raises(MeshOffsetError):
            offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.5, max_pair_evals=bad)


def test_overlapping_and_nested_same_orientation_rejected():
    V, F = icosphere(5.0, 2)
    V2, F2 = icosphere(5.0, 2)
    V2 = V2 + np.array([4.0, 0, 0])
    with pytest.raises(MeshOffsetError):
        offset_mesh(np.vstack([V, V2]), np.vstack([F, F2 + len(V)]), offset_mm=1.0, spacing_mm=0.5)
    V3, F3 = icosphere(2.0, 2)
    with pytest.raises(MeshOffsetError):
        offset_mesh(np.vstack([V, V3]), np.vstack([F, F3 + len(V)]), offset_mm=1.0, spacing_mm=0.5)
    # hốc (vỏ trong ngược hướng) hợp lệ: offset nở ra thu nhỏ hốc
    r = offset_mesh(np.vstack([V, V3]), np.vstack([F, F3[:, ::-1] + len(V)]), offset_mm=0.5, spacing_mm=0.4)
    assert r.is_closed and r.euler_characteristic == 4


def test_ray_through_vertices_is_correct():
    # bát diện đều: tia dọc trục đi qua đúng đỉnh khi lưới trùng đỉnh; phải đúng hoặc raise, không sai âm thầm
    r0 = 5.0
    V = np.array([[r0, 0, 0], [-r0, 0, 0], [0, r0, 0], [0, -r0, 0], [0, 0, r0], [0, 0, -r0]], float)
    F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    for s in (0.5, 0.25, 0.4, 0.5):
        res = offset_mesh(V, F, offset_mm=1.0, spacing_mm=s)
        assert res.max_vertex_phi_error_mm <= res.vertex_phi_error_bound_mm + 1e-6
        assert res.euler_characteristic == 2


def test_box_has_no_degenerate_faces_after_weld():
    V, F = box((5.0, 3.0, 2.0))
    res = offset_mesh(V, F, offset_mm=1.5, spacing_mm=0.5)
    assert res.n_degenerate_faces == 0 and res.is_closed and res.euler_characteristic == 2
    assert np.max(np.abs(sdf_box(res.vertices, (5.0, 3.0, 2.0)) - 1.5)) <= 0.5
