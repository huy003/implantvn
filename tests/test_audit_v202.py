"""AUDIT-V202: thanh tra độc lập V2-02 f3881a0 (RESEARCH ONLY, dữ liệu tổng hợp, CBCT_LPS mm).

``xfail(strict=True)`` = lỗi chưa sửa trong docs/audit/AUDIT_V202.md; gỡ marker khi đã sửa.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.crown import CollisionSettings, CrownError, resolve_collisions_bsr
from ivn.crown_bottom import CervicalJoin, stitch_cervical_band
from ivn.crown_tibase import CARVE_UNION, CrownTiBaseError, _nested_result
from ivn.crown_eval import (CrownEvalError, ThicknessProfile, evaluate_crown_contacts,
                            measure_mesh_contacts)
from ivn.mesh_decimate import decimate_quadric
from ivn.mesh_qc import MeshError
from tests.margin_line_meshes import revolve
from tests.test_crown_eval import box, config


def _vertex_on_face(seed):
    """Hộp đứng bằng đúng một đỉnh trên mặt z=0 của tấm, cả hai xoay chung: khe 0 mm."""
    rot = Rotation.random(random_state=seed).as_matrix()
    plate, pf = box((-3, -3, -1), (3, 3, 0))
    v, f = box((-1,) * 3, (1,) * 3)
    v = v @ Rotation.align_vectors([[0, 0, -1]], [[-1, -1, -1]])[0].as_matrix().T
    v = v + [0.2, 0.3, -v[:, 2].min()]
    return (plate @ rot.T, pf), (v @ rot.T, f)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_vertex_face_tangency_measures_zero(seed):
    plate, tip = _vertex_on_face(seed)
    measured = measure_mesh_contacts(plate, {1: tip}, compute_contact={1: True}, offset_mm=0)[1]
    assert measured.signed_clearance_mm == pytest.approx(0, abs=1e-9)
    assert measured.max_penetration_mm == 0


def test_evaluate_contacts_survives_vertex_tangency():
    plate, tip = _vertex_on_face(0)
    result = evaluate_crown_contacts(plate, tip, {"m": box((10,) * 3, (11,) * 3)}, config=config(), seed=1)
    assert result.opposing.max_penetration_mm == 0


def _rim_solid(rim):
    """Sàn z=0 + thành lên viền ``rim``; dùng làm patch đáy."""
    n = len(rim)
    v = np.vstack(([[0, 0, 0]], rim * [1, 1, 0], rim))
    f = []
    for j in range(n):
        k = (j + 1) % n
        f += [(0, 1 + k, 1 + j), (1 + j, 1 + k, 1 + n + k), (1 + j, 1 + n + k, 1 + n + j)]
    return v, np.array(f)


def _top_solid(rim):
    n = len(rim)
    cap = rim * [1, 1, 0] + [0, 0, 5]
    v = np.vstack((rim, cap, [[0, 0, 5]]))
    f = []
    for j in range(n):
        k = (j + 1) % n
        f += [(j, k, n + k), (j, n + k, n + j), (2 * n, n + j, n + k)]
    return v, np.array(f)


def _crossing_pairs(v, f):
    """Đếm cặp tam giác không kề nhau có cạnh đâm xuyên phần trong (độc lập với ivn.crown)."""
    tri = v[f]
    lo, hi = tri.min(axis=1), tri.max(axis=1)

    def pierces(a, b):
        e1, e2 = b[1] - b[0], b[2] - b[0]
        for k in range(3):
            p, d = a[k], a[(k + 1) % 3] - a[k]
            h = np.cross(d, e2)
            det = e1 @ h
            if abs(det) < 1e-12:
                continue
            s = p - b[0]
            u = (s @ h) / det
            w = np.cross(s, e1)
            q, t = (d @ w) / det, (e2 @ w) / det
            if u > 1e-9 and q > 1e-9 and u + q < 1 - 1e-9 and 1e-9 < t < 1 - 1e-9:
                return True
        return False

    count = 0
    for i in range(len(f)):
        near = np.flatnonzero(np.all((lo <= hi[i]) & (hi >= lo[i]), axis=1))
        for j in near[near > i]:
            if not set(f[i]) & set(f[j]) and (pierces(tri[i], tri[j]) or pierces(tri[j], tri[i])):
                count += 1
    return count


# Viền đáy yên ngựa 6 đỉnh (cao 1,18..2,0), viền cắt ngoài 11 đỉnh nằm thấp hơn.
_LOW_RIM = np.array([
    [3.0, 0.0, 2.002], [1.5, 2.598, 1.181], [-1.5, 2.598, 1.432],
    [-3.0, 0.0, 1.209], [-1.5, -2.598, 1.209], [1.5, -2.598, 1.999]])
_CUT_RIM = np.array([
    [2.454, 0.288, 0.204], [1.909, 1.569, 0.548], [0.758, 2.352, 0.524], [-0.634, 2.388, 0.692],
    [-1.825, 1.666, 0.402], [-2.436, 0.415, 0.408], [-2.274, -0.967, 0.238], [-1.39, -2.043, 0.703],
    [-0.064, -2.47, 0.443], [1.281, -2.113, 0.418], [2.22, -1.085, 0.276]])


def test_stitch_never_returns_a_self_intersecting_envelope():
    bv, bf = _rim_solid(_LOW_RIM)
    v, f = _top_solid(_CUT_RIM)
    try:
        out_v, out_f, _, _ = stitch_cervical_band(v, f, CervicalJoin(np.arange(len(f)), bv, bf), [0, 0, 1])
    except MeshError:
        return
    assert _crossing_pairs(out_v, out_f) == 0


def _crown_with_cavity():
    """Vỏ ngoài R=3, z 0..5; mặt trong: viền (r=2,95, z=1), thu về r=2, trần z=4. Thành đỉnh 1,0 mm."""
    v, f = revolve([(0, 0), (3, 0), (3, 1), (3, 5), (0, 5)], 48)
    cup, cf = revolve([(0, 0), (2, 0), (2, 2), (2.95, 3), (0, 3)], 48)
    dome = cup[:-1] * [1, 1, -1] + [0, 0, 4]
    top = np.flatnonzero(v[f, 2].min(axis=1) >= 1)
    profile = ThicknessProfile(dome[97:145], np.array([0, 0, 1]), 0.04, 0.04, 0.7, 1)
    settings = CollisionSettings([0, 0, 1], [[0, 0, 4]], config(), profile,
                                 cervical_join=CervicalJoin(top, dome, cf[:240]))
    return (v, f), box((-1, -1, 4.99), (1, 1, 6)), settings


def test_join_accepts_a_sound_crown_with_intaglio_samples():
    crown, opposing, settings = _crown_with_cavity()
    result = resolve_collisions_bsr(crown, [], opposing_mesh=opposing, settings=settings)
    assert result.join_audit.min_sampled_wall_mm >= 0.7


def test_empty_filter_output_with_a_hollow_operand_is_still_classified():
    """Đường đi của vtk_boolean/vtk_loop khi bộ lọc không có giao tuyến (không cần VTK)."""
    outer, of = box((-4,) * 3, (4,) * 3)
    inner, inf = box((-2,) * 3, (2,) * 3)
    hollow = np.vstack((outer, inner)), np.vstack((of, inf[:, ::-1] + 8))
    v, f = _nested_result(*hollow, *box((2.5,) * 3, (3.5,) * 3), CARVE_UNION)
    assert len(v) == 16 and len(f) == 24


# ---- Hàng rào đã đạt ------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(0, 40, 3))
@pytest.mark.parametrize("shift,gap", [((2.1, 0, 0), 0.1), ((2, 0, 0), 0), ((2, 2, 0), 0),
                                       ((2, 2, 2), 0), ((1.9, 0, 0), -0.1), ((2.1, 0.5, 0.3), 0.1)])
def test_box_gap_is_pose_invariant(seed, shift, gap):
    rot = Rotation.random(random_state=seed).as_matrix()
    v, f = box((-1,) * 3, (1,) * 3)
    move = lambda p: p @ rot.T + [35, 21, -49]
    measured = measure_mesh_contacts((move(v), f), {1: (move(v + shift), f)},
                                     compute_contact={1: True}, offset_mm=0)[1]
    assert measured.signed_clearance_mm == pytest.approx(gap, abs=1e-9)


@pytest.mark.parametrize("inverted", [False, True])
def test_inverted_neighbour_is_refused_not_measured(inverted):
    v, f = box((-1,) * 3, (1,) * 3)
    other = (v + [3, 0, 0], f[:, ::-1] if inverted else f)
    if not inverted:
        assert measure_mesh_contacts((v, f), {1: other}, compute_contact={1: True},
                                     offset_mm=0)[1].signed_clearance_mm == pytest.approx(1)
        return
    with pytest.raises(CrownEvalError):
        measure_mesh_contacts((v, f), {1: other}, compute_contact={1: True}, offset_mm=0)


@pytest.mark.parametrize("seed", [1, 7, 23])
def test_decimate_is_invariant_to_vertex_and_face_order(seed):
    v, f = revolve([(0, 0), (3, 0), (3, 1), (3, 2), (3, 5), (0, 5)], 24)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(v))
    inverse = np.argsort(order)
    f2 = np.roll(inverse[f][rng.permutation(len(f))], 1, axis=1)
    keep = np.arange(1, 25)
    a = decimate_quadric(v, f, keep_fraction=0.7, max_error_mm=0.05, protected_vertices=keep)
    b = decimate_quadric(v[order], f2, keep_fraction=0.7, max_error_mm=0.05, protected_vertices=inverse[keep])
    np.testing.assert_array_equal(a.vertices, b.vertices)
    np.testing.assert_array_equal(a.faces, b.faces)
    for point in v[keep]:
        assert np.linalg.norm(a.vertices - point, axis=1).min() == 0


@pytest.mark.parametrize("n_bottom,n_top", [(7, 11), (31, 9)])
def test_join_keeps_the_fixed_rim_bit_for_bit(n_bottom, n_top):
    """M2: bờ đáy chỉ định không được lấy mẫu lại hay dịch chuyển."""
    v, f = revolve([(0, 0), (3, 0), (3, 1), (3, 5), (0, 5)], n_top)
    base, bf = revolve([(0, 0), (2.5, 0), (2.5, 1), (0, 1)], n_bottom)
    top = np.flatnonzero(v[f, 2].min(axis=1) >= 1)
    out_v, out_f, rim, count = stitch_cervical_band(
        v, f, CervicalJoin(top, base[:-1], bf[:3 * n_bottom]), [0, 0, 1])
    assert count == n_bottom + n_top and len(rim) == n_bottom
    np.testing.assert_array_equal(out_v[np.sort(rim)], base[1 + n_bottom:1 + 2 * n_bottom])
    assert _crossing_pairs(out_v, out_f) == 0
