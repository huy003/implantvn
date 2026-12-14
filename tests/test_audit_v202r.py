"""AUDIT-V202R: tái thanh tra V2-02 267c711 (RESEARCH ONLY, dữ liệu tổng hợp, CBCT_LPS mm).

``xfail(strict=True)`` = lỗi còn lại trong docs/audit/AUDIT_V202R.md; gỡ marker khi đã sửa.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.crown import CrownError
from ivn.crown_bottom import CervicalJoin, stitch_cervical_band
from ivn.crown_eval import (CrownEvalError, ThicknessProfile, _mesh_query, _sample_wall,
                            evaluate_crown_contacts, measure_mesh_contacts)
from ivn.crown_tibase import CARVE_DIFFERENCE, CrownTiBaseError, carve_meshes
from ivn.mesh_qc import MeshError
from tests.margin_line_meshes import revolve
from tests.test_audit_v202 import _crossing_pairs, _rim_solid, _top_solid
from tests.test_crown_eval import box, config


def _join_meshes(*meshes):
    offsets = np.cumsum([0] + [len(v) for v, _ in meshes])
    return (np.vstack([v for v, _ in meshes]),
            np.vstack([f + o for (_, f), o in zip(meshes, offsets)]))


def _turned_box(axis, degrees, centre):
    v, f = box((-1,) * 3, (1,) * 3)
    return v @ Rotation.from_euler(axis, degrees, degrees=True).as_matrix().T + centre, f


def _edge_edge(seed):
    """Hai cạnh chéo nhau chạm đúng tại một điểm; mặt phẳng z=0 (trước khi xoay chung) tách hai hộp."""
    half = np.cos(np.pi / 6) + np.sin(np.pi / 6)
    rot = Rotation.random(random_state=seed).as_matrix()
    a, af = _turned_box("x", 30, [0, 0, -half])
    b, bf = _turned_box("y", 30, [0.5, 0.3, half])
    move = lambda p: p @ rot.T + [35, 21, -49]
    return (move(a), af), (move(b), bf)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_edge_edge_tangency_measures_zero(seed):
    a, b = _edge_edge(seed)
    measured = measure_mesh_contacts(a, {1: b}, compute_contact={1: True}, offset_mm=0)[1]
    assert measured.signed_clearance_mm == pytest.approx(0, abs=1e-9)
    assert measured.max_penetration_mm == 0


def test_evaluate_contacts_survives_edge_tangency():
    a, b = _edge_edge(1)
    result = evaluate_crown_contacts(a, b, {"m": box((100,) * 3, (101,) * 3)}, config=config(), seed=1)
    assert result.opposing.max_penetration_mm == 0


def test_vtk_loop_crossing_hollow_operand_is_right_or_refused():
    pytest.importorskip("vtk")
    outer, of = box((-4,) * 3, (4,) * 3)
    inner, inf = box((-2,) * 3, (2,) * 3)
    hollow = _join_meshes((outer, of), (inner, inf[:, ::-1]))
    try:
        result = carve_meshes(*hollow, *box((3, -1, -1), (5, 1, 1)), op=CARVE_DIFFERENCE,
                              backend="vtk_loop", tolerance_mm=0.05, spacing_mm=0.2)
    except CrownTiBaseError:
        return
    assert result.volume_mm3 == pytest.approx(444)


# ---- Hàng rào đã đạt ------------------------------------------------------------------------------

def _rim(rng, n, z0, za, radius, spread, jitter, zigzag=False):
    angle = (np.arange(n) + rng.uniform(-jitter, jitter, n)) * 2 * np.pi / n
    if zigzag:
        z = z0 + za * (-1.0) ** np.arange(n)
        r = radius + spread * (-1.0) ** (np.arange(n) // 2)
    else:
        z = z0 + rng.uniform(-za, za, n)
        r = radius + rng.uniform(-spread, spread, n)
    return np.c_[r * np.cos(angle), r * np.sin(angle), z]


@pytest.mark.parametrize("seed", range(24))
def test_stitch_zigzag_and_overlapping_heights_never_self_intersect(seed):
    rng = np.random.default_rng(seed)
    n_bottom, n_top = [(31, 9), (9, 31), (17, 22)][seed % 3]
    low = _rim(rng, n_bottom, 1, rng.uniform(.1, 1.2), 2.6, rng.uniform(0, .6), .2, zigzag=True)
    high = _rim(rng, n_top, rng.uniform(1.2, 3), rng.uniform(.1, 1.2), 3, rng.uniform(0, .6), .2, zigzag=True)
    bv, bf = _rim_solid(low)
    v, f = _top_solid(high)
    try:
        out_v, out_f, rim, _ = stitch_cervical_band(v, f, CervicalJoin(np.arange(len(f)), bv, bf), [0, 0, 1])
    except MeshError:
        return
    np.testing.assert_array_equal(out_v[np.sort(rim)], bv[np.sort(rim)])
    assert _crossing_pairs(out_v, out_f) == 0


@pytest.mark.parametrize("thickness", [0.49, 0.50, 0.99, 1.00, 1.2])
@pytest.mark.parametrize("seed", [1, 4, 6])
def test_intaglio_surface_samples_match_analytic_wall(thickness, seed):
    """Mẫu barycentric ngẫu nhiên trên trần và thành hốc, đối chiếu khoảng cách giải tích."""
    ceiling = 5 - thickness
    crown, cf = revolve([(0, 0), (3, 0), (3, 1), (3, 5), (0, 5)], 48)
    cup, bf = revolve([(0, 0), (2, 0), (2, ceiling - 2), (2.95, ceiling - 1), (0, ceiling - 1)], 48)
    dome = cup[:-1] * [1, 1, -1] + [0, 0, ceiling]
    bf = bf[:5 * 48]
    top = np.flatnonzero(crown[cf, 2].min(axis=1) >= 1)
    v, f, _, _ = stitch_cervical_band(crown, cf, CervicalJoin(top, dome, bf), [0, 0, 1])
    tri = v[f[:len(bf)]]
    tri = tri[np.all(tri[:, :, 2] >= 2 - 1e-9, axis=1)]
    rng = np.random.default_rng(seed)
    points = np.einsum("ij,ijk->ik", rng.dirichlet([1, 1, 1], 200), tri[rng.integers(0, len(tri), 200)])
    angles = (np.arange(48) + 0.5) * 2 * np.pi / 48
    sides = 3 * np.cos(np.pi / 48) - points @ np.c_[np.cos(angles), np.sin(angles), np.zeros(48)].T
    expected = np.minimum(5 - points[:, 2], sides.min(axis=1)).min()

    pose = Rotation.random(random_state=seed).as_matrix()
    move = lambda p: p @ pose.T + [135, -81, -249]
    joined = _mesh_query((move(v), f), "joined")
    margin = move(dome[np.isclose(dome[:, 2], dome[:, 2].min())])
    for limit in (expected - 1e-6, expected + 1e-6):
        profile = ThicknessProfile(margin, pose[:, 2], limit, limit, limit, 1)
        audit = _sample_wall(move(points), joined, config(), profile, bottom_faces=len(bf))
        assert audit.min_sampled_wall_mm == pytest.approx(expected, abs=1e-9)
    profile = ThicknessProfile(margin, pose[:, 2], expected + 1e-6, expected + 1e-6, expected + 1e-6, 1)
    assert _sample_wall(move(points), joined, config(), profile, bottom_faces=len(bf)).below_minimum
    for outside in ([0, 0, ceiling - 0.5], [0, 0, 5.001], [3.01, 0, 3]):
        with pytest.raises(CrownEvalError, match="leave"):
            _sample_wall(move(np.array([outside], float)), joined, config(), profile, bottom_faces=len(bf))


@pytest.mark.parametrize("swap", [False, True])
def test_crossing_multishell_operands_match_analytic_volume(swap):
    """Vỏ ngoài + hốc kín + vỏ rời, đối với khối cắt thành + khối trong hốc (backend SDF)."""
    outer, of = box((-4,) * 3, (4,) * 3)
    inner, inf = box((-2,) * 3, (2,) * 3)
    a = _join_meshes((outer, of), (inner, inf[:, ::-1]), box((10,) * 3, (11,) * 3))
    b = _join_meshes(box((3, -1, -1), (5, 1, 1)), box((-1,) * 3, (1,) * 3))
    expected = [461, 4, 445, 12]
    if swap:
        a, b = b, a
        expected = [461, 4, 12, 445]
    for op, volume in enumerate(expected):
        result = carve_meshes(*a, *b, op=op, tolerance_mm=0.05, spacing_mm=0.2)
        assert result.volume_mm3 == pytest.approx(volume, rel=0.05)


@pytest.mark.parametrize("degrees", [45, 30, 15])
def test_numerically_tangent_edge_never_reports_a_gap(degrees):
    """±1e-12 mm: hoặc đo 0, hoặc từ chối; không được trả khe dương hay độ xuyên đáng kể."""
    a = np.radians(degrees)
    half = np.cos(a) + np.sin(a)
    plate = box((-3, -3, -1), (3, 3, 0))
    for shift in (-1e-12, 0.0, 1e-12):
        try:
            measured = measure_mesh_contacts(plate, {1: _turned_box("x", degrees, [0, 0, half + shift])},
                                             compute_contact={1: True}, offset_mm=0)[1]
        except (CrownEvalError, CrownError):
            assert shift < 0
            continue
        assert abs(measured.signed_clearance_mm) <= 1e-9 and measured.max_penetration_mm <= 1e-9
