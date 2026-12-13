"""AUDIT-34: thanh tra độc lập A11-34 (RESEARCH ONLY, dữ liệu tổng hợp, CBCT_LPS mm).

Test thường = tính chất phải giữ. ``xfail(strict=True)`` = lưu ý M* trong docs/audit/AUDIT_A11_34.md;
khi thợ sửa xong, XPASS sẽ báo để gỡ marker.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.crown import CollisionSettings, CrownError, _overlaps, resolve_collisions_bsr
from ivn.crown_eval import ThicknessProfile, _mesh_query, audit_wall_thickness
from ivn.margin_line import MarginLineError
from ivn.mesh_io import MeshIOError, load_mesh, write_mesh
from scripts.bench_a11_06_tibase import uv_sphere
from tests.margin_line_meshes import revolve, stump_with_shoulder
from tests.test_crown_eval import box, config
from tests.test_margin_line import bsr_params, dist_to_margin, resample, trace


def _query(vertices, faces):
    return _mesh_query((vertices, faces), "probe")


# --- M1 (va chạm): BVH + giao tam giác ----------------------------------------------------------


def _sat_depth(a, b, ra, rb):
    axes = list(ra.T) + list(rb.T) + [np.cross(i, j) for i in ra.T for j in rb.T]
    depth = np.inf
    for u in axes:
        n = np.linalg.norm(u)
        if n < 1e-6:
            continue
        pa, pb = a @ (u / n), b @ (u / n)
        depth = min(depth, pa.max() - pb.min(), pb.max() - pa.min())
    return depth


@pytest.mark.parametrize("seed", [1, 7])
def test_rotated_boxes_match_separating_axis_theorem(seed):
    rng = np.random.default_rng(seed)
    checked = 0
    for k in range(120):
        va, f = box(*(lambda s: (-s, s))(rng.uniform(0.2, 2, 3)))
        vb, _ = box(*(lambda s: (-s, s))(rng.uniform(0.2, 2, 3)))
        ra = Rotation.random(random_state=rng).as_matrix()
        rb = ra if k % 3 == 0 else Rotation.random(random_state=rng).as_matrix()
        a, b = va @ ra.T, vb @ rb.T + rng.uniform(-3, 3, 3)
        depth = _sat_depth(a, b, ra, rb)
        if abs(depth) < 1e-7:
            continue
        assert _overlaps(_query(a, f), _query(b, f), np.eye(3)) == (depth > 0)
        checked += 1
    assert checked > 100


@pytest.mark.parametrize("width", [1e-3, 1e-5, 1e-7])
def test_sliver_neighbour_penetration_is_seen(width):
    a = _query(*box((0, 0, 0), (10, 10, 10)))
    b = _query(*box((10 - width, 2, 2), (12, 2.001, 8)))
    assert _overlaps(a, b, np.eye(3)) and _overlaps(b, a, np.eye(3))


def test_vertex_joined_shells_keep_hidden_overlap():
    first, f = box((-3, -3, -3), (-2, -2, -2))
    second, _ = box((-2, -2, -2), (-1, -1, -1))
    faces = np.vstack([f, f + 8])
    faces[faces == 8] = 6  # chung đúng một đỉnh
    joined = _query(np.vstack([first, second]), faces)
    other = _query(*box((-1.9, -1.9, -1.9), (1, 1, 1)))
    assert _overlaps(joined, other, np.eye(3)) and _overlaps(other, joined, np.eye(3))


@pytest.mark.parametrize("shift,expected", [(9.99, True), (9.9999999, True), (10.0001, False), (10.01, False)])
def test_tilted_spheres_near_contact(shift, expected):
    v, f = uv_sphere(5, [0, 0, 0], 30, 60)
    r = Rotation.from_euler("xyz", [0.3, 0.7, 1.1]).as_matrix()
    a, b = _query(v @ r.T, f), _query((v + [shift, 0, 0]) @ r.T, f)
    assert _overlaps(a, b, np.eye(3)) is expected


def test_exact_tilted_contact_never_reports_a_wrong_positive():
    # Chạm đúng một điểm: chấp nhận "không chồng" hoặc fail-closed, không được báo chồng (M3).
    v, f = uv_sphere(5, [0, 0, 0], 30, 60)
    r = Rotation.from_euler("xyz", [0.3, 0.7, 1.1]).as_matrix()
    a, b = _query(v @ r.T, f), _query((v + [10.0, 0, 0]) @ r.T, f)
    try:
        assert not _overlaps(a, b, np.eye(3))
    except CrownError:
        pass


# --- M2/M5 (bờ cổ, trần dời) --------------------------------------------------------------------


def _tilted_base_crown():
    v, f = box((-5, -5, -5), (5, 5, 5))
    v = v.copy()
    v[[1, 2], 2] = -3  # bờ cổ nghiêng 2 mm
    inner = np.array([[-4, -4, -3.9], [-4, 4, -3.9], [4, 4, -2.1], [4, -4, -2.1], [-3, -3, 3], [3, 3, 3]], float)
    return v, f, inner


def _squash(profile_on, penetration):
    v, f, inner = _tilted_base_crown()
    cfg = config(min_wall_mm=0.5)
    profile = ThicknessProfile(v[:4].copy(), [0, 0, 1], 0.2, 0.5, 0.5, 1.0) if profile_on else None
    settings = CollisionSettings([0, 0, 1], inner, cfg, profile)
    opposing = box((-3, -3, 5 - penetration + 0.001), (3, 3, 7))
    result = resolve_collisions_bsr((v, f), [], opposing_mesh=opposing, settings=settings)
    return np.linalg.norm(result.vertices_lps[:4] - v[:4], axis=1), result


@pytest.mark.parametrize("penetration", [0.1, 0.8])
def test_tilted_margin_with_profile_stays_fixed(penetration):
    moved, result = _squash(True, penetration)
    np.testing.assert_array_equal(moved, 0)
    assert result.max_displacement_mm == pytest.approx(penetration)


@pytest.mark.xfail(strict=True, reason="M2: không profile, nửa cao của bờ cổ nghiêng bị kéo đủ liều dời")
@pytest.mark.parametrize("penetration", [0.1, 0.8])
def test_tilted_margin_without_profile_does_not_move(penetration):
    moved, _ = _squash(False, penetration)
    assert moved.max() <= 1e-9


def test_translation_cap_rejects_deep_antagonist_in_tilted_pose():
    r = Rotation.random(random_state=34).as_matrix()
    v, f = box((-5, -5, -5), (5, 5, 5))
    opp, of = box((-3, -3, 3.8), (3, 3, 7))
    settings = CollisionSettings(r[:, 2], (v * 0.5) @ r.T, config(), mesiodistal_lps=r[:, 0])
    with pytest.raises(CrownError, match="translation limit"):
        resolve_collisions_bsr((v @ r.T, f), [], opposing_mesh=(opp @ r.T, of), settings=settings)


# --- M3/M4/M6 -----------------------------------------------------------------------------------


@pytest.mark.parametrize("wall,top", [(1.0, 2.0), (2.0, 1.0)])
def test_tie_break_is_order_free_in_tilted_far_pose(wall, top):
    r = Rotation.random(random_state=5).as_matrix()
    offset = np.array([210.0, -180.0, 95.0])
    v, f = box((-5, -5, -5), (5, 5, 5))
    moved = v @ r.T + offset
    profile = ThicknessProfile(moved[:4], r[:, 2], 0.4, wall, top, 1.0)
    sample = (np.array([[3.5, 0, 3.5]]) @ r.T) + offset
    verdicts = {
        audit_wall_thickness(sample, (moved, np.roll(f, k, axis=0)), config=config(), profile=profile).below_minimum
        for k in range(len(f))
    }
    assert verdicts == {True}


def test_binary_ply_truncation_and_extra_record_rejected(tmp_path):
    path = tmp_path / "a.ply"
    write_mesh(path, *box((-1, -1, -1), (1, 1, 1)))
    raw = path.read_bytes()
    for bad in (raw[:-2] + b"\r\n", raw[:-13], raw + raw[-13:], raw + b"\r", raw + b"\r\n\r\n"):
        path.write_bytes(bad)
        with pytest.raises(MeshIOError):
            load_mesh(path)


# --- Margin một click ---------------------------------------------------------------------------


def _channel_stump(radius):
    corners = np.array([[0, 0], [5, 0], [5, 3], [4, 3], [4, 7], [radius, 7], [radius, 1], [0, 1]], float)
    profile = np.vstack([resample(corners[i:i + 2], 0.2)[:-1 if i < len(corners) - 2 else None]
                         for i in range(len(corners) - 1)])
    return revolve(profile, 144, 0, 0)


@pytest.mark.xfail(strict=True, reason="M1 (hồi quy): trụ có lỗ giữa, click đúng bờ vai nay bị từ chối")
@pytest.mark.parametrize("radius", [1.0, 2.0])
def test_shoulder_click_with_central_channel_still_traces(radius):
    v, f = _channel_stump(radius)
    result = trace(v, f, [[5, 0, 3]], bsr_params())
    assert dist_to_margin(result.points).max() < 1e-6


def _tilted_cap(slope):
    v, f = stump_with_shoulder(0.2, 144, aligned=True)
    v = v.copy()
    v[:, 2] += np.clip((v[:, 2] - 3) / 4, 0, 1) * slope * v[:, 0]
    return v, f


@pytest.mark.xfail(strict=True, reason="M4 (có từ trước): mép nhai phía thấp của mặt nhai nghiêng trả vòng nhai")
@pytest.mark.parametrize("slope", [0.1, 0.15])
def test_low_side_rim_of_tilted_cap_never_returns_occlusal_loop(slope):
    v, f = _tilted_cap(slope)
    try:
        result = trace(v, f, [[-4, 0, 7 - 4 * slope]], bsr_params())
    except MarginLineError:
        return
    assert dist_to_margin(result.points).max() < 0.5
