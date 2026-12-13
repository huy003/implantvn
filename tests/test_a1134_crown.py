"""A11-34 regression cases in CBCT_LPS mm. No patient data."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.crown import CollisionSettings, CrownError, _overlaps, resolve_collisions_bsr
from ivn.crown_eval import ThicknessProfile, _mesh_query, audit_wall_thickness
from ivn.frames import assert_rigid
from ivn.mesh_io import MeshIOError, load_mesh, write_mesh
from tests.test_crown_eval import box, config
from tests.test_mesh_io import _write_stl_binary


CROWN = box((-5, -5, -5), (5, 5, 5))
SETTINGS = CollisionSettings([0, 0, 1], [[0, 0, 0]], config())


@pytest.mark.parametrize("seed", [3, 17, 91])
@pytest.mark.parametrize("marked", [False, True])
def test_cervical_ring_stays_fixed_under_occlusal_correction(seed, marked):
    pose = np.eye(4)
    pose[:3, :3] = r = Rotation.random(random_state=seed).as_matrix()
    pose[:3, 3] = [20, -12, 37]
    assert_rigid(pose)

    def move(v):
        return np.asarray(v) @ r.T + pose[:3, 3]

    v, f = CROWN
    opp, of = box((-3, -3, 4.901), (3, 3, 7))
    ring = move(v[:4])
    inner = move(v * 0.5)
    before = inner.copy()
    profile = ThicknessProfile(ring, r[:, 2], 0.4, 1, 2, 1) if marked else None
    settings = CollisionSettings(r[:, 2], inner, config(), profile, mesiodistal_lps=r[:, 0])
    result = resolve_collisions_bsr((move(v), f), [], opposing_mesh=(move(opp), of), settings=settings)
    np.testing.assert_array_equal(inner, before)
    np.testing.assert_array_equal(result.vertices_lps[:4], ring)
    np.testing.assert_allclose(result.vertices_lps[4:], move(v[4:]) - 0.1 * r[:, 2], atol=1e-12, rtol=0)
    assert result.translation_mm == pytest.approx(0.1)
    assert result.max_displacement_mm == pytest.approx(0.1)
    assert result.shrink_fraction == 0


def test_one_step_and_below_limit_and_unmarked_margin():
    opposing = box((-3, -3, 4.999), (3, 3, 7))
    settings = replace(SETTINGS, max_move_mm=0.005)
    result = resolve_collisions_bsr(CROWN, [], opposing_mesh=opposing, settings=settings)
    assert result.translation_mm == 0.005
    for bounds in (dict(max_move_mm=np.nextafter(0.005, 0)), dict(config=config(max_margin_gap_mm=0))):
        with pytest.raises(CrownError, match="limit"):
            resolve_collisions_bsr(CROWN, [], opposing_mesh=opposing, settings=replace(settings, **bounds))


def test_shrink_limited_independently_of_mm_displacement():
    pair = [box((-8, -5, -5), (-4.99, 5, 5)), box((4.99, -5, -5), (8, 5, 5))]
    settings = replace(SETTINGS, max_shrink_fraction=0.005)
    result = resolve_collisions_bsr(CROWN, pair, settings=settings)
    assert result.shrink_fraction == pytest.approx(0.005)
    assert result.max_displacement_mm == pytest.approx(0.025)
    with pytest.raises(CrownError, match="shrink limit"):
        resolve_collisions_bsr(CROWN, pair, settings=replace(settings, max_shrink_fraction=0.0049))


@pytest.mark.parametrize("field,value", [("max_move_mm", np.nan), ("max_move_mm", True),
                                         ("max_shrink_fraction", 1), ("max_shrink_fraction", -0.1)])
def test_invalid_limits_fail_closed(field, value):
    with pytest.raises(CrownError):
        resolve_collisions_bsr(CROWN, [CROWN], settings=replace(SETTINGS, **{field: value}))


def test_disjoint_surfaces_check_every_connected_shell_both_ways():
    exterior, f = box((6, 6, 6), (8, 8, 8))
    crown = _mesh_query(CROWN, "test")
    for x, expected in ((0, True), (-8, False)):
        second, _ = box((x, 0, 0), (x + 1, 1, 1))
        other = _mesh_query((np.vstack([exterior, second]), np.vstack([f, f + len(exterior)])), "other")
        for a, b in ((crown, other), (other, crown)):
            assert _overlaps(a, b, np.eye(3)) == expected


@pytest.mark.parametrize("wall,top", [(1, 2), (2, 1)])
def test_most_restrictive_normal_wins_only_at_ties(wall, top):
    v, f = CROWN
    profile = ThicknessProfile(v[:4], np.eye(3)[2], 0.4, wall, top, 1)
    rng = np.random.default_rng(34)
    for _ in range(10):
        shuffled = (v, rng.permutation(f))
        for offset, verdict in ((0, True), (1e-7, wall > top), (-1e-7, top > wall)):
            sample = [[3.5 + offset, 0, 3.5]]
            audit = audit_wall_thickness(sample, shuffled, config=config(), profile=profile)
            assert audit.below_minimum is verdict
            assert audit.min_sampled_wall_mm == pytest.approx(1.5 - max(offset, 0), abs=1e-12)


def test_binary_stl_and_ply_length_boundaries(tmp_path):
    path = tmp_path / "mixed.stl"
    v, f = CROWN
    _write_stl_binary(path, v, np.vstack([f, [1, 1, 2]]))
    with pytest.warns(RuntimeWarning, match="degenerate"):
        assert len(load_mesh(path)[1]) == len(f) + 1
    with pytest.raises(MeshIOError, match="degenerate"):
        load_mesh(path, strict=True)
    path = tmp_path / "mesh.ply"
    write_mesh(path, v, f)
    raw = path.read_bytes()
    path.write_bytes(raw + b"\r\n")
    np.testing.assert_array_equal(load_mesh(path)[1], f)
    for malformed in (raw[:-1], raw + b"\n\n", raw + b" ", raw + b"\0", raw + b"\nX"):
        path.write_bytes(malformed)
        with pytest.raises(MeshIOError):
            load_mesh(path)
