"""AUDIT-V208: independent counterexample probes for team/V2-08 (f4f463e). CBCT_LPS mm, synthetic only.

AUDIT-V208R removed the three xfail markers (P1-1, P2-1, P2-2) after d9e9cea
and added the re-audit probes at the end of this file.
"""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import guide_pipeline as gp
from ivn import insertion
from ivn.frames import assert_rigid
from ivn.guide_body import GuideBodyError, _collapse_locks, _simple_polygon, drop_thin_islands
from ivn.guide_hug import HuggingError, bsr_observed_hug_params, hug_mesh, surface_feature_locks
from ivn.guide_window import GingivalCurve, suggest_guide_curve
from ivn.margin_line import filter_margin_pairs
from ivn.mesh_decimate import decimate_quadric
from ivn.mesh_ops import MeshOpsError, _brush_intersection_count, component_face_report
from tests.test_guide_pipeline import guide_inputs  # noqa: F401
from tests.test_mesh_offset import box, icosphere

SEEDS = [0, 2, 5, 13, 29]


def _pose(seed):
    t = np.eye(4)
    if seed:
        t[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        t[:3, 3] = np.random.default_rng(seed).uniform(-200, 200, 3)
    assert_rigid(t)
    return t[:3, :3].T, t[:3, 3]


def _arch(fdi, site, **kw):
    """Planar arch: rank along x, buccal at y=+4, lingual at y=-4."""
    x = np.arange(len(fdi)) * 7.0
    b = np.column_stack((x, np.full(len(x), 4.0), np.zeros(len(x))))
    l = b * [1, -1, 1]
    args = dict(mesial_teeth=2, distal_teeth=2, buccal_margin_mm=1.0, lingual_margin_mm=2.0)
    args.update(kw)
    return GingivalCurve(fdi, b, l, site, **args)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fdi,site,mesial,distal,expected", [
    ([48, 47, 46, 45], 48, 0, 1, [48]),           # terminal, only one station left
    ([48, 47, 46, 45], 48, 2, 0, [48, 47, 46]),
    ([13, 12, 11, 21, 22, 23], 11, 2, 1, [12, 11, 21, 22]),
    ([43, 42, 41, 31, 32, 33], 31, 2, 1, [42, 41, 31, 32]),
    ([23, 22, 21, 11, 12], 21, 1, 0, [21, 11]),   # reversed supply order
])
def test_extensions_terminal_midline_rigid(seed, fdi, site, mesial, distal, expected):
    r, shift = _pose(seed)
    c = _arch(fdi, site, mesial_teeth=mesial, distal_teeth=distal)
    moved = replace(c, buccal_lps=c.buccal_lps @ r + shift, lingual_lps=c.lingual_lps @ r + shift)
    if len(expected) < 2:
        with pytest.raises(GuideBodyError):
            suggest_guide_curve(moved, insertion_direction=r[2])
        return
    ring, info = suggest_guide_curve(moved, insertion_direction=r[2])
    assert info["selected_fdi"] == expected
    x = np.array([fdi.index(i) * 7.0 for i in expected])
    local = (ring - shift) @ r.T
    np.testing.assert_allclose(local, np.column_stack((np.r_[x, x[::-1]],
                               np.repeat([5.0, -6.0], len(x)), np.zeros(2 * len(x)))), atol=1e-11)


@pytest.mark.parametrize("seed", SEEDS)
def test_crossing_loop_and_missing_site_fail_closed(seed):
    r, shift = _pose(seed)
    c = _arch([36, 35, 34, 33], 35)
    b = c.buccal_lps.copy()
    b[[1, 2], 1] = -9.0
    crossed = replace(c, buccal_lps=b @ r + shift, lingual_lps=c.lingual_lps @ r + shift)
    with pytest.raises(GuideBodyError):
        suggest_guide_curve(crossed, insertion_direction=r[2])
    with pytest.raises(GuideBodyError):
        suggest_guide_curve(replace(c, site_fdi=37), insertion_direction=[0, 0, 1])
    with pytest.raises(GuideBodyError):
        suggest_guide_curve(replace(c, buccal_lps=np.zeros((0, 3))), insertion_direction=[0, 0, 1])


def test_pipeline_manual_wins_and_bad_manual_never_falls_back(guide_inputs):  # noqa: F811
    v, f, _, options = guide_inputs
    manual = options.pop("footprint_points_lps")
    x = np.array([-6.5, 0.0, 6.5])
    curve = GingivalCurve([17, 16, 15], np.c_[x, np.full(3, 5.0), 0 * x], np.c_[x, np.full(3, -5.0), 0 * x],
                          16, 1, 1, 1.0, 1.0)
    options.update(gingival_curve=curve, prepare_only=True)
    out = gp.run_guide_pipeline(v, f, footprint_points_lps=manual, **options)
    assert out.metadata["guide_curve"] == {"source": "explicit"}
    for bad in (manual[[0, 2, 1, 3]], manual[:2], manual * np.nan, manual.astype(str), manual + [500.0, 0, 0]):
        with pytest.raises(gp.GuidePipelineError):
            gp.run_guide_pipeline(v, f, footprint_points_lps=bad, **options)
    # A gingival suggestion far away from the scan must not build anything.
    far = replace(curve, buccal_lps=curve.buccal_lps + [500.0, 0, 0], lingual_lps=curve.lingual_lps + [500.0, 0, 0])
    with pytest.raises(gp.GuidePipelineError):
        gp.run_guide_pipeline(v, f, **{**options, "gingival_curve": far})
    lower = replace(curve, fdi=[47, 46, 45], site_fdi=46)
    with pytest.raises(gp.GuidePipelineError, match="khác hàm"):
        gp.run_guide_pipeline(v, f, **{**options, "gingival_curve": lower})
    assert not options["output_dir"].exists()


def test_dense_gingival_trace_is_accepted():
    x = np.arange(102) * 0.1
    b = np.c_[x, np.full(102, 5.0), 0 * x]
    suggest_guide_curve(GingivalCurve([16] * 102, b, b * [1, -1, 1], 16, 0, 0, 1.0, 1.0),
                        insertion_direction=[0, 0, 1])


@pytest.mark.parametrize("seed", SEEDS)
def test_margin_pairs_thresholds_multi_pose(seed):
    r, shift = _pose(seed)
    p = np.zeros((4, 3))
    p[:, 0] = [0.0, 0.30, 0.31, 0.62]
    ids = np.arange(4)[:, None] * [1.0, 10.0, 100.0]
    got = filter_margin_pairs(p @ r + shift, ids)
    assert got.point_ids.tolist() == [0, 2, 3] and got.bsr_vector_ids.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(got.vectors, ids[[0, 2, 3]])


@pytest.mark.parametrize("seed", SEEDS)
def test_crease_rim_locked_and_folded_move_rejected(seed):
    r, shift = _pose(seed)
    x, y = np.mgrid[-6:7, -5:6]
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    f = np.vstack([np.c_[i, i + 11, i + 12], np.c_[i, i + 12, i + 1]])
    x, y = x.ravel(), y.ravel()
    s = np.c_[x, y, np.abs(x) * 1.2].astype(float)
    locks = (x == 0) | (np.abs(x) == 6) | (np.abs(y) == 5)
    np.testing.assert_array_equal(surface_feature_locks(s @ r + shift, f), locks)
    v = (s + [0, 0, 0.7]) @ r + shift
    params = bsr_observed_hug_params(4.0, 3.0, 0.2)
    out = hug_mesh(v, f[:, ::-1], s @ r + shift, f, params=params, locked=np.zeros(len(v), bool))
    assert np.abs(out.vertices[locks] - v[locks]).max() == 0.0
    with pytest.raises(HuggingError):
        hug_mesh(v, f, s @ r + shift, f, params=params, locked=np.zeros(len(v), int))


@pytest.mark.parametrize("seed", SEEDS)
def test_closed_self_crossing_and_float32_flip_rejected(seed):
    r, shift = _pose(seed)
    v, f = icosphere(3.0, 2)
    v = v @ r + shift
    crossed = v.copy()
    crossed[5] = shift - 1.4 * (v[5] - shift)
    with pytest.raises(insertion.InsertionError):
        insertion.check_prepared_surface((crossed, f))
    b, tris = box((1.0, 1.0, 1.0))
    b = b + 1000.0
    b[0] = b[1] + [0.0, 0.0, -2.0e-6]      # distinct in float64, merged in float32
    with pytest.raises(insertion.InsertionError, match="STL"):
        insertion.check_prepared_surface((b, tris))


@pytest.mark.parametrize("seed", SEEDS)
def test_component_counts_never_delete_and_report_near_sleeve(seed):
    r, shift = _pose(seed)
    big, bt = icosphere(3.0, 1)
    small, st = box((0.2, 0.2, 0.2))
    v = np.vstack((big, small + [3.2, 0, 0], small + [40.0, 0, 0])) @ r + shift
    f = np.vstack((bt, st + len(big), st + len(big) + len(small)))
    prot = np.zeros(len(v), bool)
    prot[len(big):len(big) + len(small)] = True
    rep = component_face_report(v, f, protected=prot)
    assert rep["n_components"] == 3 and sorted(rep["face_counts"]) == [12, 12, 80]
    assert len(rep["protected_ids"]) == 1 and len(rep["below_cutoff_ids"]) == 2
    assert rep["removed_by_face_count"] == 0
    with pytest.raises(MeshOpsError):
        component_face_report(v, f, protected=prot.astype(int))


def test_far_speck_removed_sleeve_speck_and_tie_kept():
    field = np.full((20, 9, 9), 1.0, np.float32)
    field[2:8, 2:7, 2:7] = -2.0      # main body
    field[12, 4, 4] = -0.1           # debris at the sleeve
    field[17, 4, 4] = -0.1           # far debris
    protected = np.zeros(field.shape, bool)
    protected[12, 4, 4] = True
    out, info = drop_thin_islands(field, 1.0, protected=protected)
    assert info["islands_removed"] == 1 and info["components_after"] == 2
    assert out[12, 4, 4] < 0 < out[17, 4, 4]


@pytest.mark.parametrize("poly,ok", [
    ([[0, 0], [10, 0], [10, 10], [0, 10]], True),
    ([[0, 0], [1, 0], [1, 1], [2, 1], [2, 0], [3, 0], [3, 2], [0, 2]], True),   # disjoint collinear edges
    ([[0, 0], [4, 0], [4, 4], [2, 0], [0, 4]], False),                           # vertex touches an edge
    ([[0, 0], [4, 0], [2, 0], [2, 3]], False),                                   # backtracking spike
    ([[0, 0], [4, 4], [4, 0], [0, 4]], False),
])
def test_polygon_simplicity(poly, ok):
    assert _simple_polygon(np.array(poly, float)) is ok
    assert _simple_polygon(np.array(poly, float)[::-1] * 1e-2 + 500.0) is ok


def test_decimation_reaches_requested_fraction():
    v, f = icosphere(10.0, 4)
    lock = _collapse_locks(v, f, np.zeros(len(v), bool))
    out = decimate_quadric(v, f, keep_fraction=0.5, max_error_mm=0.5, protected_vertices=np.flatnonzero(lock))
    assert len(out.faces) <= 0.5 * len(f)


def _flat_fan_pair():
    """Two near-coplanar triangles with disjoint angular sectors at one shared corner.

    Heights off the plane are <=3e-8 mm (seeded random search, synthetic). The
    third triangle only sets the mesh extent, hence the default contact eps.
    """
    degs = np.array([342.86546995549554, 469.3009102838179, 509.2895796313772, 633.6321066940063])
    v = np.array([
        [0.0, 0.0, 0.0],
        [-0.059205421381554275, 0.0917852453496174, -0.29109375009798033],
        [0.16560758955602614, 0.004782110996006048, 0.08633547651892058],
        [0.08678755079136168, -0.048247418501364, 0.1865089950680069],
        [-0.08534420879169693, -0.011380072081035768, -0.019676713378892794],
        [2.0244919395420906, 7.113833294959888, -18.582109897378423],
        [2.1257165365191955, 7.469524959707883, -19.511215392247344],
        [2.9991756794624083, 7.265522612889896, -18.417848039478084]])
    return degs, v, np.array([[0, 1, 2], [0, 3, 4], [5, 6, 7]])


def test_flat_fan_sharing_one_corner_is_not_an_intersection():
    degs, v, f = _flat_fan_pair()
    assert degs[0] < degs[1] < degs[2] < degs[3] < degs[0] + 360    # sectors cannot overlap
    assert _brush_intersection_count(v, f) == 0


# --- AUDIT-V208R probes (d9e9cea) -------------------------------------------------

FAR = [[30.0, 0.0, 0.0], [30.0, 1.0, 0.0], [31.0, 0.0, 0.0]]   # only sets the extent (contact eps)


def _ray(deg, r=1.0):
    return [r * np.cos(np.radians(deg)), r * np.sin(np.radians(deg)), 0.0]


def _count(a, b, seed, scale):
    """Contact count of two triangles sharing corner 0 (and corner 1 if b starts [1, 0])."""
    r, shift = _pose(seed)
    v = np.array(a + FAR, float) * scale @ r + shift
    n = len(a)
    return _brush_intersection_count(v, np.array([[0, 1, 2], b, [n, n + 1, n + 2]]))


@pytest.mark.parametrize("scale", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("delta", [30.0, 1.0, 0.01])
def test_shared_corner_angular_overlap_and_gap(seed, scale, delta):
    for start, want in ((60.0 - delta, 1), (60.0 + delta, 0)):
        v = [[0.0, 0.0, 0.0], _ray(0), _ray(60), _ray(start, 0.7), _ray(120)]
        assert _count(v, [0, 3, 4], seed, scale) == want


@pytest.mark.parametrize("scale", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("depth", [0.5, 0.005, 0.0005])
def test_shared_corner_piercing_and_clear(seed, scale, depth):
    base = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
    assert _count(base + [[0.5, 0.5, -depth], [0.6, 0.4, depth]], [0, 3, 4], seed, scale) == 1
    assert _count(base + [[1.0, 1.0 - depth, 1.0], [1.0, 1.0 - depth, -1.0]], [0, 3, 4], seed, scale) == 1
    assert _count(base + [[0.5, 0.5, depth], [0.6, 0.4, 2 * depth]], [0, 3, 4], seed, scale) == 0


@pytest.mark.parametrize("scale", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("seed", SEEDS)
def test_shared_simplex_flat_neighbours_are_clean(seed, scale):
    o = [0.0, 0.0, 0.0]
    quadrants = [o, _ray(0), _ray(90), _ray(180), _ray(270)]
    assert _count(quadrants, [0, 3, 4], seed, scale) == 0
    edge = [o, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert _count(edge + [[0.5, -1.0, 0.0]], [1, 0, 3], seed, scale) == 0
    assert _count(edge + [[0.5, 0.25, 0.0]], [1, 0, 3], seed, scale) == 1


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("angle", [44.9, 45.1, 60.0, 89.9])
def test_configurable_crease_below_right_angle(seed, angle):
    r, shift = _pose(seed)
    x, y = np.mgrid[-6:7, -5:6]
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    f = np.vstack([np.c_[i, i + 11, i + 12], np.c_[i, i + 12, i + 1]])
    x, y = x.ravel(), y.ravel()
    v = np.c_[x, y, np.abs(x) * np.tan(np.radians(angle / 2))].astype(float) @ r + shift
    rim = (np.abs(x) == 6) | (np.abs(y) == 5)
    np.testing.assert_array_equal(surface_feature_locks(v, f), rim)     # default 90 deg
    np.testing.assert_array_equal(surface_feature_locks(v, f, crease_angle_deg=45.0),
                                  rim | (x == 0) if angle > 45 else rim)
