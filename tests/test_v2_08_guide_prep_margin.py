"""V2-08 unit probes. CBCT_LPS millimetres, no clinical thresholds."""
from dataclasses import replace
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.spatial.transform import Rotation

from ivn import guide_pipeline as gp
from ivn import insertion
from ivn.frames import assert_rigid
from ivn.guide_body import GuideBodyError, _collapse_locks, drop_thin_islands
from ivn.guide_hug import Hugger, HuggingError, bsr_observed_hug_params, hug_mesh, surface_feature_locks
from ivn.guide_window import GingivalCurve, suggest_guide_curve
from ivn.margin_line import MarginLineError, filter_margin_pairs
from ivn.mesh_decimate import decimate_quadric
from ivn.mesh_ops import MeshOpsError, _brush_intersection_count, component_face_report, mesh_topology_report


def bench_real_guide(key, *, spacing_mm, manual=False, postprocess=True):
    """Explicit local PythonSlicer probe. Return measurements only, never the scan or STL.

    Semantic CBCT masks do not supply traced gingiva or individual neighbour
    IDs. Use the registered IOS and the sample's estimated FDI to simulate
    paired annotations. The two flanking labels only exercise arch selection.
    """
    from tempfile import TemporaryDirectory

    from scipy.spatial import cKDTree

    import ivn
    from ivn.guide_window import arch_ordinal
    from ivn.mesh_io import load_mesh
    from scripts.bench_a11_21_guide_speed import prepare
    from ImplantVNLib.logic.real_sample import get_real_bundle

    assert Path(ivn.__file__).resolve().parents[1] == Path(__file__).resolve().parents[1]
    case = prepare(key)
    prm, v, f = case["prm"], case["V"], case["F"]
    p, axis, teeth = case["platform"], case["axis"], case["teeth"]
    fdi = get_real_bundle(key).fdi_suggestion["suggested_fdi"]
    assert fdi is not None
    surface = gp.axis_point_at_surface(p, axis, v, prm)
    sleeve = gp.sleeve_input_for_pose(p, axis, 4., 10., v, prm)
    preset = gp.load_guide_preset()
    thickness, gap = preset.value("guide.thickness_mm"), preset.value("guide.offset_mm")
    closed = gp.close_research_scan(lambda u: gp.site_from_pose(teeth, prm, u, surface),
                                    -axis, v, f, thickness + gap, prm)
    up, rim = closed.site.up_lps, closed.footprint_points_lps
    b, l = np.split(rim, 2)
    l = l[::-1]
    radial = (b - l) / np.linalg.norm(b - l, axis=1)[:, None]
    projection = v - np.outer((v - rim[0]) @ up, up)
    tree = cKDTree(projection)
    ids = list(range(0, len(b) - 1, 3)) + [len(b) - 1]
    if ids[-1] - ids[-2] == 1:
        ids.pop(-2)

    def stations(samples):
        # Keep angular order even where several nearest vertices coincide.
        near = projection[tree.query(samples[ids], k=9)[1]]
        delta = near - samples[ids, None, :]
        width = np.median(np.einsum("ijk,ik->ij", delta, radial[ids]), axis=1)
        return samples[ids] + width[:, None] * radial[ids]

    arch = ([*range(18, 10, -1), *range(21, 29)] if case["jaw"] == "upper"
            else [*range(48, 40, -1), *range(31, 39)])
    labels = [arch[int(np.clip(arch_ordinal(fdi) + i, 0, 15))] for i in np.rint(np.linspace(-1, 1, len(ids)))]
    curve = GingivalCurve(labels, stations(b - radial), stations(l + 2 * radial), fdi, 2, 2, 1., 2., .5)
    ring, _ = suggest_guide_curve(curve, insertion_direction=-up)
    settings = gp.GuidePipelineSettings(case["jaw"], .5, .05, spacing_mm, 1e-6, 1., thin_opening=True)
    params = replace(bsr_observed_hug_params(1 / spacing_mm, thickness, gap), reach_mm=gap + .005)
    with TemporaryDirectory() as temp:
        result = gp.run_guide_pipeline(
            v, f, gingival_curve=curve, footprint_points_lps=rim if manual else None,
            sleeves=(sleeve,), settings=settings, output_dir=Path(temp) / "guide",
            insertion_direction=-up, footprint_extension_mm=closed.extension_mm,
            prepared_scan=(closed.vertices, closed.faces, closed.report), teeth_points_lps=teeth,
            decimate=gp.DecimateSpec(.975, .0001) if postprocess else None,
            hugging=Hugger(params, require_converged=False) if postprocess else None,
        )
        np.testing.assert_array_equal(result.metadata["footprint_points_lps"], rim if manual else ring)
        stl = insertion.check_prepared_surface(load_mesh(result.stl_path))
        checks = result.guide.body.checks
        return dict(stl=stl, undercut=result.metadata["insertion"]["fraction"], suggested_points=len(ring),
                    **{k: checks[k] for k in ("surface_stages", "post_process_dev_mm", "hugging", "components",
                                              "min_gap_mm", "min_thickness_mm", "decimation", "thin_opening")})


if __name__ == "__main__":
    import argparse
    import ivn

    parser = argparse.ArgumentParser(description="V2-08 local sample checks using PythonSlicer")
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--manual", action="store_true", help="Supply the pose rim as an explicit edit")
    parser.add_argument("--stock", action="store_true", help="Control run without decimation or hugging")
    parser.add_argument("--cases", nargs="+", choices=("real_lower", "real_upper"),
                        default=["real_lower", "real_upper"])
    options = parser.parse_args()
    print(ivn.__file__, flush=True)
    failed = False
    for key in options.cases:
        try:
            print(key, bench_real_guide(key, spacing_mm=options.spacing, manual=options.manual,
                                        postprocess=not options.stock), flush=True)
        except gp.GuidePipelineError as error:
            failed = True
            print(key, "BLOCKED", str(error), flush=True)
    raise SystemExit(int(failed))


# The standalone Slicer interpreter does not ship with pytest.
import pytest
from tests.test_guide_pipeline import guide_inputs  # noqa: F401
from tests.test_mesh_offset import box, icosphere


def _pose(seed):
    t = np.eye(4)
    if seed:
        t[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        t[:3, 3] = np.random.default_rng(seed).uniform(-150, 150, 3)
    assert_rigid(t)
    return t[:3, :3].T, t[:3, 3]


@pytest.mark.parametrize("seed", range(7))
def test_last_kept_pairs_vs_second_bsr_cursor(seed):
    r, shift = _pose(seed)
    p = np.zeros((4, 3))
    p[:, 0] = [0., .30, .31, .62]
    vectors = np.array([[1., 0, 0], [0., 1, 0], [0., 0, 1], [1., 2, 3]])
    result = filter_margin_pairs(p @ r + shift, vectors @ r)
    ids = [0, 2, 3]
    np.testing.assert_array_equal(result.point_ids, ids)
    np.testing.assert_array_equal(result.bsr_vector_ids, [0, 1, 2])
    np.testing.assert_allclose((result.points - shift) @ r.T, p[ids], atol=1e-12)
    np.testing.assert_allclose(result.vectors @ r.T, vectors[ids], atol=1e-12)


def test_spacing_rounds_square_in_float32_and_never_forces_tail():
    limit = float(np.float32(.3) * np.float32(.3))
    assert limit == 0.09000000357627869
    p = np.zeros((5, 3))
    p[:, 0] = [0., .3, np.nextafter(np.sqrt(limit), 0.), np.nextafter(np.sqrt(limit), 1.), .4]
    assert filter_margin_pairs(p, p).point_ids.tolist() == [0, 3]
    assert filter_margin_pairs(p[:2], p[:2]).point_ids.tolist() == [0, 1]
    with pytest.raises(MarginLineError):
        filter_margin_pairs(p, p[:-1])


def _curve():
    x = np.array([-6.5, -3., 0., 3., 6.5])
    b = np.column_stack((x, np.full_like(x, 5.5), np.zeros_like(x)))
    l = np.column_stack((x, np.full_like(x, -4.5), np.zeros_like(x)))
    return GingivalCurve([18, 17, 16, 15, 14], b, l, 16, 2, 2, 1., 2.)


@pytest.mark.parametrize("seed", [0, 3, 11])
@pytest.mark.parametrize("fd,site,expected", [
    ([18, 17, 16, 15, 14], 18, [18, 17, 16]),
    ([34, 35, 36, 37, 38], 38, [36, 37, 38]),
    ([18, 17, 16, 15, 14], 16, [17, 16, 15, 14]),
    ([34, 35, 36, 37, 38], 36, [34, 35, 36, 37]),
    ([12, 11, 21, 22, 23], 21, [12, 11, 21, 22]),
])
def test_terminal_and_asymmetric_gingival_extensions(seed, fd, site, expected):
    r, shift = _pose(seed)
    c = _curve()
    c = replace(c, site_fdi=site, fdi=fd, distal_teeth=1, buccal_lps=c.buccal_lps @ r + shift,
                lingual_lps=c.lingual_lps @ r + shift)
    ring, meta = suggest_guide_curve(c, insertion_direction=r[2])
    assert meta["selected_fdi"] == expected and meta["status"] == "ESTIMATED"
    x = _curve().buccal_lps[[fd.index(i) for i in expected], 0]
    actual = (ring - shift) @ r.T
    np.testing.assert_allclose(actual[:, 0], np.r_[x, x[::-1]], atol=1e-12)
    np.testing.assert_allclose(actual[:, 1], np.repeat([6.5, -6.5], len(expected)), atol=1e-12)
    np.testing.assert_allclose(actual[:, 2], 0., atol=1e-12)


def test_curve_pairs_keep_local_direction_before_smoothing():
    c = _curve()
    b = np.array([[0., 3, 0], [.3, 3, 0], [.31, 3, 0], [.62, 3, 0]])
    l = b.copy()
    l[:, 1] = -3.
    l[2, 0] += .004
    c = replace(c, buccal_lps=b, lingual_lps=l, fdi=[18, 17, 16, 15], smoothing=.5)
    ring, info = suggest_guide_curve(c, insertion_direction=[0, 0, 1])
    assert info["buccal_ids"] == [0, 2, 3]
    d = b[2] - l[2]
    expected = b[2] + d / np.linalg.norm(d)
    np.testing.assert_allclose(ring[1], .5 * expected + .25 * (ring[0] + ring[2]))


@pytest.mark.parametrize("n", [101, 102, 103, 104, 126])
def test_dense_open_flanks_preserve_end_caps_and_vector_ids(n):
    x = np.arange(n) * .1
    b = np.c_[x, np.full(n, 5.), 0 * x]
    l = np.c_[x * 1.01, np.full(n, -5.), 0 * x]
    d = (b - l) / np.linalg.norm(b - l, axis=1)[:, None]
    curve = GingivalCurve([16] * n, b, l, 16, 0, 0, 1., 2.)
    ring, info = suggest_guide_curve(curve, insertion_direction=[0, 0, 1])
    outer, inner = info["buccal_ids"], info["lingual_ids"]
    for points, ids in ((b, outer), (l, inner)):
        assert ids[0] == 0 and ids[-1] == n - 1
        assert np.all(np.linalg.norm(np.diff(points[ids], axis=0), axis=1) > .3)
    expected = np.vstack(((b + d)[outer], (l - 2 * d)[inner[::-1]]))
    np.testing.assert_allclose(ring, expected, atol=1e-12)


@pytest.mark.parametrize("change", [
    dict(site_fdi=13), dict(fdi=[18, 17, 16, 15, 35]), dict(fdi=[18, 16, 17, 15, 14]),
    dict(mesial_teeth=True), dict(distal_teeth=-1), dict(buccal_margin_mm=np.inf),
    dict(lingual_margin_mm=-1.), dict(smoothing=np.nan), dict(mesial_teeth=0, distal_teeth=0),
    dict(buccal_lps=_curve().buccal_lps[:-1]),
])
def test_bad_landmarks_never_inferred(change):
    with pytest.raises(GuideBodyError):
        suggest_guide_curve(replace(_curve(), **change), insertion_direction=[0., 0., 1.])


def test_self_intersection_outside_selection_is_not_hidden_by_crop():
    c = _curve()
    c.buccal_lps[0, 1] = -6.
    with pytest.raises(GuideBodyError):
        suggest_guide_curve(replace(c, distal_teeth=1), insertion_direction=[0, 0, 1])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_even_in_discarded_samples(bad):
    p = np.zeros((3, 3))
    v = p.copy()
    v[1, 0] = bad
    for args in ((p, v), (v, p)):
        with pytest.raises(MarginLineError):
            filter_margin_pairs(*args)
    c = _curve()
    c.buccal_lps[0, 2] = bad
    with pytest.raises(GuideBodyError):
        suggest_guide_curve(c, insertion_direction=[0, 0, 1])
    x, f = box([1, 1, 1])
    x[-1, 0] = bad
    with pytest.raises(insertion.InsertionError):
        insertion.check_prepared_surface((x, f))
    with pytest.raises(MeshOpsError):
        component_face_report(x, f)
    with pytest.raises(GuideBodyError):
        drop_thin_islands(np.full((3, 3, 3), bad), .5)


def test_manual_override_preserved_and_invalid_edits_never_fall_back(guide_inputs):
    v, f, _, options = guide_inputs
    manual = options.pop("footprint_points_lps")
    manual[0, 0] += .05
    options.update(gingival_curve=_curve(), prepare_only=True)
    for bad in (manual[[0, 2, 1, 3]], np.insert(manual, 1, manual[0], axis=0),
                np.insert(manual, 1, manual[1] + [1., 0., 0.], axis=0), []):
        with pytest.raises(gp.GuidePipelineError):
            gp.run_guide_pipeline(v, f, footprint_points_lps=bad, **options)
    closed = np.vstack((manual, manual[:1]))
    saved = closed.copy()
    prepared = gp.run_guide_pipeline(v, f, footprint_points_lps=closed, **options)
    np.testing.assert_array_equal(closed, saved)
    np.testing.assert_array_equal(prepared.metadata["footprint_points_lps"], manual)
    assert prepared.metadata["guide_curve"]["source"] == "explicit"
    assert not options["output_dir"].exists()


def test_gingiva_to_blockout_to_decimation_and_hug(guide_inputs):
    v, f, _, options = guide_inputs
    options.pop("footprint_points_lps")
    params = replace(bsr_observed_hug_params(1 / .35, 1.5, .4), reach_mm=.405, max_iterations=2)
    hug = Hugger(params, require_converged=False)
    result = gp.run_guide_pipeline(v, f, gingival_curve=_curve(), prepare_only=True,
                                   decimate=gp.DecimateSpec(.98, .0001), hugging=hug, **options)
    assert result.metadata["guide_curve"]["selected_fdi"] == [18, 17, 16, 15, 14]
    stages = result.metadata["surface_stages"]
    assert list(stages) == ["block_out", "decimate", "hug"]
    assert stages["decimate"]["faces"] < stages["block_out"]["faces"]
    assert result.metadata["components"]["n_components"] == 1
    for stage in stages.values():
        assert stage["self_intersections"] == stage["stl_self_intersections"] == 0
        assert .4 - np.sqrt(3) * .35 / 2 <= stage["min_blockout_gap_mm"] <= .41
    assert hug.last.n_pulled_last > 0 and np.isfinite(hug.last.rms_gap_mm)
    assert result.metadata["hugging"]["rms_gap_mm"] == hug.last.rms_gap_mm


@pytest.mark.parametrize("seed", [0, 4, 11])
@pytest.mark.parametrize("height", [0., 1.e-9, 1.])
def test_fan_separated_only_at_common_corner(seed, height):
    # The first sector lies in x <= 0. The other has x > 0 except at
    # the origin. Tiny z perturbations can confuse plane clipping.
    r, shift = _pose(seed)
    v = np.array([[0., 0., 0.], [0., .05, -.5], [-.1, -.45, .5],
                  [.15, .45, 5.], [.45, -.25, 3.]])
    v[:, 2] *= height
    f = np.array([[0, 1, 2], [0, 3, 4]])
    assert _brush_intersection_count(v @ r + shift, f) == 0


@pytest.mark.parametrize("seed", [0, 4, 11, 57, 83])
@pytest.mark.parametrize("height", [0., 1.e-8, 1.])
def test_common_corner_never_excuses_overlap_or_piercing(seed, height):
    # The segment from the shared origin to (0.5, 0.5, 0) belongs
    # to both triangles for every height, including coplanar overlap.
    r, shift = _pose(seed)
    v = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.],
                  [.25, .75, height], [.75, .25, -height]])
    f = np.array([[1, 0, 2], [3, 4, 0]])
    assert _brush_intersection_count(v @ r + shift, f, query=[1]) == 1


def test_shared_edge_is_allowed_only_without_overlap():
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [.5, -1., 0.]])
    f = np.array([[0, 1, 2], [1, 0, 3]])
    assert _brush_intersection_count(v, f) == 0
    v[3, 1] = .25
    assert _brush_intersection_count(v, f) == 1


@pytest.mark.parametrize("fraction", [.5, .25])
def test_repeated_collapses_keep_locked_cap_and_stl_topology(fraction):
    v, f = icosphere(10., 4)
    protected = v[:, 2] > 9.
    locks = _collapse_locks(v, f, protected)
    out = decimate_quadric(v, f, keep_fraction=fraction, max_error_mm=.5,
                           protected_vertices=np.flatnonzero(locks), preserve_stl=True)
    assert out.stopped_by == "target" and out.faces_after == fraction * len(f)
    assert out.euler == 2 and out.max_collapse_error_mm <= .5
    assert set(map(tuple, v[protected])) <= set(map(tuple, out.vertices))
    report = insertion.check_prepared_surface((out.vertices, out.faces))
    assert report["self_intersections"] == report["stl_self_intersections"] == 0


@pytest.mark.parametrize("seed", [0, 7])
def test_closed_mesh_after_valid_undercut_map_can_still_cross(seed):
    v, f = icosphere(2., 2)
    r, shift = _pose(seed)
    v = v @ r + shift
    under = insertion.undercut_map((v, f), r[2], .001)
    assert under.is_undercut.any() and not under.is_undercut.all()
    assert insertion.check_prepared_surface((v, f))["self_intersections"] == 0
    crossed = v.copy()
    crossed[0] = shift - 1.3 * (v[0] - shift)
    rep = mesh_topology_report(crossed, f)
    assert rep.is_closed_manifold and rep.n_components == 1 and rep.signed_volume > 0
    with pytest.raises(insertion.InsertionError, match="tự cắt"):
        insertion.check_prepared_surface((crossed, f))
    with pytest.raises(insertion.InsertionError):
        insertion.check_prepared_surface((v, f[:-1]))
    with pytest.raises(insertion.InsertionError, match="gập"):
        insertion.check_prepared_surface((v, f), previous_vertices=crossed)


@pytest.mark.parametrize("seed", [0, 9])
@pytest.mark.parametrize("angle", [45., 60., 89., 90., 2 * np.degrees(np.arctan(1.1)), 100.])
def test_concave_fold_and_rim_locked_and_inner_plane_gap_remeasured(seed, angle):
    r, shift = _pose(seed)
    x, y = np.mgrid[-12:13, -8:9]
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    f = np.vstack([np.stack([i, i+17, i+18], 1), np.stack([i, i+18, i+1], 1)])
    x, y = x.ravel(), y.ravel()
    slope = np.tan(np.radians(angle / 2))
    surface = np.column_stack((x, y, np.abs(x) * slope))
    v = (surface + [0., 0., .7]) @ r + shift
    target = surface @ r + shift
    rim = (np.abs(x) == 12) | (np.abs(y) == 8)
    locked = (x == 0) | rim
    np.testing.assert_array_equal(surface_feature_locks(v, f), locked if angle >= 90 else rim)
    np.testing.assert_array_equal(surface_feature_locks(v, f, crease_angle_deg=45.), locked)
    params = replace(bsr_observed_hug_params(4., 3., .2), crease_angle_deg=45.)
    result = hug_mesh(v, f[:, ::-1], target, f, params=params, locked=np.zeros(len(v), bool))
    np.testing.assert_array_equal(result.vertices[locked], v[locked])
    local = (result.vertices - shift) @ r.T
    gap = (local[:, 2] - slope * np.abs(local[:, 0])) / np.hypot(1., slope)
    np.testing.assert_allclose(gap[(np.abs(x) == 6) & (np.abs(y) < 3)], .2, atol=.02)
    assert result.initial_rms_gap_mm == pytest.approx(.7 / np.hypot(1., slope))
    assert abs(result.rms_gap_mm - .2) < abs(result.initial_rms_gap_mm - .2)
    with pytest.raises(HuggingError):
        hug_mesh(v, f, target, f.astype(float), params=params, locked=locked)


@pytest.mark.parametrize("angle", [0., -1., 91., np.inf, np.nan, True])
def test_invalid_crease_angle_rejected(angle):
    with pytest.raises(HuggingError):
        replace(bsr_observed_hug_params(4., 3., .2), crease_angle_deg=angle)


@pytest.mark.parametrize("seed", [0, 4])
def test_face_counts_preserve_ties_and_small_protected_piece(seed):
    v, f = box([1., 1., 1.])
    r, shift = _pose(seed)
    both = np.vstack((v, v + [3., 0., 0.])) @ r + shift
    faces = np.vstack((f, f + len(v)))
    equal = component_face_report(both, faces)
    assert equal["face_counts"] == [12, 12] and equal["largest_ids"] == [0, 1]
    assert equal["below_cutoff_ids"] == [] and equal["removed_by_face_count"] == 0
    large, tris = icosphere(2., 1)
    small = v * .04 + [2.05, 0., 0.]
    vertices = np.vstack((large, small)) @ r + shift
    before = vertices.copy()
    rep = component_face_report(vertices, np.vstack((tris, f + len(large))),
                                protected=np.arange(len(vertices)) >= len(large))
    assert rep["n_components"] == 2 and rep["face_counts"] == [80, 12]
    assert rep["protected_ids"] == rep["below_cutoff_ids"] == [1]
    assert rep["removed_by_face_count"] == 0
    np.testing.assert_array_equal(before, vertices)


def test_thin_filter_uses_depth_and_protects_sleeve_and_air():
    x, y, z = np.mgrid[-8:9, -6:7, -6:7]
    field = np.sqrt(x*x + y*y + z*z) - 5.
    field[0, 6, 6] = field[-1, 6, 6] = -.2
    field[8, 6, 6] = .1
    protected = np.zeros_like(field, bool)
    protected[0, 6, 6] = protected[8, 6, 6] = True
    out, info = drop_thin_islands(field, 1., protected=protected)
    assert (info["components_before"], info["components_after"]) == (3, 2)
    assert info["islands_removed"] == info["protected_islands"] == 1
    assert out[-1, 6, 6] > 0 and field[-1, 6, 6] < 0
    np.testing.assert_array_equal(out[protected], field[protected])
    equal = np.full_like(field, 1.)
    equal[2, 2, 2] = equal[4, 4, 4] = -.1
    kept, info = drop_thin_islands(equal, 1.)
    assert info["components_after"] == 2
    np.testing.assert_array_equal(kept, equal)


def test_blocked_body_rejects_fold_introduced_by_final_hook(guide_inputs):
    v, f, _, options = guide_inputs
    calls = []

    def fold(points, faces, ctx):
        assert not ctx.protected.all()
        a, b, c = faces[~ctx.protected[faces].any(axis=1)][0]
        # Reverse a single triangle without changing its indices or its area.
        points[a] = points[b] + points[c] - points[a]
        calls.append(True)
        return points

    with pytest.raises(gp.GuidePipelineError, match="hug.*gập"):
        gp.run_guide_pipeline(v, f, hugging=fold, **options)
    assert calls and not options["output_dir"].exists()


def test_float32_stl_collapsed_corner_is_not_an_intersection_free_surface():
    v, f = box((1., 1., 1.))
    v += 100.
    v[0] = v[1] + [0., 0., -1.e-7]
    assert mesh_topology_report(v, f).is_closed_manifold
    with pytest.raises(insertion.InsertionError, match="STL"):
        insertion.check_prepared_surface((v, f))
