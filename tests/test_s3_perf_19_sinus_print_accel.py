"""Regression, parity, SE(3), and memory probes for S3-PERF-19 (sinus + print speedup)."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import tracemalloc

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial.transform import Rotation

from ivn import frames, mesh_decimate, print_model as pm, sinus
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.mesh_ops import mesh_topology_report


def _ref_connected_air_fov(
    vol_data: np.ndarray,
    aff: np.ndarray,
    air_mask: np.ndarray,
    *,
    air_threshold: float,
    bone_mask: np.ndarray | None = None,
) -> tuple[str, ...]:
    """Exact full-volume reference matching legacy binary_propagation FOV audit."""
    struct6 = ndimage.generate_binary_structure(3, 1)
    allowed = vol_data <= float(air_threshold)
    if bone_mask is not None:
        allowed &= ~bone_mask
    conn = ndimage.binary_propagation(air_mask, structure=struct6, mask=allowed)
    touched: list[str] = []
    for axis, name in enumerate(("k", "j", "i")):
        view = np.moveaxis(conn, axis, 0)
        if bool(view[0].any()):
            touched.append(f"{name}_min")
        if bool(view[-1].any()):
            touched.append(f"{name}_max")
    return tuple(touched)


def _se3_pose(seed: int) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    if seed:
        t[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        t[:3, 3] = [1000.0, -1000.0, 1000.0]
    frames.assert_rigid(t)
    return t


@pytest.mark.parametrize(
    "exit_face",
    ["none", "k_min", "k_max", "j_min", "j_max", "i_min", "i_max", "all"],
)
def test_sinus_tile_bfs_matches_full_volume_reference(exit_face: str) -> None:
    """Multi-tile (>64^3) exact 6-connected FOV parity across every single face."""
    shape = (132, 132, 132)
    data = np.full(shape, 800, dtype=np.int16)
    air = np.zeros(shape, dtype=bool)
    bone = np.zeros(shape, dtype=bool)
    # Interior cavity spanning across the k=64, j=64, i=64 tile boundaries.
    data[56:72, 56:72, 56:72] = -900
    air[60:68, 60:68, 60:68] = True
    # Bone shell block placed adjacent to one corner (still allows selected tunnel).
    bone[55:73, 55:56, 55:73] = True
    if exit_face == "k_min":
        data[0:58, 63:65, 63:65] = -900
    elif exit_face == "k_max":
        data[70:132, 63:65, 63:65] = -900
    elif exit_face == "j_min":
        bone[55:73, 55:56, 55:73] = False
        data[63:65, 0:58, 63:65] = -900
    elif exit_face == "j_max":
        data[63:65, 70:132, 63:65] = -900
    elif exit_face == "i_min":
        data[63:65, 63:65, 0:58] = -900
    elif exit_face == "i_max":
        data[63:65, 63:65, 70:132] = -900
    elif exit_face == "all":
        bone[:] = False
        data[0:58, 63:65, 63:65] = -900
        data[70:132, 63:65, 63:65] = -900
        data[63:65, 0:58, 63:65] = -900
        data[63:65, 70:132, 63:65] = -900
        data[63:65, 63:65, 0:58] = -900
        data[63:65, 63:65, 70:132] = -900

    aff = np.diag([0.4, 0.4, 0.4, 1.0])
    got = sinus._audit_connected_air_fov(
        data, aff, air, air_threshold=-400.0, bone_mask=bone,
        initial_bounds_kji=((60, 68), (60, 68), (60, 68)),
    )
    ref = _ref_connected_air_fov(data, aff, air, air_threshold=-400.0, bone_mask=bone)
    assert got.touched_faces == ref
    assert got.truncated == (exit_face != "none")


def test_sinus_tile_bfs_snake_tunnel_across_tiles_and_float_nan() -> None:
    """1-voxel serpentine tunnel across 3 tile layers + fail-closed float NaN check."""
    shape = (140, 140, 140)
    data = np.full(shape, 500, dtype=np.int16)
    air = np.zeros(shape, dtype=bool)
    air[10:14, 10:14, 10:14] = True
    data[10:14, 10:14, 10:14] = -900
    # Serpentine 1-voxel tunnel: +i -> +j -> +k -> -i -> i_max
    data[12, 12, 13:120] = -900
    data[12, 12:120, 119] = -900
    data[12:120, 119, 119] = -900
    data[119, 119, 40:120] = -900
    data[119, 119:140, 40] = -900
    aff = np.diag([0.35, 0.35, 0.35, 1.0])
    got = sinus._audit_connected_air_fov(data, aff, air, air_threshold=-400.0)
    ref = _ref_connected_air_fov(data, aff, air, air_threshold=-400.0)
    assert got.touched_faces == ref == ("j_max",)

    # Seed overlapping bone_mask still acts as an active seed (matches SciPy binary_propagation).
    bone_block = np.zeros(shape, dtype=bool)
    bone_block[10:14, 10:14, 10:14] = True
    got_seed_overlap = sinus._audit_connected_air_fov(
        data, aff, air, air_threshold=-400.0, bone_mask=bone_block,
    )
    ref_seed_overlap = _ref_connected_air_fov(
        data, aff, air, air_threshold=-400.0, bone_mask=bone_block,
    )
    assert got_seed_overlap.touched_faces == ref_seed_overlap == ("j_max",)

    # Non-seed bone voxel blocking the corridor MUST halt propagation.
    bone_wall = np.zeros(shape, dtype=bool)
    bone_wall[12, 12, 14] = True
    got_blocked = sinus._audit_connected_air_fov(
        data, aff, air, air_threshold=-400.0, bone_mask=bone_wall,
    )
    ref_blocked = _ref_connected_air_fov(
        data, aff, air, air_threshold=-400.0, bone_mask=bone_wall,
    )
    assert got_blocked.touched_faces == ref_blocked == ()

    # Float NaN in a reached tile MUST fail closed with SinusError.
    fdata = data.astype(np.float32)
    fdata[119, 119, 45] = np.nan
    with pytest.raises(sinus.SinusError, match="non-finite"):
        sinus._audit_connected_air_fov(fdata, aff, air, air_threshold=-400.0)


def test_sinus_fov_bone_overlap_seed_bridge() -> None:
    """P1-1(a): air seed face overlapping bone_mask still bridges to corridor reaching i_min."""
    shape = (32, 32, 96)
    data = np.full(shape, 700, dtype=np.int16)
    air = np.zeros(shape, dtype=bool)
    bone = np.zeros(shape, dtype=bool)
    # Seed sits across the i=64 tile boundary; its i=63 face overlaps bone_mask and is the only
    # bridge into the air corridor running from i=62 straight to i_min (i=0).
    air[14:18, 14:18, 63:67] = True
    data[14:18, 14:18, 63:67] = -900
    bone[14:18, 14:18, 63] = True
    data[15, 15, 0:63] = -900
    aff = np.diag([0.5, 0.5, 0.5, 1.0])

    got = sinus._audit_connected_air_fov(data, aff, air, air_threshold=-400.0, bone_mask=bone)
    ref = _ref_connected_air_fov(data, aff, air, air_threshold=-400.0, bone_mask=bone)
    assert got.touched_faces == ref == ("i_min",)

    # Stale/partial initial_bounds_kji omitting an air_mask voxel must still see all seeds.
    air[16, 16, 20] = True
    data[16:32, 16, 20] = -900
    got_partial = sinus._audit_connected_air_fov(
        data, aff, air, air_threshold=-400.0, bone_mask=bone,
        initial_bounds_kji=((14, 18), (14, 18), (64, 67)),
    )
    ref_partial = _ref_connected_air_fov(data, aff, air, air_threshold=-400.0, bone_mask=bone)
    assert got_partial.touched_faces == ref_partial == ("k_max", "i_min")


def test_sinus_fov_above_threshold_seed_bridge() -> None:
    """P1-1(b): air seed voxel at -200 HU (above air_threshold=-400) still bridges to i_min."""
    shape = (32, 32, 80)
    data = np.full(shape, 700, dtype=np.int16)
    air = np.zeros(shape, dtype=bool)
    air[14:18, 14:18, 62:66] = True
    data[14:18, 14:18, 62:66] = -200  # above -400 threshold
    data[15, 15, 0:62] = -900
    aff = np.diag([0.5, 0.5, 0.5, 1.0])

    got = sinus._audit_connected_air_fov(data, aff, air, air_threshold=-400.0)
    ref = _ref_connected_air_fov(data, aff, air, air_threshold=-400.0)
    assert got.touched_faces == ref == ("i_min",)


def test_residual_bone_height_floor_bone_side_fov_truncated() -> None:
    """P1-1(c): 1-voxel floor_bone_side mask overlapping partial-volume cortical floor detects k_max."""
    shape = (40, 32, 32)
    # Surrounding tissue sits strictly above the 300 HU partial-volume cortical floor seed
    # so only the -900 HU sinus lumen reaching k_max connects through floor_bone_side.
    data = np.full(shape, 400, dtype=np.int16)
    bone = np.zeros(shape, dtype=bool)
    floor_bone_side = np.zeros(shape, dtype=bool)

    # Bulk bone slab k=8..19 at 1000 HU; cortical sinus floor slice k=20 at partial-volume 300 HU.
    data[8:20, 8:24, 8:24] = 1000
    data[20, 8:24, 8:24] = 300
    bone[8:21, 8:24, 8:24] = True
    # Sinus air above cortical floor reaches k_max FOV face.
    data[21:40, 8:24, 8:24] = -900
    # Documented 1-voxel floor_bone_side mask overlaps the cortical bone exit slice k=20.
    floor_bone_side[20, 10:22, 10:22] = True

    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    vol = Volume(data, aff, (0.5, 0.5, 0.5), "FLOOR-BONE-SIDE-FOV")
    rbh = sinus.residual_bone_height(
        LabelMap(bone, aff),
        LabelMap(floor_bone_side, aff),
        vol,
        site_lps=(8.25, 8.25, 2.0),
        axis_lps=(0.0, 0.0, 1.0),
        error_budget_mm=0.5,
    )
    assert rbh.provenance["truncated_sinus"] is True
    assert rbh.provenance["sinus_fov_faces"] == ("k_max",)
    assert rbh.provenance["ray_has_certified_bone_cell"] is False
    assert rbh.rbh_lower_bound_mm is None
    assert rbh.provenance["rbh_status"] == sinus.RBH_STATUS_UNKNOWN
    rm = rbh.provenance["sinus_readiness_metrics"]
    assert rm["blocker_code"] == "SINUS_FOV_TRUNCATED"


def test_sinus_tile_bfs_randomized_percolation_fuzz() -> None:
    """P1-1(d): 60-case sparse percolation fuzz with bone overlapping the seed shell."""
    rng = np.random.default_rng(20261220)
    struct6 = ndimage.generate_binary_structure(3, 1)
    aff = np.diag([0.4, 0.4, 0.4, 1.0])
    diffs: list[tuple[int, tuple[str, ...], tuple[str, ...]]] = []

    for case_idx in range(60):
        # First 45 cases: fast 32^3 single-tile; last 15 cases: 70^3 multi-tile crossing 64 boundary.
        if case_idx < 45:
            shape = (32, 32, 32)
            c0, c1 = 12, 18
        else:
            shape = (70, 70, 70)
            c0, c1 = 61, 67  # straddles tile boundary at index 64 on all 3 axes

        p_air = float(rng.uniform(0.18, 0.36))
        p_bone = float(rng.uniform(0.08, 0.35))
        data = np.where(rng.random(shape) < p_air, np.int16(-850), np.int16(650))
        bone = rng.random(shape) < p_bone
        air = np.zeros(shape, dtype=bool)
        # Seed shell with a mix of normal air, above-threshold HU, and bone_mask overlap.
        air[c0:c1, c0:c1, c0:c1] = rng.random((c1 - c0, c1 - c0, c1 - c0)) < 0.45
        if not air.any():
            air[c0 + 2, c0 + 2, c0 + 2] = True
        # Force bone overlap & above-threshold intensity on part of the seed shell.
        shell_ov = rng.random((c1 - c0, c1 - c0, c1 - c0)) < 0.5
        bone[c0:c1, c0:c1, c0:c1] |= air[c0:c1, c0:c1, c0:c1] & shell_ov
        hi_ov = rng.random((c1 - c0, c1 - c0, c1 - c0)) < 0.4
        data[c0:c1, c0:c1, c0:c1] = np.where(
            air[c0:c1, c0:c1, c0:c1] & hi_ov, np.int16(-150), data[c0:c1, c0:c1, c0:c1]
        )

        # Ensure bone_mask passed to _audit_connected_air_fov never triggers base_fov truncation.
        if case_idx % 2 == 0:
            got = sinus._audit_connected_air_fov(
                data, aff, air, air_threshold=-400.0, bone_mask=bone,
                initial_bounds_kji=((c0, c1), (c0, c1), (c0, c1)),
            )
            allowed = (data <= -400.0) & (~bone)
        else:
            got = sinus._audit_connected_air_fov(data, aff, air, air_threshold=-400.0)
            allowed = data <= -400.0

        conn = ndimage.binary_propagation(air, structure=struct6, mask=allowed)
        ref_list: list[str] = []
        for axis, name in enumerate(("k", "j", "i")):
            view = np.moveaxis(conn, axis, 0)
            if bool(view[0].any()):
                ref_list.append(f"{name}_min")
            if bool(view[-1].any()):
                ref_list.append(f"{name}_max")
        ref = tuple(ref_list)
        if got.touched_faces != ref:
            diffs.append((case_idx, got.touched_faces, ref))

    assert diffs == [], f"tile BFS mismatch vs binary_propagation: {diffs}"


def test_sinus_600_cubed_interior_memory_budget() -> None:
    """Tile BFS on an interior sinus in a 600^3 CBCT stays well below 50 MiB traced peak."""
    shape = (600, 600, 600)
    data = np.full(shape, 700, dtype=np.int16)
    air = np.zeros(shape, dtype=bool)
    data[290:310, 290:310, 290:310] = -900
    air[295:305, 295:305, 295:305] = True
    aff = np.diag([0.35, 0.35, 0.35, 1.0])
    tracemalloc.start()
    try:
        got = sinus._audit_connected_air_fov(
            data, aff, air, air_threshold=-400.0,
            initial_bounds_kji=((295, 305), (295, 305), (295, 305)),
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert not got.truncated
    assert peak < 50 * 1024 * 1024


@pytest.mark.parametrize("seed", [0, 17, 93])
def test_sinus_se3_1000mm_invariance(seed: int) -> None:
    """segment_sinus_roi + residual_bone_height stay invariant under SE(3) +1000 mm."""
    data = np.full((64, 64, 64), 100, dtype=np.int16)
    # Bone slab at k=16..24, air cavity above at k=25..44 (completely interior)
    data[16:25, 14:50, 14:50] = 900
    data[25:45, 18:46, 18:46] = -900
    t = _se3_pose(seed)
    aff_base = np.diag([0.5, 0.5, 0.5, 1.0])
    aff = t @ aff_base
    vol = Volume(data, aff, (0.5, 0.5, 0.5), f"SE3-{seed}")
    vol_b = Volume(data, aff_base, (0.5, 0.5, 0.5), "BASE")
    corners_b = np.array([
        [x, y, z] for x in (6.0, 26.0) for y in (6.0, 26.0) for z in (6.0, 26.0)
    ])
    corners = frames.apply(t, corners_b)
    if seed == 0:
        roi = ((6.0, 6.0, 6.0), (26.0, 26.0, 26.0))
        seg = sinus.segment_sinus_roi(vol, roi, bone_threshold=600.0, air_threshold=-400.0)
        assert not seg.provenance["truncated_sinus"]
        rbh = sinus.residual_bone_height(
            LabelMap(seg.bone_mask, seg.affine),
            LabelMap(seg.air_mask, seg.affine),
            vol,
            site_lps=(16.0, 16.0, 7.0),
            axis_lps=(0.0, 0.0, 1.0),
            error_budget_mm=0.5,
        )
        assert rbh.rbh_mm == pytest.approx(4.5, abs=1e-12)
        assert rbh.rbh_lower_bound_mm is None
        assert rbh.provenance["rbh_status"] == sinus.RBH_STATUS_UNKNOWN
        assert rbh.provenance["sinus_fov_faces"] == ()
    else:
        # Directly verify RBH + FOV audit + readiness metrics under full 3D rotation + 1000 mm translation.
        bone = np.zeros_like(data, dtype=bool)
        air = np.zeros_like(data, dtype=bool)
        bone[16:25, 14:50, 14:50] = True
        air[25:45, 18:46, 18:46] = True
        site_b = np.array([16.0, 16.0, 7.0])
        axis_b = np.array([0.0, 0.0, 1.0])
        rbh_b = sinus.residual_bone_height(
            LabelMap(bone, aff_base), LabelMap(air, aff_base), vol_b,
            site_lps=tuple(site_b), axis_lps=tuple(axis_b), error_budget_mm=0.5,
        )
        site_t = frames.apply(t, site_b[None, :])[0]
        axis_t = t[:3, :3] @ axis_b
        rbh_t = sinus.residual_bone_height(
            LabelMap(bone, aff), LabelMap(air, aff), vol,
            site_lps=tuple(site_t), axis_lps=tuple(axis_t), error_budget_mm=0.5,
        )
        assert math.isclose(rbh_t.rbh_mm, rbh_b.rbh_mm, abs_tol=1e-12)
        assert rbh_t.rbh_lower_bound_mm == rbh_b.rbh_lower_bound_mm
        assert rbh_t.provenance["rbh_status"] == rbh_b.provenance["rbh_status"] == sinus.RBH_STATUS_UNKNOWN
        assert rbh_t.provenance["sinus_fov_faces"] == rbh_b.provenance["sinus_fov_faces"] == ()
        rm_b = sinus.sinus_readiness_metrics(
            vol_b, bone_mask=LabelMap(bone, aff_base),
            sinus_floor_or_cavity_mask=LabelMap(air, aff_base), rbh_result=rbh_b,
        )
        rm_t = sinus.sinus_readiness_metrics(
            vol, bone_mask=LabelMap(bone, aff),
            sinus_floor_or_cavity_mask=LabelMap(air, aff), rbh_result=rbh_t,
        )
        assert rm_t.truncated_sinus == rm_b.truncated_sinus is False
        assert rm_t.blocker_code == rm_b.blocker_code
        assert rm_t.bone_voxel_count == rm_b.bone_voxel_count
        assert rm_t.sinus_voxel_count == rm_b.sinus_voxel_count
    assert np.all(np.isfinite(corners))


def _icosphere_like_grid(n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Closed genus-0 bumpy sphere (UV grid with poles) with exact outward normals."""
    u = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    v = np.linspace(0.0, math.pi, n + 1)[1:-1]
    verts = [[0.0, 0.0, 5.0], [0.0, 0.0, -5.0]]
    for th in v:
        st, ct = math.sin(th), math.cos(th)
        for ph in u:
            r = 5.0 + 0.4 * math.sin(3.0 * ph) * st
            verts.append([r * st * math.cos(ph), r * st * math.sin(ph), r * ct])
    faces = []
    # Top cap
    for j in range(n):
        j2 = (j + 1) % n
        faces.append([0, 2 + j, 2 + j2])
    # Middle bands
    for i in range(len(v) - 1):
        r0 = 2 + i * n
        r1 = r0 + n
        for j in range(n):
            j2 = (j + 1) % n
            faces.append([r0 + j, r1 + j, r1 + j2])
            faces.append([r0 + j, r1 + j2, r0 + j2])
    # Bottom cap
    rl = 2 + (len(v) - 1) * n
    for j in range(n):
        j2 = (j + 1) % n
        faces.append([1, rl + j2, rl + j])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


@pytest.mark.parametrize("seed", [0, 31, 107])
@pytest.mark.parametrize("preserve_stl", [False, True])
def test_decimate_quadric_se3_and_protected_bits(seed: int, preserve_stl: bool) -> None:
    """Fast flat-list decimate_quadric preserves topology, protected bits, and SE(3) volume."""
    v0, f0 = _icosphere_like_grid(14)
    t = _se3_pose(seed)
    v = frames.apply(t, v0)
    prot = np.array([0, 1, 5, 10], dtype=np.int64)
    res_base = mesh_decimate.decimate_quadric(
        v0, f0, keep_fraction=0.75, max_error_mm=0.25,
        protected_vertices=prot, preserve_stl=preserve_stl, pre_boolean_min_cosine=0.2,
    )
    res = mesh_decimate.decimate_quadric(
        v, f0, keep_fraction=0.75, max_error_mm=0.25,
        protected_vertices=prot, preserve_stl=preserve_stl, pre_boolean_min_cosine=0.2,
    )
    topo = mesh_topology_report(res.vertices, res.faces)
    assert topo.is_closed_manifold and topo.euler_characteristic == 2 and topo.n_components == 1
    assert res.max_collapse_error_mm <= 0.25 + 1e-12
    assert math.isclose(res.volume_mm3, res_base.volume_mm3, rel_tol=1e-6, abs_tol=1e-6)
    # Protected vertices MUST remain bit-for-bit present in out_vertices.
    out_set = {tuple(row.tolist()) for row in res.vertices}
    for pid in prot:
        assert tuple(v[pid].tolist()) in out_set


def test_opus119_p3_2_and_p3_3_guards() -> None:
    """Verify Opus #119 P3-2 docstring note and P3-3 leaf-start monotonicity checks."""
    doc = pm._self_intersections_fast.__doc__ or ""
    assert "n_coplanar_overlaps_candidate" in doc
    assert "native" in doc.lower()
    assert "lower bound" in doc.lower()
    assert "unused by qc" in doc.lower()

    # P3-3 normal sanity across duplicate centroids and small leaf sizes
    rng = np.random.default_rng(7)
    tri_min = rng.uniform(-5.0, 5.0, size=(200, 3))
    tri_max = tri_min + rng.uniform(0.01, 0.5, size=(200, 3))
    cent = 0.5 * (tri_min + tri_max)
    for ls in (1, 2, 16, 32):
        order, bounds, lmin, lmax = pm._build_leaf_clusters(tri_min, tri_max, cent, leaf_size=ls, pad=0.0)
        for idx, (lo, hi) in enumerate(bounds.tolist()):
            sub = order[lo:hi]
            np.testing.assert_array_equal(lmin[idx], tri_min[sub].min(axis=0))
            np.testing.assert_array_equal(lmax[idx], tri_max[sub].max(axis=0))

        order2, bounds2, lx0, lx1, ly0, ly1 = pm._build_2d_leaf_clusters(
            tri_min[:, 0], tri_max[:, 0], tri_min[:, 1], tri_max[:, 1],
            cent[:, 0], cent[:, 1], leaf_size=ls, pad=0.0,
        )
        for idx, (lo, hi) in enumerate(bounds2.tolist()):
            sub = order2[lo:hi]
            assert lx0[idx] == tri_min[sub, 0].min()
            assert lx1[idx] == tri_max[sub, 0].max()
            assert ly0[idx] == tri_min[sub, 1].min()
            assert ly1[idx] == tri_max[sub, 1].max()

    # P3-3 explicit defensive guard fires if ranges are non-monotonic.
    import inspect
    for fn in (pm._build_leaf_clusters, pm._build_2d_leaf_clusters):
        src = inspect.getsource(fn)
        assert "starts[1:] > starts[:-1]" in src
        assert "PrintModelError" in src


def _hollow_box_mesh(outer_half: float = 10.0, inner_half: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned hollow box (outer CCW, inner CW) for exact wall-thickness verification."""
    def cube(h: float, invert: bool) -> tuple[np.ndarray, np.ndarray]:
        vv = np.array([
            [-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0],
            [-h, -h, 2.0 * h], [h, -h, 2.0 * h], [h, h, 2.0 * h], [-h, h, 2.0 * h],
        ], dtype=np.float64)
        ff = np.array([
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ], dtype=np.int64)
        if invert:
            ff = ff[:, [0, 2, 1]]
        return vv, ff

    vo, fo = cube(outer_half, False)
    vi, fi = cube(inner_half, True)
    vi[:, 2] += (outer_half - inner_half)
    return np.vstack([vo, vi]), np.vstack([fo, fi + len(vo)])


@pytest.mark.parametrize("seed", [0, 23, 71])
def test_print_wall_thickness_and_taubin_se3_analytic(seed: int) -> None:
    """Exact wall-thickness + foldover-safe Taubin smoothing under SE(3) +1000 mm."""
    v0, f0 = _hollow_box_mesh(outer_half=10.0, inner_half=8.0)
    t = _se3_pose(seed)
    v = frames.apply(t, v0)
    n_hat = t[:3, :3] @ np.array([0.0, 0.0, 1.0])
    p0 = frames.apply(t, np.array([[0.0, 0.0, 0.0]]))[0]
    qc = pm.evaluate_hollow_print_readiness(
        v, f0,
        build_plate_normal_lps=tuple(n_hat),
        base_plane_point_lps=tuple(p0),
        min_wall_thickness_mm=1.5,
        min_base_contact_area_mm2=50.0,
        max_base_planarity_tol_mm=0.35,
        drain_holes=(),
        min_drain_radius_mm=0.75,
        articulator_mounts=(),
        min_mount_edge_margin_mm=1.0,
        is_hollow=True,
    )
    assert math.isclose(qc.measured_min_wall_thickness_mm, 2.0, abs_tol=1e-12)
    assert qc.wall_thickness_ok is True
    assert qc.base_planarity_ok is True

    # Foldover-safe Taubin smoke + determinism under SE(3)
    vs, fs = _icosphere_like_grid(12)
    vt = frames.apply(t, vs)
    out = pm._taubin_smooth_foldover_safe(vt, fs, iterations=1, lam=0.5, mu=-0.53, fixed_vertices=None)
    assert out.shape == vt.shape and np.all(np.isfinite(out))
    topo = mesh_topology_report(out, fs)
    assert topo.is_closed_manifold and topo.signed_volume > 0.0


def test_real_cases_sinus_and_print_smoke() -> None:
    """Real BlueSky bundle verification (skipped only when IMPLANTVN_DEMO_BUNDLE_DIR unset)."""
    root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    if not root:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not set")
    root_p = Path(root)
    if not (root_p / "real_upper" / "manifest.json").is_file():
        pytest.skip("real_upper bundle missing")

    import sys
    repo = Path(__file__).resolve().parents[1]
    for p in (str(repo / "slicer" / "ImplantVN"), str(repo / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from ImplantVNLib.logic import prosthetic_step, sinus_step
    from ImplantVNLib.logic.implant_edit import estimated_view_pose
    from ImplantVNLib.logic.real_sample import get_real_bundle
    from ImplantVNLib.logic.reg_step import auto_mesh_index
    from slicer_sinus_graft_check import _air_seeds

    # 1. real_upper sinus_run
    bundle = get_real_bundle("real_upper")
    pose = estimated_view_pose(bundle)
    aff = bundle.volume_affine_lps
    vol = Volume(bundle.volume_data, aff, tuple(np.linalg.norm(aff[:3, :3], axis=0)), "real_upper")
    preset = sinus_step.load_sinus_preset(repo / "config" / "presets" / "sinus_bsr_observed.json")
    seed0 = _air_seeds(vol, pose, preset)[0]
    sres = sinus_step.run_sinus_step(vol, seed_lps=seed0, preset=preset, implant=pose)
    assert sres.rbh_status == "UNKNOWN"
    assert sres.segmentation.provenance["truncated_sinus"] is True
    assert sres.segmentation.provenance["sinus_fov_faces"] == (
        "k_min", "k_max", "j_min", "j_max", "i_min", "i_max",
    )
    assert sres.segmentation.provenance["bone_voxel_count"] == 203
    assert sres.segmentation.provenance["air_voxel_count"] == 260588

    # 2. real_lower and real_upper draft_print_model
    for key in ("real_lower", "real_upper"):
        bdir = root_p / key
        meta = json.loads((bdir / "meta.json").read_text(encoding="utf-8"))
        b_ns = SimpleNamespace(
            pathway=meta["pathway"],
            meshes=[SimpleNamespace(name=n) for n in meta["mesh_names"]],
        )
        idx = auto_mesh_index(b_ns)
        with np.load(bdir / "arrays.npz", allow_pickle=False) as arrays:
            v, f = arrays[f"mesh{idx}_vertices"], arrays[f"mesh{idx}_faces"]
        mres = prosthetic_step.draft_print_model(v, f, 1.5)
        assert mres.topology.is_closed_manifold
        assert mres.topology.euler_characteristic == 2
        assert mres.self_intersections == 0
        assert mres.readiness_qc is not None
        assert mres.readiness_qc.overall_status == "FAIL"
        assert "wall_thickness" in mres.readiness_qc.failed_checks
