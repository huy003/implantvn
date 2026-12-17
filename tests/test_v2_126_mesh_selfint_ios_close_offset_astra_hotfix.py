"""V2-126 regression tests closing XA-CORE-GEO2 (GPT-6.3 Astra) P1-10..P1-13.

Covers:
- P1-10: ivn/mesh_selfint.py — filtered orientation predicates + exact Fraction
  orient3d/interval/coplanar-2D fallback invariant across identity, 45 deg Y-rot,
  and SE(3) 1000 mm transforms on numpy/bvh/vtk/auto backends.
- P1-11: ivn/ios_close.py — check_patch=True in base extrusion trials and final
  added-face scan (full + reduced), retaining cap-specific coplanar check.
- P1-12: ivn/mesh_offset.py — finiteness and strict positivity on all 6 grid
  boundary faces validated BEFORE interior-only tie perturbation.
- P1-13: ivn/mesh_offset.py & ivn/ios_close.py — per-component local-origin
  compensated (math.fsum) signed volume with exact Fraction fallback shared
  across validation and winding correction.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn import ios_close, mesh_offset, mesh_selfint

_T_1000 = np.array([600.0, 480.0, 640.0], dtype=np.float64)
_SELFINT_BACKENDS = ["numpy", "bvh", "auto"] + (["vtk"] if mesh_selfint.vtk_available() else [])
_ISO_METHODS = ["marching_tets", "auto"] + (["flying_edges"] if mesh_offset.vtk_available() else [])


def _rot_y(deg: float) -> np.ndarray:
    ang = math.radians(deg)
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def _tet_outward_faces() -> np.ndarray:
    return np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int64)


# ===========================================================================
# P1-10: Strict triangle intersection invariance under SE(3) 1000 mm
# ===========================================================================


@pytest.mark.parametrize("backend", _SELFINT_BACKENDS)
@pytest.mark.parametrize("check_patch", [True, False])
def test_p1_10_astra_macroscopic_crossing_identity_and_rot45_at_1000mm(backend, check_patch):
    """Exact XA-CORE-GEO2 P1-10 counterexample: (A, B) crosses with length sqrt(2)."""
    A = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 6.0, 0.0]], dtype=np.float64)
    B = np.array([[1.0, 1.0, -7e-9], [5.0, 1.0, 21e-9], [1.0, 5.0, 21e-9]], dtype=np.float64)
    V = np.vstack([A, B])
    F = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)

    for R in (np.eye(3), _rot_y(45.0)):
        Vt = V @ R.T + _T_1000
        hits, cop, pairs = mesh_selfint.self_intersections(
            Vt, F, check_patch=check_patch, backend=backend, return_pairs=True
        )
        assert (hits, cop) == (1, 0)
        assert pairs.tolist() == [[0, 1]]


@pytest.mark.parametrize("backend", _SELFINT_BACKENDS)
def test_p1_10_se3_1000mm_random_poses_and_explicit_eps(backend):
    """Crossing detection stays (1, 0) across random SO(3) + ||t||=1000 mm and eps values."""
    A = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 6.0, 0.0]], dtype=np.float64)
    B = np.array([[1.0, 1.0, -7e-9], [5.0, 1.0, 21e-9], [1.0, 5.0, 21e-9]], dtype=np.float64)
    V = np.vstack([A, B])
    F = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)

    rng = np.random.default_rng(12601)
    for _ in range(12):
        R = _random_so3(rng)
        d = rng.normal(size=3)
        t = 1000.0 * d / np.linalg.norm(d)
        Vt = V @ R.T + t
        assert mesh_selfint.self_intersections(Vt, F, check_patch=True, backend=backend) == (1, 0)
    # Explicit eps only pads broad-phase AABBs; never collapses narrow-phase crossing.
    for eps in (0.0, 1e-9, 1e-6):
        assert mesh_selfint.self_intersections(V + _T_1000, F, eps=eps, check_patch=True, backend=backend) == (1, 0)


def test_p1_10_exact_orient3d_and_interval_fallback():
    """Force exact Fraction orient3d and interval comparison fallbacks below float64 error bounds."""
    A = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 6.0, 0.0]], dtype=np.float64)
    # Offsets at ~1e-14 are well inside float64 orient3d uncertainty bound (~1e-12), triggering Fraction fallback.
    B_cross = np.array([[1.0, 1.0, -1e-14], [5.0, 1.0, 3e-14], [1.0, 5.0, 3e-14]], dtype=np.float64)
    B_above = np.array([[1.0, 1.0, 1e-14], [5.0, 1.0, 3e-14], [1.0, 5.0, 3e-14]], dtype=np.float64)
    F = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    assert mesh_selfint.self_intersections(np.vstack([A, B_cross]), F, check_patch=True, backend="numpy") == (1, 0)
    assert mesh_selfint.self_intersections(np.vstack([A, B_above]), F, check_patch=True, backend="numpy") == (0, 0)

    # Interval endpoint comparison right at the boundary:
    # B intersects z=0 on x in [2 - delta, 2] vs A on [0, 2] along y=0.
    T1 = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64)
    # Exact touch at single point (2, 0, 0): NOT a strict crossing.
    T2_touch = np.array([[2.0, 0.0, -1.0], [2.0, 0.0, 1.0], [3.0, 0.0, 0.0]], dtype=np.float64)
    assert mesh_selfint.self_intersections(np.vstack([T1, T2_touch]), F, check_patch=True, backend="numpy") == (0, 0)
    # Microscopic overlap of 1e-14 inside [0, 2]: strict crossing resolved by exact interval fallback.
    T2_in = np.array([[2.0 - 1e-14, 0.0, -1.0], [2.0 - 1e-14, 0.0, 1.0], [3.0, 0.0, 0.0]], dtype=np.float64)
    assert mesh_selfint.self_intersections(np.vstack([T1, T2_in]), F, check_patch=True, backend="numpy") == (1, 0)


def test_p1_10_coplanar_exact_2d_overlap_and_shared_edge_foldback():
    """Genuinely coplanar pairs route to exact 2D strict positive-area overlap."""
    tri = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64)
    F_sep = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    # Overlap by 1e-14 (below float64 SAT tolerance) -> exact 2D SAT detects positive-area overlap.
    v_in = np.vstack([tri, tri + [1.0 - 1e-14, 1.0 - 1e-14, 0.0]])
    assert mesh_selfint.self_intersections(v_in, F_sep, check_patch=True, backend="numpy") == (1, 1)
    # Exact boundary touch along x + y = 2 -> zero-area touch, not a hit.
    v_touch = np.vstack([tri, tri + [1.0, 1.0, 0.0]])
    assert mesh_selfint.self_intersections(v_touch, F_sep, check_patch=True, backend="numpy") == (0, 1)

    # Shared-edge foldback (180 deg crease, overlapping area) vs unfolded manifold adjacent faces.
    v_fold = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 1.0, 0.0]], dtype=np.float64)
    f_fold = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64)
    assert mesh_selfint.self_intersections(v_fold, f_fold, check_patch=True, backend="numpy") == (1, 1)
    v_flat = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, -2.0, 0.0]], dtype=np.float64)
    assert mesh_selfint.self_intersections(v_flat, f_fold, check_patch=True, backend="numpy") == (0, 1)


def test_p1_10_filtered_tri_tri_matches_exact_oracle_on_random_near_coplanar_pairs():
    """Verify fast filter never disagrees with exact rational oracle on stressed near-coplanar triangles."""
    rng = np.random.default_rng(12602)
    t1 = rng.normal(size=(80, 3, 3))
    t2 = rng.normal(size=(80, 3, 3))
    # Compress z on half of pairs to stress tiny orientations and uncertain bounds.
    t1[:40, :, 2] *= 1e-13
    t2[:40, :, 2] *= 1e-13
    t1 += _T_1000
    t2 += _T_1000
    hit, cop = mesh_selfint._tri_tri(t1, t2, 1e-9)
    for i in range(len(t1)):
        eh, ec = mesh_selfint._exact_tri_tri_pair(t1[i], t2[i])
        assert (bool(hit[i]), bool(cop[i])) == (eh, ec), f"mismatch at pair {i}"


# ===========================================================================
# P1-11: IOS base extrusion and added-face scan enforce check_patch=True
# ===========================================================================


def _astra_p1_11_mesh():
    v = np.array(
        [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 4.0, 0.0),
         (0.0, 4.0, 0.0), (2.0, 0.0, -0.5), (2.0, 2.0, 3.0)],
        dtype=np.float64,
    )
    f = np.array(
        [[0, 1, 4], [1, 2, 4], [2, 3, 5], [3, 4, 5], [4, 2, 5], [3, 0, 4]],
        dtype=np.int64,
    )
    return v, f


def test_p1_11_astra_overlapping_base_wall_rejected_at_origin_and_se3_1000mm():
    """Exact XA-CORE-GEO2 P1-11 counterexample must not certify an overlapping 1 mm^2 wall."""
    v, f = _astra_p1_11_mesh()
    assert mesh_selfint.self_intersections(v, f, check_patch=True) == (0, 0)
    params = ios_close.IOSCloseParams(1.0, 2.0, 1, 5.0, 0, "numpy", "test")

    # Origin, (1000,1000,1000) translation, and 45 deg rotated + 1000 mm translation.
    poses = [
        (np.eye(3), np.zeros(3)),
        (np.eye(3), np.array([1000.0, 1000.0, 1000.0])),
        (_rot_y(45.0), _T_1000),
    ]
    for R, t in poses:
        vt = v @ R.T + t
        with pytest.raises(ios_close.IOSCloseError):
            ios_close.close_open_scan(vt, f, params=params)


def test_p1_11_selfint_new_faces_catches_shared_vertex_wall_in_full_and_reduced_scans():
    """_selfint_new_faces uses check_patch=True on full scan, reduced non-cap scan, and cap scan."""
    v, f = _astra_p1_11_mesh()
    loop = ios_close.boundary_loops(f, len(v))[0]
    ax = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    v_try, f_try = ios_close._build_base(v, f, loop, ax, 2.0, 0)
    # Full scan (n_cap == 0) catches (0, 6), (1, 6), (5, 6).
    n_full = ios_close._selfint_new_faces(v_try, f_try, len(f), 0, [])
    assert n_full >= 3

    # Reduced scan with an unrelated planar cap (n_cap > 0) + extruded non-cap faces (nf > nb).
    # Add a clean flat cap triangle at z=5 (disjoint from the mesh) as a cap slice, then the extruded faces.
    v_cap = np.vstack([v_try, [[20.0, 20.0, 5.0], [22.0, 20.0, 5.0], [20.0, 22.0, 5.0]]])
    c0 = len(v_try)
    cap_face = np.array([[c0, c0 + 1, c0 + 2]], dtype=np.int64)
    f_comb = np.vstack([f, cap_face, f_try[len(f):]])
    planes = [(np.array([0.0, 0.0, 1.0]), 5.0)]
    n_reduced = ios_close._selfint_new_faces(v_cap, f_comb, len(f), 1, planes, [(len(f), len(f) + 1)])
    assert n_reduced >= 3

    # Cap-touching shared-vertex foldback (orig face folded flat over cap face) caught in reduced cap scan.
    v_fold = np.array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    f_fold = np.array([[0, 1, 3], [0, 1, 2]], dtype=np.int64)  # face 0 = orig, face 1 = cap on z=0
    assert ios_close._selfint_new_faces(
        v_fold, f_fold, 1, 1, [(np.array([0.0, 0.0, 1.0]), 0.0)], [(1, 2)]
    ) == 1


def test_p1_11_coplanar_cap_check_retained_and_clean_base_extrusion_succeeds():
    """Cap-specific coplanar layer check remains active; clean base extrusion still passes strictly."""
    # Retain cap-specific check on a 1e-4 mm near-coplanar layer.
    v_layer = np.array(
        [[2.0, 1.0, 1e-4], [6.0, 1.0, 1e-4], [4.0, 4.0, 1e-4],
         [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    f_layer = np.array([[0, 1, 2], [3, 4, 5], [3, 5, 6]], dtype=np.int64)
    lap = ios_close._coplanar_cap_overlap(v_layer, f_layer, [(1, 3)], [(np.array([0.0, 0.0, 1.0]), 0.0)])
    assert lap is not None and lap[2] > 1.0

    # Clean open pyramid (no overhanging lip under rim) closes cleanly with 0 strict hits.
    v_clean = np.array(
        [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 4.0, 0.0), (0.0, 4.0, 0.0), (2.0, 2.0, 3.0)],
        dtype=np.float64,
    )
    f_clean = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int64)
    params = ios_close.IOSCloseParams(1.0, 2.0, 1, 5.0, 0, "numpy", "test")
    vo, fo, rep = ios_close.close_open_scan(v_clean + _T_1000, f_clean, params=params)
    assert rep.is_closed and rep.n_self_intersections_added == 0
    assert mesh_selfint.self_intersections(vo, fo, check_patch=True)[0] == 0
    assert rep.signed_volume_mm3 == pytest.approx(16.0 * 3.0 / 3.0 + 16.0 * 2.0, rel=1e-9)


# ===========================================================================
# P1-12: Grid boundary zero rejected before interior-only tie handling
# ===========================================================================


@pytest.mark.parametrize("method", _ISO_METHODS)
def test_p1_12_astra_boundary_zero_rejected_without_mutation(method):
    """Exact XA-CORE-GEO2 P1-12 counterexample: phi[0,1:6,1:6]=0 must raise MeshOffsetError."""
    phi = np.ones((7, 7, 7), dtype=np.float32)
    phi[1:5, 1:6, 1:6] = -1.0
    phi[0, 1:6, 1:6] = 0.0
    before = phi.copy()
    with pytest.raises(mesh_offset.MeshOffsetError, match="biên"):
        mesh_offset.iso_surface(phi, 1.0, (0.0, 0.0, 0.0), method=method)
    # Zero-shift rejection must not silently perturb boundary zeros.
    assert np.array_equal(phi, before)


@pytest.mark.parametrize(
    "node",
    [(0, 3, 3), (6, 3, 3), (3, 0, 3), (3, 6, 3), (3, 3, 0), (3, 3, 6)],
)
@pytest.mark.parametrize("zero_val", [0.0, -0.0])
def test_p1_12_single_zero_on_any_of_six_boundary_faces_rejected(node, zero_val):
    """Even a single 0.0 or -0.0 on any of the six boundary faces fails closed."""
    phi = np.ones((7, 7, 7), dtype=np.float32)
    phi[2:5, 2:5, 2:5] = -1.0
    phi[node] = np.float32(zero_val)
    with pytest.raises(mesh_offset.MeshOffsetError, match="biên"):
        mesh_offset.iso_surface(phi, 1.0, (0.0, 0.0, 0.0), method="marching_tets")


def test_p1_12_nonfinite_and_shift_and_interior_zero_tie_only():
    """Finiteness & post-shift boundary checks run before interior-only tie perturbation."""
    # NaN / Inf rejected before boundary/tie checks.
    for bad in (np.nan, np.inf, -np.inf):
        phi = np.ones((7, 7, 7), dtype=np.float32)
        phi[2:5, 2:5, 2:5] = -1.0
        phi[3, 3, 3] = np.float32(bad)
        with pytest.raises(mesh_offset.MeshOffsetError, match="hữu hạn"):
            mesh_offset.iso_surface(phi, 1.0, (0.0, 0.0, 0.0), method="marching_tets")

    # Negative iso_shift pulling a positive boundary down to 0.0 must reject.
    phi_shift_bad = np.full((7, 7, 7), 0.25, dtype=np.float32)
    phi_shift_bad[2:5, 2:5, 2:5] = -1.0
    with pytest.raises(mesh_offset.MeshOffsetError, match="biên"):
        mesh_offset.iso_surface(phi_shift_bad, 1.0, (0.0, 0.0, 0.0), iso_shift=-0.25, method="marching_tets")

    # Interior zeros with strictly positive boundary are perturbed ONLY in the interior and succeed.
    phi_int = np.ones((7, 7, 7), dtype=np.float32)
    phi_int[2:5, 2:5, 2:5] = -1.0
    phi_int[2, 3, 3] = 0.0
    phi_int[4, 3, 3] = 0.0
    res = mesh_offset.iso_surface(phi_int, 1.0, (0.0, 0.0, 0.0), method="marching_tets")
    assert res.is_closed and res.euler == 2
    assert float(phi_int[2, 3, 3]) > 0.0 and float(phi_int[4, 3, 3]) > 0.0
    # All six boundary faces stayed untouched at 1.0.
    assert np.all(phi_int[0] == 1.0) and np.all(phi_int[-1] == 1.0)
    assert np.all(phi_int[:, 0] == 1.0) and np.all(phi_int[:, -1] == 1.0)
    assert np.all(phi_int[:, :, 0] == 1.0) and np.all(phi_int[:, :, -1] == 1.0)


# ===========================================================================
# P1-13: Translation-invariant per-component signed volume + exact fallback
# ===========================================================================


def test_p1_13_astra_microscopic_tetrahedra_at_1000mm_translation():
    """Exact XA-CORE-GEO2 P1-13 counterexamples: L=0.002 outward and L=0.001 inward at t=(600,480,640)."""
    f_out = _tet_outward_faces()
    f_in = f_out[:, ::-1].copy()
    unit_tet = np.vstack([np.zeros(3), np.eye(3)])

    # Outward L=0.002: analytic signed volume = 0.002^3 / 6 = +1.333333333333e-9.
    v_002 = _T_1000 + 0.002 * unit_tet
    true_002 = (0.002 ** 3) / 6.0
    chi, vol_ios = ios_close._validate_closed(v_002, f_out)
    assert chi == 2
    assert vol_ios > 0.0 and vol_ios == pytest.approx(true_002, rel=1e-7)
    _, _, vol_off = mesh_offset.validate_closed_mesh(v_002, f_out)
    assert vol_off > 0.0 and vol_off == pytest.approx(true_002, rel=1e-7)

    # close_open_scan on already-closed outward L=0.002 must NOT flip orientation.
    params = ios_close.IOSCloseParams(1.0, None, 0, 1.0, 0, "numpy", "test")
    _, _, rep_out = ios_close.close_open_scan(v_002, f_out, params=params)
    assert not rep_out.flipped_orientation
    assert rep_out.signed_volume_mm3 == pytest.approx(true_002, rel=1e-7)

    # Inward L=0.001: analytic signed volume = -0.001^3 / 6 = -1.666666666667e-10.
    v_001 = _T_1000 + 0.001 * unit_tet
    true_001 = (0.001 ** 3) / 6.0
    with pytest.raises(mesh_offset.MeshOffsetError, match="thể tích có dấu <= 0"):
        mesh_offset.validate_closed_mesh(v_001, f_in)
    chi_in, vol_in = ios_close._validate_closed(v_001, f_in)
    assert chi_in == 2 and vol_in < 0.0 and vol_in == pytest.approx(-true_001, rel=1e-7)

    # close_open_scan flips the inward shell to positive volume, and outward L=0.001 passes validate_closed_mesh.
    vo_fixed, fo_fixed, rep_in = ios_close.close_open_scan(v_001, f_in, params=params)
    assert rep_in.flipped_orientation
    assert rep_in.signed_volume_mm3 == pytest.approx(true_001, rel=1e-7)
    _, _, vol_reval = mesh_offset.validate_closed_mesh(vo_fixed, fo_fixed)
    assert vol_reval == pytest.approx(true_001, rel=1e-7)


def test_p1_13_se3_multi_component_and_exact_fraction_fallback_near_zero():
    """Per-component centering handles distant components and Fraction fallback resolves error bounds spanning zero."""
    f_out = _tet_outward_faces()
    f_in = f_out[:, ::-1].copy()
    unit_tet = np.vstack([np.zeros(3), np.eye(3)])

    # Two far-apart microscopic tetrahedra at +t and -t under random SO(3).
    rng = np.random.default_rng(12603)
    R = _random_so3(rng)
    L = 0.001
    c1 = (L * unit_tet) @ R.T + _T_1000
    c2 = (L * unit_tet) @ R.T - _T_1000
    v_two = np.vstack([c1, c2])
    f_two_out = np.vstack([f_out, f_out + 4])
    f_two_in = np.vstack([f_in, f_in + 4])
    expected_two = 2.0 * (L ** 3) / 6.0
    _, _, vol_two = mesh_offset.validate_closed_mesh(v_two, f_two_out)
    assert vol_two == pytest.approx(expected_two, rel=1e-7)
    with pytest.raises(mesh_offset.MeshOffsetError):
        mesh_offset.validate_closed_mesh(v_two, f_two_in)

    # Near-canceling pair of opposing components forces float64 error bound to span zero -> exact Fraction fallback.
    # Component 1: outward tetrahedron of side 10.0 at +t.
    # Component 2: inward tetrahedron of side 10.0 - 1e-13 at -t (net volume strictly positive by ~5e-12).
    big_pos = 10.0 * unit_tet + _T_1000
    big_neg_smaller = 10.0 * unit_tet - _T_1000
    big_neg_smaller[3, 2] -= 1e-13
    v_cancel = np.vstack([big_pos, big_neg_smaller])
    f_cancel = np.vstack([f_out, f_in + 4])
    vol_net = mesh_offset._signed_volume_closed(v_cancel, f_cancel)
    assert vol_net > 0.0 and vol_net == pytest.approx((10.0 * 10.0 * 1e-13) / 6.0, rel=1e-3)
    # Reversing both flips the exact sign to strictly negative -> rejected.
    with pytest.raises(mesh_offset.MeshOffsetError):
        mesh_offset.validate_closed_mesh(v_cancel, f_cancel[:, ::-1])

    # Exact zero net volume (+V and -V) must be rejected without flipping.
    big_neg_equal = 10.0 * unit_tet - _T_1000
    v_zero = np.vstack([big_pos, big_neg_equal])
    assert mesh_offset._signed_volume_closed(v_zero, f_cancel) == 0.0
    with pytest.raises(mesh_offset.MeshOffsetError):
        mesh_offset.validate_closed_mesh(v_zero, f_cancel)
    params = ios_close.IOSCloseParams(1.0, None, 0, 1.0, 0, "numpy", "test")
    with pytest.raises(ios_close.IOSCloseError, match="thể tích có dấu"):
        ios_close.close_open_scan(v_zero, f_cancel, params=params)


@pytest.mark.parametrize("method", _ISO_METHODS)
def test_p1_13_iso_surface_microscopic_sphere_translated_1000mm(method):
    """Microscopic iso_surface translated by 1000 mm stays outward-oriented with positive signed volume."""
    s = 0.0005
    ax = np.arange(15, dtype=np.float64) * s
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    c = 7.0 * s
    r = 0.002
    phi = (np.sqrt((X - c) ** 2 + (Y - c) ** 2 + (Z - c) ** 2) - r).astype(np.float32)
    res = mesh_offset.iso_surface(phi, s, _T_1000, method=method)
    assert res.is_closed and res.euler == 2
    vol = mesh_offset._signed_volume_closed(res.vertices, res.faces)
    analytic = 4.0 / 3.0 * math.pi * (r ** 3)
    assert vol > 0.0 and abs(vol - analytic) / analytic < 0.06
