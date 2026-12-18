"""WP V2-67 — Cross-WP regression & non-weakening safety proofs (100% synthetic, CBCT_LPS mm).

Covers all three cross-WP interactions between V2-56 / V2-57 and existing suites,
plus adversarial counter-checks proving V2-56 PN-2, V2-57 C-1, C-2, C-4, and C-6
remain strictly enforced without relaxation.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import crown, crown_eval, frames, pano
from ivn.bridge import BridgeCollisionSettings, BridgeDesign, BridgeSupport, build_bridge
from ivn.canal import canal_continuity_from_mask
from ivn.crown_tibase import load_crown_tibase_params
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import GeometryError, LabelMap
from ivn.mesh_ops import _brush_intersection_count


def _box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return v, f


def _default_crown_cfg() -> crown_eval.CrownEvalConfig:
    return crown_eval.CrownEvalConfig(
        occlusal_band_mm=(-0.05, 0.2),
        proximal_band_mm=(-0.05, 0.2),
        occlusal_region_max_gap_mm=1.5,
        cluster_radius_mm=0.5,
        cluster_min_samples=1,
        max_penetration_mm=0.1,
        max_margin_gap_mm=0.5,
        min_wall_mm=0.5,
        surface_sample_count=50,
    )


def _se3(seed: int, shift_scale: float = 1000.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.random(random_state=rng).as_matrix()
    t = rng.normal(size=3)
    t = t / float(np.linalg.norm(t)) * shift_scale
    mat[:3, 3] = t
    frames.assert_rigid(mat)
    return mat


def _grooved_block() -> tuple[np.ndarray, np.ndarray]:
    profile = np.array([[-3, 0], [3, 0], [3, 3], [1, 3], [1, 1], [-1, 1], [-1, 3], [-3, 3]], dtype=np.float64)
    cap = np.array([[0, 1, 4], [0, 4, 5], [1, 2, 3], [1, 3, 4], [0, 5, 6], [0, 6, 7]], dtype=np.int64)
    n = len(profile)
    v = np.vstack([np.c_[profile[:, 0], np.full(n, y), profile[:, 1]] for y in (-1.0, 1.0)])
    sides = [t for i in range(n) for j in [(i + 1) % n] for t in ([i, i + n, j + n], [i, j + n, j])]
    f = np.vstack((cap, cap[:, ::-1] + n, np.asarray(sides, dtype=np.int64)))
    if np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) < 0:
        f = f[:, ::-1]
    return v, f


# ===========================================================================
# Root Cause 1: Multi-tooth & rotated concave 0.0 mm contact vs C-2/C-4/C-6
# ===========================================================================


@pytest.mark.parametrize("seed", [0, 7, 19])
def test_rc1_multi_tooth_curve_of_spee_flush_contact_se3_invariant(seed: int) -> None:
    """Multi-shell arches with Curve of Spee (no global separating plane) measure 0.0 mm under SE(3)."""
    # Lower arch: anterior tooth reaches z=3.5, posterior stop tooth touches z=0.0.
    low_ant_v, low_ant_f = _box((-2.0, -25.0, -4.0), (2.0, -21.0, 3.5))
    low_mol_v, low_mol_f = _box((18.0, 8.0, -5.0), (24.0, 14.0, 0.0))
    low_v = np.vstack((low_ant_v, low_mol_v))
    low_f = np.vstack((low_ant_f, low_mol_f + len(low_ant_v)))

    # Upper arch: anterior tooth clears at z=4.5, posterior stop tooth touches z=0.0 (< 3.5!).
    upp_ant_v, upp_ant_f = _box((-2.0, -25.0, 4.5), (2.0, -21.0, 11.0))
    upp_mol_v, upp_mol_f = _box((18.5, 8.5, 0.0), (23.5, 13.5, 6.0))
    upp_v = np.vstack((upp_ant_v, upp_mol_v))
    upp_f = np.vstack((upp_ant_f, upp_mol_f + len(upp_ant_v)))

    pose = _se3(seed, shift_scale=1000.0)
    lv = frames.apply(pose, low_v)
    uv = frames.apply(pose, upp_v)

    res = crown.signed_distance_mesh_to_mesh(lv, low_f, uv, upp_f, contact_tolerance_mm=0.05)
    assert res.penetrating is False
    assert res.min_signed_distance_mm == 0.0
    assert res.max_penetration_mm == 0.0
    # 5x5 touching patch on low_mol top face + four 5 x 0.05 strips within 0.05 mm band (~26.0 mm^2), SE(3)-invariant:
    assert res.contact_area_mm2 == pytest.approx(26.0, abs=0.05)

    mc = crown_eval.measure_mesh_contacts((lv, low_f), {"opp": (uv, upp_f)}, compute_contact={"opp": True}, offset_mm=0.0)["opp"]
    assert mc.status == "MEASURED"
    assert mc.signed_clearance_mm == 0.0
    assert mc.max_penetration_mm == 0.0


@pytest.mark.parametrize("seed", [3, 11, 29])
def test_rc1_rotated_concave_groove_floor_and_nonconvex_degree7_apex_measure_zero(seed: int) -> None:
    """Concave groove floor & non-convex degree-7 pyramid apex measure 0.0 mm under arbitrary 3D SE(3)."""
    pose = _se3(seed, shift_scale=850.0)
    gv, gf = _grooved_block()
    bv, bf = _box((-0.5, -0.5, 1.0), (0.5, 0.5, 2.0))
    gv_r, bv_r = frames.apply(pose, gv), frames.apply(pose, bv)

    res_g = crown.signed_distance_mesh_to_mesh(gv_r, gf, bv_r, bf, contact_tolerance_mm=0.0)
    assert res_g.penetrating is False and res_g.min_signed_distance_mm == 0.0 and res_g.max_penetration_mm == 0.0
    mc_g = crown_eval.measure_mesh_contacts((gv_r, gf), {1: (bv_r, bf)}, compute_contact={1: True}, offset_mm=0.0)[1]
    assert mc_g.max_penetration_mm == 0.0 and mc_g.signed_clearance_mm == 0.0

    # Degree-7 pyramid apex at (0, 0, 0) in z <= 0 with a non-convex star dent so only
    # convex-hull chord cross-products (_same_mesh_cone_axes) supply the separating plane z = 0.
    angles = np.linspace(0.0, 2.0 * math.pi, 7, endpoint=False)
    radii = np.array([1.8, 0.55, 1.9, 1.5, 0.6, 1.7, 1.4], dtype=np.float64)
    z_base = np.array([-0.8, -1.6, -0.75, -1.1, -1.7, -0.9, -1.2], dtype=np.float64)
    base_pts = np.column_stack((radii * np.cos(angles), radii * np.sin(angles), z_base))
    apex = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    bot_center = np.array([[0.0, 0.0, -2.5]], dtype=np.float64)
    pv = np.vstack((apex, base_pts, bot_center))
    pf_list = []
    for k in range(7):
        k2 = (k + 1) % 7
        pf_list.append([0, 1 + k, 1 + k2])
        pf_list.append([8, 1 + k2, 1 + k])
    pf = np.asarray(pf_list, dtype=np.int64)
    if crown._signed_volume_faces(pv, pf) < 0:
        pf = pf[:, ::-1]

    # Tilted wedge resting with its bottom edge y-axis on the apex (0, 0, 0) in z >= 0.
    wv_raw, wf = _box((-1.0, -1.5, 0.0), (1.0, 1.5, 2.0))
    ry_neg45 = Rotation.from_euler("y", -45.0, degrees=True).as_matrix()
    wv = (wv_raw - np.array([-1.0, 0.0, 0.0])) @ ry_neg45.T  # bottom edge along y-axis at (0, y, 0), z >= 0

    pv_r, wv_r = frames.apply(pose, pv), frames.apply(pose, wv)
    res_p = crown.signed_distance_mesh_to_mesh(pv_r, pf, wv_r, wf, contact_tolerance_mm=0.0)
    assert res_p.penetrating is False and res_p.min_signed_distance_mm == 0.0 and res_p.max_penetration_mm == 0.0


def test_rc1_non_weakening_nested_shell_two_cluster_and_c4_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adversarial proof: flush contact in one cluster never masks nested shells, second-cluster penetration, or C-4."""
    # 1. Shell 1 touches flush at z=0, while disjoint Shell 2 sits completely inside dst without touching boundary.
    s1_v, s1_f = _box((-1.0, -1.0, -3.0), (1.0, 1.0, 0.0))
    s2_v, s2_f = _box((4.0, -0.5, 1.0), (5.0, 0.5, 2.0))
    src_v = np.vstack((s1_v, s2_v))
    src_f = np.vstack((s1_f, s2_f + len(s1_v)))
    dst_v, dst_f = _box((-2.0, -2.0, 0.0), (7.0, 2.0, 4.0))

    res_nested = crown.signed_distance_mesh_to_mesh(src_v, src_f, dst_v, dst_f, contact_tolerance_mm=0.0)
    assert res_nested.penetrating is True
    assert res_nested.max_penetration_mm == pytest.approx(2.0, abs=1e-4)

    # 2. Sub-nanometer (1e-9 mm) skew-edge overlap in measure_mesh_contacts MUST fail-closed with CrownEvalError.
    rng = np.random.default_rng(67)
    r1 = Rotation.random(random_state=rng).as_matrix()
    r2 = Rotation.random(random_state=rng).as_matrix()
    b1_v, b1_f = _box((-1.2, -0.9, -1.5), (1.2, 0.9, 1.5))
    b2_v, b2_f = _box((-1.1, -1.3, -0.8), (1.1, 1.3, 0.8))
    b1_v = b1_v @ r1.T
    b2_v = b2_v @ r2.T
    # Push along SAT separating axis to exact contact, then 1e-9 mm inward.
    from tests.test_audit_v202r2 import _separation

    gap, axis = _separation((b1_v, b1_f), (b2_v, b2_f))
    b2_pen = b2_v - (gap + 1e-9) * axis
    with pytest.raises(crown_eval.CrownEvalError):
        crown_eval.measure_mesh_contacts((b1_v, b1_f), {1: (b2_pen, b2_f)}, compute_contact={1: True}, offset_mm=0.0)

    # 3. V2-57 C-4 forced BnB budget exhaustion still raises CrownError.
    plate_v, plate_f = _box((-10.0, -10.0, -0.2), (10.0, 10.0, 0.2))
    tri_poly = [(1.0, 1.0), (5.0, 1.0), (1.0, 5.0)]
    tri_v = np.array([[x, y, -5.0] for x, y in tri_poly] + [[x, y, 5.0] for x, y in tri_poly], dtype=np.float64)
    tri_f = np.array(
        [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]],
        dtype=np.int64,
    )
    monkeypatch.setattr(crown, "_BNB_MAX_ITERS", 1)
    with pytest.raises(crown.CrownError, match="Exhausted penetration branch-and-bound budget"):
        crown.signed_distance_mesh_to_mesh(plate_v, plate_f, tri_v, tri_f, contact_tolerance_mm=0.0)


# ===========================================================================
# Root Cause 2: Near-coplanar SDF vertex fans vs genuine C-1 self-intersection
# ===========================================================================


@pytest.mark.parametrize("seed", [0, 23])
def test_rc2_bridge_marching_tets_fan_passes_while_c1_foldover_blocked(seed: int) -> None:
    """SDF marching_tets bridge envelope passes resolve_collisions_bsr; genuine C-1 foldover still fails closed."""
    pose = _se3(seed, shift_scale=250.0) if seed else np.eye(4, dtype=np.float64)

    def _placed(lo, hi):
        v, f = _box(lo, hi)
        return frames.apply(pose, v), f

    v14, f14 = _placed((-8.0, -2.0, -2.0), (-4.0, 2.0, 2.0))
    v16, f16 = _placed((4.0, -2.0, -2.0), (8.0, 2.0, 2.0))
    c14 = frames.apply(pose, [-6.0, 0.0, 0.0])[0]
    c15 = tuple(frames.apply(pose, [0.0, 0.0, 0.0])[0])
    c16 = frames.apply(pose, [6.0, 0.0, 0.0])[0]
    units = (
        BridgeSupport(14, c14, (v14, f14), v14[4:], True),
        crown.VirtualCrownSpec(15, c15, tuple(pose[:3, 2]), 4.0, 4.0, 4.0, tuple(pose[:3, 1])),
        BridgeSupport(16, c16, (v16, f16), v16[4:], True),
    )
    design = BridgeDesign(
        units=units,
        connector_width_mm=2.2,
        connector_height_mm=2.6,
        gingival_mesh=_placed((-9.0, -4.0, 3.0), (9.0, 4.0, 4.0)),
        opposing_mesh=_placed((-9.0, -4.0, -4.0), (9.0, 4.0, -3.0)),
        adjacent_meshes=[_placed((-10.0, -2.0, -2.0), (-9.0, 2.0, 2.0))],
    )
    settings = BridgeCollisionSettings(
        crown.CollisionSettings(-pose[:3, 2], np.asarray([c14, c16]), _default_crown_cfg(), mesiodistal_lps=pose[:3, 0]),
        replace(load_crown_tibase_params(gap_mm=0.1, min_thickness_mm=1.2), spacing_mm=0.35),
        0.2,
        0.2,
        0.2,
    )
    out = build_bridge(design, insertion_pose_lps=pose, collision_settings=settings)
    assert out.self_intersections == 0
    assert _brush_intersection_count(out.vertices_lps, out.faces) == 0

    # Adversarial check: V2-57 C-1 induced groove foldover MUST still raise CrownError("self-intersecting").
    prof_xz = [(-3.0, 0.0), (3.5, 0.0), (3.5, 1.00), (1.5, 1.35), (3.5, 1.80), (3.5, 5.00), (-3.0, 5.00)]
    n_p = len(prof_xz)
    verts = np.asarray([[x, y, z] for y in (-3.0, 3.0) for x, z in prof_xz], dtype=np.float64)
    cap_tris = [(1, 2, 3), (4, 5, 6), (0, 1, 3), (0, 3, 6), (3, 4, 6)]
    faces_l = []
    for a_i, b_i, c_i in cap_tris:
        faces_l.append([a_i, b_i, c_i])
        faces_l.append([n_p + a_i, n_p + c_i, n_p + b_i])
    for k in range(n_p):
        k2 = (k + 1) % n_p
        faces_l.append([k, n_p + k, n_p + k2])
        faces_l.append([k, n_p + k2, k2])
    faces_c1 = np.asarray(faces_l, dtype=np.int64)
    v_opp, f_opp = _box((-4.0, -4.0, 4.10), (4.0, 4.0, 8.0))
    margin_ring = np.array([[-3.0, -3.0, 1.0], [3.5, -3.0, 1.0], [3.5, 3.0, 1.0], [-3.0, 3.0, 1.0]])
    prof = crown_eval.ThicknessProfile(
        margin_lps=margin_ring,
        occlusal_direction_lps=np.array([0.0, 0.0, 1.0]),
        margin_mm=0.3,
        wall_mm=0.5,
        occlusal_mm=0.5,
        ramp_mm=0.8,
    )
    c1_settings = crown.CollisionSettings(
        direction_lps=(0.0, 0.0, 1.0),
        inner_wall_lps=np.array([[-1.0, 0.0, 2.0], [-1.0, -1.0, 2.0], [-1.0, 1.0, 2.5]]),
        config=_default_crown_cfg(),
        profile=prof,
        max_move_mm=1.0,
    )
    # V2-129 (20c7091a): the closed-outward validation inside the wall audit now
    # refuses the folded envelope first; the cause must remain the self-intersection.
    with pytest.raises(crown.CrownError, match="self-intersecting|closed outward mesh") as err:
        crown.resolve_collisions_bsr((verts, faces_c1), [], opposing_mesh=(v_opp, f_opp), settings=c1_settings)
    assert "self-intersecting" in str(err.value) or "self-intersecting" in str(err.value.__cause__)


# ===========================================================================
# Root Cause 3: Straight canal continuity arch vs strict Pano V2-56 PN-2
# ===========================================================================


def _straight_arch(angle_rad: float) -> tuple[LabelMap, pano.ArchCurve]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    aff = np.array([[0.5 * c, -s, 0.0, -30.0], [0.5 * s, c, 0.0, 15.0], [0.0, 0.0, 1.0, -5.0], [0.0, 0.0, 0.0, 1.0]])
    mask = np.zeros((4, 3, 21), dtype=bool)
    mask[1, 1, 1:19] = True
    arc = np.arange(21, dtype=np.float64) * 0.5
    pts = np.column_stack((np.arange(21), np.ones(21), np.full(21, 1))) @ aff[:3, :3].T + aff[:3, 3]
    arch = pano.ArchCurve(
        control_points_lps=pts,
        sample_s_mm=arc,
        sample_points_lps=pts,
        sample_tangents_lps=np.tile([c, s, 0.0], (21, 1)),
        sample_buccal_normals_lps=np.tile([s, -c, 0.0], (21, 1)),
        arc_length_mm=10.0,
        midline_s_mm=5.0,
        arch_jaw="lower",
    )
    return LabelMap(mask, aff), arch


def test_rc3_canal_allows_right_to_left_collinear_while_pano_pn2_and_reversed_fail_closed() -> None:
    """canal_continuity_from_mask accepts valid R->L straight arches, rejects L->R, and pano keeps V2-56 PN-2."""
    for angle in (0.0, 0.65, -0.55):
        mask, arch = _straight_arch(angle)
        qc = canal_continuity_from_mask(mask, arch, site_s_mm=2.5, window_mm=2.0, max_gap_mm=1.0)
        assert qc.site_side == -1
        assert qc.require_continuous() == 0.0

        # V2-56 PN-2 MUST remain 100% strict inside ivn/pano.py!
        with pytest.raises(pano.PanoError, match="collinear axial sample points"):
            pano._validate_arch_curve(arch)

        vol = Volume(np.zeros((4, 3, 21), dtype=np.float32), mask.affine, (0.5, 1.0, 1.0), "v267-pn2-synth")
        cfg = pano.PanoConfig(3, 21, 0.5, 0.5, 6.0, 0.5, -5.0, 5.0, "mip", 3, 0.6, 1.6, 1.5, 6.0)
        with pytest.raises(pano.PanoError, match="collinear axial sample points"):
            pano.render_panoramic(vol, arch, config=cfg)

    # Reversed straight arch running Patient Left (+X) -> Patient Right (-X) MUST fail closed in canal too!
    mask_rev, arch_rev = _straight_arch(math.pi)
    with pytest.raises(GeometryError, match="Patient Right"):
        canal_continuity_from_mask(mask_rev, arch_rev, site_s_mm=2.5, window_mm=2.0, max_gap_mm=1.0)

    # Backward-stepping points opposing sample_tangents_lps MUST fail closed!
    mask_0, arch_0 = _straight_arch(0.0)
    pts_fold = arch_0.sample_points_lps.copy()
    pts_fold[5, 0] = pts_fold[4, 0] - 0.1
    arch_fold = replace(arch_0, sample_points_lps=pts_fold)
    with pytest.raises(GeometryError, match="progress forward"):
        canal_continuity_from_mask(mask_0, arch_fold, site_s_mm=2.5, window_mm=2.0, max_gap_mm=1.0)


# ===========================================================================
# AUDIT-V267 R2: Exact P0-1, P1-1, P1-2, and P2-1 Adversarial Regressions
# ===========================================================================


def _reentrant_l_block_and_embedded_tet(d_corner_axis: float = 9.0e-13) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact AUDIT-V267 P0-1 closed tetrahedron A embedded 5.8578 mm inside re-entrant L-block B."""
    p = np.array([[-10, -10], [10, -10], [10, 0], [0, 0], [0, 10], [-10, 10]], dtype=np.float64)
    cap = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]], dtype=np.int64)
    n = len(p)
    vb = np.vstack([np.c_[p[:, 0], np.full(n, y), p[:, 1]] for y in (-10.0, 10.0)])
    sides = [t for i in range(n) for j in [(i + 1) % n] for t in ([i, i + n, j + n], [i, j + n, j])]
    fb = np.vstack((cap, cap[:, ::-1] + n, np.asarray(sides, dtype=np.int64)))
    if crown._signed_volume_faces(vb, fb) < 0:
        fb = fb[:, ::-1]

    # Apex at (-c, 0, -c) has distance d = sqrt(2) * c in [8e-13, 9.9e-13] mm from re-entrant edge (0, y, 0).
    c = d_corner_axis / math.sqrt(2.0)
    va = np.array([[-c, 0.0, -c], [-9.5, -9.0, -2.0], [-9.5, 9.0, -2.0], [-2.0, 0.0, -9.5]], dtype=np.float64)
    fa = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int64)
    if crown._signed_volume_faces(va, fa) < 0:
        fa = fa[:, ::-1]
    return va, fa, vb, fb


def test_audit_v267_p0_1_embedded_tet_in_l_block_20_se3_poses_and_collision_not_noop() -> None:
    """P0-1: Closed tet 100% inside re-entrant L-block (d in [8e-13, 9.9e-13] mm) reports ~5.8579 mm across 20 SE(3) poses."""
    d_values = (8.0e-13, 9.0e-13, 9.9e-13, 9.0e-13 * math.sqrt(2.0))
    va0, fa0, vb0, fb0 = _reentrant_l_block_and_embedded_tet(d_values[0])
    ref = crown.signed_distance_mesh_to_mesh(va0, fa0, vb0, fb0, contact_tolerance_mm=0.0)
    assert ref.penetrating is True
    assert ref.max_penetration_mm == pytest.approx(5.857864, abs=1e-4)

    poses: list[np.ndarray] = []
    # Pose 0: exact AUDIT_V267.md seed=77 repro with ||t|| ~= 1000 mm.
    m77 = np.eye(4, dtype=np.float64)
    m77[:3, :3] = Rotation.random(random_state=np.random.default_rng(77)).as_matrix()
    m77[:3, 3] = [600.0, -500.0, 624.5]
    frames.assert_rigid(m77)
    poses.append(m77)
    for k in range(19):
        poses.append(_se3(26700 + k, shift_scale=1000.0))

    assert len(poses) == 20
    inner_pts = np.array([[-5.0, -2.0, -2.5], [-5.0, 2.0, -2.5], [-3.0, 0.0, -4.5]], dtype=np.float64)
    margin_pts = np.array([[-9.5, -9.0, -2.0], [-9.5, 9.0, -2.0], [-2.0, 0.0, -9.5]], dtype=np.float64)

    for idx, pose in enumerate(poses):
        d_corner = d_values[idx % len(d_values)]
        va, fa, vb, fb = _reentrant_l_block_and_embedded_tet(d_corner)
        va_m = frames.apply(pose, va)
        vb_m = frames.apply(pose, vb)

        res = crown.signed_distance_mesh_to_mesh(va_m, fa, vb_m, fb, contact_tolerance_mm=0.0)
        assert res.penetrating is True, f"pose {idx} (d={d_corner}) falsely reported separated"
        assert res.max_penetration_mm == pytest.approx(ref.max_penetration_mm, abs=1e-5)
        assert res.min_signed_distance_mm == pytest.approx(-ref.max_penetration_mm, abs=1e-5)

        # resolve_collisions_bsr MUST detect the embedded overlap (never return modes == ()).
        occ_dir = pose[:3, 2]
        md_dir = pose[:3, 0]
        prof = crown_eval.ThicknessProfile(
            margin_lps=frames.apply(pose, margin_pts),
            occlusal_direction_lps=occ_dir,
            margin_mm=0.1,
            wall_mm=0.1,
            occlusal_mm=0.1,
            ramp_mm=0.5,
        )
        col_settings = crown.CollisionSettings(
            direction_lps=occ_dir,
            inner_wall_lps=frames.apply(pose, inner_pts),
            config=_default_crown_cfg(),
            profile=prof,
            mesiodistal_lps=md_dir,
            max_move_mm=1.0 if idx == 0 else 0.05,
        )
        with pytest.raises(crown.CrownError):
            crown.resolve_collisions_bsr((va_m, fa), [], opposing_mesh=(vb_m, fb), settings=col_settings)


def test_audit_v267_p1_1_zigzag_collinear_arch_4p2mm_gap_and_tangent_drift_blocked() -> None:
    """P1-1: Backward-folded zig-zag collinear arch hiding 4.2 mm canal gap, flipped tans[-1], and 85-deg drift fail closed."""
    aff = np.diag([0.2, 0.2, 0.2, 1.0]).astype(np.float64)
    mask_arr = np.zeros((3, 3, 55), dtype=bool)
    mask_arr[1, 1, 2:10] = True
    mask_arr[1, 1, 30:48] = True  # 4.2 mm physical gap between x = 1.8 mm and x = 6.0 mm
    lm = LabelMap(mask_arr, aff)

    # Baseline sanity: a valid monotone R->L straight arch catches the 4.2 mm canal defect fail-closed.
    s_valid = np.linspace(0.0, 10.0, 21, dtype=np.float64)
    pts_valid = np.column_stack((s_valid, np.full(21, 0.2), np.full(21, 0.2)))
    arch_valid = pano.ArchCurve(
        control_points_lps=pts_valid,
        sample_s_mm=s_valid,
        sample_points_lps=pts_valid,
        sample_tangents_lps=np.tile([1.0, 0.0, 0.0], (21, 1)),
        sample_buccal_normals_lps=np.tile([0.0, -1.0, 0.0], (21, 1)),
        arc_length_mm=10.0,
        midline_s_mm=5.0,
        arch_jaw="lower",
    )
    with pytest.raises(GeometryError, match="canal_"):
        canal_continuity_from_mask(lm, arch_valid, site_s_mm=2.5, window_mm=1.0, max_gap_mm=1.0).require_continuous()

    # (a) Exact AUDIT_V267.md backward-stepping zig-zag collinear arch MUST fail closed.
    xs = np.array([0, 0.4, 0.8, 1.2, 1.6, 1.4, 1.0, 0.6, 1.8, 0.5, 1.5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10], dtype=np.float64)
    dx = np.diff(xs)
    dir_x = np.where(np.append(dx, dx[-1]) > 0.0, 1.0, -1.0)
    pts_zig = np.column_stack((xs, np.full(21, 0.2), np.full(21, 0.2)))
    tans_zig = np.column_stack((dir_x, np.zeros(21), np.zeros(21)))
    bucs_zig = np.column_stack((np.zeros(21), -dir_x, np.zeros(21)))
    arch_zig = replace(
        arch_valid,
        control_points_lps=pts_zig,
        sample_points_lps=pts_zig,
        sample_tangents_lps=tans_zig,
        sample_buccal_normals_lps=bucs_zig,
    )
    with pytest.raises(pano.PanoError, match="progress forward"):
        pano._validate_arch_curve(arch_zig, allow_collinear=True)
    with pytest.raises(GeometryError, match="progress forward"):
        canal_continuity_from_mask(lm, arch_zig, site_s_mm=2.5, window_mm=1.0, max_gap_mm=1.0)

    # Slightly bowed perturbation on zig-zag (attempting to bypass bow_ax_len <= _GEOM_EPS) MUST also fail closed.
    pts_zig_bow = pts_zig.copy()
    pts_zig_bow[10, 1] -= 0.05
    with pytest.raises(GeometryError, match="progress forward"):
        canal_continuity_from_mask(
            lm, replace(arch_zig, sample_points_lps=pts_zig_bow), site_s_mm=2.5, window_mm=1.0, max_gap_mm=1.0
        )

    # (b) Reversed final tangent tans[-1] / bucs[-1] MUST fail closed.
    tans_end_flip = arch_valid.sample_tangents_lps.copy()
    bucs_end_flip = arch_valid.sample_buccal_normals_lps.copy()
    tans_end_flip[-1] = [-1.0, 0.0, 0.0]
    bucs_end_flip[-1] = [0.0, 1.0, 0.0]
    arch_end_flip = replace(arch_valid, sample_tangents_lps=tans_end_flip, sample_buccal_normals_lps=bucs_end_flip)
    with pytest.raises(GeometryError, match="progress forward"):
        canal_continuity_from_mask(lm, arch_end_flip, site_s_mm=2.5, window_mm=1.0, max_gap_mm=1.0)

    # (c) 85-deg tangent drift (both uniform and on tans[-1] alone, plus 35-deg drift < cos^-1(0.9)) MUST fail closed.
    for drift_deg, last_only in ((85.0, False), (85.0, True), (35.0, True)):
        rad = math.radians(drift_deg)
        c_d, s_d = math.cos(rad), math.sin(rad)
        t_d = arch_valid.sample_tangents_lps.copy()
        b_d = arch_valid.sample_buccal_normals_lps.copy()
        if last_only:
            t_d[-1] = [c_d, s_d, 0.0]
            b_d[-1] = [s_d, -c_d, 0.0]
        else:
            t_d[:] = [c_d, s_d, 0.0]
            b_d[:] = [s_d, -c_d, 0.0]
        arch_drift = replace(arch_valid, sample_tangents_lps=t_d, sample_buccal_normals_lps=b_d)
        with pytest.raises(pano.PanoError, match="progress forward"):
            pano._validate_arch_curve(arch_drift, allow_collinear=True)
        with pytest.raises(GeometryError, match="progress forward"):
            canal_continuity_from_mask(lm, arch_drift, site_s_mm=2.5, window_mm=1.0, max_gap_mm=1.0)


def test_audit_v267_p1_2_two_point_nan_bypass_blocked_in_pano_and_canal() -> None:
    """P1-2: 2-point (k == 2) ArchCurve never produces NaN bypass of V2-56 PN-2 or R->L chirality."""
    aff = np.diag([0.5, 0.5, 0.5, 1.0]).astype(np.float64)
    mask = LabelMap(np.ones((4, 4, 21), dtype=bool), aff)
    vol = Volume(np.zeros((4, 4, 21), dtype=np.float32), aff, (0.5, 0.5, 0.5), "v267-k2-synth")
    cfg = pano.PanoConfig(3, 21, 0.5, 0.5, 6.0, 0.5, -5.0, 5.0, "mip", 3, 0.6, 1.6, 1.5, 6.0)

    pts_lr = np.array([[10.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float64)
    arch_k2_lr = pano.ArchCurve(
        control_points_lps=pts_lr,
        sample_s_mm=np.array([0.0, 10.0], dtype=np.float64),
        sample_points_lps=pts_lr,
        sample_tangents_lps=np.array([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
        sample_buccal_normals_lps=np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        arc_length_mm=10.0,
        midline_s_mm=5.0,
        arch_jaw="lower",
    )
    with pytest.raises(pano.PanoError, match="collinear axial sample points"):
        pano._validate_arch_curve(arch_k2_lr)
    with pytest.raises(pano.PanoError, match="collinear axial sample points"):
        pano.render_panoramic(vol, arch_k2_lr, config=cfg)
    with pytest.raises(GeometryError, match="Patient Right"):
        canal_continuity_from_mask(mask, arch_k2_lr, site_s_mm=2.5, window_mm=1.0, max_gap_mm=5.0)

    # Even a forward R->L 2-point arch MUST remain blocked by V2-56 PN-2 in pano!
    pts_rl = pts_lr[::-1].copy()
    arch_k2_rl = replace(
        arch_k2_lr,
        control_points_lps=pts_rl,
        sample_points_lps=pts_rl,
        sample_tangents_lps=np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
        sample_buccal_normals_lps=np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64),
    )
    with pytest.raises(pano.PanoError, match="collinear axial sample points"):
        pano._validate_arch_curve(arch_k2_rl)
    with pytest.raises(pano.PanoError, match="collinear axial sample points"):
        pano.render_panoramic(vol, arch_k2_rl, config=cfg)


def test_audit_v267_p2_1_nearly_ap_straight_arch_blocked_while_valid_oblique_passes() -> None:
    """P2-1: Steep AP-oriented straight arches (e.g. 89.9 deg, u_ax[0]=0.00175) fail closed; valid <=40.1 deg oblique passes."""
    for steep_deg in (89.9, -89.9, 60.0, -50.0):
        mask_s, arch_s = _straight_arch(math.radians(steep_deg))
        with pytest.raises(pano.PanoError, match="Patient Right"):
            pano._validate_arch_curve(arch_s, allow_collinear=True)
        with pytest.raises(GeometryError, match="Patient Right"):
            canal_continuity_from_mask(mask_s, arch_s, site_s_mm=2.5, window_mm=2.0, max_gap_mm=1.0)

    for valid_rad in (0.0, 0.7, -0.4):
        mask_v, arch_v = _straight_arch(valid_rad)
        qc = canal_continuity_from_mask(mask_v, arch_v, site_s_mm=2.5, window_mm=2.0, max_gap_mm=1.0)
        assert qc.require_continuous() == 0.0
