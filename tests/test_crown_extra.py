"""Extra unit, analytic, adversarial, and Python 3.9 AST tests for ivn.crown (WP A5-03b).

100% SYNTHETIC — NOT patient data.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import ivn.crown as crown_mod
from ivn.crown import (
    CrownError,
    VirtualCrownSpec,
    _MeshQueryAccel,
    analyze_crown_contacts,
    generate_virtual_crown,
    signed_distance_mesh_to_mesh,
)
from ivn.frames import apply, assert_rigid
from ivn.mesh_qc import check_mesh


def _box_mesh(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    z0, z1 = float(z_bounds[0]), float(z_bounds[1])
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
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def _octahedron_sphere(center: tuple[float, float, float], radius: float, subdivisions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed watertight outward-oriented subdivided sphere mesh."""
    verts = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [4, 0, 2], [4, 2, 1], [4, 1, 3], [4, 3, 0],
            [5, 2, 0], [5, 1, 2], [5, 3, 1], [5, 0, 3],
        ],
        dtype=np.int64,
    )
    for _ in range(subdivisions):
        edge_mid: dict[tuple[int, int], int] = {}
        new_verts = verts.tolist()
        new_faces: list[list[int]] = []

        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key not in edge_mid:
                m = 0.5 * (verts[a] + verts[b])
                m = m / np.linalg.norm(m)
                edge_mid[key] = len(new_verts)
                new_verts.append(m.tolist())
            return edge_mid[key]

        for i0, i1, i2 in faces.tolist():
            m01 = _mid(i0, i1)
            m12 = _mid(i1, i2)
            m20 = _mid(i2, i0)
            new_faces.extend(
                [
                    [i0, m01, m20],
                    [m01, i1, m12],
                    [m20, m12, i2],
                    [m01, m12, m20],
                ]
            )
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)

    scaled = verts * float(radius) + np.asarray(center, dtype=np.float64)[None, :]
    return scaled, faces


def _l_prism_concave() -> tuple[np.ndarray, np.ndarray]:
    """Closed watertight non-convex L-shaped prism in [0,4]x[0,4]x[0,4] minus [2,4]x[2,4]x[0,4]."""
    # 6-vertex 2D L-polygon in XY (CCW): (0,0), (4,0), (4,2), (2,2), (2,4), (0,4)
    poly = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)]
    verts = [[x, y, 0.0] for x, y in poly] + [[x, y, 4.0] for x, y in poly]
    # Top (z=4, outward +Z) triangulated into 4 CCW triangles: (0,1,2), (0,2,3), (0,3,4), (0,4,5) -> shifted +6
    top = [[6, 7, 8], [6, 8, 9], [6, 9, 10], [6, 10, 11]]
    # Bottom (z=0, outward -Z): reversed
    bot = [[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 5, 4]]
    sides = []
    for i in range(6):
        j = (i + 1) % 6
        sides.append([i, j, j + 6])
        sides.append([i, j + 6, i + 6])
    return np.asarray(verts, dtype=np.float64), np.asarray(top + bot + sides, dtype=np.int64)


def _crossed_prisms(gap_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    va, fa = _box_mesh((-5.0, 5.0), (-1.0, 1.0), (-1.0, 1.0))
    rx = Rotation.from_euler("x", 45.0, degrees=True).as_matrix()
    va = va @ rx.T + np.array([0.0, 0.0, -12.0 - np.sqrt(2.0)], dtype=np.float64)

    vb, fb = _box_mesh((-1.0, 1.0), (-5.0, 5.0), (-1.0, 1.0))
    ry = Rotation.from_euler("y", 45.0, degrees=True).as_matrix()
    vb = vb @ ry.T + np.array([0.0, 0.0, -12.0 + gap_mm + np.sqrt(2.0)], dtype=np.float64)
    return va, fa, vb, fb


def test_sphere_to_box_clearance_touching_and_penetration() -> None:
    """Analytic sphere-to-box signed distance for positive, zero, and negative gaps."""
    box_v, box_f = _box_mesh((-8.0, 8.0), (-8.0, 8.0), (0.0, 6.0))
    radius = 3.0
    for gap_mm in (2.25, 0.0, -1.10):
        # Top pole of sphere sits at z = -gap_mm so z_box_min - z_pole = gap_mm.
        center = (0.0, 0.0, -radius - gap_mm)
        sph_v, sph_f = _octahedron_sphere(center, radius, subdivisions=3)
        res = signed_distance_mesh_to_mesh(sph_v, sph_f, box_v, box_f, contact_tolerance_mm=0.10)
        assert res.min_signed_distance_mm == pytest.approx(gap_mm, abs=1e-6)
        assert res.penetrating is (gap_mm < 0.0)
        assert res.max_penetration_mm == pytest.approx(max(0.0, -gap_mm), abs=1e-6)
        assert np.allclose(res.closest_crown_point_lps, (0.0, 0.0, -gap_mm), atol=1e-6)
        assert np.allclose(res.closest_other_point_lps, (0.0, 0.0, 0.0), atol=1e-6)


def test_penetrating_crossed_ridges_with_zero_vertices_inside() -> None:
    """Skew crossed ridges penetrating by 0.50 mm vertically (zero vertices inside either mesh)."""
    va, fa, vb, fb = _crossed_prisms(gap_mm=-0.50)
    res = signed_distance_mesh_to_mesh(va, fa, vb, fb, contact_tolerance_mm=0.10)
    expected_depth = 0.50 / np.sqrt(2.0)
    assert res.penetrating is True
    assert res.min_signed_distance_mm == pytest.approx(-expected_depth, abs=1e-4)
    assert res.max_penetration_mm == pytest.approx(expected_depth, abs=1e-4)
    # Witness points must be separated by exact penetration depth.
    dist_w = float(np.linalg.norm(np.asarray(res.closest_crown_point_lps) - np.asarray(res.closest_other_point_lps)))
    assert dist_w == pytest.approx(expected_depth, abs=1e-4)


def test_off_center_thin_post_piercing_large_plate_zero_vertices_inside() -> None:
    """Off-center post piercing a thin flat slab: 0 vertices of A in B, 0 vertices of B in A, 0 edges of A in B."""
    plate_v, plate_f = _box_mesh((-10.0, 10.0), (-10.0, 10.0), (-0.4, 0.4))

    # Case 1: Post half-width 0.50 > plate half-thickness 0.40 -> deepest is plate face interior at (2.5, -3.5, +-0.4) = -0.50 mm.
    wide_post_v, wide_post_f = _box_mesh((2.0, 3.0), (-4.0, -3.0), (-8.0, 8.0))
    res_wide = signed_distance_mesh_to_mesh(plate_v, plate_f, wide_post_v, wide_post_f, contact_tolerance_mm=0.10)
    assert res_wide.penetrating is True
    assert res_wide.min_signed_distance_mm == pytest.approx(-0.50, abs=1e-3)
    assert res_wide.max_penetration_mm == pytest.approx(0.50, abs=1e-3)

    # Case 2: Post half-width 0.30 < plate half-thickness 0.40 -> deepest is post vertical edges at z=0.0 = -0.40 mm.
    narrow_post_v, narrow_post_f = _box_mesh((2.0, 2.6), (-4.0, -3.4), (-8.0, 8.0))
    res_narrow = signed_distance_mesh_to_mesh(plate_v, plate_f, narrow_post_v, narrow_post_f, contact_tolerance_mm=0.10)
    assert res_narrow.penetrating is True
    assert res_narrow.min_signed_distance_mm == pytest.approx(-0.40, abs=1e-3)
    assert res_narrow.max_penetration_mm == pytest.approx(0.40, abs=1e-3)


def test_full_containment_both_directions() -> None:
    """Small box completely inside large box (tested symmetrically in both argument orders)."""
    outer_v, outer_f = _box_mesh((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0))
    inner_v, inner_f = _box_mesh((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0))

    # Inner crown inside outer box: deepest points on inner box are face centers at distance 4.0 from outer walls.
    res_in = signed_distance_mesh_to_mesh(inner_v, inner_f, outer_v, outer_f, contact_tolerance_mm=0.10)
    assert res_in.penetrating is True
    assert res_in.min_signed_distance_mm == pytest.approx(-4.0, abs=1e-3)
    # Entire surface of inner 2x2x2 cube (24 mm^2) has negative signed distance <= 0.10.
    assert res_in.contact_area_mm2 == pytest.approx(24.0, abs=1e-3)

    # Outer crown containing inner box: symmetric negative depth = -4.0.
    res_out = signed_distance_mesh_to_mesh(outer_v, outer_f, inner_v, inner_f, contact_tolerance_mm=0.10)
    assert res_out.penetrating is True
    assert res_out.min_signed_distance_mm == pytest.approx(-4.0, abs=1e-3)
    assert res_out.contact_area_mm2 == pytest.approx(0.0, abs=1e-4)


def test_winding_number_non_convex_notch_and_far_translation() -> None:
    """Generalized winding number accurately classifies concave notch as outside (0.0) and interior as 1.0."""
    lv, lf = _l_prism_concave()
    # Translate far from origin to test numerical stability.
    shift = np.array([1500.0, -2400.0, 3100.0], dtype=np.float64)
    accel = _MeshQueryAccel(lv + shift, lf)

    pts_local = np.array(
        [
            [1.0, 1.0, 2.0],   # strictly inside L-prism
            [3.0, 1.0, 2.0],   # strictly inside lower leg
            [1.0, 3.0, 2.0],   # strictly inside upper leg
            [3.0, 3.0, 2.0],   # strictly inside concave NOTCH (outside solid!)
            [-1.0, 2.0, 2.0],  # strictly outside bbox
        ],
        dtype=np.float64,
    )
    wn = accel.winding_numbers(pts_local + shift)
    assert wn == pytest.approx([1.0, 1.0, 1.0, 0.0, 0.0], abs=1e-9)

    # Small box sitting cleanly inside the concave notch (gap = 0.25 mm from both notch walls) is non-penetrating!
    notch_v, notch_f = _box_mesh((2.25, 3.75), (2.25, 3.75), (1.0, 3.0))
    res = signed_distance_mesh_to_mesh(notch_v + shift, notch_f, lv + shift, lf, contact_tolerance_mm=0.10)
    assert res.penetrating is False
    assert res.min_signed_distance_mm == pytest.approx(0.25, abs=1e-6)


def test_contact_area_exact_and_se3_invariant() -> None:
    """Contact area matches analytic 103.0 mm^2 and flush 99.0 mm^2 and stays SE(3)-invariant."""
    cv, cf = _box_mesh((-4.5, 4.5), (-5.5, 5.5), (-20.0, -12.0))
    ov_gap, of_gap = _box_mesh((-6.0, 6.0), (-7.0, 7.0), (-11.85, -3.85))
    ov_flush, of_flush = _box_mesh((-6.0, 6.0), (-7.0, 7.0), (-12.0, -4.0))

    res_base = signed_distance_mesh_to_mesh(cv, cf, ov_gap, of_gap, contact_tolerance_mm=0.25)
    assert res_base.contact_area_mm2 == pytest.approx(103.0, abs=1e-3)

    se3 = np.eye(4, dtype=np.float64)
    se3[:3, :3] = Rotation.from_euler("zyx", (37.0, -29.0, 14.0), degrees=True).as_matrix()
    se3[:3, 3] = np.array([-42.0, 19.5, 88.2], dtype=np.float64)
    assert_rigid(se3, name="contact_area_se3")

    res_rot = signed_distance_mesh_to_mesh(
        apply(se3, cv), cf, apply(se3, ov_gap), of_gap, contact_tolerance_mm=0.25
    )
    assert res_rot.contact_area_mm2 == pytest.approx(103.0, abs=1e-2)

    # Flush face touching with tol = 0.0 -> exact top face area 9.0 * 11.0 = 99.0 mm^2.
    res_flush = signed_distance_mesh_to_mesh(cv, cf, ov_flush, of_flush, contact_tolerance_mm=0.0)
    assert res_flush.penetrating is False
    assert res_flush.min_signed_distance_mm == pytest.approx(0.0, abs=1e-9)
    assert res_flush.contact_area_mm2 == pytest.approx(99.0, abs=1e-3)


def test_fail_closed_mixed_component_winding_and_inconsistent_half_edges() -> None:
    """Reject meshes with an inverted disconnected component or locally flipped face winding."""
    v1, f1 = _box_mesh((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0))     # vol = +1000
    v2, f2 = _box_mesh((10.0, 12.0), (0.0, 2.0), (0.0, 2.0))      # vol = +8
    f2_inv = f2[:, [0, 2, 1]] + len(v1)                           # vol = -8, total = +992 > 0!
    v_mix = np.vstack((v1, v2))
    f_mix = np.vstack((f1, f2_inv))

    other_v, other_f = _box_mesh((-5.0, 5.0), (-5.0, 5.0), (10.0, 15.0))
    with pytest.raises(CrownError):
        signed_distance_mesh_to_mesh(v_mix, f_mix, other_v, other_f, contact_tolerance_mm=0.10)

    # Flip a single triangle in a closed box -> inconsistent half-edges while total volume remains > 0.
    f_one_flipped = f1.copy()
    f_one_flipped[0] = f_one_flipped[0, [0, 2, 1]]
    with pytest.raises(CrownError):
        signed_distance_mesh_to_mesh(v1, f_one_flipped, other_v, other_f, contact_tolerance_mm=0.10)


def test_generate_virtual_crown_canonical_x_axis_and_fdi_validation() -> None:
    """Canonical fallback b_ref=(0,1,0) when |axis[0]|>=0.9, all permanent FDI, and bad FDI/vector rejection."""
    spec_x = VirtualCrownSpec(
        site_fdi=16,
        center_lps=(5.0, -3.0, 2.0),
        axis_lps=(1.0, 0.0, 0.0),
        buccolingual_mm=10.0,
        mesiodistal_mm=9.5,
        height_mm=7.5,
        buccolingual_dir_lps=None,
    )
    verts, faces = generate_virtual_crown(spec_x)
    assert check_mesh(verts, faces)["ok"] is True
    # For axis=(1,0,0) and buccolingual_dir_lps=None: b_hat=(0,1,0), m_hat=a x b=(0,0,1).
    rel = verts - np.array([5.0, -3.0, 2.0])
    assert float(rel[:, 1].max() - rel[:, 1].min()) == pytest.approx(10.0, abs=1e-9)
    assert float(rel[:, 2].max() - rel[:, 2].min()) == pytest.approx(9.5, abs=1e-9)
    assert float(rel[:, 0].max() - rel[:, 0].min()) == pytest.approx(7.5, abs=1e-9)

    # All 32 permanent FDI numbers accepted; deciduous / float / bool / out-of-range rejected.
    for q in (10, 20, 30, 40):
        for n in range(1, 9):
            s = VirtualCrownSpec(
                site_fdi=q + n,
                center_lps=(0.0, 0.0, 0.0),
                axis_lps=(0.0, 0.0, -1.0),
                buccolingual_mm=8.0,
                mesiodistal_mm=8.0,
                height_mm=7.0,
            )
            v_ok, f_ok = generate_virtual_crown(s)
            assert len(v_ok) > 0 and len(f_ok) > 0

    for bad_fdi in (0, 10, 19, 29, 51, 85, 46.0, "46"):
        with pytest.raises(CrownError):
            generate_virtual_crown(
                VirtualCrownSpec(
                    site_fdi=bad_fdi,  # type: ignore[arg-type]
                    center_lps=(0.0, 0.0, 0.0),
                    axis_lps=(0.0, 0.0, -1.0),
                    buccolingual_mm=8.0,
                    mesiodistal_mm=8.0,
                    height_mm=7.0,
                )
            )

    # Object-dtype array containing bool must be rejected.
    with pytest.raises(CrownError):
        generate_virtual_crown(
            VirtualCrownSpec(
                site_fdi=46,
                center_lps=np.array([True, 0.0, 0.0], dtype=object),  # type: ignore[arg-type]
                axis_lps=(0.0, 0.0, -1.0),
                buccolingual_mm=8.0,
                mesiodistal_mm=8.0,
                height_mm=7.0,
            )
        )


def test_generated_crown_round_trip_analyze_contacts(tmp_path: Path) -> None:
    """Generated crown written to OBJ works end-to-end through analyze_crown_contacts."""
    spec = VirtualCrownSpec(
        site_fdi=46,
        center_lps=(0.0, 0.0, -16.0),
        axis_lps=(0.0, 0.0, -1.0),
        buccolingual_mm=9.0,
        mesiodistal_mm=11.0,
        height_mm=8.0,
    )
    cv, cf = generate_virtual_crown(spec)
    # Occlusal peak is at (0, 0, -12.0); place opposing bottom at -10.75 -> gap = +1.25 mm.
    ov, of = _box_mesh((-6.0, 6.0), (-7.0, 7.0), (-10.75, -2.75))

    def _write_obj(path: Path, v: np.ndarray, f: np.ndarray) -> None:
        lines = [f"v {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}" for p in v]
        lines += [f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}" for t in f]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    c_path = tmp_path / "gen_crown.obj"
    o_path = tmp_path / "opp.obj"
    _write_obj(c_path, cv, cf)
    _write_obj(o_path, ov, of)

    res = analyze_crown_contacts(
        c_path,
        o_path,
        contact_tolerance_mm=0.10,
        min_size_mm=3.0,
        max_size_mm=50.0,
        spec=spec,
    )
    assert res.spec == spec
    assert res.occlusal_contact is not None
    assert res.occlusal_contact.min_signed_distance_mm == pytest.approx(1.25, abs=1e-4)
    assert res.occlusal_contact.penetrating is False
    assert res.mesial_contact is None
    assert res.distal_contact is None


def test_crown_module_python39_ast_and_numpy126_compatibility() -> None:
    """Verify ivn/crown.py parses cleanly under Python 3.9 grammar with no 3.10+ runtime features."""
    src_path = Path(crown_mod.__file__)
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path), feature_version=(3, 9))

    # Must have future annotations so PEP 604 type hints work on Python 3.9.
    has_future_ann = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    assert has_future_ann is True

    # Forbid Python 3.10+ keyword arguments in dataclass(...) and zip(...).
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "dataclass":
                kw_names = {kw.arg for kw in node.keywords}
                assert "slots" not in kw_names
                assert "kw_only" not in kw_names
            if isinstance(node.func, ast.Name) and node.func.id == "zip":
                kw_names = {kw.arg for kw in node.keywords}
                assert "strict" not in kw_names

    # Forbid NumPy 2.0-only API names.
    for forbidden in ("vecdot", "trapezoid", "np.strings"):
        assert forbidden not in source


def _prism_from_2d(
    poly_xy: list[tuple[float, float]],
    z0: float,
    z1: float,
    tris_2d: list[tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed watertight outward-oriented vertical prism from a 2D CCW polygon."""
    n = len(poly_xy)
    verts = [[x, y, z0] for x, y in poly_xy] + [[x, y, z1] for x, y in poly_xy]
    top = [[a + n, b + n, c + n] for a, b, c in tris_2d]
    bot = [[a, c, b] for a, b, c in tris_2d]
    sides = []
    for i in range(n):
        j = (i + 1) % n
        sides.append([i, j, j + n])
        sides.append([i, j + n, i + n])
    return np.asarray(verts, dtype=np.float64), np.asarray(top + bot + sides, dtype=np.int64)


def test_se3_invariance_off_center_post_piercing_slab_10_rotations() -> None:
    """Regression (A5-03bR #1): Off-center post piercing slab stays invariant at -0.500 mm across 10 random SE(3) transforms."""
    plate_v, plate_f = _box_mesh((-10.0, 10.0), (-10.0, 10.0), (-0.4, 0.4))
    post_v, post_f = _box_mesh((2.0, 3.0), (-4.0, -3.0), (-8.0, 8.0))
    rng = np.random.default_rng(2026)

    depths: list[float] = []
    for _ in range(10):
        se3 = np.eye(4, dtype=np.float64)
        se3[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        se3[:3, 3] = rng.uniform(-40.0, 40.0, size=3)
        assert_rigid(se3, name="se3_off_center_post")
        res = signed_distance_mesh_to_mesh(
            apply(se3, plate_v), plate_f, apply(se3, post_v), post_f, contact_tolerance_mm=0.10
        )
        assert res.penetrating is True
        assert res.min_signed_distance_mm == pytest.approx(-0.50, abs=2e-4)
        assert res.max_penetration_mm == pytest.approx(0.50, abs=2e-4)
        depths.append(res.min_signed_distance_mm)

    assert max(depths) - min(depths) < 2e-4


def test_interior_inradius_penetration_right_tri_prism_and_concave_l_prism() -> None:
    """Regression (A5-03bR #1): Strict face-interior maxima (right-triangular prism & concave L-prism)."""
    plate_v, plate_f = _box_mesh((-10.0, 10.0), (-10.0, 10.0), (-0.2, 0.2))

    # 1) Right isosceles triangular prism (legs 4x4) -> inradius = 4 - 2*sqrt(2) ~= 1.171573 mm.
    tri_v, tri_f = _prism_from_2d([(1.0, 1.0), (5.0, 1.0), (1.0, 5.0)], -5.0, 5.0, [(0, 1, 2)])
    gt_tri = -(4.0 - 2.0 * np.sqrt(2.0))
    res_tri = signed_distance_mesh_to_mesh(plate_v, plate_f, tri_v, tri_f, contact_tolerance_mm=0.10)
    assert res_tri.penetrating is True
    assert res_tri.min_signed_distance_mm == pytest.approx(gt_tri, abs=2e-4)

    # Verify same right-triangular prism under arbitrary SE(3) rotation.
    se3 = np.eye(4, dtype=np.float64)
    se3[:3, :3] = Rotation.from_euler("xyz", (31.0, -47.0, 19.0), degrees=True).as_matrix()
    se3[:3, 3] = np.array([15.0, -22.0, 8.0], dtype=np.float64)
    assert_rigid(se3, name="se3_right_tri_prism")
    res_tri_rot = signed_distance_mesh_to_mesh(
        apply(se3, plate_v), plate_f, apply(se3, tri_v), tri_f, contact_tolerance_mm=0.10
    )
    assert res_tri_rot.min_signed_distance_mm == pytest.approx(gt_tri, abs=2e-4)

    # 2) Concave L-prism [0,7]x[0,3] U [0,1.5]x[0,6] -> exact max inscribed radius = 1.500 mm.
    l_tris = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)]
    l15_v, l15_f = _prism_from_2d(
        [(0.0, 0.0), (7.0, 0.0), (7.0, 3.0), (1.5, 3.0), (1.5, 6.0), (0.0, 6.0)], -5.0, 5.0, l_tris
    )
    res_l15 = signed_distance_mesh_to_mesh(plate_v, plate_f, l15_v, l15_f, contact_tolerance_mm=0.10)
    assert res_l15.penetrating is True
    assert res_l15.min_signed_distance_mm == pytest.approx(-1.50, abs=2e-4)

    # 3) Symmetric concave L-prism [0,6]^2 \ [3,6]^2 -> corner inradius = 6 - 3*sqrt(2) ~= 1.757359 mm.
    l_sym_v, l_sym_f = _prism_from_2d(
        [(0.0, 0.0), (6.0, 0.0), (6.0, 3.0), (3.0, 3.0), (3.0, 6.0), (0.0, 6.0)], -5.0, 5.0, l_tris
    )
    gt_lsym = -(6.0 - 3.0 * np.sqrt(2.0))
    res_lsym = signed_distance_mesh_to_mesh(plate_v, plate_f, l_sym_v, l_sym_f, contact_tolerance_mm=0.10)
    assert res_lsym.penetrating is True
    assert res_lsym.min_signed_distance_mm == pytest.approx(gt_lsym, abs=2e-4)


def test_asymmetric_wedge_ridge_and_off_center_box_in_sphere_and_coplanar_nested() -> None:
    """Regression (A5-03bR #1): Asymmetric wedge vs ridge, off-center box in sphere, and coplanar nested boxes."""
    # 1) Asymmetric wedge (left slope +2, right slope -1) pierced by ridge bar at z=1.0 -> exact off-midpoint depth.
    w_poly = [(0.0, 0.0), (3.0, 0.0), (1.0, 2.0)]
    w_v = np.array([[x, -5.0, z] for x, z in w_poly] + [[x, 5.0, z] for x, z in w_poly], dtype=np.float64)
    w_f = np.array(
        [[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0]],
        dtype=np.int64,
    )
    bar_v, bar_f = _box_mesh((-4.0, 6.0), (-0.5, 0.5), (-0.5, 0.5))
    rx = Rotation.from_euler("x", 45.0, degrees=True).as_matrix()
    bar_v = bar_v @ rx.T + np.array([0.0, 0.0, 1.0 + np.sqrt(0.5)])
    gt_wedge = -3.0 / (np.sqrt(5.0) + 2.0 * np.sqrt(2.0))
    res_wedge = signed_distance_mesh_to_mesh(bar_v, bar_f, w_v, w_f, contact_tolerance_mm=0.10)
    assert res_wedge.penetrating is True
    assert res_wedge.min_signed_distance_mm == pytest.approx(gt_wedge, abs=2e-4)

    # 2) Off-center box inside sphere: deepest point lies in face interior at (0, 0, 1.0), not a vertex/centroid.
    sph_v, sph_f = _octahedron_sphere((0.0, 0.0, 0.0), 6.0, subdivisions=3)
    box_in_v, box_in_f = _box_mesh((-0.2, 1.8), (-0.3, 1.7), (1.0, 3.0))
    gt_sph = -float(_MeshQueryAccel(sph_v, sph_f).closest_points(np.array([[0.0, 0.0, 1.0]]))[0][0])
    res_sph = signed_distance_mesh_to_mesh(box_in_v, box_in_f, sph_v, sph_f, contact_tolerance_mm=0.10)
    assert res_sph.penetrating is True
    assert res_sph.min_signed_distance_mm == pytest.approx(gt_sph, abs=2e-4)

    # 3) Coplanar nested boxes (zero vertices strictly inside, exact interior wall depth = -0.50 mm).
    co_a_v, co_a_f = _box_mesh((0.0, 2.0), (0.0, 2.0), (0.0, 2.0))
    co_b_v, co_b_f = _box_mesh((0.5, 1.5), (0.5, 1.5), (0.0, 2.0))
    res_co = signed_distance_mesh_to_mesh(co_a_v, co_a_f, co_b_v, co_b_f, contact_tolerance_mm=0.10)
    assert res_co.penetrating is True
    assert res_co.min_signed_distance_mm == pytest.approx(-0.50, abs=2e-4)


def test_small_contact_patches_on_coarse_20x20_face() -> None:
    """Regression (A5-03bR #2): Small 1x1 mm (tol=0.01) and 0.3x0.3 mm (tol=0.0) patches on coarse 20x20 mm face."""
    coarse_v, coarse_f = _box_mesh((-10.0, 10.0), (-10.0, 10.0), (-5.0, 0.0))

    # 1x1 mm touching at z=0 with tol=0.01 -> exact 1.0 + 4*0.01 + pi*0.01^2 ~= 1.040314 mm^2.
    patch1_v, patch1_f = _box_mesh((2.0, 3.0), (-4.0, -3.0), (0.0, 2.0))
    res1 = signed_distance_mesh_to_mesh(coarse_v, coarse_f, patch1_v, patch1_f, contact_tolerance_mm=0.01)
    assert res1.penetrating is False
    assert res1.min_signed_distance_mm == pytest.approx(0.0, abs=1e-9)
    assert res1.contact_area_mm2 == pytest.approx(1.0 + 4.0 * 0.01 + np.pi * (0.01 ** 2), abs=5e-3)

    # 0.3x0.3 mm touching at z=0 with tol=0.0 -> exact 0.09 mm^2.
    patch2_v, patch2_f = _box_mesh((2.0, 2.3), (-4.0, -3.7), (0.0, 2.0))
    res2 = signed_distance_mesh_to_mesh(coarse_v, coarse_f, patch2_v, patch2_f, contact_tolerance_mm=0.0)
    assert res2.penetrating is False
    assert res2.min_signed_distance_mm == pytest.approx(0.0, abs=1e-9)
    assert res2.contact_area_mm2 == pytest.approx(0.09, abs=5e-3)


def test_dense_overlapping_meshes_above_50k_edge_pairs() -> None:
    """Regression (A5-03bR #3): Dense overlapping meshes (>50k edge pairs) preserve accurate penetration depth."""
    s1_v, s1_f = _octahedron_sphere((0.0, 0.0, 0.0), 5.0, subdivisions=3)  # 512 tris, 768 edges
    s2_v, s2_f = _octahedron_sphere((0.0, 0.0, 8.5), 5.0, subdivisions=3)  # 512 tris, 768 edges (589k pairs)
    gt_pole = -float(_MeshQueryAccel(s2_v, s2_f).closest_points(np.array([[0.0, 0.0, 5.0]]))[0][0])
    res = signed_distance_mesh_to_mesh(s1_v, s1_f, s2_v, s2_f, contact_tolerance_mm=0.10)
    assert res.penetrating is True
    assert res.min_signed_distance_mm == pytest.approx(gt_pole, abs=2e-4)


@pytest.mark.parametrize(
    "bad_bool_arr",
    [
        np.array(True),
        np.array(False),
        np.array(True, dtype=object),
        np.array([0.1]),
    ],
)
def test_fail_closed_0d_boolean_ndarray_rejected(tmp_path: Path, bad_bool_arr: np.ndarray) -> None:
    """Regression (A5-03bR #4): 0-d boolean ndarrays and non-scalar ndarrays raise CrownError everywhere."""
    v1, f1 = _box_mesh((-5.0, 5.0), (-5.0, 5.0), (-5.0, 0.0))
    v2, f2 = _box_mesh((-5.0, 5.0), (-5.0, 5.0), (1.0, 6.0))

    with pytest.raises(CrownError):
        signed_distance_mesh_to_mesh(v1, f1, v2, f2, contact_tolerance_mm=bad_bool_arr)  # type: ignore[arg-type]

    with pytest.raises(CrownError):
        generate_virtual_crown(
            VirtualCrownSpec(
                site_fdi=46,
                center_lps=(0.0, 0.0, 0.0),
                axis_lps=(0.0, 0.0, -1.0),
                buccolingual_mm=bad_bool_arr,  # type: ignore[arg-type]
                mesiodistal_mm=10.0,
                height_mm=8.0,
            )
        )

    def _write_obj(path: Path, v: np.ndarray, f: np.ndarray) -> None:
        lines = [f"v {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}" for p in v]
        lines += [f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}" for t in f]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    p1 = tmp_path / "m1.obj"
    p2 = tmp_path / "m2.obj"
    _write_obj(p1, v1, f1)
    _write_obj(p2, v2, f2)
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            p1, p2, contact_tolerance_mm=0.10, min_size_mm=bad_bool_arr, max_size_mm=50.0  # type: ignore[arg-type]
        )
    with pytest.raises(CrownError):
        analyze_crown_contacts(
            p1, p2, contact_tolerance_mm=0.10, min_size_mm=3.0, max_size_mm=bad_bool_arr  # type: ignore[arg-type]
        )

