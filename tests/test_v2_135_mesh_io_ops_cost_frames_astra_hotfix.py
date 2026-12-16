"""V2-135 regression tests closing all 7 XA-CORE-GEO4 findings (4 P1, 3 P2).

Covers:
- P1-7  (`ivn/mesh_io.py`): STL float32 orientation/volume inversion & collapsed direct writes.
- P1-8  (`ivn/mesh_ops.py`): `taubin_smooth` foldover/inversion & `mesh_topology_report` 1e200 overflow.
- P1-10 (`ivn/cost.py`): `present_options` fail-closed when `"approved"` key is omitted.
- P1-11 (`ivn/frames.py`): `assert_rigid` scale/perspective/`tol=True`/`tol=inf` rejection.
- P2-2  (`ivn/mesh_io.py`): `_finalize_mesh` mixed-bool, ASCII PLY integer bounds, OBJ `# ... \\`.
- P2-3  (`ivn/cost.py`): `graft_units` ambient Decimal isolation & exact `Fraction` handling.
- P2-5  (`ivn/frames.py`): `lps_to_ras_points`/`ras_to_lps_points`/`apply` exact `(N, 3)` validation.
"""
from __future__ import annotations

from collections import UserList, deque
import decimal
from decimal import Decimal
from fractions import Fraction
import math
from pathlib import Path
import struct
import warnings

import numpy as np
import pytest

from ivn import cost, frames, mesh_io, mesh_ops
from ivn.cost import CostError, graft_units, present_options
from ivn.frames import FrameError, apply, assert_rigid, inverse_rigid, lps_to_ras_points, ras_to_lps_points
from ivn.mesh_io import MeshIOError, _finalize_mesh, load_mesh, write_mesh, write_stl_binary
from ivn.mesh_ops import MeshOpsError, mesh_topology_report, taubin_smooth


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unit_tet() -> tuple[np.ndarray, np.ndarray]:
    """Outward-oriented unit tetrahedron with exact signed_volume = +1/6."""
    v = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ],
        dtype=np.int64,
    )
    return v, f


def _concave_l_fan() -> tuple[np.ndarray, np.ndarray]:
    """Open concave L-polygon fan with interior vertex 0 and all face normals pointing +z (min_nz >= 0.40)."""
    # Boundary forms an L-shape around interior vertex at (0.35, 0.35, 0.25); uniform neighbor mean lies
    # outside the concave notch around (1.0, 1.0), so smoothing moves vertex 0 past the notch edge.
    v = np.array(
        [
            [0.25, 0.25, 0.15],  # 0: interior vertex
            [0.0, 0.0, 0.0],     # 1
            [4.0, 0.0, 0.0],     # 2
            [4.0, 0.45, 0.0],    # 3
            [0.45, 0.45, 0.0],   # 4: concave reflex corner
            [0.45, 4.0, 0.0],    # 5
            [0.0, 4.0, 0.0],     # 6
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 4],
            [0, 4, 5],
            [0, 5, 6],
            [0, 6, 1],
        ],
        dtype=np.int64,
    )
    return v, f


# ---------------------------------------------------------------------------
# P1-7: Strict STL export & write_stl_binary float32 quantization safety
# ---------------------------------------------------------------------------

def test_p1_7_stl_float32_signed_volume_and_normal_inversion_rejected(tmp_path: Path) -> None:
    q = 2.0 ** -14
    v = np.array(
        [
            [0.0, 1000.0, 0.0],
            [1.0, 1000.0 + 0.51 * q, 0.0],
            [2.0, 1000.0 + 1.49 * q, 0.0],
            [0.0, 1000.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Outward-oriented closed tetrahedron: float64 signed volume is strictly positive (~+4.781e-6),
    # whereas float32 quantization at y=1000 mm inverts face 0 normal and flips signed volume negative!
    f = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ],
        dtype=np.int64,
    )
    rep64 = mesh_topology_report(v, f)
    assert rep64.is_closed_manifold is True
    assert rep64.signed_volume is not None and rep64.signed_volume > 0.0

    stl_strict = tmp_path / "inverted_strict.stl"
    with pytest.raises(MeshIOError):
        write_mesh(stl_strict, v, f, strict=True)
    assert not stl_strict.exists()

    stl_bin = tmp_path / "inverted_bin.stl"
    with pytest.raises(MeshIOError):
        write_stl_binary(stl_bin, v, f)
    assert not stl_bin.exists()

    # Exact float64 formats (PLY / OBJ) preserve positive signed volume without float32 distortion.
    for ext in (".ply", ".obj"):
        out = tmp_path / f"exact{ext}"
        assert write_mesh(out, v, f, strict=True) == 4
        lv, lf = load_mesh(out, strict=True)
        lrep = mesh_topology_report(lv, lf)
        assert lrep.signed_volume is not None and lrep.signed_volume > 0.0


def test_p1_7_write_stl_binary_rejects_float32_collapsed_triangle_and_writes_quantized_normals(
    tmp_path: Path,
) -> None:
    # 1e-5 mm triangle at y=1000 mm collapses to zero area in float32 (ULP ~ 6.1e-5).
    v_tiny = np.array(
        [
            [0.0, 1000.0, 0.0],
            [1e-5, 1000.0, 0.0],
            [0.0, 1000.0 + 1e-5, 0.0],
        ],
        dtype=np.float64,
    )
    f_tiny = np.array([[0, 1, 2]], dtype=np.int64)
    out_tiny = tmp_path / "tiny_1000mm.stl"
    with pytest.raises(MeshIOError):
        write_stl_binary(out_tiny, v_tiny, f_tiny)
    assert not out_tiny.exists()

    # Valid closed tetrahedron shifted by 1000 mm exports cleanly with stored normals matching float32 geometry.
    v_ok, f_ok = _unit_tet()
    v_ok = v_ok * 5.0 + np.array([1000.0, -1000.0, 1000.0])
    out_ok = tmp_path / "valid_1000mm.stl"
    assert write_stl_binary(out_ok, v_ok, f_ok) == 4
    raw = out_ok.read_bytes()
    n_tri = struct.unpack_from("<I", raw, 80)[0]
    assert n_tri == 4
    recs = np.frombuffer(raw[84:], dtype=mesh_io._STL_BINARY_DTYPE)
    for rec in recs:
        tri = rec["vertices"].astype(np.float64)
        c = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        c /= np.linalg.norm(c)
        n_stored = rec["normal"].astype(np.float64)
        assert float(np.dot(c, n_stored)) > 1.0 - 1e-5
    lv, lf = load_mesh(out_ok, strict=True)
    lrep = mesh_topology_report(lv, lf)
    assert lrep.is_closed_manifold and lrep.signed_volume is not None and lrep.signed_volume > 0.0


# ---------------------------------------------------------------------------
# P1-8: taubin_smooth foldover/volume-inversion & mesh_topology_report 1e200
# ---------------------------------------------------------------------------

def test_p1_8_taubin_smooth_rejects_concave_fan_foldover_and_closed_tet_inversion() -> None:
    # 1. Open concave L-polygon fan: interior vertex crosses reflex edge -> foldover rejected.
    v_fan, f_fan = _concave_l_fan()
    c0 = np.cross(v_fan[f_fan[:, 1]] - v_fan[f_fan[:, 0]], v_fan[f_fan[:, 2]] - v_fan[f_fan[:, 0]])
    nz0 = c0[:, 2] / np.linalg.norm(c0, axis=1)
    assert float(nz0.min()) > 0.40
    with pytest.raises(MeshOpsError):
        taubin_smooth(v_fan, f_fan, iterations=1, lam=0.5, mu=-0.53, fix_boundary=True)

    # 2. Closed unit tetrahedron with aggressive lam=0.8, mu=-0.85 -> volume inversion rejected (1 and 2 iters!).
    v_tet, f_tet = _unit_tet()
    assert mesh_topology_report(v_tet, f_tet).signed_volume == pytest.approx(1.0 / 6.0, rel=1e-12)
    for iters in (1, 2):
        with pytest.raises(MeshOpsError):
            taubin_smooth(v_tet, f_tet, iterations=iters, lam=0.8, mu=-0.85)


def test_p1_8_mesh_topology_report_rejects_1e200_overflow() -> None:
    v_tet, f_tet = _unit_tet()
    with pytest.raises(MeshOpsError):
        mesh_topology_report(v_tet * 1e200, f_tet)
    with pytest.raises(MeshOpsError):
        taubin_smooth(v_tet * 1e200, f_tet, iterations=1, lam=0.2, mu=-0.25)


# ---------------------------------------------------------------------------
# P1-10: present_options fail-closed when "approved" key is omitted
# ---------------------------------------------------------------------------

def test_p1_10_present_options_rejects_omitted_or_non_true_approved_key() -> None:
    with pytest.raises(CostError):
        present_options([{"id": "unapproved_opt", "total_vnd": 1_000_000}], budget_vnd=2_000_000)
    for bad_approved in (False, None, 1, "true", "yes"):
        with pytest.raises(CostError):
            present_options(
                [{"id": "bad_opt", "approved": bad_approved, "total_vnd": 1_000_000}],
                budget_vnd=2_000_000,
            )
    ok = present_options(
        [{"id": "approved_opt", "approved": True, "total_vnd": 1_000_000}],
        budget_vnd=2_000_000,
    )
    assert len(ok) == 1 and ok[0]["within_budget"] is True and ok[0]["approved"] is True


# ---------------------------------------------------------------------------
# P1-11: assert_rigid tightens scale, perspective bottom row, and tol checks
# ---------------------------------------------------------------------------

def test_p1_11_assert_rigid_rejects_small_scale_perspective_and_bad_tol() -> None:
    # 1.00005x scaling must be rejected at default tol=1e-6.
    with pytest.raises(FrameError):
        assert_rigid(np.diag([1.00005, 1.0, 1.0, 1.0]))

    # Perspective bottom row (even 1e-8 or 1e-13) must be rejected consistently with inverse_rigid.
    for eps in (1e-8, 1e-13, -1e-12):
        persp = np.eye(4, dtype=np.float64)
        persp[3, 0] = eps
        with pytest.raises(FrameError):
            assert_rigid(persp)

    # Boolean / infinite / NaN / non-positive / excessive tol must be rejected.
    singular = np.diag([0.0, 1.0, 1.0, 1.0])
    scaled2x = np.diag([2.0, 1.0, 1.0, 1.0])
    with pytest.raises(FrameError):
        assert_rigid(singular, tol=True)  # type: ignore[arg-type]
    with pytest.raises(FrameError):
        assert_rigid(scaled2x, tol=math.inf)
    for bad_tol in (False, math.nan, 0.0, -1e-6, 0.01, "1e-6"):
        with pytest.raises(FrameError):
            assert_rigid(np.eye(4), tol=bad_tol)  # type: ignore[arg-type]

    # Genuine rigid transform at 1000 mm and its inverse pass cleanly.
    th = math.radians(37.0)
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = [[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]]
    m[:3, 3] = [1000.0, -1000.0, 1000.0]
    assert_rigid(m)
    inv_m = inverse_rigid(m)
    assert np.allclose(inv_m @ m, np.eye(4), atol=1e-12)


# ---------------------------------------------------------------------------
# P2-2: _finalize_mesh mixed bools, ASCII PLY integer bounds, OBJ `# ... \`
# ---------------------------------------------------------------------------

def test_p2_2_finalize_mesh_rejects_mixed_bools(tmp_path: Path) -> None:
    with pytest.raises(MeshIOError):
        _finalize_mesh([[0, 0, 0], [1, 0, 0], [0, True, 0]], [[0, 1, 2]])  # type: ignore[arg-type]
    with pytest.raises(MeshIOError):
        _finalize_mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, True, 2]])  # type: ignore[arg-type]
    with pytest.raises(MeshIOError):
        write_stl_binary(tmp_path / "mixbool.stl", [[0, 0, 0], [1, 0, 0], [0, True, 0]], [[0, 1, 2]])  # type: ignore[arg-type]


def test_p2_2_ascii_ply_enforces_integer_type_bounds(tmp_path: Path) -> None:
    bad_uchar = (
        "ply\nformat ascii 1.0\n"
        "element vertex 3\nproperty uchar x\nproperty uchar y\nproperty uchar z\n"
        "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        "0 0 0\n256 0 0\n0 1 0\n"
        "3 0 1 2\n"
    )
    p_bad = tmp_path / "uchar_overflow.ply"
    p_bad.write_text(bad_uchar, encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(p_bad)

    bad_neg_uchar = bad_uchar.replace("256 0 0", "-1 0 0")
    p_neg = tmp_path / "uchar_neg.ply"
    p_neg.write_text(bad_neg_uchar, encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(p_neg)

    good_uchar = bad_uchar.replace("256 0 0", "255 0 0")
    p_ok = tmp_path / "uchar_ok.ply"
    p_ok.write_text(good_uchar, encoding="utf-8")
    v, f = load_mesh(p_ok, strict=True)
    assert v.shape == (3, 3) and v[1, 0] == 255.0 and f.shape == (1, 3)


def test_p2_2_obj_comment_trailing_backslash_does_not_swallow_next_face(tmp_path: Path) -> None:
    obj_text = (
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 1 0\n"
        "v 1 1 0\n"
        "f 1 2 3\n"
        "# note \\\n"
        "f 2 4 3\n"
    )
    p = tmp_path / "comment_backslash.obj"
    p.write_text(obj_text, encoding="utf-8")
    v, f = load_mesh(p, strict=True)
    assert v.shape == (4, 3)
    assert f.shape == (2, 3)

    # Genuine line continuation outside comments still works cleanly.
    obj_cont = (
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 1 0\n"
        "f 1 2 \\\n"
        "3 # trailing inline comment\n"
    )
    p_cont = tmp_path / "valid_cont.obj"
    p_cont.write_text(obj_cont, encoding="utf-8")
    vc, fc = load_mesh(p_cont, strict=True)
    assert vc.shape == (3, 3) and fc.shape == (1, 3)


# ---------------------------------------------------------------------------
# P2-3: graft_units ambient Decimal precision isolation & exact Fraction
# ---------------------------------------------------------------------------

def test_p2_3_graft_units_isolated_decimal_precision_and_exact_fraction() -> None:
    with decimal.localcontext() as ctx:
        ctx.prec = 10
        assert graft_units(math.nextafter(0.5, 1.0)) == 2
        assert graft_units(math.nextafter(0.5, 0.0)) == 1
        assert graft_units(0.5) == 1

    # Exact Fraction strictly > 0.5 that rounds down to 0.5 in float64 must return 2!
    assert graft_units(Fraction(2**53 + 1, 2**54)) == 2
    assert graft_units(Fraction(10**100 + 1, 2 * 10**100)) == 2
    assert graft_units(Fraction(1, 2)) == 1
    assert graft_units(Fraction(0, 1)) == 0
    with pytest.raises(CostError):
        graft_units(Fraction(-1, 2))
    # Decimal remains rejected per WP-13 / test_cost_extra contract.
    with pytest.raises(CostError):
        graft_units(Decimal("0.5"))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# P2-5: lps_to_ras_points / ras_to_lps_points / apply exact (N, 3) shapes
# ---------------------------------------------------------------------------

def test_p2_5_frames_points_reject_silent_broadcast_and_non_finite() -> None:
    for bad_pts in (
        [[1.0], [2.0]],
        [1.0, 2.0],
        [[1.0, 2.0]],
        [[1.0, 2.0, 3.0, 4.0]],
        np.zeros((2, 2, 3)),
        [[1.0, float("nan"), 0.0]],
        [[1.0, float("inf"), 0.0]],
        [[True, 0.0, 0.0]],
    ):
        with pytest.raises(FrameError):
            lps_to_ras_points(bad_pts)
        with pytest.raises(FrameError):
            ras_to_lps_points(bad_pts)
        with pytest.raises(FrameError):
            apply(np.eye(4), bad_pts)

    # Valid (3,), (N, 3), and empty (0, 3) inputs continue working cleanly.
    p1 = lps_to_ras_points([1.0, 2.0, 3.0])
    assert p1.shape == (1, 3) and np.allclose(p1, [[-1.0, -2.0, 3.0]])
    p0 = lps_to_ras_points(np.empty((0, 3), dtype=np.float64))
    assert p0.shape == (0, 3)
    a0 = apply(np.eye(4), np.empty((0, 3), dtype=np.float64))
    assert a0.shape == (0, 3)


# ---------------------------------------------------------------------------
# AUDIT-V2135 R2 Regressions: P1-1 (unwelded STL soup), P2-1 (frames), P2-2 (mesh_ops)
# ---------------------------------------------------------------------------

def test_r2_p1_1_unwelded_closed_stl_soup_signed_volume_inversion_rejected(tmp_path: Path) -> None:
    """AUDIT-V2135 P1-1: unwelded closed STL soup must not bypass strict float32 signed-volume sign-flip check."""
    q = 2.0 ** -14
    v = np.array(
        [
            [0.0, 0.0, 1000.0],
            [10.0, 0.0, 1000.0],
            [5.0, 10.0, 1000.0 + q],
            [5.0, 10.0 / 3.0, 1000.0 + 0.34 * q],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ],
        dtype=np.int64,
    )
    # Confirm counterexample invariants: all 4 face normals stay same-side, while closed signed volume flips sign!
    v32 = v.astype(np.float32).astype(np.float64)
    c64 = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    c32 = np.cross(v32[f[:, 1]] - v32[f[:, 0]], v32[f[:, 2]] - v32[f[:, 0]])
    assert float(np.einsum("ij,ij->i", c64, c32).min()) > 0.0
    assert mesh_topology_report(v, f).signed_volume > 0.0
    assert mesh_topology_report(v32, f).signed_volume < 0.0

    # Exact unwelded triangle soup (plus -0.0 duplicate vertex variant).
    v_soup = v[f].reshape(-1, 3).copy()
    v_soup[0, 0] = -0.0
    f_soup = np.arange(12, dtype=np.int64).reshape(4, 3)

    for label, verts, faces in (("indexed", v, f), ("unwelded_soup", v_soup, f_soup)):
        out_wm = tmp_path / f"{label}_wm.stl"
        with pytest.raises(MeshIOError):
            write_mesh(out_wm, verts, faces, strict=True)
        assert not out_wm.exists()

        out_bin = tmp_path / f"{label}_bin.stl"
        with pytest.raises(MeshIOError):
            write_stl_binary(out_bin, verts, faces, strict=True)
        assert not out_bin.exists()

    # strict=False archival mode remains intact; float64 PLY/OBJ preserve positive signed volume.
    out_arch = tmp_path / "soup_archival.stl"
    assert write_mesh(out_arch, v_soup, f_soup, strict=False) == 4
    out_ply = tmp_path / "soup_exact.ply"
    assert write_mesh(out_ply, v_soup, f_soup, strict=True) == 4


def test_r2_p2_1_frames_rejects_iterable_bools_and_apply_overflow() -> None:
    """AUDIT-V2135 P2-1: deque/UserList bools & 1e308 apply overflow must raise FrameError cleanly."""
    for bad_pts in (
        deque([[True, 1.0, 2.0]]),
        UserList([[True, 1.0, 2.0]]),
        deque([np.bool_(True), 1.0, 2.0]),
        UserList([1.0, np.bool_(False), 2.0]),
    ):
        with pytest.raises(FrameError):
            lps_to_ras_points(bad_pts)
        with pytest.raises(FrameError):
            ras_to_lps_points(bad_pts)
        with pytest.raises(FrameError):
            apply(np.eye(4), bad_pts)

    bad_mat_rows = [[True, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    for bad_mat in (deque(bad_mat_rows), UserList(bad_mat_rows)):
        with pytest.raises(FrameError):
            assert_rigid(bad_mat)  # type: ignore[arg-type]
        with pytest.raises(FrameError):
            frames.lps_to_ras_matrix(bad_mat)  # type: ignore[arg-type]
        with pytest.raises(FrameError):
            inverse_rigid(bad_mat)  # type: ignore[arg-type]
        with pytest.raises(FrameError):
            apply(bad_mat, [[1.0, 2.0, 3.0]])  # type: ignore[arg-type]

    # apply overflow on finite 1e308 inputs must raise FrameError with zero RuntimeWarning.
    m_huge = np.eye(4, dtype=np.float64)
    m_huge[0, 0] = 1e308
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(FrameError):
            apply(m_huge, [[1e308, 0.0, 0.0]])
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    # assert_rigid must also fail closed when huge rotation entries produce NaN in R @ R.T or det(R).
    m_nan_prod = np.eye(4, dtype=np.float64)
    m_nan_prod[:2, :2] = [[1e200, 1e200], [1e200, 1e200]]
    with warnings.catch_warnings(record=True) as caught_r:
        warnings.simplefilter("always")
        with pytest.raises(FrameError):
            assert_rigid(m_nan_prod)
    assert [w for w in caught_r if issubclass(w.category, RuntimeWarning)] == []


def test_r2_p2_2_mesh_ops_rejects_bool_area_tol_and_handles_1e_70_taubin_smooth() -> None:
    """AUDIT-V2135 P2-2: bool area_tol_mm2 rejected; 1e-70 closed tet does not spuriously fail in taubin_smooth."""
    v_tet, f_tet = _unit_tet()
    for bad_tol in (True, False, np.bool_(True), np.bool_(False), "0.0"):
        with pytest.raises(MeshOpsError):
            mesh_topology_report(v_tet, f_tet, area_tol_mm2=bad_tol)  # type: ignore[arg-type]

    # Valid tiny 1e-70 closed tet: vb ~ 1.67e-211, vb * v_cur would underflow to 0.0, but sign comparison succeeds.
    v_tiny = v_tet * 1e-70
    res_pos = taubin_smooth(v_tiny, f_tet, iterations=2, lam=0.3, mu=-0.31)
    assert res_pos.volume_before is not None and res_pos.volume_before > 0.0
    assert res_pos.volume_after is not None and res_pos.volume_after > 0.0
    assert res_pos.relative_volume_change is not None and math.isfinite(res_pos.relative_volume_change)

    # Aggressive smoothing that genuinely inverts the 1e-70 closed tet must STILL raise MeshOpsError.
    with pytest.raises(MeshOpsError):
        taubin_smooth(v_tiny, f_tet, iterations=1, lam=0.8, mu=-0.85)

    # Inward-oriented 1e-70 closed tet (vb < 0): valid smoothing preserves negative sign; inversion fails.
    f_in = f_tet[:, [0, 2, 1]]
    res_neg = taubin_smooth(v_tiny, f_in, iterations=2, lam=0.3, mu=-0.31)
    assert res_neg.volume_before is not None and res_neg.volume_before < 0.0
    assert res_neg.volume_after is not None and res_neg.volume_after < 0.0
    with pytest.raises(MeshOpsError):
        taubin_smooth(v_tiny, f_in, iterations=1, lam=0.8, mu=-0.85)


# ---------------------------------------------------------------------------
# AUDIT-V2135R R3 Regressions: P1-1R (per-component STL float32 volume checks)
# ---------------------------------------------------------------------------

def _box_mesh(origin: tuple[float, float, float], size: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Outward-oriented closed axis-aligned box with exact signed volume = prod(size)."""
    ox, oy, oz = origin
    sx, sy, sz = size
    v = np.array(
        [
            [ox, oy, oz],
            [ox + sx, oy, oz],
            [ox + sx, oy + sy, oz],
            [ox, oy + sy, oz],
            [ox, oy, oz + sz],
            [ox + sx, oy, oz + sz],
            [ox + sx, oy + sy, oz + sz],
            [ox, oy + sy, oz + sz],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int64,
    )
    return v, f


def _inverting_z1000_tet() -> tuple[np.ndarray, np.ndarray]:
    """Closed outward tet at z=1000 whose normals stay same-side in float32 while signed volume flips negative."""
    q = 2.0 ** -14
    v = np.array(
        [
            [0.0, 0.0, 1000.0],
            [10.0, 0.0, 1000.0],
            [5.0, 10.0, 1000.0 + q],
            [5.0, 10.0 / 3.0, 1000.0 + 0.34 * q],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ],
        dtype=np.int64,
    )
    return v, f


def _combine_meshes(*meshes: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    offset = 0
    for v, f in meshes:
        verts_list.append(v)
        faces_list.append(f + offset)
        offset += len(v)
    return np.vstack(verts_list), np.vstack(faces_list)


def _to_unwelded_soup(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v_soup = v[f].reshape(-1, 3).copy()
    f_soup = np.arange(len(v_soup), dtype=np.int64).reshape(-1, 3)
    return v_soup, f_soup


def test_r3_p1_1r_multi_component_closed_stl_inversion_rejected(tmp_path: Path) -> None:
    """AUDIT-V2135R P1-1R: healthy box must not mask inverting closed tet in indexed or unwelded-soup STL."""
    v_box, f_box = _box_mesh((100.0, 100.0, 0.0), (10.0, 10.0, 10.0))
    v_tet, f_tet = _inverting_z1000_tet()
    assert mesh_topology_report(v_box, f_box).signed_volume == pytest.approx(1000.0, rel=1e-12)

    v_idx, f_idx = _combine_meshes((v_box, f_box), (v_tet, f_tet))
    # Confirm global signed volume stays strongly positive (~+1000.0) in both float64 and float32.
    assert mesh_io._recentered_signed_volume(v_idx, f_idx) > 999.0
    assert mesh_io._recentered_signed_volume(v_idx.astype(np.float32).astype(np.float64), f_idx) > 999.0

    v_soup, f_soup = _to_unwelded_soup(v_idx, f_idx)
    assert v_soup[36, 0] == 0.0
    v_soup[36, 0] = -0.0

    # Hybrid: indexed healthy box + unwelded inverting tet soup.
    v_tet_soup, f_tet_soup = _to_unwelded_soup(v_tet, f_tet)
    v_hyb, f_hyb = _combine_meshes((v_box, f_box), (v_tet_soup, f_tet_soup))

    # Pinch-vertex shared (box corner coincides with tet vertex 0 at (0, 0, 1000), no shared edge).
    v_box_pinch, f_box_pinch = _box_mesh((-10.0, -10.0, 990.0), (10.0, 10.0, 10.0))
    v_pinch, f_pinch = _to_unwelded_soup(*_combine_meshes((v_box_pinch, f_box_pinch), (v_tet, f_tet)))

    # Inward-oriented inverting tet (vol64 < 0 -> vol32 > 0) paired with healthy box.
    v_rev, f_rev = _combine_meshes((v_box, f_box), (v_tet, f_tet[:, [0, 2, 1]]))

    for label, verts, faces in (
        ("indexed", v_idx, f_idx),
        ("unwelded_soup", v_soup, f_soup),
        ("hybrid_indexed_and_soup", v_hyb, f_hyb),
        ("pinch_vertex_soup", v_pinch, f_pinch),
        ("inward_tet_indexed", v_rev, f_rev),
    ):
        out_wm = tmp_path / f"mc_{label}_wm.stl"
        with pytest.raises(MeshIOError):
            write_mesh(out_wm, verts, faces, strict=True)
        assert not out_wm.exists()

        out_bin = tmp_path / f"mc_{label}_bin.stl"
        with pytest.raises(MeshIOError):
            write_stl_binary(out_bin, verts, faces, strict=True)
        assert not out_bin.exists()

    # strict=False archival mode and float64 PLY/OBJ remain intact.
    assert write_mesh(tmp_path / "mc_arch_idx.stl", v_idx, f_idx, strict=False) == 16
    assert write_mesh(tmp_path / "mc_arch_soup.stl", v_soup, f_soup, strict=False) == 16
    for ext in (".ply", ".obj"):
        assert write_mesh(tmp_path / f"mc_exact{ext}", v_idx, f_idx, strict=True) == 16


def test_r3_p1_1r_mixed_closed_and_open_stl_inversion_rejected(tmp_path: Path) -> None:
    """AUDIT-V2135R P1-1R: adding an unrelated open triangle must not bypass closed-component volume checks."""
    v_tet, f_tet = _inverting_z1000_tet()
    v_open = np.array([[200.0, 0.0, 0.0], [201.0, 0.0, 0.0], [200.0, 1.0, 0.0]], dtype=np.float64)
    f_open = np.array([[0, 1, 2]], dtype=np.int64)
    v_box, f_box = _box_mesh((100.0, 100.0, 0.0), (10.0, 10.0, 10.0))

    v_mix5, f_mix5 = _combine_meshes((v_tet, f_tet), (v_open, f_open))
    v_mix5_soup, f_mix5_soup = _to_unwelded_soup(v_mix5, f_mix5)
    v_mix17, f_mix17 = _combine_meshes((v_box, f_box), (v_tet, f_tet), (v_open, f_open))
    v_mix17_soup, f_mix17_soup = _to_unwelded_soup(v_mix17, f_mix17)

    for label, verts, faces in (
        ("tet_plus_open_idx", v_mix5, f_mix5),
        ("tet_plus_open_soup", v_mix5_soup, f_mix5_soup),
        ("box_tet_open_idx", v_mix17, f_mix17),
        ("box_tet_open_soup", v_mix17_soup, f_mix17_soup),
    ):
        out_wm = tmp_path / f"mix_{label}_wm.stl"
        with pytest.raises(MeshIOError):
            write_mesh(out_wm, verts, faces, strict=True)
        assert not out_wm.exists()

        out_bin = tmp_path / f"mix_{label}_bin.stl"
        with pytest.raises(MeshIOError):
            write_stl_binary(out_bin, verts, faces, strict=True)
        assert not out_bin.exists()

    # strict=False archival mode still writes all faces cleanly.
    assert write_mesh(tmp_path / "mix5_arch.stl", v_mix5_soup, f_mix5_soup, strict=False) == 5
    assert write_mesh(tmp_path / "mix17_arch.stl", v_mix17_soup, f_mix17_soup, strict=False) == 17


def test_r3_p1_1r_healthy_multi_component_and_mixed_open_stl_pass(tmp_path: Path) -> None:
    """Healthy multi-component closed and closed+open STLs continue passing strict export."""
    v_b1, f_b1 = _box_mesh((100.0, 100.0, 0.0), (10.0, 10.0, 10.0))
    v_b2, f_b2 = _box_mesh((130.0, 100.0, 0.0), (10.0, 10.0, 10.0))
    v_open = np.array([[200.0, 0.0, 0.0], [201.0, 0.0, 0.0], [200.0, 1.0, 0.0]], dtype=np.float64)
    f_open = np.array([[0, 1, 2]], dtype=np.int64)

    v_two, f_two = _combine_meshes((v_b1, f_b1), (v_b2, f_b2))
    v_two_soup, f_two_soup = _to_unwelded_soup(v_two, f_two)
    for label, verts, faces in (("idx", v_two, f_two), ("soup", v_two_soup, f_two_soup)):
        out = tmp_path / f"healthy_two_{label}.stl"
        assert write_mesh(out, verts, faces, strict=True) == 24
        lv, lf = load_mesh(out, strict=True)
        assert len(lf) == 24
        rep = mesh_topology_report(lv, lf)
        assert rep.is_closed_manifold is True
        assert rep.signed_volume == pytest.approx(2000.0, rel=1e-5)

    v_bo, f_bo = _combine_meshes((v_b1, f_b1), (v_open, f_open))
    v_bo_soup, f_bo_soup = _to_unwelded_soup(v_bo, f_bo)
    for label, verts, faces in (("idx", v_bo, f_bo), ("soup", v_bo_soup, f_bo_soup)):
        out = tmp_path / f"healthy_box_open_{label}.stl"
        assert write_mesh(out, verts, faces, strict=True) == 13
        lv, lf = load_mesh(out, strict=True)
        assert len(lf) == 13
