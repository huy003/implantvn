"""S3-PERF-2 (Opus Step 2 R2-1..R2-6): Exact regular N-gon prism SDF & hybrid crown SDF in ``ivn.crown_tibase``.

Covers:
1. R2-1: Exact regular N-gon prism SDF (NOT smooth circular cylinder) matching ``cylinder_mesh`` phase
   (``ang = k * 2*pi/N``) and ``_rotation(d)`` frame, in both axis-aligned (``+axis`` / ``-axis``)
   and tilted manual-axis prism frames, including ``_Z_NUDGE`` and open clipped-soup parity.
2. R2-2: Strict provenance gate via frozen ``DraftTiBasePrism`` + bit-identical ``cylinder_mesh`` regeneration
   (``np.array_equal`` on vertices & faces), NEVER geometric detection: untokenized meshes, forged tokens/subclasses,
   1-ULP vertex edits, anti-rotation flats, notches/grooves, and imported STLs MUST fall back to exact mesh SDF.
3. R2-3: Equivalence proof (``max|Δφ| <= 1e-5 mm`` inside band, identical sign outside ``|φ| <= 1e-6``,
   identical end-to-end ``screw_channel_check``/``wall_check``/``closed``/``n_components``/``euler``, volume Δ <= 0.1%).
4. R2-4: Hybrid compact-crown ``numpy`` SDF strictly when ``params.sdf_backend is None``; explicit overrides honoured.
5. R2-5: Per-call ``vtk_band(max_edge=0.5, block=8)`` parity with global ``mesh_offset._VTK_MASK_EDGE_MM`` untouched.
6. R2-6: Preset ``spacing_mm == 0.1`` locked and unchanged.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from ivn.crown_tibase import (
    CrownTiBaseError,
    DraftTiBasePrism,
    ScrewChannelSpec,
    _chimney_field,
    _is_compact_crown_for_numpy,
    _prism_sdf_f64,
    _rotation,
    _verify_draft_tibase_prism,
    _vtk_band_signed_field,
    build_crown_on_tibase,
    cylinder_mesh,
    load_crown_tibase_params,
)
from ivn.mesh_offset import _VTK_MASK_EDGE_MM, signed_distance_grid, vtk_available
from tests.crown_tibase_meshes import params, uv_sphere, z_cylinder


def _box_mesh(lx: float, ly: float, lz: float, center=(0.0, 0.0, 0.0)):
    hx, hy, hz = 0.5 * lx, 0.5 * ly, 0.5 * lz
    cx, cy, cz = center
    v = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return v, f


def _cylinder_with_pushed_flat(radius: float, z0: float, z1: float, flat_depth: float, sides: int = 100):
    v, f = z_cylinder(radius, z0, z1, sides=sides)
    v = v.copy()
    x_cut = radius - flat_depth
    mask = v[:, 0] > x_cut
    assert np.any(mask)
    v[mask, 0] = x_cut
    return v, f


# --------------------------------------------------------------------------------------------------
# 1. R2-1: Exact Regular N-gon Prism SDF (Aligned & Tilted Prism Frames)
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sides", [6, 64, 100])
def test_r2_1_exact_ngon_prism_sdf_matches_mesh_not_smooth_cylinder(sides: int):
    """Exact regular N-gon prism SDF matches ``signed_distance_grid`` (and beats smooth cylinder by sagitta)."""
    radius, length = 2.0, 4.0
    center = (0.37, -0.41, 2.15)
    direction = (0.0, 0.0, 1.0)
    v, f = cylinder_mesh(radius, length, center, direction, sides=sides)
    tok = DraftTiBasePrism(radius=radius, length=length, center=center, direction=direction, sides=sides)
    prism = _verify_draft_tibase_prism(tok, v, f, np.zeros(3), np.eye(3))
    assert prism is not None

    origin = np.array([-2.83, -3.51, -1.03], dtype=np.float64)
    s = 0.25
    shape = (26, 26, 26)
    w = 1.2
    phi_f64 = _prism_sdf_f64(origin, s, shape, prism)
    phi_fast = np.clip(phi_f64, -w, w).astype(np.float32)
    phi_ref = signed_distance_grid(v, f, origin=origin, shape=shape, spacing_mm=s, band_mm=w, backend="numpy").phi

    # Inside band: exact |phi| match to float32 ULP (<= 2e-6 mm << 1e-5 mm R2-3 gate)
    in_band = np.abs(phi_fast) < w - 1e-4
    assert in_band.any()
    max_abs_err = float(np.max(np.abs(np.abs(phi_fast[in_band].astype(np.float64)) - np.abs(phi_ref[in_band].astype(np.float64)))))
    assert max_abs_err <= 2e-6, f"sides={sides} max_abs_err={max_abs_err}"
    # Signed parity everywhere beyond _inside_by_winding's shifted-ray ambiguity radius (0.25 * s)
    far = in_band & (np.abs(phi_fast) >= 0.25 * s)
    assert far.any()
    assert np.array_equal(phi_fast[far] < 0.0, phi_ref[far] < 0.0)
    max_err = float(np.max(np.abs(phi_fast[far].astype(np.float64) - phi_ref[far].astype(np.float64))))
    assert max_err <= 2e-6, f"sides={sides} max_err={max_err}"

    # Verify exact apothem at edge midpoint (proving regular N-gon prism, NOT outward-biased smooth cylinder!)
    alpha = math.pi / sides
    apothem = radius * math.cos(alpha)
    # In prism local frame (d=(0,0,1)), _rotation([0,0,1]) maps prism-x to -y_world, prism-y to +x_world;
    # at prism center (u=0, v=0, z=center[2]), exact distance to nearest wall is -apothem!
    center_grid = _prism_sdf_f64(
        np.array([center[0], center[1], center[2]], dtype=np.float64),
        1.0, (1, 1, 1), prism,
    )
    assert float(center_grid[0, 0, 0]) == pytest.approx(-apothem, abs=1e-12)
    if sides == 100:
        # Smooth cylinder would give -radius (-2.0); exact 100-gon prism gives -2.0 * cos(pi/100) (~ -1.999013)
        assert abs(float(center_grid[0, 0, 0]) - (-radius)) == pytest.approx(radius * (1.0 - math.cos(alpha)), abs=1e-12)


@pytest.mark.parametrize(
    "axis,origin_lps,sign_flip",
    [
        ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), 1.0),
        ((0.3, -0.4, 0.8660254), (14.2, -31.7, 52.8), -1.0),  # antiparallel like draft_tibase_inputs
        ((-0.5, 0.6, -0.6244998), (-25.0, 40.5, -18.3), 1.0),
    ],
)
def test_r2_1_chimney_field_aligned_prism_parity_se3(axis, origin_lps, sign_flip):
    """Axis-aligned DraftTiBasePrism chimney matches exact mesh _chimney_field across SE(3) poses (R2-1/R2-3)."""
    ax = np.asarray(axis, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    o = np.asarray(origin_lps, dtype=np.float64)
    helper = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    cyl_center = tuple((o + ax * 2.0 + np.cross(ax, helper) * 0.25).tolist())
    cyl_dir = tuple((ax * sign_flip).tolist())
    tok = DraftTiBasePrism(radius=1.85, length=4.0, center=cyl_center, direction=cyl_dir, sides=100)
    tv_w, tf = cylinder_mesh(tok.radius, tok.length, tok.center, tok.direction, tok.sides)
    R = _rotation(ax)
    tv_l = (tv_w - o) @ R
    prism = _verify_draft_tibase_prism(tok, tv_w, tf, o, R)
    assert prism is not None

    h = float(tv_l[:, 2].max())
    z0 = h - 0.05
    ztop = h + 2.5
    s = 0.25
    w = 1.0
    origin = tv_l.min(axis=0) - np.array([1.23, 1.19, 1.27])
    shape = (24, 24, 34)

    used_fast = []
    phi_fast = _chimney_field(tv_l, tf, z0, ztop, origin, s, shape, w, 600_000_000, None, used_fast, verified_prism=prism)
    used_ref = []
    phi_ref = _chimney_field(tv_l, tf, z0, ztop, origin, s, shape, w, 600_000_000, "numpy", used_ref)

    assert used_fast == ["analytic_prism"]
    assert set(used_ref) == {"numpy"}
    # Exact magnitude parity everywhere inside band <= 1e-5 mm
    in_band = np.abs(phi_fast) < w - 1e-4
    max_abs_err = float(np.max(np.abs(np.abs(phi_fast[in_band].astype(np.float64)) - np.abs(phi_ref[in_band].astype(np.float64)))))
    assert max_abs_err <= 5e-6, f"SE(3) |phi| max_abs_err={max_abs_err}"
    # Exact sign parity beyond _inside_by_winding's shifted-ray ambiguity band (0.25 * s)
    far = in_band & (np.abs(phi_fast) >= 0.25 * s)
    assert far.any()
    assert np.array_equal(phi_fast[far] < 0.0, phi_ref[far] < 0.0)
    max_signed_err = float(np.max(np.abs(phi_fast[far].astype(np.float64) - phi_ref[far].astype(np.float64))))
    assert max_signed_err <= 5e-6


def test_r2_1_tilted_manual_axis_prism_evaluated_in_prism_own_frame():
    """R2-1: When prism axis is tilted 15 deg from abutment axis (manual-axis auto case), evaluate in prism's own frame."""
    abut_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ang = math.radians(15.0)
    prism_dir = (math.sin(ang), 0.0, math.cos(ang))
    tok = DraftTiBasePrism(radius=1.8, length=4.0, center=(0.1, -0.2, 2.0), direction=prism_dir, sides=100)
    tv_w, tf = cylinder_mesh(tok.radius, tok.length, tok.center, tok.direction, tok.sides)
    o = np.zeros(3, dtype=np.float64)
    R = _rotation(abut_axis)
    tv_l = (tv_w - o) @ R
    prism = _verify_draft_tibase_prism(tok, tv_w, tf, o, R)
    assert prism is not None
    assert abs(float(prism.rot_local_to_prism[2, 2])) < 1.0 - 1e-3

    # (a) Exact tilted-prism SDF matches signed_distance_grid <= 5e-6 mm
    origin = tv_l.min(axis=0) - np.array([1.11, 1.17, 1.13])
    s = 0.25
    shape = (26, 24, 30)
    w = 1.0
    phi_p = np.clip(_prism_sdf_f64(origin, s, shape, prism), -w, w).astype(np.float32)
    phi_m = signed_distance_grid(tv_l, tf, origin=origin, shape=shape, spacing_mm=s, band_mm=w, backend="numpy").phi
    in_band = np.abs(phi_p) < w - 1e-4
    max_abs = float(np.max(np.abs(np.abs(phi_p[in_band].astype(np.float64)) - np.abs(phi_m[in_band].astype(np.float64)))))
    assert max_abs <= 5e-6

    # (b) Composite _chimney_field with tilted prism matches exact mesh reference
    h = float(tv_l[:, 2].max())
    z0 = h - 0.15
    ztop = h + 1.5
    used_fast = []
    phi_fast = _chimney_field(tv_l, tf, z0, ztop, origin, s, shape, w, 600_000_000, None, used_fast, verified_prism=prism)
    used_ref = []
    phi_ref = _chimney_field(tv_l, tf, z0, ztop, origin, s, shape, w, 600_000_000, "numpy", used_ref)
    assert "analytic_prism" in used_fast
    in_b = np.abs(phi_fast) < w - 1e-4
    max_abs_ch = float(np.max(np.abs(np.abs(phi_fast[in_b].astype(np.float64)) - np.abs(phi_ref[in_b].astype(np.float64)))))
    assert max_abs_ch <= 1e-5
    far = in_b & (np.abs(phi_fast) >= 0.25 * s)
    assert np.array_equal(phi_fast[far] < 0.0, phi_ref[far] < 0.0)


# --------------------------------------------------------------------------------------------------
# 2. R2-2: Strict Provenance Gate (Never Geometric Detection!)
# --------------------------------------------------------------------------------------------------
def test_r2_2_provenance_gate_rejects_untokenized_forged_and_mutated_meshes():
    """R2-2: Untokenized cylinders, forged tokens, subclasses, and 1-ULP or flat-mutated meshes MUST be rejected."""
    tok = DraftTiBasePrism(radius=2.0, length=4.0, center=(0.0, 0.0, 2.0), direction=(0.0, 0.0, 1.0), sides=100)
    tv, tf = cylinder_mesh(tok.radius, tok.length, tok.center, tok.direction, tok.sides)
    o, R = np.zeros(3), np.eye(3)

    # Exact token matches bit-identically
    assert _verify_draft_tibase_prism(tok, tv, tf, o, R) is not None

    # Forged tuple / dict / subclass MUST be rejected (strict type(token) is DraftTiBasePrism)
    assert _verify_draft_tibase_prism((2.0, 4.0, (0, 0, 2.0), (0, 0, 1.0), 100), tv, tf, o, R) is None
    assert _verify_draft_tibase_prism({"radius": 2.0}, tv, tf, o, R) is None

    class _ForgedPrism(DraftTiBasePrism):
        pass

    forged_sub = _ForgedPrism(radius=2.0, length=4.0, center=(0.0, 0.0, 2.0), direction=(0.0, 0.0, 1.0), sides=100)
    assert _verify_draft_tibase_prism(forged_sub, tv, tf, o, R) is None

    # Invalid token fields (NaN / bool / negative) -> rejected safely without crashing
    assert _verify_draft_tibase_prism(DraftTiBasePrism(float("nan"), 4.0, (0, 0, 2), (0, 0, 1), 100), tv, tf, o, R) is None
    assert _verify_draft_tibase_prism(DraftTiBasePrism(-1.0, 4.0, (0, 0, 2), (0, 0, 1), 100), tv, tf, o, R) is None

    # 1-ULP vertex perturbation -> MUST reject
    tv_1ulp = tv.copy()
    tv_1ulp[0, 0] = np.nextafter(tv_1ulp[0, 0], np.inf)
    assert _verify_draft_tibase_prism(tok, tv_1ulp, tf, o, R) is None

    # Anti-rotation flat / notch -> MUST reject
    tv_flat, tf_flat = _cylinder_with_pushed_flat(2.0, 0.0, 4.0, flat_depth=0.05, sides=100)
    assert _verify_draft_tibase_prism(tok, tv_flat, tf_flat, o, R) is None

    # Reordered faces -> MUST reject
    tf_swap = tf.copy()
    tf_swap[0], tf_swap[1] = tf[1].copy(), tf[0].copy()
    assert _verify_draft_tibase_prism(tok, tv, tf_swap, o, R) is None

    # End-to-end: an EXACT cylinder passed WITHOUT _analytic_tibase MUST NOT take analytic_prism (no geometric detection!)
    crown = uv_sphere(4.5, (0.0, 0.0, 2.0), n_lat=16, n_lon=16)
    res_no_tok = build_crown_on_tibase(
        *crown, tv, tf, axis_lps=(0, 0, 1), axis_origin_lps=(0, 0, 0),
        params=params(spacing_mm=0.15, chimney_reach="crown_top"),
    )
    assert "analytic_prism" not in res_no_tok.verification["sdf_backend"]


def test_r2_2_anti_rotation_flat_tibase_preserves_flat_geometry_even_if_stale_token_passed():
    """Even if a caller mistakenly passes a stale DraftTiBasePrism alongside a flat-sided Ti-base, bit-check rejects it."""
    crown = uv_sphere(4.5, (0.0, 0.0, 2.0), n_lat=16, n_lon=32)
    tb_flat = _cylinder_with_pushed_flat(2.0, 0.0, 3.5, flat_depth=0.45, sides=64)
    stale_tok = DraftTiBasePrism(radius=2.0, length=3.5, center=(0.0, 0.0, 1.75), direction=(0.0, 0.0, 1.0), sides=64)
    p = params(spacing_mm=0.15, chimney_reach="crown_top")
    res = build_crown_on_tibase(
        *crown, *tb_flat, axis_lps=(0, 0, 1), axis_origin_lps=(0, 0, 0), params=p, _analytic_tibase=stale_tok
    )
    assert "analytic_prism" not in res.verification["sdf_backend"]
    assert res.closed and res.n_components == 1
    # Socket lumen on +X side sits near x = 2.0 - 0.45 + 0.05 = 1.60 mm (flat preserved!)
    v = res.vertices_lps
    flat_patch = (v[:, 2] > 0.8) & (v[:, 2] < 2.8) & (v[:, 0] > 1.2) & (v[:, 0] < 2.3) & (np.abs(v[:, 1]) < 0.35)
    assert flat_patch.sum() > 10
    assert float(np.median(v[flat_patch, 0])) == pytest.approx(1.60, abs=0.15)


# --------------------------------------------------------------------------------------------------
# 3. R2-4 & R2-5 & R2-6: Hybrid Compact Crown SDF, Explicit Overrides, Per-Call max_edge, Locked Preset
# --------------------------------------------------------------------------------------------------
def test_r2_4_compact_crown_numpy_selector_boundaries():
    origin = np.array([-7.0, -7.0, -3.0], dtype=np.float64)
    s = 0.1
    shape = (130, 130, 130)
    w = 3.0 * s

    # Compact low-face crown (F=512, compact edges) -> True
    cv_small, cf_small = uv_sphere(5.0, (0.0, 0.0, 3.0), n_lat=17, n_lon=16)
    assert cf_small.shape[0] <= 1024
    assert _is_compact_crown_for_numpy(cv_small, cf_small, origin, s, shape, w, 600_000_000) is True

    # High-face crown (F=5040 > 1024) -> False
    cv_hi, cf_hi = uv_sphere(5.0, (0.0, 0.0, 3.0), n_lat=36, n_lon=72)
    assert cf_hi.shape[0] > 1024
    assert _is_compact_crown_for_numpy(cv_hi, cf_hi, origin, s, shape, w, 600_000_000) is False

    # Long-edge box (F=12, edge 10 mm > 4.0 mm) -> False
    bv, bf = _box_mesh(10.0, 10.0, 10.0, center=(0.0, 0.0, 3.0))
    assert _is_compact_crown_for_numpy(bv, bf, origin, s, shape, w, 600_000_000) is False

    # Tight pair-eval budget -> False
    assert _is_compact_crown_for_numpy(cv_small, cf_small, origin, s, shape, w, 100) is False


def test_r2_4_explicit_sdf_backend_always_honoured_and_invalid_fails_closed():
    crown = uv_sphere(4.5, (0.0, 0.0, 2.0), n_lat=16, n_lon=16)  # F=480 compact
    tok = DraftTiBasePrism(radius=1.8, length=3.5, center=(0.0, 0.0, 1.75), direction=(0.0, 0.0, 1.0), sides=64)
    tb = cylinder_mesh(tok.radius, tok.length, tok.center, tok.direction, tok.sides)

    # Invalid backend still fails closed even with valid token
    with pytest.raises(CrownTiBaseError):
        build_crown_on_tibase(
            *crown, *tb, axis_lps=(0, 0, 1), axis_origin_lps=(0, 0, 0),
            params=params(spacing_mm=0.15, chimney_reach="tibase_top", sdf_backend="not_a_backend"),
            _analytic_tibase=tok,
        )

    # Explicit "numpy" honours override (no analytic_prism)
    res_np = build_crown_on_tibase(
        *crown, *tb, axis_lps=(0, 0, 1), axis_origin_lps=(0, 0, 0),
        params=params(spacing_mm=0.15, chimney_reach="tibase_top", sdf_backend="numpy"),
        _analytic_tibase=tok,
    )
    assert res_np.verification["sdf_backend"] == "numpy"

    # Default sdf_backend=None activates analytic_prism + compact crown numpy
    res_none = build_crown_on_tibase(
        *crown, *tb, axis_lps=(0, 0, 1), axis_origin_lps=(0, 0, 0),
        params=params(spacing_mm=0.15, chimney_reach="tibase_top", sdf_backend=None),
        _analytic_tibase=tok,
    )
    assert res_none.verification["sdf_backend"] == "analytic_prism,numpy"

    if vtk_available():
        res_vtk = build_crown_on_tibase(
            *crown, *tb, axis_lps=(0, 0, 1), axis_origin_lps=(0, 0, 0),
            params=params(spacing_mm=0.15, chimney_reach="tibase_top", sdf_backend="vtk_band"),
            _analytic_tibase=tok,
        )
        assert res_vtk.verification["sdf_backend"] == "vtk_band"
        assert res_none.volume_mm3 == pytest.approx(res_vtk.volume_mm3, rel=1e-4)


def test_r2_5_and_r2_6_global_mask_edge_and_preset_locked():
    """R2-5: global mesh_offset._VTK_MASK_EDGE_MM stays 1.0; R2-6: preset spacing_mm stays 0.1."""
    assert _VTK_MASK_EDGE_MM == 1.0
    p = load_crown_tibase_params(gap_mm=0.05)
    assert p.spacing_mm == pytest.approx(0.1)
    assert p.chimney_reach == "tibase_top"


# --------------------------------------------------------------------------------------------------
# 4. R2-3: End-to-End Equivalence Proof (Tilted SE(3) + Screw Channel + Wall Check)
# --------------------------------------------------------------------------------------------------
def test_r2_3_build_crown_on_tibase_e2e_equivalence_tilted_se3():
    """End-to-end build_crown_on_tibase with DraftTiBasePrism matches explicit numpy reference identically."""
    ax = np.array([0.22, -0.31, 0.92493243], dtype=np.float64)
    ax /= np.linalg.norm(ax)
    org = np.array([15.0, -22.5, 10.0], dtype=np.float64)
    R = _rotation(ax)

    cv_local, cf = uv_sphere(4.5, (0.0, 0.0, 4.5), n_lat=16, n_lon=16)  # compact F=480, z in [0, 9]
    cv_wld = cv_local @ R.T + org
    # Antiparallel 100-gon prism matching draft_tibase_inputs convention: z in [0, 4]
    tok = DraftTiBasePrism(
        radius=1.8, length=4.0, center=tuple((org + ax * 2.0).tolist()), direction=tuple((-ax).tolist()), sides=100
    )
    tv_wld, tf = cylinder_mesh(tok.radius, tok.length, tok.center, tok.direction, tok.sides)
    ch = ScrewChannelSpec(2.4, 6.0, tuple(org + ax * 7.0), tuple(ax))

    p_auto = params(spacing_mm=0.15, chimney_reach="tibase_top", screw_channel_enabled=True)
    p_ref = replace(p_auto, sdf_backend="numpy")

    r_auto = build_crown_on_tibase(
        cv_wld, cf, tv_wld, tf, axis_lps=ax, axis_origin_lps=org, params=p_auto, screw_channel=ch, _analytic_tibase=tok
    )
    r_ref = build_crown_on_tibase(
        cv_wld, cf, tv_wld, tf, axis_lps=ax, axis_origin_lps=org, params=p_ref, screw_channel=ch
    )

    assert r_auto.verification["sdf_backend"] == "analytic_prism,numpy"
    assert r_ref.verification["sdf_backend"] == "numpy"
    assert r_auto.closed and r_ref.closed
    assert r_auto.n_components == r_ref.n_components == 1
    assert r_auto.euler == r_ref.euler
    assert r_auto.volume_mm3 == pytest.approx(r_ref.volume_mm3, rel=1e-3)  # R2-3: <= 0.1%
    assert r_auto.verification["min_wall_mm"] == pytest.approx(r_ref.verification["min_wall_mm"], abs=1e-3)
    assert r_auto.verification["screw_channel_through"] is True
    assert r_auto.verification["screw_channel_through"] == r_ref.verification["screw_channel_through"]
    assert r_auto.verification["screw_channel_min_clearance_radius_mm"] == pytest.approx(
        r_ref.verification["screw_channel_min_clearance_radius_mm"], abs=1e-3
    )


@pytest.mark.skipif(not vtk_available(), reason="requires VTK (PythonSlicer runtime)")
def test_r2_5_vtk_band_max_edge_05_parity_on_arbitrary_tibase():
    """R2-5: Per-call vtk_band(max_edge=0.5, block=8) matches exact numpy signed_distance_grid on a flat-sided Ti-base."""
    v, f = _cylinder_with_pushed_flat(2.0, 0.0, 4.0, flat_depth=0.35, sides=64)
    origin = np.array([-3.1, -3.1, -1.2], dtype=np.float64)
    s = 0.25
    shape = (26, 26, 28)
    w = 1.0
    phi_vtk = _vtk_band_signed_field(v, f, origin, s, shape, w, 600_000_000)
    phi_np = signed_distance_grid(v, f, origin=origin, shape=shape, spacing_mm=s, band_mm=w, backend="numpy").phi
    max_err = float(np.max(np.abs(phi_vtk.astype(np.float64) - phi_np.astype(np.float64))))
    assert max_err <= 2e-5, f"vtk_band(0.5) vs numpy max_err={max_err}"
    assert np.array_equal(phi_vtk < 0.0, phi_np < 0.0)


def test_r2_1_tiny_tilt_not_misclassified_as_aligned():
    """Lossy 1 - |R[2,2]| <= 1e-12 let sin(theta)=1.3e-6 exceed 1e-5 mm on a 20 mm prism."""
    theta = 1.3e-6
    tok = DraftTiBasePrism(2.0, 20.0, (0.0, 0.0, 10.0), (math.sin(theta), 0.0, math.cos(theta)), sides=100)
    tv, tf = cylinder_mesh(tok.radius, tok.length, tok.center, tok.direction, tok.sides)
    prism = _verify_draft_tibase_prism(tok, tv, tf, np.zeros(3), np.eye(3))
    assert prism is not None

    origin = np.array([-3.0, -3.0, 18.5], dtype=np.float64)
    shape = (14, 14, 4)
    s, w = 0.5, 1.5
    phi_p = np.clip(_prism_sdf_f64(origin, s, shape, prism), -w, w).astype(np.float64)
    phi_m = signed_distance_grid(tv, tf, origin=origin, shape=shape, spacing_mm=s, band_mm=w, backend="numpy").phi
    in_b = np.abs(phi_m) < w - 1e-4
    assert float(np.max(np.abs(np.abs(phi_p[in_b]) - np.abs(phi_m[in_b].astype(np.float64))))) <= 1e-5

    uf, ur = [], []
    pf = _chimney_field(tv, tf, 19.5, 22.0, origin, s, shape, w, 600_000_000, None, uf, verified_prism=prism)
    pr = _chimney_field(tv, tf, 19.5, 22.0, origin, s, shape, w, 600_000_000, "numpy", ur)
    assert len(uf) == 2 and uf[0] == "analytic_prism"
    ib = np.abs(pr) < w - 1e-4
    assert float(np.max(np.abs(np.abs(pf[ib].astype(np.float64)) - np.abs(pr[ib].astype(np.float64))))) <= 1e-5
    far = ib & (np.abs(pr) >= 0.25 * s)
    assert far.any()
    assert np.array_equal(pf[far] < 0.0, pr[far] < 0.0)
    assert float(np.max(np.abs(pf[far].astype(np.float64) - pr[far].astype(np.float64)))) <= 1e-5
    # Verify exact analytic sign right near the tilted wall at (-2, 0, 19.5): strictly outside (+1.235e-5 mm)
    assert pf[2, 6, 2] > 0.0


def test_r2_2_mutable_token_snapshot_and_py39_ast():
    """Token verification snapshots mutable containers before regeneration; files stay Py3.9 clean."""
    import ast
    from pathlib import Path

    ctr = [0.0, 0.0, 2.0]
    dr = [0.0, 0.0, 1.0]
    tok = DraftTiBasePrism(2.0, 4.0, ctr, dr, sides=100)
    tv, tf = cylinder_mesh(2.0, 4.0, (0.0, 0.0, 2.0), (0.0, 0.0, 1.0), sides=100)
    spec = _verify_draft_tibase_prism(tok, tv, tf, np.zeros(3), np.eye(3))
    assert spec is not None
    ctr[0] = 999.0
    assert spec.center_local[0] == 0.0
    assert _verify_draft_tibase_prism(tok, tv, tf, np.zeros(3), np.eye(3)) is None

    # Also verify odd/even N-gon exact distance with _rotation helper-switch axis (|x| >= 0.9)
    for sides in (3, 5, 7):
        ax = np.array([0.95, 0.1, 0.2], dtype=np.float64)
        ax /= np.linalg.norm(ax)
        ot = DraftTiBasePrism(1.7, 3.8, (1.0, -2.0, 3.0), tuple((-ax).tolist()), sides=sides)
        v_o, f_o = cylinder_mesh(ot.radius, ot.length, ot.center, ot.direction, ot.sides)
        R = _rotation(ax)
        v_l = v_o @ R
        sp = _verify_draft_tibase_prism(ot, v_o, f_o, np.zeros(3), R)
        assert sp is not None
        org = v_l.min(axis=0) - 0.8
        pp = _prism_sdf_f64(org, 0.5, (11, 11, 11), sp)
        pm = signed_distance_grid(v_l, f_o, origin=org, shape=(11, 11, 11), spacing_mm=0.5, band_mm=10.0, backend="numpy").phi
        assert float(np.max(np.abs(np.abs(pp) - np.abs(pm.astype(np.float64))))) <= 1e-5

    repo_root = Path(__file__).resolve().parents[1]
    for rel in ("ivn/crown_tibase.py", "tests/test_s3_perf_2_tibase_sdf_fast.py"):
        src = (repo_root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"bare except in {rel}:{node.lineno}"
                assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), (
                    f"except: pass in {rel}:{node.lineno}"
                )
