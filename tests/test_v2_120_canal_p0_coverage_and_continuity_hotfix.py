"""V2-120 — Regression & adversarial tests closing XA-CORE-GEO1 Astra findings in ivn/canal.py.

Covers:
- P0-1: Certified 100% source-component coverage in centerline_from_mask (elliptical canal,
  coarse control_spacing arc, detached component isolation, uncertified fail-closed,
  real_lower & real_upper 3-hop farthest-center coverage = 0 missed voxels).
- P1-2: 3D connected-component & transverse-corridor chain binding in canal_continuity_from_mask
  (Astra disconnected-label repro, fat decoy, full-length decoy, stepping-stone ladder,
  window_mm=0 terminal hijack, ambiguous parallel canals fail-closed vs explicit path=).
- P1-3: Overflow-safe max-abs vector normalization and non-collapsed segment verification in
  implant_canal_clearance_mm & implant_canal_clearance_from_implant.
- SE(3) 1000 mm rigid-motion invariance across all three fixes.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
SLICER_ROOT = ROOT / "slicer" / "ImplantVN"
if str(SLICER_ROOT) not in sys.path:
    sys.path.insert(0, str(SLICER_ROOT))

from ivn.canal import (  # noqa: E402
    CanalError,
    CanalPath,
    POLYLINE_TOL_MM,
    _min_gap,
    canal_continuity_from_mask,
    canal_to_labelmap,
    centerline_from_mask,
    evaluate_anterior_loop_safety_zone,
    implant_canal_clearance_from_implant,
    implant_canal_clearance_mm,
)
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.geom.geometry import Implant, LabelMap  # noqa: E402
from ivn.geom.grid import GeometryError  # noqa: E402
from ivn.pano import ArchCurve  # noqa: E402
from ivn.safety_link import CanalSafetyConfig, SafetyLinkConfig, measure_safety  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _se3_pose_1000mm(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q * d[None, :]
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] = -rot[:, 0]
    t = rng.normal(size=3)
    t = t / float(np.linalg.norm(t)) * 1000.0
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rot
    pose[:3, 3] = t
    return pose


def _xy_se3_pose_1000mm(angle_rad: float, tx: float = 600.0, ty: float = -800.0, tz: float = 100.0) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    pose = np.eye(4, dtype=np.float64)
    pose[0, 0], pose[0, 1] = c, -s
    pose[1, 0], pose[1, 1] = s, c
    pose[:3, 3] = [tx, ty, tz]
    return pose


def _apply_se3_pts(pose: np.ndarray, pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim == 1:
        return pose[:3, :3] @ arr + pose[:3, 3]
    return (pose[:3, :3] @ arr.T).T + pose[:3, 3]


def _astra_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Astra P0-1 grid: 0.25 isotropic, zero origin, shape (81, 121, 161)."""
    sp = 0.25
    aff = np.diag([sp, sp, sp, 1.0]).astype(np.float64)
    nk, nj, ni = 81, 121, 161
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    x = ii * sp - 20.0
    y = jj * sp - 10.0
    z = kk * sp - 10.0
    return aff, x, y, z


def _astra_p12_arch_and_gap_mask() -> tuple[ArchCurve, np.ndarray]:
    """Exact Astra P1-2 straight lower arch (i,3,10) i=0..40 and gapped mask (i,3,3) missing 8..12."""
    pts = np.column_stack([np.arange(41, dtype=np.float64), np.full(41, 3.0), np.full(41, 10.0)])
    arch = ArchCurve(
        control_points_lps=pts,
        sample_s_mm=np.arange(41, dtype=np.float64),
        sample_points_lps=pts,
        sample_tangents_lps=np.tile([1.0, 0.0, 0.0], (41, 1)),
        sample_buccal_normals_lps=np.tile([0.0, -1.0, 0.0], (41, 1)),
        arc_length_mm=40.0,
        midline_s_mm=20.0,
        arch_jaw="lower",
    )
    mask = np.zeros((20, 20, 41), dtype=bool)
    for i in range(2, 19):
        if not (8 <= i <= 12):
            mask[3, 3, i] = True
    return arch, mask


def _real_bundles_available() -> bool:
    root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not root:
        default_dir = ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
        if all((default_dir / k / "manifest.json").is_file() for k in ("real_lower", "real_upper")):
            os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = str(default_dir)
            return True
        return False
    return all((Path(root) / k / "manifest.json").is_file() for k in ("real_lower", "real_upper"))


# ===========================================================================
# 1. P0-1: Certified 100% source-component coverage in centerline_from_mask
# ===========================================================================


def test_p0_1a_astra_elliptical_canal_zero_missed_and_collision() -> None:
    """Astra P0-1 Repro A: elliptical canal must cover 11,583/11,583 voxels and report COLLISION."""
    aff, x, y, z = _astra_grid()
    mask = (np.abs(x) <= 10.0) & (((y / 4.0) ** 2 + (z / 0.75) ** 2) <= 1.0)
    assert int(mask.sum()) == 11583
    lm = LabelMap(mask, aff)

    path = centerline_from_mask(lm, (10.0, 10.0, 10.0), (30.0, 10.0, 10.0))
    assert path.source == "from_mask"
    assert path.provenance["confirmed"] is False
    assert path.provenance["mask_coverage_certified"] is True
    assert path.provenance["source_component_voxels"] == 11583
    assert path.provenance["missed_source_voxels"] == 0
    assert path.provenance["max_voxel_coverage_residual_mm"] <= 1e-9

    # Rasterization across multiple polyline tolerances covers 100% of source voxels
    for tol in (0.002, POLYLINE_TOL_MM, 0.1):
        rast = canal_to_labelmap(path, lm, allow_clip=True, polyline_tol_mm=tol)
        assert int(np.count_nonzero(mask & ~rast.data)) == 0

    # Implant at (20, 15), r=1.5, z=6..14 overlaps ellipse (reaches y=14) by 0.50 mm
    clr = implant_canal_clearance_mm(
        path, platform_lps=(20.0, 15.0, 6.0), axis=(0.0, 0.0, 1.0), length_mm=8.0, radius_mm=1.5
    )
    assert clr.collides is True
    assert clr.clearance_mm <= -0.50

    qc = evaluate_anterior_loop_safety_zone(
        implant_platform_lps=(20.0, 15.0, 6.0),
        implant_apex_lps=(20.0, 15.0, 14.0),
        implant_radius_mm=1.5,
        canal_path=path,
        foramen_end="end",
        anterior_loop_extension_mm=2.0,
        foramen_radius_mm=1.0,
        min_safety_margin_mm=1.0,
    )
    assert qc.collides is True
    assert qc.status == "COLLISION"
    assert qc.canal_clearance_mm <= -0.50


@pytest.mark.parametrize("cspace", [22.0, 1e5])
def test_p0_1b_astra_coarse_arc_adaptive_controls_zero_missed_and_collision(cspace: float) -> None:
    """Astra P0-1 Repro B: coarse control_spacing=22 (and extreme 1e5) refines controls -> 0 missed & COLLISION."""
    aff, x, y, z = _astra_grid()
    mask = ((np.hypot(x, y) - 10.0) ** 2 + z ** 2 <= 1.0) & (y >= 0.0)
    assert int(mask.sum()) == 6099
    lm = LabelMap(mask, aff)

    path = centerline_from_mask(lm, (10.0, 10.0, 10.0), (30.0, 10.0, 10.0), control_spacing_mm=cspace)
    assert path.provenance["mask_coverage_certified"] is True
    assert path.provenance["missed_source_voxels"] == 0
    assert path.provenance["adaptive_controls_added"] > 0
    assert path.n_points > 2
    # Radius must stay tight (~1..2.5 mm), NOT bloated to ~11 mm chord error
    assert float(np.max(path.conservative_radii_mm)) < 3.0

    rast = canal_to_labelmap(path, lm, allow_clip=True)
    assert int(np.count_nonzero(mask & ~rast.data)) == 0

    clr = implant_canal_clearance_mm(
        path, platform_lps=(20.0, 20.0, 6.0), axis=(0.0, 0.0, 1.0), length_mm=8.0, radius_mm=1.5
    )
    assert clr.collides is True
    assert clr.clearance_mm < -2.5

    qc = evaluate_anterior_loop_safety_zone(
        implant_platform_lps=(20.0, 20.0, 6.0),
        implant_apex_lps=(20.0, 20.0, 14.0),
        implant_radius_mm=1.5,
        canal_path=path,
        foramen_end="end",
        anterior_loop_extension_mm=2.0,
        foramen_radius_mm=1.0,
        min_safety_margin_mm=1.0,
    )
    assert qc.collides is True
    assert qc.status == "COLLISION"


def test_p0_1_detached_island_does_not_bloat_source_component() -> None:
    """Only the 26-connected source component containing start/end is certified; detached noise is ignored."""
    sp = 0.5
    aff = np.diag([sp, sp, sp, 1.0]).astype(np.float64)
    kk, jj, ii = np.meshgrid(np.arange(41), np.arange(61), np.arange(61), indexing="ij")
    x, y, z = ii * sp, jj * sp, kk * sp
    canal = (x >= 5.0) & (x <= 25.0) & ((y - 10.0) ** 2 + (z - 10.0) ** 2 <= 1.5 ** 2)
    # Detached noise blob 15 mm away in Y
    island = ((x - 15.0) ** 2 + (y - 25.0) ** 2 + (z - 10.0) ** 2) <= 2.0 ** 2
    assert not bool((canal & island).any())
    lm = LabelMap(canal | island, aff)

    path = centerline_from_mask(lm, (6.0, 10.0, 10.0), (24.0, 10.0, 10.0))
    assert path.provenance["source_component_voxels"] == int(canal.sum())
    assert path.provenance["missed_source_voxels"] == 0
    assert float(np.max(path.conservative_radii_mm)) < 4.0

    rast = canal_to_labelmap(path, lm, allow_clip=True)
    assert int(np.count_nonzero(canal & ~rast.data)) == 0


def test_p0_1_uncertified_provenance_fails_closed() -> None:
    """Explicit mask_coverage_certified=False fails closed in both clearance and anterior-loop QC."""
    bad = CanalPath(
        points=np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64),
        radii_mm=1.0,
        source="from_mask",
        provenance={"mask_coverage_certified": False},
    )
    with pytest.raises(GeometryError, match="phủ kín"):
        implant_canal_clearance_mm(
            bad, platform_lps=(10.0, 5.0, 0.0), axis=(0.0, 0.0, 1.0), length_mm=8.0, radius_mm=1.5
        )
    with pytest.raises(CanalError, match="mask coverage certification"):
        evaluate_anterior_loop_safety_zone(
            implant_platform_lps=(10.0, 5.0, 0.0),
            implant_apex_lps=(10.0, 5.0, 8.0),
            implant_radius_mm=1.5,
            canal_path=bad,
            foramen_end="end",
            anterior_loop_extension_mm=2.0,
            foramen_radius_mm=1.0,
            min_safety_margin_mm=1.0,
        )


def test_p0_1_two_voxel_minimal_canal_certified() -> None:
    """Minimal 2-voxel mask certifies 100% coverage without degenerate spline errors."""
    aff = np.diag([0.5, 0.5, 0.5, 1.0]).astype(np.float64)
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[2, 2, 1] = True
    mask[2, 2, 2] = True
    lm = LabelMap(mask, aff)
    path = centerline_from_mask(lm, (0.5, 1.0, 1.0), (1.0, 1.0, 1.0))
    assert path.provenance["mask_coverage_certified"] is True
    assert path.provenance["source_component_voxels"] == 2
    assert path.provenance["missed_source_voxels"] == 0
    rast = canal_to_labelmap(path, lm, allow_clip=True)
    assert int(np.count_nonzero(mask & ~rast.data)) == 0


def test_p0_1_se3_1000mm_invariance_elliptical_and_coarse_arc() -> None:
    """SE(3) 1000 mm rigid invariance for both elliptical canal and coarse arc P0-1 fixes."""
    aff, x, y, z = _astra_grid()
    mask_ell = (np.abs(x) <= 10.0) & (((y / 4.0) ** 2 + (z / 0.75) ** 2) <= 1.0)
    mask_arc = ((np.hypot(x, y) - 10.0) ** 2 + z ** 2 <= 1.0) & (y >= 0.0)

    for seed, (mask, cspace, imp_xy) in enumerate(
        ((mask_ell, None, (20.0, 15.0)), (mask_arc, 22.0, (20.0, 20.0)))
    ):
        lm0 = LabelMap(mask, aff)
        kw = {} if cspace is None else {"control_spacing_mm": cspace}
        p0 = centerline_from_mask(lm0, (10.0, 10.0, 10.0), (30.0, 10.0, 10.0), **kw)
        c0 = implant_canal_clearance_mm(
            p0, platform_lps=(imp_xy[0], imp_xy[1], 6.0), axis=(0.0, 0.0, 1.0), length_mm=8.0, radius_mm=1.5
        )

        pose = _se3_pose_1000mm(1200 + seed)
        lm1 = LabelMap(mask, pose @ aff)
        s1 = _apply_se3_pts(pose, np.array([10.0, 10.0, 10.0]))
        e1 = _apply_se3_pts(pose, np.array([30.0, 10.0, 10.0]))
        p1 = centerline_from_mask(lm1, s1, e1, **kw)
        assert p1.provenance["mask_coverage_certified"] is True
        assert p1.provenance["missed_source_voxels"] == 0
        rast1 = canal_to_labelmap(p1, lm1, allow_clip=True)
        assert int(np.count_nonzero(mask & ~rast1.data)) == 0

        plat1 = _apply_se3_pts(pose, np.array([imp_xy[0], imp_xy[1], 6.0]))
        ax1 = pose[:3, :3] @ np.array([0.0, 0.0, 1.0])
        c1 = implant_canal_clearance_mm(p1, platform_lps=plat1, axis=ax1, length_mm=8.0, radius_mm=1.5)
        assert c1.collides is True
        assert c1.clearance_mm == pytest.approx(c0.clearance_mm, abs=1e-7)


# ===========================================================================
# 2. P1-2: 3D connected-component & corridor continuity association
# ===========================================================================


def test_p1_2_astra_disconnected_labels_preserve_5mm_gap_and_block_measure_safety() -> None:
    """Astra P1-2 exact repro: (i,15,16) i=8..12 must NOT erase the 5 mm gap in (i,3,3)."""
    arch, m_gap = _astra_p12_arch_and_gap_mask()
    m_spurious = m_gap.copy()
    for i in range(8, 13):
        m_spurious[16, 15, i] = True
    lm = LabelMap(m_spurious, np.eye(4, dtype=np.float64))

    qc = canal_continuity_from_mask(lm, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0)
    with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
        qc.require_continuous()

    cpath = CanalPath(np.array([[2.0, 3.0, 3.0], [18.0, 3.0, 3.0]], dtype=np.float64), radii_mm=1.0)
    cfg = SafetyLinkConfig(
        canal=CanalSafetyConfig.from_mask(cpath, lm, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0)
    )
    plan = ImplantPlan(
        platform_lps=(10.0, 3.0, 14.0),
        axis_lps=(0.0, 0.0, -1.0),
        length_mm=8.0,
        diameter_mm=3.0,
        implant_kind="standard",
        graft_type="none",
    )
    ms = measure_safety(plan, cfg, error_budget_mm=0.0)
    assert ms.metrics["clearance_canal_path_mm"] is None
    assert ms.metrics["collision_canal_path"] is None
    assert ms.metrics["clearance_canal_min_effective_mm"] is None
    assert "canal_gap" in ms.reasons["clearance_canal_path_mm"]


def test_p1_2_adversarial_decoys_fat_blob_full_length_ladder_and_terminal_hijack() -> None:
    """Fat blob, full-length parallel decoy, 2-voxel lateral jump, and window=0 terminal hijack all fail closed."""
    arch, m_gap = _astra_p12_arch_and_gap_mask()

    # (a) Fat 3x3x5 decoy blob at (8..12, 15..17, 15..17) (45 voxels > 12 canal voxels)
    m_fat = m_gap.copy()
    m_fat[15:18, 15:18, 8:13] = True
    with pytest.raises(GeometryError, match="canal_gap"):
        canal_continuity_from_mask(
            LabelMap(m_fat, np.eye(4)), arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0
        ).require_continuous()

    # (b) Full-length parallel continuous decoy (2..18, 15, 16) alongside gapped real canal
    m_full = m_gap.copy()
    m_full[16, 15, 2:19] = True
    with pytest.raises(GeometryError, match="canal_gap"):
        canal_continuity_from_mask(
            LabelMap(m_full, np.eye(4)), arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0
        ).require_continuous()

    # (c) 2-voxel lateral jump at consecutive stations (8..12, 5, 3) -> disconnected 2 mm jump
    m_close = m_gap.copy()
    m_close[3, 5, 8:13] = True
    with pytest.raises(GeometryError, match="canal_gap"):
        canal_continuity_from_mask(
            LabelMap(m_close, np.eye(4)), arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0
        ).require_continuous()

    # (d) Terminal hijack at window_mm=0.0: real canal ends at 2..7; decoy covers 8..15 far away
    m_term = np.zeros((20, 20, 41), dtype=bool)
    m_term[3, 3, 2:8] = True
    m_term[16, 15, 8:16] = True
    with pytest.raises(GeometryError, match="canal_terminal"):
        canal_continuity_from_mask(
            LabelMap(m_term, np.eye(4)), arch, site_s_mm=10.0, window_mm=0.0, max_gap_mm=1.0
        ).require_continuous()


def test_p1_2_ambiguous_parallel_canals_fail_closed_and_explicit_path_disambiguates() -> None:
    """Two continuous parallel canals fail closed when path=None, and disambiguate cleanly with path=."""
    arch, _ = _astra_p12_arch_and_gap_mask()
    m_two = np.zeros((20, 20, 41), dtype=bool)
    m_two[3, 3, 2:19] = True
    m_two[16, 15, 2:19] = True
    lm_two = LabelMap(m_two, np.eye(4, dtype=np.float64))

    # Ambiguous association without path -> fails closed!
    with pytest.raises(GeometryError, match="canal_terminal"):
        canal_continuity_from_mask(
            lm_two, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0
        ).require_continuous()

    # Explicit path selects the intended 3D chain -> passes cleanly!
    path_a = CanalPath(np.array([[2.0, 3.0, 3.0], [18.0, 3.0, 3.0]], dtype=np.float64), radii_mm=1.0)
    qc_a = canal_continuity_from_mask(
        lm_two, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0, path=path_a
    )
    assert qc_a.require_continuous() == 0.0

    # When the selected path's own chain has a gap, explicit path still catches the 5 mm gap!
    m_two_gap = m_two.copy()
    m_two_gap[3, 3, 8:13] = False
    qc_gap = canal_continuity_from_mask(
        LabelMap(m_two_gap, np.eye(4, dtype=np.float64)),
        arch,
        site_s_mm=10.0,
        window_mm=3.0,
        max_gap_mm=1.0,
        path=path_a,
    )
    with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
        qc_gap.require_continuous()


def test_p1_2_se3_1000mm_invariance_and_invalid_corridor_or_path_rejected() -> None:
    """P1-2 disconnected-label gap check is invariant under XY rotation + 1000 mm shift."""
    arch, m_gap = _astra_p12_arch_and_gap_mask()
    m_sp = m_gap.copy()
    m_sp[16, 15, 8:13] = True

    pose = _xy_se3_pose_1000mm(0.35, tx=600.0, ty=-800.0, tz=250.0)
    rot = pose[:3, :3]
    arch_xf = ArchCurve(
        control_points_lps=_apply_se3_pts(pose, arch.control_points_lps),
        sample_s_mm=arch.sample_s_mm.copy(),
        sample_points_lps=_apply_se3_pts(pose, arch.sample_points_lps),
        sample_tangents_lps=(rot @ arch.sample_tangents_lps.T).T,
        sample_buccal_normals_lps=(rot @ arch.sample_buccal_normals_lps.T).T,
        arc_length_mm=arch.arc_length_mm,
        midline_s_mm=arch.midline_s_mm,
        arch_jaw=arch.arch_jaw,
    )
    lm0 = LabelMap(m_sp, np.eye(4, dtype=np.float64))
    lm1 = LabelMap(m_sp, pose)

    qc0 = canal_continuity_from_mask(lm0, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0)
    qc1 = canal_continuity_from_mask(lm1, arch_xf, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0)
    assert qc1.sides == qc0.sides
    with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
        qc1.require_continuous()

    # Invalid path / corridor_mm fail closed
    with pytest.raises(GeometryError):
        canal_continuity_from_mask(lm0, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0, path="bad")  # type: ignore[arg-type]
    for bad_corr in (0.0, -1.0, math.nan, math.inf, True):
        with pytest.raises(GeometryError):
            canal_continuity_from_mask(
                lm0, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0, corridor_mm=bad_corr  # type: ignore[arg-type]
            )


# ===========================================================================
# 3. P1-3: Overflow-safe axis normalization & non-collapsed segment check
# ===========================================================================


@pytest.mark.parametrize(
    "axis_big",
    [
        (0.0, 0.0, 1e200),
        (0.0, 0.0, 1e154),
        (0.0, 0.0, 1e308),
    ],
)
def test_p1_3_astra_finite_axis_overflow_matches_unit_axis(axis_big: tuple[float, float, float]) -> None:
    """Astra P1-3 exact repro: (0,0,1e200) must return -3.000000 COLLISION, identical to (0,0,1)."""
    path = CanalPath(np.array([[-10.0, 0.0, 8.0], [10.0, 0.0, 8.0]], dtype=np.float64), radii_mm=1.0)
    ref = implant_canal_clearance_mm(path, platform_lps=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), length_mm=10.0, radius_mm=2.0)
    got = implant_canal_clearance_mm(path, platform_lps=(0.0, 0.0, 0.0), axis=axis_big, length_mm=10.0, radius_mm=2.0)
    assert ref.clearance_mm == pytest.approx(-3.0, abs=1e-11)
    assert ref.collides is True
    assert got.clearance_mm == pytest.approx(ref.clearance_mm, abs=1e-12)
    assert got.clearance_mm == pytest.approx(-3.0, abs=1e-11)
    assert got.collides is True
    assert got.implant_point_lps == pytest.approx(ref.implant_point_lps, abs=1e-12)
    assert got.canal_point_lps == pytest.approx(ref.canal_point_lps, abs=1e-12)


def test_p1_3_oblique_huge_axes_and_se3_1000mm_invariance() -> None:
    """Oblique 1e200/1e300 axes and SE(3) 1000 mm transforms match normalized references."""
    path = CanalPath(np.array([[-10.0, 0.0, 8.0], [10.0, 0.0, 8.0]], dtype=np.float64), radii_mm=1.0)
    for raw_ax in ((3.0, 4.0, 12.0), (-1.0, 0.0, 1.0), (1.0, 1.0, 1.0)):
        scaled_ax = tuple(v * 1e250 for v in raw_ax)
        c_ref = implant_canal_clearance_mm(path, platform_lps=(0.0, 0.0, 0.0), axis=raw_ax, length_mm=10.0, radius_mm=2.0)
        c_big = implant_canal_clearance_mm(path, platform_lps=(0.0, 0.0, 0.0), axis=scaled_ax, length_mm=10.0, radius_mm=2.0)
        assert c_big.clearance_mm == pytest.approx(c_ref.clearance_mm, abs=1e-12)
        assert c_big.collides == c_ref.collides

    # SE(3) 1000 mm with 1e200 axis
    pose = _se3_pose_1000mm(1203)
    path_xf = CanalPath(_apply_se3_pts(pose, path.points), radii_mm=1.0)
    p0_xf = _apply_se3_pts(pose, np.array([0.0, 0.0, 0.0]))
    ax_xf = (pose[:3, :3] @ np.array([0.0, 0.0, 1.0])) * 1e200
    c_xf = implant_canal_clearance_mm(path_xf, platform_lps=p0_xf, axis=ax_xf, length_mm=10.0, radius_mm=2.0)
    assert c_xf.clearance_mm == pytest.approx(-3.0, abs=1e-11)
    assert c_xf.collides is True


def test_p1_3_fail_closed_on_collapsed_segment_zero_tiny_and_overflow_inputs() -> None:
    """Collapsed segment (platform=1e18), tiny/zero axis, 10**400, NaN/Inf, bool, and huge Implant fail closed."""
    path = CanalPath(np.array([[-10.0, 0.0, 8.0], [10.0, 0.0, 8.0]], dtype=np.float64), radii_mm=1.0)

    # Platform at 1e18 collapses p0 + ax * 10 == p0 -> must raise GeometryError!
    with pytest.raises(GeometryError, match="suy biến|chính xác"):
        implant_canal_clearance_mm(
            path, platform_lps=(0.0, 0.0, 1e18), axis=(0.0, 0.0, 1.0), length_mm=10.0, radius_mm=2.0
        )
    # Platform at 1e15 with non-dyadic length loses segment length precision -> must raise GeometryError!
    with pytest.raises(GeometryError, match="suy biến|chính xác"):
        implant_canal_clearance_mm(
            path, platform_lps=(0.0, 0.0, 1e15), axis=(0.0, 0.0, 1.0), length_mm=10.01, radius_mm=2.0
        )

    # Zero, sub-tolerance, 10**400, NaN, Inf, bool axes -> GeometryError
    for bad_ax in (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1e-200),
        (0.0, 0.0, 10**400),
        (0.0, 0.0, math.nan),
        (0.0, 0.0, math.inf),
        (True, 0.0, 1.0),
    ):
        with pytest.raises(GeometryError):
            implant_canal_clearance_mm(
                path, platform_lps=(0.0, 0.0, 0.0), axis=bad_ax, length_mm=10.0, radius_mm=2.0  # type: ignore[arg-type]
            )

    # Overflowing apex - entry in implant_canal_clearance_from_implant -> GeometryError
    huge_imp = Implant(
        entry_lps=(0.0, 0.0, -1e308),
        apex_lps=(0.0, 0.0, 1e308),
        diameter_mm=4.0,
    )
    with pytest.raises(GeometryError):
        implant_canal_clearance_from_implant(path, huge_imp)


# ===========================================================================
# 4. Real Demo Bundles (real_lower & real_upper) — Astra 3-hop coverage stress test
# ===========================================================================


@pytest.mark.skipif(not _real_bundles_available(), reason="real_lower/real_upper demo bundles not present")
@pytest.mark.parametrize(
    "case_key,expected_voxels",
    [("real_lower", 41448), ("real_upper", 9579)],
)
def test_p0_1_real_demo_bundles_zero_missed_voxels(case_key: str, expected_voxels: int) -> None:
    """Astra demo coverage stress test: 3-hop farthest endpoints on real_lower/real_upper -> 0 missed voxels."""
    from ImplantVNLib.logic import real_sample  # noqa: PLC0415

    bundle = real_sample.get_real_bundle(case_key)
    raw = bundle.masks["mandibular_canal"]
    lm = raw if isinstance(raw, LabelMap) else LabelMap(np.asarray(raw, dtype=bool), bundle.volume_affine_lps)
    lab, ncomp = ndimage.label(lm.data, structure=np.ones((3, 3, 3), dtype=np.int8))
    best_c = max(range(1, ncomp + 1), key=lambda c: int(np.count_nonzero(lab == c)))
    comp_mask = lab == best_c
    assert int(comp_mask.sum()) == expected_voxels

    kk_c, jj_c, ii_c = np.nonzero(comp_mask)
    k0, k1 = int(kk_c.min()), int(kk_c.max()) + 1
    j0, j1 = int(jj_c.min()), int(jj_c.max()) + 1
    i0, i1 = int(ii_c.min()), int(ii_c.max()) + 1
    pad = 25
    sub_m = np.pad(comp_mask[k0:k1, j0:j1, i0:i1], pad, mode="constant", constant_values=False)
    aff_sub = lm.affine.copy()
    aff_sub[:3, 3] = lm.affine[:3, :3] @ np.array([i0 - pad, j0 - pad, k0 - pad], dtype=np.float64) + lm.affine[:3, 3]
    lm_sub = LabelMap(sub_m, aff_sub)

    ck, cj, ci = np.nonzero(sub_m)
    pts_c = (aff_sub[:3, :3] @ np.column_stack([ci, cj, ck]).T).T + aff_sub[:3, 3]
    p0 = pts_c[0]
    p1 = pts_c[int(np.argmax(np.sum((pts_c - p0) ** 2, axis=1)))]
    p2 = pts_c[int(np.argmax(np.sum((pts_c - p1) ** 2, axis=1)))]
    p3 = pts_c[int(np.argmax(np.sum((pts_c - p2) ** 2, axis=1)))]

    cp = centerline_from_mask(lm_sub, p2, p3, max_voxels=10_000_000)
    assert cp.provenance["mask_coverage_certified"] is True
    assert cp.provenance["source_component_voxels"] == expected_voxels
    assert cp.provenance["missed_source_voxels"] == 0
    assert cp.provenance["max_voxel_coverage_residual_mm"] <= 1e-9

    rast = canal_to_labelmap(cp, lm_sub, allow_clip=True)
    assert int(np.count_nonzero(sub_m & ~rast.data)) == 0


# ===========================================================================
# 5. AUDIT-V2120 R2 Regressions (P1-1, P1-2, P2-1)
# ===========================================================================


def test_r2_p1_1_repro_a_and_repro_b_noise_voxels_cannot_bridge_5mm_gap() -> None:
    """AUDIT-V2120 P1-1: Repro A (1 noise voxel) & Repro B (6-voxel staircase) MUST preserve 5.0 mm gap."""
    arch, m_gap = _astra_p12_arch_and_gap_mask()
    cpath = CanalPath(np.array([[2.0, 3.0, 3.0], [18.0, 3.0, 3.0]], dtype=np.float64), radii_mm=1.0)
    plan = ImplantPlan(
        platform_lps=(10.0, 3.0, 14.0),
        axis_lps=(0.0, 0.0, -1.0),
        length_mm=8.0,
        diameter_mm=3.0,
        implant_kind="standard",
        graft_type="none",
    )

    # Repro A: 3.0 mm decoy (i=8..12, y=3, z=6) + 1 isolated noise voxel (19, 3, 6)
    m_repro_a = m_gap.copy()
    m_repro_a[6, 3, 8:13] = True
    m_repro_a[6, 3, 19] = True

    # Repro B: 17 mm Astra decoy (i=8..12, y=15, z=16) + 6 alternating hopping noise voxels at s=19/0
    m_repro_b = m_gap.copy()
    m_repro_b[16, 15, 8:13] = True
    for i_n, y_n, z_n in (
        (19, 5, 5),
        (0, 7, 7),
        (19, 9, 9),
        (0, 11, 11),
        (19, 13, 13),
        (0, 15, 15),
    ):
        m_repro_b[z_n, y_n, i_n] = True

    # Bonus Repro C: L-shaped vertical noise bar at s=19 and s=0 touching both z=3 and z=6
    m_repro_c = m_gap.copy()
    m_repro_c[6, 3, 8:13] = True
    m_repro_c[3:7, 3, 19] = True
    m_repro_c[3:7, 3, 0] = True

    pose = _xy_se3_pose_1000mm(0.42, tx=-550.0, ty=720.0, tz=-310.0)
    rot = pose[:3, :3]
    arch_xf = ArchCurve(
        control_points_lps=_apply_se3_pts(pose, arch.control_points_lps),
        sample_s_mm=arch.sample_s_mm.copy(),
        sample_points_lps=_apply_se3_pts(pose, arch.sample_points_lps),
        sample_tangents_lps=(rot @ arch.sample_tangents_lps.T).T,
        sample_buccal_normals_lps=(rot @ arch.sample_buccal_normals_lps.T).T,
        arc_length_mm=arch.arc_length_mm,
        midline_s_mm=arch.midline_s_mm,
        arch_jaw=arch.arch_jaw,
    )

    for label, m_adv in (("ReproA", m_repro_a), ("ReproB", m_repro_b), ("ReproC", m_repro_c)):
        lm = LabelMap(m_adv, np.eye(4, dtype=np.float64))
        qc = canal_continuity_from_mask(lm, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0)
        with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
            qc.require_continuous()

        cfg = SafetyLinkConfig(
            canal=CanalSafetyConfig.from_mask(cpath, lm, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0)
        )
        ms = measure_safety(plan, cfg, error_budget_mm=0.0)
        assert ms.metrics["clearance_canal_path_mm"] is None, label
        assert ms.metrics["collision_canal_path"] is None, label
        assert ms.metrics["clearance_canal_min_effective_mm"] is None, label
        assert "canal_gap" in ms.reasons["clearance_canal_path_mm"], label

        # SE(3) 1000 mm invariance
        qc_xf = canal_continuity_from_mask(
            LabelMap(m_adv, pose), arch_xf, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0
        )
        assert qc_xf.sides == qc.sides, label
        with pytest.raises(GeometryError, match="canal_gap: 5.0 mm exceeds 1.0 mm"):
            qc_xf.require_continuous()

    # Positive control: genuine small 1-voxel dropout on a single canal still merges & passes max_gap_mm=1.5
    m_small = np.zeros((20, 20, 41), dtype=bool)
    m_small[3, 3, 2:10] = True
    m_small[3, 3, 11:19] = True
    qc_ok = canal_continuity_from_mask(
        LabelMap(m_small, np.eye(4, dtype=np.float64)), arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.5
    )
    assert qc_ok.require_continuous() == pytest.approx(1.0, abs=1e-12)


def test_r2_p1_2_extreme_length_overflow_fails_closed_and_min_gap_rescaled_exact() -> None:
    """AUDIT-V2120 P1-2: length_mm >= 1e155 MUST fail closed (never +5.0 CLEAR); _min_gap never overflows."""
    path = CanalPath(np.array([[-10.0, 0.0, 8.0], [10.0, 0.0, 8.0]], dtype=np.float64), radii_mm=1.0)

    # Non-physical extreme lengths (> 1e12) fail closed with GeometryError (NEVER +5.0 mm CLEAR!)
    for bad_len in (1e13, 1e155, 1e200, 1e308):
        with pytest.raises(GeometryError):
            implant_canal_clearance_mm(
                path, platform_lps=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), length_mm=bad_len, radius_mm=2.0
            )

    # Large physically/numerically valid lengths up to 1e12 mm still return exact -3.0 mm COLLISION
    for ok_len in (1e6, 1e9, 1e12):
        got = implant_canal_clearance_mm(
            path, platform_lps=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), length_mm=ok_len, radius_mm=2.0
        )
        assert got.clearance_mm == pytest.approx(-3.0, abs=1e-9)
        assert got.collides is True

    # Direct _min_gap overflow defense: rescaled analytical candidate finds exact -3.0 mm even at 1e155/1e200
    qa = np.array([[-10.0, 0.0, 8.0]], dtype=np.float64)
    qb = np.array([[10.0, 0.0, 8.0]], dtype=np.float64)
    rq = np.array([1.0], dtype=np.float64)
    p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    for huge_z in (1e155, 1e200):
        gap, _, _, dist, _, _ = _min_gap(qa, qb, rq, p0, np.array([0.0, 0.0, huge_z], dtype=np.float64), 2.0, 2.0)
        assert math.isfinite(gap) and gap == pytest.approx(-3.0, abs=1e-9)
        assert dist == pytest.approx(0.0, abs=1e-9)

    # Direct _min_gap fails closed on non-finite / overflowing intermediate values
    with pytest.raises(GeometryError):
        _min_gap(qa, qb, rq, p0, np.array([0.0, 0.0, math.inf], dtype=np.float64), 2.0, 2.0)
    with pytest.raises(GeometryError):
        _min_gap(qa, qb, rq, np.array([0.0, 0.0, -1e308]), np.array([0.0, 0.0, 1e308]), 2.0, 2.0)


@pytest.mark.parametrize(
    "bad_cert",
    [False, 0, 1, None, "false", "true", np.bool_(True), np.bool_(False)],
)
def test_r2_p2_1_strict_bool_mask_coverage_certified_gate_everywhere(bad_cert: object) -> None:
    """AUDIT-V2120 P2-1: any mask_coverage_certified != True fails closed across clearance, anterior-loop & labelmap."""
    pts = np.array([[2.0, 3.0, 3.0], [18.0, 3.0, 3.0]], dtype=np.float64)
    bad_path = CanalPath(pts, radii_mm=1.0, source="from_mask", provenance={"mask_coverage_certified": bad_cert})
    ref_lm = LabelMap(np.zeros((10, 10, 24), dtype=bool), np.eye(4, dtype=np.float64))
    imp = Implant(entry_lps=(10.0, 3.0, 12.0), apex_lps=(10.0, 3.0, 4.0), diameter_mm=3.0)
    arch, m_gap = _astra_p12_arch_and_gap_mask()
    lm_gap = LabelMap(m_gap, np.eye(4, dtype=np.float64))

    with pytest.raises(GeometryError, match="mask_coverage_certified|chứng nhận"):
        implant_canal_clearance_mm(
            bad_path, platform_lps=(10.0, 3.0, 12.0), axis=(0.0, 0.0, -1.0), length_mm=8.0, radius_mm=1.5
        )
    with pytest.raises(GeometryError, match="mask_coverage_certified|chứng nhận"):
        implant_canal_clearance_from_implant(bad_path, imp)
    with pytest.raises(CanalError, match="mask_coverage_certified|chứng nhận"):
        evaluate_anterior_loop_safety_zone(
            (10.0, 3.0, 12.0),
            (10.0, 3.0, 4.0),
            1.5,
            bad_path,
            foramen_end="start",
            anterior_loop_extension_mm=2.0,
            foramen_radius_mm=1.5,
            min_safety_margin_mm=2.0,
        )
    with pytest.raises(GeometryError, match="mask_coverage_certified|chứng nhận"):
        canal_to_labelmap(bad_path, ref_lm, allow_clip=True)
    with pytest.raises(GeometryError, match="mask_coverage_certified|chứng nhận"):
        canal_continuity_from_mask(lm_gap, arch, site_s_mm=10.0, window_mm=3.0, max_gap_mm=1.0, path=bad_path)

    # Positive control: exact Python True passes canal_to_labelmap & clearance
    ok_path = CanalPath(pts, radii_mm=1.0, source="from_mask", provenance={"mask_coverage_certified": True})
    assert canal_to_labelmap(ok_path, ref_lm, allow_clip=True).data.any()
    assert math.isfinite(
        implant_canal_clearance_mm(
            ok_path, platform_lps=(10.0, 3.0, 12.0), axis=(0.0, 0.0, -1.0), length_mm=8.0, radius_mm=1.5
        ).clearance_mm
    )

