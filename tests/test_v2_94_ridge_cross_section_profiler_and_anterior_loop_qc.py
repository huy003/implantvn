"""WP V2-94 — Arch Cross-Section Ridge Profiler & Mental-Foramen Anterior-Loop IAN Safety QC.

Covers:
1. ``ivn.pano.measure_arch_cross_section_ridge_profile`` (``RidgeDepthWidthMeasurement``,
   ``RidgeCrossSectionProfile``): exact analytical rectangular/trapezoidal ridge height &
   multi-depth bucco-lingual widths, maxillary inverted occlusal axis, disjoint bone island
   isolation, CBCT FOV truncation -> ``UNKNOWN``, ``mask_certified=False`` -> ``UNKNOWN``,
   empty bone -> ``UNKNOWN``, ``SE(3)`` 1000 mm full 3D rotation invariance, and strict
   fail-closed input validation (``UserList``/``deque`` bools, ``10**400``, ``1e200``,
   singular/reflected affines, forged ``ArchCurve``).
2. ``ivn.canal.evaluate_anterior_loop_safety_zone`` (``CanalError``, ``AnteriorLoopSafetyQC``):
   exact analytical clearances to BOTH ``CanalPath.bounded_polyline(conservative=True)``
   (catching curved-spline bulge collisions missed by raw chords) AND the mesial anterior-loop
   safety capsule past ``foramen_end`` (``"start"``/``"end"``) with radius
   ``max(end_conservative_radius, foramen_radius_mm)``, parallel/nearly-parallel exactness,
   ``SE(3)`` 1000 mm full 3D invariance, zero hardcoded defaults, and fail-closed validation.
3. ``ImplantVNLib.logic.reslice_measure_step.ridge_and_anterior_loop_diagnostics``:
   tamper-proof independent cross-verification of child rows vs top-level status/aggregates,
   exact runtime types (rejecting subclasses & ``object.__setattr__`` extra/shadowed attrs),
   strict plain-``str`` (rejecting ``EvilStr``), PHI/path/F06 blocking with 0 PHI echo,
   ``allow_nan=False``, ``ESTIMATED``/``draft_ai``/``requires_doctor_confirmation=True``,
   ``ReviewGraph`` 100% immutability, and real ``real_lower``/``real_upper`` smoke checks.
"""
from __future__ import annotations

from collections import UserList, deque
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import unicodedata

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
for _path in (str(SLICER_PKG), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import ivn  # noqa: E402
from ivn import canal, frames, pano, review  # noqa: E402
from ivn.canal import (  # noqa: E402
    AnteriorLoopSafetyQC,
    CanalError,
    CanalPath,
    centerline_from_mask,
    evaluate_anterior_loop_safety_zone,
    implant_canal_clearance_mm,
)
from ivn.geom.grid import GeometryError, LabelMap  # noqa: E402
from ivn.pano import (  # noqa: E402
    ArchCurve,
    PanoConfig,
    PanoError,
    RidgeCrossSectionProfile,
    RidgeDepthWidthMeasurement,
    fit_arch_curve,
    measure_arch_cross_section_ridge_profile,
)
from ImplantVNLib.logic import reslice_measure_step  # noqa: E402
from ImplantVNLib.logic.reslice_measure_step import (  # noqa: E402
    ResliceMeasureError,
    ridge_and_anterior_loop_diagnostics,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _BenignSubStr(str):
    pass


class _EvilStr(str):
    def __new__(cls, base: str, evil: str):
        obj = super().__new__(cls, base)
        obj._evil = evil
        return obj

    def __str__(self) -> str:
        return self._evil


class _FlipFlopEvilStr(str):
    def __new__(cls, base: str, evil: str):
        obj = super().__new__(cls, base)
        obj._evil = evil
        obj._calls = 0
        return obj

    def __str__(self) -> str:
        self._calls += 1
        return str.__str__(self) if self._calls == 1 else self._evil


class _RaisingEvilStr(str):
    def __str__(self) -> str:
        raise RuntimeError("boom")


def _straight_arch(
    *,
    x0: float = -10.0,
    x1: float = 10.0,
    y0: float = 0.0,
    z0: float = 0.0,
    n: int = 21,
    jaw: str = "lower",
) -> ArchCurve:
    xs = np.linspace(x0, x1, n, dtype=np.float64)
    pts = np.column_stack((xs, np.full(n, y0, dtype=np.float64), np.full(n, z0, dtype=np.float64)))
    s_arr = xs - x0
    tans = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float64), (n, 1))
    bucs = np.tile(np.array([0.0, -1.0, 0.0], dtype=np.float64), (n, 1))
    arc_len = float(x1 - x0)
    return ArchCurve(
        control_points_lps=pts.copy(),
        sample_s_mm=s_arr,
        sample_points_lps=pts,
        sample_tangents_lps=tans,
        sample_buccal_normals_lps=bucs,
        arc_length_mm=arc_len,
        midline_s_mm=0.5 * arc_len,
        arch_jaw=jaw,
    )


def _curved_arch(jaw: str = "lower") -> ArchCurve:
    cfg = PanoConfig(
        min_control_points=3,
        curve_samples=65,
        pixel_spacing_s_mm=0.5,
        pixel_spacing_z_mm=0.5,
        slab_thickness_mm=6.0,
        slab_step_mm=1.0,
        z_min_mm=-15.0,
        z_max_mm=15.0,
        projection_mode="mip",
        min_tooth_voxels=20,
        min_confidence_threshold=0.5,
        missing_gap_ratio_threshold=1.5,
        midline_tolerance_mm=2.0,
        max_arch_offset_mm=8.0,
    )
    ctrl = np.array(
        [
            [-20.0, 12.0, 0.0],
            [-14.0, -4.0, 0.0],
            [0.0, -16.0, 0.0],
            [14.0, -4.0, 0.0],
            [20.0, 12.0, 0.0],
        ],
        dtype=np.float64,
    )
    return fit_arch_curve(ctrl, config=cfg, arch_jaw=jaw)


def _se3_pose(seed: int, *, shift_mm: float = 1000.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    t = rng.normal(size=3)
    t = t / float(np.linalg.norm(t)) * shift_mm
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rot
    pose[:3, 3] = t
    frames.assert_rigid(pose)
    return pose


def _transform_arch_se3(arch: ArchCurve, pose: np.ndarray) -> ArchCurve:
    frames.assert_rigid(pose)
    rot = pose[:3, :3]
    pts = frames.apply(pose, arch.sample_points_lps)
    ctrl = frames.apply(pose, arch.control_points_lps)
    tans = arch.sample_tangents_lps @ rot.T
    bucs = arch.sample_buccal_normals_lps @ rot.T
    bn = None if arch.sample_bishop_normals_lps is None else (arch.sample_bishop_normals_lps @ rot.T)
    bb = None if arch.sample_bishop_binormals_lps is None else (arch.sample_bishop_binormals_lps @ rot.T)
    pn = None
    if arch.arch_plane_normal_lps is not None:
        v = rot @ np.asarray(arch.arch_plane_normal_lps, dtype=np.float64)
        pn = (float(v[0]), float(v[1]), float(v[2]))
    return replace(
        arch,
        control_points_lps=ctrl,
        sample_points_lps=pts,
        sample_tangents_lps=tans,
        sample_buccal_normals_lps=bucs,
        sample_bishop_normals_lps=bn,
        sample_bishop_binormals_lps=bb,
        arch_plane_normal_lps=pn,
    )


def _box_bone_phantom(
    *,
    spacing: float = 0.5,
    x_range: tuple[float, float] = (-8.0, 8.0),
    y_range: tuple[float, float] = (-4.0, 4.0),
    z_range: tuple[float, float] = (-6.0, 6.0),
    pad_mm: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical binary box whose trilinear iso-0.5 bounds match x/y/z_range."""
    ox = x_range[0] - pad_mm - 0.5 * spacing
    oy = y_range[0] - pad_mm - 0.5 * spacing
    oz = z_range[0] - pad_mm - 0.5 * spacing
    ni = int(round((x_range[1] - x_range[0] + 2.0 * pad_mm) / spacing)) + 2
    nj = int(round((y_range[1] - y_range[0] + 2.0 * pad_mm) / spacing)) + 2
    nk = int(round((z_range[1] - z_range[0] + 2.0 * pad_mm) / spacing)) + 2
    aff = np.array(
        [
            [spacing, 0.0, 0.0, ox],
            [0.0, spacing, 0.0, oy],
            [0.0, 0.0, spacing, oz],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    xw = ox + ii * spacing
    yw = oy + jj * spacing
    zw = oz + kk * spacing
    # Half-voxel-shifted grid centers place the continuous trilinear iso-0.5 surface exactly at lo & hi!
    eps = 1e-9
    mask = (
        (xw >= x_range[0] - eps)
        & (xw <= x_range[1] + eps)
        & (yw >= y_range[0] - eps)
        & (yw <= y_range[1] + eps)
        & (zw >= z_range[0] - eps)
        & (zw <= z_range[1] + eps)
    )
    return mask.astype(bool), aff


def _find_demo_bundles_dir() -> Path | None:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = [
        Path(env_dir) if env_dir else None,
        REPO_ROOT / "outputs" / "demo_bundles",
        REPO_ROOT.parents[1] / "implantvn" / "outputs" / "demo_bundles",
    ]
    for cand in candidates:
        if cand is not None and (cand / "real_lower" / "seg.npz").is_file() and (cand / "real_upper" / "seg.npz").is_file():
            return cand
    return None


def _graph_snapshot(graph: review.ReviewGraph) -> str:
    payload = {
        "artifacts": {
            k: {
                "kind": v.kind,
                "version": v.version,
                "state": v.state,
                "depends_on": list(v.depends_on),
            }
            for k, v in sorted(graph.a.items())
        },
        "log": list(graph.log),
    }
    return json.dumps(payload, sort_keys=True, allow_nan=False)


# ---------------------------------------------------------------------------
# 1. Worktree & Governance Hygiene
# ---------------------------------------------------------------------------

def test_01_worktree_imports_resolve_inside_repo_root() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(pano.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(canal.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(reslice_measure_step.__file__).resolve().is_relative_to(REPO_ROOT)


def test_02_zero_legacy_ortho_branding_across_v294_files() -> None:
    banned = ("di" + "bix").lower()
    targets = [
        REPO_ROOT / "ivn" / "pano.py",
        REPO_ROOT / "ivn" / "canal.py",
        REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "reslice_measure_step.py",
        Path(__file__).resolve(),
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8").lower()
        assert banned not in text, f"Banned legacy ortho brand found in {path.name}"


# ---------------------------------------------------------------------------
# 2. Arch Cross-Section Ridge Width/Height Bone-Plate Profiler (ivn/pano.py)
# ---------------------------------------------------------------------------

def test_03_exact_analytical_rectangular_ridge_height_and_widths_mandible() -> None:
    # Analytical box: y in [-4, 4] (width = 8.0 mm: buccal 4.0, lingual 4.0), z in [-6, 6] (height = 12.0 mm).
    mask, aff = _box_bone_phantom(
        spacing=0.5, x_range=(-8.0, 8.0), y_range=(-4.0, 4.0), z_range=(-6.0, 6.0)
    )
    arch = _straight_arch(x0=-10.0, x1=10.0, y0=0.0, z0=0.0, jaw="lower")
    prof = measure_arch_cross_section_ridge_profile(
        arch,
        10.0,
        bone_mask=mask,
        bone_affine=aff,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(0.0, 2.0, 5.0, 8.0, 14.0),
        min_required_width_mm=6.0,
        min_required_height_mm=10.0,
        half_width_mm=10.0,
        half_height_mm=12.0,
        step_mm=0.25,
        mask_certified=True,
    )
    assert prof.frame == "CBCT_LPS"
    assert prof.measurement_grade == "ESTIMATED"
    assert prof.review_status == "draft_ai"
    assert prof.requires_doctor_confirmation is True
    assert prof.fov_truncated is False
    assert prof.bone_empty_at_station is False
    assert prof.ridge_height_mm == pytest.approx(12.0, abs=1e-6)
    assert prof.crest_lps == pytest.approx((0.0, 0.0, 6.0), abs=1e-6)
    assert prof.apical_lps == pytest.approx((0.0, 0.0, -6.0), abs=1e-6)
    assert prof.e_buccal_lps == pytest.approx((0.0, -1.0, 0.0), abs=1e-12)
    assert prof.e_occlusal_lps == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)

    by_d = {m.depth_below_crest_mm: m for m in prof.depth_widths}
    # At d=0.0 (exact crest face, z-weight=0.5), trilinear iso-0.5 corner hyperbola u*0.5=0.5
    # gives exact width W - spacing = 8.0 - 0.5 = 7.5 mm; at interior depths d >= 0.5*spacing,
    # z-weight=1.0 gives exact W = 8.0 mm!
    assert by_d[0.0].has_bone is True
    assert by_d[0.0].width_mm == pytest.approx(7.5, abs=1e-6)
    assert by_d[0.0].buccal_extent_mm == pytest.approx(3.75, abs=1e-6)
    assert by_d[0.0].lingual_extent_mm == pytest.approx(3.75, abs=1e-6)
    assert by_d[0.0].meets_min_width is True
    for d in (2.0, 5.0, 8.0):
        assert by_d[d].has_bone is True
        assert by_d[d].width_mm == pytest.approx(8.0, abs=1e-6)
        assert by_d[d].buccal_extent_mm == pytest.approx(4.0, abs=1e-6)
        assert by_d[d].lingual_extent_mm == pytest.approx(4.0, abs=1e-6)
        assert by_d[d].meets_min_width is True

    # Depth 14.0 mm is below the 12.0 mm ridge (air) -> width = 0.0, fails min_required_width_mm!
    assert by_d[14.0].has_bone is False
    assert by_d[14.0].width_mm == 0.0
    assert by_d[14.0].meets_min_width is False
    assert prof.min_width_mm == 0.0
    assert prof.status == "INSUFFICIENT_BONE"

    # Querying only depths inside the ridge passes cleanly!
    prof_pass = measure_arch_cross_section_ridge_profile(
        arch,
        10.0,
        bone_mask=mask,
        bone_affine=aff,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(1.0, 3.0, 6.0),
        min_required_width_mm=6.0,
        min_required_height_mm=10.0,
        half_width_mm=10.0,
        half_height_mm=12.0,
        step_mm=0.25,
        mask_certified=True,
    )
    assert prof_pass.status == "PASS"
    assert prof_pass.reason is None
    assert prof_pass.min_width_mm == pytest.approx(8.0, abs=1e-6)


def test_04_exact_analytical_trapezoidal_ridge_multi_depth_widths() -> None:
    # Asymmetric trapezoidal mandible ridge:
    # z in [0, 12] (height 12.0 mm, crest at z=12).
    # At depth d = 12 - z:
    #   buccal (-y) extent = 1.5 + 0.25 * d
    #   lingual (+y) extent = 2.5 + 0.35 * d
    #   total width w(d) = 4.0 + 0.60 * d
    spacing = 0.25
    ox, oy, oz = -10.0 - 0.5 * spacing, -12.0 - 0.5 * spacing, -6.0 - 0.5 * spacing
    ni, nj, nk = 82, 98, 98
    aff = np.diag([spacing, spacing, spacing, 1.0]).astype(np.float64)
    aff[:3, 3] = [ox, oy, oz]
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    xw = ox + ii * spacing
    yw = oy + jj * spacing
    zw = oz + kk * spacing
    depth = 12.0 - zw
    buc_ext = 1.5 + 0.25 * depth
    ling_ext = 2.5 + 0.35 * depth
    mask = (
        (xw >= -6.0)
        & (xw <= 6.0)
        & (zw >= 0.0)
        & (zw <= 12.0)
        & (yw >= -buc_ext)
        & (yw <= ling_ext)
    ).astype(bool)

    arch = _straight_arch(x0=-8.0, x1=8.0, y0=0.0, z0=6.0, jaw="lower")
    prof = measure_arch_cross_section_ridge_profile(
        arch,
        8.0,
        bone_mask=mask,
        bone_affine=aff,
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(2.0, 5.0, 8.0, 14.0),
        min_required_width_mm=5.0,
        min_required_height_mm=10.0,
        half_width_mm=10.0,
        half_height_mm=10.0,
        step_mm=0.2,
        mask_certified=True,
    )
    assert prof.ridge_height_mm == pytest.approx(12.0, abs=0.05)
    by_d = {m.depth_below_crest_mm: m for m in prof.depth_widths}
    # Expected widths: d=2 -> 5.2 (buc 2.0, ling 3.2); d=5 -> 7.0 (buc 2.75, ling 4.25); d=8 -> 8.8
    assert by_d[2.0].width_mm == pytest.approx(5.2, abs=0.35)
    assert by_d[2.0].buccal_extent_mm == pytest.approx(2.0, abs=0.25)
    assert by_d[2.0].lingual_extent_mm == pytest.approx(3.2, abs=0.25)
    assert by_d[5.0].width_mm == pytest.approx(7.0, abs=0.35)
    assert by_d[8.0].width_mm == pytest.approx(8.8, abs=0.35)
    assert by_d[8.0].width_mm > by_d[5.0].width_mm > by_d[2.0].width_mm
    assert by_d[14.0].width_mm == 0.0
    assert by_d[14.0].has_bone is False


def test_05_maxilla_inverted_occlusal_axis_and_buccal_orientation() -> None:
    # Maxillary ridge: crest faces inferior (-Z), apical bone extends superior (+Z).
    # Asymmetric buccal (-Y: 5.0 mm) vs palatal (+Y: 2.0 mm).
    mask, aff = _box_bone_phantom(
        spacing=0.5, x_range=(-8.0, 8.0), y_range=(-5.0, 2.0), z_range=(0.0, 10.0)
    )
    arch = _straight_arch(x0=-10.0, x1=10.0, y0=0.0, z0=5.0, jaw="upper")
    prof = measure_arch_cross_section_ridge_profile(
        arch,
        10.0,
        bone_mask=mask,
        bone_affine=aff,
        occlusal_axis_lps=(0.0, 0.0, -1.0),
        depths_below_crest_mm=(2.0, 6.0),
        min_required_width_mm=6.0,
        min_required_height_mm=8.0,
        half_width_mm=10.0,
        half_height_mm=10.0,
        step_mm=0.25,
        mask_certified=True,
    )
    assert prof.status == "PASS"
    assert prof.e_occlusal_lps == pytest.approx((0.0, 0.0, -1.0), abs=1e-12)
    # Outward buccal MUST stay -Y even when occlusal axis is -Z!
    assert prof.e_buccal_lps == pytest.approx((0.0, -1.0, 0.0), abs=1e-12)
    assert prof.crest_lps == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    assert prof.apical_lps == pytest.approx((0.0, 0.0, 10.0), abs=1e-6)
    assert prof.ridge_height_mm == pytest.approx(10.0, abs=1e-6)
    for m in prof.depth_widths:
        assert m.buccal_extent_mm == pytest.approx(5.0, abs=1e-6)
        assert m.lingual_extent_mm == pytest.approx(2.0, abs=1e-6)
        assert m.width_mm == pytest.approx(7.0, abs=1e-6)


def test_06_ridge_labelmap_and_affine_mismatch_handling() -> None:
    mask, aff = _box_bone_phantom(spacing=0.5)
    lm = LabelMap(mask, aff)
    arch = _straight_arch()
    p1 = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=lm, bone_affine=None, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=5.0, min_required_height_mm=8.0,
        half_width_mm=10.0, half_height_mm=12.0,
    )
    p2 = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=lm, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=5.0, min_required_height_mm=8.0,
        half_width_mm=10.0, half_height_mm=12.0,
    )
    assert p1 == p2 and p1.status == "PASS"

    # Bare ndarray without affine -> PanoError!
    with pytest.raises(PanoError):
        measure_arch_cross_section_ridge_profile(
            arch, 10.0, bone_mask=mask, bone_affine=None, occlusal_axis_lps=(0, 0, 1),
            depths_below_crest_mm=(2.0,), min_required_width_mm=5.0, min_required_height_mm=8.0,
            half_width_mm=10.0, half_height_mm=12.0,
        )

    # Shifted bone_affine contradicting LabelMap.affine -> PanoError!
    shifted = aff.copy()
    shifted[0, 3] += 0.5
    with pytest.raises(PanoError):
        measure_arch_cross_section_ridge_profile(
            arch, 10.0, bone_mask=lm, bone_affine=shifted, occlusal_axis_lps=(0, 0, 1),
            depths_below_crest_mm=(2.0,), min_required_width_mm=5.0, min_required_height_mm=8.0,
            half_width_mm=10.0, half_height_mm=12.0,
        )


def test_07_ridge_fov_truncation_apical_and_buccal_fails_closed_unknown() -> None:
    # 1. Apical FOV truncation: bone extends all the way down to k=0 face!
    mask, aff = _box_bone_phantom(spacing=0.5, z_range=(-6.0, 6.0), pad_mm=4.0)
    mask_apical_cut = mask.copy()
    mask_apical_cut[:10, :, :] = mask[10:11, :, :]  # fills down to k=0!
    arch = _straight_arch()
    prof_cut = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask_apical_cut, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0, 5.0), min_required_width_mm=4.0, min_required_height_mm=5.0,
        half_width_mm=8.0, half_height_mm=12.0, step_mm=0.25, mask_certified=True,
    )
    assert prof_cut.fov_truncated is True
    assert prof_cut.status == "UNKNOWN"
    assert prof_cut.requires_doctor_confirmation is True
    assert all(m.meets_min_width is None for m in prof_cut.depth_widths)

    # 2. Buccal FOV truncation: bone touches j=0 face!
    mask_buc_cut = mask.copy()
    mask_buc_cut[:, :10, :] = mask[:, 10:11, :]
    prof_buc = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask_buc_cut, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=4.0, min_required_height_mm=5.0,
        half_width_mm=12.0, half_height_mm=10.0, step_mm=0.25, mask_certified=True,
    )
    assert prof_buc.fov_truncated is True
    assert prof_buc.status == "UNKNOWN"

    # 3. Slice extending outside FOV purely in AIR (clean bone strictly interior) MUST NOT be FOV-truncated!
    prof_air_margin = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0, 5.0), min_required_width_mm=6.0, min_required_height_mm=10.0,
        half_width_mm=20.0, half_height_mm=20.0, step_mm=0.25, mask_certified=True,
    )
    assert prof_air_margin.fov_truncated is False
    assert prof_air_margin.status == "PASS"


def test_08_ridge_mask_certified_false_yields_unknown_with_estimated_metrics() -> None:
    mask, aff = _box_bone_phantom(spacing=0.5)
    arch = _straight_arch()
    prof = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0, 4.0), min_required_width_mm=6.0, min_required_height_mm=10.0,
        half_width_mm=10.0, half_height_mm=12.0, mask_certified=False,
    )
    assert prof.mask_certified is False
    assert prof.status == "UNKNOWN"
    assert prof.reason == "mask_not_certified"
    assert prof.requires_doctor_confirmation is True
    assert prof.review_status == "draft_ai"
    assert prof.measurement_grade == "ESTIMATED"
    assert prof.ridge_height_mm == pytest.approx(12.0, abs=1e-6)
    assert all(m.meets_min_width is None for m in prof.depth_widths)


def test_09_ridge_empty_bone_mask_or_empty_station_yields_unknown() -> None:
    mask, aff = _box_bone_phantom(spacing=0.5, x_range=(-8.0, -2.0))
    arch = _straight_arch(x0=-10.0, x1=10.0)

    # Completely empty mask:
    empty_mask = np.zeros_like(mask, dtype=bool)
    prof_empty = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=empty_mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0, 5.0), min_required_width_mm=5.0, min_required_height_mm=8.0,
        half_width_mm=10.0, half_height_mm=12.0, mask_certified=True,
    )
    assert prof_empty.bone_empty_at_station is True
    assert prof_empty.status == "UNKNOWN"
    assert prof_empty.crest_lps is None
    assert prof_empty.apical_lps is None
    assert prof_empty.ridge_height_mm is None
    assert prof_empty.min_width_mm is None
    assert all(m.width_mm == 0.0 and not m.has_bone and m.meets_min_width is None for m in prof_empty.depth_widths)

    # Non-empty mask, but station at x=+5 (s=15) has no bone:
    prof_miss = measure_arch_cross_section_ridge_profile(
        arch, 15.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=5.0, min_required_height_mm=8.0,
        half_width_mm=10.0, half_height_mm=12.0, mask_certified=True,
    )
    assert prof_miss.bone_empty_at_station is True
    assert prof_miss.status == "UNKNOWN"


def test_10_ridge_thresholds_explicit_zero_hardcoded_defaults() -> None:
    mask, aff = _box_bone_phantom(spacing=0.5, y_range=(-3.0, 3.0), z_range=(-5.0, 5.0))
    arch = _straight_arch()
    # Omitting mandatory threshold kwargs must raise TypeError:
    with pytest.raises(TypeError):
        measure_arch_cross_section_ridge_profile(  # type: ignore[call-arg]
            arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
            depths_below_crest_mm=(2.0,), half_width_mm=8.0, half_height_mm=10.0,
        )

    p_pass = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=6.0, min_required_height_mm=10.0,
        half_width_mm=8.0, half_height_mm=10.0,
    )
    assert p_pass.status == "PASS"

    p_narrow = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=6.5, min_required_height_mm=10.0,
        half_width_mm=8.0, half_height_mm=10.0,
    )
    assert p_narrow.status == "INSUFFICIENT_BONE"
    assert p_narrow.reason == "insufficient_width"

    p_short = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=6.0, min_required_height_mm=10.5,
        half_width_mm=8.0, half_height_mm=10.0,
    )
    assert p_short.status == "INSUFFICIENT_BONE"
    assert p_short.reason == "insufficient_height"


def test_11_ridge_se3_1000mm_full_3d_rotation_invariance() -> None:
    # Curved horseshoe arch + 3D bone ridge rotated by 6 random 3D SO(3) poses x 1000 mm translations!
    arch0 = _curved_arch("lower")
    s_station = 0.35 * arch0.arc_length_mm
    spacing = 0.5
    ox, oy, oz = -28.0, -24.0, -14.0
    ni, nj, nk = 113, 97, 57
    aff0 = np.diag([spacing, spacing, spacing, 1.0]).astype(np.float64)
    aff0[:3, 3] = [ox, oy, oz]
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    xw, yw, zw = ox + ii * spacing, oy + jj * spacing, oz + kk * spacing
    # Curved tubular alveolar ridge around radius ~17 mm in XY, z in [-5, +5]:
    r_xy = np.hypot(xw, yw + 2.0)
    mask0 = ((r_xy >= 12.0) & (r_xy <= 21.0) & (zw >= -5.0) & (zw <= 5.0)).astype(bool)

    occ0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ref = measure_arch_cross_section_ridge_profile(
        arch0, s_station, bone_mask=mask0, bone_affine=aff0, occlusal_axis_lps=occ0,
        depths_below_crest_mm=(1.0, 3.0, 6.0), min_required_width_mm=4.0, min_required_height_mm=6.0,
        half_width_mm=10.0, half_height_mm=10.0, step_mm=0.25, mask_certified=True,
    )
    assert ref.status == "PASS"

    for seed in (11, 22, 33, 44, 55, 66):
        pose = _se3_pose(seed, shift_mm=1000.0)
        rot = pose[:3, :3]
        arch_t = _transform_arch_se3(arch0, pose)
        aff_t = pose @ aff0
        occ_t = rot @ occ0
        prof_t = measure_arch_cross_section_ridge_profile(
            arch_t, s_station, bone_mask=mask0, bone_affine=aff_t, occlusal_axis_lps=occ_t,
            depths_below_crest_mm=(1.0, 3.0, 6.0), min_required_width_mm=4.0, min_required_height_mm=6.0,
            half_width_mm=10.0, half_height_mm=10.0, step_mm=0.25, mask_certified=True,
        )
        assert prof_t.status == ref.status
        assert prof_t.fov_truncated == ref.fov_truncated
        assert prof_t.ridge_height_mm == pytest.approx(ref.ridge_height_mm, abs=1e-9)
        assert prof_t.min_width_mm == pytest.approx(ref.min_width_mm, abs=1e-9)
        for m0, mt in zip(ref.depth_widths, prof_t.depth_widths):
            assert mt.width_mm == pytest.approx(m0.width_mm, abs=1e-9)
            assert mt.buccal_extent_mm == pytest.approx(m0.buccal_extent_mm, abs=1e-9)
            assert mt.lingual_extent_mm == pytest.approx(m0.lingual_extent_mm, abs=1e-9)
        assert np.allclose(prof_t.e_buccal_lps, rot @ np.asarray(ref.e_buccal_lps), atol=1e-11)
        assert np.allclose(prof_t.e_occlusal_lps, rot @ np.asarray(ref.e_occlusal_lps), atol=1e-11)
        assert np.allclose(prof_t.crest_lps, frames.apply(pose, np.asarray(ref.crest_lps)), atol=1e-9)
        assert np.allclose(prof_t.apical_lps, frames.apply(pose, np.asarray(ref.apical_lps)), atol=1e-9)


def test_12_ridge_invalid_s_mm_negative_depths_and_singular_reflected_affine() -> None:
    mask, aff = _box_bone_phantom(spacing=0.5)
    arch = _straight_arch()
    base = dict(
        bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(2.0,), min_required_width_mm=5.0, min_required_height_mm=8.0,
        half_width_mm=8.0, half_height_mm=10.0, step_mm=0.25, mask_certified=True,
    )

    for bad_s in (-0.01, -1e-9, arch.arc_length_mm + 0.01, float("nan"), float("inf")):
        with pytest.raises(PanoError):
            measure_arch_cross_section_ridge_profile(arch, bad_s, **base)

    for bad_depths in ((), (-0.1,), (1.0, -2.0), "123", b"12", {"a": 1}):
        with pytest.raises(PanoError):
            measure_arch_cross_section_ridge_profile(arch, 10.0, **{**base, "depths_below_crest_mm": bad_depths})

    # Singular, reflected (det=-1), and sheared affines:
    singular = aff.copy()
    singular[:, 0] = 0.0
    reflected = aff.copy()
    reflected[0, 0] *= -1.0
    sheared = aff.copy()
    sheared[0, 1] = 0.25
    for bad_aff in (singular, reflected, sheared, np.eye(3)):
        with pytest.raises(PanoError):
            measure_arch_cross_section_ridge_profile(arch, 10.0, **{**base, "bone_affine": bad_aff})

    # Occlusal axis collinear with arch tangent (+X) or zero vector:
    for bad_occ in ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0)):
        with pytest.raises(PanoError):
            measure_arch_cross_section_ridge_profile(arch, 10.0, **{**base, "occlusal_axis_lps": bad_occ})

    # Non-bool mask_certified or huge grid exceeding cap:
    with pytest.raises(PanoError):
        measure_arch_cross_section_ridge_profile(arch, 10.0, **{**base, "mask_certified": 1})  # type: ignore[arg-type]
    with pytest.raises(PanoError):
        measure_arch_cross_section_ridge_profile(arch, 10.0, **{**base, "step_mm": 1e-6})


def test_13_ridge_bool_np_bool_userlist_deque_nan_inf_and_10_400_fail_closed() -> None:
    mask, aff = _box_bone_phantom(spacing=0.5)
    arch = _straight_arch()
    base = dict(
        bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(2.0,), min_required_width_mm=5.0, min_required_height_mm=8.0,
        half_width_mm=8.0, half_height_mm=10.0, step_mm=0.25, mask_certified=True,
    )

    for bad_scalar in (True, False, np.bool_(True), float("nan"), float("inf"), -float("inf"), 10**400, "2.0"):
        with pytest.raises(PanoError):
            measure_arch_cross_section_ridge_profile(arch, bad_scalar, **base)  # type: ignore[arg-type]
        for kw in ("min_required_width_mm", "min_required_height_mm", "half_width_mm", "half_height_mm", "step_mm"):
            with pytest.raises(PanoError):
                measure_arch_cross_section_ridge_profile(arch, 10.0, **{**base, kw: bad_scalar})  # type: ignore[arg-type]

    # UserList / deque / object ndarray hiding bool or 10**400 BEFORE np.asarray:
    for bad_vec in (
        UserList([0.0, 0.0, True]),
        deque([0.0, np.bool_(False), 1.0]),
        np.array([0.0, 0.0, True], dtype=object),
        [0.0, 0.0, 10**400],
        [1.5e308, 1.5e308, 1.5e308],
    ):
        with pytest.raises(PanoError):
            measure_arch_cross_section_ridge_profile(arch, 10.0, **{**base, "occlusal_axis_lps": bad_vec})

    for bad_depths in (
        UserList([1.0, True]),
        deque([np.bool_(False), 2.0]),
        (1.0, 10**400),
        (1.0, float("nan")),
        (1.0, float("inf")),
    ):
        with pytest.raises(PanoError):
            measure_arch_cross_section_ridge_profile(arch, 10.0, **{**base, "depths_below_crest_mm": bad_depths})

    bad_aff_bool = UserList([deque([True, 0, 0, 0]), [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    with pytest.raises(PanoError):
        measure_arch_cross_section_ridge_profile(arch, 10.0, **{**base, "bone_affine": bad_aff_bool})


def test_14_ridge_forged_arch_subclass_and_extra_attrs_fail_closed() -> None:
    mask, aff = _box_bone_phantom(spacing=0.5)
    arch = _straight_arch()
    base = dict(
        bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(2.0,), min_required_width_mm=5.0, min_required_height_mm=8.0,
        half_width_mm=8.0, half_height_mm=10.0,
    )

    class _SubArch(ArchCurve):
        pass

    sub_arch = _SubArch(**{k: getattr(arch, k) for k in arch.__dataclass_fields__})
    with pytest.raises(PanoError):
        measure_arch_cross_section_ridge_profile(sub_arch, 10.0, **base)

    extra_arch = _straight_arch()
    object.__setattr__(extra_arch, "evil_hook", lambda: None)
    with pytest.raises(PanoError):
        measure_arch_cross_section_ridge_profile(extra_arch, 10.0, **base)

    approved_arch = replace(arch, review_status="approved")
    with pytest.raises(PanoError):
        measure_arch_cross_section_ridge_profile(approved_arch, 10.0, **base)


# ---------------------------------------------------------------------------
# 3. Mental-Foramen Anterior-Loop IAN Safety Zone (ivn/canal.py)
# ---------------------------------------------------------------------------

def test_15_anterior_loop_exact_analytical_pass_below_margin_and_collision() -> None:
    # Straight IAN canal running posteriorly (+X=20) to mental foramen at (0, 0, 0).
    # Outward exit tangent past "end" is (-1, 0, 0); anterior-loop capsule spans (0,0,0) -> (-5,0,0).
    path_end = CanalPath(
        points=np.array([[20.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        radii_mm=1.5,
    )
    # 1. Implant sitting mesial to foramen at x = -3, apex at z = 5.0 (r_imp = 2.0, r_foramen = 2.0):
    #    - Canal clearance = sqrt(3^2 + 5^2) - 2.0 - 1.5 = sqrt(34) - 3.5 ~= 2.33095 mm (>= 2.0!)
    #    - Anterior-loop clearance = 5.0 - 2.0 - 2.0 = 1.0 mm (< 2.0 -> BELOW_MARGIN!)
    qc_margin = evaluate_anterior_loop_safety_zone(
        implant_platform_lps=(-3.0, 0.0, 15.0),
        implant_apex_lps=(-3.0, 0.0, 5.0),
        implant_radius_mm=2.0,
        canal_path=path_end,
        foramen_end="end",
        anterior_loop_extension_mm=5.0,
        foramen_radius_mm=2.0,
        min_safety_margin_mm=2.0,
    )
    assert qc_margin.foramen_point_lps == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
    assert qc_margin.exit_tangent_lps == pytest.approx((-1.0, 0.0, 0.0), abs=1e-12)
    assert qc_margin.anterior_loop_end_lps == pytest.approx((-5.0, 0.0, 0.0), abs=1e-12)
    assert qc_margin.canal_clearance_mm == pytest.approx(math.hypot(3.0, 5.0) - 3.5, abs=1e-9)
    assert qc_margin.anterior_loop_clearance_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_margin.min_combined_clearance_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_margin.collides is False
    assert qc_margin.status == "BELOW_MARGIN"

    # 2. Same canal stored reversed -> foramen_end="start" produces IDENTICAL clearances!
    path_start = CanalPath(
        points=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64),
        radii_mm=1.5,
    )
    qc_start = evaluate_anterior_loop_safety_zone(
        implant_platform_lps=(-3.0, 0.0, 15.0),
        implant_apex_lps=(-3.0, 0.0, 5.0),
        implant_radius_mm=2.0,
        canal_path=path_start,
        foramen_end="start",
        anterior_loop_extension_mm=5.0,
        foramen_radius_mm=2.0,
        min_safety_margin_mm=2.0,
    )
    assert qc_start.anterior_loop_clearance_mm == pytest.approx(qc_margin.anterior_loop_clearance_mm, abs=1e-12)
    assert qc_start.canal_clearance_mm == pytest.approx(qc_margin.canal_clearance_mm, abs=1e-12)
    assert qc_start.exit_tangent_lps == pytest.approx((-1.0, 0.0, 0.0), abs=1e-12)

    # 3. Collision with anterior-loop capsule right beyond mental foramen (while canal alone is clear!):
    qc_col = evaluate_anterior_loop_safety_zone(
        implant_platform_lps=(-3.0, 0.0, 13.5),
        implant_apex_lps=(-3.0, 0.0, 3.5),
        implant_radius_mm=2.0,
        canal_path=path_end,
        foramen_end="end",
        anterior_loop_extension_mm=5.0,
        foramen_radius_mm=2.0,
        min_safety_margin_mm=2.0,
    )
    assert qc_col.canal_clearance_mm > 1.0  # canal itself is clear!
    assert qc_col.anterior_loop_clearance_mm == pytest.approx(-0.5, abs=1e-12)
    assert qc_col.min_combined_clearance_mm == pytest.approx(-0.5, abs=1e-12)
    assert qc_col.collides is True
    assert qc_col.status == "COLLISION"

    # 4. Safe clearance (PASS):
    qc_pass = evaluate_anterior_loop_safety_zone(
        implant_platform_lps=(-3.0, 0.0, 17.0),
        implant_apex_lps=(-3.0, 0.0, 7.0),
        implant_radius_mm=2.0,
        canal_path=path_end,
        foramen_end="end",
        anterior_loop_extension_mm=5.0,
        foramen_radius_mm=2.0,
        min_safety_margin_mm=2.0,
    )
    assert qc_pass.anterior_loop_clearance_mm == pytest.approx(3.0, abs=1e-12)
    assert qc_pass.collides is False
    assert qc_pass.status == "PASS"


def test_16_anterior_loop_curved_spline_bulge_collision_proves_bounded_polyline() -> None:
    # 4-point curved canal bowing smoothly in +Y between P1=(-5, 5, 0) and P2=(5, 5, 0):
    # Raw sparse chord [P1, P2] sits at y = 5.0; true Catmull-Rom spline peaks past y = 5.55 mm!
    pts = np.array(
        [[-15.0, 0.0, 0.0], [-5.0, 5.0, 0.0], [5.0, 5.0, 0.0], [15.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    path = CanalPath(points=pts, radii_mm=1.0)
    mid_y = float(path.evaluate(1, 0.5)[1])
    assert mid_y > 5.5  # spline genuinely bulges past chord y=5.0!

    # Place implant at y = 7.25 (r_imp = 1.0):
    # - Raw chord distance = 7.25 - 5.0 - 1.0 - 1.0 = +0.25 mm (FALSE SAFE!)
    # - True spline clearance = 7.25 - mid_y - 2.0 < -0.30 mm (TRUE COLLISION!)
    qc = evaluate_anterior_loop_safety_zone(
        implant_platform_lps=(0.0, 7.25, 10.0),
        implant_apex_lps=(0.0, 7.25, 0.0),
        implant_radius_mm=1.0,
        canal_path=path,
        foramen_end="end",
        anterior_loop_extension_mm=4.0,
        foramen_radius_mm=1.5,
        min_safety_margin_mm=2.0,
    )
    assert qc.canal_clearance_mm < -0.25
    assert qc.collides is True
    assert qc.status == "COLLISION"
    # Matches implant_canal_clearance_mm conservative lower bound to machine precision:
    ref = implant_canal_clearance_mm(
        path, platform_lps=(0.0, 7.25, 10.0), axis=(0.0, 0.0, -1.0), length_mm=10.0, radius_mm=1.0
    )
    assert qc.canal_clearance_mm == pytest.approx(ref.clearance_mm, abs=1e-9)


def test_17_anterior_loop_radius_uses_max_of_conservative_and_foramen_radius() -> None:
    # Canal with conservative radius = radii_upper_mm (2.2) + axis_error_mm (0.8) = 3.0 mm > foramen_radius_mm (1.5 mm)
    path = CanalPath(
        points=np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        radii_mm=1.5,
        radii_upper_mm=2.2,
        axis_error_mm=0.8,
        source="from_mask",
    )
    qc = evaluate_anterior_loop_safety_zone(
        implant_platform_lps=(-2.0, 0.0, 16.0),
        implant_apex_lps=(-2.0, 0.0, 6.0),
        implant_radius_mm=2.0,
        canal_path=path,
        foramen_end="end",
        anterior_loop_extension_mm=4.0,
        foramen_radius_mm=1.5,
        min_safety_margin_mm=2.0,
    )
    assert qc.end_conservative_radius_mm == pytest.approx(3.0, abs=1e-12)
    assert qc.loop_capsule_radius_mm == pytest.approx(3.0, abs=1e-12)
    # 6.0 - 2.0 (imp) - 3.0 (loop_cap) = 1.0 mm (< 2.0 -> BELOW_MARGIN)
    assert qc.anterior_loop_clearance_mm == pytest.approx(1.0, abs=1e-12)
    assert qc.status == "BELOW_MARGIN"


def test_18_anterior_loop_zero_extension_and_bsr_reflect_index_fallback() -> None:
    path_bsr = CanalPath.bsr_reproduction(
        points=np.array([[20.0, 0.0, 0.0], [10.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        radii_mm=1.2,
    )
    qc = evaluate_anterior_loop_safety_zone(
        implant_platform_lps=(-2.0, 0.0, 15.0),
        implant_apex_lps=(-2.0, 0.0, 5.0),
        implant_radius_mm=1.5,
        canal_path=path_bsr,
        foramen_end="end",
        anterior_loop_extension_mm=0.0,
        foramen_radius_mm=2.0,
        min_safety_margin_mm=1.0,
    )
    # Zero extension collapses loop capsule to a sphere of radius 2.0 at (0,0,0):
    expected_loop = math.hypot(2.0, 5.0) - 1.5 - 2.0
    assert qc.anterior_loop_clearance_mm == pytest.approx(expected_loop, abs=1e-12)
    assert qc.anterior_loop_end_lps == pytest.approx(qc.foramen_point_lps, abs=1e-12)
    assert qc.status == "PASS"


def test_19_anterior_loop_mandatory_explicit_parameters_zero_hardcoded_defaults() -> None:
    path = CanalPath(points=np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), radii_mm=1.0)
    with pytest.raises(TypeError):
        evaluate_anterior_loop_safety_zone(  # type: ignore[call-arg]
            (0.0, 0.0, 12.0), (0.0, 0.0, 4.0), 1.5, path,
            foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=1.5,
        )
    q1 = evaluate_anterior_loop_safety_zone(
        (0.0, 0.0, 12.0), (0.0, 0.0, 4.0), 1.5, path,
        foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=1.5, min_safety_margin_mm=0.5,
    )
    q2 = evaluate_anterior_loop_safety_zone(
        (0.0, 0.0, 12.0), (0.0, 0.0, 4.0), 1.5, path,
        foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=1.5, min_safety_margin_mm=1.5,
    )
    assert q1.status == "PASS" and q2.status == "BELOW_MARGIN"


def test_20_anterior_loop_se3_1000mm_full_3d_rotation_invariance() -> None:
    pts0 = np.array(
        [[24.0, 10.0, -8.0], [16.0, 4.0, -7.0], [8.0, 0.0, -5.0], [1.0, -3.0, -4.0]],
        dtype=np.float64,
    )
    path0 = CanalPath(points=pts0, radii_mm=np.array([1.2, 1.4, 1.5, 1.6]))
    plat0 = np.array([-2.0, -4.5, 8.0], dtype=np.float64)
    apex0 = np.array([-2.5, -4.0, -1.0], dtype=np.float64)

    for fend in ("end", "start"):
        ref = evaluate_anterior_loop_safety_zone(
            plat0, apex0, 2.0, path0,
            foramen_end=fend, anterior_loop_extension_mm=5.0, foramen_radius_mm=2.2, min_safety_margin_mm=2.0,
        )
        for seed in (101, 202, 303, 404, 505, 606, 707, 808):
            pose = _se3_pose(seed, shift_mm=1000.0)
            rot = pose[:3, :3]
            path_t = CanalPath(points=frames.apply(pose, pts0), radii_mm=path0.radii_mm)
            plat_t = frames.apply(pose, plat0)[0]
            apex_t = frames.apply(pose, apex0)[0]
            qc_t = evaluate_anterior_loop_safety_zone(
                plat_t, apex_t, 2.0, path_t,
                foramen_end=fend, anterior_loop_extension_mm=5.0, foramen_radius_mm=2.2, min_safety_margin_mm=2.0,
            )
            assert qc_t.status == ref.status
            assert qc_t.collides == ref.collides
            assert qc_t.canal_clearance_mm == pytest.approx(ref.canal_clearance_mm, abs=1e-10)
            assert qc_t.anterior_loop_clearance_mm == pytest.approx(ref.anterior_loop_clearance_mm, abs=1e-10)
            assert qc_t.min_combined_clearance_mm == pytest.approx(ref.min_combined_clearance_mm, abs=1e-10)
            assert np.allclose(qc_t.exit_tangent_lps, rot @ np.asarray(ref.exit_tangent_lps), atol=1e-11)
            assert np.allclose(qc_t.foramen_point_lps, frames.apply(pose, np.asarray(ref.foramen_point_lps)), atol=1e-10)
            assert np.allclose(
                qc_t.anterior_loop_end_lps,
                frames.apply(pose, np.asarray(ref.anterior_loop_end_lps)),
                atol=1e-10,
            )


def test_21_anterior_loop_bool_np_bool_userlist_deque_nan_inf_10_400_and_1e200() -> None:
    path = CanalPath(points=np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), radii_mm=1.5)
    base = dict(
        foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0
    )

    for bad_vec in (
        UserList([0.0, True, 5.0]),
        deque([0.0, np.bool_(False), 5.0]),
        np.array([0.0, 0.0, True], dtype=object),
        (0.0, float("nan"), 5.0),
        (0.0, float("inf"), 5.0),
        (0.0, 10**400, 5.0),
        (1e200, 0.0, 5.0),
        "0,0,5",
        (0.0, 0.0),
    ):
        with pytest.raises(CanalError):
            evaluate_anterior_loop_safety_zone(bad_vec, (0.0, 0.0, 15.0), 2.0, path, **base)  # type: ignore[arg-type]
        with pytest.raises(CanalError):
            evaluate_anterior_loop_safety_zone((0.0, 0.0, 15.0), bad_vec, 2.0, path, **base)  # type: ignore[arg-type]

    for bad_num in (True, False, np.bool_(True), float("nan"), float("inf"), -float("inf"), 10**400, -0.1, "2"):
        with pytest.raises(CanalError):
            evaluate_anterior_loop_safety_zone((0, 0, 15), (0, 0, 5), bad_num, path, **base)  # type: ignore[arg-type]
        for kw in ("anterior_loop_extension_mm", "foramen_radius_mm", "min_safety_margin_mm"):
            with pytest.raises(CanalError):
                evaluate_anterior_loop_safety_zone((0, 0, 15), (0, 0, 5), 2.0, path, **{**base, kw: bad_num})  # type: ignore[arg-type]

    # 1e200 extension overflows squared segment norm -> CanalError (never silent PASS!):
    with pytest.raises(CanalError):
        evaluate_anterior_loop_safety_zone(
            (0, 0, 15), (0, 0, 5), 2.0, path, **{**base, "anterior_loop_extension_mm": 1e200}
        )
    # 0.0 implant_radius_mm must fail closed:
    with pytest.raises(CanalError):
        evaluate_anterior_loop_safety_zone((0, 0, 15), (0, 0, 5), 0.0, path, **base)


def test_22_anterior_loop_invalid_foramen_end_evil_str_and_forged_canal_path() -> None:
    path = CanalPath(points=np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), radii_mm=1.5)
    for bad_end in ("middle", "", "END", None, 1, _BenignSubStr("end"), _EvilStr("end", "start")):
        with pytest.raises(CanalError):
            evaluate_anterior_loop_safety_zone(
                (0, 0, 15), (0, 0, 5), 2.0, path,
                foramen_end=bad_end,  # type: ignore[arg-type]
                anterior_loop_extension_mm=4.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
            )

    # Zero-length implant (platform == apex):
    with pytest.raises(CanalError):
        evaluate_anterior_loop_safety_zone(
            (0, 0, 5), (0, 0, 5), 2.0, path,
            foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
        )

    # CanalPath subclass & shadowed bounded_polyline attribute rejected:
    class _SubCanal(CanalPath):
        pass

    sub_path = _SubCanal(points=path.points, radii_mm=path.radii_mm)
    with pytest.raises(CanalError):
        evaluate_anterior_loop_safety_zone(
            (0, 0, 15), (0, 0, 5), 2.0, sub_path,
            foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
        )

    tampered_path = CanalPath(points=path.points, radii_mm=path.radii_mm)
    object.__setattr__(tampered_path, "bounded_polyline", lambda *a, **k: (path.points, np.array([0.1]), 0.0, np.array([0.0, 20.0])))
    with pytest.raises(CanalError):
        evaluate_anterior_loop_safety_zone(
            (0, 0, 15), (0, 0, 5), 2.0, tampered_path,
            foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
        )


def test_23_canal_error_inheritance() -> None:
    assert issubclass(CanalError, GeometryError)
    assert issubclass(CanalError, ValueError)


# ---------------------------------------------------------------------------
# 4. Tamper-Proof, PHI-Free Diagnostics (reslice_measure_step.py)
# ---------------------------------------------------------------------------

def _sample_pass_ridge_and_loop() -> tuple[RidgeCrossSectionProfile, AnteriorLoopSafetyQC]:
    mask, aff = _box_bone_phantom(spacing=0.5)
    arch = _straight_arch()
    ridge = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(1.0, 3.0, 5.0), min_required_width_mm=6.0, min_required_height_mm=10.0,
        half_width_mm=10.0, half_height_mm=12.0, mask_certified=True,
    )
    path = CanalPath(points=np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), radii_mm=1.5)
    loop = evaluate_anterior_loop_safety_zone(
        (-3.0, 0.0, 17.0), (-3.0, 0.0, 7.0), 2.0, path,
        foramen_end="end", anterior_loop_extension_mm=5.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
    )
    return ridge, loop


def test_24_diagnostics_combined_statuses_and_strict_json_allow_nan_false() -> None:
    ridge_pass, loop_pass = _sample_pass_ridge_and_loop()
    mask, aff = _box_bone_phantom(spacing=0.5)
    arch = _straight_arch()
    ridge_unk = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=6.0, min_required_height_mm=10.0,
        half_width_mm=10.0, half_height_mm=12.0, mask_certified=False,
    )
    ridge_insuff = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=9.5, min_required_height_mm=10.0,
        half_width_mm=10.0, half_height_mm=12.0, mask_certified=True,
    )
    path = CanalPath(points=np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), radii_mm=1.5)
    loop_col = evaluate_anterior_loop_safety_zone(
        (-3.0, 0.0, 13.5), (-3.0, 0.0, 3.5), 2.0, path,
        foramen_end="end", anterior_loop_extension_mm=5.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
    )
    loop_margin = evaluate_anterior_loop_safety_zone(
        (-3.0, 0.0, 15.0), (-3.0, 0.0, 5.0), 2.0, path,
        foramen_end="end", anterior_loop_extension_mm=5.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
    )

    cases = [
        (None, None, "UNKNOWN"),
        (ridge_pass, None, "PASS"),
        (None, loop_pass, "PASS"),
        (ridge_pass, loop_pass, "PASS"),
        (ridge_unk, loop_pass, "UNKNOWN"),
        (ridge_unk, loop_col, "FAIL"),
        (ridge_insuff, loop_pass, "FAIL"),
        (ridge_pass, loop_margin, "FAIL"),
    ]
    for rp, lp, expected_overall in cases:
        diag = ridge_and_anterior_loop_diagnostics(rp, lp, site_id="SITE-46")
        assert diag["overall_status"] == expected_overall
        assert diag["measurement_grade"] == "ESTIMATED"
        assert diag["status"] == "ESTIMATED"
        assert diag["review_status"] == "draft_ai"
        assert diag["requires_doctor_confirmation"] is True
        assert diag["phi_free"] is True
        assert diag["frame"] == "CBCT_LPS"
        encoded = json.dumps(diag, allow_nan=False, ensure_ascii=False)
        assert isinstance(encoded, str) and len(encoded) > 20


def test_25_diagnostics_rejects_forged_ridge_dataclass_subclass_and_tampering() -> None:
    ridge_pass, loop_pass = _sample_pass_ridge_and_loop()

    # 1. Subclass of RidgeCrossSectionProfile:
    class _ForgedRidge(RidgeCrossSectionProfile):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    forged_sub = _ForgedRidge(**{k: getattr(ridge_pass, k) for k in ridge_pass.__dataclass_fields__})
    with pytest.raises(ResliceMeasureError):
        ridge_and_anterior_loop_diagnostics(forged_sub, loop_pass)

    # 2. Shadowed validate method + forged status on uncertified profile:
    mask, aff = _box_bone_phantom(spacing=0.5)
    ridge_unk = measure_arch_cross_section_ridge_profile(
        _straight_arch(), 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=6.0, min_required_height_mm=10.0,
        half_width_mm=10.0, half_height_mm=12.0, mask_certified=False,
    )
    object.__setattr__(ridge_unk, "validate", lambda: None)
    object.__setattr__(ridge_unk, "status", "PASS")
    with pytest.raises(ResliceMeasureError):
        ridge_and_anterior_loop_diagnostics(ridge_unk, loop_pass)

    # 3. Direct field mutations (forged min_width_mm, forged child meets_min_width, forged child width sum,
    #    forged requires_doctor_confirmation=False, review_status="approved", NaN, bool):
    def _fresh_ridge() -> RidgeCrossSectionProfile:
        return _sample_pass_ridge_and_loop()[0]

    mutations = [
        ("min_width_mm", 99.0),
        ("status", "UNKNOWN"),
        ("ridge_height_mm", 99.0),
        ("requires_doctor_confirmation", False),
        ("review_status", "approved"),
        ("measurement_grade", "CERTIFIED"),
        ("s_mm", float("nan")),
        ("s_mm", True),
        ("min_required_width_mm", np.bool_(True)),
        ("reason", "spurious_reason"),
        ("crest_lps", (5.0, 0.0, 6.0)),
        ("extra_attr", 123),
    ]
    for attr, val in mutations:
        r_bad = _fresh_ridge()
        object.__setattr__(r_bad, attr, val)
        with pytest.raises(ResliceMeasureError):
            ridge_and_anterior_loop_diagnostics(r_bad, loop_pass)

    # 4. Tampered child RidgeDepthWidthMeasurement (forged meets_min_width or subclass or extra attr):
    r_child_bad = _fresh_ridge()
    bad_child = r_child_bad.depth_widths[0]
    object.__setattr__(bad_child, "meets_min_width", False)
    with pytest.raises(ResliceMeasureError):
        ridge_and_anterior_loop_diagnostics(r_child_bad, loop_pass)

    class _SubChild(RidgeDepthWidthMeasurement):
        def __post_init__(self) -> None:
            pass

    r_sub_child = _fresh_ridge()
    sub_c = _SubChild(**{k: getattr(r_sub_child.depth_widths[0], k) for k in r_sub_child.depth_widths[0].__dataclass_fields__})
    object.__setattr__(r_sub_child, "depth_widths", (sub_c,))
    with pytest.raises(ResliceMeasureError):
        ridge_and_anterior_loop_diagnostics(r_sub_child, loop_pass)


def test_26_diagnostics_rejects_forged_anterior_loop_dataclass_and_tampering() -> None:
    ridge_pass, _ = _sample_pass_ridge_and_loop()
    path = CanalPath(points=np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), radii_mm=1.5)

    def _fresh_col() -> AnteriorLoopSafetyQC:
        return evaluate_anterior_loop_safety_zone(
            (-3.0, 0.0, 13.5), (-3.0, 0.0, 3.5), 2.0, path,
            foramen_end="end", anterior_loop_extension_mm=5.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
        )

    # 1. Subclass rejected:
    class _ForgedLoop(AnteriorLoopSafetyQC):
        def __post_init__(self) -> None:
            pass

        def validate(self) -> None:
            pass

    col0 = _fresh_col()
    forged_sub = _ForgedLoop(**{k: getattr(col0, k) for k in col0.__dataclass_fields__})
    with pytest.raises(ResliceMeasureError):
        ridge_and_anterior_loop_diagnostics(ridge_pass, forged_sub)

    # 2. Shadowed validate + forged PASS on colliding implant:
    col_shadow = _fresh_col()
    object.__setattr__(col_shadow, "validate", lambda: None)
    object.__setattr__(col_shadow, "status", "PASS")
    object.__setattr__(col_shadow, "collides", False)
    with pytest.raises(ResliceMeasureError):
        ridge_and_anterior_loop_diagnostics(ridge_pass, col_shadow)

    # 3. Individual tampered fields:
    mutations = [
        ("status", "PASS"),
        ("collides", False),
        ("min_combined_clearance_mm", 5.0),
        ("loop_capsule_radius_mm", 0.5),
        ("anterior_loop_end_lps", (0.0, 0.0, 0.0)),
        ("requires_doctor_confirmation", False),
        ("review_status", "approved"),
        ("canal_clearance_mm", float("nan")),
        ("anterior_loop_clearance_mm", True),
        ("extra_shadow", "x"),
    ]
    for attr, val in mutations:
        bad = _fresh_col()
        object.__setattr__(bad, attr, val)
        with pytest.raises(ResliceMeasureError):
            ridge_and_anterior_loop_diagnostics(ridge_pass, bad)


def test_27_diagnostics_rejects_evil_str_and_str_subclasses() -> None:
    ridge_pass, loop_pass = _sample_pass_ridge_and_loop()
    for bad_id in (
        _BenignSubStr("SITE-46"),
        _EvilStr("SITE-46", "PatientName: Alice"),
        _FlipFlopEvilStr("SITE-46", "PatientName: Bob"),
        _RaisingEvilStr("SITE-46"),
    ):
        with pytest.raises(ResliceMeasureError) as exc_info:
            ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=bad_id)
        assert "Alice" not in str(exc_info.value)
        assert "Bob" not in str(exc_info.value)

    # EvilStr injected into ridge_profile.reason and anterior_loop_qc.foramen_end:
    r_bad = _sample_pass_ridge_and_loop()[0]
    object.__setattr__(r_bad, "reason", _EvilStr("ok", "PatientName: Secret"))
    with pytest.raises(ResliceMeasureError) as exc_r:
        ridge_and_anterior_loop_diagnostics(r_bad, loop_pass)
    assert "Secret" not in str(exc_r.value)

    l_bad = _sample_pass_ridge_and_loop()[1]
    object.__setattr__(l_bad, "foramen_end", _BenignSubStr("end"))
    with pytest.raises(ResliceMeasureError):
        ridge_and_anterior_loop_diagnostics(ridge_pass, l_bad)


def test_28_diagnostics_blocks_phi_markers_paths_and_f06_with_zero_echo() -> None:
    ridge_pass, loop_pass = _sample_pass_ridge_and_loop()
    nfd_vn = unicodedata.normalize("NFD", "Bệnh nhân: NguyenVanSecret")
    phi_payloads = [
        ("PatientName: NguyenVanA", "NguyenVanA"),
        ("PatientName=TranThiB", "TranThiB"),
        ("PatientID: PID98765", "PID98765"),
        ("Bệnh nhân: LeVanC", "LeVanC"),
        (nfd_vn, "NguyenVanSecret"),
        ("Họ tên: PhamThiD", "PhamThiD"),
        ("BN: SecretBN", "SecretBN"),
        ("MRN: SecretMRN", "SecretMRN"),
        ("P\u200batientName: ZwspSecret", "ZwspSecret"),
        ("PatientName\uff1aFullwidthSecret", "FullwidthSecret"),
        ("/" + "Users" + "/alice/cbct_secret.dcm", "cbct_secret"),
        ("file://" + "/etc/secret_hosts", "secret_hosts"),
        ("~" + "/Desktop/patient_secret", "patient_secret"),
        ("C:" + "\\" + "Patients\\SecretFolder", "SecretFolder"),
        ("\\\\clinic-nas\\share\\secret_case", "secret_case"),
        ("relative/path_secret", "path_secret"),
        ("win\\backslash_secret", "backslash_secret"),
        ("alice.secret@clinic.example", "alice.secret"),
        ("+84 912 345 678", "912"),
        ("0912345678", "0912345678"),
        ("079091001234", "079091001234"),
    ]
    for payload, secret_tok in phi_payloads:
        with pytest.raises(ResliceMeasureError) as exc_info:
            ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=payload)
        assert secret_tok not in str(exc_info.value)

        # Also test PHI injected into ridge_profile.reason:
        r_inj = _sample_pass_ridge_and_loop()[0]
        object.__setattr__(r_inj, "reason", payload)
        with pytest.raises(ResliceMeasureError) as exc_r:
            ridge_and_anterior_loop_diagnostics(r_inj, loop_pass)
        assert secret_tok not in str(exc_r.value)

    # F06 quantitative bone density terms blocked:
    for f06_bad in ("Misch D2 bone", "mean_hu_450", "850 HU"):
        with pytest.raises(ResliceMeasureError):
            ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=f06_bad)


def test_29_diagnostics_leaves_review_graph_100_percent_immutable() -> None:
    graph = review.ReviewGraph()
    graph.add(review.Artifact(id="anatomy_bone", kind="mask"))
    graph.add(review.Artifact(id="anatomy_canal", kind="canal"))
    graph.add(review.Artifact(id="bone_quality_form", kind="assessment", depends_on=["anatomy_bone"]))
    before = _graph_snapshot(graph)
    ridge_pass, loop_pass = _sample_pass_ridge_and_loop()
    diag = ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id="SITE-46")
    assert diag["overall_status"] == "PASS"
    assert diag["review_status"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert _graph_snapshot(graph) == before


def test_30_real_lower_and_real_upper_end_to_end_smoke_and_se3_invariance() -> None:
    bundles_dir = _find_demo_bundles_dir()
    if bundles_dir is None:
        pytest.skip("Demo bundles real_lower/real_upper not present")

    cfg = PanoConfig(
        min_control_points=3,
        curve_samples=65,
        pixel_spacing_s_mm=0.5,
        pixel_spacing_z_mm=0.5,
        slab_thickness_mm=8.0,
        slab_step_mm=1.0,
        z_min_mm=-20.0,
        z_max_mm=40.0,
        projection_mode="mip",
        min_tooth_voxels=20,
        min_confidence_threshold=0.5,
        missing_gap_ratio_threshold=1.5,
        midline_tolerance_mm=2.0,
        max_arch_offset_mm=10.0,
    )

    for case_key, bone_key, teeth_key, jaw, occ_axis in (
        ("real_lower", "mandible", "lower_teeth", "lower", (0.0, 0.0, 1.0)),
        ("real_upper", "maxilla_skull", "upper_teeth", "upper", (0.0, 0.0, -1.0)),
    ):
        case_dir = bundles_dir / case_key
        with np.load(case_dir / "arrays.npz") as arr_z:
            aff = np.asarray(arr_z["volume_affine_lps"], dtype=np.float64)
        with np.load(case_dir / "seg.npz") as seg_z:
            bone_mask = np.asarray(seg_z[f"mask__{bone_key}"], dtype=bool)
            teeth_mask = np.asarray(seg_z[f"mask__{teeth_key}"], dtype=bool)
            canal_mask = (
                np.asarray(seg_z["mask__mandibular_canal"], dtype=bool)
                if "mask__mandibular_canal" in seg_z
                else None
            )

        # Derive an arch centerline across the teeth bounding band in CBCT_LPS:
        tk, tj, ti = np.nonzero(teeth_mask)
        step = max(1, len(tk) // 4000)
        ijk_sub = np.column_stack((ti[::step], tj[::step], tk[::step])).astype(np.float64)
        pts_lps = (aff[:3, :3] @ ijk_sub.T).T + aff[:3, 3]
        x_qs = np.quantile(pts_lps[:, 0], [0.12, 0.30, 0.50, 0.70, 0.88])
        z_med = float(np.median(pts_lps[:, 2]))
        ctrl = []
        for idx, xq in enumerate(x_qs):
            band = pts_lps[np.abs(pts_lps[:, 0] - xq) <= 6.0]
            ym = float(np.median(band[:, 1])) if len(band) else float(np.median(pts_lps[:, 1]))
            ctrl.append([float(xq), ym, z_med])
        # Guarantee anterior bow at center control point so fit_arch_curve accepts cleanly:
        ctrl_arr = np.asarray(ctrl, dtype=np.float64)
        mid_y_chord = 0.5 * (ctrl_arr[0, 1] + ctrl_arr[-1, 1])
        if ctrl_arr[2, 1] >= mid_y_chord - 2.0:
            ctrl_arr[2, 1] = mid_y_chord - 12.0
            ctrl_arr[1, 1] = min(ctrl_arr[1, 1], mid_y_chord - 6.0)
            ctrl_arr[3, 1] = min(ctrl_arr[3, 1], mid_y_chord - 6.0)

        arch = fit_arch_curve(ctrl_arr, config=cfg, arch_jaw=jaw)
        s_mid = 0.35 * arch.arc_length_mm

        # DentalSegmentator masks are uncertified AI drafts -> mask_certified=False -> UNKNOWN!
        prof = measure_arch_cross_section_ridge_profile(
            arch,
            s_mid,
            bone_mask=bone_mask,
            bone_affine=aff,
            occlusal_axis_lps=occ_axis,
            depths_below_crest_mm=(1.0, 3.0, 5.0),
            min_required_width_mm=5.5,
            min_required_height_mm=8.0,
            half_width_mm=14.0,
            half_height_mm=20.0,
            step_mm=0.25,
            mask_certified=False,
        )
        assert prof.status == "UNKNOWN"
        assert prof.requires_doctor_confirmation is True
        assert prof.review_status == "draft_ai"
        assert prof.measurement_grade == "ESTIMATED"

        # SE(3) 1000 mm invariance on the real CBCT bone mask:
        pose = _se3_pose(94 if jaw == "lower" else 95, shift_mm=1000.0)
        prof_t = measure_arch_cross_section_ridge_profile(
            _transform_arch_se3(arch, pose),
            s_mid,
            bone_mask=bone_mask,
            bone_affine=pose @ aff,
            occlusal_axis_lps=pose[:3, :3] @ np.asarray(occ_axis, dtype=np.float64),
            depths_below_crest_mm=(1.0, 3.0, 5.0),
            min_required_width_mm=5.5,
            min_required_height_mm=8.0,
            half_width_mm=14.0,
            half_height_mm=20.0,
            step_mm=0.25,
            mask_certified=False,
        )
        assert prof_t.status == prof.status
        assert prof_t.fov_truncated == prof.fov_truncated
        assert prof_t.bone_empty_at_station == prof.bone_empty_at_station
        if prof.ridge_height_mm is not None:
            assert prof_t.ridge_height_mm == pytest.approx(prof.ridge_height_mm, abs=1e-6)

        loop_qc = None
        if case_key == "real_lower" and canal_mask is not None and bool(canal_mask.any()):
            ck, cj, ci = np.nonzero(canal_mask)
            c_ijk = np.column_stack((ci, cj, ck)).astype(np.float64)
            c_lps = (aff[:3, :3] @ c_ijk.T).T + aff[:3, 3]
            # Pick right-side canal (x < median x) and trace anterior-most -> posterior-most endpoints:
            right_pts = c_lps[c_lps[:, 0] < float(np.median(c_lps[:, 0]))]
            if len(right_pts) >= 50:
                p_post = right_pts[int(np.argmax(right_pts[:, 1]))]
                p_ant = right_pts[int(np.argmin(right_pts[:, 1]))]
                try:
                    c_path = centerline_from_mask(LabelMap(canal_mask, aff), p_post, p_ant)
                except GeometryError:
                    c_path = CanalPath(points=np.vstack([p_post, 0.5 * (p_post + p_ant), p_ant]), radii_mm=1.5)
                foramen_pt = c_path.points[-1]
                imp_plat = foramen_pt + np.array([0.0, -3.0, 14.0], dtype=np.float64)
                imp_apex = foramen_pt + np.array([0.0, -3.0, 4.0], dtype=np.float64)
                loop_qc = evaluate_anterior_loop_safety_zone(
                    imp_plat, imp_apex, 2.0, c_path,
                    foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
                )
                assert loop_qc.status in ("PASS", "BELOW_MARGIN", "COLLISION")

        diag = ridge_and_anterior_loop_diagnostics(prof, loop_qc, site_id=f"CASE-{case_key.upper()}")
        assert diag["review_status"] == "draft_ai"
        assert diag["measurement_grade"] == "ESTIMATED"
        assert diag["requires_doctor_confirmation"] is True
        assert diag["phi_free"] is True
        json.dumps(diag, allow_nan=False, ensure_ascii=False)


def test_31_ridge_disjoint_buccal_island_does_not_inflate_contiguous_width() -> None:
    # Main ridge spans y in [-3, +3] (width 6.0 mm); disconnected bone island sits at y in [-9, -6]!
    mask, aff = _box_bone_phantom(
        spacing=0.5, x_range=(-8.0, 8.0), y_range=(-3.0, 3.0), z_range=(-5.0, 5.0), pad_mm=10.0
    )
    nk, nj, ni = mask.shape
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    yw = aff[1, 3] + jj * aff[1, 1]
    zw = aff[2, 3] + kk * aff[2, 2]
    island = (yw >= -9.0) & (yw <= -6.0) & (zw >= -4.0) & (zw <= 4.0)
    mask_with_island = mask | island

    prof = measure_arch_cross_section_ridge_profile(
        _straight_arch(), 10.0, bone_mask=mask_with_island, bone_affine=aff,
        occlusal_axis_lps=(0, 0, 1), depths_below_crest_mm=(2.0, 5.0),
        min_required_width_mm=5.5, min_required_height_mm=8.0,
        half_width_mm=12.0, half_height_mm=10.0, step_mm=0.25, mask_certified=True,
    )
    # Must measure ONLY the contiguous bone span across centerline (6.0 mm), ignoring disconnected island!
    for m in prof.depth_widths:
        assert m.width_mm == pytest.approx(6.0, abs=1e-6)
        assert m.buccal_extent_mm == pytest.approx(3.0, abs=1e-6)
        assert m.lingual_extent_mm == pytest.approx(3.0, abs=1e-6)


def test_32_anterior_loop_parallel_and_nearly_parallel_segments_exactness() -> None:
    # Canal along +X from (20, 0, 0) to (0, 0, 0), radius 1.0, foramen_radius 1.0, ext 5.0 -> (-5, 0, 0).
    path = CanalPath(points=np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), radii_mm=1.0)
    # 1. Exact parallel overlapping implant along +X at z = 5.0, r_imp = 1.5 -> gap = 5.0 - 1.5 - 1.0 = 2.5 mm.
    qc_par = evaluate_anterior_loop_safety_zone(
        (2.0, 0.0, 5.0), (12.0, 0.0, 5.0), 1.5, path,
        foramen_end="end", anterior_loop_extension_mm=5.0, foramen_radius_mm=1.0, min_safety_margin_mm=2.0,
    )
    assert qc_par.canal_clearance_mm == pytest.approx(2.5, abs=1e-9)
    assert qc_par.status == "PASS"

    # 2. Anti-parallel overlapping implant along -X at z = 5.0:
    qc_anti = evaluate_anterior_loop_safety_zone(
        (12.0, 0.0, 5.0), (2.0, 0.0, 5.0), 1.5, path,
        foramen_end="end", anterior_loop_extension_mm=5.0, foramen_radius_mm=1.0, min_safety_margin_mm=2.0,
    )
    assert qc_anti.canal_clearance_mm == pytest.approx(2.5, abs=1e-9)

    # 3. Nearly parallel (angle = 1e-9 rad) implant directly above anterior loop:
    qc_near = evaluate_anterior_loop_safety_zone(
        (-4.0, 0.0, 5.0), (-1.0, 3e-9, 5.0), 1.5, path,
        foramen_end="end", anterior_loop_extension_mm=5.0, foramen_radius_mm=1.0, min_safety_margin_mm=2.0,
    )
    assert qc_near.anterior_loop_clearance_mm == pytest.approx(2.5, abs=1e-7)
    assert qc_near.status == "PASS"


# ---------------------------------------------------------------------------
# 5. AUDIT-V294 R2 Regression Tests (P1-1..P1-3, P2-1..P2-3, P3-1..P3-2)
# ---------------------------------------------------------------------------

class _EvilFloat(float):
    pass


class _SelfReturnFloat(float):
    def __float__(self) -> float:  # type: ignore[override]
        return self


class _EvilInt(int):
    pass


def test_33_p1_1_opposing_jaw_never_hijacks_centerline_synthetic_and_real_cases() -> None:
    # 1. Exact AUDIT-V294 repro: insufficient mandible z in [-4, 0] (h=4, w=3) + opposing maxilla
    #    z in [+5, +15] (h=10, w=8), arch at z=-1, half_height=18 -> MUST pick mandible FAIL, NOT maxilla PASS!
    spacing = 0.5
    ox, oy, oz = -10.0 - 0.5 * spacing, -12.0 - 0.5 * spacing, -14.0 - 0.5 * spacing
    ni, nj, nk = 44, 52, 76
    aff = np.diag([spacing, spacing, spacing, 1.0]).astype(np.float64)
    aff[:3, 3] = [ox, oy, oz]
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    xw = ox + ii * spacing
    yw = oy + jj * spacing
    zw = oz + kk * spacing
    eps = 1e-9
    mandible = (
        (xw >= -6.0 - eps) & (xw <= 6.0 + eps)
        & (yw >= -1.5 - eps) & (yw <= 1.5 + eps)
        & (zw >= -4.0 - eps) & (zw <= 0.0 + eps)
    )
    maxilla = (
        (xw >= -6.0 - eps) & (xw <= 6.0 + eps)
        & (yw >= -4.0 - eps) & (yw <= 4.0 + eps)
        & (zw >= 5.0 - eps) & (zw <= 15.0 + eps)
    )
    comb = (mandible | maxilla).astype(bool)

    arch_in_bone = _straight_arch(x0=-10.0, x1=10.0, y0=0.0, z0=-1.0, jaw="lower")
    prof_in = measure_arch_cross_section_ridge_profile(
        arch_in_bone, 10.0, bone_mask=comb, bone_affine=aff, occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(1.0, 2.0), min_required_width_mm=6.0, min_required_height_mm=8.0,
        half_width_mm=10.0, half_height_mm=18.0, step_mm=0.25, mask_certified=True,
    )
    assert prof_in.fov_truncated is False
    assert prof_in.status == "INSUFFICIENT_BONE"
    assert prof_in.reason == "insufficient_height_and_width"
    assert prof_in.ridge_height_mm == pytest.approx(4.0, abs=1e-6)
    assert prof_in.crest_lps[2] == pytest.approx(0.0, abs=1e-6)
    assert prof_in.min_width_mm == pytest.approx(3.0, abs=1e-6)

    # 2. Arch in occlusal air at z=+3.0 (closer to opposing maxilla +5 than mandible 0):
    #    MUST search apically first and still pick mandible, never jumping across interocclusal air!
    arch_air = _straight_arch(x0=-10.0, x1=10.0, y0=0.0, z0=3.0, jaw="lower")
    prof_air = measure_arch_cross_section_ridge_profile(
        arch_air, 10.0, bone_mask=comb, bone_affine=aff, occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(1.0, 2.0), min_required_width_mm=6.0, min_required_height_mm=8.0,
        half_width_mm=10.0, half_height_mm=18.0, step_mm=0.25, mask_certified=True,
    )
    assert prof_air.status == "INSUFFICIENT_BONE"
    assert prof_air.ridge_height_mm == pytest.approx(4.0, abs=1e-6)
    assert prof_air.crest_lps[2] == pytest.approx(0.0, abs=1e-6)

    # 3. Single-jaw arch sitting slightly apical to ridge (no apical bone) falls back to nearest coronal run:
    arch_below = _straight_arch(x0=-10.0, x1=10.0, y0=0.0, z0=-6.0, jaw="lower")
    prof_below = measure_arch_cross_section_ridge_profile(
        arch_below, 10.0, bone_mask=mandible.astype(bool), bone_affine=aff,
        occlusal_axis_lps=(0.0, 0.0, 1.0), depths_below_crest_mm=(1.0, 2.0),
        min_required_width_mm=2.5, min_required_height_mm=3.5,
        half_width_mm=10.0, half_height_mm=12.0, step_mm=0.25, mask_certified=True,
    )
    assert prof_below.status == "PASS"
    assert prof_below.ridge_height_mm == pytest.approx(4.0, abs=1e-6)

    # 4. Real CBCT combined mandible|maxilla_skull across 7 stations on real_lower & real_upper:
    bundles_dir = _find_demo_bundles_dir()
    if bundles_dir is not None:
        cfg = PanoConfig(
            min_control_points=3, curve_samples=65, pixel_spacing_s_mm=0.5, pixel_spacing_z_mm=0.5,
            slab_thickness_mm=8.0, slab_step_mm=1.0, z_min_mm=-20.0, z_max_mm=40.0,
            projection_mode="mip", min_tooth_voxels=20, min_confidence_threshold=0.5,
            missing_gap_ratio_threshold=1.5, midline_tolerance_mm=2.0, max_arch_offset_mm=10.0,
        )
        for case_key, tgt_key, opp_key, teeth_key, jaw, occ_axis in (
            ("real_lower", "mandible", "maxilla_skull", "lower_teeth", "lower", (0.0, 0.0, 1.0)),
            ("real_upper", "maxilla_skull", "mandible", "upper_teeth", "upper", (0.0, 0.0, -1.0)),
        ):
            cdir = bundles_dir / case_key
            with np.load(cdir / "arrays.npz") as arr_z:
                c_aff = np.asarray(arr_z["volume_affine_lps"], dtype=np.float64)
            with np.load(cdir / "seg.npz") as seg_z:
                tgt_m = np.asarray(seg_z[f"mask__{tgt_key}"], dtype=bool)
                opp_m = np.asarray(seg_z[f"mask__{opp_key}"], dtype=bool)
                comb_m = tgt_m | opp_m
                teeth_m = np.asarray(seg_z[f"mask__{teeth_key}"], dtype=bool)
            tk, tj, ti = np.nonzero(teeth_m)
            step = max(1, len(tk) // 4000)
            ijk_sub = np.column_stack((ti[::step], tj[::step], tk[::step])).astype(np.float64)
            pts_lps = (c_aff[:3, :3] @ ijk_sub.T).T + c_aff[:3, 3]
            x_qs = np.quantile(pts_lps[:, 0], [0.12, 0.30, 0.50, 0.70, 0.88])
            z_med = float(np.median(pts_lps[:, 2]))
            ctrl = []
            for xq in x_qs:
                band = pts_lps[np.abs(pts_lps[:, 0] - xq) <= 6.0]
                ym = float(np.median(band[:, 1])) if len(band) else float(np.median(pts_lps[:, 1]))
                ctrl.append([float(xq), ym, z_med])
            ctrl_arr = np.asarray(ctrl, dtype=np.float64)
            mid_y = 0.5 * (ctrl_arr[0, 1] + ctrl_arr[-1, 1])
            if ctrl_arr[2, 1] >= mid_y - 2.0:
                ctrl_arr[2, 1] = mid_y - 12.0
                ctrl_arr[1, 1] = min(ctrl_arr[1, 1], mid_y - 6.0)
                ctrl_arr[3, 1] = min(ctrl_arr[3, 1], mid_y - 6.0)
            arch_real = fit_arch_curve(ctrl_arr, config=cfg, arch_jaw=jaw)
            for frac in (0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85):
                s_st = frac * arch_real.arc_length_mm
                p_tgt = measure_arch_cross_section_ridge_profile(
                    arch_real, s_st, bone_mask=tgt_m, bone_affine=c_aff,
                    occlusal_axis_lps=occ_axis, depths_below_crest_mm=(1.0, 3.0),
                    min_required_width_mm=5.0, min_required_height_mm=8.0,
                    half_width_mm=14.0, half_height_mm=25.0, step_mm=0.25, mask_certified=False,
                )
                p_comb = measure_arch_cross_section_ridge_profile(
                    arch_real, s_st, bone_mask=comb_m, bone_affine=c_aff,
                    occlusal_axis_lps=occ_axis, depths_below_crest_mm=(1.0, 3.0),
                    min_required_width_mm=5.0, min_required_height_mm=8.0,
                    half_width_mm=14.0, half_height_mm=25.0, step_mm=0.25, mask_certified=False,
                )
                assert p_comb.crest_lps == pytest.approx(p_tgt.crest_lps, abs=1e-6)
                assert p_comb.ridge_height_mm == pytest.approx(p_tgt.ridge_height_mm, abs=1e-6)


def test_34_p1_2_window_clipping_and_near_face_cbct_fov_truncation_unknown() -> None:
    # 1. Exact AUDIT-V294 knife-edge repro: z in [-10, +10], w(d)=2+0.8*d profiled with half_height_mm=5.0
    spacing = 0.25
    ox, oy, oz = -6.0 - 0.5 * spacing, -14.0 - 0.5 * spacing, -14.0 - 0.5 * spacing
    ni, nj, nk = 52, 116, 116
    aff = np.diag([spacing, spacing, spacing, 1.0]).astype(np.float64)
    aff[:3, 3] = [ox, oy, oz]
    kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    xw = ox + ii * spacing
    yw = oy + jj * spacing
    zw = oz + kk * spacing
    half_w = 0.5 * (2.0 + 0.8 * (10.0 - zw))
    knife_mask = (
        (xw >= -4.0) & (xw <= 4.0) & (zw >= -10.0) & (zw <= 10.0) & (np.abs(yw) <= half_w)
    ).astype(bool)
    arch = _straight_arch(x0=-6.0, x1=6.0, y0=0.0, z0=0.0, jaw="lower")
    prof_clip = measure_arch_cross_section_ridge_profile(
        arch, 6.0, bone_mask=knife_mask, bone_affine=aff, occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(1.0, 2.0), min_required_width_mm=5.0, min_required_height_mm=8.0,
        half_width_mm=12.0, half_height_mm=5.0, step_mm=0.25, mask_certified=True,
    )
    assert prof_clip.fov_truncated is True
    assert prof_clip.status == "UNKNOWN"
    assert prof_clip.reason == "fov_truncated"

    # 2. Individual window-edge clips: crest-only, apex-only, buccal-only, lingual-only -> ALL UNKNOWN!
    box_mask, box_aff = _box_bone_phantom(spacing=0.5, x_range=(-6.0, 6.0), y_range=(-4.0, 4.0), z_range=(-6.0, 6.0))
    # Crest-only clipped (arch z=+4, hh=4 -> window z in [0, 8], clips? Wait: box top is z=6, window top is +8 -> shift arch to z=-2, hh=5 -> window [-7, +3] clips crest at +3, apex at -6 unclipped!)
    p_crest = measure_arch_cross_section_ridge_profile(
        _straight_arch(z0=-2.0), 10.0, bone_mask=box_mask, bone_affine=box_aff,
        occlusal_axis_lps=(0, 0, 1), depths_below_crest_mm=(1.0,), min_required_width_mm=4.0,
        min_required_height_mm=4.0, half_width_mm=8.0, half_height_mm=5.0, step_mm=0.25, mask_certified=True,
    )
    assert p_crest.fov_truncated is True and p_crest.status == "UNKNOWN"

    # Apex-only clipped (arch z=+2, hh=5 -> window [-3, +7] clips apex at -3, crest at +6 unclipped!)
    p_apex = measure_arch_cross_section_ridge_profile(
        _straight_arch(z0=2.0), 10.0, bone_mask=box_mask, bone_affine=box_aff,
        occlusal_axis_lps=(0, 0, 1), depths_below_crest_mm=(1.0,), min_required_width_mm=4.0,
        min_required_height_mm=4.0, half_width_mm=8.0, half_height_mm=5.0, step_mm=0.25, mask_certified=True,
    )
    assert p_apex.fov_truncated is True and p_apex.status == "UNKNOWN"

    # Buccal/lingual clipped (y in [-4, 4], half_width_mm=3.0 -> c_l==0 and c_b==n_u-1!)
    p_width = measure_arch_cross_section_ridge_profile(
        _straight_arch(z0=0.0), 10.0, bone_mask=box_mask, bone_affine=box_aff,
        occlusal_axis_lps=(0, 0, 1), depths_below_crest_mm=(2.0,), min_required_width_mm=4.0,
        min_required_height_mm=8.0, half_width_mm=3.0, half_height_mm=10.0, step_mm=0.25, mask_certified=True,
    )
    assert p_width.fov_truncated is True and p_width.status == "UNKNOWN"

    # 3. Near-face CBCT FOV truncation repro: mask[0]=True with window bottom stopping at k=0.54!
    sp = 0.5
    nf_ni, nf_nj, nf_nk = 30, 30, 30
    nf_aff = np.diag([sp, sp, sp, 1.0]).astype(np.float64)
    nf_aff[:3, 3] = [-7.5, -7.5, 0.0]  # k=0 is z=0.0, k=0.54 is z=0.27
    kk2, jj2, ii2 = np.meshgrid(np.arange(nf_nk), np.arange(nf_nj), np.arange(nf_ni), indexing="ij")
    xw2 = nf_aff[0, 3] + ii2 * sp
    yw2 = nf_aff[1, 3] + jj2 * sp
    zw2 = nf_aff[2, 3] + kk2 * sp
    nf_mask = ((np.abs(xw2) <= 5.0) & (np.abs(yw2) <= 4.0) & (zw2 <= 10.0)).astype(bool)
    assert bool(nf_mask[0, 15, 15]) is True  # bone touches k=0 CBCT face!
    # Arch at z=5.27, half_height=5.0 -> bottom sample at z=0.27 => k=0.54 (>= _RIDGE_FOV_FACE_MARGIN)!
    p_nf = measure_arch_cross_section_ridge_profile(
        _straight_arch(x0=-5.0, x1=5.0, z0=5.27), 5.0, bone_mask=nf_mask, bone_affine=nf_aff,
        occlusal_axis_lps=(0, 0, 1), depths_below_crest_mm=(2.0,), min_required_width_mm=4.0,
        min_required_height_mm=6.0, half_width_mm=6.0, half_height_mm=5.0, step_mm=0.25, mask_certified=True,
    )
    assert p_nf.fov_truncated is True and p_nf.status == "UNKNOWN"

    # 4. Clean interior bone 1 voxel inside k=0 (mask[0]=False, mask[1]=True -> apex at k=0.5 <= 1.0, mask[0]=False):
    #    MUST NOT false-positive as fov_truncated!
    clean_mask = nf_mask.copy()
    clean_mask[0, :, :] = False
    p_clean = measure_arch_cross_section_ridge_profile(
        _straight_arch(x0=-5.0, x1=5.0, z0=5.0), 5.0, bone_mask=clean_mask, bone_affine=nf_aff,
        occlusal_axis_lps=(0, 0, 1), depths_below_crest_mm=(2.0,), min_required_width_mm=6.0,
        min_required_height_mm=8.0, half_width_mm=6.0, half_height_mm=8.0, step_mm=0.25, mask_certified=True,
    )
    assert p_clean.fov_truncated is False
    assert p_clean.status == "PASS"


def test_35_p1_3_phi_delimiter_prefixes_dob_forbidden_literals_and_reason_allowlist() -> None:
    ridge_pass, loop_pass = _sample_pass_ridge_and_loop()
    # All 10 site_id PHI bypass payloads from AUDIT-V294 + Vietnamese diacritic/DOB/digit-letter variants:
    audit_phi_site_ids = [
        ("SITE-PatientName:NguyenVanA", "NguyenVanA"),
        ("SITE_PatientName=NguyenVanA", "NguyenVanA"),
        ("FDI46-PatientID:PT999", "PT999"),
        ("FDI46-MRN:88991", "88991"),
        ("FDI46:MRN=88991", "88991"),
        ("FDI46-BN:TranVanB", "TranVanB"),
        ("{PatientName: Nguyen Van A}", "Nguyen"),
        ('"PatientName: Nguyen Van A"', "Nguyen"),
        ("DOB: 1985-04-12", "1985"),
        ("Ngay sinh: 12-04-1985", "1985"),
        ("Ngày sinh: 12-04-1985", "1985"),
        ("Date of birth: 1985-04-12", "1985"),
        ("FDI46MRN:88991", "88991"),
    ]
    for payload, secret in audit_phi_site_ids:
        with pytest.raises(ResliceMeasureError) as exc_info:
            ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=payload)
        assert secret not in str(exc_info.value)

    # 11th payload from AUDIT-V294: PHI injected into ridge_profile.reason on an INSUFFICIENT_BONE profile:
    mask, aff = _box_bone_phantom(spacing=0.5)
    ridge_insuff = measure_arch_cross_section_ridge_profile(
        _straight_arch(), 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(2.0,), min_required_width_mm=6.0, min_required_height_mm=20.0,
        half_width_mm=10.0, half_height_mm=12.0, mask_certified=True,
    )
    assert ridge_insuff.status == "INSUFFICIENT_BONE" and ridge_insuff.reason == "insufficient_height"

    for bad_reason, secret in (
        ("insufficient_height-PatientName:NguyenVanA", "NguyenVanA"),
        ("arbitrary_free_text_secret", "arbitrary_free_text_secret"),
        ("insufficient_width", "insufficient_width"),  # wrong enum for height failure
    ):
        r_forged = replace(ridge_insuff)
        object.__setattr__(r_forged, "reason", bad_reason)
        with pytest.raises(PanoError) as exc_p:
            RidgeCrossSectionProfile.validate(r_forged)
        assert secret not in str(exc_p.value)
        with pytest.raises(ResliceMeasureError) as exc_d:
            ridge_and_anterior_loop_diagnostics(r_forged, loop_pass)
        assert secret not in str(exc_d.value)

    # Forbidden literal regex catches underscore-delimited NaN/Infinity without false-positiving INFO:
    for bad_lit in ("site_NaN_46", "site_Infinity", "FDI_inf_36"):
        with pytest.raises(ResliceMeasureError):
            ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id=bad_lit)
    ok_info = ridge_and_anterior_loop_diagnostics(ridge_pass, loop_pass, site_id="SITE_INFO_46")
    assert ok_info["site_id"] == "SITE_INFO_46" and ok_info["phi_free"] is True


def test_36_p2_1_depth_zero_exact_crest_bisection_30_oblique_aniso_and_iso_grids() -> None:
    arch = _straight_arch(x0=-8.0, x1=8.0, y0=0.0, z0=0.0, jaw="lower")
    for label, spacings in (("aniso_02_04_08", (0.2, 0.4, 0.8)), ("iso_05", (0.5, 0.5, 0.5))):
        for seed in range(30):
            rng = np.random.default_rng(7000 + seed if label.startswith("aniso") else 8000 + seed)
            rot = Rotation.random(random_state=rng).as_matrix()
            shift = rng.uniform(-0.4, 0.4, size=3)
            # Build voxel grid whose axes are rotated obliquely by `rot` around the ridge box [-6,6]x[-4,4]x[-6,6]:
            sx, sy, sz = spacings
            half_extent = 13.0
            ni = int(math.ceil(2.0 * half_extent / sx)) + 1
            nj = int(math.ceil(2.0 * half_extent / sy)) + 1
            nk = int(math.ceil(2.0 * half_extent / sz)) + 1
            aff = np.eye(4, dtype=np.float64)
            aff[:3, :3] = rot @ np.diag([sx, sy, sz])
            origin_local = np.array([-half_extent, -half_extent, -half_extent], dtype=np.float64) + shift
            aff[:3, 3] = rot @ origin_local

            kk, jj, ii = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
            world = (
                aff[:3, 3][None, None, None, :]
                + ii[:, :, :, None] * aff[:3, 0][None, None, None, :]
                + jj[:, :, :, None] * aff[:3, 1][None, None, None, :]
                + kk[:, :, :, None] * aff[:3, 2][None, None, None, :]
            )
            mask = (
                (np.abs(world[:, :, :, 0]) <= 6.0)
                & (np.abs(world[:, :, :, 1]) <= 4.0)
                & (np.abs(world[:, :, :, 2]) <= 6.0)
            ).astype(bool)

            prof = measure_arch_cross_section_ridge_profile(
                arch, 8.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0.0, 0.0, 1.0),
                depths_below_crest_mm=(0.0, 2.0, 5.0), min_required_width_mm=5.0,
                min_required_height_mm=10.0, half_width_mm=10.0, half_height_mm=10.0,
                step_mm=0.25, mask_certified=True,
            )
            d0, d2, d5 = prof.depth_widths
            assert d0.depth_below_crest_mm == 0.0
            assert d0.has_bone is True, f"{label} seed={seed} failed has_bone at depth=0.0"
            assert d0.width_mm > 0.0, f"{label} seed={seed} got zero width at depth=0.0"
            assert d2.has_bone is True and d2.width_mm == pytest.approx(8.0, abs=0.6)
            assert d5.has_bone is True and d5.width_mm == pytest.approx(8.0, abs=0.6)
            assert prof.ridge_height_mm == pytest.approx(12.0, abs=0.8)
            if seed == 0 and label == "aniso_02_04_08":
                pose = _se3_pose(9494, shift_mm=1000.0)
                prof_t = measure_arch_cross_section_ridge_profile(
                    _transform_arch_se3(arch, pose), 8.0, bone_mask=mask, bone_affine=pose @ aff,
                    occlusal_axis_lps=pose[:3, :3] @ np.array([0.0, 0.0, 1.0]),
                    depths_below_crest_mm=(0.0, 2.0, 5.0), min_required_width_mm=5.0,
                    min_required_height_mm=10.0, half_width_mm=10.0, half_height_mm=10.0,
                    step_mm=0.25, mask_certified=True,
                )
                assert prof_t.depth_widths[0].has_bone is True
                assert prof_t.depth_widths[0].width_mm == pytest.approx(d0.width_mm, abs=1e-9)
                assert prof_t.ridge_height_mm == pytest.approx(prof.ridge_height_mm, abs=1e-9)


def test_37_p2_2_pano_grid_overflow_and_canal_1e40_bounded_polyline_overflow() -> None:
    mask, aff = _box_bone_phantom(spacing=0.5)
    arch = _straight_arch()
    base = dict(
        bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0.0, 0.0, 1.0),
        depths_below_crest_mm=(2.0,), min_required_width_mm=5.0, min_required_height_mm=8.0,
        mask_certified=True,
    )
    for hw, hh, sp in (
        (1e200, 10.0, 1e-200),
        (10.0, 10.0, 1e-308),
        (10.0, 1e308, 0.5),
        (1e50, 10.0, 1.0),
    ):
        with pytest.raises(PanoError):
            measure_arch_cross_section_ridge_profile(
                arch, 10.0, half_width_mm=hw, half_height_mm=hh, step_mm=sp, **base
            )

    # Curved 1e40 canal path overflows int64 in bounded_polyline -> GeometryError / CanalError!
    curved_1e40 = CanalPath(
        points=np.array(
            [[0.0, 0.0, 0.0], [1e40, 0.0, 0.0], [1e40, 1e40, 0.0], [0.0, 1e40, 0.0]],
            dtype=np.float64,
        ),
        radii_mm=1.5,
    )
    with pytest.raises(GeometryError):
        curved_1e40.bounded_polyline()
    with pytest.raises(CanalError):
        evaluate_anterior_loop_safety_zone(
            (0.0, 0.0, 15.0), (0.0, 0.0, 5.0), 2.0, curved_1e40,
            foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
        )

    straight_1e40 = CanalPath(
        points=np.array([[0.0, 0.0, 0.0], [1e40, 0.0, 0.0]], dtype=np.float64),
        radii_mm=1.5,
    )
    with pytest.raises(CanalError):
        evaluate_anterior_loop_safety_zone(
            (0.0, 0.0, 15.0), (0.0, 0.0, 5.0), 2.0, straight_1e40,
            foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
        )


def test_38_p2_3_p3_1_p3_2_forged_depth_gt_height_duplicate_depths_and_numeric_subclasses() -> None:
    # P2-3: Forged depth_below_crest_mm=12.0 > ridge_height_mm=5.0 claiming has_bone=True, status=PASS:
    ridge_pass, loop_pass = _sample_pass_ridge_and_loop()
    forged_child = RidgeDepthWidthMeasurement(
        depth_below_crest_mm=12.0,
        width_mm=8.0,
        buccal_extent_mm=4.0,
        lingual_extent_mm=4.0,
        has_bone=True,
        meets_min_width=True,
    )
    with pytest.raises(PanoError):
        RidgeCrossSectionProfile(
            s_mm=10.0,
            center_lps=(0.0, 0.0, 0.0),
            tangent_lps=(1.0, 0.0, 0.0),
            e_buccal_lps=(0.0, -1.0, 0.0),
            e_occlusal_lps=(0.0, 0.0, 1.0),
            crest_lps=(0.0, 0.0, 2.5),
            apical_lps=(0.0, 0.0, -2.5),
            ridge_height_mm=5.0,
            depth_widths=(forged_child,),
            min_width_mm=8.0,
            min_required_width_mm=6.0,
            min_required_height_mm=4.0,
            half_width_mm=10.0,
            half_height_mm=12.0,
            step_mm=0.25,
            mask_certified=True,
            fov_truncated=False,
            bone_empty_at_station=False,
            status="PASS",
            reason=None,
        )
    # Also test object.__setattr__ bypass into diagnostics:
    r_bypass = replace(ridge_pass)
    object.__setattr__(r_bypass, "crest_lps", (0.0, 0.0, 2.5))
    object.__setattr__(r_bypass, "apical_lps", (0.0, 0.0, -2.5))
    object.__setattr__(r_bypass, "ridge_height_mm", 5.0)
    object.__setattr__(r_bypass, "min_required_height_mm", 4.0)
    object.__setattr__(r_bypass, "depth_widths", (forged_child,))
    with pytest.raises(ResliceMeasureError):
        ridge_and_anterior_loop_diagnostics(r_bypass, loop_pass)

    # P3-1: Duplicate depths & -0.0 canonicalization:
    mask, aff = _box_bone_phantom(spacing=0.5)
    arch = _straight_arch()
    for dup_depths in ((2.0, 2.0), (0.0, -0.0), (-0.0, 0.0), (1.0, 3.0, 1.0)):
        with pytest.raises(PanoError):
            measure_arch_cross_section_ridge_profile(
                arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
                depths_below_crest_mm=dup_depths, min_required_width_mm=5.0, min_required_height_mm=8.0,
                half_width_mm=10.0, half_height_mm=12.0,
            )
    prof_neg0 = measure_arch_cross_section_ridge_profile(
        arch, 10.0, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
        depths_below_crest_mm=(-0.0, 2.0), min_required_width_mm=5.0, min_required_height_mm=8.0,
        half_width_mm=10.0, half_height_mm=12.0,
    )
    assert prof_neg0.depth_widths[0].depth_below_crest_mm == 0.0
    assert math.copysign(1.0, prof_neg0.depth_widths[0].depth_below_crest_mm) == 1.0
    # Forged -0.0 or duplicate depth_widths rejected by diagnostics:
    r_dup = replace(ridge_pass)
    object.__setattr__(r_dup, "depth_widths", (ridge_pass.depth_widths[0], ridge_pass.depth_widths[0]))
    with pytest.raises(ResliceMeasureError):
        ridge_and_anterior_loop_diagnostics(r_dup, loop_pass)

    # P3-2: float/int subclasses (EvilFloat, SelfReturnFloat, EvilInt) rejected everywhere:
    path = CanalPath(points=np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), radii_mm=1.5)
    for bad_sub in (_EvilFloat(2.0), _SelfReturnFloat(2.0), _EvilInt(2)):
        with pytest.raises(PanoError):
            measure_arch_cross_section_ridge_profile(
                arch, bad_sub, bone_mask=mask, bone_affine=aff, occlusal_axis_lps=(0, 0, 1),
                depths_below_crest_mm=(2.0,), min_required_width_mm=5.0, min_required_height_mm=8.0,
                half_width_mm=10.0, half_height_mm=12.0,
            )
        with pytest.raises(PanoError):
            RidgeDepthWidthMeasurement(
                depth_below_crest_mm=bad_sub, width_mm=6.0, buccal_extent_mm=3.0,
                lingual_extent_mm=3.0, has_bone=True, meets_min_width=True,
            )
        with pytest.raises(CanalError):
            evaluate_anterior_loop_safety_zone(
                (0.0, 0.0, 15.0), (0.0, 0.0, 5.0), bad_sub, path,
                foramen_end="end", anterior_loop_extension_mm=4.0, foramen_radius_mm=2.0, min_safety_margin_mm=2.0,
            )
        r_evil = replace(ridge_pass)
        object.__setattr__(r_evil, "s_mm", bad_sub)
        with pytest.raises(ResliceMeasureError):
            ridge_and_anterior_loop_diagnostics(r_evil, loop_pass)
        l_evil = replace(loop_pass)
        object.__setattr__(l_evil, "implant_radius_mm", bad_sub)
        with pytest.raises(ResliceMeasureError):
            ridge_and_anterior_loop_diagnostics(ridge_pass, l_evil)
