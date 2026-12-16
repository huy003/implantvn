"""WP V2-76 — Opus 5.5 & Sonnet 5.5 Top-Priority Clinical Geometry P2 Hardening.

Covers all three audit findings with analytic ground truth, adversarial counterexamples,
1000 mm ``SE(3)`` invariance, ``NaN``/``Inf``/``bool`` input rejection, and ``real_lower`` /
``real_upper`` positive controls:

1. **Opus 5.5 Wave-8 Signoff P2-1** (``ivn.guide_pipeline.occlusal_axis``):
   - Unverified default pole ``reference_up_lps=(0, 0, +-1)`` (with safe default
     ``reference_is_measured=False``) no longer disables the ``14 deg`` / ``22 deg`` /
     mode A/B geometric ambiguity guards.
   - Sheared & tapered segments (``25x10x8 shear 0.35``; ``25x8.5x9.4 taper 0.7 shear 0.3``;
     ``25x9x8 taper 0.6``) fail closed across tilts and ``SE(3)`` ``1000 mm`` co-rotations.
   - Explicit ``reference_is_measured=True`` unlocks up to ``35 deg`` when backed by an
     independently measured clinical reference.

2. **Opus 5.5 Wave-8 Signoff P2-2** (``ivn.pano._validate_arch_curve``):
   - Enforces step-wise and total ``sample_s_mm`` consistency against 3D & axial XY polyline
     segment lengths (blocking the forged uniform-``s`` ``4.0 mm`` jump canal-continuity
     bypass and forged curved ``s``).
   - Enforces ``SO(2)``/``SE(3)``-invariant per-step turn, total turning variation, and
     counter-chirality backward reversal limits on the curved branch (blocking non-crossing
     S-fold hairpins and ``+-0.6 mm`` ``64 deg/step`` zig-zags).

3. **Sonnet 5.5 AUDIT-V272 P2-1** (``ivn.crown_bottom.snap_margin_curve_geodesic`` &
   ``validate_closed_margin_loop`` + ``prosthetic_step.snap_margin_curve_geodesic``):
   - Fail-closed rejection of collinear / near-zero-area / doubled-back loops and self-crossing
     bow-tie (``A-C-B-D``) control & geodesic vertex loops, symmetric under cyclic shift,
     order reversal, ``SLICER_RAS``<->``CBCT_LPS``, and ``SE(3)`` ``1000 mm`` transforms.
"""
from __future__ import annotations

from dataclasses import replace
import math
import os
from pathlib import Path
import sys
from typing import Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
EXTENSION = ROOT / "slicer" / "ImplantVN"
if str(EXTENSION) not in sys.path:
    sys.path.insert(0, str(EXTENSION))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ivn  # noqa: E402
import ImplantVNLib  # noqa: E402
from ivn import crown_bottom as cb, frames, guide_pipeline as gp, pano  # noqa: E402
from ivn.canal import canal_continuity_from_mask  # noqa: E402
from ivn.geom import phantom_arch as PA  # noqa: E402
from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn.geom.grid import GeometryError, LabelMap  # noqa: E402
from ImplantVNLib.logic import pano_step, prosthetic_step as ps, real_sample, reg_step  # noqa: E402


# ---------------------------------------------------------------------------
# Shared deterministic SE(3) & synthetic geometry helpers
# ---------------------------------------------------------------------------


def _se3_pose_1000mm(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.random(random_state=rng).as_matrix()
    t = rng.normal(size=3)
    mat[:3, 3] = 1000.0 * t / float(np.linalg.norm(t))
    frames.assert_rigid(mat)
    return mat


def _axial_se3_pose_1000mm(seed: int, *, max_yaw_deg: float = 18.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yaw = float(rng.uniform(-max_yaw_deg, max_yaw_deg))
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    t = rng.normal(size=3)
    mat[:3, 3] = 1000.0 * t / float(np.linalg.norm(t))
    frames.assert_rigid(mat)
    return mat


def _rot_axis(axis: Tuple[float, float, float], deg: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / float(np.linalg.norm(ax))
    rad = math.radians(deg)
    k = np.array(
        [[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(rad) * k + (1.0 - math.cos(rad)) * (k @ k)


def _opus_sheared_tapered_segment(
    md: float,
    bl: float,
    h: float,
    *,
    n: int = 4000,
    taper: float = 0.0,
    shear: float = 0.0,
    seed: int = 7,
) -> np.ndarray:
    """Exact generator from Opus 5.5 Wave-8 Signoff ``p3_obs_occl.py``."""
    rng = np.random.default_rng(seed)
    pts = np.column_stack(
        (
            rng.uniform(-md / 2.0, md / 2.0, n),
            rng.uniform(-bl / 2.0, bl / 2.0, n),
            rng.uniform(0.0, h, n),
        )
    )
    pts[:, 1] *= 1.0 - taper * (1.0 - pts[:, 2] / h)
    pts[:, 1] += shear * pts[:, 2]
    return pts


def _arch_from_xy(
    xy: np.ndarray,
    *,
    s_override: np.ndarray | None = None,
    z_vals: np.ndarray | float = 0.0,
    arch_jaw: str = "lower",
) -> pano.ArchCurve:
    """Construct an ``ArchCurve`` from axial XY samples (exact Opus 5.5 ``p4_crown_pano.py`` helper)."""
    xy_arr = np.asarray(xy, dtype=np.float64)
    k = len(xy_arr)
    if np.ndim(z_vals) == 0:
        z_col = np.full(k, float(z_vals), dtype=np.float64)
    else:
        z_col = np.asarray(z_vals, dtype=np.float64)
    pts = np.column_stack((xy_arr[:, 0], xy_arr[:, 1], z_col))
    seg = np.diff(xy_arr, axis=0)
    sl = np.linalg.norm(seg, axis=1)
    sd = seg / sl[:, None]
    t_xy = np.empty((k, 2), dtype=np.float64)
    t_xy[0], t_xy[-1] = sd[0], sd[-1]
    if k > 2:
        avg = sd[:-1] + sd[1:]
        t_xy[1:-1] = avg / np.linalg.norm(avg, axis=1, keepdims=True)
    s_arr = np.concatenate(([0.0], np.cumsum(sl))) if s_override is None else np.asarray(s_override, dtype=np.float64)
    arc_len = float(s_arr[-1])
    return pano.ArchCurve(
        control_points_lps=pts.copy(),
        sample_s_mm=s_arr,
        sample_points_lps=pts,
        sample_tangents_lps=np.column_stack((t_xy, np.zeros(k, dtype=np.float64))),
        sample_buccal_normals_lps=np.column_stack((t_xy[:, 1], -t_xy[:, 0], np.zeros(k, dtype=np.float64))),
        arc_length_mm=arc_len,
        midline_s_mm=0.5 * arc_len,
        arch_jaw=arch_jaw,
    )


def _apply_se3_to_arch(arch: pano.ArchCurve, pose: np.ndarray) -> pano.ArchCurve:
    frames.assert_rigid(pose)
    rot = pose[:3, :3]
    return replace(
        arch,
        control_points_lps=frames.apply(pose, arch.control_points_lps),
        sample_points_lps=frames.apply(pose, arch.sample_points_lps),
        sample_tangents_lps=arch.sample_tangents_lps @ rot.T,
        sample_buccal_normals_lps=arch.sample_buccal_normals_lps @ rot.T,
    )


def _planar_grid_41(span_half_mm: float = 3.0, n: int = 41) -> Tuple[np.ndarray, np.ndarray]:
    """41x41 planar mesh centered at origin covering [-3, 3]^2 mm (Sonnet 5.5 AUDIT-V272 P2-1 repro)."""
    xs = np.linspace(-span_half_mm, span_half_mm, n, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    verts = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(n * n, dtype=np.float64)))
    idx = np.arange(n * n, dtype=np.int64).reshape(n, n)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = int(idx[i, j]), int(idx[i + 1, j]), int(idx[i + 1, j + 1]), int(idx[i, j + 1])
            faces.append((a, b, c))
            faces.append((a, c, d))
    return verts, np.asarray(faces, dtype=np.int64)


def _open_tooth_dome(n_r: int = 24, n_th: int = 48) -> Tuple[np.ndarray, np.ndarray]:
    """Open curved 3D crown preparation dome in CBCT_LPS."""
    radii = np.linspace(0.25, 4.5, n_r, dtype=np.float64)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False, dtype=np.float64)
    verts = [[0.0, 0.0, 3.0]]
    for r in radii:
        z = 3.0 - 0.12 * r * r
        for th in thetas:
            verts.append([r * math.cos(th), r * math.sin(th), z])
    v = np.asarray(verts, dtype=np.float64)
    faces = []
    for j in range(n_th):
        faces.append([0, 1 + j, 1 + ((j + 1) % n_th)])
    for i in range(n_r - 1):
        b0 = 1 + i * n_th
        b1 = 1 + (i + 1) * n_th
        for j in range(n_th):
            jn = (j + 1) % n_th
            faces.append([b0 + j, b1 + j, b1 + jn])
            faces.append([b0 + j, b1 + jn, b0 + jn])
    return v, np.asarray(faces, dtype=np.int64)


def test_v276_module_paths_resolve_to_active_worktree() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(ROOT.resolve())
    assert Path(ImplantVNLib.__file__).resolve().is_relative_to(ROOT.resolve())


# ===========================================================================
# 1. Opus 5.5 P2-1 — occlusal_axis default/unverified pole vs measured ref
# ===========================================================================


@pytest.mark.parametrize(
    ("dims_taper_shear"),
    [
        (25.0, 10.0, 8.0, 0.0, 0.35),   # Exact Opus 5.5 P2-1 sheared segment
        (25.0, 8.5, 9.4, 0.7, 0.30),    # Exact Opus 5.5 P2-1 tapered + sheared segment
        (25.0, 9.0, 8.0, 0.6, 0.00),    # Pure tapered segment from p3_obs_occl.py
        (25.0, 8.0, 8.7, 0.0, 0.00),    # Near-square cross-section bar from p3_obs_occl.py
        (25.0, 8.0, 9.0, 0.0, 0.00),    # Near-square cross-section bar from p3_obs_occl.py
    ],
)
@pytest.mark.parametrize("tilt_deg", [0.0, 15.0, 23.0, 30.0])
def test_v276_opus_p2_1_sheared_and_tapered_segments_rejected_with_default_pole(
    dims_taper_shear: Tuple[float, float, float, float, float],
    tilt_deg: float,
) -> None:
    """Sheared/tapered segments fail closed across tilts & seeds when reference_is_measured=False."""
    md, bl, h, taper, shear = dims_taper_shear
    rx = _rot_axis((1.0, 0.0, 0.0), tilt_deg)
    for seed in (0, 7, 19):
        pts = _opus_sheared_tapered_segment(md, bl, h, taper=taper, shear=shear, seed=seed) @ rx.T
        for jaw in ("lower", "upper"):
            for ref in (None, (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)):
                with pytest.raises(gp.GuidePipelineError):
                    gp.occlusal_axis(pts, jaw, reference_up_lps=ref)
                chk = gp.check_jaw_orientation(
                    jaw, [(0.0, 0.0, -1.0 if jaw == "lower" else 1.0)],
                    teeth_points_lps=pts, reference_up_lps=ref,
                )
                assert chk.status == "UNKNOWN"


def test_v276_opus_p2_1_14_and_22_deg_gates_not_bypassed_by_default_pole_and_se3_1000mm() -> None:
    """Default pole (0,0,+-1) keeps 14 deg full-arch & 22 deg curved-arch gates; reference_is_measured=True unlocks."""
    rng = np.random.default_rng(2761)
    # 1) Full hollow U-arch tilted 20 deg (> 14 deg, < 35 deg)
    th_full = np.radians(rng.uniform(-118.0, 118.0, 4500))
    r_full = 24.0 + rng.uniform(-3.0, 3.0, 4500)
    arch_0 = np.column_stack((r_full * np.sin(th_full), -r_full * np.cos(th_full), rng.uniform(-7.5, 7.5, 4500)))
    rx20 = _rot_axis((1.0, 0.0, 0.0), 20.0)
    arch_20 = arch_0 @ rx20.T
    true_up_20 = rx20 @ np.array([0.0, 0.0, 1.0])

    # Unverified default pole (0, 0, 1) MUST NOT bypass 14-deg full-arch tilt gate
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(arch_20, "lower", reference_up_lps=(0.0, 0.0, 1.0))
    # Independently measured reference (reference_is_measured=True) succeeds cleanly
    est_20 = gp.occlusal_axis(
        arch_20, "lower", reference_up_lps=(0.0, 0.0, 1.0), reference_is_measured=True
    )
    assert math.degrees(math.acos(np.clip(float(est_20 @ true_up_20), -1.0, 1.0))) < 2.0

    # 2) Partial curved anterior arch tilted 28 deg (> 22 deg, < 35 deg)
    th_part = np.radians(rng.uniform(-75.0, 75.0, 3500))
    r_part = 23.0 + rng.uniform(-3.0, 3.0, 3500)
    part_0 = np.column_stack((r_part * np.sin(th_part), -r_part * np.cos(th_part), rng.uniform(-8.0, 8.0, 3500)))
    rx28 = _rot_axis((1.0, 0.0, 0.0), 28.0)
    part_28 = part_0 @ rx28.T
    true_up_28 = rx28 @ np.array([0.0, 0.0, 1.0])

    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(part_28, "lower", reference_up_lps=(0.0, 0.0, 1.0))
    est_28 = gp.occlusal_axis(
        part_28, "lower", reference_up_lps=(0.0, 0.0, 1.0), reference_is_measured=True
    )
    assert math.degrees(math.acos(np.clip(float(est_28 @ true_up_28), -1.0, 1.0))) < 3.0

    # 3) Exact SE(3) co-rotation invariance at ||t|| = 1000 mm across 12 random poses
    sheared_0 = _opus_sheared_tapered_segment(25.0, 10.0, 8.0, shear=0.35, seed=7)
    tapered_0 = _opus_sheared_tapered_segment(25.0, 8.5, 9.4, taper=0.7, shear=0.30, seed=7)
    base_up = gp.occlusal_axis(arch_0, "lower", reference_up_lps=(0.0, 0.0, 1.0))

    for idx in range(12):
        pose = _se3_pose_1000mm(27600 + idx)
        rot = pose[:3, :3]
        ref_rot = rot @ np.array([0.0, 0.0, 1.0])

        # Rejected sheared/tapered/over-tilted inputs stay 100% rejected under SE(3) co-rotation!
        for bad_cloud in (sheared_0, tapered_0, arch_20, part_28):
            with pytest.raises(gp.GuidePipelineError):
                gp.occlusal_axis(frames.apply(pose, bad_cloud), "lower", reference_up_lps=ref_rot)

        # Valid dental arch & measured-reference call are exact SE(3) equivariants
        up_se3 = gp.occlusal_axis(frames.apply(pose, arch_0), "lower", reference_up_lps=ref_rot)
        np.testing.assert_allclose(up_se3, rot @ base_up, atol=1e-11)

        up_28_se3 = gp.occlusal_axis(
            frames.apply(pose, part_28), "lower", reference_up_lps=ref_rot, reference_is_measured=True
        )
        np.testing.assert_allclose(up_28_se3, rot @ est_28, atol=1e-11)


def test_v276_opus_p2_1_invalid_flag_and_nonfinite_bool_inputs_fail_closed() -> None:
    pts = _opus_sheared_tapered_segment(52.0, 12.0, 9.0, seed=3)
    for bad_flag in ("true", 1, 0, None, [True]):
        with pytest.raises(gp.GuidePipelineError):
            gp.occlusal_axis(pts, "lower", reference_up_lps=(0.0, 0.0, 1.0), reference_is_measured=bad_flag)  # type: ignore[arg-type]
        assert gp.check_jaw_orientation(
            "lower", [(0.0, 0.0, -1.0)], teeth_points_lps=pts,
            reference_up_lps=(0.0, 0.0, 1.0), reference_is_measured=bad_flag,  # type: ignore[arg-type]
        ).status == "UNKNOWN"

    # reference_is_measured=True without reference_up_lps MUST fail closed
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(pts, "lower", reference_up_lps=None, reference_is_measured=True)
    assert gp.check_jaw_orientation(
        "lower", [(0.0, 0.0, -1.0)], reference_up_lps=None, reference_is_measured=True
    ).status == "UNKNOWN"

    # bool / NaN / Inf point clouds or reference vectors fail closed
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(np.ones((1200, 3), dtype=bool), "lower")
    pts_nan = pts.copy()
    pts_nan[5, 1] = np.nan
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(pts_nan, "lower", reference_up_lps=(0.0, 0.0, 1.0))
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(pts, "lower", reference_up_lps=(True, False, True))  # type: ignore[arg-type]
    with pytest.raises(gp.GuidePipelineError):
        gp.occlusal_axis(pts, "lower", reference_up_lps=(0.0, np.inf, 1.0), reference_is_measured=True)


# ===========================================================================
# 2. Opus 5.5 P2-2 — _validate_arch_curve arc-length & curved turn/fold gates
# ===========================================================================


def test_v276_opus_p2_2_forged_s_4mm_jump_canal_continuity_bypass_blocked_across_se3() -> None:
    """Exact Opus 5.5 ``p4_crown_pano.py`` forged collinear s (4.0 mm jump hiding 4.0 mm canal gap) fails closed."""
    data = np.zeros((3, 3, 60), dtype=bool)
    data[1, 1, 2:10] = True
    data[1, 1, 30:48] = True  # True 4.0 mm canal gap between x = 1.8 mm and x = 6.0 mm
    aff = np.diag([0.2, 0.2, 0.2, 1.0]).astype(np.float64)
    lm = LabelMap(data, aff)

    # 1) Honest uniform stations (dx = ds = 0.2 mm) catch the 4.0 mm gap (> 1.0 mm)
    honest_x = np.arange(0, 49, dtype=np.float64) * 0.2
    honest_arch = replace(
        _arch_from_xy(np.column_stack((honest_x, np.full(len(honest_x), 0.2))), z_vals=0.2),
        midline_s_mm=0.05,
    )
    with pytest.raises(GeometryError, match="canal_gap"):
        canal_continuity_from_mask(lm, honest_arch, site_s_mm=2.4, window_mm=1.0, max_gap_mm=1.0).require_continuous()

    # 2) Forged collinear arch: uniform s (ds = 0.2 mm) but 4.0 mm physical jump between station 10 and 11
    forged_x = np.concatenate((np.arange(0, 11, dtype=np.float64) * 0.2, 6.0 + np.arange(0, 19, dtype=np.float64) * 0.2))
    s_forged = np.arange(len(forged_x), dtype=np.float64) * 0.2
    forged_arch = replace(
        _arch_from_xy(np.column_stack((forged_x, np.full(len(forged_x), 0.2))), s_override=s_forged, z_vals=0.2),
        midline_s_mm=0.05,
    )
    with pytest.raises(pano.PanoError, match="sample_s_mm"):
        pano._validate_arch_curve(forged_arch, allow_collinear=True)
    with pytest.raises(GeometryError, match="sample_s_mm"):
        canal_continuity_from_mask(lm, forged_arch, site_s_mm=s_forged[10] + 0.1, window_mm=1.0, max_gap_mm=1.0)

    # 3) Forged curved arch: uniform s compressed 0.5x or stretched 2.0x, plus vertical dz-smuggling attack
    x = np.linspace(-22.0, 22.0, 45, dtype=np.float64)
    base_xy = np.column_stack((x, 0.02 * x * x - 12.0))
    s_half = np.linspace(0.0, 0.5 * (len(base_xy) - 1), len(base_xy), dtype=np.float64)
    s_double = np.linspace(0.0, 2.5 * (len(base_xy) - 1), len(base_xy), dtype=np.float64)
    # Steep Z sawtooth smuggling 3D length == s_double while XY barely moves
    seg_xy_len = np.linalg.norm(np.diff(base_xy, axis=0), axis=1)
    dz_smuggle = np.sqrt(np.maximum(np.diff(s_double) ** 2 - seg_xy_len ** 2, 0.0))
    z_smuggle = np.concatenate(([0.0], np.cumsum(dz_smuggle)))

    for bad_curved in (
        _arch_from_xy(base_xy, s_override=s_half),
        _arch_from_xy(base_xy, s_override=s_double),
        _arch_from_xy(base_xy, s_override=s_double, z_vals=z_smuggle),
    ):
        for seed_idx in range(6):
            pose = np.eye(4) if seed_idx == 0 else _axial_se3_pose_1000mm(27620 + seed_idx)
            with pytest.raises(pano.PanoError, match="sample_s_mm"):
                pano._validate_arch_curve(_apply_se3_to_arch(bad_curved, pose))


def test_v276_opus_p2_2_s_fold_hairpin_and_zigzag_curved_arches_blocked_across_se3_1000mm() -> None:
    """Exact Opus 5.5 ``p4_crown_pano.py`` non-crossing S-fold hairpin, smooth S-fold, and +-0.6 mm zig-zag fail closed."""
    x = np.linspace(-22.0, 22.0, 45, dtype=np.float64)
    base = np.column_stack((x, 0.02 * x * x - 12.0))

    # (a) Exact Opus 5.5 non-self-intersecting S-fold hairpin
    opus_fold = np.vstack(
        (
            base[:20],
            [
                [-2.2, -11.2],
                [-2.4, -10.4],
                [-3.4, -10.0],
                [-6.0, -9.9],
                [-8.0, -9.8],
                [-8.8, -9.2],
                [-8.4, -8.4],
                [-6.0, -8.2],
            ],
            base[20:] + [0.0, 2.0],
        )
    )
    assert pano._has_nonadjacent_2d_segment_intersection(opus_fold) is False

    # (b) Ultra-smooth S-fold hairpin (every single step <= 26 deg, 0 self-intersection!)
    r_turn = 1.6
    ang1 = np.linspace(-math.pi / 2.0, math.pi / 2.0, 10, dtype=np.float64)[1:-1]
    turn1 = np.column_stack((-2.0 + r_turn * np.cos(ang1), -11.92 + r_turn + r_turn * np.sin(ang1)))
    back_run = np.column_stack((np.linspace(-2.2, -7.8, 7), np.full(7, -11.92 + 2.0 * r_turn)))
    ang2 = np.linspace(3.0 * math.pi / 2.0, math.pi / 2.0, 10, dtype=np.float64)[1:-1]
    turn2 = np.column_stack((-8.0 + r_turn * np.cos(ang2), -11.92 + 3.0 * r_turn + r_turn * np.sin(ang2)))
    exit_x = np.linspace(-7.8, 22.0, 26, dtype=np.float64)
    smooth_s_fold = np.vstack(
        (
            np.column_stack((np.linspace(-22.0, -2.0, 20), 0.02 * np.linspace(-22.0, -2.0, 20) ** 2 - 12.0)),
            turn1,
            back_run,
            turn2,
            np.column_stack((exit_x, 0.012 * (exit_x + 8.0) ** 2 + (-11.92 + 4.0 * r_turn))),
        )
    )
    assert pano._has_nonadjacent_2d_segment_intersection(smooth_s_fold) is False
    seg_s = np.diff(smooth_s_fold, axis=0)
    sd_s = seg_s / np.linalg.norm(seg_s, axis=1, keepdims=True)
    max_smooth_step_deg = float(
        np.degrees(np.arccos(np.clip(np.sum(sd_s[:-1] * sd_s[1:], axis=1).min(), -1.0, 1.0)))
    )
    assert max_smooth_step_deg < 35.0, f"expected smooth <35 deg/step S-fold, got {max_smooth_step_deg:.2f} deg"

    # (c) Exact Opus 5.5 +-0.6 mm zig-zag (~64 deg/step)
    opus_zz = base.copy()
    opus_zz[1:-1:2, 1] += 0.6

    # (d) Low-amplitude sawtooth zig-zag (+-0.25 mm, ~27 deg/step < 45 deg, caught by total turning variation)
    subtle_zz = base.copy()
    subtle_zz[1:-1:2, 1] += 0.25

    poses = [np.eye(4, dtype=np.float64)] + [_axial_se3_pose_1000mm(27640 + i) for i in range(11)]
    for bad_xy in (opus_fold, smooth_s_fold, opus_zz, subtle_zz):
        bad_arch0 = _arch_from_xy(bad_xy)
        for pose in poses:
            bad_arch = _apply_se3_to_arch(bad_arch0, pose)
            with pytest.raises(pano.PanoError):
                pano._validate_arch_curve(bad_arch, allow_collinear=False)
            with pytest.raises(pano.PanoError):
                pano._validate_arch_curve(bad_arch, allow_collinear=True)

    # Positive controls: clean horseshoe, posterior turn-in horseshoe, and 3D Curve of Spee PASS across all 12 SE(3) poses
    cfg = pano.PanoConfig(5, 128, 0.4, 0.4, 16.0, 0.5, -24.0, 24.0, "mip", 25, 0.6, 1.55, 2.0, 8.0)
    spee_arch = pano.fit_arch_curve(PA.analytic_3d_spee_arch(n_points=13)["control_points_lps"], config=cfg)
    wide_arch = pano.fit_arch_curve(
        PA.HorseshoeArchModel(theta_max=1.95).sample_control_points(15)["control_points_lps"], config=cfg
    )
    th_u = np.linspace(math.pi, 0.0, 41, dtype=np.float64)
    clean_u = _arch_from_xy(np.column_stack((22.0 * np.cos(th_u), -20.0 * np.sin(th_u) + 8.0)))
    for ok_arch in (clean_u, spee_arch, wide_arch):
        for pose in poses:
            assert pano._validate_arch_curve(_apply_se3_to_arch(ok_arch, pose)) is not None


# ===========================================================================
# 3. Sonnet 5.5 AUDIT-V272 P2-1 — snap_margin_curve_geodesic closed-loop topology
# ===========================================================================


def test_v276_sonnet_p2_1_collinear_and_bowtie_margins_rejected_on_grid_and_3d_dome() -> None:
    """Exact Sonnet 5.5 AUDIT-V272 P2-1 collinear (3 & 4 pt) and crossed bow-tie (A-C-B-D) repros fail closed."""
    v_grid, f_grid = _planar_grid_41()
    v_dome, f_dome = _open_tooth_dome()

    def _on_dome(xy: np.ndarray) -> np.ndarray:
        r2 = xy[:, 0] ** 2 + xy[:, 1] ** 2
        return np.column_stack((xy[:, 0], xy[:, 1], 3.0 - 0.12 * r2 + 0.05))

    bad_xy_configs = [
        # 1) Exact AUDIT-V272 3 collinear points (-2,0,0), (0,0,0), (2,0,0)
        np.array([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]], dtype=np.float64),
        # 2) 4 collinear oblique points
        np.array([[-2.1, -1.4], [-0.7, -0.4666667], [0.7, 0.4666667], [2.1, 1.4]], dtype=np.float64),
        # 3) Exact AUDIT-V272 symmetric crossed bow-tie square A-C-B-D: (-2,-2), (2,2), (2,-2), (-2,2)
        np.array([[-2.0, -2.0], [2.0, 2.0], [2.0, -2.0], [-2.0, 2.0]], dtype=np.float64),
        # 4) Asymmetric bow-tie (non-zero net Stokes area vector, still self-crossing!)
        np.array([[-2.2, -1.8], [2.4, 2.1], [2.3, -1.5], [-1.2, 1.1]], dtype=np.float64),
        # 5) 5-point pentagram / star self-crossing loop
        np.column_stack(
            (
                2.2 * np.cos(np.arange(5) * 4.0 * math.pi / 5.0),
                2.2 * np.sin(np.arange(5) * 4.0 * math.pi / 5.0),
            )
        ),
    ]

    poses = [np.eye(4, dtype=np.float64)] + [_se3_pose_1000mm(27660 + i) for i in range(7)]

    for xy in bad_xy_configs:
        ctrl_grid0 = np.column_stack((xy, np.zeros(len(xy), dtype=np.float64)))
        ctrl_dome0 = _on_dome(xy)
        # Symmetry under all cyclic shifts and loop order reversal [::-1]
        for shift in range(len(xy)):
            for rev in (False, True):
                c_g = np.roll(ctrl_grid0, shift, axis=0)
                c_d = np.roll(ctrl_dome0, shift, axis=0)
                if rev:
                    c_g = c_g[::-1].copy()
                    c_d = c_d[::-1].copy()
                with pytest.raises(cb.CrownBottomError):
                    cb.validate_closed_margin_loop(c_g)
                with pytest.raises(cb.CrownBottomError):
                    cb.snap_margin_curve_geodesic(v_grid, f_grid, c_g)
                with pytest.raises(ps.ProstheticStepError):
                    ps.snap_margin_curve_geodesic(v_grid, f_grid, c_g)
                with pytest.raises(cb.CrownBottomError):
                    cb.snap_margin_curve_geodesic(v_dome, f_dome, c_d)
                with pytest.raises(ps.ProstheticStepError):
                    ps.snap_margin_curve_geodesic(
                        frames.lps_to_ras_points(v_dome),
                        f_dome,
                        frames.lps_to_ras_points(c_d),
                        frame="SLICER_RAS",
                    )

        # SE(3) invariance at ||t|| = 1000 mm across 8 poses
        for pose in poses:
            vg_m = frames.apply(pose, v_grid)
            cg_m = frames.apply(pose, ctrl_grid0)
            with pytest.raises(cb.CrownBottomError):
                cb.snap_margin_curve_geodesic(vg_m, f_grid, cg_m)
            with pytest.raises(ps.ProstheticStepError):
                ps.snap_margin_curve_geodesic(vg_m, f_grid, cg_m)


def test_v276_sonnet_p2_1_positive_margin_se3_cyclic_reversal_symmetry_and_bad_inputs() -> None:
    """Clean 3D tooth margin passes with exact SE(3) 1000 mm, cyclic, reversal & RAS equivariance; bad types fail."""
    v_dome, f_dome = _open_tooth_dome()
    angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False, dtype=np.float64)
    r_vals = np.array([2.0, 2.3, 2.1, 1.9, 2.4, 2.0], dtype=np.float64)
    ctrl0 = np.column_stack(
        (
            r_vals * np.cos(angles),
            r_vals * np.sin(angles),
            3.0 - 0.12 * (r_vals ** 2) + 0.08,
        )
    )

    base = cb.snap_margin_curve_geodesic(v_dome, f_dome, ctrl0)
    assert base.closed is True
    assert len(np.unique(base.vertex_ids)) == len(base.vertex_ids) >= 12
    base_vset = set(int(x) for x in base.vertex_ids)

    # Cyclic shift & order reversal symmetry (dijkstra_ks intrinsic geodesic sum is symmetric;
    # validate_closed_margin_loop is exact on reversed & tall 3D saddle curves)
    for shift in range(len(ctrl0)):
        res_shift = cb.snap_margin_curve_geodesic(v_dome, f_dome, np.roll(ctrl0, shift, axis=0))
        assert set(int(x) for x in res_shift.vertex_ids) == base_vset
        assert res_shift.total_length_mm == pytest.approx(base.total_length_mm, abs=1e-10)
    res_rev = cb.snap_margin_curve_geodesic(v_dome, f_dome, ctrl0[::-1].copy())
    assert len(np.unique(res_rev.vertex_ids)) == len(res_rev.vertex_ids) >= 12
    assert sum(res_rev.leg_geodesic_lengths_mm) == pytest.approx(
        sum(base.leg_geodesic_lengths_mm), rel=1e-2
    )

    # Tall 3D dental saddle margin (Z excursion > horizontal radius, so PCA v[:,0] is lateral, not occlusal)
    th_sad = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False, dtype=np.float64)
    tall_saddle = np.column_stack((1.8 * np.cos(th_sad), 1.4 * np.sin(th_sad), 2.6 * np.cos(2.0 * th_sad)))
    for shift in (0, 5, 11):
        for rev in (False, True):
            loop_s = np.roll(tall_saddle, shift, axis=0)
            if rev:
                loop_s = loop_s[::-1].copy()
            assert cb.validate_closed_margin_loop(loop_s).shape == (24, 3)

    # SE(3) invariance at ||t|| = 1000 mm across 10 random rigid transforms
    for idx in range(10):
        pose = _se3_pose_1000mm(27680 + idx)
        v_m = frames.apply(pose, v_dome)
        c_m = frames.apply(pose, ctrl0)
        res_cb = cb.snap_margin_curve_geodesic(v_m, f_dome, c_m)
        res_ps = ps.snap_margin_curve_geodesic(
            frames.lps_to_ras_points(v_m),
            f_dome,
            frames.lps_to_ras_points(c_m),
            frame="SLICER_RAS",
        )
        np.testing.assert_array_equal(res_cb.vertex_ids, base.vertex_ids)
        np.testing.assert_array_equal(res_ps.vertex_ids, base.vertex_ids)
        np.testing.assert_allclose(res_cb.curve_points_lps, frames.apply(pose, base.curve_points_lps), atol=1e-10)
        np.testing.assert_allclose(res_ps.curve_points_lps, res_cb.curve_points_lps, atol=1e-10)
        assert res_cb.total_length_mm == pytest.approx(base.total_length_mm, abs=1e-10)

    # Direct validator catches repeated vertex_id, pinched figure-8, and NaN/Inf/bool inputs
    ring8 = np.column_stack((2.0 * np.cos(np.linspace(0, 2 * math.pi, 8, endpoint=False)),
                             2.0 * np.sin(np.linspace(0, 2 * math.pi, 8, endpoint=False)),
                             np.zeros(8)))
    with pytest.raises(cb.CrownBottomError):
        cb.validate_closed_margin_loop(ring8, vertex_ids=np.array([0, 1, 2, 3, 2, 5, 6, 7]))
    pinched = ring8.copy()
    pinched[4] = pinched[0]
    with pytest.raises(cb.CrownBottomError):
        cb.validate_closed_margin_loop(pinched)

    for bad_pts in (
        None,
        "bad",
        np.ones((4, 3), dtype=bool),
        [[True, 0.0, 0.0], [0.0, 2.0, 0.0], [-2.0, 0.0, 0.0]],
        np.array([[np.nan, 0.0, 0.0], [0.0, 2.0, 0.0], [-2.0, 0.0, 0.0]]),
        np.array([[np.inf, 0.0, 0.0], [0.0, 2.0, 0.0], [-2.0, 0.0, 0.0]]),
    ):
        with pytest.raises(cb.CrownBottomError):
            cb.validate_closed_margin_loop(bad_pts)
        with pytest.raises(cb.CrownBottomError):
            cb.snap_margin_curve_geodesic(v_dome, f_dome, bad_pts)
        with pytest.raises(ps.ProstheticStepError):
            ps.snap_margin_curve_geodesic(v_dome, f_dome, bad_pts)

    for bad_kw in (
        {"max_control_distance_mm": True},
        {"max_control_distance_mm": -1.0},
        {"max_control_distance_mm": float("nan")},
        {"roi_padding_mm": False},
        {"steep_dihedral_deg": True},
        {"steep_dihedral_deg": 180.0},
    ):
        with pytest.raises(cb.CrownBottomError):
            cb.snap_margin_curve_geodesic(v_dome, f_dome, ctrl0, **bad_kw)  # type: ignore[arg-type]
        with pytest.raises(ps.ProstheticStepError):
            ps.snap_margin_curve_geodesic(v_dome, f_dome, ctrl0, **bad_kw)  # type: ignore[arg-type]


# ===========================================================================
# 4. Real-case positive & adversarial controls (real_lower & real_upper)
# ===========================================================================


def _real_bundles_available() -> bool:
    root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not root:
        default_dir = ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
        if all((default_dir / k / "manifest.json").is_file() for k in ("real_lower", "real_upper")):
            os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = str(default_dir)
            return True
        return False
    return all((Path(root) / k / "manifest.json").is_file() for k in ("real_lower", "real_upper"))


@pytest.mark.skipif(not _real_bundles_available(), reason="real_lower/real_upper demo bundles not present")
@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_v276_real_lower_and_real_upper_positive_and_adversarial_controls(case_key: str) -> None:
    """Verify occlusal_axis, fit_arch_curve, canal_continuity_from_mask, and snap_margin_curve_geodesic on real cases."""
    bundle = real_sample.get_real_bundle(case_key)
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    preset = reg_step.load_registration_preset()
    teeth, _, _ = reg_step.teeth_target_from_bundle(bundle, preset)
    ref_pole = (0.0, 0.0, 1.0 if jaw == "lower" else -1.0)

    # 1) occlusal_axis across full & partial slices + SE(3) 1000 mm co-rotation
    xm, ym = float(np.median(teeth[:, 0])), float(np.median(teeth[:, 1]))
    slices = (
        teeth,
        teeth[teeth[:, 1] <= ym],
        teeth[teeth[:, 1] <= float(np.percentile(teeth[:, 1], 25.0))],
        teeth[(teeth[:, 1] <= ym) | (teeth[:, 0] <= xm)],
        teeth[teeth[:, 0] <= xm],
        teeth[teeth[:, 0] >= xm],
    )
    pose = _se3_pose_1000mm(27700 if case_key == "real_lower" else 27701)
    for spts in slices:
        up_none = gp.occlusal_axis(spts, jaw, reference_up_lps=None)
        up_pole = gp.occlusal_axis(spts, jaw, reference_up_lps=ref_pole)
        np.testing.assert_allclose(up_none, up_pole, atol=1e-12)
        up_se3 = gp.occlusal_axis(
            frames.apply(pose, spts), jaw, reference_up_lps=pose[:3, :3] @ np.asarray(ref_pole)
        )
        np.testing.assert_allclose(up_se3, pose[:3, :3] @ up_pole, atol=1e-11)

    # 2) fit_arch_curve + _validate_arch_curve + render_panoramic (+ canal_continuity_from_mask on real_lower)
    pivot = np.array([float(np.mean(teeth[:, 0])), float(np.percentile(teeth[:, 1], 92.0))])
    ang = np.arctan2(teeth[:, 1] - pivot[1], teeth[:, 0] - pivot[0])
    pts_front = teeth[ang < 0.0]
    ang_front = ang[ang < 0.0]
    bins = np.linspace(float(np.percentile(ang_front, 2.0)), float(np.percentile(ang_front, 98.0)), 10)
    z_med = float(np.median(pts_front[:, 2]))
    ctrl_arch = np.asarray(
        [
            [
                float(np.median(pts_front[(ang_front >= bins[i]) & (ang_front <= bins[i + 1]), 0])),
                float(np.median(pts_front[(ang_front >= bins[i]) & (ang_front <= bins[i + 1]), 1])),
                z_med,
            ]
            for i in range(len(bins) - 1)
        ],
        dtype=np.float64,
    )
    sp = tuple(float(x) for x in np.linalg.norm(bundle.volume_affine_lps[:3, :3], axis=0))
    vol = Volume(np.asarray(bundle.volume_data, dtype=np.float32), bundle.volume_affine_lps, sp, case_key)
    cfg = pano_step._preview_config(vol, ctrl_arch, 16.0)
    arch = pano.fit_arch_curve(ctrl_arch, config=cfg, arch_jaw=jaw, volume=vol)
    pano._validate_arch_curve(arch)
    cpr = pano.render_panoramic(vol, arch, config=cfg)
    assert cpr.image.ndim == 2 and cpr.image.size > 0

    if jaw == "lower" and "mandibular_canal" in bundle.masks:
        raw_cm = bundle.masks["mandibular_canal"]
        canal_lm = (
            raw_cm
            if isinstance(raw_cm, LabelMap)
            else LabelMap(np.asarray(raw_cm, dtype=bool), bundle.volume_affine_lps)
        )
        qc = canal_continuity_from_mask(
            canal_lm, arch, site_s_mm=0.25 * arch.arc_length_mm, window_mm=3.0, max_gap_mm=15.0
        )
        assert qc.step_mm > 0.0

    # 3) snap_margin_curve_geodesic on real IOS mesh: valid ring passes; collinear & bow-tie fail closed
    idx = reg_step.auto_mesh_index(bundle)
    ios_v = np.asarray(bundle.meshes[idx].vertices_lps, dtype=np.float64)
    ios_f = np.asarray(bundle.meshes[idx].faces, dtype=np.int64)
    # Pick a well-supported occlusal/cusp neighborhood near the median anterior tooth surface
    up_dir = np.array([0.0, 0.0, 1.0 if jaw == "lower" else -1.0], dtype=np.float64)
    ant_band = ios_v[np.abs(ios_v[:, 0] - float(np.median(ios_v[:, 0]))) <= 8.0]
    seed_pt = ant_band[int(np.argmax(ant_band @ up_dir))]
    e1, e2 = gp._basis(up_dir)
    ths = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False, dtype=np.float64)
    ring_raw = np.array(
        [seed_pt - 1.2 * up_dir + 1.8 * (math.cos(t) * e1 + math.sin(t) * e2) for t in ths],
        dtype=np.float64,
    )
    res_real = ps.snap_margin_curve_geodesic(ios_v, ios_f, ring_raw, max_control_distance_mm=4.5)
    assert res_real.closed is True
    assert len(np.unique(res_real.vertex_ids)) == len(res_real.vertex_ids) >= 6

    ring_on_ios = res_real.control_points_lps
    collinear_ios = np.array([ring_on_ios[0], 0.5 * (ring_on_ios[0] + ring_on_ios[3]), ring_on_ios[3]])
    bowtie_ios = ring_on_ios[[0, 3, 1, 4]]
    with pytest.raises(ps.ProstheticStepError):
        ps.snap_margin_curve_geodesic(ios_v, ios_f, collinear_ios, max_control_distance_mm=5.0)
    with pytest.raises(ps.ProstheticStepError):
        ps.snap_margin_curve_geodesic(ios_v, ios_f, bowtie_ios, max_control_distance_mm=5.0)


# ===========================================================================
# 5. AUDIT-V276 R2 Regressions — 4 P1 + 1 P2 + 2 P3 Full Adversarial Closure
# ===========================================================================


def _make_closed_box(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, *, flip_diag: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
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
    if not flip_diag:
        f = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [0, 4, 7],
                [0, 7, 3],
                [1, 2, 6],
                [1, 6, 5],
            ],
            dtype=np.int64,
        )
    else:
        f = np.array(
            [
                [0, 3, 1],
                [1, 3, 2],
                [4, 5, 7],
                [5, 6, 7],
                [0, 1, 4],
                [1, 5, 4],
                [2, 3, 6],
                [3, 7, 6],
                [0, 4, 3],
                [4, 7, 3],
                [1, 2, 5],
                [2, 6, 5],
            ],
            dtype=np.int64,
        )
    return v, f


def _closed_slab_grid(span_half_mm: float = 3.0, sz_mm: float = 0.4, n: int = 25) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight closed thin 3D slab [-3, 3] x [-3, 3] x [0, sz_mm] (AUDIT-V276 P1-4 repro)."""
    xs = np.linspace(-span_half_mm, span_half_mm, n, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    bot = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(n * n, dtype=np.float64)))
    top = np.column_stack((gx.ravel(), gy.ravel(), np.full(n * n, sz_mm, dtype=np.float64)))
    verts = np.vstack((bot, top))
    ib = np.arange(n * n, dtype=np.int64).reshape(n, n)
    it = ib + n * n
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            # Bottom (-Z outward) and Top (+Z outward)
            faces.append((int(ib[i, j]), int(ib[i, j + 1]), int(ib[i + 1, j + 1])))
            faces.append((int(ib[i, j]), int(ib[i + 1, j + 1]), int(ib[i + 1, j])))
            faces.append((int(it[i, j]), int(it[i + 1, j]), int(it[i + 1, j + 1])))
            faces.append((int(it[i, j]), int(it[i + 1, j + 1]), int(it[i, j + 1])))
    # Perimeter side walls
    for k in range(n - 1):
        for b0, b1, t0, t1 in (
            (ib[k, 0], ib[k + 1, 0], it[k, 0], it[k + 1, 0]),
            (ib[n - 1, k], ib[n - 1, k + 1], it[n - 1, k], it[n - 1, k + 1]),
            (ib[k + 1, n - 1], ib[k, n - 1], it[k + 1, n - 1], it[k, n - 1]),
            (ib[0, k + 1], ib[0, k], it[0, k + 1], it[0, k]),
        ):
            faces.append((int(b0), int(b1), int(t1)))
            faces.append((int(b0), int(t1), int(t0)))
    return verts, np.asarray(faces, dtype=np.int64)


def _elliptical_yz_sheared_segment(
    md: float, bl: float, h: float, *, shear: float = 0.0, n: int = 4000, seed: int = 7
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0.0, 2.0 * math.pi, n)
    rad = np.sqrt(rng.uniform(0.0, 1.0, n))
    x = rng.uniform(-md / 2.0, md / 2.0, n)
    y = (bl / 2.0) * rad * np.cos(ang)
    z = (h / 2.0) * rad * np.sin(ang)
    return np.column_stack((x, y + shear * z, z))


def _elliptical_xy_teeth_sheared_segment(
    md: float, bl: float, h: float, *, shear: float = 0.0, n_per_tooth: int = 1500, seed: int = 7
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = []
    for cx in (-md / 3.0, 0.0, md / 3.0):
        ang = rng.uniform(0.0, 2.0 * math.pi, n_per_tooth)
        rad = np.sqrt(rng.uniform(0.0, 1.0, n_per_tooth))
        x = cx + (md / 6.0) * rad * np.cos(ang)
        y = (bl / 2.0) * rad * np.sin(ang)
        z = rng.uniform(0.0, h, n_per_tooth)
        parts.append(np.column_stack((x, y + shear * z, z)))
    return np.vstack(parts)


def test_v276_r2_p1_1_3d_so3_pitched_35deg_arches_pass_while_flat_tangent_dz_smuggling_fails() -> None:
    """AUDIT-V276 P1-1: 35-deg pitched & Euler(17,35,45) 3D SO(3) arches pass fit_arch_curve & assign_fdi_numbers."""
    cfg = pano.PanoConfig(3, 201, 0.5, 0.5, 10.0, 0.5, -10.0, 20.0, "mip", 5, 0.6, 1.6, 1.5, 10.0)
    aff_0 = np.diag([0.5, 0.5, 0.5, 1.0]).astype(np.float64)
    aff_0[:3, 3] = [-32.0, -32.0, -12.0]
    q = np.linspace(-2.0, 2.0, 11, dtype=np.float64)
    cp = np.column_stack((22.0 * np.sin(q), -22.0 * np.cos(q), np.zeros_like(q)))
    mask_teeth = np.zeros((70, 129, 129), dtype=bool)
    for a_rad in 0.15 * np.arange(-11, 12, 2):
        ii_t, jj_t = np.rint(2.0 * (22.0 * np.array([np.sin(a_rad), -np.cos(a_rad)]) + 32.0)).astype(int)
        mask_teeth[38:43, jj_t - 2 : jj_t + 3, ii_t - 2 : ii_t + 3] = True

    expected_fdi = [16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26]
    base_arch = pano.fit_arch_curve(cp, config=cfg, arch_jaw="upper")
    for euler_deg, shift in (
        ((35.0, 0.0, 0.0), (150.0, -200.0, 300.0)),
        ((0.0, 35.0, 0.0), (-120.0, 250.0, 400.0)),
        ((17.0, 35.0, 45.0), (600.0, 0.0, 800.0)),
        ((0.0, 0.0, 90.0), (300.0, -400.0, 500.0)),
        ((0.0, 0.0, -90.0), (-250.0, 350.0, -450.0)),
    ):
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
        mat[:3, 3] = shift
        frames.assert_rigid(mat)
        vol_pose = Volume(
            np.zeros(mask_teeth.shape, dtype=np.int16),
            mat @ aff_0,
            tuple(float(v) for v in np.linalg.norm((mat @ aff_0)[:3, :3], axis=0)),
            "v276_r2_p1_1",
        )
        arch_pose = pano.fit_arch_curve(
            frames.apply(mat, cp), config=cfg, arch_jaw="upper", volume=vol_pose
        )
        assert pano._validate_arch_curve(arch_pose) is arch_pose
        assert arch_pose.arc_length_mm == pytest.approx(base_arch.arc_length_mm, abs=1e-5)
        assert arch_pose.midline_s_mm == pytest.approx(base_arch.midline_s_mm, abs=1e-5)
        fdi_res = pano.assign_fdi_numbers(LabelMap(mask_teeth, mat @ aff_0), vol_pose, arch_pose, config=cfg)
        assert fdi_res.status == "ok"
        assert [d.fdi for d in fdi_res.detections] == expected_fdi

    # Flat-tangent dz-smuggling (both 1.25x ramp and +-dz sawtooth) remains 100% blocked
    x = np.linspace(-22.0, 22.0, 45, dtype=np.float64)
    base_xy = np.column_stack((x, 0.02 * x * x - 12.0))
    seg_xy_len = np.linalg.norm(np.diff(base_xy, axis=0), axis=1)
    s_stretch = np.concatenate(([0.0], np.cumsum(1.25 * seg_xy_len)))
    dz_step = np.sqrt(np.maximum(np.diff(s_stretch) ** 2 - seg_xy_len ** 2, 0.0))
    z_ramp = np.concatenate(([0.0], np.cumsum(dz_step)))
    z_saw = np.concatenate(([0.0], np.cumsum(dz_step * np.where(np.arange(len(dz_step)) % 2 == 0, 1.0, -1.0))))
    for z_bad in (z_ramp, z_saw):
        bad_arch = _arch_from_xy(base_xy, s_override=s_stretch, z_vals=z_bad)
        with pytest.raises(pano.PanoError):
            pano._validate_arch_curve(bad_arch)


def test_v276_r2_p1_2_and_p3_2_sheared_elliptic_mode_a_rolled90_and_closed_xz_shear_blocked() -> None:
    """AUDIT-V276 P1-2 & P3-2: V2-58 closed boxes pass; counter-tilted/elliptic/mode_a/90-roll/XZ-shear fail closed."""
    # 1) Zero-shear closed multi-box fixtures (both diagonal triangulations!) pass with exact normal
    rad60 = math.radians(60.0)
    up60 = np.array([0.0, -math.sin(rad60), -math.cos(rad60)], dtype=np.float64)
    bl60 = np.array([0.0, math.cos(rad60), -math.sin(rad60)], dtype=np.float64)
    md60 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rot60 = np.column_stack((md60, -bl60 if np.linalg.det(np.column_stack((md60, bl60, up60))) < 0 else bl60, up60))
    for flip in (False, True):
        vs4, fs4 = [], []
        for idx, cx in enumerate((-11.25, -3.75, 3.75, 11.25)):
            bv, bf = _make_closed_box(-3.5, 3.5, -3.75, 3.75, -11.0, 11.0, flip_diag=flip)
            vs4.append(bv @ rot60.T + cx * md60)
            fs4.append(bf + 8 * idx)
        v4, f4 = np.vstack(vs4), np.vstack(fs4)
        est4 = gp.occlusal_axis(v4, "upper", faces=f4, reference_up_lps=up60)
        np.testing.assert_allclose(est4, up60, atol=1e-12)

        v1, f1 = _make_closed_box(-13.5, -5.5, -3.75, 3.75, -11.0, 11.0, flip_diag=flip)
        v2, f2 = _make_closed_box(5.5, 13.5, -3.75, 3.75, -11.0, 11.0, flip_diag=flip)
        vg = np.vstack((v1, v2)) @ rot60.T
        fg = np.vstack((f1, f2 + 8))
        estg = gp.occlusal_axis(vg, "upper", faces=fg, reference_up_lps=up60)
        np.testing.assert_allclose(estg, up60, atol=1e-12)

    # 2) All AUDIT-V276 P1-2 point-cloud bypasses fail closed across tilts & 10 SE(3) 1000 mm poses
    adversarial_clouds = [
        _opus_sheared_tapered_segment(25.0, 10.0, 8.0, shear=0.35, seed=7),
        _opus_sheared_tapered_segment(25.0, 10.0, 8.0, shear=0.50, seed=7) @ _rot_axis((1.0, 0.0, 0.0), -25.0).T,
        _opus_sheared_tapered_segment(25.0, 10.0, 8.0, shear=0.80, seed=7) @ _rot_axis((1.0, 0.0, 0.0), -25.0).T,
        _elliptical_yz_sheared_segment(25.0, 10.0, 8.0, shear=0.35, seed=7) @ _rot_axis((1.0, 0.0, 0.0), -20.0).T,
        _elliptical_xy_teeth_sheared_segment(25.0, 10.0, 8.0, shear=0.35, seed=7) @ _rot_axis((1.0, 0.0, 0.0), -20.0).T,
        _elliptical_yz_sheared_segment(25.0, 12.0, 8.0, shear=0.35, seed=7),
        _elliptical_xy_teeth_sheared_segment(25.0, 12.0, 8.0, shear=0.35, seed=7),
        _opus_sheared_tapered_segment(25.0, 7.0, 18.0, shear=0.50, seed=7),
        _opus_sheared_tapered_segment(25.0, 7.0, 18.0, shear=0.50, seed=7) @ _rot_axis((1.0, 0.0, 0.0), -29.8).T,
        _elliptical_yz_sheared_segment(25.0, 7.0, 18.0, shear=0.50, seed=7),
        _opus_sheared_tapered_segment(7.0, 10.0, 25.0, shear=0.0, seed=7),  # 90-deg rolled 25x10x7
    ]
    poses = [np.eye(4, dtype=np.float64)] + [_se3_pose_1000mm(27800 + i) for i in range(9)]
    pole_lo = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for bad_pts in adversarial_clouds:
        with pytest.raises(gp.GuidePipelineError):
            gp.occlusal_axis(bad_pts, "lower", reference_up_lps=None)
        for pose in poses:
            pts_p = frames.apply(pose, bad_pts)
            ref_p = pose[:3, :3] @ pole_lo
            with pytest.raises(gp.GuidePipelineError):
                gp.occlusal_axis(pts_p, "lower", reference_up_lps=ref_p, reference_is_measured=False)
            assert (
                gp.check_jaw_orientation(
                    "lower", [-(ref_p)], teeth_points_lps=pts_p, reference_up_lps=ref_p
                ).status
                == "UNKNOWN"
            )

    # 3) P3-2: Closed-mesh XZ-shear and YZ-shear fail closed across all SE(3) 1000 mm poses
    for dims in ((26.0, 6.0, 4.5), (15.0, 6.0, 2.5), (12.5, 5.0, 4.0)):
        bv0, bf0 = _make_closed_box(-dims[0], dims[0], -dims[1], dims[1], -dims[2], dims[2])
        for axis_dst in (0, 1):
            for sh_val in (0.35, 0.50, 0.80):
                bvs = bv0.copy()
                bvs[:, axis_dst] += sh_val * bvs[:, 2]
                for pose in poses[:5]:
                    vp = frames.apply(pose, bvs)
                    rp = pose[:3, :3] @ pole_lo
                    with pytest.raises(gp.GuidePipelineError):
                        gp.occlusal_axis(vp, "lower", faces=bf0, reference_up_lps=rp, reference_is_measured=False)


def test_v276_r2_p1_3_zero_mean_zigzag_and_s_wave_blocked_with_allow_collinear_and_canal() -> None:
    """AUDIT-V276 P1-3: Zero-mean 112.6 deg/step zig-zag & 8 mm / 1.5 mm S-waves fail closed on allow_collinear=True."""
    aff = np.diag([0.2, 0.2, 0.2, 1.0]).astype(np.float64)
    lm = LabelMap(np.ones((6, 20, 60), dtype=bool), aff)

    # 1) Exact AUDIT-V276 P1-3 41-pt zero-mean zig-zag (112.6 deg/step, 2252 deg total turn)
    xs = np.arange(41, dtype=np.float64) * 0.2
    ys = np.array([0.0 if i % 2 == 0 else (0.3 if (i // 2) % 2 == 0 else -0.3) for i in range(41)], dtype=np.float64) + 1.0
    pts_zz = np.column_stack((xs, ys, np.full(41, 0.4, dtype=np.float64)))
    s_zz = np.linspace(0.0, 40.0 * math.hypot(0.2, 0.3), 41, dtype=np.float64)
    arch_zz = pano.ArchCurve(
        control_points_lps=pts_zz.copy(),
        sample_s_mm=s_zz,
        sample_points_lps=pts_zz,
        sample_tangents_lps=np.tile([1.0, 0.0, 0.0], (41, 1)),
        sample_buccal_normals_lps=np.tile([0.0, -1.0, 0.0], (41, 1)),
        arc_length_mm=float(s_zz[-1]),
        midline_s_mm=0.5 * float(s_zz[-1]),
        arch_jaw="lower",
    )

    # 2) Zero-mean S-waves: 8.0 mm amplitude AND subtle 1.5 mm (< 35 deg reversal) zero-mean S-wave
    x_sw = np.linspace(-20.0, 20.0, 81, dtype=np.float64)
    sw_8mm = _arch_from_xy(np.column_stack((x_sw, 8.0 * np.sin(math.pi * x_sw / 20.0))))
    sw_1p5mm = _arch_from_xy(np.column_stack((x_sw, -1.5 * np.sin(math.pi * x_sw / 20.0))))

    # 3) 3D Z-zig-zag on collinear XY line
    zs_3d = np.array([0.3 * (1 if i % 2 else 0) for i in range(41)], dtype=np.float64)
    pts_z3 = np.column_stack((xs, np.full(41, 1.0, dtype=np.float64), zs_3d))
    seg_z3 = np.diff(pts_z3, axis=0)
    dir_z3 = seg_z3 / np.linalg.norm(seg_z3, axis=1, keepdims=True)
    tan_z3 = np.vstack((dir_z3[:1], dir_z3))
    arch_z3 = replace(
        arch_zz,
        control_points_lps=pts_z3.copy(),
        sample_points_lps=pts_z3,
        sample_tangents_lps=tan_z3,
    )

    poses = [np.eye(4, dtype=np.float64)] + [_axial_se3_pose_1000mm(27830 + i) for i in range(5)]
    for bad_arch0 in (arch_zz, sw_8mm, sw_1p5mm, arch_z3):
        for pose in poses:
            bad_arch = _apply_se3_to_arch(bad_arch0, pose)
            with pytest.raises(pano.PanoError):
                pano._validate_arch_curve(bad_arch, allow_collinear=False)
            with pytest.raises(pano.PanoError):
                pano._validate_arch_curve(bad_arch, allow_collinear=True)
        with pytest.raises(GeometryError):
            canal_continuity_from_mask(
                lm, bad_arch0, site_s_mm=0.25 * bad_arch0.arc_length_mm, window_mm=1.0, max_gap_mm=1.0
            )


def test_v276_r2_p1_4_and_p3_1_3d_skew_bowtie_and_negative_vertex_ids_blocked_across_se3() -> None:
    """AUDIT-V276 P1-4 & P3-1: 3D skew bow-tie (z0=0..1 mm, incl. sz=0.4 mm slab) & vertex_ids < 0 fail closed."""
    poses = [np.eye(4, dtype=np.float64)] + [_se3_pose_1000mm(27860 + i) for i in range(7)]

    # 1) Direct validator rejects 3D skew bow-tie across z0 = 0.0..1.0 mm, all cyclic shifts, reversals & SE(3)
    for z0 in (0.0, 0.20, 0.40, 0.70, 1.00):
        skew_bt = np.array(
            [[-2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [2.0, -2.0, z0], [-2.0, 2.0, z0]],
            dtype=np.float64,
        )
        for shift in range(4):
            for rev in (False, True):
                cand = np.roll(skew_bt, shift, axis=0)
                if rev:
                    cand = cand[::-1].copy()
                for pose in poses:
                    with pytest.raises(cb.CrownBottomError):
                        cb.validate_closed_margin_loop(frames.apply(pose, cand))

    # 2) End-to-end snap_margin_curve_geodesic on sz=0.4 mm closed 3D slab rejects skew bow-tie & accepts simple loop
    v_slab, f_slab = _closed_slab_grid(span_half_mm=3.0, sz_mm=0.4, n=25)
    bt_slab = np.array([[-2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [2.0, -2.0, 0.4], [-2.0, 2.0, 0.4]], dtype=np.float64)
    ok_slab = np.array([[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.4], [-2.0, 2.0, 0.4]], dtype=np.float64)
    for pose in poses:
        vs_m = frames.apply(pose, v_slab)
        bt_m = frames.apply(pose, bt_slab)
        ok_m = frames.apply(pose, ok_slab)
        with pytest.raises(cb.CrownBottomError):
            cb.snap_margin_curve_geodesic(vs_m, f_slab, bt_m)
        with pytest.raises(ps.ProstheticStepError):
            ps.snap_margin_curve_geodesic(
                frames.lps_to_ras_points(vs_m), f_slab, frames.lps_to_ras_points(bt_m), frame="SLICER_RAS"
            )
        res_ok = cb.snap_margin_curve_geodesic(vs_m, f_slab, ok_m)
        assert res_ok.closed is True and len(np.unique(res_ok.vertex_ids)) == len(res_ok.vertex_ids) >= 12

    # 3) Tall 3D saddle (w[0]/w[1] ~ 0.605 > 0.15) remains 100% accepted across all SE(3) 1000 mm poses
    th_sad = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False, dtype=np.float64)
    tall_saddle = np.column_stack((1.8 * np.cos(th_sad), 1.4 * np.sin(th_sad), 2.6 * np.cos(2.0 * th_sad)))
    for pose in poses:
        assert cb.validate_closed_margin_loop(frames.apply(pose, tall_saddle)).shape == (24, 3)

    # 4) P3-1: Negative vertex_ids rejected fail-closed
    sq4 = np.array([[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]], dtype=np.float64)
    for bad_vids in ([-1, -2, -3, -4], [0, 1, -1, 3], [True, False, True, False], "0123"):
        with pytest.raises(cb.CrownBottomError):
            cb.validate_closed_margin_loop(sq4, vertex_ids=bad_vids)


def test_v276_r2_p2_1_presenter_preview_margin_curve_ras_rejects_bool_nan_and_bad_types() -> None:
    """AUDIT-V276 P2-1: ProstheticStepPresenter.preview_margin_curve(..., frame='SLICER_RAS') rejects bool & bad types."""
    v_dome, f_dome = _open_tooth_dome()
    presenter = ps.ProstheticStepPresenter()
    presenter.set_prep_mesh(v_dome, f_dome, frame="CBCT_LPS")

    for bad_ctrl in (
        [[True, 0.0, 0.0], [0.0, 2.0, 0.0], [-2.0, 0.0, 0.0]],
        np.ones((4, 3), dtype=bool),
        "bad",
        None,
        [[1.0, 0.0, 0.0], [0.0, float("nan"), 0.0], [-1.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, float("inf"), 0.0], [-1.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],  # < 3 points
    ):
        for frm in ("SLICER_RAS", "CBCT_LPS"):
            with pytest.raises(ps.ProstheticStepError):
                presenter.preview_margin_curve(bad_ctrl, frame=frm)

    for bad_set in ([[True, 0.0, 0.0]], "bad", None, [[float("nan"), 0.0, 0.0]]):
        for frm in ("SLICER_RAS", "CBCT_LPS"):
            with pytest.raises(ps.ProstheticStepError):
                presenter.set_control_points(bad_set, frame=frm)

    angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False, dtype=np.float64)
    r_vals = np.array([2.0, 2.2, 2.1, 1.9, 2.3, 2.0], dtype=np.float64)
    ctrl_lps = np.column_stack((r_vals * np.cos(angles), r_vals * np.sin(angles), 3.0 - 0.12 * (r_vals ** 2) + 0.08))
    with pytest.raises(ps.ProstheticStepError):
        presenter.preview_margin_curve(ctrl_lps, frame="INVALID_FRAME")
    with pytest.raises(ps.ProstheticStepError):
        presenter.preview_margin_curve(ctrl_lps, vertices=v_dome, faces=None)

    res_lps = presenter.preview_margin_curve(ctrl_lps, frame="CBCT_LPS")
    res_ras = presenter.preview_margin_curve(frames.lps_to_ras_points(ctrl_lps), frame="SLICER_RAS")
    np.testing.assert_array_equal(res_ras.vertex_ids, res_lps.vertex_ids)
    np.testing.assert_allclose(res_ras.curve_points_lps, res_lps.curve_points_lps, atol=1e-10)
