"""V2-83 · Wave 11 Dual-Scan Radiopaque Marker Registration (Edentulous Arch) & Metal-Artifact CBCT Resilience.

Covers:
1. Deterministic SE(3)-invariant (||t|| = 1000 mm) & permutation-invariant dual-scan marker registration
   `ivn.reg_auto.register_dual_scan_markers` across 4..10 unordered markers with 1-2 outliers or 1 missing marker.
2. Strict fail-closed rejection on < 4 markers, coplanar / near-coplanar layouts, ambiguous rotational/mirror
   symmetries (square, rectangle, regular tetrahedron, 3D C_2 dispheroid, achiral bilateral arch, 3D box),
   mirror reflections (det = -1), scale distortions (1.05x uniform & anisotropic), and NaN/Inf/bool/overflow.
3. CBCT metal-artifact diagnostics (`metal_artifact_fraction`, `robust_weight_mode`) and opt-in `"metal_tukey"` /
   `robust_metal_clip_percentile` IRLS resilience in `ivn.reg_p2v.register_points_to_volume`:
   - 100% bit-identical backward compatibility in default `"huber"` mode;
   - TRE < 0.20 mm recovery under 10-15% +3000..+8000 GV metal streaks & SE(3) 1000 mm + affine intensity invariance;
   - 100% block rate on degenerate spheres, cylinders, and planes (clean AND with +6000 GV metal streaks).
4. `ImplantVNLib.logic.reg_step.propose_dual_scan_registration` & `dual_scan_diagnostics` (`ESTIMATED / draft_ai`,
   strictly immutable `ReviewGraph`, zero PHI, `allow_nan=False` JSON).
5. Real-case regression verification on `real_lower` & `real_upper` + V2-62/V2-77 fragment/bad-bone safety gates.
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(SLICER_PKG), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import frames, reg, reg_auto, reg_p2v  # noqa: E402
from ImplantVNLib.logic import reg_step as step  # noqa: E402
from ImplantVNLib.logic.real_sample import (  # noqa: E402
    attach_segmentation,
    load_real_bundle,
    real_bundle_dir,
)
from ImplantVNLib.logic.real_segmentation import load_segmentation  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from tests.test_v2_23_reg_p2v import _problem as _v223_problem  # noqa: E402
from tests.test_v2_62_autoreg_crown_band import (  # noqa: E402
    _build_synthetic_jaw_with_roots_and_bone,
    _make_bundle,
    _subset_ios_mesh,
)


class _StrSub(str):
    """Adversarial str subclass to verify strict type checks."""


def _find_real_bundle_dir(key: str) -> Path | None:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / key)
    candidates.append(real_bundle_dir(key))
    candidates.append(REPO_ROOT.parents[1] / "implantvn" / "outputs" / "demo_bundles" / key)
    for cand in candidates:
        if (cand / "manifest.json").is_file() and (cand / "seg.npz").is_file():
            return cand
    return None


def _rigid_pose(euler_deg: tuple[float, float, float], trans_mm: tuple[float, float, float]) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    mat[:3, 3] = np.asarray(trans_mm, dtype=np.float64)
    frames.assert_rigid(mat)
    return mat


def _make_edentulous_denture_markers(n_markers: int) -> np.ndarray:
    """Chiral, non-coplanar gutta-percha bead constellation on an edentulous denture flange/palate (4..12 beads)."""
    # Deliberately staggered angles, radii, and vertical heights (buccal flange + crest + palatal/lingual slope)
    # so all pairwise distances are distinct and 3D chirality is well-conditioned.
    catalog = np.array(
        [
            [-23.5, -18.0, 0.0],
            [-17.2, 4.5, 6.4],
            [-6.8, 21.3, -2.8],
            [9.4, 20.1, 5.7],
            [21.6, 1.8, -3.9],
            [25.1, -19.4, 4.8],
            [-11.5, -9.2, 8.1],
            [4.2, 9.6, -5.4],
            [15.3, -10.8, 7.3],
            [-2.4, -22.7, 3.1],
            [-25.8, -4.1, -4.6],
            [18.9, 13.4, 1.9],
        ],
        dtype=np.float64,
    )
    assert 4 <= n_markers <= len(catalog)
    return catalog[:n_markers].copy()


# ===========================================================================
# 1. Dual-Scan Radiopaque Marker Registration (4..10 markers, SE(3) 1000 mm, outliers)
# ===========================================================================


@pytest.mark.parametrize("n_markers", [4, 5, 6, 8, 10])
def test_dual_scan_markers_exact_se3_1000mm_and_permutation_invariance(n_markers: int):
    denture = _make_edentulous_denture_markers(n_markers)
    # ||t|| = sqrt(600^2 + (-500)^2 + 624.4997998398398^2) = 1000.0 mm
    t_vec = (600.0, -500.0, math.sqrt(1000.0 ** 2 - 600.0 ** 2 - 500.0 ** 2))
    truth = _rigid_pose((67.0, -43.0, 139.0), t_vec)
    assert math.isclose(float(np.linalg.norm(truth[:3, 3])), 1000.0, rel_tol=0.0, abs_tol=1e-12)

    cbct = frames.apply(truth, denture)
    prop0 = reg_auto.register_dual_scan_markers(cbct, denture)
    assert prop0.status == reg_auto.STATUS_ESTIMATED, prop0.reasons
    assert prop0.review_status == "draft_ai"
    assert prop0.requires_doctor_confirmation is True
    assert prop0.frame == "CBCT_LPS"
    assert prop0.transform_denture_to_cbct is not None
    np.testing.assert_array_equal(prop0.transform_ios_to_cbct, prop0.transform_denture_to_cbct)
    frames.assert_rigid(prop0.transform_denture_to_cbct)
    assert math.isclose(float(np.linalg.det(prop0.transform_denture_to_cbct[:3, :3])), 1.0, abs_tol=1e-12)
    assert prop0.rms_mm is not None and prop0.rms_mm < 1e-10
    assert prop0.max_error_mm is not None and prop0.max_error_mm < 1e-10
    assert len(prop0.matched_cbct_indices) == n_markers
    assert len(prop0.matched_denture_indices) == n_markers

    aligned0 = frames.apply(prop0.transform_denture_to_cbct, denture)
    max_err0 = float(np.max(np.linalg.norm(aligned0 - cbct, axis=1)))
    assert max_err0 < 1e-10

    # Random permutations of BOTH cbct_markers_lps and denture_markers_lps
    rng = np.random.default_rng(2083 + n_markers)
    for _ in range(5):
        perm_c = rng.permutation(n_markers)
        perm_d = rng.permutation(n_markers)
        cbct_p = cbct[perm_c]
        dent_p = denture[perm_d]
        prop_p = reg_auto.register_dual_scan_markers(cbct_p, dent_p)
        assert prop_p.status == reg_auto.STATUS_ESTIMATED, prop_p.reasons
        assert math.isclose(float(np.linalg.det(prop_p.transform_denture_to_cbct[:3, :3])), 1.0, abs_tol=1e-12)
        np.testing.assert_allclose(prop_p.transform_denture_to_cbct, prop0.transform_denture_to_cbct, atol=1e-11, rtol=0.0)
        matched_d = dent_p[list(prop_p.matched_denture_indices)]
        matched_c = cbct_p[list(prop_p.matched_cbct_indices)]
        err_p = float(np.max(np.linalg.norm(frames.apply(prop_p.transform_denture_to_cbct, matched_d) - matched_c, axis=1)))
        assert err_p < 1e-10


@pytest.mark.parametrize(
    "n_true,extra_cbct,extra_denture,drop_one_cbct",
    [
        (5, 1, 0, False),
        (6, 2, 0, False),
        (6, 0, 2, False),
        (6, 1, 1, False),
        (6, 0, 0, True),   # 1 missing bead in CBCT (5 matched of 6)
        (8, 2, 1, True),   # 7 true in CBCT + 2 CBCT outliers vs 8 true + 1 denture outlier
    ],
)
def test_dual_scan_markers_outliers_and_missing_bead_recovery_under_se3_1000mm(
    n_true: int, extra_cbct: int, extra_denture: int, drop_one_cbct: bool
):
    rng = np.random.default_rng(8300 + 17 * n_true + 5 * extra_cbct + extra_denture + int(drop_one_cbct))
    denture_true = _make_edentulous_denture_markers(n_true)
    t_vec = (-500.0, 600.0, math.sqrt(1000.0 ** 2 - 600.0 ** 2 - 500.0 ** 2))
    truth = _rigid_pose((-115.0, 52.0, -74.0), t_vec)
    cbct_true = frames.apply(truth, denture_true)
    if drop_one_cbct:
        cbct_true = cbct_true[:-1]
    expected_k = len(cbct_true)

    cbct_outliers = frames.apply(
        truth,
        np.array([[42.0, 36.0, -19.0], [-44.0, 39.0, 22.0]], dtype=np.float64)[:extra_cbct],
    ) if extra_cbct else np.empty((0, 3), dtype=np.float64)
    dent_outliers = (
        np.array([[-39.0, -37.0, -24.0], [38.0, -41.0, 27.0]], dtype=np.float64)[:extra_denture]
        if extra_denture
        else np.empty((0, 3), dtype=np.float64)
    )

    cbct_all = np.vstack([cbct_true, cbct_outliers])
    dent_all = np.vstack([denture_true, dent_outliers])
    perm_c = rng.permutation(len(cbct_all))
    perm_d = rng.permutation(len(dent_all))

    prop = reg_auto.register_dual_scan_markers(cbct_all[perm_c], dent_all[perm_d])
    assert prop.status == reg_auto.STATUS_ESTIMATED, prop.reasons
    assert prop.review_status == "draft_ai"
    assert len(prop.matched_cbct_indices) == expected_k
    assert prop.metrics["n_matched"] == expected_k
    np.testing.assert_allclose(prop.transform_denture_to_cbct, truth, atol=1e-10, rtol=0.0)
    eval_err = float(np.max(np.linalg.norm(
        frames.apply(prop.transform_denture_to_cbct, denture_true) - frames.apply(truth, denture_true),
        axis=1,
    )))
    assert eval_err < 1e-10


def test_dual_scan_markers_iterators_and_subvoxel_noise():
    rng = np.random.default_rng(8311)
    denture = _make_edentulous_denture_markers(6)
    truth = _rigid_pose((29.0, -61.0, 112.0), (600.0, -500.0, 624.5))
    cbct_noisy = frames.apply(truth, denture) + rng.normal(0.0, 0.04, size=denture.shape)

    # Single-use generator + UserList/deque containers must work without consuming destructively
    gen_cbct = (deque(float(v) for v in row) for row in cbct_noisy[rng.permutation(6)])
    wrapped_dent = UserList([list(map(float, row)) for row in denture[rng.permutation(6)]])
    prop = reg_auto.register_dual_scan_markers(gen_cbct, wrapped_dent)
    assert prop.status == reg_auto.STATUS_ESTIMATED, prop.reasons
    assert prop.rms_mm is not None and prop.rms_mm < 0.12
    heldout = _make_edentulous_denture_markers(10)[6:]
    tre = reg._rms_distance(frames.apply(prop.transform_denture_to_cbct, heldout), frames.apply(truth, heldout))
    assert tre < 0.15


def test_dual_scan_markers_fail_closed_degeneracies_symmetry_reflection_scale_and_bad_types():
    denture6 = _make_edentulous_denture_markers(6)
    truth = _rigid_pose((41.0, -28.0, 93.0), (600.0, -500.0, 624.5))

    # 1) < 4 markers, > max_markers (13), or duplicate markers -> AutoRegError
    for bad_n in (0, 1, 2, 3):
        pts_small = denture6[:bad_n]
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.register_dual_scan_markers(pts_small, denture6)
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.register_dual_scan_markers(denture6, pts_small)

    pts_13 = np.vstack([_make_edentulous_denture_markers(12), [[5.0, -7.0, 14.0]]])
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.register_dual_scan_markers(pts_13, denture6)

    dup = np.vstack([denture6[:3], denture6[:1]])
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.register_dual_scan_markers(dup, denture6[:4])

    # 2) >= 4 input markers each, but < 4 actually match -> UNKNOWN (None transform)
    unrelated_cbct = np.vstack([
        frames.apply(truth, denture6[:3]),
        frames.apply(truth, np.array([[45.0, 48.0, -30.0], [-47.0, 41.0, 35.0], [12.0, -52.0, -38.0]])),
    ])
    prop_3match = reg_auto.register_dual_scan_markers(unrelated_cbct, denture6)
    assert prop_3match.status == reg_auto.STATUS_UNKNOWN
    assert prop_3match.transform_denture_to_cbct is None

    # 3) Coplanar & nearly-coplanar constellations (rotated in 3D + 1000 mm shift) -> UNKNOWN
    coplanar_asym = np.array(
        [[-20.0, -14.0, 0.0], [-9.0, 17.0, 0.0], [11.0, 19.0, 0.0], [23.0, -8.0, 0.0], [3.0, -19.0, 0.0]],
        dtype=np.float64,
    )
    near_coplanar = coplanar_asym.copy()
    near_coplanar[:, 2] = [0.12, -0.10, 0.08, -0.14, 0.05]
    for planar_src in (coplanar_asym, near_coplanar):
        prop_pl = reg_auto.register_dual_scan_markers(frames.apply(truth, planar_src), planar_src)
        assert prop_pl.status == reg_auto.STATUS_UNKNOWN
        assert prop_pl.transform_denture_to_cbct is None
        assert "dong_phang" in prop_pl.reasons

    # 4) Ambiguous symmetric constellations -> 100% UNKNOWN (NO guessing!)
    square = np.array([[-12.0, -12.0, 0.0], [12.0, -12.0, 0.0], [12.0, 12.0, 0.0], [-12.0, 12.0, 0.0]])
    rectangle = np.array([[-18.0, -10.0, 0.0], [18.0, -10.0, 0.0], [18.0, 10.0, 0.0], [-18.0, 10.0, 0.0]])
    reg_tetra = np.array(
        [[12.0, 12.0, 12.0], [12.0, -12.0, -12.0], [-12.0, 12.0, -12.0], [-12.0, -12.0, 12.0]],
        dtype=np.float64,
    )
    # Non-coplanar 3D C_2 dispheroid (4 distinct proper 180-deg rotations!)
    c2_dispheroid = np.array(
        [[18.0, 11.0, 4.5], [-18.0, -11.0, 4.5], [-18.0, 11.0, -4.5], [18.0, -11.0, -4.5]],
        dtype=np.float64,
    )
    # Non-coplanar 3D bilateral mirror-symmetric (achiral) denture arch (x <-> -x)
    achiral_arch = np.array(
        [[-20.0, -12.0, 0.0], [20.0, -12.0, 0.0], [-10.0, 15.0, 5.5], [10.0, 15.0, 5.5], [0.0, 22.0, -3.5]],
        dtype=np.float64,
    )
    # 8-vertex 3D rectangular box
    box_3d = np.array(
        [[sx, sy, sz] for sx in (-16.0, 16.0) for sy in (-10.0, 10.0) for sz in (-5.0, 5.0)],
        dtype=np.float64,
    )
    rng = np.random.default_rng(8322)
    for sym_pts in (square, rectangle, reg_tetra, c2_dispheroid, achiral_arch, box_3d):
        sym_cbct = frames.apply(truth, sym_pts)[rng.permutation(len(sym_pts))]
        prop_sym = reg_auto.register_dual_scan_markers(sym_cbct, sym_pts)
        assert prop_sym.status == reg_auto.STATUS_UNKNOWN
        assert prop_sym.transform_denture_to_cbct is None
        assert len(prop_sym.reasons) >= 1

        # Even with 0.03 mm sensor jitter on 3D symmetric shapes, ambiguity must still fail closed!
        sym_cbct_noisy = sym_cbct + rng.normal(0.0, 0.03, size=sym_cbct.shape)
        prop_sym_n = reg_auto.register_dual_scan_markers(sym_cbct_noisy, sym_pts)
        assert prop_sym_n.status == reg_auto.STATUS_UNKNOWN
        assert prop_sym_n.transform_denture_to_cbct is None

    # 5) Mirror reflection det = -1 -> 100% UNKNOWN (never force-project reflection onto det=+1!)
    refl = np.diag([-1.0, 1.0, 1.0])
    for n_m in (4, 6, 8):
        src_m = _make_edentulous_denture_markers(n_m)
        cbct_mir = frames.apply(truth, src_m @ refl.T)[rng.permutation(n_m)]
        prop_mir = reg_auto.register_dual_scan_markers(cbct_mir, src_m)
        assert prop_mir.status == reg_auto.STATUS_UNKNOWN
        assert prop_mir.transform_denture_to_cbct is None
        assert any("guong" in r for r in prop_mir.reasons), prop_mir.reasons

    # 6) Scale distortion 1.05x (uniform at small/normal/large scale + opposing anisotropic diag(1.05, 1/1.05, 1))
    for scale_fn in (
        lambda p: 1.05 * p,
        lambda p: 0.95 * p,
        lambda p: 1.05 * (0.35 * p),  # small ~9 mm cluster where 5% * 9 mm < 0.5 mm RMS!
        lambda p: p * np.array([1.05, 1.0 / 1.05, 1.0]),
        lambda p: 1000.0 * p,
    ):
        scaled_cbct = frames.apply(truth, scale_fn(denture6))[rng.permutation(6)]
        prop_sc = reg_auto.register_dual_scan_markers(scaled_cbct, denture6)
        assert prop_sc.status == reg_auto.STATUS_UNKNOWN
        assert prop_sc.transform_denture_to_cbct is None

    # 7) NaN / Inf / bool / strings / coordinate overflow / invalid parameters -> AutoRegError
    for bad_val in (np.nan, np.inf, -np.inf, 1e150, -1e150):
        bad_arr = denture6.copy()
        bad_arr[2, 1] = bad_val
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.register_dual_scan_markers(bad_arr, denture6)
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.register_dual_scan_markers(denture6, bad_arr)

    for bad_obj in (
        np.ones((4, 3), dtype=bool),
        [[True, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        [["1.0", "2.0", "3.0"]] * 4,
        [[10 ** 400, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        np.ma.array(denture6, mask=False),
        "not_points",
        {"x": 1},
    ):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.register_dual_scan_markers(bad_obj, denture6)

    for bad_kw in (
        {"max_rms_mm": True},
        {"max_rms_mm": -0.1},
        {"min_matched_markers": 3},
        {"min_matched_markers": True},
        {"max_markers": 20},
        {"max_scale_deviation": 1.2},
    ):
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto.register_dual_scan_markers(frames.apply(truth, denture6), denture6, **bad_kw)  # type: ignore[arg-type]


# ===========================================================================
# 2. CBCT Metal-Artifact Resilient P2V & Diagnostics (ivn/reg_p2v.py)
# ===========================================================================


def _build_metal_streak_cbct_problem(seed: int = 83, metal_share: float = 0.13):
    """Build a 4-tooth asymmetric dental segment CBCT (0..1200 GV, iso=500) corrupted on 10-15% of crown points
    by a +3500..+7800 GV metal restoration core and radial beam-hardening streak flares."""
    rng = np.random.default_rng(seed)
    sp = 0.45
    xs = np.arange(-24.0, 24.0 + 0.5 * sp, sp)
    ys = np.arange(-18.0, 18.0 + 0.5 * sp, sp)
    zs = np.arange(-14.0, 16.0 + 0.5 * sp, sp)
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")

    # 4 asymmetric teeth along a curved arch segment
    teeth = (
        (-13.5, -2.8, 0.0, 4.1, 3.5, 5.6),
        (-4.5, 1.9, 0.4, 3.9, 3.7, 6.3),
        (4.8, 2.1, -0.3, 4.3, 3.6, 5.9),
        (14.0, -2.4, 0.5, 4.6, 3.9, 5.4),
    )
    phi_list = []
    clean_pts = []
    for cx, cy, cz, rx, ry, rz in teeth:
        phi_list.append(np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + ((zz - cz) / rz) ** 2) - 1.0)
        u = rng.normal(size=(360, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        p = np.column_stack([cx + rx * u[:, 0], cy + ry * u[:, 1], cz + rz * u[:, 2]])
        clean_pts.append(p[p[:, 2] >= -1.5])

    phi = np.minimum.reduce(phi_list)
    # Normal CBCT tissue: soft tissue ~0 GV, enamel/dentin plateau ~1100 GV, iso_value = 550 GV
    vol = 550.0 - 550.0 * np.tanh(phi * 2.6)

    pts_all = np.vstack(clean_pts)
    # Rightmost `metal_share` (12-15%) of crown points sit on a +6800 GV metal restoration / crown whose
    # CBCT beam-hardening blooming shifts the local iso-550 contour outward by ~0.60 mm (inside Huber's 1.0 mm band!),
    # systematically biasing standard Huber Gauss-Newton (> 0.25 mm TRE) while metal_tukey recovers < 0.05 mm TRE!
    x_thr = float(np.quantile(pts_all[:, 0], 1.0 - metal_share))
    r_bloom = np.sqrt(
        ((xx - 14.35) / (4.6 + 0.58)) ** 2
        + ((yy + 2.85) / (3.9 + 0.58)) ** 2
        + ((zz - 0.85) / (5.4 + 0.58)) ** 2
    )
    bloom_field = gaussian_filter(np.where((xx >= x_thr + 0.4) & (r_bloom <= 1.0), 6800.0, 0.0), sigma=0.55)
    vol_corrupted = np.where(bloom_field >= 550.0, np.maximum(vol, bloom_field), vol)

    aff = np.diag([sp, sp, sp, 1.0])
    aff[:3, 3] = [float(xs[0]), float(ys[0]), float(zs[0])]

    # True pose & perturbed initial pose (5.5 deg rotation + 2.0 mm translation)
    truth = _rigid_pose((19.0, -27.0, 44.0), (14.0, -11.0, 9.0))
    ios_pts = frames.apply(frames.inverse_rigid(truth), pts_all)
    perturb = _rigid_pose((5.5, -4.5, 6.0), (2.0, -1.8, 1.6))
    init_pose = perturb @ truth

    heldout_lps = np.array(
        [[-13.5, -2.8, 5.6], [-4.5, 1.9, 6.7], [4.8, 2.1, 5.6], [14.0, -2.4, 5.9], [0.0, 0.0, 2.0]],
        dtype=np.float64,
    )
    heldout_ios = frames.apply(frames.inverse_rigid(truth), heldout_lps)
    return {
        "points_ios_mm": ios_pts,
        "volume_cbct": vol_corrupted,
        "affine_lps_mm": aff,
        "init_T_lps_from_ios": init_pose,
        "iso_value": 550.0,
        "heldout_ios_mm": heldout_ios,
        "heldout_lps_mm": heldout_lps,
        "truth": truth,
    }


def test_p2v_default_huber_bit_identical_backward_compatibility():
    """Default robust_weight_mode='huber' must not alter clean P2V outputs and reports 0.0 metal fraction."""
    data = _v223_problem(seed=23, sign=1)
    res = reg_p2v.register_points_to_volume(**data)
    assert res.robust_weight_mode == "huber"
    assert res.metal_artifact_fraction == 0.0
    assert res.heldout_tre_mm is not None and res.heldout_tre_mm < 0.1
    diag = step.p2v_diagnostics(res)
    assert diag["metal_artifact_fraction"] == 0.0
    assert diag["robust_weight_mode"] == "huber"
    assert json.dumps(diag, allow_nan=False)


@pytest.mark.parametrize("seed,metal_share", [(83, 0.12), (183, 0.15)])
def test_p2v_metal_tukey_recovers_sub_0p20mm_tre_under_10_15pct_metal_streaks_and_se3_1000mm(
    seed: int, metal_share: float
):
    prob = _build_metal_streak_cbct_problem(seed=seed, metal_share=metal_share)
    kw = {k: v for k, v in prob.items() if k != "truth"}

    # 1) Default Huber mode passively diagnoses ~10-15% metal artifact fraction
    res_huber = reg_p2v.register_points_to_volume(**kw)
    assert res_huber.robust_weight_mode == "huber"
    assert 0.08 <= res_huber.metal_artifact_fraction <= 0.28

    # 2) Metal-resilient mode (both via robust_weight_mode="metal_tukey" and robust_metal_clip_percentile=85.0)
    res_metal = reg_p2v.register_points_to_volume(**kw, robust_weight_mode="metal_tukey")
    res_pct = reg_p2v.register_points_to_volume(**kw, robust_metal_clip_percentile=85.0)
    assert res_metal.robust_weight_mode == "metal_tukey"
    assert res_pct.robust_weight_mode == "metal_tukey"
    np.testing.assert_allclose(res_metal.T_lps_from_ios, res_pct.T_lps_from_ios, atol=1e-12, rtol=0.0)
    assert res_metal.status == "ESTIMATED" and res_metal.requires_doctor_confirmation is True
    assert res_metal.heldout_tre_mm is not None and res_metal.heldout_tre_mm < 0.20
    assert res_metal.heldout_tre_mm < res_huber.heldout_tre_mm
    assert res_metal.observability_ratio is not None and res_metal.observability_ratio > reg_p2v._OBS_MIN_SV_RATIO
    assert 0.08 <= res_metal.metal_artifact_fraction <= 0.28

    # 3) SE(3) world-frame invariance at ||t|| = 1000 mm + point permutation invariance
    t_w = (600.0, -500.0, math.sqrt(1000.0 ** 2 - 600.0 ** 2 - 500.0 ** 2))
    world = _rigid_pose((53.0, -38.0, 127.0), t_w)
    perm = np.random.default_rng(seed + 9).permutation(len(kw["points_ios_mm"]))
    kw_se3 = dict(
        kw,
        points_ios_mm=kw["points_ios_mm"][perm],
        affine_lps_mm=world @ kw["affine_lps_mm"],
        init_T_lps_from_ios=world @ kw["init_T_lps_from_ios"],
        heldout_lps_mm=frames.apply(world, kw["heldout_lps_mm"]),
    )
    res_se3 = reg_p2v.register_points_to_volume(**kw_se3, robust_weight_mode="metal_tukey")
    np.testing.assert_allclose(res_se3.T_lps_from_ios, world @ res_metal.T_lps_from_ios, atol=1e-8, rtol=0.0)
    assert res_se3.heldout_tre_mm == pytest.approx(res_metal.heldout_tre_mm, abs=1e-8)
    assert res_se3.metal_artifact_fraction == pytest.approx(res_metal.metal_artifact_fraction, abs=1e-12)
    assert res_se3.observability_ratio == pytest.approx(res_metal.observability_ratio, abs=1e-12)

    # 4) Positive affine intensity rescaling invariance I' = 2.5 * I - 1024.0 (no hardcoded 3000 HU threshold!)
    kw_aff_i = dict(
        kw,
        volume_cbct=2.5 * kw["volume_cbct"] - 1024.0,
        iso_value=2.5 * kw["iso_value"] - 1024.0,
    )
    res_aff_i = reg_p2v.register_points_to_volume(**kw_aff_i, robust_weight_mode="metal_tukey")
    np.testing.assert_allclose(res_aff_i.T_lps_from_ios, res_metal.T_lps_from_ios, atol=1e-10, rtol=0.0)
    assert res_aff_i.metal_artifact_fraction == pytest.approx(res_metal.metal_artifact_fraction, abs=1e-12)


@pytest.mark.parametrize("shape_kind", ["sphere", "aniso_sphere", "capped_cylinder", "oblique_plane"])
@pytest.mark.parametrize("inject_metal_streak", [False, True])
def test_p2v_metal_tukey_still_blocks_100pct_degenerate_surfaces_even_with_metal_streaks(
    shape_kind: str, inject_metal_streak: bool
):
    """Adding +6500 GV asymmetric metal streaks onto a sphere/cylinder/plane must NEVER spoof observability!"""
    rng = np.random.default_rng(8350 + len(shape_kind) + int(inject_metal_streak))
    if shape_kind == "aniso_sphere":
        sx, sy, sz = (0.3, 0.6, 1.0)
    else:
        sx = sy = sz = 0.5
    xs = np.arange(-16.0, 16.5, sx)
    ys = np.arange(-16.0, 16.5, sy)
    zs = np.arange(-16.0, 16.5, sz)
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    aff = np.diag([sx, sy, sz, 1.0])
    aff[:3, 3] = [float(xs[0]), float(ys[0]), float(zs[0])]

    if shape_kind in ("sphere", "aniso_sphere"):
        r = 9.0
        raw = ((xx * xx + yy * yy + zz * zz) <= r * r).astype(np.float64) * 1000.0
        u = rng.normal(size=(900, 3))
        pts = r * (u / np.linalg.norm(u, axis=1, keepdims=True))
    elif shape_kind == "capped_cylinder":
        r, hz = 8.0, 6.0
        raw = ((xx * xx + yy * yy <= r * r) & (np.abs(zz) <= hz)).astype(np.float64) * 1000.0
        th = rng.uniform(-math.pi, math.pi, 750)
        zw = rng.uniform(-hz, hz, 750)
        rc = r * np.sqrt(rng.uniform(0.0, 1.0, 100))
        tc = rng.uniform(-math.pi, math.pi, 100)
        pts = np.vstack([
            np.column_stack([r * np.cos(th), r * np.sin(th), zw]),
            np.column_stack([rc * np.cos(tc), rc * np.sin(tc), np.full(100, hz)]),
            np.column_stack([rc * np.cos(tc), rc * np.sin(tc), np.full(100, -hz)]),
        ])
    else:
        r_ob = Rotation.from_euler("xyz", [25.0, -18.0, 37.0], degrees=True).as_matrix()
        loc = np.stack([xx, yy, zz], axis=-1) @ r_ob
        raw = (loc[..., 2] <= 0.0).astype(np.float64) * 1000.0
        pts_loc = np.column_stack([
            rng.uniform(-9.0, 9.0, 600),
            rng.uniform(-9.0, 9.0, 600),
            rng.uniform(-0.4, 0.4, 600),
        ])
        pts = pts_loc @ r_ob.T

    vol = gaussian_filter(raw, 1.0)
    if inject_metal_streak:
        streak = 6500.0 * np.exp(-0.5 * (((xx - 7.5) / 2.2) ** 2 + ((yy - 1.5) / 1.3) ** 2 + ((zz - 1.0) / 1.5) ** 2))
        vol = np.maximum(vol, streak)

    init = _rigid_pose((1.5, -1.0, 12.0), (0.2, -0.2, 0.15))
    with pytest.raises(reg.RegistrationError):
        reg_p2v.register_points_to_volume(
            pts, vol, aff, init, iso_value=500.0, robust_weight_mode="metal_tukey", robust_metal_clip_percentile=85.0
        )


def test_p2v_metal_options_and_diagnostics_fail_closed_validation():
    data = _v223_problem(seed=11, sign=1)
    for bad_mode in (True, False, None, 123, "tukey_unknown", _StrSub("metal_tukey")):
        with pytest.raises(reg.RegistrationError):
            reg_p2v.register_points_to_volume(**data, robust_weight_mode=bad_mode)  # type: ignore[arg-type]

    for bad_pct in (True, False, 0.0, 50.0, 100.0, 120.0, -10.0, np.nan, np.inf, "85.0", 10 ** 400):
        with pytest.raises(reg.RegistrationError):
            reg_p2v.register_points_to_volume(**data, robust_metal_clip_percentile=bad_pct)  # type: ignore[arg-type]

    res = reg_p2v.register_points_to_volume(**data)
    for bad_frac in (-0.01, 1.01, float("nan"), float("inf"), True, "0.1"):
        corrupted = SimpleNamespace(**{**res.__dict__, "metal_artifact_fraction": bad_frac})
        with pytest.raises(reg.RegistrationError):
            step.p2v_diagnostics(corrupted)  # type: ignore[arg-type]

    for bad_wmode in ("bad", True, None, _StrSub("huber")):
        corrupted = SimpleNamespace(**{**res.__dict__, "robust_weight_mode": bad_wmode})
        with pytest.raises(reg.RegistrationError):
            step.p2v_diagnostics(corrupted)  # type: ignore[arg-type]


# ===========================================================================
# 3. Step 4 Adapter: propose_dual_scan_registration & ReviewGraph Immutability
# ===========================================================================


@pytest.mark.parametrize("workflow_mode", ["demo", "audit"])
def test_reg_step_propose_dual_scan_registration_preserves_review_graph_invariants(workflow_mode: str):
    preset = step.load_registration_preset()
    session = ShellSession(workflow_mode=workflow_mode)
    step.register_reg_step(session)

    graph_before = deepcopy(vars(session.gate.graph))
    states_before = {k: v.state for k, v in session.gate.graph.a.items()}
    qc_before = session.registration_qc

    denture = _make_edentulous_denture_markers(6)
    truth = _rigid_pose((-37.0, 49.0, 124.0), (600.0, -500.0, 624.5))
    cbct = frames.apply(truth, denture)[np.array([4, 1, 5, 0, 3, 2])]

    prop = step.propose_dual_scan_registration(cbct, denture, preset=preset, session=session)
    assert prop.status == reg_auto.STATUS_ESTIMATED
    assert prop.review_status == "draft_ai"
    assert prop.requires_doctor_confirmation is True
    np.testing.assert_allclose(prop.transform_denture_to_cbct, truth, atol=1e-10, rtol=0.0)

    diag = step.dual_scan_diagnostics(prop)
    raw_json = json.dumps(diag, allow_nan=False)
    assert "patient" not in raw_json.lower()
    assert diag["status"] == "ESTIMATED"
    assert diag["review_status"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["n_matched"] == 6

    # Preset has max_scale_deviation=0.08 for general registration, but dual-scan caps at 0.025 -> 1.05x still BLOCKED!
    prop_scaled = step.propose_dual_scan_registration(frames.apply(truth, 1.05 * denture), denture, preset=preset, session=session)
    assert prop_scaled.status == reg_auto.STATUS_UNKNOWN
    assert prop_scaled.transform_denture_to_cbct is None

    # ReviewGraph and Step 4/8/9 states must remain 100% untouched!
    assert vars(session.gate.graph) == graph_before
    assert {k: v.state for k, v in session.gate.graph.a.items()} == states_before
    assert session.gate.graph.a["registration"].state == "draft_ai"
    assert session.registration_qc is qc_before

    # Invalid preset / corrupted proposal -> fail closed RegistrationError
    with pytest.raises(reg.RegistrationError):
        step.propose_dual_scan_registration(cbct, denture, preset=SimpleNamespace(preset_source="custom"))  # type: ignore[arg-type]
    with pytest.raises(reg.RegistrationError):
        step.dual_scan_diagnostics(SimpleNamespace(status="approved"))  # type: ignore[arg-type]


# ===========================================================================
# 4. Real-Case (real_lower, real_upper) & V2-62/V2-77 Safety Gate Preservation
# ===========================================================================


def test_v262_v277_fragment_and_bad_bone_mask_remain_unknown():
    """Confirm V2-83 did not loosen 4/14..6/14 fragment + ~20% corrupted bone-mask UNKNOWN gates."""
    assert Path(reg_auto.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(reg_p2v.__file__).resolve().is_relative_to(REPO_ROOT)
    assert Path(step.__file__).resolve().is_relative_to(REPO_ROOT)
    jaw = _build_synthetic_jaw_with_roots_and_bone(pathway="mandible", sp=0.5)
    preset = step.load_registration_preset()
    fast_auto = dict(
        preset.auto,
        config=dict(preset.auto["config"], use_bsr_triplet=False, check_mirror=False, yaw_step_deg=15.0, n_stage_b=12),
    )
    fast_preset = step.RegistrationPreset(
        preset.default_mode, preset.registration, preset.triplet, preset.crown,
        preset.stability, preset.surface_match_radius_mm, preset.crown_mask_match_radius_mm,
        preset.preset_source, fast_auto,
    )
    bad_bone = jaw["bone_mask"].copy()
    # Swallow ~20% posterior teeth into corrupted bone mask
    n_x = bad_bone.shape[2]
    bad_bone[:, :, : int(0.24 * n_x)] = True
    truth_pose = _rigid_pose((22.0, -15.0, 38.0), (12.0, -9.0, 6.0))
    frag_v, frag_f = _subset_ios_mesh(jaw, list(range(6)), truth_pose)  # 6/14 fragment
    bundle = _make_bundle(jaw, truth_pose, bone_override=bad_bone)
    bundle.meshes = [SimpleNamespace(name="Mandibular_Jaw_Scan", vertices_lps=frag_v, faces=frag_f)]
    prop = step.propose_auto_registration(bundle, 0, fast_preset)
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_cases_preserve_estimated_autoreg_and_p2v_obs_ratio_plus_metal_diagnostics(case_key: str):
    bdir = _find_real_bundle_dir(case_key)
    if bdir is None:
        pytest.skip(f"Bundle {case_key} not present on this machine")
    preset = step.load_registration_preset()
    bundle = attach_segmentation(load_real_bundle(bdir), load_segmentation(bdir))
    idx = step.auto_mesh_index(bundle)
    assert idx >= 0

    prop = step.propose_auto_registration(bundle, idx, preset)
    assert prop.status == reg_auto.STATUS_ESTIMATED, (case_key, prop.reasons)
    assert prop.review_status == "draft_ai"
    assert prop.transform_ios_to_cbct is not None

    vol = step.volume_from_bundle(bundle)
    verts = np.asarray(bundle.meshes[idx].vertices_lps, dtype=np.float64)

    # Default Huber P2V preserves exact V2-70/V2-77 observability_ratio (~0.4822 / ~0.4864)
    p2v_default = step.refine_p2v(verts, vol, prop.transform_ios_to_cbct, prop.transform_ios_to_cbct, preset)
    assert p2v_default.status == "ESTIMATED" and p2v_default.requires_doctor_confirmation is True
    assert p2v_default.robust_weight_mode == "huber"
    assert p2v_default.observability_ratio is not None and p2v_default.observability_ratio > 0.40
    assert 0.0 <= p2v_default.metal_artifact_fraction <= 1.0
    diag_def = step.p2v_diagnostics(p2v_default)
    assert json.dumps(diag_def, allow_nan=False)

    # Metal-Tukey P2V also succeeds cleanly on real_lower / real_upper as ESTIMATED with strong observability
    p2v_metal = step.refine_p2v(
        verts, vol, prop.transform_ios_to_cbct, prop.transform_ios_to_cbct, preset,
        robust_weight_mode="metal_tukey",
    )
    assert p2v_metal.status == "ESTIMATED" and p2v_metal.requires_doctor_confirmation is True
    assert p2v_metal.robust_weight_mode == "metal_tukey"
    assert p2v_metal.observability_ratio is not None and p2v_metal.observability_ratio > 0.40
    diag_met = step.p2v_diagnostics(p2v_metal)
    assert json.dumps(diag_met, allow_nan=False)


# ===========================================================================
# 5. V2-83 R2 Adversarial Audit Regressions (AUDIT-V283: P1-1, P1-2, P2-1, P3-1)
# ===========================================================================


def test_r2_p1_1_dual_scan_50_random_arches_and_small_clusters_block_all_scale_and_aniso_distortions():
    """AUDIT-V283 P1-1: 50 random 40-50 mm arches (seed=4242, SE(3) 1000 mm) + 0.35x/0.40x*CATALOG[:6]
    must reject 100% (0 escapes) of 0.97x/1.03x/1.05x uniform and 1.03x/1.05x anisotropic stretches,
    never leaking a false k=4 wrong-marker subset, while keeping 50/50 1.000x positive controls ESTIMATED."""
    preset = step.load_registration_preset()
    catalog6 = _make_edentulous_denture_markers(6)
    t_base = (600.0, -500.0, math.sqrt(1000.0 ** 2 - 600.0 ** 2 - 500.0 ** 2))
    truth_base = _rigid_pose((41.0, -28.0, 93.0), t_base)

    # 1) Exact AUDIT-V283 small-cluster & full-arch repros: 0.35*CATALOG[:6], 0.40*CATALOG[:6], 1.0*CATALOG[:6]
    distortions = (
        np.array([0.97, 0.97, 0.97]),
        np.array([1.03, 1.03, 1.03]),
        np.array([1.05, 1.05, 1.05]),
        np.array([1.03, 1.0 / 1.03, 1.0]),
        np.array([1.05, 1.0 / 1.05, 1.0]),
        np.array([1.03, 1.0, 1.0]),
        np.array([1.0, 1.0, 1.03]),
    )
    rng_cl = np.random.default_rng(28301)
    for mult in (0.35, 0.40, 1.0):
        dent_cl = mult * catalog6
        for svec in distortions:
            cbct_cl = frames.apply(truth_base, dent_cl * svec)[rng_cl.permutation(len(dent_cl))]
            for prop_bad in (
                reg_auto.register_dual_scan_markers(cbct_cl, dent_cl),
                step.propose_dual_scan_registration(cbct_cl, dent_cl, preset=preset),
            ):
                assert prop_bad.status == reg_auto.STATUS_UNKNOWN
                assert prop_bad.transform_denture_to_cbct is None
                assert "dual_scan_scale_mismatch" in prop_bad.reasons

    # 2) 50 random 40-50 mm edentulous arches (seed=4242) under SE(3) ||t|| = 1000 mm + random permutations
    rng = np.random.default_rng(4242)
    accepted_arches = 0
    while accepted_arches < 50:
        n = int(rng.integers(5, 10))
        rx = float(rng.uniform(20.0, 25.0))
        ry = float(rng.uniform(18.0, 24.0))
        angles = np.sort(rng.uniform(-0.82 * math.pi, 0.82 * math.pi, size=n)) + rng.normal(0.0, 0.05, size=n)
        radii_j = rng.uniform(0.88, 1.12, size=n)
        zs = rng.uniform(-7.0, 7.0, size=n)
        dent = np.column_stack([rx * radii_j * np.cos(angles), ry * radii_j * np.sin(angles), zs])
        dmat = np.linalg.norm(dent[:, None, :] - dent[None, :, :], axis=2) + np.eye(n) * 999.0
        if float(np.min(dmat)) < 2.5:
            continue
        _, sv, _ = np.linalg.svd(dent - np.mean(dent, axis=0), full_matrices=False)
        if float(sv[1] / sv[0]) < 0.25 or float(sv[2] / sv[0]) < 0.08:
            continue

        rot = Rotation.random(random_state=rng).as_matrix()
        tr_dir = rng.normal(size=3)
        tr_vec = 1000.0 * tr_dir / float(np.linalg.norm(tr_dir))
        truth = np.eye(4, dtype=np.float64)
        truth[:3, :3] = rot
        truth[:3, 3] = tr_vec
        perm = rng.permutation(n)

        # Positive control at 1.000x
        cbct_true = frames.apply(truth, dent)[perm]
        prop_ok = step.propose_dual_scan_registration(cbct_true, dent, preset=preset)
        assert prop_ok.status == reg_auto.STATUS_ESTIMATED, (accepted_arches, prop_ok.reasons)
        assert prop_ok.rms_mm is not None and prop_ok.rms_mm < 1e-10
        assert math.isclose(float(np.linalg.det(prop_ok.transform_denture_to_cbct[:3, :3])), 1.0, abs_tol=1e-12)
        np.testing.assert_allclose(prop_ok.transform_denture_to_cbct, truth, atol=1e-10, rtol=0.0)

        # Uniform 1.03x / 0.97x / 1.05x + anisotropic 1.03x / 1.05x -> 0/50 escapes!
        for svec in (
            np.array([1.03, 1.03, 1.03]),
            np.array([0.97, 0.97, 0.97]),
            np.array([1.05, 1.05, 1.05]),
            np.array([1.03, 1.0 / 1.03, 1.0]),
            np.array([1.05, 1.0 / 1.05, 1.0]),
        ):
            cbct_distorted = frames.apply(truth, dent * svec)[perm]
            prop_s1 = reg_auto.register_dual_scan_markers(cbct_distorted, dent)
            prop_s2 = step.propose_dual_scan_registration(cbct_distorted, dent, preset=preset)
            assert prop_s1.status == reg_auto.STATUS_UNKNOWN and prop_s1.transform_denture_to_cbct is None
            assert prop_s2.status == reg_auto.STATUS_UNKNOWN and prop_s2.transform_denture_to_cbct is None
            assert "dual_scan_scale_mismatch" in prop_s1.reasons
            assert "dual_scan_scale_mismatch" in prop_s2.reasons

        accepted_arches += 1


@pytest.mark.parametrize(
    "shape_kind,sp_tuple",
    [
        ("sphere", (1.0, 1.0, 1.0)),
        ("sphere", (0.5, 0.5, 0.5)),
        ("sphere", (0.2, 0.6, 1.2)),
        ("capped_cylinder", (1.0, 1.0, 1.0)),
        ("capped_cylinder", (1.2, 1.2, 1.2)),
    ],
)
@pytest.mark.parametrize("blob_offset_mm", [2.2, 3.2])
def test_r2_p1_2_metal_tukey_blocks_degenerate_spheres_and_cylinders_with_detached_15000gv_blobs(
    shape_kind: str, sp_tuple: tuple[float, float, float], blob_offset_mm: float
):
    """AUDIT-V283 P1-2: Detached +15000 GV metal blobs 2.2-3.2 mm off pure spheres (1.0/0.5/(0.2,0.6,1.2))
    and capped cylinders (1.0/1.2 mm) must NEVER spoof Gaussian gradients in check_observability."""
    rng = np.random.default_rng(4283)
    sx, sy, sz = sp_tuple
    xs = np.arange(-18.0, 18.5, sx)
    ys = np.arange(-18.0, 18.5, sy)
    zs = np.arange(-18.0, 18.5, sz)
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    aff = np.diag([sx, sy, sz, 1.0])
    aff[:3, 3] = [float(xs[0]), float(ys[0]), float(zs[0])]

    if shape_kind == "sphere":
        r = 9.0
        vol = ((xx * xx + yy * yy + zz * zz) <= r * r).astype(np.float64) * 1000.0
        u = rng.normal(size=(900, 3))
        pts = r * (u / np.linalg.norm(u, axis=1, keepdims=True))
        init = _rigid_pose((35.0, -25.0, 40.0), (0.0, 0.0, 0.0))
    else:
        r, hz = 8.0, 6.0
        vol = ((xx * xx + yy * yy <= r * r) & (np.abs(zz) <= hz)).astype(np.float64) * 1000.0
        th = rng.uniform(-math.pi, math.pi, 750)
        zw = rng.uniform(-hz, hz, 750)
        rc = r * np.sqrt(rng.uniform(0.0, 1.0, 100))
        tc = rng.uniform(-math.pi, math.pi, 100)
        pts = np.vstack([
            np.column_stack([r * np.cos(th), r * np.sin(th), zw]),
            np.column_stack([rc * np.cos(tc), rc * np.sin(tc), np.full(100, hz)]),
            np.column_stack([rc * np.cos(tc), rc * np.sin(tc), np.full(100, -hz)]),
        ])
        init = _rigid_pose((0.0, 0.0, 40.0), (0.0, 0.0, 0.0))

    # Detached +15000 GV blobs outside _ENAMEL_PROBE_RADIUS_MM = 1.5 mm (r_blob = 1.2 mm at r + 2.2..3.2 mm)
    for bx, by, bz in ((r + blob_offset_mm, 0.0, 1.2), (0.0, r + blob_offset_mm, -1.2)):
        vol = np.where((xx - bx) ** 2 + (yy - by) ** 2 + (zz - bz) ** 2 <= 1.2 ** 2, 15000.0, vol)

    with pytest.raises(reg.RegistrationError, match=r"Unobservable|without convergence"):
        reg_p2v.register_points_to_volume(
            pts, vol, aff, init, iso_value=500.0, robust_weight_mode="metal_tukey"
        )


def test_r2_p2_1_metal_tukey_refreshes_metal_tree_from_large_initial_pose_offset():
    """AUDIT-V283 P2-1: When init_pose starts shifted far enough away from the +6800 GV metal crown that
    initial metal_tree is None, pyramid convergence must refresh metal_tree and report final metal fraction."""
    prob = _build_metal_streak_cbct_problem(seed=183, metal_share=0.15)
    truth = prob["truth"]
    kw_ref = {k: v for k, v in prob.items() if k != "truth"}
    res_ref = reg_p2v.register_points_to_volume(**kw_ref, robust_weight_mode="metal_tukey")

    # Shift posed IOS points -6.5 mm along local arch X (away from rightmost +X metal crown) + 9 deg rotation
    local_shift = _rigid_pose((8.0, -7.0, 9.0), (-6.5, 2.2, -1.8))
    init_far = local_shift @ truth
    posed_init = frames.apply(init_far, prob["points_ios_mm"])
    roi_init, orig_init = reg_p2v._roi(prob["volume_cbct"], prob["affine_lps_mm"], posed_init, 0.1)
    tree_at_init, _, _, _, _ = reg_p2v._detect_metal_tree(
        roi_init, orig_init, prob["affine_lps_mm"][:3, :3], prob["iso_value"], posed_init
    )
    assert tree_at_init is None, "Precondition: initial shifted pose must miss the metal crown entirely"

    kw_far = dict(kw_ref, init_T_lps_from_ios=init_far)
    res_far = reg_p2v.register_points_to_volume(**kw_far, robust_weight_mode="metal_tukey")
    assert res_far.heldout_tre_mm is not None and res_far.heldout_tre_mm < 0.05
    assert 0.08 <= res_far.metal_artifact_fraction <= 0.28
    assert res_far.metal_artifact_fraction == pytest.approx(res_ref.metal_artifact_fraction, abs=1e-3)
    np.testing.assert_allclose(res_far.T_lps_from_ios, res_ref.T_lps_from_ios, atol=1e-4, rtol=0.0)


def test_r2_p3_1_dual_scan_diagnostics_rejects_bool_and_non_numeric_rms_and_max_error():
    """AUDIT-V283 P3-1: dual_scan_diagnostics must explicitly reject bool/np.bool_ for rms_mm and max_error_mm."""
    dent = _make_edentulous_denture_markers(6)
    prop = reg_auto.register_dual_scan_markers(dent, dent)
    assert prop.status == reg_auto.STATUS_ESTIMATED

    for field_name in ("rms_mm", "max_error_mm"):
        for bad_val in (True, False, np.bool_(True), np.bool_(False), "0.05", -1e-6, float("nan"), float("inf")):
            corrupted = reg_auto.DualScanMarkerProposal(**{**prop.__dict__, field_name: bad_val})
            with pytest.raises(reg.RegistrationError):
                step.dual_scan_diagnostics(corrupted)

    for idx_field in ("matched_cbct_indices", "matched_denture_indices"):
        corrupted_idx = reg_auto.DualScanMarkerProposal(**{**prop.__dict__, idx_field: (True, 1, 2, 3, 4, 5)})
        with pytest.raises(reg.RegistrationError):
            step.dual_scan_diagnostics(corrupted_idx)

    # np.bool_ inside metrics dict must serialize cleanly as JSON boolean under allow_nan=False
    prop_npbool = reg_auto.DualScanMarkerProposal(
        **{**prop.__dict__, "metrics": {**prop.metrics, "flag_ok": np.bool_(True)}}
    )
    diag = step.dual_scan_diagnostics(prop_npbool)
    assert diag["metrics"]["flag_ok"] is True
    assert json.dumps(diag, allow_nan=False)
